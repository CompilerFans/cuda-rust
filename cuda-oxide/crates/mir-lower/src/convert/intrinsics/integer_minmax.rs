// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lowering helper for generated extended integer min/max operations.
//!
//! Every variant is a pure two-operand instruction over 32-bit registers:
//! the scalar `.relu` forms operate on one `s32`, and the packed forms carry
//! an `s16x2`/`u16x2` pair in one `b32` register.

use crate::convert::intrinsics::common::create_i32_const;
use llvm_export::attributes::{ICmpPredicateAttr, IntegerOverflowFlagsAttr};
use llvm_export::op_interfaces::{
    BinArithOp, CastOpInterface, CastOpWithNNegInterface, IntBinArithOpWithOverflowFlag,
};
use llvm_export::ops::{self as llvm, AsmKind, InlineAsmOpExt};
use pliron::builtin::types::{IntegerType, Signedness};
use pliron::context::{Context, Ptr};
use pliron::irbuild::dialect_conversion::DialectConversionRewriter;
use pliron::irbuild::inserter::Inserter;
use pliron::irbuild::rewriter::Rewriter;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::result::Result;

/// Lower one generated integer min/max operation to its reviewed PTX
/// instruction.
pub(crate) fn convert_generated_integer_minmax(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    op: Ptr<Operation>,
    ptx_mnemonic: &str,
) -> Result<()> {
    let operands: Vec<_> = op.deref(ctx).operands().collect();
    if operands.len() != 2 {
        return pliron::input_err_noloc!(
            "generated integer min/max operation requires 2 operands, got {}",
            operands.len()
        );
    }
    if crate::context::lowering_options(ctx).backend == crate::BackendTarget::Maca {
        return convert_maca_integer_minmax(ctx, rewriter, op, ptx_mnemonic, &operands);
    }

    let result_ty = IntegerType::get(ctx, 32, Signedness::Signless);
    let inline_asm = llvm::InlineAsmOp::build(
        ctx,
        result_ty.into(),
        operands,
        &format!("{ptx_mnemonic} $0, $1, $2;"),
        "=r,r,r",
        AsmKind::Pure,
    );
    let asm_op = inline_asm.get_operation();
    rewriter.insert_operation(ctx, asm_op);
    rewriter.replace_operation(ctx, op, asm_op);
    Ok(())
}

/// Lower the generated integer min/max family for MXMACA without DPX inline
/// PTX. The packed forms operate on two 16-bit lanes carried in one `b32`.
fn convert_maca_integer_minmax(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    op: Ptr<Operation>,
    mnemonic: &str,
    operands: &[pliron::value::Value],
) -> Result<()> {
    let (a, b) = (operands[0], operands[1]);
    let select_lhs = |ctx: &mut Context,
                      rewriter: &mut DialectConversionRewriter,
                      pred: ICmpPredicateAttr,
                      lhs: pliron::value::Value,
                      rhs: pliron::value::Value|
     -> pliron::value::Value {
        let cmp = llvm::ICmpOp::new(ctx, pred, lhs, rhs);
        rewriter.insert_operation(ctx, cmp.get_operation());
        let cond = cmp.get_operation().deref(ctx).get_result(0);
        let sel = llvm::SelectOp::new(ctx, cond, lhs, rhs);
        rewriter.insert_operation(ctx, sel.get_operation());
        sel.get_operation().deref(ctx).get_result(0)
    };

    let result = match mnemonic {
        "min.relu.s32" => {
            let a = clamp_nonnegative(ctx, rewriter, a);
            let b = clamp_nonnegative(ctx, rewriter, b);
            select_lhs(ctx, rewriter, ICmpPredicateAttr::SLT, a, b)
        }
        "max.relu.s32" => {
            let a = clamp_nonnegative(ctx, rewriter, a);
            let b = clamp_nonnegative(ctx, rewriter, b);
            select_lhs(ctx, rewriter, ICmpPredicateAttr::SGT, a, b)
        }
        "min.s16x2" | "min.relu.s16x2" | "max.s16x2" | "max.relu.s16x2" => {
            let signed = true;
            let relu = mnemonic.contains("relu");
            let is_min = mnemonic.starts_with("min");
            let a_lo = extract_lane(ctx, rewriter, a, 0, signed);
            let a_hi = extract_lane(ctx, rewriter, a, 16, signed);
            let b_lo = extract_lane(ctx, rewriter, b, 0, signed);
            let b_hi = extract_lane(ctx, rewriter, b, 16, signed);
            let (a_lo, a_hi, b_lo, b_hi) = if relu {
                (
                    clamp_nonnegative(ctx, rewriter, a_lo),
                    clamp_nonnegative(ctx, rewriter, a_hi),
                    clamp_nonnegative(ctx, rewriter, b_lo),
                    clamp_nonnegative(ctx, rewriter, b_hi),
                )
            } else {
                (a_lo, a_hi, b_lo, b_hi)
            };
            let pred = match (is_min, signed) {
                (true, true) => ICmpPredicateAttr::SLT,
                (false, true) => ICmpPredicateAttr::SGT,
                _ => unreachable!("signed packed min/max only"),
            };
            let lo = select_lhs(ctx, rewriter, pred.clone(), a_lo, b_lo);
            let hi = select_lhs(ctx, rewriter, pred, a_hi, b_hi);
            pack_lanes(ctx, rewriter, lo, hi)
        }
        "min.u16x2" | "max.u16x2" => {
            let is_min = mnemonic.starts_with("min");
            let a_lo = extract_lane(ctx, rewriter, a, 0, false);
            let a_hi = extract_lane(ctx, rewriter, a, 16, false);
            let b_lo = extract_lane(ctx, rewriter, b, 0, false);
            let b_hi = extract_lane(ctx, rewriter, b, 16, false);
            let pred = if is_min {
                ICmpPredicateAttr::ULT
            } else {
                ICmpPredicateAttr::UGT
            };
            let lo = select_lhs(ctx, rewriter, pred.clone(), a_lo, b_lo);
            let hi = select_lhs(ctx, rewriter, pred, a_hi, b_hi);
            pack_lanes(ctx, rewriter, lo, hi)
        }
        other => {
            return pliron::input_err_noloc!(
                "MACA integer min/max lowering does not implement `{other}`"
            );
        }
    };
    rewriter.replace_operation_with_values(ctx, op, vec![result]);
    Ok(())
}

/// `max(value, 0)` for a signed 32-bit lane after extraction.
fn clamp_nonnegative(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    value: pliron::value::Value,
) -> pliron::value::Value {
    let zero = create_i32_const(ctx, rewriter, 0);
    let cmp = llvm::ICmpOp::new(ctx, ICmpPredicateAttr::SLT, value, zero);
    rewriter.insert_operation(ctx, cmp.get_operation());
    let cond = cmp.get_operation().deref(ctx).get_result(0);
    let sel = llvm::SelectOp::new(ctx, cond, zero, value);
    rewriter.insert_operation(ctx, sel.get_operation());
    sel.get_operation().deref(ctx).get_result(0)
}

fn extract_lane(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    packed: pliron::value::Value,
    shift: u32,
    signed: bool,
) -> pliron::value::Value {
    let i32_ty = IntegerType::get(ctx, 32, Signedness::Signless);
    let i16_ty = IntegerType::get(ctx, 16, Signedness::Signless);
    let shifted = if shift == 0 {
        packed
    } else {
        let amount = create_i32_const(ctx, rewriter, shift as i32);
        let shr = llvm::LShrOp::new(ctx, packed, amount);
        rewriter.insert_operation(ctx, shr.get_operation());
        shr.get_operation().deref(ctx).get_result(0)
    };
    let truncated = llvm::TruncOp::new(ctx, shifted, i16_ty.into());
    rewriter.insert_operation(ctx, truncated.get_operation());
    let truncated = truncated.get_operation().deref(ctx).get_result(0);
    let widened = if signed {
        llvm::SExtOp::new(ctx, truncated, i32_ty.into()).get_operation()
    } else {
        llvm::ZExtOp::new_with_nneg(ctx, truncated, i32_ty.into(), false).get_operation()
    };
    rewriter.insert_operation(ctx, widened);
    widened.deref(ctx).get_result(0)
}

fn pack_lanes(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    low: pliron::value::Value,
    high: pliron::value::Value,
) -> pliron::value::Value {
    let i32_ty = IntegerType::get(ctx, 32, Signedness::Signless);
    let i16_ty = IntegerType::get(ctx, 16, Signedness::Signless);
    let trunc = |ctx: &mut Context,
                 rewriter: &mut DialectConversionRewriter,
                 value: pliron::value::Value|
     -> pliron::value::Value {
        let t = llvm::TruncOp::new(ctx, value, i16_ty.into());
        rewriter.insert_operation(ctx, t.get_operation());
        let t = t.get_operation().deref(ctx).get_result(0);
        let z = llvm::ZExtOp::new_with_nneg(ctx, t, i32_ty.into(), false);
        rewriter.insert_operation(ctx, z.get_operation());
        z.get_operation().deref(ctx).get_result(0)
    };
    let low = trunc(ctx, rewriter, low);
    let high = trunc(ctx, rewriter, high);
    let sixteen = create_i32_const(ctx, rewriter, 16);
    let high = llvm::ShlOp::new_with_overflow_flag(
        ctx,
        high,
        sixteen,
        IntegerOverflowFlagsAttr::default(),
    );
    rewriter.insert_operation(ctx, high.get_operation());
    let high = high.get_operation().deref(ctx).get_result(0);
    let packed = llvm::OrOp::new(ctx, low, high);
    rewriter.insert_operation(ctx, packed.get_operation());
    packed.get_operation().deref(ctx).get_result(0)
}

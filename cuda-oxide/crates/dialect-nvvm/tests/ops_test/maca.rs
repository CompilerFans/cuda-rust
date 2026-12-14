/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! MXMACA (MetaX C500) native Wave64 m16n16k16 MMA operations.
//!
//! These ops are a hand-written MetaX extension rather than generated catalog
//! entries; their register ABI differs from CUDA's `m16n8k16` family, so the
//! tests pin both the registered names and the exact operand/result counts
//! that the `NOpdsInterface`/`NResultsInterface` contracts enforce.

use dialect_nvvm::ops::{MmaM16N16K16F32Bf16Op, MmaM16N16K16F32F16Op, MmaM16N16K16I32I8Op};
use pliron::{
    basic_block::BasicBlock,
    builtin::types::{FP32Type, IntegerType, Signedness},
    context::Context,
    op::{Op, verify_op},
    operation::Operation,
};

#[test]
fn maca_mma_ops_register_native_names() {
    assert_eq!(
        MmaM16N16K16F32F16Op::get_opid_static().to_string(),
        "nvvm.mma_m16n16k16_f32_f16"
    );
    assert_eq!(
        MmaM16N16K16F32Bf16Op::get_opid_static().to_string(),
        "nvvm.mma_m16n16k16_f32_bf16"
    );
    assert_eq!(
        MmaM16N16K16I32I8Op::get_opid_static().to_string(),
        "nvvm.mma_m16n16k16_i32_i8"
    );
}

#[test]
fn maca_mma_ops_verify_exact_register_signatures() {
    let mut ctx = Context::new();
    dialect_nvvm::register(&mut ctx);

    let f32_ty = FP32Type::get(&ctx);
    let i32_ty = IntegerType::get(&ctx, 32, Signedness::Signless);
    let block = BasicBlock::new(&mut ctx, None, vec![f32_ty.into(), i32_ty.into()]);
    let f32_value = block.deref(&ctx).get_argument(0);
    let i32_value = block.deref(&ctx).get_argument(1);

    // C[0..4] f32, A[0..2] packed i32, B[0..2] packed i32.
    let f32_accumulator_operands: Vec<_> = (0..4)
        .map(|_| f32_value)
        .chain((0..4).map(|_| i32_value))
        .collect();
    // C[0..2] i32, A[0..2] packed i32, B[0..2] packed i32.
    let i32_accumulator_operands: Vec<_> = (0..6).map(|_| i32_value).collect();

    macro_rules! check_mma {
        ($op:ty, $result_ty:expr, $operands:expr) => {{
            let results = vec![$result_ty.into(); 4];
            let operands: Vec<_> = $operands;

            let valid = Operation::new(
                &mut ctx,
                <$op>::get_concrete_op_info(),
                results.clone(),
                operands.clone(),
                vec![],
                0,
            );
            assert!(
                verify_op(&<$op>::new(valid), &ctx).is_ok(),
                "{} must accept its native register signature",
                stringify!($op)
            );

            let short_operands = operands[..operands.len() - 1].to_vec();
            let wrong_operand_count = Operation::new(
                &mut ctx,
                <$op>::get_concrete_op_info(),
                results.clone(),
                short_operands,
                vec![],
                0,
            );
            assert!(
                verify_op(&<$op>::new(wrong_operand_count), &ctx).is_err(),
                "{} must reject a short operand list",
                stringify!($op)
            );

            let wrong_result_count = Operation::new(
                &mut ctx,
                <$op>::get_concrete_op_info(),
                results[..3].to_vec(),
                operands,
                vec![],
                0,
            );
            assert!(
                verify_op(&<$op>::new(wrong_result_count), &ctx).is_err(),
                "{} must reject a short result list",
                stringify!($op)
            );
        }};
    }

    check_mma!(
        MmaM16N16K16F32F16Op,
        f32_ty,
        f32_accumulator_operands.clone()
    );
    check_mma!(MmaM16N16K16F32Bf16Op, f32_ty, f32_accumulator_operands);
    check_mma!(MmaM16N16K16I32I8Op, i32_ty, i32_accumulator_operands);
}

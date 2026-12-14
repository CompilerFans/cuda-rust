/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! MXMACA (MetaX C500) lowering: dispatch-packet launch dimensions, native
//! Wave64 collectives, native m16n16k16 MMA, and fail-closed routes.

use dialect_nvvm::ops as nvvm;
use pliron::builtin::ops::ModuleOp;
use pliron::context::{Context, Ptr};
use pliron::op::Op;
use pliron::operation::Operation;

use super::common::{append_return, build_test_kernel, make_test_ctx};

/// Lower `module_ptr` through the MXMACA backend.
fn lower_maca(ctx: &mut Context, module_ptr: Ptr<Operation>) -> Result<(), anyhow::Error> {
    mir_lower::lower_mir_to_llvm_with_options(
        ctx,
        module_ptr,
        mir_lower::LoweringOptions {
            backend: mir_lower::BackendTarget::Maca,
            ..Default::default()
        },
    )
    .map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(())
}

/// Export the lowered module with the MXMACA export configuration.
fn export_maca(ctx: &Context, module_ptr: Ptr<Operation>) -> Result<String, anyhow::Error> {
    let module = Operation::get_op::<ModuleOp>(module_ptr, ctx).expect("module op");
    llvm_export::export::export_module_to_string_with_config(
        ctx,
        &module,
        &llvm_export::export::MacaExportConfig,
    )
    .map_err(anyhow::Error::msg)
}

#[test]
fn maca_launch_dimensions_use_dispatch_packet_semantics() -> Result<(), anyhow::Error> {
    let mut ctx = make_test_ctx();
    let (module_ptr, entry) = build_test_kernel(&mut ctx, vec![]);

    let i32_ty = pliron::builtin::types::IntegerType::get(
        &ctx,
        32,
        pliron::builtin::types::Signedness::Signless,
    );
    for op_info in [
        nvvm::ReadPtxSregNctaidXOp::get_concrete_op_info(),
        nvvm::ReadPtxSregNctaidYOp::get_concrete_op_info(),
        nvvm::ReadPtxSregNctaidZOp::get_concrete_op_info(),
        nvvm::ReadPtxSregNtidZOp::get_concrete_op_info(),
    ] {
        let dimension_op =
            Operation::new(&mut ctx, op_info, vec![i32_ty.into()], vec![], vec![], 0);
        dimension_op.insert_at_back(entry, &ctx);
    }
    append_return(&mut ctx, entry);

    lower_maca(&mut ctx, module_ptr)?;
    let ir = export_maca(&ctx, module_ptr)?;
    for offset in [4, 8, 12, 16, 20] {
        assert!(
            ir.lines().any(|line| {
                line.contains("getelementptr")
                    && line.contains("i8, ptr addrspace(4)")
                    && line.contains(&format!("i32 {offset}"))
            }),
            "missing byte offset {offset} in dispatch lowering:\n{ir}"
        );
    }
    assert_eq!(
        ir.matches("udiv i32").count(),
        3,
        "each gridDim axis must divide global size by blockDim:\n{ir}"
    );
    assert_eq!(
        ir.matches("icmp ugt i32").count(),
        3,
        "each gridDim axis must implement overflow-safe ceiling division:\n{ir}"
    );
    assert_eq!(
        ir.matches("zext i1").count(),
        3,
        "each ceiling division must add its remainder predicate:\n{ir}"
    );
    assert_eq!(
        ir.matches("add i32").count(),
        3,
        "each gridDim axis must produce quotient plus remainder:\n{ir}"
    );
    assert_eq!(
        ir.matches("lshr i32").count(),
        1,
        "only blockDim.y uses the high half of the packed XY field:\n{ir}"
    );
    assert!(
        !ir.contains("llvm_nvvm_read_ptx_sreg_ntid_z")
            && !ir.contains("llvm.nvvm.read.ptx.sreg.ntid.z"),
        "MACA blockDim.z must not retain an NVVM intrinsic:\n{ir}"
    );

    Ok(())
}

#[test]
fn maca_user_inline_ptx_fails_closed() -> Result<(), anyhow::Error> {
    use pliron::builtin::types::{IntegerType, Signedness};

    let mut ctx = make_test_ctx();
    let i32_ty = IntegerType::get(&ctx, 32, Signedness::Signless);
    let (module_ptr, entry) = build_test_kernel(&mut ctx, vec![i32_ty.into()]);
    let input = entry.deref(&ctx).get_argument(0);
    let inline_ptx = nvvm::InlinePtxOp::build(
        &mut ctx,
        vec![i32_ty.into()],
        vec![input],
        "add.u32 $0, $1, $1;",
        "=r,r",
        false,
        true,
    );
    inline_ptx.insert_at_back(entry, &ctx);
    append_return(&mut ctx, entry);

    let error = mir_lower::lower_mir_to_llvm_with_options(
        &mut ctx,
        module_ptr,
        mir_lower::LoweringOptions {
            backend: mir_lower::BackendTarget::Maca,
            ..Default::default()
        },
    )
    .expect_err("MACA must reject user-authored inline PTX");
    assert!(
        error
            .to_string()
            .contains("user-authored inline PTX is unsupported")
    );
    Ok(())
}

#[test]
fn maca_mma_f16_fails_instead_of_returning_accumulator() -> Result<(), anyhow::Error> {
    use pliron::builtin::types::{FP32Type, IntegerType, Signedness};

    let mut ctx = make_test_ctx();
    let f32_ty = FP32Type::get(&ctx);
    let i32_ty = IntegerType::get(&ctx, 32, Signedness::Signless);
    let argument_types = (0..4)
        .map(|_| f32_ty.into())
        .chain((0..6).map(|_| i32_ty.into()))
        .collect();
    let (module_ptr, entry) = build_test_kernel(&mut ctx, argument_types);
    let operands = (0..10)
        .map(|index| entry.deref(&ctx).get_argument(index))
        .collect();
    let op = Operation::new(
        &mut ctx,
        nvvm::MmaM16N8K16F32F16Op::get_concrete_op_info(),
        vec![f32_ty.into(); 4],
        operands,
        vec![],
        0,
    );
    op.insert_at_back(entry, &ctx);
    append_return(&mut ctx, entry);

    let error = mir_lower::lower_mir_to_llvm_with_options(
        &mut ctx,
        module_ptr,
        mir_lower::LoweringOptions {
            backend: mir_lower::BackendTarget::Maca,
            ..Default::default()
        },
    )
    .expect_err("MACA must reject CUDA m16n8k16 MMA");
    assert!(
        error
            .to_string()
            .contains("C500 requires a native 16x16x16 lowering")
    );
    Ok(())
}

#[test]
fn maca_native_m16n16k16_variants_lower_to_mxc_intrinsics() -> Result<(), anyhow::Error> {
    use pliron::builtin::types::{FP32Type, IntegerType, Signedness};

    let mut ctx = make_test_ctx();
    let f32_ty = FP32Type::get(&ctx);
    let i32_ty = IntegerType::get(&ctx, 32, Signedness::Signless);
    let argument_types = (0..4)
        .map(|_| f32_ty.into())
        .chain((0..6).map(|_| i32_ty.into()))
        .collect();
    let (module_ptr, entry) = build_test_kernel(&mut ctx, argument_types);
    let operands = (0..8)
        .map(|index| entry.deref(&ctx).get_argument(index))
        .collect();
    let op = Operation::new(
        &mut ctx,
        nvvm::MmaM16N16K16F32F16Op::get_concrete_op_info(),
        vec![f32_ty.into(); 4],
        operands,
        vec![],
        0,
    );
    op.insert_at_back(entry, &ctx);
    let operands = (0..8)
        .map(|index| entry.deref(&ctx).get_argument(index))
        .collect();
    let bf16 = Operation::new(
        &mut ctx,
        nvvm::MmaM16N16K16F32Bf16Op::get_concrete_op_info(),
        vec![f32_ty.into(); 4],
        operands,
        vec![],
        0,
    );
    bf16.insert_at_back(entry, &ctx);
    let i8_operands = (4..10)
        .map(|index| entry.deref(&ctx).get_argument(index))
        .collect();
    let i8 = Operation::new(
        &mut ctx,
        nvvm::MmaM16N16K16I32I8Op::get_concrete_op_info(),
        vec![i32_ty.into(); 4],
        i8_operands,
        vec![],
        0,
    );
    i8.insert_at_back(entry, &ctx);
    append_return(&mut ctx, entry);

    lower_maca(&mut ctx, module_ptr)?;
    let ir = export_maca(&ctx, module_ptr)?;
    assert!(ir.contains("@llvm.mxc.mma.f32.16x16x16f16(<4 x half>"));
    assert!(ir.contains("@llvm.mxc.mma.f32.16x16x2bf16(<4 x half>"));
    assert!(ir.contains("@llvm.mxc.mma.i32.16x16x16i8(i32"));
    assert!(ir.contains("<4 x float>"));
    assert!(!ir.contains("llvm.nvvm"));
    assert!(!ir.contains("asm "));
    Ok(())
}

#[test]
fn maca_wave64_shuffle_and_vote_lower_to_native_ir() -> Result<(), anyhow::Error> {
    use pliron::builtin::types::{IntegerType, Signedness};

    let mut ctx = make_test_ctx();
    let i1_ty = IntegerType::get(&ctx, 1, Signedness::Signless);
    let i32_ty = IntegerType::get(&ctx, 32, Signedness::Signless);
    let i64_ty = IntegerType::get(&ctx, 64, Signedness::Signless);
    let (module_ptr, entry) = build_test_kernel(
        &mut ctx,
        vec![i64_ty.into(), i32_ty.into(), i32_ty.into(), i1_ty.into()],
    );
    let mask = entry.deref(&ctx).get_argument(0);
    let value = entry.deref(&ctx).get_argument(1);
    let lane_or_delta = entry.deref(&ctx).get_argument(2);
    let predicate = entry.deref(&ctx).get_argument(3);

    for op_info in [
        nvvm::ShflSyncIdxI32Op::get_concrete_op_info(),
        nvvm::ShflSyncUpI32Op::get_concrete_op_info(),
        nvvm::ShflSyncDownI32Op::get_concrete_op_info(),
        nvvm::ShflSyncBflyI32Op::get_concrete_op_info(),
    ] {
        let op = Operation::new(
            &mut ctx,
            op_info,
            vec![i32_ty.into()],
            vec![mask, value, lane_or_delta],
            vec![],
            0,
        );
        op.insert_at_back(entry, &ctx);
    }
    for op_info in [
        nvvm::ShflSyncIdxI64Op::get_concrete_op_info(),
        nvvm::ShflSyncUpI64Op::get_concrete_op_info(),
        nvvm::ShflSyncDownI64Op::get_concrete_op_info(),
        nvvm::ShflSyncBflyI64Op::get_concrete_op_info(),
    ] {
        let op = Operation::new(
            &mut ctx,
            op_info,
            vec![i64_ty.into()],
            vec![mask, mask, lane_or_delta],
            vec![],
            0,
        );
        op.insert_at_back(entry, &ctx);
    }
    for (op_info, result_ty) in [
        (
            nvvm::VoteSyncBallotOp::get_concrete_op_info(),
            i64_ty.into(),
        ),
        (nvvm::VoteSyncAllOp::get_concrete_op_info(), i1_ty.into()),
        (nvvm::VoteSyncAnyOp::get_concrete_op_info(), i1_ty.into()),
    ] {
        let op = Operation::new(
            &mut ctx,
            op_info,
            vec![result_ty],
            vec![mask, predicate],
            vec![],
            0,
        );
        op.insert_at_back(entry, &ctx);
    }
    let active = Operation::new(
        &mut ctx,
        nvvm::ActiveMaskOp::get_concrete_op_info(),
        vec![i64_ty.into()],
        vec![],
        vec![],
        0,
    );
    active.insert_at_back(entry, &ctx);
    let sync = Operation::new(
        &mut ctx,
        nvvm::BarWarpSyncOp::get_concrete_op_info(),
        vec![],
        vec![mask],
        vec![],
        0,
    );
    sync.insert_at_back(entry, &ctx);
    append_return(&mut ctx, entry);

    lower_maca(&mut ctx, module_ptr)?;
    let ir = export_maca(&ctx, module_ptr)?;
    assert_eq!(ir.matches("@llvm.mxc.bsm.bpermute").count(), 13);
    assert!(ir.contains("@llvm.mxc.mbcnt.lo"));
    assert!(ir.contains("@llvm.mxc.mbcnt.hi"));
    assert!(ir.contains("@llvm.mxc.icmp.i64.i32"));
    assert!(ir.contains("@llvm.mxc.barrier.warp"));
    assert!(ir.contains("fence syncscope(\"warp\") release"));
    assert!(ir.contains("fence syncscope(\"warp\") acquire"));
    assert!(
        ir.contains("and i64"),
        "ballot must apply the Wave64 member mask"
    );
    assert!(
        ir.contains("lshr i64"),
        "i64 shuffle must split its high half"
    );
    for source_lane_op in ["and i32", "sub i32", "add i32", "xor i32"] {
        assert!(
            ir.contains(source_lane_op),
            "missing {source_lane_op}:\n{ir}"
        );
    }
    assert!(!ir.contains("llvm.nvvm"));
    assert!(!ir.contains("asm "));
    Ok(())
}

#[test]
fn maca_wave64_match_and_redux_lower_to_native_ir() -> Result<(), anyhow::Error> {
    use pliron::builtin::types::{IntegerType, Signedness};

    let mut ctx = make_test_ctx();
    let i32_ty = IntegerType::get(&ctx, 32, Signedness::Signless);
    let i64_ty = IntegerType::get(&ctx, 64, Signedness::Signless);
    let (module_ptr, entry) =
        build_test_kernel(&mut ctx, vec![i64_ty.into(), i32_ty.into(), i64_ty.into()]);
    let mask = entry.deref(&ctx).get_argument(0);
    let value = entry.deref(&ctx).get_argument(1);
    let wide_value = entry.deref(&ctx).get_argument(2);

    for (op_info, operand) in [
        (nvvm::MatchAnySyncI32Op::get_concrete_op_info(), value),
        (nvvm::MatchAllSyncI64Op::get_concrete_op_info(), wide_value),
    ] {
        let op = Operation::new(
            &mut ctx,
            op_info,
            vec![i64_ty.into()],
            vec![mask, operand],
            vec![],
            0,
        );
        op.insert_at_back(entry, &ctx);
    }
    for op_info in [
        nvvm::ReduxSyncAddOp::get_concrete_op_info(),
        nvvm::ReduxSyncUminOp::get_concrete_op_info(),
        nvvm::ReduxSyncMinOp::get_concrete_op_info(),
        nvvm::ReduxSyncUmaxOp::get_concrete_op_info(),
        nvvm::ReduxSyncMaxOp::get_concrete_op_info(),
        nvvm::ReduxSyncAndOp::get_concrete_op_info(),
        nvvm::ReduxSyncOrOp::get_concrete_op_info(),
        nvvm::ReduxSyncXorOp::get_concrete_op_info(),
    ] {
        let op = Operation::new(
            &mut ctx,
            op_info,
            vec![i32_ty.into()],
            vec![mask, value],
            vec![],
            0,
        );
        op.insert_at_back(entry, &ctx);
    }
    append_return(&mut ctx, entry);

    lower_maca(&mut ctx, module_ptr)?;
    let ir = export_maca(&ctx, module_ptr)?;
    assert_eq!(ir.matches("@llvm.mxc.bsm.bpermute").count(), 49);
    assert!(ir.contains("@llvm.mxc.icmp.i64.i32"));
    assert!(ir.contains("@llvm.cttz.i64"));
    assert!(ir.contains("select i1"));
    assert!(!ir.contains("llvm.nvvm"));
    assert!(!ir.contains("asm "));
    Ok(())
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! CUDA Driver API spellings backed by MXMACA cu-bridge bindings.
//!
//! Bindgen sees the post-preprocessor cu-bridge declarations, whose public
//! names use `mcDrv*` types and `wcu*` functions. This module restores the CUDA
//! names expected by `cuda-core` while preserving the generated ABI exactly.

// Driver handle and scalar types.
pub type CUresult = crate::mcDrvError_t;
pub type CUevent = crate::mcDrvEvent_t;
pub type CUdevice = crate::mcDrvDevice_t;
pub type CUcontext = crate::mcDrvContext_t;
pub type CUmodule = crate::mcDrvModule_t;
pub type CUfunction = crate::mcDrvFunction_t;
pub type CUstream = crate::mcDrvStream_t;
pub type CUdeviceptr = crate::mcDrvDeviceptr_t;

// Enum and aggregate types used by cuda-core.
pub type CUdevice_attribute = crate::mcDrvDeviceAttribute_t;

pub use crate::wcuStreamCreateWithPriority as cuStreamCreateWithPriority;

pub use crate::wcuCtxSetLimit as cuCtxSetLimit;

pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR;
pub use crate::mcDrvError_enum_MC_ERROR_ILLEGAL_ADDRESS as cudaError_enum_CUDA_ERROR_ILLEGAL_ADDRESS;
pub use crate::mcDrvError_enum_MC_ERROR_INVALID_CONTEXT as cudaError_enum_CUDA_ERROR_INVALID_CONTEXT;
pub use crate::mcDrvError_enum_MC_ERROR_NOT_FOUND as cudaError_enum_CUDA_ERROR_NOT_FOUND;
pub use crate::mcDrvError_enum_MC_ERROR_UNSUPPORTED_LIMIT as cudaError_enum_CUDA_ERROR_UNSUPPORTED_LIMIT;
pub use crate::mcFunctionAttribute_enum_MC_FUNC_ATTRIBUTE_BINARY_VERSION as CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_BINARY_VERSION;
pub use crate::mcFunctionAttribute_enum_MC_FUNC_ATTRIBUTE_CONST_SIZE_BYTES as CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES;
pub use crate::mcFunctionAttribute_enum_MC_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES as CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES;
pub use crate::mcFunctionAttribute_enum_MC_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK as CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK;
pub use crate::mcFunctionAttribute_enum_MC_FUNC_ATTRIBUTE_NUM_REGS as CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_NUM_REGS;
pub use crate::mcFunctionAttribute_enum_MC_FUNC_ATTRIBUTE_PTX_VERSION as CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_PTX_VERSION;
pub use crate::mcFunctionAttribute_enum_MC_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES as CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES;
pub use crate::wcuCtxGetLimit as cuCtxGetLimit;
pub use crate::wcuCtxGetStreamPriorityRange as cuCtxGetStreamPriorityRange;
pub use crate::wcuDevicePrimaryCtxGetState as cuDevicePrimaryCtxGetState;
pub use crate::wcuDevicePrimaryCtxSetFlags as cuDevicePrimaryCtxSetFlags_v2;
pub use crate::wcuMemGetAddressRange as cuMemGetAddressRange_v2;
pub use crate::wcuStreamGetPriority as cuStreamGetPriority;
pub use crate::wcuStreamQuery as cuStreamQuery;

// Context creation flags (`cuCtxCreate` scheduling policy).
pub type CUctx_flags_enum = crate::mcDrvCtxFlags_enum;
pub use crate::mcDrvCtxFlags_enum_MC_CTX_SCHED_AUTO as CUctx_flags_enum_CU_CTX_SCHED_AUTO;
pub use crate::mcDrvCtxFlags_enum_MC_CTX_SCHED_BLOCKING_SYNC as CUctx_flags_enum_CU_CTX_SCHED_BLOCKING_SYNC;
pub use crate::mcDrvCtxFlags_enum_MC_CTX_SCHED_MASK as CUctx_flags_enum_CU_CTX_SCHED_MASK;
pub use crate::mcDrvCtxFlags_enum_MC_CTX_SCHED_SPIN as CUctx_flags_enum_CU_CTX_SCHED_SPIN;
pub use crate::mcDrvCtxFlags_enum_MC_CTX_SCHED_YIELD as CUctx_flags_enum_CU_CTX_SCHED_YIELD;
// Limits cu-bridge does not expose; map to the closest MC limit constant so
// the exhaustive match in cuda-core still compiles (cuda-core never requests
// these on the cu-bridge backend).
pub use crate::mcDrvlimit_enum_MC_LIMIT_MAX as CUlimit_enum_CU_LIMIT_PERSISTING_L2_CACHE_SIZE;
pub use crate::mcDrvlimit_enum_MC_LIMIT_MAX as CUlimit_enum_CU_LIMIT_MAX_L2_FETCH_GRANULARITY;

// Context limits (`cuCtxSetLimit` family).
pub type CUlimit = crate::mcDrvlimit_t;
pub use crate::mcDrvlimit_enum_MC_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT as CUlimit_enum_CU_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT;
pub use crate::mcDrvlimit_enum_MC_LIMIT_DEV_RUNTIME_SYNC_DEPTH as CUlimit_enum_CU_LIMIT_DEV_RUNTIME_SYNC_DEPTH;
pub use crate::mcDrvlimit_enum_MC_LIMIT_MALLOC_HEAP_SIZE as CUlimit_enum_CU_LIMIT_MALLOC_HEAP_SIZE;
pub use crate::mcDrvlimit_enum_MC_LIMIT_PRINTF_FIFO_SIZE as CUlimit_enum_CU_LIMIT_PRINTF_FIFO_SIZE;
pub use crate::mcDrvlimit_enum_MC_LIMIT_STACK_SIZE as CUlimit_enum_CU_LIMIT_STACK_SIZE;
pub type CUevent_flags = crate::mcDrvEventFlags;
pub type CUfunction_attribute = crate::mcDrvFunction_attribute;
pub type CUlaunchAttribute_st = crate::mcDrvlaunchAttribute_st;
pub type CUlaunchConfig_st = crate::mcDrvLaunchConfigExtension_st;
pub type CUmemLocation_st = crate::mcMemLocation;
pub type CUmemLocation = crate::mcMemLocation;
pub type CUmemGenericAllocationHandle = crate::mcDrvMemGenericAllocationHandle_t;
pub type CUmemAllocationProp_st = crate::mcMemAllocationProp_st;
pub type CUmemAccessDesc_st = crate::mcMemAccessDesc;

// Error spellings emitted by NVIDIA's cuda.h.
pub use crate::mcDrvError_enum_MC_ERROR_INVALID_VALUE as cudaError_enum_CUDA_ERROR_INVALID_VALUE;
pub use crate::mcDrvError_enum_MC_ERROR_NOT_READY as cudaError_enum_CUDA_ERROR_NOT_READY;
pub use crate::mcDrvError_enum_MC_ERROR_NOT_SUPPORTED as cudaError_enum_CUDA_ERROR_NOT_SUPPORTED;
pub use crate::mcDrvError_enum_MC_ERROR_PEER_ACCESS_ALREADY_ENABLED as cudaError_enum_CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED;
pub use crate::mcDrvError_enum_MC_ERROR_PEER_ACCESS_NOT_ENABLED as cudaError_enum_CUDA_ERROR_PEER_ACCESS_NOT_ENABLED;
pub use crate::mcDrvError_enum_MC_SUCCESS as cudaError_enum_CUDA_SUCCESS;

// Preserve the conventional CUDA error aliases already exposed by this crate.
pub const CUDA_SUCCESS: CUresult = crate::mcDrvError_enum_MC_SUCCESS;
pub const CUDA_ERROR_INVALID_VALUE: CUresult = crate::mcDrvError_enum_MC_ERROR_INVALID_VALUE;
pub const CUDA_ERROR_OUT_OF_MEMORY: CUresult = crate::mcDrvError_enum_MC_ERROR_OUT_OF_MEMORY;
pub const CUDA_ERROR_NOT_INITIALIZED: CUresult = crate::mcDrvError_enum_MC_ERROR_NOT_INITIALIZED;
pub const CUDA_ERROR_DEINITIALIZED: CUresult = crate::mcDrvError_enum_MC_ERROR_DEINITIALIZED;
pub const CUDA_ERROR_NO_DEVICE: CUresult = crate::mcDrvError_enum_MC_ERROR_NO_DEVICE;
pub const CUDA_ERROR_INVALID_DEVICE: CUresult = crate::mcDrvError_enum_MC_ERROR_INVALID_DEVICE;
pub const CUDA_ERROR_INVALID_IMAGE: CUresult = crate::mcDrvError_enum_MC_ERROR_INVALID_IMAGE;
pub const CUDA_ERROR_INVALID_CONTEXT: CUresult = crate::mcDrvError_enum_MC_ERROR_INVALID_CONTEXT;
pub const CUDA_ERROR_INVALID_HANDLE: CUresult = crate::mcDrvError_enum_MC_ERROR_INVALID_HANDLE;
pub const CUDA_ERROR_NOT_FOUND: CUresult = crate::mcDrvError_enum_MC_ERROR_NOT_FOUND;
pub const CUDA_ERROR_NOT_READY: CUresult = crate::mcDrvError_enum_MC_ERROR_NOT_READY;
pub const CUDA_ERROR_ILLEGAL_ADDRESS: CUresult = crate::mcDrvError_enum_MC_ERROR_ILLEGAL_ADDRESS;
pub const CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: CUresult =
    crate::mcDrvError_enum_MC_ERROR_LAUNCH_OUT_OF_RESOURCES;
pub const CUDA_ERROR_LAUNCH_TIMEOUT: CUresult = crate::mcDrvError_enum_MC_ERROR_LAUNCH_TIMEOUT;
pub const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: CUresult =
    crate::mcDrvError_enum_MC_ERROR_PEER_ACCESS_ALREADY_ENABLED;
pub const CUDA_ERROR_PEER_ACCESS_NOT_ENABLED: CUresult =
    crate::mcDrvError_enum_MC_ERROR_PEER_ACCESS_NOT_ENABLED;
pub const CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE: CUresult =
    crate::mcDrvError_enum_MC_ERROR_PRIMARY_CONTEXT_ACTIVE;
pub const CUDA_ERROR_CONTEXT_IS_DESTROYED: CUresult =
    crate::mcDrvError_enum_MC_ERROR_CONTEXT_IS_DESTROYED;
pub const CUDA_ERROR_NOT_SUPPORTED: CUresult = crate::mcDrvError_enum_MC_ERROR_NOT_SUPPORTED;
pub const CUDA_ERROR_UNKNOWN: CUresult = crate::mcDrvError_enum_MC_ERROR_UNKNOWN;

// Stream and event flags.
pub use crate::mcDrvEventFlagsEnum_MC_EVENT_DEFAULT as CUevent_flags_enum_CU_EVENT_DEFAULT;
pub use crate::mcDrvEventFlagsEnum_MC_EVENT_DISABLE_TIMING as CUevent_flags_enum_CU_EVENT_DISABLE_TIMING;
pub use crate::mcDrvEventWaitFlagsEnum_MC_EVENT_WAIT_DEFAULT as CUevent_wait_flags_enum_CU_EVENT_WAIT_DEFAULT;
pub use crate::mcDrvStreamFlags_enum_MC_STREAM_NON_BLOCKING as CUstream_flags_enum_CU_STREAM_NON_BLOCKING;

// Device attributes. A few cu-bridge names differ from CUDA beyond the prefix.
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_CLUSTERLAUNCH as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTION as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;

// Function attributes. cu-bridge exposes CUDA's original attributes by name.
pub use crate::mcFunctionAttribute_enum_MC_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES as CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;

// Extended-launch attributes and VMM constants.
pub use crate::mcLaunchAttributeID_mcLaunchAttributeClusterDimension as CUlaunchAttributeID_enum_CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
pub use crate::mcLaunchAttributeID_mcLaunchAttributeCooperative as CUlaunchAttributeID_enum_CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
pub use crate::mcMemAccessFlags_mcMemAccessFlagsProtReadWrite as CUmemAccess_flags_enum_CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
pub use crate::mcMemAllocationGranularityFlags_enum_MC_MEM_ALLOC_GRANULARITY_MINIMUM as CUmemAllocationGranularity_flags_enum_CU_MEM_ALLOC_GRANULARITY_MINIMUM;
pub use crate::mcMemAllocationType_mcMemAllocationTypePinned as CUmemAllocationType_enum_CU_MEM_ALLOCATION_TYPE_PINNED;
pub use crate::mcMemLocationType_mcMemLocationTypeDevice as CUmemLocationType_enum_CU_MEM_LOCATION_TYPE_DEVICE;

// Driver entry points. Versioned CUDA names map to cu-bridge's unversioned ABI.
pub use crate::wcuCtxDisablePeerAccess as cuCtxDisablePeerAccess;
pub use crate::wcuCtxEnablePeerAccess as cuCtxEnablePeerAccess;
pub use crate::wcuCtxGetCurrent as cuCtxGetCurrent;
pub use crate::wcuCtxSetCurrent as cuCtxSetCurrent;
pub use crate::wcuCtxSynchronize as cuCtxSynchronize;
pub use crate::wcuDeviceCanAccessPeer as cuDeviceCanAccessPeer;
pub use crate::wcuDeviceGet as cuDeviceGet;
pub use crate::wcuDeviceGetAttribute as cuDeviceGetAttribute;
pub use crate::wcuDeviceGetCount as cuDeviceGetCount;
pub use crate::wcuDeviceGetName as cuDeviceGetName;
pub use crate::wcuDevicePrimaryCtxRelease as cuDevicePrimaryCtxRelease_v2;
pub use crate::wcuDevicePrimaryCtxRetain as cuDevicePrimaryCtxRetain;
pub use crate::wcuEventCreate as cuEventCreate;
pub use crate::wcuEventDestroy as cuEventDestroy_v2;
pub use crate::wcuEventQuery as cuEventQuery;
pub use crate::wcuEventRecord as cuEventRecord;
pub use crate::wcuEventSynchronize as cuEventSynchronize;
pub use crate::wcuFuncGetAttribute as cuFuncGetAttribute;
pub use crate::wcuFuncSetAttribute as cuFuncSetAttribute;
pub use crate::wcuGetErrorName as cuGetErrorName;
pub use crate::wcuGetErrorString as cuGetErrorString;
pub use crate::wcuInit as cuInit;
pub use crate::wcuLaunchHostFunc as cuLaunchHostFunc;
pub use crate::wcuLaunchKernel as cuLaunchKernel;
pub use crate::wcuLaunchKernelEx as cuLaunchKernelEx;
pub use crate::wcuMemAddressFree as cuMemAddressFree;
pub use crate::wcuMemAddressReserve as cuMemAddressReserve;
pub use crate::wcuMemAlloc as cuMemAlloc_v2;
pub use crate::wcuMemAllocAsync as cuMemAllocAsync;
pub use crate::wcuMemAllocHost as cuMemAllocHost_v2;
pub use crate::wcuMemCreate as cuMemCreate;
pub use crate::wcuMemFree as cuMemFree_v2;
pub use crate::wcuMemFreeAsync as cuMemFreeAsync;
pub use crate::wcuMemFreeHost as cuMemFreeHost;
pub use crate::wcuMemGetAllocationGranularity as cuMemGetAllocationGranularity;
pub use crate::wcuMemGetInfo as cuMemGetInfo_v2;
pub use crate::wcuMemMap as cuMemMap;
pub use crate::wcuMemRelease as cuMemRelease;
pub use crate::wcuMemSetAccess as cuMemSetAccess;
pub use crate::wcuMemUnmap as cuMemUnmap;
pub use crate::wcuMemcpyDtoDAsync as cuMemcpyDtoDAsync_v2;
pub use crate::wcuMemcpyDtoHAsync as cuMemcpyDtoHAsync_v2;
pub use crate::wcuMemcpyHtoD as cuMemcpyHtoD_v2;
pub use crate::wcuMemcpyHtoDAsync as cuMemcpyHtoDAsync_v2;
pub use crate::wcuMemsetD8Async as cuMemsetD8Async;
pub use crate::wcuModuleGetFunction as cuModuleGetFunction;
pub use crate::wcuModuleGetGlobal as cuModuleGetGlobal_v2;
pub use crate::wcuModuleLoad as cuModuleLoad;
pub use crate::wcuModuleLoadData as cuModuleLoadData;
pub use crate::wcuModuleUnload as cuModuleUnload;
pub use crate::wcuOccupancyMaxActiveBlocksPerMultiprocessor as cuOccupancyMaxActiveBlocksPerMultiprocessor;
pub use crate::wcuStreamCreate as cuStreamCreate;
pub use crate::wcuStreamDestroy as cuStreamDestroy_v2;
pub use crate::wcuStreamSynchronize as cuStreamSynchronize;
pub use crate::wcuStreamWaitEvent as cuStreamWaitEvent;

/// Calls cu-bridge's cluster-size query with CUDA's typed launch config.
///
/// # Safety
///
/// `cluster_size`, `func`, and `config` must satisfy the CUDA Driver API
/// contract for `cuOccupancyMaxPotentialClusterSize`.
pub unsafe fn cuOccupancyMaxPotentialClusterSize(
    cluster_size: *mut std::ffi::c_int,
    func: CUfunction,
    config: *const CUlaunchConfig_st,
) -> CUresult {
    unsafe { crate::wcuOccupancyMaxPotentialClusterSize(cluster_size, func, config.cast()) }
}

/// Calls cu-bridge's active-cluster query with CUDA's typed launch config.
///
/// # Safety
///
/// `num_clusters`, `func`, and `config` must satisfy the CUDA Driver API
/// contract for `cuOccupancyMaxActiveClusters`.
pub unsafe fn cuOccupancyMaxActiveClusters(
    num_clusters: *mut std::ffi::c_int,
    func: CUfunction,
    config: *const CUlaunchConfig_st,
) -> CUresult {
    unsafe { crate::wcuOccupancyMaxActiveClusters(num_clusters, func, config.cast()) }
}

// Additional Driver API entry points used by the shared host crates. cu-bridge
// exports their unversioned `wcu*` spellings; the CUDA `_v2` names are aliases
// for the same ABI.
pub use crate::wcuCtxGetApiVersion as cuCtxGetApiVersion;
pub use crate::wcuCtxSetFlags as cuCtxSetFlags;
pub use crate::wcuDeviceGetDefaultMemPool as cuDeviceGetDefaultMemPool;
pub use crate::wcuDeviceGetUuid as cuDeviceGetUuid_v2;
pub use crate::wcuDeviceTotalMem as cuDeviceTotalMem_v2;
pub use crate::wcuEventElapsedTime as cuEventElapsedTime_v2;
pub use crate::wcuFuncSetCacheConfig as cuFuncSetCacheConfig;
pub use crate::wcuMemAdvise_v2 as cuMemAdvise_v2;
pub use crate::wcuMemAllocFromPoolAsync as cuMemAllocFromPoolAsync;
pub use crate::wcuMemAllocManaged as cuMemAllocManaged;
pub use crate::wcuMemHostAlloc as cuMemHostAlloc;
pub use crate::wcuMemPoolCreate as cuMemPoolCreate;
pub use crate::wcuMemPoolDestroy as cuMemPoolDestroy;
pub use crate::wcuMemPoolGetAttribute as cuMemPoolGetAttribute;
pub use crate::wcuMemPoolSetAttribute as cuMemPoolSetAttribute;
pub use crate::wcuMemcpyDtoD as cuMemcpyDtoD_v2;
pub use crate::wcuMemcpyDtoH as cuMemcpyDtoH_v2;
/// Prefetches managed memory using a `CUmemLocation`, which cu-bridge reaches
/// through the device id of its unversioned `wcuMemPrefetchAsync`.
///
/// # Safety
///
/// Same contract as the driver call: `devPtr`/`count` must describe a managed
/// allocation owned by the current context.
pub unsafe fn cuMemPrefetchAsync_v2(
    dev_ptr: CUdeviceptr,
    count: usize,
    location: CUmemLocation,
    _flags: ::core::ffi::c_uint,
    stream: CUstream,
) -> CUresult {
    unsafe { crate::wcuMemPrefetchAsync(dev_ptr, count, location.id, stream) }
}
pub use crate::wcuMemsetD8 as cuMemsetD8_v2;
pub use crate::wcuMulticastAddDevice as cuMulticastAddDevice;
pub use crate::wcuMulticastBindMem as cuMulticastBindMem;
pub use crate::wcuMulticastCreate as cuMulticastCreate;
pub use crate::wcuMulticastGetGranularity as cuMulticastGetGranularity;
pub use crate::wcuMulticastUnbind as cuMulticastUnbind;
pub use crate::wcuStreamAttachMemAsync as cuStreamAttachMemAsync;
pub use crate::wcuStreamBeginCapture as cuStreamBeginCapture_v2;
pub use crate::wcuStreamEndCapture as cuStreamEndCapture;
pub use crate::wcuStreamIsCapturing as cuStreamIsCapturing;

pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_CLOCK_RATE as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_CLOCK_RATE;

/// Static cu-bridge builds link the driver directly; there is no runtime
/// loader whose failure could be reported.
#[derive(Debug)]
pub enum DynLoadError {
    /// Retained for source compatibility with the dynamic-loading build.
    LoadFailed {
        names: &'static [&'static str],
        source: libloading::Error,
    },
    /// Retained for source compatibility with the dynamic-loading build.
    RuntimeTooOld {
        compile_version: u32,
        runtime_version: u32,
    },
}

impl std::fmt::Display for DynLoadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LoadFailed { names, source } => {
                write!(formatter, "failed to load any of {names:?}: {source}")
            }
            Self::RuntimeTooOld {
                compile_version,
                runtime_version,
            } => write!(
                formatter,
                "CUDA driver too old: built against {}.{} but runtime is {}.{}",
                compile_version / 1000,
                (compile_version % 1000) / 10,
                runtime_version / 1000,
                (runtime_version % 1000) / 10,
            ),
        }
    }
}

impl std::error::Error for DynLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LoadFailed { source, .. } => Some(source),
            Self::RuntimeTooOld { .. } => None,
        }
    }
}

/// Returns the runtime loader failure, if any.
///
/// cu-bridge is linked directly at build time, so no loader state exists.
pub fn cuda_driver_load_error() -> Option<&'static DynLoadError> {
    None
}

// cuRAND has no MXMACA library. These stubs keep the shared `cuda_core::api::curand`
// surface source-compatible; every call reports the unsupported status instead
// of pretending to generate random numbers.
pub type curandGenerator_t = *mut ::core::ffi::c_void;
pub type curandRngType_t = ::core::ffi::c_int;
pub type curandStatus_t = ::core::ffi::c_int;
pub const curandRngType_CURAND_RNG_PSEUDO_DEFAULT: curandRngType_t = 100;
const CURAND_STUB_ERROR: curandStatus_t = 1;

/// cuRAND is unavailable on MXMACA; always reports `CURAND_STUB_ERROR`.
///
/// # Safety
///
/// Pointer arguments are not dereferenced.
pub unsafe fn curandCreateGenerator(
    _generator: *mut curandGenerator_t,
    _rng_type: curandRngType_t,
) -> curandStatus_t {
    CURAND_STUB_ERROR
}

/// cuRAND is unavailable on MXMACA; always reports `CURAND_STUB_ERROR`.
///
/// # Safety
///
/// The handle is unused.
pub unsafe fn curandDestroyGenerator(_generator: curandGenerator_t) -> curandStatus_t {
    CURAND_STUB_ERROR
}

/// cuRAND is unavailable on MXMACA; always reports `CURAND_STUB_ERROR`.
///
/// # Safety
///
/// Pointer arguments are not dereferenced.
pub unsafe fn curandGenerateNormal(
    _generator: curandGenerator_t,
    _output: *mut f32,
    _n: usize,
    _mean: f32,
    _stddev: f32,
) -> curandStatus_t {
    CURAND_STUB_ERROR
}

/// cuRAND is unavailable on MXMACA; always reports `CURAND_STUB_ERROR`.
///
/// # Safety
///
/// Pointer arguments are not dereferenced.
pub unsafe fn curandGenerateNormalDouble(
    _generator: curandGenerator_t,
    _output: *mut f64,
    _n: usize,
    _mean: f64,
    _stddev: f64,
) -> curandStatus_t {
    CURAND_STUB_ERROR
}

/// cuRAND is unavailable on MXMACA; always reports `CURAND_STUB_ERROR`.
///
/// # Safety
///
/// Pointer arguments are not dereferenced.
pub unsafe fn curandGenerateUniform(
    _generator: curandGenerator_t,
    _output: *mut f32,
    _n: usize,
) -> curandStatus_t {
    CURAND_STUB_ERROR
}

/// cuRAND is unavailable on MXMACA; always reports `CURAND_STUB_ERROR`.
///
/// # Safety
///
/// Pointer arguments are not dereferenced.
pub unsafe fn curandGenerateUniformDouble(
    _generator: curandGenerator_t,
    _output: *mut f64,
    _n: usize,
) -> curandStatus_t {
    CURAND_STUB_ERROR
}

/// cuRAND is unavailable on MXMACA; always reports `CURAND_STUB_ERROR`.
///
/// # Safety
///
/// The handle is unused.
pub unsafe fn curandSetPseudoRandomGeneratorSeed(
    _generator: curandGenerator_t,
    _seed: ::core::ffi::c_ulonglong,
) -> curandStatus_t {
    CURAND_STUB_ERROR
}

/// cuRAND is unavailable on MXMACA; always reports `CURAND_STUB_ERROR`.
///
/// # Safety
///
/// The handle and stream are unused.
pub unsafe fn curandSetStream(_generator: curandGenerator_t, _stream: CUstream) -> curandStatus_t {
    CURAND_STUB_ERROR
}

// Type spellings used by the shared host crates. cu-bridge names the same
// underlying layouts with `mcDrv*`/`mc*` forms.
pub type CUctx_flags = crate::mcDrvCtxFlags_enum;
pub type CUevent_wait_flags = crate::mcDrvEventWaitFlagsEnum;
pub type CUfunc_cache_enum = crate::mcDrvfuncCache_enum;
pub type CUfunction_attribute_enum = crate::mcDrvFunction_attribute;
pub type CUgraph = crate::mcDrvGraph;
pub type CUmemAttach_flags = ::core::ffi::c_uint;
pub type CUmem_advise = crate::mcDrvMemoryAdvise;
pub type CUmemPool_attribute = crate::mcDrvMemPoolAttr_t;
pub type CUmemPoolProps = crate::mcDrvMemPoolProps_t;
pub type CUmemoryPool = crate::mcDrvMemPool_t;
pub type CUmulticastGranularity_flags = crate::mcMulticastGranularity_flags_enum;
pub type CUmulticastObjectProp_st = crate::mcDrvMulticastObjectProp;
pub type CUstreamCaptureMode = crate::mcStreamCaptureMode;
pub type CUstreamCaptureStatus = crate::mcStreamCaptureStatus;
pub type CUstream_flags = crate::mcDrvStreamFlags_enum;
pub type CUuuid = crate::mcDrvUuid_t;

pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_L2_CACHE_SIZE as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE;
pub use crate::mcDrvDeviceAttribute_enum_MC_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED as CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED;
pub use crate::mcDrvError_enum_MC_ERROR_INVALID_DEVICE as cudaError_enum_CUDA_ERROR_INVALID_DEVICE;
pub use crate::mcDrvError_enum_MC_ERROR_INVALID_IMAGE as cudaError_enum_CUDA_ERROR_INVALID_IMAGE;
pub use crate::mcDrvError_enum_MC_ERROR_NOT_INITIALIZED as cudaError_enum_CUDA_ERROR_NOT_INITIALIZED;
pub use crate::mcDrvError_enum_MC_ERROR_SHARED_OBJECT_INIT_FAILED as cudaError_enum_CUDA_ERROR_SHARED_OBJECT_INIT_FAILED;
pub use crate::mcDrvStreamFlags_enum_MC_STREAM_DEFAULT as CUstream_flags_enum_CU_STREAM_DEFAULT;
pub use crate::mcMemAllocationHandleType_mcMemHandleTypeNone as CUmemAllocationHandleType_enum_CU_MEM_HANDLE_TYPE_NONE;
pub use crate::mcMulticastGranularity_flags_enum_MC_MULTICAST_GRANULARITY_MINIMUM as CUmulticastGranularity_flags_enum_CU_MULTICAST_GRANULARITY_MINIMUM;
pub use crate::mcMulticastGranularity_flags_enum_MC_MULTICAST_GRANULARITY_RECOMMENDED as CUmulticastGranularity_flags_enum_CU_MULTICAST_GRANULARITY_RECOMMENDED;

/// cu-bridge exposes the launch attribute id type but not this CUDA 12.x id.
/// The value matches the CUDA enumeration so launch configs stay ABI-compatible.
pub const CUlaunchAttributeID_enum_CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION:
    crate::mcLaunchAttributeID = 6;

// cu-bridge 3.7 does not name its memory-pool attribute constants. The values
// are CUDA's; queries against unsupported attributes fail at runtime through
// the driver instead of silently returning data.
pub const CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES:
    CUmemPool_attribute = 1;
pub const CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC: CUmemPool_attribute =
    2;
pub const CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT: CUmemPool_attribute = 3;
pub const CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH: CUmemPool_attribute = 4;
pub const CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_USED_MEM_CURRENT: CUmemPool_attribute = 5;
pub const CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_USED_MEM_HIGH: CUmemPool_attribute = 6;
pub const CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: CUmemPool_attribute = 7;

// CUDA Graph and stream-memory entry points used by `cuda-async`.
pub type CUgraphExec = crate::mcDrvGraphExec;
pub use crate::mcStreamCaptureStatus_enum_mcStreamCaptureStatusNone as CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_NONE;
pub use crate::wcuGraphDestroy as cuGraphDestroy;
pub use crate::wcuGraphExecDestroy as cuGraphExecDestroy;
pub use crate::wcuGraphInstantiateWithFlags as cuGraphInstantiateWithFlags;
pub use crate::wcuGraphLaunch as cuGraphLaunch;
pub use crate::wcuGraphUpload as cuGraphUpload;
pub use crate::wcuMemHostGetDevicePointer as cuMemHostGetDevicePointer_v2;
pub use crate::wcuStreamWriteValue32 as cuStreamWriteValue32_v2;

pub use crate::mcDrvError_enum_MC_ERROR_ALREADY_ACQUIRED as cudaError_enum_CUDA_ERROR_ALREADY_ACQUIRED;
pub use crate::mcDrvError_enum_MC_ERROR_ALREADY_MAPPED as cudaError_enum_CUDA_ERROR_ALREADY_MAPPED;
pub use crate::mcDrvError_enum_MC_ERROR_ARRAY_IS_MAPPED as cudaError_enum_CUDA_ERROR_ARRAY_IS_MAPPED;
pub use crate::mcDrvError_enum_MC_ERROR_ASSERT as cudaError_enum_CUDA_ERROR_ASSERT;
pub use crate::mcDrvError_enum_MC_ERROR_CAPTURED_EVENT as cudaError_enum_CUDA_ERROR_CAPTURED_EVENT;
pub use crate::mcDrvError_enum_MC_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE as cudaError_enum_CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE;
pub use crate::mcDrvError_enum_MC_ERROR_CONTEXT_ALREADY_CURRENT as cudaError_enum_CUDA_ERROR_CONTEXT_ALREADY_CURRENT;
pub use crate::mcDrvError_enum_MC_ERROR_CONTEXT_ALREADY_IN_USE as cudaError_enum_CUDA_ERROR_CONTEXT_ALREADY_IN_USE;
pub use crate::mcDrvError_enum_MC_ERROR_CONTEXT_IS_DESTROYED as cudaError_enum_CUDA_ERROR_CONTEXT_IS_DESTROYED;
pub use crate::mcDrvError_enum_MC_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE as cudaError_enum_CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE;
pub use crate::mcDrvError_enum_MC_ERROR_DEINITIALIZED as cudaError_enum_CUDA_ERROR_DEINITIALIZED;
pub use crate::mcDrvError_enum_MC_ERROR_DEVICE_NOT_LICENSED as cudaError_enum_CUDA_ERROR_DEVICE_NOT_LICENSED;
pub use crate::mcDrvError_enum_MC_ERROR_ECC_UNCORRECTABLE as cudaError_enum_CUDA_ERROR_ECC_UNCORRECTABLE;
pub use crate::mcDrvError_enum_MC_ERROR_EXTERNAL_DEVICE as cudaError_enum_CUDA_ERROR_EXTERNAL_DEVICE;
pub use crate::mcDrvError_enum_MC_ERROR_FILE_NOT_FOUND as cudaError_enum_CUDA_ERROR_FILE_NOT_FOUND;
pub use crate::mcDrvError_enum_MC_ERROR_GRAPH_EXEC_UPDATE_FAILURE as cudaError_enum_CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
pub use crate::mcDrvError_enum_MC_ERROR_HARDWARE_STACK_ERROR as cudaError_enum_CUDA_ERROR_HARDWARE_STACK_ERROR;
pub use crate::mcDrvError_enum_MC_ERROR_HOST_MEMORY_ALREADY_REGISTERED as cudaError_enum_CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED;
pub use crate::mcDrvError_enum_MC_ERROR_HOST_MEMORY_NOT_REGISTERED as cudaError_enum_CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED;
pub use crate::mcDrvError_enum_MC_ERROR_ILLEGAL_INSTRUCTION as cudaError_enum_CUDA_ERROR_ILLEGAL_INSTRUCTION;
pub use crate::mcDrvError_enum_MC_ERROR_ILLEGAL_STATE as cudaError_enum_CUDA_ERROR_ILLEGAL_STATE;
pub use crate::mcDrvError_enum_MC_ERROR_INVALID_ADDRESS_SPACE as cudaError_enum_CUDA_ERROR_INVALID_ADDRESS_SPACE;
pub use crate::mcDrvError_enum_MC_ERROR_INVALID_GRAPHICS_CONTEXT as cudaError_enum_CUDA_ERROR_INVALID_GRAPHICS_CONTEXT;
pub use crate::mcDrvError_enum_MC_ERROR_INVALID_HANDLE as cudaError_enum_CUDA_ERROR_INVALID_HANDLE;
pub use crate::mcDrvError_enum_MC_ERROR_INVALID_KERNEL_FILE as cudaError_enum_CUDA_ERROR_INVALID_KERNEL_FILE;
pub use crate::mcDrvError_enum_MC_ERROR_INVALID_PC as cudaError_enum_CUDA_ERROR_INVALID_PC;
pub use crate::mcDrvError_enum_MC_ERROR_INVALID_RESOURCE_CONFIGURATION as cudaError_enum_CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
pub use crate::mcDrvError_enum_MC_ERROR_INVALID_RESOURCE_TYPE as cudaError_enum_CUDA_ERROR_INVALID_RESOURCE_TYPE;
pub use crate::mcDrvError_enum_MC_ERROR_INVALID_SOURCE as cudaError_enum_CUDA_ERROR_INVALID_SOURCE;
pub use crate::mcDrvError_enum_MC_ERROR_JIT_COMPILATION_DISABLED as cudaError_enum_CUDA_ERROR_JIT_COMPILATION_DISABLED;
pub use crate::mcDrvError_enum_MC_ERROR_JIT_COMPILER_NOT_FOUND as cudaError_enum_CUDA_ERROR_JIT_COMPILER_NOT_FOUND;
pub use crate::mcDrvError_enum_MC_ERROR_LAUNCH_FAILED as cudaError_enum_CUDA_ERROR_LAUNCH_FAILED;
pub use crate::mcDrvError_enum_MC_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING as cudaError_enum_CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING;
pub use crate::mcDrvError_enum_MC_ERROR_LAUNCH_OUT_OF_RESOURCES as cudaError_enum_CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
pub use crate::mcDrvError_enum_MC_ERROR_LAUNCH_TIMEOUT as cudaError_enum_CUDA_ERROR_LAUNCH_TIMEOUT;
pub use crate::mcDrvError_enum_MC_ERROR_MAP_FAILED as cudaError_enum_CUDA_ERROR_MAP_FAILED;
pub use crate::mcDrvError_enum_MC_ERROR_MISALIGNED_ADDRESS as cudaError_enum_CUDA_ERROR_MISALIGNED_ADDRESS;
pub use crate::mcDrvError_enum_MC_ERROR_MPS_CONNECTION_FAILED as cudaError_enum_CUDA_ERROR_MPS_CONNECTION_FAILED;
pub use crate::mcDrvError_enum_MC_ERROR_MPS_MAX_CLIENTS_REACHED as cudaError_enum_CUDA_ERROR_MPS_MAX_CLIENTS_REACHED;
pub use crate::mcDrvError_enum_MC_ERROR_MPS_MAX_CONNECTIONS_REACHED as cudaError_enum_CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED;
pub use crate::mcDrvError_enum_MC_ERROR_MPS_RPC_FAILURE as cudaError_enum_CUDA_ERROR_MPS_RPC_FAILURE;
pub use crate::mcDrvError_enum_MC_ERROR_MPS_SERVER_NOT_READY as cudaError_enum_CUDA_ERROR_MPS_SERVER_NOT_READY;
pub use crate::mcDrvError_enum_MC_ERROR_MXLINK_UNCORRECTABLE as cudaError_enum_CUDA_ERROR_MXLINK_UNCORRECTABLE;
pub use crate::mcDrvError_enum_MC_ERROR_NOT_MAPPED as cudaError_enum_CUDA_ERROR_NOT_MAPPED;
pub use crate::mcDrvError_enum_MC_ERROR_NOT_MAPPED_AS_ARRAY as cudaError_enum_CUDA_ERROR_NOT_MAPPED_AS_ARRAY;
pub use crate::mcDrvError_enum_MC_ERROR_NOT_MAPPED_AS_POINTER as cudaError_enum_CUDA_ERROR_NOT_MAPPED_AS_POINTER;
pub use crate::mcDrvError_enum_MC_ERROR_NOT_PERMITTED as cudaError_enum_CUDA_ERROR_NOT_PERMITTED;
pub use crate::mcDrvError_enum_MC_ERROR_NO_BINARY_FOR_GPU as cudaError_enum_CUDA_ERROR_NO_BINARY_FOR_GPU;
pub use crate::mcDrvError_enum_MC_ERROR_NO_DEVICE as cudaError_enum_CUDA_ERROR_NO_DEVICE;
pub use crate::mcDrvError_enum_MC_ERROR_OPERATING_SYSTEM as cudaError_enum_CUDA_ERROR_OPERATING_SYSTEM;
pub use crate::mcDrvError_enum_MC_ERROR_OUT_OF_MEMORY as cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY;
pub use crate::mcDrvError_enum_MC_ERROR_PEER_ACCESS_UNSUPPORTED as cudaError_enum_CUDA_ERROR_PEER_ACCESS_UNSUPPORTED;
pub use crate::mcDrvError_enum_MC_ERROR_PRIMARY_CONTEXT_ACTIVE as cudaError_enum_CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE;
pub use crate::mcDrvError_enum_MC_ERROR_PROFILER_ALREADY_STARTED as cudaError_enum_CUDA_ERROR_PROFILER_ALREADY_STARTED;
pub use crate::mcDrvError_enum_MC_ERROR_PROFILER_ALREADY_STOPPED as cudaError_enum_CUDA_ERROR_PROFILER_ALREADY_STOPPED;
pub use crate::mcDrvError_enum_MC_ERROR_PROFILER_DISABLED as cudaError_enum_CUDA_ERROR_PROFILER_DISABLED;
pub use crate::mcDrvError_enum_MC_ERROR_PROFILER_NOT_INITIALIZED as cudaError_enum_CUDA_ERROR_PROFILER_NOT_INITIALIZED;
pub use crate::mcDrvError_enum_MC_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND as cudaError_enum_CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND;
pub use crate::mcDrvError_enum_MC_ERROR_STREAM_CAPTURE_IMPLICIT as cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_IMPLICIT;
pub use crate::mcDrvError_enum_MC_ERROR_STREAM_CAPTURE_INVALIDATED as cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
pub use crate::mcDrvError_enum_MC_ERROR_STREAM_CAPTURE_ISOLATION as cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_ISOLATION;
pub use crate::mcDrvError_enum_MC_ERROR_STREAM_CAPTURE_MERGE as cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_MERGE;
pub use crate::mcDrvError_enum_MC_ERROR_STREAM_CAPTURE_UNJOINED as cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_UNJOINED;
pub use crate::mcDrvError_enum_MC_ERROR_STREAM_CAPTURE_UNMATCHED as cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_UNMATCHED;
pub use crate::mcDrvError_enum_MC_ERROR_STREAM_CAPTURE_UNSUPPORTED as cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
pub use crate::mcDrvError_enum_MC_ERROR_STREAM_CAPTURE_WRONG_THREAD as cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD;
pub use crate::mcDrvError_enum_MC_ERROR_STUB_LIBRARY as cudaError_enum_CUDA_ERROR_STUB_LIBRARY;
pub use crate::mcDrvError_enum_MC_ERROR_SYSTEM_DRIVER_MISMATCH as cudaError_enum_CUDA_ERROR_SYSTEM_DRIVER_MISMATCH;
pub use crate::mcDrvError_enum_MC_ERROR_SYSTEM_NOT_READY as cudaError_enum_CUDA_ERROR_SYSTEM_NOT_READY;
pub use crate::mcDrvError_enum_MC_ERROR_TIMEOUT as cudaError_enum_CUDA_ERROR_TIMEOUT;
pub use crate::mcDrvError_enum_MC_ERROR_TOO_MANY_PEERS as cudaError_enum_CUDA_ERROR_TOO_MANY_PEERS;
pub use crate::mcDrvError_enum_MC_ERROR_UNKNOWN as cudaError_enum_CUDA_ERROR_UNKNOWN;
pub use crate::mcDrvError_enum_MC_ERROR_UNMAP_FAILED as cudaError_enum_CUDA_ERROR_UNMAP_FAILED;
pub use crate::mcDrvError_enum_MC_ERROR_UNSUPPORTED_EXEC_AFFINITY as cudaError_enum_CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY;
pub use crate::mcDrvError_enum_MC_ERROR_UNSUPPORTED_KERNEL_VERSION as cudaError_enum_CUDA_ERROR_UNSUPPORTED_KERNEL_VERSION;
pub use crate::mcStreamWaitValue_flags_enum_MC_STREAM_WAIT_VALUE_AND as CUstreamWaitValue_flags_enum_CU_STREAM_WAIT_VALUE_AND;
pub use crate::mcStreamWaitValue_flags_enum_MC_STREAM_WAIT_VALUE_EQ as CUstreamWaitValue_flags_enum_CU_STREAM_WAIT_VALUE_EQ;
pub use crate::mcStreamWaitValue_flags_enum_MC_STREAM_WAIT_VALUE_GEQ as CUstreamWaitValue_flags_enum_CU_STREAM_WAIT_VALUE_GEQ;
pub use crate::wcuStreamWaitValue32 as cuStreamWaitValue32_v2;

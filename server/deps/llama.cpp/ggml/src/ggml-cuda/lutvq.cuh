#pragma once
// Runtime decode & fused MoE matvec support for GGML_TYPE_LUCE_LUTVQ (108):
// Lucechip L=10 shift-register trellis LUT-VQ (LuceDS41).
//
// The 3D weight tensor (`blk.{L}.ffn_{part}_exps.weight`) holds the contiguous
// EXP_BIAS=-27 FP16 supergroup scales (2 bytes / 256 weights). Variable-length
// packed trellis codes, 32-byte per-expert descriptors, Direct 1024xD INT8 LUTs,
// and Q256 Rademacher signs live in the per-tensor device registry keyed by the
// scales tensor's base pointer (matching rocmfp2_mix.cu).

#include "common.cuh"

// Maximum token batch width for which GGML_TYPE_LUCE_LUTVQ MUL_MAT_ID nodes
// are eligible for CUDA/HIP graph capture (covers decode and spec-decode verify).
static constexpr int LUTVQ_GRAPH_MAX_TOKENS = 16;

// Monotonic generation bumped on every LUT-VQ registry install/replace/unregister.
// Tracked by ggml_cuda_graph so cached CUDA/HIP graphs invalidate cleanly if
// companion slabs are re-registered or torn down.
uint64_t ggml_cuda_lutvq_registry_generation();
void ggml_cuda_lutvq_registry_lock();
void ggml_cuda_lutvq_registry_unlock();

// Unrotated FP16 dequantization of one expert slice (W_rot @ Q256^T) for generic
// ggml fallback paths (`ggml_get_to_fp16_cuda`).
GGML_BACKEND_API void dequantize_lutvq_to_fp16_cuda(const void * vx, half * y, int64_t k, cudaStream_t stream);

// Fast rotated-X 2D expert-slice matmul (`GGML_OP_MUL_MAT`) avoiding weight FWHTs:
// computes (X @ Q256) @ W_rot^T via F16 GEMM with F32 accumulation. Rotated F32
// coordinates are clamped to finite binary16 [-65504, 65504] before narrowing so
// extreme finite inputs cannot overflow to Inf -> 0*Inf = NaN.
// Returns false if `src0` is unregistered or layout is outside the fast path.
bool ggml_cuda_lutvq_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

// Stream-sync-free MoE matmul (`GGML_OP_MUL_MAT_ID`) for GGML_TYPE_LUCE_LUTVQ.
// For decode/verify (`n_tokens < 32`), applies Q256 FWHT + ROT Q8 activation
// prep once per input row and computes exact ROT Q8 + TW=8 integer dot products
// with Direct 1024xD INT8 LUTs. For prefill (`n_tokens >= 32` on RDNA3/4 when
// `LUCE_LUTVQ_WMMA_PREFILL` is enabled), uses rotated FP16 activations + fused
// WMMA FP16->FP32 accumulation (clamping extreme rotated inputs to finite FP16).
// Returns false if `src0->data` is not registered.
bool ggml_cuda_lutvq_mul_mat_id(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst);

// Stream-sync-free fused Gate + Up + SwiGLU_DS4 MoE matmul in one activation prep
// and one fused kernel launch (exact ROT Q8 + TW=8 for decode/verify; fused
// register-resident WMMA FP16->FP32 on RDNA3/4 for prefill `n_tokens >= 32`).
// Shares rotated activations between gate and up even when gate and up use
// different per-expert LUT-VQ modes.
// Returns false unless both `up->src[0]` and `gate->src[0]` are registered with
// matching shapes and Q256 rotation signs.
bool ggml_cuda_lutvq_mul_mat_id_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate,
        const ggml_tensor * up,
        ggml_tensor * glu);

// True if `vx` is a registered GGML_TYPE_LUCE_LUTVQ tensor base or valid expert slice.
bool ggml_cuda_lutvq_registered(const void * vx);
bool ggml_cuda_lutvq_registered_slice(const void * vx);

// Shared eligibility predicate for `ggml_backend_cuda_device_supports_op` and runtime dispatch.
bool ggml_cuda_lutvq_supports_op(int device, const ggml_tensor * op);

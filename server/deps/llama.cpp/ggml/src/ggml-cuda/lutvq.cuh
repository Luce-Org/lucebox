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

// Unrotated FP16 dequantization of one expert slice (W_rot @ Q256^T) for generic
// ggml fallback paths (`ggml_get_to_fp16_cuda`).
GGML_BACKEND_API void dequantize_lutvq_to_fp16_cuda(const void * vx, half * y, int64_t k, cudaStream_t stream);

// Stream-sync-free MoE matmul (`GGML_OP_MUL_MAT_ID`) for GGML_TYPE_LUCE_LUTVQ.
// Applies Q256 FWHT + ROT Q8 activation prep once per input row, then computes
// exact ROT Q8 + TW=8 integer dot products with Direct 1024xD INT8 LUTs.
// Handles all batch sizes (decode, verify, prefill) without host sync.
// Returns false if `src0->data` is not registered.
bool ggml_cuda_lutvq_mul_mat_id(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst);

// Stream-sync-free fused Gate + Up + SwiGLU_DS4 MoE matmul in one activation prep
// and one fused kernel launch. Shares the ROT Q8 quantized activations between
// gate and up even when gate and up use different per-expert LUT-VQ modes.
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

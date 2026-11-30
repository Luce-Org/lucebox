#pragma once
#include "common.cuh"

// GGML_OP_HC_BOUNDARY: fused hyper-connection boundary (K1+K2, see hc-boundary.cu), two launches, T <= 8 rows.
void ggml_cuda_op_hc_boundary(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// The kernels carry the qwen4exp HC shape as compile-time constants; everything else (T, geometry) is runtime.
bool ggml_cuda_hc_boundary_shape_ok(int64_t n_embd, int64_t hc, int64_t lr);

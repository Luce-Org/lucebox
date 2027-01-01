#pragma once

#include "common.cuh"

bool ggml_cuda_paged_attn_supported(const ggml_tensor * dst);

bool ggml_backend_cuda_halo_split_attn_active(void);

void ggml_cuda_paged_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

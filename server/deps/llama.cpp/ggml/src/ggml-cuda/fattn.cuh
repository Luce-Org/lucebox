#include "common.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_ds4_mla_paged_batch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

#if defined(GGML_USE_HIP)
bool ggml_cuda_fattn_rdna_wmma_supported_ext(int device, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_rdna_wmma_gated(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              const ggml_tensor * gate_src, ggml_tensor * final_dst);
#endif

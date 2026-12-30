#include "common.cuh"

#define MMVF_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVF kernels.

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

bool ggml_cuda_should_use_mmvf(enum ggml_type type, int cc, const int64_t * src0_ne, const size_t * src0_nb, int64_t ne11);
bool ggml_cuda_mmvf_narrow_f16_enabled();

// The block size MMVF launches with for this shape (see mmvf.cu).
int ggml_cuda_mmvf_block_size(int device, int64_t ncols, int64_t nrows, int64_t ncols_dst, bool f16_half_acc);

// Two products of F32 weights with F32 activations in one launch (HIP; the GDN step's HC inject and its stacked
// alpha/beta gates): each row keeps the bits of its own mul_mat_vec_f launch. The two may read different activations
// and row lengths; ggml_cuda_mmvf_twin_ok says whether a pair qualifies (shapes, strides, the same width and the same
// MMVF block size). The caller makes sure neither reads the other's output.
bool ggml_cuda_mmvf_twin_ok(int device, const ggml_tensor * a, const ggml_tensor * b);
void ggml_cuda_mul_mat_vec_f_twin(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b);

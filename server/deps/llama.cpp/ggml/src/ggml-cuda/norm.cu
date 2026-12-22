#include "norm.cuh"
#include "unary.cuh"
#include <climits>
#include <cmath>
#include <cstdint>

#if defined(GGML_HIP_DS4V_VISION)
bool ggml_hip_vision_norm_capable(int device) {
    const auto & info = ggml_cuda_info();
    return device >= 0 && device < info.device_count && info.devices[device].warp_size == 32;
}

bool ggml_hip_vision_norm_supported(int device, const ggml_tensor * op) {
    if (!ggml_hip_vision_norm_capable(device) || !op || op->op != GGML_OP_RMS_NORM_VISION_F32 ||
        !op->src[0] || op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(op) || !ggml_is_contiguous(op->src[0]) ||
        !ggml_are_same_shape(op, op->src[0]) || op->ne[0] != 1024 || op->ne[1] < 16 ||
        op->ne[1] > INT_MAX/1024 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    float eps;
    memcpy(&eps, op->op_params, sizeof(eps));
    return std::isfinite(eps) && eps >= 0.0f;
}

// PyTorch 3d3aa833db84eed6b7f5595cb5f162c2f78300a4, aten/src/ATen/native/cuda/
// Reduce.cuh:499-557,655-668: four input accumulators and ascending ROCm shuffles.
// With contiguous width1024 and >=16 rows the source uses one wave32 per row.
static __global__ void rms_norm_vision_f32(const float * x, float * dst, int rows, float eps) {
    const int row = blockIdx.x * 16 + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= rows) {
        return;
    }
    float a[4] = {0, 0, 0, 0};
    for (int k = 0; k < 8; ++k) {
        for (int j = 0; j < 4; ++j) {
            const float xi = x[row*1024 + 4*(lane + 32*k) + j];
            volatile float squared = xi*xi; // source materializes F32 square before mean
            a[j] = a[j] + squared;
        }
    }
    float sum = ((a[0] + a[1]) + a[2]) + a[3];
    for (int offset = 1; offset < 32; offset *= 2) {
        sum = sum + __shfl_down(sum, offset, 32);
    }
    sum = __shfl(sum, 0, 32);
    const float mean = sum * (1.0f/1024.0f);
    // Same pinned Torch UnaryOpsKernel.cu:78-80 calls global ::rsqrt. Its ROCm
    // overload promotes float to double; keep the verified promotion explicitly.
    const float scale = static_cast<float>(::rsqrt(static_cast<double>(mean + eps)));
    for (int col = lane; col < 1024; col += 32) {
        dst[row*1024 + col] = x[row*1024 + col] * scale;
    }
}

void ggml_hip_vision_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_hip_vision_norm_supported(ctx.device, dst));
    float eps;
    memcpy(&eps, dst->op_params, sizeof(eps));
    const int rows = static_cast<int>(dst->ne[1]);
    rms_norm_vision_f32<<<(rows + 15)/16, dim3(32, 16), 0, ctx.stream()>>>(
        static_cast<const float *>(dst->src[0]->data), static_cast<float *>(dst->data), rows, eps);
    CUDA_CHECK(cudaGetLastError());
    ++ctx.vision_norm_launches;
}
#endif

template <int block_size>
static __global__ void norm_f32(
        const float * x, float * dst, const int ncols, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float2 mean_var = make_float2(0.0f, 0.0f);

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        mean_var.x += xi;
        mean_var.y += xi * xi;
    }

    // sum up partial sums
    extern __shared__ float2 s_sum2[];
    mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = (x[col] - mean) * inv_std;
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);   // own slots: the mean's reduction may still be reading s_sum (upstream #26385)

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

// do_gate: the product is then multiplied by sigmoid(gate) (the GDN output gate, one multiply as in
// unary_gated_op_kernel); gate has x's shape and its own strides.
template <int block_size, bool do_multiply = false, bool do_add = false, bool do_q8 = false, bool do_gate = false>
static __global__ void rms_norm_f32(const float * x,
                                    float *       dst,
                                    const int     ncols,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    block_q8_1 *  q8                   = nullptr,
                                    const int     ncols_q8             = 0,
                                    const float * gate                 = nullptr,
                                    const int64_t gate_stride_row      = 0,
                                    const int64_t gate_stride_channel  = 0,
                                    const int64_t gate_stride_sample   = 0) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_gate || (do_multiply && !do_add), "the gate is fused with rms_norm * w only");

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    if constexpr (do_multiply) {
        const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
        const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
        const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
        mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
    }

    if constexpr (do_gate) {
        gate += sample*gate_stride_sample + channel*gate_stride_channel + row*gate_stride_row;
    }

    if constexpr (do_add) {
        const int add_row     = fastmodulo(row, add_nrows_packed);
        const int add_channel = fastmodulo(channel, add_nchannels_packed);
        const int add_sample  = fastmodulo(sample, add_nsamples_packed);
        add += add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
    }

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    // sum up partial sums
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    if constexpr (do_q8) {
        // The output's q8_1 form as quantize_q8_1 writes it for MMVQ (rows
        // padded with zero blocks to ncols_q8): a warp holds one 32-wide
        // block, reduced in the same butterfly order.
        static_assert(do_multiply && !do_add, "q8 output is fused with rms_norm * w only");
        block_q8_1 * yrow = q8 + (int64_t) ((sample*nchannels + channel)*nrows + row) * (ncols_q8 / QK8_1);
        for (int col = tid; col < ncols_q8; col += block_size) {
            float v = 0.0f;
            if (col < ncols) {
                const int mul_col = fastmodulo(col, mul_ncols_packed);
                v                 = scale * x[col] * mul[mul_col];
                if constexpr (do_gate) {
                    v = ggml_cuda_op_sigmoid_single(gate[col]) * v;
                }
                dst[col]          = v;
            }
            float amax = fabsf(v);
            float sum  = v;
            amax = warp_reduce_max<QK8_1>(amax);
            sum  = warp_reduce_sum<QK8_1>(sum);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
            yrow[col / QK8_1].qs[col % QK8_1] = q;
            if (col % QK8_1 == 0) {
                yrow[col / QK8_1].ds = make_half2(d, sum);
            }
        }
        return;
    }
    for (int col = tid; col < ncols; col += block_size) {
        if constexpr (do_multiply && do_add) {
            const int mul_col = fastmodulo(col, mul_ncols_packed);
            const int add_col = fastmodulo(col, add_ncols_packed);
            dst[col]          = scale * x[col] * mul[mul_col] + add[add_col];
        } else if constexpr (do_gate) {
            const int mul_col = fastmodulo(col, mul_ncols_packed);
            const float v     = scale * x[col] * mul[mul_col];
            dst[col]          = ggml_cuda_op_sigmoid_single(gate[col]) * v;
        } else if constexpr (do_multiply) {
            const int mul_col = fastmodulo(col, mul_ncols_packed);
            dst[col]          = scale * x[col] * mul[mul_col];
        } else {
            dst[col] = scale * x[col];
        }
    }
}

// Preserve the two-op RMS_NORM -> SCALE rounding, including the intermediate
// F32 product. Algebraically collapsing this into rsqrt(sum + eps) changes bits.
static __global__ void rms_norm_scale_f32(
        const float * x, float * dst, int ncols,
        int64_t stride_row, int64_t stride_channel, int64_t stride_sample,
        float eps, float post_scale, float bias) {
    x += blockIdx.z * stride_sample + blockIdx.y * stride_channel + blockIdx.x * stride_row;
    dst += ((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * (int64_t) ncols;
    float sum = 0.0f;
    for (int col = threadIdx.x; col < ncols; col += 128) {
        const float xi = x[col];
        sum += xi * xi;
    }
    // The 128-wide input leaves four zero warps in the original 256-thread
    // kernel. Omitting those warps preserves its two-stage reduction tree.
    extern __shared__ float s_sum[];
    sum = block_reduce<block_reduce_method::SUM, 128>(sum, s_sum);
    const float scale = rsqrtf(sum / ncols + eps);
    for (int col = threadIdx.x; col < ncols; col += 128) {
        const float normalized = __fmul_rn(scale, x[col]);
        dst[col] = post_scale * normalized + bias;
    }
}

extern "C" { GGML_BACKEND_API int ggml_cuda_test_rms_norm_scale(const float * x, float * dst, int ncols, int nrows,
        int nchannels, int nsamples, int64_t stride_row, int64_t stride_channel, int64_t stride_sample, float eps,
        float post_scale, float bias, void * stream) {
    if (!x || !dst || ncols <= 0 || nrows <= 0 || nchannels <= 0 || nsamples <= 0) return 0;
    rms_norm_scale_f32<<<dim3(nrows, nchannels, nsamples), 128, 32 * sizeof(float), (cudaStream_t) stream>>>(
        x, dst, ncols, stride_row, stride_channel, stride_sample, eps, post_scale, bias);
    return cudaGetLastError() == cudaSuccess;
} }

void ggml_cuda_op_rms_norm_scale(ggml_backend_cuda_context & ctx, ggml_tensor * norm, ggml_tensor * scale) {
    const ggml_tensor * x = norm->src[0];
    float eps, params[2];
    memcpy(&eps, norm->op_params, sizeof(eps));
    memcpy(params, scale->op_params, sizeof(params));
    const dim3 grid(x->ne[1], x->ne[2], x->ne[3]);
    rms_norm_scale_f32<<<grid, 128, 32 * sizeof(float), ctx.stream()>>>(
        (const float *) x->data, (float *) scale->data, x->ne[0],
        x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), x->nb[3] / sizeof(float),
        eps, params[0], params[1]);
}

// dflash: residual add fused into the following rms_norm * weight.
//   sum = a + b            (written to sum_out; it is the next residual)
//   dst = rms_norm(sum) * w
// All of a, b, sum_out, dst are contiguous [ncols, R]; w is [ncols].
template <int block_size, bool do_q8 = false>
static __global__ void add_rms_norm_mul_f32(const float * __restrict__ a,
                                            const float * __restrict__ b,
                                            float *       __restrict__ sum_out,
                                            float *       __restrict__ dst,
                                            const float * __restrict__ w,
                                            const int     ncols,
                                            const float   eps,
                                            block_q8_1 *  __restrict__ q8 = nullptr,
                                            const int     ncols_q8 = 0) {
    const int64_t row = blockIdx.x;
    const int     tid = threadIdx.x;

    a       += row * ncols;
    b       += row * ncols;
    sum_out += row * ncols;
    dst     += row * ncols;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float s = a[col] + b[col];
        sum_out[col] = s;
        tmp += s * s;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    if constexpr (do_q8) {
        block_q8_1 * yrow = q8 + row * (ncols_q8 / QK8_1);
        for (int col = tid; col < ncols_q8; col += block_size) {
            float v = 0.0f;
            if (col < ncols) {
                v = scale * sum_out[col] * w[col];
                dst[col] = v;
            }
            float amax = fabsf(v);
            float sum  = v;
            amax = warp_reduce_max<QK8_1>(amax);
            sum  = warp_reduce_sum<QK8_1>(sum);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
            yrow[col / QK8_1].qs[col % QK8_1] = q;
            if (col % QK8_1 == 0) {
                yrow[col / QK8_1].ds = make_half2(d, sum);
            }
        }
        return;
    }
    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale * sum_out[col] * w[col];
    }
}

static void add_rms_norm_mul_f32_cuda(const float * a, const float * b, float * sum_out, float * dst,
                                      const float * w, const int ncols, const int64_t nrows,
                                      const float eps, block_q8_1 * q8, const int ncols_q8,
                                      cudaStream_t stream) {
    const dim3 blocks_num(nrows, 1, 1);
    if (q8 != nullptr) {
        GGML_ASSERT(ncols % QK8_1 == 0 && ncols_q8 % QK8_1 == 0 && ncols_q8 >= ncols);
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            add_rms_norm_mul_f32<256, true><<<blocks_num, block_dims, 32 * sizeof(float), stream>>>(a, b, sum_out, dst, w, ncols, eps, q8, ncols_q8);
        } else {
            const dim3 block_dims(1024, 1, 1);
            add_rms_norm_mul_f32<1024, true><<<blocks_num, block_dims, 32 * sizeof(float), stream>>>(a, b, sum_out, dst, w, ncols, eps, q8, ncols_q8);
        }
        return;
    }
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        add_rms_norm_mul_f32<256, false><<<blocks_num, block_dims, 32 * sizeof(float), stream>>>(a, b, sum_out, dst, w, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        add_rms_norm_mul_f32<1024, false><<<blocks_num, block_dims, 32 * sizeof(float), stream>>>(a, b, sum_out, dst, w, ncols, eps);
    }
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum(sum_xx);
    sum_xg = warp_reduce_sum(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    // sum up partial sums
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
    const float scale = rsqrtf(fmaxf(tmp, eps * eps));

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale * x[col];
    }
}

static void norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float2): 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

static void rms_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        rms_norm_f32<256, false><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_f32<1024, false><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    }
}

static void rms_norm_mul_f32_cuda(const float *  x,
                                  const float *  mul,
                                  const float *  add,
                                  float *        dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream,
                                  block_q8_1 *   q8 = nullptr,
                                  const int      ncols_q8 = 0) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (mul == nullptr) {
        rms_norm_f32_cuda(x, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    if (add == nullptr) {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
        const uint3 z = make_uint3(0, 0, 0);
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            if (q8) {
                rms_norm_f32<256, true, false, true><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(
                    x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                    mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                    nullptr, 0, 0, 0, z, z, z, z, q8, ncols_q8);
            } else {
                rms_norm_f32<256, true><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(
                    x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                    mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed);
            }
        } else {
            const dim3 block_dims(1024, 1, 1);
            if (q8) {
                rms_norm_f32<1024, true, false, true><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(
                    x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                    mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                    nullptr, 0, 0, 0, z, z, z, z, q8, ncols_q8);
            } else {
                rms_norm_f32<1024, true><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(
                    x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                    mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed);
            }
        }
    } else {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            rms_norm_f32<256, true, true><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed);
        } else {
            const dim3 block_dims(1024, 1, 1);
            rms_norm_f32<1024, true, true><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed);
        }
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        l2_norm_f32<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        l2_norm_f32<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor,
                                 void * q8_out, int ncols_q8) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float * src0_d = (const float *) rms_norm_src->data;
    const float * mul_d = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_d = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float * dst_d = (float *) mul_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    rms_norm_mul_f32_cuda(src0_d, mul_d, nullptr, dst_d,
                          ne00, ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ 0, 0, 0,
                          0, 0, 0, 0,
                          eps, stream, (block_q8_1 *) q8_out, ncols_q8);
}

template <int block_size>
static void rms_norm_gated_f32_cuda(const float * x, const float * mul, const float * gate, float * dst,
                                    const int ncols, const dim3 blocks_num,
                                    const int64_t s01, const int64_t s02, const int64_t s03,
                                    const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
                                    const uint3 mul_ncols, const uint3 mul_nrows, const uint3 mul_nchannels,
                                    const uint3 mul_nsamples,
                                    const int64_t gate_s01, const int64_t gate_s02, const int64_t gate_s03,
                                    const float eps, block_q8_1 * q8, const int ncols_q8, cudaStream_t stream) {
    const dim3 block_dims(block_size, 1, 1);
    const size_t smem = block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0;
    const uint3 z = make_uint3(0, 0, 0);
    if (q8) {
        rms_norm_f32<block_size, true, false, true, true><<<blocks_num, block_dims, smem, stream>>>(
            x, dst, ncols, s01, s02, s03, eps, mul, mul_s01, mul_s02, mul_s03, mul_ncols, mul_nrows, mul_nchannels,
            mul_nsamples, nullptr, 0, 0, 0, z, z, z, z, q8, ncols_q8, gate, gate_s01, gate_s02, gate_s03);
    } else {
        rms_norm_f32<block_size, true, false, false, true><<<blocks_num, block_dims, smem, stream>>>(
            x, dst, ncols, s01, s02, s03, eps, mul, mul_s01, mul_s02, mul_s03, mul_ncols, mul_nrows, mul_nchannels,
            mul_nsamples, nullptr, 0, 0, 0, z, z, z, z, nullptr, 0, gate, gate_s01, gate_s02, gate_s03);
    }
}

void ggml_cuda_op_rms_norm_gated(ggml_backend_cuda_context & ctx, ggml_tensor * norm, ggml_tensor * mul_tensor,
                                 ggml_tensor * sig, ggml_tensor * gated, void * q8_out, int ncols_q8) {
    const ggml_tensor * x    = norm->src[0];
    const ggml_tensor * w    = mul_tensor->src[0] == norm ? mul_tensor->src[1] : mul_tensor->src[0];
    const ggml_tensor * gate = sig->src[0];
    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));

    GGML_ASSERT(x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32);
    GGML_ASSERT(gated->type == GGML_TYPE_F32 && ggml_is_contiguous(gated));
    GGML_ASSERT(x->nb[0] == sizeof(float) && w->nb[0] == sizeof(float) && gate->nb[0] == sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int ncols = x->ne[0];
    const dim3 blocks_num(x->ne[1], x->ne[2], x->ne[3]);
    const size_t ts = sizeof(float);
    const uint3 mul_ncols     = init_fastdiv_values(w->ne[0]);
    const uint3 mul_nrows     = init_fastdiv_values(w->ne[1]);
    const uint3 mul_nchannels = init_fastdiv_values(w->ne[2]);
    const uint3 mul_nsamples  = init_fastdiv_values(w->ne[3]);
    // the same block size rms_norm_mul_f32_cuda picks, so the reduction matches the unfused norm
    if (ncols < 1024) {
        rms_norm_gated_f32_cuda<256>((const float *) x->data, (const float *) w->data, (const float *) gate->data,
            (float *) gated->data, ncols, blocks_num, x->nb[1]/ts, x->nb[2]/ts, x->nb[3]/ts,
            w->nb[1]/ts, w->nb[2]/ts, w->nb[3]/ts, mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
            gate->nb[1]/ts, gate->nb[2]/ts, gate->nb[3]/ts, eps, (block_q8_1 *) q8_out, ncols_q8, ctx.stream());
    } else {
        rms_norm_gated_f32_cuda<1024>((const float *) x->data, (const float *) w->data, (const float *) gate->data,
            (float *) gated->data, ncols, blocks_num, x->nb[1]/ts, x->nb[2]/ts, x->nb[3]/ts,
            w->nb[1]/ts, w->nb[2]/ts, w->nb[3]/ts, mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
            gate->nb[1]/ts, gate->nb[2]/ts, gate->nb[3]/ts, eps, (block_q8_1 *) q8_out, ncols_q8, ctx.stream());
    }
}

// dflash: ADD (residual) + RMS_NORM + MUL in one launch. `add_tensor` is the
// residual add node (its output is materialized), `rms_tensor` is elided,
// `mul_tensor` receives the normalized * weight result.
void ggml_cuda_op_add_rms_norm_mul_fused(ggml_backend_cuda_context & ctx,
                                         ggml_tensor *               add_tensor,
                                         ggml_tensor *               rms_tensor,
                                         ggml_tensor *               mul_tensor,
                                         void *                      q8_out,
                                         int                         ncols_q8) {
    const ggml_tensor * a = add_tensor->src[0];
    const ggml_tensor * b = add_tensor->src[1];
    const ggml_tensor * w = (mul_tensor->src[0] == rms_tensor) ? mul_tensor->src[1] : mul_tensor->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_tensor->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    GGML_ASSERT(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32 && mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(w));
    GGML_ASSERT(ggml_is_contiguous(add_tensor) && ggml_is_contiguous(mul_tensor));
    GGML_ASSERT(ggml_are_same_shape(a, b) && ggml_are_same_shape(a, add_tensor) && ggml_are_same_shape(a, mul_tensor));
    GGML_ASSERT(w->ne[0] == a->ne[0] && ggml_nelements(w) == a->ne[0]);

    const int     ncols = (int) a->ne[0];
    const int64_t nrows = ggml_nrows(a);

    add_rms_norm_mul_f32_cuda((const float *) a->data, (const float *) b->data,
                              (float *) add_tensor->data, (float *) mul_tensor->data,
                              (const float *) w->data, ncols, nrows, eps,
                              (block_q8_1 *) q8_out, ncols_q8, ctx.stream());
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_d  = (const float *) rms_norm_src->data;
    const float *       mul_d   = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d   = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_d   = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const float *       add_d   = nullptr;
    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_d   = (float *) add_tensor->src[1]->data;
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_d   = (float *) add_tensor->src[0]->data;
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float *      dst_d  = (float *) add_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_mul_f32_cuda(src0_d, mul_d,add_d,dst_d,
                          ne00,ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ add_s01, add_s02, add_s03,
                          add_ncols, add_nrows, add_nchannels, add_nsamples,
                          eps, stream);
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

template <int block_size, bool REG_CACHE>
static __global__ void rms_norm_mul_add_rms_norm_mul_f32(
        const float * __restrict__ x,
        const float * __restrict__ w1,
        const float * __restrict__ residual,
        float *       __restrict__ add_out,
        const float * __restrict__ w2,
        float *       __restrict__ dst,
        const int ncols,
        const float eps1,
        const float eps2) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    x        += row * ncols;
    residual += row * ncols;
    add_out  += row * ncols;
    dst      += row * ncols;

    __shared__ float s_sum[32];
    if constexpr (REG_CACHE) {
        float v[8];
        float ss1 = 0.0f;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int col = tid + it * block_size;
            if (col < ncols) {
                const float xi = x[col];
                v[it] = xi;
                ss1 += xi * xi;
            }
        }
        ss1 = block_reduce<block_reduce_method::SUM, block_size>(ss1, s_sum);
        const float scale1 = rsqrtf(ss1 / ncols + eps1);

        float ss2 = 0.0f;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int col = tid + it * block_size;
            if (col < ncols) {
                const float res = (scale1 * v[it]) * w1[col] + residual[col];
                add_out[col] = res;
                v[it] = res;
                ss2 += res * res;
            }
        }
        __syncthreads();
        ss2 = block_reduce<block_reduce_method::SUM, block_size>(ss2, s_sum);
        const float scale2 = rsqrtf(ss2 / ncols + eps2);
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int col = tid + it * block_size;
            if (col < ncols) {
                dst[col] = (scale2 * v[it]) * w2[col];
            }
        }
    } else {
        float ss1 = 0.0f;
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = x[col];
            ss1 += xi * xi;
        }
        ss1 = block_reduce<block_reduce_method::SUM, block_size>(ss1, s_sum);
        const float scale1 = rsqrtf(ss1 / ncols + eps1);

        float ss2 = 0.0f;
        for (int col = tid; col < ncols; col += block_size) {
            const float res = (scale1 * x[col]) * w1[col] + residual[col];
            add_out[col] = res;
            ss2 += res * res;
        }
        __syncthreads();
        ss2 = block_reduce<block_reduce_method::SUM, block_size>(ss2, s_sum);
        const float scale2 = rsqrtf(ss2 / ncols + eps2);
        for (int col = tid; col < ncols; col += block_size) {
            dst[col] = (scale2 * add_out[col]) * w2[col];
        }
    }
}

void ggml_cuda_op_rms_norm_mul_add_rms_norm_mul(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * norm1, ggml_tensor * mul1, ggml_tensor * add,
        ggml_tensor * norm2, ggml_tensor * mul2) {
    const ggml_tensor * x = norm1->src[0];
    const ggml_tensor * w1 = (mul1->src[0] == norm1) ? mul1->src[1] : mul1->src[0];
    const ggml_tensor * residual = (add->src[0] == mul1) ? add->src[1] : add->src[0];
    const ggml_tensor * w2 = (mul2->src[0] == norm2) ? mul2->src[1] : mul2->src[0];
    float eps1 = 0.0f, eps2 = 0.0f;
    memcpy(&eps1, norm1->op_params, sizeof(float));
    memcpy(&eps2, norm2->op_params, sizeof(float));
    const int ncols = (int) x->ne[0];
    const int64_t nrows = x->ne[1] * x->ne[2] * x->ne[3];
    const dim3 grid((unsigned) nrows, 1, 1);
    cudaStream_t stream = ctx.stream();
    if (ncols <= 8192 && nrows * 1024 != 65536) {
        rms_norm_mul_add_rms_norm_mul_f32<1024, true><<<grid, 1024, 0, stream>>>(
            (const float *) x->data, (const float *) w1->data, (const float *) residual->data,
            (float *) add->data, (const float *) w2->data, (float *) mul2->data,
            ncols, eps1, eps2);
    } else if (ncols <= 4096 && nrows * 512 != 65536) {
        rms_norm_mul_add_rms_norm_mul_f32<512, true><<<grid, 512, 0, stream>>>(
            (const float *) x->data, (const float *) w1->data, (const float *) residual->data,
            (float *) add->data, (const float *) w2->data, (float *) mul2->data,
            ncols, eps1, eps2);
    } else {
        rms_norm_mul_add_rms_norm_mul_f32<256, false><<<grid, 256, 0, stream>>>(
            (const float *) x->data, (const float *) w1->data, (const float *) residual->data,
            (float *) add->data, (const float *) w2->data, (float *) mul2->data,
            ncols, eps1, eps2);
    }
}

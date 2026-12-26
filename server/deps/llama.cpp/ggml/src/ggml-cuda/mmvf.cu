#include "ggml.h"
#include "common.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "convert.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>

#if defined(GGML_USE_HIP)
static constexpr int MMVF_1WAVE_WAVES = 2;

static bool mmvf_1wave_f32_eligible(
        const int device, const int64_t ncols, const int64_t stride_row, const int64_t stride_col_y,
        const int64_t stride_channel_x, const int64_t stride_channel_y,
        const int64_t stride_sample_x, const int64_t stride_sample_y,
        const void * x, const void * y) {
    const auto & info = ggml_cuda_info().devices[device];
    return GGML_CUDA_CC_IS_RDNA4(info.cc) && info.warp_size == 32 &&
        ncols >= 4 && ncols % 4 == 0 && stride_row % 4 == 0 && stride_col_y % 4 == 0 &&
        stride_channel_x % 4 == 0 && stride_channel_y % 4 == 0 &&
        stride_sample_x % 4 == 0 && stride_sample_y % 4 == 0 &&
        (((uintptr_t) x) & 15) == 0 && (((uintptr_t) y) & 15) == 0;
}

static bool mmvf_1wave_bf16_eligible(
        const int device, const int64_t ncols, const int64_t stride_row, const int64_t stride_col_y,
        const int64_t stride_channel_x, const int64_t stride_channel_y,
        const int64_t stride_sample_x, const int64_t stride_sample_y,
        const void * x, const void * y) {
    const auto & info = ggml_cuda_info().devices[device];
    return GGML_CUDA_CC_IS_RDNA4(info.cc) && info.warp_size == 32 &&
        ncols >= 8 && ncols % 8 == 0 && stride_row % 8 == 0 && stride_col_y % 4 == 0 &&
        stride_channel_x % 8 == 0 && stride_channel_y % 4 == 0 &&
        stride_sample_x % 8 == 0 && stride_sample_y % 4 == 0 &&
        (((uintptr_t) x) & 15) == 0 && (((uintptr_t) y) & 15) == 0;
}

template <int ncols_dst>
__device__ __forceinline__ void mul_mat_vec_f_1wave_f32_row(
        const float * __restrict__ x_row,
        const float * __restrict__ y_base,
        float * __restrict__ dst_col,
        const int row,
        const int ncols4,
        const int stride_col_y4,
        const int stride_col_dst) {
    const int lane = threadIdx.x;
    const float4 * __restrict__ x4 = (const float4 *) x_row;
    const float4 * __restrict__ y4 = (const float4 *) y_base;
    float sumf[ncols_dst] = {0.0f};
#pragma unroll 8
    for (int col4 = lane; col4 < ncols4; col4 += 32) {
        const float4 tmpx = x4[col4];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 tmpy = y4[j * stride_col_y4 + col4];
            ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
            ggml_cuda_mad(sumf[j], tmpx.z, tmpy.z);
            ggml_cuda_mad(sumf[j], tmpx.w, tmpy.w);
        }
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float sum = warp_reduce_sum<32>(sumf[j]);
        if (lane == j) {
            dst_col[j * stride_col_dst + row] = sum;
        }
    }
}

template <int ncols_dst, int c_waves>
__launch_bounds__(32 * c_waves, 1)
static __global__ void mul_mat_vec_f_1wave_f32(
        const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols4, const int nrows, const int stride_row, const int stride_col_y4, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
    const int row = (int) blockIdx.x * c_waves + (int) threadIdx.y;
    if (row >= nrows) {
        return;
    }
    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);

    const float * x_row  = x + (int64_t) sample_x * stride_sample_x + (int64_t) channel_x * stride_channel_x + (int64_t) row * stride_row;
    const float * y_base = y + (int64_t) sample_dst * stride_sample_y + (int64_t) channel_dst * stride_channel_y;
    float * dst_col      = dst + (int64_t) sample_dst * stride_sample_dst + (int64_t) channel_dst * stride_channel_dst;
    mul_mat_vec_f_1wave_f32_row<ncols_dst>(x_row, y_base, dst_col, row, ncols4, stride_col_y4, stride_col_dst);
}

template <int ncols_dst, int c_waves>
__launch_bounds__(32 * c_waves, 1)
static __global__ void mul_mat_vec_f_1wave_bf16(
        const nv_bfloat16 * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols8, const int nrows, const int stride_row, const int stride_col_y4, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
    const int row = (int) blockIdx.x * c_waves + (int) threadIdx.y;
    if (row >= nrows) {
        return;
    }
    const int lane        = threadIdx.x;
    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);

    const uint4 * __restrict__ x8  = (const uint4 *) (x + (int64_t) sample_x * stride_sample_x + (int64_t) channel_x * stride_channel_x + (int64_t) row * stride_row);
    const float4 * __restrict__ y4 = (const float4 *) (y + (int64_t) sample_dst * stride_sample_y + (int64_t) channel_dst * stride_channel_y);
    float * dst_col                = dst + (int64_t) sample_dst * stride_sample_dst + (int64_t) channel_dst * stride_channel_dst;

    float sumf[ncols_dst] = {0.0f};
#pragma unroll 8
    for (int col8 = lane; col8 < ncols8; col8 += 32) {
        const uint4 tmpx = x8[col8];
        const nv_bfloat16 * bx = reinterpret_cast<const nv_bfloat16 *>(&tmpx);
        const float x0 = ggml_cuda_cast<float>(bx[0]);
        const float x1 = ggml_cuda_cast<float>(bx[1]);
        const float x2 = ggml_cuda_cast<float>(bx[2]);
        const float x3 = ggml_cuda_cast<float>(bx[3]);
        const float x4 = ggml_cuda_cast<float>(bx[4]);
        const float x5 = ggml_cuda_cast<float>(bx[5]);
        const float x6 = ggml_cuda_cast<float>(bx[6]);
        const float x7 = ggml_cuda_cast<float>(bx[7]);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 tmpy0 = y4[j * stride_col_y4 + 2 * col8 + 0];
            const float4 tmpy1 = y4[j * stride_col_y4 + 2 * col8 + 1];
            ggml_cuda_mad(sumf[j], x0, tmpy0.x);
            ggml_cuda_mad(sumf[j], x1, tmpy0.y);
            ggml_cuda_mad(sumf[j], x2, tmpy0.z);
            ggml_cuda_mad(sumf[j], x3, tmpy0.w);
            ggml_cuda_mad(sumf[j], x4, tmpy1.x);
            ggml_cuda_mad(sumf[j], x5, tmpy1.y);
            ggml_cuda_mad(sumf[j], x6, tmpy1.z);
            ggml_cuda_mad(sumf[j], x7, tmpy1.w);
        }
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float sum = warp_reduce_sum<32>(sumf[j]);
        if (lane == j) {
            dst_col[j * stride_col_dst + row] = sum;
        }
    }
}
#endif // defined(GGML_USE_HIP)

// On HIP the K loops below are unrolled (the "K-loop unroll" pragmas) so the
// loads of several stride-block_size trips issue back to back instead of
// paying one load latency per trip. Each column's FMA chain keeps its order,
// so results are unchanged.
template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false, bool is_multi_token_id = false>
static __global__ void mul_mat_vec_f(
        const T * __restrict__ x, const float * __restrict__ y, const int32_t * __restrict__ ids, const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const int ncols2, const uint3 nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride) {
    const int row         = blockIdx.x;
    // for MUL_MAT_ID - blockIdx.y = n_expert_used, blockIdx.z = ncols_dst (tokens)
    const int channel_dst = blockIdx.y;
    const int tid         = threadIdx.x;

    int token_idx;
    int channel_x;
    int channel_y;
    int sample_dst;

    if constexpr (is_multi_token_id) {
        // Multi-token MUL_MAT_ID path, adding these in the normal path causes a perf regression for n_tokens=1 case
        token_idx  = blockIdx.z;
        channel_x  = ids[channel_dst + token_idx * ids_stride];
        channel_y  = fastmodulo(channel_dst, nchannels_y);
        sample_dst = 0;
    } else {
        token_idx  = ids ? blockIdx.z                                          : 0;
        channel_x  = ids ? ids[blockIdx.y + token_idx * ids_stride]            : fastdiv((uint32_t) channel_dst, channel_ratio);
        channel_y  = ids ? fastmodulo(blockIdx.y, nchannels_y)                 : channel_dst;
        sample_dst = ids ? 0                                                   : blockIdx.z;
    }

    if (ids && channel_x < 0) {
        dst += int64_t(sample_dst)*stride_sample_dst + channel_dst*stride_channel_dst;
        if constexpr (is_multi_token_id) {
            dst += token_idx*stride_col_dst;
        }
        if (tid < ncols_dst) {
            dst[tid*stride_col_dst + row] = 0.0f;
        }
        return;
    }

    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    x   += int64_t(sample_x)  *stride_sample_x   + channel_x  *stride_channel_x   + row*stride_row;
    y   += int64_t(sample_y)  *stride_sample_y   + channel_y  *stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + channel_dst*stride_channel_dst;
    if constexpr (is_multi_token_id) {
        y   += token_idx*stride_col_y2*2;
        dst += token_idx*stride_col_dst;
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_param0 = 0.0f;
    float glu_param1 = 0.0f;
    const T * gate_x = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;

    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        use_bias = fusion.x_bias != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr;
        glu_op = fusion.glu_op;
        glu_param0 = fusion.glu_param0;
        glu_param1 = fusion.glu_param1;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = static_cast<const float *>(fusion.x_bias);
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
    }

    if (use_gate) {
        gate_x += int64_t(sample_x)  *stride_sample_x   + channel_x  *stride_channel_x   + row*stride_row;
    }

    const int channel_bias = ids ? channel_x : channel_dst;

    if constexpr (has_fusion) {
        if (use_bias) {
            x_bias += int64_t(sample_dst)*stride_sample_dst + channel_bias*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + channel_bias*stride_channel_dst;
        }
    }

    const float2 * y2 = (const float2 *) y;

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + warp_size*sizeof(float));
    }

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if constexpr (std::is_same_v<T, float>) {
        const float2 * x2 = (const float2 *) x;
        const float2 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const float2 *) gate_x;
            }
        }

#if defined(GGML_USE_HIP) // K-loop unroll
#pragma unroll 8
#endif
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = x2[col2];
            float2 tmpx_gate = make_float2(0.0f, 0.0f);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                    }
                }
            }
        }
    } else if constexpr (std::is_same_v<T, half>) {
        const half2 * x2 = (const half2 *) x;
        const half2 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const half2 *) gate_x;
            }
        }

        if (std::is_same_v<type_acc, float>) {
#if defined(GGML_USE_HIP) // K-loop unroll
#pragma unroll 8
#endif
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = __half22float2(x2[col2]);
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = __half22float2(gate_x2[col2]);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else {
#ifdef FP16_AVAILABLE
            half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
            half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

#if defined(GGML_USE_HIP) // K-loop unroll
#pragma unroll 8
#endif
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const half2 tmpx = x2[col2];
                half2 tmpx_gate = make_half2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                        }
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
            }

            if constexpr (has_fusion) {
                if (use_gate) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                    }
                }
            }
#else
            NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
        }
    } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
        const int * x2 = (const int *) x;
        const int * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const int *) gate_x;
            }
        }
#if defined(GGML_USE_HIP) // K-loop unroll
#pragma unroll 8
#endif
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const int tmpx = x2[col2];
            int tmpx_gate = 0;
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        const float tmpx0_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[0]);
                        const float tmpx1_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[1]);
                        ggml_cuda_mad(sumf_gate[j], tmpx0_gate, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx1_gate, tmpy.y);
                    }
                }
            }
        }
#else
        const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
        const nv_bfloat162 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const nv_bfloat162 *) gate_x;
            }
        }
#if defined(GGML_USE_HIP) // K-loop unroll
#pragma unroll 8
#endif
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const nv_bfloat162 tmpx = x2[col2];
            nv_bfloat162 tmpx_gate;
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                    }
                }
            }
        }
#endif
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);

        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate[j] = warp_reduce_sum<warp_size>(sumf_gate[j]);
            }
        }

        if (block_size > warp_size) {
            buf_iw[tid/warp_size] = sumf[j];
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid/warp_size] = sumf_gate[j];
                }
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        sumf_gate[j] = buf_iw_gate[tid];
                        sumf_gate[j] = warp_reduce_sum<warp_size>(sumf_gate[j]);
                    }
                }
            }

            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if (tid >= ncols_dst) {
        return;
    }

    float value = sumf[tid];

    if constexpr (has_fusion) {
        if (use_bias) {
            value += x_bias[tid*stride_col_dst + row];
        }

        if (use_gate) {
            float gate_value = sumf_gate[tid];
            if (use_gate_bias) {
                gate_value += gate_bias[tid*stride_col_dst + row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI: {
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value, glu_param0, glu_param1);
                    break;
                }
                case GGML_GLU_OP_SWIGLU_DS4: {
                    value = ggml_cuda_op_swiglu_ds4_single(gate_value, value, glu_param0);
                    break;
                }
                default:
                    break;
            }
        }
    }

    dst[tid*stride_col_dst + row] = value;

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, glu_op, glu_param0, glu_param1, gate_x, x_bias, gate_bias, sumf_gate);
    }
}

template<typename T, typename type_acc, int ncols_dst, int block_size, bool is_multi_token_id = false>
static void mul_mat_vec_f_switch_fusion(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const uint3 nchannels_y,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const dim3 & block_dims, const dim3 & block_nums, const int nbytes_shared, const int ids_stride, const cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if constexpr (ncols_dst == 1) {
        if (has_fusion) {
            mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true, is_multi_token_id><<<block_nums, block_dims, nbytes_shared, stream>>>
                (x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
       }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, is_multi_token_id><<<block_nums, block_dims, nbytes_shared, stream>>>
        (x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);

}

// The block size the MMVF launch picks for a shape. It sets the partial-sum
// order, so a fused kernel that repeats MMVF's arithmetic must use it too.
int ggml_cuda_mmvf_block_size(int device, int64_t ncols, int64_t nrows, int64_t ncols_dst, bool f16_half_acc) {
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if(ggml_cuda_info().devices[device].cc > GGML_CUDA_CC_OFFSET_AMD && ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }
    if (f16_half_acc && ncols_dst == 5) {
        // RDNA 3.5 has enough independent rows at the drafter's width-5 F16
        // projections to favor more, smaller Wave32 workgroups. This is a
        // measured shape table (gfx1151, K=4096: 256 rows -> 128 threads,
        // 1K-4K rows -> 64 threads); every other shape keeps the generic
        // choice. The block size sets the partial-sum order, so it is part
        // of the validated numerics and deliberately not an env tunable.
        const int cc = ggml_cuda_info().devices[device].cc;
        if (GGML_CUDA_CC_IS_RDNA3_5(cc) && ncols == 4096) {
            if (nrows == 256) {
                block_size_best = 128;
            } else if (nrows >= 1024 && nrows <= 4096) {
                block_size_best = 64;
            }
        }
    }
    return (int) block_size_best;
}

template <typename T, typename type_acc, int ncols_dst, bool is_multi_token_id = false>
void launch_mul_mat_vec_f_cuda(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t nsamples_or_ntokens, const int64_t ids_stride, cudaStream_t stream) {
    GGML_ASSERT(ncols        % 2 == 0);
    GGML_ASSERT(stride_row   % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(ids || nchannels_dst % nchannels_x == 0);
    GGML_ASSERT(       nsamples_dst  % nsamples_x  == 0);
    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

#if defined(GGML_USE_HIP)
    if constexpr (!is_multi_token_id && std::is_same_v<T, float> && std::is_same_v<type_acc, float>) {
        if (!ids && !has_fusion && mmvf_1wave_f32_eligible(
                device, ncols, stride_row, stride_col_y,
                stride_channel_x, stride_channel_y, stride_sample_x, stride_sample_y, x, y)) {
            if (nrows <= 512 && nchannels_dst == 1 && nsamples_or_ntokens == 1) {
                const dim3 grid(nrows, 1, 1);
                const dim3 block(32, 1, 1);
                mul_mat_vec_f_1wave_f32<ncols_dst, 1><<<grid, block, 0, stream>>>(
                    (const float *) x, y, dst,
                    (int) (ncols / 4), (int) nrows, (int) stride_row, (int) (stride_col_y / 4), (int) stride_col_dst,
                    channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                    sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
            } else {
                const dim3 grid((nrows + MMVF_1WAVE_WAVES - 1) / MMVF_1WAVE_WAVES, nchannels_dst, nsamples_or_ntokens);
                const dim3 block(32, MMVF_1WAVE_WAVES, 1);
                mul_mat_vec_f_1wave_f32<ncols_dst, MMVF_1WAVE_WAVES><<<grid, block, 0, stream>>>(
                    (const float *) x, y, dst,
                    (int) (ncols / 4), (int) nrows, (int) stride_row, (int) (stride_col_y / 4), (int) stride_col_dst,
                    channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                    sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
            }
            return;
        }
    }
    if constexpr (!is_multi_token_id && std::is_same_v<T, nv_bfloat16> && std::is_same_v<type_acc, float>) {
        if (!ids && !has_fusion && mmvf_1wave_bf16_eligible(
                device, ncols, stride_row, stride_col_y,
                stride_channel_x, stride_channel_y, stride_sample_x, stride_sample_y, x, y)) {
            if (nrows <= 512 && nchannels_dst == 1 && nsamples_or_ntokens == 1) {
                const dim3 grid(nrows, 1, 1);
                const dim3 block(32, 1, 1);
                mul_mat_vec_f_1wave_bf16<ncols_dst, 1><<<grid, block, 0, stream>>>(
                    (const nv_bfloat16 *) x, y, dst,
                    (int) (ncols / 8), (int) nrows, (int) stride_row, (int) (stride_col_y / 4), (int) stride_col_dst,
                    channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                    sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
            } else {
                const dim3 grid((nrows + MMVF_1WAVE_WAVES - 1) / MMVF_1WAVE_WAVES, nchannels_dst, nsamples_or_ntokens);
                const dim3 block(32, MMVF_1WAVE_WAVES, 1);
                mul_mat_vec_f_1wave_bf16<ncols_dst, MMVF_1WAVE_WAVES><<<grid, block, 0, stream>>>(
                    (const nv_bfloat16 *) x, y, dst,
                    (int) (ncols / 8), (int) nrows, (int) stride_row, (int) (stride_col_y / 4), (int) stride_col_dst,
                    channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                    sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
            }
            return;
        }
    }
#endif // defined(GGML_USE_HIP)

    const int64_t block_size_best = ggml_cuda_mmvf_block_size(
        device, ncols, nrows, ncols_dst,
        std::is_same_v<T, half> && std::is_same_v<type_acc, half>);

    const int nbytes_shared = warp_size*sizeof(float) + (has_fusion ? warp_size*sizeof(float) : 0);
    const dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(block_size_best, 1, 1);
    switch (block_size_best) {
        case   32: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 32, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   64: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 64, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   96: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 96, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  128: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 128, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  160: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 160, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  192: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 192, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  224: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 224, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  256: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 256, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        default: {
            GGML_ABORT("fatal error");
        } break;
    }
}

template <typename T, typename type_acc>
static void mul_mat_vec_f_cuda_switch_ncols_dst(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, cudaStream_t stream) {

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path only - single-token goes through regular path below
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst, true>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    if (has_ids) {
        // Single-token MUL_MAT_ID path
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    // Products wider than MMVF_MAX_BATCH_SIZE (batch-invariant widths or thin
    // matrices tiled on AMD RDNA3/4 to avoid rocBLAS/small_m_gemm under-occupancy):
    // consecutive launches of at most MMVF_MAX_BATCH_SIZE columns, every column's sums unchanged.
    if (ncols_dst > MMVF_MAX_BATCH_SIZE) {
        for (int64_t j0 = 0; j0 < ncols_dst; j0 += MMVF_MAX_BATCH_SIZE) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, type_acc>
                (x, y + j0*stride_col_y, ids, fusion, dst + j0*stride_col_dst, ncols, nrows,
                 std::min<int64_t>(MMVF_MAX_BATCH_SIZE, ncols_dst - j0), stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 ids_stride, stream);
        }
        return;
    }

    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_f_cuda<T, type_acc, 1>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 2:
            launch_mul_mat_vec_f_cuda<T, type_acc, 2>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 3:
            launch_mul_mat_vec_f_cuda<T, type_acc, 3>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 4:
            launch_mul_mat_vec_f_cuda<T, type_acc, 4>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 5:
            launch_mul_mat_vec_f_cuda<T, type_acc, 5>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 6:
            launch_mul_mat_vec_f_cuda<T, type_acc, 6>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 7:
            launch_mul_mat_vec_f_cuda<T, type_acc, 7>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 8:
            launch_mul_mat_vec_f_cuda<T, type_acc, 8>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

template<typename T>
static void mul_mat_vec_f_cuda(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, enum ggml_prec prec, cudaStream_t stream) {

    if constexpr(std::is_same_v<T, half>) {
        if (prec == GGML_PREC_DEFAULT) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, half>
                (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            return;
        }
    }
    mul_mat_vec_f_cuda_switch_ncols_dst<T, float>
        (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
}

// Skinny-K F16 matvec (K = 64/128/256 over many rows, NCOLS = 1..8, such as
// the DSpark Markov head across 1..8 concurrent slots). The generic kernel
// gives every row its own block, so a short row is a single trip and the launch
// is bound by block scheduling. Here every lane loads 16 bytes, K/8 lanes share
// a row, one wave covers several rows, and all NCOLS columns share each weight
// load with identical per-column accumulation order (0-ULP batch-invariant).
// Runs on RDNA4 only; every other device keeps the generic kernel.
template <int K, int NCOLS>
static __global__ void __launch_bounds__(256) mul_mat_vec_f16_skinny(
        const half * __restrict__ x, const float * __restrict__ y, const float * __restrict__ x_bias,
        float * __restrict__ dst, const int nrows,
        const int64_t stride_row, const int64_t stride_y, const int64_t stride_dst) {
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size();
    constexpr int lanes_per_row = K / 8;
    static_assert(lanes_per_row <= warp_size, "one row must fit in a wave");
    constexpr int rows_per_warp = warp_size / lanes_per_row;

    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int sub  = lane % lanes_per_row;
    const int rsub = lane / lanes_per_row;
    const int rows_per_block = (blockDim.x / warp_size) * rows_per_warp;

    float yr[NCOLS][8];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        const float * yc = y + (int64_t) c * stride_y + sub * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            yr[c][j] = yc[j];
        }
    }

    // row0 is uniform across the block, so every lane runs the same number of
    // trips and the shuffle reduction below is always fully populated.
    for (int row0 = blockIdx.x*rows_per_block; row0 < nrows; row0 += gridDim.x*rows_per_block) {
        const int row = row0 + warp*rows_per_warp + rsub;
        float sum[NCOLS] = {0.0f};
        if (row < nrows) {
            const uint4 q = *((const uint4 *) (x + (int64_t) row*stride_row) + sub);
            const half2 * h = (const half2 *) &q;
            float xf[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h[j]);
                xf[2*j]     = f.x;
                xf[2*j + 1] = f.y;
            }
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s += xf[2*j]*yr[c][2*j] + xf[2*j + 1]*yr[c][2*j + 1];
                }
                sum[c] = s;
            }
        }
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const float tot = warp_reduce_sum<lanes_per_row>(sum[c]);
            if (row < nrows && sub == 0) {
                dst[(int64_t) c*stride_dst + row] = x_bias ? tot + x_bias[row] : tot;
            }
        }
    }
}

template <int K>
static void mul_mat_vec_f16_skinny_dispatch_ncols(
        int ncols, int64_t nblocks, const half * x, const float * y, const float * x_bias,
        float * d, int nrows, int64_t stride_row, int64_t stride_y, int64_t stride_dst, cudaStream_t stream) {
    switch (ncols) {
        case 1: mul_mat_vec_f16_skinny<K, 1><<<nblocks, 256, 0, stream>>>(x, y, x_bias, d, nrows, stride_row, stride_y, stride_dst); break;
        case 2: mul_mat_vec_f16_skinny<K, 2><<<nblocks, 256, 0, stream>>>(x, y, x_bias, d, nrows, stride_row, stride_y, stride_dst); break;
        case 3: mul_mat_vec_f16_skinny<K, 3><<<nblocks, 256, 0, stream>>>(x, y, x_bias, d, nrows, stride_row, stride_y, stride_dst); break;
        case 4: mul_mat_vec_f16_skinny<K, 4><<<nblocks, 256, 0, stream>>>(x, y, x_bias, d, nrows, stride_row, stride_y, stride_dst); break;
        case 5: mul_mat_vec_f16_skinny<K, 5><<<nblocks, 256, 0, stream>>>(x, y, x_bias, d, nrows, stride_row, stride_y, stride_dst); break;
        case 6: mul_mat_vec_f16_skinny<K, 6><<<nblocks, 256, 0, stream>>>(x, y, x_bias, d, nrows, stride_row, stride_y, stride_dst); break;
        case 7: mul_mat_vec_f16_skinny<K, 7><<<nblocks, 256, 0, stream>>>(x, y, x_bias, d, nrows, stride_row, stride_y, stride_dst); break;
        case 8: mul_mat_vec_f16_skinny<K, 8><<<nblocks, 256, 0, stream>>>(x, y, x_bias, d, nrows, stride_row, stride_y, stride_dst); break;
        default: GGML_ABORT("skinny f16: unsupported ncols %d", ncols);
    }
}

#if defined(GGML_USE_HIP)
// Single-launch N-tiled tall-skinny F16/F32 matvec for RDNA3/4 (M <= 512, K >= 1024,
// N in 1..64): parallelizes across (row, N-tile) in ONE launch with 16-byte loads
// instead of looping ceil(N/8) consecutive MMVF launches.
template <typename T, int N_TILE>
static __global__ void __launch_bounds__(256) mul_mat_vec_thin_ntile(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        int K, int N, int64_t stride_row, int64_t stride_y, int64_t stride_dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = 256 / warp_size;
    const int row  = (int) blockIdx.x;
    const int c0   = (int) blockIdx.y * N_TILE;
    const int nc   = min(N_TILE, N - c0);
    const int tid  = (int) threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;

    float sum[N_TILE] = {0.0f};
    if constexpr (std::is_same_v<T, half>) {
        const uint4 * x8 = (const uint4 *) (x + (int64_t) row * stride_row);
        const int K8 = K / 8;
        for (int k8 = tid; k8 < K8; k8 += 256) {
            const uint4 xq = x8[k8];
            const half2 * h = (const half2 *) &xq;
            float xf[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h[j]);
                xf[2*j]     = f.x;
                xf[2*j + 1] = f.y;
            }
#pragma unroll
            for (int c = 0; c < N_TILE; ++c) {
                if (c < nc) {
                    const float4 * y4 = (const float4 *) (y + (int64_t) (c0 + c) * stride_y);
                    const float4 a = y4[2 * k8 + 0];
                    const float4 b = y4[2 * k8 + 1];
                    ggml_cuda_mad(sum[c], xf[0], a.x); ggml_cuda_mad(sum[c], xf[1], a.y);
                    ggml_cuda_mad(sum[c], xf[2], a.z); ggml_cuda_mad(sum[c], xf[3], a.w);
                    ggml_cuda_mad(sum[c], xf[4], b.x); ggml_cuda_mad(sum[c], xf[5], b.y);
                    ggml_cuda_mad(sum[c], xf[6], b.z); ggml_cuda_mad(sum[c], xf[7], b.w);
                }
            }
        }
    } else {
        const float4 * x4 = (const float4 *) (x + (int64_t) row * stride_row);
        const int K4 = K / 4;
        for (int k4 = tid; k4 < K4; k4 += 256) {
            const float4 xv = x4[k4];
#pragma unroll
            for (int c = 0; c < N_TILE; ++c) {
                if (c < nc) {
                    const float4 yv = *((const float4 *) (y + (int64_t) (c0 + c) * stride_y) + k4);
                    ggml_cuda_mad(sum[c], xv.x, yv.x); ggml_cuda_mad(sum[c], xv.y, yv.y);
                    ggml_cuda_mad(sum[c], xv.z, yv.z); ggml_cuda_mad(sum[c], xv.w, yv.w);
                }
            }
        }
    }

    __shared__ float s_part[n_warps][N_TILE];
#pragma unroll
    for (int c = 0; c < N_TILE; ++c) {
        const float s = warp_reduce_sum<warp_size>(sum[c]);
        if (lane == 0) {
            s_part[warp][c] = s;
        }
    }
    __syncthreads();
    if (tid < nc) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < n_warps; ++w) {
            tot += s_part[w][tid];
        }
        dst[(int64_t) (c0 + tid) * stride_dst + row] = tot;
    }
}
#endif // defined(GGML_USE_HIP)

static bool mul_mat_vec_thin_ntile_try(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                       ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    if (ids || fusion || ggml_cuda_mmvq_batch_invariant()) {
        return false;
    }
    if (src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) {
        return false;
    }
    const int device = ggml_cuda_get_device();
    const auto & info = ggml_cuda_info().devices[device];
    if (!(GGML_CUDA_CC_IS_RDNA3(info.cc) || GGML_CUDA_CC_IS_RDNA4(info.cc)) || info.warp_size != 32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (K < 1024 || M <= 0 || M > 512 || N <= 8 || N > 64) {
        return false;
    }
    const int64_t vec_k = (src0->type == GGML_TYPE_F16) ? 8 : 4;
    if ((K % vec_k) != 0 ||
        (src0->nb[1] % 16) != 0 || (((uintptr_t) src0->data) % 16) != 0 ||
        (src1->nb[1] % 16) != 0 || (((uintptr_t) src1->data) % 16) != 0) {
        return false;
    }
    const int64_t stride_row = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t stride_y   = src1->nb[1] / sizeof(float);
    const int64_t stride_dst = dst->nb[1] / sizeof(float);
    constexpr int N_TILE = 4;
    const dim3 grid((unsigned int) M, (unsigned int) ((N + N_TILE - 1) / N_TILE), 1);
    if (src0->type == GGML_TYPE_F16) {
        mul_mat_vec_thin_ntile<half, N_TILE><<<grid, 256, 0, stream>>>(
            (const half *) src0->data, (const float *) src1->data, (float *) dst->data,
            (int) K, (int) N, stride_row, stride_y, stride_dst);
    } else {
        mul_mat_vec_thin_ntile<float, N_TILE><<<grid, 256, 0, stream>>>(
            (const float *) src0->data, (const float *) src1->data, (float *) dst->data,
            (int) K, (int) N, stride_row, stride_y, stride_dst);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(src0, src1, ids, dst, fusion, stream);
    return false;
#endif // defined(GGML_USE_HIP)
}

// Returns true when the skinny kernel handled the product.
static bool mul_mat_vec_f16_skinny_try(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                       ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    const int device = ggml_cuda_get_device();
    if (src0->type != GGML_TYPE_F16 || ids || !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc)) {
        return false;
    }
    if (fusion && (fusion->gate || fusion->gate_bias)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    const int64_t ncols = src1->ne[1];
    if ((K != 64 && K != 128 && K != 256) || nrows < 2048 || nrows > INT32_MAX) {
        return false;
    }
    if (ncols < 1 || ncols > 8 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 ||
        dst->ne[1] != ncols || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int64_t stride_row = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t stride_y   = src1->nb[1] / sizeof(float);
    const int64_t stride_dst = dst->nb[1] / sizeof(float);
    if (src0->nb[1] % 16 != 0 || ((uintptr_t) src0->data) % 16 != 0) {
        return false;
    }
    const float * x_bias = fusion && fusion->x_bias ? (const float *) fusion->x_bias->data : nullptr;

    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const int64_t rows_per_block = (256 / warp_size) * (warp_size / (K / 8));
    const int64_t nblocks = std::min<int64_t>((nrows + rows_per_block - 1) / rows_per_block, 4096);
    const half * x = (const half *) src0->data;
    const float * y = (const float *) src1->data;
    float * d = (float *) dst->data;
    switch (K) {
        case  64: mul_mat_vec_f16_skinny_dispatch_ncols< 64>((int) ncols, nblocks, x, y, x_bias, d, (int) nrows, stride_row, stride_y, stride_dst, stream); break;
        case 128: mul_mat_vec_f16_skinny_dispatch_ncols<128>((int) ncols, nblocks, x, y, x_bias, d, (int) nrows, stride_row, stride_y, stride_dst, stream); break;
        case 256: mul_mat_vec_f16_skinny_dispatch_ncols<256>((int) ncols, nblocks, x, y, x_bias, d, (int) nrows, stride_row, stride_y, stride_dst, stream); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(src0, src1, ids, dst, fusion, stream);
    return false;
#endif // defined(GGML_USE_HIP)
}

#if defined(GGML_USE_HIP)
// LDS-tiled F16 x F32 -> F32 GEMM for RDNA3/4 (GGML_PREC_F32, N in 6..64):
// Avoids dequantizing the entire F16 weight matrix into a huge F32 scratch buffer + SGEMM
// while keeping exact F32 inputs and F32 accumulation (16-byte global loads, half2/float2
// LDS reads, 64 rows x BN cols per workgroup -> 1 pass over weights for N <= 32).
template <int BM, int BN, int BK>
static __global__ void __launch_bounds__(256) mul_mat_vec_f16_f32_tiled(
        const half * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        int K, int M, int N, int64_t stride_row, int64_t stride_y, int64_t stride_dst) {
    constexpr int TM = BM / 16;
    constexpr int TN = BN / 16;
    const int row0 = (int) blockIdx.x * BM;
    const int col0 = (int) blockIdx.y * BN;
    const int tid  = (int) threadIdx.x;
    const int ty   = tid >> 4;
    const int tx   = tid & 15;

    __shared__ half  sA[BM][BK + 8];
    __shared__ float sB[BN][BK + 4];

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    constexpr int A_VECS = BM * (BK / 8);
    constexpr int B_VECS = BN * (BK / 4);

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int idx = tid; idx < A_VECS; idx += 256) {
            const int r  = idx / (BK / 8);
            const int c8 = idx % (BK / 8);
            const int gr = row0 + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gr < M && k0 + c8 * 8 < K) {
                v = ((const uint4 *) (x + (int64_t) gr * stride_row + k0))[c8];
            }
            *(uint4 *) (&sA[r][c8 * 8]) = v;
        }
#pragma unroll
        for (int idx = tid; idx < B_VECS; idx += 256) {
            const int c  = idx / (BK / 4);
            const int k4 = idx % (BK / 4);
            const int gc = col0 + c;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gc < N && k0 + k4 * 4 < K) {
                v = ((const float4 *) (y + (int64_t) gc * stride_y + k0))[k4];
            }
            *(float4 *) (&sB[c][k4 * 4]) = v;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; k += 2) {
            float2 a_reg[TM];
            float2 b_reg[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                a_reg[i] = __half22float2(*(const half2 *) (&sA[ty * TM + i][k]));
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                b_reg[j] = *(const float2 *) (&sB[tx * TN + j][k]);
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    ggml_cuda_mad(acc[i][j], a_reg[i].x, b_reg[j].x);
                    ggml_cuda_mad(acc[i][j], a_reg[i].y, b_reg[j].y);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int gc = col0 + tx * TN + j;
        if (gc < N) {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int gr = row0 + ty * TM + i;
                if (gr < M) {
                    dst[(int64_t) gc * stride_dst + gr] = acc[i][j];
                }
            }
        }
    }
}
#endif // defined(GGML_USE_HIP)

static bool mul_mat_vec_f16_f32_wide_try(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                         ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    if (ids || fusion || ggml_cuda_mmvq_batch_invariant()) {
        return false;
    }
    if (src0->type != GGML_TYPE_F16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        dst->op_params[0] != GGML_PREC_F32) {
        return false;
    }
    const int device = ggml_cuda_get_device();
    const auto & info = ggml_cuda_info().devices[device];
    if (!(GGML_CUDA_CC_IS_RDNA3(info.cc) || GGML_CUDA_CC_IS_RDNA4(info.cc)) || info.warp_size != 32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (K < 256 || (K % 8) != 0 || M <= 0 || N <= 5 || N > 64) {
        return false;
    }
    if ((src0->nb[1] % 16) != 0 || (((uintptr_t) src0->data) % 16) != 0 ||
        (src1->nb[1] % 16) != 0 || (((uintptr_t) src1->data) % 16) != 0) {
        return false;
    }
    const int64_t stride_row = src0->nb[1] / sizeof(half);
    const int64_t stride_y   = src1->nb[1] / sizeof(float);
    const int64_t stride_dst = dst->nb[1] / sizeof(float);
    const unsigned int gx = (unsigned int) ((M + 63) / 64);
    if (N <= 16) {
        mul_mat_vec_f16_f32_tiled<64, 16, 32><<<dim3(gx, 1, 1), 256, 0, stream>>>(
            (const half *) src0->data, (const float *) src1->data, (float *) dst->data,
            (int) K, (int) M, (int) N, stride_row, stride_y, stride_dst);
    } else {
        const unsigned int gy = (unsigned int) ((N + 31) / 32);
        mul_mat_vec_f16_f32_tiled<64, 32, 32><<<dim3(gx, gy, 1), 256, 0, stream>>>(
            (const half *) src0->data, (const float *) src1->data, (float *) dst->data,
            (int) K, (int) M, (int) N, stride_row, stride_y, stride_dst);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(src0, src1, ids, dst, fusion, stream);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(!ids || ne12 <= MMVF_MAX_BATCH_SIZE);
    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);

    if (mul_mat_vec_f16_skinny_try(src0, src1, ids, dst, fusion, ctx.stream())) {
        return;
    }
    if (mul_mat_vec_thin_ntile_try(src0, src1, ids, dst, fusion, ctx.stream())) {
        return;
    }
    if (mul_mat_vec_f16_f32_wide_try(src0, src1, ids, dst, fusion, ctx.stream())) {
        return;
    }

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec(dst->op_params[0]) : GGML_PREC_F32;

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_param0 = fusion->glu_param0;
        fusion_local.glu_param1 = fusion->glu_param1;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne0  =  dst->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec(dst->op_params[0]) : GGML_PREC_F32;

    // ggml_cuda_op provides single, contiguous matrices
    const int64_t stride_row         = ne00;
    const int64_t stride_col_y       = ne10;
    const int64_t stride_col_dst     = id == ctx.device ? ne0 : row_diff; // main device has larger memory buffer
    const int64_t nchannels_x        = 1;
    const int64_t nchannels_y        = 1;
    const int64_t nchannels_dst      = 1;
    const int64_t stride_channel_x   = 0;
    const int64_t stride_channel_y   = 0;
    const int64_t stride_channel_dst = 0;
    const int64_t nsamples_x         = 1;
    const int64_t nsamples_dst       = 1;
    const int64_t stride_sample_x    = 0;
    const int64_t stride_sample_y    = 0;
    const int64_t stride_sample_dst  = 0;

    ggml_cuda_mm_fusion_args_device empty{};
    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }

    GGML_UNUSED_VARS(ctx, src1, dst, src1_ddq_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_mmvf_narrow_f16_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LUCE_CUDA_MMVF_NARROW_F16");
        return value == nullptr || value[0] == '\0' || std::atoi(value) != 0;
    }();
    return enabled;
}

static bool mmvf_narrow_f16_enabled() {
    return ggml_cuda_mmvf_narrow_f16_enabled();
}

// LUCE_MMVF_MAX_NCOLS_F16: ceiling on ne11 at or below which an F16 mul_mat
// prefers this file's mul_mat_vec kernel over rocBLAS on AMD. Unset (or 0)
// keeps the per-architecture values chosen below, so this changes nothing on
// its own.
//
// The knob exists because crossing that ceiling is a cliff, not a slope. For a
// tall-skinny F16 weight rocBLAS can pick a macro tile that covers the whole
// output in a SINGLE workgroup and performs the entire K reduction inside it,
// which uses a small fraction of the GPU however wide the GPU is. gfx1151
// (RDNA 3.5, Strix Halo) currently inherits the RDNA3 ceiling of 3, a value
// measured on discrete RX 7000 cards; on unified memory a verify width of 4
// lands one column past it. See the pull request for the measurement.
static int luce_mmvf_f16_max_ncols() {
    static const int value = []() {
        const char * e = getenv("LUCE_MMVF_MAX_NCOLS_F16");
        return e ? atoi(e) : 0;
    }();
    return value;
}

bool ggml_cuda_should_use_mmvf(enum ggml_type type, int cc, const int64_t * src0_ne, const size_t * src0_nb, int64_t ne11) {
    if (src0_ne[0] % 2 != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(type);
    if (src0_nb[0] != ts) {
        return false;
    }

    // Pointers not aligned to the size of half2/nv_bfloat162/float2 would result in a crash:
    for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
        if (src0_nb[i] % (2*ts) != 0) {
            return false;
        }
    }

    // Batch-invariant products (ggml_backend_cuda_set_mmvq_batch_invariant)
    // keep each column on the single-column accumulation order, which MMVF
    // preserves through MMVF_MAX_BATCH_SIZE columns per launch (wider ones
    // run as consecutive launches, mul_mat_vec_f_cuda_switch_ncols_dst).
    if (ggml_cuda_mmvq_batch_invariant() && ne11 <= ggml_cuda_mmvq_invariant_max_ncols() &&
        (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) {
        return true;
    }

    // On RDNA3/RDNA4, tall-skinny F16/F32 projections (small M <= 512, large K >= 1024)
    // at wide concurrent batch sizes (8 < ne11 <= 64) severely under-occupy the GPU under
    // rocBLAS or tiled 16x16 GEMM (launching as few as 2 workgroups for M=24, N=16).
    // Tiled MMVF parallelizes across both M and K while keeping ne11 <= 8 bit-exact with
    // the standard MMVF / fused HC boundary path.
    if ((GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) &&
        !ggml_cuda_mmvq_batch_invariant() &&
        (type == GGML_TYPE_F16 || type == GGML_TYPE_F32) &&
        src0_ne[2] * src0_ne[3] == 1 &&
        src0_ne[0] >= 1024 && src0_ne[1] <= 512 &&
        ne11 > 8 && ne11 <= 64 && mmvf_narrow_f16_enabled()) {
        return true;
    }

    switch (type) {
        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    return ne11 <= 4;
                }
                return ne11 <= 3;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp32_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= 8;
            }
            return ne11 <= 8;
        case GGML_TYPE_F16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (fp16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= 8;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                // LUCE_MMVF_MAX_NCOLS_F16 is a qualified admission floor: any
                // width up to the ceiling takes MMVF unconditionally, and wider
                // requests fall through to the measured shape rules below
                // instead of being rejected. A hard cutoff here would send
                // every width-5 F16 projection to rocWMMA whenever a narrower
                // ceiling is configured, which is what the q5 verifier hit.
                const int ceiling = luce_mmvf_f16_max_ncols();
                if (ceiling > 0 && ne11 <= ceiling) {
                    return true;
                }
                // rocBLAS ships a single 128x128 macro-tile and no split-K in
                // its gfx1151 F16 Tensile library, so a narrow F16 weight
                // (ne01 well below the tile) with more than three columns runs
                // the whole K loop in one workgroup. The DeepSeek4
                // hyper-connection mix projection [16384,24] x 4 measured
                // 367 us there against 13 us on MMVF. MMVF instantiates up to
                // eight columns and keeps the single-column accumulation
                // order per column. LUCE_CUDA_MMVF_NARROW_F16=0 restores
                // the BLAS route. DS4's [16384,24] hyper-connection
                // projection at q4 and q5 is covered by this rule.
                if (GGML_CUDA_CC_IS_RDNA3_5(cc) && src0_ne[1] <= 32 &&
                    src0_ne[2]*src0_ne[3] == 1 && ne11 <= 8 &&
                    mmvf_narrow_f16_enabled()) {
                    return true;
                }
                // gfx1151 (RDNA 3.5): the scalar row-split MMVF kernel beats
                // rocWMMA/hipBLAS for F16 projections up to the widest
                // speculative verify width. Measured on the DeepSeek V4 q=5
                // verifier: 130 -> 100 ms/step with every F16 shape admitted
                // at width five, identical output, so this is a device-class
                // policy rather than a list of measured row counts.
                if (GGML_CUDA_CC_IS_RDNA3_5(cc) && ne11 <= 5) {
                    return true;
                }
                if (fp16_mma_hardware_available(cc)) {
                    if (GGML_CUDA_CC_IS_RDNA3(cc)) {
                        return ne11 <= 3;
                    }
                    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                        if ((src0_ne[0] == 64 || src0_ne[0] == 128 || src0_ne[0] == 256) &&
                            src0_ne[1] >= 2048 && src0_ne[2]*src0_ne[3] == 1 && ne11 <= 8) {
                            return true;
                        }
                        return ne11 <= 5;
                    }
                    return ne11 <= 2;
                }
                return ne11 <= 8;
            }
            return ne11 <= 8;
        case GGML_TYPE_BF16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= 8;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (bf16_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= 8;
            }
            return ne11 <= 8;
        default:
            return false;
    }
}

#if defined(GGML_USE_HIP)
struct mmvf_twin_args {
    const float * x;      // the weights' first row
    const float * y;      // the activations' first column
    float *       dst;
    int ncols2;           // row length / 2
    int stride_row;       // floats
    int stride_col_y2;    // float2s
    int stride_col_dst;   // floats
};

// Blocks [0, nrows_a) compute a's rows, the rest b's. The body is mul_mat_vec_f's F32 path for one channel and one
// sample without fusion: the same per-thread order over K, warp sums and cross-warp stage, so every row has the bits
// of its own launch (test_qn_split_fusions mmvf_twin compares them).
template <int ncols_dst, int block_size>
static __global__ void mul_mat_vec_f_twin(const mmvf_twin_args a, const mmvf_twin_args b, const int nrows_a) {
    const bool second = (int) blockIdx.x >= nrows_a;
    const int  row    = second ? (int) blockIdx.x - nrows_a : (int) blockIdx.x;
    const mmvf_twin_args p = second ? b : a;
    const int  tid    = threadIdx.x;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    __shared__ float buf_iw[warp_size];

    const float2 * x2 = (const float2 *) (p.x + row*p.stride_row);
    const float2 * y2 = (const float2 *) p.y;

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
#pragma unroll 8
    for (int col2 = tid; col2 < p.ncols2; col2 += block_size) {
        const float2 tmpx = x2[col2];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float2 tmpy = y2[j*p.stride_col_y2 + col2];
            ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
        if (block_size > warp_size) {
            buf_iw[tid/warp_size] = sumf[j];
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
            }
            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if (tid >= ncols_dst) {
        return;
    }
    p.dst[tid*p.stride_col_dst + row] = sumf[tid];
}

template <int ncols_dst, int c_waves>
__launch_bounds__(32 * c_waves, 1)
static __global__ void mul_mat_vec_f_1wave_f32_twin(
        const mmvf_twin_args a, const mmvf_twin_args b, const int nrows_a, const int nrows) {
    const int idx = (int) blockIdx.x * c_waves + (int) threadIdx.y;
    if (idx >= nrows) {
        return;
    }
    const bool second = idx >= nrows_a;
    const int row     = second ? idx - nrows_a : idx;
    const mmvf_twin_args p = second ? b : a;
    const float * x_row = p.x + (int64_t) row * p.stride_row;
    mul_mat_vec_f_1wave_f32_row<ncols_dst>(x_row, p.y, p.dst, row, p.ncols2 / 2, p.stride_col_y2 / 2, p.stride_col_dst);
}

template <int ncols_dst>
static void mul_mat_vec_f_twin_launch(const mmvf_twin_args & a, const mmvf_twin_args & b, int nrows_a, int nrows,
                                      int block_size, bool use_1wave, cudaStream_t stream) {
    if (use_1wave) {
        if (nrows <= 512) {
            const dim3 grid(nrows, 1, 1);
            const dim3 block(32, 1, 1);
            mul_mat_vec_f_1wave_f32_twin<ncols_dst, 1><<<grid, block, 0, stream>>>(a, b, nrows_a, nrows);
        } else {
            const dim3 grid((nrows + MMVF_1WAVE_WAVES - 1) / MMVF_1WAVE_WAVES, 1, 1);
            const dim3 block(32, MMVF_1WAVE_WAVES, 1);
            mul_mat_vec_f_1wave_f32_twin<ncols_dst, MMVF_1WAVE_WAVES><<<grid, block, 0, stream>>>(a, b, nrows_a, nrows);
        }
        return;
    }
    const dim3 grid(nrows, 1, 1);
    switch (block_size) {
        case  32: mul_mat_vec_f_twin<ncols_dst,  32><<<grid,  32, 0, stream>>>(a, b, nrows_a); break;
        case  64: mul_mat_vec_f_twin<ncols_dst,  64><<<grid,  64, 0, stream>>>(a, b, nrows_a); break;
        case  96: mul_mat_vec_f_twin<ncols_dst,  96><<<grid,  96, 0, stream>>>(a, b, nrows_a); break;
        case 128: mul_mat_vec_f_twin<ncols_dst, 128><<<grid, 128, 0, stream>>>(a, b, nrows_a); break;
        case 160: mul_mat_vec_f_twin<ncols_dst, 160><<<grid, 160, 0, stream>>>(a, b, nrows_a); break;
        case 192: mul_mat_vec_f_twin<ncols_dst, 192><<<grid, 192, 0, stream>>>(a, b, nrows_a); break;
        case 224: mul_mat_vec_f_twin<ncols_dst, 224><<<grid, 224, 0, stream>>>(a, b, nrows_a); break;
        case 256: mul_mat_vec_f_twin<ncols_dst, 256><<<grid, 256, 0, stream>>>(a, b, nrows_a); break;
        default: GGML_ABORT("mmvf twin: block size %d", block_size);
    }
}

static bool mmvf_twin_1wave_ok(int device, const ggml_tensor * mm) {
    return mmvf_1wave_f32_eligible(
        device, mm->src[0]->ne[0], mm->src[0]->nb[1] / sizeof(float), mm->src[1]->nb[1] / sizeof(float),
        0, 0, 0, 0, mm->src[0]->data, mm->src[1]->data);
}

static mmvf_twin_args mmvf_twin_args_of(const ggml_tensor * mm) {
    mmvf_twin_args r;
    r.x              = (const float *) mm->src[0]->data;
    r.y              = (const float *) mm->src[1]->data;
    r.dst            = (float *) mm->data;
    r.ncols2         = (int) (mm->src[0]->ne[0] / 2);
    r.stride_row     = (int) (mm->src[0]->nb[1] / sizeof(float));
    r.stride_col_y2  = (int) (mm->src[1]->nb[1] / sizeof(float) / 2);
    r.stride_col_dst = (int) (mm->nb[1] / sizeof(float));
    return r;
}

bool ggml_cuda_mmvf_twin_ok(int device, const ggml_tensor * a, const ggml_tensor * b) {
    const int cc = ggml_cuda_info().devices[device].cc;
    const int64_t T = a->src[1]->ne[1];
    if (T < 1 || T > MMVF_MAX_BATCH_SIZE || b->src[1]->ne[1] != T) return false;
    for (const ggml_tensor * mm : {a, b}) {
        const ggml_tensor * w = mm->src[0];
        const ggml_tensor * y = mm->src[1];
        if (mm->op != GGML_OP_MUL_MAT || w->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
            mm->type != GGML_TYPE_F32 || w->ne[2] != 1 || w->ne[3] != 1 || y->ne[2] != 1 || y->ne[3] != 1 ||
            mm->ne[2] != 1 || mm->ne[3] != 1 || y->ne[0] != w->ne[0] || mm->ne[0] != w->ne[1] ||
            y->nb[0] != sizeof(float) || mm->nb[0] != sizeof(float) || y->nb[1] % (2*sizeof(float)) != 0 ||
            w->ne[1] > INT_MAX / 2 || (int64_t) (w->nb[1] / sizeof(float)) * w->ne[1] > INT_MAX ||
            !ggml_cuda_should_use_mmvf(w->type, cc, w->ne, w->nb, T)) {
            return false;
        }
    }
    const bool a1 = mmvf_twin_1wave_ok(device, a);
    const bool b1 = mmvf_twin_1wave_ok(device, b);
    if (a1 && b1) return true;
    if (a1 != b1) return false;
    return ggml_cuda_mmvf_block_size(device, a->src[0]->ne[0], a->src[0]->ne[1], T, false) ==
           ggml_cuda_mmvf_block_size(device, b->src[0]->ne[0], b->src[0]->ne[1], T, false);
}

void ggml_cuda_mul_mat_vec_f_twin(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b) {
    GGML_ASSERT(ggml_cuda_mmvf_twin_ok(ctx.device, a, b));
    const int T = (int) a->src[1]->ne[1];
    const int nrows_a = (int) a->src[0]->ne[1];
    const int nrows = nrows_a + (int) b->src[0]->ne[1];
    const bool use_1wave = mmvf_twin_1wave_ok(ctx.device, a) && mmvf_twin_1wave_ok(ctx.device, b);
    const int bs = use_1wave ? 64 : ggml_cuda_mmvf_block_size(ctx.device, a->src[0]->ne[0], a->src[0]->ne[1], T, false);
    const mmvf_twin_args pa = mmvf_twin_args_of(a), pb = mmvf_twin_args_of(b);
    switch (T) {
        case 1: mul_mat_vec_f_twin_launch<1>(pa, pb, nrows_a, nrows, bs, use_1wave, ctx.stream()); break;
        case 2: mul_mat_vec_f_twin_launch<2>(pa, pb, nrows_a, nrows, bs, use_1wave, ctx.stream()); break;
        case 3: mul_mat_vec_f_twin_launch<3>(pa, pb, nrows_a, nrows, bs, use_1wave, ctx.stream()); break;
        case 4: mul_mat_vec_f_twin_launch<4>(pa, pb, nrows_a, nrows, bs, use_1wave, ctx.stream()); break;
        case 5: mul_mat_vec_f_twin_launch<5>(pa, pb, nrows_a, nrows, bs, use_1wave, ctx.stream()); break;
        case 6: mul_mat_vec_f_twin_launch<6>(pa, pb, nrows_a, nrows, bs, use_1wave, ctx.stream()); break;
        case 7: mul_mat_vec_f_twin_launch<7>(pa, pb, nrows_a, nrows, bs, use_1wave, ctx.stream()); break;
        case 8: mul_mat_vec_f_twin_launch<8>(pa, pb, nrows_a, nrows, bs, use_1wave, ctx.stream()); break;
        default: GGML_ABORT("mmvf twin: %d columns", T);
    }
    CUDA_CHECK(cudaGetLastError());
}
#else
bool ggml_cuda_mmvf_twin_ok(int, const ggml_tensor *, const ggml_tensor *) { return false; }
void ggml_cuda_mul_mat_vec_f_twin(ggml_backend_cuda_context &, ggml_tensor *, ggml_tensor *) { GGML_ABORT("HIP only"); }
#endif // defined(GGML_USE_HIP)

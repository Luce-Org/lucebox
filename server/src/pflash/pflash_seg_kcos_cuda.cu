// Adjacent-segment mean-key cosine GPU kernels (shared CUDA/HIP via hip_compat).
// See pflash_seg_kcos.h.

#include "pflash_seg_kcos.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace luce::common {

namespace {

constexpr int kBlock = 256;

__device__ __forceinline__ float block_reduce_max(float val, float * s_reduce) {
    s_reduce[threadIdx.x] = val;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_reduce[threadIdx.x] = fmaxf(s_reduce[threadIdx.x], s_reduce[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const float out = s_reduce[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_reduce_sum(float val, float * s_reduce) {
    s_reduce[threadIdx.x] = val;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_reduce[threadIdx.x] += s_reduce[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float out = s_reduce[0];
    __syncthreads();
    return out;
}

// Scale-safe pure-FP32 L2 normalization: avoids overflow at 1e20..FLT_MAX and underflow down to 1e-38
// without any device FP64 arithmetic. Writes fallback[d] (or 0.0f) when non-finite or below 1e-8.
__device__ void block_l2_normalize_fp32(
        float * vec,
        int k_dim,
        float * s_reduce,
        uint32_t * s_flag,
        const float * fallback) {
    if (threadIdx.x == 0) *s_flag = 0u;
    __syncthreads();
    float local_max = 0.0f;
    bool local_bad = false;
    for (int d = threadIdx.x; d < k_dim; d += kBlock) {
        const float v = vec[d];
        if (!isfinite(v)) {
            local_bad = true;
        } else {
            const float av = fabsf(v);
            if (av > local_max) local_max = av;
        }
    }
    if (local_bad) atomicOr(s_flag, 1u);
    const float vmax = block_reduce_max(local_max, s_reduce);
    const bool ok_max = (*s_flag == 0u) && (vmax > 0.0f) && isfinite(vmax);

    float s_norm = 0.0f;
    if (ok_max) {
        const float inv_vmax = 1.0f / vmax;
        float local_sq = 0.0f;
        for (int d = threadIdx.x; d < k_dim; d += kBlock) {
            const float r = vec[d] * inv_vmax;
            local_sq = fmaf(r, r, local_sq);
        }
        s_norm = sqrtf(block_reduce_sum(local_sq, s_reduce));
    }

    const bool ok = ok_max && isfinite(s_norm) && (s_norm > 0.0f) && (vmax > (1e-8f / s_norm));
    if (ok) {
        const float inv_vmax = 1.0f / vmax;
        const float inv_sn = 1.0f / s_norm;
        for (int d = threadIdx.x; d < k_dim; d += kBlock) {
            vec[d] = (vec[d] * inv_vmax) * inv_sn;
        }
    } else if (fallback) {
        for (int d = threadIdx.x; d < k_dim; d += kBlock) {
            vec[d] = fallback[d];
        }
    } else {
        for (int d = threadIdx.x; d < k_dim; d += kBlock) {
            vec[d] = 0.0f;
        }
    }
}

// Grid: N blocks (one block per segment), blockDim = 256.
// Accumulates mean key vector `k_bar` (and optionally mass-weighted key vector `k_att`)
// for segment i in a single pass over `keys`, L2-normalizing in-place.
__global__ void pflash_seg_mean_keys_kernel(
        const float * __restrict__ keys,
        const int32_t * __restrict__ bounds,
        float * __restrict__ seg_keys,
        const float * __restrict__ token_mass,
        float * __restrict__ seg_katt,
        int n_segments,
        int k_dim) {
    const int seg = blockIdx.x;
    if (seg >= n_segments) return;
    const int begin = bounds[2 * seg];
    const int end   = bounds[2 * seg + 1];
    const int len   = end > begin ? (end - begin) : 0;
    const float inv_len = len > 0 ? (1.0f / (float) len) : 0.0f;
    const bool do_katt = (token_mass != nullptr && seg_katt != nullptr);

    __shared__ float s_reduce[kBlock];
    __shared__ uint32_t s_flag;

    bool use_att = false;
    float m_max = 0.0f;
    float inv_scaled_msum = 0.0f;
    if (do_katt && len > 0) {
        if (threadIdx.x == 0) s_flag = 0u;
        __syncthreads();
        float local_mmax = 0.0f;
        bool local_mbad = false;
        for (int t = begin + threadIdx.x; t < end; t += kBlock) {
            const float mt = token_mass[t];
            if (mt > 0.0f) {
                if (!isfinite(mt)) local_mbad = true;
                else if (mt > local_mmax) local_mmax = mt;
            }
        }
        if (local_mbad) atomicOr(&s_flag, 1u);
        m_max = block_reduce_max(local_mmax, s_reduce);
        if (s_flag == 0u && m_max > 0.0f && isfinite(m_max)) {
            const float inv_mmax = 1.0f / m_max;
            float local_msum = 0.0f;
            for (int t = begin + threadIdx.x; t < end; t += kBlock) {
                const float mt = token_mass[t];
                if (mt > 0.0f && isfinite(mt)) local_msum += mt * inv_mmax;
            }
            const float scaled_msum = block_reduce_sum(local_msum, s_reduce);
            if (scaled_msum > 0.0f && isfinite(scaled_msum) && (m_max > (1e-18f / scaled_msum))) {
                use_att = true;
                inv_scaled_msum = 1.0f / scaled_msum;
            }
        }
    }

    float * dst = seg_keys + (size_t) seg * (size_t) k_dim;
    float * dst_att = do_katt ? (seg_katt + (size_t) seg * (size_t) k_dim) : nullptr;
    const float inv_mmax_w = use_att ? (1.0f / m_max) : 0.0f;
    for (int d = threadIdx.x; d < k_dim; d += kBlock) {
        float acc = 0.0f;
        float acc_att = 0.0f;
        if (use_att) {
            for (int t = begin; t < end; ++t) {
                const float kv = keys[(size_t) t * (size_t) k_dim + (size_t) d];
                acc += kv;
                const float mt = token_mass[t];
                if (mt > 0.0f) {
                    const float wt = (mt * inv_mmax_w) * inv_scaled_msum;
                    acc_att = fmaf(wt, kv, acc_att);
                }
            }
        } else {
            for (int t = begin; t < end; ++t) {
                acc += keys[(size_t) t * (size_t) k_dim + (size_t) d];
            }
        }
        dst[d] = acc * inv_len;
        if (do_katt) {
            dst_att[d] = acc_att;
        }
    }

    block_l2_normalize_fp32(dst, k_dim, s_reduce, &s_flag, nullptr);

    if (do_katt) {
        if (use_att) {
            block_l2_normalize_fp32(dst_att, k_dim, s_reduce, &s_flag, dst);
        } else {
            for (int d = threadIdx.x; d < k_dim; d += kBlock) {
                dst_att[d] = dst[d];
            }
        }
    }
}

// Grid: N blocks (one block per segment), blockDim = 256.
// Writes clamped cosine similarity between normalized seg_keys[i-1] and seg_keys[i] to kcos_out[i].
__global__ void pflash_adj_kcos_kernel(
        const float * __restrict__ seg_keys,
        float * __restrict__ kcos_out,
        int n_segments,
        int k_dim) {
    const int seg = blockIdx.x;
    if (seg >= n_segments) return;
    if (seg == 0) {
        if (threadIdx.x == 0) kcos_out[0] = 0.0f;
        return;
    }
    const float * a = seg_keys + (size_t) (seg - 1) * (size_t) k_dim;
    const float * b = seg_keys + (size_t) seg * (size_t) k_dim;
    float local_dot = 0.0f;
    for (int d = threadIdx.x; d < k_dim; d += kBlock) {
        local_dot += a[d] * b[d];
    }

    __shared__ float s_reduce[kBlock];
    s_reduce[threadIdx.x] = local_dot;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_reduce[threadIdx.x] += s_reduce[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float c = s_reduce[0];
        if (!isfinite(c) || c < 0.0f) c = 0.0f;
        else if (c > 1.0f) c = 1.0f;
        kcos_out[seg] = c;
    }
}

} // namespace

bool pflash_adjacent_segment_key_cosine_device(
        const float * keys_dev,
        const int32_t * bounds_dev,
        float * seg_keys_dev,
        float * kcos_dev,
        int n_segments,
        int k_dim,
        void * stream_ptr,
        const float * token_mass_dev,
        float * seg_katt_dev) {
    if (!keys_dev || !bounds_dev || !seg_keys_dev || !kcos_dev ||
        n_segments <= 0 || k_dim <= 0) {
        return false;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    (void)cudaGetLastError();  // discard any unrelated prior status
    pflash_seg_mean_keys_kernel<<<n_segments, kBlock, 0, stream>>>(
        keys_dev, bounds_dev, seg_keys_dev, token_mass_dev, seg_katt_dev, n_segments, k_dim);
    if (cudaGetLastError() != cudaSuccess) return false;
    pflash_adj_kcos_kernel<<<n_segments, kBlock, 0, stream>>>(
        seg_keys_dev, kcos_dev, n_segments, k_dim);
    if (cudaGetLastError() != cudaSuccess) return false;
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

} // namespace luce::common

#include "qsa-ids.cuh"

#include <climits>

// One CTA per query; only selected ids are sorted, never scores. No warp-size or ISA assumptions.
static __global__ void qsa_decode_ids(
        const char * blocks, const size_t row_stride, const int32_t * positions, int32_t * ids,
        const int budget, const int ratio, const int sort_size,
        const int32_t * map, const int n_chunks, const int chunk) {
    extern __shared__ int32_t sorted[];
    const int tid = threadIdx.x;
    const int32_t * row = (const int32_t *) (blocks + (size_t) blockIdx.x * row_stride);
#if defined(GGML_USE_HIP)
    if (sort_size <= 32 && warpSize == 32) {
        if (tid < 32) {
            int32_t val = tid < budget ? row[tid] : INT_MAX;
            for (int width = 2; width <= sort_size; width <<= 1) {
                for (int stride = width >> 1; stride > 0; stride >>= 1) {
                    const int32_t peer = __shfl_xor(val, stride, 32);
                    const bool swap = (tid & stride)
                        ? (((tid & width) == 0) ? (peer > val) : (peer < val))
                        : (((tid & width) == 0) ? (val > peer) : (val < peer));
                    if (swap) {
                        val = peer;
                    }
                }
            }
            if (tid < sort_size) {
                sorted[tid] = val;
            }
        }
        __syncthreads();
    } else if (sort_size == 512 && blockDim.x == 256 && warpSize == 32) {
        for (int j = tid; j < sort_size; j += blockDim.x) {
            sorted[j] = j < budget ? row[j] : INT_MAX;
        }
        __syncthreads();
        int32_t v0 = sorted[tid];
        int32_t v1 = sorted[tid + 256];
        for (int width = 2; width <= 32; width <<= 1) {
            for (int stride = width >> 1; stride > 0; stride >>= 1) {
                const int32_t p0 = __shfl_xor(v0, stride);
                const int32_t p1 = __shfl_xor(v1, stride);
                const bool dir = (tid & width) == 0;
                const bool lo  = (tid & stride) == 0;
                const int32_t a0 = lo ? v0 : p0, b0 = lo ? p0 : v0;
                if (dir ? a0 > b0 : a0 < b0) v0 = p0;
                const int32_t a1 = lo ? v1 : p1, b1 = lo ? p1 : v1;
                if (dir ? a1 > b1 : a1 < b1) v1 = p1;
            }
        }
        sorted[tid]       = v0;
        sorted[tid + 256] = v1;
        __syncthreads();
        for (int width = 64; width <= 512; width <<= 1) {
            int stride = width >> 1;
            for (; stride >= 32; stride >>= 1) {
                const int peer = tid ^ stride;
                if (stride == 256) {
                    const int32_t a = sorted[tid], b = sorted[tid + 256];
                    if (a > b) {
                        sorted[tid]       = b;
                        sorted[tid + 256] = a;
                    }
                } else if (peer > tid) {
                    const bool dir0 = (tid & width) == 0;
                    const bool dir1 = ((tid + 256) & width) == 0;
                    const int32_t a0 = sorted[tid], b0 = sorted[peer];
                    if (dir0 ? a0 > b0 : a0 < b0) {
                        sorted[tid]  = b0;
                        sorted[peer] = a0;
                    }
                    const int32_t a1 = sorted[tid + 256], b1 = sorted[peer + 256];
                    if (dir1 ? a1 > b1 : a1 < b1) {
                        sorted[tid + 256]  = b1;
                        sorted[peer + 256] = a1;
                    }
                }
                __syncthreads();
            }
            v0 = sorted[tid];
            v1 = sorted[tid + 256];
            for (; stride > 0; stride >>= 1) {
                const int32_t p0 = __shfl_xor(v0, stride);
                const int32_t p1 = __shfl_xor(v1, stride);
                const bool dir0 = (tid & width) == 0;
                const bool dir1 = ((tid + 256) & width) == 0;
                const bool lo   = (tid & stride) == 0;
                const int32_t a0 = lo ? v0 : p0, b0 = lo ? p0 : v0;
                if (dir0 ? a0 > b0 : a0 < b0) v0 = p0;
                const int32_t a1 = lo ? v1 : p1, b1 = lo ? p1 : v1;
                if (dir1 ? a1 > b1 : a1 < b1) v1 = p1;
            }
            sorted[tid]       = v0;
            sorted[tid + 256] = v1;
            __syncthreads();
        }
    } else
#endif
    {
        for (int j = tid; j < sort_size; j += blockDim.x) {
            sorted[j] = j < budget ? row[j] : INT_MAX;
        }
        __syncthreads();
        for (int width = 2; width <= sort_size; width <<= 1) {
            for (int stride = width >> 1; stride > 0; stride >>= 1) {
                for (int j = tid; j < sort_size; j += blockDim.x) {
                    const int peer = j ^ stride;
                    if (peer > j) {
                        const int32_t a = sorted[j], b = sorted[peer];
                        if ((j & width) == 0 ? a > b : a < b) {
                            sorted[j] = b;
                            sorted[peer] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    const int n_ids = budget * ratio + ratio - 1;
    int32_t * out = ids + (size_t) blockIdx.x * n_ids;
    const int64_t pos = positions[blockIdx.x];
    const int64_t br = ((pos + 1) / ratio) * ratio;
    const bool pow2_ratio = (ratio & (ratio - 1)) == 0;
    const int ratio_shift = pow2_ratio ? (__ffs(ratio) - 1) : 0;
    const int ratio_mask  = ratio - 1;
    const bool pow2_chunk = map && chunk > 0 && (chunk & (chunk - 1)) == 0;
    const int chunk_shift = pow2_chunk ? (__ffs(chunk) - 1) : 0;
    const int chunk_mask  = chunk - 1;
    for (int j = tid; j < n_ids; j += blockDim.x) {
        int32_t id;
        if (j < budget * ratio) {
            const int j_blk = pow2_ratio ? (j >> ratio_shift) : (j / ratio);
            const int j_off = pow2_ratio ? (j & ratio_mask)   : (j % ratio);
            const int64_t first = (int64_t) ratio * sorted[j_blk];
            id = first + ratio - 1 <= pos ? (int32_t) (first + j_off) : -1;
        } else {
            const int64_t cell = br + j - budget * ratio;
            id = cell <= pos ? (int32_t) cell : -1;
        }
        if (map && id >= 0) {   // paged pool: position -> arena row, -1 when the chunk is not resident
            const int32_t cidx = pow2_chunk ? (id >> chunk_shift) : (id / chunk);
            const int32_t coff = pow2_chunk ? (id & chunk_mask)   : (id % chunk);
            const int32_t base = cidx < n_chunks ? map[cidx] : -1;
            id = base < 0 ? -1 : base + coff;
        }
        out[j] = id;
    }
}

void ggml_cuda_op_qsa_decode_ids(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * blocks = dst->src[0];
    const int budget = (int) blocks->ne[0];
    const int ratio = ggml_get_op_params_i32(dst, 0);
    int sort_size = 1;
    while (sort_size < budget) {
        sort_size <<= 1;
    }
    qsa_decode_ids<<<blocks->ne[1], 256, sort_size * sizeof(int32_t), ctx.stream()>>>(
        (const char *) blocks->data, blocks->nb[1], (const int32_t *) dst->src[1]->data,
        (int32_t *) dst->data, budget, ratio, sort_size,
        dst->src[2] ? (const int32_t *) dst->src[2]->data : nullptr, dst->src[2] ? (int) dst->src[2]->ne[0] : 0,
        ggml_get_op_params_i32(dst, 1));
}

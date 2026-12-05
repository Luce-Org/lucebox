// See kvflash_fused_mass_cuda.h.

#include "kvflash_fused_mass_cuda.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace luce::common {

namespace {

constexpr int kCpb = 2;        // chunks per block: q registers are reused across them
constexpr int kTop = 8;        // kExactTopPlanes

__device__ __forceinline__ int dp4a_i8(int a, int b, int c) {
#if defined(__HIP_PLATFORM_AMD__)
#  if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#  elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#  else
    const signed char * x = reinterpret_cast<const signed char *>(&a);
    const signed char * y = reinterpret_cast<const signed char *>(&b);
    return c + x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3];
#  endif
#else
    return __dp4a(a, b, c);
#endif
}

struct KPtrs {
    const uint8_t * pool[kFusedMaxLayers];
    const uint8_t * copy[kFusedMaxLayers];
    size_t pool_nb2, copy_nb2;
};

struct PartArgs {
    int L, HK, Hq, G, D, nblk, ct, C, nq;   // nq = queries in this tile
    int q0;                                 // first query of the tile (offset into q8/qd)
    int planes;
};

template <int NBLK, int CT>
__global__ void partials_kernel(KPtrs kp, PartArgs a, const int * __restrict__ src, const int8_t * __restrict__ q8,
                                const float * __restrict__ qd, float * __restrict__ part) {
    __shared__ __align__(16) int   sq[kCpb][CT * NBLK * 8];
    __shared__ float               sd[kCpb][CT * NBLK];
    const int l = blockIdx.z, hk = blockIdx.y, c0 = blockIdx.x * kCpb;
    const int nc = min(kCpb, a.C - c0);
    for (int cc = 0; cc < nc; cc++) {
        const int s = src[c0 + cc];
        const uint8_t * base = s >= 0 ? kp.pool[l] + (size_t)hk * kp.pool_nb2 + (size_t)s * CT * NBLK * 34
                                      : kp.copy[l] + (size_t)hk * kp.copy_nb2 + (size_t)(-1 - s) * CT * NBLK * 34;
        for (int blk = threadIdx.x; blk < CT * NBLK; blk += blockDim.x) {
            const uint8_t * bp = base + (size_t)blk * 34;
            const unsigned short dh = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
            sd[cc][blk] = __half2float(__ushort_as_half(dh));
            int * dst = &sq[cc][blk * 8];
#pragma unroll
            for (int i = 0; i < 8; i++)
                dst[i] = (int)bp[2 + 4 * i] | ((int)bp[3 + 4 * i] << 8) | ((int)bp[4 + 4 * i] << 16) | ((int)bp[5 + 4 * i] << 24);
        }
    }
    __syncthreads();
    const int P = a.nq * a.G;
    const float scale = 1.4426950408889634f / sqrtf((float)(NBLK * 32));
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int i = p / a.G, g = p - i * a.G;
        const int x = l * a.Hq + hk * a.G + g;
        const size_t qi = ((size_t)(a.q0 + i) * a.planes + x);
        const int4 * qp = reinterpret_cast<const int4 *>(q8 + qi * (NBLK * 32));
        int qv[NBLK * 8];
        float qs[NBLK];
#pragma unroll
        for (int b = 0; b < NBLK; b++) {
            const int4 v0 = qp[2 * b], v1 = qp[2 * b + 1];
            qv[b * 8 + 0] = v0.x; qv[b * 8 + 1] = v0.y; qv[b * 8 + 2] = v0.z; qv[b * 8 + 3] = v0.w;
            qv[b * 8 + 4] = v1.x; qv[b * 8 + 5] = v1.y; qv[b * 8 + 6] = v1.z; qv[b * 8 + 7] = v1.w;
            qs[b] = qd[qi * NBLK + b];
        }
        for (int cc = 0; cc < nc; cc++) {
            float mx = -INFINITY, sum = 0.0f;
#pragma unroll 2
            for (int t = 0; t < CT; t++) {
                float acc = 0.0f;
#pragma unroll
                for (int b = 0; b < NBLK; b++) {
                    const int4 * kv = reinterpret_cast<const int4 *>(&sq[cc][(t * NBLK + b) * 8]);
                    const int4 k0 = kv[0], k1 = kv[1];
                    int isum = 0;
                    isum = dp4a_i8(k0.x, qv[b * 8 + 0], isum); isum = dp4a_i8(k0.y, qv[b * 8 + 1], isum);
                    isum = dp4a_i8(k0.z, qv[b * 8 + 2], isum); isum = dp4a_i8(k0.w, qv[b * 8 + 3], isum);
                    isum = dp4a_i8(k1.x, qv[b * 8 + 4], isum); isum = dp4a_i8(k1.y, qv[b * 8 + 5], isum);
                    isum = dp4a_i8(k1.z, qv[b * 8 + 6], isum); isum = dp4a_i8(k1.w, qv[b * 8 + 7], isum);
                    acc += (sd[cc][t * NBLK + b] * qs[b]) * (float)isum;
                }
                const float lgt = acc * scale;
                if (lgt > mx) { sum *= exp2f(mx - lgt); mx = lgt; }
                sum += exp2f(lgt - mx);
            }
            float * o = part + (((size_t)i * a.planes + x) * a.C + (c0 + cc)) * 2;
            o[0] = mx;
            o[1] = sum;
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__))
#  define LUCE_FUSED_WMMA 1
typedef int v2i_t __attribute__((ext_vector_type(2)));
typedef int v8i_t __attribute__((ext_vector_type(8)));
#endif

template <int NBLK, int CT>
__global__ void partials_wmma_kernel(KPtrs kp, PartArgs a, const int * __restrict__ src, const int8_t * __restrict__ q8,
                                     const float * __restrict__ qd, float * __restrict__ part) {
#ifdef LUCE_FUSED_WMMA
    constexpr int RS = NBLK * 8 + 4;
    __shared__ __align__(16) int   sq[kCpb][CT * RS];
    __shared__ __align__(16) float sd[kCpb][NBLK * CT];
    const int l = blockIdx.z, hk = blockIdx.y, c0 = blockIdx.x * kCpb;
    const int nc = min(kCpb, a.C - c0);
    for (int cc = 0; cc < nc; cc++) {
        const int s = src[c0 + cc];
        const uint8_t * base = s >= 0 ? kp.pool[l] + (size_t)hk * kp.pool_nb2 + (size_t)s * CT * NBLK * 34
                                      : kp.copy[l] + (size_t)hk * kp.copy_nb2 + (size_t)(-1 - s) * CT * NBLK * 34;
        for (int blk = threadIdx.x; blk < CT * NBLK; blk += blockDim.x) {
            const uint8_t * bp = base + (size_t)blk * 34;
            const int t = blk / NBLK, b = blk - t * NBLK;
            const unsigned short dh = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
            sd[cc][b * CT + t] = __half2float(__ushort_as_half(dh));
            int * dst = &sq[cc][t * RS + b * 8];
#pragma unroll
            for (int i = 0; i < 8; i++)
                dst[i] = (int)bp[2 + 4 * i] | ((int)bp[3 + 4 * i] << 8) | ((int)bp[4 + 4 * i] << 16) | ((int)bp[5 + 4 * i] << 24);
        }
    }
    __syncthreads();
    const int P = a.nq * a.G, ngroups = (P + 15) / 16;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, nwaves = blockDim.x >> 5, n = lane & 15, h = lane >> 4;
    const float scale = 1.4426950408889634f / sqrtf((float)(NBLK * 32));
    for (int grp = wave; grp < ngroups; grp += nwaves) {
        const int p = min(grp * 16 + n, P - 1);
        const bool store = h == 0 && grp * 16 + n < P;
        const int i = p / a.G, g = p - i * a.G;
        const int x = l * a.Hq + hk * a.G + g;
        const size_t qi = ((size_t)(a.q0 + i) * a.planes + x);
        const int2 * qp = reinterpret_cast<const int2 *>(q8 + qi * (NBLK * 32));
        v2i_t qa[NBLK][2];
        float qs[NBLK];
#pragma unroll
        for (int b = 0; b < NBLK; b++) {
#pragma unroll
            for (int s2 = 0; s2 < 2; s2++) { const int2 v = qp[b * 4 + s2 * 2 + h]; qa[b][s2] = v2i_t{v.x, v.y}; }
            qs[b] = qd[qi * NBLK + b];
        }
        for (int cc = 0; cc < nc; cc++) {
            float lg[CT / 2];
#pragma unroll
            for (int tile = 0; tile < CT / 16; tile++) {
                float acc[8];
#pragma unroll
                for (int r = 0; r < 8; r++) acc[r] = 0.0f;
#pragma unroll
                for (int b = 0; b < NBLK; b++) {
                    v8i_t z = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int s2 = 0; s2 < 2; s2++) {
                        const int2 kv = *reinterpret_cast<const int2 *>(&sq[cc][(tile * 16 + n) * RS + b * 8 + s2 * 4 + h * 2]);
                        z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, v2i_t{kv.x, kv.y}, true, qa[b][s2], z, false);
                    }
                    const float4 d0 = *reinterpret_cast<const float4 *>(&sd[cc][b * CT + tile * 16 + h * 8]);
                    const float4 d1 = *reinterpret_cast<const float4 *>(&sd[cc][b * CT + tile * 16 + h * 8 + 4]);
                    const float dk[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
                    for (int r = 0; r < 8; r++) acc[r] += (dk[r] * qs[b]) * (float)z[r];
                }
#pragma unroll
                for (int r = 0; r < 8; r++) lg[tile * 8 + r] = acc[r] * scale;
            }
            float mx = lg[0];
#pragma unroll
            for (int r = 1; r < CT / 2; r++) mx = fmaxf(mx, lg[r]);
            float sum = 0.0f;
#pragma unroll
            for (int r = 0; r < CT / 2; r++) sum += exp2f(lg[r] - mx);
            const float mo = __shfl_xor(mx, 16), so = __shfl_xor(sum, 16);
            const float M = fmaxf(mx, mo);
            sum = sum * exp2f(mx - M) + so * exp2f(mo - M);
            if (store) {
                float * o = part + (((size_t)i * a.planes + x) * a.C + (c0 + cc)) * 2;
                o[0] = M;
                o[1] = sum;
            }
        }
    }
#endif
}

// 1 when this device's code object was compiled with the WMMA body (LUCE_FUSED_WMMA), 0 when partials_paged_wmma_kernel is empty in it.
__global__ void wmma_compiled_kernel(int * out) {
#ifdef LUCE_FUSED_WMMA
    *out = 1;
#else
    *out = 0;
#endif
}

struct PagedKPtrs {
    const uint8_t * pool[kFusedMaxLayers];
    size_t pool_nb2;
    const KvFlashK2Block * k2_dev;
    int block_size;
    int bpc;
};

__device__ __forceinline__ int unpack_k2_byte_to_i8x4(uint8_t byte) {
    const uint32_t v0 = (uint8_t)(((int)(byte & 3u) << 1) - 3);
    const uint32_t v1 = (uint8_t)(((int)((byte >> 2) & 3u) << 1) - 3);
    const uint32_t v2 = (uint8_t)(((int)((byte >> 4) & 3u) << 1) - 3);
    const uint32_t v3 = (uint8_t)(((int)((byte >> 6) & 3u) << 1) - 3);
    return (int)(v0 | (v1 << 8) | (v2 << 16) | (v3 << 24));
}

__device__ __forceinline__ KvFlashK2Block encode_q8_block_to_k2_dev(const uint8_t * bp) {
    const unsigned short dh = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
    const float d8 = __half2float(__ushort_as_half(dh));
    float vals[32];
    float mean = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        vals[j] = d8 * (float)(int8_t)bp[2 + j];
        mean += vals[j];
    }
    mean *= (1.0f / 32.0f);
    float var = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float diff = vals[j] - mean;
        var += diff * diff;
    }
    const float std_dev = sqrtf(var * (1.0f / 32.0f));
    const float step = std_dev > 1e-8f ? 0.502f * std_dev : 0.0f;
    const float inv_step = step > 0.0f ? 1.0f / step : 0.0f;

    KvFlashK2Block out;
    out.d_f16 = __half_as_ushort(__float2half(step));
    out.m_f16 = __half_as_ushort(__float2half(mean));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t packed = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = (vals[i * 4 + k] - mean) * inv_step;
            const uint8_t u = (step == 0.0f) ? 1u
                : (v < -2.0f ? 0u : (v < 0.0f ? 1u : (v < 2.0f ? 2u : 3u)));
            packed |= (uint8_t)(u << (2 * k));
        }
        out.q[i] = packed;
    }
    return out;
}

__global__ void quantize_paged_q8_to_k2_kernel(
        PagedKPtrs kp, int L, int HK, int nblk, int ct,
        const int32_t * __restrict__ phys_blocks,
        const int32_t * __restrict__ dst_k2_slots,
        KvFlashK2Block * __restrict__ k2_out) {
    const int chunk_idx = blockIdx.x;
    const int hk = blockIdx.y;
    const int l = blockIdx.z;
    const int dst_slot = dst_k2_slots[chunk_idx];
    if (dst_slot < 0) return;

    const int total_blks = ct * nblk;
    const size_t row_bytes = (size_t)nblk * 34;
    const uint8_t * head_base = kp.pool[l] + (size_t)hk * kp.pool_nb2;
    KvFlashK2Block * dst_base =
        k2_out + (((size_t)dst_slot * L + l) * HK + hk) * (size_t)total_blks;

    for (int blk = threadIdx.x; blk < total_blks; blk += blockDim.x) {
        const int t = blk / nblk;
        const int b = blk - t * nblk;
        const int phys = phys_blocks[chunk_idx * kp.bpc + (t / kp.block_size)];
        if (phys < 0) continue;
        const int local_t = t % kp.block_size;
        const uint8_t * bp = head_base + ((size_t)phys * kp.block_size + local_t) * row_bytes + (size_t)b * 34;
        dst_base[blk] = encode_q8_block_to_k2_dev(bp);
    }
}

__global__ void quantize_flat_q8_to_k2_kernel(
        const uint8_t * __restrict__ flat_q8,
        int L, int HK, int total_blks,
        const int32_t * __restrict__ dst_k2_slots,
        KvFlashK2Block * __restrict__ k2_out) {
    const int chunk_idx = blockIdx.x;
    const int hk = blockIdx.y;
    const int l = blockIdx.z;
    const int dst_slot = dst_k2_slots[chunk_idx];
    if (dst_slot < 0) return;

    const size_t plane_off = (((size_t)chunk_idx * L + l) * HK + hk) * (size_t)total_blks;
    const uint8_t * src_base = flat_q8 + plane_off * 34;
    KvFlashK2Block * dst_base =
        k2_out + (((size_t)dst_slot * L + l) * HK + hk) * (size_t)total_blks;

    for (int blk = threadIdx.x; blk < total_blks; blk += blockDim.x) {
        dst_base[blk] = encode_q8_block_to_k2_dev(src_base + (size_t)blk * 34);
    }
}

template <int NBLK, int CT>
__global__ void partials_paged_kernel(
        PagedKPtrs kp, PartArgs a,
        const int32_t * __restrict__ chunk_k2_slot,
        const int32_t * __restrict__ chunk_blocks,
        const int8_t * __restrict__ q8,
        const float * __restrict__ qd,
        const float * __restrict__ qsum,
        float * __restrict__ part) {
    __shared__ __align__(16) int   sq[kCpb][CT * NBLK * 8];
    __shared__ float               sd[kCpb][CT * NBLK];
    __shared__ float               sm[kCpb][CT * NBLK];
    __shared__ uint8_t             absent[kCpb];

    const int l = blockIdx.z, hk = blockIdx.y, c0 = blockIdx.x * kCpb;
    const int nc = min(kCpb, a.C - c0);
    const size_t row_bytes = (size_t)NBLK * 34;

    int active_chunks = 0;
    for (int cc = 0; cc < nc; cc++) {
        const int k2s = chunk_k2_slot[c0 + cc];
        if (k2s == -2) {
            if (threadIdx.x == 0) absent[cc] = 2;
            continue;
        }
        ++active_chunks;
        if (k2s >= 0) {
            if (threadIdx.x == 0) absent[cc] = 0;
            const KvFlashK2Block * base =
                kp.k2_dev + (((size_t)k2s * a.L + l) * a.HK + hk) * (size_t)(CT * NBLK);
            for (int blk = threadIdx.x; blk < CT * NBLK; blk += blockDim.x) {
                const KvFlashK2Block kb = base[blk];
                sd[cc][blk] = __half2float(__ushort_as_half(kb.d_f16));
                sm[cc][blk] = __half2float(__ushort_as_half(kb.m_f16));
                int * dst = &sq[cc][blk * 8];
#pragma unroll
                for (int i = 0; i < 8; i++) dst[i] = unpack_k2_byte_to_i8x4(kb.q[i]);
            }
        } else {
            const int32_t * blks = chunk_blocks + (size_t)(c0 + cc) * kp.bpc;
            const bool is_abs = (blks[0] < 0);
            if (threadIdx.x == 0) absent[cc] = is_abs ? 1 : 0;
            if (!is_abs) {
                const uint8_t * head_base = kp.pool[l] + (size_t)hk * kp.pool_nb2;
                for (int blk = threadIdx.x; blk < CT * NBLK; blk += blockDim.x) {
                    const int t = blk / NBLK;
                    const int b = blk - t * NBLK;
                    const int phys = blks[t / kp.block_size];
                    const int local_t = t % kp.block_size;
                    const uint8_t * bp = head_base + ((size_t)phys * kp.block_size + local_t) * row_bytes + (size_t)b * 34;
                    const unsigned short dh = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
                    sd[cc][blk] = __half2float(__ushort_as_half(dh));
                    sm[cc][blk] = 0.0f;
                    int * dst = &sq[cc][blk * 8];
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        dst[i] = (int)bp[2 + 4 * i] | ((int)bp[3 + 4 * i] << 8) | ((int)bp[4 + 4 * i] << 16) | ((int)bp[5 + 4 * i] << 24);
                }
            }
        }
    }
    if (active_chunks == 0) return;
    __syncthreads();

    const int P = a.nq * a.G;
    const float scale = 1.4426950408889634f / sqrtf((float)(NBLK * 32));
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int i = p / a.G, g = p - i * a.G;
        const int x = l * a.Hq + hk * a.G + g;
        const size_t qi = ((size_t)(a.q0 + i) * a.planes + x);
        const int4 * qp = reinterpret_cast<const int4 *>(q8 + qi * (NBLK * 32));
        int qv[NBLK * 8];
        float qs[NBLK];
        float qsm[NBLK];
#pragma unroll
        for (int b = 0; b < NBLK; b++) {
            const int4 v0 = qp[2 * b], v1 = qp[2 * b + 1];
            qv[b * 8 + 0] = v0.x; qv[b * 8 + 1] = v0.y; qv[b * 8 + 2] = v0.z; qv[b * 8 + 3] = v0.w;
            qv[b * 8 + 4] = v1.x; qv[b * 8 + 5] = v1.y; qv[b * 8 + 6] = v1.z; qv[b * 8 + 7] = v1.w;
            qs[b] = qd[qi * NBLK + b];
            qsm[b] = qsum[qi * NBLK + b];
        }
        for (int cc = 0; cc < nc; cc++) {
            if (absent[cc] == 2) continue;
            float * o = part + (((size_t)i * a.planes + x) * a.C + (c0 + cc)) * 2;
            if (absent[cc]) {
                o[0] = -INFINITY;
                o[1] = 0.0f;
                continue;
            }
            float mx = -INFINITY, sum = 0.0f;
#pragma unroll 2
            for (int t = 0; t < CT; t++) {
                float acc = 0.0f;
#pragma unroll
                for (int b = 0; b < NBLK; b++) {
                    const int4 * kv = reinterpret_cast<const int4 *>(&sq[cc][(t * NBLK + b) * 8]);
                    const int4 k0 = kv[0], k1 = kv[1];
                    int isum = 0;
                    isum = dp4a_i8(k0.x, qv[b * 8 + 0], isum); isum = dp4a_i8(k0.y, qv[b * 8 + 1], isum);
                    isum = dp4a_i8(k0.z, qv[b * 8 + 2], isum); isum = dp4a_i8(k0.w, qv[b * 8 + 3], isum);
                    isum = dp4a_i8(k1.x, qv[b * 8 + 4], isum); isum = dp4a_i8(k1.y, qv[b * 8 + 5], isum);
                    isum = dp4a_i8(k1.z, qv[b * 8 + 6], isum); isum = dp4a_i8(k1.w, qv[b * 8 + 7], isum);
                    acc += (sd[cc][t * NBLK + b] * qs[b]) * (float)isum + sm[cc][t * NBLK + b] * qsm[b];
                }
                const float lgt = acc * scale;
                if (lgt > mx) { sum *= exp2f(mx - lgt); mx = lgt; }
                sum += exp2f(lgt - mx);
            }
            o[0] = mx;
            o[1] = sum;
        }
    }
}

template <int NBLK, int CT>
__global__ void partials_paged_wmma_kernel(
        PagedKPtrs kp, PartArgs a,
        const int32_t * __restrict__ chunk_k2_slot,
        const int32_t * __restrict__ chunk_blocks,
        const int8_t * __restrict__ q8,
        const float * __restrict__ qd,
        const float * __restrict__ qsum,
        float * __restrict__ part) {
#ifdef LUCE_FUSED_WMMA
    constexpr int RS = NBLK * 8 + 4;
    __shared__ __align__(16) int   sq[kCpb][CT * RS];
    __shared__ __align__(16) float sd[kCpb][NBLK * CT];
    __shared__ __align__(16) float sm[kCpb][NBLK * CT];
    __shared__ uint8_t             absent[kCpb];

    const int l = blockIdx.z, hk = blockIdx.y, c0 = blockIdx.x * kCpb;
    const int nc = min(kCpb, a.C - c0);
    const size_t row_bytes = (size_t)NBLK * 34;

    int active_chunks = 0;
    for (int cc = 0; cc < nc; cc++) {
        const int k2s = chunk_k2_slot[c0 + cc];
        if (k2s == -2) {
            if (threadIdx.x == 0) absent[cc] = 2;
            continue;
        }
        ++active_chunks;
        if (k2s >= 0) {
            if (threadIdx.x == 0) absent[cc] = 0;
            const KvFlashK2Block * base =
                kp.k2_dev + (((size_t)k2s * a.L + l) * a.HK + hk) * (size_t)(CT * NBLK);
            for (int blk = threadIdx.x; blk < CT * NBLK; blk += blockDim.x) {
                const int t = blk / NBLK, b = blk - t * NBLK;
                const KvFlashK2Block kb = base[blk];
                sd[cc][b * CT + t] = __half2float(__ushort_as_half(kb.d_f16));
                sm[cc][b * CT + t] = __half2float(__ushort_as_half(kb.m_f16));
                int * dst = &sq[cc][t * RS + b * 8];
#pragma unroll
                for (int i = 0; i < 8; i++) dst[i] = unpack_k2_byte_to_i8x4(kb.q[i]);
            }
        } else {
            const int32_t * blks = chunk_blocks + (size_t)(c0 + cc) * kp.bpc;
            const bool is_abs = (blks[0] < 0);
            if (threadIdx.x == 0) absent[cc] = is_abs ? 1 : 0;
            if (!is_abs) {
                const uint8_t * head_base = kp.pool[l] + (size_t)hk * kp.pool_nb2;
                for (int blk = threadIdx.x; blk < CT * NBLK; blk += blockDim.x) {
                    const int t = blk / NBLK, b = blk - t * NBLK;
                    const int phys = blks[t / kp.block_size];
                    const int local_t = t % kp.block_size;
                    const uint8_t * bp = head_base + ((size_t)phys * kp.block_size + local_t) * row_bytes + (size_t)b * 34;
                    const unsigned short dh = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
                    sd[cc][b * CT + t] = __half2float(__ushort_as_half(dh));
                    sm[cc][b * CT + t] = 0.0f;
                    int * dst = &sq[cc][t * RS + b * 8];
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        dst[i] = (int)bp[2 + 4 * i] | ((int)bp[3 + 4 * i] << 8) | ((int)bp[4 + 4 * i] << 16) | ((int)bp[5 + 4 * i] << 24);
                }
            }
        }
    }
    if (active_chunks == 0) return;
    __syncthreads();

    const int P = a.nq * a.G, ngroups = (P + 15) / 16;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, nwaves = blockDim.x >> 5, n = lane & 15, h = lane >> 4;
    const float scale = 1.4426950408889634f / sqrtf((float)(NBLK * 32));
    for (int grp = wave; grp < ngroups; grp += nwaves) {
        const int p = min(grp * 16 + n, P - 1);
        const bool store = h == 0 && grp * 16 + n < P;
        const int i = p / a.G, g = p - i * a.G;
        const int x = l * a.Hq + hk * a.G + g;
        const size_t qi = ((size_t)(a.q0 + i) * a.planes + x);
        const int2 * qp = reinterpret_cast<const int2 *>(q8 + qi * (NBLK * 32));
        v2i_t qa[NBLK][2];
        float qs[NBLK];
        float qsm[NBLK];
#pragma unroll
        for (int b = 0; b < NBLK; b++) {
#pragma unroll
            for (int s2 = 0; s2 < 2; s2++) { const int2 v = qp[b * 4 + s2 * 2 + h]; qa[b][s2] = v2i_t{v.x, v.y}; }
            qs[b] = qd[qi * NBLK + b];
            qsm[b] = qsum[qi * NBLK + b];
        }
        for (int cc = 0; cc < nc; cc++) {
            if (absent[cc] == 2) continue;
            if (absent[cc]) {
                if (store) {
                    float * o = part + (((size_t)i * a.planes + x) * a.C + (c0 + cc)) * 2;
                    o[0] = -INFINITY;
                    o[1] = 0.0f;
                }
                continue;
            }
            float lg[CT / 2];
#pragma unroll
            for (int tile = 0; tile < CT / 16; tile++) {
                float acc[8];
#pragma unroll
                for (int r = 0; r < 8; r++) acc[r] = 0.0f;
#pragma unroll
                for (int b = 0; b < NBLK; b++) {
                    v8i_t z = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int s2 = 0; s2 < 2; s2++) {
                        const int2 kv = *reinterpret_cast<const int2 *>(&sq[cc][(tile * 16 + n) * RS + b * 8 + s2 * 4 + h * 2]);
                        z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, v2i_t{kv.x, kv.y}, true, qa[b][s2], z, false);
                    }
                    const float4 d0 = *reinterpret_cast<const float4 *>(&sd[cc][b * CT + tile * 16 + h * 8]);
                    const float4 d1 = *reinterpret_cast<const float4 *>(&sd[cc][b * CT + tile * 16 + h * 8 + 4]);
                    const float4 m0 = *reinterpret_cast<const float4 *>(&sm[cc][b * CT + tile * 16 + h * 8]);
                    const float4 m1 = *reinterpret_cast<const float4 *>(&sm[cc][b * CT + tile * 16 + h * 8 + 4]);
                    const float dk[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
                    const float mk[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
#pragma unroll
                    for (int r = 0; r < 8; r++) acc[r] += (dk[r] * qs[b]) * (float)z[r] + mk[r] * qsm[b];
                }
#pragma unroll
                for (int r = 0; r < 8; r++) lg[tile * 8 + r] = acc[r] * scale;
            }
            float mx = lg[0];
#pragma unroll
            for (int r = 1; r < CT / 2; r++) mx = fmaxf(mx, lg[r]);
            float sum = 0.0f;
#pragma unroll
            for (int r = 0; r < CT / 2; r++) sum += exp2f(lg[r] - mx);
            const float mo = __shfl_xor(mx, 16), so = __shfl_xor(sum, 16);
            const float M = fmaxf(mx, mo);
            sum = sum * exp2f(mx - M) + so * exp2f(mo - M);
            if (store) {
                float * o = part + (((size_t)i * a.planes + x) * a.C + (c0 + cc)) * 2;
                o[0] = M;
                o[1] = sum;
            }
        }
    }
#endif
}

template <int NBLK, int CT>
static void launch_partials_paged(
        dim3 grid, int threads, cudaStream_t st, const PagedKPtrs & kp, const PartArgs & a,
        const int32_t * k2_slot, const int32_t * blks, const int8_t * q8,
        const float * qd, const float * qsum, float * part, bool wmma) {
    if (wmma) partials_paged_wmma_kernel<NBLK, CT><<<grid, threads, 0, st>>>(kp, a, k2_slot, blks, q8, qd, qsum, part);
    else      partials_paged_kernel<NBLK, CT><<<grid, threads, 0, st>>>(kp, a, k2_slot, blks, q8, qd, qsum, part);
}

static bool dispatch_partials_paged(
        int nblk, int ct, dim3 grid, int threads, cudaStream_t st, const PagedKPtrs & kp, const PartArgs & a,
        const int32_t * k2_slot, const int32_t * blks, const int8_t * q8,
        const float * qd, const float * qsum, float * part, bool wmma) {
#define KV_CASE(NB, CT) if (nblk == NB && ct == CT) { launch_partials_paged<NB, CT>(grid, threads, st, kp, a, k2_slot, blks, q8, qd, qsum, part, wmma); return true; }
    KV_CASE(8, 64) KV_CASE(8, 32) KV_CASE(8, 16) KV_CASE(4, 64) KV_CASE(4, 32) KV_CASE(4, 16) KV_CASE(2, 64) KV_CASE(2, 16)
#undef KV_CASE
    return false;
}

template <int NBLK, int CT>
static void launch_partials(dim3 grid, int threads, cudaStream_t st, const KPtrs & kp, const PartArgs & a, const int * src, const int8_t * q8,
                            const float * qd, float * part, bool wmma) {
    if (wmma) partials_wmma_kernel<NBLK, CT><<<grid, threads, 0, st>>>(kp, a, src, q8, qd, part);
    else      partials_kernel<NBLK, CT><<<grid, threads, 0, st>>>(kp, a, src, q8, qd, part);
}

static bool dispatch_partials(int nblk, int ct, dim3 grid, int threads, cudaStream_t st, const KPtrs & kp, const PartArgs & a, const int * src,
                              const int8_t * q8, const float * qd, float * part, bool wmma) {
#define KV_CASE(NB, CT) if (nblk == NB && ct == CT) { launch_partials<NB, CT>(grid, threads, st, kp, a, src, q8, qd, part, wmma); return true; }
    KV_CASE(8, 64) KV_CASE(8, 32) KV_CASE(8, 16) KV_CASE(4, 64) KV_CASE(4, 32) KV_CASE(4, 16) KV_CASE(2, 64) KV_CASE(2, 16)
#undef KV_CASE
    return false;
}

// per (query, plane): M = max local max over chunks that hold keys, Z = sum s * exp(m - M)
__global__ void plane_reduce_kernel(const float * __restrict__ part, int C, int planes, float * __restrict__ mz) {
    const size_t row = blockIdx.x;   // i * planes + x
    const float * r = part + row * C * 2;
    __shared__ float red[256];
    float mx = -INFINITY;
    for (int c = threadIdx.x; c < C; c += blockDim.x) if (r[2 * c + 1] > 0.0f) mx = fmaxf(mx, r[2 * c]);
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) { if ((int)threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]); __syncthreads(); }
    const float M = red[0];
    __syncthreads();
    float z = 0.0f;
    if (M != -INFINITY) for (int c = threadIdx.x; c < C; c += blockDim.x) if (r[2 * c + 1] > 0.0f) z += r[2 * c + 1] * exp2f(r[2 * c] - M);
    red[threadIdx.x] = z;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) { if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s]; __syncthreads(); }
    if (threadIdx.x == 0) { mz[row * 2] = M; mz[row * 2 + 1] = red[0]; }
}

// per (query, chunk): mean, top-kTop mean and max of the plane masses
__global__ void chunk_aggregate_kernel(const float * __restrict__ part, const float * __restrict__ mz, int C, int planes, int nq_tile,
                                       int q0, int nq_total, float * __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y;
    if (c >= C) return;
    float top[kTop];
#pragma unroll
    for (int k = 0; k < kTop; k++) top[k] = 0.0f;
    float mean = 0.0f, mxp = 0.0f;
    for (int x = 0; x < planes; x++) {
        const size_t row = (size_t)i * planes + x;
        const float M = mz[row * 2], Z = mz[row * 2 + 1];
        if (M == -INFINITY) continue;
        const float s = part[(row * C + c) * 2 + 1];
        const float m = s > 0.0f ? (s * exp2f(part[(row * C + c) * 2] - M)) / Z : 0.0f;
        mean += m / (float)planes;
        mxp = fmaxf(mxp, m);
        int lo = 0;
#pragma unroll
        for (int k = 1; k < kTop; k++) if (top[k] < top[lo]) lo = k;
#pragma unroll
        for (int k = 0; k < kTop; k++) if (k == lo) top[k] = fmaxf(top[k], m);
    }
    float ts = 0.0f;
#pragma unroll
    for (int k = 0; k < kTop; k++) ts += top[k];
    const size_t o = (size_t)(q0 + i) * C + c;
    out[o] = mean;
    out[(size_t)nq_total * C + o] = ts / (float)(planes < kTop ? planes : kTop);
    out[2 * (size_t)nq_total * C + o] = mxp;
}

// Whether the code object loaded for the current device holds the WMMA body. The arch name alone does not say: a build
// for gfx12-generic runs on a gfx1201 card with an empty partials_wmma_kernel, which would launch without an error and
// leave the partials unwritten. Asked once per device; any failure means no.
bool device_code_has_wmma(int dev) {
    static std::atomic<int> known[64];   // 0 not asked, 1 yes, 2 no
    if (dev < 0 || dev >= 64) return false;
    int k = known[dev].load();
    if (k == 0) {
        int * d = nullptr, got = 0;
        k = 2;
        if (cudaMalloc(&d, sizeof(int)) == cudaSuccess) {
            wmma_compiled_kernel<<<1, 1>>>(d);
            if (cudaGetLastError() == cudaSuccess && cudaMemcpy(&got, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess && got == 1) k = 1;
            cudaFree(d);
        }
        (void)cudaGetLastError();
        known[dev].store(k);
    }
    return k == 1;
}

// the WMMA kernel exists only in the gfx1200/gfx1201 device pass (LUCE_FUSED_WMMA); the host asks the device which one to launch
bool device_has_wmma() {
#if defined(__HIP_PLATFORM_AMD__)
    int dev = 0;
    hipDeviceProp_t pr;
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&pr, dev) != hipSuccess) return false;
    return kvflash_fused_arch_has_wmma(pr.gcnArchName) && device_code_has_wmma(dev);
#else
    return false;
#endif
}

bool ck(cudaError_t e, const char * what, std::string * err) {
    if (e == cudaSuccess) return true;
    if (err) *err = std::string(what) + ": " + cudaGetErrorString(e);
    (void)cudaGetLastError();   // clear the sticky error: the caller falls back to ggml-cuda, whose next launch check would abort on it
    return false;
}

}  // namespace

class KvFlashFusedWs {
public:
    ~KvFlashFusedWs() {
        for (void * p : {(void *)q8, (void *)qd, (void *)qsum, (void *)src,
                         (void *)chunk_k2, (void *)chunk_blks,
                         (void *)q_phys, (void *)q_dst, (void *)flat_q8,
                         (void *)part, (void *)mz, (void *)out,
                         (void *)xfer_planes,
                         (void *)xfer_dev[0], (void *)xfer_dev[1],
                         (void *)xfer_blks[0], (void *)xfer_blks[1]}) if (p) cudaFree(p);
        for (void * p : {(void *)xfer_pin[0], (void *)xfer_pin[1],
                         (void *)xfer_hblks[0], (void *)xfer_hblks[1],
                         (void *)xfer_hplanes}) if (p) cudaFreeHost(p);
        for (int i = 0; i < 2; ++i) {
            if (xfer_ev[i]) cudaEventDestroy(xfer_ev[i]);
        }
        if (stream) cudaStreamDestroy(stream);
    }
    cudaStream_t stream = nullptr;
    int device = -1;
    bool drain_failed = false;
    // Workspace-owned host staging for every async H2D/D2H transfer so a failed
    // drain never leaves DMA pointing at destroyed caller/local vectors.
    std::vector<uint8_t> host_in;
    std::vector<int>     host_src;
    std::vector<int32_t> host_q_phys;
    std::vector<int32_t> host_q_dst;
    std::vector<int8_t>  host_q8;
    std::vector<float>   host_qd;
    std::vector<float>   host_qsum;
    std::vector<int32_t> host_chunk_k2;
    std::vector<int32_t> host_chunk_blks;
    std::vector<int32_t> host_batch_k2;
    std::vector<float>   host_out;
    int8_t * q8 = nullptr; float * qd = nullptr; float * qsum = nullptr;
    int * src = nullptr;
    int32_t * chunk_k2 = nullptr; int32_t * chunk_blks = nullptr;
    int32_t * q_phys = nullptr; int32_t * q_dst = nullptr;
    uint8_t * flat_q8 = nullptr;
    float * part = nullptr; float * mz = nullptr; float * out = nullptr;
    size_t q8_b = 0, qd_b = 0, qsum_b = 0, src_b = 0;
    size_t chunk_k2_b = 0, chunk_blks_b = 0, q_phys_b = 0, q_dst_b = 0, flat_q8_b = 0;
    size_t part_b = 0, mz_b = 0, out_b = 0;
    // Coalesced paged KV pack/unpack + double-buffered pinned DMA staging.
    KvFlashPlaneDesc * xfer_planes = nullptr;
    KvFlashPlaneDesc * xfer_hplanes = nullptr;
    size_t xfer_planes_b = 0;
    size_t xfer_hplanes_b = 0;
    uint8_t * xfer_dev[2] = {nullptr, nullptr};
    uint8_t * xfer_pin[2] = {nullptr, nullptr};
    size_t xfer_dev_b[2] = {0, 0};
    size_t xfer_pin_b[2] = {0, 0};
    uint32_t * xfer_blks[2] = {nullptr, nullptr};
    uint32_t * xfer_hblks[2] = {nullptr, nullptr};
    size_t xfer_blks_b[2] = {0, 0};
    size_t xfer_hblks_b[2] = {0, 0};
    cudaEvent_t xfer_ev[2] = {nullptr, nullptr};
    template <class T> bool grow(T *& p, size_t & have, size_t need, std::string * err) {
        if (need <= have) return true;
        if (p) cudaFree(p);
        p = nullptr; have = 0;
        if (!ck(cudaMalloc((void **)&p, need), "cudaMalloc", err)) return false;
        have = need;
        return true;
    }
    template <class T> bool grow_pinned(T *& p, size_t & have, size_t need, std::string * err) {
        if (need <= have) return true;
        if (p) cudaFreeHost(p);
        p = nullptr; have = 0;
        if (!ck(cudaMallocHost((void **)&p, need), "cudaMallocHost", err)) return false;
        have = need;
        return true;
    }
};

namespace {

bool ensure_ws_stream(KvFlashFusedWs * ws, std::string * err) {
    if (ws->stream) return true;
    int dev = -1;
    if (!ck(cudaGetDevice(&dev), "cudaGetDevice", err)) return false;
    if (!ck(cudaStreamCreate(&ws->stream), "cudaStreamCreate", err)) return false;
    ws->device = dev;
    return true;
}

// Confirm ws->stream is idle on its owning device. Uses cudaStreamSynchronize
// directly first (which binds to the stream's owning device regardless of the
// caller's current device), and only falls back to cudaDeviceSynchronize after
// switching to ws->device (restoring the caller's device afterwards).
bool drain_ws_stream(KvFlashFusedWs * ws) {
    if (!ws || !ws->stream) return true;
    if (cudaStreamSynchronize(ws->stream) == cudaSuccess) {
        ws->drain_failed = false;
        return true;
    }
    (void)cudaGetLastError();
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    bool dev_ok = false;
    if (ws->device >= 0 && cudaSetDevice(ws->device) == cudaSuccess) {
        dev_ok = (cudaDeviceSynchronize() == cudaSuccess);
        if (have_prev && prev_dev != ws->device) (void)cudaSetDevice(prev_dev);
    }
    if (dev_ok) {
        ws->drain_failed = false;
        return true;
    }
    ws->drain_failed = true;
    (void)cudaGetLastError();
    return false;
}

bool sync_ws_stream(KvFlashFusedWs * ws, const char * what, std::string * err) {
    const cudaError_t se = cudaStreamSynchronize(ws->stream);
    if (se == cudaSuccess) return true;
    (void)ck(se, what, err);
    (void)drain_ws_stream(ws);
    return false;
}

}  // namespace

KvFlashFusedWs * kvflash_fused_ws_new() { return new KvFlashFusedWs(); }
void kvflash_fused_ws_free(KvFlashFusedWs * w) {
    if (!w) return;
    if (!kvflash_fused_ws_try_drain(w)) {
        // Persistent unconfirmed device drain: intentionally leak the entire
        // workspace (including host_in/host_out staging + device buffers + stream)
        // so in-flight DMA/kernels can never touch freed host or device memory.
        return;
    }
    delete w;
}
size_t kvflash_fused_ws_bytes(const KvFlashFusedWs * w) {
    return w ? w->q8_b + w->qd_b + w->qsum_b + w->src_b + w->chunk_k2_b + w->chunk_blks_b +
               w->q_phys_b + w->q_dst_b + w->flat_q8_b + w->part_b + w->mz_b + w->out_b +
               w->xfer_planes_b + w->xfer_dev_b[0] + w->xfer_dev_b[1] +
               w->xfer_blks_b[0] + w->xfer_blks_b[1] : 0;
}
bool kvflash_fused_ws_drain_failed(const KvFlashFusedWs * w) {
    return w ? w->drain_failed : false;
}
bool kvflash_fused_ws_try_drain(KvFlashFusedWs * w) {
    if (!w || !w->drain_failed) return true;
    return drain_ws_stream(w);
}

bool kvflash_fused_device_shares_host_memory() {
#if defined(__HIP_PLATFORM_AMD__)
    return false;
#else
    int dev = 0, integrated = 0;
    const bool ok = cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess;
    if (!ok) (void)cudaGetLastError();
    return ok && integrated != 0;
#endif
}

bool kvflash_fused_run(KvFlashFusedWs * ws, const KvFlashFusedGeom & g, const KvFlashFusedK & k, const int8_t * q8, const float * qd,
                       size_t max_partial_bytes, float * out_mean, float * out_top, float * out_max, KvFlashFusedTiming * tm,
                       std::string * err) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto fail = [&](const char * m) { if (err) *err = m; return false; };
    const int nblk = g.D / 32, G = g.Hq / std::max(g.HK, 1), planes = g.L * g.Hq;
    if (!ws || g.L <= 0 || g.L > kFusedMaxLayers || g.HK <= 0 || g.Hq % g.HK || g.D % 32 || nblk > 8 || g.ct <= 0 || g.C <= 0 || g.nq <= 0)
        return fail("fused kernel: unsupported geometry");
    if (ws->drain_failed) return fail("fused kernel: workspace poisoned by prior drain failure");
    if ((int)k.pool.size() != g.L || (int)k.src.size() != g.C) return fail("fused kernel: bad K sources");
    bool any_copy = false;
    for (int s : k.src) any_copy |= s < 0;
    if (any_copy && (int)k.copy.size() != g.L) return fail("fused kernel: device copy missing");
    KPtrs kp{};
    for (int l = 0; l < g.L; l++) { kp.pool[l] = k.pool[(size_t)l]; kp.copy[l] = any_copy ? k.copy[(size_t)l] : nullptr; }
    kp.pool_nb2 = k.pool_nb2; kp.copy_nb2 = k.copy_nb2;

    const bool wmma = g.impl == 2 || (g.impl == 0 && device_has_wmma());
    if (wmma && !device_has_wmma()) return fail("fused kernel: int8 WMMA needs gfx12");
    const size_t per_q = (size_t)planes * g.C * 2 * sizeof(float);
    int tile = (int)std::min<size_t>((size_t)g.nq, std::max<size_t>(max_partial_bytes / per_q, 1));
    if (tile < g.nq && tile > 8) tile -= tile % 8;
    if (!ensure_ws_stream(ws, err)) return false;
    const size_t q8_n = (size_t)g.nq * planes * g.D;
    const size_t qd_n = (size_t)g.nq * planes * nblk;
    if (!ws->grow(ws->q8, ws->q8_b, q8_n, err) || !ws->grow(ws->qd, ws->qd_b, qd_n * sizeof(float), err) ||
        !ws->grow(ws->src, ws->src_b, (size_t)g.C * sizeof(int), err) || !ws->grow(ws->part, ws->part_b, (size_t)tile * per_q, err) ||
        !ws->grow(ws->mz, ws->mz_b, (size_t)tile * planes * 2 * sizeof(float), err) || !ws->grow(ws->out, ws->out_b, (size_t)3 * g.nq * g.C * sizeof(float), err))
        return false;
    ws->host_q8.assign(q8, q8 + q8_n);
    ws->host_qd.assign(qd, qd + qd_n);
    ws->host_src = k.src;
    ws->host_out.resize((size_t)3 * g.nq * g.C);
    cudaStream_t st = ws->stream;
    const auto t0 = clk::now();
    if (!ck(cudaMemcpyAsync(ws->q8, ws->host_q8.data(), q8_n, cudaMemcpyHostToDevice, st), "h2d q8", err) ||
        !ck(cudaMemcpyAsync(ws->qd, ws->host_qd.data(), qd_n * sizeof(float), cudaMemcpyHostToDevice, st), "h2d qd", err) ||
        !ck(cudaMemcpyAsync(ws->src, ws->host_src.data(), (size_t)g.C * sizeof(int), cudaMemcpyHostToDevice, st), "h2d src", err) ||
        !sync_ws_stream(ws, "sync up", err)) {
        (void)drain_ws_stream(ws);
        return false;
    }
    const double t_up = ms(t0, clk::now());
    double t_kernel = 0, t_reduce = 0;
    int tiles = 0;
    for (int q0 = 0; q0 < g.nq; q0 += tile, tiles++) {
        const int nqt = std::min(tile, g.nq - q0);
        PartArgs a{g.L, g.HK, g.Hq, G, g.D, nblk, g.ct, g.C, nqt, q0, planes};
        const int P = nqt * G;
        const int threads = wmma ? std::min(12, (P + 15) / 16) * 32 : std::min(256, (P + 31) / 32 * 32);
        const auto ta = clk::now();
        dim3 grid((g.C + kCpb - 1) / kCpb, g.HK, g.L);
        if (!dispatch_partials(nblk, g.ct, grid, threads, st, kp, a, ws->src, ws->q8, ws->qd, ws->part, wmma)) return fail("fused kernel: unsupported (D, chunk tokens)");
        if (!ck(cudaGetLastError(), "partials launch", err) || !sync_ws_stream(ws, "partials", err)) return false;
        const auto tb = clk::now();
        plane_reduce_kernel<<<nqt * planes, 256, 0, st>>>(ws->part, g.C, planes, ws->mz);
        dim3 g2((g.C + 127) / 128, nqt);
        chunk_aggregate_kernel<<<g2, 128, 0, st>>>(ws->part, ws->mz, g.C, planes, nqt, q0, g.nq, ws->out);
        if (!ck(cudaGetLastError(), "reduce launch", err) || !sync_ws_stream(ws, "reduce", err)) return false;
        t_kernel += ms(ta, tb); t_reduce += ms(tb, clk::now());
    }
    const auto td = clk::now();
    const size_t n_floats = (size_t)g.nq * g.C;
    if (!ck(cudaMemcpyAsync(ws->host_out.data(), ws->out, 3 * n_floats * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h", err) ||
        !sync_ws_stream(ws, "sync down", err)) {
        (void)drain_ws_stream(ws);
        return false;
    }
    std::memcpy(out_mean, ws->host_out.data(), n_floats * sizeof(float));
    std::memcpy(out_top, ws->host_out.data() + n_floats, n_floats * sizeof(float));
    std::memcpy(out_max, ws->host_out.data() + 2 * n_floats, n_floats * sizeof(float));
    if (tm) {
        tm->up_ms = t_up; tm->kernel_ms = t_kernel; tm->reduce_ms = t_reduce; tm->down_ms = ms(td, clk::now());
        tm->partial_bytes = (size_t)tile * per_q; tm->tiles = tiles;
    }
    return true;
}

void * kvflash_k2_device_alloc(size_t bytes, std::string * err) {
    if (bytes == 0) return nullptr;
    void * ptr = nullptr;
    if (!ck(cudaMalloc(&ptr, bytes), "kvflash_k2 cudaMalloc", err)) return nullptr;
    return ptr;
}

void kvflash_k2_device_free(void * ptr) {
    if (ptr) (void)cudaFree(ptr);
}

bool kvflash_k2_device_zero(void * ptr, size_t bytes, std::string * err, KvFlashFusedWs * ws) {
    if (!ptr || bytes == 0) return true;
    if (ws) {
        if (ws->drain_failed) {
            if (err) *err = "kvflash_k2 zero: workspace poisoned by prior drain failure";
            return false;
        }
        if (!ensure_ws_stream(ws, err)) return false;
        if (!ck(cudaMemsetAsync(ptr, 0, bytes, ws->stream), "kvflash_k2 cudaMemsetAsync", err)) {
            return false;
        }
        return sync_ws_stream(ws, "kvflash_k2 zero sync", err);
    }
    return ck(cudaMemset(ptr, 0, bytes), "kvflash_k2 cudaMemset", err) &&
           ck(cudaStreamSynchronize(0), "kvflash_k2 zero sync", err);
}

bool kvflash_k2_upload_chunk(void * k2_dev, size_t slot_offset_bytes,
                             const void * host_k2, size_t bytes, std::string * err,
                             KvFlashFusedWs * ws) {
    if (!k2_dev || !host_k2 || bytes == 0) return false;
    uint8_t * dst = static_cast<uint8_t *>(k2_dev) + slot_offset_bytes;
    // Sync the copy stream before returning so (1) host staging stays alive
    // through DMA completion and (2) the device write is globally visible
    // before ggml-cuda's nonblocking compute stream launches attention.
    if (ws) {
        if (ws->drain_failed) {
            if (err) *err = "kvflash_k2 upload: workspace poisoned by prior drain failure";
            return false;
        }
        if (!ensure_ws_stream(ws, err)) return false;
        ws->host_in.resize(bytes);
        std::memcpy(ws->host_in.data(), host_k2, bytes);
        if (!ck(cudaMemcpyAsync(dst, ws->host_in.data(), bytes, cudaMemcpyHostToDevice, ws->stream),
                "kvflash_k2 upload async", err)) {
            return false;
        }
        return sync_ws_stream(ws, "kvflash_k2 upload sync", err);
    }
    return ck(cudaMemcpy(dst, host_k2, bytes, cudaMemcpyHostToDevice),
              "kvflash_k2 upload", err) &&
           ck(cudaStreamSynchronize(0), "kvflash_k2 upload sync", err);
}

bool kvflash_k2_quantize_paged_q8(
        KvFlashFusedWs * ws, const std::vector<const uint8_t *> & pool_k, size_t pool_nb2,
        int L, int HK, int D, int ct, int block_size,
        const std::vector<int32_t> & phys_blocks, const std::vector<int32_t> & dst_k2_slots,
        void * k2_dev, std::string * err, bool * out_synced) {
    if (out_synced) *out_synced = true;
    auto fail = [&](const char * m) { if (err) *err = m; return false; };
    const int n_chunks = (int)dst_k2_slots.size();
    if (n_chunks == 0) return true;
    if (!ws || !k2_dev || L <= 0 || L > kFusedMaxLayers || HK <= 0 ||
        D <= 0 || D % 32 != 0 || ct <= 0 || block_size <= 0 || ct % block_size != 0) {
        return fail("k2_quantize_paged: invalid geometry");
    }
    if (ws->drain_failed) {
        if (out_synced) *out_synced = false;
        return fail("k2_quantize_paged: workspace poisoned by prior drain failure");
    }
    const int bpc = ct / block_size;
    if ((int)pool_k.size() != L || (int)phys_blocks.size() != n_chunks * bpc) {
        return fail("k2_quantize_paged: mismatched pool or block count");
    }
    PagedKPtrs kp{};
    for (int l = 0; l < L; ++l) kp.pool[l] = pool_k[(size_t)l];
    kp.pool_nb2 = pool_nb2;
    kp.k2_dev = nullptr;
    kp.block_size = block_size;
    kp.bpc = bpc;

    if (!ensure_ws_stream(ws, err)) return false;
    if (!ws->grow(ws->q_phys, ws->q_phys_b, phys_blocks.size() * sizeof(int32_t), err) ||
        !ws->grow(ws->q_dst, ws->q_dst_b, dst_k2_slots.size() * sizeof(int32_t), err)) {
        return false;
    }
    cudaStream_t st = ws->stream;
    auto drain_on_err = [&]() {
        const bool drained = drain_ws_stream(ws);
        if (out_synced) *out_synced = drained;
    };
    ws->host_q_phys = phys_blocks;
    ws->host_q_dst = dst_k2_slots;
    if (!ck(cudaMemcpyAsync(ws->q_phys, ws->host_q_phys.data(), ws->host_q_phys.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st), "k2 h2d phys", err)) {
        drain_on_err();
        return false;
    }
    if (!ck(cudaMemcpyAsync(ws->q_dst, ws->host_q_dst.data(), ws->host_q_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st), "k2 h2d dst", err)) {
        drain_on_err();
        return false;
    }
    const int nblk = D / 32;
    const int threads = std::min(256, ct * nblk);
    dim3 grid(n_chunks, HK, L);
    quantize_paged_q8_to_k2_kernel<<<grid, threads, 0, st>>>(
        kp, L, HK, nblk, ct, ws->q_phys, ws->q_dst,
        static_cast<KvFlashK2Block *>(k2_dev));
    const cudaError_t k2_err = cudaGetLastError();
    const cudaError_t sync_err = cudaStreamSynchronize(st);
    const bool drained = (sync_err == cudaSuccess) || drain_ws_stream(ws);
    if (out_synced) *out_synced = drained;
    if (!ck(k2_err, "k2 quantize launch", err)) {
        (void)cudaGetLastError();
        return false;
    }
    if (!ck(sync_err, "k2 quantize sync", err)) {
        return false;
    }
    return true;
}

bool kvflash_k2_quantize_flat_q8(
        KvFlashFusedWs * ws, int L, int HK, int D, int ct,
        const std::vector<const uint8_t *> & host_q8_k,
        const std::vector<int32_t> & dst_k2_slots,
        void * k2_dev, std::string * err, bool * out_synced) {
    if (out_synced) *out_synced = true;
    auto fail = [&](const char * m) { if (err) *err = m; return false; };
    const size_t n_chunks = dst_k2_slots.size();
    if (n_chunks == 0) return true;
    if (!ws || !k2_dev || host_q8_k.size() != n_chunks ||
        L <= 0 || L > kFusedMaxLayers || HK <= 0 || D <= 0 || D % 32 != 0 || ct <= 0) {
        return fail("k2_quantize_flat: invalid geometry");
    }
    if (ws->drain_failed) {
        if (out_synced) *out_synced = false;
        return fail("k2_quantize_flat: workspace poisoned by prior drain failure");
    }
    for (size_t i = 0; i < n_chunks; ++i) {
        if (!host_q8_k[i] || dst_k2_slots[i] < 0) {
            return fail("k2_quantize_flat: null host pointer or invalid dst slot");
        }
    }
    const int nblk = D / 32;
    const int total_blks = ct * nblk;
    const size_t chunk_q8_bytes = (size_t)L * (size_t)HK * (size_t)total_blks * 34;
    constexpr size_t kMaxStageBytes = 36ULL << 20;
    if (chunk_q8_bytes == 0 || chunk_q8_bytes > kMaxStageBytes) {
        return fail("k2_quantize_flat: chunk exceeds 36 MiB staging cap");
    }
    const size_t batch_cap = std::min<size_t>(
        n_chunks, std::min<size_t>(32, kMaxStageBytes / chunk_q8_bytes));

    try {
        ws->host_in.resize(batch_cap * chunk_q8_bytes);
        ws->host_q_dst.resize(batch_cap);
    } catch (const std::bad_alloc &) {
        // Avoid allocating into `*err` under host OOM so caller always recycles reserved slots.
        return false;
    }
    if (!ensure_ws_stream(ws, err)) return false;
    if (!ws->grow(ws->flat_q8, ws->flat_q8_b, batch_cap * chunk_q8_bytes, err) ||
        !ws->grow(ws->q_dst, ws->q_dst_b, batch_cap * sizeof(int32_t), err)) {
        return false;
    }
    cudaStream_t st = ws->stream;
    auto drain_on_err = [&]() {
        const bool drained = drain_ws_stream(ws);
        if (out_synced) *out_synced = drained;
    };

    const int threads = std::min(256, total_blks);
    for (size_t b0 = 0; b0 < n_chunks; b0 += batch_cap) {
        const size_t bn = std::min(batch_cap, n_chunks - b0);
        for (size_t i = 0; i < bn; ++i) {
            std::memcpy(ws->host_in.data() + i * chunk_q8_bytes,
                        host_q8_k[b0 + i], chunk_q8_bytes);
            ws->host_q_dst[i] = dst_k2_slots[b0 + i];
        }
        if (!ck(cudaMemcpyAsync(ws->flat_q8, ws->host_in.data(), bn * chunk_q8_bytes,
                                cudaMemcpyHostToDevice, st), "k2 flat h2d q8", err) ||
            !ck(cudaMemcpyAsync(ws->q_dst, ws->host_q_dst.data(), bn * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st), "k2 flat h2d dst", err)) {
            drain_on_err();
            return false;
        }
        dim3 grid((unsigned int)bn, (unsigned int)HK, (unsigned int)L);
        quantize_flat_q8_to_k2_kernel<<<grid, threads, 0, st>>>(
            ws->flat_q8, L, HK, total_blks, ws->q_dst,
            static_cast<KvFlashK2Block *>(k2_dev));
        const cudaError_t k2_err = cudaGetLastError();
        const cudaError_t sync_err = cudaStreamSynchronize(st);
        const bool drained = (sync_err == cudaSuccess) || drain_ws_stream(ws);
        if (out_synced) *out_synced = drained;
        if (!ck(k2_err, "k2 flat quantize launch", err)) {
            (void)cudaGetLastError();
            return false;
        }
        if (!ck(sync_err, "k2 flat quantize sync", err)) {
            return false;
        }
    }
    return true;
}

bool kvflash_fused_run_paged(
        KvFlashFusedWs * ws, const KvFlashFusedGeom & g, const KvFlashFusedPagedK & k,
        const int8_t * q8, const float * qd, const float * qsum,
        size_t max_partial_bytes, float * out_mean, float * out_top, float * out_max,
        KvFlashFusedTiming * tm, std::string * err) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto fail = [&](const char * m) { if (err) *err = m; return false; };
    const int nblk = g.D / 32, G = g.Hq / std::max(g.HK, 1), planes = g.L * g.Hq;
    if (!ws || g.L <= 0 || g.L > kFusedMaxLayers || g.HK <= 0 || g.Hq % g.HK || g.D % 32 || nblk > 8 ||
        g.ct <= 0 || g.C <= 0 || g.nq <= 0 || k.block_size <= 0 || g.ct % k.block_size != 0) {
        return fail("fused paged kernel: unsupported geometry");
    }
    if (ws->drain_failed) {
        return fail("fused paged kernel: workspace poisoned by prior drain failure");
    }
    const int bpc = g.ct / k.block_size;
    if ((int)k.pool.size() != g.L || (int)k.chunk_k2_slot.size() != g.C ||
        (int)k.chunk_blocks.size() != g.C * bpc) {
        return fail("fused paged kernel: bad K sources");
    }
    const bool has_overflow = !k.overflow_chunks.empty();
    if (has_overflow && (k.overflow_host_q8.size() != k.overflow_chunks.size() ||
                         k.overflow_scratch_slots.empty() || !k.k2_dev_mut)) {
        return fail("fused paged kernel: invalid overflow streaming config");
    }
    bool any_k2 = has_overflow;
    for (int32_t s : k.chunk_k2_slot) any_k2 |= (s >= 0);
    if (any_k2 && !k.k2_dev) return fail("fused paged kernel: K2 archive missing");

    PagedKPtrs kp{};
    for (int l = 0; l < g.L; ++l) kp.pool[l] = k.pool[(size_t)l];
    kp.pool_nb2 = k.pool_nb2;
    kp.k2_dev = static_cast<const KvFlashK2Block *>(k.k2_dev);
    kp.block_size = k.block_size;
    kp.bpc = bpc;

    const bool wmma = g.impl == 2 || (g.impl == 0 && device_has_wmma());
    if (wmma && !device_has_wmma()) return fail("fused paged kernel: int8 WMMA needs gfx12");
    const size_t per_q = (size_t)planes * g.C * 2 * sizeof(float);
    int tile = (int)std::min<size_t>((size_t)g.nq, std::max<size_t>(max_partial_bytes / per_q, 1));
    if (tile < g.nq && tile > 8) tile -= tile % 8;
    if (!ensure_ws_stream(ws, err)) return false;
    if (!ws->grow(ws->q8, ws->q8_b, (size_t)g.nq * planes * g.D, err) ||
        !ws->grow(ws->qd, ws->qd_b, (size_t)g.nq * planes * nblk * sizeof(float), err) ||
        !ws->grow(ws->qsum, ws->qsum_b, (size_t)g.nq * planes * nblk * sizeof(float), err) ||
        !ws->grow(ws->chunk_k2, ws->chunk_k2_b, (size_t)g.C * sizeof(int32_t), err) ||
        !ws->grow(ws->chunk_blks, ws->chunk_blks_b, (size_t)g.C * bpc * sizeof(int32_t), err) ||
        !ws->grow(ws->part, ws->part_b, (size_t)tile * per_q, err) ||
        !ws->grow(ws->mz, ws->mz_b, (size_t)tile * planes * 2 * sizeof(float), err) ||
        !ws->grow(ws->out, ws->out_b, (size_t)3 * g.nq * g.C * sizeof(float), err)) {
        return false;
    }

    if (has_overflow) {
        for (size_t idx = 0; idx < k.overflow_chunks.size(); ++idx) {
            if (!k.overflow_host_q8[idx]) {
                return fail("fused paged kernel: null overflow host Q8_0 pointer");
            }
            if (k.overflow_chunks[idx] < 0 || k.overflow_chunks[idx] >= g.C) {
                return fail("fused paged kernel: overflow chunk index out of range");
            }
        }
        ws->host_batch_k2.assign((size_t)g.C, -2);
    }

    cudaStream_t st = ws->stream;
    auto drain_fail = [&](const char * m) {
        (void)drain_ws_stream(ws);
        if (m && err && err->empty()) *err = m;
        return false;
    };
    const auto t0 = clk::now();
    const size_t q8_elems = (size_t)g.nq * planes * g.D;
    const size_t qd_elems = (size_t)g.nq * planes * nblk;
    ws->host_q8.assign(q8, q8 + q8_elems);
    ws->host_qd.assign(qd, qd + qd_elems);
    ws->host_qsum.assign(qsum, qsum + qd_elems);
    ws->host_chunk_k2 = k.chunk_k2_slot;
    ws->host_chunk_blks = k.chunk_blocks;
    if (!ck(cudaMemcpyAsync(ws->q8, ws->host_q8.data(), q8_elems, cudaMemcpyHostToDevice, st), "h2d q8", err) ||
        !ck(cudaMemcpyAsync(ws->qd, ws->host_qd.data(), qd_elems * sizeof(float), cudaMemcpyHostToDevice, st), "h2d qd", err) ||
        !ck(cudaMemcpyAsync(ws->qsum, ws->host_qsum.data(), qd_elems * sizeof(float), cudaMemcpyHostToDevice, st), "h2d qsum", err) ||
        !ck(cudaMemcpyAsync(ws->chunk_k2, ws->host_chunk_k2.data(), (size_t)g.C * sizeof(int32_t), cudaMemcpyHostToDevice, st), "h2d k2_slot", err) ||
        !ck(cudaMemcpyAsync(ws->chunk_blks, ws->host_chunk_blks.data(), (size_t)g.C * bpc * sizeof(int32_t), cudaMemcpyHostToDevice, st), "h2d chunk_blks", err) ||
        !ck(cudaStreamSynchronize(st), "sync up", err)) {
        return drain_fail(nullptr);
    }
    const double t_up = ms(t0, clk::now());
    double t_kernel = 0, t_reduce = 0;
    int tiles = 0;
    for (int q0 = 0; q0 < g.nq; q0 += tile, tiles++) {
        const int nqt = std::min(tile, g.nq - q0);
        PartArgs a{g.L, g.HK, g.Hq, G, g.D, nblk, g.ct, g.C, nqt, q0, planes};
        const int P = nqt * G;
        const int threads = wmma ? std::min(12, (P + 15) / 16) * 32 : std::min(256, (P + 31) / 32 * 32);
        const auto ta = clk::now();
        dim3 grid((g.C + kCpb - 1) / kCpb, g.HK, g.L);
        if (has_overflow && tiles > 0) {
            if (!ck(cudaMemcpyAsync(ws->chunk_k2, ws->host_chunk_k2.data(), (size_t)g.C * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st), "h2d base k2_slot", err)) {
                return drain_fail(nullptr);
            }
        }
        if (!dispatch_partials_paged(nblk, g.ct, grid, threads, st, kp, a,
                                     ws->chunk_k2, ws->chunk_blks, ws->q8, ws->qd, ws->qsum, ws->part, wmma)) {
            return drain_fail("fused paged kernel: unsupported (D, chunk tokens)");
        }
        if (has_overflow) {
            const size_t bcap = k.overflow_scratch_slots.size();
            std::vector<const uint8_t *> ov_q8;
            std::vector<int32_t> ov_dst;
            ov_q8.reserve(bcap);
            ov_dst.reserve(bcap);
            for (size_t b0 = 0; b0 < k.overflow_chunks.size(); b0 += bcap) {
                const size_t b1 = std::min(k.overflow_chunks.size(), b0 + bcap);
                std::fill(ws->host_batch_k2.begin(), ws->host_batch_k2.end(), -2);
                ov_q8.clear();
                ov_dst.clear();
                for (size_t j = b0; j < b1; ++j) {
                    const size_t local = j - b0;
                    const int32_t c_idx = k.overflow_chunks[j];
                    const int32_t dst_slot = k.overflow_scratch_slots[local];
                    if (dst_slot < 0) {
                        return drain_fail("fused paged kernel: overflow scratch slot out of range");
                    }
                    ov_q8.push_back(k.overflow_host_q8[j]);
                    ov_dst.push_back(dst_slot);
                    ws->host_batch_k2[(size_t)c_idx] = dst_slot;
                }
                if (!kvflash_k2_quantize_flat_q8(
                        ws, g.L, g.HK, g.D, g.ct, ov_q8, ov_dst,
                        k.k2_dev_mut, err)) {
                    return drain_fail(nullptr);
                }
                if (!ck(cudaMemcpyAsync(ws->chunk_k2, ws->host_batch_k2.data(), (size_t)g.C * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st), "h2d ov k2_slot", err)) {
                    return drain_fail(nullptr);
                }
                if (!dispatch_partials_paged(nblk, g.ct, grid, threads, st, kp, a,
                                             ws->chunk_k2, ws->chunk_blks, ws->q8, ws->qd, ws->qsum, ws->part, wmma)) {
                    return drain_fail("fused paged kernel: unsupported (D, chunk tokens)");
                }
                // Sync before reusing batch_k2_slot / scratch device slots on the next batch.
                const cudaError_t ov_le = cudaGetLastError();
                const cudaError_t ov_se = cudaStreamSynchronize(st);
                if (!ck(ov_le, "partials paged ov launch", err) ||
                    !ck(ov_se, "partials paged ov sync", err)) {
                    return drain_fail(nullptr);
                }
            }
        }
        const cudaError_t part_le = cudaGetLastError();
        const cudaError_t part_se = cudaStreamSynchronize(st);
        if (!ck(part_le, "partials paged launch", err) ||
            !ck(part_se, "partials paged", err)) {
            return drain_fail(nullptr);
        }
        const auto tb = clk::now();
        plane_reduce_kernel<<<nqt * planes, 256, 0, st>>>(ws->part, g.C, planes, ws->mz);
        dim3 g2((g.C + 127) / 128, nqt);
        chunk_aggregate_kernel<<<g2, 128, 0, st>>>(ws->part, ws->mz, g.C, planes, nqt, q0, g.nq, ws->out);
        const cudaError_t red_le = cudaGetLastError();
        const cudaError_t red_se = cudaStreamSynchronize(st);
        if (!ck(red_le, "reduce launch", err) ||
            !ck(red_se, "reduce", err)) {
            return drain_fail(nullptr);
        }
        t_kernel += ms(ta, tb); t_reduce += ms(tb, clk::now());
    }
    const auto td = clk::now();
    const size_t n_elems = (size_t)g.nq * (size_t)g.C;
    const size_t nb = n_elems * sizeof(float);
    ws->host_out.resize(3 * n_elems);
    // Copy D2H into ws-owned staging and only copy to caller buffers after
    // stream sync succeeds so a failed sync can never leave DMA targeting freed caller memory.
    if (!ck(cudaMemcpyAsync(ws->host_out.data(), ws->out, 3 * nb, cudaMemcpyDeviceToHost, st), "d2h", err) ||
        !ck(cudaStreamSynchronize(st), "sync down", err)) {
        return drain_fail(nullptr);
    }
    std::memcpy(out_mean, ws->host_out.data(), nb);
    std::memcpy(out_top,  ws->host_out.data() + n_elems, nb);
    std::memcpy(out_max,  ws->host_out.data() + 2 * n_elems, nb);
    if (tm) {
        tm->up_ms = t_up; tm->kernel_ms = t_kernel; tm->reduce_ms = t_reduce; tm->down_ms = ms(td, clk::now());
        tm->partial_bytes = (size_t)tile * per_q; tm->tiles = tiles;
    }
    return true;
}

namespace {

constexpr uint32_t kSkipPhysBlock = 0xFFFFFFFFu;

__device__ __forceinline__ void copy_block_bytes(
        uint8_t * __restrict__ dst, const uint8_t * __restrict__ src, size_t nbytes) {
    const uintptr_t align_bits =
        reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | nbytes;
    if ((align_bits & 15u) == 0u) {
        const size_t n16 = nbytes >> 4;
        uint4 * d16 = reinterpret_cast<uint4 *>(dst);
        const uint4 * s16 = reinterpret_cast<const uint4 *>(src);
        for (size_t i = threadIdx.x; i < n16; i += blockDim.x) d16[i] = s16[i];
    } else if ((align_bits & 3u) == 0u) {
        const size_t n4 = nbytes >> 2;
        uint32_t * d4 = reinterpret_cast<uint32_t *>(dst);
        const uint32_t * s4 = reinterpret_cast<const uint32_t *>(src);
        for (size_t i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (size_t i = threadIdx.x; i < nbytes; i += blockDim.x) dst[i] = src[i];
    }
}

__device__ __forceinline__ void zero_block_bytes(uint8_t * __restrict__ dst, size_t nbytes) {
    const uintptr_t align_bits = reinterpret_cast<uintptr_t>(dst) | nbytes;
    if ((align_bits & 15u) == 0u) {
        const size_t n16 = nbytes >> 4;
        uint4 * d16 = reinterpret_cast<uint4 *>(dst);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (size_t i = threadIdx.x; i < n16; i += blockDim.x) d16[i] = z;
    } else if ((align_bits & 3u) == 0u) {
        const size_t n4 = nbytes >> 2;
        uint32_t * d4 = reinterpret_cast<uint32_t *>(dst);
        for (size_t i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = 0u;
    } else {
        for (size_t i = threadIdx.x; i < nbytes; i += blockDim.x) dst[i] = 0u;
    }
}

__global__ void kvflash_paged_pack_kernel(
        const KvFlashPlaneDesc * __restrict__ planes,
        int bpc, size_t chunk_bytes,
        const uint32_t * __restrict__ phys_blocks,
        uint8_t * __restrict__ staging) {
    const int c = blockIdx.x;
    const int p = blockIdx.y;
    const KvFlashPlaneDesc pd = planes[p];
    const size_t bb = pd.block_bytes;
    if (bb == 0 || !pd.base) return;
    uint8_t * dst_base = staging + (size_t)c * chunk_bytes + pd.chunk_offset;
    for (int b = 0; b < bpc; ++b) {
        const uint32_t pb = phys_blocks[(size_t)c * (size_t)bpc + (size_t)b];
        uint8_t * dst = dst_base + (size_t)b * bb;
        if (pb == kSkipPhysBlock) {
            zero_block_bytes(dst, bb);
        } else {
            copy_block_bytes(dst, pd.base + (size_t)pb * bb, bb);
        }
    }
}

__global__ void kvflash_paged_unpack_kernel(
        const KvFlashPlaneDesc * __restrict__ planes,
        int bpc, size_t chunk_bytes,
        const uint32_t * __restrict__ phys_blocks,
        const uint8_t * __restrict__ staging) {
    const int c = blockIdx.x;
    const int p = blockIdx.y;
    const KvFlashPlaneDesc pd = planes[p];
    const size_t bb = pd.block_bytes;
    if (bb == 0 || !pd.base) return;
    const uint8_t * src_base = staging + (size_t)c * chunk_bytes + pd.chunk_offset;
    for (int b = 0; b < bpc; ++b) {
        const uint32_t pb = phys_blocks[(size_t)c * (size_t)bpc + (size_t)b];
        if (pb == kSkipPhysBlock) continue;
        copy_block_bytes(pd.base + (size_t)pb * bb, src_base + (size_t)b * bb, bb);
    }
}

struct ScopedCudaDevice {
    int prev = -1;
    bool switched = false;
    bool ok = true;
    explicit ScopedCudaDevice(int target) {
        if (cudaGetDevice(&prev) != cudaSuccess) {
            (void)cudaGetLastError();
            ok = false;
            return;
        }
        if (prev != target) {
            if (cudaSetDevice(target) != cudaSuccess) {
                (void)cudaGetLastError();
                ok = false;
                return;
            }
            switched = true;
        }
    }
    ~ScopedCudaDevice() {
        if (switched && prev >= 0) {
            (void)cudaSetDevice(prev);
        }
    }
};

}  // namespace

bool kvflash_paged_transfer_gpu(
        KvFlashFusedWs * ws,
        const std::vector<KvFlashPlaneDesc> & planes,
        int blocks_per_chunk,
        size_t chunk_bytes,
        const uint32_t * phys_blocks,
        uint8_t * const * host_chunks,
        int n_chunks,
        bool is_d2h,
        bool * out_unsupported,
        std::string * err,
        bool * out_synced) {
    if (out_unsupported) *out_unsupported = false;
    if (out_synced) *out_synced = true;
    auto unsupported = [&]() {
        if (out_unsupported) *out_unsupported = true;
        return false;
    };
    if (n_chunks <= 0 || chunk_bytes == 0) return true;
    if (!ws || planes.empty() || blocks_per_chunk <= 0 || !phys_blocks || !host_chunks) {
        return unsupported();
    }
    if (ws->drain_failed) {
        if (out_synced) *out_synced = false;
        if (err) *err = "kvflash_paged_transfer_gpu: workspace poisoned by prior drain failure";
        return false;
    }

    // Confirm every active plane is device memory on the same CUDA/HIP device.
    int target_dev = -1;
    for (const KvFlashPlaneDesc & pd : planes) {
        if (!pd.base || pd.block_bytes == 0) continue;
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr, pd.base) != cudaSuccess) {
            (void)cudaGetLastError();
            return unsupported();
        }
        if (attr.type != cudaMemoryTypeDevice || attr.device < 0) {
            return unsupported();
        }
        if (target_dev < 0) {
            target_dev = attr.device;
        } else if (attr.device != target_dev) {
            return unsupported();
        }
    }
    if (target_dev < 0) return unsupported();
    if (ws->stream && ws->device != target_dev) {
        return unsupported();
    }

    ScopedCudaDevice dev_guard(target_dev);
    if (!dev_guard.ok) return unsupported();

    constexpr size_t kTargetSlotBytes = 16ULL << 20;
    constexpr size_t kMaxSingleChunkBytes = 64ULL << 20;
    if (chunk_bytes > kMaxSingleChunkBytes) return unsupported();
    const int slot_chunks = std::max(1, (int)(kTargetSlotBytes / chunk_bytes));
    const int batch_chunks = std::min(n_chunks, slot_chunks);
    int n_slots = (n_chunks > batch_chunks) ? 2 : 1;
    const size_t slot_bytes = (size_t)batch_chunks * chunk_bytes;
    const size_t blks_bytes = (size_t)batch_chunks * (size_t)blocks_per_chunk * sizeof(uint32_t);
    const size_t planes_bytes = planes.size() * sizeof(KvFlashPlaneDesc);

    // Check free VRAM headroom before growing device staging so tight VRAM
    // gracefully falls back to 1 slot or PinnedTransfer instead of OOMing.
    size_t need_new_dev = 0;
    if (planes_bytes > ws->xfer_planes_b) need_new_dev += planes_bytes;
    for (int s = 0; s < n_slots; ++s) {
        if (slot_bytes > ws->xfer_dev_b[s]) need_new_dev += slot_bytes;
        if (blks_bytes > ws->xfer_blks_b[s]) need_new_dev += blks_bytes;
    }
    if (need_new_dev > 0) {
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
            constexpr size_t kVramReserve = 256ULL << 20;
            if (free_vram <= kVramReserve || need_new_dev > free_vram - kVramReserve) {
                if (n_slots == 2) {
                    n_slots = 1;
                    need_new_dev = (planes_bytes > ws->xfer_planes_b ? planes_bytes : 0) +
                                   (slot_bytes > ws->xfer_dev_b[0] ? slot_bytes : 0) +
                                   (blks_bytes > ws->xfer_blks_b[0] ? blks_bytes : 0);
                }
                if (free_vram <= kVramReserve || need_new_dev > free_vram - kVramReserve) {
                    return unsupported();
                }
            }
        } else {
            (void)cudaGetLastError();
        }
    }

    if (!ensure_ws_stream(ws, nullptr)) return unsupported();
    if (!ws->grow(ws->xfer_planes, ws->xfer_planes_b, planes_bytes, nullptr) ||
        !ws->grow_pinned(ws->xfer_hplanes, ws->xfer_hplanes_b, planes_bytes, nullptr)) {
        return unsupported();
    }
    for (int s = 0; s < n_slots; ++s) {
        if (!ws->grow(ws->xfer_dev[s], ws->xfer_dev_b[s], slot_bytes, nullptr) ||
            !ws->grow_pinned(ws->xfer_pin[s], ws->xfer_pin_b[s], slot_bytes, nullptr) ||
            !ws->grow(ws->xfer_blks[s], ws->xfer_blks_b[s], blks_bytes, nullptr) ||
            !ws->grow_pinned(ws->xfer_hblks[s], ws->xfer_hblks_b[s], blks_bytes, nullptr)) {
            return unsupported();
        }
        if (!ws->xfer_ev[s]) {
            if (!ck(cudaEventCreateWithFlags(&ws->xfer_ev[s], cudaEventDisableTiming),
                    "kvflash xfer event create", nullptr)) {
                return unsupported();
            }
        }
    }

    cudaStream_t st = ws->stream;
    auto drain_fail = [&](const char * what, cudaError_t e) {
        if (e != cudaSuccess) (void)ck(e, what, err);
        const bool drained = drain_ws_stream(ws);
        if (out_synced) *out_synced = drained;
        return false;
    };

    std::memcpy(ws->xfer_hplanes, planes.data(), planes_bytes);
    cudaError_t ce = cudaMemcpyAsync(
        ws->xfer_planes, ws->xfer_hplanes, planes_bytes, cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) return drain_fail("kvflash xfer planes h2d", ce);

    int cur = 0;
    bool inflight[2] = {false, false};
    int start_c[2] = {0, 0};
    int cnt_c[2] = {0, 0};
    const unsigned int n_planes_u = (unsigned int)planes.size();

    for (int c0 = 0; c0 < n_chunks; c0 += batch_chunks) {
        const int bn = std::min(batch_chunks, n_chunks - c0);
        if (inflight[cur]) {
            ce = cudaEventSynchronize(ws->xfer_ev[cur]);
            if (ce != cudaSuccess) return drain_fail("kvflash xfer event sync", ce);
            if (is_d2h) {
                for (int i = 0; i < cnt_c[cur]; ++i) {
                    std::memcpy(
                        host_chunks[start_c[cur] + i],
                        ws->xfer_pin[cur] + (size_t)i * chunk_bytes,
                        chunk_bytes);
                }
            }
            inflight[cur] = false;
        }

        const size_t cur_blks_bytes = (size_t)bn * (size_t)blocks_per_chunk * sizeof(uint32_t);
        std::memcpy(
            ws->xfer_hblks[cur],
            phys_blocks + (size_t)c0 * (size_t)blocks_per_chunk,
            cur_blks_bytes);
        ce = cudaMemcpyAsync(
            ws->xfer_blks[cur], ws->xfer_hblks[cur], cur_blks_bytes, cudaMemcpyHostToDevice, st);
        if (ce != cudaSuccess) return drain_fail("kvflash xfer blks h2d", ce);

        const size_t cur_bytes = (size_t)bn * chunk_bytes;
        if (is_d2h) {
            kvflash_paged_pack_kernel<<<dim3((unsigned int)bn, n_planes_u), 256, 0, st>>>(
                ws->xfer_planes, blocks_per_chunk, chunk_bytes,
                ws->xfer_blks[cur], ws->xfer_dev[cur]);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) return drain_fail("kvflash pack launch", ce);
            ce = cudaMemcpyAsync(
                ws->xfer_pin[cur], ws->xfer_dev[cur], cur_bytes, cudaMemcpyDeviceToHost, st);
            if (ce != cudaSuccess) return drain_fail("kvflash xfer d2h", ce);
        } else {
            for (int i = 0; i < bn; ++i) {
                std::memcpy(
                    ws->xfer_pin[cur] + (size_t)i * chunk_bytes,
                    host_chunks[c0 + i],
                    chunk_bytes);
            }
            ce = cudaMemcpyAsync(
                ws->xfer_dev[cur], ws->xfer_pin[cur], cur_bytes, cudaMemcpyHostToDevice, st);
            if (ce != cudaSuccess) return drain_fail("kvflash xfer h2d", ce);
            kvflash_paged_unpack_kernel<<<dim3((unsigned int)bn, n_planes_u), 256, 0, st>>>(
                ws->xfer_planes, blocks_per_chunk, chunk_bytes,
                ws->xfer_blks[cur], ws->xfer_dev[cur]);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) return drain_fail("kvflash unpack launch", ce);
        }

        ce = cudaEventRecord(ws->xfer_ev[cur], st);
        if (ce != cudaSuccess) return drain_fail("kvflash xfer event record", ce);
        inflight[cur] = true;
        start_c[cur] = c0;
        cnt_c[cur] = bn;
        if (n_slots == 2) cur ^= 1;
    }

    // Drain any remaining in-flight slots in FIFO order (older first).
    const int order[2] = {n_slots == 2 ? cur : 0, n_slots == 2 ? (cur ^ 1) : 1};
    for (int k = 0; k < n_slots; ++k) {
        const int s = order[k];
        if (!inflight[s]) continue;
        ce = cudaEventSynchronize(ws->xfer_ev[s]);
        if (ce != cudaSuccess) return drain_fail("kvflash xfer final sync", ce);
        if (is_d2h) {
            for (int i = 0; i < cnt_c[s]; ++i) {
                std::memcpy(
                    host_chunks[start_c[s] + i],
                    ws->xfer_pin[s] + (size_t)i * chunk_bytes,
                    chunk_bytes);
            }
        }
        inflight[s] = false;
    }
    return true;
}

}  // namespace luce::common

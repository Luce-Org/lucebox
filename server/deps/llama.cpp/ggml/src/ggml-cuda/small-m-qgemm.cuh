#pragma once
// Native zero-spill, ZERO-W_lds Direct-Register BK=256 RDNA3.5 (gfx1151) & RDNA4 (gfx1201)
// Wave32 BF16 WMMA Quantized GEMM for decode/verify batches (T=5..16).
//
// Key breakthroughs over MMQ:
// 1. ZERO W_lds: Each wave32 lane (r=lane&15, hi=lane>>4) dequantizes its own 8 consecutive
//    weights directly into registers -> 1:1 feed into RDNA4 v_wmma_f32_16x16x16_bf16
//    (or 4x __shfl_xor(v,16) on RDNA3.5). Zero W ds_write/ds_read, zero bank conflicts.
// 2. Full BK=256 superblock stepping with double-buffered X_lds[2][16*264] (16.9 KB):
//    - Only ONE __syncthreads() per 256 K-elements.
//    - Superblock headers (d, dm, scales, qh) loaded ONCE per 256 elements.
// 3. Direct F32 activation ingest (zero quantize_mmq_q8_1 launch!) + 1-op __popc parity signs.
// 4. Deterministic Split-K for small M to saturate all 64 CUs (R9700) / 40 CUs (Strix Halo).
//
// Measured microbench wins vs MMQ (T=16):
// - R9700 (gfx1201): IQ2_S 1.78x, IQ2_XS 1.68x, Q3_K 1.36x, Q8_0[96] 1.32x, Q4_K[1024] 1.21x,
//                    IQ4_XS[down] 1.09x, IQ3_XXS 1.08x, IQ3_S 1.05x, Q4_K[17k] 1.04x.
// - Strix Halo (gfx1151): Q3_K 1.67x, Q8_0[96] 1.60x (2.0x at T=8), IQ2_S 1.47x (1.58x at T=8),
//                         IQ2_XS 1.40x, Q4_K[17k] 1.23x, Q5_K[1024] 1.23x, Q4_K[1024] 1.12x.

#include "common.cuh"
#include "dequantize.cuh"
#include "norm.cuh"
#include <algorithm>
#include <cstdlib>

#if defined(GGML_USE_HIP)

namespace {

using smq_bf16x8_t  = __attribute__((ext_vector_type(8)))  short;
using smq_bf16x16_t = __attribute__((ext_vector_type(16))) short;
using smq_f16x8_t   = __attribute__((ext_vector_type(8)))  _Float16;
using smq_f16x16_t  = __attribute__((ext_vector_type(16))) _Float16;
using smq_f32x8_t   = __attribute__((ext_vector_type(8)))  float;

__device__ __forceinline__ uint32_t smq_pack_bf2(const float a, const float b) {
    const uint32_t ua = __float_as_uint(a) + 0x7FFFu;
    const uint32_t ub = __float_as_uint(b) + 0x7FFFu;
#if defined(RDNA4) || defined(RDNA3)
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
#else
    return (ua >> 16) | (ub & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ float smq_clamp_f16(const float x) {
    return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

__device__ __forceinline__ uint32_t smq_pack_f16x2(const float a, const float b) {
    const half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}

static bool smq_use_f16_wmma() {
    static const bool enabled = []() {
        const char * e = std::getenv("LUCE_SMQ_F16_WMMA");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

__device__ __forceinline__ uint32_t smq_pack_bf2_sgn(const float a, const float b, const uint32_t s0, const uint32_t s1) {
    uint32_t p = smq_pack_bf2(a, b);
    p ^= (s0 << 15) | (s1 << 31);
    return p;
}

__device__ __forceinline__ uint32_t smq_ksign_iq2xs(const uint32_t idx7) {
    return idx7 | ((uint32_t)(__popc(idx7) & 1) << 7);
}

template <int N_TILES, bool USE_F16 = false>
__device__ __forceinline__ void smq_wmma_step(
        smq_f32x8_t (&acc)[N_TILES],
        const uint4 w_u4,
        const uint16_t * __restrict__ X_tile_kt,
        const int x_tile_stride,
        const int hi) {
#if defined(RDNA4)
    if constexpr (USE_F16) {
        const smq_f16x8_t wv = __builtin_bit_cast(smq_f16x8_t, w_u4);
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const uint4 x_u4 = *reinterpret_cast<const uint4 *>(X_tile_kt + nt * x_tile_stride + hi * 8);
            acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                wv, __builtin_bit_cast(smq_f16x8_t, x_u4), acc[nt]);
        }
    } else {
        const smq_bf16x8_t wv = __builtin_bit_cast(smq_bf16x8_t, w_u4);
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const uint4 x_u4 = *reinterpret_cast<const uint4 *>(X_tile_kt + nt * x_tile_stride + hi * 8);
            acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                wv, __builtin_bit_cast(smq_bf16x8_t, x_u4), acc[nt]);
        }
    }
#else
    const uint4 w_other = make_uint4(
        __shfl_xor(w_u4.x, 16, 32),
        __shfl_xor(w_u4.y, 16, 32),
        __shfl_xor(w_u4.z, 16, 32),
        __shfl_xor(w_u4.w, 16, 32));
    const uint4 w0 = hi ? w_other : w_u4;
    const uint4 w1 = hi ? w_u4    : w_other;
    if constexpr (USE_F16) {
        const smq_f16x16_t wv = __builtin_bit_cast(smq_f16x16_t, (uint4[2]){w0, w1});
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const uint4 x0 = *reinterpret_cast<const uint4 *>(X_tile_kt + nt * x_tile_stride + 0);
            const uint4 x1 = *reinterpret_cast<const uint4 *>(X_tile_kt + nt * x_tile_stride + 8);
            acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                wv, __builtin_bit_cast(smq_f16x16_t, (uint4[2]){x0, x1}), acc[nt]);
        }
    } else {
        const smq_bf16x16_t wv = __builtin_bit_cast(smq_bf16x16_t, (uint4[2]){w0, w1});
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const uint4 x0 = *reinterpret_cast<const uint4 *>(X_tile_kt + nt * x_tile_stride + 0);
            const uint4 x1 = *reinterpret_cast<const uint4 *>(X_tile_kt + nt * x_tile_stride + 8);
            acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                wv, __builtin_bit_cast(smq_bf16x16_t, (uint4[2]){x0, x1}), acc[nt]);
        }
    }
#endif
}

__device__ __forceinline__ uint4 smq_unpack_grid8(const uint32_t g_lo, const uint32_t g_hi, const float d, const uint32_t signs) {
    return make_uint4(
        smq_pack_bf2_sgn(d * (float)( g_lo        & 0xFFu), d * (float)((g_lo >>  8) & 0xFFu), (signs >> 0) & 1u, (signs >> 1) & 1u),
        smq_pack_bf2_sgn(d * (float)((g_lo >> 16) & 0xFFu), d * (float)((g_lo >> 24) & 0xFFu), (signs >> 2) & 1u, (signs >> 3) & 1u),
        smq_pack_bf2_sgn(d * (float)( g_hi        & 0xFFu), d * (float)((g_hi >>  8) & 0xFFu), (signs >> 4) & 1u, (signs >> 5) & 1u),
        smq_pack_bf2_sgn(d * (float)((g_hi >> 16) & 0xFFu), d * (float)((g_hi >> 24) & 0xFFu), (signs >> 6) & 1u, (signs >> 7) & 1u));
}

__device__ __forceinline__ uint4 smq_unpack_i8_8(const uint32_t v0, const uint32_t v1, const float d) {
    return make_uint4(
        smq_pack_bf2(d * (float)(int8_t)(v0 & 0xFFu),        d * (float)(int8_t)((v0 >>  8) & 0xFFu)),
        smq_pack_bf2(d * (float)(int8_t)((v0 >> 16) & 0xFFu), d * (float)(int8_t)((v0 >> 24) & 0xFFu)),
        smq_pack_bf2(d * (float)(int8_t)(v1 & 0xFFu),        d * (float)(int8_t)((v1 >>  8) & 0xFFu)),
        smq_pack_bf2(d * (float)(int8_t)((v1 >> 16) & 0xFFu), d * (float)(int8_t)((v1 >> 24) & 0xFFu)));
}

constexpr int SMQ_BK = 256;
constexpr int SMQ_X_STRIDE = SMQ_BK + 8;
constexpr int SMQ_X_TILE_STRIDE = 16 * SMQ_X_STRIDE;

template <bool USE_F16>
__device__ __forceinline__ uint32_t smq_pack2(const float a, const float b) {
    if constexpr (USE_F16) return smq_pack_f16x2(a, b);
    else                   return smq_pack_bf2(a, b);
}

template <int N_TILES, int NT, bool USE_F16>
__device__ __forceinline__ void smq_load_x_tile(
        uint16_t * __restrict__ lds_buf,
        const float * __restrict__ X_ptr,
        const int K, const int T, const int t0, const int ks, const int tid) {
    constexpr int x_thrs_per_row  = NT / 16;
    constexpr int x_elems_per_thr = SMQ_BK / x_thrs_per_row;
    const int x_row0 = tid / x_thrs_per_row;
    const int x_c    = (tid & (x_thrs_per_row - 1)) * x_elems_per_thr;
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int x_row = nt * 16 + x_row0;
        const int x_tg  = t0 + x_row;
        uint32_t * dst32 = reinterpret_cast<uint32_t *>(lds_buf + x_row * SMQ_X_STRIDE + x_c);
        if (x_tg < T) {
            const float * xp = X_ptr + (size_t)x_tg * K + (size_t)ks * SMQ_BK + x_c;
#pragma unroll
            for (int c = 0; c < x_elems_per_thr; c += 8) {
                const float4 f0 = *reinterpret_cast<const float4 *>(xp + c + 0);
                const float4 f1 = *reinterpret_cast<const float4 *>(xp + c + 4);
                if constexpr (USE_F16) {
                    *reinterpret_cast<uint4 *>(dst32 + (c >> 1)) = make_uint4(
                        smq_pack_f16x2(smq_clamp_f16(f0.x), smq_clamp_f16(f0.y)),
                        smq_pack_f16x2(smq_clamp_f16(f0.z), smq_clamp_f16(f0.w)),
                        smq_pack_f16x2(smq_clamp_f16(f1.x), smq_clamp_f16(f1.y)),
                        smq_pack_f16x2(smq_clamp_f16(f1.z), smq_clamp_f16(f1.w)));
                } else {
                    *reinterpret_cast<uint4 *>(dst32 + (c >> 1)) = make_uint4(
                        smq_pack_bf2(f0.x, f0.y), smq_pack_bf2(f0.z, f0.w),
                        smq_pack_bf2(f1.x, f1.y), smq_pack_bf2(f1.z, f1.w));
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < x_elems_per_thr; c += 8) {
                *reinterpret_cast<uint4 *>(dst32 + (c >> 1)) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

template <bool USE_F16>
__device__ __forceinline__ uint4 smq_unpack_q4_8(
        const uint32_t q0, const uint32_t q1, const int qsh, const float ds, const float dm) {
    return make_uint4(
        smq_pack2<USE_F16>(ds * (float)((q0 >> ( 0 + qsh)) & 0xFu) - dm, ds * (float)((q0 >> ( 8 + qsh)) & 0xFu) - dm),
        smq_pack2<USE_F16>(ds * (float)((q0 >> (16 + qsh)) & 0xFu) - dm, ds * (float)((q0 >> (24 + qsh)) & 0xFu) - dm),
        smq_pack2<USE_F16>(ds * (float)((q1 >> ( 0 + qsh)) & 0xFu) - dm, ds * (float)((q1 >> ( 8 + qsh)) & 0xFu) - dm),
        smq_pack2<USE_F16>(ds * (float)((q1 >> (16 + qsh)) & 0xFu) - dm, ds * (float)((q1 >> (24 + qsh)) & 0xFu) - dm));
}

template <int N_TILES, bool USE_F16>
__device__ __forceinline__ void smq_q4k_superblock_wmma(
        smq_f32x8_t (&acc)[N_TILES],
        const block_q4_K * __restrict__ bp,
        const uint16_t * __restrict__ X_tile,
        const int hi) {
    const float d = __half2float(bp->dm.x), dmin = __half2float(bp->dm.y);
    const uint32_t * sc32 = reinterpret_cast<const uint32_t *>(bp->scales);
    const uint32_t sw0 = sc32[0], sw1 = sc32[1], sw2 = sc32[2];
    const uint32_t sc_lo4 = sw0 & 0x3F3F3F3Fu;
    const uint32_t mn_lo4 = sw1 & 0x3F3F3F3Fu;
    const uint32_t sc_hi4 = (sw2 & 0x0F0F0F0Fu) | ((sw0 & 0xC0C0C0C0u) >> 2);
    const uint32_t mn_hi4 = ((sw2 >> 4) & 0x0F0F0F0Fu) | ((sw1 & 0xC0C0C0C0u) >> 2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int sh0 = (j < 2) ? (16 * j) : (16 * (j - 2));
        const uint32_t scw = (j < 2) ? sc_lo4 : sc_hi4;
        const uint32_t mnw = (j < 2) ? mn_lo4 : mn_hi4;
        const float ds0 = d * (float)((scw >> (sh0 + 0)) & 0xFFu), dm0 = dmin * (float)((mnw >> (sh0 + 0)) & 0xFFu);
        const float ds1 = d * (float)((scw >> (sh0 + 8)) & 0xFFu), dm1 = dmin * (float)((mnw >> (sh0 + 8)) & 0xFFu);
        const uint8_t * qs = bp->qs + j * 32;
        const uint32_t qa0 = *reinterpret_cast<const uint32_t *>(qs + hi * 8 + 0);
        const uint32_t qa1 = *reinterpret_cast<const uint32_t *>(qs + hi * 8 + 4);
        const uint32_t qb0 = *reinterpret_cast<const uint32_t *>(qs + 16 + hi * 8 + 0);
        const uint32_t qb1 = *reinterpret_cast<const uint32_t *>(qs + 16 + hi * 8 + 4);
        smq_wmma_step<N_TILES, USE_F16>(acc, smq_unpack_q4_8<USE_F16>(qa0, qa1, 0, ds0, dm0), X_tile + (4 * j + 0) * 16, SMQ_X_TILE_STRIDE, hi);
        smq_wmma_step<N_TILES, USE_F16>(acc, smq_unpack_q4_8<USE_F16>(qb0, qb1, 0, ds0, dm0), X_tile + (4 * j + 1) * 16, SMQ_X_TILE_STRIDE, hi);
        smq_wmma_step<N_TILES, USE_F16>(acc, smq_unpack_q4_8<USE_F16>(qa0, qa1, 4, ds1, dm1), X_tile + (4 * j + 2) * 16, SMQ_X_TILE_STRIDE, hi);
        smq_wmma_step<N_TILES, USE_F16>(acc, smq_unpack_q4_8<USE_F16>(qb0, qb1, 4, ds1, dm1), X_tile + (4 * j + 3) * 16, SMQ_X_TILE_STRIDE, hi);
    }
}

// WTYPE enum:
// 0=Q8_0, 1=Q5_K, 2=Q4_K, 3=IQ2_S, 4=IQ2_XS, 5=Q3_K, 6=IQ3_S, 7=IQ3_XXS, 8=IQ4_XS, 9=BF16
template <int WTYPE, int BM, int N_TILES, bool USE_F16 = false>
__global__ void __launch_bounds__(BM * 2, 1)
small_m_qgemm_wmma_kernel(
        const char * __restrict__ W_ptr,
        const float * __restrict__ X_ptr,
        float * __restrict__ out_ptr,
        const int M, const int K, const int T,
        const int num_splits, const bool is_split, const size_t split_stride) {
#if defined(RDNA4) || defined(RDNA3)
    constexpr int BN = 16 * N_TILES;
    constexpr int BK = SMQ_BK;
    constexpr int NT = BM * 2;
    constexpr int X_STRIDE = SMQ_X_STRIDE;
    constexpr int X_TILE_STRIDE = SMQ_X_TILE_STRIDE;

    // Double-buffered X_lds (16.9 KB for BN=16, 33.8 KB for BN=32); ZERO W_lds!
    __shared__ __align__(16) uint16_t X_lds[2][BN * X_STRIDE];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane & 15;
    const int hi   = lane >> 4;

    const int m0 = (int)blockIdx.x * BM;
    const int sp = (int)blockIdx.y;
    const int t0 = (int)blockIdx.z * BN;

    const int k_steps = K / BK;
    const int steps_per_sp = (k_steps + num_splits - 1) / num_splits;
    const int ks0 = sp * steps_per_sp;
    const int ks1 = min(k_steps, ks0 + steps_per_sp);

    const size_t wrow_bytes =
        (WTYPE == 0) ? ((size_t)(K / QK8_0) * sizeof(block_q8_0)) :
        (WTYPE == 1) ? ((size_t)(K / QK_K)  * sizeof(block_q5_K)) :
        (WTYPE == 2) ? ((size_t)(K / QK_K)  * sizeof(block_q4_K)) :
        (WTYPE == 3) ? ((size_t)(K / QK_K)  * sizeof(block_iq2_s)) :
        (WTYPE == 4) ? ((size_t)(K / QK_K)  * sizeof(block_iq2_xs)) :
        (WTYPE == 5) ? ((size_t)(K / QK_K)  * sizeof(block_q3_K)) :
        (WTYPE == 6) ? ((size_t)(K / QK_K)  * sizeof(block_iq3_s)) :
        (WTYPE == 7) ? ((size_t)(K / QK_K)  * sizeof(block_iq3_xxs)) :
        (WTYPE == 9) ? ((size_t)K * sizeof(uint16_t)) :
                       ((size_t)(K / QK_K)  * sizeof(block_iq4_xs));

    const int mg_safe = min(m0 + wave * 16 + r, M - 1);
    const char * W_row = W_ptr + (size_t)mg_safe * wrow_bytes;

    if (ks0 < ks1) smq_load_x_tile<N_TILES, NT, USE_F16>(X_lds[0], X_ptr, K, T, t0, ks0, tid);
    __syncthreads();

    smq_f32x8_t acc[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int ks = ks0; ks < ks1; ++ks) {
        const int cur = (ks - ks0) & 1;
        if (ks + 1 < ks1) smq_load_x_tile<N_TILES, NT, USE_F16>(X_lds[cur ^ 1], X_ptr, K, T, t0, ks + 1, tid);

        const uint16_t * X_tile = X_lds[cur] + r * X_STRIDE;

        {
            if constexpr (WTYPE == 0) {
                const block_q8_0 * bps = reinterpret_cast<const block_q8_0 *>(W_row) + ks * 8;
#if defined(RDNA3)
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int ib = 0; ib < 8; ++ib) {
                    const block_q8_0 * bp = bps + ib;
                    const float d = __half2float(bp->d);
                    const uint16_t * qp0 = reinterpret_cast<const uint16_t *>(bp->qs + hi * 8);
                    const uint32_t v0 = (uint32_t)qp0[0] | ((uint32_t)qp0[1] << 16);
                    const uint32_t v1 = (uint32_t)qp0[2] | ((uint32_t)qp0[3] << 16);
                    smq_wmma_step<N_TILES>(acc, smq_unpack_i8_8(v0, v1, d), X_tile + (2 * ib + 0) * 16, X_TILE_STRIDE, hi);

                    const uint16_t * qp1 = reinterpret_cast<const uint16_t *>(bp->qs + 16 + hi * 8);
                    const uint32_t v2 = (uint32_t)qp1[0] | ((uint32_t)qp1[1] << 16);
                    const uint32_t v3 = (uint32_t)qp1[2] | ((uint32_t)qp1[3] << 16);
                    smq_wmma_step<N_TILES>(acc, smq_unpack_i8_8(v2, v3, d), X_tile + (2 * ib + 1) * 16, X_TILE_STRIDE, hi);
                }
            } else if constexpr (WTYPE == 1) {
                const block_q5_K * bp = reinterpret_cast<const block_q5_K *>(W_row) + ks;
                const float d = __half2float(bp->dm.x), dmin = __half2float(bp->dm.y);
                const uint32_t * sc32 = reinterpret_cast<const uint32_t *>(bp->scales);
                const uint32_t sw0 = sc32[0], sw1 = sc32[1], sw2 = sc32[2];
                const uint32_t sc_lo4 = sw0 & 0x3F3F3F3Fu;
                const uint32_t mn_lo4 = sw1 & 0x3F3F3F3Fu;
                const uint32_t sc_hi4 = (sw2 & 0x0F0F0F0Fu) | ((sw0 & 0xC0C0C0C0u) >> 2);
                const uint32_t mn_hi4 = ((sw2 >> 4) & 0x0F0F0F0Fu) | ((sw1 & 0xC0C0C0C0u) >> 2);
                const uint32_t qha0 = *reinterpret_cast<const uint32_t *>(bp->qh + hi * 8 + 0);
                const uint32_t qha1 = *reinterpret_cast<const uint32_t *>(bp->qh + hi * 8 + 4);
                const uint32_t qhb0 = *reinterpret_cast<const uint32_t *>(bp->qh + 16 + hi * 8 + 0);
                const uint32_t qhb1 = *reinterpret_cast<const uint32_t *>(bp->qh + 16 + hi * 8 + 4);
                auto unpack_q5 = [](const uint32_t q0, const uint32_t q1, const uint32_t h0, const uint32_t h1,
                                    const int qsh, const int hbit, const float ds, const float dm) -> uint4 {
                    auto f = [&](const uint32_t q, const uint32_t h, const int b) -> float {
                        const uint32_t lo = (q >> (b + qsh)) & 0x0Fu;
                        const uint32_t hb = ((h >> (b + hbit)) & 1u) << 4;
                        return ds * (float)(lo | hb) - dm;
                    };
                    return make_uint4(
                        smq_pack_bf2(f(q0, h0,  0), f(q0, h0,  8)),
                        smq_pack_bf2(f(q0, h0, 16), f(q0, h0, 24)),
                        smq_pack_bf2(f(q1, h1,  0), f(q1, h1,  8)),
                        smq_pack_bf2(f(q1, h1, 16), f(q1, h1, 24)));
                };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int sh0 = (j < 2) ? (16 * j) : (16 * (j - 2));
                    const uint32_t scw = (j < 2) ? sc_lo4 : sc_hi4;
                    const uint32_t mnw = (j < 2) ? mn_lo4 : mn_hi4;
                    const uint32_t sc0 = (scw >> (sh0 + 0)) & 0xFFu;
                    const uint32_t mn0 = (mnw >> (sh0 + 0)) & 0xFFu;
                    const uint32_t sc1 = (scw >> (sh0 + 8)) & 0xFFu;
                    const uint32_t mn1 = (mnw >> (sh0 + 8)) & 0xFFu;
                    const float ds0 = d * (float)sc0, dm0 = dmin * (float)mn0;
                    const float ds1 = d * (float)sc1, dm1 = dmin * (float)mn1;
                    const uint8_t * qs = bp->qs + j * 32;
                    const uint32_t qa0 = *reinterpret_cast<const uint32_t *>(qs + hi * 8 + 0);
                    const uint32_t qa1 = *reinterpret_cast<const uint32_t *>(qs + hi * 8 + 4);
                    const uint32_t qb0 = *reinterpret_cast<const uint32_t *>(qs + 16 + hi * 8 + 0);
                    const uint32_t qb1 = *reinterpret_cast<const uint32_t *>(qs + 16 + hi * 8 + 4);
                    smq_wmma_step<N_TILES>(acc, unpack_q5(qa0, qa1, qha0, qha1, 0, 2 * j + 0, ds0, dm0), X_tile + (4 * j + 0) * 16, X_TILE_STRIDE, hi);
                    smq_wmma_step<N_TILES>(acc, unpack_q5(qb0, qb1, qhb0, qhb1, 0, 2 * j + 0, ds0, dm0), X_tile + (4 * j + 1) * 16, X_TILE_STRIDE, hi);
                    smq_wmma_step<N_TILES>(acc, unpack_q5(qa0, qa1, qha0, qha1, 4, 2 * j + 1, ds1, dm1), X_tile + (4 * j + 2) * 16, X_TILE_STRIDE, hi);
                    smq_wmma_step<N_TILES>(acc, unpack_q5(qb0, qb1, qhb0, qhb1, 4, 2 * j + 1, ds1, dm1), X_tile + (4 * j + 3) * 16, X_TILE_STRIDE, hi);
                }
            } else if constexpr (WTYPE == 2) {
                smq_q4k_superblock_wmma<N_TILES, USE_F16>(
                    acc, reinterpret_cast<const block_q4_K *>(W_row) + ks, X_tile, hi);
            } else if constexpr (WTYPE == 3) {
                const block_iq2_s * bp = reinterpret_cast<const block_iq2_s *>(W_row) + ks;
                const float d_base = __half2float(bp->d) * 0.25f;
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t sc = bp->scales[ib];
                    const float d_lo = d_base * (0.5f + (float)(sc & 0x0Fu));
                    const float d_hi = d_base * (0.5f + (float)(sc >> 4));
                    const uint32_t qh = (uint32_t)bp->qh[ib];
                    const uint8_t * qs = bp->qs + 4 * ib;
                    const uint8_t * sg = bp->qs + 32 + 4 * ib;

                    const int idx0 = (int)qs[hi] | (int)(((qh << (8 - 2 * hi)) & 0x300u));
                    const uint64_t g0 = iq2s_grid[idx0];
                    smq_wmma_step<N_TILES>(acc, smq_unpack_grid8((uint32_t)g0, (uint32_t)(g0 >> 32), d_lo, sg[hi]),
                                  X_tile + (2 * ib + 0) * 16, X_TILE_STRIDE, hi);

                    const int il1 = 2 + hi;
                    const int idx1 = (int)qs[il1] | (int)(((qh << (8 - 2 * il1)) & 0x300u));
                    const uint64_t g1 = iq2s_grid[idx1];
                    smq_wmma_step<N_TILES>(acc, smq_unpack_grid8((uint32_t)g1, (uint32_t)(g1 >> 32), d_hi, sg[il1]),
                                  X_tile + (2 * ib + 1) * 16, X_TILE_STRIDE, hi);
                }
            } else if constexpr (WTYPE == 4) {
                const block_iq2_xs * bp = reinterpret_cast<const block_iq2_xs *>(W_row) + ks;
                const float d_base = __half2float(bp->d) * 0.25f;
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t sc = bp->scales[ib];
                    const float d_lo = d_base * (0.5f + (float)(sc & 0x0Fu));
                    const float d_hi = d_base * (0.5f + (float)(sc >> 4));
                    const uint16_t * q2 = bp->qs + 4 * ib;

                    const uint32_t w0 = q2[hi];
                    const uint64_t g0 = iq2xs_grid[w0 & 511u];
                    smq_wmma_step<N_TILES>(acc, smq_unpack_grid8((uint32_t)g0, (uint32_t)(g0 >> 32), d_lo, smq_ksign_iq2xs(w0 >> 9)),
                                  X_tile + (2 * ib + 0) * 16, X_TILE_STRIDE, hi);

                    const uint32_t w1 = q2[2 + hi];
                    const uint64_t g1 = iq2xs_grid[w1 & 511u];
                    smq_wmma_step<N_TILES>(acc, smq_unpack_grid8((uint32_t)g1, (uint32_t)(g1 >> 32), d_hi, smq_ksign_iq2xs(w1 >> 9)),
                                  X_tile + (2 * ib + 1) * 16, X_TILE_STRIDE, hi);
                }
            } else if constexpr (WTYPE == 5) {
                const block_q3_K * bp = reinterpret_cast<const block_q3_K *>(W_row) + ks;
                const float d_all = __half2float(bp->d);
                uint32_t s0 = (uint32_t)bp->scales[0] | ((uint32_t)bp->scales[1] << 8) | ((uint32_t)bp->scales[2] << 16) | ((uint32_t)bp->scales[3] << 24);
                uint32_t s1 = (uint32_t)bp->scales[4] | ((uint32_t)bp->scales[5] << 8) | ((uint32_t)bp->scales[6] << 16) | ((uint32_t)bp->scales[7] << 24);
                uint32_t s2 = (uint32_t)bp->scales[8] | ((uint32_t)bp->scales[9] << 8) | ((uint32_t)bp->scales[10] << 16) | ((uint32_t)bp->scales[11] << 24);
                const uint32_t sc_w0 = (s0 & 0x0f0f0f0fu) | ((s2 & 0x03030303u) << 4);
                const uint32_t sc_w1 = (s1 & 0x0f0f0f0fu) | (((s2 >> 2) & 0x03030303u) << 4);
                const uint32_t sc_w2 = ((s0 >> 4) & 0x0f0f0f0fu) | (((s2 >> 4) & 0x03030303u) << 4);
                const uint32_t sc_w3 = ((s1 >> 4) & 0x0f0f0f0fu) | (((s2 >> 6) & 0x03030303u) << 4);

                const uint32_t hma0 = (uint32_t)bp->hmask[hi*8+0] | ((uint32_t)bp->hmask[hi*8+1]<<8) | ((uint32_t)bp->hmask[hi*8+2]<<16) | ((uint32_t)bp->hmask[hi*8+3]<<24);
                const uint32_t hma1 = (uint32_t)bp->hmask[hi*8+4] | ((uint32_t)bp->hmask[hi*8+5]<<8) | ((uint32_t)bp->hmask[hi*8+6]<<16) | ((uint32_t)bp->hmask[hi*8+7]<<24);
                const uint32_t hmb0 = (uint32_t)bp->hmask[16+hi*8+0] | ((uint32_t)bp->hmask[16+hi*8+1]<<8) | ((uint32_t)bp->hmask[16+hi*8+2]<<16) | ((uint32_t)bp->hmask[16+hi*8+3]<<24);
                const uint32_t hmb1 = (uint32_t)bp->hmask[16+hi*8+4] | ((uint32_t)bp->hmask[16+hi*8+5]<<8) | ((uint32_t)bp->hmask[16+hi*8+6]<<16) | ((uint32_t)bp->hmask[16+hi*8+7]<<24);

                auto unpack_q3 = [](const uint32_t q0, const uint32_t q1, const uint32_t h0, const uint32_t h1,
                                    const int qsh, const int hbit, const float ds) -> uint4 {
                    auto f = [&](const uint32_t q, const uint32_t h, const int b) -> float {
                        const int v = (int)((q >> (b + qsh)) & 3u) - (((h >> (b + hbit)) & 1u) ? 0 : 4);
                        return ds * (float)v;
                    };
                    return make_uint4(
                        smq_pack_bf2(f(q0, h0,  0), f(q0, h0,  8)),
                        smq_pack_bf2(f(q0, h0, 16), f(q0, h0, 24)),
                        smq_pack_bf2(f(q1, h1,  0), f(q1, h1,  8)),
                        smq_pack_bf2(f(q1, h1, 16), f(q1, h1, 24)));
                };
                auto get_sc = [&](const int idx) -> float {
                    const uint32_t w = (idx < 4) ? sc_w0 : (idx < 8) ? sc_w1 : (idx < 12) ? sc_w2 : sc_w3;
                    const int s8 = (int)((w >> ((idx & 3) * 8)) & 0xFFu) - 32;
                    return d_all * (float)s8;
                };
#if defined(RDNA3)
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int half = 0; half < 2; ++half) {
                    const uint8_t * qs = bp->qs + half * 32;
                    const uint32_t qa0 = (uint32_t)qs[hi*8+0] | ((uint32_t)qs[hi*8+1]<<8) | ((uint32_t)qs[hi*8+2]<<16) | ((uint32_t)qs[hi*8+3]<<24);
                    const uint32_t qa1 = (uint32_t)qs[hi*8+4] | ((uint32_t)qs[hi*8+5]<<8) | ((uint32_t)qs[hi*8+6]<<16) | ((uint32_t)qs[hi*8+7]<<24);
                    const uint32_t qb0 = (uint32_t)qs[16+hi*8+0] | ((uint32_t)qs[16+hi*8+1]<<8) | ((uint32_t)qs[16+hi*8+2]<<16) | ((uint32_t)qs[16+hi*8+3]<<24);
                    const uint32_t qb1 = (uint32_t)qs[16+hi*8+4] | ((uint32_t)qs[16+hi*8+5]<<8) | ((uint32_t)qs[16+hi*8+6]<<16) | ((uint32_t)qs[16+hi*8+7]<<24);
#if defined(RDNA3)
#pragma unroll 1
#else
#pragma unroll
#endif
                    for (int g = 0; g < 4; ++g) {
                        const int kt0 = half * 8 + g * 2;
                        const int hbit = half * 4 + g;
                        smq_wmma_step<N_TILES>(acc, unpack_q3(qa0, qa1, hma0, hma1, g * 2, hbit, get_sc(kt0 + 0)), X_tile + (kt0 + 0) * 16, X_TILE_STRIDE, hi);
                        smq_wmma_step<N_TILES>(acc, unpack_q3(qb0, qb1, hmb0, hmb1, g * 2, hbit, get_sc(kt0 + 1)), X_tile + (kt0 + 1) * 16, X_TILE_STRIDE, hi);
                    }
                }
            } else if constexpr (WTYPE == 6) {
                const block_iq3_s * bp = reinterpret_cast<const block_iq3_s *>(W_row) + ks;
                const float d_base = __half2float(bp->d);
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const float dl = d_base * (float)(1 + 2 * ((bp->scales[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu));
                    const uint32_t qh = (uint32_t)bp->qh[ib];
                    const uint16_t * qs16 = reinterpret_cast<const uint16_t *>(bp->qs + 8 * ib);
                    const uint16_t * sg16 = reinterpret_cast<const uint16_t *>(bp->signs + 4 * ib);
                    const uint32_t sg32 = (uint32_t)sg16[0] | ((uint32_t)sg16[1] << 16);

                    const uint32_t qa = (uint32_t)qs16[hi];
                    const uint32_t g0_lo = iq3s_grid[(qa & 0xFFu) | ((qh << (8 - 2 * hi)) & 256u)];
                    const uint32_t g0_hi = iq3s_grid[(qa >>    8) | ((qh << (7 - 2 * hi)) & 256u)];
                    smq_wmma_step<N_TILES>(acc, smq_unpack_grid8(g0_lo, g0_hi, dl, (sg32 >> (8 * hi)) & 0xFFu),
                                           X_tile + (2 * ib + 0) * 16, X_TILE_STRIDE, hi);

                    const int il1 = 2 + hi;
                    const uint32_t qb = (uint32_t)qs16[il1];
                    const uint32_t g1_lo = iq3s_grid[(qb & 0xFFu) | ((qh << (8 - 2 * il1)) & 256u)];
                    const uint32_t g1_hi = iq3s_grid[(qb >>    8) | ((qh << (7 - 2 * il1)) & 256u)];
                    smq_wmma_step<N_TILES>(acc, smq_unpack_grid8(g1_lo, g1_hi, dl, (sg32 >> (8 * il1)) & 0xFFu),
                                           X_tile + (2 * ib + 1) * 16, X_TILE_STRIDE, hi);
                }
            } else if constexpr (WTYPE == 7) {
                const block_iq3_xxs * bp = reinterpret_cast<const block_iq3_xxs *>(W_row) + ks;
                const float d_base = __half2float(bp->d) * 0.5f;
                const uint16_t * gas_base = reinterpret_cast<const uint16_t *>(bp->qs + QK_K / 4);
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const uint16_t * gas = gas_base + 2 * ib;
                    const uint32_t aux32 = (uint32_t)gas[0] | ((uint32_t)gas[1] << 16);
                    const float dl = d_base * (0.5f + (float)(aux32 >> 28));
                    const uint16_t * q3_16 = reinterpret_cast<const uint16_t *>(bp->qs + 8 * ib);

                    const uint32_t qa = (uint32_t)q3_16[hi];
                    const uint32_t g0_lo = iq3xxs_grid[qa & 0xFFu];
                    const uint32_t g0_hi = iq3xxs_grid[qa >>    8];
                    const uint32_t s0 = smq_ksign_iq2xs((aux32 >> (7 * hi)) & 127u);
                    smq_wmma_step<N_TILES>(acc, smq_unpack_grid8(g0_lo, g0_hi, dl, s0), X_tile + (2 * ib + 0) * 16, X_TILE_STRIDE, hi);

                    const int il1 = 2 + hi;
                    const uint32_t qb = (uint32_t)q3_16[il1];
                    const uint32_t g1_lo = iq3xxs_grid[qb & 0xFFu];
                    const uint32_t g1_hi = iq3xxs_grid[qb >>    8];
                    const uint32_t s1 = smq_ksign_iq2xs((aux32 >> (7 * il1)) & 127u);
                    smq_wmma_step<N_TILES>(acc, smq_unpack_grid8(g1_lo, g1_hi, dl, s1), X_tile + (2 * ib + 1) * 16, X_TILE_STRIDE, hi);
                }
            } else if constexpr (WTYPE == 9) {
                const uint16_t * wp = reinterpret_cast<const uint16_t *>(W_row) + (size_t)ks * 256;
#pragma unroll
                for (int kt = 0; kt < 16; ++kt) {
                    const uint4 w_u4 = *reinterpret_cast<const uint4 *>(wp + kt * 16 + hi * 8);
                    smq_wmma_step<N_TILES>(acc, w_u4, X_tile + kt * 16, X_TILE_STRIDE, hi);
                }
            } else {
                const block_iq4_xs * bp = reinterpret_cast<const block_iq4_xs *>(W_row) + ks;
                const float d_base = __half2float(bp->d);
                const uint16_t sh = bp->scales_h;
                auto unpack_iq4 = [](const uint32_t q0, const uint32_t q1, const int shift, const float dl) -> uint4 {
#if defined(__HIP_DEVICE_COMPILE__)
                    const uint32_t v0 = ggml_cuda_iq4_nl_decode4((q0 >> shift) & 0x0F0F0F0Fu);
                    const uint32_t v1 = ggml_cuda_iq4_nl_decode4((q1 >> shift) & 0x0F0F0F0Fu);
                    return smq_unpack_i8_8(v0, v1, dl);
#else
                    return make_uint4(
                        smq_pack_bf2(dl * (float)kvalues_iq4nl[(q0 >> ( 0 + shift)) & 0xFu], dl * (float)kvalues_iq4nl[(q0 >> ( 8 + shift)) & 0xFu]),
                        smq_pack_bf2(dl * (float)kvalues_iq4nl[(q0 >> (16 + shift)) & 0xFu], dl * (float)kvalues_iq4nl[(q0 >> (24 + shift)) & 0xFu]),
                        smq_pack_bf2(dl * (float)kvalues_iq4nl[(q1 >> ( 0 + shift)) & 0xFu], dl * (float)kvalues_iq4nl[(q1 >> ( 8 + shift)) & 0xFu]),
                        smq_pack_bf2(dl * (float)kvalues_iq4nl[(q1 >> (16 + shift)) & 0xFu], dl * (float)kvalues_iq4nl[(q1 >> (24 + shift)) & 0xFu]));
#endif
                };
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((bp->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
                    const float dl = d_base * (float)(ls - 32);
                    const uint32_t * qp = reinterpret_cast<const uint32_t *>(bp->qs + 16 * ib + hi * 8);
                    const uint32_t q0 = qp[0];
                    const uint32_t q1 = qp[1];
                    smq_wmma_step<N_TILES>(acc, unpack_iq4(q0, q1, 0, dl), X_tile + (2 * ib + 0) * 16, X_TILE_STRIDE, hi);
                    smq_wmma_step<N_TILES>(acc, unpack_iq4(q0, q1, 4, dl), X_tile + (2 * ib + 1) * 16, X_TILE_STRIDE, hi);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int tg = t0 + nt * 16 + r;
        if (tg < T) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(RDNA4)
                const int out_m = m0 + wave * 16 + hi * 8 + e;
#else
                const int out_m = m0 + wave * 16 + 2 * e + hi;
#endif
                if (out_m < M) {
                    if (is_split) {
                        out_ptr[(size_t)sp * split_stride + (size_t)tg * M + out_m] = acc[nt][e];
                    } else {
                        out_ptr[(size_t)tg * M + out_m] = acc[nt][e];
                    }
                }
            }
        }
    }
#endif
}

__global__ void small_m_qgemm_reduce_kernel(
        const float * __restrict__ part,
        float * __restrict__ dst,
        const int M, const int T, const int num_splits, const size_t split_stride) {
    const int idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * T;
    if (idx >= total) return;
    float s = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        s += part[(size_t)sp * split_stride + idx];
    }
    dst[idx] = s;
}

__global__ void small_m_qgemm_reduce_vec4_kernel(
        const float4 * __restrict__ part4,
        float4 * __restrict__ dst4,
        const int total4, const int num_splits, const size_t split_stride4) {
    const int idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int sp = 0; sp < num_splits; ++sp) {
        const float4 v = part4[(size_t)sp * split_stride4 + idx];
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    dst4[idx] = s;
}


template <int block_size, bool DO_PRE_NORM>
__global__ void small_m_qgemm_reduce_post_add_pre_norm_kernel(
        const float * __restrict__ part,
        const float * __restrict__ w1,
        const float * __restrict__ residual,
        float *       __restrict__ add_out,
        const float * __restrict__ w2,
        float *       __restrict__ mul2_out,
        const int ncols,
        const int num_splits,
        const size_t split_stride,
        const float eps1,
        const float eps2) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const float * res_row = residual + row * ncols;
    float * add_row = add_out + row * ncols;
    float * out_row = DO_PRE_NORM ? (mul2_out + row * ncols) : nullptr;

    __shared__ float s_sum[32];
    float v[8];
    float ss1 = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int col = tid + it * block_size;
        if (col < ncols) {
            float s = 0.0f;
            const size_t off = (size_t)row * ncols + col;
            for (int sp = 0; sp < num_splits; ++sp) {
                s += part[(size_t)sp * split_stride + off];
            }
            v[it] = s;
            ss1 += s * s;
        }
    }
    ss1 = block_reduce<block_reduce_method::SUM, block_size>(ss1, s_sum);
    const float scale1 = rsqrtf(ss1 / ncols + eps1);

    float ss2 = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int col = tid + it * block_size;
        if (col < ncols) {
            const float r = (scale1 * v[it]) * w1[col] + res_row[col];
            add_row[col] = r;
            if constexpr (DO_PRE_NORM) {
                v[it] = r;
                ss2 += r * r;
            }
        }
    }
    if constexpr (DO_PRE_NORM) {
        __syncthreads();
        ss2 = block_reduce<block_reduce_method::SUM, block_size>(ss2, s_sum);
        const float scale2 = rsqrtf(ss2 / ncols + eps2);
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int col = tid + it * block_size;
            if (col < ncols) {
                out_row[col] = (scale2 * v[it]) * w2[col];
            }
        }
    }
}

} // namespace

static thread_local bool g_small_m_qgemm_q4k_scope = false;

extern "C" void ggml_backend_cuda_set_small_m_qgemm_q4k_scope(bool on) {
    g_small_m_qgemm_q4k_scope = on;
}


// Fused Q4_K gate|up + SwiGLU kernel: 4 warps (128 threads), BM_half = 32 rows/CTA.
// Warps 0-1 compute gate rows [m0..m0+31]; warps 2-3 compute matching up rows.
// Reuses idle X_lds (2 KB needed) for the up->gate handoff with ZERO extra VGPRs.
template <int WTYPE, int N_TILES, bool USE_F16 = false>
__global__ void __launch_bounds__(128, 2)
small_m_qgemm_swiglu_wmma_kernel(
        const char * __restrict__ W_gate_ptr,
        const char * __restrict__ W_up_ptr,
        const float * __restrict__ X_ptr,
        float * __restrict__ dst_ptr,
        const int M_half, const int K, const int T) {
#if defined(RDNA4) || defined(RDNA3)
    constexpr int BN = 16 * N_TILES;
    __shared__ __align__(16) uint16_t X_lds[2][BN * SMQ_X_STRIDE];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int r = lane & 15, hi = lane >> 4, m0 = (int)blockIdx.x * 32;
    if (m0 >= M_half) return;

    const bool is_up = (wave >= 2);
    const int sub_wave = wave & 1;
    const int row_w = m0 + sub_wave * 16 + r;
    const bool valid_w = (row_w < M_half);
    const int k_steps = K / SMQ_BK;
    const block_q4_K * W_row = reinterpret_cast<const block_q4_K *>(
        (is_up ? W_up_ptr : W_gate_ptr) + (size_t)row_w * (size_t)k_steps * sizeof(block_q4_K));

    smq_f32x8_t acc[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (k_steps > 0) {
        smq_load_x_tile<N_TILES, 128, USE_F16>(X_lds[0], X_ptr, K, T, 0, 0, tid);
        __syncthreads();
    }
    for (int ks = 0; ks < k_steps; ++ks) {
        const int cur_buf = ks & 1;
        if (ks + 1 < k_steps) smq_load_x_tile<N_TILES, 128, USE_F16>(X_lds[cur_buf ^ 1], X_ptr, K, T, 0, ks + 1, tid);
        if (valid_w) smq_q4k_superblock_wmma<N_TILES, USE_F16>(acc, W_row + ks, X_lds[cur_buf] + r * SMQ_X_STRIDE, hi);
        __syncthreads();
    }

    float * up_lds = reinterpret_cast<float *>(X_lds);
    if (is_up) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
            for (int e = 0; e < 8; ++e) up_lds[((nt * 2 + sub_wave) * 8 + e) * 32 + lane] = acc[nt][e];
    }
    __syncthreads();
    if (!is_up) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tg = nt * 16 + r;
            if (tg < T) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
#if defined(RDNA4)
                    const int out_m = m0 + sub_wave * 16 + hi * 8 + e;
#else
                    const int out_m = m0 + sub_wave * 16 + 2 * e + hi;
#endif
                    if (out_m < M_half) {
                        const float g = acc[nt][e];
                        const float u = up_lds[((nt * 2 + sub_wave) * 8 + e) * 32 + lane];
                        dst_ptr[(size_t)tg * M_half + out_m] = (g / (1.0f + expf(-g))) * u;
                    }
                }
            }
        }
    }
#endif
}

static bool ggml_cuda_small_m_qgemm_swiglu_supported(
        const int cc,
        const ggml_tensor * w_gate,
        const ggml_tensor * w_up,
        const ggml_tensor * src1,
        const ggml_tensor * glu) {
    static const bool enabled = []() {
        const char * e = std::getenv("LUCE_SMQ_SWIGLU");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (!enabled) return false;
    const bool is_r4 = GGML_CUDA_CC_IS_RDNA4(cc);
    const bool is_r35 = GGML_CUDA_CC_IS_RDNA3_5(cc);
    if (!is_r4 && !is_r35) return false;
    if (is_r4 && !g_small_m_qgemm_q4k_scope) return false;
    if (!w_gate || !w_up || !src1 || !glu) return false;
    if (w_gate->type != GGML_TYPE_Q4_K || w_up->type != GGML_TYPE_Q4_K) return false;
    if (src1->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) return false;
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) return false;
    if (ggml_get_op_params_i32(glu, 1) != 0) return false;
    if (w_gate->ne[2] != 1 || w_gate->ne[3] != 1 || w_up->ne[2] != 1 || w_up->ne[3] != 1) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || glu->ne[2] != 1 || glu->ne[3] != 1) return false;
    if (!ggml_is_contiguous(w_gate) || !ggml_is_contiguous(w_up) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(glu)) return false;
    const int64_t K = w_gate->ne[0];
    const int64_t T = src1->ne[1];
    const int64_t M_half = glu->ne[0];
    if (w_up->ne[0] != K || src1->ne[0] != K || glu->ne[1] != T) return false;
    if (T < 9 || T > 32 || K < 1024 || (K % 256) != 0 || M_half < 2048) return false;
    return true;
}

static void ggml_cuda_small_m_qgemm_swiglu(
        ggml_backend_cuda_context & ctx,
        const char * W_gate_ptr,
        const char * W_up_ptr,
        const ggml_tensor * src1,
        ggml_tensor * glu,
        const int M_half, const int K, const int T) {
    int m_blocks = (M_half + 31) / 32;
    if (m_blocks * 128 == 65536) m_blocks += 1;
    const bool use_f16 = smq_use_f16_wmma();
    if (T > 16) {
        if (use_f16) {
            small_m_qgemm_swiglu_wmma_kernel<2, 2, true><<<m_blocks, 128, 0, ctx.stream()>>>(
                W_gate_ptr, W_up_ptr, (const float *) src1->data, (float *) glu->data, M_half, K, T);
        } else {
            small_m_qgemm_swiglu_wmma_kernel<2, 2, false><<<m_blocks, 128, 0, ctx.stream()>>>(
                W_gate_ptr, W_up_ptr, (const float *) src1->data, (float *) glu->data, M_half, K, T);
        }
    } else if (use_f16) {
        small_m_qgemm_swiglu_wmma_kernel<2, 1, true><<<m_blocks, 128, 0, ctx.stream()>>>(
            W_gate_ptr, W_up_ptr, (const float *) src1->data, (float *) glu->data, M_half, K, T);
    } else {
        small_m_qgemm_swiglu_wmma_kernel<2, 1, false><<<m_blocks, 128, 0, ctx.stream()>>>(
            W_gate_ptr, W_up_ptr, (const float *) src1->data, (float *) glu->data, M_half, K, T);
    }
}

static bool ggml_cuda_small_m_qgemm_supported(const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    const bool is_r4 = GGML_CUDA_CC_IS_RDNA4(cc);
    const bool is_r35 = GGML_CUDA_CC_IS_RDNA3_5(cc);
    if (!is_r4 && !is_r35) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;

    const ggml_type t = src0->type;
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t T = src1->ne[1];
    if (K < 1024 || (K % 256) != 0 || M < 32) return false;
    if (t == GGML_TYPE_BF16) {
        return T >= 4 && T <= 64 && M <= 4096;
    }
    // Concurrency T=17..64 (BN=32, 2x weight-register reuse):
    // - Q8_0 M<=512: 1.26x-2.24x on R9700, 2.00x-2.97x on Strix Halo!
    // - IQ2_S / IQ2_XS on R9700 T=17..32: 1.20x-1.30x!
    if (T > 16 && T <= 64) {
        if (t == GGML_TYPE_Q8_0 && M <= 512) return true;
        if (T <= 32 && t == GGML_TYPE_Q4_K && (!is_r4 || g_small_m_qgemm_q4k_scope || M <= 1024)) return true;
        if (is_r4 && T <= 32 && (t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ2_XS)) return true;
        return false;
    }
    if (T < 9 || T > 16) return false;

    // Strictly-winning per-architecture dispatch (microbench-verified on gfx1201 + gfx1151):
    if (is_r4) {
        if (t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_Q3_K ||
            t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ4_XS) {
            return true;
        }
        if (t == GGML_TYPE_Q4_K && g_small_m_qgemm_q4k_scope) return true;
        if (M <= 1024 && (t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q4_K)) return true;
        return false;
    }
    // RDNA3.5 (Strix Halo gfx1151):
    if (t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_Q3_K || t == GGML_TYPE_Q4_K) {
        return true;
    }
    if (M <= 1024 && (t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q5_K)) {
        return true;
    }
    return false;
}

struct smq_launch_info {
    float * out_ptr = nullptr;
    int num_splits = 1;
    size_t split_stride = 0;
};

static smq_launch_info smq_launch_wmma_gemm(
        ggml_backend_cuda_context & ctx, ggml_cuda_pool_alloc<float> & part_alloc,
        const ggml_tensor * src0, const ggml_tensor * src1, float * dst_ptr) {
    const int K = (int)src0->ne[0], M = (int)src0->ne[1], T = (int)src1->ne[1];
    const bool use_bm64 = (M > 1024), use_bn32 = (T > 16);
    const int BM = use_bm64 ? 64 : 32, BN = use_bn32 ? 32 : 16;
    const int m_blocks = (M + BM - 1) / BM, t_blocks = (T + BN - 1) / BN, k_steps = K / SMQ_BK;

    const bool is_bf16 = (src0->type == GGML_TYPE_BF16);
    static const int smq_q4k_target = []() {
        const char * e = std::getenv("LUCE_SMQ_TARGET_BLOCKS");
        const int v = e ? std::atoi(e) : 256;
        return (v >= 64 && v <= 512) ? v : 256;
    }();
    const bool is_r4_q4k_big = GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
                               src0->type == GGML_TYPE_Q4_K && M > 1024;
    const int target_blocks = is_bf16 ? 256 : (is_r4_q4k_big ? smq_q4k_target : 128);
    const int max_splits = is_bf16 ? 26 : 20;
    int num_splits = std::max(1, (target_blocks + m_blocks * t_blocks - 1) / (m_blocks * t_blocks));
    num_splits = std::min(num_splits, std::min(max_splits, std::max(1, k_steps)));
    const int steps_per_sp = (k_steps + num_splits - 1) / num_splits;
    num_splits = (k_steps + steps_per_sp - 1) / steps_per_sp;

    smq_launch_info info;
    info.num_splits = num_splits;
    info.split_stride = (size_t)M * (size_t)T + 64;
    const bool is_split = (num_splits > 1);
    info.out_ptr = is_split ? part_alloc.alloc((size_t)num_splits * info.split_stride) : dst_ptr;

    hipStream_t stream = ctx.stream();
    const dim3 grid((unsigned)m_blocks, (unsigned)num_splits, (unsigned)t_blocks);
    const dim3 block((unsigned)(BM * 2), 1, 1);

    auto launch = [&](auto wt_tag, auto f16_tag) {
        constexpr int WT = decltype(wt_tag)::value;
        constexpr bool F16 = decltype(f16_tag)::value;
        if (use_bn32) {
            if (use_bm64) small_m_qgemm_wmma_kernel<WT, 64, 2, F16><<<grid, block, 0, stream>>>((const char *)src0->data, (const float *)src1->data, info.out_ptr, M, K, T, num_splits, is_split, info.split_stride);
            else          small_m_qgemm_wmma_kernel<WT, 32, 2, F16><<<grid, block, 0, stream>>>((const char *)src0->data, (const float *)src1->data, info.out_ptr, M, K, T, num_splits, is_split, info.split_stride);
        } else {
            if (use_bm64) small_m_qgemm_wmma_kernel<WT, 64, 1, F16><<<grid, block, 0, stream>>>((const char *)src0->data, (const float *)src1->data, info.out_ptr, M, K, T, num_splits, is_split, info.split_stride);
            else          small_m_qgemm_wmma_kernel<WT, 32, 1, F16><<<grid, block, 0, stream>>>((const char *)src0->data, (const float *)src1->data, info.out_ptr, M, K, T, num_splits, is_split, info.split_stride);
        }
    };
    switch (src0->type) {
        case GGML_TYPE_Q8_0:    launch(std::integral_constant<int,0>{}, std::false_type{}); break;
        case GGML_TYPE_Q5_K:    launch(std::integral_constant<int,1>{}, std::false_type{}); break;
        case GGML_TYPE_Q4_K:
            if (smq_use_f16_wmma()) launch(std::integral_constant<int,2>{}, std::true_type{});
            else                    launch(std::integral_constant<int,2>{}, std::false_type{});
            break;
        case GGML_TYPE_IQ2_S:   launch(std::integral_constant<int,3>{}, std::false_type{}); break;
        case GGML_TYPE_IQ2_XS:  launch(std::integral_constant<int,4>{}, std::false_type{}); break;
        case GGML_TYPE_Q3_K:    launch(std::integral_constant<int,5>{}, std::false_type{}); break;
        case GGML_TYPE_IQ3_S:   launch(std::integral_constant<int,6>{}, std::false_type{}); break;
        case GGML_TYPE_IQ3_XXS: launch(std::integral_constant<int,7>{}, std::false_type{}); break;
        case GGML_TYPE_IQ4_XS:  launch(std::integral_constant<int,8>{}, std::false_type{}); break;
        case GGML_TYPE_BF16:    launch(std::integral_constant<int,9>{}, std::false_type{}); break;
        default: GGML_ABORT("unreachable");
    }
    return info;
}

static void ggml_cuda_small_m_qgemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_cuda_pool_alloc<float> part_alloc(ctx.pool());
    const smq_launch_info info = smq_launch_wmma_gemm(ctx, part_alloc, src0, src1, (float *)dst->data);
    if (info.num_splits > 1) {
        const int M = (int)src0->ne[1], T = (int)src1->ne[1], total = M * T;
        hipStream_t stream = ctx.stream();
        if ((total & 3) == 0 && (info.split_stride & 3) == 0) {
            const int total4 = total >> 2;
            small_m_qgemm_reduce_vec4_kernel<<<(total4 + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const float4 *>(info.out_ptr), reinterpret_cast<float4 *>(dst->data),
                total4, info.num_splits, info.split_stride >> 2);
        } else {
            small_m_qgemm_reduce_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                info.out_ptr, (float *)dst->data, M, T, info.num_splits, info.split_stride);
        }
    }
}

static void ggml_cuda_small_m_qgemm_post_add_pre_norm(
        ggml_backend_cuda_context & ctx, const ggml_tensor * mm,
        ggml_tensor * norm1, ggml_tensor * mul1, ggml_tensor * add,
        ggml_tensor * norm2, ggml_tensor * mul2) {
    ggml_cuda_pool_alloc<float> part_alloc(ctx.pool());
    const smq_launch_info info = smq_launch_wmma_gemm(ctx, part_alloc, mm->src[0], mm->src[1], (float *)mm->data);
    if (info.num_splits > 1) {
        const int M = (int)mm->src[0]->ne[1], T = (int)mm->src[1]->ne[1];
        const ggml_tensor * w1 = (mul1->src[0] == norm1) ? mul1->src[1] : mul1->src[0];
        const ggml_tensor * residual = (add->src[0] == mul1) ? add->src[1] : add->src[0];
        float eps1 = 0.0f, eps2 = 0.0f;
        memcpy(&eps1, norm1->op_params, sizeof(float));
        if (norm2 && mul2) {
            const ggml_tensor * w2 = (mul2->src[0] == norm2) ? mul2->src[1] : mul2->src[0];
            memcpy(&eps2, norm2->op_params, sizeof(float));
            small_m_qgemm_reduce_post_add_pre_norm_kernel<1024, true><<<dim3((unsigned)T, 1, 1), 1024, 0, ctx.stream()>>>(
                info.out_ptr, (const float *)w1->data, (const float *)residual->data,
                (float *)add->data, (const float *)w2->data, (float *)mul2->data,
                M, info.num_splits, info.split_stride, eps1, eps2);
        } else {
            small_m_qgemm_reduce_post_add_pre_norm_kernel<1024, false><<<dim3((unsigned)T, 1, 1), 1024, 0, ctx.stream()>>>(
                info.out_ptr, (const float *)w1->data, (const float *)residual->data,
                (float *)add->data, nullptr, nullptr,
                M, info.num_splits, info.split_stride, eps1, 0.0f);
        }
    } else if (norm2 && mul2) {
        ggml_cuda_op_rms_norm_mul_add_rms_norm_mul(ctx, norm1, mul1, add, norm2, mul2);
    } else {
        ggml_cuda_op_rms_norm_fused_add(ctx, norm1, mul1, add);
    }
}

// Fused Q4_K small_m_qgemm + argmax / tanh softcap for lm_head.
template <int BM, int N_TILES, bool USE_F16, bool IS_ARGMAX>
__global__ void __launch_bounds__(BM * 2, 1)
small_m_qgemm_lm_head_wmma_kernel(
        const char * __restrict__ W_ptr,
        const float * __restrict__ X_ptr,
        float * __restrict__ out_val,
        int32_t * __restrict__ part_idx,
        const int M, const int K, const int T, const int m_blocks,
        const float pre_scale, const float post_scale) {
#if defined(RDNA4) || defined(RDNA3)
    constexpr int BN = 16 * N_TILES;
    constexpr int NT = BM * 2;
    __shared__ __align__(16) uint16_t X_lds[2][BN * SMQ_X_STRIDE];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int r = lane & 15, hi = lane >> 4;
    const int m0 = (int)blockIdx.x * BM, t0 = (int)blockIdx.y * BN, k_steps = K / SMQ_BK;
    const int mg_safe = min(m0 + wave * 16 + r, M - 1);
    const block_q4_K * W_row = reinterpret_cast<const block_q4_K *>(W_ptr + (size_t)mg_safe * (size_t)k_steps * sizeof(block_q4_K));

    if (k_steps > 0) smq_load_x_tile<N_TILES, NT, USE_F16>(X_lds[0], X_ptr, K, T, t0, 0, tid);
    __syncthreads();

    smq_f32x8_t acc[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int ks = 0; ks < k_steps; ++ks) {
        const int cur_buf = ks & 1;
        if (ks + 1 < k_steps) smq_load_x_tile<N_TILES, NT, USE_F16>(X_lds[cur_buf ^ 1], X_ptr, K, T, t0, ks + 1, tid);
        smq_q4k_superblock_wmma<N_TILES, USE_F16>(acc, W_row + ks, X_lds[cur_buf] + r * SMQ_X_STRIDE, hi);
        __syncthreads();
    }

    if constexpr (IS_ARGMAX) {
        constexpr int NUM_WAVES = NT / 32;
        float * sm_val = reinterpret_cast<float *>(X_lds);
        int32_t * sm_idx = reinterpret_cast<int32_t *>(sm_val + BN * NUM_WAVES);
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tl = nt * 16 + r, tg = t0 + tl;
            float best_v = -INFINITY;
            int32_t best_i = 0;
            if (tg < T) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
#if defined(RDNA4)
                    const int m_out = m0 + wave * 16 + hi * 8 + e;
#else
                    const int m_out = m0 + wave * 16 + 2 * e + hi;
#endif
                    if (m_out < M && acc[nt][e] > best_v) { best_v = acc[nt][e]; best_i = m_out; }
                }
            }
            const float ov = __shfl_xor(best_v, 16, 32);
            const int32_t oi = __shfl_xor(best_i, 16, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
            if (hi == 0) { sm_val[tl * NUM_WAVES + wave] = best_v; sm_idx[tl * NUM_WAVES + wave] = best_i; }
        }
        __syncthreads();
        if (tid < BN && t0 + tid < T) {
            float best_v = sm_val[tid * NUM_WAVES];
            int32_t best_i = sm_idx[tid * NUM_WAVES];
#pragma unroll
            for (int w = 1; w < NUM_WAVES; ++w) {
                const float v = sm_val[tid * NUM_WAVES + w];
                const int32_t idx = sm_idx[tid * NUM_WAVES + w];
                if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
            }
            out_val[(size_t)(t0 + tid) * m_blocks + blockIdx.x] = best_v;
            part_idx[(size_t)(t0 + tid) * m_blocks + blockIdx.x] = best_i;
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tg = t0 + nt * 16 + r;
            if (tg < T) {
                float * out_col = out_val + (size_t)tg * M;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
#if defined(RDNA4)
                    const int m_out = m0 + wave * 16 + hi * 8 + e;
#else
                    const int m_out = m0 + wave * 16 + 2 * e + hi;
#endif
                    if (m_out < M) out_col[m_out] = post_scale * tanhf(pre_scale * acc[nt][e]);
                }
            }
        }
    }
#endif
}

__global__ void small_m_qgemm_argmax_combine_kernel(
        const float * __restrict__ part_val,
        const int32_t * __restrict__ part_idx,
        int32_t * __restrict__ out_argmax,
        const int m_blocks) {
    const int t = (int)blockIdx.x;
    const float * pv = part_val + (size_t)t * m_blocks;
    const int32_t * pi = part_idx + (size_t)t * m_blocks;
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = (int)threadIdx.x; i < m_blocks; i += (int)blockDim.x) {
        const float v = pv[i];
        const int32_t idx = pi[i];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[wave] = best_v; si[wave] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        best_v = sv[0]; best_i = si[0];
        for (int w = 1; w < (int)(blockDim.x >> 5); ++w) {
            if (sv[w] > best_v || (sv[w] == best_v && si[w] < best_i)) { best_v = sv[w]; best_i = si[w]; }
        }
        out_argmax[t] = best_i;
    }
}

static bool smq_lm_head_q4k_eligible(
        const int cc, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * dst, ggml_type dst_type) {
    const bool is_r4 = GGML_CUDA_CC_IS_RDNA4(cc), is_r35 = GGML_CUDA_CC_IS_RDNA3_5(cc);
    if ((!is_r4 && !is_r35) || (is_r4 && !g_small_m_qgemm_q4k_scope)) return false;
    if (!src0 || !src1 || !dst) return false;
    if (src0->type != GGML_TYPE_Q4_K || src1->type != GGML_TYPE_F32 || dst->type != dst_type) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1], T = src1->ne[1];
    return K >= 1024 && (K % 256) == 0 && M >= 16384 && T >= 9 && T <= 32;
}

template <bool IS_ARGMAX>
static void smq_launch_lm_head(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        float * out_val, int32_t * part_idx, int m_blocks, float pre_scale, float post_scale) {
    const int K = (int)src0->ne[0], M = (int)src0->ne[1], T = (int)src1->ne[1];
    const bool use_bn32 = (T > 16), use_f16 = smq_use_f16_wmma();
    const int t_blocks = (T + (use_bn32 ? 32 : 16) - 1) / (use_bn32 ? 32 : 16);
    const dim3 grid((unsigned)m_blocks, (unsigned)t_blocks, 1);
    hipStream_t stream = ctx.stream();
    if (use_bn32) {
        if (use_f16) small_m_qgemm_lm_head_wmma_kernel<64, 2, true,  IS_ARGMAX><<<grid, 128, 0, stream>>>((const char *)src0->data, (const float *)src1->data, out_val, part_idx, M, K, T, m_blocks, pre_scale, post_scale);
        else         small_m_qgemm_lm_head_wmma_kernel<64, 2, false, IS_ARGMAX><<<grid, 128, 0, stream>>>((const char *)src0->data, (const float *)src1->data, out_val, part_idx, M, K, T, m_blocks, pre_scale, post_scale);
    } else {
        if (use_f16) small_m_qgemm_lm_head_wmma_kernel<64, 1, true,  IS_ARGMAX><<<grid, 128, 0, stream>>>((const char *)src0->data, (const float *)src1->data, out_val, part_idx, M, K, T, m_blocks, pre_scale, post_scale);
        else         small_m_qgemm_lm_head_wmma_kernel<64, 1, false, IS_ARGMAX><<<grid, 128, 0, stream>>>((const char *)src0->data, (const float *)src1->data, out_val, part_idx, M, K, T, m_blocks, pre_scale, post_scale);
    }
}

static bool ggml_cuda_small_m_qgemm_argmax_supported(
        const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * argmax_dst) {
    static const bool enabled = []() { const char * e = std::getenv("LUCE_SMQ_ARGMAX"); return !(e && e[0] == '0' && e[1] == '\0'); }();
    return enabled && smq_lm_head_q4k_eligible(cc, src0, src1, argmax_dst, GGML_TYPE_I32);
}

static void ggml_cuda_small_m_qgemm_argmax(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * argmax_dst) {
    const int M = (int)src0->ne[1], T = (int)src1->ne[1], m_blocks = (M + 63) / 64;
    ggml_cuda_pool_alloc<float> pv(ctx.pool(), (size_t)T * (size_t)m_blocks);
    ggml_cuda_pool_alloc<int32_t> pi(ctx.pool(), (size_t)T * (size_t)m_blocks);
    smq_launch_lm_head<true>(ctx, src0, src1, pv.get(), pi.get(), m_blocks, 0.0f, 0.0f);
    small_m_qgemm_argmax_combine_kernel<<<(unsigned)T, 256, 0, ctx.stream()>>>(pv.get(), pi.get(), (int32_t *)argmax_dst->data, m_blocks);
}

static bool ggml_cuda_small_m_qgemm_softcap_supported(
        const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    static const bool enabled = []() { const char * e = std::getenv("LUCE_SMQ_SOFTCAP"); return !(e && e[0] == '0' && e[1] == '\0'); }();
    return enabled && smq_lm_head_q4k_eligible(cc, src0, src1, dst, GGML_TYPE_F32);
}

static void ggml_cuda_small_m_qgemm_softcap(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const float pre_scale, const float post_scale) {
    smq_launch_lm_head<false>(ctx, src0, src1, (float *)dst->data, nullptr, ((int)src0->ne[1] + 63) / 64, pre_scale, post_scale);
}

#else
extern "C" void ggml_backend_cuda_set_small_m_qgemm_q4k_scope(bool) {}
static bool ggml_cuda_small_m_qgemm_argmax_supported(int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return false; }
static void ggml_cuda_small_m_qgemm_argmax(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {}
static bool ggml_cuda_small_m_qgemm_softcap_supported(int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return false; }
static void ggml_cuda_small_m_qgemm_softcap(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, float, float) {}
static bool ggml_cuda_small_m_qgemm_supported(int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return false; }
static void ggml_cuda_small_m_qgemm(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {}
static bool ggml_cuda_small_m_qgemm_swiglu_supported(int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return false; }
static void ggml_cuda_small_m_qgemm_swiglu(ggml_backend_cuda_context &, const char *, const char *, const ggml_tensor *, ggml_tensor *, int, int, int) {}
static void ggml_cuda_small_m_qgemm_post_add_pre_norm(ggml_backend_cuda_context &, const ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *) {}
#endif

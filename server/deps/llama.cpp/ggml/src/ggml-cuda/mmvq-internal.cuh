#pragma once

#include "mmvq.cuh"
#include "quantize.cuh"
#include "qwen4exp-common.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q4_0_ROCMFP4:      return vec_dot_rocmfp4_q8_1;
        case GGML_TYPE_Q4_0_ROCMFP4_FAST: return vec_dot_rocmfp4_fast_q8_1;
        case GGML_TYPE_Q2_0_ROCMFP2:      return vec_dot_rocmfpx_fp2_q8_1;
        case GGML_TYPE_Q3_0_ROCMFPX:      return vec_dot_rocmfpx_fp3_q8_1;
        case GGML_TYPE_Q6_0_ROCMFPX:      return vec_dot_rocmfpx_fp6_q8_1;
        case GGML_TYPE_Q8_0_ROCMFPX:      return vec_dot_rocmfpx_fp8_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0_ROCMFP4:      return VDR_ROCMFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0_ROCMFP4_FAST: return VDR_ROCMFP4_FAST_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0_ROCMFP2:      return VDR_ROCMFP2_Q8_1_MMVQ;
        case GGML_TYPE_Q3_0_ROCMFPX:      return VDR_ROCMFP3_Q8_1_MMVQ;
        case GGML_TYPE_Q6_0_ROCMFPX:      return VDR_ROCMFP6_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0_ROCMFPX:      return VDR_ROCMFP8_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

// MMVQ uses VDR=2 and supplies even iqs values {0, 2, 4, 6}. Each lane
// therefore consumes one disjoint 24-bit quarter of the 96-bit FP3 payload.
// Loading only those three contiguous bytes avoids reconstructing the full
// 12-byte block independently in four lanes. The two DP4A operations and the
// final two-scale expression remain in exactly the same order as the generic
// path in vecdotq.cuh.
static __device__ __forceinline__ float vec_dot_rocmfpx_fp3_q8_1_packed24(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
    const int & kbx, const int & iqs) {

    static_assert(VDR_ROCMFP3_Q8_1_MMVQ == 2,
                  "packed FP3 MMVQ path requires VDR=2");
    const block_rocmfp3 * bq3 = (const block_rocmfp3 *) vbq + kbx;
    const int byte_offset = 3 * (iqs >> 1);
    const uint32_t packed24 =
        (uint32_t) bq3->qs[byte_offset + 0] |
        ((uint32_t) bq3->qs[byte_offset + 1] << 8) |
        ((uint32_t) bq3->qs[byte_offset + 2] << 16);

    const int val0 = rocmfpx_pack4_fp3_bits12_vec_cuda(packed24 & 0xFFFu);
    const int val1 = rocmfpx_pack4_fp3_bits12_vec_cuda(packed24 >> 12);
    const int u0 = get_int_b4(bq8_1->qs, iqs + 0);
    const int u1 = get_int_b4(bq8_1->qs, iqs + 1);

    int sumi0 = 0;
    int sumi1 = 0;
    if (iqs < QK_ROCMFP3/8) {
        sumi0 = ggml_cuda_dp4a(val0, u0, sumi0);
        sumi0 = ggml_cuda_dp4a(val1, u1, sumi0);
    } else {
        sumi1 = ggml_cuda_dp4a(val0, u0, sumi1);
        sumi1 = ggml_cuda_dp4a(val1, u1, sumi1);
    }

    const float db = __low2float(bq8_1->ds);
    return db * (rocmfpx_ue4m3_to_fp32_finite(bq3->e[0]) * sumi0 +
                 rocmfpx_ue4m3_to_fp32_finite(bq3->e[1]) * sumi1);
}

// FP2 MMVQ assigns one lane to each 16-weight half-block. Load that lane's
// four packed bytes with one unaligned-safe memcpy instead of four independent
// byte loads. Byte extraction, DP4A order, scale conversion, and the final
// floating-point multiplication remain identical to vecdotq.cuh.
static __device__ __forceinline__ float vec_dot_rocmfpx_fp2_q8_1_packed32(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
    const int & kbx, const int & iqs) {

    static_assert(VDR_ROCMFP2_Q8_1_MMVQ == 1,
                  "packed FP2 MMVQ path requires VDR=1");
    const block_rocmfp2 * bq2 = (const block_rocmfp2 *) vbq + kbx;
    uint32_t packed32;
    memcpy(&packed32, bq2->qs + 4*iqs, sizeof(packed32));

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t bits8 = (packed32 >> (8*j)) & 0xFFu;
        const int val_packed = rocmfpx_pack4_fp2_bits8_vec_cuda(bits8);
        const int u = get_int_b4(bq8_1->qs, 4*iqs + j);
        sumi = ggml_cuda_dp4a(val_packed, u, sumi);
    }

    const float db = __low2float(bq8_1->ds);
#ifdef ROCMFP2_AFFINE
    return rocmfpx_fp2_affine_dot(bq2, bq8_1, sumi, iqs, db);
#else
    return db * rocmfpx_fp2_half_scale_to_fp32_finite(bq2->e[iqs]) * sumi;
#endif
}

// vec_dot_rocmfpx_fp2_q8_1 on operands that are already in registers. Same
// byte extraction, DP4A order and final float expression, so the value is
// bit-identical to the memory-operand version.
static __device__ __forceinline__ float vec_dot_rocmfpx_fp2_q8_1_regs(
    const uint32_t packed32, const uint8_t e, const int (&u)[4],
    const float db) {

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t bits8 = (packed32 >> (8*j)) & 0xFFu;
        const int val_packed = rocmfpx_pack4_fp2_bits8_vec_cuda(bits8);
        sumi = ggml_cuda_dp4a(val_packed, u[j], sumi);
    }
    return db * rocmfpx_fp2_half_scale_to_fp32_finite(e) * sumi;
}

// ROCmFP2 MoE rows are latency bound in the generic MMVQ loop on gfx1151:
// every iteration waits for a row's scale byte before it issues the next
// row's loads, so a warp keeps one or two DRAM requests in flight. This loop
// first issues the weight, scale and activation loads of up to eight
// iterations, then runs the dot products. Each lane still adds the same
// vec_dot_rocmfpx_fp2_q8_1 terms to the same accumulator in the same kbx
// order, so tmp/tmp_gate are bit-identical to the generic loop.
template <int c_rows_per_block, bool has_fusion>
static __device__ __forceinline__ void mul_mat_vec_q_moe_fp2_prefetch(
        const void * __restrict__ vx, const void * __restrict__ vgate,
        const bool use_gate, const block_q8_1 * __restrict__ y,
        const int kbx_offset, const uint32_t stride_row_x,
        const int blocks_per_row_x,
        float (&tmp)[c_rows_per_block], float (&tmp_gate)[c_rows_per_block]) {
    constexpr int qk  = ggml_cuda_type_traits<GGML_TYPE_Q2_0_ROCMFP2>::qk;
    constexpr int qi  = ggml_cuda_type_traits<GGML_TYPE_Q2_0_ROCMFP2>::qi;
    constexpr int vdr = VDR_ROCMFP2_Q8_1_MMVQ;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    constexpr int n_iter =
        c_rows_per_block * (has_fusion ? 2 : 1) <= 2 ? 8 : 4;
    static_assert(vdr == 1, "prefetching FP2 MMVQ requires VDR=1");

    const int iqs = threadIdx.x % (qi/vdr);
    const bool load_gate = has_fusion && use_gate;
    const block_rocmfp2 * x = (const block_rocmfp2 *) vx + kbx_offset;
    const block_rocmfp2 * g = load_gate
        ? (const block_rocmfp2 *) vgate + kbx_offset : x;

    for (int kbx0 = threadIdx.x / (qi/vdr); kbx0 < blocks_per_row_x;
         kbx0 += n_iter*blocks_per_iter) {
        uint32_t qx[n_iter][c_rows_per_block];
        uint8_t  ex[n_iter][c_rows_per_block];
        uint32_t qg[n_iter][c_rows_per_block];
        uint8_t  eg[n_iter][c_rows_per_block];
        int      yq[n_iter][4];
        half2    yds[n_iter];

#pragma unroll
        for (int it = 0; it < n_iter; ++it) {
            const int kbx = kbx0 + it*blocks_per_iter;
            if (kbx < blocks_per_row_x) {
                const block_q8_1 * by = y + kbx*(qk/QK8_1);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    yq[it][j] = get_int_b4(by->qs, 4*iqs + j);
                }
                yds[it] = by->ds;
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    const block_rocmfp2 * bx = x + i*stride_row_x + kbx;
                    memcpy(&qx[it][i], bx->qs + 4*iqs, sizeof(uint32_t));
                    ex[it][i] = bx->e[iqs];
                    if (load_gate) {
                        const block_rocmfp2 * bg = g + i*stride_row_x + kbx;
                        memcpy(&qg[it][i], bg->qs + 4*iqs, sizeof(uint32_t));
                        eg[it][i] = bg->e[iqs];
                    }
                }
            }
        }

#pragma unroll
        for (int it = 0; it < n_iter; ++it) {
            const int kbx = kbx0 + it*blocks_per_iter;
            if (kbx < blocks_per_row_x) {
                // Convert here, not in the load phase: an f16 convert next
                // to the loads makes the compiler wait for each batch.
                const float yd = __low2float(yds[it]);
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    tmp[i] += vec_dot_rocmfpx_fp2_q8_1_regs(
                        qx[it][i], ex[it][i], yq[it], yd);
                    if (load_gate) {
                        tmp_gate[i] += vec_dot_rocmfpx_fp2_q8_1_regs(
                            qg[it][i], eg[it][i], yq[it], yd);
                    }
                }
            }
        }
    }
}

// a * b + c rounded once: clang's builtin on HIP, the CUDA intrinsic elsewhere (nvcc with MSVC has no builtin).
static __device__ __forceinline__ float mmvq_fma_rn(const float a, const float b, const float c) {
#if defined(GGML_USE_HIP)
    return __builtin_fmaf(a, b, c);
#else
    return __fmaf_rn(a, b, c);
#endif
}

// acc + vec_dot_q4_K_q8_1 on operands that are already in registers: the two qs words, the 12 scale bytes as three
// words, dm, and the activation words and scales of the two q8_1 blocks. Same scale unpacking and the same terms as
// vec_dot_q4_K_q8_1_impl_vmmq, with every rounding written out and contraction off: sd and sm as fma chains, then
// acc + fma(dm.x, sd, -(dm.y * sm)), the form the compiler gives the generic loop's `tmp += vec_dot_q_cuda(...)`
// (bench_qn_moe hashes). Left to the compiler, a body unrolled over 2 or 4 rows fused the last steps another
// way and changed the last bits; written out, the value does not depend on rows per wave or unrolling.
// Precomputed dot2[i] overload of vec_dot_q4_K_q8_1_regs_acc so fused gate+up / multi-row callers
// avoid repeating the dp4a(0x01010101, u) sum across rows and gate/up weights.
static __device__ __forceinline__ float vec_dot_q4_K_q8_1_regs_acc_dot2(
    const float acc, const int (&v)[2], const uint32_t (&sw)[3], const half2 dm4,
    const int (&u)[2*QR4_K], const int (&dot2)[QR4_K], const half2 (&ds8)[QR4_K], const int bq8_offset) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int j = bq8_offset >> 1;
    const int sh = (j & 1) << 4;
    const uint32_t w0 = (sw[0] >> sh) & 0xFFFFu;
    const uint32_t w1 = (sw[1] >> sh) & 0xFFFFu;
    const uint32_t w2 = (sw[2] >> sh) & 0xFFFFu;
    const uint32_t mask_lo = -(uint32_t)(j < 2);
    const uint16_t aux[2] = {
        (uint16_t) ((mask_lo & (w0 & 0x3f3fu)) | (~mask_lo & ((w2 & 0x0f0fu) | ((w0 & 0xc0c0u) >> 2)))),
        (uint16_t) ((mask_lo & (w1 & 0x3f3fu)) | (~mask_lo & (((w2 >> 4) & 0x0f0fu) | ((w1 & 0xc0c0u) >> 2))))
    };
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;

    float sd = 0.0f;
    float sm = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4*i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4*i)) & 0x0F0F0F0F;
        const int dot1 = ggml_cuda_dp4a(v1i, u[2*i+1], ggml_cuda_dp4a(v0i, u[2*i+0], 0));
        const float d8 = __low2float(ds8[i]);
        sd = mmvq_fma_rn(d8, (float) (dot1 * sc[i]), sd);
        sm = mmvq_fma_rn(d8, (float) (dot2[i] * m[i]), sm);
    }
    const float2 dm = __half22float2(dm4);
    return acc + mmvq_fma_rn(dm.x, sd, -(dm.y * sm));
}

// Q4_K MoE rows are latency bound in the generic MMVQ loop on gfx1151 the
// same way as ROCmFP2 (see above): each vec_dot_q4_K_q8_1 waits for its scale
// words before the next row's loads go out, so a wave keeps few DRAM requests
// in flight (qwen4exp gate/up at 2-4 tokens: 145-175 GB/s where a plain read
// of the same experts streams 250). This loop issues the qs, scale, dm and
// activation loads of up to five K steps first, then runs the dot products.
// Each lane adds the same terms to the same accumulator in the same kbx
// order, and vec_dot_q4_K_q8_1_regs_acc fixes every rounding, so tmp/tmp_gate
// are bit-identical to the generic loop at any rows per wave.
static __device__ __forceinline__ half2 mmvq_u32_to_half2(const uint32_t bits) {
    half2 h;
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_memcpy(&h, &bits, sizeof(h));
#else
    std::memcpy(&h, &bits, sizeof(h));
#endif
    return h;
}

template <int c_rows_per_block, bool has_fusion, int c_n_iter = 0>
static __device__ __forceinline__ void mul_mat_vec_q_moe_q4k_prefetch(
        const void * __restrict__ vx, const void * __restrict__ vgate,
        const bool use_gate, const block_q8_1 * __restrict__ y,
        const int kbx_offset, const uint32_t stride_row_x,
        const int blocks_per_row_x,
        float (&tmp)[c_rows_per_block], float (&tmp_gate)[c_rows_per_block]) {
    constexpr int qk  = ggml_cuda_type_traits<GGML_TYPE_Q4_K>::qk;
    constexpr int qi  = ggml_cuda_type_traits<GGML_TYPE_Q4_K>::qi;
    constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    // Registers per K step: 6 words per weight row, 6 for the activations.
    constexpr int n_iter = c_n_iter > 0 ? c_n_iter :
        (c_rows_per_block * (has_fusion ? 2 : 1) <= 2 ? 5 : 2);

    const int iqs = vdr * (threadIdx.x % (qi/vdr));
    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
    const int q4_byte = 16*bq8_offset + 4*((iqs/2) % 4);
    const int q8_word = (iqs/2) % 4;
    const bool load_gate = has_fusion && use_gate;
    const block_q4_K * x = (const block_q4_K *) vx + kbx_offset;
    const block_q4_K * g = load_gate
        ? (const block_q4_K *) vgate + kbx_offset : x;

    for (int kbx0 = threadIdx.x / (qi/vdr); kbx0 < blocks_per_row_x;
         kbx0 += n_iter*blocks_per_iter) {
        int      qx[n_iter][c_rows_per_block][2];
        uint32_t sx[n_iter][c_rows_per_block][3];
        half2    dx[n_iter][c_rows_per_block];
        int      qg[n_iter][c_rows_per_block][2];
        uint32_t sg[n_iter][c_rows_per_block][3];
        half2    dg[n_iter][c_rows_per_block];
        int      yq[n_iter][2*QR4_K];
        half2    yds[n_iter][QR4_K];

#pragma unroll
        for (int it = 0; it < n_iter; ++it) {
            const int kbx = kbx0 + it*blocks_per_iter;
            if (kbx < blocks_per_row_x) {
                const block_q8_1 * by = y + kbx*(qk/QK8_1) + bq8_offset;
#pragma unroll
                for (int i = 0; i < QR4_K; ++i) {
                    yds[it][i] = by[i].ds;
                    const int * q8 = (const int *) by[i].qs + q8_word;
                    yq[it][2*i + 0] = q8[0];
                    yq[it][2*i + 1] = q8[4];
                }
#pragma unroll
                for (int r = 0; r < c_rows_per_block; ++r) {
                    const block_q4_K * bx = x + r*stride_row_x + kbx;
                    const int * q4 = (const int *) (bx->qs + q4_byte);
                    const uint4 hdr = *reinterpret_cast<const uint4 *>(bx);
                    qx[it][r][0] = q4[0];
                    qx[it][r][1] = q4[4];
                    sx[it][r][0] = hdr.y;
                    sx[it][r][1] = hdr.z;
                    sx[it][r][2] = hdr.w;
                    dx[it][r] = mmvq_u32_to_half2(hdr.x);
                    if (load_gate) {
                        const block_q4_K * bg = g + r*stride_row_x + kbx;
                        const int * g4 = (const int *) (bg->qs + q4_byte);
                        const uint4 ghdr = *reinterpret_cast<const uint4 *>(bg);
                        qg[it][r][0] = g4[0];
                        qg[it][r][1] = g4[4];
                        sg[it][r][0] = ghdr.y;
                        sg[it][r][1] = ghdr.z;
                        sg[it][r][2] = ghdr.w;
                        dg[it][r] = mmvq_u32_to_half2(ghdr.x);
                    }
                }
            }
        }

#pragma unroll
        for (int it = 0; it < n_iter; ++it) {
            const int kbx = kbx0 + it*blocks_per_iter;
            if (kbx < blocks_per_row_x) {
                int dot2[QR4_K];
#pragma unroll
                for (int i = 0; i < QR4_K; ++i) {
                    dot2[i] = ggml_cuda_dp4a(0x01010101, yq[it][2*i+1], ggml_cuda_dp4a(0x01010101, yq[it][2*i+0], 0));
                }
#pragma unroll
                for (int r = 0; r < c_rows_per_block; ++r) {
                    tmp[r] = vec_dot_q4_K_q8_1_regs_acc_dot2(
                        tmp[r], qx[it][r], sx[it][r], dx[it][r], yq[it], dot2, yds[it], bq8_offset);
                    if (load_gate) {
                        tmp_gate[r] = vec_dot_q4_K_q8_1_regs_acc_dot2(
                            tmp_gate[r], qg[it][r], sg[it][r], dg[it][r], yq[it], dot2, yds[it], bq8_offset);
                    }
                }
            }
        }
    }
}

static __device__ __forceinline__ float vec_dot_q5_K_q8_1_regs_acc_dot2(
    const float acc, const int (&vl)[2], const int (&vh)[2], const uint32_t (&sw)[3], const half2 dm5,
    const int (&u)[2*QR5_K], const int (&dot2)[QR5_K], const half2 (&ds8)[QR5_K], const int bq8_offset) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int j = bq8_offset >> 1;
    const int sh = (j & 1) << 4;
    const uint32_t w0 = (sw[0] >> sh) & 0xFFFFu;
    const uint32_t w1 = (sw[1] >> sh) & 0xFFFFu;
    const uint32_t w2 = (sw[2] >> sh) & 0xFFFFu;
    const uint32_t mask_lo = -(uint32_t)(j < 2);
    const uint16_t aux[2] = {
        (uint16_t) ((mask_lo & (w0 & 0x3f3fu)) | (~mask_lo & ((w2 & 0x0f0fu) | ((w0 & 0xc0c0u) >> 2)))),
        (uint16_t) ((mask_lo & (w1 & 0x3f3fu)) | (~mask_lo & (((w2 >> 4) & 0x0f0fu) | ((w1 & 0xc0c0u) >> 2))))
    };
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;

    float sd = 0.0f;
    float sm = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4*i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4*i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = ggml_cuda_dp4a(v0i, u[2*i+0], ggml_cuda_dp4a(v1i, u[2*i+1], 0));
        const float d8 = __low2float(ds8[i]);
        sd = mmvq_fma_rn(d8, (float) (dot1 * sc[i]), sd);
        sm = mmvq_fma_rn(d8, (float) (dot2[i] * m[i]), sm);
    }
    const float2 dm = __half22float2(dm5);
    return acc + mmvq_fma_rn(dm.x, sd, -(dm.y * sm));
}

// Q6_K regs accumulator with precomputed -32*u dot (bit-identical to vec_dot_q6_K_q8_1).
static __device__ __forceinline__ float vec_dot_q6_K_q8_1_regs_acc_n32(
    const float acc, const int vl, const int vh, const int sc0, const int sc1,
    const half d6, const int (&u)[QR6_K], const int (&n32)[QR6_K], const half2 (&ds8)[QR6_K]) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float sumf = 0.0f;
    const int sc[2] = {sc0, sc1};
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int vil = (vl >> (4*i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4*i)) << 4) & 0x30303030;
#if defined(GGML_USE_HIP)
        const int dot_q = ggml_cuda_dp4a(vil | vih, u[i], n32[i]);
#else
        (void) n32;
        const int vi = __vsubss4((vil | vih), 0x20202020);
        const int dot_q = ggml_cuda_dp4a(vi, u[i], 0);
#endif
        sumf = mmvq_fma_rn(__low2float(ds8[i]), (float) (dot_q * sc[i]), sumf);
    }
    return mmvq_fma_rn(__half2float(d6), sumf, acc);
}

template <int c_rows_per_block, bool has_fusion, int c_n_iter = 0>
static __device__ __forceinline__ void mul_mat_vec_q_moe_q5k_prefetch(
        const void * __restrict__ vx, const void * __restrict__ vgate,
        const bool use_gate, const block_q8_1 * __restrict__ y,
        const int kbx_offset, const uint32_t stride_row_x,
        const int blocks_per_row_x,
        float (&tmp)[c_rows_per_block], float (&tmp_gate)[c_rows_per_block]) {
    constexpr int qk  = ggml_cuda_type_traits<GGML_TYPE_Q5_K>::qk;
    constexpr int qi  = ggml_cuda_type_traits<GGML_TYPE_Q5_K>::qi;
    constexpr int vdr = VDR_Q5_K_Q8_1_MMVQ;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    constexpr int n_iter = c_n_iter > 0 ? c_n_iter :
        (c_rows_per_block * (has_fusion ? 2 : 1) <= 2 ? 4 : 2);

    const int iqs = vdr * (threadIdx.x % (qi/vdr));
    const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
    const int q5_byte = 16*bq8_offset + 4*((iqs/2) % 4);
    const int q8_word = (iqs/2) % 4;
    const bool load_gate = has_fusion && use_gate;
    const block_q5_K * x = (const block_q5_K *) vx + kbx_offset;
    const block_q5_K * g = load_gate
        ? (const block_q5_K *) vgate + kbx_offset : x;

    for (int kbx0 = threadIdx.x / (qi/vdr); kbx0 < blocks_per_row_x;
         kbx0 += n_iter*blocks_per_iter) {
        int      vlx[n_iter][c_rows_per_block][2];
        int      vhx[n_iter][c_rows_per_block][2];
        uint32_t sx[n_iter][c_rows_per_block][3];
        half2    dx[n_iter][c_rows_per_block];
        int      vlg[n_iter][c_rows_per_block][2];
        int      vhg[n_iter][c_rows_per_block][2];
        uint32_t sg[n_iter][c_rows_per_block][3];
        half2    dg[n_iter][c_rows_per_block];
        int      yq[n_iter][2*QR5_K];
        half2    yds[n_iter][QR5_K];

#pragma unroll
        for (int it = 0; it < n_iter; ++it) {
            const int kbx = kbx0 + it*blocks_per_iter;
            if (kbx < blocks_per_row_x) {
                const block_q8_1 * by = y + kbx*(qk/QK8_1) + bq8_offset;
#pragma unroll
                for (int i = 0; i < QR5_K; ++i) {
                    yds[it][i] = by[i].ds;
                    const int * q8 = (const int *) by[i].qs + q8_word;
                    yq[it][2*i + 0] = q8[0];
                    yq[it][2*i + 1] = q8[4];
                }
#pragma unroll
                for (int r = 0; r < c_rows_per_block; ++r) {
                    const block_q5_K * bx = x + r*stride_row_x + kbx;
                    const int * ql = (const int *) (bx->qs + q5_byte);
                    const int * qh = (const int *) (bx->qh + 4*q8_word);
                    const uint4 hdr = *reinterpret_cast<const uint4 *>(bx);
                    vlx[it][r][0] = ql[0];
                    vlx[it][r][1] = ql[4];
                    vhx[it][r][0] = qh[0] >> bq8_offset;
                    vhx[it][r][1] = qh[4] >> bq8_offset;
                    sx[it][r][0] = hdr.y;
                    sx[it][r][1] = hdr.z;
                    sx[it][r][2] = hdr.w;
                    dx[it][r] = mmvq_u32_to_half2(hdr.x);
                    if (load_gate) {
                        const block_q5_K * bg = g + r*stride_row_x + kbx;
                        const int * gl = (const int *) (bg->qs + q5_byte);
                        const int * gh = (const int *) (bg->qh + 4*q8_word);
                        const uint4 ghdr = *reinterpret_cast<const uint4 *>(bg);
                        vlg[it][r][0] = gl[0];
                        vlg[it][r][1] = gl[4];
                        vhg[it][r][0] = gh[0] >> bq8_offset;
                        vhg[it][r][1] = gh[4] >> bq8_offset;
                        sg[it][r][0] = ghdr.y;
                        sg[it][r][1] = ghdr.z;
                        sg[it][r][2] = ghdr.w;
                        dg[it][r] = mmvq_u32_to_half2(ghdr.x);
                    }
                }
            }
        }

#pragma unroll
        for (int it = 0; it < n_iter; ++it) {
            const int kbx = kbx0 + it*blocks_per_iter;
            if (kbx < blocks_per_row_x) {
                int dot2[QR5_K];
#pragma unroll
                for (int i = 0; i < QR5_K; ++i) {
                    dot2[i] = ggml_cuda_dp4a(0x01010101, yq[it][2*i+0], ggml_cuda_dp4a(0x01010101, yq[it][2*i+1], 0));
                }
#pragma unroll
                for (int r = 0; r < c_rows_per_block; ++r) {
                    tmp[r] = vec_dot_q5_K_q8_1_regs_acc_dot2(
                        tmp[r], vlx[it][r], vhx[it][r], sx[it][r], dx[it][r], yq[it], dot2, yds[it], bq8_offset);
                    if (load_gate) {
                        tmp_gate[r] = vec_dot_q5_K_q8_1_regs_acc_dot2(
                            tmp_gate[r], vlg[it][r], vhg[it][r], sg[it][r], dg[it][r], yq[it], dot2, yds[it], bq8_offset);
                    }
                }
            }
        }
    }
}

template <int c_rows_per_block, bool has_fusion, int c_n_iter = 2>
static __device__ __forceinline__ void mul_mat_vec_q_moe_q6k_prefetch(
        const void * __restrict__ vx, const void * __restrict__ vgate,
        const bool use_gate, const block_q8_1 * __restrict__ y,
        const int kbx_offset, const uint32_t stride_row_x,
        const int blocks_per_row_x,
        float (&tmp)[c_rows_per_block], float (&tmp_gate)[c_rows_per_block]) {
    constexpr int qk  = ggml_cuda_type_traits<GGML_TYPE_Q6_K>::qk;
    constexpr int qi  = ggml_cuda_type_traits<GGML_TYPE_Q6_K>::qi;
    constexpr int vdr = VDR_Q6_K_Q8_1_MMVQ;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    constexpr int n_iter = c_n_iter;

    const int iqs = threadIdx.x;
    const int bq8_offset   = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
    const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
    const int vh_shift     = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));
    const int qh_idx       = (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4);
    const int qs_idx       = iqs % QI8_1;
    const bool load_gate   = has_fusion && use_gate;
    const block_q6_K * x   = (const block_q6_K *) vx + kbx_offset;
    const block_q6_K * g   = load_gate ? (const block_q6_K *) vgate + kbx_offset : x;

    for (int kbx0 = 0; kbx0 < blocks_per_row_x; kbx0 += n_iter*blocks_per_iter) {
        int   vlx[n_iter][c_rows_per_block];
        int   vhx[n_iter][c_rows_per_block];
        int   sc0x[n_iter][c_rows_per_block];
        int   sc1x[n_iter][c_rows_per_block];
        half  dx[n_iter][c_rows_per_block];
        int   vlg[n_iter][c_rows_per_block];
        int   vhg[n_iter][c_rows_per_block];
        int   sc0g[n_iter][c_rows_per_block];
        int   sc1g[n_iter][c_rows_per_block];
        half  dg[n_iter][c_rows_per_block];
        int   yq[n_iter][QR6_K];
        half2 yds[n_iter][QR6_K];

#pragma unroll
        for (int it = 0; it < n_iter; ++it) {
            const int kbx = kbx0 + it*blocks_per_iter;
            if (kbx < blocks_per_row_x) {
                const block_q8_1 * by = y + kbx*(qk/QK8_1) + bq8_offset;
#pragma unroll
                for (int i = 0; i < QR6_K; ++i) {
                    yq[it][i]  = get_int_b4(by[2*i].qs, qs_idx);
                    yds[it][i] = by[2*i].ds;
                }
#pragma unroll
                for (int r = 0; r < c_rows_per_block; ++r) {
                    const block_q6_K * bx = x + r*stride_row_x + kbx;
                    vlx[it][r]  = get_int_b2(bx->ql, iqs);
                    vhx[it][r]  = get_int_b2(bx->qh, qh_idx) >> vh_shift;
                    sc0x[it][r] = bx->scales[scale_offset + 0];
                    sc1x[it][r] = bx->scales[scale_offset + 4];
                    dx[it][r]   = bx->d;
                    if (load_gate) {
                        const block_q6_K * bg = g + r*stride_row_x + kbx;
                        vlg[it][r]  = get_int_b2(bg->ql, iqs);
                        vhg[it][r]  = get_int_b2(bg->qh, qh_idx) >> vh_shift;
                        sc0g[it][r] = bg->scales[scale_offset + 0];
                        sc1g[it][r] = bg->scales[scale_offset + 4];
                        dg[it][r]   = bg->d;
                    }
                }
            }
        }

#pragma unroll
        for (int it = 0; it < n_iter; ++it) {
            const int kbx = kbx0 + it*blocks_per_iter;
            if (kbx < blocks_per_row_x) {
                int n32[QR6_K];
#pragma unroll
                for (int i = 0; i < QR6_K; ++i) {
#if defined(GGML_USE_HIP)
                    n32[i] = ggml_cuda_dp4a((int) 0xE0E0E0E0u, yq[it][i], 0);
#else
                    n32[i] = 0;
#endif
                }
#pragma unroll
                for (int r = 0; r < c_rows_per_block; ++r) {
                    tmp[r] = vec_dot_q6_K_q8_1_regs_acc_n32(
                        tmp[r], vlx[it][r], vhx[it][r], sc0x[it][r], sc1x[it][r], dx[it][r], yq[it], n32, yds[it]);
                    if (load_gate) {
                        tmp_gate[r] = vec_dot_q6_K_q8_1_regs_acc_n32(
                            tmp_gate[r], vlg[it][r], vhg[it][r], sc0g[it][r], sc1g[it][r], dg[it][r], yq[it], n32, yds[it]);
                    }
                }
            }
        }
    }
}

// Dense q4 verification applies one weight row to four token activations.
// Decode the ROCmFP4 payload once and retain one independent integer
// accumulator per token.  Each token keeps the original DP4A and floating
// multiplication order, so this removes duplicate weight/codebook work
// without changing its result.
static __device__ __forceinline__ float4 vec_dot_rocmfp4_fast_q8_1_x4(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ bq8_0,
        const block_q8_1 * __restrict__ bq8_1,
        const block_q8_1 * __restrict__ bq8_2,
        const block_q8_1 * __restrict__ bq8_3,
        const int & kbx, const int & iqs) {
    const block_rocmfp4_fast * bq4 =
        (const block_rocmfp4_fast *) vbq + kbx;
    const int * q80 = (const int *) bq8_0->qs + iqs;
    const int * q81 = (const int *) bq8_1->qs + iqs;
    const int * q82 = (const int *) bq8_2->qs + iqs;
    const int * q83 = (const int *) bq8_3->qs + iqs;

    int sumi0 = 0;
    int sumi1 = 0;
    int sumi2 = 0;
    int sumi3 = 0;
#pragma unroll
    for (int l = 0; l < VDR_ROCMFP4_FAST_Q8_1_MMVQ; ++l) {
        const int aux_q4 = rocmfp4_get_qs_i32(bq4->qs, iqs + l);
        const int2 v =
            rocmfp4_get_int_from_codebook_16(aux_q4, kvalues_rocmfp4);
        sumi0 = ggml_cuda_dp4a(v.x, q80[l + 0], sumi0);
        sumi0 = ggml_cuda_dp4a(v.y, q80[l + 4], sumi0);
        sumi1 = ggml_cuda_dp4a(v.x, q81[l + 0], sumi1);
        sumi1 = ggml_cuda_dp4a(v.y, q81[l + 4], sumi1);
        sumi2 = ggml_cuda_dp4a(v.x, q82[l + 0], sumi2);
        sumi2 = ggml_cuda_dp4a(v.y, q82[l + 4], sumi2);
        sumi3 = ggml_cuda_dp4a(v.x, q83[l + 0], sumi3);
        sumi3 = ggml_cuda_dp4a(v.y, q83[l + 4], sumi3);
    }

    const float d = rocmfp4_ue4m3_to_fp32_half_finite(bq4->e);
    return make_float4(
        __low2float(bq8_0->ds) * d * sumi0,
        __low2float(bq8_1->ds) * d * sumi1,
        __low2float(bq8_2->ds) * d * sumi2,
        __low2float(bq8_3->ds) * d * sumi3);
}

static __device__ __forceinline__ float vec_dot_iq4_nl_q8_1_hip(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_iq4_nl * bq4 = (const block_iq4_nl *) vbq + kbx;
    int2 q8_lo, q8_hi;
    memcpy(&q8_lo, bq8_1->qs + 4 * iqs,      sizeof(int2));
    memcpy(&q8_hi, bq8_1->qs + 4 * iqs + 16, sizeof(int2));
    const int aux0 = get_int_b2_nt(bq4->qs, iqs + 0);
    const int aux1 = get_int_b2_nt(bq4->qs, iqs + 1);
    const int2 v0 = ggml_cuda_iq4_nl_decode_16((uint32_t) aux0);
    const int2 v1 = ggml_cuda_iq4_nl_decode_16((uint32_t) aux1);
    int sumi = 0;
    sumi = ggml_cuda_dp4a(v0.x, q8_lo.x, sumi);
    sumi = ggml_cuda_dp4a(v0.y, q8_hi.x, sumi);
    sumi = ggml_cuda_dp4a(v1.x, q8_lo.y, sumi);
    sumi = ggml_cuda_dp4a(v1.y, q8_hi.y, sumi);
#if defined(GGML_USE_HIP)
    const float d_w = __half2float(__builtin_bit_cast(half, __builtin_nontemporal_load((const uint16_t *) &bq4->d)));
    const float d = d_w * __low2float(bq8_1->ds);
#else
    const float d = __half2float(bq4->d) * __low2float(bq8_1->ds);
#endif
    return d * sumi;
}

template <int c_rows_per_block, bool has_fusion>
static __device__ __forceinline__ void mul_mat_vec_q_moe_iq4nl_cached_prefetch(
        const void * __restrict__ vx, const void * __restrict__ vgate,
        const bool use_gate, const block_q8_1 * __restrict__ y,
        const int kbx_offset, const uint32_t stride_row_x,
        const int blocks_per_row_x,
        float (&tmp)[c_rows_per_block], float (&tmp_gate)[c_rows_per_block],
        const int valid_rows = c_rows_per_block) {
    constexpr int qk  = ggml_cuda_type_traits<GGML_TYPE_IQ4_NL>::qk;
    constexpr int qi  = ggml_cuda_type_traits<GGML_TYPE_IQ4_NL>::qi;
    constexpr int vdr = VDR_IQ4_NL_Q8_1_MMVQ;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    constexpr int n_iter = (c_rows_per_block == 1 && !has_fusion) ? 3 : 2;

    const int iqs = vdr * (threadIdx.x % (qi/vdr));
    const bool load_gate = has_fusion && use_gate;
    const block_iq4_nl * x = (const block_iq4_nl *) vx + kbx_offset;
    const block_iq4_nl * g = load_gate ? (const block_iq4_nl *) vgate + kbx_offset : x;
    if constexpr (!has_fusion) {
        GGML_UNUSED(g);
    }

    for (int kbx0 = threadIdx.x / (qi/vdr); kbx0 < blocks_per_row_x;
         kbx0 += n_iter*blocks_per_iter) {
        int4  vx4[n_iter][c_rows_per_block];
        float dx[n_iter][c_rows_per_block];
        int4  vg4[has_fusion ? n_iter : 1][has_fusion ? c_rows_per_block : 1];
        float dg[has_fusion ? n_iter : 1][has_fusion ? c_rows_per_block : 1];
        if constexpr (!has_fusion) {
            GGML_UNUSED_VARS(vg4, dg);
        }
        int2  yq_lo[n_iter], yq_hi[n_iter];
        float yd[n_iter];

#pragma unroll
        for (int it = 0; it < n_iter; ++it) {
            const int kbx = kbx0 + it*blocks_per_iter;
            if (kbx < blocks_per_row_x) {
                const block_q8_1 * by = y + kbx*(qk/QK8_1);
                memcpy(&yq_lo[it], by->qs + 4*iqs,      sizeof(int2));
                memcpy(&yq_hi[it], by->qs + 4*iqs + 16, sizeof(int2));
                yd[it] = __low2float(by->ds);
#pragma unroll
                for (int r = 0; r < c_rows_per_block; ++r) {
                    const uint32_t r_off = (r < valid_rows) ? (uint32_t) r * stride_row_x : 0u;
                    const block_iq4_nl * bx = x + r_off + kbx;
                    const int2 d0 = ggml_cuda_iq4_nl_decode_16((uint32_t) get_int_b2(bx->qs, iqs + 0));
                    const int2 d1 = ggml_cuda_iq4_nl_decode_16((uint32_t) get_int_b2(bx->qs, iqs + 1));
                    vx4[it][r] = make_int4(d0.x, d0.y, d1.x, d1.y);
                    dx[it][r] = __half2float(bx->d);
                    if constexpr (has_fusion) {
                        if (load_gate) {
                            const block_iq4_nl * bg = g + r_off + kbx;
                            const int2 g0 = ggml_cuda_iq4_nl_decode_16((uint32_t) get_int_b2(bg->qs, iqs + 0));
                            const int2 g1 = ggml_cuda_iq4_nl_decode_16((uint32_t) get_int_b2(bg->qs, iqs + 1));
                            vg4[it][r] = make_int4(g0.x, g0.y, g1.x, g1.y);
                            dg[it][r] = __half2float(bg->d);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int it = 0; it < n_iter; ++it) {
            const int kbx = kbx0 + it*blocks_per_iter;
            if (kbx < blocks_per_row_x) {
#pragma unroll
                for (int r = 0; r < c_rows_per_block; ++r) {
                    int sumi = ggml_cuda_dp4a(vx4[it][r].x, yq_lo[it].x, 0);
                    sumi = ggml_cuda_dp4a(vx4[it][r].y, yq_hi[it].x, sumi);
                    sumi = ggml_cuda_dp4a(vx4[it][r].z, yq_lo[it].y, sumi);
                    sumi = ggml_cuda_dp4a(vx4[it][r].w, yq_hi[it].y, sumi);
                    tmp[r] += (dx[it][r] * yd[it]) * sumi;
                    if constexpr (has_fusion) {
                        if (load_gate) {
                            int sumg = ggml_cuda_dp4a(vg4[it][r].x, yq_lo[it].x, 0);
                            sumg = ggml_cuda_dp4a(vg4[it][r].y, yq_hi[it].x, sumg);
                            sumg = ggml_cuda_dp4a(vg4[it][r].z, yq_lo[it].y, sumg);
                            sumg = ggml_cuda_dp4a(vg4[it][r].w, yq_hi[it].y, sumg);
                            tmp_gate[r] += (dg[it][r] * yd[it]) * sumg;
                        }
                    }
                }
            }
        }
    }
}

static __device__ __forceinline__ float vec_dot_q8_0_q8_1_hip(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;
    int2 v;
    memcpy(&v, bq8_0->qs + 4 * iqs, sizeof(v));
    int2 u;
    memcpy(&u, (const int *) bq8_1->qs + iqs, sizeof(u));
    int sumi = ggml_cuda_dp4a(v.x, u.x, 0);
    sumi = ggml_cuda_dp4a(v.y, u.y, sumi);
    return __half2float(bq8_0->d) * __half2float(__low2half(bq8_1->ds)) * ((float) sumi);
}

template <ggml_type type, bool c_fp3_packed24>
static __device__ __forceinline__ float vec_dot_q_mmvq(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ bq8_1,
        const int & kbx, const int & iqs) {
    static_assert(!c_fp3_packed24 || type == GGML_TYPE_Q3_0_ROCMFPX,
                  "packed FP3 dispatch requires the ROCmFP3 type");
    if constexpr (c_fp3_packed24) {
        return vec_dot_rocmfpx_fp3_q8_1_packed24(
            vbq, bq8_1, kbx, iqs);
    } else if constexpr (type == GGML_TYPE_IQ4_NL) {
        return vec_dot_iq4_nl_q8_1_hip(vbq, bq8_1, kbx, iqs);
#if defined(GGML_USE_HIP)
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        return vec_dot_q8_0_q8_1_hip(vbq, bq8_1, kbx, iqs);
#endif
    } else {
        constexpr vec_dot_q_cuda_t vec_dot_q_cuda =
            get_vec_dot_q_cuda(type);
        return vec_dot_q_cuda(vbq, bq8_1, kbx, iqs);
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA2) || defined(RDNA3_5)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_MXFP8: return 0;
        case GGML_TYPE_Q3_1_ROCMFP3_MIX: return 0;
        case GGML_TYPE_Q2_1_ROCMFP2_MIX: return 0;
        case GGML_TYPE_LUCE_LUTVQ: return 0;
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_MXFP8: return 0;
        case GGML_TYPE_Q3_1_ROCMFP3_MIX: return 0;
        case GGML_TYPE_Q2_1_ROCMFP2_MIX: return 0;
        case GGML_TYPE_LUCE_LUTVQ: return 0;
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_MXFP8: return 0;
        case GGML_TYPE_Q3_1_ROCMFP3_MIX: return 0;
        case GGML_TYPE_Q2_1_ROCMFP2_MIX: return 0;
        case GGML_TYPE_LUCE_LUTVQ: return 0;
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        case GGML_TYPE_MXFP8: return 0;
        case GGML_TYPE_Q3_1_ROCMFP3_MIX: return 0;  // no MMVQ; dequant->cuBLAS
        case GGML_TYPE_Q2_1_ROCMFP2_MIX: return 0;  // no MMVQ; dequant->cuBLAS
        case GGML_TYPE_LUCE_LUTVQ: return 0;  // no generic MMVQ; uses dedicated lutvq.cu kernel
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_MXFP8: return 0;
        case GGML_TYPE_Q3_1_ROCMFP3_MIX: return 0;  // no MMVQ; dequant->cuBLAS
        case GGML_TYPE_Q2_1_ROCMFP2_MIX: return 0;  // no MMVQ; dequant->cuBLAS
        case GGML_TYPE_LUCE_LUTVQ: return 0;  // no generic MMVQ; uses dedicated lutvq.cu kernel
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_MXFP8: return 0;
        case GGML_TYPE_Q3_1_ROCMFP3_MIX: return 0;  // no MMVQ; dequant->cuBLAS
        case GGML_TYPE_Q2_1_ROCMFP2_MIX: return 0;  // no MMVQ; dequant->cuBLAS
        case GGML_TYPE_LUCE_LUTVQ: return 0;  // no generic MMVQ; uses dedicated lutvq.cu kernel
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 8;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        case GGML_TYPE_MXFP8: return 0;
        case GGML_TYPE_Q3_1_ROCMFP3_MIX: return 0;  // no MMVQ; dequant->cuBLAS
        case GGML_TYPE_Q2_1_ROCMFP2_MIX: return 0;  // no MMVQ; dequant->cuBLAS
        case GGML_TYPE_LUCE_LUTVQ: return 0;  // no generic MMVQ; uses dedicated lutvq.cu kernel
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

#define MMID_GROUPED_MAX_PAIRS 256
#define MMID_GROUPED_DEFAULT_TPG 2
#define MMID_GROUPED_FP3_TPG     4
#define MMID_META_NG 0
#define MMID_META_GE 1
#define MMID_META_GS (MMID_META_GE + MMID_GROUPED_MAX_PAIRS)
#define MMID_META_PT (MMID_META_GS + MMID_GROUPED_MAX_PAIRS + 1)
#define MMID_META_PS (MMID_META_PT + MMID_GROUPED_MAX_PAIRS)
#define MMID_META_INTS (MMID_META_PS + MMID_GROUPED_MAX_PAIRS)

// [TAG_MMID_ADAPTIVE_K] per-token expert budget. The graph builder tags the
// mmid ids tensor via ->extra with this struct; the prep kernel then drops
// low-mass slots (cumulative router weight >= tau keeps), sentinels their ids
// to -1 and renormalizes the kept weights in place. Idempotent across the
// gate/up/down calls of one layer (-1 markers). Requires the grouped path for
// every routed expert type (LUCE_MMID_GROUPED=1, LUCE_MMID_GROUPED_TYPES=7).
struct mmid_gate_extra {
    uint32_t magic;      // 0x4D474154 "MGAT"
    float tau;
    const ggml_tensor * weights;  // [n_used, n_tok] f32, combine weights
};
#define MMID_GATE_MAGIC 0x4D474154u

// The memo entry kind of a cached expert grouping (q8_1 entries use a type or -1).
#define MMID_PREP_MEMO_KIND (-2)

// Host policy / env-flag helpers (defined once in mmvq.cu so env vars are read once per process).
bool ggml_cuda_mmvq_env_flag(const char * name, bool default_value = false);
bool ggml_cuda_mmvq_moe_align_shared_ids();
bool ggml_cuda_mmvq_moe_kernel_enabled();
int  ggml_cuda_mmvq_mmid_max_batch_arch(ggml_type type, int cc);
bool ggml_cuda_mmvq_mmid_invariant_tokenwise(ggml_type type, int cc, int64_t ncols);
int  ggml_cuda_mmvq_invariant_rows(int64_t nrows_x, mmvq_parameter_table_id table_id);
int  ggml_cuda_mmvq_invariant_lds_blocks(int nsm);
int  ggml_cuda_mmvq_invariant_lds_waves(int64_t nrows_x, int rpb, mmvq_parameter_table_id table_id, int warp_size);
bool ggml_cuda_mmvq_rocmfp3_packed24_enabled();
bool ggml_cuda_mmvq_rocmfp4_x4_enabled();
bool ggml_cuda_mmvq_rocmfp4_q5_x4_plus1_enabled();
bool ggml_cuda_mmvq_moe_fp2_prefetch_on(int cc);
bool ggml_cuda_mmvq_moe_fp2_packed32_grouped_enabled();
bool ggml_cuda_mmvq_moe_fp3_packed24_grouped_enabled();
bool ggml_cuda_mmvq_tokenwise_mmid_enabled();
bool ggml_cuda_mmvq_tokenwise_mm_enabled();
bool ggml_cuda_mmvq_rdna4_moe_enabled();
bool ggml_cuda_mmvq_q8_0_rdna4_enabled();
bool ggml_cuda_mmvq_moe_fp3_packed24_runtime_disabled();

struct ggml_cuda_mmvq_moe_launch_opts {
    bool sparse_warp_blocks;
    bool compact_masked_ids;
    int  configured_rows_per_block;
    bool q2_warp_groups;
    bool q4_warp_groups;
    int  fp3_packed24_setting;
    bool fp2_packed32;
};
ggml_cuda_mmvq_moe_launch_opts ggml_cuda_mmvq_parse_moe_launch_opts();

// Externally linked per-specialization cache accessors (reference only
// external-linkage helpers so ODR is satisfied across translation units).
template <ggml_type type>
inline bool ggml_cuda_mmvq_rdna4_moe_enabled_cached() {
    static const bool enabled = ggml_cuda_mmvq_rdna4_moe_enabled();
    return enabled;
}

template <ggml_type type>
inline const ggml_cuda_mmvq_moe_launch_opts & ggml_cuda_mmvq_moe_launch_opts_cached() {
    static const ggml_cuda_mmvq_moe_launch_opts opts = ggml_cuda_mmvq_parse_moe_launch_opts();
    return opts;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
    if constexpr (type == GGML_TYPE_LUCE_LUTVQ ||
                  type == GGML_TYPE_Q2_1_ROCMFP2_MIX ||
                  type == GGML_TYPE_Q3_1_ROCMFP3_MIX ||
                  type == GGML_TYPE_MXFP8) {
        return 0;
    }
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_MOE_BATCH_SIZE;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    // Mirror the host-side extension: full-cap types compile the MoE kernel
    // for up to MMVQ_MAX_MOE_BATCH_SIZE tokens (launch_bounds); the host
    // router decides at runtime whether to use the extended range.
    return get_mmvq_mmid_max_batch_turing_plus(type) >= MMVQ_MAX_BATCH_SIZE
        ? MMVQ_MAX_MOE_BATCH_SIZE
        : get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id) {
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 8;
                case GGML_TYPE_IQ4_XS:
                    // gfx1201 decode peaks at 6-7 waves; prefer the smaller
                    // block after an end-to-end 4/5/6/7/8-wave sweep.
                    return 6;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    return 1;
}

static constexpr __host__ __device__ int calc_rows_per_block(int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return small_k ? nwarps : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

static bool is_gfx1151(const int cc) {
    return cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151;
}

#define MMVQ_INVARIANT_LDS_CHUNK 128
#define MMVQ_INVARIANT_LDS_DEFAULT 16
#define MMVQ_INVARIANT_LDS_MAX_BYTES 65536
#define MMVQ_INVARIANT_LDS_PERSIST_MAX_ROWS 32768
// Blocks per column staged at a time: MMVQ_INVARIANT_LDS_CHUNK, halved where that many blocks of every column would
// not fit the block's LDS (above fourteen columns). Either way a multiple of every type's blocks_per_iter, so each
// lane's K walk is the one-column kernel's.
static constexpr __host__ __device__ int mmvq_invariant_lds_chunk(int ncols_dst) {
    return ncols_dst*MMVQ_INVARIANT_LDS_CHUNK*(int) sizeof(block_q8_1) <= MMVQ_INVARIANT_LDS_MAX_BYTES
        ? MMVQ_INVARIANT_LDS_CHUNK : MMVQ_INVARIANT_LDS_CHUNK/2;
}
static_assert(MMVQ_INVARIANT_MAX_BATCH_SIZE*mmvq_invariant_lds_chunk(MMVQ_INVARIANT_MAX_BATCH_SIZE)*
              (int) sizeof(block_q8_1) <= MMVQ_INVARIANT_LDS_MAX_BYTES, "the widest staged chunk fits the LDS");
// Whole-K staging: the T columns' blocks fit the block's LDS, so a block stages them once and its waves
// take weight-row groups from a block-local counter. Up to MMVQ_INVARIANT_LDS_PERSIST_MAX_ROWS rows the
// launch is LUCE_MMVQ_INVARIANT_LDS_BLOCKS persistent blocks (default two per multiprocessor, 40 on gfx1151; the 2560-12288-row trunk
// projections gain 5-10% over a block per 16 row groups), above it a block per 16 row groups (the 248320-row
// lm head loses 4% to the per-group dispensing). Otherwise the activation is staged MMVQ_INVARIANT_LDS_CHUNK
// blocks per column at a time and every wave handles one row group.
static constexpr __host__ __device__ bool mmvq_invariant_lds_whole(int ncols_dst, int blocks_per_row) {
    return ncols_dst*blocks_per_row*(int) sizeof(block_q8_1) <= MMVQ_INVARIANT_LDS_MAX_BYTES;
}

static constexpr int mmvq_invariant_lds_fit(int waves, int rpb, int nwarps, int64_t nrows_x, int warp_size) {
    return (waves == 4 || waves == 8 || waves == 16 || waves == 32) && waves*warp_size <= 1024 &&
           !(rpb == 1 && waves != 8) && !(rpb == 4 && waves != 16) && nwarps == 1 && nrows_x % (rpb*waves) == 0
        ? waves : 0;
}
static_assert(mmvq_invariant_lds_fit(32, 2, 1, 4096, 32) == 32 && mmvq_invariant_lds_fit(32, 2, 1, 4096, 64) == 0 &&
              mmvq_invariant_lds_fit(16, 4, 1, 4096, 64) == 16, "a block holds at most 1024 threads");

#define ROCMFP4_REUSE_MAX_COLS 16
template <int ncols>
static __device__ __forceinline__ void vec_dot_rocmfp4_fast_q8_1_ncols(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y,
        const uint32_t stride_col_y, const int kby, const int kbx, const int iqs,
        float (&result)[ncols]) {
    static_assert(ncols >= 2 && ncols <= ROCMFP4_REUSE_MAX_COLS,
                  "weight reuse covers two to sixteen dense columns");
    const block_rocmfp4_fast * bq4 = (const block_rocmfp4_fast *) vbq + kbx;

    int2 weights[VDR_ROCMFP4_FAST_Q8_1_MMVQ];
#pragma unroll
    for (int l = 0; l < VDR_ROCMFP4_FAST_Q8_1_MMVQ; ++l) {
        const int packed = rocmfp4_get_qs_i32(bq4->qs, iqs + l);
        weights[l] = rocmfp4_get_int_from_codebook_16(packed, kvalues_rocmfp4);
    }

    const float weight_scale = rocmfp4_ue4m3_to_fp32_half_finite(bq4->e);
    int sums[ncols] = {};
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        const block_q8_1 * bq8 = &y[j*stride_col_y + kby];
        const int * q8 = (const int *) bq8->qs + iqs;
#pragma unroll
        for (int l = 0; l < VDR_ROCMFP4_FAST_Q8_1_MMVQ; ++l) {
            sums[j] = ggml_cuda_dp4a(weights[l].x, q8[l + 0], sums[j]);
            sums[j] = ggml_cuda_dp4a(weights[l].y, q8[l + 4], sums[j]);
        }
        result[j] = __low2float(bq8->ds) * weight_scale * sums[j];
    }
}

// __shfl_xor(v, off) in a wave32 without the LDS crossbar: off 16 is
// v_permlanex16 with identity selectors (lane n <- lane n^16), off < 16 is
// ROW_XMASK DPP (lane n <- lane n^off inside a row of 16), the exchanges
// gqh.cu verified on gfx1201. Needs a full EXEC mask.
template <int off>
static __device__ __forceinline__ int warp_shfl_xor_wave32(const int v) {
    static_assert(off > 0 && off <= 16, "a wave32 xor exchange");
#if defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))
    if constexpr (off == 16) {
        return __builtin_amdgcn_permlanex16(0, v, 0x76543210u, 0xfedcba98u, false, true);
    } else {
        return __builtin_amdgcn_update_dpp(0, v, 0x160 | off, 0xf, 0xf, false);
    }
#else
    return __shfl_xor_sync(0xffffffff, v, off, 32);
#endif // defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))
}

// warp_reduce_sum's xor butterfly on those exchanges: every lane adds the
// partner value __shfl_xor returns, so each level and the sum are
// bit-identical.
static __device__ __forceinline__ float warp_reduce_sum_wave32_dpp(float x) {
    x += __int_as_float(warp_shfl_xor_wave32<16>(__float_as_int(x)));
    x += __int_as_float(warp_shfl_xor_wave32< 8>(__float_as_int(x)));
    x += __int_as_float(warp_shfl_xor_wave32< 4>(__float_as_int(x)));
    x += __int_as_float(warp_shfl_xor_wave32< 2>(__float_as_int(x)));
    x += __int_as_float(warp_shfl_xor_wave32< 1>(__float_as_int(x)));
    return x;
}

// The shared-grid IQ types' lane dot from grid, their table in shared memory
// (uint2 IQ2_XXS entries, the level table with levels, or uint32 IQ3_XXS
// entries): the two factors d * sumi, or their product.
template <ggml_type type, bool levels>
static __device__ __forceinline__ void vec_dot_iq_shared_grid_parts(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs,
        const void * __restrict__ grid, float & d, int & sumi) {
    if constexpr (type == GGML_TYPE_IQ2_XXS) {
        vec_dot_iq2_xxs_q8_1_grid_parts<levels>(vbq, bq8_1, kbx, iqs, (const uint2 *) grid, d, sumi);
    } else {
        static_assert(type == GGML_TYPE_IQ3_XXS, "the shared-grid types are IQ2_XXS and IQ3_XXS");
        vec_dot_iq3_xxs_q8_1_grid_parts(vbq, bq8_1, kbx, iqs, (const uint32_t *) grid, d, sumi);
    }
}

template <ggml_type type, bool levels>
static __device__ __forceinline__ float vec_dot_iq_shared_grid(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs,
        const void * __restrict__ grid) {
    float d;
    int sumi;
    vec_dot_iq_shared_grid_parts<type, levels>(vbq, bq8_1, kbx, iqs, grid, d, sumi);
    return d * sumi;
}

// vec_dot_q8_0_q8_1 with the q8_1 block's ints (ds, then qs) taken from an LDS copy of the block: the same
// weight ints, the same activation ints and scales, the same vec_dot_q8_0_q8_1_impl chain.
static __device__ __forceinline__ float vec_dot_q8_0_q8_1_lds(
        const void * __restrict__ vbq, const int kbx, const int iqs, const int * ublk) {
    const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;
    int v[VDR_Q8_0_Q8_1_MMVQ];
    int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        v[i] = get_int_b2(bq8_0->qs, iqs + i);
        u[i] = ublk[1 + iqs + i];
    }
    const int ds_bits = ublk[0];
    half2 ds;
    memcpy(&ds, &ds_bits, sizeof(ds));
    return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, bq8_0->d, __low2half(ds));
}

// Copy blocks [c0, c0 + nbc) of every column of y into LDS, column after column (nbc*9 ints each); 16-byte
// vectors where both ends are aligned, ints otherwise.
template <int ncols>
static __device__ __forceinline__ void mmvq_stage_q8_1_cols(
        int * lds, const block_q8_1 * __restrict__ y, const uint32_t stride_col_y, const int c0, const int nbc,
        const int ltid, const int nthreads) {
    const int nints = nbc*(int) (sizeof(block_q8_1)/sizeof(int));
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        const int * src = (const int *) (y + j*stride_col_y + c0);
        int * dst = lds + j*nints;
        if ((((uintptr_t) src) & 15) == 0 && (((uintptr_t) dst) & 15) == 0) {
            const int nvec = nints/4;
            for (int e = ltid; e < nvec; e += nthreads) {
                ((int4 *) dst)[e] = ((const int4 *) src)[e];
            }
            for (int e = nvec*4 + ltid; e < nints; e += nthreads) {
                dst[e] = src[e];
            }
        } else {
            for (int e = ltid; e < nints; e += nthreads) {
                dst[e] = src[e];
            }
        }
    }
}

static bool mmvq_rocmfp3_fixed_k(const int cc, const int ncols_x) {
    return is_gfx1151(cc) && ncols_x == 2048;
}

static bool mmvq_rocmfp2_fixed_k(const int cc, const int ncols_x) {
    return is_gfx1151(cc) && (ncols_x == 4096 || ncols_x == 2048);
}

// MUL_MAT op_params[2] of a product flagged by ggml_backend_cuda_mul_mat_rdna4_rows ([1] is the whole-row lanes flag).
constexpr int     kMulMatRdna4RowsParam = 2;
constexpr int32_t kMulMatRdna4Rows      = 0x52345138;   // "R4Q8"

#if defined(GGML_USE_HIP)
#define MMVQ_Q8_RDNA4_MAX_COLS 8

struct mmvq_q8_twin_target {
    const void * x = nullptr;
    float * dst = nullptr;
    int block_start = 0;
    int nrows = 0;
    int stride_col_dst = 0;
};
struct mmvq_q8_twin {
    mmvq_q8_twin_target extra[3];
    int count = 0;
};

int ggml_cuda_mmvq_q8_rdna4_shape(int nb, int64_t rows, int kb_off);
void ggml_cuda_mul_mat_vec_q8_0_rdna4_launch(
        const void * vx, const void * vy, float * dst, const int ncols_dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y,
        const int stride_col_dst, const int nchannels_dst, const uint3 channel_ratio,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_dst, const uint3 sample_ratio,
        const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int kb_off, const void * vx_gate, const float glu_limit, const int glu_op,
        const mmvq_q8_twin & twin, cudaStream_t stream, const bool vy_is_f32 = false,
        const void * vx_bias = nullptr);
#endif // defined(GGML_USE_HIP)

template <ggml_type type>
static bool mmvq_moe_matches_single_column(const int cc, const int ncols_x, const int ncols_dst,
                                           const mmvq_parameter_table_id table_id) {
    if (ncols_dst > get_mmvq_mmid_max_batch(type, cc) ||
        calc_nwarps(type, 1, table_id) != 1 || calc_rows_per_block(1, table_id, false, 1) != 1) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q4_0_ROCMFP4_FAST: return !is_gfx1151(cc);
        case GGML_TYPE_Q3_0_ROCMFPX:      return !mmvq_rocmfp3_fixed_k(cc, ncols_x);
        case GGML_TYPE_Q2_0_ROCMFP2:      return !mmvq_rocmfp2_fixed_k(cc, ncols_x);
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ3_XXS:           return !GGML_CUDA_CC_IS_AMD(cc);
        default:                          return true;
    }
}

template <ggml_type type>
static bool mmvq_rdna4_moe_short_rows(const int cc, const int ncols_x, const mmvq_parameter_table_id table_id,
                                      const int warp_size) {
    if (!ggml_cuda_mmvq_rdna4_moe_enabled_cached<type>() || !GGML_CUDA_CC_IS_RDNA4(cc) || table_id != MMVQ_PARAMETERS_RDNA4 || warp_size != 32) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ4_NL:
            break;
        default:
            return false;
    }
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    const int nwarps = calc_nwarps(type, 1, table_id);
    return nwarps > 1 && ncols_x / qk < nwarps * (vdr * warp_size / qi);
}

template <ggml_type type>
static bool mmvq_gfx1151_q4k_moe(const int cc, const mmvq_parameter_table_id table_id, const int warp_size) {
    return type == GGML_TYPE_Q4_K && is_gfx1151(cc) && warp_size == 32 &&
           calc_nwarps(type, 1, table_id) == 1 && calc_rows_per_block(1, table_id, false, 1) == 1;
}

// Cross-TU entrypoints implemented in mmvq-moe-grouped.cu and template-instances/mmvq-instance-*.cu.
void ggml_cuda_mmid_group_prep(
        int32_t * ids, int32_t * meta,
        int n_slots, int n_tok, int ids_stride,
        float * gate_w, int gate_w_stride, float gate_tau,
        int prep_threads, cudaStream_t stream);

bool ggml_cuda_mul_mat_vec_q_grouped_dispatch(
        ggml_type type, const void * vx, const void * vy, const int32_t * meta,
        const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        int ncols_x, int nrows_x, int nchannels_y,
        int stride_row_x, int stride_col_y, int stride_col_dst,
        int stride_channel_x, int stride_channel_y, int stride_channel_dst,
        int max_groups, int ncols_dst, cudaStream_t stream);

template <ggml_type type>
void ggml_cuda_mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, const bool ids_tokenwise_samples = false,
        const int kb_off = 0, const bool rdna4_rows = false, const bool vy_is_f32 = false);

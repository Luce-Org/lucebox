#include "mmvq.cuh"
#include "quantize.cuh"
#include "qwen4exp-common.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static thread_local size_t g_mmvq_launch_count = 0;
static thread_local size_t g_mmvq_mmid_grouped_launch_count = 0;
static thread_local size_t g_mmvq_mmid_grouped_launch_count_on[GGML_CUDA_MAX_DEVICES] = {};

extern "C" size_t ggml_backend_cuda_get_mmvq_launch_count(void) {
    return g_mmvq_launch_count;
}

extern "C" size_t ggml_backend_cuda_get_mmvq_mmid_grouped_launch_count(void) {
    return g_mmvq_mmid_grouped_launch_count;
}

extern "C" size_t ggml_backend_cuda_get_mmvq_mmid_grouped_launch_count_on(int device) {
    return device >= 0 && device < GGML_CUDA_MAX_DEVICES ? g_mmvq_mmid_grouped_launch_count_on[device] : 0;
}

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
static __device__ __forceinline__ float vec_dot_q4_K_q8_1_regs_acc(
    const float acc, const int (&v)[2], const uint32_t (&sw)[3], const half2 dm4,
    const int (&u)[2*QR4_K], const half2 (&ds8)[QR4_K], const int bq8_offset) {
#pragma clang fp contract(off)
    uint16_t scales[6];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        scales[2*k + 0] = (uint16_t) (sw[k] & 0xFFFFu);
        scales[2*k + 1] = (uint16_t) (sw[k] >> 16);
    }
    uint16_t aux[2];
    const int j = bq8_offset/2;
    if (j < 2) {
        aux[0] = scales[j+0] & 0x3f3f;
        aux[1] = scales[j+2] & 0x3f3f;
    } else {
        aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j-0] & 0xc0c0) >> 2);
    }
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;

    float sd = 0.0f;
    float sm = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4*i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4*i)) & 0x0F0F0F0F;
        const int dot1 = ggml_cuda_dp4a(v1i, u[2*i+1], ggml_cuda_dp4a(v0i, u[2*i+0], 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2*i+1], ggml_cuda_dp4a(0x01010101, u[2*i+0], 0));
        const float d8 = __low2float(ds8[i]);
        sd = mmvq_fma_rn(d8, (float) (dot1 * sc[i]), sd);
        sm = mmvq_fma_rn(d8, (float) (dot2 * m[i]), sm);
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
template <int c_rows_per_block, bool has_fusion>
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
    constexpr int n_iter =
        c_rows_per_block * (has_fusion ? 2 : 1) <= 2 ? 5 : 2;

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
                    const uint32_t * s4 = (const uint32_t *) bx->scales;
                    qx[it][r][0] = q4[0];
                    qx[it][r][1] = q4[4];
                    sx[it][r][0] = s4[0];
                    sx[it][r][1] = s4[1];
                    sx[it][r][2] = s4[2];
                    dx[it][r] = bx->dm;
                    if (load_gate) {
                        const block_q4_K * bg = g + r*stride_row_x + kbx;
                        const int * g4 = (const int *) (bg->qs + q4_byte);
                        const uint32_t * t4 = (const uint32_t *) bg->scales;
                        qg[it][r][0] = g4[0];
                        qg[it][r][1] = g4[4];
                        sg[it][r][0] = t4[0];
                        sg[it][r][1] = t4[1];
                        sg[it][r][2] = t4[2];
                        dg[it][r] = bg->dm;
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
                    tmp[r] = vec_dot_q4_K_q8_1_regs_acc(
                        tmp[r], qx[it][r], sx[it][r], dx[it][r], yq[it], yds[it], bq8_offset);
                    if (load_gate) {
                        tmp_gate[r] = vec_dot_q4_K_q8_1_regs_acc(
                            tmp_gate[r], qg[it][r], sg[it][r], dg[it][r], yq[it], yds[it], bq8_offset);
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
        case GGML_TYPE_IQ4_NL:  return 7;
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
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}


// [TAG_MMID_GROUPED] grouped-expert MUL_MAT_ID for small speculative-verify
// batches (2..MMVQ_MAX_MOE_BATCH_SIZE tokens). Consecutive draft tokens route
// to heavily overlapping expert sets, but mul_mat_vec_q_moe reads each
// (token, slot) pair's expert weights independently. This path sorts the
// pairs by expert so that same-expert reads coalesce in cache, cutting expert
// weight traffic toward the union of routed experts. Bit-exact per
// (row, token) vs mul_mat_vec_q_moe (same vec_dot sequence and reduction).
// Model-agnostic: applies to any MoE with n_expert_used*n_tokens <= 256.
//   LUCE_MMID_GROUPED         1 = enable, 0 = disable
//                               (CUDA default on; HIP default off except
//                               Q5_1 on RDNA3.5, see mmid_grouped_selected)
//   LUCE_MMID_GROUPED_TYPES   bitmask, 1 = Q4_K, 2 = Q6_K,
//                               4 = Q4_0/Q8_0/Q5_K, 8 = ROCmFP2/ROCmFP3,
//                               16 = ROCmFP4-fast, 32 = ROCmFP3 only,
//                               64 = Q5_0 on sm_86 with batch/projection-shape guards.
//                               128 = Q4_1/Q5_1.
//                               Default 71; 7 disables Q5_0 while retaining
//                               the previously enabled formats.
//   LUCE_MMID_GROUPED_DEVICE  optional zero-based device index; unset/-1
//                               applies the path to every eligible device.
//                               Q6_K stays on its tuned MMQ route above 5
//                               tokens unless enabled. The ROCmFP formats are
//                               opt-in until qualified on each AMD target.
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

static bool mmid_grouped_env() {
    // Bit-exact and measured equal-or-faster on small MoE verify batches, so
    // enabled by default on CUDA; LUCE_MMID_GROUPED=0 is the kill switch.
    // HIP (RDNA3/RDNA4) stays opt-in and default-off, but for the formats
    // mmid_grouped_selected names. Generic quantized types
    // have correctness coverage on gfx1151; ROCmFP2/ROCmFP3 are separately
    // enabled by the type mask after platform-specific qualification.
    static const bool on = []() {
        const char * e = std::getenv("LUCE_MMID_GROUPED");
        if (e != nullptr) {
            return e[0] == '1' && e[1] == '\0';
        }
#ifdef GGML_USE_HIP
        return false;
#else
        return true;
#endif
    }();
    return on;
}

static bool mmvq_env_flag(const char * name, bool default_value = false) {
    const char * value = std::getenv(name);
    if (!value || !value[0]) return default_value;
    return std::strcmp(value, "0") != 0;
}

static bool mmid_grouped_type_ok(ggml_type type) {
    // bit0 = Q4_K, bit1 = Q6_K, bit2 = Q4_0/Q8_0/Q5_K,
    // bit3 = Q2_0_ROCMFP2/Q3_0_ROCMFPX, bit4 = ROCmFP4-fast,
    // bit5 = ROCmFP3 only, bit6 = Q5_0, bit7 = Q4_1/Q5_1 (not in the default mask).
    // Q5_0 has additional architecture, batch and projection-shape guards
    // below. LUCE_MMID_GROUPED_TYPES is an experimental override; 7 restores
    // the policy without Q5_0.
    static const int mask = []() {
        const char * e = std::getenv("LUCE_MMID_GROUPED_TYPES");
        if (e == nullptr || e[0] == '\0') {
            return 7 | 64;
        }
        return atoi(e);
    }();
    switch (type) {
        case GGML_TYPE_Q5_0:
            return (mask & 64) != 0;
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_1:
            return (mask & 128) != 0;
        case GGML_TYPE_Q4_K:
            return (mask & 1) != 0;
        case GGML_TYPE_Q6_K:
            return (mask & 2) != 0;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ4_NL:
            return (mask & 4) != 0;
        case GGML_TYPE_Q2_0_ROCMFP2:
            return (mask & 8) != 0;
        case GGML_TYPE_Q3_0_ROCMFPX:
            // Bit 8 preserves the original combined ROCmFP2/3 policy. Bit 32
            // allows gfx1151 profiles to select the independently qualified
            // ROCmFP3 path without also routing fused ROCmFP2 gate/up through
            // a schedule that is slower for that shape.
            return (mask & (8 | 32)) != 0;
        case GGML_TYPE_Q4_0_ROCMFP4_FAST:
            return (mask & 16) != 0;
        default:
            return false;
    }
}

// The memo entry kind of a cached expert grouping (q8_1 entries use a type or -1).
#define MMID_PREP_MEMO_KIND (-2)

static bool mmid_grouped_device_ok() {
    static const int selected = []() {
        const char * e = std::getenv("LUCE_MMID_GROUPED_DEVICE");
        return e == nullptr || e[0] == '\0' ? -1 : atoi(e);
    }();
    return selected < 0 || selected == ggml_cuda_get_device();
}

static bool mmid_grouped_arch_ok(int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING) ||
        GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
}

// Whether the grouped kernel serves this type on this device. With
// LUCE_MMID_GROUPED set, it decides for the types in LUCE_MMID_GROUPED_TYPES.
// Unset, CUDA groups those types and HIP only what was measured faster there:
// Q5_1 on RDNA3.5 (the gfx1151 expert owner of Qwen3.8-Flash-Next: its expert
// down projection 24% faster, split decode up to +3%, bit-exact). RDNA3.5 runs
// Q5_1 MMVQ with one warp per row, as the grouped kernel does, so batch-invariant
// verify still matches decode; RDNA3.0 uses more and is left out.
static bool mmid_grouped_selected(ggml_type type, int cc, int64_t ncols_dst = 0) {
    if (!mmid_grouped_arch_ok(cc) || !mmid_grouped_device_ok()) {
        return false;
    }
    static const bool env_set = std::getenv("LUCE_MMID_GROUPED") != nullptr;
    if (env_set) {
        return mmid_grouped_env() && mmid_grouped_type_ok(type);
    }
#ifdef GGML_USE_HIP
    const bool rdna4_wide_k = ncols_dst > MMVQ_MAX_BATCH_SIZE && GGML_CUDA_CC_IS_RDNA4(cc) &&
        (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K);
    return (type == GGML_TYPE_Q5_1 && GGML_CUDA_CC_IS_RDNA3_5(cc)) ||
           ((type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q8_0) &&
            (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc))) ||
           rdna4_wide_k;
#else
    GGML_UNUSED(ncols_dst);
    return mmid_grouped_type_ok(type);
#endif
}

bool ggml_cuda_mmvq_mmid_grouped_enabled(
        ggml_type type, int cc, int64_t ncols_dst, int64_t routed_pairs) {
    // This shape-independent predicate also vetoes graph fusion. Q5_0 is
    // selected only at the kernel call site below, after fusion is decided,
    // so adding its shape-specific path does not disable existing fusions.
    if (type == GGML_TYPE_Q5_0) {
        return false;
    }
    return ncols_dst >= 2 && ncols_dst <= MMVQ_MAX_MOE_BATCH_SIZE &&
        routed_pairs <= MMID_GROUPED_MAX_PAIRS && mmid_grouped_selected(type, cc, ncols_dst);
}

// Ordinary MMID admission, also used to select the invariant fallback below.
static int get_mmvq_mmid_max_batch_regular(ggml_type type, int cc) {
    // [TAG_MMID_GROUPED] the grouped kernel handles any supported type up to the
    // MoE batch ceiling; this also keeps CUDA graphs on for these batches.
    // RDNA3/RDNA4 (wave32) share the non-grouped kernel's wave-width warp_reduce.
    // IS_RDNA3/IS_RDNA4 are pure cc-range checks, safe above the IS_AMD guard below.
    // Only where the grouped kernel is switched on (CUDA's default, or
    // LUCE_MMID_GROUPED=1): HIP's default selection keeps the arch's ceiling,
    // since a batch the grouped path declines (more than MMID_GROUPED_MAX_PAIRS
    // routed pairs) falls back to the MoE kernel compiled for that ceiling.
    // Q5_0 support is shape-specific and must not raise the MMVQ batch ceiling
    // for the shapes that still use the legacy kernel.
    if (type != GGML_TYPE_Q5_0 &&
        ((mmid_grouped_env() && mmid_grouped_type_ok(type) && mmid_grouped_arch_ok(cc) && mmid_grouped_device_ok()) ||
         ((type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q8_0) && mmid_grouped_selected(type, cc)))) {
        return MMVQ_MAX_MOE_BATCH_SIZE;
    }
    // Dedicated multi-token MoE kernel: extend the MUL_MAT_ID ceiling to 16
    // tokens on NVIDIA Turing+ for types whose base ceiling is already the
    // maximum. Types with tuned lower ceilings (per PR 20905) keep them.
    static const bool moe_kernel_enabled =
        mmvq_env_flag("LUCE_CUDA_MMVQ_MOE_KERNEL", true);
    // NVIDIA: Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return moe_kernel_enabled ? MMVQ_MAX_MOE_BATCH_SIZE : MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            const int base = get_mmvq_mmid_max_batch_turing_plus(type);
            if (moe_kernel_enabled && base >= MMVQ_MAX_BATCH_SIZE) {
                return MMVQ_MAX_MOE_BATCH_SIZE;
            }
            return base;
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    const int limit = get_mmvq_mmid_max_batch_regular(type, cc);
    // The RDNA3 Q4_K/Q5_K/Q6_K ceiling is four, even though dense invariant
    // MMVQ admits eight. Verification must not fall through to MMQ (different
    // activation quantization). Wider invariant MMID uses the tokenwise kernel,
    // not the MoE kernel whose compiled launch_bounds still impose that ceiling.
    return limit > 0 && ggml_cuda_mmvq_batch_invariant() ? std::max(limit, MMVQ_MAX_BATCH_SIZE) : limit;
}

static bool mmid_invariant_tokenwise(ggml_type type, int cc, int64_t ncols) {
    if (!ggml_cuda_mmvq_batch_invariant() || ncols > MMVQ_MAX_BATCH_SIZE) return false;
    const int limit = get_mmvq_mmid_max_batch_regular(type, cc);
    return limit > 0 && ncols > limit;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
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

// Weight rows per wave on the batch-invariant Q8_0 multi-column launch. Override API, then
// LUCE_MMVQ_INVARIANT_ROWS (1 = one row per wave as before, 2 / 4), then the default of two; only
// where the device runs the single-column shape as one wave and the row count divides evenly.
// gfx1151, qwen4exp T=5 verify: one row per wave streams the five-column
// activation once per weight row and runs 1.45-1.8x off the single-column launch on the same bytes;
// two rows share those loads (-3.8 ms per T=5 call across the dense Q8_0 trunk, every shape at or
// below one row), four rows starve the 320-640-row projections and give the large ones nothing back.
static int mmvq_invariant_rows(int64_t nrows_x, mmvq_parameter_table_id table_id) {
    static const int env_rows = []() {
        const char * e = std::getenv("LUCE_MMVQ_INVARIANT_ROWS");
        return e ? std::atoi(e) : 0;
    }();
    int rows = ggml_cuda_mmvq_invariant_rows_override();
    if (rows == 0) rows = env_rows;
    if (rows == 0) rows = 2;
    if (rows != 2 && rows != 4) return 1;
    if (calc_nwarps(GGML_TYPE_Q8_0, 1, table_id) != 1 || nrows_x % rows != 0) return 1;
    return rows;
}

// LDS activation staging on the same launch: waves per block (0 = off). Override API, then
// LUCE_MMVQ_INVARIANT_LDS (0 = off, 4 / 8 / 16 / 32 waves), then the default. A block of that many waves
// (each with its `rpb` weight rows) copies the T columns' q8_1 blocks into LDS, MMVQ_INVARIANT_LDS_CHUNK
// blocks per column at a time, and every wave reads the activation from LDS instead of streaming it
// through L0/L1 once per weight row; the weight stream stays as it is. Compiled for rows 2 with 4 / 8 / 16 /
// 32 waves, rows 1 with 8 and rows 4 with 16; the row count must divide into whole blocks.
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
static int mmvq_invariant_lds_blocks(int nsm) {
    static const int env_blocks = []() {
        const char * e = std::getenv("LUCE_MMVQ_INVARIANT_LDS_BLOCKS");
        return e ? std::atoi(e) : 0;
    }();
    return env_blocks > 0 ? env_blocks : 2*nsm;
}
// The requested waves if a compiled launch takes them, else 0. A block holds at most 1024 threads,
// so 32 waves need 32-lane waves. Wave64 GCN/CDNA is refused today by its two-warp table entry too.
static constexpr int mmvq_invariant_lds_fit(int waves, int rpb, int nwarps, int64_t nrows_x, int warp_size) {
    return (waves == 4 || waves == 8 || waves == 16 || waves == 32) && waves*warp_size <= 1024 &&
           !(rpb == 1 && waves != 8) && !(rpb == 4 && waves != 16) && nwarps == 1 && nrows_x % (rpb*waves) == 0
        ? waves : 0;
}
static_assert(mmvq_invariant_lds_fit(32, 2, 1, 4096, 32) == 32 && mmvq_invariant_lds_fit(32, 2, 1, 4096, 64) == 0 &&
              mmvq_invariant_lds_fit(16, 4, 1, 4096, 64) == 16, "a block holds at most 1024 threads");
static int mmvq_invariant_lds_waves(int64_t nrows_x, int rpb, mmvq_parameter_table_id table_id, int warp_size) {
    static const int env_waves = []() {
        const char * e = std::getenv("LUCE_MMVQ_INVARIANT_LDS");
        return e ? std::atoi(e) : -1;
    }();
    int waves = ggml_cuda_mmvq_invariant_lds_override();
    if (waves < 0) waves = env_waves;
    if (waves < 0) waves = MMVQ_INVARIANT_LDS_DEFAULT;
    return mmvq_invariant_lds_fit(waves, rpb, calc_nwarps(GGML_TYPE_Q8_0, 1, table_id), nrows_x, warp_size);
}

// Dense projections at two to sixteen columns use the same weight row for
// every column. Decode each packed ROCmFP4 fragment once while preserving the
// original per-column DP4A and floating-point accumulation order, so every
// column equals the single-column kernel bit for bit at any width.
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

static bool rocmfp3_packed24_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LUCE_CUDA_MMVQ_FP3_PACKED24");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

static bool rocmfp4_x4_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LUCE_CUDA_MMVQ_FP4_X4");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

static bool rocmfp4_q5_x4_plus1_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LUCE_CUDA_MMVQ_FP4_Q5_X4_PLUS1");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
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

// Eight-wave LDS-staged batch-invariant Q6_K MMVQ for RDNA3/4 (where the
// single-column launch uses nwarps=8, warp_size=32). Stages all ncols_dst
// Q8_1 activation columns into LDS once per 16-row block, unpacks each
// block_q6_K once across all columns, and reduces the 8 wave partials in the
// exact same l=0..7 + warp_reduce_sum<32> order as the 1-column kernel while
// spreading column reductions across warps. Bit-identical to ncols_dst=1.
template <int ncols_dst>
__launch_bounds__(8 * 32, 1)
static __global__ void mul_mat_vec_q6_K_invariant_lds(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    constexpr int warp_size = 32;
    constexpr int nwarps = 8;
    constexpr int rows_per_block = 16;
    constexpr int ints_per_block = sizeof(block_q8_1) / sizeof(int);

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y   = channel_dst;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int ltid = warp * warp_size + lane;

    const int blocks_per_row_x = (int) (ncols_x / QK_K);
    const int blocks_y         = (int) (ncols_x / QK8_1);
    const int nints_col        = blocks_y * ints_per_block;

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y * stride_sample_y + channel_y * stride_channel_y;

    extern __shared__ int q6k_lds[];
    int   * act_lds = q6k_lds;
    float * red_lds = (float *) (q6k_lds + ncols_dst * nints_col);

    mmvq_stage_q8_1_cols<ncols_dst>(act_lds, y, stride_col_y, 0, blocks_y, ltid, nwarps * warp_size);
    __syncthreads();

    const int iqs          = lane;
    const int bq8_offset   = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift     = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int qh_idx       = (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4);
    const int qs_idx       = iqs % QI8_1;

    const uint32_t kbx_base = sample_x * stride_sample_x + channel_x * stride_channel_x;
    float * dst_base        = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst;
    const uint32_t row0     = blockIdx.x * rows_per_block;

    for (uint32_t rr = 0; rr < rows_per_block; ++rr) {
        const uint32_t row = row0 + rr;
        if (row >= nrows_x) {
            break;
        }
        if (rr > 0) {
            __syncthreads();
        }

        const uint32_t row_kbx = kbx_base + row * stride_row_x;
        float acc[ncols_dst] = { 0.0f };

        for (int kbx = warp; kbx < blocks_per_row_x; kbx += nwarps) {
            const block_q6_K * bq6_K = (const block_q6_K *) vx + row_kbx + kbx;
            const int vl = get_int_b2(bq6_K->ql, iqs);
            const int vh = get_int_b2(bq6_K->qh, qh_idx) >> vh_shift;

            const int8_t * scales = bq6_K->scales + scale_offset;
            const int sc0 = scales[0];
            const int sc1 = scales[4];
            const float d = bq6_K->d;

            const int vi0 = __vsubss4(((vl      & 0x0F0F0F0F) | (((vh     ) << 4) & 0x30303030)), 0x20202020);
            const int vi1 = __vsubss4((((vl>>4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030)), 0x20202020);

            const int kby0 = (kbx * (QK_K / QK8_1) + bq8_offset)     * ints_per_block;
            const int kby1 = (kbx * (QK_K / QK8_1) + bq8_offset + 2) * ints_per_block;

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const int * ublk0 = act_lds + j * nints_col + kby0;
                const int * ublk1 = act_lds + j * nints_col + kby1;

                const int u0 = ublk0[1 + qs_idx];
                const int u1 = ublk1[1 + qs_idx];

                half2 ds0, ds1;
                const int ds0_bits = ublk0[0];
                const int ds1_bits = ublk1[0];
                memcpy(&ds0, &ds0_bits, sizeof(ds0));
                memcpy(&ds1, &ds1_bits, sizeof(ds1));

                float sumf = 0.0f;
                sumf += __low2float(ds0) * (ggml_cuda_dp4a(vi0, u0, 0) * sc0);
                sumf += __low2float(ds1) * (ggml_cuda_dp4a(vi1, u1, 0) * sc1);
                acc[j] += d * sumf;
            }
        }

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            red_lds[(warp * ncols_dst + j) * warp_size + lane] = acc[j];
        }
        __syncthreads();

        for (int j = warp; j < ncols_dst; j += nwarps) {
            float s = red_lds[j * warp_size + lane];
#pragma unroll
            for (int l = 1; l < nwarps; ++l) {
                s += red_lds[(l * ncols_dst + j) * warp_size + lane];
            }
            s = warp_reduce_sum<warp_size>(s);
            if (lane == 0) {
                dst_base[j * stride_col_dst + row] = s;
            }
        }
    }
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false,
          int fixed_ncols_x = 0, bool unroll_k_loop_2 = false,
          bool reuse_rocmfp4_weights = false,
          bool c_fp3_packed24 = false, bool c_fp4_x4 = false,
          bool c_width_invariant = false, int c_row_warps = 1, int c_wave_rows = 1, int c_invariant_rpb = 1,
          int c_invariant_lds_waves = 0>
__launch_bounds__(calc_nwarps(type, c_width_invariant ? 1 : ncols_dst, get_device_table_id())*(c_invariant_lds_waves > 0 ? c_invariant_lds_waves : c_row_warps)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids, const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const bool ids_tokenwise_samples) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    // Width-invariant launches keep the single-column block shape, so each
    // column's K traversal and reduction match a one-column product exactly.
    constexpr int shape_cols = c_width_invariant ? 1 : ncols_dst;
    constexpr int nwarps = calc_nwarps(type, shape_cols, table_id);
    // c_row_warps > 1 stacks independent one-wave rows in one block: warp y
    // owns c_wave_rows consecutive rows starting at
    // c_wave_rows*(blockIdx.x*c_row_warps + y). Each row keeps the one-wave
    // schedule, its own accumulator and its own warp reduction; the rows of a
    // wave share the activation loads. The host launches it only where the
    // table picks one wave and one row.
    static_assert(c_wave_rows == 1 || c_row_warps > 1, "rows per wave need the multi-row block");
    // c_invariant_rpb > 1 hands a width-invariant wave several weight rows: the per-row kbx traversal, per-lane
    // accumulation and warp reduction are those of the single-row launch, the wave only shares the activation loads.
    // Only meaningful on the single-wave block shape (the host selects it only there); other tables keep theirs.
    static_assert(c_invariant_rpb == 1 || (c_width_invariant && c_row_warps == 1),
                  "invariant rows per wave need a width-invariant single-row-warp launch");
    constexpr int rows_per_cuda_block = c_row_warps > 1 ? c_wave_rows :
        (c_invariant_rpb > 1 && nwarps == 1 && !small_k) ? c_invariant_rpb :
        calc_rows_per_block(shape_cols, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    if constexpr (c_row_warps > 1 && (nwarps != 1 || calc_rows_per_block(shape_cols, table_id, small_k, nwarps) != 1)) {
        NO_DEVICE_CODE;
        return;
    }
    // The multi-row block is a wave32 kernel (DPP / permlanex16 exchanges, 32-lane
    // row schedule); the host only launches it on wave32 parts, and a wave64
    // target (gfx9) compiles it to an inert stub.
    if constexpr (c_row_warps > 1 && warp_size != 32) {
        NO_DEVICE_CODE;
        return;
    }
    // c_invariant_lds_waves > 0: that many width-invariant waves share a block (and its LDS copy of the
    // activation), each with its own rows_per_cuda_block weight rows; same contract as c_row_warps.
    // The host launches it only where the device table runs the single-column shape as one wave (the
    // host compilation pass and other tables see a plain kernel).
    static_assert(c_invariant_lds_waves == 0 ||
                  (type == GGML_TYPE_Q8_0 && c_width_invariant && c_row_warps == 1 &&
                   mmvq_invariant_lds_chunk(ncols_dst) % (vdr*warp_size/qi) == 0),
                  "LDS-staged invariant launch needs Q8_0 width-invariant rows and whole iterations per chunk");
    constexpr int lds_waves = (c_invariant_lds_waves > 0 && nwarps == 1 && rows_per_cuda_block == c_invariant_rpb)
        ? c_invariant_lds_waves : 0;
    constexpr int block_row_waves = c_row_warps > 1 ? c_row_warps : (lds_waves > 0 ? lds_waves : 1);
#if defined(GGML_USE_HIP)
    // threadIdx.y is wave-uniform here; readfirstlane makes the row, and so
    // the weight and dst addressing, scalar.
    const     int warp_row = block_row_waves > 1 ? __builtin_amdgcn_readfirstlane(threadIdx.y) : 0;
#else
    const     int warp_row = block_row_waves > 1 ? (int) threadIdx.y : 0;
#endif // defined(GGML_USE_HIP)
    const     int tid = block_row_waves > 1 ? (int) threadIdx.x : (int) (warp_size*threadIdx.y + threadIdx.x);
    const     int row0 = rows_per_cuda_block*(block_row_waves*(int) blockIdx.x + warp_row);
    const     int blocks_per_row_x = (fixed_ncols_x > 0 ? fixed_ncols_x : ncols_x) / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    // Multi-row IQ2_XXS / IQ3_XXS blocks decode from a shared-memory grid
    // table (see the fixed-K loop) and reduce with warp_reduce_sum_wave32_dpp.
    constexpr bool iq_shared_grid = (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ3_XXS) &&
        fixed_ncols_x > 0 && c_row_warps > 1 && warp_size == 32;
#if defined(GGML_USE_HIP)
    constexpr bool iq2xxs_levels = true;
#else
    constexpr bool iq2xxs_levels = false;
#endif // defined(GGML_USE_HIP)
    static_assert(!iq_shared_grid || ncols_dst == 1, "the IQ shared-grid path is a one-column kernel");

    static_assert(fixed_ncols_x == 0 ||
                  type == GGML_TYPE_Q3_0_ROCMFPX ||
                  type == GGML_TYPE_Q2_0_ROCMFP2 ||
                  type == GGML_TYPE_IQ2_XXS ||
                  type == GGML_TYPE_IQ3_XXS,
                  "fixed-K decode specialization is limited to profiled ROCmFP2/FP3/IQ2_XXS/IQ3_XXS types");
    static_assert(!unroll_k_loop_2 || type == GGML_TYPE_Q4_0_ROCMFP4_FAST,
                  "partial K-loop unrolling is limited to the profiled FP4FAST path");
    static_assert(!reuse_rocmfp4_weights ||
                  (type == GGML_TYPE_Q4_0_ROCMFP4_FAST &&
                   ncols_dst >= 2 && ncols_dst <= ROCMFP4_REUSE_MAX_COLS &&
                   fixed_ncols_x == 0 && !unroll_k_loop_2),
                  "weight reuse is limited to the two- to sixteen-column FP4FAST path");
    static_assert(!c_fp3_packed24 || type == GGML_TYPE_Q3_0_ROCMFPX,
                  "packed FP3 MMVQ specialization requires ROCmFP3 weights");
    static_assert(!c_fp4_x4 ||
                      (type == GGML_TYPE_Q4_0_ROCMFP4_FAST &&
                       (ncols_dst == 4 || ncols_dst == 5)),
                  "FP4 x4 MMVQ specialization requires ROCmFP4-fast q4/q5");
    const uint32_t channel_dst = blockIdx.y;

    const bool has_ids = ids != nullptr;
    const bool ids_multi_col = has_ids && ncols_dst > 1;

    const uint32_t sample_dst = blockIdx.z;
    const uint32_t ids_col    = ids_tokenwise_samples ? sample_dst : 0;
    const int32_t  channel_x_raw = has_ids ? ids[channel_dst + ids_col*ids_stride] : 0;
    const bool     channel_valid = !has_ids || channel_x_raw >= 0;
    // Negative MUL_MAT_ID entries are masked routes.  Clamp the address to a
    // valid expert before doing any pointer arithmetic; channel_valid then
    // suppresses every expert-weight/bias read and forces a zero result.
    const uint32_t channel_x  = has_ids ? (channel_valid ? (uint32_t) channel_x_raw : 0u)
                                        : fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y  = has_ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;

    uint32_t channel_xs[ncols_dst];
    bool channel_valids[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const int32_t raw = ids_multi_col ? ids[channel_dst + j*ids_stride] : channel_x_raw;
        channel_valids[j] = !has_ids || raw >= 0;
        channel_xs[j] = channel_valids[j] ? (uint32_t) raw : 0u;
        if (!has_ids) {
            channel_xs[j] = channel_x;
        }
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu;
    float glu_param0 = 0.0f;
    float glu_param1 = 0.0f;
    float gate_value_scale = 1.0f;
    float x_value_scale = 1.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_param0    = fusion.glu_param0;
        glu_param1    = fusion.glu_param1;
        gate_value_scale = fusion.gate_value_scale;
        x_value_scale = fusion.x_value_scale;
    }


    float x_biases[ncols_dst]    = { 0.0f };
    float gate_biases[ncols_dst] = { 0.0f };
    if constexpr (has_fusion) {
        if (use_bias) {
            const float * x_bias_base = x_bias + sample_dst*stride_sample_dst + row0;
            // 1. Hide latency by prefetching bias and gate here
            // 2. load only on threads that won't die after partial sum calculation
            if (threadIdx.x < rows_per_cuda_block && (block_row_waves > 1 || threadIdx.y == 0) &&
                (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    if (!channel_valids[j]) {
                        continue;
                    }
                    const uint32_t channel_bias = has_ids ? channel_xs[j] : channel_dst;
                    const uint32_t col_offset   = ids_multi_col ? 0 : j*stride_col_dst;
                    x_biases[j] = x_bias_base[channel_bias*stride_channel_dst + col_offset + threadIdx.x];
                }
            }
        }
        if (use_gate_bias) {
            const float * gate_bias_base = gate_bias + sample_dst*stride_sample_dst + row0;
            if (threadIdx.x < rows_per_cuda_block && (block_row_waves > 1 || threadIdx.y == 0) &&
                (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    if (!channel_valids[j]) {
                        continue;
                    }
                    const uint32_t channel_bias = has_ids ? channel_xs[j] : channel_dst;
                    const uint32_t col_offset   = ids_multi_col ? 0 : j*stride_col_dst;
                    gate_biases[j] = gate_bias_base[channel_bias*stride_channel_dst + col_offset + threadIdx.x];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;

    if constexpr (reuse_rocmfp4_weights) {
        const int kbx_offset = sample_x*stride_sample_x +
                               channel_x*stride_channel_x + row0*stride_row_x;
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (tid % (qi/vdr));

#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                float dots[ncols_dst];
                vec_dot_rocmfp4_fast_q8_1_ncols<ncols_dst>(
                    vx, y, stride_col_y, kby,
                    kbx_offset + i*stride_row_x + kbx, kqs, dots);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    tmp[j][i] += dots[j];
                }
                if constexpr (has_fusion) {
                    if (use_gate) {
                        float gate_dots[ncols_dst];
                        vec_dot_rocmfp4_fast_q8_1_ncols<ncols_dst>(
                            vgate, y, stride_col_y, kby,
                            kbx_offset + i*stride_row_x + kbx, kqs, gate_dots);
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            tmp_gate[j][i] += gate_dots[j];
                        }
                    }
                }
            }
        }
    } else if constexpr (fixed_ncols_x > 0) {
        static_assert(fixed_ncols_x % qk == 0, "fixed K must contain whole quant blocks");
        constexpr int fixed_blocks = fixed_ncols_x/qk;
        constexpr int fixed_iters = (fixed_blocks + blocks_per_iter - 1) / blocks_per_iter;

        // Multi-row IQ2_XXS / IQ3_XXS blocks copy the grid (2 KiB / 1 KiB) to
        // shared memory once: the lane-divergent lookups become LDS reads
        // instead of vector-cache gathers. On HIP the IQ2_XXS copy is the
        // level table (iq2_xxs_grid_levels); the decoded weights, and so every
        // dot product, are unchanged.
        const void * iq_grid_src = nullptr;
        if constexpr (iq_shared_grid) {
            // A masked route (negative id) makes the whole block's rows zero,
            // exactly as the loop below would, and validity is per block
            // (blockIdx.y), so every wave leaves before the barrier.
            if (!channel_valids[0]) {
                if (threadIdx.x < rows_per_cuda_block &&
                    (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
                    dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x] = 0.0f;
                }
                return;
            }
            const int block_tid = warp_size*threadIdx.y + threadIdx.x;
            if constexpr (type == GGML_TYPE_IQ2_XXS) {
                // Each thread copies two adjacent entries: one 16-byte load.
                __shared__ uint2 iq2xxs_grid_shared[256];
                for (int l = 2*block_tid; l < 256; l += 2*c_row_warps*warp_size) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint2 grid = ((const uint2 *) iq2xxs_grid)[l + e];
#if defined(GGML_USE_HIP)
                        iq2xxs_grid_shared[l + e] = iq2_xxs_grid_levels(grid);
#else
                        iq2xxs_grid_shared[l + e] = grid;
#endif // defined(GGML_USE_HIP)
                    }
                }
                iq_grid_src = iq2xxs_grid_shared;
            } else {
                __shared__ uint32_t iq3xxs_grid_shared[256];
                for (int l = block_tid; l < 256; l += c_row_warps*warp_size) {
                    iq3xxs_grid_shared[l] = iq3xxs_grid[l];
                }
                iq_grid_src = iq3xxs_grid_shared;
            }
            __syncthreads();
        }
        GGML_UNUSED(iq_grid_src);

        // K = 2304 leaves one block for the last iteration, i.e. lanes 0-7 of
        // each row. With two rows per wave, lanes 8r..8r+7 decode row r's
        // part of it in one pass and lanes 0-7 take row 1's two factors
        // through ROW_XMASK DPP (lane n <- lane n^8), then form d*sumi and add
        // it themselves: every accumulator adds the same product in the same
        // order as before.
        constexpr bool iq_pack_tail = iq_shared_grid && !has_fusion &&
            rows_per_cuda_block == 2 && fixed_blocks % blocks_per_iter == 1;

#pragma unroll
        for (int iter = 0; iter < fixed_iters; ++iter) {
            if constexpr (iq_pack_tail) {
                if (iter == fixed_iters - 1) {
                    constexpr int lanes_per_block = qi/vdr;
                    const int tail_row = tid / lanes_per_block;
                    const int kqs = vdr * (tid % lanes_per_block);
                    const int kbx_offset = sample_x*stride_sample_x + channel_xs[0]*stride_channel_x + row0*stride_row_x;
                    float tail_d = 0.0f;
                    int tail_sumi = 0;
                    if (tail_row < rows_per_cuda_block) {
                        vec_dot_iq_shared_grid_parts<type, iq2xxs_levels>(
                            vx, &y[(fixed_blocks - 1)*(qk/QK8_1)],
                            kbx_offset + tail_row*stride_row_x + fixed_blocks - 1, kqs, iq_grid_src,
                            tail_d, tail_sumi);
                    }
                    const float tail_d1    = __int_as_float(warp_shfl_xor_wave32<lanes_per_block>(__float_as_int(tail_d)));
                    const int   tail_sumi1 = warp_shfl_xor_wave32<lanes_per_block>(tail_sumi);
                    if (tail_row == 0) {
                        tmp[0][0] += tail_d  * tail_sumi;
                        tmp[0][1] += tail_d1 * tail_sumi1;
                    }
                    continue;
                }
            }
            const int kbx = tid / (qi/vdr) + iter*blocks_per_iter;
            if constexpr (fixed_blocks % blocks_per_iter != 0) {
                if (kbx >= fixed_blocks) {
                    continue;
                }
            }
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (tid % (qi/vdr));

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (!channel_valids[j]) {
                    continue;
                }
                const int kbx_offset = sample_x*stride_sample_x + channel_xs[j]*stride_channel_x + row0*stride_row_x;
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if constexpr (iq_shared_grid) {
                        tmp[j][i] += vec_dot_iq_shared_grid<type, iq2xxs_levels>(
                            vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs, iq_grid_src);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_iq_shared_grid<type, iq2xxs_levels>(
                                    vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs,
                                    iq_grid_src);
                            }
                        }
                    } else {
                        tmp[j][i] += vec_dot_q_mmvq<type, c_fp3_packed24>(
                            vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q_mmvq<type, c_fp3_packed24>(
                                    vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                            }
                        }
                    }
                }
            }
        }
    } else if constexpr (lds_waves > 0) {
        // The block stages the T activation columns' q8_1 blocks (their 36-byte memory layout, verbatim) in
        // LDS and its waves dot weight rows against them from there. Whole-K staging (the columns fit the
        // LDS): staged once, then the waves take row groups of rows_per_cuda_block rows from a block-local
        // counter, block b owning row groups b, b + gridDim.x, b + 2 gridDim.x, ... so the launch sweeps the
        // weights front to back like the one-column kernel (ids_stride carries the row count on this launch;
        // ids is null; a per-block contiguous share put every block's stream on the same 4 KiB phase on
        // attn_qkv and cost 30%). Otherwise MMVQ_INVARIANT_LDS_CHUNK blocks per
        // column at a time for the wave's single row group. Either way each lane visits the kbx sequence of
        // the one-column kernel (chunk bounds are multiples of blocks_per_iter), the q8_0/q8_1 ints and
        // scales are the same values read from LDS instead of global memory, and the dp4a chain, per-lane
        // accumulation and warp reduction are untouched.
        extern __shared__ int mmvq_act_lds[];
        constexpr int ints_per_block = sizeof(block_q8_1)/sizeof(int);
        constexpr int lds_threads = warp_size*lds_waves;
        const int ltid = warp_size*threadIdx.y + threadIdx.x;
        const int kqs = vdr * (tid % (qi/vdr));
        const int kbx_base = sample_x*stride_sample_x + channel_x*stride_channel_x;
        if (!has_fusion && mmvq_invariant_lds_whole(ncols_dst, blocks_per_row_x)) {
            __shared__ int next_rg;
            const int nints = blocks_per_row_x*ints_per_block;
            mmvq_stage_q8_1_cols<ncols_dst>(mmvq_act_lds, y, stride_col_y, 0, blocks_per_row_x, ltid, lds_threads);
            if (ltid == 0) {
                next_rg = 0;
            }
            __syncthreads();
            const int nrg = (int) ids_stride / rows_per_cuda_block;
            float * dst_base = dst + sample_dst*stride_sample_dst + channel_dst*stride_channel_dst;
            for (;;) {
                int rg = 0;
                if (threadIdx.x == 0) {
                    rg = atomicAdd(&next_rg, 1);
                }
                rg = blockIdx.x + __shfl_sync(0xffffffff, rg, 0, warp_size)*gridDim.x;
                if (rg >= nrg) {
                    break;
                }
                const int rowp = rg*rows_per_cuda_block;
                const int kbx_offset = kbx_base + rowp*stride_row_x;
                float acc[ncols_dst][rows_per_cuda_block] = {{0.0f}};
                for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const int * ublk = mmvq_act_lds + j*nints + kbx*ints_per_block;
#pragma unroll
                        for (int i = 0; i < rows_per_cuda_block; ++i) {
                            acc[j][i] += vec_dot_q8_0_q8_1_lds(vx, kbx_offset + i*stride_row_x + kbx, kqs, ublk);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        acc[j][i] = warp_reduce_sum<warp_size>(acc[j][i]);
                    }
                    if (threadIdx.x < rows_per_cuda_block) {
                        dst_base[j*stride_col_dst + rowp + threadIdx.x] = acc[j][threadIdx.x];
                    }
                }
            }
            return;
        }
        const int kbx_offset = kbx_base + row0*stride_row_x;
        constexpr int lds_chunk = mmvq_invariant_lds_chunk(ncols_dst);
        for (int c0 = 0; c0 < blocks_per_row_x; c0 += lds_chunk) {
            const int nbc = min(lds_chunk, blocks_per_row_x - c0);
            const int nints = nbc*ints_per_block;
            if (c0 > 0) {
                __syncthreads();  // every wave is done with the previous chunk
            }
            mmvq_stage_q8_1_cols<ncols_dst>(mmvq_act_lds, y, stride_col_y, c0, nbc, ltid, lds_threads);
            __syncthreads();
            for (int kbx = c0 + tid / (qi/vdr); kbx < c0 + nbc; kbx += blocks_per_iter) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const int * ublk = mmvq_act_lds + j*nints + (kbx - c0)*ints_per_block;
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp[j][i] += vec_dot_q8_0_q8_1_lds(vx, kbx_offset + i*stride_row_x + kbx, kqs, ublk);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q8_0_q8_1_lds(vgate, kbx_offset + i*stride_row_x + kbx, kqs, ublk);
                            }
                        }
                    }
                }
            }
        }
    } else if constexpr (unroll_k_loop_2) {
#pragma unroll 2
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (tid % (qi/vdr));

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (!channel_valids[j]) {
                    continue;
                }
                const int kbx_offset = sample_x*stride_sample_x + channel_xs[j]*stride_channel_x + row0*stride_row_x;
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q_mmvq<type, c_fp3_packed24>(
                        vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q_mmvq<type, c_fp3_packed24>(
                                vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    } else {
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (tid % (qi/vdr));

            if constexpr (c_fp4_x4) {
                const int kbx_offset = sample_x*stride_sample_x +
                    channel_xs[0]*stride_channel_x + row0*stride_row_x;
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const float4 dots = vec_dot_rocmfp4_fast_q8_1_x4(
                        vx,
                        &y[0*stride_col_y + kby],
                        &y[1*stride_col_y + kby],
                        &y[2*stride_col_y + kby],
                        &y[3*stride_col_y + kby],
                        kbx_offset + i*stride_row_x + kbx, kqs);
                    tmp[0][i] += dots.x;
                    tmp[1][i] += dots.y;
                    tmp[2][i] += dots.z;
                    tmp[3][i] += dots.w;
                    if constexpr (ncols_dst == 5) {
                        tmp[4][i] += vec_dot_q_mmvq<type, false>(
                            vx, &y[4*stride_col_y + kby],
                            kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            const float4 gate_dots =
                                vec_dot_rocmfp4_fast_q8_1_x4(
                                    vgate,
                                    &y[0*stride_col_y + kby],
                                    &y[1*stride_col_y + kby],
                                    &y[2*stride_col_y + kby],
                                    &y[3*stride_col_y + kby],
                                    kbx_offset + i*stride_row_x + kbx,
                                    kqs);
                            tmp_gate[0][i] += gate_dots.x;
                            tmp_gate[1][i] += gate_dots.y;
                            tmp_gate[2][i] += gate_dots.z;
                            tmp_gate[3][i] += gate_dots.w;
                            if constexpr (ncols_dst == 5) {
                                tmp_gate[4][i] +=
                                    vec_dot_q_mmvq<type, false>(
                                        vgate, &y[4*stride_col_y + kby],
                                        kbx_offset + i*stride_row_x + kbx,
                                        kqs);
                            }
                        }
                    }
                }
                continue;
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (!channel_valids[j]) {
                    continue;
                }
                const int kbx_offset = sample_x*stride_sample_x + channel_xs[j]*stride_channel_x + row0*stride_row_x;
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q_mmvq<type, c_fp3_packed24>(
                        vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q_mmvq<type, c_fp3_packed24>(
                                vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

    // A one-wave specialization has no cross-wave partials. Avoid reserving
    // shared memory and issuing a block barrier in that common decode path.
    // This does not change the per-lane accumulation or warp reduction order.
    if constexpr (nwarps > 1) {
        __shared__ float tmp_shared[nwarps-1][ncols_dst][rows_per_cuda_block][warp_size];
        __shared__ float tmp_shared_gate[has_fusion ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
        if constexpr (!has_fusion) {
            (void) tmp_shared_gate;
        } else if (!use_gate) {
            (void) tmp_shared_gate;
        }

        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                        }
                    }
                }
            }
        }

        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }
            }
        }
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            if constexpr (iq_shared_grid) {
                tmp[j][i] = warp_reduce_sum_wave32_dpp(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = warp_reduce_sum_wave32_dpp(tmp_gate[j][i]);
                    }
                }
            } else {
                tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }
            }
        }

        if (threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            float result = 0.0f;
            if (channel_valids[j]) {
                result = tmp[j][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_bias) {
                        result += x_biases[j];
                    }
                    if (use_gate) {
                        float gate_value = tmp_gate[j][threadIdx.x];
                        if (use_gate_bias) {
                            gate_value += gate_biases[j];
                        }
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI: {
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result, glu_param0, glu_param1);
                                break;
                            }
                            case GGML_GLU_OP_SWIGLU_DS4: {
                                if (gate_value_scale != 1.0f) {
                                    gate_value *= gate_value_scale;
                                }
                                if (x_value_scale != 1.0f) {
                                    result *= x_value_scale;
                                }
                                result = ggml_cuda_op_swiglu_ds4_single(gate_value, result, glu_param0);
                                break;
                            }
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
            }
            dst[j*stride_col_dst + threadIdx.x] = result;
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, active_glu, glu_param0, glu_param1, gate_bias, x_bias, tmp_gate);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, int c_warp_groups,
          bool has_fusion, bool sparse_warp_blocks,
          bool c_fp3_packed24 = false, bool c_fp2_packed32 = false,
          bool c_prefetch = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t nchannels_dst, const uint32_t ids_stride,
        const bool compact_masked_ids, const bool aligned_shared_ids) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    static_assert(c_warp_groups == 1 || c_warp_groups == 2,
                  "unsupported MoE warp-group count");

    // Hybrid expert ownership leaves negative IDs in either the hot or cold
    // graph.  The original (warp_size, n_tokens) block keeps invalid token
    // warps resident beside valid ones.  The sparse-owner variant gives every
    // token/route pair its own one-warp block so invalid routes retire without
    // consuming the valid block's occupancy.  The per-warp K traversal and
    // accumulation order are unchanged.
    const uint32_t token_idx = sparse_warp_blocks
        ? (uint32_t) blockIdx.y % ncols_dst
        : (uint32_t) threadIdx.y % ncols_dst;
    const uint32_t row_group = sparse_warp_blocks
        ? 0u
        : (uint32_t) threadIdx.y / ncols_dst;
    const int row0 = c_rows_per_block *
        ((int) blockIdx.x * c_warp_groups + (int) row_group);
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t compact_slot = sparse_warp_blocks
        ? (uint32_t) blockIdx.y / ncols_dst
        : (uint32_t) blockIdx.y;

    // The final grid block can contain a row group whose first output row is
    // already outside nrows_x.  This branch is uniform within that warp and
    // the kernel has no block-wide synchronization.
    if (token_idx >= ncols_dst || (uint32_t) row0 >= nrows_x) {
        return;
    }

    // Pack owner-valid routes into the low block slots without changing the
    // logical output layout.  In the heterogeneous graph each owner receives
    // the same six route positions with non-owned IDs masked to -1.  Leaving
    // those holes interleaved makes nearly every (route, q-token) block carry
    // at least one valid warp, so invalid warps occupy the Strix wave beside
    // useful work.  The stable permutation below executes valid routes first
    // but writes every result back to its original route position.  Down MMVQ
    // and route weighting therefore retain their original indexing and
    // floating-point reduction order.
    uint32_t channel_dst = compact_slot;
    int32_t channel_x_raw = -1;
    const int32_t encoded_id = ids[compact_slot + token_idx * ids_stride];
    const bool has_aligned_id = aligned_shared_ids &&
        (((uint32_t) encoded_id & 0x7f000000u) == 0x5a000000u);
    if (has_aligned_id) {
        channel_dst = ((uint32_t) encoded_id >> 16) & 0xffu;
        if (encoded_id >= 0) {
            channel_x_raw = encoded_id & 0xffff;
        } else {
            channel_x_raw = -1;
        }
    } else if (compact_masked_ids) {
        uint32_t n_valid = 0;
        for (uint32_t c = 0; c < nchannels_dst; ++c) {
            const int32_t id = ids[c + token_idx * ids_stride];
            n_valid += id >= 0;
        }

        const bool want_valid = compact_slot < n_valid;
        uint32_t rank = want_valid ? compact_slot : compact_slot - n_valid;
        for (uint32_t c = 0; c < nchannels_dst; ++c) {
            const int32_t id = ids[c + token_idx * ids_stride];
            const bool valid = id >= 0;
            if (valid == want_valid) {
                if (rank == 0) {
                    channel_dst = c;
                    channel_x_raw = valid ? id : -1;
                    break;
                }
                --rank;
            }
        }
    } else {
        channel_x_raw = ids[channel_dst + token_idx * ids_stride];
    }
    // Expert IDs alone cannot distinguish a zero-weight padding duplicate
    // from a valid repeated route. Never suppress a route without its weight.
    const bool channel_valid = channel_x_raw >= 0;
    const uint32_t channel_x = channel_valid ? (uint32_t) channel_x_raw : 0u;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu;
    float glu_param0 = 0.0f;
    float glu_param1 = 0.0f;
    float gate_value_scale = 1.0f;
    float x_value_scale = 1.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_param0    = fusion.glu_param0;
        glu_param1    = fusion.glu_param1;
        gate_value_scale = fusion.gate_value_scale;
        x_value_scale = fusion.x_value_scale;
    }

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    // c_prefetch: the loop that issues several K steps of loads before the
    // dot products (ROCmFP2 and Q4_K); same terms, same order.
    if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2 && c_prefetch) {
        if (channel_valid) {
            mul_mat_vec_q_moe_fp2_prefetch<c_rows_per_block, has_fusion>(
                vx, vgate, use_gate, y, kbx_offset, stride_row_x,
                blocks_per_row_x, tmp, tmp_gate);
        }
    } else if constexpr (type == GGML_TYPE_Q4_K && c_prefetch) {
        if (channel_valid) {
            mul_mat_vec_q_moe_q4k_prefetch<c_rows_per_block, has_fusion>(
                vx, vgate, use_gate, y, kbx_offset, stride_row_x,
                blocks_per_row_x, tmp, tmp_gate);
        }
    } else if (channel_valid) {
        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2 &&
                              c_fp2_packed32) {
                    tmp[i] += vec_dot_rocmfpx_fp2_q8_1_packed32(
                        vx, &y[kby], kbx_offset + i*stride_row_x + kbx,
                        kqs);
                } else if constexpr (type == GGML_TYPE_Q3_0_ROCMFPX &&
                              c_fp3_packed24) {
                    tmp[i] += vec_dot_rocmfpx_fp3_q8_1_packed24(
                        vx, &y[kby], kbx_offset + i*stride_row_x + kbx,
                        kqs);
                } else {
                    tmp[i] += vec_dot_q_cuda(
                        vx, &y[kby], kbx_offset + i*stride_row_x + kbx,
                        kqs);
                }
                if constexpr (has_fusion) {
                    if (use_gate) {
                        if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2 &&
                                      c_fp2_packed32) {
                            tmp_gate[i] += vec_dot_rocmfpx_fp2_q8_1_packed32(
                                vgate, &y[kby],
                                kbx_offset + i*stride_row_x + kbx, kqs);
                        } else if constexpr (type == GGML_TYPE_Q3_0_ROCMFPX &&
                                      c_fp3_packed24) {
                            tmp_gate[i] += vec_dot_rocmfpx_fp3_q8_1_packed24(
                                vgate, &y[kby],
                                kbx_offset + i*stride_row_x + kbx, kqs);
                        } else {
                            tmp_gate[i] += vec_dot_q_cuda(
                                vgate, &y[kby],
                                kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = 0.0f;
        if (channel_valid) {
            result = tmp[threadIdx.x];
            if constexpr (has_fusion) {
                if (use_bias) {
                    result += x_bias[channel_x*stride_channel_dst + row0 + threadIdx.x];
                }
                if (use_gate) {
                    float gate_value = tmp_gate[threadIdx.x];
                    if (use_gate_bias) {
                        gate_value += gate_bias[channel_x*stride_channel_dst + row0 + threadIdx.x];
                    }
                    switch (active_glu) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result, glu_param0, glu_param1);
                            break;
                        case GGML_GLU_OP_SWIGLU_DS4:
                            if (gate_value_scale != 1.0f) {
                                gate_value *= gate_value_scale;
                            }
                            if (x_value_scale != 1.0f) {
                                result *= x_value_scale;
                            }
                            result = ggml_cuda_op_swiglu_ds4_single(gate_value, result, glu_param0);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, vgate, x_bias, gate_bias, active_glu, glu_param0, glu_param1, tmp_gate);
    }
}


// [TAG_MMID_GROUPED] prep: rank-sort the (token, slot) pairs of a MUL_MAT_ID
// batch by routed expert. meta holds, per sorted pair p: ge[p] = expert,
// pt[p] = token, ps[p] = slot. Warps processing consecutive sorted pairs then
// share an expert, which is what makes the grouped kernel dedup weight reads.
// Single block, O(np^2) rank sort: np <= 256, ~microseconds, capture-safe.
static __global__ void mmid_group_prep(
        int32_t * __restrict__ ids, int32_t * __restrict__ meta,
        const int n_slots, const int n_tok, const int ids_stride,
        float * __restrict__ gate_w, const int gate_w_stride, const float gate_tau) {
    __shared__ int sh_expert[MMID_GROUPED_MAX_PAIRS];
    const int np = n_slots*n_tok;
    const int i  = threadIdx.x;
    // [TAG_MMID_ADAPTIVE_K] one thread per token: keep slots until cumulative
    // combine weight >= tau, sentinel the rest, renormalize kept in place.
    // A row is "already gated" (second/third mmid of the layer) when a slot
    // weight is exactly 0.0f: `ids` is now a per-op scratch copy, so the
    // shared zeroed weights are the only marker that survives across ops.
    if (gate_w != nullptr && i < n_tok) {
        int32_t * idrow = ids + i*ids_stride;
        float   * wrow  = gate_w + i*gate_w_stride;
        bool gated = false;
        for (int j = 0; j < n_slots; ++j) {
            gated = gated || (idrow[j] < 0) || (wrow[j] == 0.0f);
        }
        if (!gated) {
            float cum = 0.0f;
            int   cut = n_slots;
            float total = 0.0f;
            for (int j = 0; j < n_slots; ++j) {
                total += wrow[j];
            }
            for (int j = 0; j < n_slots; ++j) {
                cum += wrow[j];
                if (cum >= gate_tau*total) { cut = j + 1; break; }
            }
            if (cut < n_slots) {
                const float inv = total/cum;
                for (int j = 0; j < n_slots; ++j) {
                    if (j < cut) {
                        wrow[j] *= inv;
                    } else {
                        idrow[j] = -1;
                        wrow[j]  = 0.0f;
                    }
                }
            }
        }
    }
    __syncthreads();
    int e = 0;
    if (i < np) {
        e = ids[(i % n_slots) + (i / n_slots)*ids_stride];
        sh_expert[i] = e < 0 ? 0x7FFFFFFF : e;  // sentinels sort last
        e = sh_expert[i];
    }
    __syncthreads();
    if (i < np) {
        int r = 0;
        for (int j = 0; j < np; ++j) {
            const int ej = sh_expert[j];
            r += (ej < e || (ej == e && j < i)) ? 1 : 0;
        }
        meta[MMID_META_GE + r] = e == 0x7FFFFFFF ? -1 : e;
        meta[MMID_META_PT + r] = i / n_slots;
        meta[MMID_META_PS + r] = i % n_slots;
    }
    __syncthreads();
    if (i == 0) {
        int ng = 0;
        int prev = -2;
        for (int k = 0; k < np; ++k) {
            const int ek = meta[MMID_META_GE + k];
            if (ek != prev) {
                meta[MMID_META_GS + ng] = k;
                ++ng;
                prev = ek;
            }
        }
        meta[MMID_META_GS + ng] = np;
        meta[MMID_META_NG] = ng;
    }
}

template <bool has_fusion>
__launch_bounds__(2*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_fp2_exp_batched(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ meta,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {

    constexpr int qk  = ggml_cuda_type_traits<GGML_TYPE_Q2_0_ROCMFP2>::qk;
    constexpr int qi  = ggml_cuda_type_traits<GGML_TYPE_Q2_0_ROCMFP2>::qi;
    constexpr int vdr = VDR_ROCMFP2_Q8_1_MMVQ;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const int g = (int) blockIdx.y;
    const int ng = meta[MMID_META_NG];
    if (g >= ng) {
        return;
    }

    const int row0 = (int) (blockIdx.x * 8 + threadIdx.y * 4);
    if ((uint32_t) row0 >= nrows_x) {
        return;
    }

    const int s0 = meta[MMID_META_GS + g];
    const int s1 = meta[MMID_META_GS + g + 1];
    const int channel_x = meta[MMID_META_GE + s0];
    const int m_total = s1 - s0;

    if (channel_x < 0) {
        if (threadIdx.x < 4 && (uint32_t) (row0 + threadIdx.x) < nrows_x) {
            for (int p = s0; p < s1; ++p) {
                const int tok  = meta[MMID_META_PT + p];
                const int slot = meta[MMID_META_PS + p];
                dst[slot*stride_channel_dst + tok*stride_col_dst + row0 + threadIdx.x] = 0.0f;
            }
        }
        return;
    }

    const int blocks_per_row_x = ncols_x / qk;
    const int kbx_offset = channel_x*stride_channel_x + row0*stride_row_x;
    const int iqs = threadIdx.x % (qi/vdr);

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu = GGML_GLU_OP_SWIGLU;
    float glu_param0 = 0.0f;
    float glu_param1 = 0.0f;
    float gate_value_scale = 1.0f;
    float x_value_scale = 1.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_param0    = fusion.glu_param0;
        glu_param1    = fusion.glu_param1;
        gate_value_scale = fusion.gate_value_scale;
        x_value_scale = fusion.x_value_scale;
    }

    auto apply_fusion_val = [&](float result, float gate_val, int r_idx) -> float {
        if constexpr (has_fusion) {
            if (use_bias) {
                result += x_bias[channel_x*stride_channel_dst + r_idx];
            }
            if (use_gate) {
                float gv = gate_val;
                if (use_gate_bias) {
                    gv += gate_bias[channel_x*stride_channel_dst + r_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gv);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gv);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gv, result, glu_param0, glu_param1);
                        break;
                    case GGML_GLU_OP_SWIGLU_DS4:
                        if (gate_value_scale != 1.0f) gv *= gate_value_scale;
                        if (x_value_scale != 1.0f) result *= x_value_scale;
                        result = ggml_cuda_op_swiglu_ds4_single(gv, result, glu_param0);
                        break;
                    default:
                        result = result * gv;
                        break;
                }
            }
        }
        return result;
    };

    if (m_total == 1) {
        const int tok  = meta[MMID_META_PT + s0];
        const int slot = meta[MMID_META_PS + s0];
        const uint32_t channel_y = fastmodulo((uint32_t) slot, nchannels_y);
        const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + tok*stride_col_y;

        if constexpr (!has_fusion) {
            float tmp[4] = {0.0f};
            float tmp_gate[4] = {0.0f};
            mul_mat_vec_q_moe_fp2_prefetch<4, false>(
                vx, vgate, false, y, kbx_offset, stride_row_x, blocks_per_row_x, tmp, tmp_gate);
            float reduced[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                reduced[r] = warp_reduce_sum<warp_size>(tmp[r]);
            }
            if (threadIdx.x < 4 && (uint32_t) (row0 + threadIdx.x) < nrows_x) {
                dst[slot*stride_channel_dst + tok*stride_col_dst + row0 + threadIdx.x] = reduced[threadIdx.x];
            }
        } else {
#pragma unroll
            for (int rb = 0; rb < 4; rb += 2) {
                if ((uint32_t) (row0 + rb) >= nrows_x) break;
                float tmp[2] = {0.0f};
                float tmp_gate[2] = {0.0f};
                mul_mat_vec_q_moe_fp2_prefetch<2, true>(
                    vx, vgate, use_gate, y, kbx_offset + rb*stride_row_x,
                    stride_row_x, blocks_per_row_x, tmp, tmp_gate);
                float red[2], red_g[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    red[r]   = warp_reduce_sum<warp_size>(tmp[r]);
                    red_g[r] = use_gate ? warp_reduce_sum<warp_size>(tmp_gate[r]) : 0.0f;
                }
                if (threadIdx.x < 2 && (uint32_t) (row0 + rb + threadIdx.x) < nrows_x) {
                    const int r_idx = row0 + rb + (int) threadIdx.x;
                    dst[slot*stride_channel_dst + tok*stride_col_dst + r_idx] =
                        apply_fusion_val(red[threadIdx.x], red_g[threadIdx.x], r_idx);
                }
            }
        }
        return;
    }

    constexpr int M_CHUNK = 4;
    constexpr int N_ITER  = has_fusion ? 2 : 4;
    const bool load_gate  = has_fusion && use_gate;

    for (int p0 = s0; p0 < s1; p0 += M_CHUNK) {
        const int m_this = (s1 - p0 < M_CHUNK) ? (s1 - p0) : M_CHUNK;
        const block_q8_1 * y_ptrs[M_CHUNK];
        int toks[M_CHUNK];
        int slots[M_CHUNK];
#pragma unroll
        for (int u = 0; u < M_CHUNK; ++u) {
            if (u < m_this) {
                const int tok  = meta[MMID_META_PT + p0 + u];
                const int slot = meta[MMID_META_PS + p0 + u];
                const uint32_t channel_y = fastmodulo((uint32_t) slot, nchannels_y);
                y_ptrs[u] = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + tok*stride_col_y;
                toks[u]   = tok;
                slots[u]  = slot;
            } else {
                y_ptrs[u] = nullptr;
                toks[u]   = 0;
                slots[u]  = 0;
            }
        }

#pragma unroll
        for (int rb = 0; rb < 4; rb += 2) {
            if ((uint32_t) (row0 + rb) >= nrows_x) break;
            const block_rocmfp2 * x_base = (const block_rocmfp2 *) vx + kbx_offset + rb*stride_row_x;
            const block_rocmfp2 * g_base = load_gate
                ? (const block_rocmfp2 *) vgate + kbx_offset + rb*stride_row_x : x_base;

            float tmp[M_CHUNK][2] = {{0.0f}};
            float tmp_gate[M_CHUNK][2] = {{0.0f}};

            for (int kbx0 = threadIdx.x / (qi/vdr); kbx0 < blocks_per_row_x;
                 kbx0 += N_ITER*blocks_per_iter) {
                uint32_t qx[N_ITER][2];
                uint8_t  ex[N_ITER][2];
                uint32_t qg[N_ITER][2];
                uint8_t  eg[N_ITER][2];

#pragma unroll
                for (int it = 0; it < N_ITER; ++it) {
                    const int kbx = kbx0 + it*blocks_per_iter;
                    if (kbx < blocks_per_row_x) {
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const block_rocmfp2 * bx = x_base + r*stride_row_x + kbx;
                            memcpy(&qx[it][r], bx->qs + 4*iqs, sizeof(uint32_t));
                            ex[it][r] = bx->e[iqs];
                            if (load_gate) {
                                const block_rocmfp2 * bg = g_base + r*stride_row_x + kbx;
                                memcpy(&qg[it][r], bg->qs + 4*iqs, sizeof(uint32_t));
                                eg[it][r] = bg->e[iqs];
                            }
                        }
                    }
                }

#pragma unroll
                for (int it = 0; it < N_ITER; ++it) {
                    const int kbx = kbx0 + it*blocks_per_iter;
                    if (kbx < blocks_per_row_x) {
                        for (int u = 0; u < m_this; ++u) {
                            const block_q8_1 * by = y_ptrs[u] + kbx*(qk/QK8_1);
                            int yq[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                yq[j] = get_int_b4(by->qs, 4*iqs + j);
                            }
                            const float yd = __low2float(by->ds);
#pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                tmp[u][r] += vec_dot_rocmfpx_fp2_q8_1_regs(
                                    qx[it][r], ex[it][r], yq, yd);
                                if (load_gate) {
                                    tmp_gate[u][r] += vec_dot_rocmfpx_fp2_q8_1_regs(
                                        qg[it][r], eg[it][r], yq, yd);
                                }
                            }
                        }
                    }
                }
            }

            for (int u = 0; u < m_this; ++u) {
                float red0 = warp_reduce_sum<warp_size>(tmp[u][0]);
                float red1 = warp_reduce_sum<warp_size>(tmp[u][1]);
                float rg0  = load_gate ? warp_reduce_sum<warp_size>(tmp_gate[u][0]) : 0.0f;
                float rg1  = load_gate ? warp_reduce_sum<warp_size>(tmp_gate[u][1]) : 0.0f;
                if (threadIdx.x == 0) {
                    float * out = dst + slots[u]*stride_channel_dst + toks[u]*stride_col_dst + row0 + rb;
                    out[0] = apply_fusion_val(red0, rg0, row0 + rb);
                    if ((uint32_t) (row0 + rb + 1) < nrows_x) {
                        out[1] = apply_fusion_val(red1, rg1, row0 + rb + 1);
                    }
                }
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, vgate, x_bias,
                         gate_bias, active_glu, glu_param0, glu_param1,
                         gate_value_scale, x_value_scale);
    }
}

// [TAG_MMID_GROUPED] grouped MoE kernel. Identical launch shape and per-warp
// structure to mul_mat_vec_q_moe (block (warp_size, tokens_per_group),
// c_rows_per_block rows per warp, same vec_dot sequence and warp reduction),
// so results are bit-exact vs that kernel. The only difference: warp w
// handles the expert-SORTED pair blockIdx.y*tokens_per_group + w instead
// of (slot = blockIdx.y, token = w). Pairs routed to the same expert are
// adjacent after sorting, so the warps of a block mostly share one expert and
// their concurrent weight reads are served once from DRAM, then from L1/L2.
// Weight traffic approaches (union of routed experts) instead of
// (n_expert_used x n_tokens) expert-matrix reads.
template <ggml_type type, int c_rows_per_block, bool has_fusion,
          bool fp3_packed24 = false, bool fp2_packed32 = false,
          int tokens_per_group = MMID_GROUPED_DEFAULT_TPG,
          bool fp2_prefetch = false>
__launch_bounds__(tokens_per_group*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_grouped(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ meta,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        const uint32_t np, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    static_assert(!fp3_packed24 || type == GGML_TYPE_Q3_0_ROCMFPX,
                  "packed FP3 grouped dispatch requires ROCmFP3 weights");
    static_assert(!fp2_packed32 || type == GGML_TYPE_Q2_0_ROCMFP2,
                  "packed FP2 grouped dispatch requires ROCmFP2 weights");

    const uint32_t p = blockIdx.y*tokens_per_group + threadIdx.y;
    if (p >= np) {
        return;
    }

    const int channel_x = meta[MMID_META_GE + p];
    const int tok       = meta[MMID_META_PT + p];
    const int slot      = meta[MMID_META_PS + p];

    const int row0             = c_rows_per_block*blockIdx.x;

    // [TAG_MMID_ADAPTIVE_K] dropped slot: contribute exact zeros (combine
    // weight is zeroed too, but dst must not hold garbage).
    if (channel_x < 0) {
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[slot*stride_channel_dst + tok*stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const uint32_t channel_y = fastmodulo((uint32_t) slot, nchannels_y);
    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + tok*stride_col_y;
    const int kbx_offset = channel_x*stride_channel_x + row0*stride_row_x;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu;
    float glu_param0 = 0.0f;
    float glu_param1 = 0.0f;
    float gate_value_scale = 1.0f;
    float x_value_scale = 1.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_param0    = fusion.glu_param0;
        glu_param1    = fusion.glu_param1;
        gate_value_scale = fusion.gate_value_scale;
        x_value_scale = fusion.x_value_scale;
    }

    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    // ROCmFP2 on gfx1151: the per-expert kernel's prefetching loop, the same
    // terms in the same kbx order as the loop below (bit-identical).
    if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2 && !fp2_packed32 && fp2_prefetch) {
        mul_mat_vec_q_moe_fp2_prefetch<c_rows_per_block, has_fusion>(
            vx, vgate, use_gate, y, kbx_offset, stride_row_x, blocks_per_row_x, tmp, tmp_gate);
    } else {
        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if constexpr (fp2_packed32) {
                    tmp[i] += vec_dot_rocmfpx_fp2_q8_1_packed32(
                        vx, &y[kby],
                        kbx_offset + i*stride_row_x + kbx, kqs);
                } else if constexpr (fp3_packed24) {
                    tmp[i] += vec_dot_rocmfpx_fp3_q8_1_packed24(
                        vx, &y[kby],
                        kbx_offset + i*stride_row_x + kbx, kqs);
                } else {
                    tmp[i] += vec_dot_q_cuda(
                        vx, &y[kby],
                        kbx_offset + i*stride_row_x + kbx, kqs);
                }
                if constexpr (has_fusion) {
                    if (use_gate) {
                        if constexpr (fp2_packed32) {
                            tmp_gate[i] += vec_dot_rocmfpx_fp2_q8_1_packed32(
                                vgate, &y[kby],
                                kbx_offset + i*stride_row_x + kbx, kqs);
                        } else if constexpr (fp3_packed24) {
                            tmp_gate[i] += vec_dot_rocmfpx_fp3_q8_1_packed24(
                                vgate, &y[kby],
                                kbx_offset + i*stride_row_x + kbx, kqs);
                        } else {
                            tmp_gate[i] += vec_dot_q_cuda(
                                vgate, &y[kby],
                                kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            if (use_bias) {
                result += x_bias[channel_x*stride_channel_dst + row0 + threadIdx.x];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if (use_gate_bias) {
                    gate_value += gate_bias[channel_x*stride_channel_dst + row0 + threadIdx.x];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(
                            gate_value, result, glu_param0, glu_param1);
                        break;
                    case GGML_GLU_OP_SWIGLU_DS4:
                        if (gate_value_scale != 1.0f) {
                            gate_value *= gate_value_scale;
                        }
                        if (x_value_scale != 1.0f) {
                            result *= x_value_scale;
                        }
                        result = ggml_cuda_op_swiglu_ds4_single(
                            gate_value, result, glu_param0);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[slot*stride_channel_dst + tok*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, vgate, x_bias,
                         gate_bias, active_glu, glu_param0, glu_param1,
                         gate_value_scale, x_value_scale, tmp_gate);
    }
}

template <ggml_type type, bool fp3_packed24 = false,
          bool fp2_packed32 = false,
          int tokens_per_group = MMID_GROUPED_DEFAULT_TPG,
          bool fp2_prefetch = false>
static void mul_mat_vec_q_moe_grouped_launch(
        const void * vx, const void * vy, const int32_t * meta, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const int np, const int warp_size, cudaStream_t stream) {

    constexpr int rows_per_block = 4;
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1)/rows_per_block;
    const dim3 block_nums(
        nblocks_rows, (np + tokens_per_group - 1)/tokens_per_group);
    const dim3 block_dims(warp_size, tokens_per_group);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if (has_fusion) {
        mul_mat_vec_q_moe_grouped<
            type, rows_per_block, true, fp3_packed24, fp2_packed32,
            tokens_per_group, fp2_prefetch>
            <<<block_nums, block_dims, 0, stream>>>(
                vx, vy, meta, fusion, dst, (uint32_t) np, ncols_x,
                nchannels_y, nrows_x, stride_row_x, stride_col_y,
                stride_col_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst);
    } else {
        mul_mat_vec_q_moe_grouped<
            type, rows_per_block, false, fp3_packed24, fp2_packed32,
            tokens_per_group, fp2_prefetch>
            <<<block_nums, block_dims, 0, stream>>>(
                vx, vy, meta, fusion, dst, (uint32_t) np, ncols_x,
                nchannels_y, nrows_x, stride_row_x, stride_col_y,
                stride_col_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst);
    }
}

// The prefetching ROCmFP2 loop (mul_mat_vec_q_moe_fp2_prefetch), for the
// per-expert and the grouped expert kernels: LUCE_CUDA_MMVQ_MOE_FP2_PREFETCH=0/1
// wins; unset, gfx1151 only.
static bool mmvq_moe_fp2_prefetch_on(const int cc) {
    static const int setting = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_FP2_PREFETCH");
        if (e == nullptr) return -1;
        return (e[0] == '1' && e[1] == '\0') ? 1 : 0;
    }();
    return setting >= 0 ? setting == 1 : is_gfx1151(cc);
}

static bool mul_mat_vec_q_grouped_dispatch(
        const ggml_type type, const void * vx, const void * vy, const int32_t * meta,
        const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int nchannels_y,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int max_groups, cudaStream_t stream) {

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const uint3 nchannels_y_fd = init_fastdiv_values((uint32_t) nchannels_y);
    switch (type) {
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q5_0>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q4_0>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q4_1>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q5_1>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q8_0>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q4_K>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q5_K>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q6_K>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_IQ4_NL>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q4_0_ROCMFP4_FAST:
            mul_mat_vec_q_moe_grouped_launch<
                GGML_TYPE_Q4_0_ROCMFP4_FAST>(
                    vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd,
                    nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst,
                    max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q2_0_ROCMFP2:
            if (mmvq_env_flag("LUCE_CUDA_MMVQ_MOE_FP2_PACKED32")) {
                mul_mat_vec_q_moe_grouped_launch<
                    GGML_TYPE_Q2_0_ROCMFP2, false, true>(
                        vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd,
                        nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        max_groups, warp_size, stream);
            } else if (mmvq_moe_fp2_prefetch_on(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
                if (nrows_x % 4 == 0) {
                    const dim3 block_nums((nrows_x + 7) / 8, max_groups);
                    const dim3 block_dims(warp_size, 2);
                    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
                    if (has_fusion) {
                        mul_mat_vec_q_moe_fp2_exp_batched<true><<<block_nums, block_dims, 0, stream>>>(
                            vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst);
                    } else {
                        mul_mat_vec_q_moe_fp2_exp_batched<false><<<block_nums, block_dims, 0, stream>>>(
                            vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst);
                    }
                } else {
                    mul_mat_vec_q_moe_grouped_launch<
                        GGML_TYPE_Q2_0_ROCMFP2, false, false, MMID_GROUPED_DEFAULT_TPG, true>(
                            vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd,
                            nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst,
                            max_groups, warp_size, stream);
                }
            } else {
                mul_mat_vec_q_moe_grouped_launch<
                    GGML_TYPE_Q2_0_ROCMFP2>(
                        vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd,
                        nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        max_groups, warp_size, stream);
            }
            return true;
        case GGML_TYPE_Q3_0_ROCMFPX: {
            const bool packed =
                mmvq_env_flag("LUCE_CUDA_MMVQ_MOE_FP3_PACKED24") &&
                std::getenv(
                    "LUCE_CUDA_MMVQ_MOE_FP3_PACKED24_RUNTIME_DISABLE") ==
                    nullptr;
            if (packed) {
                mul_mat_vec_q_moe_grouped_launch<
                    GGML_TYPE_Q3_0_ROCMFPX, true, false,
                    MMID_GROUPED_FP3_TPG>(
                        vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd,
                        nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        max_groups, warp_size, stream);
            } else {
                mul_mat_vec_q_moe_grouped_launch<
                    GGML_TYPE_Q3_0_ROCMFPX, false, false,
                    MMID_GROUPED_FP3_TPG>(
                        vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd,
                        nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        max_groups, warp_size, stream);
            }
            return true;
        }
        default:
            return false;
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false,
        const bool width_invariant = false, const int invariant_rpb = 1, const int invariant_lds_waves = 0) {
    const int shape_cols = width_invariant ? 1 : ncols_dst;
    const int nwarps = calc_nwarps(type, shape_cols, table_id);
    const int rpb = (width_invariant && invariant_rpb > 1 && nwarps == 1 && !small_k)
        ? invariant_rpb : calc_rows_per_block(shape_cols, table_id, small_k, nwarps);
    const int block_waves = invariant_lds_waves > 0 ? invariant_lds_waves : 1;
    const int64_t nblocks = (nrows_x + rpb*block_waves - 1) / (rpb*block_waves);
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps*block_waves, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false,
         int fixed_ncols_x = 0, bool unroll_k_loop_2 = false,
         bool reuse_rocmfp4_weights = false,
         bool fp3_packed24 = false, bool fp4_x4 = false,
         bool width_invariant = false, int row_warps = 1, int wave_rows = 1, int invariant_rpb = 1, int invariant_lds_waves = 0>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream, const bool ids_tokenwise_samples = false) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if (has_fusion) {
        mul_mat_vec_q<type, c_ncols_dst, true, small_k, fixed_ncols_x,
                      unroll_k_loop_2, reuse_rocmfp4_weights, fp3_packed24,
                      fp4_x4, width_invariant, row_warps, wave_rows, invariant_rpb, invariant_lds_waves><<<block_nums, block_dims, nbytes_shared, stream>>>
            (vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
             channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
             sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, ids_tokenwise_samples);
        return;
    }

    mul_mat_vec_q<type, c_ncols_dst, false, small_k, fixed_ncols_x,
                  unroll_k_loop_2, reuse_rocmfp4_weights, fp3_packed24,
                  fp4_x4, width_invariant, row_warps, wave_rows, invariant_rpb, invariant_lds_waves><<<block_nums, block_dims, nbytes_shared, stream>>>
        (vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, ids_tokenwise_samples);
}

template <ggml_type type, int fixed_ncols_x, int row_warps = 1, int wave_rows = 1>
static void mul_mat_vec_rocmfpx_fixed_k_launch(
        const void * vx, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t nchannels_dst, const uint32_t stride_row_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t nsamples_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y,
        const uint32_t stride_sample_dst, const uint32_t ids_stride,
        const int warp_size, cudaStream_t stream, const bool ids_tokenwise_samples = false) {
    static_assert(type == GGML_TYPE_Q3_0_ROCMFPX ||
                  type == GGML_TYPE_Q2_0_ROCMFP2 ||
                  type == GGML_TYPE_IQ2_XXS ||
                  type == GGML_TYPE_IQ3_XXS,
                  "fixed-K helper is limited to profiled ROCmFP2/FP3/IQ2_XXS/IQ3_XXS kernels");
    static_assert(fixed_ncols_x == 2048 || fixed_ncols_x == 4096 ||
                  fixed_ncols_x == 2304 || fixed_ncols_x == 5120,
                  "fixed-K helper compiled an unexpected DS4/DS4.1 shape");

    GGML_ASSERT(nrows_x % (row_warps*wave_rows) == 0);
    const dim3 block_nums(nrows_x / (row_warps*wave_rows), nchannels_dst, nsamples_dst);
    const dim3 block_dims(warp_size, row_warps, 1);
    mul_mat_vec_q_switch_fusion<type, 1, false, fixed_ncols_x,
                                false, false, false, false, false, row_warps, wave_rows>(
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x,
        stride_col_y, stride_col_dst, channel_ratio, stride_channel_x,
        stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
        stride_sample_y, stride_sample_dst, block_nums, block_dims, 0,
        ids_stride, stream, ids_tokenwise_samples);
}

// gfx1151 fixed-K single-column launches (profiled DS4 shapes), shared by the dispatcher below and
// mmvq_moe_matches_single_column.
static bool mmvq_rocmfp3_fixed_k(const int cc, const int ncols_x) {
    return is_gfx1151(cc) && ncols_x == 2048;
}

static bool mmvq_rocmfp2_fixed_k(const int cc, const int ncols_x) {
    return is_gfx1151(cc) && (ncols_x == 4096 || ncols_x == 2048);
}

static void mul_mat_vec_rocmfp4_unroll2_launch(
        const void * vx, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t nchannels_dst, const uint32_t stride_row_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t nsamples_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y,
        const uint32_t stride_sample_dst, const uint32_t ids_stride,
        const int warp_size, cudaStream_t stream, const bool ids_tokenwise_samples = false) {
    const dim3 block_nums(nrows_x, nchannels_dst, nsamples_dst);
    const dim3 block_dims(warp_size, 1, 1);
    mul_mat_vec_q_switch_fusion<GGML_TYPE_Q4_0_ROCMFP4_FAST, 1, false, 0, true>(
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x,
        stride_col_y, stride_col_dst, channel_ratio, stride_channel_x,
        stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
        stride_sample_y, stride_sample_dst, block_nums, block_dims, 0,
        ids_stride, stream, ids_tokenwise_samples);
}

template <int ncols_dst>
static void mul_mat_vec_rocmfp4_reuse_launch(
        const void * vx, const void * vy,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t nchannels_dst, const uint32_t stride_row_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t nsamples_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y,
        const uint32_t stride_sample_dst, const uint32_t ids_stride,
        const int warp_size, const mmvq_parameter_table_id table_id,
        cudaStream_t stream) {
    static_assert(ncols_dst >= 2 && ncols_dst <= ROCMFP4_REUSE_MAX_COLS,
                  "weight reuse covers two to sixteen dense columns");
    const auto dims = calc_launch_params<GGML_TYPE_Q4_0_ROCMFP4_FAST>(
        ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
    mul_mat_vec_q_switch_fusion<
        GGML_TYPE_Q4_0_ROCMFP4_FAST, ncols_dst, false, 0, false, true>(
            vx, vy, nullptr, fusion, dst, ncols_x, nchannels_y, stride_row_x,
            stride_col_y, stride_col_dst, channel_ratio, stride_channel_x,
            stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
            stride_sample_y, stride_sample_dst, dims.first, dims.second, 0,
            ids_stride, stream);
}

template <ggml_type type, int rows_per_block, int warp_groups = 1,
          bool fp3_packed24 = false, bool fp2_packed32 = false,
          bool prefetch = false>
static void mul_mat_vec_q_moe_launch_rpb(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream,
        const bool sparse_warp_blocks, const bool compact_masked_ids,
        const bool aligned_shared_ids) {

    static_assert(rows_per_block == 1 || rows_per_block == 2 ||
                  rows_per_block == 4 || rows_per_block == 8,
                  "unsupported MoE rows-per-block variant");
    static_assert(warp_groups == 1 || warp_groups == 2,
                  "unsupported MoE warp-group variant");
    const int active_warp_groups = sparse_warp_blocks ? 1 : warp_groups;
    const int64_t rows_per_grid_block =
        (int64_t) rows_per_block * active_warp_groups;
    const int64_t nblocks_rows =
        (nrows_x + rows_per_grid_block - 1) / rows_per_grid_block;
    const dim3 block_nums(
        nblocks_rows,
        sparse_warp_blocks ? nchannels_dst * ncols_dst : nchannels_dst);
    const dim3 block_dims(
        warp_size,
        sparse_warp_blocks ? 1 : ncols_dst * active_warp_groups);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if (has_fusion) {
        if (sparse_warp_blocks) {
            mul_mat_vec_q_moe<type, rows_per_block, 1, true, true,
                              fp3_packed24, fp2_packed32, prefetch><<<block_nums, block_dims, 0, stream>>>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, nchannels_dst, ids_stride,
                compact_masked_ids, aligned_shared_ids);
        } else {
            mul_mat_vec_q_moe<type, rows_per_block, warp_groups, true, false,
                              fp3_packed24, fp2_packed32, prefetch><<<block_nums, block_dims, 0, stream>>>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, nchannels_dst, ids_stride,
                compact_masked_ids, aligned_shared_ids);
        }
    } else {
        if (sparse_warp_blocks) {
            mul_mat_vec_q_moe<type, rows_per_block, 1, false, true,
                              fp3_packed24, fp2_packed32, prefetch><<<block_nums, block_dims, 0, stream>>>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, nchannels_dst, ids_stride,
                compact_masked_ids, aligned_shared_ids);
        } else {
            mul_mat_vec_q_moe<type, rows_per_block, warp_groups, false, false,
                              fp3_packed24, fp2_packed32, prefetch><<<block_nums, block_dims, 0, stream>>>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, nchannels_dst, ids_stride,
                compact_masked_ids, aligned_shared_ids);
        }
    }
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    static const bool sparse_warp_blocks = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_SPARSE_WARP_BLOCKS");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    static const bool compact_masked_ids = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_COMPACT_MASKED_IDS");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    static const bool aligned_shared_ids =
        mmvq_env_flag("LUCE_CUDA_MMVQ_MOE_ALIGN_SHARED_IDS");
    static const int configured_rows_per_block = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_ROWS_PER_BLOCK");
        if (!e || !e[0]) return 0;
        const int value = std::atoi(e);
        return value == 1 || value == 2 || value == 4 || value == 8
            ? value : 2;
    }();
    const bool gfx1151 = is_gfx1151(
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
    int tuned_rows_per_block =
        configured_rows_per_block > 0 ? configured_rows_per_block : 2;
    if (configured_rows_per_block == 0 && gfx1151 &&
        ncols_dst >= 2 && ncols_dst <= 5) {
        // Real DS4 shapes on wave32 prefer one output row per warp for fused
        // ROCmFP2 gate/up and unfused ROCmFP3 down.  Keep the opposite fusion
        // cases and unmeasured widths on the established two-row schedule.
        if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2) {
            if (fusion.gate != nullptr) tuned_rows_per_block = 1;
        } else if constexpr (type == GGML_TYPE_Q3_0_ROCMFPX) {
            if (fusion.gate == nullptr) tuned_rows_per_block = 1;
        }
    }
    static const bool q2_warp_groups = []() {
        const char * e =
            std::getenv("LUCE_CUDA_MMVQ_MOE_Q2_WARP_GROUPS");
        return e && e[0] == '2' && e[1] == '\0';
    }();
    static const bool q4_warp_groups = []() {
        const char * e =
            std::getenv("LUCE_CUDA_MMVQ_MOE_Q4_WARP_GROUPS");
        return e && e[0] == '2' && e[1] == '\0';
    }();
    // Explicit LUCE_CUDA_MMVQ_MOE_FP3_PACKED24 wins; unset defaults to the
    // packed kernel on gfx1151 only.
    static const int fp3_packed24_setting = []() {
        const char * e =
            std::getenv("LUCE_CUDA_MMVQ_MOE_FP3_PACKED24");
        if (e == nullptr) return -1;
        return (e[0] == '1' && e[1] == '\0') ? 1 : 0;
    }();
    const bool fp3_packed24 =
        (fp3_packed24_setting >= 0 ? fp3_packed24_setting == 1
                                   : gfx1151) &&
        std::getenv("LUCE_CUDA_MMVQ_MOE_FP3_PACKED24_RUNTIME_DISABLE") == nullptr;
    static const bool fp2_packed32 = []() {
        const char * e =
            std::getenv("LUCE_CUDA_MMVQ_MOE_FP2_PACKED32");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    const bool fp2_prefetch = mmvq_moe_fp2_prefetch_on(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
    GGML_UNUSED(fp2_prefetch);

#define GGML_MOE_LAUNCH_RPB(RPB) \
    mul_mat_vec_q_moe_launch_rpb<type, RPB, 1>( \
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, \
        stride_channel_x, stride_channel_y, stride_channel_dst, \
        ncols_dst, ids_stride, warp_size, nchannels_dst, stream, \
        sparse_warp_blocks, compact_masked_ids, aligned_shared_ids)

#define GGML_MOE_LAUNCH_TWO_WARP_GROUPS() \
    mul_mat_vec_q_moe_launch_rpb<type, 2, 2>( \
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, \
        stride_channel_x, stride_channel_y, stride_channel_dst, \
        ncols_dst, ids_stride, warp_size, nchannels_dst, stream, \
        sparse_warp_blocks, compact_masked_ids, aligned_shared_ids)

#define GGML_MOE_LAUNCH_FP3_PACKED24(RPB, WARP_GROUPS) \
    mul_mat_vec_q_moe_launch_rpb<type, RPB, WARP_GROUPS, true>( \
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, \
        stride_channel_x, stride_channel_y, stride_channel_dst, \
        ncols_dst, ids_stride, warp_size, nchannels_dst, stream, \
        sparse_warp_blocks, compact_masked_ids, aligned_shared_ids)

#define GGML_MOE_LAUNCH_FP2_PACKED32(RPB, WARP_GROUPS) \
    mul_mat_vec_q_moe_launch_rpb<type, RPB, WARP_GROUPS, false, true>( \
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, \
        stride_channel_x, stride_channel_y, stride_channel_dst, \
        ncols_dst, ids_stride, warp_size, nchannels_dst, stream, \
        sparse_warp_blocks, compact_masked_ids, aligned_shared_ids)

#define GGML_MOE_LAUNCH_PREFETCH(RPB, WARP_GROUPS) \
    mul_mat_vec_q_moe_launch_rpb<type, RPB, WARP_GROUPS, false, false, true>( \
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, \
        stride_channel_x, stride_channel_y, stride_channel_dst, \
        ncols_dst, ids_stride, warp_size, nchannels_dst, stream, \
        sparse_warp_blocks, compact_masked_ids, aligned_shared_ids)

    // gfx1151 Q4_K: the prefetching loop, two rows per wave (bench_qn_moe at
    // 3 tokens, 6 of 10 picks masked: 91 us per layer against 97 at one row
    // and 94 at four; the same bits at each, see vec_dot_q4_K_q8_1_regs_acc).
    // ggml_backend_cuda_set_mmvq_moe_prefetch_rows_override picks another
    // count for tests. An explicit LUCE_CUDA_MMVQ_MOE_ROWS_PER_BLOCK or the
    // sparse block layout keeps the generic loop.
    if constexpr (type == GGML_TYPE_Q4_K) {
        if (gfx1151 && configured_rows_per_block == 0 && !sparse_warp_blocks) {
            switch (ggml_cuda_mmvq_moe_prefetch_rows_override()) {
                case 1:  GGML_MOE_LAUNCH_PREFETCH(1, 1); return;
                case 4:  GGML_MOE_LAUNCH_PREFETCH(4, 1); return;
                default: GGML_MOE_LAUNCH_PREFETCH(2, 1); return;
            }
        }
    }

    // The affine FP2 dot reads more than the packed word and scale byte, so
    // that layout keeps the generic loop.
#ifndef ROCMFP2_AFFINE
    if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2) {
        if (fp2_prefetch &&
            (tuned_rows_per_block == 1 || tuned_rows_per_block == 2) &&
            !sparse_warp_blocks) {
            if (tuned_rows_per_block == 1) {
                GGML_MOE_LAUNCH_PREFETCH(1, 1);
            } else if ((q2_warp_groups && ncols_dst == 2) ||
                (q4_warp_groups && ncols_dst == 4)) {
                GGML_MOE_LAUNCH_PREFETCH(2, 2);
            } else {
                GGML_MOE_LAUNCH_PREFETCH(2, 1);
            }
            return;
        }
    }
#endif // ROCMFP2_AFFINE

    if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2) {
        if (fp2_packed32 &&
            (tuned_rows_per_block == 1 || tuned_rows_per_block == 2) &&
            !sparse_warp_blocks) {
            if (tuned_rows_per_block == 1) {
                GGML_MOE_LAUNCH_FP2_PACKED32(1, 1);
            } else if ((q2_warp_groups && ncols_dst == 2) ||
                (q4_warp_groups && ncols_dst == 4)) {
                GGML_MOE_LAUNCH_FP2_PACKED32(2, 2);
            } else {
                GGML_MOE_LAUNCH_FP2_PACKED32(2, 1);
            }
            return;
        }
    }

    if constexpr (type == GGML_TYPE_Q3_0_ROCMFPX) {
        if (fp3_packed24 &&
            (tuned_rows_per_block == 1 || tuned_rows_per_block == 2) &&
            !sparse_warp_blocks) {
            if (tuned_rows_per_block == 1) {
                GGML_MOE_LAUNCH_FP3_PACKED24(1, 1);
            } else if ((q2_warp_groups && ncols_dst == 2) ||
                (q4_warp_groups && ncols_dst == 4)) {
                GGML_MOE_LAUNCH_FP3_PACKED24(2, 2);
            } else {
                GGML_MOE_LAUNCH_FP3_PACKED24(2, 1);
            }
            return;
        }
    }

    if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2 ||
                  type == GGML_TYPE_Q3_0_ROCMFPX) {
        if (((q2_warp_groups && ncols_dst == 2) ||
             (q4_warp_groups && ncols_dst == 4)) &&
            tuned_rows_per_block == 2 && !sparse_warp_blocks) {
            GGML_MOE_LAUNCH_TWO_WARP_GROUPS();
        } else {
            switch (tuned_rows_per_block) {
                case 1: GGML_MOE_LAUNCH_RPB(1); break;
                case 4: GGML_MOE_LAUNCH_RPB(4); break;
                case 8: GGML_MOE_LAUNCH_RPB(8); break;
                default: GGML_MOE_LAUNCH_RPB(2); break;
            }
        }
    } else {
        GGML_MOE_LAUNCH_RPB(2);
    }
#undef GGML_MOE_LAUNCH_TWO_WARP_GROUPS
#undef GGML_MOE_LAUNCH_FP2_PACKED32
#undef GGML_MOE_LAUNCH_PREFETCH
#undef GGML_MOE_LAUNCH_FP3_PACKED24
#undef GGML_MOE_LAUNCH_RPB
}

// MUL_MAT op_params[2] of a product flagged by ggml_backend_cuda_mul_mat_rdna4_rows ([1] is the whole-row lanes flag).
constexpr int     kMulMatRdna4RowsParam = 2;
constexpr int32_t kMulMatRdna4Rows      = 0x52345138;   // "R4Q8"

#if defined(GGML_USE_HIP)
// RDNA4 Q8_0 dense MMVQ (HIP builds only).
//
// On RDNA4 the one-column Q8_0 kernel, and the batch-invariant multi-column
// launch that keeps its block shape (DSpark verify), run eight waves per
// output row: wave w, lane l takes quant block 8*w + l/4 (+64 per K step),
// quarter l%4, accumulates one FMA chain per lane, and the waves' partials
// are added in wave order before the lane butterfly.  For DS4.1 projections
// (K = 1280..8192) that is one to four K steps per eight-wave block, so the
// time goes into block launch, the LDS exchange and the barrier, and every
// column's activations are reloaded for every row.
//
// This kernel computes exactly the same arithmetic: each lane keeps the
// partial of every virtual wave it covers (c_vw physical waves share the
// eight virtual waves), sums them in virtual-wave order and runs the same
// butterfly.  Each physical wave covers c_rows rows that share one load of
// each activation fragment.  Every output is bit-identical to the eight-wave
// kernel at every width, so decode and verify stay consistent.
#define MMVQ_Q8_RDNA4_MAX_COLS 8

// twin.x set: a second matrix of the same activations (ggml_cuda_mmvq_rdna4_twin). Blocks from nblocks_first on
// compute its rows, numbered from its own first block, into its own output: each row gets the block shape and
// arithmetic of the matrix's own launch, so both outputs are bit-identical to two launches.
struct mmvq_q8_twin {
    const void * x = nullptr;
    float * dst = nullptr;
    int nblocks_first = 0;
    int nrows = 0;
    int stride_col_dst = 0;
};

// glu: vx is the up matrix, vx_gate the gate matrix of the same shape; each
// product keeps the single kernel's partials and reduction, and dst gets the GLU
// kernel's value: ggml_cuda_op_swiglu_ds4_single(gate, up, glu_limit) for
// GGML_GLU_OP_SWIGLU_DS4, silu(gate) * up for GGML_GLU_OP_SWIGLU.
//
// c_nvu < 8 (one physical wave per row group, c_vw == 1): rows of at most 8*c_nvu
// blocks, whose virtual waves c_nvu..7 never read a block. Their partials stay
// +0.0 in the reference and only add zeros; one exact +0.0 keeps its sign of zero.
//
// c_silu: dst gets op_silu(silu_scale * t + silu_bias) of each product t, the value scale_silu_kernel computes from
// the stored product (the qwen4exp hyper-connection down projection, ggml_cuda_hc_mix_rdna4).
template <int ncols_dst, int c_rows, int c_vw, int c_row_groups, bool glu = false, int c_nvu = 8, bool c_silu = false>
__launch_bounds__(32*c_vw*c_row_groups, 1)
static __global__ void mul_mat_vec_q8_0_rdna4(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y,
        const int stride_col_dst, const uint3 channel_ratio, const int stride_channel_x,
        const int stride_channel_y, const int stride_channel_dst, const uint3 sample_ratio,
        const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int kb_off, const void * __restrict__ vx_gate, const float glu_limit, const int glu_op,
        const mmvq_q8_twin twin, const float silu_scale = 1.0f, const float silu_bias = 0.0f) {
    constexpr int nvirt = 8;               // waves of the reference block
    constexpr int nq    = c_vw == 1 ? c_nvu : nvirt / c_vw;   // virtual waves per physical wave that read blocks
    static_assert(nvirt % c_vw == 0, "c_vw must divide eight");
    static_assert(c_nvu == nvirt || (c_vw == 1 && c_nvu >= 1 && c_nvu < nvirt), "short rows need one wave per row group");

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int g    = wave % c_vw;
    const int rg   = wave / c_vw;
    const int quarter = lane & 3;
    const int boff    = lane >> 2;
    const bool in_twin = twin.x != nullptr && (int) blockIdx.x >= twin.nblocks_first;
    const int bx = in_twin ? (int) blockIdx.x - twin.nblocks_first : (int) blockIdx.x;
    const void * vxs = in_twin ? twin.x : vx;
    const int nrows = in_twin ? twin.nrows : nrows_x;
    const int col_dst = in_twin ? twin.stride_col_dst : stride_col_dst;
    if (in_twin) dst = twin.dst;
    const int row_base = (bx*c_row_groups + rg)*c_rows;
    const int nb = ncols_x / QK8_0;

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_dst*stride_sample_y + channel_dst*stride_channel_y;
    const block_q8_0 * x = ((const block_q8_0 *) vxs) + sample_x*stride_sample_x + channel_x*stride_channel_x;

    const block_q8_0 * xg = glu ? ((const block_q8_0 *) vx_gate) + sample_x*stride_sample_x + channel_x*stride_channel_x : x;

    const block_q8_0 * xr[c_rows];
    const block_q8_0 * xgr[c_rows];
    bool row_ok[c_rows];
#pragma unroll
    for (int r = 0; r < c_rows; ++r) {
        const int row = row_base + r;
        row_ok[r] = row < nrows;
        xr[r]  = x  + (int64_t) (row_ok[r] ? row : 0)*stride_row_x;
        xgr[r] = xg + (int64_t) (row_ok[r] ? row : 0)*stride_row_x;
    }

    float part[c_rows][ncols_dst][nq];
    float partg[glu ? c_rows : 1][ncols_dst][nq];
#pragma unroll
    for (int r = 0; r < c_rows; ++r)
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j)
#pragma unroll
            for (int q = 0; q < nq; ++q) {
                part[r][j][q] = 0.0f;
                if constexpr (glu) partg[r][j][q] = 0.0f;
            }

    // kb_off > 0: the rows are a column range starting at block kb_off of
    // wider rows (ggml_backend_cuda_mul_mat_whole_row_lanes). Each block takes
    // the lane and K step it takes in the whole rows, so every partial adds
    // the same terms in the same order as the whole rows times a src1 that is
    // zero outside the range: those products only add exact zeros.
    for (int k0 = (kb_off/64)*64; k0 < kb_off + nb; k0 += 64) {
#pragma unroll
        for (int q = 0; q < nq; ++q) {
            const int kbx = k0 + 8*(g + c_vw*q) + boff - kb_off;
            if (kbx >= 0 && kbx < nb) {
                int   u0[ncols_dst];
                int   u1[ncols_dst];
                float dy[ncols_dst];
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const block_q8_1 * by = y + j*stride_col_y + kbx;
                    u0[j] = get_int_b4(by->qs, 2*quarter + 0);
                    u1[j] = get_int_b4(by->qs, 2*quarter + 1);
                    dy[j] = __low2half(by->ds);
                }
#pragma unroll
                for (int r = 0; r < c_rows; ++r) {
                    const block_q8_0 * bx = xr[r] + kbx;
                    const int   v0 = get_int_b2(bx->qs, 2*quarter + 0);
                    const int   v1 = get_int_b2(bx->qs, 2*quarter + 1);
                    const float dx = bx->d;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        int sumi = 0;
                        sumi = ggml_cuda_dp4a(v0, u0[j], sumi);
                        sumi = ggml_cuda_dp4a(v1, u1[j], sumi);
                        part[r][j][q] += dx*dy[j] * ((float) sumi);
                    }
                    if constexpr (glu) {
                        const block_q8_0 * bg = xgr[r] + kbx;
                        const int   g0 = get_int_b2(bg->qs, 2*quarter + 0);
                        const int   g1 = get_int_b2(bg->qs, 2*quarter + 1);
                        const float dg = bg->d;
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            int sumg = 0;
                            sumg = ggml_cuda_dp4a(g0, u0[j], sumg);
                            sumg = ggml_cuda_dp4a(g1, u1[j], sumg);
                            partg[r][j][q] += dg*dy[j] * ((float) sumg);
                        }
                    }
                }
            }
        }
    }

    float sum[c_rows][ncols_dst];
    float sumg[glu ? c_rows : 1][ncols_dst];
    if constexpr (c_vw == 1) {
#pragma unroll
        for (int r = 0; r < c_rows; ++r)
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                float t = part[r][j][0];
#pragma unroll
                for (int q = 1; q < nq; ++q) {
                    t += part[r][j][q];
                }
                if constexpr (nq < nvirt) t = __fadd_rn(t, 0.0f);
                sum[r][j] = t;
                if constexpr (glu) {
                    float tg = partg[r][j][0];
#pragma unroll
                    for (int q = 1; q < nq; ++q) {
                        tg += partg[r][j][q];
                    }
                    if constexpr (nq < nvirt) tg = __fadd_rn(tg, 0.0f);
                    sumg[r][j] = tg;
                }
            }
    } else {
        __shared__ float sh[c_row_groups][c_vw][c_rows][ncols_dst][nq][32];
        __shared__ float shg[glu ? c_row_groups : 1][glu ? c_vw : 1][glu ? c_rows : 1][ncols_dst][glu ? nq : 1][32];
#pragma unroll
        for (int r = 0; r < c_rows; ++r)
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j)
#pragma unroll
                for (int q = 0; q < nq; ++q) {
                    sh[rg][g][r][j][q][lane] = part[r][j][q];
                    if constexpr (glu) shg[rg][g][r][j][q][lane] = partg[r][j][q];
                }
        __syncthreads();
        if (g != 0) {
            return;
        }
#pragma unroll
        for (int r = 0; r < c_rows; ++r)
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                float t = sh[rg][0][r][j][0][lane];
#pragma unroll
                for (int v = 1; v < nvirt; ++v) {
                    t += sh[rg][v % c_vw][r][j][v / c_vw][lane];
                }
                sum[r][j] = t;
                if constexpr (glu) {
                    float tg = shg[rg][0][r][j][0][lane];
#pragma unroll
                    for (int v = 1; v < nvirt; ++v) {
                        tg += shg[rg][v % c_vw][r][j][v / c_vw][lane];
                    }
                    sumg[r][j] = tg;
                }
            }
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst;
#pragma unroll
    for (int r = 0; r < c_rows; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float t = warp_reduce_sum<32>(sum[r][j]);
            if constexpr (glu) {
                const float tg = warp_reduce_sum<32>(sumg[r][j]);
                if (lane == 0 && row_ok[r]) {
                    dst[j*col_dst + row_base + r] = glu_op == GGML_GLU_OP_SWIGLU
                        ? t * ggml_cuda_op_silu_single(tg) : ggml_cuda_op_swiglu_ds4_single(tg, t, glu_limit);
                }
            } else if (lane == 0 && row_ok[r]) {
                dst[j*col_dst + row_base + r] = c_silu ? ggml_cuda_op_silu_single(silu_scale * t + silu_bias) : t;
            }
        }
    }
}

static bool mmvq_q8_0_rdna4_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_Q8_RDNA4");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

template <int ncols_dst, int c_rows, int c_vw, int c_row_groups, int c_nvu = 8>
static void mul_mat_vec_q8_0_rdna4_launch_cfg(
        const void * vx, const void * vy, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y,
        const int stride_col_dst, const int nchannels_dst, const uint3 channel_ratio,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_dst, const uint3 sample_ratio, const int stride_sample_x,
        const int stride_sample_y, const int stride_sample_dst, const int kb_off, const mmvq_q8_twin & twin_in,
        cudaStream_t stream) {
    constexpr int rows_per_block = c_rows*c_row_groups;
    const int nblocks = (nrows_x + rows_per_block - 1)/rows_per_block;
    mmvq_q8_twin twin = twin_in;
    int nblocks_twin = 0;
    if (twin.x) {
        GGML_ASSERT(nchannels_dst == 1 && nsamples_dst == 1 && kb_off == 0);
        twin.nblocks_first = nblocks;
        nblocks_twin = (twin.nrows + rows_per_block - 1)/rows_per_block;
    }
    const dim3 block_nums(nblocks + nblocks_twin, nchannels_dst, nsamples_dst);
    const dim3 block_dims(32, c_vw*c_row_groups, 1);
    mul_mat_vec_q8_0_rdna4<ncols_dst, c_rows, c_vw, c_row_groups, false, c_nvu><<<block_nums, block_dims, 0, stream>>>(
        vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, kb_off, nullptr, 0.0f, 0, twin);
}

// The gate/up pair with SwiGLU-DS4 or SwiGLU (ggml_cuda_mmvq_rdna4_glu_pair): one block
// shape, two rows per wave over four waves, whose cross-wave partials of both
// products fit the LDS at eight columns. Every shape is bit-exact, so the pair
// gives the value of the two table-shaped products and the GLU kernel.
template <int ncols_dst>
static void mul_mat_vec_q8_0_rdna4_launch_glu(
        const void * vx, const void * vx_gate, const void * vy, float * dst, const float glu_limit, const int glu_op,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y,
        const int stride_col_dst, const int nchannels_dst, const uint3 channel_ratio,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_dst, const uint3 sample_ratio, const int stride_sample_x,
        const int stride_sample_y, const int stride_sample_dst, cudaStream_t stream) {
    constexpr int c_rows = 2, c_vw = 4, c_row_groups = 1;
    static_assert(2u*c_row_groups*c_vw*c_rows*ncols_dst*(8/c_vw)*32*sizeof(float) <= 65536,
                  "both products' partials must fit the LDS");
    constexpr int rows_per_block = c_rows*c_row_groups;
    const dim3 block_nums((nrows_x + rows_per_block - 1)/rows_per_block, nchannels_dst, nsamples_dst);
    const dim3 block_dims(32, c_vw*c_row_groups, 1);
    mul_mat_vec_q8_0_rdna4<ncols_dst, c_rows, c_vw, c_row_groups, true><<<block_nums, block_dims, 0, stream>>>(
        vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, 0, vx_gate, glu_limit, glu_op, mmvq_q8_twin{});
}

// The block shape mul_mat_vec_q8_0_rdna4_launch_nc picks for rows of nb blocks (0..3 from the table, in its order).
static int mmvq_q8_rdna4_shape(const int nb, const int64_t rows, const int kb_off) {
    if (kb_off == 0 && nb <= 16) return 0;
    if (kb_off == 0 && nb <= 24) return 1;
    if (rows <= 1024 || nb <= 64) return 2;
    return 3;
}

template <int ncols_dst>
static void mul_mat_vec_q8_0_rdna4_launch_nc(
        const void * vx, const void * vy, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y,
        const int stride_col_dst, const int nchannels_dst, const uint3 channel_ratio,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_dst, const uint3 sample_ratio, const int stride_sample_x,
        const int stride_sample_y, const int stride_sample_dst, const int kb_off, const mmvq_q8_twin & twin,
        cudaStream_t stream) {
#define Q8_RDNA4_LAUNCH(R, VW, G, ...) \
    mul_mat_vec_q8_0_rdna4_launch_cfg<ncols_dst, R, VW, G, ##__VA_ARGS__>(vx, vy, dst, ncols_x, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio, \
        stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio, \
        stride_sample_x, stride_sample_y, stride_sample_dst, kb_off, twin, stream)
    // Block shapes from the gfx1201 sweep of the DS4.1 dense projections
    // (server/test/bench/bench_ds41_q8_mmvq.cpp). Few rows (attn_kv, 512) or one
    // K step per row (attn_q_b, K=1280): four waves share a row pair's eight
    // virtual waves and two row pairs share a block, which keeps enough
    // loads in flight. Long rows over many rows: eight waves per row pair.
    const int nb = ncols_x / QK8_0;
    const int64_t rows = (int64_t) nrows_x * nchannels_dst * nsamples_dst;
    const int shape = mmvq_q8_rdna4_shape(nb, rows, kb_off);
    // The twin's rows take the shape of their own launch (ggml_cuda_mmvq_rdna4_twin checks that it is this one).
    GGML_ASSERT(!twin.x || mmvq_q8_rdna4_shape(nb, twin.nrows, kb_off) == shape);
    // Short rows (qwen4exp's hyper-connection up projection, K = 320: 10 blocks; its shared expert's down
    // projection, K = 640: 20 blocks) leave six of the eight virtual waves without a block. One wave per row
    // group walks only the virtual waves that read, over four rows, with the same partials and sum order.
    switch (shape) {
        case 0:  Q8_RDNA4_LAUNCH(4, 1, 4, 2); break;
        case 1:  Q8_RDNA4_LAUNCH(4, 1, 4, 3); break;
        case 2:  Q8_RDNA4_LAUNCH(2, 4, 2);    break;
        default: Q8_RDNA4_LAUNCH(2, 8, 1);    break;
    }
#undef Q8_RDNA4_LAUNCH
}

// vx_gate set: the gate/up pair (vx is the up matrix), 1..8 columns, no column range.
// One column is a single-token decode, fused by the generic gate/GLU fusion: it
// takes the same kernel as a verify's columns, so the two stay batch-invariant.
static void mul_mat_vec_q8_0_rdna4_launch(
        const void * vx, const void * vy, float * dst, const int ncols_dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y,
        const int stride_col_dst, const int nchannels_dst, const uint3 channel_ratio,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_dst, const uint3 sample_ratio, const int stride_sample_x,
        const int stride_sample_y, const int stride_sample_dst, const int kb_off,
        const void * vx_gate, const float glu_limit, const int glu_op, const mmvq_q8_twin & twin, cudaStream_t stream) {
    if (vx_gate) {
        GGML_ASSERT(kb_off == 0 && !twin.x);
#define Q8_RDNA4_GLU_NC(NC) case NC: mul_mat_vec_q8_0_rdna4_launch_glu<NC>(vx, vx_gate, vy, dst, glu_limit, glu_op, \
        ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio, \
        stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio, \
        stride_sample_x, stride_sample_y, stride_sample_dst, stream); break
        switch (ncols_dst) {
            Q8_RDNA4_GLU_NC(1);
            Q8_RDNA4_GLU_NC(2);
            Q8_RDNA4_GLU_NC(3);
            Q8_RDNA4_GLU_NC(4);
            Q8_RDNA4_GLU_NC(5);
            Q8_RDNA4_GLU_NC(6);
            Q8_RDNA4_GLU_NC(7);
            Q8_RDNA4_GLU_NC(8);
            default: GGML_ABORT("unreachable q8_0 rdna4 glu width");
        }
#undef Q8_RDNA4_GLU_NC
        return;
    }
#define Q8_RDNA4_NC(NC) case NC: mul_mat_vec_q8_0_rdna4_launch_nc<NC>(vx, vy, dst, ncols_x, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio, stride_channel_x, \
        stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio, stride_sample_x, \
        stride_sample_y, stride_sample_dst, kb_off, twin, stream); break
    switch (ncols_dst) {
        Q8_RDNA4_NC(1);
        Q8_RDNA4_NC(2);
        Q8_RDNA4_NC(3);
        Q8_RDNA4_NC(4);
        Q8_RDNA4_NC(5);
        Q8_RDNA4_NC(6);
        Q8_RDNA4_NC(7);
        Q8_RDNA4_NC(8);
        default: GGML_ABORT("unreachable q8_0 rdna4 width");
    }
#undef Q8_RDNA4_NC
}
#endif // defined(GGML_USE_HIP)

extern "C" void ggml_backend_cuda_mul_mat_rdna4_rows(ggml_tensor * mul_mat) {
    GGML_ASSERT(mul_mat != nullptr && mul_mat->op == GGML_OP_MUL_MAT);
    ggml_set_op_params_i32(mul_mat, kMulMatRdna4RowsParam, kMulMatRdna4Rows);
}

extern "C" bool ggml_backend_cuda_rdna4_rows_device(int device) {
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[device].cc;
    return ggml_cuda_mmvq_rdna4_twin_device(device) ||
           (mmvq_q8_0_rdna4_enabled() && GGML_CUDA_CC_IS_RDNA3_5(cc) && ggml_cuda_info().devices[device].warp_size == 32);
#else
    GGML_UNUSED(device);
    return false;
#endif // defined(GGML_USE_HIP)
}

// A Q8_0 gate/up pair (two MUL_MATs on the same activations) whose SwiGLU-DS4 or
// SwiGLU (qwen4exp's shared expert) reads exactly their outputs, at 2..8 columns of batch-invariant products on
// RDNA4: ggml_cuda_mul_mat_vec_q with the gate as fusion runs it as one launch
// of mul_mat_vec_q8_0_rdna4, bit-identical to the two products and the GLU
// kernel (the caller rules out split buffers).
bool ggml_cuda_mmvq_rdna4_glu_pair(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu) {
#if defined(GGML_USE_HIP)
    if (!mmvq_q8_0_rdna4_enabled() || !ggml_cuda_mmvq_batch_invariant()) return false;
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_RDNA4(cc) || ggml_cuda_info().devices[device].warp_size != 32 ||
        get_device_table_id(cc) != MMVQ_PARAMETERS_RDNA4 ||
        calc_nwarps(GGML_TYPE_Q8_0, 1, MMVQ_PARAMETERS_RDNA4) != 8) {
        return false;
    }
    if (gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT) return false;
    const ggml_tensor * g0 = gate->src[0];
    const ggml_tensor * u0 = up->src[0];
    const ggml_tensor * x  = up->src[1];
    if (g0->type != GGML_TYPE_Q8_0 || u0->type != GGML_TYPE_Q8_0 || gate->src[1] != x ||
        !ggml_are_same_shape(g0, u0) || !ggml_are_same_stride(g0, u0) ||
        x->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
        x->ne[2] != 1 || x->ne[3] != 1 || g0->ne[2] != 1 || g0->ne[3] != 1) {
        return false;
    }
    if (x->ne[1] < 2 || x->ne[1] > MMVQ_Q8_RDNA4_MAX_COLS) return false;
    const ggml_glu_op op = glu->op == GGML_OP_GLU ? ggml_get_glu_op(glu) : GGML_GLU_OP_COUNT;
    if ((op != GGML_GLU_OP_SWIGLU_DS4 && op != GGML_GLU_OP_SWIGLU) ||
        glu->src[0] != gate || glu->src[1] != up || ggml_get_op_params_i32(glu, 1) != 0 ||
        glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu)) {
        return false;
    }
    return true;
#else
    GGML_UNUSED_VARS(gate, up, glu);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_mmvq_rdna4_twin_device(const int device) {
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[device].cc;
    return mmvq_q8_0_rdna4_enabled() && GGML_CUDA_CC_IS_RDNA4(cc) && ggml_cuda_info().devices[device].warp_size == 32 &&
           get_device_table_id(cc) == MMVQ_PARAMETERS_RDNA4 && calc_nwarps(GGML_TYPE_Q8_0, 1, MMVQ_PARAMETERS_RDNA4) == 8;
#else
    GGML_UNUSED(device);
    return false;
#endif // defined(GGML_USE_HIP)
}

// Two MUL_MATs of one F32 activation tensor by Q8_0 weights with the same row length and stride, at 1..8 columns
// (several only under batch-invariant products), where both rows counts take the same RDNA4 block shape:
// ggml_cuda_mul_mat_vec_q of a with fusion.twin_x = b's weights writes both outputs in one launch of
// mul_mat_vec_q8_0_rdna4, bit for bit the two launches (the caller checks that both products take MMVQ).
bool ggml_cuda_mmvq_rdna4_twin(const ggml_tensor * a, const ggml_tensor * b) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_mmvq_rdna4_twin_device(ggml_cuda_get_device())) return false;
    if (a->op != GGML_OP_MUL_MAT || b->op != GGML_OP_MUL_MAT || a == b) return false;
    const ggml_tensor * wa = a->src[0];
    const ggml_tensor * wb = b->src[0];
    const ggml_tensor * x  = a->src[1];
    if (b->src[1] != x || wa->type != GGML_TYPE_Q8_0 || wb->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 ||
        wa->ne[0] != wb->ne[0] || wa->nb[1] != wb->nb[1] || wa->ne[2] != 1 || wa->ne[3] != 1 || wb->ne[2] != 1 ||
        wb->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || b->src[0] == a || b->src[1] == a) {
        return false;
    }
    const int64_t ncols = x->ne[1];
    if (ncols < 1 || ncols > MMVQ_Q8_RDNA4_MAX_COLS || (ncols > 1 && !ggml_cuda_mmvq_batch_invariant())) return false;
    const int nb = (int) (wa->ne[0] / QK8_0);
    return mmvq_q8_rdna4_shape(nb, wa->ne[1], 0) == mmvq_q8_rdna4_shape(nb, wb->ne[1], 0);
#else
    GGML_UNUSED_VARS(a, b);
    return false;
#endif // defined(GGML_USE_HIP)
}

const void * ggml_cuda_mmvq_q8_memo_find(ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    // The lookup ggml_cuda_mul_mat_vec_q makes for a contiguous F32 src1 (key: the node it reshapes, its data, the
    // row length and the row count).
    if (!ggml_cuda_luce_q8_memo_on() || src1->buffer == nullptr || src1->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(src1) || !ctx.stream_context().concurrent_events.empty()) {
        return nullptr;
    }
    const ggml_tensor * key = src1;
    while (key->op == GGML_OP_RESHAPE && key->src[0]) {
        key = key->src[0];
    }
    const int64_t rows = src1->ne[1]*src1->ne[2]*src1->ne[3];
    for (const auto & e : ctx.luce_q8_memo) {
        if (e.src1_node == (const void *) key && e.src1_data == src1->data && e.src0_type == -1 &&
            e.ne[0] == src1->ne[0] && e.ne[1] == rows && e.ne[2] == 1 && e.ne[3] == 1) {
            return e.buf->ptr;
        }
    }
    return nullptr;
}

const void * ggml_cuda_mmvq_q8_memo_quantize(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
                                             const ggml_type src0_type) {
    // The entry and the quantization ggml_cuda_mul_mat_vec_q makes for a contiguous F32 src1 (same key, same
    // quantize_row_q8_1_cuda call), so its rows are the bits that product would have read.
    if (!ggml_cuda_luce_q8_memo_on() || src1->buffer == nullptr || src1->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(src1) || !ctx.stream_context().concurrent_events.empty()) {
        return nullptr;
    }
    const ggml_tensor * key = src1;
    while (key->op == GGML_OP_RESHAPE && key->src[0]) {
        key = key->src[0];
    }
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t ts = ggml_type_size(src1->type);
    ggml_backend_cuda_context::luce_q8_memo_entry ent;
    ent.src1_node = (const void *) key;
    ent.src1_data = src1->data;
    ent.src0_type = -1;
    ent.ne[0] = ne10; ent.ne[1] = ne11*ne12*ne13; ent.ne[2] = 1; ent.ne[3] = 1;
    ent.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
    quantize_row_q8_1_cuda((const float *) src1->data, nullptr, ent.buf->ptr, src0_type, ne10, src1->nb[1] / ts,
                           src1->nb[2] / ts, src1->nb[3] / ts, ne10_padded, ne11, ne12, ne13, ctx.stream());
    const void * q8 = ent.buf->ptr;
    ctx.luce_q8_memo.push_back(std::move(ent));
    return q8;
}

#if defined(GGML_USE_HIP)
// The hyper-connection mix after its up projection (ggml_cuda_hc_mix_rdna4). Block b owns embedding columns
// e0 = 32*b .. e0+31 of every token. Wave w computes the gate rows s*n_embd + e0 + 4*(w%8) + r of stream s = w/8
// (r < 4) with the arithmetic of the short-row launch the shape table gives the up projection (shape 0: one wave per
// four rows over virtual waves 0 and 1, their partials summed and +0.0, then the butterfly), from the q8_1 rows of
// lo (the down launch's SILU epilogue writes it), quantized here one wave per 32-value block as scale_silu_kernel's
// warps do. Then the four streams
// of each column are mixed as hc_mix_reduce_f32_hc4_parallel mixes them, which also writes the mix's q8_1 rows when
// dst_q8 is set. Every value is the bits of the separate launches.
template <int ncols_dst>
__launch_bounds__(1024, 1)
static __global__ void hc_mix_up_q8_0_rdna4(
        const void * __restrict__ vx, const float * __restrict__ lo, const float * __restrict__ xn,
        float * __restrict__ dst, block_q8_1 * __restrict__ dst_q8, const int n_embd, const int lr,
        const int stride_row_x, const float mix_scale, const float mix_bias) {
    constexpr int c_rows = 4;
    constexpr int nq     = 2;           // the virtual waves of shape 0 that read blocks: rows of at most 16 blocks
    const int lane    = threadIdx.x;
    const int wave    = threadIdx.y;
    const int quarter = lane & 3;
    const int boff    = lane >> 2;
    const int nb      = lr / QK8_0;
    const int e0      = blockIdx.x * 32;

    __shared__ block_q8_1 ylo[ncols_dst][8*nq];
    __shared__ float      gate[ncols_dst][4][32];

    for (int w = wave; w < ncols_dst*nb; w += blockDim.y) {
        const int j = w / nb;
        const int kb = w - j*nb;
        const float v = lo[(int64_t) j*lr + kb*QK8_1 + lane];
        float amax = fabsf(v);
        float sum = v;
        amax = warp_reduce_max<QK8_1>(amax);
        sum  = warp_reduce_sum<QK8_1>(sum);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
        ylo[j][kb].qs[lane] = q;
        if (lane == 0) {
            ylo[j][kb].ds = make_half2(d, sum);
        }
    }
    __syncthreads();

    const int s = wave / 8;
    const int r0 = 4*(wave % 8);
    const block_q8_0 * x = ((const block_q8_0 *) vx) + (int64_t) (s*n_embd + e0 + r0)*stride_row_x;
    float part[c_rows][ncols_dst][nq];
#pragma unroll
    for (int r = 0; r < c_rows; ++r)
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j)
#pragma unroll
            for (int q = 0; q < nq; ++q) {
                part[r][j][q] = 0.0f;
            }
#pragma unroll
    for (int q = 0; q < nq; ++q) {
        const int kbx = 8*q + boff;
        if (kbx < nb) {
            int   u0[ncols_dst];
            int   u1[ncols_dst];
            float dy[ncols_dst];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const block_q8_1 * by = &ylo[j][kbx];
                u0[j] = get_int_b4(by->qs, 2*quarter + 0);
                u1[j] = get_int_b4(by->qs, 2*quarter + 1);
                dy[j] = __low2half(by->ds);
            }
#pragma unroll
            for (int r = 0; r < c_rows; ++r) {
                const block_q8_0 * bx = x + (int64_t) r*stride_row_x + kbx;
                const int   v0 = get_int_b2(bx->qs, 2*quarter + 0);
                const int   v1 = get_int_b2(bx->qs, 2*quarter + 1);
                const float dx = bx->d;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    int sumi = 0;
                    sumi = ggml_cuda_dp4a(v0, u0[j], sumi);
                    sumi = ggml_cuda_dp4a(v1, u1[j], sumi);
                    part[r][j][q] += dx*dy[j] * ((float) sumi);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < c_rows; ++r)
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float t = part[r][j][0];
#pragma unroll
            for (int q = 1; q < nq; ++q) {
                t += part[r][j][q];
            }
            t = __fadd_rn(t, 0.0f);
            t = warp_reduce_sum<32>(t);
            if (lane == 0) {
                gate[j][s][r0 + r] = t;
            }
        }
    __syncthreads();

    // dst may alias xn whole rows apart (the allocator reuses xn in place), so only within this block's columns:
    // every read of xn ends before the first write.
    const int j = wave;
    float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (j < ncols_dst) {
        const float * xj = xn + (int64_t) j*4*n_embd + e0 + lane;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            xv[k] = xj[(int64_t) k*n_embd];
        }
    }
    __syncthreads();
    if (j < ncols_dst) {
        const int64_t index = (int64_t) j*n_embd + e0 + lane;
        float sum = q4x_mul_rn(xv[0], q4x_sigmoid(gate[j][0][lane]));
        sum = q4x_add_rn(sum, q4x_mul_rn(xv[1], q4x_sigmoid(gate[j][1][lane])));
        sum = q4x_add_rn(sum, q4x_mul_rn(xv[2], q4x_sigmoid(gate[j][2][lane])));
        sum = q4x_add_rn(sum, q4x_mul_rn(xv[3], q4x_sigmoid(gate[j][3][lane])));
        const float v = mix_scale * sum + mix_bias;
        dst[index] = v;
        if (dst_q8 != nullptr) {
            float amax = fabsf(v);
            float bsum = v;
            amax = warp_reduce_max<QK8_1>(amax);
            bsum = warp_reduce_sum<QK8_1>(bsum);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
            dst_q8[index / QK8_1].qs[lane] = q;
            if (lane == 0) {
                dst_q8[index / QK8_1].ds = make_half2(d, bsum);
            }
        }
    }
}
#endif // defined(GGML_USE_HIP)

bool ggml_cuda_hc_mix_rdna4_ok(const int device, const ggml_tensor * w_down, const ggml_tensor * w_up,
                               const int64_t n_embd, const int64_t T) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_mmvq_rdna4_twin_device(device) || w_down->type != GGML_TYPE_Q8_0 || w_up->type != GGML_TYPE_Q8_0 ||
        T < 1 || T > 8 || (T > 1 && !ggml_cuda_mmvq_batch_invariant()) || n_embd % 32 != 0) {
        return false;
    }
    const int64_t K = w_down->ne[0], lr = w_down->ne[1];
    if (K != 4*n_embd || K % MATRIX_ROW_PADDING != 0 || w_up->ne[0] != lr || w_up->ne[1] != K || lr % QK8_0 != 0 ||
        lr / QK8_0 > 16 || w_down->ne[2] != 1 || w_down->ne[3] != 1 || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
        w_down->nb[1] % sizeof(block_q8_0) != 0 || w_up->nb[1] % sizeof(block_q8_0) != 0) {
        return false;
    }
    // The launches below are the table's shapes for these products (shape 2 for the down rows, 0 for the up rows).
    return mmvq_q8_rdna4_shape((int) (K / QK8_0), lr, 0) == 2 && mmvq_q8_rdna4_shape((int) (lr / QK8_0), K, 0) == 0;
#else
    GGML_UNUSED_VARS(device, w_down, w_up, n_embd, T);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_hc_mix_rdna4(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_rdna4_args & a) {
#if defined(GGML_USE_HIP)
    const int K  = (int) a.w_down->ne[0];
    const int lr = (int) a.w_down->ne[1];
    const int n_embd = (int) a.n_embd;
    const int stride_down = (int) (a.w_down->nb[1] / sizeof(block_q8_0));
    const int stride_up   = (int) (a.w_up->nb[1] / sizeof(block_q8_0));
    const uint3 one = init_fastdiv_values(1);
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> lo(ctx.pool(), (size_t) a.T*lr);   // the SILU output [lr, T], never in the graph
    // The down product as mul_mat_vec_q8_0_rdna4_launch_cfg launches shape 2 (two rows per wave, four waves per row
    // pair, two row pairs per block), with SCALE -> SILU as its epilogue.
    constexpr int c_rows = 2, c_vw = 4, c_row_groups = 2;
    const dim3 down_blocks((lr + c_rows*c_row_groups - 1) / (c_rows*c_row_groups), 1, 1);
    const dim3 down_dims(32, c_vw*c_row_groups, 1);
    const dim3 up_blocks(n_embd / 32, 1, 1);
    const dim3 up_dims(32, 32, 1);
#define HC_MIX_RDNA4_NC(NC) case NC:                                                                                  \
        mul_mat_vec_q8_0_rdna4<NC, c_rows, c_vw, c_row_groups, false, 8, true><<<down_blocks, down_dims, 0, stream>>>(  \
            a.w_down->data, a.xn_q8, lo.get(), K, lr, stride_down, K / QK8_1, lr, one, 0, 0, 0, one, 0, 0, 0, 0,            \
            nullptr, 0.0f, 0, mmvq_q8_twin{}, a.silu_scale, a.silu_bias);                                              \
        hc_mix_up_q8_0_rdna4<NC><<<up_blocks, up_dims, 0, stream>>>(                                                   \
            a.w_up->data, lo.get(), a.xn, a.dst, (block_q8_1 *) a.dst_q8, n_embd, lr, stride_up, a.mix_scale, a.mix_bias); \
        break
    switch (a.T) {
        HC_MIX_RDNA4_NC(1);
        HC_MIX_RDNA4_NC(2);
        HC_MIX_RDNA4_NC(3);
        HC_MIX_RDNA4_NC(4);
        HC_MIX_RDNA4_NC(5);
        HC_MIX_RDNA4_NC(6);
        HC_MIX_RDNA4_NC(7);
        HC_MIX_RDNA4_NC(8);
        default: GGML_ABORT("hc mix rdna4: %d columns", (int) a.T);
    }
#undef HC_MIX_RDNA4_NC
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, a);
    GGML_ABORT("hc mix rdna4: HIP only");
#endif // defined(GGML_USE_HIP)
}

// True when the single-column launch for this type, device and K is the generic kernel with one wave per row:
// each lane walks K in the same order and one warp reduction sums the row, which is also what the multi-token
// MoE kernel does for every (token, row). Batch-invariant MUL_MAT_ID can then keep the MoE kernel, which serves
// all tokens in one launch with its expert prefetch, for batches within its per-type width (its launch bounds;
// batch-invariant dispatch also sends wider batches here). Multi-wave tables and the specialized single-column
// launches (gfx1151 fixed-K ROCmFP, the FP4 unroll, the multi-row IQ kernels on AMD) reduce in another order, so
// those take the tokenwise launch. test_ds41_mmid_width_invariance checks both cases per format and device.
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

// A MUL_MAT_ID that ggml_backend_cuda_mul_mat_id_grouped marked takes the grouped kernel, which computes every
// (token, route) pair as the MoE kernel does, only under batch-invariant products and only where the MoE kernel
// reproduces the single-token launch (mmvq_moe_matches_single_column), so each token keeps the arithmetic it gets
// alone. Tokens routed to the same expert then share its weight reads through the cache. Declined, the product
// runs as it would unmarked, with the same bytes:
//   - ROCmFP2 only, the routed-expert format test_ds41_mmid_width_invariance pins in grouped mode on RDNA3/RDNA4;
//   - up to the batch-invariant MoE width (get_mmvq_mmid_max_batch: 8 rows on RDNA3/RDNA4); 9 to 16 rows fall
//     back to per-row reads;
//   - expert rows in whole four-row tiles (the grouped kernel reads four rows per tile with no row bound);
//   - not where the single-column launch is another kernel, such as RDNA4's eight-wave tables, including the
//     short-row case that runs on the MoE kernel (mmvq_rdna4_moe_short_rows) and would match;
//   - not with LUCE_MMID_GROUPED=0. LUCE_MMID_GROUPED_TYPES and LUCE_MMID_GROUPED_DEVICE do not apply here.
static bool mmid_grouped_requested(const ggml_tensor * dst, int cc) {
    if (dst->op != GGML_OP_MUL_MAT_ID || ggml_get_op_params_i32(dst, 1) != GGML_CUDA_MMID_GROUPED) {
        return false;
    }
    static const bool switched_off = []() {
        const char * e = std::getenv("LUCE_MMID_GROUPED");
        return e != nullptr && std::strcmp(e, "0") == 0;
    }();
    static const bool use_moe_kernel = mmvq_env_flag("LUCE_CUDA_MMVQ_MOE_KERNEL", true);
    const ggml_tensor * src0 = dst->src[0];
    const int64_t ncols_dst = dst->ne[2];
    if (switched_off || !use_moe_kernel || !ggml_cuda_mmvq_batch_invariant() ||
        src0->type != GGML_TYPE_Q2_0_ROCMFP2 || src0->ne[1] % 4 != 0 ||
        ncols_dst < 2 || dst->ne[1]*ncols_dst > MMID_GROUPED_MAX_PAIRS || !mmid_grouped_arch_ok(cc)) {
        return false;
    }
    return mmvq_moe_matches_single_column<GGML_TYPE_Q2_0_ROCMFP2>(
        cc, (int) src0->ne[0], (int) ncols_dst, get_device_table_id(cc));
}

bool ggml_cuda_mmvq_mmid_grouped_for(const ggml_tensor * mul_mat_id, int cc) {
    return ggml_cuda_mmvq_mmid_grouped_enabled(mul_mat_id->src[0]->type, cc, mul_mat_id->ne[2],
                                               mul_mat_id->ne[1]*mul_mat_id->ne[2]) ||
           mmid_grouped_requested(mul_mat_id, cc);
}

// RDNA4 MUL_MAT_ID with short expert rows runs on the one-wave MoE kernel at every width, decode included.
// RDNA4's single-column launch gives each output row eight waves; when a row holds fewer quant blocks than
// eight waves read in one K step, most of those waves have nothing to read (qwen4exp's experts on gfx1201:
// Q5_1 down rows of 20 blocks and Q4_K gate/up rows of 10 blocks ran at about a quarter of the card's
// bandwidth). The MoE kernel gives each (token, row) one wave with the same K walk and warp reduction at
// every width, so verify batches still reproduce decode bit for bit under batch-invariant MUL_MAT_ID.
// LUCE_CUDA_MMVQ_RDNA4_MOE=0 restores the eight-wave launch.
template <ggml_type type>
static bool mmvq_rdna4_moe_short_rows(const int cc, const int ncols_x, const mmvq_parameter_table_id table_id,
                                      const int warp_size) {
    static const bool enabled = mmvq_env_flag("LUCE_CUDA_MMVQ_RDNA4_MOE", true);
    if (!enabled || !GGML_CUDA_CC_IS_RDNA4(cc) || table_id != MMVQ_PARAMETERS_RDNA4 || warp_size != 32) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ4_NL:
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

// gfx1151 Q4_K MUL_MAT_ID runs on the one-wave MoE kernel at every width, decode included: there its prefetching
// Q4_K loop (mul_mat_vec_q_moe_q4k_prefetch) keeps a wave's DRAM requests in flight, where the single-column
// kernel waits on each block's scale words (qwen4exp's cold experts on the Strix: decode gate/up 53 -> 46 us).
// Where the single-column launch is the generic one-wave kernel, the MoE kernel has its K walk and warp reduction
// for every (token, row) (mmvq_moe_matches_single_column), so decode and verify bits do not change.
template <ggml_type type>
static bool mmvq_gfx1151_q4k_moe(const int cc, const mmvq_parameter_table_id table_id, const int warp_size) {
    return type == GGML_TYPE_Q4_K && is_gfx1151(cc) && warp_size == 32 &&
           calc_nwarps(type, 1, table_id) == 1 && calc_rows_per_block(1, table_id, false, 1) == 1;
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, const bool ids_tokenwise_samples = false,
        const int kb_off = 0, const bool rdna4_rows = false) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    // Tokens as samples (see the batch-invariant MUL_MAT_ID case below) are a single-column launch.
    GGML_ASSERT(!ids_tokenwise_samples || (ids != nullptr && ncols_dst == 1));

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    // The gfx1151 ROCmFP4 dense weight-reuse kernel accepts up to sixteen
    // columns, batch-invariant products up to ggml_cuda_mmvq_invariant_max_ncols;
    // every other path keeps the generic MMVQ batch limit.
    const bool wide_rocmfp4_reuse =
        type == GGML_TYPE_Q4_0_ROCMFP4_FAST && ids == nullptr && is_gfx1151(cc);
    GGML_ASSERT(ncols_dst <= (ids ? MMVQ_MAX_MOE_BATCH_SIZE
                              : wide_rocmfp4_reuse ? ROCMFP4_REUSE_MAX_COLS
                              : ggml_cuda_mmvq_batch_invariant() ? ggml_cuda_mmvq_invariant_max_ncols()
                                                   : MMVQ_MAX_BATCH_SIZE));

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    const bool has_ids = ids != nullptr;

    static const bool use_moe_kernel =
        mmvq_env_flag("LUCE_CUDA_MMVQ_MOE_KERNEL", true);

    // RDNA4 short expert rows (mmvq_rdna4_moe_short_rows) and gfx1151 Q4_K (mmvq_gfx1151_q4k_moe): the MoE kernel
    // for every width; batches wider than its per-type width run as consecutive token groups, each token's
    // arithmetic unchanged.
    const bool moe_rdna4_short = has_ids && mmvq_rdna4_moe_short_rows<type>(cc, ncols_x, table_id, warp_size);
    if (has_ids && use_moe_kernel && kb_off == 0 && !ids_tokenwise_samples && nsamples_x == 1 && nsamples_dst == 1 &&
        (moe_rdna4_short || mmvq_gfx1151_q4k_moe<type>(cc, table_id, warp_size))) {
        const int group = std::max(1, moe_rdna4_short ? get_mmvq_mmid_max_batch_rdna4(type)
                                                      : get_mmvq_mmid_max_batch_rdna3(type));
        for (int t0 = 0; t0 < ncols_dst; t0 += group) {
            mul_mat_vec_q_moe_launch<type>(
                vx, (const block_q8_1 *) vy + (int64_t) t0*stride_col_y, ids + (int64_t) t0*ids_stride, fusion,
                dst + (int64_t) t0*stride_col_dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                std::min(group, ncols_dst - t0), ids_stride, warp_size, nchannels_dst, stream);
        }
        return;
    }

    // Batch-invariant MUL_MAT_ID (ggml_backend_cuda_set_mmvq_batch_invariant, set by DS4.1 verification): every
    // token must get the single-token path's arithmetic -- the decode kernel with its launch shape and reduction
    // order -- so a verify batch reproduces decode bit for bit. The MoE kernel already does where the decode launch
    // is the generic one-wave kernel (mmvq_moe_matches_single_column); elsewhere the multi-token kernels reduce in a
    // different order (test_ds41_mmid_width_invariance). For MUL_MAT_ID the columns are tokens.
    if (has_ids && ncols_dst > 1 && ggml_cuda_mmvq_batch_invariant() &&
        !(use_moe_kernel && mmvq_moe_matches_single_column<type>(cc, ncols_x, ncols_dst, table_id))) {
        // One launch: the tokens become the sample dimension of the single-token launch, and each block reads its
        // token's expert ids, activations and output row, so every block runs the decode kernel's arithmetic for
        // its token. Expert-bias fusions index the bias by sample, so they keep one launch per token.
        if (nsamples_x == 1 && nsamples_dst == 1 && fusion.x_bias == nullptr && fusion.gate_bias == nullptr) {
            mul_mat_vec_q_switch_ncols_dst<type>(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, 1, stride_row_x, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                /*nsamples_x=*/1, /*nsamples_dst=*/ncols_dst, /*stride_sample_x=*/0,
                /*stride_sample_y=*/stride_col_y, /*stride_sample_dst=*/stride_col_dst, ids_stride, stream,
                /*ids_tokenwise_samples=*/true);
            return;
        }
        for (int t = 0; t < ncols_dst; ++t) {
            mul_mat_vec_q_switch_ncols_dst<type>(
                vx, (const block_q8_1 *) vy + (int64_t) t*stride_col_y, ids + (int64_t) t*ids_stride, fusion,
                dst + (int64_t) t*stride_col_dst, ncols_x, nrows_x, 1, stride_row_x, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
        }
        return;
    }

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
        constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
        constexpr int vdr                   = get_vdr_mmvq(type);
        const int     blocks_per_row_x      = ncols_x / qk;
        const int     blocks_per_iter_1warp = vdr * warp_size / qi;
        const int     nwarps                = calc_nwarps(type, c_ncols_dst, table_id);
        bool          use                   = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    static const bool use_tokenwise_mmid = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_TOKENWISE");
        return e && e[0] == '1' && e[1] == '\0';
    }();

    static const bool use_tokenwise_mm = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_TOKENWISE");
        return e && e[0] == '1' && e[1] == '\0';
    }();

    if (has_ids && ncols_dst > 1 && (use_tokenwise_mmid || mmid_invariant_tokenwise(type, cc, ncols_dst))) {
        constexpr int c_ncols_dst = 1;
        const bool use_small_k = should_use_small_k(c_ncols_dst);
        const uint3 token_sample_ratio_fd = init_fastdiv_values(ncols_dst);
        std::pair<dim3, dim3> dims = calc_launch_params<type>(
            c_ncols_dst, nrows_x, nchannels_dst, ncols_dst, warp_size, table_id, use_small_k);
        if (use_small_k) {
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                token_sample_ratio_fd, stride_sample_x, stride_col_y, stride_col_dst,
                dims.first, dims.second, 0, ids_stride, stream, true);
        } else {
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                token_sample_ratio_fd, stride_sample_x, stride_col_y, stride_col_dst,
                dims.first, dims.second, 0, ids_stride, stream, true);
        }
        return;
    }

    // Batch-invariant products (ggml_backend_cuda_set_mmvq_batch_invariant):
    // Q8_0 keeps the single-column block shape and reads each weight row once
    // for all columns; other types run the single-column kernel per column.
    const bool width_invariant = !has_ids && ncols_dst > 1 && ggml_cuda_mmvq_batch_invariant();
    // RDNA4 Q8_0 products on the eight-wave single-row block shape (one
    // column, or several columns under batch-invariant products): same
    // arithmetic, packed rows, see mul_mat_vec_q8_0_rdna4.
#if defined(GGML_USE_HIP)
    if constexpr (type == GGML_TYPE_Q8_0) {
        // A gate/up pair with SwiGLU-DS4 or SwiGLU and nothing else fused (see
        // ggml_cuda_mmvq_rdna4_glu_pair) runs as one launch of this kernel.
        const bool rdna4_glu = has_fusion && fusion.gate != nullptr && fusion.x_bias == nullptr &&
            fusion.gate_bias == nullptr &&
            (fusion.glu_op == GGML_GLU_OP_SWIGLU_DS4 || fusion.glu_op == GGML_GLU_OP_SWIGLU) &&
            fusion.gate_value_scale == 1.0f && fusion.x_value_scale == 1.0f && kb_off == 0;
        // A flagged product on RDNA3.5 takes it too (ggml_backend_cuda_mul_mat_rdna4_rows): the RDNA4 device's bits.
        const bool rdna4_arch = (GGML_CUDA_CC_IS_RDNA4(cc) && table_id == MMVQ_PARAMETERS_RDNA4 &&
                                 calc_nwarps(type, 1, table_id) == 8) ||
                                (rdna4_rows && GGML_CUDA_CC_IS_RDNA3_5(cc));
        if (!has_ids && (!has_fusion || rdna4_glu) && (ncols_dst == 1 || width_invariant) &&
            rdna4_arch && warp_size == 32 && mmvq_q8_0_rdna4_enabled()) {
            // Wider batch-invariant products: consecutive launches of at most MMVQ_Q8_RDNA4_MAX_COLS columns, each
            // column with this kernel's bits.
            for (int j0 = 0; j0 < ncols_dst; j0 += MMVQ_Q8_RDNA4_MAX_COLS) {
                float * twin_dst = fusion.twin_dst ? fusion.twin_dst + (int64_t) j0*fusion.twin_stride_col_dst : nullptr;
                mul_mat_vec_q8_0_rdna4_launch(
                    vx, (const block_q8_1 *) vy + (int64_t) j0*stride_col_y, dst + (int64_t) j0*stride_col_dst,
                    std::min(MMVQ_Q8_RDNA4_MAX_COLS, ncols_dst - j0), ncols_x, nrows_x, stride_row_x, stride_col_y,
                    stride_col_dst, nchannels_dst, channel_ratio_fd, stride_channel_x,
                    stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, kb_off,
                    rdna4_glu ? fusion.gate : nullptr, fusion.glu_param0, (int) fusion.glu_op,
                    mmvq_q8_twin{fusion.twin_x, twin_dst, 0, fusion.twin_nrows, fusion.twin_stride_col_dst}, stream);
            }
            return;
        }
    }
#else
    GGML_UNUSED(rdna4_rows);
#endif // defined(GGML_USE_HIP)
    // A twin product runs on the RDNA4 Q8_0 kernel above only (ggml_cuda_mmvq_rdna4_twin).
    GGML_ASSERT(fusion.twin_x == nullptr);
    // The generic kernels fuse one column only; several columns are the RDNA4
    // Q8_0 gate/up pair above (ggml_cuda_mmvq_rdna4_glu_pair).
    GGML_ASSERT(!has_fusion || has_ids || ncols_dst == 1);
    if constexpr (type == GGML_TYPE_Q8_0) {
        if (width_invariant) {
            const int rpb = mmvq_invariant_rows(nrows_x, table_id);
            const int lds_waves = mmvq_invariant_lds_waves(nrows_x, rpb, table_id, warp_size);
            const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
            const bool lds_whole = lds_waves > 0 && !has_fusion && mmvq_invariant_lds_whole(ncols_dst, ncols_x/QK8_0);
            const int lds_bytes = lds_waves > 0
                ? ncols_dst*(lds_whole ? ncols_x/QK8_0 : std::min<int>(mmvq_invariant_lds_chunk(ncols_dst), ncols_x/QK8_0))*
                  (int) sizeof(block_q8_1) : 0;
            // Whole-K staging runs persistent blocks up to MMVQ_INVARIANT_LDS_PERSIST_MAX_ROWS rows: at most
            // LUCE_MMVQ_INVARIANT_LDS_BLOCKS (two per CU), never more than the row groups give each wave one; the
            // kernel learns the row count through ids_stride.
            const int64_t lds_nrg = nrows_x / rpb;
            const int lds_grid = lds_whole ? (int) std::max<int64_t>(1, std::min<int64_t>(
                nrows_x <= MMVQ_INVARIANT_LDS_PERSIST_MAX_ROWS
                    ? mmvq_invariant_lds_blocks(ggml_cuda_info().devices[ggml_cuda_get_device()].nsm) : INT32_MAX,
                (lds_nrg + lds_waves - 1) / lds_waves)) : 0;
#define GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, RPB, LDSW) \
            case NC*128 + RPB*16 + LDSW/4: { \
                std::pair<dim3, dim3> dims = calc_launch_params<type>( \
                    NC, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, true, RPB, LDSW); \
                if (lds_whole) dims.first.x = lds_grid; \
                mul_mat_vec_q_switch_fusion<type, NC, false, 0, false, false, false, false, true, 1, 1, RPB, LDSW>( \
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, \
                    stride_row_x, stride_col_y, stride_col_dst, \
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, \
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, \
                    dims.first, dims.second, lds_bytes, LDSW > 0 ? (uint32_t) nrows_x : ids_stride, stream); \
            } break
#define GGML_MMVQ_INVARIANT_LAUNCH(NC) \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 1, 0); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 2, 0); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 4, 0); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 1, 8); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 2, 4); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 2, 8); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 2, 16); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 2, 32); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 4, 16)
            static_assert(MMVQ_INVARIANT_MAX_BATCH_SIZE == 16, "a launch case per width up to the ceiling");
            switch (ncols_dst*128 + rpb*16 + lds_waves/4) {
                GGML_MMVQ_INVARIANT_LAUNCH(2);
                GGML_MMVQ_INVARIANT_LAUNCH(3);
                GGML_MMVQ_INVARIANT_LAUNCH(4);
                GGML_MMVQ_INVARIANT_LAUNCH(5);
                GGML_MMVQ_INVARIANT_LAUNCH(6);
                GGML_MMVQ_INVARIANT_LAUNCH(7);
                GGML_MMVQ_INVARIANT_LAUNCH(8);
                GGML_MMVQ_INVARIANT_LAUNCH(9);
                GGML_MMVQ_INVARIANT_LAUNCH(10);
                GGML_MMVQ_INVARIANT_LAUNCH(11);
                GGML_MMVQ_INVARIANT_LAUNCH(12);
                GGML_MMVQ_INVARIANT_LAUNCH(13);
                GGML_MMVQ_INVARIANT_LAUNCH(14);
                GGML_MMVQ_INVARIANT_LAUNCH(15);
                GGML_MMVQ_INVARIANT_LAUNCH(16);
                default: GGML_ABORT("unreachable batch-invariant width");
            }
#undef GGML_MMVQ_INVARIANT_LAUNCH
#undef GGML_MMVQ_INVARIANT_LAUNCH_RPB
            return;
        }
    }
    if constexpr (type == GGML_TYPE_Q6_K) {
        if (width_invariant && !has_fusion && ncols_dst >= 2 && ncols_dst <= MMVQ_INVARIANT_MAX_BATCH_SIZE) {
            const int act_lds_bytes = ncols_dst * (int) (ncols_x / QK8_1) * (int) sizeof(block_q8_1);
            const int red_lds_bytes = 8 * ncols_dst * 32 * (int) sizeof(float);
            const int q6k_lds_bytes = act_lds_bytes + red_lds_bytes;
            const bool use_q6k_lds =
                warp_size == 32 &&
                calc_nwarps(GGML_TYPE_Q6_K, 1, table_id) == 8 &&
                ncols_x % QK_K == 0 &&
                q6k_lds_bytes <= 65536;
#define GGML_MMVQ_Q6K_INVARIANT_LAUNCH(NC) \
            case NC: { \
                if (use_q6k_lds) { \
                    const dim3 grid((nrows_x + 15) / 16, nchannels_dst, nsamples_dst); \
                    const dim3 block(32, 8, 1); \
                    mul_mat_vec_q6_K_invariant_lds<NC><<<grid, block, q6k_lds_bytes, stream>>>( \
                        vx, vy, dst, ncols_x, nrows_x, \
                        stride_row_x, stride_col_y, stride_col_dst, \
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, \
                        sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); \
                } else { \
                    std::pair<dim3, dim3> dims = calc_launch_params<type>( \
                        NC, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, true, 1, 0); \
                    mul_mat_vec_q_switch_fusion<type, NC, false, 0, false, false, false, false, true, 1, 1, 1, 0>( \
                        vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, \
                        stride_row_x, stride_col_y, stride_col_dst, \
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, \
                        sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, \
                        dims.first, dims.second, 0, ids_stride, stream); \
                } \
            } break
            switch (ncols_dst) {
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(2);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(3);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(4);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(5);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(6);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(7);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(8);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(9);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(10);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(11);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(12);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(13);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(14);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(15);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(16);
                default: GGML_ABORT("unreachable Q6_K batch-invariant width");
            }
#undef GGML_MMVQ_Q6K_INVARIANT_LAUNCH
            return;
        }
    }

    if ((use_tokenwise_mm || width_invariant) && !has_ids && ncols_dst > 1 && nsamples_dst == 1) {
        constexpr int c_ncols_dst = 1;
        const bool use_small_k = should_use_small_k(c_ncols_dst);
        const uint3 token_sample_ratio_fd = init_fastdiv_values(ncols_dst);
        std::pair<dim3, dim3> dims = calc_launch_params<type>(
            c_ncols_dst, nrows_x, nchannels_dst, ncols_dst, warp_size, table_id, use_small_k);
        if (use_small_k) {
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                token_sample_ratio_fd, stride_sample_x, stride_col_y, stride_col_dst,
                dims.first, dims.second, 0, ids_stride, stream);
        } else {
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                token_sample_ratio_fd, stride_sample_x, stride_col_y, stride_col_dst,
                dims.first, dims.second, 0, ids_stride, stream);
        }
        return;
    }

    if (has_ids && ncols_dst > 1 && (use_moe_kernel || ncols_dst > MMVQ_MAX_BATCH_SIZE)) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    if constexpr (type == GGML_TYPE_Q4_0_ROCMFP4_FAST) {
        if (!has_ids && ncols_dst == 4 && rocmfp4_x4_enabled()) {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(
                c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst,
                warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 0,
                                        false, false, false, true>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y,
                stride_channel_dst, sample_ratio_fd, stride_sample_x,
                stride_sample_y, stride_sample_dst, dims.first, dims.second,
                0, ids_stride, stream);
            return;
        }
        if (!has_ids && ncols_dst == 5 && rocmfp4_x4_enabled() &&
            rocmfp4_q5_x4_plus1_enabled()) {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(
                c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst,
                warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 0,
                                        false, false, false, true>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y,
                stride_channel_dst, sample_ratio_fd, stride_sample_x,
                stride_sample_y, stride_sample_dst, dims.first, dims.second,
                0, ids_stride, stream);
            return;
        }
    }

    // The generic q4 verifier kernels previously made every FP3 lane load the
    // complete 12-byte payload even though VDR=2 assigns that lane one
    // disjoint three-byte quarter.  Keep a separately instantiated, opt-in
    // ncols=4 path so the exact packed-dot A/B does not perturb q1 or the
    // dedicated multi-token expert kernel.
    if constexpr (type == GGML_TYPE_Q3_0_ROCMFPX) {
        if (!has_ids && ncols_dst == 4 && rocmfp3_packed24_enabled()) {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(
                c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst,
                warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 0,
                                        false, false, true>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y,
                stride_channel_dst, sample_ratio_fd, stride_sample_x,
                stride_sample_y, stride_sample_dst, dims.first, dims.second,
                0, ids_stride, stream);
            return;
        }
    }

    // Decode-only gfx1151 specializations. Each one preserves the original
    // per-lane K traversal and accumulation order, so exact validated shapes
    // use the faster kernel without a serving-time tuning flag.
    if constexpr (type == GGML_TYPE_Q4_0_ROCMFP4_FAST) {
        // Two to sixteen dense columns share one decode of every weight
        // fragment. Two and three columns previously took the generic
        // per-column kernel; above the generic MMVQ limit a packed prompt
        // step previously had to split its projections into four-column
        // parts and re-read the weights per part.
        if (is_gfx1151(cc) && !has_ids && ncols_dst >= 2 &&
            ncols_dst <= ROCMFP4_REUSE_MAX_COLS) {
#define GGML_ROCMFP4_REUSE_LAUNCH(NC) \
            case NC: mul_mat_vec_rocmfp4_reuse_launch<NC>( \
                vx, vy, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, \
                nchannels_dst, stride_row_x, stride_col_y, stride_col_dst, \
                channel_ratio_fd, stride_channel_x, stride_channel_y, \
                stride_channel_dst, nsamples_dst, sample_ratio_fd, \
                stride_sample_x, stride_sample_y, stride_sample_dst, \
                ids_stride, warp_size, table_id, stream); break
            switch (ncols_dst) {
                GGML_ROCMFP4_REUSE_LAUNCH(2);
                GGML_ROCMFP4_REUSE_LAUNCH(3);
                GGML_ROCMFP4_REUSE_LAUNCH(4);
                GGML_ROCMFP4_REUSE_LAUNCH(5);
                GGML_ROCMFP4_REUSE_LAUNCH(6);
                GGML_ROCMFP4_REUSE_LAUNCH(7);
                GGML_ROCMFP4_REUSE_LAUNCH(8);
                GGML_ROCMFP4_REUSE_LAUNCH(9);
                GGML_ROCMFP4_REUSE_LAUNCH(10);
                GGML_ROCMFP4_REUSE_LAUNCH(11);
                GGML_ROCMFP4_REUSE_LAUNCH(12);
                GGML_ROCMFP4_REUSE_LAUNCH(13);
                GGML_ROCMFP4_REUSE_LAUNCH(14);
                GGML_ROCMFP4_REUSE_LAUNCH(15);
                GGML_ROCMFP4_REUSE_LAUNCH(16);
                default: GGML_ABORT("unreachable reuse width");
            }
#undef GGML_ROCMFP4_REUSE_LAUNCH
            return;
        }
        if (is_gfx1151(cc) && ncols_dst == 1) {
            mul_mat_vec_rocmfp4_unroll2_launch(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                nchannels_dst, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_dst, sample_ratio_fd,
                stride_sample_x, stride_sample_y, stride_sample_dst,
                ids_stride, warp_size, stream, ids_tokenwise_samples);
            return;
        }
    }

    if constexpr (type == GGML_TYPE_Q3_0_ROCMFPX) {
        if (ncols_dst == 1 && mmvq_rocmfp3_fixed_k(cc, ncols_x)) {
            mul_mat_vec_rocmfpx_fixed_k_launch<type, 2048>(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                nchannels_dst, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_dst, sample_ratio_fd,
                stride_sample_x, stride_sample_y, stride_sample_dst,
                ids_stride, warp_size, stream, ids_tokenwise_samples);
            return;
        }
    }

    if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2) {
        if (ncols_dst == 1 && mmvq_rocmfp2_fixed_k(cc, ncols_x)) {
            if (ncols_x == 4096) {
                mul_mat_vec_rocmfpx_fixed_k_launch<type, 4096>(
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                    nchannels_dst, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y,
                    stride_channel_dst, nsamples_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst,
                    ids_stride, warp_size, stream, ids_tokenwise_samples);
                return;
            }
            if (ncols_x == 2048) {
                mul_mat_vec_rocmfpx_fixed_k_launch<type, 2048>(
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                    nchannels_dst, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y,
                    stride_channel_dst, nsamples_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst,
                    ids_stride, warp_size, stream, ids_tokenwise_samples);
                return;
            }
        }
    }

    // DS4.1 IQ2_XXS / IQ3_XXS experts (gate/up K=5120, down K=2304) on
    // one-wave AMD tables. A compile-time K fully unrolls the lane loop so
    // every weight and activation load issues before the first dot; each lane
    // still adds its blocks in the same order and the warp reduction is
    // unchanged. Both types have the same lane layout (qi 16, vdr 2).
    if constexpr (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ3_XXS) {
        // Eight waves per block, two rows per wave: the two rows share every
        // activation load and the per-wave prologue, grid fill and barrier.
        constexpr int iq_row_warps = 8;
        constexpr int iq_wave_rows = 2;
        // Mirrors the kernel's own guards (wave32, one wave and one row per
        // table): a mismatch is declined here rather than launching a stub.
        if (GGML_CUDA_CC_IS_AMD(cc) && warp_size == 32 && ncols_dst == 1 &&
            nrows_x % (iq_row_warps*iq_wave_rows) == 0 &&
            calc_nwarps(type, 1, table_id) == 1 && calc_rows_per_block(1, table_id, false, 1) == 1 &&
            !should_use_small_k(1)) {
            if (ncols_x == 5120) {
                mul_mat_vec_rocmfpx_fixed_k_launch<type, 5120, iq_row_warps, iq_wave_rows>(
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                    nchannels_dst, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y,
                    stride_channel_dst, nsamples_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst,
                    ids_stride, warp_size, stream, ids_tokenwise_samples);
                return;
            }
            if (ncols_x == 2304) {
                mul_mat_vec_rocmfpx_fixed_k_launch<type, 2304, iq_row_warps, iq_wave_rows>(
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                    nchannels_dst, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y,
                    stride_channel_dst, nsamples_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst,
                    ids_stride, warp_size, stream, ids_tokenwise_samples);
                return;
            }
        }
    }

    switch (ncols_dst) {
        case 1: {
            constexpr int c_ncols_dst = 1;

            bool use_small_k = should_use_small_k(c_ncols_dst);

            if (use_small_k) {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                        nsamples_dst, warp_size, table_id, true);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream, ids_tokenwise_samples);
            } else {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                        nsamples_dst, warp_size, table_id);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream, ids_tokenwise_samples);
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
            break;
    }

    GGML_UNUSED(has_fusion);
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, const int kb_off = 0, const bool rdna4_rows = false) {
    switch (type_x) {
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream,
                 /*ids_tokenwise_samples=*/false, kb_off, rdna4_rows);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0_ROCMFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0_ROCMFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0_ROCMFP4_FAST:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0_ROCMFP4_FAST>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0_ROCMFP2:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0_ROCMFP2>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_0_ROCMFPX:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_0_ROCMFPX>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_0_ROCMFPX:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_0_ROCMFPX>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0_ROCMFPX:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0_ROCMFPX>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

bool ggml_cuda_luce_q8_memo_on() {
    static const bool on = []() {
        const char * e = getenv("LUCE_Q8_MEMO");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_Q8_1);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    ++g_mmvq_launch_count;

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_MOE_BATCH_SIZE);

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        // Several columns only for the RDNA4 Q8_0 gate/up pair (a gate, no
        // biases: ggml_cuda_mmvq_rdna4_glu_pair), which switch_ncols_dst runs
        // on mul_mat_vec_q8_0_rdna4.
        GGML_ASSERT(  ids || dst->ne[1] == 1 ||
                    (src0->type == GGML_TYPE_Q8_0 && fusion->gate && !fusion->x_bias && !fusion->gate_bias) ||
                    (src0->type == GGML_TYPE_Q8_0 && fusion->twin_x && !fusion->gate && !fusion->x_bias && !fusion->gate_bias));
        if (fusion->twin_x) {
            // ggml_cuda_mmvq_rdna4_twin: same row length and stride, one column count, contiguous outputs.
            const ggml_tensor * tw = fusion->twin_x;
            const ggml_tensor * td = fusion->twin_dst;
            GGML_ASSERT(!ids && td && tw->type == src0->type && tw->ne[0] == src0->ne[0] && tw->nb[1] == src0->nb[1]);
            GGML_ASSERT(td->type == GGML_TYPE_F32 && td->ne[0] == tw->ne[1] && td->ne[1] == dst->ne[1] &&
                        td->ne[2] == 1 && td->ne[3] == 1 && ggml_is_contiguous(td) && dst->ne[2] == 1 && dst->ne[3] == 1);
            fusion_local.twin_x = tw->data;
            fusion_local.twin_dst = (float *) td->data;
            fusion_local.twin_nrows = (int) tw->ne[1];
            fusion_local.twin_stride_col_dst = (int) (td->nb[1] / sizeof(float));
        }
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
        fusion_local.gate_value_scale = fusion->gate_value_scale;
        fusion_local.x_value_scale = fusion->x_value_scale;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    // On by default: memoising the q8_1-quantized activations across the
    // matmuls of one token is a straight win on every backend measured, and
    // requiring an env var to get the tuned path invites running the slow one
    // by accident. LUCE_Q8_MEMO=0 opts out.
    static const bool luce_q8_memo_on = ggml_cuda_luce_q8_memo_on();
    const size_t q8_bytes = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    char * src1_q8_d = nullptr;
    if (src1->type == GGML_TYPE_Q8_1) {
        // Already the q8_1 rows read below (quantized on another device).
        GGML_ASSERT(ggml_is_contiguous(src1) && ne10 == ne10_padded);
        src1_q8_d = (char *) src1->data;
    }
    // The src1->q8_1 quantization depends only on src0->type and src1's dims/strides,
    // not on ids (ids only affects the matmul kernel's channel/dst strides below), so
    // the memo is valid for MUL_MAT_ID too: gate/up and the shared expert re-quantize
    // the same ffn_norm activation and can share one q8 buffer within an evaluation.
    // Synthetic tensors used inside a coarse fused operator do not own a
    // persistent graph allocation. Never retain their stack address as a
    // cross-node memo key.
    // The multi-stream graph optimizer runs sibling matmuls that share one
    // src1 on different streams with events only at fork and join: a memo
    // entry filled on one stream could be read on another while the
    // quantize kernel is still in flight. Skip the memo whenever concurrent
    // streams are active for this evaluation.
    const bool use_q8_memo = luce_q8_memo_on && src1->buffer != nullptr && src1->type == GGML_TYPE_F32 &&
                             ctx.stream_context().concurrent_events.empty();
    // quantize_row_q8_1_cuda ignores src0's type and writes rows in their
    // flattened order, so a contiguous src1 is keyed by the node it reshapes
    // (a reshape only reinterprets the same bytes), its address, its row
    // length and its row count: the routed experts' [n_embd, 1, T] input and
    // the shared expert's [n_embd, T] activations share one quantization.
    const ggml_tensor * q8_key_node = src1;
    int64_t q8_key_ne[4] = {ne10, ne11, ne12, ne13};
    int q8_key_type = (int) src0->type;
    if (ggml_is_contiguous(src1)) {
        // src[0], not view_src: view_src is the allocation root and would
        // skip an in-place node between the reshape and that root.
        while (q8_key_node->op == GGML_OP_RESHAPE && q8_key_node->src[0]) {
            q8_key_node = q8_key_node->src[0];
        }
        q8_key_ne[1] = ne11*ne12*ne13;
        q8_key_ne[2] = 1;
        q8_key_ne[3] = 1;
        q8_key_type = -1;
    }
    if (use_q8_memo) {
        for (const auto & e : ctx.luce_q8_memo) {
            if (e.src1_node == (const void *) q8_key_node && e.src1_data == (const void *) src1_d &&
                e.src0_type == q8_key_type &&
                e.ne[0] == q8_key_ne[0] && e.ne[1] == q8_key_ne[1] &&
                e.ne[2] == q8_key_ne[2] && e.ne[3] == q8_key_ne[3]) {
                src1_q8_d = e.buf->ptr;
                break;
            }
        }
    }
    if (src1_q8_d == nullptr) {
        char * q8_dst;
        if (use_q8_memo) {
            ggml_backend_cuda_context::luce_q8_memo_entry ent;
            ent.src1_node = (const void *) q8_key_node;
            ent.src1_data = (const void *) src1_d;
            ent.src0_type = q8_key_type;
            ent.ne[0] = q8_key_ne[0]; ent.ne[1] = q8_key_ne[1]; ent.ne[2] = q8_key_ne[2]; ent.ne[3] = q8_key_ne[3];
            ent.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), q8_bytes);
            q8_dst = ent.buf->ptr;
            ctx.luce_q8_memo.push_back(std::move(ent));
        } else {
            src1_q8_1.alloc(q8_bytes);
            q8_dst = src1_q8_1.ptr;
        }
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1_d, nullptr, q8_dst, src0->type, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        src1_q8_d = q8_dst;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    static const bool mmid_telemetry = []() {
        const char * value = std::getenv("LUCE_MMID_TELEMETRY");
        return value != nullptr && std::strcmp(value, "0") != 0;
    }();

    // [TAG_MMID_GROUPED] grouped-expert path for small MUL_MAT_ID batches.
    // Qualify Q5_0 for the Gemma 4 expert-down projection. A wider shape
    // screen found regressions, so other projections retain their fallback.
    // The grouped kernel reads complete four-row tiles; the qualified row
    // count is divisible by four. Broadcast and per-slot inputs are supported.
    const bool q5_grouped = src0->type == GGML_TYPE_Q5_0 && cc == 860 &&
        ncols_dst == 16 && nchannels_dst == 8 && ne00 == 704 && ne01 == 2816 &&
        (nchannels_y == 1 || nchannels_y == 8) &&
        fusion_local.gate == nullptr && fusion_local.x_bias == nullptr && fusion_local.gate_bias == nullptr &&
        mmid_grouped_env() && mmid_grouped_type_ok(src0->type) && mmid_grouped_device_ok();
    if (ids && (q5_grouped || ggml_cuda_mmvq_mmid_grouped_enabled(
            src0->type, cc, ncols_dst, nchannels_dst*ncols_dst) || mmid_grouped_requested(dst, cc))) {
        // Batches above MMID_GROUPED_MAX_PAIRS fall through to the legacy
        // per-expert kernel instead of aborting the request.
        const int np = (int) (nchannels_dst*ncols_dst);
        ggml_cuda_pool_alloc<int32_t> mmid_meta(ctx.pool());
        int32_t * meta_d = nullptr;
        float * gate_w = nullptr;
        int gate_w_stride = 0;
        float gate_tau = 0.0f;
        const mmid_gate_extra * gx = (const mmid_gate_extra *) ids->extra;  // [TAG_MMID_ADAPTIVE_K]
        if (gx != nullptr && gx->magic == MMID_GATE_MAGIC && gx->weights != nullptr && gx->weights->data != nullptr) {
            gate_w        = (float *) gx->weights->data;
            gate_w_stride = (int) (gx->weights->nb[1]/sizeof(float));
            gate_tau      = gx->tau;
        }
        // The gate, up and down products of an MoE layer read the same ids, so
        // with fixed top-k (nothing gates them) their expert grouping is the
        // same: it is computed once per evaluation and kept beside the
        // memoized q8_1 activations (same lifetime, same LIFO release), keyed
        // by the ids node like those are by their source node. Only when no
        // local pool block is outstanding, which the release order needs.
        const bool prep_memo = gate_w == nullptr && src1_q8_1.ptr == nullptr &&
                               ids->buffer != nullptr && ctx.stream_context().concurrent_events.empty();
        if (prep_memo) {
            for (const auto & e : ctx.luce_q8_memo) {
                if (e.src0_type == MMID_PREP_MEMO_KIND && e.src1_node == (const void *) ids &&
                    e.src1_data == (const void *) ids_d && e.ne[0] == np && e.ne[1] == ncols_dst &&
                    e.ne[2] == nchannels_dst && e.ne[3] == ids_stride) {
                    meta_d = (int32_t *) e.buf->ptr;
                    break;
                }
            }
        }
        if (meta_d == nullptr) {
            if (prep_memo) {
                ggml_backend_cuda_context::luce_q8_memo_entry ent;
                ent.src1_node = (const void *) ids;
                ent.src1_data = (const void *) ids_d;
                ent.src0_type = MMID_PREP_MEMO_KIND;
                ent.ne[0] = np; ent.ne[1] = ncols_dst; ent.ne[2] = nchannels_dst; ent.ne[3] = ids_stride;
                ent.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), MMID_META_INTS*sizeof(int32_t));
                meta_d = (int32_t *) ent.buf->ptr;
                ctx.luce_q8_memo.push_back(std::move(ent));
            } else {
                meta_d = mmid_meta.alloc(MMID_META_INTS);
            }
            // Adaptive-k writes -1 drop sentinels, so it must gate a scratch copy:
            // sibling weights can still take the legacy kernel, which interprets
            // ids as unsigned. Fixed top-k only reads ids and avoids both the
            // allocation and the tiny device-to-device copy on every expert op.
            ggml_cuda_pool_alloc<int32_t> ids_gated(ctx.pool());
            int32_t * prep_ids = const_cast<int32_t *>(ids_d);
            int prep_ids_stride = (int) ids_stride;
            if (gate_w != nullptr) {
                prep_ids = ids_gated.alloc((size_t) np);
                prep_ids_stride = (int) nchannels_dst;
                CUDA_CHECK(cudaMemcpy2DAsync(prep_ids, nchannels_dst*sizeof(int32_t),
                                             ids_d, ids_stride*sizeof(int32_t),
                                             nchannels_dst*sizeof(int32_t), ncols_dst,
                                             cudaMemcpyDeviceToDevice, stream));
            }
            // q4/top4 has just 16 pairs. Launch the smallest whole-warp block
            // instead of 256 threads; __syncthreads() still covers every pair.
            const int prep_warp = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
            const int prep_threads = ((np + prep_warp - 1)/prep_warp)*prep_warp;
            mmid_group_prep<<<1, prep_threads, 0, stream>>>(
                prep_ids, meta_d, (int) nchannels_dst, (int) ncols_dst, prep_ids_stride,
                gate_w, gate_w_stride, gate_tau);
            CUDA_CHECK(cudaGetLastError());
        }
        if (mul_mat_vec_q_grouped_dispatch(
                src0->type, src0->data, src1_q8_d, meta_d, fusion_local, dst_d,
                (int) ne00, (int) ne01, (int) nchannels_y,
                (int) s01, (int) stride_col_y, (int) stride_col_dst,
                (int) s02, (int) stride_channel_y, (int) stride_channel_dst,
                np, stream)) {
            ++g_mmvq_mmid_grouped_launch_count;
            ++g_mmvq_mmid_grouped_launch_count_on[ggml_cuda_get_device()];
            if (mmid_telemetry) {
                std::fprintf(stderr,
                    "[dflash-mmid] event=mmvq type=%s width=%lld pairs=%d variant=grouped\n",
                    ggml_type_name(src0->type), (long long) ncols_dst, np);
            }
            return;
        }
    }

    if (mmid_telemetry && ids) {
        if (ncols_dst < 2) {
            // Single-token MUL_MAT_ID: the ordinary single-column MMVQ case, not
            // the multi-token legacy MoE launch the grouped path falls back to.
            std::fprintf(stderr,
                "[dflash-mmid] event=mmvq type=%s width=%lld pairs=%lld variant=single\n",
                ggml_type_name(src0->type), (long long) ncols_dst,
                (long long) (nchannels_dst*ncols_dst));
        } else {
            // Name the kernel mul_mat_vec_q_switch_type will actually run for this
            // ungrouped multi-token batch, so the label is not misreported when the
            // tokenwise or generic MMVQ modes are selected by env.
            static const bool tokenwise_mmid = []() {
                const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_TOKENWISE");
                return e && e[0] == '1' && e[1] == '\0';
            }();
            static const bool moe_kernel = []() {
                const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_KERNEL");
                return !(e && e[0] == '0' && e[1] == '\0');
            }();
            const char * variant =
                (tokenwise_mmid || mmid_invariant_tokenwise(src0->type, cc, ncols_dst)) ? "tokenwise" :
                (moe_kernel || ncols_dst > MMVQ_MAX_BATCH_SIZE) ? "moe" : "generic";
            const char * reason =
                ncols_dst > MMVQ_MAX_MOE_BATCH_SIZE ? "width_gt_16" :
                (int) (nchannels_dst*ncols_dst) > MMID_GROUPED_MAX_PAIRS ? "pairs_gt_256" :
                !mmid_grouped_arch_ok(cc) ? "unsupported_arch" :
                !mmid_grouped_device_ok() ? "device_filtered" :
                !mmid_grouped_selected(src0->type, cc) ? "not_selected" : "dispatch_rejected";
            std::fprintf(stderr,
                "[dflash-mmid] event=mmvq type=%s width=%lld pairs=%lld variant=%s reason=%s\n",
                ggml_type_name(src0->type), (long long) ncols_dst,
                (long long) (nchannels_dst*ncols_dst), variant, reason);
        }
    }

    // A flagged column range of Q8_0 rows: its first block in the whole rows
    // (ggml_backend_cuda_mul_mat_whole_row_lanes).
    int kb_off = 0;
    if (!ids && src0->type == GGML_TYPE_Q8_0 && dst->op == GGML_OP_MUL_MAT &&
        dst->op_params[1] == GGML_CUDA_WHOLE_ROW_LANES &&
        src0->view_src != nullptr && src0->nb[1] == src0->view_src->nb[1]) {
        kb_off = (int) ((src0->view_offs % src0->nb[1]) / sizeof(block_q8_0));
    }
    const bool rdna4_rows = !ids && src0->type == GGML_TYPE_Q8_0 && dst->op == GGML_OP_MUL_MAT &&
                            dst->op_params[kMulMatRdna4RowsParam] == kMulMatRdna4Rows;
    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_d, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream, kb_off, rdna4_rows);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

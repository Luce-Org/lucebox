#include "hc-cn.cuh"
#include "qwen4exp-common.cuh"
#include <cstdlib>

#define HC_CN_MAX_EMB 3072

#define HC_CN_BLOCK2 256

// Q8 activation tiles for the W8A8 HC down projection (mmb-w8a8.cuh layout: 16 tokens x 32 K per 576 bytes, codes
// [half][token][16], F32 scales at +512). The 16 threads holding a 32-wide block share its absmax; each writes its two
// codes. kk = stream * n_embd + col is the K index of the pair, nkb = hc * n_embd / 32.
static __device__ __forceinline__ void hc_q8_pair(int8_t * q8, const int nkb, const int t, const int kk, const float v0, const float v1) {
    float m = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, off, 32));
    const float d = m / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    const int q0 = (int) roundf(v0 * id), q1 = (int) roundf(v1 * id);
    int8_t * tile = q8 + ((size_t) (t / 16) * nkb + kk / 32) * 576;
    const int pos = kk % 32, tl = t % 16;
    *(uint16_t *) (tile + (pos / 16) * 256 + tl * 16 + (pos % 16)) = (uint16_t) ((q0 & 0xff) | ((q1 & 0xff) << 8));
    if ((threadIdx.x & 15) == 0) *(float *) (tile + 512 + tl * 4) = d;
}

// One q8_1 block of xn as MMVQ's quantize_q8_1 writes it, from the 16 lanes of a half warp holding its 32 elements in
// pairs (v0 = element 2l, v1 = element 2l + 1). The block sum follows quantize_q8_1's 32-lane xor butterfly: its
// offsets 16, 8, 4, 2 pair lanes 8, 4, 2, 1 apart here, and offset 1 pairs a lane's own two elements.
static __device__ __forceinline__ void hc_q8_1_pair(block_q8_1 * q8, const int64_t kk, const float v0, const float v1) {
    float m = fmaxf(fabsf(v0), fabsf(v1));
    float s0 = v0, s1 = v1;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, off, 32));
        s0 += __shfl_xor_sync(0xffffffff, s0, off, 32);
        s1 += __shfl_xor_sync(0xffffffff, s1, off, 32);
    }
    const float sum = s0 + s1;
    const float d = m / 127.0f;
    block_q8_1 * b = q8 + kk / QK8_1;
    const int pos = (int) (kk % QK8_1);
    const int q0 = m == 0.0f ? 0 : (int) roundf(v0 / d);
    const int q1 = m == 0.0f ? 0 : (int) roundf(v1 / d);
    *(uint16_t *) (b->qs + pos) = (uint16_t) ((q0 & 0xff) | ((q1 & 0xff) << 8));
    if (pos == 0) b->ds = make_half2(d, sum);
}

template <bool HAS_Q81>
static __global__ void __launch_bounds__(HC_CN_BLOCK2, 4) hc_combine_norm_f32_b256_n2048(
        const float * __restrict__ inject, const float * __restrict__ residual,
        const float * __restrict__ block_out, const float * __restrict__ gamma,
        float * __restrict__ out_res, float * __restrict__ out_xn,
        const float s1, const float b1, const float s2, const float b2, const float eps,
        block_q8_1 * __restrict__ q81) {
    __shared__ float s_sum[32];
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int KP = 4;
    const float x1 = s1 * inject[(int64_t) t * hc + c] + b1;
    const float x2 = q4x_sigmoid(x1);
    const float w  = s2 * x2 + b2;
    const int64_t row = (int64_t) t * hc + c;
    const float * res = residual  + row * n_embd;
    float *       dst = out_res   + row * n_embd;
    const float * blk = block_out + (int64_t) t * n_embd;
    const float * g   = gamma     + (int64_t) c * n_embd;

    float2 rv[KP], mv[KP], gv[KP];
#pragma unroll
    for (int k = 0; k < KP; ++k) {
        const int col = (tid + k * HC_CN_BLOCK2) * 2;
        rv[k] = *(const float2 *)(res + col);
        mv[k] = *(const float2 *)(blk + col);
        gv[k] = *(const float2 *)(g   + col);
    }

    float xs[2 * KP];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < KP; ++k) {
        const int col = (tid + k * HC_CN_BLOCK2) * 2;
        const float a0 = q4x_add_rn(rv[k].x, q4x_mul_rn(mv[k].x, w));
        const float a1 = q4x_add_rn(rv[k].y, q4x_mul_rn(mv[k].y, w));
        *(float2 *)(dst + col) = make_float2(a0, a1);
        xs[2 * k] = a0; xs[2 * k + 1] = a1;
        tmp += a0 * a0 + a1 * a1;
    }

    tmp = warp_reduce_sum(tmp);
    if ((tid & 31) == 0) {
        s_sum[tid >> 5] = tmp;
    }
    __syncthreads();
    tmp = ((s_sum[0] + s_sum[4]) + (s_sum[2] + s_sum[6])) + ((s_sum[1] + s_sum[5]) + (s_sum[3] + s_sum[7]));
    const float mean  = tmp / n_embd;
    const float scale = rsqrtf(mean + eps);
    float * xn = out_xn + row * n_embd;
#pragma unroll
    for (int k = 0; k < KP; ++k) {
        const int col = (tid + k * HC_CN_BLOCK2) * 2;
        const float v0 = scale * xs[2 * k] * gv[k].x;
        const float v1 = scale * xs[2 * k + 1] * gv[k].y;
        *(float2 *)(xn + col) = make_float2(v0, v1);
        if constexpr (HAS_Q81) {
            hc_q8_1_pair(q81, (int64_t) t * hc * n_embd + (int64_t) c * n_embd + col, v0, v1);
        }
    }
}

// two elements per thread per iteration, packed 32-bit accesses. q81: xn's q8_1 rows too ([hc * n_embd, T], the HC
// down projection's MMVQ input; hc * n_embd a multiple of MATRIX_ROW_PADDING, so no padding blocks). block_out2 set:
// the block output is block_out + block_out2, added as binbcast.cu's op_add adds them.
template <int KP = (HC_CN_MAX_EMB / 2 + HC_CN_BLOCK2 - 1) / HC_CN_BLOCK2>
static __global__ void __launch_bounds__(HC_CN_BLOCK2, 4) hc_combine_norm_f32_b256(
        const float * inject, const float * residual,
        const float * block_out, const float * block_out2, const float * gamma,
        float * out_res, float * out_xn, uint16_t * out_xn_bf16, const bool store_xn_f32,
        const int n_embd, const float s1, const float b1, const float s2, const float b2, const float eps, int8_t * q8,
        block_q8_1 * q81) {
    __shared__ float s_sum[32];
    const int c = blockIdx.x, t = blockIdx.y, hc = gridDim.x, tid = threadIdx.x;
    const float x1 = s1 * inject[(int64_t) t * hc + c] + b1;
    const float x2 = q4x_sigmoid(x1);
    const float w  = s2 * x2 + b2;
    const int64_t row = (int64_t) t * hc + c;
    const float * res = residual  + row * n_embd;
    float *       dst = out_res   + row * n_embd;
    const float * blk = block_out + (int64_t) t * n_embd;
    const float * blk2 = block_out2 ? block_out2 + (int64_t) t * n_embd : nullptr;
    float xs[2 * KP];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < KP; ++k) {
        const int col = (tid + k * HC_CN_BLOCK2) * 2;
        xs[2 * k] = 0.0f; xs[2 * k + 1] = 0.0f;
        if (col + 1 < n_embd) {
            const float2 r = *(const float2 *)(res + col);
            float2 m = *(const float2 *)(blk + col);
            if (blk2) {
                const float2 m2 = *(const float2 *)(blk2 + col);
                m = make_float2(q4x_add_rn(m.x, m2.x), q4x_add_rn(m.y, m2.y));
            }
            const float a0 = q4x_add_rn(r.x, q4x_mul_rn(m.x, w));
            const float a1 = q4x_add_rn(r.y, q4x_mul_rn(m.y, w));
            *(float2 *)(dst + col) = make_float2(a0, a1);
            xs[2 * k] = a0; xs[2 * k + 1] = a1;
            tmp += a0 * a0 + a1 * a1;
        } else if (col < n_embd) {
            const float mb = blk2 ? q4x_add_rn(blk[col], blk2[col]) : blk[col];
            const float a0 = q4x_add_rn(res[col], q4x_mul_rn(mb, w));
            dst[col] = a0;
            xs[2 * k] = a0;
            tmp += a0 * a0;
        }
    }
    tmp = warp_reduce_sum(tmp);
    if ((tid & 31) == 0) {
        s_sum[tid >> 5] = tmp;
    }
    __syncthreads();
    tmp = ((s_sum[0] + s_sum[4]) + (s_sum[2] + s_sum[6])) + ((s_sum[1] + s_sum[5]) + (s_sum[3] + s_sum[7]));
    const float mean  = tmp / n_embd;
    const float scale = rsqrtf(mean + eps);
    const float * g  = gamma  + (int64_t) c * n_embd;
    float *       xn = out_xn + row * n_embd;
    uint16_t *    xh = out_xn_bf16 ? out_xn_bf16 + row * n_embd : nullptr;
#pragma unroll
    for (int k = 0; k < KP; ++k) {
        const int col = (tid + k * HC_CN_BLOCK2) * 2;
        if (col + 1 < n_embd) {
            const float2 gv = *(const float2 *)(g + col);
            const float v0 = scale * xs[2 * k] * gv.x, v1 = scale * xs[2 * k + 1] * gv.y;
            if (store_xn_f32) *(float2 *)(xn + col) = make_float2(v0, v1);
            if (xh) *(uint32_t *)(xh + col) = q4x_pack2(v0, v1);
            if (q8) hc_q8_pair(q8, gridDim.x * n_embd / 32, t, c * n_embd + col, v0, v1);
            if (q81) hc_q8_1_pair(q81, (int64_t) t * gridDim.x * n_embd + (int64_t) c * n_embd + col, v0, v1);
        } else if (col < n_embd) {
            const float v0 = scale * xs[2 * k] * g[col];
            if (store_xn_f32) xn[col] = v0;
            if (xh) xh[col] = q4x_f2bf(v0);
        }
    }
}

// MoE mode: one block per token builds the MoE block output for its columns once, then runs the per-stream body of
// hc_combine_norm_f32_b256 (same thread mapping, expressions and reduction) for every stream. Bit-exact against
// DS4_MOE_COMBINE + HC_COMBINE_NORM.
template <bool DOWN_F16, int KP = (HC_CN_MAX_EMB / 2 + HC_CN_BLOCK2 - 1) / HC_CN_BLOCK2>
static __global__ void __launch_bounds__(HC_CN_BLOCK2, 4) hc_combine_norm_moe_f32_b256(
        const float * inject, const float * residual, const float * gamma,
        const void * down, const float * moe_w, const float * shared, const float * sh_logit,
        float * out_res, float * out_xn, uint16_t * out_xn_bf16, const bool store_xn_f32,
        const int n_embd, const int hc, const int n_used, const int64_t down_s1, const int64_t down_s2,
        const int64_t w_s1, const int64_t sh_s1,
        const float s1, const float b1, const float s2, const float b2, const float eps, int8_t * q8) {
    __shared__ float s_sum[32];
    const int t = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
    float ms[2 * KP];
    const float sig = q4x_sigmoid(sh_logit[t]);
    const float * wr = moe_w + (int64_t) t * w_s1;
    // Routes outermost: every route issues all of this thread's column loads at once (the per-element add order is
    // still route order, so the result is unchanged).
#pragma unroll
    for (int i = 0; i < 2 * KP; ++i) ms[i] = 0.0f;
    for (int e = 0; e < n_used; ++e) {
        const float w = wr[e];
        if (w == 0.0f) continue;
        const int64_t rb = (int64_t) t * down_s2 + (int64_t) e * down_s1;
#pragma unroll
        for (int k = 0; k < KP; ++k) {
            const int col = (tid + k * HC_CN_BLOCK2) * 2;
            if (col + 1 < n_embd) {
                float v0, v1;
                if constexpr (DOWN_F16) {
                    const __half2 h = *(const __half2 *) ((const half *) down + rb + col);
                    v0 = __low2float(h); v1 = __high2float(h);
                } else {
                    const float2 f = *(const float2 *) ((const float *) down + rb + col);
                    v0 = f.x; v1 = f.y;
                }
                ms[2 * k]     = __fadd_rn(ms[2 * k],     __fmul_rn(v0, w));
                ms[2 * k + 1] = __fadd_rn(ms[2 * k + 1], __fmul_rn(v1, w));
            } else if (col < n_embd) {
                const float v0 = DOWN_F16 ? __half2float(((const half *) down)[rb + col]) : ((const float *) down)[rb + col];
                ms[2 * k] = __fadd_rn(ms[2 * k], __fmul_rn(v0, w));
            }
        }
    }
#pragma unroll
    for (int k = 0; k < KP; ++k) {
        const int col = (tid + k * HC_CN_BLOCK2) * 2;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (col + j < n_embd) {
                const float sh = shared[(int64_t) t * sh_s1 + col + j] * sig;
                ms[2 * k + j] = __fadd_rn(sh, ms[2 * k + j]);
            }
        }
    }
    const float x1 = s1 * inject[(int64_t) t * hc + c] + b1;
    const float x2 = q4x_sigmoid(x1);
    const float w  = s2 * x2 + b2;
        const int64_t row = (int64_t) t * hc + c;
        const float * res = residual + row * n_embd;
        float *       dst = out_res  + row * n_embd;
        float xs[2 * KP];
        float tmp = 0.0f;
#pragma unroll
        for (int k = 0; k < KP; ++k) {
            const int col = (tid + k * HC_CN_BLOCK2) * 2;
            xs[2 * k] = 0.0f; xs[2 * k + 1] = 0.0f;
            if (col + 1 < n_embd) {
                const float2 v = *(const float2 *)(res + col);
                const float r0 = v.x, r1 = v.y, m0 = ms[2 * k], m1 = ms[2 * k + 1];
                const float a0 = q4x_add_rn(r0, q4x_mul_rn(m0, w));
                const float a1 = q4x_add_rn(r1, q4x_mul_rn(m1, w));
                *(float2 *)(dst + col) = make_float2(a0, a1);
                xs[2 * k] = a0; xs[2 * k + 1] = a1;
                tmp += a0 * a0 + a1 * a1;
            } else if (col < n_embd) {
                const float r0 = res[col], m0 = ms[2 * k];
                const float a0 = q4x_add_rn(r0, q4x_mul_rn(m0, w));
                dst[col] = a0;
                xs[2 * k] = a0;
                tmp += a0 * a0;
            }
        }
        tmp = warp_reduce_sum(tmp);
        if ((tid & 31) == 0) {
            s_sum[tid >> 5] = tmp;
        }
        __syncthreads();
        tmp = ((s_sum[0] + s_sum[4]) + (s_sum[2] + s_sum[6])) + ((s_sum[1] + s_sum[5]) + (s_sum[3] + s_sum[7]));
        const float mean  = tmp / n_embd;
        const float scale = rsqrtf(mean + eps);
        const float * g  = gamma  + (int64_t) c * n_embd;
        float *       xn = out_xn + row * n_embd;
        uint16_t *    xh = out_xn_bf16 ? out_xn_bf16 + row * n_embd : nullptr;
#pragma unroll
        for (int k = 0; k < KP; ++k) {
            const int col = (tid + k * HC_CN_BLOCK2) * 2;
            if (col + 1 < n_embd) {
                const float2 gv = *(const float2 *)(g + col);
                const float v0 = scale * xs[2 * k] * gv.x, v1 = scale * xs[2 * k + 1] * gv.y;
                if (store_xn_f32) *(float2 *)(xn + col) = make_float2(v0, v1);
                if (xh) *(uint32_t *)(xh + col) = q4x_pack2(v0, v1);
                if (q8) hc_q8_pair(q8, hc * n_embd / 32, t, c * n_embd + col, v0, v1);
            } else if (col < n_embd) {
                const float v0 = scale * xs[2 * k] * g[col];
                if (store_xn_f32) xn[col] = v0;
                if (xh) xh[col] = q4x_f2bf(v0);
            }
        }
}

void ggml_cuda_op_hc_combine_norm(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_combine_norm_args & a) {
    const int64_t n_embd   = a.out_res->ne[0];
    const int64_t hc       = a.out_res->ne[1];
    const int64_t n_tokens = a.out_res->ne[2] * a.out_res->ne[3];

    if (a.moe_down) {
        GGML_ASSERT(n_embd <= HC_CN_MAX_EMB && a.out_res->ne[3] == 1);
        GGML_ASSERT(a.moe_down->ne[0] == n_embd && a.moe_down->ne[2] == n_tokens && a.moe_down->nb[0] == sizeof(float));
        GGML_ASSERT(a.moe_w->ne[0] == a.moe_down->ne[1] && ggml_nrows(a.moe_w) == n_tokens);
        GGML_ASSERT(a.moe_shared->ne[0] == n_embd && ggml_nrows(a.moe_shared) == n_tokens && ggml_nelements(a.moe_sh_logit) == n_tokens);
        // moe_down_f16: the routed down rows hold F16 in place (element strides unchanged, 2 bytes each).
        auto kern = (n_embd <= 4 * 2 * HC_CN_BLOCK2)
            ? (a.moe_down_f16 ? hc_combine_norm_moe_f32_b256<true, 4> : hc_combine_norm_moe_f32_b256<false, 4>)
            : (a.moe_down_f16 ? hc_combine_norm_moe_f32_b256<true>    : hc_combine_norm_moe_f32_b256<false>);
        kern<<<dim3((unsigned) n_tokens, (unsigned) hc, 1), HC_CN_BLOCK2, 0, ctx.stream()>>>(
            (const float *) a.inject->data, (const float *) a.residual->data, (const float *) a.gamma->data,
            (const void *) a.moe_down->data, (const float *) a.moe_w->data, (const float *) a.moe_shared->data,
            (const float *) a.moe_sh_logit->data,
            (float *) a.out_res->data, (float *) a.out_xn->data, a.out_xn_bf16, a.store_xn_f32,
            (int) n_embd, (int) hc, (int) a.moe_down->ne[1],
            (int64_t) (a.moe_down->nb[1] / sizeof(float)), (int64_t) (a.moe_down->nb[2] / sizeof(float)),   // element strides
            (int64_t) (a.moe_w->nb[1] / sizeof(float)), (int64_t) (a.moe_shared->nb[1] / sizeof(float)),
            a.s1, a.b1, a.s2, a.b2, a.eps, a.out_q8);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // xs[] holds one row of HC_CN_MAX_EMB columns per block.
    GGML_ASSERT(n_embd <= HC_CN_MAX_EMB && a.out_res->ne[3] == 1);
    GGML_ASSERT(!a.out_q8_1 || (a.store_xn_f32 && n_embd % 64 == 0 && (n_embd * hc) % MATRIX_ROW_PADDING == 0));
    GGML_ASSERT(ggml_nelements(a.out_res) == ggml_nelements(a.out_xn) && ggml_are_same_shape(a.out_res, a.residual));
    GGML_ASSERT(ggml_nelements(a.block_out) == n_embd * n_tokens && ggml_nelements(a.gamma) == n_embd * hc &&
                ggml_nelements(a.inject) == hc * n_tokens);
    GGML_ASSERT(!a.block_out2 || (ggml_are_same_shape(a.block_out, a.block_out2) && ggml_is_contiguous(a.block_out) &&
                                   ggml_is_contiguous(a.block_out2) && a.block_out2->type == GGML_TYPE_F32));

    if (n_embd == 2048 && hc == 4 && !a.block_out2 && a.store_xn_f32 && !a.out_xn_bf16 && !a.out_q8) {
        if (a.out_q8_1) {
            hc_combine_norm_f32_b256_n2048<true><<<dim3(4, (unsigned) n_tokens, 1), HC_CN_BLOCK2, 0, ctx.stream()>>>(
                (const float *) a.inject->data, (const float *) a.residual->data,
                (const float *) a.block_out->data, (const float *) a.gamma->data,
                (float *) a.out_res->data, (float *) a.out_xn->data,
                a.s1, a.b1, a.s2, a.b2, a.eps, (block_q8_1 *) a.out_q8_1);
        } else {
            hc_combine_norm_f32_b256_n2048<false><<<dim3(4, (unsigned) n_tokens, 1), HC_CN_BLOCK2, 0, ctx.stream()>>>(
                (const float *) a.inject->data, (const float *) a.residual->data,
                (const float *) a.block_out->data, (const float *) a.gamma->data,
                (float *) a.out_res->data, (float *) a.out_xn->data,
                a.s1, a.b1, a.s2, a.b2, a.eps, nullptr);
        }
    } else if (n_embd <= 4 * 2 * HC_CN_BLOCK2) {
        hc_combine_norm_f32_b256<4><<<dim3((unsigned) hc, (unsigned) n_tokens, 1), HC_CN_BLOCK2, 0, ctx.stream()>>>(
            (const float *) a.inject->data, (const float *) a.residual->data,
            (const float *) a.block_out->data, a.block_out2 ? (const float *) a.block_out2->data : nullptr,
            (const float *) a.gamma->data,
            (float *) a.out_res->data, (float *) a.out_xn->data, a.out_xn_bf16, a.store_xn_f32,
            (int) n_embd, a.s1, a.b1, a.s2, a.b2, a.eps, a.out_q8, (block_q8_1 *) a.out_q8_1);
    } else {
        hc_combine_norm_f32_b256<<<dim3((unsigned) hc, (unsigned) n_tokens, 1), HC_CN_BLOCK2, 0, ctx.stream()>>>(
            (const float *) a.inject->data, (const float *) a.residual->data,
            (const float *) a.block_out->data, a.block_out2 ? (const float *) a.block_out2->data : nullptr,
            (const float *) a.gamma->data,
            (float *) a.out_res->data, (float *) a.out_xn->data, a.out_xn_bf16, a.store_xn_f32,
            (int) n_embd, a.s1, a.b1, a.s2, a.b2, a.eps, a.out_q8, (block_q8_1 *) a.out_q8_1);
    }
    CUDA_CHECK(cudaGetLastError());
}

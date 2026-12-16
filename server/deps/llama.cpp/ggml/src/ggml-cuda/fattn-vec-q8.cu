#include "fattn-vec.cuh"

template <int D, int ncols2, int nthreads = 128>
__launch_bounds__(nthreads, 4)
static __global__ void flash_attn_ext_vec_gqa_q8(
        const char * __restrict__ Q,
        const char * __restrict__ K,
        const char * __restrict__ V,
        const char * __restrict__ mask,
        const char * __restrict__ sinks,
        const int  * __restrict__ KV_max,
        const uint32_t * __restrict__ KV_live,
        float      * __restrict__ dst,
        float2     * __restrict__ dst_meta,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int32_t nb32, const int64_t nb33) {
#if defined(FLASH_ATTN_AVAILABLE) && defined(V_DOT2_F32_F16_AVAILABLE)
    GGML_UNUSED_VARS(KV_live, max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne03, ne10, ne13, ne31, ne32, nb32);

    static_assert(D == 256, "D must be 256");
    static_assert(ncols2 == 4 || ncols2 == 8, "ncols2 must be 4 or 8");

    constexpr int nwarps      = nthreads / WARP_SIZE;
    constexpr int nthreads_KQ = 2;
    constexpr int nthreads_V  = 32;

    const int ic0       = blockIdx.x;
    const int sequence  = blockIdx.z / (ne02 / ncols2);
    const int head0     = blockIdx.z * ncols2 - sequence * ne02;
    const int gqa_ratio = ne02 / ne12;
    const int tid       = WARP_SIZE * threadIdx.y + threadIdx.x;
    __builtin_assume(tid < nthreads);

    const int k_VKQ_max = KV_max ? KV_max[sequence * gridDim.x + blockIdx.x] : ne11;
    if (gridDim.y > 1 && blockIdx.y * nthreads >= k_VKQ_max && (!sinks || blockIdx.y > 0)) {
        if (tid < ncols2) {
            dst_meta[((sequence * int(ne01.z) + ic0) * ne02 + (head0 + tid)) * gridDim.y + blockIdx.y] =
                make_float2(-FLT_MAX / 2.0f, 0.0f);
        }
        return;
    }

    Q += (int64_t) nb03 * sequence + (int64_t) nb02 * head0 + (int64_t) nb01 * ic0;
    K += (int64_t) nb13 * sequence + (int64_t) nb12 * (head0 / gqa_ratio);
    V += (int64_t) nb23 * sequence + (int64_t) nb22 * (head0 / gqa_ratio);
    const half * maskh = (mask && ne33 > 0)
        ? (const half *) (mask + (int64_t) nb33 * (sequence % ne33) + (int64_t) nb31 * ic0)
        : nullptr;

    union SharedMem {
        struct {
            __align__(16) int   Q_i32[(D / 4) / nthreads_KQ][nthreads_KQ][ncols2];
            __align__(16) float Q_d[D / QK8_1][ncols2];
            half                KQ[ncols2 * nthreads];
        } loop;
        half2 VKQ_tmp[ncols2][nwarps * (D / 2)];
    };
    __shared__ SharedMem smem;
    __shared__ float KQ_max_shared[ncols2][WARP_SIZE];
    __shared__ float KQ_sum_shared[ncols2][WARP_SIZE];

    half2 VKQ[ncols2][(D / 2) / nthreads_V] = {{{0.0f, 0.0f}}};
    float KQ_max[ncols2];
    float KQ_sum[ncols2];
#pragma unroll
    for (int j = 0; j < ncols2; ++j) {
        KQ_max[j] = -FLT_MAX / 2.0f;
        KQ_sum[j] = 0.0f;
        if (threadIdx.y == 0) {
            KQ_max_shared[j][threadIdx.x] = -FLT_MAX / 2.0f;
            KQ_sum_shared[j][threadIdx.x] = 0.0f;
        }
    }

    // Quantize all ncols2 Q heads directly into smem.loop (bit-identical to quantize_q8_1_to_shared).
    {
        constexpr int nthreads_quantize = 32;
#pragma unroll
        for (int j = threadIdx.y; j < ncols2; j += nwarps) {
            const float * Q_f = (const float *) (Q + j * nb02);
#pragma unroll
            for (int i0 = 0; i0 < int(D / sizeof(int)); i0 += nthreads_quantize) {
                const float * x = Q_f + i0 * sizeof(int);
                float vals[sizeof(int)];
#pragma unroll
                for (int l = 0; l < int(sizeof(int)); ++l) {
                    vals[l] = scale * x[4 * threadIdx.x + l];
                }
                float amax = fabsf(vals[0]);
                float sum  = vals[0];
#pragma unroll
                for (int l = 1; l < int(sizeof(int)); ++l) {
                    amax = fmaxf(amax, fabsf(vals[l]));
                    sum += vals[l];
                }
#pragma unroll
                for (int mask_b = QI8_1 / 2; mask_b > 0; mask_b >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, mask_b, 32));
                    sum +=             __shfl_xor_sync(0xFFFFFFFF, sum,  mask_b, 32);
                }
                const float d = amax / 127;
                int q32 = 0;
                int8_t * q8 = (int8_t *) &q32;
                if (d != 0.0f) {
#pragma unroll
                    for (int l = 0; l < int(sizeof(int)); ++l) {
                        q8[l] = roundf(vals[l] / d);
                    }
                }
                const int idx = i0 + threadIdx.x;
                smem.loop.Q_i32[idx >> 1][idx & 1][j] = q32;
                if (threadIdx.x % QI8_1 == 0) {
                    smem.loop.Q_d[idx / QI8_1][j] = d;
                }
            }
        }
    }
    __syncthreads();

    K += (int64_t) blockIdx.y * nthreads * nb11;
    V += (int64_t) blockIdx.y * nthreads * nb21;
    if (maskh) {
        maskh += (int64_t) blockIdx.y * nthreads;
    }

    for (int k_VKQ_0 = blockIdx.y * nthreads; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y * nthreads,
             K += (int64_t) gridDim.y * nthreads * nb11, V += (int64_t) gridDim.y * nthreads * nb21,
             maskh = maskh ? (maskh + (int64_t) gridDim.y * nthreads) : nullptr) {
        float KQ_reg[ncols2];
        float KQ_max_new[ncols2];
#pragma unroll
        for (int j = 0; j < ncols2; ++j) {
            KQ_max_new[j] = KQ_max[j];
        }

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0) {
            const int i_KQ = threadIdx.y * WARP_SIZE + (threadIdx.x & ~(nthreads_KQ - 1)) + i_KQ_0;
            const block_q8_0 * K_q8_0 = (const block_q8_0 *) (K + (int64_t) i_KQ * nb11);
            const int parity = threadIdx.x & 1;

            float sum[ncols2] = {0.0f};
#pragma nounroll
            for (int ib = 0; ib < D / QK8_0; ++ib) {
                const float kd = __half2float(K_q8_0[ib].d);
                const float4 qd0 = *reinterpret_cast<const float4 *>(&smem.loop.Q_d[ib][0]);
                const float4 kqd0 = make_float4(kd * qd0.x, kd * qd0.y, kd * qd0.z, kd * qd0.w);
                float4 kqd1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if constexpr (ncols2 == 8) {
                    const float4 qd1 = *reinterpret_cast<const float4 *>(&smem.loop.Q_d[ib][4]);
                    kqd1 = make_float4(kd * qd1.x, kd * qd1.y, kd * qd1.z, kd * qd1.w);
                }
#pragma unroll
                for (int iq = 0; iq < 4; ++iq) {
                    const int s   = ib * 4 + iq;
                    const int iqs = iq * 2 + parity;
                    int kv;
                    ggml_cuda_memcpy_1<sizeof(kv), 2>(&kv, K_q8_0[ib].qs + 4 * iqs);
                    const int4 qv4_0 = *reinterpret_cast<const int4 *>(&smem.loop.Q_i32[s][parity][0]);
                    sum[0] += kqd0.x * float(ggml_cuda_dp4a(kv, qv4_0.x, 0));
                    sum[1] += kqd0.y * float(ggml_cuda_dp4a(kv, qv4_0.y, 0));
                    sum[2] += kqd0.z * float(ggml_cuda_dp4a(kv, qv4_0.z, 0));
                    sum[3] += kqd0.w * float(ggml_cuda_dp4a(kv, qv4_0.w, 0));
                    if constexpr (ncols2 == 8) {
                        const int4 qv4_1 = *reinterpret_cast<const int4 *>(&smem.loop.Q_i32[s][parity][4]);
                        sum[4] += kqd1.x * float(ggml_cuda_dp4a(kv, qv4_1.x, 0));
                        sum[5] += kqd1.y * float(ggml_cuda_dp4a(kv, qv4_1.y, 0));
                        sum[6] += kqd1.z * float(ggml_cuda_dp4a(kv, qv4_1.z, 0));
                        sum[7] += kqd1.w * float(ggml_cuda_dp4a(kv, qv4_1.w, 0));
                    }
                }
            }

            const float mask_val = maskh ? __half2float(maskh[i_KQ]) : 0.0f;
#pragma unroll
            for (int j = 0; j < ncols2; ++j) {
                sum[j] = warp_reduce_sum<nthreads_KQ>(sum[j]);
                if (maskh) {
                    sum[j] += mask_val;
                }
                KQ_max_new[j] = fmaxf(KQ_max_new[j], sum[j] + FATTN_KQ_MAX_OFFSET);
                if (parity == i_KQ_0) {
                    KQ_reg[j] = sum[j];
                }
            }
        }

#pragma unroll
        for (int j = 0; j < ncols2; ++j) {
#pragma unroll
            for (int offset = nthreads_KQ; offset < WARP_SIZE; offset <<= 1) {
                KQ_max_new[j] = fmaxf(KQ_max_new[j], __shfl_xor_sync(0xFFFFFFFF, KQ_max_new[j], offset, WARP_SIZE));
            }
            const float KQ_max_scale = expf(KQ_max[j] - KQ_max_new[j]);
            KQ_max[j] = KQ_max_new[j];

            KQ_reg[j] = expf(KQ_reg[j] - KQ_max[j]);
            KQ_sum[j] = KQ_sum[j] * KQ_max_scale + KQ_reg[j];
            smem.loop.KQ[j * nthreads + tid] = KQ_reg[j];

            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D / 2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0 / nthreads_V] *= KQ_max_scale_h2;
            }
        }

#pragma unroll 2
        for (int k0 = 0; k0 < WARP_SIZE; ++k0) {
            const int k = threadIdx.y * WARP_SIZE + k0;
            half2 KQ_k[ncols2];
#pragma unroll
            for (int j = 0; j < ncols2; ++j) {
                KQ_k[j] = __half2half2(smem.loop.KQ[j * nthreads + k]);
            }
            const block_q8_0 * V_row = (const block_q8_0 *) (V + (int64_t) k * nb21);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D / 2; i_VKQ_0 += nthreads_V * 2) {
                const int i0  = 2 * i_VKQ_0 + threadIdx.x * 4;
                const int ib  = i0 / QK8_0;
                const int iqs = i0 % QK8_0;
                int q32;
                ggml_cuda_memcpy_1<sizeof(q32), 2>(&q32, V_row[ib].qs + iqs);
                const half2 d = __half2half2(V_row[ib].d);
#if defined(GGML_USE_HIP)
                const uint32_t u32 = ((uint32_t) q32) ^ 0x80808080u;
                const uint32_t h0_bits = __builtin_amdgcn_perm(0x64006400u, u32, 0x07010500u);
                const uint32_t h1_bits = __builtin_amdgcn_perm(0x64006400u, u32, 0x07030502u);
                half2 h0, h1;
                __builtin_memcpy(&h0, &h0_bits, sizeof(h0));
                __builtin_memcpy(&h1, &h1_bits, sizeof(h1));
                const half2 bias = make_half2(1152.0f, 1152.0f);
                const half2 tmp0 = d * (h0 - bias);
                const half2 tmp1 = d * (h1 - bias);
#else
                const int8_t * qs = (const int8_t *) &q32;
                const half2 tmp0 = d * make_half2(qs[0], qs[1]);
                const half2 tmp1 = d * make_half2(qs[2], qs[3]);
#endif
#pragma unroll
                for (int j = 0; j < ncols2; ++j) {
                    VKQ[j][i_VKQ_0 / nthreads_V + 0] += tmp0 * KQ_k[j];
                    VKQ[j][i_VKQ_0 / nthreads_V + 1] += tmp1 * KQ_k[j];
                }
            }
        }
    }

    if (sinks && blockIdx.y == 0) {
#pragma unroll
        for (int j = 0; j < ncols2; ++j) {
            const float sink = ((const float *) sinks)[head0 + j];
            const float kqmax_new_j = fmaxf(sink, KQ_max[j]);
            const float KQ_max_scale = expf(KQ_max[j] - kqmax_new_j);
            KQ_max[j] = kqmax_new_j;
            KQ_sum[j] = KQ_sum[j] * KQ_max_scale + (tid == 0 ? expf(sink - KQ_max[j]) : 0.0f);
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D / 2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0 / nthreads_V] *= KQ_max_scale_h2;
            }
        }
    }

    if (threadIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < ncols2; ++j) {
            KQ_max_shared[j][threadIdx.y] = KQ_max[j];
        }
    }
    __syncthreads();

#pragma unroll
    for (int j_VKQ = 0; j_VKQ < ncols2; ++j_VKQ) {
        float kqmax_new = KQ_max_shared[j_VKQ][threadIdx.x];
        kqmax_new = warp_reduce_max(kqmax_new);
        const float kqmax_scale = expf(KQ_max[j_VKQ] - kqmax_new);
        KQ_max[j_VKQ] = kqmax_new;

        half2 * VKQ_tmp = smem.VKQ_tmp[j_VKQ] + threadIdx.y * (D / 2);
        const half2 kqmax_scale_h2 = make_half2(kqmax_scale, kqmax_scale);
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D / 2; i_VKQ_0 += nthreads_V) {
            VKQ[j_VKQ][i_VKQ_0 / nthreads_V] *= kqmax_scale_h2;
        }
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D / 2; i_VKQ_0 += nthreads_V * 2) {
            const int i_VKQ = i_VKQ_0 + threadIdx.x * 2;
            ggml_cuda_memcpy_1<4 * sizeof(half)>(VKQ_tmp + i_VKQ, &VKQ[j_VKQ][i_VKQ_0 / nthreads_V]);
        }

        KQ_sum[j_VKQ] *= kqmax_scale;
        KQ_sum[j_VKQ] = warp_reduce_sum(KQ_sum[j_VKQ]);
        if (threadIdx.x == 0) {
            KQ_sum_shared[j_VKQ][threadIdx.y] = KQ_sum[j_VKQ];
        }
    }
    __syncthreads();

#pragma unroll
    for (int j_VKQ = 0; j_VKQ < ncols2; ++j_VKQ) {
        const half * KQ_out = reinterpret_cast<const half *>(&smem.VKQ_tmp[j_VKQ][0]);
        float kq_sum = KQ_sum_shared[j_VKQ][threadIdx.x];
        kq_sum = warp_reduce_sum(kq_sum);
        KQ_sum[j_VKQ] = kq_sum;
#pragma unroll
        for (int i0 = 0; i0 < D; i0 += nthreads) {
            float dst_val = 0.0f;
#pragma unroll
            for (int w = 0; w < nwarps; ++w) {
                dst_val += float(KQ_out[w * D + i0 + tid]);
            }
            if (gridDim.y == 1) {
                dst_val /= kq_sum;
            }
            dst[(((sequence * int(ne01.z) + ic0) * ne02 + (head0 + j_VKQ)) * gridDim.y + blockIdx.y) * D + i0 + tid] = dst_val;
        }
    }

    if (gridDim.y != 1 && tid < ncols2) {
        dst_meta[((sequence * int(ne01.z) + ic0) * ne02 + (head0 + tid)) * gridDim.y + blockIdx.y] = make_float2(KQ_max[tid], KQ_sum[tid]);
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, KV_live, dst, dst_meta, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03, nb01, nb02, nb03, ne10, ne11, ne12, ne13, nb11, nb12, nb13,
        nb21, nb22, nb23, ne31, ne32, ne33, nb31, nb32, nb33);
    NO_DEVICE_CODE;
#endif // FLASH_ATTN_AVAILABLE && V_DOT2_F32_F16_AVAILABLE
}

void ggml_cuda_flash_attn_ext_vec_gqa_q8_256(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int nthreads = 128;
    constexpr int nwarps   = nthreads / WARP_SIZE;
    fattn_kernel_t fattn_kernel = flash_attn_ext_vec_gqa_q8<256, 4, nthreads>;
    launch_fattn<256, 1, 4>(ctx, dst, fattn_kernel, nwarps, 0, nthreads, false, false, false);
}

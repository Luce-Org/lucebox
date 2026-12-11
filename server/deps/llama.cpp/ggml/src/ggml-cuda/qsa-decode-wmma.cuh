#pragma once

typedef short qd_half16 __attribute__((ext_vector_type(16)));
typedef short qd_half8 __attribute__((ext_vector_type(8)));
typedef float qd_float8 __attribute__((ext_vector_type(8)));

// gfx11 WMMA: a lane holds all 16 K values of its A/B row and C rows 2*e + hi.
// gfx12 WMMA: a lane holds K values 8*hi .. 8*hi+7 and C rows 8*hi + e.
#if defined(RDNA4)
typedef qd_half8 qd_frag;
#define qd_wmma __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12
#else
typedef qd_half16 qd_frag;
#define qd_wmma __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
#endif

#if defined(__gfx1151__) || defined(RDNA4) || !defined(__HIP_DEVICE_COMPILE__)
template <bool KV_Q8_0 = false>
static __global__ __launch_bounds__(256) void qsa_decode_wmma_partial(
        const char * q, const char * k, const char * v, const char * mask, const char * ids,
        size_t q1, size_t q2, size_t k1, size_t k2, size_t v1, size_t v2, size_t m1, size_t i1,
        int nk, int ns, int nh, int gqa, int splits, float scale, float * partial) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, r = lane & 15, hi = lane >> 4;
    const int kvh = blockIdx.x, query = blockIdx.y, split = blockIdx.z;
    const int * ir = (const int *) (ids + query*i1);
    const half * mr = mask ? (const half *) (mask + query*m1) : nullptr;
    __shared__ union {
        uint16_t query_stage[8][16][32];
        float4 scores[8][64];
    } shared;
    __shared__ __align__(16) uint16_t probabilities[16][16];
    __shared__ __align__(16) uint16_t v_stage[16][264];
    __shared__ float alpha_s[16];
    qd_frag qf[2];
    const _Float16 hs = (_Float16) scale;
    for (int j = lane; j < 16*32; j += 32) {
        const int head = j/32, d = j%32;
        const float value = head < gqa ? *(const float *) (q + query*q1 + (kvh*gqa+head)*q2 + (w*32+d)*4) : 0.0f;
        shared.query_stage[w][head][d] = __builtin_bit_cast(uint16_t, (_Float16)value*hs);
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#if defined(RDNA4)
        qf[t] = __builtin_bit_cast(qd_frag, *(const uint4 *)&shared.query_stage[w][r][t*16+8*hi]);
#else
        const uint16_t * src = &shared.query_stage[w][r][t*16];
        qf[t] = __builtin_bit_cast(qd_half16, (uint4[2]){*(const uint4 *)src, *(const uint4 *)(src+8)});
#endif
    }
    __syncthreads();
    qd_float8 output[2] = {};
    float maximum = -INFINITY, normalizer = 0.0f;
    const int end = min(ns, split*64+64);
    for (int start = split*64; start < end; start += 16) {
        int keys[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int key = start+j < end ? ir[start+j] : -1;
            if (key < 0 || key >= nk || (mr && __half2float(mr[key]) == -INFINITY)) { key = -1; }
            keys[j] = key;
        }
        uint4 v_load0 = make_uint4(0, 0, 0, 0);
        uint4 v_load1 = make_uint4(0, 0, 0, 0);
        const int vk = threadIdx.x >> 4, vc = threadIdx.x & 15;
        if constexpr (!KV_Q8_0) {
            // Issue two coalesced 128-bit global loads per thread (covering all 256 F16 dims = 32 uint4s per key across
            // the 16-key tile) early so DRAM latency overlaps K*Q WMMA and softmax before storing into LDS after sync.
            const int vkey = keys[vk];
            const char * v_row = (vkey >= 0 && vkey < nk) ? (v + vkey*v1 + kvh*v2) : nullptr;
            if (v_row) {
                if ((((size_t) v_row) & 15u) == 0) {
                    const uint4 * vp = (const uint4 *) v_row;
                    v_load0 = vp[vc];
                    v_load1 = vp[vc + 16];
                } else {
                    const uint16_t * vp16 = (const uint16_t *) v_row;
                    uint16_t tmp0[8], tmp1[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        tmp0[e] = vp16[8 * vc + e];
                        tmp1[e] = vp16[8 * (vc + 16) + e];
                    }
                    v_load0 = __builtin_bit_cast(uint4, tmp0);
                    v_load1 = __builtin_bit_cast(uint4, tmp1);
                }
            }
        }
        qd_float8 scores = {};
        qd_frag kf[2] = {};
        const int key_k = keys[r];
        if (key_k >= 0 && key_k < nk) {
            if constexpr (KV_Q8_0) {
                const block_q8_0 * blk = (const block_q8_0 *) (k + key_k*k1 + kvh*k2) + w;
                const float d = __half2float(blk->d);
#pragma unroll
                for (int t = 0; t < 2; ++t) {
#if defined(RDNA4)
                    _Float16 vals[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        vals[e] = (_Float16) (d * (float) blk->qs[16*t + 8*hi + e]);
                    }
                    kf[t] = __builtin_bit_cast(qd_frag, vals);
#else
                    _Float16 vals[16];
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        vals[e] = (_Float16) (d * (float) blk->qs[16*t + e]);
                    }
                    kf[t] = __builtin_bit_cast(qd_half16, vals);
#endif
                }
            } else {
                const uint16_t * src = (const uint16_t *) (k + key_k*k1 + kvh*k2) + 32*w;
#if defined(RDNA4)
                kf[0] = __builtin_bit_cast(qd_frag, *(const uint4 *)(src+8*hi));
                kf[1] = __builtin_bit_cast(qd_frag, *(const uint4 *)(src+16+8*hi));
#else
                kf[0] = __builtin_bit_cast(qd_half16, (uint4[2]){*(const uint4 *)src, *(const uint4 *)(src+8)});
                kf[1] = __builtin_bit_cast(qd_half16, (uint4[2]){*(const uint4 *)(src+16), *(const uint4 *)(src+24)});
#endif
            }
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            scores = qd_wmma(kf[t], qf[t], scores);
        }
        shared.scores[w][lane*2] = make_float4(scores[0],scores[1],scores[2],scores[3]);
        shared.scores[w][lane*2+1] = make_float4(scores[4],scores[5],scores[6],scores[7]);
        __syncthreads();
        if constexpr (!KV_Q8_0) {
            *(uint4 *) &v_stage[vk][8 * vc] = v_load0;
            *(uint4 *) &v_stage[vk][8 * (vc + 16)] = v_load1;
        }
        if (w == 0) {
            float score[8] = {};
#pragma unroll
            for (int sw = 0; sw < 8; ++sw) {
                const float4 lo = shared.scores[sw][lane*2], high = shared.scores[sw][lane*2+1];
                score[0]+=lo.x;score[1]+=lo.y;score[2]+=lo.z;score[3]+=lo.w;
                score[4]+=high.x;score[5]+=high.y;score[6]+=high.z;score[7]+=high.w;
            }
            float local = -INFINITY;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(RDNA4)
                const int key = keys[8*hi+e];
#else
                const int key = keys[2*e+hi];
#endif
                if (key < 0 || key >= nk) { score[e] = -INFINITY; }
                else if (mr) { score[e] += __half2float(mr[key]); }
                local = fmaxf(local,score[e]);
            }
            local = fmaxf(local,__shfl_xor(local,16));
            const float next = fmaxf(maximum,local);
            const float alpha = next == -INFINITY ? 1.0f : exp2f((maximum-next)*1.4426950408889634f);
            float sum = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p = next == -INFINITY ? 0.0f : exp2f((score[e]-next)*1.4426950408889634f);
                sum += p;
#if defined(RDNA4)
                probabilities[r][8*hi+e] = __builtin_bit_cast(uint16_t,(_Float16)p);
#else
                probabilities[r][2*e+hi] = __builtin_bit_cast(uint16_t,(_Float16)p);
#endif
            }
            sum += __shfl_xor(sum,16);
            normalizer = normalizer*alpha+sum;
            maximum = next;
            if (hi == 0) { alpha_s[r] = alpha; }
        }
        __syncthreads();
        const float alpha = alpha_s[r];
#if defined(RDNA4)
        const qd_frag pf = __builtin_bit_cast(qd_frag, *(const uint4 *)&probabilities[r][8*hi]);
#else
        const qd_half16 pf = __builtin_bit_cast(qd_half16, (uint4[2]){
            *(const uint4 *)&probabilities[r][0], *(const uint4 *)&probabilities[r][8]});
#endif
#if defined(RDNA4)
        qd_frag vf[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            uint16_t values[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if constexpr (KV_Q8_0) {
                    const int key = keys[8*hi+j];
                    if (key >= 0 && key < nk) {
                        const block_q8_0 * blk = (const block_q8_0 *) (v + key*v1 + kvh*v2) + w;
                        values[j] = __builtin_bit_cast(uint16_t, (_Float16) (__half2float(blk->d) * (float) blk->qs[16*t + r]));
                    } else {
                        values[j] = 0;
                    }
                } else {
                    values[j] = v_stage[8*hi+j][32*w+16*t+r];
                }
            }
            vf[t] = __builtin_bit_cast(qd_frag,values);
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { output[t][e] *= alpha; }
            output[t] = qd_wmma(vf[t],pf,output[t]);
        }
#else
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            uint16_t values[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if constexpr (KV_Q8_0) {
                    const int key = keys[j];
                    if (key >= 0 && key < nk) {
                        const block_q8_0 * blk = (const block_q8_0 *) (v + key*v1 + kvh*v2) + w;
                        values[j] = __builtin_bit_cast(uint16_t, (_Float16) (__half2float(blk->d) * (float) blk->qs[16*t + r]));
                    } else {
                        values[j] = 0;
                    }
                } else {
                    values[j] = v_stage[j][32*w+16*t+r];
                }
            }
            const qd_half16 vf = __builtin_bit_cast(qd_half16,values);
#pragma unroll
            for (int e = 0; e < 8; ++e) { output[t][e] *= alpha; }
            output[t] = qd_wmma(vf,pf,output[t]);
        }
#endif
        __syncthreads();
    }
    if (r < gqa) {
        float * dst = partial + ((query*nh+kvh*gqa+r)*splits+split)*258;
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(RDNA4)
                dst[32*w+16*t+8*hi+e] = output[t][e];
#else
                dst[32*w+16*t+2*e+hi] = output[t][e];
#endif
            }
        if (w == 0 && hi == 0) { dst[256] = maximum; dst[257] = normalizer; }
    }
}
#endif

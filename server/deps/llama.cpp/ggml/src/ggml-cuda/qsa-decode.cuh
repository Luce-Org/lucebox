#pragma once
#include "qsa-decode-wmma.cuh"

#if defined(__gfx1151__) || defined(RDNA4) || !defined(__HIP_DEVICE_COMPILE__)
static __global__ __launch_bounds__(256) void qsa_decode_merge(
        const float * partial, float * out, int splits) {
    const int row = blockIdx.x, d = threadIdx.x;
    const float * src = partial + row*splits*258;
    if (splits <= 64) {
        __shared__ float factor_s[64];
        __shared__ float max_s;
        __shared__ float sum_s;
        if (d < 32) {
            float m = -INFINITY;
            for (int s = d; s < splits; s += 32) {
                m = fmaxf(m, src[s*258 + 256]);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                m = fmaxf(m, __shfl_xor(m, off, 32));
            }
            if (d == 0) max_s = m;
        }
        __syncthreads();
        if (d < splits) {
            const float count = src[d*258 + 257];
            factor_s[d] = count > 0.0f ? expf(src[d*258 + 256] - max_s) : 0.0f;
        }
        __syncthreads();
        if (d == 0) {
            float sum = 0.0f;
            for (int s = 0; s < splits; ++s) {
                sum += src[s*258 + 257] * factor_s[s];
            }
            sum_s = sum;
        }
        __syncthreads();
        float value = 0.0f;
#pragma unroll 4
        for (int s = 0; s < splits; ++s) {
            value += src[s*258 + d] * factor_s[s];
        }
        const float sum = sum_s;
        out[row*256 + d] = sum > 0.0f ? value/sum : 0.0f;
        return;
    }
    float maximum = -INFINITY;
    for (int s = 0; s < splits; ++s) { maximum = fmaxf(maximum, src[s*258 + 256]); }
    float sum = 0.0f, value = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float count = src[s*258 + 257];
        const float factor = count > 0.0f ? expf(src[s*258 + 256] - maximum) : 0.0f;
        value += src[s*258 + d]*factor;
        sum += count*factor;
    }
    out[row*256 + d] = sum > 0.0f ? value/sum : 0.0f;
}
#endif

bool ggml_cuda_flash_attn_ext_qsa_decode_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc) && !GGML_CUDA_CC_IS_RDNA4(cc)) { return false; }
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * ids = dst->src[5];
    if (!q || !k || !v || !ids || dst->src[4] || dst->src[6] || dst->src[7]) { return false; }
    float bias, cap;
    memcpy(&bias, (const char *) dst->op_params + 4, 4);
    memcpy(&cap, (const char *) dst->op_params + 8, 4);
    const int64_t gqa = k->ne[2] > 0 && q->ne[2] % k->ne[2] == 0 ? q->ne[2] / k->ne[2] : 0;
    const bool kv_f16 = k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && k->nb[0] == 2 && v->nb[0] == 2 &&
        k->nb[1] % 16 == 0 && k->nb[2] % 16 == 0 && uintptr_t(k->data) % 16 == 0;
    const bool kv_q8 = k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 &&
        k->nb[0] == sizeof(block_q8_0) && v->nb[0] == sizeof(block_q8_0);
    if (bias != 0.0f || cap != 0.0f || q->type != GGML_TYPE_F32 || (!kv_f16 && !kv_q8) ||
        dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        q->ne[0] != 256 || k->ne[0] != 256 || v->ne[0] != 256 || q->ne[1] < 1 || q->ne[1] > 127 ||
        k->ne[1] < 1 || k->ne[1] > 262144 || v->ne[1] != k->ne[1] ||
        k->ne[2] < 1 || gqa < 1 || gqa > 16 || v->ne[2] != k->ne[2] ||
        q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
        q->nb[0] != 4 || ids->nb[0] != 4 ||
        ids->ne[0] < 1 || ids->ne[0] > 2560 || ids->ne[1] < q->ne[1] || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        !ggml_is_contiguous(dst)) { return false; }
    return !m || (m->type == GGML_TYPE_F16 && m->nb[0] == 2 && m->ne[0] >= k->ne[1] &&
                  m->ne[1] >= q->ne[1] && m->ne[2] == 1 && m->ne[3] == 1);
}

// The WMMA kernel takes one KV head's query heads (up to 16; qwen4exp uses 8 or 12) per block.
void ggml_cuda_flash_attn_ext_qsa_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(RDNA4)
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
#else
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * ids = dst->src[5];
    const int ns = ids->ne[0], nq = q->ne[1], nh = q->ne[2], gqa = (int) (q->ne[2] / k->ne[2]);
    const int splits = (ns + 63)/64;
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));
    ggml_cuda_pool_alloc<float> partial(ctx.pool(), size_t(nq)*nh*splits*258);
    if (k->type == GGML_TYPE_Q8_0) {
        qsa_decode_wmma_partial<true><<<dim3(k->ne[2], nq, splits), 256, 0, ctx.stream()>>>(
            (const char *) q->data, (const char *) k->data, (const char *) v->data,
            m ? (const char *) m->data : nullptr, (const char *) ids->data,
            q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, ids->nb[1],
            k->ne[1], ns, nh, gqa, splits, scale, partial.get());
    } else {
        qsa_decode_wmma_partial<false><<<dim3(k->ne[2], nq, splits), 256, 0, ctx.stream()>>>(
            (const char *) q->data, (const char *) k->data, (const char *) v->data,
            m ? (const char *) m->data : nullptr, (const char *) ids->data,
            q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, ids->nb[1],
            k->ne[1], ns, nh, gqa, splits, scale, partial.get());
    }
    qsa_decode_merge<<<nq*nh, 256, 0, ctx.stream()>>>(partial.get(), (float *) dst->data, splits);
    CUDA_CHECK(cudaGetLastError());
#endif
}

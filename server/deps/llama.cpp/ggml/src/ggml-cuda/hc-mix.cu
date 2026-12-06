#include "hc-mix.cuh"
#include "mmb.cuh"
#include "qwen4exp-common.cuh"
#include <cstdlib>

// mixed[e,t] = scale * ( ((xn*sig)[0] + (xn*sig)[1]) + ... ) + bias, streams summed in order 0..hc-1
static __global__ void hc_mix_reduce_f32(
        const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ dst,
        const int64_t n_embd, const int64_t n_tokens, const int hc, const float scale, const float bias) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= n_embd * n_tokens) {
        return;
    }

    const int64_t t = index / n_embd;
    const int64_t e = index - t * n_embd;
    const int64_t hc_dim = n_embd * hc;
    const int64_t base = t * hc_dim + e;

    float acc = q4x_mul_rn(xn[base], q4x_sigmoid(gate[base]));
    for (int c = 1; c < hc; ++c) {
        const int64_t i = base + int64_t(c) * n_embd;
        acc = q4x_add_rn(acc, q4x_mul_rn(xn[i], q4x_sigmoid(gate[i])));
    }

    dst[index] = scale * acc + bias;
}

template <bool WRITE_Q8>
static __global__ void hc_mix_reduce_f32_hc4_1w(
        const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ dst,
        const int64_t n_embd, const int64_t n_tokens, const float scale, const float bias,
        block_q8_1 * __restrict__ q8 = nullptr) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t count = n_embd * n_tokens;
    if (index >= count) {
        return;
    }
    const int64_t token = index / n_embd;
    const int64_t embd = index - token * n_embd;
    const int64_t base = token * (4 * n_embd) + embd;

    const float x0 = xn[base];
    const float g0 = gate[base];
    const float x1 = xn[base + n_embd];
    const float g1 = gate[base + n_embd];
    const float x2 = xn[base + 2 * n_embd];
    const float g2 = gate[base + 2 * n_embd];
    const float x3 = xn[base + 3 * n_embd];
    const float g3 = gate[base + 3 * n_embd];

    float sum = q4x_mul_rn(x0, q4x_sigmoid(g0));
    sum = q4x_add_rn(sum, q4x_mul_rn(x1, q4x_sigmoid(g1)));
    sum = q4x_add_rn(sum, q4x_mul_rn(x2, q4x_sigmoid(g2)));
    sum = q4x_add_rn(sum, q4x_mul_rn(x3, q4x_sigmoid(g3)));
    const float v = scale * sum + bias;
    dst[index] = v;

    if constexpr (WRITE_Q8) {
        const int lane = threadIdx.x & 31;
        float amax = fabsf(v);
        float bsum = v;
        amax = warp_reduce_max<QK8_1>(amax);
        bsum = warp_reduce_sum<QK8_1>(bsum);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
        q8[index / QK8_1].qs[lane] = q;
        if (lane == 0) {
            q8[index / QK8_1].ds = make_half2(d, bsum);
        }
    }
}

// q8: dst's q8_1 form too, as MMVQ's quantize_q8_1 would write it (warp 0's 32 consecutive outputs are one block).
static __global__ void hc_mix_reduce_f32_hc4_parallel(
        const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ dst,
        const int64_t n_embd, const int64_t n_tokens, const float scale, const float bias,
        block_q8_1 * __restrict__ q8 = nullptr) {
    const int lane = threadIdx.x % 32;
    const int stream = threadIdx.x / 32;
    const int64_t index = int64_t(blockIdx.x) * 32 + lane;
    const int64_t count = n_embd * n_tokens;
    __shared__ float products[4][32];
    float value = 0.0f;
    if (index < count) {
        const int64_t token = index / n_embd;
        const int64_t embd = index - token * n_embd;
        const int64_t offset = token * (4 * n_embd) + stream * n_embd + embd;
        value = q4x_mul_rn(xn[offset], q4x_sigmoid(gate[offset]));
    }
    products[stream][lane] = value;
    __syncthreads();
    if (stream == 0 && index < count) {
        float sum = products[0][lane];
        sum = q4x_add_rn(sum, products[1][lane]);
        sum = q4x_add_rn(sum, products[2][lane]);
        sum = q4x_add_rn(sum, products[3][lane]);
        const float v = scale * sum + bias;
        dst[index] = v;
        if (q8 != nullptr) {
            float amax = fabsf(v);
            float bsum = v;
            amax = warp_reduce_max<QK8_1>(amax);
            bsum = warp_reduce_sum<QK8_1>(bsum);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
            q8[index / QK8_1].qs[index % QK8_1] = q;
            if (lane == 0) {
                q8[index / QK8_1].ds = make_half2(d, bsum);
            }
        }
    }
}

static __global__ void hc_mix_reduce_f32_hc4_vec4(
        const float4 * __restrict__ xn4, const float4 * __restrict__ gate4, float4 * __restrict__ dst4,
        const int64_t n_embd4, const int64_t n_tokens, const float scale, const float bias) {
    const int64_t index4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t count4 = n_embd4 * n_tokens;
    if (index4 >= count4) {
        return;
    }
    const int64_t t = index4 / n_embd4;
    const int64_t e4 = index4 - t * n_embd4;
    const int64_t base4 = t * (4 * n_embd4) + e4;

    const float4 x0 = xn4[base4];
    const float4 g0 = gate4[base4];
    const float4 x1 = xn4[base4 + n_embd4];
    const float4 g1 = gate4[base4 + n_embd4];
    const float4 x2 = xn4[base4 + 2 * n_embd4];
    const float4 g2 = gate4[base4 + 2 * n_embd4];
    const float4 x3 = xn4[base4 + 3 * n_embd4];
    const float4 g3 = gate4[base4 + 3 * n_embd4];

    float4 out;
    float a0 = q4x_mul_rn(x0.x, q4x_sigmoid(g0.x));
    a0 = q4x_add_rn(a0, q4x_mul_rn(x1.x, q4x_sigmoid(g1.x)));
    a0 = q4x_add_rn(a0, q4x_mul_rn(x2.x, q4x_sigmoid(g2.x)));
    a0 = q4x_add_rn(a0, q4x_mul_rn(x3.x, q4x_sigmoid(g3.x)));
    out.x = scale * a0 + bias;

    float a1 = q4x_mul_rn(x0.y, q4x_sigmoid(g0.y));
    a1 = q4x_add_rn(a1, q4x_mul_rn(x1.y, q4x_sigmoid(g1.y)));
    a1 = q4x_add_rn(a1, q4x_mul_rn(x2.y, q4x_sigmoid(g2.y)));
    a1 = q4x_add_rn(a1, q4x_mul_rn(x3.y, q4x_sigmoid(g3.y)));
    out.y = scale * a1 + bias;

    float a2 = q4x_mul_rn(x0.z, q4x_sigmoid(g0.z));
    a2 = q4x_add_rn(a2, q4x_mul_rn(x1.z, q4x_sigmoid(g1.z)));
    a2 = q4x_add_rn(a2, q4x_mul_rn(x2.z, q4x_sigmoid(g2.z)));
    a2 = q4x_add_rn(a2, q4x_mul_rn(x3.z, q4x_sigmoid(g3.z)));
    out.z = scale * a2 + bias;

    float a3 = q4x_mul_rn(x0.w, q4x_sigmoid(g0.w));
    a3 = q4x_add_rn(a3, q4x_mul_rn(x1.w, q4x_sigmoid(g1.w)));
    a3 = q4x_add_rn(a3, q4x_mul_rn(x2.w, q4x_sigmoid(g2.w)));
    a3 = q4x_add_rn(a3, q4x_mul_rn(x3.w, q4x_sigmoid(g3.w)));
    out.w = scale * a3 + bias;

    dst4[index4] = out;
}

// same reduction as hc_mix_reduce_f32, reading BF16 copies of xn and gate
static __global__ void hc_mix_reduce_bf16(
        const uint16_t * __restrict__ xn, const uint16_t * __restrict__ gate, float * __restrict__ dst,
        const int64_t n_embd, const int64_t n_tokens, const int hc, const float scale, const float bias) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= n_embd * n_tokens) return;
    const int64_t t = index / n_embd, e = index - t * n_embd, base = t * (int64_t) n_embd * hc + e;
    float acc = q4x_mul_rn(q4x_bf2f(xn[base]), q4x_sigmoid(q4x_bf2f(gate[base])));
    for (int c = 1; c < hc; ++c) { const int64_t i = base + int64_t(c) * n_embd; acc = q4x_add_rn(acc, q4x_mul_rn(q4x_bf2f(xn[i]), q4x_sigmoid(q4x_bf2f(gate[i])))); }
    dst[index] = scale * acc + bias;
}

static bool hc_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t av = (uintptr_t) a->data;
    const uintptr_t bv = (uintptr_t) b->data;
    return av <= bv ? bv-av < ggml_nbytes(a) : av-bv < ggml_nbytes(b);
}

bool ggml_cuda_hc_mix_reduce_q8_ok(const ggml_cuda_hc_mix_args & args) {
    const int64_t n_embd = args.dst->ne[0];
    return args.hc == 4 && ggml_nrows(args.dst) <= 32 && n_embd % MATRIX_ROW_PADDING == 0 &&
           !ggml_cuda_mmb_cache_lookup(args.xn) && !hc_ranges_overlap(args.dst, args.xn) &&
           !hc_ranges_overlap(args.dst, args.gate);
}

void ggml_cuda_op_hc_mix_reduce(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_args & args) {
    const ggml_tensor * xn   = args.xn;
    const ggml_tensor * gate = args.gate;
    ggml_tensor *       dst  = args.dst;

    GGML_ASSERT(xn->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(xn) && ggml_is_contiguous(gate) && ggml_is_contiguous(dst));
    GGML_ASSERT(args.hc > 0);

    const int64_t n_embd   = dst->ne[0];
    const int64_t n_tokens = ggml_nrows(dst);
    GGML_ASSERT(xn->ne[0] == n_embd * args.hc && ggml_nrows(xn) == n_tokens);
    GGML_ASSERT(ggml_are_same_shape(xn, gate));

    const bool stage = hc_ranges_overlap(dst, xn) || hc_ranges_overlap(dst, gate);

    ggml_cuda_pool_alloc<float> staged(ctx.pool());
    float * out = stage ? staged.alloc(n_embd * n_tokens) : (float *) dst->data;

    const int64_t n_items = n_embd * n_tokens;
    const uint16_t * xn16 = ggml_cuda_mmb_cache_lookup(xn);
    const uint16_t * g16  = ggml_cuda_mmb_cache_lookup(gate);
    if (xn16 && g16) {
        const int threads = 256; const int blocks = (int) ((n_items + threads - 1) / threads);
        hc_mix_reduce_bf16<<<blocks, threads, 0, ctx.stream()>>>(xn16, g16, out, n_embd, n_tokens, args.hc, args.scale, args.bias);
    } else if (args.hc == 4 && n_tokens <= 2) {
        const int threads = 32;
        const int blocks = (int) ((n_items + threads - 1) / threads);
        if (args.q8 != nullptr) {
            hc_mix_reduce_f32_hc4_1w<true><<<blocks, threads, 0, ctx.stream()>>>(
                (const float *) xn->data, (const float *) gate->data, out, n_embd, n_tokens, args.scale, args.bias,
                (block_q8_1 *) args.q8);
        } else {
            hc_mix_reduce_f32_hc4_1w<false><<<blocks, threads, 0, ctx.stream()>>>(
                (const float *) xn->data, (const float *) gate->data, out, n_embd, n_tokens, args.scale, args.bias,
                nullptr);
        }
    } else if (args.hc == 4 && n_tokens <= 32) {
        const int blocks = (int) ((n_items + 31) / 32);
        hc_mix_reduce_f32_hc4_parallel<<<blocks, 128, 0, ctx.stream()>>>(
            (const float *) xn->data, (const float *) gate->data, out, n_embd, n_tokens, args.scale, args.bias,
            (block_q8_1 *) args.q8);
    } else if (args.hc == 4 && (n_embd % 4) == 0 &&
               ((((uintptr_t) xn->data | (uintptr_t) gate->data | (uintptr_t) out) & 15) == 0)) {
        GGML_ASSERT(args.q8 == nullptr && "the q8 form is written by the hc4 kernel only");
        const int64_t n_embd4 = n_embd / 4;
        const int64_t n_items4 = n_embd4 * n_tokens;
        const int threads = 256;
        const int blocks = (int) ((n_items4 + threads - 1) / threads);
        hc_mix_reduce_f32_hc4_vec4<<<blocks, threads, 0, ctx.stream()>>>(
            (const float4 *) xn->data, (const float4 *) gate->data, (float4 *) out,
            n_embd4, n_tokens, args.scale, args.bias);
    } else {
        GGML_ASSERT(args.q8 == nullptr && "the q8 form is written by the hc4 kernel only");
        const int threads = 256;
        const int blocks = (int) ((n_items + threads - 1) / threads);
        hc_mix_reduce_f32<<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) xn->data, (const float *) gate->data, out, n_embd, n_tokens, args.hc, args.scale, args.bias);
    }
    CUDA_CHECK(cudaGetLastError());

    if (stage) {
        CUDA_CHECK(cudaMemcpyAsync(dst->data, out, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
}

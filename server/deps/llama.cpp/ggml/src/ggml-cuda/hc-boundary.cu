// GGML_OP_HC_BOUNDARY: the hyper-connection boundary of one qwen4exp layer at T <= 8 rows in two launches
// (fusion-design.md §3 K1/K2, variant (ii): F32 activations in LDS, split-K, dequantised Q8_0 weights, FMA).
// Validated against server/test/bench/hc_boundary_kernels.cu (Experiment 1); the kernel bodies are that file's.
//
//   K1 hc_down_kernel<T,KC>: R' = R + 2*sigmoid(inject_prev/HC)*block_out (R' = R without inject_prev), per-stream
//      sum of squares, xs = R'*gamma staged in LDS per KC-column chunk, split-K partial dots of W_down (LR rows) and
//      W_inject (HC rows) against xs -> part[T][NKC][LR+HC], ssg[T][NKC].
//   K2 hc_up_kernel<T,KC>: folds the partials with the per-stream rsqrt, /HC, SiLU -> lo[LR] in LDS; inject_out;
//      W_up dots (8 rows per wave, 128 rows per WG = 32 output columns x HC streams), sigmoid gate, xn*gate,
//      HC-stream ordered sum /HC -> mixed[N] F32 and its Q8_1 image (quantize_q8_1's 32-lane formula).
//
// Geometry from Strata (MIT, src/kernels/cuda/fused_gr.cu, (c) Niko1221) re-derived for wave32 with per-row warp
// reductions so every row's arithmetic is independent of T (width invariance by construction). KC is picked at
// runtime from the device's CU count so K1 has >= 4 workgroups per CU (fusion-design §0); K2's 80 workgroups are
// fixed by the Q8_1 block (32 columns per workgroup).
#include "hc-boundary.cuh"

namespace {

constexpr int N  = 2560, HC = 4, D = N * HC, LR = 320;
constexpr int THREADS = 256, WARPS = THREADS / 32;
constexpr int RPW = 4, RG = LR / (WARPS * RPW), PR = LR + HC;         // 10 row groups, 324 partial rows
constexpr int Q8B = 34;                                               // Q8_0 block: fp16 d + 32 int8
constexpr int UP_COLS = 32, UP_THREADS = 512, UP_WARPS = UP_THREADS / 32, UP_RPW = HC * UP_COLS / UP_WARPS;
constexpr int UP_BLOCKS = N / UP_COLS;                                // 80

struct hcb_args {
    const float *   R;          // [T][D]
    float *         R_out;      // [T][D]
    const float *   inj_prev;   // [T][HC] or null
    const float *   block_out;  // [T][N]  (ignored when inj_prev == null)
    const float *   gamma;      // [D]
    const uint8_t * w_down;     // Q8_0 [LR][D]
    const uint8_t * w_up;       // Q8_0 [D][LR]
    const float *   w_inject;   // F32 [HC][D] or null
    float *         part;       // [T][NKC][PR]
    float *         ssg;        // [T][NKC]
    float *         mixed;      // [T][N]
    block_q8_1 *    mixed_q8;   // [T][N/32]
    float *         inject_out; // [T][HC] (unused when w_inject == null)
    float           eps;
};

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o, 32);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o, 32));
    return v;
}
__device__ __forceinline__ uint32_t ld16(const uint8_t * p) { return *reinterpret_cast<const uint16_t *>(p); }
__device__ __forceinline__ float q8_scale(const uint8_t * blk) { return __half2float(__ushort_as_half((uint16_t) ld16(blk))); }
__device__ __forceinline__ float4 q8_four(const uint8_t * p, float d) {
    const uint32_t q = ld16(p) | (ld16(p + 2) << 16);
    return make_float4(d * (float) (int8_t) (q & 0xff), d * (float) (int8_t) ((q >> 8) & 0xff),
                       d * (float) (int8_t) ((q >> 16) & 0xff), d * (float) (int8_t) (q >> 24));
}

template <int T, int KC>
__global__ void __launch_bounds__(THREADS) hc_down_kernel(const hcb_args a) {
    static_assert(N % KC == 0 && KC % 128 == 0, "KC must divide N and be a multiple of 128");
    constexpr int NKC = D / KC, CPS = N / KC, SPB = KC / 128;
    __shared__ __align__(16) float xs[T][KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / CPS, col0 = kc * KC;
    const bool inj = rg == RG;
    const bool apply = a.inj_prev != nullptr;

    float ssp[T];
#pragma unroll
    for (int k = 0; k < T; ++k) ssp[k] = 0.0f;
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float gw = apply ? 2.0f * sigmoidf_(a.inj_prev[k * HC + c] / (float) HC) : 0.0f;
        for (int i = t; i < KC / 4; i += THREADS) {
            const int col = col0 + 4 * i;
            float4 r = *reinterpret_cast<const float4 *>(a.R + (size_t) k * D + col);
            if (apply) {
                const float4 b = *reinterpret_cast<const float4 *>(a.block_out + (size_t) k * N + (col - c * N));
                r.x += b.x * gw; r.y += b.y * gw; r.z += b.z * gw; r.w += b.w * gw;
            }
            if (rg == 0) *reinterpret_cast<float4 *>(a.R_out + (size_t) k * D + col) = r;
            const float4 g = *reinterpret_cast<const float4 *>(a.gamma + col);
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            *reinterpret_cast<float4 *>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float v = wsum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        a.ssg[t * NKC + kc] = s;
    }
    const int nrows = inj ? (warp < HC ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const int sub = lane & 7, bl = lane >> 3;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj) {
                w = *reinterpret_cast<const float4 *>(a.w_inject + (size_t) row0 * D + col0 + v);
            } else {
                const uint8_t * blk = a.w_down + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) (kc * (KC / 32) + 4 * s + bl) * Q8B;
                w = q8_four(blk + 2 + 4 * sub, q8_scale(blk));
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4 *>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = wsum(acc[k]);
            if (lane == 0) a.part[((size_t) k * NKC + kc) * PR + prow] = v;
        }
    }
}

template <int T, int KC>
__global__ void __launch_bounds__(UP_THREADS) hc_up_kernel(const hcb_args a) {
    constexpr int NKC = D / KC, CPS = N / KC;
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UP_COLS];
    __shared__ float mx[T][UP_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP_COLS;
    const bool has_inj = a.w_inject != nullptr;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < CPS; ++j) ss += a.ssg[k * NKC + c * CPS + j];
        rsS[k][c] = rsqrtf(ss / (float) N + a.eps);
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += UP_THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || !has_inj)) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < CPS; ++j) p += a.part[((size_t) k * NKC + c * CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + expf(-x));
        } else {
            a.inject_out[k * HC + (r - LR)] = sum;
        }
    }
    __syncthreads();
#pragma unroll 2
    for (int qq = 0; qq < UP_RPW; ++qq) {
        const int r = warp + qq * UP_WARPS;
        const int c = r / UP_COLS, dd = r - c * UP_COLS, i = c * N + d0 + dd;
        const uint8_t * row = a.w_up + (size_t) i * (LR / 32) * Q8B;
        float4 w[3];
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const uint8_t * blk = row + (v >> 5) * Q8B;
                w[s] = q8_four(blk + 2 + (v & 31), q8_scale(blk));
            } else {
                w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const float4 x = *reinterpret_cast<const float4 *>(&lo[k][v]);
                    acc = fmaf(w[s].x, x.x, acc); acc = fmaf(w[s].y, x.y, acc);
                    acc = fmaf(w[s].z, x.z, acc); acc = fmaf(w[s].w, x.w, acc);
                }
            }
            const float dot = wsum(acc);
            if (lane == 0) {
                const float xn = a.R_out[(size_t) k * D + i] * a.gamma[i] * rsS[k][c];
                g[k][c][dd] = xn * sigmoidf_(dot);
            }
        }
    }
    __syncthreads();
    for (int i = t; i < T * UP_COLS; i += UP_THREADS) {
        const int k = i / UP_COLS, col = i - k * UP_COLS;
        float sum = g[k][0][col];
#pragma unroll
        for (int c = 1; c < HC; ++c) sum += g[k][c][col];
        const float m = sum * (1.0f / (float) HC);
        mx[k][col] = m;
        a.mixed[(size_t) k * N + d0 + col] = m;
    }
    __syncthreads();
    if (warp < T) {   // one wave per row: quantize_q8_1's 32-lane block
        const float xi = mx[warp][lane];
        const float amax = wmax(fabsf(xi));
        const float sum = wsum(xi);
        const float d = amax / 127.0f;
        block_q8_1 * y = a.mixed_q8 + (size_t) warp * (N / 32) + blockIdx.x;
        y->qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        if (lane == 0) y->ds = __floats2half2_rn(d, sum);
    }
}

template <int T, int KC>
void launch_tk(const hcb_args & a, cudaStream_t st) {
    constexpr int NKC = D / KC;
    const int rgs = a.w_inject ? RG + 1 : RG;
    hc_down_kernel<T, KC><<<dim3(rgs, NKC), THREADS, 0, st>>>(a);
    hc_up_kernel<T, KC><<<UP_BLOCKS, UP_THREADS, 0, st>>>(a);
}

template <int T>
void launch_t(const hcb_args & a, int kc, cudaStream_t st) {
    if (kc == 640) launch_tk<T, 640>(a, st); else launch_tk<T, 256>(a, st);
}

// K1 chunk width: must divide N (2560) and be a multiple of 128 (4 Q8_0 blocks/step in hc_down_kernel).
// 640 columns gives (RG+1)*16 = 176 workgroups (>= 4 per CU up to 44 CUs, the gfx1151 case);
// 256 columns gives (RG+1)*40 = 440 workgroups (>= 4 per CU/SM up to 110 CUs/SMs).
static int pick_kc(int device) {
    const int nsm = ggml_cuda_info().devices[device].nsm;
    if ((RG + 1) * (D / 640) >= 4 * nsm) return 640;
    static bool warned = false;
    if ((RG + 1) * (D / 256) < 4 * nsm && !warned) {
        warned = true;
        GGML_LOG_WARN("%s: %d CUs: HC boundary K1 runs %d workgroups (< 4 per CU)\n", __func__, nsm, (RG + 1) * (D / 256));
    }
    return 256;
}

}  // namespace

bool ggml_cuda_hc_boundary_shape_ok(int64_t n_embd, int64_t hc, int64_t lr) {
    return n_embd == N && hc == HC && lr == LR;
}

void ggml_cuda_op_hc_boundary(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t n_embd = ggml_get_op_params_i32(dst, 1), hc = ggml_get_op_params_i32(dst, 2);
    const int     T      = ggml_get_op_params_i32(dst, 3);
    const int64_t lr     = ggml_get_op_params_i32(dst, 4);
    GGML_ASSERT(ggml_cuda_hc_boundary_shape_ok(n_embd, hc, lr) && T >= 1 && T <= GGML_HC_BOUNDARY_MAX_T);
    const int kc = pick_kc(ctx.device);
    const int nkc = D / kc;
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) T * nkc * PR);
    ggml_cuda_pool_alloc<float> ssg(ctx.pool(), (size_t) T * nkc);

    char * base = (char *) dst->data;
    hcb_args a{};
    a.R          = (const float *) dst->src[1]->data;
    a.R_out      = (float *) (base + ggml_hc_boundary_part_offset(dst, 0));
    a.inj_prev   = dst->src[0] ? (const float *) dst->src[0]->data : nullptr;
    a.block_out  = dst->src[2] ? (const float *) dst->src[2]->data : nullptr;
    a.gamma      = (const float *) dst->src[3]->data;
    a.w_down     = (const uint8_t *) dst->src[4]->data;
    a.w_up       = (const uint8_t *) dst->src[5]->data;
    a.w_inject   = dst->src[6] ? (const float *) dst->src[6]->data : nullptr;
    a.part       = part.get();
    a.ssg        = ssg.get();
    a.mixed      = (float *) (base + ggml_hc_boundary_part_offset(dst, 1));
    a.inject_out = (float *) (base + ggml_hc_boundary_part_offset(dst, 2));
    a.mixed_q8   = (block_q8_1 *) (base + ggml_hc_boundary_part_offset(dst, 3));
    a.eps        = ggml_get_op_params_f32(dst, 0);

    cudaStream_t st = ctx.stream();
    switch (T) {
        case 1: launch_t<1>(a, kc, st); break;
        case 2: launch_t<2>(a, kc, st); break;
        case 3: launch_t<3>(a, kc, st); break;
        case 4: launch_t<4>(a, kc, st); break;
        case 5: launch_t<5>(a, kc, st); break;
        case 6: launch_t<6>(a, kc, st); break;
        case 7: launch_t<7>(a, kc, st); break;
        case 8: launch_t<8>(a, kc, st); break;
        default: GGML_ABORT("hc_boundary: T out of range");
    }
    CUDA_CHECK(cudaGetLastError());
}

#include <atomic>
#include <mutex>
#include "convert.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "rope.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>

struct rope_corr_dims {
    float v[2];
};


struct mrope_sections {
    int v[4];
};

// FP64 angle computation: avoids the FP32 "precision wall"
// (RoPE base must be < 1/eps_mach ~ 8.4e6, see arXiv:2602.10959).
// Empirically required for Qwen3.5 (freq_base=1e7).
//
// Returns the UNREDUCED angle  theta = (pos * theta_scale^exp_int)  in double.
// The mod-2pi reduction is deferred to rope_yarn(), right before cosf/sinf, so
// it happens AFTER all downstream angle scaling (freq_scale, freq_factor,
// ext_factor). Reducing here does NOT commute with that scaling and corrupts
// every config with freq_scale != 1.0 or freq_factor != 1.0 (freq_factor is
// applied by the callers as theta_base/freq_factor before rope_yarn()).
static __device__ __forceinline__ double rope_theta_fp64(int32_t p, float theta_scale, int exp_int) {
    // Dim 0: theta_scale^0 == 1 exactly.
    if (exp_int == 0) {
        return (double)p;
    }
    // Binary exponentiation instead of pow(): the libcall dominated the whole
    // rope kernel on RDNA4 (692 us vs 76 us per launch at n_tokens=512). Seven
    // double multiplies keep the large-freq_base precision (the entire point
    // of the fp64 path) to within 1 ulp of pow().
    if (exp_int < 0) {
        // `e >>= 1` on a negative int is an arithmetic shift and never
        // reaches 0, so the loop below would hang the GPU. No current caller
        // passes a negative exponent, but pow() was total over the domain and
        // this helper takes a plain int, so stay total too.
        return (double)p * pow((double)theta_scale, (double)exp_int);
    }
    double base = (double)theta_scale;
    double r    = 1.0;
    int    e    = exp_int;
    while (e) {
        if (e & 1) { r *= base; }
        base *= base;
        e >>= 1;
    }
    return (double)p * r;
}

static __device__ float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
template<bool forward>
static __device__ void rope_yarn(
        const double theta_extrap, const float freq_scale, const rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    double theta_interp = (double)freq_scale * theta_extrap;
    double theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    // FP64 mod-2pi reduction, deferred to here (see rope_theta_fp64) so it runs
    // AFTER all angle scaling and stays equivalence-preserving. Kept in double
    // to preserve the large-freq_base precision benefit before the trig calls.
    const double TAU = 6.2831853071795864769;
    theta -= TAU * floor(theta * (1.0 / TAU));
    cos_theta = cosf((float)theta) * mscale;
    sin_theta = sinf((float)theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_norm(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride,
                                 const int            rot_offset) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 + i1 * s01 + i2 * s02 + i3 * s03;
    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0;
        idst += row_indices[i2] * set_rows_stride;
    }

    const auto & store_coaelsced = [&](float x0, float x1) {
        if constexpr (std::is_same_v<float, D>) {
            float2 v = make_float2(x0, x1);
            ggml_cuda_memcpy_1<8>(dst + idst, &v);
        } else if constexpr (std::is_same_v<half, D>) {
            half2 v = make_half2(x0, x1);
            ggml_cuda_memcpy_1<4>(dst + idst, &v);
        }
    };
    // rot_offset is 0 for the standard head rotation and ne00 - n_dims for
    // GGML_ROPE_TYPE_TAIL; j0 is the element's index inside the rotated span,
    // so a tail element sees exactly the angle it would see in an extracted
    // n_dims-wide tail tensor.
    if (i0 < rot_offset || i0 >= rot_offset + n_dims) {
        store_coaelsced(x[ix + 0], x[ix + 1]);
        return;
    }
    const int j0 = i0 - rot_offset;

    const double theta_base = rope_theta_fp64(pos[i2], theta_scale, j0/2);

    const float freq_factor = has_ff ? freq_factors[j0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, j0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + 1];

    store_coaelsced(x0 * cos_theta - x1 * sin_theta, x0 * sin_theta + x1 * cos_theta);
}

// A forward NORMAL (optionally TAIL) rope without frequency factors, as the
// fused rope kernels below run it: its launch parameters, read from the ROPE
// node the way ggml_cuda_op_rope reads them, and one rotated pair with
// rope_norm's arithmetic.
struct rope_norm_fwd {
    int n_dims;
    int rot_offset;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float theta_scale;
    rope_corr_dims corr_dims;
};

static rope_norm_fwd rope_norm_fwd_of(const ggml_tensor * rope, const int ncols) {
    const int32_t * op = (const int32_t *) rope->op_params;
    float freq_base, beta_fast, beta_slow;
    rope_norm_fwd r;
    r.n_dims = op[1];
    const int n_ctx_orig = op[4];
    memcpy(&freq_base,     op +  5, sizeof(float));
    memcpy(&r.freq_scale,  op +  6, sizeof(float));
    memcpy(&r.ext_factor,  op +  7, sizeof(float));
    memcpy(&r.attn_factor, op +  8, sizeof(float));
    memcpy(&beta_fast,     op +  9, sizeof(float));
    memcpy(&beta_slow,     op + 10, sizeof(float));
    r.rot_offset = (op[2] & GGML_ROPE_TYPE_TAIL) ? ncols - r.n_dims : 0;
    ggml_rope_yarn_corr_dims(r.n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, r.corr_dims.v);
    r.theta_scale = powf(freq_base, -2.0f / r.n_dims);
    return r;
}

static __device__ __forceinline__ void rope_norm_fwd_pair(
        const rope_norm_fwd & r, const int32_t p, const int i0, const float x0, const float x1,
        float & o0, float & o1) {
    if (i0 < r.rot_offset || i0 >= r.rot_offset + r.n_dims) {
        o0 = x0;
        o1 = x1;
        return;
    }
    const int j0 = i0 - r.rot_offset;
    const double theta_base = rope_theta_fp64(p, r.theta_scale, j0/2);
    float cos_theta;
    float sin_theta;
    rope_yarn<true>(theta_base/1.0f, r.freq_scale, r.corr_dims, j0, r.ext_factor, r.attn_factor, cos_theta, sin_theta);
    o0 = x0 * cos_theta - x1 * sin_theta;
    o1 = x0 * sin_theta + x1 * cos_theta;
}

// RMS_NORM * w, then a NORMAL (optionally TAIL) forward ROPE, then the F32 ->
// F16 copy of the result, one row per block: rms_norm_f32<block_size, mul>'s
// arithmetic, rope_norm's per pair (no frequency factors) and the cast's
// rounding, so the F32 rope output and its F16 copy are bit-identical to the
// three launches they replace. Rows are [ncols] with positions pos[row / ne01].
template <int block_size>
static __global__ void rms_norm_rope_f16_kernel(
        const float * __restrict__ x, const int64_t x_stride,
        const float * __restrict__ w,
        float * __restrict__ rope_dst, half * __restrict__ dst_f16,
        const int ncols, const float eps, const int ne01,
        const int32_t * __restrict__ pos, const rope_norm_fwd r) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    x += (int64_t) row * x_stride;
    rope_dst += (int64_t) row * ncols;
    dst_f16 += (int64_t) row * ncols;

    extern __shared__ float s_normed[];
    __shared__ float s_sum[32];

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);
    for (int col = tid; col < ncols; col += block_size) {
        s_normed[col] = scale * x[col] * w[col];
    }
    __syncthreads();

    const int i2 = row / ne01;
    for (int p = tid; p < ncols / 2; p += block_size) {
        const int i0 = 2 * p;
        float o0;
        float o1;
        rope_norm_fwd_pair(r, pos[i2], i0, s_normed[i0 + 0], s_normed[i0 + 1], o0, o1);
        rope_dst[i0 + 0] = o0;
        rope_dst[i0 + 1] = o1;
        dst_f16[i0 + 0] = __float2half(o0);
        dst_f16[i0 + 1] = __float2half(o1);
    }
}

// A forward NORMAL/TAIL rope (rope_norm's arithmetic, no frequency factors)
// that also writes its output's q8_1 form in the layout MMVQ quantizes a
// grouped view [G = D * heads_per_group, T, n_groups] of it to: element
// (d, head, t) -> row (head / hpg) * T + t, column (head % hpg) * D + d. A
// half-warp holds one 32-wide block (two values per thread); amax and the
// sum follow quantize_q8_1's 32-lane butterfly exactly.
static __global__ void rope_norm_q8_kernel(
        const float * __restrict__ x, float * __restrict__ dst, const int D, const int H, const int T,
        const int64_t s01, const int64_t s02,
        const int32_t * __restrict__ pos, const rope_norm_fwd r,
        block_q8_1 * __restrict__ q8, const int hpg) {
    const int row = (int) blockIdx.x;            // head + H * token
    const int p = (int) (blockIdx.y * blockDim.x + threadIdx.x);
    const int i0 = 2 * p;
    if (i0 >= D) return;                          // whole half-warps: D % 32 == 0
    const int head = row % H;
    const int t = row / H;
    const float x0 = x[(int64_t) head * s01 + (int64_t) t * s02 + i0 + 0];
    const float x1 = x[(int64_t) head * s01 + (int64_t) t * s02 + i0 + 1];
    float o0;
    float o1;
    rope_norm_fwd_pair(r, pos[t], i0, x0, x1, o0, o1);
    dst[(int64_t) row * D + i0 + 0] = o0;
    dst[(int64_t) row * D + i0 + 1] = o1;

    // quantize_q8_1: lane v of the block holds element v; here thread v/2.
    float amax = fmaxf(fabsf(o0), fabsf(o1));
    float v0 = o0;
    float v1 = o1;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off, 16));
        v0 += __shfl_xor_sync(0xffffffff, v0, off, 16);
        v1 += __shfl_xor_sync(0xffffffff, v1, off, 16);
    }
    const float sum = v0 + v1;
    const float  d = amax / 127.0f;
    const int8_t q0 = amax == 0.0f ? 0 : roundf(o0 / d);
    const int8_t q1 = amax == 0.0f ? 0 : roundf(o1 / d);
    const int G = D * hpg;
    const int g = head / hpg;
    const int64_t col = (int64_t) (head % hpg) * D + i0;
    const int64_t qi = ((int64_t) g * T + t) * G + col;
    block_q8_1 * yb = q8 + qi / QK8_1;
    yb->qs[qi % QK8_1 + 0] = q0;
    yb->qs[qi % QK8_1 + 1] = q1;
    if (qi % QK8_1 == 0) {
        yb->ds = make_half2(d, sum);
    }
}

void ggml_cuda_rope_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * rope, void * q8, int hpg) {
    const ggml_tensor * x = rope->src[0];
    const int D = (int) x->ne[0];
    const int H = (int) x->ne[1];
    const int T = (int) x->ne[2];
    const dim3 grid(H * T, (D / 2 + 255) / 256, 1);
    rope_norm_q8_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) x->data, (float *) rope->data, D, H, T,
        x->nb[1] / sizeof(float), x->nb[2] / sizeof(float),
        (const int32_t *) rope->src[1]->data, rope_norm_fwd_of(rope, D),
        (block_q8_1 *) q8, hpg);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_rms_norm_rope_f16_supported(int ncols) {
#if defined(GGML_USE_HIP)
    return ncols % 2 == 0 && (size_t) ncols * sizeof(float) <= 32u * 1024u;
#else
    // Bit-exact on HIP only: nvcc builds with fast math and contracts the
    // rotation's products differently here than in rope_norm, so CUDA keeps
    // the three launches.
    GGML_UNUSED(ncols);
    return false;
#endif
}

void ggml_cuda_rms_norm_rope_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * norm,
                                 const ggml_tensor * mul, const ggml_tensor * rope, const ggml_tensor * cpy) {
    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));
    const int ncols = (int) x->ne[0];
    const int nrows = (int) ggml_nrows(x);
    const ggml_tensor * rope_src = rope->src[0];
    const int ne01 = (int) rope_src->ne[1];

    const rope_norm_fwd r = rope_norm_fwd_of(rope, ncols);

    const size_t shmem = (size_t) ncols * sizeof(float);
    const int64_t x_stride = x->nb[1] / sizeof(float);
    if (ncols < 1024) {
        rms_norm_rope_f16_kernel<256><<<nrows, 256, shmem, ctx.stream()>>>(
            (const float *) x->data, x_stride, (const float *) w->data,
            (float *) rope->data, (half *) cpy->data, ncols, eps, ne01,
            (const int32_t *) rope->src[1]->data, r);
    } else {
        rms_norm_rope_f16_kernel<1024><<<nrows, 1024, shmem, ctx.stream()>>>(
            (const float *) x->data, x_stride, (const float *) w->data,
            (float *) rope->data, (half *) cpy->data, ncols, eps, ne01,
            (const int32_t *) rope->src[1]->data, r);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_neox(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    if (i0 >= n_dims) {
        dst[idst + i0 / 2 + 0] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 0]);
        dst[idst + i0 / 2 + 1] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 1]);

        return;
    }

    const double theta_base = rope_theta_fp64(pos[i2], theta_scale, i0/2);

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + n_dims/2];

    dst[idst + 0]          = ggml_cuda_cast<D>(x0 * cos_theta - x1 * sin_theta);
    dst[idst + n_dims / 2] = ggml_cuda_cast<D>(x0 * sin_theta + x1 * cos_theta);
}

// cos/sin of pair i0 at token i2, shared by rope_multi and rope_multi_heads so both run the same angle code.
template <bool forward, bool has_ff>
static __device__ __forceinline__ void rope_multi_cs(const int i0, const int32_t * pos, const uint32_t i2, const int ne02,
        const float freq_scale, const float ext_factor, const float attn_factor, const rope_corr_dims corr_dims,
        const float theta_scale, const float * freq_factors, const mrope_sections sections, const bool is_imrope,
        float & cos_theta, float & sin_theta) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w = sections.v[1] + sections.v[0];
    const int sector = (i0 / 2) % sect_dims;

    double theta_base = 0.0;
    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {         // h
            theta_base = rope_theta_fp64(pos[i2 + ne02 * 1], theta_scale, i0/2);
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {  // w
            theta_base = rope_theta_fp64(pos[i2 + ne02 * 2], theta_scale, i0/2);
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {  // t
            theta_base = rope_theta_fp64(pos[i2], theta_scale, i0/2);
        } else {
            theta_base = rope_theta_fp64(pos[i2 + ne02 * 3], theta_scale, i0/2);
        }
    } else {
        if (sector < sections.v[0]) {
            theta_base = rope_theta_fp64(pos[i2], theta_scale, i0/2);
        } else if (sector >= sections.v[0] && sector < sec_w) {
            theta_base = rope_theta_fp64(pos[i2 + ne02 * 1], theta_scale, i0/2);
        } else if (sector >= sec_w && sector < sec_w + sections.v[2]) {
            theta_base = rope_theta_fp64(pos[i2 + ne02 * 2], theta_scale, i0/2);
        } else if (sector >= sec_w + sections.v[2]) {
            theta_base = rope_theta_fp64(pos[i2 + ne02 * 3], theta_scale, i0/2);
        }
    }

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);
}

template <bool forward, bool has_ff, typename T>
static __global__ void rope_multi(const T *            x,
                                  T *                  dst,
                                  const int            ne00,
                                  const int            ne01,
                                  const int            ne02,
                                  const int            s01,
                                  const int            s02,
                                  const int            s03,
                                  const int            s1,
                                  const int            s2,
                                  const int            s3,
                                  const int            n_dims,
                                  const int32_t *      pos,
                                  const float          freq_scale,
                                  const float          ext_factor,
                                  const float          attn_factor,
                                  const rope_corr_dims corr_dims,
                                  const float          theta_scale,
                                  const float *        freq_factors,
                                  const mrope_sections sections,
                                  const bool           is_imrope) {
    const int i0 = 2 * (blockDim.y * blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    if (i0 >= n_dims) {
        dst[idst + i0/2 + 0] = x[ix + i0/2 + 0];
        dst[idst + i0/2 + 1] = x[ix + i0/2 + 1];

        return;
    }

    float cos_theta;
    float sin_theta;
    rope_multi_cs<forward, has_ff>(i0, pos, i2, ne02, freq_scale, ext_factor, attn_factor, corr_dims,
        theta_scale, freq_factors, sections, is_imrope, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + n_dims/2];

    dst[idst + 0]        = x0*cos_theta - x1*sin_theta;
    dst[idst + n_dims/2] = x0*sin_theta + x1*cos_theta;
}

// rope_multi with one block per (token, sample) and one thread per rotation pair: the angle is computed once and
// applied to every head (rope_multi recomputes it per head in one 256-thread block per row, half of them idle).
// dst strides are free, so a following PERMUTE + CONT is written directly. Same per-element math.
// use_tab: cos/sin come from the per-forward table (rope_multi_table) instead of the FP64 angle code.
template <bool forward, bool has_ff, bool use_tab, typename T>
static __global__ void rope_multi_heads(const T * x, T * dst, const int ne00, const int ne01, const int ne02,
        const int s01, const int s02, const int s03, const int s1, const int s2, const int s3, const int n_dims,
        const int32_t * pos, const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale, const float * freq_factors,
        const mrope_sections sections, const bool is_imrope, const float2 * tab) {
    const uint32_t i2 = blockIdx.x, i3 = blockIdx.y;
    for (int j = threadIdx.x; j < ne00 / 2; j += blockDim.x) {
        const int i0 = 2 * j;
        if (i0 >= n_dims) {
            for (int i1 = threadIdx.y; i1 < ne01; i1 += blockDim.y) {
                const int idst = i1 * s1 + i2 * s2 + i3 * s3, ix = i1 * s01 + i2 * s02 + i3 * s03;
                dst[idst + i0 + 0] = x[ix + i0 + 0];
                dst[idst + i0 + 1] = x[ix + i0 + 1];
            }
            continue;
        }
        float cos_theta;
        float sin_theta;
        if constexpr (use_tab) {
            const float2 cs = tab[i2 * (n_dims / 2) + i0 / 2];
            cos_theta = cs.x;
            sin_theta = cs.y;
        } else {
            rope_multi_cs<forward, has_ff>(i0, pos, i2, ne02, freq_scale, ext_factor, attn_factor, corr_dims,
                theta_scale, freq_factors, sections, is_imrope, cos_theta, sin_theta);
        }
        for (int i1 = threadIdx.y; i1 < ne01; i1 += blockDim.y) {
            const int idst = i0 / 2 + i1 * s1 + i2 * s2 + i3 * s3, ix = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;
            const float x0 = x[ix + 0];
            const float x1 = x[ix + n_dims/2];

            // Explicit form of the contraction the compiler picks for rope_multi's two lines (bit-identical).
            dst[idst + 0]        = fmaf(x0, cos_theta, -__fmul_rn(x1, sin_theta));
            dst[idst + n_dims/2] = fmaf(x1, cos_theta, __fmul_rn(x0, sin_theta));
        }
    }
}

// RMS_NORM -> MUL -> ROPE (multi-section, per-token path) in one launch: one 256-thread block per token loops over
// the heads; each head row is reduced with rms_norm_f32<256, true>'s thread mapping and block_reduce (one column per
// thread, same partial-sum form, same tree), scaled as (scale * x) * gamma into LDS, then rotated with the exact
// expressions of rope_multi_heads. The norm input is read once through its own strides (the strided [q | gate]
// projection view), so the separate norm kernel's write + read of the normalised rows disappears. Bit-identical
// to the three-kernel chain. gamma is [ne00] or [ne00, ne01] (per head). ncols <= 256.
struct rope_norm_args {
    const float * gamma = nullptr;
    int           gamma_heads = 1;
    float         eps = 0.0f;
};

// One head row of the fused chain, called by every thread of a 256-thread block (it holds two block barriers):
// rms_norm_f32<256, true>'s reduction (one column per thread, block_reduce), (scale * x) * gamma into LDS, then this
// thread's pair j rotated with rope_multi's FMA form (rot) or copied (pair && !rot).
template <bool trailing_sync = true>
static __device__ __forceinline__ void norm_rope_row_loaded(const float xi, const float gi, const float * xr, float * dr,
        const float * g, const int ne00, const int n_dims, const float eps, const int j, const bool pair,
        const bool rot, const float cos_theta, const float sin_theta, float * s_sum, float * row) {
    const int tid = threadIdx.x;
    const bool active = tid < ne00;
    float tmp = active ? xi * xi : 0.0f;
    tmp = warp_reduce_sum(tmp);
    if ((tid & 31) == 0) {
        s_sum[tid >> 5] = tmp;
    }
    __syncthreads();
    tmp = ((s_sum[0] + s_sum[4]) + (s_sum[2] + s_sum[6])) + ((s_sum[1] + s_sum[5]) + (s_sum[3] + s_sum[7]));
    const float mean  = tmp / ne00;
    const float scale = rsqrtf(mean + eps);
    const float val = active ? scale * xi * gi : 0.0f;
    if (active) {
        if ((n_dims & 1) == 0 && tid >= n_dims) {
            dr[tid] = val;
        } else {
            row[tid] = val;
        }
    }
    __syncthreads();
    if (pair) {
        if (rot) {
            const float x0 = row[j];
            const float x1 = row[j + n_dims/2];
            dr[j]            = fmaf(x0, cos_theta, -__fmul_rn(x1, sin_theta));
            dr[j + n_dims/2] = fmaf(x1, cos_theta, __fmul_rn(x0, sin_theta));
        } else if ((n_dims & 1) != 0) {
            const int i0 = 2 * j;
            dr[i0 + 0] = row[i0 + 0];
            dr[i0 + 1] = row[i0 + 1];
        }
    }
    if constexpr (trailing_sync) {
        __syncthreads();
    }
}

template <bool trailing_sync = true>
static __device__ __forceinline__ void norm_rope_row(const float * xr, float * dr, const float * g, const int ne00,
        const int n_dims, const float eps, const int j, const bool pair, const bool rot, const float cos_theta,
        const float sin_theta, float * s_sum, float * row) {
    const int tid = threadIdx.x;
    const bool active = tid < ne00;
    const float xi = active ? xr[tid] : 0.0f;
    const float gi = active ? g[tid] : 0.0f;
    norm_rope_row_loaded<trailing_sync>(xi, gi, xr, dr, g, ne00, n_dims, eps, j, pair, rot, cos_theta, sin_theta, s_sum, row);
}

template <bool forward, bool has_ff, bool use_tab>
static __global__ void __launch_bounds__(256) rope_multi_heads_norm(const float * x, float * dst, const int ne00,
        const int ne01, const int ne02, const int s01, const int s02, const int s03, const int s1, const int s2,
        const int s3, const int n_dims, const int32_t * pos, const float freq_scale, const float ext_factor,
        const float attn_factor, const rope_corr_dims corr_dims, const float theta_scale, const float * freq_factors,
        const mrope_sections sections, const bool is_imrope, const float2 * tab, const rope_norm_args na) {
    const uint32_t i2 = blockIdx.x, i3 = blockIdx.y;
    __shared__ float s_sum[32];
    __shared__ float row[256];
    // this thread's rotation pair (same angle source as rope_multi_heads: the per-forward table or the FP64 code)
    const int  j   = threadIdx.x, i0 = 2 * j;
    const bool pair = j < ne00 / 2, rot = pair && i0 < n_dims;
    float cos_theta = 0.0f, sin_theta = 0.0f;
    if (rot) {
        if constexpr (use_tab) {
            const float2 cs = tab[i2 * (n_dims / 2) + j];
            cos_theta = cs.x;
            sin_theta = cs.y;
        } else {
            rope_multi_cs<forward, has_ff>(i0, pos, i2, ne02, freq_scale, ext_factor, attn_factor, corr_dims,
                theta_scale, freq_factors, sections, is_imrope, cos_theta, sin_theta);
        }
    }
    for (int i1 = 0; i1 < ne01; ++i1) {
        const float * g = na.gamma + (na.gamma_heads > 1 ? (int64_t) i1 * ne00 : 0);
        norm_rope_row(x + i1 * s01 + i2 * s02 + i3 * s03, dst + i1 * s1 + i2 * s2 + i3 * s3, g, ne00, n_dims,
            na.eps, j, pair, rot, cos_theta, sin_theta, s_sum, row);
    }
}

// The same chain wherever the unfused graph runs rope_multi's per-row blocks (every step on both split devices,
// and the R9700's prompt chunks): one block per (head, token, sample) row, the angle from rope_multi's own code. A
// full-attention layer's Q, K and indexer q then take one launch each instead of two.
template <bool forward, bool has_ff>
static __global__ void __launch_bounds__(256) rope_multi_rows_norm(const float * x, float * dst, const int ne00,
        const int ne02, const int s01, const int s02, const int s03, const int s1, const int s2, const int s3,
        const int n_dims, const int32_t * pos, const float freq_scale, const float ext_factor,
        const float attn_factor, const rope_corr_dims corr_dims, const float theta_scale, const float * freq_factors,
        const mrope_sections sections, const bool is_imrope, const rope_norm_args na) {
    const uint32_t i1 = blockIdx.x, i2 = blockIdx.y, i3 = blockIdx.z;
    __shared__ float s_sum[32];
    __shared__ float row[256];
    const int  j    = threadIdx.x, i0 = 2 * j;
    const bool active = j < ne00, pair = j < ne00 / 2, rot = pair && i0 < n_dims;
    const float * xr = x + i1 * s01 + i2 * s02 + i3 * s03;
    const float * g  = na.gamma + (na.gamma_heads > 1 ? (int64_t) i1 * ne00 : 0);
    const float xi = active ? xr[j] : 0.0f;
    const float gi = active ? g[j] : 0.0f;
    float cos_theta = 0.0f, sin_theta = 0.0f;
    if (rot) {
        rope_multi_cs<forward, has_ff>(i0, pos, i2, ne02, freq_scale, ext_factor, attn_factor, corr_dims,
            theta_scale, freq_factors, sections, is_imrope, cos_theta, sin_theta);
    }
    norm_rope_row_loaded<false>(xi, gi, xr, dst + i1 * s1 + i2 * s2 + i3 * s3, g, ne00, n_dims, na.eps, j,
        pair, rot, cos_theta, sin_theta, s_sum, row);
}

// The fused kernels run on HIP for every q/k-norm M-RoPE graph (qwen4exp, and the Qwen3.5 family's interleaved
// M-RoPE): per-token blocks where the unfused rope takes them (the qwen4exp Strix's prompt chunks), per-row blocks
// otherwise. They rotate with explicit fmaf, which is how the compiler contracts the separate rope's a*c - b*s on the
// RDNA3.5 and RDNA4 targets the tests compare bit for bit; other devices and CUDA builds keep the separate kernels.
bool ggml_cuda_norm_rope_enabled(int device) {
#if defined(GGML_USE_HIP)
    static const bool enabled = [] { const char * e = getenv("LUCE_ATTN_FUSE_LEGACY"); return !(e && atoi(e)); }();
    const int cc = ggml_cuda_info().devices[device].cc;
    return enabled && (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4(cc));
#else
    GGML_UNUSED(device);
    return false;
#endif
}

// Per-forward cos/sin table for the per-token path: the FP64 angle depends only on (token, pair), so Q, K and
// the indexer q of every layer share one table per positions tensor (48 angle kernels per Qwen4exp prefill
// become 2 table builds). tab[i2 * n_dims/2 + i0/2] is exactly what rope_multi_heads computed inline, so the
// output is bit-identical. Entries are keyed by the positions node, its data pointer and a generation bumped
// per graph compute (ggml_cuda_rope_begin_graph), so a recycled pool address can never serve a stale table.
// LUCE_ATTN_PREFILL_LEGACY=1 restores the inline angle code.
template <bool forward, bool has_ff>
static __global__ void rope_multi_table(float2 * tab, const int n_dims, const int ne02, const int32_t * pos,
        const float freq_scale, const float ext_factor, const float attn_factor, const rope_corr_dims corr_dims,
        const float theta_scale, const float * freq_factors, const mrope_sections sections, const bool is_imrope) {
    const uint32_t i2 = blockIdx.x;
    for (int j = threadIdx.x; j < n_dims / 2; j += blockDim.x) {
        float c, s;
        rope_multi_cs<forward, has_ff>(2 * j, pos, i2, ne02, freq_scale, ext_factor, attn_factor, corr_dims,
            theta_scale, freq_factors, sections, is_imrope, c, s);
        tab[i2 * (n_dims / 2) + j] = make_float2(c, s);
    }
}

struct rope_table_key {
    const void *    node;
    const int32_t * pos;
    const float *   freq_factors;
    uint64_t        gen;
    int             device, ne02, n_dims;
    float           freq_scale, ext_factor, attn_factor, theta_scale;
    rope_corr_dims  corr_dims;
    mrope_sections  sections;
    bool            is_imrope, forward;
};

struct rope_table_entry {
    rope_table_key key;
    float2 *       tab = nullptr;
    size_t         cap = 0;   // float2 elements
};

struct rope_dev_state {
    std::mutex       mu;
    rope_table_entry tab[2];   // main + pooled positions; grow when a model needs more
    int              next = 0;
};

static rope_dev_state        g_rope_dev[GGML_CUDA_MAX_DEVICES];
// Bumped at every graph start, possibly by two threads at once.
static std::atomic<uint64_t> g_rope_gen{1};

void ggml_cuda_rope_begin_graph() { ++g_rope_gen; }

void ggml_cuda_rope_release_device(int device) {
    ++g_rope_gen;
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    rope_dev_state & state = g_rope_dev[device];
    std::lock_guard<std::mutex> lock(state.mu);
    bool switched = false;
    for (rope_table_entry & e : state.tab) {
        if (e.tab) {
            if (!switched) {
                ggml_cuda_set_device(device);
                switched = true;
            }
            CUDA_CHECK(cudaFree(e.tab));
            e.tab = nullptr;
            e.cap = 0;
            e.key = {};
        }
    }
    state.next = 0;
}

template <bool forward>
static const float2 * rope_multi_table_get(const void * pos_node, const int32_t * pos, const int ne02, const int n_dims,
        const float freq_scale, const float ext_factor, const float attn_factor, const rope_corr_dims corr_dims,
        const float theta_scale, const float * freq_factors, const mrope_sections sections, const bool is_imrope,
        cudaStream_t stream) {
    static const bool enabled = [] { const char * e = getenv("LUCE_ATTN_PREFILL_LEGACY"); return !(e && atoi(e)); }();
    if (!enabled || pos_node == nullptr) {
        return nullptr;
    }
    const int dev = ggml_cuda_get_device();
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    rope_table_key key{};
    key.node = pos_node; key.pos = pos; key.freq_factors = freq_factors; key.gen = g_rope_gen.load(std::memory_order_relaxed);
    key.device = dev; key.ne02 = ne02; key.n_dims = n_dims;
    key.freq_scale = freq_scale; key.ext_factor = ext_factor; key.attn_factor = attn_factor; key.theta_scale = theta_scale;
    key.corr_dims = corr_dims; key.sections = sections; key.is_imrope = is_imrope; key.forward = forward;

    rope_dev_state & state = g_rope_dev[dev];
    std::lock_guard<std::mutex> lock(state.mu);
    for (const rope_table_entry & e : state.tab) {
        if (e.tab && memcmp(&e.key, &key, sizeof key) == 0) {
            return e.tab;
        }
    }
    rope_table_entry & e = state.tab[state.next];
    state.next = (state.next + 1) % 2;
    const size_t need = (size_t) ne02 * (n_dims / 2);
    if (e.cap < need) {
        if (e.tab) {
            CUDA_CHECK(cudaFree(e.tab));
        }
        CUDA_CHECK(cudaMalloc(&e.tab, need * sizeof(float2)));
        e.cap = need;
    }
    e.key = key;
    const int bx = std::min(128, std::max(32, n_dims / 2));
    if (freq_factors == nullptr) {
        rope_multi_table<forward, false><<<ne02, bx, 0, stream>>>(e.tab, n_dims, ne02, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope);
    } else {
        rope_multi_table<forward, true><<<ne02, bx, 0, stream>>>(e.tab, n_dims, ne02, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope);
    }
    return e.tab;
}

template <bool forward, bool has_ff, typename T>
static __global__ void rope_vision(const T *            x,
                                   T *                  dst,
                                   const int            ne00,
                                   const int            ne01,
                                   const int            ne02,
                                   const int            s01,
                                   const int            s02,
                                   const int            s03,
                                   const int            s1,
                                   const int            s2,
                                   const int            s3,
                                   const int            n_dims,
                                   const int32_t *      pos,
                                   const float          freq_scale,
                                   const float          ext_factor,
                                   const float          attn_factor,
                                   const rope_corr_dims corr_dims,
                                   const float          theta_scale,
                                   const float *        freq_factors,
                                   const mrope_sections sections) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    const int sect_dims = sections.v[0] + sections.v[1];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (i0 / 2) % sect_dims;

    double theta_base = 0.0;
    if (sector < sections.v[0]) {
        const int p = sector;
        theta_base  = rope_theta_fp64(pos[i2], theta_scale, p);
    } else if (sector >= sections.v[0] && sector < sec_w) {
        const int p = sector - sections.v[0];
        theta_base  = rope_theta_fp64(pos[i2 + ne02], theta_scale, p);
    }

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + n_dims];

    dst[idst + 0]      = x0*cos_theta - x1*sin_theta;
    dst[idst + n_dims] = x0*sin_theta + x1*cos_theta;
}

template <bool forward, typename T, typename D>
static void rope_norm_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           const int            rot_offset,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        rope_norm<forward, false><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, rot_offset);
    } else {
        rope_norm<forward, true><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, rot_offset);
    }
}

template <bool forward, typename T, typename D>
static void rope_neox_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        rope_neox<forward, false><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride);
    } else {
        rope_neox<forward, true><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride);
    }
}

template <bool forward, typename T>
static void rope_multi_cuda(const T *            x,
                            T *                  dst,
                            const int            ne00,
                            const int            ne01,
                            const int            ne02,
                            const int            s01,
                            const int            s02,
                            const int            s03,
                            const int            s1,
                            const int            s2,
                            const int            s3,
                            const int            n_dims,
                            const int            nr,
                            const int32_t *      pos,
                            const void *         pos_node,
                            const float          freq_scale,
                            const float          freq_base,
                            const float          ext_factor,
                            const float          attn_factor,
                            const rope_corr_dims corr_dims,
                            const float *        freq_factors,
                            const mrope_sections sections,
                            const bool           is_imrope,
                            cudaStream_t         stream,
                            const rope_norm_args * norm = nullptr) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    // The per-token kernel pins its rotation to the FMA form HIP compiles rope_multi to (bit-identical on AMD); CUDA
    // builds keep rope_multi so NVIDIA results do not move by an ulp. Other models keep rope_multi.
#if defined(GGML_USE_HIP)
    const bool per_token = ggml_cuda_qwen4exp_enabled() && ne02 >= 64;
#else
    const bool per_token = false;
#endif
    if (norm != nullptr) {   // fused RMS_NORM -> MUL -> ROPE (the matcher admits F32 rows of at most 256 on HIP)
        GGML_ASSERT(ne00 <= 256);
        if constexpr (std::is_same_v<T, float>) {
            const int ne03 = nr / (ne01 * ne02);
            if (!per_token) {
                const dim3 rg(ne01, ne02, ne03);
                if (freq_factors == nullptr) {
                    rope_multi_rows_norm<forward, false><<<rg, 256, 0, stream>>>(x, dst, ne00, ne02, s01, s02, s03,
                        s1, s2, s3, n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                        freq_factors, sections, is_imrope, *norm);
                } else {
                    rope_multi_rows_norm<forward, true><<<rg, 256, 0, stream>>>(x, dst, ne00, ne02, s01, s02, s03,
                        s1, s2, s3, n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                        freq_factors, sections, is_imrope, *norm);
                }
                return;
            }
            const dim3 hg(ne02, ne03, 1);
            const float2 * tab = rope_multi_table_get<forward>(pos_node, pos, ne02, n_dims, freq_scale, ext_factor,
                attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, stream);
            if (tab != nullptr) {
                rope_multi_heads_norm<forward, false, true><<<hg, 256, 0, stream>>>(x, dst, ne00, ne01, ne02, s01, s02, s03,
                    s1, s2, s3, n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors,
                    sections, is_imrope, tab, *norm);
            } else if (freq_factors == nullptr) {
                rope_multi_heads_norm<forward, false, false><<<hg, 256, 0, stream>>>(x, dst, ne00, ne01, ne02, s01, s02, s03,
                    s1, s2, s3, n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors,
                    sections, is_imrope, nullptr, *norm);
            } else {
                rope_multi_heads_norm<forward, true, false><<<hg, 256, 0, stream>>>(x, dst, ne00, ne01, ne02, s01, s02, s03,
                    s1, s2, s3, n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors,
                    sections, is_imrope, nullptr, *norm);
            }
        } else {
            GGML_ABORT("fused norm+rope is F32 only");
        }
        return;
    }
    if (per_token) {   // prefill: one block per token (decode keeps rope_multi's per-row blocks)
        const int bx = std::min(128, std::max(32, ne00 / 2)), ne03 = nr / (ne01 * ne02);
        const dim3 hb(bx, 256 / bx, 1), hg(ne02, ne03, 1);
        const float2 * tab = rope_multi_table_get<forward>(pos_node, pos, ne02, n_dims, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, stream);
        if (tab != nullptr) {
            rope_multi_heads<forward, false, true, T><<<hg, hb, 0, stream>>>(x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3,
                n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, tab);
        } else if (freq_factors == nullptr) {
            rope_multi_heads<forward, false, false, T><<<hg, hb, 0, stream>>>(x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3,
                n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, nullptr);
        } else {
            rope_multi_heads<forward, true, false, T><<<hg, hb, 0, stream>>>(x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3,
                n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, nullptr);
        }
    } else {
        if (freq_factors == nullptr) {
            rope_multi<forward, false, T><<<block_nums, block_dims, 0, stream>>>(
                x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
                attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope);
        } else {
            rope_multi<forward, true, T><<<block_nums, block_dims, 0, stream>>>(
                x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
                attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope);
        }
    }
}

template <bool forward, typename T>
static void rope_vision_cuda(const T *            x,
                             T *                  dst,
                             const int            ne00,
                             const int            ne01,
                             const int            ne02,
                             const int            s01,
                             const int            s02,
                             const int            s03,
                             const int            s1,
                             const int            s2,
                             const int            s3,
                             const int            n_dims,
                             const int            nr,
                             const int32_t *      pos,
                             const float          freq_scale,
                             const float          freq_base,
                             const float          ext_factor,
                             const float          attn_factor,
                             const rope_corr_dims corr_dims,
                             const float *        freq_factors,
                             const mrope_sections sections,
                             cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);
    // break down (head_dim, heads, seq) into (CUDA_ROPE_BLOCK_SIZE, x, heads * seq)
    // where x ~= ceil(head_dim / CUDA_ROPE_BLOCK_SIZE);

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    if (freq_factors == nullptr) {
        rope_vision<forward, false, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    } else {
        rope_vision<forward, true, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    }
}

// Fused RMS_NORM + MUL(gamma) + NORMAL forward ROPE for RDNA4/Muse Q/K.
// One block per row (head x token); the reduction matches rms_norm_f32 and the
// rotation matches rope_norm's NORMAL pair math with the old FMA-friendly order.
template <int block_size>
static __global__ void __launch_bounds__(block_size) rope_norm_norm_fused_kernel(
        const float * __restrict__ x, float * __restrict__ dst,
        const int ncols, const int ne01, const int ne02,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps, const float * __restrict__ gamma, const int gamma_heads,
        const int n_dims, const int32_t * __restrict__ pos,
        const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int i3 = row / (ne01 * ne02);
    const int i2 = (row - i3 * ne01 * ne02) / ne01;
    const int i1 = row - i3 * ne01 * ne02 - i2 * ne01;
    const float * xr = x + (int64_t)i1 * s01 + (int64_t)i2 * s02 + (int64_t)i3 * s03;
    const float * g  = gamma + (gamma_heads > 1 ? (int64_t)(i1 % gamma_heads) * ncols : 0);
    float * dr = dst + (int64_t)i1 * s1 + (int64_t)i2 * s2 + (int64_t)i3 * s3;

    __shared__ float s_sum[32];
    __shared__ float s_row[256];
    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = xr[col];
        tmp += xi * xi;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);
    for (int col = tid; col < ncols; col += block_size) {
        s_row[col] = (scale * xr[col]) * g[col];
    }
    __syncthreads();
    for (int p = tid; p < ncols / 2; p += block_size) {
        const int i0 = 2 * p;
        float o0, o1;
        if (i0 >= n_dims) {
            o0 = s_row[i0];
            o1 = s_row[i0 + 1];
        } else {
            const double theta_base = rope_theta_fp64(pos[i2], theta_scale, i0 / 2);
            float cos_theta, sin_theta;
            rope_yarn<true>(theta_base, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);
            const float x0 = s_row[i0];
            const float x1 = s_row[i0 + 1];
            o0 = x0 * cos_theta - x1 * sin_theta;
            o1 = x0 * sin_theta + x1 * cos_theta;
        }
        dr[i0] = o0;
        dr[i0 + 1] = o1;
    }
}

template <bool forward>
static void rope_norm_norm_fused_cuda(
        const float * x, float * dst, const int ncols, const int nrows,
        const int ne01, const int ne02,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps, const float * gamma, const int gamma_heads,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float freq_base, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, cudaStream_t stream) {
    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    rope_norm_norm_fused_kernel<256><<<nrows, 256, 0, stream>>>(
        x, dst, ncols, ne01, ne02, s01, s02, s03, s1, s2, s3,
        eps, gamma, gamma_heads, n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale);
    (void)forward;
}

template <bool forward>
void ggml_cuda_op_rope_impl(ggml_backend_cuda_context & ctx,
                            ggml_tensor *               dst,
                            const ggml_tensor *         set_rows = nullptr,
                            const ggml_tensor *         perm_cont = nullptr,
                            const ggml_tensor *         norm = nullptr,
                            const ggml_tensor *         mul = nullptr) {
    // Fused RMS_NORM -> MUL -> ROPE: the rotation reads the norm's input (its own strides) and applies gamma itself.
    const ggml_tensor * src0 = norm != nullptr ? norm->src[0] : dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];
    rope_norm_args norm_args;
    if (norm != nullptr) {
        const ggml_tensor * gamma = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        norm_args.gamma       = (const float *) gamma->data;
        norm_args.gamma_heads = (int) gamma->ne[1];
        memcpy(&norm_args.eps, norm->op_params, sizeof(float));
    }

    const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;

    void *          dst_d           = dst->data;
    const int64_t * row_indices     = nullptr;
    ggml_type       dst_type        = dst->type;
    int             set_rows_stride = 0;

    if (set_rows != nullptr) {
        GGML_ASSERT(forward);
        dst_d           = set_rows->data;
        row_indices     = (const int64_t *) set_rows->src[1]->data;
        dst_type        = set_rows->type;
        set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    }
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    // When not fused, src0 and dst types must match
    // When fused (ROPE+VIEW+SET_ROWS), src0 may be F32 and dst may be F16
    GGML_ASSERT(src0->type == dst->type || (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16));

    const int64_t ne00 = src0->ne[0]; // head dims
    const int64_t ne01 = src0->ne[1]; // num heads
    const int64_t ne02 = src0->ne[2]; // num heads
    const int64_t nr = ggml_nrows(src0);

    const size_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const size_t s02 = src0->nb[2] / ggml_type_size(src0->type);
    const size_t s03 = src0->nb[3] / ggml_type_size(src0->type);

    size_t s1 = dst->nb[1] / ggml_type_size(dst->type);
    size_t s2 = dst->nb[2] / ggml_type_size(dst->type);
    size_t s3 = dst->nb[3] / ggml_type_size(dst->type);
    if (perm_cont != nullptr) {   // ROPE -> PERMUTE -> CONT: write the rotated rows straight into the CONT layout
        const ggml_tensor * perm = perm_cont->src[0];
        const int32_t * ax = (const int32_t *) perm->op_params;
        GGML_ASSERT(ax[0] == 0 && perm_cont->type == dst->type);
        dst_d = perm_cont->data;
        s1 = perm_cont->nb[ax[1]] / ggml_type_size(dst->type);
        s2 = perm_cont->nb[ax[2]] / ggml_type_size(dst->type);
        s3 = perm_cont->nb[ax[3]] / ggml_type_size(dst->type);
    }

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    //const int n_ctx      = ((int32_t *) dst->op_params)[3];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    mrope_sections sections;

    // RoPE alteration for extended context
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (int32_t *) dst->op_params + 11, sizeof(int)*4);

    const bool is_tail = mode & GGML_ROPE_TYPE_TAIL;
    const int  mode_base = mode & ~GGML_ROPE_TYPE_TAIL;
    const bool is_neox = mode_base & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope = mode_base & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode_base == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode_base == GGML_ROPE_TYPE_VISION;
    GGML_ASSERT(!is_tail || mode_base == GGML_ROPE_TYPE_NORMAL);
    const int rot_offset = is_tail ? (int) ne00 - n_dims : 0;

    if (is_mrope) {
        GGML_ASSERT(sections.v[0] > 0 || sections.v[1] > 0 || sections.v[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne00/2);
    }

    const int32_t * pos = (const int32_t *) src1_d;

    const float * freq_factors = nullptr;
    if (src2 != nullptr) {
        freq_factors = (const float *) src2->data;
    }

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);

    // Fused RMS_NORM -> MUL -> NORMAL ROPE (Muse Q/K on RDNA4): only the
    // plain 3-node pattern is routed here; M-RoPE keeps the existing kernel.
    if (forward && norm != nullptr && !is_neox && !is_mrope && !is_vision && !is_tail &&
        src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32 &&
        ne00 <= 256 && (ne00 & 1) == 0 && freq_factors == nullptr &&
        perm_cont == nullptr && set_rows == nullptr &&
        norm_args.gamma != nullptr) {
        rope_norm_norm_fused_cuda<forward>(
            (const float *) src0_d, (float *) dst_d, (int) ne00, (int) nr,
            (int) ne01, (int) ne02, (int64_t) s01, (int64_t) s02, (int64_t) s03,
            (int64_t) s1, (int64_t) s2, (int64_t) s3,
            norm_args.eps, norm_args.gamma, norm_args.gamma_heads,
            n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims, stream);
        return;
    }

    // compute
    if (is_neox) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_neox_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_mrope && !is_vision) {
        if (src0->type == GGML_TYPE_F32) {
            rope_multi_cuda<forward>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                     s2, s3, n_dims, nr, pos, src1, freq_scale, freq_base, ext_factor, attn_factor,
                                     corr_dims, freq_factors, sections, is_imrope, stream,
                                     norm != nullptr ? &norm_args : nullptr);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_multi_cuda<forward>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                     s2, s3, n_dims, nr, pos, src1, freq_scale, freq_base, ext_factor, attn_factor,
                                     corr_dims, freq_factors, sections, is_imrope, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_vision) {
        if (src0->type == GGML_TYPE_F32) {
            rope_vision_cuda<forward>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_vision_cuda<forward>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_norm_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, rot_offset, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, rot_offset, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, rot_offset, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    }
}

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<true>(ctx, dst);
}

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<false>(ctx, dst);
}

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * set_rows) {
    ggml_cuda_op_rope_impl<true>(ctx, rope, set_rows);
}

void ggml_cuda_op_rope_permuted(ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * cont) {
    ggml_cuda_op_rope_impl<true>(ctx, rope, nullptr, cont);
}

void ggml_cuda_op_norm_rope(ggml_backend_cuda_context & ctx, ggml_tensor * norm, ggml_tensor * mul, ggml_tensor * rope,
                            ggml_tensor * cont) {
    static const bool debug = getenv("LUCE_NORM_ROPE_DEBUG") != nullptr;   // the unit test counts these lines
    if (debug) {
        fprintf(stderr, "[norm-rope] fused ne=[%lld,%lld,%lld] cont=%d\n", (long long) rope->ne[0], (long long) rope->ne[1],
                (long long) rope->ne[2], cont != nullptr);
    }
    ggml_cuda_op_rope_impl<true>(ctx, rope, nullptr, cont, norm, mul);
}

// Fused Q norm[+RoPE] + K norm[+RoPE] + cache K/V write (F16 or Q8_0) for D=128.
// grid = (H + 2*Hk, n_tokens, 1), block = (64, 1, 1) (2 wave32s, 1 pair per thread).
template <bool KV_Q8_0>
static __device__ __forceinline__ void qk_store_kv_pair_d128(
        char * __restrict__ cache_base, const size_t row_bytes,
        const int64_t dst_row, const int kh, const int t,
        const float o0, const float o1) {
    if constexpr (!KV_Q8_0) {
        half * row_h = reinterpret_cast<half *>(cache_base + (size_t)dst_row * row_bytes);
        const __half2 h2 = __floats2half2_rn(o0, o1);
        *reinterpret_cast<__half2 *>(row_h + kh * 128 + 2 * t) = h2;
    } else {
        const int sub    = t >> 4;
        const int lane16 = t & 15;
        float amax = fmaxf(fabsf(o0), fabsf(o1));
#pragma unroll
        for (int delta = 8; delta >= 1; delta >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta, 16));
        }
        const float d     = amax / 127.0f;
        const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
        block_q8_0 * bp = reinterpret_cast<block_q8_0 *>(cache_base + (size_t)dst_row * row_bytes) + kh * 4 + sub;
        bp->qs[2 * lane16]     = (int8_t) roundf(o0 * inv_d);
        bp->qs[2 * lane16 + 1] = (int8_t) roundf(o1 * inv_d);
        if (lane16 == 0) {
            bp->d = __float2half(d);
        }
    }
}

template <bool DO_ROPE, bool KV_Q8_0>
static __global__ void __launch_bounds__(64) qk_norm_rope_kv_write_d128_kernel(
        const float * __restrict__ q_src,
        const float * __restrict__ k_src,
        const float * __restrict__ v_src,
        const float * __restrict__ gamma_q, const int gamma_q_heads, const float eps_q,
        const float * __restrict__ gamma_k, const int gamma_k_heads, const float eps_k,
        const int32_t * __restrict__ pos,
        const float theta_scale,
        const int64_t * __restrict__ kv_idxs,
        float * __restrict__ q_dst,
        char *  __restrict__ cache_k,
        char *  __restrict__ cache_v,
        const int H, const int Hk,
        const int64_t sq1, const int64_t sq2,
        const int64_t sk1, const int64_t sk2,
        const int64_t sv1, const int64_t sv2,
        const int64_t sd1, const int64_t sd2,
        const size_t ck_row_bytes, const size_t cv_row_bytes) {
    const int h_idx = (int) blockIdx.x;
    const int tok   = (int) blockIdx.y;
    const int t     = (int) threadIdx.x; // 0..63
    const int wave  = t >> 5;
    const int lane  = t & 31;

    __shared__ float s_wave[2];

    if (h_idx < H) {
        const float * xr = q_src + (int64_t)h_idx * sq1 + (int64_t)tok * sq2;
        float x0 = xr[2 * t];
        float x1 = xr[2 * t + 1];
        float ss = warp_reduce_sum<32>(x0 * x0 + x1 * x1);
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        const float scale = rsqrtf((s_wave[0] + s_wave[1]) * (1.0f / 128.0f) + eps_q);
        const float * g = gamma_q + (gamma_q_heads > 1 ? (int64_t)(h_idx % gamma_q_heads) * 128 : 0);
        float o0 = (scale * x0) * g[2 * t];
        float o1 = (scale * x1) * g[2 * t + 1];
        if constexpr (DO_ROPE) {
            const double theta_base = rope_theta_fp64(pos[tok], theta_scale, t);
            float c, s;
            rope_yarn<true>(theta_base, 1.0f, {0.0f, 0.0f}, 2 * t, 0.0f, 1.0f, c, s);
            const float r0 = o0 * c - o1 * s;
            const float r1 = o0 * s + o1 * c;
            o0 = r0;
            o1 = r1;
        }
        float * dr = q_dst + (int64_t)h_idx * sd1 + (int64_t)tok * sd2;
        dr[2 * t]     = o0;
        dr[2 * t + 1] = o1;
        return;
    }

    if (h_idx < H + Hk) {
        const int kh = h_idx - H;
        const float * xr = k_src + (int64_t)kh * sk1 + (int64_t)tok * sk2;
        float x0 = xr[2 * t];
        float x1 = xr[2 * t + 1];
        float ss = warp_reduce_sum<32>(x0 * x0 + x1 * x1);
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        const float scale = rsqrtf((s_wave[0] + s_wave[1]) * (1.0f / 128.0f) + eps_k);
        const float * g = gamma_k + (gamma_k_heads > 1 ? (int64_t)(kh % gamma_k_heads) * 128 : 0);
        float o0 = (scale * x0) * g[2 * t];
        float o1 = (scale * x1) * g[2 * t + 1];
        if constexpr (DO_ROPE) {
            const double theta_base = rope_theta_fp64(pos[tok], theta_scale, t);
            float c, s;
            rope_yarn<true>(theta_base, 1.0f, {0.0f, 0.0f}, 2 * t, 0.0f, 1.0f, c, s);
            const float r0 = o0 * c - o1 * s;
            const float r1 = o0 * s + o1 * c;
            o0 = r0;
            o1 = r1;
        }
        qk_store_kv_pair_d128<KV_Q8_0>(cache_k, ck_row_bytes, kv_idxs[tok], kh, t, o0, o1);
    } else {
        const int vh = h_idx - H - Hk;
        const float * xr = v_src + (int64_t)vh * sv1 + (int64_t)tok * sv2;
        qk_store_kv_pair_d128<KV_Q8_0>(cache_v, cv_row_bytes, kv_idxs[tok], vh, t, xr[2 * t], xr[2 * t + 1]);
    }
}

void ggml_cuda_op_qk_norm_rope_kv_write(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * k_norm, const ggml_tensor * k_mul, const ggml_tensor * k_rope,
        ggml_tensor * set_k, ggml_tensor * set_v,
        const ggml_tensor * q_norm, const ggml_tensor * q_mul, ggml_tensor * q_out) {
    const ggml_tensor * q_src = q_norm->src[0];
    const ggml_tensor * k_src = k_norm->src[0];
    const ggml_tensor * v_src = set_v->src[0];
    const ggml_tensor * wq = (q_mul->src[0] == q_norm) ? q_mul->src[1] : q_mul->src[0];
    const ggml_tensor * wk = (k_mul->src[0] == k_norm) ? k_mul->src[1] : k_mul->src[0];

    float eps_q = 0.0f, eps_k = 0.0f;
    memcpy(&eps_q, q_norm->op_params, sizeof(float));
    memcpy(&eps_k, k_norm->op_params, sizeof(float));

    const int H  = (int) q_src->ne[1];
    const int Hk = (int) k_src->ne[1];
    const int n_tokens = (int) q_src->ne[2];
    const int64_t sq1 = q_src->nb[1] / sizeof(float);
    const int64_t sq2 = q_src->nb[2] / sizeof(float);
    const int64_t sk1 = k_src->nb[1] / sizeof(float);
    const int64_t sk2 = k_src->nb[2] / sizeof(float);
    const int64_t sv1 = 128;
    const int64_t sv2 = v_src->nb[1] / sizeof(float);
    const int64_t sd1 = q_out->nb[1] / sizeof(float);
    const int64_t sd2 = q_out->nb[2] / sizeof(float);
    const int gq_heads = (int) (wq->ne[1]);
    const int gk_heads = (int) (wk->ne[1]);

    const bool do_rope = (k_rope != nullptr);
    const bool kv_q8   = (set_k->type == GGML_TYPE_Q8_0);
    const int32_t * pos = nullptr;
    float theta_scale = 1.0f;
    if (do_rope) {
        pos = (const int32_t *) k_rope->src[1]->data;
        float freq_base = 10000.0f;
        memcpy(&freq_base, (const float *) k_rope->op_params + 5, sizeof(float));
        theta_scale = powf(freq_base, -2.0f / 128.0f);
    }

    const dim3 grid((unsigned)(H + 2 * Hk), (unsigned)n_tokens, 1);
    const dim3 block(64, 1, 1);
    cudaStream_t stream = ctx.stream();

    if (do_rope) {
        if (kv_q8) {
            qk_norm_rope_kv_write_d128_kernel<true, true><<<grid, block, 0, stream>>>(
                (const float *) q_src->data, (const float *) k_src->data, (const float *) v_src->data,
                (const float *) wq->data, gq_heads, eps_q,
                (const float *) wk->data, gk_heads, eps_k,
                pos, theta_scale, (const int64_t *) set_k->src[1]->data,
                (float *) q_out->data, (char *) set_k->data, (char *) set_v->data,
                H, Hk, sq1, sq2, sk1, sk2, sv1, sv2, sd1, sd2, set_k->nb[1], set_v->nb[1]);
        } else {
            qk_norm_rope_kv_write_d128_kernel<true, false><<<grid, block, 0, stream>>>(
                (const float *) q_src->data, (const float *) k_src->data, (const float *) v_src->data,
                (const float *) wq->data, gq_heads, eps_q,
                (const float *) wk->data, gk_heads, eps_k,
                pos, theta_scale, (const int64_t *) set_k->src[1]->data,
                (float *) q_out->data, (char *) set_k->data, (char *) set_v->data,
                H, Hk, sq1, sq2, sk1, sk2, sv1, sv2, sd1, sd2, set_k->nb[1], set_v->nb[1]);
        }
    } else {
        if (kv_q8) {
            qk_norm_rope_kv_write_d128_kernel<false, true><<<grid, block, 0, stream>>>(
                (const float *) q_src->data, (const float *) k_src->data, (const float *) v_src->data,
                (const float *) wq->data, gq_heads, eps_q,
                (const float *) wk->data, gk_heads, eps_k,
                nullptr, 1.0f, (const int64_t *) set_k->src[1]->data,
                (float *) q_out->data, (char *) set_k->data, (char *) set_v->data,
                H, Hk, sq1, sq2, sk1, sk2, sv1, sv2, sd1, sd2, set_k->nb[1], set_v->nb[1]);
        } else {
            qk_norm_rope_kv_write_d128_kernel<false, false><<<grid, block, 0, stream>>>(
                (const float *) q_src->data, (const float *) k_src->data, (const float *) v_src->data,
                (const float *) wq->data, gq_heads, eps_q,
                (const float *) wk->data, gk_heads, eps_k,
                nullptr, 1.0f, (const int64_t *) set_k->src[1]->data,
                (float *) q_out->data, (char *) set_k->data, (char *) set_v->data,
                H, Hk, sq1, sq2, sk1, sk2, sv1, sv2, sd1, sd2, set_k->nb[1], set_v->nb[1]);
        }
    }
}

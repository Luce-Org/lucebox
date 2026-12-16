// Gate test for GGML_OP_HC_BOUNDARY (qwen4exp fused hyper-connection boundary, K1/K2)
// and pre-quantized GGML_TYPE_Q8_1 src1 in GGML_OP_MUL_MAT (MMVQ).
//
// Validates:
//   1. CPU reference op vs independent F64 host reference (T=1..8 x combine x inject, rel_rms <= 1e-6).
//   2. GPU (CUDA/HIP) op vs independent F64 host reference (T=1..8 x combine x inject, rel_rms <= 1e-5).
//   3. GPU width invariance: token 0 at T=2,3,4,8 is bit-identical to T=1 for res, mixed, inject, mixed_q8.
//   4. S2 gate: MUL_MAT(w_q8_0, mixed_q8) == MUL_MAT(w_q8_0, mixed_f32) bit-for-bit on GPU for T=1..8.

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int64_t kN  = 2560;
constexpr int64_t kHC = 4;
constexpr int64_t kD  = kN * kHC;
constexpr int64_t kLR = 320;
constexpr float   kEps = 1e-6f;

double sigmoid_f64(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double silu_f64(double x) {
    return x / (1.0 + std::exp(-x));
}

double rel_rms_f32_f64(const std::vector<float> & a, const std::vector<double> & b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

struct HcBoundaryOutputs {
    std::vector<float>   res;
    std::vector<float>   mixed;
    std::vector<float>   inject;
    std::vector<uint8_t> mixed_q8;
};

HcBoundaryOutputs run_hc_boundary(
        ggml_backend_t be,
        int64_t T,
        bool combine,
        bool with_inject,
        const std::vector<float> & R_data,
        const std::vector<float> & inj_prev_data,
        const std::vector<float> & blk_data,
        const std::vector<float> & gamma_data,
        const std::vector<uint8_t> & wd_q8,
        const std::vector<uint8_t> & wu_q8,
        const std::vector<float> & wi_data) {
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 64 + ggml_graph_overhead() + 65536;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * t_R   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kN, kHC, T);
    ggml_tensor * t_ip  = combine ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHC, T) : nullptr;
    ggml_tensor * t_blk = combine ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kN, T) : nullptr;
    ggml_tensor * t_gam = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kD);
    ggml_tensor * t_wd  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, kD, kLR);
    ggml_tensor * t_wu  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, kLR, kD);
    ggml_tensor * t_wi  = with_inject ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kD, kHC) : nullptr;

    ggml_set_input(t_R);
    if (t_ip)  ggml_set_input(t_ip);
    if (t_blk) ggml_set_input(t_blk);
    ggml_set_input(t_gam);
    ggml_set_input(t_wd);
    ggml_set_input(t_wu);
    if (t_wi)  ggml_set_input(t_wi);

    ggml_tensor * p   = ggml_hc_boundary(ctx, t_ip, t_R, t_blk, t_gam, t_wd, t_wu, t_wi, kEps);
    ggml_tensor * o_r = ggml_hc_boundary_res(ctx, p);
    ggml_tensor * o_m = ggml_hc_boundary_mixed(ctx, p);
    ggml_tensor * o_i = ggml_hc_boundary_inject(ctx, p);
    ggml_tensor * o_q = ggml_hc_boundary_mixed_q8(ctx, p);
    ggml_set_output(p);
    ggml_set_output(o_r);
    ggml_set_output(o_m);
    if (o_i) ggml_set_output(o_i);
    ggml_set_output(o_q);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, p);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    ggml_backend_tensor_set(t_R, R_data.data(), 0, (size_t) T * kD * sizeof(float));
    if (t_ip)  ggml_backend_tensor_set(t_ip, inj_prev_data.data(), 0, (size_t) T * kHC * sizeof(float));
    if (t_blk) ggml_backend_tensor_set(t_blk, blk_data.data(), 0, (size_t) T * kN * sizeof(float));
    ggml_backend_tensor_set(t_gam, gamma_data.data(), 0, gamma_data.size() * sizeof(float));
    ggml_backend_tensor_set(t_wd, wd_q8.data(), 0, wd_q8.size());
    ggml_backend_tensor_set(t_wu, wu_q8.data(), 0, wu_q8.size());
    if (t_wi)  ggml_backend_tensor_set(t_wi, wi_data.data(), 0, wi_data.size() * sizeof(float));

    ggml_backend_graph_compute(be, gf);

    HcBoundaryOutputs out;
    out.res.resize((size_t) T * kD);
    out.mixed.resize((size_t) T * kN);
    out.mixed_q8.resize(ggml_nbytes(o_q));
    ggml_backend_tensor_get(o_r, out.res.data(), 0, ggml_nbytes(o_r));
    ggml_backend_tensor_get(o_m, out.mixed.data(), 0, ggml_nbytes(o_m));
    ggml_backend_tensor_get(o_q, out.mixed_q8.data(), 0, ggml_nbytes(o_q));
    if (o_i) {
        out.inject.resize((size_t) T * kHC);
        ggml_backend_tensor_get(o_i, out.inject.data(), 0, ggml_nbytes(o_i));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

struct F64Ref {
    std::vector<double> res;
    std::vector<double> mixed;
    std::vector<double> inject;
};

F64Ref compute_f64_ref(
        int64_t T,
        bool combine,
        bool with_inject,
        const std::vector<float> & R_data,
        const std::vector<float> & inj_prev_data,
        const std::vector<float> & blk_data,
        const std::vector<float> & gamma_data,
        const std::vector<float> & wd_deq,
        const std::vector<float> & wu_deq,
        const std::vector<float> & wi_data) {
    F64Ref ref;
    ref.res.resize((size_t) T * kD);
    ref.mixed.resize((size_t) T * kN);
    if (with_inject) ref.inject.resize((size_t) T * kHC);

    std::vector<double> xn((size_t) kD);
    std::vector<double> lo((size_t) kLR);
    std::vector<double> gate((size_t) kD);

    for (int64_t t = 0; t < T; ++t) {
        for (int64_t s = 0; s < kHC; ++s) {
            const double gw = combine ? 2.0 * sigmoid_f64((double) inj_prev_data[(size_t) t * kHC + s] / (double) kHC) : 0.0;
            double ss = 0.0;
            for (int64_t i = 0; i < kN; ++i) {
                double r = (double) R_data[(size_t) t * kD + s * kN + i];
                if (combine) r += (double) blk_data[(size_t) t * kN + i] * gw;
                ref.res[(size_t) t * kD + s * kN + i] = r;
                ss += r * r;
            }
            const double rs = 1.0 / std::sqrt(ss / (double) kN + (double) kEps);
            for (int64_t i = 0; i < kN; ++i) {
                const size_t idx = (size_t) s * kN + i;
                xn[idx] = ref.res[(size_t) t * kD + idx] * rs * (double) gamma_data[idx];
            }
        }
        for (int64_t r = 0; r < kLR; ++r) {
            double acc = 0.0;
            for (int64_t i = 0; i < kD; ++i) acc += (double) wd_deq[(size_t) r * kD + i] * xn[(size_t) i];
            lo[(size_t) r] = silu_f64(acc / (double) kHC);
        }
        if (with_inject) {
            for (int64_t s = 0; s < kHC; ++s) {
                double acc = 0.0;
                for (int64_t i = 0; i < kD; ++i) acc += (double) wi_data[(size_t) s * kD + i] * xn[(size_t) i];
                ref.inject[(size_t) t * kHC + s] = acc;
            }
        }
        for (int64_t i = 0; i < kD; ++i) {
            double acc = 0.0;
            for (int64_t r = 0; r < kLR; ++r) acc += (double) wu_deq[(size_t) i * kLR + r] * lo[(size_t) r];
            gate[(size_t) i] = sigmoid_f64(acc);
        }
        for (int64_t i = 0; i < kN; ++i) {
            double sum = 0.0;
            for (int64_t s = 0; s < kHC; ++s) sum += xn[(size_t) s * kN + i] * gate[(size_t) s * kN + i];
            ref.mixed[(size_t) t * kN + i] = sum / (double) kHC;
        }
    }
    return ref;
}

// S2 gate: verify MUL_MAT(w_q8_0, mixed_q8) == MUL_MAT(w_q8_0, mixed_f32) bit-for-bit on GPU.
bool verify_s2_mmvq_q8_1(
        ggml_backend_t gpu,
        int64_t T,
        const std::vector<float> & R_data,
        const std::vector<float> & inj_prev_data,
        const std::vector<float> & blk_data,
        const std::vector<float> & gamma_data,
        const std::vector<uint8_t> & wd_q8,
        const std::vector<uint8_t> & wu_q8,
        const std::vector<float> & wi_data,
        const std::vector<uint8_t> & wproj_q8,
        int64_t n_out,
        size_t & total_elems,
        size_t & diff_elems) {
    const bool prev_bi = ggml_backend_cuda_set_mmvq_batch_invariant(true);

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 64 + ggml_graph_overhead() + 65536;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * t_R   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kN, kHC, T);
    ggml_tensor * t_ip  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHC, T);
    ggml_tensor * t_blk = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kN, T);
    ggml_tensor * t_gam = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kD);
    ggml_tensor * t_wd  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, kD, kLR);
    ggml_tensor * t_wu  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, kLR, kD);
    ggml_tensor * t_wi  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kD, kHC);
    ggml_tensor * t_wp  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, kN, n_out);

    for (ggml_tensor * t : {t_R, t_ip, t_blk, t_gam, t_wd, t_wu, t_wi, t_wp}) ggml_set_input(t);

    ggml_tensor * p   = ggml_hc_boundary(ctx, t_ip, t_R, t_blk, t_gam, t_wd, t_wu, t_wi, kEps);
    ggml_tensor * o_m = ggml_hc_boundary_mixed(ctx, p);
    ggml_tensor * o_q = ggml_hc_boundary_mixed_q8(ctx, p);

    ggml_tensor * y_f32 = ggml_mul_mat(ctx, t_wp, o_m);
    ggml_tensor * y_q8  = ggml_mul_mat(ctx, t_wp, o_q);
    ggml_set_output(y_f32);
    ggml_set_output(y_q8);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y_f32);
    ggml_build_forward_expand(gf, y_q8);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);

    ggml_backend_tensor_set(t_R, R_data.data(), 0, (size_t) T * kD * sizeof(float));
    ggml_backend_tensor_set(t_ip, inj_prev_data.data(), 0, (size_t) T * kHC * sizeof(float));
    ggml_backend_tensor_set(t_blk, blk_data.data(), 0, (size_t) T * kN * sizeof(float));
    ggml_backend_tensor_set(t_gam, gamma_data.data(), 0, gamma_data.size() * sizeof(float));
    ggml_backend_tensor_set(t_wd, wd_q8.data(), 0, wd_q8.size());
    ggml_backend_tensor_set(t_wu, wu_q8.data(), 0, wu_q8.size());
    ggml_backend_tensor_set(t_wi, wi_data.data(), 0, wi_data.size() * sizeof(float));
    ggml_backend_tensor_set(t_wp, wproj_q8.data(), 0, wproj_q8.size());

    ggml_backend_graph_compute(gpu, gf);

    std::vector<float> a((size_t) T * n_out), b((size_t) T * n_out);
    ggml_backend_tensor_get(y_f32, a.data(), 0, ggml_nbytes(y_f32));
    ggml_backend_tensor_get(y_q8,  b.data(), 0, ggml_nbytes(y_q8));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_cuda_set_mmvq_batch_invariant(prev_bi);

    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++bad;
    }
    total_elems += a.size();
    diff_elems += bad;
    return bad == 0;
}

}  // namespace

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        std::fprintf(stderr, "FAIL: ggml_backend_cpu_init() returned null\n");
        return 1;
    }
    ggml_backend_t gpu = nullptr;
    if (ggml_backend_cuda_get_device_count() > 0) {
        gpu = ggml_backend_cuda_init(0);
    }

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (float & x : v) x = dist(rng);
        return v;
    };

    const std::vector<float> R_all      = rand_vec((size_t) GGML_HC_BOUNDARY_MAX_T * kD);
    const std::vector<float> ip_all     = rand_vec((size_t) GGML_HC_BOUNDARY_MAX_T * kHC);
    const std::vector<float> blk_all    = rand_vec((size_t) GGML_HC_BOUNDARY_MAX_T * kN);
    const std::vector<float> gamma_all  = rand_vec((size_t) kD);
    const std::vector<float> wi_all     = rand_vec((size_t) kHC * kD);
    const std::vector<float> wd_f32     = rand_vec((size_t) kLR * kD);
    const std::vector<float> wu_f32     = rand_vec((size_t) kD * kLR);

    const int64_t kProjOut = 1024;
    const std::vector<float> wproj_f32  = rand_vec((size_t) kProjOut * kN);

    const auto quantize_q8_0 = [](const std::vector<float> & src, int64_t ne0, int64_t ne1) {
        const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, ne0);
        std::vector<uint8_t> dst((size_t) ne1 * row_bytes);
        const auto from_float = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        for (int64_t r = 0; r < ne1; ++r) {
            from_float(src.data() + r * ne0, dst.data() + (size_t) r * row_bytes, ne0);
        }
        return dst;
    };
    const auto dequantize_q8_0 = [](const std::vector<uint8_t> & src, int64_t ne0, int64_t ne1) {
        const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, ne0);
        std::vector<float> dst((size_t) ne1 * ne0);
        const auto to_float = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
        for (int64_t r = 0; r < ne1; ++r) {
            to_float(src.data() + (size_t) r * row_bytes, dst.data() + r * ne0, ne0);
        }
        return dst;
    };

    const std::vector<uint8_t> wd_q8    = quantize_q8_0(wd_f32, kD, kLR);
    const std::vector<uint8_t> wu_q8    = quantize_q8_0(wu_f32, kLR, kD);
    const std::vector<uint8_t> wproj_q8 = quantize_q8_0(wproj_f32, kN, kProjOut);
    const std::vector<float>   wd_deq   = dequantize_q8_0(wd_q8, kD, kLR);
    const std::vector<float>   wu_deq   = dequantize_q8_0(wu_q8, kLR, kD);

    const int64_t widths[] = {1, 2, 3, 4, 8};
    double cpu_worst = 0.0, gpu_worst = 0.0;
    bool width_ok = true;
    bool s2_ok = true;
    size_t s2_total = 0, s2_diff = 0;

    for (bool combine : {false, true}) {
        for (bool with_inject : {false, true}) {
            HcBoundaryOutputs gpu_t1;
            for (int64_t T : widths) {
                const F64Ref ref = compute_f64_ref(
                    T, combine, with_inject, R_all, ip_all, blk_all, gamma_all, wd_deq, wu_deq, wi_all);

                const HcBoundaryOutputs cpu_out = run_hc_boundary(
                    cpu, T, combine, with_inject, R_all, ip_all, blk_all, gamma_all, wd_q8, wu_q8, wi_all);
                cpu_worst = std::max(cpu_worst, rel_rms_f32_f64(cpu_out.res, ref.res));
                cpu_worst = std::max(cpu_worst, rel_rms_f32_f64(cpu_out.mixed, ref.mixed));
                if (with_inject) {
                    cpu_worst = std::max(cpu_worst, rel_rms_f32_f64(cpu_out.inject, ref.inject));
                }

                if (gpu) {
                    const HcBoundaryOutputs gpu_out = run_hc_boundary(
                        gpu, T, combine, with_inject, R_all, ip_all, blk_all, gamma_all, wd_q8, wu_q8, wi_all);
                    const double r_res = rel_rms_f32_f64(gpu_out.res, ref.res);
                    const double r_mix = rel_rms_f32_f64(gpu_out.mixed, ref.mixed);
                    const double r_inj = with_inject ? rel_rms_f32_f64(gpu_out.inject, ref.inject) : 0.0;
                    gpu_worst = std::max({gpu_worst, r_res, r_mix, r_inj});

                    if (T == 1) {
                        gpu_t1 = gpu_out;
                    } else {
                        const size_t q8_tok0_bytes = ggml_row_size(GGML_TYPE_Q8_1, kN);
                        if (std::memcmp(gpu_out.res.data(), gpu_t1.res.data(), (size_t) kD * sizeof(float)) != 0 ||
                            std::memcmp(gpu_out.mixed.data(), gpu_t1.mixed.data(), (size_t) kN * sizeof(float)) != 0 ||
                            std::memcmp(gpu_out.mixed_q8.data(), gpu_t1.mixed_q8.data(), q8_tok0_bytes) != 0 ||
                            (with_inject && std::memcmp(gpu_out.inject.data(), gpu_t1.inject.data(), (size_t) kHC * sizeof(float)) != 0)) {
                            std::fprintf(stderr, "FAIL: width invariance mismatch at T=%lld combine=%d inject=%d\n",
                                         (long long) T, (int) combine, (int) with_inject);
                            width_ok = false;
                        }
                    }
                }
            }
        }
    }

    if (gpu) {
        for (int64_t T : widths) {
            if (!verify_s2_mmvq_q8_1(gpu, T, R_all, ip_all, blk_all, gamma_all, wd_q8, wu_q8, wi_all,
                                     wproj_q8, kProjOut, s2_total, s2_diff)) {
                std::fprintf(stderr, "FAIL: S2 mmvq(mixed_q8) != mmvq(mixed_f32) at T=%lld\n", (long long) T);
                s2_ok = false;
            }
        }
    }

    std::printf("test_hc_boundary: CPU vs F64 max rel_rms = %.3e (gate <= 1e-6)\n", cpu_worst);
    if (gpu) {
        std::printf("test_hc_boundary: GPU vs F64 max rel_rms = %.3e (gate <= 1e-5)\n", gpu_worst);
        std::printf("test_hc_boundary: GPU width invariance T=2,3,4,8 vs T=1: %s\n", width_ok ? "PASS" : "FAIL");
        std::printf("test_hc_boundary: S2 mmvq(mixed_q8) vs mmvq(mixed_f32): %zu/%zu differ (%s)\n",
                    s2_diff, s2_total, s2_ok ? "PASS" : "FAIL");
    } else {
        std::printf("test_hc_boundary: GPU checks skipped (no CUDA/HIP device)\n");
    }

    const bool cpu_ok = cpu_worst <= 1e-6;
    if (!cpu_ok) {
        std::printf("test_hc_boundary: FAIL (CPU gate failed)\n");
        if (gpu) ggml_backend_free(gpu);
        ggml_backend_free(cpu);
        return 1;
    }
    if (!gpu) {
        std::printf("test_hc_boundary: SKIP (CPU gate passed, no CUDA/HIP device)\n");
        ggml_backend_free(cpu);
        return 77;
    }
    const bool pass = gpu_worst <= 1e-5 && width_ok && s2_ok;
    std::printf("test_hc_boundary: %s\n", pass ? "PASS" : "FAIL");
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return pass ? 0 : 1;
}

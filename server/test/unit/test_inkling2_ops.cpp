// Unit test for all custom GGML_OP_INKLING2_OP GPU kernels against exact CPU FP32 reference.
// Run on any CUDA/HIP GPU (pass GPU index via LUCE_TEST_GPU or argv[1], default 0).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "inkling2_internal.h"
#include "inkling2_2dsd_executor.h"
#include "common/step_graph.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <unordered_map>
#include <vector>

namespace {

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return INFINITY;
        }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

static bool test_situ(ggml_backend_t backend) {
    const int n_ff = 1152, T = 4, K = 8;
    const float beta = 4.0f, lbeta = 25.0f;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-6.0f, 6.0f);

    std::vector<float> in((size_t) 2 * n_ff * K * T);
    for (float & v : in) v = dist(rng);

    std::vector<float> ref((size_t) n_ff * K * T);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            const float * gp = in.data() + ((size_t) t * K + k) * (2 * n_ff);
            const float * up = gp + n_ff;
            float * op = ref.data() + ((size_t) t * K + k) * n_ff;
            for (int i = 0; i < n_ff; ++i) {
                float g = gp[i], u = up[i];
                float sg = beta * std::tanh(g / beta) / (1.0f + std::exp(-g));
                float su = lbeta * std::tanh(u / lbeta);
                op[i] = sg * su;
            }
        }
    }

    struct ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * n_ff, K, T);
    ggml_set_input(t_in);
    ggml_tensor * t_out = ggml_inkling2_situ(ctx, t_in, beta, lbeta);
    ggml_set_output(t_out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_out);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(t_in, in.data(), 0, in.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> got(ref.size());
    ggml_backend_tensor_get(t_out, got.data(), 0, got.size() * sizeof(float));
    ggml_gallocr_free(ga);
    ggml_free(ctx);

    const float err = max_abs_diff(got, ref);
    std::printf("[test_inkling2_ops] situ max_abs_err=%.3e\n", err);
    return err < 1e-4f;
}

static bool test_sconv(ggml_backend_t backend) {
    const int Hk = 8, D = 128, C = Hk * D, T = 5;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> x((size_t) C * T), w_st((size_t) 4 * C), dyn((size_t) 4 * Hk * T);
    std::vector<float> st0((size_t) 3 * C);
    for (float & v : x) v = dist(rng);
    for (float & v : w_st) v = dist(rng) * 0.2f;
    for (float & v : dyn) v = dist(rng) * 0.2f;
    for (float & v : st0) v = dist(rng);

    std::vector<float> ref((size_t) C * T);
    std::vector<float> ref_ring((size_t) 3 * C * T);
    for (int c = 0; c < C; ++c) {
        float h0 = st0[c * 3 + 0], h1 = st0[c * 3 + 1], h2 = st0[c * 3 + 2];
        const float * wc = &w_st[c * 4];
        const int head = c / D;
        for (int t = 0; t < T; ++t) {
            float cur = x[t * C + c];
            const float * dp = &dyn[t * (4 * Hk) + head * 4];
            float acc = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * cur
                      + dp[0] * cur + dp[1] * h2 + dp[2] * h1 + dp[3] * h0;
            ref[t * C + c] = (cur + acc) / 3.0f;
            h0 = h1; h1 = h2; h2 = cur;
            ref_ring[(t * C + c) * 3 + 0] = h0;
            ref_ring[(t * C + c) * 3 + 1] = h1;
            ref_ring[(t * C + c) * 3 + 2] = h2;
        }
    }

    struct ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T);
    ggml_tensor * t_w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, C);
    ggml_tensor * t_st  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, C);
    ggml_tensor * t_rng = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, C, T);
    ggml_tensor * t_dyn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4 * Hk, T);
    ggml_set_input(t_x); ggml_set_input(t_w); ggml_set_input(t_st); ggml_set_input(t_rng); ggml_set_input(t_dyn);
    ggml_tensor * t_out = ggml_inkling2_sconv(ctx, t_x, t_w, t_st, t_rng, t_dyn, 0, D, 2);
    ggml_set_output(t_out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_out);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(t_x, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(t_w, w_st.data(), 0, w_st.size() * sizeof(float));
    ggml_backend_tensor_set(t_st, st0.data(), 0, st0.size() * sizeof(float));
    ggml_backend_tensor_set(t_dyn, dyn.data(), 0, dyn.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> got(ref.size()), got_ring(ref_ring.size());
    ggml_backend_tensor_get(t_out, got.data(), 0, got.size() * sizeof(float));
    ggml_backend_tensor_get(t_rng, got_ring.data(), 0, got_ring.size() * sizeof(float));
    ggml_gallocr_free(ga);
    ggml_free(ctx);

    const float err = max_abs_diff(got, ref);
    const float err_r = max_abs_diff(got_ring, ref_ring);
    std::printf("[test_inkling2_ops] sconv(dyn+ring) max_abs_err=%.3e ring_err=%.3e\n", err, err_r);
    return err < 1e-5f && err_r < 1e-6f;
}

static bool test_sconv_inplace_prefill_vec4(ggml_backend_t backend, int T) {
    const int C = 2304;
    std::mt19937 rng(456 + T);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> x((size_t) C * T), w_st((size_t) 4 * C), st0((size_t) 3 * C);
    for (float & v : x) v = dist(rng);
    for (float & v : w_st) v = dist(rng) * 0.5f;
    for (float & v : st0) v = dist(rng) * 3.0f;

    const float scale = 1.0f / std::sqrt(5.0f);
    std::vector<float> ref((size_t) C * T), ref_st((size_t) 3 * C);
    for (int c = 0; c < C; ++c) {
        float h0 = st0[c * 3 + 0], h1 = st0[c * 3 + 1], h2 = st0[c * 3 + 2];
        const float * wc = &w_st[c * 4];
        for (int t = 0; t < T; ++t) {
            const float cur = x[(size_t) t * C + c];
            ref[(size_t) t * C + c] = (cur + wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * cur) * scale;
            h0 = h1; h1 = h2; h2 = cur;
        }
        ref_st[c * 3 + 0] = h0;
        ref_st[c * 3 + 1] = h1;
        ref_st[c * 3 + 2] = h2;
    }

    struct ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T);
    ggml_tensor * t_w  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, C);
    ggml_tensor * t_st = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, C);
    ggml_set_input(t_x); ggml_set_input(t_w); ggml_set_input(t_st);
    ggml_tensor * t_out = ggml_inkling2_sconv(ctx, t_x, t_w, t_st, t_st, nullptr, 0, 0, 1);
    ggml_set_output(t_out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_out);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ga || !ggml_gallocr_alloc_graph(ga, gf)) {
        if (ga) ggml_gallocr_free(ga);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(t_x, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(t_w, w_st.data(), 0, w_st.size() * sizeof(float));

    float max_err = 0.0f, max_st_err = 0.0f;
    std::vector<float> got(ref.size()), got_st(ref_st.size());
    bool compute_ok = true;
    for (int iter = 0; iter < 16; ++iter) {
        ggml_backend_tensor_set(t_st, st0.data(), 0, st0.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            compute_ok = false;
            break;
        }
        ggml_backend_tensor_get(t_out, got.data(), 0, got.size() * sizeof(float));
        ggml_backend_tensor_get(t_st, got_st.data(), 0, got_st.size() * sizeof(float));
        max_err = std::max(max_err, max_abs_diff(got, ref));
        max_st_err = std::max(max_st_err, max_abs_diff(got_st, ref_st));
    }
    ggml_gallocr_free(ga);
    ggml_free(ctx);

    std::printf("[test_inkling2_ops] sconv_inplace_prefill_vec4(T=%d) max_err=%.3e st_err=%.3e ok=%d\n",
                T, max_err, max_st_err, (int) compute_ok);
    return compute_ok && max_err < 1e-5f && max_st_err < 1e-6f;
}

static bool test_attn_rel(ggml_backend_t backend, bool use_q8, int T, int pos0) {
    const int Hq = 24, Hk = 8, D = 128, d_rel = 16, rel_ext = 64, kv_cap = 256;
    const int kv_len = pos0 + T;
    std::mt19937 rng(777 + T + (use_q8 ? 100 : 0));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> Q((size_t) D * Hq * T);
    std::vector<float> K_all((size_t) D * kv_len * Hk);
    std::vector<float> V_all((size_t) D * kv_len * Hk);
    std::vector<float> rel_bias((size_t) d_rel * rel_ext);
    std::vector<float> R((size_t) d_rel * Hq * T);
    std::vector<float> Sink((size_t) Hq * T);
    std::vector<float> Gate((size_t) D * Hq * T);
    for (float & v : Q) v = dist(rng);
    for (float & v : K_all) v = dist(rng);
    for (float & v : V_all) v = dist(rng);
    for (float & v : rel_bias) v = dist(rng) * 0.2f;
    for (float & v : R) v = dist(rng);
    for (float & v : Sink) v = dist(rng) * 0.5f;
    for (float & v : Gate) v = dist(rng);

    // Exact CPU reference (with zero-sink virtual key and gated output)
    std::vector<float> ref((size_t) D * Hq * T, 0.0f);
    const float scale = 1.0f / std::sqrt((float) D);
    for (int t = 0; t < T; ++t) {
        const int q_pos = pos0 + t;
        for (int h = 0; h < Hq; ++h) {
            const int kh = h / (Hq / Hk);
            const float * qp = &Q[((size_t) t * Hq + h) * D];
            const float * rp = &R[((size_t) t * Hq + h) * d_rel];
            const float sv = Sink[(size_t) t * Hq + h];

            std::vector<float> scores(q_pos + 2, 0.0f); // last entry is zero-sink (score = 0)
            float mx = 0.0f;
            for (int kp = 0; kp <= q_pos; ++kp) {
                const float * kptr = &K_all[((size_t) kh * kv_len + kp) * D];
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += qp[d] * kptr[d];
                dot *= scale;
                const int dist_k = q_pos - kp;
                float rb = 0.0f;
                if (dist_k < rel_ext) {
                    const float * rbp = &rel_bias[(size_t) dist_k * d_rel];
                    for (int r = 0; r < d_rel; ++r) rb += rbp[r] * rp[r];
                }
                scores[kp] = dot + rb - sv;
                mx = std::max(mx, scores[kp]);
            }
            scores[q_pos + 1] = 0.0f; // zero-sink
            mx = std::max(mx, 0.0f);

            float sum = std::exp(0.0f - mx);
            std::vector<float> probs(q_pos + 1);
            for (int kp = 0; kp <= q_pos; ++kp) {
                probs[kp] = std::exp(scores[kp] - mx);
                sum += probs[kp];
            }
            float * op = &ref[((size_t) t * Hq + h) * D];
            const float * gp = &Gate[((size_t) t * Hq + h) * D];
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int kp = 0; kp <= q_pos; ++kp) {
                    acc += (probs[kp] / sum) * V_all[((size_t) kh * kv_len + kp) * D + d];
                }
                op[d] = acc / (1.0f + std::exp(-gp[d]));
            }
        }
    }

    // Build GPU graph: pack K/V into cache -> rel_table -> attn_rel
    const ggml_type kv_t = use_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    struct ggml_init_params gp = { 128 * ggml_tensor_overhead() + ggml_graph_overhead() + 8192, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_Q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hq, T);
    ggml_tensor * t_Kc   = ggml_new_tensor_3d(ctx, kv_t, D, kv_cap, Hk);
    ggml_tensor * t_Vc   = ggml_new_tensor_3d(ctx, kv_t, D, kv_cap, Hk);
    ggml_tensor * t_rb   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_rel, rel_ext);
    ggml_tensor * t_R    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_rel, Hq, T);
    ggml_tensor * t_Sink = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Hq, T);
    ggml_tensor * t_Gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * Hq, T);
    ggml_tensor * t_meta = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    ggml_set_input(t_Q); ggml_set_input(t_Kc); ggml_set_input(t_Vc);
    ggml_set_input(t_rb); ggml_set_input(t_R); ggml_set_input(t_Sink);
    ggml_set_input(t_Gate); ggml_set_input(t_meta);

    ggml_tensor * rt  = ggml_inkling2_rel_table(ctx, t_rb, t_R, t_Sink);
    ggml_tensor * out = ggml_inkling2_attn_rel(ctx, t_Q, t_Kc, t_Vc, rt, t_meta, nullptr, nullptr, t_Gate, 0, rel_ext, 0, 1);
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga, gf);

    // Upload K/V cache
    const size_t row_b = ggml_row_size(kv_t, D);
    std::vector<uint8_t> kbuf((size_t) Hk * kv_cap * row_b, 0), vbuf((size_t) Hk * kv_cap * row_b, 0);
    for (int h = 0; h < Hk; ++h) {
        for (int kp = 0; kp < kv_len; ++kp) {
            const float * ks = &K_all[((size_t) h * kv_len + kp) * D];
            const float * vs = &V_all[((size_t) h * kv_len + kp) * D];
            uint8_t * kd = kbuf.data() + ((size_t) h * kv_cap + kp) * row_b;
            uint8_t * vd = vbuf.data() + ((size_t) h * kv_cap + kp) * row_b;
            if (use_q8) {
                ggml_quantize_chunk(GGML_TYPE_Q8_0, ks, kd, 0, 1, D, nullptr);
                ggml_quantize_chunk(GGML_TYPE_Q8_0, vs, vd, 0, 1, D, nullptr);
            } else {
                auto * kh = reinterpret_cast<ggml_fp16_t *>(kd);
                auto * vh = reinterpret_cast<ggml_fp16_t *>(vd);
                for (int d = 0; d < D; ++d) {
                    kh[d] = ggml_fp32_to_fp16(ks[d]);
                    vh[d] = ggml_fp32_to_fp16(vs[d]);
                }
            }
        }
    }

    int32_t meta[4] = { pos0, kv_len, 0, kv_len };
    ggml_backend_tensor_set(t_Q, Q.data(), 0, Q.size() * sizeof(float));
    ggml_backend_tensor_set(t_Kc, kbuf.data(), 0, kbuf.size());
    ggml_backend_tensor_set(t_Vc, vbuf.data(), 0, vbuf.size());
    ggml_backend_tensor_set(t_rb, rel_bias.data(), 0, rel_bias.size() * sizeof(float));
    ggml_backend_tensor_set(t_R, R.data(), 0, R.size() * sizeof(float));
    ggml_backend_tensor_set(t_Sink, Sink.data(), 0, Sink.size() * sizeof(float));
    ggml_backend_tensor_set(t_Gate, Gate.data(), 0, Gate.size() * sizeof(float));
    ggml_backend_tensor_set(t_meta, meta, 0, sizeof(meta));
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> got(ref.size());
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    ggml_gallocr_free(ga);
    ggml_free(ctx);

    const float err = max_abs_diff(got, ref);
    const float tol = use_q8 ? 2e-2f : 2e-3f;
    std::printf("[test_inkling2_ops] attn_rel(%s, T=%d, pos0=%d) max_abs_err=%.3e (tol=%.1e)\n",
                use_q8 ? "Q8_0" : "F16", T, pos0, err, tol);
    return err < tol;
}

static bool test_sigmoid_topk(ggml_backend_t backend) {
    const int E = 128, K = 8, T = 4;
    const float scale = 8.0f;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> logits((size_t) E * T), bias(E);
    for (float & v : logits) v = dist(rng);
    for (float & v : bias) v = dist(rng) * 0.2f;

    std::vector<int32_t> ref_ids((size_t) K * T);
    std::vector<float> ref_wts((size_t) K * T);
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<float, int>> sc(E);
        std::vector<float> probs(E);
        for (int e = 0; e < E; ++e) {
            probs[e] = 1.0f / (1.0f + std::exp(-logits[t * E + e]));
            sc[e] = {probs[e] + bias[e], e};
        }
        std::partial_sort(sc.begin(), sc.begin() + K, sc.end(),
            [](auto a, auto b) { return a.first > b.first; });
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            ref_ids[t * K + k] = sc[k].second;
            sum += probs[sc[k].second];
        }
        float inv = scale / std::max(sum, 1e-20f);
        for (int k = 0; k < K; ++k) ref_wts[t * K + k] = probs[sc[k].second] * inv;
    }

    struct ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_l = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
    ggml_tensor * t_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
    ggml_set_input(t_l); ggml_set_input(t_b);
    ggml_tensor * t_ids = ggml_inkling2_sigmoid_topk_ids(ctx, t_l, t_b, K);
    ggml_tensor * t_wts = ggml_inkling2_sigmoid_topk_wts(ctx, t_l, t_ids, scale, 1e-20f);
    ggml_set_output(t_ids); ggml_set_output(t_wts);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_wts);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(t_l, logits.data(), 0, logits.size() * sizeof(float));
    ggml_backend_tensor_set(t_b, bias.data(), 0, bias.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);

    std::vector<int32_t> got_ids(ref_ids.size());
    std::vector<float> got_wts(ref_wts.size());
    ggml_backend_tensor_get(t_ids, got_ids.data(), 0, got_ids.size() * sizeof(int32_t));
    ggml_backend_tensor_get(t_wts, got_wts.data(), 0, got_wts.size() * sizeof(float));
    ggml_gallocr_free(ga);
    ggml_free(ctx);

    bool ids_ok = (got_ids == ref_ids);
    float err = max_abs_diff(got_wts, ref_wts);
    std::printf("[test_inkling2_ops] sigmoid_topk ids=%s wts_err=%.3e\n", ids_ok ? "EXACT" : "MISMATCH", err);
    return ids_ok && err < 1e-5f;
}

static bool test_dynamic_split_lut(ggml_backend_t backend) {
    const int E = 128, K = 8, T = 8, pct = 73;
    std::mt19937 rng(2026);
    std::uniform_int_distribution<int> dist(0, E - 1);
    std::vector<int32_t> sel((size_t) K * T);
    std::vector<int> freq(E, 0);
    for (int i = 0; i < K * T; ++i) {
        sel[i] = dist(rng);
        freq[sel[i]]++;
    }
    int n_unique = 0;
    for (int e = 0; e < E; ++e) if (freq[e] > 0) ++n_unique;
    const int expected_hot = (n_unique * pct + 99) / 100;

    struct ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_sel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
    ggml_set_input(t_sel);
    ggml_tensor * t_lut = ggml_inkling2_dynamic_split_lut(ctx, t_sel, E, pct);
    ggml_set_output(t_lut);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_lut);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(t_sel, sel.data(), 0, sel.size() * sizeof(int32_t));
    ggml_backend_graph_compute(backend, gf);

    std::vector<int32_t> got(E);
    ggml_backend_tensor_get(t_lut, got.data(), 0, got.size() * sizeof(int32_t));
    ggml_gallocr_free(ga);
    ggml_free(ctx);

    int got_hot = 0, min_hot_freq = 999, max_cold_freq = 0;
    bool ok = true;
    for (int e = 0; e < E; ++e) {
        if (got[e] >= 0) {
            if (got[e] != e || freq[e] == 0) ok = false;
            ++got_hot;
            min_hot_freq = std::min(min_hot_freq, freq[e]);
        } else if (freq[e] > 0) {
            max_cold_freq = std::max(max_cold_freq, freq[e]);
        }
    }
    ok &= (got_hot == expected_hot) && (min_hot_freq >= max_cold_freq);
    std::printf("[test_inkling2_ops] dynamic_split_lut unique=%d hot=%d/%d min_hot_f=%d max_cold_f=%d (%s)\n",
                n_unique, got_hot, expected_hot, min_hot_freq, max_cold_freq, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_dspark_topk(ggml_backend_t backend) {
    const int V = 200058, R = 256;
    std::mt19937 rng(31415);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> base(V), latent(R), fold_b(V);
    std::vector<ggml_fp16_t> fold_w((size_t) R * V);
    for (float & v : base) v = dist(rng);
    for (float & v : latent) v = dist(rng) * 0.2f;
    for (float & v : fold_b) v = dist(rng) * 0.1f;
    for (size_t i = 0; i < fold_w.size(); ++i) fold_w[i] = ggml_fp32_to_fp16(dist(rng) * 0.05f);
    // Plant a clear winner inside base_logits
    const int target_id = 123456;
    base[target_id] = 12.0f;

    struct ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, 1);
    ggml_tensor * t_lat  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, 1);
    ggml_tensor * t_fw   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, R, V);
    ggml_tensor * t_fb   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, V);
    ggml_set_input(t_base); ggml_set_input(t_lat); ggml_set_input(t_fw); ggml_set_input(t_fb);

    ggml_tensor * cands = ggml_inkling2_dspark_topk_cands(ctx, t_base, V);
    ggml_tensor * best  = ggml_inkling2_dspark_topk_score(ctx, ggml_view_1d(ctx, cands, 1024, 0), t_base, t_lat, t_fw, t_fb, 30.0f);
    ggml_set_output(best);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, best);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(t_base, base.data(), 0, base.size() * sizeof(float));
    ggml_backend_tensor_set(t_lat, latent.data(), 0, latent.size() * sizeof(float));
    ggml_backend_tensor_set(t_fw, fold_w.data(), 0, fold_w.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_fb, fold_b.data(), 0, fold_b.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);

    int32_t got_id = -1;
    ggml_backend_tensor_get(best, &got_id, 0, sizeof(int32_t));
    ggml_gallocr_free(ga);
    ggml_free(ctx);

    const bool ok = (got_id == target_id);
    std::printf("[test_inkling2_ops] dspark_topk got=%d expected=%d (%s)\n", got_id, target_id, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_dspark_markov_argmax(ggml_backend_t backend) {
    const int V = 200058, R = 256;
    std::mt19937 rng(27182);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> base(V), latent(R), fold_b(V), fold_w_f32((size_t) R * V);
    for (float & v : base) v = dist(rng);
    for (float & v : latent) v = dist(rng) * 0.25f;
    for (float & v : fold_b) v = dist(rng) * 0.1f;
    for (float & v : fold_w_f32) v = dist(rng) * 0.05f;
    const int target_id = 177777;
    for (int r = 0; r < R; ++r) fold_w_f32[(size_t) target_id * R + r] = latent[r] * 0.5f;
    base[target_id] = 6.0f;

    const size_t q8_row = ggml_row_size(GGML_TYPE_Q8_0, R);
    std::vector<uint8_t> fold_w_q8((size_t) V * q8_row);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, fold_w_f32.data(), fold_w_q8.data(), 0, V, R, nullptr);

    struct ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, 1);
    ggml_tensor * t_lat  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, 1);
    ggml_tensor * t_fw   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, R, V);
    ggml_tensor * t_fb   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, V);
    ggml_set_input(t_base); ggml_set_input(t_lat); ggml_set_input(t_fw); ggml_set_input(t_fb);

    ggml_tensor * best = ggml_inkling2_dspark_markov_argmax(ctx, t_base, t_lat, t_fw, t_fb, V);
    ggml_set_output(best);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, best);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(t_base, base.data(), 0, base.size() * sizeof(float));
    ggml_backend_tensor_set(t_lat, latent.data(), 0, latent.size() * sizeof(float));
    ggml_backend_tensor_set(t_fw, fold_w_q8.data(), 0, fold_w_q8.size());
    ggml_backend_tensor_set(t_fb, fold_b.data(), 0, fold_b.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);

    int32_t got_id = -1;
    ggml_backend_tensor_get(best, &got_id, 0, sizeof(int32_t));
    ggml_gallocr_free(ga);
    ggml_free(ctx);

    const bool ok = (got_id == target_id);
    std::printf("[test_inkling2_ops] dspark_markov_argmax(Q8_0) got=%d expected=%d (%s)\n", got_id, target_id, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_dspark_markov_top_cands(ggml_backend_t backend, bool use_q8, bool flat_tail = false) {
    const int V = 16384, R = 256;
    const float softcap = 30.0f;
    const float temp = 1.0f;
    std::mt19937 rng(use_q8 ? (flat_tail ? 54321 : 31415) : 27183);
    std::uniform_real_distribution<float> dist(flat_tail ? -2.0f : -6.0f, flat_tail ? 4.0f : 0.0f);
    std::vector<float> base(V), latent(R), fold_b(V), fold_w_f32((size_t) R * V);
    for (float & v : base) v = dist(rng);
    for (float & v : latent) v = dist(rng) * 0.10f;
    for (float & v : fold_b) v = dist(rng) * 0.05f;
    for (float & v : fold_w_f32) v = dist(rng) * 0.02f;
    // Plant 4 peaks: when flat_tail==true, >4000 background tokens sit within gmax - 12*temp
    // so adaptive histogram tightening must keep cnt <= 256 AND capture all 4 peaks.
    const int peaks[4] = {17, 4096, 9999, 16001};
    const float boost[4] = {flat_tail ? 11.0f : 15.0f,
                            flat_tail ? 10.4f : 13.5f,
                            flat_tail ? 9.9f  : 12.2f,
                            flat_tail ? 9.5f  : 11.1f};
    for (int p = 0; p < 4; ++p) base[(size_t) peaks[p]] = boost[p];

    const ggml_type fw_type = use_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    const size_t fw_row = ggml_row_size(fw_type, R);
    std::vector<uint8_t> fw_bytes((size_t) V * fw_row);
    std::vector<float> fw_deq((size_t) R * V);
    if (use_q8) {
        ggml_quantize_chunk(GGML_TYPE_Q8_0, fold_w_f32.data(), fw_bytes.data(), 0, V, R, nullptr);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(fw_bytes.data(), fw_deq.data(), (int64_t) V * R);
    } else {
        auto * f16_ptr = reinterpret_cast<ggml_fp16_t *>(fw_bytes.data());
        for (size_t i = 0; i < fw_deq.size(); ++i) {
            f16_ptr[i] = ggml_fp32_to_fp16(fold_w_f32[i]);
            fw_deq[i]  = ggml_fp16_to_fp32(f16_ptr[i]);
        }
    }

    auto round_bf16 = [](float x) {
        uint32_t bits = 0;
        std::memcpy(&bits, &x, sizeof(bits));
        bits = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    };
    std::vector<float> ref_logits(V);
    float ref_max = -INFINITY;
    for (int v = 0; v < V; ++v) {
        double dot = 0.0;
        for (int r = 0; r < R; ++r) dot += (double) fw_deq[(size_t) v * R + r] * (double) latent[r];
        float sc = round_bf16(base[(size_t) v] + (float) dot + fold_b[(size_t) v]);
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        ref_logits[(size_t) v] = sc;
        if (sc > ref_max) ref_max = sc;
    }
    double ref_Z = 0.0;
    for (int v = 0; v < V; ++v) {
        const float scaled = (ref_logits[(size_t) v] - ref_max) / temp;
        if (scaled > -40.0f) ref_Z += std::exp((double) scaled);
    }

    struct ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, 1);
    ggml_tensor * t_lat  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, 1);
    ggml_tensor * t_fw   = ggml_new_tensor_2d(ctx, fw_type, R, V);
    ggml_tensor * t_fb   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, V);
    ggml_set_input(t_base); ggml_set_input(t_lat); ggml_set_input(t_fw); ggml_set_input(t_fb);

    ggml_tensor * out = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 516);
    out->op = GGML_OP_INKLING2_OP;
    out->src[0] = t_base;
    out->src[1] = t_lat;
    out->src[2] = t_fw;
    out->src[3] = t_fb;
    out->op_params[0] = 46;
    out->op_params[1] = V;
    std::memcpy(&out->op_params[2], &softcap, sizeof(float));
    std::memcpy(&out->op_params[3], &temp, sizeof(float));
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(t_base, base.data(), 0, base.size() * sizeof(float));
    ggml_backend_tensor_set(t_lat, latent.data(), 0, latent.size() * sizeof(float));
    ggml_backend_tensor_set(t_fw, fw_bytes.data(), 0, fw_bytes.size());
    ggml_backend_tensor_set(t_fb, fold_b.data(), 0, fold_b.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);

    int32_t rc[516] = {};
    ggml_backend_tensor_get(out, rc, 0, sizeof(rc));
    ggml_gallocr_free(ga);
    ggml_free(ctx);

    const int cnt = rc[0];
    float gmax = 0.0f, got_Z = 0.0f;
    std::memcpy(&gmax, &rc[1], sizeof(float));
    std::memcpy(&got_Z, &rc[2], sizeof(float));
    float max_logit_err = std::fabs(gmax - ref_max);
    int found_peaks = 0;
    const int n_check = std::min(cnt, 256);
    for (int j = 0; j < n_check; ++j) {
        float lv = 0.0f;
        std::memcpy(&lv, &rc[4 + 2 * j], sizeof(float));
        const int32_t id = rc[4 + 2 * j + 1];
        if (id >= 0 && id < V) {
            max_logit_err = std::max(max_logit_err, std::fabs(lv - ref_logits[(size_t) id]));
            for (int p : peaks) if (id == p) ++found_peaks;
        } else {
            max_logit_err = 999.0f;
        }
    }
    const double z_rel_err = std::fabs((double) got_Z - ref_Z) / std::max(1e-6, ref_Z);
    const bool tight_ok = flat_tail ? (rc[3] == 1) : (rc[3] == 0);
    const bool ok = (cnt >= 4 && cnt <= 256 && found_peaks == 4 && tight_ok &&
                     max_logit_err < 2e-2f && z_rel_err < 2e-2);
    std::printf("[test_inkling2_ops] dspark_markov_top_cands(%s%s) cnt=%d tight=%d peaks=%d/4 logit_err=%.3e z_rel=%.3e (%s)\n",
                use_q8 ? "Q8_0" : "F16", flat_tail ? ",flat" : "",
                cnt, rc[3], found_peaks, max_logit_err, z_rel_err, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_moe_masked_sum(ggml_backend_t backend) {
    const int H = 2304, K = 8, T = 6;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> down((size_t) H * K * T), wsel((size_t) K * T), peer((size_t) H * T);
    std::vector<int32_t> msel((size_t) K * T);
    for (float & v : down) v = dist(rng);
    for (float & v : wsel) v = std::fabs(dist(rng));
    for (float & v : peer) v = dist(rng);
    for (int i = 0; i < K * T; ++i) msel[i] = (i % 3 == 0) ? -1 : (i % 128);

    std::vector<float> ref((size_t) H * T, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < H; ++e) {
            float acc = peer[(size_t) t * H + e];
            for (int k = 0; k < K; ++k) {
                if (msel[(size_t) t * K + k] >= 0) {
                    acc += wsel[(size_t) t * K + k] * down[((size_t) t * K + k) * H + e];
                }
            }
            ref[(size_t) t * H + e] = acc;
        }
    }

    struct ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_dn = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, K, T);
    ggml_tensor * t_ws = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    ggml_tensor * t_ms = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
    ggml_tensor * t_pr = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
    ggml_set_input(t_dn); ggml_set_input(t_ws); ggml_set_input(t_ms); ggml_set_input(t_pr);
    ggml_tensor * out = ggml_inkling2_moe_masked_sum(ctx, t_dn, t_ws, t_ms, t_pr, 0);
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(t_dn, down.data(), 0, down.size() * sizeof(float));
    ggml_backend_tensor_set(t_ws, wsel.data(), 0, wsel.size() * sizeof(float));
    ggml_backend_tensor_set(t_ms, msel.data(), 0, msel.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_pr, peer.data(), 0, peer.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> got(ref.size());
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    ggml_gallocr_free(ga);
    ggml_free(ctx);

    const float err = max_abs_diff(got, ref);
    std::printf("[test_inkling2_ops] moe_masked_sum max_abs_err=%.3e\n", err);
    return err < 1e-5f;
}

static bool test_sconv_kv_write_and_clip_r(ggml_backend_t backend) {
    // Verifies fused sconv_kv_write (4-warp LDS-tiled) matches separate sconv + kv_write,
    // and fused clip_r_rel_table matches separate clip_norm + rel_table!
    const int Hq = 24, Hk = 8, D = 128, C = Hk * D, T = 6, kv_cap = 64, d_rel = 16, rel_ext = 64;
    std::mt19937 rng(9876);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> x((size_t) C * T), w_st((size_t) 4 * C), st0((size_t) 3 * C);
    std::vector<float> r_raw((size_t) d_rel * Hq * T), r_cw((size_t) d_rel * Hq), rb((size_t) d_rel * rel_ext), sink((size_t) Hq * T);
    for (float & v : x) v = dist(rng);
    for (float & v : w_st) v = dist(rng) * 0.2f;
    for (float & v : st0) v = dist(rng);
    for (float & v : r_raw) v = dist(rng);
    for (float & v : r_cw) v = std::fabs(dist(rng)) + 0.5f;
    for (float & v : rb) v = dist(rng) * 0.2f;
    for (float & v : sink) v = dist(rng) * 0.5f;
    std::vector<int32_t> pos(T);
    for (int t = 0; t < T; ++t) pos[t] = 10 + t;

    struct ggml_init_params gp = { 128 * ggml_tensor_overhead() + ggml_graph_overhead() + 8192, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T);
    ggml_tensor * t_w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, C);
    ggml_tensor * t_st1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, C);
    ggml_tensor * t_st2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, C);
    ggml_tensor * t_kv1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, kv_cap, Hk);
    ggml_tensor * t_kv2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, kv_cap, Hk);
    ggml_tensor * t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * t_rr  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_rel * Hq, T);
    ggml_tensor * t_rcw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_rel, Hq);
    ggml_tensor * t_rb  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_rel, rel_ext);
    ggml_tensor * t_sk  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Hq, T);
    ggml_set_input(t_x); ggml_set_input(t_w); ggml_set_input(t_st1); ggml_set_input(t_st2);
    ggml_set_input(t_kv1); ggml_set_input(t_kv2); ggml_set_input(t_pos);
    ggml_set_input(t_rr); ggml_set_input(t_rcw); ggml_set_input(t_rb); ggml_set_input(t_sk);

    ggml_tensor * kc = ggml_inkling2_sconv(ctx, t_x, t_w, t_st1, t_st1, nullptr, 0, D, 1);
    ggml_tensor * d1 = ggml_inkling2_kv_write(ctx, kc, t_kv1, t_pos, D, Hk, 0, 0, 22.6f, 1e-6f);
    ggml_tensor * d2 = ggml_inkling2_sconv_kv_write(ctx, t_x, t_w, t_st2, t_st2, nullptr, t_kv2, t_pos, 0, D, Hk, 0, 0, 22.6f, 1e-6f, 1);

    ggml_tensor * r_cl = ggml_inkling2_clip_norm(ctx, t_rr, t_rcw, nullptr, d_rel, Hq, 0, 8.0f, 1e-6f, 0, 0.0f);
    ggml_tensor * rt1  = ggml_inkling2_rel_table(ctx, t_rb, r_cl, t_sk);
    ggml_tensor * rt2  = ggml_inkling2_clip_r_rel_table(ctx, t_rr, t_rcw, nullptr, t_rb, t_sk, d_rel, Hq, 8.0f, 1e-6f, 0, 0.0f);
    ggml_set_output(d1); ggml_set_output(d2); ggml_set_output(rt1); ggml_set_output(rt2);
    ggml_set_output(t_kv1); ggml_set_output(t_kv2);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, d1);
    ggml_build_forward_expand(gf, d2);
    ggml_build_forward_expand(gf, rt1);
    ggml_build_forward_expand(gf, rt2);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(t_x, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(t_w, w_st.data(), 0, w_st.size() * sizeof(float));
    ggml_backend_tensor_set(t_st1, st0.data(), 0, st0.size() * sizeof(float));
    ggml_backend_tensor_set(t_st2, st0.data(), 0, st0.size() * sizeof(float));
    ggml_backend_tensor_memset(t_kv1, 0, 0, ggml_nbytes(t_kv1));
    ggml_backend_tensor_memset(t_kv2, 0, 0, ggml_nbytes(t_kv2));
    ggml_backend_tensor_set(t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_rr, r_raw.data(), 0, r_raw.size() * sizeof(float));
    ggml_backend_tensor_set(t_rcw, r_cw.data(), 0, r_cw.size() * sizeof(float));
    ggml_backend_tensor_set(t_rb, rb.data(), 0, rb.size() * sizeof(float));
    ggml_backend_tensor_set(t_sk, sink.data(), 0, sink.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);

    std::vector<ggml_fp16_t> kv1((size_t) D * kv_cap * Hk), kv2((size_t) D * kv_cap * Hk);
    ggml_backend_tensor_get(t_kv1, kv1.data(), 0, kv1.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_get(t_kv2, kv2.data(), 0, kv2.size() * sizeof(ggml_fp16_t));
    std::vector<float> v_rt1((size_t)(rel_ext + 1) * Hq * T), v_rt2((size_t)(rel_ext + 1) * Hq * T);
    ggml_backend_tensor_get(rt1, v_rt1.data(), 0, v_rt1.size() * sizeof(float));
    ggml_backend_tensor_get(rt2, v_rt2.data(), 0, v_rt2.size() * sizeof(float));
    ggml_gallocr_free(ga);
    ggml_free(ctx);

    float kv_err = 0.0f;
    for (size_t i = 0; i < kv1.size(); ++i) {
        kv_err = std::max(kv_err, std::fabs(ggml_fp16_to_fp32(kv1[i]) - ggml_fp16_to_fp32(kv2[i])));
    }
    const float rt_err = max_abs_diff(v_rt1, v_rt2);
    std::printf("[test_inkling2_ops] sconv_kv_write err=%.3e clip_r_rel_table err=%.3e\n", kv_err, rt_err);
    return kv_err < 1e-4f && rt_err < 1e-5f;
}

static inline void test_set_op_i32(ggml_tensor * t, int idx, int32_t v) {
    std::memcpy(&t->op_params[idx], &v, sizeof(v));
}
static inline void test_set_op_f32(ggml_tensor * t, int idx, float v) {
    std::memcpy(&t->op_params[idx], &v, sizeof(v));
}

// Compare subop 28 to the two kernels it replaces, including untouched
// channels, in-place history, and every rollback prefix in the verify ring.
static bool test_time_parallel_epilogue(ggml_backend_t backend) {
    constexpr int H = 259, K = 8, offset = 5, channels = H + 12;
    std::mt19937 rng(249);
    std::uniform_real_distribution<float> dist(-0.9f, 0.9f);
    for (int T = 1; T <= 8; ++T) {
        for (int mode : {0, 1, 2}) {
            for (int peer_type : {0, 1, 2}) {
                auto * ctx = ggml_init({ggml_graph_overhead() + 64 * ggml_tensor_overhead(), nullptr, true});
                auto * down = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, K, T);
                auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K + 3, T);
                auto * masks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K + 1, T);
                auto * ws = ggml_view_2d(ctx, weights, K, T, weights->nb[1], sizeof(float));
                auto * ms = ggml_view_2d(ctx, masks, K, T, masks->nb[1], 0);
                auto * peer = peer_type ? ggml_new_tensor_2d(ctx, peer_type == 1 ? GGML_TYPE_F32 : GGML_TYPE_F16, H, T) : nullptr;
                auto * taps = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, H);
                auto * add = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H + (peer_type == 2 ? 3 : 0), T);
                auto * residual = ggml_view_2d(ctx, add, H, T, add->nb[1], 0);
                auto * live_a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, channels);
                auto * live_b = ggml_dup_tensor(ctx, live_a);
                auto * out_a = mode == 2 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, channels, T) : live_a;
                auto * out_b = mode == 2 ? ggml_dup_tensor(ctx, out_a) : live_b;
                auto * sum = ggml_inkling2_moe_masked_sum(ctx, down, ws, ms, peer, 0);
                auto * ref = ggml_inkling2_sconv_add(ctx, sum, taps, live_a, out_a, nullptr, residual, offset, 0, mode);
                auto * fused = ggml_dup_tensor(ctx, ref);
                fused->op = GGML_OP_INKLING2_OP;
                int src = 0;
                for (auto * t : {down, ws, ms, peer, taps, live_b, out_b, residual}) fused->src[src++] = t;
                test_set_op_i32(fused, 0, 28);
                test_set_op_i32(fused, 1, offset);
                test_set_op_i32(fused, 2, mode);
                auto * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, ref);
                ggml_build_forward_expand(gf, fused);
                auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                if (!buf) { ggml_free(ctx); return false; }
                for (auto * t : {down, weights, taps, add, live_a, peer}) {
                    if (!t) continue;
                    std::vector<float> data(ggml_nelements(t));
                    for (float & v : data) v = dist(rng);
                    if (t->type == GGML_TYPE_F16) {
                        std::vector<ggml_fp16_t> halfs(data.size());
                        ggml_fp32_to_fp16_row(data.data(), halfs.data(), data.size());
                        ggml_backend_tensor_set(t, halfs.data(), 0, ggml_nbytes(t));
                    } else {
                        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
                    }
                }
                ggml_backend_tensor_copy(live_a, live_b);
                if (mode == 2) {
                    ggml_backend_tensor_memset(out_a, 0x5a, 0, ggml_nbytes(out_a));
                    ggml_backend_tensor_memset(out_b, 0x5a, 0, ggml_nbytes(out_b));
                }
                auto equal = [](ggml_tensor * a, ggml_tensor * b) {
                    std::vector<uint8_t> av(ggml_nbytes(a)), bv(ggml_nbytes(b));
                    ggml_backend_tensor_get(a, av.data(), 0, av.size());
                    ggml_backend_tensor_get(b, bv.data(), 0, bv.size());
                    return av == bv;
                };
                bool ok = true;
                for (int pass = 0; pass < 4 && ok; ++pass) {
                    std::vector<int32_t> ids(ggml_nelements(masks));
                    for (size_t j = 0; j < ids.size(); ++j) {
                        ids[j] = pass == 1 || (pass != 0 && (j + pass) % 3 == 0) ? -1 : (int32_t) (j % K);
                    }
                    ggml_backend_tensor_set(masks, ids.data(), 0, ggml_nbytes(masks));
                    ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS &&
                        equal(ref, fused) && equal(live_a, live_b) && equal(out_a, out_b);
                }
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                if (!ok) {
                    std::fprintf(stderr, "post-conv mismatch T=%d mode=%d peer=%d\n", T, mode, peer_type);
                    return false;
                }
            }
        }
    }
    // Verify sequential T=1 decode matches batched T=4 verify bit-for-bit
    // with arbitrary weights, taps, and nonzero residuals.
    {
        constexpr int T = 4;
        auto * ctx = ggml_init({ggml_graph_overhead() * 2 + 64 * ggml_tensor_overhead(), nullptr, true});
        auto * down_b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, K, T);
        auto * w_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        auto * m_b = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
        auto * taps = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, H);
        auto * add_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
        auto * st_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, channels);
        auto * dst_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
        dst_b->op = GGML_OP_INKLING2_OP;
        dst_b->src[0] = down_b; dst_b->src[1] = w_b; dst_b->src[2] = m_b; dst_b->src[3] = nullptr;
        dst_b->src[4] = taps; dst_b->src[5] = st_b; dst_b->src[6] = st_b; dst_b->src[7] = add_b;
        test_set_op_i32(dst_b, 0, 28); test_set_op_i32(dst_b, 1, offset); test_set_op_i32(dst_b, 2, 1);

        auto * down_1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, K, 1);
        auto * w_1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        auto * m_1 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, 1);
        auto * add_1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 1);
        auto * st_1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, channels);
        auto * dst_1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 1);
        dst_1->op = GGML_OP_INKLING2_OP;
        dst_1->src[0] = down_1; dst_1->src[1] = w_1; dst_1->src[2] = m_1; dst_1->src[3] = nullptr;
        dst_1->src[4] = taps; dst_1->src[5] = st_1; dst_1->src[6] = st_1; dst_1->src[7] = add_1;
        test_set_op_i32(dst_1, 0, 28); test_set_op_i32(dst_1, 1, offset); test_set_op_i32(dst_1, 2, 1);

        auto * gf_b = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf_b, dst_b);
        auto * gf_1 = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf_1, dst_1);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) { ggml_free(ctx); return false; }

        std::vector<float> v_down((size_t) H * K * T), v_w((size_t) K * T), v_taps(4 * H),
                           v_add((size_t) H * T), v_st((size_t) 3 * channels);
        std::vector<int32_t> v_m((size_t) K * T);
        for (float & v : v_down) v = dist(rng);
        for (float & v : v_w) v = dist(rng);
        for (float & v : v_taps) v = dist(rng);
        for (float & v : v_add) v = dist(rng);
        for (float & v : v_st) v = dist(rng);
        for (size_t j = 0; j < v_m.size(); ++j) v_m[j] = (j % 5 == 0) ? -1 : (int32_t) (j % K);

        ggml_backend_tensor_set(down_b, v_down.data(), 0, ggml_nbytes(down_b));
        ggml_backend_tensor_set(w_b, v_w.data(), 0, ggml_nbytes(w_b));
        ggml_backend_tensor_set(m_b, v_m.data(), 0, ggml_nbytes(m_b));
        ggml_backend_tensor_set(taps, v_taps.data(), 0, ggml_nbytes(taps));
        ggml_backend_tensor_set(add_b, v_add.data(), 0, ggml_nbytes(add_b));
        ggml_backend_tensor_set(st_b, v_st.data(), 0, ggml_nbytes(st_b));
        ggml_backend_tensor_set(st_1, v_st.data(), 0, ggml_nbytes(st_1));

        bool ok = ggml_backend_graph_compute(backend, gf_b) == GGML_STATUS_SUCCESS;
        std::vector<uint8_t> out_b(ggml_nbytes(dst_b)), out_seq(ggml_nbytes(dst_b));
        if (ok) ggml_backend_tensor_get(dst_b, out_b.data(), 0, out_b.size());
        for (int t = 0; t < T && ok; ++t) {
            ggml_backend_tensor_set(down_1, v_down.data() + (size_t) t * H * K, 0, ggml_nbytes(down_1));
            ggml_backend_tensor_set(w_1, v_w.data() + (size_t) t * K, 0, ggml_nbytes(w_1));
            ggml_backend_tensor_set(m_1, v_m.data() + (size_t) t * K, 0, ggml_nbytes(m_1));
            ggml_backend_tensor_set(add_1, v_add.data() + (size_t) t * H, 0, ggml_nbytes(add_1));
            ok = ggml_backend_graph_compute(backend, gf_1) == GGML_STATUS_SUCCESS;
            if (ok) {
                ggml_backend_tensor_get(dst_1, out_seq.data() + (size_t) t * H * sizeof(float),
                                        0, (size_t) H * sizeof(float));
            }
        }
        std::vector<uint8_t> sb_end(ggml_nbytes(st_b)), s1_end(ggml_nbytes(st_1));
        if (ok) {
            ggml_backend_tensor_get(st_b, sb_end.data(), 0, sb_end.size());
            ggml_backend_tensor_get(st_1, s1_end.data(), 0, s1_end.size());
            ok = (out_b == out_seq) && (sb_end == s1_end);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (!ok) {
            std::fprintf(stderr, "post-conv sequential T=1 vs batched T=4 mismatch\n");
            return false;
        }
    }
    return true;
}

// ─── 2DSD Unit Test 1: Tree SConv + Tree KV Write + Tree Attention + Tree Commit ──
static bool test_2dsd_tree_ops(ggml_backend_t backend, bool q8_kv) {
    const int Hq = 24, Hk = 8, D = 128, P = 2, S_max = 16, prefix_cap = 64;
    const int kv_sz = Hk * D;
    const int s_ch = 2 * kv_sz + 128; // K + V + tiny post-conv slice
    const int pref_len = 5;
    const int path_w = 8;
    const int m_stride = 11 + path_w;
    const int rel_ext = 32;
    const float qk_clip = 22.627417f;
    const float eps = 1e-6f;

    // 4-node tree on plane 1: prefix [0..4], then n0(slot 2, pos 5) -> n1(slot 5, pos 6) -> n2(slot 7, pos 7),
    // plus fork n1_alt(slot 9, pos 6, parent=n0). All 4 advance in ONE call!
    const int T = 4;
    const int slots[T] = { 2, 5, 7, 9 };
    const int poss[T]  = { 5, 6, 7, 6 };

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> x_k((size_t) kv_sz * T), x_v((size_t) kv_sz * T);
    std::vector<float> wk((size_t) 4 * kv_sz), wv((size_t) 4 * kv_sz);
    std::vector<float> pc((size_t) 3 * s_ch * P, 0.0f);
    std::vector<float> q_in((size_t) D * Hq * T), rt_in((size_t) (rel_ext + 1) * Hq * T), gate_in((size_t) D * Hq * T);
    for (float & v : x_k) v = dist(rng);
    for (float & v : x_v) v = dist(rng);
    for (float & v : wk) v = dist(rng) * 0.2f;
    for (float & v : wv) v = dist(rng) * 0.2f;
    for (float & v : pc) v = dist(rng) * 0.5f;
    for (float & v : q_in) v = dist(rng) * 0.5f;
    for (float & v : rt_in) v = dist(rng) * 0.2f;
    for (float & v : gate_in) v = dist(rng);

    // Pack tree meta for all 4 rows on plane 1
    std::vector<int32_t> meta((size_t) m_stride * T, -1);
    auto set_row = [&](int r, int slot, int pos, int hr0, int hr1, int hr2, int hs0, int hs1, int hs2, std::vector<int> path) {
        int32_t * mt = meta.data() + (size_t) r * m_stride;
        mt[0] = slot; mt[1] = pos; mt[2] = 1; mt[3] = 0; mt[4] = 0;
        mt[5] = hr0; mt[6] = hr1; mt[7] = hr2;
        mt[8] = hs0; mt[9] = hs1; mt[10] = hs2;
        for (size_t e = 0; e < path.size(); ++e) mt[11 + e] = path[e];
    };
    set_row(0, 2, 5, -1, -1, -1, -1, -2, -3, {2});
    set_row(1, 5, 6, -1, -1,  0, -2, -3,  2, {2, 5});
    set_row(2, 7, 7, -1,  0,  1, -3,  2,  5, {2, 5, 7});
    set_row(3, 9, 6, -1, -1,  0, -2, -3,  2, {2, 9});

    // Build GPU graph: TREE_SCONV_KV_WRITE (K & V) -> TREE_ATTN_REL -> TREE_COMMIT [slot 2, 5, 7]
    const ggml_type kv_t = q8_kv ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;

    // Persistent state buffers (allocated once on backend, shared across advance + commit graphs)
    struct ggml_init_params sgp = { 16 * ggml_tensor_overhead() + 4096, nullptr, true };
    ggml_context * sctx = ggml_init(sgp);
    ggml_tensor * t_pc = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, 3, s_ch, P);
    ggml_tensor * t_tc = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, s_ch, S_max, P);
    ggml_tensor * t_pk = ggml_new_tensor_4d(sctx, kv_t, D, prefix_cap, Hk, P);
    ggml_tensor * t_pv = ggml_new_tensor_4d(sctx, kv_t, D, prefix_cap, Hk, P);
    ggml_tensor * t_tk = ggml_new_tensor_4d(sctx, kv_t, D, S_max, Hk, P);
    ggml_tensor * t_tv = ggml_new_tensor_4d(sctx, kv_t, D, S_max, Hk, P);
    ggml_backend_buffer_t sbuf = ggml_backend_alloc_ctx_tensors(sctx, backend);

    struct ggml_init_params gp = { 64 * ggml_tensor_overhead() + 2 * ggml_graph_overhead() + (1 << 20), nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_xk   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_sz, T);
    ggml_tensor * t_xv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_sz, T);
    ggml_tensor * t_wk   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kv_sz);
    ggml_tensor * t_wv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kv_sz);
    ggml_tensor * t_meta = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, m_stride, T);
    ggml_tensor * t_plen = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor * t_q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hq, T);
    ggml_tensor * t_rt   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rel_ext + 1, Hq, T);
    ggml_tensor * t_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * Hq, T);
    ggml_tensor * t_csl  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    ggml_tensor * t_cmt  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);

    ggml_set_input(t_xk); ggml_set_input(t_xv); ggml_set_input(t_wk); ggml_set_input(t_wv);
    ggml_set_input(t_meta); ggml_set_input(t_plen);
    ggml_set_input(t_q); ggml_set_input(t_rt); ggml_set_input(t_gate);
    ggml_set_input(t_csl); ggml_set_input(t_cmt);

    ggml_tensor * dep_k = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    dep_k->op = GGML_OP_INKLING2_OP;
    dep_k->src[0] = t_xk; dep_k->src[1] = t_wk; dep_k->src[2] = t_pc; dep_k->src[3] = t_tc;
    dep_k->src[4] = t_meta; dep_k->src[5] = nullptr; dep_k->src[6] = t_tk;
    test_set_op_i32(dep_k, 0, 45); test_set_op_i32(dep_k, 1, 0); test_set_op_i32(dep_k, 2, D);
    test_set_op_i32(dep_k, 3, Hk); test_set_op_i32(dep_k, 4, 0); test_set_op_i32(dep_k, 5, m_stride);
    test_set_op_f32(dep_k, 6, qk_clip); test_set_op_f32(dep_k, 7, eps);

    ggml_tensor * dep_v = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    dep_v->op = GGML_OP_INKLING2_OP;
    dep_v->src[0] = t_xv; dep_v->src[1] = t_wv; dep_v->src[2] = t_pc; dep_v->src[3] = t_tc;
    dep_v->src[4] = t_meta; dep_v->src[5] = nullptr; dep_v->src[6] = t_tv; dep_v->src[7] = dep_k;
    test_set_op_i32(dep_v, 0, 45); test_set_op_i32(dep_v, 1, kv_sz); test_set_op_i32(dep_v, 2, D);
    test_set_op_i32(dep_v, 3, Hk); test_set_op_i32(dep_v, 4, 1); test_set_op_i32(dep_v, 5, m_stride);
    test_set_op_f32(dep_v, 6, qk_clip); test_set_op_f32(dep_v, 7, eps);

    ggml_tensor * attn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * Hq, T);
    attn->op = GGML_OP_INKLING2_OP;
    attn->src[0] = t_q; attn->src[1] = t_pk; attn->src[2] = t_pv; attn->src[3] = t_tk; attn->src[4] = t_tv;
    attn->src[5] = t_rt; attn->src[6] = t_meta; attn->src[7] = t_plen; attn->src[8] = t_gate; attn->src[9] = dep_v;
    test_set_op_i32(attn, 0, 35); test_set_op_i32(attn, 1, 0); test_set_op_i32(attn, 2, rel_ext);
    test_set_op_i32(attn, 3, m_stride); test_set_op_i32(attn, 4, path_w);
    ggml_set_output(attn);

    // Also verify TREE_SCONV standalone on row 0..3 with addend
    ggml_tensor * sc_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_sz, T);
    sc_out->op = GGML_OP_INKLING2_OP;
    sc_out->src[0] = t_xk; sc_out->src[1] = t_wk; sc_out->src[2] = t_pc; sc_out->src[3] = t_tc;
    sc_out->src[4] = t_meta; sc_out->src[5] = nullptr; sc_out->src[6] = t_xv;
    test_set_op_i32(sc_out, 0, 44); test_set_op_i32(sc_out, 1, 0); test_set_op_i32(sc_out, 2, 0);
    test_set_op_i32(sc_out, 3, m_stride);
    ggml_set_output(sc_out);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, attn);
    ggml_build_forward_expand(gf, sc_out);

    // Seed non-zero prefix K/V for positions [0..pref_len-1] on plane 1!
    std::vector<float> pref_k_f32((size_t) D * pref_len * Hk);
    std::vector<float> pref_v_f32((size_t) D * pref_len * Hk);
    for (float & v : pref_k_f32) v = dist(rng) * 0.5f;
    for (float & v : pref_v_f32) v = dist(rng) * 0.5f;

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(t_xk, x_k.data(), 0, x_k.size() * sizeof(float));
    ggml_backend_tensor_set(t_xv, x_v.data(), 0, x_v.size() * sizeof(float));
    ggml_backend_tensor_set(t_wk, wk.data(), 0, wk.size() * sizeof(float));
    ggml_backend_tensor_set(t_wv, wv.data(), 0, wv.size() * sizeof(float));
    ggml_backend_tensor_set(t_pc, pc.data(), 0, pc.size() * sizeof(float));
    ggml_backend_tensor_memset(t_tc, 0, 0, ggml_nbytes(t_tc));
    ggml_backend_tensor_memset(t_pk, 0, 0, ggml_nbytes(t_pk));
    ggml_backend_tensor_memset(t_pv, 0, 0, ggml_nbytes(t_pv));
    ggml_backend_tensor_memset(t_tk, 0, 0, ggml_nbytes(t_tk));
    ggml_backend_tensor_memset(t_tv, 0, 0, ggml_nbytes(t_tv));

    const size_t row_bytes = ggml_row_size(kv_t, D);
    for (int h = 0; h < Hk; ++h) {
        std::vector<uint8_t> kb((size_t) pref_len * row_bytes), vb((size_t) pref_len * row_bytes);
        if (q8_kv) {
            ggml_quantize_chunk(GGML_TYPE_Q8_0, pref_k_f32.data() + (size_t) h * pref_len * D, kb.data(), 0, pref_len, D, nullptr);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, pref_v_f32.data() + (size_t) h * pref_len * D, vb.data(), 0, pref_len, D, nullptr);
        } else {
            ggml_fp32_to_fp16_row(pref_k_f32.data() + (size_t) h * pref_len * D, reinterpret_cast<ggml_fp16_t *>(kb.data()), pref_len * D);
            ggml_fp32_to_fp16_row(pref_v_f32.data() + (size_t) h * pref_len * D, reinterpret_cast<ggml_fp16_t *>(vb.data()), pref_len * D);
        }
        const size_t off = (size_t) 1 * t_pk->nb[3] + (size_t) h * t_pk->nb[2];
        ggml_backend_tensor_set(t_pk, kb.data(), off, kb.size());
        ggml_backend_tensor_set(t_pv, vb.data(), off, vb.size());
    }

    ggml_backend_tensor_set(t_meta, meta.data(), 0, meta.size() * sizeof(int32_t));
    int32_t pl = pref_len;
    ggml_backend_tensor_set(t_plen, &pl, 0, sizeof(pl));
    ggml_backend_tensor_set(t_q, q_in.data(), 0, q_in.size() * sizeof(float));
    ggml_backend_tensor_set(t_rt, rt_in.data(), 0, rt_in.size() * sizeof(float));
    ggml_backend_tensor_set(t_gate, gate_in.data(), 0, gate_in.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> got_sc((size_t) kv_sz * T);
    std::vector<float> got_attn((size_t) D * Hq * T);
    ggml_backend_tensor_get(sc_out, got_sc.data(), 0, got_sc.size() * sizeof(float));
    ggml_backend_tensor_get(attn, got_attn.data(), 0, got_attn.size() * sizeof(float));

    // Reference CPU check for TREE_SCONV + addend AND exact CPU oracle for TREE_ATTN_REL!
    const float inv_sqrt5 = 1.0f / std::sqrt(5.0f);
    std::vector<float> ref_sc((size_t) kv_sz * T);
    std::vector<float> tree_k_ref((size_t) kv_sz * T), tree_v_ref((size_t) kv_sz * T);
    auto conv_row = [&](int r, const std::vector<int> & chain_rows, const std::vector<float> & x_src,
                        const std::vector<float> & w_src, int chan_off, std::vector<float> & dst_row,
                        const float * add_row) {
        dst_row.resize(kv_sz);
        for (int c = 0; c < kv_sz; ++c) {
            const float * pbase = pc.data() + ((size_t) 1 * s_ch + chan_off + c) * 3;
            float h[3] = { pbase[0], pbase[1], pbase[2] };
            for (int cr : chain_rows) {
                h[0] = h[1]; h[1] = h[2]; h[2] = x_src[(size_t) cr * kv_sz + c];
            }
            const float cur = x_src[(size_t) r * kv_sz + c];
            const float * wc = w_src.data() + (size_t) c * 4;
            float y = (cur + wc[0] * h[0] + wc[1] * h[1] + wc[2] * h[2] + wc[3] * cur) * inv_sqrt5;
            if (add_row) y += add_row[c];
            dst_row[c] = y;
        }
    };
    const std::vector<std::vector<int>> chains = { {}, {0}, {0, 1}, {0} };
    for (int r = 0; r < T; ++r) {
        std::vector<float> tmp, tk_r, tv_r;
        conv_row(r, chains[r], x_k, wk, 0, tmp, x_v.data() + (size_t) r * kv_sz);
        std::memcpy(ref_sc.data() + (size_t) r * kv_sz, tmp.data(), (size_t) kv_sz * sizeof(float));
        conv_row(r, chains[r], x_k, wk, 0, tk_r, nullptr);
        conv_row(r, chains[r], x_v, wv, kv_sz, tv_r, nullptr);
        for (int h = 0; h < Hk; ++h) {
            float kss = 0.0f, vss = 0.0f;
            for (int d = 0; d < D; ++d) {
                kss += tk_r[h * D + d] * tk_r[h * D + d];
                vss += tv_r[h * D + d] * tv_r[h * D + d];
            }
            const float km = std::min(1.0f, qk_clip / (std::sqrt(kss) + eps));
            const float vm = 1.0f / std::sqrt(vss / (float) D + eps);
            for (int d = 0; d < D; ++d) {
                tree_k_ref[(size_t) r * kv_sz + h * D + d] = tk_r[h * D + d] * km;
                tree_v_ref[(size_t) r * kv_sz + h * D + d] = tv_r[h * D + d] * vm;
            }
        }
    }
    const float sc_err = max_abs_diff(got_sc, ref_sc);

    // Exact FP32 CPU attention reference (prefix[0..4] + tree path per row, zero-sink, rel_table, sigmoid gate)
    const std::vector<std::vector<int>> paths = { {0}, {0, 1}, {0, 1, 2}, {0, 3} };
    const float inv_sqrt128 = 1.0f / std::sqrt(128.0f);
    const int gqa = Hq / Hk;
    std::vector<float> ref_attn((size_t) D * Hq * T, 0.0f);
    for (int r = 0; r < T; ++r) {
        const int q_pos = poss[r];
        for (int h = 0; h < Hq; ++h) {
            const int kh = h / gqa;
            const float * qp = q_in.data() + ((size_t) r * Hq + h) * D;
            const float * rtp = rt_in.data() + ((size_t) r * Hq + h) * (rel_ext + 1);
            const float * gp = gate_in.data() + ((size_t) r * Hq + h) * D;

            std::vector<float> scores;
            std::vector<const float *> vptrs;
            scores.push_back(0.0f); // zero-sink virtual key
            vptrs.push_back(nullptr);
            for (int kp = 0; kp <= q_pos; ++kp) {
                const float * kptr = (kp < pref_len)
                    ? (pref_k_f32.data() + ((size_t) kh * pref_len + kp) * D)
                    : (tree_k_ref.data() + (size_t) paths[r][kp - pref_len] * kv_sz + kh * D);
                const float * vptr = (kp < pref_len)
                    ? (pref_v_f32.data() + ((size_t) kh * pref_len + kp) * D)
                    : (tree_v_ref.data() + (size_t) paths[r][kp - pref_len] * kv_sz + kh * D);
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += qp[d] * inv_sqrt128 * kptr[d];
                scores.push_back(dot + rtp[std::min(q_pos - kp, rel_ext)]);
                vptrs.push_back(vptr);
            }
            float mx = scores[0];
            for (float s : scores) mx = std::max(mx, s);
            float denom = 0.0f;
            for (float & s : scores) { s = std::exp(s - mx); denom += s; }
            float * op = ref_attn.data() + ((size_t) r * Hq + h) * D;
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (size_t i = 0; i < scores.size(); ++i) {
                    if (vptrs[i]) acc += (scores[i] / denom) * vptrs[i][d];
                }
                op[d] = acc * (1.0f / (1.0f + std::exp(-gp[d])));
            }
        }
    }
    const float attn_err = max_abs_diff(got_attn, ref_attn);
    const float attn_tol = q8_kv ? 2.0e-2f : 2.0e-3f;

    // Verify fork isolation between row 1 (slot 5) and row 3 (slot 9)
    float fork_diff = 0.0f;
    for (int i = 0; i < D * Hq; ++i) {
        fork_diff = std::max(fork_diff, std::fabs(got_attn[(size_t) 1 * D * Hq + i] - got_attn[(size_t) 3 * D * Hq + i]));
    }

    // Now test TREE_COMMIT of slots {2, 5, 7} into prefix positions {5, 6, 7}
    ggml_tensor * cmt_op = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    cmt_op->op = GGML_OP_INKLING2_OP;
    cmt_op->src[0] = t_pk; cmt_op->src[1] = t_pv; cmt_op->src[2] = t_tk; cmt_op->src[3] = t_tv;
    cmt_op->src[4] = t_pc; cmt_op->src[5] = t_tc; cmt_op->src[6] = t_csl; cmt_op->src[7] = t_cmt;
    test_set_op_i32(cmt_op, 0, 36); test_set_op_i32(cmt_op, 1, 0);
    ggml_cgraph * gf_c = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf_c, cmt_op);
    ggml_gallocr_t ga_c = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga_c, gf_c);
    int32_t csl[4] = { 2, 5, 7, 0 };
    int32_t cmt[2] = { pref_len, 3 };
    ggml_backend_tensor_set(t_csl, csl, 0, sizeof(csl));
    ggml_backend_tensor_set(t_cmt, cmt, 0, sizeof(cmt));
    ggml_backend_graph_compute(backend, gf_c);

    // Verify prefix_conv shifted to {row 0, row 1, row 2} AND prefix_k/v match tree_k/v bit-for-bit!
    std::vector<float> got_pc(pc.size());
    ggml_backend_tensor_get(t_pc, got_pc.data(), 0, got_pc.size() * sizeof(float));
    float cmt_conv_err = 0.0f;
    for (int c = 0; c < kv_sz; ++c) {
        const float * p1 = got_pc.data() + ((size_t) 1 * s_ch + c) * 3;
        cmt_conv_err = std::max(cmt_conv_err, std::fabs(p1[0] - x_k[(size_t) 0 * kv_sz + c]));
        cmt_conv_err = std::max(cmt_conv_err, std::fabs(p1[1] - x_k[(size_t) 1 * kv_sz + c]));
        cmt_conv_err = std::max(cmt_conv_err, std::fabs(p1[2] - x_k[(size_t) 2 * kv_sz + c]));
    }
    bool cmt_kv_exact = true;
    std::vector<uint8_t> pk_row(row_bytes), tk_row(row_bytes);
    for (int i = 0; i < 3; ++i) {
        for (int h = 0; h < Hk; ++h) {
            const size_t p_off = (size_t) 1 * t_pk->nb[3] + (size_t) h * t_pk->nb[2] + (size_t) (pref_len + i) * t_pk->nb[1];
            const size_t t_off = (size_t) 1 * t_tk->nb[3] + (size_t) h * t_tk->nb[2] + (size_t) csl[i] * t_tk->nb[1];
            ggml_backend_tensor_get(t_pk, pk_row.data(), p_off, row_bytes);
            ggml_backend_tensor_get(t_tk, tk_row.data(), t_off, row_bytes);
            if (pk_row != tk_row) cmt_kv_exact = false;
        }
    }

    ggml_gallocr_free(ga_c);
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    ggml_backend_buffer_free(sbuf);
    ggml_free(sctx);

    std::printf("[test_inkling2_ops] 2dsd_tree(%s) sconv_err=%.3e attn_err=%.3e (tol=%.1e) cmt_conv_err=%.3e cmt_kv=%s fork_diff=%.3f\n",
                q8_kv ? "Q8_0" : "F16", sc_err, attn_err, attn_tol, cmt_conv_err, cmt_kv_exact ? "EXACT" : "DIFF", fork_diff);
    return sc_err < 1e-5f && attn_err < attn_tol && cmt_conv_err < 1e-6f && cmt_kv_exact && fork_diff > 1e-4f;
}

// ─── 2DSD Unit Test 2: Flagged Loop Controller + Padding Router + Vanilla Markov + Conf + Mask ──
static bool test_2dsd_drafter_and_flags(ggml_backend_t backend) {
    const int H = 256, R = 256, V = 4096, L = 3, B = 8, S_b = 8, pref_len = 13;
    const int kv_span = 64;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. Batched Vanilla Markov (Q8_0) + Confidence Head + Draft Mask
    std::vector<float> base((size_t) V * L), w1_f32((size_t) R * V), w2_f32((size_t) R * V);
    std::vector<float> h_spec((size_t) H * L), conf_w((size_t) (H + R)), conf_b = { -0.25f };
    for (float & v : base) v = dist(rng);
    for (float & v : w1_f32) v = dist(rng) * 0.5f;
    for (float & v : w2_f32) v = dist(rng) * 0.5f;
    for (float & v : h_spec) v = dist(rng);
    for (float & v : conf_w) v = dist(rng) * 0.1f;

    std::vector<ggml_fp16_t> w1_f16(w1_f32.size());
    for (size_t i = 0; i < w1_f32.size(); ++i) w1_f16[i] = ggml_fp32_to_fp16(w1_f32[i]);
    const size_t q8_bytes = (size_t) V * ggml_row_size(GGML_TYPE_Q8_0, R);
    std::vector<uint8_t> w2_q8(q8_bytes);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, w2_f32.data(), w2_q8.data(), 0, V, R, nullptr);

    // Dequantize w2_q8 for exact CPU oracle
    std::vector<float> w2_deq((size_t) R * V);
    const auto * traits_q8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const size_t q8_row = ggml_row_size(GGML_TYPE_Q8_0, R);
    for (int v = 0; v < V; ++v) traits_q8->to_float(w2_q8.data() + (size_t) v * q8_row, w2_deq.data() + (size_t) v * R, R);

    int32_t prev_tok[L] = { 17, 1024, 4090 };
    int32_t ref_tok[L] = {};
    float   ref_conf[L] = {};
    for (int l = 0; l < L; ++l) {
        float best_v = -1e30f;
        int32_t best_i = 0;
        for (int v = 0; v < V; ++v) {
            float dot = 0.0f;
            for (int r = 0; r < R; ++r) {
                dot += ggml_fp16_to_fp32(w1_f16[(size_t) prev_tok[l] * R + r]) * w2_deq[(size_t) v * R + r];
            }
            const float sc = base[(size_t) l * V + v] + dot;
            if (sc > best_v || (sc == best_v && v < best_i)) { best_v = sc; best_i = v; }
        }
        ref_tok[l] = best_i;

        float acc = conf_b[0];
        for (int i = 0; i < H; ++i) acc += h_spec[(size_t) l * H + i] * conf_w[i];
        for (int r = 0; r < R; ++r) acc += ggml_fp16_to_fp32(w1_f16[(size_t) prev_tok[l] * R + r]) * conf_w[H + r];
        ref_conf[l] = 1.0f / (1.0f + std::exp(-acc));
    }

    // 2. Flagged LOOP_CTRL_POST (rows 0,2 pass-0 => FLAG_LATER=0; rows 1,3 pass-1 => FLAG_LATER=1)
    const int T_f = 4;
    std::vector<float> cur_f((size_t) H * T_f), msg_f((size_t) H * T_f), gf_f((size_t) 2 * H * T_f), nw_f(H);
    for (float & v : cur_f) v = dist(rng);
    for (float & v : msg_f) v = dist(rng);
    for (float & v : gf_f)  v = dist(rng) * 0.5f;
    for (float & v : nw_f)  v = std::fabs(dist(rng)) + 0.5f;
    int32_t lc_flags[T_f] = { 0, 1, 0, 1 };

    struct ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead() + (1 << 20), nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, L);
    ggml_tensor * t_prev = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, L);
    ggml_tensor * t_w1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, R, V);
    ggml_tensor * t_w2   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, R, V);
    ggml_tensor * t_hs   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, L);
    ggml_tensor * t_cw   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H + R);
    ggml_tensor * t_cb   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * t_dm   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3 + L);
    ggml_tensor * t_cur  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T_f);
    ggml_tensor * t_msg  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T_f);
    ggml_tensor * t_gf   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * H, T_f);
    ggml_tensor * t_nw   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor * t_flg  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T_f);
    // 3. Padding-aware FUSED_ROUTER_Q8_TOPK (rows 2,3 flagged as padding -> copy row 0!)
    const int n_exp = 128, top_k = 8;
    std::vector<float> r_logits((size_t) n_exp * T_f), r_bias(n_exp, 0.0f);
    for (float & v : r_logits) v = dist(rng);
    int32_t r_flags[T_f] = { 0, 0, 2, 2 };
    ggml_tensor * t_rl   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_exp, T_f);
    ggml_tensor * t_rb   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_exp);
    ggml_tensor * t_rflg = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T_f);
    ggml_set_input(t_base); ggml_set_input(t_prev); ggml_set_input(t_w1); ggml_set_input(t_w2);
    ggml_set_input(t_hs); ggml_set_input(t_cw); ggml_set_input(t_cb); ggml_set_input(t_dm);
    ggml_set_input(t_cur); ggml_set_input(t_msg); ggml_set_input(t_gf); ggml_set_input(t_nw); ggml_set_input(t_flg);
    ggml_set_input(t_rl); ggml_set_input(t_rb); ggml_set_input(t_rflg);

    ggml_tensor * out_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, L);
    out_tok->op = GGML_OP_INKLING2_OP;
    out_tok->src[0] = t_base; out_tok->src[1] = t_prev; out_tok->src[2] = t_w1; out_tok->src[3] = t_w2;
    test_set_op_i32(out_tok, 0, 37); test_set_op_i32(out_tok, 1, V);

    ggml_tensor * out_conf = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, L);
    out_conf->op = GGML_OP_INKLING2_OP;
    out_conf->src[0] = t_hs; out_conf->src[1] = t_prev; out_conf->src[2] = t_w1; out_conf->src[3] = t_cw; out_conf->src[4] = t_cb;
    test_set_op_i32(out_conf, 0, 38);

    ggml_tensor * out_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv_span, B * L);
    out_mask->op = GGML_OP_INKLING2_OP;
    out_mask->src[0] = t_dm;
    test_set_op_i32(out_mask, 0, 39); test_set_op_i32(out_mask, 1, B);

    ggml_tensor * out_lc = ggml_inkling2_loop_ctrl_post(ctx, t_cur, t_msg, t_gf, t_nw, 1e-6f);
    out_lc->src[4] = t_flg;

    ggml_tensor * out_rt = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, top_k, T_f, 3);
    out_rt->op = GGML_OP_INKLING2_OP;
    out_rt->src[0] = t_rl; out_rt->src[1] = nullptr; out_rt->src[2] = t_rb; out_rt->src[3] = t_rflg;
    test_set_op_i32(out_rt, 0, 24); test_set_op_i32(out_rt, 1, top_k);
    test_set_op_f32(out_rt, 2, 1.0f); test_set_op_f32(out_rt, 3, 1e-20f); test_set_op_i32(out_rt, 4, 74);

    ggml_set_output(out_tok); ggml_set_output(out_conf); ggml_set_output(out_mask); ggml_set_output(out_lc); ggml_set_output(out_rt);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_tok);
    ggml_build_forward_expand(gf, out_conf);
    ggml_build_forward_expand(gf, out_mask);
    ggml_build_forward_expand(gf, out_lc);
    ggml_build_forward_expand(gf, out_rt);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(t_base, base.data(), 0, base.size() * sizeof(float));
    ggml_backend_tensor_set(t_prev, prev_tok, 0, sizeof(prev_tok));
    ggml_backend_tensor_set(t_w1, w1_f16.data(), 0, w1_f16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_w2, w2_q8.data(), 0, w2_q8.size());
    ggml_backend_tensor_set(t_hs, h_spec.data(), 0, h_spec.size() * sizeof(float));
    ggml_backend_tensor_set(t_cw, conf_w.data(), 0, conf_w.size() * sizeof(float));
    ggml_backend_tensor_set(t_cb, conf_b.data(), 0, sizeof(float));
    int32_t dmeta[3 + L] = { pref_len, L, S_b, 5, 0, 3 };
    ggml_backend_tensor_set(t_dm, dmeta, 0, sizeof(dmeta));
    ggml_backend_tensor_set(t_cur, cur_f.data(), 0, cur_f.size() * sizeof(float));
    ggml_backend_tensor_set(t_msg, msg_f.data(), 0, msg_f.size() * sizeof(float));
    ggml_backend_tensor_set(t_gf,  gf_f.data(),  0, gf_f.size() * sizeof(float));
    ggml_backend_tensor_set(t_nw,  nw_f.data(),  0, nw_f.size() * sizeof(float));
    ggml_backend_tensor_set(t_flg, lc_flags, 0, sizeof(lc_flags));
    ggml_backend_tensor_set(t_rl,  r_logits.data(), 0, r_logits.size() * sizeof(float));
    ggml_backend_tensor_set(t_rb,  r_bias.data(),   0, r_bias.size() * sizeof(float));
    ggml_backend_tensor_set(t_rflg, r_flags, 0, sizeof(r_flags));
    ggml_backend_graph_compute(backend, gf);

    int32_t got_tok[L] = {};
    float got_conf[L] = {};
    std::vector<ggml_fp16_t> got_mask((size_t) kv_span * B * L);
    std::vector<float> got_lc((size_t) H * T_f);
    std::vector<int32_t> got_rt((size_t) top_k * T_f * 3);
    ggml_backend_tensor_get(out_tok,  got_tok,  0, sizeof(got_tok));
    ggml_backend_tensor_get(out_conf, got_conf, 0, sizeof(got_conf));
    ggml_backend_tensor_get(out_mask, got_mask.data(), 0, got_mask.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_get(out_lc,   got_lc.data(),   0, got_lc.size() * sizeof(float));
    ggml_backend_tensor_get(out_rt,   got_rt.data(),   0, got_rt.size() * sizeof(int32_t));
    ggml_gallocr_free(ga);
    ggml_free(ctx);

    bool pad_rt_ok = true;
    for (int t = 2; t < T_f; ++t) {
        for (int k = 0; k < top_k; ++k) {
            if (got_rt[(size_t) t * top_k + k] != got_rt[k]) pad_rt_ok = false;
            if (got_rt[(size_t) (T_f + t) * top_k + k] != got_rt[(size_t) T_f * top_k + k]) pad_rt_ok = false;
        }
    }

    bool tok_ok = true;
    float conf_err = 0.0f;
    for (int l = 0; l < L; ++l) {
        if (got_tok[l] != ref_tok[l]) tok_ok = false;
        conf_err = std::max(conf_err, std::fabs(got_conf[l] - ref_conf[l]));
    }
    bool mask_ok = true;
    for (int l = 0; l < L; ++l) {
        const int slen = dmeta[3 + l];
        for (int k = 0; k < kv_span; ++k) {
            const bool exp_vis = (k < pref_len) ||
                                 (k >= pref_len + l * S_b && k < pref_len + l * S_b + slen) ||
                                 (k >= pref_len + L * S_b + l * B && k < pref_len + L * S_b + (l + 1) * B);
            const float mv = ggml_fp16_to_fp32(got_mask[(size_t) (l * B) * kv_span + k]);
            if (exp_vis && mv != 0.0f) mask_ok = false;
            if (!exp_vis && !std::isinf(mv)) mask_ok = false;
        }
    }
    // Check flagged loop_ctrl_post row 0 (pass-0: pure RMSNorm) and row 1 (pass-1: full blend + RMSNorm)
    float lc_err = 0.0f;
    for (int t = 0; t < T_f; ++t) {
        std::vector<float> y(H);
        float ss = 0.0f;
        for (int i = 0; i < H; ++i) {
            const float c = cur_f[(size_t) t * H + i];
            float v = c;
            if (lc_flags[t] & 1) {
                const float m = msg_f[(size_t) t * H + i];
                const float g = std::tanh(gf_f[(size_t) t * 2 * H + i]);
                const float f = std::tanh(gf_f[(size_t) t * 2 * H + H + i]);
                v = (c - f * c) + g * m;
            }
            y[i] = v;
            ss += v * v;
        }
        const float irms = 1.0f / std::sqrt(ss / (float) H + 1e-6f);
        for (int i = 0; i < H; ++i) {
            lc_err = std::max(lc_err, std::fabs(got_lc[(size_t) t * H + i] - y[i] * irms * nw_f[i]));
        }
    }

    std::printf("[test_inkling2_ops] 2dsd_markov_conf_mask: tok_ok=%d conf_err=%.3e mask_ok=%d lc_err=%.3e pad_rt=%d\n",
                tok_ok ? 1 : 0, conf_err, mask_ok ? 1 : 0, lc_err, pad_rt_ok ? 1 : 0);
    return tok_ok && conf_err < 1e-5f && mask_ok && lc_err < 1e-5f && pad_rt_ok;
}

// ─── 2DSD Unit Test 3: Direct Uncompressed PyTorch `.pt` ZIP Loader ──────
static bool test_2dsd_mask_embedding_pt() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path();
    const fs::path path_lfh = tmp_dir / "test_luce_mask_emb_lfh.pt";
    const fs::path path_cd  = tmp_dir / "test_luce_mask_emb_cd.pt";
    const int H = 16;
    std::vector<uint16_t> bf16(H);
    std::vector<float> ref(H);
    for (int i = 0; i < H; ++i) {
        float v = (float) (i - 7) * 0.125f;
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        bf16[i] = (uint16_t) (u >> 16);
        uint32_t back = (uint32_t) bf16[i] << 16;
        std::memcpy(&ref[i], &back, sizeof(back));
    }
    const std::string pkl = "torch BFloat16Storage";
    auto push16 = [](std::vector<uint8_t> & buf, uint16_t v) {
        buf.push_back(v & 0xFF); buf.push_back((v >> 8) & 0xFF);
    };
    auto push32 = [](std::vector<uint8_t> & buf, uint32_t v) {
        for (int b = 0; b < 4; ++b) buf.push_back((v >> (8 * b)) & 0xFF);
    };
    auto write_lfh = [&](std::vector<uint8_t> & buf, const std::string & name, const void * data, uint32_t len, bool data_desc) {
        const uint32_t off = (uint32_t) buf.size();
        push32(buf, 0x04034b50u);
        push16(buf, 20);
        push16(buf, data_desc ? 0x0808u : 0u);
        push16(buf, 0); push16(buf, 0); push16(buf, 0);
        push32(buf, 0);
        push32(buf, data_desc ? 0u : len);
        push32(buf, data_desc ? 0u : len);
        push16(buf, (uint16_t) name.size()); push16(buf, 0);
        buf.insert(buf.end(), name.begin(), name.end());
        const auto * p = static_cast<const uint8_t *>(data);
        buf.insert(buf.end(), p, p + len);
        if (data_desc) {
            push32(buf, 0x08074b50u); push32(buf, 0); push32(buf, len); push32(buf, len);
        }
        return off;
    };
    // Case A: local-header-only ZIP (fallback path)
    {
        std::vector<uint8_t> zip;
        write_lfh(zip, "mask_embedding/data.pkl", pkl.data(), (uint32_t) pkl.size(), false);
        write_lfh(zip, "mask_embedding/data/0",   bf16.data(), (uint32_t) (H * sizeof(uint16_t)), false);
        std::ofstream ofs(path_lfh, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(zip.data()), (std::streamsize) zip.size());
    }
    // Case B: PyTorch torch.save style ZIP with data-descriptor flag 0x0808 + Central Directory + EOCD
    {
        std::vector<uint8_t> zip;
        struct Rec { std::string name; uint32_t off; uint32_t len; };
        std::vector<Rec> recs;
        recs.push_back({ "mask_embedding/data.pkl", write_lfh(zip, "mask_embedding/data.pkl", pkl.data(), (uint32_t) pkl.size(), true), (uint32_t) pkl.size() });
        recs.push_back({ "mask_embedding/data/0",   write_lfh(zip, "mask_embedding/data/0",   bf16.data(), (uint32_t) (H * sizeof(uint16_t)), true), (uint32_t) (H * sizeof(uint16_t)) });
        const uint32_t cd_off = (uint32_t) zip.size();
        for (const auto & r : recs) {
            push32(zip, 0x02014b50u);
            push16(zip, 20); push16(zip, 20); push16(zip, 0x0808u); push16(zip, 0);
            push16(zip, 0); push16(zip, 0);
            push32(zip, 0); push32(zip, r.len); push32(zip, r.len);
            push16(zip, (uint16_t) r.name.size()); push16(zip, 0); push16(zip, 0);
            push16(zip, 0); push16(zip, 0); push32(zip, 0);
            push32(zip, r.off);
            zip.insert(zip.end(), r.name.begin(), r.name.end());
        }
        const uint32_t cd_sz = (uint32_t) zip.size() - cd_off;
        push32(zip, 0x06054b50u);
        push16(zip, 0); push16(zip, 0);
        push16(zip, (uint16_t) recs.size()); push16(zip, (uint16_t) recs.size());
        push32(zip, cd_sz); push32(zip, cd_off); push16(zip, 0);
        std::ofstream ofs(path_cd, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(zip.data()), (std::streamsize) zip.size());
    }

    std::vector<float> got_lfh, got_cd;
    std::string err1, err2;
    const bool ok_lfh = luce::common::load_inkling2_mask_embedding_pt(path_lfh.string(), H, got_lfh, err1);
    const bool ok_cd  = luce::common::load_inkling2_mask_embedding_pt(path_cd.string(),  H, got_cd,  err2);
    const float diff_lfh = ok_lfh ? max_abs_diff(got_lfh, ref) : 1.0f;
    const float diff_cd  = ok_cd  ? max_abs_diff(got_cd,  ref) : 1.0f;
    std::error_code ec;
    fs::remove(path_lfh, ec);
    fs::remove(path_cd, ec);
    std::printf("[test_inkling2_ops] mask_embedding_pt: lfh_ok=%d err=%.3e cd_ok=%d err=%.3e\n",
                ok_lfh ? 1 : 0, diff_lfh, ok_cd ? 1 : 0, diff_cd);
    return ok_lfh && diff_lfh == 0.0f && ok_cd && diff_cd == 0.0f;
}

// ─── 2DSD Unit Test 4: Deterministic CPU Oracle for Inkling2TwoDSDExecutor ──
static bool test_2dsd_executor() {
    using namespace luce::common;
    auto hash_seq = [](const std::vector<int32_t> & seq, int salt) -> uint64_t {
        uint64_t h = 1469598103934665603ULL ^ (uint64_t) salt * 0x9e3779b97f4a7c15ULL;
        for (int32_t t : seq) {
            h ^= (uint64_t) (uint32_t) t;
            h *= 1099511628211ULL;
        }
        return h;
    };
    auto oracle_token = [&](const std::vector<int32_t> & seq, int depth) -> int32_t {
        const uint64_t h3 = hash_seq(seq, 3);
        const int32_t tok3 = (int32_t) (h3 % 64) + 1;
        if (depth == 3) return tok3;
        // Simulate realistic varloop early-exit agreement (~72% at d1=1, ~88% at d2=2)
        const uint64_t hd = hash_seq(seq, depth * 17);
        if (depth == 1 && (hd % 100) < 28) return (int32_t) ((hd / 100) % 64) + 1;
        if (depth == 2 && (hd % 100) < 12) return (int32_t) ((hd / 100) % 64) + 1;
        return tok3;
    };

    const std::vector<int32_t> prompt = { 10, 20, 30, 40 };
    const int n_gen = 96;
    std::vector<int32_t> ref_tokens;
    {
        std::vector<int32_t> hist = prompt;
        for (int i = 0; i < n_gen; ++i) {
            int32_t tok = oracle_token(hist, 3);
            ref_tokens.push_back(tok);
            hist.push_back(tok);
        }
    }

    class MockRunner final : public Inkling2TwoDSDRunner {
    public:
        MockRunner(std::vector<int32_t> pref, std::function<int32_t(const std::vector<int32_t> &, int)> ora)
            : prefix_(std::move(pref)), oracle_(std::move(ora)) {}
        int prefix_length() const override { return (int) prefix_.size(); }
        int max_nodes() const override { return 128; }
        int max_ctx() const override { return 1024; }
        bool advance_nodes(const std::vector<Inkling2TwoDSDNodeDesc> & nodes,
                           uint32_t readout_mask,
                           std::vector<int> & out_rows,
                           std::vector<int32_t> & out_argmax) override {
            out_rows.clear(); out_argmax.clear();
            for (int i = 0; i < (int) nodes.size(); ++i) {
                const auto & nd = nodes[i];
                slot_tok_[nd.slot] = nd.token;
                const int new_depth = nd.depth + 1;
                if (readout_mask & (1u << new_depth)) {
                    std::vector<int32_t> seq = prefix_;
                    for (int as : nd.ancestors) seq.push_back(slot_tok_.at(as));
                    seq.push_back(nd.token);
                    out_rows.push_back(i);
                    out_argmax.push_back(oracle_(seq, new_depth));
                }
            }
            return true;
        }
        bool commit_nodes(const int * slots, int n) override {
            for (int i = 0; i < n; ++i) prefix_.push_back(slot_tok_.at(slots[i]));
            return true;
        }
        bool draft_batch(const std::vector<Inkling2TwoDSDDraftReq> & reqs,
                         std::vector<Inkling2TwoDSDDraftOut> & out) override {
            out.resize(reqs.size());
            for (size_t i = 0; i < reqs.size(); ++i) {
                std::vector<int32_t> seq = prefix_;
                for (int as : reqs[i].span_slots) seq.push_back(slot_tok_.at(as));
                seq.push_back(reqs[i].head_token);
                out[i].tokens.resize(7);
                out[i].confidence.resize(7);
                for (int s = 0; s < 7; ++s) {
                    int32_t truth = oracle_(seq, 3);
                    // Draft matches truth on ~75% of early slots, decaying with slot index
                    const bool hit = ((truth + s * 7 + reqs[i].depth) % 10) < (8 - s / 2);
                    int32_t dt = hit ? truth : ((truth % 64) + 1);
                    out[i].tokens[s] = dt;
                    out[i].confidence[s] = hit ? (0.85f - 0.08f * s) : (0.35f - 0.03f * s);
                    seq.push_back(dt);
                }
            }
            return true;
        }
    private:
        std::vector<int32_t> prefix_;
        std::function<int32_t(const std::vector<int32_t> &, int)> oracle_;
        std::unordered_map<int, int32_t> slot_tok_;
    };

    struct Case { Inkling2TwoDSDStage st; float conf; const char * name; };
    const Case cases[] = {
        { Inkling2TwoDSDStage::Stage1,  0.0f,  "stage1" },
        { Inkling2TwoDSDStage::Stage2a, 0.0f,  "stage2a" },
        { Inkling2TwoDSDStage::Stage2b, 0.0f,  "stage2b" },
        { Inkling2TwoDSDStage::Stage2b, 0.50f, "stage2b_conf0.50" },
    };
    bool all_ok = true;
    for (const auto & cs : cases) {
        MockRunner runner(prompt, oracle_token);
        Inkling2TwoDSDConfig cfg;
        cfg.stage = cs.st;
        cfg.R = 3; cfg.d1 = 1; cfg.d2 = 2; cfg.k = 8;
        cfg.draft_confidence = cs.conf;
        std::vector<int32_t> got;
        Inkling2TwoDSDStats st;
        std::string err;
        const bool ok = inkling2_2dsd_run_greedy(
            runner, cfg, ref_tokens[0], n_gen,
            [&](int32_t & tok) -> bool {
                got.push_back(tok);
                return (int) got.size() < n_gen;
            },
            st, err);
        const bool exact = ok && (got == ref_tokens);
        const bool conf_cut_ok = (cs.conf <= 0.0f) || (st.draft_slots_cut > 0);
        std::printf("[test_inkling2_ops] 2dsd_exec(%s): exact=%d calls=%lld promo=%lld forks=%lld cut=%lld\n",
                    cs.name, exact ? 1 : 0, st.target_calls, st.promotions, st.forks, st.draft_slots_cut);
        if (!exact || !conf_cut_ok) all_ok = false;
    }
    return all_ok;
}

// Exercise a real Q4_0 projection, subop 18, and global-ID Markov ranking.
// Update the shortlist map across requests under one replayed CUDA/HIP graph.
static bool test_2dsd_shortlist_replay(ggml_backend_t backend) {
    using namespace luce::common;
    constexpr int V = 34000, H = 256, L = 2;
    ggml_context * ctx = ggml_init({ggml_graph_overhead() + (1 << 20), nullptr, true});
    Inkling2Weights w;
    w.twodsd.vocab_size = V;
    w.eos_id = w.eos_chat_id = -1;
    auto * full = w.twodsd.lm_head_q4 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, H, V);
    auto * hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, L);
    auto * prev = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, L);
    auto * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, V);
    auto * w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, V);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return false; }
    ggml_backend_buffer_clear(buf, 0);
    const int32_t parents[L] = {33010, 33011};
    ggml_backend_tensor_set(prev, parents, 0, sizeof(parents));
    std::vector<float> x(H * L, 1.f);
    ggml_backend_tensor_set(hidden, x.data(), 0, x.size() * sizeof(float));
    for (int l = 0; l < L; ++l) {
        const auto first = ggml_fp32_to_fp16(l ? -1.f : 1.f);
        ggml_backend_tensor_set(w1, &first, parents[l] * w1->nb[1], sizeof(first));
    }
    auto set_row = [&](ggml_tensor * t, int row, float first, float rest) {
        std::vector<float> values(H, rest);
        values[0] = first;
        std::vector<uint8_t> packed(t->nb[1]);
        ggml_quantize_chunk(t->type, values.data(), packed.data(), 0, 1, H, nullptr);
        ggml_backend_tensor_set(t, packed.data(), row * t->nb[1], packed.size());
    };
    for (int id : {11, 33001}) set_row(full, id, 0.25f, 0.25f);
    set_row(full, 33002, 0.248046875f, 0.248046875f); // base score 63.5 vs 64
    set_row(w2, 33001, 1.f, 0.f);
    set_row(w2, 33002, -1.f, 0.f);
    Inkling2DraftShortlist shortlist;
    shortlist.begin(w, {33001});
    bool ok = shortlist.prepare(backend);
    ggml_backend_synchronize(backend);
    if (ok) {
        auto * base = ggml_mul_mat(ctx, shortlist.projection(), hidden);
        auto * cand = ggml_inkling2_dspark_topk_cands(ctx, base, Inkling2ShortlistMap::rows);
        auto * picks = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, L);
        picks->op = GGML_OP_INKLING2_OP;
        picks->src[0] = cand; picks->src[1] = base; picks->src[2] = prev;
        picks->src[3] = w1; picks->src[4] = w2; picks->src[5] = shortlist.global_ids();
        test_set_op_i32(picks, 0, 48);
        test_set_op_i32(picks, 1, 0);
        ggml_set_output(picks);
        auto * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, picks);
        auto * alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ok = ggml_gallocr_alloc_graph(alloc, gf);
        const size_t before = ggml_backend_cuda_get_graph_launch_count();
        for (int pass = 0; ok && pass < 16; ++pass) {
            const int id = 33001 + (pass & 1);
            shortlist.begin(w, {id});
            if (!shortlist.prepare(backend) || picks->src[5] != shortlist.global_ids()) { ok = false; break; }
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { ok = false; break; }
            int32_t got[L];
            ggml_backend_tensor_get(picks, got, 0, sizeof(got));
            for (int l = 0; l < L; ++l) {
                const double markov = (l ? -1 : 1) * (id == 33001 ? 1 : -1);
                const double delta = markov - (id == 33002 ? 0.5 : 0);
                ok &= got[l] == (delta > 0 ? id : 11);
            }
        }
        const size_t launches = ggml_backend_cuda_get_graph_launch_count() - before;
        // Eager-only builds never launch graphs. When the preceding tests
        // used graphs this graph must replay too.
        if (before) ok &= launches > 1;
        std::printf("[test_inkling2_ops] 2dsd_shortlist graph launches=%zu (%s)\n", launches, ok ? "PASS" : "FAIL");
        retire_cuda_graph_arena(backend, ctx, nullptr, 0);
        ggml_gallocr_free(alloc);
    }
    ggml_backend_synchronize(backend);
    shortlist.release();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// ─── 2DSD Unit Test 5: P0 Fused Kernels (subops 40, 41, 42) ──────────────
static bool test_2dsd_p0_fused_ops(ggml_backend_t backend) {
    // 1. Subop 40: 2DSD_MARKOV_TOPK_STEP (paired with subop 18) for both Q8_0 and F16 markov_w2
    bool ok_40 = true;
    {
        const int R = 256, V = 4096, L = 4;
        std::mt19937 rng(4040);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> base((size_t) V * L), w1_f32((size_t) R * V), w2_f32((size_t) R * V);
        for (float & v : base)   v = dist(rng);
        for (float & v : w1_f32) v = dist(rng) * 0.4f;
        for (float & v : w2_f32) v = dist(rng) * 0.4f;
        // Inject sharp peaks in each leaf so top-1024 exact match against full-vocab is guaranteed
        for (int l = 0; l < L; ++l) {
            base[(size_t) l * V + (317 * (l + 1) % V)] += 10.0f;
            base[(size_t) l * V + (1993 * (l + 1) % V)] += 9.5f;
        }
        std::vector<ggml_fp16_t> w1_f16(w1_f32.size()), w2_f16(w2_f32.size());
        for (size_t i = 0; i < w1_f32.size(); ++i) {
            w1_f16[i] = ggml_fp32_to_fp16(w1_f32[i]);
            w2_f16[i] = ggml_fp32_to_fp16(w2_f32[i]);
        }
        std::vector<uint8_t> w2_q8((size_t) V * ggml_row_size(GGML_TYPE_Q8_0, R));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, w2_f32.data(), w2_q8.data(), 0, V, R, nullptr);
        int32_t prev_tok[L] = { 5, 1021, 2048, 4091 };

        for (int use_q8 = 0; use_q8 <= 1; ++use_q8) {
            struct ggml_init_params gp = { 32 * ggml_tensor_overhead() + ggml_graph_overhead() + (1 << 20), nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_tensor * t_base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, L);
            ggml_tensor * t_prev = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, L);
            ggml_tensor * t_w1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, R, V);
            ggml_tensor * t_w2   = ggml_new_tensor_2d(ctx, use_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16, R, V);
            ggml_set_input(t_base); ggml_set_input(t_prev); ggml_set_input(t_w1); ggml_set_input(t_w2);

            ggml_tensor * cands = ggml_inkling2_dspark_topk_cands(ctx, t_base, V);
            ggml_tensor * out_fast = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, L);
            out_fast->op = GGML_OP_INKLING2_OP;
            out_fast->src[0] = cands; out_fast->src[1] = t_base; out_fast->src[2] = t_prev;
            out_fast->src[3] = t_w1;  out_fast->src[4] = t_w2;
            test_set_op_i32(out_fast, 0, 40); test_set_op_i32(out_fast, 1, V);

            ggml_tensor * out_full = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, L);
            out_full->op = GGML_OP_INKLING2_OP;
            out_full->src[0] = t_base; out_full->src[1] = t_prev; out_full->src[2] = t_w1; out_full->src[3] = t_w2;
            test_set_op_i32(out_full, 0, 37); test_set_op_i32(out_full, 1, V);

            ggml_set_output(out_fast); ggml_set_output(out_full);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out_fast);
            ggml_build_forward_expand(gf, out_full);

            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            ggml_gallocr_alloc_graph(ga, gf);
            ggml_backend_tensor_set(t_base, base.data(), 0, base.size() * sizeof(float));
            ggml_backend_tensor_set(t_prev, prev_tok, 0, sizeof(prev_tok));
            ggml_backend_tensor_set(t_w1, w1_f16.data(), 0, w1_f16.size() * sizeof(ggml_fp16_t));
            if (use_q8) ggml_backend_tensor_set(t_w2, w2_q8.data(), 0, w2_q8.size());
            else        ggml_backend_tensor_set(t_w2, w2_f16.data(), 0, w2_f16.size() * sizeof(ggml_fp16_t));
            ggml_backend_graph_compute(backend, gf);

            int32_t got_fast[L] = {}, got_full[L] = {};
            ggml_backend_tensor_get(out_fast, got_fast, 0, sizeof(got_fast));
            ggml_backend_tensor_get(out_full, got_full, 0, sizeof(got_full));
            for (int l = 0; l < L; ++l) {
                if (got_fast[l] != got_full[l]) ok_40 = false;
            }
            ggml_gallocr_free(ga);
            ggml_free(ctx);
        }
    }

    // 2. Subop 41: TREE_SCONV_KV_WRITE_KV (compare bit-exact vs two subop 34 calls for F16 & Q8_0)
    bool ok_41 = true;
    for (int use_q8 = 0; use_q8 <= 1; ++use_q8) {
        const int D = 128, Hk = 4, kv_sz = D * Hk, H = 512, s_ch = 2 * kv_sz + 2 * H;
        const int P = 3, max_nodes = 16, s_max = max_nodes + 1, T = 4, path_w = 8, m_stride = 11 + path_w;
        const ggml_type kv_t = use_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        std::mt19937 rng(4141 + use_q8);
        std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

        std::vector<float> x_k((size_t) kv_sz * T), x_v((size_t) kv_sz * T), wk((size_t) 4 * kv_sz), wv((size_t) 4 * kv_sz);
        std::vector<float> pc((size_t) 3 * s_ch * P, 0.0f);
        for (float & v : x_k) v = dist(rng);
        for (float & v : x_v) v = dist(rng);
        for (float & v : wk)  v = dist(rng) * 0.25f;
        for (float & v : wv)  v = dist(rng) * 0.25f;
        for (float & v : pc)  v = dist(rng) * 0.2f;

        std::vector<int32_t> meta((size_t) T * m_stride, -1);
        const int slots[T] = { 2, 5, 7, 9 };
        const int hrow[T][3]  = { {-1,-1,-1}, {-1,-1,0}, {-1,0,1}, {-1,-1,0} };
        const int hslot[T][3] = { {-1,-2,-3}, {-2,-3,2}, {-3,2,5}, {-2,-3,2} };
        for (int r = 0; r < T; ++r) {
            int32_t * mt = meta.data() + (size_t) r * m_stride;
            mt[0] = slots[r]; mt[1] = 10 + r; mt[2] = 1; mt[3] = 0; mt[4] = 0;
            for (int j = 0; j < 3; ++j) { mt[5 + j] = hrow[r][j]; mt[8 + j] = hslot[r][j]; }
            mt[11] = slots[r];
        }

        struct ggml_init_params sp = { 16 * ggml_tensor_overhead() + 4096, nullptr, true };
        ggml_context * sctx = ggml_init(sp);
        ggml_tensor * tk_a = ggml_new_tensor_4d(sctx, kv_t, D, s_max, Hk, P);
        ggml_tensor * tv_a = ggml_new_tensor_4d(sctx, kv_t, D, s_max, Hk, P);
        ggml_tensor * tc_a = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, s_ch, s_max, P);
        ggml_tensor * tk_b = ggml_new_tensor_4d(sctx, kv_t, D, s_max, Hk, P);
        ggml_tensor * tv_b = ggml_new_tensor_4d(sctx, kv_t, D, s_max, Hk, P);
        ggml_tensor * tc_b = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, s_ch, s_max, P);
        ggml_tensor * t_pc = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, 3, s_ch, P);
        ggml_backend_buffer_t sbuf = ggml_backend_alloc_ctx_tensors(sctx, backend);
        ggml_backend_tensor_memset(tk_a, 0, 0, ggml_nbytes(tk_a));
        ggml_backend_tensor_memset(tv_a, 0, 0, ggml_nbytes(tv_a));
        ggml_backend_tensor_memset(tc_a, 0, 0, ggml_nbytes(tc_a));
        ggml_backend_tensor_memset(tk_b, 0, 0, ggml_nbytes(tk_b));
        ggml_backend_tensor_memset(tv_b, 0, 0, ggml_nbytes(tv_b));
        ggml_backend_tensor_memset(tc_b, 0, 0, ggml_nbytes(tc_b));
        ggml_backend_tensor_set(t_pc, pc.data(), 0, pc.size() * sizeof(float));

        struct ggml_init_params gp = { 32 * ggml_tensor_overhead() + ggml_graph_overhead() + (1 << 20), nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * t_xk = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_sz, T);
        ggml_tensor * t_xv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_sz, T);
        ggml_tensor * t_wk = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kv_sz);
        ggml_tensor * t_wv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kv_sz);
        ggml_tensor * t_mt = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, m_stride, T);
        ggml_set_input(t_xk); ggml_set_input(t_xv); ggml_set_input(t_wk); ggml_set_input(t_wv); ggml_set_input(t_mt);

        // Reference: two subop 34 calls -> (tk_a, tv_a, tc_a)
        ggml_tensor * ref_k = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ref_k->op = GGML_OP_INKLING2_OP;
        ref_k->src[0] = t_xk; ref_k->src[1] = t_wk; ref_k->src[2] = t_pc; ref_k->src[3] = tc_a;
        ref_k->src[4] = t_mt; ref_k->src[5] = nullptr; ref_k->src[6] = tk_a; ref_k->src[7] = nullptr;
        test_set_op_i32(ref_k, 0, 45); test_set_op_i32(ref_k, 1, 0); test_set_op_i32(ref_k, 2, D);
        test_set_op_i32(ref_k, 3, Hk); test_set_op_i32(ref_k, 4, 0); test_set_op_i32(ref_k, 5, m_stride);
        test_set_op_f32(ref_k, 6, 4.0f); test_set_op_f32(ref_k, 7, 1e-6f);

        ggml_tensor * ref_v = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ref_v->op = GGML_OP_INKLING2_OP;
        ref_v->src[0] = t_xv; ref_v->src[1] = t_wv; ref_v->src[2] = t_pc; ref_v->src[3] = tc_a;
        ref_v->src[4] = t_mt; ref_v->src[5] = nullptr; ref_v->src[6] = tv_a; ref_v->src[7] = ref_k;
        test_set_op_i32(ref_v, 0, 45); test_set_op_i32(ref_v, 1, kv_sz); test_set_op_i32(ref_v, 2, D);
        test_set_op_i32(ref_v, 3, Hk); test_set_op_i32(ref_v, 4, 1); test_set_op_i32(ref_v, 5, m_stride);
        test_set_op_f32(ref_v, 6, 4.0f); test_set_op_f32(ref_v, 7, 1e-6f);

        // Fused subop 41 -> (tk_b, tv_b, tc_b)
        ggml_tensor * fused_kv = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        fused_kv->op = GGML_OP_INKLING2_OP;
        fused_kv->src[0] = t_xk; fused_kv->src[1] = t_xv; fused_kv->src[2] = t_wk; fused_kv->src[3] = t_wv;
        fused_kv->src[4] = t_pc; fused_kv->src[5] = tc_b; fused_kv->src[6] = t_mt; fused_kv->src[7] = tk_b; fused_kv->src[8] = tv_b;
        test_set_op_i32(fused_kv, 0, 41); test_set_op_i32(fused_kv, 1, D); test_set_op_i32(fused_kv, 2, Hk);
        test_set_op_i32(fused_kv, 3, m_stride); test_set_op_f32(fused_kv, 4, 4.0f); test_set_op_f32(fused_kv, 5, 1e-6f);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ref_v);
        ggml_build_forward_expand(gf, fused_kv);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_tensor_set(t_xk, x_k.data(), 0, x_k.size() * sizeof(float));
        ggml_backend_tensor_set(t_xv, x_v.data(), 0, x_v.size() * sizeof(float));
        ggml_backend_tensor_set(t_wk, wk.data(),  0, wk.size()  * sizeof(float));
        ggml_backend_tensor_set(t_wv, wv.data(),  0, wv.size()  * sizeof(float));
        ggml_backend_tensor_set(t_mt, meta.data(), 0, meta.size() * sizeof(int32_t));
        ggml_backend_graph_compute(backend, gf);

        std::vector<uint8_t> ba(ggml_nbytes(tk_a)), bb(ggml_nbytes(tk_b));
        ggml_backend_tensor_get(tk_a, ba.data(), 0, ba.size());
        ggml_backend_tensor_get(tk_b, bb.data(), 0, bb.size());
        if (ba != bb) ok_41 = false;
        ggml_backend_tensor_get(tv_a, ba.data(), 0, ba.size());
        ggml_backend_tensor_get(tv_b, bb.data(), 0, bb.size());
        if (ba != bb) ok_41 = false;
        std::vector<float> ca(ggml_nelements(tc_a)), cb(ggml_nelements(tc_b));
        ggml_backend_tensor_get(tc_a, ca.data(), 0, ggml_nbytes(tc_a));
        ggml_backend_tensor_get(tc_b, cb.data(), 0, ggml_nbytes(tc_b));
        if (max_abs_diff(ca, cb) > 1e-6f) ok_41 = false;

        ggml_gallocr_free(ga);
        ggml_free(ctx);
        ggml_backend_buffer_free(sbuf);
        ggml_free(sctx);
    }

    // 3. Subop 42: FUSED_MOE_MASKED_SUM_TREE_SCONV_ADD (single-GPU + dual-GPU F16 peer + same-call chain)
    float max_err_42 = 0.0f;
    for (int with_peer = 0; with_peer <= 1; ++with_peer) {
        const int H = 512, K = 8, T = 4, P = 3, max_nodes = 16, s_max = max_nodes + 1;
        const int chan_off = 256, s_ch = chan_off + H, path_w = 8, m_stride = 11 + path_w;
        std::mt19937 rng(4242 + with_peer);
        std::uniform_real_distribution<float> dist(-0.7f, 0.7f);

        std::vector<float> down((size_t) H * K * T), wsel((size_t) K * T), peer_f32((size_t) H * T);
        std::vector<int32_t> msel((size_t) K * T);
        std::vector<float> w_sc((size_t) 4 * H), addend((size_t) H * T), pc((size_t) 3 * s_ch * P);
        for (float & v : down)     v = dist(rng);
        for (float & v : wsel)     v = std::fabs(dist(rng)) * 0.3f;
        for (float & v : peer_f32) v = dist(rng) * 0.5f;
        for (size_t i = 0; i < msel.size(); ++i) msel[i] = (i % 3 == 0) ? -1 : (int32_t) (i % 128);
        for (float & v : w_sc)   v = dist(rng) * 0.25f;
        for (float & v : addend) v = dist(rng);
        for (float & v : pc)     v = dist(rng) * 0.2f;
        std::vector<ggml_fp16_t> peer_f16(peer_f32.size());
        for (size_t i = 0; i < peer_f32.size(); ++i) peer_f16[i] = ggml_fp32_to_fp16(peer_f32[i]);

        std::vector<int32_t> meta((size_t) T * m_stride, -1);
        const int slots[T] = { 1, 3, 6, 8 };
        const int hrow[T][3]  = { {-1,-1,-1}, {-1,-1,0}, {-1,0,1}, {-1,-1,0} };
        const int hslot[T][3] = { {-1,-2,-3}, {-2,-3,1}, {-3,1,3}, {-2,-3,1} };
        for (int r = 0; r < T; ++r) {
            int32_t * mt = meta.data() + (size_t) r * m_stride;
            mt[0] = slots[r]; mt[1] = 10 + r; mt[2] = 2; mt[3] = 0; mt[4] = 0;
            for (int j = 0; j < 3; ++j) { mt[5 + j] = hrow[r][j]; mt[8 + j] = hslot[r][j]; }
            mt[11] = slots[r];
        }

        struct ggml_init_params sp = { 8 * ggml_tensor_overhead() + 4096, nullptr, true };
        ggml_context * sctx = ggml_init(sp);
        ggml_tensor * tc_a = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, s_ch, s_max, P);
        ggml_tensor * tc_b = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, s_ch, s_max, P);
        ggml_tensor * t_pc = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, 3, s_ch, P);
        ggml_backend_buffer_t sbuf = ggml_backend_alloc_ctx_tensors(sctx, backend);
        ggml_backend_tensor_memset(tc_a, 0, 0, ggml_nbytes(tc_a));
        ggml_backend_tensor_memset(tc_b, 0, 0, ggml_nbytes(tc_b));
        ggml_backend_tensor_set(t_pc, pc.data(), 0, pc.size() * sizeof(float));

        struct ggml_init_params gp = { 32 * ggml_tensor_overhead() + ggml_graph_overhead() + (1 << 20), nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * t_dn   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, K, T);
        ggml_tensor * t_ws   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_tensor * t_ms   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
        ggml_tensor * t_peer = with_peer ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, T) : nullptr;
        ggml_tensor * t_wsc  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, H);
        ggml_tensor * t_add  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
        ggml_tensor * t_mt   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, m_stride, T);
        ggml_set_input(t_dn); ggml_set_input(t_ws); ggml_set_input(t_ms);
        if (t_peer) ggml_set_input(t_peer);
        ggml_set_input(t_wsc); ggml_set_input(t_add); ggml_set_input(t_mt);

        // Reference: subop 20 + subop 33
        ggml_tensor * ref_sum = ggml_inkling2_moe_masked_sum(ctx, t_dn, t_ws, t_ms, t_peer, 0);
        ggml_tensor * ref_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
        ref_out->op = GGML_OP_INKLING2_OP;
        ref_out->src[0] = ref_sum; ref_out->src[1] = t_wsc; ref_out->src[2] = t_pc; ref_out->src[3] = tc_a;
        ref_out->src[4] = t_mt; ref_out->src[5] = nullptr; ref_out->src[6] = t_add;
        test_set_op_i32(ref_out, 0, 44); test_set_op_i32(ref_out, 1, chan_off);
        test_set_op_i32(ref_out, 2, 0);  test_set_op_i32(ref_out, 3, m_stride);

        // Fused subop 42
        ggml_tensor * fus_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
        fus_out->op = GGML_OP_INKLING2_OP;
        fus_out->src[0] = t_dn; fus_out->src[1] = t_ws; fus_out->src[2] = t_ms; fus_out->src[3] = t_peer;
        fus_out->src[4] = t_wsc; fus_out->src[5] = t_pc; fus_out->src[6] = tc_b; fus_out->src[7] = t_mt; fus_out->src[8] = t_add;
        test_set_op_i32(fus_out, 0, 42); test_set_op_i32(fus_out, 1, chan_off); test_set_op_i32(fus_out, 2, m_stride);

        ggml_set_output(ref_out); ggml_set_output(fus_out);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ref_out);
        ggml_build_forward_expand(gf, fus_out);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_tensor_set(t_dn,  down.data(),   0, down.size()   * sizeof(float));
        ggml_backend_tensor_set(t_ws,  wsel.data(),   0, wsel.size()   * sizeof(float));
        ggml_backend_tensor_set(t_ms,  msel.data(),   0, msel.size()   * sizeof(int32_t));
        if (t_peer) ggml_backend_tensor_set(t_peer, peer_f16.data(), 0, peer_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_wsc, w_sc.data(),   0, w_sc.size()   * sizeof(float));
        ggml_backend_tensor_set(t_add, addend.data(), 0, addend.size() * sizeof(float));
        ggml_backend_tensor_set(t_mt,  meta.data(),   0, meta.size()   * sizeof(int32_t));
        ggml_backend_graph_compute(backend, gf);

        std::vector<float> ra((size_t) H * T), rb((size_t) H * T);
        ggml_backend_tensor_get(ref_out, ra.data(), 0, ra.size() * sizeof(float));
        ggml_backend_tensor_get(fus_out, rb.data(), 0, rb.size() * sizeof(float));
        max_err_42 = std::max(max_err_42, max_abs_diff(ra, rb));

        std::vector<float> ca(ggml_nelements(tc_a)), cb(ggml_nelements(tc_b));
        ggml_backend_tensor_get(tc_a, ca.data(), 0, ggml_nbytes(tc_a));
        ggml_backend_tensor_get(tc_b, cb.data(), 0, ggml_nbytes(tc_b));
        max_err_42 = std::max(max_err_42, max_abs_diff(ca, cb));

        ggml_gallocr_free(ga);
        ggml_free(ctx);
        ggml_backend_buffer_free(sbuf);
        ggml_free(sctx);
    }

    // 4. Subop 43: TREE_PREFILL_CLONE_CODA (F16 global + Q8_0 SWA ring wrap-around + prefix_conv)
    bool ok_43 = true;
    for (int swa = 0; swa <= 1; ++swa) {
        const int D = 128, Hk = 4, cap = swa ? 8 : 16, P = 3, s_ch = 64;
        const int pos0 = swa ? 6 : 3, n_tok = 5; // swa wraps: slots {6, 7, 0, 1, 2}
        const ggml_type kv_t = swa ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        struct ggml_init_params sp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead() + (1 << 20), nullptr, true };
        ggml_context * ctx = ggml_init(sp);
        ggml_tensor * pk = ggml_new_tensor_4d(ctx, kv_t, D, cap, Hk, P);
        ggml_tensor * pv = ggml_new_tensor_4d(ctx, kv_t, D, cap, Hk, P);
        ggml_tensor * pc = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, s_ch, P);
        ggml_tensor * dep = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_memset(pk, 0, 0, ggml_nbytes(pk));
        ggml_backend_tensor_memset(pv, 0, 0, ggml_nbytes(pv));
        ggml_backend_tensor_memset(pc, 0, 0, ggml_nbytes(pc));
        ggml_backend_tensor_memset(dep, 0, 0, ggml_nbytes(dep));

        // Populate plane 2 with non-zero distinct bytes
        std::vector<uint8_t> k_p2(pk->nb[3]), v_p2(pv->nb[3]);
        for (size_t i = 0; i < k_p2.size(); ++i) { k_p2[i] = (uint8_t) ((i * 13 + 7) & 0xFF); v_p2[i] = (uint8_t) ((i * 29 + 3) & 0xFF); }
        ggml_backend_tensor_set(pk, k_p2.data(), 2 * pk->nb[3], pk->nb[3]);
        ggml_backend_tensor_set(pv, v_p2.data(), 2 * pv->nb[3], pv->nb[3]);
        std::vector<float> c_p2((size_t) 3 * s_ch);
        for (size_t i = 0; i < c_p2.size(); ++i) c_p2[i] = (float) (i + 1) * 0.25f;
        ggml_backend_tensor_set(pc, c_p2.data(), 2 * pc->nb[2], pc->nb[2]);

        ggml_tensor * op = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        op->op = GGML_OP_INKLING2_OP;
        op->src[0] = pk; op->src[1] = pv; op->src[2] = pc; op->src[3] = dep;
        test_set_op_i32(op, 0, 43); test_set_op_i32(op, 1, pos0);
        test_set_op_i32(op, 2, n_tok); test_set_op_i32(op, 3, swa ? 4 : 0);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, op);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_graph_compute(backend, gf);

        const size_t rb = pk->nb[1];
        std::vector<uint8_t> r_ref(rb), r_got(rb);
        for (int t = 0; t < n_tok; ++t) {
            const int slot = swa ? ((pos0 + t) % cap) : (pos0 + t);
            for (int h = 0; h < Hk; ++h) {
                const size_t off2 = 2 * pk->nb[3] + (size_t) h * pk->nb[2] + (size_t) slot * rb;
                ggml_backend_tensor_get(pk, r_ref.data(), off2, rb);
                for (int p = 0; p < 2; ++p) {
                    ggml_backend_tensor_get(pk, r_got.data(), (size_t) p * pk->nb[3] + (size_t) h * pk->nb[2] + (size_t) slot * rb, rb);
                    if (r_got != r_ref) ok_43 = false;
                }
                ggml_backend_tensor_get(pv, r_ref.data(), off2, rb);
                for (int p = 0; p < 2; ++p) {
                    ggml_backend_tensor_get(pv, r_got.data(), (size_t) p * pv->nb[3] + (size_t) h * pv->nb[2] + (size_t) slot * rb, rb);
                    if (r_got != r_ref) ok_43 = false;
                }
            }
        }
        std::vector<float> c_got((size_t) 3 * s_ch);
        for (int p = 0; p < 2; ++p) {
            ggml_backend_tensor_get(pc, c_got.data(), (size_t) p * pc->nb[2], pc->nb[2]);
            if (max_abs_diff(c_got, c_p2) > 0.0f) ok_43 = false;
        }
        ggml_gallocr_free(ga);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    std::printf("[test_inkling2_ops] 2dsd_p0_fused: subop40=%d subop41=%d subop42_err=%.3e subop43=%d\n",
                ok_40 ? 1 : 0, ok_41 ? 1 : 0, max_err_42, ok_43 ? 1 : 0);
    return ok_40 && ok_41 && max_err_42 < 1e-5f && ok_43;
}

static bool test_attn_rel_split_multiq_parity(
        ggml_backend_t backend, bool use_q8, int T, int pos0, int kv_start,
        bool include_sink, bool partial_out) {
    const int Hq = 24, Hk = 8, D = 128, d_rel = 16, rel_ext = 64;
    const int kv_len = pos0 + T;
    const int n_kv_slots = kv_len - kv_start;
    const int kv_cap = n_kv_slots + 64;
    const int out_stride = partial_out ? (D + 2) : D;
    std::mt19937 rng(42420u + (uint32_t) T * 17u + (uint32_t) kv_start * 3u +
                     (use_q8 ? 1000u : 0u) + (include_sink ? 500u : 0u) + (partial_out ? 7000u : 0u));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> Q((size_t) D * Hq * T);
    std::vector<float> K_all((size_t) D * n_kv_slots * Hk);
    std::vector<float> V_all((size_t) D * n_kv_slots * Hk);
    std::vector<float> rel_bias((size_t) d_rel * rel_ext);
    std::vector<float> R((size_t) d_rel * Hq * T);
    std::vector<float> Sink((size_t) Hq * T);
    std::vector<float> Gate((size_t) D * Hq * T);
    for (float & v : Q) v = dist(rng);
    for (float & v : K_all) v = dist(rng);
    for (float & v : V_all) v = dist(rng);
    for (float & v : rel_bias) v = dist(rng) * 0.2f;
    for (float & v : R) v = dist(rng);
    for (float & v : Sink) v = include_sink ? (dist(rng) * 0.5f) : 0.0f;
    for (float & v : Gate) v = dist(rng);

    const ggml_type kv_t = use_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    const size_t row_b = ggml_row_size(kv_t, D);
    std::vector<uint8_t> kbuf((size_t) Hk * kv_cap * row_b, 0), vbuf((size_t) Hk * kv_cap * row_b, 0);
    for (int h = 0; h < Hk; ++h) {
        for (int slot = 0; slot < n_kv_slots; ++slot) {
            const float * ks = &K_all[((size_t) h * n_kv_slots + slot) * D];
            const float * vs = &V_all[((size_t) h * n_kv_slots + slot) * D];
            uint8_t * kd = kbuf.data() + ((size_t) h * kv_cap + slot) * row_b;
            uint8_t * vd = vbuf.data() + ((size_t) h * kv_cap + slot) * row_b;
            if (use_q8) {
                ggml_quantize_chunk(GGML_TYPE_Q8_0, ks, kd, 0, 1, D, nullptr);
                ggml_quantize_chunk(GGML_TYPE_Q8_0, vs, vd, 0, 1, D, nullptr);
            } else {
                auto * kh = reinterpret_cast<ggml_fp16_t *>(kd);
                auto * vh = reinterpret_cast<ggml_fp16_t *>(vd);
                for (int d = 0; d < D; ++d) {
                    kh[d] = ggml_fp32_to_fp16(ks[d]);
                    vh[d] = ggml_fp32_to_fp16(vs[d]);
                }
            }
        }
    }

    // 1. Multi-query path (inkling2_attn_rel_split_multiq_kernel, T >= 2, swa_window = 0)
    std::vector<float> got_multiq((size_t) out_stride * Hq * T);
    {
        struct ggml_init_params gp = { 128 * ggml_tensor_overhead() + ggml_graph_overhead() + 8192, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * t_Q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hq, T);
        ggml_tensor * t_Kc   = ggml_new_tensor_3d(ctx, kv_t, D, kv_cap, Hk);
        ggml_tensor * t_Vc   = ggml_new_tensor_3d(ctx, kv_t, D, kv_cap, Hk);
        ggml_tensor * t_rb   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_rel, rel_ext);
        ggml_tensor * t_R    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_rel, Hq, T);
        ggml_tensor * t_Sink = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Hq, T);
        ggml_tensor * t_Gate = partial_out ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * Hq, T);
        ggml_tensor * t_meta = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        ggml_set_input(t_Q); ggml_set_input(t_Kc); ggml_set_input(t_Vc);
        ggml_set_input(t_rb); ggml_set_input(t_R); ggml_set_input(t_Sink);
        if (t_Gate) ggml_set_input(t_Gate);
        ggml_set_input(t_meta);

        ggml_tensor * rt  = ggml_inkling2_rel_table(ctx, t_rb, t_R, t_Sink);
        ggml_tensor * out = ggml_inkling2_attn_rel(
            ctx, t_Q, t_Kc, t_Vc, rt, t_meta, nullptr, nullptr, t_Gate,
            /*swa_window=*/0, rel_ext, partial_out ? 1 : 0, include_sink ? 1 : 0);
        ggml_set_output(out);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ggml_gallocr_alloc_graph(ga, gf);

        int32_t meta[4] = { pos0, kv_len, kv_start, kv_len };
        ggml_backend_tensor_set(t_Q, Q.data(), 0, Q.size() * sizeof(float));
        ggml_backend_tensor_set(t_Kc, kbuf.data(), 0, kbuf.size());
        ggml_backend_tensor_set(t_Vc, vbuf.data(), 0, vbuf.size());
        ggml_backend_tensor_set(t_rb, rel_bias.data(), 0, rel_bias.size() * sizeof(float));
        ggml_backend_tensor_set(t_R, R.data(), 0, R.size() * sizeof(float));
        ggml_backend_tensor_set(t_Sink, Sink.data(), 0, Sink.size() * sizeof(float));
        if (t_Gate) ggml_backend_tensor_set(t_Gate, Gate.data(), 0, Gate.size() * sizeof(float));
        ggml_backend_tensor_set(t_meta, meta, 0, sizeof(meta));
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_tensor_get(out, got_multiq.data(), 0, got_multiq.size() * sizeof(float));
        ggml_gallocr_free(ga);
        ggml_free(ctx);
    }

    // 2. Single-query baseline (inkling2_attn_rel_split_kernel, T=1 per query token)
    std::vector<float> got_single((size_t) out_stride * Hq * T);
    {
        struct ggml_init_params gp = { 128 * ggml_tensor_overhead() + ggml_graph_overhead() + 8192, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * t_Q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hq, 1);
        ggml_tensor * t_Kc   = ggml_new_tensor_3d(ctx, kv_t, D, kv_cap, Hk);
        ggml_tensor * t_Vc   = ggml_new_tensor_3d(ctx, kv_t, D, kv_cap, Hk);
        ggml_tensor * t_rb   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_rel, rel_ext);
        ggml_tensor * t_R    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_rel, Hq, 1);
        ggml_tensor * t_Sink = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Hq, 1);
        ggml_tensor * t_Gate = partial_out ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * Hq, 1);
        ggml_tensor * t_meta = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        ggml_set_input(t_Q); ggml_set_input(t_Kc); ggml_set_input(t_Vc);
        ggml_set_input(t_rb); ggml_set_input(t_R); ggml_set_input(t_Sink);
        if (t_Gate) ggml_set_input(t_Gate);
        ggml_set_input(t_meta);

        ggml_tensor * rt  = ggml_inkling2_rel_table(ctx, t_rb, t_R, t_Sink);
        ggml_tensor * out = ggml_inkling2_attn_rel(
            ctx, t_Q, t_Kc, t_Vc, rt, t_meta, nullptr, nullptr, t_Gate,
            /*swa_window=*/0, rel_ext, partial_out ? 1 : 0, include_sink ? 1 : 0);
        ggml_set_output(out);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ggml_gallocr_alloc_graph(ga, gf);

        ggml_backend_tensor_set(t_Kc, kbuf.data(), 0, kbuf.size());
        ggml_backend_tensor_set(t_Vc, vbuf.data(), 0, vbuf.size());
        ggml_backend_tensor_set(t_rb, rel_bias.data(), 0, rel_bias.size() * sizeof(float));

        for (int t = 0; t < T; ++t) {
            int32_t meta[4] = { pos0 + t, kv_len, kv_start, kv_len };
            ggml_backend_tensor_set(t_Q,    Q.data()    + (size_t) t * D * Hq,     0, (size_t) D * Hq * sizeof(float));
            ggml_backend_tensor_set(t_R,    R.data()    + (size_t) t * d_rel * Hq, 0, (size_t) d_rel * Hq * sizeof(float));
            ggml_backend_tensor_set(t_Sink, Sink.data() + (size_t) t * Hq,         0, (size_t) Hq * sizeof(float));
            if (t_Gate) ggml_backend_tensor_set(t_Gate, Gate.data() + (size_t) t * D * Hq, 0, (size_t) D * Hq * sizeof(float));
            ggml_backend_tensor_set(t_meta, meta, 0, sizeof(meta));
            ggml_backend_graph_compute(backend, gf);
            ggml_backend_tensor_get(out, got_single.data() + (size_t) t * out_stride * Hq, 0, (size_t) out_stride * Hq * sizeof(float));
        }
        ggml_gallocr_free(ga);
        ggml_free(ctx);
    }

    const float err = max_abs_diff(got_multiq, got_single);
    const float tol = partial_out ? 5e-5f : 1e-5f;
    const bool ok = std::isfinite(err) && err <= tol;
    std::printf(
        "[test_inkling2_ops] split_multiq(%s, T=%d, pos0=%d, kv_start=%d, sink=%d, partial=%d) max_abs_diff=%.3e (tol=%.1e) %s\n",
        use_q8 ? "Q8_0" : "F16", T, pos0, kv_start, (int) include_sink, (int) partial_out, err, tol, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_attn_rel_split_kv_combine(ggml_backend_t backend, bool use_q8,
                                           ggml_backend_t peer = nullptr, ggml_backend_t cpu = nullptr) {
    // Verifies Target-First Split-KV global attention ([0, split_pos) with sink +
    // [split_pos, max_ctx) without sink -> attn_split_combine) matches single contiguous KV
    // across prefill straddling split_pos (T=40), verify straddling split_pos (T=6),
    // and decode after split_pos (T=1), including queries with 0 keys on the remote side!
    const int Hq = 24, Hk = 8, D = 128, rel_ext = 64;
    const int max_ctx = 192, split_pos = 48;
    const int remote_cap = max_ctx - split_pos;
    const ggml_type kv_type = use_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;

    std::mt19937 rng(use_q8 ? 77771 : 77772);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    // Cover both sides of the last unsaturated local query.
    const int N_all = max_ctx;
    std::vector<float> K_all((size_t) D * Hk * N_all), V_all((size_t) D * Hk * N_all);
    std::vector<float> Q_all((size_t) D * Hq * N_all), RT_all((size_t) (rel_ext + 1) * Hq * N_all);
    std::vector<float> G_all((size_t) D * Hq * N_all);
    for (float & v : K_all)  v = dist(rng);
    for (float & v : V_all)  v = dist(rng);
    for (float & v : Q_all)  v = dist(rng);
    for (float & v : RT_all) v = dist(rng) * 0.25f;
    for (float & v : G_all)  v = dist(rng);

    auto run_case = [&](int pos0, int T, const char * tag) -> bool {
        const int kv_len = pos0 + T;
        struct ggml_init_params gp = { 128 * ggml_tensor_overhead() + ggml_graph_overhead() + 8192, nullptr, true };
        ggml_context * ctx = ggml_init(gp);

        // Single contiguous KV caches vs split [0, split_pos) + [split_pos, max_ctx)
        ggml_tensor * t_k_full = ggml_new_tensor_3d(ctx, kv_type, D, max_ctx, Hk);
        ggml_tensor * t_v_full = ggml_new_tensor_3d(ctx, kv_type, D, max_ctx, Hk);
        ggml_tensor * t_k_loc  = ggml_new_tensor_3d(ctx, kv_type, D, split_pos, Hk);
        ggml_tensor * t_v_loc  = ggml_new_tensor_3d(ctx, kv_type, D, split_pos, Hk);
        ggml_tensor * t_k_rem  = ggml_new_tensor_3d(ctx, kv_type, D, remote_cap, Hk);
        ggml_tensor * t_v_rem  = ggml_new_tensor_3d(ctx, kv_type, D, remote_cap, Hk);

        ggml_tensor * t_k_in   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * Hk, kv_len);
        ggml_tensor * t_v_in   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * Hk, kv_len);
        ggml_tensor * t_pos_kv = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kv_len);

        ggml_tensor * t_q      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hq, T);
        ggml_tensor * t_rt     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rel_ext + 1, Hq, T);
        ggml_tensor * t_gate   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * Hq, T);
        ggml_tensor * t_m_full = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        ggml_tensor * t_m_loc  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        ggml_tensor * t_m_rem  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);

        for (ggml_tensor * t : {t_k_full, t_v_full, t_k_loc, t_v_loc, t_k_rem, t_v_rem,
                                t_k_in, t_v_in, t_pos_kv, t_q, t_rt, t_gate, t_m_full, t_m_loc, t_m_rem}) {
            ggml_set_input(t);
        }

        ggml_tensor * kf_dep = ggml_inkling2_kv_write(ctx, t_k_in, t_k_full, t_pos_kv, D, Hk, 0, 0, 22.6f, 1e-6f);
        ggml_tensor * vf_dep = ggml_inkling2_kv_write(ctx, t_v_in, t_v_full, t_pos_kv, D, Hk, 1, 0, 22.6f, 1e-6f);
        ggml_tensor * out_ref = ggml_inkling2_attn_rel(
            ctx, t_q, t_k_full, t_v_full, t_rt, t_m_full, kf_dep, vf_dep, t_gate, 0, rel_ext, 0, 1);

        ggml_tensor * kl_dep = ggml_inkling2_kv_write(ctx, t_k_in, t_k_loc, t_pos_kv, D, Hk, 0, 0, 22.6f, 1e-6f);
        ggml_tensor * vl_dep = ggml_inkling2_kv_write(ctx, t_v_in, t_v_loc, t_pos_kv, D, Hk, 1, 0, 22.6f, 1e-6f);
        ggml_tensor * part_l = ggml_inkling2_attn_rel(
            ctx, t_q, t_k_loc, t_v_loc, t_rt, t_m_loc, kl_dep, vl_dep, nullptr, 0, rel_ext, 1, 1);

        auto * pos_r = peer ? ggml_dup_tensor(ctx, t_pos_kv) : t_pos_kv;
        ggml_set_input(pos_r);
        ggml_tensor * kr_dep = ggml_inkling2_kv_write(ctx, t_k_in, t_k_rem, pos_r, D, Hk, 0, -split_pos, 22.6f, 1e-6f);
        ggml_tensor * vr_dep = ggml_inkling2_kv_write(ctx, t_v_in, t_v_rem, pos_r, D, Hk, 1, -split_pos, 22.6f, 1e-6f);
        ggml_tensor * part_r = ggml_inkling2_attn_rel(
            ctx, t_q, t_k_rem, t_v_rem, t_rt, t_m_rem, kr_dep, vr_dep, nullptr, 0, rel_ext, 1, 0);

        ggml_tensor * out_split = ggml_inkling2_attn_split_combine(ctx, part_l, part_r, t_gate, D, Hq);
        ggml_set_output(out_ref);
        ggml_set_output(out_split);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out_ref);
        ggml_build_forward_expand(gf, out_split);

        // Independently compare both split partials and the merge before
        // and after packing. Use the actual Q/R clipping and tau scaling,
        // with nonzero sink and absolute positions. No tolerance here.
        const bool saturated = pos0 - (split_pos - 1) >= rel_ext;
        const int rows = Hq * T;
        const int q_size = D * rows;
        const int rt_size = (rel_ext + 1) * rows;
        const int local_size = saturated ? 0 : rt_size;
        auto * raw_q = ggml_reshape_2d(ctx, t_q, D * Hq, T);
        auto * raw_r = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16 * Hq, T);
        auto * sink = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Hq, T);
        auto * bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, rel_ext);
        auto * qpos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        for (auto * t : {raw_r, sink, bias, qpos}) ggml_set_input(t);
        auto clip = [&](int layout) {
            const int size = q_size + (layout ? local_size + 17 * rows : rt_size);
            auto * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);
            t->op = GGML_OP_INKLING2_OP;
            t->src[0] = raw_q;
            t->src[2] = raw_r;
            t->src[4] = qpos;
            t->src[5] = bias;
            t->src[6] = sink;
            test_set_op_i32(t, 0, 31);
            test_set_op_i32(t, 1, D);
            test_set_op_i32(t, 2, 16);
            test_set_op_i32(t, 3, Hq);
            test_set_op_f32(t, 4, 2.0f);
            test_set_op_f32(t, 5, 0.75f);
            test_set_op_f32(t, 6, 1e-6f);
            test_set_op_i32(t, 7, 16);
            test_set_op_f32(t, 8, 0.1f);
            test_set_op_i32(t, 9, layout);
            ggml_set_output(t);
            return t;
        };
        auto * full = clip(0);
        auto * packed = clip(saturated ? 2 : 1);
        auto * factors = ggml_view_1d(ctx, packed, 17 * rows, (q_size + local_size) * sizeof(float));
        auto * rebuilt = ggml_dup_tensor(ctx, t_rt);
        rebuilt->op = GGML_OP_INKLING2_OP;
        rebuilt->src[0] = factors;
        auto * bias_r = peer ? ggml_dup_tensor(ctx, bias) : bias;
        ggml_set_input(bias_r);
        rebuilt->src[1] = bias_r;
        test_set_op_i32(rebuilt, 0, 47);
        auto view = [&](ggml_tensor * t, int width, int off) {
            return ggml_view_3d(ctx, t, width, Hq, T, width * sizeof(float),
                                width * Hq * sizeof(float), off * sizeof(float));
        };
        auto * table = view(full, rel_ext + 1, q_size);
        auto * local = saturated ? view(packed, 1, q_size + 16 * rows) : view(packed, rel_ext + 1, q_size);
        auto * qa = view(full, D, 0);
        auto * qb = view(packed, D, 0);
        auto left = [&](ggml_tensor * q, ggml_tensor * rt) {
            return ggml_inkling2_attn_rel(ctx, q, t_k_loc, t_v_loc, rt, t_m_loc, kl_dep, vl_dep,
                                          nullptr, 0, (int) rt->ne[0] - 1, 1, 1);
        };
        auto right = [&](ggml_tensor * q, ggml_tensor * rt) {
            return ggml_inkling2_attn_rel(ctx, q, t_k_rem, t_v_rem, rt, t_m_rem, kr_dep, vr_dep,
                                          nullptr, 0, rel_ext, 1, 0);
        };
        auto * la = left(qa, table);
        auto * ra = right(qa, table);
        auto * lb = left(qb, local);
        auto * rb = right(qb, rebuilt);
        auto * ma = ggml_inkling2_attn_split_combine(ctx, la, ra, t_gate, D, Hq);
        auto * mb = ggml_inkling2_attn_split_combine(ctx, lb, rb, t_gate, D, Hq);
        for (auto * t : {rebuilt, la, ra, lb, rb, ma, mb}) ggml_set_output(t);
        ggml_build_forward_expand(gf, ma);
        ggml_build_forward_expand(gf, rb);
        ggml_build_forward_expand(gf, lb);
        ggml_build_forward_expand(gf, mb);
        ggml_gallocr_t ga = nullptr;
        ggml_backend_sched_t sched = nullptr;
        if (peer) {
            // Run both remote partials on the same physical peer. One
            // receives the full table, the other only R and -sink.
            ggml_backend_t owners[] = {backend, peer, cpu};
            sched = ggml_backend_sched_new(owners, nullptr, 3, 256, true, false);
            ggml_backend_sched_add_late_cross_input_split_node(sched, mb);
            for (auto * t : {t_k_full, t_v_full, t_k_loc, t_v_loc, t_k_in, t_v_in, t_pos_kv,
                             t_q, t_rt, t_gate, t_m_full, t_m_loc, raw_r, sink, bias, qpos,
                             kf_dep, vf_dep, kl_dep, vl_dep, out_ref, part_l, out_split,
                             full, packed, la, lb, ma, mb}) {
                ggml_backend_sched_set_tensor_backend(sched, t, backend);
            }
            for (auto * t : {t_k_rem, t_v_rem, pos_r, t_m_rem, bias_r, kr_dep, vr_dep, part_r, ra, rebuilt, rb}) {
                ggml_backend_sched_set_tensor_backend(sched, t, peer);
            }
        } else {
            ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        }
        if (!(sched ? ggml_backend_sched_alloc_graph(sched, gf) : ggml_gallocr_alloc_graph(ga, gf))) {
            if (sched) ggml_backend_sched_free(sched);
            if (ga) ggml_gallocr_free(ga);
            ggml_free(ctx);
            return false;
        }

        std::vector<int32_t> pos_kv(kv_len);
        for (int i = 0; i < kv_len; ++i) pos_kv[i] = i;
        int32_t m_full[4] = { pos0, kv_len, 0, kv_len };
        int32_t m_loc[4]  = { pos0, kv_len, 0, std::min(kv_len, split_pos) };
        int32_t m_rem[4]  = { pos0, kv_len, split_pos, kv_len };

        ggml_backend_tensor_set(t_k_in,   K_all.data(), 0, (size_t) D * Hk * kv_len * sizeof(float));
        ggml_backend_tensor_set(t_v_in,   V_all.data(), 0, (size_t) D * Hk * kv_len * sizeof(float));
        ggml_backend_tensor_set(t_pos_kv, pos_kv.data(), 0, pos_kv.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_q,      Q_all.data()  + (size_t) pos0 * D * Hq, 0, (size_t) D * Hq * T * sizeof(float));
        ggml_backend_tensor_set(t_rt,     RT_all.data() + (size_t) pos0 * (rel_ext + 1) * Hq, 0, (size_t) (rel_ext + 1) * Hq * T * sizeof(float));
        ggml_backend_tensor_set(t_gate,   G_all.data()  + (size_t) pos0 * D * Hq, 0, (size_t) D * Hq * T * sizeof(float));
        ggml_backend_tensor_set(t_m_full, m_full, 0, sizeof(m_full));
        ggml_backend_tensor_set(t_m_loc,  m_loc,  0, sizeof(m_loc));
        if (peer) ggml_backend_tensor_set(pos_r, pos_kv.data(), 0, ggml_nbytes(pos_r));
        ggml_backend_tensor_set(t_m_rem,  m_rem,  0, sizeof(m_rem));
        for (auto * t : {bias, sink, raw_r}) {
            std::vector<float> data(ggml_nelements(t));
            for (float & v : data) v = dist(rng);
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            if (peer && t == bias) ggml_backend_tensor_set(bias_r, data.data(), 0, ggml_nbytes(bias_r));
        }
        ggml_backend_tensor_set(qpos, pos_kv.data() + pos0, 0, ggml_nbytes(qpos));

        const auto status = sched ? ggml_backend_sched_graph_compute(sched, gf)
                                  : ggml_backend_graph_compute(backend, gf);
        auto same_bits = [](ggml_tensor * a, ggml_tensor * b) {
            std::vector<uint8_t> av(ggml_nbytes(a)), bv(ggml_nbytes(b));
            ggml_backend_tensor_get(a, av.data(), 0, av.size());
            ggml_backend_tensor_get(b, bv.data(), 0, bv.size());
            return av == bv;
        };
        const bool exact = status == GGML_STATUS_SUCCESS &&
            ggml_nbytes(rebuilt->src[0]) == (size_t) rows * 17 * sizeof(float) &&
            same_bits(qa, qb) && same_bits(table, rebuilt) &&
            (saturated || same_bits(table, local)) && same_bits(la, lb) && same_bits(ra, rb) && same_bits(ma, mb);

        std::vector<float> v_ref((size_t) D * Hq * T), v_split((size_t) D * Hq * T);
        ggml_backend_tensor_get(out_ref,   v_ref.data(),   0, v_ref.size() * sizeof(float));
        ggml_backend_tensor_get(out_split, v_split.data(), 0, v_split.size() * sizeof(float));
        if (sched) ggml_backend_sched_free(sched);
        if (ga) ggml_gallocr_free(ga);
        ggml_free(ctx);

        const float err = max_abs_diff(v_split, v_ref);
        const float tol = (T > 16) ? 2e-3f : 2e-5f;
        const bool ok = exact && std::isfinite(err) && err <= tol;
        std::printf("[test_inkling2_ops] split_kv_combine(%s, %s, pos0=%d, T=%d, split=%d) max_abs_diff=%.3e (tol=%.1e) %s\n",
                    use_q8 ? "Q8_0" : "F16", tag, pos0, T, split_pos, err, tol, ok ? "PASS" : "FAIL");
        return ok;
    };

    bool ok = true;
    if (peer) {
        for (int t : {1, 4, 8}) {
            for (int pos : {split_pos - 1, split_pos + rel_ext - 1, split_pos + rel_ext - 2}) {
                ok &= run_case(pos, t, "dual_gpu");
            }
        }
        return ok;
    }
    ok &= run_case(32, 40, "prefill_straddle"); // T=40 (WMMA/prefill), q in [32,72) straddles 48
    ok &= run_case(45, 6,  "verify_straddle");  // T=6 (split_multiq), q in [45,51) straddles 48
    ok &= run_case(60, 1,  "decode_post");      // T=1 (split_kernel), q=60 > 48
    ok &= run_case(20, 4,  "verify_pre_empty"); // T=4, remote side has 0 keys
    for (int t = 1; t <= 8; ++t) {
        for (int pos : {split_pos - t, split_pos - 1, split_pos, split_pos + rel_ext - 2,
                        split_pos + rel_ext - 1, split_pos + rel_ext + 1}) {
            ok &= run_case(pos, t, "split_boundary");
        }
    }
    ok &= run_case(112, 64, "saturated_prefill");
    return ok;
}

// ─── Test: Multi-Slot TREE_ATTN_REL (subop 35) per-plane prefix_len_buf[plane] ─
static bool test_2dsd_multislot_tree_attn_rel(ggml_backend_t backend) {
    const int D = 128, Hk = 2, GQA = 3, Hq = Hk * GQA;
    const int cap = 32, S = 8, P = 4, T = 4, rel_ext = 64, path_w = 8, m_stride = 11 + path_w;
    const int32_t pref_lens[P] = { 3, 9, 5, 14 };
    const int32_t q_planes[T]  = { 0, 1, 2, 3 };
    const int32_t q_extra[T]   = { 2, 1, 3, 2 }; // uncommitted tree ancestors + self

    std::mt19937 rng(3535);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    std::vector<float> q((size_t) D * Hq * T);
    std::vector<ggml_fp16_t> pk((size_t) D * cap * Hk * P), pv((size_t) D * cap * Hk * P);
    std::vector<ggml_fp16_t> tk((size_t) D * S   * Hk * P), tv((size_t) D * S   * Hk * P);
    std::vector<float> rt((size_t) (rel_ext + 1) * Hq * T), gate((size_t) D * Hq * T);
    for (float & v : q)    v = dist(rng);
    for (float & v : rt)   v = dist(rng) * 0.3f;
    for (float & v : gate) v = dist(rng);
    for (auto & v : pk) v = ggml_fp32_to_fp16(dist(rng));
    for (auto & v : pv) v = ggml_fp32_to_fp16(dist(rng));
    for (auto & v : tk) v = ggml_fp32_to_fp16(dist(rng));
    for (auto & v : tv) v = ggml_fp32_to_fp16(dist(rng));

    std::vector<int32_t> meta((size_t) T * m_stride, -1);
    for (int t = 0; t < T; ++t) {
        int32_t * mt = meta.data() + (size_t) t * m_stride;
        const int p = q_planes[t];
        mt[0] = q_extra[t] - 1;
        mt[1] = pref_lens[p] + q_extra[t] - 1;
        mt[2] = p;
        mt[3] = 0;
        mt[4] = 0;
        for (int e = 0; e < q_extra[t]; ++e) mt[11 + e] = e;
    }

    auto run_one = [&](const int32_t * pl_ptr, int pl_n, int single_row) -> std::vector<float> {
        const int rows = (single_row >= 0) ? 1 : T;
        struct ggml_init_params gp = { 32 * ggml_tensor_overhead() + ggml_graph_overhead() + (2 << 20), nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * t_q  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hq, rows);
        ggml_tensor * t_pk = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, cap, Hk, P);
        ggml_tensor * t_pv = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, cap, Hk, P);
        ggml_tensor * t_tk = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, S,   Hk, P);
        ggml_tensor * t_tv = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, S,   Hk, P);
        ggml_tensor * t_rt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rel_ext + 1, Hq, rows);
        ggml_tensor * t_mt = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, m_stride, rows);
        ggml_tensor * t_pl = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, pl_n);
        ggml_tensor * t_gt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * Hq, rows);
        ggml_set_input(t_q); ggml_set_input(t_pk); ggml_set_input(t_pv);
        ggml_set_input(t_tk); ggml_set_input(t_tv); ggml_set_input(t_rt);
        ggml_set_input(t_mt); ggml_set_input(t_pl); ggml_set_input(t_gt);

        ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * Hq, rows);
        dst->op = GGML_OP_INKLING2_OP;
        dst->src[0] = t_q;  dst->src[1] = t_pk; dst->src[2] = t_pv;
        dst->src[3] = t_tk; dst->src[4] = t_tv; dst->src[5] = t_rt;
        dst->src[6] = t_mt; dst->src[7] = t_pl; dst->src[8] = t_gt;
        test_set_op_i32(dst, 0, 35);
        test_set_op_i32(dst, 1, 0);
        test_set_op_i32(dst, 2, rel_ext);
        test_set_op_i32(dst, 3, m_stride);
        test_set_op_i32(dst, 4, path_w);
        ggml_set_output(dst);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ggml_gallocr_alloc_graph(ga, gf);

        const int r0 = (single_row >= 0) ? single_row : 0;
        ggml_backend_tensor_set(t_q,  q.data()    + (size_t) r0 * D * Hq,           0, (size_t) rows * D * Hq * sizeof(float));
        ggml_backend_tensor_set(t_pk, pk.data(),                                    0, pk.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_pv, pv.data(),                                    0, pv.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_tk, tk.data(),                                    0, tk.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_tv, tv.data(),                                    0, tv.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_rt, rt.data()   + (size_t) r0 * (rel_ext + 1) * Hq, 0, (size_t) rows * (rel_ext + 1) * Hq * sizeof(float));
        ggml_backend_tensor_set(t_mt, meta.data() + (size_t) r0 * m_stride,         0, (size_t) rows * m_stride * sizeof(int32_t));
        ggml_backend_tensor_set(t_pl, pl_ptr,                                       0, (size_t) pl_n * sizeof(int32_t));
        ggml_backend_tensor_set(t_gt, gate.data() + (size_t) r0 * D * Hq,           0, (size_t) rows * D * Hq * sizeof(float));

        ggml_backend_graph_compute(backend, gf);
        std::vector<float> out((size_t) D * Hq * rows);
        ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
        ggml_gallocr_free(ga);
        ggml_free(ctx);
        return out;
    };

    const std::vector<float> batched = run_one(pref_lens, P, -1);
    float max_err = 0.0f;
    for (int t = 0; t < T; ++t) {
        const int32_t pl1 = pref_lens[q_planes[t]];
        const std::vector<float> ref = run_one(&pl1, 1, t);
        std::vector<float> got(batched.begin() + (ptrdiff_t) t * D * Hq,
                               batched.begin() + (ptrdiff_t) (t + 1) * D * Hq);
        max_err = std::max(max_err, max_abs_diff(ref, got));
    }
    std::printf("[test_inkling2_ops] 2dsd_multislot_attn_rel: max_err=%.3e\n", max_err);
    return max_err < 1e-6f;
}

// ─── Test: Non-greedy Seeded Parity & N=4 Concurrent Batched 2DSD Sessions ──
static bool test_2dsd_nongreedy_and_multislot_session() {
    using namespace luce::common;
    auto synth_logits = [](uint32_t h, int depth) -> std::array<float, 8> {
        std::array<float, 8> lg{};
        for (int v = 0; v < 8; ++v) {
            uint32_t x = h * 2654435761u + (uint32_t) (v * 97 + depth * 31);
            x ^= x >> 13; x *= 1274126177u; x ^= x >> 16;
            lg[(size_t) v] = ((float) (x & 1023u) / 1024.0f) * 3.0f - 1.5f;
        }
        return lg;
    };
    auto argmax8 = [](const std::array<float, 8> & lg) -> int32_t {
        int32_t best = 0;
        for (int i = 1; i < 8; ++i) if (lg[(size_t) i] > lg[(size_t) best]) best = i;
        return best;
    };
    auto sample8 = [](const float * lg, std::mt19937 & rng, float temp) -> int32_t {
        float mx = lg[0];
        for (int i = 1; i < 8; ++i) mx = std::max(mx, lg[i]);
        double probs[8], Z = 0.0;
        for (int i = 0; i < 8; ++i) { probs[i] = std::exp((lg[i] - mx) / temp); Z += probs[i]; }
        std::uniform_real_distribution<double> u01(0.0, Z);
        const double r = u01(rng);
        double acc = 0.0;
        for (int i = 0; i < 8; ++i) {
            acc += probs[i];
            if (r <= acc || i == 7) return i;
        }
        return 7;
    };
    auto seq_hash = [](const std::vector<int32_t> & seq) -> uint32_t {
        uint32_t h = 2166136261u;
        for (int32_t t : seq) { h ^= (uint32_t) t; h *= 16777619u; }
        return h;
    };

    // 1. Non-greedy seeded parity: 2DSD stage2b with stochastic hooks MUST match AR bit-for-bit!
    const float temp = 0.8f;
    const uint32_t seed = 424242u;
    const int n_gen = 32;
    const std::vector<int32_t> prompt = { 1, 5, 2, 7 };

    std::vector<int32_t> ar_toks;
    {
        std::mt19937 rng(seed);
        std::vector<int32_t> ctx = prompt;
        auto lg0 = synth_logits(seq_hash(ctx), 3);
        int32_t tok = sample8(lg0.data(), rng, temp);
        ar_toks.push_back(tok);
        for (int i = 1; i < n_gen; ++i) {
            ctx.push_back(tok);
            auto lg = synth_logits(seq_hash(ctx), 3);
            tok = sample8(lg.data(), rng, temp);
            ar_toks.push_back(tok);
        }
    }

    struct MockStochRunner final : public Inkling2TwoDSDRunner {
        std::vector<int32_t> committed;
        std::vector<int32_t> slot_tok;
        std::vector<std::array<float, 8>> last_readout_logits;
        decltype(synth_logits) & fn_lg;
        decltype(argmax8) & fn_am;
        decltype(seq_hash) & fn_sh;
        MockStochRunner(std::vector<int32_t> p, decltype(synth_logits) & fl, decltype(argmax8) & fa, decltype(seq_hash) & fs)
            : committed(std::move(p)), slot_tok(129, 0), fn_lg(fl), fn_am(fa), fn_sh(fs) {}
        int prefix_length() const override { return (int) committed.size(); }
        int max_nodes() const override { return 128; }
        int max_ctx() const override { return 256; }
        bool advance_nodes(const std::vector<Inkling2TwoDSDNodeDesc> & nodes, uint32_t readout_mask,
                           std::vector<int> & out_rows, std::vector<int32_t> & out_argmax) override {
            out_rows.clear(); out_argmax.clear(); last_readout_logits.clear();
            for (int i = 0; i < (int) nodes.size(); ++i) {
                const auto & nd = nodes[(size_t) i];
                slot_tok[(size_t) nd.slot] = nd.token;
                const int new_d = nd.depth + 1;
                if ((readout_mask & (1u << new_d)) != 0u) {
                    std::vector<int32_t> path = committed;
                    for (int anc : nd.ancestors) path.push_back(slot_tok[(size_t) anc]);
                    path.push_back(nd.token);
                    auto lg = fn_lg(fn_sh(path), new_d);
                    out_rows.push_back(i);
                    out_argmax.push_back(fn_am(lg));
                    last_readout_logits.push_back(lg);
                }
            }
            return true;
        }
        bool commit_nodes(const int * slots, int n) override {
            for (int i = 0; i < n; ++i) committed.push_back(slot_tok[(size_t) slots[i]]);
            return true;
        }
        bool draft_batch(const std::vector<Inkling2TwoDSDDraftReq> & reqs,
                         std::vector<Inkling2TwoDSDDraftOut> & out) override {
            out.clear();
            for (const auto & r : reqs) {
                Inkling2TwoDSDDraftOut o;
                std::vector<int32_t> path = committed;
                for (int anc : r.span_slots) path.push_back(slot_tok[(size_t) anc]);
                path.push_back(r.head_token);
                for (int s = 0; s < 5; ++s) {
                    auto lg = fn_lg(fn_sh(path), 3);
                    int32_t tk = fn_am(lg);
                    o.tokens.push_back(tk);
                    o.confidence.push_back(0.9f);
                    path.push_back(tk);
                }
                out.push_back(std::move(o));
            }
            return true;
        }
    };

    std::vector<int32_t> td_toks;
    {
        std::mt19937 rng(seed);
        MockStochRunner runner(prompt, synth_logits, argmax8, seq_hash);
        auto lg0 = synth_logits(seq_hash(prompt), 3);
        int32_t first_tok = sample8(lg0.data(), rng, temp);

        Inkling2TwoDSDSamplerHooks hooks;
        hooks.capture = [&](int r_idx, Inkling2TwoDSDDepthRSample & out) {
            const auto & lg = runner.last_readout_logits[(size_t) r_idx];
            out.logits.assign(lg.begin(), lg.end());
        };
        hooks.sample = [&](const Inkling2TwoDSDDepthRSample & payload, int /*pos*/) -> int32_t {
            if (payload.logits.size() == 8) return sample8(payload.logits.data(), rng, temp);
            return -1;
        };

        Inkling2TwoDSDConfig cfg;
        cfg.stage = Inkling2TwoDSDStage::Stage2b;
        cfg.k = 6;
        Inkling2TwoDSDStats st;
        std::string err;
        auto on_commit = [&](int32_t & tok) -> bool {
            td_toks.push_back(tok);
            return (int) td_toks.size() < n_gen;
        };
        if (!inkling2_2dsd_run(runner, cfg, first_tok, n_gen, on_commit, &hooks, st, err)) {
            std::fprintf(stderr, "[test_inkling2_ops] non-greedy 2dsd failed: %s\n", err.c_str());
            return false;
        }
    }
    const bool ok_nongreedy = (ar_toks == td_toks);

    // 2. N=4 concurrent batched Inkling2TwoDSDSession parity vs independent AR
    constexpr int N = 4;
    std::vector<std::vector<int32_t>> prompts_n = {
        { 1, 2, 3 }, { 4, 5, 6, 7, 0 }, { 2, 2, 1, 6 }, { 7, 3, 5, 1, 4, 2 }
    };
    std::vector<std::vector<int32_t>> ref_n(N), got_n(N);
    for (int s = 0; s < N; ++s) {
        std::vector<int32_t> ctx = prompts_n[(size_t) s];
        int32_t tok = argmax8(synth_logits(seq_hash(ctx), 3));
        ref_n[(size_t) s].push_back(tok);
        for (int i = 1; i < 20; ++i) {
            ctx.push_back(tok);
            tok = argmax8(synth_logits(seq_hash(ctx), 3));
            ref_n[(size_t) s].push_back(tok);
        }
    }

    std::vector<std::unique_ptr<MockStochRunner>> runners(N);
    std::vector<Inkling2TwoDSDStats> stats_n(N);
    std::vector<std::unique_ptr<Inkling2TwoDSDSession>> sessions(N);
    Inkling2TwoDSDConfig conc_cfg = inkling2_2dsd_config_for_concurrency(3, 6, N);
    for (int s = 0; s < N; ++s) {
        runners[(size_t) s] = std::make_unique<MockStochRunner>(prompts_n[(size_t) s], synth_logits, argmax8, seq_hash);
        sessions[(size_t) s] = std::make_unique<Inkling2TwoDSDSession>(*runners[(size_t) s], conc_cfg, stats_n[(size_t) s], 256);
        int32_t first_tok = argmax8(synth_logits(seq_hash(prompts_n[(size_t) s]), 3));
        got_n[(size_t) s].push_back(first_tok);
        std::string err;
        if (!sessions[(size_t) s]->seed_cursor(first_tok, (int) prompts_n[(size_t) s].size(), err)) return false;
    }

    std::vector<bool> done_n(N, false);
    for (int iter = 0; iter < 100; ++iter) {
        bool any = false;
        for (int s = 0; s < N; ++s) if (!done_n[(size_t) s]) any = true;
        if (!any) break;

        std::vector<Inkling2TwoDSDNodeDesc> combined;
        std::vector<int> owner, local_pos;
        std::vector<std::vector<int>> active_ids(N);
        uint32_t mask = 0u;
        for (int s = 0; s < N; ++s) {
            if (done_n[(size_t) s]) continue;
            std::vector<Inkling2TwoDSDDraftReq> reqs;
            std::vector<int> ph, pw;
            sessions[(size_t) s]->collect_draft_reqs(reqs, ph, pw);
            if (!reqs.empty()) {
                std::vector<Inkling2TwoDSDDraftOut> outs;
                runners[(size_t) s]->draft_batch(reqs, outs);
                sessions[(size_t) s]->apply_draft_outs(ph, pw, outs);
            }
            std::vector<Inkling2TwoDSDNodeDesc> ds;
            std::string err;
            if (!sessions[(size_t) s]->collect_active(active_ids[(size_t) s], ds, err)) return false;
            mask |= sessions[(size_t) s]->readout_mask();
            for (int r = 0; r < (int) ds.size(); ++r) {
                ds[(size_t) r].seq_slot = s;
                combined.push_back(std::move(ds[(size_t) r]));
                owner.push_back(s);
                local_pos.push_back(r);
            }
        }

        // Batched target advance across all N slots together
        std::vector<std::vector<int>> per_r(N);
        std::vector<std::vector<int32_t>> per_am(N);
        for (int i = 0; i < (int) combined.size(); ++i) {
            const auto & nd = combined[(size_t) i];
            const int s = owner[(size_t) i];
            runners[(size_t) s]->slot_tok[(size_t) nd.slot] = nd.token;
            const int new_d = nd.depth + 1;
            if ((mask & (1u << new_d)) != 0u) {
                std::vector<int32_t> path = runners[(size_t) s]->committed;
                for (int anc : nd.ancestors) path.push_back(runners[(size_t) s]->slot_tok[(size_t) anc]);
                path.push_back(nd.token);
                per_r[(size_t) s].push_back(local_pos[(size_t) i]);
                per_am[(size_t) s].push_back(argmax8(synth_logits(seq_hash(path), new_d)));
            }
        }
        for (int s = 0; s < N; ++s) {
            if (done_n[(size_t) s]) continue;
            bool stopped = false;
            std::string err;
            auto on_commit = [&](int32_t & tok) -> bool {
                got_n[(size_t) s].push_back(tok);
                return (int) got_n[(size_t) s].size() < 20;
            };
            if (!sessions[(size_t) s]->apply_step_and_verify(active_ids[(size_t) s], per_r[(size_t) s], per_am[(size_t) s], on_commit, stopped, err)) {
                return false;
            }
            if (stopped || (int) got_n[(size_t) s].size() >= 20) done_n[(size_t) s] = true;
        }
    }
    bool ok_conc = true;
    for (int s = 0; s < N; ++s) {
        if (got_n[(size_t) s] != ref_n[(size_t) s]) ok_conc = false;
    }

    std::printf("[test_inkling2_ops] 2dsd_nongreedy_and_conc: nongreedy_parity=%d conc_n4_parity=%d\n",
                ok_nongreedy ? 1 : 0, ok_conc ? 1 : 0);
    return ok_nongreedy && ok_conc;
}

} // namespace

int main(int argc, char ** argv) {
    bool cpu_only = false;
    int gpu = 0;
    if (const char * e = std::getenv("LUCE_TEST_GPU")) gpu = std::atoi(e);
    if (argc > 1) {
        if (std::strcmp(argv[1], "--cpu-only") == 0) cpu_only = true;
        else gpu = std::atoi(argv[1]);
    }
    if (cpu_only) {
        bool ok = true;
        ok &= test_2dsd_mask_embedding_pt();
        ok &= test_2dsd_executor();
        ok &= test_2dsd_nongreedy_and_multislot_session();
        std::printf("[test_inkling2_ops] (cpu-only) %s\n", ok ? "ALL PASSED" : "FAILED");
        return ok ? 0 : 1;
    }

    ggml_backend_t backend = ggml_backend_cuda_init(gpu);
    if (!backend) {
        std::fprintf(stderr, "[test_inkling2_ops] no GPU %d available, skipping\n", gpu);
        return 77;
    }

    bool ok = true;
    ok &= test_situ(backend);
    ok &= test_sconv(backend);
    ok &= test_sconv_inplace_prefill_vec4(backend, 12);
    ok &= test_sconv_inplace_prefill_vec4(backend, 128);
    ok &= test_attn_rel(backend, false, 1,  97);  // F16 decode T=1
    ok &= test_attn_rel(backend, true,  8,  97);  // Q8_0 verify T=8
    ok &= test_attn_rel(backend, false, 32, 32);  // F16 prefill T=32 (WMMA!)
    ok &= test_attn_rel(backend, true,  32, 32);  // Q8_0 prefill T=32 (WMMA!)
    ok &= test_attn_rel(backend, true,  64, 64);  // Q8_0 prefill T=64 (WMMA!)
    for (bool q8 : {false, true}) {
        for (bool sink : {false, true}) {
            for (int T : {2, 7, 8, 9, 12, 16}) {
                ok &= test_attn_rel_split_multiq_parity(backend, q8, T, 256, 0, sink, false);
            }
            // total_keys < 32 and kv_start > 0 edge cases
            ok &= test_attn_rel_split_multiq_parity(backend, q8, 6, 300, 290, sink, false);
            // partial_out = 1 with kv_start > 0 and multi-pass T = 12
            ok &= test_attn_rel_split_multiq_parity(backend, q8, 4,  256, 100, sink, true);
            ok &= test_attn_rel_split_multiq_parity(backend, q8, 12, 256, 100, sink, true);
        }
    }
    ok &= test_attn_rel_split_kv_combine(backend, false);
    ok &= test_attn_rel_split_kv_combine(backend, true);
    if (ggml_backend_cuda_get_device_count() > 1) {
        auto peer = ggml_backend_cuda_init(gpu == 0 ? 1 : 0);
        auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (peer && cpu) {
            ok &= test_attn_rel_split_kv_combine(backend, false, peer, cpu);
            ok &= test_attn_rel_split_kv_combine(backend, true, peer, cpu);
        } else {
            ok = false;
        }
        if (cpu) ggml_backend_free(cpu);
        if (peer) ggml_backend_free(peer);
    }
    ok &= test_sigmoid_topk(backend);
    ok &= test_dynamic_split_lut(backend);
    ok &= test_dspark_topk(backend);
    ok &= test_dspark_markov_argmax(backend);
    ok &= test_dspark_markov_top_cands(backend, true, false);
    ok &= test_dspark_markov_top_cands(backend, true, true);
    ok &= test_dspark_markov_top_cands(backend, false, false);
    ok &= test_moe_masked_sum(backend);
    ok &= test_time_parallel_epilogue(backend);
    ok &= test_sconv_kv_write_and_clip_r(backend);
    ok &= test_2dsd_tree_ops(backend, false);
    ok &= test_2dsd_tree_ops(backend, true);
    ok &= test_2dsd_drafter_and_flags(backend);
    ok &= test_2dsd_mask_embedding_pt();
    ok &= test_2dsd_executor();
    ok &= test_2dsd_p0_fused_ops(backend);
    ok &= test_2dsd_shortlist_replay(backend);
    ok &= test_2dsd_multislot_tree_attn_rel(backend);
    ok &= test_2dsd_nongreedy_and_multislot_session();

    ggml_backend_free(backend);
    std::printf("[test_inkling2_ops] %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}

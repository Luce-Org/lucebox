// NemoChonk graph: hyper-connections, GDP (gated delta net), sparse DSA
// attention with lightning indexer, dense + MoE FFN, two-device placement.
#include "nemochonk_graph.h"

#include "internal.h"
#include "common/cuda_graph_overrides.h"
#include "common/mmid_adaptive_k.h"
#include "common/moe_router_graph.h"
#include "common/platform_env.h"

#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

namespace luce::common {

size_t nemochonk_prefill_mem_budget_bytes() {
    static const size_t budget = []() -> size_t {
        const char * v = std::getenv("NEMOCHONK_PREFILL_MEM_MB");
        if (v && v[0]) {
            char * end = nullptr;
            const long long mb = std::strtoll(v, &end, 10);
            if (end != v && *end == '\0') {
                if (mb > 0) return (size_t) mb << 20;
                if (mb == 0) return 0;
            }
        }
        return (size_t) 96 << 20;
    }();
    return budget;
}

int nemochonk_prefill_chunk_for_pos(int pos0, int want, int max_ctx, int max_ctx_pad) {
    if (want <= 0) return 1;
    const size_t budget = nemochonk_prefill_mem_budget_bytes();
    if (budget == 0) return want;
    // Peak transient bytes per (KV position * token) in the sparse path:
    //   F32 base mask 4 + F32 indexer scores 4 + F32 masked mask 4 +
    //   F16 attention mask 2 + tiled top-k workspace ~3 = ~11-12; use 16 for
    //   headroom (attention/moe activations, alignment, pool slack).
    constexpr size_t bytes_per_kv_token = 16;
    const int ctx = max_ctx > 0 ? max_ctx : 8192;
    int64_t max_pad = max_ctx_pad > 0 ? (int64_t) max_ctx_pad
                                       : (int64_t) (((ctx + 255) / 256) * 256);
    if (max_pad <= 0) max_pad = 256;
    int64_t kv_bound = (int64_t) pos0 + std::max(1, want);
    if (kv_bound > max_pad) kv_bound = max_pad;
    kv_bound = ((kv_bound + 255) / 256) * 256;
    if (kv_bound < 256) kv_bound = 256;
    const int64_t max_tokens =
        (int64_t) (budget / (bytes_per_kv_token * (size_t) kv_bound));
    if (max_tokens <= 0) return 1;
    return (int) std::min<int64_t>((int64_t) want, max_tokens);
}

namespace {

bool nemochonk_profile_enabled() {
    static const bool enabled = env_flag_enabled("NEMOCHONK_PROFILE");
    return enabled;
}

bool nemochonk_gdn_debug_enabled() {
    return env_flag_enabled("NEMOCHONK_GDN_DEBUG");
}

bool nemochonk_mtp_debug_enabled() {
    return env_flag_enabled("NEMOCHONK_MTP_DEBUG");
}

void invalidate_ctx_graphs(ggml_context * ctx, ggml_backend_t target_backend,
                           ggml_backend_t expert_backend) {
    if (!ctx) return;
    const void * base = ggml_get_mem_buffer(ctx);
    const size_t size = ggml_get_mem_size(ctx);
    if (!base || size == 0) return;
    if (target_backend) ggml_backend_cuda_graph_invalidate_range(target_backend, base, size);
    if (expert_backend) ggml_backend_cuda_graph_invalidate_range(expert_backend, base, size);
}

struct Builder {
    ggml_context * c = nullptr;
    ggml_cgraph * gf = nullptr;
    const NemoChonkWeights & w;
    NemochonkCache & cache;
    int pos0 = 0;
    int T = 0;
    int kv_len = 0;
    int kv_pad = 0;
    ggml_tensor * kq_mask_base = nullptr;
    ggml_tensor * pos_idx = nullptr;  // I64 [T] row indices for cache writes (stable graphs)
    std::vector<ggml_tensor *> expert_nodes;
    bool verify = false;

    Builder(ggml_context * ctx, ggml_cgraph * graph, const NemoChonkWeights & weights,
            NemochonkCache & cache_in, int p0, int n_tokens, int mask_width)
        : c(ctx), gf(graph), w(weights), cache(cache_in), pos0(p0), T(n_tokens), kv_len(p0 + n_tokens),
          kv_pad(mask_width) {}

    ggml_tensor * mm(ggml_tensor * weight, ggml_tensor * x) const {
        return ggml_mul_mat(c, weight, x);
    }

    ggml_tensor * read_streams(ggml_tensor * streams, ggml_tensor * weight, ggml_tensor * norm) const {
        return ggml_nemo_hc_read(c, streams, weight, norm, w.rms_eps);
    }

    ggml_tensor * write_streams(ggml_tensor * streams, ggml_tensor * mix, ggml_tensor * write_w,
                                ggml_tensor * update) const {
        return ggml_nemo_hc_write(c, streams, mix, write_w, update);
    }

    ggml_tensor * relu_clamp_sqr(ggml_tensor * x, bool mark_expert = false) {
        if (w.relu_clamp > 0.0f && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) {
            ggml_tensor * y = ggml_nemo_relu_sqr(c, x, w.relu_clamp);
            if (mark_expert) expert_nodes.push_back(y);
            return y;
        }
        if (w.relu_clamp > 0.0f) {
            x = ggml_scale(c, x, 1.0f / w.relu_clamp);
            if (mark_expert) expert_nodes.push_back(x);
            x = ggml_tanh(c, x);
            if (mark_expert) expert_nodes.push_back(x);
            x = ggml_scale(c, x, w.relu_clamp);
            if (mark_expert) expert_nodes.push_back(x);
        }
        x = ggml_relu(c, x);
        if (mark_expert) expert_nodes.push_back(x);
        x = ggml_sqr(c, x);
        if (mark_expert) expert_nodes.push_back(x);
        return x;
    }

    ggml_tensor * build_dense(ggml_tensor * x, const NemoChonkLayer & L) {
        ggml_tensor * up = mm(L.ffn_up, x);
        ggml_tensor * act = relu_clamp_sqr(up);
        return mm(L.ffn_down, act);
    }

    ggml_tensor * build_moe(ggml_tensor * x, ggml_tensor * routed, const NemoChonkLayer & L) {
        const int n_used = w.n_expert_used;
        const int dim = w.moe_latent_size;

        ggml_tensor * logits = mm(L.ffn_gate_inp, routed);       // [n_expert, T]
        ggml_tensor * selected = nullptr;
        ggml_tensor * weights = nullptr;
        ggml_tensor * weights2d = nullptr;
        if (!w.router_bias_on_logits) {
            TopKMoeRouterResult router = build_sigmoid_topk_moe_router(
                c, gf, logits, L.exp_probs_b, w.n_expert, n_used, T,
                w.expert_weights_norm, w.expert_weights_scale,
                /*expand_weights=*/false);
            selected = router.selected;
            weights = router.weights_3d;
            weights2d = router.weights_2d;
        } else {
            ggml_tensor * probs = ggml_sigmoid(c, logits);
            ggml_tensor * sel_probs = probs;
            if (L.exp_probs_b) {
                sel_probs = ggml_add(c, logits, L.exp_probs_b);
            }
            selected = ggml_argsort_top_k(c, sel_probs, n_used);
            ggml_tensor * probs3 = ggml_reshape_3d(c, probs, 1, w.n_expert, T);
            weights = ggml_get_rows(c, probs3, selected);
            if (w.expert_weights_norm) {
                ggml_tensor * w2d = ggml_reshape_2d(c, weights, n_used, T);
                ggml_tensor * sum = ggml_sum_rows(c, w2d);
                sum = ggml_clamp(c, sum, 6.103515625e-5f, INFINITY);
                w2d = ggml_div(c, w2d, sum);
                weights = ggml_reshape_3d(c, w2d, 1, n_used, T);
            }
            if (w.expert_weights_scale != 0.0f && w.expert_weights_scale != 1.0f) {
                weights = ggml_scale(c, weights, w.expert_weights_scale);
            }
            weights2d = ggml_reshape_2d(c, weights, n_used, T);
        }
        // Emit the router-weight branch before the routed expert branch so
        // graph node order keeps all expert-device nodes of a layer in one
        // split (otherwise DFS from the combine visits down_exps first and
        // leaves weight ops as a separate target split between two expert
        // splits, doubling cross-device transitions per MoE layer).
        if (gf) ggml_build_forward_expand(gf, weights);

        ggml_tensor * latent = mm(L.ffn_latent_down, routed);    // [dim, T]
        ggml_tensor * latent3 = ggml_reshape_3d(c, latent, dim, 1, T);
        const bool mark_expert = !L.expert_on_target;
        ggml_tensor * up = ggml_mul_mat_id(c, L.ffn_up_exps, latent3, selected);  // [ff_exp, n_used, T]
        if (mark_expert) expert_nodes.push_back(up);
        ggml_tensor * act = relu_clamp_sqr(up, /*mark_expert=*/mark_expert);
        ggml_tensor * down = ggml_mul_mat_id(c, L.ffn_down_exps, act, selected);  // [dim, n_used, T]
        if (mark_expert) expert_nodes.push_back(down);

        // Fused route-weighted sum over the n_used expert outputs (same order
        // and rounding as mul + n_used-1 adds; one kernel instead of n_used+1).
        mmid_adaptive_k_attach(selected, weights2d, T, -1, nullptr);
        ggml_tensor * moe_out = ggml_ds4_moe_fused_combine_shared(
            c, down, weights2d, nullptr);
        if (mark_expert) expert_nodes.push_back(moe_out);

        ggml_tensor * normed = ggml_rms_norm(c, moe_out, w.rms_eps);
        normed = ggml_mul(c, normed, L.ffn_routed_norm);

        ggml_tensor * shared = relu_clamp_sqr(mm(L.ffn_up_shexp, x));
        shared = mm(L.ffn_down_shexp, shared);
        ggml_tensor * latent_up = mm(L.ffn_latent_up, normed);
        return ggml_add(c, shared, latent_up);
    }

    ggml_tensor * build_mqa_buf(ggml_tensor * x, const NemoChonkLayer & L,
                                ggml_tensor * k_cache, ggml_tensor * v_cache,
                                ggml_tensor * idx_cache) {
        const int D = w.n_embd_head_k;
        const int H = w.n_head;

        ggml_tensor * q = mm(L.wq, x);  // [H*D, T]
        ggml_tensor * q3 = ggml_reshape_3d(c, q, D, H, T);
        ggml_tensor * k = mm(L.wk, x);  // [D, T]
        ggml_tensor * v = mm(L.wv, x);  // [D, T]

        // Store K/V into the attention cache at [pos0, pos0+T). Stable
        // decode/verify graphs write via row indices so the graph keeps fixed
        // tensor pointers (and can be captured/replayed).
        if (pos_idx) {
            ggml_build_forward_expand(gf, ggml_set_rows(c, k_cache, k, pos_idx));
            ggml_build_forward_expand(gf, ggml_set_rows(c, v_cache, v, pos_idx));
        } else {
            ggml_tensor * k_f16 = ggml_cast(c, k, GGML_TYPE_F16);
            ggml_tensor * v_f16 = ggml_cast(c, v, GGML_TYPE_F16);
            ggml_tensor * k_dst = ggml_view_2d(c, k_cache, D, T,
                k_cache->nb[1], (size_t) pos0 * k_cache->nb[1]);
            ggml_tensor * v_dst = ggml_view_2d(c, v_cache, D, T,
                v_cache->nb[1], (size_t) pos0 * v_cache->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(c, k_f16, k_dst));
            ggml_build_forward_expand(gf, ggml_cpy(c, v_f16, v_dst));
        }

        // Indexer key: LayerNorm(indexer_attn_k * x) -> append to indexer KV cache.
        ggml_tensor * k_idx = mm(L.indexer_attn_k, x);      // [128, T]
        k_idx = ggml_norm(c, k_idx, w.norm_eps);
        k_idx = ggml_mul(c, k_idx, L.indexer_k_norm);
        k_idx = ggml_add(c, k_idx, L.indexer_k_norm_b);
        if (pos_idx) {
            ggml_build_forward_expand(gf, ggml_set_rows(c, idx_cache, k_idx, pos_idx));
        } else {
            k_idx = ggml_cast(c, k_idx, GGML_TYPE_F16);
            ggml_tensor * idx_dst = ggml_view_2d(c, idx_cache, 128, T,
                idx_cache->nb[1], (size_t) pos0 * idx_cache->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(c, k_idx, idx_dst));
        }

        ggml_tensor * mask_f16 = nullptr;
        const int n_kv = pos0 + T;
        // Stable graphs (pos_idx != nullptr) are reused across all positions in
        // a kv_pad bucket, so size the indexer key view to kv_pad and gate
        // visibility via kq_mask_base instead of baking build-time pos0/n_kv.
        const int idx_rows = pos_idx ? kv_pad : n_kv;
        if (idx_rows <= w.indexer_top_k) {
            mask_f16 = ggml_cast(c, kq_mask_base, GGML_TYPE_F16);
        } else {
            // Lightning indexer query and head weights.
            ggml_tensor * qn = ggml_norm(c, x, w.norm_eps);
            qn = ggml_mul(c, qn, L.indexer_q_norm);
            qn = ggml_add(c, qn, L.indexer_q_norm_b);
            ggml_tensor * qp = mm(L.indexer_attn_q_b, qn);  // [128*4, T]
            ggml_tensor * q_idx = ggml_reshape_4d(c, qp, 128, w.indexer_n_head, T, 1);

            ggml_tensor * hw = mm(L.indexer_proj, x);       // [4, T]
            hw = ggml_scale(c, hw, 1.0f / std::sqrt((float) (128 * w.indexer_n_head)));
            hw = ggml_reshape_4d(c, hw, w.indexer_n_head, T, 1, 1);

            ggml_tensor * keys = ggml_view_2d(c, idx_cache, 128, idx_rows,
                idx_cache->nb[1], 0);
            ggml_tensor * scores = pos_idx
                ? (verify
                    ? ggml_ds4_indexer_score_tokenwise(c, q_idx, hw, keys, kq_mask_base, 1)
                    : ggml_ds4_indexer_score_masked(c, q_idx, hw, keys, kq_mask_base, 0, 1))
                : ggml_ds4_indexer_score(c, q_idx, hw, keys, pos0, 1);
            ggml_tensor * topk = ggml_top_k(c, scores, w.indexer_top_k);
            ggml_tensor * masked = ggml_ds4_indexer_mask(c, kq_mask_base, topk, 0);
            mask_f16 = ggml_cast(c, masked, GGML_TYPE_F16);
        }

        ggml_tensor * k_view = ggml_view_3d(c, k_cache, D, kv_pad, 1,
            k_cache->nb[1], k_cache->nb[2], 0);
        ggml_tensor * v_view = ggml_view_3d(c, v_cache, D, kv_pad, 1,
            v_cache->nb[1], v_cache->nb[2], 0);
        ggml_tensor * qfa = ggml_cont(c, ggml_permute(c, q3, 0, 2, 1, 3));  // [D, T, H, 1]
        ggml_tensor * attn = ggml_flash_attn_ext(c, qfa, k_view, v_view, mask_f16,
            1.0f / std::sqrt((float) D), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);
        ggml_tensor * attn2d = ggml_reshape_2d(c, attn, (int64_t) D * H, T);
        return mm(L.wo, attn2d);
    }

    ggml_tensor * build_mqa(ggml_tensor * x, const NemoChonkLayer & L, int il) {
        return build_mqa_buf(x, L, cache.k[il], cache.v[il], cache.indexer_k[il]);
    }

    ggml_tensor * build_gdp(ggml_tensor * x, const NemoChonkLayer & L, int il) {
        const int h = w.ssm_n_group;
        const int d = w.ssm_d_state;
        const int v = w.ssm_d_inner / h;
        const int r = w.ssm_householder;
        const int channels = h * (d + r * (d + v));

        ggml_tensor * mixed = nullptr;
        ggml_tensor * beta_raw = nullptr;
        ggml_tensor * alpha_raw = nullptr;
        ggml_tensor * wg_proj = nullptr;
        if (L.fused_gdn) {
            const int64_t q_rows = L.gdn_rows[0], k_rows = L.gdn_rows[1], v_rows = L.gdn_rows[2];
            const int64_t wg_rows = L.gdn_rows[3], alpha_rows = L.gdn_rows[4], beta_rows = L.gdn_rows[5];
            const int64_t chans = q_rows + k_rows + v_rows;
            ggml_tensor * proj = mm(L.fused_gdn, x);  // [total_rows, T]
            ggml_tensor * spec_conv = (verify && il < (int) cache.spec_conv.size() &&
                                       cache.spec_conv[il]) ? cache.spec_conv[il] : nullptr;
            mixed = ggml_nemo_gdn_conv(c, proj, L.ssm_conv1d, cache.conv[il],
                (int) q_rows, (int) k_rows, (int) v_rows, spec_conv);
            wg_proj = ggml_view_2d(c, proj, wg_rows, T, proj->nb[1], (size_t) chans * 4);
            alpha_raw = ggml_view_2d(c, proj, alpha_rows, T, proj->nb[1],
                (size_t) (chans + wg_rows) * 4);
            beta_raw = ggml_view_2d(c, proj, beta_rows, T, proj->nb[1],
                (size_t) (chans + wg_rows + alpha_rows) * 4);
        } else {
            ggml_tensor * qp = mm(L.wq, x);  // [h*d, T]
            ggml_tensor * kp = mm(L.wk, x);  // [h*d*r, T]
            ggml_tensor * vp = mm(L.wv, x);  // [h*v*r, T]
            ggml_tensor * qkv = ggml_concat(c, ggml_concat(c, qp, kp, 0), vp, 0);  // [channels, T]

            ggml_tensor * hist = ggml_reshape_3d(c, cache.conv[il], w.ssm_d_conv - 1, channels, 1);
            ggml_tensor * qkv_t = ggml_transpose(c, ggml_reshape_2d(c, qkv, channels, T));
            ggml_tensor * conv_input = ggml_concat(c, hist, qkv_t, 0);  // [conv-1+T, channels, 1]
            ggml_tensor * conv_op = ggml_ssm_conv(c, conv_input, L.ssm_conv1d);  // [channels, T, 1]
            mixed = ggml_silu(c, conv_op);

            if (verify && il < (int) cache.spec_conv.size() && cache.spec_conv[il]) {
                ggml_tensor * windows = ggml_view_3d(c, conv_input, w.ssm_d_conv - 1, channels, 1,
                    conv_input->nb[1], conv_input->nb[2], conv_input->nb[0]);
                windows->ne[2] = T;
                windows->nb[2] = conv_input->nb[0];
                windows->nb[3] = windows->nb[2] * T;
                ggml_tensor * dst = ggml_view_3d(c, cache.spec_conv[il], w.ssm_d_conv - 1, channels, T,
                    cache.spec_conv[il]->nb[1], cache.spec_conv[il]->nb[2], 0);
                ggml_build_forward_expand(gf, ggml_cpy(c, windows, dst));
            } else {
                ggml_tensor * new_hist = ggml_view_3d(c, conv_input, w.ssm_d_conv - 1, channels, 1,
                    conv_input->nb[1], conv_input->nb[2], (size_t) T * conv_input->nb[0]);
                ggml_tensor * new_hist_cont = ggml_cont(c, new_hist);
                ggml_tensor * conv_state_dst = ggml_reshape_3d(c, cache.conv[il], w.ssm_d_conv - 1, channels, 1);
                ggml_build_forward_expand(gf, ggml_cpy(c, new_hist_cont, conv_state_dst));
            }
            beta_raw = mm(L.ssm_beta, x);   // [h*r, T]
            alpha_raw = mm(L.ssm_alpha, x); // [h, T]
        }
        ggml_tensor * packed = ggml_nemo_gdn_prep(c, mixed, beta_raw, alpha_raw,
            L.ssm_dt, L.ssm_a, (int) h, (int) d, (int) v, (int) r, w.ssm_decay_min);
        const int64_t gsize = h * T * r;
        const int64_t qsz = d * gsize;
        ggml_tensor * q4 = ggml_view_4d(c, packed, d, h, T * r, 1,
            (size_t) d * 4, (size_t) d * h * 4, (size_t) qsz * 4, 0);
        ggml_tensor * k4 = ggml_view_4d(c, packed, d, h, T * r, 1,
            (size_t) d * 4, (size_t) d * h * 4, (size_t) qsz * 4, (size_t) qsz * 4);
        ggml_tensor * v4 = ggml_view_4d(c, packed, d, h, T * r, 1,
            (size_t) d * 4, (size_t) d * h * 4, (size_t) qsz * 4, (size_t) 2 * qsz * 4);
        ggml_tensor * g4 = ggml_view_4d(c, packed, 1, h, T * r, 1,
            (size_t) 4, (size_t) h * 4, (size_t) gsize * 4, (size_t) 3 * qsz * 4);
        ggml_tensor * b4 = ggml_view_4d(c, packed, 1, h, T * r, 1,
            (size_t) 4, (size_t) h * 4, (size_t) gsize * 4, (size_t) (3 * qsz + gsize) * 4);
        ggml_tensor * state4 = ggml_reshape_4d(c, cache.state[il], d, d, h, 1);

        ggml_tensor * gdn = nullptr;
        if (verify && il < (int) cache.spec_log.size() && cache.spec_log[il] &&
            cache.spec_slot0 && cache.verify_rollback_ok) {
            gdn = ggml_gated_delta_net_mapped_verify(c, q4, k4, v4, g4, b4, state4, cache.spec_slot0);
            if (!gdn) return nullptr;
            ggml_tensor * log = ggml_gated_delta_net_capture_replay_log(c, gdn)->src[0];
            if (!log) return nullptr;
            ggml_tensor * dst_log = ggml_view_1d(c, cache.spec_log[il], ggml_nelements(log), 0);
            ggml_build_forward_expand(gf, ggml_cpy(c, log, dst_log));
        } else {
            gdn = ggml_gated_delta_net_inplace(c, q4, k4, v4, g4, b4, state4);
            ggml_gated_delta_net_set_skip_intermediate(gdn, true);
        }

        if (L.fused_gdn && wg_proj) {
            ggml_tensor * out = ggml_nemo_gdn_post(c, gdn, wg_proj, L.ssm_norm,
                h, v, r, w.rms_eps);
            return mm(L.wo, out);
        }
        ggml_tensor * out_view = ggml_view_3d(c, gdn, v, h, T,
            ggml_row_size(GGML_TYPE_F32, d),
            (size_t) r * ggml_row_size(GGML_TYPE_F32, d * h),
            (size_t) (r - 1) * ggml_row_size(GGML_TYPE_F32, d * h));
        ggml_tensor * out = ggml_cont_2d(c, out_view, v * h, T);
        ggml_tensor * gate = ggml_silu(c, mm(L.wg, x));  // [v*h, T]
        out = ggml_mul(c, out, gate);
        out = ggml_rms_norm(c, ggml_reshape_3d(c, out, v, h, T), w.rms_eps);
        out = ggml_mul(c, ggml_reshape_2d(c, out, v * h, T), L.ssm_norm);
        return mm(L.wo, out);
    }

    ggml_tensor * build_trunk(ggml_tensor * embed) {
        ggml_tensor * streams = ggml_repeat_4d(c,
            ggml_reshape_2d(c, embed, 1, (int64_t) w.n_embd * T),
            w.hc_streams, (int64_t) w.n_embd * T, 1, 1);

        for (int il = 0; il < w.n_layer; ++il) {
            const NemoChonkLayer & L = w.layers[il];
            ggml_tensor * cur = read_streams(streams, L.hc_attn_read, L.attn_norm);
            ggml_tensor * shortcut = nullptr;
            if (L.hc_moe_read) {
                shortcut = read_streams(streams, L.hc_moe_read, L.ffn_pre_exp_norm);
            }
            if (L.attn_kind == NemoChonkAttnKind::Recr) {
                cur = build_gdp(cur, L, il);
                if (!cur) return nullptr;
            } else {
                cur = build_mqa(cur, L, il);
                if (!cur) return nullptr;
            }
            streams = write_streams(streams, L.hc_attn_mix, L.hc_attn_write, cur);

            if (L.ffn_kind != NemoChonkFfnKind::None) {
                cur = read_streams(streams, L.hc_ffn_read, L.ffn_norm);
                if (L.ffn_kind == NemoChonkFfnKind::Moe) {
                    cur = build_moe(cur, shortcut, L);
                } else {
                    cur = build_dense(cur, L);
                }
                streams = write_streams(streams, L.hc_ffn_mix, L.hc_ffn_write, cur);
            }
        }
        return read_streams(streams, w.hc_head_read, w.output_norm);
    }
};

// Split placement: routed expert nodes on the expert device, every other
// compute node and graph input on the target. Views follow their source.
void pin_split(ggml_backend_sched_t sched, ggml_cgraph * gf, ggml_backend_t target,
               ggml_backend_t expert, const std::vector<ggml_tensor *> & expert_nodes) {
    const std::unordered_set<const ggml_tensor *> on_expert(expert_nodes.begin(), expert_nodes.end());
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        for (ggml_tensor * src : node->src) {
            for (ggml_tensor * t = src; t; t = t->view_src) {
                if ((t->flags & GGML_TENSOR_FLAG_INPUT) && !t->buffer) {
                    ggml_backend_sched_set_tensor_backend(sched, t, target);
                }
            }
        }
        const bool view = node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                          node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
        if (expert && on_expert.count(node)) {
            ggml_backend_sched_set_tensor_backend(sched, node, expert);
        } else if (!view && ggml_backend_supports_op(target, node)) {
            ggml_backend_sched_set_tensor_backend(sched, node, target);
        }
    }
}

}  // namespace

namespace {

// Persistent metadata arena for small (decode/verify/draft) graphs so that a
// rebuilt graph keeps the same tensor addresses and GPU graph capture can
// find and update its previously captured graph.
constexpr int kStableKindMtpDraft = 4;

NemochonkCache::StableCtx * acquire_stable_entry(NemochonkCache & cache, int kind, int a, int b,
                                                 ggml_backend_t target_backend,
                                                 ggml_backend_t expert_backend) {
    for (NemochonkCache::StableCtx & e : cache.stable_ctxs) {
        if (e.kind == kind && e.a == a && e.b == b && e.ctx) return &e;
    }
    if (cache.stable_ctxs.size() >= 6) {
        NemochonkCache::StableCtx & old = cache.stable_ctxs.front();
        invalidate_ctx_graphs(old.ctx, target_backend, expert_backend);
        if (old.gallocr) {
            ggml_gallocr_free((ggml_gallocr_t) old.gallocr);
            old.gallocr = nullptr;
        }
        if (old.ctx) ggml_free(old.ctx);
        cache.stable_ctxs.erase(cache.stable_ctxs.begin());
        cache.sched_current.clear();
    }
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (size_t) kNemochonkGraphNodes +
                  ggml_graph_overhead_custom(kNemochonkGraphNodes, false) + (4u << 20);
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return nullptr;
    cache.stable_ctxs.push_back(NemochonkCache::StableCtx{});
    NemochonkCache::StableCtx & e = cache.stable_ctxs.back();
    e.kind = kind; e.a = a; e.b = b; e.ctx = ctx;
    return &e;
}

}  // namespace

bool nemochonk_graph_forward_ex(ggml_backend_t target_backend,
                                ggml_backend_t expert_backend,
                                ggml_backend_sched_t sched,
                                const NemoChonkWeights & w,
                                NemochonkCache & cache,
                                int pos0, int n_tokens,
                                const float * embed,
                                bool all_logits, bool want_hidden, bool verify,
                                std::vector<float> & out_logits,
                                std::vector<float> & out_hidden,
                                bool lazy_logits, ggml_tensor ** out_logits_tensor) {
    if (n_tokens <= 0) return false;
    const int kv_len = pos0 + n_tokens;
    if (kv_len > cache.max_ctx) {
        set_last_error("nemochonk: context overflow (" + std::to_string(kv_len) +
                       " > " + std::to_string(cache.max_ctx) + ")");
        return false;
    }
    const int kv_pad = ((kv_len + 255) / 256) * 256;
    if (kv_pad > cache.max_ctx_pad) {
        set_last_error("nemochonk: padded context overflow");
        return false;
    }
    if (verify && (!cache.verify_rollback_ok || !cache.spec_slot0 ||
                   n_tokens > NEMOCHONK_MTP_MAX_VERIFY)) {
        set_last_error("nemochonk: verify rollback workspace unavailable or batch too wide");
        return false;
    }

    const auto t_profile0 = std::chrono::steady_clock::now();
    const bool stable = n_tokens <= NEMOCHONK_MTP_MAX_VERIFY;
    const bool gdn_debug = nemochonk_gdn_debug_enabled();

    NemochonkCache::StableCtx * se = nullptr;
    bool reuse = false;
    bool direct = false;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    if (stable) {
        se = acquire_stable_entry(cache, (verify ? 1 : 0) | (all_logits ? 2 : 0), n_tokens, kv_pad,
                                  target_backend, expert_backend);
        if (!se) {
            set_last_error("nemochonk: graph context allocation failed");
            return false;
        }
        if (se->gf && se->direct) {
            if (gdn_debug) std::fprintf(stderr,"[direct-debug] reuse gf=%p T=%d kv=%d\n",(void*)se->gf,n_tokens,kv_pad);
            reuse = true;
            direct = true;
            ctx = se->ctx;
            gf = se->gf;
        } else {
            invalidate_ctx_graphs(se->ctx, target_backend, expert_backend);
            ggml_reset(se->ctx);
            se->gf = nullptr;
            se->direct = false;
            ctx = se->ctx;
            cache.sched_current.erase((const void *) sched);
        }
    } else {
        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * (size_t) kNemochonkGraphNodes +
                      ggml_graph_overhead_custom(kNemochonkGraphNodes, false) + (4u << 20);
        ip.no_alloc = true;
        ctx = ggml_init(ip);
    }
    if (!ctx) {
        set_last_error("nemochonk: graph context allocation failed");
        return false;
    }

    ggml_tensor * inp_embed = nullptr;
    ggml_tensor * kq_mask_base = nullptr;
    ggml_tensor * pos_idx = nullptr;
    ggml_tensor * x = nullptr;
    ggml_tensor * logits = nullptr;
    std::vector<ggml_tensor *> expert_nodes;

    if (!reuse) {
        gf = ggml_new_graph_custom(ctx, kNemochonkGraphNodes, false);

        inp_embed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, n_tokens);
        ggml_set_name(inp_embed, "inp_embed");
        ggml_set_input(inp_embed);

        kq_mask_base = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kv_pad, n_tokens, 1, 1);
        ggml_set_name(kq_mask_base, "kq_mask_base");
        ggml_set_input(kq_mask_base);
        if (stable) {
            pos_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
            ggml_set_name(pos_idx, "pos_idx");
            ggml_set_input(pos_idx);
        }

        Builder b(ctx, gf, w, cache, pos0, n_tokens, kv_pad);
        b.kq_mask_base = kq_mask_base;
        b.pos_idx = pos_idx;
        b.verify = verify;

        x = b.build_trunk(inp_embed);
        if (!x) {
            if (!stable) ggml_free(ctx);
            set_last_error("nemochonk: trunk graph build failed");
            return false;
        }
        expert_nodes = b.expert_nodes;
        if (want_hidden || stable) {
            ggml_set_name(x, "hidden");
            ggml_set_output(x);
        }
        if (all_logits) {
            logits = ggml_mul_mat(ctx, w.output, x);
            ggml_set_name(logits, "logits_all");
        } else {
            ggml_tensor * last = ggml_view_2d(ctx, x, w.n_embd, 1, x->nb[1],
                (size_t) (n_tokens - 1) * x->nb[1]);
            logits = ggml_mul_mat(ctx, w.output, last);
            ggml_set_name(logits, "logits");
        }
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);
        if (se && expert_nodes.empty()) {
            if (gdn_debug) std::fprintf(stderr,"[direct-debug] caching gf=%p kind=%d T=%d kv=%d\n",(void*)gf,verify?3:0,n_tokens,kv_pad);
            direct = true;
            se->gf = gf;
            se->direct = true;
            se->in_embed = inp_embed;
            se->in_mask = kq_mask_base;
            se->in_pos = pos_idx;
            se->out_logits = logits;
            se->out_hidden = x;
            se->expert_nodes = expert_nodes;
            se->verify_mode = verify ? 1 : 0;
        }
    } else {
        inp_embed = se->in_embed;
        kq_mask_base = se->in_mask;
        pos_idx = se->in_pos;
        x = se->out_hidden;
        logits = se->out_logits;
        expert_nodes = se->expert_nodes;
    }
    const auto t_profile_build = std::chrono::steady_clock::now();

    if (direct) {
        if (!se->gallocr) {
            se->gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(target_backend));
        }
        if (!reuse) {
            if (!se->gallocr || !ggml_gallocr_alloc_graph((ggml_gallocr_t) se->gallocr, gf)) {
                std::fprintf(stderr, "[nemochonk] direct graph alloc failed (T=%d pos0=%d kv_pad=%d nodes=%d)\n",
                             n_tokens, pos0, kv_pad, ggml_graph_n_nodes(gf));
                se->gf = nullptr;
                se->direct = false;
                set_last_error("nemochonk: graph allocation failed");
                return false;
            }
        }
    } else {
        ggml_backend_sched_reset(sched);
        pin_split(sched, gf, target_backend, expert_backend, expert_nodes);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            std::fprintf(stderr, "[nemochonk] graph alloc failed (T=%d pos0=%d kv_pad=%d nodes=%d)\n",
                         n_tokens, pos0, kv_pad, ggml_graph_n_nodes(gf));
            if (!stable) { ggml_free(ctx); cache.sched_current.erase((const void *) sched); }
            set_last_error("nemochonk: graph allocation failed");
            return false;
        }
        cache.sched_current[(const void *) sched] = (const void *) gf;
    }
    const auto t_profile_alloc = std::chrono::steady_clock::now();

    ggml_backend_tensor_set(inp_embed, embed, 0,
        sizeof(float) * (size_t) w.n_embd * n_tokens);

    std::vector<float> mask((size_t) kv_pad * n_tokens, -INFINITY);
    for (int t = 0; t < n_tokens; ++t) {
        const int visible = pos0 + t + 1;
        float * row = mask.data() + (size_t) t * kv_pad;
        for (int col = 0; col < visible; ++col) row[col] = 0.0f;
    }
    ggml_backend_tensor_set(kq_mask_base, mask.data(), 0,
        sizeof(float) * mask.size());
    if (pos_idx) {
        std::vector<int64_t> idx((size_t) n_tokens);
        for (int t = 0; t < n_tokens; ++t) idx[(size_t) t] = (int64_t) (pos0 + t);
        ggml_backend_tensor_set(pos_idx, idx.data(), 0, sizeof(int64_t) * idx.size());
    }
    const auto t_profile_upload = std::chrono::steady_clock::now();

    // Ephemeral prefill graphs are freed right after compute, so keep them
    // out of the backend CUDA/HIP graph cache.
    const ScopedCudaGraphOverrides graph_overrides(/*disable_graphs=*/!stable);
    const bool prev_invariant = ggml_backend_cuda_set_mmvq_batch_invariant(verify);
    const ggml_status status = direct
        ? ggml_backend_graph_compute(target_backend, gf)
        : ggml_backend_sched_graph_compute(sched, gf);
    ggml_backend_cuda_set_mmvq_batch_invariant(prev_invariant);
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[nemochonk] graph compute failed (status=%d T=%d pos0=%d)\n",
                     (int) status, n_tokens, pos0);
        if (!stable) {
            ggml_free(ctx);
            cache.sched_current.erase((const void *) sched);
        }
        set_last_error("nemochonk: graph compute failed");
        return false;
    }
    const auto t_profile_compute = std::chrono::steady_clock::now();

    const size_t logit_rows = all_logits ? (size_t) n_tokens : 1;
    if (gdn_debug) {
        std::fprintf(stderr, "[get-debug] logits contig=%d shape=%lldx%lld x contig=%d shape=%lldx%lld want_hidden=%d\n", (int) ggml_is_contiguous(logits), (long long)logits->ne[0], (long long)logits->ne[1], (int) ggml_is_contiguous(x), (long long)x->ne[0], (long long)x->ne[1], (int) want_hidden);
    }
    const bool defer_logits = lazy_logits && all_logits && direct && out_logits_tensor != nullptr;
    if (defer_logits) {
        *out_logits_tensor = logits;
        out_logits.clear();
    } else {
        out_logits.resize((size_t) w.n_vocab * logit_rows);
        ggml_backend_tensor_get(logits, out_logits.data(), 0,
                                sizeof(float) * out_logits.size());
    }
    if (want_hidden) {
        out_hidden.resize((size_t) w.n_embd * n_tokens);
        ggml_backend_tensor_get(x, out_hidden.data(), 0,
                                sizeof(float) * out_hidden.size());
    }
    const auto t_profile_end = std::chrono::steady_clock::now();

    if (nemochonk_profile_enabled()) {
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr,
            "[nemochonk-profile] T=%d pos0=%d nodes=%d verify=%d build=%.2f alloc=%.2f upload=%.2f "
            "compute=%.2f getlogits=%.2f total=%.2f ms\n",
            n_tokens, pos0, ggml_graph_n_nodes(gf), (int) verify,
            ms(t_profile0, t_profile_build), ms(t_profile_build, t_profile_alloc),
            ms(t_profile_alloc, t_profile_upload), ms(t_profile_upload, t_profile_compute),
            ms(t_profile_compute, t_profile_end), ms(t_profile0, t_profile_end));
    }

    if (!stable && !direct) {
        ggml_free(ctx);
        cache.sched_current.erase((const void *) sched);
    }
    return true;
}

bool nemochonk_graph_forward(ggml_backend_t target_backend,
                             ggml_backend_t expert_backend,
                             ggml_backend_sched_t sched,
                             const NemoChonkWeights & w,
                             NemochonkCache & cache,
                             int pos0, int n_tokens,
                             const float * embed,
                             std::vector<float> & out_logits) {
    std::vector<float> unused_hidden;
    return nemochonk_graph_forward_ex(target_backend, expert_backend, sched, w, cache,
                                      pos0, n_tokens, embed, false, false, false,
                                      out_logits, unused_hidden);
}

bool nemochonk_mtp_kv_update(ggml_backend_t target_backend,
                             ggml_backend_t expert_backend,
                             ggml_backend_sched_t sched,
                             const NemoChonkWeights & w,
                             NemochonkCache & cache,
                             int pos0, int n_tokens,
                             const float * embed, const float * hidden) {
    (void) expert_backend;
    if (!w.mtp.present || !cache.mtp_k || n_tokens <= 0) return false;
    if (pos0 < 0 || pos0 + n_tokens > cache.mtp_max_ctx) return false;
    const NemoChonkMtpWeights & M = w.mtp;
    const NemoChonkLayer & L = M.layer;
    const int T = n_tokens;

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 4096u +
                  ggml_graph_overhead_custom(4096, false) + (1u << 20);
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);

    ggml_tensor * inp_embed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, T);
    ggml_tensor * inp_hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, T);
    ggml_set_input(inp_embed);
    ggml_set_input(inp_hidden);

    ggml_tensor * e = ggml_rms_norm(ctx, inp_embed, w.rms_eps);
    e = ggml_mul(ctx, e, M.enorm);
    ggml_tensor * h = ggml_rms_norm(ctx, inp_hidden, w.rms_eps);
    h = ggml_mul(ctx, h, M.hnorm);
    ggml_tensor * cat = ggml_concat(ctx, e, h, 0);
    ggml_tensor * x = ggml_mul_mat(ctx, M.eh_proj, cat);
    ggml_tensor * cur = ggml_rms_norm(ctx, x, w.rms_eps);
    cur = ggml_mul(ctx, cur, L.attn_norm);

    ggml_tensor * k = ggml_mul_mat(ctx, L.wk, cur);
    ggml_tensor * v = ggml_mul_mat(ctx, L.wv, cur);
    ggml_tensor * k_f16 = ggml_cast(ctx, k, GGML_TYPE_F16);
    ggml_tensor * v_f16 = ggml_cast(ctx, v, GGML_TYPE_F16);
    ggml_tensor * k_dst = ggml_view_2d(ctx, cache.mtp_k, w.n_embd_head_k, T,
        cache.mtp_k->nb[1], (size_t) pos0 * cache.mtp_k->nb[1]);
    ggml_tensor * v_dst = ggml_view_2d(ctx, cache.mtp_v, w.n_embd_head_v, T,
        cache.mtp_v->nb[1], (size_t) pos0 * cache.mtp_v->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, k_f16, k_dst));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, v_f16, v_dst));

    ggml_tensor * k_idx = ggml_mul_mat(ctx, L.indexer_attn_k, cur);
    k_idx = ggml_norm(ctx, k_idx, w.norm_eps);
    k_idx = ggml_mul(ctx, k_idx, L.indexer_k_norm);
    k_idx = ggml_add(ctx, k_idx, L.indexer_k_norm_b);
    k_idx = ggml_cast(ctx, k_idx, GGML_TYPE_F16);
    ggml_tensor * idx_dst = ggml_view_2d(ctx, cache.mtp_indexer_k, 128, T,
        cache.mtp_indexer_k->nb[1], (size_t) pos0 * cache.mtp_indexer_k->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, k_idx, idx_dst));

    ggml_backend_sched_reset(sched);
    pin_split(sched, gf, target_backend, nullptr, {});
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        ggml_free(ctx);
        set_last_error("nemochonk: MTP KV graph allocation failed");
        return false;
    }
    ggml_backend_tensor_set(inp_embed, embed, 0, sizeof(float) * (size_t) w.n_embd * T);
    ggml_backend_tensor_set(inp_hidden, hidden, 0, sizeof(float) * (size_t) w.n_embd * T);
    const ScopedCudaGraphOverrides graph_overrides(/*disable_graphs=*/true);
    const ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
    ggml_free(ctx);
    if (st != GGML_STATUS_SUCCESS) {
        set_last_error("nemochonk: MTP KV graph compute failed");
        return false;
    }
    return true;
}

bool nemochonk_mtp_draft(ggml_backend_t target_backend,
                         ggml_backend_t expert_backend,
                         ggml_backend_sched_t sched,
                         const NemoChonkWeights & w,
                         NemochonkCache & cache,
                         int pos,
                         const float * embed, const float * hidden,
                         int32_t & out_best,
                         std::vector<float> & out_hidden,
                         std::vector<float> * out_logits_opt) {
    if (!w.mtp.present || !cache.mtp_k || pos < 0) return false;
    const int kv_len = pos + 1;
    if (kv_len > cache.mtp_max_ctx) return false;
    const int kv_pad = ((kv_len + 255) / 256) * 256;
    if (kv_pad > cache.mtp_max_ctx_pad) return false;
    const NemoChonkMtpWeights & M = w.mtp;
    const NemoChonkLayer & L = M.layer;
    const bool dbg = nemochonk_mtp_debug_enabled();

    NemochonkCache::StableCtx * se = acquire_stable_entry(
        cache, kStableKindMtpDraft, 1, kv_pad, target_backend, expert_backend);
    if (!se) return false;
    bool reuse = false;
    bool direct = false;
    ggml_context * ctx = se->ctx;
    ggml_cgraph * gf = nullptr;
    if (se->gf && se->direct && !dbg) {
        reuse = true;
        direct = true;
        gf = se->gf;
    } else {
        invalidate_ctx_graphs(ctx, target_backend, expert_backend);
        ggml_reset(ctx);
        se->gf = nullptr;
        se->direct = false;
        cache.sched_current.erase((const void *) sched);
        gf = ggml_new_graph_custom(ctx, kNemochonkGraphNodes, false);
    }

    ggml_tensor * in_all = nullptr;
    ggml_tensor * inp_embed = nullptr;
    ggml_tensor * inp_hidden = nullptr;
    ggml_tensor * mask = nullptr;
    ggml_tensor * pos_idx = nullptr;
    ggml_tensor * normed = nullptr;
    ggml_tensor * logits = nullptr;
    ggml_tensor * best = nullptr;
    ggml_tensor * out_pack = nullptr;
    ggml_tensor * x = nullptr;
    ggml_tensor * attn = nullptr;
    ggml_tensor * moe = nullptr;
    std::vector<ggml_tensor *> draft_expert_nodes;

    if (!reuse) {
    in_all = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * (int64_t) w.n_embd + kv_pad);
    ggml_set_input(in_all);
    const size_t embd_b = (size_t) w.n_embd * sizeof(float);
    inp_embed = ggml_view_2d(ctx, in_all, w.n_embd, 1, embd_b, 0);
    inp_hidden = ggml_view_2d(ctx, in_all, w.n_embd, 1, embd_b, embd_b);
    mask = ggml_view_1d(ctx, in_all, kv_pad, 2 * embd_b);
    pos_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    ggml_set_input(pos_idx);

    Builder b(ctx, gf, w, cache, pos, 1, kv_pad);
    b.kq_mask_base = mask;
    b.pos_idx = pos_idx;

    ggml_tensor * e = ggml_rms_norm(ctx, inp_embed, w.rms_eps);
    e = ggml_mul(ctx, e, M.enorm);
    ggml_tensor * h = ggml_rms_norm(ctx, inp_hidden, w.rms_eps);
    h = ggml_mul(ctx, h, M.hnorm);
    ggml_tensor * cat = ggml_concat(ctx, e, h, 0);
    x = ggml_mul_mat(ctx, M.eh_proj, cat);

    ggml_tensor * cur = ggml_rms_norm(ctx, x, w.rms_eps);
    cur = ggml_mul(ctx, cur, L.attn_norm);
    attn = b.build_mqa_buf(cur, L, cache.mtp_k, cache.mtp_v, cache.mtp_indexer_k);
    ggml_tensor * residual = ggml_add(ctx, x, attn);

    ggml_tensor * cur2 = ggml_rms_norm(ctx, residual, w.rms_eps);
    cur2 = ggml_mul(ctx, cur2, L.ffn_norm);
    ggml_tensor * routed = cur2;
    if (L.ffn_pre_exp_norm) {
        routed = ggml_rms_norm(ctx, x, w.rms_eps);
        routed = ggml_mul(ctx, routed, L.ffn_pre_exp_norm);
    }
    moe = b.build_moe(cur2, routed, L);
    draft_expert_nodes = b.expert_nodes;
    ggml_tensor * out = ggml_add(ctx, residual, moe);
    normed = ggml_rms_norm(ctx, out, w.rms_eps);
    normed = ggml_mul(ctx, normed, M.shared_head_norm);
    if (dbg) {
        ggml_set_output(x);
        ggml_set_output(attn);
        ggml_set_output(moe);
    }
    ggml_set_name(normed, "mtp_hidden");
    ggml_set_output(normed);
    logits = ggml_mul_mat(ctx, M.draft_output ? M.draft_output : w.output, normed);
    ggml_set_name(logits, "mtp_logits");
    ggml_set_output(logits);
    best = ggml_argmax(ctx, logits);
    ggml_tensor * best_f = ggml_cast(ctx, best, GGML_TYPE_F32);
    out_pack = ggml_concat(ctx, normed, best_f, 0);
    ggml_set_name(out_pack, "mtp_pack");
    ggml_set_output(out_pack);
    ggml_build_forward_expand(gf, out_pack);
    // Cache only when the MTP layer runs entirely on the target backend.
    se->gf = (!dbg && draft_expert_nodes.empty()) ? gf : nullptr;
    se->direct = false;
    se->in_all = in_all;
    se->in_embed = inp_embed;
    se->in_hidden = inp_hidden;
    se->in_mask = mask;
    se->in_pos = pos_idx;
    se->out_logits = logits;
    se->out_hidden = normed;
    se->out_best = best;
    se->out_pack = out_pack;
    se->expert_nodes = draft_expert_nodes;
    if (se->gf && draft_expert_nodes.empty()) {
        se->direct = true;
        direct = true;
    }
    } else {
        in_all = se->in_all;
        inp_embed = se->in_embed;
        inp_hidden = se->in_hidden;
        mask = se->in_mask;
        pos_idx = se->in_pos;
        logits = se->out_logits;
        normed = se->out_hidden;
        best = se->out_best;
        out_pack = se->out_pack;
        draft_expert_nodes = se->expert_nodes;
        direct = true;
    }

    if (direct) {
        if (!se->gallocr) {
            se->gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(target_backend));
        }
        if (!reuse) {
            if (!se->gallocr || !ggml_gallocr_alloc_graph((ggml_gallocr_t) se->gallocr, gf)) {
                se->gf = nullptr; se->direct = false;
                set_last_error("nemochonk: MTP draft graph allocation failed");
                return false;
            }
        }
    } else {
        ggml_backend_sched_reset(sched);
        pin_split(sched, gf, target_backend, expert_backend, draft_expert_nodes);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            se->gf = nullptr;
            set_last_error("nemochonk: MTP draft graph allocation failed");
            return false;
        }
        cache.sched_current[(const void *) sched] = (const void *) gf;
    }
    std::vector<float> all_in((size_t) 2 * w.n_embd + kv_pad, 0.0f);
    std::memcpy(all_in.data(), embed, sizeof(float) * (size_t) w.n_embd);
    std::memcpy(all_in.data() + w.n_embd, hidden, sizeof(float) * (size_t) w.n_embd);
    float * m = all_in.data() + (size_t) 2 * w.n_embd;
    for (int col = 0; col < kv_pad; ++col) m[(size_t) col] = col < kv_len ? 0.0f : -INFINITY;
    ggml_backend_tensor_set(in_all, all_in.data(), 0, sizeof(float) * all_in.size());
    {
        const int64_t pidx = (int64_t) pos;
        ggml_backend_tensor_set(pos_idx, &pidx, 0, sizeof(pidx));
    }
    const ggml_status st = direct
        ? ggml_backend_graph_compute(target_backend, gf)
        : ggml_backend_sched_graph_compute(sched, gf);
    if (st != GGML_STATUS_SUCCESS) {
        set_last_error("nemochonk: MTP draft graph compute failed");
        return false;
    }
    std::vector<float> pack((size_t) w.n_embd + 1);
    ggml_backend_tensor_get(out_pack, pack.data(), 0, sizeof(float) * pack.size());
    out_hidden.resize((size_t) w.n_embd);
    std::memcpy(out_hidden.data(), pack.data(), sizeof(float) * (size_t) w.n_embd);
    out_best = (int32_t) std::llround(pack[(size_t) w.n_embd]);
    if (out_logits_opt) {
        out_logits_opt->resize((size_t) w.n_vocab);
        ggml_backend_tensor_get(logits, out_logits_opt->data(), 0, sizeof(float) * (size_t) w.n_vocab);
    }
    if (dbg) {
        float tx[4] = {}, ta[4] = {}, tm[4] = {};
        ggml_backend_tensor_get(x, tx, 0, sizeof(tx));
        ggml_backend_tensor_get(attn, ta, 0, sizeof(ta));
        ggml_backend_tensor_get(moe, tm, 0, sizeof(tm));
        std::fprintf(stderr, "[mtp-debug] graph pos=%d x=%.4f,%.4f attn=%.4f,%.4f moe=%.4f,%.4f normed=%.4f,%.4f\n",
                     pos, tx[0], tx[1], ta[0], ta[1], tm[0], tm[1], out_hidden[0], out_hidden[1]);
    }
    return true;
}

}  // namespace luce::common

// NemoChonk graph: hyper-connections, GDP (gated delta net), sparse DSA
// attention with lightning indexer, dense + MoE FFN, two-device placement.
#include "nemochonk_graph.h"
#include "nemochonk_hot.h"

#include "internal.h"
#include "common/cuda_graph_overrides.h"
#include "common/mmid_adaptive_k.h"
#include "common/moe_router_graph.h"
#include "common/platform_env.h"
#include "common/qsa_packing.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <unordered_set>

namespace luce::common {

size_t nemochonk_prefill_mem_budget_bytes(bool strix_single_gpu, bool wide_prefill) {
    static const std::optional<size_t> override_budget = []() -> std::optional<size_t> {
        const char * v = std::getenv("NEMOCHONK_PREFILL_MEM_MB");
        if (v && v[0]) {
            char * end = nullptr;
            const long long mb = std::strtoll(v, &end, 10);
            if (end != v && *end == '\0') {
                if (mb > 0) return (size_t) mb << 20;
                if (mb == 0) return 0;
            }
        }
        return std::nullopt;
    }();
    const size_t default_mib = wide_prefill ? 4096 : strix_single_gpu ? 384 : 96;
    return override_budget.value_or(default_mib << 20);
}

int nemochonk_prefill_chunk_for_pos(int pos0, int want, int max_ctx, int max_ctx_pad, size_t budget) {
    if (want <= 0) return 1;
    if (budget == 0) return want;
    // Budget the per-query attention scratch at 16 bytes per KV position.
    // The graph allocator reuses storage for scores, masks and top-k workspace
    // where their lifetimes do not overlap.
    constexpr size_t bytes_per_kv_token = 16;
    const int ctx = max_ctx > 0 ? max_ctx : 8192;
    int64_t max_pad = max_ctx_pad > 0 ? (int64_t) max_ctx_pad
                                       : (int64_t) (((ctx + 255) / 256) * 256);
    if (max_pad <= 0) max_pad = 256;
    // Find the largest feasible n <= want satisfying bytes_per_kv_token * kv_bound(pos0 + n) * n <= budget.
    // Computing kv_bound from pos0 + want pessimistically shrank larger wants (e.g. 4096 -> 1536 < 2048).
    auto fits = [&](int64_t n) -> bool {
        int64_t kv_bound = (int64_t) pos0 + n;
        if (kv_bound > max_pad) kv_bound = max_pad;
        kv_bound = ((kv_bound + 255) / 256) * 256;
        if (kv_bound < 256) kv_bound = 256;
        return (size_t) n <= budget / (bytes_per_kv_token * (size_t) kv_bound);
    };
    if (fits(want)) return want;
    int64_t lo = 1, hi = want;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (fits(mid)) lo = mid;
        else hi = mid - 1;
    }
    return (int) lo;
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

bool env_flag_default_on(const char * name) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
}

bool nemochonk_dual_graphs_enabled() {
    static const bool enabled = env_flag_default_on("NEMOCHONK_DUAL_GRAPHS");
    return enabled;
}

bool nemochonk_parallel_moe_enabled() {
    static const bool enabled = env_flag_default_on("NEMOCHONK_PARALLEL_MOE");
    return enabled;
}

bool nemochonk_pinned_io_enabled() {
    static const bool enabled = env_flag_default_on("NEMOCHONK_PINNED_IO");
    return enabled;
}

bool nemochonk_prefetch_next_enabled() {
    static const bool enabled = env_flag_enabled("NEMOCHONK_PREFETCH_NEXT");
    return enabled;
}

void prefetch_next_layer_weights(ggml_context * c, ggml_cgraph * gf, ggml_tensor * after,
                                 int il, const NemoChonkWeights & w) {
    if (!gf || !after || !w.buf || il < 0 || il >= w.n_layer) return;
    constexpr size_t kBudgetBytes = 24u << 20;  // keep within R9700 64 MB Infinity Cache
    std::vector<ggml_tensor *> next;
    if (il + 1 < w.n_layer) {
        const NemoChonkLayer & N = w.layers[il + 1];
        if (N.fused_gdn) next.push_back(N.fused_gdn);
        if (N.fused_mqa) next.push_back(N.fused_mqa);
        if (N.wv && (!N.fused_gdn_has_v || !N.fused_mqa_has_v)) next.push_back(N.wv);
        if (N.wo) next.push_back(N.wo);
        if (N.ffn_gate_inp) next.push_back(N.ffn_gate_inp);
        if (N.ffn_latent_down) next.push_back(N.ffn_latent_down);
    } else if (w.output_target) {
        next.push_back(w.output_target);
    } else if (w.output) {
        next.push_back(w.output);
    }
    ggml_tensor * srcs[GGML_MAX_SRC - 1];
    int n = 0;
    size_t bytes = 0;
    ggml_backend_buffer_type_t target_buft = ggml_backend_buffer_get_type(w.buf);
    for (ggml_tensor * t : next) {
        if (!t || !t->buffer || ggml_backend_buffer_get_type(t->buffer) != target_buft || !ggml_is_contiguous(t))
            continue;
        if (n == GGML_MAX_SRC - 1 || bytes >= kBudgetBytes) break;
        srcs[n++] = t;
        bytes += ggml_nbytes(t);
    }
    if (n > 0) ggml_build_forward_expand(gf, ggml_moe_fused_prefetch(c, after, srcs, n, kBudgetBytes));
}

int nemochonk_idle_hold_us() {
    static const int hold_us = []() {
        const char * v = std::getenv("NEMOCHONK_IDLE_HOLD_US");
        if (!v || !v[0]) return 8000;
        char * end = nullptr;
        const long val = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || val < 0) return 8000;
        return (int) val;
    }();
    return hold_us;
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

ggml_tensor * concat_dim1(ggml_context * c, std::vector<ggml_tensor *> & parts) {
    if (parts.empty()) return nullptr;
    if (parts.size() == 1) return parts[0];
    while (parts.size() > 1) {
        std::vector<ggml_tensor *> next;
        next.reserve((parts.size() + 1) / 2);
        for (size_t i = 0; i < parts.size(); i += 2) {
            if (i + 1 < parts.size()) {
                next.push_back(ggml_concat(c, parts[i], parts[i + 1], 1));
            } else {
                next.push_back(parts[i]);
            }
        }
        parts.swap(next);
    }
    return parts[0];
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
    NemochonkCache * const * batch_caches = nullptr;  // N-slot batch mode (batch_slots >= 1)
    const int * batch_kv_pads = nullptr;
    const size_t * batch_mask_offsets = nullptr;
    const NemochonkSlotStates * batch_slot_states = nullptr;
    ggml_tensor * batch_pos_all = nullptr;   // I64 [B * R]
    ggml_tensor * batch_slot_ids = nullptr;  // I32 [B]
    int batch_slots = 0;
    std::vector<ggml_tensor *> expert_nodes;
    bool verify = false;
    bool strix = false;

    Builder(ggml_context * ctx, ggml_cgraph * graph, const NemoChonkWeights & weights,
            NemochonkCache & cache_in, int p0, int n_tokens, int mask_width)
        : c(ctx), gf(graph), w(weights), cache(cache_in), pos0(p0), T(n_tokens), kv_len(p0 + n_tokens),
          kv_pad(mask_width) {}

    ggml_tensor * mm(ggml_tensor * weight, ggml_tensor * x) const {
        ggml_tensor * product = ggml_mul_mat(c, weight, x);
        if (strix && (weight->type == GGML_TYPE_IQ3_S || weight->type == GGML_TYPE_IQ4_XS ||
                      weight->type == GGML_TYPE_Q4_K)) {
            // These dense projections spill VGPRs in the gfx1151 MMB kernels at prefill widths.
            ggml_mul_mat_skip_mmb(product);
        }
        return product;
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
        if (L.ffn_up_target && L.ffn_down_target && L.ffn_up_expert && L.ffn_down_expert && w.expert_backend) {
            if (gf) ggml_build_forward_expand(gf, x);
            ggml_tensor * up_e = mm(L.ffn_up_expert, x);
            expert_nodes.push_back(up_e);
            ggml_tensor * act_e = relu_clamp_sqr(up_e, /*mark_expert=*/true);
            ggml_tensor * down_e = mm(L.ffn_down_expert, act_e);
            expert_nodes.push_back(down_e);
            if (gf) ggml_build_forward_expand(gf, down_e);

            ggml_tensor * up_t = mm(L.ffn_up_target, x);
            ggml_tensor * act_t = relu_clamp_sqr(up_t, /*mark_expert=*/false);
            ggml_tensor * down_t = mm(L.ffn_down_target, act_t);
            if (gf) ggml_build_forward_expand(gf, down_t);
            return ggml_add(c, down_t, down_e);
        }
        ggml_tensor * up = mm(L.ffn_up, x);
        ggml_tensor * act = relu_clamp_sqr(up);
        return mm(L.ffn_down, act);
    }

    struct MoeLaunch {
        bool is_tp = false;
        bool is_target_only = false;
        ggml_tensor * latent = nullptr;
        ggml_tensor * selected = nullptr;
        ggml_tensor * weights = nullptr;
        ggml_tensor * sum_e = nullptr;
        ggml_tensor * latent_up_e = nullptr;
        ggml_tensor * up_t_w = nullptr;
        ggml_tensor * down_t_w = nullptr;
    };

    bool is_prefill() const {
        return !verify && batch_slots == 0 && T > NEMOCHONK_MTP_MAX_VERIFY;
    }

    bool layer_uses_expert_device(const NemoChonkLayer & L, int il) const {
        if (!w.expert_backend) return false;
        if (is_prefill() &&
            L.ffn_up_exps_prefill_expert != nullptr && L.ffn_down_exps_prefill_expert != nullptr) return true;
        if (L.ffn_up_exps_expert != nullptr && L.ffn_down_exps_expert != nullptr) return true;
        if (il >= 0 && il < w.n_layer && w.hot && w.hot->lut[(size_t) il]) return true;
        return !L.expert_on_target;
    }

    MoeLaunch launch_moe_routed(ggml_tensor * routed, const NemoChonkLayer & L, int il) {
        const int n_used = w.n_expert_used;
        const int dim = w.moe_latent_size;
        const bool use_prefill_tp = (is_prefill() &&
                                     L.ffn_up_exps_prefill_target != nullptr &&
                                     L.ffn_down_exps_prefill_target != nullptr &&
                                     L.ffn_up_exps_prefill_expert != nullptr &&
                                     L.ffn_down_exps_prefill_expert != nullptr);
        const bool router_exp = L.router_on_expert && !L.expert_on_target &&
                                !use_prefill_tp &&
                                L.ffn_up_exps_expert == nullptr &&
                                !(il >= 0 && il < w.n_layer && w.hot && w.hot->lut[(size_t) il]);
        if (router_exp && gf) {
            // Ensure `routed` (hc_moe_read on target) finishes before expert split starts.
            ggml_build_forward_expand(gf, routed);
        }

        ggml_tensor * logits = mm(L.ffn_gate_inp, routed);       // [n_expert, T]
        if (router_exp) expert_nodes.push_back(logits);
        ggml_tensor * selected = nullptr;
        ggml_tensor * weights = nullptr;
        if (!w.router_bias_on_logits) {
            if (router_exp) {
                ggml_tensor * probs = ggml_sigmoid(c, logits);
                expert_nodes.push_back(probs);
                ggml_tensor * probs_3d = ggml_reshape_3d(c, probs, 1, w.n_expert, T);
                ggml_tensor * sel_probs = L.exp_probs_b ? ggml_add(c, probs, L.exp_probs_b) : probs;
                if (L.exp_probs_b) expert_nodes.push_back(sel_probs);
                selected = ggml_argsort_top_k(c, sel_probs, n_used);
                if (selected->view_src) expert_nodes.push_back(selected->view_src);
                ggml_tensor * w_get = ggml_get_rows(c, probs_3d, selected);
                expert_nodes.push_back(w_get);
                ggml_tensor * w2d = ggml_reshape_2d(c, w_get, n_used, T);
                if (w.expert_weights_norm) {
                    ggml_tensor * wsum = ggml_sum_rows(c, w2d);
                    expert_nodes.push_back(wsum);
                    ggml_tensor * wclamp = ggml_clamp(c, wsum, 6.103515625e-5f, INFINITY);
                    expert_nodes.push_back(wclamp);
                    w2d = ggml_div(c, w2d, wclamp);
                    expert_nodes.push_back(w2d);
                }
                weights = ggml_reshape_3d(c, w2d, 1, n_used, T);
                if (w.expert_weights_scale != 0.0f && w.expert_weights_scale != 1.0f) {
                    weights = ggml_scale(c, weights, w.expert_weights_scale);
                    expert_nodes.push_back(weights);
                }
            } else {
                TopKMoeRouterResult router = build_sigmoid_topk_moe_router(
                    c, gf, logits, L.exp_probs_b, w.n_expert, n_used, T,
                    w.expert_weights_norm, w.expert_weights_scale,
                    /*expand_weights=*/false);
                selected = router.selected;
                weights = router.weights_3d;
            }
        } else {
            ggml_tensor * probs = ggml_sigmoid(c, logits);
            if (router_exp) expert_nodes.push_back(probs);
            ggml_tensor * sel_probs = probs;
            if (L.exp_probs_b) {
                sel_probs = ggml_add(c, logits, L.exp_probs_b);
                if (router_exp) expert_nodes.push_back(sel_probs);
            }
            selected = ggml_argsort_top_k(c, sel_probs, n_used);
            if (router_exp && selected->view_src) expert_nodes.push_back(selected->view_src);
            ggml_tensor * probs3 = ggml_reshape_3d(c, probs, 1, w.n_expert, T);
            weights = ggml_get_rows(c, probs3, selected);
            if (router_exp) expert_nodes.push_back(weights);
            if (w.expert_weights_norm) {
                ggml_tensor * w2d = ggml_reshape_2d(c, weights, n_used, T);
                ggml_tensor * sum = ggml_sum_rows(c, w2d);
                if (router_exp) expert_nodes.push_back(sum);
                sum = ggml_clamp(c, sum, 6.103515625e-5f, INFINITY);
                if (router_exp) expert_nodes.push_back(sum);
                w2d = ggml_div(c, w2d, sum);
                if (router_exp) expert_nodes.push_back(w2d);
                weights = ggml_reshape_3d(c, w2d, 1, n_used, T);
            }
            if (w.expert_weights_scale != 0.0f && w.expert_weights_scale != 1.0f) {
                weights = ggml_scale(c, weights, w.expert_weights_scale);
                if (router_exp) expert_nodes.push_back(weights);
            }
        }
        ggml_tensor * latent = mm(L.ffn_latent_down, routed);    // [dim, T]
        if (router_exp) expert_nodes.push_back(latent);

        MoeLaunch ml;
        ml.latent = latent;
        ml.selected = selected;
        ml.weights = weights;

        const bool has_tp = use_prefill_tp ||
                            (L.ffn_up_exps_target != nullptr && L.ffn_down_exps_target != nullptr &&
                             L.ffn_up_exps_expert != nullptr && L.ffn_down_exps_expert != nullptr);
        const bool has_ep = !use_prefill_tp && (il >= 0 && il < w.n_layer && w.hot && w.hot->lut[(size_t) il] != nullptr);

        if (has_tp) {
            ml.is_tp = true;
            ml.up_t_w = use_prefill_tp ? L.ffn_up_exps_prefill_target : L.ffn_up_exps_target;
            ml.down_t_w = use_prefill_tp ? L.ffn_down_exps_prefill_target : L.ffn_down_exps_target;
            ggml_tensor * up_e_w = use_prefill_tp ? L.ffn_up_exps_prefill_expert : L.ffn_up_exps_expert;
            ggml_tensor * down_e_w = use_prefill_tp ? L.ffn_down_exps_prefill_expert : L.ffn_down_exps_expert;
            if (gf) {
                ggml_build_forward_expand(gf, weights);
                ggml_build_forward_expand(gf, selected);
                ggml_build_forward_expand(gf, latent);
            }
            // Dedicated views for the expert-device branch so the scheduler
            // never aliases rewritten cross-device view sources with target.
            ggml_tensor * latent3_e = ggml_reshape_3d(c, latent, dim, 1, T);
            ggml_tensor * weights2d_e = ggml_reshape_2d(c, weights, n_used, T);
            ggml_tensor * up_e = ggml_mul_mat_id(c, up_e_w, latent3_e, selected);
            expert_nodes.push_back(up_e);
            ggml_tensor * act_e = relu_clamp_sqr(up_e, /*mark_expert=*/true);
            ggml_tensor * down_e = ggml_mul_mat_id(c, down_e_w, act_e, selected);
            expert_nodes.push_back(down_e);
            mmid_adaptive_k_attach(selected, weights2d_e, T, il, nullptr);
            ml.sum_e = ggml_ds4_moe_fused_combine_shared(c, down_e, weights2d_e, nullptr);
            expert_nodes.push_back(ml.sum_e);
            if (gf) ggml_build_forward_expand(gf, ml.sum_e);
            return ml;
        }

        if (has_ep) {
            const bool use_lanes = (T <= NEMOCHONK_MTP_MAX_VERIFY);
            if (use_lanes) {
                const int n_lanes = w.hot->lanes_for_layer(L);
                ggml_tensor * hot_sel = ggml_moe_hot_routes(
                    c, selected, w.hot->lut[(size_t) il], nullptr, n_lanes, true);
                ggml_tensor * cold_sel = ggml_moe_hot_routes(
                    c, selected, w.hot->lut[(size_t) il], w.hot->hist[(size_t) il], n_lanes, false);
                if (gf) {
                    ggml_build_forward_expand(gf, weights);
                    ggml_build_forward_expand(gf, hot_sel);
                    ggml_build_forward_expand(gf, cold_sel);
                    ggml_build_forward_expand(gf, latent);
                }
                // Launch expert device's cold picks FIRST so it starts immediately.
                ggml_tensor * latent3_e = ggml_reshape_3d(c, latent, dim, 1, T);
                ggml_tensor * up_e = ggml_mul_mat_id(c, L.ffn_up_exps, latent3_e, cold_sel);
                expert_nodes.push_back(up_e);
                ggml_tensor * act_e = relu_clamp_sqr(up_e, /*mark_expert=*/true);
                ggml_tensor * down_e = ggml_mul_mat_id(c, L.ffn_down_exps, act_e, cold_sel);
                expert_nodes.push_back(down_e);
                if (gf) ggml_build_forward_expand(gf, down_e);

                // Run target's hot lanes right beside the expert device's cold picks.
                ggml_tensor * latent3_t = ggml_reshape_3d(c, latent, dim, 1, T);
                ggml_tensor * up_h = ggml_mul_mat_id(c, w.hot->up[(size_t) il], latent3_t, hot_sel);
                ggml_tensor * act_h = relu_clamp_sqr(up_h, /*mark_expert=*/false);
                ggml_tensor * lanes = ggml_mul_mat_id(c, w.hot->down[(size_t) il], act_h, hot_sel);
                if (gf) ggml_build_forward_expand(gf, lanes);

                // Bit-exact route-order combine on expert device (while target runs
                // attention/GDN + shared expert concurrently!).
                ggml_tensor * weights2d_e = ggml_reshape_2d(c, weights, n_used, T);
                ml.sum_e = ggml_moe_combine_lanes(c, down_e, lanes, weights2d_e, cold_sel);
                expert_nodes.push_back(ml.sum_e);
                if (gf) ggml_build_forward_expand(gf, ml.sum_e);
                return ml;
            } else {
                ggml_tensor * cold_sel = ggml_moe_hot_routes(
                    c, selected, w.hot->lut[(size_t) il], w.hot->hist[(size_t) il], 0, false);
                if (gf) {
                    ggml_build_forward_expand(gf, weights);
                    ggml_build_forward_expand(gf, cold_sel);
                    ggml_build_forward_expand(gf, latent);
                }
                ggml_tensor * latent3_e = ggml_reshape_3d(c, latent, dim, 1, T);
                ggml_tensor * weights2d_e = ggml_reshape_2d(c, weights, n_used, T);
                ggml_tensor * up_e = ggml_mul_mat_id(c, L.ffn_up_exps, latent3_e, cold_sel);
                expert_nodes.push_back(up_e);
                ggml_tensor * act_e = relu_clamp_sqr(up_e, /*mark_expert=*/true);
                ggml_tensor * down_e = ggml_mul_mat_id(c, L.ffn_down_exps, act_e, cold_sel);
                expert_nodes.push_back(down_e);
                ml.sum_e = ggml_ds4_moe_fused_combine_shared(c, down_e, weights2d_e, nullptr);
                expert_nodes.push_back(ml.sum_e);
                if (gf) ggml_build_forward_expand(gf, ml.sum_e);
                return ml;
            }
        }

        const bool mark_expert = !L.expert_on_target;
        if (mark_expert) {
            if (gf) {
                ggml_build_forward_expand(gf, weights);
                ggml_build_forward_expand(gf, selected);
                ggml_build_forward_expand(gf, latent);
            }
            ggml_tensor * latent3_e = ggml_reshape_3d(c, latent, dim, 1, T);
            ggml_tensor * weights2d_e = ggml_reshape_2d(c, weights, n_used, T);
            ggml_tensor * up = ggml_mul_mat_id(c, L.ffn_up_exps, latent3_e, selected);
            expert_nodes.push_back(up);
            ggml_tensor * act = relu_clamp_sqr(up, /*mark_expert=*/true);
            ggml_tensor * down = ggml_mul_mat_id(c, L.ffn_down_exps, act, selected);
            expert_nodes.push_back(down);
            mmid_adaptive_k_attach(selected, weights2d_e, T, il, nullptr);
            ml.sum_e = ggml_ds4_moe_fused_combine_shared(c, down, weights2d_e, nullptr);
            expert_nodes.push_back(ml.sum_e);
            if (L.post_moe_on_expert) {
                // Run rms_norm * ffn_routed_norm -> ffn_latent_up right on the
                // expert device (taking ~17 us of its spare slack) so the target
                // skips 3 kernels (~28 us) per MoE layer.
                ggml_tensor * normed_e = ggml_rms_norm(c, ml.sum_e, w.rms_eps);
                expert_nodes.push_back(normed_e);
                normed_e = ggml_mul(c, normed_e, L.ffn_routed_norm);
                expert_nodes.push_back(normed_e);
                ml.latent_up_e = mm(L.ffn_latent_up, normed_e);
                expert_nodes.push_back(ml.latent_up_e);
                if (gf) ggml_build_forward_expand(gf, ml.latent_up_e);
            } else {
                if (gf) ggml_build_forward_expand(gf, ml.sum_e);
            }
            return ml;
        }

        ml.is_target_only = true;
        return ml;
    }

    ggml_tensor * finish_moe(ggml_tensor * x, const NemoChonkLayer & L, int il, const MoeLaunch & ml) {
        const int n_used = w.n_expert_used;
        const int dim = w.moe_latent_size;

        ggml_tensor * shared = relu_clamp_sqr(mm(L.ffn_up_shexp, x));
        shared = mm(L.ffn_down_shexp, shared);

        if (ml.latent_up_e != nullptr) {
            if (gf) ggml_build_forward_expand(gf, shared);
            if (gf && nemochonk_prefetch_next_enabled() && T <= NEMOCHONK_MTP_MAX_VERIFY) {
                prefetch_next_layer_weights(c, gf, shared, il, w);
            }
            return ggml_add(c, ml.latent_up_e, shared);
        }

        ggml_tensor * moe_out = nullptr;
        if (ml.is_tp) {
            ggml_tensor * latent3_t = ggml_reshape_3d(c, ml.latent, dim, 1, T);
            ggml_tensor * weights2d_t = ggml_reshape_2d(c, ml.weights, n_used, T);
            ggml_tensor * up_t = ggml_mul_mat_id(c, ml.up_t_w, latent3_t, ml.selected);
            ggml_tensor * act_t = relu_clamp_sqr(up_t, /*mark_expert=*/false);
            ggml_tensor * down_t = ggml_mul_mat_id(c, ml.down_t_w, act_t, ml.selected);
            ggml_tensor * sum_t = ggml_ds4_moe_fused_combine_shared(c, down_t, weights2d_t, nullptr);
            // Expand independent target work BEFORE joining ml.sum_e so
            // late_cross_input_split keeps all target work concurrent with expert.
            if (gf) {
                ggml_build_forward_expand(gf, shared);
                ggml_build_forward_expand(gf, sum_t);
                if (nemochonk_prefetch_next_enabled() && T <= NEMOCHONK_MTP_MAX_VERIFY) {
                    prefetch_next_layer_weights(c, gf, sum_t, il, w);
                }
            }
            moe_out = ggml_add(c, sum_t, ml.sum_e);
        } else if (ml.sum_e != nullptr) {
            if (gf) {
                ggml_build_forward_expand(gf, shared);
                if (nemochonk_prefetch_next_enabled() && T <= NEMOCHONK_MTP_MAX_VERIFY) {
                    prefetch_next_layer_weights(c, gf, shared, il, w);
                }
            }
            moe_out = ml.sum_e;
        } else {
            if (gf) ggml_build_forward_expand(gf, ml.weights);
            ggml_tensor * latent3 = ggml_reshape_3d(c, ml.latent, dim, 1, T);
            ggml_tensor * weights2d = ggml_reshape_2d(c, ml.weights, n_used, T);
            ggml_tensor * up = ggml_mul_mat_id(c, L.ffn_up_exps, latent3, ml.selected);
            ggml_tensor * act = relu_clamp_sqr(up, /*mark_expert=*/false);
            ggml_tensor * down = ggml_mul_mat_id(c, L.ffn_down_exps, act, ml.selected);
            mmid_adaptive_k_attach(ml.selected, weights2d, T, il, nullptr);
            moe_out = ggml_ds4_moe_fused_combine_shared(c, down, weights2d, nullptr);
        }

        ggml_tensor * normed = ggml_rms_norm(c, moe_out, w.rms_eps);
        normed = ggml_mul(c, normed, L.ffn_routed_norm);
        ggml_tensor * latent_up = mm(L.ffn_latent_up, normed);
        return ggml_add(c, latent_up, shared);
    }

    ggml_tensor * build_moe(ggml_tensor * x, ggml_tensor * routed, const NemoChonkLayer & L, int il = -1) {
        MoeLaunch ml = launch_moe_routed(routed, L, il);
        return finish_moe(x, L, il, ml);
    }

    ggml_tensor * select_indexer_rows(ggml_tensor * scores) const {
        ggml_tensor * topk = ggml_top_k(c, scores, w.indexer_top_k);
        if (strix && scores->ne[1] >= 128) {
            // Attention and mask scatter consume only the set of row IDs.
            ggml_set_op_params_i32(topk, 1, 1);
        }
        return topk;
    }

    ggml_tensor * attend_mqa(ggml_tensor * q3, ggml_tensor * k_cache, ggml_tensor * v_cache,
                             ggml_tensor * base_mask, ggml_tensor * topk, int width) const {
        const int D = w.n_embd_head_k;
        ggml_tensor * keys = ggml_view_3d(c, k_cache, D, width, 1, k_cache->nb[1], k_cache->nb[2], 0);
        ggml_tensor * values = ggml_view_3d(c, v_cache, D, width, 1, v_cache->nb[1], v_cache->nb[2], 0);
        ggml_tensor * mask = topk ? ggml_ds4_indexer_mask(c, base_mask, topk, 0) : base_mask;
        ggml_tensor * qfa = ggml_cont(c, ggml_permute(c, q3, 0, 2, 1, 3));
        ggml_tensor * attn = ggml_flash_attn_ext(c, qfa, keys, values, ggml_cast(c, mask, GGML_TYPE_F16),
            1.0f / std::sqrt((float) D), 0.0f, 0.0f);
        if (strix && topk && D == 256 && width <= 262144 && width / 2 >= topk->ne[0] && topk->ne[0] <= 2560) {
            const int64_t queries = q3->ne[2];
            // Reuse the indexed HIP attention kernels for NemoChonk's DSA row IDs.
            // The mask excludes invisible rows and also preserves the dense fallback.
            if (queries <= NEMOCHONK_MTP_MAX_VERIFY && w.n_head <= 16) {
                attn->src[5] = topk;
            } else if (queries >= 128 && w.n_head == 16 && width >= 8192) {
                attn->src[5] = topk;
                attn->src[6] = qsa_pack_keys(c, keys);
                attn->src[7] = qsa_pack_values(c, values);
            }
        }
        ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);
        return ggml_reshape_2d(c, attn, (int64_t) D * w.n_head, q3->ne[2]);
    }

    ggml_tensor * build_mqa_buf(ggml_tensor * x, const NemoChonkLayer & L,
                                ggml_tensor * k_cache, ggml_tensor * v_cache,
                                ggml_tensor * idx_cache) {
        const int D = w.n_embd_head_k;
        const int H = w.n_head;

        ggml_tensor * q3 = nullptr;
        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        ggml_tensor * k_idx = nullptr;
        if (L.fused_mqa) {
            const int64_t q_rows = L.mqa_rows[0];
            const int64_t k_rows = L.mqa_rows[1];
            const int64_t v_rows = L.mqa_rows[2];
            const int64_t i_rows = L.mqa_rows[3];
            ggml_tensor * proj = mm(L.fused_mqa, x);
            q3 = ggml_view_3d(c, proj, D, H, T, (size_t) D * sizeof(float), proj->nb[1], 0);
            k = ggml_view_2d(c, proj, k_rows, T, proj->nb[1], (size_t) q_rows * sizeof(float));
            size_t idx_off = (size_t) (q_rows + k_rows) * sizeof(float);
            if (L.fused_mqa_has_v) {
                v = ggml_view_2d(c, proj, v_rows, T, proj->nb[1], idx_off);
                idx_off += (size_t) v_rows * sizeof(float);
            } else {
                v = mm(L.wv, x);
            }
            k_idx = ggml_view_2d(c, proj, i_rows, T, proj->nb[1], idx_off);
            if (T > 1) {
                k = ggml_cont(c, k);
                if (L.fused_mqa_has_v) v = ggml_cont(c, v);
                k_idx = ggml_cont(c, k_idx);
            }
        } else {
            ggml_tensor * q = mm(L.wq, x);  // [H*D, T]
            q3 = ggml_reshape_3d(c, q, D, H, T);
            k = mm(L.wk, x);  // [D, T]
            v = mm(L.wv, x);  // [D, T]
            k_idx = mm(L.indexer_attn_k, x);  // [128, T]
        }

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

        ggml_tensor * topk = nullptr;
        const int n_kv = pos0 + T;
        // Stable graphs (pos_idx != nullptr) are reused across all positions in
        // a kv_pad bucket, so size the indexer key view to kv_pad and gate
        // visibility via kq_mask_base instead of baking build-time pos0/n_kv.
        const int idx_rows = pos_idx ? kv_pad : n_kv;
        if (idx_rows > w.indexer_top_k) {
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
            topk = select_indexer_rows(scores);
        }
        return mm(L.wo, attend_mqa(q3, k_cache, v_cache, kq_mask_base, topk, kv_pad));
    }

    ggml_tensor * build_mqa(ggml_tensor * x, const NemoChonkLayer & L, int il) {
        if (!batch_caches || batch_slots < 1) {
            return build_mqa_buf(x, L, cache.k[il], cache.v[il], cache.indexer_k[il]);
        }
        const int D = w.n_embd_head_k;
        const int H = w.n_head;
        const int B = batch_slots;
        const int R = T / B;

        ggml_tensor * q3 = nullptr;
        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        ggml_tensor * k_idx = nullptr;
        if (L.fused_mqa) {
            const int64_t q_rows = L.mqa_rows[0];
            const int64_t k_rows = L.mqa_rows[1];
            const int64_t v_rows = L.mqa_rows[2];
            const int64_t i_rows = L.mqa_rows[3];
            ggml_tensor * proj = mm(L.fused_mqa, x);
            q3 = ggml_view_3d(c, proj, D, H, T, (size_t) D * sizeof(float), proj->nb[1], 0);
            k = ggml_view_2d(c, proj, k_rows, T, proj->nb[1], (size_t) q_rows * sizeof(float));
            size_t idx_off = (size_t) (q_rows + k_rows) * sizeof(float);
            if (L.fused_mqa_has_v) {
                v = ggml_view_2d(c, proj, v_rows, T, proj->nb[1], idx_off);
                idx_off += (size_t) v_rows * sizeof(float);
            } else {
                v = mm(L.wv, x);
            }
            k_idx = ggml_view_2d(c, proj, i_rows, T, proj->nb[1], idx_off);
            if (T > 1) {
                k = ggml_cont(c, k);
                if (L.fused_mqa_has_v) v = ggml_cont(c, v);
                k_idx = ggml_cont(c, k_idx);
            }
        } else {
            ggml_tensor * q = mm(L.wq, x);
            q3 = ggml_reshape_3d(c, q, D, H, T);
            k = mm(L.wk, x);
            v = mm(L.wv, x);
            k_idx = mm(L.indexer_attn_k, x);
        }
        k_idx = ggml_norm(c, k_idx, w.norm_eps);
        k_idx = ggml_mul(c, k_idx, L.indexer_k_norm);
        k_idx = ggml_add(c, k_idx, L.indexer_k_norm_b);

        bool any_sparse = false;
        for (int s = 0; s < B; ++s) {
            if (batch_kv_pads[s] > w.indexer_top_k) {
                any_sparse = true;
                break;
            }
        }
        ggml_tensor * q_idx_all = nullptr;
        ggml_tensor * hw_all = nullptr;
        if (any_sparse) {
            ggml_tensor * qn = ggml_norm(c, x, w.norm_eps);
            qn = ggml_mul(c, qn, L.indexer_q_norm);
            qn = ggml_add(c, qn, L.indexer_q_norm_b);
            ggml_tensor * qp = mm(L.indexer_attn_q_b, qn);
            q_idx_all = ggml_reshape_4d(c, qp, 128, w.indexer_n_head, T, 1);
            ggml_tensor * hw = mm(L.indexer_proj, x);
            hw = ggml_scale(c, hw, 1.0f / std::sqrt((float) (128 * w.indexer_n_head)));
            hw_all = ggml_reshape_4d(c, hw, w.indexer_n_head, T, 1, 1);
        }

        std::vector<ggml_tensor *> attn_parts;
        attn_parts.reserve((size_t) B);
        for (int s = 0; s < B; ++s) {
            NemochonkCache & ca = *batch_caches[s];
            const int col_off = s * R;
            const int kvp = batch_kv_pads[s];
            ggml_tensor * q3_s = ggml_view_3d(c, q3, D, H, R, q3->nb[1], q3->nb[2], (size_t) col_off * q3->nb[2]);
            ggml_tensor * k_s = ggml_view_2d(c, k, D, R, k->nb[1], (size_t) col_off * k->nb[1]);
            ggml_tensor * v_s = ggml_view_2d(c, v, D, R, v->nb[1], (size_t) col_off * v->nb[1]);
            ggml_tensor * ki_s = ggml_view_2d(c, k_idx, 128, R, k_idx->nb[1], (size_t) col_off * k_idx->nb[1]);
            ggml_tensor * pos_s = ggml_view_1d(c, batch_pos_all, R, (size_t) col_off * sizeof(int64_t));
            ggml_tensor * mask_s = ggml_view_4d(c, kq_mask_base, kvp, R, 1, 1,
                (size_t) kvp * sizeof(float),
                (size_t) kvp * (size_t) R * sizeof(float),
                (size_t) kvp * (size_t) R * sizeof(float),
                batch_mask_offsets[s] * sizeof(float));

            ggml_build_forward_expand(gf, ggml_set_rows(c, ca.k[il], k_s, pos_s));
            ggml_build_forward_expand(gf, ggml_set_rows(c, ca.v[il], v_s, pos_s));
            ggml_build_forward_expand(gf, ggml_set_rows(c, ca.indexer_k[il], ki_s, pos_s));

            ggml_tensor * topk = nullptr;
            if (kvp > w.indexer_top_k) {
                ggml_tensor * q_idx_s = ggml_view_4d(c, q_idx_all, 128, w.indexer_n_head, R, 1,
                    q_idx_all->nb[1], q_idx_all->nb[2], q_idx_all->nb[3],
                    (size_t) col_off * q_idx_all->nb[2]);
                ggml_tensor * hw_s = ggml_view_4d(c, hw_all, w.indexer_n_head, R, 1, 1,
                    hw_all->nb[1], hw_all->nb[2], hw_all->nb[3],
                    (size_t) col_off * hw_all->nb[1]);
                ggml_tensor * keys = ggml_view_2d(c, ca.indexer_k[il], 128, kvp, ca.indexer_k[il]->nb[1], 0);
                ggml_tensor * scores = verify
                    ? ggml_ds4_indexer_score_tokenwise(c, q_idx_s, hw_s, keys, mask_s, 1)
                    : ggml_ds4_indexer_score_masked(c, q_idx_s, hw_s, keys, mask_s, 0, 1);
                topk = select_indexer_rows(scores);
            }
            attn_parts.push_back(attend_mqa(q3_s, ca.k[il], ca.v[il], mask_s, topk, kvp));
        }

        ggml_tensor * attn2d = concat_dim1(c, attn_parts);
        return mm(L.wo, attn2d);
    }

    ggml_tensor * build_gdp(ggml_tensor * x, const NemoChonkLayer & L, int il) {
        const int h = w.ssm_n_group;
        const int d = w.ssm_d_state;
        const int v = w.ssm_d_inner / h;
        const int r = w.ssm_householder;
        const int channels = h * (d + r * (d + v));

        if (batch_caches && batch_slots >= 1) {
            if (!L.fused_gdn || !batch_slot_states || !batch_slot_ids ||
                il >= (int) batch_slot_states->state.size() || !batch_slot_states->state[il]) {
                return nullptr;
            }
            const int B = batch_slots;
            const int R = T / B;
            const int64_t q_rows = L.gdn_rows[0], k_rows = L.gdn_rows[1], v_rows = L.gdn_rows[2];
            const int64_t wg_rows = L.gdn_rows[3], alpha_rows = L.gdn_rows[4], beta_rows = L.gdn_rows[5];
            ggml_tensor * proj = mm(L.fused_gdn, x);
            ggml_tensor * vp = L.fused_gdn_has_v ? nullptr : mm(L.wv, x);
            const int64_t chans = L.fused_gdn_has_v ? (q_rows + k_rows + v_rows) : (q_rows + k_rows);
            ggml_tensor * wg_proj = ggml_view_2d(c, proj, wg_rows, T, proj->nb[1], (size_t) chans * 4);
            ggml_tensor * alpha_raw = ggml_view_2d(c, proj, alpha_rows, T, proj->nb[1],
                (size_t) (chans + wg_rows) * 4);
            ggml_tensor * beta_raw = ggml_view_2d(c, proj, beta_rows, T, proj->nb[1],
                (size_t) (chans + wg_rows + alpha_rows) * 4);

            std::vector<ggml_tensor *> mixed_parts;
            mixed_parts.reserve((size_t) B);
            for (int s = 0; s < B; ++s) {
                NemochonkCache & ca = *batch_caches[s];
                const int col_off = s * R;
                ggml_tensor * proj_s = ggml_view_2d(c, proj, proj->ne[0], R, proj->nb[1],
                    (size_t) col_off * proj->nb[1]);
                ggml_tensor * spec_conv = (verify && il < (int) ca.spec_conv.size() && ca.spec_conv[il])
                    ? ca.spec_conv[il] : nullptr;
                ggml_tensor * mixed_s = nullptr;
                if (L.fused_gdn_has_v) {
                    mixed_s = ggml_nemo_gdn_conv(c, proj_s, L.ssm_conv1d, ca.conv[il],
                        (int) q_rows, (int) k_rows, (int) v_rows, spec_conv);
                } else {
                    ggml_tensor * vp_s = ggml_view_2d(c, vp, vp->ne[0], R, vp->nb[1],
                        (size_t) col_off * vp->nb[1]);
                    mixed_s = ggml_nemo_gdn_conv_split(c, proj_s, vp_s, L.ssm_conv1d, ca.conv[il],
                        (int) q_rows, (int) k_rows, (int) v_rows, spec_conv);
                }
                mixed_parts.push_back(mixed_s);
            }
            ggml_tensor * mixed = concat_dim1(c, mixed_parts);
            ggml_tensor * packed = ggml_nemo_gdn_prep(c, mixed, beta_raw, alpha_raw,
                L.ssm_dt, L.ssm_a, (int) h, (int) d, (int) v, (int) r, w.ssm_decay_min);
            const int64_t rr = (int64_t) R * r;
            const int64_t gsize_slot = (int64_t) h * rr;
            const int64_t qsz_slot = (int64_t) d * gsize_slot;
            const int64_t gsize_all = gsize_slot * B;
            const int64_t qsz_all = qsz_slot * B;
            ggml_tensor * q4 = ggml_view_4d(c, packed, d, h, rr, B,
                (size_t) d * 4, (size_t) d * h * 4, (size_t) qsz_slot * 4, 0);
            ggml_tensor * k4 = ggml_view_4d(c, packed, d, h, rr, B,
                (size_t) d * 4, (size_t) d * h * 4, (size_t) qsz_slot * 4, (size_t) qsz_all * 4);
            ggml_tensor * v4 = ggml_view_4d(c, packed, d, h, rr, B,
                (size_t) d * 4, (size_t) d * h * 4, (size_t) qsz_slot * 4, (size_t) 2 * qsz_all * 4);
            ggml_tensor * g4 = ggml_view_4d(c, packed, 1, h, rr, B,
                (size_t) 4, (size_t) h * 4, (size_t) gsize_slot * 4, (size_t) 3 * qsz_all * 4);
            ggml_tensor * b4 = ggml_view_4d(c, packed, 1, h, rr, B,
                (size_t) 4, (size_t) h * 4, (size_t) gsize_slot * 4, (size_t) (3 * qsz_all + gsize_all) * 4);

            ggml_tensor * state4 = batch_slot_states->state[il];
            ggml_tensor * gdn = nullptr;
            if (verify) {
                gdn = ggml_gated_delta_net_mapped_verify(c, q4, k4, v4, g4, b4, state4, batch_slot_ids);
                if (!gdn) return nullptr;
                ggml_tensor * log = ggml_gated_delta_net_capture_replay_log(c, gdn)->src[0];
                if (!log) return nullptr;
                const int64_t log_per_slot = (int64_t) (2 * d + 1) * h * rr;
                for (int s = 0; s < B; ++s) {
                    ggml_tensor * log_s = ggml_view_1d(c, log, log_per_slot, (size_t) s * log->nb[3]);
                    ggml_tensor * dst_log = ggml_view_1d(c, batch_caches[s]->spec_log[il], log_per_slot, 0);
                    ggml_build_forward_expand(gf, ggml_cpy(c, log_s, dst_log));
                }
            } else {
                gdn = ggml_gated_delta_net_active_inplace(c, q4, k4, v4, g4, b4, state4, batch_slot_ids);
                ggml_gated_delta_net_set_skip_intermediate(gdn, true);
            }
            ggml_tensor * out = ggml_nemo_gdn_post(c, gdn, wg_proj, L.ssm_norm, h, v, r, w.rms_eps);
            return mm(L.wo, out);
        }

        ggml_tensor * mixed = nullptr;
        ggml_tensor * beta_raw = nullptr;
        ggml_tensor * alpha_raw = nullptr;
        ggml_tensor * wg_proj = nullptr;
        if (L.fused_gdn) {
            const int64_t q_rows = L.gdn_rows[0], k_rows = L.gdn_rows[1], v_rows = L.gdn_rows[2];
            const int64_t wg_rows = L.gdn_rows[3], alpha_rows = L.gdn_rows[4], beta_rows = L.gdn_rows[5];
            ggml_tensor * proj = mm(L.fused_gdn, x);  // [total_rows, T]
            ggml_tensor * spec_conv = (verify && il < (int) cache.spec_conv.size() &&
                                       cache.spec_conv[il]) ? cache.spec_conv[il] : nullptr;
            if (L.fused_gdn_has_v) {
                const int64_t chans = q_rows + k_rows + v_rows;
                mixed = ggml_nemo_gdn_conv(c, proj, L.ssm_conv1d, cache.conv[il],
                    (int) q_rows, (int) k_rows, (int) v_rows, spec_conv);
                wg_proj = ggml_view_2d(c, proj, wg_rows, T, proj->nb[1], (size_t) chans * 4);
                alpha_raw = ggml_view_2d(c, proj, alpha_rows, T, proj->nb[1],
                    (size_t) (chans + wg_rows) * 4);
                beta_raw = ggml_view_2d(c, proj, beta_rows, T, proj->nb[1],
                    (size_t) (chans + wg_rows + alpha_rows) * 4);
            } else {
                const int64_t qk_rows = q_rows + k_rows;
                ggml_tensor * vp = mm(L.wv, x);
                mixed = ggml_nemo_gdn_conv_split(c, proj, vp, L.ssm_conv1d, cache.conv[il],
                    (int) q_rows, (int) k_rows, (int) v_rows, spec_conv);
                wg_proj = ggml_view_2d(c, proj, wg_rows, T, proj->nb[1], (size_t) qk_rows * 4);
                alpha_raw = ggml_view_2d(c, proj, alpha_rows, T, proj->nb[1],
                    (size_t) (qk_rows + wg_rows) * 4);
                beta_raw = ggml_view_2d(c, proj, beta_rows, T, proj->nb[1],
                    (size_t) (qk_rows + wg_rows + alpha_rows) * 4);
            }
        } else if (strix && w.ssm_d_conv == 4 && v <= 128) {
            // Mixed-quant projections still use the fused convolution and output gate.
            ggml_tensor * qp = mm(L.wq, x);
            ggml_tensor * kp = mm(L.wk, x);
            ggml_tensor * vp = mm(L.wv, x);
            ggml_tensor * spec_conv = (verify && il < (int) cache.spec_conv.size())
                ? cache.spec_conv[il] : nullptr;
            mixed = ggml_nemo_gdn_conv_split(c, ggml_concat(c, qp, kp, 0), vp,
                L.ssm_conv1d, cache.conv[il], h * d, h * d * r, h * v * r, spec_conv);
            beta_raw = mm(L.ssm_beta, x);
            alpha_raw = mm(L.ssm_alpha, x);
            wg_proj = mm(L.wg, x);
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
            if (v < d || r > 1) {
                ggml_gated_delta_net_set_sparse_layout(gdn, (int) v, (int) r);
            }
        }

        if (wg_proj) {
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

        const bool parallel_moe = nemochonk_parallel_moe_enabled();
        for (int il = 0; il < w.n_layer; ++il) {
            const NemoChonkLayer & L = w.layers[il];
            ggml_tensor * shortcut = nullptr;
            MoeLaunch ml;
            const bool launch_early =
                parallel_moe && L.ffn_kind == NemoChonkFfnKind::Moe &&
                L.hc_moe_read != nullptr && layer_uses_expert_device(L, il);
            if (launch_early) {
                // NemoChonk's routed MoE reads pre-attention `streams` via hc_moe_read,
                // so launch the router + latent_down + expert-device branch FIRST and
                // run the entire GDN/MQA attention + shared expert + target TP slice
                // concurrently on the target device!
                shortcut = read_streams(streams, L.hc_moe_read, L.ffn_pre_exp_norm);
                ml = launch_moe_routed(shortcut, L, il);
            }

            ggml_tensor * cur = read_streams(streams, L.hc_attn_read, L.attn_norm);
            if (!launch_early && L.hc_moe_read) {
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
                    cur = launch_early ? finish_moe(cur, L, il, ml)
                                       : build_moe(cur, shortcut, L, il);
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
constexpr int kStableKindMtpDraft = 16;
constexpr int kStableKindMtpKv = 17;
constexpr int kStableKindMtpChain = 18;
constexpr int kStableKindMtpDraftTop = 19;
constexpr int kStableKindMtpDraftShort = 21;
constexpr int kStableKindMtpDraftTopShort = 22;
constexpr int kStableKindMtpChainShort = 23;

NemochonkCache::StableCtx * acquire_stable_entry(NemochonkCache & cache, int kind, int a, int b,
                                                 ggml_backend_t target_backend,
                                                 ggml_backend_t expert_backend) {
    static std::atomic<uint64_t> use_clock{1};
    const uint64_t now = use_clock.fetch_add(1, std::memory_order_relaxed);
    for (NemochonkCache::StableCtx & e : cache.stable_ctxs) {
        if (e.kind == kind && e.a == a && e.b == b && e.ctx) {
            e.last_use = now;
            return &e;
        }
    }
    if (cache.stable_ctxs.size() >= 24) {
        size_t victim = 0;
        for (size_t i = 1; i < cache.stable_ctxs.size(); ++i) {
            if (cache.stable_ctxs[i].last_use < cache.stable_ctxs[victim].last_use) victim = i;
        }
        NemochonkCache::StableCtx & old = cache.stable_ctxs[victim];
        invalidate_ctx_graphs(old.ctx, target_backend, expert_backend);
        if (old.sched) {
            ggml_backend_sched_free(old.sched);
            old.sched = nullptr;
        }
        if (old.gallocr) {
            ggml_gallocr_free((ggml_gallocr_t) old.gallocr);
            old.gallocr = nullptr;
        }
        if (old.ctx) ggml_free(old.ctx);
        cache.stable_ctxs.erase(cache.stable_ctxs.begin() + (std::ptrdiff_t) victim);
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
    e.kind = kind; e.a = a; e.b = b; e.last_use = now; e.ctx = ctx;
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
                                bool lazy_logits, ggml_tensor ** out_logits_tensor,
                                int32_t * out_greedy_tok,
                                ggml_tensor ** out_logits_expert_tensor,
                                int top_k,
                                std::vector<int32_t> * out_top_ids,
                                std::vector<float> * out_top_vals) {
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
    const bool greedy_only = (out_greedy_tok != nullptr && !lazy_logits &&
                              ((n_tokens == 1 && !all_logits && !verify) ||
                               (verify && all_logits)));
    const bool want_top_k = (!greedy_only && top_k > 0 && out_top_ids != nullptr && out_top_vals != nullptr &&
                             stable && top_k < w.n_vocab &&
                             (!w.output_expert || (top_k < w.vocab_target && top_k < w.vocab_expert)));
    const bool gdn_debug = nemochonk_gdn_debug_enabled();

    NemochonkCache::StableCtx * se = nullptr;
    bool reuse = false;
    bool direct = false;
    bool split_cached = false;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    if (stable) {
        const int skind = (verify ? 1 : 0) | (all_logits ? 2 : 0) | (want_top_k ? 4 : 0) | (greedy_only ? 8 : 0);
        const int sa = want_top_k ? (n_tokens | (top_k << 8)) : n_tokens;
        se = acquire_stable_entry(cache, skind, sa, kv_pad, target_backend, expert_backend);
        if (!se) {
            set_last_error("nemochonk: graph context allocation failed");
            return false;
        }
        if (se->gf && (se->direct || se->split_cached)) {
            if (gdn_debug) std::fprintf(stderr,"[direct-debug] reuse gf=%p split=%d T=%d kv=%d\n",(void*)se->gf,(int)se->split_cached,n_tokens,kv_pad);
            reuse = true;
            direct = se->direct;
            split_cached = se->split_cached;
            ctx = se->ctx;
            gf = se->gf;
        } else {
            invalidate_ctx_graphs(se->ctx, target_backend, expert_backend);
            if (se->sched) ggml_backend_sched_reset(se->sched);
            ggml_reset(se->ctx);
            se->gf = nullptr;
            se->direct = false;
            se->split_cached = false;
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
    ggml_tensor * logits_expert = nullptr;
    ggml_tensor * best_target = nullptr;
    ggml_tensor * best_val_target = nullptr;
    ggml_tensor * best_expert = nullptr;
    ggml_tensor * best_val_expert = nullptr;
    ggml_tensor * top_ids_target = nullptr;
    ggml_tensor * top_vals_target = nullptr;
    ggml_tensor * top_ids_expert = nullptr;
    ggml_tensor * top_vals_expert = nullptr;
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
        b.strix = ggml_backend_cuda_qwen4exp_supported(target_backend);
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
        const bool lmhead_tp = (w.output_target != nullptr && w.output_expert != nullptr && expert_backend != nullptr);
        if (lmhead_tp) {
            ggml_tensor * in_t = (all_logits || n_tokens == 1)
                ? x
                : ggml_view_2d(ctx, x, w.n_embd, 1, x->nb[1], (size_t) (n_tokens - 1) * x->nb[1]);
            ggml_tensor * in_e = (all_logits || n_tokens == 1)
                ? x
                : ggml_view_2d(ctx, x, w.n_embd, 1, x->nb[1], (size_t) (n_tokens - 1) * x->nb[1]);
            // Kick off expert device's vocab slice FIRST so both GPUs compute
            // output.weight concurrently with zero cross-GPU logit transfer.
            ggml_build_forward_expand(gf, x);
            logits_expert = ggml_mul_mat(ctx, w.output_expert, in_e);
            ggml_set_name(logits_expert, all_logits ? "logits_all_expert" : "logits_expert");
            expert_nodes.push_back(logits_expert);
            const int64_t lrows = (all_logits && n_tokens > 1) ? (int64_t) n_tokens : 1;
            if (greedy_only) {
                ggml_set_output(logits_expert);
                best_expert = ggml_argmax(ctx, logits_expert);
                ggml_set_output(best_expert);
                expert_nodes.push_back(best_expert);
                ggml_tensor * le_col = (lrows > 1)
                    ? ggml_reshape_3d(ctx, logits_expert, 1, w.vocab_expert, lrows)
                    : ggml_reshape_2d(ctx, logits_expert, 1, w.vocab_expert);
                ggml_tensor * be_idx = (lrows > 1)
                    ? ggml_reshape_2d(ctx, best_expert, 1, lrows)
                    : best_expert;
                best_val_expert = ggml_get_rows(ctx, le_col, be_idx);
                ggml_set_output(best_val_expert);
                expert_nodes.push_back(best_val_expert);
                ggml_build_forward_expand(gf, best_expert);
                ggml_build_forward_expand(gf, best_val_expert);
            } else if (want_top_k) {
                ggml_set_output(logits_expert);
                top_ids_expert = ggml_top_k(ctx, logits_expert, top_k);
                ggml_set_output(top_ids_expert);
                expert_nodes.push_back(top_ids_expert);
                top_vals_expert = ggml_get_rows(
                    ctx, ggml_reshape_3d(ctx, logits_expert, 1, w.vocab_expert, lrows), top_ids_expert);
                ggml_set_output(top_vals_expert);
                expert_nodes.push_back(top_vals_expert);
                ggml_build_forward_expand(gf, top_ids_expert);
                ggml_build_forward_expand(gf, top_vals_expert);
            } else {
                ggml_set_output(logits_expert);
                ggml_build_forward_expand(gf, logits_expert);
            }

            logits = ggml_mul_mat(ctx, w.output_target, in_t);
            ggml_set_name(logits, all_logits ? "logits_all_target" : "logits_target");
            if (greedy_only) {
                ggml_set_output(logits);
                best_target = ggml_argmax(ctx, logits);
                ggml_set_output(best_target);
                ggml_tensor * lt_col = (lrows > 1)
                    ? ggml_reshape_3d(ctx, logits, 1, w.vocab_target, lrows)
                    : ggml_reshape_2d(ctx, logits, 1, w.vocab_target);
                ggml_tensor * bt_idx = (lrows > 1)
                    ? ggml_reshape_2d(ctx, best_target, 1, lrows)
                    : best_target;
                best_val_target = ggml_get_rows(ctx, lt_col, bt_idx);
                ggml_set_output(best_val_target);
                ggml_build_forward_expand(gf, best_target);
                ggml_build_forward_expand(gf, best_val_target);
            } else if (want_top_k) {
                ggml_set_output(logits);
                top_ids_target = ggml_top_k(ctx, logits, top_k);
                ggml_set_output(top_ids_target);
                top_vals_target = ggml_get_rows(
                    ctx, ggml_reshape_3d(ctx, logits, 1, w.vocab_target, lrows), top_ids_target);
                ggml_set_output(top_vals_target);
                ggml_build_forward_expand(gf, top_ids_target);
                ggml_build_forward_expand(gf, top_vals_target);
            } else {
                ggml_set_output(logits);
                ggml_build_forward_expand(gf, logits);
            }
        } else {
            if (all_logits || n_tokens == 1) {
                logits = ggml_mul_mat(ctx, w.output, x);
                ggml_set_name(logits, all_logits ? "logits_all" : "logits");
            } else {
                ggml_tensor * last = ggml_view_2d(ctx, x, w.n_embd, 1, x->nb[1],
                    (size_t) (n_tokens - 1) * x->nb[1]);
                logits = ggml_mul_mat(ctx, w.output, last);
                ggml_set_name(logits, "logits");
            }
            const int64_t lrows = (all_logits && n_tokens > 1) ? (int64_t) n_tokens : 1;
            if (greedy_only) {
                ggml_set_output(logits);
                best_target = ggml_argmax(ctx, logits);
                ggml_set_output(best_target);
                ggml_build_forward_expand(gf, best_target);
            } else if (want_top_k) {
                ggml_set_output(logits);
                top_ids_target = ggml_top_k(ctx, logits, top_k);
                ggml_set_output(top_ids_target);
                top_vals_target = ggml_get_rows(
                    ctx, ggml_reshape_3d(ctx, logits, 1, w.n_vocab, lrows), top_ids_target);
                ggml_set_output(top_vals_target);
                ggml_build_forward_expand(gf, top_ids_target);
                ggml_build_forward_expand(gf, top_vals_target);
            } else {
                ggml_set_output(logits);
                ggml_build_forward_expand(gf, logits);
            }
        }
        if (se && expert_nodes.empty()) {
            if (gdn_debug) std::fprintf(stderr,"[direct-debug] caching gf=%p kind=%d T=%d kv=%d\n",(void*)gf,verify?3:0,n_tokens,kv_pad);
            direct = true;
            se->gf = gf;
            se->direct = true;
            se->split_cached = false;
            se->in_embed = inp_embed;
            se->in_mask = kq_mask_base;
            se->in_pos = pos_idx;
            se->out_logits = logits;
            se->out_logits_expert = logits_expert;
            se->out_best = best_target;
            se->out_best_val = best_val_target;
            se->out_best_expert = best_expert;
            se->out_best_val_expert = best_val_expert;
            se->out_top_ids = top_ids_target;
            se->out_top_vals = top_vals_target;
            se->out_top_ids_expert = top_ids_expert;
            se->out_top_vals_expert = top_vals_expert;
            se->out_hidden = x;
            se->expert_nodes = expert_nodes;
            se->verify_mode = verify ? 1 : 0;
        } else if (se && !expert_nodes.empty() && expert_backend && nemochonk_dual_graphs_enabled()) {
            split_cached = true;
            se->gf = gf;
            se->direct = false;
            se->split_cached = true;
            se->in_embed = inp_embed;
            se->in_mask = kq_mask_base;
            se->in_pos = pos_idx;
            se->out_logits = logits;
            se->out_logits_expert = logits_expert;
            se->out_best = best_target;
            se->out_best_val = best_val_target;
            se->out_best_expert = best_expert;
            se->out_best_val_expert = best_val_expert;
            se->out_top_ids = top_ids_target;
            se->out_top_vals = top_vals_target;
            se->out_top_ids_expert = top_ids_expert;
            se->out_top_vals_expert = top_vals_expert;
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
        logits_expert = se->out_logits_expert;
        best_target = se->out_best;
        best_val_target = se->out_best_val;
        best_expert = se->out_best_expert;
        best_val_expert = se->out_best_val_expert;
        top_ids_target = se->out_top_ids;
        top_vals_target = se->out_top_vals;
        top_ids_expert = se->out_top_ids_expert;
        top_vals_expert = se->out_top_vals_expert;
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
            gf->uid = ggml_graph_next_uid();
        }
    } else if (split_cached) {
        if (!reuse) {
            if (!cache.split_cpu) cache.split_cpu = ggml_backend_cpu_init();
            if (!se->sched && cache.split_cpu) {
                ggml_backend_t backends[3] = { target_backend, expert_backend, cache.split_cpu };
                se->sched = ggml_backend_sched_new(backends, nullptr, 3, kNemochonkGraphNodes,
                                                   /*parallel=*/true, /*op_offload=*/false);
                if (se->sched) {
                    ggml_backend_sched_set_n_copies(se->sched, 1);
                    if (env_flag_default_on("NEMOCHONK_DEDICATED_COPIES")) {
                        ggml_backend_sched_set_dedicated_copies(se->sched, true);
                    }
                    ggml_backend_sched_set_late_cross_input_split(se->sched, true);
                }
            }
            if (!se->sched) {
                se->gf = nullptr;
                se->split_cached = false;
                set_last_error("nemochonk: split scheduler creation failed");
                return false;
            }
            ggml_backend_sched_reset(se->sched);
            pin_split(se->sched, gf, target_backend, expert_backend, expert_nodes);
            if (!ggml_backend_sched_alloc_graph(se->sched, gf)) {
                std::fprintf(stderr, "[nemochonk] split cached graph alloc failed (T=%d pos0=%d kv_pad=%d nodes=%d)\n",
                             n_tokens, pos0, kv_pad, ggml_graph_n_nodes(gf));
                se->gf = nullptr;
                se->split_cached = false;
                set_last_error("nemochonk: graph allocation failed");
                return false;
            }
            if (nemochonk_profile_enabled()) {
                std::fprintf(stderr,
                    "[nemochonk-profile] cached split graph T=%d kv_pad=%d nodes=%d splits=%d\n",
                    n_tokens, kv_pad, ggml_graph_n_nodes(gf), ggml_backend_sched_get_n_splits(se->sched));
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

    const size_t embed_bytes = sizeof(float) * (size_t) w.n_embd * (size_t) n_tokens;
    const size_t mask_bytes = sizeof(float) * (size_t) kv_pad * (size_t) n_tokens;
    const size_t pos_bytes = pos_idx ? sizeof(int64_t) * (size_t) n_tokens : 0;
    const size_t logit_rows = all_logits ? (size_t) n_tokens : 1;
    const bool defer_logits = lazy_logits && all_logits && (direct || split_cached) &&
                              out_logits_tensor != nullptr &&
                              (logits_expert == nullptr || out_logits_expert_tensor != nullptr);
    const size_t logits_t_cols = logits_expert ? (size_t) w.vocab_target : (size_t) w.n_vocab;
    const size_t logits_bytes = (defer_logits || greedy_only || want_top_k) ? 0 : sizeof(float) * logits_t_cols * logit_rows;
    const size_t top_t_bytes = want_top_k ? (sizeof(int32_t) + sizeof(float)) * (size_t) top_k * logit_rows : 0;
    const size_t hidden_bytes = want_hidden ? sizeof(float) * (size_t) w.n_embd * (size_t) n_tokens : 0;

    bool mask_on_device = false;
#if defined(LUCE_BACKEND_HIP)
    if (!stable && !expert_backend && ggml_backend_cuda_qwen4exp_supported(target_backend)) {
        mask_on_device = ggml_backend_cuda_fill_causal_mask(target_backend, kq_mask_base, pos0);
    }
#endif
    std::vector<float> mask;
    if (!mask_on_device) {
        mask.resize((size_t) kv_pad * n_tokens, -INFINITY);
        for (int t = 0; t < n_tokens; ++t) {
            const int visible = pos0 + t + 1;
            float * row = mask.data() + (size_t) t * kv_pad;
            std::fill_n(row, visible, 0.0f);
        }
    }
    std::vector<int64_t> idx;
    if (pos_idx) {
        idx.resize((size_t) n_tokens);
        for (int t = 0; t < n_tokens; ++t) idx[(size_t) t] = (int64_t) (pos0 + t);
    }

    const bool use_pinned = stable && (direct || split_cached) && nemochonk_pinned_io_enabled() &&
        cache.io_stage.reserve(target_backend, embed_bytes + mask_bytes + pos_bytes + logits_bytes + top_t_bytes + hidden_bytes + 4096);
    const size_t logits_e_bytes = (!defer_logits && !greedy_only && !want_top_k && logits_expert)
        ? sizeof(float) * (size_t) w.vocab_expert * logit_rows : 0;
    const size_t expert_stage_need = greedy_only
        ? (sizeof(int32_t) + sizeof(float)) * logit_rows + 256
        : (want_top_k ? (sizeof(int32_t) + sizeof(float)) * (size_t) top_k * logit_rows + 256 : logits_e_bytes);
    const bool use_pinned_expert = use_pinned && expert_backend != nullptr &&
        ((greedy_only && best_expert != nullptr) || (want_top_k && top_ids_expert != nullptr) || logits_e_bytes > 0) &&
        cache.io_stage_expert.reserve(expert_backend, expert_stage_need + 4096);
    if (use_pinned) {
        cache.io_stage.reset();
        if (use_pinned_expert) cache.io_stage_expert.reset();
        cache.io_stage.set(target_backend, inp_embed, embed, 0, embed_bytes);
        cache.io_stage.set(target_backend, kq_mask_base, mask.data(), 0, mask_bytes);
        if (pos_idx) cache.io_stage.set(target_backend, pos_idx, idx.data(), 0, pos_bytes);
    } else {
        ggml_backend_tensor_set(inp_embed, embed, 0, embed_bytes);
        if (!mask_on_device) ggml_backend_tensor_set(kq_mask_base, mask.data(), 0, mask_bytes);
        if (pos_idx) ggml_backend_tensor_set(pos_idx, idx.data(), 0, pos_bytes);
    }
    const auto t_profile_upload = std::chrono::steady_clock::now();

    if (w.hot) {
        w.hot->tick(target_backend, w, stable ? 0 : n_tokens);
    }

    // Ephemeral prefill/un-cached graphs are freed right after compute, so keep
    // them out of the backend CUDA/HIP graph cache. Stable cached graphs have
    // immutable tensor layouts and non-zero split/graph UIDs, so skip
    // per-node property re-validation on replay.
    const bool graph_safe = direct || split_cached;
    const ScopedCudaGraphOverrides graph_overrides(
        /*disable_graphs=*/!graph_safe, /*mmvq_max_ncols=*/0,
        /*skip_property_check=*/graph_safe && reuse);
    const bool prev_invariant = ggml_backend_cuda_set_mmvq_batch_invariant(verify);
    ggml_status status = GGML_STATUS_FAILED;
    const void * pinned_logits = nullptr;
    const void * pinned_logits_expert = nullptr;
    const void * pinned_best_t = nullptr;
    const void * pinned_val_t = nullptr;
    const void * pinned_best_e = nullptr;
    const void * pinned_val_e = nullptr;
    const void * pinned_top_id_t = nullptr;
    const void * pinned_top_val_t = nullptr;
    const void * pinned_top_id_e = nullptr;
    const void * pinned_top_val_e = nullptr;
    const void * pinned_hidden = nullptr;
    if (direct && use_pinned) {
        status = ggml_backend_graph_compute_async(target_backend, gf);
        if (status == GGML_STATUS_SUCCESS) {
            if (greedy_only) {
                pinned_best_t = cache.io_stage.get(target_backend, best_target, 0, sizeof(int32_t) * logit_rows);
            } else if (want_top_k) {
                pinned_top_id_t = cache.io_stage.get(target_backend, top_ids_target, 0, sizeof(int32_t) * (size_t) top_k * logit_rows);
                pinned_top_val_t = cache.io_stage.get(target_backend, top_vals_target, 0, sizeof(float) * (size_t) top_k * logit_rows);
            } else if (!defer_logits) {
                pinned_logits = cache.io_stage.get(target_backend, logits, 0, logits_bytes);
            }
            if (want_hidden) pinned_hidden = cache.io_stage.get(target_backend, x, 0, hidden_bytes);
        }
        ggml_backend_synchronize(target_backend);
    } else if (split_cached && use_pinned) {
        status = ggml_backend_sched_graph_compute_async(se->sched, gf);
        if (status == GGML_STATUS_SUCCESS) {
            if (greedy_only) {
                pinned_best_t = cache.io_stage.get(target_backend, best_target, 0, sizeof(int32_t) * logit_rows);
                if (best_val_target) {
                    pinned_val_t = cache.io_stage.get(target_backend, best_val_target, 0, sizeof(float) * logit_rows);
                }
                if (use_pinned_expert && best_expert && best_val_expert) {
                    pinned_best_e = cache.io_stage_expert.get(expert_backend, best_expert, 0, sizeof(int32_t) * logit_rows);
                    pinned_val_e = cache.io_stage_expert.get(expert_backend, best_val_expert, 0, sizeof(float) * logit_rows);
                }
            } else if (want_top_k) {
                pinned_top_id_t = cache.io_stage.get(target_backend, top_ids_target, 0, sizeof(int32_t) * (size_t) top_k * logit_rows);
                pinned_top_val_t = cache.io_stage.get(target_backend, top_vals_target, 0, sizeof(float) * (size_t) top_k * logit_rows);
                if (use_pinned_expert && top_ids_expert && top_vals_expert) {
                    pinned_top_id_e = cache.io_stage_expert.get(expert_backend, top_ids_expert, 0, sizeof(int32_t) * (size_t) top_k * logit_rows);
                    pinned_top_val_e = cache.io_stage_expert.get(expert_backend, top_vals_expert, 0, sizeof(float) * (size_t) top_k * logit_rows);
                }
            } else {
                if (!defer_logits) pinned_logits = cache.io_stage.get(target_backend, logits, 0, logits_bytes);
                if (use_pinned_expert) {
                    pinned_logits_expert = cache.io_stage_expert.get(expert_backend, logits_expert, 0, logits_e_bytes);
                }
            }
            if (want_hidden) pinned_hidden = cache.io_stage.get(target_backend, x, 0, hidden_bytes);
        }
        ggml_backend_sched_synchronize(se->sched);
    } else if (split_cached) {
        status = ggml_backend_sched_graph_compute_async(se->sched, gf);
        ggml_backend_sched_synchronize(se->sched);
    } else {
        status = direct
            ? ggml_backend_graph_compute(target_backend, gf)
            : ggml_backend_sched_graph_compute(sched, gf);
    }
    ggml_backend_cuda_set_mmvq_batch_invariant(prev_invariant);
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[nemochonk] graph compute failed (status=%d T=%d pos0=%d)\n",
                     (int) status, n_tokens, pos0);
        if (split_cached && se) {
            se->gf = nullptr;
            se->split_cached = false;
        }
        if (!stable) {
            ggml_free(ctx);
            cache.sched_current.erase((const void *) sched);
        }
        set_last_error("nemochonk: graph compute failed");
        return false;
    }
    if (split_cached) {
        // Keep Strix Halo awake at full clocks during host sampling/streaming
        // between consecutive tokens (issued AFTER sched_synchronize, which
        // would otherwise immediately release an earlier hold).
        const int hold_us = nemochonk_idle_hold_us();
        if (hold_us > 0 && expert_backend && ggml_backend_is_cuda(expert_backend)) {
            ggml_backend_cuda_hold(expert_backend, hold_us);
        }
    }
    const auto t_profile_compute = std::chrono::steady_clock::now();

    if (gdn_debug) {
        std::fprintf(stderr, "[get-debug] logits contig=%d shape=%lldx%lld x contig=%d shape=%lldx%lld want_hidden=%d\n", (int) ggml_is_contiguous(logits), (long long)logits->ne[0], (long long)logits->ne[1], (int) ggml_is_contiguous(x), (long long)x->ne[0], (long long)x->ne[1], (int) want_hidden);
    }
    if (greedy_only) {
        std::vector<int32_t> id_t(logit_rows, 0);
        if (pinned_best_t) std::memcpy(id_t.data(), pinned_best_t, sizeof(int32_t) * logit_rows);
        else ggml_backend_tensor_get(best_target, id_t.data(), 0, sizeof(int32_t) * logit_rows);
        if (best_expert && best_val_target && best_val_expert) {
            std::vector<float> val_t(logit_rows, -INFINITY), val_e(logit_rows, -INFINITY);
            std::vector<int32_t> id_e(logit_rows, 0);
            if (pinned_val_t) std::memcpy(val_t.data(), pinned_val_t, sizeof(float) * logit_rows);
            else ggml_backend_tensor_get(best_val_target, val_t.data(), 0, sizeof(float) * logit_rows);
            if (pinned_best_e) std::memcpy(id_e.data(), pinned_best_e, sizeof(int32_t) * logit_rows);
            else ggml_backend_tensor_get(best_expert, id_e.data(), 0, sizeof(int32_t) * logit_rows);
            if (pinned_val_e) std::memcpy(val_e.data(), pinned_val_e, sizeof(float) * logit_rows);
            else ggml_backend_tensor_get(best_val_expert, val_e.data(), 0, sizeof(float) * logit_rows);
            for (size_t r = 0; r < logit_rows; ++r) {
                out_greedy_tok[r] = (val_e[r] > val_t[r]) ? (w.vocab_target + id_e[r]) : id_t[r];
            }
        } else {
            std::memcpy(out_greedy_tok, id_t.data(), sizeof(int32_t) * logit_rows);
        }
        out_logits.clear();
        if (out_logits_tensor) *out_logits_tensor = logits;
        if (out_logits_expert_tensor) *out_logits_expert_tensor = logits_expert;
    } else if (want_top_k) {
        const size_t k_cnt = (size_t) top_k;
        const bool has_exp = (top_ids_expert != nullptr && top_vals_expert != nullptr);
        const size_t stride = has_exp ? 2 * k_cnt : k_cnt;
        out_top_ids->resize(stride * logit_rows);
        out_top_vals->resize(stride * logit_rows);
        std::vector<int32_t> id_t(k_cnt * logit_rows);
        std::vector<float> val_t(k_cnt * logit_rows);
        if (pinned_top_id_t) std::memcpy(id_t.data(), pinned_top_id_t, sizeof(int32_t) * id_t.size());
        else ggml_backend_tensor_get(top_ids_target, id_t.data(), 0, sizeof(int32_t) * id_t.size());
        if (pinned_top_val_t) std::memcpy(val_t.data(), pinned_top_val_t, sizeof(float) * val_t.size());
        else ggml_backend_tensor_get(top_vals_target, val_t.data(), 0, sizeof(float) * val_t.size());
        if (has_exp) {
            std::vector<int32_t> id_e(k_cnt * logit_rows);
            std::vector<float> val_e(k_cnt * logit_rows);
            if (pinned_top_id_e) std::memcpy(id_e.data(), pinned_top_id_e, sizeof(int32_t) * id_e.size());
            else ggml_backend_tensor_get(top_ids_expert, id_e.data(), 0, sizeof(int32_t) * id_e.size());
            if (pinned_top_val_e) std::memcpy(val_e.data(), pinned_top_val_e, sizeof(float) * val_e.size());
            else ggml_backend_tensor_get(top_vals_expert, val_e.data(), 0, sizeof(float) * val_e.size());
            for (size_t r = 0; r < logit_rows; ++r) {
                std::memcpy(out_top_ids->data() + r * stride, id_t.data() + r * k_cnt, sizeof(int32_t) * k_cnt);
                std::memcpy(out_top_vals->data() + r * stride, val_t.data() + r * k_cnt, sizeof(float) * k_cnt);
                for (size_t c = 0; c < k_cnt; ++c) {
                    (*out_top_ids)[r * stride + k_cnt + c] = w.vocab_target + id_e[r * k_cnt + c];
                }
                std::memcpy(out_top_vals->data() + r * stride + k_cnt, val_e.data() + r * k_cnt, sizeof(float) * k_cnt);
            }
        } else {
            std::memcpy(out_top_ids->data(), id_t.data(), sizeof(int32_t) * id_t.size());
            std::memcpy(out_top_vals->data(), val_t.data(), sizeof(float) * val_t.size());
        }
        if (out_logits_tensor) *out_logits_tensor = logits;
        if (out_logits_expert_tensor) *out_logits_expert_tensor = logits_expert;
        out_logits.clear();
    } else if (defer_logits) {
        *out_logits_tensor = logits;
        if (out_logits_expert_tensor) *out_logits_expert_tensor = logits_expert;
        out_logits.clear();
    } else if (logits_expert) {
        out_logits.resize((size_t) w.n_vocab * logit_rows);
        const size_t vt = (size_t) w.vocab_target;
        const size_t ve = (size_t) w.vocab_expert;
        if (logit_rows == 1) {
            if (pinned_logits) {
                std::memcpy(out_logits.data(), pinned_logits, vt * sizeof(float));
            } else {
                ggml_backend_tensor_get(logits, out_logits.data(), 0, vt * sizeof(float));
            }
            if (pinned_logits_expert) {
                std::memcpy(out_logits.data() + vt, pinned_logits_expert, ve * sizeof(float));
            } else {
                ggml_backend_tensor_get(logits_expert, out_logits.data() + vt, 0, ve * sizeof(float));
            }
        } else {
            std::vector<float> tmp_t(vt * logit_rows);
            std::vector<float> tmp_e(ve * logit_rows);
            if (pinned_logits) {
                std::memcpy(tmp_t.data(), pinned_logits, vt * logit_rows * sizeof(float));
            } else {
                ggml_backend_tensor_get(logits, tmp_t.data(), 0, vt * logit_rows * sizeof(float));
            }
            if (pinned_logits_expert) {
                std::memcpy(tmp_e.data(), pinned_logits_expert, ve * logit_rows * sizeof(float));
            } else {
                ggml_backend_tensor_get(logits_expert, tmp_e.data(), 0, ve * logit_rows * sizeof(float));
            }
            for (size_t r = 0; r < logit_rows; ++r) {
                std::memcpy(out_logits.data() + r * (size_t) w.n_vocab,
                            tmp_t.data() + r * vt, vt * sizeof(float));
                std::memcpy(out_logits.data() + r * (size_t) w.n_vocab + vt,
                            tmp_e.data() + r * ve, ve * sizeof(float));
            }
        }
    } else {
        out_logits.resize((size_t) w.n_vocab * logit_rows);
        if (pinned_logits) {
            std::memcpy(out_logits.data(), pinned_logits, logits_bytes);
        } else {
            ggml_backend_tensor_get(logits, out_logits.data(), 0, logits_bytes);
        }
    }
    if (want_hidden) {
        out_hidden.resize((size_t) w.n_embd * (size_t) n_tokens);
        if (pinned_hidden) {
            std::memcpy(out_hidden.data(), pinned_hidden, hidden_bytes);
        } else {
            ggml_backend_tensor_get(x, out_hidden.data(), 0, hidden_bytes);
        }
    }
    const auto t_profile_end = std::chrono::steady_clock::now();

    if (nemochonk_profile_enabled()) {
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr,
            "[nemochonk-profile] T=%d pos0=%d nodes=%d verify=%d reuse=%d build=%.2f alloc=%.2f upload=%.2f "
            "compute=%.2f getlogits=%.2f total=%.2f ms\n",
            n_tokens, pos0, ggml_graph_n_nodes(gf), (int) verify, (int) reuse,
            ms(t_profile0, t_profile_build), ms(t_profile_build, t_profile_alloc),
            ms(t_profile_alloc, t_profile_upload), ms(t_profile_upload, t_profile_compute),
            ms(t_profile_compute, t_profile_end), ms(t_profile0, t_profile_end));
    }

    if (!stable && !direct && !split_cached) {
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

namespace {

int nemochonk_batched_kv_bucket(int kv_len, int dense_cap, int max_ctx_pad) {
    if (kv_len <= dense_cap) {
        int p = ((kv_len + 511) / 512) * 512;
        const int hi = std::min(dense_cap, max_ctx_pad);
        if (p > hi) p = hi;
        if (p < kv_len) p = std::min(max_ctx_pad, ((kv_len + 255) / 256) * 256);
        return p;
    }
    int p = ((kv_len + 1023) / 1024) * 1024;
    if (p > max_ctx_pad) p = max_ctx_pad;
    return p;
}

bool nemochonk_graph_batch_run(ggml_backend_t target_backend,
                               ggml_backend_t expert_backend,
                               ggml_backend_sched_t fallback_sched,
                               const NemoChonkWeights & w,
                               const NemochonkSlotStates & slot_states,
                               NemochonkCache * const * caches,
                               const int * slot_ids,
                               const int * positions,
                               int n_slots,
                               int n_per_slot,
                               const float * embed,
                               bool want_hidden,
                               uint32_t logits_row_mask,
                               bool verify,
                               NemochonkBatchedWorkspace & ws,
                               std::vector<float> & out_logits,
                               std::vector<float> & out_hidden,
                               int32_t * out_greedy_tok,
                               bool * out_alloc_failed) {
    if (out_alloc_failed) *out_alloc_failed = false;
    if (!target_backend || !caches || !slot_ids || !positions || !embed) {
        set_last_error("nemochonk: invalid batched graph arguments");
        return false;
    }
    if (n_slots < 1 || n_slots > slot_states.n_slots || n_per_slot < 1) {
        set_last_error("nemochonk: batched slot count or width out of range");
        return false;
    }
    if (verify && n_per_slot > NEMOCHONK_MTP_MAX_VERIFY) {
        set_last_error("nemochonk: batched verify width exceeds NEMOCHONK_MTP_MAX_VERIFY");
        return false;
    }
    if (n_slots * n_per_slot > 16) {
        set_last_error("nemochonk: batched token count exceeds MMVQ invariant limit (16)");
        return false;
    }
    if ((int) slot_states.state.size() < w.n_layer) {
        set_last_error("nemochonk: slot_states missing layers");
        return false;
    }
    for (int il = 0; il < w.n_layer; ++il) {
        const NemoChonkLayer & L = w.layers[il];
        if (L.attn_kind != NemoChonkAttnKind::Recr) continue;
        if (!L.fused_gdn) {
            set_last_error("nemochonk: batched mode requires fused_gdn on all recurrent layers");
            return false;
        }
        if (!slot_states.state[il] || slot_states.state[il]->ne[3] < slot_states.n_slots) {
            set_last_error("nemochonk: slot_states missing or undersized recurrent state tensor");
            return false;
        }
    }

    const int B = n_slots;
    const int R = n_per_slot;
    const int T = B * R;
    const int dense_cap = w.indexer_top_k > 0 ? w.indexer_top_k : 2048;

    std::vector<int> kv_lens((size_t) B);
    std::vector<int> req_kv_pads((size_t) B);
    for (int s = 0; s < B; ++s) {
        if (!caches[s]) {
            set_last_error("nemochonk: null slot cache in batched call");
            return false;
        }
        const int sid = slot_ids[s];
        if (sid < 0 || sid >= slot_states.n_slots) {
            set_last_error("nemochonk: slot_id out of range");
            return false;
        }
        for (int p = 0; p < s; ++p) {
            if (slot_ids[p] == sid) {
                set_last_error("nemochonk: duplicate slot_id in batched call");
                return false;
            }
            if (caches[p] == caches[s]) {
                set_last_error("nemochonk: duplicate cache pointer in batched call");
                return false;
            }
        }
        if (positions[s] < 0) {
            set_last_error("nemochonk: negative position in batched call");
            return false;
        }
        const int kv_len = positions[s] + R;
        if (kv_len > caches[s]->max_ctx) {
            set_last_error("nemochonk: context overflow in batched call");
            return false;
        }
        const int req_pad = nemochonk_batched_kv_bucket(kv_len, dense_cap, caches[s]->max_ctx_pad);
        if (req_pad < kv_len || req_pad > caches[s]->max_ctx_pad) {
            set_last_error("nemochonk: padded context overflow in batched call");
            return false;
        }
        if (verify) {
            if (!caches[s]->verify_rollback_ok) {
                set_last_error("nemochonk: verify rollback workspace unavailable for batched slot");
                return false;
            }
            for (int il = 0; il < w.n_layer; ++il) {
                if (w.layers[il].attn_kind != NemoChonkAttnKind::Recr) continue;
                if (il >= (int) caches[s]->spec_log.size() || !caches[s]->spec_log[il] ||
                    il >= (int) caches[s]->spec_conv.size() || !caches[s]->spec_conv[il]) {
                    set_last_error("nemochonk: missing verify rollback tensors for batched slot");
                    return false;
                }
            }
        }
        kv_lens[(size_t) s] = kv_len;
        req_kv_pads[(size_t) s] = req_pad;
    }

    const uint32_t full_mask = (T < 32) ? (logits_row_mask & ((1u << T) - 1u)) : logits_row_mask;
    const bool want_greedy = (out_greedy_tok != nullptr);
    const bool want_full = (full_mask != 0);
    if (!want_greedy && !want_full) {
        set_last_error("nemochonk: batched call requested neither greedy tokens nor full logits");
        return false;
    }
    const bool dual_graphs = nemochonk_dual_graphs_enabled();

    bool reuse = ws.gf != nullptr && (ws.direct || (ws.split_cached && dual_graphs)) &&
                 ws.batch_slots == B && ws.rows_per_slot == R &&
                 ws.verify == verify && ws.want_hidden == want_hidden &&
                 ws.full_logits == want_full && ws.need_greedy == want_greedy &&
                 (int) ws.caches.size() == B && (int) ws.kv_pads.size() == B &&
                 (int) ws.mask_offsets.size() == B;
    if (reuse) {
        for (int s = 0; s < B; ++s) {
            if (ws.caches[(size_t) s] != caches[s] ||
                ws.kv_pads[(size_t) s] < kv_lens[(size_t) s] ||
                ws.kv_pads[(size_t) s] > req_kv_pads[(size_t) s] + 1024 ||
                ws.kv_pads[(size_t) s] > caches[s]->max_ctx_pad ||
                ((ws.kv_pads[(size_t) s] > dense_cap) != (kv_lens[(size_t) s] > dense_cap))) {
                reuse = false;
                break;
            }
        }
    }

    const auto t_p0 = std::chrono::steady_clock::now();
    bool direct = false;
    bool split_cached = false;

    if (!reuse) {
        if (!ws.ctx) {
            ggml_init_params ip{};
            ip.mem_size = ggml_tensor_overhead() * (size_t) kNemochonkGraphNodes +
                          ggml_graph_overhead_custom(kNemochonkGraphNodes, false) + (4u << 20);
            ip.no_alloc = true;
            ws.ctx = ggml_init(ip);
            if (!ws.ctx) {
                set_last_error("nemochonk: batched graph context allocation failed");
                return false;
            }
        } else {
            invalidate_ctx_graphs(ws.ctx, target_backend, expert_backend);
            if (ws.sched) ggml_backend_sched_reset(ws.sched);
            ggml_reset(ws.ctx);
        }
        ws.gf = nullptr;
        ws.direct = false;
        ws.split_cached = false;
        ws.expert_nodes.clear();
        ws.batch_slots = B;
        ws.rows_per_slot = R;
        ws.verify = verify;
        ws.want_hidden = want_hidden;
        ws.full_logits = want_full;
        ws.need_greedy = want_greedy;
        ws.caches.assign(caches, caches + B);
        ws.kv_pads = req_kv_pads;
        ws.mask_offsets.resize((size_t) B);
        size_t mask_cursor = 0;
        for (int s = 0; s < B; ++s) {
            ws.mask_offsets[(size_t) s] = mask_cursor;
            const size_t elems = (size_t) ws.kv_pads[(size_t) s] * (size_t) R;
            mask_cursor += ((elems + 63u) / 64u) * 64u;
        }

        ggml_context * ctx = ws.ctx;
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, kNemochonkGraphNodes, false);

        // Strictly O(1) = 4 graph inputs regardless of concurrency B.
        ggml_tensor * in_embed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, T);
        ggml_set_name(in_embed, "b_in_embed");
        ggml_set_input(in_embed);
        ggml_tensor * in_mask_all = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) std::max<size_t>(1, mask_cursor));
        ggml_set_name(in_mask_all, "b_in_mask_all");
        ggml_set_input(in_mask_all);
        ggml_tensor * in_pos_all = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, (int64_t) T);
        ggml_set_name(in_pos_all, "b_in_pos_all");
        ggml_set_input(in_pos_all);
        ggml_tensor * in_slot_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) B);
        ggml_set_name(in_slot_ids, "b_in_slot_ids");
        ggml_set_input(in_slot_ids);

        Builder b(ctx, gf, w, *caches[0], positions[0], T, ws.kv_pads[0]);
        b.strix = ggml_backend_cuda_qwen4exp_supported(target_backend);
        b.kq_mask_base = in_mask_all;
        b.batch_caches = caches;
        b.batch_kv_pads = ws.kv_pads.data();
        b.batch_mask_offsets = ws.mask_offsets.data();
        b.batch_slot_states = &slot_states;
        b.batch_pos_all = in_pos_all;
        b.batch_slot_ids = in_slot_ids;
        b.batch_slots = B;
        b.verify = verify;

        ggml_tensor * x = b.build_trunk(in_embed);
        if (!x) {
            free_nemochonk_batched_workspace(ws, target_backend, expert_backend);
            set_last_error("nemochonk: batched trunk graph build failed");
            return false;
        }
        std::vector<ggml_tensor *> expert_nodes = b.expert_nodes;
        if (want_hidden) {
            ggml_set_name(x, "b_hidden");
            ggml_set_output(x);
        }

        ggml_tensor * logits = nullptr;
        ggml_tensor * logits_expert = nullptr;
        ggml_tensor * best_target = nullptr;
        ggml_tensor * best_val_target = nullptr;
        ggml_tensor * best_expert = nullptr;
        ggml_tensor * best_val_expert = nullptr;

        const bool lmhead_tp = (w.output_target != nullptr && w.output_expert != nullptr && expert_backend != nullptr);
        if (lmhead_tp) {
            ggml_build_forward_expand(gf, x);
            logits_expert = ggml_mul_mat(ctx, w.output_expert, x);
            expert_nodes.push_back(logits_expert);
            if (want_full) {
                ggml_set_output(logits_expert);
                ggml_build_forward_expand(gf, logits_expert);
            }
            if (want_greedy) {
                ggml_set_output(logits_expert);
                best_expert = ggml_argmax(ctx, logits_expert);
                ggml_set_output(best_expert);
                expert_nodes.push_back(best_expert);
                ggml_tensor * le_col = (T > 1)
                    ? ggml_reshape_3d(ctx, logits_expert, 1, w.vocab_expert, T)
                    : ggml_reshape_2d(ctx, logits_expert, 1, w.vocab_expert);
                ggml_tensor * be_idx = (T > 1)
                    ? ggml_reshape_2d(ctx, best_expert, 1, T)
                    : best_expert;
                best_val_expert = ggml_get_rows(ctx, le_col, be_idx);
                ggml_set_output(best_val_expert);
                expert_nodes.push_back(best_val_expert);
                ggml_build_forward_expand(gf, best_expert);
                ggml_build_forward_expand(gf, best_val_expert);
            }

            logits = ggml_mul_mat(ctx, w.output_target, x);
            if (want_full) {
                ggml_set_output(logits);
                ggml_build_forward_expand(gf, logits);
            }
            if (want_greedy) {
                best_target = ggml_argmax(ctx, logits);
                ggml_set_output(best_target);
                ggml_tensor * lt_col = (T > 1)
                    ? ggml_reshape_3d(ctx, logits, 1, w.vocab_target, T)
                    : ggml_reshape_2d(ctx, logits, 1, w.vocab_target);
                ggml_tensor * bt_idx = (T > 1)
                    ? ggml_reshape_2d(ctx, best_target, 1, T)
                    : best_target;
                best_val_target = ggml_get_rows(ctx, lt_col, bt_idx);
                ggml_set_output(best_val_target);
                ggml_build_forward_expand(gf, best_target);
                ggml_build_forward_expand(gf, best_val_target);
            }
        } else {
            logits = ggml_mul_mat(ctx, w.output, x);
            if (want_full) {
                ggml_set_output(logits);
                ggml_build_forward_expand(gf, logits);
            }
            if (want_greedy) {
                best_target = ggml_argmax(ctx, logits);
                ggml_set_output(best_target);
                ggml_build_forward_expand(gf, best_target);
            }
        }

        ws.gf = gf;
        ws.in_embed = in_embed;
        ws.in_mask_all = in_mask_all;
        ws.in_pos_all = in_pos_all;
        ws.in_slot_ids = in_slot_ids;
        ws.out_hidden = x;
        ws.out_logits = logits;
        ws.out_logits_expert = logits_expert;
        ws.out_best = best_target;
        ws.out_best_val = best_val_target;
        ws.out_best_expert = best_expert;
        ws.out_best_val_expert = best_val_expert;
        ws.expert_nodes = std::move(expert_nodes);

        if (ws.expert_nodes.empty() || !expert_backend) {
            if (!ws.gallocr) {
                ws.gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(target_backend));
            }
            if (!ws.gallocr || !ggml_gallocr_alloc_graph((ggml_gallocr_t) ws.gallocr, gf)) {
                free_nemochonk_batched_workspace(ws, target_backend, expert_backend);
                if (out_alloc_failed) *out_alloc_failed = true;
                set_last_error("nemochonk: batched direct graph allocation failed");
                return false;
            }
            gf->uid = ggml_graph_next_uid();
            direct = true;
            ws.direct = true;
            ws.split_cached = false;
        } else if (dual_graphs) {
            if (!ws.split_cpu) ws.split_cpu = ggml_backend_cpu_init();
            if (!ws.sched && ws.split_cpu) {
                ggml_backend_t backends[3] = { target_backend, expert_backend, ws.split_cpu };
                ws.sched = ggml_backend_sched_new(backends, nullptr, 3, kNemochonkGraphNodes,
                                                  /*parallel=*/true, /*op_offload=*/false);
                if (ws.sched) {
                    ggml_backend_sched_set_n_copies(ws.sched, 1);
                    if (env_flag_default_on("NEMOCHONK_DEDICATED_COPIES")) {
                        ggml_backend_sched_set_dedicated_copies(ws.sched, true);
                    }
                    ggml_backend_sched_set_late_cross_input_split(ws.sched, true);
                }
            }
            if (!ws.sched) {
                free_nemochonk_batched_workspace(ws, target_backend, expert_backend);
                if (out_alloc_failed) *out_alloc_failed = true;
                set_last_error("nemochonk: batched split scheduler init failed");
                return false;
            }
            ggml_backend_sched_reset(ws.sched);
            pin_split(ws.sched, gf, target_backend, expert_backend, ws.expert_nodes);
            if (!ggml_backend_sched_alloc_graph(ws.sched, gf)) {
                free_nemochonk_batched_workspace(ws, target_backend, expert_backend);
                if (out_alloc_failed) *out_alloc_failed = true;
                set_last_error("nemochonk: batched split graph allocation failed");
                return false;
            }
            split_cached = true;
            ws.direct = false;
            ws.split_cached = true;
            if (nemochonk_profile_enabled()) {
                std::fprintf(stderr,
                    "[nemochonk-profile] cached batched split graph B=%d R=%d T=%d verify=%d nodes=%d splits=%d\n",
                    B, R, T, (int) verify, ggml_graph_n_nodes(gf), ggml_backend_sched_get_n_splits(ws.sched));
            }
        } else {
            ws.direct = false;
            ws.split_cached = false;
            if (!fallback_sched) {
                free_nemochonk_batched_workspace(ws, target_backend, expert_backend);
                set_last_error("nemochonk: fallback scheduler required when NEMOCHONK_DUAL_GRAPHS=0");
                return false;
            }
            ggml_backend_sched_reset(fallback_sched);
            pin_split(fallback_sched, gf, target_backend, expert_backend, ws.expert_nodes);
            if (!ggml_backend_sched_alloc_graph(fallback_sched, gf)) {
                ggml_backend_sched_replan(fallback_sched);
                ggml_backend_sched_reset(fallback_sched);
                free_nemochonk_batched_workspace(ws, target_backend, expert_backend);
                if (out_alloc_failed) *out_alloc_failed = true;
                set_last_error("nemochonk: batched fallback split graph allocation failed");
                return false;
            }
        }
    } else {
        direct = ws.direct;
        split_cached = ws.split_cached;
    }

    size_t total_mask_floats = 0;
    if (B > 0) {
        const size_t last_elems = (size_t) ws.kv_pads[(size_t) (B - 1)] * (size_t) R;
        total_mask_floats = ws.mask_offsets[(size_t) (B - 1)] + ((last_elems + 63u) / 64u) * 64u;
    }
    if (total_mask_floats == 0) total_mask_floats = 1;
    ws.scratch_mask.assign(total_mask_floats, -INFINITY);
    ws.scratch_pos.resize((size_t) T);
    ws.scratch_slots.resize((size_t) B);
    for (int s = 0; s < B; ++s) {
        ws.scratch_slots[(size_t) s] = (int32_t) slot_ids[s];
        const int kp = ws.kv_pads[(size_t) s];
        float * base = ws.scratch_mask.data() + ws.mask_offsets[(size_t) s];
        for (int r = 0; r < R; ++r) {
            ws.scratch_pos[(size_t) (s * R + r)] = (int64_t) (positions[s] + r);
            const int visible = positions[s] + r + 1;
            float * row = base + (size_t) r * (size_t) kp;
            for (int col = 0; col < visible; ++col) row[col] = 0.0f;
        }
    }

    int n_logit_rows = 0;
    if (want_full) {
        for (int r = 0; r < T; ++r) {
            if ((full_mask & (1u << r)) != 0) ++n_logit_rows;
        }
    }

    const size_t embed_b = sizeof(float) * (size_t) w.n_embd * (size_t) T;
    const size_t mask_b = sizeof(float) * total_mask_floats;
    const size_t pos_b = sizeof(int64_t) * (size_t) T;
    const size_t slots_b = sizeof(int32_t) * (size_t) B;
    const size_t hidden_b = want_hidden ? embed_b : 0;
    const size_t vt = ws.out_logits_expert ? (size_t) w.vocab_target : (size_t) w.n_vocab;
    const size_t ve = ws.out_logits_expert ? (size_t) w.vocab_expert : 0;
    const size_t row_t_b = sizeof(float) * vt;
    const size_t row_e_b = sizeof(float) * ve;
    const size_t logits_t_b = want_full ? row_t_b * (size_t) n_logit_rows : 0;
    const size_t logits_e_b = (want_full && ws.out_logits_expert) ? row_e_b * (size_t) n_logit_rows : 0;
    const size_t greedy_t_bytes = want_greedy
        ? (sizeof(int32_t) + (ws.out_best_val ? sizeof(float) : 0)) * (size_t) T : 0;
    const size_t greedy_e_bytes = (want_greedy && ws.out_best_expert)
        ? (sizeof(int32_t) + sizeof(float)) * (size_t) T : 0;
    const size_t row_pad_b = (size_t) n_logit_rows * 256u;

    const bool use_pinned = (direct || split_cached) && nemochonk_pinned_io_enabled() &&
        ws.io_stage.reserve(target_backend, embed_b + mask_b + pos_b + slots_b +
                            logits_t_b + greedy_t_bytes + hidden_b + row_pad_b + 4096);
    const size_t exp_need = logits_e_b + greedy_e_bytes;
    const bool use_pinned_e = use_pinned && expert_backend != nullptr && exp_need > 0 &&
        ws.io_stage_expert.reserve(expert_backend, exp_need + row_pad_b + 4096);

    if (use_pinned) {
        ws.io_stage.reset();
        if (use_pinned_e) ws.io_stage_expert.reset();
        ws.io_stage.set(target_backend, ws.in_embed, embed, 0, embed_b);
        if (ws.in_mask_all->buffer) {
            ws.io_stage.set(target_backend, ws.in_mask_all, ws.scratch_mask.data(), 0, mask_b);
        }
        if (ws.in_pos_all->buffer) {
            ws.io_stage.set(target_backend, ws.in_pos_all, ws.scratch_pos.data(), 0, pos_b);
        }
        if (ws.in_slot_ids->buffer) {
            ws.io_stage.set(target_backend, ws.in_slot_ids, ws.scratch_slots.data(), 0, slots_b);
        }
    } else {
        ggml_backend_tensor_set(ws.in_embed, embed, 0, embed_b);
        if (ws.in_mask_all->buffer) {
            ggml_backend_tensor_set(ws.in_mask_all, ws.scratch_mask.data(), 0, mask_b);
        }
        if (ws.in_pos_all->buffer) {
            ggml_backend_tensor_set(ws.in_pos_all, ws.scratch_pos.data(), 0, pos_b);
        }
        if (ws.in_slot_ids->buffer) {
            ggml_backend_tensor_set(ws.in_slot_ids, ws.scratch_slots.data(), 0, slots_b);
        }
    }

    const bool cached_run = (direct || split_cached);
    const ScopedCudaGraphOverrides graph_overrides(
        /*disable_graphs=*/!cached_run, /*mmvq_max_ncols=*/0,
        /*skip_property_check=*/cached_run && reuse,
        /*ds4_mix_mmv_max_tokens=*/0, /*mmvq_batch_invariant=*/true,
        /*mmvq_invariant_max_ncols=*/std::max(8, T));

    ggml_status status = GGML_STATUS_FAILED;
    const void * pin_bt = nullptr, * pin_vt = nullptr, * pin_be = nullptr, * pin_ve = nullptr;
    const void * pin_h = nullptr;
    std::vector<const void *> pin_lt_rows;
    std::vector<const void *> pin_le_rows;
    if (want_full && use_pinned) {
        pin_lt_rows.assign((size_t) T, nullptr);
        if (use_pinned_e && ws.out_logits_expert) {
            pin_le_rows.assign((size_t) T, nullptr);
        }
    }
    if (direct && use_pinned) {
        status = ggml_backend_graph_compute_async(target_backend, ws.gf);
        if (status == GGML_STATUS_SUCCESS) {
            if (want_greedy) {
                pin_bt = ws.io_stage.get(target_backend, ws.out_best, 0, sizeof(int32_t) * (size_t) T);
            }
            if (want_full) {
                for (int r = 0; r < T; ++r) {
                    if ((full_mask & (1u << r)) == 0) continue;
                    pin_lt_rows[(size_t) r] = ws.io_stage.get(
                        target_backend, ws.out_logits, (size_t) r * row_t_b, row_t_b);
                }
            }
            if (want_hidden) {
                pin_h = ws.io_stage.get(target_backend, ws.out_hidden, 0, hidden_b);
            }
        }
        ggml_backend_synchronize(target_backend);
    } else if (split_cached && use_pinned) {
        status = ggml_backend_sched_graph_compute_async(ws.sched, ws.gf);
        if (status == GGML_STATUS_SUCCESS) {
            if (want_greedy) {
                pin_bt = ws.io_stage.get(target_backend, ws.out_best, 0, sizeof(int32_t) * (size_t) T);
                if (ws.out_best_val) {
                    pin_vt = ws.io_stage.get(target_backend, ws.out_best_val, 0, sizeof(float) * (size_t) T);
                }
                if (use_pinned_e && ws.out_best_expert && ws.out_best_val_expert) {
                    pin_be = ws.io_stage_expert.get(expert_backend, ws.out_best_expert, 0, sizeof(int32_t) * (size_t) T);
                    pin_ve = ws.io_stage_expert.get(expert_backend, ws.out_best_val_expert, 0, sizeof(float) * (size_t) T);
                }
            }
            if (want_full) {
                for (int r = 0; r < T; ++r) {
                    if ((full_mask & (1u << r)) == 0) continue;
                    pin_lt_rows[(size_t) r] = ws.io_stage.get(
                        target_backend, ws.out_logits, (size_t) r * row_t_b, row_t_b);
                    if (!pin_le_rows.empty()) {
                        pin_le_rows[(size_t) r] = ws.io_stage_expert.get(
                            expert_backend, ws.out_logits_expert, (size_t) r * row_e_b, row_e_b);
                    }
                }
            }
            if (want_hidden) {
                pin_h = ws.io_stage.get(target_backend, ws.out_hidden, 0, hidden_b);
            }
        }
        ggml_backend_sched_synchronize(ws.sched);
    } else if (split_cached) {
        status = ggml_backend_sched_graph_compute_async(ws.sched, ws.gf);
        ggml_backend_sched_synchronize(ws.sched);
    } else if (direct) {
        status = ggml_backend_graph_compute(target_backend, ws.gf);
    } else {
        status = ggml_backend_sched_graph_compute(fallback_sched, ws.gf);
    }

    if (status != GGML_STATUS_SUCCESS) {
        if (!direct && !split_cached && fallback_sched) {
            ggml_backend_sched_replan(fallback_sched);
            ggml_backend_sched_reset(fallback_sched);
        }
        free_nemochonk_batched_workspace(ws, target_backend, expert_backend);
        set_last_error("nemochonk: batched graph compute failed");
        return false;
    }
    if (split_cached) {
        const int hold_us = nemochonk_idle_hold_us();
        if (hold_us > 0 && expert_backend && ggml_backend_is_cuda(expert_backend)) {
            ggml_backend_cuda_hold(expert_backend, hold_us);
        }
    }

    if (want_greedy) {
        std::vector<int32_t> id_t((size_t) T);
        if (pin_bt) std::memcpy(id_t.data(), pin_bt, sizeof(int32_t) * (size_t) T);
        else ggml_backend_tensor_get(ws.out_best, id_t.data(), 0, sizeof(int32_t) * (size_t) T);
        if (ws.out_best_expert && ws.out_best_val && ws.out_best_val_expert) {
            std::vector<float> val_t((size_t) T), val_e((size_t) T);
            std::vector<int32_t> id_e((size_t) T);
            if (pin_vt) std::memcpy(val_t.data(), pin_vt, sizeof(float) * (size_t) T);
            else ggml_backend_tensor_get(ws.out_best_val, val_t.data(), 0, sizeof(float) * (size_t) T);
            if (pin_be) std::memcpy(id_e.data(), pin_be, sizeof(int32_t) * (size_t) T);
            else ggml_backend_tensor_get(ws.out_best_expert, id_e.data(), 0, sizeof(int32_t) * (size_t) T);
            if (pin_ve) std::memcpy(val_e.data(), pin_ve, sizeof(float) * (size_t) T);
            else ggml_backend_tensor_get(ws.out_best_val_expert, val_e.data(), 0, sizeof(float) * (size_t) T);
            for (int r = 0; r < T; ++r) {
                out_greedy_tok[r] = (val_e[(size_t) r] > val_t[(size_t) r])
                    ? (w.vocab_target + id_e[(size_t) r]) : id_t[(size_t) r];
            }
        } else {
            std::memcpy(out_greedy_tok, id_t.data(), sizeof(int32_t) * (size_t) T);
        }
    }
    if (want_full) {
        out_logits.resize((size_t) w.n_vocab * (size_t) n_logit_rows);
        size_t dst_row = 0;
        for (int r = 0; r < T; ++r) {
            if ((full_mask & (1u << r)) == 0) continue;
            float * dst = out_logits.data() + dst_row * (size_t) w.n_vocab;
            const void * pin_lt = !pin_lt_rows.empty() ? pin_lt_rows[(size_t) r] : nullptr;
            if (pin_lt) {
                std::memcpy(dst, pin_lt, row_t_b);
            } else {
                ggml_backend_tensor_get(ws.out_logits, dst, (size_t) r * row_t_b, row_t_b);
            }
            if (ws.out_logits_expert) {
                const void * pin_le = !pin_le_rows.empty() ? pin_le_rows[(size_t) r] : nullptr;
                if (pin_le) {
                    std::memcpy(dst + vt, pin_le, row_e_b);
                } else {
                    ggml_backend_tensor_get(ws.out_logits_expert, dst + vt, (size_t) r * row_e_b, row_e_b);
                }
            }
            ++dst_row;
        }
    } else {
        out_logits.clear();
    }
    if (want_hidden) {
        out_hidden.resize((size_t) w.n_embd * (size_t) T);
        if (pin_h) std::memcpy(out_hidden.data(), pin_h, hidden_b);
        else ggml_backend_tensor_get(ws.out_hidden, out_hidden.data(), 0, hidden_b);
    } else {
        out_hidden.clear();
    }

    if (nemochonk_profile_enabled()) {
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_p0).count();
        std::fprintf(stderr, "[nemochonk-profile] batch B=%d R=%d T=%d verify=%d reuse=%d total=%.2f ms\n",
                     B, R, T, (int) verify, (int) reuse, ms);
    }
    return true;
}

}  // namespace

bool nemochonk_graph_decode_batch(ggml_backend_t target_backend,
                                  ggml_backend_t expert_backend,
                                  ggml_backend_sched_t fallback_sched,
                                  const NemoChonkWeights & w,
                                  const NemochonkSlotStates & slot_states,
                                  NemochonkCache * const * caches,
                                  const int * slot_ids,
                                  const int * positions,
                                  int n_slots,
                                  const float * embed,
                                  bool want_hidden,
                                  uint32_t logits_row_mask,
                                  NemochonkBatchedWorkspace & ws,
                                  std::vector<float> & out_logits,
                                  std::vector<float> & out_hidden,
                                  int32_t * out_greedy_tok,
                                  bool * out_alloc_failed) {
    return nemochonk_graph_batch_run(target_backend, expert_backend, fallback_sched,
                                     w, slot_states, caches, slot_ids, positions,
                                     n_slots, /*n_per_slot=*/1,
                                     embed, want_hidden, logits_row_mask,
                                     /*verify=*/false, ws, out_logits, out_hidden,
                                     out_greedy_tok, out_alloc_failed);
}

bool nemochonk_graph_verify_batch(ggml_backend_t target_backend,
                                  ggml_backend_t expert_backend,
                                  ggml_backend_sched_t fallback_sched,
                                  const NemoChonkWeights & w,
                                  const NemochonkSlotStates & slot_states,
                                  NemochonkCache * const * caches,
                                  const int * slot_ids,
                                  const int * positions,
                                  int n_slots,
                                  int n_per_slot,
                                  const float * embed,
                                  NemochonkBatchedWorkspace & ws,
                                  std::vector<float> & out_hidden,
                                  int32_t * out_greedy_tok,
                                  bool * out_alloc_failed) {
    std::vector<float> unused_logits;
    return nemochonk_graph_batch_run(target_backend, expert_backend, fallback_sched,
                                     w, slot_states, caches, slot_ids, positions,
                                     n_slots, n_per_slot,
                                     embed, /*want_hidden=*/true, /*logits_row_mask=*/0,
                                     /*verify=*/true, ws, unused_logits, out_hidden,
                                     out_greedy_tok, out_alloc_failed);
}

bool nemochonk_mtp_kv_update(ggml_backend_t target_backend,
                             ggml_backend_t expert_backend,
                             ggml_backend_sched_t sched,
                             const NemoChonkWeights & w,
                             NemochonkCache & cache,
                             int pos0, int n_tokens,
                             const float * embed, const float * hidden) {
    if (!w.mtp.present || !cache.mtp_k || n_tokens <= 0) return false;
    if (pos0 < 0 || pos0 + n_tokens > cache.mtp_max_ctx) return false;
    const NemoChonkMtpWeights & M = w.mtp;
    const NemoChonkLayer & L = M.layer;
    const int T = n_tokens;

    // Fast path: small decode/verify catch-up (T <= NEMOCHONK_MTP_MAX_VERIFY)
    // uses a persistent direct single-GPU HIP graph with dynamic pos_idx.
    if (T <= NEMOCHONK_MTP_MAX_VERIFY) {
        NemochonkCache::StableCtx * se = acquire_stable_entry(
            cache, kStableKindMtpKv, T, 0, target_backend, expert_backend);
        if (!se) return false;
        ggml_context * ctx = se->ctx;
        ggml_cgraph * gf = nullptr;
        ggml_tensor * inp_embed = nullptr;
        ggml_tensor * inp_hidden = nullptr;
        ggml_tensor * pos_idx = nullptr;
        const bool reuse = (se->gf != nullptr && se->direct);
        if (!reuse) {
            invalidate_ctx_graphs(ctx, target_backend, expert_backend);
            ggml_reset(ctx);
            se->gf = nullptr;
            se->direct = false;
            gf = ggml_new_graph_custom(ctx, 256, false);

            inp_embed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, T);
            inp_hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, T);
            pos_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, T);
            ggml_set_input(inp_embed);
            ggml_set_input(inp_hidden);
            ggml_set_input(pos_idx);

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
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache.mtp_k, k, pos_idx));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache.mtp_v, v, pos_idx));

            ggml_tensor * k_idx = ggml_mul_mat(ctx, L.indexer_attn_k, cur);
            k_idx = ggml_norm(ctx, k_idx, w.norm_eps);
            k_idx = ggml_mul(ctx, k_idx, L.indexer_k_norm);
            k_idx = ggml_add(ctx, k_idx, L.indexer_k_norm_b);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache.mtp_indexer_k, k_idx, pos_idx));

            if (!se->gallocr) {
                se->gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(target_backend));
            }
            if (!se->gallocr || !ggml_gallocr_alloc_graph((ggml_gallocr_t) se->gallocr, gf)) {
                set_last_error("nemochonk: cached MTP KV graph allocation failed");
                return false;
            }
            gf->uid = ggml_graph_next_uid();
            se->gf = gf;
            se->direct = true;
            se->in_embed = inp_embed;
            se->in_hidden = inp_hidden;
            se->in_pos = pos_idx;
        } else {
            gf = se->gf;
            inp_embed = se->in_embed;
            inp_hidden = se->in_hidden;
            pos_idx = se->in_pos;
        }
        int64_t idxs[NEMOCHONK_MTP_MAX_VERIFY];
        for (int t = 0; t < T; ++t) idxs[t] = (int64_t) (pos0 + t);
        const size_t emb_b = sizeof(float) * (size_t) w.n_embd * (size_t) T;
        const size_t pos_b = sizeof(int64_t) * (size_t) T;
        const bool use_pinned = nemochonk_pinned_io_enabled() &&
            cache.io_stage_kv.reserve(target_backend, 2 * emb_b + pos_b + 1024);
        const ScopedCudaGraphOverrides kv_overrides(
            /*disable_graphs=*/false, /*mmvq_max_ncols=*/0, /*skip_property_check=*/reuse);
        if (use_pinned) {
            cache.io_stage_kv.reset();
            cache.io_stage_kv.set(target_backend, inp_embed, embed, 0, emb_b);
            cache.io_stage_kv.set(target_backend, inp_hidden, hidden, 0, emb_b);
            cache.io_stage_kv.set(target_backend, pos_idx, idxs, 0, pos_b);
            const ggml_status st = ggml_backend_graph_compute_async(target_backend, gf);
            if (st != GGML_STATUS_SUCCESS) {
                set_last_error("nemochonk: cached MTP KV graph compute failed");
                return false;
            }
        } else {
            ggml_backend_tensor_set(inp_embed, embed, 0, emb_b);
            ggml_backend_tensor_set(inp_hidden, hidden, 0, emb_b);
            ggml_backend_tensor_set(pos_idx, idxs, 0, pos_b);
            if (ggml_backend_graph_compute(target_backend, gf) != GGML_STATUS_SUCCESS) {
                set_last_error("nemochonk: cached MTP KV graph compute failed");
                return false;
            }
        }
        return true;
    }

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
                         std::vector<float> * out_logits_opt,
                         int top_k,
                         std::vector<int32_t> * out_top_ids,
                         std::vector<float> * out_top_vals) {
    if (!w.mtp.present || !cache.mtp_k || pos < 0) return false;
    const int kv_len = pos + 1;
    if (kv_len > cache.mtp_max_ctx) return false;
    const int kv_pad = ((kv_len + 255) / 256) * 256;
    if (kv_pad > cache.mtp_max_ctx_pad) return false;
    const NemoChonkMtpWeights & M = w.mtp;
    const NemoChonkLayer & L = M.layer;
    const bool dbg = nemochonk_mtp_debug_enabled();
    const bool want_top = (top_k > 0 && top_k < w.n_vocab && out_top_ids != nullptr && out_top_vals != nullptr);
    const bool use_short = cache.draft_short_active && cache.draft_short_w != nullptr &&
        !dbg && out_logits_opt == nullptr &&
        (!want_top || top_k < (int) cache.draft_short_l2g.size());

    const int draft_kind = want_top
        ? (use_short ? kStableKindMtpDraftTopShort : kStableKindMtpDraftTop)
        : (use_short ? kStableKindMtpDraftShort : kStableKindMtpDraft);
    NemochonkCache::StableCtx * se = acquire_stable_entry(
        cache, draft_kind,
        want_top ? top_k : 1, kv_pad, target_backend, expert_backend);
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
    ggml_tensor * top_ids = nullptr;
    ggml_tensor * top_vals = nullptr;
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
    ggml_tensor * draft_head_w = use_short ? cache.draft_short_w : (M.draft_output ? M.draft_output : w.output);
    logits = ggml_mul_mat(ctx, draft_head_w, normed);
    ggml_set_name(logits, "mtp_logits");
    if (!use_short) ggml_set_output(logits);
    best = ggml_argmax(ctx, logits);
    ggml_tensor * best_f = ggml_cast(ctx, best, GGML_TYPE_F32);
    out_pack = ggml_concat(ctx, normed, best_f, 0);
    ggml_set_name(out_pack, "mtp_pack");
    ggml_set_output(out_pack);
    ggml_build_forward_expand(gf, out_pack);
    if (want_top) {
        top_ids = ggml_top_k(ctx, logits, top_k);
        top_vals = ggml_get_rows(ctx, ggml_reshape_3d(ctx, logits, 1, logits->ne[0], 1), top_ids);
        ggml_set_output(top_ids);
        ggml_set_output(top_vals);
        ggml_build_forward_expand(gf, top_ids);
        ggml_build_forward_expand(gf, top_vals);
    }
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
    se->out_top_ids = top_ids;
    se->out_top_vals = top_vals;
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
        top_ids = se->out_top_ids;
        top_vals = se->out_top_vals;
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
            gf->uid = ggml_graph_next_uid();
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
    const auto t_draft0 = std::chrono::steady_clock::now();
    std::vector<float> all_in((size_t) 2 * w.n_embd + kv_pad, 0.0f);
    std::memcpy(all_in.data(), embed, sizeof(float) * (size_t) w.n_embd);
    std::memcpy(all_in.data() + w.n_embd, hidden, sizeof(float) * (size_t) w.n_embd);
    float * m = all_in.data() + (size_t) 2 * w.n_embd;
    for (int col = 0; col < kv_pad; ++col) m[(size_t) col] = col < kv_len ? 0.0f : -INFINITY;
    const int64_t pidx = (int64_t) pos;
    const size_t in_bytes = sizeof(float) * all_in.size();
    const size_t pack_bytes = sizeof(float) * (size_t) (w.n_embd + 1);
    const size_t logits_bytes = out_logits_opt ? sizeof(float) * (size_t) w.n_vocab : 0;
    const size_t top_id_bytes = want_top ? sizeof(int32_t) * (size_t) top_k : 0;
    const size_t top_val_bytes = want_top ? sizeof(float) * (size_t) top_k : 0;
    const bool use_pinned = direct && !dbg && nemochonk_pinned_io_enabled() &&
        cache.io_stage.reserve(target_backend, in_bytes + sizeof(pidx) + pack_bytes + logits_bytes + top_id_bytes + top_val_bytes + 4096);
    std::vector<float> pack((size_t) w.n_embd + 1);
    const void * pinned_logits = nullptr;
    const void * pinned_top_ids = nullptr;
    const void * pinned_top_vals = nullptr;
    {
        const ScopedCudaGraphOverrides draft_overrides(
            /*disable_graphs=*/!direct, /*mmvq_max_ncols=*/0, /*skip_property_check=*/direct && reuse);
        if (use_pinned) {
            cache.io_stage.reset();
            cache.io_stage.set(target_backend, in_all, all_in.data(), 0, in_bytes);
            cache.io_stage.set(target_backend, pos_idx, &pidx, 0, sizeof(pidx));
            const ggml_status st = ggml_backend_graph_compute_async(target_backend, gf);
            const void * pinned_pack = (st == GGML_STATUS_SUCCESS)
                ? cache.io_stage.get(target_backend, out_pack, 0, pack_bytes) : nullptr;
            if (st == GGML_STATUS_SUCCESS && out_logits_opt) {
                pinned_logits = cache.io_stage.get(target_backend, logits, 0, logits_bytes);
            }
            if (st == GGML_STATUS_SUCCESS && want_top) {
                pinned_top_ids = cache.io_stage.get(target_backend, top_ids, 0, top_id_bytes);
                pinned_top_vals = cache.io_stage.get(target_backend, top_vals, 0, top_val_bytes);
            }
            ggml_backend_synchronize(target_backend);
            if (st != GGML_STATUS_SUCCESS) {
                set_last_error("nemochonk: MTP draft graph compute failed");
                return false;
            }
            if (pinned_pack) std::memcpy(pack.data(), pinned_pack, pack_bytes);
            else ggml_backend_tensor_get(out_pack, pack.data(), 0, pack_bytes);
        } else {
            ggml_backend_tensor_set(in_all, all_in.data(), 0, in_bytes);
            ggml_backend_tensor_set(pos_idx, &pidx, 0, sizeof(pidx));
            const ggml_status st = direct
                ? ggml_backend_graph_compute(target_backend, gf)
                : ggml_backend_sched_graph_compute(sched, gf);
            if (st != GGML_STATUS_SUCCESS) {
                set_last_error("nemochonk: MTP draft graph compute failed");
                return false;
            }
            ggml_backend_tensor_get(out_pack, pack.data(), 0, pack_bytes);
        }
    }
    if (nemochonk_profile_enabled()) {
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_draft0).count();
        std::fprintf(stderr, "[nemochonk-profile] mtp_draft pos=%d reuse=%d total=%.2f ms\n",
                     pos, (int) reuse, ms);
    }
    out_hidden.resize((size_t) w.n_embd);
    std::memcpy(out_hidden.data(), pack.data(), sizeof(float) * (size_t) w.n_embd);
    int32_t raw_best = (int32_t) std::llround(pack[(size_t) w.n_embd]);
    if (use_short) {
        if (raw_best < 0 || raw_best >= (int32_t) cache.draft_short_l2g.size()) {
            set_last_error("nemochonk: shortlist draft best id out of range");
            return false;
        }
        out_best = cache.draft_short_l2g[(size_t) raw_best];
    } else {
        out_best = raw_best;
    }
    if (want_top) {
        out_top_ids->resize((size_t) top_k);
        out_top_vals->resize((size_t) top_k);
        if (pinned_top_ids) std::memcpy(out_top_ids->data(), pinned_top_ids, top_id_bytes);
        else ggml_backend_tensor_get(top_ids, out_top_ids->data(), 0, top_id_bytes);
        if (pinned_top_vals) std::memcpy(out_top_vals->data(), pinned_top_vals, top_val_bytes);
        else ggml_backend_tensor_get(top_vals, out_top_vals->data(), 0, top_val_bytes);
        if (use_short) {
            const int32_t map_n = (int32_t) cache.draft_short_l2g.size();
            for (int ti = 0; ti < top_k; ++ti) {
                const int32_t lid = (*out_top_ids)[(size_t) ti];
                if (lid < 0 || lid >= map_n) {
                    set_last_error("nemochonk: shortlist draft top-k id out of range");
                    return false;
                }
                (*out_top_ids)[(size_t) ti] = cache.draft_short_l2g[(size_t) lid];
            }
        }
    }
    if (out_logits_opt) {
        out_logits_opt->resize((size_t) w.n_vocab);
        if (pinned_logits) {
            std::memcpy(out_logits_opt->data(), pinned_logits, logits_bytes);
        } else {
            ggml_backend_tensor_get(logits, out_logits_opt->data(), 0, logits_bytes);
        }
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

bool nemochonk_mtp_draft_chain(ggml_backend_t target_backend,
                               ggml_backend_t expert_backend,
                               const NemoChonkWeights & w,
                               NemochonkCache & cache,
                               int pos, int k,
                               const float * embed, const float * hidden,
                               int32_t * out_tokens) {
    if (!w.mtp.present || !w.mtp.layer.expert_on_target || !w.tok_embd_gpu ||
        !cache.mtp_k || pos < 0 || k <= 0 || k > NEMOCHONK_MTP_MAX_DEPTH || !out_tokens) {
        return false;
    }
    const int last_kv_len = pos + k;
    if (last_kv_len > cache.mtp_max_ctx) return false;
    const int kv_pad = ((last_kv_len + 255) / 256) * 256;
    if (kv_pad > cache.mtp_max_ctx_pad) return false;
    const NemoChonkMtpWeights & M = w.mtp;
    const NemoChonkLayer & L = M.layer;

    const bool use_short = cache.draft_short_active &&
        cache.draft_short_w != nullptr && cache.draft_short_map != nullptr;

    NemochonkCache::StableCtx * se = acquire_stable_entry(
        cache, use_short ? kStableKindMtpChainShort : kStableKindMtpChain,
        k, kv_pad, target_backend, expert_backend);
    if (!se) return false;
    ggml_context * ctx = se->ctx;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * in_all = nullptr;
    ggml_tensor * pos_idxs = nullptr;
    ggml_tensor * out_ids = nullptr;
    const bool reuse = (se->gf != nullptr && se->direct);

    if (!reuse) {
        invalidate_ctx_graphs(ctx, target_backend, expert_backend);
        ggml_reset(ctx);
        se->gf = nullptr;
        se->direct = false;
        gf = ggml_new_graph_custom(ctx, kNemochonkGraphNodes, false);

        in_all = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * (int64_t) w.n_embd + (int64_t) k * kv_pad);
        ggml_set_input(in_all);
        pos_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, k);
        ggml_set_input(pos_idxs);

        const size_t embd_b = (size_t) w.n_embd * sizeof(float);
        ggml_tensor * cur_embed = ggml_view_2d(ctx, in_all, w.n_embd, 1, embd_b, 0);
        ggml_tensor * cur_hidden = ggml_view_2d(ctx, in_all, w.n_embd, 1, embd_b, embd_b);
        ggml_tensor * draft_out_w = use_short
            ? cache.draft_short_w
            : (M.draft_output ? M.draft_output : w.output);

        ggml_tensor * bests[NEMOCHONK_MTP_MAX_DEPTH] = {};
        for (int step = 0; step < k; ++step) {
            Builder b(ctx, gf, w, cache, pos + step, 1, kv_pad);
            b.kq_mask_base = ggml_view_1d(ctx, in_all, kv_pad,
                2 * embd_b + (size_t) step * (size_t) kv_pad * sizeof(float));
            b.pos_idx = ggml_view_1d(ctx, pos_idxs, 1, (size_t) step * sizeof(int64_t));

            ggml_tensor * e = ggml_rms_norm(ctx, cur_embed, w.rms_eps);
            e = ggml_mul(ctx, e, M.enorm);
            ggml_tensor * h = ggml_rms_norm(ctx, cur_hidden, w.rms_eps);
            h = ggml_mul(ctx, h, M.hnorm);
            ggml_tensor * cat = ggml_concat(ctx, e, h, 0);
            ggml_tensor * x = ggml_mul_mat(ctx, M.eh_proj, cat);

            ggml_tensor * cur = ggml_rms_norm(ctx, x, w.rms_eps);
            cur = ggml_mul(ctx, cur, L.attn_norm);
            ggml_tensor * attn = b.build_mqa_buf(cur, L, cache.mtp_k, cache.mtp_v, cache.mtp_indexer_k);
            ggml_tensor * residual = ggml_add(ctx, x, attn);

            ggml_tensor * cur2 = ggml_rms_norm(ctx, residual, w.rms_eps);
            cur2 = ggml_mul(ctx, cur2, L.ffn_norm);
            ggml_tensor * routed = cur2;
            if (L.ffn_pre_exp_norm) {
                routed = ggml_rms_norm(ctx, x, w.rms_eps);
                routed = ggml_mul(ctx, routed, L.ffn_pre_exp_norm);
            }
            ggml_tensor * moe = b.build_moe(cur2, routed, L);
            ggml_tensor * out = ggml_add(ctx, residual, moe);
            ggml_tensor * normed = ggml_rms_norm(ctx, out, w.rms_eps);
            normed = ggml_mul(ctx, normed, M.shared_head_norm);

            ggml_tensor * logits = ggml_mul_mat(ctx, draft_out_w, normed);
            ggml_tensor * best_step = ggml_argmax(ctx, logits);
            if (use_short) {
                best_step = ggml_reshape_1d(ctx, ggml_get_rows(ctx, cache.draft_short_map, best_step), 1);
            }
            bests[step] = best_step;
            if (step + 1 < k) {
                cur_embed = ggml_get_rows(ctx, w.tok_embd_gpu, bests[step]);
                cur_hidden = normed;
            }
        }
        out_ids = bests[0];
        for (int step = 1; step < k; ++step) {
            out_ids = ggml_concat(ctx, out_ids, bests[step], 0);
        }
        ggml_set_name(out_ids, "mtp_chain_ids");
        ggml_set_output(out_ids);
        ggml_build_forward_expand(gf, out_ids);

        if (!se->gallocr) {
            se->gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(target_backend));
        }
        if (!se->gallocr || !ggml_gallocr_alloc_graph((ggml_gallocr_t) se->gallocr, gf)) {
            se->gf = nullptr;
            se->direct = false;
            set_last_error("nemochonk: MTP draft chain graph allocation failed");
            return false;
        }
        gf->uid = ggml_graph_next_uid();
        se->gf = gf;
        se->direct = true;
        se->in_all = in_all;
        se->in_pos = pos_idxs;
        se->out_best = out_ids;
    } else {
        gf = se->gf;
        in_all = se->in_all;
        pos_idxs = se->in_pos;
        out_ids = se->out_best;
    }

    const auto t_chain0 = std::chrono::steady_clock::now();
    std::vector<float> all_in((size_t) 2 * w.n_embd + (size_t) k * (size_t) kv_pad, -INFINITY);
    std::memcpy(all_in.data(), embed, sizeof(float) * (size_t) w.n_embd);
    std::memcpy(all_in.data() + w.n_embd, hidden, sizeof(float) * (size_t) w.n_embd);
    int64_t pidxs[NEMOCHONK_MTP_MAX_DEPTH];
    for (int step = 0; step < k; ++step) {
        pidxs[step] = (int64_t) (pos + step);
        float * m = all_in.data() + (size_t) 2 * w.n_embd + (size_t) step * (size_t) kv_pad;
        const int vis = pos + step + 1;
        for (int col = 0; col < vis; ++col) m[col] = 0.0f;
    }
    const size_t in_bytes = sizeof(float) * all_in.size();
    const size_t pos_bytes = sizeof(int64_t) * (size_t) k;
    const size_t out_bytes = sizeof(int32_t) * (size_t) k;
    const bool use_pinned = nemochonk_pinned_io_enabled() &&
        cache.io_stage.reserve(target_backend, in_bytes + pos_bytes + out_bytes + 1024);
    const ScopedCudaGraphOverrides chain_overrides(
        /*disable_graphs=*/false, /*mmvq_max_ncols=*/0, /*skip_property_check=*/reuse);
    if (use_pinned) {
        cache.io_stage.reset();
        cache.io_stage.set(target_backend, in_all, all_in.data(), 0, in_bytes);
        cache.io_stage.set(target_backend, pos_idxs, pidxs, 0, pos_bytes);
        const ggml_status st = ggml_backend_graph_compute_async(target_backend, gf);
        const void * pinned_ids = (st == GGML_STATUS_SUCCESS)
            ? cache.io_stage.get(target_backend, out_ids, 0, out_bytes) : nullptr;
        ggml_backend_synchronize(target_backend);
        if (st != GGML_STATUS_SUCCESS) {
            se->gf = nullptr;
            se->direct = false;
            set_last_error("nemochonk: MTP draft chain graph compute failed");
            return false;
        }
        if (pinned_ids) std::memcpy(out_tokens, pinned_ids, out_bytes);
        else ggml_backend_tensor_get(out_ids, out_tokens, 0, out_bytes);
    } else {
        ggml_backend_tensor_set(in_all, all_in.data(), 0, in_bytes);
        ggml_backend_tensor_set(pos_idxs, pidxs, 0, pos_bytes);
        if (ggml_backend_graph_compute(target_backend, gf) != GGML_STATUS_SUCCESS) {
            se->gf = nullptr;
            se->direct = false;
            set_last_error("nemochonk: MTP draft chain graph compute failed");
            return false;
        }
        ggml_backend_tensor_get(out_ids, out_tokens, 0, out_bytes);
    }
    if (nemochonk_profile_enabled()) {
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_chain0).count();
        std::fprintf(stderr, "[nemochonk-profile] mtp_chain k=%d pos=%d reuse=%d total=%.2f ms (%.2f ms/step)\n",
                     k, pos, (int) reuse, ms, ms / (double) k);
    }
    return true;
}

}  // namespace luce::common

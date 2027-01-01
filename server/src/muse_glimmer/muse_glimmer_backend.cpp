// MuseGlimmerBackend implementation.
//
// Step forward builds a ggml graph per call covering all 52 layers.
// K/V cache is persistent. Hybrid SWA masks per layer. Post-norms,
// attention output gate, final logit scale + tanh softcap.
// Optional DFlash2 speculative decode (fork of the gemma4 loop).

#include "muse_glimmer_backend.h"
#include "pflash/pflash_window.h"
#include "pflash/pflash_drafter.h"
#include "pflash/pflash_chat_turn.h"
#include "pflash/kvflash_drafter_scorer.h"
#include "common/kv/chat_boundaries.h"
#include "common/kvflash_pager.h"
#include "common/kvflash_prefill_reselect.h"
#include "muse_glimmer_batch_engine.h"
#include "common/layer_split_utils.h"
#include "common/paged_attention_config.h"
#include "common/parallel_upload.h"
#include "common/step_graph.h"
#include "common/snapshot_backend.h"
#include "muse_glimmer_dflash_target.h"
#include "common/adaptive_spec_width.h"
#include "common/dflash/dflash2_head.h"
#include "common/ddtree.h"
#include "common/muse_kv_compact_cuda.h"
#include "luce.h"
#include "common/sampler.h"
#include "common/peer_access.h"
#ifdef LUCE_HAVE_DRAFT_TOPK
#include "common/geometric_draft_topk_cuda.h"
#endif
#include "common/geometric_sampler_cuda.h"
#include "common/io_utils.h"
#include "common/cuda_graph_overrides.h"
#include "common/gpu_runtime_compat.h"
#include "common/sampled_verify.h"
#include "placement/skip_park_guard.h"
#include "step_graph.h"

#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace luce::common {

namespace {
constexpr float kPreNormEps  = 1e-5f;  // rms_norm_eps
constexpr float kPostNormEps = 1e-8f;  // post_norm_eps

// When `unfused` is set, an explicit cont copy between the two ops keeps the
// RMS_NORM->MUL chain (and norm+RoPE) from fusing.
ggml_tensor * mg_norm_mul(ggml_context * ctx, ggml_tensor * x,
                          ggml_tensor * w, float eps, bool unfused = false) {
    ggml_tensor * n = ggml_rms_norm(ctx, x, eps);
    return ggml_mul(ctx, unfused ? ggml_cont(ctx, n) : n, w);
}

// Bucketed K/V span for maskless causal attention (same ladder as qwen35):
// the full-attention layers' view length only changes at bucket boundaries, so
// the graph topology stays step-invariant inside a bucket.
inline int muse_causal_kv_bucket(int win_len) {
    if (win_len <= 0) return 256;
    if (win_len <= 2048) return ((win_len + 255) / 256) * 256;
    if (win_len <= 16384) return ((win_len + 1023) / 1024) * 1024;
    return ((win_len + 2047) / 2048) * 2048;
}

// Weight-row stacking (Q||gate, gate|up) is bit-exact on RDNA4, where the
// backend computes each output row independently of the weight's row count
// (ggml_backend_cuda_row_stack_inexact). Other devices keep separate GEMMs.
inline bool use_muse_weight_stack(ggml_backend_t backend) {
    static const int force = [] {
        const char * e = std::getenv("LUCE_MUSE_WEIGHT_STACKS");
        return e ? std::atoi(e) : -1;
    }();
    if (force >= 0) return force != 0;
    return ggml_backend_is_cuda(backend);
}

namespace {
std::vector<std::vector<int32_t>> g_muse_tool_openers;

bool is_tool_opener_at_end(const std::vector<int32_t> & toks) {
    for (const auto & seq : g_muse_tool_openers) {
        if (seq.empty() || toks.size() < seq.size()) continue;
        if (std::equal(seq.begin(), seq.end(), toks.end() - (ptrdiff_t)seq.size()))
            return true;
    }
    return false;
}
}  // namespace

int muse_degenerate_repeat_guard() {
    static const int guard = [] {
        if (const char * s = std::getenv("LUCE_DEGENERATE_RUN_TOKENS")) {
            const int v = std::atoi(s);
            if (v >= 0) return v;
        }
        const char * floor = std::getenv("LUCE_MIN_TOKENS");
        return (floor && std::atoi(floor) > 0) ? 32 : 0;
    }();
    return guard;
}

struct MuseLoopGuard {
    int repeat_guard = muse_degenerate_repeat_guard();
    int repeat_tok = -1;
    int repeat_run = 0;
    bool in_tool_call = false;

    bool observe(int32_t tok, const std::vector<int32_t> & out_tokens,
                 ThinkingBudget & budget, int pos, const char * tag,
                 bool * closed_thinking = nullptr) {
        if (closed_thinking) *closed_thinking = false;
        if (!in_tool_call && is_tool_opener_at_end(out_tokens)) {
            in_tool_call = true;
            budget.disarm();
            std::fprintf(stderr, "[muse-glimmer] tool call started; budget loop guard disarmed\n");
        }
        if (repeat_guard > 0 && !in_tool_call) {
            if (tok == repeat_tok) ++repeat_run;
            else { repeat_tok = tok; repeat_run = 1; }
            if (repeat_run >= repeat_guard) {
                if (!budget.settled()) {
                    std::fprintf(stderr, "[degenerate-decode] token %d repeated %d times - closing thinking\n",
                                 tok, repeat_run);
                    budget.request_loop_close();
                    if (closed_thinking) *closed_thinking = true;
                } else {
                    std::fprintf(stderr, "[degenerate-decode] token %d repeated %d times - breaking %s at committed=%d\n",
                                 tok, repeat_run, tag, pos);
                    return true;
                }
            }
        }
        return false;
    }
};

int32_t sample_host_logits(const std::vector<float> & logits, int vocab,
                           const SamplerCfg & cfg, const std::vector<int32_t> & hist,
                           std::mt19937_64 & rng) {
    if (cfg.needs_logit_processing()) {
        return sample_logits(logits.data(), vocab, cfg, hist, rng);
    }
    return (int32_t)(std::max_element(logits.begin(), logits.begin() + vocab) - logits.begin());
}

void transfer_feat_ring(PinnedTransfer::Scope & xfer, ggml_tensor * ring,
                        int feat_cap, void * linear_data, int end_pos, int rows, bool d2h) {
    const size_t row_bytes = ring->nb[1];
    const int start_pos = end_pos - rows;
    int done = 0;
    while (done < rows) {
        const int ring_slot = (start_pos + done) % feat_cap;
        const int seg = std::min(rows - done, feat_cap - ring_slot);
        uint8_t * lin = static_cast<uint8_t *>(linear_data) + (size_t)done * row_bytes;
        if (d2h) xfer.d2h(ring, (size_t)ring_slot * row_bytes, lin, (size_t)seg * row_bytes);
        else     xfer.h2d(ring, (size_t)ring_slot * row_bytes, lin, (size_t)seg * row_bytes);
        done += seg;
    }
}

}  // namespace

void set_muse_glimmer_tool_openers(const std::vector<std::vector<int32_t>> & seqs) {
    g_muse_tool_openers = seqs;
}

MuseQkvProj mg_project_qkv_gate(
        ggml_context * ctx, ggml_backend_t backend, const MuseGlimmerWeights & w,
        const MuseGlimmerLayer & L, ggml_tensor * cur, ggml_tensor * positions,
        int n_tokens, bool use_stacks, bool use_4way_qkv, bool norm_unfused) {
    const int D = w.head_dim, H = w.n_head, Hk = w.n_head_kv;
    const int64_t q_dim = (int64_t)H * D, kv_dim = (int64_t)Hk * D;
    ggml_tensor * normed = mg_norm_mul(ctx, cur, L.attn_norm, kPreNormEps, norm_unfused);
    MuseQkvProj p;
    const bool use_4way = use_stacks && use_4way_qkv && L.wq_gate_kv &&
        ggml_backend_cuda_row_stack_inexact(backend, L.wq_gate_kv, q_dim, n_tokens) == nullptr &&
        ggml_backend_cuda_row_stack_inexact(backend, L.wq_gate_kv, kv_dim, n_tokens) == nullptr;
    if (use_4way) {
        ggml_tensor * qgkv = ggml_mul_mat(ctx, L.wq_gate_kv, normed);
        const size_t elt = ggml_element_size(qgkv);
        p.Q    = ggml_view_3d(ctx, qgkv, D, H,  n_tokens, (size_t)D * elt, qgkv->nb[1], 0);
        p.gate = ggml_view_2d(ctx, qgkv, q_dim, n_tokens, qgkv->nb[1], (size_t)q_dim * elt);
        p.K    = ggml_view_3d(ctx, qgkv, D, Hk, n_tokens, (size_t)D * elt, qgkv->nb[1], (size_t)(2 * q_dim) * elt);
        p.V    = ggml_view_3d(ctx, qgkv, D, Hk, n_tokens, (size_t)D * elt, qgkv->nb[1], (size_t)(2 * q_dim + kv_dim) * elt);
    } else {
        if (use_stacks && L.wq_gate &&
            ggml_backend_cuda_row_stack_inexact(backend, L.wq_gate, q_dim, n_tokens) == nullptr) {
            ggml_tensor * qg = ggml_mul_mat(ctx, L.wq_gate, normed);
            const size_t elt = ggml_element_size(qg);
            p.Q    = ggml_view_3d(ctx, qg, D, H, n_tokens, (size_t)D * elt, qg->nb[1], 0);
            p.gate = ggml_view_2d(ctx, qg, q_dim, n_tokens, qg->nb[1], (size_t)q_dim * elt);
        } else {
            p.Q    = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.wq, normed), D, H, n_tokens);
            p.gate = ggml_mul_mat(ctx, L.wqkv_gate, normed);
        }
        if (use_stacks && L.wkv &&
            ggml_backend_cuda_row_stack_inexact(backend, L.wkv, kv_dim, n_tokens) == nullptr) {
            ggml_tensor * kv = ggml_mul_mat(ctx, L.wkv, normed);
            const size_t elt = ggml_element_size(kv);
            p.K = ggml_view_3d(ctx, kv, D, Hk, n_tokens, (size_t)D * elt, kv->nb[1], 0);
            p.V = ggml_view_3d(ctx, kv, D, Hk, n_tokens, (size_t)D * elt, kv->nb[1], (size_t)kv_dim * elt);
        } else {
            p.K = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.wk, normed), D, Hk, n_tokens);
            p.V = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.wv, normed), D, Hk, n_tokens);
        }
    }
    p.Q = mg_norm_mul(ctx, p.Q, L.q_norm, kPreNormEps, norm_unfused);
    p.K = mg_norm_mul(ctx, p.K, L.k_norm, kPreNormEps, norm_unfused);
    if (L.is_swa) {
        p.Q = ggml_rope_ext(ctx, p.Q, positions, nullptr, D, GGML_ROPE_TYPE_NORMAL, 0,
                            w.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        p.K = ggml_rope_ext(ctx, p.K, positions, nullptr, D, GGML_ROPE_TYPE_NORMAL, 0,
                            w.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    }
    return p;
}

ggml_tensor * mg_finish_attn_and_ffn(
        ggml_context * ctx, ggml_backend_t backend, const MuseGlimmerWeights & w,
        const MuseGlimmerLayer & L, ggml_tensor * cur, ggml_tensor * attn_2d,
        ggml_tensor * gate, int n_tokens, bool use_stacks, bool norm_unfused) {
    gate = ggml_sigmoid(ctx, gate);
    attn_2d = ggml_mul_inplace(ctx, attn_2d, gate);
    ggml_tensor * post = mg_norm_mul(ctx, ggml_mul_mat(ctx, L.wo, attn_2d), L.attn_post_norm, kPostNormEps, norm_unfused);
    ggml_tensor * ffn_inp = ggml_add(ctx, post, cur);
    ggml_tensor * ffn_in = mg_norm_mul(ctx, ffn_inp, L.ffn_norm, kPreNormEps, norm_unfused);
    ggml_tensor * ffn_act = nullptr;
    if (use_stacks && L.ffn_gate_up &&
        ggml_backend_cuda_row_stack_inexact(backend, L.ffn_gate_up, (int64_t)w.n_ff, n_tokens) == nullptr) {
        const int64_t n_ff = (int64_t)L.ffn_gate->ne[1];
        ggml_tensor * gu = ggml_mul_mat(ctx, L.ffn_gate_up, ffn_in);
        ggml_tensor * gate_v = ggml_view_2d(ctx, gu, n_ff, n_tokens, gu->nb[1], 0);
        ggml_tensor * up_v   = ggml_view_2d(ctx, gu, n_ff, n_tokens, gu->nb[1], (size_t)n_ff * ggml_element_size(gu));
        ffn_act = ggml_swiglu_split(ctx, gate_v, up_v);
    } else {
        ffn_act = ggml_glu_split(ctx, ggml_mul_mat(ctx, L.ffn_gate, ffn_in),
                                 ggml_mul_mat(ctx, L.ffn_up, ffn_in), GGML_GLU_OP_SWIGLU);
    }
    ggml_tensor * ffn_post = mg_norm_mul(ctx, ggml_mul_mat(ctx, L.ffn_down, ffn_act), L.ffn_post_norm, kPostNormEps, norm_unfused);
    return ggml_add(ctx, ffn_inp, ffn_post);
}

void mg_build_lm_head(
        ggml_context * ctx, ggml_cgraph * gf, const MuseGlimmerWeights & w,
        ggml_tensor * hidden_in, bool norm_unfused, bool argmax_only,
        ggml_tensor *& logits_out, ggml_tensor *& argmax_out) {
    ggml_tensor * normed_out = mg_norm_mul(ctx, hidden_in, w.out_norm, kPreNormEps, norm_unfused);
    ggml_tensor * logits = ggml_mul_mat(ctx, w.output, normed_out);
    if (!argmax_only) {
        if (w.softcap > 0.0f) {
            logits = ggml_scale(ctx, logits, w.logit_scale / w.softcap);
            logits = ggml_tanh(ctx, logits);
            logits = ggml_scale(ctx, logits, w.softcap);
        } else if (w.logit_scale != 1.0f) {
            logits = ggml_scale(ctx, logits, w.logit_scale);
        }
        ggml_set_output(logits);
    }
    ggml_set_name(logits, "logits");
    logits_out = logits;
    if (argmax_only) {
        ggml_tensor * argmax_t = ggml_argmax(ctx, logits);
        ggml_set_name(argmax_t, "argmax_logits");
        ggml_set_output(argmax_t);
        argmax_out = argmax_t;
        ggml_build_forward_expand(gf, argmax_t);
    } else {
        ggml_build_forward_expand(gf, logits);
    }
}

void mg_append_feature_capture(
        ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * target_feat,
        int64_t total_feat_rows, int n_cap, int feat_slot,
        ggml_tensor * src_2d, ggml_tensor * feat_idxs, int hidden) {
    const size_t felt = ggml_element_size(target_feat);
    ggml_tensor * feat_rows_k = ggml_view_2d(
        ctx, target_feat, hidden,
        (int64_t)n_cap * total_feat_rows - feat_slot,
        (size_t)hidden * felt,
        (size_t)feat_slot * (size_t)hidden * felt);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, feat_rows_k, src_2d, feat_idxs));
}

int32_t mg_sample_or_argmax_row(
        ggml_backend_t backend, ggml_tensor * logits_t, int row, int vocab,
        const SamplerCfg & cfg, const std::vector<int32_t> & hist,
        std::mt19937_64 & rng, std::vector<float> & host_row) {
    if (!logits_t || row < 0 || row >= (int)logits_t->ne[1]) return -1;
#ifdef LUCE_HAVE_GPU_SAMPLER
    if (gpu_sampler_enabled() && !cfg.constraint && logits_t->data && ggml_backend_is_cuda(backend)) {
        const float * d_row = static_cast<const float *>(logits_t->data) + (size_t)row * (size_t)vocab;
        std::vector<int32_t> pen_hist;
        const bool has_pen = cfg.rep_pen > 1.0f || cfg.freq_pen != 0.0f || cfg.pres_pen != 0.0f;
        if (has_pen && !hist.empty() && cfg.rep_window > 0) {
            const size_t win = std::min<size_t>(hist.size(), (size_t)cfg.rep_window);
            pen_hist.assign(hist.end() - (ptrdiff_t)win, hist.end());
        }
        double r_u = 0.0;
        if (cfg.temp > 0.0f) {
            std::uniform_real_distribution<double> u(0.0, 1.0);
            r_u = u(rng);
        }
        void * stream = ggml_backend_cuda_enter_stream(backend);
        const int tok = geometric_sample_device_logits_cuda(d_row, vocab, cfg, pen_hist, r_u, stream);
        if (tok >= 0) return tok;
    }
#endif
    (void)backend;
    host_row.resize((size_t)vocab);
    const size_t row_bytes = sizeof(float) * (size_t)vocab;
    ggml_backend_tensor_get(logits_t, host_row.data(), (size_t)row * row_bytes, row_bytes);
    return sample_host_logits(host_row, vocab, cfg, hist, rng);
}

// ── Persistent step graph cache ────────────────────────────────────────

enum class MuseStepOutputMode : int {
    None       = 0,
    LastLogits = 1,
    AllLogits  = 2,
    AllArgmax  = 3,
};

struct MuseGlimmerBackend::MuseStepGraph {
    ggml_backend_t backend = nullptr;
    int n_tokens = 0;
    int full_view_len = 0;
    int swa_view_len = 0;
    bool capture = false;
    MuseStepOutputMode out_mode = MuseStepOutputMode::None;
    bool maskless_causal = false;
    bool swa_maskless = false;
    bool tree_mode = false;
    bool use_stacks = false;
    bool use_4way_qkv = false;

    std::vector<uint8_t> arena;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;

    ggml_tensor * inp = nullptr;
    ggml_tensor * positions = nullptr;
    ggml_tensor * kv_idxs = nullptr;
    ggml_tensor * kv_idxs_swa = nullptr;
    ggml_tensor * mask_full = nullptr;
    ggml_tensor * mask_swa = nullptr;
    ggml_tensor * causal_kv_start = nullptr;
    std::vector<ggml_tensor *> feat_idxs;

    ggml_tensor * logits = nullptr;
    ggml_tensor * argmax_t = nullptr;
    ggml_tensor * hidden_out = nullptr;
    std::vector<ggml_tensor *> remote_cap_outs;
    std::vector<int> remote_cap_slots;
    std::vector<ggml_tensor *> remote_cap_ins;
    std::vector<int> remote_cap_in_slots;

    std::vector<void *> saved_ptrs;
    std::vector<ggml_tensor *> owned_tensors;

    ~MuseStepGraph() {
        retire_cuda_graph_arena(backend, ctx, arena);
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
    }

    bool matches(int n, int fv, int sv, bool cap, MuseStepOutputMode om,
                 bool mc, bool sm, bool tm, bool stacks, bool qkv4) const {
        return n_tokens == n && full_view_len == fv && swa_view_len == sv &&
               capture == cap && out_mode == om && maskless_causal == mc &&
               swa_maskless == sm && tree_mode == tm &&
               use_stacks == stacks && use_4way_qkv == qkv4;
    }

    void snapshot_node_ptrs() {
        if (!gf) return;
        const int n = ggml_graph_n_nodes(gf);
        saved_ptrs.resize((size_t)n);
        for (int i = 0; i < n; ++i) {
            saved_ptrs[(size_t)i] = ggml_graph_node(gf, i)->data;
        }
    }

    bool node_ptrs_changed() const {
        if (!gf) return true;
        const int n = ggml_graph_n_nodes(gf);
        if (saved_ptrs.size() != (size_t)n) return true;
        for (int i = 0; i < n; ++i) {
            if (saved_ptrs[(size_t)i] != ggml_graph_node(gf, i)->data) return true;
        }
        return false;
    }
};

struct MuseGlimmerBackend::ShardState {
    int gpu = 0;
    int layer_begin = 0;
    int layer_end = 0;
    ggml_backend_t backend = nullptr;
    bool norm_fuse = false;
    bool maskless_causal = false;
    std::vector<std::unique_ptr<MuseStepGraph>> step_graphs;
    ggml_gallocr_t shared_step_alloc = nullptr;
    const MuseStepGraph * active_step_graph = nullptr;
    PinnedStage step_io_stage;

    void clear_graphs() {
        active_step_graph = nullptr;
        step_graphs.clear();
        if (shared_step_alloc) {
            ggml_gallocr_free(shared_step_alloc);
            shared_step_alloc = nullptr;
        }
        step_io_stage.release();
    }
};

void MuseGlimmerBackend::clear_step_graphs() {
    last_step_graph_ = nullptr;
    for (auto & sh : shards_) {
        if (sh) sh->clear_graphs();
    }
    step_io_stage_.release();
    draft_io_stage_.release();
}

std::vector<MuseGlimmerShardSpec> MuseGlimmerBackend::shard_specs() const {
    std::vector<MuseGlimmerShardSpec> specs;
    specs.reserve(shards_.size());
    for (const auto & sh : shards_) {
        MuseGlimmerShardSpec sp;
        sp.backend = sh->backend;
        sp.layer_begin = sh->layer_begin;
        sp.layer_end = sh->layer_end;
        specs.push_back(sp);
    }
    return specs;
}

// ── Cache management ───────────────────────────────────────────────────

bool create_muse_glimmer_cache(ggml_backend_t backend, const MuseGlimmerWeights & w,
                               int max_ctx, MuseGlimmerCache & out,
                               int min_swa_headroom) {
    std::vector<MuseGlimmerShardSpec> single(1);
    single[0].backend = backend;
    single[0].layer_begin = 0;
    single[0].layer_end = w.n_layer;
    return create_muse_glimmer_cache_sharded(single, w, max_ctx, out, min_swa_headroom);
}

bool create_muse_glimmer_cache_sharded(const std::vector<MuseGlimmerShardSpec> & shards,
                                       const MuseGlimmerWeights & w,
                                       int max_ctx, MuseGlimmerCache & out,
                                       int min_swa_headroom,
                                       int swa_cap_override,
                                       ggml_type type_swa_override,
                                       ggml_type type_global_override) {
    if (shards.empty()) return false;
    const int n_layer = w.n_layer;
    const int D       = w.head_dim;
    const int Hk      = w.n_head_kv;

    ggml_type swa_type = type_swa_override;
    ggml_type global_type = type_global_override;
    if (swa_type == GGML_TYPE_COUNT || global_type == GGML_TYPE_COUNT) {
        // Hybrid KV: keep SWA layers in F16 for high DFlash acceptance while
        // allowing global layers (il%4==3) to use Q8_0 (or whatever w.compute_type is).
        const bool hybrid = std::getenv("LUCE_MUSE_KV_HYBRID")
            ? (std::atoi(std::getenv("LUCE_MUSE_KV_HYBRID")) != 0)
            : (w.compute_type == GGML_TYPE_Q8_0);
        if (swa_type == GGML_TYPE_COUNT) swa_type = hybrid ? GGML_TYPE_F16 : w.compute_type;
        if (global_type == GGML_TYPE_COUNT) global_type = w.compute_type;
    }
    // Keep ring capacity >= swa_window + chunk so large prefill chunks (up to
    // 2048+) never overwrite live sliding-window tokens in-flight.
    const int headroom = std::max(min_swa_headroom, 2048);
    const int swa_cap = (swa_cap_override > 0)
        ? swa_cap_override
        : std::min(max_ctx, std::max(w.swa_window + headroom, 4096));

    out.swa_cap = swa_cap;
    out.type_k_swa = swa_type;
    out.type_k_global = global_type;
    out.k.assign(n_layer, nullptr);
    out.v.assign(n_layer, nullptr);
    out.shard_ctxs.assign(shards.size(), nullptr);
    out.shard_bufs.assign(shards.size(), nullptr);

    for (size_t si = 0; si < shards.size(); ++si) {
        const int sh_layers = shards[si].layer_end - shards[si].layer_begin;
        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * (size_t)(sh_layers * 2 + 4) + 4096;
        ip.no_alloc = true;
        ggml_context * sctx = ggml_init(ip);
        if (!sctx) {
            free_muse_glimmer_cache(out);
            return false;
        }
        out.shard_ctxs[si] = sctx;
        for (int il = shards[si].layer_begin; il < shards[si].layer_end; ++il) {
            const bool is_swa = (il < (int)w.layers.size()) ? w.layers[il].is_swa : (il % 4 != 3);
            const int cap = is_swa ? swa_cap : max_ctx;
            const ggml_type t = is_swa ? swa_type : global_type;
            // Position-major KV cache: each position holds all KV heads contiguously.
            out.k[il] = ggml_new_tensor_2d(sctx, t, D * Hk, cap);
            out.v[il] = ggml_new_tensor_2d(sctx, t, D * Hk, cap);
        }
        out.shard_bufs[si] = alloc_ctx_tensors_with_kfd_retry(sctx, shards[si].backend);
        if (!out.shard_bufs[si]) {
            free_muse_glimmer_cache(out);
            return false;
        }
        ggml_backend_buffer_clear(out.shard_bufs[si], 0);
    }

    out.ctx     = out.shard_ctxs.back();
    out.buf     = out.shard_bufs.back();
    out.cur_pos = 0;
    out.max_ctx = max_ctx;
    out.n_layer = n_layer;
    return true;
}

void free_muse_glimmer_cache(MuseGlimmerCache & c) {
    if (c.feat_buf) { ggml_backend_buffer_free(c.feat_buf); c.feat_buf = nullptr; }
    if (c.feat_ctx) { ggml_free(c.feat_ctx); c.feat_ctx = nullptr; }
    c.target_feat = nullptr;
    c.target_feat_cap = 0;
    for (ggml_backend_buffer_t b : c.shard_bufs) {
        if (b) ggml_backend_buffer_free(b);
    }
    c.shard_bufs.clear();
    c.buf = nullptr;
    for (ggml_context * ctx : c.shard_ctxs) {
        if (ctx) ggml_free(ctx);
    }
    c.shard_ctxs.clear();
    c.ctx = nullptr;
    c.k.clear();
    c.v.clear();
    c.cur_pos = 0;
}

bool create_muse_glimmer_target_feat(ggml_backend_t backend, MuseGlimmerCache & cache,
                                     int n_capture_layers, int hidden_size, int cap,
                                     ggml_type feat_type_override) {
    if (n_capture_layers <= 0 || hidden_size <= 0 || cap <= 0) return false;
    if (cache.feat_buf) { ggml_backend_buffer_free(cache.feat_buf); cache.feat_buf = nullptr; }
    if (cache.feat_ctx) { ggml_free(cache.feat_ctx); cache.feat_ctx = nullptr; }

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 4 + 4096;
    ip.no_alloc = true;
    cache.feat_ctx = ggml_init(ip);
    if (!cache.feat_ctx) return false;

    const int fc_in = n_capture_layers * hidden_size;
    // BF16 cuts feature ring memory and bandwidth in half (545 MB -> 272 MB).
    const ggml_type feat_type = (feat_type_override != GGML_TYPE_COUNT)
        ? feat_type_override
        : (std::getenv("LUCE_MUSE_FEAT_F32") ? GGML_TYPE_F32 : GGML_TYPE_BF16);
    cache.target_feat = ggml_new_tensor_2d(cache.feat_ctx, feat_type, fc_in, cap);
    ggml_set_name(cache.target_feat, "muse_glimmer_target_feat");
    cache.feat_buf = alloc_ctx_tensors_with_kfd_retry(cache.feat_ctx, backend);
    if (!cache.feat_buf) {
        ggml_free(cache.feat_ctx); cache.feat_ctx = nullptr;
        cache.target_feat = nullptr;
        return false;
    }
    cache.target_feat_cap = cap;
    cache.n_capture_layers = n_capture_layers;
    return true;
}

void write_muse_snap_meta(ggml_tensor * meta, int cur_pos, int swa_rows,
                          int feat_rows, bool paged_layout, bool state_only) {
    if (!meta) return;
    const int32_t vals[kMuseSnapMetaElems] = {
        kMuseSnapMetaVersion,
        cur_pos,
        swa_rows,
        feat_rows,
        paged_layout ? 1 : 0,
        state_only ? 1 : 0,
    };
    const ggml_backend_buffer_t mb = meta->view_src ? meta->view_src->buffer : meta->buffer;
    if (mb && ggml_backend_buffer_is_host(mb) && meta->data) {
        std::memcpy(meta->data, vals, sizeof(vals));
    } else {
        ggml_backend_tensor_set(meta, vals, 0, sizeof(vals));
    }
}

void free_muse_glimmer_snapshot(MuseGlimmerSnapshot & s) {
    if (s.buf) { ggml_backend_buffer_free(s.buf); s.buf = nullptr; }
    if (s.ctx) { ggml_free(s.ctx); s.ctx = nullptr; }
    std::vector<ggml_tensor *>().swap(s.k_snap);
    std::vector<ggml_tensor *>().swap(s.v_snap);
    s.feat_snap = nullptr;
    s.meta_snap = nullptr;
    s.swa_rows = 0;
    s.feat_rows = 0;
    s.paged_layout = false;
    s.state_only = false;
    s.has_tokens = false;
    s.generation = 0;
    std::vector<int32_t>().swap(s.tokens);
    std::vector<float>().swap(s.last_logits);
    s.last_tok = -1;
    s.cur_pos = 0;
    s.kvflash_snap = {};
}

bool drop_muse_glimmer_snapshot_kv(MuseGlimmerSnapshot & snap,
                                   const MuseGlimmerWeights & w) {
    if (!snap.ctx || !snap.buf || snap.cur_pos <= 0 || snap.state_only ||
        snap.kvflash_snap.valid() ||
        !snap.meta_snap || (int)snap.k_snap.size() != w.n_layer ||
        (int)snap.v_snap.size() != w.n_layer) {
        return false;
    }
    const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(snap.buf);
    if (!buft || !ggml_backend_buft_is_host(buft)) {
        return false;
    }
    const int n_layer = w.n_layer;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (size_t)(n_layer * 2 + 10) + 4096;
    ip.no_alloc = true;
    ggml_context * new_ctx = ggml_init(ip);
    if (!new_ctx) return false;

    std::vector<ggml_tensor *> new_k((size_t)n_layer, nullptr);
    std::vector<ggml_tensor *> new_v((size_t)n_layer, nullptr);
    for (int il = 0; il < n_layer; ++il) {
        if (!snap.k_snap[il] || !snap.v_snap[il]) {
            ggml_free(new_ctx);
            return false;
        }
        const bool is_swa = (il < (int)w.layers.size()) ? w.layers[il].is_swa : (il % 4 != 3);
        const int64_t rows = is_swa ? snap.k_snap[il]->ne[1] : 1;
        if (snap.paged_layout) {
            new_k[il] = ggml_new_tensor_3d(new_ctx, snap.k_snap[il]->type,
                                           snap.k_snap[il]->ne[0], rows, snap.k_snap[il]->ne[2]);
            new_v[il] = ggml_new_tensor_3d(new_ctx, snap.v_snap[il]->type,
                                           snap.v_snap[il]->ne[0], rows, snap.v_snap[il]->ne[2]);
        } else {
            new_k[il] = ggml_new_tensor_2d(new_ctx, snap.k_snap[il]->type,
                                           snap.k_snap[il]->ne[0], rows);
            new_v[il] = ggml_new_tensor_2d(new_ctx, snap.v_snap[il]->type,
                                           snap.v_snap[il]->ne[0], rows);
        }
        char name[64];
        std::snprintf(name, sizeof(name), "snap_muse_k_%d", il);
        ggml_set_name(new_k[il], name);
        std::snprintf(name, sizeof(name), "snap_muse_v_%d", il);
        ggml_set_name(new_v[il], name);
    }
    ggml_tensor * new_feat = nullptr;
    if (snap.feat_snap) {
        new_feat = ggml_new_tensor_2d(new_ctx, snap.feat_snap->type,
                                      snap.feat_snap->ne[0], snap.feat_snap->ne[1]);
        ggml_set_name(new_feat, "snap_muse_feat");
    }
    ggml_tensor * new_meta = ggml_new_tensor_1d(new_ctx, GGML_TYPE_I32, kMuseSnapMetaElems);
    ggml_set_name(new_meta, "snap_muse_meta");

    ggml_backend_buffer_t new_buf = ggml_backend_alloc_ctx_tensors_from_buft(new_ctx, buft);
    if (!new_buf) {
        ggml_free(new_ctx);
        return false;
    }
    ggml_backend_buffer_clear(new_buf, 0);

    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = (il < (int)w.layers.size()) ? w.layers[il].is_swa : (il % 4 != 3);
        if (!is_swa) continue;
        std::memcpy(new_k[il]->data, snap.k_snap[il]->data, ggml_nbytes(snap.k_snap[il]));
        std::memcpy(new_v[il]->data, snap.v_snap[il]->data, ggml_nbytes(snap.v_snap[il]));
    }
    if (new_feat && snap.feat_snap) {
        std::memcpy(new_feat->data, snap.feat_snap->data, ggml_nbytes(snap.feat_snap));
    }
    write_muse_snap_meta(new_meta, snap.cur_pos, snap.swa_rows, snap.feat_rows,
                         snap.paged_layout, /*state_only=*/true);

    ggml_backend_buffer_free(snap.buf);
    ggml_free(snap.ctx);
    snap.ctx = new_ctx;
    snap.buf = new_buf;
    snap.k_snap = std::move(new_k);
    snap.v_snap = std::move(new_v);
    snap.feat_snap = new_feat;
    snap.meta_snap = new_meta;
    snap.state_only = true;
    return true;
}

static OwnedSnapshot take_muse_glimmer_snapshot(MuseGlimmerSnapshot & snap) {
    if (!snap.ctx || !snap.buf || snap.state_only || snap.kvflash_snap.valid() ||
        !ggml_backend_buffer_is_host(snap.buf)) {
        free_muse_glimmer_snapshot(snap);
        return {};
    }
    OwnedSnapshot out(snap.ctx, snap.buf, snap.cur_pos, snap.last_tok);
    snap.ctx = nullptr;
    snap.buf = nullptr;
    free_muse_glimmer_snapshot(snap);
    return out;
}

// ── Construction / destruction ─────────────────────────────────────────

MuseGlimmerBackend::MuseGlimmerBackend(MuseGlimmerBackendConfig cfg)
    : cfg_(std::move(cfg)) {}

MuseGlimmerBackend::~MuseGlimmerBackend() { shutdown(); }

// ── init ───────────────────────────────────────────────────────────────

bool MuseGlimmerBackend::init() {
    shards_.clear();
    if (cfg_.device.is_layer_split()) {
        const int n_layer = read_muse_glimmer_layer_count(cfg_.model_path);
        if (n_layer <= 0) {
            std::fprintf(stderr, "[muse-glimmer] failed to read layer count from %s\n",
                         cfg_.model_path.c_str());
            return false;
        }
        const auto & gpus = cfg_.device.layer_split_gpus;
        const auto ranges = compute_layer_ranges(
            n_layer, (int)gpus.size(), cfg_.device.layer_split_weights);
        if (ranges.size() != gpus.size()) {
            std::fprintf(stderr, "[muse-glimmer] invalid layer split ranges\n");
            return false;
        }
        enable_layer_split_peer_access(gpus, cfg_.device.peer_access);
        for (size_t si = 0; si < gpus.size(); ++si) {
            auto sh = std::make_unique<ShardState>();
            sh->gpu = gpus[si];
            sh->layer_begin = ranges[si].begin;
            sh->layer_end = ranges[si].end;
            sh->backend = ggml_backend_cuda_init(sh->gpu);
            if (!sh->backend) {
                std::fprintf(stderr, "[muse-glimmer] CUDA/HIP init failed for shard %zu GPU %d\n",
                             si, sh->gpu);
                return false;
            }
            shards_.push_back(std::move(sh));
        }
    } else {
        auto sh = std::make_unique<ShardState>();
        sh->gpu = cfg_.device.gpu;
        sh->layer_begin = 0;
        sh->layer_end = 0;
        sh->backend = ggml_backend_cuda_init(sh->gpu);
        if (!sh->backend) {
            std::fprintf(stderr, "[muse-glimmer] CUDA/HIP init failed for GPU %d\n",
                         sh->gpu);
            return false;
        }
        shards_.push_back(std::move(sh));
    }
    backend_ = shards_.back()->backend;
    snap_backend_ = create_snapshot_backend(backend_);
    if (!snap_backend_) {
        std::fprintf(stderr, "[muse-glimmer] snapshot backend init failed\n");
        return false;
    }

    if (!load_muse_glimmer_model_sharded(cfg_.model_path, shard_specs(), w_)) {
        std::fprintf(stderr, "[muse-glimmer] model load failed: %s\n",
                     luce_last_error());
        return false;
    }
    if (shards_.size() == 1 && shards_[0]->layer_end <= 0) {
        shards_[0]->layer_end = w_.n_layer;
    }
    {
        const ggml_type req_k = cfg_.cache_type_k;
        const ggml_type req_v = cfg_.cache_type_v;
        const bool same = (req_k == GGML_TYPE_COUNT || req_v == GGML_TYPE_COUNT || req_k == req_v);
        const ggml_type requested = req_k != GGML_TYPE_COUNT ? req_k : req_v;
        if (!same) {
            std::fprintf(stderr, "[muse-glimmer] cache-type-k/v must match; using F16\n");
            w_.compute_type = GGML_TYPE_F16;
        } else if (requested == GGML_TYPE_Q8_0) {
            // Hybrid KV (F16 SWA ring + Q8_0 global) preserves DFlash acceptance
            // while cutting global snapshot & bandwidth in half.
            w_.compute_type = GGML_TYPE_Q8_0;
        } else if (requested == GGML_TYPE_F16) {
            w_.compute_type = GGML_TYPE_F16;
        } else if (requested != GGML_TYPE_COUNT) {
            std::fprintf(stderr, "[muse-glimmer] unsupported KV type %s; using F16\n",
                         ggml_type_name(requested));
            w_.compute_type = GGML_TYPE_F16;
        } else {
            w_.compute_type = GGML_TYPE_F16;
        }
    }
    std::printf("[muse-glimmer] loaded %s (%d layers, hidden=%d, vocab=%d, swa=%d, shards=%zu) compute=%s\n",
                cfg_.model_path.c_str(), w_.n_layer, w_.n_embd, w_.n_vocab,
                w_.swa_window, shards_.size(), ggml_type_name(w_.compute_type));

    if (cfg_.paged_attention) {
        for (auto & sh : shards_) {
            ggml_backend_synchronize(sh->backend);
            sh->norm_fuse = ggml_backend_is_cuda(sh->backend);
            if (const char * e = std::getenv("LUCE_MUSE_NORM_FUSE")) {
                sh->norm_fuse = std::atoi(e) != 0;
            }
            sh->maskless_causal = false;
        }
        norm_fuse_ = shards_.back()->norm_fuse;
        maskless_causal_ = false;
        if (cfg_.draft_path && !load_decode_draft()) {
            std::fprintf(stderr, "[muse-glimmer] draft unavailable; AR only\n");
        }
        if (!load_vision()) {
            std::fprintf(stderr, "[muse-glimmer] vision projector load failed\n");
            return false;
        }
        if (!init_paged_cache_and_engine()) {
            std::fprintf(stderr, "[muse-glimmer] paged cache / batch engine init failed\n");
            return false;
        }
        record_frozen_layout();
        std::fflush(stdout);
        return true;
    }

    if (!create_muse_glimmer_cache_sharded(shard_specs(), w_, cfg_.device.max_ctx, cache_,
                                           std::max(cfg_.chunk, 2048))) {
        std::fprintf(stderr, "[muse-glimmer] cache creation failed\n");
        return false;
    }
    for (auto & sh : shards_) {
        ggml_backend_synchronize(sh->backend);  // ensure async weight copies completed
        sh->norm_fuse = ggml_backend_is_cuda(sh->backend);
        if (const char * e = std::getenv("LUCE_MUSE_NORM_FUSE")) {
            sh->norm_fuse = std::atoi(e) != 0;
        }
        sh->maskless_causal = ggml_backend_cuda_qsa_supported(sh->backend) &&
            (w_.head_dim == 128 || w_.head_dim == 256) &&
            (w_.compute_type == GGML_TYPE_F16 || w_.compute_type == GGML_TYPE_Q8_0) &&
            (w_.n_head % w_.n_head_kv == 0);
        if (const char * e = std::getenv("LUCE_MUSE_MASKLESS_CAUSAL")) {
            sh->maskless_causal = std::atoi(e) != 0;
        }
        if (shards_.size() > 1) {
            std::printf("[muse-glimmer] shard gpu=%d layers=[%d,%d) norm_fuse=%d maskless_causal=%d\n",
                        sh->gpu, sh->layer_begin, sh->layer_end,
                        (int)sh->norm_fuse, (int)sh->maskless_causal);
        }
    }
    norm_fuse_ = shards_.back()->norm_fuse;
    maskless_causal_ = shards_.back()->maskless_causal;
    std::printf("[muse-glimmer] cache allocated (max_ctx=%d) norm_fuse=%d maskless_causal=%d\n",
                cfg_.device.max_ctx, (int)norm_fuse_, (int)maskless_causal_);

    if (cfg_.draft_path && !load_decode_draft()) {
        std::fprintf(stderr, "[muse-glimmer] draft unavailable; AR only\n");
    }

    if (!load_vision()) {
        std::fprintf(stderr, "[muse-glimmer] vision projector load failed\n");
        return false;
    }

    record_frozen_layout();
    std::fflush(stdout);
    return true;
}

BatchEngine * MuseGlimmerBackend::batch_engine() {
    return batch_engine_.get();
}

void MuseGlimmerBackend::free_paged_target_feat() {
    paged_cache_.slot_mirrors.clear();
    if (paged_cache_.feat_buf) { ggml_backend_buffer_free(paged_cache_.feat_buf); paged_cache_.feat_buf = nullptr; }
    if (paged_cache_.feat_ctx) { ggml_free(paged_cache_.feat_ctx); paged_cache_.feat_ctx = nullptr; }
    paged_cache_.target_feat_all = nullptr;
    paged_cache_.feat_cap = paged_cache_.feat_tree_base = paged_cache_.feat_scratch_row = paged_cache_.n_capture_layers = 0;
    paged_cache_.capture_layer_ids.clear();
}

struct MuseGlimmerBackend::KvFlashChatState {
    Tokenizer target_tok;
    ChatMarkers markers;
    bool markers_ok = false;
    std::unique_ptr<KvFlashCrossTokPFlash2Scorer> scorer;
};

void MuseGlimmerBackend::free_paged_cache() {
    free_paged_target_feat();
    if (paged_cache_.buf) { ggml_backend_buffer_free(paged_cache_.buf); paged_cache_.buf = nullptr; }
    if (paged_cache_.ctx) { ggml_free(paged_cache_.ctx); paged_cache_.ctx = nullptr; }
    paged_cache_.k.clear();
    paged_cache_.v.clear();
    paged_cache_.full_block_table = paged_cache_.swa_block_table = nullptr;
    paged_cache_.kv_seq_lens = paged_cache_.full_kv_seq_lens = nullptr;
    paged_cache_.active = false;
}

bool MuseGlimmerBackend::alloc_paged_target_feat(bool reinstate_mode) {
    free_paged_target_feat();
    if (!dw_.fc || !paged_cache_.active || paged_cache_.n_slots <= 0) return !reinstate_mode || !frozen_.paged_has_spec;
    const int n_capture = reinstate_mode && frozen_.n_capture_layers > 0
        ? frozen_.n_capture_layers : dw_.n_target_layers;
    const int hidden = w_.n_embd, fc_in = n_capture * hidden;
    if (n_capture <= 0 || fc_in <= 0) return false;

    int feat_cap = 0;
    ggml_type feat_type = GGML_TYPE_BF16;
    if (reinstate_mode) {
        feat_cap = frozen_.paged_feat_cap;
        feat_type = frozen_.feat_type;
    } else {
        const int default_cap = paged_cache_.n_slots > LUCE_MAX_CONCURRENCY
            ? 512 : (paged_cache_.n_slots >= 4 ? 2048 : 4096);
        feat_cap = std::min({cfg_.device.max_ctx, default_cap, std::max(cfg_.draft_ctx_max, default_cap)});
        if (const char * s = std::getenv("LUCE_FEAT_RING_CAP"))
            if (const int e = std::atoi(s); e > 0 && e < feat_cap) feat_cap = e;
        feat_cap = std::max(feat_cap, 64);
        feat_type = std::getenv("LUCE_MUSE_FEAT_F32") ? GGML_TYPE_F32 : GGML_TYPE_BF16;
    }
    if (feat_cap <= 0) return false;

    const int n_slots = paged_cache_.n_slots;
    const int feat_tree_base = n_slots * feat_cap;
    const int feat_scratch_row = feat_tree_base + n_slots * paged_cache_.tree_scratch_stride;

    paged_cache_.feat_ctx = ggml_init({ggml_tensor_overhead() * (size_t)(n_slots + 8) + 4096, nullptr, true});
    if (!paged_cache_.feat_ctx) return false;
    paged_cache_.target_feat_all = ggml_new_tensor_2d(paged_cache_.feat_ctx, feat_type, fc_in, feat_scratch_row + 1);
    ggml_set_name(paged_cache_.target_feat_all, "muse_paged_target_feat_all");
    paged_cache_.feat_buf = alloc_ctx_tensors_with_kfd_retry(paged_cache_.feat_ctx, backend_);
    if (!paged_cache_.feat_buf) { free_paged_target_feat(); return false; }

    paged_cache_.feat_cap = feat_cap;
    paged_cache_.feat_tree_base = feat_tree_base;
    paged_cache_.feat_scratch_row = feat_scratch_row;
    paged_cache_.n_capture_layers = n_capture;
    if (reinstate_mode && !frozen_.capture_layer_ids.empty()) {
        paged_cache_.capture_layer_ids = frozen_.capture_layer_ids;
    } else {
        paged_cache_.capture_layer_ids = dw_.capture_layer_ids.empty()
            ? derive_capture_layer_ids(w_.n_layer, n_capture) : dw_.capture_layer_ids;
    }

    paged_cache_.slot_mirrors.resize((size_t)n_slots);
    const size_t row_bytes = paged_cache_.target_feat_all->nb[1];
    for (int s = 0; s < n_slots; ++s) {
        DraftFeatureMirror & m = paged_cache_.slot_mirrors[(size_t)s];
        m = {};
        m.target_feat = ggml_view_2d(paged_cache_.feat_ctx, paged_cache_.target_feat_all,
                                     fc_in, feat_cap, row_bytes, (size_t)s * (size_t)feat_cap * row_bytes);
        m.cap = feat_cap; m.n_target_layers = n_capture; m.hidden_size = hidden;
        m.device = m.target_device = cfg_.device.gpu;
        m.storage_type = feat_type;
    }
    return true;
}

std::vector<PagedKvTensor> MuseGlimmerBackend::build_paged_offload_tensors() const {
    std::vector<PagedKvTensor> offload_tensors;
    if (!paged_cache_.active) return offload_tensors;
    const int n_layer = paged_cache_.n_layer;
    const int Hk = w_.n_head_kv > 0 ? w_.n_head_kv : frozen_.n_head_kv;
    int n_full = 0;
    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = (il < (int)w_.layers.size())
            ? w_.layers[il].is_swa
            : ((il < (int)frozen_.layer_is_swa.size()) ? (frozen_.layer_is_swa[(size_t)il] != 0) : (il % 4 != 3));
        if (!is_swa) ++n_full;
    }
    offload_tensors.reserve((size_t)n_full * 2 * (size_t)Hk);
    // K-first order ([0..L*Hk) K, [L*Hk..2*L*Hk) V) matches KvSlotResidency::configure_k2.
    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = (il < (int)w_.layers.size())
            ? w_.layers[il].is_swa
            : ((il < (int)frozen_.layer_is_swa.size()) ? (frozen_.layer_is_swa[(size_t)il] != 0) : (il % 4 != 3));
        if (is_swa) continue;
        const size_t block_bytes = (size_t)PAGED_BLOCK_SIZE * paged_cache_.k[il]->nb[1];
        for (int h = 0; h < Hk; ++h) {
            offload_tensors.push_back({paged_cache_.k[il], (size_t)h * paged_cache_.k[il]->nb[2], block_bytes});
        }
    }
    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = (il < (int)w_.layers.size())
            ? w_.layers[il].is_swa
            : ((il < (int)frozen_.layer_is_swa.size()) ? (frozen_.layer_is_swa[(size_t)il] != 0) : (il % 4 != 3));
        if (is_swa) continue;
        const size_t block_bytes = (size_t)PAGED_BLOCK_SIZE * paged_cache_.v[il]->nb[1];
        for (int h = 0; h < Hk; ++h) {
            offload_tensors.push_back({paged_cache_.v[il], (size_t)h * paged_cache_.v[il]->nb[2], block_bytes});
        }
    }
    return offload_tensors;
}

bool MuseGlimmerBackend::allocate_paged_cache(bool reinstate_mode) {
    free_paged_cache();
    if (shards_.size() != 1 || w_.head_dim != 128) {
        std::fprintf(stderr, "[muse-glimmer] paged attention requires a single local GPU and head_dim=128\n");
        return false;
    }

    int n_slots = 0, max_ctx = 0, n_layer = 0, D = 0, Hk = 0;
    ggml_type full_type = GGML_TYPE_F16, swa_type = GGML_TYPE_F16;
    bool has_spec = false;
    int tree_stride = 0, swa_ring_blocks = 0, swa_ring_tokens = 0, max_blocks_per_seq = 0;
    int64_t pool_tokens = 0;

    if (reinstate_mode) {
        n_slots = frozen_.paged_n_slots;
        max_ctx = frozen_.max_ctx;
        n_layer = frozen_.n_layer;
        D = frozen_.head_dim;
        Hk = frozen_.n_head_kv;
        full_type = frozen_.paged_type_full;
        swa_type = frozen_.paged_type_swa;
        has_spec = frozen_.paged_has_spec;
        tree_stride = frozen_.paged_tree_scratch_stride;
        swa_ring_blocks = frozen_.paged_swa_ring_blocks;
        swa_ring_tokens = frozen_.paged_swa_ring_tokens;
        max_blocks_per_seq = frozen_.paged_max_blocks_per_seq;
        pool_tokens = frozen_.paged_pool_tokens;
        if (has_spec && (!dw_.fc || draft_backend_ != backend_)) {
            std::fprintf(stderr, "[muse-glimmer] reinstate: draft missing for paged spec decode\n");
            return false;
        }
        if (pool_tokens < PAGED_BLOCK_SIZE) {
            std::fprintf(stderr, "[muse-glimmer] insufficient VRAM for paged KV pool\n");
            set_last_error("insufficient VRAM for paged KV pool");
            return false;
        }
    } else {
        const int max_conc = cfg_.kvflash_halo ? LUCE_HALO_MAX_CONCURRENCY : LUCE_MAX_CONCURRENCY;
        n_slots = std::clamp(cfg_.max_concurrency, 1, max_conc);
        max_ctx = cfg_.device.max_ctx;
        n_layer = w_.n_layer;
        D = w_.head_dim;
        Hk = w_.n_head_kv;
        const bool hybrid = std::getenv("LUCE_MUSE_KV_HYBRID")
            ? (std::atoi(std::getenv("LUCE_MUSE_KV_HYBRID")) != 0)
            : (!(cfg_.kvflash_halo && n_slots > LUCE_MAX_CONCURRENCY) && w_.compute_type == GGML_TYPE_Q8_0);
        full_type = w_.compute_type;
        swa_type = hybrid ? GGML_TYPE_F16 : w_.compute_type;

        int n_full = 0, n_swa = 0;
        for (int il = 0; il < n_layer; ++il) (w_.layers[il].is_swa ? n_swa : n_full)++;

        has_spec = (dw_.fc != nullptr && draft_backend_ == backend_);
        tree_stride = has_spec ? 32 : 0;
        swa_ring_blocks = std::max(256, paged_block_count(w_.swa_window + std::max(cfg_.chunk, 2048)));
        swa_ring_tokens = swa_ring_blocks * PAGED_BLOCK_SIZE;
        max_blocks_per_seq = paged_block_count(max_ctx);
        const int64_t full_bytes_per_tok = (int64_t)n_full * 2 * Hk * ggml_row_size(full_type, D);
        const int64_t swa_bytes_per_tok  = (int64_t)n_swa  * 2 * Hk * ggml_row_size(swa_type, D);
        const int64_t swa_prefix_rows = (int64_t)n_slots * swa_ring_tokens;
        const int64_t swa_total_rows  = swa_prefix_rows + (int64_t)n_slots * tree_stride + PAGED_BLOCK_SIZE;

        int64_t fixed_bytes = swa_total_rows * swa_bytes_per_tok
            + ((int64_t)n_slots * tree_stride + PAGED_BLOCK_SIZE) * full_bytes_per_tok
            + ((int64_t)max_blocks_per_seq * n_slots + (int64_t)swa_ring_blocks * n_slots + n_slots) * 4;
        if (has_spec) {
            const int feat_cap = std::min(max_ctx, n_slots > LUCE_MAX_CONCURRENCY ? 512 : (n_slots >= 4 ? 2048 : 4096));
            const ggml_type ft = std::getenv("LUCE_MUSE_FEAT_F32") ? GGML_TYPE_F32 : GGML_TYPE_BF16;
            fixed_bytes += ((int64_t)n_slots * feat_cap + (int64_t)n_slots * tree_stride + 1)
                           * ggml_row_size(ft, (int64_t)dw_.n_target_layers * w_.n_embd)
                         + (int64_t)n_slots * (24ll << 20);
        }

        // KVFlash 2.0 bounded residency config (existing LUCE_KVFLASH* env knobs only).
        kvflash_tokens_ = 0;
        kvflash_prefill_reselect_ = 0;
        kvflash_recall_blocks_ = 0;
        kvflash_select_unit_ = kKvFlashRecallUnit;
        kvflash_preamble_reserve_ = 0;
        kvflash_drafter_path_.clear();
        const char * kvf_env = std::getenv("LUCE_KVFLASH");
        const bool kvf_requested = kvflash_pool_requested(kvf_env);
        bool scorer_expected = false;
        {
            auto env_i = [](const char * k, int def) {
                const char * v = std::getenv(k);
                return (v && *v) ? std::atoi(v) : def;
            };
            std::string why;
            kvflash_prefill_reselect_ = kvflash_reselect_mode(
                env_i("LUCE_KVFLASH_PREFILL_RESELECT", 0), !kvflash_policy_is_lru(), &why);
            if (!why.empty()) std::fprintf(stderr, "[muse-glimmer][kvflash] %s; reselect off\n", why.c_str());
            kvflash_recall_blocks_ = std::clamp(env_i("LUCE_KVFLASH_RECALL_BLOCKS", 0), 0, 1024);
            kvflash_select_unit_ = std::clamp(env_i("LUCE_KVFLASH_SELECT_UNIT", kKvFlashRecallUnit), 1, 1024);
            if (kvf_requested && kvflash_prefill_reselect_ == 5) {
                kvflash_drafter_path_ = kvflash_find_drafter(cfg_.model_path.c_str());
            }
            if (kvflash_prefill_reselect_ == 5) {
                const char * head_p = std::getenv("PFLASH_SCORING_HEAD_GGUF");
                const char * seg_p = std::getenv("PFLASH_SEGMENT_PROBE_GGUF");
                const char * req_p = std::getenv("PFLASH_REQUEST_PROBE_GGUF");
                const char * rerank_p = std::getenv("PFLASH_SEG_RERANKER_GGUF");
                std::string verr;
                if (kvflash_drafter_path_.empty()) {
                    verr = "drafter GGUF not found";
                } else if (!head_p || !*head_p || !seg_p || !*seg_p ||
                           !req_p || !*req_p || !rerank_p || !*rerank_p) {
                    verr = "missing required PFlash component env vars";
                } else {
                    (void)validate_pflash_component_ggufs(
                        kvflash_drafter_path_, head_p, seg_p, req_p, rerank_p, verr);
                }
                if (!verr.empty()) {
                    std::fprintf(stderr,
                        "[muse-glimmer][kvflash] Mode 5 disabled (%s); using recency residency\n",
                        verr.c_str());
                    kvflash_drafter_path_.clear();
                    kvflash_prefill_reselect_ = 0;
                }
            }
            scorer_expected = !cfg_.kvflash_halo && kvf_requested && kvflash_prefill_reselect_ == 5 &&
                !kvflash_drafter_path_.empty() && kvflash_drafter_gpu() == cfg_.device.gpu;
        }

        size_t free_b = 0, total_b = 0;
        ggml_backend_cuda_get_device_memory(cfg_.device.gpu, &free_b, &total_b);
        const int64_t kvf_scorer_reserve =
            (scorer_expected && cfg_.kv_pool_reserve_bytes == 0) ? (2048ll << 20) : 0;
        const int64_t eff_drafter_reserve = (int64_t)cfg_.kv_pool_reserve_bytes + kvf_scorer_reserve;
        const int64_t reserve_bytes = (2048ll << 20) + eff_drafter_reserve;
        PagedKvAutoBudget budget{(int64_t)free_b, fixed_bytes, reserve_bytes,
                                 std::max<int64_t>(1, full_bytes_per_tok)};
        pool_tokens = cfg_.kv_pool_tokens;
        if (pool_tokens <= 0) {
            pool_tokens = paged_kv_auto_pool_tokens(max_ctx, n_slots, budget);
            if (pool_tokens < PAGED_BLOCK_SIZE) {
                std::fprintf(stderr,
                    "[muse-glimmer] insufficient VRAM for paged KV pool "
                    "(free %.2f GiB - fixed %.2f GiB - reserve %.2f GiB, %.2f KiB/token)\n",
                    (double)free_b / 1073741824.0,
                    (double)fixed_bytes / 1073741824.0,
                    (double)reserve_bytes / 1073741824.0,
                    (double)budget.bytes_per_token / 1024.0);
                set_last_error("insufficient VRAM for paged KV pool");
                return false;
            }
        } else {
            pool_tokens = (pool_tokens / PAGED_BLOCK_SIZE) * PAGED_BLOCK_SIZE;
            if (pool_tokens < PAGED_BLOCK_SIZE) {
                std::fprintf(stderr, "[muse-glimmer] insufficient VRAM for paged KV pool\n");
                set_last_error("insufficient VRAM for paged KV pool");
                return false;
            }
        }

        if (kvf_requested) {
            KvFlashAutoBudget kvf_budget;
            kvf_budget.free_bytes = (int64_t)free_b;
            kvf_budget.reserve_bytes = fixed_bytes + reserve_bytes;
            kvf_budget.bytes_per_token = std::max<int64_t>(1, full_bytes_per_tok) * n_slots;
            if (pool_tokens > 0 && pool_tokens < (int64_t)n_slots * max_ctx) {
                kvf_budget.max_pool_tokens = (int)std::max<int64_t>(
                    1, std::min<int64_t>(max_ctx, (pool_tokens / n_slots / 64) * 64));
            }
            const int req_pool = std::strcmp(kvf_env, "auto") == 0 ? -1 : std::atoi(kvf_env);
            int per_slot = muse_effective_kvflash_pool(max_ctx, req_pool, kvf_budget);
            if (per_slot > 0) {
                const int64_t needed = (int64_t)n_slots * per_slot;
                if (pool_tokens < needed) {
                    const int64_t fit_per_slot = ((pool_tokens / n_slots) / 64) * 64;
                    if (fit_per_slot < 512) {
                        set_last_error("KVFlash pool too small for requested concurrency");
                        return false;
                    }
                    per_slot = (int)fit_per_slot;
                }
                if (per_slot >= 512 && per_slot < max_ctx) {
                    kvflash_tokens_ = per_slot;
                    pool_tokens = std::min<int64_t>(pool_tokens, (int64_t)n_slots * kvflash_tokens_);
                    pool_tokens = (pool_tokens / PAGED_BLOCK_SIZE) * PAGED_BLOCK_SIZE;
                    const int pre_rows = kvflash_preamble_rows_from_env();
                    kvflash_preamble_reserve_ = kvflash_preamble_reserve_in_pool(
                        kvflash_tokens_, pre_rows, KvFlashConfig{}.chunk_tokens);
                    const int eff_recall_chunks = muse_kvflash_recall_chunks(
                        kvflash_tokens_, kvflash_recall_blocks_,
                        KvFlashConfig{}.chunk_tokens, kKvFlashRecallUnit);
                    if (kvflash_prefill_reselect_ == 5 && eff_recall_chunks < kvflash_select_unit_) {
                        std::fprintf(stderr,
                            "[muse-glimmer][kvflash] Mode 5 disabled (pool=%d tok leaves %d recall chunks < unit=%d); using recency residency\n",
                            kvflash_tokens_, eff_recall_chunks, kvflash_select_unit_);
                        kvflash_prefill_reselect_ = 0;
                        kvflash_drafter_path_.clear();
                    }
                }
            }
        }

        if (cfg_.kv_pool_tokens > 0 && eff_drafter_reserve > 0 &&
            free_b > 0 && budget.bytes_per_token > 0) {
            const int64_t fit = std::max<int64_t>(
                0, budget.free_bytes - budget.fixed_cache_bytes - budget.reserve_bytes)
                / budget.bytes_per_token;
            if (pool_tokens > fit) {
                set_last_error(
                    "--kv-pool-tokens " + std::to_string(pool_tokens) +
                    " leaves less than the " +
                    std::to_string(eff_drafter_reserve >> 20) +
                    " MiB reserved for the " +
                    (cfg_.kv_pool_reserve_bytes > 0 ? "PFlash drafter" : "KVFlash Mode 5 scorer") +
                    "; at most " +
                    std::to_string((fit / PAGED_BLOCK_SIZE) * PAGED_BLOCK_SIZE) +
                    " tokens fit");
                std::fprintf(stderr, "[muse-glimmer] %s\n", luce_last_error());
                return false;
            }
        }
    }

    const int64_t swa_prefix_rows = (int64_t)n_slots * swa_ring_tokens;
    const int64_t swa_total_rows  = swa_prefix_rows + (int64_t)n_slots * tree_stride + PAGED_BLOCK_SIZE;
    const int64_t full_total_rows = pool_tokens + (int64_t)n_slots * tree_stride + PAGED_BLOCK_SIZE;
    paged_cache_.ctx = ggml_init({ggml_tensor_overhead() * (size_t)(n_layer * 2 + 12) + 8192, nullptr, true});
    if (!paged_cache_.ctx) return false;

    paged_cache_.n_slots = n_slots; paged_cache_.max_ctx = max_ctx; paged_cache_.n_layer = n_layer;
    paged_cache_.max_blocks_per_seq = max_blocks_per_seq;
    paged_cache_.swa_ring_blocks = swa_ring_blocks; paged_cache_.swa_ring_tokens = swa_ring_tokens;
    paged_cache_.pool_tokens = (int)pool_tokens;
    paged_cache_.full_tree_scratch_base = (int)pool_tokens;
    paged_cache_.swa_tree_scratch_base = (int)swa_prefix_rows;
    paged_cache_.tree_scratch_stride = tree_stride;
    paged_cache_.full_scratch_row = full_total_rows - PAGED_BLOCK_SIZE;
    paged_cache_.swa_scratch_row = swa_total_rows - PAGED_BLOCK_SIZE;
    paged_cache_.type_k_full = paged_cache_.type_v_full = full_type;
    paged_cache_.type_k_swa  = paged_cache_.type_v_swa  = swa_type;

    paged_cache_.k.resize((size_t)n_layer, nullptr);
    paged_cache_.v.resize((size_t)n_layer, nullptr);
    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = w_.layers[il].is_swa;
        paged_cache_.k[il] = ggml_new_tensor_3d(paged_cache_.ctx, is_swa ? swa_type : full_type, D, is_swa ? swa_total_rows : full_total_rows, Hk);
        paged_cache_.v[il] = ggml_new_tensor_3d(paged_cache_.ctx, is_swa ? swa_type : full_type, D, is_swa ? swa_total_rows : full_total_rows, Hk);
    }
    paged_cache_.full_block_table = ggml_new_tensor_2d(paged_cache_.ctx, GGML_TYPE_I32, max_blocks_per_seq, n_slots);
    paged_cache_.swa_block_table  = ggml_new_tensor_2d(paged_cache_.ctx, GGML_TYPE_I32, swa_ring_blocks, n_slots);
    paged_cache_.kv_seq_lens      = ggml_new_tensor_1d(paged_cache_.ctx, GGML_TYPE_I32, n_slots);
    paged_cache_.full_kv_seq_lens = kvflash_active()
        ? ggml_new_tensor_1d(paged_cache_.ctx, GGML_TYPE_I32, n_slots)
        : paged_cache_.kv_seq_lens;

    paged_cache_.buf = alloc_ctx_tensors_with_kfd_retry(paged_cache_.ctx, backend_);
    if (!paged_cache_.buf) { free_paged_cache(); return false; }

    std::vector<int32_t> swa_bt((size_t)swa_ring_blocks * (size_t)n_slots);
    for (int s = 0; s < n_slots; ++s)
        for (int b = 0; b < swa_ring_blocks; ++b) swa_bt[(size_t)s * swa_ring_blocks + b] = s * swa_ring_blocks + b;
    ggml_backend_tensor_set(paged_cache_.swa_block_table, swa_bt.data(), 0, sizeof(int32_t) * swa_bt.size());
    std::vector<int32_t> full_bt((size_t)max_blocks_per_seq * (size_t)n_slots, -1), zero_lens((size_t)n_slots, 0);
    ggml_backend_tensor_set(paged_cache_.full_block_table, full_bt.data(), 0, sizeof(int32_t) * full_bt.size());
    ggml_backend_tensor_set(paged_cache_.kv_seq_lens, zero_lens.data(), 0, sizeof(int32_t) * zero_lens.size());
    if (paged_cache_.full_kv_seq_lens != paged_cache_.kv_seq_lens) {
        ggml_backend_tensor_set(paged_cache_.full_kv_seq_lens, zero_lens.data(), 0, sizeof(int32_t) * zero_lens.size());
    }
    paged_cache_.active = true;

    if (!reinstate_mode && kvflash_active()) {
        kvflash_chat_ = std::make_unique<KvFlashChatState>();
        if (kvflash_chat_->target_tok.load_from_gguf(cfg_.model_path.c_str())) {
            kvflash_chat_->markers_ok = resolve_chat_markers(kvflash_chat_->target_tok, kvflash_chat_->markers);
        }
    }

    if (has_spec && !alloc_paged_target_feat(reinstate_mode)) {
        if (reinstate_mode) {
            std::fprintf(stderr, "[muse-glimmer] reinstate: paged target_feat alloc failed\n");
            free_paged_cache();
            return false;
        }
        std::fprintf(stderr, "[muse-glimmer] paged target_feat alloc failed; disabling spec decode\n");
    }
    return true;
}

bool MuseGlimmerBackend::init_paged_cache_and_engine() {
    if (!allocate_paged_cache(/*reinstate_mode=*/false)) return false;

    const int n_slots = paged_cache_.n_slots;
    const int max_ctx = paged_cache_.max_ctx;
    const int n_layer = paged_cache_.n_layer;
    const int D = w_.head_dim, Hk = w_.n_head_kv;
    int n_full = 0, n_swa = 0;
    for (int il = 0; il < n_layer; ++il) (w_.layers[il].is_swa ? n_swa : n_full)++;
    const int64_t full_bytes_per_tok = (int64_t)n_full * 2 * Hk * ggml_row_size(paged_cache_.type_k_full, D);
    const int64_t swa_bytes_per_tok  = (int64_t)n_swa  * 2 * Hk * ggml_row_size(paged_cache_.type_k_swa, D);
    const int64_t full_total_rows = (int64_t)paged_cache_.pool_tokens + (int64_t)n_slots * paged_cache_.tree_scratch_stride + PAGED_BLOCK_SIZE;
    const int64_t swa_total_rows  = (int64_t)n_slots * paged_cache_.swa_ring_tokens + (int64_t)n_slots * paged_cache_.tree_scratch_stride + PAGED_BLOCK_SIZE;

    paged_pool_ = std::make_unique<PagedKvPool>((uint32_t)(paged_cache_.pool_tokens / PAGED_BLOCK_SIZE), (uint32_t)n_slots, PAGED_BLOCK_SIZE);
    bool target_is_uma = false;
    if (cfg_.device.gpu >= 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, cfg_.device.gpu) == cudaSuccess) {
            target_is_uma = (prop.integrated != 0);
        } else {
            (void)cudaGetLastError();
        }
    }
    batch_engine_ = std::make_unique<MuseGlimmerBatchEngine>(
        *this, *paged_pool_, max_ctx, build_paged_offload_tensors(), target_is_uma, kvflash_tokens_);
    std::printf("[muse-glimmer] paged engine ready: slots=%d max_ctx=%d full_pool=%d tok (%s, %.2f GiB) "
                "swa_ring=%d tok/slot (%s, %.2f GiB) spec=%d kvflash=%d\n",
                n_slots, max_ctx, paged_cache_.pool_tokens, ggml_type_name(paged_cache_.type_k_full),
                (double)(full_total_rows * full_bytes_per_tok) / (1024.0 * 1024.0 * 1024.0),
                paged_cache_.swa_ring_tokens, ggml_type_name(paged_cache_.type_k_swa),
                (double)(swa_total_rows * swa_bytes_per_tok) / (1024.0 * 1024.0 * 1024.0),
                (paged_cache_.target_feat_all != nullptr) ? 1 : 0,
                kvflash_tokens_);
    return true;
}

void MuseGlimmerBackend::print_ready_banner() const {
    std::printf("[muse-glimmer-daemon] ready (layers=%d hidden=%d vocab=%d max_ctx=%d spec=%d paged=%d slots=%d)\n",
                w_.n_layer, w_.n_embd, w_.n_vocab, cfg_.device.max_ctx,
                (dflash_target_ || (paged_cache_.active && paged_cache_.target_feat_all)) ? 1 : 0,
                paged_cache_.active ? 1 : 0,
                paged_cache_.active ? paged_cache_.n_slots : 1);
    std::fflush(stdout);
}

// ── Park / unpark ──────────────────────────────────────────────────────

bool MuseGlimmerBackend::park(ParkTarget target) {
    if (released_) return false;
    const bool want_target = park_target_includes_target_model(target);
    const bool want_draft  = park_target_includes_draft_model(target);
    if (!want_target && !want_draft) return false;

    if (want_draft && cfg_.draft_path && !draft_parked_) {
        snapshot_flush_deferred();
        if (draft_backend_) ggml_backend_synchronize(draft_backend_);
        for (const auto & sh : shards_) {
            if (sh && sh->backend && sh->backend != draft_backend_) {
                ggml_backend_synchronize(sh->backend);
            }
        }
        ggml_backend_t trim_draft_owner = (!owns_draft_backend_) ? draft_backend_ : nullptr;
        free_decode_draft();
        if (trim_draft_owner) {
            ggml_backend_cuda_trim_pool(trim_draft_owner);
        }
        draft_parked_ = true;
        std::printf("[muse-glimmer] draft parked\n");
        std::fflush(stdout);
    }
    if (want_target && !parked_) {
        snapshot_flush_deferred();
        for (const auto & sh : shards_) {
            if (sh && sh->backend) ggml_backend_synchronize(sh->backend);
        }
        clear_step_graphs();
        dflash2_selector_cache_.release();
        if (batch_engine_) {
            batch_engine_->unpin_all_gpu_prefixes();
            batch_engine_->release_target_graphs();
        }
        vision_.reset();
        for (ggml_backend_buffer_t & b : w_.shard_bufs) {
            if (b) {
                ggml_backend_buffer_free(b);
                b = nullptr;
            }
        }
        w_.buf = nullptr;
        for (const auto & sh : shards_) {
            if (sh && sh->backend) ggml_backend_cuda_trim_pool(sh->backend);
        }
        parked_ = true;
        std::printf("[muse-glimmer] target parked\n");
        std::fflush(stdout);
    }
    return true;
}

bool MuseGlimmerBackend::unpark(ParkTarget target) {
    if (released_) {
        std::fprintf(stderr, "[muse-glimmer] cannot unpark while released; use reinstate()\n");
        return false;
    }
    const bool want_target = park_target_includes_target_model(target);
    const bool want_draft  = park_target_includes_draft_model(target);
    if (!want_target && !want_draft) return false;

    if (want_target && parked_) {
        const ggml_type prev_compute = w_.compute_type;
        MuseGlimmerWeights w_new;
        if (!load_muse_glimmer_model_sharded(cfg_.model_path, shard_specs(), w_new)) {
            std::fprintf(stderr, "[muse-glimmer] unpark reload failed\n");
            return false;
        }
        free_muse_glimmer_model(w_);
        w_ = std::move(w_new);
        w_.compute_type = prev_compute;
        if (!load_vision()) {
            std::fprintf(stderr, "[muse-glimmer] unpark vision reload failed\n");
            free_muse_glimmer_model(w_);
            return false;
        }
        parked_ = false;
        unpark_pending_ = false;
        kvflash_drafter_failed_.store(false, std::memory_order_release);
        std::printf("[muse-glimmer] target unparked\n");
        std::fflush(stdout);
    }
    if (want_draft && cfg_.draft_path && draft_parked_) {
        if (!load_decode_draft()) {
            std::fprintf(stderr, "[muse-glimmer] unpark draft reload failed\n");
            return false;
        }
        if (cfg_.paged_attention && paged_cache_.active && !alloc_paged_target_feat()) {
            std::fprintf(stderr, "[muse-glimmer] unpark paged target_feat alloc failed\n");
            free_decode_draft();
            return false;
        }
        draft_parked_ = false;
        draft_unpark_pending_ = false;
        std::printf("[muse-glimmer] draft unparked\n");
        std::fflush(stdout);
    }
    return true;
}

// ── Residency (model switching) ────────────────────────────────────────

std::vector<int> MuseGlimmerBackend::all_gpus() const {
    std::vector<int> gpus;
    auto add = [&](int g) {
        if (g >= 0 && std::find(gpus.begin(), gpus.end(), g) == gpus.end()) {
            gpus.push_back(g);
        }
    };
    for (const auto & sh : shards_) {
        if (sh) add(sh->gpu);
    }
    if (frozen_.has_draft && frozen_.draft_gpu >= 0) add(frozen_.draft_gpu);
    else if (draft_backend_ && owns_draft_backend_ && cfg_.draft_gpu >= 0) add(cfg_.draft_gpu);
    if (frozen_.has_vision && frozen_.vision_gpu >= 0) add(frozen_.vision_gpu);
    else if (vision_ && vision_backend_owned_ && cfg_.mmproj_gpu >= 0) add(cfg_.mmproj_gpu);
    return gpus;
}

void MuseGlimmerBackend::add_shard_for_test(int gpu, int layer_begin, int layer_end, ggml_backend_t backend) {
    auto sh = std::make_unique<ShardState>();
    sh->gpu = gpu;
    sh->layer_begin = layer_begin;
    sh->layer_end = layer_end;
    sh->backend = backend;
    shards_.push_back(std::move(sh));
    backend_ = shards_.back()->backend;
}

void MuseGlimmerBackend::record_frozen_layout() {
    FrozenLayout f;
    f.valid = true;
    f.n_layer = w_.n_layer;
    f.n_embd = w_.n_embd;
    f.head_dim = w_.head_dim;
    f.n_head_kv = w_.n_head_kv;
    f.swa_window = w_.swa_window;
    f.layer_is_swa.resize((size_t)w_.n_layer, 0);
    for (int il = 0; il < w_.n_layer; ++il) {
        f.layer_is_swa[(size_t)il] = (il < (int)w_.layers.size())
            ? (uint8_t)(w_.layers[il].is_swa ? 1 : 0)
            : (uint8_t)(il % 4 != 3 ? 1 : 0);
    }
    f.compute_type = w_.compute_type;

    f.max_ctx = cfg_.device.max_ctx;
    f.paged = cfg_.paged_attention;
    if (f.paged) {
        f.paged_has_spec = paged_cache_.active && paged_cache_.target_feat_all != nullptr &&
                           dw_.fc != nullptr && draft_backend_ == backend_;
        f.paged_n_slots = paged_cache_.n_slots;
        f.paged_pool_tokens = paged_cache_.pool_tokens;
        f.paged_max_blocks_per_seq = paged_cache_.max_blocks_per_seq;
        f.paged_swa_ring_blocks = paged_cache_.swa_ring_blocks;
        f.paged_swa_ring_tokens = paged_cache_.swa_ring_tokens;
        f.paged_tree_scratch_stride = paged_cache_.tree_scratch_stride;
        f.paged_type_full = paged_cache_.type_k_full;
        f.paged_type_swa = paged_cache_.type_k_swa;
        f.paged_feat_cap = paged_cache_.feat_cap;
        if (paged_cache_.target_feat_all) {
            f.feat_type = paged_cache_.target_feat_all->type;
            f.n_capture_layers = paged_cache_.n_capture_layers;
            f.capture_layer_ids = paged_cache_.capture_layer_ids;
        }
    } else {
        f.swa_cap = cache_.swa_cap;
        f.serial_type_swa = cache_.type_k_swa;
        f.serial_type_global = cache_.type_k_global;
        f.serial_feat_cap = cache_.target_feat_cap;
        if (cache_.target_feat) {
            f.feat_type = cache_.target_feat->type;
            f.n_capture_layers = cache_.n_capture_layers;
            f.capture_layer_ids = cache_.capture_layer_ids;
        }
    }

    const int last_gpu = shards_.empty() ? cfg_.device.gpu : shards_.back()->gpu;
    const bool draft_loaded = f.paged
        ? f.paged_has_spec
        : (dw_.fc != nullptr && draft_backend_ != nullptr && cache_.target_feat != nullptr && dflash_target_ != nullptr);
    f.has_draft = draft_loaded;
    if (draft_loaded) {
        f.draft_gpu = (cfg_.draft_gpu >= 0) ? cfg_.draft_gpu : last_gpu;
        f.draft_block_size = dw_.block_size;
        f.draft_rope_neox = dw_.rope_neox;
        f.draft_no_conv = (dw_.conv_kernel_size == 0);
        if (f.n_capture_layers <= 0) f.n_capture_layers = dw_.n_target_layers;
        if (f.capture_layer_ids.empty()) f.capture_layer_ids = dw_.capture_layer_ids;
        f.mirror_cap = feature_mirror_.cap > 0 ? feature_mirror_.cap : f.serial_feat_cap;
    }

    f.has_vision = (vision_ != nullptr);
    if (f.has_vision) {
        f.vision_gpu = (vision_backend_owned_ && cfg_.mmproj_gpu >= 0) ? cfg_.mmproj_gpu : last_gpu;
    }
    frozen_ = std::move(f);
}

ModelBackend::Residency MuseGlimmerBackend::residency() const {
    Residency r;
    r.gpus = all_gpus();
    r.bytes.assign(r.gpus.size(), 0);
    if (shards_.empty() || !backend_) {
        r.reason = "muse-glimmer: not initialized";
    } else if (cfg_.paged_attention && !batch_engine_) {
        r.reason = "muse-glimmer: paged batch engine not initialized";
    } else {
        r.supported = true;
    }
    if (released_) {
        r.released = r.gpus;
        return r;
    }

    auto add_bytes = [&](int gpu, size_t n) {
        if (n == 0) return;
        for (size_t i = 0; i < r.gpus.size(); ++i) {
            if (r.gpus[i] == gpu) {
                r.bytes[i] += n;
                return;
            }
        }
    };
    auto buf_bytes = [](ggml_backend_buffer_t b) -> size_t {
        return b ? ggml_backend_buffer_get_size(b) : 0;
    };

    const int last_gpu = shards_.empty() ? cfg_.device.gpu : shards_.back()->gpu;
    for (size_t si = 0; si < shards_.size(); ++si) {
        if (!shards_[si]) continue;
        const int gpu = shards_[si]->gpu;
        if (si < w_.shard_bufs.size()) add_bytes(gpu, buf_bytes(w_.shard_bufs[si]));
        if (!paged_cache_.active && si < cache_.shard_bufs.size()) {
            add_bytes(gpu, buf_bytes(cache_.shard_bufs[si]));
        }
    }
    if (paged_cache_.active) {
        add_bytes(last_gpu, buf_bytes(paged_cache_.buf) + buf_bytes(paged_cache_.feat_buf));
    } else {
        add_bytes(last_gpu, buf_bytes(cache_.feat_buf));
    }

    const int draft_gpu = (frozen_.has_draft && frozen_.draft_gpu >= 0)
        ? frozen_.draft_gpu
        : ((cfg_.draft_gpu >= 0) ? cfg_.draft_gpu : last_gpu);
    add_bytes(draft_gpu, buf_bytes(dw_.buf) + buf_bytes(dw_.stack_buf) + buf_bytes(dw_.selector.cb_buf));
    if (feature_mirror_owning_) add_bytes(draft_gpu, buf_bytes(feature_mirror_.buf));
    add_bytes(draft_gpu, (size_t)draft_kv_.device_bytes());
    if (batch_engine_) add_bytes(draft_gpu, (size_t)batch_engine_->draft_kv_device_bytes());

    if (vision_) {
        const int vision_gpu = (frozen_.has_vision && frozen_.vision_gpu >= 0)
            ? frozen_.vision_gpu
            : ((vision_backend_owned_ && cfg_.mmproj_gpu >= 0) ? cfg_.mmproj_gpu : last_gpu);
        add_bytes(vision_gpu, vision_->weight_bytes());
    }
    return r;
}

void MuseGlimmerBackend::release_scratch() {
    for (auto & sh : shards_) {
        if (sh && sh->backend) ggml_backend_synchronize(sh->backend);
    }
    if (draft_backend_ && owns_draft_backend_) ggml_backend_synchronize(draft_backend_);
    if (vision_backend_ && vision_backend_owned_) ggml_backend_synchronize(vision_backend_);
    clear_step_graphs();
    dflash2_selector_cache_.release();
    dflash2_selector_graph_release(draft_backend_);
    if (batch_engine_) {
        batch_engine_->release_target_graphs();
        batch_engine_->release_draft_scratch();
    }
    if (vision_) vision_->release_scratch();
    pinned_xfer_.release();
    muse_compact_release_device_state();
    for (auto & sh : shards_) {
        if (sh && sh->backend && ggml_backend_is_cuda(sh->backend)) {
            ggml_backend_cuda_trim_pool(sh->backend);
        }
    }
    if (draft_backend_ && owns_draft_backend_ && ggml_backend_is_cuda(draft_backend_)) {
        ggml_backend_cuda_trim_pool(draft_backend_);
    }
    if (vision_backend_ && vision_backend_owned_ && ggml_backend_is_cuda(vision_backend_)) {
        ggml_backend_cuda_trim_pool(vision_backend_);
    }
}

static void release_muse_glimmer_gpu_thread_scratch(int gpu) {
    if (gpu < 0) return;
    luce_copy_stream_release_device(gpu);
#ifdef LUCE_HAVE_DRAFT_TOPK
    geometric_draft_topk_release_device(gpu);
#endif
#ifdef LUCE_HAVE_GPU_SAMPLER
    geometric_sampler_release_device(gpu);
#endif
}

void MuseGlimmerBackend::release_all_device_state() {
    for (auto & sh : shards_) {
        if (sh && sh->backend) ggml_backend_synchronize(sh->backend);
    }
    if (draft_backend_ && owns_draft_backend_) ggml_backend_synchronize(draft_backend_);
    if (vision_backend_ && vision_backend_owned_) ggml_backend_synchronize(vision_backend_);

    const int last_gpu = shards_.empty() ? cfg_.device.gpu : shards_.back()->gpu;
    const int vision_gpu = (frozen_.has_vision && frozen_.vision_gpu >= 0)
        ? frozen_.vision_gpu
        : ((cfg_.mmproj_gpu >= 0) ? cfg_.mmproj_gpu : last_gpu);

    if (!cfg_.paged_attention && !paged_cache_.active) {
        snapshot_flush_deferred();
        live_kv_tokens_.clear();
        live_kv_valid_ = false;
        last_logits_.clear();
        suffix_index_.reset();
    }
    clear_step_graphs();
    dflash2_selector_cache_.release();
    pinned_xfer_.release();
    muse_compact_release_device_state();
    free_decode_draft();
    vision_.reset();
    if (vision_backend_owned_ && vision_backend_) {
        if (ggml_backend_is_cuda(vision_backend_)) {
            release_muse_glimmer_gpu_thread_scratch(vision_gpu);
            ggml_backend_cuda_release_device(vision_backend_);
        } else {
            ggml_backend_synchronize(vision_backend_);
        }
        ggml_backend_free(vision_backend_);
        vision_backend_ = nullptr;
        vision_backend_owned_ = false;
    }
    if (cfg_.paged_attention || paged_cache_.active) {
        free_paged_cache();
    }
    free_muse_glimmer_cache(cache_);
    free_muse_glimmer_model(w_);
    for (auto & sh : shards_) {
        if (sh && sh->backend) {
            if (ggml_backend_is_cuda(sh->backend)) {
                release_muse_glimmer_gpu_thread_scratch(sh->gpu);
                ggml_backend_cuda_release_device(sh->backend);
            } else {
                ggml_backend_synchronize(sh->backend);
            }
        }
    }
}

bool MuseGlimmerBackend::release_gpus(const std::vector<int> & gpus, std::string & error) {
    const Residency r = residency();
    if (!r.supported) {
        error = r.reason;
        return false;
    }
    if (parked_) {
        error = "muse-glimmer: parked";
        return false;
    }
    if (released_) return true;
    if (!gpus.empty()) {
        bool overlaps = false;
        for (int owned : r.gpus) {
            if (std::find(gpus.begin(), gpus.end(), owned) != gpus.end()) {
                overlaps = true;
                break;
            }
        }
        if (!overlaps) return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!cfg_.paged_attention && !paged_cache_.active && !flush_deferred_snapshot_checked()) {
        error = "muse-glimmer: failed to flush deferred prefix snapshot to host memory";
        return false;
    }
    if (batch_engine_ && !batch_engine_->release_device_state(error)) {
        return false;
    }
    release_all_device_state();
    released_ = true;
    std::printf("[residency] muse-glimmer released %zu GPU(s) in %.2f s\n",
                r.gpus.size(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);
    return true;
}

bool MuseGlimmerBackend::reinstate(std::string & error) {
    if (!released_) return true;
    if (!frozen_.valid || shards_.empty() || !backend_) {
        error = "muse-glimmer: cannot reinstate without frozen layout";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto fail = [&](const std::string & why) {
        error = "muse-glimmer: " + why;
        std::fprintf(stderr, "[residency] %s\n", error.c_str());
        if (batch_engine_) {
            std::string ignore;
            (void)batch_engine_->release_device_state(ignore);
        }
        release_all_device_state();
        released_ = true;
        return false;
    };

    if (!load_muse_glimmer_model_sharded(cfg_.model_path, shard_specs(), w_)) {
        return fail(std::string("reload failed: ") + luce_last_error());
    }
    bool geom_ok = (w_.n_layer == frozen_.n_layer &&
                    w_.n_embd == frozen_.n_embd &&
                    w_.head_dim == frozen_.head_dim &&
                    w_.n_head_kv == frozen_.n_head_kv &&
                    w_.swa_window == frozen_.swa_window &&
                    (int)w_.layers.size() == frozen_.n_layer &&
                    (int)frozen_.layer_is_swa.size() == frozen_.n_layer);
    for (int il = 0; geom_ok && il < frozen_.n_layer; ++il) {
        if (w_.layers[(size_t)il].is_swa != (frozen_.layer_is_swa[(size_t)il] != 0)) {
            geom_ok = false;
        }
    }
    if (!geom_ok) {
        return fail("reloaded model geometry does not match frozen layout");
    }
    w_.compute_type = frozen_.compute_type;
    for (auto & sh : shards_) {
        if (sh && sh->backend) ggml_backend_synchronize(sh->backend);
    }
    const auto t_weights = std::chrono::steady_clock::now();

    if (frozen_.paged) {
        if (frozen_.has_draft && !load_decode_draft(/*reinstate_mode=*/true)) {
            return fail("draft reload failed");
        }
        if (!allocate_paged_cache(/*reinstate_mode=*/true)) {
            return fail("paged cache allocation failed");
        }
        std::string eng_err;
        if (!batch_engine_ || !batch_engine_->reinstate_device_state(eng_err)) {
            return fail(eng_err.empty() ? "batch engine reinstate failed" : eng_err);
        }
    } else {
        if (!create_muse_glimmer_cache_sharded(
                shard_specs(), w_, frozen_.max_ctx, cache_,
                std::max(cfg_.chunk, 2048),
                frozen_.swa_cap,
                frozen_.serial_type_swa,
                frozen_.serial_type_global)) {
            return fail("cache creation failed");
        }
        if (frozen_.has_draft && !load_decode_draft(/*reinstate_mode=*/true)) {
            return fail("draft reload failed");
        }
    }
    const auto t_cache = std::chrono::steady_clock::now();

    if (frozen_.has_vision && !load_vision()) {
        return fail("vision projector reload failed");
    }

    released_ = false;
    const auto t_end = std::chrono::steady_clock::now();
    auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    std::printf("[residency] muse-glimmer reinstated %zu GPU(s) in %.2f s "
                "(weights %.2f s, cache/draft %.2f s, vision %.2f s)\n",
                all_gpus().size(), secs(t0, t_end), secs(t0, t_weights),
                secs(t_weights, t_cache), secs(t_cache, t_end));
    std::fflush(stdout);
    return true;
}

// ── Draft load / free ──────────────────────────────────────────────────

bool MuseGlimmerBackend::load_decode_draft(bool reinstate_mode) {
    if (!cfg_.draft_path) return false;
    if (draft_backend_ && cache_.target_feat) {
        draft_parked_ = false;
        return true;
    }

    const int last_gpu = shards_.empty() ? cfg_.device.gpu : shards_.back()->gpu;
    const int draft_gpu = (reinstate_mode && frozen_.draft_gpu >= 0)
        ? frozen_.draft_gpu
        : ((cfg_.draft_gpu >= 0) ? cfg_.draft_gpu : last_gpu);
    draft_backend_ = nullptr;
    owns_draft_backend_ = false;
    if (draft_gpu == last_gpu && backend_) {
        draft_backend_ = backend_;
    } else {
        for (const auto & sh : shards_) {
            if (sh && sh->gpu == draft_gpu && sh->backend) {
                draft_backend_ = sh->backend;
                break;
            }
        }
    }
    if (!draft_backend_) {
        draft_backend_ = ggml_backend_cuda_init(draft_gpu);
        owns_draft_backend_ = true;
    }
    if (!draft_backend_) {
        std::fprintf(stderr, "[muse-glimmer] draft backend init failed (gpu=%d)\n",
                     draft_gpu);
        return false;
    }
    if (!load_draft_gguf(*cfg_.draft_path, draft_backend_, dw_, nullptr)) {
        std::fprintf(stderr, "[muse-glimmer] draft load failed: %s\n",
                     luce_last_error());
        free_draft_weights(dw_);
        if (owns_draft_backend_) {
            ggml_backend_free(draft_backend_);
        }
        draft_backend_ = nullptr;
        owns_draft_backend_ = true;
        return false;
    }

    if (!dw_.fc || w_.n_embd <= 0 || dw_.fc->ne[0] <= 0 || (dw_.fc->ne[0] % w_.n_embd) != 0) {
        std::fprintf(stderr, "[muse-glimmer] draft missing valid fc projection\n");
        free_decode_draft();
        return false;
    }

    const int draft_hidden = (int)dw_.fc->ne[1];
    const int fc_in = (int)dw_.fc->ne[0];
    const int n_capture = fc_in / w_.n_embd;
    const int attn_in_dim = (dw_.n_layer > 0 && dw_.layers[0].wq)
        ? (int)dw_.layers[0].wq->ne[0] : draft_hidden;

    if (reinstate_mode) {
        const std::vector<int> resolved_ids = dw_.capture_layer_ids.empty()
            ? derive_capture_layer_ids(w_.n_layer, n_capture)
            : dw_.capture_layer_ids;
        const bool ids_match = resolved_ids.size() == (size_t)n_capture &&
                               (frozen_.capture_layer_ids.empty() ||
                                resolved_ids == frozen_.capture_layer_ids);
        if (draft_hidden != frozen_.n_embd || attn_in_dim != frozen_.n_embd ||
            n_capture != frozen_.n_capture_layers || !ids_match) {
            std::fprintf(stderr,
                "[muse-glimmer] reinstate: reloaded draft geometry (fc_hidden=%d attn_in=%d capture=%d ids=%zu) "
                "does not match frozen layout (hidden=%d capture=%d)\n",
                draft_hidden, attn_in_dim, n_capture, resolved_ids.size(),
                frozen_.n_embd, frozen_.n_capture_layers);
            free_decode_draft();
            return false;
        }
    } else {
        if (!dw_.capture_layer_ids.empty() && dw_.capture_layer_ids.size() != (size_t)n_capture) {
            std::fprintf(stderr,
                "[muse-glimmer] draft capture_layer_ids count (%zu) != fc capture count (%d)\n",
                dw_.capture_layer_ids.size(), n_capture);
            free_decode_draft();
            return false;
        }
    }

    if (draft_hidden != dw_.n_embd) {
        std::printf("[muse-glimmer] draft: overriding n_embd %d -> %d\n",
                    dw_.n_embd, draft_hidden);
        dw_.n_embd = draft_hidden;
    }
    if (dw_.n_layer > 0 && dw_.layers[0].wq) {
        const int q_dim = (int)dw_.layers[0].wq->ne[1];
        const int inferred_n_head = q_dim / dw_.head_dim;
        if (inferred_n_head != dw_.n_head) {
            std::printf("[muse-glimmer] draft: overriding n_head %d -> %d\n",
                        dw_.n_head, inferred_n_head);
            dw_.n_head = inferred_n_head;
        }
    }
    dw_.n_target_layers = n_capture;
    if (reinstate_mode) {
        dw_.rope_neox = frozen_.draft_rope_neox;
        if (frozen_.draft_no_conv) dw_.conv_kernel_size = 0;
    } else {
        // DFlash2 drafters use NEOX (split-half) RoPE, the DraftWeights default:
        // forcing the target's NORMAL RoPE on the drafter halves acceptance
        // (measured on the R9700: 26% vs 46% mean, 20% vs 70% on predictable
        // text). Keep NEOX; LUCE_MUSE_DRAFT_NORMAL=1 selects NORMAL for A/B.
        dw_.rope_neox = std::getenv("LUCE_MUSE_DRAFT_NORMAL") == nullptr;
        if (std::getenv("LUCE_MUSE_NO_CONV")) dw_.conv_kernel_size = 0;
    }
    // Muse Glimmer's DFlash2 drafter was trained with mask token 201818 and
    // its GGUF carries no dflash.mask_token_id metadata.
    dw_.mask_token_id = 201818;
    if (dw_.swa_window <= 0) dw_.swa_window = w_.swa_window;
    for (int i = 0; i < dw_.n_layer; i++) {
        dw_.layers[i].is_swa = true;  // drafter is all-sliding (max_window_layers=5)
    }

    std::printf("[muse-glimmer] draft loaded: fc_in=%d hidden=%d capture=%d "
                "block=%d mask=%d\n",
                fc_in, draft_hidden, n_capture, dw_.block_size, dw_.mask_token_id);
    std::printf("[muse-glimmer] draft capture_layer_ids:");
    for (int id : dw_.capture_layer_ids) std::printf(" %d", id);
    std::printf("\n");

    // DFlash2 draft block width. The GGUF's trained block is 16; the default keeps it.
    // LUCE_MUSE_BLOCK_SIZE overrides it (valid range 1..32).
    // Verify width is capped separately by LUCE_MUSE_VERIFY_WIDTH.
    if (reinstate_mode) {
        if (frozen_.draft_block_size > 0 && frozen_.draft_block_size <= 32) {
            dw_.block_size = frozen_.draft_block_size;
        }
    } else {
        const int b = std::getenv("LUCE_MUSE_BLOCK_SIZE")
            ? std::atoi(std::getenv("LUCE_MUSE_BLOCK_SIZE")) : 16;
        if (b > 0 && b <= 32) dw_.block_size = b;
    }

    if (cfg_.paged_attention) {
        if (reinstate_mode && frozen_.paged_has_spec && draft_backend_ != backend_) {
            std::fprintf(stderr, "[muse-glimmer] reinstate: draft backend does not match target\n");
            free_decode_draft();
            return false;
        }
        draft_parked_ = false;
        std::printf("[muse-glimmer] paged spec-decode drafter ready: capture_layers=%d block=%d\n",
                    n_capture, dw_.block_size);
        return true;
    }

    constexpr int TARGET_FEAT_CAP = 4096;
    const int feat_cap = (reinstate_mode && frozen_.serial_feat_cap > 0)
        ? frozen_.serial_feat_cap
        : std::min(cfg_.device.max_ctx, TARGET_FEAT_CAP);
    const ggml_type feat_type_override = reinstate_mode ? frozen_.feat_type : GGML_TYPE_COUNT;
    if (!create_muse_glimmer_target_feat(backend_, cache_, n_capture,
                                         w_.n_embd, feat_cap, feat_type_override)) {
        std::fprintf(stderr, "[muse-glimmer] target_feat alloc failed\n");
        free_decode_draft();
        return false;
    }
    // Capture ids used by the target graph.
    if (reinstate_mode && !frozen_.capture_layer_ids.empty()) {
        cache_.capture_layer_ids = frozen_.capture_layer_ids;
    } else if (dw_.capture_layer_ids.empty()) {
        cache_.capture_layer_ids = derive_capture_layer_ids(w_.n_layer, n_capture);
    } else {
        cache_.capture_layer_ids = dw_.capture_layer_ids;
    }

    const int mirror_cap = (reinstate_mode && frozen_.mirror_cap > 0)
        ? frozen_.mirror_cap
        : std::min(cfg_.draft_ctx_max, feat_cap);
    if (draft_gpu == last_gpu && cache_.target_feat) {
        // Same GPU: share target_feat directly to avoid duplicate ring + sync copies.
        feature_mirror_ = {};
        feature_mirror_.target_feat     = cache_.target_feat;
        feature_mirror_.cap             = cache_.target_feat_cap;
        feature_mirror_.n_target_layers = n_capture;
        feature_mirror_.hidden_size     = w_.n_embd;
        feature_mirror_.device          = draft_gpu;
        feature_mirror_.target_device   = last_gpu;
        feature_mirror_.storage_type    = cache_.target_feat->type;
        feature_mirror_owning_          = false;
    } else {
        feature_mirror_owning_ = true;
        if (!draft_feature_mirror_init(feature_mirror_, draft_backend_,
                                       draft_gpu, last_gpu, mirror_cap,
                                       n_capture, w_.n_embd)) {
            std::fprintf(stderr, "[muse-glimmer] feature mirror init failed\n");
            free_decode_draft();
            return false;
        }
    }

    delete dflash_target_;
    dflash_target_ = new MuseGlimmerDFlashTarget(*this, backend_);
    draft_parked_ = false;
    std::printf("[muse-glimmer] spec-decode ready: capture_layers=%d mirror_cap=%d\n",
                n_capture, mirror_cap);
    return true;
}

void MuseGlimmerBackend::free_decode_draft() {
    clear_step_graphs();
    dflash2_selector_cache_.release();
    dflash2_selector_graph_release(draft_backend_);
    if (batch_engine_) batch_engine_->release_draft_graphs();
    free_paged_target_feat();
    draft_kv_free(draft_kv_);
    delete dflash_target_;
    dflash_target_ = nullptr;
    if (feature_mirror_owning_) {
        draft_feature_mirror_free(feature_mirror_);
    } else {
        feature_mirror_ = {};
        feature_mirror_owning_ = true;
    }
    if (cache_.feat_buf) {
        ggml_backend_buffer_free(cache_.feat_buf); cache_.feat_buf = nullptr;
    }
    if (cache_.feat_ctx) { ggml_free(cache_.feat_ctx); cache_.feat_ctx = nullptr; }
    cache_.target_feat = nullptr;
    cache_.target_feat_cap = 0;
    if (dw_.ctx || dw_.buf || dw_.stack_buf || dw_.selector.cb_buf) {
        free_draft_weights(dw_);
    }
    dw_ = DraftWeights{};
    if (draft_backend_) {
        if (owns_draft_backend_) {
            if (ggml_backend_is_cuda(draft_backend_)) {
                const int last_gpu = shards_.empty() ? cfg_.device.gpu : shards_.back()->gpu;
                const int draft_gpu = (frozen_.has_draft && frozen_.draft_gpu >= 0)
                    ? frozen_.draft_gpu
                    : ((cfg_.draft_gpu >= 0) ? cfg_.draft_gpu : last_gpu);
                release_muse_glimmer_gpu_thread_scratch(draft_gpu);
                ggml_backend_cuda_release_device(draft_backend_);
            } else {
                ggml_backend_synchronize(draft_backend_);
            }
            ggml_backend_free(draft_backend_);
        }
        draft_backend_ = nullptr;
        owns_draft_backend_ = true;
    }
}

void MuseGlimmerBackend::free_pflash_drafter_locked() {
    if (kvflash_chat_) kvflash_chat_->scorer.reset();
    if (!pflash_drafter_loaded_ && !pflash_drafter_ctx_.backend) return;
    luce::common::free_drafter(pflash_drafter_ctx_);
    pflash_drafter_loaded_ = false;
    std::printf("[muse-glimmer] pflash drafter freed\n");
    std::fflush(stdout);
}

int MuseGlimmerBackend::kvflash_drafter_gpu() const {
    return cfg_.kvflash_drafter_gpu >= 0 ? cfg_.kvflash_drafter_gpu : cfg_.device.gpu;
}

ModelBackend::KvFlashStatus MuseGlimmerBackend::kvflash_status() const {
    KvFlashStatus st;
    if (!kvflash_active()) return st;
    st.active = true;
    st.per_slot_tokens = kvflash_tokens_;
    st.pool_tokens = paged_pool_
        ? (int)(paged_pool_->physical_block_count() * paged_pool_->block_size())
        : kvflash_tokens_;
    const bool mode5_ready = (kvflash_prefill_reselect_ == 5) &&
                             !kvflash_drafter_path_.empty() &&
                             !kvflash_drafter_failed_.load(std::memory_order_acquire);
    st.mode = (kvflash_prefill_reselect_ == 5) ? (mode5_ready ? 5 : 0) : kvflash_prefill_reselect_;
    st.think_rewind = 0;
    if (mode5_ready && !cfg_.kvflash_halo) {
        st.scorer_gpu = kvflash_drafter_gpu();
    }
    return st;
}

bool MuseGlimmerBackend::kvflash_load_drafter_locked() {
    if (pflash_drafter_loaded_) return true;
    if (kvflash_drafter_path_.empty() || kvflash_drafter_failed_.load(std::memory_order_acquire)) return false;
    const int drafter_gpu = kvflash_drafter_gpu();
    if (drafter_gpu == cfg_.device.gpu && backend_) ggml_backend_synchronize(backend_);
    if (draft_backend_ && drafter_gpu == cfg_.draft_gpu) ggml_backend_synchronize(draft_backend_);
    pflash_drafter_ctx_.asset_mode = (kvflash_prefill_reselect_ == 5)
        ? DrafterAssetMode::RequireAll
        : DrafterAssetMode::SkipAll;
    std::fprintf(stderr, "[muse-glimmer][kvflash] loading residency drafter on gpu %d: %s\n",
                 drafter_gpu, kvflash_drafter_path_.c_str());
    if (!load_drafter(kvflash_drafter_path_, /*gpu_layers=*/999,
                      drafter_gpu, pflash_drafter_ctx_)) {
        std::fprintf(stderr, "[muse-glimmer][kvflash] WARNING: drafter load failed (%s)\n",
                     luce_last_error());
        luce::common::free_drafter(pflash_drafter_ctx_);
        kvflash_drafter_failed_.store(true, std::memory_order_release);
        return false;
    }
    pflash_drafter_loaded_ = true;
    pflash_drafter_ctx_.engine_max_ctx = cfg_.device.max_ctx;
    pflash_drafter_ctx_.engine_concurrency = paged_cache_.active ? paged_cache_.n_slots : 1;
    return true;
}

bool MuseGlimmerBackend::kvflash_load_drafter() {
    std::lock_guard<std::mutex> lk(pflash_drafter_mu_);
    return kvflash_load_drafter_locked();
}

bool MuseGlimmerBackend::kvflash_score_pflash2(
        const std::vector<int32_t> & ids, int chunk_tokens,
        std::vector<float> & out, double & ms_out, int & segs_out) {
    out.clear();
    ms_out = 0.0;
    segs_out = 0;
    std::lock_guard<std::mutex> lk(pflash_drafter_mu_);
    if (ids.empty() || !kvflash_load_drafter_locked()) return false;
    if (!kvflash_chat_) kvflash_chat_ = std::make_unique<KvFlashChatState>();
    if (!kvflash_chat_->scorer) {
        kvflash_chat_->scorer = std::make_unique<KvFlashCrossTokPFlash2Scorer>(
            &pflash_drafter_ctx_, cfg_.model_path, kvflash_drafter_path_);
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = kvflash_chat_->scorer->score_chunks(ids, chunk_tokens, out);
    if (pflash_drafter_ctx_.backend && pflash_drafter_ctx_.backend != backend_) {
        ggml_backend_cuda_trim_pool(pflash_drafter_ctx_.backend);
    }
    if (!ok) return false;
    ms_out = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    segs_out = kvflash_chat_->scorer->last_segments();
    return true;
}

void MuseGlimmerBackend::kvflash_find_chat_bounds(
        const std::vector<int32_t> & prompt, int & preamble_end, int & last_user_r,
        int * terminal_cut) const {
    preamble_end = 0;
    last_user_r = -1;
    if (terminal_cut) *terminal_cut = (int)prompt.size();
    if (!kvflash_chat_ || !kvflash_chat_->markers_ok || prompt.empty()) return;
    if (terminal_cut) {
        const std::vector<int> bounds = find_all_boundaries(prompt, kvflash_chat_->markers);
        if (!bounds.empty()) *terminal_cut = bounds.back();
    }
    const PflashChatTurnSpan span = pflash_chat_query_turn(
        kvflash_chat_->target_tok, kvflash_chat_->markers, kvflash_chat_->target_tok, prompt);
    if (span.turns.empty()) return;
    size_t idx = 0;
    if (span.turns[idx].role == "system") {
        preamble_end = std::max(0, span.turns[idx].turn_end);
        ++idx;
    }
    if (idx < span.turns.size() && span.turns[idx].role == "user") {
        preamble_end = std::max(preamble_end, span.turns[idx].turn_end);
    }
    if (span.valid() && span.query_turn >= 0 && span.query_turn < (int)span.turns.size()) {
        last_user_r = span.turns[(size_t)span.query_turn].role_begin;
    }
}

void MuseGlimmerBackend::free_drafter() {
    free_decode_draft();
    std::lock_guard<std::mutex> lk(pflash_drafter_mu_);
    free_pflash_drafter_locked();
}

// ── Step forward ───────────────────────────────────────────────────────

bool MuseGlimmerBackend::do_step(const float * embed, int n_tokens, int kv_start,
                                 std::vector<float> & out_logits,
                                 int capture_base,
                                 std::vector<float> * all_logits,
                                 std::vector<int32_t> * all_argmax,
                                 bool need_logits,
                                 bool skip_host_logits_readback,
                                 const luce::common::DDTree * tree) {
    if (shards_.empty()) return false;
    const bool step_debug = std::getenv("LUCE_MUSE_STEP_DEBUG") != nullptr;
    auto t_step0 = std::chrono::steady_clock::now();
    const int hidden = w_.n_embd;
    const int H      = w_.n_head;
    const int Hk     = w_.n_head_kv;
    const int D      = w_.head_dim;
    const int vocab  = w_.n_vocab;
    const int kv_len = kv_start + n_tokens;
    const int win    = w_.swa_window;
    const bool tree_mode = (tree != nullptr && n_tokens == 1 + tree->n_nodes && n_tokens <= 32);
    static const bool env_qkv_4way = [] {
        const char * e = std::getenv("LUCE_MUSE_QKV_4WAY");
        return e ? std::atoi(e) != 0 : true;
    }();
    static const bool no_graphs = std::getenv("LUCE_MUSE_NO_GRAPHS") != nullptr;
    static const int capture_shift = [] {
        const char * s = std::getenv("LUCE_MUSE_CAPTURE_SHIFT");
        return s ? std::atoi(s) : -1;
    }();
    static const bool reverse_capture = std::getenv("LUCE_MUSE_CAPTURE_REVERSE") != nullptr;

    const int swa_cap = cache_.swa_cap > 0 ? cache_.swa_cap : cache_.max_ctx;
    const int swa_view_len = (kv_len <= swa_cap)
        ? std::min(swa_cap, muse_causal_kv_bucket(kv_len))
        : swa_cap;
    const bool want_capture = (capture_base >= 0 && cache_.target_feat != nullptr);
    const bool argmax_only = (all_argmax && !all_logits);
    MuseStepOutputMode final_out_mode = MuseStepOutputMode::None;
    if (argmax_only) final_out_mode = MuseStepOutputMode::AllArgmax;
    else if (all_logits) final_out_mode = MuseStepOutputMode::AllLogits;
    else if (need_logits) final_out_mode = MuseStepOutputMode::LastLogits;

    const int n_cap = (int)cache_.capture_layer_ids.size();
    const int feat_cap = cache_.target_feat_cap;
    const int64_t q_dim = (int64_t)H * D;

    // Prepare host metadata buffers once for all shards.
    std::vector<int32_t> pos(n_tokens);
    std::vector<int64_t> idxs(n_tokens);
    std::vector<int64_t> idxs_swa(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        pos[i] = tree_mode ? (i == 0 ? kv_start : kv_start + tree->depths[i - 1]) : (kv_start + i);
        idxs[i] = kv_start + i;
        idxs_swa[i] = (kv_start + i) % swa_cap;
    }
    std::vector<int64_t> fidx;
    if (want_capture && n_cap > 0 && feat_cap > 0) {
        fidx.resize((size_t)n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            fidx[(size_t)i] = (int64_t)((capture_base + i) % feat_cap) * n_cap;
        }
    }

    const ggml_fp16_t zero_h = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t neg_inf_h = ggml_fp32_to_fp16(-INFINITY);

    MuseStepGraph * prev_sg = nullptr;
    std::vector<std::pair<int, ggml_tensor *>> pending_remote_caps;
    MuseStepGraph * final_sg = nullptr;
    auto t_step1 = t_step0;

    for (size_t si = 0; si < shards_.size(); ++si) {
        ShardState & sh = *shards_[si];
        const bool is_first = (si == 0);
        const bool is_last  = (si + 1 == shards_.size());
        const MuseStepOutputMode out_mode = is_last ? final_out_mode : MuseStepOutputMode::None;
        const bool maskless_causal = n_tokens >= 2 && sh.maskless_causal;
        const bool swa_maskless = maskless_causal && (kv_len <= (cache_.swa_cap > 0 ? cache_.swa_cap : std::min(cache_.max_ctx, std::max(w_.swa_window + 512, 2560))));
        const bool norm_unfused = !sh.norm_fuse;
        const bool use_weight_stacks = use_muse_weight_stack(sh.backend);

        bool used_full = false, used_swa = false;
        int full_max_cap = cache_.max_ctx;
        for (int il = sh.layer_begin; il < sh.layer_end; ++il) {
            if (w_.layers[il].is_swa) used_swa = true;
            else {
                used_full = true;
                if (il < (int)cache_.k.size() && cache_.k[il]) {
                    full_max_cap = (int)cache_.k[il]->ne[1];
                }
            }
        }
        const int full_view_len = std::min(muse_causal_kv_bucket(kv_len), full_max_cap);

        MuseStepGraph * sg = nullptr;
        for (size_t i = 0; i < sh.step_graphs.size(); ++i) {
            if (sh.step_graphs[i]->matches(n_tokens, full_view_len, swa_view_len,
                                           want_capture, out_mode, maskless_causal,
                                           swa_maskless, tree_mode,
                                           use_weight_stacks, env_qkv_4way)) {
                sg = sh.step_graphs[i].get();
                if (i + 1 < sh.step_graphs.size()) {
                    auto u = std::move(sh.step_graphs[i]);
                    sh.step_graphs.erase(sh.step_graphs.begin() + (ptrdiff_t)i);
                    sh.step_graphs.push_back(std::move(u));
                }
                break;
            }
        }

        if (!sg) {
            auto built = std::make_unique<MuseStepGraph>();
            built->backend = sh.backend;
            built->n_tokens = n_tokens;
            built->full_view_len = full_view_len;
            built->swa_view_len = swa_view_len;
            built->capture = want_capture;
            built->out_mode = out_mode;
            built->maskless_causal = maskless_causal;
            built->swa_maskless = swa_maskless;
            built->tree_mode = tree_mode;
            built->use_stacks = use_weight_stacks;
            built->use_4way_qkv = env_qkv_4way;

            const size_t capture_nodes = want_capture ? (size_t)n_cap * 16 : 0;
            const size_t graph_nodes = 8192 + capture_nodes + 1024;
            const size_t tensor_count = 16384 + capture_nodes;
            const size_t arena_size = ggml_tensor_overhead() * tensor_count
                                    + ggml_graph_overhead_custom(graph_nodes, false)
                                    + 256 * 1024;
            built->arena.assign(arena_size, 0);
            ggml_init_params ip{};
            ip.mem_size = built->arena.size();
            ip.mem_buffer = built->arena.data();
            ip.no_alloc = true;
            ggml_context * ctx = ggml_init(ip);
            if (!ctx) return false;
            built->ctx = ctx;

            ggml_cgraph * gf = ggml_new_graph_custom(ctx, graph_nodes, false);
            built->gf = gf;

            built->inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_tokens);
            ggml_set_name(built->inp, is_first ? "inp_embed" : "inp_hidden");
            ggml_set_input(built->inp);
            ggml_tensor * cur = is_first ? ggml_rms_norm(ctx, built->inp, kPreNormEps) : built->inp;

            built->positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
            ggml_set_name(built->positions, "positions");
            ggml_set_input(built->positions);
            built->kv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
            ggml_set_name(built->kv_idxs, "kv_idxs");
            ggml_set_input(built->kv_idxs);
            built->kv_idxs_swa = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
            ggml_set_name(built->kv_idxs_swa, "kv_idxs_swa");
            ggml_set_input(built->kv_idxs_swa);

            if (!maskless_causal && used_full) {
                built->mask_full = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, full_view_len, n_tokens);
                ggml_set_name(built->mask_full, "mask_full");
                ggml_set_input(built->mask_full);
            }
            if (used_swa && !swa_maskless) {
                built->mask_swa = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, swa_view_len, n_tokens);
                ggml_set_name(built->mask_swa, "mask_swa");
                ggml_set_input(built->mask_swa);
            }
            if (maskless_causal) {
                built->causal_kv_start = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tree_mode ? (1 + 2 * n_tokens) : 1);
                ggml_set_name(built->causal_kv_start, "causal_kv_start");
                ggml_set_input(built->causal_kv_start);
            }

            auto ensure_feat_idx = [&]() -> ggml_tensor * {
                if (built->feat_idxs.empty()) built->feat_idxs.assign((size_t)n_cap, nullptr);
                if (!built->feat_idxs[0]) {
                    built->feat_idxs[0] = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
                    ggml_set_name(built->feat_idxs[0], "feat_idxs");
                    ggml_set_input(built->feat_idxs[0]);
                }
                return built->feat_idxs[0];
            };
            const bool can_cap_here = is_last && want_capture && cache_.target_feat && n_cap > 0 && feat_cap > 0;
            if (can_cap_here) {
                for (int k = 0; k < n_cap; ++k) {
                    const int cap_il = cache_.capture_layer_ids[k] + capture_shift;
                    if (cap_il < 0 || cap_il >= sh.layer_begin) continue;
                    const int feat_slot = reverse_capture ? (n_cap - 1 - k) : k;
                    ggml_tensor * rc_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_tokens);
                    char rnm[64];
                    std::snprintf(rnm, sizeof(rnm), "remote_cap_in_%d", feat_slot);
                    ggml_set_name(rc_in, rnm);
                    ggml_set_input(rc_in);
                    built->remote_cap_ins.push_back(rc_in);
                    built->remote_cap_in_slots.push_back(feat_slot);
                    mg_append_feature_capture(ctx, gf, cache_.target_feat, feat_cap,
                                              n_cap, feat_slot, rc_in, ensure_feat_idx(), hidden);
                }
            }

            for (int il = sh.layer_begin; il < sh.layer_end; ++il) {
                const auto & L = w_.layers[il];

                if (want_capture && cache_.target_feat && n_cap > 0 && feat_cap > 0) {
                    for (int k = 0; k < n_cap; ++k) {
                        if (cache_.capture_layer_ids[k] + capture_shift != il) continue;
                        const int feat_slot = reverse_capture ? (n_cap - 1 - k) : k;
                        ggml_tensor * cur_2d = ggml_reshape_2d(ctx, cur, hidden, n_tokens);
                        if (can_cap_here) {
                            mg_append_feature_capture(ctx, gf, cache_.target_feat, feat_cap,
                                                      n_cap, feat_slot, cur_2d, ensure_feat_idx(), hidden);
                        } else if (!is_last) {
                            ggml_tensor * cap_out = ggml_cont(ctx, cur_2d);
                            char cnm[64];
                            std::snprintf(cnm, sizeof(cnm), "remote_cap_out_%d", feat_slot);
                            ggml_set_name(cap_out, cnm);
                            ggml_set_output(cap_out);
                            built->remote_cap_outs.push_back(cap_out);
                            built->remote_cap_slots.push_back(feat_slot);
                            ggml_build_forward_expand(gf, cap_out);
                        }
                        break;
                    }
                }

                MuseQkvProj p = mg_project_qkv_gate(ctx, sh.backend, w_, L, cur, built->positions,
                                                    n_tokens, use_weight_stacks, env_qkv_4way, norm_unfused);
                ggml_tensor * K2d = ggml_view_2d(ctx, p.K, D * Hk, n_tokens, p.K->nb[2], 0);
                ggml_tensor * V2d = ggml_view_2d(ctx, p.V, D * Hk, n_tokens, p.V->nb[2], 0);
                ggml_tensor * layer_kv_idxs = L.is_swa ? built->kv_idxs_swa : built->kv_idxs;
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache_.k[il], K2d, layer_kv_idxs));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache_.v[il], V2d, layer_kv_idxs));

                const int view_len = L.is_swa ? swa_view_len : full_view_len;
                const size_t kv_row_bytes = ggml_row_size(cache_.k[il]->type, D * Hk);
                const size_t head_bytes   = ggml_row_size(cache_.k[il]->type, D);
                ggml_tensor * K_full = ggml_view_3d(ctx, cache_.k[il], D, view_len, Hk, kv_row_bytes, head_bytes, 0);
                ggml_tensor * V_full = ggml_view_3d(ctx, cache_.v[il], D, view_len, Hk, kv_row_bytes, head_bytes, 0);

                ggml_tensor * Qfa = ggml_permute(ctx, p.Q, 0, 2, 1, 3);
                const bool layer_maskless = L.is_swa ? swa_maskless : maskless_causal;
                ggml_tensor * mask = L.is_swa ? built->mask_swa : built->mask_full;
                ggml_tensor * attn = ggml_flash_attn_ext(
                    ctx, Qfa, K_full, V_full, layer_maskless ? nullptr : mask,
                    1.0f / std::sqrt((float)D), 0.0f, 0.0f);
                if (layer_maskless) {
                    attn->op_params[4] = 0x43415553;
                    attn->op_params[5] = 0;
                    attn->op_params[8] = L.is_swa ? win : 0;
                    attn->src[6] = built->causal_kv_start;
                }
                cur = mg_finish_attn_and_ffn(ctx, sh.backend, w_, L, cur,
                                             ggml_reshape_2d(ctx, attn, q_dim, n_tokens),
                                             p.gate, n_tokens, use_weight_stacks, norm_unfused);
            }

            if (!is_last) {
                ggml_tensor * hout = ggml_cont(ctx, cur);
                ggml_set_name(hout, "shard_hidden_out");
                ggml_set_output(hout);
                built->hidden_out = hout;
                ggml_build_forward_expand(gf, hout);
            } else if (out_mode != MuseStepOutputMode::None) {
                ggml_tensor * last_hidden = (n_tokens > 1 && out_mode == MuseStepOutputMode::LastLogits)
                    ? ggml_view_2d(ctx, cur, hidden, 1, cur->nb[1], (size_t)(n_tokens - 1) * cur->nb[1])
                    : cur;
                mg_build_lm_head(ctx, gf, w_, last_hidden, norm_unfused,
                                 out_mode == MuseStepOutputMode::AllArgmax,
                                 built->logits, built->argmax_t);
            }

            if (!sh.shared_step_alloc) {
                sh.shared_step_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(sh.backend));
                if (!sh.shared_step_alloc) return false;
            }
            collect_graph_owned_tensors(gf, built->owned_tensors);
            if (!rebind_shared_graph(sh.shared_step_alloc, gf, built->owned_tensors)) {
                std::fprintf(stderr, "[muse-glimmer] graph alloc failed (shard=%zu n=%d kv_start=%d kv_len=%d)\n",
                             si, n_tokens, kv_start, kv_len);
                sh.active_step_graph = nullptr;
                return false;
            }
            gf->uid = ggml_graph_next_uid();
            built->snapshot_node_ptrs();
            sh.active_step_graph = built.get();

            if (sh.step_graphs.size() >= kMaxStepGraphs) {
                if (sh.active_step_graph == sh.step_graphs.front().get()) sh.active_step_graph = nullptr;
                if (last_step_graph_ == sh.step_graphs.front().get()) last_step_graph_ = nullptr;
                sh.step_graphs.erase(sh.step_graphs.begin());
            }
            sg = built.get();
            sh.step_graphs.push_back(std::move(built));
        } else if (sh.active_step_graph != sg) {
            bool ptrs_changed = false;
            if (!rebind_shared_graph(sh.shared_step_alloc, sg->gf, sg->owned_tensors, &ptrs_changed)) {
                std::fprintf(stderr, "[muse-glimmer] graph realloc failed (shard=%zu n=%d)\n", si, n_tokens);
                sh.active_step_graph = nullptr;
                return false;
            }
            if (ptrs_changed || sg->node_ptrs_changed()) {
                sg->gf->uid = ggml_graph_next_uid();
                sg->snapshot_node_ptrs();
            }
            sh.active_step_graph = sg;
        }

        const size_t stage_need =
            (is_first ? sizeof(float) * (size_t)hidden * n_tokens : 0)
            + sizeof(int32_t) * (size_t)n_tokens
            + sizeof(int64_t) * (size_t)n_tokens * (size_t)(2 + (want_capture ? n_cap : 0))
            + (sg->mask_full ? sizeof(ggml_fp16_t) * (size_t)full_view_len * n_tokens : 0)
            + (sg->mask_swa ? sizeof(ggml_fp16_t) * (size_t)swa_view_len * n_tokens : 0)
            + (sg->causal_kv_start ? sizeof(int32_t) * (size_t)(1 + 2 * n_tokens) : 0)
            + 4096;
        sh.step_io_stage.reserve(sh.backend, stage_need);
        sh.step_io_stage.reset();

        if (is_first) {
            t_step1 = std::chrono::steady_clock::now();
            sh.step_io_stage.set(sh.backend, sg->inp, embed, 0, sizeof(float) * (size_t)hidden * n_tokens);
        } else {
            ggml_backend_synchronize(shards_[si - 1]->backend);
            ggml_backend_tensor_copy(prev_sg->hidden_out, sg->inp);
        }
        if (is_last && !pending_remote_caps.empty()) {
            for (size_t rj = 0; rj < sg->remote_cap_ins.size(); ++rj) {
                const int want_slot = sg->remote_cap_in_slots[rj];
                for (const auto & pc : pending_remote_caps) {
                    if (pc.first == want_slot) {
                        ggml_backend_tensor_copy(pc.second, sg->remote_cap_ins[rj]);
                        break;
                    }
                }
            }
        }
        sh.step_io_stage.set(sh.backend, sg->positions, pos.data(), 0, sizeof(int32_t) * (size_t)n_tokens);
        sh.step_io_stage.set(sh.backend, sg->kv_idxs, idxs.data(), 0, sizeof(int64_t) * (size_t)n_tokens);
        sh.step_io_stage.set(sh.backend, sg->kv_idxs_swa, idxs_swa.data(), 0, sizeof(int64_t) * (size_t)n_tokens);
        if (want_capture && !sg->feat_idxs.empty() && sg->feat_idxs[0] && !fidx.empty()) {
            sh.step_io_stage.set(sh.backend, sg->feat_idxs[0], fidx.data(), 0,
                                 sizeof(int64_t) * (size_t)n_tokens);
        }

        if (sg->mask_full) {
            std::vector<ggml_fp16_t> m((size_t)full_view_len * n_tokens, neg_inf_h);
            for (int row = 0; row < n_tokens; ++row) {
                if (tree_mode) {
                    const int end_pre = std::min(full_view_len, kv_start);
                    for (int col = 0; col < end_pre; ++col) m[(size_t)row * full_view_len + col] = zero_h;
                    for (int j = 0; j < n_tokens; ++j) {
                        if (tree->visibility[(size_t)row * n_tokens + j] && kv_start + j < full_view_len) {
                            m[(size_t)row * full_view_len + kv_start + j] = zero_h;
                        }
                    }
                } else {
                    const int last_visible = kv_start + row;
                    const int end_col = std::min(full_view_len, last_visible + 1);
                    for (int col = 0; col < end_col; ++col) {
                        m[(size_t)row * full_view_len + col] = zero_h;
                    }
                }
            }
            sh.step_io_stage.set(sh.backend, sg->mask_full, m.data(), 0, sizeof(ggml_fp16_t) * m.size());
        }
        if (sg->mask_swa) {
            std::vector<ggml_fp16_t> m((size_t)swa_view_len * (size_t)n_tokens, neg_inf_h);
            for (int row = 0; row < n_tokens; ++row) {
                if (tree_mode) {
                    const int q_depth = (row == 0) ? 0 : tree->depths[row - 1];
                    const int first_visible = std::max(0, kv_start + q_depth - win + 1);
                    for (int abs_col = first_visible; abs_col < kv_start; ++abs_col) {
                        const int slot = abs_col % swa_cap;
                        if (slot < swa_view_len) m[(size_t)row * swa_view_len + slot] = zero_h;
                    }
                    for (int j = 0; j < n_tokens; ++j) {
                        if (tree->visibility[(size_t)row * n_tokens + j]) {
                            const int slot = (kv_start + j) % swa_cap;
                            if (slot < swa_view_len) m[(size_t)row * swa_view_len + slot] = zero_h;
                        }
                    }
                } else {
                    const int last_visible = kv_start + row;
                    const int first_visible = std::max(0, last_visible - win + 1);
                    for (int abs_col = first_visible; abs_col <= last_visible; ++abs_col) {
                        const int slot = abs_col % swa_cap;
                        if (slot < swa_view_len) {
                            m[(size_t)row * swa_view_len + slot] = zero_h;
                        }
                    }
                }
            }
            sh.step_io_stage.set(sh.backend, sg->mask_swa, m.data(), 0, sizeof(ggml_fp16_t) * m.size());
        }
        if (sg->causal_kv_start) {
            if (tree_mode) {
                std::vector<int32_t> cs_buf((size_t)(1 + 2 * n_tokens), 0);
                cs_buf[0] = kv_start;
                for (int row = 0; row < n_tokens; ++row) {
                    uint32_t tmask = 0u;
                    for (int j = 0; j < n_tokens; ++j) {
                        if (tree->visibility[(size_t)row * n_tokens + j]) tmask |= (1u << j);
                    }
                    cs_buf[(size_t)(1 + row)] = (int32_t) tmask;
                    cs_buf[(size_t)(1 + n_tokens + row)] = (row == 0) ? 0 : tree->depths[row - 1];
                }
                sh.step_io_stage.set(sh.backend, sg->causal_kv_start, cs_buf.data(), 0, sizeof(int32_t) * cs_buf.size());
            } else {
                const int32_t causal_start = kv_start;
                sh.step_io_stage.set(sh.backend, sg->causal_kv_start, &causal_start, 0, sizeof(causal_start));
            }
        }

        ggml_status st;
        {
            ScopedCudaGraphOverrides graph_scope(
                /*disable_graphs=*/no_graphs,
                /*mmvq_max_ncols=*/0,
                /*skip_property_check=*/(!no_graphs && sg->gf && sg->gf->uid != 0));
            static const bool muse_smq_on = []() {
                const char * e = std::getenv("LUCE_MUSE_SMQ_Q4K");
                return !(e && e[0] == '0' && e[1] == '\0');
            }();
            const bool smq_on = muse_smq_on && n_tokens >= 9 && n_tokens <= 32;
            if (smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
            st = ggml_backend_graph_compute(sh.backend, sg->gf);
            if (smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
        }
        if (st != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "[muse-glimmer] graph compute failed (shard=%zu status=%d)\n", si, (int)st);
            return false;
        }

        if (!is_last) {
            prev_sg = sg;
            for (size_t cj = 0; cj < sg->remote_cap_outs.size(); ++cj) {
                pending_remote_caps.emplace_back(sg->remote_cap_slots[cj], sg->remote_cap_outs[cj]);
            }
        } else {
            final_sg = sg;
            last_step_graph_ = sg;
        }
    }

    if (step_debug) {
        auto t_step2 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[muse-step-debug] n=%d kv_start=%d build_alloc=%.2fms compute=%.2fms\n",
                     n_tokens, kv_start,
                     std::chrono::duration<double, std::milli>(t_step1 - t_step0).count(),
                     std::chrono::duration<double, std::milli>(t_step2 - t_step1).count());
    }
    if (final_out_mode == MuseStepOutputMode::AllArgmax && final_sg && final_sg->argmax_t) {
        all_argmax->resize((size_t)n_tokens);
        ggml_backend_tensor_get(final_sg->argmax_t, all_argmax->data(), 0,
                                sizeof(int32_t) * all_argmax->size());
    } else if (final_sg && final_sg->logits && !skip_host_logits_readback) {
        out_logits.resize((size_t)vocab);
        ggml_backend_tensor_get(final_sg->logits, out_logits.data(), 0,
                                sizeof(float) * (size_t)vocab);
        if (all_logits) {
            all_logits->resize((size_t)vocab * (size_t)n_tokens);
            ggml_backend_tensor_get(final_sg->logits, all_logits->data(), 0,
                                    sizeof(float) * all_logits->size());
        }
    }

    return true;
}

bool MuseGlimmerBackend::do_verify_device_logits(const std::vector<int32_t> & tokens, int base_pos) {
    if (tokens.empty()) return false;
    std::vector<float> embed(tokens.size() * (size_t)w_.n_embd), dummy;
    return w_.embedder.embed(tokens.data(), (int)tokens.size(), embed.data()) &&
           do_step(embed.data(), (int)tokens.size(), base_pos, dummy, base_pos, &dummy, nullptr, true, true);
}

bool MuseGlimmerBackend::do_verify_tree_argmax(const std::vector<int32_t> & tokens,
                                               const luce::common::DDTree & tree,
                                               int base_pos, std::vector<int32_t> & out_argmax) {
    if (tokens.empty()) return false;
    std::vector<float> embed(tokens.size() * (size_t)w_.n_embd), dummy;
    return w_.embedder.embed(tokens.data(), (int)tokens.size(), embed.data()) &&
           do_step(embed.data(), (int)tokens.size(), base_pos, dummy, base_pos, nullptr, &out_argmax, false, false, &tree);
}

bool MuseGlimmerBackend::do_verify_tree_device_logits(const std::vector<int32_t> & tokens,
                                                      const luce::common::DDTree & tree, int base_pos) {
    if (tokens.empty()) return false;
    std::vector<float> embed(tokens.size() * (size_t)w_.n_embd), dummy;
    return w_.embedder.embed(tokens.data(), (int)tokens.size(), embed.data()) &&
           do_step(embed.data(), (int)tokens.size(), base_pos, dummy, base_pos, &dummy, nullptr, true, true, &tree);
}

bool MuseGlimmerBackend::read_verify_row(int row, std::vector<float> & out) {
    if (!last_step_graph_ || !last_step_graph_->logits || row < 0 || row >= last_step_graph_->n_tokens) return false;
    out.resize((size_t)w_.n_vocab);
    const size_t row_bytes = sizeof(float) * (size_t)w_.n_vocab;
    ggml_backend_tensor_get(last_step_graph_->logits, out.data(), (size_t)row * row_bytes, row_bytes);
    return true;
}

int32_t MuseGlimmerBackend::sample_verify_row(int row, const SamplerCfg & cfg,
                                              const std::vector<int32_t> & hist,
                                              std::mt19937_64 & rng,
                                              std::vector<float> & fallback_buf) {
    return last_step_graph_
        ? mg_sample_or_argmax_row(backend_, last_step_graph_->logits, row, w_.n_vocab, cfg, hist, rng, fallback_buf)
        : -1;
}

// ── Embed helper ───────────────────────────────────────────────────────

bool MuseGlimmerBackend::embed_one(int32_t tok, std::vector<float> & embed_buf) {
    const int hidden = w_.n_embd;
    embed_buf.resize((size_t)hidden);
    return w_.embedder.embed(&tok, 1, embed_buf.data());
}

// ── Prefill ────────────────────────────────────────────────────────────

int MuseGlimmerBackend::do_prefill(const std::vector<int32_t> & tokens,
                                    const DaemonIO & io, int kv_offset,
                                    int snap_slot, int snap_pos,
                                    const MuseGlimmerImageRows * images,
                                    const std::vector<int32_t> * key_tokens) {
    const int hidden = w_.n_embd;
    const int total  = (int)tokens.size();
    const int chunk  = std::max(1, cfg_.chunk);
    const int total_end = kv_offset + total;
    const int feat_cap = cache_.target_feat_cap > 0 ? cache_.target_feat_cap : 0;
    int committed = kv_offset;

    std::vector<float> embed_buf((size_t)chunk * hidden);

    for (int start = 0; start < total; ) {
        if (io.is_cancelled()) break;
        int n = std::min(chunk, total - start);
        const int chunk_start = kv_offset + start;
        if (snap_slot >= 0 && snap_pos > chunk_start && snap_pos < chunk_start + n) {
            n = snap_pos - chunk_start;
        }

        if (!w_.embedder.embed(tokens.data() + start, n, embed_buf.data())) {
            return -1;
        }
        if (images) {
            images->overwrite(embed_buf.data(), chunk_start, n, hidden);
        }

        std::vector<float> logits;
        const bool is_last_chunk = (start + n >= total);
        const int chunk_end = chunk_start + n;
        const bool need_feat_tail = (chunk_end > total_end - feat_cap);
        const bool need_feat_snap = (snap_slot >= 0 && snap_pos > 0 &&
                                     chunk_start < snap_pos && chunk_end > snap_pos - feat_cap);
        const bool capture = cache_.target_feat && feature_mirror_.target_feat &&
                             (feat_cap <= 0 || need_feat_tail || need_feat_snap);
        const int capture_base = capture ? chunk_start : -1;
        if (!do_step(embed_buf.data(), n, chunk_start, logits, capture_base,
                     nullptr, nullptr, is_last_chunk)) {
            return -1;
        }
        if (capture_base >= 0 && !draft_parked_ && feature_mirror_owning_) {
            draft_feature_mirror_sync_range(cache_.target_feat, cache_.target_feat_cap,
                                            feature_mirror_, chunk_start, n);
        }
        committed = chunk_end;
        cache_.cur_pos = committed;
        if ((int)live_kv_tokens_.size() == chunk_start) {
            if (key_tokens && (int)key_tokens->size() >= chunk_end) {
                live_kv_tokens_.insert(live_kv_tokens_.end(),
                                       key_tokens->begin() + chunk_start,
                                       key_tokens->begin() + chunk_end);
                live_kv_valid_ = true;
            } else if (!images) {
                live_kv_tokens_.insert(live_kv_tokens_.end(),
                                       tokens.begin() + start,
                                       tokens.begin() + start + n);
                live_kv_valid_ = true;
            } else {
                live_kv_valid_ = false;
            }
        } else {
            live_kv_valid_ = false;
        }
        if (is_last_chunk) {
            last_logits_ = std::move(logits);
        }
        if (snap_slot >= 0 && committed == snap_pos) {
            if (snapshot_save(snap_slot)) {
                std::fprintf(stderr, "[muse-glimmer] inline-snap slot=%d cur_pos=%d\n",
                             snap_slot, snap_pos);
            }
        }
        start += n;
    }

    return committed;
}

// ── Decode ─────────────────────────────────────────────────────────────

bool MuseGlimmerBackend::do_decode(int committed, std::vector<int32_t> & out_tokens,
                                    const DaemonIO & io, ThinkingBudget & budget,
                                    bool & forced_close) {
    std::vector<float> logits, embed_buf;
    MuseLoopGuard guard;
    while (budget.remaining() > 0) {
        if (last_logits_.empty()) return false;
        logits = std::move(last_logits_);
        int32_t next = sample_host_logits(logits, w_.n_vocab, sampler_, out_tokens, sampler_rng_);
        budget.arm_loop_close();
        next = budget.apply(next).token;
        forced_close = budget.forced_close();
        out_tokens.push_back(next);
        io.emit(next);
        cache_.last_tok = next;
        if (guard.observe(next, out_tokens, budget, committed, "Muse AR loop")) break;
        if (io.is_cancelled() || next == w_.eos_id || next == w_.eot_id || budget.remaining() <= 0) break;
        if (!embed_one(next, embed_buf) || !do_step(embed_buf.data(), 1, committed, logits)) return false;
        cache_.cur_pos = ++committed;
        if (live_kv_valid_) live_kv_tokens_.push_back(next);
        last_logits_ = std::move(logits);
    }
    return true;
}

// ── Speculative decode (DFlash2) ───────────────────────────────────────

bool MuseGlimmerBackend::do_spec_decode(int committed, int32_t last_tok,
                                         std::vector<int32_t> & out_tokens,
                                         const DaemonIO & io,
                                         ThinkingBudget & budget,
                                         float * accept_rate_out) {
    const int hidden = w_.n_embd;
    DFlashTarget * target = dflash_target_;
    const int q_len = dw_.block_size;
    AdaptiveSpecWidth width_controller(
        q_len, 2, adaptive_spec_width_globally_enabled());

    StepGraph draft_sg;
    struct StepGraphGuard { StepGraph & sg; ~StepGraphGuard() { step_graph_destroy(sg); } } sg_guard{draft_sg};
    static const bool muse_smq_q4k = [] { const char * e = std::getenv("LUCE_MUSE_SMQ_Q4K"); return !(e && e[0] == '0' && e[1] == '\0'); }();
    static const bool no_graphs_d  = std::getenv("LUCE_MUSE_NO_GRAPHS") != nullptr;

    std::vector<float>   noise_embed((size_t)hidden * q_len), local_hidden;
    std::vector<int32_t> noise_ids(q_len), draft_tok(q_len), target_tok(q_len), pos_q(q_len), pos_k;
    ggml_tensor * draft_hidden_t = nullptr;
    bool local_hidden_ready = false;
    auto ensure_local_hidden = [&]() {
        if (!local_hidden_ready && draft_hidden_t) {
            local_hidden.resize((size_t)hidden * q_len);
            ggml_backend_tensor_get(draft_hidden_t, local_hidden.data(), 0, sizeof(float) * local_hidden.size());
            local_hidden_ready = true;
        }
    };

    bool used_tree_any = false;
    int n_generated = 0, n_draft_steps = 0, n_accept_sum = 0, n_offered_sum = 0;
    auto t_dec0 = std::chrono::steady_clock::now();
    MuseLoopGuard guard;
    bool degenerate_stop = false;

    const bool spec_debug = std::getenv("LUCE_MUSE_SPEC_DEBUG") != nullptr;
    double t_draft_sum = 0.0, t_verify_sum = 0.0;
    int t_draft_n = 0;
    auto log_spec_stats = [&](const char * tag) {
        const double decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        const int total_pos = std::max(1, n_offered_sum);
        if (spec_debug && tag[0] == '\0') {
            std::fprintf(stderr, "[muse-spec-timing] steps=%d draft=%.2fms verify=%.2fms per_step\n",
                         std::max(1, t_draft_n), 1000.0 * t_draft_sum / std::max(1, t_draft_n),
                         1000.0 * t_verify_sum / std::max(1, t_draft_n));
        }
        std::fprintf(stderr, "[muse-glimmer-spec]%s tokens=%d time=%.3f s speed=%.2f tok/s "
                     "steps=%d accepted=%d/%d (%.1f%%) avg_commit=%.2f tree=%d\n",
                     tag, n_generated, decode_s, n_generated > 0 ? n_generated / decode_s : 0.0,
                     n_draft_steps, n_accept_sum, total_pos, 100.0 * (double)n_accept_sum / (double)total_pos,
                     n_draft_steps > 0 ? (double)n_generated / (double)n_draft_steps : 0.0,
                     used_tree_any ? 1 : 0);
        if (accept_rate_out) *accept_rate_out = (float)(n_accept_sum / (double)total_pos);
    };
    constexpr int DRAFT_CTX_MAX_DEFAULT = 2048;
    static const bool draft_kv_on = [] {
        const char * e = std::getenv("LUCE_DRAFT_KV");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    bool use_draft_kv = draft_kv_on && feature_mirror_.target_feat != nullptr;
    if (use_draft_kv && draft_kv_.gf && draft_kv_.built_for != (const void *)&dw_) draft_kv_free(draft_kv_);
    if (use_draft_kv && !draft_kv_.gf) {
        const int kv_cap = std::min(feature_mirror_.cap, dw_.swa_window > 0 ? dw_.swa_window : 2048);
        if (!draft_kv_init(draft_kv_, dw_, draft_backend_, kv_cap, nullptr, dw_.block_size)) {
            draft_kv_free(draft_kv_);
            use_draft_kv = false;
            std::fprintf(stderr, "[muse-glimmer-spec] draft-kv init failed; legacy path\n");
        }
    }
    if (use_draft_kv) draft_kv_reset(draft_kv_);
    std::vector<float> mask_embed((size_t)hidden);
    const int32_t mask_id = target->mask_token_id();
    if (!target->embed_tokens(&mask_id, 1, mask_embed.data())) {
        std::fprintf(stderr, "[muse-glimmer-spec] noise embed failed\n");
        return false;
    }
    for (int i = 1; i < q_len; i++) {
        std::memcpy(noise_embed.data() + (size_t)i * hidden, mask_embed.data(), sizeof(float) * (size_t)hidden);
    }
    if (use_draft_kv && q_len > 1) {
        ggml_backend_tensor_set(draft_kv_.inp_embed, noise_embed.data() + (size_t)hidden,
                                sizeof(float) * (size_t)hidden, sizeof(float) * (size_t)hidden * (size_t)(q_len - 1));
    }
    while (budget.remaining() > 0) {
        const int need_commit_budget = budget.remaining();
        local_hidden_ready = false;
        draft_hidden_t = nullptr;

        if (budget.needs_ar_tail(q_len)) {
            std::fprintf(stderr,
                "[budget-hook] muse-glimmer spec tail-off at committed=%d "
                "(remaining=%d) — closing thinking on AR, then resuming spec\n",
                committed, need_commit_budget);
            int32_t candidate = last_tok;
            bool ar_stop = false;
            while (budget.remaining() > 0) {
                budget.arm_loop_close();
                const int32_t tok = budget.apply(candidate).token;
                out_tokens.push_back(tok);
                io.emit(tok);
                cache_.last_tok = tok;
                n_generated++;
                if (guard.observe(tok, out_tokens, budget, committed, "Muse AR loop")) { ar_stop = true; break; }
                if (io.is_cancelled() || tok == w_.eos_id || tok == w_.eot_id || budget.remaining() <= 0) { ar_stop = true; break; }

                std::vector<float> emb, logits;
                const int cap_base = (cache_.target_feat && feature_mirror_.target_feat) ? committed : -1;
                if (!embed_one(tok, emb) || !do_step(emb.data(), 1, committed, logits, cap_base)) return false;
                if (cap_base >= 0 && feature_mirror_owning_) {
                    draft_feature_mirror_sync_range(cache_.target_feat, cache_.target_feat_cap, feature_mirror_, committed, 1);
                }
                cache_.cur_pos = ++committed;
                if (live_kv_valid_) live_kv_tokens_.push_back(tok);
                last_logits_ = std::move(logits);
                candidate = last_tok = sample_host_logits(last_logits_, w_.n_vocab, sampler_, out_tokens, sampler_rng_);
                if (budget.settled()) break;
            }
            if (ar_stop || budget.remaining() <= 0) {
                log_spec_stats(" tail-off-stats");
                io.emit(-1);
                return true;
            }
            continue;
        }

        // 1. Noise input: [last_tok, MASK, ..., MASK].
        noise_ids[0] = last_tok;
        for (int i = 1; i < q_len; i++) noise_ids[i] = target->mask_token_id();
        if (!target->embed_tokens(noise_ids.data(), 1, noise_embed.data())) return false;

        // 2. Draft compute
        const int ring_cap = feature_mirror_.cap;
        const int draft_ctx = std::min(committed, std::min(ring_cap, std::max(DRAFT_CTX_MAX_DEFAULT, cfg_.draft_ctx_max)));
        int mirror_slot0 = 0;
        const bool use_mirror_view = draft_feature_mirror_can_view(feature_mirror_, committed, draft_ctx, mirror_slot0);

        auto t_draft0 = std::chrono::steady_clock::now();
        if (use_draft_kv) {
            draft_io_stage_.reserve(draft_backend_, sizeof(float) * (size_t)hidden + 65536);
            draft_io_stage_.reset();
            if (!draft_kv_begin_step(draft_kv_, dw_, draft_backend_, feature_mirror_, committed,
                                     0, 0, false, &draft_io_stage_)) return false;
            draft_io_stage_.set(draft_backend_, draft_kv_.inp_embed, noise_embed.data(), 0, sizeof(float) * (size_t)hidden);
            ggml_status st;
            {
                ScopedCudaGraphOverrides dscope(no_graphs_d, 0, !no_graphs_d);
                if (muse_smq_q4k) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
                st = ggml_backend_graph_compute(draft_backend_, draft_kv_.gf);
                if (muse_smq_q4k) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
            }
            if (st != GGML_STATUS_SUCCESS) return false;
            draft_hidden_t = draft_kv_.hidden_states;
        } else {
            if (!build_draft_step(draft_sg, dw_, nullptr, draft_backend_, draft_ctx,
                                  use_mirror_view ? &feature_mirror_ : nullptr, committed,
                                  std::min(ring_cap, std::max(DRAFT_CTX_MAX_DEFAULT, cfg_.draft_ctx_max)))) return false;
            if (!use_mirror_view &&
                !copy_feature_ring_range_to_tensor(feature_mirror_, draft_sg.target_hidden_cat, committed - draft_ctx, draft_ctx)) return false;
            ggml_backend_tensor_set(draft_sg.inp_embed, noise_embed.data(), 0, sizeof(float) * noise_embed.size());
            pos_k.resize((size_t)draft_ctx + q_len);
            for (int i = 0; i < q_len; i++) pos_q[i] = draft_ctx + i;
            for (int i = 0; i < draft_ctx + q_len; i++) pos_k[i] = i;
            ggml_backend_tensor_set(draft_sg.positions, pos_q.data(), 0, sizeof(int32_t) * pos_q.size());
            ggml_backend_tensor_set(draft_sg.positions_k, pos_k.data(), 0, sizeof(int32_t) * pos_k.size());
            ggml_status st;
            {
                ScopedCudaGraphOverrides graph_scope(/*disable_graphs=*/true);
                st = ggml_backend_graph_compute(draft_backend_, draft_sg.gf);
            }
            if (st != GGML_STATUS_SUCCESS) return false;
            draft_hidden_t = draft_sg.hidden_states;
            ensure_local_hidden();
        }
        if (spec_debug) {
            t_draft_sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_draft0).count();
            t_draft_n++;
        }

        // 3. Project draft hidden -> candidate tree or chain.
        bool used_selector = false, used_tree = false;
        DDTree draft_tree;
        std::vector<int> tree_accepted;
        static const bool tree_enabled     = [] { const char * e = std::getenv("LUCE_MUSE_TREE"); return !(e && e[0] == '0' && e[1] == '\0'); }();
        static const int  tree_budget_env  = [] { const char * e = std::getenv("LUCE_MUSE_TREE_BUDGET"); return e ? std::clamp(std::atoi(e), 1, 31) : 15; }();
        static const bool tree_chain_seed  = [] { const char * e = std::getenv("LUCE_MUSE_TREE_CHAIN_SEED"); return e && e[0] == '1'; }();
        static const float tree_score_temp = [] { const char * e = std::getenv("LUCE_MUSE_TREE_SCORE_TEMP"); return e ? (float)std::atof(e) : 1.0f; }();
        static const bool disable_selector = std::getenv("LUCE_MUSE_NO_SELECTOR") != nullptr;
        static const bool scaled_sel       = std::getenv("LUCE_MUSE_SELECTOR_SCALED_LOGITS") != nullptr;
        static const bool suffix_tree_on   = [] { const char * e = std::getenv("LUCE_MUSE_SUFFIX_TREE"); return !(e && e[0] == '0' && e[1] == '\0'); }();

        if (!disable_selector && dw_.selector.enabled && q_len > 1) {
            if (use_draft_kv && draft_backend_ == backend_ && w_.output && w_.output->buffer &&
                !ggml_backend_buft_is_meta(ggml_backend_buffer_get_type(w_.output->buffer))) {
                const float sel_scale = scaled_sel ? w_.logit_scale : 1.0f, sel_cap = scaled_sel ? w_.softcap : 0.0f;
                if (muse_smq_q4k) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
                if (tree_enabled) {
                    std::vector<int32_t> suffix_chain;
                    int suffix_ml = 0;
                    if (suffix_tree_on && live_kv_valid_ && (int)live_kv_tokens_.size() >= 4) {
                        suffix_index_.sync(live_kv_tokens_);
                        suffix_ml = suffix_index_.lookup(live_kv_tokens_, last_tok, q_len - 1, suffix_chain);
                    }
                    used_tree = dflash2_build_tree_device(
                        dflash2_selector_cache_, dw_, draft_backend_, w_.output, draft_kv_.hidden_states,
                        q_len, last_tok, tree_budget_env, tree_chain_seed, tree_score_temp, draft_tree,
                        nullptr, sel_scale, sel_cap, suffix_ml > 0 ? &suffix_chain : nullptr, suffix_ml);
                    used_selector = used_tree;
                    if (used_tree) used_tree_any = true;
                }
                if (!used_tree) {
                    used_selector = dflash2_select_chain_device(
                        dflash2_selector_cache_, dw_, draft_backend_, w_.output, draft_kv_.hidden_states,
                        q_len, last_tok, draft_tok, nullptr, sel_scale, sel_cap);
                }
                if (muse_smq_q4k) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
            }
            if (!used_selector) {
                ensure_local_hidden();
                used_selector = dflash2_select_chain(dw_, draft_backend_, *target, local_hidden.data(), q_len, last_tok, draft_tok);
            }
        }
        if (!used_selector) {
            ensure_local_hidden();
            if (!target->project_hidden_to_tokens(local_hidden.data(), q_len, draft_tok)) return false;
        }
        int verify_width = 0;
        if (used_tree) {
            verify_width = 1 + draft_tree.n_nodes;
            draft_tok.resize((size_t)verify_width);
            draft_tok[0] = last_tok;
            for (int ti = 0; ti < draft_tree.n_nodes; ++ti) draft_tok[(size_t)(ti + 1)] = draft_tree.token_ids[(size_t)ti];
        } else {
            draft_tok[0] = last_tok;
            verify_width = width_controller.next_width(q_len);
            if (const char * vw_env = std::getenv("LUCE_MUSE_VERIFY_WIDTH"))
                if (const int v = std::atoi(vw_env); v > 0) verify_width = std::min(verify_width, v);
            if ((int)draft_tok.size() > verify_width) draft_tok.resize((size_t)verify_width);
        }

        // 4. Verify (captures features at capture_base=committed).
        const bool sampled_mode = sampler_.needs_logit_processing();
        int verify_last_tok = -1, accept_n = 1;
        int32_t sampled_next_seed = -1, tree_next_tok = -1;
        auto t_verify0 = std::chrono::steady_clock::now();
        if (used_tree && sampled_mode) {
            if (!do_verify_tree_device_logits(draft_tok, draft_tree, committed)) return false;
            if (spec_debug) t_verify_sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_verify0).count();
            std::vector<int32_t> verify_history = out_tokens;
            verify_history.push_back(last_tok);
            std::vector<float> verify_row_buf;
            int cur_node = 0;
            tree_accepted.push_back(0);
            int32_t stok = sample_verify_row(cur_node, sampler_, verify_history, sampler_rng_, verify_row_buf);
            if (stok < 0) return false;
            while (true) {
                auto it = draft_tree.child_maps[(size_t)cur_node].find(stok);
                if (it == draft_tree.child_maps[(size_t)cur_node].end()) break;
                cur_node = it->second;
                tree_accepted.push_back(cur_node);
                verify_history.push_back(stok);
                stok = sample_verify_row(cur_node, sampler_, verify_history, sampler_rng_, verify_row_buf);
                if (stok < 0) break;
            }
            accept_n = (int)tree_accepted.size();
            sampled_next_seed = stok;
        } else if (used_tree) {
            if (!do_verify_tree_argmax(draft_tok, draft_tree, committed, target_tok)) return false;
            if (spec_debug) t_verify_sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_verify0).count();
            tree_accepted = follow_verified_tree(draft_tree, target_tok.data(), tree_next_tok);
            accept_n = (int)tree_accepted.size();
        } else if (sampled_mode) {
            if (!do_verify_device_logits(draft_tok, committed)) return false;
            if (spec_debug) t_verify_sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_verify0).count();
            std::vector<int32_t> verify_history = out_tokens;
            std::vector<float> verify_row_buf;
            auto walk = sampled_verify_walk_draws(
                [&](int row, const SamplerCfg & cfg, const std::vector<int32_t> & hist, std::mt19937_64 & rng) {
                    return sample_verify_row(row, cfg, hist, rng, verify_row_buf);
                },
                verify_width, draft_tok.data(), sampler_, verify_history, sampler_rng_, [](int32_t, int) { return false; });
            if (walk.accepted == 0) return false;
            accept_n = walk.accepted;
            sampled_next_seed = walk.bonus >= 0 ? walk.bonus
                : sample_verify_row(verify_width - 1, sampler_, verify_history, sampler_rng_, verify_row_buf);
            if (sampled_next_seed < 0) return false;
        } else {
            if (!target->verify_batch(draft_tok, committed, verify_last_tok, &target_tok)) return false;
            if (spec_debug) t_verify_sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_verify0).count();
            for (int i = 0; i < verify_width - 1 && draft_tok[i + 1] == target_tok[i]; i++) accept_n++;
        }
        width_controller.observe(accept_n, verify_width);
        n_offered_sum += verify_width;
        // The target verify already produced the token after the accepted
        // prefix (target_tok[accept_n-1]). Keep it as the next seed instead of
        // running a separate one-token bonus forward; the next verify batch
        // writes it into KV/features (matches llama.cpp DFlash drafting).
        int commit_n = std::min(accept_n, need_commit_budget);
        if (spec_debug) {
            std::fprintf(stderr, "[muse-spec-step] step=%d ctx=%d accept=%d commit=%d\n",
                         n_draft_steps, draft_ctx, accept_n, commit_n);
        }

        // 6. KV truncation to accepted positions.
        cache_.cur_pos = committed + accept_n;

        // 8. Emit committed tokens
        bool hit_eos = false;
        int emitted = 0;
        for (int i = 0; i < commit_n; i++) {
            const int32_t candidate = used_tree
                ? (tree_accepted[(size_t)i] == 0 ? last_tok : draft_tree.token_ids[(size_t)(tree_accepted[(size_t)i] - 1)])
                : draft_tok[(size_t)i];
            const int32_t tok = budget.apply(candidate).token;
            out_tokens.push_back(tok);
            if (live_kv_valid_) {
                if (tok != candidate) {
                    live_kv_valid_ = false;
                    live_kv_tokens_.clear();
                } else {
                    live_kv_tokens_.push_back(tok);
                }
            }
            io.emit(tok);
            emitted++;
            bool closed_thinking = false;
            if (guard.observe(tok, out_tokens, budget, committed + emitted - 1, "Muse spec loop", &closed_thinking)) {
                degenerate_stop = true;
                break;
            }
            if (closed_thinking || io.is_cancelled()) break;
            if (tok == w_.eos_id || tok == w_.eot_id) { hit_eos = true; break; }
        }
        if (used_tree && emitted > 1) {
            int src_off[32], dst_off[32], n_moves = 0;
            for (int k = 1; k < emitted; ++k) {
                if (tree_accepted[(size_t)k] != k && n_moves < 32) {
                    src_off[n_moves] = tree_accepted[(size_t)k];
                    dst_off[n_moves] = k;
                    ++n_moves;
                }
            }
            if (n_moves > 0) {
                for (size_t si = 0; si < shards_.size(); ++si) {
                    const ShardState & sh = *shards_[si];
                    const bool is_last = (si + 1 == shards_.size());
                    const int sh_layers = sh.layer_end - sh.layer_begin;
                    std::vector<void *> kv_ptrs;
                    std::vector<size_t> kv_rbs;
                    std::vector<int> kv_caps;
                    kv_ptrs.reserve((size_t)sh_layers * 2);
                    kv_rbs.reserve((size_t)sh_layers * 2);
                    kv_caps.reserve((size_t)sh_layers * 2);
                    for (int il = sh.layer_begin; il < sh.layer_end; ++il) {
                        const bool is_swa = (il < (int)w_.layers.size()) ? w_.layers[il].is_swa : (il % 4 != 3);
                        const int cap = is_swa ? cache_.swa_cap : 0;
                        kv_ptrs.push_back(cache_.k[il]->data);
                        kv_rbs.push_back(cache_.k[il]->nb[1]);
                        kv_caps.push_back(cap);
                        kv_ptrs.push_back(cache_.v[il]->data);
                        kv_rbs.push_back(cache_.v[il]->nb[1]);
                        kv_caps.push_back(cap);
                    }
                    void * fp = (is_last && cache_.target_feat) ? cache_.target_feat->data : nullptr;
                    const size_t frb = (is_last && cache_.target_feat) ? cache_.target_feat->nb[1] : 0;
                    const int fcap = is_last ? cache_.target_feat_cap : 0;
                    void * stream = ggml_backend_cuda_enter_stream(sh.backend);
                    if (!muse_compact_kv_and_feat_cuda(kv_ptrs, kv_rbs, kv_caps, fp, frb, fcap,
                                                       committed, src_off, dst_off, n_moves, stream)) {
                        std::fprintf(stderr, "[muse-glimmer-spec] GPU KV compaction failed (shard=%zu)\n", si);
                        step_graph_destroy(draft_sg);
                        return false;
                    }
                }
            }
        }
        // 7. Sync captured features into the mirror (after tree compaction).
        if (feature_mirror_.target_feat && cache_.target_feat && feature_mirror_owning_) {
            draft_feature_mirror_sync_range(cache_.target_feat, cache_.target_feat_cap,
                                            feature_mirror_, committed, emitted);
        }
        committed   += emitted;
        cache_.cur_pos = committed;
        if (emitted > 0) {
            last_tok = sampled_mode ? sampled_next_seed
                     : (used_tree ? target_tok[(size_t)tree_accepted[(size_t)(emitted - 1)]]
                                  : target_tok[(size_t)(emitted - 1)]);
        }
        n_generated += emitted;
        n_accept_sum += std::min(accept_n, emitted);
        n_draft_steps++;
        cache_.last_tok = last_tok;
        if (io.is_cancelled()) break;
        if (hit_eos) break;
        if (degenerate_stop) break;
    }

    log_spec_stats("");
    io.emit(-1);
    return true;
}

bool MuseGlimmerBackend::finish_decode(int committed, int32_t prompt_back,
                                       const GenerateRequest & req,
                                       const DaemonIO & out_io,
                                       GenerateResult & result) {
    if (feature_mirror_owning_ && feature_mirror_.target_feat && cache_.target_feat && !draft_parked_ && committed > 0) {
        draft_feature_mirror_sync_tail(cache_.target_feat, cache_.target_feat_cap, feature_mirror_, committed);
    }
    BudgetHook budget_hook = req.budget_hook;
    ThinkingBudget budget(budget_hook, req.n_gen);
    if (req.n_gen > 0) {
        const auto t_decode0 = std::chrono::steady_clock::now();
        const bool can_spec = !req.force_ar_decode && dflash_target_ && !draft_parked_ &&
            feature_mirror_.target_feat && chain_sampler_spec_capable(sampler_, sampled_verify_switch(true));
        if (can_spec) {
            result.spec_decode_ran = true;
            const int32_t last_tok = last_logits_.empty()
                ? prompt_back
                : sample_host_logits(last_logits_, w_.n_vocab, sampler_, {}, sampler_rng_);
            const bool ok = do_spec_decode(committed, last_tok, result.tokens, out_io, budget, &result.accept_rate);
            result.budget_forced_close = budget.forced_close();
            if (!ok) { result.fail(GenerateErrorCode::BackendSpecific, "spec_decode"); return false; }
        } else {
            if (!do_decode(committed, result.tokens, out_io, budget, result.budget_forced_close)) {
                result.fail(GenerateErrorCode::DecodeFailed);
                return false;
            }
        }
        result.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_decode0).count();
    }
    out_io.emit(-1);
    result.succeed();
    return true;
}

// ── Generate ───────────────────────────────────────────────────────────

void MuseGlimmerBackend::retry_pending_unpark() {
    if ((parked_ && unpark_pending_) || (draft_parked_ && draft_unpark_pending_)) {
        free_drafter();
        if (parked_ && unpark_pending_) (void)unpark(ParkTarget::TargetModel);
        if (draft_parked_ && draft_unpark_pending_ && !parked_) (void)unpark(ParkTarget::DraftModel);
    }
}

GenerateResult MuseGlimmerBackend::generate_impl(const GenerateRequest & req,
                                                  const DaemonIO & io) {
    GenerateResult result;
    if (released_) {
        result.fail(GenerateErrorCode::ModelParked, "muse-glimmer target is released");
        return result;
    }
    retry_pending_unpark();
    if (parked_) { result.fail(GenerateErrorCode::ModelParked); return result; }

    DaemonIO out_io = io.with_token_callback(req.on_token);
    sampler_ = req.sampler;
    if (req.do_sample) sampler_rng_.seed(request_rng_seed(sampler_));

    snapshot_flush_deferred();
    live_kv_tokens_.clear();
    live_kv_valid_ = false;
    cache_.cur_pos = 0;

    MuseGlimmerImageRows image_rows;
    const MuseGlimmerImageRows * images = nullptr;
    const MuseGlimmerImagePrompt * image_prompt = nullptr;
    std::vector<int32_t> image_key;
    if (req.images) {
        image_prompt = dynamic_cast<const MuseGlimmerImagePrompt *>(req.images.get());
        if (!image_prompt || !image_prompt->matches(req.prompt)) {
            result.fail(GenerateErrorCode::BackendSpecific, "image payload does not match prompt tokens");
            return result;
        }
        image_key = image_prompt->cache_key(req.prompt);
        if (image_key.empty()) {
            result.fail(GenerateErrorCode::BackendSpecific, "image payload cache key is empty");
            return result;
        }
        std::string image_error;
        if (!encode_images(*image_prompt, image_rows, image_error, 0)) {
            result.fail(GenerateErrorCode::BackendSpecific, image_error);
            return result;
        }
        images = &image_rows;
    }

    const int snap_slot = (image_prompt && image_prompt->splits_image(req.snap_pos)) ? -1 : req.snap_slot;
    const auto t_prefill0 = std::chrono::steady_clock::now();
    const int committed = do_prefill(req.prompt, out_io, 0,
                                     snap_slot, snap_slot >= 0 ? req.snap_pos : -1,
                                     images, image_prompt ? &image_key : nullptr);
    result.prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prefill0).count();
    if (committed < 0) { result.fail(GenerateErrorCode::PrefillFailed); return result; }
    if (out_io.is_cancelled()) { result.succeed(); return result; }

    finish_decode(committed, req.prompt.back(), req, out_io, result);
    return result;
}

// ── Restore + generate ─────────────────────────────────────────────────

GenerateResult MuseGlimmerBackend::restore_and_generate_impl(
        int slot, const GenerateRequest & req, const DaemonIO & io) {
    GenerateResult result;
    if (released_) {
        result.fail(GenerateErrorCode::ModelParked, "muse-glimmer target is released");
        return result;
    }
    retry_pending_unpark();
    if (parked_) {
        result.fail(GenerateErrorCode::ModelParked, "muse-glimmer target is parked");
        return result;
    }
    DaemonIO out_io = io.with_token_callback(req.on_token);
    if (slot < 0 || slot >= PREFIX_SLOTS || !snapshot_used(slot)) {
        result.fail(GenerateErrorCode::InvalidSnapshotSlot);
        out_io.emit(-1);
        return result;
    }

    MuseGlimmerImageRows image_rows;
    const MuseGlimmerImageRows * images = nullptr;
    const MuseGlimmerImagePrompt * image_prompt = nullptr;
    std::vector<int32_t> image_key;
    const int cand_prefix = (slot == live_slot_) ? cache_.cur_pos : snapshots_[slot].cur_pos;
    if (req.images) {
        image_prompt = dynamic_cast<const MuseGlimmerImagePrompt *>(req.images.get());
        if (!image_prompt || !image_prompt->matches(req.prompt)) {
            result.fail(GenerateErrorCode::BackendSpecific, "image payload does not match prompt tokens");
            return result;
        }
        image_key = image_prompt->cache_key(req.prompt);
        if (image_key.empty()) {
            result.fail(GenerateErrorCode::BackendSpecific, "image payload cache key is empty");
            return result;
        }
        if (image_prompt->splits_image(cand_prefix) ||
            (cand_prefix == (int)req.prompt.size() && cand_prefix > 0 &&
             image_prompt->has_image_from(cand_prefix - 1))) {
            return generate_impl(req, io);
        }
    }

    int prefix_len = 0;
    if (slot == live_slot_) {
        if (cache_.cur_pos > (int)req.prompt.size()) return generate_impl(req, io);
        prefix_len = cache_.cur_pos;
    } else {
        snapshot_flush_deferred();
        const auto & snap = snapshots_[slot];
        if (snap.cur_pos > (int)req.prompt.size()) return generate_impl(req, io);
        if (snap.paged_layout || !snap.ctx || !snap.buf) {
            result.fail(GenerateErrorCode::InvalidSnapshotSlot);
            out_io.emit(-1);
            return result;
        }
        const MuseGlimmerSnapshot * kv_source = &snap;
        if (snap.state_only) {
            const int kv_slot = req.restore_kv_slot;
            if (kv_slot < 0 || kv_slot >= PREFIX_SLOTS || kv_slot == slot || kv_slot == live_slot_) {
                result.fail(GenerateErrorCode::InvalidSnapshotSlot,
                            "state-only snapshot missing restore_kv_slot");
                out_io.emit(-1);
                return result;
            }
            const auto & cand = snapshots_[kv_slot];
            if (!cand.ctx || !cand.buf || cand.paged_layout || cand.state_only ||
                cand.cur_pos < snap.cur_pos) {
                result.fail(GenerateErrorCode::InvalidSnapshotSlot,
                            "state-only snapshot kv source invalid");
                out_io.emit(-1);
                return result;
            }
            kv_source = &cand;
        }
        const int swa_cap = cache_.swa_cap > 0 ? cache_.swa_cap : cache_.max_ctx;
        for (int il = 0; il < cache_.n_layer; ++il) {
            const bool is_swa = (il < (int)w_.layers.size()) ? w_.layers[il].is_swa : (il % 4 != 3);
            const auto & src = is_swa ? snap : *kv_source;
            const int need_rows = is_swa ? snap.swa_rows : snap.cur_pos;
            if (il >= (int)src.k_snap.size() || il >= (int)src.v_snap.size() ||
                !src.k_snap[il] || !src.v_snap[il] ||
                src.k_snap[il]->type != cache_.k[il]->type ||
                src.v_snap[il]->type != cache_.v[il]->type ||
                src.k_snap[il]->ne[1] < need_rows ||
                src.v_snap[il]->ne[1] < need_rows) {
                result.fail(GenerateErrorCode::InvalidSnapshotSlot,
                            "snapshot layer tensor mismatch");
                out_io.emit(-1);
                return result;
            }
        }
        for (size_t si = 0; si < shards_.size(); ++si) {
            const ShardState & sh = *shards_[si];
            auto xfer = pinned_xfer_.scope(sh.backend);
            for (int il = sh.layer_begin; il < sh.layer_end; ++il) {
                const bool is_swa = (il < (int)w_.layers.size()) ? w_.layers[il].is_swa : (il % 4 != 3);
                const size_t row_bytes = cache_.k[il]->nb[1];
                if (is_swa) {
                    const int swa_rows = snap.swa_rows;
                    const int win_start = snap.cur_pos - swa_rows;
                    int done = 0;
                    while (done < swa_rows) {
                        const int ring_pos = (win_start + done) % swa_cap;
                        const int seg = std::min(swa_rows - done, swa_cap - ring_pos);
                        const size_t dev_off = (size_t)ring_pos * row_bytes;
                        const size_t src_off = (size_t)done * row_bytes;
                        const size_t seg_bytes = (size_t)seg * row_bytes;
                        xfer.h2d(cache_.k[il], dev_off,
                                 (const uint8_t *)snap.k_snap[il]->data + src_off, seg_bytes);
                        xfer.h2d(cache_.v[il], dev_off,
                                 (const uint8_t *)snap.v_snap[il]->data + src_off, seg_bytes);
                        done += seg;
                    }
                } else {
                    const size_t bytes = (size_t)snap.cur_pos * row_bytes;
                    xfer.h2d(cache_.k[il], 0, kv_source->k_snap[il]->data, bytes);
                    xfer.h2d(cache_.v[il], 0, kv_source->v_snap[il]->data, bytes);
                }
            }
            if (si + 1 == shards_.size() && snap.feat_snap && cache_.target_feat && snap.feat_rows > 0) {
                transfer_feat_ring(xfer, cache_.target_feat, cache_.target_feat_cap,
                                   snap.feat_snap->data, snap.cur_pos, snap.feat_rows, /*d2h=*/false);
            }
            xfer.finish();
        }
        draft_kv_reset(draft_kv_);
        cache_.cur_pos = snap.cur_pos;
        cache_.last_tok = snap.last_tok;
        live_kv_tokens_ = snap.tokens;
        live_kv_valid_ = (snap.has_tokens && (int)live_kv_tokens_.size() == snap.cur_pos);
        if (!snap.last_logits.empty()) last_logits_ = snap.last_logits;
        else last_logits_.clear();
        prefix_len = snap.cur_pos;
    }
    result.restored_prefix_tokens = prefix_len;

    const int snap_slot = (image_prompt && image_prompt->splits_image(req.snap_pos)) ? -1 : req.snap_slot;
    if (snap_slot >= 0 && req.snap_pos == prefix_len && snapshot_save(snap_slot)) {
        std::fprintf(stderr, "[muse-glimmer] inline-snap slot=%d cur_pos=%d\n", snap_slot, req.snap_pos);
    }

    sampler_ = req.sampler;
    if (req.do_sample) sampler_rng_.seed(request_rng_seed(sampler_));

    if (image_prompt && image_prompt->has_image_from(prefix_len)) {
        std::string image_error;
        if (!encode_images(*image_prompt, image_rows, image_error, prefix_len)) {
            result.fail(GenerateErrorCode::BackendSpecific, image_error);
            return result;
        }
        images = &image_rows;
    }

    if (slot == live_slot_) live_slot_ = -1;

    if (prefix_len < (int)req.prompt.size()) {
        std::vector<int32_t> remaining(req.prompt.begin() + prefix_len, req.prompt.end());
        const auto t_prefill0 = std::chrono::steady_clock::now();
        const int committed = do_prefill(remaining, out_io, prefix_len,
                                         snap_slot, snap_slot >= 0 ? req.snap_pos : -1,
                                         images, image_prompt ? &image_key : nullptr);
        result.prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prefill0).count();
        if (committed < 0) { result.fail(GenerateErrorCode::BackendSpecific, "prefill after restore"); return result; }
    }
    if (out_io.is_cancelled()) { result.succeed(); return result; }

    const int total_committed = (int)req.prompt.size();
    cache_.cur_pos = total_committed;
    if (prefix_len == total_committed && total_committed > 0) {
        cache_.cur_pos = total_committed - 1;
        std::vector<float> embed_buf, logits;
        if (!embed_one(req.prompt.back(), embed_buf) || !do_step(embed_buf.data(), 1, total_committed - 1, logits)) {
            result.fail(GenerateErrorCode::DecodeFailed);
            return result;
        }
        last_logits_ = std::move(logits);
        cache_.cur_pos = total_committed;
    }

    finish_decode(total_committed, req.prompt.back(), req, out_io, result);
    return result;
}

// ── Snapshots ──────────────────────────────────────────────────────────

bool MuseGlimmerBackend::snapshot_save(int slot) {
    if (parked_ || released_) return false;
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    if (live_slot_ >= 0 && live_slot_ != slot) snapshot_flush_deferred();

    const int snap_pos = cache_.cur_pos;
    if (snap_pos <= 0 || snap_pos > cache_.max_ctx) return false;

    const MuseGlimmerSnapshot * anc = nullptr;
    if (live_kv_valid_ && (int)live_kv_tokens_.size() >= snap_pos) {
        for (int a = 0; a < PREFIX_SLOTS; ++a) {
            if (a == slot) continue;
            const auto & cand = snapshots_[a];
            if (!cand.ctx || !cand.buf || cand.paged_layout || cand.state_only ||
                !cand.has_tokens || cand.cur_pos <= 0 || cand.cur_pos > snap_pos) continue;
            if ((int)cand.tokens.size() != cand.cur_pos) continue;
            if (!std::equal(cand.tokens.begin(), cand.tokens.end(), live_kv_tokens_.begin())) continue;
            if (!anc || cand.cur_pos > anc->cur_pos) anc = &cand;
        }
    }

    MuseGlimmerSnapshot tmp;
    const int n_layer = cache_.n_layer;
    const int D = w_.head_dim;
    const int Hk = w_.n_head_kv;

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (size_t)(n_layer * 2 + 12) + 4096;
    ip.no_alloc = true;
    tmp.ctx = ggml_init(ip);
    if (!tmp.ctx) return false;

    const int swa_cap = cache_.swa_cap > 0 ? cache_.swa_cap : cache_.max_ctx;
    tmp.swa_rows = w_.swa_window > 0
        ? std::min({snap_pos, w_.swa_window, swa_cap})
        : std::min(snap_pos, swa_cap);
    tmp.feat_rows = cache_.target_feat ? std::min(snap_pos, cache_.target_feat_cap) : 0;
    tmp.k_snap.resize((size_t)n_layer, nullptr);
    tmp.v_snap.resize((size_t)n_layer, nullptr);
    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = (il < (int)w_.layers.size()) ? w_.layers[il].is_swa : (il % 4 != 3);
        const int rows = std::max(1, is_swa ? tmp.swa_rows : snap_pos);
        tmp.k_snap[il] = ggml_new_tensor_2d(tmp.ctx, cache_.k[il]->type, (int64_t)D * (int64_t)Hk, rows);
        tmp.v_snap[il] = ggml_new_tensor_2d(tmp.ctx, cache_.v[il]->type, (int64_t)D * (int64_t)Hk, rows);
        char name[64];
        std::snprintf(name, sizeof(name), "snap_muse_k_%d", il);
        ggml_set_name(tmp.k_snap[il], name);
        std::snprintf(name, sizeof(name), "snap_muse_v_%d", il);
        ggml_set_name(tmp.v_snap[il], name);
    }
    if (cache_.target_feat) {
        tmp.feat_snap = ggml_new_tensor_2d(tmp.ctx, cache_.target_feat->type,
                                           cache_.target_feat->ne[0],
                                           std::max(1, tmp.feat_rows));
        ggml_set_name(tmp.feat_snap, "snap_muse_feat");
    }
    tmp.meta_snap = ggml_new_tensor_1d(tmp.ctx, GGML_TYPE_I32, kMuseSnapMetaElems);
    ggml_set_name(tmp.meta_snap, "snap_muse_meta");

    tmp.buf = ggml_backend_alloc_ctx_tensors(tmp.ctx, snap_backend_ ? snap_backend_ : backend_);
    if (!tmp.buf) {
        free_muse_glimmer_snapshot(tmp);
        return false;
    }
    ggml_backend_buffer_clear(tmp.buf, 0);

    const bool host_dst = ggml_backend_buffer_is_host(tmp.buf);
    const bool host_anc = anc && anc->buf && ggml_backend_buffer_is_host(anc->buf);
    for (size_t si = 0; si < shards_.size(); ++si) {
        const ShardState & sh = *shards_[si];
        const bool is_last = (si + 1 == shards_.size());
        auto xfer = pinned_xfer_.scope(sh.backend);
        for (int il = sh.layer_begin; il < sh.layer_end; ++il) {
            const bool is_swa = (il < (int)w_.layers.size()) ? w_.layers[il].is_swa : (il % 4 != 3);
            const size_t row_bytes = cache_.k[il]->nb[1];
            if (is_swa) {
                const int swa_rows = tmp.swa_rows;
                const int win_start = snap_pos - swa_rows;
                int done = 0;
                while (done < swa_rows) {
                    const int ring_pos = (win_start + done) % swa_cap;
                    const int seg = std::min(swa_rows - done, swa_cap - ring_pos);
                    const size_t dev_off = (size_t)ring_pos * row_bytes;
                    const size_t dst_off = (size_t)done * row_bytes;
                    const size_t seg_bytes = (size_t)seg * row_bytes;
                    xfer.d2h(cache_.k[il], dev_off, (uint8_t *)tmp.k_snap[il]->data + dst_off, seg_bytes);
                    xfer.d2h(cache_.v[il], dev_off, (uint8_t *)tmp.v_snap[il]->data + dst_off, seg_bytes);
                    done += seg;
                }
            } else {
                int anc_rows = 0;
                if (host_dst && host_anc && il < (int)anc->k_snap.size() &&
                    anc->k_snap[il] && anc->v_snap[il] &&
                    anc->k_snap[il]->type == cache_.k[il]->type &&
                    anc->v_snap[il]->type == cache_.v[il]->type &&
                    anc->k_snap[il]->ne[1] >= anc->cur_pos &&
                    anc->cur_pos > 0 && anc->cur_pos <= snap_pos) {
                    anc_rows = anc->cur_pos;
                    const size_t anc_bytes = (size_t)anc_rows * row_bytes;
                    std::memcpy(tmp.k_snap[il]->data, anc->k_snap[il]->data, anc_bytes);
                    std::memcpy(tmp.v_snap[il]->data, anc->v_snap[il]->data, anc_bytes);
                }
                const int delta_rows = snap_pos - anc_rows;
                if (delta_rows > 0) {
                    const size_t off = (size_t)anc_rows * row_bytes;
                    const size_t delta_bytes = (size_t)delta_rows * row_bytes;
                    xfer.d2h(cache_.k[il], off, (uint8_t *)tmp.k_snap[il]->data + off, delta_bytes);
                    xfer.d2h(cache_.v[il], off, (uint8_t *)tmp.v_snap[il]->data + off, delta_bytes);
                }
            }
        }
        if (is_last && tmp.feat_snap && cache_.target_feat && tmp.feat_rows > 0) {
            transfer_feat_ring(xfer, cache_.target_feat, cache_.target_feat_cap,
                               tmp.feat_snap->data, snap_pos, tmp.feat_rows, /*d2h=*/true);
        }
        xfer.finish();
    }
    write_muse_snap_meta(tmp.meta_snap, snap_pos, tmp.swa_rows, tmp.feat_rows,
                         /*paged_layout=*/false, /*state_only=*/false);
    tmp.cur_pos = snap_pos;
    tmp.paged_layout = false;
    tmp.state_only = false;
    if (live_kv_valid_ && (int)live_kv_tokens_.size() >= snap_pos) {
        tmp.tokens.assign(live_kv_tokens_.begin(), live_kv_tokens_.begin() + snap_pos);
    }
    tmp.has_tokens = !tmp.tokens.empty();
    if (snap_pos == cache_.cur_pos) {
        tmp.last_logits = last_logits_;
    }
    tmp.last_tok = cache_.last_tok;
    tmp.generation = ++next_snap_gen_;

    if (live_slot_ == slot) live_slot_ = -1;
    if (batch_engine_) batch_engine_->on_snapshot_changed(slot);
    free_muse_glimmer_snapshot(snapshots_[slot]);
    snapshots_[slot] = std::move(tmp);
    return true;
}

bool MuseGlimmerBackend::snapshot_save_deferred(int slot) {
    if (parked_ || released_ || slot < 0 || slot >= PREFIX_SLOTS) return false;
    if (cache_.cur_pos <= 0 || cache_.cur_pos > cache_.max_ctx) return false;
    if (live_slot_ >= 0 && live_slot_ != slot) snapshot_flush_deferred();
    snapshot_free(slot);
    live_slot_ = slot;
    return true;
}

bool MuseGlimmerBackend::flush_deferred_snapshot_checked() {
    const int slot = live_slot_;
    if (slot < 0) return true;
    live_slot_ = -1;
    bool ok = false;
    try {
        ok = snapshot_save(slot);
    } catch (...) {
        snapshot_free(slot);
        ok = false;
    }
    if (!ok) {
        live_slot_ = slot;
        return false;
    }
    return true;
}

void MuseGlimmerBackend::snapshot_flush_deferred() {
    const int slot = live_slot_;
    live_slot_ = -1;
    if (slot >= 0) snapshot_save(slot);
}

size_t MuseGlimmerBackend::snapshot_bytes_estimate(int tokens) const {
    if (tokens <= 0) return 0;
    const bool use_frozen = released_ || w_.layers.empty() ||
        (!paged_cache_.active && !cache_.buf && frozen_.valid);
    if (use_frozen) {
        if (!frozen_.valid || frozen_.n_layer <= 0 || frozen_.max_ctx <= 0) return 0;
        const int64_t clamped = std::max<int64_t>(0, std::min<int64_t>(tokens, frozen_.max_ctx));
        const int swa_cap = frozen_.paged
            ? frozen_.paged_swa_ring_tokens
            : (frozen_.swa_cap > 0 ? frozen_.swa_cap : frozen_.max_ctx);
        const int64_t swa_rows = frozen_.swa_window > 0
            ? std::min<int64_t>(clamped, std::min(frozen_.swa_window, swa_cap))
            : std::min<int64_t>(clamped, swa_cap);
        size_t total = (size_t)kMuseSnapMetaElems * sizeof(int32_t);
        for (int il = 0; il < frozen_.n_layer; ++il) {
            const bool is_swa = (il < (int)frozen_.layer_is_swa.size())
                ? (frozen_.layer_is_swa[(size_t)il] != 0) : (il % 4 != 3);
            const ggml_type t = frozen_.paged
                ? (is_swa ? frozen_.paged_type_swa : frozen_.paged_type_full)
                : (is_swa ? frozen_.serial_type_swa : frozen_.serial_type_global);
            const size_t row_bytes = ggml_row_size(t, (int64_t)frozen_.head_dim * frozen_.n_head_kv);
            total += 2 * row_bytes * (size_t)std::max<int64_t>(1, is_swa ? swa_rows : clamped);
        }
        if (frozen_.has_draft && !frozen_.paged && frozen_.serial_feat_cap > 0 && frozen_.n_capture_layers > 0) {
            const int64_t feat_rows = std::max<int64_t>(1, std::min<int64_t>(clamped, frozen_.serial_feat_cap));
            const size_t feat_rb = ggml_row_size(
                frozen_.feat_type, (int64_t)frozen_.n_capture_layers * frozen_.n_embd);
            total += (size_t)feat_rows * feat_rb;
        }
        return total;
    }
    const bool paged = paged_cache_.active;
    const int max_ctx = paged ? paged_cache_.max_ctx : cache_.max_ctx;
    const int n_layer = paged ? paged_cache_.n_layer : cache_.n_layer;
    if (max_ctx <= 0 || n_layer <= 0 || tokens <= 0) return 0;
    const int64_t clamped = std::max<int64_t>(0, std::min<int64_t>(tokens, max_ctx));
    const int swa_cap = paged ? paged_cache_.swa_ring_tokens : (cache_.swa_cap > 0 ? cache_.swa_cap : max_ctx);
    const int64_t swa_rows = w_.swa_window > 0
        ? std::min<int64_t>(clamped, std::min(w_.swa_window, swa_cap))
        : std::min<int64_t>(clamped, swa_cap);
    size_t total = (size_t)kMuseSnapMetaElems * sizeof(int32_t);
    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = (il < (int)w_.layers.size()) ? w_.layers[il].is_swa : (il % 4 != 3);
        const auto & kv_k = paged ? paged_cache_.k : cache_.k;
        const auto & kv_v = paged ? paged_cache_.v : cache_.v;
        const ggml_type tk = (il < (int)kv_k.size() && kv_k[il]) ? kv_k[il]->type : w_.compute_type;
        const ggml_type tv = (il < (int)kv_v.size() && kv_v[il]) ? kv_v[il]->type : tk;
        const size_t rb_k = ggml_row_size(tk, (int64_t)w_.head_dim * w_.n_head_kv);
        const size_t rb_v = ggml_row_size(tv, (int64_t)w_.head_dim * w_.n_head_kv);
        total += (rb_k + rb_v) * (size_t)std::max<int64_t>(1, is_swa ? swa_rows : clamped);
    }
    if (!paged && cache_.target_feat && cache_.target_feat_cap > 0) {
        const int64_t feat_rows = std::max<int64_t>(1, std::min<int64_t>(clamped, cache_.target_feat_cap));
        total += (size_t)feat_rows * cache_.target_feat->nb[1];
    }
    return total;
}

size_t MuseGlimmerBackend::snapshot_state_bytes_estimate(int tokens) const {
    if (tokens <= 0) return 0;
    const bool use_frozen = released_ || w_.layers.empty() ||
        (!paged_cache_.active && !cache_.buf && frozen_.valid);
    if (use_frozen) {
        if (!frozen_.valid || frozen_.n_layer <= 0 || frozen_.max_ctx <= 0) return 0;
        const int64_t clamped = std::max<int64_t>(0, std::min<int64_t>(tokens, frozen_.max_ctx));
        const int swa_cap = frozen_.paged
            ? frozen_.paged_swa_ring_tokens
            : (frozen_.swa_cap > 0 ? frozen_.swa_cap : frozen_.max_ctx);
        const int64_t swa_rows = frozen_.swa_window > 0
            ? std::min<int64_t>(clamped, std::min(frozen_.swa_window, swa_cap))
            : std::min<int64_t>(clamped, swa_cap);
        size_t total = (size_t)kMuseSnapMetaElems * sizeof(int32_t);
        for (int il = 0; il < frozen_.n_layer; ++il) {
            const bool is_swa = (il < (int)frozen_.layer_is_swa.size())
                ? (frozen_.layer_is_swa[(size_t)il] != 0) : (il % 4 != 3);
            const ggml_type t = frozen_.paged
                ? (is_swa ? frozen_.paged_type_swa : frozen_.paged_type_full)
                : (is_swa ? frozen_.serial_type_swa : frozen_.serial_type_global);
            const size_t row_bytes = ggml_row_size(t, (int64_t)frozen_.head_dim * frozen_.n_head_kv);
            total += 2 * row_bytes * (size_t)std::max<int64_t>(1, is_swa ? swa_rows : 1);
        }
        if (frozen_.has_draft && !frozen_.paged && frozen_.serial_feat_cap > 0 && frozen_.n_capture_layers > 0) {
            const int64_t feat_rows = std::max<int64_t>(1, std::min<int64_t>(clamped, frozen_.serial_feat_cap));
            const size_t feat_rb = ggml_row_size(
                frozen_.feat_type, (int64_t)frozen_.n_capture_layers * frozen_.n_embd);
            total += (size_t)feat_rows * feat_rb;
        }
        return total;
    }
    const bool paged = paged_cache_.active;
    const int max_ctx = paged ? paged_cache_.max_ctx : cache_.max_ctx;
    const int n_layer = paged ? paged_cache_.n_layer : cache_.n_layer;
    if (max_ctx <= 0 || n_layer <= 0 || tokens <= 0) return 0;
    const int64_t clamped = std::max<int64_t>(0, std::min<int64_t>(tokens, max_ctx));
    const int swa_cap = paged ? paged_cache_.swa_ring_tokens : (cache_.swa_cap > 0 ? cache_.swa_cap : max_ctx);
    const int64_t swa_rows = w_.swa_window > 0
        ? std::min<int64_t>(clamped, std::min(w_.swa_window, swa_cap))
        : std::min<int64_t>(clamped, swa_cap);
    size_t total = (size_t)kMuseSnapMetaElems * sizeof(int32_t);
    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = (il < (int)w_.layers.size()) ? w_.layers[il].is_swa : (il % 4 != 3);
        const auto & kv_k = paged ? paged_cache_.k : cache_.k;
        const auto & kv_v = paged ? paged_cache_.v : cache_.v;
        const ggml_type tk = (il < (int)kv_k.size() && kv_k[il]) ? kv_k[il]->type : w_.compute_type;
        const ggml_type tv = (il < (int)kv_v.size() && kv_v[il]) ? kv_v[il]->type : tk;
        const size_t rb_k = ggml_row_size(tk, (int64_t)w_.head_dim * w_.n_head_kv);
        const size_t rb_v = ggml_row_size(tv, (int64_t)w_.head_dim * w_.n_head_kv);
        total += (rb_k + rb_v) * (size_t)std::max<int64_t>(1, is_swa ? swa_rows : 1);
    }
    if (!paged && cache_.target_feat && cache_.target_feat_cap > 0) {
        const int64_t feat_rows = std::max<int64_t>(1, std::min<int64_t>(clamped, cache_.target_feat_cap));
        total += (size_t)feat_rows * cache_.target_feat->nb[1];
    }
    return total;
}

bool MuseGlimmerBackend::snapshot_drop_kv(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    if (slot == live_slot_) snapshot_flush_deferred();
    if (!drop_muse_glimmer_snapshot_kv(snapshots_[slot], w_)) return false;
    if (batch_engine_) batch_engine_->on_snapshot_changed(slot);
    return true;
}

bool MuseGlimmerBackend::snapshot_state_only(int slot) const {
    return slot >= 0 && slot < PREFIX_SLOTS && slot != live_slot_ &&
           snapshots_[slot].ctx != nullptr && snapshots_[slot].state_only;
}

ModelBackend::MemoryReport MuseGlimmerBackend::memory_report() const {
    MemoryReport report;
    const auto bytes = [](const ggml_tensor * t) {
        return t ? (uint64_t) ggml_nbytes(t) : (uint64_t) 0;
    };
    uint64_t allocated = 0;
    if (!released_ && paged_cache_.active && paged_cache_.buf) {
        report.available = true;
        report.cache.host = ggml_backend_buffer_is_host(paged_cache_.buf);
        report.cache.capacity_tokens = paged_cache_.max_ctx;
        report.cache.live_tokens = -1;
        for (const ggml_tensor * t : paged_cache_.k) report.cache.kv_bytes += bytes(t);
        for (const ggml_tensor * t : paged_cache_.v) report.cache.kv_bytes += bytes(t);
        report.cache.draft_feature_bytes = bytes(paged_cache_.target_feat_all);
        allocated = ggml_backend_buffer_get_size(paged_cache_.buf);
        if (paged_cache_.feat_buf) {
            allocated += ggml_backend_buffer_get_size(paged_cache_.feat_buf);
        }
    } else if (!released_ && !paged_cache_.active && !cache_.shard_bufs.empty() && cache_.shard_bufs.front()) {
        report.available = true;
        report.cache.host = ggml_backend_buffer_is_host(cache_.shard_bufs.front());
        report.cache.capacity_tokens = cache_.max_ctx;
        report.cache.live_tokens = cache_.cur_pos;
        for (const ggml_tensor * t : cache_.k) report.cache.kv_bytes += bytes(t);
        for (const ggml_tensor * t : cache_.v) report.cache.kv_bytes += bytes(t);
        report.cache.draft_feature_bytes = bytes(cache_.target_feat);
        for (ggml_backend_buffer_t b : cache_.shard_bufs) {
            if (b) allocated += ggml_backend_buffer_get_size(b);
        }
        if (cache_.feat_buf) {
            allocated += ggml_backend_buffer_get_size(cache_.feat_buf);
        }
    }

    if (report.available) {
        const uint64_t named = report.cache.kv_bytes + report.cache.draft_feature_bytes;
        report.cache.other_bytes = allocated > named ? allocated - named : 0;
        if (paged_cache_.active && batch_engine_) {
            report.cache.host_state_bytes += batch_engine_->offload_host_bytes();
            batch_engine_->append_live_slots(report.cache.slots);
        }
        for (int slot = 0; slot < PREFIX_SLOTS; ++slot) {
            const auto & d = displaced_snapshots_[slot];
            if (d.buf) {
                report.cache.host_state_bytes += ggml_backend_buffer_get_size(d.buf);
            }
            report.cache.host_state_bytes +=
                (uint64_t)(d.tokens.capacity() * sizeof(int32_t)) +
                (uint64_t)(d.last_logits.capacity() * sizeof(float));
        }
        report.cache.host_state_bytes +=
            pinned_xfer_.allocated_bytes() +
            (uint64_t) (last_logits_.capacity() * sizeof(float)) +
            (uint64_t) (live_kv_tokens_.capacity() * sizeof(int32_t));
    }

    for (int slot = 0; slot < PREFIX_SLOTS; ++slot) {
        if (slot == live_slot_) {
            if (!paged_cache_.active) {
                report.snapshots.push_back({slot, cache_.cur_pos, 0, false, 0, 0});
            }
            continue;
        }
        const auto & snap = snapshots_[slot];
        if (!snap.ctx || !snap.buf) continue;
        const uint64_t host_copy_bytes =
            (uint64_t) (snap.tokens.capacity() * sizeof(int32_t)) +
            (uint64_t) (snap.last_logits.capacity() * sizeof(float));
        report.snapshots.push_back({slot, snap.cur_pos,
                                    ggml_backend_buffer_get_size(snap.buf),
                                    ggml_backend_buffer_is_host(snap.buf),
                                    host_copy_bytes, -1});
    }
    if (batch_engine_) {
        std::vector<MuseGlimmerBatchEngine::PrefixSnapshotReport> prefix_reports;
        batch_engine_->append_prefix_snapshot_reports(prefix_reports);
        for (const auto & pr : prefix_reports) {
            report.snapshots.push_back({pr.slot, pr.tokens, pr.bytes, pr.host, 0});
        }
    }
    return report;
}

void MuseGlimmerBackend::snapshot_free(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return;
    if (batch_engine_) batch_engine_->on_snapshot_changed(slot);
    if (slot == live_slot_) live_slot_ = -1;
    free_muse_glimmer_snapshot(snapshots_[slot]);
}

bool MuseGlimmerBackend::snapshot_used(int slot) const {
    return slot >= 0 && slot < PREFIX_SLOTS &&
           (slot == live_slot_ || snapshots_[slot].ctx != nullptr);
}

int MuseGlimmerBackend::snapshot_cur_pos(int slot) const {
    if (slot < 0 || slot >= PREFIX_SLOTS) return -1;
    if (slot == live_slot_) return cache_.cur_pos;
    return snapshots_[slot].cur_pos;
}

ModelBackend::SnapshotRef MuseGlimmerBackend::snapshot_ref(int slot) const {
    ModelBackend::SnapshotRef ref;
    if (slot < 0 || slot >= PREFIX_SLOTS || slot == live_slot_) return ref;
    const auto & snap = snapshots_[slot];
    if (!snap.ctx || !snap.buf) return ref;
    ref.ctx = snap.ctx;
    ref.buf = snap.buf;
    ref.cur_pos = snap.cur_pos;
    ref.last_tok = snap.last_tok;
    ref.pooled = snap.state_only || snap.kvflash_snap.valid();
    return ref;
}

OwnedSnapshot MuseGlimmerBackend::snapshot_detach(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return {};
    if (slot == live_slot_) snapshot_flush_deferred();
    auto & snap = snapshots_[slot];
    if (!snap.ctx || !snap.buf || snap.state_only || snap.kvflash_snap.valid()) {
        snapshot_free(slot);
        return {};
    }
    if (ggml_backend_buffer_is_host(snap.buf)) {
        OwnedSnapshot out(snap.ctx, snap.buf, snap.cur_pos, snap.last_tok);
        snap.ctx = nullptr;
        snap.buf = nullptr;
        snapshot_free(slot);
        return out;
    }
    return ModelBackend::snapshot_detach(slot);
}

OwnedSnapshot MuseGlimmerBackend::snapshot_take_displaced(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return {};
    return take_muse_glimmer_snapshot(displaced_snapshots_[slot]);
}

void MuseGlimmerBackend::snapshot_drop_displaced(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return;
    free_muse_glimmer_snapshot(displaced_snapshots_[slot]);
}

bool MuseGlimmerBackend::snapshot_adopt(int slot, ggml_context * ctx,
                                         ggml_backend_buffer_t buf, int cur_pos,
                                         int32_t last_tok) {
    if (parked_ || released_ || slot < 0 || slot >= PREFIX_SLOTS || !ctx || !buf ||
        !ggml_backend_buffer_is_host(buf) || cur_pos <= 0) return false;
    const bool paged = paged_cache_.active;
    if ((paged && !paged_cache_.buf) || (!paged && !cache_.buf)) return false;
    const int active_max_ctx = paged ? paged_cache_.max_ctx : cache_.max_ctx;
    const int active_n_layer = paged ? paged_cache_.n_layer : cache_.n_layer;
    if (active_max_ctx <= 0 || active_n_layer <= 0 || cur_pos > active_max_ctx) return false;
    if (kvflash_active() && cur_pos > kvflash_tokens_) return false;

    const int expected_tensors = 1 + active_n_layer * 2 +
        (!paged && cache_.target_feat != nullptr ? 1 : 0);
    int actual_tensors = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (!t->data || !t->buffer || !ggml_is_contiguous(t)) return false;
        ++actual_tensors;
    }
    if (actual_tensors != expected_tensors) return false;

    ggml_tensor * meta = ggml_get_tensor(ctx, "snap_muse_meta");
    if (!meta || meta->type != GGML_TYPE_I32 ||
        meta->ne[0] != kMuseSnapMetaElems || meta->ne[1] != 1 ||
        meta->ne[2] != 1 || meta->ne[3] != 1 ||
        !meta->data || !meta->buffer || !ggml_is_contiguous(meta)) {
        return false;
    }
    int32_t meta_vals[kMuseSnapMetaElems] = {};
    ggml_backend_tensor_get(meta, meta_vals, 0, sizeof(meta_vals));
    const int32_t version      = meta_vals[0];
    const int32_t meta_cur_pos = meta_vals[1];
    const int32_t meta_swa     = meta_vals[2];
    const int32_t meta_feat    = meta_vals[3];
    const int32_t meta_paged   = meta_vals[4];
    const int32_t meta_state   = meta_vals[5];

    const int swa_cap = paged ? paged_cache_.swa_ring_tokens : (cache_.swa_cap > 0 ? cache_.swa_cap : cache_.max_ctx);
    const int expected_swa = w_.swa_window > 0
        ? std::min({cur_pos, w_.swa_window, swa_cap})
        : std::min(cur_pos, swa_cap);
    if (version != kMuseSnapMetaVersion ||
        meta_cur_pos != cur_pos ||
        meta_swa != expected_swa ||
        meta_paged != (paged ? 1 : 0) ||
        meta_state != 0) {
        return false;
    }
    if (paged) {
        if (meta_feat != 0) return false;
    } else if (cache_.target_feat != nullptr) {
        const int max_feat = std::min(cur_pos, cache_.target_feat_cap);
        if (meta_feat != max_feat) return false;
    } else if (meta_feat != 0) {
        return false;
    }

    const int D = w_.head_dim;
    const int Hk = w_.n_head_kv;
    const auto & kv_k = paged ? paged_cache_.k : cache_.k;
    const auto & kv_v = paged ? paged_cache_.v : cache_.v;

    MuseGlimmerSnapshot adopted;
    adopted.k_snap.assign((size_t)active_n_layer, nullptr);
    adopted.v_snap.assign((size_t)active_n_layer, nullptr);
    for (int il = 0; il < active_n_layer; ++il) {
        if (il >= (int)kv_k.size() || il >= (int)kv_v.size() || !kv_k[il] || !kv_v[il]) {
            return false;
        }
        char name_k[64], name_v[64];
        std::snprintf(name_k, sizeof(name_k), "snap_muse_k_%d", il);
        std::snprintf(name_v, sizeof(name_v), "snap_muse_v_%d", il);
        ggml_tensor * tk = ggml_get_tensor(ctx, name_k);
        ggml_tensor * tv = ggml_get_tensor(ctx, name_v);
        if (!tk || !tv || !tk->data || !tv->data ||
            tk->type != kv_k[il]->type || tv->type != kv_v[il]->type ||
            !ggml_is_contiguous(tk) || !ggml_is_contiguous(tv)) {
            return false;
        }
        const bool is_swa = (il < (int)w_.layers.size()) ? w_.layers[il].is_swa : (il % 4 != 3);
        const int64_t expected_rows = std::max(1, is_swa ? meta_swa : cur_pos);
        const int64_t expected_ne0 = paged ? (int64_t)D : (int64_t)D * Hk;
        const int64_t expected_ne2 = paged ? (int64_t)Hk : 1;
        if (tk->ne[0] != expected_ne0 || tk->ne[1] != expected_rows ||
            tk->ne[2] != expected_ne2 || tk->ne[3] != 1 ||
            tv->ne[0] != expected_ne0 || tv->ne[1] != expected_rows ||
            tv->ne[2] != expected_ne2 || tv->ne[3] != 1) {
            return false;
        }
        adopted.k_snap[il] = tk;
        adopted.v_snap[il] = tv;
    }
    if (!paged && cache_.target_feat != nullptr) {
        ggml_tensor * tf = ggml_get_tensor(ctx, "snap_muse_feat");
        if (!tf || !tf->data || tf->type != cache_.target_feat->type ||
            !ggml_is_contiguous(tf) ||
            tf->ne[0] != cache_.target_feat->ne[0] ||
            tf->ne[1] != std::max(1, meta_feat) ||
            tf->ne[2] != 1 || tf->ne[3] != 1) {
            return false;
        }
        adopted.feat_snap = tf;
    }
    adopted.ctx = ctx;
    adopted.buf = buf;
    adopted.meta_snap = meta;
    adopted.cur_pos = cur_pos;
    adopted.swa_rows = meta_swa;
    adopted.feat_rows = meta_feat;
    adopted.paged_layout = paged;
    adopted.state_only = false;
    adopted.last_tok = last_tok;
    adopted.has_tokens = false;
    adopted.generation = ++next_snap_gen_;

    if (slot == live_slot_) live_slot_ = -1;
    if (batch_engine_) batch_engine_->on_snapshot_changed(slot);
    free_muse_glimmer_snapshot(snapshots_[slot]);
    snapshots_[slot] = std::move(adopted);
    return true;
}

// ── Compress (PFlash) ──────────────────────────────────────────────────

ModelBackend::CompressResult MuseGlimmerBackend::compress(const CompressRequest & req) {
    const auto results = compress_batch({req});
    return results.empty() ? CompressResult{} : results.front();
}

std::vector<ModelBackend::CompressResult> MuseGlimmerBackend::compress_batch(
        const std::vector<CompressRequest> & requests) {
    std::lock_guard<std::mutex> lk(pflash_drafter_mu_);
    bool was_target_parked = false;
    bool parked_live_draft = false;
    PFlashWindow window;
    window.tag = "muse-glimmer-pflash";
    window.park = [&] {
        was_target_parked = parked_ && !unpark_pending_;
        parked_live_draft = false;
        if (!parked_) park(ParkTarget::TargetModel);
        if (draft_unpark_pending_) {
            parked_live_draft = true;
        } else if (cfg_.draft_path && !draft_parked_ && draft_backend_ != nullptr) {
            if (park(ParkTarget::DraftModel)) parked_live_draft = true;
        }
        return true;
    };
    window.unpark = [&] {
        bool target_ok = true;
        if (!was_target_parked) {
            target_ok = unpark(ParkTarget::TargetModel);
            unpark_pending_ = !target_ok;
        }
        bool draft_ok = true;
        if (parked_live_draft) {
            if (!target_ok) {
                draft_ok = false;
                draft_unpark_pending_ = true;
            } else {
                draft_ok = unpark(ParkTarget::DraftModel);
                draft_unpark_pending_ = !draft_ok;
            }
        }
        return target_ok && draft_ok;
    };
    window.release = [this] { free_pflash_drafter_locked(); };
    for (const auto & sh : shards_) {
        if (sh && sh->backend &&
            std::find(window.shared_backends.begin(), window.shared_backends.end(),
                      sh->backend) == window.shared_backends.end()) {
            window.shared_backends.push_back(sh->backend);
        }
    }
    window.engine_max_ctx = cfg_.device.max_ctx;
    window.engine_concurrency = paged_cache_.active ? paged_cache_.n_slots : 1;
    // Apply the single-slot VMM VA-fragmentation guard on every compress_batch
    // entry point (both HTTP and legacy daemon); concurrent paged serving must
    // keep skip_park=true because slots decode concurrently on the target GPU.
    std::vector<CompressRequest> effective_requests;
    const std::vector<CompressRequest> * dispatch_requests = &requests;
    if (!paged_cache_.active) {
        effective_requests = requests;
        for (CompressRequest & req : effective_requests) {
            if (!req.skip_park) continue;
            bool shares_target_gpu = (req.drafter_gpu == cfg_.device.gpu);
            for (const auto & sh : shards_) {
                if (sh && sh->gpu == req.drafter_gpu) {
                    shares_target_gpu = true;
                    break;
                }
            }
            const bool shares_draft_gpu =
                draft_backend_ != nullptr &&
                req.drafter_gpu == (cfg_.draft_gpu >= 0 ? cfg_.draft_gpu : cfg_.device.gpu);
            if (shares_target_gpu || shares_draft_gpu) {
                size_t total_vram = 0;
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, req.drafter_gpu) == cudaSuccess) {
                    total_vram = prop.totalGlobalMem;
                } else {
                    (void)cudaGetLastError();
                }
                const bool allowed = luce::common::skip_park_allowed(
                    req.skip_park, total_vram, cfg_.device.max_ctx);
                if (!allowed) {
                    std::fprintf(stderr,
                        "[server] --prefill-skip-park downgraded: <30 GiB usable VRAM with "
                        "max_ctx>65536 (VMM VA-fragmentation guard)\n");
                }
                req.skip_park = allowed;
            }
        }
        dispatch_requests = &effective_requests;
    } else {
        effective_requests = requests;
        for (CompressRequest & req : effective_requests) req.skip_park = true;
        dispatch_requests = &effective_requests;
    }
    return pflash_compress_batch(pflash_drafter_ctx_, pflash_drafter_loaded_,
                                 *dispatch_requests, window);
}

bool MuseGlimmerBackend::handle_compress(const std::string & line,
                                         const DaemonIO & io) {
    snapshot_flush_deferred();
    CompressRequest req;
    if (!pflash_parse_compress_line(line, req) || req.drafter_path.empty()) {
        std::fprintf(stderr, "[muse-glimmer-pflash] bad compress arguments\n");
        io.emit(-1);
        return false;
    }

    const CompressResult result = compress(req);
    for (int32_t t : result.compressed_ids) io.emit(t);
    io.emit(-1);
    return result.ok;
}

void MuseGlimmerBackend::shutdown() {
    clear_step_graphs();
    dflash2_selector_cache_.release();
    pinned_xfer_.release();
    muse_compact_release_device_state();
    bool kv_detach_ok = true;
    if (batch_engine_) {
        batch_engine_->stop_kvflash_scorer();
        batch_engine_->release_draft_graphs();
        batch_engine_->release_target_graphs();
        kv_detach_ok = batch_engine_->detach_offload_tensors();
        if (kv_detach_ok) {
            batch_engine_.reset();
        } else {
            std::fprintf(stderr,
                "[muse-glimmer][kvflash] WARNING: residency GPU drain failed during shutdown; "
                "quarantining paged KV cache, engine, and target backend\n");
            (void)batch_engine_.release();
        }
    }
    if (kv_detach_ok) {
        paged_pool_.reset();
        free_paged_cache();
    } else {
        (void)paged_pool_.release();
        paged_cache_.buf = nullptr;
        paged_cache_.ctx = nullptr;
        paged_cache_.k.clear();
        paged_cache_.v.clear();
        paged_cache_.full_block_table = paged_cache_.swa_block_table = nullptr;
        paged_cache_.kv_seq_lens = paged_cache_.full_kv_seq_lens = nullptr;
        paged_cache_.active = false;
    }
    vision_embed_lru_.clear();
    vision_embed_index_.clear();
    vision_.reset();
    if (vision_backend_owned_ && vision_backend_) {
        ggml_backend_synchronize(vision_backend_);
        if (ggml_backend_is_cuda(vision_backend_)) ggml_backend_cuda_trim_pool(vision_backend_);
        ggml_backend_free(vision_backend_);
    }
    vision_backend_ = nullptr;
    vision_backend_owned_ = false;
    free_drafter();
    free_decode_draft();
    for (int i = 0; i < PREFIX_SLOTS; ++i) {
        snapshot_free(i);
        snapshot_drop_displaced(i);
    }
    free_muse_glimmer_cache(cache_);
    free_muse_glimmer_model(w_);
    free_snapshot_backend(snap_backend_, backend_);
    snap_backend_ = nullptr;
    for (auto & sh : shards_) {
        if (sh && sh->backend) {
            if (kv_detach_ok || sh->backend != backend_) {
                ggml_backend_synchronize(sh->backend);
                if (ggml_backend_is_cuda(sh->backend)) ggml_backend_cuda_trim_pool(sh->backend);
                ggml_backend_free(sh->backend);
            }
            sh->backend = nullptr;
        }
    }
    shards_.clear();
    backend_ = nullptr;
}

}  // namespace luce::common
// DeepSeek-V4-Flash DSpark speculative decode: DFlashTarget adapter + spec loop.
//
// The drafter (DSparkDrafter, deepseek4_dspark.{h,cpp}) proposes block_size
// candidates conditioned on captured target features; the DS4 target verifies
// them in one batched forward. Feature capture + verify live in
// deepseek4_dspark_verify_forward (deepseek4_graph.cpp). The DSpark Markov head
// (common/dspark_head.cpp) is target-agnostic and reused verbatim.
//
// Fast spec loop (default): ONE batched verify per step, verify width capped
// at DS4_SPEC_Q=4 tokens (seed + 3 candidates). With q <= ratio(4) the verify
// crosses at most one compression boundary and never aliases rolling-state
// rows, so rejection rollback needs no full KV snapshot:
//   - at-risk raw ring rows are saved before the verify and rejected rows are
//     restored after wrap (accepted rows remain committed),
//   - comp rows are index-addressed (pos / ratio)        -> idempotent,
//   - n_comp / n_index_comp are pure functions of commit position,
//   - rejected compressor ring rows are restored in both ratio-4 and
//     ratio-128 layers; a later pool reads these even before replacement,
//   - the ratio-4 prev-half is also restored when a rejected boundary flushed
//     current rows into it. Accepted boundaries and current rows are kept.
// The legacy full-snapshot + double-verify path is kept behind
// LUCE_DS4_FULL_SNAP=1 for A/B validation.

#include "deepseek4_dspark.h"
#include "thinking_budget.h"
#include "deepseek4_internal.h"
#include "cluster/cluster_decision_hooks.h"
#include "cluster/fast_reduce.h"
#include "deepseek4_cluster.h"
#include "deepseek4_snapshot.h"
#include "deepseek4_roctx.h"
#include "internal.h"
#include "common/adaptive_spec_width.h"
#include "common/ddtree.h"
#include "common/dspark_head.h"
#include "common/platform_env.h"
#include "common/cuda_graph_overrides.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace luce::common {

// ── DFlashTarget adapter over the DS4 target ────────────────────────────
class DeepSeek4DFlashTarget : public DFlashTarget {
public:
    DeepSeek4DFlashTarget(const DeepSeek4Weights & w, DeepSeek4Cache & cache,
                          ggml_backend_t backend, int device, ggml_backend_t snap_backend,
                          std::vector<int> capture_ids, int mask_tok,
                          MoeHybridStorage * moe_hybrid,
                          MoeExpertComputeRuntime * expert_runtime,
                          MoeHybridRoutingStats * routing_stats)
        : w_(w), cache_(cache), backend_(backend), device_(device), snap_backend_(snap_backend),
          capture_ids_(std::move(capture_ids)), mask_tok_(mask_tok),
          moe_hybrid_(moe_hybrid), expert_runtime_(expert_runtime),
          routing_stats_(routing_stats) {}

    ~DeepSeek4DFlashTarget() override { clear_snapshot(); }

    bool verify_batch(const std::vector<int32_t> & tokens, int base_pos, int & last_tok,
                      std::vector<int32_t> * all_argmax = nullptr,
                      bool capture_ssm_intermediates = false) override {
        (void) capture_ssm_intermediates;
        const int n = (int) tokens.size();
        embed_buf_.resize((size_t) n * w_.n_embd);
        if (!w_.embedder.embed(tokens.data(), n, embed_buf_.data())) {
            std::fprintf(stderr, "[ds4-verify] embed FAILED n=%d tok0=%d tok1=%d vocab=%d\n",
                         n, n > 0 ? tokens[0] : -1, n > 1 ? tokens[1] : -1, w_.n_vocab);
            return false;
        }
        // Sequential verify: q single-token forwards through the same cached
        // graph as ordinary AR decode. This preserves target arithmetic; exact
        // rollback still requires a full snapshot and replay after rejection.
        // LUCE_DS4_SEQ_VERIFY is a diagnostic. The supported reference mode,
        // LUCE_DS4_SPEC_REFERENCE_EXACT, enables both requirements together.
        static const bool seq_verify = [] {
            const char * exact =
                std::getenv("LUCE_DS4_SPEC_REFERENCE_EXACT");
            const char * sequential =
                std::getenv("LUCE_DS4_SEQ_VERIFY");
            return (exact && *exact && *exact != '0') ||
                   (sequential && *sequential && *sequential != '0');
        }();
        if (seq_verify) {
            boundary_checkpoint_.clear();
            std::vector<int32_t> am_all;
            std::vector<float> feat_all;
            std::vector<float> logits_all;
            am_all.reserve(n);
            for (int t = 0; t < n; t++) {
                std::vector<int32_t> am1;
                std::vector<float> feat1;
                std::vector<float> logits1;
                if (!deepseek4_dspark_verify_forward(backend_, device_, w_, cache_, capture_ids_,
                                                     embed_buf_.data() + (size_t) t * w_.n_embd,
                                                     tokens.data() + t, 1, base_pos + t, am1,
                                                     keep_logits_ ? &logits1 : nullptr,
                                                     feat1, telemetry_,
                                                     /*allow_graph_reuse=*/true,
                                                     moe_hybrid_, expert_runtime_,
                                                     routing_stats_, nullptr)) {
                    return false;
                }
                if (am1.empty()) return false;
                am_all.push_back(am1[0]);
                feat_all.insert(feat_all.end(), feat1.begin(), feat1.end());
                if (keep_logits_) logits_all.insert(logits_all.end(), logits1.begin(), logits1.end());
            }
            verify_features_ = std::move(feat_all);
            if (keep_logits_) verify_logits_ = std::move(logits_all);
            last_tok = am_all.back();
            verify_n_ = n;
            if (all_argmax) *all_argmax = std::move(am_all);
            return true;
        }
        std::vector<int32_t> am;
        // Reuse the normal cached graph for q==1 so reference verification has
        // exactly the same target arithmetic as ordinary AR decode.
        if (!deepseek4_dspark_verify_forward(backend_, device_, w_, cache_, capture_ids_,
                                             embed_buf_.data(), tokens.data(), n, base_pos, am,
                                             keep_logits_ ? &verify_logits_ : nullptr,
                                             verify_features_, telemetry_,
                                             /*allow_graph_reuse=*/true,
                                             moe_hybrid_, expert_runtime_,
                                             routing_stats_,
                                             &boundary_checkpoint_,
                                             &window_rows_)) {
            return false;
        }
        if (am.empty()) return false;
        last_tok = am.back();
        verify_n_ = n;
        if (all_argmax) *all_argmax = std::move(am);
        return true;
    }

    using DFlashTarget::verify_tree;
    bool verify_tree(const std::vector<int32_t> & tokens,
                     const std::vector<int32_t> & depths,
                     const std::vector<int32_t> & parents,
                     const std::vector<uint8_t> & vis_mask,
                     int base_pos,
                     std::vector<int32_t> & all_argmax,
                     Ds4VerifyTree & tree_out) {
        const int n = (int) tokens.size();
        if (n < 2 || (int) depths.size() != n || (int) parents.size() != n ||
            (int) vis_mask.size() != n) {
            return false;
        }
        embed_buf_.resize((size_t) n * w_.n_embd);
        if (!w_.embedder.embed(tokens.data(), n, embed_buf_.data())) {
            std::fprintf(stderr, "[ds4-verify-tree] embed FAILED n=%d\n", n);
            return false;
        }
        tree_out = {};
        tree_out.depths = depths.data();
        tree_out.parents = parents.data();
        tree_out.vis_mask = vis_mask.data();
        std::vector<int32_t> am;
        if (!deepseek4_dspark_verify_tree_forward(
                backend_, device_, w_, cache_, capture_ids_,
                embed_buf_.data(), tokens.data(), n, base_pos, tree_out,
                am, keep_logits_ ? &verify_logits_ : nullptr,
                verify_features_, telemetry_, /*allow_graph_reuse=*/true,
                moe_hybrid_, expert_runtime_, routing_stats_)) {
            return false;
        }
        if ((int) am.size() != n || !tree_out.used_tree_graph) return false;
        verify_n_ = n;
        all_argmax = std::move(am);
        return true;
    }

    // Hands the verify logits over instead of copying them (q rows of the
    // full vocabulary per sampled step): one read per verify, and the next
    // verify rebuilds the buffer. A second read fails rather than return a
    // stale step.
    bool read_verify_logits(int n_tokens, std::vector<float> & out) override {
        if (!keep_logits_ || verify_logits_.empty()) return false;
        const size_t need = (size_t) n_tokens * w_.n_vocab;
        if (verify_logits_.size() < need) return false;
        out.swap(verify_logits_);
        out.resize(need);
        verify_logits_.clear();
        return true;
    }

    bool snapshot_kv() override { return deepseek4_snapshot_save(cache_, snap_backend_, snap_, nullptr, backend_); }
    bool restore_kv() override { return deepseek4_snapshot_restore(snap_, cache_, nullptr, backend_); }

    bool is_eos(int token) const override { return deepseek4_is_eos_tok(token, w_); }

    bool embed_tokens(const int32_t * tokens, int n, float * out) const override {
        return w_.embedder.embed(tokens, n, out);
    }

    bool project_hidden_to_tokens(const float * hidden, int n_tokens,
                                  std::vector<int32_t> & tokens_out) override {
        std::vector<float> logits;
        if (!project_hidden_to_logits(hidden, n_tokens, logits)) return false;
        tokens_out.resize(n_tokens);
        for (int t = 0; t < n_tokens; t++) {
            const float * row = logits.data() + (size_t) t * w_.n_vocab;
            int best = 0; float bv = row[0];
            for (int i = 1; i < w_.n_vocab; i++) if (row[i] > bv) { bv = row[i]; best = i; }
            tokens_out[t] = best;
        }
        return true;
    }

    // The drafter hidden is already out_norm'd (drafter tail); project with the
    // tied target lm_head only (mul_mat, no norm), matching the reference head.
    bool project_hidden_to_logits(const float * hidden, int n_tokens,
                                  std::vector<float> & logits_out) override {
        if (n_tokens <= 0) return false;
        ggml_init_params ip{};
        const size_t lora_extra = lora_extra_graph_nodes_for(w_.lora.get(), w_.output);
        ip.mem_size = 32u * 1024 * 1024 + ggml_tensor_overhead() * lora_extra;
        ip.no_alloc = true;
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) return false;
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048 + lora_extra, false);
        ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w_.n_embd, n_tokens);
        ggml_set_input(h);
        ggml_tensor * logits = lora_mul_mat(ctx, w_.lora.get(), w_.output, h);   // [n_vocab, n_tokens]
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf)) {
            if (alloc) ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return false;
        }
        ggml_backend_tensor_set(h, hidden, 0, sizeof(float) * (size_t) w_.n_embd * n_tokens);
        const ggml_status st = ggml_backend_graph_compute(backend_, gf);
        if (st != GGML_STATUS_SUCCESS) { ggml_gallocr_free(alloc); ggml_free(ctx); return false; }
        logits_out.resize((size_t) n_tokens * w_.n_vocab);
        ggml_backend_tensor_get(logits, logits_out.data(), 0, sizeof(float) * logits_out.size());
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        return true;
    }

    ggml_tensor * lm_head_tensor() override { return w_.output; }
    bool lm_head_has_lora() const { return w_.lora && w_.lora->has(w_.output); }
    int hidden_size() const override { return w_.n_embd; }
    int mask_token_id() const override { return mask_tok_; }
    const std::vector<int> & capture_layer_ids() const override { return capture_ids_; }

    void set_keep_logits(bool b) { keep_logits_ = b; }
    void set_telemetry(DeepSeek4StepTelemetry * t) { telemetry_ = t; }
    const std::vector<float> & last_features() const { return verify_features_; }
    int last_verify_n() const { return verify_n_; }
    bool restore_first_boundary_checkpoint() {
        if (!boundary_checkpoint_.available ||
            boundary_checkpoint_.layers.size() != cache_.layers.size()) {
            return false;
        }
        auto valid_pair = [](ggml_tensor * src, ggml_tensor * dst) {
            if (!src && !dst) return true;
            return src && dst && src->type == dst->type &&
                ggml_nelements(src) == ggml_nelements(dst) &&
                src->buffer && dst->buffer;
        };
        for (const DeepSeek4SpecBoundaryCheckpointLayer & layer :
             boundary_checkpoint_.layers) {
            if (!valid_pair(layer.attn_kv_src, layer.attn_kv_dst) ||
                !valid_pair(layer.attn_score_src, layer.attn_score_dst) ||
                !valid_pair(layer.index_kv_src, layer.index_kv_dst) ||
                !valid_pair(layer.index_score_src, layer.index_score_dst)) {
                return false;
            }
        }
        bool copied = false;
        // One launch for every layer's pair on a CUDA/HIP backend (a blit per
        // tensor costs a dispatch each, four per layer); the pairs are
        // disjoint, so their order does not matter.
        std::vector<ggml_cuda_copy_desc> descs;
        const bool batch = ggml_backend_is_cuda(backend_);
        auto copy_pair = [&](ggml_tensor * src, ggml_tensor * dst) {
            if (!src) return;
            if (batch && ggml_is_contiguous(src) && ggml_is_contiguous(dst) &&
                ggml_nbytes(src) == ggml_nbytes(dst)) {
                descs.push_back({src->data, dst->data, ggml_nbytes(src)});
            } else {
                ggml_backend_tensor_copy_async(backend_, backend_, src, dst);
            }
            copied = true;
        };
        for (const DeepSeek4SpecBoundaryCheckpointLayer & layer :
             boundary_checkpoint_.layers) {
            copy_pair(layer.attn_kv_src, layer.attn_kv_dst);
            copy_pair(layer.attn_score_src, layer.attn_score_dst);
            copy_pair(layer.index_kv_src, layer.index_kv_dst);
            copy_pair(layer.index_score_src, layer.index_score_dst);
        }
        if (!descs.empty()) {
            ggml_backend_cuda_copy_batch_async(backend_, descs.data(), (int) descs.size());
        }
        return copied;
    }
    void clear_snapshot() { free_deepseek4_snapshot(snap_); }
    const Ds4VerifyWindowRows & last_window_rows() const { return window_rows_; }

private:
    const DeepSeek4Weights & w_;
    DeepSeek4Cache & cache_;
    ggml_backend_t backend_;
    int device_;
    ggml_backend_t snap_backend_;
    std::vector<int> capture_ids_;
    int mask_tok_;
    DeepSeek4Snapshot snap_{};
    DeepSeek4StepTelemetry * telemetry_ = nullptr;
    bool keep_logits_ = false;
    int verify_n_ = 0;
    std::vector<float> embed_buf_;
    std::vector<float> verify_logits_;
    std::vector<float> verify_features_;
    DeepSeek4SpecBoundaryCheckpoint boundary_checkpoint_;
    Ds4VerifyWindowRows window_rows_;
    MoeHybridStorage * moe_hybrid_ = nullptr;
    MoeExpertComputeRuntime * expert_runtime_ = nullptr;
    MoeHybridRoutingStats * routing_stats_ = nullptr;
};

namespace {

// Build the DraftWeights shim the target-agnostic dspark head expects (only the
// DSpark head fields + n_embd are read).
DraftWeights make_dspark_shim(const DSparkDrafter & d) {
    DraftWeights dw{};
    dw.n_embd = d.core.n_embd;
    dw.dspark.enabled = d.dspark_enabled;
    dw.dspark.markov_rank = d.markov_rank;
    dw.dspark.vocab_size = d.vocab_size;
    dw.dspark.confidence_dim = d.confidence_dim;
    dw.dspark.markov_w1 = d.markov_w1;
    dw.dspark.markov_w2 = d.markov_w2;
    dw.dspark.confidence_w = d.confidence_w;
    dw.dspark.confidence_b = d.confidence_b;
    return dw;
}

bool spec_env_flag(const char * name) {
    return env_flag_enabled(name);
}

// True unless the variable is set to an explicit "0": for switches whose
// default is on.
bool spec_env_default_on(const char * name) {
    const char * value = std::getenv(name);
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

// Adaptive verify width policy. The controller may pick any seed-inclusive
// width from kDs4AdaptiveMinWidth up to the request cap (DS4_Q5_VERIFY_TOKENS
// on the q5 path). kDs4VerifyWidthCostMs[q] is the total target-step cost of
// width q measured with the six-expert gfx1151 fused verifier, including the
// fixed drafter/head work (DSpark computes its whole proposal block whatever
// the verify width). Only the ratios matter: q3 costs almost as much as q4,
// so high-acceptance text settles on q4/q5 while low-acceptance prose drops
// to q2/q3. The controller takes the curve as a shape: it scales it to the
// widths measured on this machine and measures a wider width before trusting
// the curve's price for it, so a machine with a flatter curve (a two-box
// cluster) widens on its own. The fused verify cache is sized so every width
// stays resident across the ratio-4 phases.
constexpr int kDs4AdaptiveMinWidth = 2;
// Depths whose confidence-head score decides the width. The head was
// calibrated on q<=4 traffic (three candidates); the fourth candidate of a q5
// verify is decided by the learned conditional acceptance until its own
// score is shown calibrated (see the per-depth calibration line under
// LUCE_DS4_TIMING).
constexpr int kDs4ConfidenceDepths = 3;
constexpr float kDs4VerifyWidthCostMs[DS4_TOKENWISE_VERIFY_MAX_TOKENS + 1] = {
    0.0f, 0.0f, 75.0f, 100.0f, 122.0f, 123.0f, 130.0f, 138.0f, 146.0f};

// ── Light rollback state ────────────────────────────────────────────────
// Save the ratio-4 rolling state, HC state, and the ring rows a speculative
// verify may overwrite. Pinned host storage lets the GPU copy this compact
// rollback state on its stream before the verifier without a host fence.
// prev-half = first 4 rows of a [comp_width, 8] ratio-4 rolling state.
// Ratio-128 states need only the touched ring rows, not the full 128 rows.
constexpr int kRollbackMaxTokens = DS4_TOKENWISE_VERIFY_MAX_TOKENS; // Covers DSpark (<=6) & lookup/tree (<=8).
// Default V4.1 verify width (seed + two drafts): q=3 beat q=4..6 on the
// hybrid tier (count 13.0, code 15.0 tok/s against 13.4/13.7 at q=4).
constexpr int kDs4TokenwiseVerifyDefaultWidth = 3;

size_t prev_half_bytes(const ggml_tensor * t) {
    return t && t->ne[1] == 8 ? (size_t) t->nb[1] * 4 : 0;
}

size_t rollback_state_bytes(const ggml_tensor * t) {
    if (!t) return 0;
    if (t->ne[1] == 8) return 2 * prev_half_bytes(t);
    return t->ne[1] == 128 ? t->nb[1] * kRollbackMaxTokens : 0;
}

int rollback_ring_row(const ggml_tensor * t, int pos) {
    const int period = t->ne[1] == 8 ? 4 : (int) t->ne[1];
    const int row = pos % period;
    return row < 0 ? row + period : row;
}

size_t align_up_rollback(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

void assign_pinned_span(DeepSeek4SpecRollback::PinnedSpan & span, size_t bytes,
                        size_t & total) {
    if (bytes == 0) {
        span = {};
        return;
    }
    total = align_up_rollback(total, 64);
    span.offset = total;
    span.size = bytes;
    total += bytes;
}

size_t assign_rollback_spans(const DeepSeek4Cache & cache, DeepSeek4SpecRollback & rb) {
    rb.layers.resize(cache.layers.size());
    size_t total = 0;
    for (size_t il = 0; il < cache.layers.size(); ++il) {
        const DeepSeek4LayerCache & lc = cache.layers[il];
        DeepSeek4SpecRollback::Layer & s = rb.layers[il];
        assign_pinned_span(
            s.pinned_attn_kv, rollback_state_bytes(lc.attn_compressor.state_kv), total);
        assign_pinned_span(
            s.pinned_attn_sc, rollback_state_bytes(lc.attn_compressor.state_score), total);
        assign_pinned_span(
            s.pinned_idx_kv, rollback_state_bytes(lc.indexer_compressor.state_kv), total);
        assign_pinned_span(
            s.pinned_idx_sc, rollback_state_bytes(lc.indexer_compressor.state_score), total);
        s.raw_row_bytes = lc.raw_kv
            ? ggml_row_size(lc.raw_kv->type, lc.raw_kv->ne[0]) : 0;
        // The DSpark artifact exposes five proposal rows, so the widest
        // verifier batch is seed + five candidates.
        assign_pinned_span(s.pinned_raw_rows, s.raw_row_bytes * kRollbackMaxTokens, total);
    }
    assign_pinned_span(
        rb.pinned_hc, cache.hc_state ? ggml_nbytes(cache.hc_state) : 0, total);
    return total;
}

bool init_pinned_rollback(const DeepSeek4Cache & cache, DeepSeek4SpecRollback & rb,
                          ggml_backend_t backend) {
    if (rb.pinned_buf) return true;
    const size_t total = assign_rollback_spans(cache, rb);
    if (total == 0) return false;

    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft =
        device ? ggml_backend_dev_host_buffer_type(device) : nullptr;
    if (!buft) return false;

    rb.pinned_buf = ggml_backend_buft_alloc_buffer(buft, total);
    if (!rb.pinned_buf) return false;
    rb.pinned_base =
        static_cast<uint8_t *>(ggml_backend_buffer_get_base(rb.pinned_buf));
    if (!rb.pinned_base) {
        ggml_backend_buffer_free(rb.pinned_buf);
        rb.pinned_buf = nullptr;
        return false;
    }
    return true;
}

bool device_rollback_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("LUCE_DS4_DEVICE_ROLLBACK");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

bool rollback_tensor_on(const ggml_tensor * t, ggml_backend_buffer_type_t buft) {
    if (!t) return true;
    const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    const bool on = buf && ggml_backend_buffer_get_type(buf) == buft;
    if (!on) {
        // Device staging falls back to one copy per saved row; say which
        // tensor forced that, once.
        static bool reported = false;
        if (!reported) {
            reported = true;
            std::fprintf(stderr,
                "[ds4-spec] device rollback staging off: %s is in %s, not %s\n",
                t->name, buf ? ggml_backend_buft_name(ggml_backend_buffer_get_type(buf)) : "(no buffer)",
                ggml_backend_buft_name(buft));
        }
    }
    return on;
}

// Device staging needs every saved tensor in the backend's own device memory,
// because the batched copy runs as one kernel on that device.
bool init_device_rollback(const DeepSeek4Cache & cache, DeepSeek4SpecRollback & rb,
                          ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) return false;
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    if (!rollback_tensor_on(cache.hc_state, buft)) return false;
    for (const DeepSeek4LayerCache & lc : cache.layers) {
        if (!rollback_tensor_on(lc.attn_compressor.state_kv, buft) ||
            !rollback_tensor_on(lc.attn_compressor.state_score, buft) ||
            !rollback_tensor_on(lc.indexer_compressor.state_kv, buft) ||
            !rollback_tensor_on(lc.indexer_compressor.state_score, buft) ||
            !rollback_tensor_on(lc.raw_kv, buft)) {
            return false;
        }
    }
    const size_t total = assign_rollback_spans(cache, rb);
    if (total == 0) return false;
    if (rb.device_buf && rb.device_backend == backend && rb.device_bytes == total) {
        return true;
    }
    // A different backend or cache layout: retire the old staging once its
    // copies have drained, then allocate for the new one.
    if (rb.device_buf) {
        if (rb.device_backend) ggml_backend_synchronize(rb.device_backend);
        ggml_backend_buffer_free(rb.device_buf);
        rb.device_buf = nullptr;
        rb.device_base = nullptr;
        rb.device_backend = nullptr;
        rb.device_bytes = 0;
    }
    rb.device_buf = ggml_backend_alloc_buffer(backend, total);
    if (!rb.device_buf) return false;
    rb.device_base =
        static_cast<uint8_t *>(ggml_backend_buffer_get_base(rb.device_buf));
    if (!rb.device_base) {
        ggml_backend_buffer_free(rb.device_buf);
        rb.device_buf = nullptr;
        return false;
    }
    rb.device_backend = backend;
    rb.device_bytes = total;
    return true;
}

// Collects the copies of one save or apply for a single batched launch. A
// later copy to the same destination replaces the earlier one, matching the
// last-writer-wins order of the per-row path.
struct RollbackCopies {
    std::vector<ggml_cuda_copy_desc> descs;
    void add(const void * src, void * dst, size_t nbytes) {
        for (ggml_cuda_copy_desc & d : descs) {
            if (d.dst == dst && d.nbytes == nbytes) {
                d.src = src;
                return;
            }
        }
        descs.push_back({src, dst, nbytes});
    }
    void flush(ggml_backend_t backend) {
        ggml_backend_cuda_copy_batch_async(backend, descs.data(), (int) descs.size());
        descs.clear();
    }
};

void save_rollback_state(ggml_backend_t backend, ggml_tensor * t,
                         uint8_t * dst, bool async_copy, int pos, int count,
                         RollbackCopies * copies = nullptr) {
    if (rollback_state_bytes(t) == 0) return;
    const bool rolling = t->ne[1] == 8;
    const size_t bytes = rolling ? rollback_state_bytes(t) : t->nb[1];
    for (int i = 0; i < (rolling ? 1 : count); ++i) {
        const size_t offset = rolling ? 0 : rollback_ring_row(t, pos + i) * t->nb[1];
        if (copies) {
            copies->add((const uint8_t *) t->data + offset, dst + i * bytes, bytes);
        } else if (async_copy) {
            ggml_backend_tensor_get_async(backend, t, dst + i * bytes, offset, bytes);
        } else {
            ggml_backend_tensor_get(t, dst + i * bytes, offset, bytes);
        }
    }
}

void restore_rollback_state(ggml_backend_t backend, ggml_tensor * t,
                            const uint8_t * src, bool async_copy,
                            int pos, int count, int first_rejected, bool restore_prev,
                            RollbackCopies * copies = nullptr) {
    if (rollback_state_bytes(t) == 0) return;
    const bool rolling = t->ne[1] == 8;
    if (rolling && restore_prev) {
        const size_t bytes = prev_half_bytes(t);
        if (copies) copies->add(src, t->data, bytes);
        else if (async_copy) ggml_backend_tensor_set_async(backend, t, src, 0, bytes);
        else            ggml_backend_tensor_set(t, src, 0, bytes);
    }
    // A rejected row whose ring slot is shared with a committed row of the
    // same batch keeps the committed write: with five tokens the fifth
    // token's slot is the seed's. In an undone flush the seed row is put
    // back by deepseek4_spec_restore_seed_row before this runs; in a kept
    // flush the slot belongs to a rejected post-boundary position and is
    // rewritten before it is ever pooled.
    const int period = rolling ? 4 : (int) t->ne[1];
    for (int i = first_rejected; i < count; ++i) {
        if (i >= period && i - period < first_rejected) continue;
        const int row = (rolling ? 4 : 0) + rollback_ring_row(t, pos + i);
        const size_t offset = row * t->nb[1];
        const uint8_t * saved = src + (rolling ? offset : i * t->nb[1]);
        if (copies) {
            copies->add(saved, (uint8_t *) t->data + offset, t->nb[1]);
        } else if (async_copy) {
            ggml_backend_tensor_set_async(backend, t, saved, offset, t->nb[1]);
        } else {
            ggml_backend_tensor_set(t, saved, offset, t->nb[1]);
        }
    }
}

void spec_rollback_save(const DeepSeek4Cache & cache, DeepSeek4SpecRollback & rb,
                        ggml_backend_t backend, bool async_copy,
                        bool pinned_copy, int raw_pos, int raw_count) {
    // Device staging does not depend on the legacy async/pinned switches:
    // without them every row would otherwise be a blocking host copy.
    const bool use_device = backend && device_rollback_enabled() &&
        init_device_rollback(cache, rb, backend);
    ggml_backend_t saved_backend =
        (use_device || async_copy || pinned_copy) ? backend : nullptr;
    if (rb.async_backend && rb.async_backend != saved_backend) {
        ggml_backend_synchronize(rb.async_backend);
    }
    rb.async_backend = saved_backend;
    rb.raw_pos = raw_pos;
    rb.raw_count = std::clamp(raw_count, 0, kRollbackMaxTokens);
    rb.layers.resize(cache.layers.size());
    const bool use_pinned =
        !use_device && pinned_copy && init_pinned_rollback(cache, rb, backend);
    rb.uses_pinned_copy = use_pinned;
    rb.uses_device_copy = use_device;
    const bool use_staged = use_device || use_pinned;
    uint8_t * staged_base = use_device ? rb.device_base : rb.pinned_base;
    RollbackCopies device_copies;
    RollbackCopies * copies = use_device ? &device_copies : nullptr;
    for (size_t il = 0; il < cache.layers.size(); ++il) {
        const DeepSeek4LayerCache & lc = cache.layers[il];
        DeepSeek4SpecRollback::Layer & s = rb.layers[il];
        auto save_state = [&](ggml_tensor * t, std::vector<uint8_t> & buf,
                              const DeepSeek4SpecRollback::PinnedSpan & span) {
            const size_t bytes = rollback_state_bytes(t);
            if (bytes == 0) { buf.clear(); return; }
            if (use_staged) {
                GGML_ASSERT(span.size == bytes);
            } else {
                buf.resize(bytes);
            }
            save_rollback_state(backend, t,
                use_staged ? staged_base + span.offset : buf.data(),
                use_staged || async_copy, rb.raw_pos, rb.raw_count, copies);
        };
        save_state(lc.attn_compressor.state_kv, s.attn_kv, s.pinned_attn_kv);
        save_state(lc.attn_compressor.state_score, s.attn_sc, s.pinned_attn_sc);
        save_state(lc.indexer_compressor.state_kv, s.idx_kv, s.pinned_idx_kv);
        save_state(lc.indexer_compressor.state_score, s.idx_sc, s.pinned_idx_sc);

        s.raw_row_bytes = lc.raw_kv
            ? ggml_row_size(lc.raw_kv->type, lc.raw_kv->ne[0]) : 0;
        if (!lc.raw_kv || lc.raw_kv->ne[1] <= 0 ||
            s.raw_row_bytes == 0 || rb.raw_count == 0) {
            s.raw_rows.clear();
            continue;
        }
        if (!use_staged) {
            s.raw_rows.resize(s.raw_row_bytes * kRollbackMaxTokens);
        }
        for (int t = 0; t < rb.raw_count; ++t) {
            int row = (rb.raw_pos + t) % (int) lc.raw_kv->ne[1];
            if (row < 0) row += (int) lc.raw_kv->ne[1];
            uint8_t * dst = use_staged
                ? staged_base + s.pinned_raw_rows.offset +
                      (size_t) t * s.raw_row_bytes
                : s.raw_rows.data() + (size_t) t * s.raw_row_bytes;
            if (copies) {
                copies->add((const uint8_t *) lc.raw_kv->data +
                                (size_t) row * lc.raw_kv->nb[1],
                            dst, s.raw_row_bytes);
            } else if (use_pinned || async_copy) {
                ggml_backend_tensor_get_async(
                    backend, lc.raw_kv, dst,
                    (size_t) row * lc.raw_kv->nb[1], s.raw_row_bytes);
            } else {
                ggml_backend_tensor_get(
                    lc.raw_kv, dst,
                    (size_t) row * lc.raw_kv->nb[1], s.raw_row_bytes);
            }
        }
    }
    if (cache.hc_state) {
        const size_t bytes = ggml_nbytes(cache.hc_state);
        if (copies) {
            copies->add(cache.hc_state->data, staged_base + rb.pinned_hc.offset, bytes);
        } else if (use_pinned) {
            ggml_backend_tensor_get_async(
                backend, cache.hc_state,
                rb.pinned_base + rb.pinned_hc.offset, 0, bytes);
        } else {
            if (rb.hc_state.size() != bytes) rb.hc_state.resize(bytes);
            if (async_copy) {
                ggml_backend_tensor_get_async(
                    backend, cache.hc_state, rb.hc_state.data(), 0, bytes);
            } else {
                ggml_backend_tensor_get(cache.hc_state, rb.hc_state.data(), 0, bytes);
            }
        }
    }
    if (copies) copies->flush(backend);
}

// Truncate the cache to commit_pos. restore_prev is set when the verify
// crossed a ratio-4 boundary at-or-past commit_pos: that flush filled the
// prev-half rows with a chunk containing rejected tokens, so put the
// pre-verify rows back. (A boundary strictly inside the committed range is a
// legitimate flush and must be kept.) Rejected current/ring rows are restored
// regardless of whether a ratio-4 boundary was crossed.
void spec_rollback_apply(const DeepSeek4SpecRollback & rb, const DeepSeek4Weights & w,
                         DeepSeek4Cache & cache, int commit_pos, bool restore_prev) {
    ggml_backend_t backend = rb.async_backend;
    const bool async_copy = backend != nullptr;
    const bool use_pinned = rb.uses_pinned_copy;
    const bool use_device = rb.uses_device_copy;
    GGML_ASSERT(!use_pinned || (backend && rb.pinned_buf && rb.pinned_base));
    GGML_ASSERT(!use_device || (backend && rb.device_buf && rb.device_base));
    const bool use_staged = use_device || use_pinned;
    const uint8_t * staged_base = use_device ? rb.device_base : rb.pinned_base;
    RollbackCopies device_copies;
    RollbackCopies * copies = use_device ? &device_copies : nullptr;
    cache.cur_pos = commit_pos;
    for (size_t il = 0; il < cache.layers.size(); ++il) {
        DeepSeek4LayerCache & lc = cache.layers[il];
        const uint32_t ratio = il < w.compress_ratios.size() ? w.compress_ratios[il] : 0;
        // Only the owner of the compressed rows counts them (V4.1 readers own none).
        if (ratio > 0 && deepseek4_is_kv_source(w, (int) il)) lc.n_comp = commit_pos / (int) ratio;
        if (lc.index_comp_kv) lc.n_index_comp = commit_pos / (int) ratio;
        const int first_rejected = std::clamp(commit_pos - rb.raw_pos, 0, rb.raw_count);
        if (il < rb.layers.size()) {
            const DeepSeek4SpecRollback::Layer & s = rb.layers[il];
            auto restore_state = [&](ggml_tensor * t, const std::vector<uint8_t> & buf,
                                     const DeepSeek4SpecRollback::PinnedSpan & span) {
                const size_t bytes = rollback_state_bytes(t);
                if (bytes == 0) return;
                GGML_ASSERT((use_staged ? span.size : buf.size()) == bytes);
                restore_rollback_state(backend, t,
                    use_staged ? staged_base + span.offset : buf.data(),
                    use_staged || async_copy, rb.raw_pos, rb.raw_count,
                    first_rejected, restore_prev, copies);
            };
            restore_state(lc.attn_compressor.state_kv, s.attn_kv, s.pinned_attn_kv);
            restore_state(lc.attn_compressor.state_score, s.attn_sc, s.pinned_attn_sc);
            restore_state(lc.indexer_compressor.state_kv, s.idx_kv, s.pinned_idx_kv);
            restore_state(lc.indexer_compressor.state_score, s.idx_sc, s.pinned_idx_sc);
        }
        if (il < rb.layers.size() && lc.raw_kv && lc.raw_kv->ne[1] > 0) {
            const DeepSeek4SpecRollback::Layer & s = rb.layers[il];
            for (int t = first_rejected;
                 t < rb.raw_count && s.raw_row_bytes > 0;
                 ++t) {
                int row = (rb.raw_pos + t) % (int) lc.raw_kv->ne[1];
                if (row < 0) row += (int) lc.raw_kv->ne[1];
                const uint8_t * src = nullptr;
                if (use_staged &&
                    s.pinned_raw_rows.size >=
                        (size_t) (t + 1) * s.raw_row_bytes) {
                    src = staged_base + s.pinned_raw_rows.offset +
                          (size_t) t * s.raw_row_bytes;
                } else if (s.raw_rows.size() >=
                           (size_t) (t + 1) * s.raw_row_bytes) {
                    src = s.raw_rows.data() + (size_t) t * s.raw_row_bytes;
                }
                if (!src) continue;
                if (copies) {
                    copies->add(src, (uint8_t *) lc.raw_kv->data +
                                         (size_t) row * lc.raw_kv->nb[1],
                                s.raw_row_bytes);
                } else if (use_pinned || async_copy) {
                    ggml_backend_tensor_set_async(
                        backend, lc.raw_kv, src,
                        (size_t) row * lc.raw_kv->nb[1], s.raw_row_bytes);
                } else {
                    ggml_backend_tensor_set(
                        lc.raw_kv, src,
                        (size_t) row * lc.raw_kv->nb[1], s.raw_row_bytes);
                }
            }
        }
    }
    if (restore_prev && cache.hc_state) {
        if (copies && rb.pinned_hc.size > 0) {
            copies->add(staged_base + rb.pinned_hc.offset, cache.hc_state->data,
                        rb.pinned_hc.size);
        } else if (use_pinned && rb.pinned_hc.size > 0) {
            ggml_backend_tensor_set_async(
                backend, cache.hc_state,
                rb.pinned_base + rb.pinned_hc.offset, 0, rb.pinned_hc.size);
        } else if (!rb.hc_state.empty()) {
            if (async_copy) {
                ggml_backend_tensor_set_async(
                    backend, cache.hc_state,
                    rb.hc_state.data(), 0, rb.hc_state.size());
            } else {
                ggml_backend_tensor_set(
                    cache.hc_state, rb.hc_state.data(), 0, rb.hc_state.size());
            }
        }
    }
    if (copies) copies->flush(backend);
}

// V4.1 pooled windows (ratio 2): after a rejection at commit_pos, the rows
// of the window commit_pos falls in that belong to accepted tokens must hold
// those tokens' projections, but a later (rejected) token of the batch may
// have overwritten them. Put them back from the rows the verify kept. The
// window starts at or after verify_pos because the seed is always accepted
// and a window is at most two tokens; its remaining rows are rewritten by
// the next tokens before the window is pooled.
void spec_restore_window_rows(const Ds4VerifyWindowRows & rows, const DeepSeek4Weights & w,
                              DeepSeek4Cache & cache, int verify_pos, int commit_pos,
                              ggml_backend_t backend) {
    // Rows the fused verify left on the device go back in one batched copy on
    // the compute stream, ordered before the next verify reads the state.
    std::vector<ggml_cuda_copy_desc> copies;
    for (size_t il = 0; il < cache.layers.size() &&
                        (il < rows.kv.size() || il < rows.kv_dev.size()); ++il) {
        DeepSeek4LayerCache & lc = cache.layers[il];
        const int ratio = il < w.compress_ratios.size() ? (int) w.compress_ratios[il] : 0;
        if (!deepseek4_is_window_state(lc.attn_compressor, ratio)) continue;
        const size_t row_bytes = lc.attn_compressor.state_kv->nb[1];
        const int window_start = commit_pos / ratio * ratio;
        for (int p = std::max(window_start, verify_pos); p < commit_pos; ++p) {
            const size_t t = (size_t) (p - verify_pos);
            if (il < rows.kv_dev.size() && t < rows.kv_dev[il].size() &&
                t < rows.score_dev[il].size()) {
                const ggml_tensor * kv = rows.kv_dev[il][t];
                const ggml_tensor * score = rows.score_dev[il][t];
                if (kv && score && ggml_nbytes(kv) >= row_bytes && ggml_nbytes(score) >= row_bytes) {
                    const size_t offset = (size_t) (p % ratio) * row_bytes;
                    copies.push_back({kv->data, (char *) lc.attn_compressor.state_kv->data + offset,
                                      row_bytes});
                    copies.push_back({score->data,
                                      (char *) lc.attn_compressor.state_score->data + offset,
                                      row_bytes});
                }
                continue;
            }
            if (il >= rows.kv.size()) continue;
            if (rows.kv[il].size() < (t + 1) * row_bytes ||
                rows.score[il].size() < (t + 1) * row_bytes) {
                continue;
            }
            const size_t offset = (size_t) (p % ratio) * row_bytes;
            ggml_backend_tensor_set(lc.attn_compressor.state_kv,
                                    rows.kv[il].data() + t * row_bytes, offset, row_bytes);
            ggml_backend_tensor_set(lc.attn_compressor.state_score,
                                    rows.score[il].data() + t * row_bytes, offset, row_bytes);
        }
    }
    if (!copies.empty()) {
        ggml_backend_cuda_copy_batch_async(backend, copies.data(), (int) copies.size());
    }
}

// The split draft head's Markov weights on the target's device, for a rank
// whose drafter sits elsewhere (--draft-device) or whose rows of markov_w2 do
// not start at row 0: markov_w1 whole (the previous token's row is any row)
// and the rank's rows of markov_w2, copied once per drafter.
struct SplitMarkovCopies {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         w1 = nullptr;
    ggml_tensor *         w2 = nullptr;
    uint64_t              generation = 0;
    ggml_backend_t        backend = nullptr;
    int64_t               row_offset = -1;
    int64_t               n_rows = -1;

    void release() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
        buf = nullptr;
        ctx = nullptr;
        w1 = w2 = nullptr;
    }
};

bool spec_tensor_on(const ggml_tensor * t, ggml_backend_t backend) {
    return t && t->buffer &&
           ggml_backend_buffer_get_type(t->buffer) == ggml_backend_get_default_buffer_type(backend);
}

bool split_markov_copies(SplitMarkovCopies & m, const DraftWeights & dw, ggml_backend_t backend,
                         int64_t row_offset, int64_t n_rows) {
    const uint64_t generation = dspark_drafter_generation();
    if (m.w1 && m.generation == generation && m.backend == backend &&
        m.row_offset == row_offset && m.n_rows == n_rows) {
        return true;
    }
    m.release();
    const ggml_tensor * s1 = dw.dspark.markov_w1;
    const ggml_tensor * s2 = dw.dspark.markov_w2;
    if (!s1 || !s2 || !ggml_is_contiguous(s1) || !ggml_is_contiguous(s2) ||
        row_offset + n_rows > s2->ne[1]) {
        return false;
    }
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 4;
    ip.no_alloc = true;
    m.ctx = ggml_init(ip);
    if (!m.ctx) return false;
    m.w1 = ggml_new_tensor_2d(m.ctx, s1->type, s1->ne[0], s1->ne[1]);
    m.w2 = ggml_new_tensor_2d(m.ctx, s2->type, s2->ne[0], n_rows);
    m.buf = ggml_backend_alloc_ctx_tensors(m.ctx, backend);
    if (!m.buf) {
        m.release();
        return false;
    }
    std::vector<uint8_t> rows(ggml_nbytes(s1));
    ggml_backend_tensor_get(s1, rows.data(), 0, rows.size());
    ggml_backend_tensor_set(m.w1, rows.data(), 0, rows.size());
    rows.resize((size_t) n_rows * s2->nb[1]);
    ggml_backend_tensor_get(s2, rows.data(), (size_t) row_offset * s2->nb[1], rows.size());
    ggml_backend_tensor_set(m.w2, rows.data(), 0, rows.size());
    m.generation = generation;
    m.backend = backend;
    m.row_offset = row_offset;
    m.n_rows = n_rows;
    return true;
}

using SpecClock = std::chrono::steady_clock;

double spec_ms_since(SpecClock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::microseconds>(SpecClock::now() - t0).count() / 1000.0;
}

}  // namespace

bool deepseek4_spec_restore_seed_row(ggml_backend_t backend, ggml_tensor * state,
                                     int seed_pos) {
    if (!state || !state->buffer || state->ne[1] != 8) return false;
    const int slot = seed_pos & (DS4_SPEC_ROLLING_RATIO - 1);
    // Two views on the same device buffer: the rotated copy of the seed row
    // in the previous half and the seed's current-window slot. A backend
    // copy between them is one device-side row copy on the compute stream,
    // ordered before the previous-half restore that follows it.
    ggml_init_params params = {};
    params.mem_size = 2 * ggml_tensor_overhead();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    ggml_tensor * src = ggml_view_2d(ctx, state, state->ne[0], 1, state->nb[1],
                                     (size_t) slot * state->nb[1]);
    ggml_tensor * dst = ggml_view_2d(ctx, state, state->ne[0], 1, state->nb[1],
                                     (size_t) (DS4_SPEC_ROLLING_RATIO + slot) * state->nb[1]);
    bool ok = ggml_backend_view_init(src) == GGML_STATUS_SUCCESS &&
              ggml_backend_view_init(dst) == GGML_STATUS_SUCCESS;
    if (ok) {
        ggml_backend_tensor_copy_async(backend, backend, src, dst);
    }
    ggml_free(ctx);
    return ok;
}

DeepSeek4SpecRollback::~DeepSeek4SpecRollback() {
    if (async_backend) {
        ggml_backend_synchronize(async_backend);
    }
    if (pinned_buf) {
        ggml_backend_buffer_free(pinned_buf);
    }
    if (device_buf) {
        ggml_backend_buffer_free(device_buf);
    }
}

void deepseek4_spec_rollback_save(const DeepSeek4Cache & cache,
                                  DeepSeek4SpecRollback & rollback,
                                  int raw_pos,
                                  int raw_count,
                                  ggml_backend_t backend,
                                  bool pinned_copy) {
    GGML_ASSERT(!pinned_copy || backend);
    spec_rollback_save(cache, rollback, backend,
                       /*async_copy=*/backend != nullptr, pinned_copy,
                       raw_pos, raw_count);
}

void deepseek4_spec_rollback_apply(const DeepSeek4SpecRollback & rollback,
                                   const DeepSeek4Weights & weights,
                                   DeepSeek4Cache & cache,
                                   int commit_pos,
                                   bool restore_prev) {
    spec_rollback_apply(rollback, weights, cache, commit_pos, restore_prev);
}

// Batched target verify + capture: wraps the existing multi-token
// deepseek4_step_layer_range (dynamic attention + batched HC), which never
// touches the fused single-token 23 tok/s path, with the Ds4VerifyHooks that
// add per-layer mean-over-HC capture and full per-position logits.
bool deepseek4_dspark_verify_forward(ggml_backend_t backend,
                                     int device,
                                     const DeepSeek4Weights & w,
                                     DeepSeek4Cache & cache,
                                     const std::vector<int> & capture_layer_ids,
                                     const float * embed,
                                     const int32_t * token_ids,
                                     int n_tokens,
                                     int kv_start,
                                     std::vector<int32_t> & argmax_out,
                                     std::vector<float> * logits_out,
                                     std::vector<float> & capture_out,
                                     DeepSeek4StepTelemetry * telemetry,
                                     bool allow_graph_reuse,
                                     MoeHybridStorage * moe_hybrid,
                                     MoeExpertComputeRuntime * expert_runtime,
                                     MoeHybridRoutingStats * routing_stats,
                                     DeepSeek4SpecBoundaryCheckpoint *
                                         boundary_checkpoint_out,
                                     Ds4VerifyWindowRows * window_rows) {
    const DeepSeek4RoctxPhaseScope roctx_phase(InferencePhase::Verify);
    std::vector<float> hc_state;
    std::vector<float> all_logits;
    std::vector<float> last_logits;
    std::vector<int32_t> gpu_argmax;
    Ds4VerifyHooks hooks;
    hooks.capture_layer_ids = &capture_layer_ids;
    hooks.capture_out = &capture_out;
    hooks.all_logits_out = &all_logits;
    hooks.argmax_out = &gpu_argmax;
    if (boundary_checkpoint_out) boundary_checkpoint_out->clear();
    hooks.boundary_checkpoint_out = boundary_checkpoint_out;
    hooks.window_rows = window_rows;
    hooks.prefer_argmax_only =
        spec_env_flag("LUCE_DS4_GPU_ARGMAX_VERIFY") && logits_out == nullptr;
    if (!deepseek4_step_layer_range(backend, device, w, cache, hc_state, embed, n_tokens, kv_start,
                                    0, w.n_layer, &last_logits, token_ids,
                                    telemetry, allow_graph_reuse,
                                    &hooks, moe_hybrid, expert_runtime,
                                    routing_stats)) {
        std::fprintf(stderr, "[ds4-verify] step_layer_range returned false (n_tokens=%d kv_start=%d)\n",
                     n_tokens, kv_start);
        return false;
    }
    if (hooks.prefer_argmax_only &&
        (int) gpu_argmax.size() == n_tokens) {
        argmax_out = std::move(gpu_argmax);
        return true;
    }
    if (n_tokens == 1 && (int) all_logits.size() < w.n_vocab &&
        (int) last_logits.size() >= w.n_vocab) {
        // The reference-exact q1 path reuses the normal AR graph. That graph
        // returns its logits through the regular output vector rather than
        // the verifier's q-wide hook.
        all_logits = last_logits;
    }
    if ((int) all_logits.size() < w.n_vocab * n_tokens) {
        std::fprintf(stderr, "[ds4-verify] all_logits too small: got=%zu need=%d (cap=%zu)\n",
                     all_logits.size(), w.n_vocab * n_tokens, capture_out.size());
        return false;
    }
    argmax_out.resize(n_tokens);
    for (int t = 0; t < n_tokens; t++) {
        const float * row = all_logits.data() + (size_t) t * w.n_vocab;
        int best = 0; float bv = row[0];
        for (int i = 1; i < w.n_vocab; i++) if (row[i] > bv) { bv = row[i]; best = i; }
        argmax_out[t] = best;
    }
    if (logits_out) *logits_out = std::move(all_logits);
    return true;
}

bool deepseek4_dspark_verify_tree_forward(ggml_backend_t backend,
                                          int device,
                                          const DeepSeek4Weights & w,
                                          DeepSeek4Cache & cache,
                                          const std::vector<int> & capture_layer_ids,
                                          const float * embed,
                                          const int32_t * token_ids,
                                          int n_tokens,
                                          int kv_start,
                                          Ds4VerifyTree & tree,
                                          std::vector<int32_t> & argmax_out,
                                          std::vector<float> * logits_out,
                                          std::vector<float> & capture_out,
                                          DeepSeek4StepTelemetry * telemetry,
                                          bool allow_graph_reuse,
                                          MoeHybridStorage * moe_hybrid,
                                          MoeExpertComputeRuntime * expert_runtime,
                                          MoeHybridRoutingStats * routing_stats) {
    const DeepSeek4RoctxPhaseScope roctx_phase(InferencePhase::Verify);
    std::vector<float> hc_state;
    std::vector<float> all_logits;
    std::vector<float> last_logits;
    std::vector<int32_t> gpu_argmax;
    Ds4VerifyHooks hooks;
    hooks.capture_layer_ids = &capture_layer_ids;
    hooks.capture_out = &capture_out;
    hooks.all_logits_out = &all_logits;
    hooks.argmax_out = &gpu_argmax;
    hooks.tree = &tree;
    hooks.prefer_argmax_only =
        spec_env_flag("LUCE_DS4_GPU_ARGMAX_VERIFY") && logits_out == nullptr;
    if (!deepseek4_step_layer_range(backend, device, w, cache, hc_state, embed, n_tokens, kv_start,
                                    0, w.n_layer, &last_logits, token_ids,
                                    telemetry, allow_graph_reuse,
                                    &hooks, moe_hybrid, expert_runtime,
                                    routing_stats)) {
        if (tree.status != Ds4TreeVerifyStatus::Declined) {
            tree.status = Ds4TreeVerifyStatus::ExecutionError;
            std::fprintf(stderr, "[ds4-verify-tree] step_layer_range execution failed (n_tokens=%d kv_start=%d)\n",
                         n_tokens, kv_start);
        }
        return false;
    }
    if (!tree.used_tree_graph || tree.status != Ds4TreeVerifyStatus::ExecutedOk) {
        if (tree.status != Ds4TreeVerifyStatus::Declined) {
            tree.status = Ds4TreeVerifyStatus::ExecutionError;
        }
        return false;
    }
    if (hooks.prefer_argmax_only && (int) gpu_argmax.size() == n_tokens) {
        argmax_out = std::move(gpu_argmax);
        return true;
    }
    if ((int) all_logits.size() < w.n_vocab * n_tokens) {
        tree.status = Ds4TreeVerifyStatus::ExecutionError;
        std::fprintf(stderr, "[ds4-verify-tree] all_logits too small: got=%zu need=%d\n",
                     all_logits.size(), w.n_vocab * n_tokens);
        return false;
    }
    argmax_out.resize((size_t) n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        const float * row = all_logits.data() + (size_t) t * w.n_vocab;
        int best = 0;
        float bv = row[0];
        for (int i = 1; i < w.n_vocab; ++i) {
            if (row[i] > bv) { bv = row[i]; best = i; }
        }
        argmax_out[(size_t) t] = best;
    }
    if (logits_out) *logits_out = std::move(all_logits);
    return true;
}

namespace {

struct Ds4PlannedTreeCopy {
    const ggml_tensor * src = nullptr;
    size_t src_off = 0;
    ggml_tensor * dst = nullptr;
    size_t dst_off = 0;
    size_t row_bytes = 0;
    bool on_dev_batch = false;
};

bool ds4_plan_tree_commit(ggml_backend_t backend,
                          const DeepSeek4Weights & w,
                          const DeepSeek4Cache & cache,
                          const Ds4VerifyTree & tree,
                          int kv_start,
                          const std::vector<int> & accepted_nodes,
                          const std::vector<int32_t> & accepted_tokens,
                          std::vector<Ds4PlannedTreeCopy> * plan_out,
                          bool validate_all_prefixes) {
    // Phase 1: Validate starting cursor, logical context capacity, tree
    // metadata, strict root-to-node chain, compressed/index counters, and
    // every source/destination tensor before writing any byte or counter.
    if (!tree.used_tree_graph || !tree.depths || !tree.parents ||
        kv_start < 0 || kv_start != cache.cur_pos ||
        accepted_nodes.empty() || accepted_nodes[0] != 0 ||
        accepted_nodes.size() != accepted_tokens.size() ||
        (int) accepted_nodes.size() > DS4_TOKENWISE_VERIFY_MAX_TOKENS ||
        (int) tree.raw_kv_out.size() != w.n_layer ||
        (int) cache.layers.size() != w.n_layer ||
        w.n_layer <= 0 || w.n_swa <= 0 ||
        (int) w.compress_ratios.size() < w.n_layer) {
        return false;
    }
    const ggml_tensor * raw0 = tree.raw_kv_out[0];
    if (!raw0 || raw0->ne[1] < 1 || raw0->ne[1] > DS4_TOKENWISE_VERIFY_MAX_TOKENS) {
        return false;
    }
    const int q_tree = (int) raw0->ne[1];
    const int accept = (int) accepted_nodes.size();
    if (accept > q_tree || tree.depths[0] != 0 || tree.parents[0] != -1) {
        return false;
    }
    if (kv_start > std::numeric_limits<int>::max() - accept) {
        return false;
    }
    if (cache.max_ctx > 0 && kv_start > cache.max_ctx - accept) {
        return false;
    }
    for (int k = 1; k < accept; ++k) {
        const int node = accepted_nodes[(size_t) k];
        const int prev = accepted_nodes[(size_t) (k - 1)];
        if (node <= prev || node >= q_tree ||
            tree.parents[node] != prev || tree.depths[node] != k) {
            return false;
        }
    }
    const int commit_pos = kv_start + accept;
    const bool use_batch_cuda = backend && ggml_backend_is_cuda(backend);
    ggml_backend_buffer_type_t dev_buft =
        use_batch_cuda ? ggml_backend_get_default_buffer_type(backend) : nullptr;

    if (plan_out) {
        plan_out->clear();
        plan_out->reserve((size_t) w.n_layer * (size_t) accept + 32u);
    }

    auto plan_row = [&](const ggml_tensor * src, int src_row,
                        ggml_tensor * dst, int dst_row) -> bool {
        if (!src || !dst || !src->buffer || !dst->buffer ||
            src->type != dst->type || src->ne[0] != dst->ne[0] ||
            src_row < 0 || src_row >= src->ne[1] ||
            dst_row < 0 || dst_row >= dst->ne[1]) {
            return false;
        }
        const size_t row_bytes = ggml_row_size(dst->type, dst->ne[0]);
        if (row_bytes == 0 || src->nb[1] < row_bytes || dst->nb[1] < row_bytes) {
            return false;
        }
        if (plan_out) {
            const bool dev_ok = use_batch_cuda &&
                ggml_backend_buffer_get_type(src->buffer) == dev_buft &&
                ggml_backend_buffer_get_type(dst->buffer) == dev_buft;
            plan_out->push_back({
                src, (size_t) src_row * src->nb[1],
                dst, (size_t) dst_row * dst->nb[1],
                row_bytes, dev_ok
            });
        }
        return true;
    };

    for (int il = 0; il < w.n_layer; ++il) {
        const DeepSeek4LayerCache & lc = cache.layers[(size_t) il];
        const int ratio = (int) w.compress_ratios[(size_t) il];
        const ggml_tensor * raw_src = tree.raw_kv_out[(size_t) il];
        if (!raw_src || raw_src->ne[1] != q_tree) return false;
        for (int k = 0; k < accept; ++k) {
            const int dst_row = (kv_start + k) % w.n_swa;
            if (!plan_row(raw_src, accepted_nodes[(size_t) k], lc.raw_kv, dst_row)) {
                return false;
            }
        }
        if (ratio > 0 && deepseek4_is_kv_source(w, il)) {
            const int expected_comp0 = kv_start / ratio;
            if (lc.n_comp != expected_comp0) return false;
            if (lc.index_comp_kv && lc.n_index_comp != expected_comp0) return false;
            const ggml_tensor * comp_src =
                (size_t) il < tree.comp_emit_kv_out.size() ? tree.comp_emit_kv_out[(size_t) il] : nullptr;
            const ggml_tensor * idx_src =
                (size_t) il < tree.comp_emit_index_out.size() ? tree.comp_emit_index_out[(size_t) il] : nullptr;
            if (ratio == 1) {
                if (!lc.comp_kv || commit_pos > lc.comp_kv->ne[1]) return false;
                if (lc.index_comp_kv && commit_pos > lc.index_comp_kv->ne[1]) return false;
                for (int k = 0; k < accept; ++k) {
                    const int dst_row = kv_start + k;
                    if (!plan_row(comp_src, accepted_nodes[(size_t) k], lc.comp_kv, dst_row)) {
                        return false;
                    }
                    if (lc.index_comp_kv &&
                        !plan_row(idx_src, accepted_nodes[(size_t) k], lc.index_comp_kv, dst_row)) {
                        return false;
                    }
                }
            } else if (ratio == 2) {
                if (!lc.comp_kv || (commit_pos / 2) > lc.comp_kv->ne[1]) return false;
                if (lc.index_comp_kv && (commit_pos / 2) > lc.index_comp_kv->ne[1]) return false;
                for (int k = 0; k < accept; ++k) {
                    const int pos_k = kv_start + k;
                    if ((pos_k & 1) == 1) {
                        const int dst_row = pos_k / 2;
                        if (!plan_row(comp_src, accepted_nodes[(size_t) k], lc.comp_kv, dst_row)) {
                            return false;
                        }
                        if (lc.index_comp_kv &&
                            !plan_row(idx_src, accepted_nodes[(size_t) k], lc.index_comp_kv, dst_row)) {
                            return false;
                        }
                    }
                }
                if (validate_all_prefixes) {
                    // Preflight validation must guarantee EVERY cancellation /
                    // callback-stop prefix (1..accept) that ends at an odd
                    // position has valid ratio-2 compressor state tensors.
                    const ggml_tensor * r2_kv =
                        (size_t) il < tree.r2_state_kv_out.size() ? tree.r2_state_kv_out[(size_t) il] : nullptr;
                    const ggml_tensor * r2_sc =
                        (size_t) il < tree.r2_state_score_out.size() ? tree.r2_state_score_out[(size_t) il] : nullptr;
                    for (int k = 0; k < accept; ++k) {
                        if (((kv_start + k + 1) & 1) == 1) {
                            const int node_k = accepted_nodes[(size_t) k];
                            if (!plan_row(r2_kv, node_k, lc.attn_compressor.state_kv, 0) ||
                                !plan_row(r2_sc, node_k, lc.attn_compressor.state_score, 0)) {
                                return false;
                            }
                        }
                    }
                } else if ((commit_pos & 1) == 1) {
                    const int last_node = accepted_nodes.back();
                    const ggml_tensor * r2_kv =
                        (size_t) il < tree.r2_state_kv_out.size() ? tree.r2_state_kv_out[(size_t) il] : nullptr;
                    const ggml_tensor * r2_sc =
                        (size_t) il < tree.r2_state_score_out.size() ? tree.r2_state_score_out[(size_t) il] : nullptr;
                    if (!plan_row(r2_kv, last_node, lc.attn_compressor.state_kv, 0) ||
                        !plan_row(r2_sc, last_node, lc.attn_compressor.state_score, 0)) {
                        return false;
                    }
                }
            } else {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

bool deepseek4_spec_validate_tree_commit(ggml_backend_t backend,
                                         const DeepSeek4Weights & w,
                                         const DeepSeek4Cache & cache,
                                         const Ds4VerifyTree & tree,
                                         int kv_start,
                                         const std::vector<int> & accepted_nodes,
                                         const std::vector<int32_t> & accepted_tokens) {
    return ds4_plan_tree_commit(backend, w, cache, tree, kv_start,
                                accepted_nodes, accepted_tokens, nullptr,
                                /*validate_all_prefixes=*/true);
}

bool deepseek4_spec_commit_tree(ggml_backend_t backend,
                                const DeepSeek4Weights & w,
                                DeepSeek4Cache & cache,
                                const Ds4VerifyTree & tree,
                                int kv_start,
                                const std::vector<int> & accepted_nodes,
                                const std::vector<int32_t> & accepted_tokens) {
    std::vector<Ds4PlannedTreeCopy> plan;
    if (!ds4_plan_tree_commit(backend, w, cache, tree, kv_start,
                              accepted_nodes, accepted_tokens, &plan,
                              /*validate_all_prefixes=*/false)) {
        return false;
    }
    const int accept = (int) accepted_nodes.size();
    const int commit_pos = kv_start + accept;

    // Phase 2: Execute validated copies (zero failure exits from here on).
    std::vector<ggml_cuda_copy_desc> descs;
    descs.reserve(plan.size());
    std::vector<uint8_t> host_bounce;
    for (const Ds4PlannedTreeCopy & c : plan) {
        if (c.on_dev_batch) {
            descs.push_back({
                (const uint8_t *) c.src->data + c.src_off,
                (uint8_t *) c.dst->data + c.dst_off,
                c.row_bytes
            });
        } else {
            host_bounce.resize(c.row_bytes);
            ggml_backend_tensor_get(c.src, host_bounce.data(), c.src_off, c.row_bytes);
            ggml_backend_tensor_set(c.dst, host_bounce.data(), c.dst_off, c.row_bytes);
        }
    }
    if (!descs.empty()) {
        ggml_backend_cuda_copy_batch_async(backend, descs.data(), (int) descs.size());
    }

    // Phase 3: Atomically publish counters, Engram history, and cur_pos.
    for (int il = 0; il < w.n_layer; ++il) {
        const int ratio = (int) w.compress_ratios[(size_t) il];
        if (ratio > 0 && deepseek4_is_kv_source(w, il)) {
            DeepSeek4LayerCache & lc = cache.layers[(size_t) il];
            lc.n_comp = commit_pos / ratio;
            if (lc.index_comp_kv) lc.n_index_comp = commit_pos / ratio;
        }
    }
    if (w.engram_runtime) {
        for (int k = 0; k < accept; ++k) {
            cache.engram_tokens.put(kv_start + k, accepted_tokens[(size_t) k]);
        }
    }
    cache.cur_pos = commit_pos;
    return true;
}

bool run_deepseek4_dspark_spec_decode(
        ggml_backend_t backend,
        int device,
        const DeepSeek4Weights & target_w,
        DeepSeek4Cache & target_cache,
        const DSparkDrafter & drafter,
        int committed,
        int last_tok,
        int n_gen,
        ThinkingBudget & budget,
        const float * prompt_feature_window,
        int win_len,
        std::vector<int32_t> & out_tokens,
        float * accept_rate_out,
        const std::function<bool(int32_t)> & on_token,
        MoeHybridStorage * moe_hybrid,
        MoeExpertComputeRuntime * expert_runtime,
        MoeHybridRoutingStats * routing_stats,
        DSparkSpecSampling * sampling,
        const std::function<bool()> & is_cancelled,
        luce::cluster::Ds4ClusterHooks * cluster_hooks) {
    const int n_embd = target_w.n_embd;
    // Cluster lockstep. Only a real
    // head/worker hook changes behaviour.
    const bool cluster_spec = cluster_hooks && cluster_hooks->is_cluster();
    const bool cluster_spec_head = cluster_spec && cluster_hooks->is_head();
    // Workers verify the head's draft block, never their own, so with
    // LUCE_CLUSTER_WORKER_SKIP_DRAFT=1 they skip the drafter forward and the
    // head. The drafter can then sit off the worker's dGPU (--draft-device),
    // which frees that memory for hot experts.
    // LUCE_CLUSTER_DRAFT_SPLIT: the drafter itself is split across the ranks
    // (half the heads and experts each, all-reduces in its graph), so every
    // rank runs it every step, in the same place in the collective order.
    const bool draft_split = cluster_spec && drafter.split_size > 1;
    // Dense-owner mode: the expert-only rank loads the drafter whole (never
    // split, see load_spec_drafter) and never runs it.
    const bool worker_skips_draft = cluster_spec && !cluster_spec_head && !draft_split &&
        ds4_cluster_worker_skips_draft(target_cache.cluster_rt);
    const uint64_t cluster_req = cluster_hooks ? cluster_hooks->current_request() : 0;
    // A cluster request that drafts carries no thinking budget (the head
    // decodes budgeted requests AR) and the head alone stops early (an empty
    // draft block tells the workers): every rank must keep the same tokens.
    if (cluster_spec && (!budget.settled() || is_cancelled)) {
        std::fprintf(stderr, "[ds4-spec] a cluster rank drafts with a thinking budget or a "
                     "local cancel check; refusing\n");
        return false;
    }
    const int n_tgt = drafter.n_target_layers;
    const int block = drafter.block_size;
    const int n_swa = target_w.n_swa;
    const int feat_row = n_tgt * n_embd;

    const bool debug = spec_env_flag("LUCE_DS4_DSPARK_DEBUG");
    const bool timing = spec_env_flag("LUCE_DS4_TIMING");
    const bool reference_exact =
        spec_env_flag("LUCE_DS4_SPEC_REFERENCE_EXACT");
    const bool full_snap = reference_exact ||
        spec_env_flag("LUCE_DS4_FULL_SNAP");
    const bool seq_verify_mode = reference_exact ||
        spec_env_flag("LUCE_DS4_SEQ_VERIFY");
    const InferencePhase roctx_phase = reference_exact
        ? InferencePhase::ReferenceExact
        : (seq_verify_mode ? InferencePhase::Sequential : InferencePhase::Batched);
    const DeepSeek4RoctxRange roctx_range(
        "ds4.spec_decode",
        {roctx_phase, n_gen, 0, target_w.n_layer, device});
    const bool async_rollback = spec_env_flag("LUCE_DS4_ASYNC_ROLLBACK");
    const bool pinned_rollback = spec_env_flag("LUCE_DS4_PINNED_ROLLBACK");
    // Kill switch for the q5 two-boundary checkpoint restore (falls back to
    // restore-and-replay) and the per-token diagnostic trace.
    const bool boundary_checkpoint_enabled =
        !spec_env_flag("LUCE_DS4_DISABLE_BOUNDARY_CHECKPOINT");
    const bool token_trace = spec_env_flag("LUCE_DS4_TOKEN_TRACE");
    if (spec_env_flag("LUCE_DS4_Q6_VERIFY")) {
        std::fprintf(stderr,
            "[ds4-spec] q=6 verification is unsupported; use q=5\n");
        return false;
    }
    const bool q5_verify =
        spec_env_flag("LUCE_DS4_Q5_VERIFY") && block >= 4;
    const bool wide_verify = q5_verify;
    const bool draft_overlap_probe =
        spec_env_flag("LUCE_DS4_DRAFT_OVERLAP_PROBE");
    const bool draft_overlap_reuse_context =
        spec_env_flag("LUCE_DS4_DRAFT_OVERLAP_REUSE_CONTEXT");
    if (reference_exact) {
        std::fprintf(stderr,
            "[ds4-spec] reference-exact verifier: sequential target replay "
            "with full rollback snapshots\n");
    }
    ggml_backend_t drafter_backend =
        drafter.core.backend ? drafter.core.backend : backend;
    const bool draft_overlap_probe_active =
        draft_overlap_probe && drafter_backend != backend;
    bool draft_overlap_probe_enabled = draft_overlap_probe_active;
    if (draft_overlap_probe && !draft_overlap_probe_active) {
        std::fprintf(stderr,
            "[ds4-spec] draft overlap probe requested without an independent "
            "in-process backend; probe disabled\n");
    }
    // Shared adaptive verify width is opt-in. The DS4-specific setting wins
    // over the global setting so one backend can be qualified in isolation.
    bool adaptive_width = adaptive_spec_width_globally_enabled();
    if (const char * raw = std::getenv("LUCE_DS4_ADAPTIVE_WIDTH")) {
        adaptive_width = raw[0] && std::strcmp(raw, "0") != 0;
    }
    // A drafter confidence head scores every candidate of this very step, so
    // the width follows the text as it changes instead of lagging behind an
    // acceptance estimate. The controller extends a head that covers fewer
    // depths than the q5 verifier with the learned conditional acceptance of
    // the remaining depth, and target feedback keeps refining that estimate
    // (kDs4ConfidenceDepths bounds the depths taken from the head).
    // LUCE_DS4_CONFIDENCE_WIDTH=0 is the kill switch back to the learned
    // acceptance policy for A/B runs and drafters with a miscalibrated head.
    const bool use_confidence_width = adaptive_width && !seq_verify_mode &&
        spec_env_default_on("LUCE_DS4_CONFIDENCE_WIDTH") &&
        drafter.confidence_w != nullptr && drafter.confidence_b != nullptr &&
        (drafter.confidence_dim == n_embd ||
         drafter.confidence_dim == n_embd + drafter.markov_rank);

    // The conservative fast path remains capped at the compression ratio.
    // The explicit wide path handles a second ratio-4 boundary in-graph and
    // restores/replays only a rejected prefix, avoiding full snapshots on the
    // overwhelmingly common all-accepted path.
    // V4.1 verifies each token through its decode lane, so no compressor
    // boundary limits its width, only the rollback staging does
    // (LUCE_DS4_SPEC_Q up to six); the default width measured best on the
    // R9700 + Strix Halo hybrid tier.
    const bool tokenwise_verify = target_w.hc_staggered_pre;
    const int fast_cap = tokenwise_verify
        ? std::min(block + 1, kRollbackMaxTokens)
        : std::min(block + 1,
                   q5_verify ? DS4_Q5_VERIFY_TOKENS
                             : DS4_CONSERVATIVE_VERIFY_MAX_TOKENS);
    int q_cap = full_snap ? block + 1
              : tokenwise_verify ? std::min(fast_cap, kDs4TokenwiseVerifyDefaultWidth)
              : fast_cap;
    if (const char * qs = std::getenv("LUCE_DS4_SPEC_Q")) {
        const int v = std::atoi(qs);
        if (v >= 2 && v <= block + 1) {
            q_cap = full_snap ? v : std::min(v, fast_cap);
        }
    }
    if (seq_verify_mode &&
        q_cap > DS4_CONSERVATIVE_VERIFY_MAX_TOKENS) {
        std::fprintf(stderr,
                     "[ds4-spec] sequential verify supports q<=%d; "
                     "capping requested q=%d to %d\n",
                     DS4_CONSERVATIVE_VERIFY_MAX_TOKENS, q_cap,
                     DS4_CONSERVATIVE_VERIFY_MAX_TOKENS);
        q_cap = DS4_CONSERVATIVE_VERIFY_MAX_TOKENS;
    }
    // See kDs4AdaptiveMinWidth / kDs4VerifyWidthCostMs for the policy.
    AdaptiveSpecWidth width_controller(
        q_cap, kDs4AdaptiveMinWidth, adaptive_width && !seq_verify_mode);
    std::vector<float> width_cost_ms((size_t) q_cap + 1, 0.0f);
    for (int width = kDs4AdaptiveMinWidth;
         width <= std::min(q_cap, DS4_TOKENWISE_VERIFY_MAX_TOKENS); ++width) {
        width_cost_ms[(size_t) width] = kDs4VerifyWidthCostMs[width];
    }
    // The table is one machine's curve: a shape that prices the widths this
    // machine has not measured yet, never mixed with its measurements.
    width_controller.set_relative_costs(width_cost_ms, AdaptiveSpecWidth::CostSeed::kShape);
    // Step costs belong to the machine and the context length, not to the
    // text: every request starts from the costs earlier ones measured at a
    // similar context (their warmup hold re-arms).
    static std::mutex width_costs_mu;
    static SpecWidthCostMemory width_costs;
    {
        std::lock_guard<std::mutex> lock(width_costs_mu);
        width_costs.load(width_controller, committed);
    }
    if (timing && width_controller.enabled()) {
        std::fprintf(stderr,
                     "[ds4-spec] adaptive width policy=%s\n",
                     use_confidence_width
                         ? "confidence (acceptance fallback)"
                         : "acceptance-and-cost");
    }

    // Snapshot backend for the legacy full-snapshot rollback path.
    ggml_backend_t snap_backend = ggml_backend_cpu_init();
    if (!snap_backend) { std::fprintf(stderr, "[ds4-spec] no CPU snapshot backend\n"); return false; }

    DeepSeek4DFlashTarget target(target_w, target_cache, backend, device, snap_backend,
                                 drafter.capture_layer_ids, drafter.mask_token_id,
                                 moe_hybrid, expert_runtime, routing_stats);
    DraftWeights dw = make_dspark_shim(drafter);
    DeepSeek4SpecRollback rollback;
    DeepSeek4StepTelemetry tel{};
    if (timing) target.set_telemetry(&tel);

    // Host feature window ring [feat_row, n_swa] of absolute positions
    // [committed-N .. committed-1]. Seed from the prefill window.
    std::vector<float> feat_win((size_t) feat_row * n_swa, 0.0f);
    int win_have = win_len > n_swa ? n_swa : win_len;
    if (prompt_feature_window && win_have > 0) {
        // copy the last win_have columns of the prefill window
        const int src_off = (win_len - win_have);
        std::memcpy(feat_win.data(),
                    prompt_feature_window + (size_t) src_off * feat_row,
                    sizeof(float) * (size_t) feat_row * win_have);
    }
    int feat_count = win_have;   // number of valid feature columns ending at committed-1

    auto push_features = [&](const float * cols, int count) {
        if (!cols || count <= 0) return;
        if (count >= n_swa) {
            std::memcpy(
                feat_win.data(), cols + (size_t) (count - n_swa) * feat_row,
                sizeof(float) * (size_t) feat_row * n_swa);
            feat_count = n_swa;
            return;
        }

        // Shift at most once per accepted speculative block. The old
        // per-column loop moved the full ~7.5 MiB window up to four times per
        // q4 step even though only the final contiguous suffix was observable.
        const int keep = std::min(feat_count, n_swa - count);
        const int drop = feat_count - keep;
        if (drop > 0 && keep > 0) {
            std::memmove(
                feat_win.data(), feat_win.data() + (size_t) drop * feat_row,
                sizeof(float) * (size_t) feat_row * keep);
        }
        std::memcpy(
            feat_win.data() + (size_t) keep * feat_row, cols,
            sizeof(float) * (size_t) feat_row * count);
        feat_count = keep + count;
    };

    int lt = last_tok;
    int pos = committed;      // absolute position of the seed (block slot 0)
    int n_generated = 0;
    long accept_sum = 0, offered_sum = 0, steps = 0;
    std::vector<long> width_steps((size_t) q_cap + 1, 0);
    bool ok = true;
    bool stop_requested = false;

    std::vector<float> noise_embed((size_t) n_embd * block);
    std::vector<int32_t> noise_ids(block);
    std::vector<float> local_hidden, confidence_hidden;
    std::vector<float> padded_hidden((size_t) n_embd * (block + 1), 0.0f);
    std::vector<float> padded_confidence_hidden((size_t) n_embd * (block + 1), 0.0f);
    std::vector<int32_t> draft_tok, tgt_am;
    draft_tok.reserve((size_t) q_cap);
    out_tokens.reserve(out_tokens.size() + (size_t) std::max(0, n_gen));
    std::vector<float> draft_confidence;
    std::vector<float> step_confidence;

    // Dynamic Verified Tree (V4.1 DDTree): uses the DSpark Markov head's real
    // branch-conditioned top-K distributions to expand high-probability branches
    // when uncertain (e.g. prose) and collapse to a straight chain when confident.
    const int ddtree_max_q = deepseek4_fused_verify_max_tokens(target_w, moe_hybrid);
    const bool ddtree_fused_eligible =
        spec_env_flag("LUCE_DS4_FUSED_VERIFY") &&
        (!moe_hybrid ||
         (!expert_runtime && moe_hybrid->materialized_cold_experts &&
          moe_hybrid->cold_backend_kind == MoeHybridColdBackend::Gpu &&
          moe_hybrid->cold_backend && moe_hybrid->cold_backend != backend));
    const bool ddtree_enabled = spec_env_flag("LUCE_DS4_DDTREE") &&
        tokenwise_verify && ddtree_fused_eligible && ddtree_max_q >= 3 &&
        !sampling && !cluster_spec && !seq_verify_mode &&
        !full_snap && !target.lm_head_has_lora() &&
        dw.dspark.enabled && dw.dspark.markov_w1 && dw.dspark.markov_w2;
    const int ddtree_budget = [&] {
        const char * v = std::getenv("LUCE_DS4_DDTREE_BUDGET");
        const int req = (v && *v) ? std::atoi(v) : 6;
        return std::clamp(req, 2, std::max(2, ddtree_max_q - 1));
    }();
    const float ddtree_tau = [&] {
        const char * v = std::getenv("LUCE_DS4_DDTREE_TAU");
        if (!v || !*v) return 2.5f;
        const float req = std::strtof(v, nullptr);
        return req > 0.0f ? req : std::numeric_limits<float>::infinity();
    }();
    const int ddtree_topk = [&] {
        const char * v = std::getenv("LUCE_DS4_DDTREE_TOPK");
        const int req = (v && *v) ? std::atoi(v) : 4;
        return std::clamp(req, 2, 8);
    }();
    const float ddtree_temp = [&] {
        const char * v = std::getenv("LUCE_DS4_DDTREE_TEMP");
        const float req = (v && *v) ? std::strtof(v, nullptr) : 1.0f;
        return req > 0.05f ? req : 1.0f;
    }();
    const bool ddtree_chain_seed = spec_env_flag("LUCE_DS4_DDTREE_CHAIN_SEED");
    long ddtree_tree_steps = 0;
    long ddtree_chain_steps = 0;
    long ddtree_nodes_sum = 0;
    long ddtree_commit_sum = 0;
    std::vector<float> tree_feats_buf;

    // Cumulative phase timings (ms).
    double tm_draft = 0, tm_head = 0, tm_save = 0, tm_verify = 0, tm_apply = 0, tm_feat = 0;
    double tm_probe_submit = 0, tm_probe_wait = 0;
    double tm_sample = 0;
    std::vector<float> spec_logits;
    std::vector<std::vector<std::pair<float, int>>> spec_rows;
    std::vector<std::vector<int32_t>> spec_hist;   // per-row sampler history
    std::unique_ptr<DSparkRowPool> row_pool;       // created on the first sampled step
    if (sampling) target.set_keep_logits(true);   // verify returns every row's logits
    const SpecClock::time_point run_t0 = SpecClock::now();

    // LUCE_CLUSTER_DRAFT_VOCAB_SPLIT=1 (two ranks): the draft head reads the
    // target's whole lm_head every step on the head's dGPU while the worker's
    // waits for the block. Split it like the verifier's
    // head (LUCE_CLUSTER_VOCAB_SPLIT): each rank projects its half of the
    // vocabulary and of the Markov bias, the head's hidden states reach the
    // worker exactly, and the ranks agree on every depth's token in the graph.
    // Same tokens as the unsplit head. Both ranks run it once per step, the
    // worker right before it waits for the head's block.
    Ds4ClusterRuntime * split_rt = target_cache.cluster_rt;
    const bool draft_vocab_split = cluster_spec && split_rt && split_rt->size() == 2 &&
        split_rt->fast && split_rt->fast->ok() && q_cap >= 2 &&
        ds4_cluster_split_draft_vocab(split_rt);
    DsparkVocabSplit vocab_split;
    if (draft_vocab_split) {
        const int split_rank = split_rt->rank();
        ggml_tensor * head = target.lm_head_tensor();
        const int64_t V = head->ne[1];
        const int64_t half = ((V / 2) + 255) / 256 * 256;
        vocab_split.row_offset = split_rank == 0 ? 0 : half;
        vocab_split.n_rows = split_rank == 0 ? half : V - half;
        vocab_split.markov_w1 = dw.dspark.markov_w1;
        vocab_split.markov_w2 = dw.dspark.markov_w2;
        if (vocab_split.row_offset != 0 || !spec_tensor_on(dw.dspark.markov_w1, backend) ||
            !spec_tensor_on(dw.dspark.markov_w2, backend)) {
            static SplitMarkovCopies split_copies;
            if (!split_markov_copies(split_copies, dw, backend, vocab_split.row_offset,
                                     vocab_split.n_rows)) {
                std::fprintf(stderr, "[ds4-spec] draft vocab split: Markov weight copy failed\n");
                return false;
            }
            vocab_split.markov_w1 = split_copies.w1;
            vocab_split.markov_w2 = split_copies.w2;
        }
        const int64_t r0 = vocab_split.row_offset;
        // A split drafter leaves the same hidden states on every rank.
        if (draft_split) {
            vocab_split.share = [](ggml_context *, ggml_tensor * t) { return t; };
        } else {
            vocab_split.share = [split_rt](ggml_context * ctx, ggml_tensor * t) {
                return ds4_cluster_broadcast_exact_node(ctx, t, *split_rt);
            };
        }
        vocab_split.pick = [split_rt, r0, split_rank](ggml_context * ctx, ggml_tensor * logits) -> ggml_tensor * {
            ggml_tensor * pair = ggml_ds4_argmax_pair(ctx, logits, (int) r0, split_rank, 2);
            pair = ds4_cluster_allreduce_node(ctx, pair, *split_rt, /*inplace=*/true);
            return pair ? ggml_ds4_argmax_pick(ctx, pair, 2) : nullptr;
        };
        vocab_split.id = split_rt;
        static bool split_reported = false;
        if (!split_reported) {
            split_reported = true;
            std::fprintf(stderr, "[ds4-spec] draft vocab split: rank %d rows %lld..%lld of %lld (%s Markov weights)\n",
                         split_rank, (long long) r0, (long long) (r0 + vocab_split.n_rows), (long long) V,
                         vocab_split.markov_w1 == dw.dspark.markov_w1 ? "drafter's" : "copied");
        }
    }
    // One split head per step on every rank, in the same place in the
    // collective order: the head's own, or one whose tokens nobody reads.
    const auto run_split_head = [&](const float * hidden, bool read, std::vector<int32_t> & toks,
                                    std::vector<float> * conf, const float * conf_hidden) {
        const ScopedCudaGraphOverrides head_products(
            /*disable_graphs=*/false, /*mmvq_max_ncols=*/0,
            /*skip_property_check=*/false, /*ds4_mix_mmv_max_tokens=*/0,
            /*mmvq_batch_invariant=*/true);
        split_rt->node_error.clear();
        const bool ran = dspark_markov_chain_vocab_split(
            dw, backend, target.lm_head_tensor(), vocab_split, hidden, q_cap - 1, lt, read,
            toks, conf, conf_hidden);
        if (ran && read && !split_rt->node_error.empty()) {
            std::fprintf(stderr, "[ds4-spec] draft vocab split: %s\n", split_rt->node_error.c_str());
            return false;
        }
        return ran;
    };

    while (n_generated < n_gen) {
        if (is_cancelled && is_cancelled()) break;
        const SpecClock::time_point step_t0 = SpecClock::now();
        const int ctx_len = feat_count < n_swa ? feat_count : n_swa;
        // The close sequence is under way: verify its remaining tokens as
        // forced drafts instead of asking the drafter.
        const bool forcing = budget.injecting();

        // Noise block = [seed] + [MASK]*(block-1).
        SpecClock::time_point t0 = SpecClock::now();
        if (q_cap >= 2 && (draft_split || (!forcing && !worker_skips_draft))) {
            noise_ids[0] = lt;
            for (int i = 1; i < block; i++) {
                noise_ids[i] = drafter.mask_token_id;
            }
            if (!target.embed_tokens(
                    noise_ids.data(), block, noise_embed.data())) {
                std::fprintf(stderr,
                    "[ds4-spec] draft embedding lookup failed\n");
                ok = false;
                break;
            }

            // Drafter forward -> block normed hidden states.
            const bool draft_ok = deepseek4_dspark_draft_forward(
                drafter_backend,
                drafter, noise_embed.data(),
                ctx_len > 0 ? feat_win.data() : nullptr,
                ctx_len, pos, local_hidden,
                use_confidence_width ? &confidence_hidden : nullptr);
            if (!draft_ok) {
                std::fprintf(stderr, "[ds4-spec] drafter forward failed\n");
                ok = false;
                break;
            }
        }
        tm_draft += spec_ms_since(t0);
        if (debug && wide_verify && steps == 0) {
            std::fprintf(stderr, "[ds4-wide] draft-ready block=%d hidden=%zu\n",
                         block, local_hidden.size());
        }

        if (debug) {
            size_t lh_nan = 0; double lh_ss = 0;
            for (float v : local_hidden) { if (!std::isfinite(v)) lh_nan++; else lh_ss += (double) v * v; }
            std::fprintf(stderr, "[ds4-spec] hidden nnan=%zu/%zu rms=%.4f ctx_len=%d\n",
                         lh_nan, local_hidden.size(),
                         lh_nan < local_hidden.size() ? std::sqrt(lh_ss / (double) local_hidden.size()) : 0.0,
                         ctx_len);
        }

        // DSpark Markov chain over the first q_cap-1 candidates. Reference
        // predicts token i+1 from block slot i, so prepend a dummy row 0 and
        // let the (row-0-skipping) chain use slots 1..q-1.
        t0 = SpecClock::now();
        draft_tok.clear();
        draft_confidence.clear();
        bool ds_ok = false;
        bool split_head_ran = false;
        // Batched-verify exactness: the batch must not cross a ratio-4
        // boundary except at its last token (state rows stay distinct and the
        // comp emission matches AR). Boundaries sit at p % 4 == 3. The
        // sequential verify has no such limit.
        // The fused verifier handles a ratio-4 compressor boundary at any
        // position inside the batch.  Keep the legacy boundary clamp only for
        // the dynamic batched path; otherwise "fixed q3" degenerates into q1
        // whenever pos % 4 == 3 and pays a full target verify for one token.
        static const bool fused_verify_mode = [] {
            const char * v = std::getenv("LUCE_DS4_FUSED_VERIFY");
            return v && *v && *v != '0';
        }();
        int q_step_cap = tokenwise_verify ? q_cap
                       : (seq_verify_mode || fused_verify_mode)
                       ? std::min(
                             q_cap,
                             q5_verify ? DS4_Q5_VERIFY_TOKENS
                                       : DS4_CONSERVATIVE_VERIFY_MAX_TOKENS)
                       : std::min(
                             q_cap,
                             DS4_CONSERVATIVE_VERIFY_MAX_TOKENS - (pos & 3));
        // A calibrated confidence head already predicts this individual
        // step. Do not stack the slower acceptance-regime cap on top of it;
        // acceptance feedback remains the fallback and drives q5/artifacts
        // without confidence metadata.
        if (!use_confidence_width && !forcing) {
            q_step_cap = width_controller.next_width_cost_aware(
                {}, q_step_cap);
        }
        // ── Dynamic Verified Tree (V4.1 DDTree) branch ──
        // Runs when LUCE_DS4_DDTREE=1 and this step has room in the KV cache
        // and does not straddle a top-k or candidate-block boundary. Straight
        // trees fall straight through into the chain verifier below with zero
        // tree-compaction overhead.
        const int remaining_out_tree = std::max(1, n_gen - n_generated);
        bool ddtree_handled_head = false;
        if (ddtree_enabled && !forcing && remaining_out_tree >= 2 && !worker_skips_draft) {
            const int tree_L = std::min(block, remaining_out_tree - 1);
            const int tree_budget = std::min(ddtree_budget, ddtree_max_q - 1);
            DDTree tree;
            bool tree_ok = false;
            {
                const ScopedCudaGraphOverrides head_products(
                    /*disable_graphs=*/false, /*mmvq_max_ncols=*/0,
                    /*skip_property_check=*/false, /*ds4_mix_mmv_max_tokens=*/0,
                    /*mmvq_batch_invariant=*/true);
                tree_ok = dspark_markov_build_ddtree_gpu(
                    dw, backend, target.lm_head_tensor(), local_hidden.data(),
                    tree_L, ddtree_topk, tree_budget, lt,
                    ddtree_temp, ddtree_tau, ddtree_chain_seed, tree);
            }
            if (tree_ok && tree.n_nodes >= 1) {
                bool is_chain = true;
                for (int i = 1; i <= tree.n_nodes; ++i) {
                    if (tree.parents[(size_t) i] != i - 1) {
                        is_chain = false;
                        break;
                    }
                }
                const int q_tree = 1 + tree.n_nodes;
                // Shared exactness, KV capacity, and boundary predicate matching
                // the fused tree verifier (zero arithmetic or admission drift).
                const bool tree_safe = !is_chain &&
                    deepseek4_fused_tree_verify_supported(
                        target_w, target_cache, moe_hybrid, pos, q_tree);
                if (tree_safe) {
                    tm_head += spec_ms_since(t0);
                    std::vector<int32_t> tree_tokens((size_t) q_tree);
                    std::vector<int32_t> tree_depths((size_t) q_tree);
                    std::vector<int32_t> tree_parents((size_t) q_tree);
                    std::vector<uint8_t> tree_vis((size_t) q_tree, 0);
                    tree_tokens[0] = lt;
                    tree_depths[0] = 0;
                    tree_parents[0] = -1;
                    for (int i = 0; i < tree.n_nodes; ++i) {
                        tree_tokens[(size_t) (1 + i)] = tree.token_ids[(size_t) i];
                        tree_depths[(size_t) (1 + i)] = tree.depths[(size_t) i];
                        tree_parents[(size_t) (1 + i)] = tree.parents[(size_t) (1 + i)];
                    }
                    for (int i = 0; i < q_tree; ++i) {
                        uint8_t mask = 0;
                        for (int j = 0; j < q_tree; ++j) {
                            if (tree.visibility[(size_t) i * q_tree + j]) mask |= (uint8_t) (1u << j);
                        }
                        tree_vis[(size_t) i] = mask;
                    }
                    t0 = SpecClock::now();
                    Ds4VerifyTree tree_res;
                    const bool v_ok = target.verify_tree(
                        tree_tokens, tree_depths, tree_parents, tree_vis,
                        pos, tgt_am, tree_res);
                    tm_verify += spec_ms_since(t0);
                    if (!v_ok && tree_res.status == Ds4TreeVerifyStatus::Declined) {
                        // Fused tree verifier explicitly declined admission or
                        // graph build before execution (committed state untouched):
                        // fall through cleanly to rank-0 linear chain.
                    } else if (!v_ok) {
                        std::fprintf(stderr, "[ds4-spec] tree verify execution failed\n");
                        ok = false;
                        break;
                    } else {
                        int bonus = -1;
                        int last_node = 0;
                        std::vector<int> path = follow_verified_tree(tree, tgt_am.data(), bonus, &last_node);
                        int accept = (int) path.size();
                        std::vector<int32_t> accepted_tokens((size_t) accept);
                        for (int k = 0; k < accept; ++k) {
                            accepted_tokens[(size_t) k] = tree_tokens[(size_t) path[(size_t) k]];
                        }
                        // Phase 1 validation of the full accepted path (and thus
                        // every prefix) BEFORE invoking callbacks or budget.
                        if (!deepseek4_spec_validate_tree_commit(
                                backend, target_w, target_cache, tree_res,
                                pos, path, accepted_tokens)) {
                            std::fprintf(stderr, "[ds4-spec] tree commit validation failed\n");
                            ok = false;
                            break;
                        }
                        // Emit token-by-token matching the linear chain contract
                        // (deepseek4_dspark.h): cancellation, callback stop, EOS,
                        // and ThinkingBudget cuts truncate `accept` before commit,
                        // feature push, and acceptance accounting.
                        const bool budget_was_forced = budget.forced_close();
                        bool hit_eos = false;
                        for (int i = 1; i <= accept; ++i) {
                            if (is_cancelled && is_cancelled()) {
                                stop_requested = true;
                                accept = std::max(1, i - 1);
                                bonus = accepted_tokens[(size_t) (i - 1)];
                                break;
                            }
                            const int32_t candidate = i < accept ? accepted_tokens[(size_t) i] : bonus;
                            const ThinkingBudget::Decision decision = budget.apply(candidate);
                            const int32_t t = decision.token;
                            if (decision.cut) {
                                accept = i;
                                bonus = t;
                            }
                            if (token_trace) {
                                std::fprintf(stderr,
                                             "[ds4-spec-token] out=%d step=%ld slot=%d token=%d%s (tree)\n",
                                             n_generated, steps, i, t,
                                             i == accept ? " bonus" : "");
                            }
                            out_tokens.push_back(t);
                            n_generated++;
                            if (on_token && !stop_requested && !on_token(t)) stop_requested = true;
                            hit_eos = target.is_eos(t);
                            if (hit_eos || stop_requested) {
                                accept = i;
                                bonus = t;
                                break;
                            }
                        }
                        path.resize((size_t) accept);
                        accepted_tokens.resize((size_t) accept);
                        const bool close_bonus = !budget_was_forced && budget.forced_close();

                        t0 = SpecClock::now();
                        if (!deepseek4_spec_commit_tree(
                                backend, target_w, target_cache, tree_res,
                                pos, path, accepted_tokens)) {
                            std::fprintf(stderr, "[ds4-spec] tree commit failed\n");
                            ok = false;
                            break;
                        }
                        tm_apply += spec_ms_since(t0);

                        t0 = SpecClock::now();
                        const std::vector<float> & feats = target.last_features();
                        tree_feats_buf.resize((size_t) accept * feat_row);
                        for (int k = 0; k < accept; ++k) {
                            std::memcpy(
                                tree_feats_buf.data() + (size_t) k * feat_row,
                                feats.data() + (size_t) path[(size_t) k] * feat_row,
                                sizeof(float) * (size_t) feat_row);
                        }
                        push_features(tree_feats_buf.data(), accept);
                        tm_feat += spec_ms_since(t0);

                        pos += accept;
                        lt = bonus;
                        const bool hook_step = close_bonus;
                        if (!hook_step) {
                            accept_sum += (accept - 1);
                            offered_sum += tree.n_nodes;
                        }
                        ddtree_tree_steps++;
                        ddtree_nodes_sum += q_tree;
                        ddtree_commit_sum += accept;
                        steps++;
                        if (timing && (steps <= 4 || (steps & 31) == 0)) {
                            std::fprintf(stderr,
                                "[ds4-spec-t] step=%ld q=%d(tree) acc=%d | draft=%.1f head=%.1f save=%.1f "
                                "verify=%.1f apply=%.1f feat=%.1f ms (cum means)\n",
                                steps, q_tree, accept,
                                tm_draft / steps, tm_head / steps, tm_save / steps,
                                tm_verify / steps, tm_apply / steps, tm_feat / steps);
                        }
                        if (hit_eos || stop_requested) break;
                        continue;
                    }
                }
                // Straight chain (or boundary step): follow the tree's rank-0 chain
                // through the zero-overhead chain verifier below!
                draft_tok.push_back(lt);
                int cur_n = 0;
                while ((int) draft_tok.size() < q_step_cap) {
                    int next_n = -1;
                    for (int i = 1; i <= tree.n_nodes; ++i) {
                        if (tree.parents[(size_t) i] == cur_n) { next_n = i; break; }
                    }
                    if (next_n < 0) break;
                    draft_tok.push_back(tree.token_ids[(size_t) (next_n - 1)]);
                    cur_n = next_n;
                }
                ds_ok = true;
                ddtree_handled_head = true;
                ddtree_chain_steps++;
            }
        }
        if (ddtree_handled_head) {
            // Chain extracted from DDTree above; skip duplicate Markov chain head.
        } else if (forcing) {
            draft_tok.push_back(lt);
            const int pending = (int) budget.pending_close_tokens();
            const int k = std::min(pending, std::max(0, q_step_cap - 1));
            for (int i = 0; i < k; i++) {
                draft_tok.push_back(budget.pending_close_token((size_t) i));
            }
            ds_ok = true;
        } else if (q_step_cap >= 2 && !worker_skips_draft) {
            std::memcpy(padded_hidden.data() + n_embd, local_hidden.data(),
                        sizeof(float) * (size_t) n_embd * block);
            if (use_confidence_width) {
                std::memcpy(padded_confidence_hidden.data() + n_embd,
                            confidence_hidden.data(),
                            sizeof(float) * (size_t) n_embd * block);
            }
            if (draft_vocab_split) {
                // Every depth the head always offers, so the worker's graph
                // matches; the controller's narrower cap keeps the prefix.
                split_head_ran = true;
                if (!run_split_head(padded_hidden.data(), /*read=*/true, draft_tok,
                                    use_confidence_width ? &draft_confidence : nullptr,
                                    use_confidence_width ? padded_confidence_hidden.data() : nullptr)) {
                    std::fprintf(stderr, "[ds4-spec] split draft head failed\n");
                    ok = false;
                    break;
                }
                ds_ok = true;
                if ((int) draft_tok.size() > q_step_cap) draft_tok.resize((size_t) q_step_cap);
                if ((int) draft_confidence.size() > q_step_cap - 1) {
                    draft_confidence.resize((size_t) std::max(0, q_step_cap - 1));
                }
            } else if (!target.lm_head_has_lora()) {
                // The head projects every candidate column through the
                // vocabulary rows; batch-invariant products read those rows
                // once for all columns on the single-column kernel (the RDNA4
                // Q8_0 path).
                const ScopedCudaGraphOverrides head_products(
                    /*disable_graphs=*/false, /*mmvq_max_ncols=*/0,
                    /*skip_property_check=*/false, /*ds4_mix_mmv_max_tokens=*/0,
                    /*mmvq_batch_invariant=*/true);
                ds_ok = dspark_markov_correct_greedy_chain_fused(
                            dw, backend, target.lm_head_tensor(), padded_hidden.data(),
                            q_step_cap, lt, draft_tok,
                            use_confidence_width ? &draft_confidence : nullptr,
                            use_confidence_width
                                ? padded_confidence_hidden.data() : nullptr,
                            nullptr);
            } else {
                ds_ok = false;
            }
            if (!ds_ok) {
                ds_ok = dspark_markov_correct_greedy_chain(dw, backend, target,
                            padded_hidden.data(), q_step_cap, lt, 0.0f, draft_tok);
            }
            if (!ds_ok || (int) draft_tok.size() < 2) {
                // Fallback: plain projection of the block hiddens.
                std::vector<int32_t> pj;
                if (!target.project_hidden_to_tokens(
                        local_hidden.data(), q_step_cap - 1, pj)) {
                    std::fprintf(stderr,
                        "[ds4-spec] draft projection fallback failed\n");
                    ok = false;
                    break;
                }
                draft_tok.clear();
                draft_tok.push_back(lt);
                for (int i = 0; i < q_step_cap - 1; i++) {
                    draft_tok.push_back(pj[(size_t) i]);
                }
            }
        } else {
            draft_tok.push_back(lt);   // q=1: seed only, no speculation
        }
        // Confidence estimates are conditional per candidate. Select the
        // width with the best predicted committed-tokens/step-cost ratio;
        // this avoids treating a narrower verifier as proportionally cheaper
        // when q3 and q4 are nearly the same cost on gfx1151.
        if (forcing || ddtree_handled_head) {
            // Forced drafts and DDTree-pruned chains keep their width.
        } else if (use_confidence_width && !draft_confidence.empty()) {
            const size_t conf_limit = tokenwise_verify
                ? draft_confidence.size()
                : (size_t) kDs4ConfidenceDepths;
            if (draft_confidence.size() > conf_limit) {
                step_confidence.assign(draft_confidence.begin(),
                                       draft_confidence.begin() + (ptrdiff_t) conf_limit);
            } else {
                step_confidence = draft_confidence;
            }
            const int selected_q = width_controller.next_width_cost_aware(
                step_confidence, (int) draft_tok.size());
            if ((int) draft_tok.size() > selected_q) draft_tok.resize((size_t) selected_q);
        } else if (use_confidence_width && !seq_verify_mode) {
            const int selected_q = width_controller.next_width((int)draft_tok.size());
            if ((int)draft_tok.size() > selected_q) {
                draft_tok.resize((size_t)selected_q);
            }
        }
        if ((int) draft_tok.size() > q_step_cap) draft_tok.resize(q_step_cap);
        // A step emits at most q tokens (kept candidates + bonus); never verify
        // more than the request can still emit, or the cache would commit
        // tokens (drafted or forced close tokens) that are never returned.
        const int remaining_out = std::max(1, n_gen - n_generated);
        if ((int) draft_tok.size() > remaining_out) draft_tok.resize((size_t) remaining_out);
        // The split draft head runs on every rank every step: here on a worker
        // (it then waits for the head's block below with its share already
        // queued) and on a head step that did not project (forced tokens).
        if (draft_vocab_split && !split_head_ran) {
            std::vector<int32_t> unused_tok;
            if (!run_split_head((cluster_spec_head || draft_split) ? padded_hidden.data() : nullptr,
                                /*read=*/cluster_spec_head, unused_tok, nullptr, nullptr)) {
                std::fprintf(stderr, "[ds4-spec] split draft head failed\n");
                ok = false;
                break;
            }
        }
        // Cluster lockstep: the head's draft block is authoritative. Every
        // rank drafts (the drafter forwards run concurrently on all ranks, so
        // the redundant work costs no wall-clock and keeps every feature
        // window warm), but only rank 0's block and adaptive width are
        // verified, so the verify batch is identical everywhere. An EMPTY
        // block is the head's end marker for a head-only stop (cancel).
        if (cluster_spec_head) {
            std::string err;
            if (!cluster_hooks->decide_draft(cluster_req, (uint32_t) steps, pos, draft_tok, &err)) {
                std::fprintf(stderr, "[ds4-spec] cluster draft broadcast failed: %s\n", err.c_str());
                ok = false;
                break;
            }
        } else if (cluster_spec) {
            std::string err;
            const bool got_draft =
                cluster_hooks->decide_draft(cluster_req, (uint32_t) steps, pos, draft_tok, &err);
            if (!got_draft) {
                std::fprintf(stderr, "[ds4-spec] cluster draft missing: %s\n", err.c_str());
                ok = false;
                break;
            }
            if (draft_tok.empty()) {
                stop_requested = true;
                break;
            }
            if (draft_tok[0] != lt) {
                std::fprintf(stderr, "[ds4-spec] cluster draft seed %d != local seed %d\n",
                             draft_tok[0], lt);
                ok = false;
                break;
            }
        }
        const int q = (int) draft_tok.size();   // seed + candidates
        if (q >= 0 && q <= q_cap) width_steps[(size_t) q]++;
        tm_head += spec_ms_since(t0);
        if (debug && wide_verify && steps == 0) {
            std::fprintf(stderr, "[ds4-wide] head-ready q=%d\n", q);
        }

        if (debug) {
            std::fprintf(stderr, "[ds4-spec] dbg ds_ok=%d q=%d lt=%d draft=[%d %d %d %d]\n",
                         (int) ds_ok, q, lt,
                         q > 0 ? draft_tok[0] : -1, q > 1 ? draft_tok[1] : -1,
                         q > 2 ? draft_tok[2] : -1, q > 3 ? draft_tok[3] : -1);
        }

        // Feasibility-only control: duplicate the current draft and discard it.
        bool probe_inflight = false;
        if (draft_overlap_probe_enabled && q_cap >= 2 && !forcing) {   // no fresh draft on forced steps
            const SpecClock::time_point probe_t0 = SpecClock::now();
            probe_inflight = draft_overlap_reuse_context
                ? deepseek4_dspark_draft_forward_async_reuse_context(
                    drafter_backend, drafter, noise_embed.data(), ctx_len, pos)
                : deepseek4_dspark_draft_forward_async(
                    drafter_backend, drafter, noise_embed.data(),
                    ctx_len > 0 ? feat_win.data() : nullptr, ctx_len, pos);
            tm_probe_submit += spec_ms_since(probe_t0);
            if (!probe_inflight) {
                draft_overlap_probe_enabled = false;
                std::fprintf(stderr,
                    "[ds4-spec] draft overlap probe launch failed; disabling\n");
            }
        }

        // ── Rollback state save (cheap) or legacy full snapshot ──
        t0 = SpecClock::now();
        if (full_snap) {
            if (!target.snapshot_kv()) {
                std::fprintf(stderr, "[ds4-spec] snapshot failed\n");
                ok = false;
                break;
            }
        } else {
            spec_rollback_save(
                target_cache, rollback, backend,
                async_rollback || pinned_rollback, pinned_rollback,
                pos, q);
        }
        tm_save += spec_ms_since(t0);
        if (debug && wide_verify && steps == 0) {
            std::fprintf(stderr, "[ds4-wide] rollback-ready rows=%d\n",
                         rollback.raw_count);
        }

        // First ratio-4 boundary position at or after the seed (p % 4 == 3).
        const int first_boundary = deepseek4_first_ratio4_boundary(pos);
        const bool boundary_crossed = first_boundary <= pos + q - 1;
        const bool multiple_boundaries_crossed =
            deepseek4_verify_crosses_multiple_ratio4_boundaries(pos, q);

        // ── ONE batched verify (writes cache + captures features for all q) ──
        t0 = SpecClock::now();
        int verify_last = -1;
        if (debug && wide_verify && steps == 0) {
            std::fprintf(stderr, "[ds4-wide] verify-begin q=%d pos=%d\n", q, pos);
        }
        const bool verify_ok =
            target.verify_batch(draft_tok, pos, verify_last, &tgt_am);
        tm_verify += spec_ms_since(t0);
        if (probe_inflight) {
            const SpecClock::time_point probe_t0 = SpecClock::now();
            deepseek4_dspark_draft_wait(drafter_backend);
            tm_probe_wait += spec_ms_since(probe_t0);
        }
        // Drop the whole verified batch from the cache (restore to pos).
        const auto undo_verify = [&] {
            if (full_snap) {
                if (!target.restore_kv()) {
                    std::fprintf(stderr, "[ds4-spec] restore after verify failure failed\n");
                }
            } else {
                spec_rollback_apply(
                    rollback, target_w, target_cache, pos, boundary_crossed);
            }
        };
        if (!verify_ok) {
            undo_verify();
            std::fprintf(stderr, "[ds4-spec] verify failed\n");
            ok = false;
            break;
        }

        // Accept the longest matching prefix. accept counts the seed (slot 0)
        // plus each candidate the target agrees with.
        int accept = 1;
        int bonus = -1;
        if (forcing) {
            // Every forced candidate is kept; the bonus is the target's next
            // token after the last one, drawn with the request's sampler.
            accept = q;
            // While close tokens remain after this step's forced candidates,
            // the hook replaces the bonus with the next one; only the step that
            // finishes the sequence keeps it (the first answer token).
            const bool bonus_kept = (size_t) (q - 1) >= budget.pending_close_tokens();
            if (sampling && bonus_kept) {
                t0 = SpecClock::now();
                if (!target.read_verify_logits(q, spec_logits)) {
                    undo_verify();
                    std::fprintf(stderr, "[ds4-spec] sampling: verify logits unavailable\n");
                    ok = false;
                    break;
                }
                if (spec_rows.empty()) spec_rows.resize(1);
                if (spec_hist.empty()) spec_hist.resize(1);
                dspark_row_history(sampling->cfg, sampling->history, draft_tok.data(), q - 1,
                                   spec_hist[0]);
                sampler_distribution(spec_logits.data() + (size_t) (q - 1) * target_w.n_vocab,
                                     target_w.n_vocab, sampling->cfg, spec_hist[0], spec_rows[0]);
                std::uniform_real_distribution<double> unif(0.0, 1.0);
                bonus = sampler_draw(spec_rows[0], unif(*sampling->rng));
                tm_sample += spec_ms_since(t0);
            } else {
                bonus = tgt_am[q - 1];   // greedy, or a bonus the hook replaces
            }
        } else if (sampling) {
            // Verify row i is the target's next-token logits after
            // draft_tok[i]. Each row's distribution depends only on its logits
            // and on the history extended by draft_tok[1..i], all known now,
            // so the rows are built concurrently (serially this was 4-6 ms per
            // q5 step on the host); the walk consumes them in order.
            t0 = SpecClock::now();
            if (!target.read_verify_logits(q, spec_logits)) {
                undo_verify();
                std::fprintf(stderr, "[ds4-spec] sampling: verify logits unavailable\n");
                ok = false;
                break;
            }
            if (spec_rows.size() < (size_t) q) spec_rows.resize((size_t) q);
            if (spec_hist.size() < (size_t) q) spec_hist.resize((size_t) q);
            const std::function<void(int)> build_row = [&](int i) {
                dspark_row_history(sampling->cfg, sampling->history, draft_tok.data(), i,
                                   spec_hist[(size_t) i]);
                sampler_distribution(spec_logits.data() + (size_t) i * target_w.n_vocab,
                                     target_w.n_vocab, sampling->cfg, spec_hist[(size_t) i],
                                     spec_rows[(size_t) i]);
            };
            if (!row_pool) row_pool = std::make_unique<DSparkRowPool>(std::max(0, q_cap - 1));
            row_pool->run(q, build_row);
            const DSparkSampleStep step =
                dspark_spec_sample_accept(spec_rows, draft_tok.data(), q, *sampling->rng);
            accept = step.accept;
            bonus = step.bonus;
            tm_sample += spec_ms_since(t0);
        } else {
            for (int i = 0; i < q - 1; i++) {
                if (draft_tok[i + 1] == tgt_am[i]) accept++;
                else break;
            }
            bonus = tgt_am[accept - 1];                       // target's token at the accept point
        }
        // Cluster: the head's accept/bonus are authoritative. Workers compute
        // their own (identical when the expert-parallel graph is exact) but
        // adopt the head's, so a numerically different argmax on one rank
        // cannot desynchronize the rollback below.
        if (cluster_spec) {
            int32_t accept_msg = accept;
            int32_t bonus_msg = bonus;
            uint8_t accept_flags = 0;
            std::string err;
            if (!cluster_hooks->decide_accept(cluster_req, (uint32_t) steps,
                                              accept_msg, bonus_msg, accept_flags, &err)) {
                std::fprintf(stderr, "[ds4-spec] cluster accept exchange failed: %s\n", err.c_str());
                ok = false;
                break;
            }
            if (!cluster_spec_head) {
                if (accept_msg < 1 || accept_msg > q) {
                    std::fprintf(stderr, "[ds4-spec] cluster accept=%d outside [1,%d]\n",
                                 accept_msg, q);
                    ok = false;
                    break;
                }
                accept = accept_msg;
                bonus = bonus_msg;
            }
        }
        // Apply the shared controller and emit the accepted drafts/bonus in
        // order, without copying a block or advancing over a stopped suffix.
        // Any cut (including a forced close equal to the draft) defers its
        // token as the bonus; the rollback below retains only its predecessors.
        const bool budget_was_forced = budget.forced_close();
        bool hit_eos = false;
        for (int i = 1; i <= accept; i++) {
            if (is_cancelled && is_cancelled()) {
                stop_requested = true;
                // The seed was emitted before this verify. Keep it even if
                // cancellation stops all new output: pooled-window rollback
                // cannot recover a pre-seed row overwritten by verification.
                accept = std::max(1, i - 1);
                bonus = draft_tok[i - 1];
                break;
            }
            const int32_t candidate = i < accept ? draft_tok[i] : bonus;
            const ThinkingBudget::Decision decision = budget.apply(candidate);
            const int32_t t = decision.token;
            if (decision.cut) {
                accept = i;
                bonus = t;
            }
            if (token_trace) {
                std::fprintf(stderr,
                             "[ds4-spec-token] out=%d step=%ld slot=%d token=%d%s\n",
                             n_generated, steps, i, t,
                             i == accept ? " bonus" : "");
            }
            out_tokens.push_back(t);
            if (sampling) sampling->history.push_back(t);
            n_generated++;
            if (on_token && !stop_requested && !on_token(t)) stop_requested = true;
            hit_eos = target.is_eos(t);
            // A cluster head's local stop must not change what the ranks
            // keep or count: the workers keep the whole accepted block, so the
            // head does too, without emitting the rest (an EOS is seen by
            // every rank at the same token).
            if (hit_eos || (stop_requested && !cluster_spec)) {
                accept = i;
                bonus = t;
                break;
            }
        }
        const bool close_bonus = !budget_was_forced && budget.forced_close();
        const int matched = accept - 1;                       // accepted candidates
        const int commit_pos = pos + accept;                  // seed + accepted candidates in KV

        if (timing && steps < 8 && q >= 2) {
            // Alignment probe: draft candidate i should match tgt_am[i-1]. A
            // consistent draft[i]==tgt_am[i] pattern instead = off-by-one.
            std::fprintf(stderr, "[ds4-spec-cmp] step=%ld pos=%d draft=[%d %d %d] tgt=[%d %d %d %d] acc=%d\n",
                         steps, pos,
                         q > 1 ? draft_tok[1] : -1, q > 2 ? draft_tok[2] : -1, q > 3 ? draft_tok[3] : -1,
                         tgt_am[0], q > 1 ? tgt_am[1] : -1, q > 2 ? tgt_am[2] : -1, q > 3 ? tgt_am[3] : -1,
                         accept);
        }

        // ── Rollback: truncate to the committed prefix ──
        // The bonus token is DEFERRED: it becomes the next step's seed, whose
        // KV is written then.
        t0 = SpecClock::now();
        if (full_snap && accept < q) {
            // Legacy: full restore + replay the committed tokens through the
            // target so ring/compressor/n_comp advance exactly.
            draft_tok.resize((size_t) accept);
            if (!target.restore_kv()) {
                std::fprintf(stderr, "[ds4-spec] snapshot restore failed\n");
                ok = false;
                break;
            }
            int replay_last = -1;
            if (!target.verify_batch(draft_tok, pos, replay_last)) {
                std::fprintf(stderr, "[ds4-spec] replay verify failed\n");
                ok = false;
                break;
            }
        } else if (!full_snap && accept < q && tokenwise_verify) {
            // Raw rows and compressed-row counters as below; the V4.1
            // compressors keep no ratio-4 halves, only pooled windows.
            spec_rollback_apply(rollback, target_w, target_cache, commit_pos, false);
            spec_restore_window_rows(target.last_window_rows(), target_w, target_cache,
                                     pos, commit_pos, backend);
        } else if (!full_snap && accept < q &&
                   q > DS4_CONSERVATIVE_VERIFY_MAX_TOKENS) {
            // Rejected wide (q5) verify over positions [pos, pos + 4].
            // Recoveries, cheapest first:
            // (1) two ratio-4 boundaries touched (pos % 4 == 3, see
            //     deepseek4_verify_crosses_multiple_ratio4_boundaries): the
            //     fused graph checkpointed the ratio-4 state right after its
            //     first flush, so copy those rows back on-device and truncate
            //     the counters/ring instead of replaying every target layer;
            // (2) one boundary touched: truncate directly like the q<=4
            //     verifier (gfx1151 at 123K: 169.8 -> 160.1 ms/step). The
            //     fifth token writes the seed's rolling slot (4 + pos % 4).
            //     If the accepted prefix reaches past the boundary the flush
            //     stays and that slot belongs to a rejected post-boundary
            //     position, rewritten before it is ever pooled. If the flush
            //     must be undone the seed's row is still on the device in
            //     the rotated previous half, so it is copied back into its
            //     slot before the previous half is restored.
            // (3) two boundaries without a usable checkpoint: restore the
            //     compact pre-verify state and replay the accepted prefix.
            if (multiple_boundaries_crossed && boundary_checkpoint_enabled &&
                target.restore_first_boundary_checkpoint()) {
                spec_rollback_apply(
                    rollback, target_w, target_cache, commit_pos, false);
            } else if (!multiple_boundaries_crossed) {
                const bool undo_flush = commit_pos <= first_boundary;
                if (undo_flush) {
                    for (DeepSeek4LayerCache & lc : target_cache.layers) {
                        deepseek4_spec_restore_seed_row(
                            backend, lc.attn_compressor.state_kv, pos);
                        deepseek4_spec_restore_seed_row(
                            backend, lc.attn_compressor.state_score, pos);
                        deepseek4_spec_restore_seed_row(
                            backend, lc.indexer_compressor.state_kv, pos);
                        deepseek4_spec_restore_seed_row(
                            backend, lc.indexer_compressor.state_score, pos);
                    }
                }
                spec_rollback_apply(
                    rollback, target_w, target_cache, commit_pos, undo_flush);
            } else {
                spec_rollback_apply(
                    rollback, target_w, target_cache, pos, true);
                draft_tok.resize((size_t) accept);
                int replay_last = -1;
                if (!target.verify_batch(draft_tok, pos, replay_last)) {
                    std::fprintf(stderr,
                                 "[ds4-spec] wide rollback replay failed\n");
                    ok = false;
                    break;
                }
            }
        } else if (!full_snap && accept < q) {
            // The prev-half flush is bad only if the boundary sits at-or-past
            // the commit point (its chunk then contains rejected tokens).
            const bool restore_prev = boundary_crossed && first_boundary >= commit_pos;
            spec_rollback_apply(
                rollback, target_w, target_cache, commit_pos, restore_prev);
        }
        // accept == q on the fast path: cur_pos/n_comp already exact, keep.
        tm_apply += spec_ms_since(t0);

        // Push the committed positions' features (slots 0..accept-1 = positions
        // pos..pos+accept-1) into the drafter's context window.
        t0 = SpecClock::now();
        const std::vector<float> & feats = target.last_features();
        const int fN = full_snap ? target.last_verify_n() : accept;
        push_features(feats.data(), fN);
        tm_feat += spec_ms_since(t0);
        // Forced steps and the step the hook cut short say nothing about the
        // drafter: keep both out of the width controller and the statistics.
        const bool hook_step = forcing || close_bonus;
        if (!hook_step) {
            width_controller.observe(
                accept, q, (float) spec_ms_since(step_t0));
            if (use_confidence_width) {
                width_controller.observe_confidence(draft_confidence, accept, q);
            }
        }

        pos = commit_pos;              // seed + accepted candidates now in KV
        lt = bonus;                    // deferred bonus becomes next seed
        if (!hook_step) {
            accept_sum += matched;
            offered_sum += q - 1;
        }
        steps++;
        if (timing && (steps <= 4 || (steps & 31) == 0)) {
            std::fprintf(stderr,
                "[ds4-spec-t] step=%ld q=%d acc=%d | draft=%.1f head=%.1f save=%.1f "
                "verify=%.1f probe(submit/wait)=%.1f/%.1f apply=%.1f feat=%.1f "
                "ms (cum means)\n",
                steps, q, accept,
                tm_draft / steps, tm_head / steps, tm_save / steps,
                tm_verify / steps, tm_probe_submit / steps,
                tm_probe_wait / steps, tm_apply / steps, tm_feat / steps);
        }
        if (hit_eos || stop_requested) {
            // Head-local stop while the workers would keep going: send the
            // empty end marker for the step they are about to ask for. When
            // the loop ends on every rank anyway (EOS, or the token budget is
            // exhausted) no marker is sent.
            if (cluster_spec_head && stop_requested && !hit_eos && n_generated < n_gen) {
                std::vector<int32_t> end_marker;
                std::string err;
                // A split drafter runs on every rank as well: the workers
                // are in its all-reduces first, so run this rank's share.
                if (draft_split) {
                    const int stop_ctx_len = feat_count < n_swa ? feat_count : n_swa;
                    noise_ids[0] = lt;
                    for (int i = 1; i < block; i++) noise_ids[i] = drafter.mask_token_id;
                    if (!target.embed_tokens(noise_ids.data(), block, noise_embed.data()) ||
                        !deepseek4_dspark_draft_forward(
                            drafter_backend, drafter, noise_embed.data(),
                            stop_ctx_len > 0 ? feat_win.data() : nullptr, stop_ctx_len, pos,
                            local_hidden, use_confidence_width ? &confidence_hidden : nullptr)) {
                        std::fprintf(stderr, "[ds4-spec] split drafter before the end marker failed\n");
                        ok = false;
                    } else {
                        std::memcpy(padded_hidden.data() + n_embd, local_hidden.data(),
                                    sizeof(float) * (size_t) n_embd * block);
                    }
                }
                // The workers queue their split head before they read the
                // marker: release it with the head's share of that step.
                std::vector<int32_t> unused_tok;
                if (draft_vocab_split &&
                    !run_split_head(padded_hidden.data(), /*read=*/true, unused_tok, nullptr, nullptr)) {
                    std::fprintf(stderr, "[ds4-spec] split draft head before the end marker failed\n");
                    ok = false;
                }
                if (!cluster_hooks->decide_draft(cluster_req, (uint32_t) steps, pos,
                                                 end_marker, &err)) {
                    std::fprintf(stderr, "[ds4-spec] cluster end marker failed: %s\n",
                                 err.c_str());
                    ok = false;
                }
            }
            break;
        }
    }

    const double total_ms = spec_ms_since(run_t0);
    if (accept_rate_out) {
        *accept_rate_out = offered_sum > 0
            ? (float) accept_sum / (float) offered_sum
            : 0.0f;
    }
    std::fprintf(stderr,
                 "[ds4-spec] gen=%d steps=%ld mean_accept=%.2f/%.2f "
                 "q_cap=%d full_snap=%d sampling=%d sample=%.2f ms/step\n",
                 n_generated, steps,
                 steps ? (double) accept_sum / steps : 0.0,
                 steps ? (double) offered_sum / steps : 0.0, q_cap,
                 (int) full_snap, sampling ? 1 : 0,
                 steps ? tm_sample / steps : 0.0);
    if (width_controller.enabled()) {
        std::string widths = "[ds4-spec] adaptive widths";
        for (int w = kDs4AdaptiveMinWidth; w <= q_cap; ++w) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), " q%d=%ld", w, width_steps[(size_t) w]);
            widths += buf;
        }
        std::fprintf(stderr, "%s\n", widths.c_str());
        {
            std::lock_guard<std::mutex> lock(width_costs_mu);
            width_costs.store(width_controller, committed);
        }
        std::string costs = "[ds4-spec] measured step ms";
        for (int w = kDs4AdaptiveMinWidth; w <= q_cap; ++w) {
            const float c = width_controller.measured_costs()[(size_t) w];
            char buf[32];
            if (std::isfinite(c)) std::snprintf(buf, sizeof(buf), " q%d=%.1f", w, c);
            else std::snprintf(buf, sizeof(buf), " q%d=-", w);
            costs += buf;
        }
        std::fprintf(stderr, "%s\n", costs.c_str());
        if (use_confidence_width) {
            // Recent predicted against observed acceptance per depth and
            // the scale the controller applies to the head's scores.
            std::string line = "[ds4-spec] confidence calibration";
            char buf[64];
            for (int d = 1; d < q_cap; ++d) {
                std::snprintf(buf, sizeof(buf), " d%d pred=%.2f actual=%.2f scale=%.2f",
                              d, width_controller.confidence_predicted(d),
                              width_controller.confidence_observed(d),
                              width_controller.confidence_scale(d));
                line += buf;
            }
            std::fprintf(stderr, "%s\n", line.c_str());
        }
    }
    if (ddtree_enabled && (ddtree_tree_steps > 0 || ddtree_chain_steps > 0)) {
        std::fprintf(stderr,
            "[ds4-ddtree] budget=%d tau=%.2f topk=%d tree_steps=%ld chain_steps=%ld "
            "mean_tree_nodes=%.2f mean_tree_commit=%.2f\n",
            ddtree_budget, ddtree_tau, ddtree_topk,
            ddtree_tree_steps, ddtree_chain_steps,
            ddtree_tree_steps ? (double) ddtree_nodes_sum / ddtree_tree_steps : 0.0,
            ddtree_tree_steps ? (double) ddtree_commit_sum / ddtree_tree_steps : 0.0);
    }
    if (steps > 0) {
        std::fprintf(stderr,
            "[ds4-spec-t] TOTAL %.1f ms, %ld steps (%.1f ms/step), %d tok (%.1f tok/s) | "
            "means: draft=%.1f head=%.1f save=%.1f verify=%.1f "
            "probe_submit=%.1f probe_wait=%.1f apply=%.1f feat=%.1f ms\n",
            total_ms, steps, total_ms / steps, n_generated,
            total_ms > 0 ? n_generated * 1000.0 / total_ms : 0.0,
            tm_draft / steps, tm_head / steps, tm_save / steps,
            tm_verify / steps, tm_probe_submit / steps,
            tm_probe_wait / steps, tm_apply / steps, tm_feat / steps);
    }
    if (timing && steps > 0) {
        const double s = 1000.0 * steps;   // us -> ms per-step means
        std::fprintf(stderr,
            "[ds4-spec-t] verify tel/step: hc_pre_a=%.1f attn_b=%.1f attn_c=%.1f attn_r=%.1f "
            "hc_post_a=%.1f hc_pre_f=%.1f route(b/c/r/s)=%.1f/%.1f/%.1f/%.1f "
            "ffn(b/c/r)=%.1f/%.1f/%.1f eval=%.1f hot=%.1f cold=%.1f comb=%.1f part=%.1f "
            "full(b/s/c/r)=%.1f/%.1f/%.1f/%.1f engram(read/apply)=%.1f/%.1f ghits=%llu gbuilds=%llu ms\n",
            tel.hc_pre_attn_us / s, tel.attn_build_us / s, tel.attn_compute_us / s,
            tel.attn_read_us / s, tel.hc_post_attn_us / s, tel.hc_pre_ffn_us / s,
            tel.route_build_us / s, tel.route_compute_us / s, tel.route_read_us / s,
            tel.route_select_us / s,
            tel.ffn_build_us / s, tel.ffn_compute_us / s, tel.ffn_read_us / s,
            tel.ffn_eval_us / s, tel.ffn_hot_us / s, tel.ffn_cold_us / s,
            tel.ffn_combine_us / s, tel.ffn_partition_us / s,
            tel.full_graph_build_us / s, tel.full_graph_set_us / s,
            tel.full_graph_compute_us / s, tel.full_graph_read_us / s,
            tel.engram_read_us / s, tel.engram_apply_us / s,
            (unsigned long long) tel.ffn_hot_graph_hits,
            (unsigned long long) tel.ffn_hot_graph_builds);
    }
    // Snapshot buffers must be released while their backend is still alive.
    // clear_snapshot() is idempotent, so the target destructor remains a
    // safety net for future exits that are added above this point.
    target.clear_snapshot();
    ggml_backend_free(snap_backend);
    return ok;
}

}  // namespace luce::common

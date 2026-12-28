// Gemma4Backend implementation.
//
// Uses gemma4_step() for forward pass with per-layer embedding support.
// Structure mirrors Qwen3Backend: prefill in chunks, autoregressive decode,
// KV cache with layer sharing, snapshot/restore.

#include "gemma4_backend.h"
#include "luce.h"
#include "pflash/kvflash_drafter_scorer.h"
#include "common/sampler.h"
#include "common/io_utils.h"
#include "common/lora.h"
#include "common/dflash/dflash_feature_ring.h"
#include "common/dflash/dflash_draft_graph.h"
#include "common/adaptive_spec_width.h"
#include "common/step_graph.h"

#include "ggml-cuda.h"
#include "common/snapshot_backend.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <utility>

namespace luce::common {

// ── Ctor / dtor ────────────────────────────────────────────────────────

Gemma4Backend::Gemma4Backend(Gemma4BackendConfig cfg)
    : cfg_(std::move(cfg)) {}

Gemma4Backend::~Gemma4Backend() { shutdown(); }

bool Gemma4Backend::init() {
    backend_ = ggml_backend_cuda_init(cfg_.device.gpu);
    if (!backend_) {
        std::fprintf(stderr, "[gemma4] CUDA backend init failed (gpu=%d)\n", cfg_.device.gpu);
        return false;
    }

    snap_backend_ = create_snapshot_backend(backend_);
    if (!snap_backend_) {
        std::fprintf(stderr, "[gemma4] snapshot backend init failed\n");
        ggml_backend_free(backend_); backend_ = nullptr;
        return false;
    }

    if (!load_gemma4_gguf(cfg_.model_path, backend_, w_)) {
        std::fprintf(stderr, "[gemma4] GGUF load failed: %s\n",
                     luce_last_error());
        return false;
    }
    if (!load_loras(w_)) {
        std::fprintf(stderr, "[gemma4] lora load failed: %s\n",
                     luce_last_error());
        free_gemma4_weights(w_);
        return false;
    }

    kvflash_read_config();
    if (!create_gemma4_cache(backend_, w_, cfg_.device.max_ctx, cache_,
                             kvflash_tokens_)) {
        std::fprintf(stderr, "[gemma4] cache alloc failed\n");
        return false;
    }
    cache_.fa_window = cfg_.fa_window;
    if (kvflash_active() && cache_.fa_window > 0) {
        std::fprintf(stderr, "[kvflash] --fa-window and --kvflash are mutually "
                             "exclusive full-attention policies\n");
        return false;
    }
    if (!kvflash_attach()) return false;

    // Load draft model for speculative decode.
    if (cfg_.draft_path && !load_decode_draft()) {
        std::fprintf(stderr, "[gemma4] draft unavailable; speculative decode disabled\n");
    }

    std::printf("[gemma4] init ok: %d layers, embd=%d, vocab=%d, max_ctx=%d\n",
                w_.n_layer, w_.n_embd, w_.n_vocab, cfg_.device.max_ctx);
    std::fflush(stdout);
    return true;
}

void Gemma4Backend::print_ready_banner() const {
    std::printf("[gemma4-daemon] READY (layers=%d, embd=%d, experts=%d/%d, "
                "swa=%d, ctx=%d)\n",
                w_.n_layer, w_.n_embd, w_.n_expert_used, w_.n_expert,
                w_.sliding_window, cfg_.device.max_ctx);
    std::fflush(stdout);
}

// ── Park / Unpark ──────────────────────────────────────────────────────

bool Gemma4Backend::park(ParkTarget target) {
    const bool want_draft_model = park_target_includes_draft_model(target);
    const bool want_target_model = park_target_includes_target_model(target);

    if (want_draft_model && !draft_parked_) {
        free_decode_draft();
        draft_parked_ = true;
        std::printf("[gemma4] draft released\n"); std::fflush(stdout);
    }
    if (!want_target_model || parked_) return true;

    // Free snapshots first (they reference the snap_backend buffer)
    live_slot_ = -1;
    std::vector<int32_t>().swap(live_kv_tokens_);
    live_kv_valid_ = false;
    for (int i = 0; i < PREFIX_SLOTS; ++i) {
        free_backend_snapshot(snapshots_[i]);
    }

    // Free KV cache (GPU memory)
    free_gemma4_cache(cache_);

    // Free model weights (GPU memory)
    free_gemma4_weights(w_);

    parked_ = true;
    std::printf("[gemma4] parked (VRAM released)\n"); std::fflush(stdout);
    return true;
}

bool Gemma4Backend::unpark(ParkTarget target) {
    const bool want_draft_model = park_target_includes_draft_model(target);
    const bool want_target_model = park_target_includes_target_model(target);

    if (want_target_model && !parked_) {
        // target already resident
    } else if (want_target_model && parked_) {
        // Reload weights from disk
        if (!load_gemma4_gguf(cfg_.model_path, backend_, w_)) {
            std::fprintf(stderr, "[gemma4] unpark: failed to reload weights\n");
            return false;
        }
        if (!load_loras(w_)) {
            std::fprintf(stderr, "[gemma4] unpark: lora reload failed: %s\n",
                         luce_last_error());
            free_gemma4_weights(w_);
            return false;
        }

        // Recreate KV cache
        if (!create_gemma4_cache(backend_, w_, cfg_.device.max_ctx, cache_,
                                 kvflash_tokens_)) {
            std::fprintf(stderr, "[gemma4] unpark: failed to recreate cache\n");
            free_gemma4_weights(w_);
            return false;
        }
        cache_.fa_window = cfg_.fa_window;
        if (!kvflash_attach()) return false;

        kvflash_drafter_failed_ = false;   // fresh VRAM: allow a retry
        parked_ = false;
        std::printf("[gemma4] unparked (VRAM restored)\n"); std::fflush(stdout);
        if (cfg_.draft_path && !draft_parked_ && draft_backend_) {
            delete dflash_target_;
            dflash_target_ = new Gemma4DFlashTarget(w_, cache_, backend_);
        if (kvflash_active()) dflash_target_->set_kvflash_pager(&kvflash_pager_);
        }
    }

    if (want_draft_model && draft_parked_ && cfg_.draft_path) {
        if (!load_decode_draft()) return false;
    }
    return true;
}

bool Gemma4Backend::load_loras(Gemma4Weights & w) {
    if (cfg_.loras.empty()) {
        w.lora.reset();
        return true;
    }
    std::string err;
    if (!load_or_reload_lora_adapters(cfg_.loras, "gemma4",
                                      build_gemma4_lora_target_map(w),
                                      backend_, w.lora, lora_digests_, err)) {
        set_last_error(err);
        return false;
    }
    return true;
}

// ── kvflash helpers ────────────────────────────────────────────────────

void Gemma4Backend::kvflash_read_config() {
    if (std::getenv("LUCE_KVFLASH")) {
        kvflash_drafter_path_ = kvflash_find_drafter(
            cfg_.model_path.c_str());
    }
    // "auto" sizes from the GPU (weights resident, cache not yet allocated):
    // gemma4 pools the FULL-attention layers only (F16 cache); SWA rings are
    // fixed-size and excluded from the density.
    KvFlashAutoBudget kvf_budget;
    {
        size_t gpu_free = 0, gpu_total = 0;
        if (ggml_backend_dev_t dev = ggml_backend_get_device(backend_)) {
            ggml_backend_dev_memory(dev, &gpu_free, &gpu_total);
        }
        int64_t bpt = 0;
        for (int il = 0; il < w_.n_layer; ++il) {
            if (!gemma4_has_kv(w_, il) || gemma4_is_swa_layer(w_, il)) continue;
            bpt += (int64_t)gemma4_n_head_kv(w_, il) * 2 *
                   (int64_t)ggml_row_size(GGML_TYPE_F16, gemma4_head_dim(w_, il));
        }
        kvf_budget.free_bytes      = (int64_t)gpu_free;
        kvf_budget.bytes_per_token = bpt;
        kvf_budget.reserve_bytes   = (int64_t)(1.5 * 1073741824.0) +
            (kvflash_drafter_path_.empty() ? 0 : (int64_t)(1.7 * 1073741824.0));
    }
    kvflash_tokens_ = kvflash_pool_from_env(cfg_.device.max_ctx, KvFlashConfig{},
                                            !kvflash_drafter_path_.empty(),
                                            kvf_budget);
    if (kvflash_tokens_ > 0) {
        const char * tau = std::getenv("LUCE_KVFLASH_TAU");
        kvflash_tau_ = std::max(1, tau ? std::atoi(tau) : 64);
    }
}

// Drafter rescore + repage (FlashMemory tau loop) with the cross-tokenizer
// scorer: gemma ids are detokenized and re-scored through the Qwen3.5-0.8B
// drafter. Lazy: the drafter + tokenizers load on the first reselect that
// needs them, never on a request's first tokens.
void Gemma4Backend::kvflash_maybe_reselect(int generated) {
    if (!kvflash_active() || kvflash_tau_ <= 0) return;
    const int tau = std::max<int>(kvflash_tau_, (int)(kvflash_history_.size() / 45));
    if (generated % tau != 0) return;
    if (!kvflash_scorer_) {
        if (kvflash_drafter_path_.empty() || kvflash_drafter_failed_) return;
        if (!drafter_loaded_) {
            ggml_backend_synchronize(backend_);
            std::fprintf(stderr, "[kvflash] loading drafter for residency scoring: %s\n",
                         kvflash_drafter_path_.c_str());
            if (!load_drafter(kvflash_drafter_path_, /*gpu_layers=*/999,
                              cfg_.device.gpu, drafter_ctx_)) {
                std::fprintf(stderr, "[kvflash] drafter load failed (%s); staying on "
                                     "LRU residency\n", luce_last_error());
                kvflash_drafter_failed_ = true;
                return;
            }
            drafter_loaded_ = true;
        }
        kvflash_scorer_ = std::make_unique<KvFlashCrossTokScorer>(
            &drafter_ctx_, cfg_.model_path, kvflash_drafter_path_);
        std::fprintf(stderr, "[kvflash] cross-tokenizer drafter scorer attached "
                             "(tau=%d)\n", kvflash_tau_);
    }
    if (!kvflash_scorer_->score_chunks(kvflash_history_, kvflash_pager_.chunk_tokens(),
                                       kvflash_scores_)) {
        return;  // scorer failure -> keep LRU behavior this round
    }
    kvflash_pager_.score_hook = [this](int c) {
        return c < (int)kvflash_scores_.size() ? kvflash_scores_[c] : 1e30f;
    };
    const int events = kvflash_pager_.reselect();
    kvflash_pager_.score_hook = nullptr;
    if (events > 0) {
        std::fprintf(stderr, "[kvflash] reselect @gen=%d: %d page events\n",
                     generated, events);
    }
}

bool Gemma4Backend::kvflash_attach() {
    if (!kvflash_active()) return true;
    // Pool the FULL-attention layers only; SWA layers ring-buffer natively
    // and KV-reuse layers share their source layer's tensors.
    std::vector<ggml_tensor *> full_k, full_v;
    for (int il = 0; il < w_.n_layer; ++il) {
        if (cache_.k[(size_t)il] && !gemma4_is_swa_layer(w_, il)) {
            full_k.push_back(cache_.k[(size_t)il]);
            full_v.push_back(cache_.v[(size_t)il]);
        }
    }
    KvFlashConfig pc;
    pc.pool_tokens = kvflash_tokens_;
    if (!kvflash_pager_.attach(pc, full_k, full_v)) {
        std::fprintf(stderr, "kvflash: pager attach failed (pool=%d, "
                             "full-attn layers=%zu)\n",
                     kvflash_tokens_, full_k.size());
        return false;
    }
    std::printf("[kvflash] resident pool %d tokens over %zu full-attn layers "
                "(logical max_ctx %d, SWA ring %d), policy=%s\n",
                kvflash_tokens_, full_k.size(), cfg_.device.max_ctx,
                cache_.swa_size,
                !kvflash_drafter_path_.empty()
                    ? "drafter/cross-tok (attaches on first reselect)"
                    : "lru (recency-only: no Qwen3.5-0.8B drafter found)");
    std::fflush(stdout);
    return true;
}

bool Gemma4Backend::kvflash_alloc_span(int kv_start, int n_tok) {
    return !kvflash_active() || kvflash_pager_.alloc_span(kv_start, n_tok);
}

// ── Prefill ────────────────────────────────────────────────────────────

int Gemma4Backend::do_prefill(const std::vector<int32_t> & tokens,
                               const DaemonIO & io, int kv_offset) {
    const int n = (int)tokens.size();
    const int hidden = w_.n_embd;
    const int chunk = cfg_.chunk;

    if (kv_offset == 0) {
        live_kv_tokens_.clear();
        live_kv_valid_ = true;
    }

    if (kvflash_active()) {
        // Fresh request: rebuild the pager mapping. Restore paths land the
        // prefix identity-mapped and pre-allocate [0, kv_offset) themselves.
        if (kv_offset == 0) kvflash_pager_.reset();
        if (kv_offset + n > kvflash_tokens_ - kvflash_pager_.chunk_tokens()) {
            std::fprintf(stderr,
                "[kvflash] prompt (%d @ offset %d) exceeds pool %d; raise "
                "--kvflash or enable pflash compression\n",
                n, kv_offset, kvflash_tokens_);
            live_kv_tokens_.clear();
            live_kv_valid_ = false;
            return -1;
        }
    }

    std::vector<float> embed((size_t) chunk * hidden);
    std::vector<float> logits;

    int pos = 0;
    while (pos < n) {
        if (io.is_cancelled()) break;
        int len = std::min(chunk, n - pos);

        // Limit chunk to avoid ring-buffer wrap for SWA layers
        if (cache_.swa_size > 0 && cache_.swa_size < cache_.max_ctx) {
            const int swa_remaining = cache_.swa_size - ((kv_offset + pos) % cache_.swa_size);
            len = std::min(len, swa_remaining);
        }

        // Embed tokens using CPU embedder
        w_.embedder.embed(tokens.data() + pos, len, embed.data());

        // Gemma4 scales embeddings by sqrt(n_embd)
        float scale = std::sqrt((float)hidden);
        for (int i = 0; i < len * hidden; ++i) embed[i] *= scale;

        const int kv_pos = kv_offset + pos;
        if (!kvflash_alloc_span(kv_pos, len) ||
            !gemma4_step(backend_, w_, cache_, embed.data(),
                         tokens.data() + pos, len, kv_pos, logits,
                         kvflash_active() ? &kvflash_pager_ : nullptr)) {
            std::fprintf(stderr, "[gemma4] prefill step failed at pos=%d\n", kv_pos);
            live_kv_tokens_.clear();
            live_kv_valid_ = false;
            return -1;
        }

        if (live_kv_valid_) {
            if ((int)live_kv_tokens_.size() == kv_pos) {
                live_kv_tokens_.insert(live_kv_tokens_.end(),
                                       tokens.begin() + pos,
                                       tokens.begin() + pos + len);
            } else {
                live_kv_tokens_.clear();
                live_kv_valid_ = false;
            }
        }

        pos += len;
        cache_.cur_pos = kv_offset + pos;

        // Store last_tok from final chunk's logits (argmax of last position)
        if (pos >= n && !logits.empty()) {
            int32_t best_tok = 0;
            float best_val = logits[0];
            for (int j = 1; j < (int)logits.size(); ++j) {
                if (logits[j] > best_val) { best_val = logits[j]; best_tok = j; }
            }
            cache_.last_tok = best_tok;
        }

        // Sync captured features to draft mirror
        if (feature_mirror_.target_feat && cache_.target_feat && !draft_parked_) {
            draft_feature_mirror_sync_range(cache_.target_feat, cache_.target_feat_cap,
                                            feature_mirror_, kv_pos, len);
        }
    }

    if (kvflash_active()) {
        if (kv_offset == 0) {
            kvflash_history_.assign(tokens.begin(), tokens.end());
        } else {
            kvflash_history_.resize((size_t)kv_offset, 0);  // restored prefix ids unknown
            kvflash_history_.insert(kvflash_history_.end(), tokens.begin(), tokens.end());
        }
    }

    return kv_offset + pos;
}

// ── Decode ─────────────────────────────────────────────────────────────

bool Gemma4Backend::do_decode(int committed, int32_t next_tok,
                               std::vector<int32_t> & out_tokens,
                               const DaemonIO & io, ThinkingBudget & budget) {
    const int hidden = w_.n_embd;
    const int vocab  = w_.n_vocab;
    std::vector<float> embed_buf(hidden);
    std::vector<float> logits;

    while (budget.remaining() > 0) {
        // This seed has not been emitted or committed. Apply the controller
        // before either operation, including the very first output token.
        const int32_t tok = budget.apply(next_tok).token;
        cache_.last_tok = tok;
        out_tokens.push_back(tok);
        io.emit(tok);
        if (io.is_cancelled() || tok == w_.eos_id || tok == w_.eos_chat_id ||
            budget.remaining() == 0) break;
        // Embed single token
        w_.embedder.embed(&tok, 1, embed_buf.data());
        float scale = std::sqrt((float)hidden);
        for (int j = 0; j < hidden; ++j) embed_buf[j] *= scale;

        if (!kvflash_alloc_span(committed, 1) ||
            !gemma4_step(backend_, w_, cache_, embed_buf.data(),
                         &tok, 1, committed, logits,
                         kvflash_active() ? &kvflash_pager_ : nullptr)) {
            live_kv_tokens_.clear();
            live_kv_valid_ = false;
            return false;
        }
        committed++;
        cache_.cur_pos = committed;
        if (live_kv_valid_) {
            if ((int)live_kv_tokens_.size() == committed - 1) {
                live_kv_tokens_.push_back(tok);
            } else {
                live_kv_tokens_.clear();
                live_kv_valid_ = false;
            }
        }
        if (kvflash_active()) {
            kvflash_history_.push_back(tok);
            kvflash_maybe_reselect((int)out_tokens.size());
        }

        // Sample
        if (sampler_.needs_logit_processing()) {
            next_tok = sample_logits(logits.data(), vocab, sampler_,
                                     out_tokens, sampler_rng_);
        } else {
            next_tok = 0;
            float best = logits[0];
            for (int j = 1; j < vocab; ++j) {
                if (logits[j] > best) { best = logits[j]; next_tok = j; }
            }
        }
        cache_.last_tok = next_tok;
    }

    return true;
}

// ── Speculative Decode ─────────────────────────────────────────────────

bool Gemma4Backend::do_spec_decode(int committed,
                                    std::vector<int32_t> & out_tokens,
                                    const DaemonIO & io, ThinkingBudget & budget,
                                    float * accept_rate_out) {
    const int hidden = w_.n_embd;
    int32_t last_tok = cache_.last_tok;

    DFlashTarget * target = dflash_target_;
    const int q_len = dw_.block_size;
    AdaptiveSpecWidth width_controller(
        q_len, 2, adaptive_spec_width_globally_enabled());

    StepGraph draft_sg;

    std::vector<float>   noise_embed((size_t)hidden * q_len);
    std::vector<int32_t> noise_ids(q_len);
    std::vector<int32_t> draft_tok(q_len);
    std::vector<int32_t> target_tok(q_len);
    std::vector<int32_t> pos_q(q_len);
    std::vector<int32_t> pos_k;
    std::vector<float>   local_hidden;

    int n_generated     = 0;
    int n_draft_steps   = 0;
    int n_accept_sum    = 0;
    int n_offered_sum   = 0;

    auto t_dec0 = std::chrono::steady_clock::now();

    while (budget.remaining() > 0) {
        const int need_commit_budget = budget.remaining();

        // No block can inject after this guard: at most q_len accepted
        // outputs are emitted per iteration. Natural closes observed below
        // settle the controller and keep speculation enabled.
        if (budget.needs_ar_tail(q_len)) {
            std::fprintf(stderr,
                "[budget-hook] gemma4 spec-decode tail-off at "
                "committed=%d (remaining=%d, batch=%d) — switching to AR\n",
                committed, need_commit_budget, q_len);
            step_graph_destroy(draft_sg);
            // last_tok is the prediction AFTER the committed prefix, never
            // out_tokens.back(), which is already in KV after speculation.
            bool ok = do_decode(committed, last_tok, out_tokens, io, budget);
            auto t_dec1 = std::chrono::steady_clock::now();
            const double decode_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
            const int total_draft_pos = std::max(1, n_offered_sum);
            const double accept_pct = 100.0 * (double)n_accept_sum / (double)total_draft_pos;
            std::fprintf(stderr,
                "[gemma4-spec] tail-off-stats tokens=%d time=%.3f s "
                "speed=%.2f tok/s steps=%d accepted=%d/%d (%.1f%%)\n",
                n_generated, decode_s,
                n_generated > 0 ? n_generated / decode_s : 0.0,
                n_draft_steps, n_accept_sum, total_draft_pos,
                accept_pct);
            if (accept_rate_out) {
                *accept_rate_out = (float)(n_accept_sum / (double)total_draft_pos);
            }
            io.emit(-1);
            return ok;
        }

        // 1. Build noise input: [last_tok, MASK, MASK, ..., MASK]
        noise_ids[0] = last_tok;
        for (int i = 1; i < q_len; i++) noise_ids[i] = target->mask_token_id();
        if (!target->embed_tokens(noise_ids.data(), q_len, noise_embed.data())) {
            std::fprintf(stderr, "[gemma4-spec] noise embed failed\n");
            step_graph_destroy(draft_sg);
            return false;
        }

        // 2. Draft compute
        constexpr int DRAFT_CTX_MAX_DEFAULT = 2048;
        const int ring_cap = feature_mirror_.cap;
        const int draft_ctx = std::min(committed,
            std::min(ring_cap, std::max(DRAFT_CTX_MAX_DEFAULT, cfg_.draft_ctx_max)));
        const int draft_start = committed - draft_ctx;
        int mirror_slot0 = 0;
        const bool use_mirror_view =
            draft_feature_mirror_can_view(feature_mirror_, committed, draft_ctx, mirror_slot0);

        if (!build_draft_step(draft_sg, dw_, /*lm_head=*/nullptr, draft_backend_,
                              draft_ctx, use_mirror_view ? &feature_mirror_ : nullptr,
                              committed,
                              std::min(ring_cap, std::max(DRAFT_CTX_MAX_DEFAULT, cfg_.draft_ctx_max)))) {
            std::fprintf(stderr, "[gemma4-spec] draft build failed\n");
            step_graph_destroy(draft_sg);
            return false;
        }
        if (!use_mirror_view &&
            !copy_feature_ring_range_to_tensor(feature_mirror_, draft_sg.target_hidden_cat,
                                               draft_start, draft_ctx)) {
            std::fprintf(stderr, "[gemma4-spec] feature copy failed\n");
            step_graph_destroy(draft_sg);
            return false;
        }

        ggml_backend_tensor_set(draft_sg.inp_embed, noise_embed.data(), 0,
                                sizeof(float) * noise_embed.size());
        pos_k.resize((size_t)draft_ctx + q_len);
        for (int i = 0; i < q_len; i++) pos_q[i] = draft_ctx + i;
        for (int i = 0; i < draft_ctx + q_len; i++) pos_k[i] = i;
        ggml_backend_tensor_set(draft_sg.positions, pos_q.data(), 0,
                                sizeof(int32_t) * pos_q.size());
        ggml_backend_tensor_set(draft_sg.positions_k, pos_k.data(), 0,
                                sizeof(int32_t) * pos_k.size());

        auto st = ggml_backend_graph_compute(draft_backend_, draft_sg.gf);
        if (st != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "[gemma4-spec] draft compute failed\n");
            step_graph_destroy(draft_sg);
            return false;
        }

        // Read draft hidden states
        local_hidden.resize((size_t)hidden * q_len);
        ggml_backend_tensor_get(draft_sg.hidden_states, local_hidden.data(), 0,
                                sizeof(float) * local_hidden.size());

        // 3. Project draft hidden → token IDs via target LM head
        if (!target->project_hidden_to_tokens(local_hidden.data(), q_len, draft_tok)) {
            std::fprintf(stderr, "[gemma4-spec] projection failed\n");
            step_graph_destroy(draft_sg);
            return false;
        }
        draft_tok[0] = last_tok;
        const int verify_width = width_controller.next_width(q_len);
        if ((int)draft_tok.size() > verify_width) {
            draft_tok.resize((size_t)verify_width);
        }

        // 4. Verify: run target forward over all draft tokens.
        // Gemma4 is a pure transformer — after verify, KV entries at accepted
        // positions are already correct (causal masking guarantees independence
        // from rejected tokens at later positions). We use KV truncation instead
        // of the expensive snapshot/restore/replay approach.
        int verify_last_tok = -1;
        if (!target->verify_batch(draft_tok, committed, verify_last_tok, &target_tok)) {
            std::fprintf(stderr, "[gemma4-spec] verify failed\n");
            live_kv_tokens_.clear();
            live_kv_valid_ = false;
            step_graph_destroy(draft_sg);
            return false;
        }

        // 5. Acceptance: longest matching prefix
        int accept_n = 1;
        for (int i = 0; i < verify_width - 1; i++) {
            if (draft_tok[i + 1] == target_tok[i]) accept_n++;
            else break;
        }
        width_controller.observe(accept_n, verify_width);
        n_offered_sum += verify_width;
        int bonus_tok = (accept_n < verify_width) ? target_tok[accept_n - 1] : -1;
        int commit_n  = accept_n + (bonus_tok >= 0 ? 1 : 0);
        if (commit_n > need_commit_budget) {
            commit_n = need_commit_budget;
            if (commit_n <= accept_n) bonus_tok = -1;
        }
        accept_n = std::min(accept_n, commit_n);

        // 6. KV truncation: discard rejected positions, keep accepted.
        // Accepted positions 0..accept_n-1 already have correct KV from verify.
        cache_.cur_pos = committed + accept_n;

        // If there's a bonus token, run a 1-token forward to get its KV + features.
        if (bonus_tok >= 0) {
            std::vector<int32_t> bonus_vec = {bonus_tok};
            int bonus_last = -1;
            if (!target->verify_batch(bonus_vec, committed + accept_n, bonus_last, nullptr)) {
                std::fprintf(stderr, "[gemma4-spec] bonus forward failed\n");
                live_kv_tokens_.clear();
                live_kv_valid_ = false;
                step_graph_destroy(draft_sg);
                return false;
            }
            last_tok = bonus_last;
        } else {
            last_tok = target_tok[accept_n - 1];
        }

        // 7. Sync features from verify (positions 0..accept_n-1 are correct)
        // and from bonus forward (position accept_n, if present).
        if (feature_mirror_.target_feat && cache_.target_feat) {
            draft_feature_mirror_sync_range(cache_.target_feat, cache_.target_feat_cap,
                                            feature_mirror_, committed, commit_n);
        }

        // 8. Emit committed tokens
        bool hit_eos = false;
        bool kv_tok_mismatch = false;
        int emitted = 0;
        for (int i = 0; i < commit_n; i++) {
            const int32_t candidate = (i < accept_n) ? draft_tok[i] : bonus_tok;
            const int32_t tok = budget.apply(candidate).token;
            if (tok != candidate) kv_tok_mismatch = true;
            if (live_kv_valid_ && !kv_tok_mismatch &&
                (int)live_kv_tokens_.size() == committed + i) {
                live_kv_tokens_.push_back(candidate);
            }
            out_tokens.push_back(tok);
            io.emit(tok);
            emitted++;
            if (io.is_cancelled()) break;
            if (tok == w_.eos_id || tok == w_.eos_chat_id) {
                hit_eos = true; break;
            }
        }
        committed   += emitted;
        cache_.cur_pos = committed;
        if (kv_tok_mismatch ||
            (live_kv_valid_ && (int)live_kv_tokens_.size() != committed)) {
            live_kv_tokens_.clear();
            live_kv_valid_ = false;
        }
        n_generated += emitted;
        n_accept_sum += std::min(accept_n, emitted);
        n_draft_steps++;
        cache_.last_tok = last_tok;
        if (io.is_cancelled()) break;
        if (hit_eos) break;
    }

    step_graph_destroy(draft_sg);

    auto t_dec1 = std::chrono::steady_clock::now();
    const double decode_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
    const int total_draft_pos = std::max(1, n_offered_sum);
    const double accept_pct = 100.0 * (double)n_accept_sum / (double)total_draft_pos;
    std::fprintf(stderr, "[gemma4-spec] tokens=%d time=%.3f s speed=%.2f tok/s "
                 "steps=%d accepted=%d/%d (%.1f%%) avg_commit=%.2f\n",
                 n_generated, decode_s,
                 n_generated > 0 ? n_generated / decode_s : 0.0,
                 n_draft_steps, n_accept_sum, total_draft_pos, accept_pct,
                 n_draft_steps > 0 ? (double)n_generated / (double)n_draft_steps : 0.0);

    // Surface acceptance to the HTTP usage block (was silently 0.0, the
    // same reporting-only gap as the layer-split path fixed in PR #321).
    if (accept_rate_out) {
        *accept_rate_out = (float)(n_accept_sum / (double)total_draft_pos);
    }

    io.emit(-1);
    return true;
}

// ── Generate ───────────────────────────────────────────────────────────

GenerateResult Gemma4Backend::generate_impl(const GenerateRequest & req,
                                            const DaemonIO & io) {
    GenerateResult result;
    if (parked_) { result.fail(GenerateErrorCode::ModelParked); return result; }

    DaemonIO out_io = io.with_token_callback(req.on_token);
    sampler_ = req.sampler;
    if (req.do_sample) {
        sampler_rng_.seed(request_rng_seed(sampler_));
    }

    snapshot_flush_deferred();
    live_kv_tokens_.clear();
    live_kv_valid_ = false;
    cache_.cur_pos = 0;

    // Timing: prefill wall-clock — surfaced in usage.timings.prefill_ms
    // by http_server.cpp via the GenTimings struct from sse_emitter.
    // Mirrors qwen35_backend.cpp's instrumentation (commit 3b80fa8).
    // Split prefill at req.snap_pos so inline snapshots capture live KV rings,
    // target_feat, and last_tok genuinely at req.snap_pos.
    double prefill_s = 0.0;
    int committed = 0;
    if (req.snap_slot >= 0 && req.snap_pos > 0 && req.snap_pos < (int)req.prompt.size()) {
        std::vector<int32_t> head(req.prompt.begin(), req.prompt.begin() + req.snap_pos);
        std::vector<int32_t> tail(req.prompt.begin() + req.snap_pos, req.prompt.end());

        auto t_head_start = std::chrono::steady_clock::now();
        committed = do_prefill(head, out_io, /*kv_offset=*/0);
        prefill_s += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_head_start).count();
        result.prefill_s = prefill_s;
        if (committed < 0) {
            result.fail(GenerateErrorCode::PrefillFailed);
            return result;
        }
        if (out_io.is_cancelled()) {
            result.succeed();
            return result;
        }

        if (committed == req.snap_pos && snapshot_save(req.snap_slot)) {
            std::fprintf(stderr, "[gemma4] inline-snap slot=%d cur_pos=%d\n",
                         req.snap_slot, req.snap_pos);
        }

        auto t_tail_start = std::chrono::steady_clock::now();
        committed = do_prefill(tail, out_io, /*kv_offset=*/req.snap_pos);
        prefill_s += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_tail_start).count();
        result.prefill_s = prefill_s;
        if (committed < 0) {
            result.fail(GenerateErrorCode::PrefillFailed);
            return result;
        }
        if (out_io.is_cancelled()) {
            result.succeed();
            return result;
        }
    } else {
        auto t_prefill_start = std::chrono::steady_clock::now();
        committed = do_prefill(req.prompt, out_io, /*kv_offset=*/0);
        result.prefill_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_prefill_start).count();
        if (committed < 0) {
            result.fail(GenerateErrorCode::PrefillFailed);
            return result;
        }
        if (out_io.is_cancelled()) {
            result.succeed();
            return result;
        }

        // Inline snapshot at snap_pos for prefix cache
        if (req.snap_slot >= 0 && req.snap_pos == committed && committed > 0) {
            if (snapshot_save(req.snap_slot)) {
                std::fprintf(stderr, "[gemma4] inline-snap slot=%d cur_pos=%d\n",
                             req.snap_slot, req.snap_pos);
            }
        }
    }

    auto t_decode_start = std::chrono::steady_clock::now();
    ThinkingBudget budget(req.budget_hook, req.n_gen);
    if (req.n_gen > 0) {
        // Try speculative decode if draft is available and temp==0
        const bool can_spec = !req.force_ar_decode
            && dflash_target_
            && !draft_parked_
            && feature_mirror_.target_feat
            && !sampler_.needs_logit_processing();

        if (can_spec) {
            result.spec_decode_ran = true;
            const bool ok = do_spec_decode(committed, result.tokens, out_io,
                                           budget, &result.accept_rate);
            result.budget_forced_close = budget.forced_close();
            if (!ok) {
                result.fail(GenerateErrorCode::BackendSpecific, "spec_decode");
                return result;
            }
        } else {
            const int hidden = w_.n_embd;
            const int vocab  = w_.n_vocab;
            std::vector<float> logits;

            // Re-step last token to get logits
            int32_t last_tok = req.prompt.back();
            std::vector<float> embed_buf(hidden);
            w_.embedder.embed(&last_tok, 1, embed_buf.data());
            float scale = std::sqrt((float)hidden);
            for (int j = 0; j < hidden; ++j) embed_buf[j] *= scale;

            if (!gemma4_step(backend_, w_, cache_, embed_buf.data(),
                             &last_tok, 1, committed - 1, logits,
                             kvflash_active() ? &kvflash_pager_ : nullptr)) {
                live_kv_tokens_.clear();
                live_kv_valid_ = false;
                result.fail(GenerateErrorCode::BackendSpecific, "first logits");
                return result;
            }

            // Sample first token
            int32_t first;
            if (sampler_.needs_logit_processing()) {
                first = sample_logits(logits.data(), vocab, sampler_,
                                       result.tokens, sampler_rng_);
            } else {
                first = 0;
                float best = logits[0];
                for (int j = 1; j < vocab; ++j) {
                    if (logits[j] > best) { best = logits[j]; first = j; }
                }
            }
            const bool ok = do_decode(committed, first, result.tokens, out_io, budget);
            result.budget_forced_close = budget.forced_close();
            if (!ok) {
                result.fail(GenerateErrorCode::DecodeFailed);
                return result;
            }
            out_io.emit(-1);
        }
    } else {
        out_io.emit(-1);
    }
    result.decode_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_decode_start).count();
    result.succeed();
    return result;
}

// ── Restore + Generate ─────────────────────────────────────────────────

GenerateResult Gemma4Backend::restore_and_generate_impl(int slot,
                                                        const GenerateRequest & req,
                                                        const DaemonIO & io) {
    GenerateResult result;
    if (parked_) { result.fail(GenerateErrorCode::ModelParked); return result; }

    DaemonIO out_io = io.with_token_callback(req.on_token);

    if (slot < 0 || slot >= PREFIX_SLOTS || !snapshot_used(slot)) {
        result.fail(GenerateErrorCode::InvalidSnapshotSlot);
        out_io.emit(-1);
        return result;
    }

    const int prompt_len = (int)req.prompt.size();
    int snap_pos = 0;

    if (slot == live_slot_) {
        if (prompt_len > 0 && prompt_len < cache_.cur_pos) {
            std::fprintf(stderr,
                "[pc] snapshot longer than prompt (snap=%d > prompt=%d) — "
                "fresh prefill fallback\n", cache_.cur_pos, prompt_len);
            snapshot_flush_deferred();
            return generate_impl(req, io);
        }
        // L1 hit: cache already holds exact KV, target_feat, cur_pos, last_tok.
        live_slot_ = -1;
        snap_pos = cache_.cur_pos;
        result.restored_prefix_tokens = snap_pos;
    } else {
        if (live_slot_ >= 0) {
            snapshot_flush_deferred();
        }
        const auto & snap = snapshots_[slot];
        if (!snap.ctx) {
            result.fail(GenerateErrorCode::InvalidSnapshotSlot);
            out_io.emit(-1);
            return result;
        }
        if (prompt_len > 0 && prompt_len < snap.cur_pos) {
            // Snapshot covers more KV than the new prompt (client edited or
            // summarized its history). Fall back to a fresh full prefill.
            std::fprintf(stderr,
                "[pc] snapshot longer than prompt (snap=%d > prompt=%d) — "
                "fresh prefill fallback\n", snap.cur_pos, prompt_len);
            return generate_impl(req, io);
        }

        // Restore snapshot into cache per-head (cache: [D, cache_len, Hk]).
        for (int il = 0; il < cache_.n_layer; ++il) {
            if (cache_.k[il] && cache_.v[il] && snap.k_snap[il] && snap.v_snap[il]) {
                ggml_tensor * ck = cache_.k[il];
                ggml_tensor * cv = cache_.v[il];
                const int64_t D_k = ck->ne[0];
                const int64_t D_v = cv->ne[0];
                const int Hk_k = (int)ck->ne[2];
                const int Hk_v = (int)cv->ne[2];
                const int cache_len_k = (int)ck->ne[1];
                const int cache_len_v = (int)cv->ne[1];
                const int save_pos_k = (int)snap.k_snap[il]->ne[1];
                const int save_pos_v = (int)snap.v_snap[il]->ne[1];
                const size_t row_bytes_k = ggml_row_size(ck->type, D_k);
                const size_t row_bytes_v = ggml_row_size(cv->type, D_v);
                const size_t head_bytes_src_k = row_bytes_k * (size_t)save_pos_k;
                const size_t head_bytes_dst_k = row_bytes_k * (size_t)cache_len_k;
                const size_t head_bytes_src_v = row_bytes_v * (size_t)save_pos_v;
                const size_t head_bytes_dst_v = row_bytes_v * (size_t)cache_len_v;

                for (int h = 0; h < Hk_k; ++h) {
                    ggml_backend_tensor_set(ck,
                        (const char *)snap.k_snap[il]->data + (size_t)h * head_bytes_src_k,
                        (size_t)h * head_bytes_dst_k, head_bytes_src_k);
                }
                for (int h = 0; h < Hk_v; ++h) {
                    ggml_backend_tensor_set(cv,
                        (const char *)snap.v_snap[il]->data + (size_t)h * head_bytes_src_v,
                        (size_t)h * head_bytes_dst_v, head_bytes_src_v);
                }
            }
        }

        // Restore target_feat from snapshot
        if (snap.feat_snap && cache_.target_feat) {
            int32_t feat_len = (int32_t)snap.feat_snap->ne[1];
            if (snap.meta_snap) {
                int32_t meta[4] = {0, 0, 0, 0};
                ggml_backend_tensor_get(snap.meta_snap, meta, 0, sizeof(meta));
                feat_len = meta[2];
            }
            if (feat_len > 0) {
                const size_t feat_nbytes = ggml_nbytes(snap.feat_snap);
                if (feat_nbytes <= ggml_nbytes(cache_.target_feat)) {
                    ggml_backend_tensor_set(cache_.target_feat, snap.feat_snap->data, 0, feat_nbytes);
                }
            }
        }

        snap_pos = snap.cur_pos;
        cache_.cur_pos = snap_pos;
        cache_.last_tok = snap.last_tok;
        result.restored_prefix_tokens = snap_pos;

        if (snap.has_tokens && (int)snap.tokens.size() == snap_pos) {
            live_kv_tokens_ = snap.tokens;
            live_kv_valid_ = true;
        } else {
            live_kv_tokens_.clear();
            live_kv_valid_ = false;
        }

        // kvflash: the restored prefix is identity-mapped; rebuild the pager
        // mapping over [0, snap_pos) before the delta prefill extends it.
        if (kvflash_active()) {
            if (snap_pos > kvflash_tokens_ - kvflash_pager_.chunk_tokens()) {
                std::fprintf(stderr, "[kvflash] restored prefix (%d) exceeds pool %d\n",
                             snap_pos, kvflash_tokens_);
                live_kv_tokens_.clear();
                live_kv_valid_ = false;
                result.fail(GenerateErrorCode::ResourceExhausted);
                return result;
            }
            kvflash_pager_.reset();
            if (!kvflash_alloc_span(0, snap_pos)) {
                live_kv_tokens_.clear();
                live_kv_valid_ = false;
                result.fail(GenerateErrorCode::BackendSpecific, "kvflash_slot");
                return result;
            }
        }
    }

    // Set up sampler
    sampler_ = req.sampler;
    if (req.do_sample) {
        sampler_rng_.seed(request_rng_seed(sampler_));
    }

    // Diff-prefill: only prefill tokens beyond the cached prefix
    int committed = snap_pos;

    // Timing: prefill wall-clock for the delta. Same instrumentation as
    // generate() — only the delta range is prefilled; the snap-pos prefix
    // is already in cache. Surface via result.prefill_s for usage.timings.
    // Split delta prefill when req.snap_pos lies inside (snap_pos, prompt_len)
    // so inline snapshots capture live KV rings, target_feat, and last_tok
    // genuinely at req.snap_pos.
    double prefill_s = 0.0;
    if (req.snap_slot >= 0 && req.snap_pos == snap_pos && snap_pos > 0) {
        if (snapshot_save(req.snap_slot)) {
            std::fprintf(stderr, "[gemma4] inline-snap slot=%d cur_pos=%d\n",
                         req.snap_slot, req.snap_pos);
        }
        if (prompt_len > snap_pos) {
            std::vector<int32_t> delta(req.prompt.begin() + snap_pos, req.prompt.end());
            auto t_prefill_start = std::chrono::steady_clock::now();
            committed = do_prefill(delta, out_io, /*kv_offset=*/snap_pos);
            prefill_s += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_prefill_start).count();
            result.prefill_s = prefill_s;
            if (committed < 0) {
                result.fail(GenerateErrorCode::PrefillFailed);
                return result;
            }
        }
        if (out_io.is_cancelled()) {
            result.succeed();
            return result;
        }
    } else if (req.snap_slot >= 0 && req.snap_pos > snap_pos && req.snap_pos < prompt_len) {
        std::vector<int32_t> head(req.prompt.begin() + snap_pos,
                                  req.prompt.begin() + req.snap_pos);
        std::vector<int32_t> tail(req.prompt.begin() + req.snap_pos, req.prompt.end());

        auto t_head_start = std::chrono::steady_clock::now();
        committed = do_prefill(head, out_io, /*kv_offset=*/snap_pos);
        prefill_s += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_head_start).count();
        result.prefill_s = prefill_s;
        if (committed < 0) {
            result.fail(GenerateErrorCode::PrefillFailed);
            return result;
        }
        if (out_io.is_cancelled()) {
            result.succeed();
            return result;
        }

        if (committed == req.snap_pos && snapshot_save(req.snap_slot)) {
            std::fprintf(stderr, "[gemma4] inline-snap slot=%d cur_pos=%d\n",
                         req.snap_slot, req.snap_pos);
        }

        auto t_tail_start = std::chrono::steady_clock::now();
        committed = do_prefill(tail, out_io, /*kv_offset=*/req.snap_pos);
        prefill_s += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_tail_start).count();
        result.prefill_s = prefill_s;
        if (committed < 0) {
            result.fail(GenerateErrorCode::PrefillFailed);
            return result;
        }
        if (out_io.is_cancelled()) {
            result.succeed();
            return result;
        }
    } else {
        auto t_prefill_start = std::chrono::steady_clock::now();
        if (prompt_len > snap_pos) {
            // Compute delta (tokens after the snapshot)
            std::vector<int32_t> delta(req.prompt.begin() + snap_pos, req.prompt.end());
            committed = do_prefill(delta, out_io, /*kv_offset=*/snap_pos);
            if (committed < 0) {
                result.fail(GenerateErrorCode::PrefillFailed);
                return result;
            }
        }
        // else: prompt_len == snap_pos → no delta, committed stays at snap_pos
        result.prefill_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_prefill_start).count();
        if (out_io.is_cancelled()) {
            result.succeed();
            return result;
        }

        // Inline snapshot at snap_pos for prefix cache (new snap from this request)
        if (req.snap_slot >= 0 && req.snap_pos == committed && committed > 0) {
            if (snapshot_save(req.snap_slot)) {
                std::fprintf(stderr, "[gemma4] inline-snap slot=%d cur_pos=%d\n",
                             req.snap_slot, req.snap_pos);
            }
        }
    }

    // Full feature mirror resync after restore: do_prefill only synced the
    // delta [snap_pos..committed). Re-sync the entire [0..committed) range so
    // the draft model sees correct features for the full context.
    if (feature_mirror_.target_feat && cache_.target_feat && !draft_parked_ && committed > 0) {
        draft_feature_mirror_sync_tail(cache_.target_feat, cache_.target_feat_cap,
                                       feature_mirror_, committed);
    }

    // Generate
    auto t_decode_start = std::chrono::steady_clock::now();
    ThinkingBudget budget(req.budget_hook, req.n_gen);
    if (req.n_gen > 0) {
        const bool can_spec = !req.force_ar_decode
            && dflash_target_
            && !draft_parked_
            && feature_mirror_.target_feat
            && sampler_.temp == 0.0f;

        if (can_spec) {
            result.spec_decode_ran = true;
            const bool ok = do_spec_decode(committed, result.tokens, out_io,
                                           budget, &result.accept_rate);
            result.budget_forced_close = budget.forced_close();
            if (!ok) {
                result.fail(GenerateErrorCode::BackendSpecific, "spec_decode");
                return result;
            }
        } else {
            const int hidden = w_.n_embd;
            const int vocab  = w_.n_vocab;
            std::vector<float> logits;

            // Re-step last token to get logits for first generated token
            int32_t last_tok = req.prompt.back();
            std::vector<float> embed_buf(hidden);
            w_.embedder.embed(&last_tok, 1, embed_buf.data());
            float scale = std::sqrt((float)hidden);
            for (int j = 0; j < hidden; ++j) embed_buf[j] *= scale;

            if (!gemma4_step(backend_, w_, cache_, embed_buf.data(),
                             &last_tok, 1, committed - 1, logits,
                             kvflash_active() ? &kvflash_pager_ : nullptr)) {
                live_kv_tokens_.clear();
                live_kv_valid_ = false;
                result.fail(GenerateErrorCode::BackendSpecific, "first logits");
                return result;
            }

            // Sample first token
            int32_t first;
            if (sampler_.temp > 0) {
                first = sample_logits(logits.data(), vocab, sampler_,
                                       result.tokens, sampler_rng_);
            } else {
                first = 0;
                float best = logits[0];
                for (int j = 1; j < vocab; ++j) {
                    if (logits[j] > best) { best = logits[j]; first = j; }
                }
            }
            const bool ok = do_decode(committed, first, result.tokens, out_io, budget);
            result.budget_forced_close = budget.forced_close();
            if (!ok) {
                result.fail(GenerateErrorCode::DecodeFailed);
                return result;
            }
            out_io.emit(-1);
        }
    } else {
        out_io.emit(-1);
    }
    result.decode_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_decode_start).count();
    result.succeed();
    return result;
}

// ── Snapshots ──────────────────────────────────────────────────────────

void Gemma4Backend::free_backend_snapshot(BackendSnapshot & s) {
    free_gemma4_snapshot(s);
    s.meta_snap = nullptr;
    std::vector<int32_t>().swap(s.tokens);
    s.has_tokens = false;
}

size_t Gemma4Backend::snapshot_bytes_estimate(int tokens) const {
    if (tokens <= 0 || cache_.max_ctx <= 0 || cache_.k.empty()) return 0;
    const int snap_pos = std::min(tokens, cache_.max_ctx);
    size_t total = 0;
    for (int il = 0; il < cache_.n_layer; ++il) {
        if (il >= (int)cache_.k.size() || il >= (int)cache_.v.size()) break;
        const ggml_tensor * ck = cache_.k[il];
        const ggml_tensor * cv = cache_.v[il];
        if (!ck || !cv) continue;
        const int save_pos_k = std::min(snap_pos, (int)ck->ne[1]);
        const int save_pos_v = std::min(snap_pos, (int)cv->ne[1]);
        total += ggml_row_size(ck->type, ck->ne[0]) * (size_t)save_pos_k * (size_t)ck->ne[2];
        total += ggml_row_size(cv->type, cv->ne[0]) * (size_t)save_pos_v * (size_t)cv->ne[2];
    }
    if (cache_.target_feat && cache_.target_feat_cap > 0) {
        const int feat_len = std::max(1, std::min(snap_pos, cache_.target_feat_cap));
        total += ggml_row_size(cache_.target_feat->type, cache_.target_feat->ne[0]) * (size_t)feat_len;
    }
    total += 4 * sizeof(int32_t);  // snap_g4_meta
    total += (size_t)snap_pos * sizeof(int32_t);  // BackendSnapshot::tokens
    return total;
}

bool Gemma4Backend::snapshot_save(int slot) {
    if (parked_) return false;
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    // kvflash: snapshots copy rows [0, snap_pos) assuming identity layout,
    // which breaks after the first page-out relocates a chunk.
    if (kvflash_active() && !kvflash_pager_.is_identity()) {
        std::fprintf(stderr, "[kvflash] snapshot skipped: pool has relocated "
                             "chunks (page-table serialization not implemented)\n");
        return false;
    }

    if (live_slot_ >= 0 && live_slot_ != slot) {
        snapshot_flush_deferred();
    }

    const int n_layer = cache_.n_layer;
    const int snap_pos = cache_.cur_pos;
    if (snap_pos <= 0 || snap_pos > cache_.max_ctx) return false;

    // Find deepest matching ancestor snapshot for full-attention delta-copy.
    const BackendSnapshot * anc = nullptr;
    if (live_kv_valid_ && (int)live_kv_tokens_.size() >= snap_pos) {
        for (int a = 0; a < PREFIX_SLOTS; ++a) {
            if (a == slot || a == live_slot_) continue;
            const auto & cand = snapshots_[a];
            if (!cand.ctx || !cand.buf || !cand.has_tokens) continue;
            if (cand.cur_pos <= 0 || cand.cur_pos > snap_pos) continue;
            if (!ggml_backend_buffer_is_host(cand.buf)) continue;
            if ((int)cand.tokens.size() != cand.cur_pos) continue;
            if (!std::equal(cand.tokens.begin(), cand.tokens.end(),
                            live_kv_tokens_.begin())) continue;
            if (!anc || cand.cur_pos > anc->cur_pos) anc = &cand;
        }
    }

    // Build transactionally into a temporary snapshot so failure never clobbers
    // an existing slot.
    BackendSnapshot tmp;
    const bool has_feat_tensor = (cache_.target_feat && cache_.target_feat_cap > 0);
    const int feat_len = has_feat_tensor ? std::min(snap_pos, cache_.target_feat_cap) : 0;

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() *
        (size_t)(n_layer * 2 + (has_feat_tensor ? 1 : 0) + 1 + 4) + 4096;
    ip.no_alloc = true;
    tmp.ctx = ggml_init(ip);
    if (!tmp.ctx) return false;

    tmp.k_snap.resize((size_t)n_layer, nullptr);
    tmp.v_snap.resize((size_t)n_layer, nullptr);
    char name[64];
    for (int il = 0; il < n_layer; ++il) {
        if (cache_.k[il] && cache_.v[il]) {
            ggml_tensor * ck = cache_.k[il];
            ggml_tensor * cv = cache_.v[il];
            const int save_pos_k = std::min(snap_pos, (int)ck->ne[1]);
            const int save_pos_v = std::min(snap_pos, (int)cv->ne[1]);
            tmp.k_snap[(size_t)il] = ggml_new_tensor_3d(tmp.ctx, ck->type,
                                                        ck->ne[0], save_pos_k, ck->ne[2]);
            tmp.v_snap[(size_t)il] = ggml_new_tensor_3d(tmp.ctx, cv->type,
                                                        cv->ne[0], save_pos_v, cv->ne[2]);
            if (!tmp.k_snap[(size_t)il] || !tmp.v_snap[(size_t)il]) {
                free_backend_snapshot(tmp);
                return false;
            }
            std::snprintf(name, sizeof(name), "snap_g4_k_%03d", il);
            ggml_set_name(tmp.k_snap[(size_t)il], name);
            std::snprintf(name, sizeof(name), "snap_g4_v_%03d", il);
            ggml_set_name(tmp.v_snap[(size_t)il], name);
        }
    }

    // target_feat: always declare when target_feat is active so disk layout_of()
    // stays invariant; shape is [ne[0], max(1, feat_len)].
    if (has_feat_tensor) {
        tmp.feat_snap = ggml_new_tensor_2d(tmp.ctx, cache_.target_feat->type,
                                           cache_.target_feat->ne[0],
                                           std::max(1, feat_len));
        if (!tmp.feat_snap) {
            free_backend_snapshot(tmp);
            return false;
        }
        ggml_set_name(tmp.feat_snap, "snap_g4_feat");
        tmp.feat_cap = cache_.target_feat_cap;
    }

    tmp.meta_snap = ggml_new_tensor_1d(tmp.ctx, GGML_TYPE_I32, 4);
    if (!tmp.meta_snap) {
        free_backend_snapshot(tmp);
        return false;
    }
    ggml_set_name(tmp.meta_snap, "snap_g4_meta");

    ggml_backend_t alloc_backend = snap_backend_ ? snap_backend_ : backend_;
    tmp.buf = ggml_backend_alloc_ctx_tensors(tmp.ctx, alloc_backend);
    if (!tmp.buf) {
        free_backend_snapshot(tmp);
        return false;
    }
    ggml_backend_buffer_clear(tmp.buf, 0);

    const bool tmp_is_host = ggml_backend_buffer_is_host(tmp.buf);

    // Copy valid positions per head.
    // Cache: [D, cache_len, Hk], Snap: [D, save_pos, Hk]
    for (int il = 0; il < n_layer; ++il) {
        if (cache_.k[il] && cache_.v[il] && tmp.k_snap[(size_t)il] && tmp.v_snap[(size_t)il]) {
            ggml_tensor * ck = cache_.k[il];
            ggml_tensor * cv = cache_.v[il];
            const int cache_len_k = (int)ck->ne[1];
            const int cache_len_v = (int)cv->ne[1];
            const int save_pos_k = (int)tmp.k_snap[(size_t)il]->ne[1];
            const int save_pos_v = (int)tmp.v_snap[(size_t)il]->ne[1];
            const size_t row_bytes_k = ggml_row_size(ck->type, ck->ne[0]);
            const size_t row_bytes_v = ggml_row_size(cv->type, cv->ne[0]);
            const size_t head_bytes_src_k = row_bytes_k * (size_t)cache_len_k;
            const size_t head_bytes_dst_k = row_bytes_k * (size_t)save_pos_k;
            const size_t head_bytes_src_v = row_bytes_v * (size_t)cache_len_v;
            const size_t head_bytes_dst_v = row_bytes_v * (size_t)save_pos_v;

            // Delta-copy only on full-attention (non-wrapping) layers where [0..anc_pos)
            // is immutable. SWA / wrapping layers (cache_len < max_ctx) always D2H full span.
            int anc_pos_k = 0;
            int anc_pos_v = 0;
            if (tmp_is_host && anc && il < (int)anc->k_snap.size() && il < (int)anc->v_snap.size()) {
                const ggml_tensor * ak = anc->k_snap[(size_t)il];
                const ggml_tensor * av = anc->v_snap[(size_t)il];
                if (cache_len_k >= cache_.max_ctx && ak &&
                    ak->type == ck->type && ak->ne[0] == ck->ne[0] && ak->ne[2] == ck->ne[2] &&
                    ak->ne[1] == anc->cur_pos && anc->cur_pos > 0 && anc->cur_pos <= save_pos_k) {
                    anc_pos_k = anc->cur_pos;
                }
                if (cache_len_v >= cache_.max_ctx && av &&
                    av->type == cv->type && av->ne[0] == cv->ne[0] && av->ne[2] == cv->ne[2] &&
                    av->ne[1] == anc->cur_pos && anc->cur_pos > 0 && anc->cur_pos <= save_pos_v) {
                    anc_pos_v = anc->cur_pos;
                }
            }

            const int Hk_k = (int)ck->ne[2];
            const size_t anc_bytes_k = row_bytes_k * (size_t)anc_pos_k;
            const size_t delta_bytes_k = row_bytes_k * (size_t)(save_pos_k - anc_pos_k);
            for (int h = 0; h < Hk_k; ++h) {
                if (anc_pos_k > 0) {
                    std::memcpy((char *)tmp.k_snap[(size_t)il]->data + (size_t)h * head_bytes_dst_k,
                                (const char *)anc->k_snap[(size_t)il]->data + (size_t)h * anc_bytes_k,
                                anc_bytes_k);
                }
                if (delta_bytes_k > 0) {
                    ggml_backend_tensor_get(ck,
                        (char *)tmp.k_snap[(size_t)il]->data + (size_t)h * head_bytes_dst_k + anc_bytes_k,
                        (size_t)h * head_bytes_src_k + anc_bytes_k,
                        delta_bytes_k);
                }
            }

            const int Hk_v = (int)cv->ne[2];
            const size_t anc_bytes_v = row_bytes_v * (size_t)anc_pos_v;
            const size_t delta_bytes_v = row_bytes_v * (size_t)(save_pos_v - anc_pos_v);
            for (int h = 0; h < Hk_v; ++h) {
                if (anc_pos_v > 0) {
                    std::memcpy((char *)tmp.v_snap[(size_t)il]->data + (size_t)h * head_bytes_dst_v,
                                (const char *)anc->v_snap[(size_t)il]->data + (size_t)h * anc_bytes_v,
                                anc_bytes_v);
                }
                if (delta_bytes_v > 0) {
                    ggml_backend_tensor_get(cv,
                        (char *)tmp.v_snap[(size_t)il]->data + (size_t)h * head_bytes_dst_v + anc_bytes_v,
                        (size_t)h * head_bytes_src_v + anc_bytes_v,
                        delta_bytes_v);
                }
            }
        }
    }

    // target_feat: copy min(snap_pos, cap) positions from GPU to snapshot
    if (tmp.feat_snap && cache_.target_feat && feat_len > 0) {
        ggml_backend_tensor_get(cache_.target_feat, tmp.feat_snap->data,
                                0, ggml_nbytes(tmp.feat_snap));
    }

    const int32_t meta[4] = {1, snap_pos, feat_len, cache_.last_tok};
    ggml_backend_tensor_set(tmp.meta_snap, meta, 0, sizeof(meta));

    tmp.cur_pos = snap_pos;
    tmp.last_tok = cache_.last_tok;
    if (live_kv_valid_ && (int)live_kv_tokens_.size() >= snap_pos) {
        tmp.tokens.assign(live_kv_tokens_.begin(), live_kv_tokens_.begin() + snap_pos);
        tmp.has_tokens = true;
    }

    if (live_slot_ == slot) live_slot_ = -1;
    free_backend_snapshot(snapshots_[slot]);
    std::swap(snapshots_[slot], tmp);

    std::fprintf(stderr, "[gemma4] snapshot saved slot=%d pos=%d%s\n",
                 slot, snapshots_[slot].cur_pos,
                 anc ? " (delta)" : "");
    return true;
}

bool Gemma4Backend::snapshot_save_deferred(int slot) {
    if (parked_) return false;
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    if (cache_.cur_pos <= 0 || cache_.cur_pos > cache_.max_ctx) return false;
    if (kvflash_active() && !kvflash_pager_.is_identity()) return false;
    if (live_slot_ >= 0 && live_slot_ != slot) {
        snapshot_flush_deferred();
    }
    free_backend_snapshot(snapshots_[slot]);
    live_slot_ = slot;
    return true;
}

void Gemma4Backend::snapshot_flush_deferred() {
    const int slot = live_slot_;
    live_slot_ = -1;
    if (slot >= 0) {
        snapshot_save(slot);
    }
}

void Gemma4Backend::snapshot_free(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return;
    if (slot == live_slot_) live_slot_ = -1;
    free_backend_snapshot(snapshots_[slot]);
}

bool Gemma4Backend::snapshot_used(int slot) const {
    return slot >= 0 && slot < PREFIX_SLOTS &&
           (slot == live_slot_ || snapshots_[slot].ctx != nullptr);
}

int Gemma4Backend::snapshot_cur_pos(int slot) const {
    if (slot < 0 || slot >= PREFIX_SLOTS) return 0;
    if (slot == live_slot_) return cache_.cur_pos;
    if (!snapshots_[slot].ctx) return 0;
    return snapshots_[slot].cur_pos;
}

ModelBackend::SnapshotRef Gemma4Backend::snapshot_ref(int slot) const {
    SnapshotRef ref;
    if (slot < 0 || slot >= PREFIX_SLOTS || slot == live_slot_) return ref;
    const auto & snap = snapshots_[slot];
    if (!snap.ctx || !snap.buf) return ref;
    ref.ctx = snap.ctx;
    ref.buf = snap.buf;
    ref.cur_pos = snap.cur_pos;
    ref.last_tok = snap.last_tok;
    return ref;
}

OwnedSnapshot Gemma4Backend::snapshot_detach(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return {};
    if (slot == live_slot_) {
        snapshot_flush_deferred();
    }
    auto & snap = snapshots_[slot];
    if (!snap.ctx || !snap.buf) {
        free_backend_snapshot(snap);
        return {};
    }
    if (ggml_backend_buffer_is_host(snap.buf)) {
        OwnedSnapshot out(snap.ctx, snap.buf, snap.cur_pos, snap.last_tok);
        snap.ctx = nullptr;
        snap.buf = nullptr;
        free_backend_snapshot(snap);
        return out;
    }
    return ModelBackend::snapshot_detach(slot);
}

bool Gemma4Backend::snapshot_adopt(int slot, ggml_context * ctx,
                                   ggml_backend_buffer_t buf, int cur_pos,
                                   int32_t last_tok) {
    if (parked_ || slot < 0 || slot >= PREFIX_SLOTS || !ctx || !buf ||
        !ggml_backend_buffer_is_host(buf)) return false;
    if (cur_pos <= 0 || cur_pos > cache_.max_ctx) return false;
    const int n_layer = cache_.n_layer;
    if (n_layer <= 0 || (int)cache_.k.size() < n_layer || (int)cache_.v.size() < n_layer) {
        return false;
    }

    BackendSnapshot adopted;
    adopted.k_snap.assign((size_t)n_layer, nullptr);
    adopted.v_snap.assign((size_t)n_layer, nullptr);

    char expected[64];
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t;
         t = ggml_get_next_tensor(ctx, t)) {
        if (!t->data || !t->buffer || !ggml_is_contiguous(t)) return false;
        const char * name = ggml_get_name(t);
        int il = -1;
        if (std::strcmp(name, "snap_g4_meta") == 0) {
            if (adopted.meta_snap) return false;
            adopted.meta_snap = t;
        } else if (std::strcmp(name, "snap_g4_feat") == 0) {
            if (adopted.feat_snap) return false;
            adopted.feat_snap = t;
        } else if (std::sscanf(name, "snap_g4_k_%03d", &il) == 1 && il >= 0 && il < n_layer) {
            std::snprintf(expected, sizeof(expected), "snap_g4_k_%03d", il);
            if (std::strcmp(name, expected) != 0 || adopted.k_snap[(size_t)il]) return false;
            adopted.k_snap[(size_t)il] = t;
        } else if (std::sscanf(name, "snap_g4_v_%03d", &il) == 1 && il >= 0 && il < n_layer) {
            std::snprintf(expected, sizeof(expected), "snap_g4_v_%03d", il);
            if (std::strcmp(name, expected) != 0 || adopted.v_snap[(size_t)il]) return false;
            adopted.v_snap[(size_t)il] = t;
        } else {
            return false;
        }
    }

    if (!adopted.meta_snap || adopted.meta_snap->type != GGML_TYPE_I32 ||
        adopted.meta_snap->ne[0] != 4 || adopted.meta_snap->ne[1] != 1 ||
        adopted.meta_snap->ne[2] != 1 || adopted.meta_snap->ne[3] != 1) {
        return false;
    }
    int32_t meta[4] = {0, 0, 0, 0};
    ggml_backend_tensor_get(adopted.meta_snap, meta, 0, sizeof(meta));
    const int32_t version = meta[0];
    const int32_t meta_cur_pos = meta[1];
    const int32_t meta_feat_len = meta[2];
    if (version != 1 || meta_cur_pos != cur_pos) {
        return false;
    }

    for (int il = 0; il < n_layer; ++il) {
        const ggml_tensor * ck = cache_.k[(size_t)il];
        const ggml_tensor * cv = cache_.v[(size_t)il];
        const ggml_tensor * sk = adopted.k_snap[(size_t)il];
        const ggml_tensor * sv = adopted.v_snap[(size_t)il];
        if (!ck || !cv) {
            if (sk || sv) return false;
            continue;
        }
        if (!sk || !sv) return false;
        const int64_t expected_k = std::min<int64_t>(cur_pos, ck->ne[1]);
        const int64_t expected_v = std::min<int64_t>(cur_pos, cv->ne[1]);
        if (sk->type != ck->type || sk->ne[0] != ck->ne[0] ||
            sk->ne[1] != expected_k || sk->ne[2] != ck->ne[2] || sk->ne[3] != 1) {
            return false;
        }
        if (sv->type != cv->type || sv->ne[0] != cv->ne[0] ||
            sv->ne[1] != expected_v || sv->ne[2] != cv->ne[2] || sv->ne[3] != 1) {
            return false;
        }
    }

    if (cache_.target_feat && cache_.target_feat_cap > 0) {
        const int expected_feat = std::min(cur_pos, cache_.target_feat_cap);
        const int64_t expected_rows = std::max(1, expected_feat);
        if (!adopted.feat_snap ||
            meta_feat_len != expected_feat ||
            adopted.feat_snap->type != cache_.target_feat->type ||
            adopted.feat_snap->ne[0] != cache_.target_feat->ne[0] ||
            adopted.feat_snap->ne[1] != expected_rows ||
            adopted.feat_snap->ne[2] != 1 || adopted.feat_snap->ne[3] != 1) {
            return false;
        }
        adopted.feat_cap = cache_.target_feat_cap;
    } else {
        if (adopted.feat_snap || meta_feat_len != 0) {
            return false;
        }
        adopted.feat_cap = 0;
    }

    adopted.ctx = ctx;
    adopted.buf = buf;
    adopted.cur_pos = cur_pos;
    adopted.last_tok = last_tok;
    adopted.has_tokens = false;

    if (live_slot_ == slot) live_slot_ = -1;
    free_backend_snapshot(snapshots_[slot]);
    std::swap(snapshots_[slot], adopted);

    std::fprintf(stderr, "[gemma4] snapshot adopted slot=%d pos=%d last_tok=%d\n",
                 slot, cur_pos, last_tok);
    return true;
}

ModelBackend::MemoryReport Gemma4Backend::memory_report() const {
    MemoryReport report;
    const auto bytes = [](const ggml_tensor * t) {
        return t ? (uint64_t) ggml_nbytes(t) : (uint64_t) 0;
    };
    if (cache_.buf) {
        report.available = true;
        report.cache.host = ggml_backend_buffer_is_host(cache_.buf);
        report.cache.capacity_tokens = cache_.max_ctx;
        report.cache.live_tokens = cache_.cur_pos;
        for (size_t il = 0; il < cache_.k.size(); ++il) {
            report.cache.kv_bytes += bytes(cache_.k[il]);
        }
        for (size_t il = 0; il < cache_.v.size(); ++il) {
            report.cache.kv_bytes += bytes(cache_.v[il]);
        }
        report.cache.draft_feature_bytes = bytes(cache_.target_feat);
        uint64_t allocated = ggml_backend_buffer_get_size(cache_.buf);
        if (cache_.feat_buf) allocated += ggml_backend_buffer_get_size(cache_.feat_buf);
        const uint64_t named = report.cache.kv_bytes + report.cache.draft_feature_bytes;
        report.cache.other_bytes = allocated > named ? allocated - named : 0;
        report.cache.host_state_bytes =
            (uint64_t) (kvflash_history_.capacity() * sizeof(int32_t)) +
            (uint64_t) (kvflash_scores_.capacity() * sizeof(float)) +
            (uint64_t) (live_kv_tokens_.capacity() * sizeof(int32_t));
        feature_mirror_.add_memory_bytes(
            report.cache.draft_feature_bytes,
            report.cache.other_bytes,
            report.cache.host_state_bytes);
        if (kvflash_active()) {
            const int64_t hb = kvflash_pager_.stats().host_bytes;
            if (hb > 0) report.cache.host_state_bytes += (uint64_t) hb;
        }
    }
    for (int slot = 0; slot < PREFIX_SLOTS; ++slot) {
        if (slot == live_slot_) {
            report.snapshots.push_back({slot, cache_.cur_pos, 0, false, 0, 0});
            continue;
        }
        const auto & snap = snapshots_[slot];
        if (!snap.ctx || !snap.buf) continue;
        const uint64_t host_copy_bytes =
            (uint64_t) (snap.tokens.capacity() * sizeof(int32_t));
        report.snapshots.push_back({slot, snap.cur_pos,
                                    ggml_backend_buffer_get_size(snap.buf),
                                    ggml_backend_buffer_is_host(snap.buf),
                                    host_copy_bytes, -1});
    }
    return report;
}

// ── Compress / drafter ─────────────────────────────────────────────────

bool Gemma4Backend::handle_compress(const std::string & line,
                                     const DaemonIO & io) {
    // Check for "nopark" suffix
    bool skip_park = (line.size() >= 16 &&
                      line.compare(line.size() - 7, 7, " nopark") == 0);

    // Parse: "compress <path> <keep_x1000> <drafter_gguf> [nopark]"
    char ppath[1024];
    int  keep_x1000 = 0;
    char drafter_path[1024] = {0};
    const int n = std::sscanf(line.c_str() + 9, "%1023s %d %1023s",
                               ppath, &keep_x1000, drafter_path);
    if (n < 2) {
        std::fprintf(stderr, "[compress] bad args\n");
        io.emit(-1);
        return false;
    }

    const char * dpath = (n >= 3 && drafter_path[0])
        ? drafter_path
        : "/opt/lucebox/models/drafter/Qwen3.5-0.8B-BF16.gguf";

    // Park target to free VRAM for the drafter (unless skip_park).
    const bool was_parked = parked_;
    if (!skip_park && !parked_) {
        park(ParkTarget::TargetModel);
    }

    // Synchronize backend
    ggml_backend_synchronize(backend_);

    // Load drafter (lazy — stays resident for subsequent calls)
    if (!drafter_loaded_) {
        std::fprintf(stderr, "[compress] loading drafter from %s ...\n", dpath);
        if (!load_drafter(dpath, /*gpu_layers=*/999, drafter_ctx_)) {
            std::fprintf(stderr, "[compress] drafter init failed: %s\n",
                         luce_last_error());
            io.emit(-1);
            if (!skip_park && !was_parked) unpark(ParkTarget::TargetModel);
            return false;
        }
        drafter_loaded_ = true;
        std::fprintf(stderr, "[compress] drafter ready\n");
    }

    std::vector<int32_t> tokens = read_int32_file(ppath);
    bool ok = false;
    if (!tokens.empty()) {
        const float keep = (float)keep_x1000 / 1000.0f;
        auto compressed = drafter_score_and_compress(drafter_ctx_, tokens, keep,
            /*chunk_size=*/32, /*n_lookahead=*/8, /*pool_kernel=*/13,
            (int)tokens.size());
        ok = !compressed.empty();
        if (ok) {
            std::fprintf(stderr, "[compress] %zu -> %zu tokens\n",
                          tokens.size(), compressed.size());
            for (int32_t t : compressed) io.emit(t);
        }
    }
    io.emit(-1);

    // Restore park state
    if (!skip_park && !was_parked) {
        unpark(ParkTarget::TargetModel);
    }

    return ok;
}

void Gemma4Backend::free_drafter() {
    if (drafter_loaded_) {
        ::luce::common::free_drafter(drafter_ctx_);
        drafter_loaded_ = false;
    }
}

bool Gemma4Backend::try_handle_command(const std::string & line,
                                        const DaemonIO & io) {
    (void)line; (void)io;
    return false;  // no arch-specific commands
}

bool Gemma4Backend::load_decode_draft() {
    if (!cfg_.draft_path) return false;
    if (draft_backend_ && feature_mirror_.target_feat) {
        draft_parked_ = false;
        return true;
    }

    const int draft_gpu = (cfg_.draft_gpu >= 0) ? cfg_.draft_gpu : cfg_.device.gpu;
    draft_backend_ = ggml_backend_cuda_init(draft_gpu);
    if (!draft_backend_) {
        std::fprintf(stderr, "[gemma4] draft CUDA init failed (gpu=%d)\n", draft_gpu);
        return false;
    }
    if (!load_draft_gguf(*cfg_.draft_path, draft_backend_, dw_, nullptr)) {
        std::fprintf(stderr, "[gemma4] draft load failed: %s\n", luce_last_error());
        ggml_backend_free(draft_backend_);
        draft_backend_ = nullptr;
        return false;
    }

    dw_.mask_token_id = 4;
    const int draft_hidden = (int)dw_.fc->ne[1];
    const int fc_in = (int)dw_.fc->ne[0];
    const int n_capture = fc_in / w_.n_embd;

    if (draft_hidden != dw_.n_embd) {
        std::printf("[gemma4] draft: overriding n_embd %d -> %d (from fc weight)\n",
                    dw_.n_embd, draft_hidden);
        dw_.n_embd = draft_hidden;
    }
    if (dw_.n_layer > 0 && dw_.layers[0].wq) {
        const int q_dim = (int)dw_.layers[0].wq->ne[1];
        const int inferred_n_head = q_dim / dw_.head_dim;
        if (inferred_n_head != dw_.n_head) {
            std::printf("[gemma4] draft: overriding n_head %d -> %d\n",
                        dw_.n_head, inferred_n_head);
            dw_.n_head = inferred_n_head;
        }
    }
    if (dw_.n_layer > 0 && dw_.layers[0].w_gate) {
        const int inferred_ff = (int)dw_.layers[0].w_gate->ne[1];
        if (inferred_ff != dw_.n_ff) {
            std::printf("[gemma4] draft: overriding n_ff %d -> %d\n",
                        dw_.n_ff, inferred_ff);
            dw_.n_ff = inferred_ff;
        }
    }
    dw_.n_target_layers = n_capture;
    dw_.swa_window = 2048;
    for (int i = 0; i < dw_.n_layer - 1 && i < (int)dw_.layers.size(); i++) {
        dw_.layers[i].is_swa = true;
    }

    std::printf("[gemma4] draft loaded: fc_in=%d target_hidden=%d "
                "draft_hidden=%d n_capture_layers=%d swa=%d\n",
                fc_in, w_.n_embd, draft_hidden, n_capture, dw_.swa_window);

    constexpr int TARGET_FEAT_CAP = 4096;
    const int feat_cap = std::min(cfg_.device.max_ctx, TARGET_FEAT_CAP);
    if (!cache_.target_feat &&
        !create_gemma4_target_feat(backend_, cache_, n_capture, w_.n_embd, feat_cap)) {
        std::fprintf(stderr, "[gemma4] target_feat alloc failed\n");
        free_decode_draft();
        return false;
    }

    const int mirror_cap = std::min(cfg_.draft_ctx_max, feat_cap);
    if (!draft_feature_mirror_init(feature_mirror_, draft_backend_,
                                   draft_gpu, cfg_.device.gpu, mirror_cap,
                                   n_capture, w_.n_embd)) {
        std::fprintf(stderr, "[gemma4] feature mirror init failed\n");
        free_decode_draft();
        return false;
    }

    delete dflash_target_;
    dflash_target_ = new Gemma4DFlashTarget(w_, cache_, backend_);
        if (kvflash_active()) dflash_target_->set_kvflash_pager(&kvflash_pager_);
    draft_parked_ = false;
    std::printf("[gemma4] spec-decode ready: capture_layers=%d mirror_cap=%d\n",
                n_capture, mirror_cap);
    std::printf("[gemma4] capture_layer_ids:");
    for (int k = 0; k < (int)cache_.capture_layer_ids.size(); k++) {
        std::printf(" %d", cache_.capture_layer_ids[k]);
    }
    std::printf("\n");
    return true;
}

void Gemma4Backend::free_decode_draft() {
    delete dflash_target_;
    dflash_target_ = nullptr;
    draft_feature_mirror_free(feature_mirror_);
    free_gemma4_target_feat(cache_);
    if (dw_.ctx) {
        free_draft_weights(dw_);
    }
    if (draft_backend_) {
        ggml_backend_free(draft_backend_);
        draft_backend_ = nullptr;
    }
}

// ── Shutdown ───────────────────────────────────────────────────────────

void Gemma4Backend::shutdown() {
    live_slot_ = -1;
    std::vector<int32_t>().swap(live_kv_tokens_);
    live_kv_valid_ = false;
    for (int i = 0; i < PREFIX_SLOTS; ++i) snapshot_free(i);
    free_drafter();
    free_decode_draft();
    free_gemma4_cache(cache_);
    free_gemma4_weights(w_);
    free_snapshot_backend(snap_backend_, backend_);
    snap_backend_ = nullptr;
    if (backend_) { ggml_backend_free(backend_); backend_ = nullptr; }
    std::printf("[gemma4] shutdown\n"); std::fflush(stdout);
}

}  // namespace luce::common

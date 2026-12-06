// Concurrent slot engine for the paged Qwen3.5/3.6 backend
// (--max-concurrency N).
//
// All calls come from the HTTP scheduler thread, which is also the only
// caller of the pool, step graph, and device metadata uploads.

#include "qwen35_batch_engine.h"

#include "qwen35_backend.h"
#include "qwen35_roctx.h"
#include "graph_builders.h"
#include "attn_masks.h"
#include "prefill_helpers.h"
#include "common/blocking_row_pool.h"
#include "common/batching/chain_spec_shapes.h"
#include "common/dflash/dflash2_head.h"
#include "common/sampled_verify.h"
#include "common/sampler.h"
#include "internal.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace luce::common {

namespace {
std::vector<PagedKvTensor> qwen_paged_kv_planes(const TargetCache & cache,
                                               uint32_t block_size) {
    std::vector<PagedKvTensor> planes;
    for (const auto * tensors : {&cache.attn_k, &cache.attn_v}) {
        for (ggml_tensor * tensor : *tensors) {
            for (int64_t head = 0; head < tensor->ne[2]; ++head) {
                planes.push_back({tensor, static_cast<size_t>(head) * tensor->nb[2],
                                   block_size * tensor->nb[1]});
            }
        }
    }
    return planes;
}

// Sampled verify, the single-lane switch (on by default,
// LUCE_SAMPLED_VERIFY=0 off): sampled lanes join batched chain rounds,
// verified by the single-lane sampled walk.
bool sampled_verify_enabled() {
    static const bool enabled = luce::common::sampled_verify_switch(true);
    return enabled;
}
} // namespace

Qwen35BatchEngine::Qwen35BatchEngine(
        Qwen35Backend & backend, PagedKvPool & pool, int max_ctx,
        int64_t scratch_row, FixedChainConfig fixed_chain,
        int max_prefills,
        int mixed_prefill_tokens, int long_mixed_prefill_tokens,
        int long_prefill_threshold, int idle_prefill_tokens,
        int prefill_quantum, bool target_is_uma,
        int kvflash_tokens)
    : limits_cfg_{
          /*max_prefills=*/std::max(1, max_prefills),
          /*idle_prefill_chunk=*/kIdlePrefillChunk,
          /*mixed_prefill_chunk=*/512,
          /*idle_prefill_tokens=*/std::max(1, idle_prefill_tokens),
          /*mixed_prefill_tokens=*/std::max(1, mixed_prefill_tokens),
          /*long_mixed_prefill_tokens=*/std::max(1, long_mixed_prefill_tokens),
          /*long_prefill_threshold=*/std::max(1, long_prefill_threshold),
          /*prefill_quantum=*/std::max(1, prefill_quantum),
          /*mixed_prefill_time_share=*/0.5,
          /*time_share_prompt_tokens=*/2048,
      },
      pool_(pool),
      b_(backend), slots_(pool, max_ctx),
      offload_(slots_, pool, backend.target_backend_,
               qwen_paged_kv_planes(backend.cache_, pool.block_size())),
      target_is_uma_(target_is_uma),
      scratch_row_(scratch_row),
      fixed_chain_(fixed_chain) {
    const int n_slots = slots_.slot_count();
    if (n_slots > 1) {
        normalize_dense_step_limits(limits_cfg_, n_slots);
    }
    slot_draft_kv_.resize(static_cast<size_t>(n_slots));
    slot_feature_valid_from_.assign(static_cast<size_t>(n_slots), 0);
    seq_lens_.assign(static_cast<size_t>(n_slots), 0);
    restored_kv_checkpoint_.assign(static_cast<size_t>(n_slots), -1);
    restored_kv_tokens_.assign(static_cast<size_t>(n_slots), 0);
    restored_kv_generation_.assign(static_cast<size_t>(n_slots), 0);
    step_scratch_.prepare(n_slots);
    step_scratch_.prepare_growth(n_slots);
    chain_verify_history_scratch_.resize(static_cast<size_t>(n_slots));
    gpu_prefix_pins_.resize(static_cast<size_t>(Qwen35Backend::PREFIX_SLOTS));
    if (kvflash_tokens > 0) {
        slots_.set_max_resident_tokens(kvflash_tokens);
        KvSlotResidency::Config kcfg;
        kcfg.per_slot_tokens = kvflash_tokens;
        kcfg.chunk_tokens = KvFlashConfig{}.chunk_tokens;
        const char * pre_env = std::getenv("LUCE_KVFLASH_PREAMBLE_ROWS");
        int pre_reserve = b_.kvflash_preamble_reserve_;
        if ((!pre_env || !*pre_env) &&
            kvflash_preamble_gate(b_.w_.im_start_id, b_.w_.system_id).empty()) {
            const int def_res = kvflash_preamble_reserve_in_pool(
                kvflash_tokens, 4096, kcfg.chunk_tokens);
            if (def_res > pre_reserve) pre_reserve = def_res;
        }
        kcfg.preamble_reserve_tokens = pre_reserve;
        const char * rb_env = std::getenv("LUCE_KVFLASH_RECALL_BLOCKS");
        const bool rb_explicit_auto = (rb_env && std::string(rb_env) == "auto");
        const bool rb_unset = (!rb_env || !*rb_env);
        int recall_blocks = b_.kvflash_recall_blocks_;
        if ((rb_explicit_auto || (rb_unset && recall_blocks > 0)) &&
            (rb_explicit_auto || kvflash_tokens > 16384)) {
            const int avail_chunks = std::max(
                0, kvflash_tokens / kcfg.chunk_tokens - pre_reserve / kcfg.chunk_tokens - 1);
            recall_blocks = std::max(recall_blocks, std::max(6, avail_chunks / 30));
        }
        kcfg.recall_chunks = kKvFlashRecallUnit * recall_blocks;
        kcfg.tail_window_chunks = 4;
        // Hard host-RAM archive cap so high-concurrency cold KV archives
        // cannot OOM the box (especially alongside Mix Flash-Next experts).
        if (const char * hm_env = std::getenv("LUCE_KVFLASH_MAX_HOST_MB"); hm_env && *hm_env) {
            const long long mb = std::atoll(hm_env);
            if (mb > 0) kcfg.max_host_bytes = static_cast<size_t>(mb) << 20;
        } else if (const auto avail = available_kv_offload_memory(); avail && *avail > 0) {
            constexpr size_t kDefaultMaxHostArchiveBytes = static_cast<size_t>(64ULL << 30);
            kcfg.max_host_bytes = std::min<size_t>((*avail * 3) / 4, kDefaultMaxHostArchiveBytes);
        }
        // Keep a dedicated live-slot eviction reserve so cached prefix snapshots
        // can never exhaust max_host_bytes and starve active concurrent slots.
        if (kcfg.max_host_bytes > 0) {
            kcfg.snapshot_host_reserve_bytes =
                std::min<size_t>(kcfg.max_host_bytes / 4, static_cast<size_t>(4ULL << 30));
        }
        kvflash_ = std::make_unique<KvSlotResidency>(
            pool, backend.target_backend_,
            qwen_paged_kv_planes(backend.cache_, pool.block_size()), kcfg);
        kvflash_uploaded_epoch_.assign(static_cast<size_t>(n_slots), 0);
        kvflash_res_tokens_.assign(static_cast<size_t>(n_slots), 0);
        kvflash_slot_r_.assign(static_cast<size_t>(n_slots), -1);
        kvflash_recalled_.assign(static_cast<size_t>(n_slots), 0);
        kvflash_skip_drafter_.assign(static_cast<size_t>(n_slots), 0);
        kvflash_tr_slots_.resize(static_cast<size_t>(n_slots));
        if (b_.kvflash_prefill_reselect_ == 5) {
            if (const char * tr_env = std::getenv("LUCE_KVFLASH_THINK_REWIND"); tr_env && *tr_env) {
                kvflash_think_rewind_n_ = std::max(0, std::atoi(tr_env));
            }
        }
        // Only configure the device K2 archive when TF-Rewind GPU scoring is active.
        if (kvflash_think_rewind_n_ > 0) {
            kvflash_->configure_k2(
                static_cast<int>(backend.cache_.attn_k.size()),
                backend.w_.n_head_kv, backend.w_.n_embd_head_k);
        }
        kvflash_score_slots_.resize(static_cast<size_t>(n_slots));
        kvflash_prefix_snapshots_.resize(static_cast<size_t>(Qwen35Backend::PREFIX_SLOTS));
    }

    embed_rows_cap_ = dense_max_packed_embed_rows(limits_cfg_, n_slots);
    const size_t embed_bytes =
        embed_rows_cap_ * static_cast<size_t>(b_.w_.n_embd) * sizeof(float);
    if (embed_stage_.reserve(b_.target_backend_, embed_bytes)) {
        embed_rows_ = static_cast<float *>(embed_stage_.take(embed_bytes));
    } else {
        std::fprintf(stderr,
            "[parallel] no pinned memory for %zu MiB of input rows; "
            "using pageable memory\n", embed_bytes >> 20);
        embed_rows_pageable_.resize(embed_bytes / sizeof(float));
        embed_rows_ = embed_rows_pageable_.data();
    }

    fixed_chain_ready_ = fixed_chain_.enabled && fixed_chain_.width > 1 &&
        fixed_chain_.width <= 16 &&
        fixed_chain_.width == b_.dw_.block_size &&
        fixed_chain_.scratch_stride >= fixed_chain_.width &&
        b_.cache_.target_feat && b_.cache_.target_feat_cap > 0;
    if (fixed_chain_ready_) {
        {
            const char * env = std::getenv("LUCE_ADAPTIVE_SPEC_WIDTH");
            adaptive_chain_width_ = !(env && env[0] == '0' && env[1] == '\0');
        }
        chain_width_choices_ =
            DenseSpecBatchPolicy::normalize_verify_widths(
                fixed_chain_.width, {2, 3, 4, 6, 8});
        {
            const char * env = std::getenv("LUCE_BATCHED_DRAFT_WIDTH");
            const int want = env ? std::atoi(env) : 8;
            const int resolved = DenseSpecBatchPolicy::resolve_batched_draft_cap(
                n_slots, fixed_chain_.width, want, chain_width_choices_);
            if (resolved > 0) {
                batched_draft_width_ = resolved;
                std::fprintf(stderr,
                    "[parallel] batched rounds draft the verify width, at most "
                    "%d (one lane: %d)\n",
                    resolved, fixed_chain_.width);
            } else if (env && want != 0 && n_slots > 1) {
                // only the verify widths below the block have graphs
                std::fprintf(stderr,
                    "[parallel] LUCE_BATCHED_DRAFT_WIDTH=%s ignored: use 0 or a "
                    "verify width below the block (",
                    env);
                for (int width : chain_width_choices_) {
                    if (width < fixed_chain_.width) std::fprintf(stderr, " %d", width);
                }
                std::fprintf(stderr, " ); batched rounds draft block %d\n",
                             fixed_chain_.width);
            }
        }
        if (adaptive_chain_width_) {
            std::fprintf(stderr,
                "[parallel] adaptive DFlash2 verify width: widths");
            for (int width : chain_width_choices_) {
                std::fprintf(stderr, " %d", width);
            }
            std::fprintf(stderr, " (per batch bucket, acceptance x cost)\n");
        }

        if (!init_slot_feature_mirrors()) {
            fixed_chain_ready_ = false;
        }
    }

    if (fixed_chain_ready_ && n_slots <= 10 && fixed_chain_.width == 8) {
        bool draft_states_ready = true;
        for (int slot = 0; slot < n_slots; ++slot) {
            draft_states_ready =
                ensure_slot_draft_kv(slot) && draft_states_ready;
        }
        int max_dummies = 0;
        for (int k = 1; k <= n_slots; ++k) {
            max_dummies = std::max(
                max_dummies, chain_draft_bucket_width(k) - k);
        }
        for (int d = 0; draft_states_ready && d < max_dummies; ++d) {
            auto dummy = std::make_unique<DraftKvState>();
            if (draft_kv_init_batched(
                    *dummy, b_.dw_, b_.draft_backend_, /*cap=*/1)) {
                dummy_draft_kv_.push_back(std::move(dummy));
            } else {
                draft_kv_free(*dummy);
                draft_states_ready = false;
            }
        }

        if (draft_states_ready) {
            std::fprintf(stderr,
                "[parallel-chain] preallocated C=%d/W8 draft states "
                "(%d cap=1 dummies)\n",
                n_slots, max_dummies);
        } else {
            std::fprintf(stderr,
                "[parallel-chain] C=%d/W8 draft-state preallocation incomplete; "
                "falling back to lazy setup\n",
                n_slots);
        }
    }

    // Start the async Mode 5 scorer thread last so no constructor exception
    // can unwind over a joinable std::thread.
    if (kvflash_) {
        kvflash_start_scorer_thread();
        std::fprintf(stderr,
            "[parallel-kvflash] enabled: per_slot=%d tok (%d chunks), "
            "preamble_reserve=%d tok, recall=%d chunks, host_cap=%.1f GiB "
            "(mode=%d, tr=%d, unit=%d, async_hip=%s)\n",
            kvflash_tokens, kvflash_->budget_chunks(),
            kvflash_->config().preamble_reserve_tokens,
            kvflash_->config().recall_chunks,
            kvflash_->config().max_host_bytes / 1073741824.0,
            b_.kvflash_prefill_reselect_, kvflash_think_rewind_n_,
            b_.kvflash_select_unit_,
            kvflash_async_enabled_ ? "on" : "off");
    }
}

bool Qwen35BatchEngine::init_slot_feature_mirrors() {
    free_slot_feature_mirrors();
    const int n_slots = slots_.slot_count();
    if (!b_.cache_.target_feat || b_.cache_.target_feat_cap <= 0) return false;
    ggml_init_params params{};
    params.mem_size = ggml_tensor_overhead() *
        static_cast<size_t>(n_slots + 1);
    params.no_alloc = true;
    feature_view_ctx_ = ggml_init(params);
    if (!feature_view_ctx_) return false;

    const int cap = b_.cache_.target_feat_cap;
    const int64_t feature_width =
        static_cast<int64_t>(b_.w_.n_capture_layers) * b_.w_.n_embd;
    slot_feature_mirrors_.resize(static_cast<size_t>(n_slots));
    for (int slot = 0; slot < n_slots; ++slot) {
        DraftFeatureMirror & mirror =
            slot_feature_mirrors_[static_cast<size_t>(slot)];
        mirror.target_feat = ggml_view_2d(
            feature_view_ctx_, b_.cache_.target_feat, feature_width, cap,
            b_.cache_.target_feat->nb[1],
            static_cast<size_t>(slot) * static_cast<size_t>(cap) *
                b_.cache_.target_feat->nb[1]);
        mirror.device = b_.cfg_.draft_gpu;
        mirror.target_device = b_.cfg_.device.gpu;
        mirror.cap = cap;
        mirror.n_target_layers = b_.w_.n_capture_layers;
        mirror.hidden_size = b_.w_.n_embd;
        mirror.storage_type = b_.cache_.target_feat->type;
    }
    return true;
}

void Qwen35BatchEngine::free_slot_feature_mirrors() {
    for (DraftFeatureMirror & mirror : slot_feature_mirrors_) {
        draft_feature_mirror_free(mirror);
    }
    slot_feature_mirrors_.clear();
    if (feature_view_ctx_) {
        ggml_free(feature_view_ctx_);
        feature_view_ctx_ = nullptr;
    }
}

bool Qwen35BatchEngine::release_device_state(std::string & error) {
    for (int s = 0; s < slots_.slot_count(); ++s) {
        if (slots_.is_active(s)) {
            error = "qwen35: cannot release device state while concurrent slots are active";
            return false;
        }
    }
    kvflash_stop_scorer_thread();
    for (ThinkRewindSlot & tr : kvflash_tr_slots_) tr.clear();
    std::fill(restored_kv_checkpoint_.begin(), restored_kv_checkpoint_.end(), -1);
    std::fill(restored_kv_tokens_.begin(), restored_kv_tokens_.end(), 0);
    std::fill(restored_kv_generation_.begin(), restored_kv_generation_.end(), 0);
    std::fill(slot_feature_valid_from_.begin(), slot_feature_valid_from_.end(), 0);
    if (b_.target_backend_) ggml_backend_synchronize(b_.target_backend_);
    if (b_.draft_backend_ && b_.draft_backend_ != b_.target_backend_) {
        ggml_backend_synchronize(b_.draft_backend_);
    }
    unpin_all_gpu_prefixes();
    release_target_graphs();
    release_draft_graphs();
    for (std::unique_ptr<DraftKvState> & st : slot_draft_kv_) {
        if (st) {
            draft_kv_free(*st);
            st.reset();
        }
    }
    for (std::unique_ptr<DraftKvState> & st : dummy_draft_kv_) {
        if (st) draft_kv_free(*st);
    }
    dummy_draft_kv_.clear();
    free_slot_feature_mirrors();
    offload_.detach_tensors();
    if (kvflash_) kvflash_->detach_tensors();
    return true;
}

bool Qwen35BatchEngine::reinstate_device_state(std::string & error) {
    auto planes = qwen_paged_kv_planes(b_.cache_, pool_.block_size());
    offload_.rebind_tensors(b_.target_backend_, planes);
    if (kvflash_) {
        kvflash_->rebind_tensors(b_.target_backend_, std::move(planes));
        std::fill(kvflash_uploaded_epoch_.begin(), kvflash_uploaded_epoch_.end(), 0);
        std::fill(kvflash_res_tokens_.begin(), kvflash_res_tokens_.end(), 0);
        std::fill(kvflash_slot_r_.begin(), kvflash_slot_r_.end(), -1);
        std::fill(kvflash_recalled_.begin(), kvflash_recalled_.end(), 0);
        std::fill(kvflash_skip_drafter_.begin(), kvflash_skip_drafter_.end(), 0);
        kvflash_start_scorer_thread();
    }
    if (fixed_chain_ready_ && !init_slot_feature_mirrors()) {
        error = "qwen35: failed to rebuild slot feature mirrors on reinstate";
        return false;
    }
    return true;
}

Qwen35BatchEngine::~Qwen35BatchEngine() {
    kvflash_stop_scorer_thread();
    for (ThinkRewindSlot & tr : kvflash_tr_slots_) {
        tr.clear();
    }
    if (b_.target_backend_) {
        ggml_backend_synchronize(b_.target_backend_);
    }
    unpin_all_gpu_prefixes();
    release_target_graphs();
    release_draft_graphs();
    for (std::unique_ptr<DraftKvState> & st : slot_draft_kv_) {
        if (st) draft_kv_free(*st);
    }
    for (std::unique_ptr<DraftKvState> & st : dummy_draft_kv_) {
        if (st) draft_kv_free(*st);
    }
    free_slot_feature_mirrors();
}

void Qwen35BatchEngine::release_target_graphs() {
    paged_tree_sg_cache_.release_all();
    target_step_sg_cache_.release_all();
    dflash2_selector_cache_.release();
}

void Qwen35BatchEngine::release_draft_graphs() {
    dflash2_selector_cache_.release();
    batch_draft_graph_cache_.release_all();
    for (std::unique_ptr<DraftKvState> & state : dummy_draft_kv_) {
        if (state) draft_kv_free(*state);
    }
    dummy_draft_kv_.clear();
    for (std::unique_ptr<DraftKvState> & state : slot_draft_kv_) {
        if (state) {
            draft_kv_free(*state);
            state.reset();
        }
    }
}

int Qwen35BatchEngine::chain_draft_width(
        const std::vector<uint8_t> & selected) const {
    return DenseSpecBatchPolicy::draft_width(
        selected, fixed_chain_.width, batched_draft_width_);
}

void Qwen35BatchEngine::reset_slot_draft_kv(int slot) {
    if (slot >= 0 && slot < static_cast<int>(slot_draft_kv_.size()) &&
        slot_draft_kv_[static_cast<size_t>(slot)]) {
        draft_kv_reset(*slot_draft_kv_[static_cast<size_t>(slot)]);
    }
}

DraftFeatureMirror * Qwen35BatchEngine::slot_feature_mirror(int slot) {
    if (!fixed_chain_ready_ || slot < 0 ||
        slot >= static_cast<int>(slot_feature_mirrors_.size())) {
        return nullptr;
    }
    return &slot_feature_mirrors_[static_cast<size_t>(slot)];
}

DraftKvState * Qwen35BatchEngine::ensure_slot_draft_kv(int slot) {
    DraftFeatureMirror * mirror = slot_feature_mirror(slot);
    const DraftWeights & dw = b_.dw_;
    if (!mirror || slot < 0 ||
        slot >= static_cast<int>(slot_draft_kv_.size())) {
        return nullptr;
    }
    std::unique_ptr<DraftKvState> & state =
        slot_draft_kv_[static_cast<size_t>(slot)];
    if (state && state->mem_buf &&
        state->built_for == static_cast<const void *>(&dw)) {
        return state.get();
    }
    if (state) draft_kv_free(*state);
    state = std::make_unique<DraftKvState>();
    const int cap = dflash_draft_context_cap(
        mirror->cap, b_.cfg_.draft_ctx_max);
    if (!draft_kv_init_batched(
            *state, dw, b_.draft_backend_, cap)) {
        draft_kv_free(*state);
        state.reset();
        return nullptr;
    }
    return state.get();
}

StepGraph * Qwen35BatchEngine::acquire_paged_tree_graph(
        int tree_width, int tree_bucket, int max_prefix,
        int ar_count, int top_n, bool & rebuilt) {
    rebuilt = false;
    const TargetCache & cache = b_.cache_;
    if (!cache.paged_block_table || cache.paged_block_table->ne[0] <= 0) {
        return nullptr;
    }
    const int64_t table_capacity =
        cache.paged_block_table->ne[0] * PAGED_BLOCK_SIZE;
    const int64_t logical_capacity =
        std::min<int64_t>(cache.max_ctx, table_capacity);
    if (logical_capacity < 1 || logical_capacity > INT32_MAX) {
        return nullptr;
    }
    const int64_t requested = std::min<int64_t>(
        std::max<int64_t>(1, max_prefix), logical_capacity);
    const int paged_launch_kv_len = static_cast<int>(
        std::min<int64_t>(((requested + 255) / 256) * 256,
                          logical_capacity));
    const TargetPagedTreeGraphKey key{
        &b_.w_, &b_.cache_, b_.target_backend_,
        tree_width, tree_bucket, paged_launch_kv_len,
        fixed_chain_.scratch_base, fixed_chain_.scratch_stride,
        ar_count, top_n,
    };
    auto try_acquire = [&]() {
        return paged_tree_sg_cache_.acquire_or_build(
            key, b_.target_backend_,
            [&](StepGraph & sg) {
                return build_target_step_paged_tree(
                    sg, b_.w_, b_.cache_, b_.target_backend_,
                    tree_width, tree_bucket, paged_launch_kv_len,
                    fixed_chain_.scratch_base, fixed_chain_.scratch_stride,
                    b_.cfg_.kq_stride_pad, ar_count, top_n);
            },
            &rebuilt);
    };
    StepGraph * sg = try_acquire();
    if (!sg) {
        // Reclaim cold DFlash2 selector, draft, and packed-step caches before
        // failing a target-side graph allocation under VRAM pressure.
        dflash2_selector_cache_.release();
        batch_draft_graph_cache_.release_all();
        target_step_sg_cache_.release_all();
        sg = try_acquire();
    }
    return sg;
}

bool Qwen35BatchEngine::chain_spec_input_capable(
        const StepInput & input, int width) const {
    if (!fixed_chain_ready_ || !input.allow_speculation ||
        input.slot < 0 || input.slot >= slots_.slot_count()) {
        return false;
    }
    const Qwen35Slot & slot = slots_.slot(input.slot);
    const int eff_width = width > 0 ? width : fixed_chain_.width;
    if (!slot.decoding() ||
        !chain_sampler_spec_capable(slot.sampler, sampled_verify_enabled()) ||
        slot.cur_pos < 1 ||
        slot.cur_pos <= slot_feature_valid_from_[static_cast<size_t>(input.slot)] ||
        slot.cur_pos + eff_width > slots_.max_context()) {
        return false;
    }
    // Under KVFlash, keep speculative verification strictly inside the current
    // resident set: when verifying eff_width tokens would cross a chunk boundary
    // requiring eviction, let this single step run AR so eviction happens before
    // the target forward (exact parity with AR residency).
    if (kvflash_ && kvflash_->would_evict(input.slot, slot.cur_pos, eff_width)) {
        return false;
    }
    return true;
}

void
Qwen35BatchEngine::select_chain_lanes(
        const StepPlan & plan, std::vector<uint8_t> & selected) const {
    selected.assign(plan.decode.size(), 0);
    if (!plan.prefills.empty()) return;
    // Two or more lanes draft at most the batched block, so near the context
    // limit a lane qualifies when that shorter block fits; a lane alone
    // drafts the configured block and needs room for all of it.
    if (batched_draft_width_ > 0) {
        size_t lanes = 0;
        for (size_t i = 0; i < plan.decode.size(); ++i) {
            selected[i] = chain_spec_input_capable(
                plan.decode[i], batched_draft_width_) ? 1 : 0;
            lanes += selected[i];
        }
        if (lanes >= 2) return;
    }
    for (size_t i = 0; i < plan.decode.size(); ++i) {
        selected[i] = chain_spec_input_capable(plan.decode[i]) ? 1 : 0;
    }
}

bool Qwen35BatchEngine::prepare_chain_drafts(
        const std::vector<StepInput> & inputs,
        const std::vector<uint8_t> & selected,
        PreparedChainRound & round) {
    if (selected.size() != inputs.size() || !fixed_chain_ready_ ||
        fixed_chain_.width <= 1 || fixed_chain_.width != b_.dw_.block_size) {
        return false;
    }
    if (round.drafts.size() < inputs.size()) {
        round.drafts.resize(inputs.size());
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
        round.drafts[i].tokens.clear();
    }
    // The round's width comes from the controller of the verify graph bucket
    // its lanes fill. Two or more lanes draft exactly that width (at most
    // batched_draft_width_) on the unified per-slot DraftKvState using leading
    // views; one lane drafts the configured block and verifies its prefix.
    const int max_width = chain_draft_width(selected);
    const int lane_count = static_cast<int>(
        std::count(selected.begin(), selected.end(), uint8_t{1}));
    round.width = choose_chain_width(
        chain_decode_bucket_width(lane_count), max_width);
    const bool batched = max_width != fixed_chain_.width;
    const int draft_width = batched ? round.width : max_width;
    // Active append width: always covers max accepted tokens from any single-lane
    // or batched round (fixed_chain_.width + 2) so 1<->N transitions never stall
    // on draft_kv_bulk_append, while keeping batched appends compact.
    const int active_a_step = batched
        ? std::min(2 * fixed_chain_.width + 2,
                   std::max(fixed_chain_.width + 2, 2 * draft_width + 2))
        : 0;
    const DraftWeights & dw = b_.dw_;
    std::vector<std::unique_ptr<DraftKvState>> & dummies = dummy_draft_kv_;

    draft_lanes_scratch_.clear();
    if (draft_lanes_scratch_.capacity() < inputs.size()) {
        draft_lanes_scratch_.reserve(inputs.size());
    }
    const int hidden = b_.w_.n_embd;

    // Cache the constant mask-token embedding once so each lane only embeds
    // its single root token.
    if (mask_embed_.size() != static_cast<size_t>(hidden) ||
        mask_embed_token_id_ != b_.w_.mask_token_id) {
        mask_embed_.resize(static_cast<size_t>(hidden));
        const int32_t mask_id = b_.w_.mask_token_id;
        if (!b_.w_.embedder.embed(&mask_id, 1, mask_embed_.data())) {
            mask_embed_.clear();
            return false;
        }
        mask_embed_token_id_ = mask_id;
    }

    auto reset_lanes = [&]() {
        if (b_.draft_backend_) {
            ggml_backend_synchronize(b_.draft_backend_);
        }
        for (const ChainDraftLane & lane : draft_lanes_scratch_) {
            if (lane.state) draft_kv_reset(*lane.state);
        }
        for (const std::unique_ptr<DraftKvState> & state : dummies) {
            if (state) draft_kv_reset(*state);
        }
    };

    for (size_t i = 0; i < inputs.size(); ++i) {
        if (!selected[i]) continue;
        const StepInput & input = inputs[i];
        if (!chain_spec_input_capable(input, draft_width)) {
            reset_lanes();
            return false;
        }
        DraftKvState * state = ensure_slot_draft_kv(input.slot);
        DraftFeatureMirror * mirror = slot_feature_mirror(input.slot);
        if (!state || !mirror) {
            if (state) draft_kv_reset(*state);
            reset_lanes();
            return false;
        }
        draft_lanes_scratch_.push_back({i, input.slot, input.token, state, mirror});
    }
    if (draft_lanes_scratch_.empty()) return true;

    const int bucket = chain_draft_bucket_width(
        static_cast<int>(draft_lanes_scratch_.size()));
    const int dummy_count = bucket - static_cast<int>(draft_lanes_scratch_.size());
    while (static_cast<int>(dummies.size()) < dummy_count) {
        auto dummy = std::make_unique<DraftKvState>();
        if (!draft_kv_init_batched(
                *dummy, dw, b_.draft_backend_, /*cap=*/1)) {
            draft_kv_free(*dummy);
            reset_lanes();
            return false;
        }
        dummies.push_back(std::move(dummy));
    }

    // Reserve one PinnedStage slice pool covering all bucket lanes' append
    // metadata, masks, and input embeddings so uploads issue asynchronously.
    const DraftKvState & ref_state = *draft_lanes_scratch_.front().state;
    const size_t per_lane_embed_bytes =
        sizeof(float) * static_cast<size_t>(hidden) * static_cast<size_t>(draft_width);
    const size_t per_lane_mask_bytes =
        sizeof(uint16_t) * static_cast<size_t>(ref_state.kv_total) *
        static_cast<size_t>(draft_width);
    const size_t per_lane_meta =
        per_lane_embed_bytes + 2 * per_lane_mask_bytes +
        sizeof(int32_t) * static_cast<size_t>(2 * ref_state.a_step + draft_width) + 512;
    draft_io_stage_.reserve(
        b_.draft_backend_, per_lane_meta * static_cast<size_t>(bucket));
    draft_io_stage_.reset();

    auto upload_lane_embed = [&](DraftKvState * state, int32_t root_token) -> bool {
        float * pinned = static_cast<float *>(draft_io_stage_.take(per_lane_embed_bytes));
        float * dst = pinned;
        if (!dst) {
            draft_embed_fallback_scratch_.resize(
                static_cast<size_t>(hidden) * static_cast<size_t>(draft_width));
            dst = draft_embed_fallback_scratch_.data();
        }
        if (!b_.w_.embedder.embed(&root_token, 1, dst)) return false;
        const size_t row_bytes = sizeof(float) * static_cast<size_t>(hidden);
        for (int r = 1; r < draft_width; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * static_cast<size_t>(hidden),
                        mask_embed_.data(), row_bytes);
        }
        if (pinned) {
            ggml_backend_tensor_set_async(
                b_.draft_backend_, state->inp_embed, pinned, 0, per_lane_embed_bytes);
        } else {
            ggml_backend_tensor_set(
                state->inp_embed, dst, 0, per_lane_embed_bytes);
        }
        return true;
    };

    for (const ChainDraftLane & lane : draft_lanes_scratch_) {
        if (!draft_kv_begin_step(
                *lane.state, dw, b_.draft_backend_, *lane.mirror,
                slots_.slot(lane.slot).cur_pos, draft_width, active_a_step,
                /*defer_sync=*/true, &draft_io_stage_) ||
            !upload_lane_embed(lane.state, lane.root)) {
            reset_lanes();
            return false;
        }
    }

    draft_batch_states_scratch_.clear();
    draft_real_roots_scratch_.clear();
    if (draft_batch_states_scratch_.capacity() < static_cast<size_t>(bucket)) {
        draft_batch_states_scratch_.reserve(static_cast<size_t>(bucket));
    }
    if (draft_real_roots_scratch_.capacity() < draft_lanes_scratch_.size()) {
        draft_real_roots_scratch_.reserve(draft_lanes_scratch_.size());
    }
    for (const ChainDraftLane & lane : draft_lanes_scratch_) {
        draft_batch_states_scratch_.push_back(lane.state);
        draft_real_roots_scratch_.push_back(lane.root);
    }

    for (int i = 0; i < dummy_count; ++i) {
        DraftKvState * dummy = dummies[static_cast<size_t>(i)].get();
        if (!draft_kv_begin_step(
                *dummy, dw, b_.draft_backend_, *draft_lanes_scratch_.front().mirror, 1,
                draft_width, active_a_step, /*defer_sync=*/true,
                &draft_io_stage_) ||
            !upload_lane_embed(dummy, draft_lanes_scratch_.front().root)) {
            reset_lanes();
            return false;
        }
        draft_batch_states_scratch_.push_back(dummy);
    }

    // One copy-stream sync after queuing feature copies for every lane.
    if (!sync_feature_ring_copy_stream(draft_lanes_scratch_.front().mirror->device)) {
        reset_lanes();
        return false;
    }

    DraftKvBatchGraph * draft_graph = batch_draft_graph_cache_.acquire_and_compute(
        dw, b_.draft_backend_, draft_batch_states_scratch_,
        draft_width, active_a_step);
    if (!draft_graph) {
        // Under VRAM pressure, reclaim target/selector caches and retry once.
        dflash2_selector_cache_.release();
        paged_tree_sg_cache_.release_all();
        target_step_sg_cache_.release_all();
        draft_graph = batch_draft_graph_cache_.acquire_and_compute(
            dw, b_.draft_backend_, draft_batch_states_scratch_,
            draft_width, active_a_step);
    }
    if (!draft_graph || draft_graph->hidden_by_lane.size() < draft_lanes_scratch_.size()) {
        reset_lanes();
        return false;
    }

    // Only pass the real lanes (skip dummy padding lanes) and keep their
    // hidden tensors on-device straight into the lm_head + selector graphs.
    draft_real_hidden_scratch_.assign(
        draft_graph->hidden_by_lane.begin(),
        draft_graph->hidden_by_lane.begin() +
            static_cast<std::ptrdiff_t>(draft_lanes_scratch_.size()));
    if (!dflash2_select_chains_batched_device(
            dflash2_selector_cache_, dw, b_.draft_backend_, b_.w_.output,
            draft_real_hidden_scratch_, draft_width,
            draft_real_roots_scratch_, draft_proposals_scratch_) ||
        draft_proposals_scratch_.size() != draft_lanes_scratch_.size()) {
        reset_lanes();
        return false;
    }

    for (size_t lane_index = 0; lane_index < draft_lanes_scratch_.size(); ++lane_index) {
        const ChainDraftLane & lane = draft_lanes_scratch_[lane_index];
        const std::vector<int32_t> & tokens = draft_proposals_scratch_[lane_index];
        if (tokens.size() != static_cast<size_t>(draft_width) ||
            tokens.front() != lane.root) {
            reset_lanes();
            return false;
        }
        PreparedChainDraft & prepared = round.drafts[lane.input_index];
        prepared.tokens.assign(tokens.begin(), tokens.end());
    }
    return true;
}

bool Qwen35BatchEngine::token_is_eos(int32_t token) const {
    return b_.token_is_eos(token);
}

BatchEngine::AdmitResult Qwen35BatchEngine::admit(
        uint64_t request_id,
        const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler) {
    return admit_cold(request_id, prompt, sampler, /*skip_mode5_drafter=*/false);
}

BatchEngine::AdmitResult Qwen35BatchEngine::admit_cold(
        uint64_t request_id,
        const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler,
        bool skip_mode5_drafter) {
    AdmitResult result = slots_.admit(request_id, prompt, sampler);
    while (short_of_blocks(result) && evict_one_gpu_prefix()) {
        result = slots_.admit(request_id, prompt, sampler);
    }
    if (result.status == AdmitResult::Status::admitted) {
        if (result.slot >= 0 && (size_t)result.slot < restored_kv_checkpoint_.size()) {
            restored_kv_checkpoint_[(size_t)result.slot] = -1;
            restored_kv_tokens_[(size_t)result.slot] = 0;
            restored_kv_generation_[(size_t)result.slot] = 0;
            slot_feature_valid_from_[(size_t)result.slot] = 0;
        }
        clear_slot_images(result.slot);
        reset_recurrent_slot(b_.cache_, result.slot);
        reset_slot_draft_kv(result.slot);
        kvflash_init_slot(result.slot, prompt, nullptr, 0, 0, skip_mode5_drafter);
    }
    return result;
}

bool Qwen35BatchEngine::supports_images() const {
    return b_.supports_images();
}

BatchEngine::AdmitResult Qwen35BatchEngine::admit_images(
        uint64_t request_id,
        const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler,
        const ImagePromptHandle & images,
        const PrefixStorePlan * prefix) {
    AdmitResult refused;
    refused.status = AdmitResult::Status::failed;
    const auto * payload = dynamic_cast<const Qwen35ImagePrompt *>(images.get());
    if (!payload || payload->owner != &b_ || !payload->matches(prompt)) {
        refused.error = "image binding does not match this prompt";
        return refused;
    }
    // Claim the slot first: a busy pool defers the request and retries it,
    // and encoding before that would rerun the tower on every retry. The
    // tower runs on this (the scheduler) thread, so no step sees the slot
    // before its images are in place.
    const int first_img = payload->first_image_begin();
    const bool use_prefix = prefix && first_img > 0 &&
        (prefix->restore.valid() || prefix->capture.valid()) &&
        (!prefix->restore.valid() || prefix->restore.tokens <= first_img) &&
        (!prefix->capture.valid() || prefix->capture.checkpoint.tokens <= first_img);
    AdmitResult result = use_prefix
        ? admit_with_prefix(request_id, prompt, sampler, *prefix)
        : admit(request_id, prompt, sampler);
    if (result.status != AdmitResult::Status::admitted) return result;
    Qwen35ImageRows rows;
    std::string error = "image encoding failed";
    if (!b_.encode_images(*payload, rows, error)) {
        retire(result.slot);
        refused.error = error;
        return refused;
    }
    if (slot_images_.size() < static_cast<size_t>(slots_.slot_count())) {
        slot_images_.resize(static_cast<size_t>(slots_.slot_count()));
    }
    SlotImages & state = slot_images_[static_cast<size_t>(result.slot)];
    state.payload = images;
    state.rows = std::move(rows);
    state.rows.prompt = payload;
    state.rope_delta = payload->positions.next - static_cast<int>(prompt.size());
    return result;
}

size_t Qwen35BatchEngine::estimate_prefix_store_bytes(int tokens) const {
    if (kvflash_ && tokens > 0) {
        // Mode 5 recall runs against the full prompt end (not the earlier
        // checkpoint cut passed here), so any cut on a KVFlash-enabled engine
        // may require a sparse archive; reserve the upper bound of sparse and
        // dense captures so UMA never under-reserves.
        const int ct = std::max(1, kvflash_->chunk_tokens());
        const size_t n_chunks = (size_t)((tokens + ct - 1) / ct);
        const size_t sparse_est =
            estimate_paged_target_cache_state_bytes(b_.cache_) +
            n_chunks * kvflash_->chunk_host_bytes();
        const size_t dense_est =
            estimate_paged_target_cache_snapshot_bytes(b_.cache_, tokens);
        return std::max(sparse_est, dense_est);
    }
    if (target_is_uma_) {
        const int tail = std::max(1, std::min(tokens, (int)pool_.block_size()));
        return estimate_paged_target_cache_snapshot_bytes(b_.cache_, tail);
    }
    return estimate_paged_target_cache_snapshot_bytes(b_.cache_, tokens);
}

int Qwen35BatchEngine::checkpoint_index(PrefixStoreRef checkpoint) const {
    if (!checkpoint.valid() ||
        checkpoint.id > (uint64_t)Qwen35Backend::PREFIX_SLOTS) return -1;
    return (int)checkpoint.id - 1;
}

void Qwen35BatchEngine::unpin_gpu_prefix(int index) {
    if (index < 0 || static_cast<size_t>(index) >= gpu_prefix_pins_.size()) return;
    GpuPinnedPrefix & pin = gpu_prefix_pins_[static_cast<size_t>(index)];
    if (!pin.blocks.empty()) {
        pool_.unpin_prefix_blocks(pin.blocks);
        pin.blocks.clear();
    }
    pin.tokens = 0;
    pin.last_use = 0;
}

const Qwen35BatchEngine::GpuPinnedPrefix * Qwen35BatchEngine::live_gpu_prefix(int index) {
    if (index < 0 || static_cast<size_t>(index) >= gpu_prefix_pins_.size()) return nullptr;
    const GpuPinnedPrefix & pin = gpu_prefix_pins_[static_cast<size_t>(index)];
    if (pin.blocks.empty()) return nullptr;
    if (pin.snapshot_generation != b_.prefix_snapshots_[index].generation) {
        unpin_gpu_prefix(index);
        return nullptr;
    }
    return &pin;
}

// Pin the full blocks of `slot`'s first `tokens` positions for checkpoint
// `index`, whose payload holds those same positions now.
bool Qwen35BatchEngine::pin_gpu_prefix(int index, int slot, int tokens) {
    if (index < 0 || static_cast<size_t>(index) >= gpu_prefix_pins_.size()) return false;
    unpin_gpu_prefix(index);
    const uint32_t full_blocks = static_cast<uint32_t>(tokens) / pool_.block_size();
    if (full_blocks == 0) return false;
    GpuPinnedPrefix & pin = gpu_prefix_pins_[static_cast<size_t>(index)];
    if (pool_.pin_prefix_blocks(slots_.slot(slot).handle, full_blocks,
                                pin.blocks) != PagedKvStatus::Ok) {
        return false;
    }
    pin.tokens = tokens;
    pin.last_use = ++gpu_prefix_clock_;
    pin.snapshot_generation = b_.prefix_snapshots_[index].generation;
    return true;
}

void Qwen35BatchEngine::unpin_all_gpu_prefixes() {
    for (size_t i = 0; i < gpu_prefix_pins_.size(); ++i) {
        unpin_gpu_prefix(static_cast<int>(i));
    }
}

bool Qwen35BatchEngine::evict_one_gpu_prefix(int skip_index) {
    if (pool_.pinned_only_block_count() == 0) return false;
    int victim = -1;
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    int shared_victim = -1;
    uint64_t oldest_shared = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < gpu_prefix_pins_.size(); ++i) {
        if (static_cast<int>(i) == skip_index) continue;
        const GpuPinnedPrefix & pin = gpu_prefix_pins_[i];
        if (pin.blocks.empty()) continue;
        if (pool_.reclaimable_on_unpin(pin.blocks) > 0) {
            if (victim < 0 || pin.last_use < oldest) {
                oldest = pin.last_use;
                victim = static_cast<int>(i);
            }
        } else if (victim < 0 && pool_.pinned_only_in(pin.blocks) > 0) {
            // Fallback when multiple pins cover the exact same pinned-only
            // blocks (pin_refcount >= 2): peel the oldest one so a subsequent
            // eviction pass can free them. Pins whose blocks are all held by
            // live sequences report pinned_only_in == 0 and are skipped.
            if (shared_victim < 0 || pin.last_use < oldest_shared) {
                oldest_shared = pin.last_use;
                shared_victim = static_cast<int>(i);
            }
        }
    }
    const int chosen = victim >= 0 ? victim : shared_victim;
    if (chosen < 0) return false;
    unpin_gpu_prefix(chosen);
    return true;
}

bool Qwen35BatchEngine::short_of_blocks(const AdmitResult & result) const {
    if (result.status != AdmitResult::Status::busy) return false;
    bool free_slot = false;
    for (int i = 0; i < slots_.slot_count(); ++i) {
        if (!slots_.is_active(i)) free_slot = true;
        else if (slots_.slot(i).parked()) return false;
    }
    return free_slot;
}

void Qwen35BatchEngine::discard_prefix_store(PrefixStoreRef checkpoint) {
    const int index = checkpoint_index(checkpoint);
    if (index < 0) return;
    // Allow cleanup when prefix_snapshots_[index] was already detached by
    // disk eviction (ps.ctx == nullptr), while still protecting a live newer
    // checkpoint with a different token count from a stale discard.
    const PrefixSnapshot & ps = b_.prefix_snapshots_[index];
    if (ps.ctx && ps.cur_pos != checkpoint.tokens) {
        return;
    }
    if (index < (int)kvflash_prefix_snapshots_.size()) {
        kvflash_prefix_snapshots_[(size_t)index] = KvSlotResidency::Snapshot{};
    }
    unpin_gpu_prefix(index);
    for (size_t s = 0; s < restored_kv_checkpoint_.size(); ++s) {
        if (restored_kv_checkpoint_[s] == index) {
            restored_kv_checkpoint_[s] = -1;
            restored_kv_tokens_[s] = 0;
            restored_kv_generation_[s] = 0;
        }
    }
    if (ps.ctx && ps.cur_pos == checkpoint.tokens) {
        free_prefix_snapshot(b_.prefix_snapshots_[index]);
    }
}

size_t Qwen35BatchEngine::estimate_prefix_state_bytes(int tokens) const {
    return tokens > 0 ? estimate_paged_target_cache_state_bytes(b_.cache_) : 0;
}

bool Qwen35BatchEngine::drop_prefix_kv(PrefixStoreRef checkpoint) {
    const int index = checkpoint_index(checkpoint);
    if (index < 0 ||
        b_.prefix_snapshots_[index].layout != PrefixSnapshot::Layout::paged ||
        b_.prefix_snapshots_[index].cur_pos != checkpoint.tokens) {
        return false;
    }
    // Sparse KVFlash checkpoints beyond per_slot_tokens cannot restore as
    // state-only backups without their own chunk archive; return false so
    // trim_superseded frees the entry cleanly instead of retaining a dead backup.
    if (kvflash_ && checkpoint.tokens > kvflash_->config().per_slot_tokens) {
        return false;
    }
    if (index < (int)kvflash_prefix_snapshots_.size() &&
        kvflash_prefix_snapshots_[(size_t)index].valid()) {
        kvflash_prefix_snapshots_[(size_t)index] = KvSlotResidency::Snapshot{};
    }
    unpin_gpu_prefix(index);
    for (size_t s = 0; s < restored_kv_checkpoint_.size(); ++s) {
        if (restored_kv_checkpoint_[s] == index) {
            restored_kv_checkpoint_[s] = -1;
            restored_kv_tokens_[s] = 0;
            restored_kv_generation_[s] = 0;
        }
    }
    return drop_prefix_snapshot_kv(b_.prefix_snapshots_[index]);
}

bool Qwen35BatchEngine::kvflash_snapshot_matches(PrefixStoreRef checkpoint) const {
    const int ridx = checkpoint_index(checkpoint);
    if (ridx < 0 || ridx >= (int)kvflash_prefix_snapshots_.size()) return false;
    const auto & ksnap = kvflash_prefix_snapshots_[(size_t)ridx];
    const auto & psnap = b_.prefix_snapshots_[ridx];
    return ksnap.valid() && ksnap.tokens == checkpoint.tokens &&
           psnap.ctx && psnap.layout == PrefixSnapshot::Layout::paged &&
           psnap.cur_pos == checkpoint.tokens &&
           ksnap.generation == psnap.generation;
}

bool Qwen35BatchEngine::prefix_checkpoint_restorable(PrefixStoreRef checkpoint) const {
    if (!kvflash_ || !checkpoint.valid()) return true;
    if (checkpoint.tokens <= kvflash_->config().per_slot_tokens) return true;
    return kvflash_snapshot_matches(checkpoint);
}

bool Qwen35BatchEngine::arm_followup_capture(
        int slot, PrefixCaptureTicket ticket, int restored_tokens) {
    if (slot < 0 || slot >= slots_.slot_count() || !slots_.is_prefilling(slot)) return false;
    const Qwen35Slot & sequence = slots_.slot(slot);
    if (!ticket.valid() || checkpoint_index(ticket.checkpoint) < 0 ||
        ticket.checkpoint.tokens <= restored_tokens ||
        ticket.checkpoint.tokens <= sequence.cur_pos ||
        ticket.checkpoint.tokens > sequence.prompt_len) return false;
    slots_.slot(slot).pending_capture = ticket;
    return true;
}

BatchEngine::AdmitResult Qwen35BatchEngine::admit_with_prefix(
        uint64_t request_id,
        const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler,
        const PrefixStorePlan & plan) {
    const uint32_t block_sz = pool_.block_size();
    int restore_index = -1;
    int kv_index = -1;
    int pin_src_idx = -1;
    uint32_t pre_shared_blocks = 0;
    PrefixSnapshot * snap = nullptr;
    const PrefixSnapshot * kv_from = nullptr;

    bool kvf_snap_restore = false;
    bool kvf_skip_restore = false;
    if (kvflash_ && plan.restore.valid()) {
        kvf_snap_restore = kvflash_snapshot_matches(plan.restore);
        if (!kvf_snap_restore && plan.restore.tokens > kvflash_->config().per_slot_tokens) {
            kvf_skip_restore = true;
        }
    }
    if (plan.restore.valid() && !kvf_skip_restore) {
        restore_index = checkpoint_index(plan.restore);
        const bool metadata_valid =
            restore_index >= 0 &&
            plan.restore.tokens < (int)prompt.size();
        snap = metadata_valid ? &b_.prefix_snapshots_[restore_index] : nullptr;
        // The rows of a state-only checkpoint come from the deeper one the
        // plan names; a stale name fails the restore below.
        kv_index = checkpoint_index(plan.restore_kv);
        kv_from =
            kv_index >= 0 && kv_index != restore_index &&
            b_.prefix_snapshots_[kv_index].cur_pos == plan.restore_kv.tokens
                ? &b_.prefix_snapshots_[kv_index] : nullptr;

        if (!kvf_snap_restore && snap && snap->ctx &&
            snap->layout == PrefixSnapshot::Layout::paged &&
            snap->cur_pos == plan.restore.tokens) {
            const uint32_t full_blocks =
                static_cast<uint32_t>(plan.restore.tokens) / block_sz;
            if (full_blocks > 0) {
                const GpuPinnedPrefix * p = live_gpu_prefix(restore_index);
                if (p && p->tokens == plan.restore.tokens &&
                    p->blocks.size() >= full_blocks) {
                    pin_src_idx = restore_index;
                    pre_shared_blocks = full_blocks;
                }
                p = kv_from ? live_gpu_prefix(kv_index) : nullptr;
                if (pin_src_idx < 0 && p &&
                    p->tokens >= plan.restore.tokens &&
                    p->blocks.size() >= full_blocks) {
                    pin_src_idx = kv_index;
                    pre_shared_blocks = full_blocks;
                }
            }
        }
    }

    AdmitResult result = slots_.admit(request_id, prompt, sampler, pre_shared_blocks);
    while (short_of_blocks(result) && evict_one_gpu_prefix(pin_src_idx)) {
        result = slots_.admit(request_id, prompt, sampler, pre_shared_blocks);
    }
    if (short_of_blocks(result) && pin_src_idx >= 0) {
        // Only drop the target pin when unpinning it would strictly free more
        // blocks than sharing saves (possible only for a deeper kv_index pin;
        // dropping a restore_index pin frees at most pre_shared_blocks while
        // full admission needs pre_shared_blocks more, so it can never succeed
        // and would throw away a hot shared prefix).
        const uint32_t reclaimable = pool_.reclaimable_on_unpin(
            gpu_prefix_pins_[static_cast<size_t>(pin_src_idx)].blocks);
        if (reclaimable > pre_shared_blocks) {
            unpin_gpu_prefix(pin_src_idx);
            pin_src_idx = -1;
            pre_shared_blocks = 0;
            result = slots_.admit(request_id, prompt, sampler, 0);
        }
    }
    if (result.status != AdmitResult::Status::admitted) return result;
    clear_slot_images(result.slot);

    const int slot = result.slot;
    slots_.slot(slot).pending_capture = {};
    bool restored = false;
    size_t shared_blocks_used = 0;
    if (plan.restore.valid() && !kvf_skip_restore) {
        const auto restore_started = std::chrono::steady_clock::now();
        if (kvf_snap_restore && snap && snap->ctx &&
            snap->layout == PrefixSnapshot::Layout::paged &&
            snap->cur_pos == plan.restore.tokens) {
            const auto & ksnap = kvflash_prefix_snapshots_[(size_t)restore_index];
            const int preamble_end = kvflash_->config().preamble_reserve_tokens > 0
                ? kvflash_preamble_end(prompt, b_.w_.im_start_id, b_.w_.system_id, b_.w_.user_id) : 0;
            std::vector<uint8_t> blk_mask, chk_mask;
            kvflash_->build_restore_resident_mask(ksnap, preamble_end, blk_mask, chk_mask);
            std::vector<uint32_t> block_table;
            bool seeded_ok = slots_.seed_evicted_prefix(slot, plan.restore.tokens, blk_mask, block_table);
            while (!seeded_ok && evict_one_gpu_prefix()) {
                seeded_ok = slots_.seed_evicted_prefix(slot, plan.restore.tokens, blk_mask, block_table);
            }
            const size_t total_blocks = (static_cast<size_t>(plan.restore.tokens) + block_sz - 1) / block_sz;
            std::string kerr;
            restored = seeded_ok &&
                restore_paged_target_cache(
                    *snap, b_.cache_, slot, block_table,
                    (int)block_sz, nullptr, /*shared_prefix_blocks=*/total_blocks) &&
                kvflash_->restore_snapshot(
                    slot, slots_.slot(slot).handle, ksnap, preamble_end,
                    chk_mask, block_table, kerr);
            if (restored) {
                kvflash_uploaded_epoch_[(size_t)slot] = 0;
                kvflash_res_tokens_[(size_t)slot] = 0;
                kvflash_recalled_[(size_t)slot] = 0;
                kvflash_skip_drafter_[(size_t)slot] = plan.skip_mode5_drafter ? 1 : 0;
                kvflash_slot_r_[(size_t)slot] = -1;
                kvflash_tr_slots_[(size_t)slot].clear();
                if (b_.kvflash_prefill_reselect_ == 5 && kvflash_->config().recall_chunks > 0 &&
                    (int)prompt.size() > plan.restore.tokens) {
                    const int ct = kvflash_->chunk_tokens();
                    const int pin_res = kvflash_->effective_pin_reserve_chunks(slot);
                    const int max_turn = kvflash_max_turn_tokens(
                        ct, kvflash_->budget_chunks(),
                        pin_res,
                        kvflash_->config().recall_chunks);
                    const auto p4 = kvflash_mode4_plan(
                        prompt, 0, b_.w_.im_start_id, b_.w_.user_id, max_turn);
                    if (p4.run && p4.r > 0 && p4.r < (int)prompt.size()) {
                        const int r_pos = std::max(p4.r, plan.restore.tokens);
                        kvflash_slot_r_[(size_t)slot] = r_pos;
                        const KvFlashRecallGate gate = kvflash_recall_gate(
                            true, r_pos, (int)prompt.size(), ct,
                            kvflash_->budget_chunks(),
                            pin_res,
                            kvflash_->config().recall_chunks);
                        if (gate.skip == KvFlashRecallSkip::None && kvflash_async_enabled_ &&
                            !plan.skip_mode5_drafter) {
                            kvflash_enqueue_score(slot, prompt);
                        }
                    }
                }
                int res_tok = 0, pre_tok = 0;
                restored = kvflash_sync_slot_table(slot, plan.restore.tokens, -1, res_tok, pre_tok);
            }
        } else if (snap && snap->ctx &&
            snap->layout == PrefixSnapshot::Layout::paged &&
            snap->cur_pos == plan.restore.tokens) {
            Qwen35SlotManager::PrefillChunk seeded;
            if (pin_src_idx >= 0) {
                GpuPinnedPrefix & pin =
                    gpu_prefix_pins_[static_cast<size_t>(pin_src_idx)];
                seeded = slots_.seed_shared_prefix(
                    slot, pin.blocks.data(), pre_shared_blocks,
                    plan.restore.tokens);
                if (seeded.ok) {
                    shared_blocks_used = pre_shared_blocks;
                    pin.last_use = ++gpu_prefix_clock_;
                }
            } else {
                seeded = slots_.seed_restored_prefix(slot, plan.restore.tokens);
            }
            PagedKvSequenceSnapshot sequence;
            const bool pool_ok = seeded.ok &&
                pool_.sequence(slots_.slot(slot).handle, sequence) ==
                    PagedKvStatus::Ok;
            const bool table_ok = pool_ok && upload_block_table_delta(
                slot, seeded.first_new_block, seeded.new_blocks.data(),
                seeded.new_blocks.size());
            restored = table_ok && restore_paged_target_cache(
                *snap, b_.cache_, slot, sequence.block_table,
                (int)block_sz, kv_from, shared_blocks_used);
            // Warm the GPU pin table after a host/disk restore so subsequent
            // concurrent requests matching this prefix share blocks zero-copy.
            if (restored && shared_blocks_used == 0 &&
                !live_gpu_prefix(restore_index)) {
                pin_gpu_prefix(restore_index, slot, plan.restore.tokens);
            }
        }
        if (restored && !kvf_snap_restore) {
            const uint32_t * sh_ptr = (pin_src_idx >= 0 && shared_blocks_used > 0)
                ? gpu_prefix_pins_[static_cast<size_t>(pin_src_idx)].blocks.data()
                : nullptr;
            restored = kvflash_init_slot(slot, prompt, sh_ptr, (uint32_t)shared_blocks_used,
                                         plan.restore.tokens, plan.skip_mode5_drafter);
        }
        const uint64_t restore_elapsed_us =
            (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - restore_started).count();

        if (!restored) {
            discard_prefix_store(plan.restore);
            kvflash_clear_slot(slot);
            slots_.retire(slot);
            result = admit_cold(request_id, prompt, sampler, plan.skip_mode5_drafter);
            result.prefix_store.invalidated = plan.restore;
            if (result.status != AdmitResult::Status::admitted) {
                result.error =
                    "cold admission failed after stale prefix restore";
            }
        } else {
            const int kv_src_idx = kv_from ? kv_index : restore_index;
            if (slot >= 0 && (size_t)slot < restored_kv_checkpoint_.size()) {
                const uint64_t kv_src_gen =
                    (kv_src_idx >= 0 && kv_src_idx < Qwen35Backend::PREFIX_SLOTS)
                        ? b_.prefix_snapshots_[kv_src_idx].generation
                        : 0;
                restored_kv_checkpoint_[(size_t)slot] = kv_src_idx;
                restored_kv_tokens_[(size_t)slot] = plan.restore.tokens;
                restored_kv_generation_[(size_t)slot] = kv_src_gen;
                // Paged snapshots omit target feature history; do not let
                // DFlash2 draft from a previous slot occupant's feature rows.
                slot_feature_valid_from_[(size_t)slot] = plan.restore.tokens;
            }
            result.prefix_store.restored = plan.restore;
            const size_t total_blocks =
                (static_cast<size_t>(plan.restore.tokens) + block_sz - 1) / block_sz;
            std::fprintf(stderr,
                "[parallel-pc%s] restored checkpoint=%llu seq_slot=%d "
                "tokens=%d shared_blocks=%zu/%zu time_ms=%.1f\n",
                kvf_snap_restore ? "-kvf" : "",
                (unsigned long long)plan.restore.id, slot,
                plan.restore.tokens, shared_blocks_used, total_blocks,
                (double)restore_elapsed_us / 1000.0);
        }
        result.prefix_store.restore_attempted = true;
        result.prefix_store.restore_elapsed_us = restore_elapsed_us;
        if (result.status != AdmitResult::Status::admitted) return result;
    } else {
        if (slot >= 0 && (size_t)slot < restored_kv_checkpoint_.size()) {
            restored_kv_checkpoint_[(size_t)slot] = -1;
            restored_kv_tokens_[(size_t)slot] = 0;
            restored_kv_generation_[(size_t)slot] = 0;
        }
        reset_recurrent_slot(b_.cache_, slot);
        kvflash_init_slot(slot, prompt, nullptr, 0, 0, plan.skip_mode5_drafter);
    }

    const int admitted_slot = result.slot;
    if (!result.prefix_store.invalidated.valid() &&
        arm_followup_capture(
            admitted_slot, plan.capture,
            result.prefix_store.restored.tokens)) {
        result.prefix_store.capture = plan.capture;
    }
    return result;
}

bool Qwen35BatchEngine::slot_committed_history(
        int slot, std::vector<int32_t> & out) const {
    out.clear();
    if (!slots_.is_active(slot)) return false;
    const Qwen35Slot & seq = slots_.slot(slot);
    if (seq.parked() || !seq.staged_tokens.empty() ||
        seq.cur_pos <= 0 || seq.cur_pos > (int)seq.sample_history.size()) {
        return false;
    }
    out.assign(seq.sample_history.begin(),
               seq.sample_history.begin() + seq.cur_pos);
    return true;
}

PrefixStoreEvent Qwen35BatchEngine::capture_slot_prefix(
        int slot, PrefixCaptureTicket ticket) {
    return capture_prefix(slot, ticket);
}

PrefixStoreEvent Qwen35BatchEngine::capture_prefix(
        int slot, PrefixCaptureTicket ticket) {
    PrefixStoreEvent event;
    event.ticket = ticket;
    event.status = PrefixStoreEvent::Status::failed;
    const int checkpoint = checkpoint_index(ticket.checkpoint);
    if (!ticket.valid() || checkpoint < 0 ||
        !slots_.is_active(slot) ||
        slots_.slot(slot).parked() ||
        !slots_.slot(slot).staged_tokens.empty() ||
        slots_.slot(slot).cur_pos != ticket.checkpoint.tokens) {
        event.error = "invalid prefix capture boundary";
        return event;
    }
    PagedKvSequenceSnapshot sequence;
    if (pool_.sequence(slots_.slot(slot).handle, sequence) !=
            PagedKvStatus::Ok ||
        sequence.kv_seq_len != (uint32_t)ticket.checkpoint.tokens) {
        event.error = "prefix capture page table is incomplete";
        return event;
    }
    if (kvflash_) {
        bool has_evicted = ticket.checkpoint.tokens > kvflash_->config().per_slot_tokens;
        for (uint32_t b : sequence.block_table) {
            if (b == PagedKvPool::kEvictedBlock) { has_evicted = true; break; }
        }
        if (has_evicted) {
            const auto capture_started = std::chrono::steady_clock::now();
            // Transactional capture: prepare fallible KVFlash host archive FIRST so
            // failure leaves b_.prefix_snapshots_[checkpoint] and its pins untouched.
            KvSlotResidency::Snapshot ksnap;
            std::string kerr;
            if (!kvflash_->capture_snapshot(slot, ticket.checkpoint.tokens, ksnap, kerr)) {
                event.error = kerr;
                return event;
            }
            PrefixSnapshot & snapshot = b_.prefix_snapshots_[checkpoint];
            if (!replace_paged_target_cache(
                    b_.cache_, slot, sequence.block_table,
                    (int)pool_.block_size(), ticket.checkpoint.tokens, snapshot,
                    &b_.displaced_snapshots_[checkpoint], nullptr,
                    std::numeric_limits<size_t>::max())) {
                event.error = luce_last_error();
                if (event.error.empty()) event.error = "kvflash state-only prefix capture failed";
                return event;
            }
            ksnap.generation = snapshot.generation;
            unpin_gpu_prefix(checkpoint);
            kvflash_prefix_snapshots_[(size_t)checkpoint] = std::move(ksnap);
            // Invalidate any live slot referencing the overwritten checkpoint index.
            for (size_t s = 0; s < restored_kv_checkpoint_.size(); ++s) {
                if (restored_kv_checkpoint_[s] == checkpoint || (int)s == slot) {
                    restored_kv_checkpoint_[s] = -1;
                    restored_kv_tokens_[s] = 0;
                    restored_kv_generation_[s] = 0;
                }
            }
            event.status = PrefixStoreEvent::Status::saved;
            event.sparse = true;
            event.elapsed_us =
                (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - capture_started).count();
            // Charge full retained chunk archive + state slab conservatively so
            // evicting an earlier shared snapshot never undercounts bytes still
            // kept alive by a descendant snapshot.
            const auto & saved_ksnap = kvflash_prefix_snapshots_[(size_t)checkpoint];
            event.bytes = (snapshot.buf ? ggml_backend_buffer_get_size(snapshot.buf) : 0) +
                saved_ksnap.total_bytes();
            std::fprintf(stderr,
                "[parallel-pc-kvf] saved checkpoint=%llu seq_slot=%d tokens=%d "
                "chunks=%zu bytes=%zu time_ms=%.1f\n",
                (unsigned long long)ticket.checkpoint.id, slot,
                ticket.checkpoint.tokens,
                kvflash_prefix_snapshots_[(size_t)checkpoint].chunks.size(),
                event.bytes, (double)event.elapsed_us / 1000.0);
            return event;
        }
    }
    const auto capture_started = std::chrono::steady_clock::now();
    PrefixSnapshot & snapshot = b_.prefix_snapshots_[checkpoint];
    const PrefixSnapshot * base_kv = nullptr;
    if (slot >= 0 && (size_t)slot < restored_kv_checkpoint_.size()) {
        const int bidx = restored_kv_checkpoint_[(size_t)slot];
        const int btok = restored_kv_tokens_[(size_t)slot];
        const uint64_t bgen = restored_kv_generation_[(size_t)slot];
        if (bidx >= 0 && bidx != checkpoint && btok > 0 && btok < ticket.checkpoint.tokens && bgen != 0) {
            const PrefixSnapshot & cand = b_.prefix_snapshots_[bidx];
            if (cand.ctx && cand.layout == PrefixSnapshot::Layout::paged &&
                !cand.state_only && cand.generation == bgen &&
                cand.cur_pos > 0 && cand.cur_pos <= btok) {
                base_kv = &cand;
            }
        }
    }
    const size_t uma_pin_blocks = target_is_uma_
        ? (size_t)(ticket.checkpoint.tokens / (int)pool_.block_size()) : 0;
    // Transactional capture: prepare both candidate snapshot and mandatory UMA pin
    // into temporaries before replacing b_.prefix_snapshots_[checkpoint].
    PrefixSnapshot candidate;
    if (!snapshot_paged_target_cache(
            b_.cache_, slot, sequence.block_table,
            (int)pool_.block_size(), ticket.checkpoint.tokens, candidate,
            base_kv, uma_pin_blocks)) {
        free_prefix_snapshot(candidate);
        event.elapsed_us =
            (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - capture_started).count();
        event.error = luce_last_error();
        if (event.error.empty()) {
            event.error = "paged prefix capture failed";
        }
        return event;
    }
    std::vector<uint32_t> uma_pinned_blocks;
    if (uma_pin_blocks > 0) {
        const uint32_t full_blocks = static_cast<uint32_t>(ticket.checkpoint.tokens) / pool_.block_size();
        if (full_blocks == 0 ||
            pool_.pin_prefix_blocks(slots_.slot(slot).handle, full_blocks, uma_pinned_blocks) != PagedKvStatus::Ok) {
            free_prefix_snapshot(candidate);
            event.error = "UMA zero-copy prefix pin failed";
            return event;
        }
    }
    // All fallible work succeeded: atomically swap candidate into destination.
    using std::swap;
    swap(candidate, snapshot);
    if (candidate.ctx) {
        free_prefix_snapshot(b_.displaced_snapshots_[checkpoint]);
        swap(candidate, b_.displaced_snapshots_[checkpoint]);
    }
    free_prefix_snapshot(candidate);
    if (checkpoint < (int)kvflash_prefix_snapshots_.size()) {
        kvflash_prefix_snapshots_[(size_t)checkpoint] = KvSlotResidency::Snapshot{};
    }
    if (uma_pin_blocks > 0) {
        unpin_gpu_prefix(checkpoint);
        GpuPinnedPrefix & pin = gpu_prefix_pins_[static_cast<size_t>(checkpoint)];
        pin.blocks = std::move(uma_pinned_blocks);
        pin.tokens = ticket.checkpoint.tokens;
        pin.last_use = ++gpu_prefix_clock_;
        pin.snapshot_generation = snapshot.generation;
    } else {
        // Non-UMA: best-effort GPU prefix pin for zero-copy sharing.
        (void)pin_gpu_prefix(checkpoint, slot, ticket.checkpoint.tokens);
    }
    for (size_t s = 0; s < restored_kv_checkpoint_.size(); ++s) {
        if (restored_kv_checkpoint_[s] == checkpoint) {
            restored_kv_checkpoint_[s] = -1;
            restored_kv_tokens_[s] = 0;
            restored_kv_generation_[s] = 0;
        }
    }
    if (slot >= 0 && (size_t)slot < restored_kv_checkpoint_.size()) {
        restored_kv_checkpoint_[(size_t)slot] = checkpoint;
        restored_kv_tokens_[(size_t)slot] = ticket.checkpoint.tokens;
        restored_kv_generation_[(size_t)slot] = snapshot.generation;
    }
    event.status = PrefixStoreEvent::Status::saved;
    event.elapsed_us =
        (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - capture_started).count();
    event.bytes = snapshot.buf
        ? ggml_backend_buffer_get_size(snapshot.buf) : 0;
    std::fprintf(stderr,
        "[parallel-pc] saved checkpoint=%llu seq_slot=%d tokens=%d "
        "bytes=%zu time_ms=%.1f\n",
        (unsigned long long)ticket.checkpoint.id, slot,
        ticket.checkpoint.tokens, event.bytes,
        (double)event.elapsed_us / 1000.0);
    return event;
}

int32_t Qwen35BatchEngine::sample_graph_row(
        int slot, int logits_row, int32_t argmax,
        std::vector<float> & logits,
        const ggml_tensor * src_logits,
        const int32_t * top_ids,
        const float * top_vals,
        int top_n) {
    const TargetWeights & w = b_.w_;
    const int vocab = w.n_vocab;
    Qwen35Slot & seq = slots_.slot(slot);
    int32_t token = -1;
    if (seq.sampler.needs_logit_processing()) {
        const auto hist = seq.penalty_history_view();
        if (top_n > 0 && top_ids && top_vals) {
            token = sample_logits_top(
                top_vals + (size_t)logits_row * (size_t)top_n,
                top_ids + (size_t)logits_row * (size_t)top_n,
                top_n, vocab, seq.sampler, hist.data, hist.size, seq.rng);
        }
        if (token < 0) {
            if ((int)logits.size() < vocab) logits.resize((size_t)vocab);
            ggml_backend_tensor_get(
                src_logits, logits.data(),
                (size_t)logits_row * (size_t)vocab * sizeof(float),
                sizeof(float) * (size_t)vocab);
            token = sample_logits(logits.data(), vocab, seq.sampler,
                                  hist.data, hist.size, seq.rng);
        }
    } else {
        token = argmax;
    }
    return b_.apply_min_tokens_floor(
        token, seq.generated_tokens(),
        (size_t)logits_row * (size_t)vocab * sizeof(float),
        src_logits);
}

bool Qwen35BatchEngine::block_table_delta_fits(
        int slot, int first_block, size_t count) const {
    if (count == 0) return true;
    const ggml_tensor * table = b_.cache_.paged_block_table;
    return table && slot >= 0 && slot < table->ne[1] && first_block >= 0 &&
           (uint64_t)first_block + count <= (uint64_t)table->ne[0];
}

bool Qwen35BatchEngine::upload_block_table_delta(
        int slot, int first_block, const int32_t * blocks, size_t count,
        PinnedStage * stage) {
    if (count == 0) return true;
    if (!block_table_delta_fits(slot, first_block, count)) {
        return false;
    }
    ggml_tensor * table = b_.cache_.paged_block_table;
    const size_t offset =
        (size_t)slot * table->nb[1] +
        (size_t)first_block * sizeof(int32_t);
    const size_t bytes = count * sizeof(int32_t);
    if (stage) {
        stage->set(b_.target_backend_, table, blocks, offset, bytes);
    } else {
        ggml_backend_tensor_set(table, blocks, offset, bytes);
    }
    return true;
}

void Qwen35BatchEngine::kvflash_start_scorer_thread() {
    if (!kvflash_ || kvflash_score_thread_.joinable()) return;
    const int drafter_gpu = b_.kvflash_drafter_gpu();
    if (b_.kvflash_prefill_reselect_ != 5 ||
        drafter_gpu == b_.cfg_.device.gpu ||
        !b_.kvflash_load_drafter()) {
        kvflash_async_enabled_ = false;
        return;
    }
    {
        std::lock_guard<std::mutex> lk(kvflash_score_mu_);
        kvflash_score_stop_ = false;
        kvflash_score_q_.clear();
        for (auto & sl : kvflash_score_slots_) {
            ++sl.gen;
            sl.pending = false;
            sl.ready = false;
            sl.scores.clear();
        }
    }
    kvflash_async_enabled_ = true;
    kvflash_score_thread_ = std::thread([this]() {
        while (true) {
            KvFlashScoreJob job;
            {
                std::unique_lock<std::mutex> lk(kvflash_score_mu_);
                kvflash_score_cv_.wait(lk, [&]() {
                    return kvflash_score_stop_ || !kvflash_score_q_.empty();
                });
                if (kvflash_score_stop_) return;
                job = std::move(kvflash_score_q_.front());
                kvflash_score_q_.pop_front();
                if (job.slot < 0 || job.slot >= (int)kvflash_score_slots_.size() ||
                    kvflash_score_slots_[(size_t)job.slot].gen != job.gen) {
                    continue;
                }
            }
            std::vector<float> scores;
            double ms = 0.0;
            int segs = 0;
            const bool ok = b_.kvflash_score_pflash2(
                job.prompt, job.chunk_tokens, scores, ms, segs);
            {
                std::lock_guard<std::mutex> lk(kvflash_score_mu_);
                if (job.slot >= 0 && job.slot < (int)kvflash_score_slots_.size()) {
                    auto & sl = kvflash_score_slots_[(size_t)job.slot];
                    if (sl.gen == job.gen) {
                        sl.pending = false;
                        sl.ready = true;
                        sl.ok = ok;
                        sl.ms = ms;
                        sl.segs = segs;
                        sl.scores = std::move(scores);
                    }
                }
            }
            kvflash_score_cv_.notify_all();
        }
    });
}

void Qwen35BatchEngine::kvflash_stop_scorer_thread() {
    if (!kvflash_score_thread_.joinable()) {
        kvflash_async_enabled_ = false;
        return;
    }
    {
        std::lock_guard<std::mutex> lk(kvflash_score_mu_);
        kvflash_score_stop_ = true;
        kvflash_score_q_.clear();
    }
    kvflash_score_cv_.notify_all();
    kvflash_score_thread_.join();
    kvflash_async_enabled_ = false;
}

void Qwen35BatchEngine::kvflash_enqueue_score(
        int slot, const std::vector<int32_t> & prompt) {
    if (!kvflash_async_enabled_ || !kvflash_ ||
        slot < 0 || slot >= (int)kvflash_score_slots_.size()) return;
    KvFlashScoreJob job;
    job.slot = slot;
    job.chunk_tokens = kvflash_->chunk_tokens();
    job.prompt = prompt;
    {
        std::lock_guard<std::mutex> lk(kvflash_score_mu_);
        auto & sl = kvflash_score_slots_[(size_t)slot];
        ++sl.gen;
        sl.pending = true;
        sl.ready = false;
        sl.ok = false;
        sl.scores.clear();
        job.gen = sl.gen;
        kvflash_score_q_.push_back(std::move(job));
    }
    kvflash_score_cv_.notify_one();
}

bool Qwen35BatchEngine::kvflash_score_pending(int slot) {
    if (!kvflash_async_enabled_ ||
        slot < 0 || slot >= (int)kvflash_score_slots_.size()) return false;
    std::lock_guard<std::mutex> lk(kvflash_score_mu_);
    const auto & sl = kvflash_score_slots_[(size_t)slot];
    return sl.pending && !sl.ready;
}

bool Qwen35BatchEngine::kvflash_take_score(
        int slot, std::vector<float> & out_scores,
        double & out_ms, int & out_segs) {
    if (!kvflash_async_enabled_ ||
        slot < 0 || slot >= (int)kvflash_score_slots_.size()) return false;
    std::unique_lock<std::mutex> lk(kvflash_score_mu_);
    auto & sl = kvflash_score_slots_[(size_t)slot];
    if (!sl.pending && !sl.ready) return false;
    kvflash_score_cv_.wait(lk, [&]() {
        return kvflash_score_stop_ || !sl.pending;
    });
    if (!sl.ready) return false;
    const bool ok = sl.ok;
    out_ms = sl.ms;
    out_segs = sl.segs;
    out_scores = std::move(sl.scores);
    sl.ready = false;
    return ok;
}

void Qwen35BatchEngine::kvflash_tr_arm_at_r(
        int slot, int r_pos, int prompt_end,
        const std::vector<int> & m5_picked) {
    if (!kvflash_ || kvflash_think_rewind_n_ <= 0 ||
        b_.kvflash_prefill_reselect_ != 5 ||
        slot < 0 || slot >= (int)kvflash_tr_slots_.size() ||
        r_pos <= 0 || prompt_end <= r_pos) {
        return;
    }
    // Skip Think-then-Rewind when:
    //  1) replaying folded generated tokens after KV recompute (rewinding to
    //     original_prompt_len would erase tokens already sent to the client),
    //  2) a grammar constraint is active (buffered preamble tokens would be
    //     sampled against an unadvanced grammar state), or
    //  3) prompt_end + kvflash_think_rewind_n_ >= max_ctx (not enough room
    //     to capture the full think-rewind preamble without hitting max_ctx).
    const Qwen35Slot & seq = slots_.slot(slot);
    if (seq.original_prompt_len != prompt_end ||
        seq.sampler.constraint != nullptr ||
        prompt_end + kvflash_think_rewind_n_ >= slots_.max_context()) {
        return;
    }
    // When the last user/tool turn exceeds 4096 tokens (e.g. a single-turn
    // long prompt or giant tool dump), defer arming TF-Rewind until ~256
    // tokens before prompt_end so rewind replays only the final tail while
    // still scoring every evicted chunk via GPU-K2.
    if ((prompt_end - r_pos) > 4096) {
        const int ct = kvflash_->chunk_tokens();
        const int defer_r = std::max(r_pos, ((prompt_end - 256) / ct) * ct);
        if (defer_r > r_pos && defer_r < prompt_end && (prompt_end - defer_r) <= 4096) {
            ThinkRewindSlot & tr = kvflash_tr_slots_[(size_t)slot];
            tr.clear();
            tr.deferred_arm_pos = defer_r;
            tr.m5_picked = m5_picked;
        }
        return;
    }
    PagedKvSequenceSnapshot seq_snap;
    if (pool_.sequence(slots_.slot(slot).handle, seq_snap) != PagedKvStatus::Ok) {
        return;
    }
    ThinkRewindSlot & tr = kvflash_tr_slots_[(size_t)slot];
    tr.clear();
    if (!replace_paged_target_cache(
            b_.cache_, slot, seq_snap.block_table, (int)pool_.block_size(),
            r_pos, tr.r_snap, nullptr, nullptr,
            std::numeric_limits<size_t>::max())) {
        tr.clear();
        return;
    }
    tr.phase = TrPhase::ArmedAtR;
    tr.r_pos = r_pos;
    tr.orig_prompt_len = prompt_end;
    tr.m5_picked = m5_picked;
}

Qwen35BatchEngine::TrOutcome Qwen35BatchEngine::kvflash_tr_evaluate(int slot, bool is_early_eos) {
    if (!kvflash_ || b_.cache_.attn_k.empty() ||
        slot < 0 || slot >= (int)kvflash_tr_slots_.size()) {
        return TrOutcome::KeepPass1;
    }
    ThinkRewindSlot & tr = kvflash_tr_slots_[(size_t)slot];
    if (!tr.r_snap.ctx || tr.r_pos <= 0 || tr.orig_prompt_len <= tr.r_pos) {
        return TrOutcome::KeepPass1;
    }
    const int ct = kvflash_->chunk_tokens();
    const int sealed = tr.r_pos / ct;
    if (sealed <= 0) return TrOutcome::KeepPass1;

    const int n_layers   = (int)b_.cache_.attn_k.size();
    const int n_q_heads  = b_.w_.n_head;
    const int n_kv_heads = b_.w_.n_head_kv;
    const int head_dim   = b_.w_.n_embd_head_k;
    if (n_layers <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) {
        return TrOutcome::KeepPass1;
    }
    const size_t qsize = (size_t)n_layers * (size_t)n_q_heads * (size_t)head_dim;
    if (qsize == 0 || tr.q_buf.size() < qsize || tr.q_buf.size() % qsize != 0) {
        return TrOutcome::KeepPass1;
    }
    const int nq = (int)(tr.q_buf.size() / qsize);
    std::vector<const float *> qs((size_t)nq);
    for (int i = 0; i < nq; ++i) qs[(size_t)i] = tr.q_buf.data() + (size_t)i * qsize;

    const int eff_pin_res = kvflash_->effective_pin_reserve_chunks(slot);
    const KvFlashRecallGate gate = kvflash_recall_gate(
        /*turn_found=*/true, tr.r_pos, tr.orig_prompt_len, ct,
        kvflash_->budget_chunks(), eff_pin_res, kvflash_->config().recall_chunks);
    if (gate.skip != KvFlashRecallSkip::None) return TrOutcome::KeepPass1;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> m4_scores;
    KvFlashFusedTiming ftm{};
    std::string gpu_err;
    if (!kvflash_->score_exact_mass_gpu(
            slot, sealed, n_layers, n_q_heads, n_kv_heads, head_dim,
            qs, m4_scores, &ftm, &gpu_err)) {
        if (!kvflash_->k2_ws_healthy()) {
            return TrOutcome::Failed;
        }
        std::fprintf(stderr,
            "[parallel-kvflash-tr] WARNING: slot=%d R=%d GPU-K2 scoring unavailable (%s); keeping pass 1\n",
            slot, tr.r_pos, gpu_err.empty() ? "unknown" : gpu_err.c_str());
        return TrOutcome::KeepPass1;
    }
    const double score_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    KvFlashRecallIn rin;
    rin.n_pool_blocks      = kvflash_->budget_chunks();
    rin.cur_chunk          = tr.r_pos / ct;
    rin.recall_chunks      = kvflash_->config().recall_chunks;
    rin.unit               = b_.kvflash_select_unit_;
    rin.reserve            = gate.reserve;
    rin.pin_reserve_chunks = eff_pin_res;
    rin.pinned_chunks      = kvflash_->pinned_chunks(slot);

    const KvFlashThinkRewindCfg cfg;
    const int first_chunk = std::max(1, rin.pinned_chunks);
    const KvFlashThinkRewindPlan trp = kvflash_think_rewind_plan(
        tr.m5_picked, m4_scores, rin, sealed, is_early_eos, cfg,
        [&](int u) { return kvflash_->is_unit_evicted(slot, u, rin.unit); },
        first_chunk);

    TrOutcome outcome = TrOutcome::KeepPass1;
    double restore_ms = 0.0;
    size_t restored_chunks = 0;
    if (trp.should_rewind) {
        const auto tr0 = std::chrono::steady_clock::now();
        PagedKvSequenceSnapshot seq_snap;
        std::vector<int> union_picked;
        std::string rerr;
        int res_tok = 0, pre_tok = 0;
        if (kvflash_->truncate(slot, tr.r_pos) &&
            pool_.sequence(slots_.slot(slot).handle, seq_snap) == PagedKvStatus::Ok &&
            restore_paged_target_cache(
                tr.r_snap, b_.cache_, slot, seq_snap.block_table,
                (int)pool_.block_size(), nullptr,
                std::numeric_limits<size_t>::max()) &&
            slots_.rewind_to_prefill(slot, tr.r_pos) &&
            kvflash_->apply_recall(
                slot, tr.r_pos, tr.orig_prompt_len, trp.union_scores,
                b_.kvflash_select_unit_, &union_picked, rerr,
                &trp.union_units, &restored_chunks) &&
            kvflash_sync_slot_table(slot, tr.r_pos, -1, res_tok, pre_tok)) {
            slots_.slot(slot).rng = tr.saved_rng;
            // Discarded think tokens at >= orig_prompt_len may have wrapped
            // the 4K feature ring over rows < r_pos; advance the validity floor
            // to r_pos so DFlash2 only reads fresh re-prefilled [r_pos, end).
            slot_feature_valid_from_[(size_t)slot] = std::max(
                slot_feature_valid_from_[(size_t)slot], tr.r_pos);
            outcome = TrOutcome::Rewound;
        } else {
            // Rewind failed after mutating/truncating slot state: fail this
            // slot terminally instead of silently publishing pass-1 tokens.
            outcome = TrOutcome::Failed;
            std::fprintf(stderr,
                "[parallel-kvflash-tr] slot=%d rewind failed @R=%d (%s)\n",
                slot, tr.r_pos, rerr.empty() ? luce_last_error() : rerr.c_str());
        }
        restore_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tr0).count();
    }

    std::string top5;
    const size_t n_show = std::min<size_t>(5, trp.m4_top.size());
    for (size_t i = 0; i < n_show; ++i) {
        if (i > 0) top5 += ',';
        top5 += std::to_string(trp.m4_top[i]);
    }
    std::fprintf(stderr,
        "[parallel-kvflash-tr] slot=%d R=%d end=%d eos=%d n_q=%d n_tq=%d "
        "score=%.1fms(gpu-k2,k2=%d) restore=%.2fms(ch=%zu) top_ev=%d/%d new_ev=%d/%zu keep_m5=%d top5=[%s] trigger=%s\n",
        slot, tr.r_pos, tr.orig_prompt_len, is_early_eos ? 1 : 0, nq, tr.think_q_count,
        score_ms, kvflash_->k2_slots_used(),
        restore_ms, restored_chunks, trp.top_evicted, cfg.top_k_check,
        trp.new_evicted, trp.union_units.size(), trp.keep_m5, top5.c_str(),
        outcome == TrOutcome::Rewound ? "YES" : (outcome == TrOutcome::Failed ? "FAIL" : "NO"));
    return outcome;
}

void Qwen35BatchEngine::kvflash_clear_slot(int slot) {
    if (!kvflash_ || slot < 0 || slot >= (int)kvflash_uploaded_epoch_.size()) return;
    if (kvflash_async_enabled_ && slot < (int)kvflash_score_slots_.size()) {
        std::lock_guard<std::mutex> lk(kvflash_score_mu_);
        auto & sl = kvflash_score_slots_[(size_t)slot];
        ++sl.gen;
        sl.pending = false;
        sl.ready = false;
        sl.scores.clear();
    }
    kvflash_->clear(slot);
    kvflash_uploaded_epoch_[(size_t)slot] = 0;
    kvflash_res_tokens_[(size_t)slot] = 0;
    kvflash_slot_r_[(size_t)slot] = -1;
    kvflash_recalled_[(size_t)slot] = 0;
    kvflash_skip_drafter_[(size_t)slot] = 0;
    if (slot < (int)kvflash_tr_slots_.size()) {
        const auto & p1 = kvflash_tr_slots_[(size_t)slot].pass1_capture;
        if (p1.status == PrefixStoreEvent::Status::saved && p1.ticket.checkpoint.valid()) {
            discard_prefix_store(p1.ticket.checkpoint);
        }
        kvflash_tr_slots_[(size_t)slot].clear();
    }
}

bool Qwen35BatchEngine::kvflash_init_slot(
        int slot, const std::vector<int32_t> & prompt,
        const uint32_t * shared_blocks, uint32_t shared_block_count,
        int shared_tokens, bool skip_drafter) {
    if (!kvflash_ || slot < 0 || slot >= (int)kvflash_uploaded_epoch_.size()) return true;
    const int preamble_end = kvflash_->config().preamble_reserve_tokens > 0
        ? kvflash_preamble_end(prompt, b_.w_.im_start_id, b_.w_.system_id, b_.w_.user_id) : 0;
    kvflash_->init_slot(
        slot, slots_.slot(slot).handle, preamble_end,
        shared_blocks, shared_block_count, shared_tokens);
    kvflash_uploaded_epoch_[(size_t)slot] = 0;
    kvflash_res_tokens_[(size_t)slot] = shared_tokens;
    kvflash_recalled_[(size_t)slot] = 0;
    kvflash_skip_drafter_[(size_t)slot] = skip_drafter ? 1 : 0;
    kvflash_slot_r_[(size_t)slot] = -1;
    kvflash_tr_slots_[(size_t)slot].clear();
    if (b_.kvflash_prefill_reselect_ == 5 && kvflash_->config().recall_chunks > 0) {
        const int ct = kvflash_->chunk_tokens();
        const int pin_res = kvflash_->effective_pin_reserve_chunks(slot);
        const int max_turn = kvflash_max_turn_tokens(
            ct, kvflash_->budget_chunks(),
            pin_res,
            kvflash_->config().recall_chunks);
        const auto p4 = kvflash_mode4_plan(
            prompt, 0, b_.w_.im_start_id, b_.w_.user_id, max_turn);
        if (p4.run && p4.r > 0 && p4.r < (int)prompt.size()) {
            const int r_pos = std::max(p4.r, shared_tokens);
            kvflash_slot_r_[(size_t)slot] = r_pos;
            const KvFlashRecallGate gate = kvflash_recall_gate(
                /*turn_found=*/true, r_pos, (int)prompt.size(), ct,
                kvflash_->budget_chunks(),
                pin_res,
                kvflash_->config().recall_chunks);
            if (gate.skip == KvFlashRecallSkip::None && kvflash_async_enabled_ && !skip_drafter) {
                kvflash_enqueue_score(slot, prompt);
            }
        }
    }
    if (shared_tokens > 0) {
        int res = 0, pre = 0;
        if (!kvflash_sync_slot_table(slot, shared_tokens, -1, res, pre)) {
            return false;
        }
    }
    return true;
}

bool Qwen35BatchEngine::kvflash_sync_slot_table(
        int slot, int cur_pos, int chunk_start_pos,
        int & out_res_tokens, int & out_prefix_res_tokens,
        PinnedStage * stage) {
    if (!kvflash_) return true;
    if (!kvflash_->build_active_block_table(
            slot, cur_pos, kvflash_active_blocks_,
            out_res_tokens, out_prefix_res_tokens, chunk_start_pos)) {
        return false;
    }
    const uint64_t ep = kvflash_->epoch(slot);
    if (ep != kvflash_uploaded_epoch_[(size_t)slot]) {
        if (!upload_block_table_delta(
                slot, 0, kvflash_active_blocks_.data(),
                kvflash_active_blocks_.size(), stage)) {
            return false;
        }
        kvflash_uploaded_epoch_[(size_t)slot] = ep;
    }
    kvflash_res_tokens_[(size_t)slot] = out_res_tokens;
    return true;
}

void Qwen35BatchEngine::fail_prefill(
        int slot, std::vector<PrefillOutput> & prefill_outputs,
        const char * log_message, const char * client_message) {
    if (!slots_.is_prefilling(slot)) return;
    std::fprintf(stderr, "[parallel] %s — failing slot %d\n",
                 log_message, slot);
    PrefillOutput out;
    out.slot = slot;
    out.status = PrefillOutput::Status::failed;
    out.error = client_message;
    prefill_outputs.push_back(std::move(out));
}

void Qwen35BatchEngine::stage_prefill_chunk(
        int slot, int max_tokens, float * embeddings,
        std::vector<PrefillOutput> & prefill_outputs,
        PrefillStage & stage,
        bool * kvflash_mutated,
        bool * armed_commit_claimed,
        bool allow_defer_score) {
    stage.reset();
    if (!slots_.is_prefilling(slot)) return;

    Qwen35Slot & seq = slots_.slot(slot);
    if (kvflash_ && slot >= 0 && slot < (int)kvflash_tr_slots_.size() &&
        kvflash_tr_slots_[(size_t)slot].phase == TrPhase::CapturingThink) {
        ThinkRewindSlot & tr = kvflash_tr_slots_[(size_t)slot];
        if (!slots_.push_prefill_token(slot, tr.pending_tok)) {
            fail_prefill(slot, prefill_outputs, "kvflash think-rewind preamble exceeded max_ctx",
                         "kvflash think-rewind context limit");
            stage.reset();
            return;
        }
        stage.tr_pushed = true;
    }
    stage.kv_pos = seq.cur_pos;
    stage.chunk = stage.tr_pushed
        ? 1
        : std::min(max_tokens, seq.prompt_len - stage.kv_pos);
    const PrefixCaptureTicket capture = slots_.slot(slot).pending_capture;
    if (!stage.tr_pushed && capture.valid() &&
        stage.kv_pos < capture.checkpoint.tokens) {
        // Recurrent state is only checkpoint-consistent after compute, so a
        // selected capture boundary must be the exact end of this graph slice.
        stage.chunk = std::min(
            stage.chunk, capture.checkpoint.tokens - stage.kv_pos);
    }
    if (kvflash_ && !stage.tr_pushed) {
        const int r_pos = kvflash_slot_r_[(size_t)slot];
        if (!kvflash_recalled_[(size_t)slot] && r_pos > 0 && stage.kv_pos < r_pos) {
            stage.chunk = std::min(stage.chunk, r_pos - stage.kv_pos);
        }
        // Consume an already-reached deferred TF-Rewind arm point at slice start.
        if (slot < (int)kvflash_tr_slots_.size()) {
            ThinkRewindSlot & tr = kvflash_tr_slots_[(size_t)slot];
            if (tr.deferred_arm_pos > 0 && stage.kv_pos == tr.deferred_arm_pos) {
                const int arm_pos = tr.deferred_arm_pos;
                std::vector<int> saved_m5 = std::move(tr.m5_picked);
                tr.deferred_arm_pos = -1;
                kvflash_tr_arm_at_r(slot, arm_pos, seq.prompt_len, saved_m5);
            }
        }
        if (!kvflash_recalled_[(size_t)slot] && r_pos > 0 && stage.kv_pos == r_pos) {
            const int ct = kvflash_->chunk_tokens();
            const KvFlashRecallGate gate = kvflash_recall_gate(
                /*turn_found=*/true, r_pos, seq.prompt_len, ct,
                kvflash_->budget_chunks(),
                kvflash_->effective_pin_reserve_chunks(slot),
                kvflash_->config().recall_chunks);
            const bool skip_m5 = kvflash_skip_drafter_[(size_t)slot] != 0;
            if (gate.skip == KvFlashRecallSkip::None && b_.kvflash_prefill_reselect_ == 5 &&
                !skip_m5 && kvflash_async_enabled_ && allow_defer_score && kvflash_score_pending(slot)) {
                // Async drafter job is still running; yield this slot so other
                // ready decode/prefill lanes do not stall behind the FIFO worker.
                stage.deferred = true;
                return;
            }
            kvflash_recalled_[(size_t)slot] = 1;
            if (gate.skip == KvFlashRecallSkip::None && b_.kvflash_prefill_reselect_ == 5) {
                if (skip_m5) {
                    // HTTP Unified PFlash v3 already scored & compressed this prompt on hip:1.
                    // Skip the duplicate drafter pass and let GPU-K2 exact-mass TF-Rewind
                    // manage the KVFlash VRAM pool directly.
                    if (kvflash_think_rewind_n_ > 0) {
                        std::fprintf(stderr,
                            "[parallel-kvflash] slot=%d pflash-coop @R=%d end=%d: skipping duplicate "
                            "Mode-5 drafter pass, arming GPU-K2 TF-Rewind directly\n",
                            slot, r_pos, seq.prompt_len);
                        kvflash_tr_arm_at_r(slot, r_pos, seq.prompt_len, {});
                    }
                } else {
                const auto t_wait = std::chrono::steady_clock::now();
                std::vector<float> scores;
                double ms = 0.0;
                int segs = 0;
                const bool have_scores = kvflash_async_enabled_
                    ? kvflash_take_score(slot, scores, ms, segs)
                    : b_.kvflash_score_pflash2(seq.sample_history, ct, scores, ms, segs);
                const double wait_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_wait).count();
                if (have_scores) {
                    // Preserve visual-patch chunks during Mode 5 recall: the
                    // text-only 0.8B scorer sees <|image_pad|> tokens and would
                    // otherwise under-score image spans on long multimodal prompts.
                    if (slot < static_cast<int>(slot_images_.size()) &&
                        slot_images_[static_cast<size_t>(slot)].payload &&
                        slot_images_[static_cast<size_t>(slot)].rows.prompt) {
                        const auto & img_slots =
                            slot_images_[static_cast<size_t>(slot)].rows.prompt->slots;
                        for (const Qwen35ImageSlot & islot : img_slots) {
                            const int c0 = islot.begin / ct;
                            const int c1 = (islot.begin + islot.tokens() - 1) / ct;
                            for (int c = std::max(0, c0);
                                 c <= c1 && c < static_cast<int>(scores.size()); ++c) {
                                scores[(size_t)c] = std::max(scores[(size_t)c], 1e6f);
                            }
                        }
                    }
                    std::vector<int> picked;
                    std::string rerr;
                    if (kvflash_->apply_recall(slot, r_pos, seq.prompt_len, scores,
                                               b_.kvflash_select_unit_, &picked, rerr)) {
                        if (kvflash_mutated) *kvflash_mutated = true;
                        kvflash_tr_arm_at_r(slot, r_pos, seq.prompt_len, picked);
                        std::fprintf(stderr,
                            "[parallel-kvflash] slot=%d mode=5 R=%d end=%d segs=%d "
                            "picked=%zu units (score=%.1fms wait=%.1fms, res=%d/%d chunks)\n",
                            slot, r_pos, seq.prompt_len, segs, picked.size(), ms, wait_ms,
                            kvflash_->resident_chunks(slot), kvflash_->budget_chunks());
                    } else {
                        fail_prefill(
                            slot, prefill_outputs,
                            ("kvflash mode 5 recall failed: " + rerr).c_str(),
                            "kvflash recall failed");
                        stage.reset();
                        return;
                    }
                } else if (kvflash_think_rewind_n_ > 0) {
                    // Never silently degrade to pure LRU when the Mode 5 drafter
                    // is unavailable: arm TF-Rewind with an empty Mode-5 set so
                    // GPU-K2 QK scoring recalls the top-K evicted chunks instead.
                    std::fprintf(stderr,
                        "[parallel-kvflash] WARNING: slot=%d mode=5 drafter unavailable @R=%d; "
                        "falling back to GPU-K2 QK scoring (TF-Rewind)\n",
                        slot, r_pos);
                    kvflash_tr_arm_at_r(slot, r_pos, seq.prompt_len, {});
                }
                }
            }
        }
        // Clamp AFTER Mode 5 and fallback so a newly scheduled deferred_arm_pos
        // cannot be stepped over in the same prefill slice.
        if (slot < (int)kvflash_tr_slots_.size()) {
            const int defer_pos = kvflash_tr_slots_[(size_t)slot].deferred_arm_pos;
            if (defer_pos > 0 && stage.kv_pos < defer_pos) {
                stage.chunk = std::min(stage.chunk, defer_pos - stage.kv_pos);
            }
        }
        const int max_evict_tok = std::max(
            1, (kvflash_->budget_chunks() - kvflash_->pinned_chunks(slot) -
                kvflash_->config().tail_window_chunks - 1) * kvflash_->chunk_tokens());
        stage.chunk = std::min(stage.chunk, max_evict_tok);
    }
    if (stage.chunk <= 0) {
        if (stage.tr_pushed) slots_.pop_prefill_token(slot);
        stage.reset();
        return;
    }
    // Single hardware q_cap_all buffer: allow at most one ArmedAtR lane with an
    // empty q_buf to commit its final prompt slice per step so every lane gets
    // prompt-tail queries before sampling token 0 (even on immediate EOS).
    if (armed_commit_claimed && kvflash_ && !stage.tr_pushed &&
        slot >= 0 && slot < (int)kvflash_tr_slots_.size()) {
        const ThinkRewindSlot & tr = kvflash_tr_slots_[(size_t)slot];
        if (tr.phase == TrPhase::ArmedAtR && tr.q_buf.empty() &&
            stage.kv_pos + stage.chunk >= seq.prompt_len) {
            if (*armed_commit_claimed) {
                if (stage.chunk > 1) {
                    stage.chunk -= 1;
                } else {
                    stage.deferred = true;
                    return;
                }
            } else {
                *armed_commit_claimed = true;
            }
        }
    }
    stage.commit = stage.tr_pushed || (stage.kv_pos + stage.chunk >= seq.prompt_len);
    if (stage.commit && kvflash_ && !stage.tr_pushed &&
        slot >= 0 && slot < (int)kvflash_tr_slots_.size() &&
        kvflash_tr_slots_[(size_t)slot].phase == TrPhase::ArmedAtR) {
        kvflash_tr_slots_[(size_t)slot].saved_rng = seq.rng;
    }

    auto undo_tr_push = [&]() {
        if (stage.tr_pushed) slots_.pop_prefill_token(slot);
    };
    if (kvflash_) {
        const uint64_t ep_before = kvflash_->epoch(slot);
        int tr_protected_chunk = -1;
        if (slot >= 0 && slot < (int)kvflash_tr_slots_.size()) {
            const ThinkRewindSlot & tr = kvflash_tr_slots_[(size_t)slot];
            if ((tr.phase == TrPhase::ArmedAtR || tr.phase == TrPhase::CapturingThink) &&
                tr.r_pos > 0 && (tr.r_pos % kvflash_->chunk_tokens()) != 0) {
                tr_protected_chunk = tr.r_pos / kvflash_->chunk_tokens();
            }
        }
        std::string kerr;
        if (!kvflash_->ensure_capacity(slot, stage.kv_pos, stage.chunk, kerr,
                                       /*decode_start_pos=*/-1, tr_protected_chunk)) {
            if (kvflash_mutated && kvflash_->epoch(slot) != ep_before) *kvflash_mutated = true;
            undo_tr_push();
            fail_prefill(slot, prefill_outputs, kerr.c_str(),
                         "kvflash prefill residency eviction failed");
            stage.reset();
            return;
        }
        if (kvflash_mutated && kvflash_->epoch(slot) != ep_before) *kvflash_mutated = true;
    }
    bool append_ok = slots_.append_prefill_into(
        slot, stage.chunk, stage.rows, stage.new_blocks, stage.first_new_block);
    while (!append_ok && evict_one_gpu_prefix()) {
        append_ok = slots_.append_prefill_into(
            slot, stage.chunk, stage.rows, stage.new_blocks, stage.first_new_block);
    }
    if (!append_ok || stage.rows.size() != (size_t)stage.chunk) {
        undo_tr_push();
        fail_prefill(slot, prefill_outputs, "prefill K/V allocation failed",
                     "prefill K/V allocation failed");
        stage.reset();
        return;
    }
    if (!kvflash_ && !block_table_delta_fits(slot, stage.first_new_block,
                                             stage.new_blocks.size())) {
        // step() reports a clean failure: no rows of this chunk may stay.
        slots_.rollback_prefill(slot, stage.chunk);
        undo_tr_push();
        fail_prefill(
            slot, prefill_outputs, "prefill block-table delta exceeds device capacity",
            "prefill block-table update failed");
        stage.reset();
        return;
    }

    if (!b_.w_.embedder.embed(
            seq.sample_history.data() + stage.kv_pos, stage.chunk,
            embeddings)) {
        slots_.rollback_prefill(slot, stage.chunk);
        undo_tr_push();
        fail_prefill(slot, prefill_outputs, "prefill embed failed",
                     "prefill embedding failed");
        stage.reset();
        return;
    }
    if (kvflash_) {
        kvflash_->on_tokens_written(slot, stage.kv_pos, stage.kv_pos + stage.chunk);
        if (kvflash_mutated) *kvflash_mutated = true;
        if (!kvflash_sync_slot_table(
                slot, stage.kv_pos + stage.chunk, stage.kv_pos,
                stage.res_tokens, stage.prefix_res_tokens)) {
            slots_.rollback_prefill(slot, stage.chunk);
            kvflash_->truncate(slot, stage.kv_pos);
            undo_tr_push();
            fail_prefill(slot, prefill_outputs, "kvflash prefill dense block-table upload failed",
                         "kvflash prefill block-table update failed");
            stage.reset();
            return;
        }
    } else {
        stage.res_tokens = stage.kv_pos + stage.chunk;
        stage.prefix_res_tokens = stage.kv_pos;
    }
    if (slot < static_cast<int>(slot_images_.size()) &&
        slot_images_[static_cast<size_t>(slot)].payload) {
        const SlotImages & images = slot_images_[static_cast<size_t>(slot)];
        images.rows.overwrite(embeddings, stage.kv_pos, stage.chunk, b_.w_.n_embd);
        stage.positions.assign(static_cast<size_t>(4) * stage.chunk, 0);
        images.rows.prompt->positions.fill(stage.positions.data(), stage.kv_pos, stage.chunk);
    }
    stage.ready = true;
}

namespace {
// Offers per width before the controller decides for a new lane count.
// Rounds that rebuild their graph are not cost samples.
constexpr int kChainWidthCalibrationSamples = 2;
// A width that keeps landing on rounds with AR peers or a graph rebuild
// stops being forced after this many offers.
constexpr int kChainWidthCalibrationMaxOffers = 8;
// Round times are wall clock: a busy host can stretch them 2-3x for a while.
// A clean round slower than this many times its width's cost is not a cost
// sample, unless kChainWidthSlowStreak rounds in a row are (the new normal).
constexpr float kChainWidthOutlierRatio = 1.5f;
constexpr int kChainWidthSlowStreak = 32;
// Rounds per bucket between full recalibrations of every width's cost.
constexpr long long kChainWidthRecalibrationRounds = 1024;
// Per-round decay of the depth statistics, so they follow the live mix.
constexpr double kChainDepthDecay = 0.98;
// Beta prior on each conditional acceptance (mean 0.7, weight 2 trials).
constexpr double kChainDepthPriorAccepts = 1.4;
constexpr double kChainDepthPriorTrials = 2.0;
}  // namespace

int Qwen35BatchEngine::choose_chain_width(int bucket, int cap) {
    const int requested = cap > 0 ? std::min(cap, fixed_chain_.width)
                                  : fixed_chain_.width;
    if (!adaptive_chain_width_ || chain_width_choices_.empty()) return requested;
    ChainWidthState & state =
        chain_width_by_bucket_.try_emplace(bucket, requested).first->second;
    // A bucket keeps the width it was set up for: batched buckets draft the
    // shorter batched block, so their controller never offers more.
    const int full = std::min(
        requested, static_cast<int>(state.depth_trials.size()));
    // A width the controller stopped offering keeps the cost it was last
    // timed at; time every width again now and then, so a cost measured
    // while the host was busy cannot keep a width out for good.
    if (state.rounds >= state.recalibrate_at) {
        if (state.rounds > 0) {
            std::fill(state.offers.begin(), state.offers.end(), 0);
            std::fill(state.samples.begin(), state.samples.end(), 0);
            state.controller.set_measured_costs({});
        }
        state.recalibrate_at = state.rounds + kChainWidthRecalibrationRounds;
    }
    for (int width : chain_width_choices_) {
        if (width > full) break;
        const size_t w = static_cast<size_t>(width);
        if (state.samples[w] < kChainWidthCalibrationSamples &&
            state.offers[w] < kChainWidthCalibrationMaxOffers) {
            return width;
        }
    }
    // Conditional acceptance of each candidate depth. Depths never tried
    // inherit the deepest measured rate (geometric continuation).
    std::vector<float> & conditional = state.conditional;
    conditional.assign(static_cast<size_t>(full - 1), 0.7f);
    float last = 0.7f;
    for (int depth = 1; depth < full; ++depth) {
        const double trials = state.depth_trials[static_cast<size_t>(depth)];
        if (trials >= 1.0) {
            last = static_cast<float>(
                (state.depth_accepts[static_cast<size_t>(depth)] +
                 kChainDepthPriorAccepts) /
                (trials + kChainDepthPriorTrials));
        }
        conditional[static_cast<size_t>(depth - 1)] = last;
    }
    const int wanted =
        state.controller.next_width_cost_aware(conditional, full);
    int width = chain_width_choices_.front();
    for (int choice : chain_width_choices_) {
        if (choice <= wanted && choice <= full) width = choice;
    }
    return width;
}

void Qwen35BatchEngine::observe_chain_width(
        int bucket, int width, const std::vector<size_t> & accepted,
        const std::vector<uint8_t> & sampled, double step_ms,
        double readback_ms, double walk_ms) {
    if (!adaptive_chain_width_) return;
    auto it = chain_width_by_bucket_.find(bucket);
    if (it == chain_width_by_bucket_.end()) return;
    ChainWidthState & state = it->second;
    // Saturating counters: they only gate calibration.
    int & offers = state.offers[static_cast<size_t>(width)];
    offers = std::min(offers + 1, kChainWidthCalibrationMaxOffers);
    // Every lane is an acceptance sample; the round is one cost sample when
    // it is clean (step_ms < 0 marks a round that is not).
    float cost = step_ms > 0.0 ? static_cast<float>(step_ms) : -1.0f;
    if (cost > 0.0f) {
        const std::vector<float> & costs = state.controller.measured_costs();
        const float known = static_cast<size_t>(width) < costs.size()
            ? costs[static_cast<size_t>(width)] : 0.0f;
        if (std::isfinite(known) && known > 0.0f &&
            cost > kChainWidthOutlierRatio * known &&
            ++state.slow_streak < kChainWidthSlowStreak) {
            cost = -1.0f;
        } else {
            state.slow_streak = 0;
        }
    }
    if (cost > 0.0f) {
        int & samples = state.samples[static_cast<size_t>(width)];
        samples = std::min(samples + 1, kChainWidthCalibrationSamples);
    }
    // The controller's clean-draft flag comes from its last observe(), so
    // the round's majority outcome is observed last (with the cost sample);
    // otherwise one arbitrary lane would drive the next exploration step.
    size_t clean = 0;
    for (size_t accepted_width : accepted) {
        clean += accepted_width >= static_cast<size_t>(width);
    }
    const bool round_clean = 2 * clean > accepted.size();
    size_t last = accepted.size();
    for (size_t lane = 0; lane < accepted.size(); ++lane) {
        if ((accepted[lane] >= static_cast<size_t>(width)) == round_clean) {
            last = lane;
            break;
        }
    }
    for (size_t lane = 0; lane < accepted.size(); ++lane) {
        if (lane == last) continue;
        state.controller.observe(static_cast<int>(accepted[lane]), width, -1.0f);
    }
    if (last < accepted.size()) {
        state.controller.observe(static_cast<int>(accepted[last]), width, cost);
    }
    for (double & trials : state.depth_trials) trials *= kChainDepthDecay;
    for (double & accepts : state.depth_accepts) accepts *= kChainDepthDecay;
    for (size_t lane = 0; lane < accepted.size(); ++lane) {
        // accepted includes the seed: candidates 1..accepted-1 passed, and
        // candidate `accepted` (if offered) was the first rejection.
        const int passed = static_cast<int>(accepted[lane]) - 1;
        for (int depth = 1; depth < width; ++depth) {
            if (depth <= passed) {
                state.depth_trials[static_cast<size_t>(depth)] += 1.0;
                state.depth_accepts[static_cast<size_t>(depth)] += 1.0;
            } else {
                state.depth_trials[static_cast<size_t>(depth)] += 1.0;
                break;
            }
        }
    }
    ++state.rounds;
    bool any_sampled = false;
    for (size_t lane = 0; lane < accepted.size(); ++lane) {
        const double lane_accepted = static_cast<double>(accepted[lane]);
        if (lane < sampled.size() && sampled[lane]) {
            state.sampled_accepted_sum += lane_accepted;
            ++state.sampled_lane_rounds;
            any_sampled = true;
        } else {
            state.greedy_accepted_sum += lane_accepted;
            ++state.greedy_lane_rounds;
        }
    }
    if (any_sampled) {
        ++state.sampled_rounds;
        state.readback_ms_sum += readback_ms;
        state.walk_ms_sum += walk_ms;
    }
    if (state.rounds % 1024 == 0) {
        const auto mean = [](double sum, double count) {
            return count > 0.0 ? sum / count : 0.0;
        };
        const double sampled_rounds =
            static_cast<double>(state.sampled_rounds);
        std::fprintf(stderr, "[parallel] adaptive width bucket=%d rounds=%lld "
                     "mean_accepted=%.2f greedy=%.2f sampled=%.2f "
                     "sampled_readback_ms=%.2f sampled_walk_ms=%.2f offers:",
                     bucket, (long long) state.rounds,
                     mean(state.greedy_accepted_sum + state.sampled_accepted_sum,
                          static_cast<double>(state.greedy_lane_rounds +
                                              state.sampled_lane_rounds)),
                     mean(state.greedy_accepted_sum,
                          static_cast<double>(state.greedy_lane_rounds)),
                     mean(state.sampled_accepted_sum,
                          static_cast<double>(state.sampled_lane_rounds)),
                     mean(state.readback_ms_sum, sampled_rounds),
                     mean(state.walk_ms_sum, sampled_rounds));
        for (int choice : chain_width_choices_) {
            // a batched bucket only tracks widths up to its own block
            if (static_cast<size_t>(choice) >= state.offers.size()) break;
            std::fprintf(stderr, " w%d=%d", choice,
                         state.offers[static_cast<size_t>(choice)]);
        }
        std::fprintf(stderr, " next=%d\n",
                     choose_chain_width(bucket));
    }
}

BatchEngine::StepResult Qwen35BatchEngine::step_chain_spec(
        const StepPlan & plan, const std::vector<uint8_t> & selected,
        PreparedChainRound & prepared_round) {
    StepResult result;
    const std::vector<StepInput> & inputs = plan.decode;
    if (!plan.prefills.empty() || selected.size() != inputs.size()) {
        result.error = "invalid fixed chain round";
        return result;
    }

    const int full_width = fixed_chain_.width;
    const int hidden = b_.w_.n_embd;
    const int n_head_kv = b_.w_.n_head_kv;
    const int n_slots = slots_.slot_count();
    const int vocab = b_.w_.n_vocab;
    static const int min_tokens = []() {
        const char * value = std::getenv("LUCE_MIN_TOKENS");
        return value ? std::max(0, std::atoi(value)) : 0;
    }();

    size_t n_proposals = 0;
    chain_ar_lanes_scratch_.clear();
    if (chain_ar_lanes_scratch_.capacity() < inputs.size()) {
        chain_ar_lanes_scratch_.reserve(inputs.size());
    }
    chain_proposal_for_input_scratch_.assign(inputs.size(), -1);
    chain_ar_for_input_scratch_.assign(inputs.size(), -1);

    for (size_t i = 0; i < inputs.size(); ++i) {
        const StepInput & input = inputs[i];
        if (selected[i]) {
            if (i >= prepared_round.drafts.size()) {
                result.error = "prepared DFlash2 chain round is incomplete";
                return result;
            }
            const PreparedChainDraft & prepared = prepared_round.drafts[i];
            if (prepared.tokens.size() < 2 ||
                prepared.tokens.size() > static_cast<size_t>(full_width) ||
                prepared.tokens.front() != input.token) {
                result.error = "prepared DFlash2 chain is invalid";
                return result;
            }
            if (chain_proposals_scratch_.size() <= n_proposals) {
                chain_proposals_scratch_.resize(n_proposals + 1);
            }
            ChainProposal & proposal = chain_proposals_scratch_[n_proposals];
            proposal.reset();
            proposal.input_index = i;
            proposal.slot = input.slot;
            proposal.tokens.assign(prepared.tokens.begin(), prepared.tokens.end());
            chain_proposal_for_input_scratch_[i] = static_cast<int>(n_proposals);
            ++n_proposals;
        } else {
            ChainArLane lane;
            lane.input_index = i;
            lane.slot = input.slot;
            lane.token = input.token;
            chain_ar_for_input_scratch_[i] =
                static_cast<int>(chain_ar_lanes_scratch_.size());
            chain_ar_lanes_scratch_.push_back(lane);
        }
    }
    if (n_proposals == 0) {
        result.error = "fixed chain round has no speculative lanes";
        return result;
    }

    struct StagedRound {
        Qwen35SlotManager & slots;
        std::vector<int32_t> & seq_lens;
        ggml_tensor * device_seq_lens;
        KvSlotResidency * kvflash;
        std::vector<uint64_t> * kvflash_uploaded_epoch;
        std::vector<int> & staged_slots;
        std::vector<std::pair<int, int>> & kvflash_staged;
        std::vector<int32_t> & saved_seq_lens;
        bool device_lengths_dirty = false;
        bool committed = false;

        StagedRound(
                Qwen35SlotManager & slots,
                std::vector<int32_t> & seq_lens,
                ggml_tensor * device_seq_lens,
                KvSlotResidency * kvflash,
                std::vector<uint64_t> * kvflash_uploaded_epoch,
                std::vector<int> & staged_slots_buf,
                std::vector<std::pair<int, int>> & kvflash_staged_buf,
                std::vector<int32_t> & saved_seq_lens_buf,
                size_t lane_count)
            : slots(slots), seq_lens(seq_lens),
              device_seq_lens(device_seq_lens),
              kvflash(kvflash),
              kvflash_uploaded_epoch(kvflash_uploaded_epoch),
              staged_slots(staged_slots_buf),
              kvflash_staged(kvflash_staged_buf),
              saved_seq_lens(saved_seq_lens_buf) {
            staged_slots.clear();
            kvflash_staged.clear();
            if (staged_slots.capacity() < lane_count) {
                staged_slots.reserve(lane_count);
            }
            if (kvflash_staged.capacity() < lane_count) {
                kvflash_staged.reserve(lane_count);
            }
            saved_seq_lens.assign(seq_lens.begin(), seq_lens.end());
        }

        ~StagedRound() {
            if (committed) return;
            for (auto it = staged_slots.rbegin();
                 it != staged_slots.rend(); ++it) {
                if (!slots.rollback_step(*it)) {
                    std::fprintf(stderr,
                        "[parallel] staged round rollback failed for slot %d\n",
                        *it);
                    std::abort();
                }
            }
            if (kvflash) {
                for (auto it = kvflash_staged.rbegin();
                     it != kvflash_staged.rend(); ++it) {
                    (void)kvflash->truncate(it->first, it->second);
                    if (kvflash_uploaded_epoch &&
                        it->first >= 0 &&
                        it->first < static_cast<int>(kvflash_uploaded_epoch->size())) {
                        (*kvflash_uploaded_epoch)[static_cast<size_t>(it->first)] = 0;
                    }
                }
            }
            seq_lens.assign(saved_seq_lens.begin(), saved_seq_lens.end());
            if (!device_lengths_dirty) return;
            ggml_backend_tensor_set(
                device_seq_lens, seq_lens.data(), 0,
                sizeof(int32_t) * seq_lens.size());
        }

        void track(int slot) { staged_slots.push_back(slot); }
        void track_kvflash(int slot, int orig_pos) {
            if (kvflash) kvflash_staged.emplace_back(slot, orig_pos);
        }
    } staged_round(
        slots_, seq_lens_, b_.cache_.paged_kv_seq_lens,
        kvflash_.get(), &kvflash_uploaded_epoch_,
        staged_round_slots_scratch_, staged_round_kvflash_scratch_,
        staged_round_seq_lens_scratch_, inputs.size());

    decode_table_deltas_.clear();

    // AR peers write their ordinary rows in the same target forward. Host
    // history and positions remain staged until every promotion succeeds.
    for (ChainArLane & lane : chain_ar_lanes_scratch_) {
        if (kvflash_) {
            const auto & s = slots_.slot(lane.slot);
            const int prompt_end = s.original_prompt_len > 0 ? s.original_prompt_len : s.prompt_len;
            std::string kerr;
            if (!kvflash_->ensure_capacity(lane.slot, s.cur_pos, 1, kerr, prompt_end)) {
                result.error = kerr;
                return result;
            }
        }
        Qwen35SlotManager::StepAppend append =
            slots_.append_token(lane.slot, lane.token);
        while (!append.ok && append.busy &&
               evict_one_gpu_prefix()) {
            append = slots_.append_token(lane.slot, lane.token);
        }
        if (!append.ok) {
            result.error = append.busy
                ? "paged KV pool exhausted during compact AR staging"
                : "compact AR K/V staging failed";
            return result;
        }
        staged_round.track(lane.slot);
        if (kvflash_) {
            kvflash_->on_tokens_written(lane.slot, append.position, append.position + 1);
            staged_round.track_kvflash(lane.slot, append.position);
            int res_tok = 0, pre_tok = 0;
            if (!kvflash_sync_slot_table(lane.slot, append.position + 1, -1, res_tok, pre_tok)) {
                result.error = "compact AR kvflash dense block-table update failed";
                return result;
            }
        } else if (append.new_block >= 0) {
            if (!block_table_delta_fits(lane.slot, append.new_block_index, 1)) {
                result.error = "compact AR block-table update failed";
                return result;
            }
            decode_table_deltas_.push_back(
                {lane.slot, append.new_block_index, append.new_block});
        }
        lane.position = append.position;
        lane.physical_row = append.physical_row;
    }

    const int spec_count = static_cast<int>(n_proposals);
    const int ar_count = static_cast<int>(chain_ar_lanes_scratch_.size());
    const int tree_bucket = chain_decode_bucket_width(spec_count);
    // prepare_chain_drafts chose the width from this bucket's controller.
    // Controllers are keyed by the verify graph bucket: the graph is built
    // for tree_bucket lanes (missing lanes are padding), so a round's cost is
    // set by the bucket and width, not by how many lanes are real.
    // A lane alone drafted the full block; a narrower round verifies its
    // leading prefix, which is the same chain truncated.
    const int tree_width = prepared_round.width;
    for (int lane_index = 0; lane_index < spec_count; ++lane_index) {
        ChainProposal & proposal =
            chain_proposals_scratch_[static_cast<size_t>(lane_index)];
        if (tree_width < 2 ||
            proposal.tokens.size() < static_cast<size_t>(tree_width)) {
            result.error = "prepared DFlash2 chain is shorter than its width";
            return result;
        }
        proposal.tokens.resize(static_cast<size_t>(tree_width));
    }
    const int tree_rows_count = tree_width * tree_bucket;
    const int total_rows = ar_count + tree_rows_count;

    int max_prefix = 1;
    for (int lane_index = 0; lane_index < spec_count; ++lane_index) {
        const ChainProposal & proposal =
            chain_proposals_scratch_[static_cast<size_t>(lane_index)];
        if (kvflash_) {
            int res_tok = 0, pre_tok = 0;
            if (!kvflash_sync_slot_table(
                    proposal.slot, slots_.slot(proposal.slot).cur_pos, -1, res_tok, pre_tok)) {
                result.error = "chain verify kvflash dense block-table upload failed";
                return result;
            }
            max_prefix = std::max(max_prefix, res_tok);
        } else {
            max_prefix = std::max(
                max_prefix, slots_.slot(proposal.slot).cur_pos);
        }
    }
    for (const ChainArLane & lane : chain_ar_lanes_scratch_) {
        const int eff = kvflash_ ? kvflash_res_tokens_[(size_t)lane.slot] : (lane.position + 1);
        max_prefix = std::max(max_prefix, eff);
    }

    int max_top_n = 0;
    if (gpu_argmax_enabled()) {
        for (int lane_index = 0; lane_index < spec_count; ++lane_index) {
            const ChainProposal & proposal =
                chain_proposals_scratch_[static_cast<size_t>(lane_index)];
            const Qwen35Slot & seq = slots_.slot(proposal.slot);
            if (seq.sampler.needs_logit_processing()) {
                max_top_n = std::max(
                    max_top_n, sample_logits_top_n(seq.sampler, vocab));
            }
        }
        for (const ChainArLane & lane : chain_ar_lanes_scratch_) {
            const Qwen35Slot & seq = slots_.slot(lane.slot);
            if (seq.sampler.needs_logit_processing()) {
                max_top_n = std::max(
                    max_top_n, sample_logits_top_n(seq.sampler, vocab));
            }
        }
    }

    bool graph_rebuilt = false;
    StepGraph * graph_ptr = acquire_paged_tree_graph(
        tree_width, tree_bucket, max_prefix, ar_count, max_top_n, graph_rebuilt);
    if (!graph_ptr) {
        result.error = "fixed chain target graph build failed";
        return result;
    }
    StepGraph & graph = *graph_ptr;

    const int real_rows = ar_count + spec_count * tree_width;
    chain_tokens_.assign(static_cast<size_t>(real_rows), 0);
    chain_parents_.assign(static_cast<size_t>(tree_rows_count), -1);
    chain_tree_sizes_.assign(static_cast<size_t>(tree_bucket), 0);
    chain_mapped_slots_.assign(static_cast<size_t>(ar_count + tree_bucket), -1);
    chain_state_slots_.assign(static_cast<size_t>(ar_count + tree_bucket), 0);
    chain_query_slots_.assign(static_cast<size_t>(total_rows), -1);
    chain_query_positions_.assign(static_cast<size_t>(total_rows), -1);
    chain_write_rows_.assign(
        static_cast<size_t>(total_rows) * n_head_kv, scratch_row_);
    chain_positions_.assign(static_cast<size_t>(4) * total_rows, 0);
    seq_lens_.assign(static_cast<size_t>(n_slots), 0);

    for (int lane_index = 0; lane_index < ar_count; ++lane_index) {
        const ChainArLane & lane = chain_ar_lanes_scratch_[static_cast<size_t>(lane_index)];
        chain_mapped_slots_[static_cast<size_t>(lane_index)] = lane.slot;
        chain_state_slots_[static_cast<size_t>(lane_index)] = lane.slot;
        chain_tokens_[static_cast<size_t>(lane_index)] = lane.token;
        chain_query_slots_[static_cast<size_t>(lane_index)] = lane.slot;
        const int ar_eff = kvflash_ ? kvflash_res_tokens_[(size_t)lane.slot] : (lane.position + 1);
        chain_query_positions_[static_cast<size_t>(lane_index)] = ar_eff - 1;
        seq_lens_[static_cast<size_t>(lane.slot)] = ar_eff;
        for (int axis = 0; axis < 3; ++axis) {
            chain_positions_[static_cast<size_t>(axis) * total_rows + lane_index] =
                lane.position + rope_delta(lane.slot);
        }
        chain_write_rows_[static_cast<size_t>(lane_index)] = lane.physical_row;
    }

    for (int lane_index = 0; lane_index < spec_count; ++lane_index) {
        const ChainProposal & proposal =
            chain_proposals_scratch_[static_cast<size_t>(lane_index)];
        const int tree_base = lane_index * tree_width;
        const int row_base = ar_count + tree_base;
        const int mapped_lane = ar_count + lane_index;
        chain_tree_sizes_[static_cast<size_t>(lane_index)] = tree_width;
        chain_mapped_slots_[static_cast<size_t>(mapped_lane)] = proposal.slot;
        chain_state_slots_[static_cast<size_t>(mapped_lane)] = proposal.slot;
        seq_lens_[static_cast<size_t>(proposal.slot)] = kvflash_
            ? kvflash_res_tokens_[static_cast<size_t>(proposal.slot)]
            : slots_.slot(proposal.slot).cur_pos;
        const int64_t slot_scratch_base =
            static_cast<int64_t>(fixed_chain_.scratch_base) +
            static_cast<int64_t>(proposal.slot) * fixed_chain_.scratch_stride;
        const int base_pos =
            slots_.slot(proposal.slot).cur_pos + rope_delta(proposal.slot);
        for (int node = 0; node < tree_width; ++node) {
            const int tree_row = tree_base + node;
            const int row = row_base + node;
            chain_tokens_[static_cast<size_t>(row)] =
                proposal.tokens[static_cast<size_t>(node)];
            chain_parents_[static_cast<size_t>(tree_row)] =
                node == 0 ? -1 : node - 1;
            chain_query_slots_[static_cast<size_t>(row)] = proposal.slot;
            const int position = base_pos + node;
            chain_positions_[static_cast<size_t>(row)] = position;
            chain_positions_[static_cast<size_t>(total_rows) + row] = position;
            chain_positions_[static_cast<size_t>(2) * total_rows + row] = position;
            chain_write_rows_[static_cast<size_t>(row)] = slot_scratch_base + node;
        }
    }
    for (int head = 1; head < n_head_kv; ++head) {
        std::memcpy(
            chain_write_rows_.data() + static_cast<size_t>(head) * total_rows,
            chain_write_rows_.data(),
            sizeof(int64_t) * static_cast<size_t>(total_rows));
    }

    const bool use_pinned_embed =
        static_cast<size_t>(total_rows) <= embed_rows_cap_;
    float * embed_dst = use_pinned_embed
        ? embed_rows_
        : (chain_embeddings_.resize(static_cast<size_t>(hidden) * total_rows),
           chain_embeddings_.data());
    if (real_rows > 0 &&
        !b_.w_.embedder.embed(chain_tokens_.data(), real_rows, embed_dst)) {
        result.error = "fixed chain embedding failed";
        return result;
    }
    if (total_rows > real_rows) {
        std::memset(
            embed_dst + static_cast<size_t>(hidden) * real_rows, 0,
            sizeof(float) * static_cast<size_t>(hidden) *
                static_cast<size_t>(total_rows - real_rows));
    }

    const bool have_top_n = max_top_n > 0 && graph.top_ids && graph.top_vals;
    const size_t top_elems = have_top_n
        ? static_cast<size_t>(max_top_n) * static_cast<size_t>(total_rows)
        : 0;
    const size_t stage_bytes =
        sizeof(int32_t) * (chain_positions_.size() + chain_parents_.size() +
                           chain_tree_sizes_.size() + chain_mapped_slots_.size() +
                           chain_state_slots_.size() + chain_query_slots_.size() +
                           chain_query_positions_.size() + seq_lens_.size() +
                           static_cast<size_t>(total_rows) + top_elems) +
        sizeof(int64_t) * chain_write_rows_.size() +
        sizeof(float) * top_elems +
        decode_table_deltas_.size() * 64 + 4096;
    target_io_stage_.reserve(b_.target_backend_, stage_bytes);
    target_io_stage_.reset();

    if (use_pinned_embed) {
        ggml_backend_tensor_set_async(
            b_.target_backend_, graph.inp_embed, embed_dst, 0,
            sizeof(float) * static_cast<size_t>(hidden) * total_rows);
    } else {
        ggml_backend_tensor_set(
            graph.inp_embed, embed_dst, 0,
            sizeof(float) * static_cast<size_t>(hidden) * total_rows);
    }
    target_io_stage_.set(
        b_.target_backend_, graph.positions, chain_positions_.data(), 0,
        sizeof(int32_t) * chain_positions_.size());
    target_io_stage_.set(
        b_.target_backend_, graph.parent_ids, chain_parents_.data(), 0,
        sizeof(int32_t) * chain_parents_.size());
    target_io_stage_.set(
        b_.target_backend_, graph.tree_sizes, chain_tree_sizes_.data(), 0,
        sizeof(int32_t) * chain_tree_sizes_.size());
    if (detail::target_paged_tree_active_slots_need_upload(graph)) {
        target_io_stage_.set(
            b_.target_backend_, graph.active_slot_ids, chain_mapped_slots_.data(), 0,
            sizeof(int32_t) * chain_mapped_slots_.size());
    }
    target_io_stage_.set(
        b_.target_backend_, graph.state_slot_ids, chain_state_slots_.data(), 0,
        sizeof(int32_t) * chain_state_slots_.size());
    target_io_stage_.set(
        b_.target_backend_, graph.paged_query_seq_ids, chain_query_slots_.data(), 0,
        sizeof(int32_t) * chain_query_slots_.size());
    if (graph.paged_query_positions) {
        target_io_stage_.set(
            b_.target_backend_, graph.paged_query_positions,
            chain_query_positions_.data(), 0,
            sizeof(int32_t) * chain_query_positions_.size());
    }
    target_io_stage_.set(
        b_.target_backend_, graph.kv_write_rows, chain_write_rows_.data(), 0,
        sizeof(int64_t) * chain_write_rows_.size());
    for (const PendingBlockDelta & d : decode_table_deltas_) {
        upload_block_table_delta(
            d.slot, d.block_index, &d.block_id, 1, &target_io_stage_);
    }
    target_io_stage_.set(
        b_.target_backend_, b_.cache_.paged_kv_seq_lens, seq_lens_.data(), 0,
        sizeof(int32_t) * seq_lens_.size());
    staged_round.device_lengths_dirty = true;
    // A batched verify of two or more lanes may split k in its MMQ calls
    // (ggml_backend_cuda_set_mmq_splitk_scope): not bit-exact against the
    // unsplit sum, which a batch of concurrent requests never was. A single
    // lane keeps the unsplit kernels. The launches happen inside
    // graph_compute, so the scope closes after it.
    ggml_backend_cuda_set_mmq_splitk_scope(spec_count >= 2);
    const ggml_status verify_status =
        ggml_backend_graph_compute(b_.target_backend_, graph.gf);
    ggml_backend_cuda_set_mmq_splitk_scope(false);
    if (verify_status != GGML_STATUS_SUCCESS) {
        ggml_backend_synchronize(b_.target_backend_);
        result.error = "fixed chain target compute failed";
        return result;
    }

    const size_t argmax_bytes = sizeof(int32_t) * static_cast<size_t>(total_rows);
    readback_batch_.clear();
    chain_posterior_.resize(static_cast<size_t>(total_rows));
    readback_batch_.add(
        graph.argmax_tokens, 0, argmax_bytes, chain_posterior_.data());
    if (have_top_n) {
        top_ids_buf_.resize(top_elems);
        top_vals_buf_.resize(top_elems);
        readback_batch_.add(
            graph.top_ids, 0, sizeof(int32_t) * top_elems, top_ids_buf_.data());
        readback_batch_.add(
            graph.top_vals, 0, sizeof(float) * top_elems, top_vals_buf_.data());
    }
    readback_batch_.execute(b_.target_backend_, readback_stage_);
    const int32_t * posterior_ptr = chain_posterior_.data();
    const int32_t * top_ids_ptr = have_top_n ? top_ids_buf_.data() : nullptr;
    const float * top_vals_ptr = have_top_n ? top_vals_buf_.data() : nullptr;

    // Sampled lanes verify by the single-lane sampled walk over their own
    // rows (sampled_verify.h); greedy lanes keep the argmax prefix.
    // Lanes with GPU top_n candidates verify directly from the compact top-N
    // readback, falling back to full-row
    // logits D2H only when top_n cannot settle a row or the sampler needs
    // full-vocab access (e.g. pure top_p without top_k).
    const size_t lane_floats =
        static_cast<size_t>(tree_width) * static_cast<size_t>(vocab);
    chain_top_lanes_scratch_.clear();
    chain_full_lanes_scratch_.clear();
    for (int lane_index = 0; lane_index < spec_count; ++lane_index) {
        ChainProposal & proposal =
            chain_proposals_scratch_[static_cast<size_t>(lane_index)];
        const SamplerCfg & cfg = slots_.slot(proposal.slot).sampler;
        if (!cfg.needs_logit_processing()) continue;
        proposal.is_sampled = true;
        if (have_top_n && sample_logits_top_n(cfg, vocab) > 0) {
            chain_top_lanes_scratch_.push_back(lane_index);
        } else {
            chain_full_lanes_scratch_.push_back(lane_index);
        }
    }
    double readback_ms = 0.0;
    double walk_ms = 0.0;
    if (!chain_top_lanes_scratch_.empty()) {
        const auto t_top0 = std::chrono::steady_clock::now();
        chain_top_fallback_scratch_.assign(chain_top_lanes_scratch_.size(), 0);
        const auto run_top_walk = [&](int k) {
            const int lane_index = chain_top_lanes_scratch_[static_cast<size_t>(k)];
            ChainProposal & proposal =
                chain_proposals_scratch_[static_cast<size_t>(lane_index)];
            Qwen35Slot & seq = slots_.slot(proposal.slot);
            const auto saved_rng = seq.rng;
            std::vector<int32_t> & history =
                chain_verify_history_scratch_[static_cast<size_t>(proposal.slot)];
            seq.copy_penalty_history(history);
            const int generated = seq.generated_tokens();
            const int row_base = ar_count + lane_index * tree_width;
            const SampledVerifyWalk w = sampled_verify_walk_draws(
                [&](int row, const SamplerCfg & round,
                    const std::vector<int32_t> & h, std::mt19937_64 & r) {
                    const size_t off =
                        static_cast<size_t>(row_base + row) *
                        static_cast<size_t>(max_top_n);
                    return sample_logits_top(
                        top_vals_ptr + off, top_ids_ptr + off,
                        max_top_n, vocab, round, h.data(), h.size(), r);
                },
                tree_width, proposal.tokens.data(), seq.sampler, history,
                seq.rng,
                [&](int32_t token, int position) {
                    return token_is_eos(token) &&
                           generated + position < min_tokens;
                });
            if (w.accepted <= 0) {
                seq.rng = saved_rng;
                chain_top_fallback_scratch_[static_cast<size_t>(k)] = 1;
            } else {
                proposal.walk = w;
                proposal.verified = static_cast<size_t>(w.accepted);
            }
        };
        if (chain_top_lanes_scratch_.size() >= 2) {
            if (!chain_sampled_pool_) {
                chain_sampled_pool_ = std::make_unique<BlockingRowPool>();
            }
            chain_sampled_pool_->run_custom(
                static_cast<int>(chain_top_lanes_scratch_.size()), run_top_walk);
        } else {
            run_top_walk(0);
        }
        for (size_t k = 0; k < chain_top_lanes_scratch_.size(); ++k) {
            if (chain_top_fallback_scratch_[k]) {
                chain_full_lanes_scratch_.push_back(chain_top_lanes_scratch_[k]);
            }
        }
        walk_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_top0).count();
    }
    if (!chain_full_lanes_scratch_.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t floats = chain_full_lanes_scratch_.size() * lane_floats;
        if (chain_sampled_rows_.size() < floats) {
            chain_sampled_rows_.resize(floats);
        }
        readback_batch_.clear();
        for (size_t k = 0; k < chain_full_lanes_scratch_.size(); ++k) {
            ChainProposal & proposal =
                chain_proposals_scratch_[static_cast<size_t>(chain_full_lanes_scratch_[k])];
            const int row_base = ar_count + chain_full_lanes_scratch_[k] * tree_width;
            proposal.sampled_rows = chain_sampled_rows_.data() + k * lane_floats;
            readback_batch_.add(
                graph.logits,
                static_cast<size_t>(row_base) * static_cast<size_t>(vocab) *
                    sizeof(float),
                sizeof(float) * lane_floats,
                chain_sampled_rows_.data() + k * lane_floats);
        }
        readback_batch_.execute(
            b_.target_backend_, readback_stage_, nullptr,
            /*already_synced_compute=*/true);
        const auto t1 = std::chrono::steady_clock::now();
        // Lanes are independent (own rows, sampler, RNG and history), so
        // their walks run in parallel, except a lane whose sampler may take
        // a GPU path: that one runs here, on the thread that owns the
        // device. Each walk extends a copy of its slot's penalty history;
        // commit_step appends the kept tokens below. A draw the min-token
        // floor would replace ends the walk, so the floor rewrites it once,
        // as the pending token.
        const auto walk = [&](int k) {
            ChainProposal & proposal =
                chain_proposals_scratch_[static_cast<size_t>(
                    chain_full_lanes_scratch_[static_cast<size_t>(k)])];
            Qwen35Slot & seq = slots_.slot(proposal.slot);
            std::vector<int32_t> & history =
                chain_verify_history_scratch_[static_cast<size_t>(proposal.slot)];
            seq.copy_penalty_history(history);
            const int generated = seq.generated_tokens();
            proposal.walk = sampled_verify_walk(
                proposal.sampled_rows, vocab, tree_width,
                proposal.tokens.data(), seq.sampler, history, seq.rng,
                [&](int32_t token, int position) {
                    return token_is_eos(token) &&
                           generated + position < min_tokens;
                });
            proposal.verified = static_cast<size_t>(proposal.walk.accepted);
        };
        chain_pooled_scratch_.clear();
        chain_on_thread_scratch_.clear();
        for (size_t k = 0; k < chain_full_lanes_scratch_.size(); ++k) {
            const ChainProposal & proposal =
                chain_proposals_scratch_[static_cast<size_t>(chain_full_lanes_scratch_[k])];
            const bool host_only = sample_logits_host_only(
                slots_.slot(proposal.slot).sampler, vocab);
            (host_only ? chain_pooled_scratch_ : chain_on_thread_scratch_).push_back(
                static_cast<int>(k));
        }
        if (chain_pooled_scratch_.size() >= 2) {
            if (!chain_sampled_pool_) {
                chain_sampled_pool_ = std::make_unique<BlockingRowPool>();
            }
            chain_sampled_pool_->run_custom(
                static_cast<int>(chain_pooled_scratch_.size()),
                [&](int j) { walk(chain_pooled_scratch_[static_cast<size_t>(j)]); });
        } else {
            for (int k : chain_pooled_scratch_) walk(k);
        }
        for (int k : chain_on_thread_scratch_) walk(k);
        const auto t2 = std::chrono::steady_clock::now();
        readback_ms +=
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        walk_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
    }

    for (int lane_index = 0; lane_index < spec_count; ++lane_index) {
        ChainProposal & proposal =
            chain_proposals_scratch_[static_cast<size_t>(lane_index)];
        const int row_base = ar_count + lane_index * tree_width;
        const int32_t * lane_posterior =
            posterior_ptr + static_cast<size_t>(row_base);
        if (!proposal.is_sampled) {
            proposal.verified = chain_verified_prefix(
                proposal.tokens, lane_posterior,
                static_cast<size_t>(tree_width));
        }
        size_t accepted = proposal.verified;
        const int room =
            slots_.max_context() - slots_.slot(proposal.slot).cur_pos;
        accepted = std::min(accepted, static_cast<size_t>(std::max(0, room)));
        if (accepted == 0) {
            result.error = "fixed chain accepted path is empty";
            return result;
        }
        proposal.accepted = chain_min_tokens_safe_prefix(
            proposal.tokens.data(), accepted,
            slots_.slot(proposal.slot).generated_tokens(), min_tokens,
            [&](int32_t token) { return token_is_eos(token); });
        if (proposal.accepted == 0) {
            result.error = "fixed chain min-token clamp removed the root";
            return result;
        }
    }

    chain_accepted_prefixes_.assign(static_cast<size_t>(tree_bucket), 0);
    chain_commit_slots_.assign(static_cast<size_t>(tree_bucket), -1);
    chain_commit_rows_.assign(static_cast<size_t>(tree_rows_count), -1);
    chain_feature_commit_rows_.assign(static_cast<size_t>(total_rows), -1);
    const int feature_cap = b_.cache_.target_feat_cap;

    for (int lane_index = 0; lane_index < ar_count; ++lane_index) {
        const ChainArLane & lane =
            chain_ar_lanes_scratch_[static_cast<size_t>(lane_index)];
        chain_feature_commit_rows_[static_cast<size_t>(lane_index)] =
            lane.slot * feature_cap + lane.position % feature_cap;
    }

    for (int lane_index = 0; lane_index < spec_count; ++lane_index) {
        ChainProposal & proposal =
            chain_proposals_scratch_[static_cast<size_t>(lane_index)];
        if (kvflash_) {
            const auto & s = slots_.slot(proposal.slot);
            const int prompt_end = s.original_prompt_len > 0 ? s.original_prompt_len : s.prompt_len;
            std::string kerr;
            if (!kvflash_->ensure_capacity(
                    proposal.slot, s.cur_pos,
                    static_cast<int>(proposal.accepted), kerr, prompt_end)) {
                result.error = kerr;
                return result;
            }
        }
        bool append_ok = slots_.append_tokens_into(
            proposal.slot, proposal.tokens.data(),
            static_cast<int>(proposal.accepted), proposal.append);
        while (!append_ok && proposal.append.busy &&
               evict_one_gpu_prefix()) {
            append_ok = slots_.append_tokens_into(
                proposal.slot, proposal.tokens.data(),
                static_cast<int>(proposal.accepted), proposal.append);
        }
        const Qwen35SlotManager::StepAppend & append = proposal.append;
        if (!append.ok ||
            append.physical_rows.size() != proposal.accepted) {
            result.error = append.busy
                ? "paged KV pool exhausted during chain staging"
                : "accepted chain K/V staging failed";
            return result;
        }
        staged_round.track(proposal.slot);
        if (!kvflash_ && !block_table_delta_fits(
                proposal.slot, append.first_new_block,
                append.new_blocks.size())) {
            result.error = "accepted chain block-table update failed";
            return result;
        }

        chain_accepted_prefixes_[static_cast<size_t>(lane_index)] =
            static_cast<int32_t>(proposal.accepted);
        chain_commit_slots_[static_cast<size_t>(lane_index)] = proposal.slot;
        for (size_t depth = 0; depth < proposal.accepted; ++depth) {
            const int flat = lane_index * tree_width + static_cast<int>(depth);
            const int graph_row = ar_count + flat;
            chain_commit_rows_[static_cast<size_t>(flat)] =
                append.physical_rows[depth];
            chain_feature_commit_rows_[static_cast<size_t>(graph_row)] =
                proposal.slot * feature_cap +
                (append.position + static_cast<int>(depth)) % feature_cap;
        }
        proposal.seq_len =
            append.position + static_cast<int>(proposal.accepted);
    }

    // Previous step's commit_io_stage_ copies already finished before the
    // verify ggml_backend_synchronize() above, so resetting here is race-free.
    size_t commit_table_bytes = 0;
    if (kvflash_) {
        const size_t per_slot_bytes =
            ((static_cast<size_t>(
                  kvflash_->budget_chunks() * kvflash_->blocks_per_chunk() + 8) *
              sizeof(int32_t) + 63) & ~size_t(63));
        commit_table_bytes = static_cast<size_t>(spec_count) * per_slot_bytes;
    } else {
        for (int lane_index = 0; lane_index < spec_count; ++lane_index) {
            const ChainProposal & proposal =
                chain_proposals_scratch_[static_cast<size_t>(lane_index)];
            if (!proposal.append.new_blocks.empty()) {
                commit_table_bytes +=
                    ((proposal.append.new_blocks.size() * sizeof(int32_t) + 63) &
                     ~size_t(63));
            }
        }
    }
    const size_t commit_stage_bytes =
        sizeof(int32_t) * (chain_accepted_prefixes_.size() + chain_commit_slots_.size() +
                           chain_feature_commit_rows_.size() + seq_lens_.size()) +
        sizeof(int64_t) * chain_commit_rows_.size() +
        commit_table_bytes + 1024;
    commit_io_stage_.reserve(b_.target_backend_, commit_stage_bytes);
    commit_io_stage_.reset();

    commit_io_stage_.set(
        b_.target_backend_, graph.accepted_prefixes,
        chain_accepted_prefixes_.data(), 0,
        sizeof(int32_t) * chain_accepted_prefixes_.size());
    commit_io_stage_.set(
        b_.target_backend_, graph.commit_slot_ids,
        chain_commit_slots_.data(), 0,
        sizeof(int32_t) * chain_commit_slots_.size());
    commit_io_stage_.set(
        b_.target_backend_, graph.commit_rows,
        chain_commit_rows_.data(), 0,
        sizeof(int64_t) * chain_commit_rows_.size());
    commit_io_stage_.set(
        b_.target_backend_, graph.feature_commit_rows,
        chain_feature_commit_rows_.data(), 0,
        sizeof(int32_t) * chain_feature_commit_rows_.size());
    // Tree commit kernels run on gdn-replay-log's dedicated commit_stream,
    // which does not implicitly order after b_.target_backend_'s non-blocking
    // stream; sync once so all four uploaded index tables are visible.
    ggml_backend_synchronize(b_.target_backend_);

    const size_t n_delta = b_.cache_.ssm_state.size();
    if (n_delta == 0 || graph.delta_captures.size() != n_delta ||
        b_.cache_.conv_state.size() != n_delta ||
        !graph.tree_features || !b_.cache_.target_feat) {
        result.error = "fixed chain capture set is incomplete";
        return result;
    }
    chain_replay_logs_.clear();
    chain_states_.clear();
    chain_conv_inputs_.clear();
    chain_conv_states_.clear();
    chain_replay_logs_.reserve(n_delta);
    chain_states_.reserve(n_delta);
    chain_conv_inputs_.reserve(n_delta);
    chain_conv_states_.reserve(n_delta);
    for (size_t layer = 0; layer < n_delta; ++layer) {
        const DeltaNetCapture & capture = graph.delta_captures[layer];
        if (!capture.replay_log || !capture.conv_input ||
            !b_.cache_.ssm_state[layer] ||
            !b_.cache_.conv_state[layer]) {
            result.error = "fixed chain layer capture is incomplete";
            return result;
        }
        chain_replay_logs_.push_back(capture.replay_log);
        chain_states_.push_back(b_.cache_.ssm_state[layer]);
        chain_conv_inputs_.push_back(capture.conv_input);
        chain_conv_states_.push_back(b_.cache_.conv_state[layer]);
    }

    chain_caches_.clear();
    chain_caches_.reserve(b_.cache_.attn_k.size() + b_.cache_.attn_v.size());
    for (ggml_tensor * tensor : b_.cache_.attn_k) {
        if (tensor) chain_caches_.push_back(tensor);
    }
    for (ggml_tensor * tensor : b_.cache_.attn_v) {
        if (tensor) chain_caches_.push_back(tensor);
    }
    if (chain_caches_.empty()) {
        result.error = "fixed chain K/V cache set is empty";
        return result;
    }

    // Validate from the host copies just uploaded (no read-back) and commit
    // with one launch per kind. A refused preflight changes nothing, so the
    // device-validated transaction then runs as before.
    bool committed = false;
    if (static_cast<int64_t>(chain_accepted_prefixes_.size()) ==
            ggml_nelements(graph.accepted_prefixes) &&
        static_cast<int64_t>(chain_commit_slots_.size()) ==
            ggml_nelements(graph.commit_slot_ids) &&
        static_cast<int64_t>(chain_commit_rows_.size()) ==
            ggml_nelements(graph.commit_rows) &&
        static_cast<int64_t>(chain_feature_commit_rows_.size()) ==
            ggml_nelements(graph.feature_commit_rows)) {
        committed = ggml_backend_cuda_tree_commit_transaction_host(
            chain_caches_.data(), static_cast<int>(chain_caches_.size()),
            graph.tree_features, b_.cache_.target_feat,
            graph.feature_commit_rows,
            chain_replay_logs_.data(), chain_states_.data(),
            chain_conv_inputs_.data(), chain_conv_states_.data(),
            static_cast<int>(n_delta),
            graph.commit_rows, graph.accepted_prefixes,
            graph.commit_slot_ids,
            fixed_chain_.scratch_base, fixed_chain_.scratch_stride,
            chain_commit_rows_.data(), chain_accepted_prefixes_.data(),
            chain_commit_slots_.data(), chain_feature_commit_rows_.data());
        static std::atomic<bool> warned{false};
        if (!committed && !warned.exchange(true)) {
            std::fprintf(stderr,
                "[qwen35] host-validated commit preflight refused; "
                "using the device-validated commit transaction\n");
        }
    }
    if (!committed &&
        !ggml_backend_cuda_tree_commit_transaction(
            chain_caches_.data(), static_cast<int>(chain_caches_.size()),
            graph.tree_features, b_.cache_.target_feat,
            graph.feature_commit_rows,
            chain_replay_logs_.data(), chain_states_.data(),
            chain_conv_inputs_.data(), chain_conv_states_.data(),
            static_cast<int>(n_delta),
            graph.commit_rows, graph.accepted_prefixes,
            graph.commit_slot_ids,
            fixed_chain_.scratch_base, fixed_chain_.scratch_stride)) {
        result.error = "fixed chain commit preflight failed";
        return result;
    }

    for (int lane_index = 0; lane_index < spec_count; ++lane_index) {
        const ChainProposal & proposal =
            chain_proposals_scratch_[static_cast<size_t>(lane_index)];
        if (kvflash_) {
            kvflash_->on_tokens_written(
                proposal.slot, proposal.append.position, proposal.seq_len);
            int res_tok = 0, pre_tok = 0;
            if (!kvflash_sync_slot_table(
                    proposal.slot, proposal.seq_len, -1, res_tok, pre_tok,
                    &commit_io_stage_)) {
                std::fprintf(stderr,
                    "[parallel] validated chain kvflash dense block-table upload failed\n");
                std::abort();
            }
            seq_lens_[static_cast<size_t>(proposal.slot)] = res_tok;
        } else {
            if (!upload_block_table_delta(
                    proposal.slot, proposal.append.first_new_block,
                    proposal.append.new_blocks.data(),
                    proposal.append.new_blocks.size(),
                    &commit_io_stage_)) {
                std::fprintf(stderr,
                    "[parallel] validated chain block-table upload failed\n");
                std::abort();
            }
            seq_lens_[static_cast<size_t>(proposal.slot)] = proposal.seq_len;
        }
    }
    commit_io_stage_.set(
        b_.target_backend_, b_.cache_.paged_kv_seq_lens, seq_lens_.data(), 0,
        sizeof(int32_t) * seq_lens_.size());

    for (const StepInput & input : inputs) {
        slots_.commit_step(input.slot);
    }
    staged_round.committed = true;
    for (int lane_index = 0; lane_index < spec_count; ++lane_index) {
        ChainProposal & proposal =
            chain_proposals_scratch_[static_cast<size_t>(lane_index)];
        const int row_base = ar_count + lane_index * tree_width;
        const int graph_row = row_base + static_cast<int>(proposal.accepted) - 1;
        if (proposal.is_sampled) {
            // The walk's draw at the kept tip, or one fresh draw from the
            // tip's row (via GPU top_n or host logits) with the committed history.
            Qwen35Slot & seq = slots_.slot(proposal.slot);
            const auto hist = seq.penalty_history_view();
            const int32_t next = sampled_verify_next(
                proposal.walk, proposal.tokens.data(),
                static_cast<int>(proposal.accepted), [&](int row) -> int32_t {
                    if (proposal.sampled_rows) {
                        return sample_logits(
                            proposal.sampled_rows +
                                static_cast<size_t>(row) *
                                    static_cast<size_t>(vocab),
                            vocab, seq.sampler, hist.data, hist.size, seq.rng);
                    }
                    if (have_top_n) {
                        const size_t off =
                            static_cast<size_t>(row_base + row) *
                            static_cast<size_t>(max_top_n);
                        const int32_t t = sample_logits_top(
                            top_vals_ptr + off, top_ids_ptr + off,
                            max_top_n, vocab, seq.sampler,
                            hist.data, hist.size, seq.rng);
                        if (t >= 0) return t;
                    }
                    if ((int)logits_buf_.size() < vocab) {
                        logits_buf_.resize(static_cast<size_t>(vocab));
                    }
                    ggml_backend_tensor_get(
                        graph.logits, logits_buf_.data(),
                        static_cast<size_t>(row_base + row) *
                            static_cast<size_t>(vocab) * sizeof(float),
                        sizeof(float) * static_cast<size_t>(vocab));
                    return sample_logits(
                        logits_buf_.data(), vocab, seq.sampler,
                        hist.data, hist.size, seq.rng);
                });
            proposal.pending = b_.apply_min_tokens_floor(
                next, seq.generated_tokens(),
                static_cast<size_t>(graph_row) * static_cast<size_t>(vocab) *
                    sizeof(float),
                graph.logits);
        } else {
            proposal.pending = sample_graph_row(
                proposal.slot, graph_row,
                posterior_ptr[static_cast<size_t>(graph_row)], logits_buf_,
                graph.logits, top_ids_ptr, top_vals_ptr, have_top_n ? max_top_n : 0);
        }
        if (proposal.pending < 0) {
            ggml_backend_synchronize(b_.target_backend_);
            result.error = "fixed chain sampling failed";
            return result;
        }
    }
    for (int lane_index = 0; lane_index < ar_count; ++lane_index) {
        ChainArLane & lane =
            chain_ar_lanes_scratch_[static_cast<size_t>(lane_index)];
        lane.pending = sample_graph_row(
            lane.slot, lane_index,
            posterior_ptr[static_cast<size_t>(lane_index)], logits_buf_,
            graph.logits, top_ids_ptr, top_vals_ptr, have_top_n ? max_top_n : 0);
        if (lane.pending < 0) {
            ggml_backend_synchronize(b_.target_backend_);
            result.error = "compact AR sampling failed";
            return result;
        }
    }

    if (adaptive_chain_width_) {
        std::vector<size_t> & accepted = chain_accepted_scratch_;
        std::vector<uint8_t> & sampled = chain_sampled_scratch_;
        accepted.clear();
        sampled.clear();
        // Model acceptance, not the committed length: the room and
        // min-token clamps are serving policy, not rejections.
        for (int lane_index = 0; lane_index < spec_count; ++lane_index) {
            const ChainProposal & proposal =
                chain_proposals_scratch_[static_cast<size_t>(lane_index)];
            accepted.push_back(proposal.verified);
            sampled.push_back(proposal.is_sampled ? 1 : 0);
        }
        const double step_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - chain_round_t0_).count();
        // Rounds with AR peers or a fresh graph still teach acceptance, but
        // their time is not the cost of this width at this lane count.
        observe_chain_width(tree_bucket, tree_width, accepted, sampled,
                            ar_count == 0 && !graph_rebuilt ? step_ms : -1.0,
                            readback_ms, walk_ms);
    }

    result.decode.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        DecodeOutput output;
        output.slot = inputs[i].slot;
        if (selected[i]) {
            ChainProposal & proposal =
                chain_proposals_scratch_[static_cast<size_t>(
                    chain_proposal_for_input_scratch_[i])];
            output.token = proposal.pending;
            output.committed_tokens.assign(
                proposal.tokens.begin() + 1,
                proposal.tokens.begin() + proposal.accepted);
            output.spec_offered = static_cast<int>(proposal.tokens.size());
            output.spec_accepted = static_cast<int>(proposal.verified);
        } else {
            output.token =
                chain_ar_lanes_scratch_[static_cast<size_t>(
                    chain_ar_for_input_scratch_[i])].pending;
        }
        result.decode.push_back(std::move(output));
    }
    return result;
}

BatchEngine::StepResult Qwen35BatchEngine::step(const StepPlan & plan) {
    StepResult result;
    std::vector<DecodeOutput> & decode_outputs = result.decode;
    std::vector<PrefillOutput> & prefill_outputs = result.prefills;
    const std::vector<StepInput> & inputs = plan.decode;
    const int n_slots = slots_.slot_count();

    tr_pushed_slots_scratch_.clear();
    auto fail_step = [&](const std::string & error) {
        for (int s : tr_pushed_slots_scratch_) {
            slots_.pop_prefill_token(s);
        }
        tr_pushed_slots_scratch_.clear();
        result.decode.clear();
        result.prefills.clear();
        result.error = error;
        return std::move(result);
    };

    if (kvflash_ && !kvflash_->k2_ws_healthy()) {
        result.state_clean = false;
        return fail_step("kvflash K2 workspace poisoned by prior device failure");
    }

    int planned_prefill_tokens = 0;
    const StepPlanLimits limits = step_plan_limits((int)inputs.size());
    if (const char * err = validate_step_plan(
            plan, slots_, limits, b_.w_.n_vocab, step_scratch_, &planned_prefill_tokens)) {
        return fail_step(err);
    }
    if (inputs.empty() && plan.prefills.empty()) return result;

    const Qwen35RoctxMetadata service_round_metadata{
        static_cast<int>(inputs.size()),
        -1,
        planned_prefill_tokens,
        static_cast<int>(plan.prefills.size()),
        -1,
        -1,
    };
    const Qwen35RoctxRange roctx_service_round(
        "qwen35.service_round", service_round_metadata);

    select_chain_lanes(plan, chain_lanes_);
    const bool has_chain_lane = std::any_of(
        chain_lanes_.begin(), chain_lanes_.end(),
        [](uint8_t selected) { return selected != 0; });
    if (has_chain_lane) {
        chain_round_t0_ = std::chrono::steady_clock::now();
        if (prepare_chain_drafts(inputs, chain_lanes_, prepared_chain_round_scratch_)) {
            return step_chain_spec(plan, chain_lanes_, prepared_chain_round_scratch_);
        }
    }

    const TargetWeights & w = b_.w_;
    const int hidden = w.n_embd;
    const int n_head_kv = w.n_head_kv;

    decode_outputs.reserve(inputs.size());
    prefill_outputs.reserve(plan.prefills.size());
    output_rows_.clear();
    live_tokens_.clear();
    live_positions_.clear();
    live_physical_rows_.clear();
    live_slot_ids_.clear();
    output_rows_.reserve(inputs.size());
    live_tokens_.reserve(inputs.size());
    live_positions_.reserve(inputs.size());
    live_physical_rows_.reserve(inputs.size());
    live_slot_ids_.reserve(inputs.size());

    // Checked above against step_plan_limits(), so this always holds.
    if ((size_t)planned_prefill_tokens +
            (size_t)chain_decode_bucket_width((int)inputs.size()) >
        embed_rows_cap_) {
        result.state_clean = true;
        return fail_step("step exceeds the input embedding rows");
    }

    // A failure before the compute (staging, graph build or alloc OOM) undoes
    // the appends, so the scheduler can shed prefills and keep the decoders.
    // Once KVFlash residency mutates (evictions/recalls), state_clean is false.
    // Declared before staged_rollback so staged_rollback rewinds slots_/pool_
    // first and kvflash_rollback then truncates KvSlotResidency chunks to match.
    struct KvFlashStagedGuard {
        KvSlotResidency * kvf;
        std::vector<std::pair<int, int>> & entries;
        explicit KvFlashStagedGuard(KvSlotResidency * kvf,
                                    std::vector<std::pair<int, int>> & buf)
            : kvf(kvf), entries(buf) {
            entries.clear();
        }
        void record(int slot, int pos0) { if (kvf) entries.emplace_back(slot, pos0); }
        void commit() { entries.clear(); }
        ~KvFlashStagedGuard() {
            if (!kvf) return;
            for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
                (void)kvf->truncate(it->first, it->second);
            }
        }
    } kvflash_rollback{kvflash_.get(), kvflash_rollback_scratch_};
    BatchSlotManager::StagedAppends staged_rollback(
        slots_, staged_decode_scratch_, staged_prefill_scratch_,
        inputs.size(), plan.prefills.size());
    decode_table_deltas_.clear();
    bool kvflash_mutated = false;

    int max_kv_len = 1;
    for (const StepInput & in : inputs) {
        DecodeOutput out;
        out.slot = in.slot;
        out.failed = true;
        int compact_row = -1;
        if (kvflash_) {
            const auto & s = slots_.slot(in.slot);
            const int prompt_end = s.original_prompt_len > 0 ? s.original_prompt_len : s.prompt_len;
            const uint64_t ep_before = kvflash_->epoch(in.slot);
            std::string kerr;
            if (!kvflash_->ensure_capacity(in.slot, s.cur_pos, 1, kerr, prompt_end)) {
                if (kvflash_->epoch(in.slot) != ep_before) kvflash_mutated = true;
                if (!kvflash_->k2_ws_healthy()) {
                    // Fail-closed: a peer coarse row could not be safely hidden; abort
                    // the whole step so no earlier staged victim runs on a partial row.
                    result.error = kerr;
                    result.state_clean = false;
                    return result;
                }
                out.error = kerr;
                decode_outputs.push_back(std::move(out));
                output_rows_.push_back(compact_row);
                continue;
            }
            if (kvflash_->epoch(in.slot) != ep_before) kvflash_mutated = true;
        }
        Qwen35SlotManager::StepAppend app =
            slots_.append_token(in.slot, in.token);
        while (!app.ok && app.busy &&
               evict_one_gpu_prefix()) {
            app = slots_.append_token(in.slot, in.token);
        }
        if (!app.ok) {
            out.error = app.busy
                ? "paged KV pool exhausted during decode; raise "
                  "--kv-pool-tokens or lower --max-ctx/--max-concurrency"
                : "decode K/V append failed";
            decode_outputs.push_back(std::move(out));
            output_rows_.push_back(compact_row);
            continue;
        }
        if (kvflash_) {
            kvflash_->on_tokens_written(in.slot, app.position, app.position + 1);
            kvflash_mutated = true;
            int res_tok = 0, pre_tok = 0;
            if (!kvflash_sync_slot_table(in.slot, app.position + 1, -1, res_tok, pre_tok)) {
                slots_.rollback_step(in.slot);
                kvflash_->truncate(in.slot, app.position);
                out.error = "kvflash decode dense block-table upload failed";
                decode_outputs.push_back(std::move(out));
                output_rows_.push_back(compact_row);
                continue;
            }
        } else if (app.new_block >= 0) {
            if (!block_table_delta_fits(in.slot, app.new_block_index, 1)) {
                slots_.rollback_step(in.slot);
                out.error = "decode block-table entry exceeds device capacity";
                decode_outputs.push_back(std::move(out));
                output_rows_.push_back(compact_row);
                continue;
            }
            decode_table_deltas_.push_back(
                {in.slot, app.new_block_index, app.new_block});
        }
        staged_rollback.decode(in.slot);
        kvflash_rollback.record(in.slot, app.position);
        compact_row = (int)live_tokens_.size();
        live_tokens_.push_back(in.token);
        live_positions_.push_back(app.position);
        live_physical_rows_.push_back(app.physical_row);
        live_slot_ids_.push_back(in.slot);
        const int eff_kv_len = kvflash_ ? kvflash_res_tokens_[(size_t)in.slot] : (app.position + 1);
        max_kv_len = std::max(max_kv_len, eff_kv_len);
        out.failed = false;
        decode_outputs.push_back(std::move(out));
        output_rows_.push_back(compact_row);
    }

    size_t n_staged_prefills = 0;
    staged_plan_idx_scratch_.clear();
    deferred_prefill_slots_scratch_.clear();
    failed_prefill_outputs_scratch_.clear();
    if (staged_plan_idx_scratch_.capacity() < plan.prefills.size()) {
        staged_plan_idx_scratch_.reserve(plan.prefills.size());
    }
    int staged_rows = 0;
    const bool tr_qcap_active = kvflash_ && b_.cache_.q_cap_all &&
        kvflash_->config().recall_chunks > 0 &&
        b_.kvflash_prefill_reselect_ == 5 && kvflash_think_rewind_n_ > 0;
    // Stage CapturingThink lanes contiguously first at offsets [0..k-1] so regular
    // prefills cannot separate them beyond q_cap_all_tokens, and defer them when an
    // ArmedAtR lane with an empty q_buf will claim q_cap_all in this step.
    prefill_order_scratch_.clear();
    if (prefill_order_scratch_.capacity() < plan.prefills.size()) {
        prefill_order_scratch_.reserve(plan.prefills.size());
    }
    bool armed_needs_qcap = false;
    const int q_cap_max_stage = tr_qcap_active ? b_.cache_.q_cap_all_tokens : 0;
    if (tr_qcap_active) {
        for (size_t pi = 0; pi < plan.prefills.size(); ++pi) {
            const int slot = plan.prefills[pi].slot;
            if (slot >= 0 && slot < (int)kvflash_tr_slots_.size() &&
                kvflash_tr_slots_[(size_t)slot].phase == TrPhase::CapturingThink) {
                prefill_order_scratch_.push_back(pi);
            }
        }
        for (size_t pi = 0; pi < plan.prefills.size(); ++pi) {
            const int slot = plan.prefills[pi].slot;
            const bool is_think = slot >= 0 && slot < (int)kvflash_tr_slots_.size() &&
                kvflash_tr_slots_[(size_t)slot].phase == TrPhase::CapturingThink;
            if (!is_think) {
                prefill_order_scratch_.push_back(pi);
                if (slot >= 0 && slot < (int)kvflash_tr_slots_.size() &&
                    slots_.is_prefilling(slot)) {
                    const ThinkRewindSlot & tr = kvflash_tr_slots_[(size_t)slot];
                    const Qwen35Slot & seq = slots_.slot(slot);
                    if (tr.phase == TrPhase::ArmedAtR && tr.q_buf.empty() &&
                        seq.cur_pos + plan.prefills[pi].max_tokens > seq.prompt_len - q_cap_max_stage) {
                        armed_needs_qcap = true;
                    }
                }
            }
        }
    } else {
        for (size_t pi = 0; pi < plan.prefills.size(); ++pi) prefill_order_scratch_.push_back(pi);
    }
    bool armed_commit_claimed = false;
    int think_staged = 0;
    const int live_count = (int)live_tokens_.size();
    for (size_t oi = 0; oi < prefill_order_scratch_.size(); ++oi) {
        const size_t pi = prefill_order_scratch_[oi];
        const PrefillSlice & slice = plan.prefills[pi];
        const bool is_think = tr_qcap_active && slice.slot >= 0 &&
            slice.slot < (int)kvflash_tr_slots_.size() &&
            kvflash_tr_slots_[(size_t)slice.slot].phase == TrPhase::CapturingThink;
        if (is_think && (armed_needs_qcap || think_staged >= q_cap_max_stage)) {
            deferred_prefill_slots_scratch_.push_back(slice.slot);
            continue;
        }
        const int slice_max = slice.max_tokens;
        const size_t failed_before = failed_prefill_outputs_scratch_.size();
        const bool allow_defer_score =
            live_count > 0 || n_staged_prefills > 0 || (oi + 1 < prefill_order_scratch_.size());
        if (prefills_scratch_.size() <= n_staged_prefills) {
            prefills_scratch_.resize(n_staged_prefills + 1);
        }
        PrefillStage & prefill = prefills_scratch_[n_staged_prefills];
        stage_prefill_chunk(
            slice.slot, slice_max,
            embed_rows_ + (size_t)w.n_embd * staged_rows,
            failed_prefill_outputs_scratch_, prefill,
            &kvflash_mutated, tr_qcap_active ? &armed_commit_claimed : nullptr,
            allow_defer_score);
        if (prefill.deferred) {
            deferred_prefill_slots_scratch_.push_back(slice.slot);
            continue;
        }
        if (!prefill.ready) {
            if (kvflash_ && !kvflash_->k2_ws_healthy()) {
                // An undrained GPU transfer poisoned the shared KVFlash workspace;
                // abort the step cleanly rather than submitting further GPU work.
                result.state_clean = false;
                return fail_step("kvflash gpu workspace poisoned during prefill staging");
            }
            if (failed_prefill_outputs_scratch_.size() > failed_before) {
                // stage_prefill_chunk already recorded an isolated per-slot
                // failure; keep unrelated live decode/prefill lanes running.
                continue;
            }
            fail_prefill(
                slice.slot, failed_prefill_outputs_scratch_,
                "prefill made no progress despite reserved capacity",
                "prefill scheduler made no progress");
            result.state_clean = !kvflash_mutated;
            return fail_step("selected prefill work made no progress");
        }
        staged_rollback.prefill(slice.slot, prefill.chunk);
        kvflash_rollback.record(slice.slot, prefill.kv_pos);
        if (prefill.tr_pushed) {
            tr_pushed_slots_scratch_.push_back(slice.slot);
            ++think_staged;
        }
        staged_rows += prefill.chunk;
        ++n_staged_prefills;
        staged_plan_idx_scratch_.push_back(pi);
    }

    if (live_count == 0 && n_staged_prefills == 0) {
        for (PrefillOutput & fout : failed_prefill_outputs_scratch_) {
            prefill_outputs.push_back(std::move(fout));
        }
        for (int dslot : deferred_prefill_slots_scratch_) {
            PrefillOutput dout;
            dout.slot = dslot;
            dout.status = PrefillOutput::Status::advanced;
            dout.token = -1;
            prefill_outputs.push_back(std::move(dout));
        }
        staged_rollback.commit();
        kvflash_rollback.commit();
        return result;
    }

    const bool with_decode = live_count > 0;
    const int decode_bucket = with_decode
        ? chain_decode_bucket_width(live_count)
        : 0;

    dec_tokens_.assign((size_t)decode_bucket, 0);
    dec_rows_.assign((size_t)decode_bucket * n_head_kv, scratch_row_);
    active_slot_ids_.assign((size_t)decode_bucket, -1);
    state_slot_ids_.assign((size_t)decode_bucket, 0);
    seq_lens_.assign((size_t)n_slots, 0);
    for (int row = 0; row < live_count; ++row) {
        dec_tokens_[(size_t)row] = live_tokens_[(size_t)row];
        const int pos = live_positions_[(size_t)row];
        const int lslot = live_slot_ids_[(size_t)row];
        active_slot_ids_[(size_t)row] = lslot;
        state_slot_ids_[(size_t)row] = lslot;
        seq_lens_[(size_t)lslot] = kvflash_ ? kvflash_res_tokens_[(size_t)lslot] : (pos + 1);
        for (int h = 0; h < n_head_kv; ++h) {
            dec_rows_[(size_t)h * decode_bucket + row] =
                live_physical_rows_[(size_t)row];
        }
    }

    int n_prefill = 0;
    int n_commits = 0;
    prefill_segments_.clear();
    if (prefill_segments_.capacity() < n_staged_prefills) {
        prefill_segments_.reserve(n_staged_prefills);
    }
    for (size_t i = 0; i < n_staged_prefills; ++i) {
        const PrefillStage & prefill = prefills_scratch_[i];
        const int slot = plan.prefills[staged_plan_idx_scratch_[i]].slot;
        prefill_segments_.push_back({n_prefill, prefill.chunk, slot});
        n_prefill += prefill.chunk;
        n_commits += prefill.commit ? 1 : 0;
        max_kv_len = std::max(max_kv_len, prefill.res_tokens);
        seq_lens_[(size_t)slot] = prefill.res_tokens;
    }
    const DenseBatchShape shape = plan_dense_batch_shape(
        live_count, n_prefill, n_commits);
    const bool with_prefill = shape.with_prefill;
    const int n_total = shape.n_total;
    const Qwen35RoctxMetadata roctx_metadata{
        live_count, decode_bucket, n_prefill, (int)prefill_segments_.size(),
        n_total, max_kv_len};
    const Qwen35RoctxRange roctx_step("qwen35.concurrent_step", roctx_metadata);
    const int gather_rows = shape.gather_rows;

    const int vocab = w.n_vocab;
    int max_top_n = 0;
    if (gpu_argmax_enabled()) {
        for (int row = 0; row < live_count; ++row) {
            const SamplerCfg & cfg = slots_.slot(live_slot_ids_[(size_t)row]).sampler;
            if (cfg.needs_logit_processing()) {
                max_top_n = std::max(max_top_n, sample_logits_top_n(cfg, vocab));
            }
        }
        for (size_t i = 0; i < n_staged_prefills; ++i) {
            if (!prefills_scratch_[i].commit) continue;
            const SamplerCfg & cfg = slots_.slot(plan.prefills[staged_plan_idx_scratch_[i]].slot).sampler;
            if (cfg.needs_logit_processing()) {
                max_top_n = std::max(max_top_n, sample_logits_top_n(cfg, vocab));
            }
        }
    }

    int m4_seg_idx = -1;
    int m4_q_start = -1;
    int m4_q_count = 0;
    bool m4_think_multi = false;
    m4_think_captured_scratch_.assign(n_staged_prefills, 0);
    if (with_prefill && tr_qcap_active) {
        const int q_cap_max = b_.cache_.q_cap_all_tokens;
        // Priority order for q_cap_all (single-segment hardware buffer):
        //   1. ArmedAtR lane committing its final prompt slice with empty q_buf
        //      (at most one such lane is staged per step, guaranteeing prompt-tail
        //      queries before sampling token 0 / possible immediate EOS).
        //   2. Any other ArmedAtR lane in the prompt tail with empty q_buf.
        //   3. CapturingThink lane with the fewest think queries so far.
        //   4. Any other ArmedAtR lane in the prompt tail with fewest q_buf rows.
        int best_think_q = std::numeric_limits<int>::max();
        int armed_prio = 0;  // 2 = committing+empty, 1 = in_tail+empty
        size_t best_armed_q = std::numeric_limits<size_t>::max();
        for (size_t i = 0; i < n_staged_prefills; ++i) {
            const int slot = plan.prefills[staged_plan_idx_scratch_[i]].slot;
            const ThinkRewindSlot & tr = kvflash_tr_slots_[(size_t)slot];
            if (prefill_segments_[i].n_tokens <= 0) continue;
            if (tr.phase == TrPhase::ArmedAtR) {
                const Qwen35Slot & seq = slots_.slot(slot);
                const bool in_tail = seq.cur_pos > seq.prompt_len - q_cap_max;
                if (prefills_scratch_[i].commit && tr.q_buf.empty() && armed_prio < 2) {
                    armed_prio = 2;
                    m4_seg_idx = (int)i;
                    m4_q_count = std::min(prefill_segments_[i].n_tokens, q_cap_max);
                    m4_q_start = prefill_segments_[i].token_offset + prefill_segments_[i].n_tokens - m4_q_count;
                } else if (in_tail && tr.q_buf.empty() && armed_prio < 1) {
                    armed_prio = 1;
                    m4_seg_idx = (int)i;
                    m4_q_count = std::min(prefill_segments_[i].n_tokens, q_cap_max);
                    m4_q_start = prefill_segments_[i].token_offset + prefill_segments_[i].n_tokens - m4_q_count;
                } else if (in_tail && armed_prio == 0 && tr.q_buf.size() < best_armed_q) {
                    best_armed_q = tr.q_buf.size();
                    m4_seg_idx = (int)i;
                    m4_q_count = std::min(prefill_segments_[i].n_tokens, q_cap_max);
                    m4_q_start = prefill_segments_[i].token_offset + prefill_segments_[i].n_tokens - m4_q_count;
                }
            } else if (tr.phase == TrPhase::CapturingThink && armed_prio == 0) {
                if (tr.think_q_count < best_think_q) {
                    best_think_q = tr.think_q_count;
                    m4_seg_idx = (int)i;
                    m4_q_count = 1;
                    m4_q_start = prefill_segments_[i].token_offset + prefill_segments_[i].n_tokens - 1;
                }
            }
        }
        if (armed_prio == 0 && best_think_q < std::numeric_limits<int>::max() && m4_seg_idx >= 0) {
            // Capture every concurrent CapturingThink lane whose 1-token offset fits
            // inside q_cap_max in one pass so C=2..10 slots do not starve each other
            // of think queries under round-robin.
            int span_lo = m4_q_start;
            int span_hi = m4_q_start + 1;
            m4_think_captured_scratch_[(size_t)m4_seg_idx] = 1;
            for (size_t i = 0; i < n_staged_prefills; ++i) {
                if ((int)i == m4_seg_idx || prefill_segments_[i].n_tokens <= 0) continue;
                const int slot = plan.prefills[staged_plan_idx_scratch_[i]].slot;
                const ThinkRewindSlot & tr = kvflash_tr_slots_[(size_t)slot];
                if (tr.phase != TrPhase::CapturingThink) continue;
                const int tok_off = prefill_segments_[i].token_offset + prefill_segments_[i].n_tokens - 1;
                const int new_lo = std::min(span_lo, tok_off);
                const int new_hi = std::max(span_hi, tok_off + 1);
                if (new_hi - new_lo <= q_cap_max) {
                    span_lo = new_lo;
                    span_hi = new_hi;
                    m4_think_captured_scratch_[i] = 1;
                }
            }
            m4_q_start = span_lo;
            m4_q_count = span_hi - span_lo;
            m4_think_multi = true;
        }
    }

    int launch_kv_len = max_kv_len;
    if (b_.cache_.paged_block_table && b_.cache_.paged_block_table->ne[0] > 0) {
        const int64_t table_cap =
            b_.cache_.paged_block_table->ne[0] * PAGED_BLOCK_SIZE;
        const int64_t logical_cap =
            std::min<int64_t>(b_.cache_.max_ctx, table_cap);
        if (logical_cap >= 1 && logical_cap <= INT32_MAX) {
            const int64_t req_kv = std::min<int64_t>(
                std::max<int64_t>(1, max_kv_len), logical_cap);
            launch_kv_len = static_cast<int>(
                std::min<int64_t>(((req_kv + 255) / 256) * 256, logical_cap));
        }
    }
    TargetStepCacheKey & skey = target_step_key_scratch_;
    skey.w = &w;
    skey.cache = &b_.cache_;
    skey.backend = b_.target_backend_;
    skey.n_tokens = with_prefill ? n_total : decode_bucket;
    skey.with_mask = false;
    skey.capture = fixed_chain_ready_;
    skey.capture_delta_intermediate = false;
    skey.fa_window = 0;
    skey.logits_tail_rows = 0;
    skey.kq_stride_pad = b_.cfg_.kq_stride_pad;
    skey.kvflash_mask = false;
    skey.capture_qk = with_prefill && (m4_seg_idx >= 0);
    skey.paged_attention = true;
    skey.n_seqs = with_prefill ? (with_decode ? decode_bucket : 1) : decode_bucket;
    skey.seq_slot = 0;
    skey.paged_max_kv_len = launch_kv_len;
    skey.n_prefill_tokens = with_prefill ? n_prefill : 0;
    skey.prefill_segments.clear();
    if (with_prefill) {
        if (skey.prefill_segments.capacity() < prefill_segments_.size()) {
            skey.prefill_segments.reserve(prefill_segments_.size());
        }
        for (const QwenPrefillSegment & seg : prefill_segments_) {
            skey.prefill_segments.emplace_back(seg.seq_slot, seg.n_tokens);
        }
    }
    skey.n_logits_rows = with_prefill ? gather_rows : 0;
    skey.compact_slots = with_prefill ? with_decode : true;
    skey.top_n = max_top_n;
    skey.capture_q_all = with_prefill && (m4_seg_idx >= 0);
    skey.capture_q_all_start = with_prefill ? m4_q_start : -1;
    skey.capture_q_all_count = with_prefill ? m4_q_count : 0;

    auto try_acquire_step = [&]() -> StepGraph * {
        return target_step_sg_cache_.acquire_or_build(
            skey, b_.target_backend_,
            [&](StepGraph & cand_sg) {
                if (with_prefill) {
                    return build_target_step(
                        cand_sg, w, b_.cache_, b_.target_backend_,
                        /*kv_start=*/0, /*n_tokens=*/n_total,
                        /*with_mask=*/false, /*capture=*/fixed_chain_ready_,
                        /*capture_delta_intermediate=*/false,
                        /*fa_window=*/0, /*logits_tail_rows=*/0,
                        b_.cfg_.kq_stride_pad,
                        /*capture_moe_router=*/false,
                        /*kvflash_mask=*/false,
                        /*capture_qk=*/m4_seg_idx >= 0,
                        /*paged_attention=*/true,
                        /*n_seqs=*/with_decode ? decode_bucket : 1,
                        /*seq_slot=*/0,
                        /*paged_max_kv_len=*/launch_kv_len,
                        /*n_prefill_tokens=*/n_prefill,
                        prefill_segments_.data(), (int)prefill_segments_.size(),
                        gather_rows,
                        /*compact_slots=*/with_decode,
                        /*top_n=*/max_top_n,
                        /*keep_base_ssm_state=*/false,
                        /*single_replay_slot_ids=*/nullptr,
                        /*capture_q_all=*/m4_seg_idx >= 0,
                        m4_q_start, m4_q_count);
                }
                return build_target_step(
                    cand_sg, w, b_.cache_, b_.target_backend_,
                    /*kv_start=*/0, /*n_tokens=*/decode_bucket,
                    /*with_mask=*/false, /*capture=*/fixed_chain_ready_,
                    /*capture_delta_intermediate=*/false,
                    /*fa_window=*/0, /*logits_tail_rows=*/0,
                    b_.cfg_.kq_stride_pad,
                    /*capture_moe_router=*/false,
                    /*kvflash_mask=*/false,
                    /*capture_qk=*/false,
                    /*paged_attention=*/true,
                    /*n_seqs=*/decode_bucket,
                    /*seq_slot=*/0,
                    /*paged_max_kv_len=*/launch_kv_len,
                    /*n_prefill_tokens=*/0,
                    /*prefill_segments=*/nullptr,
                    /*n_prefill_segments=*/0,
                    /*n_logits_rows=*/0,
                    /*compact_slots=*/true,
                    /*top_n=*/max_top_n);
            });
    };
    StepGraph * sg_ptr = try_acquire_step();
    if (!sg_ptr) {
        dflash2_selector_cache_.release();
        batch_draft_graph_cache_.release_all();
        paged_tree_sg_cache_.release_all();
        sg_ptr = try_acquire_step();
    }
    if (!sg_ptr || !sg_ptr->kv_write_rows ||
        (fixed_chain_ready_ && !sg_ptr->target_feat_rows) ||
        (with_prefill &&
         (!sg_ptr->paged_query_seq_ids || !sg_ptr->paged_query_positions ||
          !sg_ptr->logits_row_indices))) {
        result.state_clean = !kvflash_mutated;
        return fail_step("packed prefill/decode graph build failed");
    }
    StepGraph & sg = *sg_ptr;

    // The prompt rows are already in place (stage_prefill_chunk). Only embed
    // the live decode rows and zero-fill any padding rows in the bucket.
    if (with_decode) {
        float * dec_embed = embed_rows_ + (size_t)hidden * n_prefill;
        if (!w.embedder.embed(dec_tokens_.data(), live_count, dec_embed)) {
            result.state_clean = !kvflash_mutated;
            return fail_step("decode embedding failed");
        }
        if (decode_bucket > live_count) {
            std::memset(
                dec_embed + (size_t)hidden * live_count, 0,
                sizeof(float) * (size_t)hidden *
                    static_cast<size_t>(decode_bucket - live_count));
        }
    }

    const int decode_row0 = shape.decode_row0;
    const int argmax_rows = shape.argmax_rows;
    const bool have_top_n = max_top_n > 0 && sg.top_ids && sg.top_vals;
    const size_t top_elems = have_top_n
        ? (size_t)max_top_n * (size_t)argmax_rows : 0;
    size_t block_table_stage_bytes = 0;
    if (!kvflash_) {
        block_table_stage_bytes += decode_table_deltas_.size() * 64;
        for (size_t i = 0; i < n_staged_prefills; ++i) {
            const PrefillStage & prefill = prefills_scratch_[i];
            if (!prefill.new_blocks.empty()) {
                block_table_stage_bytes +=
                    ((prefill.new_blocks.size() * sizeof(int32_t) + 63) & ~size_t(63));
            }
        }
    }
    const size_t stage_bytes =
        sizeof(int32_t) * ((size_t)4 * n_total + (size_t)n_total +
                           (with_prefill ? (size_t)2 * n_total + (size_t)gather_rows : 0) +
                           (with_decode ? (size_t)2 * decode_bucket : 0) +
                           seq_lens_.size()) +
        sizeof(int64_t) * (size_t)n_total * n_head_kv +
        block_table_stage_bytes + 4096;
    target_io_stage_.reserve(b_.target_backend_, stage_bytes);
    target_io_stage_.reset();

    ggml_backend_tensor_set_async(
        b_.target_backend_, sg.inp_embed, embed_rows_, 0,
        sizeof(float) * (size_t)hidden * n_total);

    pos_buf_.assign((size_t)4 * n_total, 0);
    int token_offset = 0;
    for (size_t i = 0; i < n_staged_prefills; ++i) {
        const PrefillStage & prefill = prefills_scratch_[i];
        if (prefill.positions.empty()) {
            fill_qwen35_mrope_positions(
                pos_buf_.data(), n_total, token_offset,
                prefill.kv_pos, prefill.chunk);
        } else {
            for (int axis = 0; axis < 4; ++axis) {
                std::copy_n(prefill.positions.data() + (size_t)axis * prefill.chunk, prefill.chunk,
                            pos_buf_.data() + (size_t)axis * n_total + token_offset);
            }
        }
        token_offset += prefill.chunk;
    }
    if (with_decode) {
        for (int row = 0; row < live_count; ++row) {
            // Rotary positions run ahead of KV positions after an image.
            const int pos = live_positions_[(size_t)row] +
                rope_delta(live_slot_ids_[(size_t)row]);
            const int packed_row = n_prefill + row;
            pos_buf_[(size_t)0 * n_total + packed_row] = pos;
            pos_buf_[(size_t)1 * n_total + packed_row] = pos;
            pos_buf_[(size_t)2 * n_total + packed_row] = pos;
        }
    }
    target_io_stage_.set(
        b_.target_backend_, sg.positions, pos_buf_.data(), 0,
        sizeof(int32_t) * pos_buf_.size());

    if (fixed_chain_ready_) {
        const int cap = b_.cache_.target_feat_cap;
        const int dead_row = cap * n_slots;
        feature_rows_.assign(static_cast<size_t>(n_total), dead_row);
        token_offset = 0;
        for (size_t i = 0; i < n_staged_prefills; ++i) {
            const PrefillStage & prefill = prefills_scratch_[i];
            const int slot = plan.prefills[staged_plan_idx_scratch_[i]].slot;
            for (int row = 0; row < prefill.chunk; ++row) {
                feature_rows_[static_cast<size_t>(token_offset + row)] =
                    slot * cap + (prefill.kv_pos + row) % cap;
            }
            token_offset += prefill.chunk;
        }
        for (int row = 0; row < live_count; ++row) {
            const int slot = live_slot_ids_[static_cast<size_t>(row)];
            feature_rows_[static_cast<size_t>(n_prefill + row)] =
                slot * cap +
                live_positions_[static_cast<size_t>(row)] % cap;
        }
        target_io_stage_.set(
            b_.target_backend_, sg.target_feat_rows,
            feature_rows_.data(), 0,
            sizeof(int32_t) * feature_rows_.size());
    }

    rows_buf_.resize((size_t)n_total * n_head_kv);
    token_offset = 0;
    for (size_t i = 0; i < n_staged_prefills; ++i) {
        const PrefillStage & prefill = prefills_scratch_[i];
        std::memcpy(
            rows_buf_.data() + token_offset, prefill.rows.data(),
            sizeof(int64_t) * static_cast<size_t>(prefill.chunk));
        token_offset += prefill.chunk;
    }
    if (decode_bucket > 0) {
        std::memcpy(
            rows_buf_.data() + n_prefill, dec_rows_.data(),
            sizeof(int64_t) * static_cast<size_t>(decode_bucket));
    }
    for (int h = 1; h < n_head_kv; ++h) {
        std::memcpy(
            rows_buf_.data() + (size_t)h * n_total, rows_buf_.data(),
            sizeof(int64_t) * static_cast<size_t>(n_total));
    }
    target_io_stage_.set(
        b_.target_backend_, sg.kv_write_rows, rows_buf_.data(), 0,
        sizeof(int64_t) * rows_buf_.size());

    if (with_prefill) {
        query_slot_ids_.assign((size_t)n_total, -1);
        query_positions_.assign((size_t)n_total, -1);
        logits_rows_.clear();
        if (logits_rows_.capacity() < (size_t)gather_rows) {
            logits_rows_.reserve((size_t)gather_rows);
        }
        token_offset = 0;
        for (size_t i = 0; i < n_staged_prefills; ++i) {
            const PrefillStage & prefill = prefills_scratch_[i];
            const int slot = plan.prefills[staged_plan_idx_scratch_[i]].slot;
            for (int row = 0; row < prefill.chunk; ++row) {
                query_slot_ids_[(size_t)(token_offset + row)] = slot;
                query_positions_[(size_t)(token_offset + row)] =
                    prefill.prefix_res_tokens + row;
            }
            if (prefill.commit) {
                logits_rows_.push_back(token_offset + prefill.chunk - 1);
            }
            token_offset += prefill.chunk;
        }
        for (int row = 0; row < live_count; ++row) {
            const int lslot = live_slot_ids_[(size_t)row];
            query_slot_ids_[(size_t)(n_prefill + row)] = lslot;
            query_positions_[(size_t)(n_prefill + row)] =
                kvflash_ ? (kvflash_res_tokens_[(size_t)lslot] - 1)
                         : live_positions_[(size_t)row];
        }
        for (int row = 0; row < decode_bucket; ++row) {
            logits_rows_.push_back(n_prefill + row);
        }
        if (logits_rows_.empty()) {
            logits_rows_.push_back(n_total - 1);
        }
        target_io_stage_.set(
            b_.target_backend_, sg.paged_query_seq_ids,
            query_slot_ids_.data(), 0,
            sizeof(int32_t) * query_slot_ids_.size());
        target_io_stage_.set(
            b_.target_backend_, sg.paged_query_positions,
            query_positions_.data(), 0,
            sizeof(int32_t) * query_positions_.size());
        target_io_stage_.set(
            b_.target_backend_, sg.logits_row_indices,
            logits_rows_.data(), 0,
            sizeof(int32_t) * logits_rows_.size());
    }
    if (with_decode) {
        target_io_stage_.set(
            b_.target_backend_, sg.active_slot_ids,
            active_slot_ids_.data(), 0,
            sizeof(int32_t) * active_slot_ids_.size());
        target_io_stage_.set(
            b_.target_backend_, sg.state_slot_ids,
            state_slot_ids_.data(), 0,
            sizeof(int32_t) * state_slot_ids_.size());
    }
    // Commit block-table deltas only after graph build and embeddings succeed,
    // so any earlier clean failure leaves device state untouched.
    if (!kvflash_) {
        for (const PendingBlockDelta & d : decode_table_deltas_) {
            upload_block_table_delta(
                d.slot, d.block_index, &d.block_id, 1, &target_io_stage_);
        }
        for (size_t i = 0; i < n_staged_prefills; ++i) {
            const PrefillStage & prefill = prefills_scratch_[i];
            upload_block_table_delta(
                plan.prefills[staged_plan_idx_scratch_[i]].slot,
                prefill.first_new_block,
                prefill.new_blocks.data(), prefill.new_blocks.size(),
                &target_io_stage_);
        }
    }
    target_io_stage_.set(
        b_.target_backend_, b_.cache_.paged_kv_seq_lens,
        seq_lens_.data(), 0, sizeof(int32_t) * seq_lens_.size());

    staged_rollback.commit();
    kvflash_rollback.commit();
    tr_pushed_slots_scratch_.clear();
    ggml_status st = GGML_STATUS_FAILED;
    {
        const Qwen35RoctxRange roctx_compute(
            "qwen35.graph_compute", roctx_metadata);
        st = ggml_backend_graph_compute(b_.target_backend_, sg.gf);
    }
    if (st != GGML_STATUS_SUCCESS) {
        // The pinned embedding rows may still be in flight.
        ggml_backend_synchronize(b_.target_backend_);
        return fail_step("packed prefill/decode compute failed");
    }

    readback_batch_.clear();
    argmax_buf_.resize((size_t)argmax_rows);
    readback_batch_.add(
        sg.argmax_tokens, 0, sizeof(int32_t) * (size_t)argmax_rows,
        argmax_buf_.data());
    if (have_top_n) {
        top_ids_buf_.resize(top_elems);
        top_vals_buf_.resize(top_elems);
        readback_batch_.add(
            sg.top_ids, 0, sizeof(int32_t) * top_elems, top_ids_buf_.data());
        readback_batch_.add(
            sg.top_vals, 0, sizeof(float) * top_elems, top_vals_buf_.data());
    }
    {
        const Qwen35RoctxRange roctx_sync(
            "qwen35.argmax_readback", roctx_metadata);
        readback_batch_.execute(b_.target_backend_, readback_stage_);
    }
    const int32_t * argmax_ptr = argmax_buf_.data();
    const int32_t * top_ids_ptr = have_top_n ? top_ids_buf_.data() : nullptr;
    const float * top_vals_ptr = have_top_n ? top_vals_buf_.data() : nullptr;

    // Batch sampled rows: try GPU top_n first, then copy any remaining full
    // logits rows asynchronously with one sync and sample host-only rows in
    // parallel.
    need_full_scratch_.clear();
    for (size_t oi = 0; oi < inputs.size(); ++oi) {
        DecodeOutput & out = decode_outputs[oi];
        if (out.failed) continue;
        slots_.commit_step(out.slot);
        const int row = decode_row0 + output_rows_[oi];
        Qwen35Slot & seq = slots_.slot(out.slot);
        if (!seq.sampler.needs_logit_processing()) {
            out.token = b_.apply_min_tokens_floor(
                argmax_ptr[(size_t)row], seq.generated_tokens(),
                (size_t)row * (size_t)vocab * sizeof(float));
            continue;
        }
        if (have_top_n) {
            const auto hist = seq.penalty_history_view();
            const int32_t t = sample_logits_top(
                top_vals_ptr + (size_t)row * (size_t)max_top_n,
                top_ids_ptr + (size_t)row * (size_t)max_top_n,
                max_top_n, vocab, seq.sampler, hist.data, hist.size, seq.rng);
            if (t >= 0) {
                out.token = b_.apply_min_tokens_floor(
                    t, seq.generated_tokens(),
                    (size_t)row * (size_t)vocab * sizeof(float));
                continue;
            }
        }
        need_full_scratch_.push_back({true, oi, out.slot, row, -1});
    }

    if (m4_think_multi && m4_q_count > 0 && b_.cache_.q_cap_all &&
        !b_.cache_.attn_k.empty() && b_.kvflash_prefill_reselect_ == 5 &&
        kvflash_think_rewind_n_ > 0) {
        const int T = b_.cache_.q_cap_all_tokens;
        const int nq = std::min(m4_q_count, T);
        const size_t planes_n = (size_t)b_.cache_.attn_k.size() * (size_t)b_.w_.n_head;
        const size_t hd = (size_t)b_.w_.n_embd_head_k;
        const size_t qsize = planes_n * hd;
        const auto rd = kvflash_q_cap_all_read((size_t)T, hd, planes_n, (size_t)nq);
        std::vector<float> packed(planes_n * (size_t)nq * hd);
        ggml_backend_tensor_get_2d(
            b_.cache_.q_cap_all, packed.data(), 0,
            rd.size, rd.n_copies, rd.stride_tensor, rd.stride_data);
        std::vector<float> q_rows;
        kvflash_regroup_queries(packed, planes_n, (size_t)nq, hd, q_rows);
        for (size_t i = 0; i < n_staged_prefills; ++i) {
            if (!m4_think_captured_scratch_[i]) continue;
            const int slot = plan.prefills[staged_plan_idx_scratch_[i]].slot;
            const int rel = (prefill_segments_[i].token_offset + prefill_segments_[i].n_tokens - 1) - m4_q_start;
            if (slot >= 0 && slot < (int)kvflash_tr_slots_.size() &&
                kvflash_tr_slots_[(size_t)slot].phase == TrPhase::CapturingThink &&
                rel >= 0 && rel < nq) {
                auto & tr = kvflash_tr_slots_[(size_t)slot];
                const auto base = q_rows.begin() + (ptrdiff_t)((size_t)rel * qsize);
                tr.q_buf.insert(tr.q_buf.end(), base, base + (ptrdiff_t)qsize);
            }
        }
    }

    int commit_row = 0;
    for (size_t i = 0; i < n_staged_prefills; ++i) {
        const int slot = plan.prefills[staged_plan_idx_scratch_[i]].slot;
        PrefillOutput out;
        out.slot = slot;
        const PrefixCaptureTicket capture = slots_.slot(slot).pending_capture;
        if (!m4_think_multi && (int)i == m4_seg_idx && m4_q_count > 0 && b_.cache_.q_cap_all &&
            !b_.cache_.attn_k.empty()) {
            const int T = b_.cache_.q_cap_all_tokens;
            const int nq = std::min(m4_q_count, T);
            const size_t planes_n = (size_t)b_.cache_.attn_k.size() * (size_t)b_.w_.n_head;
            const size_t hd = (size_t)b_.w_.n_embd_head_k;
            const auto rd = kvflash_q_cap_all_read((size_t)T, hd, planes_n, (size_t)nq);
            std::vector<float> packed(planes_n * (size_t)nq * hd);
            ggml_backend_tensor_get_2d(
                b_.cache_.q_cap_all, packed.data(), 0,
                rd.size, rd.n_copies, rd.stride_tensor, rd.stride_data);
            std::vector<float> q_rows;
            kvflash_regroup_queries(packed, planes_n, (size_t)nq, hd, q_rows);
            if (b_.kvflash_prefill_reselect_ == 5 && kvflash_think_rewind_n_ > 0 &&
                slot < (int)kvflash_tr_slots_.size() &&
                (kvflash_tr_slots_[(size_t)slot].phase == TrPhase::ArmedAtR ||
                 kvflash_tr_slots_[(size_t)slot].phase == TrPhase::CapturingThink)) {
                auto & tr = kvflash_tr_slots_[(size_t)slot];
                if (tr.phase == TrPhase::ArmedAtR) {
                    kvflash_q_tail_append(tr.q_buf, q_rows, planes_n * hd, T);
                } else {
                    tr.q_buf.insert(tr.q_buf.end(), q_rows.begin(), q_rows.end());
                }
            }
        }
        const bool tr_active = kvflash_ && kvflash_think_rewind_n_ > 0 &&
            b_.kvflash_prefill_reselect_ == 5 &&
            slot < (int)kvflash_tr_slots_.size() &&
            (kvflash_tr_slots_[(size_t)slot].phase == TrPhase::ArmedAtR ||
             kvflash_tr_slots_[(size_t)slot].phase == TrPhase::CapturingThink);
        if (capture.valid() &&
            slots_.slot(slot).cur_pos == capture.checkpoint.tokens) {
            PrefixStoreEvent ev = capture_prefix(slot, capture);
            slots_.slot(slot).pending_capture = {};
            if (tr_active && capture.checkpoint.tokens > kvflash_tr_slots_[(size_t)slot].r_pos) {
                // Defer publishing Pass-1 captures past R until TF-Rewind resolves:
                // publish on KeepPass1, or re-arm pending_capture on Rewound so Pass 2
                // overwrites the reserved slot with clean post-recall KV + recurrent state.
                kvflash_tr_slots_[(size_t)slot].pass1_capture = std::move(ev);
            } else {
                out.prefix_store = std::move(ev);
            }
        }
        if (prefills_scratch_[i].commit) {
            out.status = PrefillOutput::Status::completed;
            Qwen35Slot & seq = slots_.slot(slot);
            if (!seq.sampler.needs_logit_processing()) {
                out.token = b_.apply_min_tokens_floor(
                    argmax_ptr[(size_t)commit_row], seq.generated_tokens(),
                    (size_t)commit_row * (size_t)vocab * sizeof(float));
            } else {
                int32_t t = -1;
                if (have_top_n) {
                    const auto hist = seq.penalty_history_view();
                    t = sample_logits_top(
                        top_vals_ptr + (size_t)commit_row * (size_t)max_top_n,
                        top_ids_ptr + (size_t)commit_row * (size_t)max_top_n,
                        max_top_n, vocab, seq.sampler, hist.data, hist.size, seq.rng);
                }
                if (t >= 0) {
                    out.token = b_.apply_min_tokens_floor(
                        t, seq.generated_tokens(),
                        (size_t)commit_row * (size_t)vocab * sizeof(float));
                } else {
                    need_full_scratch_.push_back(
                        {false, prefill_outputs.size(), slot, commit_row, -1});
                }
            }
            ++commit_row;
            if (!tr_active) {
                slots_.commit_prefill(slot);
            }
        }
        prefill_outputs.push_back(std::move(out));
    }

    if (!need_full_scratch_.empty()) {
        chain_sampled_rows_.resize(need_full_scratch_.size() * (size_t)vocab);
        readback_batch_.clear();
        for (size_t k = 0; k < need_full_scratch_.size(); ++k) {
            readback_batch_.add(
                sg.logits,
                (size_t)need_full_scratch_[k].logits_row * (size_t)vocab * sizeof(float),
                sizeof(float) * (size_t)vocab,
                chain_sampled_rows_.data() + k * (size_t)vocab);
        }
        readback_batch_.execute(
            b_.target_backend_, readback_stage_, nullptr,
            /*already_synced_compute=*/true);

        step_pooled_scratch_.clear();
        step_on_thread_scratch_.clear();
        for (size_t k = 0; k < need_full_scratch_.size(); ++k) {
            const bool host_only = sample_logits_host_only(
                slots_.slot(need_full_scratch_[k].slot).sampler, vocab);
            (host_only ? step_pooled_scratch_ : step_on_thread_scratch_).push_back(k);
        }
        const auto sample_one = [&](size_t k) {
            PendingSample & p = need_full_scratch_[k];
            Qwen35Slot & seq = slots_.slot(p.slot);
            const auto hist = seq.penalty_history_view();
            p.token = sample_logits(
                chain_sampled_rows_.data() + k * (size_t)vocab,
                vocab, seq.sampler, hist.data, hist.size, seq.rng);
        };
        if (step_pooled_scratch_.size() >= 2) {
            if (!chain_sampled_pool_) {
                chain_sampled_pool_ = std::make_unique<BlockingRowPool>();
            }
            chain_sampled_pool_->run_custom(
                static_cast<int>(step_pooled_scratch_.size()),
                [&](int j) { sample_one(step_pooled_scratch_[static_cast<size_t>(j)]); });
        } else {
            for (size_t k : step_pooled_scratch_) sample_one(k);
        }
        for (size_t k : step_on_thread_scratch_) sample_one(k);

        for (const PendingSample & p : need_full_scratch_) {
            Qwen35Slot & seq = slots_.slot(p.slot);
            const int32_t tok = b_.apply_min_tokens_floor(
                p.token, seq.generated_tokens(),
                (size_t)p.logits_row * (size_t)vocab * sizeof(float));
            if (p.is_decode) {
                decode_outputs[p.output_idx].token = tok;
            } else {
                prefill_outputs[p.output_idx].token = tok;
            }
        }
    }

    // Mode 5 Think-then-Rewind-to-R (TR64_CLEAN) post-sampling state machine.
    // Runs after both GPU argmax/top_n and CPU need_full sampling have settled
    // every prefill output token.
    // ponytail: TR preamble runs <= N (default 64) tokens before Scheduler
    // ThinkingBudget takes over (lowest budget tier is 15,872 tokens).
    if (kvflash_ && kvflash_think_rewind_n_ > 0 && b_.kvflash_prefill_reselect_ == 5) {
        for (size_t i = 0; i < n_staged_prefills; ++i) {
            if (!prefills_scratch_[i].commit) continue;
            PrefillOutput & out = prefill_outputs[i];
            const int slot = out.slot;
            if (slot < 0 || slot >= (int)kvflash_tr_slots_.size()) continue;
            ThinkRewindSlot & tr = kvflash_tr_slots_[(size_t)slot];
            const int sched_tr_cap = plan.prefills[staged_plan_idx_scratch_[i]].max_tr_gen_tokens;
            if (tr.phase == TrPhase::ArmedAtR) {
                const int32_t first_tok = out.token;
                if (is_eos_tok(first_tok, b_.w_) || sched_tr_cap == 0) {
                    const TrOutcome tr_res = kvflash_tr_evaluate(
                        slot, /*is_early_eos=*/is_eos_tok(first_tok, b_.w_));
                    PrefixStoreEvent p1_cap = std::move(tr.pass1_capture);
                    tr.clear();
                    tr.phase = TrPhase::Done;
                    if (!kvflash_->k2_ws_healthy()) {
                        if (p1_cap.status == PrefixStoreEvent::Status::saved &&
                            p1_cap.ticket.checkpoint.valid()) {
                            discard_prefix_store(p1_cap.ticket.checkpoint);
                        }
                        result.state_clean = false;
                        return fail_step("kvflash K2 workspace poisoned during think-rewind evaluation");
                    }
                    if (tr_res == TrOutcome::Rewound) {
                        if (p1_cap.ticket.valid()) {
                            slots_.slot(slot).pending_capture = p1_cap.ticket;
                        }
                        out.status = PrefillOutput::Status::advanced;
                        out.token = -1;
                    } else if (tr_res == TrOutcome::Failed) {
                        if (p1_cap.status == PrefixStoreEvent::Status::saved &&
                            p1_cap.ticket.checkpoint.valid()) {
                            discard_prefix_store(p1_cap.ticket.checkpoint);
                        }
                        out.status = PrefillOutput::Status::failed;
                        out.token = -1;
                        out.error = "kvflash think-rewind state restore failed";
                    } else {
                        if (p1_cap.attempted()) {
                            out.prefix_store = std::move(p1_cap);
                        }
                        slots_.commit_prefill(slot);
                    }
                } else {
                    tr.phase = TrPhase::CapturingThink;
                    tr.pending_tok = first_tok;
                    tr.think_q_count = 0;
                    tr.committed_toks.clear();
                    out.status = PrefillOutput::Status::advanced;
                    out.token = -1;
                }
            } else if (tr.phase == TrPhase::CapturingThink) {
                const int32_t next_tok = out.token;
                tr.committed_toks.push_back(tr.pending_tok);
                tr.pending_tok = next_tok;
                if ((m4_think_multi ? m4_think_captured_scratch_[i] != 0 : m4_seg_idx == (int)i) && m4_q_count > 0) {
                    ++tr.think_q_count;
                }
                const bool hit_eos = is_eos_tok(next_tok, b_.w_);
                int max_tr_toks = kvflash_think_rewind_n_ * std::max(4, limits_cfg_.max_prefills + 1);
                if (sched_tr_cap >= 0) {
                    max_tr_toks = std::min(max_tr_toks, sched_tr_cap);
                }
                const bool hit_tok_cap = (int)tr.committed_toks.size() >= max_tr_toks;
                const bool hit_ctx_cap =
                    slots_.slot(slot).cur_pos + 1 >= slots_.max_context();
                const bool done_preamble =
                    tr.think_q_count >= kvflash_think_rewind_n_ ||
                    hit_tok_cap || hit_eos || hit_ctx_cap;
                if (!done_preamble) {
                    out.status = PrefillOutput::Status::advanced;
                    out.token = -1;
                } else {
                    if (!hit_eos && tr.think_q_count < kvflash_think_rewind_n_) {
                        std::fprintf(stderr,
                            "[kvflash-tr] slot=%d cap reached before target think queries "
                            "(%d/%d, toks=%zu, tok_cap=%d, ctx_cap=%d)\n",
                            slot, tr.think_q_count, kvflash_think_rewind_n_,
                            tr.committed_toks.size(), (int)hit_tok_cap, (int)hit_ctx_cap);
                    }
                    const bool is_early_eos =
                        hit_eos && (int)tr.committed_toks.size() < kvflash_think_rewind_n_;
                    const TrOutcome tr_res = kvflash_tr_evaluate(slot, is_early_eos);
                    PrefixStoreEvent p1_cap = std::move(tr.pass1_capture);
                    if (!kvflash_->k2_ws_healthy()) {
                        if (p1_cap.status == PrefixStoreEvent::Status::saved &&
                            p1_cap.ticket.checkpoint.valid()) {
                            discard_prefix_store(p1_cap.ticket.checkpoint);
                        }
                        tr.clear();
                        tr.phase = TrPhase::Done;
                        result.state_clean = false;
                        return fail_step("kvflash K2 workspace poisoned during think-rewind evaluation");
                    }
                    if (tr_res == TrOutcome::Rewound) {
                        if (p1_cap.ticket.valid()) {
                            slots_.slot(slot).pending_capture = p1_cap.ticket;
                        }
                        tr.clear();
                        tr.phase = TrPhase::Done;
                        out.status = PrefillOutput::Status::advanced;
                        out.token = -1;
                    } else if (tr_res == TrOutcome::Failed) {
                        if (p1_cap.status == PrefixStoreEvent::Status::saved &&
                            p1_cap.ticket.checkpoint.valid()) {
                            discard_prefix_store(p1_cap.ticket.checkpoint);
                        }
                        tr.clear();
                        tr.phase = TrPhase::Done;
                        out.committed_tokens.clear();
                        out.status = PrefillOutput::Status::failed;
                        out.token = -1;
                        out.error = "kvflash think-rewind state restore failed";
                    } else {
                        if (p1_cap.attempted()) {
                            out.prefix_store = std::move(p1_cap);
                        }
                        out.committed_tokens = std::move(tr.committed_toks);
                        out.token = tr.pending_tok;
                        out.status = PrefillOutput::Status::completed;
                        tr.clear();
                        tr.phase = TrPhase::Done;
                        slots_.commit_prefill(slot);
                    }
                }
            }
        }
    }
    for (PrefillOutput & fout : failed_prefill_outputs_scratch_) {
        prefill_outputs.push_back(std::move(fout));
    }
    for (int dslot : deferred_prefill_slots_scratch_) {
        PrefillOutput dout;
        dout.slot = dslot;
        dout.status = PrefillOutput::Status::advanced;
        dout.token = -1;
        prefill_outputs.push_back(std::move(dout));
    }
    return result;
}

bool Qwen35BatchEngine::reserve_decode(const StepPlan & plan) {
    select_chain_lanes(plan, chain_lanes_);
    const int chain_width = chain_draft_width(chain_lanes_);      // the most the round can draft and verify
    const StepPlanLimits limits = step_plan_limits((int)plan.decode.size());
    if (!build_decode_reserve_growth(
            plan, slots_, limits, b_.w_.n_vocab, step_scratch_,
            [&](size_t i, const StepInput &) { return chain_lanes_[i] ? chain_width : 1; })) {
        return false;
    }
    bool ok = slots_.reserve_decode(step_scratch_.reserve_growth);
    while (!ok && evict_one_gpu_prefix()) {
        ok = slots_.reserve_decode(step_scratch_.reserve_growth);
    }
    return ok;
}

bool Qwen35BatchEngine::restore_kv(int slot, std::string & error) {
    if (slots_.is_active(slot) && slots_.slot(slot).recomputing()) {
        // Parked without a checkpoint: resume as an ordinary chunked prefill
        // over the folded history, which rebuilds paged KV and slot-local
        // state together — so it must be reset exactly as at admission.
        bool ok = slots_.resume_recompute(slot);
        while (!ok && evict_one_gpu_prefix()) {
            ok = slots_.resume_recompute(slot);
        }
        if (!ok) return false;
        if (slot >= 0 && (size_t)slot < slot_feature_valid_from_.size()) {
            slot_feature_valid_from_[(size_t)slot] = 0;
        }
        reset_recurrent_slot(b_.cache_, slot);
        reset_slot_draft_kv(slot);
        kvflash_init_slot(slot, slots_.slot(slot).sample_history, nullptr, 0, 0);
        return true;
    }
    std::vector<int32_t> blocks;
    bool ok = offload_.restore(slot, blocks, error);
    // Only evict cached prefix pins when restore failed for pool capacity
    // (offload_.restore leaves `error` empty on BlocksExhausted; non-capacity
    // failures set `error` and cannot be resolved by unpinning).
    while (!ok && error.empty() && evict_one_gpu_prefix()) {
        ok = offload_.restore(slot, blocks, error);
    }
    if (!ok) return false;
    if (!upload_block_table_delta(slot, 0, blocks.data(), blocks.size())) {
        error = "restored Qwen KV block table exceeds device capacity";
        return false;
    }
    // step() uploads current per-slot lengths from the preserved host state.
    return true;
}

bool Qwen35BatchEngine::evict_kv(int slot, int32_t pending_token,
                               std::string & error) {
    if (!slots_.evict_for_recompute(slot, pending_token)) {
        error = "slot history cannot be re-prefilled within the paged KV pool";
        return false;
    }
    kvflash_clear_slot(slot);
    offload_.discard(slot);
    return true;
}

void Qwen35BatchEngine::retire(int slot) {
    if (slot >= 0 && (size_t)slot < restored_kv_checkpoint_.size()) {
        restored_kv_checkpoint_[(size_t)slot] = -1;
        restored_kv_tokens_[(size_t)slot] = 0;
        restored_kv_generation_[(size_t)slot] = 0;
        slot_feature_valid_from_[(size_t)slot] = 0;
    }
    kvflash_clear_slot(slot);
    offload_.discard(slot);
    clear_slot_images(slot);
    if (!slots_.is_active(slot)) return;
    reset_slot_draft_kv(slot);
    slots_.retire(slot);
}

}  // namespace luce::common

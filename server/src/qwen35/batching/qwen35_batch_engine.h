// Qwen35BatchEngine — BatchEngine implementation for the paged Qwen3.5/3.6
// backend (--max-concurrency N).
//
// Three layers, each with one job:
//   Qwen35SlotManager          host bookkeeping — pool-handle lifecycle,
//                           admission arithmetic, per-slot sampler/RNG/
//                           penalty history, the position counters
//   Qwen35BatchEngine         the device half — chunked slot prefill, the
//                           batched decode forward, sampling, and the
//                           block-table / kv-length uploads
//   Qwen35Backend           the model — weights, cache, step graph, the
//                           paged pool, park/unpark, generate()
//
// The engine borrows the backend's GPU state rather than copying accessors
// for it: it is a friend of Qwen35Backend so that concurrent serving can be
// its own subsystem without widening the backend's public surface.
//
// Single-threaded by the BatchEngine contract — the HTTP scheduler thread is
// the only caller of the engine, the pool, and the device uploads, so there
// is no locking anywhere below here.

#pragma once

#include "common/adaptive_spec_width.h"
#include "common/batching/batch_step_common.h"
#include "common/batching/dense_batch_policy.h"
#include "common/batching/pinned_readback.h"
#include "common/batching/batch_engine.h"
#include "common/batching/kv_slot_residency.h"
#include "common/model_backend.h"
#include "common/kvflash_think_rewind.h"
#include "common/batching/paged_kv_offload.h"
#include "common/dflash/dflash2_head.h"
#include "common/dflash/dflash_draft_kv.h"
#include "common/dflash/dflash_feature_ring.h"
#include "common/pinned_stage.h"
#include "common/sampled_verify.h"
#include "common/step_graph.h"
#include "qwen35_slot_manager.h"
#include "../qwen35_image_request.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_set>
#include <vector>

namespace luce::common {

class BlockingRowPool;

class Qwen35Backend;
struct QwenPrefillSegment;

struct FixedChainConfig {
    bool enabled = false;
    int width = 0;
    int scratch_base = 0;
    int scratch_stride = 0;
};

class Qwen35BatchEngine final : public BatchEngine {
public:
    // `pool` and `backend` must outlive the engine. `scratch_row` is outside
    // the pool and any per-slot tree slabs; it is the K/V destination of
    // graph-bucket padding rows.
    // `max_prefills` bounds scheduler-selected prompt slices per traversal.
    Qwen35BatchEngine(Qwen35Backend & backend, PagedKvPool & pool,
                    int max_ctx, int64_t scratch_row,
                    FixedChainConfig fixed_chain,
                    int max_prefills = 8,
                    int mixed_prefill_tokens = 2048,
                    int long_mixed_prefill_tokens = 4096,
                    int long_prefill_threshold = 768,
                    int idle_prefill_tokens = 4096,
                    int prefill_quantum = 512,
                    int mixed_prefill_chunk = 512,
                    double mixed_prefill_time_share = 0.5,
                    bool target_is_uma = false,
                    int kvflash_tokens = 0);
    ~Qwen35BatchEngine() override;

    // Destroy every graph that captures draft-weight tensors. Qwen35Backend
    // calls this before freeing draft weights during park; states rebuild
    // lazily after unpark.
    void release_draft_graphs();
    // Destroy the cached paged-tree target graph (called before freeing target
    // weights/scratch during park, compress_batch or release_scratch).
    void release_target_graphs();
    // Swap-group residency lifecycle: quiesce async scoring and release all
    // device views/graphs before Qwen35Backend frees its target/draft buffers,
    // then rebind them after reinstate() rebuilds cache_ with the same layout.
    bool release_device_state(std::string & error);
    bool reinstate_device_state(std::string & error);
    int  kvflash_think_rewind_tokens() const { return kvflash_think_rewind_n_; }
    size_t kvflash_k2_device_bytes() const {
        return kvflash_ ? kvflash_->k2_device_bytes_allocated() : 0;
    }
    size_t kvflash_live_host_bytes() const {
        return kvflash_ ? kvflash_->live_only_host_bytes() +
                          static_cast<size_t>(kvflash_->pinned_transfer_bytes())
                        : 0;
    }
    size_t kvflash_prefix_snapshot_bytes(
            int slot, uint64_t expected_gen,
            std::unordered_set<const KvSlotResidency::HostChunkBuf *> & seen) const {
        if (slot < 0 || static_cast<size_t>(slot) >= kvflash_prefix_snapshots_.size()) {
            return 0;
        }
        const auto & ksnap = kvflash_prefix_snapshots_[static_cast<size_t>(slot)];
        if (!ksnap.valid() || ksnap.generation != expected_gen) return 0;
        size_t total = 0;
        for (const auto & p : ksnap.chunks) {
            if (p && seen.insert(p.get()).second) {
                total += p->size();
            }
        }
        return total;
    }
    size_t offload_host_bytes() const {
        size_t total = static_cast<size_t>(offload_.pinned_transfer_bytes());
        for (int s = 0; s < slots_.slot_count(); ++s) {
            total += offload_.state(s).bytes;
        }
        return total;
    }
    void draft_kv_memory_bytes(uint64_t & host_bytes,
                               uint64_t & device_bytes) const {
        host_bytes = 0;
        device_bytes = 0;
        for (const auto & st : slot_draft_kv_) {
            if (!st) continue;
            host_bytes += st->host_bytes();
            device_bytes += st->device_bytes();
        }
        for (const auto & st : dummy_draft_kv_) {
            if (!st) continue;
            host_bytes += st->host_bytes();
            device_bytes += st->device_bytes();
        }
    }
    void think_rewind_memory_bytes(uint64_t & host_bytes,
                                   uint64_t & device_bytes) const {
        host_bytes = 0;
        device_bytes = 0;
        for (const auto & tr : kvflash_tr_slots_) {
            if (tr.r_snap.buf) {
                const uint64_t sz = static_cast<uint64_t>(
                    ggml_backend_buffer_get_size(tr.r_snap.buf));
                if (ggml_backend_buffer_is_host(tr.r_snap.buf)) host_bytes += sz;
                else device_bytes += sz;
            }
            host_bytes +=
                static_cast<uint64_t>(tr.r_snap.kvflash_blob.capacity() +
                                      tr.r_snap.tokens.capacity() * sizeof(int32_t) +
                                      tr.m5_picked.capacity() * sizeof(int) +
                                      tr.q_buf.capacity() * sizeof(float) +
                                      tr.committed_toks.capacity() * sizeof(int32_t));
        }
    }
    uint64_t dynamic_memory_bytes() const override {
        uint64_t tr_host = 0, tr_dev = 0;
        think_rewind_memory_bytes(tr_host, tr_dev);
        return static_cast<uint64_t>(kvflash_k2_device_bytes()) +
               (kvflash_ ? static_cast<uint64_t>(kvflash_->host_bytes_used()) : 0) +
               tr_host + tr_dev;
    }

    int slot_count() const override { return slots_.slot_count(); }
    int max_context() const override { return slots_.max_context(); }
    void append_live_slots(std::vector<ModelBackend::MemoryReport::LiveSlot> & out) const;
    void on_snapshot_changed(int index);
    KvPoolTokens kv_pool_tokens() const override { return slots_.kv_pool_tokens(); }
    bool supports_prefix_store() const override { return true; }
    bool prefix_store_in_backend_snapshots() const override { return true; }
    size_t estimate_prefix_store_bytes(int tokens) const override;

    void discard_prefix_store(PrefixStoreRef checkpoint) override;
    bool arm_followup_capture(int slot, PrefixCaptureTicket ticket, int restored_tokens) override;
    bool slot_committed_history(int slot, std::vector<int32_t> & out) const override;
    int slot_prefilled_tokens(int slot) const override;
    PrefixStoreEvent capture_slot_prefix(int slot, PrefixCaptureTicket ticket) override;
    size_t estimate_prefix_state_bytes(int tokens) const override;
    bool drop_prefix_kv(PrefixStoreRef checkpoint) override;
    bool prefix_checkpoint_restorable(PrefixStoreRef checkpoint) const override;

    AdmitResult admit(uint64_t request_id,
                      const std::vector<int32_t> & prompt,
                      const SamplerCfg & sampler) override;

    AdmitResult admit_with_prefix(
        uint64_t request_id,
        const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler,
        const PrefixStorePlan & plan) override;

    StepResult step(const StepPlan & plan) override;
    // Reserve decode-only steps for long prefills so the drafter can run.
    StepPlanLimits step_plan_limits(int decode_rows) const override {
        int active_prefills = 0;
        // With bounded KV the slice length also sets the eviction boundary.
        // Leave the per-sequence cap in place even for one pending prompt.
        if (!kvflash_) {
            for (int s = 0; s < slots_.slot_count(); ++s) {
                if (slots_.is_prefilling(s)) ++active_prefills;
            }
        }
        return plan_dense_step_limits(
            limits_cfg_, decode_rows,
            slots_.has_prefill_prompt_at_least(limits_cfg_.long_prefill_threshold),
            active_prefills);
    }

    bool reserve_decode(const StepPlan & plan) override;
    size_t kv_offload_capacity() const override { return offload_.capacity(); }
    KvOffloadState kv_offload_state(int slot) const override { return offload_.state(slot); }
    KvOffloadFootprint kv_offload_footprint(int slot) const override {
        return slots_.kv_offload_footprint(slot);
    }
    bool offload_kv(int slot, size_t bytes, std::string & error) override {
        if (kvflash_) {
            error = "whole-slot dense KV offload is disabled under KVFlash";
            return false;
        }
        return offload_.suspend(slot, bytes, error);
    }
    bool restore_kv(int slot, std::string & error) override;
    bool evict_kv(int slot, int32_t pending_token, std::string & error) override;
    bool kv_restore_feasible(int slot) const override {
        return slots_.kv_restore_feasible(slot);
    }
    void retire(int slot) override;
    bool clear_idle_slot(int slot) override;
    bool supports_images() const override;
    AdmitResult admit_images(uint64_t request_id,
                             const std::vector<int32_t> & prompt,
                             const SamplerCfg & sampler,
                             const ImagePromptHandle & images,
                             const PrefixStorePlan * prefix = nullptr) override;

    bool token_is_eos(int32_t token) const override;
    int max_decode_tokens() const override {
        return fixed_chain_ready_ ? fixed_chain_.width : 1;
    }


private:
    struct PrefillStage {
        bool ready = false;
        bool deferred = false;
        int kv_pos = 0;
        int chunk = 0;
        bool commit = false;
        bool tr_pushed = false;
        int res_tokens = 0;
        int prefix_res_tokens = 0;
        std::vector<int64_t> rows;
        int first_new_block = -1;
        std::vector<int32_t> new_blocks;
        // Axis-major [4 x chunk] rotary positions when the slot holds images;
        // empty means the plain kv_pos + i positions.
        std::vector<int32_t> positions;

        void reset() {
            ready = false;
            deferred = false;
            tr_pushed = false;
            res_tokens = 0;
            prefix_res_tokens = 0;
            kv_pos = 0;
            chunk = 0;
            commit = false;
            rows.clear();
            first_new_block = -1;
            new_blocks.clear();
            positions.clear();
        }
    };

    // Per-slot image state: the payload (kept alive for re-prefill after
    // eviction), its encoded rows, and how far rotary positions run ahead of
    // KV positions after the images.
    struct SlotImages {
        ImagePromptHandle payload;
        Qwen35ImageRows rows;
        int rope_delta = 0;
    };
    std::vector<SlotImages> slot_images_;
    int rope_delta(int slot) const {
        return slot >= 0 && slot < static_cast<int>(slot_images_.size())
            ? slot_images_[static_cast<size_t>(slot)].rope_delta : 0;
    }
    void clear_slot_images(int slot) {
        if (slot >= 0 && slot < static_cast<int>(slot_images_.size())) {
            slot_images_[static_cast<size_t>(slot)] = SlotImages{};
        }
    }

    struct PreparedChainDraft {
        std::vector<int32_t> tokens;
    };
    struct PreparedChainRound {
        std::vector<PreparedChainDraft> drafts;
        int width = 0;  // verify width, chosen once before drafting
    };

    struct TargetStepCacheKey {
        const TargetWeights * w = nullptr;
        const TargetCache * cache = nullptr;
        ggml_backend_t backend = nullptr;
        int n_tokens = 0;
        bool with_mask = false;
        bool capture = false;
        bool capture_delta_intermediate = false;
        int fa_window = 0;
        int logits_tail_rows = 0;
        int kq_stride_pad = 0;
        bool kvflash_mask = false;
        int capture_q_start = -1;
        int capture_q_count = 0;
        bool paged_attention = false;
        int n_seqs = 1;
        int seq_slot = 0;
        int paged_max_kv_len = 0;
        int n_prefill_tokens = 0;
        std::vector<std::pair<int, int>> prefill_segments;
        int n_logits_rows = 0;
        bool compact_slots = false;
        int top_n = 0;

        bool operator==(const TargetStepCacheKey & o) const {
            return w == o.w &&
                   cache == o.cache &&
                   backend == o.backend &&
                   n_tokens == o.n_tokens &&
                   with_mask == o.with_mask &&
                   capture == o.capture &&
                   capture_delta_intermediate == o.capture_delta_intermediate &&
                   fa_window == o.fa_window &&
                   logits_tail_rows == o.logits_tail_rows &&
                   kq_stride_pad == o.kq_stride_pad &&
                   kvflash_mask == o.kvflash_mask &&
                   capture_q_start == o.capture_q_start &&
                   capture_q_count == o.capture_q_count &&
                   paged_attention == o.paged_attention &&
                   n_seqs == o.n_seqs &&
                   seq_slot == o.seq_slot &&
                   paged_max_kv_len == o.paged_max_kv_len &&
                   n_prefill_tokens == o.n_prefill_tokens &&
                   prefill_segments == o.prefill_segments &&
                   n_logits_rows == o.n_logits_rows &&
                   compact_slots == o.compact_slots &&
                   top_n == o.top_n;
        }
    };

    // The widest prompt chunk of one sequence in an idle step (mixed steps use
    // limits_cfg_.mixed_prefill_chunk).
    static constexpr int kIdlePrefillChunk = 2048;
    DenseStepLimitsConfig limits_cfg_;

    bool block_table_delta_fits(int slot, int first_block, size_t count) const;
    bool target_is_uma_ = false;

    AdmitResult admit_cold(uint64_t request_id,
                           const std::vector<int32_t> & prompt,
                           const SamplerCfg & sampler,
                           bool skip_mode5_drafter);
    bool upload_block_table_delta(int slot, int first_block,
                                  const int32_t * blocks, size_t count,
                                  PinnedStage * stage = nullptr);
    bool kvflash_init_slot(int slot, const std::vector<int32_t> & prompt,
                           int shared_tokens = 0, bool skip_drafter = false);
    void kvflash_arm_mode5_slot(int slot, const std::vector<int32_t> & prompt,
                                int res_tokens, int min_r_pos, bool skip_drafter);
    void reset_restored_kv_slot(int slot);
    void invalidate_restored_kv_checkpoint(int checkpoint, int also_slot = -1);
    bool kvflash_sync_slot_table(int slot, int cur_pos, int chunk_start_pos,
                                 int & out_res_tokens, int & out_prefix_res_tokens);
    void kvflash_clear_slot(int slot);
    void rollback_deferred_capture(PrefixStoreRef checkpoint);
    void kvflash_enqueue_score(int slot, const std::vector<int32_t> & prompt);
    bool kvflash_score_pending(int slot);
    bool kvflash_take_score(int slot, std::vector<float> & out_scores,
                            double & out_ms, int & out_segs);
    enum class TrOutcome : uint8_t { KeepPass1 = 0, Rewound, Failed };
    void kvflash_tr_arm_at_r(int slot, int r_pos, int prompt_end,
                             const std::vector<int> & m5_picked);
    TrOutcome kvflash_tr_evaluate(int slot, bool is_early_eos);
    void kvflash_start_scorer_thread(bool preload_drafter);
    void kvflash_stop_scorer_thread();
    bool init_slot_feature_mirrors();
    void free_slot_feature_mirrors();
    void fail_prefill(int slot, std::vector<PrefillOutput> & outputs,
                              const char * log_message,
                              const char * client_message);
    // Stages one prompt chunk into `stage`; its input embeddings go to `embeddings`.
    void stage_prefill_chunk(int slot, int max_tokens, float * embeddings,
                             std::vector<PrefillOutput> & outputs,
                             PrefillStage & stage,
                             bool * kvflash_mutated,
                             bool * armed_commit_claimed,
                             bool allow_defer_score);
    // Samples logits row `logits_row` of `src_logits` for `slot`: the graph's
    // argmax when greedy, else the row's top-N candidates when they suffice,
    // else the full row read into `logits`.
    int32_t sample_graph_row(int slot, int logits_row, int32_t argmax,
                             std::vector<float> & logits,
                             const ggml_tensor * src_logits,
                             const int32_t * top_ids, const float * top_vals,
                             int top_n);
    void select_chain_lanes(
        const StepPlan & plan, std::vector<uint8_t> & selected) const;
    // width: the block the round drafts (0 = the configured block).
    bool chain_spec_input_capable(const StepInput & input, int width = 0) const;
    DraftFeatureMirror * slot_feature_mirror(int slot);
    DraftKvState * ensure_slot_draft_kv(int slot);
    void reset_slot_draft_kv(int slot);
    StepGraph * acquire_paged_tree_graph(
        int tree_width, int tree_bucket, int max_prefix,
        int ar_count, int top_n, bool & rebuilt);
    // The longest block a round with these selected lanes drafts.
    int chain_draft_width(const std::vector<uint8_t> & selected) const;
    bool prepare_chain_drafts(
        const std::vector<StepInput> & inputs,
        const std::vector<uint8_t> & selected,
        PreparedChainRound & round);
    StepResult step_chain_spec(
        const StepPlan & plan, const std::vector<uint8_t> & selected,
        PreparedChainRound & prepared);
    // Verify width for one batched chain round. Each verify graph bucket
    // keeps its own AdaptiveSpecWidth: a round's cost depends on the graph's
    // rows (bucket lanes x width), while the width that maximizes committed
    // tokens per unit cost does not depend on how many lanes share it.
    // cap: the longest chain the round may draft (0 = the configured block).
    int choose_chain_width(int bucket, int cap = 0);
    // sampled[lane]: the lane verified by the sampled walk; readback_ms and
    // walk_ms: the round's sampled-lane logits copy and walk times.
    void observe_chain_width(int bucket, int width,
                             const std::vector<size_t> & accepted,
                             const std::vector<uint8_t> & sampled,
                             double step_ms, double readback_ms,
                             double walk_ms);
    PrefixStoreEvent capture_prefix(
        int slot, PrefixCaptureTicket ticket);
    int checkpoint_index(PrefixStoreRef checkpoint) const;
    bool kvflash_snapshot_matches(PrefixStoreRef checkpoint) const;
    void unpin_gpu_prefix(int index);
    void unpin_all_gpu_prefixes();
    // Unpins the least recently used pin that is not `skip_index`; false when
    // no block is held by pins alone, since unpinning would then free nothing.
    bool evict_one_gpu_prefix(int skip_index = -1);
    // An admission that is busy only for want of KV blocks: unpinning frees
    // blocks, which cannot help when a request is parked or every slot is taken.
    bool short_of_blocks(const AdmitResult & result) const;

    // Per-checkpoint GPU-resident shared physical blocks (whole blocks only).
    // Pinned blocks are shared zero-copy across concurrent requests matching
    // the prefix and evicted LRU under pool pressure so they never reduce
    // usable KV capacity.
    struct GpuPinnedPrefix {
        int tokens = 0;
        std::vector<uint32_t> blocks;
        uint64_t last_use = 0;
        // PrefixSnapshot::generation of the checkpoint the blocks hold.
        uint64_t snapshot_generation = 0;
    };
    // The pin of checkpoint `index` while that checkpoint still holds the
    // payload it was pinned for; a pin left from an older payload is dropped.
    const GpuPinnedPrefix * live_gpu_prefix(int index);
    bool pin_gpu_prefix(int index, int slot, int tokens);
    std::vector<GpuPinnedPrefix> gpu_prefix_pins_;
    uint64_t gpu_prefix_clock_ = 0;

    PagedKvPool & pool_;
    Qwen35Backend & b_;
    Qwen35SlotManager  slots_;
    PagedKvOffload offload_;
    std::unique_ptr<KvSlotResidency> kvflash_;
    std::vector<uint64_t> kvflash_uploaded_epoch_;
    std::vector<int>      kvflash_res_tokens_;
    std::vector<int>      kvflash_slot_r_;
    std::vector<uint8_t>  kvflash_recalled_;
    std::vector<uint8_t>  kvflash_skip_drafter_;
    std::vector<int32_t>  kvflash_active_blocks_;
    enum class TrPhase : uint8_t { Inactive = 0, ArmedAtR, CapturingThink, Done };
    struct ThinkRewindSlot {
        TrPhase              phase = TrPhase::Inactive;
        int                  r_pos = -1;
        int                  deferred_arm_pos = -1;
        int                  orig_prompt_len = 0;
        int                  think_q_count = 0;
        int32_t              pending_tok = -1;
        std::mt19937_64      saved_rng{};
        PrefixSnapshot       r_snap;
        std::vector<int>     m5_picked;
        std::vector<float>   q_buf;
        std::vector<int32_t> committed_toks;
        PrefixStoreEvent     pass1_capture;
        void clear() {
            phase = TrPhase::Inactive;
            r_pos = -1;
            deferred_arm_pos = -1;
            orig_prompt_len = 0;
            think_q_count = 0;
            pending_tok = -1;
            free_prefix_snapshot(r_snap);
            m5_picked.clear();
            q_buf.clear();
            committed_toks.clear();
            pass1_capture = {};
        }
    };
    int kvflash_think_rewind_n_ = 0;
    std::vector<ThinkRewindSlot> kvflash_tr_slots_;
    std::vector<KvSlotResidency::Snapshot> kvflash_prefix_snapshots_;
    struct KvFlashScoreJob {
        int slot = -1;
        uint64_t gen = 0;
        int chunk_tokens = 64;
        std::vector<int32_t> prompt;
    };
    struct KvFlashScoreSlot {
        uint64_t gen = 0;
        bool pending = false;
        bool ready = false;
        bool ok = false;
        double ms = 0.0;
        int segs = 0;
        std::vector<float> scores;
    };
    std::mutex kvflash_score_mu_;
    std::condition_variable kvflash_score_cv_;
    std::deque<KvFlashScoreJob> kvflash_score_q_;
    std::vector<KvFlashScoreSlot> kvflash_score_slots_;
    std::thread kvflash_score_thread_;
    bool kvflash_score_stop_ = false;
    bool kvflash_async_enabled_ = false;
    int64_t         scratch_row_ = 0;
    FixedChainConfig fixed_chain_;
    bool            fixed_chain_ready_ = false;
    struct ChainWidthState {
        AdaptiveSpecWidth controller;
        std::vector<int>  offers;   // rounds offered at each width
        std::vector<int>  samples;  // clean cost samples at each width
        long long rounds = 0;
        // Accepted rows by greedy and sampled lanes, and the sampled lanes'
        // cost: logits copy and walk time over the rounds that had sampled
        // lanes.
        double    greedy_accepted_sum = 0.0;
        size_t    greedy_lane_rounds = 0;
        double    sampled_accepted_sum = 0.0;
        size_t    sampled_lane_rounds = 0;
        long long sampled_rounds = 0;
        double    readback_ms_sum = 0.0;
        double    walk_ms_sum = 0.0;
        // Per-depth trials and acceptances (decayed). A depth is a trial
        // only when it was offered and every shallower candidate was
        // accepted, so a narrow width does not bias the deeper estimates.
        std::vector<double> depth_trials;
        std::vector<double> depth_accepts;
        std::vector<float>  conditional;  // reused per round
        // Consecutive clean rounds rejected as host-contention outliers, and
        // the round at which every width is timed again.
        int       slow_streak = 0;
        long long recalibrate_at = 0;
        explicit ChainWidthState(int max_width)
            : controller(max_width, 2, true),
              offers(static_cast<size_t>(max_width) + 1, 0),
              samples(static_cast<size_t>(max_width) + 1, 0),
              depth_trials(static_cast<size_t>(max_width), 0.0),
              depth_accepts(static_cast<size_t>(max_width), 0.0),
              conditional(static_cast<size_t>(std::max(1, max_width - 1)), 0.7f) {}
    };
    bool adaptive_chain_width_ = false;
    std::vector<int> chain_width_choices_;  // ascending, includes the block
    std::map<int, ChainWidthState> chain_width_by_bucket_;
    std::chrono::steady_clock::time_point chain_round_t0_{};
    std::vector<size_t> chain_accepted_scratch_;
    std::vector<uint8_t> chain_sampled_scratch_;
    // Logits rows sampled on the host: each sampled chain lane's verify rows,
    // or the full rows a plain step() samples, and the pool those walks run
    // on (made on the first round with two such rows).
    std::vector<float> chain_sampled_rows_;
    std::unique_ptr<BlockingRowPool> chain_sampled_pool_;
    ggml_context *  feature_view_ctx_ = nullptr;
    std::vector<DraftFeatureMirror> slot_feature_mirrors_;
    // Lowest logical position whose target features are valid for each slot's
    // current occupant (0 for cold admit; plan.restore.tokens after a paged
    // prefix restore, which omits target feature history).
    std::vector<int> slot_feature_valid_from_;
    // Per-slot draft KV state sized for fixed_chain_.width; narrower batched
    // rounds use views of its leading noise/append rows.
    std::vector<std::unique_ptr<DraftKvState>> slot_draft_kv_;
    std::vector<std::unique_ptr<DraftKvState>> dummy_draft_kv_;
    DraftKvBatchGraphCache batch_draft_graph_cache_{16};
    DFlash2BatchSelectorCache dflash2_selector_cache_;
    // Rounds with two or more lanes draft a shorter block than the configured
    // one: a long block pays for itself only when one request decodes alone
    // (verify cost grows with lanes x width, acceptance stays per lane).
    // Such a round drafts exactly the verify width its bucket's controller
    // picks, at most batched_draft_width_. 0 = every round drafts the
    // configured block.
    int batched_draft_width_ = 0;
    std::vector<float> mask_embed_;
    int32_t mask_embed_token_id_ = -1;
    PinnedStage draft_io_stage_;

    // Multi-shape LRU StepGraph caches for paged-tree verify and packed
    // prefill/decode steps (leaves b_.sg_ untouched for single-seq paths).
    StepGraphCache<TargetPagedTreeGraphKey> paged_tree_sg_cache_{6};
    StepGraphCache<TargetStepCacheKey> target_step_sg_cache_{6};
    TargetStepCacheKey target_step_key_scratch_;
    PinnedStage target_io_stage_;
    PinnedStage readback_stage_;
    PinnedReadbackBatch readback_batch_;
    PinnedStage commit_io_stage_;

    // Hoisted per-step buffers (reused across step() and step_chain_spec()).
    StepPlanScratch          step_scratch_;
    std::vector<uint8_t>     chain_lanes_;
    std::vector<QwenPrefillSegment> prefill_segments_;
    struct PendingBlockDelta {
        int slot = -1;
        int block_index = 0;
        int32_t block_id = -1;
    };
    std::vector<PendingBlockDelta> decode_table_deltas_;
    std::vector<std::vector<int32_t>> chain_verify_history_scratch_;
    std::vector<int>         output_rows_;
    std::vector<int32_t>     live_tokens_;
    std::vector<int32_t>     live_positions_;
    std::vector<int64_t>     live_physical_rows_;
    std::vector<int32_t>     live_slot_ids_;
    std::vector<int32_t>     dec_tokens_;
    std::vector<int64_t>     dec_rows_;
    std::vector<int32_t>     active_slot_ids_;
    std::vector<int32_t>     state_slot_ids_;
    std::vector<int32_t>     seq_lens_;
    std::vector<int> restored_kv_checkpoint_;
    std::vector<int> restored_kv_tokens_;
    std::vector<uint64_t> restored_kv_generation_;
    std::vector<int32_t>     query_slot_ids_;
    std::vector<int32_t>     query_positions_;
    std::vector<int32_t>     logits_rows_;
    std::vector<int32_t>     feature_rows_;
    // The packed step's input embeddings, `embed_rows_cap_` rows of n_embd
    // floats, reserved once at construction: the most prompt rows any
    // step_plan_limits() allows in one step (idle, mixed or long mixed),
    // plus the decode bucket of every slot. Pinned host memory, so prompt
    // chunks are dequantized straight into it and copied to the device by
    // DMA; pageable memory if pinned memory is unavailable. Every step
    // synchronizes before it returns, so the next step may overwrite it.
    PinnedStage              embed_stage_;
    std::vector<float>       embed_rows_pageable_;
    float *                  embed_rows_ = nullptr;
    size_t                   embed_rows_cap_ = 0;
    std::vector<int32_t>     pos_buf_;
    std::vector<int64_t>     rows_buf_;
    std::vector<int32_t>     argmax_buf_;
    std::vector<float>       logits_buf_;
    std::vector<int32_t>     top_ids_buf_;
    std::vector<float>       top_vals_buf_;

    // Hoisted scratch buffers for step_chain_spec().
    std::vector<int32_t>     chain_tokens_;
    std::vector<int32_t>     chain_parents_;
    std::vector<int32_t>     chain_tree_sizes_;
    std::vector<int32_t>     chain_mapped_slots_;
    std::vector<int32_t>     chain_state_slots_;
    std::vector<int32_t>     chain_query_slots_;
    std::vector<int32_t>     chain_query_positions_;
    std::vector<int64_t>     chain_write_rows_;
    std::vector<int32_t>     chain_positions_;
    std::vector<float>       chain_embeddings_;
    std::vector<int32_t>     chain_posterior_;
    std::vector<int32_t>     chain_accepted_prefixes_;
    std::vector<int32_t>     chain_commit_slots_;
    std::vector<int64_t>     chain_commit_rows_;
    std::vector<int32_t>     chain_feature_commit_rows_;
    std::vector<const ggml_tensor *> chain_replay_logs_;
    std::vector<ggml_tensor *>       chain_states_;
    std::vector<const ggml_tensor *> chain_conv_inputs_;
    std::vector<ggml_tensor *>       chain_conv_states_;
    std::vector<ggml_tensor *>       chain_caches_;

    // Hoisted scratch buffers for prepare_chain_drafts(), step_chain_spec(), and step().
    struct ChainDraftLane {
        size_t input_index = 0;
        int slot = -1;
        int32_t root = -1;
        DraftKvState * state = nullptr;
        DraftFeatureMirror * mirror = nullptr;
    };
    PreparedChainRound                   prepared_chain_round_scratch_;
    std::vector<ChainDraftLane>          draft_lanes_scratch_;
    std::vector<float>                   draft_embed_fallback_scratch_;
    std::vector<DraftKvState *>          draft_batch_states_scratch_;
    std::vector<int32_t>                 draft_real_roots_scratch_;
    std::vector<ggml_tensor *>           draft_real_hidden_scratch_;
    std::vector<std::vector<int32_t>>    draft_proposals_scratch_;

    struct ChainProposal {
        size_t input_index = 0;
        int slot = -1;
        std::vector<int32_t> tokens;
        size_t accepted = 0;
        size_t verified = 0;
        int32_t pending = -1;
        bool is_sampled = false;
        const float * sampled_rows = nullptr;
        SampledVerifyWalk walk{};
        Qwen35SlotManager::StepAppend append;
        int seq_len = -1;

        void reset() {
            input_index = 0;
            slot = -1;
            tokens.clear();
            accepted = 0;
            verified = 0;
            pending = -1;
            is_sampled = false;
            sampled_rows = nullptr;
            walk = {};
            append.ok = false;
            append.busy = false;
            append.physical_row = -1;
            append.physical_rows.clear();
            append.count = 0;
            append.position = -1;
            append.new_block = -1;
            append.new_block_index = -1;
            append.new_blocks.clear();
            append.first_new_block = -1;
            seq_len = -1;
        }
    };
    struct ChainArLane {
        size_t input_index = 0;
        int slot = -1;
        int32_t token = -1;
        int position = -1;
        int64_t physical_row = -1;
        int32_t pending = -1;
    };
    std::vector<ChainProposal>           chain_proposals_scratch_;
    std::vector<ChainArLane>             chain_ar_lanes_scratch_;
    std::vector<int>                     chain_proposal_for_input_scratch_;
    std::vector<int>                     chain_ar_for_input_scratch_;
    std::vector<int>                     staged_round_slots_scratch_;
    std::vector<int32_t>                 staged_round_seq_lens_scratch_;
    std::vector<int>                     chain_top_lanes_scratch_;
    std::vector<int>                     chain_full_lanes_scratch_;
    std::vector<uint8_t>                 chain_top_fallback_scratch_;
    std::vector<int>                     chain_pooled_scratch_;
    std::vector<int>                     chain_on_thread_scratch_;

    struct PendingSample {
        bool is_decode = true;
        size_t output_idx = 0;
        int slot = -1;
        int logits_row = -1;
        int32_t token = -1;
    };
    std::vector<int>                     staged_decode_scratch_;
    std::vector<std::pair<int, int>>     staged_prefill_scratch_;
    std::vector<PrefillStage>            prefills_scratch_;
    std::vector<size_t>                  staged_plan_idx_scratch_;
    std::vector<PrefillOutput>           failed_prefill_outputs_scratch_;
    std::vector<PendingSample>           need_full_scratch_;
    std::vector<size_t>                  step_pooled_scratch_;
    std::vector<size_t>                  step_on_thread_scratch_;
};

}  // namespace luce::common

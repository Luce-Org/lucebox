// MuseGlimmerBatchEngine — concurrent paged-attention serving and batched
// DFlash2 speculative decoding for Muse Glimmer 1.5 30B (--paged-attention).
#pragma once

#include "common/batching/batch_engine.h"
#include "common/batching/batch_slot_manager.h"
#include "common/batching/batch_step_common.h"
#include "common/batching/chain_spec_shapes.h"
#include "common/batching/dense_batch_policy.h"
#include "common/batching/kvflash_async_scorer.h"
#include "common/batching/kv_slot_residency.h"
#include "common/kvflash_prefill_reselect.h"
#include "common/batching/paged_kv_offload.h"
#include "common/batching/paged_kv_pool.h"
#include "common/dflash/dflash2_head.h"
#include "common/dflash/dflash_draft_kv.h"
#include "common/model_backend.h"
#include "common/pinned_stage.h"
#include "common/suffix_match.h"
#include "muse_glimmer_image_prompt.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace luce::common {

inline bool muse_kvflash_midtail_capture_excluded(
        int checkpoint_tokens, int r_pos, int terminal_cut) {
    return r_pos > 0 && checkpoint_tokens > r_pos && checkpoint_tokens < terminal_cut;
}

struct MuseMode5ArmDecision {
    int r_pos = -1;
    bool enqueue_scorer = false;
};

inline MuseMode5ArmDecision muse_plan_mode5_arm(
        int prefill_reselect_mode, bool have_coop_scores, bool have_drafter_path,
        bool async_scorer_enabled, int prompt_len, int min_r_pos, int r_raw,
        int chunk_tokens, int budget_chunks, int pin_reserve_chunks, int recall_chunks) {
    MuseMode5ArmDecision out;
    if (prefill_reselect_mode != 5 || (!have_coop_scores && !have_drafter_path) ||
        recall_chunks <= 0 || prompt_len <= min_r_pos) {
        return out;
    }
    const int max_turn = kvflash_max_turn_tokens(
        chunk_tokens, budget_chunks, pin_reserve_chunks, recall_chunks);
    int r_pos = r_raw >= 0 ? r_raw : 0;
    if (max_turn > 0 && prompt_len - r_pos > max_turn) r_pos = prompt_len - max_turn;
    if (r_pos > 0 && r_pos < prompt_len) {
        r_pos = std::max(r_pos, min_r_pos);
        out.r_pos = r_pos;
        const KvFlashRecallGate gate = kvflash_recall_gate(
            /*turn_found=*/true, r_pos, prompt_len, chunk_tokens,
            budget_chunks, pin_reserve_chunks, recall_chunks);
        out.enqueue_scorer = !have_coop_scores &&
                             gate.skip == KvFlashRecallSkip::None &&
                             async_scorer_enabled;
    }
    return out;
}

class MuseGlimmerBackend;
struct MuseGlimmerResidencyTestAccess;
struct MuseGlimmerSnapshot;

class MuseGlimmerBatchEngine final : public BatchEngine {
    friend struct MuseGlimmerResidencyTestAccess;
public:
    MuseGlimmerBatchEngine(MuseGlimmerBackend & backend, PagedKvPool & pool, int max_ctx,
                           std::vector<PagedKvTensor> offload_tensors, bool target_is_uma = false,
                           int kvflash_per_slot_tokens = 0);
    ~MuseGlimmerBatchEngine() override;

    MuseGlimmerBatchEngine(const MuseGlimmerBatchEngine &) = delete;
    MuseGlimmerBatchEngine & operator=(const MuseGlimmerBatchEngine &) = delete;

    void release_target_graphs();
    void release_draft_scratch();
    void release_draft_graphs();
    void unpin_all_gpu_prefixes();
    bool release_device_state(std::string & error);
    bool reinstate_device_state(std::string & error);
    uint64_t draft_kv_device_bytes() const;
    struct PrefixSnapshotReport {
        int slot = -1;
        int tokens = 0;
        uint64_t bytes = 0;
        bool host = true;
    };
    void append_prefix_snapshot_reports(std::vector<PrefixSnapshotReport> & out) const;
    void stop_kvflash_scorer() { kvflash_stop_scorer_thread(); }
    bool detach_offload_tensors() {
        if (kvflash_ && !kvflash_->detach_tensors()) return false;
        offload_.detach_tensors();
        return true;
    }
    void rebind_offload_tensors(ggml_backend_t backend, std::vector<PagedKvTensor> tensors) {
        if (kvflash_) kvflash_->rebind_tensors(backend, tensors);
        offload_.rebind_tensors(backend, std::move(tensors));
        if (kvflash_) {
            std::fill(kvflash_uploaded_epoch_.begin(), kvflash_uploaded_epoch_.end(), 0);
            std::fill(kvflash_res_tokens_.begin(), kvflash_res_tokens_.end(), 0);
            std::fill(kvflash_slot_r_.begin(), kvflash_slot_r_.end(), -1);
            std::fill(kvflash_recalled_.begin(), kvflash_recalled_.end(), 0);
            for (auto & sc : kvflash_precomputed_scores_) sc.clear();
        }
    }

    int slot_count() const override { return slots_.slot_count(); }
    int max_context() const override { return slots_.max_context(); }
    KvPoolTokens kv_pool_tokens() const override { return slots_.kv_pool_tokens(); }

    AdmitResult admit(uint64_t request_id, const std::vector<int32_t> & prompt,
                      const SamplerCfg & sampler) override;
    bool supports_images() const override;
    AdmitResult admit_images(uint64_t request_id, const std::vector<int32_t> & prompt,
                             const SamplerCfg & sampler, const ImagePromptHandle & images,
                             const PrefixStorePlan * prefix = nullptr) override;

    // Unified L1 (GPU block pins) + L2 (host snapshots) + L3 (disk via snapshot slots).
    bool supports_prefix_store() const override;
    bool supports_coop_kvflash_scores() const override { return kvflash_ != nullptr; }
    bool supports_image_prefix_keys() const override { return true; }
    bool prefix_store_in_backend_snapshots() const override { return true; }
    size_t estimate_prefix_store_bytes(int tokens) const override;
    size_t estimate_prefix_state_bytes(int tokens) const override;
    bool prefix_checkpoint_restorable(PrefixStoreRef ref) const override;
    AdmitResult admit_with_prefix(uint64_t request_id, const std::vector<int32_t> & prompt,
                                  const SamplerCfg & sampler, const PrefixStorePlan & plan) override;
    bool arm_followup_capture(int slot, PrefixCaptureTicket ticket, int restored_tokens) override;
    bool slot_committed_history(int slot, std::vector<int32_t> & out) const override;
    PrefixStoreEvent capture_slot_prefix(int slot, PrefixCaptureTicket ticket) override;
    bool drop_prefix_kv(PrefixStoreRef ref) override;
    void discard_prefix_store(PrefixStoreRef ref) override;
    void on_snapshot_changed(int index);
    void append_live_slots(std::vector<ModelBackend::MemoryReport::LiveSlot> & out) const;

    StepPlanLimits step_plan_limits(int decode_rows) const override;
    StepResult step(const StepPlan & plan) override;
    bool reserve_decode(const StepPlan & plan) override;

    size_t kv_offload_capacity() const override { return kvflash_ ? 0 : offload_.capacity(); }
    KvOffloadState kv_offload_state(int slot) const override { return offload_.state(slot); }
    uint64_t offload_host_bytes() const {
        uint64_t total = offload_.pinned_transfer_bytes();
        const int n = slots_.slot_count();
        for (int s = 0; s < n; ++s) total += offload_.state(s).bytes;
        if (kvflash_) total += (uint64_t)kvflash_->host_bytes_used() + kvflash_->pinned_transfer_bytes();
        return total;
    }
    KvOffloadFootprint kv_offload_footprint(int slot) const override {
        return slots_.kv_offload_footprint(slot);
    }
    bool offload_kv(int slot, size_t bytes, std::string & error) override;
    bool restore_kv(int slot, std::string & error) override;
    bool evict_kv(int slot, int32_t pending_token, std::string & error) override;
    bool kv_recomputable(int slot) const override;
    bool kv_restore_feasible(int slot) const override { return slots_.kv_restore_feasible(slot); }
    void retire(int slot) override;
    bool clear_idle_slot(int slot) override;
    bool token_is_eos(int32_t token) const override;
    int max_decode_tokens() const override;

private:
    struct SlotImages {
        ImagePromptHandle payload;
        MuseGlimmerImageRows rows;
        std::vector<int32_t> cache_key;
    };
    struct GpuPinnedPrefix {
        std::vector<uint32_t> blocks;
        int tokens = 0;
        uint64_t last_use = 0;
        uint64_t snapshot_generation = 0;
    };
    enum class PagedOutMode : uint8_t { None = 0, GatherArgmax, GatherLogits, AllArgmax, AllLogits };
    struct PagedStepGraph;

    int  checkpoint_index(PrefixStoreRef ref) const;
    void unpin_gpu_prefix(int index);
    const GpuPinnedPrefix * live_gpu_prefix(int index);
    bool pin_gpu_prefix(int index, int slot, int tokens);
    bool evict_one_gpu_prefix(int exclude_index = -1);
    bool short_of_blocks(const AdmitResult & result) const;
    void invalidate_restored_kv_checkpoint(int checkpoint, int also_slot = -1);
    const MuseGlimmerSnapshot * active_restored_base_snap(int slot, int target_tokens) const;
    bool save_paged_snapshot(int slot, int cur_pos, const MuseGlimmerSnapshot * base_snap,
                             MuseGlimmerSnapshot & out) const;
    bool restore_paged_snapshot(int slot, const MuseGlimmerSnapshot & snap,
                                const MuseGlimmerSnapshot * kv_from,
                                uint32_t shared_prefix_blocks) const;

    bool spec_enabled() const;
    int  solo_tree_budget() const;
    int  batched_chain_width(int n_lanes) const;

    AdmitResult admit_impl(uint64_t request_id,
                           const std::vector<int32_t> & prompt,
                           const SamplerCfg & sampler,
                           const PrefixStorePlan * plan,
                           const MuseGlimmerImagePrompt * img_payload,
                           const ImagePromptHandle * img_handle);

    DraftKvState * ensure_slot_draft_kv(int slot);
    void rebuild_kv_planes();
    bool init_spec_device_state();
    void reset_slot_state(int slot);
    bool upload_block_table(int slot, int first_block, const int32_t * blocks, int count);
    bool embed_tokens_for_slot(int slot, const int32_t * tokens, int first_pos, int count, float * dst);
    void set_tree_scratch_row(int row, int slot, int node, int pos);

    PagedStepGraph * acquire_paged_graph(int n_tokens, int max_kv_len, int gather_rows,
                                         PagedOutMode out_mode, bool capture,
                                         bool tree_mode, int tree_width, int n_tree_seqs);
    bool compute_paged_graph(PagedStepGraph * sg, int n_tokens, int smq_max_tokens,
                             const int32_t * parent_ids = nullptr, size_t n_parent_ids = 0,
                             const int32_t * tree_sizes = nullptr, size_t n_tree_sizes = 0);
    bool promote_accepted_kv(const std::vector<int64_t> & f_src, const std::vector<int64_t> & f_dst,
                             const std::vector<int64_t> & s_src, const std::vector<int64_t> & s_dst,
                             const std::vector<int64_t> & feat_src, const std::vector<int64_t> & feat_dst);

    bool run_ragged_step(const StepPlan & plan, StepResult & result);
    bool run_solo_tree_step(const StepInput & in, StepResult & result);
    bool run_batched_chain_step(const StepPlan & plan, StepResult & result);

    void kvflash_start_scorer_thread();
    void kvflash_stop_scorer_thread();
    void kvflash_enqueue_score(int slot, const std::vector<int32_t> & prompt);
    bool kvflash_score_pending(int slot);
    bool kvflash_take_score(int slot, std::vector<float> & out_scores,
                            double & out_ms, int & out_segs);
    void kvflash_arm_mode5_slot(int slot, const std::vector<int32_t> & prompt,
                                int res_tokens, int min_r_pos,
                                const std::vector<float> * pflash_scores = nullptr);
    void kvflash_init_slot(int slot, const std::vector<int32_t> & prompt,
                           int shared_tokens,
                           const std::vector<float> * pflash_scores = nullptr);
    bool kvflash_sync_slot_table(int slot, int cur_pos, int chunk_start_pos,
                                 int & out_res_tokens, int & out_prefix_res_tokens);

    MuseGlimmerBackend & b_;
    PagedKvPool & pool_;
    BatchSlotManager slots_;
    PagedKvOffload offload_;
    DenseStepLimitsConfig limits_cfg_;
    StepPlanScratch step_scratch_;

    // KVFlash 2.0 per-slot residency (null when disabled)
    std::unique_ptr<KvSlotResidency> kvflash_;
    std::vector<uint64_t> kvflash_uploaded_epoch_;
    std::vector<int> kvflash_res_tokens_;
    std::vector<int> kvflash_slot_r_;
    std::vector<int> kvflash_terminal_cut_;
    std::vector<uint8_t> kvflash_recalled_;
    std::vector<std::vector<float>> kvflash_precomputed_scores_;
    std::vector<int32_t> kvflash_active_blocks_;
    KvFlashAsyncScorer kvflash_scorer_;

    int max_blocks_per_seq_ = 0;
    std::vector<int32_t> host_full_bt_, host_kv_lens_, host_full_kv_lens_;
    std::vector<SlotImages> slot_images_;
    std::vector<uint8_t> slot_has_images_;
    std::vector<SuffixMatchIndex> slot_suffix_;
    std::vector<GpuPinnedPrefix> gpu_prefix_pins_;
    uint64_t gpu_prefix_clock_ = 0;
    std::vector<int> restored_kv_checkpoint_;
    std::vector<int> restored_kv_tokens_;
    std::vector<uint64_t> restored_kv_generation_;
    std::vector<int> slot_feature_valid_from_;

    std::vector<std::unique_ptr<DraftKvState>> slot_draft_kv_, dummy_draft_kv_;
    DraftKvBatchGraphCache batch_draft_graph_cache_;
    DFlash2BatchSelectorCache dflash2_selector_cache_;
    std::vector<float> mask_embed_;
    bool mask_embed_ready_ = false;
    bool sampled_verify_on_ = true;

    static constexpr size_t kMaxPagedGraphs = 16;
    std::vector<std::unique_ptr<PagedStepGraph>> paged_graphs_;
    ggml_gallocr_t shared_alloc_ = nullptr;
    const PagedStepGraph * active_graph_ = nullptr;
    PinnedStage step_io_stage_, draft_io_stage_;

    std::vector<void *> full_planes_, swa_planes_;
    size_t full_plane_rb_ = 0, swa_plane_rb_ = 0;

    std::vector<float> step_embeds_, step_logits_;
    std::vector<int32_t> step_positions_, step_active_slots_, step_query_positions_, step_full_query_positions_, step_gather_rows_, step_argmax_;
    std::vector<int64_t> step_full_write_rows_, step_swa_write_rows_, step_feat_write_rows_, prefill_rows_scratch_;
    std::vector<int32_t> prefill_blocks_scratch_;
    std::vector<int> staged_decode_scratch_;
    std::vector<std::pair<int, int>> staged_prefill_scratch_;
};

}  // namespace luce::common

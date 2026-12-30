// Inkling2SeqEngine — Concurrent N-slot 2DSD SeqEngine for Inkling 2 Mini.
//
// Shares all 128 MoE experts across N concurrent decoding sequences in ONE batched
// Prelude / Fused Multi-Pass Core / Fused Multi-Depth Coda GPU step via multi-slot
// contiguous 60-plane tree caches (`plane_eff = seq_slot * n_planes + plane`), while
// reusing single-slot prefill/commit/draft routines over zero-copy per-slot views
// and scaling 2DSD confidence/width with active slot count `N`.

#pragma once

#include "common/batching/batch_engine.h"
#include "common/batching/batch_slot_manager.h"
#include "common/batching/paged_kv_pool.h"
#include "common/model_backend.h"
#include "common/pinned_transfer.h"
#include "inkling2_2dsd_executor.h"
#include "inkling2_cache.h"
#include "inkling2_internal.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace luce::common {

class Inkling2Backend;

class Inkling2SeqEngine final : public BatchEngine {
public:
    Inkling2SeqEngine(Inkling2Backend & owner,
                      int max_concurrency,
                      int prefill_chunk);
    ~Inkling2SeqEngine() override;

    Inkling2SeqEngine(const Inkling2SeqEngine &) = delete;
    Inkling2SeqEngine & operator=(const Inkling2SeqEngine &) = delete;

    int slot_count() const override { return slots_.slot_count(); }
    int max_context() const override { return slots_.max_context(); }
    KvPoolTokens kv_pool_tokens() const override { return slots_.kv_pool_tokens(); }

    AdmitResult admit(uint64_t request_id,
                      const std::vector<int32_t> & prompt,
                      const SamplerCfg & sampler) override;

    bool supports_prefix_store() const override;
    bool prefix_store_in_backend_snapshots() const override { return true; }
    size_t estimate_prefix_store_bytes(int tokens) const override;
    size_t estimate_prefix_state_bytes(int tokens) const override;
    bool drop_prefix_kv(PrefixStoreRef checkpoint) override;
    bool prefix_checkpoint_restorable(PrefixStoreRef checkpoint) const override;
    AdmitResult admit_with_prefix(
            uint64_t request_id,
            const std::vector<int32_t> & prompt,
            const SamplerCfg & sampler,
            const PrefixStorePlan & plan) override;
    void discard_prefix_store(PrefixStoreRef checkpoint) override;
    bool arm_followup_capture(int slot, PrefixCaptureTicket ticket, int restored_tokens) override;
    bool slot_committed_history(int slot, std::vector<int32_t> & out) const override;
    PrefixStoreEvent capture_slot_prefix(int slot, PrefixCaptureTicket ticket) override;

    StepPlanLimits step_plan_limits(int decode_rows) const override;
    bool reserve_decode(const StepPlan & plan) override;
    StepResult step(const StepPlan & plan) override;
    void retire(int slot) override;
    bool clear_idle_slot(int slot) override;
    bool token_is_eos(int32_t token) const override;
    int max_decode_tokens() const override { return kInkling2TwoDSDMaxCommit; }

    // L1/L2/L3 residency lifecycle hooks called by Inkling2Backend.
    bool flush_deferred_slot(int slot);
    void flush_all_deferred_slots();
    void invalidate_live_slots();
    void clear_deferred_checkpoint_ref(int cp_idx);
    uint64_t host_state_bytes() const;
    void append_live_slots(
        std::vector<ModelBackend::MemoryReport::LiveSlot> & out) const;

    // Drop per-slot view graph workspaces before the backend frees/rebuilds multi_cache.
    void release_device_state();
    size_t shortlist_bytes() const;
    // Rebuild zero-copy per-slot views after multi_cache is reinstated.
    bool reinstate_device_state(int prefill_chunk);

private:
    static constexpr int kPrefixCheckpoints = ModelBackend::kMaxSlots;
    struct SlotState;

    bool init_slot_views();
    void reset_slot_session(int slot);
    int pick_slot(const std::vector<int32_t> & prompt, int restore_tokens = 0) const;
    int checkpoint_index(PrefixStoreRef checkpoint) const;
    bool checkpoint_active(const Inkling2Snapshot & s) const;
    void invalidate_slot_live_state(int slot);
    bool save_checkpoint(int slot, int cp_idx, Inkling2Snapshot & destination,
                         int tokens, const std::vector<int32_t> & token_ids,
                         const float * logits = nullptr, int n_vocab = 0,
                         bool state_only = false);
    PrefixStoreEvent capture_inline_prefix(int slot, PrefixCaptureTicket ticket,
                                           const std::vector<float> & logits);

    Inkling2Backend & owner_;
    ggml_backend_t backend_ = nullptr;
    const Inkling2Weights & weights_;
    Inkling2Cache & multi_cache_;
    int n_slots_ = 1;
    int prefill_chunk_ = 512;
    uint64_t use_seq_ = 0;
    PinnedTransfer transfer_;
    PagedKvPool pool_;
    BatchSlotManager slots_;
    std::vector<Inkling2Cache> slot_caches_;
    std::vector<std::unique_ptr<SlotState>> slot_state_;
};

} // namespace luce::common

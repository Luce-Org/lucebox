// Dynamic multi-slot concurrent serving for NemoChonk (C = 1..LUCE_MAX_CONCURRENCY).
// Each slot owns its own KV cache (and optional MTP state) with recurrent GDN
// states packed in a shared NemochonkSlotStates slab. Single-slot decode runs
// through the untouched solo path; multi-slot decode batches AR (B = 2..C) and
// greedy MTP verify (B = 2..4) across all active sequences.
#pragma once

#include "common/batching/batch_engine.h"
#include "common/batching/batch_slot_manager.h"
#include "common/batching/moe_batch_policy.h"
#include "common/model_backend.h"
#include "common/paged_attention_config.h"
#include "common/pinned_transfer.h"
#include "nemochonk_cache.h"
#include "nemochonk_image_prompt.h"

#include <memory>
#include <random>
#include <string>
#include <vector>

namespace luce::common {

class NemochonkBackend;
struct NemochonkL1TestAccess;

class NemochonkBatchEngine final : public BatchEngine {
    friend struct NemochonkL1TestAccess;
public:
    static constexpr int kMaxBatchedVerifySlots = kNemochonkMaxBatchedVerifySlots;

    explicit NemochonkBatchEngine(NemochonkBackend & backend);
    ~NemochonkBatchEngine() override;

    NemochonkBatchEngine(const NemochonkBatchEngine &) = delete;
    NemochonkBatchEngine & operator=(const NemochonkBatchEngine &) = delete;

    // Allocates caches for slots 1..n_slots-1. Returns false if the device is
    // out of memory.
    bool init(int n_slots, int n_mtp_slots);
    // Invalidates and frees cached stable graphs held on extra caches and all
    // batched decode/verify workspaces (e.g. before park() frees weight buffers).
    void clear_stable_graphs();
    // Flushes any deferred checkpoints and clears live L1 residency state on
    // all slots (e.g. around park()/unpark() or cache zeroing).
    void invalidate_live_slots();
    bool flush_deferred_slot(int slot);
    bool flush_all_deferred_slots();
    void clear_deferred_checkpoint_ref(int cp_idx);
    bool has_active_slots() const;
    size_t extra_caches_bytes() const;
    void graph_workspace_bytes(size_t & target_bytes, size_t & expert_bytes) const;
    bool release_device_state(std::string & error);
    bool reinstate_device_state();
    int cache_count() const;
    const NemochonkCache & cache_at(int i) const;
    uint64_t host_state_bytes() const;
    void append_live_slots(
        std::vector<ModelBackend::MemoryReport::LiveSlot> & out) const;

    int slot_count() const override { return n_slots_; }
    int max_context() const override;

    AdmitResult admit(uint64_t request_id,
                      const std::vector<int32_t> & prompt,
                      const SamplerCfg & sampler) override;
    AdmitResult admit_bounded(uint64_t request_id,
                              const std::vector<int32_t> & prompt,
                              const SamplerCfg & sampler,
                              int max_new_tokens,
                              const AdmitMeta & meta) override;

    bool supports_images() const override;
    AdmitResult admit_images(uint64_t request_id,
                             const std::vector<int32_t> & prompt,
                             const SamplerCfg & sampler,
                             const ImagePromptHandle & images,
                             const PrefixStorePlan * prefix = nullptr) override;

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
    StepResult step(const StepPlan & plan) override;
    void retire(int slot) override;
    bool clear_idle_slot(int slot) override;
    bool token_is_eos(int32_t token) const override;
    int max_decode_tokens() const override;

private:
    friend struct NemochonkResidencyTestAccess;
    struct Slot {
        bool occupied = false;
        uint64_t request_id = 0;
        SamplerCfg sampler;
        std::mt19937_64 rng;
        std::vector<int32_t> prompt;
        int prefill_pos = 0;
        std::vector<int32_t> history;  // generated tokens, for sampler penalties
        int32_t pending = -1;
        std::vector<float> pending_h;
        bool mtp_ok = false;
        ImagePromptHandle image_handle;
        NemochonkImageRows image_rows;
        bool has_images = false;
        int first_image_begin = -1;
        std::vector<int> prefill_cuts;
        PrefixCaptureTicket pending_capture;
        // L1 residency state retained across retire() for in-VRAM reuse.
        std::vector<int32_t> last_committed_tokens;
        uint64_t last_used_seq = 0;
        bool last_mtp_ok = false;
        std::vector<float> last_pending_h;
        bool last_had_images = false;
        bool live_dirty = false;
        int deferred_checkpoint = -1;
    };

    // Prefix-store payloads live directly in owner_.snapshots_[0..63] (with
    // displaced incumbents preserved in owner_.displaced_snapshots_[0..63]
    // for L3 Disk Session Cache eviction writes).
    static constexpr int kPrefixCheckpoints = ModelBackend::kMaxSlots;

    NemochonkBackend & owner_;
    int n_slots_ = 1;
    int n_mtp_slots_ = 0;
    std::vector<NemochonkCache> extra_caches_;
    // Metadata-only tensor descriptors (no backing buffer) so prefix size
    // estimates remain exact while device caches are released.
    NemochonkCache prefix_layout_cache_;
    std::vector<Slot> slots_;
    std::vector<NemochonkBatchedWorkspace> batched_ws_;
    uint64_t ws_use_seq_ = 0;
    MoeBatchedSpecArbiter spec_arbiter_;
    uint64_t use_seq_ = 0;
    PinnedTransfer transfer_;

    int active_slots() const;
    bool allocate_extra_caches(int max_ctx);
    NemochonkCache & cache_of(int slot);
    const NemochonkCache & cache_of(int slot) const;
    int pick_slot(const std::vector<int32_t> & prompt, int restore_tokens = 0) const;
    bool checkpoint_active(const NemochonkSnapshot & s) const;
    int checkpoint_index(PrefixStoreRef checkpoint) const;
    void invalidate_slot_live_state(int slot);
    void flush_or_drop_deferred_slot(int slot);
    bool save_checkpoint(int slot, int cp_idx, NemochonkSnapshot & destination,
                         int tokens, const std::vector<int32_t> & token_ids,
                         const float * logits = nullptr, int n_vocab = 0,
                         bool state_only = false);
    bool restore_checkpoint(int slot, const NemochonkSnapshot & checkpoint,
                            const NemochonkSnapshot * kv_source,
                            bool skip_kv, bool skip_mtp_kv);
    PrefixStoreEvent capture_inline_prefix(int slot, PrefixCaptureTicket ticket,
                                           const std::vector<float> & logits);
    void reset_recurrent_only(int slot);
    void reset_slot_state(int slot);
    AdmitResult admit_impl(uint64_t request_id,
                           const std::vector<int32_t> & prompt,
                           const SamplerCfg & sampler);

    PrefillOutput prefill_slot(int slot, int max_tokens);
    DecodeOutput decode_slot(int slot, int32_t input_token, bool allow_spec);
    enum class BatchStatus { Ineligible, Ok, Fatal };
    DecodeOutput decode_ar(int slot, int32_t input_token);
    DecodeOutput decode_mtp(int slot, int32_t input_token, int k);
    bool can_verify_mtp_batch(const std::vector<StepInput> & inputs) const;
    NemochonkBatchedWorkspace & select_batched_workspace(
        const NemochonkCache * const * caches, int n_slots,
        int rows_per_slot, bool verify, bool want_hidden,
        bool full_logits, bool need_greedy);
    bool reclaim_graph_workspaces_for_oom();
    BatchStatus decode_ar_batch(const std::vector<StepInput> & inputs,
                                bool record_arbiter_plain,
                                std::vector<DecodeOutput> & outputs,
                                std::string & fatal_error);
    BatchStatus decode_mtp_batch(const std::vector<StepInput> & inputs,
                                 std::vector<DecodeOutput> & outputs,
                                 std::string & fatal_error);
    bool rollback_slot(int slot, int total_rows, int retained_rows);
    bool embed_tokens(const int32_t * tokens, int n, std::vector<float> & out);
};

}  // namespace luce::common

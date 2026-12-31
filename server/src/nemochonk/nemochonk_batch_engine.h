// Two-slot concurrent serving for NemoChonk. Each slot owns its own KV /
// recurrent cache and MTP state; the scheduler drives both slots through
// step(). Weights and the execution graph are shared, and the slots are
// advanced sequentially inside one step (single scheduler thread).
#pragma once

#include "common/batching/batch_engine.h"
#include "common/batching/batch_slot_manager.h"
#include "common/model_backend.h"
#include "common/pinned_transfer.h"
#include "nemochonk_cache.h"
#include "nemochonk_image_prompt.h"

#include <array>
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
    static constexpr int kSlots = 2;

    explicit NemochonkBatchEngine(NemochonkBackend & backend, int max_slots = kSlots);
    ~NemochonkBatchEngine() override;

    NemochonkBatchEngine(const NemochonkBatchEngine &) = delete;
    NemochonkBatchEngine & operator=(const NemochonkBatchEngine &) = delete;

    // Allocates the second cache when slot_count_ >= 2. Returns false if the device is out of memory.
    bool init();
    // Invalidates and frees cached stable graphs held on slot 1's cache (e.g.
    // before park() frees weight buffers).
    void clear_stable_graphs();
    // Flushes any deferred checkpoints and clears live L1 residency state on
    // all slots (e.g. around park()/unpark() or cache zeroing).
    void invalidate_live_slots();
    bool flush_deferred_slot(int slot, bool drop_on_fail = true);
    void flush_all_deferred_slots();
    void clear_deferred_checkpoint_ref(int cp_idx);
    void drain_invalidated_prefix_slots(std::vector<int> & out_slots) override;
    bool has_cache1() const { return cache1_ready_ && cache1_.buf != nullptr; }
    bool has_active_slots() const;
    size_t cache1_bytes() const;
    bool release_device_state(std::string & error);
    bool reinstate_device_state();
    const NemochonkCache & cache1() const { return cache1_; }
    uint64_t host_state_bytes() const;
    void append_live_slots(
        std::vector<ModelBackend::MemoryReport::LiveSlot> & out) const;

    int slot_count() const override { return slot_count_; }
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
        int last_checkpoint_idx = -1;
        uint64_t last_checkpoint_gen = 0;
        // Two-pass DSA recall tail state (active only when cache.kvflash != nullptr)
        bool tail_saved = false;
        bool tail_pass_done = false;
        int  tail_pos = -1;
        NemochonkGdnStateSave tail_gdn_save;
        std::vector<float> tail_pending_h;
        bool tail_mtp_ok = false;
        int  tail_mtp_cur_pos = 0;
    };

    // Prefix-store payloads live directly in owner_.snapshots_[0..63] (with
    // displaced incumbents preserved in owner_.displaced_snapshots_[0..63]
    // for L3 Disk Session Cache eviction writes).
    static constexpr int kPrefixCheckpoints = ModelBackend::kMaxSlots;

    NemochonkBackend & owner_;
    int slot_count_ = kSlots;
    NemochonkCache cache1_;
    bool cache1_ready_ = false;
    // Metadata-only tensor descriptors (no backing buffer) so prefix size
    // estimates remain exact while device caches are released.
    NemochonkCache prefix_layout_cache_;
    Slot slots_[kSlots];
    uint64_t use_seq_ = 0;
    uint64_t snapshot_gen_ = 0;
    std::vector<int> invalidated_prefix_slots_;
    PinnedTransfer transfer_;

    void record_invalidated_prefix_slot(int cp_idx);
    void clear_invalidated_prefix_slot(int cp_idx);
    void rollback_captured_checkpoint(int cp_idx);

    NemochonkCache & cache_of(int slot);
    const NemochonkCache & cache_of(int slot) const;
    int pick_slot(const std::vector<int32_t> & prompt, int restore_tokens = 0) const;
    bool checkpoint_active(const NemochonkSnapshot & s) const;
    int checkpoint_index(PrefixStoreRef checkpoint) const;
    void invalidate_slot_live_state(int slot);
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
    enum class PairStatus { Ineligible, Ok, Fatal };
    DecodeOutput decode_ar(int slot, int32_t input_token);
    DecodeOutput decode_mtp(int slot, int32_t input_token, int k);
    PairStatus decode_mtp_pair(const StepInput & in0, const StepInput & in1,
                               DecodeOutput & out0, DecodeOutput & out1,
                               std::string & fatal_error);
    bool rollback_slot(int slot, int total_rows, int retained_rows);
    bool embed_tokens(const int32_t * tokens, int n, std::vector<float> & out);
};

}  // namespace luce::common

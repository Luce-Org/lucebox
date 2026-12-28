// Two-slot concurrent serving for NemoChonk. Each slot owns its own KV /
// recurrent cache and MTP state; the scheduler drives both slots through
// step(). Weights and the execution graph are shared, and the slots are
// advanced sequentially inside one step (single scheduler thread).
#pragma once

#include "common/batching/batch_engine.h"
#include "common/model_backend.h"
#include "nemochonk_cache.h"
#include "nemochonk_image_prompt.h"

#include <array>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace luce::common {

class NemochonkBackend;

class NemochonkBatchEngine final : public BatchEngine {
public:
    static constexpr int kSlots = 2;

    explicit NemochonkBatchEngine(NemochonkBackend & backend);
    ~NemochonkBatchEngine() override;

    NemochonkBatchEngine(const NemochonkBatchEngine &) = delete;
    NemochonkBatchEngine & operator=(const NemochonkBatchEngine &) = delete;

    // Allocates the second cache. Returns false if the device is out of memory.
    bool init();
    // Invalidates and frees cached stable graphs held on slot 1's cache (e.g.
    // before park() frees weight buffers).
    void clear_stable_graphs();
    bool has_cache1() const { return cache1_ready_ && cache1_.buf != nullptr; }
    bool has_active_slots() const;
    size_t cache1_bytes() const;
    bool release_device_state(std::string & error);
    bool reinstate_device_state();
    const NemochonkCache & cache1() const { return cache1_; }
    uint64_t host_state_bytes() const;
    void append_checkpoint_memory(
        std::vector<ModelBackend::MemoryReport::Snapshot> & out) const;

    int slot_count() const override { return kSlots; }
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
    size_t estimate_prefix_store_bytes(int tokens) const override;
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
    };

    // Prefix-store payloads live here rather than in the backend's snapshot
    // slots: the batch engine has two caches, while the single-sequence
    // snapshot API owns one. Checkpoints are compact: attention rows only up
    // to cur_pos, full recurrent/conv state, and the MTP cache/hidden row when
    // live. That keeps a 17k-token prefix a few hundred MB rather than the
    // full 500k cache, so captures and restores cost milliseconds.
    struct Checkpoint {
        int cur_pos = 0;
        std::vector<std::vector<uint8_t>> k, v, indexer_k;
        std::vector<std::vector<uint8_t>> state, conv;
        std::vector<uint8_t> mtp_k, mtp_v, mtp_indexer_k;
        int mtp_tokens = 0;
        bool has_mtp = false;
        std::vector<float> pending_h;
        std::vector<int32_t> tokens;
    };
    static constexpr int kPrefixCheckpoints = 64;
    std::array<Checkpoint, kPrefixCheckpoints> checkpoints_{};

    NemochonkBackend & owner_;
    NemochonkCache cache1_;
    bool cache1_ready_ = false;
    int    prefix_max_ctx_ = 0;
    int    prefix_mtp_max_ctx_ = 0;
    int    prefix_n_layer_ = 0;
    size_t prefix_per_token_bytes_ = 0;
    size_t prefix_mtp_per_token_bytes_ = 0;
    size_t prefix_fixed_bytes_ = 0;
    Slot slots_[kSlots];

    NemochonkCache & cache_of(int slot);
    const NemochonkCache & cache_of(int slot) const;

    int checkpoint_index(PrefixStoreRef checkpoint) const;
    void free_checkpoint(Checkpoint & checkpoint);
    bool save_checkpoint(int slot, Checkpoint & checkpoint, int tokens,
                         int32_t last_tok, const std::vector<float> & logits);
    bool restore_checkpoint(int slot, const Checkpoint & checkpoint);
    PrefixStoreEvent capture_inline_prefix(int slot, PrefixCaptureTicket ticket,
                                           const std::vector<float> & logits);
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

#pragma once

#include "common/batching/batch_step_common.h"
#include "common/batching/batch_engine.h"
#include "common/batching/paged_kv_offload.h"
#include "common/batching/batch_slot_manager.h"
#include "common/model_backend.h"
#include "deepseek4_internal.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace luce::common {

class DeepSeek4Backend;

// A batched image request's prompt prefix, prefilled into its slot's staging
// cache over several steps before it is copied into the paged slot.
struct DeepSeek4StagedPrefill {
    ImagePromptHandle images;   // empty for a text prompt
    uint64_t request_id = 0;    // identifies the request across slot reuse
    std::vector<int32_t> prompt;
    int prefix = 0;
    DeepSeek4Cache * staging = nullptr;
    bool deferred_start = false; // queued for the shared text staging cache
    int done = 0;        // leading prompt rows already in `staging`
    int restored = 0;    // of those, the rows a prefix checkpoint restored
    std::vector<int> cuts;  // rows a chunk must end at (restore points), ascending
    std::vector<float> captured_features; // trailing <= n_swa DSpark features
    std::string error;   // set once the request cannot finish
    bool finished() const { return !error.empty() || done >= prefix; }
    // Where the next chunk must end.
    int stop() const {
        const auto next = std::upper_bound(cuts.begin(), cuts.end(), done);
        return next != cuts.end() ? *next : prefix;
    }
};

// Exact concurrent serving path for DeepSeek4. Model state remains in
// DeepSeek4PagedCache; this class owns only scheduler-facing slot state and
// the host mirror of the model's block table.
class DeepSeek4BatchEngine final : public BatchEngine {
public:
    DeepSeek4BatchEngine(DeepSeek4Backend & backend, PagedKvPool & pool,
                       int max_ctx, uint32_t table_stride);
    ~DeepSeek4BatchEngine() override;

    int slot_count() const override { return slots_.slot_count(); }
    int max_context() const override { return slots_.max_context(); }
    KvPoolTokens kv_pool_tokens() const override { return slots_.kv_pool_tokens(); }
    AdmitResult admit(uint64_t request_id, const std::vector<int32_t> & prompt,
                      const SamplerCfg & sampler) override;
    StepResult step(const StepPlan & plan) override;
    StepPlanLimits step_plan_limits(int decode_rows) const override;
    bool reserve_decode(const StepPlan & plan) override;
    size_t kv_offload_capacity() const override { return offload_.capacity(); }
    KvOffloadState kv_offload_state(int slot) const override { return offload_.state(slot); }
    KvOffloadFootprint kv_offload_footprint(int slot) const override {
        return slots_.kv_offload_footprint(slot);
    }
    bool offload_kv(int slot, size_t bytes, std::string & error) override;
    bool restore_kv(int slot, std::string & error) override;
    bool evict_kv(int slot, int32_t pending_token, std::string & error) override;
    bool kv_recomputable(int slot) const override;
    bool kv_restore_feasible(int slot) const override {
        return slots_.kv_restore_feasible(slot);
    }
    void retire(int slot) override;
    bool token_is_eos(int32_t token) const override;
    bool supports_images() const override;
    AdmitResult admit_images(uint64_t request_id,
                             const std::vector<int32_t> & prompt,
                             const SamplerCfg & sampler,
                             const ImagePromptHandle & images,
                             const PrefixStorePlan * prefix = nullptr) override;
    // Prefix checkpoints (text prompts staged under --ds4-prefill sparse).
    bool supports_prefix_store() const override;
    size_t estimate_prefix_store_bytes(int tokens) const override;
    AdmitResult admit_with_prefix(uint64_t request_id,
                                  const std::vector<int32_t> & prompt,
                                  const SamplerCfg & sampler,
                                  const PrefixStorePlan & plan) override;
    void discard_prefix_store(PrefixStoreRef checkpoint) override;
    size_t estimate_prefix_state_bytes(int tokens) const override;
    bool drop_prefix_kv(PrefixStoreRef checkpoint) override;
    size_t checkpoint_resident_bytes() const;
    size_t offload_host_bytes() const;
    void append_checkpoint_memory(
        std::vector<ModelBackend::MemoryReport::Snapshot> & out) const;

private:
    AdmitResult admit_slot(uint64_t request_id, const std::vector<int32_t> & prompt,
                           const SamplerCfg & sampler);
    AdmitResult admit_text(uint64_t request_id, const std::vector<int32_t> & prompt,
                           const SamplerCfg & sampler, const std::vector<int> & restore_points);
    // Stage a text prompt through the layer-major sparse path (only with
    // --ds4-prefill sparse), cut at `restore_points` and from `from` when
    // given; false leaves it on the gathered prefill.
    bool stage_text_prompt(uint64_t request_id, int slot,
                           const std::vector<int32_t> & prompt,
                           const std::vector<int> & restore_points,
                           const DeepSeek4Snapshot * from = nullptr,
                           const DeepSeek4Snapshot * rows_from = nullptr);
    bool set_block(int slot, int logical, int32_t physical);
    void fail_prefill(int slot, std::vector<PrefillOutput> & outputs,
                      const std::string & error);

    // Requests still being staged (images, or text under --ds4-prefill
    // sparse): their slots hold the prompt minus
    // its last token as seeded blocks. Every step advances them by one shared
    // pass (so decode keeps running between passes) and copies each finished
    // one into its paged slot; until then the slot's last-token prefill waits.
    struct PendingImage {
        int slot = -1;
        DeepSeek4StagedPrefill staged;
        PrefixCaptureTicket capture;  // saved once `staged` reaches its cut
    };
    std::vector<PendingImage> pending_images_;
    // The shared pass in flight: it runs a few layers per step and cannot be
    // abandoned half-way, so members that retire meanwhile are just skipped
    // when it completes, and their slots' staging caches stay busy until then.
    struct StagedPass {
        struct Member {
            int slot = -1;
            ImagePromptHandle images;  // keeps the pass's image rows alive
            uint64_t request_id = 0;   // identifies the request (text too)
            int rows = 0;
        };
        DeepSeek4PrefillPass pass;
        std::vector<Member> members;
        int slices = 0;
        std::chrono::steady_clock::time_point started;
    };
    std::unique_ptr<StagedPass> staged_pass_;
    bool staging_in_flight(int slot) const;
    bool shared_staging_busy() const;
    PendingImage * pending_image(int slot);
    void advance_pending_images(bool decoding, bool idle);

    // Checkpoint id N is checkpoints_[N - 1]: a host snapshot of a staging
    // cache at a prompt cut, with the tokens it holds.
    struct Checkpoint {
        DeepSeek4Snapshot snap;
        std::vector<int32_t> tokens;
    };
    Checkpoint * find_checkpoint(PrefixStoreRef ref);
    bool arm_capture(int slot, PrefixCaptureTicket ticket);
    void save_capture(PendingImage & pending);
    void report_captures(std::vector<PrefillOutput> & outputs);

    DeepSeek4Backend & b_;
    BatchSlotManager slots_;
    PagedKvOffload offload_;
    uint32_t stride_ = 0;
    std::vector<int32_t> host_tables_;
    StepPlanScratch step_scratch_;
    // Slots whose KV holds image rows: token history cannot rebuild them.
    std::vector<uint8_t> slot_has_images_;
    std::vector<Checkpoint> checkpoints_;
    // Per slot: the outcome of its capture, reported with the slot's next
    // planned prefill output (a step may only answer planned slots).
    std::vector<PrefixStoreEvent> capture_events_;
    // Batched DSpark speculative decode state for paged concurrency.
    static constexpr int kMaxSpecRollbackTokens = 6;
    struct SlotSpecState {
        std::vector<float> feat_win;  // [2 * n_swa * feat_row] sliding buffer
        int feat_start = 0;           // oldest valid row index in feat_win
        int feat_len = 0;             // valid rows in feat_win (0..n_swa)
        const float * feat_data(size_t feat_row) const {
            return feat_len > 0 ? (feat_win.data() + (size_t) feat_start * feat_row) : nullptr;
        }
        void reset() {
            feat_start = 0;
            feat_len = 0;
        }
    };
    void trim_decode_graphs_if_low_vram(int rows);
    bool spec_active() const;
    int spec_verify_width(const StepPlan & plan) const;
    void append_slot_features(int slot, const float * src, int n_rows);
    void reset_slot_spec(int slot);
    bool ensure_raw_rollback_buffer();
    StepResult batched_dspark_step(const StepPlan & plan, int q_cap);

    std::vector<SlotSpecState> slot_spec_;
    ggml_backend_buffer_t raw_rb_buf_ = nullptr;
    uint8_t * raw_rb_base_ = nullptr;
    size_t raw_rb_layer_stride_ = 0;
    size_t raw_rb_slot_stride_ = 0;
    size_t raw_rb_row_bytes_ = 0;
    // Batched DSpark per-step scratch buffers.
    std::vector<int32_t> spec_slot_ids_;
    std::vector<int32_t> spec_seeds_;
    std::vector<int> spec_committed_;
    std::vector<int> spec_ctx_lens_;
    std::vector<const float *> spec_ctx_ptrs_;
    std::vector<int32_t> spec_noise_ids_;
    std::vector<float> spec_noise_embed_;
    std::vector<float> spec_draft_hidden_;
    std::vector<float> spec_cand_hidden_;
    std::vector<int32_t> spec_draft_tokens_;
    std::vector<float> spec_capture_out_;
    Ds4VerifyWindowRows spec_window_rows_;
    std::vector<BatchSlotManager::StepAppend> spec_appends_;
    std::vector<int> spec_verify_pos_;
    std::vector<int> spec_lane_base_;
    std::vector<std::vector<std::pair<float, int>>> spec_dist_rows_;
    std::vector<int32_t> spec_row_hist_;
    std::vector<float> plain_capture_out_;
    uint64_t spec_total_steps_ = 0;
    uint64_t spec_total_offered_ = 0;
    uint64_t spec_total_accepted_ = 0;
    double spec_tm_draft_ms_ = 0.0;
    double spec_tm_head_ms_ = 0.0;
    double spec_tm_verify_ms_ = 0.0;
    double spec_tm_rb_ms_ = 0.0;

    // Reused per-step scratch buffers to avoid hot-loop heap churn.
    struct PrefillLane {
        int slot = -1;
        int lane = -1;
        bool commit = false;
    };
    std::vector<int32_t> lane_tokens_;
    std::vector<int64_t> lane_positions_;
    std::vector<int32_t> lane_slots_;
    std::vector<int> decode_lanes_;
    std::vector<PrefillLane> prefill_lanes_;
    std::vector<float> step_embeddings_;
    std::vector<int32_t> compact_tables_;
    std::vector<uint8_t> logit_lanes_;
    std::vector<float> step_logits_;
    std::vector<int32_t> step_argmax_;
    std::vector<int64_t> prefill_rows_scratch_;
    std::vector<int32_t> prefill_blocks_scratch_;
    std::vector<int> staged_decode_scratch_;
    std::vector<std::pair<int, int>> staged_prefill_scratch_;
};

} // namespace luce::common

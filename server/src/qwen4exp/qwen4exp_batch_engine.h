#pragma once

#include "common/batching/batch_step_common.h"
#include "common/batching/moe_batch_policy.h"
#include "common/batching/paged_kv_pool.h"
#include "common/batching/batch_engine.h"
#include "common/batching/batch_slot_manager.h"
#include "common/model_backend.h"
#include "common/prompt_lookup.h"
#include "qwen4exp_cache.h"
#include "qwen4exp_graph.h"
#include "qwen4exp_mtp.h"
#include "qwen4exp_recall.h"
#include "qwen35/qwen35_image_request.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace luce::common {

struct Qwen4ExpRow;

struct Qwen4ExpRecallConfig {
    int mode = 0;
    int queries = 0;
    int tail = kQ4RecallTailDefault;
};

// N-way independent-slot engine. Each slot owns a full cache; the pool is
// admission/headroom bookkeeping only (there is no paged KV).
//
// Prefill advances in fixed granules: every prompt forward ends one granule
// after the previous one, or earlier at a restore point (the plan's chat
// boundaries and cache cuts, as the single-slot path cuts), a capture boundary
// or the prompt's end, whatever else the step carries. So a prompt's numerics
// depend neither on concurrent load nor on what the prefix cache holds. While
// other slots decode, a step runs one granule in total, so a long prompt never
// holds the live streams for more than one.
//
// Prefix checkpoints are prefix-sized copies of a slot cache (qwen4exp
// snapshots, the same payload the single-slot path keeps) on `snapshot_store`,
// the device or system memory, restorable into any slot of the same layout.
// The scheduler owns their identities (1..kPrefixCheckpoints) and LRU policy;
// the engine enforces the backend's byte allowance on capture. Served by a
// backend, they live in its snapshot slots (use_backend_snapshots), where the
// disk session cache writes and reads them; a capture keeps the checkpoint it
// replaces there until the scheduler claims it. A checkpoint a
// deeper one supersedes can keep its point state alone (drop_prefix_kv) and
// restores with the deeper one's rows (PrefixStorePlan::restore_kv).
//
// Every slot's cache carries the MTP draft layer and verify rollback state; the first slot's covers the widest verify
// (its rollback buffers are close to 1 GiB), the others' at most kQwen4ExpBatchedVerifyRows rows. Admission takes the
// lowest free slot, so a request arriving at an idle server lands there. It drafts and verifies like the single-slot
// loop while it is the only decoder with nothing prefilling, returning accepted drafts as committed tokens (with an
// adaptive width, prompt-lookup drafts are verified there too). Requests decoding together (or one alone on another
// slot), greedy or sampled, either draft rows - 1 tokens each and verify them all in one multi-slot graph
// (qwen4exp_verify_batched; rows is kQwen4ExpBatchedVerifyRows, or fewer when the caches' draft cap is lower), so the
// experts a step reads serve every slot's drafts, or decode one token each in the batched graph, which still returns
// each slot's final HC residual, so the draft layers stay caught up and drafting resumes. The step takes the mode
// that has committed more tokens per second at that many slots (spec_arbiter_), unless a test forces one
// (set_decode_mode). Every pick is computed where the multi-slot rows compute it, so a request's text does not depend
// on the other requests or the mode. The draft layer's state sits in the cache (K/V, mtp_prev_hidden at
// mtp_prev_pos) at every prompt-chunk boundary, where prefix snapshots capture it.
class Qwen4ExpBatchEngine final : public BatchEngine {
public:
    static constexpr int kPrefixCheckpoints = 64;
    // How decoding slots beside each other step (above): measured, or always verify (where the plan allows it) or
    // always plain. Tests force each mode to check both against the requests' alone streams.
    enum class DecodeMode { measured, verify, plain };
    using Q4RecallConfig = Qwen4ExpRecallConfig;
    using ImageEncoder = std::function<bool(const Qwen35ImagePrompt &, Qwen35ImageRows &, std::string &)>;

    Qwen4ExpBatchEngine(ggml_backend_t backend, const Qwen4ExpWeights & weights,
                      std::vector<Qwen4ExpCache *> caches, int max_ctx,
                      int prefill_granule = 512, size_t prefix_allowance = 0,
                      int verify_width = 1, AdaptiveSpecWidth * mtp_width = nullptr,
                      SpecWidthCostMemory * mtp_costs = nullptr, ggml_backend_t snapshot_store = nullptr,
                      PromptLookupPolicy * lookup_policy = nullptr, Qwen4ExpRecallConfig recall = {},
                      const void * image_owner = nullptr, ImageEncoder encode_images = {});
    ~Qwen4ExpBatchEngine() override;

    int slot_count() const override { return slots_.slot_count(); }
    int max_context() const override { return slots_.max_context(); }
    KvPoolTokens kv_pool_tokens() const override { return slots_.kv_pool_tokens(); }
    uint64_t dynamic_memory_bytes() const override {
        uint64_t total = 0;
        for (const Qwen4ExpCache * c : caches_) {
            if (c && c->kvflash) {
                const int64_t hb = c->kvflash->stats().host_bytes;
                if (hb > 0) total += static_cast<uint64_t>(hb);
            }
        }
        return total;
    }
    AdmitResult admit(uint64_t request_id, const std::vector<int32_t> & prompt,
                      const SamplerCfg & sampler) override;
    bool supports_images() const override { return image_owner_ != nullptr && static_cast<bool>(encode_images_); }
    AdmitResult admit_images(uint64_t request_id, const std::vector<int32_t> & prompt,
                             const SamplerCfg & sampler, const ImagePromptHandle & images,
                             const PrefixStorePlan * prefix = nullptr) override;
    bool supports_prefix_store() const override { return prefix_allowance_ > 0; }
    bool prefix_store_in_backend_snapshots() const override { return checkpoints_ != own_checkpoints_.data(); }
    // Keep the checkpoints in the backend's snapshot slots and the ones captures replace beside them
    // (kPrefixCheckpoints of each), from before the first admission on.
    void use_backend_snapshots(Qwen4ExpSnapshot * checkpoints, Qwen4ExpSnapshot * displaced);
    size_t estimate_prefix_store_bytes(int tokens) const override;
    AdmitResult admit_with_prefix(uint64_t request_id, const std::vector<int32_t> & prompt,
                                  const SamplerCfg & sampler, const PrefixStorePlan & plan) override;
    void discard_prefix_store(PrefixStoreRef checkpoint) override;
    bool arm_followup_capture(int slot, PrefixCaptureTicket ticket, int restored_tokens) override;
    size_t estimate_prefix_state_bytes(int tokens) const override;
    bool drop_prefix_kv(PrefixStoreRef checkpoint) override;
    StepPlanLimits step_plan_limits(int decode_rows) const override;
    bool reserve_decode(const StepPlan & plan) override;
    StepResult step(const StepPlan & plan) override;
    void retire(int slot) override;
    bool clear_idle_slot(int slot) override;
    bool token_is_eos(int32_t token) const override;
    // A step of the MTP slot alone emits its accepted drafts and the verified token, at most the slot cache's draft
    // cap plus one (a fixed --verify-width, or QWEN4EXP_MTP_MAX_VERIFY when adaptive), so the scheduler keeps
    // drafting while a thinking budget is still open and hands off to single tokens only near its close.
    int max_decode_tokens() const override { return mtp_slot_ >= 0 ? caches_[(size_t) mtp_slot_]->mtp_draft + 1 : 1; }
    void set_decode_mode(DecodeMode mode) {
        decode_mode_ = mode;
        spec_arbiter_.set_mode(
            mode == DecodeMode::verify ? MoeBatchedSpecArbiter::Mode::verify
            : mode == DecodeMode::plain ? MoeBatchedSpecArbiter::Mode::plain
                                        : MoeBatchedSpecArbiter::Mode::measured);
    }

    // Model switching (Qwen4ExpBackend::release_gpus): drops every graph workspace built over the caches, whose
    // device memory goes next. The checkpoints and each slot's bookkeeping stay. No sequence may be live.
    void release_device_state();
    // The caches were rebuilt in place: the prompt chunk the planner chose this time.
    void reinstate_device_state(int prefill_granule) { prefill_granule_ = std::max(prefill_granule, 1); }

    // Append per-slot residency metadata for ModelBackend::MemoryReport.
    void append_live_slots(std::vector<ModelBackend::MemoryReport::LiveSlot> & out) const;

private:
    friend struct Qwen4ExpPrefixTest;
    AdmitResult admit_cold(uint64_t request_id, const std::vector<int32_t> & prompt,
                           const SamplerCfg & sampler, bool reset_state = true,
                           int restore_tokens = 0);
    // `rows`: the deeper checkpoint a state-only `checkpoint` takes its rows from.
    bool restore_prefix(int slot, const std::vector<int32_t> & prompt, PrefixStoreRef checkpoint,
                        PrefixStoreRef rows = {});
    PrefixStoreEvent capture_prefix(int slot, PrefixCaptureTicket ticket);
    int checkpoint_index(PrefixStoreRef checkpoint) const;
    // Rows the slot's next prompt forward covers: up to one granule, the next
    // restore point, a pending capture boundary, the prompt's end and `max_tokens`.
    int prefill_segment(int slot, int max_tokens) const;
    // Pairs (trunk hidden h_p, token x_{p+1}) of the MTP slot not yet through the
    // draft layer, from position `pos`. Between steps `h` has one more row than
    // `tok`: the scheduler's pending token completes the last pair.
    struct MtpState {
        bool live = false;
        uint64_t vocab_owner = 0;
        Qwen4ExpMtpPending pending;   // excludes the token the scheduler feeds next
        int context = 0;   // the prompt length: the width controller's context range
        long long drafts = 0, accepted = 0, steps = 0, tokens = 0;
        double decode_s = 0.0, draft_s = 0.0, verify_s = 0.0;
        uint64_t verify_builds = 0;
        // Prompt lookup (adaptive width only): the slot's sequence so far, through `lookup_len` tokens of its
        // sample history and then the token it fed last.
        PromptLookup lookup;
        size_t lookup_len = 0;
        long long lookup_rounds = 0, lookup_drafts = 0, lookup_accepted = 0;
    };
    bool mtp_capable(int slot) const;
    bool mtp_prefill(int slot, const int32_t * tokens, int n, int pos0,
                     std::vector<float> & logits, const Qwen4ExpInputs * inputs = nullptr);
    // A prompt chunk's host inputs (embeddings, PLE rows): those gathered while the previous chunk computed when they
    // were gathered for these tokens and this history, else gathered now. Then starts the gather for the slot's next
    // chunk, which the single-slot loop also runs ahead. A lookahead that fails or cannot start is gathered inline.
    Qwen4ExpInputs prompt_inputs(int slot, const Qwen4ExpForwardSegment & segment);
    bool mtp_eligible(const StepPlan & plan) const;
    StepResult mtp_step(const StepInput & input);
    // Sample a verified row as one-token decode samples it after `fed` (pushed to the slot's history): the device's
    // pick for an argmax sampler, the row's top candidates when they settle the draw, else the whole row. False: EOS.
    bool sample_verify_row(BatchSlot & slot, int32_t fed, const Qwen4ExpRow & row, int32_t & token);
    // The rows per slot a batched verify of this plan could run (every decoding slot drafts, nothing prefills, and
    // the graph serves their rows), else 0.
    int batched_verify_width(const StepPlan & plan) const;
    // `width` (batched_verify_width) when the batched verify is this step's mode (spec_arbiter_), else 0.
    int batched_verify_rows(const StepPlan & plan, int width) const;
    // Pick a cached batched-verify workspace matching this step's shape (or the LRU slot to rebuild).
    size_t select_verify_workspace(Qwen4ExpCache * const * caches, const int32_t * positions,
                                   int n_slots, int rows, int top_n);
    StepResult batched_verify_step(const StepPlan & plan, int rows);

    ggml_backend_t backend_;
    ggml_backend_t store_;   // checkpoint memory: snapshot_store, else the backend
    const Qwen4ExpWeights & weights_;
    std::vector<Qwen4ExpCache *> caches_;
    PagedKvPool pool_;
    BatchSlotManager slots_;
    Qwen4ExpBatchedDecodeWorkspace decode_workspace_;
    int prefill_granule_;
    size_t prefix_allowance_;
    // kPrefixCheckpoints each: the checkpoints, and per checkpoint the one its last capture replaced, until the
    // scheduler claims it (ModelBackend::snapshot_take_displaced) or the next step frees it. The engine's own, or
    // the backend's (use_backend_snapshots).
    std::vector<Qwen4ExpSnapshot> own_checkpoints_, own_displaced_;
    Qwen4ExpSnapshot * checkpoints_ = nullptr;
    Qwen4ExpSnapshot * displaced_ = nullptr;
    std::vector<std::vector<int>> prefill_cuts_;   // per slot: restore points, ascending
    int mtp_slot_ = -1;
    int verify_width_ = 1;
    std::vector<MtpState> mtp_;   // per slot
    std::vector<Qwen4ExpBatchedDecodeWorkspace> verify_workspaces_;
    std::vector<uint64_t> verify_ws_lru_;
    uint64_t verify_ws_clock_ = 0;
    size_t last_verify_ws_ = 0;
    std::vector<Qwen4ExpBatchedDecodeWorkspace> draft_workspace_;   // per draft rank: the slots' batched rank graph
    struct BatchedStats {
        long long steps = 0, slots = 0, tokens = 0, plain_steps = 0;
        double step_s = 0.0, draft_s = 0.0, verify_s = 0.0;
    } batched_;
    MoeBatchedSpecArbiter spec_arbiter_;
    DecodeMode decode_mode_ = DecodeMode::measured;
    StepPlanScratch step_scratch_;
    // The adaptive verify width and its costs per context range: the single-slot
    // loop's when the backend passes them (else this engine's own).
    AdaptiveSpecWidth own_mtp_width_ = qwen4exp_mtp_width_controller();
    SpecWidthCostMemory own_mtp_costs_;
    AdaptiveSpecWidth * mtp_width_;
    SpecWidthCostMemory * mtp_costs_;
    // With an adaptive width, a round verifies prompt-lookup drafts instead of the MTP's when this policy expects
    // them to commit more tokens per ms (as the single-slot loop does); null: MTP drafts only.
    PromptLookupPolicy * lookup_policy_ = nullptr;
    struct InputGather {   // a slot's next prompt chunk: its position, tokens and PLE history, and its inputs
        int pos0 = -1;
        std::vector<int32_t> tokens, ple_prev;
        std::future<Qwen4ExpInputs> inputs;
        std::shared_ptr<std::atomic<bool>> cancelled;
    };
    struct LookaheadJob {
        int slot = -1;
        std::vector<int32_t> tokens;
        std::vector<int32_t> ple_prev;
        std::promise<Qwen4ExpInputs> promise;
        std::shared_ptr<std::atomic<bool>> cancelled;
    };
    std::future<Qwen4ExpInputs> submit_lookahead(
        int slot, std::vector<int32_t> tokens, std::vector<int32_t> ple_prev,
        std::shared_ptr<std::atomic<bool>> cancelled);
    void clear_lookahead(int slot);
    void wait_lookahead_idle();
    void stop_lookahead_worker();
    std::mutex lookahead_mu_;
    std::condition_variable lookahead_cv_;
    std::condition_variable lookahead_idle_cv_;
    std::deque<LookaheadJob> lookahead_queue_;
    bool lookahead_busy_ = false;
    bool lookahead_stop_ = false;
    std::thread lookahead_thread_;
    std::vector<InputGather> next_inputs_;   // per slot (prompt_inputs)
    std::vector<int> staged_decode_;
    std::vector<std::pair<int, int>> staged_prefill_;
    struct PendingPrefill {
        int slot;
        int count;
        bool complete;
        bool failed = false;
        std::string error;
        size_t segment;
    };
    std::vector<PendingPrefill> pending_prefills_scratch_;
    std::vector<Qwen4ExpForwardSegment> forward_segments_scratch_;
    std::vector<size_t> decode_rows_scratch_;
    std::vector<int> decode_positions_scratch_;
    std::vector<std::vector<float>> logits_scratch_;
    std::vector<int32_t> greedy_scratch_, dec_tokens_scratch_, dec_positions_scratch_;
    std::vector<Qwen4ExpCache *> dec_caches_scratch_;
    std::vector<float> dec_hidden_scratch_;
    std::vector<uint8_t> dec_sampled_scratch_;
    std::vector<int32_t> verify_tokens_scratch_;
    std::vector<std::vector<int32_t>> verify_drafts_scratch_;
    std::vector<float> verify_hidden_scratch_, verify_row_logits_scratch_;
    struct RecallState {
        bool recall = false;
        bool tail_armed = false;
        int restored_pos = 0;
        int tail_pos = -1;
        Q4TailPath tail_path = Q4TailPath::Off;
        Q4TailStage tail_stage = Q4TailStage::Planned;
        Qwen4ExpSnapshot tail_snap;
        Qwen4ExpMtpPending tail_mtp;
        bool tail_mtp_live = false;
        std::optional<ScopedScoreHook> hook;
        std::vector<float> scores;
        int mid_probes = 0, mid_page_ins = 0;
        double mid_recall_ms = 0.0;
    };
    void arm_recall(int slot);
    void clear_recall(int slot);
    void maybe_mid_decode_recall(int slot, int retained);
    void clear_slot_images(int slot);
    struct SlotImages {
        ImagePromptHandle payload;
        Qwen35ImageRows rows;
        int first_image_begin = -1;
    };
    const void * image_owner_ = nullptr;
    ImageEncoder encode_images_;
    std::vector<SlotImages> slot_images_;
    std::vector<std::vector<int32_t>> slot_live_tokens_;
    std::vector<uint64_t> slot_last_used_seq_;
    std::vector<bool> slot_live_has_images_;
    std::vector<bool> slot_live_mtp_valid_;
    uint64_t slot_use_seq_ = 0;
    Q4RecallConfig recall_;
    std::vector<RecallState> recall_state_;
};

} // namespace luce::common

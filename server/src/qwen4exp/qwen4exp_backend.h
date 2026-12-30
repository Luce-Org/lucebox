// Qwen4ExpBackend — ModelBackend for Qwen3.8-Flash-Next (arch `qwen4exp`).
//
// Implements the single-sequence hybrid DeltaNet/full-attention graph,
// hyper-connections, PLE, and routed MoE used by the model.

#pragma once

#include "common/model_backend.h"
#include "common/prompt_lookup.h"
#include "pflash/pflash_drafter.h"
#include "placement/placement_config.h"

#include "qwen4exp_internal.h"
#include "qwen4exp_cache.h"
#include "qwen4exp_mtp.h"
#include "qwen4exp_recall.h"
#include "qwen4exp_batch_engine.h"
#include "qwen35/qwen35_vision.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <string>
#include <memory>
#include <optional>
#include <vector>

namespace luce::common {

struct Qwen4ExpChunkPlan;
class Qwen35ImagePrompt;
struct Qwen35ImageRows;

struct Qwen4ExpBackendConfig {
    std::string     model_path;
    std::optional<std::string> draft_path; // MTP sidecar; absent = auto-discover
    std::optional<std::string> ple_path;   // standalone PLE (engram) table GGUF; absent = from model shards
    std::string     mmproj_path;           // vision projector GGUF; empty = text-only
    size_t          max_request_images = MAX_REQUEST_IMAGES; // 0 = unlimited
    int             verify_width = 0;     // 0 = adaptive, 1 = off, 2..8 = fixed
    float           mtp_skip_threshold = 0;
    int             mtp_skip_max = 2;
    DevicePlacement device;
    // Split mode: routed experts on this device; dense work, KV and the hot
    // experts stay on `device`.
    std::optional<DevicePlacement> expert_device;
    std::string     expert_placement_path;  // routing-stats CSV: its most-routed experts run on `device`
    int             chunk     = 0;  // auto: measured allocation budget
    int             max_concurrency = 1;
    ggml_type       cache_type_k = GGML_TYPE_COUNT; // GGML_TYPE_COUNT = default (F16)
    ggml_type       cache_type_v = GGML_TYPE_COUNT;
    // PFlash: the drafter scores beside the model on GPU pflash_gpu (-1: no
    // drafter), which keeps pflash_bytes plus pflash_bytes_per_token per
    // context position free on that device.
    int             pflash_gpu = -1;
    size_t          pflash_bytes = 0;
    size_t          pflash_bytes_per_token = 0;
    std::vector<LoraAdapterSpec> loras;
};

class Qwen4ExpBackend final : public ModelBackend {
public:
    explicit Qwen4ExpBackend(Qwen4ExpBackendConfig cfg);
    ~Qwen4ExpBackend() override;

    Qwen4ExpBackend(const Qwen4ExpBackend &) = delete;
    Qwen4ExpBackend & operator=(const Qwen4ExpBackend &) = delete;

    bool init();

    // ModelBackend interface
    bool supports_images() const override { return image_input_; }
    std::string image_placeholder() const override;
    ImagePrepareStatus prepare_images(std::vector<int32_t> & tokens, std::vector<EncodedImage> images,
                                      uint64_t context_capacity, uint64_t output_reserve,
                                      ImagePromptHandle & payload, std::string & error) const override;
    void print_ready_banner() const override;
    std::vector<std::array<uint8_t, 20>> lora_content_digests() const override {
        return lora_digests_;
    }
    int prefill_chunk_size() const override { return chunk_; }
    std::string effective_ple_path() const override { return weights_.ple_source_path; }
    int context_limit() const override { return cache_.max_ctx; }

    bool park(ParkTarget target) override;
    bool unpark(ParkTarget target) override;
    bool is_target_parked() const override { return parked_; }

    Residency residency() const override;
    bool release_gpus(const std::vector<int> & gpus, std::string & error) override;
    bool reinstate(std::string & error) override;

    GenerateResult generate_impl(const GenerateRequest & req,
                                 const DaemonIO & io) override;

    bool snapshot_save(int slot) override;
    bool snapshot_save_deferred(int slot) override;
    void snapshot_flush_deferred() override;
    void snapshot_free(int slot) override;
    bool snapshot_used(int slot) const override;
    int  snapshot_cur_pos(int slot) const override;
    size_t snapshot_bytes_estimate(int tokens) const override;
    MemoryReport memory_report() const override;
    static MemoryReport memory_report_for(
            const Qwen4ExpCache & cache,
            const std::vector<Qwen4ExpCache> & seq_caches,
            const Qwen4ExpSlotStates & slot_states,
            const Qwen4ExpSnapshot * snapshots,
            int n_snapshots,
            int live_slot,
            const Qwen4ExpSnapshot * displaced = nullptr,
            const std::vector<ggml_backend_buffer_t> * kept_remote_bufs = nullptr);
    size_t snapshot_state_bytes_estimate(int tokens) const override;
    bool snapshot_drop_kv(int slot) override;
    bool snapshot_state_only(int slot) const override;
    // The disk session cache: snapshots in their disk form (export_qwen4exp_snapshot).
    bool snapshot_exports() const override { return true; }
    OwnedSnapshot snapshot_copy(int slot) const override;
    OwnedSnapshot snapshot_detach(int slot) override;
    bool snapshot_adopt(int slot, ggml_context * ctx, ggml_backend_buffer_t buf, int cur_pos,
                        int32_t last_tok = -1) override;
    OwnedSnapshot snapshot_take_displaced(int slot) override;
    void snapshot_drop_displaced(int slot) override;
    // Prompt forwards end at every restore point (see run()); 4096-token
    // spacing keeps them long enough for the expert reads to pay off.
    int restore_point_spacing() const override { return 4096; }
    bool prefill_cuts_at_restore_points() const override { return true; }
    size_t snapshot_allowance_bytes() const override { return snapshot_budget_; }

    GenerateResult restore_and_generate_impl(int slot,
                                             const GenerateRequest & req,
                                             const DaemonIO & io) override;

    // PFlash: the drafter scores the prompt beside the target, or in the
    // memory a park frees (pflash_window.h).
    CompressResult compress(const CompressRequest & req) override;
    std::vector<CompressResult> compress_batch(
        const std::vector<CompressRequest> & requests);
    bool handle_compress(const std::string & line,
                         const DaemonIO & io) override;
    void free_drafter() override;
    bool pflash_gives_candidate_scores() const override { return true; }

    void shutdown() override;
    BatchEngine * batch_engine() override { return batch_engine_.get(); }

private:
    friend struct Qwen4ExpPrefixTest;
    // Test-only proposal replacement and retained-logit check; empty in serving.
    std::function<void(bool, std::vector<int32_t> &, const std::vector<float> &)> decode_check_;
    GenerateResult run(const GenerateRequest & req, const DaemonIO & io, int restored, int restore_slot = -1);
    bool snapshot_save_replacing(int slot, int source);
    bool snapshot_fits(int slot, int replaced = -1) const;
    // Bytes of a snapshot of `tokens` positions, with or without its per-position rows.
    size_t snapshot_bytes(int tokens, bool rows) const;
    bool create_main_cache();
    void size_kvflash_pool();
    void resolve_indexer_recall();
    void settle_indexer_recall();
    // LUCE_Q4_INDEXER_RECALL after the prompt (see qwen4exp_recall.h): score the chunks with the QSA indexer and log
    // (mode 1) or also reselect the pool by those scores (mode 2, which keeps the hook in `keep` for the request).
    void run_indexer_recall(std::optional<ScopedScoreHook> & keep, int replay_from_pos = -1,
                            std::vector<float> * out_scores = nullptr);
    int kvflash_pool_for(int ctx) const;
    int plan_chunk(Qwen4ExpChunkPlan * plan = nullptr);
    bool try_cached_plan(bool has_hot, int & out_chunk, size_t & out_snapshot_budget,
                         size_t * out_required = nullptr) const;
    int remote_layers_for(const Qwen4ExpChunkPlan & plan, size_t missing) const;
    bool start_batch_engine(); // no-op at --max-concurrency 1
    bool create_seq_caches();
    // Residency: what the model holds on its GPUs. `experts` is the split mode's release of the target device only,
    // which keeps the routed expert stacks on the expert device.
    enum class Held { all, experts, none };   // in decreasing order of what is held
    Held held_ = Held::all;
    Qwen4ExpExpertLayout expert_layout_ = Qwen4ExpExpertLayout::Auto;
    void release_device_state(bool keep_experts);
    // A release of the target device keeps each cache's expert-device K/V buffer (0: the main cache, then the
    // concurrency slots); the reinstate places the rows back in them.
    std::vector<ggml_backend_buffer_t> kept_remote_bufs_;
    ggml_backend_buffer_t take_kept_remote(size_t i) {
        if (i >= kept_remote_bufs_.size()) return nullptr;
        ggml_backend_buffer_t b = kept_remote_bufs_[i];
        kept_remote_bufs_[i] = nullptr;
        return b;
    }
    void free_kept_remote_bufs();
    int target_gpu() const { return cfg_.device.gpu; }
    int expert_gpu() const { return cfg_.expert_device ? cfg_.expert_device->gpu : -1; }
    // ctx < 0: the cache's context (none before the cache exists).
    size_t pflash_reserve(ggml_backend_t device, int ctx = -1) const;
    size_t vision_scratch_reserve(ggml_backend_t device) const;
    bool load_vision();
    bool encode_images(const Qwen35ImagePrompt & prompt, Qwen35ImageRows & rows, std::string & error);
    // Weights, caches, hot experts, the prefill chunk and the prefix allowance, then the slot engine: init and
    // unpark share it, so an unpark sizes itself for the memory free at that time. release_target() undoes it.
    bool load_target();
    bool load_hot_experts();
    void release_target();
    ggml_backend_t snap_backend_ = nullptr; // prefix snapshot storage: the target, or snap_host_ (see load_target)
    ggml_backend_t snap_host_ = nullptr;    // system memory beside a GPU with its own; null on gfx1151
    bool snapshots_device_ = false;         // LUCE_Q4_SNAPSHOT_DEVICE=1: snapshots may take the target (load_target)
    // Snapshots the planner reserves: each concurrent slot's restore point and capture in flight plus a shared head;
    // one sequence keeps three.
    size_t snapshot_count() const { return cfg_.max_concurrency > 1 ? 2 * (size_t) cfg_.max_concurrency + 1 : 3; }
    int remote_layers_ = 0;   // split mode: full-attention layers whose cache rows and attention run on the expert device
    int kvflash_pool_ = 0;    // --kvflash: the full-attention rows each slot's cache pools (0: one per position)
    ggml_type kv_type_ = GGML_TYPE_F16;
    int recall_mode_ = 0;      // LUCE_Q4_INDEXER_RECALL after refusals (0 off, 1 score only, 2 recall)
    int recall_pinned_width_from_ = -1; // original cfg_.verify_width when recall_mode_=2 pinned it (-1: not pinned)
    int recall_queries_ = 256; // LUCE_Q4_RECALL_QUERIES
    bool pool_qsa_ = true;     // LUCE_Q4_POOL_QSA (Qwen4ExpCache::pool_qsa where supported)
    int recall_tail_ = kQ4RecallTailDefault;   // LUCE_Q4_RECALL_TAIL (mode 2 only)
    size_t snapshot_budget_ = SIZE_MAX; // with snapshots on the target, auto chunk reserves and enforces this allowance
    size_t tail_snap_bytes_ = 0;        // a live two-pass recall tail snapshot inside that allowance
    std::array<Qwen4ExpSnapshot, kMaxSlots> snapshots_;
    // The concurrency engine's checkpoints are snapshots_; the ones its captures replaced wait here for the scheduler.
    std::array<Qwen4ExpSnapshot, kMaxSlots> displaced_;
    // The snapshots' disk layout (qwen4exp_disk_layout), taken when the cache is made: they outlive a released cache.
    std::string disk_layout_;
    int live_slot_ = -1;
    std::vector<int32_t> tokens_;
    std::vector<float> logits_;
    Qwen4ExpBackendConfig cfg_;
    ggml_backend_t        backend_ = nullptr;
    Qwen4ExpWeights       weights_;
    std::vector<std::array<uint8_t, 20>> lora_digests_;
    Qwen4ExpCache         cache_;
    Qwen4ExpSlotStates    slot_states_;   // --max-concurrency > 1: every slot's recurrent state
    int                   chunk_                 = 0;
    struct CachedChunkPlan {
        bool     valid           = false;
        int      chunk           = 0;
        size_t   required        = 0;
        size_t   snapshot_budget = SIZE_MAX;
        int      max_ctx         = 0;
        int      max_concurrency = 0;
        bool     snap_on_device  = false;
        bool     has_hot         = false;
        int      hot_slots       = 0;
        int      hot_lanes       = 0;
        bool     has_ahead       = false;
        int      remote_layers   = 0;
        bool     explicit_chunk  = false;
    };
    CachedChunkPlan       cached_plan_no_hot_;
    CachedChunkPlan       cached_plan_hot_;
    MoeHybridRoutingStats cached_routing_stats_;
    FileIdentity          cached_routing_stats_id_;
    bool                  cached_routing_stats_valid_ = false;
    std::vector<Qwen4ExpCache> seq_caches_;
    std::unique_ptr<Qwen4ExpBatchEngine> batch_engine_;
    bool                  parked_  = false;
    DrafterContext        drafter_ctx_;          // PFlash drafter, loaded at the first compress
    bool                  drafter_loaded_ = false;
    // The adaptive MTP verify width, kept across requests with its costs per context range.
    AdaptiveSpecWidth     mtp_width_ = qwen4exp_mtp_width_controller();
    SpecWidthCostMemory   mtp_costs_;
    // Prompt lookup beside the adaptive MTP: the index is rebuilt per request, the policy's costs and acceptance
    // carry across requests like the width controller's.
    PromptLookup          lookup_;
    PromptLookupPolicy    lookup_policy_{QWEN4EXP_MTP_MAX_VERIFY};
    std::unique_ptr<vision::Qwen35VisionTower> vision_;
    vision::Qwen35VisionConfig                 vision_config_;
    bool                                       image_input_  = false;
    int32_t                                    image_pad_id_ = -1;
};

}  // namespace luce::common

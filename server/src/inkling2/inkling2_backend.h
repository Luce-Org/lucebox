// Inkling2Backend — ModelBackend for Inkling 2 / Inkling 2 Mini (`inkling2_loop` / `inkling2`).
//
// Features:
//   - Looped middle core (24 physical layers -> 48 effective visits)
//   - Zero-kq_b inline relative-bias + zero-sink Wave32 FlashAttention / Split-KV
//   - Native bundled DSpark speculator (`mtp.safetensors`, auto-discovered beside GGUF)
//   - Dual-GPU R9700 + Strix Halo 74/26 parallel MoE experts + 79/21 LM-head split +
//     automatic thermal/contention guard + Split-KV Global Attention offload
//   - Shared cost-aware AdaptiveSpecWidth controller across all block widths (2..block_size)
//     with per-context SpecWidthCostMemory + exact GPU top-candidate sampler

#pragma once

#include "common/adaptive_spec_width.h"
#include "common/lora_spec.h"
#include "common/model_backend.h"
#include "pflash/pflash_drafter.h"
#include "placement/placement_config.h"

#include "inkling2_internal.h"
#include "inkling2_cache.h"
#include "inkling2_graph.h"
#include "inkling2_shortlist.h"

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace luce::common {

struct Inkling2BackendConfig {
    std::string                 model_path;
    std::optional<std::string>  draft_path;      // mtp.safetensors; empty = auto-discover beside GGUF; "0"/"none" = off
    int                         verify_width = 0; // 0 = auto (8 with DSpark), 1 = off (AR), 2..8 = fixed
    DevicePlacement             device;
    std::optional<DevicePlacement> expert_device;
    int                         chunk = 512;
    int                         max_concurrency = 1; // >1 enables batched multi-stream Inkling2SeqEngine (2DSD)
    ggml_type                   cache_type_k = GGML_TYPE_COUNT; // COUNT -> Q8_0 default (or F16 via --cache-type-k f16)
    ggml_type                   cache_type_v = GGML_TYPE_COUNT;
    // PFlash: when the drafter scores beside the resident model on GPU pflash_gpu (-1: none),
    // auto-sizing and Split-KV keep pflash_bytes + pflash_bytes_per_token * max_ctx free there.
    int                         pflash_gpu = -1;
    size_t                      pflash_bytes = 0;
    size_t                      pflash_bytes_per_token = 0;
    std::vector<LoraAdapterSpec> loras;
};

class Inkling2SeqEngine;

class Inkling2Backend final : public ModelBackend {
    friend class Inkling2SeqEngine;
public:
    explicit Inkling2Backend(Inkling2BackendConfig cfg);
    ~Inkling2Backend() override;

    Inkling2Backend(const Inkling2Backend &) = delete;
    Inkling2Backend & operator=(const Inkling2Backend &) = delete;

    bool init();

    // ModelBackend interface
    void print_ready_banner() const override;
    std::vector<std::array<uint8_t, 20>> lora_content_digests() const override {
        return lora_digests_;
    }
    int prefill_chunk_size() const override { return chunk_; }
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
    void snapshot_flush_deferred() override;
    void snapshot_free(int slot) override;
    bool snapshot_used(int slot) const override;
    int  snapshot_cur_pos(int slot) const override;
    size_t snapshot_bytes_estimate(int tokens) const override;
    size_t snapshot_state_bytes_estimate(int tokens) const override;
    bool snapshot_drop_kv(int slot) override;
    bool snapshot_state_only(int slot) const override;
    SnapshotRef snapshot_ref(int slot) const override;
    OwnedSnapshot snapshot_detach(int slot) override;
    OwnedSnapshot snapshot_take_displaced(int slot) override;
    void snapshot_drop_displaced(int slot) override;
    bool snapshot_adopt(int slot, ggml_context * ctx,
                        ggml_backend_buffer_t buf, int cur_pos,
                        int32_t last_tok = -1) override;
    MemoryReport memory_report() const override;
    static MemoryReport memory_report_for(const Inkling2Cache & cache,
                                            const Inkling2Snapshot * snapshots,
                                            int n_snapshots);

    GenerateResult restore_and_generate_impl(int slot,
                                             const GenerateRequest & req,
                                             const DaemonIO & io) override;

    // PFlash: the drafter scores the prompt beside the resident model, or in the
    // memory a park frees (pflash_window.h).
    CompressResult compress(const CompressRequest & req) override;
    std::vector<CompressResult> compress_batch(
        const std::vector<CompressRequest> & requests);
    bool handle_compress(const std::string & line, const DaemonIO & io) override;
    void free_drafter() override;
    bool pflash_gives_candidate_scores() const override { return true; }

    BatchEngine * batch_engine() override { return seq_engine_.get(); }

    void shutdown() override;

private:
    GenerateResult run(const GenerateRequest & req, const DaemonIO & io, int restored);
    void warm_up();
    size_t pflash_reserve(ggml_backend_t device, int ctx) const;
    bool load_all();
    void release_device_state(bool keep_plan = false);
    void release_all();
    std::string resolve_dspark_path() const;

    Inkling2BackendConfig cfg_;
    ggml_backend_t        backend_        = nullptr;
    ggml_backend_t        expert_backend_ = nullptr;
    ggml_backend_t        snap_backend_   = nullptr;
    Inkling2Weights       weights_;
    std::vector<std::array<uint8_t, 20>> lora_digests_;
    Inkling2Cache         cache_;
    Inkling2DraftShortlist shortlist_;
    std::unique_ptr<BatchEngine> seq_engine_;
    int                   chunk_          = 512;
    int                   fitted_max_ctx_ = 0;
    int                   fitted_remote_split_pos_ = -1;
    bool                  parked_         = false;
    bool                  released_       = false;
    DrafterContext        drafter_ctx_;          // PFlash drafter, loaded at the first compress
    bool                  drafter_loaded_ = false;
    std::vector<float>    last_logits_;
    int                   last_logits_pos_ = -1;
    std::array<Inkling2Snapshot, kMaxSlots> snapshots_;
    std::array<Inkling2Snapshot, kMaxSlots> displaced_snapshots_;
    AdaptiveSpecWidth     spec_width_{kInkling2MaxVerify};
    bool                  spec_width_init_ = false;
    bool                  spec_dual_mode_  = false;
    int                   spec_last_range_ = -1;
    std::array<std::array<bool, SpecWidthCostMemory::kRanges>, 2>   spec_range_measured_ = {};
    std::array<std::array<double, SpecWidthCostMemory::kRanges>, 2> ar_step_ms_ = {};
    std::array<std::array<bool, SpecWidthCostMemory::kRanges>, 2>   ar_measured_ = {};
    SpecWidthCostMemory   spec_costs_single_;
    SpecWidthCostMemory   spec_costs_dual_;
};

} // namespace luce::common

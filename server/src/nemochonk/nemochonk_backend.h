// NemochonkBackend — serial ModelBackend for NemoChonk (Mistral 5 Nano 95B-A7B).
#pragma once

#include "common/model_backend.h"
#include "pflash/pflash_drafter.h"
#include "placement/placement_config.h"

#include "nemochonk_internal.h"
#include "nemochonk_cache.h"
#include "nemochonk_loader.h"
#include "nemochonk_graph.h"
#include "nemochonk_vision.h"
#include "nemochonk_image_prompt.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <vector>

struct ggml_backend_sched;
typedef struct ggml_backend_sched * ggml_backend_sched_t;

namespace luce::common {

struct NemochonkBackendConfig {
    std::string     model_path;
    DevicePlacement device;
    std::optional<DevicePlacement> expert_device;  // routed expert stacks
    std::string     mmproj_path;                   // vision projector; empty = text only
    int             mmproj_gpu = -1;               // optional GPU for the projector (-1 = target)
    size_t          max_request_images = MAX_REQUEST_IMAGES;
    int             chunk     = 512;
    int             stream_fd = -1;
    int             max_concurrency = 1;
    int             pflash_gpu = -1;
    size_t          pflash_bytes = 0;
    size_t          pflash_bytes_per_token = 0;
};

class NemochonkBatchEngine;
struct NemochonkL1TestAccess;

class NemochonkBackend final : public ModelBackend {
    friend struct NemochonkL1TestAccess;
public:
    explicit NemochonkBackend(NemochonkBackendConfig cfg);
    ~NemochonkBackend() override;

    NemochonkBackend(const NemochonkBackend &) = delete;
    NemochonkBackend & operator=(const NemochonkBackend &) = delete;

    bool init();

    void print_ready_banner() const override;
    int prefill_chunk_size() const override { return chunk_; }
    int context_limit() const override { return cache_.max_ctx; }
    size_t snapshot_bytes_estimate(int tokens) const override;
    size_t snapshot_allowance_bytes() const override { return SIZE_MAX; }
    MemoryReport memory_report() const override;
    // NemoChonk chunked forwards depend on chunk width, so cold and restored
    // prefills cut at the same restore points (every chat boundary).
    bool prefill_cuts_at_restore_points() const override { return true; }
    int  restore_point_spacing() const override { return 0; }

    bool park(ParkTarget target) override;
    bool unpark(ParkTarget target) override;
    bool is_target_parked() const override { return parked_; }

    // Image input (--mmproj): Pixtral vision tower + NemoChonk [IMG] layout.
    bool supports_images() const override { return image_input_; }
    std::string image_placeholder() const override;
    ImagePrepareStatus prepare_images(std::vector<int32_t> & tokens,
                                      std::vector<EncodedImage> images,
                                      uint64_t context_capacity,
                                      uint64_t output_reserve,
                                      ImagePromptHandle & payload,
                                      std::string & error) const override;

    GenerateResult generate_impl(const GenerateRequest & req,
                                 const DaemonIO & io) override;
    BatchEngine * batch_engine() override;

    bool snapshot_save(int slot) override;
    void snapshot_flush_deferred() override;
    void snapshot_free(int slot) override;
    bool snapshot_used(int slot) const override;
    int  snapshot_cur_pos(int slot) const override;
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

    GenerateResult restore_and_generate_impl(int slot,
                                             const GenerateRequest & req,
                                             const DaemonIO & io) override;

    bool pflash_gives_candidate_scores() const override { return true; }
    CompressResult compress(const CompressRequest & req) override;
    std::vector<CompressResult> compress_batch(
        const std::vector<CompressRequest> & requests);
    bool handle_compress(const std::string & line, const DaemonIO & io) override;
    void free_drafter() override;
    void shutdown() override;

private:
    friend class NemochonkBatchEngine;
    static constexpr int PREFIX_SLOTS = 64;

    NemochonkBackendConfig cfg_;
    ggml_backend_t         backend_        = nullptr;
    ggml_backend_t         expert_backend_ = nullptr;
    ggml_backend_t         snap_backend_   = nullptr;  // host (CPU) snapshot storage
    ggml_backend_t         cpu_backend_    = nullptr;
    ggml_backend_sched_t   sched_          = nullptr;
    ggml_backend_sched_t   draft_sched_    = nullptr;  // MTP draft graphs (own addresses)
    ggml_backend_sched_t   kv_sched_       = nullptr;  // MTP KV catch-up graphs
    NemoChonkWeights       w_;
    NemochonkCache         cache_;
    int                    chunk_          = 512;
    bool                   parked_         = false;
    int32_t                last_tok_       = -1;

    SamplerCfg             sampler_;
    std::mt19937_64        sampler_rng_{std::random_device{}()};
    std::vector<float>     last_logits_;

    // MTP speculative decode state.
    std::vector<float>     pending_h_;      // target hidden at cur_pos-1
    int                    mtp_depth_ = 0;
    bool                   mtp_spec_ok_ = false;

    NemochonkSnapshot      snapshots_[PREFIX_SLOTS];
    NemochonkSnapshot      displaced_snapshots_[PREFIX_SLOTS];
    std::unique_ptr<NemochonkBatchEngine> batch_engine_;

    // PFlash drafter state (serialized under pflash_drafter_mu_).
    DrafterContext         pflash_drafter_ctx_;
    bool                   pflash_drafter_loaded_ = false;
    std::mutex             pflash_drafter_mu_;
    void free_pflash_drafter_locked();

    // Vision projector state (loaded before the target weights so NemoChonk's
    // target-device expert placement accounts for its memory).
    bool                           image_input_ = false;
    int32_t                        img_id_ = -1;
    int32_t                        img_break_id_ = -1;
    int32_t                        img_end_id_ = -1;
    vision::PixtralVisionConfig    vision_config_;
    std::unique_ptr<vision::PixtralVisionTower> vision_;
    ggml_backend_t                 vision_backend_ = nullptr;
    bool                           vision_backend_owned_ = false;

    bool create_scheduler();
    void warmup_mtp_graphs();
    void reset_recurrent_state();
    bool load_vision();
    bool encode_images(const NemochonkImagePrompt & prompt,
                       NemochonkImageRows & rows, std::string & error);
    bool forward_embed(const float * embed, int n_tokens, int pos0,
                       std::vector<float> & logits);
    bool forward_embed_ex(const float * embed, int n_tokens, int pos0,
                          bool all_logits, bool want_hidden, bool verify,
                          std::vector<float> & logits, std::vector<float> & hidden);
    bool mtp_rollback(int total_rows, int retained_rows);
    bool prefill_range(const std::vector<int32_t> & tokens, int begin, int end,
                       const std::vector<int> & restore_points,
                       const DaemonIO & io, int snap_slot, int snap_pos,
                       const NemochonkImageRows * images);
    bool decode_loop(const GenerateRequest & req, const DaemonIO & io,
                     ThinkingBudget & budget, GenerateResult & result,
                     std::chrono::steady_clock::time_point t_decode_begin);
};

}  // namespace luce::common

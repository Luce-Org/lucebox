// MuseGlimmerBatchEngine — concurrent paged-attention serving and batched
// DFlash2 speculative decoding for Muse Glimmer 1.5 30B (--paged-attention
// --max-concurrency N).
//
// Hybrid KV storage layout (owned by MuseGlimmerBackend::paged_cache_):
//   - Full-attention layers (13/52, il % 4 == 3): backed by shared PagedKvPool
//     + dynamic full_block_table[max_blocks_per_seq, n_slots] + PagedKvOffload.
//   - Sliding-window layers (39/52, il % 4 != 3): backed by fixed per-slot
//     ring slabs (4096 tokens = 256 blocks per slot) + static swa_block_table
//     uploaded once at init. Constant memory independent of context length.
//   - Both layer types run through GGML_OP_PAGED_ATTN (D=128, GQA=16, native
//     zero-spill RDNA3.5/RDNA4 WMMA + CUDA fallback) with per-layer swa_window.
//
// Speculative decoding (when same-device DFlash2 drafter is loaded):
//   - Solo decoder (1 active decoding slot, no mixed prefill): 16-node DDTree
//     with suffix-tree seeding and 1-launch GPU KV/feature promotion.
//   - Concurrent decoders (>= 2 slots, no mixed prefill): batched DFlash2
//     chains via DraftKvBatchGraphCache + dflash2_select_chains_batched_device
//     verified in one packed GGML_OP_PAGED_ATTN tree forward (supports both
//     greedy argmax and sampled rejection verification!).
//
// Single-threaded by the BatchEngine contract (called only by the scheduler).

#pragma once

#include "common/batching/batch_engine.h"
#include "common/batching/batch_slot_manager.h"
#include "common/batching/batch_step_common.h"
#include "common/batching/chain_spec_shapes.h"
#include "common/batching/dense_batch_policy.h"
#include "common/batching/paged_kv_offload.h"
#include "common/batching/paged_kv_pool.h"
#include "common/dflash/dflash2_head.h"
#include "common/dflash/dflash_draft_kv.h"
#include "common/dflash/dflash_feature_ring.h"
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

class MuseGlimmerBackend;
struct DDTree;

class MuseGlimmerBatchEngine final : public BatchEngine {
public:
    MuseGlimmerBatchEngine(MuseGlimmerBackend & backend,
                           PagedKvPool & pool,
                           int max_ctx,
                           std::vector<PagedKvTensor> offload_tensors,
                           bool target_is_uma = false);
    ~MuseGlimmerBatchEngine() override;

    MuseGlimmerBatchEngine(const MuseGlimmerBatchEngine &) = delete;
    MuseGlimmerBatchEngine & operator=(const MuseGlimmerBatchEngine &) = delete;

    void release_target_graphs();
    void release_draft_graphs();
    void detach_offload_tensors() { offload_.detach_tensors(); }
    void rebind_offload_tensors(ggml_backend_t backend,
                                std::vector<PagedKvTensor> tensors) {
        offload_.rebind_tensors(backend, std::move(tensors));
    }

    int slot_count() const override { return slots_.slot_count(); }
    int max_context() const override { return slots_.max_context(); }
    KvPoolTokens kv_pool_tokens() const override { return slots_.kv_pool_tokens(); }

    AdmitResult admit(uint64_t request_id,
                      const std::vector<int32_t> & prompt,
                      const SamplerCfg & sampler) override;

    bool supports_images() const override;
    AdmitResult admit_images(uint64_t request_id,
                             const std::vector<int32_t> & prompt,
                             const SamplerCfg & sampler,
                             const ImagePromptHandle & images,
                             const PrefixStorePlan * prefix = nullptr) override;

    StepPlanLimits step_plan_limits(int decode_rows) const override;
    StepResult step(const StepPlan & plan) override;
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
    int max_decode_tokens() const override;

private:
    struct SlotImages {
        ImagePromptHandle payload;
        MuseGlimmerImageRows rows;
    };

    enum class PagedOutMode : uint8_t {
        None = 0,
        GatherArgmax,
        GatherLogits,
        AllArgmax,
        AllLogits,
    };

    struct PagedStepGraph;

    bool spec_enabled() const;
    int  solo_tree_budget() const;
    int  batched_chain_width(int n_lanes) const;

    DraftKvState * ensure_slot_draft_kv(int slot);
    void reset_slot_draft_kv(int slot);
    void clear_slot_images(int slot);

    bool upload_block_table_delta(int slot, int first_block,
                                  const int32_t * blocks, int count);
    bool upload_full_block_table_slot(int slot);
    bool upload_kv_seq_lens();

    bool embed_tokens_for_slot(int slot, const int32_t * tokens,
                               int first_pos, int count, float * dst);

    PagedStepGraph * acquire_paged_graph(
        int n_tokens,
        int max_kv_len,
        int gather_rows,
        PagedOutMode out_mode,
        bool capture,
        bool tree_mode,
        int tree_width,
        int n_tree_seqs);

    bool run_ragged_step(
        const StepPlan & plan,
        StepResult & result);

    bool run_spec_decode_step(
        const StepPlan & plan,
        StepResult & result);

    bool run_solo_tree_step(
        const StepInput & in,
        StepResult & result);

    bool run_batched_chain_step(
        const StepPlan & plan,
        StepResult & result);

    MuseGlimmerBackend & b_;
    PagedKvPool & pool_;
    BatchSlotManager slots_;
    PagedKvOffload offload_;
    DenseStepLimitsConfig limits_cfg_;
    StepPlanScratch step_scratch_;

    // Host mirrors of device block table (full layers) & kv lengths
    int max_blocks_per_seq_ = 0;
    std::vector<int32_t> host_full_bt_;
    std::vector<int32_t> host_kv_lens_;

    // Per-slot multimodal & suffix state
    std::vector<SlotImages> slot_images_;
    std::vector<uint8_t> slot_has_images_;
    std::vector<SuffixMatchIndex> slot_suffix_;

    // Per-slot DFlash2 draft state
    std::vector<std::unique_ptr<DraftKvState>> slot_draft_kv_;
    std::vector<std::unique_ptr<DraftKvState>> dummy_draft_kv_;
    DraftKvBatchGraphCache batch_draft_graph_cache_;
    DFlash2BatchSelectorCache dflash2_selector_cache_;
    std::vector<float> mask_embed_;
    bool mask_embed_ready_ = false;
    bool sampled_verify_on_ = true;

    // Cached paged target graphs
    static constexpr size_t kMaxPagedGraphs = 16;
    std::vector<std::unique_ptr<PagedStepGraph>> paged_graphs_;
    ggml_gallocr_t shared_alloc_ = nullptr;
    const PagedStepGraph * active_graph_ = nullptr;
    PinnedStage step_io_stage_;
    PinnedStage draft_io_stage_;

    // Pre-built flat plane pointer arrays for 1-launch GPU tree promotion
    std::vector<void *> full_planes_;
    std::vector<void *> swa_planes_;
    size_t full_plane_rb_ = 0;
    size_t swa_plane_rb_ = 0;

    // Reusable per-step host scratch
    std::vector<float> step_embeds_;
    std::vector<int32_t> step_positions_;
    std::vector<int64_t> step_full_write_rows_;
    std::vector<int64_t> step_swa_write_rows_;
    std::vector<int64_t> step_feat_write_rows_;
    std::vector<int32_t> step_active_slots_;
    std::vector<int32_t> step_query_positions_;
    std::vector<int32_t> step_gather_rows_;
    std::vector<int32_t> step_argmax_;
    std::vector<float> step_logits_;
    std::vector<int64_t> prefill_rows_scratch_;
    std::vector<int32_t> prefill_blocks_scratch_;
    std::vector<int> staged_decode_scratch_;
    std::vector<std::pair<int, int>> staged_prefill_scratch_;
};

}  // namespace luce::common

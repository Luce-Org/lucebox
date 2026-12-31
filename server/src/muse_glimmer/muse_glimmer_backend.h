// MuseGlimmerBackend — ModelBackend for Muse Glimmer 1.5 30B (text).
//
// Forked from Qwen3Backend with the Muse Glimmer deltas:
//   - post-attention / post-FFN RMS norms (eps 1e-8)
//   - sigmoid attention output gate before o_proj
//   - hybrid SWA (window 2048 on il%4!=3, full attention every 4th layer)
//   - final-logit scale (output_multiplier) + tanh softcap
//   - optional DFlash2 speculative decode (fork of the gemma4 loop)

#pragma once

#include "common/model_backend.h"
#include "placement/placement_config.h"
#include "muse_glimmer_model.h"
#include "muse_glimmer_image_prompt.h"
#include "muse_glimmer_vision.h"
#include "common/dflash/dflash_feature_ring.h"
#include "common/dflash/dflash_draft_graph.h"
#include "common/dflash/dflash_draft_kv.h"
#include "common/dflash/dflash2_head.h"
#include "internal.h"
#include "common/sampler.h"
#include "common/suffix_match.h"
#include "common/pinned_transfer.h"
#include "common/pinned_stage.h"
#include "common/batching/kv_slot_residency.h"
#include "common/kvflash_pager.h"
#include "common/paged_attention_config.h"
#include "pflash/pflash_drafter.h"
#include "pflash/pflash_scoring_resume.h"
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "ggml.h"
#include "ggml-backend.h"

#include <optional>
#include <random>
#include <string>
#include <vector>

namespace luce::common {

struct MuseGlimmerBackendConfig {
    std::string     model_path;
    std::optional<std::string> draft_path;
    int             draft_gpu = -1;
    int             draft_ctx_max = 2048;
    DevicePlacement device;
    int             stream_fd  = -1;
    int             chunk      = 512;
    ggml_type       cache_type_k = GGML_TYPE_COUNT;
    ggml_type       cache_type_v = GGML_TYPE_COUNT;
    bool            paged_attention = false;
    int             max_concurrency = 1;
    int64_t         kv_pool_tokens = 0;
    size_t          kv_pool_reserve_bytes = 0;
    int             kvflash_drafter_gpu = -1;
    std::string     mmproj_path;
    int             mmproj_gpu = -1;
    size_t          max_request_images = MAX_REQUEST_IMAGES;
};

// Allow 25% cross-tokenizer expansion slack when Qwen3.5 tokenizes longer than Muse.
inline int muse_pflash_engine_max_ctx(int max_ctx) {
    return max_ctx > 0 ? max_ctx + max_ctx / 4 : 0;
}

inline int64_t muse_kvflash_scorer_reserve_bytes(long long drafter_weight_bytes, int max_ctx) {
    return std::max<int64_t>(
        2048ll << 20,
        (int64_t) luce::pflash::pflash_concurrent_reserve_bytes(
            drafter_weight_bytes, muse_pflash_engine_max_ctx(max_ctx)));
}

inline bool muse_kvflash_pool_may_support_mode5(
        int requested_pool_tokens, int max_ctx,
        int recall_blocks, int select_unit,
        int64_t kv_pool_tokens = 0, int max_concurrency = 1,
        int chunk_tokens = KvFlashConfig{}.chunk_tokens,
        int auto_speed_cap = -1) {
    if (chunk_tokens <= 0 || max_ctx <= 0) return false;
    const int n_slots = std::max(1, max_concurrency);
    // Upper bound on the effective per-slot KVFlash pool before VRAM sizing:
    // a live pool must be strictly below max_ctx, and may be clamped down by
    // an explicit --kv-pool-tokens ceiling, LUCE_KVFLASH_MAX_POOL, or VRAM.
    int max_possible = max_ctx - 1;
    bool explicit_full_pool = false;
    if (kv_pool_tokens > 0) {
        const int64_t aligned_pool = (kv_pool_tokens / PAGED_BLOCK_SIZE) * PAGED_BLOCK_SIZE;
        if (aligned_pool < (int64_t) n_slots * 512) return false;
        if (aligned_pool < (int64_t) n_slots * max_ctx) {
            max_possible = std::min(
                max_possible, (int) ((aligned_pool / n_slots / 64) * 64));
        } else {
            explicit_full_pool = true;
        }
    }
    if (requested_pool_tokens > 0) {
        const int64_t rounded = kvflash_round_up_256(requested_pool_tokens);
        if (rounded < 512) return false;
        if (explicit_full_pool && rounded >= max_ctx) return false;
        if (rounded < max_possible) max_possible = (int) rounded;
    } else {
        const int speed_cap = auto_speed_cap >= 0
            ? auto_speed_cap
            : kvflash_auto_speed_cap_tokens();
        if (speed_cap > 0) {
            max_possible = std::min(max_possible, (int) kvflash_round_up_256(speed_cap));
        }
    }
    if (max_possible < 512) return false;
    return muse_kvflash_recall_chunks(
               max_possible, recall_blocks, chunk_tokens, kKvFlashRecallUnit) >=
           std::max(1, select_unit);
}

struct MusePagedKvPlanInput {
    int     max_ctx = 0;
    int     n_slots = 1;
    int64_t free_bytes = 0;
    int64_t fixed_cache_bytes = 0;
    int64_t base_reserve_bytes = 2048ll << 20;
    int64_t pflash_reserve_bytes = 0;      // mandatory concurrent PFlash reserve
    int64_t standalone_scorer_reserve = 0; // optional Mode 5 scorer reserve
    int64_t bytes_per_token = 1;
    int64_t requested_kv_pool_tokens = 0;  // <= 0 = auto
    int     requested_kvflash_tokens = 0;  // 0 = off, < 0 = auto, > 0 = explicit
    int     prefill_reselect_mode = 0;
    int     recall_blocks = 0;
    int     select_unit = kKvFlashRecallUnit;
};

struct MusePagedKvPlanResult {
    bool        ok = false;
    int64_t     pool_tokens = 0;
    int         kvflash_tokens = 0;
    bool        dropped_mode5 = false;
    bool        explicit_reserve_exceeded = false;
    int64_t     explicit_fit_tokens = 0;
    int64_t     effective_reserve_bytes = 0;
    std::string drop_reason;
    std::string error;
};

inline MusePagedKvPlanResult muse_plan_paged_kv(const MusePagedKvPlanInput & in) {
    const int n_slots = std::max(1, in.n_slots);
    const int64_t bpt = std::max<int64_t>(1, in.bytes_per_token);
    const bool kvf_requested = in.requested_kvflash_tokens != 0;

    int64_t scorer_reserve = in.pflash_reserve_bytes == 0
        ? std::max<int64_t>(0, in.standalone_scorer_reserve)
        : 0;
    int reselect_mode = in.prefill_reselect_mode;
    bool dropped_mode5 = false;
    std::string drop_reason;
    auto drop_scorer = [&](std::string why) {
        scorer_reserve = 0;
        reselect_mode = 0;
        dropped_mode5 = true;
        drop_reason = std::move(why);
    };

    for (int attempt = 0; attempt < 2; ++attempt) {
        int64_t pool_tokens = 0;
        int kvflash_tokens = 0;
        const int64_t eff_drafter_reserve = in.pflash_reserve_bytes + scorer_reserve;
        const int64_t reserve_bytes = in.base_reserve_bytes + eff_drafter_reserve;
        PagedKvAutoBudget budget{in.free_bytes, in.fixed_cache_bytes, reserve_bytes, bpt};

        if (in.requested_kv_pool_tokens <= 0) {
            pool_tokens = paged_kv_auto_pool_tokens(in.max_ctx, n_slots, budget);
            if (scorer_reserve > 0 && attempt == 0 &&
                (pool_tokens < PAGED_BLOCK_SIZE ||
                 (kvf_requested && pool_tokens < (int64_t) n_slots * 512))) {
                drop_scorer("insufficient VRAM for scorer reserve");
                continue;
            }
            if (pool_tokens < PAGED_BLOCK_SIZE) {
                return {false, pool_tokens, 0, dropped_mode5, false, 0,
                        reserve_bytes, drop_reason, "insufficient VRAM for paged KV pool"};
            }
        } else {
            pool_tokens = (in.requested_kv_pool_tokens / PAGED_BLOCK_SIZE) * PAGED_BLOCK_SIZE;
            if (pool_tokens < PAGED_BLOCK_SIZE) {
                return {false, pool_tokens, 0, dropped_mode5, false, 0,
                        reserve_bytes, drop_reason, "insufficient VRAM for paged KV pool"};
            }
        }

        if (kvf_requested) {
            KvFlashAutoBudget kvf_budget;
            kvf_budget.free_bytes = in.free_bytes;
            kvf_budget.reserve_bytes = in.fixed_cache_bytes + reserve_bytes;
            kvf_budget.bytes_per_token = bpt * n_slots;
            if (pool_tokens > 0 && pool_tokens < (int64_t) n_slots * in.max_ctx) {
                kvf_budget.max_pool_tokens = (int) std::max<int64_t>(
                    1, std::min<int64_t>(in.max_ctx, (pool_tokens / n_slots / 64) * 64));
            }
            int per_slot = muse_effective_kvflash_pool(
                in.max_ctx, in.requested_kvflash_tokens, kvf_budget);
            if (per_slot > 0) {
                if (pool_tokens < (int64_t) n_slots * per_slot) {
                    const int64_t fit_per_slot = ((pool_tokens / n_slots) / 64) * 64;
                    if (fit_per_slot < 512) {
                        return {false, pool_tokens, 0, dropped_mode5, false, 0,
                                reserve_bytes, drop_reason,
                                "KVFlash pool too small for requested concurrency"};
                    }
                    per_slot = (int) fit_per_slot;
                }
                if (per_slot >= 512 && per_slot < in.max_ctx) {
                    kvflash_tokens = per_slot;
                    pool_tokens = std::min<int64_t>(pool_tokens, (int64_t) n_slots * kvflash_tokens);
                    pool_tokens = (pool_tokens / PAGED_BLOCK_SIZE) * PAGED_BLOCK_SIZE;
                    const int eff_recall_chunks = muse_kvflash_recall_chunks(
                        kvflash_tokens, in.recall_blocks,
                        KvFlashConfig{}.chunk_tokens, kKvFlashRecallUnit);
                    if (reselect_mode == 5 && eff_recall_chunks < in.select_unit) {
                        std::string reason =
                            "pool=" + std::to_string(kvflash_tokens) +
                            " tok leaves " + std::to_string(eff_recall_chunks) +
                            " recall chunks < unit=" + std::to_string(in.select_unit);
                        if (scorer_reserve > 0 && attempt == 0) {
                            drop_scorer(std::move(reason));
                            continue;
                        }
                        reselect_mode = 0;
                        dropped_mode5 = true;
                        drop_reason = std::move(reason);
                    }
                }
            }
        }

        if (in.requested_kv_pool_tokens > 0 && eff_drafter_reserve > 0 &&
            in.free_bytes > 0 && bpt > 0) {
            const int64_t fit = std::max<int64_t>(
                0, budget.free_bytes - budget.fixed_cache_bytes - budget.reserve_bytes) / bpt;
            if (pool_tokens > fit) {
                if (scorer_reserve > 0 && attempt == 0) {
                    drop_scorer("insufficient VRAM for scorer reserve");
                    continue;
                }
                return {false, pool_tokens, kvflash_tokens, dropped_mode5, true,
                        (fit / PAGED_BLOCK_SIZE) * PAGED_BLOCK_SIZE,
                        reserve_bytes, drop_reason, ""};
            }
        }

        return {true, pool_tokens, kvflash_tokens, dropped_mode5, false, 0,
                reserve_bytes, drop_reason, ""};
    }

    return {false, 0, 0, dropped_mode5, false, 0,
            in.base_reserve_bytes + in.pflash_reserve_bytes,
            drop_reason, "insufficient VRAM for paged KV pool"};
}

// Persistent KV cache for incremental decode.
struct MuseGlimmerCache {
    int cur_pos  = 0;
    int last_tok = -1;
    int max_ctx  = 0;
    int n_layer  = 0;

    // Per-layer K/V: [head_dim * n_head_kv, layer_cap] (position-major).
    // SWA layers use a ring buffer of size swa_cap (<= max_ctx); global layers use max_ctx.
    int swa_cap = 0;
    ggml_type type_k_swa = GGML_TYPE_F16;
    ggml_type type_k_global = GGML_TYPE_F16;
    std::vector<ggml_tensor *> k;
    std::vector<ggml_tensor *> v;

    // DFlash feature capture ring: [n_capture*hidden, cap] F32.
    ggml_tensor *         target_feat      = nullptr;
    int                   target_feat_cap  = 0;
    int                   n_capture_layers = 0;
    std::vector<int>      capture_layer_ids;
    ggml_context *        feat_ctx = nullptr;
    ggml_backend_buffer_t feat_buf = nullptr;

    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<ggml_context *>        shard_ctxs;
    std::vector<ggml_backend_buffer_t> shard_bufs;
};

// Token-id sequences that start a Muse tool call; once observed, the
// thinking-budget loop close watchdog is disarmed for the rest of the reply.
void  set_muse_glimmer_tool_openers(const std::vector<std::vector<int32_t>> & seqs);

bool  create_muse_glimmer_cache(ggml_backend_t backend, const MuseGlimmerWeights & w,
                                int max_ctx, MuseGlimmerCache & out,
                                int min_swa_headroom = 2048);
bool  create_muse_glimmer_cache_sharded(const std::vector<MuseGlimmerShardSpec> & shards,
                                        const MuseGlimmerWeights & w,
                                        int max_ctx, MuseGlimmerCache & out,
                                        int min_swa_headroom = 2048,
                                        int swa_cap_override = 0,
                                        ggml_type type_swa_override = GGML_TYPE_COUNT,
                                        ggml_type type_global_override = GGML_TYPE_COUNT);
void  free_muse_glimmer_cache(MuseGlimmerCache & c);
bool  create_muse_glimmer_target_feat(ggml_backend_t backend, MuseGlimmerCache & cache,
                                      int n_capture_layers, int hidden_size, int cap,
                                      ggml_type feat_type_override = GGML_TYPE_COUNT);

struct MuseGlimmerSnapshot {
    int  cur_pos = 0;
    int  swa_rows = 0;
    int  feat_rows = 0;
    bool paged_layout = false;
    bool state_only = false;
    bool has_tokens = false;
    uint64_t generation = 0;
    std::vector<ggml_tensor *> k_snap;
    std::vector<ggml_tensor *> v_snap;
    ggml_tensor *         feat_snap = nullptr;
    ggml_tensor *         meta_snap = nullptr;
    std::vector<int32_t>  tokens;
    std::vector<float>    last_logits;
    int32_t               last_tok = -1;
    KvSlotResidency::Snapshot kvflash_snap;
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
};

constexpr int32_t kMuseSnapMetaVersion = 1;
constexpr int     kMuseSnapMetaElems   = 6;  // {version, cur_pos, swa_rows, feat_rows, paged_layout, state_only}

void free_muse_glimmer_snapshot(MuseGlimmerSnapshot & s);
void write_muse_snap_meta(ggml_tensor * meta, int cur_pos, int swa_rows,
                          int feat_rows, bool paged_layout, bool state_only);
bool drop_muse_glimmer_snapshot_kv(MuseGlimmerSnapshot & snap,
                                   const MuseGlimmerWeights & w);

class MuseGlimmerDFlashTarget;
class MuseGlimmerBatchEngine;
class PagedKvPool;
struct PagedKvTensor;
struct MuseGlimmerResidencyTestAccess;

// Hybrid paged KV cache for concurrent serving (--paged-attention):
//   - Full layers (il % 4 == 3): dynamic PagedKvPool-backed [D, full_rows, Hk]
//   - SWA layers (il % 4 != 3): per-slot 4096-token ring [D, swa_rows, Hk]
struct MuseGlimmerPagedCache {
    bool active = false;
    int n_slots = 0;
    int max_ctx = 0;
    int n_layer = 0;
    int max_blocks_per_seq = 0;
    int swa_ring_blocks = 0;
    int swa_ring_tokens = 0;
    int pool_tokens = 0;
    int full_tree_scratch_base = 0;
    int swa_tree_scratch_base = 0;
    int tree_scratch_stride = 0;
    int64_t full_scratch_row = 0;
    int64_t swa_scratch_row = 0;
    ggml_type type_k_full = GGML_TYPE_Q8_0;
    ggml_type type_v_full = GGML_TYPE_Q8_0;
    ggml_type type_k_swa  = GGML_TYPE_F16;
    ggml_type type_v_swa  = GGML_TYPE_F16;

    std::vector<ggml_tensor *> k;
    std::vector<ggml_tensor *> v;
    ggml_tensor * full_block_table = nullptr;  // [max_blocks_per_seq, n_slots] I32
    ggml_tensor * swa_block_table  = nullptr;  // [swa_ring_blocks, n_slots] I32
    ggml_tensor * kv_seq_lens      = nullptr;  // [n_slots] I32 (SWA/logical)
    ggml_tensor * full_kv_seq_lens = nullptr;  // [n_slots] I32 (compact resident under KVFlash; else alias of kv_seq_lens)

    // Contiguous per-slot DFlash2 feature ring + tree scratch tail + dead row.
    ggml_tensor * target_feat_all = nullptr;
    int feat_cap = 0;
    int feat_tree_base = 0;
    int feat_scratch_row = 0;
    int n_capture_layers = 0;
    std::vector<int> capture_layer_ids;
    std::vector<DraftFeatureMirror> slot_mirrors;

    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_context *        feat_ctx = nullptr;
    ggml_backend_buffer_t feat_buf = nullptr;
};

// Shared graph-building helpers used by both single-stream MuseGlimmerBackend
// and concurrent MuseGlimmerBatchEngine so transformer math stays single-source.
struct MuseQkvProj {
    ggml_tensor * Q    = nullptr;
    ggml_tensor * gate = nullptr;
    ggml_tensor * K    = nullptr;
    ggml_tensor * V    = nullptr;
};

MuseQkvProj mg_project_qkv_gate(
    ggml_context * ctx, ggml_backend_t backend, const MuseGlimmerWeights & w,
    const MuseGlimmerLayer & L, ggml_tensor * cur, ggml_tensor * positions,
    int n_tokens, bool use_stacks, bool use_4way_qkv, bool norm_unfused);

ggml_tensor * mg_finish_attn_and_ffn(
    ggml_context * ctx, ggml_backend_t backend, const MuseGlimmerWeights & w,
    const MuseGlimmerLayer & L, ggml_tensor * cur, ggml_tensor * attn_2d,
    ggml_tensor * gate, int n_tokens, bool use_stacks, bool norm_unfused);

void mg_build_lm_head(
    ggml_context * ctx, ggml_cgraph * gf, const MuseGlimmerWeights & w,
    ggml_tensor * hidden_in, bool norm_unfused, bool argmax_only,
    ggml_tensor *& logits_out, ggml_tensor *& argmax_out);

void mg_append_feature_capture(
    ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * target_feat,
    int64_t total_feat_rows, int n_cap, int feat_slot,
    ggml_tensor * src_2d, ggml_tensor * feat_idxs, int hidden);

int32_t mg_sample_or_argmax_row(
    ggml_backend_t backend, ggml_tensor * logits_t, int row, int vocab,
    const SamplerCfg & cfg, const std::vector<int32_t> & hist,
    std::mt19937_64 & rng, std::vector<float> & host_row);

class MuseGlimmerBackend : public ModelBackend {
    friend class MuseGlimmerBatchEngine;
    friend struct MuseGlimmerResidencyTestAccess;
public:
    struct FrozenLayout {
        bool valid = false;

        // Model geometry & placement
        int n_layer = 0;
        int n_embd = 0;
        int head_dim = 0;
        int n_head_kv = 0;
        int swa_window = 0;
        std::vector<uint8_t> layer_is_swa;
        ggml_type compute_type = GGML_TYPE_F16;

        // Serial KV layout
        int max_ctx = 0;
        int swa_cap = 0;
        ggml_type serial_type_swa = GGML_TYPE_F16;
        ggml_type serial_type_global = GGML_TYPE_F16;

        // Draft layout
        bool has_draft = false;
        int draft_gpu = -1;
        int draft_block_size = 16;
        bool draft_rope_neox = true;
        bool draft_no_conv = false;
        int n_capture_layers = 0;
        std::vector<int> capture_layer_ids;
        int serial_feat_cap = 0;
        ggml_type feat_type = GGML_TYPE_BF16;
        int mirror_cap = 0;

        // Paged layout (when cfg_.paged_attention)
        bool paged = false;
        bool paged_has_spec = false;
        int paged_n_slots = 0;
        int paged_pool_tokens = 0;
        int paged_max_blocks_per_seq = 0;
        int paged_swa_ring_blocks = 0;
        int paged_swa_ring_tokens = 0;
        int paged_tree_scratch_stride = 0;
        ggml_type paged_type_full = GGML_TYPE_F16;
        ggml_type paged_type_swa = GGML_TYPE_F16;
        int paged_feat_cap = 0;

        // Vision layout
        bool has_vision = false;
        int vision_gpu = -1;
    };

    explicit MuseGlimmerBackend(MuseGlimmerBackendConfig cfg);
    ~MuseGlimmerBackend() override;

    MuseGlimmerBackend(const MuseGlimmerBackend &) = delete;
    MuseGlimmerBackend & operator=(const MuseGlimmerBackend &) = delete;

    bool init();

    void print_ready_banner() const override;
    BatchEngine * batch_engine() override;
    KvFlashStatus kvflash_status() const override;
    bool supports_coop_kvflash_scores() const override {
        return kvflash_active() && kvflash_prefill_reselect_ == 5;
    }

    bool supports_images() const override { return image_input_; }
    std::string image_placeholder() const override;
    ImagePrepareStatus prepare_images(std::vector<int32_t> & tokens,
                                      std::vector<EncodedImage> images,
                                      uint64_t context_capacity,
                                      uint64_t output_reserve,
                                      ImagePromptHandle & payload,
                                      std::string & error) const override;

    bool park(ParkTarget target) override;
    bool unpark(ParkTarget target) override;
    bool is_target_parked() const override { return parked_; }

    Residency residency() const override;
    bool release_gpus(const std::vector<int> & gpus, std::string & error) override;
    bool reinstate(std::string & error) override;
    void release_scratch() override;

    GenerateResult generate_impl(const GenerateRequest & req,
                                 const DaemonIO & io) override;

    bool snapshot_save(int slot) override;
    bool snapshot_save_deferred(int slot) override;
    void snapshot_flush_deferred() override;
    void snapshot_free(int slot) override;
    bool snapshot_used(int slot) const override;
    int  snapshot_cur_pos(int slot) const override;

    GenerateResult restore_and_generate_impl(int slot,
                                             const GenerateRequest & req,
                                             const DaemonIO & io) override;

    SnapshotRef snapshot_ref(int slot) const override;
    OwnedSnapshot snapshot_detach(int slot) override;
    OwnedSnapshot snapshot_take_displaced(int slot) override;
    void snapshot_drop_displaced(int slot) override;
    bool snapshot_adopt(int slot, ggml_context * ctx,
                        ggml_backend_buffer_t buf, int cur_pos,
                        int32_t last_tok = -1) override;
    size_t snapshot_bytes_estimate(int tokens) const override;
    size_t snapshot_state_bytes_estimate(int tokens) const override;
    bool snapshot_drop_kv(int slot) override;
    bool snapshot_state_only(int slot) const override;
    MemoryReport memory_report() const override;

    bool pflash_gives_candidate_scores() const override { return true; }
    CompressResult compress(const CompressRequest & req) override;
    std::vector<CompressResult> compress_batch(
        const std::vector<CompressRequest> & requests);
    void free_drafter() override;

    bool handle_compress(const std::string & line,
                         const DaemonIO & io) override;

    void shutdown() override;

    // Step forward: run n_tokens through all layers, write K/V into cache,
    // return logits for the last token. When capture_base >= 0, the
    // pre-layer residual of every capture layer is written into
    // cache_.target_feat at ring slot (kv_start+i) % cap.
    bool do_step(const float * embed, int n_tokens, int kv_start,
                 std::vector<float> & out_logits, int capture_base = -1,
                 std::vector<float> * all_logits = nullptr,
                 std::vector<int32_t> * all_argmax = nullptr,
                 bool need_logits = true,
                 bool skip_host_logits_readback = false,
                 const luce::common::DDTree * tree = nullptr);
    bool do_verify_device_logits(const std::vector<int32_t> & tokens, int base_pos);
    bool do_verify_tree_argmax(const std::vector<int32_t> & tokens, const luce::common::DDTree & tree, int base_pos, std::vector<int32_t> & out_argmax);
    bool do_verify_tree_device_logits(const std::vector<int32_t> & tokens, const luce::common::DDTree & tree, int base_pos);
    bool read_verify_row(int row, std::vector<float> & out);
    int32_t sample_verify_row(int row, const SamplerCfg & cfg,
                              const std::vector<int32_t> & hist,
                              std::mt19937_64 & rng,
                              std::vector<float> & fallback_buf);

    // Accessors for the DFlash target adapter.
    MuseGlimmerWeights & weights() { return w_; }
    MuseGlimmerCache & cache_ref() { return cache_; }
    int draft_mask_token() const { return dw_.mask_token_id; }
    const std::vector<int> & draft_capture_ids() const { return dw_.capture_layer_ids; }
    int draft_n_target_layers() const { return dw_.n_target_layers; }

    bool load_decode_draft(bool reinstate_mode = false);
    void free_decode_draft();

private:
    MuseGlimmerBackendConfig cfg_;
    ggml_backend_t        backend_ = nullptr;
    MuseGlimmerWeights    w_;
    MuseGlimmerCache      cache_;
    bool                  parked_ = false;
    bool                  released_ = false;
    FrozenLayout          frozen_;
    bool                  unpark_pending_ = false;

    std::unique_ptr<vision::MuseGlimmerVisionTower> vision_;
    vision::MuseGlimmerVisionConfig vision_config_;
    ggml_backend_t        vision_backend_ = nullptr;
    bool                  vision_backend_owned_ = false;
    bool                  image_input_ = false;
    int32_t               image_pad_id_ = -1;
    static constexpr size_t kVisionEmbedCacheMax = 32;
    struct VisionCacheEntry {
        MuseGlimmerImageKey key;
        std::vector<float>  rows;
    };
    std::list<VisionCacheEntry> vision_embed_lru_;
    std::unordered_map<MuseGlimmerImageKey,
                       std::list<VisionCacheEntry>::iterator,
                       MuseGlimmerImageKeyHash> vision_embed_index_;

    // DFlash draft state
    DraftWeights          dw_;
    ggml_backend_t        draft_backend_ = nullptr;
    bool                  owns_draft_backend_ = true;
    DraftFeatureMirror    feature_mirror_;
    bool                  feature_mirror_owning_ = true;
    DraftKvState          draft_kv_;
    PinnedTransfer        pinned_xfer_;
    PinnedStage           step_io_stage_;
    PinnedStage           draft_io_stage_;
    struct MuseStepGraph;
    struct ShardState;
    static constexpr size_t kMaxStepGraphs = 8;
    std::vector<std::unique_ptr<ShardState>> shards_;
    MuseStepGraph *       last_step_graph_ = nullptr;
    void clear_step_graphs();
    std::vector<MuseGlimmerShardSpec> shard_specs() const;
    DFlash2BatchSelectorCache dflash2_selector_cache_;
    MuseGlimmerDFlashTarget * dflash_target_ = nullptr;
    bool                  draft_parked_ = false;
    bool                  draft_unpark_pending_ = false;
    void retry_pending_unpark();

    // PFlash drafter state (separate from DFlash2 decode drafter)
    DrafterContext        pflash_drafter_ctx_;
    bool                  pflash_drafter_loaded_ = false;
    std::mutex            pflash_drafter_mu_;
    void free_pflash_drafter_locked();

    // KVFlash 2.0 bounded residency (13 full-attention NoPE layers, Mode 5 cross-tok recall)
    struct KvFlashChatState;
    int                   kvflash_tokens_ = 0;
    int                   kvflash_prefill_reselect_ = 0;
    int                   kvflash_recall_blocks_ = 0;
    int                   kvflash_select_unit_ = 10;
    int                   kvflash_preamble_reserve_ = 0;
    std::string           kvflash_drafter_path_;
    std::atomic<bool>     kvflash_drafter_failed_{false};
    std::unique_ptr<KvFlashChatState> kvflash_chat_;
    bool kvflash_active() const { return kvflash_tokens_ > 0; }
    int  kvflash_drafter_gpu() const;
    bool kvflash_load_drafter_locked();
    bool kvflash_load_drafter();
    bool kvflash_score_pflash2(const std::vector<int32_t> & ids, int chunk_tokens,
                               std::vector<float> & out, double & ms_out, int & segs_out);
    void kvflash_find_chat_bounds(const std::vector<int32_t> & prompt,
                                  int & preamble_end, int & last_user_r,
                                  int * terminal_cut = nullptr) const;

    SamplerCfg            sampler_;
    std::mt19937_64       sampler_rng_{std::random_device{}()};

    static constexpr int PREFIX_SLOTS = ModelBackend::kMaxSlots;
    MuseGlimmerSnapshot   snapshots_[PREFIX_SLOTS];
    MuseGlimmerSnapshot   displaced_snapshots_[PREFIX_SLOTS];
    uint64_t              next_snap_gen_ = 1;
    int                   live_slot_ = -1;
    std::vector<int32_t>  live_kv_tokens_;
    bool                  live_kv_valid_ = false;
    SuffixMatchIndex      suffix_index_;

    bool load_vision();
    bool encode_images(const MuseGlimmerImagePrompt & prompt,
                       MuseGlimmerImageRows & rows,
                       std::string & error,
                       int min_pos = 0);
    int do_prefill(const std::vector<int32_t> & tokens, const DaemonIO & io,
                   int kv_offset = 0, int snap_slot = -1, int snap_pos = -1,
                   const MuseGlimmerImageRows * images = nullptr,
                   const std::vector<int32_t> * key_tokens = nullptr);
    bool do_decode(int committed, std::vector<int32_t> & out_tokens,
                   const DaemonIO & io, ThinkingBudget & budget,
                   bool & forced_close);
    bool do_spec_decode(int committed, int32_t last_tok,
                        std::vector<int32_t> & out_tokens,
                        const DaemonIO & io, ThinkingBudget & budget,
                        float * accept_rate_out = nullptr);

    bool finish_decode(int committed, int32_t prompt_back, const GenerateRequest & req,
                       const DaemonIO & out_io, GenerateResult & result);
    bool embed_one(int32_t tok, std::vector<float> & embed_buf);

    std::vector<float> last_logits_;
    ggml_backend_t snap_backend_ = nullptr;
    bool           norm_fuse_ = false;      // expose RMS_NORM->MUL[->ROPE] to fusion
    bool           maskless_causal_ = false;  // RDNA WMMA maskless causal attention

    MuseGlimmerPagedCache                   paged_cache_;
    std::unique_ptr<PagedKvPool>            paged_pool_;
    std::unique_ptr<MuseGlimmerBatchEngine> batch_engine_;
    std::vector<int> all_gpus() const;
    void add_shard_for_test(int gpu, int layer_begin, int layer_end, ggml_backend_t backend);
    void record_frozen_layout();
    bool flush_deferred_snapshot_checked();
    void release_all_device_state();
    std::vector<PagedKvTensor> build_paged_offload_tensors() const;
    bool allocate_paged_cache(bool reinstate_mode);
    bool init_paged_cache_and_engine();
    bool alloc_paged_target_feat(bool reinstate_mode = false);
    void free_paged_target_feat();
    void free_paged_cache();
};

}  // namespace luce::common
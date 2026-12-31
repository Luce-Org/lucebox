// Hybrid cache for NemoChonk: attention KV, indexer KV, GDN states, conv states.
#pragma once

#include "nemochonk_internal.h"
#include "common/pinned_stage.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

struct ggml_backend_sched;
typedef struct ggml_backend_sched * ggml_backend_sched_t;

namespace luce::common {

class PinnedTransfer;

constexpr int kNemochonkDraftShortVocab = 32768;
constexpr int kNemochonkDraftShortBase  = 28672;
constexpr int kNemochonkDraftShortRing  = kNemochonkDraftShortVocab - kNemochonkDraftShortBase;

struct NemochonkSlotStates {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<ggml_tensor *> state; // per layer: F32 [ssm_d_state, ssm_d_state, ssm_n_group, n_slots] for Recr layers, nullptr for Attn
    int n_slots = 0;
};

bool create_nemochonk_slot_states(ggml_backend_t backend, const NemoChonkWeights & w,
                                  int n_slots, NemochonkSlotStates & out);
void free_nemochonk_slot_states(NemochonkSlotStates & s);

constexpr int kNemochonkMaxBatchedVerifySlots = 4;
constexpr int kNemochonkMaxBatchedWorkspaces = 6;

inline int nemochonk_batched_workspace_cap(int n_slots) {
    if (n_slots <= 1) return 0;
    return std::min(kNemochonkMaxBatchedWorkspaces, std::max(2, n_slots));
}

int nemochonk_affordable_mtp_slots(int n_slots,
                                   bool mtp_enabled,
                                   size_t mtp_extra_bytes_one,
                                   bool vram_known,
                                   int64_t avail_for_mtp_bytes,
                                   int64_t spare_after_all_experts_bytes);

int nemochonk_mtp_depth_env();

bool nemochonk_gdn_verify_rollback_supported(ggml_backend_t backend, int ssm_d_state);

void nemochonk_add_sched_buffer_bytes(ggml_backend_sched_t sched,
                                      ggml_backend_t target_backend,
                                      ggml_backend_t expert_backend,
                                      size_t & target_bytes,
                                      size_t & expert_bytes);

struct NemochonkCache {
    int max_ctx = 0;
    int max_ctx_pad = 0;
    int cur_pos = 0;
    int n_layer = 0;
    int n_attn = 0;
    int n_recr = 0;
    int n_embd = 0;
    int n_vocab = 0;
    bool model_has_mtp = false;
    const NemochonkSlotStates * slot_states = nullptr;

    ggml_backend_t        backend = nullptr;  // device backend owning buf
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;

    // Per-layer tensors; null for layers of the other kind.
    std::vector<ggml_tensor *> k;           // attn: F16 [256, max_ctx_pad, 1]
    std::vector<ggml_tensor *> v;           // attn: F16 [256, max_ctx_pad, 1]
    std::vector<ggml_tensor *> indexer_k;   // attn: F16 [128, max_ctx_pad]
    std::vector<ggml_tensor *> state;       // recr: F32 [128, 128, 24]
    std::vector<ggml_tensor *> conv;        // recr: F32 [3, 16896]

    // MTP draft layer attention cache (own positions, capped).
    ggml_tensor * mtp_k = nullptr;          // F16 [256, mtp_max_ctx_pad, 1]
    ggml_tensor * mtp_v = nullptr;          // F16 [256, mtp_max_ctx_pad, 1]
    ggml_tensor * mtp_indexer_k = nullptr;  // F16 [128, mtp_max_ctx_pad]
    int mtp_max_ctx = 0;
    int mtp_max_ctx_pad = 0;
    int mtp_cur_pos = 0;
    int32_t last_tok = -1;

    // Speculative verify rollback workspace (allocated with the MTP cache):
    // GDN replay logs, per-token conv windows, and the mapped-verify slot id.
    ggml_tensor * spec_slot0 = nullptr;
    std::vector<ggml_tensor *> spec_log;   // recr layers: F32 1D
    std::vector<ggml_tensor *> spec_conv;  // recr layers: F32 [3, channels, MAX_VERIFY]
    std::vector<std::vector<ggml_tensor *>> spec_conv_rows;  // per layer per-token views
    bool verify_rollback_ok = false;

    // Persistent metadata arenas for decode/verify/draft graphs so rebuilt
    // graphs keep identical tensor addresses (enables GPU graph capture/replay).
    struct StableCtx {
        int kind = 0;
        int a = 0;
        int b = 0;
        uint64_t last_use = 0;
        ggml_context * ctx = nullptr;
        ggml_cgraph * gf = nullptr;
        ggml_tensor * in_all = nullptr;
        ggml_tensor * in_embed = nullptr;
        ggml_tensor * in_hidden = nullptr;
        ggml_tensor * in_mask = nullptr;
        ggml_tensor * in_pos = nullptr;
        ggml_tensor * out_logits = nullptr;
        ggml_tensor * out_logits_expert = nullptr;
        ggml_tensor * out_hidden = nullptr;
        ggml_tensor * out_best = nullptr;
        ggml_tensor * out_best_val = nullptr;
        ggml_tensor * out_best_expert = nullptr;
        ggml_tensor * out_best_val_expert = nullptr;
        ggml_tensor * out_top_ids = nullptr;
        ggml_tensor * out_top_vals = nullptr;
        ggml_tensor * out_top_ids_expert = nullptr;
        ggml_tensor * out_top_vals_expert = nullptr;
        ggml_tensor * out_pack = nullptr;
        std::vector<ggml_tensor *> expert_nodes;
        void * gallocr = nullptr;
        ggml_backend_sched_t sched = nullptr;
        bool direct = false;
        bool split_cached = false;
        bool sched_ready = false;
        int verify_mode = 0;
    };
    std::vector<StableCtx> stable_ctxs;
    ggml_backend_t split_cpu = nullptr;  // CPU backend shared by cached split schedulers
    PinnedStage io_stage;                // pinned host staging for target decode/verify I/O
    PinnedStage io_stage_kv;             // dedicated pinned staging for async MTP KV catch-up
    PinnedStage io_stage_expert;         // pinned host staging for expert-side LM head logits
    // Which graph a scheduler is currently allocated for (to reuse allocations).
    std::unordered_map<const void *, const void *> sched_current;

    // Optional request-local 32K Q4_0 draft shortlist (54 MiB: fits in R9700 64 MiB
    // Infinity Cache and cuts Strix Halo draft head traffic 8x, 100% lossless since
    // target verify always runs the full exact vocabulary).
    ggml_context *        draft_short_ctx = nullptr;
    ggml_backend_buffer_t draft_short_buf = nullptr;
    ggml_tensor *         draft_short_w   = nullptr;  // Q4_0 [n_embd, kNemochonkDraftShortVocab]
    ggml_tensor *         draft_short_map = nullptr;  // I32  [1, kNemochonkDraftShortVocab]
    std::vector<int32_t>  draft_short_orig;           // canonical Anti-Cone global ID per local slot
    std::vector<int32_t>  draft_short_l2g;            // local -> global token ID
    std::vector<int32_t>  draft_short_g2l;            // global -> local slot (-1 if absent)
    std::vector<int32_t>  draft_short_dirty;          // dynamic ring slots mutated in current request
    std::vector<uint8_t>  draft_short_dirty_mark;     // dedup bit per dynamic ring slot
    int                   draft_short_ring_head = 0;
    bool                  draft_short_init_attempted = false;
    bool                  draft_short_base_ready = false;
    bool                  draft_short_active = false;
    int                   draft_short_obs = 0;
    double                draft_short_miss_ema = 0.0;
};

struct NemochonkSnapshot {
    int  cur_pos = 0;
    int32_t last_tok = -1;
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<ggml_tensor *> k;
    std::vector<ggml_tensor *> v;
    std::vector<ggml_tensor *> indexer_k;
    std::vector<ggml_tensor *> state;
    std::vector<ggml_tensor *> conv;
    ggml_tensor * mtp_k_snap = nullptr;     // [head_dim, max(1, mtp_tokens), ne2] when cache has MTP
    ggml_tensor * mtp_v_snap = nullptr;     // [head_dim, max(1, mtp_tokens), ne2] when cache has MTP
    ggml_tensor * mtp_idx_snap = nullptr;   // [idx_dim, max(1, mtp_tokens)] when cache has MTP
    ggml_tensor * pending_h_snap = nullptr; // F32 [1, max(1, n_embd)] when cache has MTP
    ggml_tensor * logits_snap = nullptr;    // F32 [1, max(1, n_vocab)] "snap_logits"
    ggml_tensor * meta_snap = nullptr;      // I32 [7] "snap_meta"
    int mtp_tokens = 0;
    bool has_mtp = false;
    std::vector<float> logits;              // logits after cur_pos tokens, when captured at a boundary
    std::vector<float> pending_h;
    std::vector<int32_t> tokens;
    bool has_tokens = false;
    bool state_only = false;
    bool deferred = false;
    int live_slot = -1;
    size_t stored_bytes = 0;
};

struct NemochonkBatchedWorkspace {
    int batch_slots = 0;
    int rows_per_slot = 0;
    bool verify = false;
    bool want_hidden = false;
    bool full_logits = false;
    bool need_greedy = false;
    uint64_t last_use = 0;
    std::vector<const NemochonkCache *> caches;
    std::vector<int> kv_pads;            // per-slot allocated kv_pad span
    std::vector<size_t> mask_offsets;    // per-slot float offset in in_mask_all (64-float aligned)
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    void * gallocr = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_backend_t split_cpu = nullptr;
    bool direct = false;
    bool split_cached = false;
    ggml_tensor * in_embed = nullptr;
    ggml_tensor * in_mask_all = nullptr;
    ggml_tensor * in_pos_all = nullptr;
    ggml_tensor * in_slot_ids = nullptr;
    ggml_tensor * out_hidden = nullptr;
    ggml_tensor * out_logits = nullptr;
    ggml_tensor * out_logits_expert = nullptr;
    ggml_tensor * out_best = nullptr;
    ggml_tensor * out_best_val = nullptr;
    ggml_tensor * out_best_expert = nullptr;
    ggml_tensor * out_best_val_expert = nullptr;
    std::vector<ggml_tensor *> expert_nodes;
    PinnedStage io_stage;
    PinnedStage io_stage_expert;
    std::vector<float> scratch_mask;
    std::vector<int64_t> scratch_pos;
    std::vector<int32_t> scratch_slots;
};

void free_nemochonk_batched_workspace(NemochonkBatchedWorkspace & ws,
                                      ggml_backend_t target_backend,
                                      ggml_backend_t expert_backend = nullptr);

void nemochonk_add_batched_workspace_bytes(const NemochonkBatchedWorkspace & ws,
                                           ggml_backend_t target_backend,
                                           ggml_backend_t expert_backend,
                                           size_t & target_bytes,
                                           size_t & expert_bytes);

void nemochonk_add_cache_graph_bytes(const NemochonkCache & c,
                                     ggml_backend_t target_backend,
                                     ggml_backend_t expert_backend,
                                     size_t & target_bytes,
                                     size_t & expert_bytes);

bool create_nemochonk_cache(ggml_backend_t backend, const NemoChonkWeights & w,
                            int max_ctx, NemochonkCache & out,
                            bool with_mtp = true,
                            const NemochonkSlotStates * slot_states = nullptr,
                            int state_slot = -1);
void clear_nemochonk_stable_graphs(NemochonkCache & c,
                                   ggml_backend_t target_backend,
                                   ggml_backend_t expert_backend = nullptr);
void free_nemochonk_cache(NemochonkCache & c,
                          ggml_backend_t expert_backend = nullptr);

// Request-local dynamic hot-vocab Q4_0 MTP draft shortlist lifecycle.
// Reset on prefill/restore (restoring any dirty dynamic slots for strict
// request isolation and warming prompt tokens >= base); observe verified
// target winners after each step to admit missed tokens asynchronously and
// fall back to full draft_output if an OOD stream sustains >10% miss rate.
void nemochonk_draft_shortlist_reset(NemochonkCache & cache,
                                     const NemoChonkWeights & w,
                                     const int32_t * prompt_tokens,
                                     int n_prompt);
void nemochonk_draft_shortlist_observe(NemochonkCache & cache,
                                       const NemoChonkWeights & w,
                                       const int32_t * emitted_tokens,
                                       int n_emitted);

// Snapshots are compact, row-sized, and disk-layout-invariant: variable lengths
// live solely in ne[1] (min 1 zeroed placeholder row), and the exact same tensor
// names are always declared for a given cache geometry. A failed save leaves
// `out` untouched.
bool save_nemochonk_snapshot(const NemochonkCache & cache,
                             ggml_backend_t snap_backend,
                             NemochonkSnapshot & out,
                             const float * logits = nullptr,
                             int n_vocab = 0,
                             int last_tok = -1,
                             const NemochonkSnapshot * base_snap = nullptr,
                             PinnedTransfer * transfer = nullptr,
                             const std::vector<float> * pending_h = nullptr,
                             bool capture_mtp = false,
                             bool state_only = false);

bool restore_nemochonk_snapshot(const NemochonkSnapshot & snap,
                                NemochonkCache & cache,
                                const NemochonkSnapshot * kv_source = nullptr,
                                bool skip_kv = false,
                                bool skip_mtp_kv = false,
                                PinnedTransfer * transfer = nullptr,
                                std::vector<float> * out_pending_h = nullptr,
                                bool * out_has_mtp = nullptr);

// Shrinks attention, MTP row, and logits tensors to 1-row/1-element zeroed
// placeholders while preserving recurrent/conv states, pending_h, and meta
// (clearing has_logits/n_vocab in meta and host logits).
bool drop_nemochonk_snapshot_rows(NemochonkSnapshot & snap);

void free_nemochonk_snapshot(NemochonkSnapshot & s);

// Takes ownership of ctx/buf on success; on failure leaves `out` untouched and
// does NOT free ctx/buf (caller owns on false return).
bool adopt_nemochonk_snapshot(const NemochonkCache & ref_cache,
                              ggml_context * ctx,
                              ggml_backend_buffer_t buf,
                              int cur_pos,
                              int last_tok,
                              NemochonkSnapshot & out);

// Exact resident byte count for a materialized snapshot: backend buffer plus
// host vector capacities (`logits`, `pending_h`, `tokens`).
size_t nemochonk_snapshot_actual_bytes(const NemochonkSnapshot & s);

// Row-sized snapshot byte estimate at `tokens` (>= 0) for budget planning;
// matches save_nemochonk_snapshot's CPU buffer plus host vector sizes.
size_t nemochonk_snapshot_bytes_estimate(const NemochonkCache & cache, int tokens,
                                         bool state_only = false);

}  // namespace luce::common

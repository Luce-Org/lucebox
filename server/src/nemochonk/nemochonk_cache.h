// Hybrid cache for NemoChonk: attention KV, indexer KV, GDN states, conv states.
#pragma once

#include "nemochonk_internal.h"
#include "common/kvflash_pager.h"
#include "common/pinned_stage.h"

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

struct ggml_backend_sched;
typedef struct ggml_backend_sched * ggml_backend_sched_t;

namespace luce::common {

class PinnedTransfer;

constexpr int kNemochonkDraftShortVocab = 32768;
constexpr int kNemochonkDraftShortBase  = 28672;
constexpr int kNemochonkDraftShortRing  = kNemochonkDraftShortVocab - kNemochonkDraftShortBase;

struct NemochonkCache {
    int max_ctx = 0;
    int max_ctx_pad = 0;
    int cur_pos = 0;
    int n_layer = 0;
    int n_attn = 0;
    int n_recr = 0;
    int n_vocab = 0;
    int n_embd = 0;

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

    // KVFlash 2.0 bounded residency over the 10 attention layers' K/V (indexer_k stays full).
    std::unique_ptr<KvFlashPager> kvflash;
    int pool_tokens = 0;
    int pool_pad = 0;
    int indexer_top_k = 0;
    std::vector<float> recall_live_scores;
    int recall_prompt_chunks = 0;
    int decode_recall_accum = 0;

    // Persistent metadata arenas for decode/verify/draft graphs so rebuilt
    // graphs keep identical tensor addresses (enables GPU graph capture/replay).
    struct StableCtx {
        int kind = 0;
        int a = 0;
        int b = 0;
        int c = 0;
        uint64_t last_use = 0;
        ggml_context * ctx = nullptr;
        ggml_cgraph * gf = nullptr;
        ggml_tensor * in_all = nullptr;
        ggml_tensor * in_embed = nullptr;
        ggml_tensor * in_hidden = nullptr;
        ggml_tensor * in_mask = nullptr;
        ggml_tensor * in_pos = nullptr;
        ggml_tensor * in_idx_mask = nullptr;
        ggml_tensor * in_kv_wrows = nullptr;
        ggml_tensor * in_slot_map = nullptr;
        ggml_tensor * in_mask2 = nullptr;
        ggml_tensor * in_pos2 = nullptr;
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
    KvFlashCowSnapshot         kvflash_snap;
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
    uint64_t generation = 0;
    size_t stored_bytes = 0;
};

inline bool nemochonk_kvflash_recall_enabled(const NemochonkCache & cache) {
    return cache.kvflash != nullptr &&
           !kvflash_policy_is_lru() &&
           (cache.indexer_top_k <= 0 || cache.max_ctx_pad > cache.indexer_top_k);
}
constexpr int kNemochonkDecodeRecallInterval = 16;
inline bool nemochonk_should_decode_recall_probe(const NemochonkCache & cache) {
    return nemochonk_kvflash_recall_enabled(cache) &&
           cache.cur_pos > cache.pool_tokens &&
           cache.decode_recall_accum >= kNemochonkDecodeRecallInterval - 1;
}
// Clamp speculative draft depth `k` so rows [pos + 1 .. pos + k] never
// trigger an extra KVFlash eviction beyond row 0 (`pos`) and never skip
// past the 1-in-16 mid-decode recall probe row.
inline int nemochonk_clamp_mtp_k(const NemochonkCache & cache, int pos, int k) {
    if (!cache.kvflash || k <= 0) return k;
    if (nemochonk_kvflash_recall_enabled(cache) && pos + k > cache.pool_tokens) {
        const int non_probe_rem =
            (kNemochonkDecodeRecallInterval - 1) - cache.decode_recall_accum;
        if (non_probe_rem <= 1) return 0;
        k = std::min(k, non_probe_rem - 1);
    }
    const int ct = cache.kvflash->chunk_tokens();
    if (ct <= 0) return k;
    const int c0 = pos / ct;
    int free_after_r0 = cache.kvflash->free_block_count() -
                        (cache.kvflash->is_resident(c0) ? 0 : 1);
    int safe_k = 0;
    int prev_c = c0;
    for (int r = 1; r <= k; ++r) {
        const int c = (pos + r) / ct;
        if (c != prev_c) {
            if (!cache.kvflash->is_resident(c)) {
                if (free_after_r0 <= 0) break;
                --free_after_r0;
            }
            prev_c = c;
        }
        safe_k = r;
    }
    return safe_k;
}

bool create_nemochonk_cache(ggml_backend_t backend, const NemoChonkWeights & w,
                            int max_ctx, NemochonkCache & out, int pool_tokens = 0,
                            std::shared_ptr<KvFlashHostBudget> host_budget = nullptr);
std::shared_ptr<KvFlashHostBudget> nemochonk_make_kvflash_host_budget();
inline size_t nemochonk_snapshot_host_reserve_bytes(const NemochonkCache & cache) {
    if (!cache.kvflash || !cache.kvflash->host_budget()) return 0;
    return kvflash_snapshot_host_reserve_bytes(cache.kvflash->host_budget()->max_bytes);
}
int nemochonk_recall_tail_pos(const NemochonkCache & cache, int begin, int total);
int nemochonk_resolve_kvflash_pool_request(int max_ctx);
int nemochonk_resolve_kvflash_pool(int max_ctx);
void nemochonk_sync_kvflash_scores(NemochonkCache & cache);
void nemochonk_restore_kvflash_scores(NemochonkCache & cache, int nc);
void nemochonk_init_recall_state(NemochonkCache & cache, int prompt_len);
int nemochonk_dsa_recall_prompt(NemochonkCache & cache,
                                const std::vector<int32_t> & topk_ids,
                                int n_queries, int top_k, int prompt_len);
int nemochonk_dsa_recall_mid_decode(NemochonkCache & cache,
                                    const std::vector<int32_t> & topk_ids,
                                    int top_k);

struct NemochonkGdnStateSave {
    std::vector<std::vector<uint8_t>> state;
    std::vector<std::vector<uint8_t>> conv;
    bool valid = false;
};
bool save_nemochonk_gdn_state(const NemochonkCache & cache, NemochonkGdnStateSave & out);
bool restore_nemochonk_gdn_state(NemochonkCache & cache, const NemochonkGdnStateSave & saved);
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

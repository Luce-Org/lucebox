// Hybrid cache for NemoChonk: attention KV, indexer KV, GDN states, conv states.
#pragma once

#include "nemochonk_internal.h"
#include "common/pinned_stage.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

struct ggml_backend_sched;
typedef struct ggml_backend_sched * ggml_backend_sched_t;

namespace luce::common {

struct NemochonkCache {
    int max_ctx = 0;
    int max_ctx_pad = 0;
    int cur_pos = 0;
    int n_layer = 0;
    int n_attn = 0;
    int n_recr = 0;
    int n_vocab = 0;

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
        int c = 0;
        uint64_t last_use = 0;
        ggml_context * ctx = nullptr;
        ggml_cgraph * gf = nullptr;
        ggml_tensor * in_all = nullptr;
        ggml_tensor * in_embed = nullptr;
        ggml_tensor * in_hidden = nullptr;
        ggml_tensor * in_mask = nullptr;
        ggml_tensor * in_pos = nullptr;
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
    ggml_tensor * logits_tensor = nullptr;  // optional F32 [n_vocab] "snap_logits" in ctx
    std::vector<float> logits;  // logits after cur_pos tokens, when captured at a boundary
};

bool create_nemochonk_cache(ggml_backend_t backend, const NemoChonkWeights & w,
                            int max_ctx, NemochonkCache & out);
void clear_nemochonk_stable_graphs(NemochonkCache & c,
                                   ggml_backend_t target_backend,
                                   ggml_backend_t expert_backend = nullptr);
void free_nemochonk_cache(NemochonkCache & c,
                          ggml_backend_t expert_backend = nullptr);

// Snapshots are allocated on `snap_backend` (the host/CPU snapshot backend) and
// hold the full padded cache tensors plus optional next-token logits. A failed
// save leaves `snap` untouched.
bool save_nemochonk_snapshot(ggml_backend_t snap_backend, const NemochonkCache & cache,
                             NemochonkSnapshot & snap, int cur_pos, int32_t last_tok,
                             const std::vector<float> & logits);
bool restore_nemochonk_snapshot(NemochonkCache & cache, const NemochonkSnapshot & snap);
void free_nemochonk_snapshot(NemochonkSnapshot & s);
// Takes ownership of ctx/buf on success; on failure leaves `snap` empty and the
// caller still owns ctx/buf.
bool adopt_nemochonk_snapshot(ggml_context * ctx, ggml_backend_buffer_t buf,
                              int cur_pos, int32_t last_tok,
                              const NemochonkCache & cache, NemochonkSnapshot & snap);

// Full padded snapshot allocation size for an estimate at `tokens` (>0), or 0
// when nothing would be stored. Snapshots hold the full padded cache tensors so
// the cost is independent of cur_pos; the estimate exists so the prefix cache
// can budget resident snapshots.
size_t nemochonk_snapshot_bytes_estimate(const NemochonkCache & cache, int tokens);

}  // namespace luce::common

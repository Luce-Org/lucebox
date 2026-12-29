// NemoChonk graph builder and forward execution (target + optional expert device).
#pragma once

#include "nemochonk_internal.h"
#include "nemochonk_cache.h"

#include <vector>

#include <cstddef>

struct ggml_backend_sched;
typedef struct ggml_backend_sched * ggml_backend_sched_t;

namespace luce::common {

// Maximum graph nodes / tensors allocated per forward graph.
constexpr int kNemochonkGraphNodes = 32768;

// Slot-local KVFlash pager capacity error (safe to isolate per slot in
// NemochonkBatchEngine::step without retiring healthy sibling slots).
inline constexpr const char * kNemochonkKvFlashAllocErr =
    "nemochonk: kvflash alloc_span failed";

// Transient prefill graph memory budget (bytes) for the per-chunk masks and
// indexer scores (F32 base mask, sparse scores/mask, F16 mask, tiled top-k
// workspace). These buffers grow with kv_len * n_tokens, so long-context
// prefill shrinks the chunk width to keep them within this budget; short
// context keeps the configured chunk. Override with NEMOCHONK_PREFILL_MEM_MB
// (0 disables adaptive chunking).
size_t nemochonk_prefill_mem_budget_bytes();

// Effective chunk width for a chunk starting at absolute position `pos0`,
// bounded by `want`. Depends on `pos0`, `want`, and the cache geometry, so
// callers must pass their fixed configured chunk width as `want` (not the
// remaining prompt length) to keep cold and restored prefills cutting at
// identical boundaries.
int nemochonk_prefill_chunk_for_pos(int pos0, int want, int max_ctx, int max_ctx_pad,
                                    int min_kv_pad = 0,
                                    int recall_topk_per_tok_bytes = 0,
                                    int64_t budget_bytes = -1);

// Build and run one forward pass of `n_tokens` tokens starting at absolute
// position `pos0`. `embed` is F32 [n_embd, n_tokens] on the host. Writes the
// logits of the last token of the chunk into `out_logits`.
bool nemochonk_graph_forward(ggml_backend_t target_backend,
                             ggml_backend_t expert_backend,
                             ggml_backend_sched_t sched,
                             const NemoChonkWeights & w,
                             NemochonkCache & cache,
                             int pos0, int n_tokens,
                             const float * embed,
                             std::vector<float> & out_logits);

// Single-token decode forward with shared mid-decode KVFlash recall probe
// dispatch and exact 1-in-16 row accounting across serial and batched paths.
// When a probe fires, `*out_greedy_tok` (if provided) is left as -1 so callers
// sample from `out_logits`.
bool nemochonk_decode_forward_one(ggml_backend_t target_backend,
                                  ggml_backend_t expert_backend,
                                  ggml_backend_sched_t sched,
                                  const NemoChonkWeights & w,
                                  NemochonkCache & cache,
                                  int pos,
                                  const float * embed,
                                  bool want_hidden,
                                  std::vector<float> & out_logits,
                                  std::vector<float> & out_hidden,
                                  int32_t * out_greedy_tok = nullptr);

// Extended target forward: optionally return logits for every token row
// (`all_logits`, verify batches) and the final normalized hidden rows
// (`out_hidden` [n_embd, n_tokens]). `verify` selects the read-only mapped
// GDN verify kernel and captures replay logs + conv windows for rollback.
bool nemochonk_graph_forward_ex(ggml_backend_t target_backend,
                                ggml_backend_t expert_backend,
                                ggml_backend_sched_t sched,
                                const NemoChonkWeights & w,
                                NemochonkCache & cache,
                                int pos0, int n_tokens,
                                const float * embed,
                                bool all_logits, bool want_hidden, bool verify,
                                std::vector<float> & out_logits,
                                std::vector<float> & out_hidden,
                                bool lazy_logits = false,
                                ggml_tensor ** out_logits_tensor = nullptr,
                                int32_t * out_greedy_tok = nullptr,
                                ggml_tensor ** out_logits_expert_tensor = nullptr,
                                int top_k = 0,
                                std::vector<int32_t> * out_top_ids = nullptr,
                                std::vector<float> * out_top_vals = nullptr,
                                std::vector<int32_t> * out_idx_topk = nullptr,
                                bool recall_unmasked = false);

// Batched two-slot speculative verify: processes `n_per_slot` verify tokens
// for both `cache0` and `cache1` in a single dual-GPU trunk pass (T = 2 * R),
// sharing all dense and routed-MoE weight reads across both concurrent users.
bool nemochonk_graph_verify_batch2(ggml_backend_t target_backend,
                                   ggml_backend_t expert_backend,
                                   ggml_backend_sched_t sched,
                                   const NemoChonkWeights & w,
                                   NemochonkCache & cache0,
                                   NemochonkCache & cache1,
                                   int pos0, int pos1, int n_per_slot,
                                   const float * embed,
                                   std::vector<float> & out_logits,
                                   std::vector<float> & out_hidden,
                                   int32_t * out_greedy_tok = nullptr);

// MTP draft layer: KV-only catch-up for `n_tokens` tokens at positions
// [pos0, pos0+n_tokens), paired with the shifted hidden rows.
bool nemochonk_mtp_kv_update(ggml_backend_t target_backend,
                             ggml_backend_t expert_backend,
                             ggml_backend_sched_t sched,
                             const NemoChonkWeights & w,
                             NemochonkCache & cache,
                             int pos0, int n_tokens,
                             const float * embed, const float * hidden);

// One MTP draft step (T=1) at absolute position `pos`, returning the MTP
// hidden row (for chaining) and optional vocab logits or GPU top-k candidates.
bool nemochonk_mtp_draft(ggml_backend_t target_backend,
                         ggml_backend_t expert_backend,
                         ggml_backend_sched_t sched,
                         const NemoChonkWeights & w,
                         NemochonkCache & cache,
                         int pos,
                         const float * embed, const float * hidden,
                         int32_t & out_best,
                         std::vector<float> & out_hidden,
                         std::vector<float> * out_logits_opt = nullptr,
                         int top_k = 0,
                         std::vector<int32_t> * out_top_ids = nullptr,
                         std::vector<float> * out_top_vals = nullptr);

// Chained greedy MTP draft: executes `k` sequential draft steps inside a
// single direct GPU graph using `w.tok_embd_gpu`, eliminating host syncs and
// CPU embedding round-trips between steps 0..k-1.
bool nemochonk_mtp_draft_chain(ggml_backend_t target_backend,
                               ggml_backend_t expert_backend,
                               const NemoChonkWeights & w,
                               NemochonkCache & cache,
                               int pos, int k,
                               const float * embed, const float * hidden,
                               int32_t * out_tokens);

}  // namespace luce::common

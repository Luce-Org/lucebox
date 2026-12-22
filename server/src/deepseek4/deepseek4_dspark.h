// DeepSeek-V4-Flash "DSpark" speculative-decode drafter.
//
// The DSpark drafter is a small (n_layer≈3) DeepSeek-V4 block stack stored under
// the checkpoint's mtp.* namespace and converted to a GGUF with arch
// "deepseek4-dflash-draft" (V4 Flash) or "deepseek41-dflash-draft" (V4.1
// Flash, see scripts/convert_ds4_dspark_draft_to_gguf.py). The V4.1 block
// follows the target's V4.1 rules (staggered hyper-connection pre-mix, no
// per-head query norm, no output_hc_* head collapse) and captures the
// residual entering target layers 37-39.
//
// Reference forward: deepseek-ai/DeepSeek-V4-Flash-DSpark inference/model.py
// (DSparkBlock / DSparkAttention / DSparkMarkovHead / DSparkConfidenceHead,
//  Transformer.forward_spec). Key facts encoded here:
//   - The target captures h.mean(dim=2) (mean over the hc_mult HC copies) after
//     each of dspark_target_layer_ids (=[40,41,42]) -> main_hidden [.., 3*n_embd].
//   - forward_embed (stage 0): main_x = main_norm(main_proj(main_hidden)); the
//     noise block = embed([seed]+[MASK]*(block_size-1)), HC-expanded.
//   - DSparkAttention: compress_ratio==0 (no compressor/indexer). Each layer
//     projects the shared main_x -> main_kv via its own wkv, and the block's
//     block_size query positions attend BIDIRECTIONALLY over
//     [sliding-window main-context KV] ++ [block KV].
//   - forward_head (last stage): hc_head collapse -> out_norm -> tied target
//     lm_head -> per-position Markov correction + confidence gate.
//
// The drafter's token embedding and lm_head are TIED to the target, so the
// drafter GGUF carries neither token_embd nor output; embedding + projection
// go through the DeepSeek4DFlashTarget adapter.

#pragma once

#include "deepseek4_internal.h"
#include "deepseek4_spec_sampling.h"
#include "thinking_budget.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace luce::cluster {
struct Ds4ClusterHooks;  // cluster/cluster_decision_hooks.h
}

namespace luce::common {

// The drafter weights. `core` reuses DeepSeek4Weights for the n_layer decoder
// blocks + per-layer tensors + metadata + out_norm + output_hc_* tail; its
// tok_embd/output stay null (tied to target). The DSpark-specific tensors below
// live in the same ggml context / backend buffer as `core`.
struct DSparkDrafter {
    DeepSeek4Weights core;

    // Optional target-backend mirrors of the small Markov/confidence heads.
    // The decoder blocks may live on a separate draft GPU while these heads
    // stay beside the target's tied lm_head.
    ggml_context * head_ctx = nullptr;
    ggml_backend_buffer_t head_buf = nullptr;

    // Captured-feature fusion (stage 0 only in the checkpoint, but stored global).
    ggml_tensor * main_proj    = nullptr;  // dflash.fc.weight            [n_tgt*n_embd, n_embd]
    ggml_tensor * main_norm    = nullptr;  // dflash.hidden_norm.weight   [n_embd]

    // DSpark heads (last stage).
    ggml_tensor * markov_w1    = nullptr;  // dflash.dspark.markov.w1        [markov_rank, vocab]
    ggml_tensor * markov_w2    = nullptr;  // dflash.dspark.markov.w2        [markov_rank, vocab]
    ggml_tensor * confidence_w = nullptr;  // dflash.dspark.confidence.weight [confidence_dim, 1]
    ggml_tensor * confidence_b = nullptr;  // dflash.dspark.confidence.bias   [1]

    int block_size      = 5;
    int n_target_layers = 3;
    int markov_rank     = 256;
    int vocab_size      = 129280;
    int confidence_dim  = 0;
    int mask_token_id   = 128799;
    bool dspark_enabled  = false;
    bool head_hc_enabled = false;
    // Attend with the DS4 D=512 flash kernel instead of BLAS products (HIP).
    // It is faster, and a drafter on a second GPU needs it: rocBLAS looks
    // its Tensile kernels up by name across devices, so a GEMM on a second
    // architecture makes the target GPU's next GEMM of that name fail.
    bool flash_attention = false;
    std::vector<int> capture_layer_ids;  // [40,41,42]

    // Cluster split (LUCE_CLUSTER_DRAFT_SPLIT=1, two ranks): this rank drafts
    // with its half of the heads and holds routed experts [expert_first,
    // expert_first + expert_local); the partial sums meet in two in-graph
    // all-reduces a layer. split_size 1 = the whole drafter on one rank.
    int split_rank = 0;
    int split_size = 1;
    int expert_first = 0;
    int expert_local = 0;
    void * cluster_rt = nullptr;   // the target's Ds4ClusterRuntime, set after load
};

// A cluster rank's share of the drafter at load: routed experts
// [rank, rank + 1) * n_expert / size of every expert tensor.
struct DSparkLoadSplit {
    int rank = 0;
    int size = 1;
};

// Load a "deepseek4-dflash-draft" GGUF into `out`. Returns false on error;
// deepseek4_dspark_last_error() has the message.
bool load_deepseek4_dspark_drafter(const std::string & path,
                                   ggml_backend_t backend,
                                   DSparkDrafter & out,
                                   const DSparkLoadSplit * split = nullptr);

// Copy only the DSpark Markov/confidence heads to `backend` and repoint the
// drafter fields. Decoder-block tensors remain on `core.backend`.
bool clone_deepseek4_dspark_heads(DSparkDrafter & d,
                                  ggml_backend_t backend);

void free_deepseek4_dspark_drafter(DSparkDrafter & d);

// Drop thread-local graph/allocation state that retains drafter tensor and
// backend references. Called before releasing the drafter weights.
void reset_deepseek4_dspark_runtime_cache();

const char * deepseek4_dspark_last_error();

// One drafter forward. Produces block_size normed hidden states (the input to
// the tied lm_head + Markov head), conditioned on a window of captured target
// features. When requested, also returns the HC-collapsed state before the
// output RMSNorm, which is the trained input to the DSpark confidence head.
// All host-side f32 for a simple v1 (GPU feature-ring plumbing can come later).
//
//   noise_embed     : [n_embd * block_size] embeds of [seed]+[MASK]*(block_size-1);
//                     its first block element is the committed seed embedding
//   ctx_features    : [n_target_layers*n_embd * ctx_len] captured features,
//                     ordered oldest..newest, absolute positions
//                     [committed-ctx_len .. committed-1]
//   ctx_len         : number of context feature columns (<= n_swa)
//   committed       : absolute position of the seed (block position 0)
//   out_hidden      : filled with [n_embd * block_size] = out_norm(hc_head(block))
//   confidence_hidden: optional [n_embd * block_size] = hc_head(block), before
//                      out_norm; never use it for the tied lm_head
//
// Defined in deepseek4_graph.cpp (needs the static DS4 sub-builders).
bool deepseek4_dspark_draft_forward(ggml_backend_t backend,
                                    const DSparkDrafter & d,
                                    const float * noise_embed,
                                    const float * ctx_features,
                                    int ctx_len,
                                    int committed,
                                    std::vector<float> & out_hidden,
                                    std::vector<float> * confidence_hidden = nullptr);

// Submit the same cached drafter graph without synchronizing the backend.
// The caller must use a backend/stream that is independent from target
// verification and call deepseek4_dspark_draft_wait() before reusing inputs.
bool deepseek4_dspark_draft_forward_async(ggml_backend_t backend,
                                          const DSparkDrafter & d,
                                          const float * noise_embed,
                                          const float * ctx_features,
                                          int ctx_len,
                                          int committed);
// Submit with the feature/context tensors retained from the preceding forward.
// Only the noise block and block positions are updated.  This is valid only
// when the same drafter graph and ctx_len are already warm on this backend.
// It is intended for an exact-verifier draft-ahead branch whose context may be
// one speculative step stale; stale draft inputs can affect acceptance, never
// target correctness.
bool deepseek4_dspark_draft_forward_async_reuse_context(
                                          ggml_backend_t backend,
                                          const DSparkDrafter & d,
                                          const float * noise_embed,
                                          int ctx_len,
                                          int committed);
// Copy the output of a completed async drafter forward. The caller must wait
// for the drafter backend before calling this function.
bool deepseek4_dspark_draft_read_async_output(
                                          ggml_backend_t backend,
                                          std::vector<float> & out_hidden,
                                          std::vector<float> * confidence_hidden = nullptr);
void deepseek4_dspark_draft_wait(ggml_backend_t backend);

// Batched target verify forward WITH feature capture (defined in
// deepseek4_graph.cpp so it can reuse the target sub-builders). Runs the DS4
// target over `n_tokens` embeddings at absolute position `kv_start` in one
// forward and returns:
//   argmax_out  : per-position argmax token id (size n_tokens)
//   logits_out  : if non-null, full [n_tokens * n_vocab] f32 logits
//   capture_out : [n_target_layers*n_embd * n_tokens] f32, per-position mean
//                 over the hc_mult HC copies after each capture layer
//                 (concatenated in capture_layer_ids order) — the drafter's
//                 main_hidden feed.
//   boundary_checkpoint_out: optional device-resident first-flush state for a
//                 q5 batch that crosses two ratio-4 boundaries.
// Advances/updates the target cache exactly like a decode of these tokens.
bool deepseek4_dspark_verify_forward(ggml_backend_t backend,
                                     int device,
                                     const DeepSeek4Weights & w,
                                     DeepSeek4Cache & cache,
                                     const std::vector<int> & capture_layer_ids,
                                     const float * embed,
                                     const int32_t * token_ids,
                                     int n_tokens,
                                     int kv_start,
                                     std::vector<int32_t> & argmax_out,
                                     std::vector<float> * logits_out,
                                     std::vector<float> & capture_out,
                                     DeepSeek4StepTelemetry * telemetry = nullptr,
                                     bool allow_graph_reuse = false,
                                     MoeHybridStorage * moe_hybrid = nullptr,
                                     MoeExpertComputeRuntime * expert_runtime = nullptr,
                                     MoeHybridRoutingStats * routing_stats = nullptr,
                                     DeepSeek4SpecBoundaryCheckpoint *
                                         boundary_checkpoint_out = nullptr,
                                     Ds4VerifyWindowRows * window_rows = nullptr);

// V4.1 Dynamic Verified Tree (DDTree) target verify forward: verifies a
// DFS-ordered ancestor-closed tree of `n_tokens` nodes at `kv_start` in one
// fused graph without mutating committed raw_kv, ratio-2 window state,
// cur_pos, n_comp, or engram_tokens. Caller commits the winning path via
// deepseek4_spec_commit_tree().
bool deepseek4_dspark_verify_tree_forward(ggml_backend_t backend,
                                          int device,
                                          const DeepSeek4Weights & w,
                                          DeepSeek4Cache & cache,
                                          const std::vector<int> & capture_layer_ids,
                                          const float * embed,
                                          const int32_t * token_ids,
                                          int n_tokens,
                                          int kv_start,
                                          Ds4VerifyTree & tree,
                                          std::vector<int32_t> & argmax_out,
                                          std::vector<float> * logits_out,
                                          std::vector<float> & capture_out,
                                          DeepSeek4StepTelemetry * telemetry = nullptr,
                                          bool allow_graph_reuse = true,
                                          MoeHybridStorage * moe_hybrid = nullptr,
                                          MoeExpertComputeRuntime * expert_runtime = nullptr,
                                          MoeHybridRoutingStats * routing_stats = nullptr);

// Validates a V4.1 DDTree commit (Phase 1 only, zero side effects): verifies
// starting cursor (kv_start == cache.cur_pos), overflow-safe logical context
// capacity (cache.max_ctx), strict root-to-node chain, compressed/index
// counters, and every source/destination tensor bound.
bool deepseek4_spec_validate_tree_commit(ggml_backend_t backend,
                                         const DeepSeek4Weights & w,
                                         const DeepSeek4Cache & cache,
                                         const Ds4VerifyTree & tree,
                                         int kv_start,
                                         const std::vector<int> & accepted_nodes,
                                         const std::vector<int32_t> & accepted_tokens);

// Compacts the winning root-to-node path `accepted_nodes` (accepted_nodes[0] == 0)
// of a verified V4.1 DDTree into `cache` in one race-free batched device copy,
// advancing cur_pos, n_comp, n_index_comp, ratio-2 window state, and engram_tokens.
bool deepseek4_spec_commit_tree(ggml_backend_t backend,
                                const DeepSeek4Weights & w,
                                DeepSeek4Cache & cache,
                                const Ds4VerifyTree & tree,
                                int kv_start,
                                const std::vector<int> & accepted_nodes,
                                const std::vector<int32_t> & accepted_tokens);

// Minimal speculative-decode rollback state. Rejected positions must restore
// the physical SWA rows they overwrote after the ring wraps; otherwise a later
// causal verify reads rejected-token KV as if it were older committed history.
// This remains much smaller than a full target-cache snapshot because the
// verifier width is bounded by DS4_TOKENWISE_VERIFY_MAX_TOKENS (q <= 8). Compressor
// staging holds both ratio-4 windows and the touched ratio-128 ring rows.
struct DeepSeek4SpecRollback {
    int raw_pos = 0;
    int raw_count = 0;
    struct PinnedSpan {
        std::size_t offset = 0;
        std::size_t size = 0;
    };
    struct Layer {
        std::vector<uint8_t> attn_kv, attn_sc, idx_kv, idx_sc;
        std::size_t raw_row_bytes = 0;
        std::vector<uint8_t> raw_rows;
        PinnedSpan pinned_attn_kv, pinned_attn_sc, pinned_idx_kv, pinned_idx_sc;
        PinnedSpan pinned_raw_rows;
    };
    std::vector<Layer> layers;
    std::vector<uint8_t> hc_state;
    PinnedSpan pinned_hc;
    ggml_backend_buffer_t pinned_buf = nullptr;
    uint8_t * pinned_base = nullptr;
    // Device-resident staging with the same span layout as pinned_buf: save
    // and apply become one batched device copy each instead of one blit per
    // row. LUCE_DS4_DEVICE_ROLLBACK=0 keeps the pinned-host staging.
    ggml_backend_buffer_t device_buf = nullptr;
    uint8_t * device_base = nullptr;
    ggml_backend_t device_backend = nullptr;  // owner of device_buf
    std::size_t device_bytes = 0;             // layout device_buf was sized for
    ggml_backend_t async_backend = nullptr;
    bool uses_pinned_copy = false;
    bool uses_device_copy = false;

    DeepSeek4SpecRollback() = default;
    ~DeepSeek4SpecRollback();
    DeepSeek4SpecRollback(const DeepSeek4SpecRollback &) = delete;
    DeepSeek4SpecRollback & operator=(const DeepSeek4SpecRollback &) = delete;
};

// Supplying backend selects stream-ordered copies; pinned_copy requests the
// same pinned-host staging used by the speculative loop. The saved copy mode
// is also used by apply. Backend must outlive rollback. For q>4 rejection,
// restore to raw_pos and replay the accepted prefix.
void deepseek4_spec_rollback_save(const DeepSeek4Cache & cache,
                                  DeepSeek4SpecRollback & rollback,
                                  int raw_pos,
                                  int raw_count,
                                  ggml_backend_t backend = nullptr,
                                  bool pinned_copy = false);

void deepseek4_spec_rollback_apply(const DeepSeek4SpecRollback & rollback,
                                   const DeepSeek4Weights & weights,
                                   DeepSeek4Cache & cache,
                                   int commit_pos,
                                   bool restore_prev);

// The rolling compressor that speculative rollback tracks pools every
// DS4_SPEC_ROLLING_RATIO positions, flushing after positions 3, 7, 11, ...
// (its [comp_width, 8] state in spec_rollback_save is two such windows).
inline constexpr int DS4_SPEC_ROLLING_RATIO = 4;

// First ratio-4 boundary position at or after base_pos (p % 4 == 3).
// base_pos must be non-negative; the ratio is a power of two.
inline int deepseek4_first_ratio4_boundary(int base_pos) {
    return base_pos + (DS4_SPEC_ROLLING_RATIO - 1 -
                       (base_pos & (DS4_SPEC_ROLLING_RATIO - 1)));
}

// A ratio-4 rolling state is [width, 8]: rows 0..3 hold the previous
// completed window, rows 4..7 the current window indexed by position % 4.
// When a verify crosses one ratio-4 boundary, the graph rotates the completed
// window (seed row included) into rows 0..3 before the post-boundary tail
// writes rows 4.. again; with five tokens the fifth token's slot is the seed's.
// If that flush must be undone on a rejection, the seed's current-window row
// is recovered from the rotated copy: copy row (pos % 4) to row 4 + (pos % 4).
// Must run before the previous half is restored from the pre-verify snapshot.
// Returns false when the tensor is not a ratio-4 rolling state.
bool deepseek4_spec_restore_seed_row(ggml_backend_t backend, ggml_tensor * state,
                                     int seed_pos);

// A rejected speculative batch only needs target replay when it touched more
// than one ratio-4 boundary: with one boundary the compact rollback can
// either retain the committed flush or restore the pre-verify half directly.
inline bool deepseek4_verify_crosses_multiple_ratio4_boundaries(
        int base_pos, int n_tokens) {
    if (base_pos < 0 || n_tokens <= 0) return false;
    const int last_pos = base_pos + n_tokens - 1;
    return deepseek4_first_ratio4_boundary(base_pos) +
               DS4_SPEC_ROLLING_RATIO <= last_pos;
}

// Run DSpark speculative decode: draft block_size candidates with `drafter`,
// verify against the DS4 target in one batched forward, accept the matching
// prefix, and loop. Returns generated tokens through out_tokens and on_token.
// accept_rate_out (optional) gets mean accepted / block. The shared budget
// already accounts for last_tok, the emitted seed, and advances only for new
// output tokens. Its configuration must outlive this call.
bool run_deepseek4_dspark_spec_decode(
        ggml_backend_t backend,
        int device,
        const DeepSeek4Weights & target_w,
        DeepSeek4Cache & target_cache,
        const DSparkDrafter & drafter,
        int committed,
        int last_tok,
        int n_gen,
        ThinkingBudget & budget,
        const float * prompt_feature_window,  // [n_target_layers*n_embd * win_len] captured during prefill
        int win_len,
        std::vector<int32_t> & out_tokens,
        float * accept_rate_out,
        // Called for each emitted token; false stops after that token.
        const std::function<bool(int32_t)> & on_token = {},
        MoeHybridStorage * moe_hybrid = nullptr,
        MoeExpertComputeRuntime * expert_runtime = nullptr,
        MoeHybridRoutingStats * routing_stats = nullptr,
        // Non-null for requests that sample (temp > 0 or penalties): drafts
        // stay greedy and are kept with the target's probability
        // (deepseek4_spec_sampling.h), so tokens follow the request's sampler.
        DSparkSpecSampling * sampling = nullptr,
        // Polled before applying the budget or emitting another token.
        const std::function<bool()> & is_cancelled = {},
        // Cluster lockstep hooks: head/worker
        // hooks broadcast/receive DraftMsg and AcceptMsg; nullptr = one box.
        luce::cluster::Ds4ClusterHooks * cluster_hooks = nullptr);

}  // namespace luce::common

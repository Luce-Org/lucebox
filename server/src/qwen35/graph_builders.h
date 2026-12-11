// Graph-building functions for the qwen35 target forward passes.
//
// These create ggml compute graphs for one step (prefill chunk, chain-mode
// verify, tree-mode verify, or LM-head projection). Each function
// allocates tensor descriptors, wires the graph via build_qwen35_graph,
// and reserves the gallocr buffer.
//
// The generic DFlash draft-step graph builder lives in
// common/dflash/dflash_draft_graph.h.
//
// The `kq_stride_pad` parameter replaces the old file-scope g_kq_stride_pad
// global — callers pass it explicitly (default KQ_MASK_PAD, or 256 when TBQ
// KV is active).

#pragma once

#include "step_graph.h"
#include "attn_masks.h"       // align_up, KQ_MASK_PAD
#include "internal.h"         // TargetWeights, TargetCache
#include "delta_net_specla.h"

#include <cstdint>
#include <functional>

#include "ggml.h"
#include "ggml-backend.h"

namespace luce::common {

namespace detail {

// Qwen's recurrent graph duplicates one small subgraph per ragged sequence.
// Return a graph capacity that covers every supported concurrent bucket while
// keeping the legacy allocation for the common <= 8-sequence case.
bool target_graph_capacity_for_parallel_segments(
    int n_parallel_segments,
    size_t & capacity);

// Checked fixed-chain shape/capacity contract. DFlash2 uses widths 2..16, and
// concurrent serving supports at most 64 slots.
bool target_paged_tree_graph_capacity(
    int tree_width,
    int n_tree_seqs,
    size_t & capacity);

// Model-free validation shared by the packed-tree builder and its shape
// tests. paged_max_kv_len is a logical launch bound and may exceed the
// bounded physical K/V pool; only the per-slot scratch slabs must fit in the
// physical tensor rows.
bool validate_target_paged_tree_layout(
    const TargetCache & cache,
    int tree_width,
    int n_tree_seqs,
    int paged_max_kv_len,
    int tree_scratch_base,
    int tree_scratch_stride);

// `active_slot_ids` is a topology marker in mapped-tree graphs. It may be
// optimized out by gallocr because the actual recurrent and attention row
// mappings are carried by state_slot_ids and paged_query_seq_ids. Every other
// tensor listed here is read by a graph node and must have backend storage
// before the engine uploads metadata.
inline bool target_paged_tree_uploads_ready(const StepGraph & sg) {
    const auto allocated = [](const ggml_tensor * tensor) {
        return tensor && tensor->buffer;
    };
    return sg.active_slot_ids &&
           allocated(sg.inp_embed) && allocated(sg.positions) &&
           allocated(sg.parent_ids) && allocated(sg.tree_sizes) &&
           allocated(sg.state_slot_ids) &&
           allocated(sg.paged_query_seq_ids) &&
           (!sg.paged_query_positions ||
            allocated(sg.paged_query_positions)) &&
           allocated(sg.kv_write_rows);
}

inline bool target_paged_tree_active_slots_need_upload(
        const StepGraph & sg) {
    return sg.active_slot_ids && sg.active_slot_ids->buffer;
}

}  // namespace detail

// Layer-segmented prefill: process one target layer for chunk_start..chunk_start+n_tokens.
bool build_layer_step(
    StepGraph & sg,
    const TargetWeights & w,
    TargetCache & cache,
    ggml_backend_t backend,
    int layer_idx,
    ggml_tensor * act_in,
    ggml_tensor * act_out,
    int chunk_start,
    int n_tokens,
    int kv_start,
    bool with_mask,
    bool capture,
    int fa_window = 0,
    int kq_stride_pad = KQ_MASK_PAD,
    bool kvflash = false,
    bool tree_mode = false);

// `kvflash`: pooled mode — KV rows go through a set_rows input
// (sg.kv_write_rows, [n_tokens, n_head_kv] ne0-major slots) and the mask
// (forced on) is sized to the PHYSICAL tensor capacity so the caller can
// fill it in slot space. Caller allocates slots and fills rows + mask.
bool build_layer_prefn_step(
    StepGraph & sg,
    const TargetWeights & w,
    TargetCache & cache,
    ggml_backend_t backend,
    int layer_idx,
    int kv_start,
    int n_tokens,
    bool with_mask,
    int fa_window = 0,
    int kq_stride_pad = KQ_MASK_PAD,
    bool kvflash = false);

// Full layer graph for hybrid decode: pre-FFN + MoE FFN + shared + residual in one compute.
// Output: sg.hidden_input = layer_output, sg.moe_selected = router selections.
bool build_hybrid_full_layer_step(
    StepGraph & sg,
    const TargetWeights & w,
    TargetCache & cache,
    ggml_backend_t backend,
    int layer_idx,
    int kv_start,
    int n_tokens,
    bool with_mask,
    int fa_window = 0,
    int kq_stride_pad = KQ_MASK_PAD);

bool qwen35_supports_maskless_causal(
    ggml_backend_t backend,
    const TargetWeights & w,
    const TargetCache & cache,
    int fa_window,
    bool kvf_paged,
    bool paged_attention,
    bool ddtree_mode);

QwenGraphOutputs build_qwen35_graph_causal(
    ggml_context *          ctx,
    ggml_cgraph *           gf,
    const TargetWeights &   w,
    TargetCache &           cache,
    const QwenGraphInputs & in,
    ggml_tensor *           causal_kv_start,
    int                     causal_win_len_padded);

// Full target forward: chain mode (all layers, logits + argmax output).
//
// `kvflash_mask`: kvflash pooled mode — keep the set_rows KV write active
// even though a mask is requested (the mask carries pool-slot validity and
// must be re-uploaded by the caller before every compute). Used by both
// single-token decode and multi-token spec verify; requires fa_window == 0.
//
// Concurrent-slot serving (multi-slot paged caches):
//   `n_seqs` — compact decode graph-bucket width; the token axis is the
//     sequence axis and n_tokens must equal n_seqs.
//   `compact_slots` — explicit compact-row to physical-slot mapping. Required
//     for concurrent and fused decode, including width-one buckets. n_seqs is
//     in [1, 64] and may be wider than cache.n_seq_slots; active_slot_ids uses
//     -1 for padding rows. Without it, paged attention is classic one-token,
//     one-sequence decode only.
//   `seq_slot` — the prefilling slot: its own recurrent-state slab carries
//     the prompt's chunk-to-chunk state (reset at admission), and its
//     block-table column resolves the chunk's paged K/V reads.
//   `paged_max_kv_len` — batched decode: max kv_seq_len over live slots
//     INCLUDING the prefilling slot's rows written this step (kernel launch
//     bound).
//   `n_prefill_tokens` — concurrent prefill: the leading n_prefill_tokens
//     rows are prompt chunks, reading the pool through the ragged paged
//     path (per-row seq ids and inclusive causal positions — no mask;
//     kv_write_rows covers the WHOLE batch). `prefill_segments` (required
//     when n_prefill_tokens > 0) describes the per-prompt split: dense,
//     in order, totalling n_prefill_tokens; the array must stay alive
//     through the call. Fused steps append n_seqs compact decode rows
//     (n_tokens == n_prefill_tokens + n_seqs, requires compact_slots); a
//     prefill-only step has n_tokens == n_prefill_tokens, n_seqs == 1 and
//     no compact map. Requires paged_attention.
//   `n_logits_rows` — allocate an i32 gather of this many final-norm rows
//     for the LM head (sg.logits_row_indices, uploaded by the caller);
//     overrides logits_tail_rows. Multi-prompt steps need it because
//     committing rows are scattered. 0 keeps the tail-view behavior.
//   `logits_tail_rows` — logits/argmax only for the last n rows (0 = all).
//   `top_n` — also keep each row's top_n candidates (sg.top_ids, sg.top_vals)
//     for a sampled verify under a top_k; 0 = none.
// When `capture && paged_attention`, sg.target_feat_rows is an I32 graph
// input mapping every token to its slot-local feature-ring destination. This
// keeps accepted-path replay graph-stable and leaves legacy offset capture
// unchanged for callers that do not use paged serving.
// `keep_base_ssm_state` (KEEP_BASE, set only by
// Qwen35DFlashTarget::verify_batch): a single-sequence chain capture verify
// omits the DeltaNet final-state write; requires capture_delta_intermediate.
// `single_replay_slot_ids` (SINGLE_REPLAY, same
// caller; needs keep_base_ssm_state): an I32 [1] tensor holding 0. Each
// DeltaNet op becomes a mapped verify over it that writes neither
// intermediates nor a final state and records the replay log into
// sg.delta_captures[i].replay_log (ssm_intermediate_states stays null).
bool build_target_step(
    StepGraph & sg,
    const TargetWeights & w,
    TargetCache & cache,
    ggml_backend_t backend,
    int kv_start,
    int n_tokens,
    bool with_mask,
    bool capture,
    bool capture_delta_intermediate = false,
    int fa_window = 0,
    int logits_tail_rows = 0,
    int kq_stride_pad = KQ_MASK_PAD,
    bool capture_moe_router = false,
    bool kvflash_mask = false,
    bool capture_qk = false,
    bool paged_attention = false,
    int n_seqs = 1,
    int seq_slot = 0,
    int paged_max_kv_len = 0,
    int n_prefill_tokens = 0,
    const QwenPrefillSegment * prefill_segments = nullptr,
    int n_prefill_segments = 0,
    int n_logits_rows = 0,
    bool compact_slots = false,
    int top_n = 0,
    bool keep_base_ssm_state = false,
    ggml_tensor * single_replay_slot_ids = nullptr,
    bool capture_q_all = false,
    int capture_q_all_start = -1,
    int capture_q_all_count = 0,
    bool maskless_causal = false);

// Full target forward: DDTree tree-verify mode.
bool build_target_step_tree(
    StepGraph & sg,
    const TargetWeights & w,
    TargetCache & cache,
    ggml_backend_t backend,
    int kv_start,
    int n_tokens,
    int fa_window = 0,
    int kq_stride_pad = KQ_MASK_PAD,
    const SpecLAHLDSchedule * specla_hld = nullptr);

// Packed fixed-chain verify over a paged multi-slot cache. Tokens are
// flattened after an optional compact one-token AR prefix as
// [mapped_ar_seqs + tree_width*n_tree_seqs]. n_tree_seqs is a stable graph-
// bucket width; inactive trees use tree_size=0 and dead/safe row mappings. In
// particular, state_slot_ids padding must map to a valid harmless slot
// (normally 0), while active/paged sequence IDs may use -1. Speculative K/V is
// written into per-slot scratch slabs; recurrent transitions and target
// features are exposed for post-verification promotion.
bool build_target_step_paged_tree(
    StepGraph & sg,
    const TargetWeights & w,
    TargetCache & cache,
    ggml_backend_t backend,
    int tree_width,
    int n_tree_seqs,
    int paged_max_kv_len,
    int tree_scratch_base,
    int tree_scratch_stride,
    int kq_stride_pad = KQ_MASK_PAD,
    int mapped_ar_seqs = 0,
    int top_n = 0);

// One AR decode step: run `build` (a build_target_step call for one token),
// then upload the token's embedding (`n_embd` floats) into sg.inp_embed and
// its M-RoPE positions {rope_pos, rope_pos, rope_pos, 0} into sg.positions.
// Every build_* frees sg and creates fresh input tensors, so the uploads must
// follow the build to land in the graph that will compute.
bool build_ar_step_with_inputs(
    StepGraph & sg,
    const std::function<bool()> & build,
    const float * embed,
    int n_embd,
    int32_t rope_pos);

// LM-head projection: project draft hidden states through the target output matrix.
bool build_lm_head_projection_step(
    StepGraph & sg,
    const TargetWeights & w,
    ggml_backend_t backend,
    int n_tokens);

}  // namespace luce::common

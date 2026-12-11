#include "graph_builders.h"

#include "delta_net_specla.h"
#include "prefill_helpers.h"

#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <cstdlib>
#include <memory>
#include <vector>

namespace luce::common {

static bool qwen35_no_kvpad() {
    static const bool no_kvpad = (std::getenv("LUCE_QWEN35_NO_KVPAD") != nullptr);
    return no_kvpad;
}

bool detail::target_graph_capacity_for_parallel_segments(
        int n_parallel_segments,
        size_t & capacity) {
    static constexpr int k_max_parallel_segments = 64;
    static constexpr size_t k_base_capacity = 16384;
    static constexpr int k_segments_per_capacity = 8;
    static constexpr size_t k_max_capacity =
        k_base_capacity *
        (k_max_parallel_segments / k_segments_per_capacity);

    if (n_parallel_segments < 0 ||
        n_parallel_segments > k_max_parallel_segments) {
        return false;
    }
    const int64_t scale = std::max<int64_t>(
        1, ((int64_t)n_parallel_segments +
            k_segments_per_capacity - 1) /
               k_segments_per_capacity);
    if ((uint64_t)scale >
        std::numeric_limits<size_t>::max() / k_base_capacity) {
        return false;
    }
    const size_t computed = k_base_capacity * (size_t)scale;
    if (computed > k_max_capacity) return false;
    capacity = computed;
    return true;
}

bool detail::target_paged_tree_graph_capacity(
        int tree_width,
        int n_tree_seqs,
        size_t & capacity) {
    static constexpr int tree_buckets[] = {
        1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64,
    };
    if (tree_width < 2 || tree_width > 16 ||
        std::find(std::begin(tree_buckets), std::end(tree_buckets),
                  n_tree_seqs) == std::end(tree_buckets) ||
        (int64_t)tree_width * n_tree_seqs > INT32_MAX) {
        return false;
    }
    return target_graph_capacity_for_parallel_segments(
        n_tree_seqs, capacity);
}

bool detail::validate_target_paged_tree_layout(
    const TargetCache & cache,
    int tree_width,
    int n_tree_seqs,
    int paged_max_kv_len,
    int tree_scratch_base,
    int tree_scratch_stride) {
    size_t graph_capacity = 0;
    if (!target_paged_tree_graph_capacity(
            tree_width, n_tree_seqs, graph_capacity) ||
        cache.n_seq_slots <= 1 || !cache.paged_block_table ||
        !cache.paged_kv_seq_lens || paged_max_kv_len < 1 ||
        tree_scratch_base <= 0 ||
        tree_scratch_base % PAGED_BLOCK_SIZE != 0 ||
        tree_scratch_stride < tree_width) {
        return false;
    }

    int physical_kv_rows = 0;
    for (ggml_tensor * tensor : cache.attn_k) {
        if (tensor) {
            physical_kv_rows = (int)tensor->ne[1];
            break;
        }
    }
    if (physical_kv_rows < 1) return false;

    const int64_t scratch_end =
        (int64_t)tree_scratch_base +
        (int64_t)(cache.n_seq_slots - 1) * tree_scratch_stride +
        tree_width;
    return scratch_end <= physical_kv_rows;
}

// ── build_layer_step ────────────────────────────────────────────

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
    int fa_window,
    int kq_stride_pad,
    bool kvflash,
    bool tree_mode) {
    if (kvflash) with_mask = true;
    if (sg.graph_backend && sg.graph_backend != backend) {
        step_graph_invalidate(sg, sg.graph_backend);
    }
    step_graph_free(sg);
    sg.graph_backend = backend;

    const bool is_attn = (((layer_idx + 1) % w.full_attention_interval) == 0);

    ggml_init_params ip{};
    ip.mem_size   = 512 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    sg.ctx = ggml_init(ip);
    if (!sg.ctx) return false;

    const int hidden = w.n_embd;

    sg.inp_embed = ggml_view_2d(sg.ctx, act_in,
        hidden, n_tokens,
        act_in->nb[1], (size_t)chunk_start * act_in->nb[1]);
    ggml_set_name(sg.inp_embed, "inp_embed");
    ggml_set_input(sg.inp_embed);

    if (is_attn) {
        sg.positions = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, 4 * n_tokens);
        ggml_set_name(sg.positions, "positions");
        ggml_set_input(sg.positions);

        if (with_mask) {
            int phys_ctx = cache.max_ctx;
            if (kvflash) {
                for (ggml_tensor * t : cache.attn_k) {
                    if (t) { phys_ctx = std::min(phys_ctx, (int)t->ne[1]); break; }
                }
            }
            // Size from the fixed physical capacity so gallocr doesn't grow
            // as kv_start advances. Under kvflash this is the resident pool.
            const int max_win_len = phys_ctx + n_tokens;
            const int kv_pad = align_up(max_win_len, kq_stride_pad);
            const int q_pad  = align_up(n_tokens, KQ_MASK_PAD);
            sg.attn_mask = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_F16, kv_pad, q_pad);
            ggml_set_name(sg.attn_mask, "attn_mask");
            ggml_set_input(sg.attn_mask);
        }
        if (kvflash) {
            sg.kv_write_rows = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_I64,
                                                  n_tokens, w.n_head_kv);
            ggml_set_name(sg.kv_write_rows, "kv_write_rows");
            ggml_set_input(sg.kv_write_rows);
        }
    }

    if (tree_mode && !is_attn) {
        sg.parent_ids = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(sg.parent_ids, "parent_ids");
        ggml_set_input(sg.parent_ids);
    }

    // 32k nodes: the chunked delta-net graph (CS = 32) reaches ~17k nodes at
    // a 512-token ubatch, and these per-layer builders construct the same
    // blocks for layer-split / tensor-parallel placements.
    sg.gf = ggml_new_graph_custom(sg.ctx, 32768, false);

    ggml_tensor * layer_out = build_qwen35_layer(
        sg.ctx, sg.gf, w, cache, layer_idx,
        sg.inp_embed, sg.positions, sg.attn_mask,
        kv_start, n_tokens, capture, fa_window,
        /*q_tail_capture=*/nullptr, /*q_tail_start=*/0,
        sg.kv_write_rows, sg.parent_ids);
    if (!layer_out) return false;

    ggml_tensor * out_view = ggml_view_2d(sg.ctx, act_out,
        hidden, n_tokens,
        act_out->nb[1], (size_t)chunk_start * act_out->nb[1]);
    ggml_build_forward_expand(sg.gf, ggml_cpy(sg.ctx, layer_out, out_view));

    if (!sg.alloc) {
        sg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    }
    return ggml_gallocr_alloc_graph(sg.alloc, sg.gf);
}

bool build_layer_prefn_step(
    StepGraph & sg,
    const TargetWeights & w,
    TargetCache & cache,
    ggml_backend_t backend,
    int layer_idx,
    int kv_start,
    int n_tokens,
    bool with_mask,
    int fa_window,
    int kq_stride_pad,
    bool kvflash) {
    if (kvflash) with_mask = true;   // slot-space masking is mandatory on the pool
    if (sg.graph_backend && sg.graph_backend != backend) {
        step_graph_invalidate(sg, sg.graph_backend);
    }
    step_graph_free(sg);
    sg.graph_backend = backend;

    ggml_init_params ip{};
    ip.mem_size   = 512 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    sg.ctx = ggml_init(ip);
    if (!sg.ctx) return false;

    const int hidden = w.n_embd;
    sg.inp_embed = ggml_new_tensor_3d(sg.ctx, GGML_TYPE_F32, hidden, n_tokens, 1);
    ggml_set_name(sg.inp_embed, "inp_embed");
    ggml_set_input(sg.inp_embed);

    const bool is_attn = (((layer_idx + 1) % w.full_attention_interval) == 0);
    if (is_attn) {
        sg.positions = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, 4 * n_tokens);
        ggml_set_name(sg.positions, "positions");
        ggml_set_input(sg.positions);
        if (with_mask) {
            // Mask width follows the PHYSICAL tensor capacity (pool-sized
            // under kvflash) so it agrees with the FA span clamp inside
            // build_full_attn_block.
            int phys_ctx = cache.max_ctx;
            for (ggml_tensor * t : cache.attn_k) {
                if (t) { phys_ctx = std::min(phys_ctx, (int)t->ne[1]); break; }
            }
            const int max_win_len = phys_ctx + n_tokens;
            const int kv_pad = align_up(max_win_len, kq_stride_pad);
            const int q_pad  = align_up(n_tokens, KQ_MASK_PAD);
            sg.attn_mask = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_F16, kv_pad, q_pad);
            ggml_set_name(sg.attn_mask, "attn_mask");
            ggml_set_input(sg.attn_mask);
        }
        if (kvflash) {
            sg.kv_write_rows = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_I64,
                                                  n_tokens, w.n_head_kv);
            ggml_set_name(sg.kv_write_rows, "kv_write_rows");
            ggml_set_input(sg.kv_write_rows);
        }
    }

    // 32k nodes: the chunked delta-net graph (CS = 32) reaches ~17k nodes at
    // a 512-token ubatch, and these per-layer builders construct the same
    // blocks for layer-split / tensor-parallel placements.
    sg.gf = ggml_new_graph_custom(sg.ctx, 32768, false);
    QwenLayerPrefnOutputs go = build_qwen35_layer_prefn(
        sg.ctx, sg.gf, w, cache, layer_idx,
        sg.inp_embed, sg.positions, sg.attn_mask,
        kv_start, n_tokens, fa_window,
        sg.kv_write_rows,
        /*skip_gdn_intermediate=*/true);
    if (!go.residual || !go.post) return false;
    sg.ffn_residual = go.residual;
    sg.ffn_post = go.post;
    sg.moe_weights = go.moe_weights;
    if (go.moe_selected) {
        sg.moe_selected.assign((size_t)w.n_layer, nullptr);
        sg.moe_selected[(size_t)layer_idx] = go.moe_selected;
        ggml_set_output(go.moe_selected);
        ggml_build_forward_expand(sg.gf, go.moe_selected);
    }
    if (go.moe_weights) {
        ggml_set_output(go.moe_weights);
        ggml_build_forward_expand(sg.gf, go.moe_weights);
    }
    ggml_set_output(go.residual);
    ggml_build_forward_expand(sg.gf, go.residual);
    ggml_set_output(go.post);
    ggml_build_forward_expand(sg.gf, go.post);

    if (!sg.alloc) {
        sg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    }
    return ggml_gallocr_alloc_graph(sg.alloc, sg.gf);
}

// Full-layer graph for hybrid decode: pre-FFN (attention/DeltaNet + router) +
// MoE FFN (all selected experts via ggml_mul_mat_id) + shared FFN + residual.
// Outputs: sg.logits = layer_output, sg.moe_selected[layer_idx] = router picks.
// This is 1 graph compute per layer instead of 2 (pre-FFN + fused hot+shared).
bool build_hybrid_full_layer_step(
    StepGraph & sg,
    const TargetWeights & w,
    TargetCache & cache,
    ggml_backend_t backend,
    int layer_idx,
    int kv_start,
    int n_tokens,
    bool with_mask,
    int fa_window,
    int kq_stride_pad) {
    if (sg.graph_backend && sg.graph_backend != backend) {
        step_graph_invalidate(sg, sg.graph_backend);
    }
    step_graph_free(sg);
    sg.graph_backend = backend;

    ggml_init_params ip{};
    ip.mem_size   = 512 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    sg.ctx = ggml_init(ip);
    if (!sg.ctx) return false;

    const int hidden = w.n_embd;
    sg.inp_embed = ggml_new_tensor_3d(sg.ctx, GGML_TYPE_F32, hidden, n_tokens, 1);
    ggml_set_name(sg.inp_embed, "inp_embed");
    ggml_set_input(sg.inp_embed);

    const bool is_attn = (((layer_idx + 1) % w.full_attention_interval) == 0);
    if (is_attn) {
        sg.positions = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, 4 * n_tokens);
        ggml_set_name(sg.positions, "positions");
        ggml_set_input(sg.positions);
        if (with_mask) {
            const int max_win_len = cache.max_ctx + n_tokens;
            const int kv_pad = align_up(max_win_len, kq_stride_pad);
            const int q_pad  = align_up(n_tokens, KQ_MASK_PAD);
            sg.attn_mask = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_F16, kv_pad, q_pad);
            ggml_set_name(sg.attn_mask, "attn_mask");
            ggml_set_input(sg.attn_mask);
        }
    }

    // 32k nodes: the chunked delta-net graph (CS = 32) reaches ~17k nodes at
    // a 512-token ubatch, and these per-layer builders construct the same
    // blocks for layer-split / tensor-parallel placements.
    sg.gf = ggml_new_graph_custom(sg.ctx, 32768, false);

    ggml_tensor * moe_selected = nullptr;
    ggml_tensor * layer_out = build_qwen35_layer(
        sg.ctx, sg.gf, w, cache, layer_idx,
        sg.inp_embed, sg.positions, sg.attn_mask,
        kv_start, n_tokens, /*capture=*/false, fa_window,
        /*q_tail_capture=*/nullptr, /*q_tail_start=*/0,
        &moe_selected);
    if (!layer_out) return false;

    // Use hidden_input as the layer output tensor (repurpose field)
    sg.hidden_input = layer_out;
    ggml_set_output(layer_out);
    ggml_build_forward_expand(sg.gf, layer_out);

    if (moe_selected) {
        sg.moe_selected.assign((size_t)w.n_layer, nullptr);
        sg.moe_selected[(size_t)layer_idx] = moe_selected;
        ggml_set_output(moe_selected);
        ggml_build_forward_expand(sg.gf, moe_selected);
    }

    if (!sg.alloc) {
        sg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    }
    return ggml_gallocr_alloc_graph(sg.alloc, sg.gf);
}

bool qwen35_supports_maskless_causal(
        ggml_backend_t backend,
        const TargetWeights & w,
        const TargetCache & cache,
        int fa_window,
        bool kvf_paged,
        bool paged_attention,
        bool ddtree_mode) {
    if (qwen35_no_kvpad()) return false;
    if (fa_window != 0 || kvf_paged || paged_attention || ddtree_mode) return false;
    if (w.is_bailingmoe3) return false;
    if (w.n_embd_head_k != w.n_embd_head_v) return false;
    if (w.n_embd_head_k != 128 && w.n_embd_head_k != 256) return false;
    if (cache.kv_k_type != cache.kv_v_type) return false;
    if (cache.kv_k_type != GGML_TYPE_F16 && cache.kv_k_type != GGML_TYPE_Q8_0) return false;
    if (!backend || !ggml_backend_is_cuda(backend) ||
        !ggml_backend_cuda_qsa_supported(backend)) {
        return false;
    }
    return true;
}

// ── build_target_step ───────────────────────────────────────────

bool build_target_step(
    StepGraph & sg,
    const TargetWeights & w,
    TargetCache & cache,
    ggml_backend_t backend,
    int kv_start,
    int n_tokens,
    bool with_mask,
    bool capture,
    bool capture_delta_intermediate,
    int fa_window,
    int logits_tail_rows,
    int kq_stride_pad,
    bool capture_moe_router,
    bool kvflash_mask,
    bool capture_qk,
    bool paged_attention,
    int n_seqs,
    int seq_slot,
    int paged_max_kv_len,
    int n_prefill_tokens,
    const QwenPrefillSegment * prefill_segments,
    int n_prefill_segments,
    int n_logits_rows,
    bool compact_slots,
    int top_n,
    bool keep_base_ssm_state,
    ggml_tensor * single_replay_slot_ids,
    bool capture_q_all,
    bool maskless_causal) {
    static std::atomic<uint64_t> s_next_step_arena_gen{1};
    static thread_local std::unique_ptr<uint8_t[]> g_step_arena;
    static thread_local size_t g_step_arena_size = 0;
    static thread_local uint64_t g_step_arena_gen = 0;
    const bool g_no_kvpad = qwen35_no_kvpad();

    if (maskless_causal &&
        (with_mask || paged_attention || kvflash_mask || fa_window != 0 ||
         n_tokens < 2 || n_seqs != 1 || n_prefill_tokens != 0 ||
         n_logits_rows != 0 || compact_slots || w.is_bailingmoe3 ||
         capture_qk || capture_q_all || g_no_kvpad)) {
        return false;
    }

    // Pure compact paged decode: topology depends only on bucket width,
    // 256-aligned launch KV bound, capture, and top_n. Reuse the built graph
    // across steps when g_step_arena has not been overwritten by another call.
    const bool cacheable_paged_decode =
        paged_attention && compact_slots && n_prefill_tokens == 0 &&
        n_logits_rows == 0 &&
        !with_mask && !capture_delta_intermediate && !capture_moe_router &&
        !kvflash_mask && !capture_qk && !keep_base_ssm_state &&
        !single_replay_slot_ids && !capture_q_all &&
        n_tokens == n_seqs && n_seqs >= 1 && n_seqs <= 64 &&
        fa_window == 0 && cache.paged_block_table && cache.paged_kv_seq_lens &&
        (int)cache.paged_block_table->ne[1] == cache.n_seq_slots &&
        (int)cache.paged_kv_seq_lens->ne[0] == cache.n_seq_slots;
    std::optional<TargetPagedDecodeGraphKey> decode_cache_key;
    if (cacheable_paged_decode) {
        const int64_t table_cap =
            cache.paged_block_table->ne[0] * PAGED_BLOCK_SIZE;
        const int64_t logical_cap = std::min<int64_t>(cache.max_ctx, table_cap);
        if (logical_cap >= 1 && logical_cap <= INT32_MAX) {
            const int64_t req_kv = std::min<int64_t>(
                std::max<int64_t>(1, paged_max_kv_len), logical_cap);
            const int launch_kv = static_cast<int>(
                std::min<int64_t>(((req_kv + 255) / 256) * 256, logical_cap));
            paged_max_kv_len = launch_kv;
            decode_cache_key = TargetPagedDecodeGraphKey{
                &w, &cache, backend, n_seqs, launch_kv, capture,
                top_n, logits_tail_rows, kq_stride_pad,
            };
            const bool use_own_arena = sg.use_own_meta_arena || !sg.owns_alloc;
            if (sg.gf && sg.paged_decode_key &&
                *sg.paged_decode_key == *decode_cache_key &&
                (use_own_arena || sg.step_arena_gen == g_step_arena_gen) &&
                sg.alloc != nullptr) {
                return true;
            }
        }
    }

    // Step-invariant causal prefill / verify / AR decode: bucket win_len_padded
    // so StepGraph + gallocr + HIP graph stay cached across steps.
    const bool cacheable_ar_step =
        !maskless_causal && !g_no_kvpad && n_tokens == 1 && !with_mask &&
        !capture && !capture_delta_intermediate && !kvflash_mask &&
        !paged_attention && fa_window == 0 && !w.is_bailingmoe3 &&
        !capture_qk && !keep_base_ssm_state && !single_replay_slot_ids &&
        n_seqs == 1 && n_prefill_tokens == 0 && n_logits_rows == 0 &&
        !compact_slots && cache.factor_k.empty();
    const bool cacheable_causal_step =
        (maskless_causal && cache.factor_k.empty()) || cacheable_ar_step;
    int causal_win_len_padded = 0;
    std::optional<TargetCausalStepKey> causal_cache_key;
    if (cacheable_causal_step) {
        int phys_ctx = cache.max_ctx;
        for (auto * t : cache.attn_k) {
            if (t) { phys_ctx = std::min(phys_ctx, (int)t->ne[1]); break; }
        }
        const int kv_len = kv_start + n_tokens;
        const int raw_win_padded = maskless_causal
            ? qwen35_causal_kv_bucket(kv_len)
            : align_up(kv_len, 256);
        causal_win_len_padded = std::min(raw_win_padded, phys_ctx);
        causal_cache_key = TargetCausalStepKey{
            &w, &cache, backend, n_tokens, causal_win_len_padded,
            capture, capture_delta_intermediate, logits_tail_rows, top_n,
            keep_base_ssm_state, single_replay_slot_ids, capture_moe_router,
            kq_stride_pad, cache.ssm_state_swapped,
            cache.specla_pending_bank, cache.specla_pending_count,
        };
        if (sg.gf && sg.causal_step_key &&
            *sg.causal_step_key == *causal_cache_key &&
            sg.alloc != nullptr && !sg.meta_arena.empty()) {
            return true;
        }
    }

    bool invalidated = false;
    if (sg.causal_step_key || (sg.graph_backend && sg.graph_backend != backend)) {
        step_graph_invalidate(sg, sg.graph_backend);
        invalidated = true;
    }
    step_graph_free(sg);
    sg.graph_backend = backend;
    // leave the DeltaNet state unwritten (rollback commits its intermediates).
    if (keep_base_ssm_state &&
        (!capture_delta_intermediate || paged_attention || compact_slots ||
         n_seqs != 1 || n_prefill_tokens != 0 || cache.n_seq_slots != 1)) {
        return false;
    }
    // SINGLE_REPLAY: a keep-base verify that records the replay log
    // instead of the intermediates; the map names state slab 0. SpecLA caches
    // (factor banks) take their own verify.
    if (single_replay_slot_ids &&
        (!keep_base_ssm_state || !cache.factor_k.empty() ||
         single_replay_slot_ids->type != GGML_TYPE_I32 ||
         ggml_nelements(single_replay_slot_ids) != 1 ||
         !single_replay_slot_ids->buffer)) {
        return false;
    }

    // Compact n_seqs is a decode graph bucket width, not the physical
    // slot count. active_slot_ids maps live rows to cache columns and uses -1
    // for padding, so a valid bucket may be wider than cache.n_seq_slots.
    const bool invalid_compact_width = n_seqs < 1 || n_seqs > 64;

    // Concurrent prefill rows read the pool through the ragged paged path
    // (per-row seq ids and causal positions, no mask). Fused steps put the
    // chunk rows first and the compact decode rows after; a prefill-only
    // step has no decode rows.
    if (n_prefill_tokens > n_tokens) return false;
    const bool fused = n_prefill_tokens > 0 && n_tokens > n_prefill_tokens;
    const bool prefill_only =
        n_prefill_tokens > 0 && n_tokens == n_prefill_tokens;
    if (fused && (!paged_attention ||
                  n_tokens != n_prefill_tokens + n_seqs ||
                  !compact_slots || invalid_compact_width)) {
        return false;
    }
    if (prefill_only &&
        (!paged_attention || compact_slots || n_seqs != 1 || with_mask)) {
        return false;
    }
    // Prefill rows always arrive split into per-prompt segments: dense, in
    // order, totalling n_prefill_tokens.
    if ((n_prefill_tokens > 0) !=
        (prefill_segments != nullptr && n_prefill_segments > 0)) {
        return false;
    }
    int segment_total = 0;
    for (int i = 0; i < n_prefill_segments; ++i) {
        const QwenPrefillSegment & pf = prefill_segments[i];
        if (pf.n_tokens < 1 || pf.token_offset != segment_total ||
            pf.seq_slot < 0 || pf.seq_slot >= cache.n_seq_slots) {
            return false;
        }
        segment_total += pf.n_tokens;
    }
    if (segment_total != n_prefill_tokens) return false;
    if (n_logits_rows > 0 && n_prefill_tokens == 0) return false;
    size_t graph_capacity = 0;
    if (!detail::target_graph_capacity_for_parallel_segments(
            n_prefill_segments, graph_capacity)) {
        return false;
    }
    // Persistent thread_local arena for single-graph callers: rebuilt step
    // graphs land at identical addresses for CUDA-graph replay. Cached graphs
    // (use_own_meta_arena == true) keep an independent per-entry arena so
    // switching cached topologies never clobbers another entry's metadata.
    const bool use_own_arena = sg.use_own_meta_arena || !sg.owns_alloc;
    ggml_init_params ip{};
    ip.no_alloc = true;
    if (causal_cache_key) {
        const size_t meta_bytes = n_tokens <= 32
            ? (16u * 1024 * 1024)
            : (n_tokens <= 512 ? (32u * 1024 * 1024) : (64u * 1024 * 1024));
        if (sg.meta_arena.size() < meta_bytes) {
            if (!invalidated && !sg.meta_arena.empty()) {
                step_graph_invalidate(sg, backend);
            }
            sg.meta_arena.resize(meta_bytes);
        }
        ip.mem_size   = sg.meta_arena.size();
        ip.mem_buffer = sg.meta_arena.data();
    } else if (use_own_arena) {
        const size_t std_graph_cap =
            std::max<size_t>(graph_capacity, n_tokens > 512 ? 65536 : 32768);
        const size_t want_arena = std::max<size_t>(
            32u * 1024 * 1024,
            ggml_graph_overhead_custom(std_graph_cap, false) +
                std_graph_cap * 6 * ggml_tensor_overhead() +
                16u * 1024 * 1024);
        ip.mem_size = want_arena;
        if (!sg.paged_tree_meta_arena || sg.paged_tree_meta_arena_size < ip.mem_size) {
            if (!invalidated && sg.paged_tree_meta_arena &&
                sg.paged_tree_meta_arena_size > 0) {
                step_graph_invalidate(sg, backend);
            }
            sg.paged_tree_meta_arena.reset(
                new uint8_t[ip.mem_size], std::default_delete<uint8_t[]>());
            sg.paged_tree_meta_arena_size = ip.mem_size;
        }
        ip.mem_buffer = sg.paged_tree_meta_arena.get();
    } else {
        ip.mem_size   = 512 * 1024 * 1024;
        if (g_step_arena_size < ip.mem_size) {
            g_step_arena.reset(new uint8_t[ip.mem_size]);
            g_step_arena_size = ip.mem_size;
        }
        g_step_arena_gen = s_next_step_arena_gen.fetch_add(1, std::memory_order_relaxed);
        ip.mem_buffer = g_step_arena.get();
    }
    sg.ctx = ggml_init(ip);
    if (!sg.ctx) return false;

    // ggml-cuda keys its graph cache by nodes[0]. Salting the metadata
    // allocation shifts node addresses deterministically so each complete
    // graph shape keeps an independent captured graph while sharing this
    // single 512 MiB metadata arena.
    int decode_key = 0;
    if (compact_slots) {
        static constexpr int decode_buckets[] = {
            1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64,
        };
        bool found = false;
        for (int i = 0; i < (int)(sizeof(decode_buckets) /
                                  sizeof(decode_buckets[0])); ++i) {
            if (decode_buckets[i] == n_seqs) {
                decode_key = i + 1;
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    int graph_key_slot = decode_key;
    if (paged_attention && paged_max_kv_len > 0) {
        // Paged graphs differ by their padded launch bound. Packed recurrent
        // graphs also differ by total width and every ragged segment length.
        // Hash complete shapes into a fixed slot set: ggml-cuda still checks
        // node properties on a collision, while host and captured-graph cache
        // growth remain bounded for long-running ragged workloads.
        if (n_prefill_tokens > 0) {
            const int prefill_logit_rows = compact_slots
                ? n_logits_rows - n_seqs
                : n_logits_rows;
            if (prefill_logit_rows < 0 ||
                prefill_logit_rows > n_prefill_segments) {
                return false;
            }
        }
        std::vector<int> shape{
            decode_key, n_tokens, n_prefill_tokens, n_prefill_segments,
            n_logits_rows, compact_slots ? 1 : 0,
            (paged_max_kv_len + 255) / 256,
        };
        shape.reserve(shape.size() + (size_t)n_prefill_segments);
        for (int i = 0; i < n_prefill_segments; ++i) {
            shape.push_back(prefill_segments[i].n_tokens);
        }
        uint64_t hash = 1469598103934665603ull;
        for (int value : shape) {
            hash ^= (uint32_t)value;
            hash *= 1099511628211ull;
        }
        static constexpr int kPagedGraphSlots = 64;
        graph_key_slot = 32 + (int)(hash % kPagedGraphSlots);
    }
    for (int i = 0; i < graph_key_slot; ++i) {
        (void)ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, 1);
    }

    const int hidden = w.n_embd;
    sg.inp_embed = ggml_new_tensor_3d(sg.ctx, GGML_TYPE_F32, hidden, n_tokens, 1);
    ggml_set_name(sg.inp_embed, "inp_embed");
    ggml_set_input(sg.inp_embed);

    sg.positions = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, 4 * n_tokens);
    ggml_set_name(sg.positions, "positions");
    ggml_set_input(sg.positions);

    if (with_mask) {
        // Use max_ctx for mask allocation so the gallocr buffer never needs to
        // grow as kv_start increases during generation.  The actual mask is
        // filled only up to kv_start + n_tokens; the excess is don't-care.
        // kvflash mode: the physical span is the (smaller) pool capacity of
        // the attention tensors, so size the mask from those instead.
        int phys_ctx = cache.max_ctx;
        for (auto * t : cache.attn_k) {
            if (t) { phys_ctx = std::min(phys_ctx, (int)t->ne[1]); break; }
        }
        const int max_win_len = phys_ctx + n_tokens;
        const int kv_pad = align_up(max_win_len, kq_stride_pad);
        const int q_pad  = align_up(n_tokens, KQ_MASK_PAD);
        sg.attn_mask = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_F16, kv_pad, q_pad);
        ggml_set_name(sg.attn_mask, "attn_mask");
        ggml_set_input(sg.attn_mask);
    }

    ggml_tensor * paged_block_table = nullptr;
    ggml_tensor * paged_kv_seq_lens = nullptr;
    if (paged_attention) {
        if (n_prefill_tokens == 0) {
            // Classic paged decode is one physical sequence and one token.
            // Concurrent decode always carries an explicit row-to-slot map.
            if (compact_slots) {
                if (n_tokens != n_seqs || invalid_compact_width) return false;
            } else if (n_tokens != 1 || n_seqs != 1) {
                return false;
            }
            if (with_mask) return false;
        } else if (with_mask) {
            // Causality for prefill rows comes from the kernel's per-row
            // position clamp, never from a mask.
            return false;
        }
        if (fa_window != 0) return false;
        // The paging metadata lives in the persistent target cache (next to
        // the K/V pool), not as gallocr graph inputs: contents survive graph
        // execution and rebuilds, so the backend uploads only what changed
        // between decode steps.
        if (!cache.paged_block_table || !cache.paged_kv_seq_lens) return false;
        if ((int)cache.paged_block_table->ne[1] != cache.n_seq_slots ||
            (int)cache.paged_kv_seq_lens->ne[0] != cache.n_seq_slots) {
            return false;
        }
        paged_block_table = cache.paged_block_table;
        paged_kv_seq_lens = cache.paged_kv_seq_lens;
    }
    if (paged_attention && compact_slots) {
        sg.active_slot_ids =
            ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_seqs);
        sg.state_slot_ids =
            ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_seqs);
        ggml_set_name(sg.active_slot_ids, "active_slot_ids");
        ggml_set_name(sg.state_slot_ids, "state_slot_ids");
        ggml_set_input(sg.active_slot_ids);
        ggml_set_input(sg.state_slot_ids);
    }
    if (paged_attention && n_prefill_tokens > 0) {
        // Ragged read metadata: every row of the batch (chunk rows and
        // decode rows alike) names its block-table column and its inclusive
        // logical position.
        sg.paged_query_seq_ids =
            ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_tokens);
        sg.paged_query_positions =
            ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(sg.paged_query_seq_ids, "paged_query_seq_ids");
        ggml_set_name(sg.paged_query_positions, "paged_query_positions");
        ggml_set_input(sg.paged_query_seq_ids);
        ggml_set_input(sg.paged_query_positions);
    }
    if (n_logits_rows > 0) {
        sg.logits_row_indices =
            ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_logits_rows);
        ggml_set_name(sg.logits_row_indices, "logits_row_indices");
        ggml_set_input(sg.logits_row_indices);
    }
    if (capture && (paged_attention || maskless_causal) && cache.target_feat) {
        sg.target_feat_rows =
            ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(sg.target_feat_rows, "target_feat_rows");
        ggml_set_input(sg.target_feat_rows);
    }
    if (maskless_causal) {
        sg.causal_kv_start =
            ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, 1);
        ggml_set_name(sg.causal_kv_start, "causal_kv_start");
        ggml_set_input(sg.causal_kv_start);
    }

    // 32k nodes at 512 ubatch (~17k nodes in chunked DeltaNet); 64k for ubatch > 512.
    graph_capacity = std::max<size_t>(graph_capacity, n_tokens > 512 ? 65536 : 32768);
    sg.gf = ggml_new_graph_custom(sg.ctx, graph_capacity, false);

    // Step-invariant KV write: only when topology can't vary per step.
    // LUCE_QWEN35_NO_KVPAD=1 restores the legacy cpy append + exact-length
    // FA span (per-step node properties -> no CUDA-graph replay).
    // kvflash_mask: kvflash mode. The mask carries pool slot validity
    // (uploaded by the caller before EVERY compute — the input's buffer
    // region is reused by graph execution) and set_rows carries per-token
    // physical slots, so the slot-mapped write stays active for masked,
    // multi-token, and feature-capturing forwards (decode AND spec verify).
    const bool use_kv_write_rows =
        paged_attention || maskless_causal ||
        (!g_no_kvpad && !capture_delta_intermediate &&
         (kvflash_mask
              ? (fa_window == 0)
              : (n_tokens == 1 && fa_window == 0 && !with_mask && !capture)));
    if (use_kv_write_rows) {
        sg.kv_write_rows = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_I64,
                                              n_tokens, w.n_head_kv);
        ggml_set_name(sg.kv_write_rows, "kv_write_rows");
        ggml_set_input(sg.kv_write_rows);
    }

    SpecLAHLDSchedule hld_schedule;
    // factor_k exists only when SpecLA state was allocated at cache
    // migration — its presence is the mode check.
    if (capture_delta_intermediate && !cache.factor_k.empty()) {
        std::vector<int32_t> parents((size_t)n_tokens);
        for (int t = 0; t < n_tokens; ++t) parents[(size_t)t] = t - 1;
        hld_schedule = make_specla_hld_schedule(
            parents.data(), n_tokens, cache.specla_pending_count);
        if (hld_schedule.packed.empty()) return false;
        sg.specla_hld = ggml_new_tensor_1d(
            sg.ctx, GGML_TYPE_I32, hld_schedule.packed.size());
        ggml_set_name(sg.specla_hld, "specla_hld");
        ggml_set_input(sg.specla_hld);
    }

    QwenGraphInputs gi{};
    gi.inp_embed                  = sg.inp_embed;
    gi.positions                  = sg.positions;
    gi.attn_mask                  = sg.attn_mask;
    gi.n_tokens                   = n_tokens;
    gi.kv_start                   = kv_start;
    gi.capture_layers             = capture;
    gi.capture_delta_intermediate = capture_delta_intermediate;
    gi.capture_moe_router         = capture_moe_router;
    gi.fa_window                  = fa_window;
    gi.logits_tail_rows           = logits_tail_rows;
    gi.kv_write_rows              = sg.kv_write_rows;
    gi.paged_block_table          = paged_block_table;
    gi.paged_kv_seq_lens          = paged_kv_seq_lens;
    gi.active_slot_ids            = sg.active_slot_ids;
    gi.state_slot_ids             = sg.state_slot_ids;
    gi.q_capture                  = capture_qk;
    gi.q_capture_all              = capture_qk && capture_q_all;
    gi.n_seqs                     = n_seqs;
    gi.seq_slot                   = seq_slot;
    gi.paged_max_kv_len           = paged_max_kv_len;
    gi.n_prefill_tokens           = n_prefill_tokens;
    gi.paged_query_seq_ids        = sg.paged_query_seq_ids;
    gi.paged_query_positions      = sg.paged_query_positions;
    gi.logits_row_indices         = sg.logits_row_indices;
    gi.target_feat_rows           = sg.target_feat_rows;
    gi.prefill_segments           = prefill_segments;
    gi.n_prefill_segments         = n_prefill_segments;
    gi.specla_m_strict            = sg.specla_m_strict;
    gi.specla_m_incl              = sg.specla_m_incl;
    gi.specla_m_eye               = sg.specla_m_eye;
    gi.specla_hld                 = sg.specla_hld;
    gi.specla_n_chains            = hld_schedule.n_chains;
    gi.specla_n_waves             = hld_schedule.n_waves;
    gi.specla_n_boundaries        = hld_schedule.n_boundaries;
    gi.specla_max_parallel_chains = hld_schedule.max_parallel_chains;
    gi.keep_base_ssm_state        = keep_base_ssm_state;
    gi.single_replay_slot_ids     = single_replay_slot_ids;

    QwenGraphOutputs go = maskless_causal
        ? build_qwen35_graph_causal(
              sg.ctx, sg.gf, w, cache, gi,
              sg.causal_kv_start, causal_win_len_padded)
        : build_qwen35_graph(sg.ctx, sg.gf, w, cache, gi);
    if (!go.logits && logits_tail_rows >= 0) return false;
    sg.logits = go.logits;
    sg.delta_captures = std::move(go.delta_captures);
    sg.moe_selected = std::move(go.moe_selected);
    if (sg.logits) {
        ggml_set_output(sg.logits);

        sg.argmax_tokens = ggml_argmax(sg.ctx, sg.logits);
        ggml_set_name(sg.argmax_tokens, "chain_verify_argmax");
        ggml_set_output(sg.argmax_tokens);
        ggml_build_forward_expand(sg.gf, sg.argmax_tokens);

        // Each row's top candidates, for a sampled verify under a top_k: the host
        // draws from these few logits instead of reading the whole row.
        if (top_n > 0 && top_n < sg.logits->ne[0] && ggml_is_contiguous(sg.logits)) {
            sg.top_ids = ggml_top_k(sg.ctx, sg.logits, top_n);
            sg.top_vals = ggml_get_rows(sg.ctx,
                ggml_reshape_3d(sg.ctx, sg.logits, 1, sg.logits->ne[0], sg.logits->ne[1]),
                sg.top_ids);
            ggml_set_output(sg.top_ids);
            ggml_set_output(sg.top_vals);
            ggml_build_forward_expand(sg.gf, sg.top_ids);
            ggml_build_forward_expand(sg.gf, sg.top_vals);
        }
    }

    if (!sg.alloc) {
        sg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    }
    if (!sg.owns_alloc) {
        // specla_hld is uploaded once at build time into gallocr storage and
        // would be overwritten when another cached graph rebinds `sg.alloc`.
        if (sg.specla_hld) return false;
        collect_graph_owned_tensors(sg.gf, sg.owned_tensors);
        if (!rebind_shared_graph(sg.alloc, sg.gf, sg.owned_tensors)) return false;
    } else {
        if (!ggml_gallocr_alloc_graph(sg.alloc, sg.gf)) return false;
    }
    if (sg.gf) {
        sg.gf->uid = ggml_graph_next_uid();
    }
    if (sg.specla_hld) {
        ggml_backend_tensor_set(sg.specla_hld, hld_schedule.packed.data(), 0,
            hld_schedule.packed.size()*sizeof(int32_t));
    }
    if (decode_cache_key) {
        sg.paged_decode_key = decode_cache_key;
        sg.step_arena_gen = use_own_arena ? 0 : g_step_arena_gen;
    } else if (causal_cache_key) {
        sg.causal_step_key = causal_cache_key;
    }
    return true;
}

// ── build_target_step_tree ──────────────────────────────────────

bool build_target_step_tree(
    StepGraph & sg,
    const TargetWeights & w,
    TargetCache & cache,
    ggml_backend_t backend,
    int kv_start,
    int n_tokens,
    int fa_window,
    int kq_stride_pad,
    const SpecLAHLDSchedule * hld_schedule) {
    if (sg.causal_step_key || (sg.graph_backend && sg.graph_backend != backend)) {
        step_graph_invalidate(sg, sg.graph_backend);
    }
    step_graph_free(sg);
    sg.graph_backend = backend;

    ggml_init_params ip{};
    ip.mem_size   = 512 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    sg.ctx = ggml_init(ip);
    if (!sg.ctx) return false;

    const int hidden = w.n_embd;
    sg.inp_embed = ggml_new_tensor_3d(sg.ctx, GGML_TYPE_F32, hidden, n_tokens, 1);
    ggml_set_name(sg.inp_embed, "inp_embed");
    ggml_set_input(sg.inp_embed);

    sg.positions = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, 4 * n_tokens);
    ggml_set_name(sg.positions, "positions");
    ggml_set_input(sg.positions);

    const int max_win_len = cache.max_ctx + n_tokens;
    const int kv_pad = align_up(max_win_len, kq_stride_pad);
    const int q_pad  = align_up(n_tokens, KQ_MASK_PAD);
    sg.attn_mask = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_F16, kv_pad, q_pad);
    ggml_set_name(sg.attn_mask, "attn_mask");
    ggml_set_input(sg.attn_mask);

    sg.parent_ids = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(sg.parent_ids, "parent_ids");
    ggml_set_input(sg.parent_ids);

    // SpecLA tree verify: ancestor masks over the DFS-ordered nodes replace
    // the sequential kernel's parent_ids state fanout (parent_ids still
    // steers the tree conv). Host-filled by verify_tree from tree.parents.
    if (!cache.factor_k.empty() && hld_schedule) {
        if (hld_schedule->n_nodes != n_tokens || hld_schedule->packed.empty()) {
            return false;
        }
        sg.specla_hld = ggml_new_tensor_1d(
            sg.ctx, GGML_TYPE_I32, hld_schedule->packed.size());
        ggml_set_name(sg.specla_hld, "specla_hld");
        ggml_set_input(sg.specla_hld);
    } else if (!cache.factor_k.empty()) {
        sg.specla_m_strict = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_F32, n_tokens, n_tokens);
        sg.specla_m_incl   = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_F32, n_tokens, n_tokens);
        sg.specla_m_eye    = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_F32, n_tokens, n_tokens);
        ggml_set_name(sg.specla_m_strict, "specla_m_strict");
        ggml_set_name(sg.specla_m_incl,   "specla_m_incl");
        ggml_set_name(sg.specla_m_eye,    "specla_m_eye");
        ggml_set_input(sg.specla_m_strict);
        ggml_set_input(sg.specla_m_incl);
        ggml_set_input(sg.specla_m_eye);
    }

    sg.gf = ggml_new_graph_custom(sg.ctx, 16384, false);

    QwenGraphInputs gi{};
    gi.inp_embed                  = sg.inp_embed;
    gi.positions                  = sg.positions;
    gi.attn_mask                  = sg.attn_mask;
    gi.n_tokens                   = n_tokens;
    gi.kv_start                   = kv_start;
    gi.fa_window                  = fa_window;
    gi.capture_layers             = true;
    gi.capture_delta_intermediate = true;
    gi.parent_ids                 = sg.parent_ids;
    gi.specla_m_strict            = sg.specla_m_strict;
    gi.specla_m_incl              = sg.specla_m_incl;
    gi.specla_m_eye               = sg.specla_m_eye;
    gi.specla_hld                 = sg.specla_hld;
    gi.specla_n_chains            = hld_schedule ? hld_schedule->n_chains : 0;
    gi.specla_n_waves             = hld_schedule ? hld_schedule->n_waves : 0;
    gi.specla_n_boundaries        = hld_schedule ? hld_schedule->n_boundaries : 0;
    gi.specla_max_parallel_chains = hld_schedule ? hld_schedule->max_parallel_chains : 0;

    QwenGraphOutputs go = build_qwen35_graph(sg.ctx, sg.gf, w, cache, gi);
    if (!go.logits) return false;
    sg.logits = go.logits;
    sg.delta_captures = std::move(go.delta_captures);
    ggml_set_output(sg.logits);

    sg.argmax_tokens = ggml_argmax(sg.ctx, sg.logits);
    ggml_set_name(sg.argmax_tokens, "tree_verify_argmax");
    ggml_set_output(sg.argmax_tokens);
    ggml_build_forward_expand(sg.gf, sg.argmax_tokens);

    if (!sg.alloc) {
        sg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    }
    if (!sg.owns_alloc) {
        if (sg.specla_hld) return false;
        collect_graph_owned_tensors(sg.gf, sg.owned_tensors);
        if (!rebind_shared_graph(sg.alloc, sg.gf, sg.owned_tensors)) return false;
    } else {
        if (!ggml_gallocr_alloc_graph(sg.alloc, sg.gf)) return false;
    }
    if (sg.gf) {
        sg.gf->uid = ggml_graph_next_uid();
    }
    if (sg.specla_hld) {
        ggml_backend_tensor_set(sg.specla_hld, hld_schedule->packed.data(), 0,
            hld_schedule->packed.size()*sizeof(int32_t));
    }
    return true;
}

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
    int kq_stride_pad,
    int mapped_ar_seqs,
    int top_n) {
    (void)kq_stride_pad;

    if (mapped_ar_seqs < 0 || mapped_ar_seqs > cache.n_seq_slots) {
        step_graph_free(sg);
        return false;
    }
    if (!detail::validate_target_paged_tree_layout(
            cache, tree_width, n_tree_seqs, paged_max_kv_len,
            tree_scratch_base, tree_scratch_stride)) {
        step_graph_free(sg);
        return false;
    }
    const int64_t table_capacity =
        cache.paged_block_table->ne[0] * PAGED_BLOCK_SIZE;
    const int64_t logical_capacity =
        std::min<int64_t>(cache.max_ctx, table_capacity);
    if (logical_capacity < 1 || logical_capacity > INT32_MAX) {
        step_graph_free(sg);
        return false;
    }
    const int64_t requested = std::min<int64_t>(
        std::max<int64_t>(1, paged_max_kv_len), logical_capacity);
    const int paged_launch_kv_len = static_cast<int>(
        std::min<int64_t>(((requested + 255) / 256) * 256,
                          logical_capacity));
    const TargetPagedTreeGraphKey graph_key{
        &w, &cache, backend, tree_width, n_tree_seqs,
        paged_launch_kv_len, tree_scratch_base, tree_scratch_stride,
        mapped_ar_seqs, top_n,
    };
    if (sg.gf && sg.paged_tree_key && *sg.paged_tree_key == graph_key &&
        sg.alloc != nullptr) {
        return true;
    }
    if (sg.graph_backend && sg.graph_backend != backend) {
        step_graph_invalidate(sg, sg.graph_backend);
    }
    step_graph_free(sg);
    sg.graph_backend = backend;

    size_t graph_capacity = 0;
    if (!detail::target_paged_tree_graph_capacity(
            tree_width, n_tree_seqs, graph_capacity)) {
        return false;
    }
    const int n_tokens = mapped_ar_seqs + tree_width * n_tree_seqs;
    const int n_mapped_seqs = mapped_ar_seqs + n_tree_seqs;

    // Size the per-graph metadata arena from graph_capacity, with a 64 MiB floor.
    const size_t want_arena = std::max<size_t>(
        64u * 1024 * 1024,
        ggml_graph_overhead_custom(graph_capacity, false) +
            graph_capacity * 6 * ggml_tensor_overhead() +
            16u * 1024 * 1024);
    ggml_init_params ip{};
    ip.mem_size = want_arena;
    if (!sg.paged_tree_meta_arena || sg.paged_tree_meta_arena_size < ip.mem_size) {
        if (sg.paged_tree_meta_arena && sg.paged_tree_meta_arena_size > 0) {
            step_graph_invalidate(sg, backend);
        }
        sg.paged_tree_meta_arena.reset(
            new uint8_t[ip.mem_size], std::default_delete<uint8_t[]>());
        sg.paged_tree_meta_arena_size = ip.mem_size;
    }
    ip.mem_buffer = sg.paged_tree_meta_arena.get();
    ip.no_alloc = true;
    sg.ctx = ggml_init(ip);
    if (!sg.ctx) return false;

    // Salt graph addresses by the stable bucket shape so captured graphs for
    // different T/S buckets never alias in ggml-cuda's topology cache.
    for (int i = 0; i < tree_width + n_tree_seqs +
                        mapped_ar_seqs + n_tokens; ++i) {
        (void)ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, 1);
    }

    sg.inp_embed = ggml_new_tensor_3d(
        sg.ctx, GGML_TYPE_F32, w.n_embd, n_tokens, 1);
    sg.positions =
        ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, 4 * n_tokens);
    sg.parent_ids = ggml_new_tensor_2d(
        sg.ctx, GGML_TYPE_I32, tree_width, n_tree_seqs);
    sg.tree_sizes =
        ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_tree_seqs);
    sg.active_slot_ids =
        ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_mapped_seqs);
    sg.state_slot_ids =
        ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_mapped_seqs);
    sg.paged_query_seq_ids =
        ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_tokens);
    if (mapped_ar_seqs > 0) {
        sg.paged_query_positions =
            ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_tokens);
    }
    sg.kv_write_rows = ggml_new_tensor_2d(
        sg.ctx, GGML_TYPE_I64, n_tokens, w.n_head_kv);

    const struct NamedInput {
        ggml_tensor * tensor;
        const char * name;
    } inputs[] = {
        {sg.inp_embed, "inp_embed"},
        {sg.positions, "positions"},
        {sg.parent_ids, "parent_ids"},
        {sg.tree_sizes, "tree_sizes"},
        {sg.active_slot_ids, "active_slot_ids"},
        {sg.state_slot_ids, "state_slot_ids"},
        {sg.paged_query_seq_ids, "paged_query_seq_ids"},
        {sg.paged_query_positions, "paged_query_positions"},
        {sg.kv_write_rows, "kv_write_rows"},
    };
    for (const NamedInput & input : inputs) {
        if (!input.tensor) continue;
        ggml_set_name(input.tensor, input.name);
        ggml_set_input(input.tensor);
    }

    sg.gf = ggml_new_graph_custom(sg.ctx, graph_capacity, false);
    QwenGraphInputs gi{};
    gi.inp_embed = sg.inp_embed;
    gi.positions = sg.positions;
    gi.n_tokens = n_tokens;
    gi.kv_start = 0;
    gi.capture_layers = true;
    gi.capture_delta_intermediate = false;
    gi.capture_tree_commit = true;
    gi.parent_ids = sg.parent_ids;
    gi.tree_sizes = sg.tree_sizes;
    gi.kv_write_rows = sg.kv_write_rows;
    gi.paged_block_table = cache.paged_block_table;
    gi.paged_kv_seq_lens = cache.paged_kv_seq_lens;
    gi.active_slot_ids = sg.active_slot_ids;
    gi.state_slot_ids = sg.state_slot_ids;
    gi.paged_query_seq_ids = sg.paged_query_seq_ids;
    gi.paged_query_positions = sg.paged_query_positions;
    gi.n_seqs = n_tree_seqs;
    gi.mapped_ar_seqs = mapped_ar_seqs;
    gi.paged_max_kv_len = paged_launch_kv_len;
    gi.tree_width = tree_width;
    gi.tree_scratch_base = tree_scratch_base;
    gi.tree_scratch_stride = tree_scratch_stride;

    QwenGraphOutputs go = build_qwen35_graph(sg.ctx, sg.gf, w, cache, gi);
    if (!go.logits) return false;
    sg.logits = go.logits;
    sg.delta_captures = std::move(go.delta_captures);
    sg.tree_features = go.tree_features;
    if (!sg.tree_features || sg.delta_captures.empty()) {
        return false;
    }
    ggml_set_output(sg.logits);
    sg.argmax_tokens = ggml_argmax(sg.ctx, sg.logits);
    ggml_set_name(sg.argmax_tokens, "paged_tree_verify_argmax");
    ggml_set_output(sg.argmax_tokens);
    ggml_build_forward_expand(sg.gf, sg.argmax_tokens);

    // Top-N candidates per row for sampled verify under top_k: lets the host
    // draw from ~64 logits/row instead of copying the full vocab per row.
    if (top_n > 0 && top_n < sg.logits->ne[0] && ggml_is_contiguous(sg.logits)) {
        sg.top_ids = ggml_top_k(sg.ctx, sg.logits, top_n);
        sg.top_vals = ggml_get_rows(sg.ctx,
            ggml_reshape_3d(sg.ctx, sg.logits, 1, sg.logits->ne[0], sg.logits->ne[1]),
            sg.top_ids);
        ggml_set_output(sg.top_ids);
        ggml_set_output(sg.top_vals);
        ggml_build_forward_expand(sg.gf, sg.top_ids);
        ggml_build_forward_expand(sg.gf, sg.top_vals);
    }

    if (!sg.alloc) {
        sg.alloc = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(backend));
    }
    bool alloc_ok = false;
    if (!sg.owns_alloc) {
        collect_graph_owned_tensors(sg.gf, sg.owned_tensors);
        alloc_ok = rebind_shared_graph(sg.alloc, sg.gf, sg.owned_tensors);
    } else {
        alloc_ok = ggml_gallocr_alloc_graph(sg.alloc, sg.gf);
    }
    if (!alloc_ok ||
        !detail::target_paged_tree_uploads_ready(sg)) {
        return false;
    }
    ggml_init_params commit_params{};
    commit_params.mem_size = 16 * ggml_tensor_overhead();
    commit_params.no_alloc = true;
    sg.commit_ctx = ggml_init(commit_params);
    if (!sg.commit_ctx) return false;
    sg.accepted_prefixes = ggml_new_tensor_1d(
        sg.commit_ctx, GGML_TYPE_I32, n_tree_seqs);
    sg.commit_slot_ids = ggml_new_tensor_1d(
        sg.commit_ctx, GGML_TYPE_I32, n_tree_seqs);
    sg.commit_rows = ggml_new_tensor_2d(
        sg.commit_ctx, GGML_TYPE_I64, tree_width, n_tree_seqs);
    sg.feature_commit_rows = ggml_new_tensor_1d(
        sg.commit_ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(sg.accepted_prefixes, "accepted_prefixes");
    ggml_set_name(sg.commit_slot_ids, "commit_slot_ids");
    ggml_set_name(sg.commit_rows, "commit_rows");
    ggml_set_name(sg.feature_commit_rows, "feature_commit_rows");
    sg.commit_buffer = ggml_backend_alloc_ctx_tensors(
        sg.commit_ctx, backend);
    if (!sg.commit_buffer) return false;
    sg.paged_tree_key = graph_key;
    return true;
}


// ── build_lm_head_projection_step ───────────────────────────────

bool build_lm_head_projection_step(
    StepGraph & sg,
    const TargetWeights & w,
    ggml_backend_t backend,
    int n_tokens) {
    step_graph_free(sg);

    ggml_init_params ip{};
    ip.mem_size   = 64 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    sg.ctx = ggml_init(ip);
    if (!sg.ctx) return false;

    const int hidden = w.n_embd;
    sg.hidden_input = ggml_new_tensor_3d(sg.ctx, GGML_TYPE_F32, hidden, n_tokens, 1);
    ggml_set_name(sg.hidden_input, "draft_hidden_for_lm_head");
    ggml_set_input(sg.hidden_input);

    sg.gf = ggml_new_graph_custom(sg.ctx, 1024, false);
    sg.logits = ggml_mul_mat(sg.ctx, w.output, sg.hidden_input);
    ggml_set_name(sg.logits, "draft_projected_logits");
    ggml_set_output(sg.logits);
    sg.argmax_tokens = ggml_argmax(sg.ctx, sg.logits);
    ggml_set_name(sg.argmax_tokens, "draft_projected_argmax");
    ggml_set_output(sg.argmax_tokens);
    ggml_build_forward_expand(sg.gf, sg.argmax_tokens);

    if (!sg.alloc) {
        sg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    }
    return ggml_gallocr_alloc_graph(sg.alloc, sg.gf);
}

bool build_ar_step_with_inputs(
    StepGraph & sg,
    const std::function<bool()> & build,
    const float * embed,
    int n_embd,
    int32_t rope_pos) {
    if (!build()) return false;
    ggml_backend_tensor_set(sg.inp_embed, embed, 0, sizeof(float) * (size_t)n_embd);
    const int32_t pos4[4] = {rope_pos, rope_pos, rope_pos, 0};
    ggml_backend_tensor_set(sg.positions, pos4, 0, sizeof(int32_t) * 4);
    return true;
}

}  // namespace luce::common

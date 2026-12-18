// Gemma4 forward graph builder + step function.
//
// Architecture mirrored from the upstream llama.cpp Gemma4 implementation:
//   - Scale input embeddings by sqrt(n_embd)
//   - For each layer:
//     a. Pre-attn RMSNorm
//     b. Q/K/V projections + per-head Q/K RMSNorm + RoPE
//        (KV-sharing layers skip K/V proj, reuse source layer's KV cache)
//     c. Write K/V to cache, flash attention (full or SWA)
//     d. Post-attn RMSNorm + residual
//     e. Dense FFN (lead layer) or MoE (shared GELU-gated + routed experts)
//     f. FFN post-norm + residual
//     g. Per-layer embedding injection (gated)
//     h. Output scale
//   - Final RMSNorm + lm_head
//   - Logit softcapping: tanh(logits/cap)*cap

#include "../common/mmid_adaptive_k.h"
#include "gemma4_internal.h"
#include "common/ggml_graph_precision.h"
#include "common/lora.h"
#include "../common/kvflash_pager.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include "ggml-backend.h"
#include "ggml-alloc.h"

namespace luce::common {

static constexpr float GEMMA4_EPS = 1e-6f;

static ggml_tensor * gemma4_rms_norm_mul(ggml_context * ctx, ggml_tensor * x,
                                          ggml_tensor * weight, float eps = GEMMA4_EPS) {
    x = rms_norm_input_f32(ctx, x);
    weight = graph_tensor_f32(ctx, weight);
    ggml_tensor * n = ggml_rms_norm(ctx, x, eps);
    return ggml_mul(ctx, n, weight);
}

// Dense GELU-gated FFN (layer 0 / lead dense layers).
// Gemma4 uses GELU not SiLU: cur = down( gelu(gate(x)) * up(x) )
static ggml_tensor * build_gemma4_dense_ffn(ggml_context * ctx, ggml_tensor * cur,
                                              const Gemma4Weights & w,
                                              const Gemma4Layer & L) {
    ggml_tensor * gate = lora_mul_mat(ctx, w.lora.get(), L.ffn_gate, cur);
    ggml_tensor * up   = lora_mul_mat(ctx, w.lora.get(), L.ffn_up,   cur);
    ggml_tensor * gu   = ggml_mul(ctx, ggml_gelu(ctx, gate), up);
    return lora_mul_mat(ctx, w.lora.get(), L.ffn_down, gu);
}

// MoE block: shared expert (GELU-gated) + routed experts (softmax gating).
// Gemma4-specific routing: attn_out → rms_norm → scale by 1/sqrt(n_embd) → mul ffn_gate_inp_s → ffn_gate_inp → softmax → top-k
static ggml_tensor * build_gemma4_moe_block(ggml_context * ctx, ggml_tensor * attn_out,
                                              ggml_tensor * cur_normed,
                                              const Gemma4Weights & w,
                                              const Gemma4Layer & L,
                                              int n_tokens) {
    const int n_expert = w.n_expert;
    const int n_used   = w.n_expert_used;
    const int n_embd   = w.n_embd;

    // ---- Shared expert (GELU-gated MLP) ----
    ggml_tensor * sh_gate = lora_mul_mat(ctx, w.lora.get(), L.ffn_gate, cur_normed);
    ggml_tensor * sh_up   = lora_mul_mat(ctx, w.lora.get(), L.ffn_up,   cur_normed);
    ggml_tensor * sh_gu   = ggml_mul(ctx, ggml_gelu(ctx, sh_gate), sh_up);
    ggml_tensor * shared  = lora_mul_mat(ctx, w.lora.get(), L.ffn_down, sh_gu);

    if (L.ffn_post_norm_1) {
        shared = gemma4_rms_norm_mul(ctx, shared, L.ffn_post_norm_1, w.norm_eps);
    }

    // ---- Routed experts ----
    if (!L.ffn_gate_inp || n_expert == 0) {
        // No MoE on this layer, shared-only
        return shared;
    }

    // Pre-norm for routed input
    ggml_tensor * cur_moe = cur_normed;
    if (L.ffn_pre_norm_2) {
        cur_moe = gemma4_rms_norm_mul(ctx, attn_out, L.ffn_pre_norm_2, w.norm_eps);
    }

    // Router: rms_norm(attn_out) * (1/sqrt(n_embd)) * ffn_gate_inp_s → ffn_gate_inp → softmax
    ggml_tensor * router_in = ggml_rms_norm(ctx, rms_norm_input_f32(ctx, attn_out), w.norm_eps);
    router_in = ggml_scale(ctx, router_in, 1.0f / std::sqrt((float)n_embd));
    if (L.ffn_gate_inp_s) {
        router_in = ggml_mul(ctx, router_in, L.ffn_gate_inp_s);
    }
    ggml_tensor * logits = lora_mul_mat(ctx, w.lora.get(), L.ffn_gate_inp, router_in); // [n_expert, n_tokens]

    // Softmax over experts
    ggml_tensor * probs = ggml_soft_max(ctx, logits);

    // Top-k selection
    ggml_tensor * selected = ggml_top_k(ctx, probs, n_used);

    // Gather weights at selected indices
    ggml_tensor * probs_3d = ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens);
    ggml_tensor * weights  = ggml_get_rows(ctx, probs_3d, selected);
    weights = ggml_reshape_2d(ctx, weights, n_used, n_tokens);
    const bool has_expert_lora = w.lora &&
        (w.lora->has(L.ffn_gate_up_exps) || w.lora->has(L.ffn_down_exps));
    if (!has_expert_lora) {
        mmid_adaptive_k_attach(selected, weights, n_tokens, -1, nullptr);  // [TAG_MMID_ADAPTIVE_K]
    }

    // Routed expert forward via mul_mat_id with fused gate+up
    ggml_tensor * cur_3d = ggml_reshape_3d(ctx, cur_moe, n_embd, 1, n_tokens);
    ggml_tensor * gate_up_e = lora_mul_mat_id(ctx, w.lora.get(), L.ffn_gate_up_exps, cur_3d, selected);
    // GEGLU reads gate and up directly from the packed [2*n_ff_exp, n_used, n_tokens] tensor.
    ggml_tensor * gu = ggml_geglu(ctx, gate_up_e);
    ggml_tensor * experts = lora_mul_mat_id(ctx, w.lora.get(), L.ffn_down_exps, gu, selected);

    // Weighted sum of expert outputs
    ggml_tensor * w_view = ggml_reshape_3d(ctx, weights, 1, n_used, n_tokens);
    experts = ggml_mul(ctx, experts, w_view);

    ggml_tensor * routed = nullptr;
    for (int i = 0; i < n_used; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx, experts,
            n_embd, n_tokens,
            experts->nb[2],
            (size_t)i * experts->nb[1]);
        routed = (i == 0) ? slice : ggml_add(ctx, routed, slice);
    }

    if (L.ffn_post_norm_2) {
        routed = gemma4_rms_norm_mul(ctx, routed, L.ffn_post_norm_2, w.norm_eps);
    }

    return ggml_add(ctx, shared, routed);
}

// Attention block for a single layer (handles both full and SWA).
static ggml_tensor * build_gemma4_attn_block(
    ggml_context * ctx,
    ggml_cgraph * gf,
    const Gemma4Weights & w,
    const Gemma4Layer & L,
    Gemma4Cache & cache,
    int il,
    ggml_tensor * cur,
    ggml_tensor * positions,
    ggml_tensor * attn_mask_full,
    ggml_tensor * attn_mask_swa,
    int kv_start,
    int n_tokens,
    ggml_tensor * kv_idx_full = nullptr,   // [n_tokens] I32 absolute rows (graph input)
    ggml_tensor * kv_idx_swa  = nullptr)   // [n_tokens] I32 ring rows pos%swa_size (graph input)
{
    const int head_dim   = gemma4_head_dim(w, il);
    const int n_head     = w.n_head;
    const int n_head_kv  = gemma4_n_head_kv(w, il);
    const int q_dim      = n_head * head_dim;
    const bool is_swa    = gemma4_is_swa_layer(w, il);
    const bool has_kv    = gemma4_has_kv(w, il);

    // Q projection (all layers have Q)
    ggml_tensor * Qcur = lora_mul_mat(ctx, w.lora.get(), L.wq, cur);
    Qcur = ggml_reshape_3d(ctx, Qcur, head_dim, n_head, n_tokens);

    // Q RMSNorm per head
    if (L.q_norm) {
        Qcur = gemma4_rms_norm_mul(ctx, Qcur, L.q_norm, w.norm_eps);
    }

    // RoPE for Q
    const float rope_base = is_swa ? w.rope_freq_base_swa : w.rope_freq_base_full;
    ggml_tensor * freq_factors = is_swa ? nullptr : (L.rope_freqs ? L.rope_freqs : w.rope_freqs_global);
    Qcur = ggml_rope_ext(ctx, Qcur, positions, freq_factors,
                          head_dim, GGML_ROPE_TYPE_NEOX,
                          0, rope_base, 1.0f,
                          0.0f, 1.0f, 32.0f, 1.0f);

    // Determine which cache layer to use
    int cache_il = cache.kv_source[il];
    ggml_tensor * cache_k = cache.k[cache_il];
    ggml_tensor * cache_v = cache.v[cache_il];
    const int cache_len = (int)cache_k->ne[1];  // max_ctx for full, swa_size for SWA

    if (has_kv) {
        // K/V projection + norm + RoPE + write to cache
        ggml_tensor * Kcur = lora_mul_mat(ctx, w.lora.get(), L.wk, cur);
        ggml_tensor * Vcur = L.wv ? lora_mul_mat(ctx, w.lora.get(), L.wv, cur) : Kcur;

        Kcur = ggml_reshape_3d(ctx, Kcur, head_dim, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx, Vcur, head_dim, n_head_kv, n_tokens);

        if (L.k_norm) {
            Kcur = gemma4_rms_norm_mul(ctx, Kcur, L.k_norm, w.norm_eps);
        }
        // V also gets RMSNorm (gemma4 specific)
        Vcur = ggml_rms_norm(ctx, rms_norm_input_f32(ctx, Vcur), w.norm_eps);

        Kcur = ggml_rope_ext(ctx, Kcur, positions, freq_factors,
                              head_dim, GGML_ROPE_TYPE_NEOX,
                              0, rope_base, 1.0f,
                              0.0f, 1.0f, 32.0f, 1.0f);

        // Write K/V to cache (ring-buffer position for SWA layers)
        ggml_tensor * Kcur_T = ggml_permute(ctx, Kcur, 0, 2, 1, 3);
        ggml_tensor * Vcur_T = ggml_permute(ctx, Vcur, 0, 2, 1, 3);

        ggml_tensor * kvi = is_swa ? kv_idx_swa : kv_idx_full;
        if (kvi) {
            // CUDA-graph-stable append: dst is the whole cache tensor (stable
            // pointer), the row index is a graph INPUT (data changes per step,
            // pointer doesn't). A write_pos-offset view changes node properties
            // every step, which resets the ggml-cuda CUDA-graph warmup and
            // forfeits replay. For SWA layers the caller fills the index with
            // (pos % swa_size), which also handles ring wrap-around mid-chunk
            // correctly (the offset-view path wrote a contiguous block).
            ggml_tensor * Krows = ggml_cont(ctx, Kcur_T);
            ggml_tensor * Vrows = ggml_cont(ctx, Vcur_T);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache_k, Krows, kvi));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache_v, Vrows, kvi));
        } else {
            const int write_pos = is_swa ? (kv_start % cache_len) : kv_start;
            ggml_tensor * k_slot = ggml_view_3d(ctx, cache_k,
                head_dim, n_tokens, n_head_kv,
                cache_k->nb[1], cache_k->nb[2],
                cache_k->nb[1] * (size_t)write_pos);
            ggml_tensor * v_slot = ggml_view_3d(ctx, cache_v,
                head_dim, n_tokens, n_head_kv,
                cache_v->nb[1], cache_v->nb[2],
                cache_v->nb[1] * (size_t)write_pos);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, Kcur_T, k_slot));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, Vcur_T, v_slot));
        }
    }
    // else: KV-sharing layer — cache already written by source layer

    // Flash attention
    // For SWA layers: read entire ring buffer (cache_len positions)
    // For full layers: read all positions (or windowed if fa_window > 0)
    const int fa_window = cache.fa_window;
    const int full_win_start = (!is_swa && fa_window > 0 && kv_start > fa_window)
                                   ? (kv_start - fa_window) : 0;
    const int kv_len_raw = is_swa ? std::min(kv_start + n_tokens, cache_len)
                                  : (kv_start + n_tokens - full_win_start);
    // Pad to 256 for CUDA FA, clamped to the tensor's physical capacity
    // (kvflash pools allocate full layers below max_ctx; the slot mask keeps
    // the clamped span exact).
    const int kv_len = std::min((kv_len_raw + 255) & ~255, cache_len);

    ggml_tensor * Qfa = ggml_permute(ctx, Qcur, 0, 2, 1, 3);
    Qfa = ggml_cont(ctx, Qfa);

    const size_t cache_offset = is_swa ? 0 : (cache_k->nb[1] * (size_t)full_win_start);
    ggml_tensor * Kfa = ggml_view_3d(ctx, cache_k,
        head_dim, kv_len, n_head_kv,
        cache_k->nb[1], cache_k->nb[2], cache_offset);
    ggml_tensor * Vfa = ggml_view_3d(ctx, cache_v,
        head_dim, kv_len, n_head_kv,
        cache_v->nb[1], cache_v->nb[2], cache_offset);

    // Gemma4 uses self.scaling = 1.0 (no QK scaling) because Q/K are already
    // RMS-normed per-head. Standard 1/sqrt(head_dim) is NOT used here.
    const float kq_scale = 1.0f;
    ggml_tensor * use_mask;
    if (is_swa) {
        use_mask = attn_mask_swa;
    } else if (full_win_start > 0) {
        // View the mask starting at full_win_start column
        use_mask = ggml_view_4d(ctx, attn_mask_full,
            kv_len, n_tokens, 1, 1,
            attn_mask_full->nb[1], attn_mask_full->nb[2], attn_mask_full->nb[3],
            (size_t)full_win_start * ggml_element_size(attn_mask_full));
    } else {
        use_mask = attn_mask_full;
    }
    ggml_tensor * attn = ggml_flash_attn_ext(ctx, Qfa, Kfa, Vfa, use_mask,
                                              kq_scale, 0.0f, 0.0f);

    // Reshape to [q_dim, n_tokens] and output projection
    attn = ggml_reshape_2d(ctx, attn, q_dim, n_tokens);
    return lora_mul_mat(ctx, w.lora.get(), L.wo, attn);
}

// Build one layer of the gemma4 graph.
static ggml_tensor * build_gemma4_layer(
    ggml_context * ctx,
    ggml_cgraph * gf,
    const Gemma4Weights & w,
    Gemma4Cache & cache,
    int il,
    ggml_tensor * inp,
    ggml_tensor * positions,
    ggml_tensor * attn_mask_full,
    ggml_tensor * attn_mask_swa,
    ggml_tensor * per_layer_input,  // [n_embd_per_layer, n_tokens] or nullptr
    int kv_start,
    int n_tokens,
    int capture_idx = -1,  // >=0: write to target_feat at this capture slot
    ggml_tensor * kv_idx_full = nullptr,
    ggml_tensor * kv_idx_swa  = nullptr)
{
    const Gemma4Layer & L = w.layers[il];
    ggml_tensor * inp_f32 = graph_tensor_f32(ctx, inp);

    // Pre-attn norm
    ggml_tensor * cur = gemma4_rms_norm_mul(ctx, inp_f32, L.attn_norm, w.norm_eps);

    // Attention
    cur = build_gemma4_attn_block(ctx, gf, w, L, cache, il, cur,
                                    positions, attn_mask_full, attn_mask_swa,
                                    kv_start, n_tokens, kv_idx_full, kv_idx_swa);

    // Post-attn norm
    if (L.attn_post_norm) {
        cur = gemma4_rms_norm_mul(ctx, cur, L.attn_post_norm, w.norm_eps);
    }

    // Residual
    ggml_tensor * attn_out = ggml_add(ctx, cur, inp_f32);

    // FFN
    const bool is_moe = (L.ffn_gate_inp != nullptr && il >= w.n_layer_dense_lead);
    if (is_moe) {
        // MoE: shared expert + routed experts
        ggml_tensor * cur_normed = gemma4_rms_norm_mul(ctx, attn_out, L.ffn_norm, w.norm_eps);
        cur = build_gemma4_moe_block(ctx, attn_out, cur_normed, w, L, n_tokens);
    } else {
        // Dense FFN
        cur = gemma4_rms_norm_mul(ctx, attn_out, L.ffn_norm, w.norm_eps);
        cur = build_gemma4_dense_ffn(ctx, cur, w, L);
    }

    // FFN post-norm (applies to both dense and MoE paths)
    if (L.ffn_post_norm) {
        cur = gemma4_rms_norm_mul(ctx, cur, L.ffn_post_norm, w.norm_eps);
    }

    // Residual
    cur = ggml_add(ctx, cur, attn_out);

    // Per-layer embedding injection
    if (per_layer_input && L.per_layer_inp_gate && L.per_layer_proj) {
        ggml_tensor * pe_in = cur;
        // Gate: cur -> [n_embd_per_layer, n_tokens]
        ggml_tensor * gate = lora_mul_mat(ctx, w.lora.get(), L.per_layer_inp_gate, cur);
        gate = ggml_gelu(ctx, gate);
        // Element-wise mul with per-layer input
        gate = ggml_mul(ctx, gate, per_layer_input);
        // Project back: [n_embd_per_layer, n_tokens] -> [n_embd, n_tokens]
        ggml_tensor * proj = lora_mul_mat(ctx, w.lora.get(), L.per_layer_proj, gate);
        if (L.per_layer_post_norm) {
            proj = gemma4_rms_norm_mul(ctx, proj, L.per_layer_post_norm, w.norm_eps);
        }
        cur = ggml_add(ctx, pe_in, proj);
    }

    // Output scale
    if (L.out_scale) {
        cur = ggml_mul(ctx, cur, L.out_scale);
    }

    // Feature capture for DFlash spec-decode
    if (capture_idx >= 0 && cache.target_feat) {
        const int hidden = w.n_embd;
        const size_t elt = ggml_element_size(cache.target_feat);
        const size_t col_stride = cache.target_feat->nb[1];
        const int cap = cache.target_feat_cap;
        const int slot_start = kv_start % cap;
        const int pre_n = std::min(n_tokens, cap - slot_start);
        const int post_n = n_tokens - pre_n;

        ggml_tensor * cur_2d = ggml_reshape_2d(ctx, cur, hidden, n_tokens);

        // First slice: [slot_start..slot_start+pre_n) in the ring.
        {
            const size_t offset =
                (size_t)slot_start * col_stride +
                (size_t)capture_idx * hidden * elt;
            ggml_tensor * slot = ggml_view_2d(ctx, cache.target_feat,
                hidden, pre_n, col_stride, offset);
            ggml_tensor * src = ggml_view_2d(ctx, cur_2d,
                hidden, pre_n, cur_2d->nb[1], 0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, src, slot));
        }

        // Second slice: wrap-around at [0..post_n) if needed.
        if (post_n > 0) {
            const size_t offset =
                (size_t)capture_idx * hidden * elt;
            ggml_tensor * slot = ggml_view_2d(ctx, cache.target_feat,
                hidden, post_n, col_stride, offset);
            ggml_tensor * src = ggml_view_2d(ctx, cur_2d,
                hidden, post_n, cur_2d->nb[1],
                (size_t)pre_n * cur_2d->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, src, slot));
        }
    }

    return cur;
}

// Helper: get a 2D slice from a 3D tensor along ne[2] (same as llama.cpp ggml_view_2d_slice).
static ggml_tensor * gemma4_view_2d_slice(ggml_context * ctx, ggml_tensor * x, int idx) {
    return ggml_view_2d(ctx, x, x->ne[0], x->ne[1],
                        ggml_row_size(x->type, x->ne[0]),
                        (size_t)idx * x->ne[0] * x->ne[1] * ggml_element_size(x));
}

static ggml_tensor * build_gemma4_per_layer_input(
    ggml_context * ctx,
    const Gemma4Weights & w,
    ggml_tensor * embed,
    ggml_tensor * token_ids,
    int n_tokens,
    int layer_idx) {
    if (!token_ids || !w.per_layer_tok_embd || !w.per_layer_model_proj ||
        !w.per_layer_proj_norm || w.n_embd_per_layer <= 0) {
        return nullptr;
    }
    const int D = w.n_embd_per_layer;
    const size_t elt_norm = ggml_element_size(w.per_layer_proj_norm);
    const int64_t tok_blck = ggml_blck_size(w.per_layer_tok_embd->type);

    ggml_tensor * inp_pl = nullptr;
    if (tok_blck <= 1 || (D % tok_blck) == 0) {
        const size_t tok_off =
            (size_t)layer_idx * ggml_row_size(w.per_layer_tok_embd->type, D);
        ggml_tensor * tok_embd_layer = ggml_view_2d(
            ctx, w.per_layer_tok_embd, D, w.n_vocab,
            w.per_layer_tok_embd->nb[1], tok_off);
        inp_pl = ggml_get_rows(ctx, tok_embd_layer, token_ids);
    } else {
        ggml_tensor * all_pl = ggml_get_rows(ctx, w.per_layer_tok_embd, token_ids);
        inp_pl = ggml_view_2d(
            ctx, all_pl, D, n_tokens,
            all_pl->nb[1],
            (size_t)layer_idx * (size_t)D * ggml_element_size(all_pl));
    }
    inp_pl = ggml_scale(ctx, inp_pl, std::sqrt((float)D));

    ggml_tensor * proj_w_layer = ggml_view_2d(
        ctx, w.per_layer_model_proj, w.n_embd, D,
        w.per_layer_model_proj->nb[1],
        (size_t)layer_idx * D * w.per_layer_model_proj->nb[1]);
    ggml_tensor * embed_f32 = (embed->type == GGML_TYPE_F32)
        ? embed : ggml_cast(ctx, embed, GGML_TYPE_F32);
    ggml_tensor * proj = ggml_mul_mat(ctx, proj_w_layer, embed_f32);
    if (w.lora && !w.lora->empty()) {
        auto it = w.lora->by_tensor.find(w.per_layer_model_proj);
        if (it != w.lora->by_tensor.end()) {
            for (const LoraWeightEntry & entry : it->second) {
                if (entry.scale == 0.0f) continue;
                ggml_tensor * b_layer = ggml_view_2d(
                    ctx, entry.b, entry.b->ne[0], D,
                    entry.b->nb[1],
                    (size_t)layer_idx * (size_t)D * entry.b->nb[1]);
                ggml_tensor * delta = ggml_mul_mat(ctx, entry.a, embed_f32);
                delta = ggml_mul_mat(ctx, b_layer, delta);
                if (entry.scale != 1.0f) {
                    delta = ggml_scale(ctx, delta, entry.scale);
                }
                proj = ggml_add(ctx, proj, delta);
            }
        }
    }
    proj = ggml_scale(ctx, proj, 1.0f / std::sqrt((float)w.n_embd));
    proj = ggml_rms_norm(ctx, rms_norm_input_f32(ctx, proj), w.norm_eps);
    ggml_tensor * norm_w = ggml_view_1d(
        ctx, w.per_layer_proj_norm, D, (size_t)layer_idx * D * elt_norm);
    proj = ggml_mul(ctx, proj, norm_w);

    ggml_tensor * per_layer = ggml_add(ctx, proj, inp_pl);
    return ggml_scale(ctx, per_layer, 1.0f / std::sqrt(2.0f));
}

void gemma4_layer_step_graph_free(Gemma4LayerStepGraph & sg) {
    if (sg.ctx) {
        ggml_free(sg.ctx);
        sg.ctx = nullptr;
    }
    sg.gf = nullptr;
    sg.positions = nullptr;
    sg.token_ids = nullptr;
    sg.attn_mask_full = nullptr;
    sg.attn_mask_swa = nullptr;
    sg.kv_idx_full = nullptr;
    sg.kv_idx_swa = nullptr;
}

void gemma4_layer_step_graph_destroy(Gemma4LayerStepGraph & sg) {
    if (sg.alloc) {
        ggml_gallocr_free(sg.alloc);
        sg.alloc = nullptr;
    }
    gemma4_layer_step_graph_free(sg);
}

bool build_gemma4_layer_step(
    Gemma4LayerStepGraph & sg,
    const Gemma4Weights &  w,
    Gemma4Cache &          cache,
    ggml_backend_t         backend,
    int                    layer_idx,
    ggml_tensor *          act_in,
    ggml_tensor *          orig_embed,
    ggml_tensor *          act_out,
    int                    chunk_start,
    int                    n_tokens,
    int                    kv_start,
    const KvFlashPager *   kvflash) {
    gemma4_layer_step_graph_free(sg);
    if (layer_idx < 0 || layer_idx >= w.n_layer) return false;
    if (kvflash && cache.fa_window > 0) return false;

    const size_t lora_nodes = (size_t)lora_extra_graph_nodes(w.lora.get()) +
        (size_t)(w.lora ? w.lora->count_for(w.per_layer_model_proj) * 2 : 0);
    const size_t graph_cap = 16384 + lora_nodes;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * graph_cap +
                  ggml_graph_overhead_custom(graph_cap, false) + 16 * 1024 * 1024;
    ip.no_alloc = true;
    sg.ctx = ggml_init(ip);
    if (!sg.ctx) return false;
    sg.gf = ggml_new_graph_custom(sg.ctx, graph_cap, false);

    ggml_tensor * inp = ggml_view_2d(
        sg.ctx, act_in, w.n_embd, n_tokens,
        act_in->nb[1], (size_t)chunk_start * act_in->nb[1]);
    ggml_set_input(inp);

    ggml_tensor * embed = ggml_view_2d(
        sg.ctx, orig_embed, w.n_embd, n_tokens,
        orig_embed->nb[1], (size_t)chunk_start * orig_embed->nb[1]);
    ggml_set_input(embed);

    sg.positions = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(sg.positions);

    sg.token_ids = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(sg.token_ids);

    int full_cap = cache.max_ctx;
    for (int il = 0; il < (int)cache.k.size(); ++il) {
        if (cache.k[(size_t)il] && !gemma4_is_swa_layer(w, il)) {
            full_cap = (int)cache.k[(size_t)il]->ne[1];
            break;
        }
    }
    const int kv_len_raw = kv_start + n_tokens;
    const int kv_len_padded = std::min((kv_len_raw + 255) & ~255, full_cap);
    sg.attn_mask_full = ggml_new_tensor_4d(
        sg.ctx, GGML_TYPE_F32, kv_len_padded, n_tokens, 1, 1);
    ggml_set_input(sg.attn_mask_full);
    ggml_tensor * mask_full_f16 = ggml_cast(sg.ctx, sg.attn_mask_full, GGML_TYPE_F16);

    const int swa_size = cache.swa_size;
    if (swa_size <= 0) return false;
    const int swa_len_raw = std::min(kv_start + n_tokens, swa_size);
    const int swa_len_padded = (swa_len_raw + 255) & ~255;
    sg.attn_mask_swa = ggml_new_tensor_4d(
        sg.ctx, GGML_TYPE_F32, swa_len_padded, n_tokens, 1, 1);
    ggml_set_input(sg.attn_mask_swa);
    ggml_tensor * mask_swa_f16 = ggml_cast(sg.ctx, sg.attn_mask_swa, GGML_TYPE_F16);

    sg.kv_idx_full = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(sg.kv_idx_full);
    sg.kv_idx_swa = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(sg.kv_idx_swa);

    ggml_tensor * pl_input = build_gemma4_per_layer_input(
        sg.ctx, w, embed, sg.token_ids, n_tokens, layer_idx);
    ggml_tensor * layer_out = build_gemma4_layer(
        sg.ctx, sg.gf, w, cache, layer_idx, inp, sg.positions,
        mask_full_f16, mask_swa_f16, pl_input, kv_start, n_tokens,
        /*capture_idx=*/-1, sg.kv_idx_full, sg.kv_idx_swa);
    if (!layer_out) return false;

    ggml_tensor * out_view = ggml_view_2d(
        sg.ctx, act_out, w.n_embd, n_tokens,
        act_out->nb[1], (size_t)chunk_start * act_out->nb[1]);
    ggml_build_forward_expand(sg.gf, ggml_cpy(sg.ctx, layer_out, out_view));

    if (!sg.alloc) {
        sg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    }
    return ggml_gallocr_alloc_graph(sg.alloc, sg.gf);
}

bool compute_gemma4_split_projection(
    ggml_backend_t          backend,
    const Gemma4Weights &   w,
    ggml_tensor *           act,
    int                     token_offset,
    int                     n_tokens,
    std::vector<int32_t> *  out_argmax,
    std::vector<float> *    out_logits) {
    const size_t out_lora_nodes = (size_t)lora_extra_graph_nodes_for(w.lora.get(), w.output);
    const size_t graph_cap = 1024 + out_lora_nodes;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (64 + out_lora_nodes) +
                  ggml_graph_overhead_custom(graph_cap, false) + 1024 * 1024;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, graph_cap, false);

    ggml_tensor * act_view = ggml_view_2d(
        ctx, act, w.n_embd, n_tokens, act->nb[1],
        (size_t)token_offset * act->nb[1]);
    ggml_tensor * cur = gemma4_rms_norm_mul(ctx, act_view, w.out_norm, w.norm_eps);
    cur = lora_mul_mat(ctx, w.lora.get(), w.output, cur);
    if (w.final_logit_softcap > 0.0f) {
        cur = ggml_scale(ctx, cur, 1.0f / w.final_logit_softcap);
        cur = ggml_tanh(ctx, cur);
        cur = ggml_scale(ctx, cur, w.final_logit_softcap);
    }
    ggml_tensor * logits = cur;
    ggml_tensor * argmax = nullptr;
    if (out_logits) {
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);
    }
    if (out_argmax) {
        argmax = ggml_argmax(ctx, logits);
        ggml_set_output(argmax);
        ggml_build_forward_expand(gf, argmax);
    }

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf)) {
        if (alloc) ggml_gallocr_free(alloc);
        ggml_free(ctx);
        return false;
    }
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        return false;
    }
    if (out_argmax) {
        out_argmax->resize((size_t)n_tokens);
        ggml_backend_tensor_get(argmax, out_argmax->data(), 0,
                                sizeof(int32_t) * (size_t)n_tokens);
    }
    if (out_logits) {
        out_logits->resize((size_t)w.n_vocab * (size_t)n_tokens);
        ggml_backend_tensor_get(logits, out_logits->data(), 0,
                                sizeof(float) * (size_t)w.n_vocab * (size_t)n_tokens);
    }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return true;
}


bool gemma4_step(
    ggml_backend_t          backend,
    const Gemma4Weights &   w,
    Gemma4Cache &           cache,
    const float *           embed,
    const int32_t *         token_ids,
    int                     n_tokens,
    int                     kv_start,
    std::vector<float> &    out_logits,
    const KvFlashPager *    kvflash)
{
    if (kvflash && cache.fa_window > 0) {
        std::fprintf(stderr, "gemma4_step: kvflash and fa_window are mutually "
                             "exclusive full-attention policies\n");
        return false;
    }
    // Allocate graph context. Persistent thread_local arena: rebuilt graphs
    // land at identical addresses every step, so the ggml-cuda CUDA-graph
    // cache (keyed on nodes[0], memcmps node properties) can replay the
    // captured graph instead of re-launching every kernel per token.
    const size_t lora_extra = static_cast<size_t>(lora_extra_graph_nodes(w.lora.get()));
    const size_t n_nodes = 16384 + lora_extra;
    const size_t arena_size = ggml_tensor_overhead() * n_nodes + ggml_graph_overhead_custom(n_nodes, false) + 16 * 1024 * 1024;
    static thread_local std::vector<uint8_t> g_arena;
    if (g_arena.size() < arena_size) g_arena.resize(arena_size);
    ggml_init_params ip{};
    ip.mem_size = arena_size;
    ip.mem_buffer = g_arena.data();
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, false);

    // Input tensors
    ggml_tensor * ie = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, n_tokens);
    ggml_set_input(ie);
    ggml_tensor * pp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(pp);

    // K/V append row indices (set_rows path; data-only per step -> stable
    // node properties -> CUDA-graph replay). LUCE_GEMMA4_NO_KVPAD=1 restores
    // the legacy offset-view cpy append.
    static const bool g_no_kvpad = (std::getenv("LUCE_GEMMA4_NO_KVPAD") != nullptr);
    ggml_tensor * kvi_full = nullptr, * kvi_swa = nullptr;
    if (!g_no_kvpad) {
        kvi_full = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(kvi_full);
        kvi_swa = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(kvi_swa);
    }

    // Token IDs input (for per-layer embedding lookup)
    ggml_tensor * tok_ids = nullptr;
    if (token_ids && w.per_layer_tok_embd && w.per_layer_model_proj && w.n_embd_per_layer > 0) {
        tok_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(tok_ids);
    }

    // Attention masks (full + SWA)
    // Full-attention mask: covers all positions [0, kv_start+n_tokens),
    // clamped to the full-layer tensor capacity (pool-sized under kvflash) —
    // must agree with the FA span clamp in build_gemma4_attn_block.
    int full_cap = cache.max_ctx;
    for (int il = 0; il < (int)cache.k.size(); ++il) {
        if (cache.k[(size_t)il] && !gemma4_is_swa_layer(w, il)) {
            full_cap = (int)cache.k[(size_t)il]->ne[1];
            break;
        }
    }
    const int kv_len_raw = kv_start + n_tokens;
    const int kv_len_padded = std::min((kv_len_raw + 255) & ~255, full_cap);
    ggml_tensor * mk_full = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kv_len_padded, n_tokens, 1, 1);
    ggml_set_input(mk_full);
    ggml_tensor * mk_full_f16 = ggml_cast(ctx, mk_full, GGML_TYPE_F16);

    // SWA mask: covers the ring buffer [0, swa_size) with ring-buffer indexing
    const int swa_size = cache.swa_size;
    const int swa_len_raw = std::min(kv_start + n_tokens, swa_size);
    const int swa_len_padded = (swa_len_raw + 255) & ~255;
    ggml_tensor * mk_swa = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, swa_len_padded, n_tokens, 1, 1);
    ggml_set_input(mk_swa);
    ggml_tensor * mk_swa_f16 = ggml_cast(ctx, mk_swa, GGML_TYPE_F16);

    // Per-layer embedding computation (reference: gemma4-iswa.cpp build_inp_per_layer + project_per_layer_inputs)
    ggml_tensor * per_layer_all = nullptr;  // final shape: [n_embd_per_layer, n_tokens, n_layer]
    if (tok_ids) {
        const int D = w.n_embd_per_layer;
        const int L = w.n_layer;

        // 1. Token per-layer embedding lookup + scale
        //    get_rows(per_layer_tok_embd[D*L, n_vocab], tok_ids) → [D*L, n_tokens]
        ggml_tensor * inp_pl = ggml_get_rows(ctx, w.per_layer_tok_embd, tok_ids);
        inp_pl = ggml_reshape_3d(ctx, inp_pl, D, L, n_tokens);  // [D, L, n_tokens]
        inp_pl = ggml_scale(ctx, inp_pl, std::sqrt((float)D));

        // 2. Project main embedding through per_layer_model_proj
        //    mul_mat(per_layer_model_proj[n_embd, D*L], ie[n_embd, n_tokens]) → [D*L, n_tokens]
        ggml_tensor * proj = lora_mul_mat(ctx, w.lora.get(), w.per_layer_model_proj, ie);
        proj = ggml_scale(ctx, proj, 1.0f / std::sqrt((float)w.n_embd));
        proj = ggml_reshape_3d(ctx, proj, D, L, n_tokens);  // [D, L, n_tokens]

        // 3. RMS norm on projection (normalizes over ne[0]=D for each (layer, token))
        proj = ggml_rms_norm(ctx, rms_norm_input_f32(ctx, proj), w.norm_eps);
        // Reshape norm weight from [D*L] to [D, L] for broadcast mul over n_tokens
        ggml_tensor * norm_w = ggml_reshape_2d(ctx, w.per_layer_proj_norm, D, L);
        proj = ggml_mul(ctx, proj, norm_w);

        // 4. Add token embedding + projection, scale by 1/sqrt(2)
        per_layer_all = ggml_add(ctx, proj, inp_pl);
        per_layer_all = ggml_scale(ctx, per_layer_all, 1.0f / std::sqrt(2.0f));

        // 5. Permute to [D, n_tokens, L] for easy per-layer slicing
        per_layer_all = ggml_cont(ctx, ggml_permute(ctx, per_layer_all, 0, 2, 1, 3));
    }

    // Build the graph
    ggml_tensor * cur = ie;  // [n_embd, n_tokens] already scaled by sqrt(n_embd) in caller

    for (int il = 0; il < w.n_layer; ++il) {
        ggml_tensor * pl_input = nullptr;
        if (per_layer_all) {
            // Slice [n_embd_per_layer, n_tokens] for this layer
            pl_input = gemma4_view_2d_slice(ctx, per_layer_all, il);
        }
        // Determine capture index for this layer (-1 if not a capture layer)
        int cap_idx = -1;
        if (cache.target_feat) {
            for (int k = 0; k < cache.n_capture_layers; k++) {
                if (cache.capture_layer_ids[k] == il) { cap_idx = k; break; }
            }
        }
        cur = build_gemma4_layer(ctx, gf, w, cache, il, cur, pp,
                                   mk_full_f16, mk_swa_f16, pl_input,
                                   kv_start, n_tokens, cap_idx,
                                   kvi_full, kvi_swa);
    }

    // Final norm
    cur = gemma4_rms_norm_mul(ctx, cur, w.out_norm, w.norm_eps);

    // Extract last token only for logits
    if (n_tokens > 1) {
        cur = ggml_view_2d(ctx, cur, w.n_embd, 1,
                            cur->nb[1],
                            (size_t)(n_tokens - 1) * cur->nb[1]);
    }

    // lm_head
    cur = lora_mul_mat(ctx, w.lora.get(), w.output, cur);  // [n_vocab, 1]

    // Logit softcapping
    if (w.final_logit_softcap > 0.0f) {
        cur = ggml_scale(ctx, cur, 1.0f / w.final_logit_softcap);
        cur = ggml_tanh(ctx, cur);
        cur = ggml_scale(ctx, cur, w.final_logit_softcap);
    }

    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    // Allocate
    static ggml_gallocr_t galloc = nullptr;
    if (!galloc) galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        std::fprintf(stderr, "gemma4_step: gallocr_alloc_graph failed\n");
        ggml_free(ctx);
        return false;
    }

    // Set input data
    ggml_backend_tensor_set(ie, embed, 0, ggml_nbytes(ie));
    std::vector<int32_t> pos((size_t)n_tokens);
    for (int i = 0; i < n_tokens; ++i) pos[i] = kv_start + i;
    ggml_backend_tensor_set(pp, pos.data(), 0, ggml_nbytes(pp));
    if (!kvi_full && kvflash) {
        std::fprintf(stderr, "gemma4_step: kvflash requires the set_rows path "
                             "(LUCE_GEMMA4_NO_KVPAD is incompatible)\n");
        ggml_free(ctx);
        return false;
    }
    std::vector<float> kvf_mfull;  // slot-space full mask (kvflash)
    if (kvi_full) {
        // Full layers append at the absolute position (or the kvflash pool
        // slot); SWA layers at the ring slot. Per-token modular indices also
        // land chunks that cross the ring wrap boundary correctly (the
        // offset-view path wrote one contiguous block).
        if (kvflash) {
            // Rows + slot-space full mask in one pass (shared helper; the
            // mask is uploaded below where the legacy path builds its own).
            std::vector<int32_t> rows;
            if (!kvflash_fill_rows_and_masks(*kvflash, kv_start, n_tokens,
                                             kv_len_padded, /*swa_window=*/0,
                                             rows, &kvf_mfull, nullptr)) {
                ggml_free(ctx);
                return false;
            }
            ggml_backend_tensor_set(kvi_full, rows.data(), 0, ggml_nbytes(kvi_full));
        } else {
            ggml_backend_tensor_set(kvi_full, pos.data(), 0, ggml_nbytes(kvi_full));
        }
        GGML_ASSERT(swa_size > 0);
        std::vector<int32_t> ring((size_t)n_tokens);
        for (int i = 0; i < n_tokens; ++i) ring[i] = (kv_start + i) % swa_size;
        ggml_backend_tensor_set(kvi_swa, ring.data(), 0, ggml_nbytes(kvi_swa));
    }

    // Set token IDs for per-layer embedding
    if (tok_ids && token_ids) {
        ggml_backend_tensor_set(tok_ids, token_ids, 0, (size_t)n_tokens * sizeof(int32_t));
    }

    // Causal mask (full attention) — padded positions are masked with -inf.
    // kvflash: SLOT-space mask already built alongside the append rows.
    std::vector<float> mfull;
    if (kvflash) {
        mfull = std::move(kvf_mfull);
    } else {
        mfull.assign((size_t)kv_len_padded * n_tokens, -INFINITY);
        for (int q = 0; q < n_tokens; ++q) {
            const int abs_q = kv_start + q;
            for (int k = 0; k <= abs_q && k < kv_len_raw; ++k) {
                mfull[(size_t)q * kv_len_padded + k] = 0.0f;
            }
        }
    }
    ggml_backend_tensor_set(mk_full, mfull.data(), 0, ggml_nbytes(mk_full));

    // SWA ring-buffer mask — maps cache indices to absolute positions
    const int W = w.sliding_window;
    std::vector<float> mswa((size_t)swa_len_padded * n_tokens, -INFINITY);
    for (int q = 0; q < n_tokens; ++q) {
        const int abs_q = kv_start + q;
        const int win_lo = std::max(0, abs_q - W + 1);
        // The ring buffer stores the most recent min(abs_q+1, swa_size) entries.
        // Cache slot j holds absolute position: depends on how many tokens written.
        const int total_written = abs_q + 1;  // positions [0..abs_q] written so far
        GGML_ASSERT(swa_size > 0 && "SWA branch entered with uninitialised cache.swa_size");
        for (int abs_k = win_lo; abs_k <= abs_q; ++abs_k) {
            // Map absolute position to ring-buffer slot
            const int slot = abs_k % swa_size;
            if (slot < swa_len_raw) {
                mswa[(size_t)q * swa_len_padded + slot] = 0.0f;
            }
        }
        (void)total_written;
    }
    ggml_backend_tensor_set(mk_swa, mswa.data(), 0, ggml_nbytes(mk_swa));

    // Compute
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "gemma4_step: graph_compute failed\n");
        ggml_free(ctx);
        return false;
    }

    // Read logits
    out_logits.resize((size_t)w.n_vocab);
    ggml_backend_tensor_get(cur, out_logits.data(), 0,
                             out_logits.size() * sizeof(float));

    cache.cur_pos = kv_len_raw;
    ggml_free(ctx);
    return true;
}

// ── gemma4_verify_batch ─────────────────────────────────────────────────
// Like gemma4_step but returns argmax for ALL token positions (not just last).

bool gemma4_verify_batch(
    ggml_backend_t          backend,
    const Gemma4Weights &   w,
    Gemma4Cache &           cache,
    const float *           embed,
    const int32_t *         token_ids,
    int                     n_tokens,
    int                     kv_start,
    std::vector<int32_t> &  out_argmax,
    const KvFlashPager *    kvflash)
{
    if (kvflash && cache.fa_window > 0) {
        std::fprintf(stderr, "gemma4_verify_batch: kvflash and fa_window are "
                             "mutually exclusive\n");
        return false;
    }
    const size_t lora_extra = static_cast<size_t>(lora_extra_graph_nodes(w.lora.get()));
    const size_t n_nodes = 16384 + lora_extra;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * n_nodes + ggml_graph_overhead_custom(n_nodes, false) + 16 * 1024 * 1024;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, false);

    // Input tensors
    ggml_tensor * ie = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, n_tokens);
    ggml_set_input(ie);
    ggml_tensor * pp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(pp);

    // Token IDs for per-layer embedding
    ggml_tensor * tok_ids = nullptr;
    if (token_ids && w.per_layer_tok_embd && w.per_layer_model_proj && w.n_embd_per_layer > 0) {
        tok_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(tok_ids);
    }

    // kvflash: full-layer writes must go through set_rows to land in pool
    // slots; SWA ring rows ride the same mechanism (pos % swa_size).
    ggml_tensor * kvi_full = nullptr, * kvi_swa = nullptr;
    if (kvflash) {
        kvi_full = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(kvi_full);
        kvi_swa = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(kvi_swa);
    }

    // Attention masks (padded; full width clamps to the full-layer tensor
    // capacity, which is pool-sized under kvflash — must agree with the FA
    // span clamp in build_gemma4_attn_block)
    int full_cap = cache.max_ctx;
    for (int il = 0; il < (int)cache.k.size(); ++il) {
        if (cache.k[(size_t)il] && !gemma4_is_swa_layer(w, il)) {
            full_cap = (int)cache.k[(size_t)il]->ne[1];
            break;
        }
    }
    const int kv_len_raw = kv_start + n_tokens;
    const int kv_len_padded = std::min((kv_len_raw + 255) & ~255, full_cap);
    ggml_tensor * mk_full = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kv_len_padded, n_tokens, 1, 1);
    ggml_set_input(mk_full);
    ggml_tensor * mk_full_f16 = ggml_cast(ctx, mk_full, GGML_TYPE_F16);

    // SWA mask: ring-buffer sized
    const int swa_size = cache.swa_size;
    const int swa_len_raw = std::min(kv_start + n_tokens, swa_size);
    const int swa_len_padded = (swa_len_raw + 255) & ~255;
    ggml_tensor * mk_swa = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, swa_len_padded, n_tokens, 1, 1);
    ggml_set_input(mk_swa);
    ggml_tensor * mk_swa_f16 = ggml_cast(ctx, mk_swa, GGML_TYPE_F16);

    // Per-layer embedding computation (same as gemma4_step)
    ggml_tensor * per_layer_all = nullptr;
    if (tok_ids) {
        const int D = w.n_embd_per_layer;
        const int L = w.n_layer;
        ggml_tensor * inp_pl = ggml_get_rows(ctx, w.per_layer_tok_embd, tok_ids);
        inp_pl = ggml_reshape_3d(ctx, inp_pl, D, L, n_tokens);
        inp_pl = ggml_scale(ctx, inp_pl, std::sqrt((float)D));
        ggml_tensor * proj = lora_mul_mat(ctx, w.lora.get(), w.per_layer_model_proj, ie);
        proj = ggml_scale(ctx, proj, 1.0f / std::sqrt((float)w.n_embd));
        proj = ggml_reshape_3d(ctx, proj, D, L, n_tokens);
        proj = ggml_rms_norm(ctx, rms_norm_input_f32(ctx, proj), w.norm_eps);
        ggml_tensor * norm_w = ggml_reshape_2d(ctx, w.per_layer_proj_norm, D, L);
        proj = ggml_mul(ctx, proj, norm_w);
        per_layer_all = ggml_add(ctx, proj, inp_pl);
        per_layer_all = ggml_scale(ctx, per_layer_all, 1.0f / std::sqrt(2.0f));
        per_layer_all = ggml_cont(ctx, ggml_permute(ctx, per_layer_all, 0, 2, 1, 3));
    }

    // Build graph (all layers)
    ggml_tensor * cur = ie;
    for (int il = 0; il < w.n_layer; ++il) {
        ggml_tensor * pl_input = nullptr;
        if (per_layer_all) {
            pl_input = gemma4_view_2d_slice(ctx, per_layer_all, il);
        }
        int cap_idx = -1;
        if (cache.target_feat) {
            for (int k = 0; k < cache.n_capture_layers; k++) {
                if (cache.capture_layer_ids[k] == il) { cap_idx = k; break; }
            }
        }
        cur = build_gemma4_layer(ctx, gf, w, cache, il, cur, pp,
                                   mk_full_f16, mk_swa_f16, pl_input,
                                   kv_start, n_tokens, cap_idx,
                                   kvi_full, kvi_swa);
    }

    // Final norm
    cur = gemma4_rms_norm_mul(ctx, cur, w.out_norm, w.norm_eps);

    // lm_head for ALL tokens (no slicing)
    cur = lora_mul_mat(ctx, w.lora.get(), w.output, cur);  // [n_vocab, n_tokens]

    // Logit softcapping
    if (w.final_logit_softcap > 0.0f) {
        cur = ggml_scale(ctx, cur, 1.0f / w.final_logit_softcap);
        cur = ggml_tanh(ctx, cur);
        cur = ggml_scale(ctx, cur, w.final_logit_softcap);
    }

    // Argmax per token
    cur = ggml_argmax(ctx, cur);  // [n_tokens]
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    // Allocate
    static ggml_gallocr_t galloc_verify = nullptr;
    if (!galloc_verify) galloc_verify = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(galloc_verify, gf)) {
        std::fprintf(stderr, "gemma4_verify_batch: gallocr_alloc_graph failed\n");
        ggml_free(ctx);
        return false;
    }

    // Set inputs
    ggml_backend_tensor_set(ie, embed, 0, ggml_nbytes(ie));
    std::vector<int32_t> pos((size_t)n_tokens);
    for (int i = 0; i < n_tokens; ++i) pos[i] = kv_start + i;
    ggml_backend_tensor_set(pp, pos.data(), 0, ggml_nbytes(pp));

    if (tok_ids && token_ids) {
        ggml_backend_tensor_set(tok_ids, token_ids, 0, (size_t)n_tokens * sizeof(int32_t));
    }

    // Masks (kvflash: slot-space full mask + slot rows via the shared helper)
    std::vector<float> mfull;
    if (kvflash) {
        std::vector<int32_t> rows;
        if (!kvflash_fill_rows_and_masks(*kvflash, kv_start, n_tokens,
                                         kv_len_padded, /*swa_window=*/0,
                                         rows, &mfull, nullptr)) {
            ggml_free(ctx);
            return false;
        }
        ggml_backend_tensor_set(kvi_full, rows.data(), 0, ggml_nbytes(kvi_full));
        std::vector<int32_t> ring((size_t)n_tokens);
        for (int i = 0; i < n_tokens; ++i) ring[(size_t)i] = (kv_start + i) % swa_size;
        ggml_backend_tensor_set(kvi_swa, ring.data(), 0, ggml_nbytes(kvi_swa));
    } else {
        mfull.assign((size_t)kv_len_padded * n_tokens, -INFINITY);
        for (int q = 0; q < n_tokens; ++q) {
            const int abs_q = kv_start + q;
            for (int k = 0; k <= abs_q && k < kv_len_raw; ++k) {
                mfull[(size_t)q * kv_len_padded + k] = 0.0f;
            }
        }
    }
    ggml_backend_tensor_set(mk_full, mfull.data(), 0, ggml_nbytes(mk_full));

    // SWA ring-buffer mask
    const int W = w.sliding_window;
    std::vector<float> mswa((size_t)swa_len_padded * n_tokens, -INFINITY);
    for (int q = 0; q < n_tokens; ++q) {
        const int abs_q = kv_start + q;
        const int win_lo = std::max(0, abs_q - W + 1);
        for (int abs_k = win_lo; abs_k <= abs_q; ++abs_k) {
            const int slot = abs_k % swa_size;
            if (slot < swa_len_raw) {
                mswa[(size_t)q * swa_len_padded + slot] = 0.0f;
            }
        }
    }
    ggml_backend_tensor_set(mk_swa, mswa.data(), 0, ggml_nbytes(mk_swa));

    // Compute
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "gemma4_verify_batch: graph_compute failed\n");
        ggml_free(ctx);
        return false;
    }

    // Read argmax
    out_argmax.resize(n_tokens);
    ggml_backend_tensor_get(cur, out_argmax.data(), 0, sizeof(int32_t) * n_tokens);

    cache.cur_pos = kv_len_raw;
    ggml_free(ctx);
    return true;
}

// ── gemma4_project_hidden ───────────────────────────────────────────────
// Runs out_norm + lm_head + softcap + argmax on external hidden states.

bool gemma4_project_hidden(
    ggml_backend_t          backend,
    const Gemma4Weights &   w,
    const float *           hidden,
    int                     n_tokens,
    std::vector<int32_t> &  out_tokens)
{
    const int proj_graph_cap =
        GGML_DEFAULT_GRAPH_SIZE + lora_extra_graph_nodes_for(w.lora.get(), w.output);
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 64 +
                  lora_extra_meta_bytes_for(w.lora.get(), w.output) +
                  ggml_graph_overhead_custom((size_t)proj_graph_cap, false) +
                  1024 * 1024;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, (size_t)proj_graph_cap, false);

    // Input: hidden states [n_embd, n_tokens]
    // NOTE: The DFlash draft model already applies its own final RMSNorm,
    // so we skip the target's out_norm and go directly to lm_head.
    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, n_tokens);
    ggml_set_input(inp);

    // lm_head (skip out_norm — draft already normalized)
    ggml_tensor * cur = lora_mul_mat(ctx, w.lora.get(), w.output, inp);  // [n_vocab, n_tokens]

    // Logit softcapping
    if (w.final_logit_softcap > 0.0f) {
        cur = ggml_scale(ctx, cur, 1.0f / w.final_logit_softcap);
        cur = ggml_tanh(ctx, cur);
        cur = ggml_scale(ctx, cur, w.final_logit_softcap);
    }

    // Argmax
    cur = ggml_argmax(ctx, cur);  // [n_tokens]
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    // Allocate
    static ggml_gallocr_t galloc_proj = nullptr;
    if (!galloc_proj) galloc_proj = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(galloc_proj, gf)) {
        std::fprintf(stderr, "gemma4_project_hidden: gallocr_alloc_graph failed\n");
        ggml_free(ctx);
        return false;
    }

    // Set input
    ggml_backend_tensor_set(inp, hidden, 0, sizeof(float) * (size_t)n_tokens * w.n_embd);

    // Compute
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "gemma4_project_hidden: graph_compute failed\n");
        ggml_free(ctx);
        return false;
    }

    // Read result
    out_tokens.resize(n_tokens);
    ggml_backend_tensor_get(cur, out_tokens.data(), 0, sizeof(int32_t) * n_tokens);

    ggml_free(ctx);
    return true;
}

}  // namespace luce::common

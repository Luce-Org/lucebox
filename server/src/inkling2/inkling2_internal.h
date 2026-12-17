// Inkling 2 / Inkling 2 Mini (`inkling2_loop` / `inkling2`) internal weight layout.
//
// Native Lucebox loader & graph representation: no llama_model / libllama.
// Supports:
//   - Looped middle core (24 physical layers -> 48 effective layer visits)
//   - Load-time fused attention projections (Q|K|V|Gate|R|Sink on SWA pass 0,
//     Q|Gate|R|Sink on all passes, K|k_conv_proj and V|v_conv_proj on global)
//   - Load-time merged loop controller gain|forget weights
//   - Dual-GPU R9700 + Strix Halo dynamic parallel expert split (74/26 default
//     for T>=2 verify + zero-hop R9700-only fast path for T=1),
//     79/21 LM-head split, and Split-KV Global Attention offload
//   - Native bundled DSpark speculator loaded straight from `mtp.safetensors`
//     with pre-folded `lm_head @ hidden_out` weights.

#pragma once

#include "internal.h"
#include "common/lora.h"
#include "ggml-cuda.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace luce::common {

// Physical layer weights (24 physical layers in Inkling 2 Mini).
struct Inkling2Layer {
    bool is_swa = true;

    // Input norms
    ggml_tensor * attn_norm       = nullptr; // SWA: [n_embd] F32
    ggml_tensor * attn_q_inp_norm = nullptr; // Global: [n_embd] F32
    ggml_tensor * attn_k_inp_norm = nullptr; // Global: [n_embd] F32
    ggml_tensor * attn_v_inp_norm = nullptr; // Global: [n_embd] F32
    ggml_tensor * attn_qkv_norm   = nullptr; // Derived global: stacked [n_embd, 3] F32

    // Attention projections (raw from GGUF, Q8_0)
    ggml_tensor * wq              = nullptr; // [n_embd, Hq*D]
    ggml_tensor * wk              = nullptr; // [n_embd, Hk*D]
    ggml_tensor * wv              = nullptr; // [n_embd, Hk*D]
    ggml_tensor * wqkv_gate       = nullptr; // [n_embd, Hq*D]
    ggml_tensor * attn_rel        = nullptr; // [n_embd, d_rel*Hq]
    ggml_tensor * attn_sink_proj  = nullptr; // [n_embd, Hq]
    ggml_tensor * wo              = nullptr; // [Hq*D, n_embd]
    ggml_tensor * attn_k_conv_proj = nullptr; // Global: [n_embd, 4*Hk]
    ggml_tensor * attn_v_conv_proj = nullptr; // Global: [n_embd, 4*Hk]

    // Load-time fused attention projections (same Q8_0 rows concatenated contiguously!):
    //   wqgrs:  [n_embd, Hq*D + Hq*D + d_rel*Hq + Hq] (Q | Gate | R | Sink) — all layers!
    //   wqkvgrs:[n_embd, Hq*D + Hk*D + Hk*D + Hq*D + d_rel*Hq + Hq] — SWA layers (Pass 0 / single input)!
    //   wk_dyn: [n_embd, Hk*D + 4*Hk] — Global layers (K | k_conv_proj)!
    //   wv_dyn: [n_embd, Hk*D + 4*Hk] — Global layers (V | v_conv_proj)!
    ggml_tensor * wqgrs           = nullptr;
    ggml_tensor * wqkvgrs         = nullptr;
    ggml_tensor * wk_dyn          = nullptr;
    ggml_tensor * wv_dyn          = nullptr;

    // Clips, relative-position bias, short convolutions (all F32)
    ggml_tensor * attn_q_clip     = nullptr; // [D, Hq]
    ggml_tensor * attn_rel_clip   = nullptr; // [d_rel, Hq]
    ggml_tensor * attn_rel_bias   = nullptr; // [d_rel, rel_extent]
    ggml_tensor * attn_k_conv     = nullptr; // [4, Hk*D]
    ggml_tensor * attn_v_conv     = nullptr; // [4, Hk*D]
    ggml_tensor * attn_post_conv  = nullptr; // [4, n_embd]
    ggml_tensor * ffn_post_conv   = nullptr; // [4, n_embd]

    // Attention residuals (F32)
    ggml_tensor * attn_res_query  = nullptr; // nullptr for layer 0; [n_embd, 1 or 3]
    ggml_tensor * ffn_res_query   = nullptr; // [n_embd]

    // MoE FFN
    ggml_tensor * ffn_norm         = nullptr; // [n_embd] F32
    ggml_tensor * ffn_gate_inp     = nullptr; // [n_embd, n_expert] F32
    ggml_tensor * ffn_gate_inp_q8  = nullptr; // Derived [n_embd, n_expert] Q8_0 (fast RDNA4 GEMV/MMQ!)
    ggml_tensor * ffn_exp_probs_b  = nullptr; // [n_expert] F32 (optional)
    ggml_tensor * ffn_gate_up_exps = nullptr; // [n_embd, 2*n_ff_exp, n_expert] IQ4_NL/Q8_0 (on target)
    ggml_tensor * ffn_down_exps    = nullptr; // [n_ff_exp, n_embd, n_expert] IQ4_NL/Q8_0 (on target)

    // Dual-GPU split mode: tail experts [split_exp .. n_expert-1] on expert_backend (Strix Halo)
    ggml_tensor * exp_gate_up_tail = nullptr; // [n_embd, 2*n_ff_exp, n_exp_tail] on expert_backend
    ggml_tensor * exp_down_tail    = nullptr; // [n_ff_exp, n_embd, n_exp_tail] on expert_backend
};

// Cross-pass loop controller weights for core physical layers [core_start, core_end).
struct Inkling2LoopLayer {
    enum { CTRL_Q = 0, CTRL_K = 1, CTRL_V = 2, CTRL_FFN = 3, CTRL_COUNT = 4 };
    ggml_tensor * msg_query = nullptr; // [n_embd, 4] F32
    ggml_tensor * ctrl_down[CTRL_COUNT]   = {}; // [2*n_embd, gate_rank] F32
    ggml_tensor * ctrl_gain[CTRL_COUNT]   = {}; // [gate_rank, n_embd] F32
    ggml_tensor * ctrl_forget[CTRL_COUNT] = {}; // [gate_rank, n_embd] F32
    // Load-time merged & FP16-compressed loop controllers (fits 100% in R9700's 64 MB MALL!)
    ggml_tensor * ctrl_down_f16[CTRL_COUNT] = {}; // [2*n_embd, gate_rank] F16
    ggml_tensor * ctrl_gf[CTRL_COUNT]       = {}; // [gate_rank, 2*n_embd] F16 (or F32)
    // 3-way stacked Q/K/V loop controllers for single-launch 3D batched GEMV/GEMM!
    ggml_tensor * ctrl_down_qkv             = nullptr; // [2*n_embd, gate_rank, 3] F16 (or F32)
    ggml_tensor * ctrl_gf_qkv               = nullptr; // [gate_rank, 2*n_embd, 3] F16 (or F32)
};

// Bundled DSpark speculator (`mtp.safetensors`): 3-layer DFlare-mixed bidirectional
// block-8 transformer + recurrent (`rnn_hidden`) Markov head.
struct Inkling2DSparkLayer {
    bool is_local = true;
    ggml_tensor * dflare_norm = nullptr; // [n_embd] F32
    ggml_tensor * inp_norm    = nullptr; // [n_embd] F32
    ggml_tensor * post_norm   = nullptr; // [n_embd] F32
    ggml_tensor * q_norm      = nullptr; // [D] F32
    ggml_tensor * k_norm      = nullptr; // [D] F32
    ggml_tensor * k_norm_ctx  = nullptr; // [D] F32
    ggml_tensor * wqkv        = nullptr; // Fused [n_embd, Hq*D + 2*Hk*D] F16/BF16
    ggml_tensor * wkv_ctx     = nullptr; // Fused [n_embd, 2*Hk*D] F16/BF16
    ggml_tensor * wo          = nullptr; // [Hq*D, n_embd] F16/BF16
    ggml_tensor * w_gate_up   = nullptr; // Fused [n_embd, 2*inter] F16/BF16
    ggml_tensor * w_down      = nullptr; // [inter, n_embd] F16/BF16
};

struct Inkling2DSparkWeights {
    bool loaded = false;
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;

    int n_layer      = 3;
    int n_embd       = 2304;
    int n_head       = 24;
    int n_head_kv    = 8;
    int head_dim     = 128;
    int n_ff         = 9216;
    int block_size   = 8;   // 1 anchor + 7 masks -> 7 speculative tokens
    int markov_rank  = 256;
    int swa_window   = 1024;
    float rope_theta = 1000000.0f;
    float rms_eps    = 1e-6f;
    std::vector<int> target_layer_ids = {5, 23, 41, 48};

    // fuse_alpha[row][tap] = softmax(fuse_weight[row])[tap], F32 [n_taps, n_layer + 1]
    ggml_tensor * fuse_alpha[4] = {}; // [4] F32 each: 0..2 for layers, 3 for markov_head
    ggml_tensor * mask_embed    = nullptr; // [n_embd] F32
    ggml_tensor * norm          = nullptr; // [n_embd] F32
    std::vector<Inkling2DSparkLayer> layers;

    // Recurrent (`rnn_hidden`) Markov head
    ggml_tensor * markov_dflare_norm = nullptr; // [n_embd] F32
    ggml_tensor * markov_w1          = nullptr; // [rank, n_vocab_padded] F16
    ggml_tensor * rnn_proj_ctx       = nullptr; // [2*n_embd, 3*rank] F16 (columns [2*R :])
    ggml_tensor * rnn_proj_step      = nullptr; // [2*rank, 3*rank] F32 (columns [: 2*R])
    ggml_tensor * rnn_bias           = nullptr; // [3*rank] F32
    // Pre-folded lm_head @ hidden_out: [rank, n_vocab_padded] F16 & [n_vocab_padded] F32
    ggml_tensor * fold_weight        = nullptr;
    ggml_tensor * fold_bias          = nullptr;
    // Quantized Q4_0 draft-only LM-head copy (2x faster DSpark base_logits, zero target quality impact!)
    ggml_tensor * lm_head_q4         = nullptr;
};

// 2DSD depth-conditioned 5-layer Qwen3-DFlash + vanilla DSpark + confidence drafter
// (`minseo25/2dsd-inkling-2-mini-varloop-dspark-drafter`).
struct Inkling2TwoDSDLayer {
    ggml_tensor * inp_norm  = nullptr; // [n_embd] F32
    ggml_tensor * post_norm = nullptr; // [n_embd] F32
    ggml_tensor * q_norm    = nullptr; // [head_dim] F32
    ggml_tensor * k_norm    = nullptr; // [head_dim] F32
    ggml_tensor * wqkv      = nullptr; // Fused [n_embd, Hq*D + 2*Hk*D] Q8_0/F16
    ggml_tensor * wo        = nullptr; // [Hq*D, n_embd] Q8_0/F16
    ggml_tensor * w_gate_up = nullptr; // Fused [n_embd, 2*n_ff] Q8_0/F16
    ggml_tensor * w_down    = nullptr; // [n_ff, n_embd] Q8_0/F16
};

struct Inkling2TwoDSDWeights {
    bool loaded = false;
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;

    int n_layer       = 5;
    int n_embd        = 2304;
    int n_head        = 24;
    int n_head_kv     = 8;
    int head_dim      = 128;
    int n_ff          = 9216;
    int block_size    = 8;
    int markov_rank   = 256;
    int vocab_size    = 200058;
    int target_loops  = 3;
    float rope_theta  = 1000000.0f;
    float rms_eps     = 1e-6f;
    std::vector<int> feature_layers = {2, 7, 12, 17, 22};

    ggml_tensor * fc          = nullptr; // [5*n_embd, n_embd] Q8_0/F16
    ggml_tensor * hidden_norm = nullptr; // [n_embd] F32
    ggml_tensor * norm        = nullptr; // [n_embd] F32
    ggml_tensor * mask_embed  = nullptr; // [n_embd] F32 (learned, from mask_embedding.pt)
    std::vector<Inkling2TwoDSDLayer> layers;

    // Vanilla DSpark Markov head + confidence head
    ggml_tensor * markov_w1   = nullptr; // [rank, vocab_size] F16
    ggml_tensor * markov_w2   = nullptr; // [rank, vocab_size] Q8_0/F16
    ggml_tensor * conf_w      = nullptr; // [n_embd + rank] F32
    ggml_tensor * conf_b      = nullptr; // [1] F32
    // Q4_0 draft-only unpadded LM head copy [n_embd, vocab_size] (no softcap!)
    ggml_tensor * lm_head_q4  = nullptr;
};

enum class Inkling2DraftMode {
    None = 0,
    BundledMtp = 1, // 1D bundled `mtp.safetensors`
    TwoDSD = 2,     // 2D loop-context DFlash + vanilla DSpark + confidence head
};

struct Inkling2KeptSpan {
    ggml_tensor * tensor        = nullptr;
    size_t        tensor_offset = 0;
    uint64_t      file_offset   = 0;
    size_t        file_size     = 0;
    size_t        buffer_offset = 0;
};

struct Inkling2KeptAlloc {
    ggml_tensor * tensor        = nullptr;
    size_t        buffer_offset = 0;
};

struct Inkling2KeptDeferredConcat {
    ggml_tensor * dst     = nullptr;
    ggml_tensor * src     = nullptr;
    size_t        dst_off = 0;
    size_t        nb      = 0;
};

struct Inkling2KeptQ8Blob {
    ggml_tensor *        dst = nullptr;
    std::vector<uint8_t> data;
};

struct Inkling2KeptPlan {
    bool                       valid                  = false;
    std::string                model_path;
    int                        target_device          = -1;
    int                        expert_device          = -1;
    ggml_backend_buffer_type_t target_buft            = nullptr;
    ggml_backend_buffer_type_t expert_buft            = nullptr;
    int                        split_pct              = 75;
    int                        split_exp              = 0;
    bool                       f32_ctrl               = false;
    FileIdentity               file_id{};
    const ggml_context *       ctx_ptr                = nullptr;
    const ggml_context *       derived_ctx_ptr        = nullptr;
    const ggml_context *       expert_ctx_ptr         = nullptr;
    size_t                     buf_allocation_size    = 0;
    size_t                     derived_allocation_size = 0;
    size_t                     expert_allocation_size = 0;
    std::vector<Inkling2KeptSpan>           trunk_spans;
    std::vector<Inkling2KeptSpan>           derived_file_spans;
    std::vector<Inkling2KeptAlloc>          derived_allocs;
    std::vector<Inkling2KeptDeferredConcat> deferred_concats;
    std::vector<Inkling2KeptQ8Blob>         q8_blobs;
    std::vector<int32_t>                    split_hot_lut_data;
    bool                       has_expert_ctx         = false;
    int                        saved_split_exp        = 0;
    int64_t                    saved_output_tail_rows = 0;
    ggml_tensor *              saved_output_tail      = nullptr;
    std::vector<ggml_tensor *> saved_exp_gate_up_tail;
    std::vector<ggml_tensor *> saved_exp_down_tail;
    std::vector<Inkling2KeptSpan>           expert_spans;
    uint64_t                   tok_embd_offset        = 0;
    size_t                     tok_embd_size          = 0;
};

struct Inkling2DSparkKeptTensor {
    ggml_tensor *        tensor        = nullptr;
    size_t               buffer_offset = 0;
    std::vector<uint8_t> data;
};

struct Inkling2DSparkKeptPlan {
    bool                       valid           = false;
    std::string                dspark_path;
    int                        target_device   = -1;
    ggml_backend_buffer_type_t target_buft     = nullptr;
    FileIdentity               file_id{};
    FileIdentity               target_identity{};
    bool                       use_q4_head     = false;
    const ggml_context *       ctx_ptr         = nullptr;
    size_t                     allocation_size = 0;
    std::vector<Inkling2DSparkKeptTensor> tensors;
};

struct Inkling2Weights {
    ggml_context *        ctx     = nullptr;
    ggml_backend_buffer_t buf     = nullptr;
    // Derived fused weights (wqgrs, wqkvgrs, wk_dyn, wv_dyn, ctrl_gf, attn_qkv_norm)
    ggml_context *        derived_ctx = nullptr;
    ggml_backend_buffer_t derived_buf = nullptr;

    // Optional dual-GPU expert backend (Strix Halo) for parallel verify/prefill + LM-head tail
    ggml_backend_t        expert_backend = nullptr; // not owned
    ggml_context *        expert_ctx     = nullptr;
    ggml_backend_buffer_t expert_buf     = nullptr;
    // Experts [0 .. split_exp - 1] run on target; [split_exp .. n_expert - 1] run on expert_backend
    // when split verify/prefill is active. Target still holds all 128 experts when target_has_all_experts=true
    // so T=1 decode has ZERO PCIe hops!
    int                   split_exp = 0; // 0 = no expert split
    int                   split_pct = 73; // dynamic exact-unique target share (%)
    bool                  target_has_all_experts = true;
    ggml_tensor *         split_hot_lut = nullptr;  // [n_expert] I32 on target: 0..split_exp-1 -> id, else -1
    ggml_tensor *         split_cold_lut = nullptr; // [n_expert] I32 on target: split_exp..127 -> id-split_exp, else -1

    // Optional 79/21 LM-head row split on expert_backend (last `output_tail_rows` of `output`)
    ggml_tensor *         output_tail = nullptr;
    int64_t               output_tail_rows = 0;

    // Embeddings & output head
    CpuEmbedder           embedder;
    ggml_tensor *         tok_embd         = nullptr; // [n_embd, n_vocab_padded] Q8_0 (on GPU + CPU embedder)
    ggml_tensor *         tok_norm         = nullptr; // [n_embd] F32
    ggml_tensor *         output           = nullptr; // [n_embd, n_vocab_padded] Q8_0
    ggml_tensor *         output_norm      = nullptr; // [n_embd] F32
    ggml_tensor *         output_res_query = nullptr; // [n_embd] F32

    std::vector<Inkling2Layer>     layers;      // size = n_layer_phys (24)
    std::vector<Inkling2LoopLayer> loop_layers; // size = core_end - core_start (12)
    std::shared_ptr<LoraWeights>   lora;        // optional GGUF LoRA adapters (--lora)

    Inkling2DSparkWeights dspark;
    Inkling2TwoDSDWeights twodsd;
    Inkling2DraftMode     draft_mode = Inkling2DraftMode::None;

    // Architecture hyperparameters
    bool  is_loop          = true;
    int   n_layer_phys     = 24;
    int   core_start       = 6;
    int   core_end         = 18;
    int   n_passes         = 3;
    int   gate_rank        = 64;
    int   n_layer_eff      = 48;  // n_phys + (n_passes - 1) * (core_end - core_start)
    int   n_embd           = 2304;
    int   n_head           = 24;
    int   n_head_kv        = 8;
    int   head_dim         = 128;
    int   n_ff_exp         = 1152;
    int   n_expert         = 128;
    int   n_expert_used    = 8;
    int   n_vocab_padded   = 201024;
    int   n_vocab_unpadded = 200058;
    int   swa_window       = 1024;
    int   d_rel            = 16;
    int   rel_extent       = 1024;
    int   sconv_kernel     = 4;
    int   attn_res_block   = 6;
    int   log_scale_floor  = 8192;
    float log_scale_alpha  = 0.1f;
    float rms_eps          = 1e-6f;
    float qk_clip          = 22.62741661f;
    float rel_clip         = 8.0f;
    float situ_beta        = 4.0f;
    float situ_linear_beta = 25.0f;
    float route_scale      = 8.0f;
    float logit_softcap    = 30.0f;
    int   sconv_channels   = 0;   // 2*Hk*D + 2*n_embd = 2048 + 4608 = 6656
    int   context_length   = 262144;
    int32_t eos_id         = 200006; // <|content_model_end_sampling|>
    int32_t eos_chat_id    = 200006;

    // Per-effective-slot helpers (0..47 -> physical layer 0..23)
    int phys_layer_for_slot(int slot) const {
        if (!is_loop || slot < n_layer_phys) return slot;
        return core_start + (slot - n_layer_phys) % (core_end - core_start);
    }

    // Execution visit order: visit v in 0..n_layer_eff-1 -> (cache_slot il, phys_layer ip, pass)
    struct VisitInfo {
        int visit = 0;
        int slot  = 0; // cache slot index in 0..47
        int phys  = 0; // physical layer index in 0..23
        int pass  = 0; // 0 for prelude/coda/pass0, 1..n_passes-1 for looped passes
        bool is_core = false;
    };
    std::vector<VisitInfo> schedule;
    std::vector<int>       global_slots; // cache slot indices of global attention layers (8 slots)
    std::vector<int>       slot_to_global_idx; // -1 for SWA, 0..7 for global

    // File metadata & kept plans for zero-reparse fast reinstate.
    std::string            model_path;
    FileIdentity           model_file_id{};
    uint64_t               output_file_offset = 0;
    size_t                 output_file_size   = 0;
    Inkling2KeptPlan       kept_plan;
    Inkling2DSparkKeptPlan dspark_kept_plan;
};

bool load_inkling2_gguf(const std::string & path,
                        ggml_backend_t target_backend,
                        ggml_backend_t expert_backend,
                        Inkling2Weights & out,
                        std::string & error);

// Build canonical GGUF tensor name -> base ggml_tensor* map for LoRA binding.
std::unordered_map<std::string, const ggml_tensor *> build_inkling2_lora_target_map(
    const Inkling2Weights & w);

inline bool inkling2_has_wqgrs_lora(const LoraWeights * lora, const Inkling2Layer & L) {
    return lora && (lora->has(L.wq) || lora->has(L.wqkv_gate) ||
                    lora->has(L.attn_rel) || lora->has(L.attn_sink_proj));
}

inline bool inkling2_has_wqkvgrs_lora(const LoraWeights * lora, const Inkling2Layer & L) {
    return inkling2_has_wqgrs_lora(lora, L) ||
           (lora && (lora->has(L.wk) || lora->has(L.wv)));
}

inline bool inkling2_has_wk_dyn_lora(const LoraWeights * lora, const Inkling2Layer & L) {
    return lora && (lora->has(L.wk) || lora->has(L.attn_k_conv_proj));
}

inline bool inkling2_has_wv_dyn_lora(const LoraWeights * lora, const Inkling2Layer & L) {
    return lora && (lora->has(L.wv) || lora->has(L.attn_v_conv_proj));
}

inline bool inkling2_has_expert_lora(const LoraWeights * lora, const Inkling2Layer & L) {
    return lora && (lora->has(L.ffn_gate_up_exps) || lora->has(L.ffn_down_exps));
}

inline bool inkling2_has_ctrl_down_qkv_lora(const LoraWeights * lora, const Inkling2LoopLayer & loop) {
    return lora && (lora->has(loop.ctrl_down[0]) || lora->has(loop.ctrl_down[1]) ||
                    lora->has(loop.ctrl_down[2]));
}

inline bool inkling2_has_ctrl_gf_qkv_lora(const LoraWeights * lora, const Inkling2LoopLayer & loop) {
    return lora && (lora->has(loop.ctrl_gain[0]) || lora->has(loop.ctrl_forget[0]) ||
                    lora->has(loop.ctrl_gain[1]) || lora->has(loop.ctrl_forget[1]) ||
                    lora->has(loop.ctrl_gain[2]) || lora->has(loop.ctrl_forget[2]));
}

inline bool inkling2_has_ctrl_gf_ffn_lora(const LoraWeights * lora, const Inkling2LoopLayer & loop) {
    return lora && (lora->has(loop.ctrl_gain[Inkling2LoopLayer::CTRL_FFN]) ||
                    lora->has(loop.ctrl_forget[Inkling2LoopLayer::CTRL_FFN]));
}

inline ggml_tensor * inkling2_ctrl_down_qkv_lora(
        ggml_context * c, const LoraWeights * lora, const Inkling2LoopLayer & loop, ggml_tensor * cpre) {
    const int64_t H2 = cpre->ne[0];
    const int64_t T  = cpre->ne[1];
    ggml_tensor * gs[3] = {};
    for (int j = 0; j < 3; ++j) {
        ggml_tensor * cpre_j = ggml_view_2d(c, cpre, H2, T, cpre->nb[1], (size_t) j * cpre->nb[2]);
        ggml_tensor * wj = loop.ctrl_down_f16[j] ? loop.ctrl_down_f16[j] : loop.ctrl_down[j];
        ggml_tensor * gj = lora_apply(c, lora, loop.ctrl_down[j], cpre_j, ggml_mul_mat(c, wj, cpre_j));
        gs[j] = ggml_reshape_3d(c, gj, gj->ne[0], T, 1);
    }
    return ggml_concat(c, ggml_concat(c, gs[0], gs[1], 2), gs[2], 2);
}

inline ggml_tensor * inkling2_ctrl_gf_qkv_lora(
        ggml_context * c, const LoraWeights * lora, const Inkling2LoopLayer & loop, ggml_tensor * gate) {
    // Keep the derived Q8_0 base product intact so adapting one gain/forget
    // projection does not alter the base quantization of any sibling channel.
    ggml_tensor * base = ggml_mul_mat(c, loop.ctrl_gf_qkv, gate); // [2*H, T, 3]
    const int64_t R  = gate->ne[0];
    const int64_t T  = gate->ne[1];
    const int64_t H2 = base->ne[0];
    const int64_t H  = H2 / 2;
    ggml_tensor * gfs[3] = {};
    for (int j = 0; j < 3; ++j) {
        ggml_tensor * base_j = ggml_view_2d(c, base, H2, T, base->nb[1], (size_t) j * base->nb[2]);
        const bool has_g = lora && lora->has(loop.ctrl_gain[j]);
        const bool has_f = lora && lora->has(loop.ctrl_forget[j]);
        ggml_tensor * cat_j = nullptr;
        if (!has_g && !has_f) {
            cat_j = base_j;
        } else {
            ggml_tensor * gate_j = ggml_view_2d(c, gate, R, T, gate->nb[1], (size_t) j * gate->nb[2]);
            ggml_tensor * gain_j = ggml_view_2d(c, base_j, H, T, base_j->nb[1], 0);
            ggml_tensor * fgt_j  = ggml_view_2d(c, base_j, H, T, base_j->nb[1], (size_t) H * base_j->nb[0]);
            if (has_g) gain_j = lora_apply(c, lora, loop.ctrl_gain[j], gate_j, ggml_cont(c, gain_j));
            if (has_f) fgt_j  = lora_apply(c, lora, loop.ctrl_forget[j], gate_j, ggml_cont(c, fgt_j));
            cat_j = ggml_concat(c, gain_j, fgt_j, 0);
        }
        gfs[j] = ggml_reshape_3d(c, ggml_cont(c, cat_j), H2, T, 1);
    }
    return ggml_concat(c, ggml_concat(c, gfs[0], gfs[1], 2), gfs[2], 2);
}

inline ggml_tensor * inkling2_ctrl_gf_ffn_lora(
        ggml_context * c, const LoraWeights * lora, const Inkling2LoopLayer & loop, ggml_tensor * gate) {
    ggml_tensor * base = ggml_mul_mat(c, loop.ctrl_gf[Inkling2LoopLayer::CTRL_FFN], gate); // [2*H, T]
    const int64_t H = base->ne[0] / 2;
    const int64_t T = base->ne[1];
    const bool has_g = lora && lora->has(loop.ctrl_gain[Inkling2LoopLayer::CTRL_FFN]);
    const bool has_f = lora && lora->has(loop.ctrl_forget[Inkling2LoopLayer::CTRL_FFN]);
    if (!has_g && !has_f) return base;
    ggml_tensor * gain = ggml_view_2d(c, base, H, T, base->nb[1], 0);
    ggml_tensor * fgt  = ggml_view_2d(c, base, H, T, base->nb[1], (size_t) H * base->nb[0]);
    if (has_g) gain = lora_apply(c, lora, loop.ctrl_gain[Inkling2LoopLayer::CTRL_FFN], gate, ggml_cont(c, gain));
    if (has_f) fgt  = lora_apply(c, lora, loop.ctrl_forget[Inkling2LoopLayer::CTRL_FFN], gate, ggml_cont(c, fgt));
    return ggml_concat(c, gain, fgt, 0);
}

inline size_t inkling2_lora_extra_nodes(const Inkling2Weights & w, int pass_mult = 1) {
    if (!w.lora || w.lora->empty()) return 0;
    // Account for unstacked/view/concat ops + 5 ops per LoRA pair across loop passes.
    return static_cast<size_t>(lora_extra_graph_nodes(w.lora.get())) *
           static_cast<size_t>(std::max(1, pass_mult)) * 3;
}

bool load_inkling2_dspark_safetensors(const std::string & path,
                                      ggml_backend_t backend,
                                      Inkling2Weights & weights,
                                      std::string & error);

// Load a 2DSD HF drafter directory (containing config.json + model.safetensors +
// mask_embedding.pt) or a direct path to its model.safetensors.
bool load_inkling2_2dsd_drafter(const std::string & path,
                                ggml_backend_t backend,
                                Inkling2Weights & weights,
                                std::string & error);

// Detect whether `path` points to a 2DSD loop-context drafter export.
bool is_inkling2_2dsd_drafter_path(const std::string & path);

// Parse raw [n_embd] mask embedding vector directly from PyTorch uncompressed ZIP `.pt`.
bool load_inkling2_mask_embedding_pt(const std::string & pt_path,
                                     int n_embd,
                                     std::vector<float> & out,
                                     std::string & error);

void free_inkling2_weights(Inkling2Weights & w, bool keep_plan = false);

// Shared ggml custom-op and view helpers used across Inkling2 graph builders.
inline void set_op_i32(ggml_tensor * t, int idx, int32_t v) {
    std::memcpy(&t->op_params[idx], &v, sizeof(v));
}

inline void set_op_f32(ggml_tensor * t, int idx, float v) {
    std::memcpy(&t->op_params[idx], &v, sizeof(v));
}

inline ggml_tensor * row_view_2d(ggml_context * c, ggml_tensor * src, int64_t row_off, int64_t n_rows) {
    return ggml_view_2d(c, src, n_rows, src->ne[1], src->nb[1], (size_t) row_off * src->nb[0]);
}

inline ggml_tensor * inkling2_rms_norm_batched(
        ggml_context * c, ggml_tensor * x, ggml_tensor * nw, float eps) {
    ggml_tensor * res = ggml_new_tensor_3d(c, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2]);
    res->op = GGML_OP_INKLING2_OP;
    res->src[0] = x;
    res->src[1] = nw;
    set_op_i32(res, 0, 34);
    set_op_f32(res, 1, eps);
    return res;
}

inline ggml_tensor * rms_norm_w(ggml_context * c, ggml_tensor * x, ggml_tensor * w, float eps) {
    if (x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
        x->nb[0] == sizeof(float) && w->nb[0] == sizeof(float) &&
        x->ne[0] == w->ne[0] && x->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
        (w->ne[1] == 1 || w->ne[1] == x->ne[2])) {
        ggml_tensor * out = inkling2_rms_norm_batched(c, x, w, eps);
        return (x->ne[2] == 1) ? ggml_reshape_2d(c, out, x->ne[0], x->ne[1]) : out;
    }
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

} // namespace luce::common

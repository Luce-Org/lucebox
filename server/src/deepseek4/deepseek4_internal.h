// DeepSeek V4 Flash target structs for luce daemon.
//
// Architecture summary (from DeepSeek V4 Flash):
//   - MLA: Multi-head Latent Attention with low-rank Q projection and single
//     KV head shared across all attention heads.
//   - KV Compression: learned compressor pools SWA windows into compressed KV
//     rows (ratio-4 for even layers ≥2, ratio-128 for odd layers ≥2).
//   - Indexer: on ratio-4 layers, learned scorer selects top-k compressed rows.
//   - HC: Hierarchical Controller with 4 parallel residual streams, mixed via
//     Sinkhorn-normalized combine matrices at each sublayer.
//   - MoE: routed experts (top-6, 256 in V4 / 384 in V4.1) + 1 shared expert
//     per layer. V4's first 3 layers use hash-based routing (token_id → expert_ids).
//   - RoPE: partial rotation (64 of 512 dims), YaRN scaling.
//
// DeepSeek V4.1 Flash ("deepseek41") shares every struct here. Its deltas:
// compress ratios 2 (layers 2-19) and 1 (20-39) with the compressed rows
// owned by a few kv source layers and read by the layers after them, index
// keys derived from the attention latent at those sources, no per-head query
// norm, a staggered hyper-connection pre-mix, candidate block pre-selection,
// and the Engram n-gram memory on two layers. See docs/DS41.md for what the
// runtime implements today.

#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "internal.h"
#include "cluster/cluster_config.h"
#include "common/layer_split_utils.h"
#include "common/lora.h"
#include "common/paged_attention_config.h"
#include "common/prefill_attention_mode.h"
#include "deepseek4_image_spans.h"
#include "common/batching/paged_kv_pool.h"
#include "deepseek4_paged_cache.h"
#include "deepseek4_engram.h"

namespace luce::common {

// Layer-major prefill may schedule five 2K numerical bands while preserving
// the raw-cache rounding boundary between them.
inline constexpr int DS4_NUMERICAL_PREFILL_BAND = 2048;
inline constexpr int DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS = 10240;
// Longest prompt span one layer-major pass covers. The pass keeps each token's
// HC state and embedding on the host, so this, not the context length, bounds
// that memory; a longer prompt runs as several passes, each reading the
// streamed experts once.
inline constexpr int DS4_LAYER_MAJOR_PROMPT_SPAN = 16384;
// Free device memory a layer-major pass leaves beside its device residual.
inline constexpr size_t DS4_LAYER_MAJOR_RESIDUAL_HEADROOM = (size_t) 1536 << 20;
// Chunks of four rows or fewer take the decode-shaped path, not layer-major.
inline constexpr int DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS = 5;
// Staged image prefill rows per batched step, shared by the pending requests.
// With live decoders the budget bounds how long they wait between tokens;
// with none, a larger pass shares each layer's expert reads across requests.
inline constexpr int DS4_STAGED_PREFILL_ROWS_PER_STEP = 256;
inline constexpr int DS4_STAGED_PREFILL_ROWS_WITHOUT_DECODE = 1024;
// With live decoders, a staged pass also runs only this many of its layers
// per step: an image block must go through each layer whole, but its layers
// can be spread over steps, so decoders wait for a slice, not the whole pass.
inline constexpr int DS4_STAGED_PREFILL_LAYERS_PER_STEP = 6;
// Normal verification stays within one ratio-4 compressor window. Q5 is an
// explicit opt-in whose fused graph models a second boundary.
inline constexpr int DS4_CONSERVATIVE_VERIFY_MAX_TOKENS = 4;
inline constexpr int DS4_Q5_VERIFY_TOKENS = 5;
// V4.1 tokenwise verify handles up to six tokens (matching DSpark rollback staging).
inline constexpr int DS4_TOKENWISE_VERIFY_MAX_TOKENS = 6;

struct MoeHybridPlacement;
struct MoeHybridConfig;
struct MoeHybridRoutingStats;
struct MoeExpertComputeRuntime;
class MoeHybridStreamEngine;
class MoeStreamedExpertCache;
struct MoeExpertCacheOptions;

struct DeepSeek4StepTelemetry {
    // Expert-parallel cluster (server/src/cluster): host time in the
    // per-layer all-reduce helper, payload bytes handed to the communicator,
    // and time blocked on the control channel (decisions/drafts from rank 0).
    uint64_t cluster_allreduce_us = 0;
    uint64_t cluster_allreduce_bytes = 0;
    uint64_t cluster_ctrl_wait_us = 0;
    uint64_t total_us = 0;
    uint64_t embed_us = 0;
    uint64_t hc_pre_attn_us = 0;
    uint64_t hc_pre_build_us = 0;
    uint64_t hc_pre_input_us = 0;
    uint64_t hc_pre_compute_us = 0;
    uint64_t attn_build_us = 0;
    uint64_t attn_compute_us = 0;
    uint64_t attn_read_us = 0;
    uint64_t hc_post_attn_us = 0;
    uint64_t hc_pre_ffn_us = 0;
    uint64_t ffn_build_us = 0;
    uint64_t ffn_compute_us = 0;
    uint64_t ffn_read_us = 0;
    uint64_t route_build_us = 0;
    uint64_t route_compute_us = 0;
    uint64_t route_read_us = 0;
    uint64_t route_select_us = 0;
    uint64_t ffn_eval_us = 0;
    uint64_t ffn_hot_us = 0;
    uint64_t ffn_cold_us = 0;
    uint64_t ffn_combine_us = 0;
    uint64_t ffn_partition_us = 0;
    uint64_t ffn_hot_graph_builds = 0;
    uint64_t ffn_hot_graph_hits = 0;
    uint64_t ffn_cold_graph_builds = 0;
    uint64_t ffn_cold_graph_hits = 0;
    uint64_t hc_post_ffn_us = 0;
    uint64_t output_us = 0;
    uint64_t sample_us = 0;
    uint64_t emit_us = 0;
    uint64_t full_graph_build_us = 0;
    uint64_t full_graph_set_us = 0;
    uint64_t full_graph_compute_us = 0;
    uint64_t full_graph_read_us = 0;
    uint64_t engram_read_us = 0;     // hashing and table reads
    uint64_t engram_apply_us = 0;    // host-path apply graphs
    int hot_selected = 0;
    int cold_selected = 0;
};

// ─── Per-layer tensor pointers ──────────────────────────────────────────

struct DeepSeek4Layer {
    // ── Attention ────────────────────────────────────────────────────
    ggml_tensor * attn_norm          = nullptr;  // [n_embd]

    // Q low-rank path: x → q_a → norm → q_b → heads
    ggml_tensor * attn_q_a           = nullptr;  // [n_embd, n_lora_q]
    ggml_tensor * attn_q_a_norm      = nullptr;  // [n_lora_q]
    ggml_tensor * attn_q_b           = nullptr;  // [n_lora_q, n_head * head_dim]

    // KV path: single head, x → kv → norm → RoPE
    ggml_tensor * attn_kv            = nullptr;  // [n_embd, head_dim]
    ggml_tensor * attn_kv_a_norm     = nullptr;  // [head_dim]

    // Sink tokens (optional, for layers with learnable sink positions)
    ggml_tensor * attn_sinks         = nullptr;  // optional

    // Grouped low-rank output: heads → A → B → embd
    ggml_tensor * attn_output_a      = nullptr;  // [head_dim * n_head/n_out_group, n_lora_o]
    ggml_tensor * attn_output_b      = nullptr;  // [n_lora_o, n_embd]

    // ── KV Compression ───────────────────────────────────────────────
    // Compressor: pools SWA windows into compressed KV representations.
    ggml_tensor * attn_compressor_ape  = nullptr;  // [comp_width, ratio] positional bias
    ggml_tensor * attn_compressor_kv   = nullptr;  // [n_embd, comp_width] value projection
    ggml_tensor * attn_compressor_gate = nullptr;  // [n_embd, comp_width] score/gating
    ggml_tensor * attn_compressor_norm = nullptr;  // [head_dim] post-pool RMS norm

    // ── Indexer (V4: ratio-4 layers; V4.1: index source layers) ──────
    // Selects which compressed rows to attend via top-k scoring.
    ggml_tensor * indexer_attn_q_b     = nullptr;  // [n_lora_q, n_indexer_head * indexer_head_dim]
    ggml_tensor * indexer_proj         = nullptr;  // [n_embd, n_indexer_head] head weight projection

    // V4: the indexer has its own compressor for the indexer key cache.
    ggml_tensor * indexer_compressor_ape  = nullptr;
    ggml_tensor * indexer_compressor_kv   = nullptr;
    ggml_tensor * indexer_compressor_gate = nullptr;
    ggml_tensor * indexer_compressor_norm = nullptr;

    // V4.1: index keys are rope_tail(rms_norm(indexer_k · latent)) of the
    // compressed latent, written at kv source layers that are index sources.
    ggml_tensor * indexer_k            = nullptr;  // [head_dim, indexer_head_dim]
    ggml_tensor * indexer_k_norm       = nullptr;  // [indexer_head_dim]

    // ── Engram (V4.1 engram layers only) ─────────────────────────────
    // The hash table itself (blk.N.engram_embd) is never loaded; its rows are
    // read on demand (deepseek4_engram.h) and applied to every HC copy of
    // the layer input, before its attention HC pre.
    ggml_tensor * engram_q             = nullptr;  // [n_embd, n_hc]
    ggml_tensor * engram_k             = nullptr;  // [n_embd, n_hc]
    ggml_tensor * engram_wkv           = nullptr;  // [n_hash_cols * key_len, n_embd * (n_hc + 1)]

    // ── HC Attention ─────────────────────────────────────────────────
    ggml_tensor * hc_attn_fn         = nullptr;  // [n_hc * n_embd, hc_mix_dim] F16
    ggml_tensor * hc_attn_scale      = nullptr;  // [3] F32 (pre_scale, post_scale, comb_scale)
    ggml_tensor * hc_attn_base       = nullptr;  // [n_hc] F32

    // ── FFN / MoE ────────────────────────────────────────────────────
    ggml_tensor * ffn_norm           = nullptr;  // [n_embd]

    // Router
    ggml_tensor * ffn_gate_inp       = nullptr;  // [n_embd, n_expert] router weights F16
    ggml_tensor * ffn_exp_probs_b    = nullptr;  // [n_expert] optional routing bias
    // With protected experts and a router bias (see protected_experts): the
    // selection bias without the router bias (F32 [n_expert]) and the
    // protected mask (I32 [n_expert]), for graphs that route on the device.
    ggml_tensor * native_selection_bias = nullptr;
    ggml_tensor * protected_mask        = nullptr;
    ggml_tensor * router_bias_delta_dev = nullptr;  // router bias delta row (device)
    ggml_tensor * ffn_gate_bias_vl   = nullptr;  // image router bias, loaded only with --mmproj

    // Hash routing table (first n_hash_layer layers only)
    ggml_tensor * ffn_gate_tid2eid   = nullptr;  // [n_expert_used, n_vocab] I32

    // Routed experts (3D tensors: [in, out, n_expert])
    ggml_tensor * ffn_gate_exps      = nullptr;  // [n_embd, n_ff_exp, n_expert]
    ggml_tensor * ffn_up_exps        = nullptr;  // [n_embd, n_ff_exp, n_expert]
    ggml_tensor * ffn_down_exps      = nullptr;  // [n_ff_exp, n_embd, n_expert]

    // Optional Lucechip LUT-VQ companion tensors per part (0=gate, 1=up, 2=down)
    struct LutVqPartTensors {
        ggml_tensor * codes  = nullptr;  // 1D I8 raw 256B-aligned variable-size codes slab
        ggml_tensor * index  = nullptr;  // 1D I8 [n_expert * 32] luce_lutvq_expert_desc array
        ggml_tensor * lut_d8 = nullptr;  // [8, 1024, n_sg] I8 Direct LUT (optional)
        ggml_tensor * lut_d4 = nullptr;  // [4, 1024, n_sg] I8 Direct LUT (optional)
        ggml_tensor * lut_d2 = nullptr;  // [2, 1024, n_sg] I8 Direct LUT (optional)
        // Exact per-expert 256B-aligned code bytes read from `lutvq_index` at load time
        // so ownership fitting and image admission account for variable-mode experts exactly.
        std::vector<uint64_t> expert_codes_bytes;
        // Exact replicated per-owner LUT + Q256 signs overhead bytes for this projection.
        uint64_t fixed_lut_bytes = 0;
    };
    LutVqPartTensors lutvq[3];

    // Shared expert
    ggml_tensor * ffn_gate_shexp     = nullptr;  // [n_embd, n_ff_exp]
    ggml_tensor * ffn_up_shexp       = nullptr;  // [n_embd, n_ff_exp]
    ggml_tensor * ffn_down_shexp     = nullptr;  // [n_ff_exp, n_embd]

    // ── HC FFN ───────────────────────────────────────────────────────
    ggml_tensor * hc_ffn_fn          = nullptr;  // [n_hc * n_embd, hc_mix_dim] F16
    ggml_tensor * hc_ffn_scale       = nullptr;  // [3] F32
    ggml_tensor * hc_ffn_base        = nullptr;  // [n_hc] F32
};

// ─── Global weights ─────────────────────────────────────────────────────

struct DeepSeek4Weights {
    ggml_mixed_mmq_policy mixed_mmq_policy = GGML_MIXED_MMQ_DEFAULT;
    ggml_context *        ctx     = nullptr;
    ggml_backend_t        backend = nullptr;
    ggml_backend_buffer_t buf     = nullptr;
    // Optional row-split buffer for selected dense projections. The buffer
    // owns per-device allocations while the tensor metadata stays in ctx.
    ggml_backend_buffer_t dense_split_buf = nullptr;
    // Holds each layer's native_selection_bias and protected_mask.
    ggml_context *        routing_ctx = nullptr;
    ggml_backend_buffer_t routing_buf = nullptr;

    // Global tensors
    ggml_tensor * tok_embd       = nullptr;  // [n_embd, n_vocab]
    ggml_tensor * out_norm       = nullptr;  // [n_embd]
    ggml_tensor * output         = nullptr;  // [n_embd, n_vocab]
    ggml_tensor * lutvq_q256_signs = nullptr; // [256] I8 Rademacher signs (optional, LUT-VQ)

    // Output HC (final residual stream merge before lm_head)
    ggml_tensor * output_hc_fn    = nullptr;  // [n_hc * n_embd, hc_mix_dim]
    ggml_tensor * output_hc_scale = nullptr;  // [3]
    ggml_tensor * output_hc_base  = nullptr;  // [n_hc]

    std::vector<DeepSeek4Layer> layers;

    CpuEmbedder embedder;

    // ── Architecture metadata ────────────────────────────────────────
    // Model family, general.architecture: "deepseek4" (V4 Flash) or
    // "deepseek41" (V4.1 Flash). Metadata keys are read as `arch + "."`.
    std::string arch      = "deepseek4";
    // general.source.revision: the checkpoint commit the file was converted
    // from, when the converter recorded it (a vision projector must match).
    std::string source_revision;
    int n_layer           = 43;
    int n_embd            = 4096;
    int n_vocab           = 129280;
    int n_head            = 64;
    int n_head_kv         = 1;     // single KV head (MLA)
    int head_dim          = 512;   // = value_dim for DS4
    int n_rot             = 64;    // partial RoPE rotation dims
    int n_out_group       = 8;     // grouped output projection
    // Cluster rank slices held instead of the full tensors (TargetLoadPlan
    // slice_*): query heads and shared-expert intermediate units kept, 0 =
    // the full tensors. The model's n_head / n_ff_exp stay the global ones.
    int cluster_heads_local = 0;
    int cluster_shexp_ff_local = 0;

    // Low-rank attention dimensions
    int n_lora_q          = 1024;  // Q low-rank bottleneck
    int n_lora_o          = 1024;  // output low-rank dim

    // MoE
    int n_expert          = 256;
    int n_expert_used     = 6;
    int n_expert_shared   = 1;
    int n_ff_exp          = 2048;
    int n_hash_layer      = 3;     // first 3 layers use hash routing
    float expert_weight_scale = 1.5f;

    // Compression
    int n_swa             = 128;   // raw SWA window size
    int n_indexer_head    = 64;
    int n_indexer_head_dim = 128;
    int n_indexer_top_k   = 512;

    // HC (Hierarchical Controller)
    int n_hc              = 4;
    int n_hc_sinkhorn_iter = 20;

    // Per-layer compression ratios (0 = no compression; V4: 4 or 128;
    // V4.1: 2 or 1).
    std::vector<uint32_t> compress_ratios;

    // Compressed-cache ownership. Every compressing layer keeps its ratio, but
    // only kv source layers run a compressor and write compressed rows; the
    // layers after a source read that source's rows. Index source layers score
    // the shared index keys and hand their top-k to the layers after them.
    // V4 declares no sources: every compressing layer is its own kv source and
    // every ratio-4 layer its own index source, so every kv_src[il] == il.
    std::vector<int>     kv_source_layer_ids;     // declared or inferred, ascending
    std::vector<int>     index_source_layer_ids;
    std::vector<int>     kv_src;                  // per layer: owner of its compressed rows
    std::vector<int>     idx_src;                 // per layer: owner of its top-k
    std::vector<uint8_t> kv_source_flags;         // per layer: is a kv source
    std::vector<uint8_t> index_source_flags;      // per layer: is an index source
    bool shared_comp_cache = false;               // some layer reads another layer's rows

    // Forward-pass rules that differ between the families, set by the loader
    // and defaulting to V4. The graph tests these, never the architecture
    // name; docs/DS41.md ("One backend, behavior rules") lists them all.
    bool attn_q_head_norm = true;    // unit-RMS per query head after wq_b (V4 only)
    bool hc_staggered_pre = false;   // V4.1 pre-mix: see ds4_hc_collapse in the graph
    // Indexer. V4 selects per ratio-4 layer on the sparse attention paths and
    // rotates queries and keys (Hadamard) before their FP4 round trip. V4.1
    // selects at every index source on every path, hands the selection to the
    // layers after it (idx_src), and quantizes without the rotation.
    bool shared_index_topk = false;
    bool indexer_rotate = true;

    // Candidate block pre-selection (V4.1): the index sources after
    // candidate_source_layer restrict their top-k to the candidate blocks
    // that layer selected. -1 = off. An exact no-op until more than
    // candidate_topk_blocks * candidate_block_size compressed rows.
    int candidate_source_layer = -1;
    int candidate_topk_blocks  = 0;
    int candidate_block_size   = 0;

    // Engram n-gram hash memory (V4.1): hash constants as written by the
    // converter (deepseek41.engram.*) and where each layer's table lives.
    struct Engram {
        std::vector<int>      layer_ids;
        int                   n_heads   = 0;
        int                   key_len   = 0;
        int                   max_ngram = 0;
        std::vector<uint64_t> multipliers;  // [n_engram_layers * max_ngram]
        std::vector<uint64_t> primes;       // [n_engram_layers * (max_ngram - 1) * n_heads]
        std::vector<uint64_t> offsets;      // same shape as primes
        std::vector<int32_t>  token_map;    // [n_vocab] compressed token ids
        int32_t               pad_id = -1;  // already compressed
        std::vector<uint64_t> rows;         // [n_engram_layers] table rows = sum of that layer's primes
        // Where each layer's table lives when the GGUF embeds it
        // (blk.N.engram_embd, I8 [row_bytes, rows]: 256 E4M3 + 8 E8M0 block
        // scales per row). Never mapped; rows are pread on demand.
        struct Table {
            int      layer_id    = -1;
            uint64_t file_offset = 0;   // absolute byte offset in the GGUF
            uint64_t rows        = 0;
            uint32_t row_bytes   = 0;
            int      ggml_type   = -1;  // ggml_type of the tensor as stored
        };
        std::vector<Table>    tables;
        bool present() const { return !layer_ids.empty(); }
    } engram;
    // The hash and the open tables (set by the backend after load; null when
    // the model has no Engram layers). Every forward path applies it.
    std::shared_ptr<const DeepSeek4EngramRuntime> engram_runtime;

    // RoPE
    float rope_freq_base        = 10000.0f;
    float rope_scale_factor     = 16.0f;
    float rope_yarn_beta_fast   = 32.0f;
    float rope_yarn_beta_slow   = 1.0f;
    float compress_rope_freq_base = 160000.0f;
    uint64_t rope_orig_ctx      = 65536;

    // Norms
    float rms_eps         = 1.0e-6f;
    float hc_eps          = 1.0e-6f;   // RMS eps of the HC mixes (V4.1: rms_eps)

    // SwiGLU
    float swiglu_clamp_exp = 10.0f;

    // Tokenizer special tokens from GGUF metadata.
    int32_t eos_id      = -1;
    int32_t eos_chat_id = -1;

    // MoE hybrid placement (deprecated — layer split replaces expert split)
    bool moe_hybrid       = false;

    // Runtime serving policy. These values are set by the backend after the
    // GGUF is loaded; they are not model metadata.
    int  routed_expert_top_k  = 0;  // 0 = model default (n_expert_used)
    int  verify_expert_budget = 0;  // 0 = off; cross-batch MoE-Spec cap on verify batches
    // Routing adjustments loaded with the model (--ds4-router-bias,
    // --ds4-protected-experts), [n_layer * n_expert] each, empty when unused.
    // The delta is already added to every ffn_exp_probs_b; host routing
    // subtracts it again to find a token's native top-k.
    std::vector<float>   router_bias_delta;
    std::vector<uint8_t> protected_experts;
    // Host copy of every layer's selection bias (exp_probs_b with the router
    // bias applied), [n_layer * n_expert], taken once after the adjustments.
    // Empty when a layer has no F32 bias; host routing then reads the device.
    std::vector<float>   selection_bias_host;
    bool fused_decode        = false;
    bool fused_verify_f16_kv = false;

    std::shared_ptr<LoraWeights> lora;
};

// True when the image router biases were loaded, i.e. the backend was started
// with a vision projector.
inline bool ds4_image_capable(const DeepSeek4Weights & w) {
    return !w.layers.empty() && w.layers.front().ffn_gate_bias_vl != nullptr;
}

inline bool deepseek4_is_eos_tok(int tok, const DeepSeek4Weights & w) {
    return (w.eos_chat_id >= 0 && tok == w.eos_chat_id)
        || (w.eos_id >= 0 && tok == w.eos_id);
}

// Source-layer indirection. The loader always fills the arrays; weights built
// by hand (tests) fall back to the V4 rule: every compressing layer owns its
// rows and the ratio-4 layers carry the indexer.
// DeepSeek V4.1 Flash (general.architecture = deepseek41), as opposed to
// V4 Flash and V4 Flash Vision (deepseek4). For images the families differ in
// kind, not in tuning: V4.1's decoder attends causally over an image (its
// router and Engram are what see image positions) and its encoder projects
// into 5120 dimensions; V4 Vision's image blocks attend within themselves.
inline bool deepseek4_is_v41(const DeepSeek4Weights & w) {
    return w.arch == "deepseek41";
}

inline bool deepseek4_is_kv_source(const DeepSeek4Weights & w, int il) {
    if (il < 0 || (size_t) il >= w.compress_ratios.size()) return false;
    if (w.kv_source_flags.empty()) return w.compress_ratios[(size_t) il] > 0;
    return w.kv_source_flags[(size_t) il] != 0;
}
inline bool deepseek4_is_index_source(const DeepSeek4Weights & w, int il) {
    if (il < 0 || (size_t) il >= w.compress_ratios.size()) return false;
    if (w.index_source_flags.empty()) return w.compress_ratios[(size_t) il] == 4;
    return w.index_source_flags[(size_t) il] != 0;
}
// Layer whose compressed rows (and index keys) `il` attends over.
inline int deepseek4_kv_source_layer(const DeepSeek4Weights & w, int il) {
    return (il >= 0 && (size_t) il < w.kv_src.size()) ? w.kv_src[(size_t) il] : il;
}

// ─── KV Cache ───────────────────────────────────────────────────────────

// Per-layer compressor rolling state
struct DeepSeek4CompressorState {
    ggml_tensor * state_kv    = nullptr;  // [window_size, head_dim] rolling buffer
    ggml_tensor * state_score = nullptr;  // [window_size, head_dim] rolling scores
};

// Device-resident snapshot of the ratio-4 previous-window rows immediately
// after the first flush in a q5 verification step. A q5 batch that begins at
// position 3 mod 4 can flush twice; retaining this intermediate state lets a
// rejected prefix commit the first window without replaying the target.
struct DeepSeek4SpecBoundaryCheckpointLayer {
    ggml_tensor * attn_kv_src = nullptr;
    ggml_tensor * attn_kv_dst = nullptr;
    ggml_tensor * attn_score_src = nullptr;
    ggml_tensor * attn_score_dst = nullptr;
    ggml_tensor * index_kv_src = nullptr;
    ggml_tensor * index_kv_dst = nullptr;
    ggml_tensor * index_score_src = nullptr;
    ggml_tensor * index_score_dst = nullptr;
};

struct DeepSeek4SpecBoundaryCheckpoint {
    std::vector<DeepSeek4SpecBoundaryCheckpointLayer> layers;
    bool available = false;

    void clear() {
        layers.clear();
        available = false;
    }
};

// Per-layer cache
struct DeepSeek4LayerCache {
    // Raw SWA ring buffer
    ggml_tensor * raw_kv      = nullptr;  // [n_swa, head_dim] ring buffer

    // Compressed KV (grows during inference)
    ggml_tensor * comp_kv     = nullptr;  // [comp_cap, head_dim] compressed rows
    int           n_comp      = 0;        // current number of compressed rows

    // Indexer compressed KV (for ratio-4 layers with indexer)
    ggml_tensor * index_comp_kv = nullptr;  // [n_indexer_head * indexer_head_dim, index_comp_cap]
    int           n_index_comp  = 0;

    // Compressor rolling state
    DeepSeek4CompressorState attn_compressor;
    DeepSeek4CompressorState indexer_compressor;

    // Raw-window floor for a decoder bounded replay (do_prefill): a batched
    // step at kv_start sees only the raw rows at positions >= swa_floor.
    // 0 everywhere else, and reset before the prefill returns.
    int swa_floor = 0;
};

// Per-shard runtime state for deepseek4_step_layer_range (host-side HC weight
// cache + cached decode graphs). Defined in deepseek4_graph.cpp; owned by the
// DeepSeek4Cache below and released by free_deepseek4_cache().
struct DeepSeek4LayerRangeCache;

struct Ds4PrefillPipeline;  // deepseek4_graph.cpp

// One step of a whole-prompt layer-major prefill (deepseek4_prefill_layer_major):
// the step runs one layer over one band of the prompt, so the staggered
// pre-mix of each token crosses the steps here, and the band's index
// selection lives at its own columns of the selection store.
struct DeepSeek4LayerMajorBand {
    std::vector<float> * staggered_pre = nullptr;  // [n_tokens][n_hc], in and out
    int selection_first = 0;                        // column of the band's first token
    int selection_columns = 0;                      // tokens of the whole pass
    // Optional [n_hc * n_embd, selection_columns] F32 residual on the target
    // device: a band reads its input (after layer 0) and writes its output
    // there instead of crossing the host link every layer.
    ggml_tensor * device_residual = nullptr;
    // Optional per-band Engram keys: read at the band's first Engram layer,
    // reused at the next (they depend only on the band's tokens).
    std::vector<float> * engram_keys = nullptr;
    // Cluster ranks: set once the band's keys (every Engram layer's rows)
    // came from rank 0, so later Engram layers of the band skip the broadcast.
    uint8_t * engram_keys_shared = nullptr;
    // Pipelined prefill (LUCE_DS4_PREFILL_PIPELINE): which set of prefill HC
    // graphs this band uses (bands alternate, so a band's deferred FFN join
    // keeps its own tensors), and the pass's pipeline state.
    int graph_slot = 0;
    Ds4PrefillPipeline * pipeline = nullptr;
};

// The last band of a layer-major pass that stopped early (bounded replay):
// its rows' residual and staggered pre-mix after the last layer run, and its
// columns in the pass's selection store, for a band call over the rest.
struct DeepSeek4LayerMajorTail {
    int rows = 0;
    int selection_first = 0;
    int selection_columns = 0;
    std::vector<float> residual;  // [rows][n_hc * n_embd]
    std::vector<float> pre;       // [rows][n_hc]
};


// Expert-parallel cluster runtime (deepseek4_cluster.h). Non-null only when
// the backend runs as one rank of a cluster; the forward then masks routes to
// other ranks' experts and all-reduces the routed partial.
struct Ds4ClusterRuntime;

struct DeepSeek4Cache {
    // Set by DeepSeek4Backend when it runs as a cluster rank; owned by the
    // backend, never freed here. nullptr keeps every forward path unchanged.
    Ds4ClusterRuntime * cluster_rt = nullptr;

    int cur_pos  = 0;
    int max_ctx  = 0;
    int n_layer  = 0;
    size_t max_request_images = MAX_REQUEST_IMAGES;  // 0 = unlimited

    std::vector<DeepSeek4LayerCache> layers;
    PrefillAttentionMode prefill_mode = PrefillAttentionMode::Exact;
    // A failed pipelined prefill is retried with the pipeline off (one band
    // in flight, the same bands); see DeepSeek4Backend::generate.
    bool pipeline_off = false;

    // HC residual streams: [n_hc * n_embd] persistent state
    ggml_tensor * hc_state    = nullptr;  // [n_hc * n_embd]

    // The tokens the Engram hash of the next positions reads (V4.1).
    DeepSeek4EngramTokens engram_tokens;

    // Set while a whole-prompt layer-major prefill runs its layer x band steps.
    const DeepSeek4LayerMajorBand * layer_major_band = nullptr;

    // Lazily created on the first deepseek4_step_layer_range call.
    DeepSeek4LayerRangeCache * layer_range_cache = nullptr;

    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
};

struct DeepSeek4PagedLayerCache : DeepSeek4LayerCache {
    uint32_t ratio = 0;
    uint64_t physical_rows = 0;
};

struct DeepSeek4PagedCache {
    std::unique_ptr<PagedKvPool> pool;
    DeepSeek4PagedCachePlan plan;
    std::vector<DeepSeek4PagedLayerCache> layers;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    // Dedicated bounded gathered-reference graph cache (opaque here because
    // its implementation shares the fused verifier's private machinery).
    void * gathered_runtime = nullptr;
    // Per slot: the tokens the Engram hash of its next positions reads.
    std::vector<DeepSeek4EngramTokens> engram_tokens;
};

struct DeepSeek4Snapshot;

struct DeepSeek4RawRingSpan {
    int row = 0;
    int count = 0;
};

struct DeepSeek4Head4Tail2Routes {
    ggml_tensor * head_ids = nullptr;
    ggml_tensor * head_weights = nullptr;
    ggml_tensor * tail_ids = nullptr;
    ggml_tensor * tail_weights = nullptr;
};

// ─── Configuration ──────────────────────────────────────────────────────

struct DeepSeek4BackendConfig {
    std::string  model_path;
    std::string  mmproj_path;
    int          mmproj_gpu   = -1;    // vision encoder GPU; -1 = the target's
    size_t       max_request_images = MAX_REQUEST_IMAGES;  // 0 = unlimited
    std::string  draft_path;   // DSpark drafter; empty falls back to LUCE_DS4_DRAFT
    DevicePlacement device;
    DevicePlacement draft_device;  // auto backend: LUCE_DS4_DRAFT_GPU/_BACKEND, else the target
    int          stream_fd    = -1;
    int          chunk        = 512;   // prefill chunk size
    PrefillAttentionMode prefill_mode = PrefillAttentionMode::Exact;
    int          max_ctx      = 0;     // 0 = auto from SWA + compression capacity
    int          expert_top_k         = 0;  // 0 = use all model-routed experts
    int          verify_expert_budget = 0;  // 0 = off; MoE-Spec verify expert cap
    bool         fused_decode = false; // single-graph GPU decode
    bool         fused_verify_f16_kv = false; // F16 KV in batched verifier attention
    bool         paged_attention = false;
    int          max_concurrency = 1;
    long long    kv_pool_tokens = 0;
    std::string  expert_placement_path;   // three-tier expert ownership (JSON)
    std::string  router_bias_path;        // f32 [n_layer][n_expert] selection bias delta
    std::string  protected_experts_path;  // {"layer": [expert ids]} (JSON)
    // Expert-parallel cluster rank (--cluster-*); size 0 = a single box.
    cluster::ClusterConfig cluster;
    std::vector<LoraAdapterSpec> loras;
};

// ─── Function declarations ──────────────────────────────────────────────

// Select compressed rows plus the saved raw suffix of a batched verifier.
// Indices are relative to the end of the physical raw ring. Causal visibility
// remains in the attention mask; saving a row does not make it visible to all lanes.
ggml_tensor * deepseek4_indexed_attention_rows(
    ggml_context * ctx, ggml_tensor * compressed_topk,
    int compressed_rows, int preserved_rows);

// Snapshot the raw rows a cached verifier is about to overwrite. Expand this
// tensor before the ring writes; row indices are supplied again on each replay.
ggml_tensor * deepseek4_preserve_raw_rows(
    ggml_context * ctx, ggml_tensor * raw_kv, ggml_tensor * rows);

// An I32 graph input and the values the caller uploads before computing.
struct DeepSeek4I32ArrayBinding {
    ggml_tensor *          tensor = nullptr;
    std::vector<int32_t>   values;
};

// The indexer's top-k compressed rows for every query token ([top_k,
// n_tokens] I32, indices into index_comp), or null when no token sees more
// than top_k rows (attention over every visible row is then the same). Tokens
// that see at most top_k rows get [0, top_k) and rely on the causal mask.
//
// With `candidates` (V4.1, w.candidate_source_layer) and more than
// candidate_topk_blocks * candidate_block_size rows, the candidate source
// layer also picks its candidate blocks (candidates->blocks, I32
// [candidate_topk_blocks, n_tokens]) and an index source after it given
// those blocks selects only inside them.
struct DeepSeek4IndexCandidates {
    ggml_tensor * blocks = nullptr;  // in (a later index source) or out (the source)
    bool source = false;
};

ggml_tensor * deepseek4_build_indexer_topk(
    ggml_context * ctx, ggml_tensor * qr_norm, ggml_tensor * cur,
    const DeepSeek4Weights & w, const DeepSeek4Layer & L,
    ggml_tensor * index_comp, int n_comp, int kv_start, int n_tokens, int ratio,
    ggml_tensor * rope_pos, ggml_tensor * visibility_mask,
    std::vector<DeepSeek4I32ArrayBinding> & i32_array_inputs,
    DeepSeek4IndexCandidates * candidates = nullptr);

// model.py select_candidate_blocks: from indexer scores [n_comp, n_tokens]
// (rows a query cannot see at -1e30) and the queries' positions (I32), the
// `topk_blocks` blocks of `block_size` rows with the best row, the block
// holding each query's newest row always among them. I32 [topk_blocks,
// n_tokens]; a partial last block has index n_comp / block_size.
ggml_tensor * deepseek4_candidate_blocks(
    ggml_context * ctx, ggml_tensor * scores, ggml_tensor * positions,
    int ratio, int topk_blocks, int block_size);

// The scores with every row outside the given candidate blocks at -1e30.
ggml_tensor * deepseek4_restrict_to_candidate_blocks(
    ggml_context * ctx, ggml_tensor * scores, ggml_tensor * candidates, int block_size);

// Keep a per-token indexer visibility mask aligned with the scored suffix.
ggml_tensor * deepseek4_indexer_visibility_suffix(
    ggml_context * ctx, ggml_tensor * mask, int first_scored, int n_scored);

// Engram on the host hyper-connection paths (deepseek4_engram_apply.cpp): a
// step reads the Engram rows of its tokens once for every Engram layer
// (`keys`, a no-op without Engram), then each Engram layer updates the HC
// copies entering it. `ctx` is the sequence's n-gram context.
bool ds4_engram_read_keys(const DeepSeek4Weights & w, DeepSeek4EngramTokens & ctx,
                          const int32_t * token_ids, int kv_start, int n_tokens,
                          std::vector<float> & keys, DeepSeek4StepTelemetry * telemetry);
// `token_ids` (optional): the step's ids; image positions among them (ids
// outside the text vocabulary) keep their copies untouched.
bool ds4_engram_apply_host(ggml_backend_t backend, const DeepSeek4Weights & w, int il,
                           const std::vector<float> & keys, float * hc_state, int n_tokens,
                           DeepSeek4EngramApplyRunner & runner,
                           DeepSeek4StepTelemetry * telemetry, const int32_t * token_ids = nullptr);
bool ds4_engram_apply_device(ggml_backend_t backend, const DeepSeek4Weights & w, int il,
                             const std::vector<float> & keys, ggml_tensor * hc_dev, int n_tokens,
                             DeepSeek4EngramApplyRunner & runner,
                             DeepSeek4StepTelemetry * telemetry, const int32_t * token_ids = nullptr);

// The Engram constants and table locations of a GGUF, without loading any
// tensor (tools and tests).
bool deepseek4_read_engram_metadata(const std::string & path, DeepSeek4Weights::Engram & out,
                                    std::string * err);

bool load_deepseek4_gguf(const std::string & path,
                          ggml_backend_t backend,
                          DeepSeek4Weights & out);

bool load_deepseek4_gguf_partial(const std::string & path,
                                  ggml_backend_t backend,
                                  const TargetLoadPlan & plan,
                                  DeepSeek4Weights & out);

void free_deepseek4_weights(DeepSeek4Weights & w);

// Map GGUF tensor names to live DeepSeek4/4.1 base tensors eligible for LoRA.
// For layer-split shards, restrict to [layer_begin, layer_end) and pass
// include_output=true only on the shard that owns the LM head.
std::unordered_map<std::string, const ggml_tensor *> build_deepseek4_lora_target_map(
    const DeepSeek4Weights & w,
    int layer_begin = 0,
    int layer_end = -1,
    bool include_output = true);

// Release graph allocators and host mirrors that retain model tensor pointers.
// This must run before the owning ggml context is destroyed.
void deepseek4_release_runtime_graphs(const DeepSeek4Weights & w);

bool create_deepseek4_cache(ggml_backend_t backend,
                             const DeepSeek4Weights & w,
                             int max_ctx,
                             DeepSeek4Cache & out);

// Per-layer cache geometry implied by the weights (struct and rules in
// deepseek4_paged_cache.h). Single source of truth for create_deepseek4_cache(),
// the paged planner, the cache byte estimate and snapshot declaration and
// validation (deepseek4_snapshot.h), so none of them can disagree on shapes.
DeepSeek4LayerGeometry deepseek4_layer_geometry(const DeepSeek4Weights & w, int layer);
std::vector<DeepSeek4LayerGeometry> deepseek4_layer_geometries(const DeepSeek4Weights & w);
// The compressed rows `il` attends over: its own cache at a kv source (every
// V4 layer), the source's cache at a V4.1 reader. Readers never write there.
template <typename Cache>
inline auto & ds4_comp_cache(Cache & cache, const DeepSeek4Weights & w, int il) {
    return cache.layers[(size_t) deepseek4_kv_source_layer(w, il)];
}
inline int64_t deepseek4_hc_state_elements(const DeepSeek4Weights & w) {
    return (int64_t) w.n_hc * (int64_t) w.n_embd;
}

// Maximum columns one layer-major pass keeps in Ds4IndexSelectionStore:
// at most DS4_LAYER_MAJOR_PROMPT_SPAN plus a bounded-replay SWA tail, bounded
// by max_ctx and floored to DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS to match
// Ds4IndexSelectionStore::ensure().
inline int deepseek4_index_selection_store_columns(const DeepSeek4Weights & w, int max_ctx) {
    if (!w.shared_index_topk) return 0;
    const int clamped_ctx = std::max(0, max_ctx);
    const int max_pass = DS4_LAYER_MAJOR_PROMPT_SPAN + std::max(0, w.n_swa);
    return std::max(std::min(clamped_ctx, max_pass), DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS);
}

inline uint64_t deepseek4_index_selection_store_bytes(const DeepSeek4Weights & w, int max_ctx) {
    const int cols = deepseek4_index_selection_store_columns(w, max_ctx);
    if (cols <= 0) return 0;
    const int rows = w.n_indexer_top_k +
        (w.candidate_source_layer >= 0 ? w.candidate_topk_blocks : 0);
    if (rows <= 0) return 0;
    return (uint64_t) rows * (uint64_t) cols * sizeof(int32_t);
}

// Persistent device memory allocated by create_deepseek4_cache() for one
// cache: per-layer raw/compressed/indexer tensors, HC state, and the V4.1
// shared index-selection store when enabled.
inline uint64_t deepseek4_estimate_cache_bytes(const DeepSeek4Weights & w, int max_ctx) {
    uint64_t total_bytes = 0;
    for (int il = 0; il < w.n_layer; ++il) {
        const DeepSeek4LayerGeometry g = deepseek4_layer_geometry(w, il);
        total_bytes += (uint64_t) g.raw_rows * (uint64_t) g.head_dim * sizeof(uint16_t);
        if (!g.has_comp) continue;
        const uint64_t comp_cap = (uint64_t) g.comp_capacity(max_ctx);
        total_bytes += comp_cap * (uint64_t) g.head_dim * sizeof(uint16_t);
        if (g.has_comp_state()) {
            total_bytes += (uint64_t) g.comp_state_rows * (uint64_t) g.comp_width * sizeof(float) * 2;
        }
        if (g.has_index) {
            // index_comp_kv is per-head. The full multi-head width lives
            // only in fixed-size state scratch and does not scale with context.
            total_bytes += comp_cap * (uint64_t) g.index_dim * sizeof(uint16_t);
            if (g.has_index_state()) {
                total_bytes += (uint64_t) g.index_state_rows * (uint64_t) g.index_state_width * sizeof(float) * 2;
            }
        }
    }

    total_bytes += (uint64_t) w.n_hc * (uint64_t) w.n_embd * sizeof(float);
    total_bytes += deepseek4_index_selection_store_bytes(w, max_ctx);
    return total_bytes;
}

// Persistent primary-GPU KV and staged-prefill cache bytes allocated at load.
// Paged serving allocates the paged KV pool plus one staging cache per slot
// whenever vision is enabled (required) or sparse text staging is requested
// (optional: if staging caches do not fit beside mandatory weights/KV, text
// prefill falls back into the batch).
struct DeepSeek4PrimaryKvPlan {
    uint64_t required_bytes = 0;
    uint64_t optional_staging_bytes = 0;
};

// Sequential chunked text staging (!staged_pass_supported()) runs at most one
// text prompt's staging chunk at a time, so all slots share a single staging
// cache instead of allocating max_concurrency full-context caches.
inline bool deepseek4_shared_text_staging(const DeepSeek4Weights & w,
                                          bool with_vision,
                                          PrefillAttentionMode prefill_mode,
                                          bool assume_moe_hybrid = false) {
    if (with_vision || prefill_mode != PrefillAttentionMode::Sparse) return false;
    return assume_moe_hybrid || w.moe_hybrid || w.hc_staggered_pre ||
           w.engram_runtime != nullptr;
}

inline bool deepseek4_plan_primary_kv_bytes(const DeepSeek4Weights & w,
                                            int max_ctx,
                                            bool paged_attention,
                                            int max_concurrency,
                                            uint64_t kv_pool_tokens,
                                            bool with_vision,
                                            PrefillAttentionMode prefill_mode,
                                            DeepSeek4PrimaryKvPlan & out,
                                            bool assume_moe_hybrid = false) {
    out = {};
    if (max_ctx <= 0) return false;
    const uint64_t single_cache = deepseek4_estimate_cache_bytes(w, max_ctx);
    if (!paged_attention) {
        out.required_bytes = single_cache;
        return true;
    }
    if (max_concurrency <= 0) return false;
    uint32_t physical_blocks = 0;
    DeepSeek4PagedCachePlan paged_plan;
    if (!plan_deepseek4_paged_pool_blocks(
            (uint32_t) max_ctx, (uint32_t) max_concurrency, kv_pool_tokens,
            physical_blocks) ||
        !plan_deepseek4_paged_cache(
            (uint32_t) w.head_dim, (uint32_t) w.n_indexer_head_dim,
            (uint32_t) max_concurrency, (uint32_t) max_ctx,
            physical_blocks, deepseek4_layer_geometries(w), paged_plan)) {
        return false;
    }
    out.required_bytes = paged_plan.total_persistent_bytes;

    const bool stage_text = prefill_mode == PrefillAttentionMode::Sparse;
    if (with_vision || stage_text) {
        const uint64_t slots = deepseek4_shared_text_staging(
                                   w, with_vision, prefill_mode, assume_moe_hybrid)
            ? 1ULL
            : (uint64_t) max_concurrency;
        if (single_cache > 0 && slots > UINT64_MAX / single_cache) return false;
        const uint64_t staging_bytes = single_cache * slots;
        if (with_vision) {
            if (out.required_bytes > UINT64_MAX - staging_bytes) return false;
            out.required_bytes += staging_bytes;
        } else {
            out.optional_staging_bytes = staging_bytes;
        }
    }
    return true;
}

void free_deepseek4_cache(DeepSeek4Cache & c);
uint64_t deepseek4_cache_index_selection_bytes(const DeepSeek4Cache & c);
bool create_deepseek4_paged_cache(ggml_backend_t backend,
                                  const DeepSeek4Weights & w,
                                  uint32_t slots, uint32_t max_ctx,
                                  uint32_t physical_blocks,
                                  DeepSeek4PagedCache & out);
// Copies the first n_tokens of a single-request cache (prefilled from position
// 0) into one paged slot: the raw SWA ring, the completed compressed and
// indexer rows through the slot's block table, and the compressor states.
// Both caches must come from the same weights. The slot's first n_tokens
// blocks must already be in block_table.
bool import_deepseek4_paged_slot(const DeepSeek4Cache & src, int n_tokens,
                                 DeepSeek4PagedCache & dst, uint32_t slot,
                                 const int32_t * block_table, uint32_t block_table_len,
                                 std::string & error,
                                 uint32_t skip_blocks = 0);
bool import_deepseek4_paged_blocks(const DeepSeek4Cache & src,
                                   uint32_t first_block, uint32_t end_block,
                                   DeepSeek4PagedCache & dst,
                                   const int32_t * block_table, uint32_t block_table_len,
                                   std::string & error);
bool export_deepseek4_paged_blocks_to_staging(const DeepSeek4PagedCache & src,
                                              const int32_t * block_table, uint32_t block_table_len,
                                              uint32_t first_block, uint32_t end_block,
                                              DeepSeek4Cache & dst,
                                              std::string & error);
bool restore_deepseek4_paged_slot(const DeepSeek4Snapshot & snap,
                                  const DeepSeek4Snapshot * rows_from,
                                  DeepSeek4PagedCache & dst, uint32_t slot,
                                  const int32_t * block_table, uint32_t block_table_len,
                                  uint32_t shared_prefix_blocks,
                                  std::string & error);
void reset_deepseek4_paged_slot(DeepSeek4PagedCache & c, uint32_t slot);
void free_deepseek4_paged_cache(DeepSeek4PagedCache & c);
struct Ds4VerifyWindowRows;
struct DeepSeek4ResidualDump;

// Optional hooks for batched DSpark speculative verification on paged slots.
// All fields are optional; leaving spec_hooks null preserves plain AR decode.
struct Ds4PagedSpecHooks {
    const std::vector<int> * capture_layer_ids = nullptr;  // e.g. {37, 38, 39}
    std::vector<float> *     capture_out = nullptr;         // [n_cap * n_embd * lanes]
    Ds4VerifyWindowRows *    window_rows = nullptr;         // ratio-2 device rows [layer][lane]
};

// Exact gathered-reference decode for up to DEEPSEEK4_MAX_PAGED_SEQUENCES
// independent lanes (or up to DEEPSEEK4_MAX_GATHERED_ROWS chronological rows
// across slots for batched DSpark verification). Inputs are lane-major;
// negative slots are inactive padding lanes. `logit_lanes` marks the lanes
// that need full host logits. `out_logits` is empty when none do; otherwise it
// is [n_vocab, lanes], with unrequested rows zeroed.
bool deepseek4_paged_gathered_step(
    ggml_backend_t backend, int device, const DeepSeek4Weights & w,
    DeepSeek4PagedCache & cache, const float * embeddings,
    const int32_t * token_ids, const int64_t * positions,
    const int32_t * slots, uint32_t lanes, const int32_t * block_tables,
    uint32_t block_table_stride, bool bucket_history,
    const uint8_t * logit_lanes,
    std::vector<float> & out_logits, std::vector<int32_t> & out_argmax,
    MoeHybridStorage * moe_hybrid = nullptr,
    MoeHybridRoutingStats * routing_stats = nullptr,
    DeepSeek4StepTelemetry * telemetry = nullptr,
    Ds4PagedSpecHooks * spec_hooks = nullptr,
    DeepSeek4ResidualDump * residual_dump = nullptr,
    int residual_dump_lane = -1);
void log_deepseek4_step_telemetry(
    const char * phase, int tokens, int steps, double wall_s,
    const DeepSeek4StepTelemetry & telemetry);
void deepseek4_release_paged_gathered_runtime(DeepSeek4PagedCache & cache);
// Drop the paged runtime's cached gathered decode graphs and their scheduler
// buffers, which grow with each lane's history; the next step rebuilds its
// shape. Model mirrors, KV and slot state stay.
void deepseek4_release_paged_gathered_graphs(DeepSeek4PagedCache & cache);
void reset_deepseek4_cache(DeepSeek4Cache & c);
// Release only reproducible large-batch graph arenas after prefill. KV/model
// state and the DSpark feature tail remain live for the following decode.
void deepseek4_release_prefill_scratch(DeepSeek4Cache & c,
                                       MoeHybridStorage * moe_hybrid);
// LUCE_DS4_PREFILL_PIPELINE: the minimum band count of a pipelined
// layer-major prefill (0 = no pipeline).
int deepseek4_prefill_pipeline_bands();
// The bands a pipelined layer-major pass runs: each caller band as
// max(pipeline_bands, 2) equal parts of at least 64 rows, the remainder rows
// first. The parts depend on each band alone.
std::vector<int> deepseek4_pipeline_parts(const std::vector<int> & bands, int pipeline_bands);
// Before a prefill retry: retire the prefill arenas, the cached decode and
// verify graphs and the owner graph caches. KV, snapshots and the index
// selection store stay.
void deepseek4_release_retry_scratch(DeepSeek4Cache & c,
                                     MoeHybridStorage * moe_hybrid);
// Retire all disposable decoder/owner graphs before the vision tower uses the
// shared scratch allowance. KV and saved snapshots are left intact.
void deepseek4_release_image_scratch(DeepSeek4Cache & c,
                                     MoeHybridStorage * moe_hybrid);
// Invalid/future raw-ring rows after all writes of a batched verifier.
// Each span is bounded by n_swa, including batches that overwrite the full ring.
int deepseek4_verify_raw_mask_spans(
    int kv_start, int n_swa, int q, int lane, DeepSeek4RawRingSpan spans[2]);
int deepseek4_previous_raw_ring_spans(
    int kv_start,
    int n_swa,
    DeepSeek4RawRingSpan spans[2]);
bool build_deepseek4_head4_tail2_routes(
    ggml_context * ctx,
    ggml_tensor * selected,
    ggml_tensor * router_weights,
    int n_tokens,
    DeepSeek4Head4Tail2Routes & out);

// Largest prefix of [kv_start, kv_start + n_tokens) that reaches at most the
// next learned-compressor boundary. Multi-token dynamic forwards split on
// this prefix so state writes after a boundary cannot race ahead of pooling.
int deepseek4_safe_compressor_batch_tokens(const DeepSeek4Weights & w,
                                           int kv_start,
                                           int n_tokens);

// Sets up the device cache for the experts the hybrid storage streams from
// the model file (see common/moe_hybrid_expert_cache.h).
bool init_deepseek4_streamed_expert_cache(
    const DeepSeek4Weights &      w,
    const MoeHybridStorage &      hybrid,
    const MoeExpertCacheOptions & opts,
    MoeStreamedExpertCache &      cache,
    std::string *                 err);

// Forward: single step (prefill chunk or decode token).
// embed: [n_embd, n_tokens] input embeddings (post-embedding lookup).
// hc_state: [n_hc * n_embd] persistent HC residual (updated in-place).
// Returns logits for last token.
struct Ds4VerifyHooks;

bool deepseek4_step(
    ggml_backend_t              backend,
    int                         device,
    const DeepSeek4Weights &    w,
    DeepSeek4Cache &            cache,
    const float *               embed,
    int                         n_tokens,
    int                         kv_start,
    std::vector<float> &        out_logits,
    MoeHybridStorage *          moe_hybrid = nullptr,
    const int32_t *             token_ids = nullptr,
    MoeHybridStreamEngine *     stream_engine = nullptr,
    DeepSeek4StepTelemetry *    telemetry = nullptr,
    MoeHybridRoutingStats *     routing_stats = nullptr,
    Ds4VerifyHooks *            verify_hooks = nullptr,
    MoeExpertComputeRuntime *   expert_runtime = nullptr,
    bool                        need_logits = true,
    DeepSeek4ResidualDump *     residual_dump = nullptr);

// Optional hooks for the DSpark spec-decode batched verify (deepseek4_dspark).
// When set on a multi-token deepseek4_step_layer_range call they add: per-layer
// mean-over-HC feature capture and full per-position logits. Null on the normal
// (23 tok/s) decode path so it is completely unaffected.
// Rows a verify batch wrote into small pooled compressor windows (V4.1 ratio
// 2: a window's state rows are its tokens' projections, pooled when it
// completes). A later token of the batch overwrites the row of an earlier one
// at the same window slot, so a rejection that ends mid-window puts the
// accepted tokens' rows back from here (see the DSpark rollback).
struct Ds4VerifyWindowRows {
    std::vector<std::vector<uint8_t>> kv;     // [layer] -> [batch token][row bytes]
    std::vector<std::vector<uint8_t>> score;
    // The fused verify keeps the rows on the device instead: [layer] -> the
    // verify graph's own row tensors per batch token, valid until that graph
    // slot runs again (a rollback restores them before the next verify).
    std::vector<std::vector<const ggml_tensor *>> kv_dev;
    std::vector<std::vector<const ggml_tensor *>> score_dev;
};

struct Ds4VerifyHooks {
    const std::vector<int> * capture_layer_ids = nullptr;  // e.g. {40,41,42}
    std::vector<float> *     capture_out = nullptr;         // [n_cap*n_embd * n_tokens]
    // Optional relative token range for layer-major feature readback. Generic
    // verifier paths may ignore this and return the complete batch.
    int                      capture_token_begin = 0;
    int                      capture_token_end = -1;        // exclusive; -1 = n_tokens
    std::vector<float> *     all_logits_out = nullptr;      // [n_vocab * n_tokens]
    std::vector<int32_t> *   argmax_out = nullptr;          // [n_tokens], optional GPU result
    bool                     prefer_argmax_only = false;     // skip logits D2H when available
    DeepSeek4SpecBoundaryCheckpoint * boundary_checkpoint_out = nullptr;
    Ds4VerifyWindowRows *    window_rows = nullptr;         // V4.1 tokenwise verify
};

// True for a compressor state that is one pooled window of `ratio` rows
// (V4.1 ratio 2), as opposed to V4's overlapping ratio-4 state or its
// ratio-128 ring.
inline bool deepseek4_is_window_state(const DeepSeek4CompressorState & st, int ratio) {
    return ratio > 1 && ratio < 4 && st.state_kv && st.state_score &&
           st.state_kv->ne[1] == ratio && st.state_score->ne[1] == ratio;
}

// Maximum tokens supported by ds4_try_fused_verify_step for this model:
// ROCMFP2/3_MIX kernels are bounded by GGML_CUDA_DS4_MIX_MMV_MAX_TOKENS (5);
// V4.1 tokenwise verify on non-MIX weights supports up to DS4_TOKENWISE_VERIFY_MAX_TOKENS (6).
int deepseek4_fused_verify_max_tokens(
    const DeepSeek4Weights & w,
    const MoeHybridStorage * hybrid);

bool deepseek4_step_layer_range(
    ggml_backend_t              backend,
    int                         device,
    const DeepSeek4Weights &    w,
    DeepSeek4Cache &            cache,
    std::vector<float> &        hc_state,
    const float *               embed,
    int                         n_tokens,
    int                         kv_start,
    int                         layer_begin,
    int                         layer_end,
    std::vector<float> *        out_logits,
    const int32_t *             token_ids = nullptr,
    DeepSeek4StepTelemetry *    telemetry = nullptr,
    bool                        allow_decode_graph_reuse = true,
    Ds4VerifyHooks *            verify_hooks = nullptr,
    MoeHybridStorage *          moe_hybrid = nullptr,
    MoeExpertComputeRuntime *   expert_runtime = nullptr,
    MoeHybridRoutingStats *     routing_stats = nullptr,
    vision::ImageSpanView       image_spans = {},
    DeepSeek4ResidualDump *     residual_dump = nullptr);

// Whole-prompt layer-major prefill of `bands` (token counts, in order) starting
// at kv_start: every layer runs over all bands before the next layer starts,
// so each streamed expert is read about once per prompt instead of once per
// band. Only the residual copies of every position (n_hc * n_embd floats per
// token) stay in host memory; the rest of a step is sized by its band. Needs
// the mixed-owner (hybrid) tier with batched prefill; produces no logits.
bool deepseek4_prefill_layer_major(
    ggml_backend_t backend, int device, const DeepSeek4Weights & w, DeepSeek4Cache & cache,
    const float * embed, const int32_t * token_ids, int kv_start,
    const std::vector<int> & bands, DeepSeek4StepTelemetry * telemetry,
    MoeHybridStorage * moe_hybrid, MoeExpertComputeRuntime * expert_runtime,
    MoeHybridRoutingStats * routing_stats,
    int layer_end = -1,   // run layers [0, layer_end); -1 = every layer
    DeepSeek4LayerMajorTail * tail = nullptr);  // out: the last band's state

// A layer-major pass keeps its rows' residual on the device when they fit
// beside DS4_LAYER_MAJOR_RESIDUAL_HEADROOM of free memory; else the residual
// stays on the host and the pass runs without the pipeline, much slower.
// The rows that fit in `free_b` (rows * row_bytes + headroom < free_b).
size_t deepseek4_layer_major_residual_rows(size_t free_b, size_t row_bytes);
// The rows `device` can hold now; 0 when none fit or the residual is not
// requested on the device.
int deepseek4_layer_major_device_rows(int device, const DeepSeek4Weights & w);
// How many leading `bands` of a layer-major pass to run now, given the rows
// the device holds (`device_rows`, <= 0: no bound): all of them when they and
// `tail_rows` (the replay rows that join the last band) fit; else the most
// that fit, two at least; all of them when not even the first two fit, since
// their residual is on the host either way. The rest run as the next pass.
int deepseek4_layer_major_pass_bands(const std::vector<int> & bands, int tail_rows, long long device_rows);

// True when deepseek4_step_layer_range's layer-range FFN can join hot and cold
// owners directly on the device instead of combining in host memory. Must stay
// aligned with eval_ds4_layer_range_hybrid_ffn's device_ffn_input check: a
// layer with streamed experts (n_streamed > 0) always runs on the host path
// and never populates block_out / block_out_cold.
bool deepseek4_ffn_device_join_possible(
    bool device_input_enabled,
    int n_streamed,
    bool expert_major_enabled,
    bool cold_on_gpu,
    bool has_distinct_cold_backend,
    int n_hot_stack,
    int n_cold_stack,
    int n_expert,
    bool split_owner_device_join);

// One sequence of a shared prefill pass: `n_tokens` rows of `embed` starting
// at `kv_start` of `cache`, with the sequence's image spans in its own prompt
// positions.
struct DeepSeek4PrefillSeq {
    DeepSeek4Cache *      cache = nullptr;
    const float *         embed = nullptr;       // [n_tokens, n_embd]
    const int32_t *       token_ids = nullptr;   // n_tokens ids (image rows use their marker ids)
    int                   n_tokens = 0;
    int                   kv_start = 0;
    vision::ImageSpanView image_spans;
};

// Prefills several independent sequences in one layer-major pass on a full
// (non-hybrid) GPU model with sparse attention. Attention runs per sequence
// against its own cache; the HC mixing and the MoE FFN run once over all the
// sequences' rows, so every layer's expert weights are read once for all of
// them. Produces no logits and no feature capture.
//
// The pass can run a few layers at a time, so a caller can interleave other
// work (batched decode) between slices: the hidden state stays on the GPU in
// between, and every layer still sees all rows of the pass, so whole-block
// image attention is unchanged. A pass cannot be abandoned half-way without
// leaving its caches' compressor state partly advanced.
class DeepSeek4PrefillPass {
public:
    DeepSeek4PrefillPass() = default;
    DeepSeek4PrefillPass(const DeepSeek4PrefillPass &) = delete;
    DeepSeek4PrefillPass & operator=(const DeepSeek4PrefillPass &) = delete;
    ~DeepSeek4PrefillPass();

    // Validates the sequences and loads their embeddings; `embed` is read
    // here only, `token_ids`, `image_spans` and `cache` until done().
    bool begin(ggml_backend_t backend, int device, const DeepSeek4Weights & w,
               const std::vector<DeepSeek4PrefillSeq> & seqs, std::string & error);
    // Runs up to `count` more layers; after the last one the caches' cur_pos
    // is advanced and done() is true.
    bool run_layers(int count, std::string & error);
    bool done() const { return w_ && next_layer_ >= w_->n_layer; }

private:
    void release();

    ggml_backend_t backend_ = nullptr;
    const DeepSeek4Weights * w_ = nullptr;
    std::vector<DeepSeek4PrefillSeq> seqs_;
    std::vector<int> offset_;
    std::vector<int32_t> ids_;
    std::vector<uint8_t> image_row_;
    bool any_image_ = false;
    int total_ = 0;
    int next_layer_ = 0;
    ggml_context * state_ctx_ = nullptr;
    ggml_backend_buffer_t state_buf_ = nullptr;
    ggml_tensor * state_in_ = nullptr;
    ggml_tensor * state_out_ = nullptr;
};


bool deepseek4_validate_image_batch(
    const DeepSeek4Weights & w, const DeepSeek4Cache & cache,
    const MoeHybridStorage * hybrid, const int32_t * tokens,
    int count, int position, vision::ImageSpanView spans,
    bool & has_images, std::string & error);

bool build_deepseek4_moe_hybrid_storage_from_file(
    const std::string &         path,
    ggml_backend_t              backend,
    const DeepSeek4Weights &    w,
    const MoeHybridPlacement &  placement,
    const MoeHybridConfig *     cfg_override,
    MoeHybridStorage &          out,
    std::string *               err = nullptr);

bool build_deepseek4_moe_hybrid_storage_from_file(
    const std::string &         path,
    ggml_backend_t              backend,
    const DeepSeek4Weights &    w,
    const MoeHybridPlacement &  placement,
    MoeHybridStorage &          out,
    std::string *               err = nullptr);

bool build_deepseek4_moe_hybrid_storage_from_file_with_mmap(
    const std::string &         path,
    ggml_backend_t              backend,
    const DeepSeek4Weights &    w,
    const MoeHybridPlacement &  placement,
    const MoeHybridConfig *     cfg_override,
    MoeHybridStorage &          out,
    std::string *               err = nullptr,
    ggml_backend_t              cold_gpu_backend = nullptr);

// Brings back the hot expert stacks MoeHybridStorage::release_hot_experts()
// freed, on `backend`, from the storage's retained mapping of `path`; the
// shapes come from the (reloaded) weights.
bool rematerialize_deepseek4_moe_hybrid_hot_experts(
    const std::string &         path,
    ggml_backend_t              backend,
    const DeepSeek4Weights &    w,
    MoeHybridStorage &          storage,
    std::string *               err = nullptr);

// Attach each compact GPU owner tensor to the learned decode-table rows for
// the global experts stored in that tensor. Pass `register_cold = false` on
// target-only reinstates where cold stacks stayed resident and registered.
bool register_deepseek4_moe_hybrid_mix_tables(
    const std::string &         path,
    const DeepSeek4Weights &    w,
    MoeHybridStorage &          storage,
    std::string *               err = nullptr,
    bool                        register_cold = true);

// Snapshot
struct DeepSeek4Snapshot {
    int cur_pos = 0;
    ggml_tensor * hc_state_snap = nullptr;
    // Per-layer: raw KV + compressed KV snapshots
    struct LayerSnap {
        ggml_tensor * raw_kv       = nullptr;
        ggml_tensor * comp_kv      = nullptr;
        int           n_comp       = 0;
        ggml_tensor * index_comp_kv = nullptr;
        int           n_index_comp = 0;
        DeepSeek4CompressorState attn_compressor;
        DeepSeek4CompressorState indexer_compressor;
    };
    std::vector<LayerSnap> layers;
    // The Engram n-gram context at cur_pos (host side).
    DeepSeek4EngramTokens engram_tokens;
    // Optional serialization sidecars (ondisk prefix cache). Present when the
    // snapshot was saved with DeepSeek4SnapshotAux or adopted from disk.
    //   meta_snap        I32 [kDeepSeek4SnapMetaBase + 2 * n_layer + kDeepSeek4SnapMetaTail]
    //   last_logits_snap F32 [n_vocab]
    //   spec_feat_snap   F32 [1, max(1, n_spec_feat)]  (logical length in meta)
    ggml_tensor * meta_snap        = nullptr;
    ggml_tensor * last_logits_snap = nullptr;
    ggml_tensor * spec_feat_snap   = nullptr;
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    // false when ctx/buf are shared with (and freed by) another owner, e.g.
    // one merged ondisk context bound into several layer-split shard snapshots.
    bool                  owns_storage = true;
    // State only (deepseek4_snapshot_drop_rows): the compressed and index
    // rows were dropped (one placeholder row each; n_comp and n_index_comp
    // keep the logical counts), and a restore takes them from a deeper
    // snapshot of a prompt that extends this one. What is left is what the
    // position alone determines: the raw window, the compressor windows, HC
    // state, logits and features.
    bool                  state_only = false;
};


}  // namespace luce::common

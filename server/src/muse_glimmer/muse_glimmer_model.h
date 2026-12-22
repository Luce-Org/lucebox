// Muse Glimmer 1.5 30B model weights, loaded in-process (no libllama).
//
// Text backbone: 52-layer dense transformer, GQA 32/2, head_dim=128,
// hidden=6656, ffn=19968, vocab=202048. Hybrid SWA: sliding-window (2048)
// on layers il%4 != 3, full attention every 4th layer. Post-attention and
// post-FFN RMS norms with a separate post_norm_eps (1e-8). Attention output
// gate: sigmoid(wqkv_gate @ pre-attn hidden) * attn_out before o_proj.
// Final logits scaled by output_multiplier then tanh softcap (20).
//
// Public API:
//   bool load_muse_glimmer_model(path, backend, out)
//   void free_muse_glimmer_model(weights)

#pragma once

#include "ggml.h"
#include "internal.h"
#include "common/gguf_mmap.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;
struct ggml_backend;
typedef struct ggml_backend * ggml_backend_t;
struct ggml_backend_buffer;
typedef struct ggml_backend_buffer * ggml_backend_buffer_t;

namespace luce::common {

struct MuseGlimmerLayer {
    ggml_tensor * attn_norm      = nullptr;  // [hidden]
    ggml_tensor * attn_post_norm = nullptr;  // [hidden]
    ggml_tensor * wq             = nullptr;  // [hidden, q_dim]
    ggml_tensor * wk             = nullptr;  // [hidden, kv_dim]
    ggml_tensor * wv             = nullptr;  // [hidden, kv_dim]
    ggml_tensor * wo             = nullptr;  // [q_dim, hidden]
    ggml_tensor * wqkv_gate      = nullptr;  // [hidden, q_dim]
    ggml_tensor * q_norm         = nullptr;  // [head_dim] (qk_scale folded)
    ggml_tensor * k_norm         = nullptr;  // [head_dim] (identity)
    ggml_tensor * ffn_norm       = nullptr;  // [hidden]
    ggml_tensor * ffn_post_norm  = nullptr;  // [hidden]
    ggml_tensor * ffn_gate       = nullptr;  // [hidden, ffn]
    ggml_tensor * ffn_up         = nullptr;  // [hidden, ffn]
    ggml_tensor * ffn_down       = nullptr;  // [ffn, hidden]
    // Zero-copy row stacks over adjacent weights (Qwen3.8-27B glue fusions):
    ggml_tensor * wq_gate        = nullptr;  // wq|wqkv_gate [hidden, 2*q_dim]
    ggml_tensor * wkv            = nullptr;  // wk|wv [hidden, 2*kv_dim]
    ggml_tensor * wq_gate_kv     = nullptr;  // wq|wqkv_gate|wk|wv [hidden, 2*q_dim+2*kv_dim]
    ggml_tensor * ffn_gate_up    = nullptr;  // ffn_gate|ffn_up [hidden, 2*ffn]
    bool          is_swa         = false;    // sliding-window layer
};

struct MuseGlimmerShardSpec {
    ggml_backend_t backend     = nullptr;
    int            layer_begin = 0;
    int            layer_end   = 0;
};

struct MuseGlimmerWeights {
    // Raw ownership: shard_ctxs/shard_bufs/shard_stack_ctxs/embed_mmap are
    // released only by free_muse_glimmer_model(); never move-assign over a live
    // instance without freeing it first (park/unpark does this via free).
    // ctx/stack_ctx/buf/backend alias the last shard (which owns output/out_norm).
    ggml_context *        ctx       = nullptr;
    ggml_context *        stack_ctx = nullptr;
    ggml_backend_t        backend   = nullptr;
    ggml_backend_buffer_t buf       = nullptr;
    std::vector<ggml_context *>        shard_ctxs;
    std::vector<ggml_context *>        shard_stack_ctxs;
    std::vector<ggml_backend_buffer_t> shard_bufs;
    ggml_type             weight_type  = GGML_TYPE_BF16;
    ggml_type             compute_type = GGML_TYPE_BF16;

    ggml_tensor * tok_embd    = nullptr;  // [hidden, vocab] (unused: CPU embedder)
    ggml_tensor * out_norm    = nullptr;  // [hidden]
    ggml_tensor * output      = nullptr;  // [hidden, vocab] (lm_head)

    // CPU embedding path: tok_embd stays in the mmap'd GGUF (get_rows does
    // not support k-quants on the backend).
    CpuEmbedder  embedder;
    GgufMmap     embed_mmap;

    std::vector<MuseGlimmerLayer> layers;

    // Architecture metadata.
    int n_layer    = 52;
    int n_head     = 32;
    int n_head_kv  = 2;
    int n_embd     = 6656;
    int n_ff       = 19968;
    int head_dim   = 128;
    int n_vocab    = 202048;
    int n_ctx_max  = 1048576;
    int swa_window = 2048;
    int swa_pattern = 4;      // full attention every 4th layer
    float rope_theta = 500000.0f;
    float softcap    = 20.0f; // final logit tanh softcap
    float logit_scale = 0.19611613513818404f; // output_multiplier
    int   eos_id     = 200001;
    int   eot_id     = 200008;
    int   image_pad_id   = -1;
    int   image_start_id = -1;
    int   image_end_id   = -1;
};

int  read_muse_glimmer_layer_count(const std::string & gguf_path);

bool load_muse_glimmer_model(const std::string & gguf_path,
                             ggml_backend_t backend,
                             MuseGlimmerWeights & out);

bool load_muse_glimmer_model_sharded(const std::string & gguf_path,
                                     const std::vector<MuseGlimmerShardSpec> & shards,
                                     MuseGlimmerWeights & out);

void free_muse_glimmer_model(MuseGlimmerWeights & w);

} // namespace luce::common
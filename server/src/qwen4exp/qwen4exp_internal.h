// Qwen3.8-Flash-Next (GGUF arch `qwen4exp`) internal weight layout.
//
// The loader fills these structs straight from the GGUF tensor table and the
// backend builds its own ggml graph (not a llama.cpp model).
// `per_layer_token_embd` is read lazily from disk and never uploaded.

#pragma once

#include "internal.h"
#include "qwen4exp_mtp.h"
#include "ggml-cuda.h"
#include "common/gguf_mmap.h"
#include "common/lora.h"
#include "common/moe_hybrid_routing_stats.h"
#include "common/parallel_upload.h"
#include "qwen4exp_hot.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace luce::common {

// Match ggml's calling-thread overrides, restoring them even on early returns.
struct Qwen4ExpCudaScope {
    const bool optimized;
    const ggml_cuda_qwen4exp_profile previous;
    explicit Qwen4ExpCudaScope(bool gfx1151)
        : optimized(gfx1151),
          previous(ggml_backend_cuda_set_qwen4exp_profile(
              gfx1151 ? GGML_CUDA_QWEN4EXP_DEFAULT : GGML_CUDA_QWEN4EXP_OFF)) {}
    ~Qwen4ExpCudaScope() { ggml_backend_cuda_set_qwen4exp_profile(previous); }
    Qwen4ExpCudaScope(const Qwen4ExpCudaScope &) = delete;
    Qwen4ExpCudaScope & operator=(const Qwen4ExpCudaScope &) = delete;
};

struct Qwen4ExpLayer {
    // Hyper-connections (hc_count streams). Norm is [n_embd] reshaped to
    // [n_embd, hc]; down/up are the low-rank [hc_dim, hc_lr] / [hc_lr, hc_dim]
    // mixers; inject is [hc_dim, hc]. Newer GGUFs merge down|inject into one
    // [hc_dim, hc_lr + hc] tensor, from which down and inject are zero-copy views.
    ggml_tensor * hc_attn_norm        = nullptr;
    ggml_tensor * hc_attn_down        = nullptr;
    ggml_tensor * hc_attn_up          = nullptr;
    ggml_tensor * hc_attn_inject      = nullptr;
    ggml_tensor * hc_attn_down_inject = nullptr;
    ggml_tensor * hc_ffn_norm         = nullptr;
    ggml_tensor * hc_ffn_down         = nullptr;
    ggml_tensor * hc_ffn_up           = nullptr;
    ggml_tensor * hc_ffn_inject       = nullptr;
    ggml_tensor * hc_ffn_down_inject  = nullptr;

    // Linear attention (gated delta net). Newer GGUFs merge qkv|gate and beta|alpha;
    // attn_qkv/attn_gate and ssm_beta/ssm_alpha are zero-copy views over them.
    ggml_tensor * attn_qkv       = nullptr;  // fused q|k|v projection
    ggml_tensor * attn_gate      = nullptr;  // the output gate ("z") projection
    ggml_tensor * attn_qkv_gate  = nullptr;  // merged [qkv | gate] when present
    ggml_tensor * ssm_conv1d     = nullptr;  // depthwise causal conv
    ggml_tensor * ssm_alpha      = nullptr;  // per-token alpha input projection
    ggml_tensor * ssm_beta       = nullptr;  // per-token beta input projection
    ggml_tensor * ssm_beta_alpha = nullptr;  // merged [beta | alpha] when present
    ggml_tensor * ssm_alpha_beta = nullptr;  // [n_embd, 2*H_v] f32 view over alpha|beta (adjacent): one step matmul
    ggml_tensor * ssm_a          = nullptr;  // per-head -A parameter
    ggml_tensor * ssm_dt_bias    = nullptr;  // alpha bias
    ggml_tensor * ssm_gate_ba    = nullptr;  // [dt_bias | A] f32 [2*H_v]: steps let the recurrence apply the gates
    ggml_tensor * ssm_norm       = nullptr;
    ggml_tensor * ssm_out        = nullptr;

    // Full attention, 12 layers (every `full_attention_interval`).
    ggml_tensor * wq             = nullptr;  // holds [q|gate] interleaved per head
    ggml_tensor * wk             = nullptr;
    ggml_tensor * wv             = nullptr;
    ggml_tensor * wo             = nullptr;
    ggml_tensor * q_norm         = nullptr;
    ggml_tensor * k_norm         = nullptr;

    // Learned sparse-attention indexer, full-attention layers only.
    ggml_tensor * indexer_q_proj = nullptr;  // [n_embd, indexer_n_head*indexer_head_size]
    ggml_tensor * indexer_k_proj = nullptr;
    ggml_tensor * indexer_q_norm = nullptr;
    ggml_tensor * indexer_k_norm = nullptr;

    // Per-layer embedding (PLE), present on `ple_layer_ids` only.
    ggml_tensor * ple_conv1d     = nullptr;  // [ple_conv_kernel, hc_dim]
    ggml_tensor * ple_key        = nullptr;  // [n_embd, hc_dim]
    ggml_tensor * ple_value      = nullptr;  // [n_embd, n_embd]
    ggml_tensor * ple_norm_conv  = nullptr;
    ggml_tensor * ple_norm_key   = nullptr;
    ggml_tensor * ple_norm_query = nullptr;

    // MoE FFN (all 48 layers).
    ggml_tensor * ffn_gate_inp          = nullptr;  // router
    ggml_tensor * ffn_gate_exps         = nullptr;
    ggml_tensor * ffn_up_exps           = nullptr;
    ggml_tensor * ffn_down_exps         = nullptr;
    // Parallel dual-GPU replica split: copy of routed experts on expert_backend (null when off).
    ggml_tensor * ffn_gate_exps_replica = nullptr;
    ggml_tensor * ffn_up_exps_replica   = nullptr;
    ggml_tensor * ffn_down_exps_replica = nullptr;
    ggml_tensor * ffn_gate_inp_shexp    = nullptr;  // shared-expert scalar gate
    ggml_tensor * ffn_gate_shexp      = nullptr;
    ggml_tensor * ffn_up_shexp        = nullptr;
    ggml_tensor * ffn_down_shexp      = nullptr;

    bool is_full_attention = false;
    bool is_ple            = false;
};

// Lazy direct reader for shard 2's per_layer_token_embd: pread rows from a
// worker pool instead of mmap, so scattered rows do not demand-fault through
// the managed-memory fault handler.
class Qwen4ExpPleReader {
public:
    Qwen4ExpPleReader() = default;
    Qwen4ExpPleReader(const Qwen4ExpPleReader &) = delete;
    Qwen4ExpPleReader & operator=(const Qwen4ExpPleReader &) = delete;
    ~Qwen4ExpPleReader();

    // `path` is shard 2; `tensor_name` is the GGUF tensor to serve rows from.
    // `n_threads` bounds the pread worker pool.
    bool open(const std::string & path, const char * tensor_name,
              int n_threads, std::string & out_error);
    // Open directly from pre-resolved GGUF tensor metadata without re-parsing the shard.
    bool open_at(const std::string & path, size_t file_offset, int64_t head_dim,
                 int64_t n_rows, ggml_type type, size_t file_size,
                 int n_threads, std::string & out_error);
    void close();

    bool available() const { return fd_ >= 0; }
    int64_t n_rows() const { return n_rows_; }
    int64_t head_dim() const { return head_dim_; }
    int64_t row_bytes() const { return row_size_; }

    // Fill dst[slot*head_dim, (slot+1)*head_dim) with row `rows[slot]`
    // dequantized to F32. Thread-safe: POSIX reads with pread, Windows has one
    // descriptor and serializes its seek+read pair with an internal mutex.
    bool gather(const int32_t * rows, int64_t n, float * dst) const;

private:
    int              fd_          = -1;
    void *           mapped_      = nullptr;  // optional POSIX MAP_SHARED view of shard 2 (zero-syscall gather)
    size_t           mapped_size_ = 0;
    size_t           base_        = 0;   // file offset of row 0
    size_t           row_size_    = 0;   // bytes per quantized row
    int64_t          n_rows_      = 0;
    int64_t          head_dim_    = 0;
    int              n_threads_   = 4;
    mutable std::mutex io_mutex_;   // guards the Windows seek+read pair
    ggml_to_float_t  to_float_    = nullptr;
};

// Small derived constants built from the weights: target-resident tensors (raw-gate parameters, QSA's head weights,
// hot-expert lookup tables) and expert-device tensors that survive a target release (output_tail, static read-ahead
// routers). Each group opens a no-alloc context, creates its tensors and commits them as one weights buffer; a group
// of views into the weight buffer is opened and never committed. free() releases every group.
class Qwen4ExpDerived {
public:
    ggml_context * open(size_t n_tensors);
    bool commit(ggml_backend_t backend);   // false: the open group is dropped and its tensors are gone
    void free();
    size_t total_bytes() const;
private:
    std::vector<std::pair<ggml_context *, ggml_backend_buffer_t>> blocks_;
};

// Lightweight target-tensor layout retained across a target-only release
// (`keep_experts=true`) so reinstate skips re-parsing all GGUF shards and
// re-scanning the 248k-token vocabulary.
struct Qwen4ExpKeptSpan {
    size_t        shard         = 0;
    ggml_tensor * tensor        = nullptr;
    uint64_t      file_offset   = 0;
    size_t        file_size     = 0;
    size_t        buffer_offset = 0;
};

struct Qwen4ExpKeptGateBaSource {
    size_t   layer_index  = 0;
    size_t   dt_shard     = 0;
    uint64_t dt_offset    = 0;
    size_t   dt_size      = 0;
    size_t   a_shard      = 0;
    uint64_t a_offset     = 0;
    size_t   a_size       = 0;
};

struct Qwen4ExpKeptTargetPlan {
    bool                          valid              = false;
    std::string                   model_path;
    std::string                   mtp_override;
    std::string                   ple_override;
    int                           mtp_vocab          = 0;
    int                           target_device      = -1;
    std::vector<std::string>      shard_paths;
    std::vector<FileIdentity>     shard_identities;
    size_t                        allocation_size    = 0;
    std::vector<Qwen4ExpKeptSpan> target_spans;
    size_t                        output_shard       = 0;
    uint64_t                      output_file_offset = 0;
    size_t                        output_file_size   = 0;
    std::vector<int32_t>          mtp_vocab_ids;
    std::vector<Qwen4ExpKeptGateBaSource> gate_ba_sources;
    bool                          has_ple            = false;
    std::string                   ple_path;
    uint64_t                      ple_file_offset    = 0;
    int64_t                       ple_head_dim       = 0;
    int64_t                       ple_n_rows         = 0;
    ggml_type                     ple_type           = GGML_TYPE_COUNT;
    size_t                        ple_file_size      = 0;
};

struct Qwen4ExpWeights {
    bool gfx1151 = false;  // Cache profile support at load, before any allocation.
    bool qsa = false;      // The QSA kernels run on the target device (gfx1151, RDNA4).
    // Any supported HIP device (gfx1151 or RDNA4) takes the device-agnostic qwen4exp graph fusions;
    // gfx1151-only kernels (WMMA, MMB, UMA) separately gate on ggml_cuda_qwen4exp_enabled().
    bool graph_fusions() const { return gfx1151 || qsa || expert_gfx1151; }
    ggml_context *        ctx     = nullptr;  // shard 1 tensor descriptors
    // Descriptor contexts of shards 2..N (split GGUFs); `ctx` covers shard 1.
    std::vector<ggml_context *> extra_meta_ctxs;
    ggml_backend_buffer_t buf     = nullptr;
    // Split mode: routed expert stacks live on expert_backend (caller sets it before loading; not owned).
    ggml_backend_t        expert_backend = nullptr;
    ggml_backend_buffer_t expert_buf     = nullptr;
    // An integrated expert device whose carve cannot hold every stack (qwen4exp_carve.h): the stacks past the carve,
    // in locked host memory that device reads directly; expert_buf holds the ones before them. Null: all in expert_buf.
    ggml_backend_buffer_t expert_host_buf = nullptr;
    // A release of the target device only: the expert stacks' buffers, kept on the expert device while nothing else
    // is loaded. The next load_qwen4exp_gguf places the stacks back in them instead of uploading them again.
    ggml_backend_buffer_t kept_expert_buf = nullptr;
    ggml_backend_buffer_t kept_expert_host_buf = nullptr;
    bool                  expert_gfx1151 = false;
    // True when `t` lives in one of the expert device's stack buffers.
    bool on_expert_device(const ggml_tensor * t) const {
        return t && t->buffer && ((expert_buf && t->buffer == expert_buf) ||
                                  (expert_host_buf && t->buffer == expert_host_buf));
    }
    // True when classic expert-offload split placed routed expert weights on expert_backend
    // (false for single-GPU, parallel replica split, and KV-only overflow layouts).
    bool experts_offloaded() const {
        return expert_backend && !replica_split && !layers.empty() && on_expert_device(layers[0].ffn_gate_exps);
    }
    // Split mode: experts the target computes beside the expert device in decode and verify steps (null: none).
    std::unique_ptr<Qwen4ExpHotSet> hot;
    ggml_tensor *              qsa_ones = nullptr;   // [indexer_n_head, 128] f32 ones: QSA's uniform head weights
    // Split mode, per layer, on the expert device: the cold experts' router rows as Q8_0 [n_embd, n_cold] and their
    // expert ids [n_cold], for the expert device's read-ahead of the layer's picks (qwen4exp_graph.cpp; null: none).
    std::vector<ggml_tensor *> ahead_router, ahead_ids;
    // Split mode, on the expert device: the LM head's last rows (`output`'s rows from output->ne[1] - ne[1] on), whose
    // logits that device computes beside the target's (qwen4exp_graph.cpp, build_lm_head; null: the target's all).
    ggml_tensor *              output_tail = nullptr;
    // Parallel dual-GPU replica split (LuceLoop-style): when the whole model fits on GPU 0 and
    // expert_backend is set, GPU 0 keeps 100% of weights for zero-hop T=1..4 decode/verify and prefill
    // while expert_backend holds a full replica of routed experts so wider MTP verify (T>=5)
    // runs ~replica_split_pct% on GPU 0 and ~(100-replica_split_pct)% on GPU 1 concurrently.
    bool                       replica_split     = false;
    int                        replica_split_pct = 68;
    ggml_context *             replica_ctx       = nullptr;
    ggml_tensor *              split_hot_lut     = nullptr;
    std::string                ple_source_path;  // actual file backing ple_reader (explicit --ple or discovered shard)
    Qwen4ExpDerived            derived;              // target-side derived tensors (qsa_ones, ssm_gate_ba, views, split_hot_lut, hot-dependent ahead_*)
    Qwen4ExpDerived            expert_derived;       // expert-device persistent derived tensors (output_tail); kept across target release
    Qwen4ExpDerived            static_ahead_derived; // expert-device static (no-hot) read-ahead routers; kept across target release
    std::vector<ggml_tensor *> static_ahead_router;
    std::vector<ggml_tensor *> static_ahead_ids;
    Qwen4ExpKeptTargetPlan     kept_target_plan;

    CpuEmbedder           embedder;

    ggml_tensor * tok_embd     = nullptr;  // metadata only; data stays on CPU
    ggml_tensor * output       = nullptr;
    ggml_tensor * output_hc_norm = nullptr;
    ggml_tensor * output_hc_down = nullptr;
    ggml_tensor * output_hc_up   = nullptr;

    std::vector<Qwen4ExpLayer> layers;
    std::shared_ptr<LoraWeights> lora;  // optional GGUF LoRA adapters (--lora)

    // MTP draft head from an MTP sidecar: one full-attention layer (blk.<n_layer>) and the nextn
    // projections; it borrows token_embd/output. mtp_eh_proj is null when no sidecar is loaded.
    Qwen4ExpLayer mtp;
    ggml_tensor * mtp_enorm = nullptr, * mtp_hnorm = nullptr, * mtp_eh_proj = nullptr;
    ggml_tensor * mtp_head_norm = nullptr, * mtp_head_down = nullptr, * mtp_head_up = nullptr;

    // Draft-only gathered output rows and exact CPU-dequantized embeddings.
    ggml_context * mtp_vocab_ctx = nullptr;
    ggml_backend_buffer_t mtp_vocab_buf = nullptr;
    ggml_tensor * mtp_output = nullptr, * mtp_embd = nullptr, * mtp_vocab_ids_dev = nullptr;
    mutable std::vector<int32_t> mtp_vocab_ids;
    std::vector<int32_t> mtp_vocab_pinned;
    mutable Qwen4ExpMtpDynamicVocab mtp_vocab_dyn;

    // Config (GGUF `qwen4exp.*`).
    int n_layer               = 48;
    int n_embd                = 2560;
    int n_head                = 24;
    int n_head_kv             = 2;
    int n_embd_head_k         = 256;
    int n_embd_head_v         = 256;
    int full_attention_interval = 4;
    int n_ff_exp              = 640;
    int n_expert              = 512;
    int n_expert_used         = 10;
    int n_vocab               = 0;      // from token_embd.ne[1]
    float rms_eps             = 1e-6f;
    float rope_theta          = 1e7f;
    int rope_dimension_count  = 64;
    int rope_sections[4]      = {11, 11, 10, 0};

    // Hyper-connections.
    int n_hc                  = 4;
    int hc_lowrank            = 320;

    // Gated delta net (linear attention).
    int ssm_d_conv            = 4;
    int ssm_d_inner           = 6144;   // = n_v_heads * head_v_dim
    int ssm_d_state           = 128;    // key/value head dim
    int ssm_n_group           = 16;     // n_k_heads
    int linear_value_heads    = 48;

    // Indexer (full-attention layers).
    int indexer_n_head        = 4;
    int indexer_head_size     = 128;
    int indexer_top_k         = 2048;
    std::vector<int> compress_ratios;   // per layer: 0 = linear, >0 = full (ratio)

    // Per-layer embedding.
    int ple_ngram_size        = 3;
    int ple_heads_per_ngram   = 8;
    int ple_conv_kernel       = 4;
    int ple_head_dim          = 0;      // = embedding_length_per_layer_input
    int ple_n_heads           = 0;      // = (ngram_size - 1) * heads_per_ngram
    std::vector<int32_t> ple_layer_ids;
    std::vector<int64_t> ple_head_offsets;       // u64 in GGUF
    std::vector<int64_t> ple_head_vocab_sizes;   // u64 in GGUF
    std::vector<uint64_t> ple_layer_multipliers; // u64 in GGUF
    int32_t ple_eos_token_id  = -1;
    int32_t ple_image_token_id = -1;   // kept in the MTP draft vocabulary

    // Lazy reader of per_layer_token_embd, in whichever shard holds it.
    Qwen4ExpPleReader ple_reader;

    int32_t eos_id       = -1;
    int32_t eos_chat_id  = -1;
    int32_t image_pad_id = -1;
};

// Clears the MTP sidecar layer and its six projection/head pointers so neither can outlive the ggml_context
// that owns them. Must run on both teardown and load failure: qwen4exp_cache.cpp treats a non-null
// mtp_eh_proj as "MTP available", and a later load that skips the sidecar (no file, or override "0") never
// reassigns these fields, so a stale pointer from a prior load would otherwise look valid. Pure field
// clearing only -- no I/O, safe to unit-test without a GGUF or a GPU.
inline void reset_qwen4exp_mtp_fields(Qwen4ExpWeights & w) {
    w.mtp = Qwen4ExpLayer{};
    w.mtp_enorm = w.mtp_hnorm = w.mtp_eh_proj = nullptr;
    w.mtp_head_norm = w.mtp_head_down = w.mtp_head_up = nullptr;
    w.mtp_output = w.mtp_embd = w.mtp_vocab_ids_dev = nullptr;
    w.mtp_vocab_ids.clear();
    w.mtp_vocab_pinned.clear();
    w.mtp_vocab_dyn.clear();
}

enum class Qwen4ExpExpertLayout {
    Auto,           // initial load: decide from free VRAM and concurrency/context hints
    LocalOnly,      // all weights on GPU 0 (GPU 1 reserved for KV or unused)
    ReplicaSplit,   // all weights on GPU 0 + routed expert replica on GPU 1
    ExpertOffload,  // routed expert stacks placed on GPU 1
};

// Verify that a PLE table's row width and row count cover every head's [offset, offset + vocab_size).
bool qwen4exp_validate_ple_table(int64_t table_head_dim,
                                 int64_t table_n_rows,
                                 int expected_head_dim,
                                 const std::vector<int64_t> & offsets,
                                 const std::vector<int64_t> & vocab_sizes,
                                 std::string & out_error);

// Load the autoregressive trunk of a Qwen3.8-Flash-Next (`qwen4exp`) GGUF.
// Split models ("-00001-of-00003.gguf") load every shard; single-file GGUFs
// load as one shard. The per_layer_token_embd table is discovered in whichever
// shard holds it and opened lazily. An MTP sidecar (find_qwen4exp_mtp_sidecar)
// loads as one more shard. Returns false and sets last_error on failure.
bool load_qwen4exp_gguf(const std::string & path,
                        ggml_backend_t backend,
                        Qwen4ExpWeights & out,
                        const std::string & mtp_override = "",
                        int mtp_vocab = QWEN4EXP_MTP_VOCAB,    // empty = discovery/embedded, "0" = off
                        const std::string & ple_override = "",  // empty = shard discovery
                        int concurrency_hint = 1,
                        int ctx_hint = 0,
                        ggml_type kv_type = GGML_TYPE_F16,
                        Qwen4ExpExpertLayout expert_layout = Qwen4ExpExpertLayout::Auto,
                        size_t target_reserve_bytes = 0,
                        size_t expert_reserve_bytes = 0);

// Discover an MTP sidecar in the Unsloth
// layout <repo>/<quant>/<model>.gguf -> <repo>/MTP/mtp-*.gguf is searched. Empty when there is none.
std::string find_qwen4exp_mtp_sidecar(const std::string & model_path);

// The sidecar among the file names of a repo's MTP/ directory: the first mtp-*.gguf in name order, or empty.
std::string pick_qwen4exp_mtp_sidecar(std::vector<std::string> names);

// keep_experts: the expert stacks stay on the expert device as kept_expert_buf and kept_expert_host_buf (a release
// of the target device).
void free_qwen4exp_weights(Qwen4ExpWeights & w, bool keep_experts = false);
// Release the derived constants and clear every pointer into them.
// With keep_experts=true, expert-device derived tensors (output_tail, static ahead_*) survive.
void free_qwen4exp_derived(Qwen4ExpWeights & w, bool keep_experts = false);

// Build canonical GGUF tensor name -> base ggml_tensor* map for LoRA binding.
// Omits offloaded 3D expert tensors when w.experts_offloaded() is true so
// adapters targeting them fail fast cleanly instead of mis-indexing across GPUs.
std::unordered_map<std::string, const ggml_tensor *> build_qwen4exp_lora_target_map(
    const Qwen4ExpWeights & w);

inline bool qwen4exp_has_expert_lora(const LoraWeights * lora, const Qwen4ExpLayer & L) {
    return lora && (lora->has(L.ffn_gate_exps) || lora->has(L.ffn_up_exps) ||
                    lora->has(L.ffn_down_exps));
}

inline bool qwen4exp_has_hc_lora(const Qwen4ExpWeights & w) {
    const LoraWeights * lora = w.lora.get();
    if (!lora || lora->empty()) return false;
    if (lora->has(w.output_hc_down) || lora->has(w.output_hc_up)) return true;
    for (const Qwen4ExpLayer & L : w.layers) {
        if (lora->has(L.hc_attn_down) || lora->has(L.hc_attn_up) || lora->has(L.hc_attn_inject) ||
            lora->has(L.hc_ffn_down)  || lora->has(L.hc_ffn_up)  || lora->has(L.hc_ffn_inject)) {
            return true;
        }
    }
    return false;
}

inline bool qwen4exp_has_full_attn_lora(const Qwen4ExpWeights & w) {
    const LoraWeights * lora = w.lora.get();
    if (!lora || lora->empty()) return false;
    for (const Qwen4ExpLayer & L : w.layers) {
        if (!L.is_full_attention) continue;
        if (lora->has(L.wq) || lora->has(L.wk) || lora->has(L.wv) || lora->has(L.wo) ||
            lora->has(L.indexer_q_proj) || lora->has(L.indexer_k_proj)) {
            return true;
        }
    }
    return false;
}

}  // namespace luce::common

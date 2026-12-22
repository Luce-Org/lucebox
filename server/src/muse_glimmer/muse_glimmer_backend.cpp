// MuseGlimmerBackend implementation.
//
// Step forward builds a ggml graph per call covering all 52 layers.
// K/V cache is persistent. Hybrid SWA masks per layer. Post-norms,
// attention output gate, final logit scale + tanh softcap.
// Optional DFlash2 speculative decode (fork of the gemma4 loop).

#include "muse_glimmer_backend.h"
#include "muse_glimmer_batch_engine.h"
#include "common/layer_split_utils.h"
#include "common/paged_attention_config.h"
#include "common/step_graph.h"
#include "common/snapshot_backend.h"
#include "muse_glimmer_dflash_target.h"
#include "common/adaptive_spec_width.h"
#include "common/dflash/dflash2_head.h"
#include "common/ddtree.h"
#include "common/muse_kv_compact_cuda.h"
#include "luce.h"
#include "common/sampler.h"
#include "common/geometric_sampler_cuda.h"
#include "common/io_utils.h"
#include "common/cuda_graph_overrides.h"
#include "common/sampled_verify.h"
#include "step_graph.h"

#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <csignal>
#include <cstdlib>
#include <vector>

namespace luce::common {

namespace {
constexpr float kPreNormEps  = 1e-5f;  // rms_norm_eps
constexpr float kPostNormEps = 1e-8f;  // post_norm_eps

// When `unfused` is set, an explicit cont copy between the two ops keeps the
// RMS_NORM->MUL chain (and norm+RoPE) from fusing.
ggml_tensor * mg_norm_mul(ggml_context * ctx, ggml_tensor * x,
                          ggml_tensor * w, float eps, bool unfused = false) {
    ggml_tensor * n = ggml_rms_norm(ctx, x, eps);
    return ggml_mul(ctx, unfused ? ggml_cont(ctx, n) : n, w);
}

// Bucketed K/V span for maskless causal attention (same ladder as qwen35):
// the full-attention layers' view length only changes at bucket boundaries, so
// the graph topology stays step-invariant inside a bucket.
inline int muse_causal_kv_bucket(int win_len) {
    if (win_len <= 0) return 256;
    if (win_len <= 2048) return ((win_len + 255) / 256) * 256;
    if (win_len <= 16384) return ((win_len + 1023) / 1024) * 1024;
    return ((win_len + 2047) / 2048) * 2048;
}

// Weight-row stacking (Q||gate, gate|up) is bit-exact on RDNA4, where the
// backend computes each output row independently of the weight's row count
// (ggml_backend_cuda_row_stack_inexact). Other devices keep separate GEMMs.
inline bool use_muse_weight_stack(ggml_backend_t backend) {
    static const int force = [] {
        const char * e = std::getenv("LUCE_MUSE_WEIGHT_STACKS");
        return e ? std::atoi(e) : -1;
    }();
    if (force >= 0) return force != 0;
    return ggml_backend_is_cuda(backend);
}

namespace {
std::vector<std::vector<int32_t>> g_muse_tool_openers;

bool is_tool_opener_at_end(const std::vector<int32_t> & toks) {
    for (const auto & seq : g_muse_tool_openers) {
        if (seq.empty() || toks.size() < seq.size()) continue;
        if (std::equal(seq.begin(), seq.end(), toks.end() - (ptrdiff_t)seq.size()))
            return true;
    }
    return false;
}
}  // namespace

int muse_degenerate_repeat_guard() {
    static const int guard = [] {
        if (const char * s = std::getenv("LUCE_DEGENERATE_RUN_TOKENS")) {
            const int v = std::atoi(s);
            if (v >= 0) return v;
        }
        const char * floor = std::getenv("LUCE_MIN_TOKENS");
        return (floor && std::atoi(floor) > 0) ? 32 : 0;
    }();
    return guard;
}

}  // namespace

void set_muse_glimmer_tool_openers(const std::vector<std::vector<int32_t>> & seqs) {
    g_muse_tool_openers = seqs;
}

// ── Persistent step graph cache ────────────────────────────────────────

enum class MuseStepOutputMode : int {
    None       = 0,
    LastLogits = 1,
    AllLogits  = 2,
    AllArgmax  = 3,
};

struct MuseGlimmerBackend::MuseStepGraph {
    ggml_backend_t backend = nullptr;
    int n_tokens = 0;
    int full_view_len = 0;
    int swa_view_len = 0;
    bool capture = false;
    MuseStepOutputMode out_mode = MuseStepOutputMode::None;
    bool maskless_causal = false;
    bool swa_maskless = false;
    bool tree_mode = false;
    bool use_stacks = false;
    bool use_4way_qkv = false;

    std::vector<uint8_t> arena;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;

    ggml_tensor * inp = nullptr;
    ggml_tensor * positions = nullptr;
    ggml_tensor * kv_idxs = nullptr;
    ggml_tensor * kv_idxs_swa = nullptr;
    ggml_tensor * mask_full = nullptr;
    ggml_tensor * mask_swa = nullptr;
    ggml_tensor * causal_kv_start = nullptr;
    std::vector<ggml_tensor *> feat_idxs;

    ggml_tensor * logits = nullptr;
    ggml_tensor * argmax_t = nullptr;
    ggml_tensor * hidden_out = nullptr;
    std::vector<ggml_tensor *> remote_cap_outs;
    std::vector<int> remote_cap_slots;
    std::vector<ggml_tensor *> remote_cap_ins;
    std::vector<int> remote_cap_in_slots;

    std::vector<void *> saved_ptrs;
    std::vector<ggml_tensor *> owned_tensors;

    ~MuseStepGraph() {
        retire_cuda_graph_arena(backend, ctx, arena);
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
    }

    bool matches(int n, int fv, int sv, bool cap, MuseStepOutputMode om,
                 bool mc, bool sm, bool tm, bool stacks, bool qkv4) const {
        return n_tokens == n && full_view_len == fv && swa_view_len == sv &&
               capture == cap && out_mode == om && maskless_causal == mc &&
               swa_maskless == sm && tree_mode == tm &&
               use_stacks == stacks && use_4way_qkv == qkv4;
    }

    void snapshot_node_ptrs() {
        if (!gf) return;
        const int n = ggml_graph_n_nodes(gf);
        saved_ptrs.resize((size_t)n);
        for (int i = 0; i < n; ++i) {
            saved_ptrs[(size_t)i] = ggml_graph_node(gf, i)->data;
        }
    }

    bool node_ptrs_changed() const {
        if (!gf) return true;
        const int n = ggml_graph_n_nodes(gf);
        if (saved_ptrs.size() != (size_t)n) return true;
        for (int i = 0; i < n; ++i) {
            if (saved_ptrs[(size_t)i] != ggml_graph_node(gf, i)->data) return true;
        }
        return false;
    }
};

struct MuseGlimmerBackend::ShardState {
    int gpu = 0;
    int layer_begin = 0;
    int layer_end = 0;
    ggml_backend_t backend = nullptr;
    bool norm_fuse = false;
    bool maskless_causal = false;
    std::vector<std::unique_ptr<MuseStepGraph>> step_graphs;
    ggml_gallocr_t shared_step_alloc = nullptr;
    const MuseStepGraph * active_step_graph = nullptr;
    PinnedStage step_io_stage;

    void clear_graphs() {
        active_step_graph = nullptr;
        step_graphs.clear();
        if (shared_step_alloc) {
            ggml_gallocr_free(shared_step_alloc);
            shared_step_alloc = nullptr;
        }
        step_io_stage.release();
    }
};

void MuseGlimmerBackend::clear_step_graphs() {
    last_step_graph_ = nullptr;
    for (auto & sh : shards_) {
        if (sh) sh->clear_graphs();
    }
    step_io_stage_.release();
    draft_io_stage_.release();
}

std::vector<MuseGlimmerShardSpec> MuseGlimmerBackend::shard_specs() const {
    std::vector<MuseGlimmerShardSpec> specs;
    specs.reserve(shards_.size());
    for (const auto & sh : shards_) {
        MuseGlimmerShardSpec sp;
        sp.backend = sh->backend;
        sp.layer_begin = sh->layer_begin;
        sp.layer_end = sh->layer_end;
        specs.push_back(sp);
    }
    return specs;
}

// ── Cache management ───────────────────────────────────────────────────

bool create_muse_glimmer_cache(ggml_backend_t backend, const MuseGlimmerWeights & w,
                               int max_ctx, MuseGlimmerCache & out,
                               int min_swa_headroom) {
    std::vector<MuseGlimmerShardSpec> single(1);
    single[0].backend = backend;
    single[0].layer_begin = 0;
    single[0].layer_end = w.n_layer;
    return create_muse_glimmer_cache_sharded(single, w, max_ctx, out, min_swa_headroom);
}

bool create_muse_glimmer_cache_sharded(const std::vector<MuseGlimmerShardSpec> & shards,
                                       const MuseGlimmerWeights & w,
                                       int max_ctx, MuseGlimmerCache & out,
                                       int min_swa_headroom) {
    if (shards.empty()) return false;
    const int n_layer = w.n_layer;
    const int D       = w.head_dim;
    const int Hk      = w.n_head_kv;

    // Hybrid KV: keep SWA layers in F16 for high DFlash acceptance while
    // allowing global layers (il%4==3) to use Q8_0 (or whatever w.compute_type is).
    const bool hybrid = std::getenv("LUCE_MUSE_KV_HYBRID")
        ? (std::atoi(std::getenv("LUCE_MUSE_KV_HYBRID")) != 0)
        : (w.compute_type == GGML_TYPE_Q8_0);
    const ggml_type swa_type = hybrid ? GGML_TYPE_F16 : w.compute_type;
    const ggml_type global_type = w.compute_type;
    // Keep ring capacity >= swa_window + chunk so large prefill chunks (up to
    // 2048+) never overwrite live sliding-window tokens in-flight.
    const int headroom = std::max(min_swa_headroom, 2048);
    const int swa_cap = std::min(max_ctx, std::max(w.swa_window + headroom, 4096));

    out.swa_cap = swa_cap;
    out.type_k_swa = swa_type;
    out.type_k_global = global_type;
    out.k.assign(n_layer, nullptr);
    out.v.assign(n_layer, nullptr);
    out.shard_ctxs.assign(shards.size(), nullptr);
    out.shard_bufs.assign(shards.size(), nullptr);

    for (size_t si = 0; si < shards.size(); ++si) {
        const int sh_layers = shards[si].layer_end - shards[si].layer_begin;
        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * (size_t)(sh_layers * 2 + 4) + 4096;
        ip.no_alloc = true;
        ggml_context * sctx = ggml_init(ip);
        if (!sctx) {
            free_muse_glimmer_cache(out);
            return false;
        }
        out.shard_ctxs[si] = sctx;
        for (int il = shards[si].layer_begin; il < shards[si].layer_end; ++il) {
            const bool is_swa = (il < (int)w.layers.size()) ? w.layers[il].is_swa : (il % 4 != 3);
            const int cap = is_swa ? swa_cap : max_ctx;
            const ggml_type t = is_swa ? swa_type : global_type;
            // Position-major KV cache: each position holds all KV heads contiguously.
            out.k[il] = ggml_new_tensor_2d(sctx, t, D * Hk, cap);
            out.v[il] = ggml_new_tensor_2d(sctx, t, D * Hk, cap);
        }
        out.shard_bufs[si] = ggml_backend_alloc_ctx_tensors(sctx, shards[si].backend);
        if (!out.shard_bufs[si]) {
            free_muse_glimmer_cache(out);
            return false;
        }
        ggml_backend_buffer_clear(out.shard_bufs[si], 0);
    }

    out.ctx     = out.shard_ctxs.back();
    out.buf     = out.shard_bufs.back();
    out.cur_pos = 0;
    out.max_ctx = max_ctx;
    out.n_layer = n_layer;
    return true;
}

void free_muse_glimmer_cache(MuseGlimmerCache & c) {
    if (c.feat_buf) { ggml_backend_buffer_free(c.feat_buf); c.feat_buf = nullptr; }
    if (c.feat_ctx) { ggml_free(c.feat_ctx); c.feat_ctx = nullptr; }
    c.target_feat = nullptr;
    c.target_feat_cap = 0;
    for (ggml_backend_buffer_t b : c.shard_bufs) {
        if (b) ggml_backend_buffer_free(b);
    }
    c.shard_bufs.clear();
    c.buf = nullptr;
    for (ggml_context * ctx : c.shard_ctxs) {
        if (ctx) ggml_free(ctx);
    }
    c.shard_ctxs.clear();
    c.ctx = nullptr;
    c.k.clear();
    c.v.clear();
    c.cur_pos = 0;
}

bool create_muse_glimmer_target_feat(ggml_backend_t backend, MuseGlimmerCache & cache,
                                     int n_capture_layers, int hidden_size, int cap) {
    if (n_capture_layers <= 0 || hidden_size <= 0 || cap <= 0) return false;
    if (cache.feat_buf) { ggml_backend_buffer_free(cache.feat_buf); cache.feat_buf = nullptr; }
    if (cache.feat_ctx) { ggml_free(cache.feat_ctx); cache.feat_ctx = nullptr; }

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 4 + 4096;
    ip.no_alloc = true;
    cache.feat_ctx = ggml_init(ip);
    if (!cache.feat_ctx) return false;

    const int fc_in = n_capture_layers * hidden_size;
    // BF16 cuts feature ring memory and bandwidth in half (545 MB -> 272 MB).
    const ggml_type feat_type = std::getenv("LUCE_MUSE_FEAT_F32") ? GGML_TYPE_F32 : GGML_TYPE_BF16;
    cache.target_feat = ggml_new_tensor_2d(cache.feat_ctx, feat_type, fc_in, cap);
    ggml_set_name(cache.target_feat, "muse_glimmer_target_feat");
    cache.feat_buf = ggml_backend_alloc_ctx_tensors(cache.feat_ctx, backend);
    if (!cache.feat_buf) {
        ggml_free(cache.feat_ctx); cache.feat_ctx = nullptr;
        cache.target_feat = nullptr;
        return false;
    }
    cache.target_feat_cap = cap;
    cache.n_capture_layers = n_capture_layers;
    return true;
}

void free_muse_glimmer_snapshot(MuseGlimmerSnapshot & s) {
    if (s.buf) { ggml_backend_buffer_free(s.buf); s.buf = nullptr; }
    if (s.ctx) { ggml_free(s.ctx); s.ctx = nullptr; }
    s.k_snap.clear();
    s.v_snap.clear();
    s.feat_snap = nullptr;
    s.swa_rows = 0;
    s.feat_rows = 0;
    s.tokens.clear();
    s.last_logits.clear();
    s.last_tok = -1;
    s.cur_pos = 0;
}

// ── Construction / destruction ─────────────────────────────────────────

MuseGlimmerBackend::MuseGlimmerBackend(MuseGlimmerBackendConfig cfg)
    : cfg_(std::move(cfg)) {}

MuseGlimmerBackend::~MuseGlimmerBackend() { shutdown(); }

// ── init ───────────────────────────────────────────────────────────────

bool MuseGlimmerBackend::init() {
    shards_.clear();
    if (cfg_.device.is_layer_split()) {
        const int n_layer = read_muse_glimmer_layer_count(cfg_.model_path);
        if (n_layer <= 0) {
            std::fprintf(stderr, "[muse-glimmer] failed to read layer count from %s\n",
                         cfg_.model_path.c_str());
            return false;
        }
        const auto & gpus = cfg_.device.layer_split_gpus;
        const auto ranges = compute_layer_ranges(
            n_layer, (int)gpus.size(), cfg_.device.layer_split_weights);
        if (ranges.size() != gpus.size()) {
            std::fprintf(stderr, "[muse-glimmer] invalid layer split ranges\n");
            return false;
        }
        enable_layer_split_peer_access(gpus, cfg_.device.peer_access);
        for (size_t si = 0; si < gpus.size(); ++si) {
            auto sh = std::make_unique<ShardState>();
            sh->gpu = gpus[si];
            sh->layer_begin = ranges[si].begin;
            sh->layer_end = ranges[si].end;
            sh->backend = ggml_backend_cuda_init(sh->gpu);
            if (!sh->backend) {
                std::fprintf(stderr, "[muse-glimmer] CUDA/HIP init failed for shard %zu GPU %d\n",
                             si, sh->gpu);
                return false;
            }
            shards_.push_back(std::move(sh));
        }
    } else {
        auto sh = std::make_unique<ShardState>();
        sh->gpu = cfg_.device.gpu;
        sh->layer_begin = 0;
        sh->layer_end = 0;
        sh->backend = ggml_backend_cuda_init(sh->gpu);
        if (!sh->backend) {
            std::fprintf(stderr, "[muse-glimmer] CUDA/HIP init failed for GPU %d\n",
                         sh->gpu);
            return false;
        }
        shards_.push_back(std::move(sh));
    }
    backend_ = shards_.back()->backend;
    snap_backend_ = create_snapshot_backend(backend_);
    if (!snap_backend_) {
        std::fprintf(stderr, "[muse-glimmer] snapshot backend init failed\n");
        return false;
    }

    if (!load_muse_glimmer_model_sharded(cfg_.model_path, shard_specs(), w_)) {
        std::fprintf(stderr, "[muse-glimmer] model load failed: %s\n",
                     luce_last_error());
        return false;
    }
    if (shards_.size() == 1 && shards_[0]->layer_end <= 0) {
        shards_[0]->layer_end = w_.n_layer;
    }
    {
        const ggml_type req_k = cfg_.cache_type_k;
        const ggml_type req_v = cfg_.cache_type_v;
        const bool same = (req_k == GGML_TYPE_COUNT || req_v == GGML_TYPE_COUNT || req_k == req_v);
        const ggml_type requested = req_k != GGML_TYPE_COUNT ? req_k : req_v;
        if (!same) {
            std::fprintf(stderr, "[muse-glimmer] cache-type-k/v must match; using F16\n");
            w_.compute_type = GGML_TYPE_F16;
        } else if (requested == GGML_TYPE_Q8_0) {
            // Hybrid KV (F16 SWA ring + Q8_0 global) preserves DFlash acceptance
            // while cutting global snapshot & bandwidth in half.
            w_.compute_type = GGML_TYPE_Q8_0;
        } else if (requested == GGML_TYPE_F16) {
            w_.compute_type = GGML_TYPE_F16;
        } else if (requested != GGML_TYPE_COUNT) {
            std::fprintf(stderr, "[muse-glimmer] unsupported KV type %s; using F16\n",
                         ggml_type_name(requested));
            w_.compute_type = GGML_TYPE_F16;
        } else {
            w_.compute_type = GGML_TYPE_F16;
        }
    }
    std::printf("[muse-glimmer] loaded %s (%d layers, hidden=%d, vocab=%d, swa=%d, shards=%zu) compute=%s\n",
                cfg_.model_path.c_str(), w_.n_layer, w_.n_embd, w_.n_vocab,
                w_.swa_window, shards_.size(), ggml_type_name(w_.compute_type));

    if (cfg_.paged_attention) {
        for (auto & sh : shards_) {
            ggml_backend_synchronize(sh->backend);
            sh->norm_fuse = ggml_backend_is_cuda(sh->backend);
            if (const char * e = std::getenv("LUCE_MUSE_NORM_FUSE")) {
                sh->norm_fuse = std::atoi(e) != 0;
            }
            sh->maskless_causal = false;
        }
        norm_fuse_ = shards_.back()->norm_fuse;
        maskless_causal_ = false;
        if (cfg_.draft_path && !load_decode_draft()) {
            std::fprintf(stderr, "[muse-glimmer] draft unavailable; AR only\n");
        }
        if (!init_paged_cache_and_engine()) {
            std::fprintf(stderr, "[muse-glimmer] paged cache / batch engine init failed\n");
            return false;
        }
        if (!load_vision()) {
            std::fprintf(stderr, "[muse-glimmer] vision projector load failed\n");
            return false;
        }
        std::fflush(stdout);
        return true;
    }

    if (!create_muse_glimmer_cache_sharded(shard_specs(), w_, cfg_.device.max_ctx, cache_,
                                           std::max(cfg_.chunk, 2048))) {
        std::fprintf(stderr, "[muse-glimmer] cache creation failed\n");
        return false;
    }
    for (auto & sh : shards_) {
        ggml_backend_synchronize(sh->backend);  // ensure async weight copies completed
        sh->norm_fuse = ggml_backend_is_cuda(sh->backend);
        if (const char * e = std::getenv("LUCE_MUSE_NORM_FUSE")) {
            sh->norm_fuse = std::atoi(e) != 0;
        }
        sh->maskless_causal = ggml_backend_cuda_qsa_supported(sh->backend) &&
            (w_.head_dim == 128 || w_.head_dim == 256) &&
            (w_.compute_type == GGML_TYPE_F16 || w_.compute_type == GGML_TYPE_Q8_0) &&
            (w_.n_head % w_.n_head_kv == 0);
        if (const char * e = std::getenv("LUCE_MUSE_MASKLESS_CAUSAL")) {
            sh->maskless_causal = std::atoi(e) != 0;
        }
        if (shards_.size() > 1) {
            std::printf("[muse-glimmer] shard gpu=%d layers=[%d,%d) norm_fuse=%d maskless_causal=%d\n",
                        sh->gpu, sh->layer_begin, sh->layer_end,
                        (int)sh->norm_fuse, (int)sh->maskless_causal);
        }
    }
    norm_fuse_ = shards_.back()->norm_fuse;
    maskless_causal_ = shards_.back()->maskless_causal;
    std::printf("[muse-glimmer] cache allocated (max_ctx=%d) norm_fuse=%d maskless_causal=%d\n",
                cfg_.device.max_ctx, (int)norm_fuse_, (int)maskless_causal_);

    if (cfg_.draft_path && !load_decode_draft()) {
        std::fprintf(stderr, "[muse-glimmer] draft unavailable; AR only\n");
    }

    if (!load_vision()) {
        std::fprintf(stderr, "[muse-glimmer] vision projector load failed\n");
        return false;
    }

    std::fflush(stdout);
    return true;
}

BatchEngine * MuseGlimmerBackend::batch_engine() {
    return batch_engine_.get();
}

void MuseGlimmerBackend::free_paged_target_feat() {
    paged_cache_.slot_mirrors.clear();
    if (paged_cache_.feat_buf) {
        ggml_backend_buffer_free(paged_cache_.feat_buf);
        paged_cache_.feat_buf = nullptr;
    }
    if (paged_cache_.feat_ctx) {
        ggml_free(paged_cache_.feat_ctx);
        paged_cache_.feat_ctx = nullptr;
    }
    paged_cache_.target_feat_all = nullptr;
    paged_cache_.feat_cap = 0;
    paged_cache_.feat_tree_base = 0;
    paged_cache_.feat_scratch_row = 0;
    paged_cache_.n_capture_layers = 0;
    paged_cache_.capture_layer_ids.clear();
}

void MuseGlimmerBackend::free_paged_cache() {
    free_paged_target_feat();
    if (paged_cache_.buf) {
        ggml_backend_buffer_free(paged_cache_.buf);
        paged_cache_.buf = nullptr;
    }
    if (paged_cache_.ctx) {
        ggml_free(paged_cache_.ctx);
        paged_cache_.ctx = nullptr;
    }
    paged_cache_.k.clear();
    paged_cache_.v.clear();
    paged_cache_.full_block_table = nullptr;
    paged_cache_.swa_block_table = nullptr;
    paged_cache_.kv_seq_lens = nullptr;
    paged_cache_.active = false;
}

bool MuseGlimmerBackend::alloc_paged_target_feat() {
    free_paged_target_feat();
    if (!dw_.fc || !paged_cache_.active || paged_cache_.n_slots <= 0) return true;
    const int n_capture = dw_.n_target_layers;
    const int hidden = w_.n_embd;
    const int fc_in = n_capture * hidden;
    if (n_capture <= 0 || fc_in <= 0) return false;

    const int default_cap = paged_cache_.n_slots >= 4 ? 2048 : 4096;
    int feat_cap = std::min(cfg_.device.max_ctx, std::max(cfg_.draft_ctx_max, default_cap));
    feat_cap = std::min(feat_cap, default_cap);
    if (const char * s = std::getenv("LUCE_FEAT_RING_CAP")) {
        const int e = std::atoi(s);
        if (e > 0 && e < feat_cap) feat_cap = e;
    }
    feat_cap = std::max(feat_cap, 64);

    const ggml_type feat_type = std::getenv("LUCE_MUSE_FEAT_F32") ? GGML_TYPE_F32 : GGML_TYPE_BF16;
    const int n_slots = paged_cache_.n_slots;
    const int feat_tree_base = n_slots * feat_cap;
    const int feat_tree_rows = n_slots * paged_cache_.tree_scratch_stride;
    const int feat_scratch_row = feat_tree_base + feat_tree_rows;
    const int total_rows = feat_scratch_row + 1;

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (size_t)(n_slots + 8) + 4096;
    ip.no_alloc = true;
    paged_cache_.feat_ctx = ggml_init(ip);
    if (!paged_cache_.feat_ctx) return false;

    paged_cache_.target_feat_all =
        ggml_new_tensor_2d(paged_cache_.feat_ctx, feat_type, fc_in, total_rows);
    ggml_set_name(paged_cache_.target_feat_all, "muse_paged_target_feat_all");
    paged_cache_.feat_buf = ggml_backend_alloc_ctx_tensors(paged_cache_.feat_ctx, backend_);
    if (!paged_cache_.feat_buf) {
        free_paged_target_feat();
        return false;
    }

    paged_cache_.feat_cap = feat_cap;
    paged_cache_.feat_tree_base = feat_tree_base;
    paged_cache_.feat_scratch_row = feat_scratch_row;
    paged_cache_.n_capture_layers = n_capture;
    paged_cache_.capture_layer_ids = dw_.capture_layer_ids.empty()
        ? derive_capture_layer_ids(w_.n_layer, n_capture)
        : dw_.capture_layer_ids;

    paged_cache_.slot_mirrors.resize((size_t)n_slots);
    const size_t row_bytes = paged_cache_.target_feat_all->nb[1];
    for (int s = 0; s < n_slots; ++s) {
        DraftFeatureMirror & m = paged_cache_.slot_mirrors[(size_t)s];
        m = {};
        m.target_feat = ggml_view_2d(
            paged_cache_.feat_ctx, paged_cache_.target_feat_all,
            fc_in, feat_cap, row_bytes,
            (size_t)s * (size_t)feat_cap * row_bytes);
        m.cap = feat_cap;
        m.n_target_layers = n_capture;
        m.hidden_size = hidden;
        m.device = cfg_.device.gpu;
        m.target_device = cfg_.device.gpu;
        m.storage_type = feat_type;
    }
    return true;
}

bool MuseGlimmerBackend::init_paged_cache_and_engine() {
    free_paged_cache();
    if (shards_.size() != 1) {
        std::fprintf(stderr, "[muse-glimmer] paged attention requires a single local GPU\n");
        return false;
    }
    if (w_.head_dim != 128) {
        std::fprintf(stderr, "[muse-glimmer] paged attention requires head_dim=128 (got %d)\n", w_.head_dim);
        return false;
    }

    const int n_slots = std::clamp(cfg_.max_concurrency, 1, LUCE_MAX_CONCURRENCY);
    const int max_ctx = cfg_.device.max_ctx;
    const int n_layer = w_.n_layer;
    const int D = w_.head_dim;
    const int Hk = w_.n_head_kv;
    const bool hybrid = std::getenv("LUCE_MUSE_KV_HYBRID")
        ? (std::atoi(std::getenv("LUCE_MUSE_KV_HYBRID")) != 0)
        : (w_.compute_type == GGML_TYPE_Q8_0);
    const ggml_type full_type = w_.compute_type;
    const ggml_type swa_type = hybrid ? GGML_TYPE_F16 : w_.compute_type;

    int n_full = 0, n_swa = 0;
    for (int il = 0; il < n_layer; ++il) {
        if (w_.layers[il].is_swa) ++n_swa;
        else ++n_full;
    }

    const bool has_spec = (dw_.fc != nullptr && draft_backend_ == backend_);
    const int tree_stride = has_spec ? 32 : 0;
    const int swa_ring_blocks = std::max(256, paged_block_count(w_.swa_window + std::max(cfg_.chunk, 2048)));
    const int swa_ring_tokens = swa_ring_blocks * PAGED_BLOCK_SIZE;
    const int max_blocks_per_seq = paged_block_count(max_ctx);

    const int64_t full_bytes_per_tok =
        (int64_t)n_full * 2 * (int64_t)Hk * (int64_t)ggml_row_size(full_type, D);
    const int64_t swa_bytes_per_tok =
        (int64_t)n_swa * 2 * (int64_t)Hk * (int64_t)ggml_row_size(swa_type, D);

    const int64_t swa_fixed_rows =
        (int64_t)n_slots * swa_ring_tokens + (int64_t)n_slots * tree_stride + PAGED_BLOCK_SIZE;
    const int64_t full_fixed_rows =
        (int64_t)n_slots * tree_stride + PAGED_BLOCK_SIZE;
    int64_t fixed_bytes =
        swa_fixed_rows * swa_bytes_per_tok +
        full_fixed_rows * full_bytes_per_tok +
        ((int64_t)max_blocks_per_seq * n_slots + (int64_t)swa_ring_blocks * n_slots + n_slots) * 4;
    if (has_spec) {
        const int default_cap = n_slots >= 4 ? 2048 : 4096;
        const int feat_cap = std::min(max_ctx, std::min(std::max(cfg_.draft_ctx_max, default_cap), default_cap));
        const ggml_type feat_type = std::getenv("LUCE_MUSE_FEAT_F32") ? GGML_TYPE_F32 : GGML_TYPE_BF16;
        const int64_t feat_rows = (int64_t)n_slots * feat_cap + (int64_t)n_slots * tree_stride + 1;
        fixed_bytes += feat_rows * (int64_t)ggml_row_size(feat_type, dw_.n_target_layers * w_.n_embd);
        // Reserve per-slot DraftKvState + DraftKvBatchGraph (~24 MB/slot).
        fixed_bytes += (int64_t)n_slots * (24ll << 20);
    }

    int64_t pool_tokens = cfg_.kv_pool_tokens;
    if (pool_tokens <= 0) {
        size_t free_b = 0, total_b = 0;
        ggml_backend_cuda_get_device_memory(cfg_.device.gpu, &free_b, &total_b);
        const int64_t reserve = cfg_.kv_pool_reserve_bytes > 0
            ? (int64_t)cfg_.kv_pool_reserve_bytes
            : (int64_t)(2048ll << 20);  // 2 GiB for hipBLAS dequant scratch + activation graphs
        PagedKvAutoBudget budget;
        budget.free_bytes = (int64_t)free_b;
        budget.fixed_cache_bytes = fixed_bytes;
        budget.reserve_bytes = reserve;
        budget.bytes_per_token = std::max<int64_t>(1, full_bytes_per_tok);
        pool_tokens = paged_kv_auto_pool_tokens(max_ctx, n_slots, budget);
        if (pool_tokens < paged_token_capacity(std::min(max_ctx, 2048))) {
            pool_tokens = std::max<int64_t>(pool_tokens, paged_token_capacity(max_ctx));
        }
    } else {
        pool_tokens = (pool_tokens / PAGED_BLOCK_SIZE) * PAGED_BLOCK_SIZE;
    }
    if (pool_tokens < PAGED_BLOCK_SIZE) {
        std::fprintf(stderr, "[muse-glimmer] insufficient VRAM for paged KV pool\n");
        return false;
    }

    const int64_t full_total_rows =
        pool_tokens + (int64_t)n_slots * tree_stride + PAGED_BLOCK_SIZE;
    const int64_t swa_prefix_rows = (int64_t)n_slots * swa_ring_tokens;
    const int64_t swa_total_rows =
        swa_prefix_rows + (int64_t)n_slots * tree_stride + PAGED_BLOCK_SIZE;

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (size_t)(n_layer * 2 + 8) + 8192;
    ip.no_alloc = true;
    paged_cache_.ctx = ggml_init(ip);
    if (!paged_cache_.ctx) return false;

    paged_cache_.n_slots = n_slots;
    paged_cache_.max_ctx = max_ctx;
    paged_cache_.n_layer = n_layer;
    paged_cache_.max_blocks_per_seq = max_blocks_per_seq;
    paged_cache_.swa_ring_blocks = swa_ring_blocks;
    paged_cache_.swa_ring_tokens = swa_ring_tokens;
    paged_cache_.pool_tokens = (int)pool_tokens;
    paged_cache_.full_tree_scratch_base = (int)pool_tokens;
    paged_cache_.swa_tree_scratch_base = (int)swa_prefix_rows;
    paged_cache_.tree_scratch_stride = tree_stride;
    paged_cache_.full_scratch_row = full_total_rows - PAGED_BLOCK_SIZE;
    paged_cache_.swa_scratch_row = swa_total_rows - PAGED_BLOCK_SIZE;
    paged_cache_.type_k_full = full_type;
    paged_cache_.type_v_full = full_type;
    paged_cache_.type_k_swa = swa_type;
    paged_cache_.type_v_swa = swa_type;

    paged_cache_.k.resize((size_t)n_layer, nullptr);
    paged_cache_.v.resize((size_t)n_layer, nullptr);
    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = w_.layers[il].is_swa;
        const ggml_type t = is_swa ? swa_type : full_type;
        const int64_t rows = is_swa ? swa_total_rows : full_total_rows;
        paged_cache_.k[il] = ggml_new_tensor_3d(paged_cache_.ctx, t, D, rows, Hk);
        paged_cache_.v[il] = ggml_new_tensor_3d(paged_cache_.ctx, t, D, rows, Hk);
    }
    paged_cache_.full_block_table =
        ggml_new_tensor_2d(paged_cache_.ctx, GGML_TYPE_I32, max_blocks_per_seq, n_slots);
    paged_cache_.swa_block_table =
        ggml_new_tensor_2d(paged_cache_.ctx, GGML_TYPE_I32, swa_ring_blocks, n_slots);
    paged_cache_.kv_seq_lens =
        ggml_new_tensor_1d(paged_cache_.ctx, GGML_TYPE_I32, n_slots);

    paged_cache_.buf = ggml_backend_alloc_ctx_tensors(paged_cache_.ctx, backend_);
    if (!paged_cache_.buf) {
        free_paged_cache();
        return false;
    }

    // Initialize static SWA ring block table once (never changes at runtime),
    // full block table to -1, and kv_seq_lens to 0.
    {
        std::vector<int32_t> swa_bt((size_t)swa_ring_blocks * (size_t)n_slots);
        for (int s = 0; s < n_slots; ++s) {
            for (int b = 0; b < swa_ring_blocks; ++b) {
                swa_bt[(size_t)s * (size_t)swa_ring_blocks + (size_t)b] =
                    s * swa_ring_blocks + b;
            }
        }
        ggml_backend_tensor_set(paged_cache_.swa_block_table, swa_bt.data(), 0,
                                sizeof(int32_t) * swa_bt.size());
        std::vector<int32_t> full_bt((size_t)max_blocks_per_seq * (size_t)n_slots, -1);
        ggml_backend_tensor_set(paged_cache_.full_block_table, full_bt.data(), 0,
                                sizeof(int32_t) * full_bt.size());
        std::vector<int32_t> zero_lens((size_t)n_slots, 0);
        ggml_backend_tensor_set(paged_cache_.kv_seq_lens, zero_lens.data(), 0,
                                sizeof(int32_t) * zero_lens.size());
    }
    paged_cache_.active = true;

    if (has_spec && !alloc_paged_target_feat()) {
        std::fprintf(stderr, "[muse-glimmer] paged target_feat alloc failed; disabling spec decode\n");
    }

    const uint32_t phys_blocks = (uint32_t)(pool_tokens / PAGED_BLOCK_SIZE);
    paged_pool_ = std::make_unique<PagedKvPool>(phys_blocks, (uint32_t)n_slots, PAGED_BLOCK_SIZE);

    std::vector<PagedKvTensor> offload_tensors;
    offload_tensors.reserve((size_t)n_full * 2 * (size_t)Hk);
    for (int il = 0; il < n_layer; ++il) {
        if (w_.layers[il].is_swa) continue;
        const size_t block_bytes = (size_t)PAGED_BLOCK_SIZE * paged_cache_.k[il]->nb[1];
        for (int h = 0; h < Hk; ++h) {
            offload_tensors.push_back({paged_cache_.k[il], (size_t)h * paged_cache_.k[il]->nb[2], block_bytes});
            offload_tensors.push_back({paged_cache_.v[il], (size_t)h * paged_cache_.v[il]->nb[2], block_bytes});
        }
    }

    const bool target_is_uma = false;
    batch_engine_ = std::make_unique<MuseGlimmerBatchEngine>(
        *this, *paged_pool_, max_ctx, std::move(offload_tensors), target_is_uma);

    std::printf("[muse-glimmer] paged engine ready: slots=%d max_ctx=%d full_pool=%d tok (%s, %.2f GiB) "
                "swa_ring=%d tok/slot (%s, %.2f GiB) spec=%d\n",
                n_slots, max_ctx, (int)pool_tokens, ggml_type_name(full_type),
                (double)(full_total_rows * full_bytes_per_tok) / (1024.0 * 1024.0 * 1024.0),
                swa_ring_tokens, ggml_type_name(swa_type),
                (double)(swa_total_rows * swa_bytes_per_tok) / (1024.0 * 1024.0 * 1024.0),
                (has_spec && paged_cache_.target_feat_all != nullptr) ? 1 : 0);
    return true;
}

void MuseGlimmerBackend::print_ready_banner() const {
    std::printf("[muse-glimmer-daemon] ready (layers=%d hidden=%d vocab=%d max_ctx=%d spec=%d paged=%d slots=%d)\n",
                w_.n_layer, w_.n_embd, w_.n_vocab, cfg_.device.max_ctx,
                (dflash_target_ || (paged_cache_.active && paged_cache_.target_feat_all)) ? 1 : 0,
                paged_cache_.active ? 1 : 0,
                paged_cache_.active ? paged_cache_.n_slots : 1);
    std::fflush(stdout);
}

// ── Park / unpark ──────────────────────────────────────────────────────

bool MuseGlimmerBackend::park(ParkTarget target) {
    if (target == ParkTarget::TargetModel || target == ParkTarget::All) {
        if (!parked_) {
            snapshot_flush_deferred();
            clear_step_graphs();
            if (batch_engine_) batch_engine_->release_target_graphs();
            vision_.reset();
            for (ggml_backend_buffer_t & b : w_.shard_bufs) {
                if (b) {
                    ggml_backend_buffer_free(b);
                    b = nullptr;
                }
            }
            w_.buf = nullptr;
            parked_ = true;
            std::printf("[muse-glimmer] target parked\n");
            std::fflush(stdout);
        }
        return true;
    }
    return false;
}

bool MuseGlimmerBackend::unpark(ParkTarget target) {
    if (target == ParkTarget::TargetModel || target == ParkTarget::All) {
        if (parked_) {
            MuseGlimmerWeights w_new;
            if (!load_muse_glimmer_model_sharded(cfg_.model_path, shard_specs(), w_new)) {
                std::fprintf(stderr, "[muse-glimmer] unpark reload failed\n");
                return false;
            }
            free_muse_glimmer_model(w_);
            w_ = std::move(w_new);
            if (!load_vision()) {
                std::fprintf(stderr, "[muse-glimmer] unpark vision reload failed\n");
                return false;
            }
            parked_ = false;
            std::printf("[muse-glimmer] target unparked\n");
            std::fflush(stdout);
        }
        return true;
    }
    return false;
}

// ── Draft load / free ──────────────────────────────────────────────────

bool MuseGlimmerBackend::load_decode_draft() {
    if (!cfg_.draft_path) return false;
    if (draft_backend_ && cache_.target_feat) {
        draft_parked_ = false;
        return true;
    }

    const int last_gpu = shards_.empty() ? cfg_.device.gpu : shards_.back()->gpu;
    const int draft_gpu = (cfg_.draft_gpu >= 0) ? cfg_.draft_gpu : last_gpu;
    draft_backend_ = nullptr;
    owns_draft_backend_ = false;
    if (draft_gpu == last_gpu && backend_) {
        draft_backend_ = backend_;
    } else {
        for (const auto & sh : shards_) {
            if (sh && sh->gpu == draft_gpu && sh->backend) {
                draft_backend_ = sh->backend;
                break;
            }
        }
    }
    if (!draft_backend_) {
        draft_backend_ = ggml_backend_cuda_init(draft_gpu);
        owns_draft_backend_ = true;
    }
    if (!draft_backend_) {
        std::fprintf(stderr, "[muse-glimmer] draft backend init failed (gpu=%d)\n",
                     draft_gpu);
        return false;
    }
    if (!load_draft_gguf(*cfg_.draft_path, draft_backend_, dw_, nullptr)) {
        std::fprintf(stderr, "[muse-glimmer] draft load failed: %s\n",
                     luce_last_error());
        if (owns_draft_backend_) {
            ggml_backend_free(draft_backend_);
        }
        draft_backend_ = nullptr;
        owns_draft_backend_ = true;
        return false;
    }

    const int draft_hidden = (int)dw_.fc->ne[1];
    const int fc_in = (int)dw_.fc->ne[0];
    const int n_capture = fc_in / w_.n_embd;

    if (draft_hidden != dw_.n_embd) {
        std::printf("[muse-glimmer] draft: overriding n_embd %d -> %d\n",
                    dw_.n_embd, draft_hidden);
        dw_.n_embd = draft_hidden;
    }
    if (dw_.n_layer > 0 && dw_.layers[0].wq) {
        const int q_dim = (int)dw_.layers[0].wq->ne[1];
        const int inferred_n_head = q_dim / dw_.head_dim;
        if (inferred_n_head != dw_.n_head) {
            std::printf("[muse-glimmer] draft: overriding n_head %d -> %d\n",
                        dw_.n_head, inferred_n_head);
            dw_.n_head = inferred_n_head;
        }
    }
    dw_.n_target_layers = n_capture;
    // DFlash2 drafters use NEOX (split-half) RoPE, the DraftWeights default:
    // forcing the target's NORMAL RoPE on the drafter halves acceptance
    // (measured on the R9700: 26% vs 46% mean, 20% vs 70% on predictable
    // text). Keep NEOX; LUCE_MUSE_DRAFT_NORMAL=1 selects NORMAL for A/B.
    dw_.rope_neox = std::getenv("LUCE_MUSE_DRAFT_NORMAL") == nullptr;
    if (std::getenv("LUCE_MUSE_NO_CONV")) dw_.conv_kernel_size = 0;
    // Muse Glimmer's DFlash2 drafter was trained with mask token 201818 and
    // its GGUF carries no dflash.mask_token_id metadata.
    dw_.mask_token_id = 201818;
    if (dw_.swa_window <= 0) dw_.swa_window = w_.swa_window;
    for (int i = 0; i < dw_.n_layer; i++) {
        dw_.layers[i].is_swa = true;  // drafter is all-sliding (max_window_layers=5)
    }

    std::printf("[muse-glimmer] draft loaded: fc_in=%d hidden=%d capture=%d "
                "block=%d mask=%d\n",
                fc_in, draft_hidden, n_capture, dw_.block_size, dw_.mask_token_id);
    std::printf("[muse-glimmer] draft capture_layer_ids:");
    for (int id : dw_.capture_layer_ids) std::printf(" %d", id);
    std::printf("\n");

    // DFlash2 draft block width. The GGUF's trained block is 16; the default keeps it.
    // LUCE_MUSE_BLOCK_SIZE overrides it (valid range 1..32).
    // Verify width is capped separately by LUCE_MUSE_VERIFY_WIDTH.
    {
        const int b = std::getenv("LUCE_MUSE_BLOCK_SIZE")
            ? std::atoi(std::getenv("LUCE_MUSE_BLOCK_SIZE")) : 16;
        if (b > 0 && b <= 32) dw_.block_size = b;
    }

    if (cfg_.paged_attention) {
        draft_parked_ = false;
        std::printf("[muse-glimmer] paged spec-decode drafter ready: capture_layers=%d block=%d\n",
                    n_capture, dw_.block_size);
        return true;
    }

    constexpr int TARGET_FEAT_CAP = 4096;
    const int feat_cap = std::min(cfg_.device.max_ctx, TARGET_FEAT_CAP);
    if (!create_muse_glimmer_target_feat(backend_, cache_, n_capture,
                                         w_.n_embd, feat_cap)) {
        std::fprintf(stderr, "[muse-glimmer] target_feat alloc failed\n");
        free_decode_draft();
        return false;
    }
    // Capture ids used by the target graph.
    if (dw_.capture_layer_ids.empty()) {
        cache_.capture_layer_ids = derive_capture_layer_ids(w_.n_layer, n_capture);
    } else {
        cache_.capture_layer_ids = dw_.capture_layer_ids;
    }

    const int mirror_cap = std::min(cfg_.draft_ctx_max, feat_cap);
    if (draft_gpu == last_gpu && cache_.target_feat) {
        // Same GPU: share target_feat directly to avoid duplicate ring + sync copies.
        feature_mirror_ = {};
        feature_mirror_.target_feat     = cache_.target_feat;
        feature_mirror_.cap             = cache_.target_feat_cap;
        feature_mirror_.n_target_layers = n_capture;
        feature_mirror_.hidden_size     = w_.n_embd;
        feature_mirror_.device          = draft_gpu;
        feature_mirror_.target_device   = last_gpu;
        feature_mirror_.storage_type    = cache_.target_feat->type;
        feature_mirror_owning_          = false;
    } else {
        feature_mirror_owning_ = true;
        if (!draft_feature_mirror_init(feature_mirror_, draft_backend_,
                                       draft_gpu, last_gpu, mirror_cap,
                                       n_capture, w_.n_embd)) {
            std::fprintf(stderr, "[muse-glimmer] feature mirror init failed\n");
            free_decode_draft();
            return false;
        }
    }

    delete dflash_target_;
    dflash_target_ = new MuseGlimmerDFlashTarget(*this, backend_);
    draft_parked_ = false;
    std::printf("[muse-glimmer] spec-decode ready: capture_layers=%d mirror_cap=%d\n",
                n_capture, mirror_cap);
    return true;
}

void MuseGlimmerBackend::free_decode_draft() {
    clear_step_graphs();
    if (batch_engine_) batch_engine_->release_draft_graphs();
    free_paged_target_feat();
    draft_kv_free(draft_kv_);
    delete dflash_target_;
    dflash_target_ = nullptr;
    if (feature_mirror_owning_) {
        draft_feature_mirror_free(feature_mirror_);
    } else {
        feature_mirror_ = {};
        feature_mirror_owning_ = true;
    }
    if (cache_.feat_buf) {
        ggml_backend_buffer_free(cache_.feat_buf); cache_.feat_buf = nullptr;
    }
    if (cache_.feat_ctx) { ggml_free(cache_.feat_ctx); cache_.feat_ctx = nullptr; }
    cache_.target_feat = nullptr;
    cache_.target_feat_cap = 0;
    if (dw_.ctx) free_draft_weights(dw_);
    if (draft_backend_) {
        if (owns_draft_backend_) {
            ggml_backend_free(draft_backend_);
        }
        draft_backend_ = nullptr;
        owns_draft_backend_ = true;
    }
}

void MuseGlimmerBackend::free_drafter() { free_decode_draft(); }

// ── Step forward ───────────────────────────────────────────────────────

bool MuseGlimmerBackend::do_step(const float * embed, int n_tokens, int kv_start,
                                 std::vector<float> & out_logits,
                                 int capture_base,
                                 std::vector<float> * all_logits,
                                 std::vector<int32_t> * all_argmax,
                                 bool need_logits,
                                 bool skip_host_logits_readback,
                                 const luce::common::DDTree * tree) {
    if (shards_.empty()) return false;
    const bool step_debug = std::getenv("LUCE_MUSE_STEP_DEBUG") != nullptr;
    auto t_step0 = std::chrono::steady_clock::now();
    const int hidden = w_.n_embd;
    const int H      = w_.n_head;
    const int Hk     = w_.n_head_kv;
    const int D      = w_.head_dim;
    const int vocab  = w_.n_vocab;
    const int kv_len = kv_start + n_tokens;
    const int win    = w_.swa_window;
    const bool tree_mode = (tree != nullptr && n_tokens == 1 + tree->n_nodes && n_tokens <= 32);
    static const bool env_qkv_4way = [] {
        const char * e = std::getenv("LUCE_MUSE_QKV_4WAY");
        return e ? std::atoi(e) != 0 : true;
    }();
    static const bool no_graphs = std::getenv("LUCE_MUSE_NO_GRAPHS") != nullptr;
    static const int capture_shift = [] {
        const char * s = std::getenv("LUCE_MUSE_CAPTURE_SHIFT");
        return s ? std::atoi(s) : -1;
    }();
    static const bool reverse_capture = std::getenv("LUCE_MUSE_CAPTURE_REVERSE") != nullptr;

    const int swa_cap = cache_.swa_cap > 0 ? cache_.swa_cap : cache_.max_ctx;
    const int swa_view_len = (kv_len <= swa_cap)
        ? std::min(swa_cap, muse_causal_kv_bucket(kv_len))
        : swa_cap;
    const bool want_capture = (capture_base >= 0 && cache_.target_feat != nullptr);
    const bool argmax_only = (all_argmax && !all_logits);
    MuseStepOutputMode final_out_mode = MuseStepOutputMode::None;
    if (argmax_only) final_out_mode = MuseStepOutputMode::AllArgmax;
    else if (all_logits) final_out_mode = MuseStepOutputMode::AllLogits;
    else if (need_logits) final_out_mode = MuseStepOutputMode::LastLogits;

    const int n_cap = (int)cache_.capture_layer_ids.size();
    const int feat_cap = cache_.target_feat_cap;
    const int64_t q_dim = (int64_t)H * D;
    const int64_t kv_dim = (int64_t)Hk * D;

    // Prepare host metadata buffers once for all shards.
    std::vector<int32_t> pos(n_tokens);
    std::vector<int64_t> idxs(n_tokens);
    std::vector<int64_t> idxs_swa(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        pos[i] = tree_mode ? (i == 0 ? kv_start : kv_start + tree->depths[i - 1]) : (kv_start + i);
        idxs[i] = kv_start + i;
        idxs_swa[i] = (kv_start + i) % swa_cap;
    }
    std::vector<int64_t> fidx;
    if (want_capture && n_cap > 0 && feat_cap > 0) {
        fidx.resize((size_t)n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            fidx[(size_t)i] = (int64_t)((capture_base + i) % feat_cap) * n_cap;
        }
    }

    const ggml_fp16_t zero_h = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t neg_inf_h = ggml_fp32_to_fp16(-INFINITY);

    MuseStepGraph * prev_sg = nullptr;
    std::vector<std::pair<int, ggml_tensor *>> pending_remote_caps;
    MuseStepGraph * final_sg = nullptr;
    auto t_step1 = t_step0;

    for (size_t si = 0; si < shards_.size(); ++si) {
        ShardState & sh = *shards_[si];
        const bool is_first = (si == 0);
        const bool is_last  = (si + 1 == shards_.size());
        const MuseStepOutputMode out_mode = is_last ? final_out_mode : MuseStepOutputMode::None;
        const bool maskless_causal = n_tokens >= 2 && sh.maskless_causal;
        const bool swa_maskless = maskless_causal && (kv_len <= (cache_.swa_cap > 0 ? cache_.swa_cap : std::min(cache_.max_ctx, std::max(w_.swa_window + 512, 2560))));
        const bool norm_unfused = !sh.norm_fuse;
        const bool use_weight_stacks = use_muse_weight_stack(sh.backend);

        bool used_full = false, used_swa = false;
        int full_max_cap = cache_.max_ctx;
        for (int il = sh.layer_begin; il < sh.layer_end; ++il) {
            if (w_.layers[il].is_swa) used_swa = true;
            else {
                used_full = true;
                if (il < (int)cache_.k.size() && cache_.k[il]) {
                    full_max_cap = (int)cache_.k[il]->ne[1];
                }
            }
        }
        const int full_view_len = std::min(muse_causal_kv_bucket(kv_len), full_max_cap);

        MuseStepGraph * sg = nullptr;
        for (size_t i = 0; i < sh.step_graphs.size(); ++i) {
            if (sh.step_graphs[i]->matches(n_tokens, full_view_len, swa_view_len,
                                           want_capture, out_mode, maskless_causal,
                                           swa_maskless, tree_mode,
                                           use_weight_stacks, env_qkv_4way)) {
                sg = sh.step_graphs[i].get();
                if (i + 1 < sh.step_graphs.size()) {
                    auto u = std::move(sh.step_graphs[i]);
                    sh.step_graphs.erase(sh.step_graphs.begin() + (ptrdiff_t)i);
                    sh.step_graphs.push_back(std::move(u));
                }
                break;
            }
        }

        if (!sg) {
            auto built = std::make_unique<MuseStepGraph>();
            built->backend = sh.backend;
            built->n_tokens = n_tokens;
            built->full_view_len = full_view_len;
            built->swa_view_len = swa_view_len;
            built->capture = want_capture;
            built->out_mode = out_mode;
            built->maskless_causal = maskless_causal;
            built->swa_maskless = swa_maskless;
            built->tree_mode = tree_mode;
            built->use_stacks = use_weight_stacks;
            built->use_4way_qkv = env_qkv_4way;

            const size_t capture_nodes = want_capture ? (size_t)n_cap * 16 : 0;
            const size_t graph_nodes = 8192 + capture_nodes + 1024;
            const size_t tensor_count = 16384 + capture_nodes;
            const size_t arena_size = ggml_tensor_overhead() * tensor_count
                                    + ggml_graph_overhead_custom(graph_nodes, false)
                                    + 256 * 1024;
            built->arena.assign(arena_size, 0);
            ggml_init_params ip{};
            ip.mem_size = built->arena.size();
            ip.mem_buffer = built->arena.data();
            ip.no_alloc = true;
            ggml_context * ctx = ggml_init(ip);
            if (!ctx) return false;
            built->ctx = ctx;

            ggml_cgraph * gf = ggml_new_graph_custom(ctx, graph_nodes, false);
            built->gf = gf;

            built->inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_tokens);
            ggml_set_name(built->inp, is_first ? "inp_embed" : "inp_hidden");
            ggml_set_input(built->inp);
            ggml_tensor * cur = is_first ? ggml_rms_norm(ctx, built->inp, kPreNormEps) : built->inp;

            built->positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
            ggml_set_name(built->positions, "positions");
            ggml_set_input(built->positions);
            built->kv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
            ggml_set_name(built->kv_idxs, "kv_idxs");
            ggml_set_input(built->kv_idxs);
            built->kv_idxs_swa = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
            ggml_set_name(built->kv_idxs_swa, "kv_idxs_swa");
            ggml_set_input(built->kv_idxs_swa);

            if (!maskless_causal && used_full) {
                built->mask_full = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, full_view_len, n_tokens);
                ggml_set_name(built->mask_full, "mask_full");
                ggml_set_input(built->mask_full);
            }
            if (used_swa && !swa_maskless) {
                built->mask_swa = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, swa_view_len, n_tokens);
                ggml_set_name(built->mask_swa, "mask_swa");
                ggml_set_input(built->mask_swa);
            }
            if (maskless_causal) {
                built->causal_kv_start = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tree_mode ? (1 + 2 * n_tokens) : 1);
                ggml_set_name(built->causal_kv_start, "causal_kv_start");
                ggml_set_input(built->causal_kv_start);
            }

            ggml_tensor * feat_rows = nullptr;
            if (is_last && want_capture && cache_.target_feat && n_cap > 0 && feat_cap > 0) {
                const size_t felt = ggml_element_size(cache_.target_feat);
                feat_rows = ggml_view_2d(ctx, cache_.target_feat, hidden,
                                         (int64_t)n_cap * feat_cap,
                                         (size_t)hidden * felt, 0);
                built->feat_idxs.assign((size_t)n_cap, nullptr);

                // Ingest captured residuals from earlier shards into cache_.target_feat.
                for (int k = 0; k < n_cap; ++k) {
                    const int cap_il = cache_.capture_layer_ids[k] + capture_shift;
                    if (cap_il >= 0 && cap_il < sh.layer_begin) {
                        ggml_tensor * fi = built->feat_idxs[0];
                        if (!fi) {
                            fi = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
                            ggml_set_name(fi, "feat_idxs");
                            ggml_set_input(fi);
                            built->feat_idxs[0] = fi;
                        }
                        const int feat_slot = reverse_capture ? (n_cap - 1 - k) : k;
                        ggml_tensor * rc_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_tokens);
                        char rnm[64];
                        std::snprintf(rnm, sizeof(rnm), "remote_cap_in_%d", feat_slot);
                        ggml_set_name(rc_in, rnm);
                        ggml_set_input(rc_in);
                        built->remote_cap_ins.push_back(rc_in);
                        built->remote_cap_in_slots.push_back(feat_slot);

                        ggml_tensor * feat_rows_k = ggml_view_2d(
                            ctx, cache_.target_feat, hidden,
                            (int64_t)n_cap * feat_cap - feat_slot,
                            (size_t)hidden * felt,
                            (size_t)feat_slot * (size_t)hidden * felt);
                        ggml_build_forward_expand(gf, ggml_set_rows(ctx, feat_rows_k, rc_in, fi));
                    }
                }
            }

            for (int il = sh.layer_begin; il < sh.layer_end; ++il) {
                const auto & L = w_.layers[il];

                ggml_tensor * normed = mg_norm_mul(ctx, cur, L.attn_norm, kPreNormEps, norm_unfused);

                if (want_capture && cache_.target_feat && n_cap > 0 && feat_cap > 0) {
                    for (int k = 0; k < n_cap; ++k) {
                        if (cache_.capture_layer_ids[k] + capture_shift != il) continue;
                        const int feat_slot = reverse_capture ? (n_cap - 1 - k) : k;
                        ggml_tensor * cur_2d = ggml_reshape_2d(ctx, cur, hidden, n_tokens);
                        if (is_last && feat_rows) {
                            ggml_tensor * fi = built->feat_idxs[0];
                            if (!fi) {
                                fi = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
                                ggml_set_name(fi, "feat_idxs");
                                ggml_set_input(fi);
                                built->feat_idxs[0] = fi;
                            }
                            const size_t felt = ggml_element_size(cache_.target_feat);
                            ggml_tensor * feat_rows_k = ggml_view_2d(
                                ctx, cache_.target_feat, hidden,
                                (int64_t)n_cap * feat_cap - feat_slot,
                                (size_t)hidden * felt,
                                (size_t)feat_slot * (size_t)hidden * felt);
                            ggml_build_forward_expand(gf, ggml_set_rows(ctx, feat_rows_k, cur_2d, fi));
                        } else if (!is_last) {
                            ggml_tensor * cap_out = ggml_cont(ctx, cur_2d);
                            char cnm[64];
                            std::snprintf(cnm, sizeof(cnm), "remote_cap_out_%d", feat_slot);
                            ggml_set_name(cap_out, cnm);
                            ggml_set_output(cap_out);
                            built->remote_cap_outs.push_back(cap_out);
                            built->remote_cap_slots.push_back(feat_slot);
                            ggml_build_forward_expand(gf, cap_out);
                        }
                        break;
                    }
                }
                ggml_tensor * Q = nullptr;
                ggml_tensor * gate = nullptr;
                ggml_tensor * K = nullptr;
                ggml_tensor * V = nullptr;

                const bool use_4way = use_weight_stacks && env_qkv_4way && L.wq_gate_kv &&
                    ggml_backend_cuda_row_stack_inexact(sh.backend, L.wq_gate_kv, q_dim, n_tokens) == nullptr &&
                    ggml_backend_cuda_row_stack_inexact(sh.backend, L.wq_gate_kv, kv_dim, n_tokens) == nullptr;
                if (use_4way) {
                    ggml_tensor * qgkv = ggml_mul_mat(ctx, L.wq_gate_kv, normed);
                    const size_t elt = ggml_element_size(qgkv);
                    Q = ggml_view_3d(ctx, qgkv, D, H, n_tokens, (size_t)D * elt, qgkv->nb[1], 0);
                    gate = ggml_view_2d(ctx, qgkv, q_dim, n_tokens, qgkv->nb[1],
                                        (size_t)q_dim * elt);
                    K = ggml_view_3d(ctx, qgkv, D, Hk, n_tokens, (size_t)D * elt, qgkv->nb[1],
                                     (size_t)(2 * q_dim) * elt);
                    V = ggml_view_3d(ctx, qgkv, D, Hk, n_tokens, (size_t)D * elt, qgkv->nb[1],
                                     (size_t)(2 * q_dim + kv_dim) * elt);
                } else {
                    if (use_weight_stacks && L.wq_gate &&
                        ggml_backend_cuda_row_stack_inexact(sh.backend, L.wq_gate, q_dim, n_tokens) == nullptr) {
                        ggml_tensor * qg = ggml_mul_mat(ctx, L.wq_gate, normed);
                        const size_t elt = ggml_element_size(qg);
                        Q = ggml_view_3d(ctx, qg, D, H, n_tokens, (size_t)D * elt, qg->nb[1], 0);
                        gate = ggml_view_2d(ctx, qg, q_dim, n_tokens, qg->nb[1],
                                            (size_t)q_dim * elt);
                    } else {
                        Q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.wq, normed), D, H, n_tokens);
                        gate = ggml_mul_mat(ctx, L.wqkv_gate, normed);
                    }
                    if (use_weight_stacks && L.wkv &&
                        ggml_backend_cuda_row_stack_inexact(sh.backend, L.wkv, kv_dim, n_tokens) == nullptr) {
                        ggml_tensor * kv = ggml_mul_mat(ctx, L.wkv, normed);
                        const size_t elt = ggml_element_size(kv);
                        K = ggml_view_3d(ctx, kv, D, Hk, n_tokens, (size_t)D * elt, kv->nb[1], 0);
                        V = ggml_view_3d(ctx, kv, D, Hk, n_tokens, (size_t)D * elt, kv->nb[1],
                                         (size_t)kv_dim * elt);
                    } else {
                        K = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.wk, normed), D, Hk, n_tokens);
                        V = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.wv, normed), D, Hk, n_tokens);
                    }
                }

                Q = mg_norm_mul(ctx, Q, L.q_norm, kPreNormEps, norm_unfused);
                K = mg_norm_mul(ctx, K, L.k_norm, kPreNormEps, norm_unfused);

                if (L.is_swa) {
                    Q = ggml_rope_ext(ctx, Q, built->positions, nullptr,
                                      D, GGML_ROPE_TYPE_NORMAL, 0,
                                      w_.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                    K = ggml_rope_ext(ctx, K, built->positions, nullptr,
                                      D, GGML_ROPE_TYPE_NORMAL, 0,
                                      w_.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                }

                ggml_tensor * K2d = ggml_view_2d(ctx, K, D * Hk, n_tokens, K->nb[2], 0);
                ggml_tensor * V2d = ggml_view_2d(ctx, V, D * Hk, n_tokens, V->nb[2], 0);
                ggml_tensor * layer_kv_idxs = L.is_swa ? built->kv_idxs_swa : built->kv_idxs;
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache_.k[il], K2d, layer_kv_idxs));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache_.v[il], V2d, layer_kv_idxs));

                const int view_len = L.is_swa ? swa_view_len : full_view_len;
                const size_t kv_row_bytes = ggml_row_size(cache_.k[il]->type, D * Hk);
                const size_t head_bytes   = ggml_row_size(cache_.k[il]->type, D);
                ggml_tensor * K_full = ggml_view_3d(ctx, cache_.k[il], D, view_len, Hk,
                                                     kv_row_bytes, head_bytes, 0);
                ggml_tensor * V_full = ggml_view_3d(ctx, cache_.v[il], D, view_len, Hk,
                                                     kv_row_bytes, head_bytes, 0);

                ggml_tensor * Qfa = ggml_permute(ctx, Q, 0, 2, 1, 3);
                const bool layer_maskless = L.is_swa ? swa_maskless : maskless_causal;
                ggml_tensor * mask = L.is_swa ? built->mask_swa : built->mask_full;
                ggml_tensor * attn = ggml_flash_attn_ext(
                    ctx, Qfa, K_full, V_full,
                    layer_maskless ? nullptr : mask,
                    1.0f / std::sqrt((float)D), 0.0f, 0.0f);
                if (layer_maskless) {
                    attn->op_params[4] = 0x43415553;
                    attn->op_params[5] = 0;
                    attn->op_params[8] = L.is_swa ? win : 0;
                    attn->src[6] = built->causal_kv_start;
                }
                ggml_tensor * attn_2d = ggml_reshape_2d(ctx, attn, q_dim, n_tokens);
                gate = ggml_sigmoid(ctx, gate);
                attn_2d = ggml_mul_inplace(ctx, attn_2d, gate);

                ggml_tensor * attn_out = ggml_mul_mat(ctx, L.wo, attn_2d);
                ggml_tensor * post = mg_norm_mul(ctx, attn_out, L.attn_post_norm, kPostNormEps, norm_unfused);
                ggml_tensor * ffn_inp = ggml_add(ctx, post, cur);
                ggml_tensor * ffn_in = mg_norm_mul(ctx, ffn_inp, L.ffn_norm, kPreNormEps, norm_unfused);

                ggml_tensor * ffn_act = nullptr;
                if (use_weight_stacks && L.ffn_gate_up &&
                    ggml_backend_cuda_row_stack_inexact(sh.backend, L.ffn_gate_up,
                                                        (int64_t)w_.n_ff, n_tokens) == nullptr) {
                    const int64_t n_ff = (int64_t)L.ffn_gate->ne[1];
                    ggml_tensor * gu = ggml_mul_mat(ctx, L.ffn_gate_up, ffn_in);
                    ggml_tensor * gate_v = ggml_view_2d(ctx, gu, n_ff, n_tokens, gu->nb[1], 0);
                    ggml_tensor * up_v = ggml_view_2d(ctx, gu, n_ff, n_tokens, gu->nb[1],
                                                      (size_t)n_ff * ggml_element_size(gu));
                    ffn_act = ggml_swiglu_split(ctx, gate_v, up_v);
                } else {
                    ggml_tensor * gate_f = ggml_mul_mat(ctx, L.ffn_gate, ffn_in);
                    ggml_tensor * up = ggml_mul_mat(ctx, L.ffn_up, ffn_in);
                    ffn_act = ggml_glu_split(ctx, gate_f, up, GGML_GLU_OP_SWIGLU);
                }
                ggml_tensor * ffn_out = ggml_mul_mat(ctx, L.ffn_down, ffn_act);
                ggml_tensor * ffn_post = mg_norm_mul(ctx, ffn_out, L.ffn_post_norm, kPostNormEps, norm_unfused);
                cur = ggml_add(ctx, ffn_inp, ffn_post);
            }

            if (!is_last) {
                ggml_tensor * hout = ggml_cont(ctx, cur);
                ggml_set_name(hout, "shard_hidden_out");
                ggml_set_output(hout);
                built->hidden_out = hout;
                ggml_build_forward_expand(gf, hout);
            } else if (out_mode != MuseStepOutputMode::None) {
                ggml_tensor * last_hidden = (n_tokens > 1 && out_mode == MuseStepOutputMode::LastLogits)
                    ? ggml_view_2d(ctx, cur, hidden, 1, cur->nb[1], (size_t)(n_tokens - 1) * cur->nb[1])
                    : cur;
                ggml_tensor * normed_out = mg_norm_mul(ctx, last_hidden, w_.out_norm, kPreNormEps, norm_unfused);
                ggml_tensor * logits = ggml_mul_mat(ctx, w_.output, normed_out);
                if (out_mode != MuseStepOutputMode::AllArgmax) {
                    if (w_.softcap > 0.0f) {
                        logits = ggml_scale(ctx, logits, w_.logit_scale / w_.softcap);
                        logits = ggml_tanh(ctx, logits);
                        logits = ggml_scale(ctx, logits, w_.softcap);
                    } else if (w_.logit_scale != 1.0f) {
                        logits = ggml_scale(ctx, logits, w_.logit_scale);
                    }
                    ggml_set_output(logits);
                }
                ggml_set_name(logits, "logits");
                built->logits = logits;
                if (out_mode == MuseStepOutputMode::AllArgmax) {
                    ggml_tensor * argmax_t = ggml_argmax(ctx, logits);
                    ggml_set_name(argmax_t, "argmax_logits");
                    ggml_set_output(argmax_t);
                    built->argmax_t = argmax_t;
                    ggml_build_forward_expand(gf, argmax_t);
                } else {
                    ggml_build_forward_expand(gf, logits);
                }
            }

            if (!sh.shared_step_alloc) {
                sh.shared_step_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(sh.backend));
                if (!sh.shared_step_alloc) return false;
            }
            collect_graph_owned_tensors(gf, built->owned_tensors);
            if (!rebind_shared_graph(sh.shared_step_alloc, gf, built->owned_tensors)) {
                std::fprintf(stderr, "[muse-glimmer] graph alloc failed (shard=%zu n=%d kv_start=%d kv_len=%d)\n",
                             si, n_tokens, kv_start, kv_len);
                sh.active_step_graph = nullptr;
                return false;
            }
            gf->uid = ggml_graph_next_uid();
            built->snapshot_node_ptrs();
            sh.active_step_graph = built.get();

            if (sh.step_graphs.size() >= kMaxStepGraphs) {
                if (sh.active_step_graph == sh.step_graphs.front().get()) sh.active_step_graph = nullptr;
                if (last_step_graph_ == sh.step_graphs.front().get()) last_step_graph_ = nullptr;
                sh.step_graphs.erase(sh.step_graphs.begin());
            }
            sg = built.get();
            sh.step_graphs.push_back(std::move(built));
        } else if (sh.active_step_graph != sg) {
            bool ptrs_changed = false;
            if (!rebind_shared_graph(sh.shared_step_alloc, sg->gf, sg->owned_tensors, &ptrs_changed)) {
                std::fprintf(stderr, "[muse-glimmer] graph realloc failed (shard=%zu n=%d)\n", si, n_tokens);
                sh.active_step_graph = nullptr;
                return false;
            }
            if (ptrs_changed || sg->node_ptrs_changed()) {
                sg->gf->uid = ggml_graph_next_uid();
                sg->snapshot_node_ptrs();
            }
            sh.active_step_graph = sg;
        }

        const size_t stage_need =
            (is_first ? sizeof(float) * (size_t)hidden * n_tokens : 0)
            + sizeof(int32_t) * (size_t)n_tokens
            + sizeof(int64_t) * (size_t)n_tokens * (size_t)(2 + (want_capture ? n_cap : 0))
            + (sg->mask_full ? sizeof(ggml_fp16_t) * (size_t)full_view_len * n_tokens : 0)
            + (sg->mask_swa ? sizeof(ggml_fp16_t) * (size_t)swa_view_len * n_tokens : 0)
            + (sg->causal_kv_start ? sizeof(int32_t) * (size_t)(1 + 2 * n_tokens) : 0)
            + 4096;
        sh.step_io_stage.reserve(sh.backend, stage_need);
        sh.step_io_stage.reset();

        if (is_first) {
            t_step1 = std::chrono::steady_clock::now();
            sh.step_io_stage.set(sh.backend, sg->inp, embed, 0, sizeof(float) * (size_t)hidden * n_tokens);
        } else {
            ggml_backend_synchronize(shards_[si - 1]->backend);
            ggml_backend_tensor_copy(prev_sg->hidden_out, sg->inp);
        }
        if (is_last && !pending_remote_caps.empty()) {
            for (size_t rj = 0; rj < sg->remote_cap_ins.size(); ++rj) {
                const int want_slot = sg->remote_cap_in_slots[rj];
                for (const auto & pc : pending_remote_caps) {
                    if (pc.first == want_slot) {
                        ggml_backend_tensor_copy(pc.second, sg->remote_cap_ins[rj]);
                        break;
                    }
                }
            }
        }
        sh.step_io_stage.set(sh.backend, sg->positions, pos.data(), 0, sizeof(int32_t) * (size_t)n_tokens);
        sh.step_io_stage.set(sh.backend, sg->kv_idxs, idxs.data(), 0, sizeof(int64_t) * (size_t)n_tokens);
        sh.step_io_stage.set(sh.backend, sg->kv_idxs_swa, idxs_swa.data(), 0, sizeof(int64_t) * (size_t)n_tokens);
        if (want_capture && !sg->feat_idxs.empty() && sg->feat_idxs[0] && !fidx.empty()) {
            sh.step_io_stage.set(sh.backend, sg->feat_idxs[0], fidx.data(), 0,
                                 sizeof(int64_t) * (size_t)n_tokens);
        }

        if (sg->mask_full) {
            std::vector<ggml_fp16_t> m((size_t)full_view_len * n_tokens, neg_inf_h);
            for (int row = 0; row < n_tokens; ++row) {
                if (tree_mode) {
                    const int end_pre = std::min(full_view_len, kv_start);
                    for (int col = 0; col < end_pre; ++col) m[(size_t)row * full_view_len + col] = zero_h;
                    for (int j = 0; j < n_tokens; ++j) {
                        if (tree->visibility[(size_t)row * n_tokens + j] && kv_start + j < full_view_len) {
                            m[(size_t)row * full_view_len + kv_start + j] = zero_h;
                        }
                    }
                } else {
                    const int last_visible = kv_start + row;
                    const int end_col = std::min(full_view_len, last_visible + 1);
                    for (int col = 0; col < end_col; ++col) {
                        m[(size_t)row * full_view_len + col] = zero_h;
                    }
                }
            }
            sh.step_io_stage.set(sh.backend, sg->mask_full, m.data(), 0, sizeof(ggml_fp16_t) * m.size());
        }
        if (sg->mask_swa) {
            std::vector<ggml_fp16_t> m((size_t)swa_view_len * (size_t)n_tokens, neg_inf_h);
            for (int row = 0; row < n_tokens; ++row) {
                if (tree_mode) {
                    const int q_depth = (row == 0) ? 0 : tree->depths[row - 1];
                    const int first_visible = std::max(0, kv_start + q_depth - win + 1);
                    for (int abs_col = first_visible; abs_col < kv_start; ++abs_col) {
                        const int slot = abs_col % swa_cap;
                        if (slot < swa_view_len) m[(size_t)row * swa_view_len + slot] = zero_h;
                    }
                    for (int j = 0; j < n_tokens; ++j) {
                        if (tree->visibility[(size_t)row * n_tokens + j]) {
                            const int slot = (kv_start + j) % swa_cap;
                            if (slot < swa_view_len) m[(size_t)row * swa_view_len + slot] = zero_h;
                        }
                    }
                } else {
                    const int last_visible = kv_start + row;
                    const int first_visible = std::max(0, last_visible - win + 1);
                    for (int abs_col = first_visible; abs_col <= last_visible; ++abs_col) {
                        const int slot = abs_col % swa_cap;
                        if (slot < swa_view_len) {
                            m[(size_t)row * swa_view_len + slot] = zero_h;
                        }
                    }
                }
            }
            sh.step_io_stage.set(sh.backend, sg->mask_swa, m.data(), 0, sizeof(ggml_fp16_t) * m.size());
        }
        if (sg->causal_kv_start) {
            if (tree_mode) {
                std::vector<int32_t> cs_buf((size_t)(1 + 2 * n_tokens), 0);
                cs_buf[0] = kv_start;
                for (int row = 0; row < n_tokens; ++row) {
                    uint32_t tmask = 0u;
                    for (int j = 0; j < n_tokens; ++j) {
                        if (tree->visibility[(size_t)row * n_tokens + j]) tmask |= (1u << j);
                    }
                    cs_buf[(size_t)(1 + row)] = (int32_t) tmask;
                    cs_buf[(size_t)(1 + n_tokens + row)] = (row == 0) ? 0 : tree->depths[row - 1];
                }
                sh.step_io_stage.set(sh.backend, sg->causal_kv_start, cs_buf.data(), 0, sizeof(int32_t) * cs_buf.size());
            } else {
                const int32_t causal_start = kv_start;
                sh.step_io_stage.set(sh.backend, sg->causal_kv_start, &causal_start, 0, sizeof(causal_start));
            }
        }

        ggml_status st;
        {
            ScopedCudaGraphOverrides graph_scope(
                /*disable_graphs=*/no_graphs,
                /*mmvq_max_ncols=*/0,
                /*skip_property_check=*/(!no_graphs && sg->gf && sg->gf->uid != 0));
            static const bool muse_smq_on = []() {
                const char * e = std::getenv("LUCE_MUSE_SMQ_Q4K");
                return !(e && e[0] == '0' && e[1] == '\0');
            }();
            const bool smq_on = muse_smq_on && n_tokens >= 9 && n_tokens <= 32;
            if (smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
            st = ggml_backend_graph_compute(sh.backend, sg->gf);
            if (smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
        }
        if (st != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "[muse-glimmer] graph compute failed (shard=%zu status=%d)\n", si, (int)st);
            return false;
        }

        if (!is_last) {
            prev_sg = sg;
            for (size_t cj = 0; cj < sg->remote_cap_outs.size(); ++cj) {
                pending_remote_caps.emplace_back(sg->remote_cap_slots[cj], sg->remote_cap_outs[cj]);
            }
        } else {
            final_sg = sg;
            last_step_graph_ = sg;
        }
    }

    if (step_debug) {
        auto t_step2 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[muse-step-debug] n=%d kv_start=%d build_alloc=%.2fms compute=%.2fms\n",
                     n_tokens, kv_start,
                     std::chrono::duration<double, std::milli>(t_step1 - t_step0).count(),
                     std::chrono::duration<double, std::milli>(t_step2 - t_step1).count());
    }
    if (final_out_mode == MuseStepOutputMode::AllArgmax && final_sg && final_sg->argmax_t) {
        all_argmax->resize((size_t)n_tokens);
        ggml_backend_tensor_get(final_sg->argmax_t, all_argmax->data(), 0,
                                sizeof(int32_t) * all_argmax->size());
    } else if (final_sg && final_sg->logits && !skip_host_logits_readback) {
        out_logits.resize((size_t)vocab);
        ggml_backend_tensor_get(final_sg->logits, out_logits.data(), 0,
                                sizeof(float) * (size_t)vocab);
        if (all_logits) {
            all_logits->resize((size_t)vocab * (size_t)n_tokens);
            ggml_backend_tensor_get(final_sg->logits, all_logits->data(), 0,
                                    sizeof(float) * all_logits->size());
        }
    }

    return true;
}

bool MuseGlimmerBackend::do_verify_device_logits(const std::vector<int32_t> & tokens, int base_pos) {
    const int n_tokens = (int)tokens.size();
    if (n_tokens <= 0) return false;
    std::vector<float> embed((size_t)n_tokens * w_.n_embd);
    if (!w_.embedder.embed(tokens.data(), n_tokens, embed.data())) return false;
    std::vector<float> dummy_last;
    std::vector<float> dummy_all;
    return do_step(embed.data(), n_tokens, base_pos, dummy_last, base_pos,
                   &dummy_all, nullptr, /*need_logits=*/true,
                   /*skip_host_logits_readback=*/true);
}

bool MuseGlimmerBackend::do_verify_tree_argmax(const std::vector<int32_t> & tokens,
                                               const luce::common::DDTree & tree,
                                               int base_pos,
                                               std::vector<int32_t> & out_argmax) {
    const int n_tokens = (int)tokens.size();
    if (n_tokens <= 0) return false;
    std::vector<float> embed((size_t)n_tokens * w_.n_embd);
    if (!w_.embedder.embed(tokens.data(), n_tokens, embed.data())) return false;
    std::vector<float> dummy_last;
    return do_step(embed.data(), n_tokens, base_pos, dummy_last, base_pos,
                   nullptr, &out_argmax, /*need_logits=*/false,
                   /*skip_host_logits_readback=*/false, &tree);
}

bool MuseGlimmerBackend::do_verify_tree_device_logits(const std::vector<int32_t> & tokens,
                                                      const luce::common::DDTree & tree,
                                                      int base_pos) {
    const int n_tokens = (int)tokens.size();
    if (n_tokens <= 0) return false;
    std::vector<float> embed((size_t)n_tokens * w_.n_embd);
    if (!w_.embedder.embed(tokens.data(), n_tokens, embed.data())) return false;
    std::vector<float> dummy_last;
    std::vector<float> dummy_all;
    return do_step(embed.data(), n_tokens, base_pos, dummy_last, base_pos,
                   &dummy_all, nullptr, /*need_logits=*/true,
                   /*skip_host_logits_readback=*/true, &tree);
}

bool MuseGlimmerBackend::read_verify_row(int row, std::vector<float> & out) {
    if (!last_step_graph_ || !last_step_graph_->logits || row < 0 || row >= last_step_graph_->n_tokens) {
        return false;
    }
    const int vocab = w_.n_vocab;
    out.resize((size_t)vocab);
    const size_t row_bytes = sizeof(float) * (size_t)vocab;
    ggml_backend_tensor_get(last_step_graph_->logits, out.data(),
                            (size_t)row * row_bytes, row_bytes);
    return true;
}

int32_t MuseGlimmerBackend::sample_verify_row(int row, const SamplerCfg & cfg,
                                              const std::vector<int32_t> & hist,
                                              std::mt19937_64 & rng,
                                              std::vector<float> & fallback_buf) {
#ifdef LUCE_HAVE_GPU_SAMPLER
    if (gpu_sampler_enabled() &&
        last_step_graph_ && last_step_graph_->logits && last_step_graph_->logits->data &&
        row >= 0 && row < last_step_graph_->n_tokens &&
        ggml_backend_is_cuda(backend_)) {
        const float * d_row = static_cast<const float *>(last_step_graph_->logits->data)
                            + (size_t)row * (size_t)w_.n_vocab;
        std::vector<int32_t> pen_hist;
        const bool has_pen = cfg.rep_pen > 1.0f || cfg.freq_pen != 0.0f || cfg.pres_pen != 0.0f;
        if (has_pen && !hist.empty() && cfg.rep_window > 0) {
            const size_t win = std::min<size_t>(hist.size(), (size_t)cfg.rep_window);
            pen_hist.assign(hist.end() - (ptrdiff_t)win, hist.end());
        }
        double r_u = 0.0;
        if (cfg.temp > 0.0f) {
            std::uniform_real_distribution<double> u(0.0, 1.0);
            r_u = u(rng);
        }
        void * stream = ggml_backend_cuda_enter_stream(backend_);
        const int tok = geometric_sample_device_logits_cuda(
            d_row, w_.n_vocab, cfg, pen_hist, r_u, stream);
        if (tok >= 0) return tok;
    }
#endif
    if (!read_verify_row(row, fallback_buf)) return -1;
    return sample_logits(fallback_buf.data(), (int)fallback_buf.size(), cfg, hist, rng);
}

// ── Embed helper ───────────────────────────────────────────────────────

bool MuseGlimmerBackend::embed_one(int32_t tok, std::vector<float> & embed_buf) {
    const int hidden = w_.n_embd;
    embed_buf.resize((size_t)hidden);
    return w_.embedder.embed(&tok, 1, embed_buf.data());
}

// ── Prefill ────────────────────────────────────────────────────────────

int MuseGlimmerBackend::do_prefill(const std::vector<int32_t> & tokens,
                                    const DaemonIO & io, int kv_offset,
                                    int snap_slot, int snap_pos,
                                    const MuseGlimmerImageRows * images,
                                    const std::vector<int32_t> * key_tokens) {
    const int hidden = w_.n_embd;
    const int total  = (int)tokens.size();
    const int chunk  = std::max(1, cfg_.chunk);
    const int total_end = kv_offset + total;
    const int feat_cap = cache_.target_feat_cap > 0 ? cache_.target_feat_cap : 0;
    int committed = kv_offset;

    std::vector<float> embed_buf((size_t)chunk * hidden);

    for (int start = 0; start < total; ) {
        if (io.is_cancelled()) break;
        int n = std::min(chunk, total - start);
        const int chunk_start = kv_offset + start;
        if (snap_slot >= 0 && snap_pos > chunk_start && snap_pos < chunk_start + n) {
            n = snap_pos - chunk_start;
        }

        if (!w_.embedder.embed(tokens.data() + start, n, embed_buf.data())) {
            return -1;
        }
        if (images) {
            images->overwrite(embed_buf.data(), chunk_start, n, hidden);
        }

        std::vector<float> logits;
        const bool is_last_chunk = (start + n >= total);
        const int chunk_end = chunk_start + n;
        const bool need_feat_tail = (chunk_end > total_end - feat_cap);
        const bool need_feat_snap = (snap_slot >= 0 && snap_pos > 0 &&
                                     chunk_start < snap_pos && chunk_end > snap_pos - feat_cap);
        const bool capture = cache_.target_feat && feature_mirror_.target_feat &&
                             (feat_cap <= 0 || need_feat_tail || need_feat_snap);
        const int capture_base = capture ? chunk_start : -1;
        if (!do_step(embed_buf.data(), n, chunk_start, logits, capture_base,
                     nullptr, nullptr, is_last_chunk)) {
            return -1;
        }
        if (capture_base >= 0 && !draft_parked_ && feature_mirror_owning_) {
            draft_feature_mirror_sync_range(cache_.target_feat, cache_.target_feat_cap,
                                            feature_mirror_, chunk_start, n);
        }
        committed = chunk_end;
        cache_.cur_pos = committed;
        if ((int)live_kv_tokens_.size() == chunk_start) {
            if (key_tokens && (int)key_tokens->size() >= chunk_end) {
                live_kv_tokens_.insert(live_kv_tokens_.end(),
                                       key_tokens->begin() + chunk_start,
                                       key_tokens->begin() + chunk_end);
                live_kv_valid_ = true;
            } else if (!images) {
                live_kv_tokens_.insert(live_kv_tokens_.end(),
                                       tokens.begin() + start,
                                       tokens.begin() + start + n);
                live_kv_valid_ = true;
            } else {
                live_kv_valid_ = false;
            }
        } else {
            live_kv_valid_ = false;
        }
        if (is_last_chunk) {
            last_logits_ = std::move(logits);
        }
        if (snap_slot >= 0 && committed == snap_pos) {
            if (snapshot_save(snap_slot)) {
                std::fprintf(stderr, "[muse-glimmer] inline-snap slot=%d cur_pos=%d\n",
                             snap_slot, snap_pos);
            }
        }
        start += n;
    }

    return committed;
}

// ── Decode ─────────────────────────────────────────────────────────────

bool MuseGlimmerBackend::do_decode(int committed, std::vector<int32_t> & out_tokens,
                                    const DaemonIO & io, ThinkingBudget & budget,
                                    bool & forced_close) {
    const int vocab = w_.n_vocab;
    std::vector<float> logits;
    std::vector<float> embed_buf;
    const int repeat_guard = muse_degenerate_repeat_guard();
    int repeat_tok = -1, repeat_run = 0;
    bool in_tool_call = false;

    while (budget.remaining() > 0) {
        if (last_logits_.empty()) return false;
        logits = std::move(last_logits_);

        int32_t next;
        if (sampler_.needs_logit_processing()) {
            next = sample_logits(logits.data(), vocab, sampler_,
                                 out_tokens, sampler_rng_);
        } else {
            next = 0;
            float best = logits[0];
            for (int j = 1; j < vocab; ++j) {
                if (logits[j] > best) { best = logits[j]; next = j; }
            }
        }

        // ThinkingBudget loop detection arms the close sequence here; direct
        // backends (no scheduler) must arm it themselves.
        budget.arm_loop_close();
        next = budget.apply(next).token;
        forced_close = budget.forced_close();
        out_tokens.push_back(next);
        if (live_kv_valid_) live_kv_tokens_.push_back(next);
        io.emit(next);
        cache_.last_tok = next;
        if (!in_tool_call && is_tool_opener_at_end(out_tokens)) {
            in_tool_call = true;
            budget.disarm();
            std::fprintf(stderr, "[muse-glimmer] tool call started; budget loop guard disarmed\n");
        }
        if (repeat_guard > 0 && !in_tool_call) {
            if (next == repeat_tok) repeat_run++;
            else { repeat_tok = next; repeat_run = 1; }
            if (repeat_run >= repeat_guard) {
                if (!budget.settled()) {
                    std::fprintf(stderr, "[degenerate-decode] token %d repeated %d times - closing thinking\n",
                                 next, repeat_run);
                    budget.request_loop_close();
                } else {
                    std::fprintf(stderr, "[degenerate-decode] token %d repeated %d times - breaking Muse AR loop at committed=%d\n",
                                 next, repeat_run, committed);
                    break;
                }
            }
        }
        if (io.is_cancelled()) break;
        if (next == w_.eos_id || next == w_.eot_id) break;
        if (budget.remaining() <= 0) break;

        // Write the sampled token at position `committed`, then advance.
        if (!embed_one(next, embed_buf)) return false;
        if (!do_step(embed_buf.data(), 1, committed, logits)) return false;
        committed++;
        cache_.cur_pos = committed;
        last_logits_ = std::move(logits);
    }
    return true;
}

// ── Speculative decode (DFlash2) ───────────────────────────────────────

bool MuseGlimmerBackend::do_spec_decode(int committed, int32_t last_tok,
                                         std::vector<int32_t> & out_tokens,
                                         const DaemonIO & io,
                                         ThinkingBudget & budget,
                                         float * accept_rate_out) {
    const int hidden = w_.n_embd;
    DFlashTarget * target = dflash_target_;
    const int q_len = dw_.block_size;
    AdaptiveSpecWidth width_controller(
        q_len, 2, adaptive_spec_width_globally_enabled());

    StepGraph draft_sg;

    std::vector<float>   noise_embed((size_t)hidden * q_len);
    std::vector<int32_t> noise_ids(q_len);
    std::vector<int32_t> draft_tok(q_len);
    std::vector<int32_t> target_tok(q_len);
    std::vector<int32_t> pos_q(q_len);
    std::vector<int32_t> pos_k;
    std::vector<float>   local_hidden;
    ggml_tensor * draft_hidden_t = nullptr;
    bool local_hidden_ready = false;

    bool used_tree_any = false;
    int n_generated = 0, n_draft_steps = 0, n_accept_sum = 0, n_offered_sum = 0;
    auto t_dec0 = std::chrono::steady_clock::now();
    const int repeat_guard = muse_degenerate_repeat_guard();
    int repeat_tok = -1, repeat_run = 0;
    bool degenerate_stop = false;
    bool in_tool_call = false;

    bool spec_debug = std::getenv("LUCE_MUSE_SPEC_DEBUG") != nullptr;
    double t_draft_sum = 0.0, t_verify_sum = 0.0;
    int t_draft_n = 0;
    constexpr int DRAFT_CTX_MAX_DEFAULT = 2048;
    static const bool draft_kv_on = [] {
        const char * e = std::getenv("LUCE_DRAFT_KV");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    bool use_draft_kv = draft_kv_on && feature_mirror_.target_feat != nullptr;
    if (use_draft_kv && draft_kv_.gf && draft_kv_.built_for != (const void *)&dw_) {
        draft_kv_free(draft_kv_);
    }
    if (use_draft_kv && !draft_kv_.gf) {
        const int kv_cap = std::min(feature_mirror_.cap, dw_.swa_window > 0 ? dw_.swa_window : 2048);
        if (!draft_kv_init(draft_kv_, dw_, draft_backend_, kv_cap, nullptr, dw_.block_size)) {
            draft_kv_free(draft_kv_);
            use_draft_kv = false;
            std::fprintf(stderr, "[muse-glimmer-spec] draft-kv init failed; legacy path\n");
        }
    }
    if (use_draft_kv) draft_kv_reset(draft_kv_);
    std::vector<float> mask_embed((size_t)hidden);
    {
        const int32_t mask_id = target->mask_token_id();
        if (!target->embed_tokens(&mask_id, 1, mask_embed.data())) {
            std::fprintf(stderr, "[muse-glimmer-spec] noise embed failed\n");
            return false;
        }
    }
    for (int i = 1; i < q_len; i++) {
        std::memcpy(noise_embed.data() + (size_t)i * hidden,
                    mask_embed.data(), sizeof(float) * (size_t)hidden);
    }
    if (use_draft_kv && q_len > 1) {
        // Upload constant mask rows 1..q_len-1 once; each step only updates row 0.
        ggml_backend_tensor_set(draft_kv_.inp_embed,
                                noise_embed.data() + (size_t)hidden,
                                sizeof(float) * (size_t)hidden,
                                sizeof(float) * (size_t)hidden * (size_t)(q_len - 1));
    }
    while (budget.remaining() > 0) {
        const int need_commit_budget = budget.remaining();
        local_hidden_ready = false;
        draft_hidden_t = nullptr;

        if (budget.needs_ar_tail(q_len)) {
            std::fprintf(stderr,
                "[budget-hook] muse-glimmer spec tail-off at committed=%d "
                "(remaining=%d) — closing thinking on AR, then resuming spec\n",
                committed, need_commit_budget);
            // The budget close sequence needs AR token-wise substitution.
            // Run AR only until the close sequence has been injected and the
            // budget settles, then hand the post-close seed back to DFlash2.
            // (Previously do_decode consumed the entire remaining budget in
            // AR at ~30 tok/s.)
            int32_t candidate = last_tok;
            bool ar_stop = false;
            while (budget.remaining() > 0) {
                budget.arm_loop_close();
                const int32_t tok = budget.apply(candidate).token;
                out_tokens.push_back(tok);
                if (live_kv_valid_) live_kv_tokens_.push_back(tok);
                io.emit(tok);
                cache_.last_tok = tok;
                n_generated++;
                if (!in_tool_call && is_tool_opener_at_end(out_tokens)) {
                    in_tool_call = true;
                    budget.disarm();
                    std::fprintf(stderr, "[muse-glimmer] tool call started; budget loop guard disarmed\n");
                }
                if (repeat_guard > 0 && !in_tool_call) {
                    if (tok == repeat_tok) repeat_run++;
                    else { repeat_tok = tok; repeat_run = 1; }
                    if (repeat_run >= repeat_guard) {
                        if (!budget.settled()) {
                            std::fprintf(stderr, "[degenerate-decode] token %d repeated %d times - closing thinking\n",
                                         tok, repeat_run);
                            budget.request_loop_close();
                        } else {
                            std::fprintf(stderr, "[degenerate-decode] token %d repeated %d times - breaking Muse AR loop at committed=%d\n",
                                         tok, repeat_run, committed);
                            ar_stop = true;
                            break;
                        }
                    }
                }
                if (io.is_cancelled()) { ar_stop = true; break; }
                if (tok == w_.eos_id || tok == w_.eot_id) { ar_stop = true; break; }
                if (budget.remaining() <= 0) { ar_stop = true; break; }

                std::vector<float> emb;
                std::vector<float> logits;
                if (!embed_one(tok, emb)) {
                    std::fprintf(stderr, "[muse-glimmer-spec] AR embed failed\n");
                    step_graph_destroy(draft_sg);
                    return false;
                }
                const int cap_base = (cache_.target_feat && feature_mirror_.target_feat)
                    ? committed : -1;
                if (!do_step(emb.data(), 1, committed, logits, cap_base)) {
                    std::fprintf(stderr, "[muse-glimmer-spec] AR step failed\n");
                    step_graph_destroy(draft_sg);
                    return false;
                }
                if (cap_base >= 0) {
                    if (feature_mirror_owning_)
                    draft_feature_mirror_sync_range(cache_.target_feat, cache_.target_feat_cap,
                                                    feature_mirror_, committed, 1);
                }
                committed++;
                cache_.cur_pos = committed;
                last_logits_ = std::move(logits);
                if (sampler_.needs_logit_processing()) {
                    candidate = sample_logits(last_logits_.data(), w_.n_vocab, sampler_,
                                              out_tokens, sampler_rng_);
                } else {
                    const int vocab = w_.n_vocab;
                    candidate = 0;
                    float best = last_logits_[0];
                    for (int j = 1; j < vocab; ++j) {
                        if (last_logits_[(size_t)j] > best) {
                            best = last_logits_[(size_t)j];
                            candidate = j;
                        }
                    }
                }
                last_tok = candidate;
                if (budget.settled()) break;
            }

            if (ar_stop || budget.remaining() <= 0) {
                auto t_dec1 = std::chrono::steady_clock::now();
                const double decode_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
                const int total_draft_pos = std::max(1, n_offered_sum);
                const double accept_pct = 100.0 * (double)n_accept_sum / (double)total_draft_pos;
                std::fprintf(stderr,
                    "[muse-glimmer-spec] tail-off-stats tokens=%d time=%.3f s "
                    "speed=%.2f tok/s steps=%d accepted=%d/%d (%.1f%%)\n",
                    n_generated, decode_s,
                    n_generated > 0 ? n_generated / decode_s : 0.0,
                    n_draft_steps, n_accept_sum, total_draft_pos, accept_pct);
                if (accept_rate_out) {
                    *accept_rate_out = (float)(n_accept_sum / (double)total_draft_pos);
                }
                io.emit(-1);
                return true;
            }
            // Budget settled: `last_tok` is the next uncommitted seed and
            // `committed` is the live KV position. Continue speculative decode.
            continue;
        }

        // 1. Noise input: [last_tok, MASK, ..., MASK]. The mask embedding
        // is constant across steps, so only row 0 is updated per step.
        noise_ids[0] = last_tok;
        for (int i = 1; i < q_len; i++) noise_ids[i] = target->mask_token_id();
        if (!target->embed_tokens(noise_ids.data(), 1, noise_embed.data())) {
            std::fprintf(stderr, "[muse-glimmer-spec] noise embed failed\n");
            step_graph_destroy(draft_sg);
            return false;
        }

        // 2. Draft compute
        const int ring_cap = feature_mirror_.cap;
        const int draft_ctx = std::min(committed,
            std::min(ring_cap, std::max(DRAFT_CTX_MAX_DEFAULT, cfg_.draft_ctx_max)));
        const int draft_start = committed - draft_ctx;
        int mirror_slot0 = 0;
        const bool use_mirror_view =
            draft_feature_mirror_can_view(feature_mirror_, committed, draft_ctx, mirror_slot0);

        auto t_draft0 = std::chrono::steady_clock::now();
        if (use_draft_kv) {
            static const bool no_graphs_d = std::getenv("LUCE_MUSE_NO_GRAPHS") != nullptr;
            draft_io_stage_.reserve(draft_backend_, sizeof(float) * (size_t)hidden + 65536);
            draft_io_stage_.reset();
            if (!draft_kv_begin_step(draft_kv_, dw_, draft_backend_,
                                     feature_mirror_, committed,
                                     /*width=*/0, /*append_cap=*/0,
                                     /*defer_sync=*/false, &draft_io_stage_)) {
                std::fprintf(stderr, "[muse-glimmer-spec] draft-kv step prep failed\n");
                step_graph_destroy(draft_sg);
                return false;
            }
            draft_io_stage_.set(draft_backend_, draft_kv_.inp_embed, noise_embed.data(), 0,
                                sizeof(float) * (size_t)hidden);
            ggml_status st;
            {
                ScopedCudaGraphOverrides dscope(
                    /*disable_graphs=*/no_graphs_d, 0,
                    /*skip_property_check=*/!no_graphs_d);
                static const bool muse_smq_draft = []() {
                    const char * e = std::getenv("LUCE_MUSE_SMQ_Q4K");
                    return !(e && e[0] == '0' && e[1] == '\0');
                }();
                if (muse_smq_draft) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
                st = ggml_backend_graph_compute(draft_backend_, draft_kv_.gf);
                if (muse_smq_draft) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
            }
            if (st != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "[muse-glimmer-spec] draft-kv compute failed\n");
                step_graph_destroy(draft_sg);
                return false;
            }
            draft_hidden_t = draft_kv_.hidden_states;
        } else {
            if (!build_draft_step(draft_sg, dw_, nullptr, draft_backend_,
                                  draft_ctx,
                                  use_mirror_view ? &feature_mirror_ : nullptr,
                                  committed,
                                  std::min(ring_cap, std::max(DRAFT_CTX_MAX_DEFAULT, cfg_.draft_ctx_max)))) {
                std::fprintf(stderr, "[muse-glimmer-spec] draft build failed\n");
                step_graph_destroy(draft_sg);
                return false;
            }
            if (!use_mirror_view &&
                !copy_feature_ring_range_to_tensor(feature_mirror_, draft_sg.target_hidden_cat,
                                                   draft_start, draft_ctx)) {
                std::fprintf(stderr, "[muse-glimmer-spec] feature copy failed\n");
                step_graph_destroy(draft_sg);
                return false;
            }
            ggml_backend_tensor_set(draft_sg.inp_embed, noise_embed.data(), 0,
                                    sizeof(float) * noise_embed.size());
            pos_k.resize((size_t)draft_ctx + q_len);
            for (int i = 0; i < q_len; i++) pos_q[i] = draft_ctx + i;
            for (int i = 0; i < draft_ctx + q_len; i++) pos_k[i] = i;
            ggml_backend_tensor_set(draft_sg.positions, pos_q.data(), 0,
                                    sizeof(int32_t) * pos_q.size());
            ggml_backend_tensor_set(draft_sg.positions_k, pos_k.data(), 0,
                                    sizeof(int32_t) * pos_k.size());
            auto st = ggml_backend_graph_compute(draft_backend_, draft_sg.gf);
            if (st != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "[muse-glimmer-spec] draft compute failed\n");
                step_graph_destroy(draft_sg);
                return false;
            }
            draft_hidden_t = draft_sg.hidden_states;
            local_hidden.resize((size_t)hidden * q_len);
            ggml_backend_tensor_get(draft_sg.hidden_states, local_hidden.data(), 0,
                                    sizeof(float) * local_hidden.size());
            local_hidden_ready = true;
        }
        if (spec_debug) {
            t_draft_sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_draft0).count();
            t_draft_n++;
        }

        // 3. Project draft hidden → tokens. When the drafter ships the
        // DFlash2 candidate selector, use it (top-k + low-rank path score);
        // otherwise fall back to the plain lm_head argmax projection.
        bool used_selector = false;
        bool used_tree = false;
        DDTree draft_tree;
        std::vector<int> tree_accepted;
        static const bool tree_enabled = []() {
            const char * e = std::getenv("LUCE_MUSE_TREE");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        static const int tree_budget_env = []() {
            const char * e = std::getenv("LUCE_MUSE_TREE_BUDGET");
            return e ? std::max(1, std::min(31, std::atoi(e))) : 15;
        }();
        static const bool tree_chain_seed = []() {
            const char * e = std::getenv("LUCE_MUSE_TREE_CHAIN_SEED");
            return e && e[0] == '1';
        }();
        static const float tree_score_temp = []() {
            const char * e = std::getenv("LUCE_MUSE_TREE_SCORE_TEMP");
            return e ? (float)std::atof(e) : 1.0f;
        }();
        static const bool disable_selector = std::getenv("LUCE_MUSE_NO_SELECTOR") != nullptr;
        if (!disable_selector && dw_.selector.enabled && q_len > 1) {
            if (use_draft_kv && draft_backend_ == backend_ && w_.output && w_.output->buffer &&
                !ggml_backend_buft_is_meta(ggml_backend_buffer_get_type(w_.output->buffer))) {
                // A/B measured on R9700: raw lm_head logits beat scaled+softcapped
                // logits for the DFlash2 selector (51.4% / 170.8 tok/s vs 28.9% / 99.3 tok/s).
                // Opt into scaled+softcapped selector logits with LUCE_MUSE_SELECTOR_SCALED_LOGITS=1.
                static const bool scaled_sel = std::getenv("LUCE_MUSE_SELECTOR_SCALED_LOGITS") != nullptr;
                const float sel_scale = scaled_sel ? w_.logit_scale : 1.0f;
                const float sel_cap   = scaled_sel ? w_.softcap : 0.0f;
                static const bool muse_smq_sel = []() {
                    const char * e = std::getenv("LUCE_MUSE_SMQ_Q4K");
                    return !(e && e[0] == '0' && e[1] == '\0');
                }();
                if (muse_smq_sel) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
                if (tree_enabled) {
                    static const bool suffix_tree_enabled = []() {
                        const char * e = std::getenv("LUCE_MUSE_SUFFIX_TREE");
                        return !(e && e[0] == '0' && e[1] == '\0');
                    }();
                    std::vector<int32_t> suffix_chain;
                    int suffix_ml = 0;
                    if (suffix_tree_enabled && live_kv_valid_ && (int)live_kv_tokens_.size() >= 4) {
                        suffix_index_.sync(live_kv_tokens_);
                        suffix_ml = suffix_index_.lookup(live_kv_tokens_, last_tok, q_len - 1, suffix_chain);
                    }
                    const int eff_budget = std::min(tree_budget_env, 31);
                    used_tree = dflash2_build_tree_device(
                        dflash2_selector_cache_, dw_, draft_backend_, w_.output,
                        draft_kv_.hidden_states, q_len, last_tok,
                        eff_budget, tree_chain_seed, tree_score_temp, draft_tree,
                        nullptr, sel_scale, sel_cap,
                        suffix_ml > 0 ? &suffix_chain : nullptr, suffix_ml);
                    used_selector = used_tree;
                    if (used_tree) used_tree_any = true;
                }
                if (!used_tree) {
                    used_selector = dflash2_select_chain_device(
                        dflash2_selector_cache_, dw_, draft_backend_, w_.output,
                        draft_kv_.hidden_states, q_len, last_tok, draft_tok,
                        nullptr, sel_scale, sel_cap);
                }
                if (muse_smq_sel) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
            }
            if (!used_selector) {
                if (!local_hidden_ready && draft_hidden_t) {
                    local_hidden.resize((size_t)hidden * q_len);
                    ggml_backend_tensor_get(draft_hidden_t, local_hidden.data(), 0,
                                            sizeof(float) * local_hidden.size());
                    local_hidden_ready = true;
                }
                used_selector = dflash2_select_chain(dw_, draft_backend_, *target,
                                                     local_hidden.data(), q_len,
                                                     last_tok, draft_tok);
            }
            if (!used_selector) {
                std::fprintf(stderr, "[muse-glimmer-spec] selector failed; AR projection fallback\n");
            }
        }
        if (!used_selector) {
            if (!local_hidden_ready && draft_hidden_t) {
                local_hidden.resize((size_t)hidden * q_len);
                ggml_backend_tensor_get(draft_hidden_t, local_hidden.data(), 0,
                                        sizeof(float) * local_hidden.size());
                local_hidden_ready = true;
            }
            if (!target->project_hidden_to_tokens(local_hidden.data(), q_len, draft_tok)) {
                std::fprintf(stderr, "[muse-glimmer-spec] projection failed\n");
                step_graph_destroy(draft_sg);
                return false;
            }
        }
        int verify_width = 0;
        if (used_tree) {
            verify_width = 1 + draft_tree.n_nodes;
            draft_tok.resize((size_t)verify_width);
            draft_tok[0] = last_tok;
            for (int ti = 0; ti < draft_tree.n_nodes; ++ti) {
                draft_tok[(size_t)(ti + 1)] = draft_tree.token_ids[(size_t)ti];
            }
        } else {
            draft_tok[0] = last_tok;
            verify_width = width_controller.next_width(q_len);
            const char * vw_env = std::getenv("LUCE_MUSE_VERIFY_WIDTH");
            const int vw_limit = vw_env ? std::atoi(vw_env) : q_len;
            if (vw_limit > 0) verify_width = std::min(verify_width, vw_limit);
            if ((int)draft_tok.size() > verify_width) {
                draft_tok.resize((size_t)verify_width);
            }
        }

        // 4. Verify (captures features at capture_base=committed).
        const bool sampled_mode = sampler_.needs_logit_processing();
        int verify_last_tok = -1;
        int accept_n = 1;
        int32_t sampled_next_seed = -1;
        int32_t tree_next_tok = -1;
        auto t_verify0 = std::chrono::steady_clock::now();
        if (used_tree && sampled_mode) {
            if (!do_verify_tree_device_logits(draft_tok, draft_tree, committed)) {
                std::fprintf(stderr, "[muse-glimmer-spec] sampled tree verify failed\n");
                step_graph_destroy(draft_sg);
                return false;
            }
            if (spec_debug) {
                t_verify_sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_verify0).count();
            }
            std::vector<int32_t> verify_history = out_tokens;
            verify_history.push_back(last_tok);
            std::vector<float> verify_row_buf;
            int cur_node = 0;
            tree_accepted.push_back(0);
            int32_t stok = sample_verify_row(cur_node, sampler_, verify_history,
                                             sampler_rng_, verify_row_buf);
            if (stok < 0) {
                step_graph_destroy(draft_sg);
                return false;
            }
            while (true) {
                auto it = draft_tree.child_maps[(size_t)cur_node].find(stok);
                if (it == draft_tree.child_maps[(size_t)cur_node].end()) break;
                cur_node = it->second;
                tree_accepted.push_back(cur_node);
                verify_history.push_back(stok);
                stok = sample_verify_row(cur_node, sampler_, verify_history,
                                         sampler_rng_, verify_row_buf);
                if (stok < 0) break;
            }
            accept_n = (int)tree_accepted.size();
            sampled_next_seed = stok;
        } else if (used_tree) {
            if (!do_verify_tree_argmax(draft_tok, draft_tree, committed, target_tok)) {
                std::fprintf(stderr, "[muse-glimmer-spec] tree verify failed\n");
                step_graph_destroy(draft_sg);
                return false;
            }
            if (spec_debug) {
                t_verify_sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_verify0).count();
            }
            tree_accepted = follow_verified_tree(draft_tree, target_tok.data(), tree_next_tok);
            accept_n = (int)tree_accepted.size();
        } else if (sampled_mode) {
            if (!do_verify_device_logits(draft_tok, committed)) {
                std::fprintf(stderr, "[muse-glimmer-spec] sampled verify failed\n");
                step_graph_destroy(draft_sg);
                return false;
            }
            if (spec_debug) {
                t_verify_sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_verify0).count();
            }
            std::vector<int32_t> verify_history = out_tokens;
            std::vector<float> verify_row_buf;
            auto walk = sampled_verify_walk_draws(
                [&](int row, const SamplerCfg & cfg,
                    const std::vector<int32_t> & hist,
                    std::mt19937_64 & rng) -> int32_t {
                    return sample_verify_row(row, cfg, hist, rng, verify_row_buf);
                },
                verify_width, draft_tok.data(), sampler_, verify_history, sampler_rng_,
                [](int32_t, int) { return false; });
            if (walk.accepted == 0) {
                std::fprintf(stderr, "[muse-glimmer-spec] sampled verify row read failed\n");
                step_graph_destroy(draft_sg);
                return false;
            }
            accept_n = walk.accepted;
            sampled_next_seed = walk.bonus;
            if (sampled_next_seed < 0) {
                sampled_next_seed = sample_verify_row(verify_width - 1, sampler_,
                                                      verify_history, sampler_rng_,
                                                      verify_row_buf);
                if (sampled_next_seed < 0) {
                    std::fprintf(stderr, "[muse-glimmer-spec] sampled bonus read failed\n");
                    step_graph_destroy(draft_sg);
                    return false;
                }
            }
        } else {
            if (!target->verify_batch(draft_tok, committed, verify_last_tok, &target_tok)) {
                std::fprintf(stderr, "[muse-glimmer-spec] verify failed\n");
                step_graph_destroy(draft_sg);
                return false;
            }
            if (std::getenv("LUCE_MUSE_SPEC_DEBUG") && n_draft_steps < 3) {
                std::fprintf(stderr, "[muse-spec-debug] step=%d ctx=%d mirror=%d selector=%d seed=%d\n  draft:",
                             n_draft_steps, draft_ctx, (int)use_mirror_view, (int)used_selector, last_tok);
                for (int i = 0; i < std::min(verify_width, 16); ++i) std::fprintf(stderr, " %d", draft_tok[i]);
                std::fprintf(stderr, "\n  target:");
                for (int i = 0; i < std::min(verify_width, 16); ++i) std::fprintf(stderr, " %d", target_tok[i]);
                std::fprintf(stderr, "\n");
            }
            if (spec_debug) {
                t_verify_sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_verify0).count();
            }
            // 5. Longest matching prefix
            for (int i = 0; i < verify_width - 1; i++) {
                if (draft_tok[i + 1] == target_tok[i]) accept_n++;
                else break;
            }
        }
        width_controller.observe(accept_n, verify_width);
        n_offered_sum += verify_width;
        // The target verify already produced the token after the accepted
        // prefix (target_tok[accept_n-1]). Keep it as the next seed instead of
        // running a separate one-token bonus forward; the next verify batch
        // writes it into KV/features (matches llama.cpp DFlash drafting).
        int commit_n = std::min(accept_n, need_commit_budget);
        if (spec_debug) {
            std::fprintf(stderr, "[muse-spec-step] step=%d ctx=%d accept=%d commit=%d\n",
                         n_draft_steps, draft_ctx, accept_n, commit_n);
        }

        // 6. KV truncation to accepted positions.
        cache_.cur_pos = committed + accept_n;

        // 8. Emit committed tokens
        bool hit_eos = false;
        int emitted = 0;
        for (int i = 0; i < commit_n; i++) {
            const int32_t candidate = used_tree
                ? (tree_accepted[(size_t)i] == 0 ? last_tok : draft_tree.token_ids[(size_t)(tree_accepted[(size_t)i] - 1)])
                : draft_tok[(size_t)i];
            const int32_t tok = budget.apply(candidate).token;
            out_tokens.push_back(tok);
            if (live_kv_valid_) live_kv_tokens_.push_back(tok);
            io.emit(tok);
            emitted++;
            if (!in_tool_call && is_tool_opener_at_end(out_tokens)) {
                in_tool_call = true;
                budget.disarm();
                std::fprintf(stderr, "[muse-glimmer] tool call started; budget loop guard disarmed\n");
            }
            if (repeat_guard > 0 && !in_tool_call) {
                if (tok == repeat_tok) repeat_run++;
                else { repeat_tok = tok; repeat_run = 1; }
                if (repeat_run >= repeat_guard) {
                    if (!budget.settled()) {
                        std::fprintf(stderr, "[degenerate-decode] token %d repeated %d times - closing thinking\n",
                                     tok, repeat_run);
                        budget.request_loop_close();
                        break;
                    }
                    std::fprintf(stderr, "[degenerate-decode] token %d repeated %d times - breaking Muse spec loop at committed=%d\n",
                                 tok, repeat_run, committed + emitted - 1);
                    degenerate_stop = true;
                    break;
                }
            }
            if (io.is_cancelled()) break;
            if (tok == w_.eos_id || tok == w_.eot_id) { hit_eos = true; break; }
        }
        if (used_tree && emitted > 1) {
            int src_off[32], dst_off[32], n_moves = 0;
            for (int k = 1; k < emitted; ++k) {
                if (tree_accepted[(size_t)k] != k && n_moves < 32) {
                    src_off[n_moves] = tree_accepted[(size_t)k];
                    dst_off[n_moves] = k;
                    ++n_moves;
                }
            }
            if (n_moves > 0) {
                for (size_t si = 0; si < shards_.size(); ++si) {
                    const ShardState & sh = *shards_[si];
                    const bool is_last = (si + 1 == shards_.size());
                    const int sh_layers = sh.layer_end - sh.layer_begin;
                    std::vector<void *> kv_ptrs;
                    std::vector<size_t> kv_rbs;
                    std::vector<int> kv_caps;
                    kv_ptrs.reserve((size_t)sh_layers * 2);
                    kv_rbs.reserve((size_t)sh_layers * 2);
                    kv_caps.reserve((size_t)sh_layers * 2);
                    for (int il = sh.layer_begin; il < sh.layer_end; ++il) {
                        const bool is_swa = (il < (int)w_.layers.size()) ? w_.layers[il].is_swa : (il % 4 != 3);
                        const int cap = is_swa ? cache_.swa_cap : 0;
                        kv_ptrs.push_back(cache_.k[il]->data);
                        kv_rbs.push_back(cache_.k[il]->nb[1]);
                        kv_caps.push_back(cap);
                        kv_ptrs.push_back(cache_.v[il]->data);
                        kv_rbs.push_back(cache_.v[il]->nb[1]);
                        kv_caps.push_back(cap);
                    }
                    void * fp = (is_last && cache_.target_feat) ? cache_.target_feat->data : nullptr;
                    const size_t frb = (is_last && cache_.target_feat) ? cache_.target_feat->nb[1] : 0;
                    const int fcap = is_last ? cache_.target_feat_cap : 0;
                    void * stream = ggml_backend_cuda_enter_stream(sh.backend);
                    if (!muse_compact_kv_and_feat_cuda(kv_ptrs, kv_rbs, kv_caps, fp, frb, fcap,
                                                       committed, src_off, dst_off, n_moves, stream)) {
                        std::fprintf(stderr, "[muse-glimmer-spec] GPU KV compaction failed (shard=%zu)\n", si);
                        step_graph_destroy(draft_sg);
                        return false;
                    }
                }
            }
        }
        // 7. Sync captured features into the mirror (after tree compaction).
        if (feature_mirror_.target_feat && cache_.target_feat && feature_mirror_owning_) {
            draft_feature_mirror_sync_range(cache_.target_feat, cache_.target_feat_cap,
                                            feature_mirror_, committed, emitted);
        }
        committed   += emitted;
        cache_.cur_pos = committed;
        if (emitted > 0) {
            last_tok = sampled_mode ? sampled_next_seed
                     : (used_tree ? target_tok[(size_t)tree_accepted[(size_t)(emitted - 1)]]
                                  : target_tok[(size_t)(emitted - 1)]);
        }
        n_generated += emitted;
        n_accept_sum += std::min(accept_n, emitted);
        n_draft_steps++;
        cache_.last_tok = last_tok;
        if (io.is_cancelled()) break;
        if (hit_eos) break;
        if (degenerate_stop) break;
    }

    step_graph_destroy(draft_sg);

    auto t_dec1 = std::chrono::steady_clock::now();
    const double decode_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
    const int total_draft_pos = std::max(1, n_offered_sum);
    const double accept_pct = 100.0 * (double)n_accept_sum / (double)total_draft_pos;
    if (spec_debug) {
        std::fprintf(stderr, "[muse-spec-timing] steps=%d draft=%.2fms verify=%.2fms per_step\n",
                     std::max(1, t_draft_n),
                     1000.0 * t_draft_sum / std::max(1, t_draft_n),
                     1000.0 * t_verify_sum / std::max(1, t_draft_n));
    }
    std::fprintf(stderr, "[muse-glimmer-spec] tokens=%d time=%.3f s "
                 "speed=%.2f tok/s steps=%d accepted=%d/%d (%.1f%%) avg_commit=%.2f tree=%d\n",
                 n_generated, decode_s,
                 n_generated > 0 ? n_generated / decode_s : 0.0,
                 n_draft_steps, n_accept_sum, total_draft_pos, accept_pct,
                 n_draft_steps > 0 ? (double)n_generated / (double)n_draft_steps : 0.0,
                 used_tree_any ? 1 : 0);
    if (accept_rate_out) {
        *accept_rate_out = (float)(n_accept_sum / (double)total_draft_pos);
    }

    io.emit(-1);
    return true;
}

// ── Generate ───────────────────────────────────────────────────────────

GenerateResult MuseGlimmerBackend::generate_impl(const GenerateRequest & req,
                                                  const DaemonIO & io) {
    GenerateResult result;
    if (parked_) { result.fail(GenerateErrorCode::ModelParked); return result; }

    DaemonIO out_io = io.with_token_callback(req.on_token);
    sampler_ = req.sampler;
    if (req.do_sample) {
        sampler_rng_.seed(request_rng_seed(sampler_));
    }

    snapshot_flush_deferred();
    live_kv_tokens_.clear();
    live_kv_valid_ = false;
    cache_.cur_pos = 0;

    MuseGlimmerImageRows image_rows;
    const MuseGlimmerImageRows * images = nullptr;
    const MuseGlimmerImagePrompt * image_prompt = nullptr;
    std::vector<int32_t> image_key;
    if (req.images) {
        image_prompt = dynamic_cast<const MuseGlimmerImagePrompt *>(req.images.get());
        if (!image_prompt || !image_prompt->matches(req.prompt)) {
            result.fail(GenerateErrorCode::BackendSpecific,
                        "image payload does not match prompt tokens");
            return result;
        }
        image_key = image_prompt->cache_key(req.prompt);
        if (image_key.empty()) {
            result.fail(GenerateErrorCode::BackendSpecific,
                        "image payload cache key is empty");
            return result;
        }
        std::string image_error;
        if (!encode_images(*image_prompt, image_rows, image_error, 0)) {
            result.fail(GenerateErrorCode::BackendSpecific, image_error);
            return result;
        }
        images = &image_rows;
    }

    const int snap_slot = (image_prompt && image_prompt->splits_image(req.snap_pos)) ? -1 : req.snap_slot;
    const auto t_prefill0 = std::chrono::steady_clock::now();
    const int committed = do_prefill(req.prompt, out_io, 0,
                                     snap_slot,
                                     snap_slot >= 0 ? req.snap_pos : -1,
                                     images,
                                     image_prompt ? &image_key : nullptr);
    result.prefill_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_prefill0).count();
    if (committed < 0) {
        result.fail(GenerateErrorCode::PrefillFailed);
        return result;
    }
    if (out_io.is_cancelled()) {
        result.succeed();
        return result;
    }

    BudgetHook budget_hook = req.budget_hook;
    ThinkingBudget budget(budget_hook, req.n_gen);
    // Full feature mirror resync after prefill so the draft sees correct
    // features for the whole prompt context (gemma4 pattern).
    if (feature_mirror_.target_feat && cache_.target_feat && !draft_parked_ && committed > 0) {
        if (feature_mirror_owning_)
        draft_feature_mirror_sync_tail(cache_.target_feat, cache_.target_feat_cap,
                                       feature_mirror_, committed);
    }
    if (req.n_gen > 0) {
        const auto t_decode0 = std::chrono::steady_clock::now();
        const bool sampled_verify = sampled_verify_switch(/*default_on=*/true);
        const bool can_spec = !req.force_ar_decode
            && dflash_target_
            && !draft_parked_
            && feature_mirror_.target_feat
            && chain_sampler_spec_capable(sampler_, sampled_verify);

        if (can_spec) {
            result.spec_decode_ran = true;
            // The first generated token is sampled from prefill's final
            // logits; it is the seed the drafter conditions on and the first
            // token verification checks (never the last prompt token).
            int32_t last_tok = req.prompt.back();
            if (!last_logits_.empty()) {
                const int vocab = w_.n_vocab;
                if (sampler_.needs_logit_processing()) {
                    std::vector<int32_t> none;
                    last_tok = sample_logits(last_logits_.data(), vocab, sampler_,
                                             none, sampler_rng_);
                } else {
                    float best = last_logits_[0];
                    last_tok = 0;
                    for (int j = 1; j < vocab; ++j) {
                        if (last_logits_[(size_t)j] > best) {
                            best = last_logits_[(size_t)j];
                            last_tok = j;
                        }
                    }
                }
            }
            const bool ok = do_spec_decode(committed, last_tok, result.tokens,
                                           out_io, budget, &result.accept_rate);
            result.budget_forced_close = budget.forced_close();
            if (!ok) {
                result.fail(GenerateErrorCode::BackendSpecific, "spec_decode");
                return result;
            }
        } else {
            // last_logits_ already holds the logits after the last prompt
            // token (computed during prefill); decode steps write each new
            // token at the current committed position.
            const bool ok = do_decode(committed, result.tokens, out_io, budget,
                                      result.budget_forced_close);
            if (!ok) {
                result.fail(GenerateErrorCode::DecodeFailed);
                return result;
            }
        }
        result.decode_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_decode0).count();
    }

    out_io.emit(-1);
    result.succeed();
    return result;
}

// ── Restore + generate ─────────────────────────────────────────────────

GenerateResult MuseGlimmerBackend::restore_and_generate_impl(
        int slot, const GenerateRequest & req, const DaemonIO & io) {
    GenerateResult result;
    if (parked_) {
        result.fail(GenerateErrorCode::ModelParked, "muse-glimmer target is parked");
        return result;
    }
    DaemonIO out_io = io.with_token_callback(req.on_token);
    if (slot < 0 || slot >= PREFIX_SLOTS || !snapshot_used(slot)) {
        result.fail(GenerateErrorCode::InvalidSnapshotSlot);
        out_io.emit(-1);
        return result;
    }

    int prefix_len = 0;
    const bool live_hit = (slot == live_slot_);
    if (live_hit) {
        if (cache_.cur_pos > (int)req.prompt.size()) {
            std::fprintf(stderr,
                "[pc] muse-glimmer live snapshot longer than prompt (%d > %zu); fresh prefill\n",
                cache_.cur_pos, req.prompt.size());
            return generate_impl(req, io);
        }
        live_slot_ = -1;
        prefix_len = cache_.cur_pos;
    } else {
        snapshot_flush_deferred();
        const auto & snap = snapshots_[slot];
        if (snap.cur_pos > (int)req.prompt.size()) {
            std::fprintf(stderr,
                "[pc] muse-glimmer snapshot longer than prompt (%d > %zu); fresh prefill\n",
                snap.cur_pos, req.prompt.size());
            return generate_impl(req, io);
        }
        for (size_t si = 0; si < shards_.size(); ++si) {
            const ShardState & sh = *shards_[si];
            const bool is_last = (si + 1 == shards_.size());
            auto xfer = pinned_xfer_.scope(sh.backend);
            for (int il = sh.layer_begin; il < sh.layer_end; ++il) {
                if (!snap.k_snap[il] || !snap.v_snap[il]) continue;
                const int rows = (int)snap.k_snap[il]->ne[1];
                const size_t bytes = (size_t)rows * cache_.k[il]->nb[1];
                xfer.h2d(cache_.k[il], 0, snap.k_snap[il]->data, bytes);
                xfer.h2d(cache_.v[il], 0, snap.v_snap[il]->data, bytes);
            }
            if (is_last && snap.feat_snap && cache_.target_feat && snap.feat_rows > 0) {
                const int feat_cap = cache_.target_feat_cap;
                const size_t row_bytes = cache_.target_feat->nb[1];
                const int start_pos = snap.cur_pos - snap.feat_rows;
                int done = 0;
                while (done < snap.feat_rows) {
                    const int ring_slot = (start_pos + done) % feat_cap;
                    const int seg = std::min(snap.feat_rows - done, feat_cap - ring_slot);
                    xfer.h2d(cache_.target_feat,
                             (size_t)ring_slot * row_bytes,
                             (const uint8_t *)snap.feat_snap->data + (size_t)done * row_bytes,
                             (size_t)seg * row_bytes);
                    done += seg;
                }
            }
            xfer.finish();
        }
        draft_kv_reset(draft_kv_);
        cache_.cur_pos = snap.cur_pos;
        cache_.last_tok = snap.last_tok;
        live_kv_tokens_ = snap.tokens;
        live_kv_valid_ = ((int)live_kv_tokens_.size() == snap.cur_pos);
        if (!snap.last_logits.empty()) last_logits_ = snap.last_logits;
        prefix_len = snap.cur_pos;
    }
    result.restored_prefix_tokens = prefix_len;

    MuseGlimmerImageRows image_rows;
    const MuseGlimmerImageRows * images = nullptr;
    const MuseGlimmerImagePrompt * image_prompt = nullptr;
    std::vector<int32_t> image_key;
    if (req.images) {
        image_prompt = dynamic_cast<const MuseGlimmerImagePrompt *>(req.images.get());
        if (!image_prompt || !image_prompt->matches(req.prompt)) {
            result.fail(GenerateErrorCode::BackendSpecific,
                        "image payload does not match prompt tokens");
            return result;
        }
        image_key = image_prompt->cache_key(req.prompt);
        if (image_key.empty()) {
            result.fail(GenerateErrorCode::BackendSpecific,
                        "image payload cache key is empty");
            return result;
        }
        if (image_prompt->splits_image(prefix_len) ||
            (prefix_len == (int)req.prompt.size() && prefix_len > 0 &&
             image_prompt->has_image_from(prefix_len - 1))) {
            return generate_impl(req, io);
        }
    }

    const int snap_slot = (image_prompt && image_prompt->splits_image(req.snap_pos)) ? -1 : req.snap_slot;
    if (snap_slot >= 0 && req.snap_pos == prefix_len) {
        if (snapshot_save(snap_slot)) {
            std::fprintf(stderr, "[muse-glimmer] inline-snap slot=%d cur_pos=%d\n",
                         snap_slot, req.snap_pos);
        }
    }

    sampler_ = req.sampler;
    if (req.do_sample) {
        sampler_rng_.seed(request_rng_seed(sampler_));
    }

    if (image_prompt && image_prompt->has_image_from(prefix_len)) {
        std::string image_error;
        if (!encode_images(*image_prompt, image_rows, image_error, prefix_len)) {
            result.fail(GenerateErrorCode::BackendSpecific, image_error);
            return result;
        }
        images = &image_rows;
    }

    if (prefix_len < (int)req.prompt.size()) {
        std::vector<int32_t> remaining(req.prompt.begin() + prefix_len,
                                        req.prompt.end());
        const auto t_prefill0 = std::chrono::steady_clock::now();
        const int committed = do_prefill(remaining, out_io, prefix_len,
                                         snap_slot,
                                         snap_slot >= 0 ? req.snap_pos : -1,
                                         images,
                                         image_prompt ? &image_key : nullptr);
        result.prefill_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_prefill0).count();
        if (committed < 0) {
            result.fail(GenerateErrorCode::BackendSpecific, "prefill after restore");
            return result;
        }
    }
    if (out_io.is_cancelled()) {
        result.succeed();
        return result;
    }

    const int total_committed = (int)req.prompt.size();
    cache_.cur_pos = total_committed;
    // An exact-prefix restore has no remaining prompt forward, so recover the
    // last prompt token's logits with one forward at its position.
    if (prefix_len == total_committed && total_committed > 0) {
        cache_.cur_pos = total_committed - 1;
        std::vector<float> embed_buf;
        if (!embed_one(req.prompt.back(), embed_buf)) {
            result.fail(GenerateErrorCode::DecodeFailed);
            return result;
        }
        std::vector<float> logits;
        if (!do_step(embed_buf.data(), 1, total_committed - 1, logits)) {
            result.fail(GenerateErrorCode::DecodeFailed);
            return result;
        }
        last_logits_ = std::move(logits);
        cache_.cur_pos = total_committed;
    }
    if (feature_mirror_owning_ && feature_mirror_.target_feat && cache_.target_feat && !draft_parked_ && total_committed > 0) {
        draft_feature_mirror_sync_tail(cache_.target_feat, cache_.target_feat_cap,
                                       feature_mirror_, total_committed);
    }

    BudgetHook budget_hook = req.budget_hook;
    ThinkingBudget budget(budget_hook, req.n_gen);
    if (req.n_gen > 0) {
        const auto t_decode0 = std::chrono::steady_clock::now();
        const bool sampled_verify = sampled_verify_switch(/*default_on=*/true);
        const bool can_spec = !req.force_ar_decode
            && dflash_target_
            && !draft_parked_
            && feature_mirror_.target_feat
            && chain_sampler_spec_capable(sampler_, sampled_verify);
        if (can_spec) {
            result.spec_decode_ran = true;
            int32_t last_tok = req.prompt.back();
            if (!last_logits_.empty()) {
                if (sampler_.needs_logit_processing()) {
                    last_tok = sample_logits(last_logits_.data(), w_.n_vocab,
                                             sampler_, {}, sampler_rng_);
                } else {
                    const int vocab = w_.n_vocab;
                    float best = last_logits_[0];
                    last_tok = 0;
                    for (int j = 1; j < vocab; ++j) {
                        if (last_logits_[(size_t)j] > best) {
                            best = last_logits_[(size_t)j];
                            last_tok = j;
                        }
                    }
                }
            }
            const bool ok = do_spec_decode(total_committed, last_tok, result.tokens,
                                           out_io, budget, &result.accept_rate);
            result.budget_forced_close = budget.forced_close();
            if (!ok) {
                result.fail(GenerateErrorCode::BackendSpecific, "spec_decode");
                return result;
            }
        } else {
            const bool ok = do_decode(total_committed, result.tokens, out_io, budget,
                                      result.budget_forced_close);
            if (!ok) {
                result.fail(GenerateErrorCode::DecodeFailed);
                return result;
            }
        }        result.decode_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_decode0).count();
    }

    out_io.emit(-1);
    result.succeed();
    return result;
}

// ── Snapshots ──────────────────────────────────────────────────────────

bool MuseGlimmerBackend::snapshot_save(int slot) {
    if (parked_) return false;
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    if (live_slot_ == slot) live_slot_ = -1;
    else if (live_slot_ >= 0) snapshot_flush_deferred();

    const int snap_pos = cache_.cur_pos;
    if (snap_pos <= 0 || snap_pos > cache_.max_ctx) return false;

    const MuseGlimmerSnapshot * anc = nullptr;
    if (live_kv_valid_ && (int)live_kv_tokens_.size() >= snap_pos) {
        for (int a = 0; a < PREFIX_SLOTS; ++a) {
            if (a == slot) continue;
            const auto & cand = snapshots_[a];
            if (!cand.ctx || !cand.buf || cand.cur_pos <= 0 || cand.cur_pos > snap_pos) continue;
            if ((int)cand.tokens.size() != cand.cur_pos) continue;
            if (!std::equal(cand.tokens.begin(), cand.tokens.end(), live_kv_tokens_.begin())) continue;
            if (!anc || cand.cur_pos > anc->cur_pos) anc = &cand;
        }
    }

    snapshot_free(slot);

    auto & snap = snapshots_[slot];
    const int n_layer = cache_.n_layer;
    const int D = w_.head_dim;
    const int Hk = w_.n_head_kv;

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (size_t)(n_layer * 2 + 10) + 4096;
    ip.no_alloc = true;
    snap.ctx = ggml_init(ip);
    if (!snap.ctx) return false;

    const int swa_cap = cache_.swa_cap > 0 ? cache_.swa_cap : cache_.max_ctx;
    snap.swa_rows = std::min(snap_pos, swa_cap);
    snap.feat_rows = cache_.target_feat ? std::min(snap_pos, cache_.target_feat_cap) : 0;
    snap.k_snap.resize(n_layer);
    snap.v_snap.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = (il < (int)w_.layers.size()) ? w_.layers[il].is_swa : (il % 4 != 3);
        const int rows = is_swa ? snap.swa_rows : snap_pos;
        snap.k_snap[il] = ggml_new_tensor_2d(snap.ctx, cache_.k[il]->type, D * Hk, rows);
        snap.v_snap[il] = ggml_new_tensor_2d(snap.ctx, cache_.v[il]->type, D * Hk, rows);
        char name[64];
        std::snprintf(name, sizeof(name), "snap_muse_k_%d", il);
        ggml_set_name(snap.k_snap[il], name);
        std::snprintf(name, sizeof(name), "snap_muse_v_%d", il);
        ggml_set_name(snap.v_snap[il], name);
    }
    if (cache_.target_feat && snap.feat_rows > 0) {
        snap.feat_snap = ggml_new_tensor_2d(snap.ctx, cache_.target_feat->type,
                                            cache_.target_feat->ne[0], snap.feat_rows);
        ggml_set_name(snap.feat_snap, "snap_muse_feat");
    }
    snap.buf = ggml_backend_alloc_ctx_tensors(snap.ctx, snap_backend_ ? snap_backend_ : backend_);
    if (!snap.buf) {
        ggml_free(snap.ctx);
        snap.ctx = nullptr;
        snap.k_snap.clear();
        snap.v_snap.clear();
        snap.feat_snap = nullptr;
        return false;
    }

    for (size_t si = 0; si < shards_.size(); ++si) {
        const ShardState & sh = *shards_[si];
        const bool is_last = (si + 1 == shards_.size());
        auto xfer = pinned_xfer_.scope(sh.backend);
        for (int il = sh.layer_begin; il < sh.layer_end; ++il) {
            const bool is_swa = (il < (int)w_.layers.size()) ? w_.layers[il].is_swa : (il % 4 != 3);
            const int rows = (int)snap.k_snap[il]->ne[1];
            const size_t row_bytes = cache_.k[il]->nb[1];
            int anc_rows = 0;
            if (!is_swa && anc && il < (int)anc->k_snap.size() &&
                anc->k_snap[il] && anc->v_snap[il] &&
                anc->k_snap[il]->type == cache_.k[il]->type &&
                anc->cur_pos > 0 && anc->cur_pos <= rows) {
                anc_rows = anc->cur_pos;
                const size_t anc_bytes = (size_t)anc_rows * row_bytes;
                std::memcpy(snap.k_snap[il]->data, anc->k_snap[il]->data, anc_bytes);
                std::memcpy(snap.v_snap[il]->data, anc->v_snap[il]->data, anc_bytes);
            }
            const int delta_rows = rows - anc_rows;
            if (delta_rows > 0) {
                const size_t off = (size_t)anc_rows * row_bytes;
                const size_t delta_bytes = (size_t)delta_rows * row_bytes;
                xfer.d2h(cache_.k[il], off, (uint8_t *)snap.k_snap[il]->data + off, delta_bytes);
                xfer.d2h(cache_.v[il], off, (uint8_t *)snap.v_snap[il]->data + off, delta_bytes);
            }
        }
        if (is_last && snap.feat_snap && cache_.target_feat && snap.feat_rows > 0) {
            const int feat_cap = cache_.target_feat_cap;
            const size_t row_bytes = cache_.target_feat->nb[1];
            const int start_pos = snap_pos - snap.feat_rows;
            int done = 0;
            while (done < snap.feat_rows) {
                const int ring_slot = (start_pos + done) % feat_cap;
                const int seg = std::min(snap.feat_rows - done, feat_cap - ring_slot);
                xfer.d2h(cache_.target_feat,
                         (size_t)ring_slot * row_bytes,
                         (uint8_t *)snap.feat_snap->data + (size_t)done * row_bytes,
                         (size_t)seg * row_bytes);
                done += seg;
            }
        }
        xfer.finish();
    }
    snap.cur_pos = snap_pos;
    if (live_kv_valid_ && (int)live_kv_tokens_.size() >= snap_pos) {
        snap.tokens.assign(live_kv_tokens_.begin(), live_kv_tokens_.begin() + snap_pos);
    }
    if (snap_pos == cache_.cur_pos) {
        snap.last_logits = last_logits_;
    }
    snap.last_tok = cache_.last_tok;
    return true;
}

bool MuseGlimmerBackend::snapshot_save_deferred(int slot) {
    if (parked_ || slot < 0 || slot >= PREFIX_SLOTS) return false;
    if (cache_.cur_pos <= 0 || cache_.cur_pos > cache_.max_ctx) return false;
    if (live_slot_ >= 0 && live_slot_ != slot) snapshot_flush_deferred();
    snapshot_free(slot);
    live_slot_ = slot;
    return true;
}

void MuseGlimmerBackend::snapshot_flush_deferred() {
    const int slot = live_slot_;
    live_slot_ = -1;
    if (slot >= 0) snapshot_save(slot);
}

size_t MuseGlimmerBackend::snapshot_bytes_estimate(int tokens) const {
    const int64_t clamped = std::max<int64_t>(0, std::min<int64_t>(tokens, cache_.max_ctx));
    const int64_t swa_rows = std::min<int64_t>(clamped, cache_.swa_cap > 0 ? cache_.swa_cap : cache_.max_ctx);
    size_t total = 0;
    for (int il = 0; il < cache_.n_layer; ++il) {
        const bool is_swa = (il < (int)w_.layers.size()) ? w_.layers[il].is_swa : (il % 4 != 3);
        const ggml_type t = (!cache_.k.empty() && cache_.k[il]) ? cache_.k[il]->type : w_.compute_type;
        const size_t row_bytes = ggml_row_size(t, (int64_t)w_.head_dim * w_.n_head_kv);
        total += 2 * row_bytes * (size_t)(is_swa ? swa_rows : clamped);
    }
    if (cache_.target_feat && cache_.target_feat_cap > 0) {
        const int64_t feat_rows = std::min<int64_t>(clamped, cache_.target_feat_cap);
        total += (size_t)feat_rows * cache_.target_feat->nb[1];
    }
    return total;
}

void MuseGlimmerBackend::snapshot_free(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return;
    if (slot == live_slot_) live_slot_ = -1;
    free_muse_glimmer_snapshot(snapshots_[slot]);
}

bool MuseGlimmerBackend::snapshot_used(int slot) const {
    return slot >= 0 && slot < PREFIX_SLOTS &&
           (slot == live_slot_ || snapshots_[slot].ctx != nullptr);
}

int MuseGlimmerBackend::snapshot_cur_pos(int slot) const {
    if (slot < 0 || slot >= PREFIX_SLOTS) return -1;
    if (slot == live_slot_) return cache_.cur_pos;
    return snapshots_[slot].cur_pos;
}

ModelBackend::SnapshotRef MuseGlimmerBackend::snapshot_ref(int slot) const {
    ModelBackend::SnapshotRef ref;
    if (slot < 0 || slot >= PREFIX_SLOTS || slot == live_slot_ || !snapshots_[slot].ctx) return ref;
    ref.ctx = snapshots_[slot].ctx;
    ref.buf = snapshots_[slot].buf;
    ref.cur_pos = snapshots_[slot].cur_pos;
    return ref;
}

bool MuseGlimmerBackend::snapshot_adopt(int slot, ggml_context * ctx,
                                         ggml_backend_buffer_t buf, int cur_pos,
                                         int32_t last_tok) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    free_muse_glimmer_snapshot(snapshots_[slot]);
    auto & snap = snapshots_[slot];
    snap.ctx = ctx;
    snap.buf = buf;
    snap.cur_pos = cur_pos;
    const int n_layer = cache_.n_layer;
    snap.k_snap.resize(n_layer);
    snap.v_snap.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        snap.k_snap[il] = nullptr;
        snap.v_snap[il] = nullptr;
    }
    cache_.last_tok = last_tok;
    return true;
}

// ── Misc interface ─────────────────────────────────────────────────────

bool MuseGlimmerBackend::handle_compress(const std::string & line,
                                          const DaemonIO & io) {
    (void)line; (void)io;
    return false;  // PFlash not wired for Muse Glimmer
}

void MuseGlimmerBackend::shutdown() {
    clear_step_graphs();
    if (batch_engine_) {
        batch_engine_->release_draft_graphs();
        batch_engine_->release_target_graphs();
        batch_engine_->detach_offload_tensors();
        batch_engine_.reset();
    }
    paged_pool_.reset();
    free_paged_cache();
    vision_embed_lru_.clear();
    vision_embed_index_.clear();
    vision_.reset();
    if (vision_backend_owned_ && vision_backend_) {
        ggml_backend_free(vision_backend_);
    }
    vision_backend_ = nullptr;
    vision_backend_owned_ = false;
    free_decode_draft();
    for (int i = 0; i < PREFIX_SLOTS; ++i) snapshot_free(i);
    free_muse_glimmer_cache(cache_);
    free_muse_glimmer_model(w_);
    free_snapshot_backend(snap_backend_, backend_);
    snap_backend_ = nullptr;
    for (auto & sh : shards_) {
        if (sh && sh->backend) {
            ggml_backend_free(sh->backend);
            sh->backend = nullptr;
        }
    }
    shards_.clear();
    backend_ = nullptr;
}

}  // namespace luce::common
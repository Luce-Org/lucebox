// MuseGlimmerBackend implementation.
//
// Step forward builds a ggml graph per call covering all 52 layers.
// K/V cache is persistent. Hybrid SWA masks per layer. Post-norms,
// attention output gate, final logit scale + tanh softcap.
// Optional DFlash2 speculative decode (fork of the gemma4 loop).

#include "muse_glimmer_backend.h"
#include "common/snapshot_backend.h"
#include "muse_glimmer_dflash_target.h"
#include "common/adaptive_spec_width.h"
#include "common/dflash/dflash2_head.h"
#include "luce.h"
#include "common/sampler.h"
#include "common/io_utils.h"
#include "step_graph.h"

#include "ggml-cuda.h"
#include "ggml-alloc.h"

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
    return ggml_backend_cuda_is_rdna4(backend);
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

// ── Cache management ───────────────────────────────────────────────────

bool create_muse_glimmer_cache(ggml_backend_t backend, const MuseGlimmerWeights & w,
                               int max_ctx, MuseGlimmerCache & out) {
    const int n_layer = w.n_layer;
    const int D       = w.head_dim;
    const int Hk      = w.n_head_kv;

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (size_t)(n_layer * 2 + 4) + 4096;
    ip.no_alloc = true;
    out.ctx = ggml_init(ip);
    if (!out.ctx) return false;

    const ggml_type half_type = w.compute_type;

    out.k.resize(n_layer);
    out.v.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        // Position-major KV cache (like llama.cpp's merged-dim layout):
        // each position holds all KV heads contiguously: [D * Hk, max_ctx].
        out.k[il] = ggml_new_tensor_2d(out.ctx, half_type, D * Hk, max_ctx);
        out.v[il] = ggml_new_tensor_2d(out.ctx, half_type, D * Hk, max_ctx);
    }

    out.buf = ggml_backend_alloc_ctx_tensors(out.ctx, backend);
    if (!out.buf) {
        ggml_free(out.ctx);
        out.ctx = nullptr;
        return false;
    }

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
    if (c.buf) { ggml_backend_buffer_free(c.buf); c.buf = nullptr; }
    if (c.ctx) { ggml_free(c.ctx); c.ctx = nullptr; }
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
    cache.target_feat = ggml_new_tensor_2d(cache.feat_ctx, GGML_TYPE_F32, fc_in, cap);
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
    s.cur_pos = 0;
}

// ── Construction / destruction ─────────────────────────────────────────

MuseGlimmerBackend::MuseGlimmerBackend(MuseGlimmerBackendConfig cfg)
    : cfg_(std::move(cfg)) {}

MuseGlimmerBackend::~MuseGlimmerBackend() { shutdown(); }

// ── init ───────────────────────────────────────────────────────────────

bool MuseGlimmerBackend::init() {
    backend_ = ggml_backend_cuda_init(cfg_.device.gpu);
    if (!backend_) {
        std::fprintf(stderr, "[muse-glimmer] CUDA/HIP init failed for GPU %d\n",
                     cfg_.device.gpu);
        return false;
    }
    snap_backend_ = create_snapshot_backend(backend_);
    if (!snap_backend_) {
        std::fprintf(stderr, "[muse-glimmer] snapshot backend init failed\n");
        return false;
    }

    if (!load_muse_glimmer_model(cfg_.model_path, backend_, w_)) {
        std::fprintf(stderr, "[muse-glimmer] model load failed: %s\n",
                     luce_last_error());
        return false;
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
            if (std::getenv("LUCE_MUSE_Q8_KV")) {
                w_.compute_type = GGML_TYPE_Q8_0;
            } else {
                // Q8_0 KV is supported, but on RDNA4 it lowers DFlash draft
                // acceptance enough to lose decode speed (F16 ~114 tok/s vs
                // Q8 ~95 on the same prompt). Opt in with LUCE_MUSE_Q8_KV=1.
                w_.compute_type = GGML_TYPE_F16;
            }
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
    std::printf("[muse-glimmer] loaded %s (%d layers, hidden=%d, vocab=%d, swa=%d) compute=%s\n",
                cfg_.model_path.c_str(), w_.n_layer, w_.n_embd, w_.n_vocab,
                w_.swa_window, ggml_type_name(w_.compute_type));

    if (!create_muse_glimmer_cache(backend_, w_, cfg_.device.max_ctx, cache_)) {
        std::fprintf(stderr, "[muse-glimmer] cache creation failed\n");
        return false;
    }
    ggml_backend_synchronize(backend_);  // ensure async weight copies completed
    // Fusions: the RMS_NORM->MUL (and NORMAL norm+RoPE) chain stays fusible
    // on CUDA/HIP. LUCE_MUSE_NORM_FUSE overrides (0 restores the unfused path).
    norm_fuse_ = ggml_backend_is_cuda(backend_);
    if (const char * e = std::getenv("LUCE_MUSE_NORM_FUSE")) {
        norm_fuse_ = std::atoi(e) != 0;
    }
    // Maskless causal flash attention (RDNA WMMA 'CAUS' contract): two or more
    // query tokens (prefill chunks and DFlash verify) and an F16/Q8_0 KV cache.
    maskless_causal_ = ggml_backend_cuda_qsa_supported(backend_) &&
        (w_.head_dim == 128 || w_.head_dim == 256) &&
        (w_.compute_type == GGML_TYPE_F16 || w_.compute_type == GGML_TYPE_Q8_0) &&
        (w_.n_head % w_.n_head_kv == 0);
    if (const char * e = std::getenv("LUCE_MUSE_MASKLESS_CAUSAL")) {
        maskless_causal_ = std::atoi(e) != 0;
    }
    std::printf("[muse-glimmer] cache allocated (max_ctx=%d) norm_fuse=%d maskless_causal=%d\n",
                cfg_.device.max_ctx, (int)norm_fuse_, (int)maskless_causal_);

    if (cfg_.draft_path && !load_decode_draft()) {
        std::fprintf(stderr, "[muse-glimmer] draft unavailable; AR only\n");
    }

    std::fflush(stdout);
    return true;
}

void MuseGlimmerBackend::print_ready_banner() const {
    std::printf("[muse-glimmer-daemon] ready (layers=%d hidden=%d vocab=%d max_ctx=%d spec=%d)\n",
                w_.n_layer, w_.n_embd, w_.n_vocab, cfg_.device.max_ctx,
                dflash_target_ ? 1 : 0);
    std::fflush(stdout);
}

// ── Park / unpark ──────────────────────────────────────────────────────

bool MuseGlimmerBackend::park(ParkTarget target) {
    if (target == ParkTarget::TargetModel || target == ParkTarget::All) {
        if (!parked_) {
            if (w_.buf) {
                ggml_backend_buffer_free(w_.buf);
                w_.buf = nullptr;
            }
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
            if (!load_muse_glimmer_model(cfg_.model_path, backend_, w_new)) {
                std::fprintf(stderr, "[muse-glimmer] unpark reload failed\n");
                return false;
            }
            free_muse_glimmer_model(w_);
            w_ = std::move(w_new);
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

    const int draft_gpu = (cfg_.draft_gpu >= 0) ? cfg_.draft_gpu : cfg_.device.gpu;
    draft_backend_ = ggml_backend_cuda_init(draft_gpu);
    if (!draft_backend_) {
        std::fprintf(stderr, "[muse-glimmer] draft backend init failed (gpu=%d)\n",
                     draft_gpu);
        return false;
    }
    if (!load_draft_gguf(*cfg_.draft_path, draft_backend_, dw_, nullptr)) {
        std::fprintf(stderr, "[muse-glimmer] draft load failed: %s\n",
                     luce_last_error());
        ggml_backend_free(draft_backend_);
        draft_backend_ = nullptr;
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

    constexpr int TARGET_FEAT_CAP = 4096;
    const int feat_cap = std::min(cfg_.device.max_ctx, TARGET_FEAT_CAP);
    if (!create_muse_glimmer_target_feat(backend_, cache_, n_capture,
                                         w_.n_embd, feat_cap)) {
        std::fprintf(stderr, "[muse-glimmer] target_feat alloc failed\n");
        free_decode_draft();
        return false;
    }
    // DFlash2 draft block width. The GGUF's trained block is 16; the default keeps it.
    // LUCE_MUSE_BLOCK_SIZE overrides it (valid range 1..32).
    // Verify width is capped separately by LUCE_MUSE_VERIFY_WIDTH.
    {
        const int b = std::getenv("LUCE_MUSE_BLOCK_SIZE")
            ? std::atoi(std::getenv("LUCE_MUSE_BLOCK_SIZE")) : 16;
        if (b > 0 && b <= 32) dw_.block_size = b;
    }
    // Capture ids used by the target graph.
    if (dw_.capture_layer_ids.empty()) {
        cache_.capture_layer_ids = derive_capture_layer_ids(w_.n_layer, n_capture);
    } else {
        cache_.capture_layer_ids = dw_.capture_layer_ids;
    }

    const int mirror_cap = std::min(cfg_.draft_ctx_max, feat_cap);
    if (!draft_feature_mirror_init(feature_mirror_, draft_backend_,
                                   draft_gpu, cfg_.device.gpu, mirror_cap,
                                   n_capture, w_.n_embd)) {
        std::fprintf(stderr, "[muse-glimmer] feature mirror init failed\n");
        free_decode_draft();
        return false;
    }

    delete dflash_target_;
    dflash_target_ = new MuseGlimmerDFlashTarget(*this, backend_);
    draft_parked_ = false;
    std::printf("[muse-glimmer] spec-decode ready: capture_layers=%d mirror_cap=%d\n",
                n_capture, mirror_cap);
    return true;
}

void MuseGlimmerBackend::free_decode_draft() {
    draft_kv_free(draft_kv_);
    delete dflash_target_;
    dflash_target_ = nullptr;
    draft_feature_mirror_free(feature_mirror_);
    if (cache_.feat_buf) {
        ggml_backend_buffer_free(cache_.feat_buf); cache_.feat_buf = nullptr;
    }
    if (cache_.feat_ctx) { ggml_free(cache_.feat_ctx); cache_.feat_ctx = nullptr; }
    cache_.target_feat = nullptr;
    cache_.target_feat_cap = 0;
    if (dw_.ctx) free_draft_weights(dw_);
    if (draft_backend_) {
        ggml_backend_free(draft_backend_);
        draft_backend_ = nullptr;
    }
}

void MuseGlimmerBackend::free_drafter() { free_decode_draft(); }

// ── Step forward ───────────────────────────────────────────────────────

bool MuseGlimmerBackend::do_step(const float * embed, int n_tokens, int kv_start,
                                 std::vector<float> & out_logits,
                                 int capture_base,
                                 std::vector<float> * all_logits,
                                 std::vector<int32_t> * all_argmax) {
    const bool step_debug = std::getenv("LUCE_MUSE_STEP_DEBUG") != nullptr;
    auto t_step0 = std::chrono::steady_clock::now();
    const int hidden = w_.n_embd;
    const int H      = w_.n_head;
    const int Hk     = w_.n_head_kv;
    const int D      = w_.head_dim;
    const int vocab  = w_.n_vocab;
    const int kv_len = kv_start + n_tokens;
    const int win    = w_.swa_window;
    const bool maskless_causal = n_tokens >= 2 && maskless_causal_;
    const bool norm_unfused = !norm_fuse_;
    const bool use_weight_stacks = use_muse_weight_stack(backend_);
    bool used_full = false, used_swa = false;
    for (const auto & L : w_.layers) {
        if (L.is_swa) used_swa = true; else used_full = true;
    }

    // DFlash capture adds one copy (plus its views) per token per capture
    // layer; size the graph and tensor/metadata arena for the largest
    // prefill chunk instead of a fixed 8192-node cap.
    const size_t n_capture_active = (capture_base >= 0 && cache_.target_feat)
        ? cache_.capture_layer_ids.size() : 0;
    const size_t capture_nodes = n_capture_active * (size_t)n_tokens * 3;
    const size_t graph_nodes = 8192 + capture_nodes + 1024;
    const size_t tensor_count = 16384 + capture_nodes;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * tensor_count
                  + ggml_graph_overhead_custom(graph_nodes, false)
                  + 256 * 1024;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, graph_nodes, false);

    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_tokens);
    ggml_set_name(inp, "inp_embed");
    ggml_set_input(inp);
    ggml_tensor * cur = inp;

    // Initial embedding RMS norm (llama.cpp muse-glimmer: build_norm with no
    // weight right after build_inp_embd).
    cur = ggml_rms_norm(ctx, cur, kPreNormEps);

    ggml_tensor * positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);
    ggml_tensor * kv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_set_name(kv_idxs, "kv_idxs");
    ggml_set_input(kv_idxs);

    // Attention masks.
    // Full-attention layers: maskless causal (RDNA WMMA 'CAUS' contract) when
    // supported, else a per-step causal mask.
    // SWA layers: only the trailing sliding window is ever visible, so the
    // graph reads a window-sized K/V view instead of the whole cache. For a
    // single query token in that view every column is visible: no mask.
    const int swa_key_start = std::max(0, kv_start - win + 1);
    const int swa_view_len  = kv_len - swa_key_start;
    ggml_tensor * mask_full = nullptr;
    ggml_tensor * mask_swa  = nullptr;
    ggml_tensor * causal_kv_start = nullptr;
    if (n_tokens > 1) {
        if (!maskless_causal && used_full) {
            mask_full = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv_len, n_tokens);
            ggml_set_name(mask_full, "mask_full");
            ggml_set_input(mask_full);
        }
        if (used_swa) {
            mask_swa = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, swa_view_len, n_tokens);
            ggml_set_name(mask_swa, "mask_swa");
            ggml_set_input(mask_swa);
        }
    }
    if (maskless_causal) {
        causal_kv_start = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_name(causal_kv_start, "causal_kv_start");
        ggml_set_input(causal_kv_start);
    }

    for (int il = 0; il < w_.n_layer; ++il) {
        const auto & L = w_.layers[il];

        // DFlash feature capture: pre-layer residual into the ring.
        if (capture_base >= 0 && cache_.target_feat) {
            for (int k = 0; k < (int)cache_.capture_layer_ids.size(); ++k) {
                static const int capture_shift = [] {
                    const char * s = std::getenv("LUCE_MUSE_CAPTURE_SHIFT");
                    // The capture at the top of layer il holds the residual
                    // after layer il-1; feeding the layer one earlier than the
                    // raw target_layers list lifts draft acceptance (measured
                    // on the R9700: 7 vs 8 steps on a number list, 13 vs 14 on
                    // code). LUCE_MUSE_CAPTURE_SHIFT=0 restores the raw list.
                    return s ? std::atoi(s) : -1;
                }();
                if (cache_.capture_layer_ids[k] + capture_shift != il) continue;
                const size_t elt = ggml_element_size(cache_.target_feat);
                const size_t col_stride = cache_.target_feat->nb[1];
                const int cap = cache_.target_feat_cap;
                ggml_tensor * cur_2d = ggml_reshape_2d(ctx, cur, hidden, n_tokens);
                static const bool reverse_capture = std::getenv("LUCE_MUSE_CAPTURE_REVERSE") != nullptr;
                const int feat_slot = reverse_capture
                    ? (int)cache_.capture_layer_ids.size() - 1 - k : k;
                // Bulk-copy contiguous ring segments (1-2 nodes per layer)
                // instead of one cpy node per token: a prefill chunk used to
                // emit 5*n_tokens separate copy launches/nodes.
                int done = 0;
                while (done < n_tokens) {
                    const int slot = (capture_base + done) % cap;
                    const int seg = std::min(n_tokens - done, cap - slot);
                    const size_t dst_off = (size_t)slot * col_stride
                                         + (size_t)feat_slot * hidden * elt;
                    ggml_tensor * dst = ggml_view_2d(ctx, cache_.target_feat,
                                                     hidden, seg, col_stride, dst_off);
                    ggml_tensor * src = ggml_view_2d(ctx, cur_2d, hidden, seg,
                                                     cur_2d->nb[1],
                                                     (size_t)done * cur_2d->nb[1]);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx, src, dst));
                    done += seg;
                }
                break;
            }
        }

        ggml_tensor * normed = mg_norm_mul(ctx, cur, L.attn_norm, kPreNormEps, norm_unfused);
        // Gate input is the post-attn-norm hidden state (llama.cpp muse-glimmer).
        ggml_tensor * attn_inp = normed;

        ggml_tensor * Q = nullptr;
        ggml_tensor * gate = nullptr;
        // Packed Q|gate projection (the Qwen3.8-27B Q||gate weight): one GEMM
        // over the adjacent wq|wqkv_gate rows on RDNA4 at verify widths where
        // the backend computes each output row independently of the row count.
        if (use_weight_stacks && L.wq_gate &&
            ggml_backend_cuda_row_stack_inexact(backend_, L.wq_gate,
                                                (int64_t) H * D, n_tokens) == nullptr) {
            ggml_tensor * qg = ggml_mul_mat(ctx, L.wq_gate, normed);  // [2*q_dim, n_tokens]
            Q = ggml_view_3d(ctx, qg, D, H, n_tokens,
                             (size_t) D * ggml_element_size(qg), qg->nb[1], 0);
            ggml_tensor * gate_view = ggml_view_2d(
                ctx, qg, (int64_t) H * D, n_tokens, qg->nb[1],
                (size_t) ((int64_t) H * D) * ggml_element_size(qg));
            gate = ggml_cont_2d(ctx, gate_view, (int64_t) H * D, n_tokens);
        } else {
            Q = ggml_mul_mat(ctx, L.wq, normed);
            Q = ggml_reshape_3d(ctx, Q, D, H, n_tokens);
            gate = ggml_mul_mat(ctx, L.wqkv_gate, attn_inp);
        }

        ggml_tensor * K = ggml_mul_mat(ctx, L.wk, normed);
        ggml_tensor * V = ggml_mul_mat(ctx, L.wv, normed);

        K = ggml_reshape_3d(ctx, K, D, Hk, n_tokens);
        V = ggml_reshape_3d(ctx, V, D, Hk, n_tokens);

        Q = mg_norm_mul(ctx, Q, L.q_norm, kPreNormEps, norm_unfused);
        K = mg_norm_mul(ctx, K, L.k_norm, kPreNormEps, norm_unfused);

        // RoPE only on sliding-window layers; full-attention layers have
        // rope_pattern=0 in llama.cpp's muse-glimmer (no positional encoding).
        if (L.is_swa) {
            Q = ggml_rope_ext(ctx, Q, positions, nullptr,
                              D, GGML_ROPE_TYPE_NORMAL, 0,
                              w_.rope_theta, 1.0f,
                              0.0f, 1.0f, 0.0f, 0.0f);
            K = ggml_rope_ext(ctx, K, positions, nullptr,
                              D, GGML_ROPE_TYPE_NORMAL, 0,
                              w_.rope_theta, 1.0f,
                              0.0f, 1.0f, 0.0f, 0.0f);
        }

        // Write K/V rows into the position-major cache with set_rows. The
        // F32 source converts/caches directly to F16/Q8_0, and the graph
        // fusion path folds RoPE + view + set_rows into one kernel.
        ggml_tensor * K2d = ggml_view_2d(ctx, K, D * Hk, n_tokens, K->nb[2], 0);
        ggml_tensor * V2d = ggml_view_2d(ctx, V, D * Hk, n_tokens, V->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache_.k[il], K2d, kv_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache_.v[il], V2d, kv_idxs));

        const int view_start = L.is_swa ? swa_key_start : 0;
        const int view_len   = L.is_swa ? swa_view_len
            : (maskless_causal
                ? std::min(muse_causal_kv_bucket(kv_len), (int) cache_.k[il]->ne[1])
                : kv_len);
        const size_t kv_row_bytes = ggml_row_size(cache_.k[il]->type, D * Hk);
        const size_t head_bytes   = ggml_row_size(cache_.k[il]->type, D);
        ggml_tensor * K_full = ggml_view_3d(ctx, cache_.k[il],
                                             D, view_len, Hk,
                                             kv_row_bytes, head_bytes,
                                             kv_row_bytes * (size_t)view_start);
        ggml_tensor * V_full = ggml_view_3d(ctx, cache_.v[il],
                                             D, view_len, Hk,
                                             kv_row_bytes, head_bytes,
                                             kv_row_bytes * (size_t)view_start);

        ggml_tensor * Qfa = ggml_permute(ctx, Q, 0, 2, 1, 3);
        Qfa = ggml_cont(ctx, Qfa);

        const bool layer_maskless = maskless_causal && !L.is_swa;
        ggml_tensor * mask = L.is_swa ? mask_swa : mask_full;
        ggml_tensor * attn = ggml_flash_attn_ext(
            ctx, Qfa, K_full, V_full,
            layer_maskless ? nullptr : mask,
            1.0f / std::sqrt((float)D),
            0.0f, 0.0f);
        if (layer_maskless) {
            // Maskless causal contract (fattn-rdna-wmma): 'CAUS' in
            // op_params[4], causal start in src[6] (a device int).
            attn->op_params[4] = 0x43415553;
            attn->op_params[5] = 0;
            attn->src[6] = causal_kv_start;
        }
        ggml_tensor * attn_2d = ggml_reshape_2d(ctx, attn, (int64_t)H * D, n_tokens);

        // Output gate: sigmoid(W_gate @ normed) * attn_out, then o_proj.
        gate = ggml_sigmoid(ctx, gate);
        attn_2d = ggml_mul(ctx, attn_2d, gate);

        ggml_tensor * attn_out = ggml_mul_mat(ctx, L.wo, attn_2d);
        ggml_tensor * post = mg_norm_mul(ctx, attn_out, L.attn_post_norm, kPostNormEps, norm_unfused);
        ggml_tensor * ffn_inp = ggml_add(ctx, post, cur);

        ggml_tensor * ffn_in = mg_norm_mul(ctx, ffn_inp, L.ffn_norm, kPreNormEps, norm_unfused);

        // Gate|up stack (the Qwen3.8-27B FFN row stack): one GEMM over the
        // adjacent ffn_gate|ffn_up rows, split into row views the SwiGLU reads
        // in place, where the backend computes output rows independently of
        // the weight's row count.
        ggml_tensor * ffn_act = nullptr;
        if (use_weight_stacks && L.ffn_gate_up &&
            ggml_backend_cuda_row_stack_inexact(backend_, L.ffn_gate_up,
                                                (int64_t) w_.n_ff, n_tokens) == nullptr) {
            const int64_t n_ff = (int64_t) L.ffn_gate->ne[1];
            ggml_tensor * gu = ggml_mul_mat(ctx, L.ffn_gate_up, ffn_in); // [2*n_ff, n_tokens]
            ggml_tensor * gate_v = ggml_view_2d(
                ctx, gu, n_ff, n_tokens, gu->nb[1], 0);
            ggml_tensor * up_v = ggml_view_2d(
                ctx, gu, n_ff, n_tokens, gu->nb[1],
                (size_t) n_ff * ggml_element_size(gu));
            ffn_act = ggml_swiglu_split(ctx, gate_v, up_v);
        } else {
            ggml_tensor * gate_f = ggml_mul_mat(ctx, L.ffn_gate, ffn_in);
            ggml_tensor * up = ggml_mul_mat(ctx, L.ffn_up, ffn_in);
            // Use the GLU node so the HIP backend's paired gate/up + SwiGLU
            // fusion (shared activation quantization, fused epilogue) applies.
            ffn_act = ggml_glu_split(ctx, gate_f, up, GGML_GLU_OP_SWIGLU);
        }
        ggml_tensor * ffn_out = ggml_mul_mat(ctx, L.ffn_down, ffn_act);
        ggml_tensor * ffn_post = mg_norm_mul(ctx, ffn_out, L.ffn_post_norm, kPostNormEps, norm_unfused);

        cur = ggml_add(ctx, ffn_inp, ffn_post);
    }

    // Output norm + lm_head + logit scale + tanh softcap.
    ggml_tensor * last_hidden;
    if (n_tokens > 1 && !all_logits && !all_argmax) {
        last_hidden = ggml_view_2d(ctx, cur, hidden, 1,
                                    cur->nb[1],
                                    (size_t)(n_tokens - 1) * cur->nb[1]);
    } else {
        last_hidden = cur;
    }
    ggml_tensor * normed_out = mg_norm_mul(ctx, last_hidden, w_.out_norm, kPreNormEps, norm_unfused);
    ggml_tensor * logits = ggml_mul_mat(ctx, w_.output, normed_out);
    const bool argmax_only = all_argmax && !all_logits;
    // The logit scale and tanh softcap are monotonic, so the verify path's
    // per-row argmax is unchanged without them (saves the transform passes
    // over [vocab, n_tokens] every step). Full logits keep the transforms.
    if (!argmax_only) {
        if (w_.logit_scale != 1.0f) {
            logits = ggml_scale(ctx, logits, w_.logit_scale);
        }
        if (w_.softcap > 0.0f) {
            logits = ggml_scale(ctx, logits, 1.0f / w_.softcap);
            logits = ggml_tanh(ctx, logits);
            logits = ggml_scale(ctx, logits, w_.softcap);
        }
    }
    ggml_set_output(logits);
    ggml_set_name(logits, "logits");
    ggml_tensor * argmax_t = nullptr;
    if (argmax_only) {
        argmax_t = ggml_argmax(ctx, logits);
        ggml_set_name(argmax_t, "argmax_logits");
        ggml_set_output(argmax_t);
        ggml_build_forward_expand(gf, argmax_t);
    } else {
        ggml_build_forward_expand(gf, logits);
    }

    ggml_gallocr_t galloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend_));
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        std::fprintf(stderr, "[muse-glimmer] graph alloc failed (n=%d kv_start=%d kv_len=%d)\n",
                     n_tokens, kv_start, kv_len);
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
        return false;
    }

    auto t_step1 = std::chrono::steady_clock::now();
    ggml_backend_tensor_set(inp, embed, 0,
                            sizeof(float) * (size_t)hidden * n_tokens);
    {
        std::vector<int32_t> pos(n_tokens);
        std::vector<int64_t> idxs(n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            pos[i] = kv_start + i;
            idxs[i] = kv_start + i;
        }
        ggml_backend_tensor_set(positions, pos.data(), 0,
                                sizeof(int32_t) * (size_t)n_tokens);
        ggml_backend_tensor_set(kv_idxs, idxs.data(), 0,
                                sizeof(int64_t) * (size_t)n_tokens);
    }

    const ggml_fp16_t zero_h = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t neg_inf_h = ggml_fp32_to_fp16(-INFINITY);
    if (mask_full && used_full) {
        std::vector<ggml_fp16_t> m((size_t)kv_len * n_tokens);
        for (int row = 0; row < n_tokens; ++row) {
            const int last_visible = kv_start + row;
            for (int col = 0; col < kv_len; ++col) {
                m[(size_t)row * kv_len + col] =
                    (col <= last_visible) ? zero_h : neg_inf_h;
            }
        }
        ggml_backend_tensor_set(mask_full, m.data(), 0,
                                sizeof(ggml_fp16_t) * m.size());
    }
    if (mask_swa && used_swa) {
        std::vector<ggml_fp16_t> m((size_t)swa_view_len * (size_t)n_tokens);
        for (int row = 0; row < n_tokens; ++row) {
            const int last_visible = kv_start + row;
            const int first_visible = std::max(0, last_visible - win + 1);
            for (int col = 0; col < swa_view_len; ++col) {
                const int abs_col = swa_key_start + col;
                const bool ok = abs_col <= last_visible && abs_col >= first_visible;
                m[(size_t)row * swa_view_len + col] = ok ? zero_h : neg_inf_h;
            }
        }
        ggml_backend_tensor_set(mask_swa, m.data(), 0,
                                sizeof(ggml_fp16_t) * m.size());
    }
    if (causal_kv_start) {
        const int32_t causal_start = kv_start;
        ggml_backend_tensor_set(causal_kv_start, &causal_start, 0,
                                sizeof(causal_start));
    }

    auto st = ggml_backend_graph_compute(backend_, gf);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[muse-glimmer] graph compute failed (status=%d)\n", (int)st);
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
        return false;
    }
    if (step_debug) {
        auto t_step2 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[muse-step-debug] n=%d kv_start=%d build_alloc=%.2fms compute=%.2fms\n",
                     n_tokens, kv_start,
                     std::chrono::duration<double, std::milli>(t_step1 - t_step0).count(),
                     std::chrono::duration<double, std::milli>(t_step2 - t_step1).count());
    }
    if (all_argmax && !all_logits) {
        all_argmax->resize((size_t)n_tokens);
        ggml_backend_tensor_get(argmax_t, all_argmax->data(), 0,
                                sizeof(int32_t) * all_argmax->size());
    } else {
        out_logits.resize((size_t)vocab);
        ggml_backend_tensor_get(logits, out_logits.data(), 0,
                                sizeof(float) * (size_t)vocab);
        if (all_logits) {
            all_logits->resize((size_t)vocab * (size_t)n_tokens);
            ggml_backend_tensor_get(logits, all_logits->data(), 0,
                                    sizeof(float) * all_logits->size());
        }
    }

    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return true;
}

// ── Embed helper ───────────────────────────────────────────────────────

bool MuseGlimmerBackend::embed_one(int32_t tok, std::vector<float> & embed_buf) {
    const int hidden = w_.n_embd;
    embed_buf.resize((size_t)hidden);
    return w_.embedder.embed(&tok, 1, embed_buf.data());
}

// ── Prefill ────────────────────────────────────────────────────────────

int MuseGlimmerBackend::do_prefill(const std::vector<int32_t> & tokens,
                                    const DaemonIO & io, int kv_offset) {
    const int hidden = w_.n_embd;
    const int total  = (int)tokens.size();
    const int chunk  = std::max(1, cfg_.chunk);
    int committed = 0;

    std::vector<float> embed_buf((size_t)chunk * hidden);

    for (int start = 0; start < total; start += chunk) {
        if (io.is_cancelled()) break;
        const int n = std::min(chunk, total - start);

        if (!w_.embedder.embed(tokens.data() + start, n, embed_buf.data())) {
            return -1;
        }

        std::vector<float> logits;
        const int chunk_start = kv_offset + start;
        const int capture_base = (cache_.target_feat && feature_mirror_.target_feat)
            ? chunk_start : -1;
        if (!do_step(embed_buf.data(), n, chunk_start, logits, capture_base)) {
            return -1;
        }
        if (capture_base >= 0 && !draft_parked_) {
            // Sync captured features to the draft mirror (gemma4 pattern).
            draft_feature_mirror_sync_range(cache_.target_feat, cache_.target_feat_cap,
                                            feature_mirror_, chunk_start, n);
        }
        committed = chunk_start + n;
        cache_.cur_pos = committed;
        last_logits_ = std::move(logits);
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

    for (int i = 0; i < budget.remaining(); ++i) {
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

    int n_generated = 0, n_draft_steps = 0, n_accept_sum = 0, n_offered_sum = 0;
    auto t_dec0 = std::chrono::steady_clock::now();
    bool forced_close = false;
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
        if (!draft_kv_init(draft_kv_, dw_, draft_backend_, kv_cap, nullptr)) {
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
    while (budget.remaining() > 0) {
        const int need_commit_budget = budget.remaining();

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
                forced_close = budget.forced_close();
                out_tokens.push_back(tok);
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
        // is constant across steps, so only the anchor token is decoded.
        noise_ids[0] = last_tok;
        for (int i = 1; i < q_len; i++) noise_ids[i] = target->mask_token_id();
        if (!target->embed_tokens(noise_ids.data(), 1, noise_embed.data())) {
            std::fprintf(stderr, "[muse-glimmer-spec] noise embed failed\n");
            step_graph_destroy(draft_sg);
            return false;
        }
        for (int i = 1; i < q_len; i++) {
            std::memcpy(noise_embed.data() + (size_t)i * hidden,
                        mask_embed.data(), sizeof(float) * (size_t)hidden);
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
            if (!draft_kv_begin_step(draft_kv_, dw_, draft_backend_,
                                     feature_mirror_, committed)) {
                std::fprintf(stderr, "[muse-glimmer-spec] draft-kv step prep failed\n");
                step_graph_destroy(draft_sg);
                return false;
            }
            ggml_backend_tensor_set(draft_kv_.inp_embed, noise_embed.data(), 0,
                                    sizeof(float) * noise_embed.size());
            auto st = ggml_backend_graph_compute(draft_backend_, draft_kv_.gf);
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
        static const bool disable_selector = std::getenv("LUCE_MUSE_NO_SELECTOR") != nullptr;
        if (!disable_selector && dw_.selector.enabled && q_len > 1) {
            if (use_draft_kv && w_.output && w_.output->buffer &&
                !ggml_backend_buft_is_meta(ggml_backend_buffer_get_type(w_.output->buffer))) {
                used_selector = dflash2_select_chain_device(
                    dflash2_selector_cache_, dw_, draft_backend_, w_.output,
                    draft_kv_.hidden_states, q_len, last_tok, draft_tok);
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
        draft_tok[0] = last_tok;
        int verify_width = width_controller.next_width(q_len);
        // Default: verify the full drafted block (block 16), the widened draft
        // horizon the Qwen3.8-27B profile uses. LUCE_MUSE_VERIFY_WIDTH caps it.
        const char * vw_env = std::getenv("LUCE_MUSE_VERIFY_WIDTH");
        const int vw_limit = vw_env ? std::atoi(vw_env) : q_len;
        if (vw_limit > 0) verify_width = std::min(verify_width, vw_limit);
        if ((int)draft_tok.size() > verify_width) {
            draft_tok.resize((size_t)verify_width);
        }

        // 4. Verify (captures features at capture_base=committed).
        int verify_last_tok = -1;
        auto t_verify0 = std::chrono::steady_clock::now();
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
        int accept_n = 1;
        for (int i = 0; i < verify_width - 1; i++) {
            if (draft_tok[i + 1] == target_tok[i]) accept_n++;
            else break;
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

        // 7. Sync captured features into the mirror.
        if (feature_mirror_.target_feat && cache_.target_feat) {
            draft_feature_mirror_sync_range(cache_.target_feat, cache_.target_feat_cap,
                                            feature_mirror_, committed, commit_n);
        }

        // 8. Emit committed tokens
        bool hit_eos = false;
        int emitted = 0;
        for (int i = 0; i < commit_n; i++) {
            const int32_t candidate = draft_tok[i];
            const int32_t tok = budget.apply(candidate).token;
            out_tokens.push_back(tok);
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
        committed   += emitted;
        cache_.cur_pos = committed;
        // Next seed follows the last emitted token, not the full accepted
        // prefix: the emit loop may have broken early (repeat guard, EOS,
        // cancellation), leaving unemitted accepted tokens behind.
        if (emitted > 0) last_tok = target_tok[emitted - 1];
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
                 "speed=%.2f tok/s steps=%d accepted=%d/%d (%.1f%%) avg_commit=%.2f\n",
                 n_generated, decode_s,
                 n_generated > 0 ? n_generated / decode_s : 0.0,
                 n_draft_steps, n_accept_sum, total_draft_pos, accept_pct,
                 n_draft_steps > 0 ? (double)n_generated / (double)n_draft_steps : 0.0);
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

    cache_.cur_pos = 0;

    const int committed = do_prefill(req.prompt, out_io, 0);
    if (committed < 0) {
        result.fail(GenerateErrorCode::PrefillFailed);
        return result;
    }
    if (out_io.is_cancelled()) {
        result.succeed();
        return result;
    }

    if (req.snap_slot >= 0 && req.snap_pos > 0 && req.snap_pos <= committed) {
        cache_.cur_pos = req.snap_pos;
        if (snapshot_save(req.snap_slot)) {
            std::fprintf(stderr, "[muse-glimmer] inline-snap slot=%d cur_pos=%d\n",
                         req.snap_slot, req.snap_pos);
        }
        cache_.cur_pos = committed;
    }

    BudgetHook budget_hook = req.budget_hook;
    ThinkingBudget budget(budget_hook, req.n_gen);
    // Full feature mirror resync after prefill so the draft sees correct
    // features for the whole prompt context (gemma4 pattern).
    if (feature_mirror_.target_feat && cache_.target_feat && !draft_parked_ && committed > 0) {
        draft_feature_mirror_sync_tail(cache_.target_feat, cache_.target_feat_cap,
                                       feature_mirror_, committed);
    }
    if (req.n_gen > 0) {
        const bool can_spec = !req.force_ar_decode
            && dflash_target_
            && !draft_parked_
            && feature_mirror_.target_feat
            && !sampler_.needs_logit_processing();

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
    if (slot < 0 || slot >= PREFIX_SLOTS || !snapshots_[slot].ctx) {
        result.fail(GenerateErrorCode::InvalidSnapshotSlot);
        out_io.emit(-1);
        return result;
    }

    const auto & snap = snapshots_[slot];
    if (snap.cur_pos > (int)req.prompt.size()) {
        std::fprintf(stderr,
            "[pc] muse-glimmer snapshot longer than prompt (%d > %zu); fresh prefill\n",
            snap.cur_pos, req.prompt.size());
        return generate_impl(req, io);
    }
    const int snap_pos = snap.cur_pos;
    const size_t bytes = (size_t)snap_pos * cache_.k[0]->nb[1];
    for (int il = 0; il < cache_.n_layer; ++il) {
        if (!snap.k_snap[il] || !snap.v_snap[il]) continue;
        ggml_backend_tensor_set(cache_.k[il], snap.k_snap[il]->data, 0, bytes);
        ggml_backend_tensor_set(cache_.v[il], snap.v_snap[il]->data, 0, bytes);
    }
    cache_.cur_pos = snap.cur_pos;
    const int prefix_len = snap.cur_pos;
    result.restored_prefix_tokens = prefix_len;

    sampler_ = req.sampler;
    if (req.do_sample) {
        sampler_rng_.seed(request_rng_seed(sampler_));
    }

    if (prefix_len < (int)req.prompt.size()) {
        std::vector<int32_t> remaining(req.prompt.begin() + prefix_len,
                                        req.prompt.end());
        const int committed = do_prefill(remaining, out_io, prefix_len);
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
    if (feature_mirror_.target_feat && cache_.target_feat && !draft_parked_ && total_committed > 0) {
        draft_feature_mirror_sync_tail(cache_.target_feat, cache_.target_feat_cap,
                                       feature_mirror_, total_committed);
    }

    BudgetHook budget_hook = req.budget_hook;
    ThinkingBudget budget(budget_hook, req.n_gen);
    if (req.n_gen > 0) {
        const bool can_spec = !req.force_ar_decode
            && dflash_target_
            && !draft_parked_
            && feature_mirror_.target_feat
            && !sampler_.needs_logit_processing();
        if (can_spec) {
            result.spec_decode_ran = true;
            int32_t last_tok = req.prompt.back();
            if (!last_logits_.empty()) {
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
        }
    }

    out_io.emit(-1);
    result.succeed();
    return result;
}

// ── Snapshots ──────────────────────────────────────────────────────────

bool MuseGlimmerBackend::snapshot_save(int slot) {
    if (parked_) return false;
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    const int snap_pos = cache_.cur_pos;
    if (snap_pos <= 0 || snap_pos > cache_.max_ctx) return false;
    snapshot_free(slot);

    auto & snap = snapshots_[slot];
    const int n_layer = cache_.n_layer;
    const int D = w_.head_dim;
    const int Hk = w_.n_head_kv;

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (size_t)(n_layer * 2 + 4) + 4096;
    ip.no_alloc = true;
    snap.ctx = ggml_init(ip);
    if (!snap.ctx) return false;

    snap.k_snap.resize(n_layer);
    snap.v_snap.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        snap.k_snap[il] = ggml_new_tensor_2d(snap.ctx, cache_.k[il]->type, D * Hk, snap_pos);
        snap.v_snap[il] = ggml_new_tensor_2d(snap.ctx, cache_.v[il]->type, D * Hk, snap_pos);
        char name[64];
        std::snprintf(name, sizeof(name), "snap_muse_k_%d", il);
        ggml_set_name(snap.k_snap[il], name);
        std::snprintf(name, sizeof(name), "snap_muse_v_%d", il);
        ggml_set_name(snap.v_snap[il], name);
    }
    snap.buf = ggml_backend_alloc_ctx_tensors(snap.ctx, snap_backend_ ? snap_backend_ : backend_);
    if (!snap.buf) {
        ggml_free(snap.ctx);
        snap.ctx = nullptr;
        snap.k_snap.clear();
        snap.v_snap.clear();
        return false;
    }

    const size_t bytes = (size_t)snap_pos * cache_.k[0]->nb[1];
    for (int il = 0; il < n_layer; ++il) {
        ggml_backend_tensor_get(cache_.k[il], snap.k_snap[il]->data, 0, bytes);
        ggml_backend_tensor_get(cache_.v[il], snap.v_snap[il]->data, 0, bytes);
    }
    snap.cur_pos = snap_pos;
    return true;
}

size_t MuseGlimmerBackend::snapshot_bytes_estimate(int tokens) const {
    const int64_t clamped = std::max<int64_t>(0, std::min<int64_t>(tokens, cache_.max_ctx));
    const ggml_type t = cache_.k.empty() || !cache_.k[0] ? w_.compute_type : cache_.k[0]->type;
    const size_t row_bytes = ggml_row_size(t, (int64_t)w_.head_dim * w_.n_head_kv);
    return (size_t)2 * (size_t)cache_.n_layer * row_bytes * (size_t)clamped;
}

void MuseGlimmerBackend::snapshot_free(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return;
    free_muse_glimmer_snapshot(snapshots_[slot]);
}

bool MuseGlimmerBackend::snapshot_used(int slot) const {
    return slot >= 0 && slot < PREFIX_SLOTS && snapshots_[slot].ctx != nullptr;
}

int MuseGlimmerBackend::snapshot_cur_pos(int slot) const {
    if (slot < 0 || slot >= PREFIX_SLOTS) return -1;
    return snapshots_[slot].cur_pos;
}

ModelBackend::SnapshotRef MuseGlimmerBackend::snapshot_ref(int slot) const {
    ModelBackend::SnapshotRef ref;
    if (slot < 0 || slot >= PREFIX_SLOTS || !snapshots_[slot].ctx) return ref;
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
    free_decode_draft();
    for (int i = 0; i < PREFIX_SLOTS; ++i) snapshot_free(i);
    free_muse_glimmer_cache(cache_);
    free_muse_glimmer_model(w_);
    free_snapshot_backend(snap_backend_, backend_);
    snap_backend_ = nullptr;
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
}

}  // namespace luce::common
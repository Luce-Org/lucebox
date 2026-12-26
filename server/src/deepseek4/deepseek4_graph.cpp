// DeepSeek V4 Flash ggml compute graph builder.
//
// Implements the full forward pass using ggml ops:
//   1. HC pre (Sinkhorn-normalized residual stream mixing)
//   2. MLA attention (low-rank Q, single KV head, grouped output)
//   3. KV compression (learned gate+kv pooling, RoPE on compressed rows)
//   4. Indexer (top-k selective attention over compressed KV)
//   5. HC post (update residual streams)
//   6. MoE FFN (hash routing + top-k + shared expert + clamped SwiGLU)

#include "deepseek4_internal.h"
#include "deepseek4_residual_dump.h"
#include "deepseek4_cluster.h"
#include "cluster/cluster_config.h"
#include "common/platform_env.h"
#include "deepseek4_norm.h"
#include "deepseek4_image_policy.h"
#include "deepseek4_vision.h"
#include "common/blocking_row_pool.h"
#include "deepseek4_hc_cuda.h"
#include "deepseek4_roctx.h"
#include "deepseek4_page_layout.h"
#include "internal.h"
#include "../common/step_graph.h"
#include "../common/immutable_graph_input_pool.h"
#include "../common/cuda_graph_overrides.h"
#include "../common/dynamic_backend.h"
#include "../common/moe_expert_compute.h"
#include "../common/moe_hybrid_expert_cache.h"
#include "../common/moe_hybrid_ffn_eval.h"
#include "../common/moe_hybrid_routing_stats.h"
#include "../common/moe_hybrid_stream.h"
#include "../common/moe_hybrid_types.h"
#include "../common/moe_overlap.h"
#include "../common/moe_spec_budget.h"
#include "../common/pinned_stage.h"
#include "../common/batching/pinned_readback.h"
#include "../common/host_stream_flag.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <mutex>
#include <functional>
#include <limits>
#include <string>
#include <memory>
#include <utility>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace luce::common {

ggml_tensor * deepseek4_preserve_raw_rows(
        ggml_context * ctx, ggml_tensor * raw_kv, ggml_tensor * rows) {
    GGML_ASSERT(raw_kv && ggml_is_matrix(raw_kv));
    GGML_ASSERT(raw_kv->type == GGML_TYPE_F16 || raw_kv->type == GGML_TYPE_F32);
    GGML_ASSERT(rows && rows->type == GGML_TYPE_I32 && ggml_is_vector(rows));
    GGML_ASSERT(rows->ne[0] > 0 && rows->ne[0] <= raw_kv->ne[1]);
    // Cached graphs advance around the ring without changing their topology.
    // Read the same runtime indices used by the upcoming set_rows, rather
    // than baking the first step's physical offsets into view nodes.
    auto * saved = ggml_get_rows(ctx, raw_kv, rows);
    // GET_ROWS returns F32. Round-trip only this q-row suffix to retain native
    // F16 verification; do not convert the full raw/compressed cache.
    return raw_kv->type == GGML_TYPE_F16
        ? ggml_cast(ctx, saved, GGML_TYPE_F16) : saved;
}

ggml_tensor * deepseek4_indexed_attention_rows(
        ggml_context * ctx, ggml_tensor * compressed_topk,
        int compressed_rows, int preserved_rows) {
    GGML_ASSERT(compressed_topk && compressed_topk->type == GGML_TYPE_I32);
    GGML_ASSERT(compressed_rows >= 0 && preserved_rows >= 0);
    if (preserved_rows == 0) return compressed_topk;
    // ARANGE uses F32, so its integer endpoints must be exactly representable.
    GGML_ASSERT((int64_t) compressed_rows + preserved_rows <= (1 << 24));
    auto * saved = ggml_cast(ctx, ggml_arange(
        ctx, (float) compressed_rows, (float) (compressed_rows + preserved_rows),
        1.0f), GGML_TYPE_I32);
    auto * shape = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, preserved_rows, compressed_topk->ne[1]);
    saved = ggml_repeat(ctx, saved, shape);
    // The suffix is not part of the learned top-k competition. Append all of
    // it to each lane's row list; the existing causal mask hides overwritten,
    // not-yet-written and future rows. No host binding is needed on replay.
    return ggml_concat(ctx, compressed_topk, saved, 0);
}

namespace {
using Ds4TimingClock = std::chrono::steady_clock;

static uint64_t ds4_elapsed_us(Ds4TimingClock::time_point start,
                               Ds4TimingClock::time_point end) {
    return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
}

static bool ds4_env_flag(const char * name) {
    return env_flag_enabled(name);
}

// LUCE_DS4_ENGRAM_DEVICE=1: layer-major prefill applies Engram on the device
// residual and reads each band's Engram rows once for both Engram layers.
static bool ds4_engram_on_device() {
    static const bool enabled = ds4_env_flag("LUCE_DS4_ENGRAM_DEVICE");
    return enabled;
}

// F32 key/value-side accumulation protects the short-context quality baseline
// while still avoiding a full-cache F16 -> F32 conversion once attention is
// large enough for that conversion to dominate verifier time.
static constexpr int DS4_FUSED_VERIFY_F16_F32_KV_MAX_ATTN = 512;

static int ds4_effective_expert_count(const DeepSeek4Weights & w) {
    int requested = w.routed_expert_top_k;
    if (const char * value = std::getenv("LUCE_DS4_TOPK")) {
        const int env_requested = std::atoi(value);
        if (env_requested > 0) requested = env_requested;
    }
    const int effective = requested > 0 && requested < w.n_expert_used
        ? requested
        : w.n_expert_used;
    static std::atomic<bool> logged{false};
    if (effective != w.n_expert_used && !logged.exchange(true)) {
        std::fprintf(stderr,
                     "[deepseek4] effective routed experts=%d "
                     "(checkpoint=%d; hash and learned layers)\n",
                     effective, w.n_expert_used);
    }
    return effective;
}

static size_t ds4_attn_step_meta_size(int n_tokens, size_t lora_extra_nodes = 0) {
    size_t arena_size = 48 * 1024 * 1024;
    if (n_tokens >= 512) {
        arena_size += (size_t)n_tokens * 32 * 1024;
    }
    if (lora_extra_nodes > 0) {
        arena_size += lora_extra_nodes * ggml_tensor_overhead() * 4 +
                      ggml_graph_overhead_custom(lora_extra_nodes, false);
    }
    return arena_size;
}

static size_t ds4_attn_step_graph_size(int n_tokens, size_t lora_extra_nodes = 0) {
    size_t base = 1048576;
    if (n_tokens <= 1) {
        base = 2048;
    } else if (n_tokens <= 512) {
        base = 32768;
    } else if (n_tokens <= 1024) {
        base = 131072;
    } else if (n_tokens <= 2048) {
        base = 262144;
    } else if (n_tokens <= 4096) {
        base = 524288;
    }
    return base + lora_extra_nodes;
}

static size_t ds4_lora_extra_nodes_layer(const DeepSeek4Weights & w,
                                         const DeepSeek4Layer & L) {
    const LoraWeights * lora = w.lora.get();
    if (!lora || lora->empty()) return 0;
    return lora_extra_graph_nodes_for(lora, L.attn_q_a) +
           lora_extra_graph_nodes_for(lora, L.attn_q_b) +
           lora_extra_graph_nodes_for(lora, L.attn_kv) +
           lora_extra_graph_nodes_for(lora, L.attn_output_a) * 2 +
           lora_extra_graph_nodes_for(lora, L.attn_output_b) +
           lora_extra_graph_nodes_for(lora, L.attn_compressor_kv) +
           lora_extra_graph_nodes_for(lora, L.attn_compressor_gate) +
           lora_extra_graph_nodes_for(lora, L.indexer_attn_q_b) +
           lora_extra_graph_nodes_for(lora, L.indexer_proj) +
           lora_extra_graph_nodes_for(lora, L.indexer_compressor_kv) +
           lora_extra_graph_nodes_for(lora, L.indexer_compressor_gate) +
           lora_extra_graph_nodes_for(lora, L.indexer_k) +
           lora_extra_graph_nodes_for(lora, L.engram_wkv) +
           lora_extra_graph_nodes_for(lora, L.ffn_gate_inp) +
           lora_extra_graph_nodes_for(lora, L.ffn_gate_shexp) +
           lora_extra_graph_nodes_for(lora, L.ffn_up_shexp) +
           lora_extra_graph_nodes_for(lora, L.ffn_down_shexp) +
           lora_extra_graph_nodes_for(lora, L.ffn_gate_exps) +
           lora_extra_graph_nodes_for(lora, L.ffn_up_exps) +
           lora_extra_graph_nodes_for(lora, L.ffn_down_exps);
}

template <typename Fn>
static void ds4_parallel_for_tokens(int n_tokens, int min_parallel_tokens, Fn && fn) {
    if (n_tokens <= min_parallel_tokens) {
        fn(0, n_tokens);
        return;
    }

    unsigned nth = std::thread::hardware_concurrency();
    if (nth == 0) nth = 4;
    if (nth > 8) nth = 8;
    if ((int)nth <= 1) {
        fn(0, n_tokens);
        return;
    }

    const int chunk = std::max(1, (n_tokens + (int)nth - 1) / (int)nth);
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    pool.reserve(nth);
    for (unsigned i = 0; i < nth; ++i) {
        pool.emplace_back([&]() {
            for (;;) {
                const int begin = next.fetch_add(chunk);
                if (begin >= n_tokens) {
                    break;
                }
                const int end = std::min(begin + chunk, n_tokens);
                fn(begin, end);
            }
        });
    }
    for (auto & th : pool) {
        th.join();
    }
}

static void add_ffn_telemetry(DeepSeek4StepTelemetry * dst,
                              const MoeHybridFfnTelemetry & src) {
    if (!dst) return;
    dst->ffn_hot_us += src.hot_us;
    dst->ffn_cold_us += src.cold_us;
    dst->ffn_combine_us += src.combine_us;
    dst->ffn_partition_us += src.partition_us;
    dst->ffn_hot_graph_builds += src.hot_graph_builds;
    dst->ffn_hot_graph_hits += src.hot_graph_hits;
    dst->ffn_cold_graph_builds += src.cold_graph_builds;
    dst->ffn_cold_graph_hits += src.cold_graph_hits;
    dst->hot_selected += src.hot_selected;
    dst->cold_selected += src.cold_selected;
}

static void observe_active_routing(MoeHybridRoutingStats * stats,
                                   int layer,
                                   const int32_t * ids,
                                   const float * weights,
                                   int n_ids) {
    if (!stats || !ids || !weights || n_ids <= 0) return;
    int32_t active[16];
    int n_active = 0;
    for (int i = 0; i < n_ids && n_active < 16; ++i) {
        if (weights[i] != 0.0f) active[n_active++] = ids[i];
    }
    if (n_active > 0) stats->observe(layer, active, n_active);
}

} // namespace

bool build_deepseek4_head4_tail2_routes(
        ggml_context * ctx,
        ggml_tensor * selected,
        ggml_tensor * router_weights,
        int n_tokens,
        DeepSeek4Head4Tail2Routes & out) {
    out = {};
    if (!ctx || !selected || !router_weights || n_tokens <= 0 ||
        selected->type != GGML_TYPE_I32 ||
        router_weights->type != GGML_TYPE_F32 ||
        selected->ne[0] != 6 || router_weights->ne[0] != 6 ||
        selected->ne[1] != n_tokens ||
        router_weights->ne[1] != n_tokens ||
        selected->ne[2] != 1 || selected->ne[3] != 1 ||
        router_weights->ne[2] != 1 || router_weights->ne[3] != 1) {
        return false;
    }

    const auto materialize = [ctx, n_tokens](
            ggml_tensor * source,
            int first_route,
            int width) {
        ggml_tensor * view = ggml_view_2d(
            ctx, source, width, n_tokens, source->nb[1],
            (size_t) first_route * source->nb[0]);
        return ggml_cont(ctx, view);
    };

    out.head_ids = materialize(selected, 0, 4);
    out.head_weights = materialize(router_weights, 0, 4);
    out.tail_ids = materialize(selected, 4, 2);
    out.tail_weights = materialize(router_weights, 4, 2);
    return out.head_ids && out.head_weights &&
           out.tail_ids && out.tail_weights;
}

int deepseek4_verify_raw_mask_spans(
        int kv_start, int n_swa, int q, int lane,
        DeepSeek4RawRingSpan spans[2]) {
    GGML_ASSERT(spans && kv_start >= 0 && n_swa > 0 && q > 0);
    GGML_ASSERT(lane >= 0 && lane < q);
    const int64_t end = (int64_t) kv_start + q;
    const int64_t pos = (int64_t) kv_start + lane;
    if (end <= n_swa) {
        const int begin = (int) pos + 1;
        spans[0] = {begin, n_swa - begin};
        return begin < n_swa ? 1 : 0;
    }
    const int future = q - 1 - lane;
    if (future >= n_swa) {
        spans[0] = {0, n_swa};
        return 1;
    }
    if (future == 0) return 0;
    const int begin = (int) ((pos + 1) % n_swa);
    const int first = std::min(future, n_swa - begin);
    spans[0] = {begin, first};
    if (first == future) return 1;
    spans[1] = {0, future - first};
    return 2;
}

int deepseek4_previous_raw_ring_spans(
        int kv_start,
        int n_swa,
        DeepSeek4RawRingSpan spans[2]) {
    if (!spans || kv_start <= 0 || n_swa <= 0) {
        return 0;
    }
    if (kv_start < n_swa) {
        spans[0] = {0, kv_start};
        return 1;
    }

    const int current_row = kv_start % n_swa;
    int count = 0;
    const int tail_count = n_swa - current_row - 1;
    if (tail_count > 0) {
        spans[count++] = {current_row + 1, tail_count};
    }
    if (current_row > 0) {
        spans[count++] = {0, current_row};
    }
    return count;
}

struct DeepSeek4I32InputBinding {
    ggml_tensor * tensor = nullptr;
    int32_t       value  = 0;
};

struct DeepSeek4I64ArrayBinding {
    ggml_tensor *          tensor = nullptr;
    std::vector<int64_t>   values;
};

struct DeepSeek4F32ArrayBinding {
    ggml_tensor *          tensor = nullptr;
    std::vector<float>     values;
};

// Attention implementation selected by the DS4 prefill scheduler. Decode
// retains the established explicit reduction path.
enum class DeepSeek4AttentionImpl {
    Explicit,
    DenseFlash,
    SparseFlash,
};
static ggml_tensor * build_rms_norm(ggml_context * ctx, ggml_tensor * x,
                                     ggml_tensor * weight, float eps);
static ggml_tensor * build_clamped_swiglu(ggml_context * ctx,
                                           ggml_tensor * gate,
                                           ggml_tensor * up,
                                           float clamp);
static ggml_tensor * build_shared_ffn(ggml_context * ctx,
                                       ggml_tensor * cur,
                                       const DeepSeek4Weights & w,
                                       const DeepSeek4Layer & L);
static ggml_tensor * build_moe_ffn(ggml_context * ctx,
                                    ggml_tensor * cur,
                                    const DeepSeek4Weights & w,
                                    const DeepSeek4Layer & L,
                                    int layer_idx,
                                    int n_tokens,
                                    ggml_tensor * selection_bias = nullptr);

// Every cached per-layer decode/prefill graph below owns a StepGraph whose
// metadata arena holds the ggml nodes the CUDA/HIP backend keys its captured
// graph executables on (ggml_cuda_graph_get_key = cgraph->nodes[0]). Freeing
// the arena without retiring those executables leaks one instance per evicted
// shape on the target GPU and lets a later graph that lands on the same
// address inherit a stale executable. The fused decode graph already retires
// its executables in destroy(); the heterogeneous path runs on these per-layer
// caches instead, so give them the same treatment.
static void ds4_retire_native_graphs(ggml_backend_t backend, const StepGraph & sg) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return;
    }
    // The per-layer caches build their context with ggml's own metadata
    // buffer (mem_buffer = nullptr), so the nodes live in the context, not in
    // sg.meta_arena; cover both.
    if (!sg.meta_arena.empty()) {
        ggml_backend_cuda_graph_invalidate_range(
            backend, sg.meta_arena.data(), sg.meta_arena.size());
    }
    if (sg.ctx) {
        ggml_backend_cuda_graph_invalidate_range(
            backend, ggml_get_mem_buffer(sg.ctx), ggml_get_mem_size(sg.ctx));
    }
}

struct DeepSeek4CachedDecodeFfnGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int layer_idx = -1;
    int n_tokens = 0;
    int n_expert_used = 0;
    bool hash_routed = false;
    StepGraph sg;
    ggml_tensor * hash_ids = nullptr;

    bool valid() const {
        return owner_ctx && backend && layer_idx >= 0 && n_tokens > 0 &&
               sg.ctx && sg.gf && sg.alloc && sg.inp_embed && sg.hidden_states &&
               (!hash_routed || hash_ids);
    }

    void free() {
        hash_ids = nullptr;
        ds4_retire_native_graphs(backend, sg);
        step_graph_destroy(sg);
        owner_ctx = nullptr;
        backend = nullptr;
        layer_idx = -1;
        n_tokens = 0;
        n_expert_used = 0;
        hash_routed = false;
    }
};

struct DeepSeek4CachedDecodeOutputGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int n_tokens = 0;
    StepGraph sg;

    bool valid() const {
        return owner_ctx && backend && n_tokens > 0 &&
               sg.ctx && sg.gf && sg.alloc && sg.hidden_input && sg.logits;
    }

    void free() {
        ds4_retire_native_graphs(backend, sg);
        step_graph_destroy(sg);
        owner_ctx = nullptr;
        backend = nullptr;
        n_tokens = 0;
    }
};

struct DeepSeek4AttentionGraphInputs {
    ggml_tensor * rope_pos = nullptr;
    ggml_tensor * neg_pos = nullptr;
    ggml_tensor * raw_kv_rows = nullptr;
    ggml_tensor * preserved_raw_rows = nullptr; // I32 runtime ring read indices
    ggml_tensor * attn_ape_row = nullptr;
    ggml_tensor * attn_state_rows = nullptr;
    ggml_tensor * attn_comp_rows = nullptr;
    ggml_tensor * attn_comp_pos = nullptr;
    ggml_tensor * index_ape_row = nullptr;
    ggml_tensor * index_state_rows = nullptr;
    ggml_tensor * index_comp_rows = nullptr;
    ggml_tensor * index_comp_pos = nullptr;
    // Fused-decode stable-KV path only: additive score mask over
    // [n_swa raw rows ++ padded comp rows]; 0 for valid, -1e30 for padding.
    ggml_tensor * attn_row_mask = nullptr;
    int           padded_comp = 0;   // padded compressed-row count (>= n_comp)
    // I32 [top_k] holding 0..top_k-1 (LUCE_DS4_EXPLICIT_SPLIT): the row list
    // of a lane that attends to all of its compressed rows.
    ggml_tensor * identity_rows = nullptr;
    // F16 copy of attn_row_mask taken once per step (LUCE_DS4_MASK_F16_ONCE).
    ggml_tensor * attn_row_mask_f16 = nullptr;
    // Optional stable-topology compressor rows. DSpark's fused verifier leaves
    // this null and uses its batched state-row inputs instead.
    ggml_tensor * flush_rows = nullptr;
};

struct DeepSeek4CachedDecodeAttnGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int layer_idx = -1;
    int n_tokens = 0;
    int n_raw = 0;
    int n_comp_attn = 0;
    int n_index_comp = 0;
    bool attn_flush = false;
    bool index_flush = false;
    bool compressed = false;
    bool indexed = false;
    bool uses_shared_inputs = false;
    // Device bytes held by sg.alloc and the LRU tick of the last lookup, for
    // the byte-budgeted cache in DeepSeek4LayerRangeCache.
    size_t device_bytes = 0;
    uint64_t last_use = 0;
    StepGraph sg;
    DeepSeek4AttentionGraphInputs inputs;

    bool valid() const {
        return owner_ctx && backend && layer_idx >= 0 && n_tokens == 1 &&
               n_raw > 0 && n_comp_attn >= 0 && n_index_comp >= 0 &&
               sg.ctx && sg.gf && sg.alloc && sg.inp_embed && sg.hidden_states &&
               inputs.rope_pos && inputs.neg_pos && inputs.raw_kv_rows &&
               (!compressed || (inputs.attn_ape_row &&
                                inputs.attn_state_rows && inputs.attn_comp_rows && inputs.attn_comp_pos)) &&
               (!indexed || (inputs.index_ape_row &&
                             inputs.index_state_rows && inputs.index_comp_rows && inputs.index_comp_pos));
    }

    void free() {
        ds4_retire_native_graphs(backend, sg);
        step_graph_destroy(sg);
        inputs = {};
        owner_ctx = nullptr;
        backend = nullptr;
        layer_idx = -1;
        n_tokens = 0;
        n_raw = 0;
        n_comp_attn = 0;
        n_index_comp = 0;
        attn_flush = false;
        index_flush = false;
        compressed = false;
        indexed = false;
        uses_shared_inputs = false;
        device_bytes = 0;
        last_use = 0;
    }
};

static bool ds4_moe_fused_combine_enabled() {
    static const bool enabled = []() {
        const char * val = getenv("LUCE_MOE_FUSED_COMBINE");
        if (!val) return true; // Default ON in production
        return atoi(val) != 0;
    }();
    return enabled;
}

struct DeepSeek4CachedLayerAlloc {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc = nullptr;

    bool valid() const {
        return owner_ctx && backend && alloc;
    }

    void free() {
        if (alloc) {
            ggml_gallocr_free(alloc);
            alloc = nullptr;
        }
        owner_ctx = nullptr;
        backend = nullptr;
    }
};

struct DeepSeek4LayerRangeScratch {
    const ggml_context * owner_ctx = nullptr;
    int n_tokens = 0;
    int n_embd = 0;
    int n_hc = 0;
    int n_expert_used = 0;
    std::vector<float> cur;
    std::vector<float> ffn_working;
    std::vector<float> hc_post;
    std::vector<float> hc_comb;
    std::vector<float> next_hc;
    std::vector<float> attn_out_host;
    std::vector<float> ffn_out_host;
    std::vector<float> final_embd;
    std::vector<int32_t> hash_expert_ids;

    void clear() {
        *this = {};
    }

    void ensure(const ggml_context * ctx,
                int tokens,
                int embd,
                int hc,
                int expert_used) {
        owner_ctx = ctx;
        n_tokens = tokens;
        n_embd = embd;
        n_hc = hc;
        n_expert_used = expert_used;
        const size_t embd_count = (size_t) tokens * (size_t) embd;
        const size_t hc_count = embd_count * (size_t) hc;
        cur.resize(embd_count);
        ffn_working.resize(embd_count);
        hc_post.resize((size_t) tokens * (size_t) hc);
        hc_comb.resize((size_t) tokens * (size_t) hc * (size_t) hc);
        next_hc.resize(hc_count);
        attn_out_host.resize(embd_count);
        ffn_out_host.resize(embd_count);
        final_embd.resize(embd_count);
        hash_expert_ids.resize((size_t) tokens * (size_t) expert_used);
    }
};

static bool build_cached_decode_ffn_graph(
        DeepSeek4CachedDecodeFfnGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int layer_idx,
        int n_tokens,
        bool hash_routed) {
    out.free();

    const size_t lora_extra = ds4_lora_extra_nodes_layer(w, L);
    const size_t ctx_size = 16 * 1024 * 1024 + lora_extra * ggml_tensor_overhead() * 4;
    ggml_init_params params{};
    params.mem_size = ctx_size;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = ggml_init(params);
    if (!out.sg.ctx) {
        return false;
    }

    out.sg.inp_embed = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_embd, n_tokens);
    ggml_set_input(out.sg.inp_embed);
    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 2048 + lora_extra, false);

    ggml_tensor * ffn_normed = build_rms_norm(out.sg.ctx, out.sg.inp_embed, L.ffn_norm, w.rms_eps);
    ggml_tensor * ffn_out = nullptr;
    if (hash_routed) {
        const int n_used = ds4_effective_expert_count(w);
        out.hash_ids = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_I32, n_used, n_tokens);
        ggml_set_input(out.hash_ids);

        ggml_tensor * shared_out = build_shared_ffn(out.sg.ctx, ffn_normed, w, L);
        ggml_tensor * logits = lora_mul_mat(out.sg.ctx, w.lora.get(), L.ffn_gate_inp, ffn_normed);
        ggml_tensor * probs = ggml_sqrt(out.sg.ctx, ggml_softplus(out.sg.ctx, logits));

        const int n_ff_exp = w.n_ff_exp;
        ggml_tensor * cur_3d = ggml_reshape_3d(out.sg.ctx, ffn_normed, w.n_embd, 1, n_tokens);
        ggml_tensor * gate_e = ggml_mul_mat_id(out.sg.ctx, L.ffn_gate_exps, cur_3d, out.hash_ids);
        ggml_tensor * up_e = ggml_mul_mat_id(out.sg.ctx, L.ffn_up_exps, cur_3d, out.hash_ids);
        ggml_mul_mat_set_mixed_mmq(gate_e, w.mixed_mmq_policy);
        ggml_mul_mat_set_mixed_mmq(up_e, w.mixed_mmq_policy);
        gate_e = lora_apply_id(out.sg.ctx, w.lora.get(), L.ffn_gate_exps, cur_3d, out.hash_ids, gate_e);
        up_e = lora_apply_id(out.sg.ctx, w.lora.get(), L.ffn_up_exps, cur_3d, out.hash_ids, up_e);
        gate_e = ggml_reshape_3d(out.sg.ctx, gate_e, n_ff_exp, n_used, n_tokens);
        up_e = ggml_reshape_3d(out.sg.ctx, up_e, n_ff_exp, n_used, n_tokens);
        ggml_tensor * mid_e = build_clamped_swiglu(out.sg.ctx, gate_e, up_e, w.swiglu_clamp_exp);
        ggml_tensor * down_e = ggml_mul_mat_id(out.sg.ctx, L.ffn_down_exps, mid_e, out.hash_ids);
        ggml_mul_mat_set_mixed_mmq(down_e, w.mixed_mmq_policy);
        down_e = lora_apply_id(out.sg.ctx, w.lora.get(), L.ffn_down_exps, mid_e, out.hash_ids, down_e);
        down_e = ggml_reshape_3d(out.sg.ctx, down_e, w.n_embd, n_used, n_tokens);

        ggml_tensor * probs_3d = ggml_reshape_3d(out.sg.ctx, probs, 1, w.n_expert, n_tokens);
        ggml_tensor * weights = ggml_get_rows(out.sg.ctx, probs_3d, out.hash_ids);
        weights = ggml_reshape_2d(out.sg.ctx, weights, n_used, n_tokens);
        ggml_tensor * w_sum = ggml_sum_rows(out.sg.ctx, weights);
        w_sum = ggml_clamp(out.sg.ctx, w_sum, 6.103515625e-5f, INFINITY);
        weights = ggml_div(out.sg.ctx, weights, w_sum);
        if (w.expert_weight_scale != 1.0f) {
            weights = ggml_scale(out.sg.ctx, weights, w.expert_weight_scale);
        }

        if (ds4_moe_fused_combine_enabled()) {
            ffn_out = ggml_ds4_moe_fused_combine_shared(out.sg.ctx, down_e, weights, shared_out);
        } else {
            ggml_tensor * weights_3d = ggml_reshape_3d(out.sg.ctx, weights, 1, n_used, n_tokens);
            ggml_tensor * routed_out = ggml_mul(out.sg.ctx, down_e, weights_3d);
            routed_out = ggml_cont(
                out.sg.ctx, ggml_permute(out.sg.ctx, routed_out, 1, 0, 2, 3));
            routed_out = ggml_sum_rows(out.sg.ctx, routed_out);
            routed_out = ggml_reshape_2d(out.sg.ctx, routed_out, w.n_embd, n_tokens);

            ffn_out = ggml_add(out.sg.ctx, shared_out, routed_out);
        }
    } else {
        ffn_out = build_moe_ffn(out.sg.ctx, ffn_normed, w, L, layer_idx, n_tokens);
    }

    if (!ffn_out) {
        out.free();
        return false;
    }

    out.sg.hidden_states = ffn_out;
    ggml_set_output(out.sg.hidden_states);
    ggml_build_forward_expand(out.sg.gf, out.sg.hidden_states);

    out.sg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(out.sg.alloc, out.sg.gf)) {
        out.free();
        return false;
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    out.layer_idx = layer_idx;
    out.n_tokens = n_tokens;
    out.n_expert_used = ds4_effective_expert_count(w);
    out.hash_routed = hash_routed;
    return true;
}

static bool build_cached_decode_output_graph(
        DeepSeek4CachedDecodeOutputGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        int n_tokens) {
    out.free();

    const size_t lora_extra = lora_extra_graph_nodes_for(w.lora.get(), w.output);
    const size_t ctx_size = 16 * 1024 * 1024 + lora_extra * ggml_tensor_overhead() * 4;
    ggml_init_params params{};
    params.mem_size = ctx_size;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = ggml_init(params);
    if (!out.sg.ctx) {
        return false;
    }

    out.sg.hidden_input = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_embd, n_tokens);
    ggml_set_input(out.sg.hidden_input);
    ggml_tensor * normed = build_rms_norm(out.sg.ctx, out.sg.hidden_input, w.out_norm, w.rms_eps);
    out.sg.logits = lora_mul_mat(out.sg.ctx, w.lora.get(), w.output, normed);
    ggml_set_output(out.sg.logits);
    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 1024 + lora_extra, false);
    ggml_build_forward_expand(out.sg.gf, out.sg.logits);

    out.sg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(out.sg.alloc, out.sg.gf)) {
        out.free();
        return false;
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    out.n_tokens = n_tokens;
    return true;
}

// ─── Helper: RMSNorm ────────────────────────────────────────────────────

static ggml_tensor * build_rms_norm(ggml_context * ctx, ggml_tensor * x,
                                     ggml_tensor * weight, float eps) {
    return detail::build_rms_norm(ctx, x, weight, eps);
}

// ─── Helper: Clamped SwiGLU ─────────────────────────────────────────────

static ggml_tensor * build_clamped_swiglu(ggml_context * ctx,
                                           ggml_tensor * gate,
                                           ggml_tensor * up,
                                           float clamp) {
    return ggml_swiglu_ds4_split(ctx, gate, up, clamp);
}

static ggml_tensor * ds4_cast_if_needed(
        ggml_context * ctx,
        ggml_tensor * x,
        ggml_type type) {
    return x->type == type ? x : ggml_cast(ctx, x, type);
}

// ─── Helper: Partial RoPE (tail rotation) ───────────────────────────────
// DS4 applies RoPE only to the last n_rot dimensions of each head.
// DS4 rotates the tail n_rot dims of each head with sequential pairs
// (GGML_ROPE_TYPE_NORMAL). GGML_ROPE_TYPE_TAIL rotates the last n_dims in
// place and passes the head through, so this is one launch instead of two
// contiguity copies, a rotation, and a concat; every rotated element sees the
// same angle it saw in the extracted tail tensor (theta and the YaRN
// correction still derive from n_rot), so the result is bit-identical.
static ggml_tensor * build_tail_rope_3d(ggml_context * ctx,
                                         ggml_tensor * x,
                                         ggml_tensor * pos,
                                         int n_rot,
                                         int head_dim,
                                         int n_heads,
                                         int n_tokens,
                                         float freq_base,
                                         float freq_scale,
                                         float ext_factor,
                                         float attn_factor,
                                         float beta_fast,
                                         float beta_slow,
                                         int n_ctx_orig) {
    GGML_ASSERT(x->ne[0] == head_dim && x->ne[1] == n_heads && x->ne[2] == n_tokens);
    return ggml_rope_ext(ctx, x, pos, nullptr,
                         n_rot, GGML_ROPE_TYPE_NORMAL | GGML_ROPE_TYPE_TAIL, n_ctx_orig,
                         freq_base, freq_scale,
                         ext_factor, attn_factor, beta_fast, beta_slow);
}

// For KV (single head): x is [head_dim, n_tokens]
static ggml_tensor * build_tail_rope_2d(ggml_context * ctx,
                                         ggml_tensor * x,
                                         ggml_tensor * pos,
                                         int n_rot,
                                         int head_dim,
                                         int n_tokens,
                                         float freq_base,
                                         float freq_scale,
                                         float ext_factor,
                                         float attn_factor,
                                         float beta_fast,
                                         float beta_slow,
                                         int n_ctx_orig) {
    // Reshape to 3D with n_heads=1 for the shared rope function
    ggml_tensor * x3d = ggml_reshape_3d(ctx, x, head_dim, 1, n_tokens);
    ggml_tensor * result = build_tail_rope_3d(ctx, x3d, pos, n_rot, head_dim, 1, n_tokens,
                                              freq_base, freq_scale, ext_factor, attn_factor,
                                              beta_fast, beta_slow, n_ctx_orig);
    return ggml_reshape_2d(ctx, result, head_dim, n_tokens);
}

// ─── KV Compressor Step ────────────────────────────────────────────────

int deepseek4_safe_compressor_batch_tokens(const DeepSeek4Weights & w,
                                           int kv_start,
                                           int n_tokens) {
    if (n_tokens <= 0) return 0;
    int safe = n_tokens;
    for (uint32_t raw_ratio : w.compress_ratios) {
        const int ratio = (int) raw_ratio;
        // Ratio 1 emits one latent per token and keeps no pooling state, so
        // it has no boundary; treating it as one would force one-token batches.
        if (ratio <= 1) continue;
        int pos_mod = kv_start % ratio;
        if (pos_mod < 0) pos_mod += ratio;
        safe = std::min(safe, ratio - pos_mod);
    }
    return std::max(1, safe);
}

// Row of a compressor state a token at `pos` writes: ratio 4 keeps the
// previous window in rows 0..3 and the current one in rows 4..7, other
// ratios hold only the current window.
static int64_t ds4_compressor_state_row(int ratio, int pos) {
    return (ratio == 4 ? ratio : 0) + pos % ratio;
}

// Advance the compressed-row counters of layer `il` to cover `next_pos`
// tokens. Only the owner of the rows counts them (readers of a shared cache
// own none and reach the source through ds4_comp_cache()); index rows
// advance with the compressed rows wherever the layer has them.
static void ds4_advance_comp_counters(const DeepSeek4Weights & w,
                                      int il,
                                      DeepSeek4LayerCache & lc,
                                      int next_pos) {
    const int ratio = (int) w.compress_ratios[(size_t) il];
    if (ratio <= 0 || !deepseek4_is_kv_source(w, il)) return;
    lc.n_comp = std::max(lc.n_comp, next_pos / ratio);
    if (lc.index_comp_kv) {
        lc.n_index_comp = std::max(lc.n_index_comp, next_pos / ratio);
    }
}

static void ds4_advance_comp_counters(const DeepSeek4Weights & w,
                                      DeepSeek4Cache & cache,
                                      int il,
                                      int next_pos) {
    ds4_advance_comp_counters(w, il, cache.layers[(size_t) il], next_pos);
}

// Compressed rows a lane may treat as already published. With shared caches a
// kv source publishes rows for later tokens of the same step before its
// readers run, so every layer derives visibility from its own query position
// (model.py: compress_len = (pos + 1) // ratio) instead.
static int ds4_committed_comp_rows(const DeepSeek4Weights & w, int n_committed) {
    return w.shared_comp_cache ? 0 : n_committed;
}

// Build an exact multi-token compressor update for prefill. Complete windows
// are pooled as one batched tensor, so a 2K ubatch does not create hundreds of
// serial softmax subgraphs. The state is assembled functionally from an
// initial snapshot and written back once, avoiding persistent-buffer races.
// Ratio 4 pools overlapping windows; other ratios (128, and V4.1's ratio 2,
// which has no APE) pool disjoint ones. `latent_index` also writes the index
// key of every pooled row from its pre-RoPE latent (V4.1 index sources).
static bool build_compressor_prefill(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * cur_all,
        ggml_tensor * ape,
        ggml_tensor * kv_proj,
        ggml_tensor * gate_proj,
        ggml_tensor * norm_weight,
        DeepSeek4CompressorState & state,
        ggml_tensor * comp_cache,
        int ratio,
        int head_dim,
        int kv_start,
        int n_tokens,
        int n_rot,
        float rms_eps,
        float compress_rope_freq_base,
        float rope_scale_factor,
        float rope_yarn_beta_fast,
        float rope_yarn_beta_slow,
        int rope_orig_ctx,
        std::vector<DeepSeek4I64ArrayBinding> & i64_array_inputs,
        std::vector<DeepSeek4I32ArrayBinding> & i32_array_inputs,
        ggml_tensor ** comp_cache_source_out,
        bool indexer_qat,
        const DeepSeek4Layer * latent_index = nullptr,
        ggml_tensor * index_cache = nullptr,
        ggml_tensor ** index_cache_source_out = nullptr,
        const LoraWeights * lora = nullptr) {
    if (!cur_all || n_tokens <= 1 ||
        n_tokens > DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS ||
        ratio < 2 || (ratio == 4 && !ape)) {
        return false;
    }

    const int coff = ratio == 4 ? 2 : 1;
    const int comp_width = coff * head_dim;
    const int n_state_rows = ratio == 4 ? 2 * ratio : ratio;

    struct Pair {
        ggml_tensor * kv = nullptr;
        ggml_tensor * score = nullptr;
    };

    auto view_cols = [&](ggml_tensor * src, int width, int first, int count) {
        GGML_ASSERT(src && count > 0);
        return ggml_cont(ctx, ggml_view_2d(ctx, src, width, count, src->nb[1],
                                           (size_t) first * src->nb[1]));
    };
    auto view_pair_cols = [&](const Pair & src, int first, int count) {
        return Pair { view_cols(src.kv, comp_width, first, count),
                      view_cols(src.score, comp_width, first, count) };
    };
    auto concat_tensors = [&](const std::vector<ggml_tensor *> & parts) {
        GGML_ASSERT(!parts.empty());
        ggml_tensor * out = parts[0];
        for (size_t i = 1; i < parts.size(); ++i) {
            out = ggml_concat(ctx, out, parts[i], 1);
        }
        return ggml_cont(ctx, out);
    };
    auto concat_pairs = [&](const std::vector<Pair> & parts) {
        std::vector<ggml_tensor *> kv_parts;
        std::vector<ggml_tensor *> score_parts;
        kv_parts.reserve(parts.size());
        score_parts.reserve(parts.size());
        for (const Pair & part : parts) {
            kv_parts.push_back(part.kv);
            score_parts.push_back(part.score);
        }
        return Pair { concat_tensors(kv_parts), concat_tensors(score_parts) };
    };
    auto replace_span = [&](const Pair & base,
                            int first,
                            const Pair & replacement,
                            int count,
                            int width) {
        std::vector<Pair> parts;
        if (first > 0) parts.push_back(view_pair_cols(base, 0, first));
        parts.push_back(replacement);
        if (first + count < width) {
            parts.push_back(view_pair_cols(base, first + count, width - first - count));
        }
        return concat_pairs(parts);
    };

    // Project the entire chunk once and add the position-addressed APE score.
    Pair projected;
    projected.kv = lora_mul_mat(ctx, lora, kv_proj, cur_all);
    projected.score = lora_mul_mat(ctx, lora, gate_proj, cur_all);
    if (ape) {
        ggml_tensor * ape_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(ape_rows);
        std::vector<int32_t> ape_values((size_t) n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            ape_values[(size_t) i] = (kv_start + i) % ratio;
        }
        i32_array_inputs.push_back({ape_rows, std::move(ape_values)});
        ggml_tensor * ape_cols = ggml_get_rows(ctx, ape, ape_rows);
        projected.score = ggml_add(ctx, projected.score,
                                   ds4_cast_if_needed(ctx, ape_cols, GGML_TYPE_F32));
    }

    // Snapshot before the single writeback.  Both compressor output and final
    // state depend on these copies, forcing reads to complete before mutation.
    Pair initial { ggml_cont(ctx, state.state_kv),
                   ggml_cont(ctx, state.state_score) };
    ggml_build_forward_expand(gf, initial.kv);
    ggml_build_forward_expand(gf, initial.score);

    ggml_tensor * pooled_batch = nullptr;
    std::vector<int64_t> comp_rows;
    std::vector<int32_t> comp_positions;

    auto pool_groups = [&](ggml_tensor * values_kv,
                           ggml_tensor * values_score,
                           int rows,
                           int groups) {
        GGML_ASSERT(values_kv && values_score && rows > 0 && groups > 0);
        ggml_tensor * kv3 = ggml_reshape_3d(ctx, values_kv,
                                            head_dim, rows, groups);
        ggml_tensor * score3 = ggml_reshape_3d(ctx, values_score,
                                               head_dim, rows, groups);
        ggml_tensor * score_t = ggml_cont(
            ctx, ggml_permute(ctx, score3, 1, 0, 2, 3));
        ggml_tensor * kv_t = ggml_cont(
            ctx, ggml_permute(ctx, kv3, 1, 0, 2, 3));
        ggml_tensor * probs_t = ggml_soft_max(ctx, score_t);
        ggml_tensor * weighted_t = ggml_mul(ctx, probs_t, kv_t);
        ggml_tensor * pooled_sum = ggml_sum_rows(ctx, weighted_t);
        ggml_tensor * pooled = ggml_reshape_2d(
            ctx, ggml_cont(ctx, pooled_sum), head_dim, groups);
        pooled = ggml_cont(ctx, pooled);
        pooled = build_rms_norm(ctx, pooled, norm_weight, rms_eps);
        return ggml_reshape_2d(ctx, pooled, head_dim, groups);
    };

    Pair final_state;
    if (ratio == 4) {
        const int pos_mod = kv_start % ratio;
        const int first_count = std::min(ratio - pos_mod, n_tokens);
        int consumed = 0;
        std::vector<Pair> complete_parts;

        if (n_tokens >= ratio - pos_mod) {
            Pair current = view_pair_cols(initial, ratio, ratio);
            Pair first_span = view_pair_cols(projected, 0, first_count);
            complete_parts.push_back(replace_span(
                current, pos_mod, first_span, first_count, ratio));
            consumed = first_count;

            const int complete_tail = ((n_tokens - consumed) / ratio) * ratio;
            if (complete_tail > 0) {
                complete_parts.push_back(view_pair_cols(
                    projected, consumed, complete_tail));
                consumed += complete_tail;
            }
        }

        if (complete_parts.empty()) {
            Pair prev = view_pair_cols(initial, 0, ratio);
            Pair current = view_pair_cols(initial, ratio, ratio);
            current = replace_span(current, pos_mod, projected,
                                   n_tokens, ratio);
            final_state = concat_pairs({prev, current});
        } else {
            Pair complete = concat_pairs(complete_parts);
            const int groups = (int) complete.kv->ne[1] / ratio;
            GGML_ASSERT(groups > 0);

            Pair previous = view_pair_cols(initial, 0, ratio);
            if (groups > 1) {
                previous = concat_pairs({
                    previous,
                    view_pair_cols(complete, 0, (groups - 1) * ratio),
                });
            }

            auto select_half = [&](ggml_tensor * src, int half) {
                ggml_tensor * src3 = ggml_reshape_3d(
                    ctx, src, comp_width, ratio, groups);
                return ggml_cont(ctx, ggml_view_3d(
                    ctx, src3, head_dim, ratio, groups,
                    src3->nb[1], src3->nb[2],
                    (size_t) half * head_dim * src3->nb[0]));
            };
            ggml_tensor * selected_kv = ggml_concat(
                ctx, select_half(previous.kv, 0),
                select_half(complete.kv, 1), 1);
            ggml_tensor * selected_score = ggml_concat(
                ctx, select_half(previous.score, 0),
                select_half(complete.score, 1), 1);
            pooled_batch = pool_groups(
                ggml_cont(ctx, selected_kv),
                ggml_cont(ctx, selected_score), 2 * ratio, groups);

            const int first_boundary = kv_start + first_count - 1;
            for (int g = 0; g < groups; ++g) {
                const int boundary = first_boundary + g * ratio;
                const int64_t comp_row = boundary / ratio;
                GGML_ASSERT(comp_row >= 0 && comp_row < comp_cache->ne[1]);
                comp_rows.push_back(comp_row);
                comp_positions.push_back(boundary + 1 - ratio);
            }

            Pair last_complete = view_pair_cols(
                complete, (groups - 1) * ratio, ratio);
            Pair current = last_complete;
            const int tail = n_tokens - consumed;
            if (tail > 0) {
                current = replace_span(
                    current, 0, view_pair_cols(projected, consumed, tail),
                    tail, ratio);
            }
            final_state = concat_pairs({last_complete, current});
        }
    } else {
        const int pos_mod = kv_start % ratio;
        const int to_boundary = ratio - pos_mod;
        if (n_tokens < to_boundary) {
            final_state = replace_span(initial, pos_mod, projected, n_tokens, ratio);
        } else {
            std::vector<Pair> first_parts;
            if (pos_mod > 0) {
                first_parts.push_back(view_pair_cols(initial, 0, pos_mod));
            }
            first_parts.push_back(view_pair_cols(projected, 0, to_boundary));
            Pair first_complete = concat_pairs(first_parts);

            int consumed = to_boundary;
            const int complete_tail = ((n_tokens - consumed) / ratio) * ratio;
            Pair complete = first_complete;
            if (complete_tail > 0) {
                complete = concat_pairs({
                    first_complete,
                    view_pair_cols(projected, consumed, complete_tail),
                });
                consumed += complete_tail;
            }
            const int groups = (int) complete.kv->ne[1] / ratio;
            pooled_batch = pool_groups(complete.kv, complete.score,
                                       ratio, groups);
            const int first_boundary = kv_start + to_boundary - 1;
            for (int g = 0; g < groups; ++g) {
                const int boundary = first_boundary + g * ratio;
                const int64_t comp_row = boundary / ratio;
                GGML_ASSERT(comp_row >= 0 && comp_row < comp_cache->ne[1]);
                comp_rows.push_back(comp_row);
                comp_positions.push_back(boundary + 1 - ratio);
            }

            Pair last_complete = view_pair_cols(
                complete, (groups - 1) * ratio, ratio);
            const int tail = n_tokens - consumed;
            if (tail > 0) {
                final_state = replace_span(
                    last_complete, 0,
                    view_pair_cols(projected, consumed, tail), tail, ratio);
            } else {
                final_state = last_complete;
            }
        }
    }

    // Persist the exact sequential state using unique row indices.
    ggml_tensor * state_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_state_rows);
    ggml_set_input(state_rows);
    std::vector<int64_t> state_row_values((size_t) n_state_rows);
    for (int i = 0; i < n_state_rows; ++i) state_row_values[(size_t) i] = i;
    i64_array_inputs.push_back({state_rows, std::move(state_row_values)});
    final_state.kv = ggml_cont(ctx, final_state.kv);
    final_state.score = ggml_cont(ctx, final_state.score);
    ggml_tensor * state_kv_source = ggml_set_rows(ctx, state.state_kv,
                                                   final_state.kv, state_rows);
    ggml_tensor * state_score_source = ggml_set_rows(ctx, state.state_score,
                                                      final_state.score, state_rows);
    ggml_build_forward_expand(gf, state_kv_source);
    ggml_build_forward_expand(gf, state_score_source);

    ggml_tensor * comp_cache_source = comp_cache;
    if (pooled_batch) {
        ggml_tensor * pooled = pooled_batch;
        const int n_pooled = (int) comp_positions.size();
        ggml_tensor * comp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,
                                                    n_pooled);
        ggml_set_input(comp_pos);
        i32_array_inputs.push_back({comp_pos, std::move(comp_positions)});

        const float rope_scale = rope_scale_factor > 0.0f
            ? (1.0f / rope_scale_factor) : 1.0f;
        float rope_attn = 1.0f;
        if (rope_scale > 0.0f) {
            rope_attn /= (1.0f + 0.1f * logf(1.0f / rope_scale));
        }
        ggml_tensor * index_key = nullptr;
        if (latent_index && latent_index->indexer_k &&
            latent_index->indexer_k_norm && index_cache) {
            const int index_dim = (int) index_cache->ne[0];
            index_key = lora_mul_mat(ctx, lora, latent_index->indexer_k, pooled);
            index_key = build_rms_norm(ctx, index_key,
                                       latent_index->indexer_k_norm, rms_eps);
            index_key = build_tail_rope_2d(ctx, index_key, comp_pos, n_rot,
                                           index_dim, n_pooled,
                                           compress_rope_freq_base, rope_scale,
                                           1.0f, rope_attn,
                                           rope_yarn_beta_fast,
                                           rope_yarn_beta_slow, rope_orig_ctx);
            index_key = ggml_ds4_indexer_qat_plain(ctx, ggml_cont(ctx, index_key));
        }
        pooled = build_tail_rope_2d(ctx, pooled, comp_pos, n_rot, head_dim,
                                    n_pooled,
                                    compress_rope_freq_base, rope_scale,
                                    1.0f, rope_attn,
                                    rope_yarn_beta_fast, rope_yarn_beta_slow,
                                    rope_orig_ctx);
        pooled = ggml_cont(ctx, pooled);
        if (indexer_qat) {
            pooled = ggml_ds4_indexer_qat(ctx, pooled);
        }

        ggml_tensor * comp_row_tensor = ggml_new_tensor_1d(
            ctx, GGML_TYPE_I64, (int64_t) comp_rows.size());
        ggml_set_input(comp_row_tensor);
        i64_array_inputs.push_back({comp_row_tensor, std::move(comp_rows)});
        comp_cache_source = ggml_set_rows(ctx, comp_cache, pooled, comp_row_tensor);
        ggml_build_forward_expand(gf, comp_cache_source);
        if (index_key) {
            ggml_tensor * index_source = ggml_set_rows(
                ctx, index_cache, ggml_cont(ctx, index_key), comp_row_tensor);
            ggml_build_forward_expand(gf, index_source);
            if (index_cache_source_out) *index_cache_source_out = index_source;
        }
    }
    if (comp_cache_source_out) *comp_cache_source_out = comp_cache_source;
    return true;
}

static void build_compressor_step(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * cur_last,      // [n_embd, 1]
        ggml_tensor * ape,
        ggml_tensor * kv_proj,
        ggml_tensor * gate_proj,
        ggml_tensor * norm_weight,
        DeepSeek4CompressorState & state,
        ggml_tensor * comp_cache,
        int ratio,
        int head_dim,
        int token_pos,
        int n_rot,
        float rms_eps,
        float compress_rope_freq_base,
        float rope_scale_factor,
        float rope_yarn_beta_fast,
        float rope_yarn_beta_slow,
        int rope_orig_ctx,
        ggml_tensor * ape_row_inp,
        ggml_tensor * state_rows_inp,
        ggml_tensor * comp_rows_inp,
        ggml_tensor * comp_pos_inp,
        std::vector<DeepSeek4I64ArrayBinding> & i64_array_inputs,
        std::vector<DeepSeek4I32ArrayBinding> & i32_array_inputs,
        ggml_tensor ** comp_cache_source_out = nullptr,
        ggml_tensor * flush_rows_inp = nullptr,
        ggml_tensor * cur_all = nullptr,
        int n_tokens_all = 1,
        int kv_start_all = -1,
        bool indexer_qat = false,
        ggml_tensor ** current_comp_out = nullptr,
        bool paged_physical_row = false,
        ggml_tensor * prepared_kv = nullptr,
        ggml_tensor * prepared_score = nullptr,
        ggml_tensor ** first_prev_kv_src_out = nullptr,
        ggml_tensor ** first_prev_kv_dst_out = nullptr,
        ggml_tensor ** first_prev_score_src_out = nullptr,
        ggml_tensor ** first_prev_score_dst_out = nullptr,
        const DeepSeek4Layer * latent_index = nullptr,   // index keys from the pre-RoPE latent (V4.1)
        ggml_tensor * index_cache = nullptr,             // ... written here, one row per compressed row
        ggml_tensor ** index_cache_source_out = nullptr,
        const LoraWeights * lora = nullptr,
        bool force_pool = false) {
    if (!gf || !cur_last || !kv_proj || !norm_weight || !comp_cache || ratio <= 0) {
        return;
    }
    // V4 (ratio 4/128) pools with a gate and an APE; V4.1 ratio 2 pools with a
    // gate and no APE; V4.1 ratio 1 is a plain per-token projection.
    if (ratio > 1 && (!gate_proj || !state.state_kv || !state.state_score)) return;
    if (ratio == 4 && !ape) return;

    if (ratio == 1) {
        // V4.1 ratio-1 kv source (model.py Compressor.forward, ratio == 1):
        // latent = rms_norm(wkv · x) per token, no gate, no state. A token is
        // its own group, so RoPE at its own position and row = position. The
        // index key is taken from the latent before RoPE (Indexer.forward).
        const bool multi = cur_all != nullptr && n_tokens_all > 1 && kv_start_all >= 0;
        const int n_emit = multi ? n_tokens_all : 1;
        ggml_tensor * latent = (!multi && prepared_kv)
            ? prepared_kv
            : lora_mul_mat(ctx, lora, kv_proj, multi ? cur_all : cur_last);   // [head_dim, n_emit]
        latent = build_rms_norm(ctx, latent, norm_weight, rms_eps);
        ggml_tensor * pos = comp_pos_inp;
        if (pos && ggml_nelements(pos) > n_emit) pos = ggml_view_1d(ctx, pos, n_emit, 0);
        if (!pos || ggml_nelements(pos) != n_emit) {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_emit);
            ggml_set_input(pos);
            std::vector<int32_t> vals((size_t) n_emit);
            for (int i = 0; i < n_emit; ++i) vals[(size_t) i] = multi ? kv_start_all + i : token_pos;
            i32_array_inputs.push_back({pos, std::move(vals)});
        }
        const float r1_rope_scale = rope_scale_factor > 0.0f ? (1.0f / rope_scale_factor) : 1.0f;
        float r1_rope_attn = 1.0f;
        if (r1_rope_scale > 0.0f) r1_rope_attn /= (1.0f + 0.1f * logf(1.0f / r1_rope_scale));
        ggml_tensor * index_key = nullptr;
        if (latent_index && latent_index->indexer_k && latent_index->indexer_k_norm && index_cache) {
            const int index_dim = (int) index_cache->ne[0];
            index_key = lora_mul_mat(ctx, lora, latent_index->indexer_k, latent);
            index_key = build_rms_norm(ctx, index_key, latent_index->indexer_k_norm, rms_eps);
            index_key = build_tail_rope_2d(ctx, index_key, pos, n_rot, index_dim, n_emit,
                                           compress_rope_freq_base, r1_rope_scale, 1.0f, r1_rope_attn,
                                           rope_yarn_beta_fast, rope_yarn_beta_slow, rope_orig_ctx);
            index_key = ggml_ds4_indexer_qat_plain(ctx, ggml_cont(ctx, index_key));
        }
        latent = build_tail_rope_2d(ctx, latent, pos, n_rot, head_dim, n_emit,
                                    compress_rope_freq_base, r1_rope_scale, 1.0f, r1_rope_attn,
                                    rope_yarn_beta_fast, rope_yarn_beta_slow, rope_orig_ctx);
        if (current_comp_out) {
            *current_comp_out = multi
                ? ggml_view_2d(ctx, latent, head_dim, 1, latent->nb[1], (size_t) (n_emit - 1) * latent->nb[1])
                : latent;
        }
        const int first_row = multi ? kv_start_all : token_pos;
        if (!(comp_rows_inp && paged_physical_row) && first_row + n_emit > (int) comp_cache->ne[1]) return;
        auto write_rows = [&](ggml_tensor * cache, ggml_tensor * values, ggml_tensor ** source_out) {
            if (!cache || !values) return;
            ggml_tensor * source = cache;
            if (comp_rows_inp) {
                ggml_tensor * rows = comp_rows_inp;
                if (ggml_nelements(rows) > n_emit) rows = ggml_view_1d(ctx, rows, n_emit, 0);
                source = ggml_set_rows(ctx, cache, values, rows);
                ggml_build_forward_expand(gf, source);
            } else {
                ggml_tensor * slot = ggml_view_2d(ctx, cache, cache->ne[0], n_emit, cache->nb[1],
                                                  (size_t) first_row * cache->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_cast(ctx, values, cache->type), slot));
            }
            if (source_out) *source_out = source;
        };
        write_rows(comp_cache, latent, comp_cache_source_out);
        write_rows(index_cache, index_key, index_cache_source_out);
        return;
    }

    // Multi-token speculative verification uses the boundary-split path below.
    // The layer-major prefill scheduler only enters here for wider batches.
    if (cur_all && n_tokens_all > 4 && !state_rows_inp && kv_start_all >= 0 &&
        build_compressor_prefill(ctx, gf, cur_all, ape, kv_proj, gate_proj,
                                 norm_weight, state, comp_cache, ratio, head_dim,
                                 kv_start_all, n_tokens_all, n_rot, rms_eps,
                                 compress_rope_freq_base, rope_scale_factor,
                                 rope_yarn_beta_fast, rope_yarn_beta_slow,
                                 rope_orig_ctx, i64_array_inputs,
                                 i32_array_inputs, comp_cache_source_out,
                                 indexer_qat, latent_index, index_cache,
                                 index_cache_source_out, lora)) {
        return;
    }

    // DS4 compression: internal width = coff * head_dim (2x for ratio-4, 1x for ratio-128)
    const int coff = (ratio == 4) ? 2 : 1;
    const int comp_width = coff * head_dim;
    const int pos_mod = token_pos % ratio;
    // For ratio-4: write into second half of state (rows ratio..2*ratio-1)
    const int row = (ratio == 4) ? (ratio + pos_mod) : pos_mod;

    // Gathered lanes may share the token-independent projections. State
    // writes, pooling and rotation below still execute in lane order.
    ggml_tensor * kv_cur = prepared_kv ? prepared_kv : lora_mul_mat(ctx, lora, kv_proj, cur_last);
    ggml_tensor * sc_cur = prepared_score ? prepared_score : lora_mul_mat(ctx, lora, gate_proj, cur_last);
    ggml_tensor * state_kv_source = state.state_kv;
    ggml_tensor * state_score_source = state.state_score;
    ggml_tensor * comp_cache_source = comp_cache;

    // Causal-batch verify: every token's contribution lands in its
    // position-addressed state row. deepseek4_step_layer_range splits dynamic
    // batches at compressor boundaries, so the boundary can only be the last
    // token and no post-boundary write can precede pooling/rotation.
    const bool batched_state = (cur_all != nullptr && n_tokens_all > 1 &&
                                !state_rows_inp && kv_start_all >= 0);
    if (batched_state) {
        ggml_tensor * kv_all = lora_mul_mat(ctx, lora, kv_proj, cur_all);
        ggml_tensor * sc_all = lora_mul_mat(ctx, lora, gate_proj, cur_all);
        for (int ti = 0; ti < n_tokens_all; ti++) {
            const int pm_ti  = (kv_start_all + ti) % ratio;
            const int row_ti = (ratio == 4) ? (ratio + pm_ti) : pm_ti;
            ggml_tensor * kv_ti = ggml_view_2d(ctx, kv_all, comp_width, 1, kv_all->nb[1],
                                               (size_t) ti * kv_all->nb[1]);
            ggml_tensor * sc_ti = ggml_view_2d(ctx, sc_all, comp_width, 1, sc_all->nb[1],
                                               (size_t) ti * sc_all->nb[1]);
            if (ape) {
                ggml_tensor * ape_ti = ggml_view_2d(ctx, ape, comp_width, 1, ape->nb[1],
                                                    (size_t) pm_ti * ape->nb[1]);
                sc_ti = ggml_add(ctx, sc_ti, ggml_cast(ctx, ape_ti, GGML_TYPE_F32));
            }
            ggml_tensor * kv_slot_ti = ggml_view_2d(ctx, state.state_kv, comp_width, 1,
                                                    state.state_kv->nb[1],
                                                    (size_t) row_ti * state.state_kv->nb[1]);
            ggml_tensor * sc_slot_ti = ggml_view_2d(ctx, state.state_score, comp_width, 1,
                                                    state.state_score->nb[1],
                                                    (size_t) row_ti * state.state_score->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_cast(ctx, kv_ti, state.state_kv->type), kv_slot_ti));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, sc_ti, sc_slot_ti));
        }
    }

    const bool batched_rows = (state_rows_inp && cur_all != nullptr && n_tokens_all > 1);
    int batched_b = -1;          // boundary index within the batch (batched_rows)
    int batched_nB = 0;          // tokens after the boundary
    int batched_span_off = 0;
    ggml_tensor * batched_kv_all = nullptr;
    ggml_tensor * batched_sc_all = nullptr;
    ggml_tensor * ape_col = nullptr;
    if (!batched_rows && ape) {
        if (ape_row_inp) {
            ape_col = ggml_get_rows(ctx, ape, ape_row_inp);
            ape_col = ggml_reshape_2d(ctx, ape_col, comp_width, 1);
        } else {
            ape_col = ggml_view_2d(
                ctx, ape, comp_width, 1, ape->nb[1], (size_t)pos_mod * ape->nb[1]);
            ape_col = ggml_cast(ctx, ape_col, GGML_TYPE_F32);
        }
        sc_cur = ggml_add(ctx, sc_cur, ape_col);
    }

    if (batched_state) {
        // state rows already written above (batched)
    } else if (batched_rows) {
        // Fused verify: batched state writes with ONE boundary allowed at ANY
        // batch index b (q <= ratio keeps every pos_mod distinct). Graph order:
        // writes[0..b] -> pool(boundary, reads through span A) -> rotate
        // cur->prev (ratio-4) -> writes[b+1..]. The pooling and rotation code
        // below read state_*_source, which span A set.
        ggml_tensor * kv_all = lora_mul_mat(ctx, lora, kv_proj, cur_all);
        ggml_tensor * sc_all = lora_mul_mat(ctx, lora, gate_proj, cur_all);
        if (ape) {
            ggml_tensor * ape_cols = ggml_get_rows(ctx, ape, ape_row_inp);   // [comp_width, q]
            sc_all = ggml_add(ctx, sc_all, ape_cols);
        }
        for (int ti = 0; ti < n_tokens_all; ++ti) {
            if (((kv_start_all + ti + 1) % ratio) == 0) { batched_b = ti; break; }
        }
        const int nA = (batched_b >= 0) ? (batched_b + 1) : n_tokens_all;
        batched_nB = n_tokens_all - nA;
        auto write_span = [&](int off, int count, ggml_tensor ** kv_src, ggml_tensor ** sc_src) {
            if (count <= 0) return;
            ggml_tensor * kv_v = ggml_cont(ctx, ggml_view_2d(ctx, kv_all, comp_width, count,
                                           kv_all->nb[1], (size_t) off * kv_all->nb[1]));
            ggml_tensor * sc_v = ggml_cont(ctx, ggml_view_2d(ctx, sc_all, comp_width, count,
                                           sc_all->nb[1], (size_t) off * sc_all->nb[1]));
            ggml_tensor * rows_v = ggml_view_1d(ctx, state_rows_inp, count,
                                                (size_t) off * state_rows_inp->nb[0]);
            *kv_src = ggml_set_rows(ctx, state.state_kv, kv_v, rows_v);
            *sc_src = ggml_set_rows(ctx, state.state_score, sc_v, rows_v);
            ggml_build_forward_expand(gf, *kv_src);
            ggml_build_forward_expand(gf, *sc_src);
        };
        write_span(0, nA, &state_kv_source, &state_score_source);
        batched_kv_all = kv_all;
        batched_sc_all = sc_all;
        batched_span_off = nA;
    } else if (state_rows_inp) {
        state_kv_source = ggml_set_rows(ctx, state.state_kv, kv_cur, state_rows_inp);
        state_score_source = ggml_set_rows(ctx, state.state_score, sc_cur, state_rows_inp);
        ggml_build_forward_expand(gf, state_kv_source);
        ggml_build_forward_expand(gf, state_score_source);
    } else {
        ggml_tensor * kv_slot = ggml_view_2d(
            ctx, state.state_kv, comp_width, 1, state.state_kv->nb[1],
            (size_t)row * state.state_kv->nb[1]);
        ggml_tensor * sc_slot = ggml_view_2d(
            ctx, state.state_score, comp_width, 1, state.state_score->nb[1],
            (size_t)row * state.state_score->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, kv_cur, kv_slot));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, sc_cur, sc_slot));
    }

    if (batched_rows && batched_b < 0) {
        // State rows were written, but this batch did not complete a window.
        return;
    }
    if (!force_pool && !batched_rows && ((token_pos + 1) % ratio) != 0) {
        // Per-layer graphs only pool at flush boundaries.
        return;
    }

    // ── Pooling: per-dim softmax-weighted average across state rows ──
    // For ratio-128: straight per-dim softmax over all 128 rows
    // For ratio-4: interleaved across prev/current windows (complex, simplified here)
    //
    // state_kv: [comp_width, n_state_rows]
    // state_score: [comp_width, n_state_rows]
    // For ratio-128: n_state_rows = ratio = 128, all rows used directly
    // For ratio-4: n_state_rows = 2*ratio = 8 (prev 4 + current 4)
    //   Correct interleaving would select prev[j] and current[head_dim+j] alternately.
    //   Simplified: use all rows, take first head_dim of result.

    ggml_tensor * sv_kv = nullptr;
    ggml_tensor * sv_sc = nullptr;
    int n_state_rows = ratio;
    if (ratio == 4) {
        const size_t hi_off_kv = (size_t)ratio * state_kv_source->nb[1] +
                                 (size_t)head_dim * state_kv_source->nb[0];
        const size_t hi_off_sc = (size_t)ratio * state_score_source->nb[1] +
                                 (size_t)head_dim * state_score_source->nb[0];
        ggml_tensor * prev_kv = ggml_view_2d(ctx, state_kv_source, head_dim, ratio,
                                             state_kv_source->nb[1], 0);
        ggml_tensor * cur_kv_hi = ggml_view_2d(ctx, state_kv_source, head_dim, ratio,
                                               state_kv_source->nb[1], hi_off_kv);
        ggml_tensor * prev_sc = ggml_view_2d(ctx, state_score_source, head_dim, ratio,
                                             state_score_source->nb[1], 0);
        ggml_tensor * cur_sc_hi = ggml_view_2d(ctx, state_score_source, head_dim, ratio,
                                               state_score_source->nb[1], hi_off_sc);
        sv_kv = ggml_concat(ctx, prev_kv, cur_kv_hi, 1);
        sv_sc = ggml_concat(ctx, prev_sc, cur_sc_hi, 1);
        n_state_rows = 2 * ratio;
    } else {
        sv_kv = ggml_view_2d(ctx, state_kv_source, comp_width, n_state_rows,
                             state_kv_source->nb[1], 0);
        sv_sc = ggml_view_2d(ctx, state_score_source, comp_width, n_state_rows,
                             state_score_source->nb[1], 0);
    }
    // Transpose to [n_state_rows, comp_width] so softmax operates per-dimension
    ggml_tensor * sc_T = ggml_cont(ctx, ggml_transpose(ctx, sv_sc));
    ggml_tensor * kv_T = ggml_cont(ctx, ggml_transpose(ctx, sv_kv));
    // Softmax over ne[0] = n_state_rows for each of comp_width dims
    ggml_tensor * probs_T = ggml_soft_max(ctx, sc_T);
    // Element-wise: probs * kv
    ggml_tensor * weighted_T = ggml_mul(ctx, probs_T, kv_T);
    // Sum over ne[0] = n_state_rows → [1, comp_width]
    ggml_tensor * pooled_sum = ggml_sum_rows(ctx, weighted_T);
    ggml_tensor * pooled = ggml_reshape_1d(ctx, pooled_sum, head_dim);
    pooled = ggml_cont(ctx, pooled);
    pooled = build_rms_norm(ctx, pooled, norm_weight, rms_eps);
    pooled = ggml_reshape_2d(ctx, pooled, head_dim, 1);

    ggml_tensor * comp_pos = comp_pos_inp;
    if (comp_pos && ggml_nelements(comp_pos) > 1) {
        comp_pos = ggml_view_1d(ctx, comp_pos, 1, 0);
    }
    if (!comp_pos) {
        comp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(comp_pos);
        i32_array_inputs.push_back({comp_pos, {token_pos + 1 - ratio}});
    }
    const float rope_scale = rope_scale_factor > 0.0f ? (1.0f / rope_scale_factor) : 1.0f;
    float rope_attn = 1.0f;
    if (rope_scale > 0.0f) {
        rope_attn /= (1.0f + 0.1f * logf(1.0f / rope_scale));
    }
    // V4.1 index keys: from this pre-RoPE latent at kv sources that are index
    // sources, RoPE'd at the same group position (model.py Indexer.forward).
    ggml_tensor * index_key = nullptr;
    ggml_tensor * index_cache_source = index_cache;
    if (latent_index && latent_index->indexer_k && latent_index->indexer_k_norm && index_cache) {
        const int index_dim = (int) index_cache->ne[0];
        index_key = lora_mul_mat(ctx, lora, latent_index->indexer_k, pooled);
        index_key = build_rms_norm(ctx, index_key, latent_index->indexer_k_norm, rms_eps);
        index_key = build_tail_rope_2d(ctx, index_key, comp_pos, n_rot, index_dim, 1,
                                       compress_rope_freq_base, rope_scale, 1.0f, rope_attn,
                                       rope_yarn_beta_fast, rope_yarn_beta_slow, rope_orig_ctx);
        index_key = ggml_ds4_indexer_qat_plain(ctx, ggml_cont(ctx, index_key));
    }
    pooled = build_tail_rope_2d(ctx, pooled, comp_pos, n_rot, head_dim, 1,
                                compress_rope_freq_base, rope_scale, 1.0f, rope_attn,
                                rope_yarn_beta_fast, rope_yarn_beta_slow, rope_orig_ctx);
    if (indexer_qat) {
        pooled = ggml_ds4_indexer_qat(ctx, ggml_cont(ctx, pooled));
    }
    if (current_comp_out) {
        *current_comp_out = pooled;
    }

    ggml_tensor * pooled_f16 = ggml_cast(ctx, pooled, GGML_TYPE_F16);
    const int comp_row = token_pos / ratio;
    if ((!comp_rows_inp || !paged_physical_row) &&
        comp_row >= (int) comp_cache->ne[1]) {
        return;
    }

    if (comp_rows_inp) {
        ggml_tensor * first_comp_row = comp_rows_inp;
        if (ggml_nelements(first_comp_row) > 1) {
            first_comp_row = ggml_view_1d(ctx, first_comp_row, 1, 0);
        }
        comp_cache_source = ggml_set_rows(ctx, comp_cache, pooled, first_comp_row);
        ggml_build_forward_expand(gf, comp_cache_source);
    } else {
        ggml_tensor * comp_slot = ggml_view_2d(
            ctx, comp_cache, head_dim, 1, comp_cache->nb[1],
            (size_t)comp_row * comp_cache->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, pooled_f16, comp_slot));
    }

    if (comp_cache_source_out) {
        *comp_cache_source_out = comp_cache_source;
    }
    if (index_key) {
        if (comp_rows_inp) {
            ggml_tensor * first_comp_row = comp_rows_inp;
            if (ggml_nelements(first_comp_row) > 1) {
                first_comp_row = ggml_view_1d(ctx, first_comp_row, 1, 0);
            }
            index_cache_source = ggml_set_rows(ctx, index_cache, index_key, first_comp_row);
            ggml_build_forward_expand(gf, index_cache_source);
        } else {
            ggml_tensor * index_slot = ggml_view_2d(
                ctx, index_cache, index_cache->ne[0], 1, index_cache->nb[1],
                (size_t) comp_row * index_cache->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_cast(ctx, index_key, index_cache->type), index_slot));
        }
        if (index_cache_source_out) *index_cache_source_out = index_cache_source;
    }

    if (batched_rows) {
        const bool second_boundary =
            ratio == 4 && batched_nB == ratio && batched_kv_all &&
            batched_sc_all && comp_pos_inp && comp_rows_inp &&
            ggml_nelements(comp_pos_inp) >= 2 &&
            ggml_nelements(comp_rows_inp) >= 2;
        ggml_tensor * first_prev_kv_checkpoint = nullptr;
        ggml_tensor * first_prev_score_checkpoint = nullptr;
        if (second_boundary && first_prev_kv_src_out &&
            first_prev_kv_dst_out && first_prev_score_src_out &&
            first_prev_score_dst_out) {
            // Preserve the completed first window before the tail overwrites
            // and rotates the ratio-4 state a second time. These are ordinary
            // graph outputs, so the cached verifier owns their device storage
            // and rollback can copy them directly into the persistent state.
            ggml_tensor * first_kv = ggml_cont(ctx, ggml_view_2d(
                ctx, state_kv_source, comp_width, ratio,
                state_kv_source->nb[1],
                (size_t) ratio * state_kv_source->nb[1]));
            ggml_tensor * first_score = ggml_cont(ctx, ggml_view_2d(
                ctx, state_score_source, comp_width, ratio,
                state_score_source->nb[1],
                (size_t) ratio * state_score_source->nb[1]));
            ggml_set_output(first_kv);
            ggml_set_output(first_score);
            ggml_build_forward_expand(gf, first_kv);
            ggml_build_forward_expand(gf, first_score);
            first_prev_kv_checkpoint = first_kv;
            first_prev_score_checkpoint = first_score;
            *first_prev_kv_src_out = first_kv;
            *first_prev_score_src_out = first_score;
            *first_prev_kv_dst_out = ggml_view_2d(
                ctx, state.state_kv, comp_width, ratio,
                state.state_kv->nb[1], 0);
            *first_prev_score_dst_out = ggml_view_2d(
                ctx, state.state_score, comp_width, ratio,
                state.state_score->nb[1], 0);
            GGML_ASSERT(
                ggml_backend_view_init(*first_prev_kv_dst_out) ==
                GGML_STATUS_SUCCESS);
            GGML_ASSERT(
                ggml_backend_view_init(*first_prev_score_dst_out) ==
                GGML_STATUS_SUCCESS);
        }
        if (ratio == 4) {
            // Rotate the completed current window into the previous half.
            // When the first window is checkpointed, rotate from that owned
            // copy rather than rereading the aliased persistent state. This
            // gives the graph an explicit read-before-write dependency: the
            // checkpoint must complete before rotation can overwrite the
            // current half.
            for (int r = 0; r < ratio; ++r) {
                ggml_tensor * rotation_kv_source =
                    first_prev_kv_checkpoint
                        ? first_prev_kv_checkpoint : state_kv_source;
                ggml_tensor * rotation_score_source =
                    first_prev_score_checkpoint
                        ? first_prev_score_checkpoint : state_score_source;
                const int source_row = first_prev_kv_checkpoint
                    ? r : ratio + r;
                ggml_tensor * src_kv = ggml_view_2d(
                    ctx, rotation_kv_source, comp_width, 1,
                    rotation_kv_source->nb[1],
                    (size_t) source_row * rotation_kv_source->nb[1]);
                ggml_tensor * dst_kv = ggml_view_2d(
                    ctx, state.state_kv, comp_width, 1,
                    state.state_kv->nb[1],
                    (size_t) r * state.state_kv->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, src_kv, dst_kv));

                ggml_tensor * src_sc = ggml_view_2d(
                    ctx, rotation_score_source, comp_width, 1,
                    rotation_score_source->nb[1],
                    (size_t) source_row * rotation_score_source->nb[1]);
                ggml_tensor * dst_sc = ggml_view_2d(
                    ctx, state.state_score, comp_width, 1,
                    state.state_score->nb[1],
                    (size_t) r * state.state_score->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, src_sc, dst_sc));
            }
        }
        ggml_tensor * tail_kv_source = nullptr;
        ggml_tensor * tail_score_source = nullptr;
        if (batched_nB > 0) {
            ggml_tensor * kv_v = ggml_view_2d(
                ctx, batched_kv_all, comp_width, batched_nB,
                batched_kv_all->nb[1],
                (size_t) batched_span_off * batched_kv_all->nb[1]);
            ggml_tensor * sc_v = ggml_view_2d(
                ctx, batched_sc_all, comp_width, batched_nB,
                batched_sc_all->nb[1],
                (size_t) batched_span_off * batched_sc_all->nb[1]);
            kv_v = ggml_cont(ctx, kv_v);
            sc_v = ggml_cont(ctx, sc_v);
            ggml_tensor * rows_v = ggml_view_1d(
                ctx, state_rows_inp, batched_nB,
                (size_t) batched_span_off * state_rows_inp->nb[0]);
            tail_kv_source = ggml_set_rows(ctx, state.state_kv, kv_v, rows_v);
            tail_score_source = ggml_set_rows(ctx, state.state_score, sc_v, rows_v);
            ggml_build_forward_expand(gf, tail_kv_source);
            ggml_build_forward_expand(gf, tail_score_source);
        }

        // q=5 can start on the last position of a ratio-4 window. In that
        // shape the first token flushes one row and the four-token tail fills
        // and flushes the next window. Pool the second window in the same
        // graph, then rotate it into the persistent previous half.
        if (second_boundary && tail_kv_source && tail_score_source) {
            const size_t hi_off_kv =
                (size_t) ratio * tail_kv_source->nb[1] +
                (size_t) head_dim * tail_kv_source->nb[0];
            const size_t hi_off_sc =
                (size_t) ratio * tail_score_source->nb[1] +
                (size_t) head_dim * tail_score_source->nb[0];
            ggml_tensor * prev_kv = ggml_view_2d(
                ctx, tail_kv_source, head_dim, ratio,
                tail_kv_source->nb[1], 0);
            ggml_tensor * cur_kv_hi = ggml_view_2d(
                ctx, tail_kv_source, head_dim, ratio,
                tail_kv_source->nb[1], hi_off_kv);
            ggml_tensor * prev_sc = ggml_view_2d(
                ctx, tail_score_source, head_dim, ratio,
                tail_score_source->nb[1], 0);
            ggml_tensor * cur_sc_hi = ggml_view_2d(
                ctx, tail_score_source, head_dim, ratio,
                tail_score_source->nb[1], hi_off_sc);
            ggml_tensor * second_kv = ggml_concat(
                ctx, prev_kv, cur_kv_hi, 1);
            ggml_tensor * second_sc = ggml_concat(
                ctx, prev_sc, cur_sc_hi, 1);
            ggml_tensor * second_sc_t = ggml_cont(
                ctx, ggml_transpose(ctx, second_sc));
            ggml_tensor * second_kv_t = ggml_cont(
                ctx, ggml_transpose(ctx, second_kv));
            ggml_tensor * second_probs = ggml_soft_max(ctx, second_sc_t);
            ggml_tensor * second_weighted = ggml_mul(
                ctx, second_probs, second_kv_t);
            ggml_tensor * second_pooled = ggml_reshape_1d(
                ctx, ggml_sum_rows(ctx, second_weighted), head_dim);
            second_pooled = ggml_cont(ctx, second_pooled);
            second_pooled = build_rms_norm(
                ctx, second_pooled, norm_weight, rms_eps);
            second_pooled = ggml_reshape_2d(
                ctx, second_pooled, head_dim, 1);
            ggml_tensor * second_comp_pos = ggml_view_1d(
                ctx, comp_pos_inp, 1, comp_pos_inp->nb[0]);
            second_pooled = build_tail_rope_2d(
                ctx, second_pooled, second_comp_pos, n_rot, head_dim, 1,
                compress_rope_freq_base, rope_scale, 1.0f, rope_attn,
                rope_yarn_beta_fast, rope_yarn_beta_slow, rope_orig_ctx);
            if (indexer_qat) {
                second_pooled = ggml_ds4_indexer_qat(
                    ctx, ggml_cont(ctx, second_pooled));
            }
            ggml_tensor * second_comp_row = ggml_view_1d(
                ctx, comp_rows_inp, 1, comp_rows_inp->nb[0]);
            comp_cache_source = ggml_set_rows(
                ctx, comp_cache_source, second_pooled, second_comp_row);
            ggml_build_forward_expand(gf, comp_cache_source);

            for (int r = 0; r < ratio; ++r) {
                ggml_tensor * src_kv = ggml_view_2d(
                    ctx, tail_kv_source, comp_width, 1,
                    tail_kv_source->nb[1],
                    (size_t) (ratio + r) * tail_kv_source->nb[1]);
                ggml_tensor * dst_kv = ggml_view_2d(
                    ctx, state.state_kv, comp_width, 1,
                    state.state_kv->nb[1],
                    (size_t) r * state.state_kv->nb[1]);
                ggml_build_forward_expand(
                    gf, ggml_cpy(ctx, src_kv, dst_kv));
                ggml_tensor * src_sc = ggml_view_2d(
                    ctx, tail_score_source, comp_width, 1,
                    tail_score_source->nb[1],
                    (size_t) (ratio + r) * tail_score_source->nb[1]);
                ggml_tensor * dst_sc = ggml_view_2d(
                    ctx, state.state_score, comp_width, 1,
                    state.state_score->nb[1],
                    (size_t) r * state.state_score->nb[1]);
                ggml_build_forward_expand(
                    gf, ggml_cpy(ctx, src_sc, dst_sc));
            }
            if (comp_cache_source_out) {
                *comp_cache_source_out = comp_cache_source;
            }
        }
        return;
    }
    if (ratio == 4 && flush_rows_inp) {
        // Stable-topology flush: copy the cur half onto rows given by the
        // input (prev half [0..3] at flush, cur half itself [4..7] = no-op
        // otherwise). Values are read through the set_rows source so this
        // step's state write is ordered first.
        ggml_tensor * cur_kv_vals = ggml_cont(ctx, ggml_view_2d(
            ctx, state_kv_source, comp_width, ratio, state_kv_source->nb[1],
            (size_t) ratio * state_kv_source->nb[1]));
        ggml_tensor * cur_sc_vals = ggml_cont(ctx, ggml_view_2d(
            ctx, state_score_source, comp_width, ratio, state_score_source->nb[1],
            (size_t) ratio * state_score_source->nb[1]));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, state.state_kv, cur_kv_vals, flush_rows_inp));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, state.state_score, cur_sc_vals, flush_rows_inp));
    } else if (ratio == 4) {
        for (int r = 0; r < ratio; ++r) {
            ggml_tensor * src_kv = ggml_view_2d(ctx, state.state_kv, comp_width, 1,
                                                state.state_kv->nb[1],
                                                (size_t)(ratio + r) * state.state_kv->nb[1]);
            ggml_tensor * dst_kv = ggml_view_2d(ctx, state.state_kv, comp_width, 1,
                                                state.state_kv->nb[1],
                                                (size_t)r * state.state_kv->nb[1]);
            ggml_tensor * src_sc = ggml_view_2d(ctx, state.state_score, comp_width, 1,
                                                state.state_score->nb[1],
                                                (size_t)(ratio + r) * state.state_score->nb[1]);
            ggml_tensor * dst_sc = ggml_view_2d(ctx, state.state_score, comp_width, 1,
                                                state.state_score->nb[1],
                                                (size_t)r * state.state_score->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, src_kv, dst_kv));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, src_sc, dst_sc));
            ggml_tensor * dup_kv = ggml_view_2d(ctx, state.state_kv, comp_width, 1,
                                                state.state_kv->nb[1],
                                                (size_t)(ratio + r) * state.state_kv->nb[1]);
            ggml_tensor * dup_sc = ggml_view_2d(ctx, state.state_score, comp_width, 1,
                                                state.state_score->nb[1],
                                                (size_t)(ratio + r) * state.state_score->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, dst_kv, dup_kv));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, dst_sc, dup_sc));
        }
    }
}

static void build_indexer_compressor_step(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * cur_last,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        DeepSeek4CompressorState & indexer_compressor,
        ggml_tensor * index_comp_kv,
        int token_pos,
        ggml_tensor * ape_row_inp,
        ggml_tensor * state_rows_inp,
        ggml_tensor * comp_rows_inp,
        ggml_tensor * comp_pos_inp,
        std::vector<DeepSeek4I64ArrayBinding> & i64_array_inputs,
        std::vector<DeepSeek4I32ArrayBinding> & i32_array_inputs,
        ggml_tensor ** index_comp_cache_source_out = nullptr,
        ggml_tensor * flush_rows_inp = nullptr,
        ggml_tensor * cur_all = nullptr,
        int n_tokens_all = 1,
        int kv_start_all = -1,
        bool indexer_qat = false,
        ggml_tensor ** current_comp_out = nullptr,
        bool paged_physical_row = false,
        DeepSeek4SpecBoundaryCheckpointLayer * checkpoint = nullptr) {
    build_compressor_step(ctx, gf, cur_last,
                          L.indexer_compressor_ape,
                          L.indexer_compressor_kv,
                          L.indexer_compressor_gate,
                          L.indexer_compressor_norm,
                          indexer_compressor,
                          index_comp_kv,
                          4,
                          w.n_indexer_head_dim,  // indexer head_dim = 128
                          token_pos,
                          w.n_rot,
                          w.rms_eps,
                          w.compress_rope_freq_base,
                          w.rope_scale_factor,
                          w.rope_yarn_beta_fast,
                          w.rope_yarn_beta_slow,
                          (int)w.rope_orig_ctx,
                          ape_row_inp,
                          state_rows_inp,
                          comp_rows_inp,
                          comp_pos_inp,
                          i64_array_inputs,
                          i32_array_inputs,
                          index_comp_cache_source_out,
                          flush_rows_inp,
                          cur_all,
                          n_tokens_all,
                          kv_start_all,
                          indexer_qat,
                          current_comp_out,
                          paged_physical_row,
                          /*prepared_kv=*/nullptr,
                          /*prepared_score=*/nullptr,
                          checkpoint ? &checkpoint->index_kv_src : nullptr,
                          checkpoint ? &checkpoint->index_kv_dst : nullptr,
                          checkpoint ? &checkpoint->index_score_src : nullptr,
                          checkpoint ? &checkpoint->index_score_dst : nullptr,
                          /*latent_index=*/nullptr,
                          /*index_cache=*/nullptr,
                          /*index_cache_source_out=*/nullptr,
                          w.lora.get());
}

static int ds4_comp_rows_used(const ggml_tensor * comp_cache, int n_cached, int ratio, int token_pos) {
    if (!comp_cache || ratio <= 0) {
        return 0;
    }
    // n_cached is the committed count before this graph.  A multi-token
    // prefill graph may cross several compressor boundaries, so derive the
    // live count from the query position rather than adding at most one row.
    const int through_position = (token_pos + 1) / ratio;
    return std::min(std::max(n_cached, through_position),
                    (int) comp_cache->ne[1]);
}

// Round the live compressed-row count up to a fixed stride so the fused decode
// graph topology repeats across steps (enabling CUDA/HIP graph replay).
//
// The rows in [n_comp, padded) are masked to -1e30 in the score matrix and
// underflow to exactly 0 in softmax, so they contribute no value. They do
// change the arithmetic: the reduction they join is longer, and a longer
// parallel reduction sums in a different order, so the surviving terms round
// differently. Two strides therefore do not agree token-for-token on a
// generation long enough to cross a boundary where their padding differs.
//
// Measured on a Radeon 8060S (gfx1151) with DeepSeek V4 Flash, DSpark q=4,
// temperature 0, a free-form prompt and 200 generated tokens, each stride
// deterministic across its own runs:
//
//   stride 16   326182af...  (repeated, identical)
//   stride 128  973cc7a4...
//
// A 128-token benchmark prompt stays identical between the two, which is how
// this went unnoticed: it never crosses a differing boundary. Quality is not
// affected either way (60/60 on the exact-copy fidelity check in DS4.md), and
// the coarser stride is much faster because the padded row count is part of
// the fused verify graph's shape key -- see the pull request. But it is a
// speed/exactness trade, not a free one, so treat a change of stride the way
// you would treat --ds4-prefill sparse.
static int ds4_comp_pad_stride() {
    static const int stride = [] {
        constexpr int default_stride = 16;
        const char * raw = std::getenv("LUCE_DS4_COMP_PAD_STRIDE");
        if (!raw || !*raw) return default_stride;
        const int requested = std::atoi(raw);
        switch (requested) {
            case 16:
            case 32:
            case 64:
            case 128:
                return requested;
            default:
                std::fprintf(stderr,
                    "[deepseek4] invalid LUCE_DS4_COMP_PAD_STRIDE=%s; "
                    "using %d\n",
                    raw, default_stride);
                return default_stride;
        }
    }();
    return stride;
}

static int ds4_padded_comp_rows(int n_comp, int cap) {
    if (n_comp <= 0) return 0;
    const int stride = ds4_comp_pad_stride();
    const int padded = ((n_comp + stride - 1) / stride) * stride;
    return padded < cap ? padded : cap;
}

static int ds4_padded_gathered_raw_rows(int n_raw) {
    if (n_raw <= 0) return 0;
    return (int) DS4_PAGE_TOKENS - 1;
}

ggml_tensor * deepseek4_indexer_visibility_suffix(
        ggml_context * ctx, ggml_tensor * mask, int first_scored, int n_scored) {
    if (!mask) return nullptr;
    GGML_ASSERT(mask->type == GGML_TYPE_F32 && ggml_is_matrix(mask));
    GGML_ASSERT(first_scored >= 0 && n_scored > 0);
    GGML_ASSERT(mask->ne[1] == (int64_t) first_scored + n_scored);
    if (first_scored == 0) return mask;
    // Query, head weights, positions and per-token visibility must all start
    // at the same lane after skipping the identity-selected prefix.
    return ggml_cont(ctx, ggml_view_2d(
        ctx, mask, mask->ne[0], n_scored, mask->nb[1],
        (size_t) first_scored * mask->nb[1]));
}

ggml_tensor * deepseek4_build_indexer_topk(
        ggml_context * ctx,
        ggml_tensor * qr_norm,        // [n_lora_q, n_tokens]
        ggml_tensor * cur,            // [n_embd, n_tokens]
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        ggml_tensor * index_comp_source,
        int n_comp,
        int kv_start,
        int n_tokens,
        int ratio,
        ggml_tensor * rope_pos,
        ggml_tensor * visibility_mask,
        std::vector<DeepSeek4I32ArrayBinding> & i32_array_inputs,
        DeepSeek4IndexCandidates * candidates) {
    if (!qr_norm || !cur || !L.indexer_attn_q_b || !L.indexer_proj ||
        !index_comp_source || !rope_pos || n_tokens <= 0 ||
        n_comp <= w.n_indexer_top_k) {
        return nullptr;
    }

    const int n_indexer_head = w.n_indexer_head;
    const int head_dim = w.n_indexer_head_dim;
    const int top_k = std::min(n_comp, w.n_indexer_top_k);
    // A token with <= top_k visible compressed rows needs no ranking: selecting
    // [0,top_k) and retaining the ordinary causal mask is exactly equivalent.
    // Score only the suffix beginning with the first token that can see row
    // top_k (position ratio * (top_k + 1) - 1). For a zero-prefix ratio-4 2K
    // request this shrinks 2164 score rows to just 113.
    const int first_scored = std::max(
        0, std::min(n_tokens, ratio * (top_k + 1) - 1 - kv_start));
    const int n_scored = n_tokens - first_scored;
    if (n_scored <= 0) return nullptr;

    auto token_slice = [&](ggml_tensor * input, int width) {
        if (first_scored == 0) return input;
        return ggml_view_2d(
            ctx, input, width, n_scored, input->nb[1],
            (size_t) first_scored * input->nb[1]);
    };
    qr_norm = token_slice(qr_norm, (int) qr_norm->ne[0]);
    cur = token_slice(cur, (int) cur->ne[0]);
    visibility_mask = deepseek4_indexer_visibility_suffix(
        ctx, visibility_mask, first_scored, n_scored);
    if (first_scored > 0) {
        rope_pos = ggml_view_1d(
            ctx, rope_pos, n_scored,
            (size_t) first_scored * rope_pos->nb[0]);
    }

    // Official indexer graph: q_a-normalized query projection, tail RoPE,
    // FP4 QAT (after a Hadamard rotation where w.indexer_rotate), per-head
    // scalar projection, ReLU dot products, weighted head reduction and top-k
    // selection for every query token.
    ggml_tensor * index_q = lora_mul_mat(ctx, w.lora.get(), L.indexer_attn_q_b, qr_norm);
    index_q = ggml_reshape_3d(
        ctx, index_q, head_dim, n_indexer_head, n_scored);

    const float rope_scale = w.rope_scale_factor > 0.0f
        ? (1.0f / w.rope_scale_factor) : 1.0f;
    float rope_attn = 1.0f;
    if (rope_scale > 0.0f) {
        rope_attn /= 1.0f + 0.1f * logf(1.0f / rope_scale);
    }
    index_q = build_tail_rope_3d(
        ctx, index_q, rope_pos, w.n_rot, head_dim, n_indexer_head,
        n_scored, w.compress_rope_freq_base, rope_scale, 1.0f,
        rope_attn, w.rope_yarn_beta_fast, w.rope_yarn_beta_slow,
        (int) w.rope_orig_ctx);
    index_q = w.indexer_rotate ? ggml_ds4_indexer_qat(ctx, ggml_cont(ctx, index_q))
                               : ggml_ds4_indexer_qat_plain(ctx, ggml_cont(ctx, index_q));
    // QAT emits power-of-two-scaled E2M1 values, all exactly representable in
    // FP16. For prefill-sized query batches, materializing that representation
    // once avoids converting the same query again in every compressed-row
    // tile; decode and verify batches keep the F32 query, where the cast would
    // be pure overhead. Part of the gfx1151 sparse-prefill profile;
    // LUCE_DS4_INDEXER_F16_Q=0 is the kill switch.
    constexpr int indexer_f16_query_min_scored = 256;
    if (n_scored >= indexer_f16_query_min_scored &&
        ds4_env_flag("LUCE_DS4_INDEXER_F16_Q")) {
        index_q = ggml_cast(ctx, index_q, GGML_TYPE_F16);
    }

    ggml_tensor * head_weights = lora_mul_mat(ctx, w.lora.get(), L.indexer_proj, cur);
    head_weights = ggml_scale(ctx, head_weights,
                              1.0f / std::sqrt((float) head_dim * (float) n_indexer_head));

    ggml_tensor * comp = ggml_view_2d(
        ctx, index_comp_source, head_dim, n_comp,
        index_comp_source->nb[1], 0);
    GGML_ASSERT(comp->type == GGML_TYPE_F16);
    GGML_ASSERT(ggml_is_contiguous(comp));

    // The fused scorer avoids retaining [n_comp,64,n_tokens] per-head dots.
    // Its decode specialization treats the 64 heads as the WMMA row batch,
    // eliminating the old 16-token tile's 15/16 wasted work at n_scored=1.
    // A live visibility mask also makes padded decode graphs safe to replay as
    // compressed rows are appended within the padding stride.
    ggml_tensor * scores = ggml_ds4_indexer_score_masked(
        ctx, index_q, head_weights, comp, visibility_mask,
        kv_start + first_scored, ratio);
    // Candidate blocks (model.py Indexer.forward): only once a query can see
    // more rows than the candidate blocks hold does the restriction change
    // anything, and the source and its readers see the same rows.
    ggml_tensor * ranked = nullptr;
    if (candidates && n_comp > w.candidate_topk_blocks * w.candidate_block_size) {
        // A query that sees that many rows is far past the identity prefix.
        GGML_ASSERT(first_scored == 0);
        if (candidates->source) {
            candidates->blocks = deepseek4_candidate_blocks(
                ctx, scores, rope_pos, ratio, w.candidate_topk_blocks, w.candidate_block_size);
        } else if (candidates->blocks) {
            GGML_ASSERT(candidates->blocks->ne[0] == w.candidate_topk_blocks &&
                        candidates->blocks->ne[1] == n_tokens);
            // The mask op writes a new tensor: it stands in for the copy below.
            ranked = deepseek4_restrict_to_candidate_blocks(
                ctx, scores, ggml_cont(ctx, candidates->blocks), w.candidate_block_size);
        }
    }
    ggml_tensor * selected = ggml_top_k(
        ctx, ranked ? ranked : ggml_cont(ctx, scores), top_k);
    if (first_scored == 0) return selected;

    ggml_tensor * identity = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, top_k, first_scored);
    ggml_set_input(identity);
    std::vector<int32_t> identity_values((size_t) top_k * first_scored);
    for (int t = 0; t < first_scored; ++t) {
        for (int k = 0; k < top_k; ++k) {
            identity_values[(size_t) t * top_k + k] = k;
        }
    }
    i32_array_inputs.push_back({identity, std::move(identity_values)});
    return ggml_concat(ctx, identity, selected, 1);
}

// ─── MLA Attention Block ────────────────────────────────────────────────

// All persistent and live-state bindings consumed by one MLA lane.  Keeping
// this internal seam tensor-based is intentional: a paged adapter can later
// supply gathered history and slot-specific compressor state without the
// graph builder consulting DeepSeek4LayerCache or host cache counters.
struct DeepSeek4MlaLaneBindings {
    enum class HistoryMode {
        ContiguousRing,
        ChronologicalGathered,
    };

    HistoryMode history_mode = HistoryMode::ContiguousRing;
    // Expert-parallel cluster head split:
    // build query heads [head_begin, head_begin + head_count) only; 0 = all.
    // The output projection then yields a partial sum over this rank's
    // output groups, which the caller all-reduces.
    int head_begin = 0;
    int head_count = 0;
    // Raw rows before this position are outside the current window
    // (DeepSeek4LayerCache::swa_floor).
    int swa_floor = 0;
    // In gathered mode these are immutable, chronological attention inputs.
    // Counts are explicit so adapters may bind capacity-padded tensors.
    ggml_tensor * prepared_raw_attention = nullptr;
    ggml_tensor * raw_history = nullptr;
    int n_raw_history = 0;
    ggml_tensor * comp_history = nullptr;
    ggml_tensor * comp_history_f16 = nullptr;
    int n_comp_history = 0;
    ggml_tensor * index_comp_history = nullptr;
    int n_index_comp_history = 0;

    // Persistent mutation targets are deliberately independent of history.
    ggml_tensor * raw_kv = nullptr;
    ggml_tensor * comp_kv = nullptr;
    ggml_tensor * index_comp_kv = nullptr;
    ggml_tensor * raw_write_rows = nullptr;
    ggml_tensor * comp_write_rows = nullptr;
    ggml_tensor * index_comp_write_rows = nullptr;
    ggml_tensor * comp_read_rows = nullptr;       // GET_ROWS requires I32
    ggml_tensor * index_comp_read_rows = nullptr;

    // Optional passive outputs let a future adapter scatter current products.
    ggml_tensor ** current_raw_out = nullptr;
    ggml_tensor ** current_comp_out = nullptr;
    ggml_tensor ** current_index_comp_out = nullptr;
    // False is the padding/inactive-lane contract: build attention against the
    // supplied padded history, but emit no persistent current-row mutations.
    // write_comp is additionally false on a layer that reads another layer's
    // compressed rows (V4.1 readers): it never runs a compressor.
    bool write_raw = true;
    bool write_comp = true;
    DeepSeek4CompressorState * attn_compressor = nullptr;
    DeepSeek4CompressorState * indexer_compressor = nullptr;
    // Top-k sharing (w.shared_index_topk): the selection of the latest index
    // source ([top_k, n_tokens] I32, compressed-span indices, or null while
    // every query sees at most top_k rows). An index source stores its own
    // here; a layer after it attends over the one it finds.
    ggml_tensor ** index_selection = nullptr;
    int n_comp_live = 0;
    int n_index_comp_live = 0;
    int n_comp_committed = 0;
};

// Projection/RoPE products handed to the history/update portion of a lane.
// This is deliberately a passive bundle: introducing graph operations in a
// separate builder would risk changing decode graph ordering.
struct DeepSeek4PreparedProjectedLane {
    ggml_tensor * normalized_q_lora = nullptr;
    ggml_tensor * q = nullptr;
    ggml_tensor * kv = nullptr;
    ggml_tensor * rope_pos = nullptr;
    ggml_tensor * compressor_kv = nullptr;
    ggml_tensor * compressor_score = nullptr;
};

// Lane batch (LUCE_DS4_LANE_BATCH): a tokenwise verify lane runs its cache
// mutations and its row selection, then hands the attention to the caller,
// which attends for every lane in one op (build_mla_lane_batch_attention)
// and writes the raw ring rows after it.
struct DeepSeek4LaneDeferral {
    // In: the caller selects the compressed rows of every lane at once (the
    // shared top-k of a V4.1 index source and the layers after it).
    bool          external_selection = false;
    // Out.
    bool          deferred = false;
    ggml_tensor * selection = nullptr;     // I32 [rows, 1]: identity or shared top-k
    ggml_tensor * comp_source = nullptr;   // compressed rows after this lane's update
    ggml_tensor * index_comp_source = nullptr;  // index keys after this lane's update
    int           n_comp_attn = 0;
};

// Per-layer RoPE parameters. Compressed layers use YaRN scaling, and
// attn_factor cancels the magnitude scaling rope_yarn applies.
struct Ds4RopeParams {
    float freq = 0.0f;
    float scale = 1.0f;
    float ext = 0.0f;
    float attn = 1.0f;
    int n_ctx_orig = 0;
};

static Ds4RopeParams ds4_rope_params(const DeepSeek4Weights & w, int ratio) {
    const bool compressed = ratio > 0;
    Ds4RopeParams p;
    p.freq = compressed ? w.compress_rope_freq_base : w.rope_freq_base;
    p.scale = compressed ? (1.0f / w.rope_scale_factor) : 1.0f;
    p.ext = compressed ? 1.0f : 0.0f;
    if (p.ext != 0.0f && p.scale > 0.0f) {
        p.attn /= (1.0f + 0.1f * logf(1.0f / p.scale));
    }
    p.n_ctx_orig = (int) w.rope_orig_ctx;
    return p;
}

// Keep a packed prompt step on per-column-exact matmul dispatch. The
// requested width is the generic per-column-exact MMVQ/MMVF width; ROCmFP4
// dense weights have a gfx1151 weight-reuse kernel that is bit-identical per
// column up to sixteen columns and reads the weights once, and narrow F16
// weights stay exact on MMVF through eight columns. Higher tensor axes
// (output-projection groups) stay intact.
static int ds4_projection_part_columns(const ggml_tensor * weights, int columns) {
    if (columns <= 0) return 0;
    if (weights->type == GGML_TYPE_Q4_0_ROCMFP4_FAST) return std::max(columns, 16);
    if (weights->type == GGML_TYPE_F16) return std::max(columns, 8);
    return columns;
}

static ggml_tensor * ds4_mul_mat_fixed_columns(
        ggml_context * ctx, ggml_tensor * weights, ggml_tensor * input, int columns) {
    if (columns <= 0 || input->ne[1] <= columns) {
        return ggml_mul_mat(ctx, weights, input);
    }
    ggml_tensor * result = nullptr;
    for (int64_t first = 0; first < input->ne[1]; first += columns) {
        const int64_t count = std::min<int64_t>(columns, input->ne[1] - first);
        ggml_tensor * part = ggml_view_4d(
            ctx, input, input->ne[0], count, input->ne[2], input->ne[3],
            input->nb[1], input->nb[2], input->nb[3],
            (size_t)first * input->nb[1]);
        ggml_tensor * projected = ggml_mul_mat(ctx, weights, part);
        result = result ? ggml_concat(ctx, result, projected, 1) : projected;
    }
    return result;
}

static ggml_tensor * ds4_mul_mat_columns(
        ggml_context * ctx, ggml_tensor * weights, ggml_tensor * input,
        int columns, const LoraWeights * lora = nullptr) {
    const int base_cols = ds4_projection_part_columns(weights, columns);
    ggml_tensor * result = ds4_mul_mat_fixed_columns(ctx, weights, input, base_cols);
    if (!lora || lora->by_tensor.empty() || !weights) return result;
    if (columns <= 0) {
        return lora_apply(ctx, lora, weights, input, result);
    }
    auto it = lora->by_tensor.find(weights);
    if (it == lora->by_tensor.end()) return result;
    ggml_tensor * lora_in = (input->type == GGML_TYPE_F32)
        ? input
        : ggml_cast(ctx, input, GGML_TYPE_F32);
    for (const LoraWeightEntry & e : it->second) {
        if (e.scale == 0.0f) continue;
        // Partition both LoRA factors strictly at `columns` so exact packed/paged
        // execution stays on single-column dispatch for F32/F16/BF16 adapters
        // regardless of rank parity or RDNA 3.5 width-5 F16 block-size tuning.
        ggml_tensor * cur = ds4_mul_mat_fixed_columns(ctx, e.a, lora_in, columns);
        cur = ds4_mul_mat_fixed_columns(ctx, e.b, cur, columns);
        if (e.scale != 1.0f) {
            cur = ggml_scale(ctx, cur, e.scale);
        }
        result = ggml_add(ctx, result, cur);
    }
    return result;
}

static ggml_tensor * ds4_apply_output_a_lora(
        ggml_context * ctx,
        const LoraWeights * lora,
        const ggml_tensor * base_weight,
        ggml_tensor * attn_out,
        ggml_tensor * attn_low,
        int n_lora_o,
        int stored_groups,
        int projection_columns) {
    if (!lora || !base_weight) return attn_low;
    auto it = lora->by_tensor.find(base_weight);
    if (it == lora->by_tensor.end()) return attn_low;
    for (const LoraWeightEntry & e : it->second) {
        if (e.scale == 0.0f) continue;
        // attn_out: [group_dim, n_tokens, stored_groups]
        // e.a:      [group_dim, rank] (broadcasts across stored_groups)
        // e.b:      [rank, n_lora_o * stored_groups] -> [rank, n_lora_o, stored_groups]
        ggml_tensor * cur = ds4_mul_mat_fixed_columns(ctx, e.a, attn_out, projection_columns);
        ggml_tensor * b_3d = ggml_reshape_3d(ctx, e.b, e.b->ne[0], n_lora_o, stored_groups);
        cur = ds4_mul_mat_fixed_columns(ctx, b_3d, cur, projection_columns);
        if (e.scale != 1.0f) {
            cur = ggml_scale(ctx, cur, e.scale);
        }
        attn_low = ggml_add(ctx, attn_low, cur);
    }
    return attn_low;
}

// Q/KV projections and their tail RoPE are independent per token. A paged
// caller can evaluate them once at width q and hand each lane a column view,
// avoiding one reread of all three projection weights per active lane.
static DeepSeek4PreparedProjectedLane build_mla_qkv_projection(
        ggml_context * ctx,
        ggml_tensor * cur,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int n_tokens, int projection_columns = 0,
        int head_begin = 0, int head_count = 0) {
    DeepSeek4PreparedProjectedLane out;
    ggml_tensor * qr = ds4_mul_mat_columns(ctx, L.attn_q_a, cur, projection_columns, w.lora.get());
    qr = build_rms_norm(ctx, qr, L.attn_q_a_norm, w.rms_eps);
    // Head split: a contiguous range of q_b output rows, so the view stays
    // contiguous and a codebook registry keyed by pointer still resolves it.
    const int n_head = head_count > 0 ? head_count : w.n_head;
    if (head_count == 0 && w.cluster_heads_local > 0) {
        GGML_ABORT("deepseek4: this cluster rank holds only its attention heads "
                   "but a graph attends with all of them");
    }
    ggml_tensor * q_b_w = head_count > 0
        ? ggml_view_2d(ctx, L.attn_q_b, L.attn_q_b->ne[0], (int64_t) n_head * w.head_dim,
                       L.attn_q_b->nb[1], (size_t) head_begin * w.head_dim * L.attn_q_b->nb[1])
        : L.attn_q_b;
    ggml_tensor * q = ds4_mul_mat_columns(
        ctx, q_b_w, qr, projection_columns, head_count > 0 ? nullptr : w.lora.get());
    q = ggml_reshape_3d(ctx, q, w.head_dim, n_head, n_tokens);
    // V4 normalizes every query head to unit RMS after wq_b (model.py:
    // q *= rsqrt(mean(q^2) + eps)); V4.1 dropped that step.
    if (w.attn_q_head_norm) {
        q = ggml_rms_norm(ctx, q, w.rms_eps);
    }

    ggml_tensor * kv = ds4_mul_mat_columns(ctx, L.attn_kv, cur, projection_columns, w.lora.get());
    kv = build_rms_norm(ctx, kv, L.attn_kv_a_norm, w.rms_eps);

    out.normalized_q_lora = qr;
    out.q = q;
    out.kv = kv;
    return out;
}

static void build_mla_qkv_rope(
        ggml_context * ctx,
        DeepSeek4PreparedProjectedLane & p,
        const DeepSeek4Weights & w,
        const Ds4RopeParams & rope,
        int n_tokens,
        ggml_tensor * rope_pos,
        bool fuse_q_rope) {
    if (!fuse_q_rope) {
        p.q = build_tail_rope_3d(ctx, p.q, rope_pos, w.n_rot, w.head_dim,
                                 (int) p.q->ne[1], n_tokens, rope.freq, rope.scale,
                                 rope.ext, rope.attn, w.rope_yarn_beta_fast,
                                 w.rope_yarn_beta_slow, rope.n_ctx_orig);
    }
    p.kv = build_tail_rope_2d(ctx, p.kv, rope_pos, w.n_rot, w.head_dim,
                              n_tokens, rope.freq, rope.scale, rope.ext,
                              rope.attn, w.rope_yarn_beta_fast,
                              w.rope_yarn_beta_slow, rope.n_ctx_orig);
    p.rope_pos = rope_pos;
}

// Grouped low-rank output projection. Several independent gathered lanes can
// concatenate their pre-projection contexts and share one q-wide evaluation.
static ggml_tensor * build_mla_output_projection(
        ggml_context * ctx,
        ggml_tensor * attn_out,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int n_tokens,
        bool allow_grouped, int projection_columns = 0,
        int head_begin = 0, int head_count = 0) {
    const int heads_per_group = w.n_head / w.n_out_group;
    const int group_dim = w.head_dim * heads_per_group;
    // Head split: this rank's heads are whole output groups, so the first
    // stage takes its groups and the second its columns; the product is a
    // partial sum over the groups, summed across ranks by the caller.
    const bool head_split = head_count > 0 && head_count != w.n_head;
    const int n_groups = head_split ? head_count / heads_per_group : w.n_out_group;
    const int group_first = head_split ? head_begin / heads_per_group : 0;
    attn_out = ggml_reshape_3d(
        ctx, attn_out, group_dim, n_groups, n_tokens);
    attn_out = ggml_permute(ctx, attn_out, 0, 2, 1, 3);
    const bool has_out_a_lora = !head_split && w.lora && w.lora->has(L.attn_output_a);
    if (n_tokens == 1 || has_out_a_lora) {
        attn_out = ggml_cont(ctx, attn_out);
    }
    // A cluster rank may hold only its own groups (TargetLoadPlan slices).
    const int stored_groups = (int) (L.attn_output_a->ne[1] / w.n_lora_o);
    GGML_ASSERT(stored_groups == w.n_out_group || (head_split && stored_groups == n_groups));
    ggml_tensor * out_a_3d = ggml_reshape_3d(
        ctx, L.attn_output_a, group_dim, w.n_lora_o, stored_groups);
    if (head_split && stored_groups != n_groups) {
        out_a_3d = ggml_view_3d(ctx, out_a_3d, group_dim, w.n_lora_o, n_groups,
                                out_a_3d->nb[1], out_a_3d->nb[2],
                                (size_t) group_first * out_a_3d->nb[2]);
    }
    ggml_tensor * attn_low = ds4_mul_mat_columns(ctx, out_a_3d, attn_out, projection_columns);
    if (has_out_a_lora) {
        attn_low = ds4_apply_output_a_lora(
            ctx, w.lora.get(), L.attn_output_a, attn_out, attn_low,
            w.n_lora_o, stored_groups, projection_columns);
    }
    // attn_low is group-major over ne[0] (n_lora_o is the fast axis), so a
    // contiguous group range is a contiguous column range of wo_b; a sliced
    // load already holds just these columns.
    ggml_tensor * out_b_w = head_split && stored_groups != n_groups
        ? ggml_view_2d(ctx, L.attn_output_b, (int64_t) w.n_lora_o * n_groups,
                       L.attn_output_b->ne[1], L.attn_output_b->nb[1],
                       ggml_row_size(L.attn_output_b->type, (int64_t) group_first * w.n_lora_o))
        : L.attn_output_b;

    // The grouped source layout is read by MMQ's activation quantizer and by
    // nothing else, so a projection stored unquantized (BF16 attention from a
    // converter that leaves dense tensors alone) takes the plain path.
    // MXFP8 (native FP8 dense) has no MMQ, so it also takes the plain path.
    const bool has_out_b_lora = !head_split && w.lora && w.lora->has(L.attn_output_b);
    const bool grouped_output_projection =
        allow_grouped && !head_split && !has_out_b_lora && n_tokens > 1 &&
        ggml_is_quantized(L.attn_output_b->type) &&
        L.attn_output_b->type != GGML_TYPE_MXFP8 &&
        !ds4_env_flag("LUCE_DS4_DISABLE_GROUPED_OUTPUT_PROJECTION");
    if (grouped_output_projection) {
        return ggml_mul_mat_grouped_src(ctx, L.attn_output_b, attn_low);
    }
    attn_low = ggml_cont(ctx, ggml_permute(ctx, attn_low, 0, 2, 1, 3));
    attn_low = ggml_reshape_2d(
        ctx, attn_low, (int64_t) w.n_lora_o * n_groups, n_tokens);
    return ds4_mul_mat_columns(
        ctx, out_b_w, attn_low, projection_columns, head_split ? nullptr : w.lora.get());
}

// One lane's column of a batched prologue. These are views only.
static DeepSeek4PreparedProjectedLane ds4_slice_projected_lane(
        ggml_context * ctx,
        const DeepSeek4PreparedProjectedLane & batched,
        const DeepSeek4Weights & w,
        int lane,
        ggml_tensor * lane_rope_pos) {
    DeepSeek4PreparedProjectedLane out;
    out.normalized_q_lora = ggml_view_2d(
        ctx, batched.normalized_q_lora, batched.normalized_q_lora->ne[0], 1,
        batched.normalized_q_lora->nb[1],
        (size_t) lane * batched.normalized_q_lora->nb[1]);
    out.q = ggml_view_3d(
        ctx, batched.q, w.head_dim, batched.q->ne[1], 1,
        batched.q->nb[1], batched.q->nb[2],
        (size_t) lane * batched.q->nb[2]);
    out.kv = ggml_view_2d(
        ctx, batched.kv, batched.kv->ne[0], 1, batched.kv->nb[1],
        (size_t) lane * batched.kv->nb[1]);
    out.rope_pos = lane_rope_pos;
    if (batched.compressor_kv) {
        out.compressor_kv = ggml_view_2d(ctx, batched.compressor_kv,
            batched.compressor_kv->ne[0], 1, batched.compressor_kv->nb[1],
            (size_t) lane * batched.compressor_kv->nb[1]);
    }
    if (batched.compressor_score) {
        out.compressor_score = ggml_view_2d(ctx, batched.compressor_score,
            batched.compressor_score->ne[0], 1, batched.compressor_score->nb[1],
            (size_t) lane * batched.compressor_score->nb[1]);
    }
    return out;
}

// Segmented K/V is a device-class default (HIP backends), with
// GGML_CUDA_MLA_SEGMENTED_KV=0 as the graph-side kill switch.
static bool ds4_segmented_kv_enabled(const DeepSeek4Weights & w) {
    const char * segmented_kv_env =
        std::getenv("GGML_CUDA_MLA_SEGMENTED_KV");
    const char * backend_name = w.backend ? ggml_backend_name(w.backend) : nullptr;
    const bool segmented_kv_default = backend_name &&
        (std::strstr(backend_name, "HIP") != nullptr ||
         std::strstr(backend_name, "ROCm") != nullptr);
    return segmented_kv_env
        ? segmented_kv_env[0] != '\0' &&
            std::strcmp(segmented_kv_env, "0") != 0
        : segmented_kv_default;
}

// LUCE_DS4_LANE_BATCH=1: the single-token lanes of a tokenwise verify layer
// attend in one split-KV flash op (build_mla_lane_batch_attention) instead of
// one op chain per lane plus the concatenation of their contexts.
static bool ds4_lane_batch_enabled() {
    static const bool enabled = ds4_env_flag("LUCE_DS4_LANE_BATCH");
    return enabled;
}

// Whether every single-token lane of a tokenwise verify layer takes the
// split-KV selection flash on the F16 segmented cache (the path
// build_mla_attention_lane_core hands to a DeepSeek4LaneDeferral). The lanes
// must share one padded compressed span so their mask rows line up.
static bool ds4_lane_batch_layer_ok(const DeepSeek4Weights & w, int il,
                                    const DeepSeek4LayerCache & lc,
                                    const DeepSeek4LayerCache & comp_lc,
                                    int padded, const ggml_tensor * identity_rows) {
    static const bool f16_kv_lanes = ds4_env_flag("LUCE_DS4_F16_KV_LANES");
    static const bool explicit_split = ds4_env_flag("LUCE_DS4_EXPLICIT_SPLIT");
    static const bool i32_repeat = ds4_env_flag("LUCE_CUDA_I32_REPEAT");
    static const bool no_split_kv = ds4_env_flag("GGML_CUDA_MLA_NO_SPLIT_KV") ||
                                    ds4_env_flag("GGML_DS4_FA_NO_SPLIT_KV");
    // Lanes past the sparse threshold leave the Explicit implementation.
    static const bool sparse_decode = ds4_env_flag("LUCE_DS4_SPARSE_DECODE_FLASH");
    const int ratio = (int) w.compress_ratios[(size_t) il];
    if (!ds4_lane_batch_enabled() || ratio <= 0 || padded <= 1 || sparse_decode ||
        !w.shared_index_topk || w.head_dim != 512 || w.n_rot != 64 ||
        !w.fused_verify_f16_kv || !f16_kv_lanes || !explicit_split ||
        no_split_kv || !ds4_segmented_kv_enabled(w) ||
        !lc.raw_kv || lc.raw_kv->type != GGML_TYPE_F16 ||
        !comp_lc.comp_kv || comp_lc.comp_kv->type != GGML_TYPE_F16) {
        return false;
    }
    // Lanes without a shared selection attend through the identity row list;
    // batching it repeats that list on the device (an I32 REPEAT).
    if (padded <= w.n_indexer_top_k &&
        (!identity_rows || padded > identity_rows->ne[0] || !i32_repeat)) {
        return false;
    }
    return true;
}

// `lc` owns the layer's raw ring; `comp_lc` holds the compressed rows it
// attends over (ds4_comp_cache: itself on V4 and at every kv source).
static DeepSeek4MlaLaneBindings deepseek4_contiguous_lane_bindings(
        const DeepSeek4Weights & w,
        int layer_idx,
        DeepSeek4LayerCache & lc,
        DeepSeek4LayerCache & comp_lc,
        int token_pos) {
    const int ratio = (int) w.compress_ratios[(size_t) layer_idx];
    DeepSeek4MlaLaneBindings lane;
    lane.history_mode = DeepSeek4MlaLaneBindings::HistoryMode::ContiguousRing;
    lane.raw_kv = lc.raw_kv;
    lane.comp_kv = comp_lc.comp_kv;
    lane.index_comp_kv = comp_lc.index_comp_kv;
    lane.attn_compressor = &comp_lc.attn_compressor;
    lane.indexer_compressor = &comp_lc.indexer_compressor;
    lane.write_comp = deepseek4_is_kv_source(w, layer_idx);
    lane.swa_floor = lc.swa_floor;
    const int committed = ds4_committed_comp_rows(w, comp_lc.n_comp);
    const int committed_index = ds4_committed_comp_rows(w, comp_lc.n_index_comp);
    lane.n_comp_live = ratio > 0
        ? ds4_comp_rows_used(comp_lc.comp_kv, committed, ratio, token_pos) : 0;
    lane.n_index_comp_live = comp_lc.index_comp_kv
        ? ds4_comp_rows_used(comp_lc.index_comp_kv, committed_index, ratio, token_pos) : 0;
    lane.n_comp_committed = committed;
    return lane;
}

static ggml_tensor * build_mla_attention_lane_core(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * cur,           // [n_embd, n_tokens]
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        const DeepSeek4MlaLaneBindings & lane,
        int layer_idx,
        int kv_start,
        int n_tokens,
        const DeepSeek4AttentionGraphInputs * cached_inputs,
        std::vector<DeepSeek4I32InputBinding> & i32_inputs,
        std::vector<DeepSeek4I32ArrayBinding> & i32_array_inputs,
        std::vector<DeepSeek4I64ArrayBinding> & i64_array_inputs,
        std::vector<DeepSeek4F32ArrayBinding> * f32_array_inputs = nullptr,
        DeepSeek4AttentionImpl attention_impl = DeepSeek4AttentionImpl::Explicit,
        const DeepSeek4PreparedProjectedLane * prepared = nullptr,
        ggml_tensor ** out_attn_context = nullptr,
        DeepSeek4SpecBoundaryCheckpointLayer * boundary_checkpoint = nullptr,
        vision::ImageSpanView image_spans = {},
        DeepSeek4LaneDeferral * deferral = nullptr) {

    const int n_embd    = w.n_embd;
    const int head_dim  = w.head_dim;
    const int n_head    = lane.head_count > 0 ? lane.head_count : w.n_head;
    ggml_tensor * attn_sinks_w = (L.attn_sinks && lane.head_count > 0)
        ? ggml_view_1d(ctx, L.attn_sinks, n_head,
                       (size_t) lane.head_begin * ggml_type_size(L.attn_sinks->type))
        : L.attn_sinks;
    const int n_rot     = w.n_rot;
    const int ratio     = w.compress_ratios[layer_idx];
    const bool gathered_history = lane.history_mode ==
        DeepSeek4MlaLaneBindings::HistoryMode::ChronologicalGathered;

    // Existing callers leave prepared null and emit the original prologue in
    // place. Only gathered paged concurrency supplies a q-wide projection.
    DeepSeek4PreparedProjectedLane projected;
    if (!prepared) {
        projected = build_mla_qkv_projection(ctx, cur, w, L, n_tokens, 0,
                                             lane.head_begin, lane.head_count);
    }

    // ── RoPE on Q and KV (tail rotation on last n_rot dims) ────────
    const Ds4RopeParams rope = ds4_rope_params(w, ratio);
    const float rope_freq = rope.freq;
    const float rope_scale = rope.scale;
    const float rope_ext = rope.ext;
    const float rope_attn = rope.attn;
    const int rope_n_ctx_orig = rope.n_ctx_orig;

    // Position tensor for this token batch
    ggml_tensor * rope_pos = prepared ? prepared->rope_pos
                                      : (cached_inputs ? cached_inputs->rope_pos : nullptr);
    if (!rope_pos) {
        rope_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(rope_pos);
        std::vector<int32_t> pos_vals(n_tokens);
        for (int i = 0; i < n_tokens; i++) pos_vals[i] = kv_start + i;
        i32_array_inputs.push_back({rope_pos, std::move(pos_vals)});
    }

    // D=512 flash prefill can rotate Q's 64-d tail inside the exact attention
    // kernel. This avoids materializing cont(nope), cont(tail), rope(tail),
    // and concat(nope, tail) while retaining the same F32 rounding boundary.
    // Cached decode/verification uses the standalone Q rotation. Fusing it
    // changes the adaptive sparse verifier's output even with identical
    // selected rows; keep the validated rounding/materialization boundary.
    // This does not disable sparse flash attention, native F16 KV, inverse
    // RoPE fusion, or the uncached prefill optimization.
    const bool fuse_q_rope = !cached_inputs &&
                             attention_impl != DeepSeek4AttentionImpl::Explicit &&
                             n_tokens > 1 && head_dim == 512 && n_rot == 64;
    if (prepared) {
        projected = *prepared;
    } else {
        build_mla_qkv_rope(
            ctx, projected, w, rope, n_tokens, rope_pos, fuse_q_rope);
    }
    ggml_tensor * qr = projected.normalized_q_lora;
    ggml_tensor * q = projected.q;
    ggml_tensor * kv = projected.kv;

    // ── Causal batched step (exact multi-token target semantics) ───
    // The target model is causal: token i must not attend to batch tokens
    // j > i, must see the compressed-row count as of its own position, and —
    // once the ring has wrapped — must still see the OLD contents of ring
    // slots that later batch tokens overwrite. Default ON for multi-token
    // steps on this path; LUCE_DS4_NO_CAUSAL_VERIFY=1 restores the legacy
    // (bidirectional) behavior for A/B comparison.
    const bool causal_batch = (n_tokens > 1) && !cached_inputs && f32_array_inputs &&
                              (image_spans.size || !ds4_env_flag("LUCE_DS4_NO_CAUSAL_VERIFY"));
    const bool layer_major_batch =
        causal_batch && attention_impl != DeepSeek4AttentionImpl::Explicit;
    ggml_tensor * old_rows_scratch = nullptr;
    ggml_tensor * old_rows_scratch_f16 = nullptr;
    int n_old_rows = 0;
    ggml_tensor * prior_rows_scratch = nullptr;
    ggml_tensor * prior_rows_scratch_f16 = nullptr;
    int n_prior_rows = gathered_history ? lane.n_raw_history : 0;
    const bool fused_causal = cached_inputs && cached_inputs->attn_row_mask && n_tokens > 1;
    // A floored raw window is only modelled by the batched chronological
    // snapshot below; every other path reads ring rows the floor excludes.
    if (lane.swa_floor > 0 && kv_start - lane.swa_floor < w.n_swa &&
        (gathered_history || fused_causal || !layer_major_batch)) {
        std::fprintf(stderr,
                     "[deepseek4] layer %d: a raw-window floor needs the batched prefill path\n",
                     layer_idx);
        return nullptr;
    }
    if (!gathered_history && fused_causal) {
        // Fused verify: ALWAYS q preserved rows so the topology is stable;
        // unwrapped/garbage rows are masked by the host-filled mask values.
        // One runtime-indexed gather of the q overwritten rows before
        // set_rows mutates the ring; the indices are refreshed on every
        // replay so a graph reused at a different raw-ring position stays
        // correct.
        GGML_ASSERT(cached_inputs->preserved_raw_rows &&
                    cached_inputs->preserved_raw_rows->ne[0] == n_tokens);
        old_rows_scratch = deepseek4_preserve_raw_rows(
            ctx, lane.raw_kv, cached_inputs->preserved_raw_rows);
        ggml_build_forward_expand(gf, old_rows_scratch);
        n_old_rows = n_tokens;
        old_rows_scratch_f16 = old_rows_scratch;
        old_rows_scratch = ds4_cast_if_needed(ctx, old_rows_scratch, GGML_TYPE_F32);
    } else if (!gathered_history && causal_batch && !layer_major_batch) {
        // Copy the to-be-overwritten rows FIRST; same-stream build order runs
        // these before the ring writes below.
        for (int ti = 0; ti < n_tokens; ti++) {
            if (kv_start + ti < w.n_swa) continue;   // slot never held an older pos
            ggml_tensor * slot = ggml_view_2d(
                ctx, lane.raw_kv, head_dim, 1, lane.raw_kv->nb[1],
                (size_t)((kv_start + ti) % w.n_swa) * lane.raw_kv->nb[1]);
            ggml_tensor * saved = ggml_cont(ctx, slot);
            ggml_build_forward_expand(gf, saved);
            old_rows_scratch = old_rows_scratch
                ? ggml_concat(ctx, old_rows_scratch, saved, 1) : saved;
            n_old_rows++;
        }
        if (old_rows_scratch) {
            old_rows_scratch = ds4_cast_if_needed(ctx, old_rows_scratch, GGML_TYPE_F32);
        }
    } else if (!gathered_history && layer_major_batch) {
        // Snapshot the chronological pre-chunk window before any ring writes.
        // Attention then consumes [prior F16 rows | current F32 rows], matching
        // the single-token path and avoiding an F16 round-trip for this chunk.
        n_prior_rows = std::min(std::max(0, kv_start - lane.swa_floor), w.n_swa);
        if (n_prior_rows > 0) {
            const int first = (kv_start - n_prior_rows) % w.n_swa;
            const int tail = std::min(n_prior_rows, w.n_swa - first);
            auto snapshot_span = [&](int row, int count) {
                ggml_tensor * span = ggml_view_2d(
                    ctx, lane.raw_kv, head_dim, count, lane.raw_kv->nb[1],
                    (size_t) row * lane.raw_kv->nb[1]);
                return ggml_cont(ctx, span);
            };
            prior_rows_scratch = snapshot_span(first, tail);
            if (tail < n_prior_rows) {
                prior_rows_scratch = ggml_concat(
                    ctx, prior_rows_scratch,
                    snapshot_span(0, n_prior_rows - tail), 1);
                prior_rows_scratch = ggml_cont(ctx, prior_rows_scratch);
            }
            ggml_build_forward_expand(gf, prior_rows_scratch);
            prior_rows_scratch_f16 = prior_rows_scratch;
            prior_rows_scratch = ds4_cast_if_needed(
                ctx, prior_rows_scratch, GGML_TYPE_F32);
        }
    }

    // ── Store ALL KV rows in the raw SWA ring ─────────────────────
    // For decode (n_tokens=1): write single row. For prefill: write all rows.
    ggml_tensor * raw_kv_source = lane.raw_kv;
    ggml_tensor * raw_kv_rows = lane.raw_write_rows
        ? lane.raw_write_rows
        : (cached_inputs ? cached_inputs->raw_kv_rows : nullptr);
    if (lane.current_raw_out) {
        *lane.current_raw_out = kv;
    }
    if (!lane.write_raw) {
        // Inactive/padding lanes intentionally have no cache mutation.
    } else if (deferral) {
        // Lane batch: the caller writes every lane's row after the one
        // attention op over all lanes has read the ring.
    } else if (raw_kv_rows) {
        ggml_tensor * kv_f32 = ggml_is_contiguous(kv) ? kv : ggml_cont(ctx, kv);
        raw_kv_source = ggml_set_rows(ctx, lane.raw_kv, kv_f32, raw_kv_rows);
        ggml_build_forward_expand(gf, raw_kv_source);
    } else {
        // The attention graph consumes the whole current ubatch directly.
        // Persist only its final SWA tail so every physical ring row is written
        // once, even when the ubatch is much larger than the 128-row ring.
        const int first_write = std::max(0, n_tokens - w.n_swa);
        const int n_write = n_tokens - first_write;
        if (n_write > 0) {
            const int ring_start = (kv_start + first_write) % w.n_swa;
            const int part1 = std::min(n_write, w.n_swa - ring_start);
            const int part2 = n_write - part1;
            ggml_tensor * kv_tail = ggml_view_2d(
                ctx, kv, head_dim, n_write, kv->nb[1], (size_t) first_write * kv->nb[1]);
            ggml_tensor * kv_tail_f16 = ggml_cast(ctx, kv_tail, GGML_TYPE_F16);
            ggml_tensor * src1 = ggml_view_2d(
                ctx, kv_tail_f16, head_dim, part1, kv_tail_f16->nb[1], 0);
            ggml_tensor * dst1 = ggml_view_2d(
                ctx, lane.raw_kv, head_dim, part1, lane.raw_kv->nb[1],
                (size_t) ring_start * lane.raw_kv->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, src1, dst1));
            if (part2 > 0) {
                ggml_tensor * src2 = ggml_view_2d(
                    ctx, kv_tail_f16, head_dim, part2, kv_tail_f16->nb[1],
                    (size_t) part1 * kv_tail_f16->nb[1]);
                ggml_tensor * dst2 = ggml_view_2d(
                    ctx, lane.raw_kv, head_dim, part2, lane.raw_kv->nb[1], 0);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, src2, dst2));
            }
        }
    }
    const int token_pos = kv_start + n_tokens - 1;

    // ── Learned compression update ──────────────────────────────────
    ggml_tensor * cur_last = ggml_view_2d(
        ctx, cur, n_embd, 1, cur->nb[1], (size_t)(n_tokens - 1) * cur->nb[1]);
    ggml_tensor * comp_kv_source = lane.comp_kv;
    ggml_tensor * index_comp_kv_source = lane.index_comp_kv;
    // V4.1: ratio 2 pools without APE, ratio 1 emits rms_norm(wkv · x) per
    // token with no state; kv sources that are index sources also write the
    // index key of each compressed row (from the pre-RoPE latent).
    const DeepSeek4Layer * latent_index =
        (L.indexer_k && lane.index_comp_kv) ? &L : nullptr;
    if (lane.write_comp && ratio > 0 && L.attn_compressor_kv) {
        build_compressor_step(ctx, gf, cur_last,
                              L.attn_compressor_ape,
                              L.attn_compressor_kv,
                              L.attn_compressor_gate,
                              L.attn_compressor_norm,
                              *lane.attn_compressor,
                              lane.comp_kv,
                              ratio,
                              head_dim,
                              token_pos,
                              w.n_rot,
                              w.rms_eps,
                              w.compress_rope_freq_base,
                              w.rope_scale_factor,
                              w.rope_yarn_beta_fast,
                              w.rope_yarn_beta_slow,
                              (int)w.rope_orig_ctx,
                              cached_inputs ? cached_inputs->attn_ape_row : nullptr,
                              cached_inputs ? cached_inputs->attn_state_rows : nullptr,
                              lane.comp_write_rows ? lane.comp_write_rows :
                                  (cached_inputs ? cached_inputs->attn_comp_rows : nullptr),
                              cached_inputs ? cached_inputs->attn_comp_pos : nullptr,
                              i64_array_inputs,
                              i32_array_inputs,
                              &comp_kv_source,
                              cached_inputs ? cached_inputs->flush_rows : nullptr,
                              (causal_batch || fused_causal) ? cur : nullptr,
                              n_tokens,
                              kv_start,
                              false,
                              lane.current_comp_out,
                              gathered_history,
                              prepared ? prepared->compressor_kv : nullptr,
                              prepared ? prepared->compressor_score : nullptr,
                              boundary_checkpoint
                                  ? &boundary_checkpoint->attn_kv_src : nullptr,
                              boundary_checkpoint
                                  ? &boundary_checkpoint->attn_kv_dst : nullptr,
                              boundary_checkpoint
                                  ? &boundary_checkpoint->attn_score_src : nullptr,
                              boundary_checkpoint
                                  ? &boundary_checkpoint->attn_score_dst : nullptr,
                              latent_index, lane.index_comp_kv, &index_comp_kv_source,
                              w.lora.get());
    }

    // Gathered paged concurrency always uses Explicit attention, whose
    // build_indexer_topk path is disabled. In that mode the indexer compressor
    // only writes state that no graph node reads, so omit the dead subgraph.
    const bool indexer_compressor_is_dead =
        gathered_history && attention_impl != DeepSeek4AttentionImpl::SparseFlash;
    if (lane.write_comp && ratio == 4 && L.indexer_compressor_kv &&
        !indexer_compressor_is_dead) {
        build_indexer_compressor_step(ctx, gf, cur_last, w, L,
                                      *lane.indexer_compressor, lane.index_comp_kv, token_pos,
                                      cached_inputs ? cached_inputs->index_ape_row : nullptr,
                                      cached_inputs ? cached_inputs->index_state_rows : nullptr,
                                      lane.index_comp_write_rows ? lane.index_comp_write_rows :
                                          (cached_inputs ? cached_inputs->index_comp_rows : nullptr),
                                      cached_inputs ? cached_inputs->index_comp_pos : nullptr,
                                      i64_array_inputs,
                                      i32_array_inputs,
                                      &index_comp_kv_source,
                                      cached_inputs ? cached_inputs->flush_rows : nullptr,
                                      (causal_batch || fused_causal) ? cur : nullptr,
                                      n_tokens,
                                      kv_start,
                                      attention_impl ==
                                          DeepSeek4AttentionImpl::SparseFlash,
                                      lane.current_index_comp_out,
                                      gathered_history,
                                      boundary_checkpoint);
    }

    // ── MLA Dot-Product Attention (SWA + compressed KV) ────────────
    // q: [head_dim, n_head, n_tokens] (after RoPE)
    // raw_kv: [head_dim, n_swa] F16 persistent ring buffer (single KV head, shared)
    // comp_kv: [head_dim, comp_cap] F16 compressed rows.
    // n_raw = min(kv_start + n_tokens, n_swa)
    const bool masked_kv = cached_inputs && cached_inputs->attn_row_mask;
    // A reader of a shared cache sees the row its kv source emitted for this
    // token earlier in the graph, so the emit depends on the lane, not on
    // whether this layer runs the compressor.
    const bool gathered_emits_comp = gathered_history && lane.write_raw &&
        ratio > 0 && ((token_pos + 1) % ratio) == 0;
    const int n_comp_live = gathered_history
        ? lane.n_comp_history + (gathered_emits_comp ? 1 : 0) : lane.n_comp_live;
    ggml_tensor * comp_history_source = gathered_history
        ? lane.comp_history : comp_kv_source;
    ggml_tensor * index_comp_history_source = gathered_history
        ? lane.index_comp_history : index_comp_kv_source;
    ggml_tensor * gathered_emitted_comp = nullptr;
    if (gathered_emits_comp) {
        // Gather through the post-update source to make the compressor write a
        // graph dependency.  Reading the F16 cache row preserves ordinary q=1
        // rounding at a boundary instead of feeding the transient F32 pool.
        gathered_emitted_comp = ggml_get_rows(
            ctx, comp_kv_source, lane.comp_read_rows);
        if (!lane.comp_history) {
            comp_history_source = gathered_emitted_comp;
        }
        if (ratio == 4 || (w.shared_index_topk && lane.index_comp_history)) {
            ggml_tensor * index_emitted = ggml_get_rows(
                ctx, index_comp_kv_source, lane.index_comp_read_rows);
            if (lane.index_comp_history &&
                lane.index_comp_history->type == GGML_TYPE_F16) {
                index_emitted = ds4_cast_if_needed(
                    ctx, index_emitted, GGML_TYPE_F16);
            }
            index_comp_history_source = lane.index_comp_history
                ? ggml_concat(ctx, lane.index_comp_history, index_emitted, 1)
                : index_emitted;
        }
    }
    ggml_tensor * indexer_topk = nullptr;
    // V4 runs its ratio-4 indexer on the sparse attention paths. With
    // shared_index_topk (V4.1) an index source selects on every path and
    // hands its selection to the layers after it (idx_src), which attend
    // over exactly those rows (model.py Attention._compress_topk_idxs).
    const bool shared_selection = w.shared_index_topk && ratio > 0;
    const bool selects_topk = shared_selection
        ? deepseek4_is_index_source(w, layer_idx)
        : attention_impl == DeepSeek4AttentionImpl::SparseFlash &&
          ratio == 4 && f32_array_inputs;
    // After the candidate source the carrier holds its candidate blocks
    // below the selection: [top_k + candidate_topk_blocks, n_tokens], in the
    // graph (fused, paged) or in Ds4IndexSelectionStore (host paths).
    const int n_candidate_rows = w.candidate_source_layer >= 0 ? w.candidate_topk_blocks : 0;
    ggml_tensor * const carrier_in = lane.index_selection ? *lane.index_selection : nullptr;
    // A lane-batch caller that selects for all lanes stands in for this
    // lane's selection (and for the index source's scoring).
    const bool external_selection = deferral && deferral->external_selection;
    if (shared_selection && !selects_topk && carrier_in && !external_selection) {
        // A selection exists only while a query sees more than top_k rows,
        // the same condition under which the index source built it.
        if (n_comp_live > w.n_indexer_top_k && carrier_in->ne[1] == n_tokens) {
            GGML_ASSERT(carrier_in->ne[0] == w.n_indexer_top_k ||
                        carrier_in->ne[0] == w.n_indexer_top_k + n_candidate_rows);
            indexer_topk = carrier_in->ne[0] == w.n_indexer_top_k ? carrier_in
                : ggml_cont(ctx, ggml_view_2d(ctx, carrier_in, w.n_indexer_top_k, n_tokens,
                                              carrier_in->nb[1], 0));
        }
    }
    if (selects_topk && !external_selection) {
        int n_index_comp = 0;
        ggml_tensor * index_visibility_mask = nullptr;
        if (gathered_history) {
            n_index_comp = lane.n_index_comp_history +
                (gathered_emits_comp ? 1 : 0);
            if (masked_kv && n_index_comp > 0) {
                // Bucketed histories pad the compressed rows; the lane's mask
                // [raw history | current rows | compressed rows] hides them.
                index_visibility_mask = ggml_cont(ctx, ggml_view_2d(
                    ctx, cached_inputs->attn_row_mask, n_index_comp, n_tokens,
                    cached_inputs->attn_row_mask->nb[1],
                    (size_t) (lane.n_raw_history + n_tokens) * sizeof(float)));
            }
        } else {
            const int n_index_comp_live = lane.n_index_comp_live;
            // Attention and index compression advance together at ratio 4.
            GGML_ASSERT(lane.index_comp_kv && index_comp_kv_source);
            GGML_ASSERT(n_index_comp_live == n_comp_live);
            GGML_ASSERT(!masked_kv ||
                        cached_inputs->padded_comp <= lane.index_comp_kv->ne[1]);
            n_index_comp = masked_kv
                ? cached_inputs->padded_comp
                : n_index_comp_live;
            if (masked_kv && n_index_comp > 0) {
                // Each verifier lane owns a full causal-mask column. Preserve
                // the per-lane compressed visibility when compacting it.
                index_visibility_mask = ggml_cont(ctx, ggml_view_2d(
                    ctx, cached_inputs->attn_row_mask,
                    n_index_comp, n_tokens,
                    cached_inputs->attn_row_mask->nb[1],
                    (size_t) w.n_swa * sizeof(float)));
            }
        }
        // Gathered histories arrive as F32 rows (GET_ROWS); the scorer reads
        // the F16 cache format, which holds them exactly.
        if (index_comp_history_source && index_comp_history_source->type != GGML_TYPE_F16) {
            index_comp_history_source = ggml_cast(ctx, index_comp_history_source, GGML_TYPE_F16);
        }
        const bool uses_candidates = shared_selection && n_candidate_rows > 0 &&
            layer_idx >= w.candidate_source_layer;
        DeepSeek4IndexCandidates candidates;
        candidates.source = uses_candidates && layer_idx == w.candidate_source_layer;
        if (uses_candidates && !candidates.source && carrier_in &&
            carrier_in->ne[0] == w.n_indexer_top_k + n_candidate_rows) {
            candidates.blocks = ggml_view_2d(
                ctx, carrier_in, n_candidate_rows, carrier_in->ne[1], carrier_in->nb[1],
                (size_t) w.n_indexer_top_k * sizeof(int32_t));
        }
        indexer_topk = deepseek4_build_indexer_topk(
            ctx, qr, cur, w, L, index_comp_history_source,
            n_index_comp, kv_start, n_tokens, ratio, rope_pos,
            index_visibility_mask,
            i32_array_inputs, uses_candidates ? &candidates : nullptr);
        if (shared_selection && lane.index_selection) {
            *lane.index_selection = indexer_topk && candidates.blocks
                ? ggml_concat(ctx, indexer_topk, ggml_cont(ctx, candidates.blocks), 0)
                : indexer_topk;
        }
    }
    // A short-context verify lane without a selection attends to every
    // compressed row: give it the identity row list so it runs the split-KV
    // flash schedule on the F16 cache (LUCE_DS4_EXPLICIT_SPLIT).
    if (!indexer_topk && !external_selection && cached_inputs && cached_inputs->identity_rows &&
        masked_kv && n_tokens == 1 && attention_impl == DeepSeek4AttentionImpl::Explicit &&
        w.shared_index_topk && head_dim == 512 && n_rot == 64 && !image_spans.size &&
        cached_inputs->padded_comp > 1 &&
        cached_inputs->padded_comp <= (int) cached_inputs->identity_rows->ne[0]) {
        indexer_topk = ggml_view_2d(ctx, cached_inputs->identity_rows,
                                    cached_inputs->padded_comp, 1,
                                    (size_t) cached_inputs->padded_comp * sizeof(int32_t), 0);
    }
    const bool has_selection = indexer_topk != nullptr || external_selection;
    // Maskless indexed prefill admission. This repeats the kernel's
    // ratio4_causal support check in fattn.cu exactly (indexed-row capacity,
    // chronological prior window, completed compressed-row frontier): the
    // maskless op is only built when the kernel would accept it, otherwise
    // the explicit-mask path is built. Layer-major graphs execute directly,
    // so an op the kernel rejects would abort instead of falling back.
    // V4 takes it on its ratio-4 sparse prefill; V4.1, which selects on
    // every compressed layer, on any layer-major batch at the layer's ratio
    // (ggml_flash_attn_ext_set_ds4_causal_ratio): no [rows, tokens] mask.
    constexpr int maskless_indexed_rows_cap = 512;  // fattn.cu top-k scan width
    const bool maskless_indexed_layer = ratio > 0 &&
        (w.shared_index_topk ? attention_impl != DeepSeek4AttentionImpl::Explicit
                             : attention_impl == DeepSeek4AttentionImpl::SparseFlash && ratio == 4);
    const bool maskless_sparse_prefill =
        maskless_indexed_layer &&
        layer_major_batch && !gathered_history && !image_spans.size &&
        indexer_topk && n_tokens > w.n_swa &&
        indexer_topk->ne[0] <= maskless_indexed_rows_cap &&
        n_prior_rows == std::min(kv_start, w.n_swa) &&
        n_comp_live == (kv_start + n_tokens) / ratio;
    // F16 K/V transport for long flash prefill (sparse, or V4.1's dense
    // prefill over its shared selection). F16 rounding of the prefill rows
    // changes the DSpark target features, so it is only used where it was
    // qualified: the gfx1151 sparse-prefill profile defaults it on and
    // LUCE_DS4_PREFILL_F16_KV_ALL=0 is the kill switch; everywhere else
    // prefill keeps the F32 rows.
    const bool f16_sparse_prefill =
        attention_impl != DeepSeek4AttentionImpl::Explicit &&
        layer_major_batch && !gathered_history &&
        n_tokens > w.n_swa &&
        ds4_env_flag("LUCE_DS4_PREFILL_F16_KV_ALL");
    // Stable path reads the full physical ring (masking not-yet-written slots)
    // and a padded compressed-row span; the plain path reads only valid rows.
    const int n_raw = gathered_history ? lane.n_raw_history + n_tokens
                    : masked_kv ? w.n_swa
                    : layer_major_batch ? n_prior_rows + n_tokens
                    : std::min(kv_start + n_tokens, w.n_swa);
    const int n_comp_attn = masked_kv ? cached_inputs->padded_comp : n_comp_live;
    const int n_attn = n_raw + n_comp_attn + n_old_rows;
    const float kq_scale = 1.0f / sqrtf((float)head_dim);

    // Get valid KV rows. For single-token decode, include the current in-graph
    // KV row directly; otherwise attention can race the side-effecting cache
    // write and see the previous contents of the raw KV slot.
    auto raw_kv_view = [&](int row, int count) -> ggml_tensor * {
        ggml_tensor * view = ggml_view_2d(
            ctx, lane.raw_kv, head_dim, count, lane.raw_kv->nb[1],
            (size_t)row * lane.raw_kv->nb[1]);
        return ds4_cast_if_needed(ctx, view, GGML_TYPE_F32);
    };

    ggml_tensor * kv_attn = nullptr;
    if (lane.prepared_raw_attention) {
        kv_attn = lane.prepared_raw_attention;
    } else if (gathered_history) {
        ggml_tensor * current = ds4_cast_if_needed(ctx, kv, GGML_TYPE_F32);
        if (lane.n_raw_history > 0 && lane.raw_history) {
            ggml_tensor * history = ggml_view_2d(
                ctx, lane.raw_history, head_dim, lane.n_raw_history,
                lane.raw_history->nb[1], 0);
            history = ds4_cast_if_needed(ctx, history, GGML_TYPE_F32);
            kv_attn = ggml_concat(ctx, history, current, 1);
        } else {
            kv_attn = current;
        }
    } else if (masked_kv) {
        // Fused stable-KV path: read the full physical ring; rows not yet
        // written are masked to -1e30 in the score matrix (exact 0 after
        // softmax). Only the fused decode graph sets attn_row_mask. Read
        // through the set_rows result so the current row's in-graph write is
        // ordered before this read.
        ggml_tensor * ring = ggml_view_2d(
            ctx, raw_kv_source, head_dim, w.n_swa, raw_kv_source->nb[1], 0);
        kv_attn = ds4_cast_if_needed(ctx, ring, GGML_TYPE_F32);
    } else if (layer_major_batch) {
        // Current rows stay F32 unless the qualified F16 transport is on
        // (f16_sparse_prefill): rounding the whole prefill KV to F16 changes
        // the target features consumed by the DSpark draft.
        ggml_tensor * current = ds4_cast_if_needed(
            ctx, kv,
            f16_sparse_prefill ? GGML_TYPE_F16 : GGML_TYPE_F32);
        ggml_tensor * prior = f16_sparse_prefill
            ? prior_rows_scratch_f16 : prior_rows_scratch;
        kv_attn = prior
            ? ggml_concat(ctx, prior, current, 1)
            : current;
    } else if (n_tokens == 1) {
        ggml_tensor * cur_kv = ds4_cast_if_needed(ctx, kv, GGML_TYPE_F32);
        if (n_raw == w.n_swa && raw_kv_rows) {
            // Once the ring is full, use a stable physical row order. The
            // cached q=1 graph is first built at position n_swa-1 and then
            // reused across every wrap position, so chronological views baked
            // into that first topology become stale. Insert the current F32
            // KV at its runtime row in an F32 snapshot instead. The tokenwise
            // prefill helper takes the same branch and row ordering.
            ggml_tensor * ring = ggml_view_2d(
                ctx, lane.raw_kv, head_dim, w.n_swa, lane.raw_kv->nb[1], 0);
            ring = ds4_cast_if_needed(ctx, ring, GGML_TYPE_F32);
            kv_attn = ggml_set_rows(ctx, ring, cur_kv, raw_kv_rows);
            ggml_build_forward_expand(gf, kv_attn);
        } else if (n_raw > 1) {
            ggml_tensor * prev = nullptr;
            DeepSeek4RawRingSpan spans[2];
            const int n_spans =
                deepseek4_previous_raw_ring_spans(kv_start, w.n_swa, spans);
            for (int i = 0; i < n_spans; ++i) {
                ggml_tensor * span = raw_kv_view(spans[i].row, spans[i].count);
                prev = prev ? ggml_concat(ctx, prev, span, 1) : span;
            }
            kv_attn = prev ? ggml_concat(ctx, prev, cur_kv, 1) : cur_kv;
        } else {
            kv_attn = cur_kv;
        }
    } else {
        kv_attn = raw_kv_view(0, n_raw);
    }
    // LUCE_DS4_F16_KV_LANES=1: single-token lanes keep F16 K/V too.
    // Not for a gathered (paged) lane: its rows are already staged in
    // chronological order with the current row (kv_attn above), padded to a
    // multiple of 16 under a mask laid out for that order, and its
    // raw_kv_source is the flat pool of every slot's ring. Reading that pool
    // from row 0 would attend slot 0's ring instead of this lane's, and even
    // slot 0's own rows in ring order rather than in the mask's.
    static const bool f16_kv_lanes = ds4_env_flag("LUCE_DS4_F16_KV_LANES");
    const bool fused_verify_f16_kv = w.fused_verify_f16_kv && !gathered_history &&
        masked_kv && (n_tokens > 1 || f16_kv_lanes) &&
        kv_attn->type == GGML_TYPE_F32 &&
        raw_kv_source->type == GGML_TYPE_F16 &&
        (!comp_history_source ||
         comp_history_source->type == GGML_TYPE_F16) &&
        (!old_rows_scratch_f16 ||
         old_rows_scratch_f16->type == GGML_TYPE_F16);
    const bool fused_explicit_f16_kv = fused_verify_f16_kv &&
        attention_impl == DeepSeek4AttentionImpl::Explicit;
    const bool fused_sparse_f16_kv = fused_verify_f16_kv &&
        attention_impl == DeepSeek4AttentionImpl::SparseFlash;
    // Explicit lanes with a V4.1 shared selection run on the D=512 flash
    // kernel too (selection_flash below); LUCE_DS4_EXPLICIT_SPLIT keeps their
    // K/V in F16 there.
    static const bool explicit_split = ds4_env_flag("LUCE_DS4_EXPLICIT_SPLIT");
    const bool explicit_selection_f16_kv = explicit_split && fused_explicit_f16_kv &&
        w.shared_index_topk && has_selection && head_dim == 512 &&
        n_rot == 64 && !image_spans.size;
    // Segmented K/V is a device-class default (HIP backends), with
    // GGML_CUDA_MLA_SEGMENTED_KV=0 as the graph-side kill switch. The two
    // NO_SPLIT_KV flags below are the kernel's own split-KV kill switches
    // (ds4-env.cuh); repeating them here keeps the graph from handing
    // segments to a kernel that will not consume them.
    const bool segmented_kv_enabled = ds4_segmented_kv_enabled(w);
    // Ratio-4 verification already has an exact mask-derived selected-row
    // list. Keep raw, compressed, and preserved overwritten rows as separate
    // dependencies and let the native split-KV kernel address them directly.
    // This removes two O(context) concatenations per indexed layer/step.
    const bool segmented_sparse_f16_kv =
        (fused_sparse_f16_kv || explicit_selection_f16_kv) &&
        segmented_kv_enabled && has_selection && n_tokens <= 8 &&
        n_comp_attn > 0 && comp_history_source &&
        (old_rows_scratch_f16 || n_comp_attn > 1) &&
        !ds4_env_flag("GGML_CUDA_MLA_NO_SPLIT_KV") &&
        !ds4_env_flag("GGML_DS4_FA_NO_SPLIT_KV");
    // Paged gathered decode with a V4.1 shared top-k selection: consume the
    // kv_source-shared F16 compressed stage and any newly emitted row directly
    // via split-KV segments, eliminating both per-layer O(context) concats.
    const bool gathered_segmented_f16_kv =
        gathered_history && w.shared_index_topk && has_selection &&
        n_tokens == 1 && head_dim == 512 && n_rot == 64 && !image_spans.size &&
        lane.comp_history_f16 && lane.comp_history_f16->type == GGML_TYPE_F16 &&
        n_comp_attn > 1 &&
        n_comp_attn == lane.n_comp_history + (gathered_emits_comp ? 1 : 0) &&
        (!gathered_emits_comp || (lane.n_comp_history > 0 && gathered_emitted_comp)) &&
        !old_rows_scratch && !old_rows_scratch_f16 &&
        segmented_kv_enabled &&
        !ds4_env_flag("GGML_CUDA_MLA_NO_SPLIT_KV") &&
        !ds4_env_flag("GGML_DS4_FA_NO_SPLIT_KV");
    const bool use_segmented_f16_kv =
        segmented_sparse_f16_kv || gathered_segmented_f16_kv;
    ggml_tensor * segmented_kv_comp = nullptr;
    ggml_tensor * segmented_kv_tail = nullptr;
    if (gathered_segmented_f16_kv) {
        kv_attn = ds4_cast_if_needed(ctx, kv_attn, GGML_TYPE_F16);
        if (gathered_emits_comp) {
            segmented_kv_comp = ggml_view_2d(
                ctx, lane.comp_history_f16, head_dim, lane.n_comp_history,
                lane.comp_history_f16->nb[1], 0);
            segmented_kv_tail = ds4_cast_if_needed(
                ctx, gathered_emitted_comp, GGML_TYPE_F16);
        } else {
            segmented_kv_comp = ggml_view_2d(
                ctx, lane.comp_history_f16, head_dim, n_comp_attn - 1,
                lane.comp_history_f16->nb[1], 0);
            segmented_kv_tail = ggml_view_2d(
                ctx, lane.comp_history_f16, head_dim, 1,
                lane.comp_history_f16->nb[1],
                (size_t) (n_comp_attn - 1) * lane.comp_history_f16->nb[1]);
        }
    } else if (fused_explicit_f16_kv || fused_sparse_f16_kv) {
        // DS4's persistent MLA caches are already F16. Feed those tensors
        // directly to the attention implementation instead of casting the
        // entire long-context cache to F32 on every verifier step.
        // Current writes are consumed through their set_rows results, while
        // preserved overwritten rows retain the same cached F16 values.
        kv_attn = ggml_view_2d(
            ctx, raw_kv_source, head_dim, n_raw, raw_kv_source->nb[1], 0);
        if (n_comp_attn > 0 && comp_history_source) {
            ggml_tensor * comp = ggml_view_2d(
                ctx, comp_history_source, head_dim, n_comp_attn,
                comp_history_source->nb[1], 0);
            if (segmented_sparse_f16_kv && !old_rows_scratch_f16) {
                // No preserved rows (single-token lane): the last
                // compressed row is the tail segment, so the logical
                // [raw | compressed] sequence is unchanged.
                segmented_kv_comp = ggml_view_2d(
                    ctx, comp_history_source, head_dim, n_comp_attn - 1,
                    comp_history_source->nb[1], 0);
                segmented_kv_tail = ggml_view_2d(
                    ctx, comp_history_source, head_dim, 1,
                    comp_history_source->nb[1],
                    (size_t) (n_comp_attn - 1) * comp_history_source->nb[1]);
            } else if (segmented_sparse_f16_kv) {
                segmented_kv_comp = comp;
            } else {
                kv_attn = ggml_concat(ctx, kv_attn, comp, 1);
            }
        }
        if (old_rows_scratch_f16) {
            if (segmented_sparse_f16_kv) {
                segmented_kv_tail = old_rows_scratch_f16;
            } else {
                kv_attn = ggml_concat(
                    ctx, kv_attn, old_rows_scratch_f16, 1);
            }
        }
        static std::atomic<bool> explicit_f16_kv_logged{false};
        static std::atomic<bool> sparse_f16_kv_logged{false};
        std::atomic<bool> & logged = fused_sparse_f16_kv
            ? sparse_f16_kv_logged : explicit_f16_kv_logged;
        static std::atomic<bool> selection_f16_kv_logged{false};
        if (explicit_selection_f16_kv &&
            !selection_f16_kv_logged.exchange(true)) {
            std::fprintf(stderr,
                "[deepseek4] explicit selection F16 K/V active: tokens=%d "
                "compressed=%d segmented=%s\n", n_tokens, n_comp_attn,
                segmented_sparse_f16_kv ? "yes" : "no");
        }
        if (!logged.exchange(true)) {
            std::fprintf(stderr,
                "[deepseek4] fused %s F16 K/V active: tokens=%d "
                "compressed=%d segmented=%s\n",
                fused_sparse_f16_kv ? "sparse" : "explicit",
                n_tokens, n_comp_attn,
                segmented_sparse_f16_kv ? "yes" : "no");
        }
    } else {
        if (gathered_emits_comp && lane.comp_history && gathered_emitted_comp) {
            comp_history_source = ggml_concat(
                ctx, lane.comp_history, gathered_emitted_comp, 1);
        }
        if (n_comp_attn > 0 && comp_history_source) {
            ggml_tensor * comp = ggml_view_2d(
                ctx, comp_history_source, head_dim, n_comp_attn,
                comp_history_source->nb[1], 0);
            comp = ds4_cast_if_needed(
                ctx, comp,
                f16_sparse_prefill ? GGML_TYPE_F16 : GGML_TYPE_F32);
            kv_attn = ggml_concat(ctx, kv_attn, comp, 1);
        }
        if (old_rows_scratch) {
            kv_attn = ggml_concat(ctx, kv_attn, old_rows_scratch, 1);
        }
    }
    // kv_attn: [head_dim, n_attn]

    // Build one additive mask tensor and share it between the explicit and
    // flash-attention implementations. ggml flash attention expects
    // [n_kv,n_query] F16; the explicit path broadcasts the same values over
    // heads in F32.
    ggml_tensor * score_mask = nullptr;
    int raw_score_capacity = w.n_swa;
    // Ratio-4 sparse prefill already carries the authoritative compressed
    // row IDs. The CUDA/HIP kernel can derive the raw causal window and the
    // completed compressed-row frontier from kv_start and the query index.
    // Keep every other attention shape on the explicit mask contract.
    // The F16 K/V transport already rounds what the 2K bands keep exact,
    // so it takes the whole batch in one F16 pass instead.
    const bool exact_numerical_bands =
        attention_impl == DeepSeek4AttentionImpl::DenseFlash &&
        causal_batch && !f16_sparse_prefill &&
        n_tokens > DS4_NUMERICAL_PREFILL_BAND &&
        n_tokens <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS;
    // A shared selection (V4.1) always runs on the D=512 flash kernel, which
    // reads only the selected compressed rows: the lane's mask keeps the
    // causal visibility and the selection names the rows (the 2K numerical
    // bands attach each band's slice below).
    const bool selection_flash = w.shared_index_topk && has_selection &&
        head_dim == 512 && n_rot == 64 && !image_spans.size;
    const bool direct_indexer_topk = ratio == 4
        ? indexer_topk && !image_spans.size &&
          (maskless_sparse_prefill || ds4_env_flag("LUCE_DS4_DIRECT_INDEXER_TOPK"))
        : selection_flash && !exact_numerical_bands;
    // Only the maskless indexed prefill derives visibility without a mask.
    const bool maskless_direct = direct_indexer_topk &&
        (!selection_flash || maskless_sparse_prefill);
    // Layer-major, non-indexed layers can skip the quadratic causal mask:
    // their KV layout is [prior chronological window | current batch], so
    // the kernel derives the exact causal window from kv_start and the query
    // index (ggml_flash_attn_ext_set_ds4_causal_ratio). Part of the gfx1151
    // sparse-prefill profile (LUCE_DS4_DIRECT_CONTIGUOUS_CAUSAL=0 is the
    // kill switch); measured +10% prefill at 8K with identical output.
    //
    // Admission repeats the kernel's own checks so the graph never emits an
    // analytic-causal op fattn.cu would reject: the compact four-head kernel
    // must fit two blocks in LDS (compact_group4_shmem: four heads, 256
    // threads, per-head visibility bounds, forward-RoPE scratch, 24 KiB
    // limit), and ratio >= 64 layers instead take the dense high-ratio
    // streaming kernel (F16 shared K/V, D=512, 64-wide RoPE tail, gated by
    // GGML_CUDA_MLA_DENSE_HIGH_RATIO and GGML_CUDA_MLA_DENSE_WMMA).
    constexpr int analytic_causal_heads = 4;
    constexpr int analytic_causal_threads = 256;
    constexpr int analytic_causal_bounds_per_head = 4;
    constexpr int analytic_causal_rope_scratch_per_head = 64;
    constexpr size_t analytic_causal_lds_limit = 24u * 1024u;
    const int analytic_causal_score_rows = w.n_swa + n_comp_attn;
    const size_t analytic_causal_shmem =
        ((size_t) analytic_causal_heads * analytic_causal_score_rows +
         (size_t) analytic_causal_heads * analytic_causal_threads) *
            sizeof(float) +
        (size_t) analytic_causal_heads * analytic_causal_bounds_per_head *
            sizeof(int) +
        (size_t) analytic_causal_heads * analytic_causal_rope_scratch_per_head *
            sizeof(float);
    const bool streaming_dense_high_ratio =
        f16_sparse_prefill && ratio >= 64 && head_dim == 512 && n_rot == 64 &&
        ds4_env_flag("GGML_CUDA_MLA_DENSE_HIGH_RATIO") &&
        ds4_env_flag("GGML_CUDA_MLA_DENSE_WMMA");
    const bool direct_contiguous_causal = layer_major_batch &&
        !gathered_history && !indexer_topk && !image_spans.size && n_tokens > w.n_swa &&
        (ratio == 0 || ratio > 1) &&
        (analytic_causal_shmem <= analytic_causal_lds_limit ||
         streaming_dense_high_ratio) &&
        ds4_env_flag("LUCE_DS4_DIRECT_CONTIGUOUS_CAUSAL");
    if (!exact_numerical_bands) {
        if (masked_kv && n_tokens > 1) {
            score_mask = ggml_reshape_2d(ctx, cached_inputs->attn_row_mask,
                                         n_attn, n_tokens);
        } else if (masked_kv) {
            score_mask = ggml_reshape_2d(ctx, cached_inputs->attn_row_mask,
                                         n_attn, 1);
        } else if (layer_major_batch && !maskless_sparse_prefill &&
                   !direct_contiguous_causal) {
            // Per-token causal mask over [prior rows | current rows | comp rows].
            ggml_tensor * cmask = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_attn, 1, n_tokens);
            ggml_set_input(cmask);
            std::vector<float> mvals((size_t) n_attn * n_tokens, 0.0f);
            for (int i = 0; i < n_tokens; i++) {
                const int pos_i = kv_start + i;
                float * col = mvals.data() + (size_t) i * n_attn;
                const int min_pos = pos_i - w.n_swa + 1;
                const auto * image = vision::image_block_at(image_spans, uint64_t(pos_i));
                const int64_t image_begin = image ? int64_t(image->visible_begin) : -1;
                const int64_t image_end = image ? int64_t(image->visible_end) : -1;
                for (int r = 0; r < n_prior_rows; ++r) {
                    const int prior_pos = kv_start - n_prior_rows + r;
                    bool visible = prior_pos >= min_pos;
                    if (image_spans.size && !vision::raw_key_visible(
                            pos_i, prior_pos, w.n_swa, image_begin, image_end, visible)) return nullptr;
                    if (!visible) col[r] = -1e30f;
                }
                for (int t = 0; t < n_tokens; ++t) {
                    const int current_pos = kv_start + t;
                    bool visible = t <= i && current_pos >= min_pos;
                    if (image_spans.size && !vision::raw_key_visible(
                            pos_i, current_pos, w.n_swa, image_begin, image_end, visible)) return nullptr;
                    if (!visible) col[n_prior_rows + t] = -1e30f;
                }
                if (image_spans.size) {
                    int first = n_raw, last = -1;
                    for (int r = 0; r < n_raw; ++r) {
                        if (col[r] == 0.0f) { first = std::min(first, r); last = r; }
                    }
                    raw_score_capacity = std::max(raw_score_capacity, last - first + 1);
                }
                if (n_comp_attn > 0) {
                    const int vis = gathered_history ? n_comp_attn
                        : ds4_comp_rows_used(
                            lane.comp_kv, lane.n_comp_committed, ratio, pos_i);
                    for (int c = vis; c < n_comp_attn; c++) col[n_raw + c] = -1e30f;
                }
            }
            f32_array_inputs->push_back({cmask, std::move(mvals)});
            score_mask = ggml_reshape_2d(ctx, cmask, n_attn, n_tokens);
        } else if (causal_batch && !layer_major_batch) {
            // Speculative verification keeps the physical ring order and
            // appends snapshots of rows overwritten by later batch tokens.
            ggml_tensor * cmask = ggml_new_tensor_3d(
                ctx, GGML_TYPE_F32, n_attn, 1, n_tokens);
            ggml_set_input(cmask);
            std::vector<float> mvals((size_t) n_attn * n_tokens, 0.0f);
            const int end = kv_start + n_tokens;
            for (int i = 0; i < n_tokens; ++i) {
                const int pos_i = kv_start + i;
                float * col = mvals.data() + (size_t) i * n_attn;
                for (int r = 0; r < n_raw; ++r) {
                    const int pos_r = end <= w.n_swa
                        ? r
                        : (end - 1) - ((end - 1 - r) % w.n_swa);
                    if (pos_r > pos_i) col[r] = -1e30f;
                }
                if (n_comp_attn > 0) {
                    const int visible = gathered_history ? n_comp_attn
                        : ds4_comp_rows_used(
                            lane.comp_kv, lane.n_comp_committed, ratio, pos_i);
                    for (int c = visible; c < n_comp_attn; ++c) {
                        col[n_raw + c] = -1e30f;
                    }
                }
                int old_row = 0;
                for (int t = 0; t < n_tokens; ++t) {
                    if (kv_start + t < w.n_swa) continue;
                    if (t <= i) {
                        col[n_raw + n_comp_attn + old_row] = -1e30f;
                    }
                    ++old_row;
                }
            }
            f32_array_inputs->push_back({cmask, std::move(mvals)});
            score_mask = ggml_reshape_2d(ctx, cmask, n_attn, n_tokens);
        }
    }
    if (indexer_topk) {
        indexer_topk = deepseek4_indexed_attention_rows(
            ctx, indexer_topk, n_comp_attn, n_old_rows);
    }
    // Preserve appended raw verifier rows as well as the learned top-k set.
    // Numerical bands apply the selection to each band's own mask below.
    if (indexer_topk && !exact_numerical_bands) {
        if (!score_mask && !maskless_direct && f32_array_inputs) {
            score_mask = ggml_new_tensor_2d(
                ctx, GGML_TYPE_F32, n_attn, n_tokens);
            ggml_set_input(score_mask);
            f32_array_inputs->push_back({
                score_mask,
                std::vector<float>((size_t) n_attn * n_tokens, 0.0f),
            });
        } else if (!score_mask && !maskless_direct) {
            // Graphs without host-filled inputs (cached and verify lanes)
            // see every row: an all-zero base mask built in the graph.
            ggml_tensor * zero = ggml_scale(
                ctx, ggml_arange(ctx, 0.0f, (float) n_attn, 1.0f), 0.0f);
            score_mask = ggml_repeat(
                ctx, ggml_reshape_2d(ctx, zero, n_attn, 1),
                ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_attn, n_tokens));
        }
        if (!direct_indexer_topk) {
            score_mask = ggml_ds4_indexer_mask(
                ctx, ggml_cont(ctx, score_mask), indexer_topk, n_raw);
        }
    }
    if (deferral) {
        // Lane batch: the caller admits only layers whose lanes take the
        // split-KV selection flash below on the F16 segmented cache, so the
        // batched op reproduces each lane's op exactly. Anything else is a
        // contract violation; fail the build rather than change arithmetic.
        const bool selection_ok = external_selection
            ? indexer_topk == nullptr
            : indexer_topk && indexer_topk->ne[1] == 1;
        const bool batchable = n_tokens == 1 && masked_kv && score_mask &&
            selection_flash && direct_indexer_topk && !exact_numerical_bands &&
            !maskless_direct && explicit_selection_f16_kv && segmented_sparse_f16_kv &&
            segmented_kv_comp && segmented_kv_tail && !old_rows_scratch_f16 &&
            attention_impl == DeepSeek4AttentionImpl::Explicit && n_raw == w.n_swa &&
            raw_score_capacity == w.n_swa && comp_history_source && n_comp_attn > 1 &&
            selection_ok;
        if (!batchable) {
            std::fprintf(stderr,
                "[deepseek4] layer %d: lane batch needs the split-KV selection "
                "flash path (selection=%d external=%d segmented=%d f16=%d)\n",
                layer_idx, indexer_topk != nullptr, external_selection ? 1 : 0,
                segmented_sparse_f16_kv ? 1 : 0, explicit_selection_f16_kv ? 1 : 0);
            return nullptr;
        }
        deferral->deferred = true;
        deferral->selection = indexer_topk;
        deferral->comp_source = comp_history_source;
        deferral->index_comp_source = index_comp_history_source;
        deferral->n_comp_attn = n_comp_attn;
        return comp_history_source;
    }
    ggml_tensor * context = nullptr;
    bool inverse_rope_fused = false;
    // Decode normally keeps the cheaper explicit path.  Once the trained
    // indexer has selected a bounded compressed-row set, however, the DS4
    // compact flash kernel avoids scanning every compressed KV row.
    const bool use_flash = selection_flash ||
                           (attention_impl != DeepSeek4AttentionImpl::Explicit &&
                            (n_tokens > 1 || indexer_topk != nullptr));
    if (use_flash) {
        if (exact_numerical_bands) {
            // A larger scheduling batch retains the numerical topology of
            // sequential 2K requests. Each later band sees the previous
            // band's final SWA tail after the same F16 cache round-trip. HC,
            // projections and MoE still run once over the full token batch,
            // avoiding another expert-weight sweep.
            auto view_kv = [&](int first, int count) {
                return ggml_view_2d(
                    ctx, kv, head_dim, count, kv->nb[1],
                    (size_t) first * kv->nb[1]);
            };
            auto append_comp = [&](ggml_tensor * raw, int count) {
                if (count <= 0 || !comp_kv_source) return raw;
                ggml_tensor * comp = ggml_view_2d(
                    ctx, comp_kv_source, head_dim, count,
                    comp_kv_source->nb[1], 0);
                comp = ds4_cast_if_needed(ctx, comp, GGML_TYPE_F32);
                return ggml_concat(ctx, raw, comp, 1);
            };
            auto make_band_mask = [&](int start, int count, int prior,
                                      int comp_count) {
                const int raw_count = prior + count;
                const int attn_count = raw_count + comp_count;
                ggml_tensor * mask3 = ggml_new_tensor_3d(
                    ctx, GGML_TYPE_F32, attn_count, 1, count);
                ggml_set_input(mask3);
                std::vector<float> values(
                    (size_t) attn_count * count, 0.0f);
                for (int i = 0; i < count; ++i) {
                    const int pos_i = start + i;
                    const int min_pos = pos_i - w.n_swa + 1;
                    float * col = values.data() + (size_t) i * attn_count;
                    for (int r = 0; r < prior; ++r) {
                        const int prior_pos = start - prior + r;
                        if (prior_pos < min_pos) col[r] = -1e30f;
                    }
                    for (int t = 0; t < count; ++t) {
                        const int current_pos = start + t;
                        if (t > i || current_pos < min_pos) {
                            col[prior + t] = -1e30f;
                        }
                    }
                    if (comp_count > 0) {
                        const int visible = ds4_comp_rows_used(
                            lane.comp_kv, lane.n_comp_committed, ratio, pos_i);
                        for (int c = visible; c < comp_count; ++c) {
                            col[raw_count + c] = -1e30f;
                        }
                    }
                }
                f32_array_inputs->push_back({mask3, std::move(values)});
                return ggml_reshape_2d(ctx, mask3, attn_count, count);
            };
            auto make_flash = [&](ggml_tensor * q_band,
                                  ggml_tensor * kv_band,
                                  ggml_tensor * mask_band,
                                  int raw_count,
                                  int start) {
                const int attn_count = (int) kv_band->ne[1];
                ggml_tensor * k_band = ggml_reshape_3d(
                    ctx, kv_band, head_dim, attn_count, 1);
                ggml_tensor * mask_fa = mask_band
                    ? ds4_cast_if_needed(ctx, mask_band, GGML_TYPE_F16) : nullptr;
                ggml_tensor * result = ggml_flash_attn_ext(
                    ctx, q_band, k_band, k_band, mask_fa,
                    kq_scale, 0.0f, 0.0f);
                if (L.attn_sinks) {
                    ggml_flash_attn_ext_add_sinks(result, attn_sinks_w);
                }
                ggml_flash_attn_ext_set_prec(result, GGML_PREC_F32);
                ggml_flash_attn_ext_set_ds4_sparse(
                    result, raw_count, w.n_swa, 0, 32);
                ggml_flash_attn_ext_set_ds4_inverse_rope(
                    result, start, rope_freq, rope_scale, rope_ext,
                    rope_attn, w.rope_yarn_beta_fast,
                    w.rope_yarn_beta_slow, rope_n_ctx_orig, fuse_q_rope);
                return result;
            };

            ggml_tensor * q_fa = ggml_permute(ctx, q, 0, 2, 1, 3);
            auto view_q = [&](int first, int count) {
                return ggml_view_3d(
                    ctx, q_fa, head_dim, count, n_head,
                    q_fa->nb[1], q_fa->nb[2],
                    (size_t) first * q_fa->nb[1]);
            };

            for (int band_start = 0; band_start < n_tokens;
                 band_start += DS4_NUMERICAL_PREFILL_BAND) {
                const int band_count = std::min(
                    DS4_NUMERICAL_PREFILL_BAND, n_tokens - band_start);
                const int band_pos = kv_start + band_start;
                const int band_prior_count = band_start == 0
                    ? n_prior_rows
                    : std::min(band_start, w.n_swa);
                const int band_comp_count = ratio > 0
                    ? ds4_comp_rows_used(
                          lane.comp_kv, lane.n_comp_committed, ratio,
                          band_pos + band_count - 1)
                    : 0;

                ggml_tensor * band_raw = nullptr;
                if (band_start == 0) {
                    band_raw = ds4_cast_if_needed(
                        ctx, view_kv(0, band_count), GGML_TYPE_F32);
                    if (prior_rows_scratch) {
                        band_raw = ggml_concat(
                            ctx, prior_rows_scratch, band_raw, 1);
                    }
                } else {
                    ggml_tensor * rounded_prior = ggml_cast(
                        ctx,
                        view_kv(band_start - band_prior_count,
                                band_prior_count),
                        GGML_TYPE_F16);
                    rounded_prior = ggml_cast(
                        ctx, rounded_prior, GGML_TYPE_F32);
                    band_raw = ggml_concat(
                        ctx, rounded_prior,
                        view_kv(band_start, band_count), 1);
                }

                ggml_tensor * band_kv = append_comp(
                    band_raw, band_comp_count);
                // An indexed band needs no [rows, band] mask: the kernel
                // derives each query's raw window and compressed frontier
                // from the band position and the layer's ratio and reads
                // only the selected rows (fattn.cu ratio4_causal; the
                // admission below repeats its checks). Same rows in the same
                // order as the masked path.
                const bool band_indexed = indexer_topk &&
                    band_comp_count > (int) indexer_topk->ne[0];
                const bool band_maskless = band_indexed && ratio > 0 &&
                    indexer_topk->ne[0] <= 512 && band_count > w.n_swa &&
                    band_prior_count == std::min(band_pos, w.n_swa) &&
                    band_comp_count == (band_pos + band_count) / ratio;
                ggml_tensor * band_mask = band_maskless ? nullptr
                    : make_band_mask(band_pos, band_count, band_prior_count,
                                     band_comp_count);
                ggml_tensor * band_context = make_flash(
                    view_q(band_start, band_count), band_kv, band_mask,
                    band_prior_count + band_count, band_pos);
                if (band_maskless) {
                    ggml_flash_attn_ext_set_ds4_causal_ratio(band_context, ratio);
                }
                if (band_indexed) {
                    // The band's compressed rows are the span the selection
                    // indexes; the kernel reads only the selected ones. A band
                    // whose rows all fit the selection stays dense (exact).
                    ggml_tensor * band_selection = ggml_cont(ctx, ggml_view_2d(
                        ctx, indexer_topk, indexer_topk->ne[0], band_count,
                        indexer_topk->nb[1], (size_t) band_start * indexer_topk->nb[1]));
                    ggml_flash_attn_ext_set_ds4_sparse(
                        band_context, band_prior_count + band_count, w.n_swa,
                        -(int) indexer_topk->ne[0], 32);
                    ggml_flash_attn_ext_set_ds4_indexer_topk(band_context, band_selection);
                }
                context = context
                    ? ggml_concat(ctx, context, band_context, 2)
                    : band_context;
            }
            inverse_rope_fused = true;
        } else {
            // ggml FA convention: Q[D,T,H], K/V[D,K,Hkv]. DS4 MLA has one shared
            // latent KV head and uses the same latent vector as both key and value.
            // The DS4 D=512 kernel consumes Q strides directly, avoiding a full
            // [D,H,T] -> [D,T,H] materialization for every layer.
            ggml_tensor * q_fa = ggml_permute(ctx, q, 0, 2, 1, 3);
            // The verifier retains its independently qualified F16 transport;
            // long prefill streams F32 rows unless f16_sparse_prefill is on.
            ggml_tensor * kv_fa =
                (fused_sparse_f16_kv || f16_sparse_prefill ||
                 explicit_selection_f16_kv || gathered_segmented_f16_kv)
                ? kv_attn
                : ds4_cast_if_needed(ctx, kv_attn, GGML_TYPE_F32);
            const int materialized_kv_rows = use_segmented_f16_kv
                ? n_raw : n_attn;
            ggml_tensor * k_fa = ggml_reshape_3d(
                ctx, kv_fa, head_dim, materialized_kv_rows, 1);
            ggml_tensor * v_fa = k_fa;
            ggml_tensor * mask_fa = score_mask
                ? (masked_kv && cached_inputs->attn_row_mask_f16 &&
                   ggml_nelements(cached_inputs->attn_row_mask_f16) == ggml_nelements(score_mask)
                       ? ggml_reshape_2d(ctx, cached_inputs->attn_row_mask_f16,
                                         score_mask->ne[0], score_mask->ne[1])
                       : ds4_cast_if_needed(ctx, score_mask, GGML_TYPE_F16))
                : nullptr;
            context = ggml_flash_attn_ext(ctx, q_fa, k_fa, v_fa, mask_fa,
                                          kq_scale, 0.0f, 0.0f);
            if (L.attn_sinks) {
                ggml_flash_attn_ext_add_sinks(context, attn_sinks_w);
            }
            ggml_flash_attn_ext_set_prec(context, GGML_PREC_F32);
            // Always publish the raw/compressed boundary. A zero keep count leaves
            // dense attention unchanged while allowing the D=512 value pass to
            // skip the two masked envelopes without guessing DS4 cache layout.
            ggml_flash_attn_ext_set_ds4_sparse(
                context, n_raw, raw_score_capacity,
                indexer_topk
                    ? -(int) indexer_topk->ne[0]
                    : attention_impl == DeepSeek4AttentionImpl::SparseFlash
                        ? w.n_indexer_top_k : 0,
                32);
            if (use_segmented_f16_kv) {
                GGML_ASSERT(segmented_kv_comp && segmented_kv_tail);
                ggml_flash_attn_ext_set_ds4_kv_segments(
                    context, segmented_kv_comp, segmented_kv_tail);
            }
            if (direct_indexer_topk) {
                ggml_flash_attn_ext_set_ds4_indexer_topk(
                    context, indexer_topk);
            }
            if (maskless_sparse_prefill && ratio != 4) {
                ggml_flash_attn_ext_set_ds4_causal_ratio(context, ratio);
            }
            if (attention_impl != DeepSeek4AttentionImpl::Explicit &&
                head_dim == 512 && n_rot == 64) {
                ggml_flash_attn_ext_set_ds4_inverse_rope(
                    context, kv_start, rope_freq, rope_scale, rope_ext,
                    rope_attn, w.rope_yarn_beta_fast,
                    w.rope_yarn_beta_slow, rope_n_ctx_orig, fuse_q_rope);
                // Cached AR/verifier graphs reuse a shape at new positions.
                // Bind the already-uploaded position tensor so both fused
                // rotations advance with the graph instead of using kv_start
                // from the first build. Prefill's fixed-position path is unchanged.
                if (cached_inputs) {
                    ggml_flash_attn_ext_set_ds4_rope_positions(context, rope_pos);
                }
                if (direct_contiguous_causal) {
                    ggml_flash_attn_ext_set_ds4_causal_ratio(
                        context, std::max(1, ratio));
                }
                inverse_rope_fused = true;
            }
        }
    } else {
        // Flatten q to [head_dim, n_head*n_tokens] for batched matmul.
        ggml_tensor * q_flat = ggml_reshape_2d(ctx, q, head_dim,
                                               (int64_t) n_head * n_tokens);
        ggml_tensor * scores = ggml_mul_mat(ctx, kv_attn, q_flat);
        const bool explicit_f16_f32_kv_short = fused_explicit_f16_kv &&
            n_attn <= DS4_FUSED_VERIFY_F16_F32_KV_MAX_ATTN;
        if (explicit_f16_f32_kv_short) {
            // Keep Q and accumulation in F32 while retaining the persistent
            // cache in F16. The value-side matmul below uses the same bounded
            // precision policy without changing cache topology.
            ggml_mul_mat_set_prec(scores, GGML_PREC_F32);
            static std::atomic<bool> f32_kv_short_logged{false};
            if (!f32_kv_short_logged.exchange(true)) {
                std::fprintf(stderr,
                    "[deepseek4] fused explicit short-cache F32 K/V active: "
                    "n_attn=%d threshold=%d\n", n_attn,
                    DS4_FUSED_VERIFY_F16_F32_KV_MAX_ATTN);
                f32_kv_short_logged = true;
            }
        }
        // DS4 adds one learned per-head sink logit to the denominator, but the
        // sink contributes no value vector.
        ggml_tensor * probs = nullptr;
        // Keep long histories on the general softmax path; the fused sink
        // kernel requires shared memory for every attention column.
        const bool one_mask_row = score_mask && score_mask->ne[0] == n_attn &&
            ggml_nrows(score_mask) == 1 && score_mask->nb[0] == ggml_type_size(score_mask->type);
        if (L.attn_sinks && (!score_mask || one_mask_row) && n_tokens == 1 && n_attn <= 2048) {
            // Single-token lanes: scale, the additive mask, sink concat,
            // softmax, and the strided view (which forced a 2D staging copy
            // before the PV matmul) fold into one launch. The sink is a
            // virtual last column, so every reduction matches the concat form
            // bit for bit; with a mask the heads ride on dim 2 so its one row
            // broadcasts over them as the add did.
            ggml_tensor * sinks = ggml_reshape_1d(ctx, attn_sinks_w, n_head);
            probs = score_mask
                ? ggml_reshape_2d(ctx, ggml_soft_max_ext_sink_col_mask(
                      ctx, ggml_reshape_3d(ctx, scores, n_attn, 1, n_head),
                      score_mask, sinks, kq_scale), n_attn, n_head)
                : ggml_soft_max_ext_sink_col(ctx, scores, sinks, kq_scale);
        } else {
        scores = ggml_scale(ctx, scores, kq_scale);
        if (score_mask) {
            if (n_tokens > 1) {
                ggml_tensor * m3 = ggml_reshape_3d(ctx, score_mask,
                                                   n_attn, 1, n_tokens);
                ggml_tensor * s3 = ggml_reshape_3d(ctx, scores,
                                                   n_attn, n_head, n_tokens);
                scores = ggml_reshape_2d(ctx, ggml_add(ctx, s3, m3),
                                         n_attn, (int64_t) n_head * n_tokens);
            } else {
                scores = ggml_add(ctx, scores, score_mask);
            }
        }
        if (L.attn_sinks) {
            ggml_tensor * sink_scores = ggml_reshape_2d(ctx, attn_sinks_w,
                                                        1, n_head);
            if (n_tokens > 1) {
                ggml_tensor * sink_shape = ggml_new_tensor_2d(
                    ctx, GGML_TYPE_F32, 1, (int64_t) n_head * n_tokens);
                sink_scores = ggml_repeat(ctx, sink_scores, sink_shape);
            }
            ggml_tensor * scores_with_sink = ggml_concat(ctx, scores,
                                                          sink_scores, 0);
            ggml_tensor * probs_with_sink = ggml_soft_max(ctx,
                                                           scores_with_sink);
            probs = ggml_view_2d(ctx, probs_with_sink, n_attn,
                                 (int64_t) n_head * n_tokens, probs_with_sink->nb[1], 0);
        } else {
            probs = ggml_soft_max(ctx, scores);
        }
        }
        ggml_tensor * kv_t = ggml_cont(ctx, ggml_transpose(ctx, kv_attn));
        context = ggml_mul_mat(ctx, kv_t, probs);
        if (explicit_f16_f32_kv_short) {
            // Match the pre-existing F32-cache path on the value-side matmul
            // as well. The same short-window bound contains its conversion
            // cost, while probabilities and accumulation stay in F32.
            ggml_mul_mat_set_prec(context, GGML_PREC_F32);
        }
        context = ggml_reshape_3d(ctx, context, head_dim, n_head, n_tokens);
    }

    // ── Inverse tail RoPE on attention output ───────────────────────
    if (!inverse_rope_fused && !out_attn_context) {
        ggml_tensor * neg_pos = cached_inputs ? cached_inputs->neg_pos : nullptr;
        if (!neg_pos) {
            neg_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
            ggml_set_input(neg_pos);
            std::vector<int32_t> neg_vals(n_tokens);
            for (int i = 0; i < n_tokens; i++) neg_vals[i] = -(kv_start + i);
            i32_array_inputs.push_back({neg_pos, std::move(neg_vals)});
        }
        context = build_tail_rope_3d(
            ctx, context, neg_pos, n_rot, head_dim, n_head, n_tokens,
            rope_freq, rope_scale, rope_ext, rope_attn,
            w.rope_yarn_beta_fast, w.rope_yarn_beta_slow,
            rope_n_ctx_orig);
    }

    // Flatten to [head_dim*n_head, n_tokens] for output projection
    ggml_tensor * attn_out = ggml_reshape_2d(ctx, context, (int64_t) head_dim * n_head, n_tokens);

    if (out_attn_context) {
        *out_attn_context = attn_out;
        return attn_out;
    }

    return build_mla_output_projection(ctx, attn_out, w, L, n_tokens,
                                       /*allow_grouped=*/true, 0,
                                       lane.head_begin, lane.head_count);
}

// The lane batch's I32 [rows, lanes] selection, cached across the layers of
// one graph: lanes on the identity row list share one device repeat of it per
// span, and lanes on shared top-k selections concatenate them once per index
// source (the layers after it carry the same tensors).
struct Ds4LaneBatchSelections {
    std::vector<std::pair<int64_t, ggml_tensor *>> identity;
    std::vector<std::pair<std::vector<ggml_tensor *>, ggml_tensor *>> shared;
};

static ggml_tensor * ds4_lane_batch_selection(
        ggml_context * ctx,
        const std::vector<DeepSeek4LaneDeferral> & lanes,
        ggml_tensor * identity_rows,
        Ds4LaneBatchSelections & cache) {
    GGML_ASSERT(!lanes.empty() && lanes[0].selection);
    const int64_t rows = lanes[0].selection->ne[0];
    bool identity = identity_rows != nullptr;
    std::vector<ggml_tensor *> key;
    key.reserve(lanes.size());
    for (const DeepSeek4LaneDeferral & lane : lanes) {
        GGML_ASSERT(lane.selection && lane.selection->type == GGML_TYPE_I32 &&
                    lane.selection->ne[0] == rows && lane.selection->ne[1] == 1);
        identity = identity && lane.selection->view_src == identity_rows &&
                   lane.selection->view_offs == 0;
        key.push_back(lane.selection);
    }
    if (identity) {
        for (const auto & entry : cache.identity) {
            if (entry.first == rows) return entry.second;
        }
        ggml_tensor * list = ggml_view_2d(
            ctx, identity_rows, rows, 1, (size_t) rows * sizeof(int32_t), 0);
        ggml_tensor * all = ggml_repeat(
            ctx, list, ggml_new_tensor_2d(ctx, GGML_TYPE_I32, rows, (int64_t) lanes.size()));
        cache.identity.emplace_back(rows, all);
        return all;
    }
    for (const auto & entry : cache.shared) {
        if (entry.first == key) return entry.second;
    }
    ggml_tensor * all = nullptr;
    for (ggml_tensor * selection : key) {
        all = all ? ggml_concat(ctx, all, selection, 1) : selection;
    }
    cache.shared.emplace_back(std::move(key), all);
    return all;
}

// Lane batch over V4.1's shared top-k (external_selection lanes): an index
// source scores and selects the compressed rows of every lane in one indexer
// chain, whose per-token rows (projections, RoPE, QAT, scores, top-k) equal
// each lane's own single-token chain; the layers after it attend over that
// selection. `carrier` holds the latest source's [top_k (+ candidate
// blocks), lanes] selection, as lane_selection does per lane.
static ggml_tensor * ds4_lane_batch_shared_selection(
        ggml_context * ctx,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int il,
        ggml_tensor * qr,                 // [n_lora_q, lanes]
        ggml_tensor * cur,                // [n_embd, lanes]
        ggml_tensor * index_comp_source,  // F16 index keys after the lanes' updates
        int n_comp,                       // the lanes' padded compressed span
        int kv_start,
        ggml_tensor * rope_pos,           // I32 [lanes]
        ggml_tensor * visibility_mask,    // F32 [n_comp, lanes]
        ggml_tensor ** carrier) {
    const int top_k = w.n_indexer_top_k;
    const int64_t lanes = qr->ne[1];
    const int ratio = (int) w.compress_ratios[(size_t) il];
    const int n_candidate_rows = w.candidate_source_layer >= 0 ? w.candidate_topk_blocks : 0;
    if (deepseek4_is_index_source(w, il)) {
        if (!index_comp_source || index_comp_source->type != GGML_TYPE_F16) return nullptr;
        const bool uses_candidates = n_candidate_rows > 0 && il >= w.candidate_source_layer;
        DeepSeek4IndexCandidates candidates;
        candidates.source = uses_candidates && il == w.candidate_source_layer;
        if (uses_candidates && !candidates.source && *carrier &&
            (*carrier)->ne[0] == top_k + n_candidate_rows) {
            candidates.blocks = ggml_view_2d(
                ctx, *carrier, n_candidate_rows, (*carrier)->ne[1], (*carrier)->nb[1],
                (size_t) top_k * sizeof(int32_t));
        }
        std::vector<DeepSeek4I32ArrayBinding> bindings;
        ggml_tensor * selected = deepseek4_build_indexer_topk(
            ctx, qr, cur, w, L, index_comp_source, n_comp, kv_start, (int) lanes,
            ratio, rope_pos, visibility_mask, bindings,
            uses_candidates ? &candidates : nullptr);
        if (!selected || !bindings.empty() || selected->ne[0] != top_k ||
            selected->ne[1] != lanes) {
            return nullptr;
        }
        *carrier = candidates.blocks
            ? ggml_concat(ctx, selected, ggml_cont(ctx, candidates.blocks), 0)
            : selected;
        return selected;
    }
    if (!*carrier || (*carrier)->ne[1] != lanes) return nullptr;
    return (*carrier)->ne[0] == top_k ? *carrier
        : ggml_cont(ctx, ggml_view_2d(ctx, *carrier, top_k, lanes, (*carrier)->nb[1], 0));
}

// Attention of every single-token lane of a tokenwise verify layer in one
// split-KV flash op, after each lane ran build_mla_attention_lane_core with a
// DeepSeek4LaneDeferral (its cache updates and row selection, no raw write).
// Lane t must see the raw ring as its own decode step does: the rows lanes
// 0..t wrote and the old contents of the rows later lanes overwrite. The op
// reads the old ring and takes lanes 0..t's rows from `kv` in place
// (ggml_flash_attn_ext_set_ds4_lane_rows); the ring is written after it.
// Mask rows, selections and compressed rows stay per lane, so every lane's
// context is bit-identical to its own op, without the per-lane launches and
// the concatenation of the lane contexts. Returns [head_dim * n_head, lanes]
// before the inverse RoPE, like the lanes' out_attn_context.
static ggml_tensor * build_mla_lane_batch_attention(
        ggml_context * ctx,
        ggml_cgraph * gf,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        ggml_tensor * raw_kv,         // F16 [head_dim, n_swa] ring of this layer
        ggml_tensor * q,              // [head_dim, n_head, lanes] after RoPE
        ggml_tensor * kv,             // F32 [head_dim, lanes] after RoPE
        ggml_tensor * ring_rows_i32,  // [lanes] ring row of each lane
        ggml_tensor * ring_rows_i64,  // [lanes] the same rows for SET_ROWS
        ggml_tensor * mask_f16,       // F16 [n_swa + compressed, lanes]
        ggml_tensor * selection,      // I32 [rows, lanes]
        ggml_tensor * comp_source,    // compressed rows after the lanes' updates
        int n_comp_attn,
        int head_begin = 0,           // cluster head split: this rank's heads
        int head_count = 0) {
    const int head_dim = w.head_dim;
    const int n_head = head_count > 0 ? head_count : w.n_head;
    const int64_t lanes = q->ne[2];
    GGML_ASSERT(q->ne[1] == n_head);
    GGML_ASSERT(raw_kv->type == GGML_TYPE_F16 && raw_kv->ne[1] == w.n_swa);
    GGML_ASSERT(kv->ne[1] == lanes && selection->ne[1] == lanes);
    GGML_ASSERT(mask_f16->type == GGML_TYPE_F16 && mask_f16->ne[1] == lanes &&
                mask_f16->ne[0] == (int64_t) w.n_swa + n_comp_attn);
    GGML_ASSERT(n_comp_attn > 1);

    ggml_tensor * q_fa = ggml_permute(ctx, q, 0, 2, 1, 3);
    ggml_tensor * ring = ggml_view_2d(ctx, raw_kv, head_dim, w.n_swa, raw_kv->nb[1], 0);
    ggml_tensor * k_fa = ggml_reshape_3d(ctx, ring, head_dim, w.n_swa, 1);
    // The lanes' segment split: every compressed row but the last, then the
    // last one (as each single-token lane presents them).
    ggml_tensor * comp_head = ggml_view_2d(
        ctx, comp_source, head_dim, n_comp_attn - 1, comp_source->nb[1], 0);
    ggml_tensor * comp_tail = ggml_view_2d(
        ctx, comp_source, head_dim, 1, comp_source->nb[1],
        (size_t) (n_comp_attn - 1) * comp_source->nb[1]);

    ggml_tensor * context = ggml_flash_attn_ext(
        ctx, q_fa, k_fa, k_fa, mask_f16,
        1.0f / sqrtf((float) head_dim), 0.0f, 0.0f);
    if (L.attn_sinks) {
        ggml_flash_attn_ext_add_sinks(context, head_count > 0
            ? ggml_view_1d(ctx, L.attn_sinks, n_head,
                           (size_t) head_begin * ggml_type_size(L.attn_sinks->type))
            : L.attn_sinks);
    }
    ggml_flash_attn_ext_set_prec(context, GGML_PREC_F32);
    ggml_flash_attn_ext_set_ds4_sparse(
        context, w.n_swa, w.n_swa, -(int) selection->ne[0], 32);
    ggml_flash_attn_ext_set_ds4_kv_segments(context, comp_head, comp_tail);
    ggml_flash_attn_ext_set_ds4_indexer_topk(context, selection);
    // The rows the lanes write, in the cache format the ring holds.
    ggml_tensor * lane_kv = ggml_cast(ctx, kv, GGML_TYPE_F16);
    ggml_flash_attn_ext_set_ds4_lane_rows(context, ring_rows_i32, lane_kv);
    ggml_build_forward_expand(gf, context);

    // Write the ring after the op read its old rows (same stream, graph order).
    ggml_tensor * kv_rows = ggml_is_contiguous(kv) ? kv : ggml_cont(ctx, kv);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, raw_kv, kv_rows, ring_rows_i64));

    return ggml_reshape_2d(ctx, context, (int64_t) head_dim * n_head, lanes);
}

// Legacy contiguous-cache adapter.  Both decode and the consecutive q>1
// verifier/prefill path enter through here, so their graph construction order
// remains exactly the order in build_mla_attention_lane_core.
static ggml_tensor * build_mla_attention(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * cur,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        DeepSeek4LayerCache & lc,
        DeepSeek4LayerCache & comp_lc,
        int layer_idx,
        int kv_start,
        int n_tokens,
        const DeepSeek4AttentionGraphInputs * cached_inputs,
        std::vector<DeepSeek4I32InputBinding> & i32_inputs,
        std::vector<DeepSeek4I32ArrayBinding> & i32_array_inputs,
        std::vector<DeepSeek4I64ArrayBinding> & i64_array_inputs,
        std::vector<DeepSeek4F32ArrayBinding> * f32_array_inputs = nullptr,
        DeepSeek4AttentionImpl attention_impl = DeepSeek4AttentionImpl::Explicit,
        DeepSeek4SpecBoundaryCheckpointLayer * boundary_checkpoint = nullptr,
        vision::ImageSpanView image_spans = {},
        ggml_tensor ** index_selection = nullptr,
        int head_begin = 0, int head_count = 0) {
    DeepSeek4MlaLaneBindings lane = deepseek4_contiguous_lane_bindings(
        w, layer_idx, lc, comp_lc, kv_start + n_tokens - 1);
    lane.index_selection = index_selection;
    lane.head_begin = head_begin;
    lane.head_count = head_count;
    return build_mla_attention_lane_core(
        ctx, gf, cur, w, L, lane, layer_idx, kv_start, n_tokens,
        cached_inputs, i32_inputs, i32_array_inputs, i64_array_inputs,
        f32_array_inputs, attention_impl, /*prepared=*/nullptr,
        /*out_attn_context=*/nullptr, boundary_checkpoint, image_spans);
}

// Carries an index source's top-k to the layers after it across the
// per-layer attention graphs of the host paths (w.shared_index_topk): the
// source's graph copies its selection into this device tensor, one column per
// token of the step, and the next layers' graphs read it back. Sized once for
// the widest step, so cached graphs never see it move. When the store can
// hold more tokens than the candidate blocks cover, each column also carries
// the candidate source's blocks below the selection (rows top_k..).
struct Ds4IndexSelectionStore {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * rows = nullptr;   // I32 [top_k, tokens]
    uint64_t generation = 0;        // bumped whenever `rows` is reallocated

    // Grows to `columns` tokens; a grown store invalidates the graphs that
    // viewed the old one (see generation).
    bool ensure(ggml_backend_t backend, const DeepSeek4Weights & w, int columns) {
        if (!w.shared_index_topk) return true;
        columns = std::max(columns, DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS);
        if (rows && rows->ne[1] >= columns) return true;
        free();
        ++generation;
        ggml_init_params params{};
        params.mem_size = ggml_tensor_overhead();
        params.no_alloc = true;
        ctx = ggml_init(params);
        if (!ctx) return false;
        // The candidate source publishes [top_k + candidate_topk_blocks, n] once a query
        // sees more than candidate_topk_blocks * candidate_block_size rows, a condition on
        // the CONTEXT at that layer's ratio (V4.1-Flash: ratio 1 at layer 20, so from
        // position 16,384 inside an 18,432 context). The store's width is the step's, not
        // the context's, so it cannot stand in for that condition: a store sized for a
        // 10,240-token step held no candidate rows, and the first hybrid-path graph past
        // position 16,384 aborted in ds4_publish_index_selection (B300, 2026-10-05).
        // Reserve the rows whenever the model has a candidate source (8 KiB per column).
        const bool candidates = w.candidate_source_layer >= 0;
        rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,
                                  w.n_indexer_top_k + (candidates ? w.candidate_topk_blocks : 0), columns);
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) { free(); return false; }
        return true;
    }
    void free() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
        buf = nullptr; ctx = nullptr; rows = nullptr;
    }
    // The carrier of tokens [first, first + count) in a graph under construction.
    ggml_tensor * view(ggml_context * gctx, int first, int count) const {
        if (!rows || first < 0 || first + count > rows->ne[1]) return nullptr;
        return ggml_view_2d(gctx, rows, rows->ne[0], count, rows->nb[1], (size_t) first * rows->nb[1]);
    }
};

// After an index source's attention graph is built: store the selection it
// made (the carrier no longer points at the store view) for the next layers.
static void ds4_publish_index_selection(ggml_context * ctx, ggml_cgraph * gf,
                                        const DeepSeek4Weights & w, int il,
                                        ggml_tensor * store_view, ggml_tensor * selection) {
    if (!w.shared_index_topk || !deepseek4_is_index_source(w, il) || !store_view ||
        !selection || selection == store_view) {
        return;
    }
    GGML_ASSERT(selection->ne[0] <= store_view->ne[0] && selection->ne[1] == store_view->ne[1]);
    ggml_tensor * dst = selection->ne[0] == store_view->ne[0] ? store_view
        : ggml_view_2d(ctx, store_view, selection->ne[0], selection->ne[1], store_view->nb[1], 0);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, selection, dst));
}

struct DeepSeek4CachedDecodeHcPreGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int layer_idx = -1;
    bool ffn = false;
    StepGraph sg;
    ggml_tensor * post = nullptr;
    ggml_tensor * comb = nullptr;

    bool valid() const {
        return owner_ctx && backend && layer_idx >= 0 &&
               sg.ctx && sg.gf && sg.alloc && sg.inp_embed && sg.hidden_states &&
               post && comb;
    }

    void free() {
        ds4_retire_native_graphs(backend, sg);
        step_graph_destroy(sg);
        owner_ctx = nullptr;
        backend = nullptr;
        layer_idx = -1;
        ffn = false;
        post = nullptr;
        comb = nullptr;
    }
};

struct DeepSeek4CachedDecodeHcPostGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    StepGraph sg;
    ggml_tensor * residual_hc = nullptr;
    ggml_tensor * block_out = nullptr;
    ggml_tensor * post = nullptr;
    ggml_tensor * comb = nullptr;

    bool valid() const {
        return owner_ctx && backend &&
               sg.ctx && sg.gf && sg.alloc && sg.hidden_states &&
               residual_hc && block_out && post && comb;
    }

    void free() {
        ds4_retire_native_graphs(backend, sg);
        step_graph_destroy(sg);
        owner_ctx = nullptr;
        backend = nullptr;
        residual_hc = nullptr;
        block_out = nullptr;
        post = nullptr;
        comb = nullptr;
    }
};

// Heterogeneous sparse prefill keeps the HC residual on the R9700.  The HC
// pre graph is rebuilt for each layer (the projection weights change) while
// retaining one gallocr arena; the HC post topology is layer-independent and
// remains cached for the current batch width.  This avoids retaining 86 large
// per-layer batch graphs and, more importantly, removes two full HC
// device-to-host round trips per layer.
struct DeepSeek4PrefillHcPreGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int n_tokens = 0;
    int layer_idx = -1;
    bool ffn = false;
    StepGraph sg;
    ggml_tensor * split = nullptr;
    // Staggered pre-mix (V4.1): the previous sub-block's pre coefficients
    // [n_hc, n_tokens] that collapse this sub-block's input.
    ggml_tensor * prev_pre = nullptr;

    bool valid() const {
        return owner_ctx && backend && n_tokens > 0 && layer_idx >= 0 &&
               sg.ctx && sg.gf && sg.alloc && sg.inp_embed &&
               sg.hidden_states && split;
    }

    void reset_graph() {
        ds4_retire_native_graphs(backend, sg);
        step_graph_free(sg);
        owner_ctx = nullptr;
        backend = nullptr;
        n_tokens = 0;
        layer_idx = -1;
        ffn = false;
        split = nullptr;
        prev_pre = nullptr;
    }

    void free() {
        ds4_retire_native_graphs(backend, sg);
        step_graph_destroy(sg);
        owner_ctx = nullptr;
        backend = nullptr;
        n_tokens = 0;
        layer_idx = -1;
        ffn = false;
        split = nullptr;
        prev_pre = nullptr;
    }
};

struct DeepSeek4PrefillHcPostGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int n_tokens = 0;
    StepGraph sg;
    ggml_tensor * residual_hc = nullptr;
    ggml_tensor * block_out = nullptr;
    ggml_tensor * block_out_cold = nullptr;
    ggml_tensor * split = nullptr;
    bool owner_join = false;
    // Cluster prefill: the joined hot+cold routed partial is all-reduced in
    // the graph before HC-post (the device-join path of a cluster rank).
    bool cluster_reduce = false;

    bool valid() const {
        return owner_ctx && backend && n_tokens > 0 && sg.ctx && sg.gf &&
               sg.alloc && sg.hidden_states && residual_hc && block_out &&
               split && (!owner_join || block_out_cold);
    }

    void free() {
        ds4_retire_native_graphs(backend, sg);
        step_graph_destroy(sg);
        owner_ctx = nullptr;
        backend = nullptr;
        n_tokens = 0;
        residual_hc = nullptr;
        block_out = nullptr;
        block_out_cold = nullptr;
        split = nullptr;
        owner_join = false;
        cluster_reduce = false;
    }
};

// Per-step decode scalar inputs shared by all cached per-layer decode graphs.
// Values depend only on (kv_start, ratio), so one tensor per slot serves every
// layer with that ratio. i32 layout per ratio-slot: {rope_pos, neg_pos,
// ape_row, comp_pos, index_ape_row, index_comp_pos}; i64 layout: {raw_kv_row,
// state_row, comp_row, index_state_row, index_comp_row}.
struct Ds4DecodeSharedInputs {
    static constexpr int MAX_RATIOS = 4;
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    int ratios[MAX_RATIOS] = {0};
    int n_ratios = 0;
    ggml_tensor * i32_bundle = nullptr;   // [6 * n_ratios]
    ggml_tensor * i64_bundle = nullptr;   // [5 * n_ratios]
    // Per-slot views handed to the graph builders.
    ggml_tensor * v_rope_pos[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_neg_pos[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_ape_row[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_comp_pos[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_index_ape[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_index_cpos[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_raw_row[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_state_row[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_comp_row[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_index_state[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_index_comp[MAX_RATIOS] = {nullptr};

    void free() {
        if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
        owner_ctx = nullptr; backend = nullptr; n_ratios = 0;
        i32_bundle = nullptr; i64_bundle = nullptr;
    }

    int slot(int ratio) const {
        for (int i = 0; i < n_ratios; ++i) if (ratios[i] == ratio) return i;
        return -1;
    }

    bool ensure(const DeepSeek4Weights & w, ggml_backend_t bk) {
        if (ctx && owner_ctx == w.ctx && backend == bk) return true;
        free();
        n_ratios = 0;
        for (int il = 0; il < w.n_layer; ++il) {
            const int r = (int) w.compress_ratios[il];
            if (slot(r) >= 0) continue;
            if (n_ratios >= MAX_RATIOS) return false;
            ratios[n_ratios++] = r;
        }
        ggml_init_params p{};
        p.mem_size = ggml_tensor_overhead() * (size_t) (2 + 11 * MAX_RATIOS) + 4096;
        p.no_alloc = true;
        ctx = ggml_init(p);
        if (!ctx) return false;
        i32_bundle = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 6 * (int64_t) n_ratios);
        i64_bundle = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 5 * (int64_t) n_ratios);
        for (int s = 0; s < n_ratios; ++s) {
            v_rope_pos[s]   = ggml_view_1d(ctx, i32_bundle, 1, ((size_t) s * 6 + 0) * sizeof(int32_t));
            v_neg_pos[s]    = ggml_view_1d(ctx, i32_bundle, 1, ((size_t) s * 6 + 1) * sizeof(int32_t));
            v_ape_row[s]    = ggml_view_1d(ctx, i32_bundle, 1, ((size_t) s * 6 + 2) * sizeof(int32_t));
            v_comp_pos[s]   = ggml_view_1d(ctx, i32_bundle, 1, ((size_t) s * 6 + 3) * sizeof(int32_t));
            v_index_ape[s]  = ggml_view_1d(ctx, i32_bundle, 1, ((size_t) s * 6 + 4) * sizeof(int32_t));
            v_index_cpos[s] = ggml_view_1d(ctx, i32_bundle, 1, ((size_t) s * 6 + 5) * sizeof(int32_t));
            v_raw_row[s]     = ggml_view_2d(ctx, i64_bundle, 1, 1, sizeof(int64_t), ((size_t) s * 5 + 0) * sizeof(int64_t));
            v_state_row[s]   = ggml_view_2d(ctx, i64_bundle, 1, 1, sizeof(int64_t), ((size_t) s * 5 + 1) * sizeof(int64_t));
            v_comp_row[s]    = ggml_view_2d(ctx, i64_bundle, 1, 1, sizeof(int64_t), ((size_t) s * 5 + 2) * sizeof(int64_t));
            v_index_state[s] = ggml_view_2d(ctx, i64_bundle, 1, 1, sizeof(int64_t), ((size_t) s * 5 + 3) * sizeof(int64_t));
            v_index_comp[s]  = ggml_view_2d(ctx, i64_bundle, 1, 1, sizeof(int64_t), ((size_t) s * 5 + 4) * sizeof(int64_t));
        }
        buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        if (!buf) { free(); return false; }
        owner_ctx = w.ctx;
        backend = bk;
        return true;
    }

    // Upload all per-step values in two writes.
    void set_step(const DeepSeek4Weights & w, int kv_start) {
        const int token_pos = kv_start;
        int32_t i32v[6 * MAX_RATIOS] = {0};
        int64_t i64v[5 * MAX_RATIOS] = {0};
        for (int s = 0; s < n_ratios; ++s) {
            const int ratio = ratios[s];
            i32v[s * 6 + 0] = kv_start;
            i32v[s * 6 + 1] = -kv_start;
            i64v[s * 5 + 0] = kv_start % w.n_swa;
            if (ratio > 0) {
                const int pos_mod = token_pos % ratio;
                i32v[s * 6 + 2] = pos_mod;
                i32v[s * 6 + 3] = token_pos + 1 - ratio;
                i64v[s * 5 + 1] = (ratio == 4) ? (int64_t) (ratio + pos_mod) : (int64_t) pos_mod;
                i64v[s * 5 + 2] = token_pos / ratio;
            }
            if (ratio == 4) {
                const int pos_mod = token_pos % ratio;
                i32v[s * 6 + 4] = pos_mod;
                i32v[s * 6 + 5] = token_pos + 1 - ratio;
                i64v[s * 5 + 3] = ratio + pos_mod;
                i64v[s * 5 + 4] = token_pos / ratio;
            }
        }
        ggml_backend_tensor_set(i32_bundle, i32v, 0, sizeof(int32_t) * 6 * (size_t) n_ratios);
        ggml_backend_tensor_set(i64_bundle, i64v, 0, sizeof(int64_t) * 5 * (size_t) n_ratios);
    }
};

static bool build_cached_decode_attn_graph(
        DeepSeek4CachedDecodeAttnGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        DeepSeek4LayerCache & lc,
        DeepSeek4LayerCache & comp_lc,
        int layer_idx,
        int kv_start,
        int raw_attn_count,
        int comp_attn_count,
        int index_comp_count,
        const Ds4DecodeSharedInputs * shared = nullptr,
        const Ds4IndexSelectionStore * selection = nullptr) {
    out.free();

    const size_t lora_extra = ds4_lora_extra_nodes_layer(w, L);
    const size_t ctx_size = 48 * 1024 * 1024 + lora_extra * ggml_tensor_overhead() * 4;
    ggml_init_params params{};
    params.mem_size = ctx_size;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = ggml_init(params);
    if (!out.sg.ctx) {
        return false;
    }

    const int ratio = w.compress_ratios[layer_idx];
    out.n_tokens = 1;
    out.n_raw = raw_attn_count;
    out.n_comp_attn = comp_attn_count;
    out.n_index_comp = index_comp_count;
    out.attn_flush = ratio > 0 && (((kv_start + 1) % ratio) == 0);
    out.index_flush = ratio == 4 && (((kv_start + 1) % ratio) == 0);
    out.compressed = ratio > 0;
    out.indexed = ratio == 4;

    out.sg.inp_embed = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_embd, 1);
    ggml_set_input(out.sg.inp_embed);
    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 2048 + lora_extra, false);

    const int shared_slot = shared ? shared->slot(ratio) : -1;
    if (shared_slot >= 0) {
        out.inputs.rope_pos = shared->v_rope_pos[shared_slot];
        out.inputs.neg_pos = shared->v_neg_pos[shared_slot];
        out.inputs.raw_kv_rows = shared->v_raw_row[shared_slot];
        if (ratio > 0) {
            out.inputs.attn_ape_row = shared->v_ape_row[shared_slot];
            out.inputs.attn_comp_pos = shared->v_comp_pos[shared_slot];
            out.inputs.attn_state_rows = shared->v_state_row[shared_slot];
            out.inputs.attn_comp_rows = shared->v_comp_row[shared_slot];
        }
        if (ratio == 4) {
            out.inputs.index_ape_row = shared->v_index_ape[shared_slot];
            out.inputs.index_comp_pos = shared->v_index_cpos[shared_slot];
            out.inputs.index_state_rows = shared->v_index_state[shared_slot];
            out.inputs.index_comp_rows = shared->v_index_comp[shared_slot];
        }
        out.uses_shared_inputs = true;
    } else {
        out.inputs.rope_pos = ggml_new_tensor_1d(out.sg.ctx, GGML_TYPE_I32, 1);
        out.inputs.neg_pos = ggml_new_tensor_1d(out.sg.ctx, GGML_TYPE_I32, 1);
        ggml_set_input(out.inputs.rope_pos);
        ggml_set_input(out.inputs.neg_pos);

        out.inputs.raw_kv_rows =
            ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_I64, 1, 1);
        ggml_set_input(out.inputs.raw_kv_rows);
        if (ratio > 0) {
            out.inputs.attn_ape_row =
                ggml_new_tensor_1d(out.sg.ctx, GGML_TYPE_I32, 1);
            out.inputs.attn_comp_pos =
                ggml_new_tensor_1d(out.sg.ctx, GGML_TYPE_I32, 1);
            out.inputs.attn_state_rows =
                ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_I64, 1, 1);
            out.inputs.attn_comp_rows =
                ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_I64, 1, 1);
            ggml_set_input(out.inputs.attn_ape_row);
            ggml_set_input(out.inputs.attn_comp_pos);
            ggml_set_input(out.inputs.attn_state_rows);
            ggml_set_input(out.inputs.attn_comp_rows);
        }
        if (ratio == 4) {
            out.inputs.index_ape_row =
                ggml_new_tensor_1d(out.sg.ctx, GGML_TYPE_I32, 1);
            out.inputs.index_comp_pos =
                ggml_new_tensor_1d(out.sg.ctx, GGML_TYPE_I32, 1);
            out.inputs.index_state_rows =
                ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_I64, 1, 1);
            out.inputs.index_comp_rows =
                ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_I64, 1, 1);
            ggml_set_input(out.inputs.index_ape_row);
            ggml_set_input(out.inputs.index_comp_pos);
            ggml_set_input(out.inputs.index_state_rows);
            ggml_set_input(out.inputs.index_comp_rows);
        }
    }

    std::vector<DeepSeek4I32InputBinding> i32_inputs;
    std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
    std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
    ggml_tensor * normed = build_rms_norm(out.sg.ctx, out.sg.inp_embed, L.attn_norm, w.rms_eps);
    ggml_tensor * store_view = selection ? selection->view(out.sg.ctx, 0, 1) : nullptr;
    ggml_tensor * index_selection = store_view;
    out.sg.hidden_states = build_mla_attention(out.sg.ctx, out.sg.gf, normed, w, L, lc, comp_lc, layer_idx,
                                               kv_start, 1, &out.inputs,
                                               i32_inputs, i32_array_inputs, i64_array_inputs,
                                               nullptr, DeepSeek4AttentionImpl::Explicit, nullptr, {},
                                               &index_selection);
    if (!out.sg.hidden_states) {
        out.free();
        return false;
    }
    ds4_publish_index_selection(out.sg.ctx, out.sg.gf, w, layer_idx, store_view, index_selection);
    ggml_set_output(out.sg.hidden_states);
    ggml_build_forward_expand(out.sg.gf, out.sg.hidden_states);

    out.sg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(out.sg.alloc, out.sg.gf)) {
        out.free();
        return false;
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    out.layer_idx = layer_idx;
    return true;
}

static ggml_tensor * ds4_hc_row_normalize(ggml_context * ctx, ggml_tensor * x) {
    ggml_tensor * sums = ggml_sum_rows(ctx, x);
    return ggml_div(ctx, x, ggml_repeat(ctx, sums, x));
}

static ggml_tensor * ds4_hc_col_normalize(ggml_context * ctx, ggml_tensor * x) {
    ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, x));
    xt = ds4_hc_row_normalize(ctx, xt);
    return ggml_cont(ctx, ggml_transpose(ctx, xt));
}

static bool ds4_backend_is_hip(ggml_backend_t backend) {
    const char * name = ggml_backend_name(backend);
    return name &&
        (std::strstr(name, "HIP") != nullptr ||
         std::strstr(name, "ROCm") != nullptr);
}

static bool ds4_backend_is_cuda(ggml_backend_t backend) {
    const char * name = ggml_backend_name(backend);
    return name && std::strstr(name, "CUDA") != nullptr;
}

static bool ds4_backend_is_gpu(ggml_backend_t backend) {
    return ds4_backend_is_hip(backend) || ds4_backend_is_cuda(backend);
}

static bool ds4_try_gpu_hc_pre_device(ggml_tensor * working,
                                      ggml_tensor * post,
                                      ggml_tensor * comb,
                                      ggml_backend_t backend,
                                      int layer_idx,
                                      bool ffn,
                                      ggml_tensor * hc_state,
                                      ggml_tensor * fn_tensor,
                                      const void * fn_device_override,
                                      ggml_tensor * scale_tensor,
                                      ggml_tensor * base_tensor,
                                      const float * scale_data,
                                      const float * base_data,
                                      int n_embd,
                                      int n_hc,
                                      int sinkhorn_iters,
                                      float hc_eps) {
#if defined(LUCE_BACKEND_CUDA) || defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    const void * fn_device = fn_device_override ? fn_device_override : (fn_tensor ? fn_tensor->data : nullptr);
    if (!working || !post || !comb || !hc_state || !fn_device || !scale_data || !base_data ||
        !working->data || !post->data || !comb->data || !hc_state->data) {
        return false;
    }
    const bool can_use_device_params =
        ds4_backend_is_gpu(backend) &&
        scale_tensor && base_tensor &&
        scale_tensor->data && base_tensor->data &&
        scale_tensor->buffer && base_tensor->buffer &&
        !ggml_backend_buffer_is_host(scale_tensor->buffer) &&
        !ggml_backend_buffer_is_host(base_tensor->buffer);
    if (can_use_device_params) {
        return deepseek4_cuda_hc_pre_device(hc_state->data,
                                            fn_device,
                                            scale_tensor->data,
                                            base_tensor->data,
                                            n_embd,
                                            n_hc,
                                            sinkhorn_iters,
                                            hc_eps,
                                            working->data,
                                            post->data,
                                            comb->data);
    }
    return deepseek4_cuda_hc_pre_device_params(hc_state->data,
                                               fn_device,
                                               scale_data,
                                               base_data,
                                               n_embd,
                                               n_hc,
                                               sinkhorn_iters,
                                               hc_eps,
                                               working->data,
                                               post->data,
                                               comb->data);
#else
    (void) working;
    (void) post;
    (void) comb;
    (void) backend;
    (void) layer_idx;
    (void) ffn;
    (void) hc_state;
    (void) fn_tensor;
    (void) fn_device_override;
    (void) scale_tensor;
    (void) base_tensor;
    (void) scale_data;
    (void) base_data;
    (void) n_embd;
    (void) n_hc;
    (void) sinkhorn_iters;
    (void) hc_eps;
    return false;
#endif
}

static bool build_cached_decode_hc_pre_graph(
        DeepSeek4CachedDecodeHcPreGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        const float * scale_data,
        int layer_idx,
        bool ffn) {
    out.free();

    const size_t ctx_size = 4 * 1024 * 1024;
    ggml_init_params params{};
    params.mem_size = ctx_size;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = ggml_init(params);
    if (!out.sg.ctx) {
        return false;
    }

    const int hc_dim = w.n_hc * w.n_embd;
    ggml_tensor * hc_fn = ffn ? L.hc_ffn_fn : L.hc_attn_fn;
    ggml_tensor * hc_base = ffn ? L.hc_ffn_base : L.hc_attn_base;

    out.sg.inp_embed = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, hc_dim, 1);
    ggml_set_input(out.sg.inp_embed);
    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 2048, false);

    ggml_tensor * flat = ggml_rms_norm(out.sg.ctx, out.sg.inp_embed, w.hc_eps);
    ggml_tensor * mix = ggml_mul_mat(out.sg.ctx, hc_fn, flat);

    ggml_tensor * pre_mix = ggml_reshape_2d(out.sg.ctx,
        ggml_view_1d(out.sg.ctx, mix, w.n_hc, 0), w.n_hc, 1);
    ggml_tensor * post_mix = ggml_reshape_2d(out.sg.ctx,
        ggml_view_1d(out.sg.ctx, mix, w.n_hc, (size_t) w.n_hc * mix->nb[0]), w.n_hc, 1);
    ggml_tensor * comb_mix = ggml_reshape_2d(out.sg.ctx,
        ggml_view_1d(out.sg.ctx, mix, (int64_t) w.n_hc * w.n_hc, (size_t) (2 * w.n_hc) * mix->nb[0]),
        w.n_hc, w.n_hc);

    ggml_tensor * pre_base = ggml_reshape_2d(out.sg.ctx,
        ggml_view_1d(out.sg.ctx, hc_base, w.n_hc, 0), w.n_hc, 1);
    ggml_tensor * post_base = ggml_reshape_2d(out.sg.ctx,
        ggml_view_1d(out.sg.ctx, hc_base, w.n_hc, (size_t) w.n_hc * hc_base->nb[0]), w.n_hc, 1);
    ggml_tensor * comb_base = ggml_reshape_2d(out.sg.ctx,
        ggml_view_1d(out.sg.ctx, hc_base, (int64_t) w.n_hc * w.n_hc, (size_t) (2 * w.n_hc) * hc_base->nb[0]),
        w.n_hc, w.n_hc);

    ggml_tensor * pre = ggml_sigmoid(out.sg.ctx,
        ggml_add(out.sg.ctx,
                 ggml_scale(out.sg.ctx, pre_mix, scale_data[0]),
                 pre_base));
    ggml_tensor * post = ggml_scale(out.sg.ctx,
        ggml_sigmoid(out.sg.ctx,
                     ggml_add(out.sg.ctx,
                              ggml_scale(out.sg.ctx, post_mix, scale_data[1]),
                              post_base)),
        2.0f);

    ggml_tensor * comb = ggml_add(out.sg.ctx,
        ggml_scale(out.sg.ctx, comb_mix, scale_data[2]),
        comb_base);
    comb = ggml_soft_max(out.sg.ctx, comb);
    comb = ds4_hc_col_normalize(out.sg.ctx, comb);
    for (int iter = 1; iter < w.n_hc_sinkhorn_iter; ++iter) {
        comb = ds4_hc_row_normalize(out.sg.ctx, comb);
        comb = ds4_hc_col_normalize(out.sg.ctx, comb);
    }

    ggml_tensor * hc_state_2d = ggml_reshape_2d(out.sg.ctx, out.sg.inp_embed, w.n_embd, w.n_hc);
    ggml_tensor * hc_state_t = ggml_cont(out.sg.ctx, ggml_transpose(out.sg.ctx, hc_state_2d));
    ggml_tensor * working = ggml_mul_mat(out.sg.ctx, hc_state_t, pre);

    out.sg.hidden_states = working;
    out.post = post;
    out.comb = comb;
    ggml_set_output(out.sg.hidden_states);
    ggml_set_output(out.post);
    ggml_set_output(out.comb);
    ggml_build_forward_expand(out.sg.gf, out.sg.hidden_states);
    ggml_build_forward_expand(out.sg.gf, out.post);
    ggml_build_forward_expand(out.sg.gf, out.comb);

    out.sg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(out.sg.alloc, out.sg.gf)) {
        out.free();
        return false;
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    out.layer_idx = layer_idx;
    out.ffn = ffn;
    return true;
}

static bool build_cached_decode_hc_post_graph(
        DeepSeek4CachedDecodeHcPostGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w) {
    out.free();

    const size_t ctx_size = 2 * 1024 * 1024;
    ggml_init_params params{};
    params.mem_size = ctx_size;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = ggml_init(params);
    if (!out.sg.ctx) {
        return false;
    }

    const int hc_dim = w.n_embd * w.n_hc;
    out.residual_hc = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, hc_dim, 1);
    out.block_out = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_embd, 1);
    out.post = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_hc, 1);
    out.comb = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_hc, w.n_hc);
    ggml_set_input(out.residual_hc);
    ggml_set_input(out.block_out);
    ggml_set_input(out.post);
    ggml_set_input(out.comb);

    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 256, false);

    ggml_tensor * residual_2d = ggml_reshape_2d(out.sg.ctx, out.residual_hc, w.n_embd, w.n_hc);
    ggml_tensor * residual_t = ggml_cont(out.sg.ctx, ggml_transpose(out.sg.ctx, residual_2d));
    ggml_tensor * comb_t = ggml_cont(out.sg.ctx, ggml_transpose(out.sg.ctx, out.comb));
    ggml_tensor * mixed_t = ggml_mul_mat(out.sg.ctx, comb_t, residual_t);
    ggml_tensor * mixed = ggml_cont(out.sg.ctx, ggml_transpose(out.sg.ctx, mixed_t));
    ggml_tensor * post_t = ggml_cont(out.sg.ctx, ggml_transpose(out.sg.ctx, out.post));
    ggml_tensor * block_rep = ggml_repeat(out.sg.ctx, out.block_out, mixed);
    ggml_tensor * post_rep = ggml_repeat(out.sg.ctx, post_t, mixed);
    out.sg.hidden_states = ggml_reshape_2d(
        out.sg.ctx,
        ggml_add(out.sg.ctx, mixed, ggml_mul(out.sg.ctx, block_rep, post_rep)),
        hc_dim, 1);

    ggml_set_output(out.sg.hidden_states);
    ggml_build_forward_expand(out.sg.gf, out.sg.hidden_states);

    out.sg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(out.sg.alloc, out.sg.gf)) {
        out.free();
        return false;
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    return true;
}

// ─── MoE FFN Block ──────────────────────────────────────────────────────

struct Ds4MoeRouting {
    ggml_tensor * selected = nullptr;
    ggml_tensor * weights = nullptr;
    std::vector<ggml_tensor *> nodes;
};

static MoeHybridConfig make_ds4_moe_hybrid_config(const DeepSeek4Weights & w) {
    MoeHybridConfig cfg;
    cfg.mixed_mmq_policy = w.mixed_mmq_policy;
    cfg.n_embd = w.n_embd;
    cfg.n_expert = w.n_expert;
    cfg.n_expert_used = ds4_effective_expert_count(w);
    cfg.n_ff_exp = w.n_ff_exp;
    cfg.n_ff_shexp = w.n_ff_exp;
    cfg.n_layer = w.n_layer;
    cfg.first_moe_layer = 0;
    cfg.swiglu_clamp = w.swiglu_clamp_exp;
    return cfg;
}

static MoeLayerDesc make_ds4_moe_layer_desc(const DeepSeek4Layer & L,
                                            const LoraWeights * lora = nullptr) {
    MoeLayerDesc desc;
    desc.ffn_gate_exps = L.ffn_gate_exps;
    desc.ffn_up_exps = L.ffn_up_exps;
    desc.ffn_down_exps = L.ffn_down_exps;
    desc.ffn_gate_up_exps = nullptr;
    desc.ffn_gate_shexp = L.ffn_gate_shexp;
    desc.ffn_up_shexp = L.ffn_up_shexp;
    desc.ffn_down_shexp = L.ffn_down_shexp;
    desc.ffn_gate_inp_shexp = nullptr;
    desc.lora = lora;
    return desc;
}

static ggml_tensor * build_shared_ffn(
        ggml_context * ctx,
        ggml_tensor * cur,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L) {
    ggml_tensor * gate_sh = lora_mul_mat(ctx, w.lora.get(), L.ffn_gate_shexp, cur);
    ggml_tensor * up_sh = lora_mul_mat(ctx, w.lora.get(), L.ffn_up_shexp, cur);
    ggml_tensor * mid_sh = build_clamped_swiglu(ctx, gate_sh, up_sh, w.swiglu_clamp_exp);
    return lora_mul_mat(ctx, w.lora.get(), L.ffn_down_shexp, mid_sh);
}

// Cluster shared-expert sharding: build only the intermediate range
// [ff_begin, ff_begin + ff_count) of the shared expert. The result is a
// partial sum of the shared expert over that range, because the down
// projection contracts over the intermediate axis, so the caller adds it to
// the routed partial before the all-reduce and the reduction sums both in one
// message.
//
// gate and up are sliced by output row, a contiguous view. When the range
// falls on whole quant blocks of `down`, `down` is taken as a column view (row
// stride unchanged) so only the slice's weights are read. Otherwise (the
// drafter's shared expert) the intermediate is zero-padded back to full width
// and the whole `down` is applied; the zeros contribute nothing.
static ggml_tensor * build_shared_ffn_slice(
        ggml_context * ctx,
        ggml_tensor * cur,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int ff_begin,
        int ff_count) {
    if (ff_count <= 0 || !L.ffn_gate_shexp || !L.ffn_up_shexp || !L.ffn_down_shexp) {
        return build_shared_ffn(ctx, cur, w, L);
    }
    const int64_t n_ff = L.ffn_gate_shexp->ne[1];
    if (ff_begin < 0 || (int64_t) ff_begin + ff_count > n_ff) {
        return build_shared_ffn(ctx, cur, w, L);
    }
    auto row_slice = [&](ggml_tensor * t) {
        return ggml_view_2d(ctx, t, t->ne[0], (int64_t) ff_count, t->nb[1],
                            (size_t) ff_begin * t->nb[1]);
    };
    ggml_tensor * gate_sh = ggml_mul_mat(ctx, row_slice(L.ffn_gate_shexp), cur);
    ggml_tensor * up_sh   = ggml_mul_mat(ctx, row_slice(L.ffn_up_shexp), cur);
    ggml_tensor * mid_sh  = build_clamped_swiglu(ctx, gate_sh, up_sh, w.swiglu_clamp_exp);
    if ((int64_t) ff_count == n_ff) {
        // The layer holds only this slice (a sliced load).
        return ggml_mul_mat(ctx, L.ffn_down_shexp, mid_sh);
    }
    const int64_t blck = ggml_blck_size(L.ffn_down_shexp->type);
    if (ff_begin % blck == 0 && ff_count % blck == 0) {
        // On the RDNA4 Q8_0 matvec the slice's blocks keep the lanes they take
        // in the whole rows, so the product equals the whole rows times the
        // intermediate zero-padded outside the slice; other kernels sum the
        // slice in their own order.
        ggml_tensor * down = ggml_view_2d(ctx, L.ffn_down_shexp, ff_count, L.ffn_down_shexp->ne[1],
                                          L.ffn_down_shexp->nb[1],
                                          ggml_row_size(L.ffn_down_shexp->type, ff_begin));
        ggml_tensor * out = ggml_mul_mat(ctx, down, mid_sh);
        ggml_backend_cuda_mul_mat_whole_row_lanes(out);
        return out;
    }
    ggml_tensor * zeros = ggml_scale(ctx, mid_sh, 0.0f);
    ggml_tensor * padded = nullptr;
    for (int64_t off = 0; off < n_ff; off += ff_count) {
        ggml_tensor * piece = (off == (int64_t) ff_begin) ? mid_sh : zeros;
        padded = padded ? ggml_concat(ctx, padded, piece, 0) : piece;
    }
    return ggml_mul_mat(ctx, L.ffn_down_shexp, padded);
}

bool init_deepseek4_streamed_expert_cache(
        const DeepSeek4Weights & w,
        const MoeHybridStorage & hybrid,
        const MoeExpertCacheOptions & opts,
        MoeStreamedExpertCache & cache,
        std::string * err) {
    std::vector<MoeLayerDesc> descs;
    descs.reserve((size_t) w.n_layer);
    for (int il = 0; il < w.n_layer; ++il) descs.push_back(make_ds4_moe_layer_desc(w.layers[(size_t) il]));
    return cache.init(make_ds4_moe_hybrid_config(w), descs, hybrid, opts, err);
}

// Layer-ahead prefetch of streamed experts. While layer L routes, the same
// FFN input is also routed with layer L+1's norm and router (selection bias
// and protected experts included); the streamed experts that prediction picks
// start loading while L computes (for a prefill batch, the union over its
// tokens). It only moves bytes early: L+1 still routes on its own hidden
// state.
// A layer's selection bias (exp_probs_b, router bias included) for host
// routing: the host copy taken at load, or a device read into scratch.
// nullptr when the layer has none.
static const float * ds4_selection_bias(const DeepSeek4Weights & w, int layer,
                                        std::vector<float> & scratch) {
    if (!w.selection_bias_host.empty()) {
        return w.selection_bias_host.data() + (size_t) layer * (size_t) w.n_expert;
    }
    const ggml_tensor * b = w.layers[(size_t) layer].ffn_exp_probs_b;
    if (!b) return nullptr;
    scratch.resize((size_t) w.n_expert);
    ggml_backend_tensor_get(b, scratch.data(), 0, sizeof(float) * scratch.size());
    return scratch.data();
}

struct Ds4NextLayerRoutes {
    int layer = -1;
    std::vector<int32_t> experts;
};

// Appends the next layer's router probabilities to a routing graph and
// returns them concatenated after the current layer's `probs`
// ([2 * n_expert, n_tokens]) so one readback serves both, or nullptr when
// there is nothing to prefetch for the next layer.
static ggml_tensor * build_ds4_next_layer_router(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * ffn_inp,
        ggml_tensor * probs,
        const DeepSeek4Weights & w,
        const MoeHybridStorage & hybrid,
        int layer) {
    const int next = layer + 1;
    if (next >= w.n_layer || next < w.n_hash_layer ||
        !hybrid.expert_cache || !hybrid.expert_cache->ready() ||
        (size_t) next >= hybrid.layers.size() || hybrid.layers[(size_t) next].n_streamed == 0) {
        return nullptr;
    }
    // The caller reads its own results back after these nodes run: keep the
    // allocator from reusing their buffers for the prediction.
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) ggml_set_output(ggml_graph_node(gf, i));
    const DeepSeek4Layer & N = w.layers[(size_t) next];
    ggml_tensor * normed = build_rms_norm(ctx, ffn_inp, N.ffn_norm, w.rms_eps);
    ggml_tensor * next_logits = lora_mul_mat(ctx, w.lora.get(), N.ffn_gate_inp, normed);
    ggml_tensor * next_probs = ggml_sqrt(ctx, ggml_softplus(ctx, next_logits));
    ggml_tensor * pair = ggml_concat(ctx, probs, next_probs, 0);
    ggml_set_output(pair);
    ggml_build_forward_expand(gf, pair);
    return pair;
}

static void ds4_select_routed_experts(const DeepSeek4Weights & w, int layer, const float * probs,
                                      const float * bias, int k, int32_t * out);

// Reads the pair built above: the current layer's probabilities into
// probs_host ([n_expert, n_tokens]), the next layer's selection into out (the
// union over the tokens, in first-route order). False without a pair.
static bool read_ds4_probs_and_next_routes(
        ggml_tensor * pair,
        const DeepSeek4Weights & w,
        int layer,
        int n_tokens,
        float * probs_host,
        Ds4NextLayerRoutes & out) {
    out = {};
    if (!pair) return false;
    const size_t n = (size_t) w.n_expert;
    std::vector<float> both(2 * n * (size_t) n_tokens);
    ggml_backend_tensor_get(pair, both.data(), 0, sizeof(float) * both.size());
    std::vector<float> scratch;
    out.layer = layer + 1;
    const float * bias = ds4_selection_bias(w, out.layer, scratch);
    const int k = ds4_effective_expert_count(w);
    std::vector<int32_t> token_routes((size_t) k);
    std::vector<uint8_t> seen(n, 0);
    for (int t = 0; t < n_tokens; ++t) {
        const float * column = both.data() + 2 * n * (size_t) t;
        std::memcpy(probs_host + n * (size_t) t, column, sizeof(float) * n);
        ds4_select_routed_experts(w, out.layer, column + n, bias, k, token_routes.data());
        for (int32_t e : token_routes) {
            if (e < 0 || (size_t) e >= n || seen[(size_t) e]) continue;
            seen[(size_t) e] = 1;
            out.experts.push_back(e);
        }
    }
    return true;
}

// Adds the routed experts that neither stack owns (an explicit ownership
// leaves them to the model file) to the owners' output. They are streamed
// through the same engine as a non-materialized cold stack.
static bool eval_ds4_streamed_experts(
        ggml_backend_t backend,
        const MoeHybridConfig & hybrid_cfg,
        const MoeLayerDesc & desc,
        const MoeHybridStorage * hybrid_owner,
        const MoeHybridLayerStorage & storage,
        MoeHybridStreamEngine * stream_engine,
        bool streaming_ready,
        int layer,
        int n_embd,
        int n_expert_used,
        const float * ffn_normed_host,
        const int32_t * selected_host,
        const float * weights_host,
        int n_tokens,
        const MoeHybridDeviceOutputs * device_outputs,
        std::vector<float> & ffn_out_host) {
    const size_t n_routes = (size_t) n_tokens * (size_t) n_expert_used;
    bool any = false;
    for (size_t i = 0; i < n_routes && !any; ++i) any = storage.is_streamed(selected_host[i]);
    if (!any) return true;
    if (!streaming_ready || !ffn_normed_host || device_outputs ||
        ffn_out_host.size() != (size_t) n_embd * (size_t) n_tokens) {
        std::fprintf(stderr,
                     "[deepseek4] layer %d routes to streamed experts, which need the host "
                     "activations and the stream engine\n", layer);
        return false;
    }
    std::string err;
    MoeStreamedExpertCache * cache = hybrid_owner->expert_cache;
    if (cache && cache->ready()) {
        if (!cache->eval(layer, desc, ffn_normed_host, selected_host, weights_host,
                         n_expert_used, n_tokens, ffn_out_host.data(), &err)) {
            std::fprintf(stderr, "[deepseek4] layer %d streamed expert eval failed: %s\n",
                         layer, err.c_str());
            return false;
        }
        return true;
    }
    std::vector<float> streamed_out;
    if (!eval_moe_cold_experts_streaming(
            *stream_engine, backend, hybrid_owner->mmap_data, hybrid_owner->mmap_size,
            hybrid_cfg, desc, hybrid_owner->layer_regions[(size_t) layer], storage,
            ffn_normed_host, selected_host, weights_host, n_tokens, streamed_out, &err)) {
        std::fprintf(stderr, "[deepseek4] layer %d streamed expert eval failed: %s\n",
                     layer, err.c_str());
        return false;
    }
    for (size_t i = 0; i < ffn_out_host.size(); ++i) ffn_out_host[i] += streamed_out[i];
    return true;
}

static bool eval_ds4_hybrid(
        ggml_backend_t backend,
        ggml_backend_t cpu_backend,
        const MoeHybridConfig & hybrid_cfg,
        const MoeLayerDesc & desc,
        MoeHybridStorage * hybrid_owner,
        MoeHybridLayerStorage & storage,
        MoeHybridStreamEngine * stream_engine,
        int layer,
        int n_embd,
        int n_expert_used,
        const float * ffn_normed_host,
        const int32_t * selected_host,
        const float * weights_host,
        int n_tokens,
        std::vector<float> & ffn_out_host,
        ggml_gallocr_t * hot_alloc,
        ggml_gallocr_t * cold_alloc,
        MoeExpertCompute * expert_compute,
        const MoeExpertLayer * expert_layer,
        DeepSeek4StepTelemetry * step_tel,
        ggml_tensor * ffn_normed_backend = nullptr,
        const MoeHybridDeviceOutputs * device_outputs = nullptr,
        const Ds4NextLayerRoutes * next_routes = nullptr) {
    const auto ffn_t0 = Ds4TimingClock::now();
    if (hybrid_owner) {
        hybrid_owner->count_routes(layer, selected_host, (size_t) n_tokens * (size_t) n_expert_used);
    }
    if (hybrid_owner && hybrid_owner->expert_cache && storage.n_streamed > 0) {
        // Start this layer's misses, then the next layer's predicted experts,
        // before the owners run so both loads overlap their compute.
        hybrid_owner->expert_cache->stage(layer, selected_host, n_tokens * n_expert_used);
    }
    if (hybrid_owner && hybrid_owner->expert_cache && next_routes && !next_routes->experts.empty()) {
        hybrid_owner->expert_cache->prefetch(next_routes->layer, next_routes->experts.data(),
                                             (int) next_routes->experts.size());
    }
    if (!stream_engine && hybrid_owner) stream_engine = hybrid_owner->stream_engine;
    const bool streaming_ready =
        hybrid_owner && stream_engine && stream_engine->is_ready() && hybrid_owner->has_mmap() &&
        layer >= 0 && layer < (int) hybrid_owner->layer_regions.size();
    if (!storage.cold_expert_ids.empty() &&
        !storage.down_cold && !storage.gate_up_cold &&
        !(expert_compute && expert_layer)) {
        if (!streaming_ready) {
            std::fprintf(stderr,
                         "[deepseek4] layer %d requires cold-expert streaming but it is unavailable\n",
                         layer);
            return false;
        }

        const LayerExpertRegions & regions = hybrid_owner->layer_regions[(size_t) layer];
        ffn_out_host.assign((size_t)n_embd * (size_t)n_tokens, 0.0f);
        std::vector<int32_t> hot_selected;
        std::vector<float> hot_weights;
        std::vector<float> hot_out;
        std::vector<float> cold_out;
        for (int ti = 0; ti < n_tokens; ++ti) {
            const float * token_inp = ffn_normed_host + (size_t)ti * (size_t)n_embd;
            const int32_t * token_selected = selected_host + (size_t)ti * (size_t)n_expert_used;
            const float * token_weights = weights_host + (size_t)ti * (size_t)n_expert_used;
            hot_selected.clear();
            hot_weights.clear();
            bool has_cold = false;
            for (int ei = 0; ei < n_expert_used; ++ei) {
                const int32_t gid = token_selected[ei];
                if (gid < 0 || gid >= (int32_t) storage.hot_local_by_global.size()) {
                    std::fprintf(stderr,
                                 "[deepseek4] layer %d selected expert id out of range: %d\n",
                                 layer, (int) gid);
                    return false;
                }
                if (storage.hot_local_by_global[(size_t)gid] >= 0) {
                    hot_selected.push_back(gid);
                    hot_weights.push_back(token_weights[ei]);
                } else {
                    has_cold = true;
                }
            }

            std::string err;
            MoeHybridFfnTelemetry single_tel;
            if (!eval_moe_hybrid_ffn_single(
                    backend, hybrid_cfg, desc, storage, cpu_backend,
                    token_inp,
                    hot_selected.empty() ? nullptr : hot_selected.data(),
                    hot_weights.empty() ? nullptr : hot_weights.data(),
                    (int) hot_selected.size(),
                    hot_out,
                    step_tel ? &single_tel : nullptr,
                    &err)) {
                std::fprintf(stderr,
                             "[deepseek4] layer %d hot/shared eval failed: %s\n",
                             layer, err.c_str());
                return false;
            }
            add_ffn_telemetry(step_tel, single_tel);

            cold_out.assign((size_t)n_embd, 0.0f);
            if (has_cold && hybrid_owner->expert_cache && hybrid_owner->expert_cache->ready()) {
                if (!hybrid_owner->expert_cache->eval(layer, desc, token_inp, token_selected,
                                                      token_weights, n_expert_used, 1,
                                                      cold_out.data(), &err)) {
                    std::fprintf(stderr,
                                 "[deepseek4] layer %d cold streaming eval failed: %s\n",
                                 layer, err.c_str());
                    return false;
                }
            } else if (has_cold) {
                if (!eval_moe_cold_experts_streaming(
                        *stream_engine, backend,
                        hybrid_owner->mmap_data, hybrid_owner->mmap_size,
                        hybrid_cfg, desc, regions, storage,
                        token_inp, token_selected, token_weights, 1,
                        cold_out, &err)) {
                    std::fprintf(stderr,
                                 "[deepseek4] layer %d cold streaming eval failed: %s\n",
                                 layer, err.c_str());
                    return false;
                }
            }

            float * dst = ffn_out_host.data() + (size_t)ti * (size_t)n_embd;
            for (int i = 0; i < n_embd; ++i) {
                dst[i] = hot_out[(size_t)i] + cold_out[(size_t)i];
            }
        }
        if (step_tel) step_tel->ffn_eval_us += ds4_elapsed_us(ffn_t0, Ds4TimingClock::now());
        return true;
    }

    MoeHybridFfnTelemetry ffn_tel;
    std::string batched_err;
    bool ffn_ok = eval_moe_hybrid_ffn_batched(
        backend, cpu_backend, hybrid_cfg, desc, storage,
        ffn_normed_host, selected_host, weights_host,
        n_tokens, ffn_out_host, &batched_err, hot_alloc, cold_alloc,
        expert_compute, expert_layer,
        step_tel ? &ffn_tel : nullptr,
        ffn_normed_backend, device_outputs);
    if (ffn_ok && storage.n_streamed > 0 &&
        !eval_ds4_streamed_experts(backend, hybrid_cfg, desc, hybrid_owner, storage, stream_engine,
                                   streaming_ready, layer, n_embd, n_expert_used, ffn_normed_host,
                                   selected_host, weights_host, n_tokens, device_outputs,
                                   ffn_out_host)) {
        return false;
    }
    if (ffn_ok) {
        if (step_tel) {
            step_tel->ffn_eval_us += ds4_elapsed_us(ffn_t0, Ds4TimingClock::now());
            add_ffn_telemetry(step_tel, ffn_tel);
        }
        return true;
    }

    if (expert_compute && expert_layer) {
        std::fprintf(stderr,
                     "[deepseek4-moe-tp] remote expert evaluation failed at layer %d\n",
                     layer);
        return false;
    }
    if (ffn_normed_backend) {
        std::fprintf(stderr,
                     "[deepseek4] device-resident batched FFN failed at layer %d: "
                     "%s; refusing an unsafe host fallback\n",
                     layer, batched_err.empty() ? "unknown error" : batched_err.c_str());
        return false;
    }

    ffn_out_host.assign((size_t)n_embd * (size_t)n_tokens, 0.0f);
    std::vector<float> single_out;
    for (int ti = 0; ti < n_tokens; ++ti) {
        MoeHybridFfnTelemetry single_tel;
        if (!eval_moe_hybrid_ffn_single(
                backend, hybrid_cfg, desc, storage, cpu_backend,
                ffn_normed_host + (size_t)ti * (size_t)n_embd,
                selected_host + (size_t)ti * (size_t)n_expert_used,
                weights_host + (size_t)ti * (size_t)n_expert_used,
                n_expert_used, single_out,
                step_tel ? &single_tel : nullptr)) {
            return false;
        }
        add_ffn_telemetry(step_tel, single_tel);
        std::memcpy(ffn_out_host.data() + (size_t)ti * (size_t)n_embd,
                    single_out.data(), sizeof(float) * (size_t)n_embd);
    }
    if (step_tel) step_tel->ffn_eval_us += ds4_elapsed_us(ffn_t0, Ds4TimingClock::now());
    return true;
}

// Host top-k routing of one token over `probs + bias` (the layer's selection
// bias, which includes any router delta loaded with the model). A token whose
// native top-k, the same selection without the delta, holds a protected
// expert keeps its native selection.
static void ds4_top_k_experts(const float * probs, const float * bias, const float * minus,
                              int n_expert, int k, int32_t * out) {
    auto score = [&](int e) {
        return probs[e] + (bias ? bias[e] : 0.0f) - (minus ? minus[e] : 0.0f);
    };
    std::fill(out, out + k, -1);
    for (int expert = 0; expert < n_expert; ++expert) {
        const float s = score(expert);
        for (int slot = 0; slot < k; ++slot) {
            if (out[slot] < 0 || s > score(out[slot])) {
                for (int move = k - 1; move > slot; --move) out[move] = out[move - 1];
                out[slot] = expert;
                break;
            }
        }
    }
}

static void ds4_select_routed_experts(const DeepSeek4Weights & w, int layer, const float * probs,
                                      const float * bias, int k, int32_t * out) {
    const size_t row = (size_t) layer * (size_t) w.n_expert;
    if (!w.protected_experts.empty() && !w.router_bias_delta.empty() && bias) {
        ds4_top_k_experts(probs, bias, w.router_bias_delta.data() + row, w.n_expert, k, out);
        for (int slot = 0; slot < k; ++slot) {
            if (out[slot] >= 0 && w.protected_experts[row + (size_t) out[slot]]) return;
        }
    }
    ds4_top_k_experts(probs, bias, nullptr, w.n_expert, k, out);
}

// `selection_bias`, when given, is a per-token [n_expert, n_tokens] input that
// replaces the layer's single selection bias. Image batches use it: image rows
// select with the image router bias, text rows keep their usual selection.
static Ds4MoeRouting build_moe_routing(
        ggml_context * ctx,
        ggml_tensor * cur,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int n_tokens,
        ggml_tensor * selection_bias = nullptr) {
    Ds4MoeRouting out;
    auto track = [&](ggml_tensor * tensor) {
        if (tensor) out.nodes.push_back(tensor);
        return tensor;
    };
    ggml_tensor * logits = track(ggml_mul_mat(ctx, L.ffn_gate_inp, cur));
    if (w.lora) {
        auto it = w.lora->by_tensor.find(L.ffn_gate_inp);
        if (it != w.lora->by_tensor.end()) {
            for (const LoraWeightEntry & e : it->second) {
                if (e.scale == 0.0f) continue;
                ggml_tensor * delta = track(ggml_mul_mat(ctx, e.a, cur));
                delta = track(ggml_mul_mat(ctx, e.b, delta));
                if (e.scale != 1.0f) {
                    delta = track(ggml_scale(ctx, delta, e.scale));
                }
                logits = track(ggml_add(ctx, logits, delta));
            }
        }
    }

    static const bool fuse_router = ds4_env_flag("LUCE_DS4_FUSE_ROUTER");
    const int k_fused = ds4_effective_expert_count(w);
    if (fuse_router && !selection_bias && n_tokens <= 64 && L.ffn_exp_probs_b &&
        L.ffn_exp_probs_b->type == GGML_TYPE_F32 && w.n_expert <= 1024 && k_fused <= 32 &&
        logits->type == GGML_TYPE_F32 && ggml_is_contiguous(logits)) {
        const bool protect = L.native_selection_bias && L.protected_mask;
        out.selected = track(ggml_ds4_router_select(
            ctx, logits, L.ffn_exp_probs_b,
            protect ? L.native_selection_bias : nullptr,
            protect ? L.protected_mask : nullptr, k_fused));
        out.weights = track(ggml_ds4_router_weights(
            ctx, logits, out.selected, 6.103515625e-5f, w.expert_weight_scale));
        return out;
    }

    // DS4 routes with sqrt(softplus(logit)). Optional bias affects only the
    // top-k expert selection, while expert weights come from the unbiased
    // router probabilities and are normalized after selection.
    ggml_tensor * softplus = track(ggml_softplus(ctx, logits));
    ggml_tensor * probs = track(ggml_sqrt(ctx, softplus));
    ggml_tensor * selection = probs;
    if (selection_bias) {
        selection = track(ggml_add(ctx, selection, selection_bias));
    } else if (L.ffn_exp_probs_b) {
        selection = track(ggml_add(ctx, selection, L.ffn_exp_probs_b));
    }

    const int k_used = ds4_effective_expert_count(w);
    out.selected = track(ggml_top_k(ctx, selection, k_used));
    if (!selection_bias && L.native_selection_bias && L.protected_mask) {
        // As host routing: the native top-k wins when it holds a protected expert.
        ggml_tensor * native = track(ggml_top_k(
            ctx, track(ggml_add(ctx, probs, L.native_selection_bias)), k_used));
        out.selected = track(ggml_ds4_moe_protected_routes(
            ctx, out.selected, native, L.protected_mask));
    }
    ggml_tensor * probs_3d = ggml_reshape_3d(ctx, probs, 1, w.n_expert, n_tokens);
    out.weights = track(ggml_get_rows(ctx, probs_3d, out.selected));
    out.weights = ggml_reshape_2d(ctx, out.weights, k_used, n_tokens);

    ggml_tensor * w_sum = track(ggml_sum_rows(ctx, out.weights));
    w_sum = track(ggml_clamp(ctx, w_sum, 6.103515625e-5f, INFINITY));
    out.weights = track(ggml_div(ctx, out.weights, w_sum));
    if (w.expert_weight_scale != 1.0f) {
        out.weights = track(ggml_scale(ctx, out.weights, w.expert_weight_scale));
    }
    return out;
}

static ggml_tensor * build_moe_ffn(
        ggml_context * ctx,
        ggml_tensor * cur,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int layer_idx,
        int n_tokens,
        ggml_tensor * selection_bias) {

    const int n_embd = w.n_embd;
    int n_used = w.n_expert_used;
    const int n_ff_exp = w.n_ff_exp;
    ggml_tensor * shared_out = build_shared_ffn(ctx, cur, w, L);
    ggml_tensor * routed_out = nullptr;

    if (!selection_bias && layer_idx < w.n_hash_layer && L.ffn_gate_tid2eid) {
        routed_out = ggml_scale(ctx, cur, 0.0f);
    } else {
        Ds4MoeRouting routing = build_moe_routing(ctx, cur, w, L, n_tokens, selection_bias);
        n_used = (int) routing.selected->ne[0];
        ggml_tensor * cur_3d = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
        ggml_tensor * gate_e = ggml_mul_mat_id(ctx, L.ffn_gate_exps, cur_3d, routing.selected);
        ggml_tensor * up_e = ggml_mul_mat_id(ctx, L.ffn_up_exps, cur_3d, routing.selected);
        ggml_mul_mat_set_mixed_mmq(gate_e, w.mixed_mmq_policy);
        ggml_mul_mat_set_mixed_mmq(up_e, w.mixed_mmq_policy);
        gate_e = lora_apply_id(ctx, w.lora.get(), L.ffn_gate_exps, cur_3d, routing.selected, gate_e);
        up_e = lora_apply_id(ctx, w.lora.get(), L.ffn_up_exps, cur_3d, routing.selected, up_e);

        gate_e = ggml_reshape_3d(ctx, gate_e, n_ff_exp, n_used, n_tokens);
        up_e = ggml_reshape_3d(ctx, up_e, n_ff_exp, n_used, n_tokens);
        ggml_tensor * mid_e = build_clamped_swiglu(ctx, gate_e, up_e, w.swiglu_clamp_exp);

        ggml_tensor * down_e = ggml_mul_mat_id(ctx, L.ffn_down_exps, mid_e, routing.selected);
        ggml_mul_mat_set_mixed_mmq(down_e, w.mixed_mmq_policy);
        down_e = lora_apply_id(ctx, w.lora.get(), L.ffn_down_exps, mid_e, routing.selected, down_e);
        down_e = ggml_reshape_3d(ctx, down_e, n_embd, n_used, n_tokens);

        if (ds4_moe_fused_combine_enabled()) {
            return ggml_ds4_moe_fused_combine_shared(ctx, down_e, routing.weights, shared_out);
        } else {
            ggml_tensor * weights_3d = ggml_reshape_3d(ctx, routing.weights, 1, n_used, n_tokens);
            routed_out = ggml_mul(ctx, down_e, weights_3d);
            routed_out = ggml_cont(ctx, ggml_permute(ctx, routed_out, 1, 0, 2, 3));
            routed_out = ggml_sum_rows(ctx, routed_out);
            routed_out = ggml_reshape_2d(ctx, routed_out, n_embd, n_tokens);
            return ggml_add(ctx, shared_out, routed_out);
        }
    }

    return ggml_add(ctx, shared_out, routed_out);
}

// ─── CPU-side HC for hybrid path ────────────────────────────────────────
// HC involves Sinkhorn normalization (iterative, 4×4 matrix) which doesn't
// map well to ggml ops. For the hybrid path (per-layer graph execution),
// we implement HC entirely on CPU between layer graphs.

struct HcPreResult {
    std::vector<float> working;   // [n_embd] — input to sublayer
    float post[4];                // post gates
    float comb[16];               // combine matrix [4×4]
    float pre[4];                 // pre gates (V4.1 hands them to the next sub-block)
};

// Per-layer CPU-side HC weight cache (read from GPU once for CPU fallback and
// CUDA HC scalar parameters).
struct HcWeightsCpu {
    std::vector<uint16_t> fn_data;   // [hc_dim * mix_dim] F16
    std::vector<float> scale_data;   // [3]
    std::vector<float> base_data;    // [2*n_hc + n_hc*n_hc]
    bool loaded = false;
};

struct HcLayerWeightsCpu {
    HcWeightsCpu attn;
    HcWeightsCpu ffn;
};

struct HashRoutingTableCpu {
    std::vector<int32_t> ids;  // [n_vocab, n_expert_used]
    bool loaded = false;
};

static const int32_t * hash_routing_row(
        const HashRoutingTableCpu & table,
        int32_t token_id,
        int table_width) {
    if (!table.loaded || token_id < 0 || table_width <= 0) {
        return nullptr;
    }
    const size_t offset = (size_t) token_id * (size_t) table_width;
    if (offset > table.ids.size() ||
        table.ids.size() - offset < (size_t) table_width) {
        return nullptr;
    }
    return table.ids.data() + offset;
}

static void cpu_rms_norm(float * out, const float * x, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const float scale = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale;
}

static float cpu_dot_f16_row_scalar(const uint16_t * row, const float * x, int cols) {
    float acc = 0.0f;
    for (int c = 0; c < cols; c++) {
        acc += ggml_fp16_to_fp32(row[c]) * x[c];
    }
    return acc;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
static bool ds4_cpu_has_f16c() {
    static int supported = -1;
    if (supported < 0) {
        __builtin_cpu_init();
#if defined(__clang__) && __clang_major__ < 15
        // Clang 14 does not accept "f16c" in __builtin_cpu_supports().
        // AVX2-capable x86 CPUs also provide F16C.
        supported = __builtin_cpu_supports("avx2") ? 1 : 0;
#else
        supported = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) ? 1 : 0;
#endif
    }
    return supported == 1;
}

__attribute__((target("avx2,f16c")))
static float cpu_dot_f16_row_f16c(const uint16_t * row, const float * x, int cols) {
    float acc = 0.0f;
    int c = 0;
    alignas(32) float prod[8];
    for (; c + 7 < cols; c += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(row + c));
        const __m256 wf = _mm256_cvtph_ps(h);
        const __m256 xf = _mm256_loadu_ps(x + c);
        _mm256_store_ps(prod, _mm256_mul_ps(wf, xf));
        acc += prod[0];
        acc += prod[1];
        acc += prod[2];
        acc += prod[3];
        acc += prod[4];
        acc += prod[5];
        acc += prod[6];
        acc += prod[7];
    }
    for (; c < cols; ++c) {
        acc += ggml_fp16_to_fp32(row[c]) * x[c];
    }
    return acc;
}
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,f16c")))
static void cpu_dot_f16_rows3_f16c(const uint16_t * r0, const uint16_t * r1, const uint16_t * r2,
                                   const float * x, int cols,
                                   float * o0, float * o1, float * o2) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    int c = 0;
    alignas(32) float p0[8], p1[8], p2[8];
    for (; c + 7 < cols; c += 8) {
        const __m256 xf = _mm256_loadu_ps(x + c);
        _mm256_store_ps(p0, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r0 + c))), xf));
        _mm256_store_ps(p1, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r1 + c))), xf));
        _mm256_store_ps(p2, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r2 + c))), xf));
        a0 += p0[0]; a1 += p1[0]; a2 += p2[0];
        a0 += p0[1]; a1 += p1[1]; a2 += p2[1];
        a0 += p0[2]; a1 += p1[2]; a2 += p2[2];
        a0 += p0[3]; a1 += p1[3]; a2 += p2[3];
        a0 += p0[4]; a1 += p1[4]; a2 += p2[4];
        a0 += p0[5]; a1 += p1[5]; a2 += p2[5];
        a0 += p0[6]; a1 += p1[6]; a2 += p2[6];
        a0 += p0[7]; a1 += p1[7]; a2 += p2[7];
    }
    for (; c < cols; ++c) {
        a0 += ggml_fp16_to_fp32(r0[c]) * x[c];
        a1 += ggml_fp16_to_fp32(r1[c]) * x[c];
        a2 += ggml_fp16_to_fp32(r2[c]) * x[c];
    }
    *o0 = a0; *o1 = a1; *o2 = a2;
}
#endif

static float cpu_dot_f16_row(const uint16_t * row, const float * x, int cols) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (ds4_cpu_has_f16c()) {
        return cpu_dot_f16_row_f16c(row, x, cols);
    }
#endif
    return cpu_dot_f16_row_scalar(row, x, cols);
}

static void cpu_matvec_f16_serial(float * out, const uint16_t * mat, const float * x, int rows, int cols) {
    // mat: [cols, rows] in row-major F16 (ggml layout: ne[0]=cols, ne[1]=rows)
    // out[r] = dot(mat_row_r, x) for r in [0, rows)
    for (int r = 0; r < rows; r++) {
        const uint16_t * row = mat + (size_t)r * cols;
        out[r] = cpu_dot_f16_row(row, x, cols);
    }
}

static void cpu_matvec_f16(float * out, const uint16_t * mat, const float * x, int rows, int cols) {
    const int64_t ops = (int64_t)rows * (int64_t)cols;
    const int min_parallel_rows = ops >= 262144 ? 1 : 512;
    ds4_parallel_for_tokens(rows, min_parallel_rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t * row = mat + (size_t)r * cols;
            out[r] = cpu_dot_f16_row(row, x, cols);
        }
    });
}

// Persistent worker pool for the decode-path HC fn matvec. Splitting rows
// across threads leaves each row's accumulation order untouched, so results
// are bit-identical to the serial path; only wall time changes. Decode issues
// ~86 of these 24x16384 matvecs per token, so workers spin briefly to catch
// adjacent jobs, then park on a condition variable while the server is idle.
using Ds4HcMatvecPool = BlockingRowPool;

static Ds4HcMatvecPool & ds4_hc_matvec_pool() {
    static Ds4HcMatvecPool pool;
    return pool;
}

static void cpu_matvec_f16_pooled(float * out, const uint16_t * mat, const float * x, int rows, int cols) {
    ds4_hc_matvec_pool().run_chunks(rows, [=](int begin, int end) {
        int row = begin;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (ds4_cpu_has_f16c()) {
            for (; row + 2 < end; row += 3) {
                cpu_dot_f16_rows3_f16c(
                    mat + (size_t) (row + 0) * cols,
                    mat + (size_t) (row + 1) * cols,
                    mat + (size_t) (row + 2) * cols,
                    x, cols, &out[row + 0], &out[row + 1], &out[row + 2]);
            }
        }
#endif
        for (; row < end; ++row) {
            out[row] = cpu_dot_f16_row(mat + (size_t) row * cols, x, cols);
        }
    });
}

// Token-level persistent-pool parallel-for: same splitting semantics as
// ds4_parallel_for_tokens but without per-call thread spawns (a multi-token
// step issues ~86 batched-HC calls, so spawn cost dominates at small n).
// Inner work must stay serial (serial_fn=true paths) - the pool is not
// reentrant.
static void ds4_pool_for_tokens(int n_tokens, const std::function<void(int,int)> & fn) {
    if (n_tokens <= 1) { fn(0, n_tokens); return; }
    static Ds4HcMatvecPool token_pool;
    token_pool.run_custom(n_tokens, [&fn](int t) { fn(t, t + 1); });
}

static void cpu_hc_sinkhorn(float * out, const float * mix, const float * scale,
                             const float * base, int n_hc, int iters, float eps) {
    const float pre_scale  = scale[0];
    const float post_scale = scale[1];
    const float comb_scale = scale[2];

    // Pre weights: sigmoid(mix[i] * pre_scale + base[i]) + eps
    for (int i = 0; i < n_hc; i++) {
        const float z = mix[i] * pre_scale + base[i];
        out[i] = 1.0f / (1.0f + expf(-z)) + eps;
    }
    // Post gates: 2 * sigmoid(mix[n_hc+i] * post_scale + base[n_hc+i])
    for (int i = 0; i < n_hc; i++) {
        const float z = mix[n_hc + i] * post_scale + base[n_hc + i];
        out[n_hc + i] = 2.0f / (1.0f + expf(-z));
    }

    // Combine matrix: Sinkhorn normalization on [n_hc × n_hc]
    float c[16];
    for (int dst = 0; dst < n_hc; dst++) {
        float row_max = -1e30f;
        for (int src = 0; src < n_hc; src++) {
            const int idx = src + dst * n_hc;
            const float v = mix[2 * n_hc + idx] * comb_scale + base[2 * n_hc + idx];
            c[idx] = v;
            if (v > row_max) row_max = v;
        }
        float row_sum = 0.0f;
        for (int src = 0; src < n_hc; src++) {
            const int idx = src + dst * n_hc;
            c[idx] = expf(c[idx] - row_max);
            row_sum += c[idx];
        }
        const float inv = 1.0f / row_sum;
        for (int src = 0; src < n_hc; src++) {
            c[src + dst * n_hc] = c[src + dst * n_hc] * inv + eps;
        }
    }
    // Column normalization
    for (int src = 0; src < n_hc; src++) {
        float sum = 0.0f;
        for (int dst = 0; dst < n_hc; dst++) sum += c[src + dst * n_hc];
        const float inv = 1.0f / (sum + eps);
        for (int dst = 0; dst < n_hc; dst++) c[src + dst * n_hc] *= inv;
    }
    // Additional Sinkhorn iterations
    for (int iter = 1; iter < iters; iter++) {
        for (int dst = 0; dst < n_hc; dst++) {
            float sum = 0.0f;
            for (int src = 0; src < n_hc; src++) sum += c[src + dst * n_hc];
            const float inv = 1.0f / (sum + eps);
            for (int src = 0; src < n_hc; src++) c[src + dst * n_hc] *= inv;
        }
        for (int src = 0; src < n_hc; src++) {
            float sum = 0.0f;
            for (int dst = 0; dst < n_hc; dst++) sum += c[src + dst * n_hc];
            const float inv = 1.0f / (sum + eps);
            for (int dst = 0; dst < n_hc; dst++) c[src + dst * n_hc] *= inv;
        }
    }
    for (int i = 0; i < n_hc * n_hc; i++) out[2 * n_hc + i] = c[i];
}

static void finish_hc_pre_from_mix_into(float * working,
                                        float * post,
                                        float * comb,
                                        const float * hc_state,
                                        const float * mix,
                                        const float * scale_data,
                                        const float * base_data,
                                        int n_embd,
                                        int n_hc,
                                        int sinkhorn_iters,
                                        float * pre_out = nullptr) {
    // Sinkhorn split
    float split[24];  // 2*4 + 4*4 = 24
    cpu_hc_sinkhorn(split, mix, scale_data, base_data, n_hc, sinkhorn_iters, 1.0e-6f);
    if (pre_out) memcpy(pre_out, split, (size_t) n_hc * sizeof(float));

    // Weighted sum: out[d] = Σ_h split[h] * hc_state[h*n_embd + d]
    for (int d = 0; d < n_embd; d++) {
        float acc = 0.0f;
        for (int h = 0; h < n_hc; h++) {
            acc += split[h] * hc_state[(size_t)h * n_embd + d];
        }
        working[d] = acc;
    }

    memcpy(post, split + n_hc, (size_t)n_hc * sizeof(float));
    memcpy(comb, split + 2 * n_hc, (size_t)n_hc * n_hc * sizeof(float));
}

static HcPreResult finish_hc_pre_from_mix(const float * hc_state,
                                          const float * mix,
                                          const float * scale_data,
                                          const float * base_data,
                                          int n_embd,
                                          int n_hc,
                                          int sinkhorn_iters) {
    HcPreResult result;
    result.working.resize(n_embd);
    finish_hc_pre_from_mix_into(result.working.data(), result.post, result.comb,
                                hc_state, mix, scale_data, base_data,
                                n_embd, n_hc, sinkhorn_iters, result.pre);
    return result;
}

static void cpu_hc_pre_into(float * working,
                            float * post,
                            float * comb,
                            const float * hc_state,
                            const uint16_t * fn_data,
                            const float * scale_data,
                            const float * base_data,
                            int n_embd,
                            int n_hc,
                            int sinkhorn_iters,
                            float hc_eps,
                            float * flat,
                            float * mix,
                            bool serial_fn,
                            float * pre_out = nullptr) {
    const int hc_dim = n_hc * n_embd;
    const int mix_dim = 2 * n_hc + n_hc * n_hc;

    // RMSNorm over full HC state
    cpu_rms_norm(flat, hc_state, hc_dim, hc_eps);

    // Matmul: fn^T @ flat → mix[mix_dim]
    // fn is [hc_dim, mix_dim] F16 (ggml layout: ne[0]=hc_dim, ne[1]=mix_dim)
    if (serial_fn) {
        cpu_matvec_f16_serial(mix, fn_data, flat, mix_dim, hc_dim);
    } else {
        cpu_matvec_f16_pooled(mix, fn_data, flat, mix_dim, hc_dim);
    }
    finish_hc_pre_from_mix_into(working, post, comb, hc_state, mix,
                                scale_data, base_data,
                                n_embd, n_hc, sinkhorn_iters, pre_out);
}

static HcPreResult cpu_hc_pre(const float * hc_state, const uint16_t * fn_data,
                               const float * scale_data, const float * base_data,
                               int n_embd, int n_hc, int sinkhorn_iters, float hc_eps) {
    HcPreResult result;
    result.working.resize(n_embd);
    std::vector<float> flat((size_t)n_hc * (size_t)n_embd);
    float mix[24];
    cpu_hc_pre_into(result.working.data(), result.post, result.comb,
                    hc_state, fn_data, scale_data, base_data,
                    n_embd, n_hc, sinkhorn_iters, hc_eps, flat.data(), mix, false,
                    result.pre);
    return result;
}

static bool ds4_hc_cuda_enabled() {
#if defined(LUCE_BACKEND_CUDA)
    return true;
#else
    return false;
#endif
}

static HcPreResult hc_pre_auto(const float * hc_state,
                               const HcWeightsCpu & weights,
                               ggml_tensor * fn_tensor,
                               int n_embd,
                               int n_hc,
                               int sinkhorn_iters,
                               float hc_eps) {
#if defined(LUCE_BACKEND_CUDA)
    if (ds4_hc_cuda_enabled() && fn_tensor && fn_tensor->data) {
        float mix[24];
        if (deepseek4_cuda_hc_pre_mix(hc_state, fn_tensor->data,
                                      n_embd, n_hc, hc_eps, mix)) {
            return finish_hc_pre_from_mix(hc_state, mix,
                                          weights.scale_data.data(),
                                          weights.base_data.data(),
                                          n_embd, n_hc, sinkhorn_iters);
        }
    }
#else
    (void)fn_tensor;
#endif
    return cpu_hc_pre(hc_state, weights.fn_data.data(),
                      weights.scale_data.data(), weights.base_data.data(),
                      n_embd, n_hc, sinkhorn_iters, hc_eps);
}

static void hc_pre_auto_into(float * working,
                             float * post,
                             float * comb,
                             const float * hc_state,
                             const HcWeightsCpu & weights,
                             ggml_tensor * fn_tensor,
                             int n_embd,
                             int n_hc,
                             int sinkhorn_iters,
                             float hc_eps,
                             float * flat,
                             float * mix_scratch,
                             bool serial_fn,
                             float * pre_out = nullptr) {
#if defined(LUCE_BACKEND_CUDA)
    if (ds4_hc_cuda_enabled() && fn_tensor && fn_tensor->data) {
        float mix[24];
        if (deepseek4_cuda_hc_pre_mix(hc_state, fn_tensor->data,
                                      n_embd, n_hc, hc_eps, mix)) {
            finish_hc_pre_from_mix_into(working, post, comb, hc_state, mix,
                                        weights.scale_data.data(),
                                        weights.base_data.data(),
                                        n_embd, n_hc, sinkhorn_iters, pre_out);
            return;
        }
    }
#else
    (void)fn_tensor;
#endif
    cpu_hc_pre_into(working, post, comb,
                    hc_state, weights.fn_data.data(),
                    weights.scale_data.data(), weights.base_data.data(),
                    n_embd, n_hc, sinkhorn_iters, hc_eps, flat, mix_scratch, serial_fn,
                    pre_out);
}

// Batches up to this size compute the HC pre-mix token by token.
constexpr int kHcPreSequentialTokens = 8;

static void hc_pre_batch(std::vector<float> & working,
                         std::vector<float> & post,
                         std::vector<float> & comb,
                         const float * hc_state,
                         const HcWeightsCpu & weights,
                         ggml_tensor * fn_tensor,
                         int n_tokens,
                         int n_embd,
                         int n_hc,
                         int sinkhorn_iters,
                         float hc_eps,
                         std::vector<float> * pre = nullptr) {
    const size_t hc_dim = (size_t)n_embd * (size_t)n_hc;
    working.resize((size_t)n_tokens * (size_t)n_embd);
    post.resize((size_t)n_tokens * (size_t)n_hc);
    comb.resize((size_t)n_tokens * (size_t)n_hc * (size_t)n_hc);
    if (pre) pre->resize((size_t)n_tokens * (size_t)n_hc);

    // A few tokens (a speculative verify batch) compute their mixes in one
    // pass, on the device when single-token decode uses it (one round trip
    // for the batch) or as one row-parallel host job; larger batches spread
    // tokens over the pool instead. Every token's mix is computed exactly as
    // single-token decode computes it.
    const bool token_parallel = n_tokens > kHcPreSequentialTokens;
    if (!token_parallel && n_tokens > 1) {
        const int mix_dim = 2 * n_hc + n_hc * n_hc;
        std::vector<float> mix((size_t) mix_dim * (size_t) n_tokens);
        bool device_mix = false;
#if defined(LUCE_BACKEND_CUDA)
        device_mix = ds4_hc_cuda_enabled() && fn_tensor && fn_tensor->data &&
            deepseek4_cuda_hc_pre_mix_batch(hc_state, n_tokens, fn_tensor->data,
                                            n_embd, n_hc, hc_eps, mix.data());
#endif
        if (!device_mix) {
            std::vector<float> flat(hc_dim * (size_t) n_tokens);
            for (int t = 0; t < n_tokens; ++t) {
                cpu_rms_norm(flat.data() + (size_t) t * hc_dim, hc_state + (size_t) t * hc_dim,
                             (int) hc_dim, hc_eps);
            }
            const uint16_t * fn = weights.fn_data.data();
            ds4_hc_matvec_pool().run_chunks(n_tokens * mix_dim, [&](int begin, int end) {
                for (int r = begin; r < end; ++r) {
                    const int t = r / mix_dim;
                    const int row = r % mix_dim;
                    mix[(size_t) r] = cpu_dot_f16_row(fn + (size_t) row * hc_dim,
                                                      flat.data() + (size_t) t * hc_dim, (int) hc_dim);
                }
            });
        }
        for (int t = 0; t < n_tokens; ++t) {
            finish_hc_pre_from_mix_into(working.data() + (size_t) t * n_embd,
                                        post.data() + (size_t) t * n_hc,
                                        comb.data() + (size_t) t * n_hc * (size_t) n_hc,
                                        hc_state + (size_t) t * hc_dim,
                                        mix.data() + (size_t) t * mix_dim,
                                        weights.scale_data.data(), weights.base_data.data(),
                                        n_embd, n_hc, sinkhorn_iters,
                                        pre ? pre->data() + (size_t) t * n_hc : nullptr);
        }
        return;
    }
    auto run_tokens = [&](int t0, int t1) {
        std::vector<float> flat(hc_dim);
        float mix[24];
        for (int t = t0; t < t1; ++t) {
            hc_pre_auto_into(working.data() + (size_t)t * n_embd,
                             post.data() + (size_t)t * n_hc,
                             comb.data() + (size_t)t * n_hc * (size_t)n_hc,
                             hc_state + (size_t)t * hc_dim,
                             weights,
                             fn_tensor,
                             n_embd,
                             n_hc,
                             sinkhorn_iters,
                             hc_eps,
                             flat.data(),
                             mix,
                             /*serial_fn=*/token_parallel,
                             pre ? pre->data() + (size_t)t * n_hc : nullptr);
        }
    };
    if (token_parallel) {
        ds4_pool_for_tokens(n_tokens, run_tokens);
    } else {
        run_tokens(0, n_tokens);
    }
}

static void cpu_hc_post(float * out_hc, const float * block_out,
                         const float * residual_hc, const float * post,
                         const float * comb, int n_embd, int n_hc) {
    for (int dst = 0; dst < n_hc; dst++) {
        for (int d = 0; d < n_embd; d++) {
            float acc = block_out[d] * post[dst];
            for (int src = 0; src < n_hc; src++) {
                acc += comb[dst + src * n_hc] * residual_hc[(size_t)src * n_embd + d];
            }
            out_hc[(size_t)dst * n_embd + d] = acc;
        }
    }
}

// V4.1 staggers the hyper-connection pre-mix (model.py Block.forward): a
// sub-block's input is collapsed with the previous sub-block's `pre`
// coefficients (one-hot copy 0 before the first layer), its own `pre` feeds
// the next sub-block, and the head collapses with the last FFN's `pre`. V4
// collapses every sub-block with its own coefficients (and has output_hc_*).
static void ds4_hc_collapse(float * out, const float * hc_state, const float * pre,
                             int n_embd, int n_hc) {
    for (int d = 0; d < n_embd; ++d) {
        float acc = 0.0f;
        for (int h = 0; h < n_hc; ++h) acc += pre[h] * hc_state[(size_t) h * n_embd + d];
        out[d] = acc;
    }
}

static void hc_post_batch(std::vector<float> & out_hc,
                          const float * block_out,
                          const float * residual_hc,
                          const float * post,
                          const float * comb,
                          int n_tokens,
                          int n_embd,
                          int n_hc) {
    const size_t hc_dim = (size_t)n_embd * (size_t)n_hc;
    out_hc.resize((size_t)n_tokens * hc_dim);
    if (n_tokens == 1) {
        // Decode: split the n_hc independent destination streams across the
        // persistent pool. Per-element accumulation order is unchanged, so
        // the result is bit-identical to the serial loop.
        struct Ctx { const float * block; const float * res; const float * post; const float * comb; float * out; int n_embd; int n_hc; };
        Ctx c{block_out, residual_hc, post, comb, out_hc.data(), n_embd, n_hc};
        ds4_hc_matvec_pool().run_custom(n_hc, [&c](int h) {
            for (int d = 0; d < c.n_embd; ++d) {
                float acc = c.block[d] * c.post[h];
                for (int src = 0; src < c.n_hc; ++src) {
                    acc += c.comb[h + src * c.n_hc] * c.res[(size_t)src * c.n_embd + d];
                }
                c.out[(size_t)h * c.n_embd + d] = acc;
            }
        });
        return;
    }
    ds4_pool_for_tokens(n_tokens, [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            cpu_hc_post(out_hc.data() + (size_t)t * hc_dim,
                        block_out + (size_t)t * n_embd,
                        residual_hc + (size_t)t * hc_dim,
                        post + (size_t)t * n_hc,
                        comb + (size_t)t * n_hc * (size_t)n_hc,
                        n_embd,
                        n_hc);
        }
    });
}

static void hc_output_batch(std::vector<float> & final_embd,
                            const float * hc_state,
                            const HcWeightsCpu & weights,
                            int n_tokens,
                            int n_embd,
                            int n_hc,
                            float hc_eps) {
    const size_t hc_dim = (size_t)n_embd * (size_t)n_hc;
    final_embd.resize((size_t)n_tokens * (size_t)n_embd);
    ds4_pool_for_tokens(n_tokens, [&](int t0, int t1) {
        std::vector<float> flat(hc_dim);
        std::vector<float> pre((size_t)n_hc);
        std::vector<float> hc_weights((size_t)n_hc);
        for (int t = t0; t < t1; ++t) {
            const float * token_hc = hc_state + (size_t)t * hc_dim;
            float * out = final_embd.data() + (size_t)t * n_embd;
            cpu_rms_norm(flat.data(), token_hc, (int)hc_dim, hc_eps);
            cpu_matvec_f16_serial(pre.data(), weights.fn_data.data(), flat.data(), n_hc, (int)hc_dim);
            for (int i = 0; i < n_hc; ++i) {
                const float z = pre[(size_t)i] * weights.scale_data[0] +
                                weights.base_data[(size_t)i];
                hc_weights[(size_t)i] = 1.0f / (1.0f + expf(-z)) + 1.0e-6f;
            }
            for (int d = 0; d < n_embd; ++d) {
                float acc = 0.0f;
                for (int h = 0; h < n_hc; ++h) {
                    acc += hc_weights[(size_t)h] * token_hc[(size_t)h * n_embd + d];
                }
                out[(size_t)d] = acc;
            }
        }
    });
}

static bool load_tensor_to_f32_cpu(std::vector<float> & dst, ggml_tensor * t) {
    if (!t) return false;

    const size_t elems = ggml_nelements(t);
    dst.resize(elems);
    if (elems == 0) return true;

    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, dst.data(), 0, ggml_nbytes(t));
        return true;
    }

    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    if (!tr || !tr->to_float || t->ne[0] <= 0) return false;

    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());

    const int64_t cols = t->ne[0];
    const int64_t rows = (int64_t)elems / cols;
    const size_t row_bytes = ggml_row_size(t->type, cols);
    for (int64_t r = 0; r < rows; ++r) {
        tr->to_float(raw.data() + (size_t)r * row_bytes,
                     dst.data() + (size_t)r * (size_t)cols,
                     cols);
    }
    return true;
}

static bool load_tensor_to_f16_cpu(std::vector<uint16_t> & dst, ggml_tensor * t) {
    if (!t) return false;

    const size_t elems = ggml_nelements(t);
    dst.resize(elems);
    if (elems == 0) return true;

    if (t->type == GGML_TYPE_F16) {
        ggml_backend_tensor_get(t, dst.data(), 0, ggml_nbytes(t));
        return true;
    }

    std::vector<float> f32;
    if (!load_tensor_to_f32_cpu(f32, t)) return false;
    ggml_fp32_to_fp16_row(f32.data(), reinterpret_cast<ggml_fp16_t *>(dst.data()), (int64_t)elems);
    return true;
}

static bool load_hc_weights_cpu(HcWeightsCpu & dst, ggml_tensor * fn,
                                ggml_tensor * scale, ggml_tensor * base) {
    if (dst.loaded) return true;
    if (!fn || !scale || !base) return false;
    if (!load_tensor_to_f16_cpu(dst.fn_data, fn) ||
        !load_tensor_to_f32_cpu(dst.scale_data, scale) ||
        !load_tensor_to_f32_cpu(dst.base_data, base)) {
        dst.fn_data.clear();
        dst.scale_data.clear();
        dst.base_data.clear();
        return false;
    }
    dst.loaded = true;
    return true;
}

static void reset_hc_weights_cpu(HcWeightsCpu & w) {
    w.fn_data.clear();
    w.scale_data.clear();
    w.base_data.clear();
    w.loaded = false;
}

static void reset_hc_layer_weights_cpu(std::vector<HcLayerWeightsCpu> & weights) {
    for (HcLayerWeightsCpu & layer : weights) {
        reset_hc_weights_cpu(layer.attn);
        reset_hc_weights_cpu(layer.ffn);
    }
    weights.clear();
}

struct DeepSeek4HybridRuntime {
    const ggml_context * owner_ctx = nullptr;
    std::vector<HcLayerWeightsCpu> hc_layer_weights;
    HcWeightsCpu hc_output_weights;
    std::vector<HashRoutingTableCpu> hash_routing_tables;
    DeepSeek4EngramApplyRunner engram_apply;
    Ds4IndexSelectionStore index_selection;

    void destroy() {
        reset_hc_layer_weights_cpu(hc_layer_weights);
        reset_hc_weights_cpu(hc_output_weights);
        hash_routing_tables.clear();
        hash_routing_tables.shrink_to_fit();
        engram_apply.release();
        index_selection.free();
        owner_ctx = nullptr;
    }
};

static thread_local DeepSeek4HybridRuntime ds4_hybrid_runtime;

static const void * hc_fn_device_ptr(const HcWeightsCpu &, ggml_tensor * fn) {
    if (!fn) return nullptr;
    if (fn->type == GGML_TYPE_F16) return fn->data;
    return nullptr;
}

static bool load_hash_routing_cpu(HashRoutingTableCpu & dst, ggml_tensor * table) {
    if (dst.loaded) return true;
    if (!table) return false;
    dst.ids.resize(ggml_nelements(table));
    ggml_backend_tensor_get(table, dst.ids.data(), 0, ggml_nbytes(table));
    dst.loaded = true;
    return true;
}

static bool deepseek4_step_hybrid(
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        DeepSeek4Cache & cache,
        MoeHybridStorage & moe_hybrid,
        const float * embed,
        int n_tokens,
        int kv_start,
        std::vector<float> & out_logits,
        const int32_t * token_ids,
        MoeHybridStreamEngine * stream_engine,
        DeepSeek4StepTelemetry * telemetry,
        MoeHybridRoutingStats * routing_stats,
        MoeExpertComputeRuntime * expert_runtime,
        bool need_logits = true,
        DeepSeek4ResidualDump * residual_dump = nullptr) {
    const auto step_t0 = Ds4TimingClock::now();
    const int n_embd = w.n_embd;
    const int n_hc = w.n_hc;
    const int hc_dim = n_hc * n_embd;
    ggml_backend_t cpu_backend = moe_hybrid.cpu_backend;
    ggml_gallocr_t hot_alloc = nullptr;
    ggml_gallocr_t cold_alloc = nullptr;

    // HC state: 4 streams, each n_embd. Initialize to copies of embedding.
    // For n_tokens=1 (decode), embed is [n_embd].
    std::vector<float> hc_state((size_t)hc_dim * (size_t)n_tokens);
    for (int t = 0; t < n_tokens; t++) {
        for (int h = 0; h < n_hc; h++) {
            memcpy(hc_state.data() + (size_t)t * hc_dim + (size_t)h * n_embd,
                   embed + (size_t)t * n_embd, (size_t)n_embd * sizeof(float));
        }
    }

    // Cache host mirrors by model ownership so unload/reload cannot reuse
    // tensor data from a previous model context.
    DeepSeek4HybridRuntime & runtime = ds4_hybrid_runtime;
    if (runtime.owner_ctx != w.ctx ||
        runtime.hc_layer_weights.size() != (size_t) w.n_layer) {
        runtime.destroy();
        runtime.owner_ctx = w.ctx;
    }
    auto & hc_layer_weights = runtime.hc_layer_weights;
    auto & hc_output_weights = runtime.hc_output_weights;
    auto & hash_routing_tables = runtime.hash_routing_tables;
    if (hc_layer_weights.empty()) {
        hc_layer_weights.resize((size_t)w.n_layer);
        hash_routing_tables.resize((size_t)w.n_layer);
        for (int il = 0; il < w.n_layer; il++) {
            const DeepSeek4Layer & L = w.layers[(size_t)il];
            load_hc_weights_cpu(hc_layer_weights[il].attn, L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base);
            load_hc_weights_cpu(hc_layer_weights[il].ffn, L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base);
            if (il < w.n_hash_layer && L.ffn_gate_tid2eid) {
                load_hash_routing_cpu(hash_routing_tables[(size_t)il], L.ffn_gate_tid2eid);
            }
        }
        load_hc_weights_cpu(hc_output_weights, w.output_hc_fn, w.output_hc_scale, w.output_hc_base);
    }
    // Staggered pre-mix (see ds4_hc_collapse): the previous sub-block's
    // coefficients, one-hot copy 0 before the first layer.
    const bool staggered_pre = w.hc_staggered_pre;
    float prev_pre[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    if (staggered_pre && (n_hc > 4 || n_tokens != 1)) {
        std::fprintf(stderr, "[deepseek4] staggered hyper-connection step needs n_hc <= 4 and one token (got %d, %d)\n",
                     n_hc, n_tokens);
        return false;
    }
    std::vector<float> engram_keys;
    if (!ds4_engram_read_keys(w, cache.engram_tokens, token_ids, kv_start, n_tokens,
                              engram_keys, telemetry) ||
        !runtime.index_selection.ensure(backend, w, n_tokens)) {
        return false;
    }

    if (residual_dump) {
        residual_dump->reset(w.n_layer, n_embd);
    }
    for (int il = 0; il < w.n_layer; ++il) {
        const DeepSeek4Layer & L = w.layers[(size_t) il];
        DeepSeek4LayerCache & lc = cache.layers[(size_t) il];
        DeepSeek4LayerCache & comp_lc = ds4_comp_cache(cache, w, il);
        const HcLayerWeightsCpu & hc_lw = hc_layer_weights[(size_t)il];
        if (!ds4_engram_apply_host(backend, w, il, engram_keys, hc_state.data(), n_tokens,
                                   runtime.engram_apply, telemetry)) {
            return false;
        }

        // ── HC pre (attention) ──────────────────────────────────────
        // For decode (n_tokens=1): compute working vector from HC state
        const auto hc_pre_attn_t0 = Ds4TimingClock::now();
        std::vector<float> cur((size_t)n_embd * (size_t)n_tokens);
        HcPreResult hc_attn_result;
        if (hc_lw.attn.loaded && n_tokens == 1) {
            hc_attn_result = hc_pre_auto(hc_state.data(), hc_lw.attn, L.hc_attn_fn,
                                         n_embd, n_hc, w.n_hc_sinkhorn_iter, w.hc_eps);
            if (staggered_pre) {
                ds4_hc_collapse(cur.data(), hc_state.data(), prev_pre, n_embd, n_hc);
                memcpy(prev_pre, hc_attn_result.pre, (size_t) n_hc * sizeof(float));
            } else {
                memcpy(cur.data(), hc_attn_result.working.data(), (size_t)n_embd * sizeof(float));
            }
        } else {
            // Fallback: use first HC stream
            memcpy(cur.data(), hc_state.data(), (size_t)n_embd * (size_t)n_tokens * sizeof(float));
        }
        if (telemetry) telemetry->hc_pre_attn_us += ds4_elapsed_us(hc_pre_attn_t0, Ds4TimingClock::now());
        if (residual_dump) {
            residual_dump->record_layer(
                il, cur.data() + (size_t)(n_tokens - 1) * (size_t)n_embd, n_embd);
        }

        // ── Build attention graph ───────────────────────────────────
        const auto attn_build_t0 = Ds4TimingClock::now();
        const size_t lora_extra = ds4_lora_extra_nodes_layer(w, L);
        const size_t ctx_size = 48 * 1024 * 1024 + lora_extra * ggml_tensor_overhead() * 4;
        ggml_init_params params{};
        params.mem_size = ctx_size;
        params.mem_buffer = nullptr;
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        if (!ctx) {
            if (hot_alloc) ggml_gallocr_free(hot_alloc);
            if (cold_alloc) ggml_gallocr_free(cold_alloc);
            return false;
        }

        ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp);
        std::vector<DeepSeek4I32InputBinding> i32_inputs;
        std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
        std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE + lora_extra, false);

        ggml_tensor * normed = build_rms_norm(ctx, inp, L.attn_norm, w.rms_eps);
        ggml_tensor * store_view = runtime.index_selection.view(ctx, 0, n_tokens);
        ggml_tensor * index_selection = store_view;
        ggml_tensor * attn_out = build_mla_attention(ctx, gf, normed, w, L, lc, comp_lc, il,
                                                     kv_start, n_tokens, nullptr,
                                                     i32_inputs, i32_array_inputs,
                                                     i64_array_inputs, nullptr,
                                                     DeepSeek4AttentionImpl::Explicit, nullptr, {},
                                                     &index_selection);
        ds4_publish_index_selection(ctx, gf, w, il, store_view, index_selection);
        // Output just attn_out (HC post handles the residual mixing)
        ggml_build_forward_expand(gf, attn_out);
        ggml_gallocr_t attn_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(attn_alloc, gf)) {
            ggml_gallocr_free(attn_alloc);
            ggml_free(ctx);
            if (hot_alloc) ggml_gallocr_free(hot_alloc);
            if (cold_alloc) ggml_gallocr_free(cold_alloc);
            return false;
        }
        if (telemetry) telemetry->attn_build_us += ds4_elapsed_us(attn_build_t0, Ds4TimingClock::now());
        ggml_backend_tensor_set(inp, cur.data(), 0, sizeof(float) * cur.size());
        for (const DeepSeek4I32InputBinding & binding : i32_inputs) {
            ggml_backend_tensor_set(binding.tensor, &binding.value, 0, sizeof(binding.value));
        }
        for (const DeepSeek4I32ArrayBinding & binding : i32_array_inputs) {
            ggml_backend_tensor_set(binding.tensor, binding.values.data(), 0,
                                    sizeof(int32_t) * binding.values.size());
        }
        for (const DeepSeek4I64ArrayBinding & binding : i64_array_inputs) {
            ggml_backend_tensor_set(binding.tensor, binding.values.data(), 0,
                                    sizeof(int64_t) * binding.values.size());
        }
        const auto attn_compute_t0 = Ds4TimingClock::now();
        bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        if (telemetry) telemetry->attn_compute_us += ds4_elapsed_us(attn_compute_t0, Ds4TimingClock::now());
        std::vector<float> attn_out_host((size_t)n_embd * (size_t)n_tokens);
        if (ok) {
            const auto attn_read_t0 = Ds4TimingClock::now();
            ggml_backend_tensor_get(attn_out, attn_out_host.data(), 0, sizeof(float) * attn_out_host.size());
            if (telemetry) telemetry->attn_read_us += ds4_elapsed_us(attn_read_t0, Ds4TimingClock::now());
        }
        ggml_gallocr_free(attn_alloc);
        ggml_free(ctx);
        if (!ok) {
            if (hot_alloc) ggml_gallocr_free(hot_alloc);
            if (cold_alloc) ggml_gallocr_free(cold_alloc);
            return false;
        }

        // ── HC post (attention) ─────────────────────────────────────
        const auto hc_post_attn_t0 = Ds4TimingClock::now();
        if (hc_lw.attn.loaded && n_tokens == 1) {
            std::vector<float> new_hc((size_t)hc_dim);
            cpu_hc_post(new_hc.data(), attn_out_host.data(), hc_state.data(),
                        hc_attn_result.post, hc_attn_result.comb, n_embd, n_hc);
            memcpy(hc_state.data(), new_hc.data(), (size_t)hc_dim * sizeof(float));
        } else {
            for (int i = 0; i < n_embd * n_tokens; i++) {
                hc_state[(size_t)i] += attn_out_host[(size_t)i];
            }
        }
        if (telemetry) telemetry->hc_post_attn_us += ds4_elapsed_us(hc_post_attn_t0, Ds4TimingClock::now());

        // ── HC pre (FFN) ────────────────────────────────────────────
        const auto hc_pre_ffn_t0 = Ds4TimingClock::now();
        std::vector<float> ffn_working((size_t)n_embd * (size_t)n_tokens);
        HcPreResult hc_ffn_result;
        if (hc_lw.ffn.loaded && n_tokens == 1) {
            hc_ffn_result = hc_pre_auto(hc_state.data(), hc_lw.ffn, L.hc_ffn_fn,
                                        n_embd, n_hc, w.n_hc_sinkhorn_iter, w.hc_eps);
            if (staggered_pre) {
                ds4_hc_collapse(ffn_working.data(), hc_state.data(), prev_pre, n_embd, n_hc);
                memcpy(prev_pre, hc_ffn_result.pre, (size_t) n_hc * sizeof(float));
            } else {
                memcpy(ffn_working.data(), hc_ffn_result.working.data(), (size_t)n_embd * sizeof(float));
            }
        } else {
            memcpy(ffn_working.data(), hc_state.data(), (size_t)n_embd * (size_t)n_tokens * sizeof(float));
        }
        if (telemetry) telemetry->hc_pre_ffn_us += ds4_elapsed_us(hc_pre_ffn_t0, Ds4TimingClock::now());

        // ── FFN ─────────────────────────────────────────────────────
        std::vector<float> ffn_out_host((size_t)n_embd * (size_t)n_tokens, 0.0f);

        if (il < w.n_hash_layer && L.ffn_gate_tid2eid) {
            // Hash-routed layers: selected experts come from token_id -> expert_ids,
            // while weights still come from router probabilities for those experts.
            if (!token_ids || !hash_routing_tables[(size_t)il].loaded) {
                std::fprintf(stderr, "[deepseek4] missing token ids/hash table for layer %d\n", il);
                if (hot_alloc) ggml_gallocr_free(hot_alloc);
                if (cold_alloc) ggml_gallocr_free(cold_alloc);
                return false;
            }
            const size_t route_lora_extra = lora_extra_graph_nodes_for(w.lora.get(), L.ffn_gate_inp);
            ggml_init_params ffn_params{};
            const auto route_build_t0 = Ds4TimingClock::now();
            ffn_params.mem_size = 16 * 1024 * 1024 + route_lora_extra * ggml_tensor_overhead() * 4;
            ffn_params.mem_buffer = nullptr;
            ffn_params.no_alloc = true;
            ggml_context * ffn_ctx = ggml_init(ffn_params);
            if (!ffn_ctx) {
                if (hot_alloc) ggml_gallocr_free(hot_alloc);
                if (cold_alloc) ggml_gallocr_free(cold_alloc);
                return false;
            }
            ggml_tensor * ffn_inp = ggml_new_tensor_2d(ffn_ctx, GGML_TYPE_F32, n_embd, n_tokens);
            ggml_set_input(ffn_inp);
            ggml_tensor * ffn_normed = build_rms_norm(ffn_ctx, ffn_inp, L.ffn_norm, w.rms_eps);
            ggml_tensor * router_logits = lora_mul_mat(ffn_ctx, w.lora.get(), L.ffn_gate_inp, ffn_normed);
            ggml_tensor * router_probs = ggml_sqrt(ffn_ctx, ggml_softplus(ffn_ctx, router_logits));
            ggml_cgraph * ffn_gf = ggml_new_graph_custom(
                ffn_ctx, GGML_DEFAULT_GRAPH_SIZE + route_lora_extra, false);
            ggml_build_forward_expand(ffn_gf, ffn_normed);
            ggml_build_forward_expand(ffn_gf, router_probs);
            ggml_gallocr_t ffn_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            if (!ggml_gallocr_alloc_graph(ffn_alloc, ffn_gf)) {
                ggml_gallocr_free(ffn_alloc); ggml_free(ffn_ctx);
                if (hot_alloc) ggml_gallocr_free(hot_alloc);
                if (cold_alloc) ggml_gallocr_free(cold_alloc);
                return false;
            }
            if (telemetry) telemetry->route_build_us += ds4_elapsed_us(route_build_t0, Ds4TimingClock::now());
            ggml_backend_tensor_set(ffn_inp, ffn_working.data(), 0, sizeof(float) * ffn_working.size());
            const auto route_compute_t0 = Ds4TimingClock::now();
            ok = ggml_backend_graph_compute(backend, ffn_gf) == GGML_STATUS_SUCCESS;
            if (telemetry) telemetry->route_compute_us += ds4_elapsed_us(route_compute_t0, Ds4TimingClock::now());
            std::vector<float> ffn_normed_host((size_t)n_embd * (size_t)n_tokens);
            std::vector<float> probs_host((size_t)w.n_expert * (size_t)n_tokens);
            if (ok) {
                const auto route_read_t0 = Ds4TimingClock::now();
                ggml_backend_tensor_get(ffn_normed, ffn_normed_host.data(), 0, sizeof(float) * ffn_normed_host.size());
                ggml_backend_tensor_get(router_probs, probs_host.data(), 0, sizeof(float) * probs_host.size());
                if (telemetry) telemetry->route_read_us += ds4_elapsed_us(route_read_t0, Ds4TimingClock::now());
            }
            ggml_gallocr_free(ffn_alloc);
            ggml_free(ffn_ctx);
            if (!ok) {
                if (hot_alloc) ggml_gallocr_free(hot_alloc);
                if (cold_alloc) ggml_gallocr_free(cold_alloc);
                return false;
            }

            const int route_width = ds4_effective_expert_count(w);
            std::vector<int32_t> selected_host((size_t)route_width * (size_t)n_tokens);
            std::vector<float> weights_host((size_t)route_width * (size_t)n_tokens);
            const auto route_select_t0 = Ds4TimingClock::now();
            for (int ti = 0; ti < n_tokens; ++ti) {
                const int32_t tok = token_ids[ti];
                const int32_t * row = hash_routing_row(
                    hash_routing_tables[(size_t)il], tok, w.n_expert_used);
                if (!row) {
                    std::fprintf(stderr, "[deepseek4] token id %d outside hash table for layer %d\n", tok, il);
                    if (hot_alloc) ggml_gallocr_free(hot_alloc);
                    if (cold_alloc) ggml_gallocr_free(cold_alloc);
                    return false;
                }
                float sum = 0.0f;
                for (int ei = 0; ei < route_width; ++ei) {
                    const int32_t expert = row[ei];
                    selected_host[(size_t)ti * (size_t)route_width + (size_t)ei] = expert;
                    float prob = 0.0f;
                    if (expert >= 0 && expert < w.n_expert) {
                        prob = probs_host[(size_t)ti * (size_t)w.n_expert + (size_t)expert];
                    }
                    weights_host[(size_t)ti * (size_t)route_width + (size_t)ei] = prob;
                    sum += prob;
                }
                sum = std::max(sum, 6.103515625e-5f);
                for (int ei = 0; ei < route_width; ++ei) {
                    float & weight = weights_host[(size_t)ti * (size_t)route_width + (size_t)ei];
                    weight = weight / sum * w.expert_weight_scale;
                }
            }
            if (telemetry) telemetry->route_select_us += ds4_elapsed_us(route_select_t0, Ds4TimingClock::now());
            if (routing_stats) {
                for (int ti = 0; ti < n_tokens; ++ti) {
                    observe_active_routing(routing_stats, il,
                        selected_host.data() + (size_t)ti * (size_t)route_width,
                        weights_host.data() + (size_t)ti * (size_t)route_width,
                        route_width);
                }
            }

            MoeHybridConfig hybrid_cfg = make_ds4_moe_hybrid_config(w);
            MoeLayerDesc desc = make_ds4_moe_layer_desc(L, w.lora.get());
            auto & storage = moe_hybrid.layers[(size_t) il];
            MoeExpertCompute * expert_compute =
                expert_runtime ? expert_runtime->compute_ptr() : nullptr;
            const MoeExpertLayer * expert_layer =
                expert_runtime ? expert_runtime->layer_ptr((size_t)il) : nullptr;
            if (!eval_ds4_hybrid(
                    backend, cpu_backend, hybrid_cfg, desc, &moe_hybrid, storage, stream_engine,
                    il, n_embd, route_width,
                    ffn_normed_host.data(), selected_host.data(), weights_host.data(),
                    n_tokens, ffn_out_host, &hot_alloc, &cold_alloc,
                    expert_compute, expert_layer, telemetry)) {
                if (hot_alloc) ggml_gallocr_free(hot_alloc);
                if (cold_alloc) ggml_gallocr_free(cold_alloc);
                return false;
            }
        } else {
            // MoE layers: compute routing on GPU, experts via hybrid
            const auto route_build_t0 = Ds4TimingClock::now();
            const size_t next_route_extra = (il + 1 < w.n_layer)
                ? lora_extra_graph_nodes_for(w.lora.get(), w.layers[(size_t) (il + 1)].ffn_gate_inp)
                : 0;
            const size_t route_lora_extra =
                lora_extra_graph_nodes_for(w.lora.get(), L.ffn_gate_inp) + next_route_extra;
            ggml_init_params ffn_params{};
            ffn_params.mem_size = 16 * 1024 * 1024 + route_lora_extra * ggml_tensor_overhead() * 4;
            ffn_params.mem_buffer = nullptr;
            ffn_params.no_alloc = true;
            ggml_context * ffn_ctx = ggml_init(ffn_params);
            if (!ffn_ctx) {
                if (hot_alloc) ggml_gallocr_free(hot_alloc);
                if (cold_alloc) ggml_gallocr_free(cold_alloc);
                return false;
            }
            ggml_tensor * ffn_inp = ggml_new_tensor_2d(ffn_ctx, GGML_TYPE_F32, n_embd, n_tokens);
            ggml_set_input(ffn_inp);
            ggml_tensor * ffn_normed = build_rms_norm(ffn_ctx, ffn_inp, L.ffn_norm, w.rms_eps);
            ggml_tensor * router_logits = lora_mul_mat(ffn_ctx, w.lora.get(), L.ffn_gate_inp, ffn_normed);
            ggml_tensor * router_probs = ggml_sqrt(ffn_ctx, ggml_softplus(ffn_ctx, router_logits));
            ggml_cgraph * ffn_gf = ggml_new_graph_custom(
                ffn_ctx, GGML_DEFAULT_GRAPH_SIZE + route_lora_extra, false);
            ggml_build_forward_expand(ffn_gf, ffn_normed);
            ggml_build_forward_expand(ffn_gf, router_probs);
            ggml_tensor * probs_pair = build_ds4_next_layer_router(
                ffn_ctx, ffn_gf, ffn_inp, router_probs, w, moe_hybrid, il);
            ggml_gallocr_t ffn_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            if (!ggml_gallocr_alloc_graph(ffn_alloc, ffn_gf)) {
                ggml_gallocr_free(ffn_alloc); ggml_free(ffn_ctx);
                if (hot_alloc) ggml_gallocr_free(hot_alloc);
                if (cold_alloc) ggml_gallocr_free(cold_alloc);
                return false;
            }
            if (telemetry) telemetry->route_build_us += ds4_elapsed_us(route_build_t0, Ds4TimingClock::now());
            ggml_backend_tensor_set(ffn_inp, ffn_working.data(), 0, sizeof(float) * ffn_working.size());
            const auto route_compute_t0 = Ds4TimingClock::now();
            ok = ggml_backend_graph_compute(backend, ffn_gf) == GGML_STATUS_SUCCESS;
            if (telemetry) telemetry->route_compute_us += ds4_elapsed_us(route_compute_t0, Ds4TimingClock::now());
            if (!ok) {
                ggml_gallocr_free(ffn_alloc); ggml_free(ffn_ctx);
                if (hot_alloc) ggml_gallocr_free(hot_alloc);
                if (cold_alloc) ggml_gallocr_free(cold_alloc);
                return false;
            }

            std::vector<float> ffn_normed_host((size_t)n_embd * (size_t)n_tokens);
            std::vector<float> probs_host((size_t)w.n_expert * (size_t)n_tokens);
            const int route_width = ds4_effective_expert_count(w);
            std::vector<int32_t> selected_host((size_t)route_width * (size_t)n_tokens);
            std::vector<float> weights_host((size_t)route_width * (size_t)n_tokens);
            const auto route_read_t0 = Ds4TimingClock::now();
            ggml_backend_tensor_get(ffn_normed, ffn_normed_host.data(), 0, sizeof(float) * ffn_normed_host.size());
            Ds4NextLayerRoutes next_routes;
            if (!read_ds4_probs_and_next_routes(probs_pair, w, il, n_tokens, probs_host.data(), next_routes)) {
                ggml_backend_tensor_get(router_probs, probs_host.data(), 0, sizeof(float) * probs_host.size());
            }
            if (telemetry) telemetry->route_read_us += ds4_elapsed_us(route_read_t0, Ds4TimingClock::now());
            ggml_gallocr_free(ffn_alloc);
            ggml_free(ffn_ctx);

            std::vector<float> bias_scratch;
            const auto route_select_t0 = Ds4TimingClock::now();
            const float * bias_host = ds4_selection_bias(w, il, bias_scratch);
            for (int ti = 0; ti < n_tokens; ++ti) {
                const float * probs = probs_host.data() + (size_t)ti * (size_t)w.n_expert;
                std::vector<int32_t> top((size_t)route_width, -1);
                ds4_select_routed_experts(w, il, probs, bias_host, route_width, top.data());
                float sum = 0.0f;
                for (int slot = 0; slot < route_width; ++slot) {
                    const int32_t expert = top[(size_t)slot];
                    selected_host[(size_t)ti * (size_t)route_width + (size_t)slot] = expert;
                    const float weight = expert >= 0 ? probs[expert] : 0.0f;
                    weights_host[(size_t)ti * (size_t)route_width + (size_t)slot] = weight;
                    sum += weight;
                }
                sum = std::max(sum, 6.103515625e-5f);
                for (int slot = 0; slot < route_width; ++slot) {
                    float & weight = weights_host[(size_t)ti * (size_t)route_width + (size_t)slot];
                    weight = weight / sum * w.expert_weight_scale;
                }
            }
            if (telemetry) telemetry->route_select_us += ds4_elapsed_us(route_select_t0, Ds4TimingClock::now());
            if (routing_stats) {
                for (int ti = 0; ti < n_tokens; ++ti) {
                    observe_active_routing(routing_stats, il,
                        selected_host.data() + (size_t)ti * (size_t)route_width,
                        weights_host.data() + (size_t)ti * (size_t)route_width,
                        route_width);
                }
            }

            MoeHybridConfig hybrid_cfg = make_ds4_moe_hybrid_config(w);
            hybrid_cfg.n_expert_used = route_width;
            MoeLayerDesc desc = make_ds4_moe_layer_desc(L, w.lora.get());
            auto & storage = moe_hybrid.layers[(size_t) il];
            MoeExpertCompute * expert_compute =
                expert_runtime ? expert_runtime->compute_ptr() : nullptr;
            const MoeExpertLayer * expert_layer =
                expert_runtime ? expert_runtime->layer_ptr((size_t)il) : nullptr;
            if (!eval_ds4_hybrid(
                    backend, cpu_backend, hybrid_cfg, desc, &moe_hybrid, storage, stream_engine,
                    il, n_embd, route_width,
                    ffn_normed_host.data(), selected_host.data(), weights_host.data(),
                    n_tokens, ffn_out_host, &hot_alloc, &cold_alloc,
                    expert_compute, expert_layer, telemetry,
                    nullptr, nullptr, &next_routes)) {
                if (hot_alloc) ggml_gallocr_free(hot_alloc);
                if (cold_alloc) ggml_gallocr_free(cold_alloc);
                return false;
            }
        }

        // ── HC post (FFN) ───────────────────────────────────────────
        const auto hc_post_ffn_t0 = Ds4TimingClock::now();
        if (hc_lw.ffn.loaded && n_tokens == 1) {
            std::vector<float> new_hc((size_t)hc_dim);
            cpu_hc_post(new_hc.data(), ffn_out_host.data(), hc_state.data(),
                        hc_ffn_result.post, hc_ffn_result.comb, n_embd, n_hc);
            memcpy(hc_state.data(), new_hc.data(), (size_t)hc_dim * sizeof(float));
        } else {
            for (int i = 0; i < n_embd * n_tokens; i++) {
                hc_state[(size_t)i] += ffn_out_host[(size_t)i];
            }
        }
        if (telemetry) telemetry->hc_post_ffn_us += ds4_elapsed_us(hc_post_ffn_t0, Ds4TimingClock::now());
    }

    if (hot_alloc) ggml_gallocr_free(hot_alloc);
    if (cold_alloc) ggml_gallocr_free(cold_alloc);

    if (!need_logits) {
        out_logits.clear();
        cache.cur_pos = kv_start + n_tokens;
        if (telemetry) {
            telemetry->total_us += ds4_elapsed_us(
                step_t0, Ds4TimingClock::now());
        }
        return true;
    }

    // ── Output HC pre → norm → logits ───────────────────────────────────
    const auto output_t0 = Ds4TimingClock::now();
    std::vector<float> final_embd((size_t)n_embd * (size_t)n_tokens);
    if (hc_output_weights.loaded && n_tokens == 1) {
        std::vector<float> flat((size_t)hc_dim);
        cpu_rms_norm(flat.data(), hc_state.data(), hc_dim, w.hc_eps);
        std::vector<float> pre(n_hc);
        cpu_matvec_f16(pre.data(), hc_output_weights.fn_data.data(), flat.data(), n_hc, hc_dim);
        float hc_weights[4];
        for (int i = 0; i < n_hc; i++) {
            const float z = pre[i] * hc_output_weights.scale_data[0] + hc_output_weights.base_data[i];
            hc_weights[i] = 1.0f / (1.0f + expf(-z)) + 1.0e-6f;
        }
        for (int d = 0; d < n_embd; d++) {
            float acc = 0.0f;
            for (int h = 0; h < n_hc; h++) {
                acc += hc_weights[h] * hc_state[(size_t)h * n_embd + d];
            }
            final_embd[d] = acc;
        }
    } else if (staggered_pre) {
        // No output_hc_* in V4.1: collapse with the last FFN's pre coefficients
        // (model.py Transformer.forward: layer.hc_pre(h, pre_mix)).
        ds4_hc_collapse(final_embd.data(), hc_state.data(), prev_pre, n_embd, n_hc);
    } else {
        memcpy(final_embd.data(), hc_state.data(), (size_t)n_embd * (size_t)n_tokens * sizeof(float));
    }

    const size_t out_lora_extra = lora_extra_graph_nodes_for(w.lora.get(), w.output);
    const size_t final_ctx_size = 16 * 1024 * 1024 + out_lora_extra * ggml_tensor_overhead() * 4;
    ggml_init_params params2{};
    params2.mem_size = final_ctx_size;
    params2.mem_buffer = nullptr;
    params2.no_alloc = true;
    ggml_context * ctx2 = ggml_init(params2);
    if (!ctx2) return false;

    ggml_tensor * final_inp = ggml_new_tensor_2d(ctx2, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(final_inp);
    ggml_tensor * normed_out = build_rms_norm(ctx2, final_inp, w.out_norm, w.rms_eps);
    ggml_tensor * logits = lora_mul_mat(ctx2, w.lora.get(), w.output, normed_out);
    ggml_cgraph * final_gf = ggml_new_graph_custom(
        ctx2, GGML_DEFAULT_GRAPH_SIZE + out_lora_extra, false);
    ggml_build_forward_expand(final_gf, logits);
    ggml_gallocr_t final_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(final_alloc, final_gf)) {
        ggml_gallocr_free(final_alloc);
        ggml_free(ctx2);
        return false;
    }
    ggml_backend_tensor_set(final_inp, final_embd.data(), 0, sizeof(float) * final_embd.size());
    bool final_ok = ggml_backend_graph_compute(backend, final_gf) == GGML_STATUS_SUCCESS;
    if (final_ok) {
        out_logits.resize((size_t)w.n_vocab);
        const size_t logits_offset = (size_t)(n_tokens - 1) * (size_t)w.n_vocab * sizeof(float);
        ggml_backend_tensor_get(logits, out_logits.data(), logits_offset,
                                sizeof(float) * (size_t)w.n_vocab);
    }
    ggml_gallocr_free(final_alloc);
    ggml_free(ctx2);
    if (!final_ok) return false;
    if (telemetry) {
        telemetry->output_us += ds4_elapsed_us(output_t0, Ds4TimingClock::now());
        telemetry->total_us += ds4_elapsed_us(step_t0, Ds4TimingClock::now());
    }

    cache.cur_pos = kv_start + n_tokens;
    return true;
}

// ─── Full forward step ──────────────────────────────────────────────────

bool deepseek4_step(
        ggml_backend_t backend,
        int device,
        const DeepSeek4Weights & w,
        DeepSeek4Cache & cache,
        const float * embed,
        int n_tokens,
        int kv_start,
        std::vector<float> & out_logits,
        MoeHybridStorage * moe_hybrid,
        const int32_t * token_ids,
        MoeHybridStreamEngine * stream_engine,
        DeepSeek4StepTelemetry * telemetry,
        MoeHybridRoutingStats * routing_stats,
        Ds4VerifyHooks * verify_hooks,
        MoeExpertComputeRuntime * expert_runtime,
        bool need_logits,
        DeepSeek4ResidualDump * residual_dump) {
    if (cache.cluster_rt && moe_hybrid != nullptr) {
        // Cluster rank: the legacy CPU-HC hybrid step has no all-reduce
        // insertion point. Route through the per-layer forward, which reduces
        // the routed partial inside eval_ds4_layer_range_hybrid_ffn.
        std::vector<float> hc_state;
        (void) stream_engine; (void) need_logits;
        return deepseek4_step_layer_range(
            backend, device, w, cache, hc_state, embed, n_tokens, kv_start,
            0, w.n_layer, &out_logits, token_ids, telemetry,
            /*allow_decode_graph_reuse=*/verify_hooks == nullptr, verify_hooks,
            moe_hybrid, expert_runtime, routing_stats, {}, residual_dump);
    }
    if (w.moe_hybrid && moe_hybrid != nullptr) {
        if (!deepseek4_cuda_hc_set_device(device)) {
            std::fprintf(stderr,
                         "[deepseek4] failed to select HC device %d for hybrid step\n",
                         device);
            return false;
        }
        return deepseek4_step_hybrid(backend, w, cache, *moe_hybrid,
                                     embed, n_tokens, kv_start, out_logits,
                                     token_ids, stream_engine, telemetry, routing_stats,
                                     expert_runtime, need_logits, residual_dump);
    }

    if (!need_logits) out_logits.clear();
    std::vector<float> hc_state;
    return deepseek4_step_layer_range(
        backend, device, w, cache, hc_state, embed, n_tokens, kv_start,
        0, w.n_layer, need_logits ? &out_logits : nullptr,
        token_ids, telemetry,
        /*allow_decode_graph_reuse=*/verify_hooks == nullptr, verify_hooks,
        /*moe_hybrid=*/nullptr, expert_runtime, routing_stats, {}, residual_dump);
}

// ─── Fused single-graph decode (n_tokens == 1) ──────────────────────────
// Chains all layers (HC pre → attention → HC post → HC pre → FFN → HC post)
// plus the output HC merge and lm_head into ONE cached ggml graph, so a
// decode step is a single ggml_backend_graph_compute with one logits
// readback instead of ~90 per-layer graph launches with host round-trips.
// HC Sinkhorn mixing runs in the fused GGML_OP_DS4_HC op (one kernel per
// sublayer instead of ~170 tiny ops for 20 Sinkhorn iterations).
//
// Compressed-KV reads are padded to a fixed stride with an additive
// score mask, and each structural variant (flush pattern) lives in its own
// slot with a private metadata arena. Tensor addresses therefore stay stable
// while a variant recurs, which is what the ggml-cuda/HIP graph cache keys
// on, enabling graph replay for the bulk of decode steps.

static bool ds4_fused_decode_enabled(const DeepSeek4Weights & w) {
    // The supported control is --ds4-fused-decode, propagated through the
    // loaded weights. Keep the old environment spelling as a compatibility
    // fallback for existing launch scripts.
    static const bool legacy_env_enabled =
        ds4_env_flag("LUCE_DS4_FUSED_DECODE");
    return w.fused_decode || legacy_env_enabled;
}

struct DeepSeek4FusedDecodeGraph {
    struct AuthoritativeRouteOutput {
        int layer = -1;
        int lane_start = 0;
        int n_tokens = 0;
        int width = 0;
        ggml_tensor * selected = nullptr;
        ggml_tensor * weights = nullptr;
    };
    std::vector<int64_t> shape_key;
    uint64_t last_use = 0;
    StepGraph sg;
    ggml_tensor * inp_embed = nullptr;
    ggml_tensor * i32_bundle = nullptr;
    ggml_tensor * i64_bundle = nullptr;
    ggml_tensor * mask_bundle = nullptr;   // additive score mask (0 / -1e30), may be null
    ggml_tensor * identity_rows = nullptr; // I32 0..top_k-1 (LUCE_DS4_EXPLICIT_SPLIT)
    ggml_tensor * mask_bundle_f16 = nullptr; // LUCE_DS4_MASK_F16_ONCE
    std::vector<ggml_tensor *> hash_ids;
    std::vector<MoeHybridGraphInputs> hybrid_inputs;
    // Posts of each layer's predicted next-layer routes (streamed mailbox).
    std::vector<ggml_tensor *> stream_predict_posts;
    std::vector<AuthoritativeRouteOutput> authoritative_routes;
    ggml_tensor * logits = nullptr;
    ggml_backend_sched_t sched = nullptr;
    // The scheduler owns large pinned cross-backend staging buffers. Retain it
    // across gathered-paged shape rebuilds when its backend set and capacity
    // still match.
    size_t sched_capacity = 0;
    std::array<ggml_backend_t, 3> sched_backends{};
    // Tiny per-slot buffers holding static MoE LUT tensors (~120 KiB/GPU) when
    // the scheduler uses a cache-wide shared scratch buffer across slots.
    ggml_backend_buffer_t lut_main_buf = nullptr;
    ggml_backend_buffer_t lut_peer_buf = nullptr;

    bool sched_reusable(const std::array<ggml_backend_t, 3> & backends,
                        size_t capacity) const {
        return sched && sched_capacity >= capacity && sched_backends == backends;
    }

    void reset_nodes() {
        inp_embed = nullptr;
        i32_bundle = nullptr;
        i64_bundle = nullptr;
        mask_bundle = nullptr;
        identity_rows = nullptr;
        mask_bundle_f16 = nullptr;
        logits = nullptr;
        hash_ids.clear();
        hybrid_inputs.clear();
        authoritative_routes.clear();
        stream_predict_posts.clear();
        shape_key.clear();
        last_use = 0;
    }

    bool built() const {
        return sg.ctx && sg.gf && logits;
    }

    void invalidate_native_graphs(ggml_backend_t main_backend,
                                  ggml_backend_t peer_backend = nullptr) const {
        if (sg.meta_arena.empty()) {
            return;
        }
        auto invalidate = [&](ggml_backend_t candidate) {
            if (candidate && ggml_backend_is_cuda(candidate)) {
                ggml_backend_cuda_graph_invalidate_range(
                    candidate, sg.meta_arena.data(), sg.meta_arena.size());
            }
        };
        invalidate(main_backend);
        if (peer_backend != main_backend) {
            invalidate(peer_backend);
        }
    }

    // Retain shape-independent resources, but first retire native graph
    // executables whose keys point into this metadata arena. The allocator and
    // scheduler remain alive; the builder resets their per-graph state.
    void release_for_rebuild(ggml_backend_t main_backend,
                             ggml_backend_t peer_backend = nullptr) {
        invalidate_native_graphs(main_backend, peer_backend);
        // Clear scheduler registrations while their tensor metadata is still
        // valid. The builder may reset again after deciding to reuse it; that
        // second reset is a no-op but keeps the builder self-contained.
        if (sched) {
            ggml_backend_sched_reset(sched);
        }
        if (lut_main_buf) { ggml_backend_buffer_free(lut_main_buf); lut_main_buf = nullptr; }
        if (lut_peer_buf) { ggml_backend_buffer_free(lut_peer_buf); lut_peer_buf = nullptr; }
        step_graph_free(sg);
        reset_nodes();
    }

    void destroy(ggml_backend_t main_backend,
                 ggml_backend_t peer_backend = nullptr) {
        // Native graph executables outlive ggml graph metadata in the backend
        // cache. Retire them before either the scheduler or metadata arena is
        // released, otherwise a rebuilt slot can inherit the same pointer key.
        invalidate_native_graphs(main_backend, peer_backend);
        if (sched) {
            ggml_backend_sched_free(sched);
            sched = nullptr;
        }
        if (lut_main_buf) { ggml_backend_buffer_free(lut_main_buf); lut_main_buf = nullptr; }
        if (lut_peer_buf) { ggml_backend_buffer_free(lut_peer_buf); lut_peer_buf = nullptr; }
        sched_capacity = 0;
        sched_backends = {};
        step_graph_destroy(sg);
        reset_nodes();
    }
};

struct DeepSeek4FusedDecodeCache {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    bool disabled = false;
    uint64_t counter = 0;
    std::array<DeepSeek4FusedDecodeGraph, 4> slots;

    // Persistent F16 mirrors of the (quantized) HC fn projection weights so
    // the fused graph matches the numerics of the reference HC paths, which
    // always dequantize fn to F16 before the mix matvec.
    ggml_context * fn_ctx = nullptr;
    ggml_backend_buffer_t fn_buf = nullptr;
    std::vector<ggml_tensor *> fn_attn_f16;
    std::vector<ggml_tensor *> fn_ffn_f16;
    ggml_tensor * fn_out_f16 = nullptr;

    void evict_graphs() {
        for (auto & slot : slots) {
            slot.destroy(backend);
        }
        counter = 0;
    }

    void destroy() {
        evict_graphs();
        if (fn_buf) { ggml_backend_buffer_free(fn_buf); fn_buf = nullptr; }
        if (fn_ctx) { ggml_free(fn_ctx); fn_ctx = nullptr; }
        fn_attn_f16.clear();
        fn_ffn_f16.clear();
        fn_out_f16 = nullptr;
        owner_ctx = nullptr;
        backend = nullptr;
        disabled = false;
        counter = 0;
    }
};

// Fused verification graphs retain allocators, schedulers, peer events, and
// model tensor pointers.  Keep them under DeepSeek4Cache ownership so park,
// reload, and shutdown destroy them before either GPU backend is released.
// Reads a verify step's Engram rows on a worker thread while the GPU already
// runs the graph. The keys reach the device through a pinned buffer whose
// upload waits on the stream for a word the worker raises once the rows are
// decoded, so the host never blocks on the table reads (preads that mostly
// miss the page cache, on the rank that holds the tables, while every other
// rank waits for its broadcast). The first consumer is the
// Engram broadcast after layer 0's attention, which hides the read. A split
// verify on one box queues the upload from an in-graph node right ahead of
// layer 1's Engram (upload_node), so the read also overlaps the input fill,
// the launch and layer 0.
class Ds4EngramAsync {
public:
    static constexpr int kMaxLayers = 8;
    struct LayerHandle {
        Ds4EngramAsync * self = nullptr;
        int layer = 0;
    };

    Ds4EngramAsync() {
        for (int l = 0; l < kMaxLayers; ++l) {
            layer_handles_[l] = {this, l};
        }
    }
    Ds4EngramAsync(const Ds4EngramAsync &) = delete;
    Ds4EngramAsync & operator=(const Ds4EngramAsync &) = delete;
    ~Ds4EngramAsync() { stop(); }

    void * layer_handle(int layer) {
        return (layer >= 0 && layer < kMaxLayers) ? static_cast<void *>(&layer_handles_[layer]) : nullptr;
    }

    // Starts the read of `count` tokens at `first_pos` into the pinned keys
    // (`floats` floats). False: the async path is unavailable, read in line.
    bool start(ggml_backend_t backend, const DeepSeek4Weights & w, DeepSeek4EngramTokens & ctx,
               const int32_t * tokens, int first_pos, int count, size_t floats) {
        return launch_job(backend, w, floats, [&](int /*n_layers*/) {
            job_paged_ = false;
            job_ctx_ = &ctx;
            job_tokens_.assign(tokens, tokens + count);
            job_first_ = first_pos;
            job_count_ = count;
        });
    }

    // Paged multi-slot async Engram read: reads all active lanes' Engram keys
    // into the pinned buffer while the host packs graph inputs and Layer 0 runs.
    bool start_paged(ggml_backend_t backend, const DeepSeek4Weights & w,
                     std::vector<DeepSeek4EngramTokens> & slot_ctxs,
                     const int32_t * slots, const int64_t * positions,
                     const int32_t * token_ids, uint32_t lanes, size_t floats) {
        return launch_job(backend, w, floats, [&](int /*n_layers*/) {
            job_paged_ = true;
            job_slot_ctxs_ = &slot_ctxs;
            job_paged_slots_.assign(slots, slots + lanes);
            job_paged_positions_.assign(positions, positions + lanes);
            if (token_ids) job_tokens_.assign(token_ids, token_ids + lanes);
            else job_tokens_.clear();
            job_count_ = (int) lanes;
        });
    }

    // Queues the keys upload on `backend`'s stream behind the worker's word.
    bool enqueue(ggml_backend_t backend, ggml_tensor * keys) {
        if (!keys || !keys->buffer || ggml_nbytes(keys) < job_floats_ * sizeof(float)) return false;
        if (!flag_.enqueue_wait(ggml_backend_cuda_get_stream(backend), seq_)) return false;
        ggml_backend_tensor_set_async(backend, keys, job_dst_, 0, job_floats_ * sizeof(float));
        return true;
    }

    // The same upload into a raw device pointer on `stream` (the Engram
    // broadcast's buffer, queued from its graph callback).
    bool enqueue_raw(void * stream, void * dst, size_t bytes) {
        if (!stream || !dst || bytes > job_floats_ * sizeof(float)) return false;
        return flag_.enqueue_wait(stream, seq_) &&
               HostStreamFlag::copy_to_device(stream, dst, job_dst_, bytes);
    }

    // Per-Engram-layer upload: waits only for layer `l`'s SSD rows so Layer 1
    // never blocks waiting for later Engram layers (e.g. Layer 14).
    bool enqueue_raw_layer(int l, void * stream, void * dst, size_t bytes) {
        if (!stream || !dst || l < 0 || l >= kMaxLayers || l >= job_n_layers_) return false;
        if (bytes > job_layer_floats_ * sizeof(float)) return false;
        return layer_flags_[l].enqueue_wait(stream, seq_) &&
               HostStreamFlag::copy_to_device(
                   stream, dst, job_dst_ + (size_t) l * job_layer_floats_, bytes);
    }

    // The in-graph upload: a ggml_cluster_allreduce_inplace callback over the
    // keys input (or each per-layer slice). Armed for a launch, it queues that
    // launch's upload where the node sits in the stream; unarmed, host keys stay.
    void arm_upload(int n_layers = 0) {
        upload_failed_ = false;
        if (n_layers > 0 && n_layers <= kMaxLayers) {
            upload_armed_ = false;
            armed_layers_ = n_layers;
            for (int l = 0; l < kMaxLayers; ++l) layer_armed_[l] = (l < n_layers);
        } else {
            upload_armed_ = true;
            armed_layers_ = 0;
            for (int l = 0; l < kMaxLayers; ++l) layer_armed_[l] = false;
        }
    }
    static void upload_node(void * user, void * data, size_t n, void * stream) {
        Ds4EngramAsync * self = static_cast<Ds4EngramAsync *>(user);
        if (!self->upload_armed_) return;
        self->upload_armed_ = false;
        if (!self->enqueue_raw(stream, data, n * sizeof(float))) self->upload_failed_ = true;
    }
    static void upload_layer_node(void * user, void * data, size_t n, void * stream) {
        LayerHandle * h = static_cast<LayerHandle *>(user);
        Ds4EngramAsync * self = h ? h->self : nullptr;
        const int l = h ? h->layer : -1;
        if (!self || l < 0 || l >= kMaxLayers || !self->layer_armed_[l]) return;
        self->layer_armed_[l] = false;
        if (!self->enqueue_raw_layer(l, stream, data, n * sizeof(float))) self->upload_failed_ = true;
    }
    // True when any armed upload failed or never ran (the step's keys are
    // then invalid); disarms.
    bool take_upload_failure() {
        bool missed = upload_armed_;
        for (int l = 0; l < armed_layers_; ++l) {
            missed = missed || layer_armed_[l];
            layer_armed_[l] = false;
        }
        const bool failed = missed || upload_failed_;
        upload_armed_ = false;
        armed_layers_ = 0;
        upload_failed_ = false;
        return failed;
    }

    // Waits for the worker. False when the table read failed (the words were
    // raised anyway so the stream never hangs, but the step is invalid).
    bool finish(uint64_t * read_us) {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return done_; });
        if (read_us) *read_us += read_us_;
        if (!ok_) std::fprintf(stderr, "[ds4-fused-verify] async engram read: %s\n", err_.c_str());
        return ok_;
    }

private:
    template <typename FillFn>
    bool launch_job(ggml_backend_t backend, const DeepSeek4Weights & w, size_t floats, FillFn && fill) {
        if (!ggml_backend_is_cuda(backend) || !ggml_backend_cuda_get_stream(backend)) return false;
        if (!flag_.ready() && !flag_.init()) return false;
        const int n_layers = w.engram_runtime ? w.engram_runtime->n_layers() : 0;
        for (int l = 0; l < n_layers && l < kMaxLayers; ++l) {
            if (!layer_flags_[l].ready() && !layer_flags_[l].init()) return false;
        }
        if (!keys_.reserve(backend, floats * sizeof(float))) return false;
        keys_.reset();
        float * dst = static_cast<float *>(keys_.take(floats * sizeof(float)));
        if (!dst) return false;
        if (!thread_.joinable()) thread_ = std::thread([this] { run(); });
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_w_ = &w;
            fill(n_layers);
            job_dst_ = dst;
            job_floats_ = floats;
            job_n_layers_ = n_layers;
            job_layer_floats_ = n_layers > 0 ? (floats / (size_t) n_layers) : 0;
            ++seq_;
            pending_ = true;
            done_ = false;
        }
        cv_.notify_all();
        return true;
    }

    void run() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            cv_.wait(lock, [this] { return pending_ || stopping_; });
            if (stopping_) return;
            pending_ = false;
            const uint32_t seq = seq_;
            const int n_layers = job_n_layers_;
            lock.unlock();
            const auto t0 = std::chrono::steady_clock::now();
            std::string err;
            const DeepSeek4EngramRuntime * engram = job_w_->engram_runtime.get();
            struct ReadyCtx {
                Ds4EngramAsync * self;
                uint32_t seq;
                uint32_t signaled_mask;
            } rctx{this, seq, 0u};
            auto on_layer_ready = [](void * u, int l) {
                auto * rc = static_cast<ReadyCtx *>(u);
                if (l >= 0 && l < kMaxLayers) {
                    rc->self->layer_flags_[l].signal(rc->seq);
                    rc->signaled_mask |= (1u << l);
                }
            };
            bool ok = false;
            if (!engram) {
                err = "no Engram runtime";
            } else if (!job_paged_) {
                ok = engram->prepare(*job_ctx_, job_tokens_.data(), job_first_,
                                     (size_t) job_count_, job_dst_, &err,
                                     on_layer_ready, &rctx);
            } else {
                ok = engram->prepare_paged(
                    *job_slot_ctxs_, job_paged_slots_.data(), job_paged_positions_.data(),
                    job_tokens_.empty() ? nullptr : job_tokens_.data(),
                    (size_t) job_count_, job_dst_, &err,
                    on_layer_ready, &rctx);
            }
            const uint64_t us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
            for (int l = 0; l < n_layers && l < kMaxLayers; ++l) {
                if ((rctx.signaled_mask & (1u << l)) == 0u) {
                    layer_flags_[l].signal(seq);
                }
            }
            flag_.signal(seq);
            lock.lock();
            ok_ = ok;
            err_ = engram ? err : std::string("no Engram runtime");
            read_us_ = us;
            done_ = true;
            cv_.notify_all();
        }
    }

    void stop() {
        if (!thread_.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

    HostStreamFlag flag_;
    HostStreamFlag layer_flags_[kMaxLayers];
    LayerHandle layer_handles_[kMaxLayers];
    PinnedStage keys_;
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool pending_ = false;
    bool done_ = true;
    bool stopping_ = false;
    bool ok_ = true;
    bool upload_armed_ = false;
    bool layer_armed_[kMaxLayers] = {};
    int armed_layers_ = 0;
    bool upload_failed_ = false;
    std::string err_;
    uint64_t read_us_ = 0;
    uint32_t seq_ = 0;
    const DeepSeek4Weights * job_w_ = nullptr;
    DeepSeek4EngramTokens * job_ctx_ = nullptr;
    std::vector<DeepSeek4EngramTokens> * job_slot_ctxs_ = nullptr;
    bool job_paged_ = false;
    std::vector<int32_t> job_paged_slots_;
    std::vector<int64_t> job_paged_positions_;
    std::vector<float> job_lane_scratch_;
    std::vector<int32_t> job_tokens_;
    int job_first_ = 0;
    int job_count_ = 0;
    int job_n_layers_ = 0;
    float * job_dst_ = nullptr;
    size_t job_floats_ = 0;
    size_t job_layer_floats_ = 0;
};

struct Ds4FusedVerifyCache {
    // Resident verifier/paged shapes: covers concurrent C=1..4 paged parity
    // bitmasks (up to 2^4 = 16 per concurrency) plus adaptive speculative widths
    // so warm HIP graphs stay resident without eviction thrashing.
    static constexpr size_t kSlotCount = 64;

    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_t peer_backend = nullptr;
    bool disabled = false;
    uint64_t counter = 0;
    std::array<DeepSeek4FusedDecodeGraph, kSlotCount> slots;

    struct Extra {
        struct PagedLane {
            ggml_tensor * pos = nullptr;
            ggml_tensor * neg_pos = nullptr;
            ggml_tensor * raw_gather = nullptr;
            ggml_tensor * comp_gather = nullptr;
            ggml_tensor * index_gather = nullptr;
            ggml_tensor * raw_write = nullptr;
            ggml_tensor * comp_write = nullptr;
            ggml_tensor * comp_read = nullptr;
            ggml_tensor * ape = nullptr;
            ggml_tensor * state_row = nullptr;
            ggml_tensor * comp_pos = nullptr;
            // Element offsets into the shared per-dtype upload bundles.
            int64_t i32_base = -1;      // pos, neg_pos, comp_read, ape, comp_pos
            int64_t i64_base = -1;      // raw_write, comp_write, state_row
            int64_t raw_off = -1;
            int64_t raw_n = 0;
            int64_t comp_off = -1;
            int64_t comp_n = 0;
            int64_t index_off = -1;
            int64_t index_n = 0;
            int64_t mask_off = -1;
            int64_t mask_n = 0;
        };
        ggml_tensor * pos_q = nullptr;    // i32 [q]
        ggml_tensor * neg_q = nullptr;    // i32 [q]
        ggml_tensor * engram_keys = nullptr; // f32 [cols*key_len, q, n_engram_layers]
        bool engram_upload = false;          // the keys arrive through Ds4EngramAsync upload nodes
        int engram_upload_layers = 0;        // >0: per-layer upload_layer_node, 0: legacy single upload_node
        ggml_tensor * rawrows = nullptr;  // i64 [1,q]
        ggml_tensor * flat_rawrows = nullptr; // i64 [q], slot * DS4_PAGE_TOKENS + ring_row
        ggml_tensor * saved_rawrows = nullptr; // i32 [q], gather before ring writes
        ggml_tensor * pos_rows = nullptr;      // i64 [q], kv_start + i: a ratio-1 lane batch's rows
        // Per distinct compress ratio: each token's APE row (i32 [q]) and
        // compressor state row (i64 [1,q]).
        struct RatioRows {
            int ratio = 0;
            ggml_tensor * ape = nullptr;
            ggml_tensor * state = nullptr;
        };
        std::vector<RatioRows> ratio_rows;
        const RatioRows * rows_for(int ratio) const {
            for (const RatioRows & rows : ratio_rows) {
                if (rows.ratio == ratio) return &rows;
            }
            return nullptr;
        }
        ggml_tensor * capture = nullptr;  // f32 [n_embd*ncap,q], token-major
        std::vector<ggml_tensor *> residual_dump_layers;  // [n_layer], each f32 [n_embd,q] when dumping
        ggml_tensor * argmax = nullptr;   // i32 [q], optional greedy output
        bool vocab_split = false;         // built with the cluster vocabulary split head
        DeepSeek4SpecBoundaryCheckpoint boundary_checkpoint;
        // Tokenwise verify: the compressor window row each token wrote, per
        // window-state layer (window_layers), [row, layer-major token] for
        // kv and score, read back as Ds4VerifyWindowRows.
        std::vector<int> window_layers;
        std::vector<ggml_tensor *> window_kv_rows;      // layer-major, one per token
        std::vector<ggml_tensor *> window_score_rows;
        // Reused host staging for the context-sized additive attention mask.
        // Keeping it per slot removes allocation churn in both full and
        // sparse-range mask update modes.
        std::vector<float> mask_values;
        std::vector<int32_t> bundle_i32;
        std::vector<int64_t> bundle_i64;
        std::vector<int32_t> bundle_gather;
        std::vector<PagedLane> paged;     // [layer*q], paged mode only
        struct PagedSlotGroup {
            int start = 0;
            int len = 0;
            int slot = -1;
        };
        struct PagedBatchLayer {
            bool active = false;
            bool is_kv_src = false;
            int ratio = 0;
            struct Group {
                int start = 0;
                int len = 0;
                int slot = -1;
                int64_t comp_base_n = 0;
                int64_t comp_n = 0;
                int n_emit = 0;
                int64_t comp_gather_off = -1;
                int64_t mask_off = -1;
                int64_t n_attn = 0;
            };
            std::vector<Group> groups;
            int64_t comp2_pos_off = -1;
            int64_t comp2_meta_off = -1;
            int64_t mla_meta_off = -1;
            std::vector<int32_t> mla_meta;
        };
        std::vector<PagedBatchLayer> paged_batch_layers; // [n_layer], paged mode only
        int64_t raw_group_meta_off = -1;
        std::vector<int32_t> raw_group_meta;
        ggml_tensor * paged_i32 = nullptr;
        ggml_tensor * paged_i64 = nullptr;
        ggml_tensor * paged_gather = nullptr;
        int64_t paged_i32_n = 0;
        int64_t paged_i64_n = 0;
        int64_t paged_gather_n = 0;
        int q = 0;
        // Per layer: the fewest padded compressed rows a lane of the slot's shape spans (ds4_try_fused_verify_step).
        std::vector<int> min_padded;

        void reset() { *this = Extra{}; }
    };
    std::array<Extra, kSlotCount> extra;
    // Pinned staging for a step's uploads and readbacks, and the Engram
    // reader (both shared by the slots: one step runs at a time).
    PinnedStage stage;
    std::unique_ptr<Ds4EngramAsync> engram_async;
    // Shared GPU scratch buffers reused across all cached paged hybrid slots
    // (one graph executes at a time; each slot keeps permanent offsets inside
    // these buffers so all 64 slots stay HIP-graph-replayable in ~1x VRAM).
    ggml_backend_buffer_t shared_main_buf = nullptr;
    ggml_backend_buffer_t shared_peer_buf = nullptr;
    size_t shared_main_bytes = 0;
    size_t shared_peer_bytes = 0;

    void destroy() {
        for (auto & slot : slots) slot.destroy(backend, peer_backend);
        for (auto & value : extra) value.reset();
        if (shared_main_buf) { ggml_backend_buffer_free(shared_main_buf); shared_main_buf = nullptr; }
        if (shared_peer_buf) { ggml_backend_buffer_free(shared_peer_buf); shared_peer_buf = nullptr; }
        shared_main_bytes = 0;
        shared_peer_bytes = 0;
        stage.release();
        owner_ctx = nullptr;
        backend = nullptr;
        peer_backend = nullptr;
        disabled = false;
        counter = 0;
    }
};

struct DeepSeek4LayerRangeCache {
    ~DeepSeek4LayerRangeCache() { reset(); }

    const DeepSeek4Weights * owner_weights = nullptr;
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int device = -1;
    int layer_begin = -1;
    int layer_end = -1;
    bool owns_output = false;
    std::vector<HcLayerWeightsCpu> hc_layer_weights;
    HcWeightsCpu hc_output_weights;
    std::vector<HashRoutingTableCpu> hash_routing_tables;
    std::vector<DeepSeek4CachedLayerAlloc> cached_attn_allocs;
    // Heterogeneous sparse prefill executes layers serially.  Its large
    // attention graphs therefore share one scratch arena instead of retaining
    // n_layer copies (a 2K-token graph is roughly 550 MiB on the R9700).
    DeepSeek4CachedLayerAlloc shared_prefill_attn_alloc;
    std::vector<DeepSeek4CachedDecodeHcPreGraph> cached_decode_attn_hc_pre_graphs;
    std::vector<DeepSeek4CachedDecodeHcPreGraph> cached_decode_ffn_hc_pre_graphs;
    DeepSeek4CachedDecodeHcPostGraph cached_decode_hc_post_graph;
    DeepSeek4PrefillHcPreGraph prefill_hc_pre_graph;
    DeepSeek4PrefillHcPostGraph prefill_hc_post_graph;
    DeepSeek4PrefillHcPostGraph prefill_moe_hc_post_graph;
    // Second set for odd bands of a pipelined layer-major pass.
    DeepSeek4PrefillHcPreGraph prefill_hc_pre_graph_alt;
    DeepSeek4PrefillHcPostGraph prefill_hc_post_graph_alt;
    DeepSeek4PrefillHcPostGraph prefill_moe_hc_post_graph_alt;
    std::vector<std::vector<DeepSeek4CachedDecodeAttnGraph>> cached_decode_attn_graphs;
    // Byte accounting for cached_decode_attn_graphs (ds4_decode_attn_cache_trim):
    // resident device bytes, the budget fixed when the first graph was cached,
    // and the LRU tick.
    size_t decode_attn_cache_bytes = 0;
    size_t decode_attn_cache_budget = 0;
    size_t decode_attn_cache_max_entry = 0;
    uint64_t decode_attn_cache_tick = 0;
    std::vector<DeepSeek4CachedDecodeFfnGraph> cached_decode_ffn_graphs;
    DeepSeek4CachedDecodeOutputGraph cached_decode_output_graph;
    DeepSeek4CachedLayerAlloc cached_dynamic_output_alloc;
    DeepSeek4FusedDecodeCache fused_decode_graph_cache;
    Ds4FusedVerifyCache fused_verify_graph_cache;
    Ds4FusedVerifyCache fused_capture_graph_cache;
    Ds4DecodeSharedInputs decode_shared_inputs;
    DeepSeek4LayerRangeScratch scratch;
    DeepSeek4EngramApplyRunner engram_apply;
    Ds4IndexSelectionStore index_selection;
    uint64_t index_selection_generation = 0;

    bool matches(const DeepSeek4Weights & w,
                 ggml_backend_t candidate_backend,
                 int candidate_device,
                 int candidate_begin,
                 int candidate_end,
                 bool candidate_owns_output) const {
        return owner_weights == &w &&
               owner_ctx == w.ctx &&
               backend == candidate_backend &&
               device == candidate_device &&
               layer_begin == candidate_begin &&
               layer_end == candidate_end &&
               owns_output == candidate_owns_output;
    }

    // A decoded response leaves q=1 graphs and tail-chunk prefill arenas in
    // VRAM. Before the first large chunk of the next request, release those
    // reproducible shape-specific allocations so the new HC/attention graphs
    // do not have to coexist with them at peak memory.
    void prepare_for_new_prefill() {
        shared_prefill_attn_alloc.free();
        prefill_hc_pre_graph.free();
        prefill_hc_post_graph.free();
        prefill_moe_hc_post_graph.free();
        prefill_hc_pre_graph_alt.free();
        prefill_hc_post_graph_alt.free();
        prefill_moe_hc_post_graph_alt.free();
        for (auto & graph : cached_decode_attn_hc_pre_graphs) {
            graph.free();
        }
        for (auto & graph : cached_decode_ffn_hc_pre_graphs) {
            graph.free();
        }
        cached_decode_hc_post_graph.free();
        for (auto & per_layer : cached_decode_attn_graphs) {
            for (auto & graph : per_layer) graph.free();
        }
        decode_attn_cache_bytes = 0;
        for (auto & graph : cached_decode_ffn_graphs) graph.free();
        cached_decode_output_graph.free();
        cached_dynamic_output_alloc.free();
        fused_decode_graph_cache.evict_graphs();
        fused_verify_graph_cache.destroy();
        fused_capture_graph_cache.destroy();
        decode_shared_inputs.free();
    }

    // A completed layer-major prefill (heterogeneous or standard) no longer
    // needs any batch-width graph arenas. Retire them before decode or
    // speculative verification builds its graphs; weights, HC mirrors, KV,
    // and captured features are owned by other objects and remain resident.
    void release_prefill_scratch() {
        for (auto & alloc : cached_attn_allocs) {
            alloc.free();
        }
        shared_prefill_attn_alloc.free();
        prefill_hc_pre_graph.free();
        prefill_hc_post_graph.free();
        prefill_moe_hc_post_graph.free();
        prefill_hc_pre_graph_alt.free();
        prefill_hc_post_graph_alt.free();
        prefill_moe_hc_post_graph_alt.free();
        scratch.clear();
    }

    // The index selection store is sized with the cache (create_deepseek4_cache)
    // and survives a re-initialization for another layer range.
    void reset(bool keep_index_selection = false) {
        for (auto & alloc : cached_attn_allocs) {
            alloc.free();
        }
        cached_attn_allocs.clear();
        shared_prefill_attn_alloc.free();
        for (auto & graph : cached_decode_attn_hc_pre_graphs) {
            graph.free();
        }
        cached_decode_attn_hc_pre_graphs.clear();
        for (auto & graph : cached_decode_ffn_hc_pre_graphs) {
            graph.free();
        }
        cached_decode_ffn_hc_pre_graphs.clear();
        cached_decode_hc_post_graph.free();
        prefill_hc_pre_graph.free();
        prefill_hc_post_graph.free();
        prefill_moe_hc_post_graph.free();
        prefill_hc_pre_graph_alt.free();
        prefill_hc_post_graph_alt.free();
        prefill_moe_hc_post_graph_alt.free();
        for (auto & per_layer : cached_decode_attn_graphs) {
            for (auto & graph : per_layer) {
                graph.free();
            }
        }
        cached_decode_attn_graphs.clear();
        decode_attn_cache_bytes = 0;
        decode_attn_cache_budget = 0;
        decode_attn_cache_max_entry = 0;
        for (auto & graph : cached_decode_ffn_graphs) {
            graph.free();
        }
        cached_decode_ffn_graphs.clear();
        cached_decode_output_graph.free();
        cached_dynamic_output_alloc.free();
        fused_decode_graph_cache.destroy();
        fused_verify_graph_cache.destroy();
        fused_capture_graph_cache.destroy();
        decode_shared_inputs.free();
        reset_hc_layer_weights_cpu(hc_layer_weights);
        reset_hc_weights_cpu(hc_output_weights);
        hash_routing_tables.clear();
        hash_routing_tables.shrink_to_fit();
        scratch.clear();
        engram_apply.release();
        if (!keep_index_selection) index_selection.free();
        owner_weights = nullptr;
        owner_ctx = nullptr;
        backend = nullptr;
        device = -1;
        layer_begin = -1;
        layer_end = -1;
        owns_output = false;
    }
};

// The cached decode attention graphs are keyed by (layer, shape) and the shape
// advances with every compressor stride, so a token-wise exact prefill or a
// long decode walks through shapes that do not recur until the next request.
// Twenty of them per layer (43 layers, 4-16 MiB each) exceed what the target
// GPU has left next to the hot experts and the drafter in the heterogeneous
// layout, and the out-of-memory retry in the attention path then discards
// every warm graph on the device. Bound the cache by bytes instead: a quarter
// of the target GPU's free memory when the first graph is cached
// (LUCE_DS4_DECODE_ATTN_CACHE_MB overrides), evicting the least recently
// used shape across all layers. A quarter, not half: the captured graph
// executables, the verify slots and the prefill scratch share that headroom,
// and half of it still left a 9.5k-token exact prefill at 370 MiB free.
static size_t ds4_decode_attn_cache_budget(DeepSeek4LayerRangeCache & rc) {
    if (rc.decode_attn_cache_budget != 0) {
        return rc.decode_attn_cache_budget;
    }
    static const long override_mb = [] {
        const char * raw = std::getenv("LUCE_DS4_DECODE_ATTN_CACHE_MB");
        return raw && *raw ? std::strtol(raw, nullptr, 10) : 0L;
    }();
    if (override_mb > 0) {
        // An explicit override is taken as given; the floor below only
        // protects the automatic budget.
        rc.decode_attn_cache_budget = (size_t) override_mb * 1024 * 1024;
    } else {
        size_t budget = 0;
        if (rc.device >= 0 && rc.backend && ggml_backend_is_cuda(rc.backend)) {
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            ggml_backend_cuda_get_device_memory(rc.device, &free_bytes, &total_bytes);
            (void) total_bytes;
            budget = free_bytes / 4;
        }
        constexpr size_t kMinBudget = (size_t) 256 * 1024 * 1024;
        rc.decode_attn_cache_budget = std::max(budget, kMinBudget);
    }
    std::fprintf(stderr,
                 "[deepseek4] decode attention graph cache budget %.1f MiB\n",
                 rc.decode_attn_cache_budget / (1024.0 * 1024.0));
    return rc.decode_attn_cache_budget;
}

// Evict the least recently used cached decode attention graphs until
// `incoming_bytes` more fit the budget. The newest graph of `keep_layer`
// (the one just built, always the back of its layer) is never chosen; every
// other graph, including older ones of the same layer, is a candidate.
// Erasing an older entry of that layer shifts the kept graph left, so it is
// identified as the back on every pass rather than by a fixed index.
static void ds4_decode_attn_cache_trim(
        DeepSeek4LayerRangeCache & rc,
        size_t incoming_bytes,
        const std::vector<DeepSeek4CachedDecodeAttnGraph> * keep_layer) {
    const size_t budget = ds4_decode_attn_cache_budget(rc);
    while (rc.decode_attn_cache_bytes + incoming_bytes > budget) {
        std::vector<DeepSeek4CachedDecodeAttnGraph> * victim_layer = nullptr;
        size_t victim_index = 0;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (auto & per_layer : rc.cached_decode_attn_graphs) {
            for (size_t i = 0; i < per_layer.size(); ++i) {
                if (&per_layer == keep_layer && i + 1 == per_layer.size()) {
                    continue;
                }
                if (per_layer[i].last_use < oldest) {
                    oldest = per_layer[i].last_use;
                    victim_layer = &per_layer;
                    victim_index = i;
                }
            }
        }
        if (!victim_layer) {
            break;
        }
        auto & victim = (*victim_layer)[victim_index];
        if (victim.backend) {
            ggml_backend_synchronize(victim.backend);
        }
        rc.decode_attn_cache_bytes -=
            std::min(rc.decode_attn_cache_bytes, victim.device_bytes);
        victim.free();
        victim_layer->erase(victim_layer->begin() + (std::ptrdiff_t) victim_index);
    }
}

static ggml_tensor * ds4_fused_hc_base_f32(ggml_context * ctx, ggml_tensor * base) {
    if (!base) return nullptr;
    ggml_tensor * b = base;
    if (b->type != GGML_TYPE_F32) {
        b = ggml_cast(ctx, b, GGML_TYPE_F32);
    }
    return ggml_reshape_1d(ctx, b, ggml_nelements(b));
}

static ggml_tensor * ds4_build_fused_hc_pre(
        ggml_context * ctx,
        const DeepSeek4Weights & w,
        ggml_tensor * hc_flat,          // [n_embd*n_hc,n_tokens] contiguous f32
        ggml_tensor * fn,
        ggml_tensor * base,
        const HcWeightsCpu & cw,
        ggml_tensor ** out_split, int projection_columns = 0) {
    if (!fn || !base || !cw.loaded || cw.scale_data.size() < 3) return nullptr;
    const int mix_dim = 2 * w.n_hc + w.n_hc * w.n_hc;
    const int64_t n_tokens = hc_flat->ne[1];
    ggml_tensor * normed = ggml_rms_norm(ctx, hc_flat, w.hc_eps);
    ggml_tensor * mix = ds4_mul_mat_columns(ctx, fn, normed, projection_columns);
    mix = n_tokens == 1
        ? ggml_reshape_1d(ctx, mix, mix_dim)
        : ggml_reshape_2d(ctx, mix, mix_dim, n_tokens);
    ggml_tensor * base_f32 = ds4_fused_hc_base_f32(ctx, base);
    ggml_tensor * pre = ggml_ds4_hc_pre(ctx, mix, base_f32, hc_flat,
                                        w.n_hc, w.n_hc_sinkhorn_iter,
                                        cw.scale_data[0], cw.scale_data[1], cw.scale_data[2]);
    if (n_tokens == 1) {
        *out_split = ggml_view_1d(
            ctx, pre, mix_dim, (size_t) w.n_embd * sizeof(float));
        return ggml_view_1d(ctx, pre, w.n_embd, 0);
    }
    *out_split = ggml_view_2d(
        ctx, pre, mix_dim, n_tokens, pre->nb[1],
        (size_t) w.n_embd * sizeof(float));
    return ggml_view_2d(ctx, pre, w.n_embd, n_tokens, pre->nb[1], 0);
}

// Staggered pre-mix in a graph (see ds4_hc_collapse): per token, the sum of
// the HC copies of hc [n_embd*n_hc, T] weighted by pre [n_hc, T], the
// previous sub-block's pre coefficients. A null pre is the identity mix that
// precedes the first layer (copy 0).
static ggml_tensor * ds4_build_hc_collapse(ggml_context * ctx, ggml_tensor * hc,
                                           ggml_tensor * pre, int n_embd, int n_hc) {
    const int64_t n_tokens = hc->ne[1];
    if (!pre) {
        return ggml_cont(ctx, ggml_view_2d(ctx, hc, n_embd, n_tokens, hc->nb[1], 0));
    }
    // LUCE_DS4_FUSE_COLLAPSE=1: one kernel with the same rounding instead of a
    // mul, a transpose and a 4-wide sum_rows (test_ds4_fused_ops_cuda).
    static const bool fused_collapse = ds4_env_flag("LUCE_DS4_FUSE_COLLAPSE");
    if (fused_collapse && hc->nb[0] == sizeof(float) && pre->nb[0] == sizeof(float) &&
        pre->ne[0] == n_hc && hc->ne[0] == (int64_t) n_embd * n_hc && ggml_n_dims(pre) <= 2) {
        return ggml_ds4_hc_collapse(ctx, hc, ggml_n_dims(pre) == 1
            ? ggml_reshape_2d(ctx, pre, n_hc, 1) : pre, n_hc);
    }
    ggml_tensor * hc3 = ggml_reshape_3d(ctx, hc, n_embd, n_hc, n_tokens);
    ggml_tensor * weighted = ggml_mul(
        ctx, hc3, ggml_reshape_3d(ctx, ggml_cont(ctx, pre), 1, n_hc, n_tokens));
    ggml_tensor * summed = ggml_sum_rows(
        ctx, ggml_cont(ctx, ggml_permute(ctx, weighted, 1, 0, 2, 3)));
    return ggml_reshape_2d(ctx, summed, n_embd, n_tokens);
}

// The pre coefficients of an HC split ([mix_dim] or [mix_dim, T]).
static ggml_tensor * ds4_hc_split_pre(ggml_context * ctx, ggml_tensor * split, int n_hc) {
    return ggml_view_2d(ctx, split, n_hc, split->ne[1], split->nb[1], 0);
}

static ggml_tensor * ds4_build_hash_routed_ffn(
        ggml_context * ctx,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        ggml_tensor * ffn_normed,
        ggml_tensor * hash_ids,
        int n_tokens) {
    ggml_tensor * shared_out = build_shared_ffn(ctx, ffn_normed, w, L);
    ggml_tensor * logits = lora_mul_mat(ctx, w.lora.get(), L.ffn_gate_inp, ffn_normed);
    ggml_tensor * probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits));

    const int n_used = (int) hash_ids->ne[0];
    GGML_ASSERT(n_used > 0 && n_used <= w.n_expert_used);
    const int n_ff_exp = w.n_ff_exp;
    ggml_tensor * cur_3d = ggml_reshape_3d(
        ctx, ffn_normed, w.n_embd, 1, n_tokens);
    ggml_tensor * gate_e = ggml_mul_mat_id(ctx, L.ffn_gate_exps, cur_3d, hash_ids);
    ggml_tensor * up_e = ggml_mul_mat_id(ctx, L.ffn_up_exps, cur_3d, hash_ids);
    ggml_mul_mat_set_mixed_mmq(gate_e, w.mixed_mmq_policy);
    ggml_mul_mat_set_mixed_mmq(up_e, w.mixed_mmq_policy);
    gate_e = lora_apply_id(ctx, w.lora.get(), L.ffn_gate_exps, cur_3d, hash_ids, gate_e);
    up_e = lora_apply_id(ctx, w.lora.get(), L.ffn_up_exps, cur_3d, hash_ids, up_e);
    gate_e = ggml_reshape_3d(ctx, gate_e, n_ff_exp, n_used, n_tokens);
    up_e = ggml_reshape_3d(ctx, up_e, n_ff_exp, n_used, n_tokens);
    ggml_tensor * mid_e = build_clamped_swiglu(ctx, gate_e, up_e, w.swiglu_clamp_exp);
    ggml_tensor * down_e = ggml_mul_mat_id(ctx, L.ffn_down_exps, mid_e, hash_ids);
    ggml_mul_mat_set_mixed_mmq(down_e, w.mixed_mmq_policy);
    down_e = lora_apply_id(ctx, w.lora.get(), L.ffn_down_exps, mid_e, hash_ids, down_e);
    down_e = ggml_reshape_3d(ctx, down_e, w.n_embd, n_used, n_tokens);

    ggml_tensor * probs_3d = ggml_reshape_3d(
        ctx, probs, 1, w.n_expert, n_tokens);
    ggml_tensor * weights = ggml_get_rows(ctx, probs_3d, hash_ids);
    weights = ggml_reshape_2d(ctx, weights, n_used, n_tokens);
    ggml_tensor * w_sum = ggml_sum_rows(ctx, weights);
    w_sum = ggml_clamp(ctx, w_sum, 6.103515625e-5f, INFINITY);
    weights = ggml_div(ctx, weights, w_sum);
    if (w.expert_weight_scale != 1.0f) {
        weights = ggml_scale(ctx, weights, w.expert_weight_scale);
    }

    if (ds4_moe_fused_combine_enabled()) {
        return ggml_ds4_moe_fused_combine_shared(ctx, down_e, weights, shared_out);
    }

    ggml_tensor * weights_3d = ggml_reshape_3d(
        ctx, weights, 1, n_used, n_tokens);
    ggml_tensor * routed_out = ggml_mul(ctx, down_e, weights_3d);
    if (n_tokens == 1) {
        // Preserve the established q=1 graph and reduction order.
        routed_out = ggml_cont(ctx, ggml_permute(ctx, routed_out, 1, 0, 2, 3));
        routed_out = ggml_sum_rows(ctx, routed_out);
        routed_out = ggml_reshape_2d(ctx, routed_out, w.n_embd, 1);
    } else {
        ggml_tensor * sum_shape = ggml_new_tensor_3d(
            ctx, GGML_TYPE_F32, w.n_embd, 1, n_tokens);
        routed_out = ggml_repeat_back(ctx, routed_out, sum_shape);
        routed_out = ggml_reshape_2d(
            ctx, routed_out, w.n_embd, n_tokens);
    }
    return ggml_add(ctx, shared_out, routed_out);
}

static bool ds4_fused_ensure_fn_mirrors(
        DeepSeek4FusedDecodeCache & fc,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const std::vector<HcLayerWeightsCpu> & hc_weights,
        const HcWeightsCpu & hc_out_weights) {
    // The staggered pre-mix has no output HC projection (the head collapses
    // with the last FFN's coefficients).
    const bool has_output_hc = !w.hc_staggered_pre;
    if (fc.fn_ctx && fc.fn_buf && fc.fn_attn_f16.size() == (size_t) w.n_layer &&
        (fc.fn_out_f16 || !has_output_hc)) {
        return true;
    }
    const int64_t hc_dim = (int64_t) w.n_embd * w.n_hc;
    const int64_t mix_dim = 2 * (int64_t) w.n_hc + (int64_t) w.n_hc * w.n_hc;
    if (hc_weights.size() != (size_t) w.n_layer) {
        return false;
    }
    for (int il = 0; il < w.n_layer; ++il) {
        const auto & attn = hc_weights[(size_t) il].attn.fn_data;
        const auto & ffn = hc_weights[(size_t) il].ffn.fn_data;
        if ((int64_t) attn.size() != hc_dim * mix_dim ||
            (int64_t) ffn.size() != hc_dim * mix_dim) {
            return false;
        }
    }
    if (has_output_hc && (int64_t) hc_out_weights.fn_data.size() != hc_dim * w.n_hc) {
        return false;
    }

    if (fc.fn_buf) { ggml_backend_buffer_free(fc.fn_buf); fc.fn_buf = nullptr; }
    if (fc.fn_ctx) { ggml_free(fc.fn_ctx); fc.fn_ctx = nullptr; }
    ggml_init_params params{};
    params.mem_size = ggml_tensor_overhead() * (size_t) (2 * w.n_layer + 4) + 4096;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    fc.fn_ctx = ggml_init(params);
    if (!fc.fn_ctx) return false;
    fc.fn_attn_f16.assign((size_t) w.n_layer, nullptr);
    fc.fn_ffn_f16.assign((size_t) w.n_layer, nullptr);
    for (int il = 0; il < w.n_layer; ++il) {
        fc.fn_attn_f16[(size_t) il] = ggml_new_tensor_2d(fc.fn_ctx, GGML_TYPE_F16, hc_dim, mix_dim);
        fc.fn_ffn_f16[(size_t) il] = ggml_new_tensor_2d(fc.fn_ctx, GGML_TYPE_F16, hc_dim, mix_dim);
    }
    fc.fn_out_f16 = has_output_hc
        ? ggml_new_tensor_2d(fc.fn_ctx, GGML_TYPE_F16, hc_dim, w.n_hc) : nullptr;
    fc.fn_buf = ggml_backend_alloc_ctx_tensors(fc.fn_ctx, backend);
    if (!fc.fn_buf) {
        ggml_free(fc.fn_ctx);
        fc.fn_ctx = nullptr;
        return false;
    }
    for (int il = 0; il < w.n_layer; ++il) {
        const auto & a = hc_weights[(size_t) il].attn.fn_data;
        const auto & f = hc_weights[(size_t) il].ffn.fn_data;
        ggml_backend_tensor_set(fc.fn_attn_f16[(size_t) il], a.data(), 0, a.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(fc.fn_ffn_f16[(size_t) il], f.data(), 0, f.size() * sizeof(uint16_t));
    }
    if (has_output_hc) {
        const auto & o = hc_out_weights.fn_data;
        ggml_backend_tensor_set(fc.fn_out_f16, o.data(), 0, o.size() * sizeof(uint16_t));
    }
    return true;
}

static bool build_prefill_hc_pre_graph(
        DeepSeek4PrefillHcPreGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        ggml_tensor * fn_f16,
        ggml_tensor * base,
        const float * scale_data,
        int layer_idx,
        bool ffn,
        int n_tokens,
        bool staggered_pre = false) {
    if (!backend || !fn_f16 || !base || !scale_data || n_tokens <= 0) {
        return false;
    }
    if ((out.owner_ctx && out.owner_ctx != w.ctx) ||
        (out.backend && out.backend != backend)) {
        out.free();
    } else {
        // Keep the largest scratch buffer while replacing layer-specific graph
        // metadata and tensor handles.
        out.reset_graph();
    }

    ggml_init_params params{};
    params.mem_size = 8 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = ggml_init(params);
    if (!out.sg.ctx) return false;

    const int64_t hc_dim = (int64_t)w.n_embd * w.n_hc;
    const int64_t mix_dim = 2 * (int64_t)w.n_hc +
                            (int64_t)w.n_hc * w.n_hc;
    out.sg.inp_embed = ggml_new_tensor_2d(
        out.sg.ctx, GGML_TYPE_F32, hc_dim, n_tokens);
    ggml_set_input(out.sg.inp_embed);

    ggml_tensor * normed = ggml_rms_norm(
        out.sg.ctx, out.sg.inp_embed, w.hc_eps);
    ggml_tensor * mix = ggml_mul_mat(out.sg.ctx, fn_f16, normed);
    mix = ggml_reshape_2d(out.sg.ctx, mix, mix_dim, n_tokens);
    ggml_tensor * base_f32 = ds4_fused_hc_base_f32(out.sg.ctx, base);
    ggml_tensor * pre = ggml_ds4_hc_pre(
        out.sg.ctx, mix, base_f32, out.sg.inp_embed, w.n_hc,
        w.n_hc_sinkhorn_iter, scale_data[0], scale_data[1], scale_data[2]);
    // The HC op packs working+split in one row.  Materialize both views on
    // device so subsequent graph-to-graph copies have identical contiguous
    // layouts; ggml_backend_tensor_copy deliberately rejects strided copies.
    // With the staggered pre-mix the input collapses with the previous
    // sub-block's coefficients instead (see ds4_hc_collapse).
    if (staggered_pre) {
        out.prev_pre = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_hc, n_tokens);
        ggml_set_input(out.prev_pre);
        out.sg.hidden_states = ggml_cont(out.sg.ctx, ds4_build_hc_collapse(
            out.sg.ctx, out.sg.inp_embed, out.prev_pre, w.n_embd, w.n_hc));
    } else {
        out.sg.hidden_states = ggml_cont(out.sg.ctx, ggml_view_2d(
            out.sg.ctx, pre, w.n_embd, n_tokens, pre->nb[1], 0));
    }
    out.split = ggml_cont(out.sg.ctx, ggml_view_2d(
        out.sg.ctx, pre, mix_dim, n_tokens, pre->nb[1],
        (size_t)w.n_embd * sizeof(float)));

    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 4096, false);
    ggml_set_output(out.sg.hidden_states);
    ggml_set_output(out.split);
    ggml_build_forward_expand(out.sg.gf, out.sg.hidden_states);
    ggml_build_forward_expand(out.sg.gf, out.split);
    if (!out.sg.alloc) {
        out.sg.alloc = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(backend));
    }
    if (!out.sg.alloc || !ggml_gallocr_alloc_graph(out.sg.alloc, out.sg.gf)) {
        if (out.sg.alloc && ggml_backend_is_cuda(backend)) {
            ggml_backend_cuda_trim_pool(backend);
        }
        if (!out.sg.alloc || !ggml_gallocr_alloc_graph(out.sg.alloc, out.sg.gf)) {
            out.free();
            return false;
        }
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    out.n_tokens = n_tokens;
    out.layer_idx = layer_idx;
    out.ffn = ffn;
    return true;
}

static bool build_prefill_hc_post_graph(
        DeepSeek4PrefillHcPostGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        int n_tokens,
        bool owner_join = false,
        Ds4ClusterRuntime * cluster_rt = nullptr) {
    const bool cluster_reduce = owner_join && cluster_rt && cluster_rt->size() > 1;
    if (out.valid() && out.owner_ctx == w.ctx && out.backend == backend &&
        out.n_tokens == n_tokens && out.owner_join == owner_join &&
        out.cluster_reduce == cluster_reduce) {
        return true;
    }
    out.free();
    if (!backend || n_tokens <= 0) return false;

    ggml_init_params params{};
    params.mem_size = 4 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = ggml_init(params);
    if (!out.sg.ctx) return false;

    const int64_t hc_dim = (int64_t)w.n_embd * w.n_hc;
    const int64_t mix_dim = 2 * (int64_t)w.n_hc +
                            (int64_t)w.n_hc * w.n_hc;
    out.residual_hc = ggml_new_tensor_2d(
        out.sg.ctx, GGML_TYPE_F32, hc_dim, n_tokens);
    out.block_out = ggml_new_tensor_2d(
        out.sg.ctx, GGML_TYPE_F32, w.n_embd, n_tokens);
    if (owner_join) {
        out.block_out_cold = ggml_new_tensor_2d(
            out.sg.ctx, GGML_TYPE_F32, w.n_embd, n_tokens);
    }
    out.split = ggml_new_tensor_2d(
        out.sg.ctx, GGML_TYPE_F32, mix_dim, n_tokens);
    ggml_set_input(out.residual_hc);
    ggml_set_input(out.block_out);
    if (out.block_out_cold) ggml_set_input(out.block_out_cold);
    ggml_set_input(out.split);

    ggml_tensor * hc_block_out = out.block_out_cold
        ? ggml_add(out.sg.ctx, out.block_out, out.block_out_cold)
        : out.block_out;
    if (cluster_reduce) {
        // The bf16 prefill wire needs a device scratch of n elements.
        std::string scratch_err;
        if (!cluster_rt->ensure_scratch(backend, (size_t) w.n_embd * (size_t) n_tokens, &scratch_err)) {
            std::fprintf(stderr, "[deepseek4-cluster] prefill scratch failed: %s\n", scratch_err.c_str());
            out.free();
            return false;
        }
        // Every rank holds the routed partial of the experts it owns (rank 0's
        // also carries the shared expert): one in-graph all-reduce makes the
        // FFN output whole before HC-post, on the backend stream.
        hc_block_out = ds4_cluster_allreduce_node(out.sg.ctx, ggml_cont(out.sg.ctx, hc_block_out), *cluster_rt, /*inplace=*/true);
        if (!hc_block_out) {
            out.free();
            return false;
        }
    }
    out.sg.hidden_states = ggml_ds4_hc_post(
        out.sg.ctx, out.residual_hc, hc_block_out, out.split, w.n_hc);
    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 1024, false);
    ggml_set_output(out.sg.hidden_states);
    ggml_build_forward_expand(out.sg.gf, out.sg.hidden_states);
    out.sg.alloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend));
    if (!out.sg.alloc || !ggml_gallocr_alloc_graph(out.sg.alloc, out.sg.gf)) {
        if (out.sg.alloc && ggml_backend_is_cuda(backend)) {
            ggml_backend_cuda_trim_pool(backend);
        }
        if (!out.sg.alloc || !ggml_gallocr_alloc_graph(out.sg.alloc, out.sg.gf)) {
            out.free();
            return false;
        }
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    out.n_tokens = n_tokens;
    out.owner_join = owner_join;
    out.cluster_reduce = cluster_reduce;
    return true;
}

static bool ds4_build_fused_decode_graph(
        DeepSeek4FusedDecodeCache & fc,
        DeepSeek4FusedDecodeGraph & fg,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        DeepSeek4Cache & cache,
        const std::vector<HcLayerWeightsCpu> & hc_weights,
        const HcWeightsCpu & hc_out_weights,
        const std::vector<HashRoutingTableCpu> & hash_tables,
        int kv_start,
        bool have_token_ids,
        std::vector<int64_t> && shape_key) {
    step_graph_free(fg.sg);
    fg.reset_nodes();
    fg.hash_ids.assign((size_t) w.n_layer, nullptr);

    const int n_embd = w.n_embd;
    const int n_hc = w.n_hc;
    const int token_pos = kv_start;
    // The q=1 graph is smaller than the q<=5 fused verifier (which peaks near
    // 6.5 MiB on the 43-layer model).  Avoid zero-filling and retaining a
    // 192 MiB metadata vector for every compressor-boundary cache shape.
    const size_t lora_extra = lora_extra_graph_nodes(w.lora.get()) * 2;
    const size_t arena_size = 32u * 1024 * 1024 +
                              lora_extra * ggml_tensor_overhead() * 4 +
                              (lora_extra > 0 ? ggml_graph_overhead_custom(lora_extra, false) : 0);
    if (fg.sg.meta_arena.size() < arena_size) {
        fg.sg.meta_arena.resize(arena_size);
    }
    ggml_init_params params{};
    params.mem_size = fg.sg.meta_arena.size();
    params.mem_buffer = fg.sg.meta_arena.data();
    params.no_alloc = true;
    fg.sg.ctx = ggml_init(params);
    if (!fg.sg.ctx) return false;
    ggml_context * ctx = fg.sg.ctx;
    fg.sg.gf = ggml_new_graph_custom(ctx, 32768 + lora_extra, false);
    ggml_cgraph * gf = fg.sg.gf;

    fg.inp_embed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
    ggml_set_input(fg.inp_embed);
    fg.i32_bundle = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 6 * (int64_t) w.n_layer);
    ggml_set_input(fg.i32_bundle);
    fg.i64_bundle = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 5 * (int64_t) w.n_layer);
    ggml_set_input(fg.i64_bundle);

    // One additive score-mask bundle covering EVERY layer: [n_swa raw rows ++
    // padded comp rows]. All layers take the masked full-ring attention branch
    // so the graph topology never depends on the live raw-row count.
    int64_t mask_total = 0;
    for (int il = 0; il < w.n_layer; ++il) {
        const int ratio = (int) w.compress_ratios[il];
        int padded = 0;
        const DeepSeek4LayerCache & clc = ds4_comp_cache(cache, w, il);
        if (ratio > 0 && clc.comp_kv) {
            const int n_comp = ds4_comp_rows_used(clc.comp_kv, clc.n_comp, ratio, token_pos);
            padded = ds4_padded_comp_rows(n_comp, (int) clc.comp_kv->ne[1]);
        }
        mask_total += w.n_swa + padded;
    }
    fg.mask_bundle = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, mask_total);
    ggml_set_input(fg.mask_bundle);
    int64_t mask_off = 0;

    // hc state starts as the token embedding replicated into every stream
    ggml_tensor * hc_cur = ggml_repeat_4d(ctx, fg.inp_embed, n_embd, n_hc, 1, 1);

    for (int il = 0; il < w.n_layer; ++il) {
        const DeepSeek4Layer & L = w.layers[(size_t) il];
        DeepSeek4LayerCache & lc = cache.layers[(size_t) il];
        DeepSeek4LayerCache & comp_lc = ds4_comp_cache(cache, w, il);
        const HcLayerWeightsCpu & hlw = hc_weights[(size_t) il];
        const int ratio = (int) w.compress_ratios[il];

        // ── HC pre (attention) ─────────────────────────────────────
        ggml_tensor * hc_flat = ggml_reshape_1d(ctx, hc_cur, (int64_t) n_embd * n_hc);
        ggml_tensor * split_attn = nullptr;
        ggml_tensor * working = ds4_build_fused_hc_pre(ctx, w, hc_flat,
                                                       fc.fn_attn_f16[(size_t) il], L.hc_attn_base,
                                                       hlw.attn, &split_attn);
        if (!working) return false;
        ggml_tensor * attn_in = ggml_reshape_2d(ctx, working, n_embd, 1);

        // ── Attention (inputs are views into the shared bundles) ──
        DeepSeek4AttentionGraphInputs ain{};
        ain.rope_pos = ggml_view_1d(ctx, fg.i32_bundle, 1, ((size_t) il * 6 + 0) * sizeof(int32_t));
        ain.neg_pos  = ggml_view_1d(ctx, fg.i32_bundle, 1, ((size_t) il * 6 + 1) * sizeof(int32_t));
        ain.raw_kv_rows = ggml_view_2d(ctx, fg.i64_bundle, 1, 1, sizeof(int64_t),
                                       ((size_t) il * 5 + 0) * sizeof(int64_t));
        if (ratio > 0) {
            ain.attn_ape_row = ggml_view_1d(ctx, fg.i32_bundle, 1, ((size_t) il * 6 + 2) * sizeof(int32_t));
            ain.attn_comp_pos = ggml_view_1d(ctx, fg.i32_bundle, 1, ((size_t) il * 6 + 3) * sizeof(int32_t));
            ain.attn_state_rows = ggml_view_2d(ctx, fg.i64_bundle, 1, 1, sizeof(int64_t),
                                               ((size_t) il * 5 + 1) * sizeof(int64_t));
            ain.attn_comp_rows = ggml_view_2d(ctx, fg.i64_bundle, 1, 1, sizeof(int64_t),
                                              ((size_t) il * 5 + 2) * sizeof(int64_t));
        }
        if (ratio == 4) {
            ain.index_ape_row = ggml_view_1d(ctx, fg.i32_bundle, 1, ((size_t) il * 6 + 4) * sizeof(int32_t));
            ain.index_comp_pos = ggml_view_1d(ctx, fg.i32_bundle, 1, ((size_t) il * 6 + 5) * sizeof(int32_t));
            ain.index_state_rows = ggml_view_2d(ctx, fg.i64_bundle, 1, 1, sizeof(int64_t),
                                                ((size_t) il * 5 + 3) * sizeof(int64_t));
            ain.index_comp_rows = ggml_view_2d(ctx, fg.i64_bundle, 1, 1, sizeof(int64_t),
                                               ((size_t) il * 5 + 4) * sizeof(int64_t));
        }
        {
            int padded = 0;
            if (ratio > 0 && lc.comp_kv) {
                const int n_comp = ds4_comp_rows_used(lc.comp_kv, lc.n_comp, ratio, token_pos);
                padded = ds4_padded_comp_rows(n_comp, (int) lc.comp_kv->ne[1]);
            }
            const int64_t n_attn = (int64_t) w.n_swa + padded;
            ain.attn_row_mask = ggml_view_2d(ctx, fg.mask_bundle, n_attn, 1,
                                             n_attn * sizeof(float),
                                             (size_t) mask_off * sizeof(float));
            ain.padded_comp = padded;
            mask_off += n_attn;
        }

        std::vector<DeepSeek4I32InputBinding> i32b;
        std::vector<DeepSeek4I32ArrayBinding> i32ab;
        std::vector<DeepSeek4I64ArrayBinding> i64ab;
        std::vector<DeepSeek4F32ArrayBinding> f32ab;
        const bool sparse_decode_flash =
            ds4_env_flag("LUCE_DS4_SPARSE_DECODE_FLASH");
        const DeepSeek4AttentionImpl attention_impl = sparse_decode_flash
            ? DeepSeek4AttentionImpl::SparseFlash
            : DeepSeek4AttentionImpl::Explicit;
        ggml_tensor * normed = build_rms_norm(ctx, attn_in, L.attn_norm, w.rms_eps);
        ggml_tensor * attn_out = build_mla_attention(ctx, gf, normed, w, L, lc, comp_lc, il,
                                                     kv_start, 1, &ain,
                                                     i32b, i32ab, i64ab,
                                                     &f32ab, attention_impl);
        if (!attn_out) return false;
        if (!i32b.empty() || !i32ab.empty() || !i64ab.empty() ||
            !f32ab.empty()) {
            std::fprintf(stderr,
                         "[deepseek4] fused decode: layer %d created %zu/%zu/%zu/%zu dynamic bindings; cannot fuse\n",
                         il, i32b.size(), i32ab.size(), i64ab.size(),
                         f32ab.size());
            return false;
        }

        // ── HC post (attention) ────────────────────────────────────
        ggml_tensor * attn_out_flat = ggml_reshape_1d(ctx, attn_out, n_embd);
        ggml_tensor * hc_next = ggml_ds4_hc_post(ctx, hc_flat, attn_out_flat, split_attn, n_hc);
        hc_cur = ggml_reshape_2d(ctx, hc_next, n_embd, n_hc);

        // ── HC pre (FFN) ───────────────────────────────────────────
        hc_flat = ggml_reshape_1d(ctx, hc_cur, (int64_t) n_embd * n_hc);
        ggml_tensor * split_ffn = nullptr;
        ggml_tensor * fworking = ds4_build_fused_hc_pre(ctx, w, hc_flat,
                                                        fc.fn_ffn_f16[(size_t) il], L.hc_ffn_base,
                                                        hlw.ffn, &split_ffn);
        if (!fworking) return false;
        ggml_tensor * ffn_in = ggml_reshape_2d(ctx, fworking, n_embd, 1);

        // ── FFN ────────────────────────────────────────────────────
        ggml_tensor * ffn_normed = build_rms_norm(ctx, ffn_in, L.ffn_norm, w.rms_eps);
        ggml_tensor * ffn_out = nullptr;
        const bool hash_routed = il < w.n_hash_layer && L.ffn_gate_tid2eid &&
                                 have_token_ids && hash_tables[(size_t) il].loaded;
        if (hash_routed) {
            ggml_tensor * hids = ggml_new_tensor_2d(
                ctx, GGML_TYPE_I32, ds4_effective_expert_count(w), 1);
            ggml_set_input(hids);
            fg.hash_ids[(size_t) il] = hids;
            ffn_out = ds4_build_hash_routed_ffn(
                ctx, w, L, ffn_normed, hids, 1);
        } else {
            ffn_out = build_moe_ffn(ctx, ffn_normed, w, L, il, 1);
        }
        if (!ffn_out) return false;

        // ── HC post (FFN) ──────────────────────────────────────────
        ggml_tensor * ffn_out_flat = ggml_reshape_1d(ctx, ffn_out, n_embd);
        hc_next = ggml_ds4_hc_post(ctx, hc_flat, ffn_out_flat, split_ffn, n_hc);
        hc_cur = ggml_reshape_2d(ctx, hc_next, n_embd, n_hc);
    }

    // ── Output: HC merge → norm → lm_head ──────────────────────────
    ggml_tensor * hc_flat = ggml_reshape_1d(ctx, hc_cur, (int64_t) n_embd * n_hc);
    ggml_tensor * onorm = ggml_rms_norm(ctx, hc_flat, w.hc_eps);
    ggml_tensor * omix = ggml_mul_mat(ctx, fc.fn_out_f16, onorm);
    omix = ggml_reshape_1d(ctx, omix, ggml_nelements(omix));
    ggml_tensor * obase = ds4_fused_hc_base_f32(ctx, w.output_hc_base);
    if (!obase || hc_out_weights.scale_data.empty()) return false;
    ggml_tensor * final_embd = ggml_ds4_hc_out(ctx, omix, obase, hc_flat, n_hc,
                                               hc_out_weights.scale_data[0]);
    ggml_tensor * final_2d = ggml_reshape_2d(ctx, final_embd, n_embd, 1);
    ggml_tensor * out_normed = build_rms_norm(ctx, final_2d, w.out_norm, w.rms_eps);
    fg.logits = lora_mul_mat(ctx, w.lora.get(), w.output, out_normed);
    ggml_set_output(fg.logits);
    ggml_build_forward_expand(gf, fg.logits);

    if (!fg.sg.alloc) {
        fg.sg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    }
    if (!fg.sg.alloc || !ggml_gallocr_alloc_graph(fg.sg.alloc, fg.sg.gf)) {
        std::fprintf(stderr, "[deepseek4] fused decode graph alloc failed\n");
        return false;
    }

    fg.shape_key = std::move(shape_key);
    return true;
}

#include "deepseek4_fused_verify.inc"

// Returns 1 on success (out_logits filled), 0 to fall back to the per-layer
// path, -1 on a hard failure after cache state may have been touched.
static int ds4_try_fused_decode_step(
        DeepSeek4FusedDecodeCache & fc,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        DeepSeek4Cache & cache,
        const std::vector<HcLayerWeightsCpu> & hc_weights,
        const HcWeightsCpu & hc_out_weights,
        const std::vector<HashRoutingTableCpu> & hash_tables,
        std::vector<int32_t> & hash_scratch,
        const float * embed,
        int kv_start,
        std::vector<float> & out_logits,
        const int32_t * token_ids,
        DeepSeek4StepTelemetry * telemetry) {
    if (fc.disabled) return 0;
    if (!hc_out_weights.loaded || hc_out_weights.scale_data.empty() ||
        !w.output_hc_fn || !w.output_hc_base) {
        fc.disabled = true;
        return 0;
    }
    for (int il = 0; il < w.n_layer; ++il) {
        const HcLayerWeightsCpu & hlw = hc_weights[(size_t) il];
        const DeepSeek4Layer & L = w.layers[(size_t) il];
        if (!hlw.attn.loaded || hlw.attn.scale_data.size() < 3 ||
            !hlw.ffn.loaded || hlw.ffn.scale_data.size() < 3 ||
            !L.hc_attn_fn || !L.hc_ffn_fn || !L.hc_attn_base || !L.hc_ffn_base) {
            fc.disabled = true;
            return 0;
        }
    }

    if (fc.owner_ctx != w.ctx || fc.backend != backend) {
        fc.destroy();
        fc.owner_ctx = w.ctx;
        fc.backend = backend;
    }
    if (!ds4_fused_ensure_fn_mirrors(fc, backend, w, hc_weights, hc_out_weights)) {
        std::fprintf(stderr, "[deepseek4] fused decode: HC fn mirror upload failed; using per-layer path\n");
        fc.disabled = true;
        return 0;
    }

    const int token_pos = kv_start;
    std::vector<int64_t> key;
    key.reserve((size_t) w.n_layer + 2);
    key.push_back(w.n_swa);
    key.push_back(token_ids ? 1 : 0);
    for (int il = 0; il < w.n_layer; ++il) {
        const int ratio = (int) w.compress_ratios[il];
        DeepSeek4LayerCache & lc = ds4_comp_cache(cache, w, il);
        int padded = 0;
        if (ratio > 0 && lc.comp_kv) {
            const int n_comp = ds4_comp_rows_used(lc.comp_kv, lc.n_comp, ratio, token_pos);
            padded = ds4_padded_comp_rows(n_comp, (int) lc.comp_kv->ne[1]);
        }
        const bool flush = ratio > 0 && (((token_pos + 1) % ratio) == 0);
        key.push_back(((int64_t) padded << 1) | (flush ? 1 : 0));
    }

    // Pick the slot whose shape key matches; otherwise rebuild the LRU slot.
    fc.counter++;
    DeepSeek4FusedDecodeGraph * fg = nullptr;
    for (auto & s : fc.slots) {
        if (s.built() && s.shape_key == key) {
            fg = &s;
            break;
        }
    }
    if (!fg) {
        for (auto & s : fc.slots) {
            if (!s.built()) { fg = &s; break; }
        }
        if (!fg) {
            fg = &fc.slots[0];
            for (auto & s : fc.slots) {
                if (s.last_use < fg->last_use) fg = &s;
            }
        }
        // The backend's native graph cache is keyed by tensor metadata
        // addresses. Retire the previous generation before rebuilding this
        // slot over the same persistent arena; keep the gallocr itself so its
        // device scratch can still be reused.
        fg->invalidate_native_graphs(backend);
        const auto build_t0 = Ds4TimingClock::now();
        if (!ds4_build_fused_decode_graph(fc, *fg, backend, w, cache,
                                          hc_weights, hc_out_weights, hash_tables,
                                          kv_start, token_ids != nullptr, std::move(key))) {
            std::fprintf(stderr,
                         "[deepseek4] fused decode graph build failed; using per-layer path\n");
            step_graph_free(fg->sg);
            fg->reset_nodes();
            fc.disabled = true;
            return 0;
        }
        if (telemetry) telemetry->full_graph_build_us += ds4_elapsed_us(build_t0, Ds4TimingClock::now());
    }
    fg->last_use = fc.counter;

    // ── Fill inputs ─────────────────────────────────────────────────
    const auto set_t0 = Ds4TimingClock::now();
    ggml_backend_tensor_set(fg->inp_embed, embed, 0, sizeof(float) * (size_t) w.n_embd);

    std::vector<int32_t> i32v((size_t) w.n_layer * 6, 0);
    std::vector<int64_t> i64v((size_t) w.n_layer * 5, 0);
    const int64_t raw_row = kv_start % w.n_swa;
    for (int il = 0; il < w.n_layer; ++il) {
        const int ratio = (int) w.compress_ratios[il];
        i32v[(size_t) il * 6 + 0] = kv_start;
        i32v[(size_t) il * 6 + 1] = -kv_start;
        i64v[(size_t) il * 5 + 0] = raw_row;
        if (ratio > 0) {
            const int pos_mod = token_pos % ratio;
            i32v[(size_t) il * 6 + 2] = pos_mod;
            i32v[(size_t) il * 6 + 3] = token_pos + 1 - ratio;
            i64v[(size_t) il * 5 + 1] = (ratio == 4) ? (int64_t) (ratio + pos_mod) : (int64_t) pos_mod;
            i64v[(size_t) il * 5 + 2] = token_pos / ratio;
        }
        if (ratio == 4) {
            const int pos_mod = token_pos % ratio;
            i32v[(size_t) il * 6 + 4] = pos_mod;
            i32v[(size_t) il * 6 + 5] = token_pos + 1 - ratio;
            i64v[(size_t) il * 5 + 3] = ratio + pos_mod;
            i64v[(size_t) il * 5 + 4] = token_pos / ratio;
        }
    }
    ggml_backend_tensor_set(fg->i32_bundle, i32v.data(), 0, sizeof(int32_t) * i32v.size());
    ggml_backend_tensor_set(fg->i64_bundle, i64v.data(), 0, sizeof(int64_t) * i64v.size());

    if (fg->mask_bundle) {
        std::vector<float> maskv((size_t) ggml_nelements(fg->mask_bundle), 0.0f);
        size_t off = 0;
        const int n_valid_raw = std::min(kv_start + 1, w.n_swa);
        for (int il = 0; il < w.n_layer; ++il) {
            const int ratio = (int) w.compress_ratios[il];
            DeepSeek4LayerCache & lc = ds4_comp_cache(cache, w, il);
            int n_comp = 0, padded = 0;
            if (ratio > 0 && lc.comp_kv) {
                n_comp = ds4_comp_rows_used(lc.comp_kv, lc.n_comp, ratio, token_pos);
                padded = ds4_padded_comp_rows(n_comp, (int) lc.comp_kv->ne[1]);
            }
            for (int j = n_valid_raw; j < w.n_swa; ++j) {
                maskv[off + (size_t) j] = -1.0e30f;
            }
            for (int j = n_comp; j < padded; ++j) {
                maskv[off + (size_t) w.n_swa + (size_t) j] = -1.0e30f;
            }
            off += (size_t) w.n_swa + (size_t) padded;
        }
        if (off != maskv.size()) {
            std::fprintf(stderr, "[deepseek4] fused decode: mask layout mismatch (%zu vs %zu)\n",
                         off, maskv.size());
            return -1;
        }
        ggml_backend_tensor_set(fg->mask_bundle, maskv.data(), 0, sizeof(float) * maskv.size());
    }

    if (token_ids) {
        for (int il = 0; il < w.n_layer; ++il) {
            ggml_tensor * hids = fg->hash_ids[(size_t) il];
            if (!hids) continue;
            const int n_used = ds4_effective_expert_count(w);
            hash_scratch.resize((size_t) n_used);
            const int32_t tok = token_ids[0];
            const int32_t * row = hash_routing_row(
                hash_tables[(size_t) il], tok, w.n_expert_used);
            if (!row) {
                std::fprintf(stderr,
                             "[deepseek4] token id %d outside hash table for layer %d\n",
                             tok, il);
                return -1;
            }
            std::memcpy(hash_scratch.data(), row,
                        (size_t) n_used * sizeof(int32_t));
            ggml_backend_tensor_set(hids, hash_scratch.data(), 0,
                                    sizeof(int32_t) * (size_t) n_used);
        }
    }
    if (telemetry) telemetry->full_graph_set_us += ds4_elapsed_us(set_t0, Ds4TimingClock::now());

    // ── Compute ─────────────────────────────────────────────────────
    const auto compute_t0 = Ds4TimingClock::now();
    if (ggml_backend_graph_compute(backend, fg->sg.gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[deepseek4] fused decode graph compute failed\n");
        return -1;
    }
    if (telemetry) telemetry->full_graph_compute_us += ds4_elapsed_us(compute_t0, Ds4TimingClock::now());

    // ── Read logits ─────────────────────────────────────────────────
    const auto read_t0 = Ds4TimingClock::now();
    out_logits.resize((size_t) w.n_vocab);
    ggml_backend_tensor_get(fg->logits, out_logits.data(), 0,
                            sizeof(float) * (size_t) w.n_vocab);
    if (telemetry) telemetry->full_graph_read_us += ds4_elapsed_us(read_t0, Ds4TimingClock::now());
    return 1;
}

bool deepseek4_ffn_device_join_possible(
        bool device_input_enabled,
        int n_streamed,
        bool expert_major_enabled,
        bool cold_on_gpu,
        bool has_distinct_cold_backend,
        int n_hot_stack,
        int n_cold_stack,
        int n_expert,
        bool split_owner_device_join) {
    return device_input_enabled &&
           n_streamed == 0 &&
           expert_major_enabled &&
           cold_on_gpu &&
           has_distinct_cold_backend &&
           n_hot_stack > 0 &&
           n_cold_stack > 0 &&
           (n_cold_stack == n_expert || split_owner_device_join);
}

static bool eval_ds4_layer_range_hybrid_ffn(
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int layer,
        int n_tokens,
        const float * ffn_working_host,
        const ggml_tensor * ffn_in_backend,
        const int32_t * token_ids,
        const HashRoutingTableCpu & hash_table,
        MoeHybridStorage & hybrid,
        MoeExpertComputeRuntime * expert_runtime,
        MoeHybridRoutingStats * routing_stats,
        std::vector<float> & out,
        DeepSeek4StepTelemetry * telemetry,
        const MoeHybridDeviceOutputs * device_outputs = nullptr,
        int kv_start = 0, vision::ImageSpanView image_spans = {},
        // Cluster expert-parallel (per-layer path): mask routes to experts this rank
        // does not evaluate, all-reduce the routed partial across ranks, then
        // add the locally computed shared expert. nullptr = single box.
        Ds4ClusterRuntime * cluster_rt = nullptr,
        // Dense-owner split: when given, the sum stays in the runtime's device
        // scratch and *sum_on_device says so.
        bool * sum_on_device = nullptr) {
    const bool trace_prefill = ds4_env_flag("LUCE_DS4_PREFILL_TRACE");
    if (trace_prefill) {
        std::fprintf(stderr,
                     "[deepseek4-prefill-trace] layer=%d ffn route begin tokens=%d\n",
                     layer, n_tokens);
    }
    const int n_embd = w.n_embd;
    const bool hash_routed =
        layer < w.n_hash_layer && L.ffn_gate_tid2eid &&
        token_ids && hash_table.loaded;
    const int route_width = ds4_effective_expert_count(w);
    MoeExpertCompute * expert_compute =
        expert_runtime ? expert_runtime->compute_ptr() : nullptr;
    const MoeExpertLayer * expert_layer =
        expert_runtime ? expert_runtime->layer_ptr((size_t)layer) : nullptr;
    const MoeHybridLayerStorage & layer_storage =
        hybrid.layers[(size_t)layer];
    ggml_tensor * hot_stack_ref = layer_storage.gate_up_hot
        ? layer_storage.gate_up_hot : layer_storage.gate_hot;
    ggml_tensor * cold_stack_ref = layer_storage.gate_up_cold
        ? layer_storage.gate_up_cold : layer_storage.gate_cold;
    const char * device_input_env =
        std::getenv("LUCE_MOE_PREFILL_DEVICE_INPUT");
    const bool device_input_enabled =
        !device_input_env || !*device_input_env ||
        std::strcmp(device_input_env, "0") != 0;
    // A cluster rank on the host path adds the shared expert on the host after
    // the reduction, which needs the normalized activation back on the host.
    // With the device join the reduction is a graph node in HC-post instead.
    const bool cluster_device_join =
        cluster_rt && cluster_rt->size() > 1 && device_outputs && device_outputs->valid();
    // Dense-owner split (--cluster-dense-rank): rank 0, whose hot owner carries
    // the whole shared expert. The other rank takes ds4_expert_only_step.
    const bool dense_owner = cluster_rt && ds4_cluster_is_dense_owner(*cluster_rt);
    const bool device_ffn_input =
        (!cluster_rt || cluster_device_join || dense_owner) &&
        device_input_enabled && layer_storage.n_streamed == 0 &&
        !expert_compute && moe_expert_major_prefill_enabled(n_tokens) &&
        layer_storage.cold_backend_kind == MoeHybridColdBackend::Gpu &&
        layer_storage.cold_backend && layer_storage.cold_backend != backend &&
        hot_stack_ref && hot_stack_ref->ne[2] > 0 &&
        cold_stack_ref && cold_stack_ref->ne[2] > 0;
    const char * persistent_owner_env =
        std::getenv("LUCE_MOE_PREFILL_PERSISTENT_OWNER_ALLOC");
    const bool persistent_owner_requested =
        !persistent_owner_env || !*persistent_owner_env ||
        std::strcmp(persistent_owner_env, "0") != 0;
    // The routing and owner arenas persist from 512 rows, and for every
    // pipelined layer-major part (max(LUCE_DS4_PREFILL_PIPELINE, 2) per caller
    // band, so often fewer rows):
    // freeing a per-call cold arena takes milliseconds and sits between one
    // part's cold owner and the next, which drive the cold device in turn.
    const bool pipelined_part = device_outputs && device_outputs->defer;
    const bool persistent_owner_alloc =
        (n_tokens >= 512 || pipelined_part) && device_ffn_input && persistent_owner_requested;
    if (persistent_owner_alloc) {
        static bool logged_persistent_owner_alloc = false;
        if (!logged_persistent_owner_alloc) {
            std::fprintf(stderr,
                         "[deepseek4] persistent heterogeneous prefill "
                         "routing and owner arenas active\n");
            logged_persistent_owner_alloc = true;
        }
    }

    const auto route_build_t0 = Ds4TimingClock::now();
    const size_t next_route_extra = (layer + 1 < w.n_layer)
        ? lora_extra_graph_nodes_for(w.lora.get(), w.layers[(size_t) (layer + 1)].ffn_gate_inp)
        : 0;
    const size_t route_lora_extra =
        lora_extra_graph_nodes_for(w.lora.get(), L.ffn_gate_inp) + next_route_extra;
    ggml_init_params params{};
    params.mem_size = 16 * 1024 * 1024 + route_lora_extra * ggml_tensor_overhead() * 4;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(inp);
    ggml_tensor * normed = build_rms_norm(ctx, inp, L.ffn_norm, w.rms_eps);
    ggml_tensor * logits = lora_mul_mat(ctx, w.lora.get(), L.ffn_gate_inp, normed);
    ggml_tensor * probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits));
    ggml_cgraph * gf = ggml_new_graph_custom(
        ctx, GGML_DEFAULT_GRAPH_SIZE + route_lora_extra, false);
    ggml_build_forward_expand(gf, normed);
    ggml_build_forward_expand(gf, probs);
    ggml_tensor * probs_pair = build_ds4_next_layer_router(ctx, gf, inp, probs, w, hybrid, layer);
    // LUCE_DS4_DEVICE_TOPK=1: each token's top route_width + 2 candidates
    // (and the native set when protected experts are in play) come from the
    // device; the host orders them exactly as ds4_select_routed_experts would.
    static const bool device_topk_requested = ds4_env_flag("LUCE_DS4_DEVICE_TOPK");
    // Two candidates past route_width: the host re-orders the device set by
    // (score desc, expert asc), so a tie at the boundary still finds its
    // host winner among them.
    constexpr int kMaxDeviceTopkCandidates = 18;
    const int topk_cand = std::min(route_width + 2, w.n_expert);
    const bool topk_protected = !w.protected_experts.empty() && !w.router_bias_delta.empty();
    const bool device_topk = device_topk_requested && !hash_routed && !image_spans.size &&
        !probs_pair && !w.selection_bias_host.empty() && L.ffn_exp_probs_b &&
        topk_cand <= kMaxDeviceTopkCandidates &&
        (!topk_protected || L.router_bias_delta_dev);
    ggml_tensor * topk_biased = nullptr, * topk_biased_p = nullptr;
    ggml_tensor * topk_native = nullptr, * topk_native_p = nullptr;
    if (device_topk) {
        // The caller reads normed/probs after the graph: keep their buffers.
        ggml_set_output(normed);
        ggml_set_output(probs);
        ggml_tensor * probs_3d = ggml_reshape_3d(ctx, probs, 1, w.n_expert, n_tokens);
        ggml_tensor * biased_score = ggml_add(ctx, probs, L.ffn_exp_probs_b);
        topk_biased = ggml_top_k(ctx, biased_score, topk_cand);
        topk_biased_p = ggml_get_rows(ctx, probs_3d, topk_biased);
        ggml_set_output(topk_biased);
        ggml_set_output(topk_biased_p);
        ggml_build_forward_expand(gf, topk_biased_p);
        if (topk_protected) {
            // Same float order as the host score: (p + bias) - delta.
            ggml_tensor * native_score = ggml_sub(ctx, biased_score, L.router_bias_delta_dev);
            topk_native = ggml_top_k(ctx, native_score, topk_cand);
            topk_native_p = ggml_get_rows(ctx, probs_3d, topk_native);
            ggml_set_output(topk_native);
            ggml_set_output(topk_native_p);
            ggml_build_forward_expand(gf, topk_native_p);
        }
    }
    ggml_gallocr_t alloc = nullptr;
    if (persistent_owner_alloc) {
        if (!hybrid.prefill_route_alloc) {
            hybrid.prefill_route_alloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(backend));
        }
        alloc = hybrid.prefill_route_alloc;
    } else {
        alloc = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(backend));
    }
    if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf)) {
        if (persistent_owner_alloc) {
            if (hybrid.prefill_route_alloc) {
                ggml_gallocr_free(hybrid.prefill_route_alloc);
                hybrid.prefill_route_alloc = nullptr;
            }
        } else if (alloc) {
            ggml_gallocr_free(alloc);
        }
        ggml_free(ctx);
        return false;
    }
    struct RouteGraphLifetime {
        ggml_gallocr_t alloc = nullptr;
        ggml_context * ctx = nullptr;
        bool owns_alloc = true;
        void reset() {
            if (owns_alloc && alloc) {
                ggml_gallocr_free(alloc);
            }
            alloc = nullptr;
            if (ctx) {
                ggml_free(ctx);
                ctx = nullptr;
            }
        }
        ~RouteGraphLifetime() { reset(); }
    } route_graph{alloc, ctx, !persistent_owner_alloc};
    if (telemetry) {
        telemetry->route_build_us +=
            ds4_elapsed_us(route_build_t0, Ds4TimingClock::now());
    }

    if (ffn_in_backend) {
        ggml_backend_tensor_copy(
            const_cast<ggml_tensor *>(ffn_in_backend), inp);
    } else {
        ggml_backend_tensor_set(inp, ffn_working_host, 0,
                                sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
    }
    const auto route_compute_t0 = Ds4TimingClock::now();
    const bool route_ok =
        ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (trace_prefill) {
        std::fprintf(stderr,
                     "[deepseek4-prefill-trace] layer=%d ffn route compute=%s\n",
                     layer, route_ok ? "ok" : "failed");
    }
    if (telemetry) {
        telemetry->route_compute_us +=
            ds4_elapsed_us(route_compute_t0, Ds4TimingClock::now());
    }

    std::vector<float> normed_host;
    if (!device_ffn_input) {
        normed_host.resize((size_t)n_embd * (size_t)n_tokens);
    }
    std::vector<float> probs_host(device_topk ? 0 : (size_t)w.n_expert * (size_t)n_tokens);
    std::vector<int32_t> topk_ids_host;
    std::vector<float> topk_p_host;
    Ds4NextLayerRoutes next_routes;
    if (route_ok) {
        const auto route_read_t0 = Ds4TimingClock::now();
        if (!device_ffn_input) {
            ggml_backend_tensor_get(normed, normed_host.data(), 0,
                                    sizeof(float) * normed_host.size());
        }
        if (device_topk) {
            const size_t nk = (size_t) topk_cand * (size_t) n_tokens;
            topk_ids_host.resize(nk * (topk_native ? 2 : 1));
            topk_p_host.resize(nk * (topk_native ? 2 : 1));
            ggml_backend_tensor_get(topk_biased, topk_ids_host.data(), 0, sizeof(int32_t) * nk);
            ggml_backend_tensor_get(topk_biased_p, topk_p_host.data(), 0, sizeof(float) * nk);
            if (topk_native) {
                ggml_backend_tensor_get(topk_native, topk_ids_host.data() + nk, 0, sizeof(int32_t) * nk);
                ggml_backend_tensor_get(topk_native_p, topk_p_host.data() + nk, 0, sizeof(float) * nk);
            }
        } else if (!read_ds4_probs_and_next_routes(probs_pair, w, layer, n_tokens, probs_host.data(), next_routes)) {
            ggml_backend_tensor_get(probs, probs_host.data(), 0,
                                    sizeof(float) * probs_host.size());
        }
        if (telemetry) {
            telemetry->route_read_us +=
                ds4_elapsed_us(route_read_t0, Ds4TimingClock::now());
        }
    }
    if (!device_ffn_input) {
        if (!dense_owner) route_graph.reset();   // the dense owner sends `normed` first
    } else {
        static bool logged_device_input = false;
        if (!logged_device_input) {
            std::fprintf(stderr,
                         "[deepseek4] device-resident heterogeneous prefill "
                         "input active; skipping normalized activation readback\n");
            logged_device_input = true;
        }
    }
    if (!route_ok) return false;

    std::vector<int32_t> selected((size_t)route_width * (size_t)n_tokens);
    std::vector<float> weights((size_t)route_width * (size_t)n_tokens);
    std::vector<float> bias_scratch;
    const float * bias = hash_routed ? nullptr : ds4_selection_bias(w, layer, bias_scratch);
    std::vector<float> image_bias;
    if (image_spans.size) {
        if (!L.ffn_gate_bias_vl) return false;
        image_bias.resize(size_t(w.n_expert));
        ggml_backend_tensor_get(L.ffn_gate_bias_vl, image_bias.data(), 0,
                                sizeof(float) * image_bias.size());
    }

    const auto route_select_t0 = Ds4TimingClock::now();
    for (int t = 0; t < n_tokens; ++t) {
        const float * token_probs =
            probs_host.data() + (size_t)t * (size_t)w.n_expert;
        int32_t * token_ids_out =
            selected.data() + (size_t)t * (size_t)route_width;
        float * token_weights =
            weights.data() + (size_t)t * (size_t)route_width;

        if (vision::image_block_at(image_spans, uint64_t(kv_start + t))) {
            vision::ImageExpertSelection selection;
            std::string error;
            if (!vision::select_image_experts(token_probs, image_bias.data(),
                    size_t(w.n_expert), size_t(route_width), selection, error,
                    w.expert_weight_scale)) {
                std::fprintf(stderr, "[deepseek4] image routing failed: %s\n", error.c_str());
                return false;
            }
            std::copy_n(selection.indices.data(), route_width, token_ids_out);
            std::copy_n(selection.weights.data(), route_width, token_weights);
            observe_active_routing(routing_stats, layer, token_ids_out, token_weights, route_width);
            continue;
        }

        if (device_topk) {
            // Host semantics (ds4_select_routed_experts): the native set wins
            // when it holds a protected expert.
            const size_t nk = (size_t) topk_cand * (size_t) n_tokens;
            const size_t off = (size_t) t * (size_t) topk_cand;
            const size_t lrow = (size_t) layer * (size_t) w.n_expert;
            // Host order over the device candidates: score desc, expert asc.
            const auto host_order = [&](size_t base, const float * minus, int * order) {
                const int32_t * ids = topk_ids_host.data() + base + off;
                const float * ps = topk_p_host.data() + base + off;
                float score[kMaxDeviceTopkCandidates];
                for (int c = 0; c < topk_cand; ++c) {
                    order[c] = c;
                    score[c] = ps[c] + bias[ids[c]] - (minus ? minus[ids[c]] : 0.0f);
                }
                std::sort(order, order + topk_cand, [&](int a, int b2) {
                    return score[a] != score[b2] ? score[a] > score[b2] : ids[a] < ids[b2];
                });
            };
            int order[kMaxDeviceTopkCandidates];
            bool use_native = false;
            if (topk_native) {
                host_order(nk, w.router_bias_delta.data() + lrow, order);
                for (int slot = 0; slot < route_width; ++slot) {
                    const int32_t e = topk_ids_host[nk + off + (size_t) order[slot]];
                    if (e >= 0 && e < w.n_expert && w.protected_experts[lrow + (size_t) e]) { use_native = true; break; }
                }
            }
            if (!use_native) host_order(0, nullptr, order);
            const int32_t * ids = topk_ids_host.data() + (use_native ? nk : 0) + off;
            const float * ps = topk_p_host.data() + (use_native ? nk : 0) + off;
            float sum = 0.0f;
            for (int slot = 0; slot < route_width; ++slot) {
                token_ids_out[slot] = ids[order[slot]];
                token_weights[slot] = ps[order[slot]];
                sum += token_weights[slot];
            }
            sum = std::max(sum, 6.103515625e-5f);
            for (int slot = 0; slot < route_width; ++slot) {
                token_weights[slot] = token_weights[slot] / sum * w.expert_weight_scale;
            }
            observe_active_routing(routing_stats, layer, token_ids_out, token_weights, route_width);
            continue;
        }

        if (hash_routed) {
            const int32_t tok = token_ids[t];
            if (tok < 0 || tok >= w.n_vocab) return false;
            const int32_t * row =
                hash_table.ids.data() +
                (size_t)tok * (size_t)w.n_expert_used;
            std::memcpy(token_ids_out, row,
                        sizeof(int32_t) * (size_t)route_width);
        } else {
            ds4_select_routed_experts(w, layer, token_probs, bias, route_width, token_ids_out);
        }

        float sum = 0.0f;
        for (int slot = 0; slot < route_width; ++slot) {
            const int32_t expert = token_ids_out[slot];
            token_weights[slot] =
                expert >= 0 && expert < w.n_expert ? token_probs[expert] : 0.0f;
            sum += token_weights[slot];
        }
        sum = std::max(sum, 6.103515625e-5f);
        for (int slot = 0; slot < route_width; ++slot) {
            token_weights[slot] =
                token_weights[slot] / sum * w.expert_weight_scale;
        }
        observe_active_routing(routing_stats, layer,
                               token_ids_out, token_weights, route_width);
    }
    if (telemetry) {
        telemetry->route_select_us +=
            ds4_elapsed_us(route_select_t0, Ds4TimingClock::now());
    }
    if (dense_owner) {
        // This rank's experts need not wait for a large one to be out, where
        // the routing arena, which holds it, persists.
        std::string send_err;
        if (!ds4_cluster_broadcast_ffn_input(*cluster_rt, backend, normed_host, normed,
                                             (size_t) n_embd * (size_t) n_tokens,
                                             selected, weights, &send_err,
                                             /*aside=*/persistent_owner_alloc)) {
            std::fprintf(stderr, "[deepseek4-cluster] layer %d FFN input broadcast failed: %s\n",
                         layer, send_err.c_str());
            return false;
        }
        if (!device_ffn_input) route_graph.reset();
    }

    MoeHybridConfig cfg = make_ds4_moe_hybrid_config(w);
    cfg.n_expert_used = route_width;
    MoeLayerDesc desc = make_ds4_moe_layer_desc(L, w.lora.get());
    // Cluster: the shared expert is replicated on every rank and must not be
    // part of the reduced partial. Evaluate the routed experts with the shexp
    // tensors cleared (per-layer equivalent of include_shared=false) and add
    // the full-desc shared term after the all-reduce below. Routes to
    // experts another rank evaluates become id -1 / weight 0, which the
    // hybrid evaluators skip (MoeHybridLayerStorage::foreign_routes).
    // Slot = token index inside this batch (identical on all ranks).
    const MoeLayerDesc shared_desc = desc;
    if (cluster_rt) {
        ds4_cluster_mask_routes(*cluster_rt, layer, selected.data(), weights.data(),
                                route_width, n_tokens);
        // Device join, or the dense owner: rank 0's hot owner carries the
        // shared expert, so the reduction counts it exactly once.
        // A sliced shared expert is a partial on every rank instead.
        if (!(dense_owner || (cluster_device_join &&
              (cluster_rt->rank() == 0 || w.cluster_shexp_ff_local > 0)))) {
            if (w.cluster_shexp_ff_local > 0) {
                std::fprintf(stderr, "[deepseek4-cluster] layer %d: a sliced shared expert "
                             "needs the device join\n", layer);
                return false;
            }
            desc.ffn_gate_shexp = nullptr;
            desc.ffn_up_shexp = nullptr;
            desc.ffn_down_shexp = nullptr;
            desc.ffn_gate_inp_shexp = nullptr;
        }
    }
    ggml_gallocr_t * hot_alloc = persistent_owner_alloc
        ? &hybrid.prefill_hot_alloc : nullptr;
    ggml_gallocr_t * cold_alloc = persistent_owner_alloc
        ? &hybrid.prefill_cold_alloc : nullptr;
    if (trace_prefill) {
        std::fprintf(stderr,
                     "[deepseek4-prefill-trace] layer=%d expert owners begin\n",
                     layer);
    }
    const auto owners_t0 = Ds4TimingClock::now();
    // Cluster: a rank can end up with no active route in a layer (every one
    // of the 6 routes owned elsewhere). No evaluator is entered then; the
    // partial is zero and only the all-reduce and the shared expert below
    // contribute. The dense owner still runs it for the shared expert its
    // descriptor carries.
    int cluster_active_routes = -1;
    if (cluster_rt) {
        cluster_active_routes = 0;
        for (int32_t id : selected) {
            if (id >= 0) ++cluster_active_routes;
        }
    }
    const bool skip_local_experts = cluster_rt && !cluster_device_join && cluster_active_routes == 0 &&
        !(dense_owner && desc.has_shared_expert());
    if (skip_local_experts) {
        out.assign((size_t)n_embd * (size_t)n_tokens, 0.0f);
    }
    const bool ok = skip_local_experts || eval_ds4_hybrid(
        backend, hybrid.cpu_backend, cfg, desc, &hybrid,
        hybrid.layers[(size_t)layer], nullptr,
        layer, n_embd, route_width,
        device_ffn_input ? nullptr : normed_host.data(),
        selected.data(), weights.data(),
        n_tokens, out, hot_alloc, cold_alloc,
        expert_compute, expert_layer, telemetry,
        device_ffn_input ? normed : nullptr,
        device_ffn_input ? device_outputs : nullptr,
        &next_routes);
    if (trace_prefill) {
        std::fprintf(stderr,
                     "[deepseek4-prefill-trace] layer=%d expert owners=%s "
                     "wall_ms=%.3f\n",
                     layer, ok ? "ok" : "failed",
                     ds4_elapsed_us(owners_t0, Ds4TimingClock::now()) / 1000.0);
    }
    if (!ok || !cluster_rt || cluster_device_join) return ok;

    // ── Cluster (per-layer path): reduce the routed partial, then add the shared expert ──
    // `out` is the host copy of this rank's routed partial [n_embd, n_tokens]
    // (a cluster rank without the device join never leaves it on the device).
    // The all-reduce stages it through the runtime's device
    // scratch on the backend stream and waits, so the sum is identical on
    // every rank before HC-post consumes it.
    if (out.size() != (size_t) n_embd * (size_t) n_tokens) {
        std::fprintf(stderr,
                     "[deepseek4-cluster] layer %d: routed partial has %zu floats, expected %zu\n",
                     layer, out.size(), (size_t) n_embd * (size_t) n_tokens);
        return false;
    }
    std::string cluster_err;
    const bool keep_sum = dense_owner && sum_on_device;
    if (!ds4_cluster_allreduce_layer_host(
            *cluster_rt, backend, out.data(),
            n_embd, n_tokens, layer, telemetry, &cluster_err, /*read_back=*/!keep_sum)) {
        std::fprintf(stderr, "[deepseek4-cluster] layer %d all-reduce failed: %s\n",
                     layer, cluster_err.c_str());
        return false;
    }
    if (keep_sum) *sum_on_device = true;
    // The dense owner's partial already carried it.
    if (shared_desc.has_shared_expert() && !dense_owner) {
        if (normed_host.empty()) {
            std::fprintf(stderr,
                         "[deepseek4-cluster] layer %d: shared expert needs the host "
                         "normalized activation\n", layer);
            return false;
        }
        const auto shared_t0 = Ds4TimingClock::now();
        std::vector<float> shared_out;
        if (!eval_moe_shared_expert_batched(
                backend, cfg, shared_desc, hybrid.layers[(size_t)layer],
                normed_host.data(), n_tokens, shared_out, &cluster_err)) {
            std::fprintf(stderr, "[deepseek4-cluster] layer %d shared expert failed: %s\n",
                         layer, cluster_err.c_str());
            return false;
        }
        for (size_t i = 0; i < out.size(); ++i) out[i] += shared_out[i];
        if (telemetry) {
            telemetry->ffn_eval_us += ds4_elapsed_us(shared_t0, Ds4TimingClock::now());
        }
    }
    return true;
}

// Exact-order prefill control: retain the layer-major HC/FFN schedule, but run
// the attention subgraph one token at a time. This preserves the q=1 QKV,
// compressor, causal-attention, and output-projection reduction order while
// still allowing the token-independent FFN to use a multi-row ROCMFP graph.
static bool ds4_run_exact_tokenwise_prefill_attention(
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        DeepSeek4LayerCache & lc,
        DeepSeek4LayerCache & comp_lc,
        int il,
        const float * cur,
        int n_tokens,
        int kv_start,
        DeepSeek4AttentionImpl attention_impl,
        std::vector<float> & attn_out_host,
        DeepSeek4CachedLayerAlloc & attn_alloc,
        const Ds4IndexSelectionStore & selection,
        DeepSeek4StepTelemetry * telemetry) {
    if (!backend || !cur || n_tokens <= 1 || kv_start < 0) return false;

    const int n_embd = w.n_embd;
    const size_t lora_extra = ds4_lora_extra_nodes_layer(w, L);
    for (int ti = 0; ti < n_tokens; ++ti) {
        const auto build_t0 = Ds4TimingClock::now();
        ggml_init_params params{};
        params.mem_size = ds4_attn_step_meta_size(1, lora_extra);
        params.mem_buffer = nullptr;
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        if (!ctx) return false;

        ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
        ggml_set_input(inp);
        std::vector<DeepSeek4I32InputBinding> i32_inputs;
        std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
        std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
        std::vector<DeepSeek4F32ArrayBinding> f32_array_inputs;
        ggml_cgraph * gf = ggml_new_graph_custom(
            ctx, ds4_attn_step_graph_size(1, lora_extra), false);
        ggml_tensor * normed = build_rms_norm(ctx, inp, L.attn_norm, w.rms_eps);
        ggml_tensor * store_view = selection.view(ctx, ti, 1);
        ggml_tensor * index_selection = store_view;
        ggml_tensor * attn_out = build_mla_attention(
            ctx, gf, normed, w, L, lc, comp_lc, il, kv_start + ti, 1, nullptr,
            i32_inputs, i32_array_inputs, i64_array_inputs, &f32_array_inputs,
            attention_impl, nullptr, {}, &index_selection);
        ds4_publish_index_selection(ctx, gf, w, il, store_view, index_selection);
        ggml_set_output(attn_out);
        ggml_build_forward_expand(gf, attn_out);

        if (!attn_alloc.valid() || attn_alloc.owner_ctx != w.ctx ||
            attn_alloc.backend != backend) {
            attn_alloc.free();
            attn_alloc.alloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(backend));
            attn_alloc.owner_ctx = w.ctx;
            attn_alloc.backend = backend;
        }
        if (!attn_alloc.alloc || !ggml_gallocr_alloc_graph(attn_alloc.alloc, gf)) {
            std::fprintf(stderr,
                         "[deepseek4] exact prefill attn alloc failed layer %d token %d\n",
                         il, ti);
            ggml_free(ctx);
            return false;
        }
        if (telemetry) {
            telemetry->attn_build_us += ds4_elapsed_us(build_t0, Ds4TimingClock::now());
        }

        ggml_backend_tensor_set(inp, cur + (size_t) ti * n_embd, 0,
                                sizeof(float) * (size_t) n_embd);
        for (const auto & b : i32_inputs) {
            ggml_backend_tensor_set(b.tensor, &b.value, 0, sizeof(b.value));
        }
        for (const auto & b : i32_array_inputs) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                    sizeof(int32_t) * b.values.size());
        }
        for (const auto & b : i64_array_inputs) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                    sizeof(int64_t) * b.values.size());
        }
        for (const auto & b : f32_array_inputs) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                    sizeof(float) * b.values.size());
        }

        const auto compute_t0 = Ds4TimingClock::now();
        const ggml_status status = ggml_backend_graph_compute(backend, gf);
        if (telemetry) {
            telemetry->attn_compute_us += ds4_elapsed_us(
                compute_t0, Ds4TimingClock::now());
        }
        if (status != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr,
                         "[deepseek4] exact prefill attn compute failed layer %d token %d\n",
                         il, ti);
            ggml_free(ctx);
            return false;
        }

        const auto read_t0 = Ds4TimingClock::now();
        ggml_backend_tensor_get(attn_out,
                                attn_out_host.data() + (size_t) ti * n_embd,
                                0, sizeof(float) * (size_t) n_embd);
        if (telemetry) {
            telemetry->attn_read_us += ds4_elapsed_us(read_t0, Ds4TimingClock::now());
        }

        // Publish compressor rows immediately. The next token in this layer
        // must observe a row flushed by the current token, matching the q=1
        // reference when a prefill band crosses a compressor boundary.
        ds4_advance_comp_counters(w, il, lc, kv_start + ti + 1);
        ggml_free(ctx);
    }
    return true;
}

// One layer's attention for a V4.1 verify batch, as one graph. The q/kv
// projections with their RoPE, and the inverse RoPE with the output
// projection, run once over the batch (batch-invariant products, see
// ggml_backend_cuda_set_mmvq_batch_invariant); in between each token runs the
// lane core of the single-token decode graph at its own position, in position
// order, so its ring write, compressor step and attention over the rows
// visible at that position are computed exactly as the decode step for that
// token computes them.
static bool ds4_run_verify_attention(
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        DeepSeek4LayerCache & lc,
        DeepSeek4LayerCache & comp_lc,
        int il,
        const float * cur,
        int n_tokens,
        int kv_start,
        std::vector<float> & attn_out_host,
        DeepSeek4CachedLayerAlloc & attn_alloc,
        Ds4VerifyWindowRows * window_rows,
        const Ds4IndexSelectionStore & selection,
        DeepSeek4StepTelemetry * telemetry) {
    const auto build_t0 = Ds4TimingClock::now();
    const int n_embd = w.n_embd;
    const int ratio = (int) w.compress_ratios[(size_t) il];
    const size_t lora_extra = ds4_lora_extra_nodes_layer(w, L);
    ggml_init_params params{};
    params.mem_size = ds4_attn_step_meta_size(1, lora_extra) * (size_t) n_tokens;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    ggml_cgraph * gf = ggml_new_graph_custom(
        ctx, ds4_attn_step_graph_size(1, lora_extra) * (size_t) n_tokens, false);

    std::vector<DeepSeek4I32InputBinding> i32_inputs;
    std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
    std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
    auto i32_input = [&](int32_t value) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(t);
        i32_array_inputs.push_back({t, {value}});
        return t;
    };
    auto i64_input = [&](int64_t value) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, 1, 1);
        ggml_set_input(t);
        i64_array_inputs.push_back({t, {value}});
        return t;
    };

    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(inp);
    ggml_tensor * normed = build_rms_norm(ctx, inp, L.attn_norm, w.rms_eps);
    ggml_tensor * rope_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(rope_pos);
    {
        std::vector<int32_t> positions((size_t) n_tokens);
        for (int t = 0; t < n_tokens; ++t) positions[(size_t) t] = kv_start + t;
        i32_array_inputs.push_back({rope_pos, std::move(positions)});
    }
    DeepSeek4PreparedProjectedLane batched =
        build_mla_qkv_projection(ctx, normed, w, L, n_tokens);
    build_mla_qkv_rope(ctx, batched, w, ds4_rope_params(w, ratio), n_tokens, rope_pos,
                       /*fuse_q_rope=*/false);

    const bool keep_window_rows =
        window_rows && deepseek4_is_window_state(lc.attn_compressor, ratio);
    ggml_tensor * context = nullptr;
    std::vector<ggml_tensor *> window_kv((size_t) n_tokens, nullptr);
    std::vector<ggml_tensor *> window_score((size_t) n_tokens, nullptr);
    for (int t = 0; t < n_tokens; ++t) {
        const int pos = kv_start + t;
        // Host counters as the decode step at `pos` sees them.
        ds4_advance_comp_counters(w, il, lc, pos);
        DeepSeek4AttentionGraphInputs inputs;
        inputs.rope_pos = ggml_view_1d(ctx, rope_pos, 1, (size_t) t * rope_pos->nb[0]);
        inputs.neg_pos = i32_input(-pos);
        inputs.raw_kv_rows = i64_input(pos % w.n_swa);
        if (ratio > 0) {
            inputs.attn_ape_row = i32_input(pos % ratio);
            inputs.attn_state_rows = i64_input(ratio == 4 ? ratio + pos % ratio : pos % ratio);
            inputs.attn_comp_rows = i64_input(pos / ratio);
            inputs.attn_comp_pos = i32_input(pos + 1 - ratio);
        }
        if (ratio == 4) {
            inputs.index_ape_row = i32_input(pos % ratio);
            inputs.index_state_rows = i64_input(ratio + pos % ratio);
            inputs.index_comp_rows = i64_input(pos / ratio);
            inputs.index_comp_pos = i32_input(pos + 1 - ratio);
        }
        const DeepSeek4PreparedProjectedLane lane_proj =
            ds4_slice_projected_lane(ctx, batched, w, t, inputs.rope_pos);
        ggml_tensor * lane_cur = ggml_view_2d(ctx, normed, n_embd, 1, normed->nb[1],
                                              (size_t) t * normed->nb[1]);
        DeepSeek4MlaLaneBindings lane =
            deepseek4_contiguous_lane_bindings(w, il, lc, comp_lc, pos);
        ggml_tensor * store_view = selection.view(ctx, t, 1);
        ggml_tensor * index_selection = store_view;
        lane.index_selection = &index_selection;
        ggml_tensor * lane_context = nullptr;
        if (!build_mla_attention_lane_core(
                ctx, gf, lane_cur, w, L, lane, il, pos, 1, &inputs,
                i32_inputs, i32_array_inputs, i64_array_inputs,
                /*f32_array_inputs=*/nullptr, DeepSeek4AttentionImpl::Explicit, &lane_proj,
                &lane_context)) {
            ggml_free(ctx);
            return false;
        }
        ds4_publish_index_selection(ctx, gf, w, il, store_view, index_selection);
        ggml_build_forward_expand(gf, lane_context);
        context = context ? ggml_concat(ctx, context, lane_context, 1) : lane_context;
        if (keep_window_rows) {
            // Nodes run in build order, so this copy sees the row this token
            // just wrote and no later token's write.
            auto row = [&](ggml_tensor * state) {
                ggml_tensor * r = ggml_cont(ctx, ggml_view_2d(
                    ctx, state, state->ne[0], 1, state->nb[1],
                    (size_t) (pos % ratio) * state->nb[1]));
                ggml_set_output(r);
                ggml_build_forward_expand(gf, r);
                return r;
            };
            window_kv[(size_t) t] = row(lc.attn_compressor.state_kv);
            window_score[(size_t) t] = row(lc.attn_compressor.state_score);
        }
    }

    ggml_tensor * neg_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(neg_pos);
    {
        std::vector<int32_t> negated((size_t) n_tokens);
        for (int t = 0; t < n_tokens; ++t) negated[(size_t) t] = -(kv_start + t);
        i32_array_inputs.push_back({neg_pos, std::move(negated)});
    }
    const Ds4RopeParams rope = ds4_rope_params(w, ratio);
    context = build_tail_rope_3d(
        ctx, ggml_reshape_3d(ctx, context, w.head_dim, w.n_head, n_tokens), neg_pos,
        w.n_rot, w.head_dim, w.n_head, n_tokens, rope.freq, rope.scale, rope.ext, rope.attn,
        w.rope_yarn_beta_fast, w.rope_yarn_beta_slow, rope.n_ctx_orig);
    // The single-token decode graph never takes the grouped output kernel.
    ggml_tensor * out = build_mla_output_projection(
        ctx, ggml_reshape_2d(ctx, context, (int64_t) w.head_dim * w.n_head, n_tokens),
        w, L, n_tokens, /*allow_grouped=*/false);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    if (!attn_alloc.valid() || attn_alloc.owner_ctx != w.ctx || attn_alloc.backend != backend) {
        attn_alloc.free();
        attn_alloc.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        attn_alloc.owner_ctx = w.ctx;
        attn_alloc.backend = backend;
    }
    if (!attn_alloc.alloc || !ggml_gallocr_alloc_graph(attn_alloc.alloc, gf)) {
        std::fprintf(stderr, "[deepseek4] verify attn graph alloc failed layer %d\n", il);
        ggml_free(ctx);
        return false;
    }
    if (telemetry) telemetry->attn_build_us += ds4_elapsed_us(build_t0, Ds4TimingClock::now());

    // Inputs a lane does not consume (the APE row of a pool without APE, the
    // flush rows of a non-flushing token) are not in the graph.
    ggml_backend_tensor_set(inp, cur, 0, sizeof(float) * (size_t) n_embd * n_tokens);
    for (const auto & b : i32_inputs) {
        if (b.tensor->buffer) ggml_backend_tensor_set(b.tensor, &b.value, 0, sizeof(b.value));
    }
    for (const auto & b : i32_array_inputs) {
        if (b.tensor->buffer) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(int32_t) * b.values.size());
        }
    }
    for (const auto & b : i64_array_inputs) {
        if (b.tensor->buffer) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(int64_t) * b.values.size());
        }
    }
    const auto compute_t0 = Ds4TimingClock::now();
    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (telemetry) telemetry->attn_compute_us += ds4_elapsed_us(compute_t0, Ds4TimingClock::now());
    if (ok) {
        const auto read_t0 = Ds4TimingClock::now();
        ggml_backend_tensor_get(out, attn_out_host.data(), 0,
                                sizeof(float) * (size_t) n_embd * n_tokens);
        if (keep_window_rows) {
            if (window_rows->kv.size() <= (size_t) il) {
                window_rows->kv.resize((size_t) il + 1);
                window_rows->score.resize((size_t) il + 1);
            }
            if (window_rows->kv_dev.size() > (size_t) il) {
                window_rows->kv_dev[(size_t) il].clear();
                window_rows->score_dev[(size_t) il].clear();
            }
            const size_t row_bytes = ggml_nbytes(window_kv[0]);
            window_rows->kv[(size_t) il].resize(row_bytes * (size_t) n_tokens);
            window_rows->score[(size_t) il].resize(row_bytes * (size_t) n_tokens);
            for (int t = 0; t < n_tokens; ++t) {
                ggml_backend_tensor_get(window_kv[(size_t) t],
                                        window_rows->kv[(size_t) il].data() + (size_t) t * row_bytes,
                                        0, row_bytes);
                ggml_backend_tensor_get(window_score[(size_t) t],
                                        window_rows->score[(size_t) il].data() + (size_t) t * row_bytes,
                                        0, row_bytes);
            }
        }
        if (telemetry) telemetry->attn_read_us += ds4_elapsed_us(read_t0, Ds4TimingClock::now());
    }
    ggml_free(ctx);
    ds4_advance_comp_counters(w, il, lc, kv_start + n_tokens);
    return ok;
}

// Layer-major DS4 prefill. Each layer is one GPU graph containing batched HC,
// attention, MoE and HC post-processing. The HC state is kept in two external
// device tensors and ping-ponged between layers, eliminating the two host
// readbacks per layer in the reference implementation. Attention reads a
// snapshot of the previous SWA window plus the current ubatch; only the final
// SWA tail is committed to the persistent ring. The compressor publishes every
// ratio-4/ratio-128 boundary crossed by the ubatch.
//
struct Ds4LayerMajorF32Input {
    ggml_tensor * tensor = nullptr;
    ImmutableGraphInputPool<float>::Values values;
};

struct Ds4LayerMajorCachedLayer {
    void * meta_buffer = nullptr;
    size_t meta_size = 0;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    std::vector<DeepSeek4I32InputBinding> i32_inputs;
    std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
    std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
    std::vector<Ds4LayerMajorF32Input> f32_array_inputs;
    std::vector<ggml_tensor *> allocated_tensors;
    ggml_tensor * hash_ids = nullptr;
    ggml_tensor * logits = nullptr;

    void destroy() {
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
        if (meta_buffer) {
            std::free(meta_buffer);
            meta_buffer = nullptr;
        }
        meta_size = 0;
        gf = nullptr;
        hash_ids = nullptr;
        logits = nullptr;
        i32_inputs.clear();
        i32_array_inputs.clear();
        i64_array_inputs.clear();
        f32_array_inputs.clear();
        allocated_tensors.clear();
    }
};

struct Ds4LayerMajorGraphCache {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    PrefillAttentionMode mode = PrefillAttentionMode::Exact;
    int n_tokens = 0;
    int kv_start = -1;
    bool has_logits = false;
    bool ready = false;
    ggml_context * state_ctx = nullptr;
    ggml_backend_buffer_t state_buf = nullptr;
    ggml_tensor * state_a = nullptr;
    ggml_tensor * state_b = nullptr;
    std::vector<Ds4LayerMajorCachedLayer> layers;
    ImmutableGraphInputPool<float> f32_input_values;

    bool matches(const DeepSeek4Weights & w, ggml_backend_t b,
                 PrefillAttentionMode m, int tokens, int start,
                 bool logits_needed) const {
        return ready && owner_ctx == w.ctx && backend == b && mode == m &&
               n_tokens == tokens && kv_start == start &&
               has_logits == logits_needed &&
               layers.size() == (size_t) w.n_layer;
    }

    void destroy() {
        for (auto & layer : layers) layer.destroy();
        layers.clear();
        f32_input_values.clear();
        if (state_buf) {
            ggml_backend_buffer_free(state_buf);
            state_buf = nullptr;
        }
        if (state_ctx) {
            ggml_free(state_ctx);
            state_ctx = nullptr;
        }
        state_a = nullptr;
        state_b = nullptr;
        owner_ctx = nullptr;
        backend = nullptr;
        mode = PrefillAttentionMode::Exact;
        n_tokens = 0;
        kv_start = -1;
        has_logits = false;
        ready = false;
    }
};

static thread_local std::array<Ds4LayerMajorGraphCache, 1>
    ds4_layer_major_graph_caches;
// A separate gallocr scratch arena per shape consumes several GiB and forces
// the 97-GiB model into managed-memory paging. Every layer executes serially,
// so cached and uncached shapes safely rebind their transient tensors to one
// arena before execution. Retain only the largest/full-chunk topology; tail
// metadata is rebuilt rather than keeping a second long-context graph resident.
static thread_local ggml_gallocr_t ds4_layer_major_shared_alloc = nullptr;
static thread_local const ggml_context * ds4_layer_major_shared_owner = nullptr;
static thread_local ggml_backend_t ds4_layer_major_shared_backend = nullptr;
static thread_local std::vector<uint8_t> ds4_layer_major_meta_arena;
static thread_local const ggml_context * ds4_layer_major_meta_owner = nullptr;

static ggml_gallocr_t ds4_layer_major_get_shared_alloc(
        const DeepSeek4Weights & w,
        ggml_backend_t backend) {
    if (ds4_layer_major_shared_alloc &&
        (ds4_layer_major_shared_owner != w.ctx ||
         ds4_layer_major_shared_backend != backend)) {
        ggml_gallocr_free(ds4_layer_major_shared_alloc);
        ds4_layer_major_shared_alloc = nullptr;
    }
    if (!ds4_layer_major_shared_alloc) {
        ds4_layer_major_shared_alloc = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(backend));
        ds4_layer_major_shared_owner = w.ctx;
        ds4_layer_major_shared_backend = backend;
    }
    return ds4_layer_major_shared_alloc;
}

void deepseek4_release_runtime_graphs(const DeepSeek4Weights & w) {
    const ggml_context * owner = w.ctx;
    if (!owner) {
        return;
    }

    for (auto & cache : ds4_layer_major_graph_caches) {
        if (cache.owner_ctx == owner) {
            cache.destroy();
        }
    }

    if (ds4_layer_major_shared_owner == owner) {
        if (ds4_layer_major_shared_alloc) {
            ggml_gallocr_free(ds4_layer_major_shared_alloc);
            ds4_layer_major_shared_alloc = nullptr;
        }
        ds4_layer_major_shared_owner = nullptr;
        ds4_layer_major_shared_backend = nullptr;
    }
    if (ds4_layer_major_meta_owner == owner) {
        ds4_layer_major_meta_arena.clear();
        ds4_layer_major_meta_arena.shrink_to_fit();
        ds4_layer_major_meta_owner = nullptr;
    }
    if (ds4_hybrid_runtime.owner_ctx == owner) {
        ds4_hybrid_runtime.destroy();
    }
}

// Returns 1 on success, 0 when the optimized path is not applicable, and -1
// after a hard failure.
static int ds4_try_layer_major_prefill(
        DeepSeek4FusedDecodeCache & fc,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        DeepSeek4Cache & cache,
        const std::vector<HcLayerWeightsCpu> & hc_weights,
        const HcWeightsCpu & hc_out_weights,
        const std::vector<HashRoutingTableCpu> & hash_tables,
        std::vector<int32_t> & hash_scratch,
        const float * embed,
        int n_tokens,
        int kv_start,
        std::vector<float> * out_logits,
        const int32_t * token_ids,
        Ds4VerifyHooks * verify_hooks,
        DeepSeek4StepTelemetry * telemetry,
        vision::ImageSpanView image_spans = {}) {
    if (!backend || !embed || n_tokens <= 4 ||
        n_tokens > DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS ||
        kv_start < 0 || w.moe_hybrid) {
        return 0;
    }
    // Image batches carry their own attention mask and per-token expert
    // selection, so their graphs are built fresh and never cached.
    const bool image_batch = image_spans.size != 0;
    if (cache.prefill_mode == PrefillAttentionMode::Exact) return 0;
    // Layer-major prefill returns only the final-position logits. DSpark's
    // per-layer feature capture is supported below, but verifier requests for
    // every position's logits/argmax must retain the generic path.
    if (verify_hooks &&
        (verify_hooks->all_logits_out || verify_hooks->argmax_out ||
         verify_hooks->prefer_argmax_only)) {
        return 0;
    }
    if (!ds4_backend_is_gpu(backend) || !hc_out_weights.loaded ||
        hc_out_weights.scale_data.empty() || !w.output_hc_fn ||
        !w.output_hc_base) {
        return 0;
    }
    for (int il = 0; il < w.n_layer; ++il) {
        const HcLayerWeightsCpu & hlw = hc_weights[(size_t) il];
        const DeepSeek4Layer & L = w.layers[(size_t) il];
        if (!hlw.attn.loaded || hlw.attn.scale_data.size() < 3 ||
            !hlw.ffn.loaded || hlw.ffn.scale_data.size() < 3 ||
            !L.hc_attn_base || !L.hc_ffn_base) {
            return 0;
        }
    }

    if (fc.owner_ctx != w.ctx || fc.backend != backend) {
        fc.destroy();
        fc.owner_ctx = w.ctx;
        fc.backend = backend;
    }
    if (!ds4_fused_ensure_fn_mirrors(fc, backend, w, hc_weights,
                                      hc_out_weights)) {
        std::fprintf(stderr,
                     "[deepseek4-prefill] failed to create HC weight mirrors\n");
        return -1;
    }

    const int n_embd = w.n_embd;
    const int n_hc = w.n_hc;
    const int64_t hc_dim = (int64_t) n_embd * n_hc;
    const int64_t mix_dim = 2 * (int64_t) n_hc + (int64_t) n_hc * n_hc;
    const int next_pos = kv_start + n_tokens;

    const std::vector<int> * capture_layer_ids =
        verify_hooks ? verify_hooks->capture_layer_ids : nullptr;
    std::vector<float> * capture_out =
        verify_hooks ? verify_hooks->capture_out : nullptr;
    const bool capture_enabled = capture_layer_ids && capture_out &&
                                 !capture_layer_ids->empty();
    const int capture_begin = verify_hooks
        ? std::clamp(verify_hooks->capture_token_begin, 0, n_tokens) : 0;
    const int requested_capture_end =
        verify_hooks && verify_hooks->capture_token_end >= 0
            ? verify_hooks->capture_token_end : n_tokens;
    const int capture_end = std::clamp(
        requested_capture_end, capture_begin, n_tokens);
    const int capture_tokens = capture_end - capture_begin;
    std::vector<float> capture_hc_state;
    if (capture_out) {
        capture_out->clear();
    }
    if (capture_enabled) {
        capture_out->assign(
            (size_t) n_tokens * capture_layer_ids->size() * n_embd, 0.0f);
        capture_hc_state.resize((size_t) hc_dim * capture_tokens);
    }
    const auto capture_layer = [&](int layer, ggml_tensor * state) {
        if (!capture_enabled || capture_tokens <= 0 || !state) return;
        const auto first = std::find(capture_layer_ids->begin(),
                                     capture_layer_ids->end(), layer);
        if (first == capture_layer_ids->end()) return;

        const auto read_t0 = Ds4TimingClock::now();
        const size_t capture_offset =
            (size_t) capture_begin * hc_dim * sizeof(float);
        ggml_backend_tensor_get(state, capture_hc_state.data(), capture_offset,
                                sizeof(float) * capture_hc_state.size());
        if (telemetry) {
            telemetry->full_graph_read_us += ds4_elapsed_us(
                read_t0, Ds4TimingClock::now());
        }

        const size_t n_capture = capture_layer_ids->size();
        for (size_t ci = 0; ci < n_capture; ++ci) {
            if ((*capture_layer_ids)[ci] != layer) continue;
            for (int t = capture_begin; t < capture_end; ++t) {
                float * dst = capture_out->data() +
                    ((size_t) t * n_capture + ci) * n_embd;
                const float * src = capture_hc_state.data() +
                    (size_t) (t - capture_begin) * hc_dim;
                for (int d = 0; d < n_embd; ++d) {
                    float sum = 0.0f;
                    for (int h = 0; h < n_hc; ++h) {
                        sum += src[(size_t) h * n_embd + d];
                    }
                    dst[d] = sum / (float) n_hc;
                }
            }
        }
    };

    Ds4LayerMajorGraphCache * graph_cache = nullptr;
    bool cache_hit = false;
    bool cache_build = false;
    const bool logits_needed = out_logits != nullptr;
    // A position-zero topology can accelerate repeated short requests, but it
    // is never reusable by later chunks because every graph binds kv_start.
    // Retaining its per-layer metadata and ping-pong state into long-context
    // growth costs several GiB without producing a cache hit. Keep the short
    // request win, then retire it before the first chunk beyond 32K.
    constexpr int layer_major_cache_context_limit = 32768;
    const bool cache_context_ok =
        token_ids && next_pos <= layer_major_cache_context_limit;
    const bool allow_graph_cache = cache_context_ok && !image_batch;
    if (!cache_context_ok) {
        for (auto & candidate : ds4_layer_major_graph_caches) {
            if (candidate.owner_ctx == w.ctx && candidate.backend == backend) {
                candidate.destroy();
                std::fprintf(stderr,
                             "[deepseek4-prefill] released position-zero "
                             "graph cache before long context at pos=%d\n",
                             kv_start);
            }
        }
    }
    if (allow_graph_cache) {
        for (auto & candidate : ds4_layer_major_graph_caches) {
            if (candidate.matches(w, backend, cache.prefill_mode,
                                  n_tokens, kv_start, logits_needed)) {
                graph_cache = &candidate;
                cache_hit = true;
                break;
            }
        }
        if (!graph_cache) {
            auto & candidate = ds4_layer_major_graph_caches.front();
            // Do not evict a full/larger chunk for an equal-size graph at a
            // later position or for a short tail. Both execute with the shared
            // scratch arena below, but only the dominant topology stays cached.
            const bool same_owner = candidate.owner_ctx == w.ctx &&
                                    candidate.backend == backend &&
                                    candidate.mode == cache.prefill_mode;
            // Terminal chunks need logits but should not evict the dominant
            // reusable no-logits topology retained for bulk prefill.
            const bool can_cache_dominant = !logits_needed;
            if (can_cache_dominant && (!candidate.ready || !same_owner ||
                n_tokens > candidate.n_tokens)) {
                graph_cache = &candidate;
                graph_cache->destroy();
                graph_cache->owner_ctx = w.ctx;
                graph_cache->backend = backend;
                graph_cache->mode = cache.prefill_mode;
                graph_cache->n_tokens = n_tokens;
                graph_cache->kv_start = kv_start;
                graph_cache->has_logits = false;
                graph_cache->layers.resize((size_t) w.n_layer);
                cache_build = true;
            }
        }
    }

    // Persistent ping-pong state lives outside the per-layer gallocr arena.
    ggml_context * state_ctx = cache_hit ? graph_cache->state_ctx : nullptr;
    ggml_tensor * state_a = cache_hit ? graph_cache->state_a : nullptr;
    ggml_tensor * state_b = cache_hit ? graph_cache->state_b : nullptr;
    ggml_backend_buffer_t state_buf = cache_hit ? graph_cache->state_buf : nullptr;
    if (!cache_hit) {
        ggml_init_params state_params{};
        state_params.mem_size = 4 * ggml_tensor_overhead() + 4096;
        state_params.no_alloc = true;
        state_ctx = ggml_init(state_params);
        if (!state_ctx) {
            if (cache_build) graph_cache->destroy();
            return -1;
        }
        state_a = ggml_new_tensor_2d(state_ctx, GGML_TYPE_F32,
                                     hc_dim, n_tokens);
        state_b = ggml_new_tensor_2d(state_ctx, GGML_TYPE_F32,
                                     hc_dim, n_tokens);
        state_buf = ggml_backend_alloc_ctx_tensors(state_ctx, backend);
        if (!state_buf) {
            ggml_free(state_ctx);
            if (cache_build) graph_cache->destroy();
            return -1;
        }
        if (cache_build) {
            graph_cache->state_ctx = state_ctx;
            graph_cache->state_a = state_a;
            graph_cache->state_b = state_b;
            graph_cache->state_buf = state_buf;
        }
    }

    std::vector<float> initial((size_t) hc_dim * n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < n_hc; ++h) {
            std::memcpy(initial.data() + (size_t) t * hc_dim +
                            (size_t) h * n_embd,
                        embed + (size_t) t * n_embd,
                        sizeof(float) * (size_t) n_embd);
        }
    }
    ggml_backend_tensor_set(state_a, initial.data(), 0,
                            sizeof(float) * initial.size());
    initial.clear();
    initial.shrink_to_fit();

    ggml_gallocr_t alloc = ds4_layer_major_get_shared_alloc(w, backend);
    if (!alloc) {
        if (cache_build) {
            graph_cache->destroy();
        } else {
            ggml_backend_buffer_free(state_buf);
            ggml_free(state_ctx);
        }
        return -1;
    }
    const size_t lora_extra_all = lora_extra_graph_nodes(w.lora.get()) * 2;
    const size_t meta_bytes = 160u * 1024 * 1024 +
                              lora_extra_all * ggml_tensor_overhead() * 4;
    if (ds4_layer_major_meta_owner != w.ctx) {
        ds4_layer_major_meta_arena.clear();
        ds4_layer_major_meta_arena.shrink_to_fit();
        ds4_layer_major_meta_owner = w.ctx;
    }
    if (!graph_cache && ds4_layer_major_meta_arena.size() < meta_bytes) {
        ds4_layer_major_meta_arena.resize(meta_bytes);
    }

    auto fail = [&](const char * what, int il) {
        std::fprintf(stderr, "[deepseek4-prefill] %s at layer %d\n", what, il);
        if (graph_cache) {
            graph_cache->destroy();
        } else {
            ggml_backend_buffer_free(state_buf);
            ggml_free(state_ctx);
        }
        return -1;
    };

    if (cache_hit) {
        for (int il = 0; il < w.n_layer; ++il) {
            Ds4LayerMajorCachedLayer & layer =
                graph_cache->layers[(size_t) il];
            for (ggml_tensor * tensor : layer.allocated_tensors) {
                tensor->data = nullptr;
                tensor->buffer = nullptr;
            }
            const auto alloc_t0 = Ds4TimingClock::now();
            if (!layer.ctx || !layer.gf ||
                !ggml_gallocr_alloc_graph(alloc, layer.gf)) {
                return fail("cached scratch allocation failed", il);
            }
            if (telemetry) {
                telemetry->full_graph_build_us += ds4_elapsed_us(
                    alloc_t0, Ds4TimingClock::now());
            }
            for (const auto & b : layer.i32_inputs) {
                ggml_backend_tensor_set(b.tensor, &b.value, 0,
                                        sizeof(b.value));
            }
            for (const auto & b : layer.i32_array_inputs) {
                ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                        sizeof(int32_t) * b.values.size());
            }
            for (const auto & b : layer.i64_array_inputs) {
                ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                        sizeof(int64_t) * b.values.size());
            }
            for (const auto & b : layer.f32_array_inputs) {
                ggml_backend_tensor_set(b.tensor, b.values->data(), 0,
                                        sizeof(float) * b.values->size());
            }
            if (layer.hash_ids) {
                const int n_used = w.n_expert_used;
                hash_scratch.resize((size_t) n_used * n_tokens);
                const auto & table = hash_tables[(size_t) il].ids;
                for (int t = 0; t < n_tokens; ++t) {
                    std::memcpy(
                        hash_scratch.data() + (size_t) t * n_used,
                        table.data() + (size_t) token_ids[t] * n_used,
                        sizeof(int32_t) * (size_t) n_used);
                }
                ggml_backend_tensor_set(
                    layer.hash_ids, hash_scratch.data(), 0,
                    sizeof(int32_t) * hash_scratch.size());
            }

            const auto compute_t0 = Ds4TimingClock::now();
            if (ggml_backend_graph_compute(backend, layer.gf) !=
                GGML_STATUS_SUCCESS) {
                return fail("cached compute failed", il);
            }
            if (telemetry) {
                telemetry->full_graph_compute_us += ds4_elapsed_us(
                    compute_t0, Ds4TimingClock::now());
            }
            capture_layer(il, (il & 1) == 0 ? state_b : state_a);
            if (layer.logits && out_logits) {
                out_logits->resize((size_t) w.n_vocab);
                ggml_backend_tensor_get(
                    layer.logits, out_logits->data(), 0,
                    sizeof(float) * (size_t) w.n_vocab);
            }

            ds4_advance_comp_counters(w, cache, il, next_pos);
        }
        cache.cur_pos = next_pos;
        return (out_logits && out_logits->empty()) ? -1 : 1;
    }

    ggml_tensor * state_in = state_a;
    ggml_tensor * state_out = state_b;
    for (int il = 0; il < w.n_layer; ++il) {
        const auto build_t0 = Ds4TimingClock::now();
        Ds4LayerMajorCachedLayer * cached_layer = cache_build
            ? &graph_cache->layers[(size_t) il] : nullptr;
        ggml_init_params params{};
        if (cached_layer) {
            cached_layer->meta_size = meta_bytes;
            cached_layer->meta_buffer = std::malloc(meta_bytes);
            if (!cached_layer->meta_buffer) {
                return fail("cached metadata allocation failed", il);
            }
            params.mem_size = cached_layer->meta_size;
            params.mem_buffer = cached_layer->meta_buffer;
        } else {
            params.mem_size = ds4_layer_major_meta_arena.size();
            params.mem_buffer = ds4_layer_major_meta_arena.data();
        }
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        if (!ctx) return fail("metadata allocation failed", il);
        if (cached_layer) cached_layer->ctx = ctx;
        const size_t layer_lora_extra =
            ds4_lora_extra_nodes_layer(w, w.layers[(size_t) il]) +
            ((out_logits && il + 1 == w.n_layer)
                ? lora_extra_graph_nodes_for(w.lora.get(), w.output) : 0);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 65536 + layer_lora_extra, false);
        if (!gf) {
            if (!cached_layer) ggml_free(ctx);
            return fail("graph allocation failed", il);
        }
        if (cached_layer) cached_layer->gf = gf;

        const DeepSeek4Layer & L = w.layers[(size_t) il];
        DeepSeek4LayerCache & lc = cache.layers[(size_t) il];
        DeepSeek4LayerCache & comp_lc = ds4_comp_cache(cache, w, il);
        const HcLayerWeightsCpu & hlw = hc_weights[(size_t) il];

        // HC pre -> batched attention.
        ggml_tensor * norm_hc = ggml_rms_norm(ctx, state_in, w.hc_eps);
        ggml_tensor * mix_attn = ggml_mul_mat(ctx,
            fc.fn_attn_f16[(size_t) il], norm_hc);
        mix_attn = ggml_reshape_2d(ctx, mix_attn, mix_dim, n_tokens);
        ggml_tensor * attn_base = ds4_fused_hc_base_f32(ctx,
                                                        L.hc_attn_base);
        ggml_tensor * pre_attn = ggml_ds4_hc_pre(
            ctx, mix_attn, attn_base, state_in, n_hc,
            w.n_hc_sinkhorn_iter, hlw.attn.scale_data[0],
            hlw.attn.scale_data[1], hlw.attn.scale_data[2]);
        ggml_tensor * attn_in = ggml_view_2d(ctx, pre_attn, n_embd,
                                             n_tokens, pre_attn->nb[1], 0);
        ggml_tensor * split_attn = ggml_view_2d(
            ctx, pre_attn, mix_dim, n_tokens, pre_attn->nb[1],
            (size_t) n_embd * sizeof(float));

        std::vector<DeepSeek4I32InputBinding> i32_inputs;
        std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
        std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
        std::vector<DeepSeek4F32ArrayBinding> f32_array_inputs;
        ggml_tensor * attn_normed = build_rms_norm(ctx, attn_in,
                                                   L.attn_norm, w.rms_eps);
        const DeepSeek4AttentionImpl attention_impl =
            cache.prefill_mode == PrefillAttentionMode::Sparse
                ? DeepSeek4AttentionImpl::SparseFlash
                : DeepSeek4AttentionImpl::DenseFlash;
        ggml_tensor * attn_out = build_mla_attention(
            ctx, gf, attn_normed, w, L, lc, comp_lc, il, kv_start, n_tokens,
            nullptr, i32_inputs, i32_array_inputs, i64_array_inputs,
            &f32_array_inputs, attention_impl,
            /*boundary_checkpoint=*/nullptr, image_spans);
        if (!attn_out) {
            if (!cached_layer) ggml_free(ctx);
            return fail("attention graph build failed", il);
        }
        ggml_tensor * hc_after_attn = ggml_ds4_hc_post(
            ctx, state_in, attn_out, split_attn, n_hc);

        // HC pre -> batched MoE.
        norm_hc = ggml_rms_norm(ctx, hc_after_attn, w.hc_eps);
        ggml_tensor * mix_ffn = ggml_mul_mat(ctx,
            fc.fn_ffn_f16[(size_t) il], norm_hc);
        mix_ffn = ggml_reshape_2d(ctx, mix_ffn, mix_dim, n_tokens);
        ggml_tensor * ffn_base = ds4_fused_hc_base_f32(ctx, L.hc_ffn_base);
        ggml_tensor * pre_ffn = ggml_ds4_hc_pre(
            ctx, mix_ffn, ffn_base, hc_after_attn, n_hc,
            w.n_hc_sinkhorn_iter, hlw.ffn.scale_data[0],
            hlw.ffn.scale_data[1], hlw.ffn.scale_data[2]);
        ggml_tensor * ffn_in = ggml_view_2d(ctx, pre_ffn, n_embd,
                                            n_tokens, pre_ffn->nb[1], 0);
        ggml_tensor * split_ffn = ggml_view_2d(
            ctx, pre_ffn, mix_dim, n_tokens, pre_ffn->nb[1],
            (size_t) n_embd * sizeof(float));
        ggml_tensor * ffn_normed = build_rms_norm(ctx, ffn_in,
                                                  L.ffn_norm, w.rms_eps);
        ggml_tensor * hash_ids = nullptr;
        ggml_tensor * selection_bias = nullptr;
        ggml_tensor * ffn_out = nullptr;
        const bool hash_routed = il < w.n_hash_layer && L.ffn_gate_tid2eid &&
                                 token_ids && hash_tables[(size_t) il].loaded;
        if (image_batch) {
            // One mechanism for every layer: top-k over probs + a per-token bias.
            if (!L.ffn_gate_bias_vl) {
                if (!cached_layer) ggml_free(ctx);
                return fail("image batch without an image router bias", il);
            }
            selection_bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_expert, n_tokens);
            ggml_set_input(selection_bias);
            ffn_out = build_moe_ffn(ctx, ffn_normed, w, L, il, n_tokens, selection_bias);
        } else if (hash_routed) {
            hash_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,
                                          w.n_expert_used, n_tokens);
            ggml_set_input(hash_ids);
            ffn_out = ds4_build_hash_routed_ffn(
                ctx, w, L, ffn_normed, hash_ids, n_tokens);
        } else {
            ffn_out = build_moe_ffn(ctx, ffn_normed, w, L, il, n_tokens);
        }
        if (!ffn_out) {
            if (!cached_layer) ggml_free(ctx);
            return fail("FFN graph build failed", il);
        }
        ggml_tensor * hc_next = ggml_ds4_hc_post(
            ctx, hc_after_attn, ffn_out, split_ffn, n_hc);

        // Persist HC state for the next layer before this layer's gallocr
        // scratch buffer is reused.
        ggml_tensor * state_copy = ggml_cpy(ctx, hc_next, state_out);
        ggml_set_output(state_copy);
        ggml_build_forward_expand(gf, state_copy);

        ggml_tensor * logits = nullptr;
        if (out_logits && il + 1 == w.n_layer) {
            ggml_tensor * last_hc = ggml_view_2d(
                ctx, hc_next, hc_dim, 1, hc_next->nb[1],
                (size_t) (n_tokens - 1) * hc_next->nb[1]);
            last_hc = ggml_reshape_1d(ctx, last_hc, hc_dim);
            ggml_tensor * out_hc_norm = ggml_rms_norm(ctx, last_hc, w.hc_eps);
            ggml_tensor * out_mix = ggml_mul_mat(ctx, fc.fn_out_f16,
                                                  out_hc_norm);
            out_mix = ggml_reshape_1d(ctx, out_mix, n_hc);
            ggml_tensor * out_base = ds4_fused_hc_base_f32(ctx,
                                                           w.output_hc_base);
            ggml_tensor * final_embd = ggml_ds4_hc_out(
                ctx, out_mix, out_base, last_hc, n_hc,
                hc_out_weights.scale_data[0]);
            ggml_tensor * final_2d = ggml_reshape_2d(ctx, final_embd,
                                                     n_embd, 1);
            ggml_tensor * out_normed = build_rms_norm(ctx, final_2d,
                                                       w.out_norm, w.rms_eps);
            logits = lora_mul_mat(ctx, w.lora.get(), w.output, out_normed);
            ggml_set_output(logits);
            ggml_build_forward_expand(gf, logits);
        }

        if (cached_layer) {
            auto remember_unallocated = [&](ggml_tensor * tensor) {
                if (tensor && tensor->data == nullptr &&
                    tensor->buffer == nullptr) {
                    cached_layer->allocated_tensors.push_back(tensor);
                }
            };
            const int n_graph_nodes = ggml_graph_n_nodes(gf);
            for (int i = 0; i < n_graph_nodes; ++i) {
                ggml_tensor * node = ggml_graph_node(gf, i);
                remember_unallocated(node);
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    remember_unallocated(node->src[j]);
                }
            }
            auto & tensors = cached_layer->allocated_tensors;
            std::sort(tensors.begin(), tensors.end());
            tensors.erase(std::unique(tensors.begin(), tensors.end()),
                          tensors.end());
        }
        if (!ggml_gallocr_alloc_graph(alloc, gf)) {
            if (!cached_layer) ggml_free(ctx);
            return fail("scratch allocation failed", il);
        }
        for (const auto & b : i32_inputs) {
            ggml_backend_tensor_set(b.tensor, &b.value, 0, sizeof(b.value));
        }
        for (const auto & b : i32_array_inputs) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                    sizeof(int32_t) * b.values.size());
        }
        for (const auto & b : i64_array_inputs) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                    sizeof(int64_t) * b.values.size());
        }
        for (const auto & b : f32_array_inputs) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                    sizeof(float) * b.values.size());
        }
        if (hash_ids) {
            const int n_used = w.n_expert_used;
            hash_scratch.resize((size_t) n_used * n_tokens);
            const auto & table = hash_tables[(size_t) il].ids;
            for (int t = 0; t < n_tokens; ++t) {
                std::memcpy(hash_scratch.data() + (size_t) t * n_used,
                            table.data() + (size_t) token_ids[t] * n_used,
                            sizeof(int32_t) * (size_t) n_used);
            }
            ggml_backend_tensor_set(hash_ids, hash_scratch.data(), 0,
                                    sizeof(int32_t) * hash_scratch.size());
        }
        if (selection_bias) {
            // Image rows: the image router bias. Text rows: the layer's usual
            // bias, or for a hash-routed layer a large bias on exactly the
            // experts its table names, so top-k returns that set.
            constexpr float HASH_PICK = 1.0e4f;
            const size_t n_expert = (size_t) w.n_expert;
            std::vector<float> image_bias(n_expert), text_bias(n_expert, 0.0f);
            ggml_backend_tensor_get(L.ffn_gate_bias_vl, image_bias.data(), 0, sizeof(float) * n_expert);
            if (!hash_routed && L.ffn_exp_probs_b) {
                ggml_backend_tensor_get(L.ffn_exp_probs_b, text_bias.data(), 0, sizeof(float) * n_expert);
            }
            std::vector<float> bias(n_expert * (size_t) n_tokens);
            for (int t = 0; t < n_tokens; ++t) {
                float * row = bias.data() + (size_t) t * n_expert;
                if (vision::image_block_at(image_spans, uint64_t(kv_start) + uint64_t(t))) {
                    std::copy(image_bias.begin(), image_bias.end(), row);
                    continue;
                }
                std::copy(text_bias.begin(), text_bias.end(), row);
                if (hash_routed) {
                    const int32_t * picks = hash_tables[(size_t) il].ids.data() +
                        (size_t) token_ids[t] * (size_t) w.n_expert_used;
                    for (int k = 0; k < w.n_expert_used; ++k) row[picks[k]] = HASH_PICK;
                }
            }
            ggml_backend_tensor_set(selection_bias, bias.data(), 0, sizeof(float) * bias.size());
        }
        if (telemetry) {
            telemetry->full_graph_build_us += ds4_elapsed_us(
                build_t0, Ds4TimingClock::now());
        }

        const auto compute_t0 = Ds4TimingClock::now();
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            if (!cached_layer) ggml_free(ctx);
            return fail("compute failed", il);
        }
        if (telemetry) {
            telemetry->full_graph_compute_us += ds4_elapsed_us(
                compute_t0, Ds4TimingClock::now());
        }

        capture_layer(il, state_out);

        if (logits && out_logits) {
            out_logits->resize((size_t) w.n_vocab);
            ggml_backend_tensor_get(logits, out_logits->data(), 0,
                                    sizeof(float) * (size_t) w.n_vocab);
        }

        ds4_advance_comp_counters(w, il, lc, next_pos);
        if (cached_layer) {
            cached_layer->i32_inputs = std::move(i32_inputs);
            cached_layer->i32_array_inputs = std::move(i32_array_inputs);
            cached_layer->i64_array_inputs = std::move(i64_array_inputs);
            // Dense/ratio-128 layers often have byte-identical causal masks.
            // Retaining one quadratic host array per layer costs several GiB
            // at wide chunks, even though GPU scratch is already shared.
            // Share only identical immutable values; tensors remain per-layer.
            for (auto & b : f32_array_inputs) {
                cached_layer->f32_array_inputs.push_back({
                    b.tensor, graph_cache->f32_input_values.intern(std::move(b.values))});
            }
            cached_layer->hash_ids = hash_ids;
            cached_layer->logits = logits;
        } else {
            ggml_free(ctx);
        }
        std::swap(state_in, state_out);
    }

    if (cache_build) {
        graph_cache->ready = true;
    } else {
        ggml_backend_buffer_free(state_buf);
        ggml_free(state_ctx);
    }
    cache.cur_pos = next_pos;
    return (out_logits && out_logits->empty()) ? -1 : 1;
}


static bool initialize_layer_range_cache(
        DeepSeek4LayerRangeCache & runtime, ggml_backend_t backend, int device,
        const DeepSeek4Weights & w, int layer_begin, int layer_end, bool owns_output);

DeepSeek4PrefillPass::~DeepSeek4PrefillPass() { release(); }

void DeepSeek4PrefillPass::release() {
    if (state_buf_) { ggml_backend_buffer_free(state_buf_); state_buf_ = nullptr; }
    if (state_ctx_) { ggml_free(state_ctx_); state_ctx_ = nullptr; }
    state_in_ = state_out_ = nullptr;
}

bool DeepSeek4PrefillPass::begin(ggml_backend_t backend, int device, const DeepSeek4Weights & w,
                                 const std::vector<DeepSeek4PrefillSeq> & seqs, std::string & error) {
    release();
    w_ = nullptr;
    const auto fail_early = [&](const char * why) { error = why; return false; };
    if (!backend || seqs.empty() || w.moe_hybrid || !ds4_backend_is_gpu(backend))
        return fail_early("shared prefill needs a full model on one GPU");
    // The pass applies V4's plain pre-mix and no Engram: a V4.1 model stages
    // through the single-request sparse prefill instead.
    if (w.hc_staggered_pre || w.engram_runtime)
        return fail_early("shared prefill does not implement the staggered pre-mix or Engram");
    int total = 0;
    for (const auto & s : seqs) {
        if (!s.cache || !s.embed || !s.token_ids || s.n_tokens < DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS || s.kv_start < 0 ||
            s.cache->prefill_mode == PrefillAttentionMode::Exact ||
            s.kv_start + s.n_tokens > s.cache->max_ctx)
            return fail_early("invalid shared prefill sequence");
        total += s.n_tokens;
    }
    if (total > DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS) return fail_early("shared prefill exceeds the pass size");

    // Runtime (HC weights, hash tables, HC mirrors) from the first cache.
    DeepSeek4Cache & owner = *seqs.front().cache;
    if (!owner.layer_range_cache) owner.layer_range_cache = new DeepSeek4LayerRangeCache();
    DeepSeek4LayerRangeCache & runtime = *owner.layer_range_cache;
    if (!runtime.matches(w, backend, device, 0, w.n_layer, true) &&
        !initialize_layer_range_cache(runtime, backend, device, w, 0, w.n_layer, true))
        return fail_early("layer runtime initialization failed");
    auto & fc = runtime.fused_decode_graph_cache;
    if (fc.owner_ctx != w.ctx || fc.backend != backend) {
        fc.destroy(); fc.owner_ctx = w.ctx; fc.backend = backend;
    }
    if (!ds4_fused_ensure_fn_mirrors(fc, backend, w, runtime.hc_layer_weights, runtime.hc_output_weights))
        return fail_early("HC weight mirrors failed");

    const int n_embd = w.n_embd, n_hc = w.n_hc;
    const int64_t hc_dim = (int64_t) n_embd * n_hc;

    // Row offsets, concatenated ids and "is image row" flags for the pass.
    offset_.assign(seqs.size(), 0);
    ids_.assign((size_t) total, 0);
    image_row_.assign((size_t) total, 0);
    any_image_ = false;
    for (size_t k = 0, off = 0; k < seqs.size(); off += (size_t) seqs[k].n_tokens, ++k) {
        offset_[k] = (int) off;
        std::copy_n(seqs[k].token_ids, seqs[k].n_tokens, ids_.begin() + (ptrdiff_t) off);
        for (int t = 0; t < seqs[k].n_tokens; ++t) {
            if (vision::image_block_at(seqs[k].image_spans, uint64_t(seqs[k].kv_start + t))) {
                image_row_[off + (size_t) t] = 1;
                any_image_ = true;
            }
        }
    }

    ggml_init_params state_params{};
    state_params.mem_size = 4 * ggml_tensor_overhead() + 4096;
    state_params.no_alloc = true;
    state_ctx_ = ggml_init(state_params);
    if (!state_ctx_) return fail_early("state context failed");
    state_in_ = ggml_new_tensor_2d(state_ctx_, GGML_TYPE_F32, hc_dim, total);
    state_out_ = ggml_new_tensor_2d(state_ctx_, GGML_TYPE_F32, hc_dim, total);
    state_buf_ = ggml_backend_alloc_ctx_tensors(state_ctx_, backend);
    if (!state_buf_) { release(); return fail_early("state allocation failed"); }
    {
        std::vector<float> initial((size_t) hc_dim * total);
        for (size_t k = 0; k < seqs.size(); ++k) {
            for (int t = 0; t < seqs[k].n_tokens; ++t) {
                float * dst = initial.data() + (size_t) (offset_[k] + t) * hc_dim;
                for (int h = 0; h < n_hc; ++h) {
                    std::memcpy(dst + (size_t) h * n_embd, seqs[k].embed + (size_t) t * n_embd,
                                sizeof(float) * (size_t) n_embd);
                }
            }
        }
        ggml_backend_tensor_set(state_in_, initial.data(), 0, sizeof(float) * initial.size());
    }
    backend_ = backend;
    seqs_ = seqs;
    for (auto & s : seqs_) s.embed = nullptr;  // read above only
    total_ = total;
    next_layer_ = 0;
    w_ = &w;
    return true;
}

bool DeepSeek4PrefillPass::run_layers(int count, std::string & error) {
    if (!w_ || !state_buf_ || done() || count <= 0) {
        error = "no shared prefill pass to run";
        return false;
    }
    const DeepSeek4Weights & w = *w_;
    ggml_backend_t backend = backend_;
    const int total = total_;
    DeepSeek4LayerRangeCache & runtime = *seqs_.front().cache->layer_range_cache;
    auto & fc = runtime.fused_decode_graph_cache;
    const auto & hc_weights = runtime.hc_layer_weights;
    const auto & hash_tables = runtime.hash_routing_tables;
    const int n_embd = w.n_embd, n_hc = w.n_hc;
    const int64_t mix_dim = 2 * (int64_t) n_hc + (int64_t) n_hc * n_hc;

    ggml_gallocr_t alloc = ds4_layer_major_get_shared_alloc(w, backend);
    const size_t lora_extra_all = lora_extra_graph_nodes(w.lora.get()) * 2;
    const size_t meta_bytes = 160u * 1024 * 1024 +
                              lora_extra_all * ggml_tensor_overhead() * 4;
    if (ds4_layer_major_meta_owner != w.ctx) {
        ds4_layer_major_meta_arena.clear();
        ds4_layer_major_meta_arena.shrink_to_fit();
        ds4_layer_major_meta_owner = w.ctx;
    }
    if (ds4_layer_major_meta_arena.size() < meta_bytes) ds4_layer_major_meta_arena.resize(meta_bytes);
    // A failed layer leaves the caches partly advanced: the pass is over.
    auto fail = [&](const char * what, int il) {
        std::fprintf(stderr, "[deepseek4-prefill-multi] %s at layer %d\n", what, il);
        release();
        next_layer_ = w.n_layer;
        error = what;
        return false;
    };
    if (!alloc) return fail("shared allocator unavailable", -1);

    std::vector<int32_t> hash_scratch;
    const int layer_end = std::min(w.n_layer, next_layer_ + count);
    for (int il = next_layer_; il < layer_end; ++il) {
        ggml_init_params params{};
        params.mem_size = ds4_layer_major_meta_arena.size();
        params.mem_buffer = ds4_layer_major_meta_arena.data();
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        if (!ctx) return fail("metadata allocation failed", il);
        const DeepSeek4Layer & L = w.layers[(size_t) il];
        const size_t layer_lora_extra =
            ds4_lora_extra_nodes_layer(w, L) * std::max<size_t>(1, seqs_.size());
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 65536 + layer_lora_extra, false);
        const HcLayerWeightsCpu & hlw = hc_weights[(size_t) il];

        // HC pre over every row of every sequence.
        ggml_tensor * norm_hc = ggml_rms_norm(ctx, state_in_, w.hc_eps);
        ggml_tensor * mix_attn = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, fc.fn_attn_f16[(size_t) il], norm_hc),
                                                 mix_dim, total);
        ggml_tensor * pre_attn = ggml_ds4_hc_pre(
            ctx, mix_attn, ds4_fused_hc_base_f32(ctx, L.hc_attn_base), state_in_, n_hc,
            w.n_hc_sinkhorn_iter, hlw.attn.scale_data[0], hlw.attn.scale_data[1], hlw.attn.scale_data[2]);
        ggml_tensor * attn_in = ggml_view_2d(ctx, pre_attn, n_embd, total, pre_attn->nb[1], 0);
        ggml_tensor * split_attn = ggml_view_2d(ctx, pre_attn, mix_dim, total, pre_attn->nb[1],
                                                (size_t) n_embd * sizeof(float));
        ggml_tensor * attn_normed = ggml_cont(ctx, build_rms_norm(ctx, attn_in, L.attn_norm, w.rms_eps));

        // Attention per sequence, each against its own cache.
        std::vector<DeepSeek4I32InputBinding> i32_inputs;
        std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
        std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
        std::vector<DeepSeek4F32ArrayBinding> f32_array_inputs;
        ggml_tensor * attn_out = nullptr;
        for (size_t k = 0; k < seqs_.size(); ++k) {
            const DeepSeek4PrefillSeq & s = seqs_[k];
            ggml_tensor * rows = ggml_view_2d(ctx, attn_normed, n_embd, s.n_tokens, attn_normed->nb[1],
                                              (size_t) offset_[k] * attn_normed->nb[1]);
            ggml_tensor * out = build_mla_attention(
                ctx, gf, rows, w, L, s.cache->layers[(size_t) il], ds4_comp_cache(*s.cache, w, il), il,
                s.kv_start, s.n_tokens,
                nullptr, i32_inputs, i32_array_inputs, i64_array_inputs, &f32_array_inputs,
                DeepSeek4AttentionImpl::SparseFlash, /*boundary_checkpoint=*/nullptr, s.image_spans);
            if (!out) { ggml_free(ctx); return fail("attention graph build failed", il); }
            attn_out = attn_out ? ggml_concat(ctx, attn_out, out, 1) : out;
        }
        ggml_tensor * hc_after_attn = ggml_ds4_hc_post(ctx, state_in_, attn_out, split_attn, n_hc);

        // HC pre -> one MoE FFN over all rows.
        norm_hc = ggml_rms_norm(ctx, hc_after_attn, w.hc_eps);
        ggml_tensor * mix_ffn = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, fc.fn_ffn_f16[(size_t) il], norm_hc),
                                                mix_dim, total);
        ggml_tensor * pre_ffn = ggml_ds4_hc_pre(
            ctx, mix_ffn, ds4_fused_hc_base_f32(ctx, L.hc_ffn_base), hc_after_attn, n_hc,
            w.n_hc_sinkhorn_iter, hlw.ffn.scale_data[0], hlw.ffn.scale_data[1], hlw.ffn.scale_data[2]);
        ggml_tensor * ffn_in = ggml_view_2d(ctx, pre_ffn, n_embd, total, pre_ffn->nb[1], 0);
        ggml_tensor * split_ffn = ggml_view_2d(ctx, pre_ffn, mix_dim, total, pre_ffn->nb[1],
                                               (size_t) n_embd * sizeof(float));
        ggml_tensor * ffn_normed = build_rms_norm(ctx, ffn_in, L.ffn_norm, w.rms_eps);
        const bool hash_routed = il < w.n_hash_layer && L.ffn_gate_tid2eid && hash_tables[(size_t) il].loaded;
        ggml_tensor * selection_bias = nullptr;
        ggml_tensor * hash_ids = nullptr;
        ggml_tensor * ffn_out = nullptr;
        if (any_image_) {
            if (!L.ffn_gate_bias_vl) { ggml_free(ctx); return fail("image rows without an image router bias", il); }
            selection_bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_expert, total);
            ggml_set_input(selection_bias);
            ffn_out = build_moe_ffn(ctx, ffn_normed, w, L, il, total, selection_bias);
        } else if (hash_routed) {
            hash_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, w.n_expert_used, total);
            ggml_set_input(hash_ids);
            ffn_out = ds4_build_hash_routed_ffn(ctx, w, L, ffn_normed, hash_ids, total);
        } else {
            ffn_out = build_moe_ffn(ctx, ffn_normed, w, L, il, total);
        }
        if (!ffn_out) { ggml_free(ctx); return fail("FFN graph build failed", il); }
        ggml_tensor * hc_next = ggml_ds4_hc_post(ctx, hc_after_attn, ffn_out, split_ffn, n_hc);
        ggml_tensor * state_copy = ggml_cpy(ctx, hc_next, state_out_);
        ggml_set_output(state_copy);
        ggml_build_forward_expand(gf, state_copy);

        if (!ggml_gallocr_alloc_graph(alloc, gf)) { ggml_free(ctx); return fail("scratch allocation failed", il); }
        for (const auto & b : i32_inputs) ggml_backend_tensor_set(b.tensor, &b.value, 0, sizeof(b.value));
        for (const auto & b : i32_array_inputs)
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(int32_t) * b.values.size());
        for (const auto & b : i64_array_inputs)
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(int64_t) * b.values.size());
        for (const auto & b : f32_array_inputs)
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(float) * b.values.size());
        if (hash_ids) {
            const int n_used = w.n_expert_used;
            hash_scratch.resize((size_t) n_used * total);
            const auto & table = hash_tables[(size_t) il].ids;
            for (int t = 0; t < total; ++t) {
                std::memcpy(hash_scratch.data() + (size_t) t * n_used, table.data() + (size_t) ids_[(size_t) t] * n_used,
                            sizeof(int32_t) * (size_t) n_used);
            }
            ggml_backend_tensor_set(hash_ids, hash_scratch.data(), 0, sizeof(int32_t) * hash_scratch.size());
        }
        if (selection_bias) {
            // Same rule as the single-sequence image path: image rows take the
            // image router bias; text rows the layer bias, and on hash-routed
            // layers a large bias on exactly the experts the table names.
            constexpr float HASH_PICK = 1.0e4f;
            const size_t n_expert = (size_t) w.n_expert;
            std::vector<float> image_bias(n_expert), text_bias(n_expert, 0.0f);
            ggml_backend_tensor_get(L.ffn_gate_bias_vl, image_bias.data(), 0, sizeof(float) * n_expert);
            if (!hash_routed && L.ffn_exp_probs_b)
                ggml_backend_tensor_get(L.ffn_exp_probs_b, text_bias.data(), 0, sizeof(float) * n_expert);
            std::vector<float> bias(n_expert * (size_t) total);
            for (int t = 0; t < total; ++t) {
                float * row = bias.data() + (size_t) t * n_expert;
                if (image_row_[(size_t) t]) { std::copy(image_bias.begin(), image_bias.end(), row); continue; }
                std::copy(text_bias.begin(), text_bias.end(), row);
                if (hash_routed) {
                    const int32_t * picks = hash_tables[(size_t) il].ids.data() +
                        (size_t) ids_[(size_t) t] * (size_t) w.n_expert_used;
                    for (int j = 0; j < w.n_expert_used; ++j) row[picks[j]] = HASH_PICK;
                }
            }
            ggml_backend_tensor_set(selection_bias, bias.data(), 0, sizeof(float) * bias.size());
        }
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { ggml_free(ctx); return fail("compute failed", il); }
        ggml_free(ctx);
        // The same counter rule as every other prefill path: only a layer
        // that owns compressed rows counts them, and index rows advance
        // wherever the layer has them (V4.1 indexes ratio-2 layers too).
        for (const auto & s : seqs_) {
            ds4_advance_comp_counters(w, il, s.cache->layers[(size_t) il],
                                      s.kv_start + s.n_tokens);
        }
        std::swap(state_in_, state_out_);
    }
    next_layer_ = layer_end;
    if (done()) {
        for (const auto & s : seqs_) s.cache->cur_pos = s.kv_start + s.n_tokens;
        release();
    }
    return true;
}

static bool ds4_hc_layer_weights_ready(const HcWeightsCpu & weights,
                                       int n_embd,
                                       int n_hc) {
    const size_t hc_dim = (size_t)n_embd * (size_t)n_hc;
    const size_t mix_dim = (size_t)(2 * n_hc + n_hc * n_hc);
    return weights.loaded &&
           weights.fn_data.size() >= hc_dim * mix_dim &&
           weights.scale_data.size() >= 3 &&
           weights.base_data.size() >= mix_dim;
}

static bool ds4_hc_output_weights_ready(const HcWeightsCpu & weights,
                                        int n_embd,
                                        int n_hc) {
    const size_t hc_dim = (size_t)n_embd * (size_t)n_hc;
    return weights.loaded &&
           weights.fn_data.size() >= hc_dim * (size_t)n_hc &&
           !weights.scale_data.empty() &&
           weights.base_data.size() >= (size_t)n_hc;
}

static bool initialize_layer_range_cache(
        DeepSeek4LayerRangeCache & runtime,
        ggml_backend_t backend,
        int device,
        const DeepSeek4Weights & w,
        int layer_begin,
        int layer_end,
        bool owns_output) {
    runtime.reset(/*keep_index_selection=*/true);
    if (layer_begin < 0 || layer_end < layer_begin || layer_end > w.n_layer) {
        std::fprintf(stderr,
                     "[deepseek4] invalid HC cache layer range [%d,%d) for %d layers\n",
                     layer_begin, layer_end, w.n_layer);
        return false;
    }

    runtime.hc_layer_weights.resize((size_t)w.n_layer);
    runtime.hash_routing_tables.assign((size_t)w.n_layer, {});
    runtime.cached_attn_allocs.assign((size_t)w.n_layer, {});
    runtime.cached_decode_attn_hc_pre_graphs.assign((size_t)w.n_layer, {});
    runtime.cached_decode_ffn_hc_pre_graphs.assign((size_t)w.n_layer, {});
    runtime.cached_decode_attn_graphs.assign((size_t)w.n_layer, {});
    runtime.cached_decode_ffn_graphs.assign((size_t)w.n_layer, {});

    for (int il = layer_begin; il < layer_end; ++il) {
        const DeepSeek4Layer & layer = w.layers[(size_t)il];
        HcLayerWeightsCpu & cached = runtime.hc_layer_weights[(size_t)il];
        const bool attn_loaded = load_hc_weights_cpu(
            cached.attn, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base);
        const bool ffn_loaded = load_hc_weights_cpu(
            cached.ffn, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base);
        if (!attn_loaded || !ds4_hc_layer_weights_ready(cached.attn, w.n_embd, w.n_hc)) {
            std::fprintf(stderr,
                         "[deepseek4] missing or invalid HC attention weights for layer %d\n", il);
            runtime.reset();
            return false;
        }
        if (!ffn_loaded || !ds4_hc_layer_weights_ready(cached.ffn, w.n_embd, w.n_hc)) {
            std::fprintf(stderr,
                         "[deepseek4] missing or invalid HC FFN weights for layer %d\n", il);
            runtime.reset();
            return false;
        }
        if (il < w.n_hash_layer && layer.ffn_gate_tid2eid) {
            load_hash_routing_cpu(runtime.hash_routing_tables[(size_t)il],
                                  layer.ffn_gate_tid2eid);
        }
    }

    // With the staggered pre-mix there is no output_hc_*: the head collapses
    // with the last FFN's pre coefficients (see ds4_hc_collapse).
    if (owns_output && !w.hc_staggered_pre) {
        if (!load_hc_weights_cpu(runtime.hc_output_weights,
                                 w.output_hc_fn,
                                 w.output_hc_scale,
                                 w.output_hc_base) ||
            !ds4_hc_output_weights_ready(runtime.hc_output_weights, w.n_embd, w.n_hc)) {
            std::fprintf(stderr, "[deepseek4] missing or invalid HC output weights\n");
            runtime.reset();
            return false;
        }
    }

    runtime.owner_weights = &w;
    runtime.owner_ctx = w.ctx;
    runtime.backend = backend;
    runtime.device = device;
    runtime.layer_begin = layer_begin;
    runtime.layer_end = layer_end;
    runtime.owns_output = owns_output;
    return true;
}
bool deepseek4_validate_image_batch(
        const DeepSeek4Weights & w, const DeepSeek4Cache & cache,
        const MoeHybridStorage * hybrid, const int32_t * tokens,
        int count, int position, vision::ImageSpanView spans,
        bool & has_images, std::string & error) {
    has_images = false;
    if (!spans.size) return true;
    const auto fail = [&](const char * message) { error = message; return false; };
    if (count <= 0 || position < 0 || int64_t(position) + count > cache.max_ctx ||
        !vision::valid_image_spans(spans, uint64_t(std::max(0, cache.max_ctx)),
                                   cache.max_request_images,
                                   vision::max_image_block_tokens(deepseek4_is_v41(w))))
        return fail("invalid image batch bounds");
    const uint64_t end = uint64_t(position) + uint64_t(count);
    for (size_t i = 0; i < spans.size; ++i) {
        const auto & span = spans.data[i];
        if (span.block_begin >= end || span.block_end <= uint64_t(position)) continue;
        if (span.block_begin < uint64_t(position) || span.block_end > end)
            return fail("prefill batch would split an image block");
        has_images = true;
    }
    if (has_images && !tokens) return fail("image batch requires bound token IDs");
    if (tokens) {
        for (int i = 0; i < count; ++i) {
            const bool image_row = vision::image_block_at(spans, uint64_t(position) + uint64_t(i));
            const int32_t token = tokens[i];
            if (image_row ? (token < w.n_vocab || int64_t(token) >= int64_t(w.n_vocab) + 5)
                          : (token < 0 || token >= w.n_vocab))
                return fail("token IDs do not match image block positions");
        }
    }
    if (!has_images) return true;
    // V4 images run through a batched sparse prefill: the single-GPU
    // layer-major path, or the two-GPU path with both expert owners
    // materialized on GPUs; their blocks attend bidirectionally, which only
    // the sparse attention builds. V4.1's decoder is causal over images (only
    // its router and Engram see them), so its dense prefill takes them too,
    // on the two-owner path that carries the Engram image mask.
    const bool causal_images = deepseek4_is_v41(w);
    const bool mode_ok = causal_images
        ? cache.prefill_mode != PrefillAttentionMode::Exact
        : cache.prefill_mode == PrefillAttentionMode::Sparse;
    if (!mode_ok || count <= 4 ||
        count > DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS ||
        w.layers.size() != size_t(w.n_layer) || cache.layers.size() != size_t(w.n_layer) ||
        w.compress_ratios.size() != size_t(w.n_layer))
        return fail(causal_images ? "image batch requires batched (dense or sparse) prefill"
                                  : "image batch requires batched sparse prefill");
    if (causal_images && (!hybrid || !w.moe_hybrid))
        return fail("DeepSeek V4.1 images run on the two-owner hybrid prefill");
    if ((hybrid || w.moe_hybrid) &&
        (!hybrid || !w.moe_hybrid || !hybrid->materialized_cold_experts ||
         hybrid->cold_backend_kind != MoeHybridColdBackend::Gpu || !hybrid->cold_backend ||
         hybrid->layers.size() != size_t(w.n_layer)))
        return fail("image batch requires both expert owners on GPUs");
    for (int il = 0; il < w.n_layer; ++il) {
        const auto & layer = w.layers[size_t(il)];
        const auto & state = cache.layers[size_t(il)];
        const auto bias = layer.ffn_gate_bias_vl;
        if (!bias || bias->type != GGML_TYPE_F32 || bias->ne[0] != w.n_expert ||
            ggml_nelements(bias) != w.n_expert || !state.raw_kv)
            return fail("image decoder is missing a validated router bias or attention state");
        // The layer's own cache, as the cache builder laid it out: V4's
        // compressing layers each own rows and state; V4.1's sources own
        // the rows the other layers read, and its ratio-1 rows need no state.
        // V4.1's compressor weights were checked by its loader.
        const DeepSeek4LayerGeometry g = deepseek4_layer_geometry(w, il);
        const bool v4_weights = !deepseek4_is_v41(w);
        if (g.has_comp && (!state.comp_kv ||
            (g.has_comp_state() && (!state.attn_compressor.state_kv || !state.attn_compressor.state_score)) ||
            (v4_weights && (!layer.attn_compressor_ape || !layer.attn_compressor_kv ||
                            !layer.attn_compressor_gate || !layer.attn_compressor_norm))))
            return fail("image decoder has incomplete attention compressor state");
        if (g.has_index && (!state.index_comp_kv ||
            (g.has_index_state() && (!state.indexer_compressor.state_kv || !state.indexer_compressor.state_score)) ||
            (v4_weights && (!layer.indexer_compressor_ape || !layer.indexer_compressor_kv ||
                            !layer.indexer_compressor_gate || !layer.indexer_compressor_norm))))
            return fail("image decoder has incomplete indexer compressor state");
    }
    return true;
}

struct Ds4PagedGatheredRuntime {
    DeepSeek4LayerRangeCache model;
    const MoeHybridStorage * hybrid_identity = nullptr;
    ggml_backend_t hybrid_cpu_backend = nullptr;
    ggml_backend_t hybrid_cold_backend = nullptr;
    PinnedReadbackBatch readback_batch;
    // Reused per-step scratch buffers for deepseek4_paged_gathered_step.
    std::vector<int32_t> physical_owner;
    std::vector<int64_t> physical_logical;
    std::vector<int64_t> shape_key;
    struct RatioVariant {
        uint32_t ratio = 0;
        uint64_t comp_physical_rows = 0;
        std::vector<DeepSeek4GatheredLaneRows> rows;
    };
    std::vector<RatioVariant> rows_by_variant;
    std::vector<size_t> layer_variant_idx;
    std::vector<float> engram_keys;
    std::vector<float> engram_lane_keys;
    std::vector<int32_t> pos_batch;
    std::vector<int32_t> neg_batch;
    std::vector<int32_t> hash_values;
};

// A gathered graph's scheduler buffer grows with its lanes' histories (a
// four-lane round with one 40K-token lane measured 196 MiB, 304 MiB at 46K),
// and a long lane moves to a new history bucket every few rounds, so its old
// shapes do not recur. Bounded only by ds4_fused_cache_make_room's headroom,
// they held 3.2 GiB by the end of one 40K-token reply (5.6 GiB at 46K) and
// left the next long prompt's prefill short of memory. Keep the built graphs,
// plus one more of the largest, within LUCE_DS4_PAGED_GRAPH_CACHE_MB (default
// 1024) by dropping the least recently used, but always keep the two most
// recently used. Short histories (about 20 MiB a graph) stay far below it.
static size_t ds4_paged_graph_cache_budget() {
    static const size_t budget = [] {
        const char * raw = std::getenv("LUCE_DS4_PAGED_GRAPH_CACHE_MB");
        const long mb = raw && *raw ? std::strtol(raw, nullptr, 10) : 1280L;
        return (size_t) std::max(1L, mb) << 20;
    }();
    return budget;
}

static size_t ds4_fused_slot_bytes(const DeepSeek4FusedDecodeGraph & slot, ggml_backend_t backend) {
    ggml_backend_sched_t sched = slot.built() ? slot.sched : nullptr;
    for (int k = 0; sched && k < ggml_backend_sched_get_n_backends(sched); ++k) {
        if (ggml_backend_sched_get_backend(sched, k) == backend) {
            return ggml_backend_sched_get_buffer_size(sched, backend);
        }
    }
    return 0;
}

static void ds4_paged_graph_cache_trim(Ds4FusedVerifyCache & vc, size_t slot_limit,
                                       ggml_backend_t backend) {
    if (vc.shared_main_buf != nullptr) return;
    const size_t budget = ds4_paged_graph_cache_budget();
    for (;;) {
        size_t built = 0, bytes = 0, largest = 0, lru = slot_limit;
        for (size_t i = 0; i < slot_limit; ++i) {
            if (!vc.slots[i].built()) continue;
            const size_t b = ds4_fused_slot_bytes(vc.slots[i], backend);
            ++built;
            bytes += b;
            largest = std::max(largest, b);
            if (lru == slot_limit || vc.slots[i].last_use < vc.slots[lru].last_use) lru = i;
        }
        if (built <= 2 || bytes + largest <= budget) return;
        if (ds4_env_flag("LUCE_DS4_TIMING")) {
            std::fprintf(stderr,
                "[ds4-paged-cache] trim lru=%zu slot=%.1f MiB built=%zu total=%.1f MiB largest=%.1f MiB budget=%.1f MiB\n",
                lru, (double) ds4_fused_slot_bytes(vc.slots[lru], backend) / (1024.0 * 1024.0),
                built, (double) bytes / (1024.0 * 1024.0),
                (double) largest / (1024.0 * 1024.0), (double) budget / (1024.0 * 1024.0));
        }
        vc.slots[lru].destroy(vc.backend, vc.peer_backend);
        vc.extra[lru].reset();
    }
}

void deepseek4_release_paged_gathered_runtime(DeepSeek4PagedCache & cache) {
    delete static_cast<Ds4PagedGatheredRuntime *>(cache.gathered_runtime);
    cache.gathered_runtime = nullptr;
}

void deepseek4_release_paged_gathered_graphs(DeepSeek4PagedCache & cache) {
    auto * rt = static_cast<Ds4PagedGatheredRuntime *>(cache.gathered_runtime);
    if (!rt) return;
    Ds4FusedVerifyCache & vc = rt->model.fused_verify_graph_cache;
    if (vc.backend) ggml_backend_synchronize(vc.backend);
    if (vc.peer_backend && vc.peer_backend != vc.backend) ggml_backend_synchronize(vc.peer_backend);
    // The next step rebuilds its shape (and re-binds the cache to its backends).
    vc.destroy();
    rt->model.fused_decode_graph_cache.destroy();
}

bool deepseek4_paged_gathered_step(
        ggml_backend_t backend, int device, const DeepSeek4Weights & w,
        DeepSeek4PagedCache & cache, const float * embeddings,
        const int32_t * token_ids, const int64_t * positions,
        const int32_t * slots, uint32_t lanes, const int32_t * block_tables,
        uint32_t block_table_stride, bool bucket_history,
        const uint8_t * logit_lanes,
        std::vector<float> & out_logits, std::vector<int32_t> & out_argmax,
        MoeHybridStorage * hybrid,
        MoeHybridRoutingStats * routing_stats,
        DeepSeek4StepTelemetry * telemetry,
        Ds4PagedSpecHooks * spec_hooks,
        DeepSeek4ResidualDump * residual_dump,
        int residual_dump_lane) {
    const auto step_t0 = Ds4TimingClock::now();
    if (!backend || !embeddings || !positions || !slots || !block_tables ||
        !logit_lanes ||
        lanes < 1 || lanes > (uint32_t) DEEPSEEK4_MAX_GATHERED_ROWS ||
        cache.layers.size() != (size_t) w.n_layer ||
        block_table_stride < cache.plan.max_blocks_per_sequence) return false;
    bool has_multi_row = false;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        if (slots[lane] < 0) continue;
        if ((uint32_t) slots[lane] >= cache.plan.slots || positions[lane] < 0 ||
            (uint64_t) positions[lane] >= cache.plan.max_ctx ||
            positions[lane] > INT32_MAX) return false;
        int64_t previous_position = -1;
        for (uint32_t prior = 0; prior < lane; ++prior) {
            if (slots[prior] != slots[lane]) continue;
            previous_position = positions[prior];
            has_multi_row = true;
            for (uint32_t logical = 0; logical < block_table_stride; ++logical) {
                if (block_tables[(size_t)prior * block_table_stride + logical] !=
                    block_tables[(size_t)lane * block_table_stride + logical]) return false;
            }
        }
        if (previous_position >= 0 &&
            (positions[lane] != previous_position + 1 ||
             (!w.hc_staggered_pre && (hybrid || bucket_history)))) return false;
    }
    auto * rt = static_cast<Ds4PagedGatheredRuntime *>(cache.gathered_runtime);
    if (!rt) {
        rt = new (std::nothrow) Ds4PagedGatheredRuntime;
        if (!rt) return false;
        cache.gathered_runtime = rt;
    }
    // Sealed prefix blocks (logical < last_block) may be shared read-only
    // across distinct slots, while every lane's active write target
    // (logical == last_block) must be write-exclusive: no two distinct slots
    // may write the same physical block, no slot may alias its write target to
    // an earlier logical block of its own, and no other slot may reference a
    // physical block that another slot writes. Same-slot multi-lane gathered
    // steps crossing a page boundary remain allowed because both lanes share
    // the same slot and logical block mapping.
    rt->physical_owner.assign(cache.plan.physical_blocks, -1);
    rt->physical_logical.assign(cache.plan.physical_blocks, -1);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        if (slots[lane] < 0) continue;
        const uint64_t last_block = (uint64_t) positions[lane] / DS4_PAGE_TOKENS;
        if (last_block >= block_table_stride) return false;
        const int32_t write_phys = block_tables[(size_t) lane * block_table_stride + last_block];
        if (write_phys < 0 || (uint32_t) write_phys >= cache.plan.physical_blocks) return false;
        const int32_t prev_owner = rt->physical_owner[(size_t) write_phys];
        const int64_t prev_logical = rt->physical_logical[(size_t) write_phys];
        if (prev_owner >= 0 &&
            (prev_owner != slots[lane] || prev_logical != (int64_t) last_block)) {
            return false;
        }
        rt->physical_owner[(size_t) write_phys] = slots[lane];
        rt->physical_logical[(size_t) write_phys] = (int64_t) last_block;
    }
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        if (slots[lane] < 0) continue;
        const uint64_t last_block = (uint64_t) positions[lane] / DS4_PAGE_TOKENS;
        for (uint64_t logical = 0; logical <= last_block; ++logical) {
            const int32_t physical = block_tables[(size_t) lane * block_table_stride + logical];
            if (physical < 0 || (uint32_t) physical >= cache.plan.physical_blocks) return false;
            const int32_t owner = rt->physical_owner[(size_t) physical];
            if (owner >= 0 &&
                (owner != slots[lane] ||
                 rt->physical_logical[(size_t) physical] != (int64_t) logical)) {
                return false;
            }
        }
    }
    const auto build_t0 = Ds4TimingClock::now();
    const DeepSeek4RoctxRange roctx_range(
        "ds4.paged_gathered_step",
        {InferencePhase::Batched, static_cast<int>(lanes), 0, w.n_layer,
         device});
    if (rt->hybrid_identity != hybrid ||
        rt->hybrid_cpu_backend != (hybrid ? hybrid->cpu_backend : nullptr) ||
        rt->hybrid_cold_backend != (hybrid ? hybrid->cold_backend : nullptr)) {
        rt->model.fused_verify_graph_cache.destroy();
        rt->hybrid_identity = hybrid;
        rt->hybrid_cpu_backend = hybrid ? hybrid->cpu_backend : nullptr;
        rt->hybrid_cold_backend = hybrid ? hybrid->cold_backend : nullptr;
    }
    if (!rt->model.matches(w, backend, device, 0, w.n_layer, true) &&
        !initialize_layer_range_cache(rt->model, backend, device, w,
                                      0, w.n_layer, true)) {
        std::fprintf(stderr,
            "[deepseek4-paged] failed to initialize whole-model graph cache\n");
        return false;
    }

    const std::vector<int> empty_capture_ids;
    const std::vector<int> & capture_ids =
        (spec_hooks && spec_hooks->capture_layer_ids)
            ? *spec_hooks->capture_layer_ids
            : empty_capture_ids;
    const bool want_window_rows = has_multi_row && spec_hooks && spec_hooks->window_rows != nullptr;
    static const bool paged_async_engram_enabled = [] {
        const char * v = std::getenv("LUCE_DS4_PAGED_ASYNC_ENGRAM");
        return !(v && v[0] == '0' && v[1] == ' ');
    }();
    const bool want_residual_dump =
        residual_dump != nullptr && residual_dump_lane >= 0 &&
        residual_dump_lane < (int) lanes;

    std::vector<int64_t> & key = rt->shape_key;
    key.clear();
    key.reserve(10 + capture_ids.size() + (size_t) lanes + (size_t) w.n_layer * lanes * 3);
    key.push_back(0x5041474544LL);
    key.push_back((int64_t) lanes);
    key.push_back(token_ids ? 1 : 0);
    key.push_back(hybrid ? 1 : 0);
    key.push_back(bucket_history ? 1 : 0);
    key.push_back((int64_t) capture_ids.size());
    for (int cid : capture_ids) key.push_back(cid);
    key.push_back(want_window_rows ? 1 : 0);
    if (want_residual_dump) {
        key.push_back(0x52455344LL);
    }
    for (uint32_t lane = 0; lane < lanes; ++lane) key.push_back(slots[lane]);
    // Check whether all lanes form contiguous per-slot runs (1..16) eligible for
    // parity-invariant per-slot lane-batch attention on ratio>0 layers.
    bool paged_slot_batch_eligible = false;
    if (bucket_history && has_multi_row && w.shared_index_topk &&
        w.head_dim == 512 && w.n_rot == 64 &&
        ds4_lane_batch_enabled() && ds4_segmented_kv_enabled(w) &&
        !ds4_env_flag("GGML_CUDA_MLA_NO_SPLIT_KV") &&
        !ds4_env_flag("GGML_DS4_FA_NO_SPLIT_KV")) {
        paged_slot_batch_eligible = true;
        uint32_t t = 0;
        bool any_multi = false;
        while (t < lanes) {
            if (slots[t] < 0) { paged_slot_batch_eligible = false; break; }
            uint32_t len = 1;
            while (t + len < lanes && len < 16 &&
                   slots[t + len] == slots[t] &&
                   positions[t + len] == positions[t] + (int64_t) len) {
                ++len;
            }
            for (uint32_t u = t + len; u < lanes; ++u) {
                if (slots[u] == slots[t]) { paged_slot_batch_eligible = false; break; }
            }
            if (!paged_slot_batch_eligible) break;
            if (len >= 2) any_multi = true;
            t += len;
        }
        if (!any_multi) paged_slot_batch_eligible = false;
    }
    // The gathered lane rows depend on a layer only through its compress ratio
    // and (when bucketed) its compressed source's physical row cap. Prepare and
    // pad each distinct variant once per round and index layers into them
    // without deep-copying across all layers on warm graph hits.
    size_t n_variants = 0;
    rt->layer_variant_idx.resize((size_t) w.n_layer);
    for (int il = 0; il < w.n_layer; ++il) {
        const uint32_t ratio = cache.layers[(size_t) il].ratio;
        const uint64_t comp_phys = (bucket_history && ratio > 0)
            ? ds4_comp_cache(cache, w, il).physical_rows : 0;
        size_t v_idx = n_variants;
        for (size_t v = 0; v < n_variants; ++v) {
            if (rt->rows_by_variant[v].ratio == ratio &&
                rt->rows_by_variant[v].comp_physical_rows == comp_phys) {
                v_idx = v;
                break;
            }
        }
        if (v_idx == n_variants) {
            if (n_variants == rt->rows_by_variant.size()) {
                rt->rows_by_variant.emplace_back();
            }
            auto & var = rt->rows_by_variant[n_variants++];
            var.ratio = ratio;
            var.comp_physical_rows = comp_phys;
            if (!prepare_deepseek4_gathered_lane_rows(
                    slots, positions, lanes, block_tables, block_table_stride,
                    cache.plan.physical_blocks, ratio, var.rows)) return false;
            if (bucket_history) {
                for (auto & row : var.rows) {
                    row.raw_history.resize(
                        (size_t) ds4_padded_gathered_raw_rows(
                            (int) row.raw_history_valid),
                        0);
                    if (ratio > 0) {
                        row.compressed_history.resize(
                            (size_t) ds4_padded_comp_rows(
                                (int) row.compressed_history_valid,
                                // Readers pad to their kv source rows.
                                (int) comp_phys),
                            0);
                    }
                }
                // Keep all chronological lanes of the same slot (and across
                // concurrent slots within 2x or <= top_k) on one uniform
                // compressed-history bucket so crossing pad-stride boundaries
                // does not explode into 2^C transient mixed-bucket graph shapes.
                if (ratio > 0 && has_multi_row) {
                    size_t global_min_c = SIZE_MAX, global_max_c = 0;
                    for (size_t i = 0; i < var.rows.size(); ++i) {
                        if (var.rows[i].slot < 0) continue;
                        size_t max_c = var.rows[i].compressed_history.size();
                        for (size_t j = 0; j < var.rows.size(); ++j) {
                            if (var.rows[j].slot == var.rows[i].slot) {
                                max_c = std::max(max_c, var.rows[j].compressed_history.size());
                            }
                        }
                        if (var.rows[i].compressed_history.size() < max_c) {
                            var.rows[i].compressed_history.resize(max_c, 0);
                        }
                        global_min_c = std::min(global_min_c, var.rows[i].compressed_history.size());
                        global_max_c = std::max(global_max_c, var.rows[i].compressed_history.size());
                    }
                    if (global_max_c > 0 && global_min_c < global_max_c &&
                        (global_max_c <= (size_t) w.n_indexer_top_k ||
                         global_max_c <= 2u * std::max<size_t>(global_min_c, 1u))) {
                        for (auto & row : var.rows) {
                            if (row.slot >= 0 && row.compressed_history.size() < global_max_c) {
                                row.compressed_history.resize(global_max_c, 0);
                            }
                        }
                    }
                }
            }
        }
        rt->layer_variant_idx[(size_t) il] = v_idx;
        const bool parity_invariant_layer = paged_slot_batch_eligible && ratio > 0 &&
            (ratio == 1 || ratio == 2);
        for (const auto & row : rt->rows_by_variant[v_idx].rows) {
            key.push_back((int64_t) row.raw_history.size());
            key.push_back((int64_t) row.compressed_history.size());
            // When parity-invariant slot-batching is active on V4.1 ratio 1/2
            // layers, all lanes share one fixed compressor+mask topology so
            // even/odd parity changes never trigger a graph rebuild.
            key.push_back(row.slot < 0 ? -1
                : parity_invariant_layer ? 2
                : (ratio > 0 && row.compressed_emitted ? 1 : 0));
        }
    }

    auto & vc = rt->model.fused_verify_graph_cache;
    auto & mc = rt->model.fused_decode_graph_cache;
    if (vc.owner_ctx != w.ctx || vc.backend != backend ||
        vc.peer_backend != (hybrid ? hybrid->cold_backend : nullptr)) {
        vc.destroy(); vc.owner_ctx = w.ctx; vc.backend = backend;
        vc.peer_backend = hybrid ? hybrid->cold_backend : nullptr;
    }
    if (mc.owner_ctx != w.ctx || mc.backend != backend) {
        mc.destroy(); mc.owner_ctx = w.ctx; mc.backend = backend;
    }
    if (!ds4_fused_ensure_fn_mirrors(mc, backend, w,
            rt->model.hc_layer_weights, rt->model.hc_output_weights)) return false;
    vc.counter++;
    Ds4EngramAsync * paged_engram_upload = nullptr;
    if (hybrid && paged_async_engram_enabled && w.engram_runtime) {
        if (!vc.engram_async) vc.engram_async = std::make_unique<Ds4EngramAsync>();
        paged_engram_upload = vc.engram_async.get();
    }
    DeepSeek4FusedDecodeGraph * fg = nullptr;
    Ds4FusedVerifyCache::Extra * ex = nullptr;
    const size_t slot_limit = hybrid ? ds4_fused_verify_hybrid_slot_limit()
                                     : vc.slots.size();
    for (size_t i = 0; i < slot_limit; ++i) {
        if (vc.slots[i].built() && vc.slots[i].shape_key == key) {
            fg = &vc.slots[i]; ex = &vc.extra[i]; break;
        }
    }
    if (!fg) {
        ds4_paged_graph_cache_trim(vc, slot_limit, backend);
        ds4_fused_cache_make_room(vc, slot_limit, backend);
        size_t pick = 0;
        for (size_t i = 0; i < slot_limit; ++i) {
            if (!vc.slots[i].built()) { pick = i; break; }
            if (vc.slots[i].last_use < vc.slots[pick].last_use) pick = i;
        }
        fg = &vc.slots[pick]; ex = &vc.extra[pick];
        fg->release_for_rebuild(vc.backend, vc.peer_backend);
        ex->reset();
        std::vector<std::vector<DeepSeek4GatheredLaneRows>> prepared((size_t) w.n_layer);
        for (int il = 0; il < w.n_layer; ++il) {
            prepared[(size_t) il] = rt->rows_by_variant[rt->layer_variant_idx[(size_t) il]].rows;
        }
        std::vector<int64_t> owned_key = key;
        if (!ds4_build_fused_verify_graph(
                mc, *fg, *ex, backend, w, nullptr,
                rt->model.hc_layer_weights, rt->model.hc_output_weights,
                rt->model.hash_routing_tables, 0, (int) lanes,
                token_ids != nullptr, capture_ids, hybrid, /*vocab_split=*/false, std::move(owned_key),
                &cache, &prepared, bucket_history, paged_engram_upload, &vc.stage,
                hybrid ? &vc : nullptr, /*dump_residuals=*/want_residual_dump)) {
            std::fprintf(stderr,
                "[deepseek4-paged] failed to build gathered graph "
                "(lanes=%u)\n", lanes);
            fg->destroy(vc.backend, vc.peer_backend);
            ex->reset();
            return false;
        }
        if (ds4_env_flag("LUCE_DS4_TIMING")) {
            size_t built_n = 0, total_b = 0;
            for (size_t i = 0; i < slot_limit; ++i) {
                if (!vc.slots[i].built()) continue;
                ++built_n;
                if (!vc.shared_main_buf) total_b += ds4_fused_slot_bytes(vc.slots[i], backend);
            }
            if (vc.shared_main_buf) total_b = vc.shared_main_bytes;
            int batch_layers = 0;
            for (const auto & pbl : ex->paged_batch_layers) if (pbl.active) ++batch_layers;
            const size_t req_m = fg->sched ? ggml_backend_sched_get_required_buffer_size(fg->sched, backend) : ds4_fused_slot_bytes(*fg, backend);
            const size_t req_p = (fg->sched && vc.peer_backend) ? ggml_backend_sched_get_required_buffer_size(fg->sched, vc.peer_backend) : 0;
            std::fprintf(stderr,
                "[ds4-paged-cache] built pick=%zu lanes=%u req=%.1fMiB peer=%.1fMiB shared=%.1fMiB built=%zu/%zu total=%.1fMiB batch_layers=%d\n",
                pick, lanes, (double) req_m / (1024.0 * 1024.0), (double) req_p / (1024.0 * 1024.0),
                (double) vc.shared_main_bytes / (1024.0 * 1024.0),
                built_n, slot_limit, (double) total_b / (1024.0 * 1024.0), batch_layers);
        }
    }
    if (telemetry) telemetry->full_graph_build_us += ds4_elapsed_us(build_t0, Ds4TimingClock::now());
    const auto set_t0 = Ds4TimingClock::now();
    fg->last_use = vc.counter;
    size_t paged_stage_bytes = 0;
    auto add_stage = [&](const ggml_tensor * t) {
        if (t && t->buffer) paged_stage_bytes += ggml_nbytes(t) + 64;
    };
    add_stage(fg->inp_embed);
    if (!ex->engram_upload) add_stage(ex->engram_keys);
    add_stage(ex->pos_q);
    add_stage(ex->neg_q);
    add_stage(ex->rawrows);
    add_stage(ex->flat_rawrows);
    add_stage(ex->saved_rawrows);
    add_stage(ex->paged_i32);
    add_stage(ex->paged_i64);
    add_stage(ex->paged_gather);
    add_stage(fg->identity_rows);
    if (bucket_history) add_stage(fg->mask_bundle);
    if (token_ids) {
        for (const ggml_tensor * ids : fg->hash_ids) add_stage(ids);
    }
    const bool pinned_paged_io = vc.stage.reserve(backend, paged_stage_bytes);
    if (pinned_paged_io) vc.stage.reset();
    const auto set_paged_input = [&](ggml_tensor * t, const void * data, size_t bytes) {
        if (pinned_paged_io && t && t->buffer) vc.stage.set(backend, t, data, 0, bytes);
        else ds4_fv_set(t, data, bytes);
    };
    // Kick off async Engram SSD reads FIRST so they overlap both host bundle
    // packing and GPU Layer 0 compute.
    bool engram_async = false;
    if (ex->engram_keys) {
        const DeepSeek4EngramRuntime & engram = *w.engram_runtime;
        const size_t width = engram.key_floats();
        if (cache.engram_tokens.size() < cache.plan.slots) cache.engram_tokens.resize(cache.plan.slots);
        if (ex->engram_upload && vc.engram_async && ex->engram_keys->buffer) {
            engram_async = vc.engram_async->start_paged(
                backend, w, cache.engram_tokens, slots, positions, token_ids, lanes,
                (size_t) engram.n_layers() * lanes * width);
        }
        if (!engram_async) {
            rt->engram_keys.resize((size_t) engram.n_layers() * lanes * width);
            const auto t_eng0 = Ds4TimingClock::now();
            std::string eng_err;
            if (!engram.prepare_paged(cache.engram_tokens, slots, positions, token_ids,
                                      lanes, rt->engram_keys.data(), &eng_err)) {
                std::fprintf(stderr, "[ds4-paged] engram prepare_paged failed: %s\n", eng_err.c_str());
                return false;
            }
            if (telemetry) telemetry->engram_read_us += ds4_elapsed_us(t_eng0, Ds4TimingClock::now());
            set_paged_input(ex->engram_keys, rt->engram_keys.data(), sizeof(float) * rt->engram_keys.size());
        }
    }
    struct PagedEngramJoin {
        Ds4EngramAsync * reader;
        DeepSeek4StepTelemetry * telemetry;
        bool ok = true;
        bool finish() {
            if (!reader) return ok;
            uint64_t us = 0;
            ok = reader->finish(&us);
            if (telemetry) telemetry->engram_read_us += us;
            reader = nullptr;
            return ok;
        }
        ~PagedEngramJoin() { finish(); }
    } engram_join{engram_async ? vc.engram_async.get() : nullptr, telemetry};
    set_paged_input(fg->inp_embed, embeddings,
                    sizeof(float) * (size_t) w.n_embd * lanes);
    // The shared Q/KV prologue rotates all gathered lanes at once. Padding
    // lanes use position zero, matching their passive prepared row record.
    {
        rt->pos_batch.assign(lanes, 0);
        rt->neg_batch.assign(lanes, 0);
        static thread_local std::vector<int32_t> ring_i32;
        static thread_local std::vector<int64_t> ring_i64;
        static thread_local std::vector<int64_t> flat_ring_i64;
        ring_i32.assign(lanes, 0);
        ring_i64.assign(lanes, 0);
        flat_ring_i64.assign(lanes, 0);
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            if (slots[lane] < 0) continue;
            rt->pos_batch[lane] = (int32_t) positions[lane];
            rt->neg_batch[lane] = -(int32_t) positions[lane];
            const int32_t r = (int32_t) (positions[lane] % DS4_PAGE_TOKENS);
            ring_i32[lane] = r;
            ring_i64[lane] = (int64_t) r;
            flat_ring_i64[lane] = (int64_t) slots[lane] * DS4_PAGE_TOKENS + (int64_t) r;
        }
        set_paged_input(ex->pos_q, rt->pos_batch.data(), sizeof(int32_t) * lanes);
        set_paged_input(ex->neg_q, rt->neg_batch.data(), sizeof(int32_t) * lanes);
        if (ex->saved_rawrows && ex->saved_rawrows->buffer) {
            set_paged_input(ex->saved_rawrows, ring_i32.data(), sizeof(int32_t) * lanes);
        }
        if (ex->rawrows && ex->rawrows->buffer) {
            set_paged_input(ex->rawrows, ring_i64.data(), sizeof(int64_t) * lanes);
        }
        if (ex->flat_rawrows && ex->flat_rawrows->buffer) {
            set_paged_input(ex->flat_rawrows, flat_ring_i64.data(), sizeof(int64_t) * lanes);
        }
    }

    auto & bundle_i32 = ex->bundle_i32;
    bundle_i32.resize((size_t) std::max<int64_t>(ex->paged_i32_n, 0), 0);
    if (ex->raw_group_meta_off >= 0 && !ex->raw_group_meta.empty()) {
        std::memcpy(bundle_i32.data() + (size_t) ex->raw_group_meta_off,
                    ex->raw_group_meta.data(),
                    ex->raw_group_meta.size() * sizeof(int32_t));
    }
    for (const auto & pbl : ex->paged_batch_layers) {
        if (pbl.mla_meta_off >= 0 && !pbl.mla_meta.empty()) {
            std::memcpy(bundle_i32.data() + (size_t) pbl.mla_meta_off,
                        pbl.mla_meta.data(),
                        pbl.mla_meta.size() * sizeof(int32_t));
        }
    }
    auto & bundle_i64 = ex->bundle_i64;
    bundle_i64.resize((size_t) std::max<int64_t>(ex->paged_i64_n, 0), 0);
    auto & bundle_gather = ex->bundle_gather;
    bundle_gather.resize((size_t) std::max<int64_t>(ex->paged_gather_n, 0), 0);
    std::vector<float> & mask_values = ex->mask_values;
    if (bucket_history) {
        const size_t mask_count = (size_t) ggml_nelements(fg->mask_bundle);
        if (mask_values.size() != mask_count) {
            mask_values.resize(mask_count);
        }
        std::fill(mask_values.begin(), mask_values.end(), 0.0f);
    }
    size_t pi = 0;
    for (int il = 0; il < w.n_layer; ++il) {
        const int ratio = (int) cache.layers[(size_t) il].ratio;
        const auto & layer_rows = rt->rows_by_variant[rt->layer_variant_idx[(size_t) il]].rows;
        if ((size_t) il < ex->paged_batch_layers.size() &&
            ex->paged_batch_layers[(size_t) il].active) {
            const auto & pbl = ex->paged_batch_layers[(size_t) il];
            auto lane_comp_scatter = [&](uint32_t lane) -> int64_t {
                const auto & row = layer_rows[lane];
                if (row.compressed_emitted && row.compressed_scatter >= 0) {
                    return row.compressed_scatter;
                }
                // Parity-invariant ratio=2 throwaway write lands in this slot's
                // already-allocated unpublished physical row for (pos/ratio),
                // which is masked -inf for all queries and overwritten when the
                // pair completes.
                const uint64_t pos = (uint64_t) std::max<int64_t>(row.position, 0);
                const uint64_t lb = pos / DS4_PAGE_TOKENS;
                const int32_t phys = block_tables[(size_t) lane * block_table_stride + lb];
                return (int64_t) phys * (int64_t) (DS4_PAGE_TOKENS / ratio) +
                       (int64_t) ((pos % DS4_PAGE_TOKENS) / (uint64_t) ratio);
            };
            auto fill_group_mask = [&](const auto & g, bool include_comp) -> bool {
                if (g.mask_off < 0 || g.mask_off + g.n_attn * g.len > (int64_t) mask_values.size()) {
                    return false;
                }
                const int64_t base_valid = (int64_t) layer_rows[(size_t) g.start].compressed_history_valid;
                for (int k = 0; k < g.len; ++k) {
                    const int64_t pos_k = layer_rows[(size_t) (g.start + k)].position;
                    float * col = mask_values.data() + (size_t) (g.mask_off + (int64_t) k * g.n_attn);
                    if (pos_k < (int64_t) w.n_swa) {
                        std::fill(col + pos_k + 1, col + w.n_swa, -1.0e30f);
                    }
                    if (!include_comp) continue;
                    if (base_valid < g.comp_base_n) {
                        std::fill(col + w.n_swa + base_valid, col + w.n_swa + g.comp_base_n, -1.0e30f);
                    }
                    for (int j = 0; j < g.len; ++j) {
                        if (!layer_rows[(size_t) (g.start + j)].compressed_emitted || j > k) {
                            col[w.n_swa + g.comp_base_n + j] = -1.0e30f;
                        }
                    }
                }
                return true;
            };
            if (pbl.is_kv_src && pbl.ratio == 0) {
                for (const auto & g : pbl.groups) {
                    if (!fill_group_mask(g, /*include_comp=*/false)) return false;
                }
            } else if (pbl.is_kv_src) {
                for (uint32_t lane = 0; lane < lanes; ++lane) {
                    const auto & row = layer_rows[lane];
                    const auto & px = ex->paged[(size_t) il * lanes + lane];
                    const int32_t pos = (int32_t) row.position;
                    const int64_t cw = std::max<int64_t>(lane_comp_scatter(lane), 0);
                    const int32_t ape = pos % ratio;
                    bundle_i32[(size_t) px.i32_base + 0] = pos;
                    bundle_i32[(size_t) px.i32_base + 1] = -pos;
                    bundle_i32[(size_t) px.i32_base + 2] = (int32_t) cw;
                    bundle_i32[(size_t) px.i32_base + 3] = ape;
                    bundle_i32[(size_t) px.i32_base + 4] = std::max<int32_t>(0, pos + 1 - ratio);
                    bundle_i64[(size_t) px.i64_base + 1] = cw;
                    bundle_i64[(size_t) px.i64_base + 2] = ratio == 4 ? 4 + ape : ape;
                    if (ratio == 1 || pbl.comp2_pos_off >= 0) {
                        bundle_i64[(size_t) (7 * w.n_layer * lanes + il * lanes + lane)] = cw;
                    }
                    if (pbl.comp2_pos_off >= 0) {
                        bundle_i32[(size_t) (pbl.comp2_pos_off + lane)] = std::max<int32_t>(0, pos + 1 - ratio);
                    }
                    if (pbl.comp2_meta_off >= 0) {
                        bundle_i32[(size_t) (pbl.comp2_meta_off + lane)] = ape;
                    }
                }
                if (pbl.comp2_meta_off >= 0) {
                    for (size_t gi = 0; gi < pbl.groups.size(); ++gi) {
                        const auto & g = pbl.groups[gi];
                        const size_t base = (size_t) (pbl.comp2_meta_off + lanes + (int64_t) gi * 3);
                        bundle_i32[base + 0] = g.start;
                        bundle_i32[base + 1] = g.len;
                        bundle_i32[base + 2] = g.slot;
                    }
                }
                for (const auto & g : pbl.groups) {
                    if (g.comp_gather_off < 0 ||
                        g.comp_gather_off + g.comp_n > ex->paged_gather_n) {
                        return false;
                    }
                    const auto & row0 = layer_rows[(size_t) g.start];
                    for (int64_t c = 0; c < g.comp_base_n; ++c) {
                        bundle_gather[(size_t) (g.comp_gather_off + c)] =
                            (int32_t) row0.compressed_history[(size_t) c];
                    }
                    for (int k = 0; k < g.len; ++k) {
                        bundle_gather[(size_t) (g.comp_gather_off + g.comp_base_n + k)] =
                            (int32_t) std::max<int64_t>(lane_comp_scatter((uint32_t) (g.start + k)), 0);
                    }
                    if (!fill_group_mask(g, /*include_comp=*/true)) return false;
                }
            }
            pi += lanes;
            continue;
        }
        for (uint32_t lane = 0; lane < lanes; ++lane, ++pi) {
            const auto & row = layer_rows[lane];
            const auto & px = ex->paged[pi];
            if (px.i32_base < 0 || px.i64_base < 0) return false;
            const int32_t pos = (int32_t) row.position;
            bundle_i32[(size_t) px.i32_base + 0] = pos;
            bundle_i32[(size_t) px.i32_base + 1] = -pos;
            if (px.raw_off < 0 ||
                px.raw_off + px.raw_n > ex->paged_gather_n ||
                (int64_t) row.raw_history.size() > px.raw_n) return false;
            for (size_t i = 0; i < row.raw_history.size(); ++i) {
                bundle_gather[(size_t) px.raw_off + i] =
                    (int32_t) row.raw_history[i];
            }
            for (int i = 0; i < 4; ++i) bundle_i64[(size_t) px.i64_base + 3 + i] = i;
            bundle_i64[(size_t) (7 * w.n_layer * lanes + il * lanes + lane)] =
                px.raw_off - ex->paged[(size_t) il * lanes].raw_off + row.raw_history.size();
            bundle_i64[(size_t) px.i64_base + 0] =
                std::max<int64_t>(row.raw_scatter, 0);
            if (ratio > 0) {
                if (px.comp_off >= 0) {
                    if (px.comp_off + px.comp_n > ex->paged_gather_n ||
                        (int64_t) row.compressed_history.size() > px.comp_n) {
                        return false;
                    }
                    for (size_t i = 0; i < row.compressed_history.size(); ++i) {
                        const int32_t value =
                            (int32_t) row.compressed_history[i];
                        bundle_gather[(size_t) px.comp_off + i] = value;
                        if (px.index_off >= 0) {
                            bundle_gather[(size_t) px.index_off + i] = value;
                        }
                    }
                }
                const int64_t cw = std::max<int64_t>(row.compressed_scatter, 0);
                const int32_t ape = pos % ratio;
                bundle_i64[(size_t) px.i64_base + 1] = cw;
                bundle_i64[(size_t) px.i64_base + 2] =
                    ratio == 4 ? 4 + ape : ape;
                bundle_i32[(size_t) px.i32_base + 2] = (int32_t) cw;
                bundle_i32[(size_t) px.i32_base + 3] = ape;
                bundle_i32[(size_t) px.i32_base + 4] = pos + 1 - ratio;
            }
            if (bucket_history) {
                if (px.mask_off < 0 || px.mask_n < 1 ||
                    px.mask_off + px.mask_n > (int64_t) mask_values.size()) {
                    return false;
                }
                for (size_t i = row.raw_history_valid;
                     i < row.raw_history.size(); ++i) {
                    mask_values[(size_t) px.mask_off + i] = -1.0e30f;
                }
                const size_t comp_base = (size_t) px.mask_off +
                                         row.raw_history.size() + 1;
                for (size_t i = row.compressed_history_valid;
                     i < row.compressed_history.size(); ++i) {
                    mask_values[comp_base + i] = -1.0e30f;
                }
            }
        }
    }
    set_paged_input(ex->paged_i32, bundle_i32.data(),
                    bundle_i32.size() * sizeof(int32_t));
    set_paged_input(ex->paged_i64, bundle_i64.data(),
                    bundle_i64.size() * sizeof(int64_t));
    set_paged_input(ex->paged_gather, bundle_gather.data(),
                    bundle_gather.size() * sizeof(int32_t));
    if (bucket_history) {
        set_paged_input(fg->mask_bundle, mask_values.data(),
                        mask_values.size() * sizeof(float));
    }
    if (fg->identity_rows) {
        static thread_local std::vector<int32_t> paged_identity;
        const size_t n_id = (size_t) fg->identity_rows->ne[0];
        if (paged_identity.size() != n_id) {
            paged_identity.resize(n_id);
            for (size_t i = 0; i < n_id; ++i) paged_identity[i] = (int32_t) i;
        }
        set_paged_input(fg->identity_rows, paged_identity.data(),
                        paged_identity.size() * sizeof(int32_t));
    }
    if (token_ids) {
        for (int il = 0; il < w.n_layer; ++il) {
            ggml_tensor * ids = fg->hash_ids[(size_t) il]; if (!ids) continue;
            rt->hash_values.resize((size_t) ids->ne[0] * lanes);
            for (uint32_t lane = 0; lane < lanes; ++lane) {
                const int32_t * src = hash_routing_row(rt->model.hash_routing_tables[(size_t) il],
                                                       slots[lane] < 0 ? 0 : token_ids[lane],
                                                       w.n_expert_used);
                if (!src) return false;
                std::memcpy(rt->hash_values.data() + lane * ids->ne[0], src,
                            (size_t) ids->ne[0] * sizeof(int32_t));
            }
            set_paged_input(ids, rt->hash_values.data(), rt->hash_values.size() * sizeof(int32_t));
        }
    }
    // All paged-verify staged inputs are pinned to `backend` and enqueued on
    // `backend`'s default stream (strictly ordered ahead of Split 0 on `backend`),
    // so no host-side drain is needed unless hash-routing inputs are present.
    if (pinned_paged_io && hybrid && token_ids && !fg->hash_ids.empty()) {
        bool any_hash = false;
        for (const ggml_tensor * ids : fg->hash_ids) { if (ids) { any_hash = true; break; } }
        if (any_hash) ggml_backend_synchronize(backend);
    }
    if (engram_async && ex->engram_upload) vc.engram_async->arm_upload(ex->engram_upload_layers);
    if (telemetry) telemetry->full_graph_set_us += ds4_elapsed_us(set_t0, Ds4TimingClock::now());
    const auto compute_t0 = Ds4TimingClock::now();
    // Keep bounded paged rows on the same registry-aware mixed FP2/FP3
    // vector arithmetic. For RDNA4 Q8_0 dense projections at lanes <= 8,
    // batch-invariant MMVQ reads weights once with 0-ULP invariance; for
    // wide speculative batches (lanes > 8), single-pass MMQ avoids the 2x
    // weight-read cliff of chunked 8-column MMVQ unless explicitly forced.
    static const bool paged_wide_invariant = ds4_env_flag("LUCE_DS4_PAGED_WIDE_INVARIANT");
    const bool use_batch_invariant = w.hc_staggered_pre && (lanes <= 8 || paged_wide_invariant);
    const bool force_paged_graph_replay = hybrid && lanes > 1 &&
        ds4_env_flag("LUCE_DS4_VERIFY_FORCE_GRAPH_REPLAY");
    ScopedCudaGraphOverrides monolithic_eager_scope(
        !hybrid, 0, force_paged_graph_replay,
        !hybrid ? GGML_CUDA_DS4_MIX_MMV_PAGED_MAX_TOKENS : 0,
        /*mmvq_batch_invariant=*/use_batch_invariant);
    const enum ggml_status status =
        ds4_fused_graph_compute(w, *fg, backend, hybrid, "deepseek4-paged");
    const bool engram_upload_failed =
        engram_async && ex->engram_upload && vc.engram_async->take_upload_failure();
    if (!engram_join.finish()) return false;
    if (engram_upload_failed) {
        std::fprintf(stderr, "[deepseek4-paged] in-graph engram upload failed\n");
        return false;
    }
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr,
            "[deepseek4-paged] gathered graph compute failed: status=%d\n",
            (int) status);
        return false;
    }
    if (telemetry) telemetry->full_graph_compute_us += ds4_elapsed_us(compute_t0, Ds4TimingClock::now());
    const auto read_t0 = Ds4TimingClock::now();
    ds4_fused_consume_route_diagnostics(*fg, hybrid, routing_stats, slots);
    out_argmax.resize(lanes);
    rt->readback_batch.clear();
    rt->readback_batch.add(ex->argmax, 0, out_argmax.size() * sizeof(int32_t), out_argmax.data());
    const bool want_capture = spec_hooks && spec_hooks->capture_out && ex->capture && !capture_ids.empty();
    if (want_capture) {
        spec_hooks->capture_out->resize(capture_ids.size() * (size_t) w.n_embd * lanes);
        rt->readback_batch.add(
            ex->capture, 0,
            sizeof(float) * spec_hooks->capture_out->size(),
            spec_hooks->capture_out->data());
    }

    const uint32_t requested_logits = static_cast<uint32_t>(std::count_if(
        logit_lanes, logit_lanes + lanes,
        [](uint8_t requested) { return requested != 0; }));
    if (requested_logits == 0) {
        out_logits.clear();
    } else {
        out_logits.resize((size_t) w.n_vocab * lanes);
        const size_t row_bytes = (size_t) w.n_vocab * sizeof(float);
        if (requested_logits == lanes) {
            rt->readback_batch.add(fg->logits, 0, (size_t) lanes * row_bytes, out_logits.data());
        } else {
            for (uint32_t lane = 0; lane < lanes; ++lane) {
                float * dst_row = out_logits.data() + (size_t) lane * w.n_vocab;
                if (!logit_lanes[lane]) {
                    std::fill_n(dst_row, w.n_vocab, 0.0f);
                    continue;
                }
                rt->readback_batch.add(
                    fg->logits, (size_t) lane * fg->logits->nb[1], row_bytes, dst_row);
            }
        }
    }
    // ds4_fused_graph_compute already synchronized compute, so vc.stage has no
    // uploads in flight and can coalesce all D2H readbacks into one sync.
    rt->readback_batch.execute(backend, vc.stage, nullptr, /*already_synced_compute=*/true);
    if (want_window_rows && !ex->window_layers.empty() &&
        !ex->window_kv_rows.empty() &&
        ex->window_kv_rows.size() == ex->window_score_rows.size() &&
        ex->window_kv_rows.size() % ex->window_layers.size() == 0) {
        Ds4VerifyWindowRows & wrows = *spec_hooks->window_rows;
        wrows.kv.assign((size_t) w.n_layer, {});
        wrows.score.assign((size_t) w.n_layer, {});
        wrows.kv_dev.assign((size_t) w.n_layer, {});
        wrows.score_dev.assign((size_t) w.n_layer, {});
        const size_t per_layer = ex->window_kv_rows.size() / ex->window_layers.size();
        for (size_t i = 0; i < ex->window_layers.size(); ++i) {
            const size_t il = (size_t) ex->window_layers[i];
            wrows.kv_dev[il].assign(ex->window_kv_rows.begin() + i * per_layer,
                                    ex->window_kv_rows.begin() + (i + 1) * per_layer);
            wrows.score_dev[il].assign(ex->window_score_rows.begin() + i * per_layer,
                                       ex->window_score_rows.begin() + (i + 1) * per_layer);
        }
    }
    if (want_residual_dump && ex->residual_dump_layers.size() == (size_t) w.n_layer) {
        residual_dump->reset(w.n_layer, w.n_embd);
        for (int il = 0; il < w.n_layer; ++il) {
            residual_dump->record_layer_from_tensor(
                il, ex->residual_dump_layers[(size_t) il], residual_dump_lane);
        }
    }
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        if (slots[lane] >= 0) continue;
        if (!out_logits.empty()) {
            std::fill_n(out_logits.data() + (size_t) lane * w.n_vocab,
                        w.n_vocab, 0.0f);
        }
        out_argmax[lane] = -1;
    }
    if (telemetry) {
        telemetry->full_graph_read_us += ds4_elapsed_us(read_t0, Ds4TimingClock::now());
        telemetry->total_us += ds4_elapsed_us(step_t0, Ds4TimingClock::now());
    }
    return true;
}

// The rows of a layer-major band in its device residual, laid out like `like`
// (a contiguous F32 [hc_dim, n_tokens] graph tensor). Null when they differ.
static ggml_tensor * ds4_band_residual_view(ggml_context * ctx,
                                             const DeepSeek4LayerMajorBand & band,
                                             const ggml_tensor * like) {
    ggml_tensor * res = band.device_residual;
    if (!res || !like || like->type != GGML_TYPE_F32 || !ggml_is_contiguous(like)) return nullptr;
    const size_t offset = (size_t) band.selection_first * (size_t) res->nb[1];
    if (offset + ggml_nbytes(like) > ggml_nbytes(res)) return nullptr;
    ggml_tensor * v = ggml_view_4d(ctx, res, like->ne[0], like->ne[1], like->ne[2], like->ne[3],
                                   like->nb[1], like->nb[2], like->nb[3], offset);
    if (ggml_backend_view_init(v) != GGML_STATUS_SUCCESS) return nullptr;
    return v;
}

// Chunk size of the shared layer-major prefill attention arena.
static constexpr size_t kDs4PrefillArenaChunk = (size_t) 128 << 20;

// The heterogeneous prefill's routing and hot-owner arenas (completed work).
static void ds4_free_route_and_hot_arenas(MoeHybridStorage * moe_hybrid) {
    if (!moe_hybrid) return;
    if (moe_hybrid->prefill_route_alloc) {
        ggml_gallocr_free(moe_hybrid->prefill_route_alloc);
        moe_hybrid->prefill_route_alloc = nullptr;
    }
    if (moe_hybrid->prefill_hot_alloc) {
        ggml_gallocr_free(moe_hybrid->prefill_hot_alloc);
        moe_hybrid->prefill_hot_alloc = nullptr;
    }
}

static ggml_context * ds4_band_view_ctx() {
    ggml_init_params p{};
    p.mem_size = 4 * ggml_tensor_overhead();
    p.no_alloc = true;
    return ggml_init(p);
}

// Copy rows [first, first + rows) of a device residual ([hc_dim, N] F32)
// from (to_device = false) or to host memory.
static bool ds4_residual_rows_copy(ggml_tensor * residual, int first, int rows,
                                   float * host, bool to_device) {
    ggml_context * vctx = ds4_band_view_ctx();
    ggml_tensor * v = vctx ? ggml_view_2d(vctx, residual, residual->ne[0], rows, residual->nb[1],
                                          (size_t) first * residual->nb[1]) : nullptr;
    const bool ok = v && ggml_backend_view_init(v) == GGML_STATUS_SUCCESS;
    if (ok) {
        const size_t bytes = sizeof(float) * (size_t) residual->ne[0] * (size_t) rows;
        if (to_device) ggml_backend_tensor_set(v, host, 0, bytes);
        else           ggml_backend_tensor_get(v, host, 0, bytes);
    }
    if (vctx) ggml_free(vctx);
    return ok;
}

// Pipelined layer-major prefill keeps up to two bands' routed-expert FFNs
// running on the cold owner, one per HC graph slot (DeepSeek4LayerMajorBand::
// graph_slot). A slot's HC post graph already holds the band's residual,
// split and hot partial; its cold partial lands in block_out_cold, and the
// slot is joined when the next band to use it starts.
struct Ds4PrefillPipelineSlot {
    MoeDeferredColdJoin cold;
    bool pending = false;
    unsigned seq = 0;  // launch order, to join the older slot first
    int layer = -1;
    int first = 0;
    ggml_tensor * device_residual = nullptr;
    DeepSeek4PrefillHcPostGraph * post = nullptr;
};

struct Ds4PrefillPipeline {
    Ds4PrefillPipelineSlot slots[2];
    // Per slot: the staging input on the cold device, the primary-device event
    // recorded after its side-stream input copy, and the cold-device event its
    // cold owner records after copying the partial back.
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_backend_event_t input_events[2] = {nullptr, nullptr};
    ggml_backend_event_t events[2] = {nullptr, nullptr};
    unsigned launches = 0;

    bool init(ggml_backend_t primary_backend, ggml_backend_t cold_backend, int n_embd, int max_rows) {
        ggml_init_params p{};
        p.mem_size = 3 * ggml_tensor_overhead();
        p.no_alloc = true;
        ctx = ggml_init(p);
        if (!ctx) return false;
        for (Ds4PrefillPipelineSlot & slot : slots) {
            slot.cold.input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, max_rows);
        }
        buf = ggml_backend_alloc_ctx_tensors(ctx, cold_backend);
        if (!buf) return false;
        for (int i = 0; i < 2; ++i) {
            input_events[i] = ggml_backend_event_new(ggml_backend_get_device(primary_backend));
            events[i] = ggml_backend_event_new(ggml_backend_get_device(cold_backend));
            if (!input_events[i] || !events[i]) return false;
            slots[i].cold.input_ready = input_events[i];
            slots[i].cold.done = events[i];
        }
        return true;
    }
    ~Ds4PrefillPipeline() {
        for (ggml_backend_event_t e : input_events) if (e) ggml_backend_event_free(e);
        for (ggml_backend_event_t e : events) if (e) ggml_backend_event_free(e);
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

static bool ds4_pipeline_finish(Ds4PrefillPipelineSlot & p, ggml_backend_t backend) {
    if (!p.pending) return true;
    p.pending = false;
    std::string err;
    if (!p.cold.wait(&err)) {
        std::fprintf(stderr, "[deepseek4] pipelined cold FFN failed layer %d: %s\n", p.layer, err.c_str());
        return false;
    }
    ggml_backend_event_wait(backend, p.cold.done);
    if (ggml_backend_graph_compute(backend, p.post->sg.gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[deepseek4] pipelined HC-post compute failed layer %d\n", p.layer);
        return false;
    }
    DeepSeek4LayerMajorBand band;
    band.device_residual = p.device_residual;
    band.selection_first = p.first;
    ggml_context * vctx = ds4_band_view_ctx();
    ggml_tensor * dst = vctx ? ds4_band_residual_view(vctx, band, p.post->sg.hidden_states) : nullptr;
    if (!dst) {
        if (vctx) ggml_free(vctx);
        std::fprintf(stderr, "[deepseek4] pipelined residual view failed layer %d\n", p.layer);
        return false;
    }
    ggml_backend_tensor_copy(p.post->sg.hidden_states, dst);
    ggml_free(vctx);
    return true;
}

// Join every pending slot, older first (on failure: wait them out).
static bool ds4_pipeline_finish_all(Ds4PrefillPipeline & pipe, ggml_backend_t backend, bool ok) {
    Ds4PrefillPipelineSlot * order[2] = {&pipe.slots[0], &pipe.slots[1]};
    if (order[1]->pending && (!order[0]->pending || order[1]->seq < order[0]->seq)) {
        std::swap(order[0], order[1]);
    }
    for (Ds4PrefillPipelineSlot * slot : order) {
        if (ok) {
            ok = ds4_pipeline_finish(*slot, backend);
        } else {
            std::string ignored;
            slot->cold.wait(&ignored);
            slot->pending = false;
        }
    }
    return ok;
}

// A layer-major pass's Engram rows, read on a worker thread ahead of the
// layers that apply them: every band's rows of the first Engram layer, then
// of the next. The tables (V4.1: 2 x 101 GB inside the GGUF) are larger than
// host memory, so these are mostly random drive reads; read in the step they
// stall the pass at each band's first Engram layer. keys[band] has the layout
// ds4_engram_read_keys produces, so the band's step finds it complete.
struct Ds4EngramReadAhead {
    std::vector<std::vector<float>> keys;
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    int done = 0;  // (Engram layer, band) reads completed, in order
    bool failed = false;
    std::atomic<bool> stop{false};
    int n_bands = 0;
    std::string err;

    void start(const DeepSeek4Weights & w, const DeepSeek4EngramTokens & before,
               const int32_t * token_ids, int kv_start, const std::vector<int> & bands) {
        const DeepSeek4EngramRuntime * engram = w.engram_runtime.get();
        n_bands = (int) bands.size();
        keys.resize(bands.size());
        for (size_t bi = 0; bi < bands.size(); ++bi) {
            keys[bi].resize((size_t) engram->n_layers() * (size_t) bands[bi] * engram->key_floats());
        }
        worker = std::thread([this, engram, before, token_ids, kv_start, bands]() {
            for (int l = 0; l < engram->n_layers(); ++l) {
                int first = 0;
                for (size_t bi = 0; bi < bands.size(); ++bi) {
                    if (stop.load(std::memory_order_relaxed)) return;
                    const int count = bands[bi];
                    // The context the band's step would hash from.
                    DeepSeek4EngramTokens ctx = before;
                    for (int t = std::max(0, first - DeepSeek4EngramTokens::kSize); t < first; ++t) {
                        ctx.put(kv_start + t, token_ids[t]);
                    }
                    std::string read_err;
                    const bool ok = engram->read_layer(
                        ctx, token_ids + first, kv_start + first, (size_t) count, l,
                        keys[bi].data() + (size_t) l * (size_t) count * engram->key_floats(), &read_err);
                    {
                        std::lock_guard<std::mutex> lock(mu);
                        if (ok) ++done;
                        else { failed = true; err = read_err; }
                    }
                    cv.notify_all();
                    if (!ok) return;
                    first += count;
                }
            }
        });
    }
    // Waits until band `band`'s rows of Engram layer index `layer` are in.
    bool wait(int band, int layer, DeepSeek4StepTelemetry * telemetry) {
        const auto t0 = Ds4TimingClock::now();
        std::unique_lock<std::mutex> lock(mu);
        const int target = layer * n_bands + band + 1;
        cv.wait(lock, [&] { return done >= target || failed; });
        if (telemetry) telemetry->engram_read_us += ds4_elapsed_us(t0, Ds4TimingClock::now());
        if (done < target) {
            std::fprintf(stderr, "[deepseek4] %s\n", err.c_str());
            return false;
        }
        return true;
    }
    ~Ds4EngramReadAhead() {
        stop.store(true, std::memory_order_relaxed);
        if (worker.joinable()) worker.join();
    }
};

// Dense-owner split, expert-only rank: one layer. Rank 0's FFN input and routes
// arrive, this rank's experts run on them, and the two ranks' outputs are
// summed, for rank 0 alone to use.
static bool ds4_expert_only_ffn(
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        int layer,
        int n_tokens,
        MoeHybridStorage & hybrid,
        Ds4ClusterRuntime & rt,
        DeepSeek4StepTelemetry * telemetry) {
    const int n_embd = w.n_embd;
    const int route_width = ds4_effective_expert_count(w);
    const size_t n_normed = (size_t) n_embd * (size_t) n_tokens;
    std::vector<float> normed, out;
    std::vector<int32_t> selected((size_t) route_width * (size_t) n_tokens);
    std::vector<float> weights(selected.size());
    std::string err;
    if (!ds4_cluster_broadcast_ffn_input(rt, backend, normed, nullptr, n_normed,
                                         selected, weights, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] layer %d FFN input broadcast failed: %s\n",
                     layer, err.c_str());
        return false;
    }
    ds4_cluster_mask_routes(rt, layer, selected.data(), weights.data(), route_width, n_tokens);

    if (std::all_of(selected.begin(), selected.end(), [](int32_t id) { return id < 0; })) {
        out.assign(n_normed, 0.0f);
    } else {
        // A large input arrived on the device (rt.scratch_f32). The packed
        // expert batch reads it there; the token sub-batches need it on the host.
        ggml_context * view_ctx = nullptr;
        ggml_tensor * normed_dev = nullptr;
        if (normed.empty() && rt.scratch_f32) {
            if (moe_expert_major_prefill_enabled(n_tokens)) {
                view_ctx = ds4_band_view_ctx();
                normed_dev = view_ctx ? ggml_view_2d(view_ctx, rt.scratch_f32, n_embd, n_tokens,
                                                     sizeof(float) * (size_t) n_embd, 0) : nullptr;
                if (normed_dev && ggml_backend_view_init(normed_dev) != GGML_STATUS_SUCCESS) normed_dev = nullptr;
            }
            if (!normed_dev) {
                normed.resize(n_normed);
                ggml_backend_tensor_get(rt.scratch_f32, normed.data(), 0, sizeof(float) * n_normed);
            }
        }
        MoeHybridConfig cfg = make_ds4_moe_hybrid_config(w);
        cfg.n_expert_used = route_width;
        // This rank loaded no shared expert, so the descriptor holds none.
        const MoeLayerDesc desc = make_ds4_moe_layer_desc(w.layers[(size_t) layer], w.lora.get());
        ggml_gallocr_t * alloc = n_tokens >= 512 ? &hybrid.prefill_hot_alloc : nullptr;
        const bool ok = eval_ds4_hybrid(
            backend, hybrid.cpu_backend, cfg, desc, &hybrid, hybrid.layers[(size_t) layer], nullptr,
            layer, n_embd, route_width, normed_dev ? nullptr : normed.data(),
            selected.data(), weights.data(), n_tokens, out, alloc, nullptr,
            nullptr, nullptr, telemetry, normed_dev);
        if (view_ctx) ggml_free(view_ctx);
        if (!ok) return false;
    }
    if (out.size() != n_normed ||
        !ds4_cluster_allreduce_layer_host(rt, backend, out.data(), n_embd, n_tokens, layer,
                                          telemetry, &err, /*read_back=*/false)) {
        std::fprintf(stderr, "[deepseek4-cluster] layer %d all-reduce failed: %s\n",
                     layer, err.c_str());
        return false;
    }
    return true;
}

// Dense-owner split, expert-only rank: the forward. Attention, the residual,
// Engram and the output head are rank 0's; this rank adds its experts to each
// layer, in the same order.
static bool ds4_expert_only_step(
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        DeepSeek4Cache & cache,
        MoeHybridStorage * moe_hybrid,
        int n_tokens,
        int kv_start,
        int layer_begin,
        int layer_end,
        std::vector<float> * out_logits,
        Ds4VerifyHooks * verify_hooks,
        DeepSeek4StepTelemetry * telemetry) {
    if (!moe_hybrid) return false;
    for (int il = layer_begin; il < layer_end; ++il) {
        if (!ds4_expert_only_ffn(backend, w, il, n_tokens, *moe_hybrid, *cache.cluster_rt, telemetry)) {
            return false;
        }
    }
    // It adopts every token rank 0 picks: callers get scores of the usual
    // size, all zero, and no captured features.
    if (out_logits && layer_end >= w.n_layer) {
        out_logits->assign((size_t) w.n_vocab, 0.0f);
        if (verify_hooks && verify_hooks->all_logits_out) {
            verify_hooks->all_logits_out->assign((size_t) w.n_vocab * (size_t) n_tokens, 0.0f);
        }
    }
    for (int il = layer_begin; il < layer_end; ++il) {
        ds4_advance_comp_counters(w, cache, il, kv_start + n_tokens);
    }
    cache.cur_pos = kv_start + n_tokens;
    return true;
}

bool deepseek4_step_layer_range(
        ggml_backend_t backend,
        int device,
        const DeepSeek4Weights & w,
        DeepSeek4Cache & cache,
        std::vector<float> & hc_state,
        const float * embed,
        int n_tokens,
        int kv_start,
        int layer_begin,
        int layer_end,
        std::vector<float> * out_logits,
        const int32_t * token_ids,
        DeepSeek4StepTelemetry * telemetry,
        bool allow_decode_graph_reuse,
        Ds4VerifyHooks * verify_hooks,
        MoeHybridStorage * moe_hybrid,
        MoeExpertComputeRuntime * expert_runtime,
        MoeHybridRoutingStats * routing_stats,
        vision::ImageSpanView image_spans,
        DeepSeek4ResidualDump * residual_dump) {
    const auto step_t0 = Ds4TimingClock::now();
    // This band's HC graph slot may still hold an earlier band's pending
    // join: complete it before the slot's graphs are reused.
    if (cache.layer_major_band && cache.layer_major_band->pipeline) {
        const auto join_t0 = Ds4TimingClock::now();
        if (!ds4_pipeline_finish(cache.layer_major_band->pipeline->slots[cache.layer_major_band->graph_slot],
                                 backend)) {
            return false;
        }
        if (telemetry) telemetry->hc_post_ffn_us += ds4_elapsed_us(join_t0, Ds4TimingClock::now());
    }

    bool image_batch = false;
    std::string image_error;
    if (!deepseek4_validate_image_batch(w, cache, moe_hybrid, token_ids,
            n_tokens, kv_start, image_spans, image_batch, image_error) ||
        (image_batch && (!embed || layer_begin != 0 || layer_end != w.n_layer ||
         verify_hooks || expert_runtime ||
         !vision::detail::hip_bias_workspace(backend) ||
         (moe_hybrid && moe_hybrid->cold_backend == backend)))) {
        std::fprintf(stderr, "[deepseek4] image prefill rejected before evaluation: %s\n",
                     image_error.empty() ? "unsupported execution path" : image_error.c_str());
        return false;
    }

    if (!deepseek4_cuda_hc_set_device(device)) {
        std::fprintf(stderr,
                     "[deepseek4] failed to select HC device %d for layer range [%d,%d)\n",
                     device, layer_begin, layer_end);
        return false;
    }

    // ── Partial layer-range forward with HC ─────────────────────────────
    const int n_embd = w.n_embd;
    const int n_hc = w.n_hc;
    const int hc_dim = n_hc * n_embd;
    const bool is_last_shard = (layer_end >= w.n_layer);
    // Expert-parallel cluster: the whole-model fused verify/decode graph
    // carries one in-graph all-reduce per MoE layer once the communicator is
    // attached; otherwise the per-layer loop below reduces host-side.
    const bool cluster_mode = cache.cluster_rt != nullptr;
    // Dense-owner split (--cluster-dense-rank): rank 0 runs the layers as a
    // single box does and sends each one's FFN input; the expert-only rank
    // keeps no residual of its own.
    const bool dense_split = cluster_mode && ds4_cluster_dense_mode(*cache.cluster_rt);
    const bool cluster_fused_ok =
        !cluster_mode || ds4_cluster_fused_graph_available(cache.cluster_rt);
    const bool single_gpu_cluster_hybrid =
        moe_hybrid && !expert_runtime && cluster_mode &&
        moe_hybrid->cold_backend_kind == MoeHybridColdBackend::None &&
        !moe_hybrid->cold_backend && cluster_fused_ok;
    const bool fused_hybrid_ready =
        single_gpu_cluster_hybrid ||
        (moe_hybrid && !expert_runtime &&
         moe_hybrid->materialized_cold_experts &&
         moe_hybrid->cold_backend_kind == MoeHybridColdBackend::Gpu &&
         moe_hybrid->cold_backend && moe_hybrid->cold_backend != backend &&
         cluster_fused_ok);
    const bool wide_verify_candidate =
        n_tokens == DS4_Q5_VERIFY_TOKENS &&
        ds4_env_flag("LUCE_DS4_Q5_VERIFY");
    // With the staggered pre-mix the fused graph verifies token by token
    // (ds4_fused_attention_lanes), so no compressor boundary limits the width
    // of a verify batch (one that asks for every token's logits or argmax). A
    // prefill chunk that only captures DSpark features is not one: it takes
    // the batched prefill below.
    const bool verify_batch = verify_hooks &&
        (verify_hooks->all_logits_out || verify_hooks->argmax_out);
    const int fused_verify_max = deepseek4_fused_verify_max_tokens(w, moe_hybrid);
    const bool fused_verify_width_ok =
        n_tokens <= DS4_CONSERVATIVE_VERIFY_MAX_TOKENS || wide_verify_candidate ||
        (w.hc_staggered_pre && verify_batch && n_tokens <= fused_verify_max);
    const bool fused_verify_candidate =
        (!moe_hybrid || fused_hybrid_ready) &&
        n_tokens >= 2 && fused_verify_width_ok && verify_hooks &&
        layer_begin == 0 && is_last_shard && out_logits &&
        ds4_backend_is_gpu(backend) && ds4_fused_verify_enabled() &&
        // Both ranks of a dense-owner split run the same chunks, and one has
        // this graph: it decides none, only runs a verify batch that neither
        // rank splits (decode_tokenwise_verify).
        (!dense_split || (w.hc_staggered_pre && verify_hooks->all_logits_out && allow_decode_graph_reuse));
    // Fused verify has many preconditions and declining any of them is
    // invisible: the request still decodes, still reports a healthy acceptance
    // rate, and only the throughput differs. Name the failed condition once so
    // a slow DSpark run can be attributed from the log instead of guessed at.
    // (No run has yet tripped this on gfx1151 — it is here so that the next
    // "spec decode is slow" report starts from evidence.)
    if (ds4_fused_verify_enabled() && !fused_verify_candidate && !dense_split &&
        n_tokens >= 2 && layer_begin == 0 && is_last_shard) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr,
                "[deepseek4] LUCE_DS4_FUSED_VERIFY=1 but fused verify is "
                "inactive: n_tokens=%d (cap %d) verify_hooks=%d out_logits=%d "
                "backend_gpu=%d moe_hybrid=%d expert_runtime=%d "
                "materialized_cold=%d cold_backend_kind_gpu=%d "
                "cold_backend_distinct=%d; verify falls back to the dense "
                "full-expert path\n",
                n_tokens, fused_verify_max,
                verify_hooks ? 1 : 0, out_logits ? 1 : 0,
                ds4_backend_is_gpu(backend) ? 1 : 0,
                moe_hybrid ? 1 : 0, expert_runtime ? 1 : 0,
                moe_hybrid && moe_hybrid->materialized_cold_experts ? 1 : 0,
                moe_hybrid && moe_hybrid->cold_backend_kind ==
                    MoeHybridColdBackend::Gpu ? 1 : 0,
                moe_hybrid && moe_hybrid->cold_backend &&
                    moe_hybrid->cold_backend != backend ? 1 : 0);
        }
    }
    // Mixed-owner (hybrid) batched prefill: host hyper-connections per token,
    // one attention graph and one routed-expert pass per layer for the batch.
    // Sparse prefill uses the indexer's top-k on ratio-4 layers; dense prefill
    // attends to every visible compressed row. A verify batch without the fused
    // graph (a dense-owner split) is not one: it runs token by token (below).
    const bool heterogeneous_batched_prefill =
        !fused_verify_candidate && !(dense_split && w.hc_staggered_pre && verify_batch) && moe_hybrid &&
        cache.prefill_mode != PrefillAttentionMode::Exact &&
        n_tokens > 4 && n_tokens <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS &&
        ((layer_begin == 0 && is_last_shard) || cache.layer_major_band) &&
        ds4_backend_is_gpu(backend);
    const bool layer_major_hooks_supported =
        !verify_hooks ||
        (!verify_hooks->all_logits_out && !verify_hooks->argmax_out &&
         !verify_hooks->prefer_argmax_only);
    // The standard layer-major pipeline owns an exact batched compressor.
    // Let it see the wide prompt before the generic boundary splitter turns
    // the request into ratio-sized (typically four-token) forwards. It also
    // owns DSpark feature capture, so the final capture window stays batched.
    const bool standard_layer_major_prefill =
        !w.moe_hybrid && !residual_dump && cache.prefill_mode != PrefillAttentionMode::Exact &&
        n_tokens > 4 && n_tokens <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS &&
        layer_begin == 0 && is_last_shard &&
        ds4_backend_is_gpu(backend) && layer_major_hooks_supported;
    // Both layer-major paths execute layers serially and do not retain an
    // attention graph after each layer completes. Reuse one allocator across
    // the layers instead of keeping one large batch arena per layer. This is
    // especially important for long-context unified-memory systems, where
    // otherwise identical per-layer arenas can evict model pages.
    const bool shared_layer_major_prefill =
        heterogeneous_batched_prefill || standard_layer_major_prefill;
    // These graphs are rebuilt around an owner join on every layer, so tensor
    // metadata addresses can be recycled for different topologies.  Until
    // the full heterogeneous layer is captured as one stable scheduler graph,
    // eager execution prevents a prefill graph entry from being replayed by
    // the following decode/request.  The override is thread-local and scoped
    // to this forward call; decode graph replay is restored on every return.
    ScopedCudaGraphOverrides heterogeneous_prefill_eager_scope(
        heterogeneous_batched_prefill &&
        (image_batch || ds4_env_flag("LUCE_DS4_HYBRID_PREFILL_EAGER")));

    // V4.1 verification (staggered pre-mix): each layer's attention is one
    // graph that runs the single-token decode lane of every token in position
    // order (ds4_run_verify_attention), so the batch may span any number of
    // compressor boundaries; hyper-connections run per token as in decode,
    // and the FFN and output head run once for the whole batch (each routed
    // expert is read once per layer). All products are batch-invariant, so
    // every token matches single-token decode bit for bit.
    const bool decode_tokenwise_verify =
        w.hc_staggered_pre && n_tokens > 1 && verify_hooks &&
        verify_hooks->all_logits_out && allow_decode_graph_reuse &&
        layer_begin == 0 && is_last_shard && out_logits && !image_batch &&
        ds4_backend_is_gpu(backend);

    // A dynamic batch may be supplied by callers other than the DSpark
    // verifier. Split it whenever it spans a learned-compressor boundary:
    // each sub-forward then writes at most one window and, if present, its
    // boundary is the final token. This preserves the same pool/rotate order
    // as sequential execution while retaining safe batched prefixes.
    const bool exact_prefill_band =
        cache.prefill_mode == PrefillAttentionMode::Exact &&
        allow_decode_graph_reuse && !fused_verify_candidate;
    const int first_chunk = std::min(
        deepseek4_safe_compressor_batch_tokens(w, kv_start, n_tokens),
        exact_prefill_band ? 4 : n_tokens);
    const bool exact_multi_token_band =
        exact_prefill_band && n_tokens > 1 && n_tokens <= 4;
    ScopedCudaGraphOverrides verify_invariance_scope(
        /*disable_graphs=*/false, /*mmvq_max_ncols=*/0,
        /*skip_property_check=*/false, /*ds4_mix_mmv_max_tokens=*/0,
        /*mmvq_batch_invariant=*/decode_tokenwise_verify);
    ScopedCudaGraphOverrides exact_mmvq_scope(
        /*disable_graphs=*/false,
        /*mmvq_max_ncols=*/exact_multi_token_band ? 4 : 0);
    if (first_chunk > 0 && first_chunk < n_tokens &&
        !fused_verify_candidate && !heterogeneous_batched_prefill &&
        !standard_layer_major_prefill && !decode_tokenwise_verify) {
        const int input_width = layer_begin == 0 ? n_embd : hc_dim;
        std::vector<float> hc_all;
        std::vector<float> shard_out_all;
        std::vector<float> capture_all;
        std::vector<float> logits_all;
        std::vector<float> last_out;
        hc_all.reserve((size_t) hc_dim * n_tokens);
        if (out_logits && !is_last_shard) {
            shard_out_all.reserve((size_t) hc_dim * n_tokens);
        }
        if (verify_hooks && verify_hooks->capture_out &&
            verify_hooks->capture_layer_ids) {
            capture_all.reserve((size_t) verify_hooks->capture_layer_ids->size() *
                                n_embd * n_tokens);
        }
        if (verify_hooks && verify_hooks->all_logits_out) {
            logits_all.reserve((size_t) w.n_vocab * n_tokens);
        }

        for (int off = 0; off < n_tokens;) {
            const int remaining = n_tokens - off;
            const int chunk = std::min(
                deepseek4_safe_compressor_batch_tokens(w, kv_start + off, remaining),
                exact_prefill_band ? 4 : remaining);
            std::vector<float> chunk_hc;
            std::vector<float> chunk_out;
            std::vector<float> chunk_capture;
            std::vector<float> chunk_logits;
            Ds4VerifyHooks chunk_hooks;
            Ds4VerifyHooks * chunk_hooks_ptr = nullptr;
            if (verify_hooks) {
                chunk_hooks.capture_layer_ids = verify_hooks->capture_layer_ids;
                chunk_hooks.capture_out = verify_hooks->capture_out ? &chunk_capture : nullptr;
                chunk_hooks.all_logits_out = verify_hooks->all_logits_out ? &chunk_logits : nullptr;
                chunk_hooks_ptr = &chunk_hooks;
            }
            if (!deepseek4_step_layer_range(
                    backend, device, w, cache, chunk_hc,
                    embed + (size_t) off * input_width,
                    chunk, kv_start + off, layer_begin, layer_end,
                    out_logits ? &chunk_out : nullptr,
                    token_ids ? token_ids + off : nullptr,
                    telemetry, allow_decode_graph_reuse, chunk_hooks_ptr,
                    moe_hybrid, expert_runtime, routing_stats, image_spans,
                    (off + chunk >= n_tokens) ? residual_dump : nullptr)) {
                return false;
            }
            hc_all.insert(hc_all.end(), chunk_hc.begin(), chunk_hc.end());
            if (out_logits) {
                if (is_last_shard) {
                    last_out = std::move(chunk_out);
                } else {
                    shard_out_all.insert(shard_out_all.end(),
                                         chunk_out.begin(), chunk_out.end());
                }
            }
            capture_all.insert(capture_all.end(),
                               chunk_capture.begin(), chunk_capture.end());
            logits_all.insert(logits_all.end(), chunk_logits.begin(), chunk_logits.end());
            off += chunk;
        }

        hc_state = std::move(hc_all);
        if (out_logits) {
            *out_logits = is_last_shard ? std::move(last_out) : std::move(shard_out_all);
        }
        if (verify_hooks && verify_hooks->capture_out) {
            *verify_hooks->capture_out = std::move(capture_all);
        }
        if (verify_hooks && verify_hooks->all_logits_out) {
            *verify_hooks->all_logits_out = std::move(logits_all);
        }
        return true;
    }

    // Emit only executable leaf ranges. The compressor-boundary wrapper above
    // recursively invokes this function, and marking both parent and children
    // would double-count the phase in external trace summaries.
    const InferencePhase roctx_phase = deepseek4_roctx_layer_phase(
        verify_hooks != nullptr, n_tokens,
        deepseek4_roctx_prefill_phase(
            prefill_attention_mode_name(cache.prefill_mode)));
    const DeepSeek4RoctxRange roctx_range(
        "ds4.layer_range",
        {roctx_phase, n_tokens, layer_begin, layer_end, device});

    if (dense_split && ds4_cluster_is_expert_only_rank(*cache.cluster_rt)) {
        return ds4_expert_only_step(backend, w, cache, moe_hybrid, n_tokens, kv_start,
                                    layer_begin, layer_end, out_logits, verify_hooks, telemetry);
    }

    // Initialize HC state.
    // First shard (layer_begin=0): embed is token embeddings [n_embd × n_tokens],
    //   replicate into n_hc streams.
    // Later shards: embed is full HC state [hc_dim × n_tokens] from previous
    //   shard — either hc_state's own buffer (local in-process handoff) or a
    //   separate buffer (IPC daemon). Detect the alias before any resize, which
    //   would invalidate embed.
    const size_t hc_state_elems = (size_t)hc_dim * (size_t)n_tokens;
    // A layer-major band past layer 0 with a device residual takes its input
    // from the device (or, without the device HC path, copies it down below).
    const bool band_device_input = cache.layer_major_band &&
        cache.layer_major_band->device_residual && layer_begin > 0;
    const bool embed_points_to_hc_state = embed != nullptr && embed == hc_state.data();
    if (hc_state.size() != hc_state_elems) {
        if (embed_points_to_hc_state) {
            std::fprintf(stderr,
                         "[deepseek4] HC boundary state size mismatch for layer range [%d,%d): "
                         "have %zu want %zu\n",
                         layer_begin, layer_end, hc_state.size(), hc_state_elems);
            return false;
        }
        hc_state.resize(hc_state_elems);
    }
    if (layer_begin == 0) {
        // First shard: replicate embedding into all HC streams
        for (int t = 0; t < n_tokens; t++) {
            for (int h = 0; h < n_hc; h++) {
                memcpy(hc_state.data() + (size_t)t * hc_dim + (size_t)h * n_embd,
                       embed + (size_t)t * n_embd, (size_t)n_embd * sizeof(float));
            }
        }
    } else if (band_device_input) {
        // Filled from the band's device residual once the HC path is known.
    } else {
        // Later shard: embed contains full HC state from previous shard
        if (!embed) {
            std::fprintf(stderr, "[deepseek4] missing HC boundary state for layer range [%d,%d)\n",
                         layer_begin, layer_end);
            return false;
        }
        if (!embed_points_to_hc_state) {
            memcpy(hc_state.data(), embed, sizeof(float) * hc_state_elems);
        }
    }

    // Keep HC and graph runtime state per DeepSeek4Cache. This isolates model
    // and shard instances that may execute interleaved in the same process and
    // ties the cached resources to the owning cache's lifetime.
    if (!cache.layer_range_cache) {
        cache.layer_range_cache = new DeepSeek4LayerRangeCache();
    }
    DeepSeek4LayerRangeCache & layer_range_cache = *cache.layer_range_cache;
    // A layer-major pass steps through single layers of the full model: keep
    // the full-range runtime the prompt's other chunks and decode use.
    const DeepSeek4LayerMajorBand * layer_major_band = cache.layer_major_band;
    const int runtime_begin = layer_major_band ? 0 : layer_begin;
    const int runtime_end = layer_major_band ? w.n_layer : layer_end;
    const bool runtime_output = layer_major_band ? true : is_last_shard;
    if (!layer_range_cache.matches(w, backend, device, runtime_begin, runtime_end, runtime_output) &&
        !initialize_layer_range_cache(
            layer_range_cache, backend, device, w, runtime_begin, runtime_end, runtime_output)) {
        return false;
    }

    auto & hc_layer_weights_range = layer_range_cache.hc_layer_weights;
    auto & hc_output_weights_range = layer_range_cache.hc_output_weights;
    auto & hash_routing_tables_range = layer_range_cache.hash_routing_tables;
    auto & cached_attn_allocs = layer_range_cache.cached_attn_allocs;
    auto & cached_decode_attn_hc_pre_graphs = layer_range_cache.cached_decode_attn_hc_pre_graphs;
    auto & cached_decode_ffn_hc_pre_graphs = layer_range_cache.cached_decode_ffn_hc_pre_graphs;
    auto & cached_decode_hc_post_graph = layer_range_cache.cached_decode_hc_post_graph;
    auto & shared_prefill_attn_alloc = layer_range_cache.shared_prefill_attn_alloc;
    const bool alt_graph_slot = cache.layer_major_band && cache.layer_major_band->graph_slot == 1;
    auto & prefill_hc_pre_graph = alt_graph_slot ? layer_range_cache.prefill_hc_pre_graph_alt
                                                 : layer_range_cache.prefill_hc_pre_graph;
    auto & prefill_hc_post_graph = alt_graph_slot ? layer_range_cache.prefill_hc_post_graph_alt
                                                  : layer_range_cache.prefill_hc_post_graph;
    auto & prefill_moe_hc_post_graph = alt_graph_slot ? layer_range_cache.prefill_moe_hc_post_graph_alt
                                                      : layer_range_cache.prefill_moe_hc_post_graph;
    auto & cached_decode_attn_graphs = layer_range_cache.cached_decode_attn_graphs;
    auto & cached_decode_ffn_graphs = layer_range_cache.cached_decode_ffn_graphs;
    auto & cached_decode_output_graph = layer_range_cache.cached_decode_output_graph;
    auto & cached_dynamic_output_alloc = layer_range_cache.cached_dynamic_output_alloc;
    auto & fused_decode_graph_cache = layer_range_cache.fused_decode_graph_cache;
    auto & decode_shared_inputs = layer_range_cache.decode_shared_inputs;

    // Tiny request prefixes comfortably coexist with the verifier's cached
    // q<=8 graphs. Evicting those graphs for every multi-token request turns
    // steady-state speculative decode back into a cold graph-build path. The
    // attention workspace starts its bulk growth regime at 512 tokens, so
    // reserve the destructive cleanup for those genuinely large prefills.
    constexpr int k_bulk_prefill_cleanup_tokens = 512;
    if (shared_layer_major_prefill && kv_start == 0 && layer_begin == 0 &&
        n_tokens >= k_bulk_prefill_cleanup_tokens) {
        ggml_backend_synchronize(backend);
        if (moe_hybrid && moe_hybrid->cold_backend &&
            moe_hybrid->cold_backend != backend) {
            ggml_backend_synchronize(moe_hybrid->cold_backend);
        }
        layer_range_cache.prepare_for_new_prefill();
        if (moe_hybrid) {
            // Speculative verification also owns per-layer q<=8 MoE graph
            // caches outside DeepSeek4LayerRangeCache. They can retain enough
            // primary VRAM to make the next 2K-token attention arena fail,
            // especially when the full cold verifier stack is duplicated.
            moe_hybrid->release_graph_caches();
            moe_hybrid->release_prefill_arenas();
        }
        // Gallocr teardown does not return cached operator temporaries to
        // the driver. Retire backend captures/memos and trim free pool blocks
        // before allocating the new bulk-prefill scratch on either owner.
        if (ds4_image_capable(w)) {
            ggml_backend_cuda_trim_pool(backend);
            if (moe_hybrid && moe_hybrid->cold_backend &&
                moe_hybrid->cold_backend != backend) {
                ggml_backend_cuda_trim_pool(moe_hybrid->cold_backend);
            }
        }
        std::fprintf(stderr,
                     "[deepseek4] released prior decode/tail arenas before "
                     "new layer-major prefill\n");
    }

    // Per-layer execution with CPU-side HC
    DeepSeek4LayerRangeScratch & scratch = layer_range_cache.scratch;
    const int n_expert_used = ds4_effective_expert_count(w);
    scratch.ensure(w.ctx, n_tokens, n_embd, n_hc, n_expert_used);
    const bool trace_prefill =
        heterogeneous_batched_prefill &&
        ds4_env_flag("LUCE_DS4_PREFILL_TRACE");
    if (trace_prefill) {
        std::fprintf(stderr,
                     "[deepseek4-prefill-trace] step begin pos=%d tokens=%d\n",
                     kv_start, n_tokens);
    }

    // Large full-model prefill batches use the device-resident layer-major
    // pipeline. DSpark verification remains on its exact q=2..4 path below.
    if (standard_layer_major_prefill) {
        const int prc = ds4_try_layer_major_prefill(
            fused_decode_graph_cache, backend, w, cache,
            hc_layer_weights_range, hc_output_weights_range,
            hash_routing_tables_range, scratch.hash_expert_ids, embed,
            n_tokens, kv_start, out_logits, token_ids, verify_hooks,
            telemetry, image_batch ? image_spans : vision::ImageSpanView{});
        if (prc < 0) return false;
        if (prc > 0) {
            if (telemetry) {
                telemetry->total_us += ds4_elapsed_us(
                    step_t0, Ds4TimingClock::now());
            }
            return true;
        }
    }
    // Only the two batched prefill paths know about image rows.
    if (image_batch && !heterogeneous_batched_prefill) {
        std::fprintf(stderr, "[deepseek4] image prefill has no batched path for this configuration\n");
        return false;
    }

    // The batched verifier graph is also the only whole-model graph that can
    // currently own tensors on both GPU backends.  Reuse it for q=1 hybrid
    // decode so native AR does not fall back to 43 host-synchronized FFN
    // calls.  DSpark prefill also needs this q=1 path: feature-capture hooks
    // must not silently force it back to the numerically different per-layer
    // implementation, otherwise the first speculative seed can diverge from
    // native AR before the drafter has run at all.
    const bool fused_hybrid_decode =
        fused_hybrid_ready && n_tokens == 1 && allow_decode_graph_reuse &&
        ds4_env_flag("LUCE_DS4_FUSED_HYBRID_DECODE");
    std::vector<int> fused_hybrid_decode_capture_ids;
    Ds4VerifyHooks fused_hybrid_decode_hooks;
    if (fused_hybrid_decode && !verify_hooks) {
        fused_hybrid_decode_hooks.capture_layer_ids =
            &fused_hybrid_decode_capture_ids;
    }
    Ds4VerifyHooks * fused_graph_hooks =
        (fused_hybrid_decode && !verify_hooks)
            ? &fused_hybrid_decode_hooks : verify_hooks;
    if ((!moe_hybrid || fused_hybrid_ready) &&
        ((n_tokens >= 2 && fused_verify_width_ok && verify_hooks) ||
         fused_hybrid_decode) &&
        layer_begin == 0 && is_last_shard &&
        out_logits && ds4_backend_is_gpu(backend) && ds4_fused_verify_enabled()) {
        const bool q1_feature_capture =
            n_tokens == 1 && verify_hooks && verify_hooks->capture_out;
        // q=1 target-feature capture walks many prompt-position shapes. Keep
        // it separate from q>=2 verification so prefill cannot evict the
        // expensive warm q=3/q=4 verifier working set.
        Ds4FusedVerifyCache & graph_cache = q1_feature_capture
            ? layer_range_cache.fused_capture_graph_cache
            : layer_range_cache.fused_verify_graph_cache;
        const int vrc = ds4_try_fused_verify_step(
            graph_cache, q1_feature_capture, fused_decode_graph_cache,
            backend, w, cache,
            hc_layer_weights_range, hc_output_weights_range, hash_routing_tables_range,
            scratch.hash_expert_ids, embed, n_tokens, kv_start, *out_logits, token_ids,
            fused_graph_hooks, telemetry, fused_hybrid_ready ? moe_hybrid : nullptr,
            routing_stats, residual_dump);
        if (dense_split && cache.cluster_rt->fast && cache.cluster_rt->fast->failed()) {
            cache.cluster_rt->node_error = "fast reduce stalled";   // no sum came back
        }
        static bool path_told[2] = {};
        if (dense_split && vrc >= 0 && !path_told[vrc > 0]) {
            path_told[vrc > 0] = true;
            std::fprintf(stderr, "[deepseek4-cluster] rank 0 decodes %s\n", vrc > 0
                ? "through the fused graph" : "layer by layer: the fused graph could not be built");
        }
        if (cluster_mode && !cache.cluster_rt->node_error.empty()) {
            std::fprintf(stderr, "[deepseek4-cluster] in-graph collective failed: %s\n",
                         cache.cluster_rt->node_error.c_str());
            cache.cluster_rt->node_error.clear();
            return false;
        }
        if (vrc < 0) return false;
        if (vrc > 0) {
            const int np = kv_start + n_tokens;
            for (int il = layer_begin; il < layer_end; ++il) {
                ds4_advance_comp_counters(w, cache, il, np);
            }
            cache.cur_pos = np;
            if (telemetry) telemetry->total_us += ds4_elapsed_us(step_t0, Ds4TimingClock::now());
            return true;
        }
        // The generic dynamic graph cannot safely span a learned-compressor
        // boundary. A fused candidate deliberately bypassed the splitter
        // above because the fused graph models that boundary explicitly. If
        // graph construction was unavailable, fail closed instead of running
        // an unsafe dynamic batch or silently degrading into q=3 + q=1.
        // (A dense-owner split's chunks are all safe on the per-layer path.)
        if (!dense_split && ((first_chunk > 0 && first_chunk < n_tokens) ||
                             n_tokens > DS4_CONSERVATIVE_VERIFY_MAX_TOKENS)) {
            std::fprintf(stderr,
                         "[ds4-fused-verify] safe graph unavailable for q=%d\n",
                         n_tokens);
            return false;
        }
    }
    std::vector<float> fused_debug_logits;
    if (!moe_hybrid && !residual_dump && n_tokens == 1 && allow_decode_graph_reuse && layer_begin == 0 && is_last_shard &&
        !(verify_hooks && verify_hooks->capture_layer_ids &&
          verify_hooks->capture_out) &&
        out_logits && ds4_backend_is_gpu(backend) &&
        ds4_fused_decode_enabled(w)) {
        const int rc = ds4_try_fused_decode_step(
            fused_decode_graph_cache, backend, w, cache, hc_layer_weights_range,
            hc_output_weights_range, hash_routing_tables_range, scratch.hash_expert_ids,
            embed, kv_start, *out_logits, token_ids, telemetry);
        if (rc < 0) return false;
        if (rc > 0) {
            const int np = kv_start + 1;
            for (int il = layer_begin; il < layer_end; ++il) {
                const uint32_t ratio = w.compress_ratios[il];
                if (ratio <= 0 || (np % (int) ratio) != 0) continue;
                ds4_advance_comp_counters(w, cache, il, np);
            }
            cache.cur_pos = np;
            if (telemetry) telemetry->total_us += ds4_elapsed_us(step_t0, Ds4TimingClock::now());
            return true;
        }
    }
    std::vector<float> & cur = scratch.cur;
    std::vector<float> & ffn_working = scratch.ffn_working;
    std::vector<float> & hc_post = scratch.hc_post;
    std::vector<float> & hc_comb = scratch.hc_comb;
    std::vector<float> & next_hc = scratch.next_hc;
    std::vector<float> & attn_out_host = scratch.attn_out_host;
    std::vector<float> & ffn_out_host = scratch.ffn_out_host;
    std::vector<int32_t> & hash_expert_ids_host = scratch.hash_expert_ids;
    // Verification hooks need per-position captures and logits. The cached
    // single-token decode graphs only expose the final decode outputs, so
    // honor the caller's request to take the dynamic path for verification.
    const bool reuse_decode_graphs = n_tokens == 1 && allow_decode_graph_reuse;
    Ds4DecodeSharedInputs * shared_inputs = nullptr;
    if (reuse_decode_graphs && ds4_backend_is_gpu(backend) &&
        decode_shared_inputs.ensure(w, backend)) {
        decode_shared_inputs.set_step(w, kv_start);
        shared_inputs = &decode_shared_inputs;
    }

    // Engram rows only for a range that holds an Engram layer (a layer-major
    // pass steps through the others too).
    bool range_has_engram = false;
    for (int il = layer_begin; il < layer_end && w.engram_runtime; ++il) {
        range_has_engram = range_has_engram || w.engram_runtime->layer_index(il) >= 0;
    }
    std::vector<float> engram_keys_local;
    std::vector<float> * band_engram_keys =
        layer_major_band ? layer_major_band->engram_keys : nullptr;
    const bool band_keys_hit = range_has_engram && band_engram_keys && !band_engram_keys->empty();
    if (range_has_engram && !band_keys_hit) {
        if (!ds4_engram_read_keys(w, cache.engram_tokens, token_ids, kv_start, n_tokens,
                                  engram_keys_local, telemetry)) {
            return false;
        }
        if (band_engram_keys) *band_engram_keys = std::move(engram_keys_local);
    }
    std::vector<float> & engram_keys_mut =
        band_engram_keys && range_has_engram ? *band_engram_keys : engram_keys_local;
    // The band's keys hold every Engram layer's rows: one broadcast per band.
    uint8_t * keys_shared = band_engram_keys && range_has_engram && layer_major_band
        ? layer_major_band->engram_keys_shared : nullptr;
    if (cache.cluster_rt && !dense_split && range_has_engram && !(keys_shared && *keys_shared)) {
        // Engram tables live on rank 0: its rows replace every other rank's.
        // (A dense-owner split's expert-only rank has no use for them.)
        const auto bcast_t0 = Ds4TimingClock::now();
        std::string bcast_err;
        if (!ds4_cluster_broadcast_host(*cache.cluster_rt, backend, engram_keys_mut.data(),
                                        engram_keys_mut.size(), &bcast_err)) {
            std::fprintf(stderr, "[deepseek4-cluster] Engram row broadcast failed: %s\n",
                         bcast_err.c_str());
            return false;
        }
        if (keys_shared) *keys_shared = 1;
        if (telemetry) telemetry->engram_read_us += ds4_elapsed_us(bcast_t0, Ds4TimingClock::now());
    }
    const std::vector<float> & engram_keys = engram_keys_mut;
    if (!layer_range_cache.index_selection.ensure(
            backend, w, layer_major_band ? layer_major_band->selection_columns : n_tokens)) {
        std::fprintf(stderr, "[deepseek4] index selection store allocation failed\n");
        return false;
    }
    if (layer_range_cache.index_selection_generation != layer_range_cache.index_selection.generation) {
        // Cached decode graphs view the store: rebuild them over the new one.
        for (auto & per_layer : cached_decode_attn_graphs) {
            for (auto & graph : per_layer) graph.free();
            per_layer.clear();
        }
        layer_range_cache.decode_attn_cache_bytes = 0;
        layer_range_cache.index_selection_generation = layer_range_cache.index_selection.generation;
    }

    bool backend_decode_hc_supported = true;
    for (int il = layer_begin; il < layer_end; ++il) {
        const DeepSeek4Layer & L = w.layers[(size_t)il];
        const HcLayerWeightsCpu & hc_lw = hc_layer_weights_range[(size_t)il];
        if (!hc_fn_device_ptr(hc_lw.attn, L.hc_attn_fn) ||
            !hc_fn_device_ptr(hc_lw.ffn, L.hc_ffn_fn)) {
            backend_decode_hc_supported = false;
            break;
        }
    }
    // The staggered pre-mix (see ds4_hc_collapse) carries the previous
    // sub-block's coefficients from layer 0 (host-side: [n_hc] per token).
    const bool staggered_pre = w.hc_staggered_pre;
    std::vector<float> * carried_pre = layer_major_band ? layer_major_band->staggered_pre : nullptr;
    if (staggered_pre &&
        ((!carried_pre && (layer_begin != 0 || layer_end != w.n_layer)) || n_hc > 4 ||
         (carried_pre && carried_pre->size() != (size_t) n_tokens * (size_t) n_hc))) {
        std::fprintf(stderr, "[deepseek4] staggered hyper-connections need the full layer range "
                     "or a layer-major pass (got %d..%d)\n", layer_begin, layer_end);
        return false;
    }
    std::vector<float> hc_prev_pre, hc_own_pre;
    if (staggered_pre && carried_pre) {
        hc_prev_pre = *carried_pre;
    } else if (staggered_pre) {
        hc_prev_pre.assign((size_t) n_tokens * (size_t) n_hc, 0.0f);
        for (int t = 0; t < n_tokens; ++t) hc_prev_pre[(size_t) t * n_hc] = 1.0f;
    }
    const bool use_backend_decode_hc =
        reuse_decode_graphs &&
        ds4_backend_is_gpu(backend) &&
        backend_decode_hc_supported && !staggered_pre;
    const bool use_backend_decode_hc_direct = use_backend_decode_hc && ds4_backend_is_hip(backend);
    const bool use_backend_decode_hc_graph =
        use_backend_decode_hc && !use_backend_decode_hc_direct;
    // Batched prefill mixes the hyper-connections on the device: by default
    // with the staggered pre-mix (V4.1), opt-in for V4.
    // LUCE_DS4_HYBRID_PREFILL_GPU_HC=0|1 overrides.
    const char * prefill_gpu_hc_env = std::getenv("LUCE_DS4_HYBRID_PREFILL_GPU_HC");
    const bool use_backend_prefill_hc =
        heterogeneous_batched_prefill &&
        (prefill_gpu_hc_env ? ds4_env_flag("LUCE_DS4_HYBRID_PREFILL_GPU_HC") : staggered_pre);
    // The device pre graph takes the previous coefficients and hands its own
    // back ([pre | post | comb] split rows) for the next sub-block.
    const auto set_prev_hc_pre = [&](DeepSeek4PrefillHcPreGraph & g) {
        if (staggered_pre) {
            ggml_backend_tensor_set(g.prev_pre, hc_prev_pre.data(), 0, sizeof(float) * hc_prev_pre.size());
        }
    };
    const auto take_own_hc_pre = [&](DeepSeek4PrefillHcPreGraph & g) {
        if (!staggered_pre) return;
        const int64_t mix_dim = g.split->ne[0];
        std::vector<float> split((size_t) mix_dim * (size_t) n_tokens);
        ggml_backend_tensor_get(g.split, split.data(), 0, sizeof(float) * split.size());
        for (int t = 0; t < n_tokens; ++t) {
            std::memcpy(hc_prev_pre.data() + (size_t) t * n_hc, split.data() + (size_t) t * mix_dim,
                        sizeof(float) * (size_t) n_hc);
        }
    };
    ggml_tensor * hc_state_backend = nullptr;
    if (use_backend_prefill_hc) {
        if (!ds4_fused_ensure_fn_mirrors(
                fused_decode_graph_cache, backend, w,
                hc_layer_weights_range, hc_output_weights_range) ||
            !build_prefill_hc_post_graph(
                prefill_hc_post_graph, backend, w, n_tokens) ||
            // A dense-owner split sums the owners in host memory (below).
            (moe_hybrid && !dense_split && !build_prefill_hc_post_graph(
                prefill_moe_hc_post_graph, backend, w, n_tokens,
                /*owner_join=*/true, cache.cluster_rt))) {
            std::fprintf(stderr,
                         "[deepseek4-prefill] batched GPU HC initialization failed\n");
            return false;
        }
        bool from_device = false;
        if (band_device_input) {
            ggml_context * vctx = ds4_band_view_ctx();
            ggml_tensor * src = vctx ? ds4_band_residual_view(
                vctx, *cache.layer_major_band, prefill_hc_post_graph.residual_hc) : nullptr;
            if (src) {
                ggml_backend_tensor_copy(src, prefill_hc_post_graph.residual_hc);
                from_device = true;
            }
            if (vctx) ggml_free(vctx);
            if (!from_device) {
                std::fprintf(stderr, "[deepseek4] band residual view mismatch layer %d\n", layer_begin);
                return false;
            }
        }
        if (!from_device) {
            ggml_backend_tensor_set(prefill_hc_post_graph.residual_hc,
                                    hc_state.data(), 0,
                                    sizeof(float) * hc_state.size());
        }
        hc_state_backend = prefill_hc_post_graph.residual_hc;
    } else if (use_backend_decode_hc_graph || use_backend_decode_hc_direct) {
        if (!cached_decode_hc_post_graph.valid() ||
            cached_decode_hc_post_graph.owner_ctx != w.ctx ||
            cached_decode_hc_post_graph.backend != backend) {
            if (!build_cached_decode_hc_post_graph(cached_decode_hc_post_graph, backend, w)) {
                return false;
            }
        }
        ggml_backend_tensor_set(cached_decode_hc_post_graph.residual_hc,
                                hc_state.data(), 0, sizeof(float) * hc_state.size());
        hc_state_backend = cached_decode_hc_post_graph.residual_hc;
    }
    if (band_device_input && !use_backend_prefill_hc) {
        if (!ds4_residual_rows_copy(cache.layer_major_band->device_residual,
                                    cache.layer_major_band->selection_first, n_tokens,
                                    hc_state.data(), /*to_device=*/false)) {
            return false;
        }
        if (hc_state_backend) {
            ggml_backend_tensor_set(hc_state_backend, hc_state.data(), 0, sizeof(float) * hc_state.size());
        }
    }
    const auto capture_requested = [&](int layer) {
        if (!verify_hooks || !verify_hooks->capture_layer_ids ||
            !verify_hooks->capture_out) {
            return false;
        }
        const std::vector<int> & ids = *verify_hooks->capture_layer_ids;
        return std::find(ids.begin(), ids.end(), layer) != ids.end();
    };
    const auto capture_hc_layer = [&](int layer, const float * state) {
        if (!state || !capture_requested(layer)) return;
        const std::vector<int> & ids = *verify_hooks->capture_layer_ids;
        std::vector<float> & capture = *verify_hooks->capture_out;
        if ((int) capture.size() != (int) ids.size() * n_embd * n_tokens) {
            capture.assign(
                (size_t) ids.size() * n_embd * n_tokens, 0.0f);
        }
        for (size_t ci = 0; ci < ids.size(); ++ci) {
            if (ids[ci] != layer) continue;
            for (int t = 0; t < n_tokens; ++t) {
                float * dst = capture.data() +
                    (size_t) t * ids.size() * n_embd + ci * n_embd;
                const float * hs = state + (size_t) t * hc_dim;
                for (int d = 0; d < n_embd; ++d) {
                    float sum = 0.0f;
                    for (int h = 0; h < n_hc; ++h) {
                        sum += hs[(size_t) h * n_embd + d];
                    }
                    dst[d] = sum / (float) n_hc;
                }
            }
        }
    };
    if (residual_dump && layer_begin == 0) {
        residual_dump->reset(w.n_layer, n_embd);
    }
    for (int il = layer_begin; il < layer_end; ++il) {
        const DeepSeek4Layer & L = w.layers[(size_t)il];
        DeepSeek4LayerCache & lc = cache.layers[(size_t)il];
        DeepSeek4LayerCache & comp_lc = ds4_comp_cache(cache, w, il);
        const HcLayerWeightsCpu & hc_lw = hc_layer_weights_range[(size_t)il];
        const int ratio = (int)w.compress_ratios[il];
        bool hash_routed = false;
        bool ffn_deferred = false;
        Ds4PrefillPipeline * pipe = cache.layer_major_band
            ? cache.layer_major_band->pipeline : nullptr;
        const ggml_tensor * attn_in_backend = nullptr;
        const ggml_tensor * ffn_in_backend = nullptr;
        const ggml_tensor * attn_post_backend = nullptr;
        const ggml_tensor * attn_comb_backend = nullptr;
        const ggml_tensor * ffn_post_backend = nullptr;
        const ggml_tensor * ffn_comb_backend = nullptr;
        const ggml_tensor * attn_split_backend = nullptr;
        const ggml_tensor * ffn_split_backend = nullptr;
        if (trace_prefill) {
            std::fprintf(stderr,
                         "[deepseek4-prefill-trace] layer=%d attention begin\n",
                         il);
        }
        const bool engram_layer = w.engram_runtime && w.engram_runtime->layer_index(il) >= 0;
        // The residual copies stay in host memory on the staggered pre-mix
        // paths, the only ones a model with Engram layers takes.
        bool engram_done_on_device = false;
        if (ds4_engram_on_device() && !engram_keys.empty() && use_backend_prefill_hc && hc_state_backend &&
            engram_layer) {
            if (hc_state_backend != prefill_hc_post_graph.residual_hc) {
                ggml_backend_tensor_copy(hc_state_backend, prefill_hc_post_graph.residual_hc);
                hc_state_backend = prefill_hc_post_graph.residual_hc;
            }
            if (!ds4_engram_apply_device(backend, w, il, engram_keys, prefill_hc_post_graph.residual_hc,
                                         n_tokens, layer_range_cache.engram_apply, telemetry,
                                         token_ids)) {
                return false;
            }
            engram_done_on_device = true;
        }
        if (engram_layer && !engram_done_on_device && !engram_keys.empty() && use_backend_prefill_hc &&
            hc_state_backend) {
            // Engram adds to the residual on the host: bring it over and back.
            ggml_backend_tensor_get(hc_state_backend, hc_state.data(), 0, sizeof(float) * hc_state.size());
        }
        if (!engram_done_on_device && !engram_keys.empty() &&
            ((hc_state_backend && !use_backend_prefill_hc) ||
             !ds4_engram_apply_host(backend, w, il, engram_keys, hc_state.data(), n_tokens,
                                    layer_range_cache.engram_apply, telemetry, token_ids))) {
            if (hc_state_backend) {
                std::fprintf(stderr, "[deepseek4] engram needs the host hyper-connection path\n");
            }
            return false;
        }
        if (engram_layer && !engram_done_on_device && !engram_keys.empty() && use_backend_prefill_hc &&
            hc_state_backend) {
            ggml_backend_tensor_set(prefill_hc_post_graph.residual_hc, hc_state.data(), 0,
                                    sizeof(float) * hc_state.size());
            hc_state_backend = prefill_hc_post_graph.residual_hc;
        }

        // ── HC pre (attention) ──────────────────────────────────────
        const auto hc_pre_attn_t0 = Ds4TimingClock::now();
        if (use_backend_prefill_hc) {
            const auto hc_pre_attn_build_t0 = Ds4TimingClock::now();
            if (!build_prefill_hc_pre_graph(
                    prefill_hc_pre_graph, backend, w,
                    fused_decode_graph_cache.fn_attn_f16[(size_t)il],
                    L.hc_attn_base, hc_lw.attn.scale_data.data(),
                    il, /*ffn=*/false, n_tokens, staggered_pre)) {
                std::fprintf(stderr,
                             "[deepseek4-prefill] batched HC-pre build failed "
                             "layer %d attn\n", il);
                return false;
            }
            if (telemetry) telemetry->hc_pre_build_us += ds4_elapsed_us(
                hc_pre_attn_build_t0, Ds4TimingClock::now());
            ggml_backend_tensor_copy(hc_state_backend,
                                     prefill_hc_pre_graph.sg.inp_embed);
            set_prev_hc_pre(prefill_hc_pre_graph);
            const auto hc_pre_attn_compute_t0 = Ds4TimingClock::now();
            if (ggml_backend_graph_compute(
                    backend, prefill_hc_pre_graph.sg.gf) !=
                GGML_STATUS_SUCCESS) {
                std::fprintf(stderr,
                             "[deepseek4-prefill] batched HC-pre compute failed "
                             "layer %d attn\n", il);
                return false;
            }
            take_own_hc_pre(prefill_hc_pre_graph);
            if (telemetry) telemetry->hc_pre_compute_us += ds4_elapsed_us(
                hc_pre_attn_compute_t0, Ds4TimingClock::now());
            attn_in_backend = prefill_hc_pre_graph.sg.hidden_states;
            attn_split_backend = prefill_hc_pre_graph.split;
        } else if (use_backend_decode_hc_direct) {
            auto & cached = cached_decode_attn_hc_pre_graphs[(size_t)il];
            if (!cached.valid() ||
                cached.owner_ctx != w.ctx ||
                cached.backend != backend ||
                cached.layer_idx != il ||
                cached.ffn) {
                const auto hc_pre_attn_build_t0 = Ds4TimingClock::now();
                if (!build_cached_decode_hc_pre_graph(cached, backend, w, L, hc_lw.attn.scale_data.data(), il, false)) {
                    std::fprintf(stderr, "[deepseek4] cached hc-pre graph alloc failed layer %d attn\n", il);
                    return false;
                }
                if (telemetry) telemetry->hc_pre_build_us += ds4_elapsed_us(hc_pre_attn_build_t0, Ds4TimingClock::now());
            }
            const auto hc_pre_attn_compute_t0 = Ds4TimingClock::now();
            if (!ds4_try_gpu_hc_pre_device(cached.sg.hidden_states,
                                           cached.post,
                                           cached.comb,
                                           backend,
                                           il,
                                           false,
                                           hc_state_backend,
                                           L.hc_attn_fn,
                                           hc_fn_device_ptr(hc_lw.attn, L.hc_attn_fn),
                                           L.hc_attn_scale,
                                           L.hc_attn_base,
                                           hc_lw.attn.scale_data.data(),
                                           hc_lw.attn.base_data.data(),
                                           n_embd,
                                           n_hc,
                                           w.n_hc_sinkhorn_iter,
                                           w.hc_eps)) {
                std::fprintf(stderr, "[deepseek4] direct hc-pre compute failed layer %d attn\n", il);
                return false;
            }
            if (telemetry) telemetry->hc_pre_compute_us += ds4_elapsed_us(hc_pre_attn_compute_t0, Ds4TimingClock::now());
            attn_in_backend = cached.sg.hidden_states;
            attn_post_backend = cached.post;
            attn_comb_backend = cached.comb;
        } else if (use_backend_decode_hc_graph) {
            auto & cached = cached_decode_attn_hc_pre_graphs[(size_t)il];
            if (!cached.valid() ||
                cached.owner_ctx != w.ctx ||
                cached.backend != backend ||
                cached.layer_idx != il ||
                cached.ffn) {
                const auto hc_pre_attn_build_t0 = Ds4TimingClock::now();
                if (!build_cached_decode_hc_pre_graph(cached, backend, w, L, hc_lw.attn.scale_data.data(), il, false)) {
                    std::fprintf(stderr, "[deepseek4] cached hc-pre graph alloc failed layer %d attn\n", il);
                    return false;
                }
                if (telemetry) telemetry->hc_pre_build_us += ds4_elapsed_us(hc_pre_attn_build_t0, Ds4TimingClock::now());
            }
            const auto hc_pre_attn_input_t0 = Ds4TimingClock::now();
            ggml_backend_tensor_copy(hc_state_backend, cached.sg.inp_embed);
            if (telemetry) telemetry->hc_pre_input_us += ds4_elapsed_us(hc_pre_attn_input_t0, Ds4TimingClock::now());
            const auto hc_pre_attn_compute_t0 = Ds4TimingClock::now();
            if (ggml_backend_graph_compute(backend, cached.sg.gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "[deepseek4] cached hc-pre compute failed layer %d attn\n", il);
                return false;
            }
            if (telemetry) telemetry->hc_pre_compute_us += ds4_elapsed_us(hc_pre_attn_compute_t0, Ds4TimingClock::now());
            attn_in_backend = cached.sg.hidden_states;
            attn_post_backend = cached.post;
            attn_comb_backend = cached.comb;
        } else {
            hc_pre_batch(cur, hc_post, hc_comb,
                         hc_state.data(), hc_lw.attn, L.hc_attn_fn,
                         n_tokens, n_embd, n_hc, w.n_hc_sinkhorn_iter, w.hc_eps,
                         staggered_pre ? &hc_own_pre : nullptr);
            if (staggered_pre) {
                for (int t = 0; t < n_tokens; ++t) {
                    ds4_hc_collapse(cur.data() + (size_t) t * n_embd,
                                     hc_state.data() + (size_t) t * hc_dim,
                                     hc_prev_pre.data() + (size_t) t * n_hc, n_embd, n_hc);
                }
                hc_prev_pre.swap(hc_own_pre);
            }
        }
        if (telemetry) telemetry->hc_pre_attn_us += ds4_elapsed_us(hc_pre_attn_t0, Ds4TimingClock::now());
        if (residual_dump) {
            if (attn_in_backend) {
                residual_dump->record_layer_from_tensor(il, attn_in_backend, n_tokens - 1);
            } else {
                residual_dump->record_layer(
                    il, cur.data() + (size_t)(n_tokens - 1) * (size_t)n_embd, n_embd);
            }
        }

        // ── Build & run attention graph ─────────────────────────────
        {
            const int token_pos = kv_start + n_tokens - 1;
            const bool reuse_decode_attn = reuse_decode_graphs;
            ggml_tensor * attn_out = nullptr;
            ggml_cgraph * gf = nullptr;
            ggml_context * ctx = nullptr;
            DeepSeek4CachedDecodeAttnGraph * cached_attn = nullptr;

            const bool exact_tokenwise_prefill =
                !reuse_decode_attn && !decode_tokenwise_verify && n_tokens > 1 &&
                cache.prefill_mode == PrefillAttentionMode::Exact;
            if (decode_tokenwise_verify) {
                if (!ds4_run_verify_attention(
                        backend, w, L, lc, comp_lc, il, cur.data(), n_tokens, kv_start,
                        attn_out_host, cached_attn_allocs[(size_t) il],
                        verify_hooks->window_rows, layer_range_cache.index_selection, telemetry)) {
                    return false;
                }
            } else if (exact_tokenwise_prefill) {
                const DeepSeek4AttentionImpl attention_impl =
                    cache.prefill_mode == PrefillAttentionMode::Sparse
                        ? DeepSeek4AttentionImpl::SparseFlash
                        : DeepSeek4AttentionImpl::Explicit;
                if (!ds4_run_exact_tokenwise_prefill_attention(
                        backend, w, L, lc, comp_lc, il, cur.data(), n_tokens, kv_start,
                        attention_impl, attn_out_host,
                        cached_attn_allocs[(size_t) il], layer_range_cache.index_selection,
                        telemetry)) {
                    return false;
                }
            } else if (reuse_decode_attn) {
                const int n_raw = std::min(kv_start + 1, w.n_swa);
                const int n_comp_attn = (ratio > 0) ? ds4_comp_rows_used(comp_lc.comp_kv, ds4_committed_comp_rows(w, comp_lc.n_comp), ratio, token_pos) : 0;
                const int n_index_comp = comp_lc.index_comp_kv ? ds4_comp_rows_used(comp_lc.index_comp_kv, ds4_committed_comp_rows(w, comp_lc.n_index_comp), ratio, token_pos) : 0;
                const bool attn_flush = ratio > 0 && (((token_pos + 1) % ratio) == 0);
                const bool index_flush = ratio == 4 && (((token_pos + 1) % ratio) == 0);
                auto & per_layer = cached_decode_attn_graphs[(size_t)il];
                auto it = std::find_if(per_layer.begin(), per_layer.end(),
                    [&](const DeepSeek4CachedDecodeAttnGraph & candidate) {
                        return candidate.valid() &&
                               candidate.owner_ctx == w.ctx &&
                               candidate.backend == backend &&
                               candidate.layer_idx == il &&
                               candidate.n_raw == n_raw &&
                               candidate.n_comp_attn == n_comp_attn &&
                               candidate.n_index_comp == n_index_comp &&
                               candidate.attn_flush == attn_flush &&
                               candidate.index_flush == index_flush;
                    });
                if (it == per_layer.end()) {
                    if (per_layer.size() >= 20) {
                        layer_range_cache.decode_attn_cache_bytes -= std::min(
                            layer_range_cache.decode_attn_cache_bytes,
                            per_layer.front().device_bytes);
                        per_layer.front().free();
                        per_layer.erase(per_layer.begin());
                    }
                    // Make room first, reserving the largest graph cached so
                    // far so a bigger shape does not fail its allocation and
                    // fall into the evict-everything retry below.
                    ds4_decode_attn_cache_trim(
                        layer_range_cache,
                        std::max(layer_range_cache.decode_attn_cache_max_entry,
                                 per_layer.empty() ? (size_t) 0 : per_layer.back().device_bytes),
                        nullptr);
                    per_layer.emplace_back();
                    auto & candidate = per_layer.back();
                    const auto attn_build_t0 = Ds4TimingClock::now();
                    if (!build_cached_decode_attn_graph(candidate, backend, w, L, lc, comp_lc, il, kv_start,
                                                        n_raw, n_comp_attn, n_index_comp,
                                                        shared_inputs, &layer_range_cache.index_selection)) {
                        // Out of memory (tight primary GPU in split mode):
                        // the decode attention graphs accumulate one ~16 MiB
                        // entry per (layer, shape) as n_comp grows. Evict all
                        // reproducible decode/prefill caches and retry once
                        // before giving up.
                        std::fprintf(stderr,
                                     "[deepseek4] cached attn graph alloc failed layer %d; "
                                     "evicting decode caches and retrying\n", il);
                        ggml_backend_synchronize(backend);
                        for (auto & other : cached_decode_attn_graphs) {
                            for (auto & g : other) g.free();
                            other.clear();
                        }
                        layer_range_cache.decode_attn_cache_bytes = 0;
                        layer_range_cache.shared_prefill_attn_alloc.free();
                        for (auto & alloc : layer_range_cache.cached_attn_allocs) {
                            alloc.free();
                        }
                        layer_range_cache.fused_decode_graph_cache.evict_graphs();
                        layer_range_cache.fused_verify_graph_cache.destroy();
                        layer_range_cache.fused_capture_graph_cache.destroy();
                        per_layer.emplace_back();
                        auto & candidate2 = per_layer.back();
                        if (!build_cached_decode_attn_graph(
                                candidate2, backend, w, L, lc, comp_lc, il, kv_start,
                                n_raw, n_comp_attn, n_index_comp,
                                shared_inputs, &layer_range_cache.index_selection)) {
                            std::fprintf(stderr,
                                         "[deepseek4] cached attn graph alloc failed layer %d "
                                         "after eviction\n", il);
                            return false;
                        }
                        it = std::prev(per_layer.end());
                    } else {
                        it = std::prev(per_layer.end());
                    }
                    it->device_bytes = it->sg.alloc
                        ? ggml_gallocr_get_buffer_size(it->sg.alloc, 0) : 0;
                    layer_range_cache.decode_attn_cache_bytes += it->device_bytes;
                    layer_range_cache.decode_attn_cache_max_entry = std::max(
                        layer_range_cache.decode_attn_cache_max_entry, it->device_bytes);
                    // Stamp the new graph as most recently used, then trim with
                    // it excluded; it stays the back of its layer, re-fetch.
                    it->last_use = ++layer_range_cache.decode_attn_cache_tick;
                    ds4_decode_attn_cache_trim(layer_range_cache, 0, &per_layer);
                    it = std::prev(per_layer.end());
                    if (telemetry) telemetry->attn_build_us += ds4_elapsed_us(attn_build_t0, Ds4TimingClock::now());
                }
                it->last_use = ++layer_range_cache.decode_attn_cache_tick;
                cached_attn = &*it;
                gf = cached_attn->sg.gf;
                attn_out = cached_attn->sg.hidden_states;

                const int64_t raw_row = kv_start % w.n_swa;
                const int32_t rope_pos = kv_start;
                const int32_t neg_pos = -kv_start;
                if (attn_in_backend) {
                    ggml_backend_tensor_copy(attn_in_backend, cached_attn->sg.inp_embed);
                } else {
                    ggml_backend_tensor_set(cached_attn->sg.inp_embed, cur.data(), 0, sizeof(float) * cur.size());
                }
                if (!cached_attn->uses_shared_inputs) {
                ggml_backend_tensor_set(cached_attn->inputs.rope_pos, &rope_pos, 0, sizeof(rope_pos));
                ggml_backend_tensor_set(cached_attn->inputs.neg_pos, &neg_pos, 0, sizeof(neg_pos));
                ggml_backend_tensor_set(cached_attn->inputs.raw_kv_rows, &raw_row, 0, sizeof(raw_row));
                if (ratio > 0) {
                    const int pos_mod = token_pos % ratio;
                    const int32_t ape_row = pos_mod;
                    const int64_t state_row = (ratio == 4) ? (ratio + pos_mod) : pos_mod;
                    const int64_t comp_row = token_pos / ratio;
                    const int32_t comp_pos = token_pos + 1 - ratio;
                    const bool flush_boundary = ((token_pos + 1) % ratio) == 0;
                    ggml_backend_tensor_set(cached_attn->inputs.attn_ape_row, &ape_row, 0, sizeof(ape_row));
                    ggml_backend_tensor_set(cached_attn->inputs.attn_state_rows, &state_row, 0, sizeof(state_row));
                    if (flush_boundary) {
                        ggml_backend_tensor_set(cached_attn->inputs.attn_comp_rows, &comp_row, 0, sizeof(comp_row));
                        ggml_backend_tensor_set(cached_attn->inputs.attn_comp_pos, &comp_pos, 0, sizeof(comp_pos));
                    }
                }
                if (ratio == 4) {
                    const int pos_mod = token_pos % ratio;
                    const int32_t ape_row = pos_mod;
                    const int64_t state_row = ratio + pos_mod;
                    const int64_t comp_row = token_pos / ratio;
                    const int32_t comp_pos = token_pos + 1 - ratio;
                    const bool flush_boundary = ((token_pos + 1) % ratio) == 0;
                    ggml_backend_tensor_set(cached_attn->inputs.index_ape_row, &ape_row, 0, sizeof(ape_row));
                    ggml_backend_tensor_set(cached_attn->inputs.index_state_rows, &state_row, 0, sizeof(state_row));
                    if (flush_boundary) {
                        ggml_backend_tensor_set(cached_attn->inputs.index_comp_rows, &comp_row, 0, sizeof(comp_row));
                        ggml_backend_tensor_set(cached_attn->inputs.index_comp_pos, &comp_pos, 0, sizeof(comp_pos));
                    }
                }
                }
            } else {
                const auto attn_build_t0 = Ds4TimingClock::now();
                const size_t attn_lora_extra = ds4_lora_extra_nodes_layer(w, L);
                const size_t ctx_size = ds4_attn_step_meta_size(n_tokens, attn_lora_extra);
                ggml_init_params params{};
                params.mem_size = ctx_size;
                params.mem_buffer = nullptr;
                params.no_alloc = true;
                ctx = ggml_init(params);
                if (!ctx) return false;

                ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
                ggml_set_input(inp);
                std::vector<DeepSeek4I32InputBinding> i32_inputs;
                std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
                std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
                std::vector<DeepSeek4F32ArrayBinding> f32_array_inputs;
                const size_t graph_size = ds4_attn_step_graph_size(n_tokens, attn_lora_extra);
                gf = ggml_new_graph_custom(ctx, graph_size, false);

                ggml_tensor * normed = build_rms_norm(ctx, inp, L.attn_norm, w.rms_eps);
                const DeepSeek4AttentionImpl attention_impl =
                    cache.prefill_mode == PrefillAttentionMode::Sparse
                        ? DeepSeek4AttentionImpl::SparseFlash
                        : heterogeneous_batched_prefill
                            ? DeepSeek4AttentionImpl::DenseFlash
                            : DeepSeek4AttentionImpl::Explicit;
                ggml_tensor * store_view = layer_range_cache.index_selection.view(
                    ctx, layer_major_band ? layer_major_band->selection_first : 0, n_tokens);
                ggml_tensor * index_selection = store_view;
                // Cluster head split in the uncached graphs
                // (prefill bands, short first decodes): each rank holds and
                // attends with its own output groups, and one all-reduce sums
                // the partials.
                Ds4ClusterRuntime * split_rt = cache.cluster_rt;
                const bool split_heads = split_rt && split_rt->size() > 1 &&
                    split_rt->attn_head_count > 0 && w.cluster_heads_local > 0;
                // Only V4's image blocks change attention (bidirectional within
                // a block); V4.1 attends causally, so its batch keeps every
                // text fast path.
                attn_out = build_mla_attention(ctx, gf, normed, w, L, lc, comp_lc, il,
                                               kv_start, n_tokens, nullptr,
                                               i32_inputs, i32_array_inputs,
                                               i64_array_inputs,
                                               &f32_array_inputs,
                                               attention_impl,
                                               /*boundary_checkpoint=*/nullptr,
                                               image_batch && !deepseek4_is_v41(w)
                                                   ? image_spans : vision::ImageSpanView{},
                                               &index_selection,
                                               split_heads ? split_rt->attn_head_begin : 0,
                                               split_heads ? split_rt->attn_head_count : 0);
                if (!attn_out) { ggml_free(ctx); return false; }
                if (split_heads) {
                    std::string scratch_err;
                    if (!split_rt->ensure_scratch(backend, (size_t) n_embd * (size_t) n_tokens,
                                                  &scratch_err)) {
                        std::fprintf(stderr, "[deepseek4-cluster] prefill attention scratch: %s\n",
                                     scratch_err.c_str());
                        ggml_free(ctx);
                        return false;
                    }
                    attn_out = ds4_cluster_allreduce_node(ctx, ggml_cont(ctx, attn_out), *split_rt, /*inplace=*/true);
                    if (!attn_out) { ggml_free(ctx); return false; }
                }
                ds4_publish_index_selection(ctx, gf, w, il, store_view, index_selection);
                ggml_set_output(attn_out);
                ggml_build_forward_expand(gf, attn_out);

                auto & attn_alloc = shared_layer_major_prefill
                    ? shared_prefill_attn_alloc
                    : cached_attn_allocs[(size_t)il];
                // LUCE_DS4_PREFILL_ARENA_CHUNK_MB: chunk size of the shared
                // prefill arena; 0 = a single chunk that only grows, so bands
                // never free and regrow it.
                static const long arena_chunk_mb = [] {
                    const char * v = std::getenv("LUCE_DS4_PREFILL_ARENA_CHUNK_MB");
                    return v && *v ? std::strtol(v, nullptr, 10) : -1L;
                }();
                static const bool single_chunk_arena = arena_chunk_mb == 0;
                static const size_t shared_prefill_max_chunk =
                    arena_chunk_mb < 0 ? kDs4PrefillArenaChunk
                    : single_chunk_arena ? (size_t) SIZE_MAX / 2
                                         : (size_t) arena_chunk_mb << 20;
                if (!attn_alloc.valid() || attn_alloc.owner_ctx != w.ctx || attn_alloc.backend != backend) {
                    attn_alloc.free();
                    attn_alloc.alloc = shared_layer_major_prefill
                        ? ggml_gallocr_new_with_max_chunk_size(
                              ggml_backend_get_default_buffer_type(backend),
                              shared_prefill_max_chunk)
                        : ggml_gallocr_new(
                              ggml_backend_get_default_buffer_type(backend));
                    attn_alloc.owner_ctx = w.ctx;
                    attn_alloc.backend = backend;
                }
                const size_t attn_bytes_before =
                    shared_layer_major_prefill && attn_alloc.alloc
                        ? ggml_gallocr_get_buffer_size(attn_alloc.alloc, 0)
                        : 0;
                if (shared_layer_major_prefill && attn_alloc.alloc &&
                    !(single_chunk_arena && attn_bytes_before > 0)) {
                    ggml_gallocr_t sizing =
                        ggml_gallocr_new_with_max_chunk_size(
                            ggml_backend_get_default_buffer_type(backend),
                            shared_prefill_max_chunk);
                    size_t required_bytes = 0;
                    ggml_gallocr_reserve_n_size(
                        sizing, gf, nullptr, nullptr, &required_bytes);
                    ggml_gallocr_free(sizing);

                    if (required_bytes > attn_bytes_before) {
                        Ds4PrefillPipeline * growth_pipe =
                            cache.layer_major_band ? cache.layer_major_band->pipeline : nullptr;
                        if (growth_pipe && !ds4_pipeline_finish_all(*growth_pipe, backend, true)) {
                            ggml_free(ctx);
                            return false;
                        }
                        size_t free_bytes = 0;
                        size_t total_bytes = 0;
                        ggml_backend_cuda_get_device_memory(
                            device, &free_bytes, &total_bytes);
                        (void) total_bytes;
                        // The route and hot-owner arenas belong to the
                        // preceding layer at this point. Aggregate HIP free
                        // memory can look sufficient while no individual
                        // chunk is large enough for the replacement attention
                        // arena, so retire these completed workspaces on every
                        // growth instead of relying solely on the byte count.
                        // They are recreated lazily by the FFN later in this
                        // layer and contain no persistent model state.
                        if (moe_hybrid &&
                            (moe_hybrid->prefill_route_alloc ||
                             moe_hybrid->prefill_hot_alloc)) {
                            ggml_backend_synchronize(backend);
                            if (moe_hybrid->cold_backend &&
                                moe_hybrid->cold_backend != backend) {
                                ggml_backend_synchronize(
                                    moe_hybrid->cold_backend);
                            }
                            ds4_free_route_and_hot_arenas(moe_hybrid);
                        }
                        // HIP may split a ~650 MiB gallocr reservation into
                        // several backend buffers. At tightly packed DS4
                        // placements the nominal free-byte check can pass
                        // while the largest follow-up chunk still fails due
                        // to fragmentation and layer-local owner workspaces.
                        // Evict those reproducible workspaces earlier so the
                        // final DSpark capture band has a contiguous cushion.
                        constexpr size_t growth_margin =
                            384u * 1024u * 1024u;
                        const size_t replaceable_bytes =
                            free_bytes + attn_bytes_before;
                        if (replaceable_bytes < required_bytes + growth_margin) {
                            // The shared arena is about to grow after decode
                            // graphs have occupied the remaining VRAM. Retire
                            // those reproducible caches before cudaMalloc: a
                            // failed allocator resize cannot safely be retried
                            // in place on every HIP runtime.
                            ggml_backend_synchronize(backend);
                            if (moe_hybrid && moe_hybrid->cold_backend &&
                                moe_hybrid->cold_backend != backend) {
                                ggml_backend_synchronize(
                                    moe_hybrid->cold_backend);
                            }
                            layer_range_cache.fused_verify_graph_cache.destroy();
                            layer_range_cache.fused_capture_graph_cache.destroy();
                            // q=1 decode slots are also reproducible, while
                            // their F16 HC mirrors are required by the active
                            // prefill and must remain resident.
                            layer_range_cache.fused_decode_graph_cache.evict_graphs();
                            // The previous layer's routing and hot-owner
                            // workspaces are also complete. On large chunks
                            // they can otherwise prevent the shared attention
                            // arena from growing by only a few dozen MiB.
                            ds4_free_route_and_hot_arenas(moe_hybrid);
                            size_t free_after_evict = 0;
                            ggml_backend_cuda_get_device_memory(
                                device, &free_after_evict, &total_bytes);
                            std::fprintf(stderr,
                                "[deepseek4] evicted fused decode graphs "
                                "before prefill scratch growth at pos=%d "
                                "layer=%d required=%.1f MiB current=%.1f MiB "
                                "free=%.1f->%.1f MiB\n",
                                kv_start, il,
                                required_bytes / (1024.0 * 1024.0),
                                attn_bytes_before / (1024.0 * 1024.0),
                                free_bytes / (1024.0 * 1024.0),
                                free_after_evict / (1024.0 * 1024.0));
                        }
                        // ggml_gallocr grows its backend buffer by allocating
                        // the replacement before releasing the current arena.
                        // On tightly packed heterogeneous placements even a
                        // tiny shape increase can therefore require roughly
                        // twice the whole prefill scratch allocation. No node
                        // from the previous layer/chunk remains live here, so
                        // release the old arena first and recreate the
                        // allocator before assigning this graph's tensors.
                        if (attn_bytes_before > 0) {
                            ggml_backend_synchronize(backend);
                            attn_alloc.free();
                            attn_alloc.alloc =
                                ggml_gallocr_new_with_max_chunk_size(
                                    ggml_backend_get_default_buffer_type(
                                        backend),
                                    shared_prefill_max_chunk);
                            attn_alloc.owner_ctx = w.ctx;
                            attn_alloc.backend = backend;
                            std::fprintf(stderr,
                                "[deepseek4] released %.1f MiB shared "
                                "prefill scratch before %.1f MiB growth\n",
                                attn_bytes_before / (1024.0 * 1024.0),
                                required_bytes / (1024.0 * 1024.0));
                        }
                    }
                }
                bool attn_allocated = attn_alloc.alloc &&
                    ggml_gallocr_alloc_graph(attn_alloc.alloc, gf);
                if (!attn_allocated && shared_layer_major_prefill && single_chunk_arena) {
                    Ds4PrefillPipeline * recovery_pipe =
                        cache.layer_major_band ? cache.layer_major_band->pipeline : nullptr;
                    if (recovery_pipe && !ds4_pipeline_finish_all(*recovery_pipe, backend, true)) {
                        ggml_free(ctx);
                        return false;
                    }
                    ggml_backend_synchronize(backend);
                    if (moe_hybrid && moe_hybrid->cold_backend &&
                        moe_hybrid->cold_backend != backend) {
                        ggml_backend_synchronize(moe_hybrid->cold_backend);
                    }
                    layer_range_cache.fused_verify_graph_cache.destroy();
                    layer_range_cache.fused_capture_graph_cache.destroy();
                    layer_range_cache.fused_decode_graph_cache.evict_graphs();
                    ds4_free_route_and_hot_arenas(moe_hybrid);
                    attn_alloc.free();
                    attn_alloc.alloc = ggml_gallocr_new_with_max_chunk_size(
                        ggml_backend_get_default_buffer_type(backend), kDs4PrefillArenaChunk);
                    attn_alloc.owner_ctx = w.ctx;
                    attn_alloc.backend = backend;
                    attn_allocated = attn_alloc.alloc &&
                        ggml_gallocr_alloc_graph(attn_alloc.alloc, gf);
                    std::fprintf(stderr, "[deepseek4] single-chunk prefill arena could not grow at layer %d; "
                                 "retried with %zu MiB chunks: %s\n", il, kDs4PrefillArenaChunk >> 20,
                                 attn_allocated ? "ok" : "failed");
                }
                if (!attn_allocated) {
                    std::fprintf(stderr, "[deepseek4] attn graph alloc failed layer %d\n", il);
                    ggml_free(ctx);
                    return false;
                }
                if (shared_layer_major_prefill) {
                    const size_t attn_bytes_after =
                        ggml_gallocr_get_buffer_size(attn_alloc.alloc, 0);
                    if (attn_bytes_after > attn_bytes_before) {
                        std::fprintf(stderr,
                            "[deepseek4] shared prefill scratch grew "
                            "%.1f->%.1f MiB across %d chunk(s)\n",
                            attn_bytes_before / (1024.0 * 1024.0),
                            attn_bytes_after / (1024.0 * 1024.0),
                            ggml_gallocr_get_buffer_n_chunks(
                                attn_alloc.alloc, 0));
                    }
                }
                if (telemetry) telemetry->attn_build_us += ds4_elapsed_us(attn_build_t0, Ds4TimingClock::now());
                if (attn_in_backend) {
                    ggml_backend_tensor_copy(attn_in_backend, inp);
                } else {
                    ggml_backend_tensor_set(inp, cur.data(), 0, sizeof(float) * cur.size());
                }
                for (const auto & b : i32_inputs)
                    ggml_backend_tensor_set(b.tensor, &b.value, 0, sizeof(b.value));
                for (const auto & b : i32_array_inputs)
                    ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(int32_t) * b.values.size());
                for (const auto & b : i64_array_inputs)
                    ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(int64_t) * b.values.size());
                for (const auto & b : f32_array_inputs)
                    ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(float) * b.values.size());
            }

            if (!exact_tokenwise_prefill && !decode_tokenwise_verify) {
            const auto attn_compute_t0 = Ds4TimingClock::now();
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "[deepseek4] attn compute failed layer %d\n", il);
                if (ctx) ggml_free(ctx);
                return false;
            }
            if (telemetry) telemetry->attn_compute_us += ds4_elapsed_us(attn_compute_t0, Ds4TimingClock::now());
            if (trace_prefill) {
                std::fprintf(stderr,
                             "[deepseek4-prefill-trace] layer=%d attention compute=ok\n",
                             il);
            }
            if (use_backend_prefill_hc) {
                if (!attn_split_backend) {
                    std::fprintf(stderr,
                                 "[deepseek4-prefill] missing HC split layer %d attn\n",
                                 il);
                    if (ctx) ggml_free(ctx);
                    return false;
                }
                if (hc_state_backend != prefill_hc_post_graph.residual_hc) {
                    ggml_backend_tensor_copy(
                        hc_state_backend, prefill_hc_post_graph.residual_hc);
                }
                ggml_backend_tensor_copy(
                    attn_out, prefill_hc_post_graph.block_out);
                ggml_backend_tensor_copy(
                    const_cast<ggml_tensor *>(attn_split_backend),
                    prefill_hc_post_graph.split);
                const auto hc_post_attn_t0 = Ds4TimingClock::now();
                if (ggml_backend_graph_compute(
                        backend, prefill_hc_post_graph.sg.gf) !=
                    GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr,
                                 "[deepseek4-prefill] batched HC-post compute "
                                 "failed layer %d attn\n", il);
                    if (ctx) ggml_free(ctx);
                    return false;
                }
                hc_state_backend = prefill_hc_post_graph.sg.hidden_states;
                if (telemetry) telemetry->hc_post_attn_us += ds4_elapsed_us(
                    hc_post_attn_t0, Ds4TimingClock::now());
            } else if (use_backend_decode_hc_graph || use_backend_decode_hc_direct) {
                if (hc_state_backend != cached_decode_hc_post_graph.residual_hc) {
                    ggml_backend_tensor_copy(hc_state_backend, cached_decode_hc_post_graph.residual_hc);
                }
                ggml_backend_tensor_copy(attn_out, cached_decode_hc_post_graph.block_out);
                ggml_backend_tensor_copy(attn_post_backend, cached_decode_hc_post_graph.post);
                ggml_backend_tensor_copy(attn_comb_backend, cached_decode_hc_post_graph.comb);
                const auto hc_post_attn_t0 = Ds4TimingClock::now();
                if (ggml_backend_graph_compute(backend, cached_decode_hc_post_graph.sg.gf) != GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr, "[deepseek4] cached hc-post compute failed layer %d attn\n", il);
                    if (ctx) ggml_free(ctx);
                    return false;
                }
                hc_state_backend = cached_decode_hc_post_graph.sg.hidden_states;
                if (telemetry) telemetry->hc_post_attn_us += ds4_elapsed_us(hc_post_attn_t0, Ds4TimingClock::now());
            } else {
                const auto attn_read_t0 = Ds4TimingClock::now();
                ggml_backend_tensor_get(attn_out, attn_out_host.data(), 0, sizeof(float) * attn_out_host.size());
                if (telemetry) telemetry->attn_read_us += ds4_elapsed_us(attn_read_t0, Ds4TimingClock::now());
            }
            if (ctx) ggml_free(ctx);
            }

            // ── HC post (attention) ─────────────────────────────────
            if (!use_backend_prefill_hc &&
                !(use_backend_decode_hc_graph || use_backend_decode_hc_direct)) {
                const auto hc_post_attn_t0 = Ds4TimingClock::now();
                hc_post_batch(next_hc,
                              attn_out_host.data(),
                              hc_state.data(),
                              hc_post.data(),
                              hc_comb.data(),
                              n_tokens,
                              n_embd,
                              n_hc);
                std::memcpy(hc_state.data(), next_hc.data(), next_hc.size() * sizeof(float));
                if (telemetry) telemetry->hc_post_attn_us += ds4_elapsed_us(hc_post_attn_t0, Ds4TimingClock::now());
            }
        }

        // At long contexts the shared attention arena grows past the point
        // where it can coexist with the primary-owner expert workspace on a
        // tightly packed discrete GPU. The attention result has already been
        // copied into, and consumed by, the persistent HC-post graph above;
        // no attention tensor remains live for the FFN. Retire only these
        // large arenas here. The next layer recreates one after releasing the
        // preceding hot-owner workspace, keeping the normal <=12K fast path
        // allocation-free across layers.
        constexpr int k_long_context_attn_release_pos = 14336;
        constexpr size_t k_long_context_attn_release_bytes =
            384u * 1024u * 1024u;
        if (!ds4_env_flag(
                "LUCE_DS4_DISABLE_LONG_CONTEXT_ARENA_HANDOFF") &&
            heterogeneous_batched_prefill &&
            kv_start >= k_long_context_attn_release_pos &&
            shared_prefill_attn_alloc.alloc &&
            ggml_gallocr_get_buffer_size(
                shared_prefill_attn_alloc.alloc, 0) >=
                k_long_context_attn_release_bytes) {
            const size_t released_bytes = ggml_gallocr_get_buffer_size(
                shared_prefill_attn_alloc.alloc, 0);
            ggml_backend_synchronize(backend);
            shared_prefill_attn_alloc.free();
            static std::atomic<bool> logged_long_context_attn_release{false};
            if (!logged_long_context_attn_release.exchange(true)) {
                std::fprintf(stderr,
                    "[deepseek4] long-context attention/FFN arena handoff "
                    "active (released %.1f MiB)\n",
                    released_bytes / (1024.0 * 1024.0));
            }
        }

        // ── HC pre (FFN) ────────────────────────────────────────────
        const auto hc_pre_ffn_t0 = Ds4TimingClock::now();
        if (trace_prefill) {
            std::fprintf(stderr,
                         "[deepseek4-prefill-trace] layer=%d ffn begin\n",
                         il);
        }
        if (use_backend_prefill_hc) {
            const auto hc_pre_ffn_build_t0 = Ds4TimingClock::now();
            if (!build_prefill_hc_pre_graph(
                    prefill_hc_pre_graph, backend, w,
                    fused_decode_graph_cache.fn_ffn_f16[(size_t)il],
                    L.hc_ffn_base, hc_lw.ffn.scale_data.data(),
                    il, /*ffn=*/true, n_tokens, staggered_pre)) {
                std::fprintf(stderr,
                             "[deepseek4-prefill] batched HC-pre build failed "
                             "layer %d ffn\n", il);
                return false;
            }
            if (telemetry) telemetry->hc_pre_build_us += ds4_elapsed_us(
                hc_pre_ffn_build_t0, Ds4TimingClock::now());
            ggml_backend_tensor_copy(hc_state_backend,
                                     prefill_hc_pre_graph.sg.inp_embed);
            set_prev_hc_pre(prefill_hc_pre_graph);
            const auto hc_pre_ffn_compute_t0 = Ds4TimingClock::now();
            if (ggml_backend_graph_compute(
                    backend, prefill_hc_pre_graph.sg.gf) !=
                GGML_STATUS_SUCCESS) {
                std::fprintf(stderr,
                             "[deepseek4-prefill] batched HC-pre compute failed "
                             "layer %d ffn\n", il);
                return false;
            }
            take_own_hc_pre(prefill_hc_pre_graph);
            if (telemetry) telemetry->hc_pre_compute_us += ds4_elapsed_us(
                hc_pre_ffn_compute_t0, Ds4TimingClock::now());
            ffn_in_backend = prefill_hc_pre_graph.sg.hidden_states;
            ffn_split_backend = prefill_hc_pre_graph.split;
        } else if (use_backend_decode_hc_direct) {
            auto & cached = cached_decode_ffn_hc_pre_graphs[(size_t)il];
            if (!cached.valid() ||
                cached.owner_ctx != w.ctx ||
                cached.backend != backend ||
                cached.layer_idx != il ||
                !cached.ffn) {
                const auto hc_pre_ffn_build_t0 = Ds4TimingClock::now();
                if (!build_cached_decode_hc_pre_graph(cached, backend, w, L, hc_lw.ffn.scale_data.data(), il, true)) {
                    std::fprintf(stderr, "[deepseek4] cached hc-pre graph alloc failed layer %d ffn\n", il);
                    return false;
                }
                if (telemetry) telemetry->hc_pre_build_us += ds4_elapsed_us(hc_pre_ffn_build_t0, Ds4TimingClock::now());
            }
            const auto hc_pre_ffn_compute_t0 = Ds4TimingClock::now();
            if (!ds4_try_gpu_hc_pre_device(cached.sg.hidden_states,
                                           cached.post,
                                           cached.comb,
                                           backend,
                                           il,
                                           true,
                                           hc_state_backend,
                                           L.hc_ffn_fn,
                                           hc_fn_device_ptr(hc_lw.ffn, L.hc_ffn_fn),
                                           L.hc_ffn_scale,
                                           L.hc_ffn_base,
                                           hc_lw.ffn.scale_data.data(),
                                           hc_lw.ffn.base_data.data(),
                                           n_embd,
                                           n_hc,
                                           w.n_hc_sinkhorn_iter,
                                           w.hc_eps)) {
                std::fprintf(stderr, "[deepseek4] direct hc-pre compute failed layer %d ffn\n", il);
                return false;
            }
            if (telemetry) telemetry->hc_pre_compute_us += ds4_elapsed_us(hc_pre_ffn_compute_t0, Ds4TimingClock::now());
            ffn_in_backend = cached.sg.hidden_states;
            ffn_post_backend = cached.post;
            ffn_comb_backend = cached.comb;
        } else if (use_backend_decode_hc_graph) {
            auto & cached = cached_decode_ffn_hc_pre_graphs[(size_t)il];
            if (!cached.valid() ||
                cached.owner_ctx != w.ctx ||
                cached.backend != backend ||
                cached.layer_idx != il ||
                !cached.ffn) {
                const auto hc_pre_ffn_build_t0 = Ds4TimingClock::now();
                if (!build_cached_decode_hc_pre_graph(cached, backend, w, L, hc_lw.ffn.scale_data.data(), il, true)) {
                    std::fprintf(stderr, "[deepseek4] cached hc-pre graph alloc failed layer %d ffn\n", il);
                    return false;
                }
                if (telemetry) telemetry->hc_pre_build_us += ds4_elapsed_us(hc_pre_ffn_build_t0, Ds4TimingClock::now());
            }
            const auto hc_pre_ffn_input_t0 = Ds4TimingClock::now();
            ggml_backend_tensor_copy(hc_state_backend, cached.sg.inp_embed);
            if (telemetry) telemetry->hc_pre_input_us += ds4_elapsed_us(hc_pre_ffn_input_t0, Ds4TimingClock::now());
            const auto hc_pre_ffn_compute_t0 = Ds4TimingClock::now();
            if (ggml_backend_graph_compute(backend, cached.sg.gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "[deepseek4] cached hc-pre compute failed layer %d ffn\n", il);
                return false;
            }
            if (telemetry) telemetry->hc_pre_compute_us += ds4_elapsed_us(hc_pre_ffn_compute_t0, Ds4TimingClock::now());
            ffn_in_backend = cached.sg.hidden_states;
            ffn_post_backend = cached.post;
            ffn_comb_backend = cached.comb;
        } else {
            hc_pre_batch(ffn_working, hc_post, hc_comb,
                         hc_state.data(), hc_lw.ffn, L.hc_ffn_fn,
                         n_tokens, n_embd, n_hc, w.n_hc_sinkhorn_iter, w.hc_eps,
                         staggered_pre ? &hc_own_pre : nullptr);
            if (staggered_pre) {
                for (int t = 0; t < n_tokens; ++t) {
                    ds4_hc_collapse(ffn_working.data() + (size_t) t * n_embd,
                                     hc_state.data() + (size_t) t * hc_dim,
                                     hc_prev_pre.data() + (size_t) t * n_hc, n_embd, n_hc);
                }
                hc_prev_pre.swap(hc_own_pre);
            }
        }
        if (telemetry) telemetry->hc_pre_ffn_us += ds4_elapsed_us(hc_pre_ffn_t0, Ds4TimingClock::now());

        // ── Build & run FFN graph ───────────────────────────────────
        {
            // Hash-routed layers: use pre-computed expert IDs from hash table
            // instead of zeroing out routed_out as build_moe_ffn does.
            hash_routed =
                il < w.n_hash_layer && L.ffn_gate_tid2eid && token_ids &&
                hash_routing_tables_range[(size_t)il].loaded;
            ggml_tensor * ffn_out = nullptr;
            bool ffn_device_join = false;
            bool ffn_sum_on_device = false;
            MoeHybridDeviceOutputs owner_outputs;
            if (moe_hybrid) {
                const MoeHybridLayerStorage & layer_storage =
                    moe_hybrid->layers[(size_t)il];
                ggml_tensor * cold_stack = layer_storage.gate_up_cold
                    ? layer_storage.gate_up_cold
                    : layer_storage.gate_cold;
                const bool local_expert_runtime =
                    !expert_runtime || !expert_runtime->compute_ptr();
                // The device-resident owner join is only populated when the
                // FFN actually writes hot/cold outputs to device tensors
                // (eval_ds4_layer_range_hybrid_ffn forwards device_outputs
                // only when its device_ffn_input conditions hold). Mirror
                // those conditions here: otherwise the moe HC-post graph
                // reads never-written block_out/block_out_cold and the HC
                // state becomes garbage.
                ggml_tensor * hot_stack = layer_storage.gate_up_hot
                    ? layer_storage.gate_up_hot
                    : layer_storage.gate_hot;
                const char * device_input_env =
                    std::getenv("LUCE_MOE_PREFILL_DEVICE_INPUT");
                const bool device_input_enabled =
                    !device_input_env || !*device_input_env ||
                    std::strcmp(device_input_env, "0") != 0;
                const bool ffn_device_join_possible =
                    deepseek4_ffn_device_join_possible(
                        device_input_enabled,
                        layer_storage.n_streamed,
                        moe_expert_major_prefill_enabled(n_tokens),
                        layer_storage.cold_backend_kind ==
                            MoeHybridColdBackend::Gpu,
                        layer_storage.cold_backend &&
                            layer_storage.cold_backend != backend,
                        hot_stack ? (int) hot_stack->ne[2] : 0,
                        cold_stack ? (int) cold_stack->ne[2] : 0,
                        w.n_expert,
                        moe_split_owner_device_join_enabled());
                // Dense-owner split: rank 0 has no device join of its owners
                // and the other rank's partial; it sums them from host memory.
                ffn_device_join =
                    use_backend_prefill_hc && ffn_in_backend &&
                    local_expert_runtime && !dense_split &&
                    prefill_moe_hc_post_graph.valid() &&
                    ffn_device_join_possible;
                if (ffn_device_join) {
                    static bool logged_device_join = false;
                    if (!logged_device_join) {
                        std::fprintf(stderr,
                                     "[deepseek4-prefill] device-resident "
                                     "hot+cold owner join active\n");
                        logged_device_join = true;
                    }
                    owner_outputs.backend = backend;
                    owner_outputs.hot = prefill_moe_hc_post_graph.block_out;
                    owner_outputs.cold =
                        prefill_moe_hc_post_graph.block_out_cold;
                }
                // Pipelined prefill: this band's cold owner runs behind the
                // other slot's (the cold arena is shared), its input crosses
                // into the slot's staging tensor, and the routing below may
                // overwrite the previous band's routed input once its copy
                // has run.
                Ds4PrefillPipelineSlot * slot = pipe ? &pipe->slots[cache.layer_major_band->graph_slot] : nullptr;
                Ds4PrefillPipelineSlot * other = pipe ? &pipe->slots[1 - cache.layer_major_band->graph_slot] : nullptr;
                const bool defer_ffn = pipe && ffn_device_join && use_backend_prefill_hc &&
                    cache.layer_major_band->device_residual && !out_logits &&
                    !capture_requested(il) && il + 1 == layer_end;
                if (pipe) ggml_backend_cuda_join_side_copies(backend);
                if (pipe && !defer_ffn && !ds4_pipeline_finish_all(*pipe, backend, true)) return false;
                if (defer_ffn) slot->cold.after = other->pending ? &other->cold : nullptr;
                owner_outputs.defer = defer_ffn ? &slot->cold : nullptr;
                const bool ffn_eval_ok = eval_ds4_layer_range_hybrid_ffn(
                        backend, w, L, il, n_tokens,
                        ffn_working.data(), ffn_in_backend,
                        token_ids, hash_routing_tables_range[(size_t)il],
                        *moe_hybrid, expert_runtime, routing_stats,
                        ffn_out_host, telemetry,
                        ffn_device_join ? &owner_outputs : nullptr,
                        kv_start, image_batch ? image_spans : vision::ImageSpanView{},
                        cache.cluster_rt,
                        dense_split && use_backend_prefill_hc ? &ffn_sum_on_device : nullptr);
                if (!ffn_eval_ok) {
                    if (pipe) ds4_pipeline_finish_all(*pipe, backend, false);
                    std::fprintf(stderr,
                                 "[deepseek4-moe-tp] layer-range FFN failed layer %d\n",
                                 il);
                    return false;
                }
                ffn_deferred = defer_ffn && slot->cold.pending();
            } else {
                if (hash_routed) {
                    const int n_used = n_expert_used;
                    hash_expert_ids_host.resize((size_t)n_used * (size_t)n_tokens);
                    for (int ti = 0; ti < n_tokens; ti++) {
                        const int32_t tok = token_ids[ti];
                        const int32_t * row = hash_routing_row(
                            hash_routing_tables_range[(size_t)il], tok,
                            w.n_expert_used);
                        if (!row) {
                            std::fprintf(stderr,
                                         "[deepseek4] token id %d outside hash table for layer %d\n",
                                         tok, il);
                            return false;
                        }
                        memcpy(hash_expert_ids_host.data() + (size_t)ti * n_used,
                               row, (size_t)n_used * sizeof(int32_t));
                    }
                }

                auto & cached = cached_decode_ffn_graphs[(size_t)il];
                if (!cached.valid() ||
                    cached.owner_ctx != w.ctx ||
                    cached.backend != backend ||
                    cached.layer_idx != il ||
                    cached.n_tokens != n_tokens ||
                    cached.n_expert_used != n_expert_used ||
                    cached.hash_routed != hash_routed) {
                    const auto ffn_build_t0 = Ds4TimingClock::now();
                    if (!build_cached_decode_ffn_graph(cached, backend, w, L, il, n_tokens, hash_routed)) {
                        std::fprintf(stderr, "[deepseek4] cached ffn graph alloc failed layer %d\n", il);
                        return false;
                    }
                    if (telemetry) telemetry->ffn_build_us += ds4_elapsed_us(ffn_build_t0, Ds4TimingClock::now());
                }

                ffn_out = cached.sg.hidden_states;
                if (ffn_in_backend) {
                    ggml_backend_tensor_copy(ffn_in_backend, cached.sg.inp_embed);
                } else {
                    ggml_backend_tensor_set(cached.sg.inp_embed, ffn_working.data(), 0,
                                            sizeof(float) * ffn_working.size());
                }
                if (cached.hash_ids) {
                    ggml_backend_tensor_set(cached.hash_ids, hash_expert_ids_host.data(), 0,
                                            sizeof(int32_t) * hash_expert_ids_host.size());
                }

                const auto ffn_compute_t0 = Ds4TimingClock::now();
                auto status = ggml_backend_graph_compute(backend, cached.sg.gf);
                if (telemetry) telemetry->ffn_compute_us += ds4_elapsed_us(ffn_compute_t0, Ds4TimingClock::now());
                if (status != GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr, "[deepseek4] cached ffn compute failed layer %d\n", il);
                    return false;
                }
                if (!(use_backend_decode_hc_graph || use_backend_decode_hc_direct)) {
                    const auto ffn_read_t0 = Ds4TimingClock::now();
                    ggml_backend_tensor_get(ffn_out, ffn_out_host.data(), 0,
                                            sizeof(float) * ffn_out_host.size());
                    if (telemetry) telemetry->ffn_read_us +=
                        ds4_elapsed_us(ffn_read_t0, Ds4TimingClock::now());
                }
            }

            if (use_backend_prefill_hc) {
                if (!ffn_split_backend) {
                    std::fprintf(stderr,
                                 "[deepseek4-prefill] missing HC split layer %d ffn\n",
                                 il);
                    return false;
                }
                DeepSeek4PrefillHcPostGraph & hc_post_graph =
                    ffn_device_join
                        ? prefill_moe_hc_post_graph
                        : prefill_hc_post_graph;
                if (hc_state_backend != hc_post_graph.residual_hc) {
                    ggml_backend_tensor_copy(
                        hc_state_backend, hc_post_graph.residual_hc);
                }
                if (ffn_sum_on_device) {
                    if (!ds4_cluster_copy_scratch(*cache.cluster_rt, hc_post_graph.block_out)) {
                        std::fprintf(stderr, "[deepseek4-cluster] layer %d FFN sum copy failed\n", il);
                        return false;
                    }
                } else if (!ffn_device_join) {
                    ggml_backend_tensor_set(
                        hc_post_graph.block_out,
                        ffn_out_host.data(), 0,
                        sizeof(float) * ffn_out_host.size());
                }
                ggml_backend_tensor_copy(
                    const_cast<ggml_tensor *>(ffn_split_backend),
                    hc_post_graph.split);
                if (ffn_deferred) {
                    Ds4PrefillPipelineSlot & slot = pipe->slots[cache.layer_major_band->graph_slot];
                    slot.pending = true;
                    slot.seq = pipe->launches++;
                    slot.layer = il;
                    slot.first = cache.layer_major_band->selection_first;
                    slot.device_residual = cache.layer_major_band->device_residual;
                    slot.post = &hc_post_graph;
                    hc_state_backend = nullptr;
                } else {
                const auto hc_post_ffn_t0 = Ds4TimingClock::now();
                if (ggml_backend_graph_compute(
                        backend, hc_post_graph.sg.gf) !=
                    GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr,
                                 "[deepseek4-prefill] batched HC-post compute "
                                 "failed layer %d ffn\n", il);
                    return false;
                }
                hc_state_backend = hc_post_graph.sg.hidden_states;
                if (telemetry) telemetry->hc_post_ffn_us += ds4_elapsed_us(
                    hc_post_ffn_t0, Ds4TimingClock::now());
                }
            } else if (use_backend_decode_hc_graph || use_backend_decode_hc_direct) {
                if (hc_state_backend != cached_decode_hc_post_graph.residual_hc) {
                    ggml_backend_tensor_copy(hc_state_backend,
                                             cached_decode_hc_post_graph.residual_hc);
                }
                if (moe_hybrid) {
                    ggml_backend_tensor_set(cached_decode_hc_post_graph.block_out,
                                            ffn_out_host.data(), 0,
                                            sizeof(float) * ffn_out_host.size());
                } else {
                    ggml_backend_tensor_copy(ffn_out,
                                             cached_decode_hc_post_graph.block_out);
                }
                ggml_backend_tensor_copy(ffn_post_backend,
                                         cached_decode_hc_post_graph.post);
                ggml_backend_tensor_copy(ffn_comb_backend,
                                         cached_decode_hc_post_graph.comb);
                const auto hc_post_ffn_t0 = Ds4TimingClock::now();
                if (ggml_backend_graph_compute(backend, cached_decode_hc_post_graph.sg.gf) != GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr, "[deepseek4] cached hc-post compute failed layer %d ffn\n", il);
                    return false;
                }
                hc_state_backend = cached_decode_hc_post_graph.sg.hidden_states;
                if (telemetry) telemetry->hc_post_ffn_us +=
                    ds4_elapsed_us(hc_post_ffn_t0, Ds4TimingClock::now());
            }

            // ── HC post (FFN) ───────────────────────────────────────
            if (!use_backend_prefill_hc &&
                !(use_backend_decode_hc_graph || use_backend_decode_hc_direct)) {
                const auto hc_post_ffn_t0 = Ds4TimingClock::now();
                hc_post_batch(next_hc,
                              ffn_out_host.data(),
                              hc_state.data(),
                              hc_post.data(),
                              hc_comb.data(),
                              n_tokens,
                              n_embd,
                              n_hc);
                std::memcpy(hc_state.data(), next_hc.data(), next_hc.size() * sizeof(float));
                if (telemetry) telemetry->hc_post_ffn_us += ds4_elapsed_us(hc_post_ffn_t0, Ds4TimingClock::now());
                capture_hc_layer(il, hc_state.data());
            }
            if ((use_backend_prefill_hc || use_backend_decode_hc_graph ||
                 use_backend_decode_hc_direct) &&
                hc_state_backend && capture_requested(il)) {
                ggml_backend_tensor_get(
                    hc_state_backend, hc_state.data(), 0,
                    sizeof(float) * hc_state.size());
                capture_hc_layer(il, hc_state.data());
            }
        }
    }

    bool output_on_device = false;
    if (use_backend_prefill_hc && hc_state_backend && layer_major_band &&
        layer_major_band->device_residual && !out_logits) {
        ggml_context * vctx = ds4_band_view_ctx();
        ggml_tensor * dst = vctx ? ds4_band_residual_view(vctx, *layer_major_band, hc_state_backend) : nullptr;
        if (dst) {
            ggml_backend_tensor_copy(hc_state_backend, dst);
            output_on_device = true;
        }
        if (vctx) ggml_free(vctx);
    }
    if (!output_on_device &&
        (use_backend_prefill_hc || use_backend_decode_hc_graph ||
         use_backend_decode_hc_direct) && hc_state_backend) {
        ggml_backend_tensor_get(hc_state_backend, hc_state.data(), 0, sizeof(float) * hc_state.size());
        if (layer_major_band && layer_major_band->device_residual && !out_logits) {
            // Keep the residual coherent when this band left the device path.
            if (!ds4_residual_rows_copy(layer_major_band->device_residual,
                                        layer_major_band->selection_first, n_tokens,
                                        hc_state.data(), /*to_device=*/true)) {
                return false;
            }
        }
    }

    if (carried_pre) *carried_pre = hc_prev_pre;

    // ── Output: HC pre → norm → lm_head (or return hidden state) ────────
    if (is_last_shard && out_logits) {
        // Final HC pre for output
        const auto output_t0 = Ds4TimingClock::now();
        std::vector<float> & final_embd = scratch.final_embd;
        if (staggered_pre) {
            final_embd.resize((size_t) n_tokens * (size_t) n_embd);
            for (int t = 0; t < n_tokens; ++t) {
                ds4_hc_collapse(final_embd.data() + (size_t) t * n_embd,
                                 hc_state.data() + (size_t) t * hc_dim,
                                 hc_prev_pre.data() + (size_t) t * n_hc, n_embd, n_hc);
            }
        } else {
            hc_output_batch(final_embd,
                            hc_state.data(),
                            hc_output_weights_range,
                            n_tokens,
                            n_embd,
                            n_hc,
                            w.hc_eps);
        }

        if (reuse_decode_graphs) {
            if (!cached_decode_output_graph.valid() ||
                cached_decode_output_graph.owner_ctx != w.ctx ||
                cached_decode_output_graph.backend != backend ||
                cached_decode_output_graph.n_tokens != n_tokens) {
                if (!build_cached_decode_output_graph(cached_decode_output_graph, backend, w, n_tokens)) {
                    return false;
                }
            }
            ggml_backend_tensor_set(cached_decode_output_graph.sg.hidden_input,
                                    final_embd.data(), 0, sizeof(float) * final_embd.size());
            if (ggml_backend_graph_compute(backend, cached_decode_output_graph.sg.gf) != GGML_STATUS_SUCCESS) {
                return false;
            }
            out_logits->resize((size_t)w.n_vocab);
            ggml_backend_tensor_get(cached_decode_output_graph.sg.logits,
                                    out_logits->data(), 0, sizeof(float) * (size_t)w.n_vocab);
            if (verify_hooks && verify_hooks->all_logits_out) {
                // reuse_decode_graphs implies n_tokens == 1, so this single
                // row IS the whole verify batch of this call. Leaving the
                // hook empty is invisible until a caller concatenates it:
                // the compressor-boundary splitter above runs a q-token
                // verify as q single-token chunks and joins their hook
                // vectors, so an empty chunk silently drops the logits of
                // the entire verify batch and the verify fails with
                // "all_logits too small".
                *verify_hooks->all_logits_out = *out_logits;
            }
        } else {
            const size_t out_lora_extra = lora_extra_graph_nodes_for(w.lora.get(), w.output);
            const size_t ctx_size = 16 * 1024 * 1024 + out_lora_extra * ggml_tensor_overhead() * 4;
            ggml_init_params params{};
            params.mem_size = ctx_size;
            params.mem_buffer = nullptr;
            params.no_alloc = true;
            ggml_context * ctx = ggml_init(params);
            if (!ctx) return false;

            const bool need_all_logits =
                verify_hooks && verify_hooks->all_logits_out;
            const bool last_only = n_tokens > 1 && !need_all_logits;
            const int output_tokens = last_only ? 1 : n_tokens;
            ggml_tensor * inp = ggml_new_tensor_2d(
                ctx, GGML_TYPE_F32, n_embd, output_tokens);
            ggml_set_input(inp);
            ggml_tensor * normed = build_rms_norm(ctx, inp, w.out_norm, w.rms_eps);
            ggml_tensor * logits = lora_mul_mat(ctx, w.lora.get(), w.output, normed);
            ggml_set_output(logits);
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, 1024 + out_lora_extra, false);
            ggml_build_forward_expand(gf, logits);

            if (!cached_dynamic_output_alloc.valid() ||
                cached_dynamic_output_alloc.owner_ctx != w.ctx ||
                cached_dynamic_output_alloc.backend != backend) {
                cached_dynamic_output_alloc.free();
                cached_dynamic_output_alloc.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                cached_dynamic_output_alloc.owner_ctx = w.ctx;
                cached_dynamic_output_alloc.backend = backend;
            }
            if (!cached_dynamic_output_alloc.alloc ||
                !ggml_gallocr_alloc_graph(cached_dynamic_output_alloc.alloc, gf)) {
                ggml_free(ctx);
                return false;
            }
            const float * output_input = last_only
                ? final_embd.data() + (size_t)(n_tokens - 1) * n_embd
                : final_embd.data();
            ggml_backend_tensor_set(inp, output_input, 0,
                                    sizeof(float) * (size_t)n_embd * output_tokens);
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                ggml_free(ctx);
                return false;
            }

            out_logits->resize((size_t)w.n_vocab);
            const size_t logits_offset = last_only ? 0 :
                (size_t)(n_tokens - 1) * (size_t)w.n_vocab * sizeof(float);
            ggml_backend_tensor_get(logits, out_logits->data(), logits_offset,
                                    sizeof(float) * (size_t)w.n_vocab);
            if (verify_hooks && verify_hooks->all_logits_out) {
                verify_hooks->all_logits_out->resize((size_t) w.n_vocab * n_tokens);
                ggml_backend_tensor_get(logits, verify_hooks->all_logits_out->data(), 0,
                                        sizeof(float) * (size_t) w.n_vocab * n_tokens);
            }
            ggml_free(ctx);
        }
        if (telemetry) telemetry->output_us += ds4_elapsed_us(output_t0, Ds4TimingClock::now());
    } else if (out_logits) {
        // Return full HC state for next shard (all n_hc streams)
        out_logits->resize((size_t)hc_dim * n_tokens);
        memcpy(out_logits->data(), hc_state.data(), sizeof(float) * hc_dim * n_tokens);
    }

    // Update compressor state.  Multi-token prefill may cross one or more
    // boundaries even when the chunk itself does not end on a boundary.
    const int next_pos = kv_start + n_tokens;
    for (int il = layer_begin; il < layer_end; ++il) {
        ds4_advance_comp_counters(w, cache, il, next_pos);
    }

    cache.cur_pos = next_pos;
    if (telemetry) telemetry->total_us += ds4_elapsed_us(step_t0, Ds4TimingClock::now());
    return true;
}

// ─── Layer-major prefill ────────────────────────────────────────────────

static bool ds4_layer_major_device_residual_requested() {
    static const bool requested = ds4_env_flag("LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL");
    return requested;
}

size_t deepseek4_layer_major_residual_rows(size_t free_b, size_t row_bytes) {
    // The most rows with rows * row_bytes + headroom < free_b.
    if (row_bytes == 0 || free_b <= DS4_LAYER_MAJOR_RESIDUAL_HEADROOM) return 0;
    return (free_b - DS4_LAYER_MAJOR_RESIDUAL_HEADROOM - 1) / row_bytes;
}

int deepseek4_layer_major_device_rows(int device, const DeepSeek4Weights & w) {
    if (!ds4_layer_major_device_residual_requested() || device < 0) return 0;
    size_t free_b = 0, total_b = 0;
    ggml_backend_cuda_get_device_memory(device, &free_b, &total_b);
    const size_t rows = deepseek4_layer_major_residual_rows(
        free_b, (size_t) w.n_hc * (size_t) w.n_embd * sizeof(float));
    return (int) std::min<size_t>(rows, (size_t) std::numeric_limits<int>::max());
}

int deepseek4_layer_major_pass_bands(const std::vector<int> & bands, int tail_rows, long long device_rows) {
    const int n = (int) bands.size();
    if (device_rows <= 0 || n <= 2) return n;
    long long rows = tail_rows;
    for (int count : bands) rows += count;
    if (rows <= device_rows) return n;
    // A pass that stops before the last band leaves the tail to a later one.
    rows = (long long) bands[0] + bands[1];
    if (rows > device_rows) return n;
    int k = 2;
    while (k < n - 1 && rows + bands[k] <= device_rows) rows += bands[k++];
    return k;
}

bool deepseek4_prefill_layer_major(
        ggml_backend_t backend, int device, const DeepSeek4Weights & w, DeepSeek4Cache & cache,
        const float * embed, const int32_t * token_ids, int kv_start,
        const std::vector<int> & bands, DeepSeek4StepTelemetry * telemetry,
        MoeHybridStorage * moe_hybrid, MoeExpertComputeRuntime * expert_runtime,
        MoeHybridRoutingStats * routing_stats, int layer_end,
        DeepSeek4LayerMajorTail * tail) {
    const int n_embd = w.n_embd, n_hc = w.n_hc;
    const int n_run_layers = layer_end > 0 ? std::min(layer_end, w.n_layer) : w.n_layer;
    const size_t hc_dim = (size_t) n_hc * (size_t) n_embd;
    int n_tokens = 0;
    for (int count : bands) {
        if (count < DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS || count > DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS) return false;
        n_tokens += count;
    }
    if (!moe_hybrid || bands.empty() || cache.layer_major_band) return false;

    // The residual copies of every position between layers, and each token's
    // staggered pre-mix (one-hot copy 0 before the first layer).
    // LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL=1 keeps the residual between layers
    // on the target device when it fits next to DS4_LAYER_MAJOR_RESIDUAL_HEADROOM
    // of free memory; else host.
    ggml_context * resid_ctx = nullptr;
    ggml_backend_buffer_t resid_buf = nullptr;
    ggml_tensor * device_residual = nullptr;
    // A dense-owner split's expert-only rank runs the same bands without a
    // residual or Engram rows (ds4_expert_only_step).
    const bool expert_only = cache.cluster_rt && ds4_cluster_is_expert_only_rank(*cache.cluster_rt);
    if (ds4_layer_major_device_residual_requested() && device >= 0 && !expert_only) {
        const size_t bytes = (size_t) n_tokens * hc_dim * sizeof(float);
        size_t free_b = 0, total_b = 0;
        ggml_backend_cuda_get_device_memory(device, &free_b, &total_b);
        if ((size_t) n_tokens > deepseek4_layer_major_residual_rows(free_b, hc_dim * sizeof(float))) {
            // Cached pool blocks count as used: release them and look again
            // before falling back to the host residual.
            ggml_backend_synchronize(backend);
            ggml_backend_cuda_trim_pool(backend);
            if (moe_hybrid->cold_backend && moe_hybrid->cold_backend != backend) {
                ggml_backend_synchronize(moe_hybrid->cold_backend);
                ggml_backend_cuda_trim_pool(moe_hybrid->cold_backend);
            }
            ggml_backend_cuda_get_device_memory(device, &free_b, &total_b);
        }
        if ((size_t) n_tokens <= deepseek4_layer_major_residual_rows(free_b, hc_dim * sizeof(float))) {
            ggml_init_params p{};
            p.mem_size = 2 * ggml_tensor_overhead();
            p.no_alloc = true;
            resid_ctx = ggml_init(p);
            if (resid_ctx) {
                device_residual = ggml_new_tensor_2d(resid_ctx, GGML_TYPE_F32, (int64_t) hc_dim, n_tokens);
                resid_buf = ggml_backend_alloc_ctx_tensors(resid_ctx, backend);
                if (!resid_buf) device_residual = nullptr;
            }
        }
        // The first placement, and every pass that falls back to the host.
        static bool logged = false;
        if (!logged || !device_residual) {
            logged = true;
            std::fprintf(stderr, "[deepseek4] layer-major residual on %s (%.1f MiB, free %.1f MiB)\n",
                         device_residual ? "device" : "host", bytes / 1048576.0, free_b / 1048576.0);
        }
    }
    struct ResidualRelease {
        ggml_context * ctx; ggml_backend_buffer_t buf;
        ~ResidualRelease() { if (buf) ggml_backend_buffer_free(buf); if (ctx) ggml_free(ctx); }
    } residual_release{resid_ctx, resid_buf};
    std::vector<float> residual(device_residual || expert_only ? 0 : (size_t) n_tokens * hc_dim);
    std::vector<float> pre((size_t) n_tokens * (size_t) n_hc, 0.0f);
    for (int t = 0; t < n_tokens; ++t) pre[(size_t) t * n_hc] = 1.0f;
    // Each band hashes its Engram rows from the tokens before it, whatever
    // the context holds after a previous layer's pass.
    const DeepSeek4EngramTokens context_before = cache.engram_tokens;

    // Pipelined prefill: overlap one band's cold-owner FFN with the next
    // band's attention on the primary (needs the device residual and the
    // device owner join). Each caller band, a chunk the caller starts at
    // every restore point, runs as max(N, 2) equal parts of at least 64 rows
    // (the grouped MoE kernels' minimum), so two parts in flight hold one
    // chunk's rows. The parts depend on the chunk alone, not on free memory
    // or on where the pass starts: a restored prefix and a cold prefill of
    // the same prompt run the same bands. Without the device residual, or
    // after a failed prefill turned the pipeline off, the same parts run in
    // turn.
    const int pipeline_bands = deepseek4_prefill_pipeline_bands();
    const bool pipeline_requested = pipeline_bands > 0;
    // A cluster rank pipelines only when every rank does: every band is a
    // collective, so the ranks agree on pipelining (the parts depend on the
    // agreed chunks alone, so they match). Without cluster pipelining a rank
    // keeps the caller's bands whole.
    const bool cluster_multi = cache.cluster_rt && cache.cluster_rt->size() > 1;
    const bool cluster_pipeline = !cluster_multi || ds4_cluster_prefill_pipeline_enabled(bands);
    const std::vector<int> run_bands = pipeline_requested && cluster_pipeline
        ? deepseek4_pipeline_parts(bands, pipeline_bands)
        : bands;
    Ds4PrefillPipeline pipeline_state;
    // Dense-owner split: the pipeline defers the cold owner behind the device
    // owner join, which rank 0 does not run there: every rank reports 0 below.
    bool pipelined = pipeline_requested && cluster_pipeline && device_residual && !cache.pipeline_off &&
        !(cache.cluster_rt && ds4_cluster_dense_mode(*cache.cluster_rt));
    if (cluster_multi && pipeline_requested && cluster_pipeline) {
        std::vector<int32_t> flags;
        std::string agree_err;
        if (!ds4_cluster_allgather_i32(*cache.cluster_rt, backend, pipelined ? 1 : 0, flags, &agree_err)) {
            std::fprintf(stderr, "[deepseek4-cluster] pipeline agreement failed: %s\n", agree_err.c_str());
            return false;
        }
        for (int32_t v : flags) if (v <= 0) pipelined = false;
        if (flags.empty()) pipelined = false;
    }
    {
        static bool logged = false;
        if (pipeline_requested && !logged) {
            logged = true;
            std::fprintf(stderr, "[deepseek4] layer-major prefill pipeline %s (%zu bands)\n",
                         pipelined ? "active"
                         : !cluster_pipeline ? "inactive (cluster bands too short)"
                         : !device_residual ? "inactive (needs the device residual)"
                         : cache.cluster_rt && ds4_cluster_dense_mode(*cache.cluster_rt)
                                            ? "inactive (not with --cluster-dense-rank 0)"
                                            : "inactive (off after a failed prefill)",
                         run_bands.size());
        }
    }

    DeepSeek4LayerMajorBand band;
    band.selection_columns = n_tokens;
    band.device_residual = device_residual;
    if (pipelined && run_bands.size() >= 2) {
        int max_rows = 0;
        for (int c : run_bands) max_rows = std::max(max_rows, c);
        if (pipeline_state.init(backend, moe_hybrid->cold_backend, n_embd, max_rows)) {
            band.pipeline = &pipeline_state;
        } else {
            std::fprintf(stderr, "[deepseek4] pipeline staging allocation failed; bands run in turn\n");
        }
    }
    unsigned pipeline_step = 0;
    // Engram rows depend only on a band's tokens: read once, ahead of the
    // pass, and reused by the band's second Engram layer.
    Ds4EngramReadAhead engram_ahead;
    std::vector<std::vector<float>> & band_keys = engram_ahead.keys;
    std::vector<uint8_t> band_keys_shared(run_bands.size(), 0);
    if (ds4_engram_on_device() && w.engram_runtime && token_ids && !expert_only) {
        engram_ahead.start(w, context_before, token_ids, kv_start, run_bands);
    }
    std::vector<float> band_pre, band_out;
    bool ok = true;
    for (int il = 0; il < n_run_layers && ok; ++il) {
        const int engram_layer = band_keys.empty() ? -1 : w.engram_runtime->layer_index(il);
        int first = 0;
        for (size_t bi = 0; bi < run_bands.size(); ++bi) {
            if (engram_layer >= 0 && !engram_ahead.wait((int) bi, engram_layer, telemetry)) {
                ok = false;
                break;
            }
            const int count = run_bands[bi];
            const int pos = kv_start + first;
            band.graph_slot = band.pipeline ? (int) (pipeline_step++ & 1) : 0;
            cache.engram_tokens = context_before;
            for (int t = std::max(0, first - DeepSeek4EngramTokens::kSize); t < first; ++t) {
                cache.engram_tokens.put(kv_start + t, token_ids[t]);
            }
            band_pre.assign(pre.begin() + (ptrdiff_t) first * n_hc,
                            pre.begin() + (ptrdiff_t) (first + count) * n_hc);
            band.staggered_pre = &band_pre;
            band.selection_first = first;
            band.engram_keys = band_keys.empty() ? nullptr : &band_keys[bi];
            band.engram_keys_shared = band_keys.empty() ? nullptr : &band_keys_shared[bi];
            cache.layer_major_band = &band;
            const float * input = il == 0 ? embed + (size_t) first * n_embd
                                : device_residual || expert_only ? nullptr
                                                  : residual.data() + (size_t) first * hc_dim;
            if (!device_residual && !expert_only) {
                // Host residual: ensure prior band copies/graphs finish before
                // this band's graph capture begins.
                ggml_backend_synchronize(backend);
                if (moe_hybrid->cold_backend && moe_hybrid->cold_backend != backend) {
                    ggml_backend_synchronize(moe_hybrid->cold_backend);
                }
            }
            ok = deepseek4_step_layer_range(
                backend, device, w, cache, band_out, input, count, pos, il, il + 1,
                /*out_logits=*/nullptr, token_ids + first, telemetry,
                /*allow_decode_graph_reuse=*/true, /*verify_hooks=*/nullptr,
                moe_hybrid, expert_runtime, routing_stats);
            cache.layer_major_band = nullptr;
            if (!ok || (!expert_only && band_out.size() != (size_t) count * hc_dim)) {
                std::fprintf(stderr, "[deepseek4] layer-major prefill failed at layer %d pos %d\n", il, pos);
                ok = false;
                break;
            }
            if (!device_residual && !expert_only) {
                std::memcpy(residual.data() + (size_t) first * hc_dim, band_out.data(),
                            band_out.size() * sizeof(float));
            }
            std::copy(band_pre.begin(), band_pre.end(), pre.begin() + (ptrdiff_t) first * n_hc);
            first += count;
        }
    }
    if (band.pipeline) ok = ds4_pipeline_finish_all(pipeline_state, backend, ok);
    if (ok && tail) {
        // tail->rows on entry: how many trailing rows to hand back (0 = the
        // whole last band).
        const int rows = tail->rows > 0 ? std::min(tail->rows, n_tokens) : run_bands.back();
        const int first = n_tokens - rows;
        tail->rows = rows;
        tail->selection_first = first;
        tail->selection_columns = n_tokens;
        tail->residual.resize((size_t) rows * hc_dim);
        if (device_residual) {
            ok = ds4_residual_rows_copy(device_residual, first, rows, tail->residual.data(),
                                        /*to_device=*/false);
        } else if (!expert_only) {
            std::memcpy(tail->residual.data(), residual.data() + (size_t) first * hc_dim,
                        sizeof(float) * tail->residual.size());
        }
        tail->pre.assign(pre.begin() + (ptrdiff_t) first * n_hc, pre.end());
    }
    // The context after the whole prompt, as a chunked prefill leaves it.
    cache.engram_tokens = context_before;
    for (int t = std::max(0, n_tokens - DeepSeek4EngramTokens::kSize); t < n_tokens; ++t) {
        cache.engram_tokens.put(kv_start + t, token_ids[t]);
    }
    cache.cur_pos = kv_start + n_tokens;
    return ok;
}

DeepSeek4LayerGeometry deepseek4_layer_geometry(const DeepSeek4Weights & w, int layer) {
    const uint32_t ratio = (layer >= 0 && (size_t) layer < w.compress_ratios.size())
        ? w.compress_ratios[(size_t) layer] : 0;
    return deepseek4_layer_geometry_from_ratio(
        ratio, w.head_dim, w.n_swa, w.n_indexer_head_dim,
        deepseek4_is_kv_source(w, layer), deepseek4_is_index_source(w, layer));
}

std::vector<DeepSeek4LayerGeometry> deepseek4_layer_geometries(const DeepSeek4Weights & w) {
    std::vector<DeepSeek4LayerGeometry> out;
    out.reserve((size_t) std::max(0, w.n_layer));
    for (int il = 0; il < w.n_layer; ++il) out.push_back(deepseek4_layer_geometry(w, il));
    return out;
}

// ─── Cache management ───────────────────────────────────────────────────

bool create_deepseek4_cache(ggml_backend_t backend,
                             const DeepSeek4Weights & w,
                             int max_ctx,
                             DeepSeek4Cache & out) {
    out.n_layer = w.n_layer;
    out.max_ctx = max_ctx;
    out.cur_pos = 0;
    out.layers.resize(w.n_layer);

    ggml_init_params ctx_params{};
    ctx_params.mem_size = ggml_tensor_overhead() * (size_t)(w.n_layer * 9 + 8) + 4096;
    ctx_params.no_alloc = true;
    out.ctx = ggml_init(ctx_params);
    if (!out.ctx) {
        return false;
    }

    for (int il = 0; il < w.n_layer; ++il) {
        DeepSeek4LayerCache & lc = out.layers[il];
        const DeepSeek4LayerGeometry g = deepseek4_layer_geometry(w, il);

        lc.raw_kv = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F16, g.head_dim, g.raw_rows);
        char name[64];
        std::snprintf(name, sizeof(name), "ds4_raw_kv_%d", il);
        ggml_set_name(lc.raw_kv, name);

        lc.n_comp = 0;
        lc.n_index_comp = 0;

        // Readers of a shared compressed cache (V4.1) allocate nothing beyond
        // the raw ring; they reach the source's rows through ds4_comp_cache().
        if (!g.has_comp) {
            continue;
        }

        const int64_t comp_cap = g.comp_capacity(max_ctx);
        lc.comp_kv = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F16, g.head_dim, comp_cap);
        std::snprintf(name, sizeof(name), "ds4_comp_kv_%d", il);
        ggml_set_name(lc.comp_kv, name);

        if (g.has_comp_state()) {
            lc.attn_compressor.state_kv = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, g.comp_width, g.comp_state_rows);
            lc.attn_compressor.state_score = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, g.comp_width, g.comp_state_rows);
            std::snprintf(name, sizeof(name), "ds4_comp_state_kv_%d", il);
            ggml_set_name(lc.attn_compressor.state_kv, name);
            std::snprintf(name, sizeof(name), "ds4_comp_state_score_%d", il);
            ggml_set_name(lc.attn_compressor.state_score, name);
        }

        if (g.has_index) {
            lc.index_comp_kv = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F16, g.index_dim, comp_cap);
            std::snprintf(name, sizeof(name), "ds4_index_comp_kv_%d", il);
            ggml_set_name(lc.index_comp_kv, name);
            if (g.has_index_state()) {
                lc.indexer_compressor.state_kv = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32,
                                                                    g.index_state_width, g.index_state_rows);
                lc.indexer_compressor.state_score = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32,
                                                                       g.index_state_width, g.index_state_rows);
                std::snprintf(name, sizeof(name), "ds4_index_state_kv_%d", il);
                ggml_set_name(lc.indexer_compressor.state_kv, name);
                std::snprintf(name, sizeof(name), "ds4_index_state_score_%d", il);
                ggml_set_name(lc.indexer_compressor.state_score, name);
            }
        }
    }

    out.hc_state = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, deepseek4_hc_state_elements(w));
    ggml_set_name(out.hc_state, "ds4_hc_state");

    out.buf = ggml_backend_alloc_ctx_tensors(out.ctx, backend);
    if (!out.buf) {
        ggml_free(out.ctx);
        out.ctx = nullptr;
        return false;
    }

    ggml_backend_buffer_clear(out.buf, 0);
    size_t total_bytes = ggml_backend_buffer_get_size(out.buf);
    // A shared top-k selection (V4.1) is carried across one layer-major pass
    // in a device store with a column per token of that pass (at most
    // DS4_LAYER_MAJOR_PROMPT_SPAN plus a bounded-replay SWA tail): size it for
    // the pass span now, so the load-time fit check counts it without reserving
    // whole-context columns no pass can populate.
    if (w.shared_index_topk) {
        if (!out.layer_range_cache) out.layer_range_cache = new DeepSeek4LayerRangeCache();
        Ds4IndexSelectionStore & store = out.layer_range_cache->index_selection;
        const int store_cols = deepseek4_index_selection_store_columns(w, max_ctx);
        if (!store.ensure(backend, w, store_cols)) {
            std::fprintf(stderr, "[deepseek4] index selection store allocation failed (ctx=%d cols=%d)\n",
                         max_ctx, store_cols);
            return false;
        }
        total_bytes += ggml_nbytes(store.rows);
    }
    std::fprintf(stderr, "[deepseek4] KV cache: %.1f MB for ctx=%d\n",
                 (double)total_bytes / (1024.0 * 1024.0), max_ctx);
    return true;
}

void free_deepseek4_cache(DeepSeek4Cache & c) {
    delete c.layer_range_cache;
    c.layer_range_cache = nullptr;
    if (c.ctx) { ggml_free(c.ctx); c.ctx = nullptr; }
    if (c.buf) { ggml_backend_buffer_free(c.buf); c.buf = nullptr; }
    c.layers.clear();
    c.hc_state = nullptr;
}

uint64_t deepseek4_cache_index_selection_bytes(const DeepSeek4Cache & c) {
    uint64_t total = 0;
    if (c.layer_range_cache && c.layer_range_cache->index_selection.buf) {
        total += static_cast<uint64_t>(
            ggml_backend_buffer_get_size(c.layer_range_cache->index_selection.buf));
    }
    if (c.ctx && ds4_hybrid_runtime.owner_ctx == c.ctx &&
        ds4_hybrid_runtime.index_selection.buf) {
        total += static_cast<uint64_t>(
            ggml_backend_buffer_get_size(ds4_hybrid_runtime.index_selection.buf));
    }
    return total;
}

void reset_deepseek4_cache(DeepSeek4Cache & c) {
    c.cur_pos = 0;
    c.engram_tokens.reset();
    for (DeepSeek4LayerCache & lc : c.layers) {
        lc.n_comp = 0;
        lc.n_index_comp = 0;
    }
    if (c.buf) {
        ggml_backend_buffer_clear(c.buf, 0);
    }
}

void deepseek4_release_prefill_scratch(
        DeepSeek4Cache & c,
        MoeHybridStorage * moe_hybrid) {
    DeepSeek4LayerRangeCache * runtime = c.layer_range_cache;
    ggml_backend_t primary_backend = runtime ? runtime->backend : nullptr;
    ggml_backend_t cold_backend = moe_hybrid ? moe_hybrid->cold_backend : nullptr;

    // The last owner/attention graph can still be executing asynchronously.
    // All arenas below are backend allocations, so synchronize both owners
    // before destroying either side.
    if (primary_backend) {
        ggml_backend_synchronize(primary_backend);
    }
    if (cold_backend && cold_backend != primary_backend) {
        ggml_backend_synchronize(cold_backend);
    }

    size_t free_before = 0;
    size_t total_bytes = 0;
    if (runtime && runtime->device >= 0) {
        ggml_backend_cuda_get_device_memory(
            runtime->device, &free_before, &total_bytes);
    }

    if (runtime) {
        runtime->release_prefill_scratch();
    }
    if (runtime && ds4_layer_major_shared_owner == runtime->owner_ctx) {
        if (ds4_layer_major_shared_alloc) {
            ggml_gallocr_free(ds4_layer_major_shared_alloc);
            ds4_layer_major_shared_alloc = nullptr;
        }
        ds4_layer_major_shared_owner = nullptr;
        ds4_layer_major_shared_backend = nullptr;
    }
    if (runtime && ds4_layer_major_meta_owner == runtime->owner_ctx) {
        ds4_layer_major_meta_arena.clear();
        ds4_layer_major_meta_arena.shrink_to_fit();
        ds4_layer_major_meta_owner = nullptr;
    }
    if (moe_hybrid) moe_hybrid->release_prefill_arenas();

    static const bool report_release = [] {
        const char * value = std::getenv("LUCE_DS4_TIMING");
        return value != nullptr && value[0] != '\0' &&
               std::strcmp(value, "0") != 0;
    }();
    if (report_release && runtime && runtime->device >= 0) {
        size_t free_after = 0;
        ggml_backend_cuda_get_device_memory(
            runtime->device, &free_after, &total_bytes);
        std::fprintf(stderr,
                     "[deepseek4] released prefill scratch: "
                     "primary free %.1f->%.1f MiB\n",
                     free_before / (1024.0 * 1024.0),
                     free_after / (1024.0 * 1024.0));
    }
}

std::vector<int> deepseek4_pipeline_parts(const std::vector<int> & bands, int pipeline_bands) {
    constexpr int kMinPartRows = 64;  // the grouped MoE kernels' minimum
    const int per_band = std::max(2, pipeline_bands);
    std::vector<int> parts;
    for (int c : bands) {
        const int n = std::max(1, std::min(per_band, c / kMinPartRows));
        for (int p = 0; p < n; ++p) parts.push_back(c / n + (p < c % n ? 1 : 0));
    }
    return parts;
}

int deepseek4_prefill_pipeline_bands() {
    static const int bands = [] {
        const char * v = std::getenv("LUCE_DS4_PREFILL_PIPELINE");
        return v && *v ? std::max(0, std::atoi(v)) : 0;
    }();
    return bands;
}

void deepseek4_release_retry_scratch(DeepSeek4Cache & c,
                                     MoeHybridStorage * moe_hybrid) {
    deepseek4_release_prefill_scratch(c, moe_hybrid);
    if (c.layer_range_cache) c.layer_range_cache->prepare_for_new_prefill();
    if (moe_hybrid) moe_hybrid->release_graph_caches();
}

void deepseek4_release_image_scratch(DeepSeek4Cache & c,
                                     MoeHybridStorage * moe_hybrid) {
    deepseek4_release_prefill_scratch(c, moe_hybrid);
    delete c.layer_range_cache;
    c.layer_range_cache = nullptr;
    if (moe_hybrid) moe_hybrid->release_graph_caches();
}

}  // namespace luce::common

// ══════════════════════════════════════════════════════════════════════
//  DSpark drafter forward graph (appended to deepseek4_graph.cpp so it can
//  reuse the file-static DS4 sub-builders: build_rms_norm, build_tail_rope_*,
//  build_moe_ffn, build_shared_ffn). See deepseek4_dspark.h for the contract.
//
//  Mirrors deepseek-ai/DeepSeek-V4-Flash-DSpark inference/model.py:
//    forward_embed -> main_x = main_norm(main_proj(cat[h40,h41,h42]))
//    per layer (DSparkBlock): HC-pre (per block position) -> attn_norm ->
//      DSparkAttention (bidirectional over [ctx main-KV ++ block-KV]) ->
//      HC-post ; HC-pre -> ffn_norm -> MoE -> HC-post
//    tail: hc_head collapse -> out_norm  (input to the tied lm_head + Markov)
//
//  The ggml_ds4_hc_* ops are single-token, so HC-pre/HC-post run per block
//  position; attention batches all block positions together (bidirectional).
// ══════════════════════════════════════════════════════════════════════

#include "deepseek4_dspark.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace luce::common {

namespace {

// Fresh MLA attention for the drafter: no KV cache, no compression. The 5
// block queries attend over an explicit [ctx main-context KV ++ block KV]
// tensor with full (bidirectional) visibility, plus the learned per-head sink.
static ggml_tensor * build_dspark_attention(
        ggml_context * ctx,
        ggml_tensor * cur,      // [n_embd, block]  (post attn_norm)
        ggml_tensor * main_x,   // [n_embd, ctx_len] (post main_norm, shared)
        ggml_tensor * cached_ctx_kv, // optional [head_dim, ctx_len], already normed+RoPE
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int ctx_len,
        ggml_tensor * pos_block,   // I32[block]    absolute positions committed..committed+block-1
        ggml_tensor * neg_block,   // I32[block]    -(block positions)
        ggml_tensor * pos_ctx,     // I32[ctx_len]  absolute positions committed-ctx_len..committed-1
        ggml_tensor * attn_mask,   // F32[ctx_len+block], 0 or -inf
        bool flash,                // D=512 flash kernel instead of BLAS products
        ggml_tensor ** flash_mask_cache = nullptr,  // the F16 flash mask, shared by the layers
        int head_begin = 0,        // cluster split: this rank's heads; the result is
        int head_count = 0) {      // then a partial sum over its output groups
    const int head_dim  = w.head_dim;
    const int n_head_all = w.n_head;
    const bool head_split = head_count > 0 && head_count != n_head_all;
    const int n_head    = head_split ? head_count : n_head_all;
    const int n_rot     = w.n_rot;
    const int n_lora_o  = w.n_lora_o;
    const int n_out_group = w.n_out_group;
    const int block     = (int) cur->ne[1];
    const float eps     = w.rms_eps;
    // DSparkAttention has compress_ratio==0 -> base RoPE, YaRN disabled.
    const float rope_freq = w.rope_freq_base;
    const float rope_scale = 1.0f, rope_ext = 0.0f, rope_attn = 1.0f;
    const int rope_orig = (int) w.rope_orig_ctx;

    // ── Q path (block queries) ──────────────────────────────────────
    ggml_tensor * qr = build_rms_norm(ctx, ggml_mul_mat(ctx, L.attn_q_a, cur), L.attn_q_a_norm, eps);
    ggml_tensor * q_b_w = head_split
        ? ggml_view_2d(ctx, L.attn_q_b, L.attn_q_b->ne[0], (int64_t) n_head * head_dim,
                       L.attn_q_b->nb[1], (size_t) head_begin * head_dim * L.attn_q_b->nb[1])
        : L.attn_q_b;
    ggml_tensor * sinks = L.attn_sinks && head_split
        ? ggml_view_1d(ctx, L.attn_sinks, n_head, (size_t) head_begin * ggml_element_size(L.attn_sinks))
        : L.attn_sinks;
    ggml_tensor * q = ggml_mul_mat(ctx, q_b_w, qr);               // [n_head*head_dim, block]
    q = ggml_reshape_3d(ctx, q, head_dim, n_head, block);
    if (w.attn_q_head_norm) {
        q = ggml_rms_norm(ctx, q, eps);                           // per-head unweighted (V4)
    }
    q = build_tail_rope_3d(ctx, q, pos_block, n_rot, head_dim, n_head, block,
                           rope_freq, rope_scale, rope_ext, rope_attn,
                           w.rope_yarn_beta_fast, w.rope_yarn_beta_slow, rope_orig);

    // ── KV: block positions ─────────────────────────────────────────
    ggml_tensor * kv_b = build_rms_norm(ctx, ggml_mul_mat(ctx, L.attn_kv, cur), L.attn_kv_a_norm, eps);
    kv_b = build_tail_rope_2d(ctx, kv_b, pos_block, n_rot, head_dim, block,
                              rope_freq, rope_scale, rope_ext, rope_attn,
                              w.rope_yarn_beta_fast, w.rope_yarn_beta_slow, rope_orig);

    // ── KV: context positions (from shared main_x) ──────────────────
    ggml_tensor * kv_attn = kv_b;
    int n_attn = block;
    if (ctx_len > 0) {
        ggml_tensor * kv_c = cached_ctx_kv;
        if (!kv_c) {
            kv_c = build_rms_norm(ctx, ggml_mul_mat(ctx, L.attn_kv, main_x), L.attn_kv_a_norm, eps);
            kv_c = build_tail_rope_2d(ctx, kv_c, pos_ctx, n_rot, head_dim, ctx_len,
                                      rope_freq, rope_scale, rope_ext, rope_attn,
                                      w.rope_yarn_beta_fast, w.rope_yarn_beta_slow, rope_orig);
        }
        kv_attn = ggml_concat(ctx, kv_c, kv_b, 1);               // [head_dim, ctx_len+block]
        n_attn = ctx_len + block;
    }

    ggml_tensor * context = nullptr;
    if (flash) {
        // The same scores, sink softmax and value product in the DS4 D=512
        // kernel (one shared latent head is both key and value).
        ggml_tensor * q_fa = ggml_permute(ctx, q, 0, 2, 1, 3);          // [head_dim, block, n_head]
        ggml_tensor * kv_fa = ggml_reshape_3d(ctx, kv_attn, head_dim, n_attn, 1);
        ggml_tensor * mask_fa = nullptr;
        if (attn_mask) {
            // Every layer attends over the same rows: build the F16 mask once.
            if (flash_mask_cache && *flash_mask_cache &&
                (*flash_mask_cache)->ne[0] == n_attn && (*flash_mask_cache)->ne[1] == block) {
                mask_fa = *flash_mask_cache;
            } else {
                mask_fa = ggml_cast(ctx, ggml_repeat(ctx, ggml_reshape_2d(ctx, attn_mask, n_attn, 1),
                                                     ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_attn, block)),
                                    GGML_TYPE_F16);
                if (flash_mask_cache) *flash_mask_cache = mask_fa;
            }
        }
        context = ggml_flash_attn_ext(ctx, q_fa, kv_fa, kv_fa, mask_fa,
                                      1.0f / sqrtf((float) head_dim), 0.0f, 0.0f);
        if (sinks) {
            ggml_flash_attn_ext_add_sinks(context, sinks);
        }
        ggml_flash_attn_ext_set_prec(context, GGML_PREC_F32);
        ggml_flash_attn_ext_set_ds4_sparse(context, n_attn, n_attn, 0, 32);
    }

    // ── Scores + sink softmax (full visibility, no causal mask) ─────
    if (!context) {
        ggml_tensor * q_flat = ggml_reshape_2d(ctx, q, head_dim, (int64_t) n_head * block);
        ggml_tensor * scores = ggml_mul_mat(ctx, kv_attn, q_flat);    // [n_attn, n_head*block]
        scores = ggml_scale(ctx, scores, 1.0f / sqrtf((float) head_dim));
        if (attn_mask) {
            // Runtime mask keeps a fixed n_swa-wide graph mathematically
            // equivalent to the shorter valid prompt window. Padded context
            // columns receive -inf; block columns remain visible.
            scores = ggml_add(ctx, scores, ggml_repeat(ctx, attn_mask, scores));
        }
        ggml_tensor * probs = nullptr;
        if (sinks) {
            ggml_tensor * sink = ggml_reshape_2d(ctx, sinks, 1, n_head);
            ggml_tensor * sink_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, (int64_t) n_head * block);
            sink = ggml_repeat(ctx, sink, sink_shape);
            ggml_tensor * sws = ggml_concat(ctx, scores, sink, 0);    // [n_attn+1, n_head*block]
            ggml_tensor * pws = ggml_soft_max(ctx, sws);
            probs = ggml_view_2d(ctx, pws, n_attn, (int64_t) n_head * block, pws->nb[1], 0);
        } else {
            probs = ggml_soft_max(ctx, scores);
        }

        // ── Context, inverse RoPE, grouped low-rank output ──────────────
        ggml_tensor * kv_T = ggml_cont(ctx, ggml_transpose(ctx, kv_attn));  // [n_attn, head_dim]
        context = ggml_mul_mat(ctx, kv_T, probs);                           // [head_dim, n_head*block]
    }
    context = ggml_reshape_3d(ctx, context, head_dim, n_head, block);
    context = build_tail_rope_3d(ctx, context, neg_block, n_rot, head_dim, n_head, block,
                                 rope_freq, rope_scale, rope_ext, rope_attn,
                                 w.rope_yarn_beta_fast, w.rope_yarn_beta_slow, rope_orig);
    ggml_tensor * attn_out = ggml_reshape_2d(ctx, context, (int64_t) head_dim * n_head, block);
    const int heads_per_group = n_head_all / n_out_group;
    const int group_dim = head_dim * heads_per_group;
    const int n_groups = head_split ? n_head / heads_per_group : n_out_group;
    const int group_first = head_split ? head_begin / heads_per_group : 0;
    attn_out = ggml_reshape_3d(ctx, attn_out, group_dim, n_groups, block);
    attn_out = ggml_cont(ctx, ggml_permute(ctx, attn_out, 0, 2, 1, 3));  // [group_dim, block, n_groups]
    ggml_tensor * out_a_3d = ggml_reshape_3d(ctx, L.attn_output_a, group_dim, n_lora_o, n_out_group);
    if (head_split) {
        out_a_3d = ggml_view_3d(ctx, out_a_3d, group_dim, n_lora_o, n_groups,
                                out_a_3d->nb[1], out_a_3d->nb[2],
                                (size_t) group_first * out_a_3d->nb[2]);
    }
    ggml_tensor * attn_low = ggml_mul_mat(ctx, out_a_3d, attn_out);      // [n_lora_o, block, n_groups]
    attn_low = ggml_cont(ctx, ggml_permute(ctx, attn_low, 0, 2, 1, 3));  // [n_lora_o, n_groups, block]
    attn_low = ggml_reshape_2d(ctx, attn_low, (int64_t) n_lora_o * n_groups, block);
    ggml_tensor * out_b_w = head_split
        ? ggml_view_2d(ctx, L.attn_output_b, (int64_t) n_lora_o * n_groups,
                       L.attn_output_b->ne[1], L.attn_output_b->nb[1],
                       ggml_row_size(L.attn_output_b->type, (int64_t) group_first * n_lora_o))
        : L.attn_output_b;
    return ggml_mul_mat(ctx, out_b_w, attn_low);                         // [n_embd, block]
}

// Cluster split MoE: the router and its top-k run on every rank; each rank
// evaluates the routes that land on its experts (the others map to -1, which
// the MoE MMVQ skips and the masked combine drops) plus its slice of the
// shared expert. The result is this rank's partial of the FFN output.
static ggml_tensor * build_dspark_moe_split(ggml_context * ctx,
                                            ggml_tensor * cur,
                                            const DeepSeek4Weights & w,
                                            const DeepSeek4Layer & L,
                                            int n_tokens,
                                            ggml_tensor * expert_lut,    // I32 [1, n_expert, T]
                                            ggml_tensor * expert_valid,  // F32 [1, n_expert, T]
                                            int shexp_begin, int shexp_count) {
    const int n_embd = w.n_embd;
    const int n_ff_exp = w.n_ff_exp;
    Ds4MoeRouting routing = build_moe_routing(ctx, cur, w, L, n_tokens, nullptr);
    const int n_used = (int) routing.selected->ne[0];
    ggml_tensor * local_ids = ggml_reshape_2d(
        ctx, ggml_get_rows(ctx, expert_lut, routing.selected), n_used, n_tokens);
    ggml_tensor * cur_3d = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
    ggml_tensor * gate_e = ggml_mul_mat_id(ctx, L.ffn_gate_exps, cur_3d, local_ids);
    ggml_tensor * up_e = ggml_mul_mat_id(ctx, L.ffn_up_exps, cur_3d, local_ids);
    ggml_mul_mat_set_mixed_mmq(gate_e, w.mixed_mmq_policy);
    ggml_mul_mat_set_mixed_mmq(up_e, w.mixed_mmq_policy);
    gate_e = ggml_reshape_3d(ctx, gate_e, n_ff_exp, n_used, n_tokens);
    up_e = ggml_reshape_3d(ctx, up_e, n_ff_exp, n_used, n_tokens);
    ggml_tensor * mid_e = build_clamped_swiglu(ctx, gate_e, up_e, w.swiglu_clamp_exp);
    ggml_tensor * down_e = ggml_mul_mat_id(ctx, L.ffn_down_exps, mid_e, local_ids);
    ggml_mul_mat_set_mixed_mmq(down_e, w.mixed_mmq_policy);
    down_e = ggml_reshape_3d(ctx, down_e, n_embd, n_used, n_tokens);
    ggml_tensor * routed = ggml_moe_combine_masked(ctx, down_e, routing.weights, expert_valid,
                                                   routing.selected);
    ggml_tensor * shared = build_shared_ffn_slice(ctx, cur, w, L, shexp_begin, shexp_count);
    return shared ? ggml_add(ctx, routed, shared) : nullptr;
}

// Read a small F32 GPU tensor (HC scale, [k]) into host floats.
static void ds4_read_f32(ggml_tensor * t, float * dst, int k) {
    if (t) ggml_backend_tensor_get(t, dst, 0, sizeof(float) * (size_t) k);
    else   for (int i = 0; i < k; i++) dst[i] = 0.0f;
}

}  // namespace

// ── Cached drafter graph ────────────────────────────────────────────────
// The drafter forward runs every spec step with identical topology (ctx_len
// is constant once the feature window fills at n_swa). Rebuilding the
// multi-thousand-node graph, zero-initializing a fresh 256 MB arena and
// re-planning gallocr each call used to cost more than the 3-layer compute
// itself (~63 ms/step). Cache the built graph keyed by (ctx_len, block,
// drafter instance) and re-set only the inputs per call.
namespace {

// Cache DSpark context KV projections across speculative steps. Only newly
// committed target-feature columns are projected on the draft GPU, into a
// normed+RoPE KV window kept on that device.
// One projection graph for a given count of new columns.
struct DsparkContextKvGraph {
    int n_cols = -1;
    ggml_context * ctx = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * inp_features = nullptr;
    ggml_tensor * positions = nullptr;
    ggml_tensor * out = nullptr;   // [head_dim, n_cols, n_layer]
    void release() {
        if (alloc) ggml_gallocr_free(alloc);
        if (ctx) ggml_free(ctx);
        *this = DsparkContextKvGraph{};
    }
};

struct DsparkContextKvProjector {
    const void * drafter = nullptr;
    ggml_backend_t backend = nullptr;
    // A step projects accepted + 1 new columns, so the count changes from step
    // to step: one graph per count (slot = n_cols for 1..7, slot 0 for larger
    // counts such as the first full-window projection) instead of rebuilding
    // and re-planning one graph whenever the count differs from the last.
    static constexpr int kGraphSlots = 24;
    DsparkContextKvGraph graphs[kGraphSlots];

    int end_pos = -1;
    int valid = 0;
    std::vector<float> host_kv;   // the all-zero window before any context
    PinnedStage stage;   // inputs of one projection

    // The window stays on the draft device,
    // [head_dim, n_swa, n_layer] F32 with the valid rows end-aligned (the
    // layout the draft graph reads), double-buffered so each step's shift and
    // append is one batched copy from one buffer into the other.
    ggml_context * win_ctx = nullptr;
    ggml_backend_buffer_t win_buf = nullptr;
    ggml_tensor * win[2] = {nullptr, nullptr};
    int win_cur = 0;
    void release() {
        for (DsparkContextKvGraph & g : graphs) g.release();
        if (win_buf) ggml_backend_buffer_free(win_buf);
        if (win_ctx) ggml_free(win_ctx);
        *this = DsparkContextKvProjector{};
    }
};

thread_local DsparkContextKvProjector g_dspark_ctx_kv;

// Projects n_cols new feature columns to the drafter's per-layer context K/V,
// [head_dim, n_cols, n_layer] in *dev_out, queued on backend's stream.
// When `positions_override` is non-null, it supplies each column's exact
// absolute position (used by multi-slot batched context updates); otherwise
// positions are `first_pos .. first_pos + n_cols - 1`.
static bool dspark_project_context_columns(
        ggml_backend_t backend,
        const DSparkDrafter & d,
        const float * features,
        int n_cols,
        int first_pos,
        ggml_tensor ** dev_out,
        const int32_t * positions_override = nullptr) {
    if (!backend || !features || n_cols <= 0) return false;
    const DeepSeek4Weights & w = d.core;
    const int n_embd = w.n_embd;
    const int fc_in = d.n_target_layers * n_embd;
    const int head_dim = w.head_dim;
    DsparkContextKvProjector & P = g_dspark_ctx_kv;
    if (P.drafter != (const void *) &d || P.backend != backend) {
        for (DsparkContextKvGraph & g : P.graphs) g.release();
        P.drafter = (const void *) &d;
        P.backend = backend;
    }
    DsparkContextKvGraph & G =
        P.graphs[n_cols < DsparkContextKvProjector::kGraphSlots ? n_cols : 0];

    if (!G.ctx || G.n_cols != n_cols) {
        G.release();
        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(4096, false);
        ip.mem_buffer = nullptr;
        ip.no_alloc = true;
        G.ctx = ggml_init(ip);
        if (!G.ctx) return false;
        G.gf = ggml_new_graph_custom(G.ctx, 4096, false);
        G.inp_features = ggml_new_tensor_2d(
            G.ctx, GGML_TYPE_F32, fc_in, n_cols);
        ggml_set_input(G.inp_features);
        G.positions = ggml_new_tensor_1d(
            G.ctx, GGML_TYPE_I32, n_cols);
        ggml_set_input(G.positions);

        ggml_tensor * feature_norm =
            ggml_rms_norm(G.ctx, G.inp_features, w.rms_eps);
        ggml_tensor * main_x = build_rms_norm(
            G.ctx, ggml_mul_mat(G.ctx, d.main_proj, feature_norm),
            d.main_norm, w.rms_eps);
        ggml_tensor * stacked = nullptr;
        for (int il = 0; il < w.n_layer; ++il) {
            const DeepSeek4Layer & L = w.layers[(size_t) il];
            ggml_tensor * kv = build_rms_norm(
                G.ctx, ggml_mul_mat(G.ctx, L.attn_kv, main_x),
                L.attn_kv_a_norm, w.rms_eps);
            kv = build_tail_rope_2d(
                G.ctx, kv, G.positions, w.n_rot, head_dim, n_cols,
                w.rope_freq_base, 1.0f, 0.0f, 1.0f,
                w.rope_yarn_beta_fast, w.rope_yarn_beta_slow,
                (int) w.rope_orig_ctx);
            kv = ggml_reshape_3d(G.ctx, kv, head_dim, n_cols, 1);
            stacked = stacked ? ggml_concat(G.ctx, stacked, kv, 2) : kv;
        }
        G.out = ggml_cont(G.ctx, stacked);
        ggml_set_output(G.out);
        ggml_build_forward_expand(G.gf, G.out);
        G.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!G.alloc || !ggml_gallocr_alloc_graph(G.alloc, G.gf)) {
            G.release();
            return false;
        }
        G.n_cols = n_cols;
    }

    // The inputs go through pinned slices; without the pinned block the stage
    // falls back to blocking copies.
    const size_t in_bytes = sizeof(float) * (size_t) fc_in * n_cols;
    P.stage.reserve(backend, in_bytes + sizeof(int32_t) * (size_t) n_cols + 4096);
    P.stage.reset();
    std::vector<int32_t> pos;
    const int32_t * pos_ptr = positions_override;
    if (!pos_ptr) {
        pos.resize((size_t) n_cols);
        for (int i = 0; i < n_cols; ++i) pos[(size_t) i] = first_pos + i;
        pos_ptr = pos.data();
    }
    P.stage.set(backend, G.inp_features, features, 0, in_bytes);
    P.stage.set(backend, G.positions, pos_ptr, 0, sizeof(int32_t) * (size_t) n_cols);
    if (ggml_backend_graph_compute_async(backend, G.gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_synchronize(backend);
        return false;
    }
    *dev_out = G.out;
    return true;
}

static bool dspark_update_context_kv_cache(
        ggml_backend_t backend,
        const DSparkDrafter & d,
        const float * ctx_features,
        int ctx_len,
        int committed,
        const std::vector<float> ** out_host_kv,
        ggml_tensor ** out_dev_kv) {
    const DeepSeek4Weights & w = d.core;
    const int n_swa = w.n_swa;
    const int head_dim = w.head_dim;
    const int fc_in = d.n_target_layers * w.n_embd;
    DsparkContextKvProjector & P = g_dspark_ctx_kv;
    if (ctx_len > 0) {
        if (!ctx_features || ctx_len > n_swa) return false;
        // Two device windows, valid rows end-aligned. Zeroed when (re)made;
        // the valid span only grows until it fills, so the rows ahead of it
        // stay zero in both buffers.
        if (!P.win_buf || P.backend != backend || P.drafter != (const void *) &d) {
            if (P.win_buf) ggml_backend_buffer_free(P.win_buf);
            if (P.win_ctx) ggml_free(P.win_ctx);
            P.win_buf = nullptr; P.win_ctx = nullptr; P.win[0] = P.win[1] = nullptr;
            ggml_init_params ip{};
            ip.mem_size = ggml_tensor_overhead() * 4;
            ip.mem_buffer = nullptr;
            ip.no_alloc = true;
            P.win_ctx = ggml_init(ip);
            if (!P.win_ctx) return false;
            for (int b = 0; b < 2; ++b) {
                P.win[b] = ggml_new_tensor_3d(P.win_ctx, GGML_TYPE_F32, head_dim, n_swa, w.n_layer);
            }
            P.win_buf = ggml_backend_alloc_ctx_tensors(P.win_ctx, backend);
            if (!P.win_buf) return false;
            P.end_pos = -1;   // force the full projection below
        }
        int n_new = committed - P.end_pos;
        const bool rebuild =
            P.drafter != (const void *) &d || P.backend != backend ||
            P.end_pos < 0 || n_new <= 0 || n_new > ctx_len ||
            std::min(n_swa, P.valid + n_new) != ctx_len;
        if (rebuild) {
            ggml_backend_buffer_clear(P.win_buf, 0);
            P.win_cur = 0;
            P.valid = 0;
            n_new = ctx_len;
        }
        const int first_new_pos = committed - n_new;
        const float * new_features = ctx_features + (size_t) (ctx_len - n_new) * fc_in;
        ggml_tensor * projected = nullptr;
        if (!dspark_project_context_columns(backend, d, new_features, n_new, first_new_pos,
                                            &projected) || !projected) {
            return false;
        }
        const int keep = std::max(0, std::min(P.valid, n_swa - n_new));
        const int valid_next = keep + n_new;
        const size_t row = sizeof(float) * (size_t) head_dim;
        const uint8_t * src = (const uint8_t *) P.win[P.win_cur]->data;
        uint8_t * dst = (uint8_t *) P.win[1 - P.win_cur]->data;
        const uint8_t * fresh = (const uint8_t *) projected->data;
        std::vector<ggml_cuda_copy_desc> copies;
        copies.reserve((size_t) w.n_layer * 2);
        for (int il = 0; il < w.n_layer; ++il) {
            const size_t layer = (size_t) il * (size_t) n_swa * row;
            if (keep > 0) {
                copies.push_back({src + layer + (size_t) (n_swa - keep) * row,
                                  dst + layer + (size_t) (n_swa - valid_next) * row,
                                  (size_t) keep * row});
            }
            copies.push_back({fresh + (size_t) il * (size_t) n_new * row,
                              dst + layer + (size_t) (n_swa - n_new) * row,
                              (size_t) n_new * row});
        }
        ggml_backend_cuda_copy_batch_async(backend, copies.data(), (int) copies.size());
        P.win_cur = 1 - P.win_cur;
        P.valid = valid_next;
        P.end_pos = committed;
        P.drafter = (const void *) &d;
        if (P.valid != ctx_len) return false;
        *out_dev_kv = P.win[P.win_cur];
        *out_host_kv = nullptr;
        return true;
    }
    // No committed context yet: an all-zero window, which the mask hides.
    P.end_pos = committed;
    P.valid = 0;
    P.host_kv.assign((size_t) w.n_layer * n_swa * head_dim, 0.0f);
    *out_host_kv = &P.host_kv;
    return true;
}

struct DsparkDraftCache {
    int ctx_len = -1;       // allocated graph context width
    int valid_ctx_len = -1; // valid columns in the last uploaded context
    int block   = -1;
    const void * drafter = nullptr;
    ggml_backend_t backend = nullptr;
    bool fixed_context = false;
    bool context_kv_cache = false;
    std::vector<uint8_t> arena;
    ggml_context * ctx = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * inp_noise = nullptr;
    ggml_tensor * inp_ctx = nullptr;
    ggml_tensor * inp_ctx_kv = nullptr;
    ggml_tensor * pos_block = nullptr;
    ggml_tensor * neg_block = nullptr;
    ggml_tensor * pos_ctx = nullptr;
    ggml_tensor * attn_mask = nullptr;
    ggml_tensor * out = nullptr;
    ggml_tensor * confidence_out = nullptr;
    ggml_tensor * expert_lut = nullptr;     // cluster split: global -> local expert, -1 elsewhere
    ggml_tensor * expert_valid = nullptr;   // cluster split: 1 for this rank's experts
    std::vector<int32_t> host_expert_lut;
    std::vector<float> host_expert_valid;
    std::vector<float> padded_ctx;
    std::vector<float> host_attn_mask;
    PinnedStage stage;   // one forward's inputs and readbacks
    std::vector<std::pair<std::string, ggml_tensor *>> dbg_taps;
    // HC scales are immutable weights: read from the backend once.
    std::vector<std::array<float, 3>> s_attn, s_ffn;
    float s_out = 0.0f;
};

thread_local DsparkDraftCache g_dspark_draft_cache;

void reset_dspark_batched_caches();

}  // namespace

void reset_deepseek4_dspark_runtime_cache() {
    DsparkDraftCache & cache = g_dspark_draft_cache;
    if (cache.alloc) {
        ggml_gallocr_free(cache.alloc);
        cache.alloc = nullptr;
    }
    if (cache.ctx) {
        ggml_free(cache.ctx);
        cache.ctx = nullptr;
    }
    cache = DsparkDraftCache{};

    g_dspark_ctx_kv.release();
    reset_dspark_batched_caches();
}

static bool deepseek4_dspark_draft_forward_impl(
                                    ggml_backend_t backend,
                                    const DSparkDrafter & d,
                                    const float * noise_embed,
                                    const float * ctx_features,
                                    int ctx_len,
                                    int committed,
                                    std::vector<float> * out_hidden,
                                    std::vector<float> * confidence_hidden,
                                    bool upload_context) {
    const DeepSeek4Weights & w = d.core;
    const int n_embd  = w.n_embd;
    const int n_hc    = w.n_hc;
    const int block   = d.block_size;
    const int fc_in   = d.n_target_layers * n_embd;
    const int mix_dim = 2 * n_hc + n_hc * n_hc;
    const float hc_eps = w.hc_eps;
    if (ctx_len < 0) ctx_len = 0;
    const int valid_ctx_len = ctx_len;
    const bool context_kv_cache =
        ds4_env_flag("LUCE_DS4_DRAFT_CONTEXT_KV_CACHE");
    const bool fixed_context = context_kv_cache ||
        ds4_env_flag("LUCE_DS4_DRAFT_FIXED_CONTEXT");
    const int graph_ctx_len = fixed_context
        ? std::max(valid_ctx_len, w.n_swa)
        : valid_ctx_len;

    const std::vector<float> * cached_host_kv = nullptr;
    ggml_tensor * cached_dev_kv = nullptr;
    if (context_kv_cache && upload_context &&
        !dspark_update_context_kv_cache(
            backend, d, ctx_features, valid_ctx_len, committed,
            &cached_host_kv, &cached_dev_kv)) {
        return false;
    }

    DsparkDraftCache & C = g_dspark_draft_cache;
    const bool DS4_DBG = std::getenv("LUCE_DS4_DSPARK_DEBUG") != nullptr;
    // LUCE_CLUSTER_DRAFT_SPLIT: half the heads and this rank's experts, the
    // partial sums all-reduced after the attention and after the FFN.
    Ds4ClusterRuntime * split_rt = d.split_size > 1 ? (Ds4ClusterRuntime *) d.cluster_rt : nullptr;
    const bool dspark_split = split_rt && split_rt->size() == d.split_size && d.expert_local > 0;

    // Context reuse is deliberately strict: never submit a graph with an
    // uninitialized or differently-shaped context tensor.  The normal warm
    // forward must have populated this exact cache first.
    if (!upload_context &&
        (!C.ctx || C.ctx_len != graph_ctx_len ||
         C.valid_ctx_len != valid_ctx_len || C.block != block ||
         C.fixed_context != fixed_context ||
         C.context_kv_cache != context_kv_cache ||
         C.drafter != (const void *) &d || C.backend != backend)) {
        return false;
    }

    if (C.drafter != (const void *) &d || C.backend != backend) {
        // HC scales (host) per layer + output — immutable, read once per drafter.
        C.s_attn.assign((size_t) w.n_layer, {0.0f, 0.0f, 0.0f});
        C.s_ffn.assign((size_t) w.n_layer, {0.0f, 0.0f, 0.0f});
        for (int il = 0; il < w.n_layer; il++) {
            ds4_read_f32(w.layers[il].hc_attn_scale, C.s_attn[il].data(), 3);
            ds4_read_f32(w.layers[il].hc_ffn_scale,  C.s_ffn[il].data(), 3);
        }
        float so[1] = {0.0f};
        ds4_read_f32(w.output_hc_scale, so, 1);
        C.s_out = so[0];
    }

    if (!C.ctx || C.ctx_len != graph_ctx_len || C.block != block ||
        C.fixed_context != fixed_context ||
        C.context_kv_cache != context_kv_cache ||
        C.drafter != (const void *) &d || C.backend != backend) {
        // ── (Re)build the graph ─────────────────────────────────────────
        if (C.backend != backend && C.alloc) {
            ggml_gallocr_free(C.alloc);
            C.alloc = nullptr;
        }
        if (C.ctx) { ggml_free(C.ctx); C.ctx = nullptr; }
        C.gf = nullptr;
        C.dbg_taps.clear();
        if (C.arena.empty()) C.arena.resize(256u * 1024 * 1024);
        ggml_init_params ip{};
        ip.mem_size = C.arena.size();
        ip.mem_buffer = C.arena.data();
        ip.no_alloc = true;
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) return false;
        C.ctx = ctx;
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 32768, false);
        C.gf = gf;
        auto dbg_tap = [&](const std::string & nm, ggml_tensor * t) {
            if (!DS4_DBG || !t) return;
            ggml_set_output(t);
            ggml_build_forward_expand(gf, t);
            C.dbg_taps.push_back({nm, t});
        };

        // Inputs.
        C.inp_noise = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, block);
        ggml_set_input(C.inp_noise);
        C.inp_ctx = nullptr;
        C.inp_ctx_kv = nullptr;
        if (context_kv_cache) {
            C.inp_ctx_kv = ggml_new_tensor_3d(
                ctx, GGML_TYPE_F32, w.head_dim,
                graph_ctx_len > 0 ? graph_ctx_len : 1, w.n_layer);
            ggml_set_input(C.inp_ctx_kv);
        } else {
            C.inp_ctx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fc_in,
                                           graph_ctx_len > 0 ? graph_ctx_len : 1);
            ggml_set_input(C.inp_ctx);
        }
        C.pos_block = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, block);
        ggml_set_input(C.pos_block);
        C.neg_block = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, block);
        ggml_set_input(C.neg_block);
        C.pos_ctx = nullptr;
        if (!context_kv_cache) {
            C.pos_ctx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,
                                           graph_ctx_len > 0 ? graph_ctx_len : 1);
            ggml_set_input(C.pos_ctx);
        }
        C.attn_mask = ggml_new_tensor_1d(
            ctx, GGML_TYPE_F32, graph_ctx_len + block);
        ggml_set_input(C.attn_mask);
        C.expert_lut = nullptr;
        C.expert_valid = nullptr;
        if (dspark_split) {
            C.expert_lut = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 1, w.n_expert, block);
            ggml_set_input(C.expert_lut);
            ggml_set_output(C.expert_lut);
            C.expert_valid = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, w.n_expert, block);
            ggml_set_input(C.expert_valid);
            ggml_set_output(C.expert_valid);
        }

        // main_x = main_norm(main_proj(ctx_features)).  Shared across layers.
        ggml_tensor * main_x = nullptr;
        if (graph_ctx_len > 0 && !context_kv_cache) {
            // Captured target features have large magnitude (rms ~1e3 — HC streams
            // accumulate over 40+ layers). main_proj is rocmfp4-quantized and its
            // activation quantization overflows on inputs that big -> NaN. Since
            // main_norm (RMSNorm) normalizes main_proj's output and RMSNorm is
            // scale-invariant, pre-normalizing the features to unit RMS gives a
            // mathematically identical main_x while keeping the rocmfp4 activation
            // in a safe range: main_norm(main_proj(f/rms(f))) == main_norm(main_proj(f)).
            ggml_tensor * fc_in_normed = ggml_rms_norm(ctx, C.inp_ctx, w.rms_eps);
            ggml_tensor * fc_out = ggml_mul_mat(ctx, d.main_proj, fc_in_normed);   // [n_embd, ctx_len]
            dbg_tap("fc_out", fc_out);
            main_x = build_rms_norm(ctx, fc_out, d.main_norm, w.rms_eps);
            dbg_tap("main_x", main_x);
        }

        // HC state: [n_embd*n_hc, block], init = block embeds replicated over
        // streams. The HC kernels take a token axis, so every sub-block
        // boundary is one batched launch per op over all block positions
        // (the per-position arithmetic is unchanged: rows normalize, mix and
        // post independently), instead of per-position ops joined by concats.
        ggml_tensor * noise3 = ggml_reshape_3d(ctx, C.inp_noise, n_embd, 1, block);
        ggml_tensor * hc_cur = ggml_reshape_2d(
            ctx, ggml_repeat_4d(ctx, noise3, n_embd, n_hc, block, 1),
            (int64_t) n_embd * n_hc, block);

        // Staggered pre-mix (V4.1, see ds4_hc_collapse): each sub-block's
        // input collapses the HC copies with the previous sub-block's pre
        // coefficients; the first attention takes copy 0 (identity mix) and
        // the head the last FFN's. prev_pre is null before layer 0.
        const bool staggered = w.hc_staggered_pre;
        ggml_tensor * prev_pre = nullptr;   // [n_hc, block]
        ggml_tensor * flash_mask = nullptr;  // shared by the layers' flash attention
        // HC pre of one sub-block: returns its input [n_embd, block] and the
        // split [mix_dim, block] that its HC post consumes.
        auto hc_pre_block = [&](ggml_tensor * fn, ggml_tensor * base_w,
                                const std::array<float, 3> & s,
                                ggml_tensor ** split_out) -> ggml_tensor * {
            ggml_tensor * normed = ggml_rms_norm(ctx, hc_cur, hc_eps);
            ggml_tensor * mix = ggml_mul_mat(ctx, fn, normed);        // [mix_dim, block]
            ggml_tensor * base = ggml_reshape_1d(ctx, base_w, mix_dim);
            ggml_tensor * pre = ggml_ds4_hc_pre(ctx, mix, base, hc_cur, n_hc,
                                                w.n_hc_sinkhorn_iter, s[0], s[1], s[2]);
            const size_t row = block > 1 ? pre->nb[1] : ggml_nbytes(pre);
            *split_out = ggml_view_2d(ctx, pre, mix_dim, block, row,
                                      (size_t) n_embd * sizeof(float));
            if (staggered) {
                ggml_tensor * in = ds4_build_hc_collapse(ctx, hc_cur, prev_pre, n_embd, n_hc);
                prev_pre = ds4_hc_split_pre(ctx, *split_out, n_hc);
                return in;
            }
            return ggml_cont(ctx, ggml_view_2d(ctx, pre, n_embd, block, row, 0));
        };
        auto hc_post_block = [&](ggml_tensor * block_out, ggml_tensor * split) {
            ggml_tensor * hp = ggml_ds4_hc_post(ctx, hc_cur, block_out, split, n_hc);
            return ggml_reshape_2d(ctx, hp, (int64_t) n_embd * n_hc, block);
        };

        for (int il = 0; il < w.n_layer; il++) {
            const DeepSeek4Layer & L = w.layers[il];

            // ── HC pre (attention) ──────────────────────────────────────
            ggml_tensor * split_attn = nullptr;
            ggml_tensor * attn_in = hc_pre_block(L.hc_attn_fn, L.hc_attn_base, C.s_attn[il], &split_attn);
            ggml_tensor * attn_normed = build_rms_norm(ctx, attn_in, L.attn_norm, w.rms_eps);
            ggml_tensor * layer_ctx_kv = nullptr;
            if (context_kv_cache && graph_ctx_len > 0) {
                layer_ctx_kv = ggml_view_2d(
                    ctx, C.inp_ctx_kv, w.head_dim, graph_ctx_len,
                    C.inp_ctx_kv->nb[1],
                    (size_t) il * C.inp_ctx_kv->nb[2]);
            }
            const int split_heads = dspark_split ? w.n_head / d.split_size : 0;
            ggml_tensor * attn_out = build_dspark_attention(
                                                            ctx, attn_normed, main_x,
                                                            layer_ctx_kv, w, L,
                                                            graph_ctx_len, C.pos_block,
                                                            C.neg_block, C.pos_ctx,
                                                            C.attn_mask, d.flash_attention,
                                                            &flash_mask,
                                                            d.split_rank * split_heads, split_heads);
            if (dspark_split) {
                attn_out = ds4_cluster_allreduce_node(ctx, attn_out, *split_rt, /*inplace=*/true);
                if (!attn_out) { ggml_free(C.ctx); C.ctx = nullptr; C.gf = nullptr; return false; }
            }
            dbg_tap(std::string("attn_L") + std::to_string(il), attn_out);
            // ── HC post (attention) ─────────────────────────────────────
            hc_cur = hc_post_block(attn_out, split_attn);

            // ── HC pre (FFN) ────────────────────────────────────────────
            ggml_tensor * split_ffn = nullptr;
            ggml_tensor * ffn_in = hc_pre_block(L.hc_ffn_fn, L.hc_ffn_base, C.s_ffn[il], &split_ffn);
            ggml_tensor * ffn_normed = build_rms_norm(ctx, ffn_in, L.ffn_norm, w.rms_eps);
            ggml_tensor * ffn_out = nullptr;
            if (dspark_split) {
                const int shexp_ff = L.ffn_gate_shexp ? (int) L.ffn_gate_shexp->ne[1] : 0;
                const int shexp_count = shexp_ff / d.split_size;
                ffn_out = build_dspark_moe_split(ctx, ffn_normed, w, L, block, C.expert_lut,
                                                 C.expert_valid, d.split_rank * shexp_count,
                                                 shexp_count);
                if (ffn_out) {
                    ffn_out = ds4_cluster_allreduce_node(ctx, ffn_out, *split_rt, /*inplace=*/true);
                }
            } else {
                ffn_out = build_moe_ffn(ctx, ffn_normed, w, L, il, block);
            }
            if (!ffn_out) { ggml_free(C.ctx); C.ctx = nullptr; C.gf = nullptr; return false; }
            dbg_tap(std::string("ffn_L") + std::to_string(il), ffn_out);
            // ── HC post (FFN) ───────────────────────────────────────────
            hc_cur = hc_post_block(ggml_is_contiguous(ffn_out) ? ffn_out : ggml_cont(ctx, ffn_out),
                                   split_ffn);
            dbg_tap(std::string("hcL") + std::to_string(il), hc_cur);
        }

        // ── Tail: hc_head collapse -> out_norm ──────────────────────────
        // The tied lm_head consumes the normalized state. The confidence head
        // was trained on the HC-collapsed state before this output RMSNorm, so
        // keep both instead of reusing the normalized state for confidence.
        ggml_tensor * final_2d = nullptr;
        if (staggered) {
            final_2d = ds4_build_hc_collapse(ctx, hc_cur, prev_pre, n_embd, n_hc);
        } else {
            ggml_tensor * onorm = ggml_rms_norm(ctx, hc_cur, hc_eps);
            ggml_tensor * omix = ggml_mul_mat(ctx, w.output_hc_fn, onorm);   // [n_hc, block]
            ggml_tensor * obase = ggml_reshape_1d(ctx, w.output_hc_base, n_hc);
            ggml_tensor * final_embd = ggml_ds4_hc_out(ctx, omix, obase, hc_cur, n_hc, C.s_out);
            final_2d = ggml_reshape_2d(ctx, final_embd, n_embd, block);
        }
        ggml_tensor * out = build_rms_norm(ctx, final_2d, w.out_norm, w.rms_eps);
        ggml_tensor * confidence_out = final_2d;
        ggml_set_output(out);
        ggml_set_output(confidence_out);
        ggml_build_forward_expand(gf, out);
        ggml_build_forward_expand(gf, confidence_out);
        C.out = out;
        C.confidence_out = confidence_out;

        if (!C.alloc) C.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!C.alloc || !ggml_gallocr_alloc_graph(C.alloc, gf)) {
            ggml_free(C.ctx); C.ctx = nullptr; C.gf = nullptr;
            return false;
        }
        if (ds4_env_flag("LUCE_DS4_DRAFT_GRAPH_STATS")) {
            std::fprintf(stderr,
                "[ds4-draft-graph] ctx=%d valid=%d nodes=%d scratch=%.2f MiB\n",
                graph_ctx_len, valid_ctx_len, ggml_graph_n_nodes(gf),
                (double) ggml_gallocr_get_buffer_size(C.alloc, 0) /
                    (1024.0 * 1024.0));
        }
        C.ctx_len = graph_ctx_len;
        C.valid_ctx_len = -1;
        C.block   = block;
        C.fixed_context = fixed_context;
        C.context_kv_cache = context_kv_cache;
        C.drafter = (const void *) &d;
        C.backend = backend;
    }

    // ── Set inputs + compute (cached graph) ─────────────────────────────
    // Every upload and readback of the forward goes through pinned slices,
    // so it costs one wait instead of a round trip per tensor.
    const bool pinned_io = C.stage.reserve(backend,
            (C.inp_noise ? ggml_nbytes(C.inp_noise) : 0) +
            (C.inp_ctx ? ggml_nbytes(C.inp_ctx) : 0) +
            (C.inp_ctx_kv ? ggml_nbytes(C.inp_ctx_kv) : 0) +
            (C.pos_ctx ? ggml_nbytes(C.pos_ctx) : 0) +
            (C.attn_mask ? ggml_nbytes(C.attn_mask) : 0) +
            (C.expert_lut ? ggml_nbytes(C.expert_lut) + ggml_nbytes(C.expert_valid) : 0) +
            2 * (C.out ? ggml_nbytes(C.out) : 0) + 8192);
    C.stage.reset();
    // Without the pinned block the stage falls back to blocking copies.
    const auto set_in = [&](ggml_tensor * t, const void * data, size_t bytes) {
        C.stage.set(backend, t, data, 0, bytes);
    };
    set_in(C.inp_noise, noise_embed, sizeof(float) * (size_t) n_embd * block);
    if (upload_context) {
        if (graph_ctx_len > 0) {
            if (context_kv_cache && cached_dev_kv) {
                // The device window is already in the input's layout
                // (graph_ctx_len == n_swa, valid rows end-aligned).
                if (graph_ctx_len != w.n_swa ||
                    ggml_nbytes(cached_dev_kv) != ggml_nbytes(C.inp_ctx_kv)) return false;
                const ggml_cuda_copy_desc to_input{cached_dev_kv->data, C.inp_ctx_kv->data,
                                                   ggml_nbytes(cached_dev_kv)};
                ggml_backend_cuda_copy_batch_async(backend, &to_input, 1);
            } else if (context_kv_cache) {
                if (!cached_host_kv) return false;
                const int head_dim = w.head_dim;
                const int source_stride = w.n_swa * head_dim;
                const float * upload = cached_host_kv->data();
                if (valid_ctx_len < graph_ctx_len || graph_ctx_len != w.n_swa) {
                    C.padded_ctx.assign(
                        (size_t) w.n_layer * graph_ctx_len * head_dim, 0.0f);
                    for (int il = 0; il < w.n_layer; ++il) {
                        std::memcpy(
                            C.padded_ctx.data() +
                                ((size_t) il * graph_ctx_len +
                                 (graph_ctx_len - valid_ctx_len)) * head_dim,
                            cached_host_kv->data() +
                                (size_t) il * source_stride,
                            sizeof(float) * (size_t) valid_ctx_len * head_dim);
                    }
                    upload = C.padded_ctx.data();
                }
                set_in(C.inp_ctx_kv, upload, sizeof(float) * (size_t) w.n_layer *
                        graph_ctx_len * head_dim);
            } else {
                const float * upload = ctx_features;
                if (valid_ctx_len < graph_ctx_len) {
                    C.padded_ctx.assign((size_t) fc_in * graph_ctx_len, 0.0f);
                    if (valid_ctx_len > 0 && ctx_features) {
                        std::memcpy(
                            C.padded_ctx.data() +
                                (size_t)(graph_ctx_len - valid_ctx_len) * fc_in,
                            ctx_features,
                            sizeof(float) * (size_t) fc_in * valid_ctx_len);
                    }
                    upload = C.padded_ctx.data();
                }
                if (!upload) return false;
                set_in(C.inp_ctx, upload, sizeof(float) * (size_t) fc_in * graph_ctx_len);
                std::vector<int32_t> pc(graph_ctx_len);
                for (int i = 0; i < graph_ctx_len; i++) {
                    pc[i] = committed - graph_ctx_len + i;
                }
                set_in(C.pos_ctx, pc.data(), sizeof(int32_t) * graph_ctx_len);
            }
        }
        C.host_attn_mask.assign((size_t) graph_ctx_len + block, 0.0f);
        const int n_pad = graph_ctx_len - valid_ctx_len;
        for (int i = 0; i < n_pad; ++i) {
            C.host_attn_mask[(size_t)i] =
                -std::numeric_limits<float>::infinity();
        }
        set_in(C.attn_mask, C.host_attn_mask.data(), sizeof(float) * C.host_attn_mask.size());
        C.valid_ctx_len = valid_ctx_len;
    }
    std::vector<int32_t> pb(block), nb(block);
    for (int i = 0; i < block; i++) { pb[i] = committed + i; nb[i] = -(committed + i); }
    set_in(C.pos_block, pb.data(), sizeof(int32_t) * block);
    set_in(C.neg_block, nb.data(), sizeof(int32_t) * block);
    if (C.expert_lut && C.expert_valid) {
        const int n_expert = w.n_expert;
        if (C.host_expert_lut.size() != (size_t) n_expert * block) {
            C.host_expert_lut.resize((size_t) n_expert * block);
            C.host_expert_valid.resize((size_t) n_expert * block);
            for (int t = 0; t < block; ++t) {
                for (int e = 0; e < n_expert; ++e) {
                    const bool local = e >= d.expert_first && e < d.expert_first + d.expert_local;
                    C.host_expert_lut[(size_t) t * n_expert + e] = local ? e - d.expert_first : -1;
                    C.host_expert_valid[(size_t) t * n_expert + e] = local ? 1.0f : 0.0f;
                }
            }
        }
        set_in(C.expert_lut, C.host_expert_lut.data(), sizeof(int32_t) * C.host_expert_lut.size());
        set_in(C.expert_valid, C.host_expert_valid.data(), sizeof(float) * C.host_expert_valid.size());
    }

    // This cache owns a single immutable graph: topology, tensor addresses,
    // and shapes remain fixed until the cache is explicitly rebuilt above.
    // ggml's conservative property scan sees backend-populated tensor metadata
    // change and repeatedly drops otherwise valid HIP-graph replay.  Once the
    // backend has captured the warm graph, bypass that scan for this call only.
    // The backend still performs its normal warmup/capture before the bypass
    // can take effect.  Keep this opt-in until exact output and replay stats
    // have both been qualified on the deployment GPUs.
    const bool force_graph_replay =
        ds4_env_flag("LUCE_DS4_DRAFT_FORCE_GRAPH_REPLAY");
    ScopedCudaGraphOverrides graph_replay_scope(
        /*disable_graphs=*/false,
        /*mmvq_max_ncols=*/0,
        /*skip_property_check=*/force_graph_replay);
    const ggml_status st = ggml_backend_graph_compute_async(backend, C.gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_backend_synchronize(backend);
        // Invalidate: a failed compute leaves no reusable state guarantees.
        ggml_free(C.ctx); C.ctx = nullptr; C.gf = nullptr; C.ctx_len = -1;
        return false;
    }
    if (!out_hidden) {
        // The async probe path keeps the pinned inputs until it waits.
        if (pinned_io) ggml_backend_synchronize(backend);
        return true;
    }

    const size_t hidden_bytes = sizeof(float) * (size_t) n_embd * block;
    out_hidden->resize((size_t) n_embd * block);
    if (confidence_hidden) confidence_hidden->resize((size_t) n_embd * block);
    const void * hidden_src = C.stage.get(backend, C.out, 0, hidden_bytes);
    const void * conf_src = confidence_hidden
        ? C.stage.get(backend, C.confidence_out, 0, hidden_bytes) : nullptr;
    ggml_backend_synchronize(backend);
    if (hidden_src) std::memcpy(out_hidden->data(), hidden_src, hidden_bytes);
    else ggml_backend_tensor_get(C.out, out_hidden->data(), 0, hidden_bytes);
    if (confidence_hidden) {
        if (conf_src) std::memcpy(confidence_hidden->data(), conf_src, hidden_bytes);
        else ggml_backend_tensor_get(C.confidence_out, confidence_hidden->data(), 0, hidden_bytes);
    }

    if (DS4_DBG) {
        for (auto & tp : C.dbg_taps) {
            const size_t ne = ggml_nelements(tp.second);
            std::vector<float> buf(ne);
            ggml_backend_tensor_get(tp.second, buf.data(), 0, sizeof(float) * ne);
            double ss = 0.0; size_t nnan = 0; float mn = 1e30f, mx = -1e30f;
            for (float v : buf) {
                if (!std::isfinite(v)) { nnan++; }
                else { ss += (double) v * v; if (v < mn) mn = v; if (v > mx) mx = v; }
            }
            std::fprintf(stderr, "[ds4-dspark-dbg] %-10s ne=%zu nnan=%zu rms=%.4f min=%.3f max=%.3f\n",
                         tp.first.c_str(), ne, nnan, std::sqrt(ss / (double) ne), mn, mx);
        }
    }

    return true;
}

bool deepseek4_dspark_draft_forward(ggml_backend_t backend,
                                    const DSparkDrafter & d,
                                    const float * noise_embed,
                                    const float * ctx_features,
                                    int ctx_len,
                                    int committed,
                                    std::vector<float> & out_hidden,
                                    std::vector<float> * confidence_hidden) {
    return deepseek4_dspark_draft_forward_impl(
        backend, d, noise_embed, ctx_features, ctx_len, committed,
        &out_hidden, confidence_hidden, true);
}

bool deepseek4_dspark_draft_forward_async(ggml_backend_t backend,
                                          const DSparkDrafter & d,
                                          const float * noise_embed,
                                          const float * ctx_features,
                                          int ctx_len,
                                          int committed) {
    return deepseek4_dspark_draft_forward_impl(
        backend, d, noise_embed, ctx_features, ctx_len, committed,
        nullptr, nullptr, true);
}

bool deepseek4_dspark_draft_forward_async_reuse_context(
                                          ggml_backend_t backend,
                                          const DSparkDrafter & d,
                                          const float * noise_embed,
                                          int ctx_len,
                                          int committed) {
    return deepseek4_dspark_draft_forward_impl(
        backend, d, noise_embed, nullptr, ctx_len, committed,
        nullptr, nullptr, false);
}

bool deepseek4_dspark_draft_read_async_output(
                                          ggml_backend_t backend,
                                          std::vector<float> & out_hidden,
                                          std::vector<float> * confidence_hidden) {
    DsparkDraftCache & C = g_dspark_draft_cache;
    if (!backend || backend != C.backend || !C.ctx || !C.out ||
        (confidence_hidden && !C.confidence_out) ||
        C.block <= 0 || !C.drafter) {
        return false;
    }
    const DSparkDrafter * d =
        static_cast<const DSparkDrafter *>(C.drafter);
    const size_t count = (size_t) d->core.n_embd * (size_t) C.block;
    out_hidden.resize(count);
    ggml_backend_tensor_get(
        C.out, out_hidden.data(), 0, sizeof(float) * count);
    if (confidence_hidden) {
        confidence_hidden->resize(count);
        ggml_backend_tensor_get(
            C.confidence_out, confidence_hidden->data(), 0,
            sizeof(float) * count);
    }
    return true;
}

void deepseek4_dspark_draft_wait(ggml_backend_t backend) {
    ggml_backend_synchronize(backend);
}

namespace {

// Per-slot persistent device context-KV windows for batched paged DSpark
// drafting. Each paged slot owns a small double-buffered [head_dim, n_swa, n_layer]
// F32 window (~1.5 MiB/slot) updated incrementally via ONE batched call to
// dspark_project_context_columns across all active slots.
struct DsparkBatchedSlotKv {
    ggml_context * win_ctx = nullptr;
    ggml_backend_buffer_t win_buf = nullptr;
    ggml_tensor * win[2] = {nullptr, nullptr};
    int win_cur = 0;
    int end_pos = -1;
    int valid = 0;

    void release() {
        if (win_buf) ggml_backend_buffer_free(win_buf);
        if (win_ctx) ggml_free(win_ctx);
        *this = DsparkBatchedSlotKv{};
    }
};

struct DsparkBatchedContextKvState {
    const void * drafter = nullptr;
    ggml_backend_t backend = nullptr;
    std::array<DsparkBatchedSlotKv, DEEPSEEK4_MAX_PAGED_SEQUENCES> slots;
    std::vector<float> new_feat_buf;
    std::vector<int32_t> new_pos_buf;

    void release() {
        for (auto & s : slots) s.release();
        drafter = nullptr;
        backend = nullptr;
    }
};

struct DsparkBatchedDraftEntry {
    int n_slots = -1;
    int ctx_len = -1;
    int block = -1;
    const void * drafter = nullptr;
    ggml_backend_t backend = nullptr;
    uint64_t last_use = 0;
    std::vector<uint8_t> arena;
    ggml_context * ctx = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * inp_noise = nullptr;    // F32 [n_embd, block * n_slots]
    ggml_tensor * inp_ctx_kv = nullptr;   // F32 [head_dim, ctx_len, n_slots, n_layer]
    ggml_tensor * pos_block = nullptr;    // I32 [block * n_slots]
    ggml_tensor * neg_block = nullptr;    // I32 [block * n_slots]
    ggml_tensor * attn_mask = nullptr;    // F32 [ctx_len + block, n_slots]
    ggml_tensor * out = nullptr;          // F32 [n_embd, block * n_slots]
    ggml_tensor * confidence_out = nullptr;
    PinnedStage stage;
    std::vector<std::array<float, 3>> s_attn, s_ffn;
    float s_out = 0.0f;

    void release_graph() {
        if (ctx) ggml_free(ctx);
        ctx = nullptr;
        gf = nullptr;
        inp_noise = inp_ctx_kv = pos_block = neg_block = attn_mask = nullptr;
        out = confidence_out = nullptr;
        n_slots = ctx_len = block = -1;
    }

    void release_all() {
        release_graph();
        if (alloc) ggml_gallocr_free(alloc);
        alloc = nullptr;
        drafter = nullptr;
        backend = nullptr;
    }
};

static constexpr size_t kDsparkBatchedDraftCaches = 8;
thread_local DsparkBatchedContextKvState g_dspark_batched_ctx_kv;
thread_local std::array<DsparkBatchedDraftEntry, kDsparkBatchedDraftCaches> g_dspark_batched_draft_cache;
thread_local uint64_t g_dspark_batched_draft_clock = 0;

void reset_dspark_batched_caches() {
    g_dspark_batched_ctx_kv.release();
    for (auto & e : g_dspark_batched_draft_cache) e.release_all();
    g_dspark_batched_draft_clock = 0;
}

// Batched DSpark attention across n_slots concurrent slots:
// Q/KV/O dense projections run ONCE across all `B = block * n_slots` tokens;
// per-slot SWA bidirectional flash attention runs over each slot's
// `[ctx_len + block]` rows (just n_slots small 5x133 flash ops per layer).
static ggml_tensor * build_dspark_attention_batched(
        ggml_context * ctx,
        ggml_tensor * cur,            // [n_embd, block * n_slots]
        ggml_tensor * layer_ctx_kv,   // [head_dim, ctx_len, n_slots]
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int n_slots,
        int block,
        int ctx_len,
        ggml_tensor * pos_block,      // I32 [block * n_slots]
        ggml_tensor * neg_block,      // I32 [block * n_slots]
        ggml_tensor * attn_mask,      // F32 [ctx_len + block, n_slots]
        bool flash,
        std::vector<ggml_tensor *> & flash_masks_cache) {
    const int B = block * n_slots;
    const int head_dim = w.head_dim;
    const int n_head = w.n_head;
    const int n_rot = w.n_rot;
    const int n_lora_o = w.n_lora_o;
    const int n_out_group = w.n_out_group;
    const float eps = w.rms_eps;
    const float rope_freq = w.rope_freq_base;
    const float rope_scale = 1.0f, rope_ext = 0.0f, rope_attn = 1.0f;
    const int rope_orig = (int) w.rope_orig_ctx;

    // Batched Q & KV projections + RoPE over all B tokens.
    ggml_tensor * qr = build_rms_norm(ctx, ggml_mul_mat(ctx, L.attn_q_a, cur), L.attn_q_a_norm, eps);
    ggml_tensor * q = ggml_mul_mat(ctx, L.attn_q_b, qr);
    q = ggml_reshape_3d(ctx, q, head_dim, n_head, B);
    if (w.attn_q_head_norm) {
        q = ggml_rms_norm(ctx, q, eps);
    }
    q = build_tail_rope_3d(ctx, q, pos_block, n_rot, head_dim, n_head, B,
                           rope_freq, rope_scale, rope_ext, rope_attn,
                           w.rope_yarn_beta_fast, w.rope_yarn_beta_slow, rope_orig);

    ggml_tensor * kv_b = build_rms_norm(ctx, ggml_mul_mat(ctx, L.attn_kv, cur), L.attn_kv_a_norm, eps);
    kv_b = build_tail_rope_2d(ctx, kv_b, pos_block, n_rot, head_dim, B,
                              rope_freq, rope_scale, rope_ext, rope_attn,
                              w.rope_yarn_beta_fast, w.rope_yarn_beta_slow, rope_orig);

    const int n_attn = ctx_len + block;
    if ((int) flash_masks_cache.size() != n_slots) {
        flash_masks_cache.assign((size_t) n_slots, nullptr);
    }

    ggml_tensor * all_contexts = nullptr;
    for (int s = 0; s < n_slots; ++s) {
        ggml_tensor * q_s = ggml_view_3d(
            ctx, q, head_dim, n_head, block, q->nb[1], q->nb[2],
            (size_t) (s * block) * q->nb[2]);
        ggml_tensor * kv_bs = ggml_view_2d(
            ctx, kv_b, head_dim, block, kv_b->nb[1],
            (size_t) (s * block) * kv_b->nb[1]);
        ggml_tensor * kv_cs = ggml_view_2d(
            ctx, layer_ctx_kv, head_dim, ctx_len, layer_ctx_kv->nb[1],
            (size_t) s * layer_ctx_kv->nb[2]);
        ggml_tensor * kv_attn = ggml_concat(ctx, kv_cs, kv_bs, 1);  // [head_dim, n_attn]
        ggml_tensor * mask_s = ggml_view_1d(
            ctx, attn_mask, n_attn, (size_t) s * attn_mask->nb[1]);

        ggml_tensor * ctx_s = nullptr;
        if (flash) {
            ggml_tensor * q_fa = ggml_permute(ctx, q_s, 0, 2, 1, 3);  // [head_dim, block, n_head]
            ggml_tensor * kv_fa = ggml_reshape_3d(ctx, kv_attn, head_dim, n_attn, 1);
            ggml_tensor * mask_fa = flash_masks_cache[(size_t) s];
            if (!mask_fa) {
                mask_fa = ggml_cast(
                    ctx,
                    ggml_repeat(ctx, ggml_reshape_2d(ctx, mask_s, n_attn, 1),
                                ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_attn, block)),
                    GGML_TYPE_F16);
                flash_masks_cache[(size_t) s] = mask_fa;
            }
            ctx_s = ggml_flash_attn_ext(ctx, q_fa, kv_fa, kv_fa, mask_fa,
                                        1.0f / sqrtf((float) head_dim), 0.0f, 0.0f);
            if (L.attn_sinks) ggml_flash_attn_ext_add_sinks(ctx_s, L.attn_sinks);
            ggml_flash_attn_ext_set_prec(ctx_s, GGML_PREC_F32);
            ggml_flash_attn_ext_set_ds4_sparse(ctx_s, n_attn, n_attn, 0, 32);
            ctx_s = ggml_reshape_3d(ctx, ctx_s, head_dim, n_head, block);
        } else {
            ggml_tensor * q_flat = ggml_reshape_2d(ctx, ggml_cont(ctx, q_s), head_dim, (int64_t) n_head * block);
            ggml_tensor * scores = ggml_mul_mat(ctx, kv_attn, q_flat);
            scores = ggml_scale(ctx, scores, 1.0f / sqrtf((float) head_dim));
            scores = ggml_add(ctx, scores, ggml_repeat(ctx, mask_s, scores));
            ggml_tensor * probs = nullptr;
            if (L.attn_sinks) {
                ggml_tensor * sink = ggml_reshape_2d(ctx, L.attn_sinks, 1, n_head);
                sink = ggml_repeat(ctx, sink, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, (int64_t) n_head * block));
                ggml_tensor * pws = ggml_soft_max(ctx, ggml_concat(ctx, scores, sink, 0));
                probs = ggml_view_2d(ctx, pws, n_attn, (int64_t) n_head * block, pws->nb[1], 0);
            } else {
                probs = ggml_soft_max(ctx, scores);
            }
            ggml_tensor * kv_T = ggml_cont(ctx, ggml_transpose(ctx, kv_attn));
            ctx_s = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, kv_T, probs), head_dim, n_head, block);
        }
        all_contexts = all_contexts ? ggml_concat(ctx, all_contexts, ctx_s, 2) : ctx_s;
    }

    // Batched inverse tail RoPE + grouped low-rank output projection over all B tokens.
    ggml_tensor * context = build_tail_rope_3d(
        ctx, all_contexts, neg_block, n_rot, head_dim, n_head, B,
        rope_freq, rope_scale, rope_ext, rope_attn,
        w.rope_yarn_beta_fast, w.rope_yarn_beta_slow, rope_orig);
    ggml_tensor * attn_out = ggml_reshape_2d(ctx, context, (int64_t) head_dim * n_head, B);
    const int heads_per_group = n_head / n_out_group;
    const int group_dim = head_dim * heads_per_group;
    attn_out = ggml_reshape_3d(ctx, attn_out, group_dim, n_out_group, B);
    attn_out = ggml_cont(ctx, ggml_permute(ctx, attn_out, 0, 2, 1, 3));  // [group_dim, B, n_out_group]
    ggml_tensor * out_a_3d = ggml_reshape_3d(ctx, L.attn_output_a, group_dim, n_lora_o, n_out_group);
    ggml_tensor * attn_low = ggml_mul_mat(ctx, out_a_3d, attn_out);      // [n_lora_o, B, n_out_group]
    attn_low = ggml_cont(ctx, ggml_permute(ctx, attn_low, 0, 2, 1, 3));  // [n_lora_o, n_out_group, B]
    attn_low = ggml_reshape_2d(ctx, attn_low, (int64_t) n_lora_o * n_out_group, B);
    return ggml_mul_mat(ctx, L.attn_output_b, attn_low);                 // [n_embd, B]
}

}  // namespace

void deepseek4_dspark_reset_batched_slot(int slot_id) {
    if (slot_id < 0 || slot_id >= DEEPSEEK4_MAX_PAGED_SEQUENCES) return;
    DsparkBatchedSlotKv & sk = g_dspark_batched_ctx_kv.slots[(size_t) slot_id];
    sk.end_pos = -1;
    sk.valid = 0;
    sk.win_cur = 0;
}

bool deepseek4_dspark_draft_forward_batched(
        ggml_backend_t backend,
        const DSparkDrafter & d,
        int n_slots,
        const int32_t * slot_ids,
        const float * noise_embed,
        const float * const * ctx_features,
        const int * ctx_lens,
        const int * committed,
        std::vector<float> & out_hidden,
        std::vector<float> * confidence_hidden,
        DsparkBatchedDeviceOut * dev_out) {
    if (!backend || n_slots <= 0 || n_slots > DEEPSEEK4_MAX_PAGED_SEQUENCES ||
        !slot_ids || !noise_embed || !ctx_features || !ctx_lens || !committed) {
        return false;
    }
    const DeepSeek4Weights & w = d.core;
    const int n_embd = w.n_embd;
    const int n_hc = w.n_hc;
    const int block = d.block_size;
    const int n_swa = w.n_swa;
    const int head_dim = w.head_dim;
    const int fc_in = d.n_target_layers * n_embd;
    const int mix_dim = 2 * n_hc + n_hc * n_hc;
    const float hc_eps = w.hc_eps;
    const int B = block * n_slots;

    // 1. Update per-slot device context-KV caches using ONE batched projection
    //    over only the newly committed feature columns across all active slots.
    DsparkBatchedContextKvState & P = g_dspark_batched_ctx_kv;
    if (P.drafter != (const void *) &d || P.backend != backend) {
        P.release();
        P.drafter = (const void *) &d;
        P.backend = backend;
    }

    struct SlotUpdate {
        int slot_id = -1;
        int ctx_len = 0;
        int n_new = 0;
        int new_offset = 0;
        int keep = 0;
        bool rebuild = false;
    };
    std::array<SlotUpdate, DEEPSEEK4_MAX_PAGED_SEQUENCES> updates{};
    int total_new = 0;
    for (int s = 0; s < n_slots; ++s) {
        const int sid = slot_ids[s];
        const int clen = std::clamp(ctx_lens[s], 0, n_swa);
        if (sid < 0 || sid >= DEEPSEEK4_MAX_PAGED_SEQUENCES) return false;
        if (clen > 0 && !ctx_features[s]) return false;
        DsparkBatchedSlotKv & sk = P.slots[(size_t) sid];
        if (!sk.win_buf) {
            ggml_init_params ip{};
            ip.mem_size = ggml_tensor_overhead() * 4;
            ip.no_alloc = true;
            sk.win_ctx = ggml_init(ip);
            if (!sk.win_ctx) return false;
            for (int b = 0; b < 2; ++b) {
                sk.win[b] = ggml_new_tensor_3d(sk.win_ctx, GGML_TYPE_F32, head_dim, n_swa, w.n_layer);
            }
            sk.win_buf = ggml_backend_alloc_ctx_tensors(sk.win_ctx, backend);
            if (!sk.win_buf) { sk.release(); return false; }
            ggml_backend_buffer_clear(sk.win_buf, 0);
            sk.win_cur = 0;
            sk.end_pos = -1;
            sk.valid = 0;
        }
        SlotUpdate & u = updates[(size_t) s];
        u.slot_id = sid;
        u.ctx_len = clen;
        if (clen == 0) {
            if (sk.valid != 0) {
                ggml_backend_buffer_clear(sk.win_buf, 0);
                sk.win_cur = 0;
                sk.valid = 0;
            }
            sk.end_pos = committed[s];
            continue;
        }
        int n_new = committed[s] - sk.end_pos;
        const bool rebuild = sk.end_pos < 0 || n_new <= 0 || n_new > clen ||
                             std::min(n_swa, sk.valid + n_new) != clen;
        if (rebuild) {
            ggml_backend_buffer_clear(sk.win_buf, 0);
            sk.win_cur = 0;
            sk.valid = 0;
            n_new = clen;
        }
        u.n_new = n_new;
        u.new_offset = total_new;
        u.keep = std::max(0, std::min(sk.valid, n_swa - n_new));
        u.rebuild = rebuild;
        total_new += n_new;
    }

    ggml_tensor * projected = nullptr;
    if (total_new > 0) {
        P.new_feat_buf.resize((size_t) total_new * (size_t) fc_in);
        P.new_pos_buf.resize((size_t) total_new);
        for (int s = 0; s < n_slots; ++s) {
            const SlotUpdate & u = updates[(size_t) s];
            if (u.n_new <= 0) continue;
            const float * src = ctx_features[s] + (size_t) (u.ctx_len - u.n_new) * (size_t) fc_in;
            std::memcpy(P.new_feat_buf.data() + (size_t) u.new_offset * (size_t) fc_in,
                        src, sizeof(float) * (size_t) u.n_new * (size_t) fc_in);
            const int first_pos = committed[s] - u.n_new;
            for (int k = 0; k < u.n_new; ++k) {
                P.new_pos_buf[(size_t) (u.new_offset + k)] = first_pos + k;
            }
        }
        if (!dspark_project_context_columns(backend, d, P.new_feat_buf.data(), total_new, 0,
                                            &projected, P.new_pos_buf.data()) || !projected) {
            return false;
        }
    }

    // 2. Find or build the cached batched drafter graph for (n_slots, n_swa, block).
    DsparkBatchedDraftEntry * C = nullptr;
    for (auto & e : g_dspark_batched_draft_cache) {
        if (e.ctx && e.n_slots == n_slots && e.ctx_len == n_swa && e.block == block &&
            e.drafter == (const void *) &d && e.backend == backend) {
            C = &e;
            break;
        }
    }
    if (!C) {
        size_t pick = 0;
        for (size_t i = 0; i < kDsparkBatchedDraftCaches; ++i) {
            if (!g_dspark_batched_draft_cache[i].ctx) { pick = i; break; }
            if (g_dspark_batched_draft_cache[i].last_use < g_dspark_batched_draft_cache[pick].last_use) {
                pick = i;
            }
        }
        C = &g_dspark_batched_draft_cache[pick];
        if (C->drafter != (const void *) &d || C->backend != backend) {
            C->s_attn.assign((size_t) w.n_layer, {0.0f, 0.0f, 0.0f});
            C->s_ffn.assign((size_t) w.n_layer, {0.0f, 0.0f, 0.0f});
            for (int il = 0; il < w.n_layer; ++il) {
                ds4_read_f32(w.layers[il].hc_attn_scale, C->s_attn[il].data(), 3);
                ds4_read_f32(w.layers[il].hc_ffn_scale, C->s_ffn[il].data(), 3);
            }
            float so[1] = {0.0f};
            ds4_read_f32(w.output_hc_scale, so, 1);
            C->s_out = so[0];
        }
        if (C->backend != backend && C->alloc) {
            ggml_gallocr_free(C->alloc);
            C->alloc = nullptr;
        }
        C->release_graph();
        if (C->arena.empty()) C->arena.resize(64u * 1024 * 1024);
        ggml_init_params ip{};
        ip.mem_size = C->arena.size();
        ip.mem_buffer = C->arena.data();
        ip.no_alloc = true;
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) return false;
        C->ctx = ctx;
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 32768, false);
        C->gf = gf;

        C->inp_noise = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, B);
        ggml_set_input(C->inp_noise);
        C->inp_ctx_kv = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_swa, n_slots, w.n_layer);
        ggml_set_input(C->inp_ctx_kv);
        C->pos_block = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
        ggml_set_input(C->pos_block);
        C->neg_block = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
        ggml_set_input(C->neg_block);
        C->attn_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_swa + block, n_slots);
        ggml_set_input(C->attn_mask);

        ggml_tensor * noise3 = ggml_reshape_3d(ctx, C->inp_noise, n_embd, 1, B);
        ggml_tensor * hc_cur = ggml_reshape_2d(
            ctx, ggml_repeat_4d(ctx, noise3, n_embd, n_hc, B, 1),
            (int64_t) n_embd * n_hc, B);

        const bool staggered = w.hc_staggered_pre;
        ggml_tensor * prev_pre = nullptr;
        std::vector<ggml_tensor *> flash_masks_cache;

        auto hc_pre_block = [&](ggml_tensor * fn, ggml_tensor * base_w,
                                const std::array<float, 3> & s,
                                ggml_tensor ** split_out) -> ggml_tensor * {
            ggml_tensor * normed = ggml_rms_norm(ctx, hc_cur, hc_eps);
            ggml_tensor * mix = ggml_mul_mat(ctx, fn, normed);
            ggml_tensor * base = ggml_reshape_1d(ctx, base_w, mix_dim);
            ggml_tensor * pre = ggml_ds4_hc_pre(ctx, mix, base, hc_cur, n_hc,
                                                w.n_hc_sinkhorn_iter, s[0], s[1], s[2]);
            const size_t row = B > 1 ? pre->nb[1] : ggml_nbytes(pre);
            *split_out = ggml_view_2d(ctx, pre, mix_dim, B, row,
                                      (size_t) n_embd * sizeof(float));
            if (staggered) {
                ggml_tensor * in = ds4_build_hc_collapse(ctx, hc_cur, prev_pre, n_embd, n_hc);
                prev_pre = ds4_hc_split_pre(ctx, *split_out, n_hc);
                return in;
            }
            return ggml_cont(ctx, ggml_view_2d(ctx, pre, n_embd, B, row, 0));
        };
        auto hc_post_block = [&](ggml_tensor * block_out, ggml_tensor * split) {
            ggml_tensor * hp = ggml_ds4_hc_post(ctx, hc_cur, block_out, split, n_hc);
            return ggml_reshape_2d(ctx, hp, (int64_t) n_embd * n_hc, B);
        };

        for (int il = 0; il < w.n_layer; ++il) {
            const DeepSeek4Layer & L = w.layers[il];
            ggml_tensor * split_attn = nullptr;
            ggml_tensor * attn_in = hc_pre_block(L.hc_attn_fn, L.hc_attn_base, C->s_attn[il], &split_attn);
            ggml_tensor * attn_normed = build_rms_norm(ctx, attn_in, L.attn_norm, w.rms_eps);
            ggml_tensor * layer_ctx_kv = ggml_view_3d(
                ctx, C->inp_ctx_kv, head_dim, n_swa, n_slots,
                C->inp_ctx_kv->nb[1], C->inp_ctx_kv->nb[2],
                (size_t) il * C->inp_ctx_kv->nb[3]);
            ggml_tensor * attn_out = build_dspark_attention_batched(
                ctx, attn_normed, layer_ctx_kv, w, L, n_slots, block, n_swa,
                C->pos_block, C->neg_block, C->attn_mask, d.flash_attention,
                flash_masks_cache);
            hc_cur = hc_post_block(attn_out, split_attn);

            ggml_tensor * split_ffn = nullptr;
            ggml_tensor * ffn_in = hc_pre_block(L.hc_ffn_fn, L.hc_ffn_base, C->s_ffn[il], &split_ffn);
            ggml_tensor * ffn_normed = build_rms_norm(ctx, ffn_in, L.ffn_norm, w.rms_eps);
            ggml_tensor * ffn_out = build_moe_ffn(ctx, ffn_normed, w, L, il, B);
            if (!ffn_out) { C->release_graph(); return false; }
            hc_cur = hc_post_block(ggml_is_contiguous(ffn_out) ? ffn_out : ggml_cont(ctx, ffn_out),
                                   split_ffn);
        }

        ggml_tensor * final_2d = nullptr;
        if (staggered) {
            final_2d = ds4_build_hc_collapse(ctx, hc_cur, prev_pre, n_embd, n_hc);
        } else {
            ggml_tensor * onorm = ggml_rms_norm(ctx, hc_cur, hc_eps);
            ggml_tensor * omix = ggml_mul_mat(ctx, w.output_hc_fn, onorm);
            ggml_tensor * obase = ggml_reshape_1d(ctx, w.output_hc_base, n_hc);
            ggml_tensor * final_embd = ggml_ds4_hc_out(ctx, omix, obase, hc_cur, n_hc, C->s_out);
            final_2d = ggml_reshape_2d(ctx, final_embd, n_embd, B);
        }
        ggml_tensor * out = build_rms_norm(ctx, final_2d, w.out_norm, w.rms_eps);
        ggml_set_output(out);
        ggml_set_output(final_2d);
        ggml_build_forward_expand(gf, out);
        ggml_build_forward_expand(gf, final_2d);
        C->out = out;
        C->confidence_out = final_2d;

        if (!C->alloc) C->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!C->alloc || !ggml_gallocr_alloc_graph(C->alloc, gf)) {
            C->release_graph();
            return false;
        }
        C->n_slots = n_slots;
        C->ctx_len = n_swa;
        C->block = block;
        C->drafter = (const void *) &d;
        C->backend = backend;
    }
    C->last_use = ++g_dspark_batched_draft_clock;

    // 3. Shift/append each slot's device context-KV window (batch 1), then
    //    assemble C->inp_ctx_kv [head_dim, n_swa, n_slots, n_layer] (batch 2).
    //    Two separate async launches on the same stream guarantee batch 1
    //    finishes writing each slot's new window before batch 2 reads it.
    {
        const size_t row_bytes = sizeof(float) * (size_t) head_dim;
        const size_t layer_win_bytes = (size_t) n_swa * row_bytes;
        std::vector<ggml_cuda_copy_desc> update_copies;
        std::vector<ggml_cuda_copy_desc> pack_copies;
        update_copies.reserve((size_t) n_slots * (size_t) w.n_layer * 2);
        pack_copies.reserve((size_t) n_slots * (size_t) w.n_layer);
        const uint8_t * fresh_base = projected ? (const uint8_t *) projected->data : nullptr;
        uint8_t * inp_kv_base = (uint8_t *) C->inp_ctx_kv->data;
        for (int s = 0; s < n_slots; ++s) {
            const SlotUpdate & u = updates[(size_t) s];
            DsparkBatchedSlotKv & sk = P.slots[(size_t) u.slot_id];
            if (u.n_new > 0) {
                const uint8_t * src = (const uint8_t *) sk.win[sk.win_cur]->data;
                uint8_t * dst = (uint8_t *) sk.win[1 - sk.win_cur]->data;
                const int valid_next = u.keep + u.n_new;
                for (int il = 0; il < w.n_layer; ++il) {
                    const size_t loff = (size_t) il * layer_win_bytes;
                    if (u.keep > 0) {
                        update_copies.push_back({src + loff + (size_t) (n_swa - u.keep) * row_bytes,
                                                 dst + loff + (size_t) (n_swa - valid_next) * row_bytes,
                                                 (size_t) u.keep * row_bytes});
                    }
                    const size_t fresh_layer_off = (size_t) il * (size_t) total_new * row_bytes;
                    update_copies.push_back({fresh_base + fresh_layer_off + (size_t) u.new_offset * row_bytes,
                                             dst + loff + (size_t) (n_swa - u.n_new) * row_bytes,
                                             (size_t) u.n_new * row_bytes});
                }
                sk.win_cur = 1 - sk.win_cur;
                sk.valid = valid_next;
                sk.end_pos = committed[s];
            }
            const uint8_t * active_win = (const uint8_t *) sk.win[sk.win_cur]->data;
            for (int il = 0; il < w.n_layer; ++il) {
                const size_t dst_off = (size_t) il * C->inp_ctx_kv->nb[3] +
                                       (size_t) s * C->inp_ctx_kv->nb[2];
                pack_copies.push_back({active_win + (size_t) il * layer_win_bytes,
                                       inp_kv_base + dst_off,
                                       layer_win_bytes});
            }
        }
        if (!update_copies.empty()) {
            ggml_backend_cuda_copy_batch_async(backend, update_copies.data(), (int) update_copies.size());
        }
        if (!pack_copies.empty()) {
            ggml_backend_cuda_copy_batch_async(backend, pack_copies.data(), (int) pack_copies.size());
        }
    }

    // 4. Upload noise embeddings, block positions, and per-slot masks via PinnedStage.
    const size_t noise_bytes = sizeof(float) * (size_t) n_embd * (size_t) B;
    const size_t pos_bytes = sizeof(int32_t) * (size_t) B;
    const size_t mask_elems = (size_t) (n_swa + block) * (size_t) n_slots;
    const size_t mask_bytes = sizeof(float) * mask_elems;
    C->stage.reserve(backend, noise_bytes + 2 * pos_bytes + mask_bytes + 2 * noise_bytes + 8192);
    C->stage.reset();
    C->stage.set(backend, C->inp_noise, noise_embed, 0, noise_bytes);

    std::vector<int32_t> pb((size_t) B), nb((size_t) B);
    std::vector<float> mask_vals(mask_elems, 0.0f);
    for (int s = 0; s < n_slots; ++s) {
        for (int b = 0; b < block; ++b) {
            pb[(size_t) (s * block + b)] = committed[s] + b;
            nb[(size_t) (s * block + b)] = -(committed[s] + b);
        }
        const int valid = std::clamp(ctx_lens[s], 0, n_swa);
        const int n_pad = n_swa - valid;
        float * mrow = mask_vals.data() + (size_t) s * (size_t) (n_swa + block);
        for (int i = 0; i < n_pad; ++i) mrow[i] = -std::numeric_limits<float>::infinity();
    }
    C->stage.set(backend, C->pos_block, pb.data(), 0, pos_bytes);
    C->stage.set(backend, C->neg_block, nb.data(), 0, pos_bytes);
    C->stage.set(backend, C->attn_mask, mask_vals.data(), 0, mask_bytes);

    // 5. Execute cached batched drafter graph with HIP graph replay!
    //    C->gf holds fixed tensor addresses per (n_slots, n_swa, block), so
    //    property-check bypass is safe by default (LUCE_DS4_DRAFT_FORCE_GRAPH_REPLAY=0 opts out).
    static const bool force_graph_replay = [] {
        const char * v = std::getenv("LUCE_DS4_DRAFT_FORCE_GRAPH_REPLAY");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    ScopedCudaGraphOverrides graph_replay_scope(
        /*disable_graphs=*/false, /*mmvq_max_ncols=*/0,
        /*skip_property_check=*/force_graph_replay);
    if (ggml_backend_graph_compute_async(backend, C->gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_synchronize(backend);
        C->release_graph();
        return false;
    }

    // 6. Either hand device outputs directly to a co-located downstream head
    //    (zero sync, zero PCIe roundtrip) or read back hidden states in ONE sync.
    if (dev_out) {
        dev_out->hidden = C->out;
        dev_out->confidence_hidden = C->confidence_out;
        dev_out->block_size = block;
        return true;
    }
    out_hidden.resize((size_t) n_embd * (size_t) B);
    if (confidence_hidden) confidence_hidden->resize((size_t) n_embd * (size_t) B);
    const void * h_src = C->stage.get(backend, C->out, 0, noise_bytes);
    const void * c_src = confidence_hidden ? C->stage.get(backend, C->confidence_out, 0, noise_bytes) : nullptr;
    ggml_backend_synchronize(backend);
    if (h_src) std::memcpy(out_hidden.data(), h_src, noise_bytes);
    else ggml_backend_tensor_get(C->out, out_hidden.data(), 0, noise_bytes);
    if (confidence_hidden) {
        if (c_src) std::memcpy(confidence_hidden->data(), c_src, noise_bytes);
        else ggml_backend_tensor_get(C->confidence_out, confidence_hidden->data(), 0, noise_bytes);
    }
    return true;
}

}  // namespace luce::common

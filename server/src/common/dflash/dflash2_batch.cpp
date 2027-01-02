#include "dflash2_head.h"

#include "common/lora.h"
#include "cuda_graph_overrides.h"
#include "dflash2_selector_validation.h"
#include "ddtree.h"
#include "geometric_draft_topk_cuda.h"
#include "pinned_stage.h"
#include "step_graph.h"
#include "zero_entropy_spec.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace luce::common {

constexpr size_t kMaxCachedGraphs = 10;

struct ProjectionGraph {
    const DraftWeights * dw = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_tensor * lm_head = nullptr;
    const LoraWeights * lora = nullptr;
    int n_positions = 0;
    float logit_scale = 1.0f;
    float softcap = 0.0f;
    std::vector<uint8_t> arena;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_gallocr_t galloc = nullptr;
    bool owns_galloc = true;
    ggml_tensor * inp_hidden = nullptr;
    ggml_tensor * logits = nullptr;
    ggml_tensor * hproj = nullptr;
    std::vector<ggml_tensor *> owned_tensors;

    ~ProjectionGraph() {
        retire_cuda_graph_arena(backend, ctx, arena);
        if (owns_galloc && galloc) {
            ggml_gallocr_free(galloc);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

struct BatchedSelectorGraph {
    const DraftWeights * dw = nullptr;
    ggml_backend_t backend = nullptr;
    int n_lanes = 0;
    int n_cand = 0;
    int K = 0;
    std::vector<uint8_t> arena;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_gallocr_t galloc = nullptr;
    bool owns_galloc = true;
    ggml_tensor * inp_succ = nullptr;
    ggml_tensor * inp_pred = nullptr;
    ggml_tensor * succ = nullptr;
    ggml_tensor * pred = nullptr;
    std::vector<ggml_tensor *> owned_tensors;

    ~BatchedSelectorGraph() {
        retire_cuda_graph_arena(backend, ctx, arena);
        if (owns_galloc && galloc) {
            ggml_gallocr_free(galloc);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

struct DFlash2BatchSelectorCache::Impl {
    uint64_t generation = 0;
    std::vector<std::unique_ptr<ProjectionGraph>> projections;
    std::vector<std::unique_ptr<BatchedSelectorGraph>> selectors;
    ggml_gallocr_t shared_proj_alloc = nullptr;
    ggml_backend_buffer_type_t shared_proj_buft = nullptr;
    const ProjectionGraph * active_proj = nullptr;
    ggml_gallocr_t shared_sel_alloc = nullptr;
    ggml_backend_buffer_type_t shared_sel_buft = nullptr;
    const BatchedSelectorGraph * active_sel = nullptr;
    PinnedStage stage;
    std::vector<int32_t> selected_tokens_flat;
    std::vector<float> candidate_log_probs;
    std::vector<int32_t> candidate_ids;
    std::vector<int32_t> predecessor_ids;
    std::vector<float> projected_hidden;
    std::vector<float> successor_codes;
    std::vector<float> predecessor_codes;
    std::vector<uint8_t> view_buf;
    std::vector<ggml_tensor *> single_hidden = {nullptr};
    std::vector<int32_t> single_roots = {0};
    std::vector<std::vector<int32_t>> single_out;

    ~Impl() {
        release();
    }

    void release() {
        active_proj = nullptr;
        active_sel = nullptr;
        projections.clear();
        selectors.clear();
        if (shared_proj_alloc) {
            ggml_gallocr_free(shared_proj_alloc);
            shared_proj_alloc = nullptr;
        }
        shared_proj_buft = nullptr;
        if (shared_sel_alloc) {
            ggml_gallocr_free(shared_sel_alloc);
            shared_sel_alloc = nullptr;
        }
        shared_sel_buft = nullptr;
        stage.release();
        view_buf.clear();
        view_buf.shrink_to_fit();
    }

    void sync_generation(uint64_t gen) {
        if (generation != gen) {
            release();
            generation = gen;
        }
    }
};

namespace {

using SelectorCache = DFlash2BatchSelectorCache::Impl;

// Allocate a new graph's buffers using its pool's shared gallocr (NEVER shared
// between ProjectionGraph and BatchedSelectorGraph, since finish_batched_selection
// reads projection.hproj after BatchedSelectorGraph computes).
// Collects owned_tensors BEFORE the first ggml_gallocr_alloc_graph so switching
// cached shapes cleanly resets only shared_alloc-owned tensors via
// rebind_shared_graph().
template <typename Graph>
bool alloc_cached_graph(std::vector<std::unique_ptr<Graph>> & cached,
                        ggml_gallocr_t & shared_alloc,
                        ggml_backend_buffer_type_t & shared_buft,
                        const Graph * & active_graph,
                        Graph & graph,
                        ggml_backend_t backend) {
    ggml_backend_buffer_type_t buft =
        ggml_backend_get_default_buffer_type(backend);
    if (!buft) return false;
    if (shared_alloc && shared_buft != buft) {
        active_graph = nullptr;
        cached.clear();
        ggml_gallocr_free(shared_alloc);
        shared_alloc = nullptr;
        shared_buft = nullptr;
    }
    if (!shared_alloc) {
        shared_alloc = ggml_gallocr_new(buft);
        if (!shared_alloc) return false;
        shared_buft = buft;
    }
    if (cached.size() >= kMaxCachedGraphs) {
        if (cached.front().get() == active_graph) {
            active_graph = nullptr;
        }
        cached.erase(cached.begin());
    }
    graph.owns_galloc = false;
    graph.galloc = shared_alloc;
    collect_graph_owned_tensors(graph.gf, graph.owned_tensors);
    active_graph = nullptr;
    for (;;) {
        if (rebind_shared_graph(shared_alloc, graph.gf, graph.owned_tensors)) {
            active_graph = &graph;
            return true;
        }
        if (cached.empty()) {
            graph.galloc = nullptr;
            return false;
        }
        cached.erase(cached.begin());
    }
}

// The cached graph `match` accepts, moved to the hot end and rebound onto the
// pool's shared gallocr if another graph was active; null when none does.
template <typename Graph, typename Match>
Graph * find_cached_graph(std::vector<std::unique_ptr<Graph>> & cached,
                          ggml_gallocr_t shared_alloc,
                          const Graph * & active_graph,
                          Match match) {
    for (auto it = cached.begin(); it != cached.end(); ++it) {
        if (match(**it)) {
            std::rotate(it, it + 1, cached.end());
            Graph * hit = cached.back().get();
            if (hit != active_graph) {
                if (!shared_alloc) return nullptr;
                active_graph = nullptr;
                bool pointers_changed = false;
                bool ok = rebind_shared_graph(
                    shared_alloc, hit->gf, hit->owned_tensors, &pointers_changed);
                while (!ok && cached.size() > 1) {
                    cached.erase(cached.begin());
                    ok = rebind_shared_graph(
                        shared_alloc, hit->gf, hit->owned_tensors, &pointers_changed);
                }
                if (!ok) {
                    cached.pop_back();
                    return nullptr;
                }
                if (pointers_changed && hit->gf && hit->gf->uid != 0) {
                    hit->gf->uid = ggml_graph_next_uid();
                }
                active_graph = hit;
            }
            return hit;
        }
    }
    return nullptr;
}

ProjectionGraph * ensure_projection_graph(
        SelectorCache & cache, const DraftWeights & dw,
        ggml_backend_t backend, ggml_tensor * lm_head, int n_positions,
        const LoraWeights * lora = nullptr,
        float logit_scale = 1.0f,
        float softcap = 0.0f) {
    if (ProjectionGraph * hit = find_cached_graph(
            cache.projections, cache.shared_proj_alloc, cache.active_proj,
            [&](const ProjectionGraph & g) {
                return g.dw == &dw && g.backend == backend && g.lm_head == lm_head &&
                       g.lora == lora && g.n_positions == n_positions &&
                       g.logit_scale == logit_scale && g.softcap == softcap;
            })) {
        return hit;
    }
    const DraftSelectorWeights & selector = dw.selector;
    if (!backend || !lm_head || n_positions <= 0 || dw.n_embd <= 0 ||
        lm_head->ne[0] != dw.n_embd || lm_head->ne[1] <= 0 ||
        !selector.hproj) {
        return nullptr;
    }

    auto graph = std::make_unique<ProjectionGraph>();
    graph->backend = backend;
    const int graph_cap = 256 + lora_extra_graph_nodes_for(lora, lm_head);
    const size_t arena_size =
        ggml_tensor_overhead() * 48 +
        lora_extra_meta_bytes_for(lora, lm_head) +
        ggml_graph_overhead_custom((size_t)graph_cap, false) + 4096;
    graph->arena.assign(arena_size, 0);
    ggml_init_params params{};
    params.mem_size = graph->arena.size();
    params.mem_buffer = graph->arena.data();
    params.no_alloc = true;
    graph->ctx = ggml_init(params);
    if (!graph->ctx) return nullptr;
    graph->gf = ggml_new_graph_custom(graph->ctx, (size_t)graph_cap, false);
    graph->inp_hidden = ggml_new_tensor_2d(
        graph->ctx, GGML_TYPE_F32, dw.n_embd, n_positions);
    ggml_set_input(graph->inp_hidden);
    // Fuse lm_head and selector.hproj into one launch so inp_hidden is copied
    // only once per draft round.
    graph->logits = lora_mul_mat(graph->ctx, lora, lm_head, graph->inp_hidden);
    if (logit_scale != 1.0f) {
        graph->logits = ggml_scale(graph->ctx, graph->logits, logit_scale);
    }
    if (softcap > 0.0f) {
        graph->logits = ggml_scale(graph->ctx, graph->logits, 1.0f / softcap);
        graph->logits = ggml_tanh(graph->ctx, graph->logits);
        graph->logits = ggml_scale(graph->ctx, graph->logits, softcap);
    }
    graph->hproj  = ggml_mul_mat(graph->ctx, selector.hproj, graph->inp_hidden);
    ggml_set_output(graph->logits);
    ggml_set_output(graph->hproj);
    ggml_build_forward_expand(graph->gf, graph->logits);
    ggml_build_forward_expand(graph->gf, graph->hproj);
    if (!alloc_cached_graph(
            cache.projections, cache.shared_proj_alloc, cache.shared_proj_buft,
            cache.active_proj, *graph, backend)) {
        std::fprintf(stderr,
            "dflash2_select_chains_batched: projection graph alloc failed\n");
        return nullptr;
    }
    if (graph->gf) {
        graph->gf->uid = ggml_graph_next_uid();
    }
    graph->dw = &dw;
    graph->backend = backend;
    graph->lm_head = lm_head;
    graph->lora = lora;
    graph->n_positions = n_positions;
    graph->logit_scale = logit_scale;
    graph->softcap = softcap;
    cache.projections.push_back(std::move(graph));
    return cache.projections.back().get();
}

BatchedSelectorGraph * ensure_selector_graph(
        SelectorCache & cache, const DraftWeights & dw,
        ggml_backend_t backend, int n_lanes, int n_cand, int K) {
    if (BatchedSelectorGraph * hit = find_cached_graph(
            cache.selectors, cache.shared_sel_alloc, cache.active_sel,
            [&](const BatchedSelectorGraph & g) {
                return g.dw == &dw && g.backend == backend && g.n_lanes == n_lanes &&
                       g.n_cand == n_cand && g.K == K;
            })) {
        return hit;
    }
    const DraftSelectorWeights & selector = dw.selector;
    if (!backend || n_lanes <= 0 || n_cand <= 0 || K <= 0 ||
        dw.n_embd <= 0 || selector.rank <= 0 || !selector.hproj ||
        !selector.pred_cb || !selector.succ_cb) {
        return nullptr;
    }

    auto graph = std::make_unique<BatchedSelectorGraph>();
    graph->backend = backend;
    const int64_t n_positions = static_cast<int64_t>(n_lanes) * n_cand;
    const int64_t n_pred_rows = static_cast<int64_t>(n_lanes) + n_positions * K;
    const size_t arena_size =
        ggml_tensor_overhead() * 32 +
        ggml_graph_overhead_custom(256, false) + 4096;
    graph->arena.assign(arena_size, 0);
    ggml_init_params params{};
    params.mem_size = graph->arena.size();
    params.mem_buffer = graph->arena.data();
    params.no_alloc = true;
    graph->ctx = ggml_init(params);
    if (!graph->ctx) return nullptr;
    graph->gf = ggml_new_graph_custom(graph->ctx, 256, false);
    graph->inp_succ = ggml_new_tensor_1d(
        graph->ctx, GGML_TYPE_I32, n_positions * K);
    graph->inp_pred = ggml_new_tensor_1d(
        graph->ctx, GGML_TYPE_I32, n_pred_rows);
    ggml_set_input(graph->inp_succ);
    ggml_set_input(graph->inp_pred);
    graph->succ =
        ggml_get_rows(graph->ctx, selector.succ_cb, graph->inp_succ);
    graph->pred =
        ggml_get_rows(graph->ctx, selector.pred_cb, graph->inp_pred);
    ggml_set_output(graph->succ);
    ggml_set_output(graph->pred);
    ggml_build_forward_expand(graph->gf, graph->succ);
    ggml_build_forward_expand(graph->gf, graph->pred);
    if (!alloc_cached_graph(
            cache.selectors, cache.shared_sel_alloc, cache.shared_sel_buft,
            cache.active_sel, *graph, backend)) {
        std::fprintf(stderr,
            "dflash2_select_chains_batched: selector graph alloc failed\n");
        return nullptr;
    }
    graph->dw = &dw;
    graph->backend = backend;
    graph->n_lanes = n_lanes;
    graph->n_cand = n_cand;
    graph->K = K;
    cache.selectors.push_back(std::move(graph));
    return cache.selectors.back().get();
}

bool validate_common_inputs(
        const DraftWeights & dw,
        ggml_backend_t backend,
        ggml_tensor * lm_head,
        int n_lanes,
        int q_len,
        const std::vector<int32_t> & last_tokens) {
    const DraftSelectorWeights & selector = dw.selector;
    const int n_cand = q_len - 1;
    const int K = selector.top_k;
    const int rank = selector.rank;
    const int hdim = dw.n_embd;
    if (!selector.enabled || !selector.hproj || !selector.pred_cb ||
        !selector.succ_cb || !backend || !lm_head || n_lanes <= 0 ||
        static_cast<int>(last_tokens.size()) != n_lanes ||
        n_cand <= 0 || K <= 0 || rank <= 0 || hdim <= 0) {
        return false;
    }
    DFlash2SelectorLayout selector_layout;
    selector_layout.rank = rank;
    selector_layout.top_k = K;
    selector_layout.hproj_rank = selector.hproj->ne[1];
    selector_layout.pred_rank = selector.pred_cb->ne[0];
    selector_layout.pred_vocab = selector.pred_cb->ne[1];
    selector_layout.succ_rank = selector.succ_cb->ne[0];
    selector_layout.succ_vocab = selector.succ_cb->ne[1];
    selector_layout.target_output_vocab = lm_head->ne[1];
    std::string selector_error;
    if (!validate_dflash2_selector_layout(
            selector_layout, selector_error)) {
        std::fprintf(stderr, "dflash2_select_chains_batched: %s\n",
                     selector_error.c_str());
        return false;
    }
    for (size_t lane = 0; lane < last_tokens.size(); ++lane) {
        const int32_t token = last_tokens[lane];
        if (token < 0 || token >= selector_layout.pred_vocab) {
            std::fprintf(stderr,
                         "dflash2_select_chains_batched: lane %zu seed token "
                         "%d is outside codebook vocab %lld\n",
                         lane, token,
                         (long long)selector_layout.pred_vocab);
            return false;
        }
    }
    return true;
}

bool finish_batched_selection(
        SelectorCache & cache,
        ProjectionGraph & projection,
        const DraftWeights & dw,
        ggml_backend_t backend,
        ggml_tensor * lm_head,
        int n_lanes,
        int q_len,
        const std::vector<int32_t> & last_tokens,
        std::vector<std::vector<int32_t>> & draft_tokens) {
    const DraftSelectorWeights & selector = dw.selector;
    const int n_cand = q_len - 1;
    const int K = selector.top_k;
    const int rank = selector.rank;
    const int n_positions = n_lanes * n_cand;

    ggml_status proj_st;
    {
        const bool skip_props = projection.gf && projection.gf->uid != 0;
        ScopedCudaGraphOverrides graph_scope(
            /*disable_graphs=*/false, /*mmvq_max_ncols=*/0,
            /*skip_property_check=*/skip_props);
        proj_st = ggml_backend_graph_compute(backend, projection.gf);
    }
    if (proj_st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr,
            "dflash2_select_chains_batched: projection compute failed\n");
        return false;
    }

    const int vocab = static_cast<int>(lm_head->ne[1]);
#ifdef LUCE_HAVE_DRAFT_TOPK
    auto is_dense_row_major_2d = [](const ggml_tensor * t) -> bool {
        return t && t->data && ggml_is_contiguous(t) &&
               t->nb[0] == ggml_type_size(t->type) &&
               t->nb[1] == ggml_row_size(t->type, t->ne[0]);
    };
    if (ggml_backend_is_cuda(backend) &&
        is_dense_row_major_2d(projection.logits) &&
        projection.logits->type == GGML_TYPE_F32 &&
        is_dense_row_major_2d(projection.hproj) &&
        projection.hproj->type == GGML_TYPE_F32 &&
        is_dense_row_major_2d(selector.pred_cb) &&
        is_dense_row_major_2d(selector.succ_cb)) {
        auto to_cb_dtype = [](ggml_type t, DFlash2CodebookDtype & out) -> bool {
            if (t == GGML_TYPE_F32)  { out = DFlash2CodebookDtype::F32;  return true; }
            if (t == GGML_TYPE_F16)  { out = DFlash2CodebookDtype::F16;  return true; }
            if (t == GGML_TYPE_BF16) { out = DFlash2CodebookDtype::BF16; return true; }
            return false;
        };
        DFlash2CodebookDtype pred_dtype{};
        DFlash2CodebookDtype succ_dtype{};
        if (to_cb_dtype(selector.pred_cb->type, pred_dtype) &&
            to_cb_dtype(selector.succ_cb->type, succ_dtype)) {
            void * stream = ggml_backend_cuda_enter_stream(backend);
            if (!stream) ggml_backend_synchronize(backend);
            const size_t total_out = (size_t) n_lanes * (size_t) q_len;
            cache.selected_tokens_flat.resize(total_out);
            if (geometric_select_dflash2_chains_cuda(
                    projection.logits->data,
                    projection.hproj->data,
                    selector.pred_cb->data,
                    selector.succ_cb->data,
                    pred_dtype,
                    succ_dtype,
                    n_lanes,
                    q_len,
                    vocab,
                    static_cast<int>(selector.pred_cb->ne[1]),
                    rank,
                    K,
                    last_tokens.data(),
                    cache.selected_tokens_flat.data(),
                    stream)) {
                draft_tokens.resize((size_t) n_lanes);
                for (int lane = 0; lane < n_lanes; ++lane) {
                    draft_tokens[(size_t) lane].resize((size_t) q_len);
                    std::memcpy(
                        draft_tokens[(size_t) lane].data(),
                        cache.selected_tokens_flat.data() + (size_t) lane * (size_t) q_len,
                        sizeof(int32_t) * (size_t) q_len);
                }
                return true;
            }
        }
    }
#endif

    const size_t topk_elems = (size_t) n_positions * (size_t) K;
    const size_t topk_lp_bytes = sizeof(float) * topk_elems;
    const size_t topk_id_bytes = sizeof(int32_t) * topk_elems;
    const size_t pred_elems = (size_t) n_lanes + topk_elems;
    const size_t succ_in_bytes = sizeof(int32_t) * topk_elems;
    const size_t pred_in_bytes = sizeof(int32_t) * pred_elems;
    const size_t hproj_bytes   = sizeof(float) * (size_t) rank * (size_t) n_positions;
    const size_t succ_out_bytes = sizeof(float) * (size_t) rank * topk_elems;
    const size_t pred_out_bytes = sizeof(float) * (size_t) rank * pred_elems;
    const size_t stage_need =
        topk_lp_bytes + topk_id_bytes +
        succ_in_bytes + pred_in_bytes + hproj_bytes + succ_out_bytes + pred_out_bytes + 1024;
    cache.stage.reserve(backend, stage_need);
    cache.stage.reset();

    cache.candidate_log_probs.resize(topk_elems);
    cache.candidate_ids.resize(topk_elems);
    bool have_top_k = false;
#ifdef LUCE_HAVE_DRAFT_TOPK
    if (projection.logits && projection.logits->data) {
        void * stream = ggml_backend_cuda_enter_stream(backend);
        if (!stream) ggml_backend_synchronize(backend);
        float * pinned_lp = static_cast<float *>(cache.stage.take(topk_lp_bytes));
        int32_t * pinned_ids = static_cast<int32_t *>(cache.stage.take(topk_id_bytes));
        float * dst_lp = pinned_lp ? pinned_lp : cache.candidate_log_probs.data();
        int32_t * dst_ids = pinned_ids ? pinned_ids : cache.candidate_ids.data();
        have_top_k = geometric_extract_draft_topk_cuda(
            projection.logits->data, n_positions, vocab, K,
            dst_lp, dst_ids, 1.0f, stream);
        if (have_top_k) {
            if (pinned_lp) std::memcpy(cache.candidate_log_probs.data(), pinned_lp, topk_lp_bytes);
            if (pinned_ids) std::memcpy(cache.candidate_ids.data(), pinned_ids, topk_id_bytes);
            const int64_t cb_vocab = selector.pred_cb->ne[1];
            for (size_t idx = 0; idx < cache.candidate_ids.size(); ++idx) {
                const int32_t cid = cache.candidate_ids[idx];
                if (cid < 0 || cid >= vocab || cid >= cb_vocab ||
                    !std::isfinite(cache.candidate_log_probs[idx])) {
                    have_top_k = false;
                    break;
                }
            }
        }
    }
#endif
    if (!have_top_k) {
        std::vector<float> logits(
            (size_t) vocab * (size_t) n_positions);
        ggml_backend_tensor_get(
            projection.logits, logits.data(), 0,
            sizeof(float) * logits.size());
        extract_draft_topk(
            logits.data(), n_positions, vocab, K,
            cache.candidate_log_probs.data(), cache.candidate_ids.data(), 1.0f);
        const int64_t cb_vocab = selector.pred_cb->ne[1];
        for (size_t idx = 0; idx < cache.candidate_ids.size(); ++idx) {
            const int32_t cid = cache.candidate_ids[idx];
            if (cid < 0 || cid >= vocab || cid >= cb_vocab ||
                !std::isfinite(cache.candidate_log_probs[idx])) {
                return false;
            }
        }
    }

    BatchedSelectorGraph * graph = ensure_selector_graph(
        cache, dw, backend, n_lanes, n_cand, K);
    if (!graph) return false;

    cache.predecessor_ids.resize(pred_elems);
    std::copy(
        last_tokens.begin(), last_tokens.end(), cache.predecessor_ids.begin());
    std::copy(
        cache.candidate_ids.begin(), cache.candidate_ids.end(),
        cache.predecessor_ids.begin() + n_lanes);

    cache.stage.set(backend, graph->inp_succ, cache.candidate_ids.data(), 0, succ_in_bytes);
    cache.stage.set(backend, graph->inp_pred, cache.predecessor_ids.data(), 0, pred_in_bytes);
    if (ggml_backend_graph_compute(backend, graph->gf) !=
        GGML_STATUS_SUCCESS) {
        std::fprintf(stderr,
            "dflash2_select_chains_batched: selector compute failed\n");
        return false;
    }

    const float * projected_hidden = static_cast<const float *>(
        cache.stage.get(backend, projection.hproj, 0, hproj_bytes));
    const float * successor_codes = static_cast<const float *>(
        cache.stage.get(backend, graph->succ, 0, succ_out_bytes));
    const float * predecessor_codes = static_cast<const float *>(
        cache.stage.get(backend, graph->pred, 0, pred_out_bytes));
    if (!projected_hidden) {
        cache.projected_hidden.resize(hproj_bytes / sizeof(float));
        ggml_backend_tensor_get_async(
            backend, projection.hproj, cache.projected_hidden.data(), 0, hproj_bytes);
        projected_hidden = cache.projected_hidden.data();
    }
    if (!successor_codes) {
        cache.successor_codes.resize(succ_out_bytes / sizeof(float));
        ggml_backend_tensor_get_async(
            backend, graph->succ, cache.successor_codes.data(), 0, succ_out_bytes);
        successor_codes = cache.successor_codes.data();
    }
    if (!predecessor_codes) {
        cache.predecessor_codes.resize(pred_out_bytes / sizeof(float));
        ggml_backend_tensor_get_async(
            backend, graph->pred, cache.predecessor_codes.data(), 0, pred_out_bytes);
        predecessor_codes = cache.predecessor_codes.data();
    }
    ggml_backend_synchronize(backend);

    draft_tokens.resize((size_t) n_lanes);
    for (int lane = 0; lane < n_lanes; ++lane) {
        draft_tokens[(size_t) lane].resize((size_t) q_len);
        draft_tokens[(size_t) lane][0] = last_tokens[(size_t) lane];
        int predecessor_row = lane;
        for (int depth = 0; depth < n_cand; ++depth) {
            const int position = lane * n_cand + depth;
            const float * predecessor = predecessor_codes +
                (size_t) predecessor_row * (size_t) rank;
            const float * hidden = projected_hidden +
                (size_t) position * (size_t) rank;
            float best_score = -INFINITY;
            int best_candidate = -1;
            for (int candidate = 0; candidate < K; ++candidate) {
                const int candidate_row = position * K + candidate;
                const float * successor = successor_codes +
                    (size_t) candidate_row * (size_t) rank;
                float correction = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    correction +=
                        predecessor[r] * hidden[r] * successor[r];
                }
                const float score =
                    cache.candidate_log_probs[(size_t) candidate_row] +
                    correction;
                if (std::isfinite(score) &&
                    (best_candidate < 0 || score > best_score)) {
                    best_score = score;
                    best_candidate = candidate;
                }
            }
            if (best_candidate < 0) return false;
            const int selected_row = position * K + best_candidate;
            draft_tokens[(size_t) lane][(size_t) depth + 1] =
                cache.candidate_ids[(size_t) selected_row];
            predecessor_row = n_lanes + selected_row;
        }
    }
    return true;
}

}  // namespace

DFlash2BatchSelectorCache::DFlash2BatchSelectorCache() = default;
DFlash2BatchSelectorCache::~DFlash2BatchSelectorCache() = default;
DFlash2BatchSelectorCache::DFlash2BatchSelectorCache(DFlash2BatchSelectorCache &&) noexcept = default;
DFlash2BatchSelectorCache & DFlash2BatchSelectorCache::operator=(DFlash2BatchSelectorCache &&) noexcept = default;

DFlash2BatchSelectorCache::Impl & DFlash2BatchSelectorCache::impl() {
    if (!impl_) impl_ = std::make_unique<Impl>();
    return *impl_;
}

void DFlash2BatchSelectorCache::release() {
    if (impl_) impl_->release();
}

bool dflash2_select_chains_batched_device(
        DFlash2BatchSelectorCache & selector_cache_owner,
        const DraftWeights & dw,
        ggml_backend_t backend,
        ggml_tensor * lm_head,
        const std::vector<ggml_tensor *> & hidden_by_lane,
        int q_len,
        const std::vector<int32_t> & last_tokens,
        std::vector<std::vector<int32_t>> & draft_tokens,
        const LoraWeights * lora,
        float logit_scale,
        float softcap) {
    const int n_lanes = static_cast<int>(hidden_by_lane.size());
    if (!validate_common_inputs(dw, backend, lm_head, n_lanes, q_len, last_tokens)) {
        draft_tokens.clear();
        return false;
    }
    const int n_cand = q_len - 1;
    const int hdim = dw.n_embd;
    for (ggml_tensor * t : hidden_by_lane) {
        if (!t || t->type != GGML_TYPE_F32 ||
            t->ne[0] != hdim || t->ne[1] < q_len || !ggml_is_contiguous(t)) {
            draft_tokens.clear();
            return false;
        }
    }

    const int n_positions = n_lanes * n_cand;
    SelectorCache & cache = selector_cache_owner.impl();
    // Sync invalidation generation once at entry so projection cannot be freed
    // mid-call while finish_batched_selection holds a reference to it.
    cache.sync_generation(dflash2_selector_graph_generation());
    ProjectionGraph * projection = ensure_projection_graph(
        cache, dw, backend, lm_head, n_positions, lora, logit_scale, softcap);
    if (!projection) {
        draft_tokens.clear();
        return false;
    }

    // Copy rows 1..q_len-1 of each real lane straight on-device on `backend`'s
    // stream (no host round-trip, no cross-stream sync, and no view edge back
    // into the draft producer graph).
    const size_t view_mem = ggml_tensor_overhead() * (size_t)(2 * n_lanes + 4);
    if (cache.view_buf.size() < view_mem) {
        cache.view_buf.resize(view_mem);
    }
    ggml_init_params vp{};
    vp.mem_size = cache.view_buf.size();
    vp.mem_buffer = cache.view_buf.data();
    vp.no_alloc = true;
    ggml_context * vctx = ggml_init(vp);
    if (!vctx) {
        draft_tokens.clear();
        return false;
    }

    const size_t row_bytes = (size_t) hdim * sizeof(float);
    const size_t lane_bytes = (size_t) n_cand * row_bytes;
    for (int lane = 0; lane < n_lanes; ++lane) {
        ggml_tensor * src = hidden_by_lane[(size_t) lane];
        ggml_tensor * src_view = ggml_view_2d(
            vctx, src, hdim, n_cand, src->nb[1], src->nb[1]);
        src_view->buffer = src->buffer;
        ggml_tensor * dst_view = ggml_view_2d(
            vctx, projection->inp_hidden, hdim, n_cand,
            projection->inp_hidden->nb[1], (size_t) lane * lane_bytes);
        dst_view->buffer = projection->inp_hidden->buffer;
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);
    }
    ggml_free(vctx);

    if (!finish_batched_selection(
            cache, *projection, dw, backend, lm_head, n_lanes, q_len, last_tokens, draft_tokens)) {
        draft_tokens.clear();
        return false;
    }
    return true;
}

bool dflash2_select_chain_device(
        DFlash2BatchSelectorCache & selector_cache_owner,
        const DraftWeights & dw,
        ggml_backend_t backend,
        ggml_tensor * lm_head,
        ggml_tensor * draft_hidden,
        int q_len,
        int32_t last_tok,
        std::vector<int32_t> & draft_tok,
        const LoraWeights * lora,
        float logit_scale,
        float softcap) {
    if (!draft_hidden) return false;
    SelectorCache & cache = selector_cache_owner.impl();
    cache.single_hidden[0] = draft_hidden;
    cache.single_roots[0] = last_tok;
    if (!dflash2_select_chains_batched_device(
            selector_cache_owner, dw, backend, lm_head,
            cache.single_hidden, q_len, cache.single_roots, cache.single_out, lora,
            logit_scale, softcap) ||
        cache.single_out.size() != 1) {
        return false;
    }
    draft_tok = std::move(cache.single_out[0]);
    return true;
}


bool dflash2_build_tree_device(
        DFlash2BatchSelectorCache & selector_cache_owner,
        const DraftWeights & dw,
        ggml_backend_t backend,
        ggml_tensor * lm_head,
        ggml_tensor * draft_hidden,
        int q_len,
        int32_t last_tok,
        int budget,
        bool chain_seed,
        float score_temp,
        DDTree & out_tree,
        const LoraWeights * lora,
        float logit_scale,
        float softcap,
        const std::vector<int32_t> * suffix_chain,
        int suffix_match_len,
        const ZeDraftCtx * ze) {
    out_tree = DDTree{};
    if (!draft_hidden || !lm_head || !backend || q_len < 2 || budget <= 0) return false;
#if !defined(LUCE_HAVE_DRAFT_TOPK)
    (void)selector_cache_owner; (void)dw; (void)last_tok; (void)chain_seed;
    (void)score_temp; (void)lora; (void)logit_scale; (void)softcap;
    (void)suffix_chain; (void)suffix_match_len; (void)ze;
    return false;
#else
    const DraftSelectorWeights & sel = dw.selector;
    if (!sel.enabled || !sel.hproj || !sel.pred_cb || !sel.succ_cb) return false;
    const int n_cand = q_len - 1;
    const int K = std::min(16, std::max(1, sel.top_k));
    if (!geometric_draft_topk_cuda_supports_k(K)) return false;

    auto map_dt = [](ggml_type t, DFlash2CodebookDtype & out_dt) -> bool {
        switch (t) {
            case GGML_TYPE_F32:  out_dt = DFlash2CodebookDtype::F32;  return true;
            case GGML_TYPE_F16:  out_dt = DFlash2CodebookDtype::F16;  return true;
            case GGML_TYPE_BF16: out_dt = DFlash2CodebookDtype::BF16; return true;
            default: return false;
        }
    };
    DFlash2CodebookDtype pred_dt{}, succ_dt{};
    if (!map_dt(sel.pred_cb->type, pred_dt) || !map_dt(sel.succ_cb->type, succ_dt)) return false;

    SelectorCache & cache = selector_cache_owner.impl();
    cache.sync_generation(dflash2_selector_graph_generation());
    ProjectionGraph * projection = ensure_projection_graph(
        cache, dw, backend, lm_head, n_cand, lora, logit_scale, softcap);
    if (!projection || !projection->logits || !projection->hproj) return false;

    const int hdim = dw.n_embd;
    const size_t view_mem = ggml_tensor_overhead() * 8;
    if (cache.view_buf.size() < view_mem) cache.view_buf.resize(view_mem);
    ggml_init_params vp{};
    vp.mem_size = cache.view_buf.size();
    vp.mem_buffer = cache.view_buf.data();
    vp.no_alloc = true;
    ggml_context * vctx = ggml_init(vp);
    if (!vctx) return false;
    ggml_tensor * src_view = ggml_view_2d(vctx, draft_hidden, hdim, n_cand,
                                          draft_hidden->nb[1], draft_hidden->nb[1]);
    src_view->buffer = draft_hidden->buffer;
    ggml_tensor * dst_view = ggml_view_2d(vctx, projection->inp_hidden, hdim, n_cand,
                                          projection->inp_hidden->nb[1], 0);
    dst_view->buffer = projection->inp_hidden->buffer;
    ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);
    ggml_free(vctx);

    {
        static const bool no_graphs = std::getenv("LUCE_MUSE_NO_GRAPHS") != nullptr;
        ScopedCudaGraphOverrides pscope(
            /*disable_graphs=*/no_graphs, 0, /*skip_property_check=*/!no_graphs);
        if (ggml_backend_graph_compute(backend, projection->gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
    }

    const int vocab = (int) lm_head->ne[1];
    const int cb_vocab = (int) sel.pred_cb->ne[1];
    const int rank = (int) sel.hproj->ne[1];
    std::vector<int32_t> ids((size_t)n_cand * (size_t)K);
    std::vector<float> root_lp((size_t)K);
    std::vector<float> cond_lp((size_t)(n_cand > 1 ? (n_cand - 1) : 0) * (size_t)K * (size_t)K);
    void * stream = ggml_backend_cuda_enter_stream(backend);
    if (!geometric_extract_dflash2_tree_scores_cuda(
            projection->logits->data,
            projection->hproj->data,
            sel.pred_cb->data,
            sel.succ_cb->data,
            pred_dt, succ_dt,
            q_len, vocab, cb_vocab, rank, K,
            last_tok, /*logit_temp=*/1.0f, score_temp,
            ids.data(), root_lp.data(), cond_lp.data(), stream)) {
        return false;
    }

    bool suffix_depth1_in_topk = false;
    if (suffix_chain && !suffix_chain->empty()) {
        const int32_t s0 = (*suffix_chain)[0];
        for (int k = 0; k < K; ++k) {
            if (ids[(size_t)k] == s0) { suffix_depth1_in_topk = true; break; }
        }
    }
    const bool use_suffix = suffix_chain && !suffix_chain->empty() &&
        (suffix_match_len >= 4 || (suffix_match_len == 3 && suffix_depth1_in_topk));
    const float suffix_lp = (suffix_match_len >= 8) ? -0.02f
                          : (suffix_match_len >= 5) ? -0.10f
                          : (suffix_match_len == 4) ? -0.22f
                                                    : -0.35f;

    std::vector<std::pair<float, int32_t>> tmp((size_t)K);
    auto cb = [&](const std::vector<int32_t> & prefix, int next_depth,
                  std::vector<float> & out_lp, std::vector<int32_t> & out_ids) -> bool {
        const int pos = next_depth - 1;
        if (pos < 0 || pos >= n_cand) return false;
        const float * row_lp = root_lp.data();
        if (pos > 0) {
            if (prefix.empty()) return false;
            const int32_t ptok = prefix.back();
            int p_idx = 0;
            for (int j = 0; j < K; ++j) {
                if (ids[(size_t)(pos - 1) * K + j] == ptok) { p_idx = j; break; }
            }
            row_lp = cond_lp.data() + ((size_t)(pos - 1) * K + p_idx) * K;
        }
        for (int k = 0; k < K; ++k) {
            tmp[(size_t)k] = { row_lp[k], ids[(size_t)pos * K + k] };
        }
        if (use_suffix && pos < (int)suffix_chain->size() && (int)prefix.size() == pos) {
            bool pfx_match = true;
            for (int i = 0; i < pos; ++i) {
                if (prefix[(size_t)i] != (*suffix_chain)[(size_t)i]) { pfx_match = false; break; }
            }
            if (pfx_match) {
                const int32_t stok = (*suffix_chain)[(size_t)pos];
                int found = -1;
                int min_k = 0;
                for (int k = 0; k < K; ++k) {
                    if (tmp[(size_t)k].second == stok) { found = k; break; }
                    if (tmp[(size_t)k].first < tmp[(size_t)min_k].first) min_k = k;
                }
                if (found >= 0) {
                    tmp[(size_t)found].first = std::max(tmp[(size_t)found].first, suffix_lp);
                } else if (suffix_match_len >= 4) {
                    tmp[(size_t)min_k] = { suffix_lp, stok };
                }
            }
        }
        if (ze && ze->active()) {
            ze_transform_draft_log_probs(
                tmp, ze->seed, ze->base_pos + static_cast<uint64_t>(next_depth), ze->beta);
        }
        std::sort(tmp.begin(), tmp.end(),
                  [](const auto & a, const auto & b) { return a.first > b.first; });
        out_lp.resize((size_t)K);
        out_ids.resize((size_t)K);
        for (int k = 0; k < K; ++k) {
            out_lp[(size_t)k]  = tmp[(size_t)k].first;
            out_ids[(size_t)k] = tmp[(size_t)k].second;
        }
        return true;
    };

    out_tree = build_ddtree_conditional(cb, n_cand, K, budget, chain_seed);
    return out_tree.n_nodes > 0;
#endif
}

}  // namespace luce::common

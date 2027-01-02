#include "qwen4exp_backend.h"
#include "qwen4exp_chunk.h"
#include "qwen4exp_fit_policy.h"
#include "qwen4exp_graph.h"
#include "qwen4exp_recall.h"
#include "qwen35/qwen35_image_request.h"

#include "common/batching/moe_batch_policy.h"
#include "common/moe_hybrid_routing_stats.h"
#include "common/parallel_upload.h"
#include "common/peer_access.h"
#include "common/sampler.h"
#ifdef LUCE_HAVE_GPU_SAMPLER
#include "common/geometric_sampler_cuda.h"
#endif
#include "common/snapshot_backend.h"
#include "pflash/pflash_window.h"

#include "ggml-cuda.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <unordered_set>
#include <vector>

namespace luce::common {

// Prompt lookup (common/prompt_lookup.h) beside the adaptive MTP, in the single-slot loop and the multi-slot engine.
// Burn-in kill switch: LUCE_QWEN4EXP_LOOKUP=0.
static bool prompt_lookup_on() {
    static const bool on = [] {
        const char * e = std::getenv("LUCE_QWEN4EXP_LOOKUP");
        return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    return on;
}

// The expert device's read-ahead of each split layer's picks (qwen4exp_graph.cpp, kReadAheadPicks): per split layer,
// the router rows of the experts the target's slots do not hold at start, as Q8_0 [n_embd, n_cold], and their expert
// ids, on the expert device. A layer without them (or a failed allocation) only loses the read-ahead: the output does
// not depend on it.
static void load_qwen4exp_read_ahead(Qwen4ExpWeights & w) {
    // Static (no-hot) read-ahead routers live in w.static_ahead_derived and
    // survive target-only release/reinstate without rebuilding on hip:1.
    if (!w.hot && !w.static_ahead_router.empty()) {
        w.ahead_router = w.static_ahead_router;
        w.ahead_ids = w.static_ahead_ids;
        return;
    }
    // If switching from no-hot to hot experts, release the static copy so
    // alternating cycles never leak or retain duplicate router blocks.
    if (w.hot && !w.static_ahead_router.empty()) {
        w.static_ahead_router.clear();
        w.static_ahead_ids.clear();
        w.static_ahead_derived.free();
    }
    const int64_t qk = ggml_blck_size(GGML_TYPE_Q8_0);
    std::vector<std::vector<int32_t>> cold_ids((size_t) w.n_layer);
    for (int il = 0; il < w.n_layer; ++il) {
        const Qwen4ExpLayer & L = w.layers[(size_t) il];
        const ggml_tensor * R = L.ffn_gate_inp;
        if (!w.on_expert_device(L.ffn_gate_exps) || !R || R->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(R) || R->ne[0] != w.n_embd || R->ne[1] != w.n_expert || w.n_embd % qk != 0) continue;
        std::vector<uint8_t> held((size_t) w.n_expert, 0);
        if (w.hot) for (int32_t e : w.hot->initial[(size_t) il]) held[(size_t) e] = 1;
        for (int e = 0; e < w.n_expert; ++e) if (!held[(size_t) e]) cold_ids[(size_t) il].push_back(e);
    }
    w.ahead_router.assign((size_t) w.n_layer, nullptr);
    w.ahead_ids.assign((size_t) w.n_layer, nullptr);
    const bool persistent_on_expert = (w.hot == nullptr);
    Qwen4ExpDerived & owner = persistent_on_expert ? w.static_ahead_derived : w.derived;
    ggml_context * ctx = owner.open(2 * (size_t) w.n_layer);
    for (int il = 0; ctx && il < w.n_layer; ++il) {
        const int64_t n_cold = (int64_t) cold_ids[(size_t) il].size();
        if (n_cold == 0) continue;
        w.ahead_router[(size_t) il] = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, w.n_embd, n_cold);
        w.ahead_ids[(size_t) il] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_cold);
    }
    if (!ctx || !owner.commit(w.expert_backend)) {
        w.ahead_router.clear();
        w.ahead_ids.clear();
        std::fprintf(stderr, "[qwen4exp] read-ahead: allocation failed, off\n");
        return;
    }
    // Fetch, quantize in parallel, and upload in bounded layer batches (8 layers
    // at a time) so peak host RAM stays small instead of retaining every F32
    // router simultaneously.
    std::vector<int> active_layers;
    active_layers.reserve((size_t) w.n_layer);
    for (int il = 0; il < w.n_layer; ++il) {
        if (w.ahead_router[(size_t) il]) active_layers.push_back(il);
    }
    const size_t full_elems = (size_t) w.n_embd * (size_t) w.n_expert;
    constexpr size_t kBatchLayers = 8;
    size_t bytes = 0;
    bool upload_ok = true;
    for (size_t b0 = 0; b0 < active_layers.size() && upload_ok; b0 += kBatchLayers) {
        const size_t b_cnt = std::min(kBatchLayers, active_layers.size() - b0);
        std::vector<std::vector<float>> raw_routers(b_cnt);
        std::vector<std::vector<uint8_t>> q_routers(b_cnt);
        for (size_t k = 0; k < b_cnt; ++k) {
            const int il = active_layers[b0 + k];
            raw_routers[k].resize(full_elems);
            ggml_backend_tensor_get(w.layers[(size_t) il].ffn_gate_inp, raw_routers[k].data(), 0,
                                    full_elems * sizeof(float));
            q_routers[k].resize(ggml_nbytes(w.ahead_router[(size_t) il]));
        }
        std::atomic<size_t> next{0};
        const int n = std::min<int>((int) b_cnt,
                                    std::clamp((int) std::thread::hardware_concurrency(), 1, 16));
        PinnedUploadPipeline::instance().run_workers(n, [&](int) {
            std::vector<float> rows;
            for (size_t k; (k = next.fetch_add(1)) < b_cnt;) {
                const int il = active_layers[b0 + k];
                const std::vector<int32_t> & ids = cold_ids[(size_t) il];
                rows.resize(ids.size() * (size_t) w.n_embd);
                for (size_t j = 0; j < ids.size(); ++j) {
                    std::memcpy(rows.data() + j * (size_t) w.n_embd,
                                raw_routers[k].data() + (size_t) ids[j] * (size_t) w.n_embd,
                                (size_t) w.n_embd * sizeof(float));
                }
                ggml_quantize_chunk(GGML_TYPE_Q8_0, rows.data(), q_routers[k].data(), 0,
                                    (int64_t) ids.size(), w.n_embd, nullptr);
            }
        });
        raw_routers.clear();
        std::vector<UploadPiece> pieces;
        pieces.reserve(b_cnt * 2);
        for (size_t k = 0; k < b_cnt; ++k) {
            const int il = active_layers[b0 + k];
            const std::vector<int32_t> & ids = cold_ids[(size_t) il];
            append_upload_pieces(pieces, w.ahead_router[(size_t) il], q_routers[k].data(), q_routers[k].size());
            append_upload_pieces(pieces, w.ahead_ids[(size_t) il],
                                 reinterpret_cast<const uint8_t *>(ids.data()), ids.size() * sizeof(int32_t));
            bytes += q_routers[k].size() + ids.size() * sizeof(int32_t);
        }
        upload_pieces(pieces, 0, &upload_ok);
    }
    if (!upload_ok) {
        w.ahead_router.clear();
        w.ahead_ids.clear();
        if (persistent_on_expert) w.static_ahead_derived.free();
        std::fprintf(stderr, "[qwen4exp] read-ahead: GPU upload failed, off\n");
        return;
    }
    if (persistent_on_expert) {
        w.static_ahead_router = w.ahead_router;
        w.static_ahead_ids = w.ahead_ids;
    }
    std::fprintf(stderr, "[qwen4exp] read-ahead: routers of %zu layers on the expert device (%.1f MiB)\n",
                 active_layers.size(), bytes / 1048576.0);
}

// Split mode: the LM head's last rows on the expert device, which computes their logits while the target computes
// the others (qwen4exp_graph.cpp, build_lm_head). The verify head (248320 Q8_0 rows) is the round's largest matrix
// and the expert device idles meanwhile. Both GPUs run those products on the RDNA4 Q8_0 matvec
// (ggml_backend_cuda_mul_mat_rdna4_rows), so every logit keeps the bits of the target's single product; without
// that kernel on both, or without room for the rows, the target computes them all.
// The expert device's share. The Strix streams Q8_0 rows at ~230 GB/s against the R9700's ~640, which alone would
// balance at ~26%, but its part also pays the hop in, its wake and the logits back. Measured on an R9700 + Ryzen AI
// Max+ PRO 495 (split decode, same text at every share): 10% +0.14%, 15% +0.39%, 20% +0.54%, 25% +0.05%, 30% -0.6%.
static constexpr int kLmHeadTailPercent = 20;

static void load_qwen4exp_output_tail(Qwen4ExpWeights & w, ggml_backend_t target) {
    // Already resident on the expert device across target-only release/reinstate,
    // or unused when an active LoRA adapts output.weight on the target GPU.
    if (w.output_tail || (w.lora && w.lora->has(w.output))) return;
    const ggml_tensor * out = w.output;
    const bool type_ok = out && (out->type == GGML_TYPE_Q8_0 || (w.replica_split && out->type == GGML_TYPE_Q6_K));
    if (!w.expert_backend || (!w.experts_offloaded() && !w.replica_split) || !type_ok || !ggml_is_contiguous(out) ||
        out->ne[2] != 1 || out->ne[3] != 1 ||
        !ggml_backend_cuda_rdna4_rows_device(ggml_backend_cuda_get_device_id(target)) ||
        !ggml_backend_cuda_rdna4_rows_device(ggml_backend_cuda_get_device_id(w.expert_backend))) return;
    const int64_t rows = out->ne[1], tail = rows * kLmHeadTailPercent / 100;
    if (tail <= 0 || tail >= rows) return;
    ggml_context * ctx = w.expert_derived.open(1);
    ggml_tensor * t = ctx ? ggml_new_tensor_2d(ctx, out->type, out->ne[0], tail) : nullptr;
    if (!t || !w.expert_derived.commit(w.expert_backend)) {
        std::fprintf(stderr, "[qwen4exp] LM head: no room for its last rows on the expert device\n");
        return;
    }
    std::vector<uint8_t> bytes(ggml_nbytes(t));   // through the host: the two GPUs need not reach each other
    ggml_backend_tensor_get(out, bytes.data(), (size_t) (rows - tail) * out->nb[1], bytes.size());
    std::vector<UploadPiece> pieces;
    append_upload_pieces(pieces, t, bytes.data(), bytes.size());
    bool tail_ok = true;
    upload_pieces(pieces, 0, &tail_ok);
    if (!tail_ok) {
        w.expert_derived.free();
        std::fprintf(stderr, "[qwen4exp] LM head: GPU upload failed for tail rows\n");
        return;
    }
    w.output_tail = t;
    std::fprintf(stderr, "[qwen4exp] LM head: rows %lld..%lld of %lld on the expert device (%.1f MiB)\n",
                 (long long) (rows - tail), (long long) rows - 1, (long long) rows, bytes.size() / 1048576.0);
}

// Split mode: hot expert slots for `budget` bytes on the target (Qwen4ExpHotSet), started from the routing-stats CSV
// when one is given, and the expert device's read-ahead.
static bool load_qwen4exp_hot_experts(ggml_backend_t backend, Qwen4ExpWeights & w, const MoeHybridRoutingStats * stats,
                                      uint64_t budget) {
    if (budget > 0) {
        auto hot = std::make_unique<Qwen4ExpHotSet>();
        if (hot->init(backend, w, budget, stats)) {
            w.hot = std::move(hot);
        } else {
            std::fprintf(stderr, "[qwen4exp] hot experts: no room for a slot per layer (%.2f GiB)\n",
                         (double) budget / (1ull << 30));
        }
    }
    load_qwen4exp_read_ahead(w);
    return true;
}

// Split mode: the last `layers` full-attention layers run their attention on the expert device, beside their cache
// rows (Qwen4ExpCache::remote_layers), so their projection, norm and indexer weights move there into
// w.expert_derived (surviving target-only release/reinstate). Layers moved before stay; the target's copies stay
// in its weights buffer.
static bool move_qwen4exp_attention(Qwen4ExpWeights & w, int layers) {
    const ggml_backend_buffer_type_t expert = ggml_backend_get_default_buffer_type(w.expert_backend);
    std::vector<ggml_tensor **> fields;
    for (int il = w.n_layer - 1; il >= 0 && layers > 0; --il) {
        Qwen4ExpLayer & L = w.layers[(size_t) il];
        if (!L.is_full_attention) continue;
        --layers;
        for (ggml_tensor ** f : {&L.wq, &L.wk, &L.wv, &L.wo, &L.q_norm, &L.k_norm,
                                 &L.indexer_q_proj, &L.indexer_k_proj, &L.indexer_q_norm, &L.indexer_k_norm}) {
            if (*f && ggml_backend_buffer_get_type((*f)->buffer) != expert) fields.push_back(f);
        }
    }
    if (fields.empty()) return true;
    ggml_context * ctx = w.expert_derived.open(fields.size());
    std::vector<ggml_tensor *> moved;
    for (ggml_tensor ** f : fields) moved.push_back(ctx ? ggml_dup_tensor(ctx, *f) : nullptr);
    if (!ctx || !w.expert_derived.commit(w.expert_backend)) return false;
    std::vector<std::vector<uint8_t>> buffers(fields.size());
    std::vector<UploadPiece> pieces;
    pieces.reserve(fields.size());
    for (size_t i = 0; i < fields.size(); ++i) {   // through the host: the two GPUs need not reach each other
        buffers[i].resize(ggml_nbytes(*fields[i]));
        ggml_backend_tensor_get(*fields[i], buffers[i].data(), 0, buffers[i].size());
        append_upload_pieces(pieces, moved[i], buffers[i].data(), buffers[i].size());
    }
    bool upload_ok = true;
    upload_pieces(pieces, 0, &upload_ok);
    if (!upload_ok) return false;
    for (size_t i = 0; i < fields.size(); ++i) {
        *fields[i] = moved[i];
    }
    return true;
}

// Free memory on a device. The generic UMA query substitutes MemAvailable; retain the HIP/GTT limit too.
static size_t qwen4exp_free_memory(ggml_backend_t backend) {
    size_t free_device = 0, total = 0, free_host = 0;
    ggml_backend_cuda_get_device_memory(ggml_backend_cuda_get_device_id(backend), &free_device, &total);
    ggml_backend_dev_memory(ggml_backend_get_device(backend), &free_host, &total);
    return std::min(free_device, free_host);
}

int qwen4exp_select_chunk(ggml_backend_t backend, const Qwen4ExpWeights & w,
        Qwen4ExpCache & cache, int slots, int resident_slots, size_t * snapshot_budget, Qwen4ExpChunkPlan * plan,
        size_t snapshot_keep, size_t reserved, int restore_spacing, size_t * chosen_required_out) {
    if (slots < 1 || resident_slots < 1 || resident_slots > slots) return 0;
    const size_t free_now = qwen4exp_free_memory(backend);
    const size_t reserve_deficit = reserved > free_now ? reserved - free_now : 0;
    const size_t available = free_now > reserved ? free_now - reserved : 0;
    size_t shadow = 0, shadow_tmp = 0;
    if (w.gfx1151) {
        auto count_shadow = [&](ggml_context * ctx) {
            for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
                if (t->buffer && t->ne[2] == 1 && t->ne[3] == 1 && t->ne[1] <= 32768 &&
                    (t->type == GGML_TYPE_IQ4_NL || t->type == GGML_TYPE_Q6_K || t->type == GGML_TYPE_Q5_K)) {
                    const size_t bytes = (size_t) ggml_nelements(t) * 2;
                    shadow += bytes;
                    if (t->type == GGML_TYPE_Q5_K) shadow_tmp = std::max(shadow_tmp, bytes);
                }
            }
        };
        count_shadow(w.ctx);
        for (auto * ctx : w.extra_meta_ctxs) count_shadow(ctx);
    }
    const size_t state = ggml_backend_buffer_get_size(cache.buf);
    // The other concurrency slots' caches carry the MTP draft layer and the rollback rows of a batched verify
    // (kQwen4ExpBatchedVerifyRows), so each reserves the trunk part of this cache's buffer, the draft K/V and that
    // many of its rollback rows.
    size_t draft_kv = 0, rollback = 0;
    for (const ggml_tensor * t : {cache.mtp_k, cache.mtp_v, cache.mtp_prev_hidden, cache.mtp_chain_hidden,
                                  cache.mtp_chain_ids}) {
        if (t) draft_kv += ggml_nbytes(t);
    }
    if (cache.spec_ple) rollback += ggml_nbytes(cache.spec_ple);
    for (const ggml_tensor * t : cache.spec_conv) rollback += ggml_nbytes(t);
    const size_t mtp_state = draft_kv + rollback;
    const bool mtp = qwen4exp_verify_supported(cache);
    size_t dev_free = 0, dev_total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend), &dev_free, &dev_total);
    const int max_all_slot_mtp = MoeSpecBufferPolicy::all_slot_mtp_ceiling(
        dev_total, kQwen4ExpMaxBatchedSlots);
    const bool slot_mtp = mtp && MoeSpecBufferPolicy::slot_keeps_mtp(1, slots, max_all_slot_mtp);
    const int verify_rows = std::min(kQwen4ExpBatchedVerifyRows, cache.mtp_draft + 1);
    const size_t slot_state = (state > mtp_state ? state - mtp_state : 0) +
        (slot_mtp ? draft_kv + rollback / (size_t) (cache.mtp_draft + 1) * (size_t) verify_rows : 0);
    const int ratio = w.compress_ratios.empty() ? 1 : std::max(1, *std::max_element(w.compress_ratios.begin(), w.compress_ratios.end()));
    const int dense_end = std::min(cache.max_ctx, w.indexer_top_k + ratio - 1);
    size_t decode = 0, verify = 0, draft = 0, runtime_scratch = 0, runtime_host = 0;
    // Each verify width retains its own graph allocation; their metadata arenas stay mostly untouched.
    // So does each MTP draft graph: rank 0 per catch-up width, and every later rank (sized as width 1).
    std::array<size_t, QWEN4EXP_MTP_MAX_VERIFY + 1> verify_width{}, draft_width{};
    size_t verify_arena = 0;
    auto retain = [&](const Qwen4ExpGraphMemory & m, size_t & resident) {
        if (m.graph == SIZE_MAX) return false;
        resident = std::max(resident, m.graph + m.metadata);
        runtime_scratch = std::max(runtime_scratch, m.scratch);
        runtime_host = std::max(runtime_host, m.host);
        return true;
    };
    // Resident caches (including MTP KV + rollback snapshots) and weights are
    // already deducted from free memory. Reserve all retained graph allocators,
    // including the hidden-output trunk and every admitted catch-up/verify width.
    for (const int end : {dense_end, std::min(cache.max_ctx, dense_end + cache.mtp_draft + 1), cache.max_ctx}) {
        if (!retain(qwen4exp_graph_memory(backend, w, cache, 1, end - 1), decode)) return 0;
        if (mtp) for (int n = 1; n <= cache.mtp_draft + 1 && n <= end; ++n) {
            const Qwen4ExpGraphMemory d = qwen4exp_mtp_graph_memory(backend, w, cache, n, end - n);
            size_t resident = 0;
            if (!retain(d, resident)) return 0;
            draft_width[n] = std::max(draft_width[n], d.graph + d.metadata);
            if (n > 1) {
                const Qwen4ExpGraphMemory m = qwen4exp_graph_memory(backend, w, cache, n, end - n, true);
                if (!retain(m, resident)) return 0;
                verify_width[n] = std::max(verify_width[n], m.graph);
                verify_arena = std::max(verify_arena, m.metadata);
            }
        }
    }
    verify = verify_arena;
    for (const size_t bytes : verify_width) verify += bytes;
    for (const size_t bytes : draft_width) draft += bytes;
    draft += (size_t) cache.mtp_draft * draft_width[1];
    // Every other slot's own draft graphs: rank 0 per catch-up width up to a batched verify's, and its later ranks.
    // Above 4 concurrent slots, only slot 0 keeps MTP (saving ~8+ GiB of R9700 VRAM at 256K context).
    size_t slot_draft = 0;
    if (slot_mtp) {
        for (int n = 1; n <= verify_rows; ++n) slot_draft += draft_width[n];
        slot_draft += (size_t) (verify_rows - 1) * draft_width[1];
    }
    // A multi-slot engine also keeps its batched decode graph resident: plan its widest
    // shapes, every slot at the end of the dense span, and at the end of the context.
    size_t batched = 0;
    if (slots > 1) {
        const bool qsa_rows = w.qsa && !cache.kvflash;   // a KVFlash pool attends densely
        const int dense_last = (qsa_rows ? dense_end : cache.max_ctx) - 1;
        for (const bool qsa : {false, true}) {
            if (qsa && !qsa_rows) continue;
            const Qwen4ExpGraphMemory m = qwen4exp_batched_graph_memory(
                backend, w, cache, slots, qsa ? cache.max_ctx - 1 : dense_last, qsa);
            size_t resident = 0;
            if (!retain(m, resident)) return 0;
            batched = std::max(batched, resident);
        }
        // And the batched verify graph, at the same two shapes.
        size_t batched_verify = 0;
        for (const bool qsa : {false, true}) {
            if (!slot_mtp || (qsa && !qsa_rows)) continue;
            const int end = qsa ? cache.max_ctx : dense_last + 1;
            const Qwen4ExpGraphMemory m = qwen4exp_batched_verify_graph_memory(
                backend, w, cache, slots, verify_rows, std::max(0, end - verify_rows));
            size_t resident = 0;
            if (!retain(m, resident)) return 0;
            batched_verify = std::max(batched_verify, resident);
        }
        const int verify_ws_cap = MoeSpecBufferPolicy::verify_workspace_cache_cap(dev_total, slots);
        batched += (size_t) verify_ws_cap * batched_verify;
        // And the batched draft's later ranks (qwen4exp_mtp_draft_slots: ranks 1 .. verify_rows - 2), each a graph of
        // every slot's row, attending over the widest draft K/V span.
        if (slot_mtp && verify_rows > 2) {
            const Qwen4ExpGraphMemory m = qwen4exp_mtp_rank_slots_graph_memory(backend, w, cache, slots,
                                                                                cache.max_ctx - 1);
            size_t resident = 0;
            if (!retain(m, resident)) return 0;
            batched += (size_t) (verify_rows - 2) * resident;
        }
    }
    // The decode workspaces stay resident while the next prompt prefills.
    const size_t fixed = (slots - resident_slots) * slot_state + (slots - 1) * slot_draft + shadow + shadow_tmp +
                         slots * decode + verify + draft + batched;
    std::fprintf(stderr, "[qwen4exp] chunk-runtime mtp=%d decode=%zu verify=%zu draft=%zu batched=%zu scratch=%zu host=%zu\n",
        (int) mtp, decode, verify, draft, batched, runtime_scratch, runtime_host);
    // The largest chunk. Concurrent serving prefills in fixed granules (see Qwen4ExpBatchEngine): on one GPU a
    // 2048-row granule halves a live stream's stall behind a long prompt for about 3% of prompt throughput; with the
    // experts on a second GPU it would cost 12%, so that placement keeps one pipeline stream's rows. Split mode: the
    // expert device's MoE id helper bounds a chunk (hot experts only take the memory the largest chunk leaves).
    const int max_rows = std::min(qwen4exp_max_forward_rows(cache),
        slots > 1 ? (w.experts_offloaded()
                     ? kQwen4ExpPipelineStreamRows : kQwen4ExpConcurrentGranule)
                  : !w.expert_backend ? kQwen4ExpMaxChunk : kQwen4ExpSplitMaxChunk);
    struct Plan { size_t graph = 0, ring = 0, host = 0, scratch = 0; };
    std::vector<std::pair<int, Plan>> plans;   // one per probed chunk size
    std::unordered_map<int, size_t> probed_workspace;
    auto chunk_workspace = [&](int n) {
        auto cached = probed_workspace.find(n);
        if (cached != probed_workspace.end()) return cached->second;
        size_t graph = 0, inputs = 0, mask = 0, host = runtime_host, scratch = runtime_scratch;
        // End-of-context QSA workspace, and the largest dense span before QSA.
        // Include an unaligned context tail, which can fall back to dense FA.
        auto measure = [&](int rows, int end) {
            if (rows <= 0 || end <= 0) return true;
            rows = std::min(rows, end);
            const auto m = qwen4exp_graph_memory(backend, w, cache, rows, end - rows);
            if (m.graph == SIZE_MAX) return false;
            graph = std::max(graph, m.graph + m.metadata);
            inputs = std::max(inputs, m.inputs);
            mask = std::max(mask, m.mask);
            // m.host: two chunks' host inputs, the running chunk's and its lookahead's. With concurrent slots the
            // batch engine can also hold every other slot's finished lookahead (Qwen4ExpBatchEngine::prompt_inputs).
            host = std::max(host, slots > 1 ? m.host / 2 * (size_t) (slots + 1) : m.host);
            scratch = std::max(scratch, m.scratch);
            return true;
        };
        for (const int end : {n, dense_end, std::min(cache.max_ctx, dense_end + n),
                             cache.max_ctx - cache.max_ctx % ratio, cache.max_ctx}) {
            if (!measure(n, end)) return SIZE_MAX;
        }
        // Partial final chunks can cross the MMB (512) or packed QSA (128)
        // dispatch floors. Their F32 buffers/masks can outgrow the full chunk.
        for (const int tail : {511, 127, 1}) {
            if (tail < n && !measure(tail, cache.max_ctx)) return SIZE_MAX;
        }
        const size_t workspace = graph + slots * (inputs + mask) + host + scratch;
        probed_workspace[n] = workspace;
        std::fprintf(stderr, "[qwen4exp] chunk-plan rows=%d graph=%zu ring=%zu host=%zu scratch=%zu required=%zu available=%zu\n",
            n, graph, slots * (inputs + mask), host, scratch, fixed + workspace, available);
        return workspace;
    };
    const int floor_rows = w.experts_offloaded() ? kQwen4ExpSplitChunkFloor
                          : (slots > 1 ? kQwen4ExpConcurrentGranule : 1024);
    const int check_floor = (plan && plan->rows > 0) ? std::min(floor_rows, plan->rows) : floor_rows;
    if (plan) {
        const size_t floor = chunk_workspace(std::min({check_floor, max_rows, cache.max_ctx}));
        plan->available = available;
        if (floor == SIZE_MAX) {
            plan->required = SIZE_MAX;
        } else {
            const size_t base_req = fixed + floor + available / 10;
            plan->required = base_req > SIZE_MAX - reserve_deficit
                ? SIZE_MAX
                : base_req + reserve_deficit;
        }
        // Every slot's context-proportional attention/indexer rows on the target;
        // under KVFlash, attn_k/attn_v are fixed at the pool size and do not shrink
        // with max_ctx. Count MTP rows across all slots that carry MTP.
        size_t rows = 0, layer = 0;
        for (const auto * group : {&cache.attn_k, &cache.attn_v, &cache.indexer_raw, &cache.indexer_k}) {
            const bool fixed_pool_tensor =
                cache.kvflash != nullptr && (group == &cache.attn_k || group == &cache.attn_v);
            if (!fixed_pool_tensor) {
                for (const ggml_tensor * t : *group) if (t && t->buffer == cache.buf) rows += ggml_nbytes(t);
            }
            if (!group->empty() && group->front()) layer += ggml_nbytes(group->front());
        }
        const size_t mtp_rows_one = (cache.mtp_k ? ggml_nbytes(cache.mtp_k) : 0) + (cache.mtp_v ? ggml_nbytes(cache.mtp_v) : 0);
        const size_t mtp_rows = (slot_mtp ? (size_t) slots : 1u) * mtp_rows_one;
        plan->position_bytes = ((size_t) slots * rows + mtp_rows) / cache.max_ctx + 1;
        plan->layer_bytes = (size_t) slots * layer;
        if (plan->required > available) return 0;   // the context fit moves on without searching smaller chunks
    }
    const auto restore_point_spacing = [restore_spacing] { return restore_spacing; };
    const size_t min_snapshot = snapshot_budget
        ? qwen4exp_snapshot_bytes(
              backend, cache,
              std::min(cache.max_ctx, restore_point_spacing()))
        : 0;
    const int reserved_rows = !snapshot_budget ? check_floor
        : qwen4exp_reserved_rows(cache.max_ctx, available, fixed, chunk_workspace, check_floor,
                                 std::min(kQwen4ExpPreferredChunk, max_rows), std::min(*snapshot_budget, snapshot_keep));
    const int chunk = qwen4exp_fit_chunk(cache.max_ctx, available, fixed, chunk_workspace, snapshot_budget,
                                         reserved_rows, max_rows, min_snapshot);
    if (plan && chunk > 0) {
        const size_t workspace = chunk_workspace(plan->rows > 0 ? plan->rows : chunk);
        plan->chunk_bytes = workspace == SIZE_MAX ? SIZE_MAX
                          : fixed + (snapshot_budget ? *snapshot_budget : 0) + workspace;
    }
    if (chosen_required_out) {
        *chosen_required_out = 0;
        if (chunk > 0) {
            const size_t ws = chunk_workspace(chunk);
            if (ws != SIZE_MAX) *chosen_required_out = fixed + (snapshot_budget ? *snapshot_budget : 0) + ws;
        }
    }
    std::fprintf(stderr, "[qwen4exp] chunk-auto ctx=%d slots=%d resident=%d chunk=%d state=%zu fixed=%zu available=%zu headroom=%zu\n",
        cache.max_ctx, slots, resident_slots, chunk, state,
        fixed + (snapshot_budget ? *snapshot_budget : 0), available, available / 10);
    return chunk;
}

Qwen4ExpBackend::Qwen4ExpBackend(Qwen4ExpBackendConfig cfg)
    : cfg_(std::move(cfg)) {}

Qwen4ExpBackend::~Qwen4ExpBackend() {
    shutdown();
}

bool Qwen4ExpBackend::init() {
    if (cfg_.verify_width < 0 || cfg_.verify_width > QWEN4EXP_MTP_MAX_VERIFY) {
        std::fprintf(stderr, "[qwen4exp] --verify-width must be 0..%d\n", QWEN4EXP_MTP_MAX_VERIFY);
        return false;
    }
    if (cfg_.max_concurrency < 1 || cfg_.max_concurrency > kQwen4ExpMaxBatchedSlots) {
        std::fprintf(stderr, "[qwen4exp] --max-concurrency must be between 1 and %d\n", kQwen4ExpMaxBatchedSlots);
        return false;
    }
    const ggml_type req_k = cfg_.cache_type_k != GGML_TYPE_COUNT ? cfg_.cache_type_k : cfg_.cache_type_v;
    const ggml_type req_v = cfg_.cache_type_v != GGML_TYPE_COUNT ? cfg_.cache_type_v : cfg_.cache_type_k;
    if (req_k != GGML_TYPE_COUNT) {
        if (req_k != req_v) {
            std::fprintf(stderr, "[qwen4exp] --cache-type-k (%s) and --cache-type-v (%s) must match\n",
                         ggml_type_name(req_k), ggml_type_name(req_v));
            return false;
        }
        if (req_k != GGML_TYPE_F16 && req_k != GGML_TYPE_Q8_0) {
            std::fprintf(stderr, "[qwen4exp] unsupported KV cache type '%s' (supported: f16, q8_0)\n",
                         ggml_type_name(req_k));
            return false;
        }
        kv_type_ = req_k;
    }
    // MTP stays on with concurrent slots: the first slot's cache drafts and
    // verifies whenever its request decodes alone (Qwen4ExpBatchEngine).
    backend_ = ggml_backend_cuda_init(cfg_.device.gpu);
    if (!backend_) {
        std::fprintf(stderr, "[qwen4exp] backend init failed for GPU %d\n", cfg_.device.gpu);
        return false;
    }
    // Prefix snapshots stay in the gfx1151 iGPU's memory, which is the system's. Beside a GPU with its own memory
    // they live in system memory (create_snapshot_backend); LUCE_Q4_SNAPSHOT_DEVICE=1 lets load_target move them
    // onto the target when they fit.
    if (!ggml_backend_cuda_qwen4exp_supported(backend_) && !(snap_host_ = create_snapshot_backend(backend_)))
        return false;
    const char * dev_env = std::getenv("LUCE_Q4_SNAPSHOT_DEVICE");
    const int dev_flag = qwen4exp_snapshot_device_from_env(dev_env);
    snapshots_device_ = dev_flag == 1;
    if (dev_flag < 0)
        std::fprintf(stderr, "[qwen4exp] LUCE_Q4_SNAPSHOT_DEVICE=%s refused (use 1, or unset/0 for off)\n", dev_env);
    if (!cfg_.expert_placement_path.empty() && !cfg_.expert_device) {
        std::fprintf(stderr, "[qwen4exp] --expert-placement needs --expert-device\n");
        return false;
    }
    if (cfg_.expert_device) {
        weights_.expert_backend = ggml_backend_cuda_init(cfg_.expert_device->gpu);
        if (!weights_.expert_backend) {
            std::fprintf(stderr, "[qwen4exp] expert backend init failed for GPU %d\n", cfg_.expert_device->gpu);
            return false;
        }
        weights_.expert_gfx1151 = ggml_backend_cuda_qwen4exp_supported(weights_.expert_backend);
        // Direct device-to-device copies for the activations crossing between the two GPUs.
        if (!enable_peer_access_pair(cfg_.device.gpu, cfg_.expert_device->gpu)) {
            std::fprintf(stderr, "[qwen4exp] peer access between GPU %d and %d unavailable; copies stage through the host\n",
                         cfg_.device.gpu, cfg_.expert_device->gpu);
        }
    }
    if (cfg_.max_concurrency > 1 && !cfg_.expert_placement_path.empty())
        std::fprintf(stderr, "[qwen4exp] --expert-placement unused with --max-concurrency > 1: every pick stays on the expert device\n");
    return load_target();
}

bool Qwen4ExpBackend::load_target() {
    snap_backend_ = snap_host_ ? snap_host_ : backend_;
    const int ctx_hint = cfg_.device.fit_ctx
        ? std::min<int>(cfg_.device.max_ctx, (int) kQwen4ExpStableQsaMaxCtx)
        : cfg_.device.max_ctx;
    const int reserve_ctx = cfg_.device.fit_ctx ? std::min(ctx_hint, 4096) : ctx_hint;
    const size_t lora_reserve_bytes = (size_t) estimate_lora_adapters_bytes(cfg_.loras, backend_);
    const size_t pflash_target_reserve = pflash_reserve(backend_, reserve_ctx);
    const size_t target_reserve_bytes = lora_reserve_bytes > SIZE_MAX - pflash_target_reserve
        ? SIZE_MAX
        : (lora_reserve_bytes + pflash_target_reserve);
    const size_t expert_reserve_bytes = pflash_reserve(weights_.expert_backend, reserve_ctx);
    if (!load_qwen4exp_gguf(cfg_.model_path, backend_, weights_,
                           cfg_.verify_width == 1 ? "0" : cfg_.draft_path.value_or(""),
                           QWEN4EXP_MTP_VOCAB, cfg_.ple_path.value_or(""),
                           cfg_.max_concurrency, ctx_hint, kv_type_,
                           Qwen4ExpExpertLayout::Auto, target_reserve_bytes,
                           expert_reserve_bytes)) {
        std::fprintf(stderr, "[qwen4exp] model load failed: %s\n",
                     luce_last_error());
        return false;
    }
    if (!load_vision()) {
        return false;
    }
    if (!cfg_.loras.empty()) {
        std::string lora_err;
        const auto target_map = build_qwen4exp_lora_target_map(weights_);
        if (!load_or_reload_lora_adapters(cfg_.loras, "qwen4exp", target_map, backend_,
                                          weights_.lora, lora_digests_, lora_err)) {
            std::fprintf(stderr, "[qwen4exp] %s\n", lora_err.c_str());
            return false;
        }
    }
    expert_layout_ = weights_.replica_split       ? Qwen4ExpExpertLayout::ReplicaSplit
                   : weights_.experts_offloaded() ? Qwen4ExpExpertLayout::ExpertOffload
                                                  : Qwen4ExpExpertLayout::LocalOnly;
    load_qwen4exp_output_tail(weights_, backend_);
    // Build static (no-hot) read-ahead routers on the expert device before
    // plan_chunk() so cold start caches the exact static-router graph parity
    // and the first split-mode reinstate hits the chunk-plan cache directly.
    if (weights_.expert_backend && (cfg_.expert_placement_path.empty() || cfg_.max_concurrency > 1)) {
        load_qwen4exp_read_ahead(weights_);
    }
    // --max-ctx auto starts from the model's trained context (up to 1M on Qwen4-35B-A3B).
    // Cap within QSA's 256K (262,144) sparse ceiling BEFORE sizing the KVFlash pool so
    // 1M trained contexts do not inflate recall/PFlash reserves by 4x or disable pool_qsa.
    const int ratio = weights_.compress_ratios.empty() ? 1 :
        std::max(1, *std::max_element(weights_.compress_ratios.begin(), weights_.compress_ratios.end()));
    const bool qsa_active = weights_.qsa && ratio > 1;
    static_assert(kQwen4ExpStableQsaMaxCtx == kQwen4ExpStableQsaMaxCtxPolicy,
                  "qwen4exp_fit_policy.h QSA cap must match qwen4exp_graph.h");
    const size_t qsa_cap = qsa_active ? (size_t) kQwen4ExpStableQsaMaxCtx : (size_t) cfg_.device.max_ctx;
    cfg_.device.max_ctx = qwen4exp_fit_ctx_ceiling(
        cfg_.device.max_ctx, cfg_.device.fit_ctx, qsa_active, (int) kQwen4ExpStableQsaMaxCtx);

    resolve_indexer_recall();   // before the pool is sized: recall's rows come out of the auto budget
    size_kvflash_pool();

    // Pre-clamp --max-ctx auto for local-only context bytes (colocated PFlash, MTP K/V,
    // pooled recall rows, or single-GPU unpooled K/V), and in split unpooled mode
    // pre-assign remote full-attention layers if all slots' KV won't fit on GPU 0.
    Qwen4ExpContextFit search;
    size_t n_full_layers = 0;
    for (int il = 0; il < weights_.n_layer; ++il) {
        if (weights_.layers[il].is_full_attention) ++n_full_layers;
    }
    if (n_full_layers > 0) {
        const size_t kv_per_layer = (size_t) weights_.n_head_kv *
            (ggml_row_size(kv_type_, weights_.n_embd_head_k) + ggml_row_size(kv_type_, weights_.n_embd_head_v));
        const size_t idx_per_layer = weights_.indexer_head_size > 0 && ratio > 0
            ? (size_t) weights_.indexer_head_size * sizeof(float) * (size_t) (ratio + 1) / (size_t) ratio : 0;
        const size_t layer_per_tok = kv_per_layer + idx_per_layer;
        const size_t free_now = qwen4exp_free_memory(backend_);
        const size_t vision_res = vision_scratch_reserve(backend_);
        const size_t reserve = (3ull << 30) + vision_res;
        const int active_pool = kvflash_pool_for(cfg_.device.max_ctx);
        const bool pooled = active_pool > 0;
        if (cfg_.device.fit_ctx) {
            const size_t mtp_slots = mtp_cache_slots();
            size_t recall_f16_per_tok = 0;
            if (pooled && recall_mode_ > 0) {
                for (int il = 0; il < weights_.n_layer; ++il) {
                    if (!weights_.layers[il].is_full_attention) continue;
                    const int r = il < (int) weights_.compress_ratios.size() ? weights_.compress_ratios[il] : 0;
                    // Per-token recall density (normalized over 4096 tokens to avoid small-ctx rounding error).
                    recall_f16_per_tok += (size_t) q4_recall_layer_bytes(4096, weights_.indexer_head_size, r, /*f16_raw=*/true) / 4096;
                }
                recall_f16_per_tok *= (size_t) cfg_.max_concurrency;
            }
            const bool pflash_on_target = pflash_reserve(backend_, 0) > 0 ||
                (cfg_.pflash_gpu >= 0 && backend_ &&
                 ggml_backend_cuda_get_device_id(backend_) == cfg_.pflash_gpu);
            Qwen4ExpPreClampInput clamp_in;
            clamp_in.free_bytes = free_now;
            clamp_in.base_reserve_bytes = pooled ? (2ull << 30) : (3ull << 30);
            clamp_in.vision_scratch_bytes = vision_res;
            clamp_in.pflash_fixed_bytes = pflash_reserve(backend_, 0);
            clamp_in.pflash_bytes_per_token = pflash_on_target ? cfg_.pflash_bytes_per_token : 0;
            clamp_in.mtp_bytes_per_token = mtp_slots * kv_per_layer;
            clamp_in.pool_fixed_bytes = pooled
                ? (size_t) active_pool * (size_t) cfg_.max_concurrency * n_full_layers * kv_per_layer : 0;
            clamp_in.local_ctx_kv_bytes_per_token = pooled
                ? recall_f16_per_tok
                : (!weights_.expert_backend ? (size_t) cfg_.max_concurrency * n_full_layers * layer_per_tok : 0);
            clamp_in.max_ctx = cfg_.device.max_ctx;
            const int cap = qwen4exp_pre_cache_fit_ctx_clamp(clamp_in);
            if (cap < cfg_.device.max_ctx) {
                if ((size_t) cap < qsa_cap) search.misses = cfg_.device.max_ctx;
                cfg_.device.max_ctx = cap;
            }
        }
        if (kvflash_pool_for(cfg_.device.max_ctx) == 0 && weights_.expert_backend &&
            kvflash_pool_ == 0 && remote_layers_ == 0 && layer_per_tok > 0 &&
            !qwen4exp_has_full_attn_lora(weights_)) {
            // Pre-size remote full-attention layers on the expert device when GPU 0 cannot hold all slots' KV + headroom.
            const size_t per_layer_all_slots = (size_t) cfg_.max_concurrency * (size_t) cfg_.device.max_ctx * layer_per_tok;
            const size_t mtp_kv = mtp_cache_slots() * (size_t) cfg_.device.max_ctx * kv_per_layer;
            const size_t need_local = n_full_layers * per_layer_all_slots + mtp_kv + reserve +
                pflash_reserve(backend_, cfg_.device.max_ctx);
            if (need_local > free_now && per_layer_all_slots > 0) {
                const size_t deficit = need_local - free_now;
                const int want = std::min<int>((int) n_full_layers,
                    (int) ((deficit + per_layer_all_slots - 1) / per_layer_all_slots));
                const size_t exp_res = pflash_reserve(weights_.expert_backend, cfg_.device.max_ctx);
                const size_t exp_free = qwen4exp_free_memory(weights_.expert_backend);
                const size_t exp_avail = exp_free > exp_res ? exp_free - exp_res : 0;
                const int can_remote = (int) std::min<size_t>(n_full_layers,
                    (exp_avail - exp_avail / 10) / per_layer_all_slots);
                remote_layers_ = std::min(want, can_remote);
            }
        }
    }
    while (!create_main_cache()) {
        if (!cfg_.device.fit_ctx || cfg_.device.max_ctx <= 4096) {
            std::fprintf(stderr, "[qwen4exp] cache creation failed\n");
            return false;
        }
        search.misses = cfg_.device.max_ctx;
        cfg_.device.max_ctx = std::max(4096, (cfg_.device.max_ctx / 2) / 4096 * 4096);
    }
    if (remote_layers_ && !move_qwen4exp_attention(weights_, remote_layers_)) {
        std::fprintf(stderr, "[qwen4exp] moving attention to the expert device failed\n");
        return false;
    }
    // --max-ctx auto: the trained context, or the largest that fits (Qwen4ExpContextFit) with every slot's cache, the
    // resident graphs, a floor-sized prompt chunk and, with snapshots on the target, one full snapshot per slot. In
    // split mode a miss first moves the fewest full-attention layers' cache rows and attention to the expert device
    // that cover it, while that device holds them; the context shrinks once none can move. Explicit --max-ctx with an
    // expert device also overflows full-attention layers when GPU 0 needs room.
    for (;;) {
        const bool can_overflow = weights_.expert_backend && kvflash_pool_ == 0 &&
            remote_layers_ < (int) cache_.full_layer_ids.size() &&
            !qwen4exp_has_full_attn_lora(weights_);
        const bool need_plan = cfg_.device.fit_ctx || can_overflow;
        Qwen4ExpChunkPlan plan;
        chunk_ = plan_chunk(need_plan ? &plan : nullptr);
        if (!need_plan) break;
        const int ctx = cache_.max_ctx;
        const size_t snapshots = snap_backend_ == backend_
            ? (size_t) cfg_.max_concurrency * snapshot_bytes_estimate(ctx) : 0;
        // The planner kept the PFlash drafter's room free; it grows with the context too.
        const size_t position = plan.position_bytes + snapshots / ctx +
                                (pflash_reserve(backend_) ? cfg_.pflash_bytes_per_token : 0);
        const bool fit = plan.required <= plan.available && snapshots <= plan.available - plan.required;
        if (!cfg_.device.fit_ctx && fit) break;
        const size_t missing = fit ? 0 : plan.required == SIZE_MAX ? (size_t) ctx / 4 * position
                                                                    : plan.required + snapshots - plan.available;
        int next = 0;
        if (fit) {
            search.fits = ctx;
            search.spare = plan.available - plan.required - snapshots;
        } else if (const int remote = can_overflow ? remote_layers_for(plan, missing) : remote_layers_; remote > remote_layers_) {
            remote_layers_ = remote;
            if (!move_qwen4exp_attention(weights_, remote_layers_)) {
                std::fprintf(stderr, "[qwen4exp] moving attention to the expert device failed\n");
                return false;
            }
            next = ctx;   // plan the same context with the rows moved
        } else if (!cfg_.device.fit_ctx) {
            break;   // explicit --max-ctx cannot move more layers; proceed with best-effort chunk
        } else {
            search.misses = ctx;
            search.missing = missing;
        }
        if (!next) next = search.next(position);
        if (!next && !search.fits) {
            next = qwen4exp_unpooled_fallback_ctx(ctx, kvflash_pool_, cache_.kvflash != nullptr);
            if (!next) {
                std::fprintf(stderr, "[qwen4exp] no context fits beside the weights\n");
                return false;
            }
        }
        if (!next) {
            cfg_.device.fit_ctx = false;
            std::fprintf(stderr, "[qwen4exp] context fitted to the devices: %d tokens, %d at once, %d of %zu "
                         "attention layers on the expert device\n", search.fits, cfg_.max_concurrency, remote_layers_,
                         cache_.full_layer_ids.size());
            if (fit) break;
            next = search.fits;   // the last plan missed: plan the fit again
        }
        // On ROCm/AMDGPU, hipFree of a multi-GiB VRAM BO can return before TTM's delayed
        // worker releases the pages back to KFD, causing the next hipMalloc in the search
        // loop to OOM prematurely. Wait briefly for the freed buffer to become visible.
        auto free_and_wait_cache = [&]() {
            const size_t free_before = qwen4exp_free_memory(backend_);
            const size_t freed_target = cache_.buf ? ggml_backend_buffer_get_size(cache_.buf) / 2 : 0;
            ggml_backend_synchronize(backend_);
            if (weights_.expert_backend) ggml_backend_synchronize(weights_.expert_backend);
            free_qwen4exp_cache(cache_);
            cache_ = {};
            if (freed_target > 0) {
                for (int wait_it = 0; wait_it < 50 &&
                     qwen4exp_free_memory(backend_) < free_before + freed_target; ++wait_it) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            }
        };
        free_and_wait_cache();
        for (;;) {
            cfg_.device.max_ctx = next;
            if (create_main_cache()) break;
            if (cfg_.device.fit_ctx && search.fits > 0 && next > search.fits) {
                // Failed probe allocation: record miss with unknown shortfall and bisect down.
                free_and_wait_cache();
                search.misses = next;
                search.missing = 0;
                next = search.next(position);
                if (!next) {
                    cfg_.device.fit_ctx = false;
                    next = search.fits;
                }
                continue;
            }
            if (cfg_.device.fit_ctx && !search.fits && next > kQwen4ExpMinFitCtx) {
                free_and_wait_cache();
                search.misses = next;
                search.missing = 0;
                next = std::max(kQwen4ExpMinFitCtx, (next / 2) / kQwen4ExpMinFitCtx * kQwen4ExpMinFitCtx);
                continue;
            }
            std::fprintf(stderr, "[qwen4exp] cache creation failed\n");
            return false;
        }
    }
    settle_indexer_recall();
    // Beside a GPU with its own memory the fit above counted no snapshots, so the context is what it would be with
    // them in system memory. On request they take the target only from what it leaves: the planner's whole
    // allowance must fit, and the prompt chunk must stay as wide.
    Qwen4ExpChunkPlan room;
    if (snap_host_ && snapshots_device_ && cfg_.chunk <= 0) plan_chunk(&room);
    const size_t allowance = snapshot_count() * snapshot_bytes_estimate(cache_.max_ctx);
    Qwen4ExpSnapshotPlacement home = qwen4exp_place_snapshots(!snap_host_, snapshots_device_, cfg_.chunk > 0,
                                                              room.required, room.available, allowance);
    // The server budgets the whole allowance (sized for the target's own buffers once they live there): a part of it
    // would make alternating prefixes evict each other.
    const auto whole = [this] { return snapshot_budget_ >= snapshot_count() * snapshot_bytes_estimate(cache_.max_ctx); };
    if (snap_host_ && home.on_device) {
        const int host_chunk = chunk_;
        snap_backend_ = backend_;
        chunk_ = plan_chunk(&room);   // reserves the allowance beside the chunk
        if (chunk_ < host_chunk || !whole()) {
            snap_backend_ = snap_host_;
            chunk_ = plan_chunk();
            home = {false, "the whole allowance does not fit beside the full prompt chunk"};
        }
    }
    if (snap_host_)
        std::fprintf(stderr, "[qwen4exp] prefix snapshots %s: %s\n",
                     home.on_device ? "on the target GPU" : "in system memory", home.reason);
    if (!load_hot_experts()) return false;
    if (snap_host_ && snap_backend_ == backend_ && !whole()) {   // the hot experts' re-plan cut the allowance
        snap_backend_ = snap_host_;
        chunk_ = plan_chunk();
        std::fprintf(stderr, "[qwen4exp] prefix snapshots back in system memory: the hot experts' re-plan cut the "
                     "allowance\n");
    }
    if (snapshot_budget_ == 0)
        std::fprintf(stderr, "[qwen4exp] prefix snapshots disabled: memory allowance insufficient for one checkpoint\n");
    else if (snapshot_budget_ != SIZE_MAX)
        std::fprintf(stderr, "[qwen4exp] prefix snapshot allowance=%zu bytes\n", snapshot_budget_);
    if (chunk_ <= 0) {
        std::fprintf(stderr, "[qwen4exp] insufficient prefill memory at the configured context\n");
        return false;
    }
    if (!start_batch_engine()) {
        std::fprintf(stderr, "[qwen4exp] full-cache slot allocation failed\n");
        return false;
    }
    if (cache_.kvflash) {
        std::printf("[kvflash] resident pool %d tokens over %zu full-attn layers per slot (logical max_ctx %d, %d "
                    "slots, prompt forwards <= %d rows), policy=%s\n",
                    cache_.kvflash->pool_tokens(), cache_.full_layer_ids.size(), cache_.max_ctx,
                    cfg_.max_concurrency, qwen4exp_max_forward_rows(cache_),
                    recall_mode_ == 2 ? "qsa-recall" : (kvflash_policy_is_lru() ? "lru" : "lru (qwen4exp has no residency scorer yet)"));
    } else if (kvflash_pool_ > 0) {
        std::printf("[kvflash] pool %d holds the whole %d-token context: one row per position\n",
                    kvflash_pool_, cache_.max_ctx);
    }
    std::fflush(stdout);
    return true;
}

// Split mode, one sequence, with --expert-placement: hot expert slots on the target for decode and verify steps (a
// prompt chunk keeps every pick on the expert device), started from the placement and then following the served
// picks (Qwen4ExpHotSet). They take the memory the fitted context and the prompt chunk leave, at most
// LUCE_EXPERT_BUDGET_MB, so they shrink neither (nor the snapshot allowance LUCE_Q4_SNAPSHOT_DEVICE=1 puts there). Concurrent serving keeps every pick on the expert device, so a
// request computes the same alone and beside other requests: no hot copies. The expert device's read-ahead (no
// effect on the output) is built either way.
bool Qwen4ExpBackend::load_hot_experts() {
    if (!weights_.experts_offloaded() || chunk_ <= 0)
        return true;
    if (cfg_.expert_placement_path.empty() || cfg_.max_concurrency > 1)
        return load_qwen4exp_hot_experts(backend_, weights_, nullptr, 0);

    // Load & cache parsed MoeHybridRoutingStats across release/reinstate (skip CSV re-parse unless changed).
    FileIdentity cur_id;
    const bool have_id = query_file_identity(cfg_.expert_placement_path, cur_id);
    if (!have_id) cached_routing_stats_valid_ = false;
    if (!cached_routing_stats_valid_ || cur_id != cached_routing_stats_id_ ||
        !cached_routing_stats_.matches(weights_.n_layer, weights_.n_expert, weights_.n_expert_used)) {
        MoeHybridRoutingStats stats;
        std::string err;
        if (!MoeHybridRoutingStats::load_csv(cfg_.expert_placement_path.c_str(), stats, &err) ||
            !stats.matches(weights_.n_layer, weights_.n_expert, weights_.n_expert_used)) {
            std::fprintf(stderr, "[qwen4exp] hot experts: %s: %s\n",
                         cfg_.expert_placement_path.c_str(), err.empty() ? "shape mismatch" : err.c_str());
            return false;
        }
        cached_routing_stats_ = std::move(stats);
        cached_routing_stats_id_ = cur_id;
        cached_routing_stats_valid_ = true;
    }

    Qwen4ExpChunkPlan room;
    int cached_chunk = 0;
    size_t cached_snap = SIZE_MAX;
    size_t cached_req = 0;
    if (try_cached_plan(/*has_hot=*/false, cached_chunk, cached_snap, &cached_req) &&
        cached_chunk == chunk_ && cached_req > 0) {
        const size_t free_now = qwen4exp_free_memory(backend_);
        const size_t reserved = pflash_reserve(backend_) + vision_scratch_reserve(backend_);
        room.available = free_now > reserved ? free_now - reserved : 0;
        room.chunk_bytes = cached_req;
    } else {
        room.rows = chunk_;
        plan_chunk(&room);
    }
    // Reserve explicit headroom for the planner's 10% safety band, hot-set graph growth, and HIP graph executable
    // allocations outside ggml buffers (when GGML_CUDA_DISABLE_GRAPHS is unset).
    const size_t hip_graph_reserve = std::getenv("GGML_CUDA_DISABLE_GRAPHS") == nullptr ? (512ull << 20) : 0;
    const size_t headroom = std::max(room.chunk_bytes / 9, room.available / 10);
    const size_t margin = kQwen4ExpHotExpertMargin + hip_graph_reserve;
    const size_t needed = room.chunk_bytes == 0 || room.chunk_bytes == SIZE_MAX ||
                          room.chunk_bytes > SIZE_MAX - headroom - margin
                        ? SIZE_MAX
                        : room.chunk_bytes + headroom + margin;
    const uint64_t spare = needed < room.available ? room.available - needed : 0;
    const uint64_t budget = std::min<uint64_t>(expert_budget_bytes_from_env(UINT64_MAX), spare);
    std::fprintf(stderr, "[qwen4exp] hot experts: %.2f GiB beside a %d-row prompt chunk (available %.2f GiB, graph reserve %.2f GiB)\n",
                 (double) budget / (1ull << 30), chunk_, (double) room.available / (1ull << 30),
                 (double) (margin) / (1ull << 30));
    const bool prev_has_ahead = !weights_.ahead_router.empty();
    if (!load_qwen4exp_hot_experts(backend_, weights_, &cached_routing_stats_, budget)) return false;
    if (!weights_.hot) {
        const bool cur_has_ahead = !weights_.ahead_router.empty();
        if (cur_has_ahead != prev_has_ahead) {
            if (!try_cached_plan(/*has_hot=*/false, chunk_, snapshot_budget_)) {
                chunk_ = plan_chunk();
            }
            return chunk_ > 0;
        }
        return true;
    }
    if (!try_cached_plan(/*has_hot=*/true, chunk_, snapshot_budget_)) {
        Qwen4ExpChunkPlan after;
        after.rows = chunk_;
        const int replanned = plan_chunk(&after);   // the decode and verify graphs grew with the hot experts' lanes
        const bool explicit_over_budget =
            cfg_.chunk > 0 &&
            (after.chunk_bytes == 0 || after.chunk_bytes == SIZE_MAX ||
             after.chunk_bytes + after.available / 10 > after.available);
        if (replanned <= 0 || explicit_over_budget) {
            std::fprintf(stderr, "[qwen4exp] hot experts: re-plan failed after graph growth, disabling hot set to preserve context/chunk\n");
            weights_.hot.reset();
            ggml_backend_cuda_trim_pool(backend_);
            chunk_ = plan_chunk();
            return chunk_ > 0;
        }
        chunk_ = replanned;
    }
    return chunk_ > 0;
}

// Memory the PFlash drafter needs on `device` when it scores there: its weights
// and a workspace that grows with the prompt, which can fill the context.
size_t Qwen4ExpBackend::pflash_reserve(ggml_backend_t device, int ctx) const {
    if (cfg_.pflash_gpu < 0 || !device || ggml_backend_cuda_get_device_id(device) != cfg_.pflash_gpu) return 0;
    return cfg_.pflash_bytes + (size_t) std::max(0, ctx < 0 ? cache_.max_ctx : ctx) * cfg_.pflash_bytes_per_token;
}

bool Qwen4ExpBackend::try_cached_plan(bool has_hot, int & out_chunk, size_t & out_snapshot_budget,
                                      size_t * out_required) const {
    const CachedChunkPlan & c = has_hot ? cached_plan_hot_ : cached_plan_no_hot_;
    if (!c.valid || c.chunk <= 0 || c.required == 0) return false;
    const bool snap_on_device = (snap_backend_ == backend_);
    const bool cur_has_hot = (weights_.hot != nullptr);
    const int cur_hot_slots = weights_.hot ? weights_.hot->slots : 0;
    const int cur_hot_lanes = weights_.hot ? weights_.hot->lanes : 0;
    const bool cur_has_ahead = !weights_.ahead_router.empty();
    const bool cur_explicit = (cfg_.chunk > 0);
    if (c.max_ctx != cache_.max_ctx ||
        c.max_concurrency != cfg_.max_concurrency ||
        c.snap_on_device != snap_on_device ||
        c.has_hot != has_hot ||
        c.has_hot != cur_has_hot ||
        c.hot_slots != cur_hot_slots ||
        c.hot_lanes != cur_hot_lanes ||
        c.has_ahead != cur_has_ahead ||
        c.remote_layers != remote_layers_ ||
        c.explicit_chunk != cur_explicit) {
        return false;
    }
    const size_t free_now = qwen4exp_free_memory(backend_);
    const size_t reserved = pflash_reserve(backend_) + vision_scratch_reserve(backend_);
    const size_t available = free_now > reserved ? free_now - reserved : 0;
    if (available - available / 10 < c.required) return false;
    out_chunk = c.chunk;
    out_snapshot_budget = snap_on_device ? c.snapshot_budget : SIZE_MAX;
    if (out_required) *out_required = c.required;
    return true;
}

// The prompt chunk, measured against free memory unless --chunk sets it (concurrent serving measures either way,
// to size the prefix allowance; so does a context fit, which reads `plan`).
int Qwen4ExpBackend::plan_chunk(Qwen4ExpChunkPlan * plan) {
    snapshot_budget_ = SIZE_MAX;
    // Snapshots in the target's memory get an allowance the planner sizes and captures respect. In system memory
    // the server's resident limit bounds them.
    auto allowance = [this](size_t snapshots) -> size_t * {
        if (snap_backend_ != backend_) return nullptr;
        snapshot_budget_ = snapshots * snapshot_bytes_estimate(cache_.max_ctx);
        return &snapshot_budget_;
    };
    const int explicit_chunk = std::min({cfg_.chunk, qwen4exp_max_forward_rows(cache_),
                                         weights_.expert_backend ? kQwen4ExpSplitMaxChunk : cfg_.chunk});
    if (cfg_.chunk > 0 && cfg_.max_concurrency == 1 && !plan) return explicit_chunk;
    // Prefix checkpoints with concurrent slots: each slot's restore point and capture in flight plus one shared
    // head, the server's concurrent prefix budget. One sequence keeps three.
    const int slots = cfg_.max_concurrency;
    size_t fit_required = 0;
    const int fit = qwen4exp_select_chunk(backend_, weights_, cache_, slots, 1,
                                          allowance(snapshot_count()), plan,
                                          snapshot_bytes_estimate(cache_.max_ctx),
                                          pflash_reserve(backend_) + vision_scratch_reserve(backend_),
                                          restore_point_spacing(),
                                          &fit_required);
    const int chosen = cfg_.chunk > 0 && fit > 0 ? explicit_chunk : fit;
    size_t cache_required = 0;
    if (chosen > 0) {
        if (cfg_.chunk <= 0) {
            if (fit_required > 0) cache_required = fit_required;
        } else if (plan && plan->rows == chosen &&
                   plan->chunk_bytes > 0 && plan->chunk_bytes != SIZE_MAX &&
                   plan->chunk_bytes + plan->available / 10 <= plan->available) {
            cache_required = plan->chunk_bytes;
        }
    }
    if (cache_required > 0) {
        CachedChunkPlan & entry = weights_.hot ? cached_plan_hot_ : cached_plan_no_hot_;
        entry.valid           = true;
        entry.chunk           = chosen;
        entry.required        = cache_required;
        entry.snapshot_budget = (snap_backend_ == backend_) ? snapshot_budget_ : SIZE_MAX;
        entry.max_ctx         = cache_.max_ctx;
        entry.max_concurrency = cfg_.max_concurrency;
        entry.snap_on_device  = (snap_backend_ == backend_);
        entry.has_hot         = (weights_.hot != nullptr);
        entry.hot_slots       = weights_.hot ? weights_.hot->slots : 0;
        entry.hot_lanes       = weights_.hot ? weights_.hot->lanes : 0;
        entry.has_ahead       = !weights_.ahead_router.empty();
        entry.remote_layers   = remote_layers_;
        entry.explicit_chunk  = (cfg_.chunk > 0);
    }
    return chosen;
}

static void release_qwen4exp_gpu_thread_scratch(int gpu) {
    if (gpu < 0) return;
    luce_copy_stream_release_device(gpu);
#ifdef LUCE_HAVE_GPU_SAMPLER
    geometric_sampler_release_device(gpu);
#endif
}

void Qwen4ExpBackend::release_target() {
    for (int i = 0; i < kMaxSlots; ++i) {
        snapshot_free(i);
        free_qwen4exp_snapshot(displaced_[i]);
    }
    tokens_.clear(); logits_.clear();
    batch_engine_.reset();
    for (Qwen4ExpCache & cache : seq_caches_) free_qwen4exp_cache(cache);
    seq_caches_.clear();
    free_qwen4exp_cache(cache_);
    free_qwen4exp_slot_states(slot_states_);
    vision_.reset();
    free_qwen4exp_weights(weights_);
    release_qwen4exp_gpu_thread_scratch(target_gpu());
    ggml_backend_cuda_release_device(backend_);
    if (weights_.expert_backend) {
        release_qwen4exp_gpu_thread_scratch(expert_gpu());
        ggml_backend_cuda_release_device(weights_.expert_backend);
    }
}

// Slot 0 of the concurrency engine; with concurrent slots its recurrent state is
// the first slab of the slot states the multi-slot decode graph batches over.
bool Qwen4ExpBackend::create_main_cache() {
    // The slot states do not depend on the context, so a context fit's rebuilt cache keeps them.
    if (cfg_.max_concurrency > 1 && !slot_states_.buf &&
        !create_qwen4exp_slot_states(backend_, weights_, cfg_.max_concurrency, slot_states_)) return false;
    if (!create_qwen4exp_cache(backend_, weights_, cfg_.device.max_ctx, cache_, /*mtp=*/true,
            cfg_.verify_width == 0 ? QWEN4EXP_MTP_MAX_DRAFT : std::max(1, cfg_.verify_width - 1),
            slot_states_.ctx ? &slot_states_ : nullptr, 0, remote_layers_, kvflash_pool_for(cfg_.device.max_ctx),
            take_kept_remote(0), recall_mode_ > 0 && remote_layers_ == 0 ? recall_queries_ : 0, kv_type_))
        return false;
    cache_.pool_qsa = pool_qsa_ && qwen4exp_pool_qsa_supported(backend_, weights_, cache_);
    disk_layout_ = qwen4exp_disk_layout(cache_);
    return true;
}

size_t Qwen4ExpBackend::mtp_cache_slots() const {
    if (!weights_.mtp_eh_proj) return 0;
    if (cfg_.max_concurrency <= 1 || cfg_.verify_width == 1) return 1;
    size_t dev_free = 0, dev_total = 0;
    if (backend_) ggml_backend_dev_memory(ggml_backend_get_device(backend_), &dev_free, &dev_total);
    const int max_all_slot_mtp = MoeSpecBufferPolicy::all_slot_mtp_ceiling(
        dev_total, kQwen4ExpMaxBatchedSlots);
    size_t count = 1;
    for (int slot = 1; slot < cfg_.max_concurrency; ++slot) {
        if (MoeSpecBufferPolicy::slot_keeps_mtp(slot, cfg_.max_concurrency, max_all_slot_mtp)) {
            ++count;
        }
    }
    return count;
}

// --kvflash: each slot's pool, sized with the weights resident and no cache yet ("auto" takes a share of the free
// memory). It holds the full-attention layers' K/V; the MTP draft layer keeps one row per position.
void Qwen4ExpBackend::size_kvflash_pool() {
    const Qwen4ExpWeights & w = weights_;
    int64_t n_full = 0, recall_per_tok_f16 = 0, recall_per_tok_f32 = 0;
    for (int il = 0; il < w.n_layer; ++il) {
        n_full += w.layers[il].is_full_attention;
        if (recall_mode_ > 0 && w.layers[il].is_full_attention) {
            const int ratio = il < (int) w.compress_ratios.size() ? w.compress_ratios[il] : 0;
            recall_per_tok_f16 += q4_recall_layer_bytes(4096, w.indexer_head_size, ratio, /*f16_raw=*/true) / 4096;
            recall_per_tok_f32 += q4_recall_layer_bytes(4096, w.indexer_head_size, ratio, /*f16_raw=*/false) / 4096;
        }
    }
    recall_per_tok_f16 *= cfg_.max_concurrency;
    recall_per_tok_f32 *= cfg_.max_concurrency;

    const int64_t kv_per_layer = (int64_t) w.n_head_kv *
        (int64_t) (ggml_row_size(kv_type_, w.n_embd_head_k) + ggml_row_size(kv_type_, w.n_embd_head_v));
    const int64_t mtp_slots = (int64_t) mtp_cache_slots();
    const bool pflash_on_target = cfg_.pflash_gpu >= 0 && backend_ &&
        ggml_backend_cuda_get_device_id(backend_) == cfg_.pflash_gpu;

    Qwen4ExpKvFlashReserveInput res_in;
    res_in.free_bytes = (int64_t) qwen4exp_free_memory(backend_);
    res_in.base_overhead_bytes = (2ll << 30);
    res_in.vision_scratch_bytes = (int64_t) vision_scratch_reserve(backend_);
    res_in.pflash_fixed_bytes = (int64_t) pflash_reserve(backend_, 0);
    res_in.pflash_bytes_per_token = pflash_on_target ? (int64_t) cfg_.pflash_bytes_per_token : 0;
    res_in.mtp_bytes_per_token = mtp_slots * kv_per_layer;
    res_in.recall_bytes_per_token = recall_per_tok_f16;
    res_in.max_ctx = cfg_.device.max_ctx;
    res_in.fit_ctx = cfg_.device.fit_ctx;

    KvFlashAutoBudget budget;
    budget.free_bytes = res_in.free_bytes;
    budget.reserve_bytes = qwen4exp_kvflash_auto_reserve_bytes(res_in);
    budget.bytes_per_token = cfg_.max_concurrency * n_full * kv_per_layer;
    kvflash_pool_ = kvflash_pool_from_env(cfg_.device.max_ctx, KvFlashConfig{}, /*scorer_expected=*/false, budget);
    // If auto sized up to full context under F16 raw-key savings, kvflash_pool_for() disables paging and allocates
    // F32 raw keys; re-size with F32 reserve so auto does not overcommit when full context only fits with F16.
    if (kvflash_pool_ >= cfg_.device.max_ctx && recall_per_tok_f32 > recall_per_tok_f16) {
        res_in.recall_bytes_per_token = recall_per_tok_f32;
        budget.reserve_bytes = qwen4exp_kvflash_auto_reserve_bytes(res_in);
        kvflash_pool_ = kvflash_pool_from_env(cfg_.device.max_ctx, KvFlashConfig{}, /*scorer_expected=*/false, budget);
    }
}

// LUCE_Q4_INDEXER_RECALL (0 off, 1 score only, 2 recall), LUCE_Q4_RECALL_QUERIES and LUCE_Q4_RECALL_TAIL. An invalid value
// falls back to its default with one line; a refused mode runs as 0.
void Qwen4ExpBackend::resolve_indexer_recall() {
    const auto env_int = [](const char * name, int lo, int hi, int def) {
        const char * v = std::getenv(name);
        const Q4EnvInt r = q4_parse_env_int(v, lo, hi, def);
        if (r.refused)
            std::fprintf(stderr, "[q4-recall] %s=\"%s\" is not an integer in [%d, %d]; using %d\n", name, v, lo, hi, r.value);
        return r.value;
    };
    const int default_mode = (weights_.qsa && kvflash_pool_requested(std::getenv("LUCE_KVFLASH"))) ? 2 : 0;
    recall_mode_ = env_int("LUCE_Q4_INDEXER_RECALL", 0, 2, default_mode);
    recall_queries_ = env_int("LUCE_Q4_RECALL_QUERIES", 2, 256, 256);
    recall_tail_ = env_int("LUCE_Q4_RECALL_TAIL", 0, kQ4RecallTailMax, kQ4RecallTailDefault);
    pool_qsa_ = env_int("LUCE_Q4_POOL_QSA", 0, 1, 1) == 1;
    if (recall_mode_ > 0 && !weights_.qsa) {
        std::fprintf(stderr, "[q4-recall] LUCE_Q4_INDEXER_RECALL=%d refused: this model has no QSA indexer; running with 0\n",
                     recall_mode_);
        recall_mode_ = 0;
    }
    // Before the cache is sized, so the pin equals --verify-width 3; restored if settling drops recall to 0.
    recall_pinned_width_from_ = -1;
    if (const int w = q4_recall_verify_width(recall_mode_, cfg_.verify_width); w != cfg_.verify_width) {
        recall_pinned_width_from_ = cfg_.verify_width;
        std::fprintf(stderr, "[q4-recall] LUCE_Q4_INDEXER_RECALL=2 pins the MTP verify width to %d (the adaptive width "
                     "varies with step timings, which changes recall's picks run to run; --verify-width overrides)\n", w);
        cfg_.verify_width = w;
    }
}

// The layout context fitting settled (pool vs context, attention placement) decides what recall can do; the cache is
// built with recall storage only where this keeps a mode, so a downgrade here never leaves unused buffers.
void Qwen4ExpBackend::settle_indexer_recall() {
    const Q4RecallSettled s = q4_recall_settle(recall_mode_, cache_.remote_layers, cache_.kvflash != nullptr);
    if (s.why)
        std::fprintf(stderr, "[q4-recall] LUCE_Q4_INDEXER_RECALL=%d: %s; running with %d\n", recall_mode_, s.why, s.mode);
    recall_mode_ = s.mode;
    if (recall_mode_ == 0 && recall_pinned_width_from_ >= 0) {
        cfg_.verify_width = recall_pinned_width_from_;
        recall_pinned_width_from_ = -1;
    }
    if (cache_.pool_qsa)
        std::fprintf(stderr, "[q4-recall] prompt chunks, decode and verify attend the KVFlash pool through QSA (resident blocks only; the "
                     "replayed tail densely; LUCE_Q4_POOL_QSA=0: dense over the pool)\n");
}

// After the prompt, before the first decode forward. Pool: chunks are the pager's. No pool (mode 1): virtual 64-token spans.
void Qwen4ExpBackend::run_indexer_recall(std::optional<ScopedScoreHook> & keep, int replay_from_pos,
                                         std::vector<float> * out_scores) {
    qwen4exp_run_indexer_recall(backend_, weights_, cache_, recall_mode_, keep, replay_from_pos, out_scores);
}

// A pool that holds the whole context pages nothing: such a context keeps one row per position (and QSA).
int Qwen4ExpBackend::kvflash_pool_for(int ctx) const {
    return kvflash_pool_ < ctx ? kvflash_pool_ : 0;
}

// --max-ctx auto in split mode: the full-attention layers to keep on the expert device so a plan that lacks
// `missing` bytes fits, when that device holds every slot's rows of them beside its own headroom (else the layers
// already there).
int Qwen4ExpBackend::remote_layers_for(const Qwen4ExpChunkPlan & plan, size_t missing) const {
    const int n_full = (int) cache_.full_layer_ids.size();
    // A KVFlash pool pages one device's rows; it is small enough to stay on the target.
    if (!weights_.expert_backend || !plan.layer_bytes || plan.required == SIZE_MAX ||
        remote_layers_ >= n_full || cache_.kvflash)
        return remote_layers_;
    const int remote = std::min<int>(n_full, remote_layers_ + (int) ((missing + plan.layer_bytes - 1) / plan.layer_bytes));
    const size_t reserved = pflash_reserve(weights_.expert_backend);
    const size_t free_now = qwen4exp_free_memory(weights_.expert_backend) +
                            (cache_.remote_buf ? ggml_backend_buffer_get_size(cache_.remote_buf) : 0);
    const size_t available = free_now > reserved ? free_now - reserved : 0;
    return (size_t) remote * plan.layer_bytes <= available - available / 10 ? remote : remote_layers_;
}

// The concurrency slots after the first, in place: the sequence engine keeps pointers to them across a release.
bool Qwen4ExpBackend::create_seq_caches() {
    seq_caches_.resize((size_t)cfg_.max_concurrency - 1);
    int state_slot = 1;
    size_t dev_free = 0, dev_total = 0;
    if (backend_) ggml_backend_dev_memory(ggml_backend_get_device(backend_), &dev_free, &dev_total);
    const int max_all_slot_mtp = MoeSpecBufferPolicy::all_slot_mtp_ceiling(
        dev_total, kQwen4ExpMaxBatchedSlots);
    for (Qwen4ExpCache & cache : seq_caches_) {
        const int slot = state_slot++;
        // With MTP, each slot drafts and verifies up to max_all_slot_mtp slots; above that ceiling
        // on smaller VRAM GPUs, slot 0 keeps solo MTP while secondary slots decode cleanly.
        const bool mtp = MoeSpecBufferPolicy::slot_keeps_mtp(slot, cfg_.max_concurrency, max_all_slot_mtp) &&
                         cfg_.verify_width != 1 && qwen4exp_verify_supported(cache_);
        const int draft_cap = mtp
            ? std::max(1, MoeSpecBufferPolicy::slot_mtp_draft_cap(
                              slot, cfg_.max_concurrency, cache_.mtp_draft, kQwen4ExpBatchedVerifyRows,
                              max_all_slot_mtp))
            : 1;
        if (!create_qwen4exp_cache(backend_, weights_, cfg_.device.max_ctx, cache, mtp,
                                   draft_cap,
                                   &slot_states_, slot, remote_layers_,
                                   kvflash_pool_for(cfg_.device.max_ctx), take_kept_remote((size_t) slot),
                                   recall_mode_ > 0 && remote_layers_ == 0 ? recall_queries_ : 0, kv_type_)) {
            return false;
        }
        cache.pool_qsa = pool_qsa_ && qwen4exp_pool_qsa_supported(backend_, weights_, cache);
        cache.split_owner = &cache_;
    }
    return true;
}

bool Qwen4ExpBackend::start_batch_engine() {
    if (cfg_.max_concurrency <= 1) return true;
    if (!create_seq_caches()) return false;
    std::vector<Qwen4ExpCache *> caches{&cache_};
    for (Qwen4ExpCache & cache : seq_caches_) caches.push_back(&cache);
    Qwen4ExpBatchEngine::ImageEncoder image_encoder;
    if (image_input_) {
        image_encoder = [this](const Qwen35ImagePrompt & prompt, Qwen35ImageRows & rows, std::string & error) {
            return encode_images(prompt, rows, error);
        };
    }
    batch_engine_ = std::make_unique<Qwen4ExpBatchEngine>(
        backend_, weights_, std::move(caches), cfg_.device.max_ctx, chunk_, snapshot_budget_,
        cfg_.verify_width, &mtp_width_, &mtp_costs_, snap_backend_, prompt_lookup_on() ? &lookup_policy_ : nullptr,
        Qwen4ExpRecallConfig{recall_mode_, recall_queries_, recall_tail_},
        image_input_ ? this : nullptr, std::move(image_encoder));
    // Its checkpoints are this backend's snapshots, which the disk session cache writes and reads.
    static_assert(Qwen4ExpBatchEngine::kPrefixCheckpoints == kMaxSlots, "one checkpoint per snapshot slot");
    batch_engine_->use_backend_snapshots(snapshots_.data(), displaced_.data());
    std::fprintf(stderr,
        "[qwen4exp-seq] independent-slot engine enabled: %d full %s caches, ctx=%d, chunk=%d\n",
        cfg_.max_concurrency, ggml_type_name(kv_type_), cfg_.device.max_ctx, chunk_);
    return true;
}

void Qwen4ExpBackend::print_ready_banner() const {
    const Qwen4ExpWeights & w = weights_;
    std::printf(
        "[qwen4exp-daemon] ready layers=%d linear=%d full=%d experts=%d/%d "
        "hc=%d/%d ple=%zu ngram=%d ctx=%d\n",
        w.n_layer,
        w.n_layer - w.n_layer / w.full_attention_interval,
        w.n_layer / w.full_attention_interval,
        w.n_expert_used, w.n_expert, w.n_hc, w.hc_lowrank,
        w.ple_layer_ids.size(), w.ple_ngram_size, cfg_.device.max_ctx);
    std::fflush(stdout);
}

bool Qwen4ExpBackend::park(ParkTarget target) {
    if (target != ParkTarget::TargetModel && target != ParkTarget::All) {
        return false;
    }
    if (parked_) return true;
    release_target();
    parked_ = true;
    std::printf("[qwen4exp] target parked\n");
    std::fflush(stdout);
    return true;
}

bool Qwen4ExpBackend::unpark(ParkTarget target) {
    if (target != ParkTarget::TargetModel && target != ParkTarget::All) {
        return false;
    }
    if (!parked_) return true;
    // The same bring-up as init (the resolved serving policy is kept), sized for the memory free now.
    if (!load_target()) {
        std::fprintf(stderr, "[qwen4exp] unpark failed; nothing stays resident\n");
        release_target();
        return false;
    }
    parked_ = false;
    std::printf("[qwen4exp] target unparked\n");
    std::fflush(stdout);
    return true;
}

// ── Residency ──────────────────────────────────────────────────────────
// Split mode holds two kinds of memory: the routed expert stacks on the expert device (71.7 GiB for Flash Next) and
// everything else on the target. A release of the target device keeps the stacks where they are, so bringing the
// model back uploads only the target's part (7 GiB) and rebuilds the caches. The layout found at first load (the
// fitted context, the slots, the attention layers moved to the expert device) is reused as it is, and the prefix
// snapshots and the sequence engine's checkpoints, which live in system memory, stay through the release (with
// LUCE_Q4_SNAPSHOT_DEVICE=1 putting them on the target, residency() refuses the release).

ModelBackend::Residency Qwen4ExpBackend::residency() const {
    Residency r;
    r.gpus.push_back(target_gpu());
    if (expert_gpu() >= 0) r.gpus.push_back(expert_gpu());
    if (cache_.kvflash || kvflash_pool_ > 0) {
        r.reason = "qwen4exp: --kvflash pages KV rows the release would drop";
    } else if (snap_host_ && snap_backend_ == backend_) {
        r.reason = "qwen4exp: prefix snapshots on the target GPU (LUCE_Q4_SNAPSHOT_DEVICE=1) would not survive the release";
    } else if (!backend_) {
        r.reason = "qwen4exp: not loaded";
    } else {
        r.supported = true;
        if (expert_gpu() >= 0) r.keepable.push_back(expert_gpu());
    }
    if (held_ != Held::all) r.released.push_back(target_gpu());
    if (held_ == Held::none && expert_gpu() >= 0) r.released.push_back(expert_gpu());
    auto size = [](ggml_backend_buffer_t b) -> size_t { return b ? ggml_backend_buffer_get_size(b) : 0; };
    size_t target = 0, expert = 0;
    if (held_ == Held::all) {
        target += size(weights_.buf) + size(weights_.mtp_vocab_buf) + size(slot_states_.buf);
        if (weights_.lora) target += weights_.lora->buffer_bytes();
        if (vision_) target += vision_->weight_bytes();
        target += size(cache_.buf);
        expert += size(cache_.remote_buf);
        for (const Qwen4ExpCache & c : seq_caches_) {
            target += size(c.buf);
            expert += size(c.remote_buf);
        }
    }
    expert += size(weights_.expert_buf) + size(weights_.expert_host_buf);   // the stacks in locked host memory too
    expert += size(weights_.kept_expert_buf) + size(weights_.kept_expert_host_buf);
    expert += weights_.expert_derived.total_bytes();        // output_tail on expert device
    expert += weights_.static_ahead_derived.total_bytes();  // static read-ahead routers on expert device
    for (ggml_backend_buffer_t b : kept_remote_bufs_) expert += size(b);   // K/V kept through a release
    r.bytes.push_back(expert_gpu() >= 0 ? target : target + expert);
    if (expert_gpu() >= 0) r.bytes.push_back(expert);
    return r;
}

void Qwen4ExpBackend::free_kept_remote_bufs() {
    for (ggml_backend_buffer_t b : kept_remote_bufs_) {
        if (b) ggml_backend_buffer_free(b);
    }
    kept_remote_bufs_.clear();
}

void Qwen4ExpBackend::release_device_state(bool keep_experts) {
    using clock = std::chrono::steady_clock;
    auto t = clock::now();
    auto lap = [&t]() {
        const auto now = clock::now();
        const double s = std::chrono::duration<double>(now - t).count();
        t = now;
        return s;
    };
    if (backend_) ggml_backend_synchronize(backend_);
    if (!keep_experts && weights_.expert_backend) ggml_backend_synchronize(weights_.expert_backend);
    snapshot_flush_deferred();   // a deferred snapshot is the live cache: save it before the cache goes
    tokens_.clear();             // the serial path's cache no longer holds them
    logits_.clear();
    free_drafter();
    if (batch_engine_) batch_engine_->release_device_state();
    const double s_engine = lap();
    free_kept_remote_bufs();
    auto free_cache = [&](Qwen4ExpCache & cache) {
        if (keep_experts) {
            // The expert device keeps this cache's rows buffer: freeing and allocating tens of GiB of shared
            // memory there costs about a second each way.
            kept_remote_bufs_.push_back(cache.remote_buf);
            cache.remote_buf = nullptr;
        }
        free_qwen4exp_cache(cache);
        cache = {};
    };
    free_cache(cache_);
    for (Qwen4ExpCache & cache : seq_caches_) free_cache(cache);
    free_qwen4exp_slot_states(slot_states_);
    slot_states_ = {};
    const double s_caches = lap();
    vision_.reset();
    free_qwen4exp_weights(weights_, keep_experts);
    const double s_weights = lap();
    // Release the target GPU's pools, graphs, streams, BLAS handles and static scratch so a peer process
    // takes the device cleanly with no lingering KFD queues or VRAM footprint under CWSR.
    if (backend_) {
        release_qwen4exp_gpu_thread_scratch(target_gpu());
        ggml_backend_cuda_release_device(backend_);
    }
    if (weights_.expert_backend) {
        if (keep_experts) {
            ggml_backend_cuda_trim_pool(weights_.expert_backend);
        } else {
            release_qwen4exp_gpu_thread_scratch(expert_gpu());
            ggml_backend_cuda_release_device(weights_.expert_backend);
        }
    }
    std::fprintf(stderr, "[qwen4exp] release stages: engine %.2f, caches %.2f, weights %.2f, pools %.2f s\n",
                 s_engine, s_caches, s_weights, lap());
}

bool Qwen4ExpBackend::release_gpus(const std::vector<int> & gpus, std::string & error) {
    const Residency r = residency();
    if (!r.supported) {
        error = r.reason;
        return false;
    }
    if (parked_) {
        error = "qwen4exp: parked";
        return false;
    }
    auto named = [&](int gpu) { return gpus.empty() || std::find(gpus.begin(), gpus.end(), gpu) != gpus.end(); };
    const bool split = expert_gpu() >= 0;
    const bool experts_go = !split || named(expert_gpu());
    const Held want = experts_go ? Held::none : named(target_gpu()) ? Held::experts : Held::all;
    // A release only reduces what is held (all, then experts, then none): GPUs this model does not hold are a
    // no-op, never a way back to Held::all without a reinstate.
    if ((int) want <= (int) held_) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (held_ == Held::all) {
        release_device_state(/*keep_experts=*/want == Held::experts);
    } else {   // experts -> none
        if (weights_.expert_backend) ggml_backend_synchronize(weights_.expert_backend);
        free_qwen4exp_weights(weights_, /*keep_experts=*/false);
        free_kept_remote_bufs();
        if (weights_.expert_backend) {
            release_qwen4exp_gpu_thread_scratch(expert_gpu());
            ggml_backend_cuda_release_device(weights_.expert_backend);
        }
    }
    held_ = want;
    std::fprintf(stderr, "[qwen4exp] released %s in %.2f s\n",
                 held_ == Held::experts ? "the target device (the expert stacks stay)" : "every device",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

bool Qwen4ExpBackend::reinstate(std::string & error) {
    if (held_ == Held::all) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const int frozen_chunk = chunk_;
    auto fail = [&](const std::string & why) {
        error = "qwen4exp: " + why;
        std::fprintf(stderr, "[qwen4exp] reinstate failed: %s; nothing stays on the GPUs\n", why.c_str());
        release_device_state(/*keep_experts=*/false);
        held_ = Held::none;
        return false;
    };
    std::vector<std::pair<const char *, double>> stages;
    auto lap = [&, t = t0](const char * name) mutable {
        const auto now = std::chrono::steady_clock::now();
        stages.emplace_back(name, std::chrono::duration<double>(now - t).count());
        t = now;
    };
    if (!load_qwen4exp_gguf(cfg_.model_path, backend_, weights_,
                            cfg_.verify_width == 1 ? "0" : cfg_.draft_path.value_or(""),
                            QWEN4EXP_MTP_VOCAB, cfg_.ple_path.value_or(""),
                            cfg_.max_concurrency, cfg_.device.max_ctx, kv_type_,
                            expert_layout_)) {
        return fail(std::string("model load failed: ") + luce_last_error());
    }
    lap("load");
    if (!load_vision()) {
        return fail("vision projector load failed");
    }
    lap("vision");
    if (!cfg_.loras.empty()) {
        std::string lora_err;
        const auto target_map = build_qwen4exp_lora_target_map(weights_);
        if (!load_or_reload_lora_adapters(cfg_.loras, "qwen4exp", target_map, backend_,
                                          weights_.lora, lora_digests_, lora_err)) {
            return fail(lora_err);
        }
        lap("lora");
    }
    load_qwen4exp_output_tail(weights_, backend_);
    lap("tail");
    // The context, the slots and the attention layers on the expert device are the ones found at first load.
    if (!create_main_cache()) return fail("cache creation failed");
    lap("cache");
    if (remote_layers_ && !move_qwen4exp_attention(weights_, remote_layers_)) {
        return fail("moving attention to the expert device failed");
    }
    lap("attention");
    // Reattach retained static read-ahead routers before chunk planning so the
    // memory probe and cached-plan parity check match the actual decode/verify
    // graph that will run after load_hot_experts().
    if (!weights_.hot && (cfg_.expert_placement_path.empty() || cfg_.max_concurrency > 1) &&
        !weights_.static_ahead_router.empty()) {
        weights_.ahead_router = weights_.static_ahead_router;
        weights_.ahead_ids = weights_.static_ahead_ids;
    }
    if (!try_cached_plan(/*has_hot=*/false, chunk_, snapshot_budget_)) {
        chunk_ = plan_chunk();
    }
    if (chunk_ <= 0) return fail("insufficient prefill memory at the fitted context");
    lap("plan");
    if (!load_hot_experts()) return fail("hot experts failed");
    lap("hot");
    if (cfg_.max_concurrency > 1) {
        if (!create_seq_caches()) return fail("full-cache slot allocation failed");
        if (batch_engine_) batch_engine_->reinstate_device_state(chunk_);
    }
    lap("slots");
    if (chunk_ != frozen_chunk) {
        std::fprintf(stderr, "[qwen4exp] prompt chunk %d (was %d at first load)\n", chunk_, frozen_chunk);
    }
    free_kept_remote_bufs();   // none should be left
    held_ = Held::all;
    std::string detail;
    for (const auto & [name, sec] : stages) {
        char buf[48];
        std::snprintf(buf, sizeof(buf), "%s%s %.2f", detail.empty() ? "" : ", ", name, sec);
        detail += buf;
    }
    std::fprintf(stderr, "[qwen4exp] reinstated in %.2f s (%s)\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), detail.c_str());
    return true;
}

GenerateResult Qwen4ExpBackend::generate_impl(const GenerateRequest & req,
                                              const DaemonIO & io) {
    snapshot_flush_deferred();
    tokens_.clear(); logits_.clear();
    if (!parked_) reset_qwen4exp_state(backend_, cache_);
    return run(req, io, 0);
}

GenerateResult Qwen4ExpBackend::run(const GenerateRequest & req, const DaemonIO & raw_io, int restored, int restore_slot) {
    GenerateResult result;
    result.restored_prefix_tokens = restored;
    const DaemonIO io = raw_io.with_token_callback(req.on_token);
    // A failed graph may have changed recurrent state. Never publish it.
    struct Guard {
        Qwen4ExpBackend & b;
        bool complete = false;
        ~Guard() { if (!complete) { b.tokens_.clear(); b.logits_.clear(); } }
    } guard{*this};
    if (parked_) {
        result.fail(GenerateErrorCode::ModelParked, "qwen4exp target is parked");
        return result;
    }
    if (req.prompt.empty()) {
        result.fail(GenerateErrorCode::PrefillFailed, "empty prompt");
        return result;
    }
    if (req.prompt.size() > (size_t) cache_.max_ctx ||
        (int64_t) req.prompt.size() + std::max(0, req.n_gen - 1) > cache_.max_ctx) {
        result.fail(GenerateErrorCode::ContextOverflow, "qwen4exp request exceeds max_ctx");
        return result;
    }

    Qwen35ImageRows image_rows;
    if (req.images) {
        const auto * prompt = dynamic_cast<const Qwen35ImagePrompt *>(req.images.get());
        std::string image_error = "image binding does not match the prompt";
        if (!prompt || !prompt->matches(req.prompt) ||
            !encode_images(*prompt, image_rows, image_error)) {
            result.fail(GenerateErrorCode::BackendSpecific, image_error);
            return result;
        }
        cache_.rope.set_prompt(prompt->positions, prompt->first_image_begin());
    } else if (restored == 0) {
        cache_.rope.clear();
    }

    std::vector<float> logits = logits_;
    const int chunk = chunk_;
    int pos = restored;
    // LUCE_Q4_INDEXER_RECALL: the forwards of the prompt's last recall_queries_ tokens append their indexer queries
    // to recall_q; a cut starts a forward exactly there.
    const bool recall_on = recall_mode_ > 0 && cache_.recall_queries > 0;
    const int pool_tokens = cache_.kvflash ? cache_.kvflash->pool_tokens() : 0;
    const bool recall = recall_on && q4_recall_pages((int) req.prompt.size(), pool_tokens);
    cache_.recall_q_n = 0;
    std::optional<ScopedScoreHook> recall_hook;
    std::vector<float> recall_scores;
    // LUCE_Q4_RECALL_TAIL (mode 2, past the pool): prefill the prompt's last recall_tail_ tokens twice. The first pass
    // captures the queries recall ranks the chunks by; the state then rolls back to the tail's start, and the second
    // pass attends to the recalled chunks, which the decode keeps.
    const bool tail_armed = recall_on && recall_mode_ == 2 && cache_.kvflash;
    const Q4TailPath tail_path = tail_armed
        ? q4_recall_tail_path(pos, (int) req.prompt.size(), recall_tail_, pool_tokens, req.n_gen) : Q4TailPath::Off;
    int tail_pos = tail_path == Q4TailPath::TwoPass
        ? q4_recall_tail_pos(pos, (int) req.prompt.size(), recall_tail_, pool_tokens) : -1;
    Qwen4ExpSnapshot tail_snap;
    const auto drop_tail = [&] { free_qwen4exp_snapshot(tail_snap); tail_snap_bytes_ = 0; };
    struct TailSnapFree { const decltype(drop_tail) & drop; ~TailSnapFree() { drop(); } } tail_free{drop_tail};
    Qwen4ExpMtpPending tail_mtp;
    // One [q4-tail] line per mode-2 request, written when it leaves: the path that ran and how the prefill ended.
    struct TailLog {
        bool armed;
        Q4TailPath path;
        Q4TailStage stage = Q4TailStage::Planned;
        const char * status = "failed";
        bool recalled = false;
        int prompt, restored, pool, tail;
        ~TailLog() {
            if (armed)
                std::fprintf(stderr, "[q4-tail] %s status=%s recalled=%d (prompt=%d restored=%d pool=%d tail=%d)\n",
                             q4_tail_outcome(path, stage), status, (int) recalled, prompt, restored, pool, tail);
        }
    };
    TailLog tail_log{tail_armed, tail_path, Q4TailStage::Planned, "failed", false,
                     (int) req.prompt.size(), pos, pool_tokens, recall_tail_};

    // MTP speculation (sidecar loaded, default graph, a budget that leaves room for a draft): the draft head
    // predicts x_{p+2} from the pair (h_p, x_{p+1}), h_p being the trunk's final HC residual at p. The pairs not yet
    // run through the draft layer are pending (a pair's token arrives with the next forward).
    const bool mtp = qwen4exp_verify_supported(cache_);
    const bool spec = !req.force_ar_decode && req.n_gen > 2 && mtp;
    const size_t hd = (size_t) weights_.n_embd * weights_.n_hc;
    std::vector<float> hidden;
    Qwen4ExpMtpPending mtp_pending;
    mtp_pending.pos = std::max(0, pos - 1);
    if (mtp && pos > 0) {
        mtp_pending.h.resize(hd);
        ggml_backend_tensor_get(cache_.mtp_prev_hidden, mtp_pending.h.data(), 0, hd * sizeof(float));
    }

    // Each restore point starts a chunk in both cold and resumed requests.
    // Capture cuts are restore points too, including a one-token interval.
    const int snap_cut = req.snap_slot >= 0 ? req.snap_pos : -1;
    std::vector<int> cuts = q4_prefill_cuts(req.restore_points, pos, snap_cut,
                                            recall ? (int) req.prompt.size() - recall_queries_ : -1, tail_pos);
    auto capture = [&]() {
        if (req.snap_slot >= 0 && req.snap_pos == pos) snapshot_save_replacing(req.snap_slot, restore_slot);
    };

    const auto t_pre0 = std::chrono::steady_clock::now();
    auto chunk_end = [&](int offset) {
        int end = offset + std::min(chunk, (int) req.prompt.size() - offset);
        const auto cut = std::upper_bound(cuts.begin(), cuts.end(), offset);
        if (cut != cuts.end()) end = std::min(end, *cut);
        return end;
    };
    // Exactly one host-only gather ahead. A future joins before returning on
    // failure/cancellation, so neither the prompt nor the reader can be freed
    // while a worker is using it. No GPU or cache mutation on that thread.
    auto prepare = [&](int offset) {
        const int n_tok = chunk_end(offset) - offset;
        const int start = std::max(0, offset - std::max(0, weights_.ple_ngram_size - 1));
        std::vector<int32_t> prev(req.prompt.begin() + start, req.prompt.begin() + offset);
        Qwen4ExpInputs out = qwen4exp_prepare_inputs(weights_, req.prompt.data() + offset, n_tok, prev);
        if (out.ok && image_rows.prompt) {
            image_rows.overwrite(out.emb.data(), offset, n_tok, weights_.n_embd);
        }
        return out;
    };
    capture();
    auto inputs = pos < (int) req.prompt.size() ? prepare(pos) : Qwen4ExpInputs{};
    bool replay = false;   // the second tail pass: prompt chunks attend the pool densely
    bool rewind_failed = false;
    auto tail_rewind = [&]() {
        if (!tail_snap.buf) return false;
        run_indexer_recall(recall_hook, tail_pos, &recall_scores);
        tail_log.recalled = recall_hook.has_value();
        if (!recall_hook) {   // the pool is as the first pass left it: the replay would reproduce that pass exactly
            tail_log.stage = Q4TailStage::NothingRecalled;
            drop_tail();
            return false;
        }
        const bool ok = restore_qwen4exp_snapshot(backend_, tail_snap, cache_, nullptr, false, /*refill_pager=*/false);
        tail_log.stage = ok ? Q4TailStage::Rewound : Q4TailStage::RewindFailed;
        drop_tail();
        if (!ok) {
            rewind_failed = true;
            return false;
        }
        pos = tail_pos;
        tail_pos = -1;
        replay = true;
        cuts = q4_prefill_cuts(req.restore_points, pos, snap_cut, -1, -1);
        tokens_.resize((size_t) pos);
        mtp_pending = tail_mtp;
        cache_.recall_q_n = 0;
        inputs = prepare(pos);
        return true;
    };
    while (pos < (int) req.prompt.size() || tail_rewind()) {
        if (io.is_cancelled()) {
            tail_log.status = "cancelled";
            result.fail(GenerateErrorCode::Cancelled, "cancelled during prefill");
            return result;
        }
        if (pos == tail_pos && !tail_snap.buf) {
            if (save_qwen4exp_snapshot(backend_, snap_backend_, cache_, tail_snap)) {
                tail_mtp = mtp_pending;
                // Past the pool it holds the point state alone. On a GPU with its own memory (LUCE_Q4_SNAPSHOT_DEVICE)
                // captures leave it room while it lives, so it never takes memory the allowance promised them.
                tail_snap_bytes_ = snap_host_ && snap_backend_ == backend_
                                 ? ggml_backend_buffer_get_size(tail_snap.buf) : 0;
            } else {
                tail_pos = -1;
                tail_log.stage = Q4TailStage::SnapFailed;
            }
        }
        const int end = chunk_end(pos);
        const int n = end - pos;
        std::future<Qwen4ExpInputs> pending;
        if (end < (int) req.prompt.size()) pending = std::async(std::launch::async, prepare, end);
        const bool mtp_prefill = mtp && n > 1;
        // Every forward inside the last recall_queries_ tokens appends its queries: restore points (the prefix
        // snapshot sits before the reply template) split that span, and its last forward alone holds ~6 template
        // tokens. A one-row forward (no capture path) restarts the run so the captured positions stay contiguous,
        // unless it is the last: the rows before it stay.
        const bool in_tail = recall && !recall_hook && pos >= (int) req.prompt.size() - recall_queries_;
        if (in_tail && q4_recall_run_breaks(n, end, (int) req.prompt.size())) cache_.recall_q_n = 0;
        cache_.recall_capture = in_tail && n > 1;
        const bool captured = cache_.recall_capture;
        cache_.pool_prompt_dense = replay;
        const Qwen4ExpForwardResult r = qwen4exp_forward(
            backend_, weights_, cache_, req.prompt.data() + pos, n, pos, logits, mtp ? &hidden : nullptr,
            false, mtp_prefill, &inputs);
        cache_.recall_capture = false;
        cache_.pool_prompt_dense = false;
        if (!r.ok) {
            result.fail(GenerateErrorCode::PrefillFailed, "qwen4exp prefill forward failed");
            return result;
        }
        if (captured) {
            if (cache_.recall_q_n == 0) cache_.recall_q_pos0 = pos;
            cache_.recall_q_n += n;
        }
        if (mtp_prefill) {
            mtp_pending.h.swap(hidden);
            mtp_pending.pos = pos + n - 1;
        } else if (mtp) {   // single-row chunk: retain the original catch-up path
            mtp_pending.tok.assign(req.prompt.begin() + pos + (pos == 0 ? 1 : 0), req.prompt.begin() + pos + n);
            mtp_pending.h.insert(mtp_pending.h.end(), hidden.begin(), hidden.end());
            const float * emb_override = (pos > 0 && inputs.emb.size() == (size_t) weights_.n_embd)
                ? inputs.emb.data() : nullptr;
            if (!qwen4exp_mtp_catch_up(backend_, weights_, cache_, mtp_pending, 0,
                                       std::numeric_limits<int>::max(), emb_override)) {
                result.fail(GenerateErrorCode::PrefillFailed, "qwen4exp MTP catch-up failed");
                return result;
            }
            ggml_backend_tensor_set(cache_.mtp_prev_hidden, mtp_pending.h.data(), 0, hd * sizeof(float));
            cache_.mtp_prev_pos = pos;
        }
        pos += n;
        tokens_.insert(tokens_.end(), req.prompt.begin() + pos - n, req.prompt.begin() + pos);
        logits_ = logits;
        capture();
        if (io.is_cancelled()) {
            tail_log.status = "cancelled";
            result.fail(GenerateErrorCode::Cancelled, "cancelled during prefill");
            return result;
        }
        if (pending.valid()) inputs = pending.get();
    }
    if (rewind_failed) {
        // restore_qwen4exp_snapshot may have truncated the pager or partially overwritten device state before failing.
        // Fail closed and reset cache state instead of decoding on corrupted state.
        reset_qwen4exp_state(backend_, cache_);
        tokens_.clear();
        logits_.clear();
        tail_log.status = "rewind-failed";
        result.fail(GenerateErrorCode::PrefillFailed, "qwen4exp recall tail rewind failed");
        return result;
    }
    tail_log.status = "ok";
    const auto t_pre1 = std::chrono::steady_clock::now();
    result.prefill_s = std::chrono::duration<double>(t_pre1 - t_pre0).count();
    if (req.n_gen <= 0) {
        guard.complete = true;
        result.succeed();
        return result;
    }

    if (recall && !recall_hook && tail_log.stage != Q4TailStage::NothingRecalled) {
        run_indexer_recall(recall_hook, -1, &recall_scores);
    }
    tail_log.recalled = recall_hook.has_value();

    std::mt19937_64 rng(request_rng_seed(req.sampler));
    std::vector<int32_t> history = req.prompt;
    auto sample = [&](const float * row) {
        return (int32_t) sample_logits(row, weights_.n_vocab, req.sampler, history, rng);
    };
    ThinkingBudget budget(req.budget_hook, req.n_gen);
    bool cancelled = false;
    // MTP compares this substituted token with its draft before retaining the
    // next row, so matching forced drafts are safe and mismatches cut the block.
    // False ends generation. The same controller also owns the prefill seed.
    auto commit = [&](int32_t & tok) {
        tok = budget.apply(tok).token;
        result.budget_forced_close = budget.forced_close();
        result.tokens.push_back(tok);
        io.emit(tok);
        if (io.is_cancelled()) {
            cancelled = true;
            return false;
        }
        return tok != weights_.eos_id && tok != weights_.eos_chat_id && (int) result.tokens.size() < req.n_gen;
    };

    long long drafts = 0, accepted = 0, steps = 0;
    std::array<long long, QWEN4EXP_MTP_MAX_VERIFY> width_steps{};
    const int decode_ctx = pos;
    const bool adaptive = spec && cfg_.verify_width == 0;
    if (adaptive) {
        mtp_costs_.load(mtp_width_, decode_ctx);
        mtp_width_.carry_acceptance(QWEN4EXP_MTP_CARRIED_TRIALS);
    }
    const bool use_lookup = adaptive && prompt_lookup_on();
    long long lookup_rounds = 0, lookup_drafts = 0, lookup_accepted = 0;
    double draft_s = 0.0;
    auto verify_graphs = [&](uint64_t Qwen4ExpDecodeWorkspace::*count) {
        uint64_t n = 0;
        for (const auto & ws : cache_.verify_workspace) n += ws.*count;
        return n;
    };
    auto draft_graphs = [&](uint64_t Qwen4ExpDecodeWorkspace::*count) {
        uint64_t n = 0;
        for (const auto & ws : cache_.mtp_catchup_workspace) n += ws.*count;
        for (const auto & ws : cache_.mtp_rank_workspace) n += ws.*count;
        return n;
    };
    const uint64_t builds0 = verify_graphs(&Qwen4ExpDecodeWorkspace::builds);
    const uint64_t replays0 = verify_graphs(&Qwen4ExpDecodeWorkspace::replays);
    const uint64_t draft_builds0 = draft_graphs(&Qwen4ExpDecodeWorkspace::builds);
    const uint64_t draft_replays0 = draft_graphs(&Qwen4ExpDecodeWorkspace::replays);
    const auto t_dec0 = std::chrono::steady_clock::now();
    int32_t next = sample(logits.data());
    bool more = req.n_gen > 0 && commit(next);
    const uint64_t vocab_owner = (mtp && spec && more) ? weights_.mtp_vocab_dyn.alloc_owner() : 0;
    if (mtp) {
        mtp_pending.tok.assign(1, next);
        if (vocab_owner != 0) {
            qwen4exp_mtp_vocab_reset(backend_, weights_, vocab_owner,
                                     req.prompt.data(), (int) req.prompt.size());
            qwen4exp_mtp_vocab_observe(backend_, weights_, vocab_owner, &next, 1);
        }
    }
    if (use_lookup) {   // the sequence so far: the prompt and the next input
        lookup_.reset();
        lookup_.append(history.data(), history.size());
        lookup_.append(&next, 1);
    }
    // Each trunk row sampled (lazily, in qwen4exp_mtp_step) updates history and applies the budget hook exactly
    // once per emitted token. No RNG draws for unvisited verify rows, and no reads of them: a greedy request takes
    // each row's pick from the device (tok already holds it, the host scan's pick); a top_k draw first tries the
    // row's top candidates, the same draw sample_logits makes from the whole row, which it reads only when the
    // candidates cannot settle the cut. Kill switch: LUCE_GPU_ARGMAX=0 reads every row back.
    const Qwen4ExpRows rows = qwen4exp_rows_for(req.sampler, decode_check_ != nullptr);
    const int top_n = rows == Qwen4ExpRows::lazy ? sample_logits_top_n(req.sampler, weights_.n_vocab) : 0;
    int top_rows = 0, top_misses = 0;
    auto sample_row = [&](int32_t fed, const Qwen4ExpRow & row, int32_t & tok) {
        history.push_back(fed);
        if (!row.picked) {
            const int t = row.top_n > 0 ? sample_logits_top(row.top_vals, row.top_ids, row.top_n, weights_.n_vocab,
                                                            req.sampler, history, rng) : -1;
            top_rows += row.top_n > 0;
            top_misses += row.top_n > 0 && t < 0;
            tok = t >= 0 ? t : sample(row.logits());
        }
        return commit(tok);
    };
    auto on_drafts = [&](std::vector<int32_t> & draft_tokens) {
        if (decode_check_) decode_check_(true, draft_tokens, mtp_pending.h);
    };
    const bool mid_recall_on = recall_mode_ == 2 && cache_.kvflash && cache_.pool_qsa && cache_.recall_queries > 0;
    const int prompt_chunks = cache_.kvflash
        ? ((int) req.prompt.size() + cache_.kvflash->chunk_tokens() - 1) / cache_.kvflash->chunk_tokens() : 0;
    const int mid_recall_stride = std::min(16, std::max(1, cache_.recall_queries - QWEN4EXP_MTP_MAX_VERIFY));
    cache_.decode_recall_n = 0;
    cache_.decode_recall_pos0 = pos;
    int mid_probes = 0, mid_page_ins = 0;
    double mid_recall_ms = 0.0;
    while (more) {
        const int max_k = spec ? std::min(req.n_gen - (int) result.tokens.size() - 1, cache_.max_ctx - pos - 1) : 0;
        Qwen4ExpMtpStep step;
        std::array<int32_t, QWEN4EXP_MTP_MAX_DRAFT> look{};
        int look_match = 0;
        PromptLookupPolicy::Pick pick;
        if (use_lookup && max_k > 0) {
            const int look_k = lookup_.propose(std::min(max_k, cache_.mtp_draft), look.data(), look_match);
            if (look_k > 0) {
                pick = lookup_policy_.choose(mtp_width_.next_width_cost_aware({}, cache_.mtp_draft + 1), look_k,
                                             look_match);
            }
        }
        Qwen4ExpStochasticSpec stoch;
        stoch.sampler = &req.sampler;
        stoch.history = &history;
        stoch.rng = &rng;
        stoch.on_token = commit;
        if (!qwen4exp_mtp_step(backend_, weights_, cache_, pos, next, max_k, adaptive ? &mtp_width_ : nullptr,
                               mtp ? &mtp_pending : nullptr, sample_row, logits, step, on_drafts,
                               pick.lookup ? look.data() : nullptr, pick.lookup ? pick.width - 1 : 0,
                               rows, top_n, decode_check_ ? nullptr : &stoch)) {
            result.fail(GenerateErrorCode::DecodeFailed, step.error);
            return result;
        }
        if (use_lookup && step.k > 0) {
            lookup_policy_.observe(step.lookup, step.k + 1, step.decision.n_accepted, look_match, step.round_ms);
            if (step.lookup) {
                ++lookup_rounds;
                lookup_drafts += step.k;
                lookup_accepted += step.decision.n_accepted;
            }
        }
        if (use_lookup) lookup_.append(step.decision.emitted.data(), (size_t) step.decision.n_emitted);
        more = step.more;
        ++steps;
        ++width_steps[step.k];
        drafts += step.k;
        accepted += step.decision.n_accepted;
        draft_s += step.draft_s;
        const int retained = step.decision.n_emitted;
        if (vocab_owner != 0 && more && retained > 0) {
            qwen4exp_mtp_vocab_observe(backend_, weights_, vocab_owner,
                                       step.decision.emitted.data(), retained);
        }
        next = step.decision.emitted[retained - 1];
        if (rows == Qwen4ExpRows::all) {
            logits_.assign(logits.begin() + (size_t) (retained - 1) * weights_.n_vocab,
                           logits.begin() + (size_t) retained * weights_.n_vocab);
        } else if (!step.more) {
            logits_.swap(logits);   // the last emitted row
        }
        pos += retained;
        if (mid_recall_on) {
            cache_.decode_recall_n += retained;
            if (more && cache_.decode_recall_n >= mid_recall_stride) {
                if (q4_recall_pages(pos, pool_tokens)) {
                    if (!recall_hook) recall_hook.emplace(*cache_.kvflash);
                    mid_page_ins += qwen4exp_mid_decode_recall(
                        backend_, weights_, cache_, recall_scores, prompt_chunks, /*max_page_ins=*/8, &mid_recall_ms);
                    ++mid_probes;
                }
                cache_.decode_recall_n = 0;
                cache_.decode_recall_pos0 = pos;
            }
        }
        if (decode_check_) decode_check_(false, mtp_pending.tok, logits_);
    }
    if (mid_probes > 0) {
        std::fprintf(stderr, "[q4-mid-recall] probes=%d page_ins=%d ms=%.1f\n",
                     mid_probes, mid_page_ins, mid_recall_ms);
    }
    if (adaptive) mtp_costs_.store(mtp_width_, decode_ctx);
    if (cancelled) {
        result.fail(GenerateErrorCode::Cancelled, "cancelled during decode");
        return result;
    }
    // Replace speculative MTP rows with committed trunk pairs. Keep exactly
    // one pending hidden row: x[cur_pos] is still unknown to the live cache.
    // An AR retry runs no drafts and leaves one pair per decoded token, so the
    // catch-up goes in prompt-chunk-sized forwards. It only serves later drafts
    // and snapshots: if it fails, the text stands, and the MTP state is marked
    // incomplete so no snapshot of this sequence is published.
    if (mtp) {
        const int pairs = (int) mtp_pending.tok.size() - 1;
        if (qwen4exp_mtp_catch_up(backend_, weights_, cache_, mtp_pending, 1, chunk)) {
            ggml_backend_tensor_set(cache_.mtp_prev_hidden, mtp_pending.h.data(), 0, hd * sizeof(float));
            cache_.mtp_prev_pos = pos - 1;
        } else {
            std::fprintf(stderr, "[qwen4exp-mtp] checkpoint catch-up of %d pairs failed; this sequence keeps "
                                 "its text but publishes no snapshot\n", pairs);
            cache_.mtp_prev_pos = -1;
        }
    }
    tokens_ = std::move(history);
    const auto t_dec1 = std::chrono::steady_clock::now();
    result.decode_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
    result.spec_decode_ran = drafts > 0;
    result.accept_rate = drafts > 0 ? (float) accepted / (float) drafts : 0.0f;
    if (drafts > 0) {
        const double decoded = (double) result.tokens.size() - 1.0;   // the first token came from the prefill
        std::string width_costs;   // the measured step cost of each timed width, ms
        for (int w = 2; w <= QWEN4EXP_MTP_MAX_VERIFY; ++w) {
            const float ms = mtp_width_.measured_costs()[(size_t) w];
            if (!std::isfinite(ms)) continue;
            char item[24];
            std::snprintf(item, sizeof(item), "%s%d:%.1f", width_costs.empty() ? "" : ",", w, ms);
            width_costs += item;
        }
        std::fprintf(stderr,
            "[qwen4exp-mtp] k=%d drafts=%lld accepted=%lld rate=%.3f tokens_per_step=%.3f draft_ms=%.2f decode=%.2f tok/s "
            "adaptive=%d steps_k1=%lld steps_k2=%lld steps_k3=%lld steps_k4=%lld steps_k5=%lld steps_k6=%lld steps_k7=%lld "
            "verify_builds=%llu verify_replays=%llu draft_builds=%llu draft_replays=%llu width_ms=%s "
            "lookup=%d lookup_rounds=%lld lookup_drafts=%lld lookup_accepted=%lld top_n=%d top_rows=%d top_misses=%d\n",
            cache_.mtp_draft, drafts, accepted, (double) accepted / (double) drafts, steps > 0 ? decoded / (double) steps : 0.0,
            1e3 * draft_s / (double) drafts, result.decode_s > 0.0 ? decoded / result.decode_s : 0.0,
            (int) adaptive, width_steps[1], width_steps[2], width_steps[3], width_steps[4],
            width_steps[5], width_steps[6], width_steps[7],
            (unsigned long long) (verify_graphs(&Qwen4ExpDecodeWorkspace::builds) - builds0),
            (unsigned long long) (verify_graphs(&Qwen4ExpDecodeWorkspace::replays) - replays0),
            (unsigned long long) (draft_graphs(&Qwen4ExpDecodeWorkspace::builds) - draft_builds0),
            (unsigned long long) (draft_graphs(&Qwen4ExpDecodeWorkspace::replays) - draft_replays0),
            width_costs.c_str(), (int) use_lookup, lookup_rounds, lookup_drafts, lookup_accepted, top_n, top_rows,
            top_misses);
    }

    guard.complete = true;
    result.succeed();
    return result;
}

bool Qwen4ExpBackend::snapshot_save(int slot) {
    return snapshot_save_replacing(slot, -1);
}

bool Qwen4ExpBackend::snapshot_save_replacing(int slot, int source) {
    if (slot < 0 || slot >= kMaxSlots || tokens_.empty() ||
        tokens_.size() != (size_t) cache_.cur_pos || logits_.empty() ||
        (cache_.mtp_k && cache_.mtp_prev_pos != cache_.cur_pos - 1)) return false;
    if (cache_.rope.has_images() &&
        (cache_.rope.first_image_begin <= 0 || cache_.cur_pos > cache_.rope.first_image_begin)) {
        return false;
    }
    snapshot_free(slot);
    // Only replace the restored ancestor, and only under pressure. Plan the
    // replacement before freeing it; an oversized or unrelated capture must
    // not destroy the checkpoint we already have.
    if (!snapshot_fits(slot) && source >= 0 && snapshot_used(source) &&
        snapshots_[source].tokens.size() < tokens_.size() &&
        std::equal(snapshots_[source].tokens.begin(), snapshots_[source].tokens.end(), tokens_.begin()) &&
        snapshot_fits(slot, source)) {
        std::fprintf(stderr, "[qwen4exp-snap] replace ancestor slot=%d pos=%d with slot=%d pos=%d\n",
                     source, snapshot_cur_pos(source), slot, cache_.cur_pos);
        snapshot_free(source);
    }
    if (!snapshot_fits(slot)) return false;
    auto & s = snapshots_[slot];
    const Qwen4ExpSnapshot * ancestor = nullptr;
    for (int i = 0; i < kMaxSlots; ++i) {
        if (i == slot) continue;
        const auto & cand = snapshots_[i];
        if (!cand.buf || cand.state_only || cand.rows_in_pager || cand.kvflash_snap || cand.cur_pos <= 0 ||
            cand.cur_pos > cache_.cur_pos || cand.indexer_blocks > cache_.indexer_blocks) continue;
        if (cand.tokens.size() != (size_t) cand.cur_pos || cand.tokens.size() > tokens_.size()) continue;
        if (!std::equal(cand.tokens.begin(), cand.tokens.end(), tokens_.begin())) continue;
        if (!ancestor || cand.cur_pos > ancestor->cur_pos) ancestor = &cand;
    }
    if (!save_qwen4exp_snapshot(backend_, snap_backend_, cache_, s, ancestor)) return false;
    s.rope.clear();   // prefix snapshots are pure text and never cross an image
    s.tokens = tokens_;
    s.logits = logits_;
    std::fprintf(stderr, "[qwen4exp-snap] slot=%d pos=%d bytes=%zu\n",
                 slot, s.cur_pos, ggml_backend_buffer_get_size(s.buf));
    return true;
}

bool Qwen4ExpBackend::snapshot_save_deferred(int slot) {
    if (slot < 0 || slot >= kMaxSlots || tokens_.empty() ||
        tokens_.size() != (size_t) cache_.cur_pos || logits_.empty() ||
        (cache_.mtp_k && cache_.mtp_prev_pos != cache_.cur_pos - 1)) return false;
    if (cache_.rope.has_images() &&
        (cache_.rope.first_image_begin <= 0 || cache_.cur_pos > cache_.rope.first_image_begin)) {
        return false;
    }
    snapshot_flush_deferred();
    snapshot_free(slot);
    if (!snapshot_fits(slot)) return false;
    live_slot_ = slot;
    return true;
}

void Qwen4ExpBackend::snapshot_flush_deferred() {
    const int slot = live_slot_;
    live_slot_ = -1;
    if (slot >= 0) snapshot_save(slot);
}

void Qwen4ExpBackend::snapshot_free(int slot) {
    if (slot < 0 || slot >= kMaxSlots) return;
    if (slot == live_slot_) live_slot_ = -1;
    free_qwen4exp_snapshot(snapshots_[slot]);
}

OwnedSnapshot Qwen4ExpBackend::snapshot_copy(int slot) const {
    // The live state of a deferred save is copied out by snapshot_flush_deferred first.
    if (slot < 0 || slot >= kMaxSlots || slot == live_slot_) return {};
    return export_qwen4exp_snapshot(disk_layout_, snapshots_[slot]);
}

OwnedSnapshot Qwen4ExpBackend::snapshot_detach(int slot) {
    if (slot < 0 || slot >= kMaxSlots) return {};
    if (slot == live_slot_) snapshot_flush_deferred();
    return take_qwen4exp_snapshot(disk_layout_, snapshots_[slot]);
}

OwnedSnapshot Qwen4ExpBackend::snapshot_take_displaced(int slot) {
    if (slot < 0 || slot >= kMaxSlots) return {};
    return take_qwen4exp_snapshot(disk_layout_, displaced_[slot]);
}

void Qwen4ExpBackend::snapshot_drop_displaced(int slot) {
    if (slot >= 0 && slot < kMaxSlots) free_qwen4exp_snapshot(displaced_[slot]);
}

bool Qwen4ExpBackend::snapshot_adopt(int slot, ggml_context * ctx, ggml_backend_buffer_t buf, int cur_pos,
                                     int32_t last_tok) {
    if (slot < 0 || slot >= kMaxSlots || !ctx || !buf || !snap_backend_) return false;
    snapshot_free(slot);
    OwnedSnapshot read(ctx, buf, cur_pos, last_tok);
    if (import_qwen4exp_snapshot(snap_backend_, cache_, read, snapshots_[slot])) {
        return true;   // the import took `read`'s buffer, or copied it and `read` frees it
    }
    read.release();   // the caller frees what it handed over
    return false;
}

bool Qwen4ExpBackend::snapshot_used(int slot) const {
    return slot >= 0 && slot < kMaxSlots && (slot == live_slot_ || snapshots_[slot].buf);
}

int Qwen4ExpBackend::snapshot_cur_pos(int slot) const {
    if (!snapshot_used(slot)) return 0;
    return slot == live_slot_ ? cache_.cur_pos : snapshots_[slot].cur_pos;
}

size_t Qwen4ExpBackend::snapshot_bytes_estimate(int tokens) const {
    return snapshot_bytes(tokens, /*rows=*/true);
}

ModelBackend::MemoryReport Qwen4ExpBackend::memory_report() const {
    MemoryReport report = memory_report_for(
        cache_, seq_caches_, slot_states_, snapshots_.data(), kMaxSlots,
        live_slot_, displaced_.data(), &kept_remote_bufs_);
    if (report.available) {
        if (batch_engine_) {
            report.cache.live_tokens = -1;
            batch_engine_->append_live_slots(report.cache.slots);
        } else if (cache_.buf && live_slot_ >= 0 && live_slot_ < kMaxSlots) {
            report.snapshots.push_back(
                {live_slot_, cache_.cur_pos, /*bytes=*/0,
                 /*host=*/false, /*host_copy_bytes=*/0, /*live_slot=*/0});
        }
        report.cache.host_state_bytes +=
            (uint64_t) (tokens_.capacity() * sizeof(int32_t)) +
            (uint64_t) (logits_.capacity() * sizeof(float));
    }
    return report;
}

ModelBackend::MemoryReport Qwen4ExpBackend::memory_report_for(
        const Qwen4ExpCache & cache,
        const std::vector<Qwen4ExpCache> & seq_caches,
        const Qwen4ExpSlotStates & slot_states,
        const Qwen4ExpSnapshot * snapshots,
        int n_snapshots,
        int live_slot,
        const Qwen4ExpSnapshot * displaced,
        const std::vector<ggml_backend_buffer_t> * kept_remote_bufs) {
    MemoryReport report;
    const auto bytes = [](const ggml_tensor * t) {
        return t ? (uint64_t) ggml_nbytes(t) : (uint64_t) 0;
    };

    std::unordered_set<const KvFlashHostChunk *> seen_kvflash_chunks;
    for (int slot = 0; slot < n_snapshots; ++slot) {
        if (slot == live_slot) continue;
        const auto & s = snapshots[slot];
        if (!s.buf && !s.kvflash_snap) continue;
        const uint64_t buf_bytes = s.buf ? (uint64_t) ggml_backend_buffer_get_size(s.buf) : 0;
        const bool host = s.buf ? ggml_backend_buffer_is_host(s.buf) : true;
        uint64_t kvflash_snap_bytes = 0;
        if (s.kvflash_snap) {
            for (const auto & ch : s.kvflash_snap->chunks) {
                if (ch.host && seen_kvflash_chunks.insert(ch.host.get()).second) {
                    kvflash_snap_bytes += static_cast<uint64_t>(ch.host->size);
                }
            }
        }
        const uint64_t host_copy_bytes =
            kvflash_snap_bytes +
            (uint64_t) ((s.tokens.capacity() + s.ple_prev.capacity()) * sizeof(int32_t)) +
            (uint64_t) (s.logits.capacity() * sizeof(float));
        report.snapshots.push_back({slot, s.cur_pos, buf_bytes, host, host_copy_bytes});
    }

    if (cache.buf) {
        report.available = true;
        report.cache.host = ggml_backend_buffer_is_host(cache.buf);
        report.cache.capacity_tokens = cache.max_ctx;
        report.cache.live_tokens = !seq_caches.empty() ? -1 : cache.cur_pos;

        uint64_t allocated = 0;
        auto add_cache = [&](const Qwen4ExpCache & c) {
            if (!c.buf) return;
            allocated += ggml_backend_buffer_get_size(c.buf);
            if (c.remote_buf) allocated += ggml_backend_buffer_get_size(c.remote_buf);
            for (const ggml_tensor * t : c.attn_k) report.cache.kv_bytes += bytes(t);
            for (const ggml_tensor * t : c.attn_v) report.cache.kv_bytes += bytes(t);
            for (const ggml_tensor * t : c.indexer_k) report.cache.kv_bytes += bytes(t);
            for (const ggml_tensor * t : c.indexer_raw) report.cache.kv_bytes += bytes(t);
            for (const ggml_tensor * t : c.ple_conv_state) report.cache.recurrent_bytes += bytes(t);
            // When c.slot_states != nullptr, ssm_state/conv_state are views into slot_states.
            if (c.slot_states == nullptr) {
                for (const ggml_tensor * t : c.ssm_state) report.cache.recurrent_bytes += bytes(t);
                for (const ggml_tensor * t : c.conv_state) report.cache.recurrent_bytes += bytes(t);
            }
            report.cache.draft_feature_bytes +=
                bytes(c.mtp_k) + bytes(c.mtp_v) + bytes(c.mtp_prev_hidden);
            report.cache.host_state_bytes +=
                c.local_transfer.allocated_bytes() + c.remote_transfer.allocated_bytes();
            if (c.kvflash) {
                c.kvflash->for_each_host_chunk([&](const KvFlashHostChunk * ch, size_t sz) {
                    if (seen_kvflash_chunks.insert(ch).second) {
                        report.cache.host_state_bytes += static_cast<uint64_t>(sz);
                    }
                });
            }
        };

        add_cache(cache);
        for (const Qwen4ExpCache & sc : seq_caches) add_cache(sc);

        // Count shared recurrent slot states once.
        if (slot_states.buf) {
            allocated += ggml_backend_buffer_get_size(slot_states.buf);
            for (const ggml_tensor * t : slot_states.ssm) report.cache.recurrent_bytes += bytes(t);
            for (const ggml_tensor * t : slot_states.conv) report.cache.recurrent_bytes += bytes(t);
        }

        const uint64_t named = report.cache.kv_bytes + report.cache.recurrent_bytes +
                               report.cache.draft_feature_bytes;
        report.cache.other_bytes = allocated > named ? allocated - named : 0;
    } else if (kept_remote_bufs) {
        // Target released with keep_experts=true: remote KV row buffers remain
        // allocated on the expert device.
        for (ggml_backend_buffer_t b : *kept_remote_bufs) {
            if (!b) continue;
            if (!report.available) {
                report.available = true;
                report.cache.host = ggml_backend_buffer_is_host(b);
                report.cache.live_tokens = -1;
            }
            report.cache.kv_bytes += static_cast<uint64_t>(ggml_backend_buffer_get_size(b));
        }
    }

    if (displaced && report.available) {
        for (int slot = 0; slot < n_snapshots; ++slot) {
            const auto & d = displaced[slot];
            if (!d.buf && !d.kvflash_snap) continue;
            if (d.buf) {
                const uint64_t sz = static_cast<uint64_t>(ggml_backend_buffer_get_size(d.buf));
                if (ggml_backend_buffer_is_host(d.buf)) report.cache.host_state_bytes += sz;
                else report.cache.other_bytes += sz;
            }
            if (d.kvflash_snap) {
                for (const auto & ch : d.kvflash_snap->chunks) {
                    if (ch.host && seen_kvflash_chunks.insert(ch.host.get()).second) {
                        report.cache.host_state_bytes += static_cast<uint64_t>(ch.host->size);
                    }
                }
            }
            report.cache.host_state_bytes +=
                static_cast<uint64_t>((d.tokens.capacity() + d.ple_prev.capacity()) * sizeof(int32_t) +
                                      d.logits.capacity() * sizeof(float));
        }
    }

    return report;
}

size_t Qwen4ExpBackend::snapshot_state_bytes_estimate(int tokens) const {
    // No state-only backups under a KVFlash pool: within the pool a backup saves little, and past it a snapshot
    // already holds its point state alone (rows_in_pager). Split mode keeps one row per position on either device,
    // and a strip copy reaches both.
    return cache_.kvflash ? 0 : snapshot_bytes(tokens, /*rows=*/false);
}

size_t Qwen4ExpBackend::snapshot_bytes(int tokens, bool rows) const {
    if (!snap_backend_ || !cache_.buf) return 0;
    const int n = std::clamp(tokens, 0, cache_.max_ctx);
    if (!n) return 0;
    size_t host = 0;
    const size_t copies = qwen4exp_snapshot_bytes(snap_backend_, cache_, n, &host, rows);
    return copies + host + (size_t(n) + weights_.n_vocab +
        std::max(0, weights_.ple_ngram_size - 1)) * sizeof(int32_t);
}

bool Qwen4ExpBackend::snapshot_drop_kv(int slot) {
    if (!snapshot_state_bytes_estimate(1) || !snapshot_used(slot)) return false;
    // A deferred snapshot is the live cache: copy it out first.
    if (slot == live_slot_) snapshot_flush_deferred();
    return snapshots_[slot].buf && drop_qwen4exp_snapshot_rows(cache_, snapshots_[slot]);
}

bool Qwen4ExpBackend::snapshot_state_only(int slot) const {
    return slot >= 0 && slot < kMaxSlots && snapshots_[slot].state_only;
}

bool Qwen4ExpBackend::snapshot_fits(int slot, int replaced) const {
    // A state-only backup, and a snapshot past a KVFlash pool (its rows stay in the pager), hold their point state
    // alone. -1 is a new snapshot of the live cache, as is the deferred one.
    auto charge = [&](int i) {
        const bool live = i < 0 || i == live_slot_;
        const bool point_only = live ? qwen4exp_snapshot_rows_in_pager(cache_)
                                     : snapshots_[i].state_only || snapshots_[i].rows_in_pager;
        return snapshot_bytes(live ? cache_.cur_pos : snapshots_[i].cur_pos, /*rows=*/!point_only);
    };
    if (tail_snap_bytes_ > snapshot_budget_) return false;
    size_t remaining = snapshot_budget_ - tail_snap_bytes_;
    for (int i = 0; i < kMaxSlots; ++i) {
        if (i == slot || i == replaced || !snapshot_used(i)) continue;
        const size_t bytes = charge(i);
        if (bytes > remaining) return false;
        remaining -= bytes;
    }
    const size_t bytes = charge(-1);
    if (bytes <= remaining) return true;
    std::fprintf(stderr, "[qwen4exp-snap] pressure slot=%d bytes=%zu remaining=%zu allowance=%zu\n",
                 slot, bytes, remaining, snapshot_budget_);
    return false;
}

GenerateResult Qwen4ExpBackend::restore_and_generate_impl(
        int slot, const GenerateRequest & req, const DaemonIO & io) {
    if (req.images) {
        // A snapshot is keyed by tokens, and pad tokens do not identify an image.
        GenerateResult result;
        result.fail(GenerateErrorCode::BackendSpecific,
                    "image requests cannot resume from a snapshot");
        return result;
    }
    if (parked_ || !snapshot_used(slot)) {
        GenerateResult result;
        result.fail(parked_ ? GenerateErrorCode::ModelParked : GenerateErrorCode::InvalidSnapshotSlot);
        return result;
    }
    const auto & prefix = slot == live_slot_ ? tokens_ : snapshots_[slot].tokens;
    // Recurrent state cannot be shortened to an LCP. The server chooses a
    // shallower checkpoint; stale/direct callers safely fall back to cold.
    if (prefix.size() > req.prompt.size() || !std::equal(prefix.begin(), prefix.end(), req.prompt.begin())) {
        return generate_impl(req, io);
    }
    // A concurrency engine checkpoint (from the disk cache) keeps no logits: it resumes only a longer prompt.
    if (prefix.size() == req.prompt.size() && slot != live_slot_ && snapshots_[slot].logits.empty()) {
        return generate_impl(req, io);
    }
    const int pos = snapshot_cur_pos(slot);
    if (slot == live_slot_) {
        live_slot_ = -1; // consume the zero-copy checkpoint before mutation
        std::fprintf(stderr, "[qwen4exp-snap] resident slot=%d pos=%d\n", slot, pos);
    } else {
        snapshot_flush_deferred();   // a deferred donor too: the restore below overwrites the live cache
        // A state-only backup takes its rows from the deeper snapshot the request names; without it, recompute.
        const int kv = req.restore_kv_slot;
        const Qwen4ExpSnapshot * rows = kv >= 0 && kv < kMaxSlots && kv != slot ? &snapshots_[kv] : nullptr;
        // Pager-held rows are the live cache's: only a live cache that extends the snapshot's tokens has them.
        // ponytail: otherwise cold; falling back to the deepest whole snapshot needs the server to know, add if
        // interleaved sessions on a pooled cache matter.
        const auto & snap = snapshots_[slot];
        const bool live_text_ok = !cache_.rope.has_images() ||
            (cache_.rope.first_image_begin > 0 && snap.cur_pos <= cache_.rope.first_image_begin);
        if (snap.rows_in_pager && (!live_text_ok ||
                                   tokens_.size() < snap.tokens.size() ||
                                   !std::equal(snap.tokens.begin(), snap.tokens.end(), tokens_.begin()))) {
            return generate_impl(req, io);
        }
        const bool live_kv_prefix =
            live_text_ok && !snap.rows_in_pager && !cache_.kvflash &&
            cache_.cur_pos >= snap.cur_pos &&
            tokens_.size() >= snap.tokens.size() &&
            snap.tokens.size() == (size_t) snap.cur_pos &&
            cache_.kv_bucket_base == snap.kv_bucket_base &&
            std::equal(snap.tokens.begin(), snap.tokens.end(), tokens_.begin());
        if (!restore_qwen4exp_snapshot(backend_, snapshots_[slot], cache_, rows, live_kv_prefix)) return generate_impl(req, io);
        tokens_ = snapshots_[slot].tokens;
        logits_ = snapshots_[slot].logits;
    }
    return run(req, io, pos, slot);
}

ModelBackend::CompressResult Qwen4ExpBackend::compress(const CompressRequest & req) {
    const auto results = compress_batch({req});
    return results.empty() ? CompressResult{} : results.front();
}

std::vector<ModelBackend::CompressResult> Qwen4ExpBackend::compress_batch(
        const std::vector<CompressRequest> & requests) {
    bool was_parked = false;
    PFlashWindow window;
    window.tag = "qwen4exp-pflash";
    // Parking releases the target's and the expert device's buffers: drain
    // their queued work first.
    window.drain = [this] {
        if (backend_) ggml_backend_synchronize(backend_);
        if (weights_.expert_backend) ggml_backend_synchronize(weights_.expert_backend);
    };
    window.park = [&] {
        was_parked = parked_;
        return park(ParkTarget::TargetModel);
    };
    // unpark sizes the target for the memory free then, so a drafter that
    // stays loaded is accounted for.
    window.unpark = [&] { return was_parked || unpark(ParkTarget::TargetModel); };
    window.release = [this] { free_drafter(); };
    window.shared_backends = {backend_, weights_.expert_backend};
    window.engine_max_ctx = cfg_.device.max_ctx;
    return pflash_compress_batch(drafter_ctx_, drafter_loaded_, requests, window);
}

bool Qwen4ExpBackend::handle_compress(const std::string & line,
                                      const DaemonIO & io) {
    CompressRequest req;
    if (!pflash_parse_compress_line(line, req) || req.drafter_path.empty()) {
        std::fprintf(stderr, "[qwen4exp-pflash] bad compress arguments\n");
        io.emit(-1);
        return false;
    }
    const CompressResult result = compress(req);
    for (int32_t token : result.compressed_ids) io.emit(token);
    io.emit(-1);
    return result.ok;
}

void Qwen4ExpBackend::free_drafter() {
    if (!drafter_loaded_ && !drafter_ctx_.backend) return;
    luce::common::free_drafter(drafter_ctx_);
    drafter_loaded_ = false;
}

void Qwen4ExpBackend::shutdown() {
    free_drafter();
    free_kept_remote_bufs();
    if (backend_) release_target();
    free_snapshot_backend(snap_host_, backend_);
    snap_host_ = snap_backend_ = nullptr;
    if (weights_.expert_backend) {
        ggml_backend_free(weights_.expert_backend);
        weights_.expert_backend = nullptr;
    }
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
}

}  // namespace luce::common

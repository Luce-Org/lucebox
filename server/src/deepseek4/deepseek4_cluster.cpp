// deepseek4_cluster.cpp - DeepSeek4 expert-parallel cluster runtime.
//
// See deepseek4_cluster.h for the model. This file has no RCCL dependency:
// collectives go through IClusterComm, the stream comes from
// ggml_backend_cuda_get_stream.

#include "deepseek4_cluster.h"
#include "deepseek4_internal.h"

#include "common/moe_hybrid_routing_stats.h"
#include "common/platform_env.h"

#include "ggml-alloc.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace luce::common {

namespace {

using ClusterClock = std::chrono::steady_clock;

uint64_t us_since(ClusterClock::time_point t0) {
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
        ClusterClock::now() - t0).count();
}

// Slots cached from ClusterExpertPlacement::slot_validity. Covers decode
// (1) and every DSpark verify width (<= 5, q5 opt-in) plus headroom; larger
// prefill batches use placement.slot_owner() directly.
constexpr int kSlotValidityCacheSlots = 8;

void set_err(std::string * err, const std::string & msg) {
    if (err) *err = msg;
}

// Mixed ROCmFP qtypes keep their codebooks out of band, so the shard has to
// register a decode table per resident tensor (ds4_cluster_init_experts).
// Reports the first mixed expert tensor found.
bool ds4_cluster_has_mix_experts(const DeepSeek4Weights & w, std::string * what) {
    for (const auto & L : w.layers) {
        const struct { ggml_tensor * t; int qtype; const char * name; } mix[] = {
            { L.ffn_gate_exps, GGML_TYPE_Q3_1_ROCMFP3_MIX, "qtype-105 (mixed ROCmFP3) gate" },
            { L.ffn_up_exps,   GGML_TYPE_Q3_1_ROCMFP3_MIX, "qtype-105 (mixed ROCmFP3) up"   },
            { L.ffn_down_exps, GGML_TYPE_Q3_1_ROCMFP3_MIX, "qtype-105 (mixed ROCmFP3) down" },
            { L.ffn_gate_exps, GGML_TYPE_Q2_1_ROCMFP2_MIX, "qtype-106 (mixed ROCmFP2) gate" },
            { L.ffn_up_exps,   GGML_TYPE_Q2_1_ROCMFP2_MIX, "qtype-106 (mixed ROCmFP2) up"   },
            { L.ffn_down_exps, GGML_TYPE_Q2_1_ROCMFP2_MIX, "qtype-106 (mixed ROCmFP2) down" },
        };
        for (const auto & m : mix) {
            if (m.t && m.t->type == m.qtype) {
                if (what) *what = m.name;
                return true;
            }
        }
    }
    return false;
}

const char * placement_source_label(cluster::PlacementSource s) {
    return cluster::placement_source_name(s);
}

// Partials at least this large are prefill-sized and may take the compressed
// RCCL paths below; decode-sized partials stay far below it.
constexpr size_t kPrefillPartialMinElems = 262144;

// Enqueue the collective for n floats at dev_ptr on the backend stream, or
// `stream`.
// force_wait: block the host until the reduction completed (host-resident
// consumers need this); otherwise stay stream-ordered unless rt.trace.
bool allreduce_device(Ds4ClusterRuntime & rt,
                      ggml_backend_t backend,
                      void * dev_ptr,
                      size_t n,
                      int layer,
                      bool force_wait,
                      DeepSeek4StepTelemetry * telemetry,
                      std::string * err,
                      cluster::DeviceStream stream = nullptr) {
    if (!rt.cfg) {
        set_err(err, "cluster runtime has no config");
        return false;
    }
    // Before the communicator is attached (load-time forwards) a rank runs
    // its own shard alone; nothing reads those outputs.
    if (!rt.comm || rt.comm->size() <= 1 || n == 0) {
        return true;  // single rank: the partial already is the sum
    }
    if (!dev_ptr) {
        set_err(err, "cluster all-reduce: null device pointer");
        return false;
    }

    // ggml_backend_cuda_get_stream returns the stream ggml_backend_graph_compute
    // enqueues on (cuda_ctx->stream()), so the collective is ordered after the
    // producing kernels.
    if (!stream) stream = ggml_backend_cuda_get_stream(backend);

    const uint64_t bytes_f32 = (uint64_t) n * sizeof(float);
    const cluster::AllreduceDType dtype = rt.cfg->allreduce_dtype;
    // `auto` resolves to F32 for every size. The bf16
    // compressed collective rounds each per-layer partial to 8 mantissa
    // bits; over 43 layers of a multi-token prefill (>256 KiB payload, which
    // `auto` would have sent as bf16) that visibly changes the first
    // generated token. bf16 stays available as an explicit
    // --cluster-allreduce-dtype bf16. `auto` can use the bf16 threshold once
    // a bf16 prefill is token-identical to f32 on the qualification prompts.
    // A dense-owner split's prompt sums take LUCE_CLUSTER_PREFILL_BF16, which
    // cluster mode turns on, as a matched pair's in-graph sums do.
    static const bool prefill_bf16 = env_flag_enabled("LUCE_CLUSTER_PREFILL_BF16");
    const bool use_bf16 = dtype == cluster::AllreduceDType::BF16 ||
        (dtype == cluster::AllreduceDType::Auto && prefill_bf16 &&
         n >= kPrefillPartialMinElems && ds4_cluster_dense_mode(rt));
    if (!use_bf16 && dtype == cluster::AllreduceDType::Auto &&
        bytes_f32 > cluster::kAutoBf16ThresholdBytes) {
        static bool logged_auto_f32 = false;
        if (!logged_auto_f32) {
            logged_auto_f32 = true;
            std::fprintf(stderr,
                         "[deepseek4-cluster] allreduce dtype auto: using f32 for %llu-byte "
                         "partials (bf16 auto-switch disabled until verified)\n",
                         (unsigned long long) bytes_f32);
        }
    }

    bool ok = false;
    uint64_t payload = 0;
    if (use_bf16) {
        if (!rt.ensure_scratch(backend, n, err)) return false;
        ok = rt.comm->allreduce_sum_bf16_compressed(dev_ptr, n, rt.scratch_bf16->data, stream, err);
        payload = (uint64_t) n * 2u;
    } else {
        ok = rt.comm->allreduce_sum_f32(dev_ptr, n, stream, err);
        payload = bytes_f32;
    }
    if (!ok) {
        if (err && err->empty()) *err = "cluster all-reduce enqueue failed";
        return false;
    }
    rt.telemetry.allreduce_calls += 1;
    rt.telemetry.allreduce_bytes += payload;
    if (telemetry) telemetry->cluster_allreduce_bytes += payload;

    if (force_wait || rt.trace) {
        const auto wait_t0 = ClusterClock::now();
        if (!rt.comm->wait_stream(stream, rt.cfg->timeout_ms, err)) {
            if (err && err->empty()) *err = "cluster all-reduce wait timed out";
            return false;
        }
        const uint64_t wait_us = us_since(wait_t0);
        rt.telemetry.allreduce_wait_us += wait_us;
        if (rt.trace) {
            std::fprintf(stderr,
                         "[deepseek4-cluster] rank %d layer %d allreduce n=%zu %s wait=%llu us\n",
                         rt.rank(), layer, n, use_bf16 ? "bf16" : "f32",
                         (unsigned long long) wait_us);
        }
    }
    return true;
}

// The most floats a dense-owner layer's FFN input and routes may hold to go in
// one broadcast from host memory: a fast-reduce row (its default size).
constexpr size_t kFfnInputWholeMaxElems = 81920;
constexpr int kFfnInputMark = 0;   // of the larger one, sent aside

// Dense-owner split (--cluster-dense-rank): an exchange outside any graph
// takes Lucebox's fast reduce when it is up and the payload fits its rows,
// as its in-graph collectives do (broadcast_in_graph, the all-reduce
// callback), and RCCL otherwise. Exact rows (f32 on the wire): a broadcast
// arrives bit for bit, a sum is the f32 sum of the two partials. Fast reduce
// is agreed all-or-none at start-up, together with its row and ring sizes,
// and n is the same on every rank, so every rank takes the
// same transport. root < 0: sum.
bool dense_fast_takes(const Ds4ClusterRuntime & rt, size_t n, int root) {
    if (!rt.cfg || !rt.comm || !ds4_cluster_dense_mode(rt) || !rt.fast || !rt.fast->ok()) return false;
    // An explicit --cluster-allreduce-dtype bf16 keeps its RCCL collective.
    if (root < 0 && rt.cfg->allreduce_dtype == cluster::AllreduceDType::BF16) return false;
    // Larger than its rows (the agreed size): RCCL on every rank.
    return n > 0 && n <= (size_t) rt.fast_max_elems;
}

// The expert-only rank's side of one, from host memory and without its GPU:
// its row of a broadcast is zeros, and it has no use for a sum.
bool expert_only_fast_exchange(Ds4ClusterRuntime & rt, float * data, size_t n, int root, bool * done,
                               std::string * err) {
    *done = ds4_cluster_is_expert_only_rank(rt) && dense_fast_takes(rt, n, root);
    if (!*done) return true;
    const auto t0 = ClusterClock::now();
    if (!rt.fast->exchange_host(root < 0 ? data : nullptr, root < 0 ? nullptr : data, n, [&] {
            return rt.comm->async_error(nullptr) || us_since(t0) > (uint64_t) rt.cfg->timeout_ms * 1000u;
        })) {
        set_err(err, "cluster fast reduce stalled, failed or timed out");
        return false;
    }
    rt.telemetry.allreduce_calls += 1;
    rt.telemetry.allreduce_bytes += (uint64_t) n * sizeof(float);
    return true;
}

// *done says whether fast reduce carried it.
bool dense_fast_exchange(Ds4ClusterRuntime & rt,
                         ggml_backend_t backend,
                         void * dev_ptr,
                         size_t n,
                         int root,
                         bool * done,
                         DeepSeek4StepTelemetry * telemetry,
                         std::string * err) {
    *done = false;
    if (!dense_fast_takes(rt, n, root)) return true;
    cluster::DeviceStream stream = ggml_backend_cuda_get_stream(backend);
    const bool sent = root >= 0
        ? rt.fast->submit_from_root((float *) dev_ptr, n, stream, root, /*exact=*/true, /*send_only=*/true)
        : rt.fast->submit((float *) dev_ptr, n, stream, /*exact=*/true);
    if (!sent) {
        // A payload that fits was refused after the fast reduce may have
        // taken its sequence number: the peer cannot follow on RCCL.
        if (err) *err = "cluster fast reduce could not enqueue " + std::to_string(n) + " floats";
        return false;
    }
    *done = true;
    rt.telemetry.allreduce_calls += 1;
    rt.telemetry.allreduce_bytes += (uint64_t) n * sizeof(float);
    if (telemetry && root < 0) telemetry->cluster_allreduce_bytes += (uint64_t) n * sizeof(float);
    if (!rt.comm->wait_stream(stream, rt.cfg->timeout_ms, err)) {
        if (err && err->empty()) *err = "cluster fast reduce wait timed out";
        return false;
    }
    if (rt.fast->failed()) {
        // It released the stream without the peer's row: no sum came back.
        if (err) *err = "cluster fast reduce stalled";
        return false;
    }
    return true;
}

}  // namespace

// ─── Ds4ClusterRuntime ─────────────────────────────────────────────────

Ds4ClusterRuntime::~Ds4ClusterRuntime() {
    free_scratch();
}

bool Ds4ClusterRuntime::evaluates(int layer, int expert, int slot) const {
    if (slot >= 0 && slot < slot_validity_n_slots && !slot_validity_cache.empty() &&
        layer >= 0 && layer < placement.n_layer && expert >= 0 && expert < placement.n_expert) {
        const size_t idx =
            ((size_t) layer * (size_t) slot_validity_n_slots + (size_t) slot) *
                (size_t) placement.n_expert + (size_t) expert;
        if (idx < slot_validity_cache.size()) return slot_validity_cache[idx] != 0;
    }
    return placement.slot_owner(layer, expert, slot) == rank();
}

bool Ds4ClusterRuntime::ensure_scratch(ggml_backend_t backend, size_t n_elems, std::string * err) {
    if (scratch_buf && scratch_backend == backend && scratch_elems >= n_elems) {
        return true;
    }
    free_scratch();
    ggml_init_params ip{};
    ip.mem_size = 4 * ggml_tensor_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    scratch_ctx = ggml_init(ip);
    if (!scratch_ctx) {
        set_err(err, "cluster scratch: ggml_init failed");
        return false;
    }
    scratch_f32 = ggml_new_tensor_1d(scratch_ctx, GGML_TYPE_F32, (int64_t) n_elems);
    ggml_set_name(scratch_f32, "ds4_cluster_scratch_f32");
    // bf16 payload for the compressed collective: 2 bytes per element.
    scratch_bf16 = ggml_new_tensor_1d(scratch_ctx, GGML_TYPE_I16, (int64_t) n_elems);
    ggml_set_name(scratch_bf16, "ds4_cluster_scratch_bf16");
    scratch_buf = ggml_backend_alloc_ctx_tensors(scratch_ctx, backend);
    if (!scratch_buf) {
        free_scratch();
        set_err(err, "cluster scratch: device allocation failed");
        return false;
    }
    scratch_backend = backend;
    scratch_elems = n_elems;
    return true;
}

void Ds4ClusterRuntime::free_scratch() {
    if (scratch_buf) { ggml_backend_buffer_free(scratch_buf); scratch_buf = nullptr; }
    if (scratch_ctx) { ggml_free(scratch_ctx); scratch_ctx = nullptr; }
    scratch_f32 = nullptr;
    scratch_bf16 = nullptr;
    scratch_elems = 0;
    scratch_backend = nullptr;
}

// ─── Config / placement ────────────────────────────────────────────────

MoeHybridConfig ds4_cluster_moe_config(const DeepSeek4Weights & w) {
    MoeHybridConfig cfg;
    cfg.n_embd = w.n_embd;
    cfg.n_expert = w.n_expert;
    cfg.n_expert_used = w.n_expert_used;
    cfg.n_ff_exp = w.n_ff_exp;
    cfg.n_ff_shexp = w.n_ff_exp;
    cfg.n_layer = w.n_layer;
    cfg.first_moe_layer = 0;
    cfg.swiglu_clamp = w.swiglu_clamp_exp;
    cfg.cold_expert_backend = MoeHybridColdBackend::None;
    cfg.materialize_hot_experts = true;
    cfg.materialize_cold_experts = false;
    // Same as the single-node DS4 hybrid config: reduced hot stacks stay on
    // the q<=4 MMVQ sub-batch path on gfx1151 (mmq_safe_full_batch=false).
    return cfg;
}

bool ds4_cluster_build_placement(const cluster::ClusterConfig & cfg,
                                 const DeepSeek4Weights & w,
                                 const std::string * hotness_csv_path,
                                 Ds4ClusterRuntime & rt,
                                 std::string * err) {
    if (!cfg.enabled() || cfg.rank < 0 || cfg.rank >= cfg.size) {
        set_err(err, "cluster config is not enabled or rank is out of range");
        return false;
    }

    const MoeHybridConfig mcfg = ds4_cluster_moe_config(w);
    MoeHybridRoutingStats stats;
    bool have_stats = false;
    const bool need_stats =
        cfg.placement_source == cluster::PlacementSource::Balanced ||
        (cfg.placement_source == cluster::PlacementSource::Uniform && cfg.replicate_hot > 0);
    if (need_stats) {
        if (!hotness_csv_path || hotness_csv_path->empty()) {
            set_err(err, std::string(placement_source_label(cfg.placement_source)) +
                         " placement with replicate_hot/balanced requires LUCE_DS4_HOTNESS_CSV");
            return false;
        }
        if (!MoeHybridRoutingStats::load_csv(*hotness_csv_path, stats, err)) return false;
        if (!stats.matches(mcfg)) {
            set_err(err, "routing hotness CSV shape does not match the DeepSeek V4 target "
                         "(n_layer/n_expert/n_expert_used)");
            return false;
        }
        have_stats = true;
    }

    switch (cfg.placement_source) {
        case cluster::PlacementSource::Uniform:
            if (!cluster::ClusterExpertPlacement::build_uniform(
                    cfg.size, mcfg, cfg.replicate_hot, have_stats ? &stats : nullptr,
                    rt.placement, err)) {
                return false;
            }
            break;
        case cluster::PlacementSource::Balanced:
            if (!cluster::ClusterExpertPlacement::build_balanced(
                    cfg.size, stats, cfg.replicate_hot, rt.placement, err)) {
                return false;
            }
            break;
        case cluster::PlacementSource::File:
            if (!cluster::ClusterExpertPlacement::load_json(cfg.placement_file, rt.placement, err)) {
                return false;
            }
            if (rt.placement.n_ranks != cfg.size) {
                set_err(err, "placement file was built for " + std::to_string(rt.placement.n_ranks) +
                             " ranks, cluster size is " + std::to_string(cfg.size));
                return false;
            }
            if (!rt.placement.matches(mcfg)) {
                set_err(err, "placement file dimensions do not match the DeepSeek V4 target");
                return false;
            }
            break;
    }

    if (!rt.placement.to_rank_placement(cfg.rank, rt.rank_placement, err)) return false;
    rt.placement.slot_validity(cfg.rank, kSlotValidityCacheSlots, rt.slot_validity_cache);
    rt.slot_validity_n_slots = kSlotValidityCacheSlots;
    if (&cfg != &rt.cfg_storage) rt.cfg_storage = cfg;
    rt.cfg = &rt.cfg_storage;
    rt.trace = cluster::cluster_env_trace();

    // Shared-expert sharding: this rank's slice of the intermediate axis. The
    // down projection contracts over that axis, so the slice is a partial sum
    // and has to be added to the routed partial BEFORE the all-reduce.
    rt.shexp_ff_begin = 0;
    rt.shexp_ff_count = 0;
    if (ds4_cluster_dense_mode(rt)) {
        // Heterogeneous split: the dense owner's hot owner carries the whole
        // shared expert in its routed partial (eval_ds4_layer_range_hybrid_ffn);
        // nothing is sliced, so the counts stay 0.
        if (ds4_cluster_is_dense_owner(rt)) {
            std::fprintf(stderr,
                         "[deepseek4-cluster] dense rank %d/%d holds the whole shared expert "
                         "(%d units)\n", cfg.rank, cfg.size, w.n_ff_exp);
        } else {
            std::fprintf(stderr,
                         "[deepseek4-cluster] expert-only rank %d/%d holds no shared expert\n",
                         cfg.rank, cfg.size);
        }
    } else if (cfg.shared_expert == cluster::SharedExpertMode::Shard && cfg.size > 1) {
        if (w.n_ff_exp > 0 && w.n_ff_exp % cfg.size == 0) {
            rt.shexp_ff_count = w.n_ff_exp / cfg.size;
            rt.shexp_ff_begin = cfg.rank * rt.shexp_ff_count;
            if (w.cluster_shexp_ff_local > 0) {
                if (w.cluster_shexp_ff_local != rt.shexp_ff_count) {
                    set_err(err, "loaded shared-expert slice does not match the shard");
                    return false;
                }
                rt.shexp_ff_begin = 0;   // the loaded tensors are this slice
            }
            std::fprintf(stderr,
                         "[deepseek4-cluster] rank %d/%d shared expert intermediate %d..%d "
                         "of %d; its partial rides in the routed all-reduce\n",
                         cfg.rank, cfg.size, rt.shexp_ff_begin,
                         rt.shexp_ff_begin + rt.shexp_ff_count - 1, w.n_ff_exp);
        } else {
            std::fprintf(stderr,
                         "[deepseek4-cluster] shared expert stays replicated: %d "
                         "intermediate units do not split %d ways\n",
                         w.n_ff_exp, cfg.size);
        }
    }

    // Attention head parallelism. The split has to be in whole output groups,
    // because the grouped output projection's first stage is indexed by group;
    // a rank count that does not divide the groups (or the heads) keeps
    // attention replicated instead of splitting it unevenly.
    rt.attn_head_begin = 0;
    rt.attn_head_count = 0;
    if (ds4_cluster_dense_mode(rt)) {
        // Heterogeneous split: the dense owner computes every attention head;
        // no head range is used, so the counts stay 0.
        if (ds4_cluster_is_dense_owner(rt)) {
            std::fprintf(stderr,
                         "[deepseek4-cluster] dense rank %d/%d holds all %d attention heads "
                         "(%d output groups)\n", cfg.rank, cfg.size, w.n_head, w.n_out_group);
        } else {
            std::fprintf(stderr,
                         "[deepseek4-cluster] expert-only rank %d/%d holds no attention\n",
                         cfg.rank, cfg.size);
        }
    } else if (ds4_cluster_attention_parallel_enabled() && cfg.size > 1 &&
        w.n_out_group > 0 && w.n_head > 0 &&
        w.n_out_group % cfg.size == 0 && w.n_head % cfg.size == 0) {
        rt.attn_head_count = w.n_head / cfg.size;
        rt.attn_head_begin = cfg.rank * rt.attn_head_count;
        if (w.cluster_heads_local > 0) {
            if (w.cluster_heads_local != rt.attn_head_count) {
                set_err(err, "loaded attention slice does not match the head split");
                return false;
            }
            rt.attn_head_begin = 0;   // the loaded tensors are this slice
        }
        std::fprintf(stderr,
                     "[deepseek4-cluster] rank %d/%d attention heads %d..%d of %d "
                     "(%d of %d output groups); the attention output is a partial sum "
                     "and is all-reduced with the routed experts\n",
                     cfg.rank, cfg.size, rt.attn_head_begin,
                     rt.attn_head_begin + rt.attn_head_count - 1, w.n_head,
                     w.n_out_group / cfg.size, w.n_out_group);
    } else if (cfg.size > 1) {
        std::fprintf(stderr,
                     "[deepseek4-cluster] rank %d/%d attention stays replicated "
                     "(%d heads / %d output groups do not split %d ways, or the "
                     "kill-switch is set)\n",
                     cfg.rank, cfg.size, w.n_head, w.n_out_group, cfg.size);
    }

    std::fprintf(stderr, "[deepseek4-cluster] rank %d/%d %s source=%s resident_experts=%d/%d\n",
                 cfg.rank, cfg.size,
                 rt.placement.describe(have_stats ? &stats : nullptr).c_str(),
                 placement_source_label(cfg.placement_source),
                 rt.rank_placement.total_hot, w.n_layer * w.n_expert);
    return true;
}

bool ds4_cluster_init_experts(const std::string & model_path,
                              ggml_backend_t backend,
                              const DeepSeek4Weights & w,
                              Ds4ClusterRuntime & rt,
                              MoeHybridStorage & storage,
                              std::string * err) {
    std::string mix_what;
    const bool has_mix = ds4_cluster_has_mix_experts(w, &mix_what);
    const MoeHybridConfig mcfg = ds4_cluster_moe_config(w);
    if (!rt.rank_placement.matches(mcfg)) {
        set_err(err, "rank placement does not match the loaded model dimensions");
        return false;
    }

    // The non-mmap builder materializes exactly the hot (resident) slices of
    // every expert tensor from the file and unmaps afterwards; with cold owner
    // None nothing else is read, so no streaming engine or retained mmap is
    // needed. (build_deepseek4_moe_hybrid_storage_from_file_with_mmap would
    // keep the whole file mapped for cold-expert streaming.)
    if (!build_deepseek4_moe_hybrid_storage_from_file(
            model_path, backend, w, rt.rank_placement, &mcfg, storage, err)) {
        return false;
    }
    if (storage.cold_backend_kind != MoeHybridColdBackend::None ||
        storage.materialized_cold_experts) {
        set_err(err, "cluster expert storage did not come back with cold owner None");
        return false;
    }

    uint64_t bytes = 0;
    int resident = 0;
    int layers_with_experts = 0;
    for (const MoeHybridLayerStorage & layer : storage.layers) {
        if (!layer.hot_buf) continue;
        bytes += (uint64_t) ggml_backend_buffer_get_size(layer.hot_buf);
        resident += (int) layer.hot_expert_ids.size();
        ++layers_with_experts;
        if (!layer.cold_expert_ids.empty() || layer.cold_buf) {
            set_err(err, "cluster expert storage unexpectedly holds cold experts");
            return false;
        }
    }
    // Adaptive (mixed ROCmFPX) experts keep their codebooks out of band and
    // need a decode table registered per resident tensor. The shard's resident
    // set is exactly its hot experts, and the registrar treats an absent cold
    // owner as "nothing to register", so hot-only storage is enough.
    if (has_mix) {
        std::string why;
        if (!register_deepseek4_moe_hybrid_mix_tables(model_path, w, storage, &why)) {
            set_err(err, "cluster shard could not register decode tables for " +
                         mix_what + " experts" + (why.empty() ? "" : ": " + why));
            return false;
        }
    }
    if (has_mix) {
        std::fprintf(stderr,
                     "[deepseek4-cluster] rank %d/%d registered %s decode tables for "
                     "its resident experts\n", rt.rank(), rt.size(), mix_what.c_str());
    }

    rt.resident_expert_bytes = bytes;
    const int total_experts = w.n_layer * w.n_expert;
    std::fprintf(stderr,
                 "[deepseek4-cluster] rank %d/%d resident routed experts: %d/%d (%.1f%%) "
                 "%.2f GiB (%.1f MiB/layer over %d layers), owned=%d replicated=%d\n",
                 rt.rank(), rt.size(), resident, total_experts,
                 total_experts > 0 ? 100.0 * (double) resident / (double) total_experts : 0.0,
                 (double) bytes / (1024.0 * 1024.0 * 1024.0),
                 layers_with_experts > 0
                     ? (double) bytes / (1024.0 * 1024.0) / (double) layers_with_experts : 0.0,
                 layers_with_experts,
                 rt.placement.total_owned(rt.rank()),
                 resident - rt.placement.total_owned(rt.rank()));
    return true;
}

bool ds4_cluster_ingraph_allreduce_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("LUCE_CLUSTER_NO_INGRAPH_ALLREDUCE");
        const bool off = v && v[0] && std::strcmp(v, "0") != 0;
        if (off) {
            std::fprintf(stderr,
                         "[deepseek4-cluster] LUCE_CLUSTER_NO_INGRAPH_ALLREDUCE=1: "
                         "per-layer host all-reduce, no fused graph\n");
        }
        return !off;
    }();
    return enabled;
}

bool ds4_cluster_prefill_pipeline_enabled(const std::vector<int> & bands) {
    if (bands.empty()) return false;
    static const int forced = [] {   // -1 unset, 0 off, 1 on
        const char * v = std::getenv("LUCE_CLUSTER_PREFILL_PIPELINE");
        return v && *v ? (std::strcmp(v, "0") != 0 ? 1 : 0) : -1;
    }();
    if (forced >= 0) return forced == 1;
    return std::all_of(bands.begin(), bands.end(),
                       [](int rows) { return rows >= kDs4ClusterPipelineMinBand; });
}

bool ds4_cluster_attention_parallel_enabled() {
    // Off unless set; cluster mode sets it (cluster_launch_env), and =0 keeps
    // attention replicated.
    static const bool enabled = [] {
        const char * v = std::getenv("LUCE_CLUSTER_ATTENTION_PARALLEL");
        return v && v[0] && std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

bool ds4_cluster_dense_mode(const Ds4ClusterRuntime & rt) {
    return rt.cfg && rt.cfg->size > 1 && rt.cfg->dense_rank >= 0;
}

bool ds4_cluster_is_dense_owner(const Ds4ClusterRuntime & rt) {
    return ds4_cluster_dense_mode(rt) && rt.rank() == rt.cfg->dense_rank;
}

bool ds4_cluster_is_expert_only_rank(const Ds4ClusterRuntime & rt) {
    return ds4_cluster_dense_mode(rt) && !ds4_cluster_is_dense_owner(rt);
}

bool ds4_cluster_split_drafter(const Ds4ClusterRuntime * rt) {
    return env_flag_enabled("LUCE_CLUSTER_DRAFT_SPLIT") && rt && rt->cfg &&
           rt->cfg->size == 2 && !ds4_cluster_dense_mode(*rt);
}

bool ds4_cluster_worker_skips_draft(const Ds4ClusterRuntime * rt) {
    return (rt && ds4_cluster_is_expert_only_rank(*rt)) ||
           env_flag_enabled("LUCE_CLUSTER_WORKER_SKIP_DRAFT");
}

bool ds4_cluster_split_draft_vocab(const Ds4ClusterRuntime * rt) {
    return env_flag_enabled("LUCE_CLUSTER_DRAFT_VOCAB_SPLIT") &&
           !(rt && ds4_cluster_dense_mode(*rt));
}

bool ds4_cluster_fused_graph_available(const Ds4ClusterRuntime * rt) {
    if (!rt || !rt->comm || rt->comm->size() <= 1) return false;
    // Dense-owner split: rank 0 alone runs whole layers, and an explicit bf16
    // dtype keeps rank 1's sums on RCCL, where the graph's would not go.
    if (ds4_cluster_dense_mode(*rt) && (!ds4_cluster_is_dense_owner(*rt) ||
                                        rt->cfg->allreduce_dtype == cluster::AllreduceDType::BF16)) {
        return false;
    }
    if (!ds4_cluster_ingraph_allreduce_enabled()) return false;
    for (int32_t owner : rt->placement.owner) {
        if (owner == cluster::kReplicated) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr,
                             "[deepseek4-cluster] fused graph unavailable: a "
                             "replicated expert is owned per token slot, which the "
                             "fused graph's per-expert owner table cannot express; "
                             "using the per-layer host all-reduce\n");
            }
            return false;
        }
    }
    static bool logged = false;
    if (!logged && !ds4_cluster_dense_mode(*rt)) {
        logged = true;
        std::fprintf(stderr,
                     "[deepseek4-cluster] fused whole-model graph with an "
                     "in-graph all-reduce per MoE layer\n");
    }
    return true;
}

// ─── Route masking ──────────────────────────────────────────────────────

void ds4_cluster_mask_routes(const Ds4ClusterRuntime & rt,
                             int layer,
                             int32_t * selected,
                             float * weights,
                             int route_width,
                             int n_tokens) {
    if (!selected || !weights || route_width <= 0 || n_tokens <= 0) return;
    for (int t = 0; t < n_tokens; ++t) {
        int32_t * ids = selected + (size_t) t * (size_t) route_width;
        float * wts = weights + (size_t) t * (size_t) route_width;
        for (int j = 0; j < route_width; ++j) {
            const int32_t e = ids[j];
            if (e < 0) continue;
            if (!rt.evaluates(layer, (int) e, t)) {
                ids[j] = -1;
                wts[j] = 0.0f;
            }
        }
    }
}

// ─── All-reduce ─────────────────────────────────────────────────────────

// Invoked by GGML_MOE_FUSED_CLUSTER_ALLREDUCE while the graph runs.
// It enqueues the collective on the stream ggml handed us, which is the same
// stream the surrounding kernels use, so ordering needs no host synchronize.
static void ds4_cluster_allreduce_graph_callback(void * user, void * data,
                                                 size_t n, void * stream) {
    Ds4ClusterRuntime * rt = static_cast<Ds4ClusterRuntime *>(user);
    if (!rt || !rt->comm || rt->comm->size() <= 1 || n == 0 || !data) return;
    // LUCE_CLUSTER_PREFILL_BF16=1: prefill-sized partials cross the link as
    // bf16 (RCCL sums in bf16; every rank gets the same result). Decode-sized
    // partials never reach this branch (they stay on fast_reduce).
    static const bool prefill_bf16 = [] {
        const char * v = std::getenv("LUCE_CLUSTER_PREFILL_BF16");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    // LUCE_CLUSTER_PREFILL_Q8=1: prefill-sized partials cross the link as
    // 8-bit blocks (32 values, one scale), about 0.56x the bytes of bf16; every
    // rank sums the same dequantized values in rank order. The f32 scratch
    // holds both ranks' blocks.
    static const bool prefill_q8 = [] {
        const char * v = std::getenv("LUCE_CLUSTER_PREFILL_Q8");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    if (prefill_q8 && n >= kPrefillPartialMinElems && n % cluster::kQ8ExchangeBlock == 0 && rt->scratch_f32 &&
        rt->scratch_elems * sizeof(float) >= (size_t) rt->comm->size() * cluster::q8_exchange_slot_bytes(n)) {
        std::string errq;
        if (!rt->comm->allreduce_sum_q8_exchange(data, n, rt->scratch_f32->data,
                                                 (cluster::DeviceStream) stream, &errq)) {
            if (rt->node_error.empty()) rt->node_error = errq.empty() ? "in-graph q8 exchange failed" : errq;
            return;
        }
        rt->telemetry.allreduce_calls += 1;
        rt->telemetry.allreduce_bytes += (uint64_t) cluster::q8_exchange_slot_bytes(n);
        return;
    }
    if (prefill_bf16 && n >= kPrefillPartialMinElems && rt->scratch_bf16 && rt->scratch_elems >= n) {
        std::string err16;
        if (!rt->comm->allreduce_sum_bf16_compressed(data, n, rt->scratch_bf16->data,
                                                     (cluster::DeviceStream) stream, &err16)) {
            if (rt->node_error.empty()) rt->node_error = err16.empty() ? "in-graph bf16 all-reduce failed" : err16;
            return;
        }
        rt->telemetry.allreduce_calls += 1;
        rt->telemetry.allreduce_bytes += (uint64_t) n * 2u;
        return;
    }
    if (ds4_cluster_dense_mode(*rt)) {
        // The other rank's rule (expert_only_fast_exchange). A submit that
        // fails has taken its number: an error, not RCCL.
        if (dense_fast_takes(*rt, n, /*root=*/-1)) {
            if (!rt->fast->submit((float *) data, n, stream, /*exact=*/true)) {
                if (rt->node_error.empty()) rt->node_error = "in-graph fast reduce failed";
                return;
            }
            rt->telemetry.allreduce_calls += 1;
            rt->telemetry.allreduce_bytes += (uint64_t) n * sizeof(float);
            return;
        }
    } else if (rt->fast && rt->fast->ok() && rt->fast->submit((float *) data, n, stream, /*exact=*/false)) {
        rt->telemetry.allreduce_calls += 1;
        rt->telemetry.allreduce_bytes += (uint64_t) n * sizeof(float);
        return;
    }
    std::string err;
    if (!rt->comm->allreduce_sum_f32(data, n, (cluster::DeviceStream) stream, &err)) {
        // Keep the first failure: the rest of the graph still runs, and the
        // caller turns this into a failed forward once the compute returns.
        if (rt->node_error.empty()) {
            rt->node_error = err.empty() ? "in-graph all-reduce failed" : err;
        }
        return;
    }
    rt->telemetry.allreduce_calls += 1;
    rt->telemetry.allreduce_bytes += (uint64_t) n * sizeof(float);
}

// Hybrid exchange callbacks. Each kind counts its own calls; the k-th call
// of every kind belongs to exchange k, so the host order of the dGPU and
// iGPU splits does not matter. A failure is fatal for the step: the peer is
// already waiting on this rank's row.
static void ds4_hyb_fail(Ds4ClusterRuntime * rt, const char * what) {
    if (rt->node_error.empty()) rt->node_error = std::string("hybrid exchange: ") + what + " failed";
}
static void ds4_hyb_export_cb(void * user, void * data, size_t n, void * stream) {
    auto * rt = static_cast<Ds4ClusterRuntime *>(user);
    if (!rt || !rt->fast || !rt->fast->hyb_export((const float *) data, n, stream, rt->hyb_export++)) ds4_hyb_fail(rt, "export");
}
static void ds4_hyb_combine_cb(void * user, void * data, size_t n, void * stream) {
    auto * rt = static_cast<Ds4ClusterRuntime *>(user);
    if (!rt || !rt->fast || !rt->fast->hyb_combine((const float *) data, n, stream, rt->hyb_combine++)) ds4_hyb_fail(rt, "combine");
    else { rt->telemetry.allreduce_calls += 1; rt->telemetry.allreduce_bytes += (uint64_t) n * sizeof(float); }
}
static void ds4_hyb_import_cb(void * user, void * data, size_t n, void * stream) {
    auto * rt = static_cast<Ds4ClusterRuntime *>(user);
    if (!rt || !rt->fast || !rt->fast->hyb_import((float *) data, n, stream, rt->hyb_import++)) ds4_hyb_fail(rt, "import");
}

bool ds4_cluster_hybrid_exchange_enabled(const Ds4ClusterRuntime & rt) {
    static const bool env = [] {
        const char * v = std::getenv("LUCE_CLUSTER_HYBRID_EXCHANGE");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return env && rt.comm && rt.comm->size() == 2 && rt.fast && rt.fast->hyb_available();
}

ggml_tensor * ds4_cluster_hybrid_exchange_nodes(ggml_context * ctx,
                                                ggml_tensor * hot,
                                                ggml_tensor * shared,
                                                ggml_tensor * cold,
                                                Ds4ClusterRuntime & rt,
                                                ggml_tensor ** combine_node,
                                                ggml_tensor ** export_node) {
    if (!ctx || !hot || !shared || !cold || !combine_node || !export_node) return nullptr;
    for (ggml_tensor * t : {hot, shared, cold}) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nelements(t) != ggml_nelements(hot)) return nullptr;
    }
    // In place throughout: each node passes its own tensor to its callback.
    // The dGPU exports hot + shared as one partial (one crossing of its link),
    // the iGPU adds cold + (hot + shared) and exchanges, and the import
    // overwrites the exported partial with the reduced sum.
    ggml_tensor * ex = ggml_cluster_allreduce_inplace(ctx, ggml_add(ctx, hot, shared), &ds4_hyb_export_cb, &rt);
    ggml_tensor * comb = ggml_cluster_allreduce_inplace(ctx, cold, &ds4_hyb_combine_cb, &rt);
    ggml_tensor * imp = ggml_cluster_allreduce_inplace(ctx, ex, &ds4_hyb_import_cb, &rt);
    *combine_node = comb;
    *export_node = ex;
    return imp;
}

ggml_tensor * ds4_cluster_allreduce_node(ggml_context * ctx,
                                         ggml_tensor * partial,
                                         Ds4ClusterRuntime & rt,
                                         bool inplace) {
    if (!ctx || !partial) return nullptr;
    if (!rt.comm || rt.comm->size() <= 1) return partial;
    if (partial->type != GGML_TYPE_F32 || !ggml_is_contiguous(partial)) {
        std::fprintf(stderr,
                     "[deepseek4-cluster] in-graph all-reduce needs a contiguous "
                     "F32 partial\n");
        return nullptr;
    }
    return inplace
        ? ggml_cluster_allreduce_inplace(ctx, partial,
                                         &ds4_cluster_allreduce_graph_callback, &rt)
        : ggml_cluster_allreduce(ctx, partial,
                                 &ds4_cluster_allreduce_graph_callback, &rt);
}

bool ds4_cluster_allreduce_layer_host(Ds4ClusterRuntime & rt,
                                      ggml_backend_t backend,
                                      float * partial_host,
                                      int n_embd,
                                      int n_tokens,
                                      int layer,
                                      DeepSeek4StepTelemetry * telemetry,
                                      std::string * err,
                                      bool read_back) {
    if (!rt.comm || rt.comm->size() <= 1) return true;
    if (!partial_host || n_embd <= 0 || n_tokens <= 0) {
        set_err(err, "cluster all-reduce: invalid host partial");
        return false;
    }
    if (!ds4_cluster_ffn_input_sent(rt)) return false;
    const auto t0 = ClusterClock::now();
    const size_t n = (size_t) n_embd * (size_t) n_tokens;
    bool fast_done = false;
    if (!read_back && !expert_only_fast_exchange(rt, partial_host, n, /*root=*/-1, &fast_done, err)) return false;
    if (fast_done) return true;
    if (!rt.ensure_scratch(backend, n, err)) return false;
    // ggml_backend_tensor_set completes the H2D copy before returning
    // (ggml-cuda copies on cudaStreamPerThread and synchronizes it), so the
    // collective enqueued next on the backend stream reads final data.
    ggml_backend_tensor_set(rt.scratch_f32, partial_host, 0, n * sizeof(float));
    if (!dense_fast_exchange(rt, backend, rt.scratch_f32->data, n, /*root=*/-1, &fast_done,
                             telemetry, err)) {
        return false;
    }
    if (!fast_done && !allreduce_device(rt, backend, rt.scratch_f32->data, n, layer,
                                        /*force_wait=*/true, telemetry, err)) {
        return false;
    }
    if (read_back) ggml_backend_tensor_get(rt.scratch_f32, partial_host, 0, n * sizeof(float));
    if (telemetry) telemetry->cluster_allreduce_us += us_since(t0);
    return true;
}

// ─── Lucebox additions ────────────────────────────────────────────────

namespace {

// A broadcast from rank 0 as an in-graph collective. `exact` keeps rank 0's
// values bit for bit (f32 on the wire even where the fast reduce rounds its
// payloads to bf16) and skips the upload hook, which belongs to the Engram
// keys of the plain broadcast.
void broadcast_in_graph(void * user, void * data, size_t n, void * stream, bool exact) {
    Ds4ClusterRuntime * rt = static_cast<Ds4ClusterRuntime *>(user);
    if (!rt || !rt->comm || rt->comm->size() <= 1 || n == 0 || !data) return;
    if (!exact && rt->before_broadcast && !rt->before_broadcast(data, n, stream)) {
        if (rt->node_error.empty()) rt->node_error = "upload before the in-graph broadcast failed";
    }
    if (ds4_cluster_dense_mode(*rt)) {
        // Dense-owner split: the other rank's rule, and a failed submit is an
        // error (see the sum above). Rank 1 sends its part of the layer's sum,
        // which rank 0 waits for, only after this row. So neither runs a ring
        // ahead.
        if (dense_fast_takes(*rt, n, /*root=*/0)) {
            if (!rt->fast->submit_from_root((float *) data, n, stream, /*root=*/0, exact, /*send_only=*/true) &&
                rt->node_error.empty()) {
                rt->node_error = "in-graph fast broadcast failed";
            }
            return;
        }
    } else if (rt->fast && rt->fast->ok() &&
               rt->fast->submit_from_root((float *) data, n, stream, /*root=*/0, exact)) {
        return;
    }
    std::string err;
    if (!rt->comm->broadcast_bytes(data, n * sizeof(float), /*root=*/0,
                                   (cluster::DeviceStream) stream, &err)) {
        if (rt->node_error.empty()) {
            rt->node_error = err.empty() ? "in-graph broadcast failed" : err;
        }
    }
}

void broadcast_graph_callback(void * user, void * data, size_t n, void * stream) {
    broadcast_in_graph(user, data, n, stream, /*exact=*/false);
}

void broadcast_exact_graph_callback(void * user, void * data, size_t n, void * stream) {
    broadcast_in_graph(user, data, n, stream, /*exact=*/true);
}

// The in-graph collective node runs its callback in place on a copy of
// `value`, or with `inplace` on `value` itself.
ggml_tensor * broadcast_node(ggml_context * ctx, ggml_tensor * value, Ds4ClusterRuntime & rt,
                             ggml_cluster_allreduce_fn callback, bool inplace = false) {
    if (!ctx || !value) return nullptr;
    if (rt.size() <= 1) return value;
    if (value->type != GGML_TYPE_F32) {
        std::fprintf(stderr, "[deepseek4-cluster] broadcast needs an F32 tensor\n");
        return nullptr;
    }
    if (!ggml_is_contiguous(value)) value = ggml_cont(ctx, value);
    return inplace ? ggml_cluster_allreduce_inplace(ctx, value, callback, &rt)
                   : ggml_cluster_allreduce(ctx, value, callback, &rt);
}

}  // namespace

ggml_tensor * ds4_cluster_broadcast_exact_node(ggml_context * ctx,
                                               ggml_tensor * value,
                                               Ds4ClusterRuntime & rt,
                                               bool inplace) {
    return broadcast_node(ctx, value, rt, &broadcast_exact_graph_callback, inplace);
}

ggml_tensor * ds4_cluster_broadcast_node(ggml_context * ctx,
                                         ggml_tensor * value,
                                         Ds4ClusterRuntime & rt) {
    return broadcast_node(ctx, value, rt, &broadcast_graph_callback);
}

bool ds4_cluster_broadcast_host(Ds4ClusterRuntime & rt,
                                ggml_backend_t backend,
                                float * data,
                                size_t n,
                                std::string * err) {
    if (!rt.comm || rt.comm->size() <= 1 || n == 0) return true;
    if (!data) {
        set_err(err, "cluster broadcast: null host buffer");
        return false;
    }
    bool fast_done = false;
    if (!expert_only_fast_exchange(rt, data, n, /*root=*/0, &fast_done, err)) return false;
    if (fast_done) return true;
    if (!rt.ensure_scratch(backend, n, err)) return false;
    cluster::DeviceStream stream = ggml_backend_cuda_get_stream(backend);
    ggml_backend_tensor_set(rt.scratch_f32, data, 0, n * sizeof(float));
    if (!dense_fast_exchange(rt, backend, rt.scratch_f32->data, n, /*root=*/0, &fast_done,
                             nullptr, err)) {
        return false;
    }
    if (!fast_done) {
        if (!rt.comm->broadcast_bytes(rt.scratch_f32->data, n * sizeof(float), 0, stream, err)) {
            return false;
        }
        if (!rt.comm->wait_stream(stream, rt.cfg ? rt.cfg->timeout_ms : 30000u, err)) return false;
    }
    ggml_backend_tensor_get(rt.scratch_f32, data, 0, n * sizeof(float));
    return true;
}

ggml_tensor * ds4_cluster_f16_scratch(Ds4ClusterRuntime & rt, ggml_backend_t backend, ggml_context * ctx,
                                      int n_embd, int n_tokens) {
    if (!ctx || !rt.ensure_scratch(backend, (size_t) n_embd * (size_t) n_tokens, nullptr)) return nullptr;
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_embd, n_tokens);
    t->view_src = rt.scratch_f32;
    t->view_offs = rt.scratch_elems * sizeof(ggml_fp16_t);
    return t;
}

bool ds4_cluster_ffn_input_sent(Ds4ClusterRuntime & rt) {
    if (!rt.ffn_input_sending) return true;
    rt.ffn_input_sending = false;
    std::string err;
    if (rt.comm->wait_aside(kFfnInputMark, rt.cfg->timeout_ms, &err)) return true;
    std::fprintf(stderr, "[deepseek4-cluster] FFN input not sent: %s\n", err.c_str());
    return false;
}

bool ds4_cluster_broadcast_ffn_input(Ds4ClusterRuntime & rt,
                                     ggml_backend_t backend,
                                     std::vector<float> & normed_host,
                                     const ggml_tensor * normed_dev,
                                     size_t n_normed,
                                     std::vector<int32_t> & selected,
                                     std::vector<float> & weights,
                                     std::string * err,
                                     bool aside) {
    const bool owner = rt.rank() == 0;
    const size_t n_routes = selected.size();
    const bool f16 = n_normed >= rt.ffn_input_f16_min;
    if (n_normed == 0 || n_routes == 0 || weights.size() != n_routes ||
        (owner && normed_host.size() != n_normed && !normed_dev)) {
        set_err(err, "cluster FFN input: invalid buffers");
        return false;
    }
    // Both ranks choose by size alone.
    const bool whole = n_normed + 2 * n_routes <= kFfnInputWholeMaxElems;
    const size_t at = whole ? n_normed : 0;
    std::vector<float> rows(at + 2 * n_routes, 0.0f);
    if (owner) {
        if (whole && normed_host.size() == n_normed) {
            std::copy(normed_host.begin(), normed_host.end(), rows.begin());
        } else if (whole) {
            ggml_backend_tensor_get(normed_dev, rows.data(), 0, n_normed * sizeof(float));
        }
        for (size_t i = 0; i < n_routes; ++i) {
            rows[at + i] = (float) selected[i];   // exact below 2^24
            rows[at + n_routes + i] = weights[i];
        }
    }
    if (!ds4_cluster_broadcast_host(rt, backend, rows.data(), rows.size(), err)) return false;
    if (!owner) {
        for (size_t i = 0; i < n_routes; ++i) {
            selected[i] = (int32_t) rows[at + i];
            weights[i] = rows[at + n_routes + i];
        }
    }
    if (whole) {
        if (!owner) normed_host.assign(rows.begin(), rows.begin() + (ptrdiff_t) n_normed);
        return true;
    }
    if (!rt.comm || rt.comm->size() <= 1) return true;
    void * dev = nullptr;
    if (owner && normed_dev) {
        dev = normed_dev->data;
    } else {
        if (!rt.ensure_scratch(backend, n_normed, err)) return false;
        dev = (char *) rt.scratch_f32->data + (f16 ? rt.scratch_elems * sizeof(ggml_fp16_t) : 0);
        if (owner) ggml_backend_tensor_set(rt.scratch_f32, normed_host.data(), 0, n_normed * sizeof(float));
    }
    cluster::DeviceStream stream = ggml_backend_cuda_get_stream(backend);
    const size_t bytes = n_normed * (f16 ? sizeof(ggml_fp16_t) : sizeof(float));
    if (aside && owner) {
        // Set only once it is queued: nothing waits on a send that failed.
        rt.ffn_input_sending = rt.comm->aside(stream, kFfnInputMark, [&](cluster::DeviceStream own) {
            return rt.comm->broadcast_bytes(dev, bytes, 0, own, err);
        });
        return rt.ffn_input_sending;
    }
    if (!rt.comm->broadcast_bytes(dev, bytes, 0, stream, err)) return false;
    return rt.comm->wait_stream(stream, rt.cfg ? rt.cfg->timeout_ms : 30000u, err);
}

bool ds4_cluster_sum_ahead(Ds4ClusterRuntime & rt, ggml_backend_t backend, ggml_tensor * part, int slot,
                           std::string * err) {
    const size_t n = (size_t) ggml_nelements(part);
    // Not what the other rank's sum takes, or one that would move the scratch
    // under the block before.
    if (dense_fast_takes(rt, n, /*root=*/-1) || rt.scratch_elems < n) return false;
    ggml_backend_tensor_memset(part, 0, 0, ggml_nbytes(part));
    return rt.comm->aside(ggml_backend_cuda_get_stream(backend), kDs4ClusterSumMark + slot,
                          [&](cluster::DeviceStream own) {
        return allreduce_device(rt, backend, part->data, n, /*layer=*/-1, /*force_wait=*/false, nullptr, err, own);
    });
}

bool ds4_cluster_copy_scratch(const Ds4ClusterRuntime & rt, ggml_tensor * dst) {
    if (!rt.scratch_f32 || !dst || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        ggml_nbytes(dst) > ggml_nbytes(rt.scratch_f32)) {
        return false;
    }
    ggml_init_params params{};
    params.mem_size = 2 * ggml_tensor_overhead();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * view = ctx ? ggml_view_4d(ctx, rt.scratch_f32, dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                                            dst->nb[1], dst->nb[2], dst->nb[3], 0) : nullptr;
    const bool ok = view && ggml_backend_view_init(view) == GGML_STATUS_SUCCESS;
    if (ok) ggml_backend_tensor_copy(view, dst);
    if (ctx) ggml_free(ctx);
    return ok;
}

bool ds4_cluster_allgather_i32(Ds4ClusterRuntime & rt,
                               ggml_backend_t backend,
                               int32_t value,
                               std::vector<int32_t> & out,
                               std::string * err) {
    const int n = std::max(1, rt.size());
    std::vector<float> slots((size_t) n, 0.0f);
    slots[(size_t) std::max(0, rt.rank())] = (float) value;   // exact below 2^24
    if (rt.comm && rt.comm->size() > 1 &&
        !ds4_cluster_allreduce_layer_host(rt, backend, slots.data(), n, 1, -1, nullptr, err)) {
        return false;
    }
    out.resize((size_t) n);
    for (int i = 0; i < n; ++i) out[(size_t) i] = (int32_t) slots[(size_t) i];
    return true;
}

bool ds4_cluster_resident(const Ds4ClusterRuntime & rt, int layer, int expert) {
    return rt.rank_placement.is_hot(layer, expert);
}

}  // namespace luce::common

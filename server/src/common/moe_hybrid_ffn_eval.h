// Common MoE hybrid FFN evaluation — hot experts on GPU, cold on CPU, concurrent.

#pragma once

#include <future>
#include <memory>
#include <string>

#include "moe_hybrid_expert_cache.h"
#include "moe_hybrid_types.h"
#include "moe_hybrid_storage.h"
#include "moe_expert_compute.h"

#include "ggml-backend.h"

#include <cstdint>
#include <vector>

namespace luce::common {

// Choose the quarter-route main-owner quota that minimizes the slower owner's
// estimated completion time. Returns zero for invalid inputs.
int moe_balanced_main_slots_x4(int top_k, double main_to_peer_rate);

// Select the phase-specific owner maps for ordinary routing, or the physical
// residency maps required by dynamic route balancing. The peer physical map
// must remain complete because it receives the exact complement of the
// dynamically capped main-owner routes.
struct MoeHybridOwnerMapView {
    const std::vector<int32_t> * main = nullptr;
    const std::vector<int32_t> * peer = nullptr;
};

MoeHybridOwnerMapView moe_hybrid_owner_maps(
    const MoeHybridLayerStorage & storage,
    bool dynamic_route_balance);

// GPU-resident residual combine graph: output = residual + hot_out + cold_correction.
struct ResidualCombineGraph {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_tensor * residual_in = nullptr;
    ggml_tensor * hot_in = nullptr;
    ggml_tensor * cold_in = nullptr;
    ggml_tensor * output = nullptr;

    ResidualCombineGraph() = default;
    ~ResidualCombineGraph() { free(); }
    ResidualCombineGraph(const ResidualCombineGraph &) = delete;
    ResidualCombineGraph & operator=(const ResidualCombineGraph &) = delete;
    ResidualCombineGraph(ResidualCombineGraph && o) noexcept
        : ctx(o.ctx), gf(o.gf), alloc(o.alloc),
          residual_in(o.residual_in), hot_in(o.hot_in),
          cold_in(o.cold_in), output(o.output) {
        o.ctx = nullptr; o.gf = nullptr; o.alloc = nullptr;
        o.residual_in = nullptr; o.hot_in = nullptr;
        o.cold_in = nullptr; o.output = nullptr;
    }
    ResidualCombineGraph & operator=(ResidualCombineGraph && o) noexcept {
        if (this != &o) {
            free();
            ctx = o.ctx; gf = o.gf; alloc = o.alloc;
            residual_in = o.residual_in; hot_in = o.hot_in;
            cold_in = o.cold_in; output = o.output;
            o.ctx = nullptr; o.gf = nullptr; o.alloc = nullptr;
            o.residual_in = nullptr; o.hot_in = nullptr;
            o.cold_in = nullptr; o.output = nullptr;
        }
        return *this;
    }
    bool valid() const { return ctx && gf && alloc && output; }
    void free();
    void destroy();
};

bool build_residual_combine_graph(ResidualCombineGraph & out, ggml_backend_t backend, int n_embd);

// GPU-resident state for the decode loop.
struct GpuResidentState {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * act_cur = nullptr;

    ResidualCombineGraph combine;

    GpuResidentState() = default;
    ~GpuResidentState() { destroy(); }
    GpuResidentState(const GpuResidentState &) = delete;
    GpuResidentState & operator=(const GpuResidentState &) = delete;
    GpuResidentState(GpuResidentState && o) noexcept
        : ctx(o.ctx), buf(o.buf), act_cur(o.act_cur),
          combine(std::move(o.combine)) {
        o.ctx = nullptr; o.buf = nullptr; o.act_cur = nullptr;
    }
    GpuResidentState & operator=(GpuResidentState && o) noexcept {
        if (this != &o) {
            destroy();
            ctx = o.ctx; buf = o.buf; act_cur = o.act_cur;
            combine = std::move(o.combine);
            o.ctx = nullptr; o.buf = nullptr; o.act_cur = nullptr;
        }
        return *this;
    }
    bool valid() const { return ctx && buf && act_cur && combine.valid(); }
    void destroy();
};

bool init_gpu_resident_state(GpuResidentState & out, ggml_backend_t backend, int n_embd);

struct MoeHybridFfnTelemetry {
    uint64_t ffn_wall_us = 0;
    uint64_t partition_us = 0;
    uint64_t hot_us = 0;
    uint64_t cold_us = 0;
    uint64_t shared_us = 0;
    uint64_t combine_us = 0;
    uint64_t hot_graph_build_us = 0;
    uint64_t hot_input_us = 0;
    uint64_t hot_compute_us = 0;
    uint64_t hot_read_us = 0;
    uint64_t cold_graph_build_us = 0;
    uint64_t cold_input_us = 0;
    uint64_t cold_compute_us = 0;
    uint64_t cold_read_us = 0;
    uint64_t hot_graph_builds = 0;
    uint64_t hot_graph_hits = 0;
    uint64_t cold_graph_builds = 0;
    uint64_t cold_graph_hits = 0;
    int hot_selected = 0;
    int cold_selected = 0;
};

// Inputs owned by a scheduler-allocated hybrid FFN graph. The lookup tensors
// map global router IDs to each backend's compact expert stack and mask the
// slots owned by the other backend without a host-side routing round trip.
struct MoeHybridGraphInputs {
    // True only when this graph actually uses batch-wide owner balancing.
    // The request can fall back to static ownership for unsupported maps or
    // widths, so consumers must not infer this from the process environment.
    bool dynamic_route_balance = false;
    ggml_tensor * router_weights = nullptr;
    std::vector<ggml_tensor *> router_nodes;
    // q>1 decomposes the six selected routes into a four-wide head and a
    // padded two-wide tail.  Keep those derived ID/weight tensors on the main
    // owner and schedule them before either expert branch.  Otherwise the
    // scheduler discovers the cold branch first and inserts a second
    // main->peer copy in the middle of cold execution, which synchronizes the
    // peer stream before the hot branch can be submitted.
    std::vector<ggml_tensor *> route_prefork_nodes;
    // [1, n_expert, q, 1] immutable per-owner lookup rows. Keeping the q
    // replicas in the input avoids per-step GPU REPEAT kernels and the split
    // boundaries they introduce in a heterogeneous graph.
    ggml_tensor * hot_local_lut = nullptr;
    ggml_tensor * hot_valid_lut = nullptr;
    ggml_tensor * cold_local_lut = nullptr;
    ggml_tensor * cold_valid_lut = nullptr;
    // Streamed owner (see MoeStreamedOwner): the route post and the slot
    // lookup rows the host answers in the graph; its nodes join the cold
    // owner's lists because the slots live on the secondary device.
    ggml_tensor * stream_post = nullptr;
    ggml_tensor * stream_local_lut = nullptr;
    ggml_tensor * stream_valid_lut = nullptr;
    ggml_tensor * output = nullptr;
    // Exact owner-local partials exposed for consumers that can fold the
    // hot+cold reduction into their own kernel.  peer_output is the stable
    // main-backend activation produced by the existing deferred peer copy;
    // neither tensor changes expert placement or routing semantics.
    ggml_tensor * main_output = nullptr;
    ggml_tensor * peer_output = nullptr;
    // Input, set by the caller before building: return the owners' partials
    // unjoined (main_output on the main backend, peer_raw on the secondary
    // owner's backend, output = main_output) so the caller can combine them
    // itself -- the cluster hybrid exchange adds them on the secondary owner.
    bool external_join = false;
    uint64_t spec_root_mask = 0;
    int      spec_budget    = 0;
    ggml_tensor * peer_raw = nullptr;
    // Input, set by the caller before building, with a schedule graph: the owners overlap (moe_overlap.h). The secondary
    // owner's sum is queued right after the routes, then the main owner's routed experts and shared expert, then the
    // join; every node of the main owner's shared expert is listed in hot_nodes. The caller marks each join_nodes entry
    // with moe_overlap_mark_join.
    bool overlap_owners = false;
    // Input, set by the caller before building: the caller computes the graph with batch-invariant products
    // (ggml_backend_cuda_set_mmvq_batch_invariant). Overlapping owners then serve a step of several rows with one
    // product per projection, whose rows share each routed expert's weight reads (moe_overlap.h, 3), instead of one
    // product per row.
    bool batch_invariant_rows = false;
    // Input, set by the caller before building (split steps with a device join): weights the main owner reads next,
    // in the order it reads them. Right after its own experts the main owner reads up to prefetch_bytes of them, in its
    // wait for the secondary owner's sum, so its last-level cache holds them when they are used
    // (ggml_moe_fused_prefetch). Nothing the graph reads changes.
    std::vector<ggml_tensor *> prefetch_next;
    size_t prefetch_bytes = 0;
    // Input, set by the caller before building (split steps with a device join): main-owner nodes that need none of
    // this layer's results, queued right after its own experts and ahead of the prefetch read, so they run in the
    // same wait without evicting what that read loaded.
    std::vector<ggml_tensor *> wait_work;
    // Backend-affinity hints consumed after the multi-backend scheduler is
    // created. Keeping every intermediate of a routed branch on its weight
    // backend avoids gate/up -> activation -> down ping-pong copies.
    std::vector<ggml_tensor *> hot_remap_nodes;
    std::vector<ggml_tensor *> cold_remap_nodes;
    std::vector<ggml_tensor *> hot_nodes;
    std::vector<ggml_tensor *> cold_nodes;
    // Main-backend nodes that first consume a completed cold branch. Hash
    // layers can append two joins because six routes are lowered as 4 + 2.
    std::vector<ggml_tensor *> join_nodes;
    // Main-backend peer-copy ops whose src[0] stays on the cold owner. The
    // scheduler attaches a dedicated producer event to each node.
    std::vector<ggml_tensor *> deferred_peer_copy_nodes;
};

enum class MoeHybridJoinMode {
    // Reduce each owner's routes locally, then add the two partial sums. This
    // minimizes transfer size and is the fast path for one GPU runtime.
    OwnerPartialSums,
    // Preserve the model's route order across owners and perform one final
    // reduction on the main backend. Cross-runtime execution uses this mode
    // to avoid changing floating-point association at the owner boundary.
    CanonicalRouteOrder,
};

enum class MoeHybridRouteBalance {
    Allowed,
    Disabled,
};

// Process-wide graph policy parsed once from the model-neutral environment
// variables. Legacy DS4 spellings remain accepted by the implementation, but
// graph builders and scheduler setup consume this typed view instead of
// independently re-reading configuration in hot paths.
struct MoeHybridGraphPolicy {
    bool grouped_mmvq = false;
    bool fused_combine = false;
    bool fused_gate_up = false;
    bool coarse_owner = false;
    bool coarse_owner_split = false;
    bool align_shared_ids = false;
    bool device_join = false;
    bool route_prefork = false;
    bool targeted_join_split = false;
};

const MoeHybridGraphPolicy & moe_hybrid_graph_policy();

// Slot stacks ([.., .., n_slots]) of experts that neither owner holds and
// that a device cache streams in, computed as a third owner on the secondary
// device. The graph posts the layer's routes to a host mailbox channel (see
// MoeStreamedMailbox) ahead of the secondary branch and waits for the slot
// lookup rows right before the streamed branch.
struct MoeStreamedOwner {
    ggml_tensor * gate = nullptr;
    ggml_tensor * up = nullptr;
    ggml_tensor * down = nullptr;
    ggml_tensor * gate_up = nullptr;
    const MoeStreamedMailbox::Channel * channel = nullptr;
};

// Append a device-resident hot+cold+shared MoE FFN to an existing graph.
// `global_ids` and `router_weights` are [n_expert_used, n_tokens]. Weight
// tensors in `storage` determine scheduler placement on the two GPU backends.
// When `schedule_graph` is non-null, the cold branch is expanded immediately.
// The default path inserts a peer-owned fence before the final main-backend
// join; targeted-join scheduling can instead mark the join itself as a fresh
// split. Both forms submit cold and hot/shared independently before gathering
// the peer result. Consumers may use main_output + peer_output to fuse the
// exact final add into their next op.
bool build_moe_hybrid_ffn_graph(
    ggml_context *                 ctx,
    ggml_cgraph *                  schedule_graph,
    const MoeHybridConfig &        cfg,
    const MoeLayerDesc &           desc,
    const MoeHybridLayerStorage &  storage,
    ggml_tensor *                  inp,
    ggml_tensor *                  global_ids,
    ggml_tensor *                  router_weights,
    int                            n_tokens,
    MoeHybridGraphInputs &         out,
    bool                           include_shared = true,
    bool                           allow_fused_combine = false,
    MoeHybridJoinMode              join_mode =
                                       MoeHybridJoinMode::OwnerPartialSums,
    MoeHybridRouteBalance          route_balance =
                                       MoeHybridRouteBalance::Allowed,
    const MoeStreamedOwner *       streamed = nullptr);

// Weighted routed experts of one stacked weight set, built like an owner
// stack: out[:, t] = sum_k wts[k, t] * expert_{sel[k, t]}(inp[:, t]).
// gate/up/down (or gate_up/down) are [.., .., n_stack]; sel and wts are
// [n_routes, n_tokens]. Returns nullptr when the stack is incomplete.
ggml_tensor * build_moe_routed_experts(
    ggml_context *          ctx,
    const MoeHybridConfig & cfg,
    const MoeLayerDesc &    desc,
    ggml_tensor *           gate,
    ggml_tensor *           up,
    ggml_tensor *           down,
    ggml_tensor *           gate_up,
    ggml_tensor *           inp,
    ggml_tensor *           sel,
    ggml_tensor *           wts,
    int                     n_routes,
    int                     n_tokens);

int moe_hybrid_expert_compute_batch_limit();
int moe_hybrid_prefill_hot_sub_batch_limit();

// Single-token hybrid FFN: hot on GPU, cold on CPU, combine on host.
bool eval_moe_hybrid_ffn_single(
    ggml_backend_t                  gpu_backend,
    const MoeHybridConfig &         cfg,
    const MoeLayerDesc &            desc,
    MoeHybridLayerStorage &         storage,
    ggml_backend_t                  cpu_backend,
    const float *                   cur_host,
    const int32_t *                 selected_ids,
    const float *                   selected_weights,
    int                             n_selected,
    std::vector<float> &            out,
    MoeHybridFfnTelemetry *         telemetry = nullptr,
    std::string *                   err = nullptr);

// Shared policy gate for paths that consume expert-major prefill outputs.
inline constexpr int kMoeExpertMajorPrefillMinTokens = 64;
inline constexpr bool moe_expert_major_prefill_policy_enabled(
        int n_tokens, bool enabled, int min_tokens) {
    return enabled && n_tokens >= min_tokens;
}
inline constexpr bool moe_cold_input_first_policy_enabled(
        bool has_backend_input, bool enabled, bool batched_peer_copies) {
    return has_backend_input && enabled && !batched_peer_copies;
}
bool moe_expert_major_prefill_enabled(int n_tokens);
// True when every layer's hot-only batch of n_tokens rows rounds an f32 input
// to F16 (the WMMA kernels), so that an F16 one gives the same output.
bool moe_hot_only_prefill_reads_f16(ggml_backend_t backend, const MoeHybridStorage & storage, int n_tokens,
                                    int n_expert_used);
// LUCE_DS4_SPLIT_DEVICE_JOIN=1: a split (reduced secondary stack) heterogeneous
// prefill publishes both owners' partials into the device join tensors instead
// of combining them on the host. Callers and the FFN must agree on it.
bool moe_split_owner_device_join_enabled();

// Pipelined layer-major prefill: a heterogeneous expert-major call whose
// device outputs carry a free slot returns after its hot owner and leaves the
// cold owner running; the caller completes the join later with wait() (the
// cold inputs are owned by the slot, not the caller's frame).
struct MoeDeferredColdJoin {
    std::shared_future<bool> future;
    std::shared_ptr<void> keep;
    std::string * err = nullptr;
    // Set by the caller. input: an F32 [n_embd, >= n_tokens] tensor on the
    // cold owner's device the routed input crosses into (side stream), so
    // the caller may route again at once; input_ready: an event on the primary
    // device recorded on the side stream after that input transfer so the cold
    // owner waits on it once it owns the cold backend; done: an event on the
    // cold device the cold owner records after its partial's copy (wait on it
    // before reading the cold output); after: the join this cold owner runs
    // behind (one owner at a time drives the cold device).
    ggml_tensor * input = nullptr;
    ggml_backend_event_t input_ready = nullptr;
    ggml_backend_event_t done = nullptr;
    const MoeDeferredColdJoin * after = nullptr;
    bool pending() const { return future.valid(); }
    bool wait(std::string * err_out);
};

// Optional device-resident owner destinations for long heterogeneous prefill.
// When present, the hot/shared and cold partials are copied directly into
// these target-backend tensors; the caller can add them in its next graph
// without reading either full hidden-state buffer through the CPU.
struct MoeHybridDeviceOutputs {
    ggml_backend_t backend = nullptr;
    ggml_tensor * hot = nullptr;
    ggml_tensor * cold = nullptr;
    // Optional: defer the cold owner's join into this slot (see above).
    MoeDeferredColdJoin * defer = nullptr;

    bool valid() const { return backend && hot && cold; }
};

// Batched hybrid prefill FFN: hot and cold owners execute concurrently.
bool eval_moe_hybrid_ffn_batched(
    ggml_backend_t                  gpu_backend,
    ggml_backend_t                  cpu_backend,
    const MoeHybridConfig &         cfg,
    const MoeLayerDesc &            desc,
    MoeHybridLayerStorage &         storage,
    const float *                   cur_host,
    const int32_t *                 selected_ids,
    const float *                   selected_weights,
    int                             n_tokens,
    std::vector<float> &            out,
    std::string *                   err = nullptr,
    ggml_gallocr_t *                p_hot_alloc = nullptr,
    ggml_gallocr_t *                p_cold_alloc = nullptr,
    MoeExpertCompute *                expert_compute = nullptr,
    const MoeExpertLayer *            expert_layer = nullptr,
    MoeHybridFfnTelemetry *         telemetry = nullptr,
    // Optional device-resident [n_embd, n_tokens] activation. Long
    // heterogeneous prefill uses this to avoid a GPU -> host -> GPU bounce
    // before both expert owners start. `cur_host` may be null when set.
    ggml_tensor *                   cur_backend = nullptr,
    // Optional target-backend partial destinations. Supported by the long
    // in-process expert-major path; `out` is not materialized when active.
    const MoeHybridDeviceOutputs *  device_outputs = nullptr);

// Hot-only batched prefill: all selected experts are in VRAM.
// Skips cold graph build, CPU compute, and merge — pure GPU path.
bool eval_moe_hot_only_batched(
    ggml_backend_t                  gpu_backend,
    const MoeHybridConfig &         cfg,
    const MoeLayerDesc &            desc,
    MoeHybridLayerStorage &         storage,
    const float *                   cur_host,
    const int32_t *                 selected_ids,
    const float *                   selected_weights,
    int                             n_tokens,
    std::vector<float> &            out,
    std::string *                   err = nullptr,
    ggml_gallocr_t *                p_hot_alloc = nullptr);

// GPU-resident single-token hybrid FFN: keeps data on GPU, only reads router
// IDs to CPU for hot/cold partitioning.
bool eval_moe_hybrid_ffn_gpu_resident(
    ggml_backend_t                  gpu_backend,
    const MoeHybridConfig &         cfg,
    const MoeLayerDesc &            desc,
    MoeHybridLayerStorage &         storage,
    ggml_backend_t                  cpu_backend,
    ggml_tensor *                   ffn_post_gpu,
    ggml_tensor *                   ffn_residual_gpu,
    GpuResidentState &              gpu_state,
    const int32_t *                 selected_ids,
    const float *                   selected_weights,
    int                             n_selected,
    MoeExpertCompute *                expert_compute = nullptr,
    const MoeExpertLayer *            expert_layer = nullptr);

struct CachedHotGraphOptions {
    float swiglu_clamp = 0.0f;
    bool gpu_remap = false;
    int n_expert = 0;
    ggml_mixed_mmq_policy mixed_mmq_policy = GGML_MIXED_MMQ_DEFAULT;
};

// Build/rebuild cached hot FFN graph.
bool build_cached_hot_graph(
    CachedFfnGraph & out,
    ggml_backend_t backend,
    ggml_tensor * gate_tensor,
    ggml_tensor * up_tensor,
    ggml_tensor * down_tensor,
    ggml_tensor * gate_up_tensor,
    float gate_scale,
    float up_scale,
    float down_scale,
    float gate_up_scale,
    const MoeLayerDesc & desc,
    int n_embd,
    int n_ff_exp,
    int n_hot,
    CachedHotGraphOptions options = {});

// Build/rebuild cached MoE expert compute graph.
bool build_cached_cold_graph(
    CachedFfnGraph & out,
    ggml_backend_t cpu_backend,
    ggml_tensor * gate_tensor,
    ggml_tensor * up_tensor,
    ggml_tensor * down_tensor,
    ggml_tensor * gate_up_tensor,
    float gate_scale,
    float up_scale,
    float down_scale,
    float gate_up_scale,
    int n_embd,
    int n_ff_exp,
    int n_cold,
    float swiglu_clamp = 0.0f,
    ggml_mixed_mmq_policy mixed_mmq_policy = GGML_MIXED_MMQ_DEFAULT);

// Shared expert only, batched [n_embd, n_tokens] on the GPU backend. Used by
// the cluster expert-parallel path, which evaluates routed experts without
// the shared term (MoeLayerDesc with shexp tensors cleared), all-reduces the
// routed partial across ranks and adds this local result afterwards. Cached
// per n_tokens in storage.shared_batched_graph. `out` is zero-filled when the
// layer has no shared expert.
bool eval_moe_shared_expert_batched(
    ggml_backend_t                  gpu_backend,
    const MoeHybridConfig &         cfg,
    const MoeLayerDesc &            desc,
    MoeHybridLayerStorage &         storage,
    const float *                   cur_host,
    int                             n_tokens,
    std::vector<float> &            out,
    std::string *                   err = nullptr);

// Build cached hot-only batched graph for prefill (n_tokens=MMQ_SAFE_SUB_BATCH).
bool build_cached_hot_batched_graph(
    CachedHotBatchedGraph & out,
    ggml_backend_t gpu_backend,
    const MoeHybridLayerStorage & storage,
    const MoeLayerDesc & desc,
    const MoeHybridConfig & cfg,
    int n_tokens);

}  // namespace luce::common

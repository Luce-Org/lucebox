// Target device discovery and `--target-device auto` selection.
//
// Enumeration talks to the compiled GPU runtime; the selection policy is a
// pure function over the enumerated facts so it can be tested without a GPU.

#pragma once

#include "common/backend_args.h"
#include "common/model_capabilities.h"
#include "common/paged_attention_config.h"
#include "ggml.h"
#include "placement_backend.h"
#include "placement_config.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace luce::common {

struct GpuDeviceInfo {
    int         index = -1;
    std::string name;
    std::string arch;          // gfx arch on HIP, sm_XY on CUDA
    bool        integrated = false;
    uint64_t    total_bytes = 0;
    uint64_t    free_bytes = 0;    // filled only when queried
    // Another process runs compute work here (filled only when queried; HIP
    // on Linux reads the KFD queues, other runtimes leave it false).
    bool        busy = false;
    std::string busy_by;       // e.g. "pid 1234 (luce_server)"
};

// Devices of the compiled backend, in runtime order (the order hip:N and
// cuda:N refer to). Reading free memory and other processes' use opens a
// runtime context on every device, so it is opt-in; choose_auto_target_device
// uses total memory only.
std::vector<GpuDeviceInfo> enumerate_gpu_devices(bool query_free = false);

// Bytes the target weights need: the GGUF file size, summed over every part
// of a split GGUF. Returns 0 when the file or any of its parts cannot be read.
uint64_t gguf_model_bytes(const std::string & path);

// GPU-resident weight breakdown read from the GGUF shard headers:
//  - total_bytes: GPU-resident weights across all shards (excludes host-only
//    tables per architecture: qwen4exp token_embd + per_layer_token_embd,
//    deepseek4/4.1 token_embd + engram_embd; inkling2 uploads all raw tensors).
//    Falls back to gguf_model_bytes() for architectures without a split
//    breakdown or metadata-only test files.
//  - dense_bytes / expert_bytes: non-expert vs routed MoE expert weight bytes
//    when has_expert_split is true (total_bytes == dense_bytes + expert_bytes).
//  - has_unstreamable_experts: true when routed experts use mixed-codebook
//    qtypes (ROCmFP2/3 MIX) whose per-expert decode tables require resident
//    stacks and cannot stream from storage.
struct GgufModelMemory {
    uint64_t total_bytes = 0;
    uint64_t dense_bytes = 0;
    uint64_t expert_bytes = 0;
    bool     has_expert_split = false;
    bool     has_unstreamable_experts = false;
};

GgufModelMemory gguf_model_memory(const std::string & path,
                                  bool allow_missing_extra_shards = false);

// Options for sizing a model's KV cache from its GGUF header.
struct GgufKvCacheOptions {
    ggml_type   cache_type_k = GGML_TYPE_COUNT;
    ggml_type   cache_type_v = GGML_TYPE_COUNT;
    int         max_concurrency = 1;
    bool        paged_attention = false;
    uint64_t    kv_pool_tokens = 0;
    int         chunk = 512;
    bool        with_vision = false;
    // qwen4exp KVFlash pool: 0 = unpooled (full max_ctx), >0 = explicit pool
    // tokens, <0 = "auto" pool (sized to remaining memory; MTP/recall still
    // scale with logical max_ctx).
    int         kvflash_pool = 0;
    bool        kvflash_recall = false;
    // inkling2/inkling2_loop drafter path (empty: check LUCE_INKLING2_DSPARK)
    // and verify width (1 disables drafting).
    std::string draft_path;
    int         verify_width = 0;
};

// True when an Inkling 2 launch uses a 2DSD loop-context drafter (which keeps
// all 60 planes and its 5-layer F16 draft KV on the target GPU without Split-KV).
bool gguf_inkling2_uses_2dsd(const std::string & model_path,
                             const std::string & draft_path,
                             int verify_width = 0);

// Bytes the KV cache needs at `max_ctx`, for models whose cache follows from
// the GGUF header:
//  - Qwen3.5/3.6 hybrids (1 sequence; paged serving sizes its pool from
//    whatever memory is left)
//  - Qwen3.8-Flash-Next / Qwen4 (qwen4exp: full-attention + indexer caches
//    across `max_concurrency` slots, plus embedded MTP; respects KVFlash pool
//    while keeping MTP and recall buffers at logical `max_ctx`)
//  - Inkling 2 / LuceLoop (inkling2/inkling2_loop: global attention layers,
//    plus 2DSD coda planes, 5-layer F16 draft KV and multi-slot cap when 2DSD
//    is active)
//  - DeepSeek V4 / V4.1 (deepseek4/deepseek41: contiguous or paged primary KV
//    from layer compression geometry)
// Returns 0 for other families (e.g. Gemma4) and unreadable/incomplete files:
// the flat margin below is all they get.
uint64_t gguf_kv_cache_bytes(const std::string & path, int max_ctx,
                             const GgufKvCacheOptions & opts);

inline uint64_t gguf_kv_cache_bytes(const std::string & path, int max_ctx,
                                    ggml_type cache_type_k = GGML_TYPE_COUNT,
                                    ggml_type cache_type_v = GGML_TYPE_COUNT,
                                    int max_concurrency = 1) {
    GgufKvCacheOptions opts;
    opts.cache_type_k = cache_type_k;
    opts.cache_type_v = cache_type_v;
    opts.max_concurrency = max_concurrency;
    return gguf_kv_cache_bytes(path, max_ctx, opts);
}

// Tokens a decode drafter proposes per step, from its GGUF header
// (<arch>.dflash.block_size); 0 when the file is not a GGUF or has no such key.
uint32_t gguf_draft_block_size(const std::string & draft_path);

// Bytes a Qwen3.5/3.6/3.8 hybrid target allocates on its GPU for speculative
// rollback (rollback_cache_bytes, chain_rollback_policy.h), with the shape from
// the target's GGUF header. The backend allocates them at the first request
// with a drafter, not at load, so a placement that leaves them out loads and
// then fails every request. Returns 0 for other families and unreadable files.
uint64_t gguf_rollback_cache_bytes(const std::string & model_path, int max_verify_tokens,
                                   bool checkpoint_f32, bool specla);

inline uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b
        ? std::numeric_limits<uint64_t>::max()
        : a + b;
}

inline uint64_t sat_mul_u64(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return 0;
    return a > std::numeric_limits<uint64_t>::max() / b
        ? std::numeric_limits<uint64_t>::max()
        : a * b;
}

// Whether DeepSeek4/4.1 expert-parallel placement may stream overflow experts
// from storage for this launch configuration.
inline bool deepseek4_can_stream_expert_parallel(bool paged_attention,
                                                 int max_concurrency,
                                                 bool has_unstreamable_experts) {
    if (has_unstreamable_experts) return false;
    if (paged_attention && max_concurrency > DEEPSEEK4_MAX_STREAMED_PAGED_SEQUENCES) {
        return false;
    }
    return true;
}

// Headroom for compute buffers, runtime overhead and any cache the estimate
// does not cover: a tenth of the weights, kept between 2 and 4 GiB.
inline uint64_t auto_device_margin(uint64_t model_bytes) {
    const uint64_t min_margin = 2ull << 30;
    const uint64_t max_margin = 4ull << 30;
    uint64_t margin = model_bytes / 10;
    if (margin < min_margin) margin = min_margin;
    if (margin > max_margin) margin = max_margin;
    return margin;
}

// Weights, the estimated KV cache (0 when unknown), and the headroom margin.
inline uint64_t auto_device_required_bytes(uint64_t model_bytes, uint64_t kv_bytes = 0) {
    return sat_add_u64(sat_add_u64(model_bytes, kv_bytes), auto_device_margin(model_bytes));
}

struct AutoDeviceChoice {
    int         index = -1;    // -1: no device available
    bool        fits = false;  // the model fits resident on the choice
    std::string reason;
};

// Prefer a device the whole model fits on, discrete GPUs before integrated
// ones (they have their own memory bandwidth), then runtime order. When no
// device fits, take the largest one: backends with expert or layer offload
// can still run there, and it gives the monolithic loaders the best chance.
inline AutoDeviceChoice choose_auto_target_device(
    const std::vector<GpuDeviceInfo> & devices,
    uint64_t model_bytes,
    uint64_t kv_bytes = 0)
{
    AutoDeviceChoice choice;
    if (devices.empty()) {
        choice.reason = "no GPU devices found";
        return choice;
    }
    const uint64_t need = auto_device_required_bytes(model_bytes, kv_bytes);
    const GpuDeviceInfo * best = nullptr;
    for (const GpuDeviceInfo & device : devices) {
        if (device.total_bytes < need) continue;
        if (!best || (best->integrated && !device.integrated)) best = &device;
    }
    if (best) {
        choice.index = best->index;
        choice.fits = true;
        choice.reason = best->integrated
            ? "first integrated GPU that fits the model"
            : "first discrete GPU that fits the model";
        return choice;
    }
    for (const GpuDeviceInfo & device : devices) {
        if (!best || device.total_bytes > best->total_bytes) best = &device;
    }
    choice.index = best->index;
    choice.reason = "no GPU holds the model with headroom; using the largest one";
    return choice;
}

// How an architecture spreads one model over several local GPUs.
enum class MultiGpuTechnique {
    None,            // one device only
    LayerSplit,      // --target-devices: contiguous layer ranges per GPU
    ExpertParallel,  // --expert-device: dense work and hot experts on the
                     // main GPU, the remaining routed experts on a second one
};

inline const char * multi_gpu_technique_name(MultiGpuTechnique technique) {
    switch (technique) {
        case MultiGpuTechnique::LayerSplit:     return "layer split";
        case MultiGpuTechnique::ExpertParallel: return "expert parallel";
        case MultiGpuTechnique::None:           break;
    }
    return "single device";
}

// Architectures that support in-process multi-GPU expert parallelism via
// `--expert-device`. Matches apply_expert_device() in server_main.cpp.
inline bool arch_supports_expert_parallel(const std::string & arch) {
    return arch_is_deepseek4_family(arch) ||
           arch == "qwen4exp" ||
           arch_is_inkling2_family(arch) ||
           arch == "nemochonk";
}

// The qualified multi-GPU path of each family: DeepSeek V4 / V4.1,
// Qwen3.8-Flash-Next / Qwen4 (qwen4exp), and Inkling 2 pair a primary GPU with
// an expert GPU through `--expert-device`; other families with a layer-split
// adapter split by layer.
inline MultiGpuTechnique arch_multi_gpu_technique(const std::string & arch) {
    if (arch_supports_expert_parallel(arch)) return MultiGpuTechnique::ExpertParallel;
    if (arch_supports_layer_split(arch)) return MultiGpuTechnique::LayerSplit;
    return MultiGpuTechnique::None;
}

// Auto placement must not replace a working single-device feature with an
// adapter that rejects or ignores it, nor override an explicit --expert-device.
// Explicit split requests are still validated by the normal feature gate.
inline MultiGpuTechnique auto_multi_gpu_technique(
    const std::string & arch, const BackendArgs & args)
{
    // A separately placed vision encoder is supported only by the
    // single-target DeepSeek layout, not by its expert-parallel path.
    if (args.expert_device.has_value() || args.mmproj_device.has_value() ||
        args.remote_target_shard.enabled() ||
        args.device.split_mode != TargetSplitMode::Layer) {
        return MultiGpuTechnique::None;
    }
    const MultiGpuTechnique technique = arch_multi_gpu_technique(arch);
    const ArchCapabilities * caps = find_arch_capabilities(arch);
    if (technique == MultiGpuTechnique::LayerSplit &&
        (args.mmproj_path.has_value() || args.paged_attention || args.max_concurrency > 1 ||
         (args.draft_path && caps->decode_draft == kMono) ||
         (args.ddtree_mode && caps->ddtree == kMono) ||
         (args.verify_width && caps->verify_width == kMono) ||
         (args.draft_block_size && caps->draft_block_size == kMono) ||
         (args.fa_window && caps->fa_window == kMono) ||
         (args.draft_swa_window && caps->draft_swa == kMono) ||
         (!args.loras.empty() && caps->lora == kMono))) {
        return MultiGpuTechnique::None;
    }
    if (technique == MultiGpuTechnique::ExpertParallel && !args.loras.empty()) {
        return MultiGpuTechnique::None;
    }
    return technique;
}

struct AutoPlacementRequest {
    uint64_t model_bytes = 0;
    uint64_t kv_bytes = 0;
    MultiGpuTechnique technique = MultiGpuTechnique::None;
    // The backend runs a model larger than its device (expert offload), so
    // the roomiest available device is still worth trying when none fits.
    bool can_offload = false;
    // The paged DeepSeek backend only implements expert parallelism for
    // a local HIP gfx1201 primary paired with a gfx1151 secondary.
    bool paged_expert_parallel = false;
    // A decode drafter auto may place (in process, no --draft-device): its
    // weights, and the rollback checkpoints the target allocates on its own
    // GPU once the drafter is used. 0: no such drafter, placement is unchanged.
    uint64_t draft_bytes = 0;
    uint64_t rollback_bytes = 0;
    // Optional per-GPU weight lower bounds for ExpertParallel placement (0:
    // split model_bytes across the pair).
    uint64_t target_min_bytes = 0;       // weights required on target_device
    uint64_t expert_min_bytes = 0;       // weights required on expert_device
    bool     expert_kv_overflow = false; // KV may spill from target to expert
    bool     expert_can_stream = false;  // excess experts may stream from storage
    // Resident PFlash drafter + scoring workspace auto may place off-target
    // (when --pflash is on for a resident-reserve arch and neither
    // --prefill-drafter-device nor --draft-device was pinned). 0: no unplaced
    // resident PFlash reserve.
    uint64_t pflash_drafter_bytes = 0;
};

struct AutoPlacement {
    MultiGpuTechnique technique = MultiGpuTechnique::None;
    // Single device: one index. LayerSplit: shards in runtime order.
    // ExpertParallel: {main, expert}. Empty: no placement.
    std::vector<int>    gpus;
    std::vector<double> layer_weights;  // LayerSplit: free memory per shard
    // Single device with a drafter auto places: the GPU the drafter moves to
    // when the target's cannot also hold it; -1 leaves it on the target's.
    int         draft_gpu = -1;
    // GPU the resident PFlash drafter moves to when auto places it off the
    // target GPU (single device or expert parallel); -1 leaves it on the target's.
    int         pflash_drafter_gpu = -1;
    bool        fits = false;
    std::string reason;
};

// Architectures where PFlash scores beside the resident model (no parking),
// keeping room on the PFlash drafter's GPU for both drafter weights and the
// per-context-token scoring workspace. Mirrors feature_gate's concurrency
// eligibility so placement does not reserve PFlash for launches that disable it.
inline bool pflash_uses_resident_reserve(const std::string & arch,
                                         bool fit_ctx,
                                         bool pflash_skip_park,
                                         int max_concurrency) {
    if (arch == "nemochonk") return true;
    if (max_concurrency > 1) {
        return arch == "qwen35" || arch_is_muse_glimmer_family(arch);
    }
    return arch == "qwen4exp" ||
           (arch_is_inkling2_family(arch) && (fit_ctx || pflash_skip_park));
}

// Live placement requires queried free memory. Zero is an exhausted device,
// not a missing measurement: falling back to total memory would select it.
inline uint64_t auto_device_capacity(const GpuDeviceInfo & device) {
    return device.free_bytes;
}

// Pick the best available peer GPU (discrete first, then roomiest) that is
// neither `exclude_a` nor `exclude_b` and has at least `required_bytes` free.
inline int choose_peer_gpu(const std::vector<GpuDeviceInfo> & available,
                           int exclude_a,
                           int exclude_b,
                           uint64_t required_bytes) {
    const GpuDeviceInfo * best = nullptr;
    for (const GpuDeviceInfo & device : available) {
        if (device.index == exclude_a || device.index == exclude_b) continue;
        if (device.total_bytes < required_bytes) continue;
        if (!best || (best->integrated && !device.integrated) ||
            (best->integrated == device.integrated &&
             device.total_bytes > best->total_bytes)) {
            best = &device;
        }
    }
    return best ? best->index : -1;
}

// The GPU for a drafter auto places, once the target sits alone on
// `target_index`. `need` covers the target only: beside it the drafter adds its
// weights, and the target adds its rollback checkpoints at the first
// speculative request, after the load succeeded. A GPU that holds the target
// but not all three loads both models and then fails every request (two 15 GiB
// T4s, a 12.2 GiB Qwen3.8-27B and its 1.9 GiB drafter: 1.3 GiB of checkpoints
// do not fit, while the other T4 stays empty). The drafter then goes to
// another available GPU that holds it, discrete first, then the roomiest: the
// target keeps its GPU, which is the fastest placement. -1 keeps the drafter
// on the target's GPU: it fits there, or no other GPU can take it.
inline int choose_auto_draft_gpu(const std::vector<GpuDeviceInfo> & available,
                                 int target_index,
                                 const AutoPlacementRequest & request) {
    if (request.draft_bytes == 0) return -1;
    const uint64_t beside =
        auto_device_required_bytes(request.model_bytes, request.kv_bytes) +
        request.draft_bytes + request.rollback_bytes;
    for (const GpuDeviceInfo & device : available) {
        if (device.index == target_index && device.total_bytes >= beside) {
            return -1;
        }
    }
    return choose_peer_gpu(available, target_index, -1,
                           auto_device_required_bytes(request.draft_bytes));
}

// Whether a single candidate GPU can hold the model + KV, and — when resident
// PFlash is enabled without an explicit drafter device — either also hold the
// PFlash reserve beside the model (`pflash_gpu_out = -1`) or offload the PFlash
// drafter to another available GPU (`pflash_gpu_out >= 0`).
inline bool single_device_fits_with_pflash(const std::vector<GpuDeviceInfo> & available,
                                           const GpuDeviceInfo & target,
                                           const AutoPlacementRequest & request,
                                           int & pflash_gpu_out) {
    pflash_gpu_out = -1;
    const uint64_t base_need = auto_device_required_bytes(request.model_bytes, request.kv_bytes);
    if (target.total_bytes < base_need) return false;
    if (request.pflash_drafter_bytes == 0) return true;
    const uint64_t beside = auto_device_required_bytes(
        request.model_bytes, sat_add_u64(request.kv_bytes, request.pflash_drafter_bytes));
    if (target.total_bytes >= beside) return true;
    const int peer = choose_peer_gpu(available, target.index, -1,
                                     auto_device_required_bytes(request.pflash_drafter_bytes));
    if (peer < 0) return false;
    pflash_gpu_out = peer;
    return true;
}

// `--target-device auto` over live device state. Devices another process
// computes on are skipped, and capacity is free memory.
//  1. A discrete GPU that holds the model alone: the fastest placement
//     (Qwen 27B decodes 36 tok/s on an R9700, 15 split with Strix Halo).
//     A drafter auto places moves to another GPU when this one cannot also
//     hold it and the rollback checkpoints (choose_auto_draft_gpu).
//  2. Otherwise, with two or more available GPUs and a multi-GPU technique,
//     spread the model over them when their free memory holds it together:
//     subject to the launch's feature and topology constraints.
//  3. Otherwise one available GPU that holds it, discrete first.
//  4. Otherwise the roomiest available GPU when the backend can offload;
//     no placement when it cannot, or when every GPU is busy.
inline AutoPlacement choose_auto_placement(
    const std::vector<GpuDeviceInfo> & devices,
    const AutoPlacementRequest & request)
{
    AutoPlacement placement;
    std::vector<GpuDeviceInfo> available;
    std::string busy;
    for (const GpuDeviceInfo & device : devices) {
        if (device.busy) {
            busy += (busy.empty() ? "" : ", ") + std::to_string(device.index) + " (" +
                    (device.busy_by.empty() ? "another process" : device.busy_by) + ")";
            continue;
        }
        if (auto_device_capacity(device) == 0) continue;
        GpuDeviceInfo free_view = device;
        free_view.total_bytes = auto_device_capacity(device);
        available.push_back(free_view);
    }
    const std::string busy_note = busy.empty() ? "" : "; skipped busy GPU " + busy;
    if (available.empty()) {
        placement.reason = devices.empty() ? "no GPU devices found"
                                           : "no GPU has available memory" + busy_note;
        return placement;
    }

    const uint64_t split_kv_bytes = sat_add_u64(request.kv_bytes, request.pflash_drafter_bytes);
    const uint64_t split_need = auto_device_required_bytes(request.model_bytes, split_kv_bytes);
    const GpuDeviceInfo * fastest = nullptr;  // the roomiest discrete GPU
    for (const GpuDeviceInfo & device : available) {
        if (device.integrated) continue;
        if (!fastest || device.total_bytes > fastest->total_bytes) fastest = &device;
    }
    int fastest_pflash_gpu = -1;
    if (fastest && single_device_fits_with_pflash(available, *fastest, request, fastest_pflash_gpu)) {
        placement.gpus = {fastest->index};
        placement.draft_gpu = choose_auto_draft_gpu(available, fastest->index, request);
        placement.pflash_drafter_gpu = fastest_pflash_gpu;
        placement.fits = true;
        placement.reason = "a discrete GPU holds the model alone" + busy_note;
        return placement;
    }

    if (request.technique != MultiGpuTechnique::None && available.size() >= 2) {
        uint64_t combined = 0;
        for (const GpuDeviceInfo & device : available) {
            combined = sat_add_u64(combined, device.total_bytes);
        }
        if (request.technique == MultiGpuTechnique::LayerSplit && combined >= split_need) {
            placement.technique = MultiGpuTechnique::LayerSplit;
            for (const GpuDeviceInfo & device : available) {
                placement.gpus.push_back(device.index);
                placement.layer_weights.push_back((double) device.total_bytes);
            }
        }
        // Expert parallelism evaluates every ordered (target, expert) pair
        // against per-device weight minimums and combined remaining capacity.
        bool expert_parallel_streams = false;
        if (request.technique == MultiGpuTechnique::ExpertParallel) {
            bool any_single_fits = false;
            for (const GpuDeviceInfo & device : available) {
                int dummy_pf = -1;
                if (single_device_fits_with_pflash(available, device, request, dummy_pf)) {
                    any_single_fits = true;
                    break;
                }
            }
            const uint64_t base_t_need = sat_add_u64(
                sat_add_u64(request.target_min_bytes,
                            request.expert_kv_overflow ? 0 : request.kv_bytes),
                auto_device_margin(request.target_min_bytes));
            const uint64_t base_e_need = sat_add_u64(
                request.expert_min_bytes, auto_device_margin(request.expert_min_bytes));
            const uint64_t fixed = sat_add_u64(request.target_min_bytes, request.expert_min_bytes);
            const uint64_t flex_weights =
                request.model_bytes > fixed ? request.model_bytes - fixed : 0;
            const uint64_t shared_need =
                sat_add_u64(flex_weights, request.expert_kv_overflow ? request.kv_bytes : 0);

            struct Candidate {
                int      target = -1;
                int      expert = -1;
                int      pflash_gpu = -1;
                bool     streams = false;
                bool     target_discrete = false;
                bool     expert_discrete = false;
                uint64_t headroom = 0;
                uint64_t combined = 0;
            };
            auto rank = [](const Candidate & c) {
                return std::make_tuple(
                    !c.streams,
                    c.target_discrete,
                    c.streams ? c.combined : (uint64_t) c.expert_discrete,
                    c.streams ? (uint64_t) c.expert_discrete : c.headroom,
                    c.combined,
                    -c.target,
                    -c.expert);
            };
            Candidate best;
            auto consider = [&](const GpuDeviceInfo & target, const GpuDeviceInfo & expert,
                                uint64_t t_need, uint64_t e_need, int pf_gpu) -> bool {
                if (target.total_bytes < t_need || expert.total_bytes < e_need) return false;
                const uint64_t t_spare = target.total_bytes - t_need;
                const uint64_t e_spare = expert.total_bytes - e_need;
                const uint64_t total_spare = sat_add_u64(t_spare, e_spare);
                const bool resident = total_spare >= shared_need;
                if (!resident && !request.expert_can_stream) return false;
                Candidate cand;
                cand.target = target.index;
                cand.expert = expert.index;
                cand.pflash_gpu = pf_gpu;
                cand.streams = !resident;
                cand.target_discrete = !target.integrated;
                cand.expert_discrete = !expert.integrated;
                cand.combined = sat_add_u64(target.total_bytes, expert.total_bytes);
                cand.headroom = resident
                    ? std::min(std::min(t_spare, e_spare), (total_spare - shared_need) / 2)
                    : 0;
                if (best.target < 0 || rank(cand) > rank(best)) best = cand;
                return resident;
            };
            for (const GpuDeviceInfo & target : available) {
                if (target.integrated && any_single_fits) continue;
                if (target.total_bytes < base_t_need) continue;
                for (const GpuDeviceInfo & expert : available) {
                    if (expert.index == target.index || expert.total_bytes < base_e_need) continue;
                    if (request.paged_expert_parallel &&
                        (compiled_placement_backend() != PlacementBackend::Hip ||
                         target.arch != "gfx1201" || expert.arch != "gfx1151")) {
                        continue;
                    }
                    if (request.pflash_drafter_bytes == 0) {
                        consider(target, expert, base_t_need, base_e_need, -1);
                    } else {
                        // Keep PFlash on the target GPU when it fits there beside
                        // the resident pair; only offload to the expert GPU or a
                        // 3rd peer when the target cannot hold its reserve.
                        const bool fits_on_target = consider(
                            target, expert,
                            sat_add_u64(base_t_need, request.pflash_drafter_bytes),
                            base_e_need, -1);
                        if (!fits_on_target) {
                            consider(target, expert,
                                     base_t_need,
                                     sat_add_u64(base_e_need, request.pflash_drafter_bytes),
                                     expert.index);
                            const int peer = choose_peer_gpu(
                                available, target.index, expert.index,
                                auto_device_required_bytes(request.pflash_drafter_bytes));
                            if (peer >= 0) {
                                consider(target, expert, base_t_need, base_e_need, peer);
                            }
                        }
                    }
                }
            }
            if (best.target >= 0) {
                placement.technique = MultiGpuTechnique::ExpertParallel;
                placement.gpus = {best.target, best.expert};
                placement.pflash_drafter_gpu = best.pflash_gpu;
                expert_parallel_streams = best.streams;
            }
        }
        if (!placement.gpus.empty()) {
            placement.fits = true;
            placement.reason = std::string(multi_gpu_technique_name(placement.technique)) +
                               " over the available GPUs" +
                               (expert_parallel_streams
                                    ? " (streaming overflow experts from storage)" : "") +
                               busy_note;
            return placement;
        }
    }

    AutoDeviceChoice single = choose_auto_target_device(
        available, request.model_bytes, split_kv_bytes);
    int single_pflash_gpu = -1;
    if (!single.fits && request.pflash_drafter_bytes > 0) {
        // Check if an available GPU holds model + KV alone while another holds
        // the PFlash drafter (discrete first, then first integrated that fits).
        const GpuDeviceInfo * best_single = nullptr;
        int best_pf = -1;
        for (const GpuDeviceInfo & device : available) {
            int pf = -1;
            if (!single_device_fits_with_pflash(available, device, request, pf)) continue;
            if (!best_single || (best_single->integrated && !device.integrated) ||
                (!device.integrated && device.total_bytes > best_single->total_bytes)) {
                best_single = &device;
                best_pf = pf;
            }
        }
        if (best_single) {
            single.index = best_single->index;
            single.fits = true;
            single.reason = best_single->integrated
                ? "first integrated GPU that fits the model"
                : "roomiest discrete GPU that fits the model";
            single_pflash_gpu = best_pf;
        }
    }
    if (!single.fits && !request.can_offload) {
        if (available.size() >= 2) {
            if (request.technique == MultiGpuTechnique::ExpertParallel) {
                placement.reason =
                    "no available GPU or expert-parallel pair has room for the model" + busy_note;
            } else if (request.technique == MultiGpuTechnique::LayerSplit) {
                placement.reason =
                    "no available GPU or layer-split group has room for the model" + busy_note;
            } else {
                placement.reason =
                    "no available GPU has room for the model (architecture does not support "
                    "multi-GPU auto split for these options)" + busy_note;
            }
        } else {
            placement.reason = "no available GPU has room for the model" + busy_note;
        }
        return placement;
    }
    placement.gpus = {single.index};
    if (single.fits) {
        placement.draft_gpu = choose_auto_draft_gpu(available, single.index, request);
        placement.pflash_drafter_gpu = single_pflash_gpu;
    }
    placement.fits = single.fits;
    placement.reason = (single.fits ? single.reason
                                    : "no available GPU holds the model; using the roomiest") +
                       busy_note;
    return placement;
}

// Draft placement before architecture defaults apply, with one precedence:
// an explicit --draft-device, then the architecture's own default (DeepSeek4
// reads LUCE_DS4_DRAFT_GPU/_BACKEND), then the target GPU.
//  - An explicit placement becomes concrete: auto:N names GPU N of the
//    compiled backend, so no backend mistakes it for "unspecified".
//  - An unplaced drafter keeps the auto backend, which backends read as
//    "unspecified". With an auto-placed target it takes the target's GPU
//    index, for backends that read only the index.
inline DevicePlacement resolve_draft_placement(DevicePlacement draft,
                                               bool draft_explicit,
                                               const DevicePlacement & target,
                                               bool target_auto) {
    if (draft_explicit) {
        if (draft.backend == PlacementBackend::Auto) {
            draft.backend = compiled_placement_backend();
        }
        return draft;
    }
    if (target_auto) {
        draft.backend = PlacementBackend::Auto;
        draft.gpu = target.gpu;
    }
    return draft;
}

}  // namespace luce::common

#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace luce::common {

// The gfx1151 MoE route sort serves at most 32768 prompt rows.
constexpr int kQwen4ExpMaxChunk = 32768;
// Split mode: the generic MoE id helper on the expert device serves at most 16384 rows.
constexpr int kQwen4ExpSplitMaxChunk = 16384;
// Split mode: a prompt chunk pipelines over 2 to 4 streams of about this many rows.
constexpr int kQwen4ExpPipelineStreamRows = 4096;
// Split mode: the smallest chunk that still gives the prompt pipeline two streams.
constexpr int kQwen4ExpSplitChunkFloor = 2 * kQwen4ExpPipelineStreamRows;
// Split mode: the hot experts take the target memory the context and the largest prompt chunk leave (at most
// LUCE_EXPERT_BUDGET_MB), less this margin for their lookup tables, the decode graphs they widen and pool growth.
constexpr uint64_t kQwen4ExpHotExpertMargin = 512ull << 20;
// One GPU: the prompt chunk widens up to this many rows while the prefix allowance still keeps one snapshot of the
// full context beside it (Strix Halo at 131K context: 5,376 rows, 32K prompt 1,166 -> 1,240 tok/s; a
// smaller context leaves room for more rows, 8192 gave 1,325).
constexpr int kQwen4ExpPreferredChunk = 8192;
// Concurrent serving: a prompt forward covers at most this many rows per step while other slots
// decode, so a long prompt holds the live streams for one granule at a time.
constexpr int kQwen4ExpConcurrentGranule = 2048;

// Largest 256-row tile multiple within a measured workspace budget, capped at
// max_rows. Above 512, the dense/QSA peak envelope grows with T. Small
// contexts / low-memory fallbacks also try 256, 128, ... 1. Keep 10% of
// available memory for runtime, driver and OS growth.
template<class Measure>
int qwen4exp_fit_chunk(int max_ctx, size_t available, size_t fixed, Measure measure,
                     size_t * snapshot_budget = nullptr, int floor_rows = 4096,
                     int max_rows = kQwen4ExpMaxChunk, size_t min_snapshot = 0) {
    const size_t budget = available - available / 10;
    floor_rows = std::min(floor_rows, max_rows);
    if (snapshot_budget) {
        const size_t requested = *snapshot_budget;
        *snapshot_budget = 0;
        // Prefill speed first: reserve floor_rows (4096; split mode's prompt
        // pipeline needs 8192), or the fastest smaller chunk that fits.
        // Snapshots get only the remaining safe budget.
        const int floor = qwen4exp_fit_chunk(std::min(max_ctx, floor_rows), available, fixed, measure);
        if (!floor) return 0;
        const size_t needed = fixed + measure(floor);
        const size_t spare = budget > needed ? budget - needed : 0;
        const size_t allowance = std::min(requested, spare);
        if (allowance >= min_snapshot) {
            *snapshot_budget = allowance;
            fixed += *snapshot_budget;
        }
    }
    if (max_ctx <= 0 || fixed >= budget) return 0;
    int best = 0, lo = 2, hi = std::min(max_ctx, max_rows) / 256;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (measure(mid * 256) <= budget - fixed) { best = mid * 256; lo = mid + 1; }
        else hi = mid - 1;
    }
    if (best) return best;
    int chunk = 256;
    while (chunk > max_ctx) chunk /= 2;
    for (; chunk; chunk /= 2) if (measure(chunk) <= budget - fixed) return chunk;
    return 0;
}

// The rows a prefix allowance leaves the prompt chunk: floor_rows, widened up to preferred_rows while `keep` bytes of
// snapshots still fit beside the wider chunk.
template<class Measure>
int qwen4exp_reserved_rows(int max_ctx, size_t available, size_t fixed, Measure measure, int floor_rows,
                           int preferred_rows, size_t keep) {
    if (preferred_rows <= floor_rows || keep == 0) return floor_rows;
    return std::max(floor_rows,
                    qwen4exp_fit_chunk(std::min(max_ctx, preferred_rows), available, fixed + keep, measure));
}

// Where prefix snapshots live. gfx1151's memory is the system's, so they stay on it. Beside a GPU with its own
// memory they live in system memory unless LUCE_Q4_SNAPSHOT_DEVICE=1 (`requested`) asks for the GPU: a save and
// restore cross the host link (2.3 GB/s on a PCIe 3.0 x4 R9700: ~2 s of a 3.6 s turn at 66K). The GPU then takes
// them with an automatic prompt chunk only (the allowance is sized beside it), and only when the planner's whole
// `allowance` fits in what the planned context leaves (`required` of `available`): they never cost context.
struct Qwen4ExpSnapshotPlacement {
    bool on_device;
    const char * reason;
};
inline Qwen4ExpSnapshotPlacement qwen4exp_place_snapshots(bool gfx1151, bool requested, bool explicit_chunk,
                                                          size_t required, size_t available, size_t allowance) {
    if (gfx1151) return {true, "gfx1151 memory is the system's"};
    if (!requested) return {false, "the default (LUCE_Q4_SNAPSHOT_DEVICE=1 asks for the GPU)"};
    if (explicit_chunk) return {false, "--chunk is set"};
    if (!allowance) return {false, "no snapshot to place"};
    if (required == SIZE_MAX || required > available) return {false, "the context leaves no room"};
    if (allowance > available - required) return {false, "the allowance does not fit beside the context"};
    return {true, "the allowance fits beside the context"};
}

// LUCE_Q4_SNAPSHOT_DEVICE: 1 asks for the target GPU; unset, empty and 0 are off; -1 for anything else.
inline int qwen4exp_snapshot_device_from_env(const char * v) {
    if (!v || !*v || (v[0] == '0' && !v[1])) return 0;
    return v[0] == '1' && !v[1] ? 1 : -1;
}

// --max-ctx auto: the next context to try after a plan at `ctx` lacks `missing` bytes, when one context position
// takes `position_bytes` across every slot. At least one step lower, in multiples of `step`; 0 when none is left.
inline int qwen4exp_shrink_context(int ctx, size_t missing, size_t position_bytes, int step = 4096) {
    const int64_t fewer = position_bytes ? (int64_t) std::min<size_t>((missing + position_bytes - 1) / position_bytes,
                                                                      (size_t) ctx)
                                         : ctx;
    const int64_t next = std::min<int64_t>((int64_t) ctx - step, ((int64_t) ctx - fewer) / step * step);
    return next >= step ? (int) next : 0;
}

// --max-ctx auto: the search for the largest context that fits.
struct Qwen4ExpContextFit {
    int fits = 0, misses = 0;        // the largest context that fit and the smallest that did not (0: none yet)
    size_t spare = 0, missing = 0;   // the bytes the fit left over and the miss lacked

    // The next context to plan; 0 once settled (the answer is `fits`, none when it is 0). Until a context fits, a
    // miss shrinks by its shortfall, which overshoots because the graph workspaces shrink with the context too.
    // Then interpolation between the fit and the miss, kept strictly between them, settles to a `step` multiple.
    int next(size_t position_bytes, int step = 4096) const {
        if (!fits) return qwen4exp_shrink_context(misses, missing, position_bytes, step);
        if (!misses || misses - fits <= step) return 0;
        // When the miss shortfall is unknown (e.g. pre-clamp upper bound or failed
        // probe allocation), bisect instead of extrapolating to misses - step.
        if (missing == 0) {
            const int64_t mid = (((int64_t) fits + (int64_t) misses) / 2) / step * step;
            return (int) std::clamp<int64_t>(mid, (int64_t) fits + step, (int64_t) misses - step);
        }
        const double t = (double) spare / ((double) spare + (double) missing);
        const int64_t guess = (int64_t) (fits + t * (misses - fits)) / step * step;
        return (int) std::clamp<int64_t>(guess, (int64_t) fits + step, (int64_t) misses - step);
    }
};

// What a chunk plan measured, for fitting the context to the device.
struct Qwen4ExpChunkPlan {
    size_t available = 0;       // device memory free beside the weights and the resident cache
    size_t required = 0;        // the other slots' caches, resident graphs, a floor-sized chunk and the headroom
    size_t position_bytes = 0;  // one context position across every slot's cache on the device
    size_t layer_bytes = 0;     // one full-attention layer's rows across every slot's cache
    int rows = 0;               // in: the chunk chunk_bytes is for (0: the fitted chunk)
    size_t chunk_bytes = 0;     // the resident graphs, the snapshot allowance and that chunk's workspace
};

struct Qwen4ExpWeights;
struct Qwen4ExpCache;
// Call after weights and resident_slots caches are allocated, before prefill.
// Other slots are reserved arithmetically, without risking trial allocations.
// Optional prefix allowance: remaining memory after headroom, runtime state,
// and a 4096-row chunk, 8192 in split mode (or the fastest smaller chunk if
// that cannot fit). With snapshot_keep (one full-context snapshot), the chunk
// widens toward kQwen4ExpPreferredChunk while the allowance keeps that much.
// The caller must enforce the returned allowance on later snapshot captures.
// `reserved` is device memory kept free for something else (a PFlash drafter).
int qwen4exp_select_chunk(ggml_backend_t backend, const Qwen4ExpWeights & w,
    Qwen4ExpCache & cache, int slots = 1, int resident_slots = 1, size_t * snapshot_budget = nullptr,
    Qwen4ExpChunkPlan * plan = nullptr, size_t snapshot_keep = 0, size_t reserved = 0,
    int restore_point_spacing = 0, size_t * chosen_required_out = nullptr);

}  // namespace luce::common

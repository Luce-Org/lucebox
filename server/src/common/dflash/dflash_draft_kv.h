// dflash_draft_kv.h — drafter context-KV ring cache (target-agnostic).
//
// The DFlash drafter recomputes K/V over its whole feature window (up to
// draft_ctx_max tokens) every step, which dominates draft latency once the
// window fills (~10ms at 2048 on RTX 3090 vs ~3ms on short prompts). The
// window is append-only per commit, so this module keeps per-layer K/V ring
// caches on the draft backend and only computes the newly committed rows.
//
// One fixed-topology step graph is built at init: a fold-in append stage
// (up to a_step new rows per step, padded rows land in a trash slot) followed
// by the noise-token forward flash-attending over the cache. Every input
// tensor lives in a dedicated backend buffer (never gallocr-recycled), so the
// graph replays as a CUDA graph indefinitely — no per-step rebuilds at all.
//
// RoPE uses absolute positions; scores depend only on position differences,
// so results match the legacy rebased-window math while cached entries stay
// valid as the window slides (ring slot = position % cap).

#pragma once

#include "dflash_feature_ring.h"
#include "draft/draft_graph.h"
#include "internal.h"  // DraftWeights
#include "pinned_stage.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <vector>

namespace luce::common {

struct DraftKvState {
    DraftKvState() = default;
    // Owns raw ggml contexts/buffers/graphs: copying would double-free.
    DraftKvState(const DraftKvState &) = delete;
    DraftKvState & operator=(const DraftKvState &) = delete;

    // geometry
    int cap = 0;         // ctx ring slots (== drafter feature window cap)
    int q_len = 0;       // noise block size
    int kv_total = 0;    // cache rows: cap + q_len + trash + mask alignment
    int a_step = 0;      // fold-in append capacity per step
    int trash_slot = 0;  // destination for padded append rows
    int fc_in = 0;
    bool any_full = false, any_swa = false;

    // persistent device memory: caches + every graph input.
    ggml_context *        mem_ctx = nullptr;
    ggml_backend_buffer_t mem_buf = nullptr;
    DraftKvCacheRefs      cache;
    ggml_tensor * inp_embed  = nullptr;  // [hidden, q_len] f32 (caller fills)
    ggml_tensor * pos_q      = nullptr;  // [q_len] i32
    ggml_tensor * noise_rows = nullptr;  // [q_len] i32 (static)
    ggml_tensor * mask_full  = nullptr;  // [kv_total, q_len] f16
    ggml_tensor * mask_swa   = nullptr;  // [kv_total, q_len] f16
    ggml_tensor * ap_feat    = nullptr;  // [fc_in, a_step] f32
    ggml_tensor * ap_pos     = nullptr;  // [a_step] i32
    ggml_tensor * ap_rows    = nullptr;  // [a_step] i32

    // the once-built step graph (fold-in append + noise forward)
    std::vector<uint8_t> meta_arena;
    ggml_backend_t  graph_backend = nullptr;
    ggml_context *  g_ctx  = nullptr;
    ggml_cgraph *   gf     = nullptr;
    ggml_gallocr_t  galloc = nullptr;
    ggml_tensor *   hidden_states = nullptr;
    ggml_tensor *   logits        = nullptr;  // iff lm_head passed at init

    // host bookkeeping
    const void *          built_for = nullptr;  // DraftWeights the graph was built against
    int64_t               next_pos = 0;  // first ctx position not yet appended
    std::vector<int32_t>  slot_pos;      // absolute position per ring slot, -1 empty
    std::vector<uint16_t> mask_full_row0;
    std::vector<uint16_t> mask_swa_row0;
    int64_t               mask_full_lo = -1;
    int64_t               mask_full_hi = -1;
    int                   mask_full_noise_width = -1;
    bool                  mask_full_uploaded = false;
    int64_t               mask_swa_lo = -1;
    int64_t               mask_swa_hi = -1;
    int64_t               last_mask_lo = -1;
    int64_t               last_mask_hi = -1;
    int                   last_mask_width = -1;
    bool                  mask_initialized = false;
    std::vector<uint16_t> mask_hbuf;

    uint64_t device_bytes() const {
        if (!mem_buf || ggml_backend_buffer_is_host(mem_buf)) return 0;
        return static_cast<uint64_t>(ggml_backend_buffer_get_size(mem_buf));
    }
    uint64_t host_bytes() const {
        uint64_t total =
            static_cast<uint64_t>(meta_arena.capacity()) +
            static_cast<uint64_t>((slot_pos.capacity() + i32_hbuf.capacity()) * sizeof(int32_t)) +
            static_cast<uint64_t>((mask_full_row0.capacity() +
                                   mask_swa_row0.capacity() +
                                   mask_hbuf.capacity()) * sizeof(uint16_t));
        if (mem_buf && ggml_backend_buffer_is_host(mem_buf)) {
            total += static_cast<uint64_t>(ggml_backend_buffer_get_size(mem_buf));
        }
        return total;
    }
    std::vector<int32_t>  i32_hbuf;
};

// Allocate caches + inputs and build the step graph. `cap` is the drafter
// feature-window capacity (ring size). lm_head may be null (hidden-only).
bool draft_kv_init(DraftKvState & st,
                   const DraftWeights & dw,
                   ggml_backend_t backend,
                   int cap,
                   ggml_tensor * lm_head,
                   int a_step_override = 0);

// Allocate persistent lane state without the single-lane graph. Concurrent
// decoding binds these states to DraftKvBatchGraph instead.
bool draft_kv_init_batched(DraftKvState & st,
                           const DraftWeights & dw,
                           ggml_backend_t backend,
                           int cap);

// Invalidate all cached rows (new/rewound request). Cheap; the next
// begin_step bulk-appends the live window from the feature ring.
void draft_kv_reset(DraftKvState & st);

void draft_kv_free(DraftKvState & st);

// Bring the cache up to date with `committed` (bulk-appending from the
// feature ring if more than `append_cap` rows are missing, where 0 defaults
// to st.a_step) and fill all step inputs (append rows, positions, masks).
// After this the caller uploads inp_embed and computes st.gf; the draft hidden
// is st.hidden_states.
// width: noise positions the next step drafts, at most st.q_len
// (0 = st.q_len). The full-attention mask hides the noise scratch rows past
// it, which still hold the K/V of an earlier, wider step.
// defer_sync: when true, async feature-ring copies remain in flight until the
// caller synchronizes the copy stream / backend.
// stage: optional pinned staging buffer for host-to-device uploads; staged
// slices remain valid until stage->reset().
bool draft_kv_begin_step(DraftKvState & st,
                         const DraftWeights & dw,
                         ggml_backend_t backend,
                         const DraftFeatureMirror & ring,
                         int committed,
                         int width = 0,
                         int append_cap = 0,
                         bool defer_sync = false,
                         PinnedStage * stage = nullptr,
                         int min_valid_pos = 0);

struct DraftKvBatchGraph {
    DraftKvBatchGraph() = default;
    DraftKvBatchGraph(const DraftKvBatchGraph &) = delete;
    DraftKvBatchGraph & operator=(const DraftKvBatchGraph &) = delete;

    int n_lanes = 0;
    int q_len = 0;  // noise positions per lane
    int a_step = 0; // active append rows per lane
    const void * built_for = nullptr;
    ggml_backend_t backend = nullptr;
    std::vector<DraftKvState *> lane_states;

    std::vector<uint8_t> meta_arena;
    ggml_context * g_ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_gallocr_t galloc = nullptr;
    bool owns_galloc = true;
    std::vector<ggml_tensor *> hidden_by_lane;
    std::vector<ggml_tensor *> owned_tensors;
};

// LRU cache of DraftKvBatchGraph instances sharing a single ggml_gallocr_t.
// Each entry records its gallocr-owned tensors before first allocation so
// switching active graphs resets only shared_galloc_-owned tensors and
// reserves/binds via rebind_shared_graph().
class DraftKvBatchGraphCache {
public:
    explicit DraftKvBatchGraphCache(size_t capacity = 16);
    ~DraftKvBatchGraphCache();
    DraftKvBatchGraphCache(DraftKvBatchGraphCache && other) noexcept;
    DraftKvBatchGraphCache & operator=(DraftKvBatchGraphCache && other) noexcept;
    DraftKvBatchGraphCache(const DraftKvBatchGraphCache &) = delete;
    DraftKvBatchGraphCache & operator=(const DraftKvBatchGraphCache &) = delete;

    DraftKvBatchGraph * acquire_and_compute(
        const DraftWeights & dw,
        ggml_backend_t backend,
        const std::vector<DraftKvState *> & states,
        int width = 0,
        int a_step = 0);

    void release_all();
    size_t size() const;
    size_t capacity() const;
    void set_capacity(size_t cap);

private:
    struct Entry {
        DraftKvBatchGraph batch;
    };

    size_t cap_ = 16;
    ggml_gallocr_t shared_galloc_ = nullptr;
    ggml_backend_buffer_type_t shared_buft_ = nullptr;
    const Entry * active_entry_ = nullptr;
    std::list<Entry> entries_;
};

void draft_kv_batch_free(DraftKvBatchGraph & batch);

// Whether `batch` was built for exactly these lanes, width and append rows,
// so draft_kv_batch_compute_device runs it without a rebuild.
bool draft_kv_batch_reusable(const DraftKvBatchGraph & batch,
                             const DraftWeights & dw,
                             ggml_backend_t backend,
                             const std::vector<DraftKvState *> & lane_states,
                             int width,
                             int append_cap);

// Run the packed draft backbone graph and leave per-lane hidden_states tensors
// on-device in `batch.hidden_by_lane` (no D2H copy).
bool draft_kv_batch_compute_device(
    DraftKvBatchGraph & batch,
    const DraftWeights & dw,
    ggml_backend_t backend,
    const std::vector<DraftKvState *> & lane_states,
    int width = 0,
    int append_cap = 0);

// All lane states must already have draft_kv_begin_step() inputs and
// inp_embed uploaded. The packed graph computes the shared backbone and
// returns one host-visible hidden-state block per lane.
// width: noise positions each lane drafts, at most dw.block_size
// (0 = dw.block_size). A narrower step reads the leading positions of the
// lane inputs, filled by draft_kv_begin_step for the same width. A graph is
// rebuilt when the lane set, width, or append_cap changes (see
// draft_kv_batch_reusable), so callers caching graphs should key on those.
bool draft_kv_batch_compute(
    DraftKvBatchGraph & batch,
    const DraftWeights & dw,
    ggml_backend_t backend,
    const std::vector<DraftKvState *> & lane_states,
    std::vector<std::vector<float>> & hidden_by_lane,
    int width = 0,
    int append_cap = 0);

}  // namespace luce::common

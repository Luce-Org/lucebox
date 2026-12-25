// dflash_feature_ring.h — DFlash draft feature ring buffer (target-agnostic).
//
// Hosts the ring buffer that mirrors target hidden-state captures on the
// draft GPU, plus the helpers that move data across the storage/input dtype
// boundary:
//   - target activation tensor → ring slot
//   - ring range → contiguous draft input tensor
//   - target BF16 feature cache tensor → ring (with dtype conversion,
//     possibly across devices)
//
// Lives in common/ so any DFlash target architecture (qwen35, gemma4,
// laguna, ...) can reuse it without depending on architecture-specific
// weight or cache structs.

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace luce::common {

// Drafter's trained sliding-window (feature-mirror) context. The drafter's
// feature ring must span at least this many tokens or it only sees a shallow
// suffix of the context and spec-decode accept collapses once the committed
// prefix exceeds it. Pending the converter injecting the real context_length
// into the drafter GGUF (currently a 262144 placeholder).
inline constexpr int DFLASH_DRAFTER_TRAINED_CTX = 40960;
inline constexpr int DFLASH_FEATURE_RING_DEFAULT = 4096;

// Deep drafter feature window. On an opted-in model, the target feature ring
// and feature mirror must use this same value: the mirror is synced from the
// target ring, so mismatched windows feed the drafter aliased features.
// `LUCE_FEAT_RING_CAP` is the memory valve (lower clamps both rings);
// unset/0 means the trained window.
inline int dflash_drafter_window(int max_ctx) {
    int cap = max_ctx < DFLASH_DRAFTER_TRAINED_CTX ? max_ctx : DFLASH_DRAFTER_TRAINED_CTX;
    if (const char * s = std::getenv("LUCE_FEAT_RING_CAP")) {
        const int e = std::atoi(s);
        if (e > 0 && e < cap) cap = e;
    }
    return cap;
}

// Opt the affected target/drafter pair into deep history without changing the
// established ring on other model families.
inline int dflash_feature_ring_cap(int max_ctx, bool needs_deep_history) {
    return needs_deep_history
        ? dflash_drafter_window(max_ctx)
        : (max_ctx < DFLASH_FEATURE_RING_DEFAULT
               ? max_ctx : DFLASH_FEATURE_RING_DEFAULT);
}

// Bound the feature history consumed by one draft step. The feature ring may
// be deeper than the active window: qwen35moe needs a 40K history ring to keep
// old captures coherent, but its measured throughput sweet spot is an 8K
// active window. Keep the configured compute cap on local and remote paths.
inline int dflash_draft_context_cap(int ring_cap, int draft_ctx_max) {
    return draft_ctx_max > 0 && draft_ctx_max < ring_cap
        ? draft_ctx_max : ring_cap;
}

ggml_type dflash_feature_dtype();

struct DraftFeatureMirror {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * target_feat = nullptr; // [n_target_layers*hidden_size, cap]
    void * staging = nullptr;
    size_t staging_bytes = 0;
    int device = 0;
    int target_device = 0;
    int cap = 0;
    int n_target_layers = 0;
    int hidden_size = 0;
    ggml_type storage_type = GGML_TYPE_F32;

    void add_memory_bytes(uint64_t & draft_feature_bytes,
                          uint64_t & other_device_bytes,
                          uint64_t & host_state_bytes) const {
        other_device_bytes += static_cast<uint64_t>(staging_bytes);
        if (!buf) return;
        const uint64_t mb = static_cast<uint64_t>(ggml_backend_buffer_get_size(buf));
        if (ggml_backend_buffer_is_host(buf)) {
            host_state_bytes += mb;
        } else {
            const uint64_t fb = target_feat ? static_cast<uint64_t>(ggml_nbytes(target_feat)) : 0;
            draft_feature_bytes += fb;
            other_device_bytes += mb > fb ? mb - fb : 0;
        }
    }
};

void draft_feature_mirror_free(DraftFeatureMirror & mirror);

bool draft_feature_mirror_init(DraftFeatureMirror & mirror,
                               ggml_backend_t backend,
                               int device,
                               int target_device,
                               int cap,
                               int n_target_layers,
                               int hidden_size);

// Check whether the mirror ring buffer can provide a contiguous view of
// ctx_len slots ending at committed. Returns true and writes slot0 (the
// starting slot in the ring buffer) on success.
bool draft_feature_mirror_can_view(const DraftFeatureMirror & mirror,
                                   int committed,
                                   int ctx_len,
                                   int & slot0);

// Copy and convert BF16→F32 for n_tokens starting at start_pos from a
// target-side BF16 feature ring (`src_target_feat` / `src_cap`) into the
// draft-side mirror ring buffer. When `explicit_stream != nullptr` and
// `mirror.device == mirror.target_device`, schedules same-device copies and
// BF16→F32 conversion on `explicit_stream`, omitting cross-stream sync when
// `sync == false`.
bool draft_feature_mirror_sync_range(const ggml_tensor * src_target_feat,
                                     int src_cap,
                                     DraftFeatureMirror & mirror,
                                     int start_pos,
                                     int n_tokens,
                                     void * explicit_stream = nullptr,
                                     bool sync = true);

// Convenience: sync the last `committed` tokens (or mirror.cap, whichever is smaller).
bool draft_feature_mirror_sync_tail(const ggml_tensor * src_target_feat,
                                    int src_cap,
                                    DraftFeatureMirror & mirror,
                                    int committed);

// ── Ring ↔ tensor copy helpers (target-agnostic) ────────────────────

// Copy one capture slice from a target layer's activation output into the
// DraftFeatureMirror ring buffer. src_device is the GPU device of act_out.
bool copy_capture_slice_to_draft_ring(
    DraftFeatureMirror & feature_ring,
    int capture_idx,
    const ggml_tensor * act_out,
    int src_device,
    int chunk_start,
    int start_pos,
    int n_tokens);

// Copy one host-side F32 capture slice into the DraftFeatureMirror ring buffer.
bool copy_host_capture_slice_to_draft_ring(
    DraftFeatureMirror & feature_ring,
    int capture_idx,
    int start_pos,
    int n_tokens,
    const float * host,
    size_t host_elems);

// Copy n_tokens rows from the DraftFeatureMirror ring buffer into a
// destination tensor (typically the draft graph's target_hidden_cat input).
// When `sync` is false, the copy stream is left unsynchronized so a batched
// caller can issue multiple lane copies and call sync_feature_ring_copy_stream()
// once afterwards. When `explicit_stream` is non-null, schedules directly on
// that CUDA/HIP stream (stream-ordered with the caller's backend stream).
bool copy_feature_ring_range_to_tensor(
    const DraftFeatureMirror & feature_ring,
    ggml_tensor * dst,
    int start_pos,
    int n_tokens,
    bool sync = true,
    void * explicit_stream = nullptr);

bool sync_feature_ring_copy_stream(int device);

bool copy_feature_ring_range_to_host_f32(
    const DraftFeatureMirror & feature_ring,
    int start_pos,
    int n_tokens,
    std::vector<float> & out);

bool copy_host_f32_to_feature_ring_range(
    DraftFeatureMirror & feature_ring,
    int start_pos,
    int n_tokens,
    const std::vector<float> & src);

}  // namespace luce::common

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace luce::common {

bool muse_compact_kv_and_feat_cuda(
    const std::vector<void *> & kv_ptrs,
    const std::vector<size_t> & kv_row_bytes,
    const std::vector<int> & kv_caps,
    void * feat_ptr, size_t feat_row_bytes, int feat_cap,
    int base_pos,
    const int * src_offsets,
    const int * dst_offsets,
    int n_moves,
    void * stream = nullptr);

// Promote accepted speculative tree/chain KV rows (and optional DFlash feature
// rows) from scratch slabs into committed physical rows in async GPU launches.
// Source and destination rows must be disjoint per move set (always true when
// promoting from tree scratch slabs into committed pool / ring rows).
bool muse_promote_paged_kv_and_feat_cuda(
    const std::vector<void *> & full_planes, size_t full_row_bytes,
    const int64_t * full_src_rows, const int64_t * full_dst_rows,
    const std::vector<void *> & swa_planes, size_t swa_row_bytes,
    const int64_t * swa_src_rows, const int64_t * swa_dst_rows,
    void * feat_ptr, size_t feat_row_bytes,
    const int64_t * feat_src_rows, const int64_t * feat_dst_rows,
    int n_moves,
    void * stream = nullptr);

// Free thread-local CUDA/HIP scratch buffers cached for Muse KV compaction
// and paged promotion so GPU residency release leaves no stray allocations.
void muse_compact_release_device_state();

}  // namespace luce::common

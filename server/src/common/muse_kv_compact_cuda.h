#pragma once
#include <cstddef>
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

}  // namespace luce::common

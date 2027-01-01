#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace luce::common {

class KvFlashFusedWs;

struct KvFlashPlaneDesc {
    uint8_t * base = nullptr;   // device pointer (tensor->data + plane.offset)
    size_t block_bytes = 0;     // bytes per physical block in this plane
    size_t chunk_offset = 0;    // byte offset of this plane inside a flat host chunk
};

// Coalesced GPU gather (D2H) or scatter (H2D) for `n_chunks` paged KV chunks.
// Packs/unpacks all planes and scattered physical blocks on GPU into/from a
// contiguous device staging buffer and streams batches through double-buffered
// pinned host RAM (up to 2 x ~16 MiB), turning 10,000s of small strided copies
// into a handful of large contiguous PCIe DMAs.
// `phys_blocks` has `n_chunks * blocks_per_chunk` entries; entries equal to
// UINT32_MAX (partial tail chunk) zero the destination on D2H and are skipped
// on H2D.
// If `out_unsupported` is set to true on a false return, the caller may safely
// fall back to PinnedTransfer (e.g. host/CPU tensors, multi-device planes, or
// transient staging memory exhaustion prior to launching GPU work).
bool kvflash_paged_transfer_gpu(
    KvFlashFusedWs * ws,
    const std::vector<KvFlashPlaneDesc> & planes,
    int blocks_per_chunk,
    size_t chunk_bytes,
    const uint32_t * phys_blocks,
    uint8_t * const * host_chunks,
    int n_chunks,
    bool is_d2h,
    bool * out_unsupported = nullptr,
    std::string * err = nullptr,
    bool * out_synced = nullptr,
    int target_dev = -1,
    void * fence_stream = nullptr,
    const uint8_t * host_is_pinned = nullptr);

}  // namespace luce::common

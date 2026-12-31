#include "kvflash_cuda_workspace.h"

#include <algorithm>
#include <cstring>

namespace luce::common {

namespace {

constexpr uint32_t kSkipPhysBlock = 0xFFFFFFFFu;

__device__ __forceinline__ void copy_block_bytes(
        uint8_t * __restrict__ dst, const uint8_t * __restrict__ src, size_t nbytes) {
    const uintptr_t align_bits =
        reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | nbytes;
    if ((align_bits & 15u) == 0u) {
        const size_t n16 = nbytes >> 4;
        uint4 * d16 = reinterpret_cast<uint4 *>(dst);
        const uint4 * s16 = reinterpret_cast<const uint4 *>(src);
        for (size_t i = threadIdx.x; i < n16; i += blockDim.x) d16[i] = s16[i];
    } else if ((align_bits & 3u) == 0u) {
        const size_t n4 = nbytes >> 2;
        uint32_t * d4 = reinterpret_cast<uint32_t *>(dst);
        const uint32_t * s4 = reinterpret_cast<const uint32_t *>(src);
        for (size_t i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (size_t i = threadIdx.x; i < nbytes; i += blockDim.x) dst[i] = src[i];
    }
}

__device__ __forceinline__ void zero_block_bytes(uint8_t * __restrict__ dst, size_t nbytes) {
    const uintptr_t align_bits = reinterpret_cast<uintptr_t>(dst) | nbytes;
    if ((align_bits & 15u) == 0u) {
        const size_t n16 = nbytes >> 4;
        uint4 * d16 = reinterpret_cast<uint4 *>(dst);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (size_t i = threadIdx.x; i < n16; i += blockDim.x) d16[i] = z;
    } else if ((align_bits & 3u) == 0u) {
        const size_t n4 = nbytes >> 2;
        uint32_t * d4 = reinterpret_cast<uint32_t *>(dst);
        for (size_t i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = 0u;
    } else {
        for (size_t i = threadIdx.x; i < nbytes; i += blockDim.x) dst[i] = 0u;
    }
}

__global__ void kvflash_paged_pack_kernel(
        const KvFlashPlaneDesc * __restrict__ planes,
        int bpc, size_t chunk_bytes,
        const uint32_t * __restrict__ phys_blocks,
        uint8_t * __restrict__ staging) {
    const int c = blockIdx.x;
    const int p = blockIdx.y;
    const KvFlashPlaneDesc pd = planes[p];
    const size_t bb = pd.block_bytes;
    if (bb == 0 || !pd.base) return;
    uint8_t * dst_base = staging + (size_t)c * chunk_bytes + pd.chunk_offset;
    for (int b = 0; b < bpc; ++b) {
        const uint32_t pb = phys_blocks[(size_t)c * (size_t)bpc + (size_t)b];
        uint8_t * dst = dst_base + (size_t)b * bb;
        if (pb == kSkipPhysBlock) {
            zero_block_bytes(dst, bb);
        } else {
            copy_block_bytes(dst, pd.base + (size_t)pb * bb, bb);
        }
    }
}

__global__ void kvflash_paged_unpack_kernel(
        const KvFlashPlaneDesc * __restrict__ planes,
        int bpc, size_t chunk_bytes,
        const uint32_t * __restrict__ phys_blocks,
        const uint8_t * __restrict__ staging) {
    const int c = blockIdx.x;
    const int p = blockIdx.y;
    const KvFlashPlaneDesc pd = planes[p];
    const size_t bb = pd.block_bytes;
    if (bb == 0 || !pd.base) return;
    const uint8_t * src_base = staging + (size_t)c * chunk_bytes + pd.chunk_offset;
    for (int b = 0; b < bpc; ++b) {
        const uint32_t pb = phys_blocks[(size_t)c * (size_t)bpc + (size_t)b];
        if (pb == kSkipPhysBlock) continue;
        copy_block_bytes(pd.base + (size_t)pb * bb, src_base + (size_t)b * bb, bb);
    }
}

}  // namespace

bool kvflash_paged_transfer_gpu(
        KvFlashFusedWs * ws,
        const std::vector<KvFlashPlaneDesc> & planes,
        int blocks_per_chunk,
        size_t chunk_bytes,
        const uint32_t * phys_blocks,
        uint8_t * const * host_chunks,
        int n_chunks,
        bool is_d2h,
        bool * out_unsupported,
        std::string * err,
        bool * out_synced,
        int target_dev,
        void * fence_stream,
        const uint8_t * host_is_pinned) {
    if (out_unsupported) *out_unsupported = false;
    if (out_synced) *out_synced = true;
    auto unsupported = [&]() {
        if (out_unsupported) *out_unsupported = true;
        return false;
    };
    if (n_chunks <= 0 || chunk_bytes == 0) return true;
    if (!ws || planes.empty() || blocks_per_chunk <= 0 || !phys_blocks || !host_chunks) {
        return unsupported();
    }
    if (ws->drain_failed) {
        if (out_synced) *out_synced = false;
        if (err) *err = "kvflash_paged_transfer_gpu: workspace poisoned by prior drain failure";
        return false;
    }

    // Confirm every active plane is device memory on the same CUDA/HIP device
    // unless caller already cached and verified target_dev.
    if (target_dev < 0) {
        for (const KvFlashPlaneDesc & pd : planes) {
            if (!pd.base || pd.block_bytes == 0) continue;
            cudaPointerAttributes attr{};
            if (cudaPointerGetAttributes(&attr, pd.base) != cudaSuccess) {
                (void)cudaGetLastError();
                return unsupported();
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device < 0) {
                return unsupported();
            }
            if (target_dev < 0) {
                target_dev = attr.device;
            } else if (attr.device != target_dev) {
                return unsupported();
            }
        }
    }
    if (target_dev < 0) return unsupported();
    if (ws->stream && ws->device != target_dev) {
        return unsupported();
    }

    ScopedCudaDevice dev_guard(target_dev);
    if (!dev_guard.ok) return unsupported();

    bool any_pageable = (host_is_pinned == nullptr);
    if (!any_pageable) {
        for (int c = 0; c < n_chunks; ++c) {
            if (host_is_pinned[c] == 0) {
                any_pageable = true;
                break;
            }
        }
    }

    constexpr size_t kTargetSlotBytes = 16ULL << 20;
    constexpr size_t kMaxSingleChunkBytes = 64ULL << 20;
    if (chunk_bytes > kMaxSingleChunkBytes) return unsupported();
    const int slot_chunks = std::max(1, (int)(kTargetSlotBytes / chunk_bytes));
    const int batch_chunks = std::min(n_chunks, slot_chunks);
    int n_slots = (n_chunks > batch_chunks) ? 2 : 1;
    const size_t slot_bytes = (size_t)batch_chunks * chunk_bytes;
    const size_t blks_bytes = (size_t)batch_chunks * (size_t)blocks_per_chunk * sizeof(uint32_t);
    const size_t planes_bytes = planes.size() * sizeof(KvFlashPlaneDesc);

    // Check free VRAM headroom before growing device staging so tight VRAM
    // gracefully falls back to 1 slot or PinnedTransfer instead of OOMing.
    size_t need_new_dev = 0;
    if (planes_bytes > ws->xfer_planes_b) need_new_dev += planes_bytes;
    for (int s = 0; s < n_slots; ++s) {
        if (slot_bytes > ws->xfer_dev_b[s]) need_new_dev += slot_bytes;
        if (blks_bytes > ws->xfer_blks_b[s]) need_new_dev += blks_bytes;
    }
    if (need_new_dev > 0) {
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
            constexpr size_t kVramReserve = 256ULL << 20;
            if (free_vram <= kVramReserve || need_new_dev > free_vram - kVramReserve) {
                if (n_slots == 2) {
                    n_slots = 1;
                    need_new_dev = (planes_bytes > ws->xfer_planes_b ? planes_bytes : 0) +
                                   (slot_bytes > ws->xfer_dev_b[0] ? slot_bytes : 0) +
                                   (blks_bytes > ws->xfer_blks_b[0] ? blks_bytes : 0);
                }
                if (free_vram <= kVramReserve || need_new_dev > free_vram - kVramReserve) {
                    return unsupported();
                }
            }
        } else {
            (void)cudaGetLastError();
        }
    }

    if (!ensure_ws_stream(ws, nullptr)) return unsupported();
    if (!ws->grow(ws->xfer_planes, ws->xfer_planes_b, planes_bytes, nullptr) ||
        !ws->grow_pinned(ws->xfer_hplanes, ws->xfer_hplanes_b, planes_bytes, nullptr)) {
        return unsupported();
    }
    for (int s = 0; s < n_slots; ++s) {
        if (!ws->grow(ws->xfer_dev[s], ws->xfer_dev_b[s], slot_bytes, nullptr) ||
            (any_pageable && !ws->grow_pinned(ws->xfer_pin[s], ws->xfer_pin_b[s], slot_bytes, nullptr)) ||
            !ws->grow(ws->xfer_blks[s], ws->xfer_blks_b[s], blks_bytes, nullptr) ||
            !ws->grow_pinned(ws->xfer_hblks[s], ws->xfer_hblks_b[s], blks_bytes, nullptr)) {
            return unsupported();
        }
        if (!ws->xfer_ev[s]) {
            if (!kvflash_cuda_check(cudaEventCreateWithFlags(&ws->xfer_ev[s], cudaEventDisableTiming),
                    "kvflash xfer event create", nullptr)) {
                return unsupported();
            }
        }
    }

    if (!fence_onto_ws_stream(ws, target_dev, fence_stream, err)) {
        return false;
    }

    cudaStream_t st = ws->stream;
    auto drain_fail = [&](const char * what, cudaError_t e) {
        if (e != cudaSuccess) (void)kvflash_cuda_check(e, what, err);
        const bool drained = drain_ws_stream(ws);
        if (out_synced) *out_synced = drained;
        return false;
    };

    std::memcpy(ws->xfer_hplanes, planes.data(), planes_bytes);
    cudaError_t ce = cudaMemcpyAsync(
        ws->xfer_planes, ws->xfer_hplanes, planes_bytes, cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) return drain_fail("kvflash xfer planes h2d", ce);

    int cur = 0;
    bool inflight[2] = {false, false};
    int start_c[2] = {0, 0};
    int cnt_c[2] = {0, 0};
    const unsigned int n_planes_u = (unsigned int)planes.size();

    auto wait_and_drain_slot = [&](int s, const char * what) -> bool {
        if (!inflight[s]) return true;
        const cudaError_t e = cudaEventSynchronize(ws->xfer_ev[s]);
        if (e != cudaSuccess) return drain_fail(what, e);
        if (is_d2h) {
            for (int i = 0; i < cnt_c[s]; ++i) {
                if (!host_is_pinned || host_is_pinned[start_c[s] + i] == 0) {
                    std::memcpy(
                        host_chunks[start_c[s] + i],
                        ws->xfer_pin[s] + (size_t)i * chunk_bytes,
                        chunk_bytes);
                }
            }
        }
        inflight[s] = false;
        return true;
    };

    for (int c0 = 0; c0 < n_chunks; c0 += batch_chunks) {
        const int bn = std::min(batch_chunks, n_chunks - c0);
        if (!wait_and_drain_slot(cur, "kvflash xfer event sync")) return false;

        const size_t cur_blks_bytes = (size_t)bn * (size_t)blocks_per_chunk * sizeof(uint32_t);
        std::memcpy(
            ws->xfer_hblks[cur],
            phys_blocks + (size_t)c0 * (size_t)blocks_per_chunk,
            cur_blks_bytes);
        ce = cudaMemcpyAsync(
            ws->xfer_blks[cur], ws->xfer_hblks[cur], cur_blks_bytes, cudaMemcpyHostToDevice, st);
        if (ce != cudaSuccess) return drain_fail("kvflash xfer blks h2d", ce);

        const auto pinned_run = [&](int i) {
            const uintptr_t start = reinterpret_cast<uintptr_t>(host_chunks[c0 + i]);
            int run = 1;
            while (i + run < bn && host_is_pinned[c0 + i + run] &&
                   reinterpret_cast<uintptr_t>(host_chunks[c0 + i + run]) == start + (size_t)run * chunk_bytes) {
                ++run;
            }
            return run;
        };
        if (is_d2h) {
            kvflash_paged_pack_kernel<<<dim3((unsigned int)bn, n_planes_u), 256, 0, st>>>(
                ws->xfer_planes, blocks_per_chunk, chunk_bytes,
                ws->xfer_blks[cur], ws->xfer_dev[cur]);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) return drain_fail("kvflash pack launch", ce);
            for (int i = 0; i < bn;) {
                const bool pinned = host_is_pinned && host_is_pinned[c0 + i] != 0;
                int run = 1;
                if (pinned) {
                    run = pinned_run(i);
                    ce = cudaMemcpyAsync(
                        host_chunks[c0 + i], ws->xfer_dev[cur] + (size_t)i * chunk_bytes,
                        (size_t)run * chunk_bytes, cudaMemcpyDeviceToHost, st);
                } else {
                    while (i + run < bn && (!host_is_pinned || host_is_pinned[c0 + i + run] == 0)) {
                        ++run;
                    }
                    ce = cudaMemcpyAsync(
                        ws->xfer_pin[cur] + (size_t)i * chunk_bytes,
                        ws->xfer_dev[cur] + (size_t)i * chunk_bytes,
                        (size_t)run * chunk_bytes, cudaMemcpyDeviceToHost, st);
                }
                if (ce != cudaSuccess) return drain_fail("kvflash xfer d2h", ce);
                i += run;
            }
        } else {
            for (int i = 0; i < bn;) {
                const bool pinned = host_is_pinned && host_is_pinned[c0 + i] != 0;
                int run = 1;
                if (pinned) {
                    run = pinned_run(i);
                    ce = cudaMemcpyAsync(
                        ws->xfer_dev[cur] + (size_t)i * chunk_bytes, host_chunks[c0 + i],
                        (size_t)run * chunk_bytes, cudaMemcpyHostToDevice, st);
                } else {
                    run = 0;
                    while (i + run < bn && (!host_is_pinned || host_is_pinned[c0 + i + run] == 0)) {
                        std::memcpy(
                            ws->xfer_pin[cur] + (size_t)(i + run) * chunk_bytes,
                            host_chunks[c0 + i + run],
                            chunk_bytes);
                        ++run;
                    }
                    ce = cudaMemcpyAsync(
                        ws->xfer_dev[cur] + (size_t)i * chunk_bytes,
                        ws->xfer_pin[cur] + (size_t)i * chunk_bytes,
                        (size_t)run * chunk_bytes, cudaMemcpyHostToDevice, st);
                }
                if (ce != cudaSuccess) return drain_fail("kvflash xfer h2d", ce);
                i += run;
            }
            kvflash_paged_unpack_kernel<<<dim3((unsigned int)bn, n_planes_u), 256, 0, st>>>(
                ws->xfer_planes, blocks_per_chunk, chunk_bytes,
                ws->xfer_blks[cur], ws->xfer_dev[cur]);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) return drain_fail("kvflash unpack launch", ce);
        }

        ce = cudaEventRecord(ws->xfer_ev[cur], st);
        if (ce != cudaSuccess) return drain_fail("kvflash xfer event record", ce);
        inflight[cur] = true;
        start_c[cur] = c0;
        cnt_c[cur] = bn;
        if (n_slots == 2) cur ^= 1;
    }

    // Drain any remaining in-flight slots in FIFO order (older first).
    const int order[2] = {n_slots == 2 ? cur : 0, n_slots == 2 ? (cur ^ 1) : 1};
    for (int k = 0; k < n_slots; ++k) {
        if (!wait_and_drain_slot(order[k], "kvflash xfer final sync")) return false;
    }
    return true;
}

}  // namespace luce::common

#pragma once

#include "kvflash_fused_mass_cuda.h"
#include "kvflash_paged_transfer_cuda.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <limits>

#if defined(__HIP_PLATFORM_AMD__) && !defined(cudaStreamWaitEvent)
#define cudaStreamWaitEvent hipStreamWaitEvent
#endif

namespace luce::common {

inline bool kvflash_cuda_check(cudaError_t e, const char * what, std::string * err) {
    if (e == cudaSuccess) return true;
    if (err) *err = std::string(what) + ": " + cudaGetErrorString(e);
    (void)cudaGetLastError();   // clear the sticky error: the caller falls back to ggml-cuda, whose next launch check would abort on it
    return false;
}

struct ScopedCudaDevice {
    int prev = -1;
    bool switched = false;
    bool ok = true;
    explicit ScopedCudaDevice(int target) {
        if (cudaGetDevice(&prev) != cudaSuccess) {
            (void)cudaGetLastError();
            ok = false;
            return;
        }
        if (prev != target) {
            if (cudaSetDevice(target) != cudaSuccess) {
                (void)cudaGetLastError();
                ok = false;
                return;
            }
            switched = true;
        }
    }
    ~ScopedCudaDevice() {
        if (switched && prev >= 0) {
            (void)cudaSetDevice(prev);
        }
    }
};

class KvFlashFusedWs {
public:
    ~KvFlashFusedWs() {
        for (void * p : {(void *)q8, (void *)qd, (void *)qsum,
                         (void *)chunk_k2, (void *)chunk_blks,
                         (void *)q_phys, (void *)q_dst, (void *)flat_q8,
                         (void *)part, (void *)mz, (void *)out,
                         (void *)xfer_planes,
                         (void *)xfer_dev[0], (void *)xfer_dev[1],
                         (void *)xfer_blks[0], (void *)xfer_blks[1]}) if (p) cudaFree(p);
        for (void * p : {(void *)xfer_pin[0], (void *)xfer_pin[1],
                         (void *)xfer_hblks[0], (void *)xfer_hblks[1],
                         (void *)xfer_hplanes}) if (p) cudaFreeHost(p);
        for (int i = 0; i < 2; ++i) {
            if (xfer_ev[i]) cudaEventDestroy(xfer_ev[i]);
        }
        if (fence_ev) {
            const int ev_dev = fence_ev_dev >= 0 ? fence_ev_dev : device;
            if (ev_dev >= 0) {
                ScopedCudaDevice dev_guard(ev_dev);
                (void)cudaEventDestroy(fence_ev);
            } else {
                (void)cudaEventDestroy(fence_ev);
            }
        }
        if (stream) cudaStreamDestroy(stream);
    }
    cudaStream_t stream = nullptr;
    int device = -1;
    bool drain_failed = false;
    // Workspace-owned host staging for every async H2D/D2H transfer so a failed
    // drain never leaves DMA pointing at destroyed caller/local vectors.
    std::vector<uint8_t> host_in;
    std::vector<int32_t> host_q_phys;
    std::vector<int32_t> host_q_dst;
    std::vector<int8_t>  host_q8;
    std::vector<float>   host_qd;
    std::vector<float>   host_qsum;
    std::vector<int32_t> host_chunk_k2;
    std::vector<int32_t> host_chunk_blks;
    std::vector<int32_t> host_batch_k2;
    std::vector<float>   host_out;
    int8_t * q8 = nullptr; float * qd = nullptr; float * qsum = nullptr;
    int32_t * chunk_k2 = nullptr; int32_t * chunk_blks = nullptr;
    int32_t * q_phys = nullptr; int32_t * q_dst = nullptr;
    uint8_t * flat_q8 = nullptr;
    float * part = nullptr; float * mz = nullptr; float * out = nullptr;
    size_t q8_b = 0, qd_b = 0, qsum_b = 0;
    size_t chunk_k2_b = 0, chunk_blks_b = 0, q_phys_b = 0, q_dst_b = 0, flat_q8_b = 0;
    size_t part_b = 0, mz_b = 0, out_b = 0;
    // Coalesced paged KV pack/unpack + double-buffered pinned DMA staging.
    KvFlashPlaneDesc * xfer_planes = nullptr;
    KvFlashPlaneDesc * xfer_hplanes = nullptr;
    size_t xfer_planes_b = 0;
    size_t xfer_hplanes_b = 0;
    uint8_t * xfer_dev[2] = {nullptr, nullptr};
    uint8_t * xfer_pin[2] = {nullptr, nullptr};
    size_t xfer_dev_b[2] = {0, 0};
    size_t xfer_pin_b[2] = {0, 0};
    uint32_t * xfer_blks[2] = {nullptr, nullptr};
    uint32_t * xfer_hblks[2] = {nullptr, nullptr};
    size_t xfer_blks_b[2] = {0, 0};
    size_t xfer_hblks_b[2] = {0, 0};
    cudaEvent_t xfer_ev[2] = {nullptr, nullptr};
    cudaEvent_t fence_ev = nullptr;
    int fence_ev_dev = -1;
    template <class T> bool grow(T *& p, size_t & have, size_t need, std::string * err) {
        if (need <= have) return true;
        if (p) cudaFree(p);
        p = nullptr;
        const size_t dbl = (have <= std::numeric_limits<size_t>::max() / 2)
            ? (have * 2) : need;
        const size_t alloc_bytes = std::max(need, dbl);
        have = 0;
        cudaError_t e = cudaMalloc((void **)&p, alloc_bytes);
        if (e != cudaSuccess && alloc_bytes > need) {
            (void)cudaGetLastError();
            p = nullptr;
            e = cudaMalloc((void **)&p, need);
            if (e == cudaSuccess) {
                have = need;
                return true;
            }
        }
        if (!kvflash_cuda_check(e, "cudaMalloc", err)) return false;
        have = alloc_bytes;
        return true;
    }
    template <class T> bool grow_pinned(T *& p, size_t & have, size_t need, std::string * err) {
        if (need <= have) return true;
        if (p) cudaFreeHost(p);
        p = nullptr;
        const size_t dbl = (have <= std::numeric_limits<size_t>::max() / 2)
            ? (have * 2) : need;
        const size_t alloc_bytes = std::max(need, dbl);
        have = 0;
        cudaError_t e = cudaMallocHost((void **)&p, alloc_bytes);
        if (e != cudaSuccess && alloc_bytes > need) {
            (void)cudaGetLastError();
            p = nullptr;
            e = cudaMallocHost((void **)&p, need);
            if (e == cudaSuccess) {
                have = need;
                return true;
            }
        }
        if (!kvflash_cuda_check(e, "cudaMallocHost", err)) return false;
        have = alloc_bytes;
        return true;
    }
};

inline bool ensure_ws_stream(KvFlashFusedWs * ws, std::string * err) {
    if (ws->stream) return true;
    int dev = -1;
    if (!kvflash_cuda_check(cudaGetDevice(&dev), "cudaGetDevice", err)) return false;
    if (!kvflash_cuda_check(cudaStreamCreate(&ws->stream), "cudaStreamCreate", err)) return false;
    ws->device = dev;
    return true;
}

inline bool fence_onto_ws_stream(
        KvFlashFusedWs * ws, int target_dev, void * fence_stream, std::string * err) {
    if (!fence_stream) return true;
    ScopedCudaDevice dev_guard(target_dev);
    if (!dev_guard.ok) {
        if (err) *err = "fence_onto_ws_stream: cudaSetDevice failed";
        return false;
    }
    if (ws->fence_ev && ws->fence_ev_dev != target_dev) {
        if (ws->fence_ev_dev >= 0) {
            ScopedCudaDevice old_guard(ws->fence_ev_dev);
            (void)cudaEventDestroy(ws->fence_ev);
        } else {
            (void)cudaEventDestroy(ws->fence_ev);
        }
        ws->fence_ev = nullptr;
        ws->fence_ev_dev = -1;
    }
    if (!ws->fence_ev) {
        if (!kvflash_cuda_check(cudaEventCreateWithFlags(&ws->fence_ev, cudaEventDisableTiming),
                "kvflash fence event create", err)) {
            return false;
        }
        ws->fence_ev_dev = target_dev;
    }
    if (!kvflash_cuda_check(cudaEventRecord(ws->fence_ev, static_cast<cudaStream_t>(fence_stream)),
            "kvflash fence event record", err)) {
        return false;
    }
    if (!kvflash_cuda_check(cudaStreamWaitEvent(ws->stream, ws->fence_ev, 0),
            "kvflash fence stream wait", err)) {
        return false;
    }
    return true;
}

// Confirm ws->stream is idle on its owning device. Uses cudaStreamSynchronize
// directly first (which binds to the stream's owning device regardless of the
// caller's current device), and only falls back to cudaDeviceSynchronize after
// switching to ws->device (restoring the caller's device afterwards).
inline bool drain_ws_stream(KvFlashFusedWs * ws) {
    if (!ws || !ws->stream) return true;
    if (cudaStreamSynchronize(ws->stream) == cudaSuccess) {
        ws->drain_failed = false;
        return true;
    }
    (void)cudaGetLastError();
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    bool dev_ok = false;
    if (ws->device >= 0 && cudaSetDevice(ws->device) == cudaSuccess) {
        dev_ok = (cudaDeviceSynchronize() == cudaSuccess);
        if (have_prev && prev_dev != ws->device) (void)cudaSetDevice(prev_dev);
    }
    if (dev_ok) {
        ws->drain_failed = false;
        return true;
    }
    ws->drain_failed = true;
    (void)cudaGetLastError();
    return false;
}

inline bool sync_ws_stream(KvFlashFusedWs * ws, const char * what, std::string * err) {
    const cudaError_t se = cudaStreamSynchronize(ws->stream);
    if (se == cudaSuccess) return true;
    (void)kvflash_cuda_check(se, what, err);
    (void)drain_ws_stream(ws);
    return false;
}

}  // namespace luce::common

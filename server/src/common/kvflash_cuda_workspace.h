#pragma once

#include "kvflash_fused_mass_cuda.h"
#include "kvflash_paged_transfer_cuda.h"

#include <cuda_runtime.h>

namespace luce::common {

inline bool kvflash_cuda_check(cudaError_t e, const char * what, std::string * err) {
    if (e == cudaSuccess) return true;
    if (err) *err = std::string(what) + ": " + cudaGetErrorString(e);
    (void)cudaGetLastError();   // clear the sticky error: the caller falls back to ggml-cuda, whose next launch check would abort on it
    return false;
}

class KvFlashFusedWs {
public:
    ~KvFlashFusedWs() {
        for (void * p : {(void *)q8, (void *)qd, (void *)qsum, (void *)src,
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
        if (stream) cudaStreamDestroy(stream);
    }
    cudaStream_t stream = nullptr;
    int device = -1;
    bool drain_failed = false;
    // Workspace-owned host staging for every async H2D/D2H transfer so a failed
    // drain never leaves DMA pointing at destroyed caller/local vectors.
    std::vector<uint8_t> host_in;
    std::vector<int>     host_src;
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
    int * src = nullptr;
    int32_t * chunk_k2 = nullptr; int32_t * chunk_blks = nullptr;
    int32_t * q_phys = nullptr; int32_t * q_dst = nullptr;
    uint8_t * flat_q8 = nullptr;
    float * part = nullptr; float * mz = nullptr; float * out = nullptr;
    size_t q8_b = 0, qd_b = 0, qsum_b = 0, src_b = 0;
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
    template <class T> bool grow(T *& p, size_t & have, size_t need, std::string * err) {
        if (need <= have) return true;
        if (p) cudaFree(p);
        p = nullptr; have = 0;
        if (!kvflash_cuda_check(cudaMalloc((void **)&p, need), "cudaMalloc", err)) return false;
        have = need;
        return true;
    }
    template <class T> bool grow_pinned(T *& p, size_t & have, size_t need, std::string * err) {
        if (need <= have) return true;
        if (p) cudaFreeHost(p);
        p = nullptr; have = 0;
        if (!kvflash_cuda_check(cudaMallocHost((void **)&p, need), "cudaMallocHost", err)) return false;
        have = need;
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

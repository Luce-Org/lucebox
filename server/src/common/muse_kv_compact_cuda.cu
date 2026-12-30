#include "muse_kv_compact_cuda.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace luce::common {
namespace {

struct CompactMoves {
    int src[32], dst[32];
    int base_pos, n_moves;
};

__global__ void muse_compact_kv_batch_kernel(
        void * const * __restrict__ ptrs, const size_t * __restrict__ row_bytes,
        const int * __restrict__ caps, const CompactMoves m) {
    char * base = static_cast<char *>(ptrs[blockIdx.x]);
    const size_t rb = row_bytes[blockIdx.x], rb_u32 = rb >> 2;
    const int cap = caps[blockIdx.x];
    for (size_t w = threadIdx.x; w < rb_u32; w += blockDim.x) {
        for (int j = 0; j < m.n_moves; ++j) {
            const int sr = cap > 0 ? (m.base_pos + m.src[j]) % cap : (m.base_pos + m.src[j]);
            const int dr = cap > 0 ? (m.base_pos + m.dst[j]) % cap : (m.base_pos + m.dst[j]);
            reinterpret_cast<uint32_t *>(base + (size_t)dr * rb)[w] =
                reinterpret_cast<const uint32_t *>(base + (size_t)sr * rb)[w];
        }
    }
}

__global__ void muse_compact_feat_kernel(
        char * __restrict__ base, const size_t rb, const int cap, const CompactMoves m) {
    const size_t rb_u16 = rb >> 4;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t w = (size_t)blockIdx.x * blockDim.x + threadIdx.x; w < rb_u16; w += stride) {
        for (int j = 0; j < m.n_moves; ++j) {
            const int sr = cap > 0 ? (m.base_pos + m.src[j]) % cap : (m.base_pos + m.src[j]);
            const int dr = cap > 0 ? (m.base_pos + m.dst[j]) % cap : (m.base_pos + m.dst[j]);
            reinterpret_cast<uint4 *>(base + (size_t)dr * rb)[w] =
                reinterpret_cast<const uint4 *>(base + (size_t)sr * rb)[w];
        }
    }
}

__global__ void muse_promote_planes_kernel(
        void * const * __restrict__ planes, const size_t rb,
        const int64_t * __restrict__ src_rows, const int64_t * __restrict__ dst_rows) {
    const int64_t sr = src_rows[blockIdx.y], dr = dst_rows[blockIdx.y];
    if (sr < 0 || dr < 0 || sr == dr) return;
    char * base = static_cast<char *>(planes[blockIdx.x]);
    const size_t rb_u32 = rb >> 2;
    const uint32_t * sp = reinterpret_cast<const uint32_t *>(base + (size_t)sr * rb);
    uint32_t * dp = reinterpret_cast<uint32_t *>(base + (size_t)dr * rb);
    for (size_t w = threadIdx.x; w < rb_u32; w += blockDim.x) dp[w] = sp[w];
}

__global__ void muse_promote_feat_rows_kernel(
        char * __restrict__ base, const size_t rb,
        const int64_t * __restrict__ src_rows, const int64_t * __restrict__ dst_rows) {
    const int64_t sr = src_rows[blockIdx.y], dr = dst_rows[blockIdx.y];
    if (sr < 0 || dr < 0 || sr == dr) return;
    const size_t rb_u16 = rb >> 4, stride = (size_t)gridDim.x * blockDim.x;
    const uint4 * sp = reinterpret_cast<const uint4 *>(base + (size_t)sr * rb);
    uint4 * dp = reinterpret_cast<uint4 *>(base + (size_t)dr * rb);
    for (size_t w = (size_t)blockIdx.x * blockDim.x + threadIdx.x; w < rb_u16; w += stride) dp[w] = sp[w];
}

template <typename T>
struct CachedDevVec {
    std::vector<T> host;
    T * dev = nullptr;
    size_t cap = 0;
    void free_dev() { if (dev) (void)cudaFree(dev); dev = nullptr; cap = 0; host.clear(); }
    bool sync(const std::vector<T> & v, cudaStream_t s) {
        if (host == v && dev) return true;
        if (cap < v.size()) {
            if (dev) (void)cudaFree(dev);
            dev = nullptr;
            cap = 0;
            host.clear();
            if (cudaMalloc(&dev, v.size() * sizeof(T)) != cudaSuccess) return false;
            cap = v.size();
        }
        if (cudaMemcpyAsync(dev, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
        host = v;
        return true;
    }
};

struct MuseCompactState {
    int device = -1;
    CachedDevVec<void *> c_ptrs, p_full, p_swa;
    CachedDevVec<size_t> c_rb;
    CachedDevVec<int>    c_caps;
    int64_t * d_rows = nullptr;
    int64_t * h_rows = nullptr;
    size_t rows_cap = 0;

    void reset() {
        if (device < 0) return;
        int prev = -1; (void)cudaGetDevice(&prev);
        if (prev != device) (void)cudaSetDevice(device);
        c_ptrs.free_dev(); p_full.free_dev(); p_swa.free_dev();
        c_rb.free_dev(); c_caps.free_dev();
        if (d_rows) (void)cudaFree(d_rows);
        if (h_rows) (void)cudaFreeHost(h_rows);
        d_rows = h_rows = nullptr; rows_cap = 0;
        if (prev >= 0 && prev != device) (void)cudaSetDevice(prev);
        device = -1;
    }
    ~MuseCompactState() { reset(); }
};

thread_local MuseCompactState g_state;

int enter_ptr_device(const void * ptr, int & prev_dev) {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess || attr.device < 0) return -1;
    prev_dev = -1;
    (void)cudaGetDevice(&prev_dev);
    if (prev_dev != attr.device && cudaSetDevice(attr.device) != cudaSuccess) return -1;
    if (g_state.device != attr.device) { g_state.reset(); g_state.device = attr.device; }
    return attr.device;
}

}  // namespace

bool muse_compact_kv_and_feat_cuda(
        const std::vector<void *> & kv_ptrs, const std::vector<size_t> & kv_row_bytes,
        const std::vector<int> & kv_caps, void * feat_ptr, size_t feat_row_bytes, int feat_cap,
        int base_pos, const int * src_off, const int * dst_off, int n_moves, void * stream) {
    if (n_moves <= 0 || n_moves > 32) return n_moves <= 0;
    const size_t n_kv = kv_ptrs.size();
    if (n_kv != kv_row_bytes.size() || n_kv != kv_caps.size()) return false;
    const void * probe = n_kv > 0 ? kv_ptrs[0] : feat_ptr;
    if (!probe) return true;
    int prev = -1;
    if (enter_ptr_device(probe, prev) < 0) return false;
    auto restore = [&]() { if (prev >= 0 && prev != g_state.device) (void)cudaSetDevice(prev); };

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    CompactMoves m{}; m.base_pos = base_pos; m.n_moves = n_moves;
    for (int j = 0; j < n_moves; ++j) { m.src[j] = src_off[j]; m.dst[j] = dst_off[j]; }

    if (n_kv > 0) {
        if (!g_state.c_ptrs.sync(kv_ptrs, s) || !g_state.c_rb.sync(kv_row_bytes, s) || !g_state.c_caps.sync(kv_caps, s)) {
            restore(); return false;
        }
        muse_compact_kv_batch_kernel<<<(unsigned)n_kv, 64, 0, s>>>(
            g_state.c_ptrs.dev, g_state.c_rb.dev, g_state.c_caps.dev, m);
    }
    if (feat_ptr && feat_row_bytes > 0 && (feat_row_bytes & 15) == 0) {
        muse_compact_feat_kernel<<<32, 256, 0, s>>>(static_cast<char *>(feat_ptr), feat_row_bytes, feat_cap, m);
    }
    const bool ok = (cudaGetLastError() == cudaSuccess);
    restore();
    return ok;
}

bool muse_promote_paged_kv_and_feat_cuda(
        const std::vector<void *> & full_planes, size_t full_row_bytes,
        const int64_t * full_src_rows, const int64_t * full_dst_rows,
        const std::vector<void *> & swa_planes, size_t swa_row_bytes,
        const int64_t * swa_src_rows, const int64_t * swa_dst_rows,
        void * feat_ptr, size_t feat_row_bytes,
        const int64_t * feat_src_rows, const int64_t * feat_dst_rows,
        int n_moves, void * stream) {
    if (n_moves <= 0) return true;
    const bool do_full = !full_planes.empty() && full_row_bytes > 0 && (full_row_bytes & 3) == 0 && full_src_rows && full_dst_rows;
    const bool do_swa  = !swa_planes.empty()  && swa_row_bytes > 0  && (swa_row_bytes & 3) == 0  && swa_src_rows  && swa_dst_rows;
    const bool do_feat = feat_ptr             && feat_row_bytes > 0 && (feat_row_bytes & 15) == 0 && feat_src_rows && feat_dst_rows;
    const void * probe = do_full ? full_planes[0] : (do_swa ? swa_planes[0] : (do_feat ? feat_ptr : nullptr));
    if (!probe) return true;
    int prev = -1;
    if (enter_ptr_device(probe, prev) < 0) return false;
    auto restore = [&]() { if (prev >= 0 && prev != g_state.device) (void)cudaSetDevice(prev); };

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t stride = (size_t)n_moves;
    if (g_state.rows_cap < stride) {
        const size_t cap = std::max<size_t>(stride, 256);
        if (g_state.d_rows) (void)cudaFree(g_state.d_rows);
        if (g_state.h_rows) (void)cudaFreeHost(g_state.h_rows);
        g_state.d_rows = g_state.h_rows = nullptr;
        if (cudaMalloc(&g_state.d_rows, cap * 6 * sizeof(int64_t)) != cudaSuccess ||
            cudaMallocHost(&g_state.h_rows, cap * 6 * sizeof(int64_t)) != cudaSuccess) {
            g_state.reset(); restore(); return false;
        }
        g_state.rows_cap = cap;
    }
    int64_t * h = g_state.h_rows, * d = g_state.d_rows;
    if (do_full) { std::memcpy(h + 0 * stride, full_src_rows, stride * sizeof(int64_t)); std::memcpy(h + 1 * stride, full_dst_rows, stride * sizeof(int64_t)); }
    if (do_swa)  { std::memcpy(h + 2 * stride, swa_src_rows,  stride * sizeof(int64_t)); std::memcpy(h + 3 * stride, swa_dst_rows,  stride * sizeof(int64_t)); }
    if (do_feat) { std::memcpy(h + 4 * stride, feat_src_rows, stride * sizeof(int64_t)); std::memcpy(h + 5 * stride, feat_dst_rows, stride * sizeof(int64_t)); }
    if (cudaMemcpyAsync(d, h, stride * 6 * sizeof(int64_t), cudaMemcpyHostToDevice, s) != cudaSuccess) { restore(); return false; }

    if (do_full) {
        if (!g_state.p_full.sync(full_planes, s)) { restore(); return false; }
        muse_promote_planes_kernel<<<dim3((unsigned)full_planes.size(), (unsigned)n_moves), 64, 0, s>>>(
            g_state.p_full.dev, full_row_bytes, d + 0 * stride, d + 1 * stride);
    }
    if (do_swa) {
        if (!g_state.p_swa.sync(swa_planes, s)) { restore(); return false; }
        muse_promote_planes_kernel<<<dim3((unsigned)swa_planes.size(), (unsigned)n_moves), 64, 0, s>>>(
            g_state.p_swa.dev, swa_row_bytes, d + 2 * stride, d + 3 * stride);
    }
    if (do_feat) {
        muse_promote_feat_rows_kernel<<<dim3(32, (unsigned)n_moves), 256, 0, s>>>(
            static_cast<char *>(feat_ptr), feat_row_bytes, d + 4 * stride, d + 5 * stride);
    }
    const bool ok = (cudaGetLastError() == cudaSuccess);
    restore();
    return ok;
}

void muse_compact_release_device_state() {
    g_state.reset();
}

}  // namespace luce::common

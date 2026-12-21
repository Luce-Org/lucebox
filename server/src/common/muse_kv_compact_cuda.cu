#include "muse_kv_compact_cuda.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace luce::common {
namespace {

struct CompactMoves {
    int src[32];
    int dst[32];
    int base_pos;
    int n_moves;
};

__global__ void muse_compact_kv_batch_kernel(
        void * const * __restrict__ ptrs,
        const size_t * __restrict__ row_bytes,
        const int * __restrict__ caps,
        const CompactMoves moves) {
    const int idx = (int) blockIdx.x;
    char * base = static_cast<char *>(ptrs[idx]);
    const size_t rb = row_bytes[idx];
    const int cap = caps[idx];
    const size_t rb_u32 = rb >> 2;
    for (size_t w = threadIdx.x; w < rb_u32; w += blockDim.x) {
        for (int j = 0; j < moves.n_moves; ++j) {
            const int sr = (cap > 0) ? ((moves.base_pos + moves.src[j]) % cap) : (moves.base_pos + moves.src[j]);
            const int dr = (cap > 0) ? ((moves.base_pos + moves.dst[j]) % cap) : (moves.base_pos + moves.dst[j]);
            const uint32_t * sp = reinterpret_cast<const uint32_t *>(base + (size_t)sr * rb);
            uint32_t * dp = reinterpret_cast<uint32_t *>(base + (size_t)dr * rb);
            dp[w] = sp[w];
        }
    }
}

__global__ void muse_compact_feat_kernel(
        char * __restrict__ feat_base,
        const size_t rb,
        const int cap,
        const CompactMoves moves) {
    const size_t rb_u16 = rb >> 4;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t w = tid; w < rb_u16; w += stride) {
        for (int j = 0; j < moves.n_moves; ++j) {
            const int sr = (cap > 0) ? ((moves.base_pos + moves.src[j]) % cap) : (moves.base_pos + moves.src[j]);
            const int dr = (cap > 0) ? ((moves.base_pos + moves.dst[j]) % cap) : (moves.base_pos + moves.dst[j]);
            const uint4 * sp = reinterpret_cast<const uint4 *>(feat_base + (size_t)sr * rb);
            uint4 * dp = reinterpret_cast<uint4 *>(feat_base + (size_t)dr * rb);
            dp[w] = sp[w];
        }
    }
}

struct CompactDesc {
    int device = -1;
    std::vector<void *> ptrs;
    std::vector<size_t> row_bytes;
    std::vector<int> caps;
    void ** d_ptrs = nullptr;
    size_t * d_rb = nullptr;
    int * d_caps = nullptr;
    size_t cap_n = 0;

    void reset() {
        if (device < 0) return;
        int prev = -1;
        (void)cudaGetDevice(&prev);
        if (prev != device) (void)cudaSetDevice(device);
        if (d_ptrs) (void)cudaFree(d_ptrs);
        if (d_rb) (void)cudaFree(d_rb);
        if (d_caps) (void)cudaFree(d_caps);
        d_ptrs = nullptr; d_rb = nullptr; d_caps = nullptr;
        cap_n = 0;
        ptrs.clear(); row_bytes.clear(); caps.clear();
        if (prev >= 0 && prev != device) (void)cudaSetDevice(prev);
        device = -1;
    }

    ~CompactDesc() { reset(); }
};

thread_local CompactDesc g_desc;

}  // namespace

bool muse_compact_kv_and_feat_cuda(
        const std::vector<void *> & kv_ptrs,
        const std::vector<size_t> & kv_row_bytes,
        const std::vector<int> & kv_caps,
        void * feat_ptr, size_t feat_row_bytes, int feat_cap,
        int base_pos,
        const int * src_offsets,
        const int * dst_offsets,
        int n_moves,
        void * stream) {
    if (n_moves <= 0) return true;
    if (n_moves > 32 || !src_offsets || !dst_offsets) return false;
    const size_t n_kv = kv_ptrs.size();
    if (n_kv != kv_row_bytes.size() || n_kv != kv_caps.size()) return false;

    CompactMoves moves{};
    moves.base_pos = base_pos;
    moves.n_moves = n_moves;
    for (int j = 0; j < n_moves; ++j) {
        moves.src[j] = src_offsets[j];
        moves.dst[j] = dst_offsets[j];
    }

    int dev = 0, prev = 0;
    (void)cudaGetDevice(&prev);
    dev = prev;
    if (n_kv > 0) {
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr, kv_ptrs[0]) == cudaSuccess && attr.device >= 0) {
            dev = attr.device;
        } else {
            (void)cudaGetLastError();
        }
    }
    if (dev != prev) (void)cudaSetDevice(dev);
    if (g_desc.device != dev) {
        g_desc.reset();
        g_desc.device = dev;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    bool ok = true;
    if (n_kv > 0) {
        const bool dirty = (g_desc.ptrs != kv_ptrs || g_desc.row_bytes != kv_row_bytes || g_desc.caps != kv_caps);
        if (dirty) {
            if (g_desc.cap_n < n_kv) {
                if (g_desc.d_ptrs) (void)cudaFree(g_desc.d_ptrs);
                if (g_desc.d_rb) (void)cudaFree(g_desc.d_rb);
                if (g_desc.d_caps) (void)cudaFree(g_desc.d_caps);
                g_desc.d_ptrs = nullptr; g_desc.d_rb = nullptr; g_desc.d_caps = nullptr;
                if (cudaMalloc(&g_desc.d_ptrs, n_kv * sizeof(void *)) != cudaSuccess ||
                    cudaMalloc(&g_desc.d_rb, n_kv * sizeof(size_t)) != cudaSuccess ||
                    cudaMalloc(&g_desc.d_caps, n_kv * sizeof(int)) != cudaSuccess) {
                    return false;
                }
                g_desc.cap_n = n_kv;
            }
            if (cudaMemcpyAsync(g_desc.d_ptrs, kv_ptrs.data(), n_kv * sizeof(void *), cudaMemcpyHostToDevice, cu_stream) != cudaSuccess ||
                cudaMemcpyAsync(g_desc.d_rb, kv_row_bytes.data(), n_kv * sizeof(size_t), cudaMemcpyHostToDevice, cu_stream) != cudaSuccess ||
                cudaMemcpyAsync(g_desc.d_caps, kv_caps.data(), n_kv * sizeof(int), cudaMemcpyHostToDevice, cu_stream) != cudaSuccess) {
                return false;
            }
            g_desc.ptrs = kv_ptrs;
            g_desc.row_bytes = kv_row_bytes;
            g_desc.caps = kv_caps;
        }
        muse_compact_kv_batch_kernel<<<(unsigned)n_kv, 128, 0, cu_stream>>>(
            g_desc.d_ptrs, g_desc.d_rb, g_desc.d_caps, moves);
    }
    if (feat_ptr && feat_row_bytes > 0 && (feat_row_bytes & 15) == 0) {
        muse_compact_feat_kernel<<<130, 128, 0, cu_stream>>>(
            static_cast<char *>(feat_ptr), feat_row_bytes, feat_cap, moves);
    }
    ok = (cudaGetLastError() == cudaSuccess);
    if (dev != prev) (void)cudaSetDevice(prev);
    return ok;
}

}  // namespace luce::common

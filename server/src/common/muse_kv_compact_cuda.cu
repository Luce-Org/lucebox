#include "muse_kv_compact_cuda.h"
#include <cuda_runtime.h>
#include <algorithm>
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

namespace {

__global__ void muse_promote_planes_kernel(
        void * const * __restrict__ planes,
        const size_t row_bytes,
        const int64_t * __restrict__ src_rows,
        const int64_t * __restrict__ dst_rows) {
    const int plane_idx = (int) blockIdx.x;
    const int move_idx  = (int) blockIdx.y;
    char * base = static_cast<char *>(planes[plane_idx]);
    const int64_t sr = src_rows[move_idx];
    const int64_t dr = dst_rows[move_idx];
    if (sr < 0 || dr < 0 || sr == dr) return;
    const size_t rb_u32 = row_bytes >> 2;
    const uint32_t * sp = reinterpret_cast<const uint32_t *>(base + (size_t) sr * row_bytes);
    uint32_t * dp = reinterpret_cast<uint32_t *>(base + (size_t) dr * row_bytes);
    for (size_t w = threadIdx.x; w < rb_u32; w += blockDim.x) {
        dp[w] = sp[w];
    }
}

__global__ void muse_promote_feat_rows_kernel(
        char * __restrict__ feat_base,
        const size_t row_bytes,
        const int64_t * __restrict__ src_rows,
        const int64_t * __restrict__ dst_rows) {
    const int move_idx = (int) blockIdx.y;
    const int64_t sr = src_rows[move_idx];
    const int64_t dr = dst_rows[move_idx];
    if (sr < 0 || dr < 0 || sr == dr) return;
    const size_t rb_u16 = row_bytes >> 4;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    const size_t tid    = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint4 * sp = reinterpret_cast<const uint4 *>(feat_base + (size_t) sr * row_bytes);
    uint4 * dp = reinterpret_cast<uint4 *>(feat_base + (size_t) dr * row_bytes);
    for (size_t w = tid; w < rb_u16; w += stride) {
        dp[w] = sp[w];
    }
}

struct PromoteDesc {
    int device = -1;
    std::vector<void *> full_planes;
    std::vector<void *> swa_planes;
    void ** d_full_planes = nullptr;
    void ** d_swa_planes = nullptr;
    size_t full_cap = 0;
    size_t swa_cap = 0;
    int64_t * d_rows = nullptr;
    int64_t * h_rows = nullptr;
    size_t moves_cap = 0;

    void reset() {
        if (device < 0) return;
        int prev = -1;
        (void)cudaGetDevice(&prev);
        if (prev != device) (void)cudaSetDevice(device);
        if (d_full_planes) (void)cudaFree(d_full_planes);
        if (d_swa_planes)  (void)cudaFree(d_swa_planes);
        if (d_rows)        (void)cudaFree(d_rows);
        if (h_rows)        (void)cudaFreeHost(h_rows);
        d_full_planes = nullptr;
        d_swa_planes = nullptr;
        d_rows = nullptr;
        h_rows = nullptr;
        full_cap = swa_cap = moves_cap = 0;
        full_planes.clear();
        swa_planes.clear();
        if (prev >= 0 && prev != device) (void)cudaSetDevice(prev);
        device = -1;
    }

    ~PromoteDesc() { reset(); }
};

thread_local PromoteDesc g_promote_desc;

}  // namespace

bool muse_promote_paged_kv_and_feat_cuda(
        const std::vector<void *> & full_planes, size_t full_row_bytes,
        const int64_t * full_src_rows, const int64_t * full_dst_rows,
        const std::vector<void *> & swa_planes, size_t swa_row_bytes,
        const int64_t * swa_src_rows, const int64_t * swa_dst_rows,
        void * feat_ptr, size_t feat_row_bytes,
        const int64_t * feat_src_rows, const int64_t * feat_dst_rows,
        int n_moves,
        void * stream) {
    if (n_moves <= 0) return true;
    const bool do_full = !full_planes.empty() && full_row_bytes > 0 && (full_row_bytes & 3) == 0 &&
                         full_src_rows && full_dst_rows;
    const bool do_swa  = !swa_planes.empty() && swa_row_bytes > 0 && (swa_row_bytes & 3) == 0 &&
                         swa_src_rows && swa_dst_rows;
    const bool do_feat = feat_ptr && feat_row_bytes > 0 && (feat_row_bytes & 15) == 0 &&
                         feat_src_rows && feat_dst_rows;
    if (!do_full && !do_swa && !do_feat) return true;

    int prev = 0;
    (void)cudaGetDevice(&prev);
    int dev = prev;
    void * probe = do_full ? full_planes[0] : (do_swa ? swa_planes[0] : feat_ptr);
    if (probe) {
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr, probe) == cudaSuccess && attr.device >= 0) {
            dev = attr.device;
        } else {
            (void)cudaGetLastError();
        }
    }
    if (dev != prev) (void)cudaSetDevice(dev);
    if (g_promote_desc.device != dev) {
        g_promote_desc.reset();
        g_promote_desc.device = dev;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    auto restore_dev = [&]() {
        if (dev != prev) (void)cudaSetDevice(prev);
    };

    if ((size_t) n_moves > g_promote_desc.moves_cap) {
        if (g_promote_desc.d_rows) (void)cudaFree(g_promote_desc.d_rows);
        if (g_promote_desc.h_rows) (void)cudaFreeHost(g_promote_desc.h_rows);
        g_promote_desc.d_rows = nullptr;
        g_promote_desc.h_rows = nullptr;
        const size_t new_cap = std::max<size_t>((size_t) n_moves, 256);
        if (cudaMalloc(&g_promote_desc.d_rows, new_cap * 6 * sizeof(int64_t)) != cudaSuccess ||
            cudaMallocHost(&g_promote_desc.h_rows, new_cap * 6 * sizeof(int64_t)) != cudaSuccess) {
            restore_dev();
            return false;
        }
        g_promote_desc.moves_cap = new_cap;
    }

    const size_t stride = (size_t) n_moves;
    int64_t * h = g_promote_desc.h_rows;
    int64_t * d = g_promote_desc.d_rows;
    if (do_full) {
        std::memcpy(h + 0 * stride, full_src_rows, stride * sizeof(int64_t));
        std::memcpy(h + 1 * stride, full_dst_rows, stride * sizeof(int64_t));
    }
    if (do_swa) {
        std::memcpy(h + 2 * stride, swa_src_rows, stride * sizeof(int64_t));
        std::memcpy(h + 3 * stride, swa_dst_rows, stride * sizeof(int64_t));
    }
    if (do_feat) {
        std::memcpy(h + 4 * stride, feat_src_rows, stride * sizeof(int64_t));
        std::memcpy(h + 5 * stride, feat_dst_rows, stride * sizeof(int64_t));
    }
    if (cudaMemcpyAsync(d, h, stride * 6 * sizeof(int64_t), cudaMemcpyHostToDevice, cu_stream) != cudaSuccess) {
        restore_dev();
        return false;
    }

    if (do_full) {
        if (g_promote_desc.full_planes != full_planes) {
            if (g_promote_desc.full_cap < full_planes.size()) {
                if (g_promote_desc.d_full_planes) (void)cudaFree(g_promote_desc.d_full_planes);
                g_promote_desc.d_full_planes = nullptr;
                if (cudaMalloc(&g_promote_desc.d_full_planes, full_planes.size() * sizeof(void *)) != cudaSuccess) {
                    restore_dev();
                    return false;
                }
                g_promote_desc.full_cap = full_planes.size();
            }
            if (cudaMemcpyAsync(g_promote_desc.d_full_planes, full_planes.data(),
                                full_planes.size() * sizeof(void *), cudaMemcpyHostToDevice, cu_stream) != cudaSuccess) {
                restore_dev();
                return false;
            }
            g_promote_desc.full_planes = full_planes;
        }
        const dim3 grid((unsigned) full_planes.size(), (unsigned) n_moves, 1);
        muse_promote_planes_kernel<<<grid, 64, 0, cu_stream>>>(
            g_promote_desc.d_full_planes, full_row_bytes, d + 0 * stride, d + 1 * stride);
    }

    if (do_swa) {
        if (g_promote_desc.swa_planes != swa_planes) {
            if (g_promote_desc.swa_cap < swa_planes.size()) {
                if (g_promote_desc.d_swa_planes) (void)cudaFree(g_promote_desc.d_swa_planes);
                g_promote_desc.d_swa_planes = nullptr;
                if (cudaMalloc(&g_promote_desc.d_swa_planes, swa_planes.size() * sizeof(void *)) != cudaSuccess) {
                    restore_dev();
                    return false;
                }
                g_promote_desc.swa_cap = swa_planes.size();
            }
            if (cudaMemcpyAsync(g_promote_desc.d_swa_planes, swa_planes.data(),
                                swa_planes.size() * sizeof(void *), cudaMemcpyHostToDevice, cu_stream) != cudaSuccess) {
                restore_dev();
                return false;
            }
            g_promote_desc.swa_planes = swa_planes;
        }
        const dim3 grid((unsigned) swa_planes.size(), (unsigned) n_moves, 1);
        muse_promote_planes_kernel<<<grid, 64, 0, cu_stream>>>(
            g_promote_desc.d_swa_planes, swa_row_bytes, d + 2 * stride, d + 3 * stride);
    }

    if (do_feat) {
        const dim3 grid(32, (unsigned) n_moves, 1);
        muse_promote_feat_rows_kernel<<<grid, 256, 0, cu_stream>>>(
            static_cast<char *>(feat_ptr), feat_row_bytes, d + 4 * stride, d + 5 * stride);
    }

    const bool ok = (cudaGetLastError() == cudaSuccess);
    restore_dev();
    return ok;
}

}  // namespace luce::common

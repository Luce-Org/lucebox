// See kvflash_fused_mass_cuda.h.

#include "kvflash_cuda_workspace.h"
#include "ggml-cuda.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(__HIP_PLATFORM_AMD__) && defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace luce::common {

namespace {

// ---- DC-Box + mean_v exact outward quantizer (D=256, ct=64, B=16) ----
constexpr int kDcBlks = 8, kDcBoxes = 4, kDcB = 16, kDcCt = 64;
constexpr size_t kDcRowBytes = kDcBlks * 34;

__host__ __device__ inline float dcbox_f16_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
    return ggml_fp16_to_fp32(h);
#endif
}

__host__ __device__ inline uint16_t dcbox_f32_to_f16_rn_pos(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half_as_ushort(__float2half_rn(x));
#else
    return x <= 0.0f ? 0u : (x >= 65504.0f ? 0x7BFFu : ggml_fp32_to_fp16(x));
#endif
}

__host__ __device__ inline bool dcbox_isfinite(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}

__host__ __device__ inline bool dcbox_q8_val(const uint8_t * bp, int j, float & out) {
    const uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
    if (((dh >> 10) & 0x1Fu) == 0x1Fu) return false;
    out = dcbox_f16_to_f32(dh) * (float)(int8_t)bp[2 + j];
    return dcbox_isfinite(out);
}

__host__ __device__ inline bool dcbox_outward_d_h(float amax, uint16_t & out_dh) {
    if (!(amax >= 0.0f) || !(amax <= 7.0f * 65504.0f)) return false;
    if (amax == 0.0f) { out_dh = 0u; return true; }
    uint16_t dh = dcbox_f32_to_f16_rn_pos(amax / 7.0f);
    if (dh == 0u) dh = 1u;
    if (dh > 0x7BFFu) dh = 0x7BFFu;
    while (dh < 0x7BFFu && 7.0f * dcbox_f16_to_f32(dh) < amax) ++dh;
    const float dv = dcbox_f16_to_f32(dh);
    if (!(dv > 0.0f) || !dcbox_isfinite(dv) || !(7.0f * dv >= amax)) return false;
    out_dh = dh;
    return true;
}

__host__ __device__ inline bool dcbox_pack_mm(float kmin, float kmax, float dv, uint8_t & out) {
    if (dv == 0.0f) { out = 0u; return true; }
    int lo = (int)floorf(kmin / dv), hi = (int)ceilf(kmax / dv);
    lo = lo < -7 ? -7 : (lo > 7 ? 7 : lo);
    hi = hi < -7 ? -7 : (hi > 7 ? 7 : hi);
    while (lo > -7 && dv * (float)lo > kmin) --lo;
    while (hi <  7 && dv * (float)hi < kmax) ++hi;
    if (lo < -7 || hi > 7 || lo > hi || !(dv * (float)lo <= kmin) || !(dv * (float)hi >= kmax)) return false;
    out = (uint8_t)(lo & 0x0F) | (uint8_t)((hi & 0x0F) << 4);
    return true;
}

__host__ __device__ inline bool dcbox_v_scale(float amax, uint16_t & out_dh, float & out_dv) {
    if (!(amax >= 0.0f) || !(amax <= 127.0f * 65504.0f)) return false;
    if (amax == 0.0f) { out_dh = 0u; out_dv = 0.0f; return true; }
    out_dh = dcbox_f32_to_f16_rn_pos(amax / 127.0f);
    if (out_dh == 0u) out_dh = 1u;
    if (out_dh > 0x7BFFu) out_dh = 0x7BFFu;
    out_dv = dcbox_f16_to_f32(out_dh);
    if (127.0f * out_dv > 65504.0f && out_dh > 1u) { --out_dh; out_dv = dcbox_f16_to_f32(out_dh); }
    return out_dv > 0.0f && dcbox_isfinite(out_dv);
}

__host__ __device__ inline int8_t dcbox_v_q(float mv, float dv) {
    if (dv == 0.0f) return 0;
    const int q = (int)rintf(mv / dv);
    return (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
}

__device__ __forceinline__ float dcbox_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#if defined(__HIP_PLATFORM_AMD__)
        v = fmaxf(v, __shfl_xor(v, off));
#else
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
#endif
    }
    return v;
}

struct DcBoxPagedPtrs {
    const uint8_t * k[kFusedMaxLayers];
    const uint8_t * v[kFusedMaxLayers];
    size_t nb2;
};

template <int D> struct DcBoxTraits;
template <> struct DcBoxTraits<128> {
    using Plane = DcBoxChunkPlane128;
    static constexpr int kBlks = 4;
    static constexpr size_t kRowBytes = 4 * 34;
    __host__ __device__ static void zero_pad(Plane * p) { for (int i = 0; i < 8; ++i) p->pad[i] = 0u; }
};
template <> struct DcBoxTraits<256> {
    using Plane = DcBoxChunkPlane;
    static constexpr int kBlks = 8;
    static constexpr size_t kRowBytes = 8 * 34;
    __host__ __device__ static void zero_pad(Plane *) {}
};

template <bool PAGED, int D>
__global__ void quantize_dcbox_kernel(
        DcBoxPagedPtrs pp, const uint8_t * __restrict__ fk, const uint8_t * __restrict__ fv,
        const int32_t * __restrict__ phys, int L, int HK,
        typename DcBoxTraits<D>::Plane * __restrict__ out, uint32_t * __restrict__ err_flag) {
    using Traits = DcBoxTraits<D>;
    const int c = blockIdx.x, hk = blockIdx.y, l = blockIdx.z;
    const int blk = threadIdx.x >> 5, j = threadIdx.x & 31;
    const size_t plane = (((size_t)c * L + l) * HK + hk);
    typename Traits::Plane * dst = out + plane;
    const uint8_t * kbase = PAGED ? (pp.k[l] + (size_t)hk * pp.nb2) : (fk + plane * kDcCt * Traits::kRowBytes);
    const uint8_t * vbase = PAGED ? (pp.v[l] + (size_t)hk * pp.nb2) : (fv + plane * kDcCt * Traits::kRowBytes);
    const int32_t * cblks = PAGED ? (phys + c * kDcBoxes) : nullptr;
    int bad = 0;
    float vsum = 0.0f;
#pragma unroll
    for (int b = 0; b < kDcBoxes; ++b) {
        const int pb = PAGED ? cblks[b] : 0;
        if (PAGED && pb < 0) bad = 1;
        float kmin = INFINITY, kmax = -INFINITY;
        for (int lt = 0; lt < kDcB; ++lt) {
            const size_t row = PAGED ? ((size_t)(pb >= 0 ? pb : 0) * kDcB + lt) : (size_t)(b * kDcB + lt);
            float kv = 0.0f, vv = 0.0f;
            if (!bad && (!dcbox_q8_val(kbase + row * Traits::kRowBytes + blk * 34, j, kv) ||
                         !dcbox_q8_val(vbase + row * Traits::kRowBytes + blk * 34, j, vv))) bad = 1;
            kmin = fminf(kmin, kv); kmax = fmaxf(kmax, kv); vsum += vv;
        }
        const int wbad = dcbox_warp_max((float)bad) > 0.0f;
        const float amax = dcbox_warp_max(wbad ? 0.0f : fmaxf(fabsf(kmin), fabsf(kmax)));
        uint16_t dh = 0u; uint8_t mm = 0u;
        if (wbad || !dcbox_outward_d_h(amax, dh) || !dcbox_pack_mm(kmin, kmax, dcbox_f16_to_f32(dh), mm)) bad = 1;
        if (dcbox_warp_max((float)bad) > 0.0f) { if (j == 0) atomicOr(err_flag, 1u); return; }
        if (j == 0) dst->boxes[b].d[blk] = dh;
        dst->boxes[b].min_max[blk * 32 + j] = mm;
    }
    const float mv = vsum * (1.0f / (float)kDcCt);
    if (!isfinite(mv)) bad = 1;
    const int vbad = dcbox_warp_max((float)bad) > 0.0f;
    const float vamax = dcbox_warp_max(vbad ? 0.0f : fabsf(mv));
    uint16_t vdh = 0u; float vdv = 0.0f;
    if (vbad || !dcbox_v_scale(vamax, vdh, vdv)) { if (j == 0) atomicOr(err_flag, 1u); return; }
    if (j == 0) dst->mean_v[blk].d = vdh;
    dst->mean_v[blk].qs[j] = dcbox_v_q(mv, vdv);
    if (threadIdx.x == 0) Traits::zero_pad(dst);
}

bool dcbox_gpu_impl(
        KvFlashFusedWs * ws, bool paged, const DcBoxPagedPtrs & pp,
        const std::vector<int32_t> * phys_blocks,
        const std::vector<const uint8_t *> * hk_in, const std::vector<const uint8_t *> * hv_in,
        int L, int HK, int D, const std::vector<int32_t> & dst_slots,
        void * dcbox_host, std::string * err, bool * out_synced, void * fence_stream) {
    if (out_synced) *out_synced = true;
    auto fail = [&](const char * m) { if (err) *err = m; return false; };
    const size_t n_chunks = dst_slots.size();
    if (n_chunks == 0) return true;
    const size_t cbytes = kvflash_dcbox256_chunk_bytes(L, HK, D);
    if (!ws || !dcbox_host || L <= 0 || L > kFusedMaxLayers || HK <= 0 || cbytes == 0) return fail("dcbox: invalid args");
    if (ws->drain_failed) { if (out_synced) *out_synced = false; return fail("dcbox: workspace poisoned"); }
    for (int32_t d : dst_slots) if (d < 0) return fail("dcbox: negative dst slot");

    const size_t row_bytes = (size_t)(D / 32) * 34u;
    const size_t plane_q8 = (size_t)L * (size_t)HK * kDcCt * row_bytes;
    const size_t per_chunk = cbytes + (paged ? 0u : 2u * plane_q8);
    constexpr size_t kMaxStage = 36ULL << 20;
    if (per_chunk == 0 || per_chunk > kMaxStage) return fail("dcbox: chunk exceeds staging cap");
    const size_t bcap = std::min<size_t>(n_chunks, std::min<size_t>(32, kMaxStage / per_chunk));
    const size_t out_stage = (bcap * cbytes + 255u) & ~size_t(255u);
    const size_t dev_need = out_stage + (paged ? 0u : 2u * bcap * plane_q8);

    int target_dev = ws->device;
    if (target_dev < 0 && !kvflash_cuda_check(cudaGetDevice(&target_dev), "dcbox cudaGetDevice", err)) return false;
    ScopedCudaDevice dev_guard(target_dev);
    if (!dev_guard.ok) return fail("dcbox: cudaSetDevice failed");
    if (!ensure_ws_stream(ws, err)) return false;
    if (paged && !fence_onto_ws_stream(ws, target_dev, fence_stream, err)) return false;
    try {
        ws->host_out.resize(1 + (bcap * cbytes + sizeof(float) - 1) / sizeof(float));
        if (!paged) ws->host_in.resize(2 * bcap * plane_q8);
    } catch (const std::bad_alloc &) { return fail("dcbox: host staging OOM"); }
    if (!ws->grow(ws->flat_q8, ws->flat_q8_b, dev_need, err) ||
        !ws->grow(ws->out, ws->out_b, sizeof(uint32_t), err) ||
        (paged && !ws->grow(ws->q_phys, ws->q_phys_b, bcap * kDcBoxes * sizeof(int32_t), err))) return false;

    cudaStream_t st = ws->stream;
    auto drain_fail = [&](const char * m) {
        const bool d = drain_ws_stream(ws);
        if (out_synced) *out_synced = d;
        if (m && err && err->empty()) *err = m;
        return false;
    };
    uint8_t * dst_base = static_cast<uint8_t *>(dcbox_host);
    auto * d_fk = ws->flat_q8 + out_stage;
    auto * d_err = reinterpret_cast<uint32_t *>(ws->out);
    for (size_t b0 = 0; b0 < n_chunks; b0 += bcap) {
        const size_t bn = std::min(bcap, n_chunks - b0);
        if (paged) {
            ws->host_q_phys.assign(phys_blocks->begin() + b0 * kDcBoxes, phys_blocks->begin() + (b0 + bn) * kDcBoxes);
            if (!kvflash_cuda_check(cudaMemcpyAsync(ws->q_phys, ws->host_q_phys.data(), bn * kDcBoxes * sizeof(int32_t), cudaMemcpyHostToDevice, st), "dcbox h2d phys", err)) return drain_fail(nullptr);
        } else {
            for (size_t i = 0; i < bn; ++i) {
                std::memcpy(ws->host_in.data() + i * plane_q8, (*hk_in)[b0 + i], plane_q8);
                std::memcpy(ws->host_in.data() + (bn + i) * plane_q8, (*hv_in)[b0 + i], plane_q8);
            }
            if (!kvflash_cuda_check(cudaMemcpyAsync(d_fk, ws->host_in.data(), 2 * bn * plane_q8, cudaMemcpyHostToDevice, st), "dcbox h2d kv", err)) return drain_fail(nullptr);
        }
        if (!kvflash_cuda_check(cudaMemsetAsync(d_err, 0, sizeof(uint32_t), st), "dcbox memset err", err)) return drain_fail(nullptr);
        dim3 grid((unsigned int)bn, (unsigned int)HK, (unsigned int)L);
        if (D == 128) {
            auto * d_out = reinterpret_cast<DcBoxChunkPlane128 *>(ws->flat_q8);
            if (paged) quantize_dcbox_kernel<true, 128><<<grid, 128, 0, st>>>(pp, nullptr, nullptr, ws->q_phys, L, HK, d_out, d_err);
            else       quantize_dcbox_kernel<false, 128><<<grid, 128, 0, st>>>(pp, d_fk, d_fk + bn * plane_q8, nullptr, L, HK, d_out, d_err);
        } else {
            auto * d_out = reinterpret_cast<DcBoxChunkPlane *>(ws->flat_q8);
            if (paged) quantize_dcbox_kernel<true, 256><<<grid, 256, 0, st>>>(pp, nullptr, nullptr, ws->q_phys, L, HK, d_out, d_err);
            else       quantize_dcbox_kernel<false, 256><<<grid, 256, 0, st>>>(pp, d_fk, d_fk + bn * plane_q8, nullptr, L, HK, d_out, d_err);
        }
        const cudaError_t le = cudaGetLastError();
        const cudaError_t e1 = cudaMemcpyAsync(ws->host_out.data(), d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
        const cudaError_t e2 = cudaMemcpyAsync(ws->host_out.data() + 1, ws->flat_q8, bn * cbytes, cudaMemcpyDeviceToHost, st);
        const cudaError_t se = cudaStreamSynchronize(st);
        const bool drained = (se == cudaSuccess) || drain_ws_stream(ws);
        if (out_synced) *out_synced = drained;
        if (!kvflash_cuda_check(le, "dcbox launch", err) || !kvflash_cuda_check(e1, "dcbox d2h err", err) ||
            !kvflash_cuda_check(e2, "dcbox d2h out", err) || !kvflash_cuda_check(se, "dcbox sync", err)) return false;
        uint32_t flag = 0; std::memcpy(&flag, ws->host_out.data(), sizeof(flag));
        if (flag != 0u) return fail("dcbox: nonfinite or out-of-range K/V input");
        const auto * out_bytes = reinterpret_cast<const uint8_t *>(ws->host_out.data() + 1);
        for (size_t i = 0; i < bn; ++i) std::memcpy(dst_base + (size_t)dst_slots[b0 + i] * cbytes, out_bytes + i * cbytes, cbytes);
    }
    return true;
}

constexpr int kCpb = 2;        // chunks per block: q registers are reused across them
constexpr int kTop = 8;        // kExactTopPlanes

__device__ __forceinline__ int dp4a_i8(int a, int b, int c) {
#if defined(__HIP_PLATFORM_AMD__)
#  if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#  elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#  else
    const signed char * x = reinterpret_cast<const signed char *>(&a);
    const signed char * y = reinterpret_cast<const signed char *>(&b);
    return c + x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3];
#  endif
#else
    return __dp4a(a, b, c);
#endif
}

struct PartArgs {
    int L, HK, Hq, G, D, nblk, ct, C, nq;   // nq = queries in this tile
    int q0;                                 // first query of the tile (offset into q8/qd)
    int planes;
};

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__))
#  define LUCE_FUSED_WMMA 1
typedef int v2i_t __attribute__((ext_vector_type(2)));
typedef int v8i_t __attribute__((ext_vector_type(8)));
#endif

// 1 when this device's code object was compiled with the WMMA body (LUCE_FUSED_WMMA), 0 when partials_paged_wmma_kernel is empty in it.
__global__ void wmma_compiled_kernel(int * out) {
#ifdef LUCE_FUSED_WMMA
    *out = 1;
#else
    *out = 0;
#endif
}

struct PagedKPtrs {
    const uint8_t * pool[kFusedMaxLayers];
    size_t pool_nb2;
    const KvFlashK2Block * k2_dev;
    int block_size;
    int bpc;
};

__device__ __forceinline__ int unpack_k2_byte_to_i8x4(uint8_t byte) {
    const uint32_t v0 = (uint8_t)(((int)(byte & 3u) << 1) - 3);
    const uint32_t v1 = (uint8_t)(((int)((byte >> 2) & 3u) << 1) - 3);
    const uint32_t v2 = (uint8_t)(((int)((byte >> 4) & 3u) << 1) - 3);
    const uint32_t v3 = (uint8_t)(((int)((byte >> 6) & 3u) << 1) - 3);
    return (int)(v0 | (v1 << 8) | (v2 << 16) | (v3 << 24));
}

__device__ __forceinline__ KvFlashK2Block encode_q8_block_to_k2_dev(const uint8_t * bp) {
    const unsigned short dh = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
    const float d8 = __half2float(__ushort_as_half(dh));
    float vals[32];
    float mean = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        vals[j] = d8 * (float)(int8_t)bp[2 + j];
        mean += vals[j];
    }
    mean *= (1.0f / 32.0f);
    float var = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float diff = vals[j] - mean;
        var += diff * diff;
    }
    const float std_dev = sqrtf(var * (1.0f / 32.0f));
    const float step = std_dev > 1e-8f ? 0.502f * std_dev : 0.0f;
    const float inv_step = step > 0.0f ? 1.0f / step : 0.0f;

    KvFlashK2Block out;
    out.d_f16 = __half_as_ushort(__float2half(step));
    out.m_f16 = __half_as_ushort(__float2half(mean));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t packed = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = (vals[i * 4 + k] - mean) * inv_step;
            const uint8_t u = (step == 0.0f) ? 1u
                : (v < -2.0f ? 0u : (v < 0.0f ? 1u : (v < 2.0f ? 2u : 3u)));
            packed |= (uint8_t)(u << (2 * k));
        }
        out.q[i] = packed;
    }
    return out;
}

__global__ void quantize_paged_q8_to_k2_kernel(
        PagedKPtrs kp, int L, int HK, int nblk, int ct,
        const int32_t * __restrict__ phys_blocks,
        const int32_t * __restrict__ dst_k2_slots,
        KvFlashK2Block * __restrict__ k2_out) {
    const int chunk_idx = blockIdx.x;
    const int hk = blockIdx.y;
    const int l = blockIdx.z;
    const int dst_slot = dst_k2_slots[chunk_idx];
    if (dst_slot < 0) return;

    const int total_blks = ct * nblk;
    const size_t row_bytes = (size_t)nblk * 34;
    const uint8_t * head_base = kp.pool[l] + (size_t)hk * kp.pool_nb2;
    KvFlashK2Block * dst_base =
        k2_out + (((size_t)dst_slot * L + l) * HK + hk) * (size_t)total_blks;

    for (int blk = threadIdx.x; blk < total_blks; blk += blockDim.x) {
        const int t = blk / nblk;
        const int b = blk - t * nblk;
        const int phys = phys_blocks[chunk_idx * kp.bpc + (t / kp.block_size)];
        if (phys < 0) continue;
        const int local_t = t % kp.block_size;
        const uint8_t * bp = head_base + ((size_t)phys * kp.block_size + local_t) * row_bytes + (size_t)b * 34;
        dst_base[blk] = encode_q8_block_to_k2_dev(bp);
    }
}

__global__ void quantize_flat_q8_to_k2_kernel(
        const uint8_t * __restrict__ flat_q8,
        int L, int HK, int total_blks,
        const int32_t * __restrict__ dst_k2_slots,
        KvFlashK2Block * __restrict__ k2_out) {
    const int chunk_idx = blockIdx.x;
    const int hk = blockIdx.y;
    const int l = blockIdx.z;
    const int dst_slot = dst_k2_slots[chunk_idx];
    if (dst_slot < 0) return;

    const size_t plane_off = (((size_t)chunk_idx * L + l) * HK + hk) * (size_t)total_blks;
    const uint8_t * src_base = flat_q8 + plane_off * 34;
    KvFlashK2Block * dst_base =
        k2_out + (((size_t)dst_slot * L + l) * HK + hk) * (size_t)total_blks;

    for (int blk = threadIdx.x; blk < total_blks; blk += blockDim.x) {
        dst_base[blk] = encode_q8_block_to_k2_dev(src_base + (size_t)blk * 34);
    }
}

template <int NBLK, int CT, int ROW_STRIDE, bool TRANSPOSE_DM>
__device__ __forceinline__ int load_paged_chunks_to_shmem(
        const PagedKPtrs & kp, const PartArgs & a,
        const int32_t * __restrict__ chunk_k2_slot,
        const int32_t * __restrict__ chunk_blocks,
        int l, int hk, int c0, int nc,
        int * __restrict__ sq_base,
        float * __restrict__ sd_base,
        float * __restrict__ sm_base,
        uint8_t * __restrict__ absent) {
    const size_t row_bytes = (size_t)NBLK * 34;
    int active_chunks = 0;
    for (int cc = 0; cc < nc; cc++) {
        const int k2s = chunk_k2_slot[c0 + cc];
        if (k2s == -2) {
            if (threadIdx.x == 0) absent[cc] = 2;
            continue;
        }
        ++active_chunks;
        int * sq_cc = sq_base + cc * (CT * ROW_STRIDE);
        float * sd_cc = sd_base + cc * (CT * NBLK);
        float * sm_cc = sm_base + cc * (CT * NBLK);
        if (k2s >= 0) {
            if (threadIdx.x == 0) absent[cc] = 0;
            const KvFlashK2Block * base =
                kp.k2_dev + (((size_t)k2s * a.L + l) * a.HK + hk) * (size_t)(CT * NBLK);
            for (int blk = threadIdx.x; blk < CT * NBLK; blk += blockDim.x) {
                const int t = blk / NBLK, b = blk - t * NBLK;
                const int dm_idx = TRANSPOSE_DM ? (b * CT + t) : blk;
                const KvFlashK2Block kb = base[blk];
                sd_cc[dm_idx] = __half2float(__ushort_as_half(kb.d_f16));
                sm_cc[dm_idx] = __half2float(__ushort_as_half(kb.m_f16));
                int * dst = &sq_cc[t * ROW_STRIDE + b * 8];
#pragma unroll
                for (int i = 0; i < 8; i++) dst[i] = unpack_k2_byte_to_i8x4(kb.q[i]);
            }
        } else {
            const int32_t * blks = chunk_blocks + (size_t)(c0 + cc) * kp.bpc;
            const bool is_abs = (blks[0] < 0);
            if (threadIdx.x == 0) absent[cc] = is_abs ? 1 : 0;
            if (!is_abs) {
                const uint8_t * head_base = kp.pool[l] + (size_t)hk * kp.pool_nb2;
                for (int blk = threadIdx.x; blk < CT * NBLK; blk += blockDim.x) {
                    const int t = blk / NBLK, b = blk - t * NBLK;
                    const int dm_idx = TRANSPOSE_DM ? (b * CT + t) : blk;
                    const int phys = blks[t / kp.block_size];
                    const int local_t = t % kp.block_size;
                    const uint8_t * bp = head_base + ((size_t)phys * kp.block_size + local_t) * row_bytes + (size_t)b * 34;
                    const unsigned short dh = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
                    sd_cc[dm_idx] = __half2float(__ushort_as_half(dh));
                    sm_cc[dm_idx] = 0.0f;
                    int * dst = &sq_cc[t * ROW_STRIDE + b * 8];
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        dst[i] = (int)bp[2 + 4 * i] | ((int)bp[3 + 4 * i] << 8) | ((int)bp[4 + 4 * i] << 16) | ((int)bp[5 + 4 * i] << 24);
                }
            }
        }
    }
    return active_chunks;
}

template <int NBLK, int CT>
__global__ void partials_paged_kernel(
        PagedKPtrs kp, PartArgs a,
        const int32_t * __restrict__ chunk_k2_slot,
        const int32_t * __restrict__ chunk_blocks,
        const int8_t * __restrict__ q8,
        const float * __restrict__ qd,
        const float * __restrict__ qsum,
        float * __restrict__ part) {
    __shared__ __align__(16) int   sq[kCpb][CT * NBLK * 8];
    __shared__ float               sd[kCpb][CT * NBLK];
    __shared__ float               sm[kCpb][CT * NBLK];
    __shared__ uint8_t             absent[kCpb];

    const int l = blockIdx.z, hk = blockIdx.y, c0 = blockIdx.x * kCpb;
    const int nc = min(kCpb, a.C - c0);
    const int active_chunks = load_paged_chunks_to_shmem<NBLK, CT, NBLK * 8, false>(
        kp, a, chunk_k2_slot, chunk_blocks, l, hk, c0, nc,
        &sq[0][0], &sd[0][0], &sm[0][0], absent);
    if (active_chunks == 0) return;
    __syncthreads();

    const int P = a.nq * a.G;
    const float scale = 1.4426950408889634f / sqrtf((float)(NBLK * 32));
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int i = p / a.G, g = p - i * a.G;
        const int x = l * a.Hq + hk * a.G + g;
        const size_t qi = ((size_t)(a.q0 + i) * a.planes + x);
        const int4 * qp = reinterpret_cast<const int4 *>(q8 + qi * (NBLK * 32));
        int qv[NBLK * 8];
        float qs[NBLK];
        float qsm[NBLK];
#pragma unroll
        for (int b = 0; b < NBLK; b++) {
            const int4 v0 = qp[2 * b], v1 = qp[2 * b + 1];
            qv[b * 8 + 0] = v0.x; qv[b * 8 + 1] = v0.y; qv[b * 8 + 2] = v0.z; qv[b * 8 + 3] = v0.w;
            qv[b * 8 + 4] = v1.x; qv[b * 8 + 5] = v1.y; qv[b * 8 + 6] = v1.z; qv[b * 8 + 7] = v1.w;
            qs[b] = qd[qi * NBLK + b];
            qsm[b] = qsum[qi * NBLK + b];
        }
        for (int cc = 0; cc < nc; cc++) {
            if (absent[cc] == 2) continue;
            float * o = part + (((size_t)i * a.planes + x) * a.C + (c0 + cc)) * 2;
            if (absent[cc]) {
                o[0] = -INFINITY;
                o[1] = 0.0f;
                continue;
            }
            float mx = -INFINITY, sum = 0.0f;
#pragma unroll 2
            for (int t = 0; t < CT; t++) {
                float acc = 0.0f;
#pragma unroll
                for (int b = 0; b < NBLK; b++) {
                    const int4 * kv = reinterpret_cast<const int4 *>(&sq[cc][(t * NBLK + b) * 8]);
                    const int4 k0 = kv[0], k1 = kv[1];
                    int isum = 0;
                    isum = dp4a_i8(k0.x, qv[b * 8 + 0], isum); isum = dp4a_i8(k0.y, qv[b * 8 + 1], isum);
                    isum = dp4a_i8(k0.z, qv[b * 8 + 2], isum); isum = dp4a_i8(k0.w, qv[b * 8 + 3], isum);
                    isum = dp4a_i8(k1.x, qv[b * 8 + 4], isum); isum = dp4a_i8(k1.y, qv[b * 8 + 5], isum);
                    isum = dp4a_i8(k1.z, qv[b * 8 + 6], isum); isum = dp4a_i8(k1.w, qv[b * 8 + 7], isum);
                    acc += (sd[cc][t * NBLK + b] * qs[b]) * (float)isum + sm[cc][t * NBLK + b] * qsm[b];
                }
                const float lgt = acc * scale;
                if (lgt > mx) { sum *= exp2f(mx - lgt); mx = lgt; }
                sum += exp2f(lgt - mx);
            }
            o[0] = mx;
            o[1] = sum;
        }
    }
}

template <int NBLK, int CT>
__global__ void partials_paged_wmma_kernel(
        PagedKPtrs kp, PartArgs a,
        const int32_t * __restrict__ chunk_k2_slot,
        const int32_t * __restrict__ chunk_blocks,
        const int8_t * __restrict__ q8,
        const float * __restrict__ qd,
        const float * __restrict__ qsum,
        float * __restrict__ part) {
#ifdef LUCE_FUSED_WMMA
    constexpr int RS = NBLK * 8 + 4;
    __shared__ __align__(16) int   sq[kCpb][CT * RS];
    __shared__ __align__(16) float sd[kCpb][NBLK * CT];
    __shared__ __align__(16) float sm[kCpb][NBLK * CT];
    __shared__ uint8_t             absent[kCpb];

    const int l = blockIdx.z, hk = blockIdx.y, c0 = blockIdx.x * kCpb;
    const int nc = min(kCpb, a.C - c0);
    const int active_chunks = load_paged_chunks_to_shmem<NBLK, CT, RS, true>(
        kp, a, chunk_k2_slot, chunk_blocks, l, hk, c0, nc,
        &sq[0][0], &sd[0][0], &sm[0][0], absent);
    if (active_chunks == 0) return;
    __syncthreads();

    const int P = a.nq * a.G, ngroups = (P + 15) / 16;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, nwaves = blockDim.x >> 5, n = lane & 15, h = lane >> 4;
    const float scale = 1.4426950408889634f / sqrtf((float)(NBLK * 32));
    for (int grp = wave; grp < ngroups; grp += nwaves) {
        const int p = min(grp * 16 + n, P - 1);
        const bool store = h == 0 && grp * 16 + n < P;
        const int i = p / a.G, g = p - i * a.G;
        const int x = l * a.Hq + hk * a.G + g;
        const size_t qi = ((size_t)(a.q0 + i) * a.planes + x);
        const int2 * qp = reinterpret_cast<const int2 *>(q8 + qi * (NBLK * 32));
        v2i_t qa[NBLK][2];
        float qs[NBLK];
        float qsm[NBLK];
#pragma unroll
        for (int b = 0; b < NBLK; b++) {
#pragma unroll
            for (int s2 = 0; s2 < 2; s2++) { const int2 v = qp[b * 4 + s2 * 2 + h]; qa[b][s2] = v2i_t{v.x, v.y}; }
            qs[b] = qd[qi * NBLK + b];
            qsm[b] = qsum[qi * NBLK + b];
        }
        for (int cc = 0; cc < nc; cc++) {
            if (absent[cc] == 2) continue;
            if (absent[cc]) {
                if (store) {
                    float * o = part + (((size_t)i * a.planes + x) * a.C + (c0 + cc)) * 2;
                    o[0] = -INFINITY;
                    o[1] = 0.0f;
                }
                continue;
            }
            float lg[CT / 2];
#pragma unroll
            for (int tile = 0; tile < CT / 16; tile++) {
                float acc[8];
#pragma unroll
                for (int r = 0; r < 8; r++) acc[r] = 0.0f;
#pragma unroll
                for (int b = 0; b < NBLK; b++) {
                    v8i_t z = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int s2 = 0; s2 < 2; s2++) {
                        const int2 kv = *reinterpret_cast<const int2 *>(&sq[cc][(tile * 16 + n) * RS + b * 8 + s2 * 4 + h * 2]);
                        z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, v2i_t{kv.x, kv.y}, true, qa[b][s2], z, false);
                    }
                    const float4 d0 = *reinterpret_cast<const float4 *>(&sd[cc][b * CT + tile * 16 + h * 8]);
                    const float4 d1 = *reinterpret_cast<const float4 *>(&sd[cc][b * CT + tile * 16 + h * 8 + 4]);
                    const float4 m0 = *reinterpret_cast<const float4 *>(&sm[cc][b * CT + tile * 16 + h * 8]);
                    const float4 m1 = *reinterpret_cast<const float4 *>(&sm[cc][b * CT + tile * 16 + h * 8 + 4]);
                    const float dk[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
                    const float mk[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
#pragma unroll
                    for (int r = 0; r < 8; r++) acc[r] += (dk[r] * qs[b]) * (float)z[r] + mk[r] * qsm[b];
                }
#pragma unroll
                for (int r = 0; r < 8; r++) lg[tile * 8 + r] = acc[r] * scale;
            }
            float mx = lg[0];
#pragma unroll
            for (int r = 1; r < CT / 2; r++) mx = fmaxf(mx, lg[r]);
            float sum = 0.0f;
#pragma unroll
            for (int r = 0; r < CT / 2; r++) sum += exp2f(lg[r] - mx);
            const float mo = __shfl_xor(mx, 16), so = __shfl_xor(sum, 16);
            const float M = fmaxf(mx, mo);
            sum = sum * exp2f(mx - M) + so * exp2f(mo - M);
            if (store) {
                float * o = part + (((size_t)i * a.planes + x) * a.C + (c0 + cc)) * 2;
                o[0] = M;
                o[1] = sum;
            }
        }
    }
#endif
}

template <int NBLK, int CT>
static void launch_partials_paged(
        dim3 grid, int threads, cudaStream_t st, const PagedKPtrs & kp, const PartArgs & a,
        const int32_t * k2_slot, const int32_t * blks, const int8_t * q8,
        const float * qd, const float * qsum, float * part, bool wmma) {
    if (wmma) partials_paged_wmma_kernel<NBLK, CT><<<grid, threads, 0, st>>>(kp, a, k2_slot, blks, q8, qd, qsum, part);
    else      partials_paged_kernel<NBLK, CT><<<grid, threads, 0, st>>>(kp, a, k2_slot, blks, q8, qd, qsum, part);
}

static bool dispatch_partials_paged(
        int nblk, int ct, dim3 grid, int threads, cudaStream_t st, const PagedKPtrs & kp, const PartArgs & a,
        const int32_t * k2_slot, const int32_t * blks, const int8_t * q8,
        const float * qd, const float * qsum, float * part, bool wmma) {
#define KV_CASE(NB, CT) if (nblk == NB && ct == CT) { launch_partials_paged<NB, CT>(grid, threads, st, kp, a, k2_slot, blks, q8, qd, qsum, part, wmma); return true; }
    KV_CASE(8, 64) KV_CASE(8, 32) KV_CASE(8, 16) KV_CASE(4, 64) KV_CASE(4, 32) KV_CASE(4, 16) KV_CASE(2, 64) KV_CASE(2, 16)
#undef KV_CASE
    return false;
}

// per (query, plane): M = max local max over chunks that hold keys, Z = sum s * exp(m - M)
__global__ void plane_reduce_kernel(const float * __restrict__ part, int C, int planes, float * __restrict__ mz) {
    const size_t row = blockIdx.x;   // i * planes + x
    const float * r = part + row * C * 2;
    __shared__ float red[256];
    float mx = -INFINITY;
    for (int c = threadIdx.x; c < C; c += blockDim.x) if (r[2 * c + 1] > 0.0f) mx = fmaxf(mx, r[2 * c]);
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) { if ((int)threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]); __syncthreads(); }
    const float M = red[0];
    __syncthreads();
    float z = 0.0f;
    if (M != -INFINITY) for (int c = threadIdx.x; c < C; c += blockDim.x) if (r[2 * c + 1] > 0.0f) z += r[2 * c + 1] * exp2f(r[2 * c] - M);
    red[threadIdx.x] = z;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) { if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s]; __syncthreads(); }
    if (threadIdx.x == 0) { mz[row * 2] = M; mz[row * 2 + 1] = red[0]; }
}

// per (query, chunk): mean, top-kTop mean and max of the plane masses
__global__ void chunk_aggregate_kernel(const float * __restrict__ part, const float * __restrict__ mz, int C, int planes, int nq_tile,
                                       int q0, int nq_total, float * __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y;
    if (c >= C) return;
    float top[kTop];
#pragma unroll
    for (int k = 0; k < kTop; k++) top[k] = 0.0f;
    float mean = 0.0f, mxp = 0.0f;
    for (int x = 0; x < planes; x++) {
        const size_t row = (size_t)i * planes + x;
        const float M = mz[row * 2], Z = mz[row * 2 + 1];
        if (M == -INFINITY) continue;
        const float s = part[(row * C + c) * 2 + 1];
        const float m = s > 0.0f ? (s * exp2f(part[(row * C + c) * 2] - M)) / Z : 0.0f;
        mean += m / (float)planes;
        mxp = fmaxf(mxp, m);
        int lo = 0;
#pragma unroll
        for (int k = 1; k < kTop; k++) if (top[k] < top[lo]) lo = k;
#pragma unroll
        for (int k = 0; k < kTop; k++) if (k == lo) top[k] = fmaxf(top[k], m);
    }
    float ts = 0.0f;
#pragma unroll
    for (int k = 0; k < kTop; k++) ts += top[k];
    const size_t o = (size_t)(q0 + i) * C + c;
    out[o] = mean;
    out[(size_t)nq_total * C + o] = ts / (float)(planes < kTop ? planes : kTop);
    out[2 * (size_t)nq_total * C + o] = mxp;
}

// Whether the code object loaded for the current device holds the WMMA body. The arch name alone does not say: a build
// for gfx12-generic runs on a gfx1201 card with an empty partials_paged_wmma_kernel, which would launch without an error and
// leave the partials unwritten. Asked once per device; any failure means no.
bool device_code_has_wmma(int dev) {
    static std::atomic<int> known[64];   // 0 not asked, 1 yes, 2 no
    if (dev < 0 || dev >= 64) return false;
    int k = known[dev].load();
    if (k == 0) {
        int * d = nullptr, got = 0;
        k = 2;
        if (cudaMalloc(&d, sizeof(int)) == cudaSuccess) {
            wmma_compiled_kernel<<<1, 1>>>(d);
            if (cudaGetLastError() == cudaSuccess && cudaMemcpy(&got, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess && got == 1) k = 1;
            cudaFree(d);
        }
        (void)cudaGetLastError();
        known[dev].store(k);
    }
    return k == 1;
}

// the WMMA kernel exists only in the gfx1200/gfx1201 device pass (LUCE_FUSED_WMMA); the host asks the device which one to launch
bool device_has_wmma() {
#if defined(__HIP_PLATFORM_AMD__)
    int dev = 0;
    hipDeviceProp_t pr;
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&pr, dev) != hipSuccess) return false;
    return kvflash_fused_arch_has_wmma(pr.gcnArchName) && device_code_has_wmma(dev);
#else
    return false;
#endif
}

}  // namespace

KvFlashFusedWs * kvflash_fused_ws_new() { return new KvFlashFusedWs(); }
void kvflash_fused_ws_free(KvFlashFusedWs * w) {
    if (!w) return;
    if (!kvflash_fused_ws_try_drain(w)) {
        // Persistent unconfirmed device drain: intentionally leak the entire
        // workspace (including host_in/host_out staging + device buffers + stream)
        // so in-flight DMA/kernels can never touch freed host or device memory.
        return;
    }
    delete w;
}
size_t kvflash_fused_ws_bytes(const KvFlashFusedWs * w) {
    return w ? w->q8_b + w->qd_b + w->qsum_b + w->chunk_k2_b + w->chunk_blks_b +
               w->q_phys_b + w->q_dst_b + w->flat_q8_b + w->part_b + w->mz_b + w->out_b +
               w->xfer_planes_b + w->xfer_dev_b[0] + w->xfer_dev_b[1] +
               w->xfer_blks_b[0] + w->xfer_blks_b[1] : 0;
}
bool kvflash_fused_ws_drain_failed(const KvFlashFusedWs * w) {
    return w ? w->drain_failed : false;
}
bool kvflash_fused_ws_try_drain(KvFlashFusedWs * w) {
    if (!w || !w->drain_failed) return true;
    return drain_ws_stream(w);
}

bool kvflash_fused_device_shares_host_memory() {
#if defined(__HIP_PLATFORM_AMD__)
    return false;
#else
    int dev = 0, integrated = 0;
    const bool ok = cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess;
    if (!ok) (void)cudaGetLastError();
    return ok && integrated != 0;
#endif
}

void * kvflash_k2_device_alloc(size_t bytes, std::string * err) {
    if (bytes == 0) return nullptr;
    void * ptr = nullptr;
    if (!kvflash_cuda_check(cudaMalloc(&ptr, bytes), "kvflash_k2 cudaMalloc", err)) return nullptr;
    return ptr;
}

void kvflash_k2_device_free(void * ptr) {
    if (ptr) (void)cudaFree(ptr);
}

bool kvflash_k2_quantize_paged_q8(
        KvFlashFusedWs * ws, const std::vector<const uint8_t *> & pool_k, size_t pool_nb2,
        int L, int HK, int D, int ct, int block_size,
        const std::vector<int32_t> & phys_blocks, const std::vector<int32_t> & dst_k2_slots,
        void * k2_dev, std::string * err, bool * out_synced, void * fence_stream) {
    if (out_synced) *out_synced = true;
    auto fail = [&](const char * m) { if (err) *err = m; return false; };
    const int n_chunks = (int)dst_k2_slots.size();
    if (n_chunks == 0) return true;
    if (!ws || !k2_dev || L <= 0 || L > kFusedMaxLayers || HK <= 0 ||
        D <= 0 || D % 32 != 0 || ct <= 0 || block_size <= 0 || ct % block_size != 0) {
        return fail("k2_quantize_paged: invalid geometry");
    }
    if (ws->drain_failed) {
        if (out_synced) *out_synced = false;
        return fail("k2_quantize_paged: workspace poisoned by prior drain failure");
    }
    const int bpc = ct / block_size;
    if ((int)pool_k.size() != L || (int)phys_blocks.size() != n_chunks * bpc) {
        return fail("k2_quantize_paged: mismatched pool or block count");
    }
    PagedKPtrs kp{};
    for (int l = 0; l < L; ++l) kp.pool[l] = pool_k[(size_t)l];
    kp.pool_nb2 = pool_nb2;
    kp.k2_dev = nullptr;
    kp.block_size = block_size;
    kp.bpc = bpc;

    int target_dev = ws->device;
    if (target_dev < 0) {
        if (!kvflash_cuda_check(cudaGetDevice(&target_dev), "k2_quantize_paged cudaGetDevice", err)) {
            return false;
        }
    }
    ScopedCudaDevice dev_guard(target_dev);
    if (!dev_guard.ok) return fail("k2_quantize_paged: cudaSetDevice failed");
    if (!ensure_ws_stream(ws, err)) return false;
    if (!fence_onto_ws_stream(ws, target_dev, fence_stream, err)) return false;
    if (!ws->grow(ws->q_phys, ws->q_phys_b, phys_blocks.size() * sizeof(int32_t), err) ||
        !ws->grow(ws->q_dst, ws->q_dst_b, dst_k2_slots.size() * sizeof(int32_t), err)) {
        return false;
    }
    cudaStream_t st = ws->stream;
    auto drain_on_err = [&]() {
        const bool drained = drain_ws_stream(ws);
        if (out_synced) *out_synced = drained;
    };
    ws->host_q_phys = phys_blocks;
    ws->host_q_dst = dst_k2_slots;
    if (!kvflash_cuda_check(cudaMemcpyAsync(ws->q_phys, ws->host_q_phys.data(), ws->host_q_phys.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st), "k2 h2d phys", err)) {
        drain_on_err();
        return false;
    }
    if (!kvflash_cuda_check(cudaMemcpyAsync(ws->q_dst, ws->host_q_dst.data(), ws->host_q_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st), "k2 h2d dst", err)) {
        drain_on_err();
        return false;
    }
    const int nblk = D / 32;
    const int threads = std::min(256, ct * nblk);
    dim3 grid(n_chunks, HK, L);
    quantize_paged_q8_to_k2_kernel<<<grid, threads, 0, st>>>(
        kp, L, HK, nblk, ct, ws->q_phys, ws->q_dst,
        static_cast<KvFlashK2Block *>(k2_dev));
    const cudaError_t k2_err = cudaGetLastError();
    const cudaError_t sync_err = cudaStreamSynchronize(st);
    const bool drained = (sync_err == cudaSuccess) || drain_ws_stream(ws);
    if (out_synced) *out_synced = drained;
    if (!kvflash_cuda_check(k2_err, "k2 quantize launch", err)) {
        (void)cudaGetLastError();
        return false;
    }
    if (!kvflash_cuda_check(sync_err, "k2 quantize sync", err)) {
        return false;
    }
    return true;
}

bool kvflash_k2_quantize_flat_q8(
        KvFlashFusedWs * ws, int L, int HK, int D, int ct,
        const std::vector<const uint8_t *> & host_q8_k,
        const std::vector<int32_t> & dst_k2_slots,
        void * k2_dev, std::string * err, bool * out_synced) {
    if (out_synced) *out_synced = true;
    auto fail = [&](const char * m) { if (err) *err = m; return false; };
    const size_t n_chunks = dst_k2_slots.size();
    if (n_chunks == 0) return true;
    if (!ws || !k2_dev || host_q8_k.size() != n_chunks ||
        L <= 0 || L > kFusedMaxLayers || HK <= 0 || D <= 0 || D % 32 != 0 || ct <= 0) {
        return fail("k2_quantize_flat: invalid geometry");
    }
    if (ws->drain_failed) {
        if (out_synced) *out_synced = false;
        return fail("k2_quantize_flat: workspace poisoned by prior drain failure");
    }
    for (size_t i = 0; i < n_chunks; ++i) {
        if (!host_q8_k[i] || dst_k2_slots[i] < 0) {
            return fail("k2_quantize_flat: null host pointer or invalid dst slot");
        }
    }
    const int nblk = D / 32;
    const int total_blks = ct * nblk;
    const size_t chunk_q8_bytes = (size_t)L * (size_t)HK * (size_t)total_blks * 34;
    constexpr size_t kMaxStageBytes = 36ULL << 20;
    if (chunk_q8_bytes == 0 || chunk_q8_bytes > kMaxStageBytes) {
        return fail("k2_quantize_flat: chunk exceeds 36 MiB staging cap");
    }
    const size_t batch_cap = std::min<size_t>(
        n_chunks, std::min<size_t>(32, kMaxStageBytes / chunk_q8_bytes));

    try {
        ws->host_in.resize(batch_cap * chunk_q8_bytes);
        ws->host_q_dst.resize(batch_cap);
    } catch (const std::bad_alloc &) {
        // Avoid allocating into `*err` under host OOM so caller always recycles reserved slots.
        return false;
    }
    if (!ensure_ws_stream(ws, err)) return false;
    if (!ws->grow(ws->flat_q8, ws->flat_q8_b, batch_cap * chunk_q8_bytes, err) ||
        !ws->grow(ws->q_dst, ws->q_dst_b, batch_cap * sizeof(int32_t), err)) {
        return false;
    }
    cudaStream_t st = ws->stream;
    auto drain_on_err = [&]() {
        const bool drained = drain_ws_stream(ws);
        if (out_synced) *out_synced = drained;
    };

    const int threads = std::min(256, total_blks);
    for (size_t b0 = 0; b0 < n_chunks; b0 += batch_cap) {
        const size_t bn = std::min(batch_cap, n_chunks - b0);
        for (size_t i = 0; i < bn; ++i) {
            std::memcpy(ws->host_in.data() + i * chunk_q8_bytes,
                        host_q8_k[b0 + i], chunk_q8_bytes);
            ws->host_q_dst[i] = dst_k2_slots[b0 + i];
        }
        if (!kvflash_cuda_check(cudaMemcpyAsync(ws->flat_q8, ws->host_in.data(), bn * chunk_q8_bytes,
                                cudaMemcpyHostToDevice, st), "k2 flat h2d q8", err) ||
            !kvflash_cuda_check(cudaMemcpyAsync(ws->q_dst, ws->host_q_dst.data(), bn * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st), "k2 flat h2d dst", err)) {
            drain_on_err();
            return false;
        }
        dim3 grid((unsigned int)bn, (unsigned int)HK, (unsigned int)L);
        quantize_flat_q8_to_k2_kernel<<<grid, threads, 0, st>>>(
            ws->flat_q8, L, HK, total_blks, ws->q_dst,
            static_cast<KvFlashK2Block *>(k2_dev));
        const cudaError_t k2_err = cudaGetLastError();
        const cudaError_t sync_err = cudaStreamSynchronize(st);
        const bool drained = (sync_err == cudaSuccess) || drain_ws_stream(ws);
        if (out_synced) *out_synced = drained;
        if (!kvflash_cuda_check(k2_err, "k2 flat quantize launch", err)) {
            (void)cudaGetLastError();
            return false;
        }
        if (!kvflash_cuda_check(sync_err, "k2 flat quantize sync", err)) {
            return false;
        }
    }
    return true;
}

bool kvflash_fused_run_paged(
        KvFlashFusedWs * ws, const KvFlashFusedGeom & g, const KvFlashFusedPagedK & k,
        const int8_t * q8, const float * qd, const float * qsum,
        size_t max_partial_bytes, float * out_mean, float * out_top, float * out_max,
        KvFlashFusedTiming * tm, std::string * err) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto fail = [&](const char * m) { if (err) *err = m; return false; };
    const int nblk = g.D / 32, G = g.Hq / std::max(g.HK, 1), planes = g.L * g.Hq;
    if (!ws || g.L <= 0 || g.L > kFusedMaxLayers || g.HK <= 0 || g.Hq % g.HK || g.D % 32 || nblk > 8 ||
        g.ct <= 0 || g.C <= 0 || g.nq <= 0 || k.block_size <= 0 || g.ct % k.block_size != 0) {
        return fail("fused paged kernel: unsupported geometry");
    }
    if (ws->drain_failed) {
        return fail("fused paged kernel: workspace poisoned by prior drain failure");
    }
    const int bpc = g.ct / k.block_size;
    if ((int)k.pool.size() != g.L || (int)k.chunk_k2_slot.size() != g.C ||
        (int)k.chunk_blocks.size() != g.C * bpc) {
        return fail("fused paged kernel: bad K sources");
    }
    const bool has_overflow = !k.overflow_chunks.empty();
    if (has_overflow && (k.overflow_host_q8.size() != k.overflow_chunks.size() ||
                         k.overflow_scratch_slots.empty() || !k.k2_dev_mut)) {
        return fail("fused paged kernel: invalid overflow streaming config");
    }
    bool any_k2 = has_overflow;
    for (int32_t s : k.chunk_k2_slot) any_k2 |= (s >= 0);
    if (any_k2 && !k.k2_dev) return fail("fused paged kernel: K2 archive missing");

    PagedKPtrs kp{};
    for (int l = 0; l < g.L; ++l) kp.pool[l] = k.pool[(size_t)l];
    kp.pool_nb2 = k.pool_nb2;
    kp.k2_dev = static_cast<const KvFlashK2Block *>(k.k2_dev);
    kp.block_size = k.block_size;
    kp.bpc = bpc;

    const bool wmma = g.impl == 2 || (g.impl == 0 && device_has_wmma());
    if (wmma && !device_has_wmma()) return fail("fused paged kernel: int8 WMMA needs gfx12");
    const size_t per_q = (size_t)planes * g.C * 2 * sizeof(float);
    int tile = (int)std::min<size_t>((size_t)g.nq, std::max<size_t>(max_partial_bytes / per_q, 1));
    if (tile < g.nq && tile > 8) tile -= tile % 8;
    if (!ensure_ws_stream(ws, err)) return false;
    if (!ws->grow(ws->q8, ws->q8_b, (size_t)g.nq * planes * g.D, err) ||
        !ws->grow(ws->qd, ws->qd_b, (size_t)g.nq * planes * nblk * sizeof(float), err) ||
        !ws->grow(ws->qsum, ws->qsum_b, (size_t)g.nq * planes * nblk * sizeof(float), err) ||
        !ws->grow(ws->chunk_k2, ws->chunk_k2_b, (size_t)g.C * sizeof(int32_t), err) ||
        !ws->grow(ws->chunk_blks, ws->chunk_blks_b, (size_t)g.C * bpc * sizeof(int32_t), err) ||
        !ws->grow(ws->part, ws->part_b, (size_t)tile * per_q, err) ||
        !ws->grow(ws->mz, ws->mz_b, (size_t)tile * planes * 2 * sizeof(float), err) ||
        !ws->grow(ws->out, ws->out_b, (size_t)3 * g.nq * g.C * sizeof(float), err)) {
        return false;
    }

    if (has_overflow) {
        for (size_t idx = 0; idx < k.overflow_chunks.size(); ++idx) {
            if (!k.overflow_host_q8[idx]) {
                return fail("fused paged kernel: null overflow host Q8_0 pointer");
            }
            if (k.overflow_chunks[idx] < 0 || k.overflow_chunks[idx] >= g.C) {
                return fail("fused paged kernel: overflow chunk index out of range");
            }
        }
        ws->host_batch_k2.assign((size_t)g.C, -2);
    }

    cudaStream_t st = ws->stream;
    auto drain_fail = [&](const char * m) {
        (void)drain_ws_stream(ws);
        if (m && err && err->empty()) *err = m;
        return false;
    };
    const auto t0 = clk::now();
    const size_t q8_elems = (size_t)g.nq * planes * g.D;
    const size_t qd_elems = (size_t)g.nq * planes * nblk;
    ws->host_q8.assign(q8, q8 + q8_elems);
    ws->host_qd.assign(qd, qd + qd_elems);
    ws->host_qsum.assign(qsum, qsum + qd_elems);
    ws->host_chunk_k2 = k.chunk_k2_slot;
    ws->host_chunk_blks = k.chunk_blocks;
    if (!kvflash_cuda_check(cudaMemcpyAsync(ws->q8, ws->host_q8.data(), q8_elems, cudaMemcpyHostToDevice, st), "h2d q8", err) ||
        !kvflash_cuda_check(cudaMemcpyAsync(ws->qd, ws->host_qd.data(), qd_elems * sizeof(float), cudaMemcpyHostToDevice, st), "h2d qd", err) ||
        !kvflash_cuda_check(cudaMemcpyAsync(ws->qsum, ws->host_qsum.data(), qd_elems * sizeof(float), cudaMemcpyHostToDevice, st), "h2d qsum", err) ||
        !kvflash_cuda_check(cudaMemcpyAsync(ws->chunk_k2, ws->host_chunk_k2.data(), (size_t)g.C * sizeof(int32_t), cudaMemcpyHostToDevice, st), "h2d k2_slot", err) ||
        !kvflash_cuda_check(cudaMemcpyAsync(ws->chunk_blks, ws->host_chunk_blks.data(), (size_t)g.C * bpc * sizeof(int32_t), cudaMemcpyHostToDevice, st), "h2d chunk_blks", err) ||
        (tm && !kvflash_cuda_check(cudaStreamSynchronize(st), "sync up", err))) {
        return drain_fail(nullptr);
    }
    const double t_up = ms(t0, clk::now());
    double t_kernel = 0, t_reduce = 0;
    int tiles = 0;
    for (int q0 = 0; q0 < g.nq; q0 += tile, tiles++) {
        const int nqt = std::min(tile, g.nq - q0);
        PartArgs a{g.L, g.HK, g.Hq, G, g.D, nblk, g.ct, g.C, nqt, q0, planes};
        const int P = nqt * G;
        const int threads = wmma ? std::min(12, (P + 15) / 16) * 32 : std::min(256, (P + 31) / 32 * 32);
        const auto ta = clk::now();
        dim3 grid((g.C + kCpb - 1) / kCpb, g.HK, g.L);
        if (has_overflow && tiles > 0) {
            if (!kvflash_cuda_check(cudaMemcpyAsync(ws->chunk_k2, ws->host_chunk_k2.data(), (size_t)g.C * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st), "h2d base k2_slot", err)) {
                return drain_fail(nullptr);
            }
        }
        if (!dispatch_partials_paged(nblk, g.ct, grid, threads, st, kp, a,
                                     ws->chunk_k2, ws->chunk_blks, ws->q8, ws->qd, ws->qsum, ws->part, wmma)) {
            return drain_fail("fused paged kernel: unsupported (D, chunk tokens)");
        }
        if (has_overflow) {
            const size_t bcap = k.overflow_scratch_slots.size();
            std::vector<const uint8_t *> ov_q8;
            std::vector<int32_t> ov_dst;
            ov_q8.reserve(bcap);
            ov_dst.reserve(bcap);
            for (size_t b0 = 0; b0 < k.overflow_chunks.size(); b0 += bcap) {
                const size_t b1 = std::min(k.overflow_chunks.size(), b0 + bcap);
                std::fill(ws->host_batch_k2.begin(), ws->host_batch_k2.end(), -2);
                ov_q8.clear();
                ov_dst.clear();
                for (size_t j = b0; j < b1; ++j) {
                    const size_t local = j - b0;
                    const int32_t c_idx = k.overflow_chunks[j];
                    const int32_t dst_slot = k.overflow_scratch_slots[local];
                    if (dst_slot < 0) {
                        return drain_fail("fused paged kernel: overflow scratch slot out of range");
                    }
                    ov_q8.push_back(k.overflow_host_q8[j]);
                    ov_dst.push_back(dst_slot);
                    ws->host_batch_k2[(size_t)c_idx] = dst_slot;
                }
                if (!kvflash_k2_quantize_flat_q8(
                        ws, g.L, g.HK, g.D, g.ct, ov_q8, ov_dst,
                        k.k2_dev_mut, err)) {
                    return drain_fail(nullptr);
                }
                if (!kvflash_cuda_check(cudaMemcpyAsync(ws->chunk_k2, ws->host_batch_k2.data(), (size_t)g.C * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st), "h2d ov k2_slot", err)) {
                    return drain_fail(nullptr);
                }
                if (!dispatch_partials_paged(nblk, g.ct, grid, threads, st, kp, a,
                                             ws->chunk_k2, ws->chunk_blks, ws->q8, ws->qd, ws->qsum, ws->part, wmma)) {
                    return drain_fail("fused paged kernel: unsupported (D, chunk tokens)");
                }
                // Sync before reusing batch_k2_slot / scratch device slots on the next batch.
                const cudaError_t ov_le = cudaGetLastError();
                const cudaError_t ov_se = cudaStreamSynchronize(st);
                if (!kvflash_cuda_check(ov_le, "partials paged ov launch", err) ||
                    !kvflash_cuda_check(ov_se, "partials paged ov sync", err)) {
                    return drain_fail(nullptr);
                }
            }
        }
        const cudaError_t part_le = cudaGetLastError();
        const cudaError_t part_se = tm ? cudaStreamSynchronize(st) : cudaSuccess;
        if (!kvflash_cuda_check(part_le, "partials paged launch", err) ||
            !kvflash_cuda_check(part_se, "partials paged", err)) {
            return drain_fail(nullptr);
        }
        const auto tb = clk::now();
        plane_reduce_kernel<<<nqt * planes, 256, 0, st>>>(ws->part, g.C, planes, ws->mz);
        dim3 g2((g.C + 127) / 128, nqt);
        chunk_aggregate_kernel<<<g2, 128, 0, st>>>(ws->part, ws->mz, g.C, planes, nqt, q0, g.nq, ws->out);
        const cudaError_t red_le = cudaGetLastError();
        const cudaError_t red_se = tm ? cudaStreamSynchronize(st) : cudaSuccess;
        if (!kvflash_cuda_check(red_le, "reduce launch", err) ||
            !kvflash_cuda_check(red_se, "reduce", err)) {
            return drain_fail(nullptr);
        }
        t_kernel += ms(ta, tb); t_reduce += ms(tb, clk::now());
    }
    const auto td = clk::now();
    const size_t n_elems = (size_t)g.nq * (size_t)g.C;
    const size_t nb = n_elems * sizeof(float);
    ws->host_out.resize(3 * n_elems);
    // Copy D2H into ws-owned staging and only copy to caller buffers after
    // stream sync succeeds so a failed sync can never leave DMA targeting freed caller memory.
    if (!kvflash_cuda_check(cudaMemcpyAsync(ws->host_out.data(), ws->out, 3 * nb, cudaMemcpyDeviceToHost, st), "d2h", err) ||
        !kvflash_cuda_check(cudaStreamSynchronize(st), "sync down", err)) {
        return drain_fail(nullptr);
    }
    std::memcpy(out_mean, ws->host_out.data(), nb);
    std::memcpy(out_top,  ws->host_out.data() + n_elems, nb);
    std::memcpy(out_max,  ws->host_out.data() + 2 * n_elems, nb);
    if (tm) {
        tm->up_ms = t_up; tm->kernel_ms = t_kernel; tm->reduce_ms = t_reduce; tm->down_ms = ms(td, clk::now());
        tm->partial_bytes = (size_t)tile * per_q; tm->tiles = tiles;
    }
    return true;
}

#if defined(__HIP_PLATFORM_AMD__) && defined(__linux__)
namespace {
size_t halo_page_round(size_t bytes) {
    static const size_t page_sz = []() -> size_t {
        const long ps = sysconf(_SC_PAGESIZE);
        return ps > 0 ? static_cast<size_t>(ps) : size_t(4096);
    }();
    if (bytes == 0 || bytes > std::numeric_limits<size_t>::max() - (page_sz - 1)) return 0;
    return (bytes + page_sz - 1) & ~(page_sz - 1);
}
}  // namespace
#endif

uint8_t * kvflash_halo_host_alloc(size_t bytes, const uint8_t ** out_halo_dev_ptr) {
    if (out_halo_dev_ptr) *out_halo_dev_ptr = nullptr;
#if defined(__HIP_PLATFORM_AMD__)
    if (bytes == 0) return nullptr;
    const int halo_dev = ggml_backend_cuda_halo_device();
    if (halo_dev < 0) return nullptr;
    ScopedCudaDevice dev_guard(halo_dev);
    if (!dev_guard.ok) return nullptr;
    void * hptr = nullptr;
    void * dptr = nullptr;
#if defined(__linux__)
    // Use anonymous 4 KiB pages + hipHostRegister (KFD USERPTR) instead of
    // hipHostMalloc so amdgpu ttm_pool_alloc never stalls on order=9 (2 MiB)
    // direct compaction when model files occupy Linux page cache.
    const size_t alloc_bytes = halo_page_round(bytes);
    if (alloc_bytes == 0) return nullptr;
    hptr = mmap(nullptr, alloc_bytes, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (hptr == MAP_FAILED) return nullptr;
    (void)madvise(hptr, alloc_bytes, MADV_NOHUGEPAGE);
    hipError_t err = hipHostRegister(
        hptr, alloc_bytes, hipHostRegisterMapped | hipHostRegisterPortable);
    if (err != hipSuccess) {
        (void)munmap(hptr, alloc_bytes);
        if (err == hipErrorOutOfMemory || err == hipErrorMemoryAllocation) (void)hipGetLastError();
        return nullptr;
    }
    err = hipHostGetDevicePointer(&dptr, hptr, 0);
    if (err != hipSuccess) {
        (void)hipHostUnregister(hptr);
        (void)munmap(hptr, alloc_bytes);
        (void)hipGetLastError();
        return nullptr;
    }
#else
    hipError_t err = hipHostMalloc(&hptr, bytes, hipHostMallocMapped);
    if (err != hipSuccess) {
        // ROCm 7 preserves thread-local sticky errors across successful calls; consume expected OOM.
        if (err == hipErrorOutOfMemory || err == hipErrorMemoryAllocation) (void)hipGetLastError();
        return nullptr;
    }
    err = hipHostGetDevicePointer(&dptr, hptr, 0);
    if (err != hipSuccess) {
        (void)hipHostFree(hptr);
        (void)hipGetLastError();
        return nullptr;
    }
#endif
    if (out_halo_dev_ptr) *out_halo_dev_ptr = static_cast<const uint8_t *>(dptr);
    return static_cast<uint8_t *>(hptr);
#else
    (void)bytes;
    return nullptr;
#endif
}

void kvflash_halo_host_free(uint8_t * ptr, size_t bytes) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__linux__)
    if (!ptr) return;
    (void)hipHostUnregister(ptr);
    const size_t alloc_bytes = halo_page_round(bytes);
    if (alloc_bytes > 0) (void)munmap(ptr, alloc_bytes);
#elif defined(__HIP_PLATFORM_AMD__)
    (void)bytes;
    if (ptr) (void)hipHostFree(ptr);
#else
    (void)ptr;
    (void)bytes;
#endif
}

template <int D>
static bool dcbox_cpu_flat_impl(
        int L, int HK, const std::vector<const uint8_t *> & host_q8_k,
        const std::vector<const uint8_t *> & host_q8_v,
        const std::vector<int32_t> & dst_slots, void * dcbox_host, std::string * err) {
    using Traits = DcBoxTraits<D>;
    auto fail = [&](const char * m) { if (err) *err = m; return false; };
    const size_t n = dst_slots.size();
    const size_t cbytes = kvflash_dcbox256_chunk_bytes(L, HK, D);
    uint8_t * dst_base = static_cast<uint8_t *>(dcbox_host);
    for (size_t ci = 0; ci < n; ++ci) {
        auto * planes = reinterpret_cast<typename Traits::Plane *>(dst_base + (size_t)dst_slots[ci] * cbytes);
        for (int p = 0; p < L * HK; ++p) {
            const uint8_t * kp = host_q8_k[ci] + (size_t)p * kDcCt * Traits::kRowBytes;
            const uint8_t * vp = host_q8_v[ci] + (size_t)p * kDcCt * Traits::kRowBytes;
            for (int blk = 0; blk < Traits::kBlks; ++blk) {
                float vsum[32] = {};
                for (int b = 0; b < kDcBoxes; ++b) {
                    float kmin[32], kmax[32], amax = 0.0f;
                    for (int j = 0; j < 32; ++j) { kmin[j] = INFINITY; kmax[j] = -INFINITY; }
                    for (int lt = 0; lt < kDcB; ++lt) {
                        const size_t off = (size_t)(b * kDcB + lt) * Traits::kRowBytes + blk * 34;
                        for (int j = 0; j < 32; ++j) {
                            float kv = 0.0f, vv = 0.0f;
                            if (!dcbox_q8_val(kp + off, j, kv) || !dcbox_q8_val(vp + off, j, vv)) return fail("dcbox_flat: nonfinite K/V");
                            kmin[j] = std::min(kmin[j], kv); kmax[j] = std::max(kmax[j], kv);
                            amax = std::max(amax, std::max(std::fabs(kmin[j]), std::fabs(kmax[j])));
                            vsum[j] += vv;
                        }
                    }
                    uint16_t dh = 0u;
                    if (!dcbox_outward_d_h(amax, dh)) return fail("dcbox_flat: K out of range");
                    const float dv = dcbox_f16_to_f32(dh);
                    planes[p].boxes[b].d[blk] = dh;
                    for (int j = 0; j < 32; ++j) {
                        if (!dcbox_pack_mm(kmin[j], kmax[j], dv, planes[p].boxes[b].min_max[blk * 32 + j])) return fail("dcbox_flat: box bound violation");
                    }
                }
                float vamax = 0.0f, mv[32];
                for (int j = 0; j < 32; ++j) {
                    mv[j] = vsum[j] * (1.0f / (float)kDcCt);
                    if (!std::isfinite(mv[j])) return fail("dcbox_flat: nonfinite mean_v");
                    vamax = std::max(vamax, std::fabs(mv[j]));
                }
                uint16_t vdh = 0u; float vdv = 0.0f;
                if (!dcbox_v_scale(vamax, vdh, vdv)) return fail("dcbox_flat: mean_v out of range");
                planes[p].mean_v[blk].d = vdh;
                for (int j = 0; j < 32; ++j) planes[p].mean_v[blk].qs[j] = dcbox_v_q(mv[j], vdv);
            }
            Traits::zero_pad(&planes[p]);
        }
    }
    return true;
}

bool kvflash_dcbox256_quantize_paged_q8(
        KvFlashFusedWs * ws, const std::vector<const uint8_t *> & pool_k,
        const std::vector<const uint8_t *> & pool_v, size_t pool_nb2,
        int L, int HK, int ct, int block_size,
        const std::vector<int32_t> & phys_blocks, const std::vector<int32_t> & dst_slots,
        void * dcbox_host, std::string * err, bool * out_synced, void * fence_stream, int head_dim) {
    if (out_synced) *out_synced = true;
    auto fail = [&](const char * m) { if (err) *err = m; return false; };
    if ((head_dim != 128 && head_dim != 256) || ct != kDcCt || block_size != kDcB || L <= 0 || L > kFusedMaxLayers || HK <= 0 ||
        (int)pool_k.size() != L || (int)pool_v.size() != L || phys_blocks.size() != dst_slots.size() * kDcBoxes) {
        return fail("dcbox_paged: unsupported geometry");
    }
    DcBoxPagedPtrs pp{}; pp.nb2 = pool_nb2;
    for (int l = 0; l < L; ++l) {
        if (!pool_k[(size_t)l] || !pool_v[(size_t)l]) return fail("dcbox_paged: null pool tensor");
        pp.k[l] = pool_k[(size_t)l]; pp.v[l] = pool_v[(size_t)l];
    }
    for (int32_t pb : phys_blocks) if (pb < 0) return fail("dcbox_paged: evicted physical block");
    return dcbox_gpu_impl(ws, true, pp, &phys_blocks, nullptr, nullptr, L, HK, head_dim, dst_slots, dcbox_host, err, out_synced, fence_stream);
}

bool kvflash_dcbox256_quantize_flat_q8(
        KvFlashFusedWs * ws, int L, int HK, int ct,
        const std::vector<const uint8_t *> & host_q8_k, const std::vector<const uint8_t *> & host_q8_v,
        const std::vector<int32_t> & dst_slots, void * dcbox_host, std::string * err, bool * out_synced, int head_dim) {
    if (out_synced) *out_synced = true;
    auto fail = [&](const char * m) { if (err) *err = m; return false; };
    const size_t n = dst_slots.size();
    if ((head_dim != 128 && head_dim != 256) || ct != kDcCt || L <= 0 || L > kFusedMaxLayers || HK <= 0 ||
        host_q8_k.size() != n || host_q8_v.size() != n) {
        return fail("dcbox_flat: unsupported geometry");
    }
    for (size_t i = 0; i < n; ++i) {
        if (!host_q8_k[i] || !host_q8_v[i] || dst_slots[i] < 0) return fail("dcbox_flat: null ptr or negative slot");
    }
    if (ws) {
        DcBoxPagedPtrs pp{};
        return dcbox_gpu_impl(ws, false, pp, nullptr, &host_q8_k, &host_q8_v, L, HK, head_dim, dst_slots, dcbox_host, err, out_synced, nullptr);
    }
    if (n > 0 && !dcbox_host) return fail("dcbox_flat: null dcbox_host");
    return head_dim == 128
        ? dcbox_cpu_flat_impl<128>(L, HK, host_q8_k, host_q8_v, dst_slots, dcbox_host, err)
        : dcbox_cpu_flat_impl<256>(L, HK, host_q8_k, host_q8_v, dst_slots, dcbox_host, err);
}

}  // namespace luce::common

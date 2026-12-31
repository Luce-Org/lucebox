#pragma once
// Secondary HIP device: DC-Box cert + 64-entry min-heap + cumulant BG + exact Q8_0 Zoom (D in {128, 256}, GQA 1..16).
#include "ggml-cuda.h"

struct HaloLayerDispatch {
    bool active = false;
    int32_t active_row_begin = 0, active_row_end = 0;
    int32_t lyr = 0, ev_idx = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, n_active = 0, row_cap = 0, n_bulk = 0, n_exact = 0;
    int32_t total_chunks = 0, chunk_cap = 0, n_slots = 0;
    size_t output_rows = 0, k_plane_off = 0, v_plane_off = 0, plane_stride = 0, score_scratch_b = 0;
    float epsilon = 0.0f;
    uint64_t step_id = 0;
    void * dev0_zoom_acc = nullptr, * dev0_bg_acc = nullptr;
    void * dev0_zoom_meta = nullptr, * dev0_bg_meta = nullptr;
    void * dev0_hot_meta = nullptr, * host_hot_meta = nullptr;
    bool direct_hot_meta = false;
};

#if defined(GGML_USE_HIP)

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

// Mapping and execution must select the same device, even with multiple APUs.
extern "C" int ggml_backend_cuda_halo_device(void) {
    static const int worker = [] {
        int n = 0; if (hipGetDeviceCount(&n) != hipSuccess) return -1;
        for (int d = 1; d < n; ++d) { hipDeviceProp_t prop{}; if (hipGetDeviceProperties(&prop, d) == hipSuccess && prop.integrated) return d; }
        return -1;
    }();
    return worker;
}

namespace {

static thread_local const ggml_halo_split_attn_desc * g_halo_split_attn_desc = nullptr;

static constexpr int HALO_C_TOK = 64, HALO_HEAP_CAP = 64, HALO_ZOOM_SPLIT = 16;
static constexpr int HALO_BULK_BATCH = 128, HALO_BITMASK_WORDS = 2048, HALO_BITMASK_CHUNKS = HALO_BITMASK_WORDS * 32;
static constexpr int HALO_EVENT_RING = 32, HALO_BULK_TILE = 16, HALO_BULK_K = 16, HALO_MAX_EXT_BINDINGS = 12;
static constexpr float HALO_BOX_EPS = 9.5367431640625e-7f; // 2^-20 (>= gamma_9 + gamma_5)
static constexpr float HALO_LN2 = 0.69314718055994530942f;
static constexpr float HALO_NEG_SENTINEL = -FLT_MAX * 0.5f;

template <int D> struct HaloDcWire;
template <> struct HaloDcWire<128> { using Type = DcBoxChunkPlane128; };
template <> struct HaloDcWire<256> { using Type = DcBoxChunkPlane; };

static_assert(sizeof(DcBoxChunkPlane128) == 688 && sizeof(DcBoxChunkPlane128) % 16 == 0, "DcBoxChunkPlane128 must be 16B aligned");
static_assert(sizeof(DcBoxChunkPlane) == 1360 && sizeof(DcBoxChunkPlane) % 16 == 0, "DcBoxChunkPlane must be 16B aligned");

// F[j] = ceil_f32(log2(1 + 2^(-j/4))), j=0..96; convex decreasing chord table.
static constexpr float HALO_LSE2_TAB[97] = {
    1.0f,0.880408466f,0.771553338f,0.673197806f,0.584962547f,0.506346285f,0.436751813f,0.37551412f,0.321928114f,0.275274247f,0.234840587f,0.199940398f,0.169925004f,0.144192666f,0.122193418f,0.103431098f,0.0874628425f,0.0738970339f,0.0623900145f,0.0526422597f,
    0.0443941206f,0.0374216028f,0.0315322429f,0.0265612248f,0.0223678146f,0.0188321322f,0.0158522688f,0.0133417379f,0.0112272557f,0.00944679417f,0.00794790685f,0.00668629166f,0.00562454946f,0.00473112892f,0.00397942681f,0.0033470192f,0.00281501561f,0.00236750394f,0.00199108548f,0.00167448027f,
    0.00140819442f,0.00118423766f,0.000995886163f,0.000837483094f,0.000704269041f,0.000592240307f,0.000498028996f,0.000418802316f,0.000352177507f,0.000296150538f,0.000249036006f,0.00020941635f,0.000176099493f,0.000148082865f,0.000124523373f,0.000104711973f,8.80524312e-05f,7.40433388e-05f,6.22630323e-05f,5.23569361e-05f,
    4.40268886e-05f,3.70221424e-05f,3.11318508e-05f,2.61787063e-05f,2.20136117e-05f,1.85111894e-05f,1.55660091e-05f,1.30894123e-05f,1.10068477e-05f,9.25562472e-06f,7.78302547e-06f,6.54472115e-06f,5.50343475e-06f,4.62781964e-06f,3.89151819e-06f,3.27236421e-06f,2.75171988e-06f,2.31391186e-06f,1.94576046e-06f,1.63618301e-06f,
    1.37586062e-06f,1.15695639e-06f,9.72880571e-07f,8.18091792e-07f,6.87930481e-07f,5.78478307e-07f,4.86440342e-07f,4.09045953e-07f,3.43965269e-07f,2.89239182e-07f,2.432202e-07f,2.04522991e-07f,1.71982649e-07f,1.44619591e-07f,1.216101e-07f,1.02261495e-07f,8.59913243e-08f
};

static __host__ __device__ __forceinline__ size_t halo_align16(size_t n) { return (n + 15u) & ~size_t(15u); }
static __device__ __forceinline__ int halo_s4(uint8_t nib) { return (nib & 8u) ? ((int)nib - 16) : (int)nib; }
static __device__ __forceinline__ int32_t halo_abs_i8x4(int32_t x) {
    const uint32_t m = ((uint32_t)x & 0x80808080u) >> 7, mask = m * 0xFFu;
    return (int32_t)(((uint32_t)x ^ mask) + m);
}
static __device__ __forceinline__ void halo_q2_split_u8x4(int32_t x, uint32_t & lo, uint32_t & hi) {
    lo = 0u; hi = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { const int v = (int)(int8_t)(x >> (j * 8)), sq = v * v; lo |= (uint32_t)(sq & 0xFF) << (j * 8); hi |= (uint32_t)((sq >> 8) & 0xFF) << (j * 8); }
}
static __device__ __forceinline__ int32_t halo_udot4(uint32_t a, uint32_t b, int32_t c) {
#if defined(RDNA3) || defined(RDNA4)
    return __builtin_amdgcn_sudot4(false, (int32_t)a, false, (int32_t)b, c, false);
#else
    #pragma unroll
    for (int j = 0; j < 4; ++j) c += (int)((a >> (j * 8)) & 0xFFu) * (int)((b >> (j * 8)) & 0xFFu);
    return c;
#endif
}

static __device__ __forceinline__ float halo_fp16_to_f32(ggml_fp16_t h) { half hv; memcpy(&hv, &h, sizeof(hv)); return __half2float(hv); }
static __device__ __forceinline__ float halo_clamp_v_f16(float x) { return fmaxf(-65504.0f, fminf(65504.0f, x)); }
static __device__ __forceinline__ ggml_fp16_t halo_f32_to_fp16(float x) {
    if (isfinite(x)) x = fmaxf(-65504.0f, fminf(65504.0f, x));
    half hv = __float2half(x); ggml_fp16_t h; memcpy(&h, &hv, sizeof(h)); return h;
}
static __device__ __forceinline__ float halo_up_f32(float x) { return !isfinite(x) ? x : (x == 0.0f ? __uint_as_float(1u) : __uint_as_float(__float_as_uint(x) + (x > 0.0f ? 1u : uint32_t(-1)))); }
static __device__ __forceinline__ float halo_down_f32(float x) { return !isfinite(x) ? x : (x == 0.0f ? __uint_as_float(0x80000001u) : __uint_as_float(__float_as_uint(x) + (x > 0.0f ? uint32_t(-1) : 1u))); }
static __device__ __forceinline__ float halo_lse2_up_pair(float a, float b) {
    if (a <= HALO_NEG_SENTINEL) return b;
    if (b <= HALO_NEG_SENTINEL) return a;
    const float m = fmaxf(a, b), d = fminf(24.0f, fmaxf(0.0f, halo_down_f32(m - fminf(a, b))));
    const float s = 4.0f * d; const int idx = min(95, (int)s); const float t = s - (float)idx;
    return halo_up_f32(m + halo_up_f32(halo_up_f32(HALO_LSE2_TAB[idx] * halo_up_f32(1.0f - t)) +
                                       halo_up_f32(HALO_LSE2_TAB[idx + 1] * t)));
}
static __device__ __forceinline__ float halo_log2_down_f32(float x) { int e_f = 0; const float m_f = frexpf(x, &e_f); return halo_down_f32((float)(e_f - 1) + (2.0f * m_f - 1.0f)); }
struct HaloGroupItem { float g_score, g_bup; int32_t flat_idx, log_id; };
static __device__ __forceinline__ bool halo_group_better(const HaloGroupItem & a, const HaloGroupItem & b) {
    if ((a.flat_idx >= 0) != (b.flat_idx >= 0)) return a.flat_idx >= 0;
    return a.g_score != b.g_score ? a.g_score > b.g_score : (a.g_bup != b.g_bup ? a.g_bup > b.g_bup : a.log_id < b.log_id);
}

// Reduces all n_partitions hot partial_meta entries on dev0 into base-2 (m_H, l_H) at local_row * n_head + hq.
__global__ void halo_reduce_hot_meta_kernel(
    const float2 * __restrict__ partial_meta, int n_head, int n_rows, int n_partitions,
    int active_row_begin, int n_active, float2 * __restrict__ hot_meta
) {
    const int hq = blockIdx.x, local_row = blockIdx.y, lane = threadIdx.x;
    if (local_row >= n_active) return;
    const int64_t p_base = ((int64_t)hq * n_rows + (active_row_begin + local_row)) * n_partitions;
    float m = -FLT_MAX, l = 0.0f;
    for (int p = lane; p < n_partitions; p += 32) { const float2 pm = partial_meta[p_base + p]; if (pm.y > 0.0f && isfinite(pm.x) && isfinite(pm.y)) m = fmaxf(m, pm.x); }
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
    if (m > HALO_NEG_SENTINEL) {
        for (int p = lane; p < n_partitions; p += 32) { const float2 pm = partial_meta[p_base + p]; if (pm.y > 0.0f && isfinite(pm.x) && isfinite(pm.y)) l += exp2f(pm.x - m) * pm.y; }
        for (int off = 16; off > 0; off >>= 1) l += __shfl_xor(l, off, 32);
    }
    if (lane == 0) {
        hot_meta[(size_t)local_row * n_head + hq] = (m > HALO_NEG_SENTINEL && l > 0.0f && isfinite(m) && isfinite(l)) ? make_float2(m, l) : make_float2(-FLT_MAX, 0.0f);
    }
}

// Packs strided or contiguous Q via alignas(16) LDS into 18 coalesced uint4 stores. Grid: (n_heads, n_active), Block: (D).
template <int D>
__global__ void halo_pack_q_kernel(
    const float * __restrict__ Q_f32, size_t q_nb1_f32, size_t q_nb2_f32, int active_row_begin, int n_active,
    float kq_scale_log2, HaloPackedQ * __restrict__ out_packed
) {
    const int hq = blockIdx.x, local_row = blockIdx.y, tid = threadIdx.x;
    if (local_row >= n_active) return;
    __shared__ alignas(16) HaloPackedQ s_pq;
    const float qv = Q_f32[(size_t)hq * q_nb2_f32 + (size_t)(active_row_begin + local_row) * q_nb1_f32 + tid];
    const bool bad_q = (__ballot(!isfinite(qv)) != 0ULL);
    float amax = fabsf(qv); for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    s_pq.qs[tid] = bad_q ? (int8_t)0 : (int8_t)max(-127, min(127, __float2int_rn(qv * ((amax > 0.0f) ? (127.0f / amax) : 0.0f))));
    if ((tid & 31) == 0) s_pq.d_log2[tid >> 5] = bad_q ? NAN : ((amax / 127.0f) * kq_scale_log2);
    if constexpr (D == 128) {
        s_pq.qs[128 + tid] = 0;
        if (tid < 4) s_pq.d_log2[4 + tid] = 0.0f;
    }
    __syncthreads();
    if (tid < 18) {
        const size_t i = (size_t)local_row * gridDim.x + hq;
        reinterpret_cast<uint4 *>(out_packed + i)[tid] = reinterpret_cast<const uint4 *>(&s_pq)[tid];
    }
}

// Unpacks 4 signed int4 min/max pairs into packed (sum, diff, absmax, diff^2) and returns 1u if invalid (-8 or lo>hi).
static __device__ __forceinline__ uint32_t halo_unpack_mm4(
        uint32_t mm4, int32_t & sm4, int32_t & df4, int32_t & mx4, uint32_t & d24) {
    uint32_t sm = 0u, df = 0u, mx = 0u, d2 = 0u, bad = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t mm = (uint8_t)(mm4 >> (j * 8));
        const int al = halo_s4(mm & 15u), ah = halo_s4(mm >> 4), ad = ah - al, am = max(abs(al), abs(ah));
        if (al == -8 || ah == -8 || al > ah) bad = 1u;
        sm |= (uint32_t)(uint8_t)(int8_t)(al + ah) << (j * 8);
        df |= (uint32_t)(uint8_t)(int8_t)ad << (j * 8);
        mx |= (uint32_t)(uint8_t)(int8_t)am << (j * 8);
        d2 |= (uint32_t)(uint8_t)(ad * ad) << (j * 8);
    }
    sm4 = (int32_t)sm; df4 = (int32_t)df; mx4 = (int32_t)mx; d24 = d2;
    return bad;
}

// Cooperatively loads & dequantizes up to 16 chunks' compact mean_v vectors for (lyr, hkv) into LDS.
template <int D>
static __device__ __forceinline__ void halo_load_mean_v_lds(
        const void * const * __restrict__ dcbox_ptrs, const int32_t * __restrict__ slot_chunk_ids,
        int off, int k0, int pn, int n_kv_heads, int lyr, int hkv, int tid,
        const typename HaloDcWire<D>::Type * s_mv_src[16], float s_mvd[16][D / QK8_0],
        _Float16 s_mv[16][D], uint32_t s_mv_bad[16]) {
    using DcPlane = typename HaloDcWire<D>::Type;
    constexpr int N_BLK = D / QK8_0, N_W = D / 4;
    if (tid < 16) {
        if (tid < pn) {
            const int uid = slot_chunk_ids ? slot_chunk_ids[off + k0 + tid] : (off + k0 + tid);
            const auto * src = static_cast<const DcPlane *>(dcbox_ptrs[uid]);
            s_mv_src[tid] = src ? (src + (size_t)lyr * n_kv_heads + hkv) : nullptr;
            s_mv_bad[tid] = src ? 0u : 1u;
        } else {
            s_mv_src[tid] = nullptr;
            s_mv_bad[tid] = 0u;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < pn * N_BLK; idx += 128) {
        const int p = idx / N_BLK, bk = idx % N_BLK;
        const auto * src = s_mv_src[p];
        if (!src) { s_mvd[p][bk] = 0.0f; continue; }
        const float dv = halo_fp16_to_f32(src->mean_v[bk].d);
        if (!isfinite(dv)) { s_mvd[p][bk] = 0.0f; atomicOr(&s_mv_bad[p], 1u); }
        else s_mvd[p][bk] = dv;
    }
    __syncthreads();
    for (int idx = tid; idx < pn * N_W; idx += 128) {
        const int p = idx / N_W, w = idx % N_W, d = w * 4, bk = d >> 5;
        const auto * src = s_mv_src[p];
        if (!src || s_mv_bad[p]) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) s_mv[p][d + j] = (_Float16)0.0f;
            continue;
        }
        uint32_t q4 = 0u;
        memcpy(&q4, src->mean_v[bk].qs + (d & 31), 4);
        const float dv = s_mvd[p][bk];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int8_t q = (int8_t)((q4 >> (j * 8)) & 0xFFu);
            s_mv[p][d + j] = (_Float16)__float2half(halo_clamp_v_f16(dv * (float)q));
        }
    }
    __syncthreads();
}

struct BulkTopItem { float score; int32_t log_id; };
static __device__ __forceinline__ bool halo_bulk_better(const BulkTopItem & a, const BulkTopItem & b) {
    if ((a.log_id >= 0) != (b.log_id >= 0)) return a.log_id >= 0;
    return a.score != b.score ? a.score > b.score : a.log_id < b.log_id;
}

// 16-chunk (4x4 sub-tile) KV-head-shared wire-stream WMMA DC-Box scorer for bulk prefill (multi-tile up to 128 rows/CTA).
// Grid: (n_kv_heads, ceil(chunk_cap/16)), Block: (128). Padded LDS (0 bank conflicts), cached s_src[4], 4-wave GQA, 4 WMMAs.
template <int D>
__global__ void halo_bulk_score_kernel(
    const HaloPackedQ * __restrict__ packed_q, const void * const * __restrict__ dcbox_ptrs,
    const int32_t * __restrict__ row_slot_ids, const int32_t * __restrict__ slot_offsets,
    const int32_t * __restrict__ slot_counts, int n_bulk, int bulk_row_off, int n_slots, int n_kv_heads, int gqa,
    int chunk_cap, int lyr, int row_cap, float * __restrict__ bulk_scores,
    const int32_t * __restrict__ slot_chunk_ids = nullptr, uint32_t * __restrict__ any_zoom = nullptr
) {
    using DcPlane = typename HaloDcWire<D>::Type;
    constexpr int N_BLK = D / QK8_0, N_W = D / 4;
    using i32x4 = int32_t __attribute__((ext_vector_type(4))); using i32x8 = int32_t __attribute__((ext_vector_type(8)));
    const int hkv = (int)blockIdx.x, hq0 = hkv * gqa, k_base = (int)blockIdx.y * 16, n_heads = n_kv_heads * gqa;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
    if (any_zoom && bulk_row_off == 0 && blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) any_zoom[lyr] = 0u;
    if (n_bulk <= 0) return;

    __shared__ int32_t s_sm[16][N_W + 1], s_df[16][N_W + 1], s_slot[HALO_BULK_BATCH];
    __shared__ uint32_t s_d2[16][N_W + 1], s_cbad[4];
    __shared__ float s_bd[16][N_BLK + 1];
    __shared__ const DcPlane * s_src[4];

    if (tid < HALO_BULK_BATCH) s_slot[tid] = (tid < n_bulk) ? row_slot_ids[bulk_row_off + tid] : -1;
    __syncthreads();

    uint64_t seen_slots = 0u;
    for (int u = 0; u < n_bulk; ++u) {
        const int cur_slot = s_slot[u];
        if (cur_slot < 0 || cur_slot >= n_slots || cur_slot >= 64) continue;
        if ((seen_slots >> cur_slot) & 1u) continue;
        seen_slots |= (1ULL << cur_slot);
        const int cnt = slot_counts[cur_slot], off = slot_offsets[cur_slot];
        if (k_base >= cnt) continue;
        for (int sub = 0; sub < 4; ++sub) {
            const int k0 = k_base + sub * 4;
            if (k0 >= cnt) break;
            const int pn = min(4, cnt - k0);
            if (tid < 4) {
                if (tid < pn) {
                    const int uid = slot_chunk_ids ? slot_chunk_ids[off + k0 + tid] : (off + k0 + tid);
                    const auto * src = static_cast<const DcPlane *>(dcbox_ptrs[uid]);
                    s_src[tid] = src ? (src + (size_t)lyr * n_kv_heads + hkv) : nullptr;
                    s_cbad[tid] = src ? 0u : 1u;
                } else {
                    s_src[tid] = nullptr;
                    s_cbad[tid] = 0u;
                }
            }
            __syncthreads();
            const int total_w = pn * 4 * N_W;
            for (int idx = tid; idx < total_w; idx += 128) {
                const int box_flat = idx / N_W, w = idx % N_W, p = box_flat >> 2, bb = box_flat & 3;
                const auto * src = s_src[p];
                int32_t sm4 = 0, df4 = 0, mx4 = 0; uint32_t d24 = 0u;
                if (src) {
                    uint32_t mm4 = 0u;
                    memcpy(&mm4, src->boxes[bb].min_max + w * 4, 4);
                    if (halo_unpack_mm4(mm4, sm4, df4, mx4, d24)) atomicOr(&s_cbad[p], 1u);
                }
                s_sm[box_flat][w] = sm4; s_df[box_flat][w] = df4; s_d2[box_flat][w] = d24;
            }
            const int total_d = pn * 4 * N_BLK;
            for (int idx = tid; idx < total_d; idx += 128) {
                const int box_flat = idx / N_BLK, bk = idx % N_BLK, p = box_flat >> 2, bb = box_flat & 3;
                const auto * src = s_src[p];
                float db = 0.0f;
                if (src) {
                    db = halo_fp16_to_f32(src->boxes[bb].d[bk]);
                    if (!isfinite(db) || db < 0.0f) atomicOr(&s_cbad[p], 1u);
                }
                s_bd[box_flat][bk] = db;
            }
            __syncthreads();
#if defined(RDNA3)
            const int p_chunk = col >> 2, box_b = col & 3; const bool active_box = (p_chunk < pn);
            const uint32_t cbad_p = active_box ? s_cbad[p_chunk] : 0u;
            #pragma unroll 1
            for (int g = wave; g < gqa; g += 4) {
                const int hq = hq0 + g;
                #pragma unroll 1
                for (int rt_off = 0; rt_off < n_bulk; rt_off += HALO_BULK_TILE) {
                    const int tile_n = min(HALO_BULK_TILE, n_bulk - rt_off);
                    uint32_t row_mask = 0u;
                    for (int w = 0; w < tile_n; ++w) if (s_slot[rt_off + w] == cur_slot) row_mask |= (1u << w);
                    if (!row_mask) continue;
                    const HaloPackedQ * q_ptr = (col < tile_n) ? &packed_q[((size_t)lyr * row_cap + bulk_row_off + rt_off + col) * n_heads + hq] : nullptr;
                    int q_bad_my = 0;
                    if (q_ptr) for (int b = 0; b < N_BLK; ++b) { const float qd = q_ptr->d_log2[b]; if (!isfinite(qd) || qd < 0.0f) q_bad_my = 1; }
                    float fm[8]{}, fh[8]{}, vb[8]{};
                    #pragma unroll 1
                    for (int blk = 0; blk < N_BLK; ++blk) {
                        i32x8 acc_s = {0}, acc_d = {0}, acc_ql = {0}, acc_qh = {0};
                        #pragma unroll 1
                        for (int hk = 0; hk < 2; ++hk) {
                            const int woff = blk * 8 + hk * 4;
                            uint32_t qv[4];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) { uint32_t v = 0u; if (q_ptr) memcpy(&v, q_ptr->qs + (woff + j) * 4, 4); qv[j] = v; }
                            {
                                i32x4 a_q, b_sm;
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) { a_q[j] = (int32_t)qv[j]; b_sm[j] = active_box ? s_sm[col][woff + j] : 0; }
                                acc_s = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_q, true, b_sm, acc_s, false);
                            }
                            {
                                i32x4 a_aq, b_df;
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) { a_aq[j] = halo_abs_i8x4((int32_t)qv[j]); b_df[j] = active_box ? s_df[col][woff + j] : 0; }
                                acc_d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_aq, true, b_df, acc_d, false);
                            }
                            {
                                i32x4 a_ql, a_qh, b_d2;
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) { uint32_t ql = 0u, qh = 0u; halo_q2_split_u8x4((int32_t)qv[j], ql, qh); a_ql[j] = (int32_t)ql; a_qh[j] = (int32_t)qh; b_d2[j] = active_box ? (int32_t)s_d2[col][woff + j] : 0; }
                                acc_ql = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a_ql, false, b_d2, acc_ql, false);
                                acc_qh = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a_qh, false, b_d2, acc_qh, false);
                            }
                        }
                        const float db = active_box ? s_bd[col][blk] : 0.0f;
                        const float qd_my = q_ptr ? q_ptr->d_log2[blk] : 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float qd_r = __shfl(qd_my, hi + k * 2, 32);
                            const float sb = qd_r * db;
                            fm[k] = fmaf(0.5f * sb, (float)acc_s[k], fm[k]);
                            fh[k] = fmaf(0.5f * sb, (float)(acc_s[k] + acc_d[k]), fh[k]);
                            vb[k] = fmaf(0.25f * sb * sb, (float)(acc_ql[k] + (acc_qh[k] << 8)), vb[k]);
                        }
                    }
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int r_loc = hi + k * 2;
                        const int qbad_r = __shfl(q_bad_my, r_loc, 32);
                        const float lb = active_box ? (4.0f + fminf(fh[k], fm[k] + (HALO_LN2 / 6.0f) * vb[k])) : -FLT_MAX;
                        float mb = fmaxf(lb, __shfl_xor(lb, 1, 32)); mb = fmaxf(mb, __shfl_xor(mb, 2, 32));
                        float wb = active_box ? exp2f(lb - mb) : 0.0f; wb += __shfl_xor(wb, 1, 32); wb += __shfl_xor(wb, 2, 32);
                        if (box_b == 0 && active_box && r_loc < tile_n && ((row_mask >> r_loc) & 1u)) {
                            const size_t sc_idx = ((size_t)(rt_off + r_loc) * n_heads + hq) * (size_t)chunk_cap + (size_t)(k0 + p_chunk);
                            const float l_c = mb + log2f(wb);
                            bulk_scores[sc_idx] = (cbad_p || qbad_r || !isfinite(l_c)) ? NAN : l_c;
                        }
                    }
                }
            }
#else
            const int r = tid >> 2, p = tid & 3;
            for (int rt_off = 0; rt_off < n_bulk; rt_off += HALO_BULK_TILE) {
                const int tile_n = min(HALO_BULK_TILE, n_bulk - rt_off);
                if (r < tile_n && p < pn && s_slot[rt_off + r] == cur_slot) {
                    #pragma unroll 1
                    for (int g = 0; g < gqa; ++g) {
                        const int hq = hq0 + g;
                        const HaloPackedQ & qp = packed_q[((size_t)lyr * row_cap + bulk_row_off + rt_off + r) * n_heads + hq];
                        uint32_t qbad = 0u;
                        for (int b = 0; b < N_BLK; ++b) if (!isfinite(qp.d_log2[b]) || qp.d_log2[b] < 0.0f) qbad = 1u;
                        float lbb[4], mb = -FLT_MAX, wb = 0.0f;
                        #pragma unroll 1
                        for (int b = 0; b < 4; ++b) {
                            const int bf = p * 4 + b;
                            float fm = 0.0f, fh = 0.0f, vb = 0.0f;
                            #pragma unroll 1
                            for (int blk = 0; blk < N_BLK; ++blk) {
                                int32_t s_i = 0, d_i = 0, ql_i = 0, qh_i = 0;
                                for (int j = 0; j < 8; ++j) {
                                    const int w = blk * 8 + j; int32_t qv = 0; uint32_t ql = 0u, qh = 0u;
                                    memcpy(&qv, qp.qs + w * 4, 4); halo_q2_split_u8x4(qv, ql, qh);
                                    s_i = ggml_cuda_dp4a(qv, s_sm[bf][w], s_i); d_i = ggml_cuda_dp4a(halo_abs_i8x4(qv), s_df[bf][w], d_i);
                                    ql_i = halo_udot4(ql, s_d2[bf][w], ql_i); qh_i = halo_udot4(qh, s_d2[bf][w], qh_i);
                                }
                                const float sb = qp.d_log2[blk] * s_bd[bf][blk];
                                fm = fmaf(0.5f * sb, (float)s_i, fm); fh = fmaf(0.5f * sb, (float)(s_i + d_i), fh); vb = fmaf(0.25f * sb * sb, (float)(ql_i + (qh_i << 8)), vb);
                            }
                            lbb[b] = 4.0f + fminf(fh, fm + (HALO_LN2 / 6.0f) * vb); mb = fmaxf(mb, lbb[b]);
                        }
                        for (int b = 0; b < 4; ++b) wb += exp2f(lbb[b] - mb);
                        const float l_c = mb + log2f(wb);
                        const size_t sc_idx = ((size_t)(rt_off + r) * n_heads + hq) * (size_t)chunk_cap + (size_t)(k0 + p);
                        bulk_scores[sc_idx] = (s_cbad[p] || qbad || !isfinite(l_c)) ? NAN : l_c;
                    }
                }
            }
#endif
            __syncthreads();
        }
    }
}

// Tile-shared per-(hq_group, 16-row) deterministic Top-16 selection + wire-stream disjoint BG mean_v fold.
// Grid: (n_heads/G, ceil(n_bulk/16)), Block: (128).
template <int D, int G>
__global__ __launch_bounds__(128, 2) void halo_bulk_select_bg_kernel(
    const void * const * __restrict__ dcbox_ptrs, const float * __restrict__ bulk_scores,
    const uint8_t * const * __restrict__ chunk_ptrs,
    const int32_t * __restrict__ row_slot_ids, const int32_t * __restrict__ slot_offsets, const int32_t * __restrict__ slot_counts,
    int n_bulk, int bulk_row_off, int n_slots, int n_kv_heads, int gqa, int chunk_cap, int lyr, int row_cap,
    int32_t * __restrict__ zoom_idx, int32_t * __restrict__ zoom_cnt,
    ggml_fp16_t * __restrict__ bg_acc, float2 * __restrict__ bg_meta,
    float * __restrict__ residual_ub, uint32_t * __restrict__ status, uint32_t * __restrict__ any_zoom, uint32_t * __restrict__ error,
    const int32_t * __restrict__ slot_chunk_ids = nullptr
) {
    constexpr int VT = D / 64, D_WAVE = D / 4;
    using f16x16 = _Float16 __attribute__((ext_vector_type(16))); using f32x8 = float __attribute__((ext_vector_type(8)));
    const int hq0 = (int)blockIdx.x * G, hkv = hq0 / gqa, tile_id = (int)blockIdx.y, r0 = tile_id * HALO_BULK_TILE, n_heads = n_kv_heads * gqa;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4, tile_n = min(HALO_BULK_TILE, n_bulk - r0);
    if (tile_n <= 0) return;

    __shared__ int32_t s_slot[16], s_top_ids[HALO_BULK_K], s_uid[16], s_mapped, s_kept, s_wmap[4];
    __shared__ float s_zcold[16][G], s_m[16], s_l[16], s_rescale[16], s_wred_m[4], s_wred_l[4];
    __shared__ _Float16 s_w16[16][16], s_mv[16][D];
    __shared__ const typename HaloDcWire<D>::Type * s_mv_src[16];
    __shared__ float s_mvd[16][D / QK8_0];
    __shared__ uint32_t s_in_zoom[HALO_BITMASK_WORDS], s_row_bad[16][G], s_mv_bad[16], s_any_beat, s_slot_bad, s_bad_rg;
    __shared__ BulkTopItem s_top[128];

    if (tid < 16) s_slot[tid] = (tid < tile_n) ? row_slot_ids[bulk_row_off + r0 + tid] : -1;
    __syncthreads();
    uint32_t seen = 0u;
    for (int u = 0; u < tile_n; ++u) {
        if ((seen >> u) & 1u) continue;
        const int cur_slot = s_slot[u]; uint32_t row_mask = 0u;
        for (int w = u; w < tile_n; ++w) if (s_slot[w] == cur_slot) { row_mask |= (1u << w); seen |= (1u << w); }
        const int cnt = (cur_slot >= 0 && cur_slot < n_slots) ? slot_counts[cur_slot] : 0, off = (cur_slot >= 0 && cur_slot < n_slots) ? slot_offsets[cur_slot] : 0;
        if (cnt <= 0) {
            #pragma unroll 1
            for (int g = 0; g < G; ++g) {
                const int hq = hq0 + g;
                #pragma unroll 1
                for (int vt = 0; vt < VT; ++vt) {
                    const int d_col = wave * D_WAVE + vt * 16 + col;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int r = hi + k * 2; if (!(row_mask & (1u << r))) continue;
                        const size_t i = ((size_t)lyr * row_cap + bulk_row_off + r0 + r) * n_heads + hq;
                        bg_acc[i * D + d_col] = halo_f32_to_fp16(0.0f);
                        if (d_col == 0) { bg_meta[i] = make_float2(-FLT_MAX, 0.0f); zoom_cnt[i] = 0; residual_ub[i] = -FLT_MAX; status[i] = 0u; }
                    }
                }
            }
            __syncthreads();
            continue;
        }

        // Phase 0: coalesced online z_cold + finiteness check directly from bulk_scores.
        #pragma unroll 1
        for (int g = 0; g < G; ++g) {
            const int hq = hq0 + g;
            #pragma unroll 1
            for (int r = 0; r < tile_n; ++r) {
                if (!(row_mask & (1u << r))) {
                    if (tid == 0) { s_zcold[r][g] = -FLT_MAX; s_row_bad[r][g] = 0u; }
                    continue;
                }
                if (tid == 0) s_bad_rg = 0u;
                __syncthreads();
                const size_t sc_r = ((size_t)(r0 + r) * n_heads + hq) * (size_t)chunk_cap;
                float mp = -FLT_MAX, ls = 0.0f; bool bad_t = false;
                #pragma unroll 1
                for (int k = tid; k < cnt; k += 128) {
                    const float lc = bulk_scores[sc_r + (size_t)k];
                    if (!isfinite(lc)) bad_t = true;
                    else if (lc > mp) { ls = (mp > HALO_NEG_SENTINEL ? ls * exp2f(mp - lc) : 0.0f) + 1.0f; mp = lc; }
                    else ls += exp2f(lc - mp);
                }
                if (bad_t) atomicOr(&s_bad_rg, 1u);
                for (int sh = 16; sh > 0; sh >>= 1) {
                    const float mo = __shfl_xor(mp, sh, 32), lo = __shfl_xor(ls, sh, 32);
                    if (mo > mp) { ls = (mp > HALO_NEG_SENTINEL ? ls * exp2f(mp - mo) : 0.0f) + lo; mp = mo; }
                    else if (mo > HALO_NEG_SENTINEL) ls += lo * exp2f(mo - mp);
                }
                if (lane == 0) { s_wred_m[wave] = mp; s_wred_l[wave] = ls; }
                __syncthreads();
                if (tid == 0) {
                    float m = -FLT_MAX, lt = 0.0f;
                    for (int w = 0; w < 4; ++w) {
                        const float mo = s_wred_m[w], lo = s_wred_l[w];
                        if (mo > m) { lt = (m > HALO_NEG_SENTINEL ? lt * exp2f(m - mo) : 0.0f) + lo; m = mo; }
                        else if (mo > HALO_NEG_SENTINEL) lt += lo * exp2f(mo - m);
                    }
                    if (s_bad_rg || !(m > HALO_NEG_SENTINEL) || !isfinite(lt) || !(lt > 0.0f)) {
                        s_row_bad[r][g] = 1u; s_zcold[r][g] = -FLT_MAX;
                    } else {
                        s_row_bad[r][g] = 0u; s_zcold[r][g] = m + log2f(lt);
                    }
                }
                __syncthreads();
            }
        }
        // Phase A: deterministic Top-16 selection over mapped chunks (bad K-boxes already poisoned as NAN in bulk_scores).
        if (tid == 0) { s_mapped = 0; s_any_beat = 0u; s_slot_bad = 0u; }
        __syncthreads();

        int my_mapped = 0;
        for (int base = 0; base < cnt; ) {
            const int carry = (base == 0) ? 0 : HALO_BULK_K;
            if (tid >= carry) {
                const int k = base + (tid - carry); BulkTopItem it{-FLT_MAX, -1};
                if (k < cnt) {
                    const int uid = slot_chunk_ids ? slot_chunk_ids[off + k] : (off + k);
                    const bool mapped = (chunk_ptrs[uid] != nullptr);
                    if (mapped) ++my_mapped;
                    float gs = -FLT_MAX; bool bad_k = false;
                    #pragma unroll 1
                    for (int r = 0; r < tile_n; ++r) {
                        if (!(row_mask & (1u << r))) continue;
                        const size_t sc_r = (size_t)(r0 + r) * n_heads + hq0;
                        #pragma unroll 1
                        for (int g = 0; g < G; ++g) {
                            if (s_row_bad[r][g]) continue;
                            const float lc = bulk_scores[(sc_r + g) * (size_t)chunk_cap + (size_t)k];
                            if (!isfinite(lc)) bad_k = true;
                            else if (mapped) gs = fmaxf(gs, (s_zcold[r][g] > HALO_NEG_SENTINEL) ? (lc - s_zcold[r][g]) : 0.0f);
                        }
                    }
                    if (bad_k) atomicOr(&s_slot_bad, 1u);
                    else if (mapped) it = {gs, k};
                }
                s_top[tid] = it;
                if (base > 0 && it.log_id >= 0 && halo_bulk_better(it, s_top[HALO_BULK_K - 1])) atomicOr(&s_any_beat, 1u);
            }
            __syncthreads();
            const bool do_sort = (base == 0 || s_any_beat != 0u);
            __syncthreads();
            if (tid == 0) s_any_beat = 0u;
            if (do_sort) for (int ks = 2; ks <= 128; ks <<= 1) for (int j = ks >> 1; j > 0; j >>= 1) {
                const int ixj = tid ^ j;
                if (ixj > tid && (((tid & ks) == 0) ? halo_bulk_better(s_top[ixj], s_top[tid]) : halo_bulk_better(s_top[tid], s_top[ixj]))) { const BulkTopItem t = s_top[tid]; s_top[tid] = s_top[ixj]; s_top[ixj] = t; }
                __syncthreads();
            }
            __syncthreads();
            base += 128 - carry;
        }
        for (int sh = 16; sh > 0; sh >>= 1) my_mapped += __shfl_xor(my_mapped, sh, 32);
        if (lane == 0) s_wmap[wave] = my_mapped;
        for (int i = tid; i < HALO_BITMASK_WORDS; i += 128) s_in_zoom[i] = 0u;
        __syncthreads();
        if (tid == 0) { const int tot = s_wmap[0] + s_wmap[1] + s_wmap[2] + s_wmap[3]; s_mapped = tot; s_kept = min(tot, HALO_BULK_K); }
        __syncthreads();
        const int kept = s_kept;
        if (tid < kept && s_top[tid].log_id >= 0) {
            s_top_ids[tid] = s_top[tid].log_id;
            if (s_top[tid].log_id < HALO_BITMASK_CHUNKS) atomicOr(&s_in_zoom[s_top[tid].log_id >> 5], 1u << (s_top[tid].log_id & 31));
        }
        __syncthreads();
        auto in_zoom = [&](int k) {
            if (k < HALO_BITMASK_CHUNKS) return ((s_in_zoom[k >> 5] >> (k & 31)) & 1u) != 0u;
            for (int j = 0; j < kept; ++j) if (s_top_ids[j] == k) return true;
            return false;
        };

        // Phase B: per-head disjoint wire-stream BG fold over C \ Z (writes only bg_acc / bg_meta).
        #pragma unroll 1
        for (int g = 0; g < G; ++g) {
            const int hq = hq0 + g;
            if (tid < 16) { s_m[tid] = -FLT_MAX; s_l[tid] = 0.0f; s_rescale[tid] = 1.0f; }
            f32x8 bg_v[VT] = {};
            __syncthreads();
            for (int k0 = 0; k0 < cnt; k0 += 16) {
                const int pn = min(16, cnt - k0);
                halo_load_mean_v_lds<D>(dcbox_ptrs, slot_chunk_ids, off, k0, pn, n_kv_heads, lyr, hkv, tid, s_mv_src, s_mvd, s_mv, s_mv_bad);
                const int p_lane = tid & 15, r_base = tid >> 4;
                #pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    const int r = r_base + hr * 8;
                    if (hr == 1 && tile_n <= 8) break;
                    if (r < tile_n && (row_mask & (1u << r)) && !s_row_bad[r][g] && !s_slot_bad) {
                        const size_t sc_r = ((size_t)(r0 + r) * n_heads + hq) * (size_t)chunk_cap + (size_t)k0;
                        const bool in_range = (p_lane < pn) && !in_zoom(k0 + p_lane);
                        const float lc = in_range ? bulk_scores[sc_r + (size_t)p_lane] : -INFINITY;
                        const int bad_i = (in_range && (s_mv_bad[p_lane] || !isfinite(lc))) ? 1 : 0;
                        int bad_any = bad_i;
                        #pragma unroll
                        for (int sh = 8; sh > 0; sh >>= 1) bad_any |= __shfl_xor(bad_any, sh, 32);
                        float mn = in_range ? lc : -FLT_MAX;
                        #pragma unroll
                        for (int sh = 8; sh > 0; sh >>= 1) mn = fmaxf(mn, __shfl_xor(mn, sh, 32));
                        int bg_any = in_range ? 1 : 0;
                        #pragma unroll
                        for (int sh = 8; sh > 0; sh >>= 1) bg_any |= __shfl_xor(bg_any, sh, 32);
                        if (bad_any) {
                            if (p_lane == 0) { s_row_bad[r][g] = 1u; s_rescale[r] = 0.0f; }
                            s_w16[r][p_lane] = (_Float16)0.0f;
                        } else if (!bg_any) {
                            if (p_lane == 0) s_rescale[r] = 1.0f;
                            s_w16[r][p_lane] = (_Float16)0.0f;
                        } else {
                            const float mo = s_m[r], m_new = fmaxf(mo, mn);
                            const float w = in_range ? exp2f(lc - m_new) : 0.0f;
                            float wsum = w;
                            #pragma unroll
                            for (int sh = 8; sh > 0; sh >>= 1) wsum += __shfl_xor(wsum, sh, 32);
                            s_w16[r][p_lane] = (_Float16)w;
                            if (p_lane == 0) {
                                const float a = (mo > HALO_NEG_SENTINEL) ? exp2f(mo - m_new) : 0.0f;
                                const float lp = s_l[r] * a + wsum;
                                if (!isfinite(m_new) || !isfinite(lp) || !(lp > 0.0f)) {
                                    s_row_bad[r][g] = 1u; s_rescale[r] = 0.0f;
                                } else {
                                    s_rescale[r] = a; s_m[r] = m_new; s_l[r] = lp;
                                }
                            }
                        }
                    } else {
                        if (p_lane == 0) s_rescale[r] = 1.0f;
                        s_w16[r][p_lane] = (_Float16)0.0f;
                    }
                }
                __syncthreads();
#if defined(RDNA3)
                f16x16 a_w;
                #pragma unroll
                for (int p = 0; p < 16; ++p) a_w[p] = s_w16[col][p];
                #pragma unroll
                for (int vt = 0; vt < VT; ++vt) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) bg_v[vt][k] *= s_rescale[hi + k * 2];
                    const int d_col = wave * D_WAVE + vt * 16 + col; f16x16 b_v;
                    #pragma unroll
                    for (int p = 0; p < 16; ++p) b_v[p] = (p < pn) ? s_mv[p][d_col] : (_Float16)0.0f;
                    bg_v[vt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_w, b_v, bg_v[vt]);
                }
#else
                #pragma unroll 1
                for (int vt = 0; vt < VT; ++vt) { const int d_col = wave * D_WAVE + vt * 16 + col; for (int k = 0; k < 8; ++k) { const int r = hi + k * 2; float acc = bg_v[vt][k] * s_rescale[r]; for (int p = 0; p < pn; ++p) acc = fmaf((float)s_w16[r][p], (float)s_mv[p][d_col], acc); bg_v[vt][k] = acc; } }
#endif
                __syncthreads();
            }
            #pragma unroll
            for (int vt = 0; vt < VT; ++vt) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int r = hi + k * 2;
                    if (!(row_mask & (1u << r))) continue;
                    if (s_l[r] > 0.0f && (!isfinite(bg_v[vt][k]) || !isfinite(bg_v[vt][k] / s_l[r]))) atomicOr(&s_row_bad[r][g], 1u);
                }
            }
            __syncthreads();
            #pragma unroll
            for (int vt = 0; vt < VT; ++vt) {
                const int d_col = wave * D_WAVE + vt * 16 + col;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int r = hi + k * 2; if (!(row_mask & (1u << r))) continue;
                    const bool bad_r = (s_slot_bad != 0u || s_row_bad[r][g] != 0u);
                    const bool ok_bg = !bad_r && s_m[r] > HALO_NEG_SENTINEL && s_l[r] > 0.0f && isfinite(s_l[r]);
                    const size_t i = ((size_t)lyr * row_cap + bulk_row_off + r0 + r) * n_heads + hq;
                    bg_acc[i * D + d_col] = halo_f32_to_fp16(ok_bg ? (bg_v[vt][k] / s_l[r]) : 0.0f);
                    if (d_col == 0) bg_meta[i] = ok_bg ? make_float2(s_m[r], s_l[r]) : make_float2(-FLT_MAX, 0.0f);
                }
            }
            __syncthreads();
        }

        // Phase C: publish zoom_cnt / residual_ub / status / zoom_idx after WMMA state is dead.
        if (!s_slot_bad && tid < kept) {
            const int lid = s_top_ids[tid];
            s_uid[tid] = slot_chunk_ids ? slot_chunk_ids[off + lid] : (off + lid);
        }
        __syncthreads();
        #pragma unroll 1
        for (int g = 0; g < G; ++g) {
            const int hq = hq0 + g;
            if (tid < tile_n && (row_mask & (1u << tid))) {
                const bool bad_r = (s_slot_bad != 0u || s_row_bad[tid][g] != 0u);
                const size_t i = ((size_t)lyr * row_cap + bulk_row_off + r0 + tid) * n_heads + hq;
                zoom_cnt[i] = bad_r ? 0 : kept;
                residual_ub[i] = bad_r ? -FLT_MAX : ((cnt > kept) ? INFINITY : -FLT_MAX);
                status[i] = bad_r ? GGML_HALO_STATUS_ERROR : (GGML_HALO_STATUS_ACTIVE | ((s_mapped > HALO_BULK_K) ? GGML_HALO_STATUS_SATURATED : 0u));
                if (bad_r) atomicOr(error, GGML_HALO_STATUS_ERROR);
                else if (kept > 0) atomicOr(&any_zoom[lyr], 1u);
            }
            if (!s_slot_bad && tid < kept) {
                for (int r = 0; r < tile_n; ++r) if ((row_mask & (1u << r)) && !s_row_bad[r][g]) {
                    zoom_idx[(((size_t)lyr * row_cap + bulk_row_off + r0 + r) * n_heads + hq) * HALO_HEAP_CAP + tid] = s_uid[tid];
                }
            }
        }
        __syncthreads();
    }
}

// Head-parallel per-(hq, 16-row) exact Q8_0 Top-16 WMMA Zoom over zoom_idx/zoom_cnt. Grid: (n_heads, ceil(n_bulk/16)), Block: (128).
template <int D>
__global__ __launch_bounds__(128, 2) void halo_bulk_zoom_wmma_kernel(
    const HaloPackedQ * __restrict__ packed_q, const uint8_t * const * __restrict__ chunk_ptrs,
    const int32_t * __restrict__ row_slot_ids, int n_bulk, int bulk_row_off, int n_kv_heads, int gqa, int lyr, int row_cap,
    size_t k_plane_off, size_t v_plane_off, size_t plane_stride,
    const int32_t * __restrict__ zoom_idx, int32_t * __restrict__ zoom_cnt,
    ggml_fp16_t * __restrict__ zoom_acc, float2 * __restrict__ zoom_meta,
    ggml_fp16_t * __restrict__ bg_acc, float2 * __restrict__ bg_meta,
    float * __restrict__ residual_ub, uint32_t * __restrict__ status, uint32_t * __restrict__ error
) {
    constexpr int N_BLK = D / QK8_0, N_W = D / 4, VT = D / 64, D_WAVE = D / 4;
    constexpr int KV_U4_N = (HALO_C_TOK * N_BLK * sizeof(block_q8_0)) / 16;
    using i32x4 = int32_t __attribute__((ext_vector_type(4))); using i32x8 = int32_t __attribute__((ext_vector_type(8)));
    using f16x16 = _Float16 __attribute__((ext_vector_type(16))); using f32x8 = float __attribute__((ext_vector_type(8)));
    const int hq = blockIdx.x, hkv = hq / gqa, r0 = bulk_row_off + (int)blockIdx.y * HALO_BULK_TILE, n_heads = n_kv_heads * gqa;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4, tile_n = min(HALO_BULK_TILE, n_bulk - (int)blockIdx.y * HALO_BULK_TILE);
    if (tile_n <= 0) return;

    __shared__ uint4 s_kv_u4[KV_U4_N];
    __shared__ int32_t s_q[16][N_W], s_slot[16], s_kept, s_ref_r, s_slot_bad;
    __shared__ float s_scores[16][64], s_qd[16][N_BLK], s_m[16], s_l[16], s_rescale[16];
    __shared__ _Float16 s_w16[16][64];
    __shared__ uint32_t s_row_bad[16];

    if (tid < 16) s_slot[tid] = (tid < tile_n) ? row_slot_ids[r0 + tid] : -1;
    __syncthreads();
    uint32_t seen = 0u;
    for (int u = 0; u < tile_n; ++u) {
        if ((seen >> u) & 1u) continue;
        const int cur_slot = s_slot[u]; uint32_t row_mask = 0u;
        for (int w = u; w < tile_n; ++w) if (s_slot[w] == cur_slot) { row_mask |= (1u << w); seen |= (1u << w); }

        if (tid == 0) {
            int k_best = 0, rr = -1;
            for (int r = 0; r < tile_n; ++r) if (row_mask & (1u << r)) {
                const int z = zoom_cnt[((size_t)lyr * row_cap + r0 + r) * n_heads + hq];
                if (z > k_best) { k_best = z; rr = r; }
            }
            s_kept = k_best; s_ref_r = rr; s_slot_bad = 0;
        }
        if (tid < 16) {
            s_m[tid] = -FLT_MAX; s_l[tid] = 0.0f; s_rescale[tid] = 1.0f;
            const size_t i = ((size_t)lyr * row_cap + r0 + tid) * n_heads + hq;
            s_row_bad[tid] = ((row_mask & (1u << tid)) && (status[i] & GGML_HALO_STATUS_ERROR)) ? 1u : 0u;
        }
        __syncthreads();
        const int kept = s_kept, ref_r = s_ref_r;
        if (kept <= 0 || ref_r < 0) {
            #pragma unroll
            for (int vt = 0; vt < VT; ++vt) {
                const int d_col = wave * D_WAVE + vt * 16 + col;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int r = hi + k * 2; if (!(row_mask & (1u << r))) continue;
                    const size_t i = ((size_t)lyr * row_cap + r0 + r) * n_heads + hq;
                    zoom_acc[i * D + d_col] = halo_f32_to_fp16(0.0f);
                    if (d_col == 0) zoom_meta[i] = make_float2(-FLT_MAX, 0.0f);
                }
            }
            __syncthreads();
            continue;
        }

        #pragma unroll 1
        for (int idx = tid; idx < 16 * N_W; idx += 128) {
            const int r = idx / N_W, w = idx % N_W; int32_t qv = 0;
            if (r < tile_n && (row_mask & (1u << r))) memcpy(&qv, packed_q[((size_t)lyr * row_cap + r0 + r) * n_heads + hq].qs + w * 4, 4);
            s_q[r][w] = qv;
        }
        for (int idx = tid; idx < 16 * N_BLK; idx += 128) {
            const int r = idx / N_BLK, b = idx % N_BLK;
            const float qd = (r < tile_n && (row_mask & (1u << r))) ? packed_q[((size_t)lyr * row_cap + r0 + r) * n_heads + hq].d_log2[b] : 0.0f;
            s_qd[r][b] = qd;
            if (r < tile_n && (row_mask & (1u << r)) && (!isfinite(qd) || qd < 0.0f)) atomicOr(&s_row_bad[r], 1u);
        }
        f32x8 z_v[VT] = {};
        const size_t ref_i = ((size_t)lyr * row_cap + r0 + ref_r) * n_heads + hq;
        __syncthreads();

        #pragma unroll 1
        for (int j = 0; j < kept; ++j) {
            const uint8_t * blob = chunk_ptrs[zoom_idx[ref_i * HALO_HEAP_CAP + j]];
            if (!blob) { if (tid == 0) { s_slot_bad = 1; atomicOr(error, GGML_HALO_STATUS_ERROR); } __syncthreads(); break; }
            const uint4 * kg = reinterpret_cast<const uint4 *>(blob + k_plane_off + (size_t)hkv * plane_stride);
            for (int idx = tid; idx < KV_U4_N; idx += 128) s_kv_u4[idx] = kg[idx];
            __syncthreads();
            const block_q8_0 * Kb = reinterpret_cast<const block_q8_0 *>(s_kv_u4);
#if defined(RDNA3)
            const int t_tok = wave * 16 + col; float sc[8]{};
            #pragma unroll 1
            for (int blk = 0; blk < N_BLK; ++blk) {
                i32x8 acc = {0};
                #pragma unroll
                for (int hk = 0; hk < 2; ++hk) {
                    const int woff = blk * 8 + hk * 4; i32x4 a_q, b_k;
                    #pragma unroll
                    for (int qj = 0; qj < 4; ++qj) { a_q[qj] = s_q[col][woff + qj]; int32_t bv; memcpy(&bv, Kb[t_tok * N_BLK + blk].qs + hk * 16 + qj * 4, 4); b_k[qj] = bv; }
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_q, true, b_k, acc, false);
                }
                const float kd = __half2float(Kb[t_tok * N_BLK + blk].d);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sc[k] = fmaf(s_qd[hi + k * 2][blk] * kd, (float)acc[k], sc[k]);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) s_scores[hi + k * 2][t_tok] = sc[k];
#else
            const int r = tid >> 3, sub = tid & 7;
            if (r < tile_n && (row_mask & (1u << r))) for (int t_tok = sub; t_tok < HALO_C_TOK; t_tok += 8) {
                float s_tot = 0.0f;
                #pragma unroll 1
                for (int blk = 0; blk < N_BLK; ++blk) {
                    int32_t dot = 0; const block_q8_0 & kb = Kb[t_tok * N_BLK + blk];
                    for (int qj = 0; qj < 8; ++qj) { int32_t kv; memcpy(&kv, kb.qs + qj * 4, 4); dot = ggml_cuda_dp4a(s_q[r][blk * 8 + qj], kv, dot); }
                    s_tot = fmaf(s_qd[r][blk] * __half2float(kb.d), (float)dot, s_tot);
                }
                s_scores[r][t_tok] = s_tot;
            }
#endif
            __syncthreads();
            {
                const int r = tid >> 3, sub = tid & 7;
                if (r < tile_n && (row_mask & (1u << r)) && !s_row_bad[r]) {
                    float m_c = -FLT_MAX;
                    #pragma unroll
                    for (int qj = 0; qj < 8; ++qj) m_c = fmaxf(m_c, s_scores[r][sub * 8 + qj]);
                    m_c = fmaxf(m_c, __shfl_xor(m_c, 4, 32)); m_c = fmaxf(m_c, __shfl_xor(m_c, 2, 32)); m_c = fmaxf(m_c, __shfl_xor(m_c, 1, 32));
                    const float m_old = s_m[r], m_new = fmaxf(m_old, m_c);
                    float l_c = 0.0f;
                    #pragma unroll
                    for (int qj = 0; qj < 8; ++qj) { const float w = exp2f(s_scores[r][sub * 8 + qj] - m_new); s_w16[r][sub * 8 + qj] = (_Float16)w; l_c += w; }
                    l_c += __shfl_xor(l_c, 4, 32); l_c += __shfl_xor(l_c, 2, 32); l_c += __shfl_xor(l_c, 1, 32);
                    if (sub == 0) {
                        const float alpha = (m_old > HALO_NEG_SENTINEL) ? exp2f(m_old - m_new) : 0.0f;
                        const float l_new = s_l[r] * alpha + l_c;
                        if (!isfinite(m_new) || !isfinite(l_c) || !isfinite(l_new) || !(l_new > 0.0f)) { s_row_bad[r] = 1u; s_rescale[r] = 0.0f; }
                        else { s_rescale[r] = alpha; s_m[r] = m_new; s_l[r] = l_new; }
                    }
                } else {
                    #pragma unroll
                    for (int qj = 0; qj < 8; ++qj) s_w16[r][sub * 8 + qj] = (_Float16)0.0f;
                    if (sub == 0) s_rescale[r] = 1.0f;
                }
            }
            __syncthreads();
            const uint4 * vg = reinterpret_cast<const uint4 *>(blob + v_plane_off + (size_t)hkv * plane_stride);
            for (int idx = tid; idx < KV_U4_N; idx += 128) s_kv_u4[idx] = vg[idx];
            __syncthreads();
            const block_q8_0 * Vc = reinterpret_cast<const block_q8_0 *>(s_kv_u4);
            for (int b = tid; b < HALO_C_TOK * N_BLK; b += 128) {
                if (!isfinite(__half2float(Vc[b].d))) atomicOr(&s_slot_bad, 1);
            }
#if defined(RDNA3)
            #pragma unroll
            for (int vt = 0; vt < VT; ++vt) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) z_v[vt][k] *= s_rescale[hi + k * 2];
            }
            #pragma unroll 1
            for (int tp = 0; tp < 4; ++tp) {
                const int t0 = tp * 16; f16x16 a_w;
                #pragma unroll
                for (int p = 0; p < 16; ++p) a_w[p] = s_w16[col][t0 + p];
                #pragma unroll 1
                for (int vt = 0; vt < VT; ++vt) {
                    const int d_col = wave * D_WAVE + vt * 16 + col, blk = d_col >> 5, off32 = d_col & 31; f16x16 b_v;
                    #pragma unroll
                    for (int p = 0; p < 16; ++p) {
                        const block_q8_0 & vb = Vc[(t0 + p) * N_BLK + blk];
                        b_v[p] = (_Float16)halo_clamp_v_f16(__half2float(vb.d) * (float)vb.qs[off32]);
                    }
                    z_v[vt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_w, b_v, z_v[vt]);
                }
            }
#else
            #pragma unroll 1
            for (int vt = 0; vt < VT; ++vt) {
                const int d_col = wave * D_WAVE + vt * 16 + col, blk = d_col >> 5, off32 = d_col & 31;
                for (int k = 0; k < 8; ++k) {
                    const int r = hi + k * 2; float acc = z_v[vt][k] * s_rescale[r];
                    for (int tk = 0; tk < HALO_C_TOK; ++tk) { const block_q8_0 & vb = Vc[tk * N_BLK + blk]; acc = fmaf((float)s_w16[r][tk], halo_clamp_v_f16(__half2float(vb.d) * (float)vb.qs[off32]), acc); }
                    z_v[vt][k] = acc;
                }
            }
#endif
            __syncthreads();
        }

        #pragma unroll
        for (int vt = 0; vt < VT; ++vt) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = hi + k * 2;
                if (!(row_mask & (1u << r))) continue;
                if (!s_slot_bad && s_l[r] > 0.0f &&
                    (!isfinite(z_v[vt][k]) || !isfinite(z_v[vt][k] / s_l[r]))) {
                    atomicOr(&s_row_bad[r], 1u);
                }
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int vt = 0; vt < VT; ++vt) {
            const int d_col = wave * D_WAVE + vt * 16 + col;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = hi + k * 2; if (!(row_mask & (1u << r))) continue;
                const bool bad_r = (s_slot_bad != 0 || s_row_bad[r] != 0u);
                const bool ok_z = !bad_r && s_m[r] > HALO_NEG_SENTINEL && s_l[r] > 0.0f && isfinite(s_l[r]);
                const size_t i = ((size_t)lyr * row_cap + r0 + r) * n_heads + hq;
                zoom_acc[i * D + d_col] = halo_f32_to_fp16(ok_z ? (z_v[vt][k] / s_l[r]) : 0.0f);
                if (bad_r) bg_acc[i * D + d_col] = halo_f32_to_fp16(0.0f);
                if (d_col == 0) {
                    if (bad_r) { bg_meta[i] = make_float2(-FLT_MAX, 0.0f); zoom_cnt[i] = 0; residual_ub[i] = -FLT_MAX; status[i] = GGML_HALO_STATUS_ERROR; atomicOr(error, GGML_HALO_STATUS_ERROR); }
                    zoom_meta[i] = ok_z ? make_float2(s_m[r], s_l[r]) : make_float2(-FLT_MAX, 0.0f);
                }
            }
        }
        __syncthreads();
    }
}

// 16-chunk (4x4 sub-tile) KV-head-shared wire-stream WMMA DC-Box cert scorer: padded LDS (0 bank conflicts), cached src ptrs, 4-wave parallel GQA, SoA output.
// Grid: (n_kv_heads, ceil(chunk_cap/16), ceil(n_exact/16)), Block: (128).
template <int D>
__global__ void halo_score_dcbox_kernel(
    const HaloPackedQ * __restrict__ packed_q, const void * const * __restrict__ dcbox_ptrs,
    const int32_t * __restrict__ row_slot_ids, const int32_t * __restrict__ slot_offsets,
    const int32_t * __restrict__ slot_counts, int n_exact, int row_off, int n_slots, int n_kv_heads, int gqa,
    int chunk_cap, int lyr, int row_cap, float * __restrict__ score_lc, float * __restrict__ score_bup, uint32_t * __restrict__ error,
    const int32_t * __restrict__ slot_chunk_ids = nullptr, uint32_t * __restrict__ any_zoom = nullptr
) {
    using DcPlane = typename HaloDcWire<D>::Type;
    constexpr int N_BLK = D / QK8_0, N_W = D / 4;
    using i32x4 = int32_t __attribute__((ext_vector_type(4))); using i32x8 = int32_t __attribute__((ext_vector_type(8)));
    const int hkv = (int)blockIdx.x, hq0 = hkv * gqa, k_base = (int)blockIdx.y * 16, r0 = (int)blockIdx.z * 16, n_heads = n_kv_heads * gqa;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4, tile_n = min(16, n_exact - r0);
    if (any_zoom && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && tid == 0) any_zoom[lyr] = 0u;
    if (tile_n <= 0) return;

    __shared__ int32_t s_sm[16][N_W + 1], s_df[16][N_W + 1], s_mx[16][N_W + 1], s_slot[16];
    __shared__ uint32_t s_d2[16][N_W + 1], s_cbad[4];
    __shared__ float s_bd[16][N_BLK + 1];
    __shared__ const DcPlane * s_src[4];
    if (tid < 16) s_slot[tid] = (tid < tile_n) ? row_slot_ids[row_off + r0 + tid] : -1;
    __syncthreads();

    uint32_t seen = 0u;
    for (int u = 0; u < tile_n; ++u) {
        if ((seen >> u) & 1u) continue;
        const int cur_slot = s_slot[u]; uint32_t row_mask = 0u;
        for (int w = u; w < tile_n; ++w) if (s_slot[w] == cur_slot) { row_mask |= (1u << w); seen |= (1u << w); }
        const int cnt = (cur_slot >= 0 && cur_slot < n_slots) ? slot_counts[cur_slot] : 0, off = (cur_slot >= 0 && cur_slot < n_slots) ? slot_offsets[cur_slot] : 0;
        for (int sub = 0; sub < 4; ++sub) {
            const int k0 = k_base + sub * 4;
            if (k0 >= cnt) break;
            const int pn = min(4, cnt - k0);
            if (tid < 4) {
                if (tid < pn) {
                    const int uid = slot_chunk_ids ? slot_chunk_ids[off + k0 + tid] : (off + k0 + tid);
                    const auto * src = static_cast<const DcPlane *>(dcbox_ptrs[uid]);
                    s_src[tid] = src ? (src + (size_t)lyr * n_kv_heads + hkv) : nullptr;
                    s_cbad[tid] = src ? 0u : 1u;
                } else {
                    s_src[tid] = nullptr;
                    s_cbad[tid] = 0u;
                }
            }
            __syncthreads();
            const int total_w = pn * 4 * N_W;
            for (int idx = tid; idx < total_w; idx += 128) {
                const int box_flat = idx / N_W, w = idx % N_W, p = box_flat >> 2, bb = box_flat & 3;
                const auto * src = s_src[p];
                int32_t sm4 = 0, df4 = 0, mx4 = 0; uint32_t d24 = 0u;
                if (src) {
                    uint32_t mm4 = 0u;
                    memcpy(&mm4, src->boxes[bb].min_max + w * 4, 4);
                    if (halo_unpack_mm4(mm4, sm4, df4, mx4, d24)) atomicOr(&s_cbad[p], 1u);
                }
                s_sm[box_flat][w] = sm4; s_df[box_flat][w] = df4; s_mx[box_flat][w] = mx4; s_d2[box_flat][w] = d24;
            }
            const int total_d = pn * 4 * N_BLK;
            for (int idx = tid; idx < total_d; idx += 128) {
                const int box_flat = idx / N_BLK, bk = idx % N_BLK, p = box_flat >> 2, bb = box_flat & 3;
                const auto * src = s_src[p];
                float db = 0.0f;
                if (src) {
                    db = halo_fp16_to_f32(src->boxes[bb].d[bk]);
                    if (!isfinite(db) || db < 0.0f) atomicOr(&s_cbad[p], 1u);
                }
                s_bd[box_flat][bk] = db;
            }
            __syncthreads();
#if defined(RDNA3)
            const int p_chunk = col >> 2, box_b = col & 3; const bool active_box = (p_chunk < pn);
            const uint32_t cbad_p = active_box ? s_cbad[p_chunk] : 0u;
            #pragma unroll 1
            for (int g = wave; g < gqa; g += 4) {
                const int hq = hq0 + g;
                const HaloPackedQ * q_ptr = (col < tile_n) ? &packed_q[((size_t)lyr * row_cap + row_off + r0 + col) * n_heads + hq] : nullptr;
                int q_bad_my = 0;
                if (q_ptr) for (int b = 0; b < N_BLK; ++b) { const float qd = q_ptr->d_log2[b]; if (!isfinite(qd) || qd < 0.0f) q_bad_my = 1; }
                float f_hi[8]{}, f_lo[8]{}, f_abs[8]{}, vb[8]{};
                #pragma unroll 1
                for (int blk = 0; blk < N_BLK; ++blk) {
                    i32x8 acc_s = {0}, acc_d = {0}, acc_a = {0}, acc_ql = {0}, acc_qh = {0};
                    #pragma unroll 1
                    for (int hk = 0; hk < 2; ++hk) {
                        const int woff = blk * 8 + hk * 4;
                        uint32_t qv[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) { uint32_t v = 0u; if (q_ptr) memcpy(&v, q_ptr->qs + (woff + j) * 4, 4); qv[j] = v; }
                        {
                            i32x4 a_q, b_sm;
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) { a_q[j] = (int32_t)qv[j]; b_sm[j] = active_box ? s_sm[col][woff + j] : 0; }
                            acc_s = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_q, true, b_sm, acc_s, false);
                        }
                        {
                            i32x4 a_aq, b_df, b_mx;
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) { a_aq[j] = halo_abs_i8x4((int32_t)qv[j]); b_df[j] = active_box ? s_df[col][woff + j] : 0; b_mx[j] = active_box ? s_mx[col][woff + j] : 0; }
                            acc_d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_aq, true, b_df, acc_d, false);
                            acc_a = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_aq, true, b_mx, acc_a, false);
                        }
                        {
                            i32x4 a_ql, a_qh, b_d2;
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) { uint32_t ql = 0u, qh = 0u; halo_q2_split_u8x4((int32_t)qv[j], ql, qh); a_ql[j] = (int32_t)ql; a_qh[j] = (int32_t)qh; b_d2[j] = active_box ? (int32_t)s_d2[col][woff + j] : 0; }
                            acc_ql = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a_ql, false, b_d2, acc_ql, false);
                            acc_qh = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a_qh, false, b_d2, acc_qh, false);
                        }
                    }
                    const float db = active_box ? s_bd[col][blk] : 0.0f;
                    const float qd_my = q_ptr ? q_ptr->d_log2[blk] : 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float qd_r = __shfl(qd_my, hi + k * 2, 32);
                        const float sb = qd_r * db;
                        f_hi[k] = fmaf(sb, (float)((acc_s[k] + acc_d[k]) >> 1), f_hi[k]);
                        f_lo[k] = fmaf(sb, (float)((acc_s[k] - acc_d[k]) >> 1), f_lo[k]);
                        f_abs[k] = fmaf(fabsf(sb), (float)acc_a[k], f_abs[k]);
                        vb[k] = fmaf(0.25f * sb * sb, (float)(acc_ql[k] + (acc_qh[k] << 8)), vb[k]);
                    }
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int r_loc = hi + k * 2;
                    const int qbad_r = __shfl(q_bad_my, r_loc, 32);
                    const float u_b = active_box ? halo_up_f32(halo_up_f32(fmaf(HALO_BOX_EPS, f_abs[k], f_hi[k])) + 4.0f * FLT_MIN) : -FLT_MAX;
                    const float lhat_b = active_box ? (4.0f + fminf(u_b, 0.5f * (f_lo[k] + f_hi[k]) + (HALO_LN2 / 6.0f) * vb[k])) : -FLT_MAX;
                    const float u01 = halo_lse2_up_pair(u_b, __shfl_xor(u_b, 1, 32)), u_all = halo_lse2_up_pair(u01, __shfl_xor(u01, 2, 32));
                    float ml = fmaxf(lhat_b, __shfl_xor(lhat_b, 1, 32)); ml = fmaxf(ml, __shfl_xor(ml, 2, 32));
                    float wl = active_box ? exp2f(lhat_b - ml) : 0.0f; wl += __shfl_xor(wl, 1, 32); wl += __shfl_xor(wl, 2, 32);
                    if (box_b == 0 && active_box && r_loc < tile_n && ((row_mask >> r_loc) & 1u)) {
                        const size_t sc_idx = ((size_t)(r0 + r_loc) * n_heads + hq) * (size_t)chunk_cap + (size_t)(k0 + p_chunk);
                        const float b_up = halo_up_f32(4.0f + u_all), l_c = ml + log2f(wl);
                        if (cbad_p || qbad_r || !isfinite(b_up) || !isfinite(l_c)) { atomicOr(error, GGML_HALO_STATUS_ERROR); score_lc[sc_idx] = NAN; score_bup[sc_idx] = NAN; }
                        else { score_lc[sc_idx] = l_c; score_bup[sc_idx] = b_up; }
                    }
                }
            }
#else
            const int r = tid >> 2, p = tid & 3;
            if (r < tile_n && p < pn && ((row_mask >> r) & 1u)) {
                #pragma unroll 1
                for (int g = 0; g < gqa; ++g) {
                    const int hq = hq0 + g;
                    const HaloPackedQ & qp = packed_q[((size_t)lyr * row_cap + row_off + r0 + r) * n_heads + hq];
                    uint32_t qbad = 0u;
                    for (int b = 0; b < N_BLK; ++b) if (!isfinite(qp.d_log2[b]) || qp.d_log2[b] < 0.0f) qbad = 1u;
                    float u_b[4], lh[4], ml = -FLT_MAX, wl = 0.0f;
                    #pragma unroll 1
                    for (int b = 0; b < 4; ++b) {
                        const int bf = p * 4 + b;
                        float f_hi = 0.0f, f_lo = 0.0f, f_abs = 0.0f, vb = 0.0f;
                        #pragma unroll 1
                        for (int blk = 0; blk < N_BLK; ++blk) {
                            int32_t s_i = 0, d_i = 0, a_i = 0, ql_i = 0, qh_i = 0;
                            for (int j = 0; j < 8; ++j) {
                                const int w = blk * 8 + j; int32_t qv = 0; uint32_t ql = 0u, qh = 0u;
                                memcpy(&qv, qp.qs + w * 4, 4); halo_q2_split_u8x4(qv, ql, qh);
                                const int32_t aq = halo_abs_i8x4(qv);
                                s_i = ggml_cuda_dp4a(qv, s_sm[bf][w], s_i); d_i = ggml_cuda_dp4a(aq, s_df[bf][w], d_i); a_i = ggml_cuda_dp4a(aq, s_mx[bf][w], a_i);
                                ql_i = halo_udot4(ql, s_d2[bf][w], ql_i); qh_i = halo_udot4(qh, s_d2[bf][w], qh_i);
                            }
                            const float sb = qp.d_log2[blk] * s_bd[bf][blk];
                            f_hi = fmaf(sb, (float)((s_i + d_i) >> 1), f_hi); f_lo = fmaf(sb, (float)((s_i - d_i) >> 1), f_lo);
                            f_abs = fmaf(fabsf(sb), (float)a_i, f_abs); vb = fmaf(0.25f * sb * sb, (float)(ql_i + (qh_i << 8)), vb);
                        }
                        u_b[b] = halo_up_f32(halo_up_f32(fmaf(HALO_BOX_EPS, f_abs, f_hi)) + 4.0f * FLT_MIN);
                        lh[b] = 4.0f + fminf(u_b[b], 0.5f * (f_lo + f_hi) + (HALO_LN2 / 6.0f) * vb);
                        ml = fmaxf(ml, lh[b]);
                    }
                    for (int b = 0; b < 4; ++b) wl += exp2f(lh[b] - ml);
                    const float b_up = halo_up_f32(4.0f + halo_lse2_up_pair(halo_lse2_up_pair(u_b[0], u_b[1]), halo_lse2_up_pair(u_b[2], u_b[3]))), l_c = ml + log2f(wl);
                    const size_t sc_idx = ((size_t)(r0 + r) * n_heads + hq) * (size_t)chunk_cap + (size_t)(k0 + p);
                    if (s_cbad[p] || qbad || !isfinite(b_up) || !isfinite(l_c)) { atomicOr(error, GGML_HALO_STATUS_ERROR); score_lc[sc_idx] = NAN; score_bup[sc_idx] = NAN; }
                    else { score_lc[sc_idx] = l_c; score_bup[sc_idx] = b_up; }
                }
            }
#endif
            __syncthreads();
        }
    }
}

// Per-(hq_group, row) parallel top-64 selector ranked by full hot+cold log-prob share + exact cert/residual_ub (SoA 3-scan). Grid: (n_heads/G, n_exact), Block: (256).
template <int G>
__global__ void halo_select_bg_kernel(
    float * __restrict__ score_lc, const float * __restrict__ score_bup, const float2 * __restrict__ hot_meta,
    const uint8_t * const * __restrict__ chunk_ptrs, const int32_t * __restrict__ row_slot_ids,
    const int32_t * __restrict__ slot_offsets, const int32_t * __restrict__ slot_counts,
    int n_exact, int row_off, int n_slots, int n_kv_heads, int gqa, int chunk_cap, int lyr, int row_cap, float eps,
    int32_t * __restrict__ zoom_idx, int32_t * __restrict__ zoom_cnt, float * __restrict__ residual_ub,
    uint32_t * __restrict__ status, uint32_t * __restrict__ any_zoom, uint32_t * __restrict__ error,
    const int32_t * __restrict__ slot_chunk_ids = nullptr
) {
    const int hq0 = (int)blockIdx.x * G, r_idx = blockIdx.y, local_row = row_off + r_idx, tid = threadIdx.x;
    const int n_heads = n_kv_heads * gqa, wave = tid >> 5, lane = tid & 31;
    if (r_idx >= n_exact) return;
    const int slot = row_slot_ids[local_row], cnt = (slot >= 0 && slot < n_slots) ? slot_counts[slot] : 0, off = (slot >= 0 && slot < n_slots) ? slot_offsets[slot] : 0;
    if (cnt <= 0) { if (tid < G) { const size_t i = ((size_t)lyr * row_cap + local_row) * n_heads + (hq0 + tid); zoom_cnt[i] = 0; residual_ub[i] = -FLT_MAX; status[i] = 0u; } return; }

    __shared__ HaloGroupItem s_top[256];
    __shared__ uint32_t s_in_zoom[HALO_BITMASK_WORDS], s_bad, s_any_beat;
    __shared__ float s_ztot[G], s_wred_m[G][8], s_wred[G][8];
    __shared__ int32_t s_zcnt[G], s_kept, s_mapped;

    const size_t sc_base = ((size_t)r_idx * n_heads + hq0) * (size_t)chunk_cap;
    if (tid == 0) { s_bad = 0u; s_mapped = 0; s_any_beat = 0u; } __syncthreads();

    // Pass 1: fused online (max, sum) over score_lc only (eliminates separate max/sum passes + chunk_ptrs gather).
    float mp[G], ls[G]{}; for (int g = 0; g < G; ++g) mp[g] = -FLT_MAX;
    bool bad_t = false;
    for (int k = tid; k < cnt; k += 256) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const float lc = score_lc[sc_base + (size_t)g * chunk_cap + k];
            if (!isfinite(lc)) { bad_t = true; }
            else if (lc > mp[g]) {
                ls[g] = (mp[g] > HALO_NEG_SENTINEL ? ls[g] * exp2f(mp[g] - lc) : 0.0f) + 1.0f;
                mp[g] = lc;
            } else {
                ls[g] += exp2f(lc - mp[g]);
            }
        }
    }
    if (bad_t) atomicOr(&s_bad, 1u);
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        for (int sh = 16; sh > 0; sh >>= 1) {
            const float mo = __shfl_xor(mp[g], sh, 32), lo = __shfl_xor(ls[g], sh, 32);
            if (mo > mp[g]) {
                ls[g] = (mp[g] > HALO_NEG_SENTINEL ? ls[g] * exp2f(mp[g] - mo) : 0.0f) + lo;
                mp[g] = mo;
            } else if (mo > HALO_NEG_SENTINEL) {
                ls[g] += lo * exp2f(mo - mp[g]);
            }
        }
        if (lane == 0) { s_wred_m[g][wave] = mp[g]; s_wred[g][wave] = ls[g]; }
    }
    __syncthreads();
    if (s_bad) {
        if (tid < G) { const size_t i = ((size_t)lyr * row_cap + local_row) * n_heads + (hq0 + tid); zoom_cnt[i] = 0; residual_ub[i] = -FLT_MAX; status[i] = GGML_HALO_STATUS_ERROR; }
        if (tid == 0) atomicOr(error, GGML_HALO_STATUS_ERROR);
        return;
    }
    if (tid < G) {
        const int g = tid, hq = hq0 + g;
        float m = -FLT_MAX, lt = 0.0f;
        for (int w = 0; w < 8; ++w) {
            const float mo = s_wred_m[g][w], lo = s_wred[g][w];
            if (mo > m) { lt = (m > HALO_NEG_SENTINEL ? lt * exp2f(m - mo) : 0.0f) + lo; m = mo; }
            else if (mo > HALO_NEG_SENTINEL) lt += lo * exp2f(mo - m);
        }
        const float z_cold = (m > HALO_NEG_SENTINEL && lt > 0.0f) ? (m + log2f(lt)) : -FLT_MAX;
        const float2 hm = hot_meta[(size_t)r_idx * n_heads + hq];
        const float z_hot = (hm.y > 0.0f && hm.x > HALO_NEG_SENTINEL && isfinite(hm.x) && isfinite(hm.y)) ? (hm.x + log2f(hm.y)) : -FLT_MAX;
        const float zm = fmaxf(z_hot, z_cold), zlo = fminf(z_hot, z_cold);
        s_ztot[g] = (zm <= HALO_NEG_SENTINEL) ? -FLT_MAX : (zlo <= HALO_NEG_SENTINEL ? zm : (zm + log2f(1.0f + exp2f(zlo - zm))));
    }
    __syncthreads();

    // Pass 2: Top-64 selection + mapped count + bup finiteness check.
    int my_mapped = 0;
    for (int base = 0; base < cnt; ) {
        const int carry = (base == 0) ? 0 : HALO_HEAP_CAP;
        if (tid >= carry) {
            const int k = base + (tid - carry); HaloGroupItem it{-FLT_MAX, -FLT_MAX, -1, -1};
            if (k < cnt) {
                const int uid = slot_chunk_ids ? slot_chunk_ids[off + k] : (off + k);
                if (chunk_ptrs[uid]) {
                    ++my_mapped;
                    float gs = -FLT_MAX, gb = -FLT_MAX; bool bad_k = false;
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const float lc = score_lc[sc_base + (size_t)g * chunk_cap + k];
                        const float bup = score_bup[sc_base + (size_t)g * chunk_cap + k];
                        if (!isfinite(bup)) bad_k = true;
                        gs = fmaxf(gs, (s_ztot[g] > HALO_NEG_SENTINEL) ? (lc - s_ztot[g]) : 0.0f);
                        gb = fmaxf(gb, bup);
                    }
                    if (bad_k) atomicOr(&s_bad, 1u);
                    else it = {gs, gb, uid, k};
                }
            }
            s_top[tid] = it;
            if (base > 0 && it.flat_idx >= 0 && halo_group_better(it, s_top[HALO_HEAP_CAP - 1])) atomicOr(&s_any_beat, 1u);
        }
        __syncthreads();
        const bool do_sort = (base == 0 || s_any_beat != 0u);
        __syncthreads();
        if (tid == 0) s_any_beat = 0u;
        if (do_sort) for (int ks = 2; ks <= 256; ks <<= 1) for (int j = ks >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid && (((tid & ks) == 0) ? halo_group_better(s_top[ixj], s_top[tid]) : halo_group_better(s_top[tid], s_top[ixj]))) { const HaloGroupItem t = s_top[tid]; s_top[tid] = s_top[ixj]; s_top[ixj] = t; }
            __syncthreads();
        }
        __syncthreads();
        base += 256 - carry;
    }
    for (int sh = 16; sh > 0; sh >>= 1) my_mapped += __shfl_xor(my_mapped, sh, 32);
    if (lane == 0) atomicAdd(&s_mapped, my_mapped);
    for (int i = tid; i < HALO_BITMASK_WORDS; i += 256) s_in_zoom[i] = 0u;
    __syncthreads();
    if (s_bad) {
        if (tid < G) { const size_t i = ((size_t)lyr * row_cap + local_row) * n_heads + (hq0 + tid); zoom_cnt[i] = 0; residual_ub[i] = -FLT_MAX; status[i] = GGML_HALO_STATUS_ERROR; }
        if (tid == 0) atomicOr(error, GGML_HALO_STATUS_ERROR);
        return;
    }
    if (tid == 0) s_kept = min(s_mapped, HALO_HEAP_CAP);
    __syncthreads();
    const int kept = s_kept;
    if (tid < kept && s_top[tid].log_id < HALO_BITMASK_CHUNKS) atomicOr(&s_in_zoom[s_top[tid].log_id >> 5], 1u << (s_top[tid].log_id & 31));
    __syncthreads();
    auto in_top = [&](int k) {
        if (k < HALO_BITMASK_CHUNKS) return ((s_in_zoom[k >> 5] >> (k & 31)) & 1u) != 0u;
        for (int j = 0; j < kept; ++j) if (s_top[j].log_id == k) return true;
        return false;
    };

    // Pass 3: residual_ub over score_bup only + finiteness check on unzoomed chunks.
    float rth[G]; for (int g = 0; g < G; ++g) rth[g] = -FLT_MAX;
    bad_t = false;
    for (int k = tid; k < cnt; k += 256) if (!in_top(k)) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const float bup = score_bup[sc_base + (size_t)g * chunk_cap + k];
            if (!isfinite(bup)) bad_t = true;
            else rth[g] = halo_lse2_up_pair(rth[g], bup);
        }
    }
    if (bad_t) atomicOr(&s_bad, 1u);
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        for (int sh = 16; sh > 0; sh >>= 1) rth[g] = halo_lse2_up_pair(rth[g], __shfl_xor(rth[g], sh, 32));
        if (lane == 0) s_wred[g][wave] = rth[g];
    }
    __syncthreads();
    if (s_bad) {
        if (tid < G) { const size_t i = ((size_t)lyr * row_cap + local_row) * n_heads + (hq0 + tid); zoom_cnt[i] = 0; residual_ub[i] = -FLT_MAX; status[i] = GGML_HALO_STATUS_ERROR; }
        if (tid == 0) atomicOr(error, GGML_HALO_STATUS_ERROR);
        return;
    }
    if (tid < G) {
        const int g = tid, hq = hq0 + g;
        const size_t i = ((size_t)lyr * row_cap + local_row) * n_heads + hq;
        float r_ub = -FLT_MAX; for (int w = 0; w < 8; ++w) r_ub = halo_lse2_up_pair(r_ub, s_wred[g][w]);
        const float2 hm = hot_meta[(size_t)r_idx * n_heads + hq];
        const bool hot_ok = (hm.y > 0.0f && hm.x > HALO_NEG_SENTINEL && isfinite(hm.x) && isfinite(hm.y));
        float cert_limit = -FLT_MAX;
        if (hot_ok) {
            const float den = halo_up_f32(1.0f - eps);
            const float ratio = (den > 0.0f) ? halo_down_f32(halo_down_f32(eps * halo_down_f32(hm.y * 0.999f)) / den) : 0.0f;
            if (ratio > 0.0f && isfinite(ratio)) cert_limit = halo_down_f32(hm.x + halo_log2_down_f32(ratio));
        }
        int zcnt = kept;
        while (hot_ok && zcnt > 0) {
            const float cand = halo_lse2_up_pair(r_ub, score_bup[sc_base + (size_t)g * chunk_cap + s_top[zcnt - 1].log_id]);
            if (cand > cert_limit) break; r_ub = cand; --zcnt;
        }
        s_zcnt[g] = zcnt; zoom_cnt[i] = zcnt; residual_ub[i] = r_ub;
        status[i] = GGML_HALO_STATUS_ACTIVE | ((s_mapped > HALO_HEAP_CAP) ? GGML_HALO_STATUS_SATURATED : 0u) |
                    ((hot_ok && r_ub <= cert_limit) ? GGML_HALO_STATUS_CERTIFIED : 0u);
        if (zcnt > 0) atomicOr(&any_zoom[lyr], 1u);
    }
    __syncthreads();
    for (int j = tid; j < kept; j += 256) for (int g = 0; g < G; ++g) if (j < s_zcnt[g]) {
        zoom_idx[(((size_t)lyr * row_cap + local_row) * n_heads + (hq0 + g)) * HALO_HEAP_CAP + j] = s_top[j].flat_idx;
        score_lc[sc_base + (size_t)g * chunk_cap + s_top[j].log_id] = -INFINITY;
    }
}

// Split-K direct wire-stream 16-row WMMA BG mean_v fold (reads exact -INFINITY exclusions from score_lc, emits unnormalized partials).
// Grid: (n_heads, HALO_ZOOM_SPLIT, ceil(n_exact/16)), Block: (128).
template <int D>
__global__ __launch_bounds__(128, 2) void halo_bg_fold_wmma_kernel(
    const float * __restrict__ score_lc, const void * const * __restrict__ dcbox_ptrs,
    const int32_t * __restrict__ row_slot_ids, const int32_t * __restrict__ slot_offsets, const int32_t * __restrict__ slot_counts,
    int n_exact, int row_off, int n_slots, int n_kv_heads, int gqa, int chunk_cap, int lyr, int row_cap,
    float * __restrict__ sp_acc, float2 * __restrict__ sp_meta, const uint32_t * __restrict__ status, uint32_t * __restrict__ error,
    const int32_t * __restrict__ slot_chunk_ids = nullptr
) {
    constexpr int VT = D / 64, D_WAVE = D / 4;
    using f16x16 = _Float16 __attribute__((ext_vector_type(16))); using f32x8 = float __attribute__((ext_vector_type(8)));
    const int hq = blockIdx.x, hkv = hq / gqa, sp = (int)blockIdx.y, r0 = (int)blockIdx.z * HALO_BULK_TILE, n_heads = n_kv_heads * gqa;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4, tile_n = min(HALO_BULK_TILE, n_exact - r0);
    if (tile_n <= 0) return;
    const size_t n_h_tot = (size_t)n_heads * n_exact;

    __shared__ int32_t s_slot[16];
    __shared__ float s_m[16], s_l[16], s_rescale[16];
    __shared__ _Float16 s_w16[16][16], s_mv[16][D];
    __shared__ const typename HaloDcWire<D>::Type * s_mv_src[16];
    __shared__ float s_mvd[16][D / QK8_0];
    __shared__ uint32_t s_row_bad[16], s_mv_bad[16];
    if (tid < 16) s_slot[tid] = (tid < tile_n) ? row_slot_ids[row_off + r0 + tid] : -1;
    __syncthreads();

    uint32_t seen = 0u;
    for (int u = 0; u < tile_n; ++u) {
        if ((seen >> u) & 1u) continue;
        const int cur_slot = s_slot[u]; uint32_t row_mask = 0u;
        for (int w = u; w < tile_n; ++w) if (s_slot[w] == cur_slot) { row_mask |= (1u << w); seen |= (1u << w); }
        const int cnt = (cur_slot >= 0 && cur_slot < n_slots) ? slot_counts[cur_slot] : 0, off = (cur_slot >= 0 && cur_slot < n_slots) ? slot_offsets[cur_slot] : 0;
        const int n_tiles = (cnt + 15) / 16;
        const int t_start = (n_tiles * sp) / HALO_ZOOM_SPLIT, t_end = (n_tiles * (sp + 1)) / HALO_ZOOM_SPLIT;
        const int c_start = t_start * 16, c_end = min(cnt, t_end * 16);
        if (c_start >= c_end) {
            if (tid < tile_n && (row_mask & (1u << tid))) {
                sp_meta[(size_t)sp * n_h_tot + (size_t)(r0 + tid) * n_heads + hq] = make_float2(-FLT_MAX, 0.0f);
            }
            continue;
        }
        if (tid < 16) {
            const size_t i = ((size_t)lyr * row_cap + row_off + r0 + tid) * n_heads + hq;
            s_m[tid] = -FLT_MAX; s_l[tid] = 0.0f; s_rescale[tid] = 1.0f;
            s_row_bad[tid] = ((row_mask & (1u << tid)) && (status[i] & GGML_HALO_STATUS_ERROR)) ? 1u : 0u;
        }
        f32x8 bg_v[VT] = {};
        __syncthreads();
        const int p_lane = tid & 15, r_base = tid >> 4;
        for (int k0 = c_start; k0 < c_end; k0 += 16) {
            const int pn = min(16, c_end - k0);
            halo_load_mean_v_lds<D>(dcbox_ptrs, slot_chunk_ids, off, k0, pn, n_kv_heads, lyr, hkv, tid, s_mv_src, s_mvd, s_mv, s_mv_bad);
            #pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int r = r_base + hr * 8;
                if (hr == 1 && tile_n <= 8) break;
                if (r < tile_n && (row_mask & (1u << r)) && !s_row_bad[r]) {
                    const size_t sc_r = ((size_t)(r0 + r) * n_heads + hq) * (size_t)chunk_cap + (size_t)k0;
                    const float lc = (p_lane < pn) ? score_lc[sc_r + (size_t)p_lane] : -INFINITY;
                    const bool active = (p_lane < pn) && (lc != -INFINITY);
                    const int bad_i = (active && (s_mv_bad[p_lane] || !isfinite(lc))) ? 1 : 0;
                    int bad_any = bad_i;
                    #pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) bad_any |= __shfl_xor(bad_any, sh, 32);
                    float mn = active ? lc : -FLT_MAX;
                    #pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) mn = fmaxf(mn, __shfl_xor(mn, sh, 32));
                    int bg_any = active ? 1 : 0;
                    #pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) bg_any |= __shfl_xor(bg_any, sh, 32);
                    if (bad_any) {
                        if (p_lane == 0) { s_row_bad[r] = 1u; s_rescale[r] = 0.0f; }
                        s_w16[r][p_lane] = (_Float16)0.0f;
                    } else if (!bg_any) {
                        if (p_lane == 0) s_rescale[r] = 1.0f;
                        s_w16[r][p_lane] = (_Float16)0.0f;
                    } else {
                        const float mo = s_m[r], m_new = fmaxf(mo, mn);
                        const float w = active ? exp2f(lc - m_new) : 0.0f;
                        float wsum = w;
                        #pragma unroll
                        for (int sh = 8; sh > 0; sh >>= 1) wsum += __shfl_xor(wsum, sh, 32);
                        s_w16[r][p_lane] = (_Float16)w;
                        if (p_lane == 0) {
                            const float a = (mo > HALO_NEG_SENTINEL) ? exp2f(mo - m_new) : 0.0f;
                            const float lp = s_l[r] * a + wsum;
                            if (!isfinite(m_new) || !isfinite(lp) || !(lp > 0.0f)) {
                                s_row_bad[r] = 1u; s_rescale[r] = 0.0f;
                            } else {
                                s_rescale[r] = a; s_m[r] = m_new; s_l[r] = lp;
                            }
                        }
                    }
                } else {
                    if (p_lane == 0) s_rescale[r] = 1.0f;
                    s_w16[r][p_lane] = (_Float16)0.0f;
                }
            }
            __syncthreads();
#if defined(RDNA3)
            f16x16 a_w;
            #pragma unroll
            for (int p = 0; p < 16; ++p) a_w[p] = s_w16[col][p];
            #pragma unroll
            for (int vt = 0; vt < VT; ++vt) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) bg_v[vt][k] *= s_rescale[hi + k * 2];
                const int d_col = wave * D_WAVE + vt * 16 + col; f16x16 b_v;
                #pragma unroll
                for (int p = 0; p < 16; ++p) b_v[p] = (p < pn) ? s_mv[p][d_col] : (_Float16)0.0f;
                bg_v[vt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_w, b_v, bg_v[vt]);
            }
#else
            #pragma unroll 1
            for (int vt = 0; vt < VT; ++vt) { const int d_col = wave * D_WAVE + vt * 16 + col; for (int k = 0; k < 8; ++k) { const int r = hi + k * 2; float acc = bg_v[vt][k] * s_rescale[r]; for (int p = 0; p < pn; ++p) acc = fmaf((float)s_w16[r][p], (float)s_mv[p][d_col], acc); bg_v[vt][k] = acc; } }
#endif
            __syncthreads();
        }
        #pragma unroll
        for (int vt = 0; vt < VT; ++vt) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = hi + k * 2;
                if (!(row_mask & (1u << r))) continue;
                if (s_l[r] > 0.0f && !isfinite(bg_v[vt][k])) atomicOr(&s_row_bad[r], 1u);
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int vt = 0; vt < VT; ++vt) {
            const int d_col = wave * D_WAVE + vt * 16 + col;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = hi + k * 2; if (!(row_mask & (1u << r))) continue;
                const bool bad_r = (s_row_bad[r] != 0u);
                const bool ok_bg = !bad_r && s_m[r] > HALO_NEG_SENTINEL && s_l[r] > 0.0f && isfinite(s_l[r]);
                const size_t sp_idx = (size_t)sp * n_h_tot + (size_t)(r0 + r) * n_heads + hq;
                sp_acc[sp_idx * D + d_col] = ok_bg ? bg_v[vt][k] : 0.0f;
                if (d_col == 0) {
                    sp_meta[sp_idx] = bad_r ? make_float2(-FLT_MAX, -1.0f) : (ok_bg ? make_float2(s_m[r], s_l[r]) : make_float2(-FLT_MAX, 0.0f));
                    if (bad_r) atomicOr(error, GGML_HALO_STATUS_ERROR);
                }
            }
        }
        __syncthreads();
    }
}

// Reduces HALO_ZOOM_SPLIT BG partials into bg_acc/bg_meta (empty all-zoomed BG is valid; poisoned split fails closed). Grid: (n_heads, n_exact), Block: (D).
template <int D>
__global__ void halo_bg_reduce_kernel(
    const float * __restrict__ sp_acc, const float2 * __restrict__ sp_meta,
    int n_exact, int row_off, int lyr, int row_cap,
    ggml_fp16_t * __restrict__ bg_acc, float2 * __restrict__ bg_meta,
    uint32_t * __restrict__ status, uint32_t * __restrict__ error
) {
    const int hq = blockIdx.x, r_idx = blockIdx.y, d = threadIdx.x, n_heads = gridDim.x;
    if (r_idx >= n_exact) return;
    const size_t i = ((size_t)lyr * row_cap + row_off + r_idx) * n_heads + hq;
    auto fail_row = [&]() {
        bg_acc[i * D + d] = halo_f32_to_fp16(0.0f);
        if (d == 0) { bg_meta[i] = make_float2(-FLT_MAX, 0.0f); status[i] = GGML_HALO_STATUS_ERROR; atomicOr(error, GGML_HALO_STATUS_ERROR); }
    };
    if (status[i] & GGML_HALO_STATUS_ERROR) { fail_row(); return; }
    __shared__ uint32_t s_bad;
    if (d == 0) s_bad = 0u;
    __syncthreads();
    const size_t n_h_tot = (size_t)n_heads * n_exact, out_row = (size_t)r_idx * n_heads + hq;
    float m_max = -FLT_MAX, l_sum = 0.0f, a_sum = 0.0f; bool bad = false;
    for (int s = 0; s < HALO_ZOOM_SPLIT; ++s) {
        const float2 mt = sp_meta[(size_t)s * n_h_tot + out_row];
        if (!isfinite(mt.x) || !isfinite(mt.y) || mt.y < 0.0f || (mt.y > 0.0f && mt.x <= HALO_NEG_SENTINEL)) { bad = true; break; }
        if (mt.y > 0.0f) m_max = fmaxf(m_max, mt.x);
    }
    if (!bad && m_max > HALO_NEG_SENTINEL) for (int s = 0; s < HALO_ZOOM_SPLIT; ++s) {
        const size_t si = (size_t)s * n_h_tot + out_row; const float2 mt = sp_meta[si];
        if (mt.y > 0.0f) { const float e = exp2f(mt.x - m_max); l_sum += e * mt.y; a_sum += e * sp_acc[si * D + d]; }
    }
    const bool any_bg = (!bad && m_max > HALO_NEG_SENTINEL);
    if (bad || (any_bg && (!isfinite(l_sum) || !(l_sum > 0.0f) || !isfinite(a_sum) || !isfinite(a_sum / l_sum)))) atomicOr(&s_bad, 1u);
    __syncthreads();
    if (s_bad) { fail_row(); return; }
    bg_acc[i * D + d] = halo_f32_to_fp16(any_bg ? (a_sum / l_sum) : 0.0f);
    if (d == 0) bg_meta[i] = any_bg ? make_float2(m_max, l_sum) : make_float2(-FLT_MAX, 0.0f);
}

// Coalesced uint4 LDS-staged 2B-row Zoom: 1 Q8_0 K/V read serves G query heads. Grid: (n_exact, SPLIT, n_heads/G) for L2 split broadcast, Block: (D).
template <int D, int G>
__global__ void halo_zoom_attn_kernel(
    const HaloPackedQ * __restrict__ packed_q, const int32_t * __restrict__ zoom_idx,
    const int32_t * __restrict__ zoom_cnt, const uint32_t * __restrict__ any_zoom,
    const uint8_t * const * __restrict__ chunk_ptrs, int total_chunks,
    int n_exact, int row_off, int n_heads, int gqa, int lyr, int row_cap,
    size_t k_plane_off, size_t v_plane_off, size_t plane_stride, float * __restrict__ sp_acc, float2 * __restrict__ sp_meta,
    uint32_t * __restrict__ error
) {
    constexpr int N_BLK = D / QK8_0, SUB_PER_TOK = N_BLK / 2;
    constexpr int KV_U4_N = (HALO_C_TOK * N_BLK * sizeof(block_q8_0)) / 16;
    const int r_idx = blockIdx.x, sp = blockIdx.y, local_row = row_off + r_idx, hq0 = (int)blockIdx.z * G, hkv = hq0 / gqa, tid = threadIdx.x;
    if (r_idx >= n_exact) return;
    const size_t n_h_tot = (size_t)n_heads * n_exact;
    auto poison_split = [&]() {
        if (tid < G) sp_meta[(size_t)sp * n_h_tot + (size_t)r_idx * n_heads + (hq0 + tid)] = make_float2(-FLT_MAX, -1.0f);
        if (tid == 0) atomicOr(error, GGML_HALO_STATUS_ERROR);
    };
    if (!any_zoom[lyr]) {
        if (tid < G) sp_meta[(size_t)sp * n_h_tot + (size_t)r_idx * n_heads + (hq0 + tid)] = make_float2(-FLT_MAX, 0.0f);
        return;
    }
    const int wave_id = tid >> 5, lane_id = tid & 31;
    const size_t k_head_off = k_plane_off + (size_t)hkv * plane_stride, v_head_off = v_plane_off + (size_t)hkv * plane_stride;

    __shared__ uint4 s_kv_u4[KV_U4_N];
    __shared__ int32_t s_q_i32[G][N_BLK][8], s_zcnt[G], s_max_zcnt, s_ref_g;
    __shared__ float s_q_d[G][N_BLK], s_w[G][HALO_C_TOK], s_m_run[G], s_l_run[G], s_alpha[G];
    bool bad_h = false;
    if (tid == 0) {
        int mz = 0, rg = 0;
        for (int g = 0; g < G; ++g) {
            const int z = zoom_cnt[((size_t)lyr * row_cap + local_row) * n_heads + (hq0 + g)];
            if (z < 0 || z > HALO_HEAP_CAP) bad_h = true;
            s_zcnt[g] = z; s_m_run[g] = -FLT_MAX; s_l_run[g] = 0.0f; s_alpha[g] = 0.0f; if (z > mz) { mz = z; rg = g; }
        }
        s_max_zcnt = mz; s_ref_g = rg;
    }
    if (__syncthreads_or(bad_h)) { poison_split(); return; }
    const int c_start = (s_max_zcnt * sp) / HALO_ZOOM_SPLIT, c_end = (s_max_zcnt * (sp + 1)) / HALO_ZOOM_SPLIT;
    if (c_start >= c_end) {
        if (tid < G) sp_meta[(size_t)sp * n_h_tot + (size_t)r_idx * n_heads + (hq0 + tid)] = make_float2(-FLT_MAX, 0.0f);
        return;
    }
    bool bad_q = false;
    for (int g = 0; g < G; ++g) {
        const size_t i_g = ((size_t)lyr * row_cap + local_row) * n_heads + (hq0 + g);
        const int b0_q = (int)(uint8_t)packed_q[i_g].qs[tid];
        const int b1_q = __shfl_xor(b0_q, 1, 32), b2_q = __shfl_xor(b0_q, 2, 32), b3_q = __shfl_xor(b0_q, 3, 32);
        if ((lane_id & 3) == 0) s_q_i32[g][wave_id][lane_id >> 2] = b0_q | (b1_q << 8) | (b2_q << 16) | (b3_q << 24);
        if (lane_id == 0) {
            const float qd = packed_q[i_g].d_log2[wave_id];
            s_q_d[g][wave_id] = qd;
            if (!isfinite(qd) || qd < 0.0f) bad_q = true;
        }
    }
    if (__syncthreads_or(bad_q)) { poison_split(); return; }

    const size_t i_ref = ((size_t)lyr * row_cap + local_row) * n_heads + (hq0 + s_ref_g);
    float acc[G]{}; const int t = tid / SUB_PER_TOK, sub = tid % SUB_PER_TOK, b0 = sub * 2;
    for (int k = c_start; k < c_end; ++k) {
        const int32_t fid = zoom_idx[i_ref * HALO_HEAP_CAP + k];
        const uint8_t * blob = (fid >= 0 && fid < total_chunks) ? chunk_ptrs[fid] : nullptr;
        if (!blob) { poison_split(); return; }
        const uint4 * kg = reinterpret_cast<const uint4 *>(blob + k_head_off);
        for (int j = tid; j < KV_U4_N; j += D) s_kv_u4[j] = kg[j];
        __syncthreads();
        const block_q8_0 * kb0 = reinterpret_cast<const block_q8_0 *>(s_kv_u4) + t * N_BLK + b0, * kb1 = kb0 + 1;
        int32_t kv0[8], kv1[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { memcpy(&kv0[j], kb0->qs + j * 4, 4); memcpy(&kv1[j], kb1->qs + j * 4, 4); }
        const float kd0 = __half2float(kb0->d), kd1 = __half2float(kb1->d);
        const bool bad_kd = (!isfinite(kd0) || !isfinite(kd1));
        for (int g = 0; g < G; ++g) if (k < s_zcnt[g]) {
            int32_t a0 = 0, a1 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { a0 = ggml_cuda_dp4a(s_q_i32[g][b0][j], kv0[j], a0); a1 = ggml_cuda_dp4a(s_q_i32[g][b0 + 1][j], kv1[j], a1); }
            float part = (float)a0 * (kd0 * s_q_d[g][b0]) + (float)a1 * (kd1 * s_q_d[g][b0 + 1]);
            part += __shfl_xor(part, 1, 32);
            if constexpr (D == 256) part += __shfl_xor(part, 2, 32);
            if (sub == 0) s_w[g][t] = part;
        }
        if (__syncthreads_or(bad_kd)) { poison_split(); return; }
        bool bad_sm = false;
        for (int g = wave_id; g < G; g += N_BLK) if (k < s_zcnt[g]) {
            const float s0 = s_w[g][lane_id], s1 = s_w[g][lane_id + 32];
            if (!isfinite(s0) || !isfinite(s1)) bad_sm = true;
            float m_c = fmaxf(s0, s1); for (int sh = 16; sh > 0; sh >>= 1) m_c = fmaxf(m_c, __shfl_xor(m_c, sh, 32));
            const float m_old = s_m_run[g], m_new = fmaxf(m_old, m_c), w0 = exp2f(s0 - m_new), w1 = exp2f(s1 - m_new);
            s_w[g][lane_id] = w0; s_w[g][lane_id + 32] = w1;
            float l_c = w0 + w1; for (int sh = 16; sh > 0; sh >>= 1) l_c += __shfl_xor(l_c, sh, 32);
            if (lane_id == 0) {
                const float alpha = (m_old > HALO_NEG_SENTINEL) ? exp2f(m_old - m_new) : 0.0f;
                const float l_new = s_l_run[g] * alpha + l_c;
                if (!isfinite(m_new) || !isfinite(l_new) || !(l_new > 0.0f)) bad_sm = true;
                s_alpha[g] = alpha; s_m_run[g] = m_new; s_l_run[g] = l_new;
            }
        }
        if (__syncthreads_or(bad_sm)) { poison_split(); return; }
        const uint4 * vg = reinterpret_cast<const uint4 *>(blob + v_head_off);
        for (int j = tid; j < KV_U4_N; j += D) s_kv_u4[j] = vg[j];
        __syncthreads();
        const block_q8_0 * Vc = reinterpret_cast<const block_q8_0 *>(s_kv_u4);
        bool bad_vd = false;
        for (int b = tid; b < HALO_C_TOK * N_BLK; b += D) if (!isfinite(__half2float(Vc[b].d))) bad_vd = true;
        if (__syncthreads_or(bad_vd)) { poison_split(); return; }
        bool act[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) { act[g] = (k < s_zcnt[g]); if (act[g]) acc[g] *= s_alpha[g]; }
        #pragma unroll 4
        for (int tk = 0; tk < HALO_C_TOK; ++tk) {
            const block_q8_0 & vb = Vc[tk * N_BLK + wave_id];
            const float vv = halo_clamp_v_f16(__half2float(vb.d) * (float)vb.qs[lane_id]);
            #pragma unroll
            for (int g = 0; g < G; ++g) if (act[g]) acc[g] = fmaf(s_w[g][tk], vv, acc[g]);
        }
        __syncthreads();
    }
    bool bad_acc = false;
    #pragma unroll
    for (int g = 0; g < G; ++g) if (!isfinite(acc[g])) bad_acc = true;
    if (__syncthreads_or(bad_acc)) { poison_split(); return; }
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const size_t sp_idx = (size_t)sp * n_h_tot + (size_t)r_idx * n_heads + (hq0 + g);
        sp_acc[sp_idx * D + tid] = acc[g];
        if (tid == 0) sp_meta[sp_idx] = make_float2(s_m_run[g], s_l_run[g]);
    }
}

// Reduces HALO_ZOOM_SPLIT partials to zoom_acc/zoom_meta with poisoned-split fail-closed handling. Grid: (n_heads, n_exact), Block: (D).
template <int D>
__global__ void halo_zoom_reduce_kernel(
    const float * __restrict__ sp_acc, const float2 * __restrict__ sp_meta,
    const int32_t * __restrict__ zoom_cnt, const uint32_t * __restrict__ any_zoom,
    int n_exact, int row_off, int lyr, int row_cap,
    ggml_fp16_t * __restrict__ zoom_acc, float2 * __restrict__ zoom_meta,
    uint32_t * __restrict__ status, uint32_t * __restrict__ error
) {
    const int hq = blockIdx.x, r_idx = blockIdx.y, d = threadIdx.x, n_heads = gridDim.x;
    if (r_idx >= n_exact) return;
    const size_t i = ((size_t)lyr * row_cap + row_off + r_idx) * n_heads + hq;
    auto fail_row = [&]() {
        zoom_acc[i * D + d] = halo_f32_to_fp16(0.0f);
        if (d == 0) { zoom_meta[i] = make_float2(-FLT_MAX, 0.0f); status[i] = GGML_HALO_STATUS_ERROR; atomicOr(error, GGML_HALO_STATUS_ERROR); }
    };
    const int zc = zoom_cnt[i];
    if (zc < 0 || zc > HALO_HEAP_CAP) { fail_row(); return; }
    if (zc == 0) { if (d == 0) zoom_meta[i] = make_float2(-FLT_MAX, 0.0f); return; }
    if (any_zoom && !any_zoom[lyr]) { fail_row(); return; }
    __shared__ uint32_t s_bad;
    if (d == 0) s_bad = 0u;
    __syncthreads();
    const size_t n_h_tot = (size_t)n_heads * n_exact, out_row = (size_t)r_idx * n_heads + hq;
    float m_max = -FLT_MAX, l_sum = 0.0f, a_sum = 0.0f; bool bad = false;
    for (int s = 0; s < HALO_ZOOM_SPLIT; ++s) {
        const float2 mt = sp_meta[(size_t)s * n_h_tot + out_row];
        if (!isfinite(mt.x) || !isfinite(mt.y) || mt.y < 0.0f || (mt.y > 0.0f && mt.x <= HALO_NEG_SENTINEL)) { bad = true; break; }
        if (mt.y > 0.0f) m_max = fmaxf(m_max, mt.x);
    }
    if (!bad && m_max > HALO_NEG_SENTINEL) for (int s = 0; s < HALO_ZOOM_SPLIT; ++s) {
        const size_t si = (size_t)s * n_h_tot + out_row; const float2 mt = sp_meta[si];
        if (mt.y > 0.0f) { const float e = exp2f(mt.x - m_max); l_sum += e * mt.y; a_sum += e * sp_acc[si * D + d]; }
    }
    const bool ok = (!bad && m_max > HALO_NEG_SENTINEL && l_sum > 0.0f && isfinite(l_sum));
    if (bad || (zc > 0 && !ok) || (ok && (!isfinite(a_sum) || !isfinite(a_sum / l_sum)))) atomicOr(&s_bad, 1u);
    __syncthreads();
    if (s_bad) { fail_row(); return; }
    zoom_acc[i * D + d] = halo_f32_to_fp16(ok ? (a_sum / l_sum) : 0.0f);
    if (d == 0) zoom_meta[i] = ok ? make_float2(m_max, l_sum) : make_float2(-FLT_MAX, 0.0f);
}

__global__ void halo_mark_layer_complete_kernel(uint64_t * completed_step, int lyr, uint64_t step_id) { __threadfence_system(); completed_step[lyr] = step_id; }
struct HaloDeviceScope {
    int previous = -1; bool selected = false;
    explicit HaloDeviceScope(int dev) { if (hipGetDevice(&previous) == hipSuccess) selected = hipSetDevice(dev) == hipSuccess; }
    ~HaloDeviceScope() { if (previous >= 0) (void)hipSetDevice(previous); }
};

struct HaloStateLayout {
    size_t packed_q, zoom_idx, zoom_cnt, residual_ub, status, any_zoom, zoom_acc, bg_acc, zoom_meta, bg_meta, completed_step, error, total, cells;
    static HaloStateLayout make(int32_t L, int32_t H, int32_t R, int32_t D) {
        HaloStateLayout o{}; o.cells = (size_t)L * R * H; size_t p = 0;
        auto take = [&](size_t b) { size_t off = p; p += halo_align16(b); return off; };
        o.packed_q = take(o.cells * sizeof(HaloPackedQ)); o.zoom_idx = take(o.cells * HALO_HEAP_CAP * sizeof(int32_t));
        o.zoom_cnt = take(o.cells * sizeof(int32_t));     o.residual_ub = take(o.cells * sizeof(float));
        o.status = take(o.cells * sizeof(uint32_t));      o.any_zoom = take((size_t)L * sizeof(uint32_t));
        o.zoom_acc = take(o.cells * (size_t)D * sizeof(ggml_fp16_t)); o.bg_acc = take(o.cells * (size_t)D * sizeof(ggml_fp16_t));
        o.zoom_meta = take(o.cells * sizeof(float2));     o.bg_meta = take(o.cells * sizeof(float2));
        o.completed_step = take((size_t)L * sizeof(uint64_t)); o.error = take(sizeof(uint32_t));
        o.total = p; return o;
    }
};

struct HaloExtBinding { void * dst; const void * src; size_t bytes; bool is_error; };

struct HaloSplitAttnRuntime {
    bool initialized = false, available = false, has_generation = false, has_submitted_work = false;
    int halo_dev = -1, n_ext_bindings = 0;
    uint64_t generation = 0, cached_step_id = 0;
    uint32_t sticky_error = 0;
    hipStream_t s1 = nullptr;
    hipEvent_t q_ready[HALO_EVENT_RING] = {}, hot_ready[HALO_EVENT_RING] = {}, cold_ready[HALO_EVENT_RING] = {};
    uint8_t * state_host = nullptr, * state_mapped = nullptr, * state_mapped_dev0 = nullptr, * meta_host = nullptr, * meta_mapped = nullptr, * io_host = nullptr, * io_mapped = nullptr, * io_mapped_dev0 = nullptr, * dev0_buf = nullptr;
    size_t state_cap = 0, meta_cap = 0, io_cap = 0, scratch_cap = 0, dev0_cap = 0;
    float * scratch = nullptr;
    size_t ptr_off = 0, dcbox_off = 0, offsets_off = 0, counts_off = 0, row_slots_off = 0, slot_ids_off = 0;
    bool has_slot_chunk_ids = false;
    HaloStateLayout layout{};
    HaloExtBinding ext_bindings[HALO_MAX_EXT_BINDINGS] = {};

    ~HaloSplitAttnRuntime() { release(); }

    template <typename T> T * st_ptr(size_t off) const { return reinterpret_cast<T *>(state_mapped + off); }
    template <typename T> T * mt_ptr(size_t off) const { return reinterpret_cast<T *>(meta_mapped + off); }

    bool drain_worker() {
        if (!has_submitted_work) return true; HaloDeviceScope worker(halo_dev);
        if (!worker.selected || !s1 || hipStreamSynchronize(s1) != hipSuccess) { available = false; return false; }
        has_submitted_work = false; return true;
    }
    void sync_external_outputs(const ggml_halo_split_attn_desc * desc) {
        if (state_host) {
            const uint32_t err = *reinterpret_cast<const uint32_t *>(state_host + layout.error);
            for (int i = 0; i < n_ext_bindings; ++i) { const HaloExtBinding & b = ext_bindings[i]; if (b.is_error) *static_cast<uint32_t *>(b.dst) |= err; else memcpy(b.dst, b.src, b.bytes); }
            if (err && desc && desc->step_failed) *desc->step_failed = 1;
        }
        n_ext_bindings = 0;
    }

    void release() {
        if (!initialized) return;
        const bool drained = drain_worker(); bool primary_synced = false;
        { HaloDeviceScope primary(0); if (primary.selected) primary_synced = (hipDeviceSynchronize() == hipSuccess); }
        if (!drained || !primary_synced) { available = false; has_submitted_work = true; return; } // Preserve buffers when drain fails.
        { HaloDeviceScope primary(0); if (primary.selected) { if (dev0_buf) (void)hipFree(dev0_buf); for (int i = 0; i < HALO_EVENT_RING; ++i) { if (q_ready[i]) (void)hipEventDestroy(q_ready[i]); if (hot_ready[i]) (void)hipEventDestroy(hot_ready[i]); q_ready[i] = hot_ready[i] = nullptr; } } }
        if (halo_dev >= 0) { HaloDeviceScope worker(halo_dev); if (worker.selected) { if (state_host) (void)hipHostFree(state_host); if (meta_host) (void)hipHostFree(meta_host); if (io_host) (void)hipHostFree(io_host); if (scratch) (void)hipFree(scratch); for (int i = 0; i < HALO_EVENT_RING; ++i) { if (cold_ready[i]) (void)hipEventDestroy(cold_ready[i]); cold_ready[i] = nullptr; } if (s1) (void)hipStreamDestroy(s1); } }
        state_host = state_mapped = state_mapped_dev0 = meta_host = meta_mapped = io_host = io_mapped = io_mapped_dev0 = dev0_buf = nullptr; scratch = nullptr;
        state_cap = meta_cap = io_cap = scratch_cap = dev0_cap = 0; s1 = nullptr; has_generation = has_submitted_work = available = initialized = false;
        generation = cached_step_id = 0; sticky_error = 0; n_ext_bindings = 0; halo_dev = -1;
    }
    bool init(int primary_dev) {
        if (initialized) return available; initialized = true;
        if (primary_dev != 0 || (halo_dev = ggml_backend_cuda_halo_device()) < 0) return false;
        for (int i = 0; i < HALO_EVENT_RING; ++i) if (hipEventCreateWithFlags(&q_ready[i], hipEventDisableTiming) != hipSuccess || hipEventCreateWithFlags(&hot_ready[i], hipEventDisableTiming) != hipSuccess) return false;
        HaloDeviceScope worker(halo_dev);
        if (worker.selected) {
            int lo_prio = 0, hi_prio = 0;
            bool stream_ok = hipDeviceGetStreamPriorityRange(&lo_prio, &hi_prio) == hipSuccess &&
                             hipStreamCreateWithPriority(&s1, hipStreamNonBlocking, hi_prio) == hipSuccess;
            if (!stream_ok) {
                (void)hipGetLastError();
                stream_ok = hipStreamCreateWithFlags(&s1, hipStreamNonBlocking) == hipSuccess;
            }
            if (stream_ok) { available = true; for (int i = 0; i < HALO_EVENT_RING; ++i) if (hipEventCreateWithFlags(&cold_ready[i], hipEventDisableTiming) != hipSuccess) { available = false; break; } }
        }
        return available;
    }
    bool ensure_mapped(uint8_t *& host, uint8_t *& mapped, size_t & cap, size_t need, bool zero_init) {
        if (need <= cap) return true; if (!drain_worker()) return false;
        if (host) { HaloDeviceScope primary(0); if (!primary.selected || hipDeviceSynchronize() != hipSuccess) return false; }
        HaloDeviceScope worker(halo_dev); if (!worker.selected) return false;
        if (host) (void)hipHostFree(host); host = mapped = nullptr; cap = 0; need = (need + 65535u) & ~size_t(65535u);
        if (hipHostMalloc(reinterpret_cast<void **>(&host), need, hipHostMallocMapped | hipHostMallocPortable) != hipSuccess || hipHostGetDevicePointer(reinterpret_cast<void **>(&mapped), host, 0) != hipSuccess) { if (host) (void)hipHostFree(host); host = mapped = nullptr; (void)hipGetLastError(); return false; }
        if (zero_init) memset(host, 0, need); cap = need; return true;
    }
    bool ensure_buffers(const HaloStateLayout & st, size_t meta_b, size_t io_b, size_t scratch_b, size_t dev0_b) {
        if (st.total > state_cap) state_mapped_dev0 = nullptr;
        if (io_b > io_cap) io_mapped_dev0 = nullptr;
        if (!ensure_mapped(state_host, state_mapped, state_cap, st.total, true) || !ensure_mapped(meta_host, meta_mapped, meta_cap, meta_b, false) || !ensure_mapped(io_host, io_mapped, io_cap, io_b, false)) return false;
        if ((!state_mapped_dev0 && state_host) || (!io_mapped_dev0 && io_host)) {
            HaloDeviceScope primary(0);
            if (!primary.selected) return false;
            if (!state_mapped_dev0 && state_host && hipHostGetDevicePointer(reinterpret_cast<void **>(&state_mapped_dev0), state_host, 0) != hipSuccess) { (void)hipGetLastError(); return false; }
            if (!io_mapped_dev0 && io_host && hipHostGetDevicePointer(reinterpret_cast<void **>(&io_mapped_dev0), io_host, 0) != hipSuccess) { (void)hipGetLastError(); return false; }
        }
        if (scratch_b > scratch_cap) {
            if (!drain_worker()) return false;
            HaloDeviceScope worker(halo_dev); if (!worker.selected) return false;
            if (scratch) (void)hipFree(scratch);
            const size_t grow = scratch_cap >= (128u << 20)
                ? ((std::max(scratch_b + (32u << 20), scratch_cap) + 65535u) & ~size_t(65535u))
                : std::max(scratch_b, scratch_cap ? scratch_cap * 2 : size_t(8u << 20));
            scratch = nullptr; scratch_cap = 0;
            if (hipMalloc(&scratch, grow) != hipSuccess) { (void)hipGetLastError(); return false; }
            scratch_cap = grow;
        }
        if (dev0_b > dev0_cap) { if (dev0_buf) { if (hipDeviceSynchronize() != hipSuccess) return false; (void)hipFree(dev0_buf); } dev0_buf = nullptr; dev0_cap = 0; dev0_b = (dev0_b + 65535u) & ~size_t(65535u); if (hipMalloc(&dev0_buf, dev0_b) != hipSuccess) { (void)hipGetLastError(); return false; } dev0_cap = dev0_b; }
        return true;
    }
    template <typename T> void bind_output(T *& field, size_t off, size_t bytes, bool is_error = false) {
        T * owned = reinterpret_cast<T *>(state_host + off);
        if (!field) { field = owned; return; } if (field == owned) return;
        if (is_error && *reinterpret_cast<uint32_t *>(field)) *reinterpret_cast<uint32_t *>(owned) |= *reinterpret_cast<uint32_t *>(field);
        if (n_ext_bindings < HALO_MAX_EXT_BINDINGS) ext_bindings[n_ext_bindings++] = {field, owned, bytes, is_error};
    }
};

static HaloSplitAttnRuntime & halo_runtime() { static thread_local HaloSplitAttnRuntime rt; return rt; }
static void halo_mark_step_failed(const ggml_halo_split_attn_desc * desc, HaloSplitAttnRuntime & rt) {
    (void)hipGetLastError();
    rt.sticky_error |= GGML_HALO_STATUS_ERROR;
    if (rt.drain_worker() && rt.state_host) {
        *reinterpret_cast<uint32_t *>(rt.state_host + rt.layout.error) |= GGML_HALO_STATUS_ERROR;
    }
    if (desc && desc->step_failed) *desc->step_failed = 1;
}

template <int D, int G>
static void halo_launch_bulk_select_bg(
        HaloSplitAttnRuntime & rt, const float * bulk_scores,
        const ggml_halo_split_attn_desc * desc,
        dim3 grid, int n_bulk, int bulk_row_off, int n_kv, int gqa, int chunk_cap, int lyr, int R) {
    hipLaunchKernelGGL((halo_bulk_select_bg_kernel<D, G>), grid, dim3(128), 0, rt.s1,
        rt.mt_ptr<const void * const>(rt.dcbox_off), bulk_scores, rt.mt_ptr<const uint8_t * const>(rt.ptr_off),
        rt.mt_ptr<const int32_t>(rt.row_slots_off), rt.mt_ptr<const int32_t>(rt.offsets_off), rt.mt_ptr<const int32_t>(rt.counts_off),
        n_bulk, bulk_row_off, desc->n_slots, n_kv, gqa, chunk_cap, lyr, R,
        rt.st_ptr<int32_t>(rt.layout.zoom_idx), rt.st_ptr<int32_t>(rt.layout.zoom_cnt),
        rt.st_ptr<ggml_fp16_t>(rt.layout.bg_acc), rt.st_ptr<float2>(rt.layout.bg_meta),
        rt.st_ptr<float>(rt.layout.residual_ub), rt.st_ptr<uint32_t>(rt.layout.status),
        rt.st_ptr<uint32_t>(rt.layout.any_zoom), rt.st_ptr<uint32_t>(rt.layout.error),
        rt.has_slot_chunk_ids ? rt.mt_ptr<const int32_t>(rt.slot_ids_off) : nullptr);
}

template <int D>
static HaloLayerDispatch halo_begin_layer_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v, float scale) {
    constexpr int N_BLK = D / QK8_0;
    HaloLayerDispatch disp{};
    const ggml_halo_split_attn_desc * desc = g_halo_split_attn_desc;
    if (!desc || !desc->step || desc->n_layers <= 0 || desc->n_rows <= 0 || desc->n_slots <= 0) return disp;
    if (desc->step_failed && *desc->step_failed) return disp;
    HaloStepHeader * step = desc->step;

    const auto * chunk_ptrs = step->chunk_ptrs ? step->chunk_ptrs : desc->chunk_ptrs;
    const auto * dcbox_ptrs = step->dcbox_chunk_ptrs ? step->dcbox_chunk_ptrs : desc->dcbox_chunk_ptrs;
    const auto * row_slots  = step->row_slot_ids ? step->row_slot_ids : desc->row_slot_ids;
    const auto * slot_offs  = step->slot_chunk_offsets ? step->slot_chunk_offsets : desc->slot_chunk_offsets;
    const auto * slot_cnts  = step->slot_chunk_counts ? step->slot_chunk_counts : desc->slot_chunk_counts;
    if (!desc->layer_k_ptrs || !chunk_ptrs || !dcbox_ptrs || !row_slots || !slot_offs || !slot_cnts || desc->total_chunks <= 0) return disp;
    if (desc->active_row_begin < 0 || desc->active_row_end <= desc->active_row_begin || desc->active_row_end > desc->n_rows) return disp;
    if (k->type != GGML_TYPE_Q8_0 || v->type != GGML_TYPE_Q8_0 || q->type != GGML_TYPE_F32 ||
        q->ne[0] != D || q->ne[1] != desc->n_rows || k->ne[2] != desc->n_kv_heads ||
        q->nb[0] != sizeof(float) || (q->nb[1] % sizeof(float)) != 0 || (q->nb[2] % sizeof(float)) != 0 ||
        q->ne[3] != 1) return disp;
    if (desc->head_dim != 0 && desc->head_dim != D) return disp;

    const int n_head = (int)q->ne[2], n_kv = (int)k->ne[2];
    const int n_active = desc->active_row_end - desc->active_row_begin;
    const int gqa = n_kv > 0 ? (n_head / n_kv) : 0;
    const int total_slot_chunks = (step->slot_chunk_ids && step->total_slot_chunks > 0)
        ? step->total_slot_chunks : desc->total_chunks;
    int max_slot_chunks = 0;
    for (int s = 0; s < desc->n_slots; ++s) {
        if (slot_cnts[s] < 0 || slot_offs[s] < 0 || slot_cnts[s] > total_slot_chunks - slot_offs[s]) return disp;
        if (slot_cnts[s] > max_slot_chunks) max_slot_chunks = slot_cnts[s];
    }
    if (ctx.device != 0 || desc->chunk_tokens != HALO_C_TOK || n_kv <= 0 || n_head % n_kv != 0 || gqa < 1 || gqa > 16 ||
        desc->plane_chunk_bytes != (size_t)HALO_C_TOK * N_BLK * sizeof(block_q8_0) ||
        !std::isfinite(step->epsilon) || step->epsilon <= 0.0f || step->epsilon >= 1.0f ||
        step->n_layers != desc->n_layers || step->n_heads != n_head || step->n_kv_heads != n_kv ||
        step->row_cap < n_active || step->slot_cap < desc->n_slots || step->chunk_cap < max_slot_chunks ||
        (step->step_id != 0 && desc->step_id != 0 && step->step_id != desc->step_id)) return disp;

    int lyr = -1; for (int i = 0; i < desc->n_layers; ++i) if (desc->layer_k_ptrs[i] == k->data) { lyr = i; break; }
    if (lyr < 0) return disp;
    bool any_cold = false;
    for (int r = desc->active_row_begin; r < desc->active_row_end; ++r) { const int s = row_slots[r]; if (s >= 0 && s < desc->n_slots && slot_cnts[s] > 0) { any_cold = true; break; } }
    if (!any_cold) return disp;

    HaloSplitAttnRuntime & rt = halo_runtime();
    int prev_dev = -1;
    if (hipGetDevice(&prev_dev) != hipSuccess || prev_dev != ctx.device || !rt.init(ctx.device)) return disp;
    const size_t output_rows = (size_t)n_head * n_active;
    if (output_rows == 0 || output_rows > (size_t)std::numeric_limits<int>::max()) return disp;

    int n_bulk = 0, n_exact = n_active;
    if (n_active > 128 && desc->n_slots <= 64) {
        int32_t slot_rows[64] = {}, bulk_left[64] = {};
        for (int r = 0; r < n_active; ++r) { const int s = row_slots[desc->active_row_begin + r]; if (s >= 0 && s < desc->n_slots) ++slot_rows[s]; }
        for (int s = 0; s < desc->n_slots; ++s) bulk_left[s] = slot_rows[s] > 128 ? slot_rows[s] - 128 : 0;
        int cut = 0;
        while (cut < n_active) {
            const int s = row_slots[desc->active_row_begin + cut];
            if (s < 0 || s >= desc->n_slots || bulk_left[s] <= 0) break;
            --bulk_left[s]; ++cut;
        }
        if (cut > 0) { n_bulk = cut; n_exact = n_active - cut; }
    }

    const int32_t L = step->n_layers, H = step->n_heads, R = step->row_cap;
    const HaloStateLayout st = HaloStateLayout::make(L, H, R, D);
    const size_t cap_rows = (size_t)H * R, exact_rows = (size_t)H * (size_t)n_exact;
    const int bulk_batch = std::min(n_bulk, HALO_BULK_BATCH);
    const size_t ptr_off = 0, dcbox_off = ptr_off + (size_t)desc->total_chunks * sizeof(const uint8_t *);
    const size_t offsets_off = dcbox_off + (size_t)desc->total_chunks * sizeof(const void *);
    const size_t counts_off = offsets_off + (size_t)step->slot_cap * sizeof(int32_t);
    const size_t row_slots_off = counts_off + (size_t)step->slot_cap * sizeof(int32_t);
    const size_t slot_ids_off = row_slots_off + (size_t)R * sizeof(int32_t);
    const bool use_slot_ids = (step->slot_chunk_ids != nullptr && step->total_slot_chunks > 0);
    const size_t slot_ids_b = use_slot_ids ? (size_t)step->total_slot_chunks * sizeof(int32_t) : 0;
    const size_t zoom_scratch_b = n_exact > 0 ? (size_t)HALO_ZOOM_SPLIT * exact_rows * ((size_t)D * sizeof(float) + sizeof(float2)) : 0;
    const size_t score_plane_b = n_exact > 0 ? halo_align16(exact_rows * (size_t)max_slot_chunks * sizeof(float)) : 0;
    const size_t score_scratch_b = 2 * score_plane_b;
    const size_t bulk_score_b = bulk_batch > 0 ? halo_align16((size_t)bulk_batch * H * (size_t)max_slot_chunks * sizeof(float)) : 0;
    if (!rt.ensure_buffers(st, slot_ids_off + slot_ids_b,
            cap_rows * sizeof(float2), score_scratch_b + zoom_scratch_b + bulk_score_b,
            std::max(cap_rows * sizeof(HaloPackedQ), cap_rows * sizeof(float2)))) return disp;

    const uint64_t step_id = step->step_id ? step->step_id : desc->step_id;
    const bool new_gen = (!rt.has_generation || step->generation != rt.generation);
    const bool new_step = (new_gen || rt.cached_step_id != step_id || step_id == 0);
    if (new_gen) {
        if (!rt.drain_worker()) return disp;
        memset(rt.state_host, 0, st.total); rt.layout = st; rt.generation = step->generation;
        rt.has_generation = true; rt.cached_step_id = 0; rt.sticky_error = 0; rt.n_ext_bindings = 0;
    }
    if (new_step) {
        if (!rt.drain_worker()) return disp;
        if (!new_gen && rt.state_host) rt.sticky_error |= *reinterpret_cast<const uint32_t *>(rt.state_host + rt.layout.error);
        rt.layout = st; *reinterpret_cast<uint32_t *>(rt.state_host + rt.layout.error) = rt.sticky_error; rt.n_ext_bindings = 0;
        rt.bind_output(step->packed_q, rt.layout.packed_q, rt.layout.cells * sizeof(HaloPackedQ)); rt.bind_output(step->zoom_idx, rt.layout.zoom_idx, rt.layout.cells * HALO_HEAP_CAP * sizeof(int32_t));
        rt.bind_output(step->zoom_cnt, rt.layout.zoom_cnt, rt.layout.cells * sizeof(int32_t));     rt.bind_output(step->residual_ub, rt.layout.residual_ub, rt.layout.cells * sizeof(float));
        rt.bind_output(step->status, rt.layout.status, rt.layout.cells * sizeof(uint32_t));        rt.bind_output(step->any_zoom, rt.layout.any_zoom, (size_t)L * sizeof(uint32_t));
        rt.bind_output(step->zoom_acc, rt.layout.zoom_acc, rt.layout.cells * (size_t)D * sizeof(ggml_fp16_t)); rt.bind_output(step->bg_acc, rt.layout.bg_acc, rt.layout.cells * (size_t)D * sizeof(ggml_fp16_t));
        rt.bind_output(step->zoom_meta, rt.layout.zoom_meta, rt.layout.cells * sizeof(float2));    rt.bind_output(step->bg_meta, rt.layout.bg_meta, rt.layout.cells * sizeof(float2));
        rt.bind_output(step->completed_step, rt.layout.completed_step, (size_t)L * sizeof(uint64_t)); rt.bind_output(step->error, rt.layout.error, sizeof(uint32_t), true);
        memcpy(rt.meta_host + ptr_off, chunk_ptrs, (size_t)desc->total_chunks * sizeof(const uint8_t *)); memcpy(rt.meta_host + dcbox_off, dcbox_ptrs, (size_t)desc->total_chunks * sizeof(const void *));
        memcpy(rt.meta_host + offsets_off, slot_offs, (size_t)desc->n_slots * sizeof(int32_t)); memcpy(rt.meta_host + counts_off, slot_cnts, (size_t)desc->n_slots * sizeof(int32_t));
        if (use_slot_ids) {
            for (int j = 0; j < step->total_slot_chunks; ++j) {
                const int32_t uid = step->slot_chunk_ids[j];
                if (uid < 0 || uid >= desc->total_chunks) return disp;
            }
            memcpy(rt.meta_host + slot_ids_off, step->slot_chunk_ids, slot_ids_b);
        }
        memcpy(rt.meta_host + row_slots_off, row_slots + desc->active_row_begin, (size_t)n_active * sizeof(int32_t));
        rt.ptr_off = ptr_off; rt.dcbox_off = dcbox_off; rt.offsets_off = offsets_off; rt.counts_off = counts_off; rt.row_slots_off = row_slots_off; rt.slot_ids_off = slot_ids_off; rt.has_slot_chunk_ids = use_slot_ids; rt.cached_step_id = step_id;
    }

    const size_t lyr_off = (size_t)lyr * R * n_head;
    const size_t q_nb1_f32 = q->nb[1] / sizeof(float), q_nb2_f32 = q->nb[2] / sizeof(float);
    const int ev_idx = lyr & (HALO_EVENT_RING - 1);
    const bool direct_short = (n_bulk == 0 && n_active <= 32);
    if (direct_short) {
        halo_pack_q_kernel<D><<<dim3(n_head, n_active), dim3(D), 0, ctx.stream()>>>((const float *)q->data, q_nb1_f32, q_nb2_f32, desc->active_row_begin, n_active, scale * PAGED_ATTN_LOG2E, reinterpret_cast<HaloPackedQ *>(rt.state_mapped_dev0 + rt.layout.packed_q + lyr_off * sizeof(HaloPackedQ)));
        if (hipGetLastError() != hipSuccess || hipEventRecord(rt.q_ready[ev_idx], ctx.stream()) != hipSuccess) return disp;
    } else {
        halo_pack_q_kernel<D><<<dim3(n_head, n_active), dim3(D), 0, ctx.stream()>>>((const float *)q->data, q_nb1_f32, q_nb2_f32, desc->active_row_begin, n_active, scale * PAGED_ATTN_LOG2E, reinterpret_cast<HaloPackedQ *>(rt.dev0_buf));
        if (hipGetLastError() != hipSuccess || hipMemcpyAsync(rt.state_host + rt.layout.packed_q + lyr_off * sizeof(HaloPackedQ), rt.dev0_buf, output_rows * sizeof(HaloPackedQ), hipMemcpyDeviceToHost, ctx.stream()) != hipSuccess || hipEventRecord(rt.q_ready[ev_idx], ctx.stream()) != hipSuccess) return disp;
    }
    const size_t k_plane_off = (size_t)lyr * n_kv * desc->plane_chunk_bytes;
    const size_t v_plane_off = desc->v_chunk_offset + k_plane_off;
    {
        HaloDeviceScope worker(rt.halo_dev);
        if (!worker.selected) return disp;
        uint8_t * scratch_u8 = reinterpret_cast<uint8_t *>(rt.scratch);
        const auto * slot_ids = rt.has_slot_chunk_ids ? rt.mt_ptr<const int32_t>(rt.slot_ids_off) : nullptr;
        if (hipStreamWaitEvent(rt.s1, rt.q_ready[ev_idx], 0) != hipSuccess) { halo_mark_step_failed(desc, rt); return disp; }
        rt.has_submitted_work = true;
        if (n_bulk > 0) {
            auto * bulk_scores = reinterpret_cast<float *>(scratch_u8 + score_scratch_b + zoom_scratch_b);
            const dim3 bulk_score_grid(n_kv, (max_slot_chunks + 15) / 16);
            for (int b0 = 0; b0 < n_bulk; b0 += HALO_BULK_BATCH) {
                const int cur_n = std::min(HALO_BULK_BATCH, n_bulk - b0);
                const int bulk_tiles = (cur_n + HALO_BULK_TILE - 1) / HALO_BULK_TILE;
                const dim3 bulk_grid_kv(n_kv, bulk_tiles);
                const dim3 bulk_grid_q(n_head, bulk_tiles);
                hipLaunchKernelGGL(halo_bulk_score_kernel<D>, bulk_score_grid, dim3(128), 0, rt.s1,
                    rt.st_ptr<const HaloPackedQ>(rt.layout.packed_q), rt.mt_ptr<const void * const>(rt.dcbox_off),
                    rt.mt_ptr<const int32_t>(rt.row_slots_off), rt.mt_ptr<const int32_t>(rt.offsets_off), rt.mt_ptr<const int32_t>(rt.counts_off),
                    cur_n, b0, desc->n_slots, n_kv, gqa, max_slot_chunks, lyr, R, bulk_scores,
                    slot_ids, (b0 == 0) ? rt.st_ptr<uint32_t>(rt.layout.any_zoom) : nullptr);
                if (hipGetLastError() != hipSuccess) { halo_mark_step_failed(desc, rt); return disp; }
                if constexpr (D == 256) {
                    if (gqa == 6) halo_launch_bulk_select_bg<256, 6>(rt, bulk_scores, desc, bulk_grid_kv, cur_n, b0, n_kv, gqa, max_slot_chunks, lyr, R);
                    else          halo_launch_bulk_select_bg<256, 1>(rt, bulk_scores, desc, bulk_grid_q, cur_n, b0, n_kv, gqa, max_slot_chunks, lyr, R);
                } else {
                    halo_launch_bulk_select_bg<128, 1>(rt, bulk_scores, desc, bulk_grid_q, cur_n, b0, n_kv, gqa, max_slot_chunks, lyr, R);
                }
                if (hipGetLastError() != hipSuccess) { halo_mark_step_failed(desc, rt); return disp; }
                hipLaunchKernelGGL(halo_bulk_zoom_wmma_kernel<D>, bulk_grid_q, dim3(128), 0, rt.s1,
                    rt.st_ptr<const HaloPackedQ>(rt.layout.packed_q), rt.mt_ptr<const uint8_t * const>(rt.ptr_off),
                    rt.mt_ptr<const int32_t>(rt.row_slots_off), cur_n, b0, n_kv, gqa, lyr, R, k_plane_off, v_plane_off, desc->plane_chunk_bytes,
                    rt.st_ptr<const int32_t>(rt.layout.zoom_idx), rt.st_ptr<int32_t>(rt.layout.zoom_cnt),
                    rt.st_ptr<ggml_fp16_t>(rt.layout.zoom_acc), rt.st_ptr<float2>(rt.layout.zoom_meta),
                    rt.st_ptr<ggml_fp16_t>(rt.layout.bg_acc), rt.st_ptr<float2>(rt.layout.bg_meta),
                    rt.st_ptr<float>(rt.layout.residual_ub), rt.st_ptr<uint32_t>(rt.layout.status),
                    rt.st_ptr<uint32_t>(rt.layout.error));
                if (hipGetLastError() != hipSuccess) { halo_mark_step_failed(desc, rt); return disp; }
            }
        }
        if (n_exact > 0) {
            hipLaunchKernelGGL(halo_score_dcbox_kernel<D>, dim3(n_kv, (max_slot_chunks + 15) / 16, (n_exact + 15) / 16), dim3(128), 0, rt.s1,
                rt.st_ptr<const HaloPackedQ>(rt.layout.packed_q), rt.mt_ptr<const void * const>(rt.dcbox_off),
                rt.mt_ptr<const int32_t>(rt.row_slots_off), rt.mt_ptr<const int32_t>(rt.offsets_off), rt.mt_ptr<const int32_t>(rt.counts_off),
                n_exact, n_bulk, desc->n_slots, n_kv, gqa, max_slot_chunks, lyr, R,
                reinterpret_cast<float *>(scratch_u8), reinterpret_cast<float *>(scratch_u8 + score_plane_b), rt.st_ptr<uint32_t>(rt.layout.error),
                slot_ids, (n_bulk == 0) ? rt.st_ptr<uint32_t>(rt.layout.any_zoom) : nullptr);
            if (hipGetLastError() != hipSuccess) { halo_mark_step_failed(desc, rt); return disp; }
        } else {
            hipLaunchKernelGGL(halo_mark_layer_complete_kernel, dim3(1), dim3(1), 0, rt.s1, rt.st_ptr<uint64_t>(rt.layout.completed_step), lyr, step_id);
            if (hipGetLastError() != hipSuccess || hipEventRecord(rt.cold_ready[ev_idx], rt.s1) != hipSuccess) { halo_mark_step_failed(desc, rt); return disp; }
        }
    }

    disp = {true, desc->active_row_begin, desc->active_row_end, lyr, ev_idx, n_head, n_kv, D, n_active, R, n_bulk, n_exact, desc->total_chunks, max_slot_chunks, desc->n_slots, output_rows, k_plane_off, v_plane_off, desc->plane_chunk_bytes, score_scratch_b, step->epsilon, step_id, rt.state_mapped_dev0 + rt.layout.zoom_acc + lyr_off * (size_t)D * sizeof(ggml_fp16_t), rt.state_mapped_dev0 + rt.layout.bg_acc + lyr_off * (size_t)D * sizeof(ggml_fp16_t), rt.state_mapped_dev0 + rt.layout.zoom_meta + lyr_off * sizeof(float2), rt.state_mapped_dev0 + rt.layout.bg_meta + lyr_off * sizeof(float2), direct_short ? static_cast<void *>(rt.io_mapped_dev0) : rt.dev0_buf, rt.io_host, direct_short};
    return disp;
}

static HaloLayerDispatch halo_begin_layer(
        ggml_backend_cuda_context & ctx, const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v, float scale) {
    if (!q) return {};
    if (q->ne[0] == 128) return halo_begin_layer_impl<128>(ctx, q, k, v, scale);
    if (q->ne[0] == 256) return halo_begin_layer_impl<256>(ctx, q, k, v, scale);
    return {};
}

template <int D, int G>
static bool halo_finish_exact_g(
        HaloSplitAttnRuntime & rt, const ggml_halo_split_attn_desc * desc, const HaloLayerDispatch & disp,
        float * score_lc, const float * score_bup, float * sp_acc, float2 * sp_meta, size_t hot_off, int gqa) {
    const int n_grp = disp.n_heads / G;
    const int32_t * slot_ids = rt.has_slot_chunk_ids ? rt.mt_ptr<const int32_t>(rt.slot_ids_off) : nullptr;
    hipLaunchKernelGGL(halo_select_bg_kernel<G>, dim3(n_grp, disp.n_exact), dim3(256), 0, rt.s1,
        score_lc, score_bup, reinterpret_cast<const float2 *>(rt.io_mapped + hot_off),
        rt.mt_ptr<const uint8_t * const>(rt.ptr_off), rt.mt_ptr<const int32_t>(rt.row_slots_off),
        rt.mt_ptr<const int32_t>(rt.offsets_off), rt.mt_ptr<const int32_t>(rt.counts_off),
        disp.n_exact, disp.n_bulk, disp.n_slots, disp.n_kv_heads, gqa, disp.chunk_cap, disp.lyr, disp.row_cap, disp.epsilon,
        rt.st_ptr<int32_t>(rt.layout.zoom_idx), rt.st_ptr<int32_t>(rt.layout.zoom_cnt),
        rt.st_ptr<float>(rt.layout.residual_ub), rt.st_ptr<uint32_t>(rt.layout.status),
        rt.st_ptr<uint32_t>(rt.layout.any_zoom), rt.st_ptr<uint32_t>(rt.layout.error), slot_ids);
    if (hipGetLastError() != hipSuccess) { halo_mark_step_failed(desc, rt); return false; }
    hipLaunchKernelGGL(halo_bg_fold_wmma_kernel<D>, dim3(disp.n_heads, HALO_ZOOM_SPLIT, (disp.n_exact + HALO_BULK_TILE - 1) / HALO_BULK_TILE), dim3(128), 0, rt.s1,
        score_lc, rt.mt_ptr<const void * const>(rt.dcbox_off),
        rt.mt_ptr<const int32_t>(rt.row_slots_off), rt.mt_ptr<const int32_t>(rt.offsets_off), rt.mt_ptr<const int32_t>(rt.counts_off),
        disp.n_exact, disp.n_bulk, disp.n_slots, disp.n_kv_heads, gqa, disp.chunk_cap, disp.lyr, disp.row_cap,
        sp_acc, sp_meta, rt.st_ptr<const uint32_t>(rt.layout.status), rt.st_ptr<uint32_t>(rt.layout.error), slot_ids);
    if (hipGetLastError() != hipSuccess) { halo_mark_step_failed(desc, rt); return false; }
    hipLaunchKernelGGL(halo_bg_reduce_kernel<D>, dim3(disp.n_heads, disp.n_exact), dim3(D), 0, rt.s1,
        sp_acc, sp_meta, disp.n_exact, disp.n_bulk, disp.lyr, disp.row_cap,
        rt.st_ptr<ggml_fp16_t>(rt.layout.bg_acc), rt.st_ptr<float2>(rt.layout.bg_meta),
        rt.st_ptr<uint32_t>(rt.layout.status), rt.st_ptr<uint32_t>(rt.layout.error));
    if (hipGetLastError() != hipSuccess) { halo_mark_step_failed(desc, rt); return false; }
    hipLaunchKernelGGL((halo_zoom_attn_kernel<D, G>), dim3(disp.n_exact, HALO_ZOOM_SPLIT, n_grp), dim3(D), 0, rt.s1,
        rt.st_ptr<const HaloPackedQ>(rt.layout.packed_q), rt.st_ptr<const int32_t>(rt.layout.zoom_idx),
        rt.st_ptr<const int32_t>(rt.layout.zoom_cnt), rt.st_ptr<const uint32_t>(rt.layout.any_zoom),
        rt.mt_ptr<const uint8_t * const>(rt.ptr_off), disp.total_chunks,
        disp.n_exact, disp.n_bulk, disp.n_heads, gqa, disp.lyr, disp.row_cap,
        disp.k_plane_off, disp.v_plane_off, disp.plane_stride, sp_acc, sp_meta,
        rt.st_ptr<uint32_t>(rt.layout.error));
    if (hipGetLastError() != hipSuccess) { halo_mark_step_failed(desc, rt); return false; }
    hipLaunchKernelGGL(halo_zoom_reduce_kernel<D>, dim3(disp.n_heads, disp.n_exact), dim3(D), 0, rt.s1,
        sp_acc, sp_meta, rt.st_ptr<const int32_t>(rt.layout.zoom_cnt), rt.st_ptr<const uint32_t>(rt.layout.any_zoom),
        disp.n_exact, disp.n_bulk, disp.lyr, disp.row_cap, rt.st_ptr<ggml_fp16_t>(rt.layout.zoom_acc),
        rt.st_ptr<float2>(rt.layout.zoom_meta), rt.st_ptr<uint32_t>(rt.layout.status), rt.st_ptr<uint32_t>(rt.layout.error));
    if (hipGetLastError() != hipSuccess) { halo_mark_step_failed(desc, rt); return false; }
    return true;
}

template <int D>
static bool halo_finish_layer_impl(
        ggml_backend_cuda_context & ctx, const HaloLayerDispatch & disp,
        const float2 * partial_meta, int n_partitions, int n_rows) {
    HaloSplitAttnRuntime & rt = halo_runtime();
    const ggml_halo_split_attn_desc * desc = g_halo_split_attn_desc;
    if (disp.n_exact > 0) {
        const int gqa = disp.n_heads / disp.n_kv_heads;
        const size_t exact_rows = (size_t)disp.n_heads * disp.n_exact, exact_meta_b = exact_rows * sizeof(float2);
        halo_reduce_hot_meta_kernel<<<dim3(disp.n_heads, disp.n_exact), dim3(32), 0, ctx.stream()>>>(
            partial_meta, disp.n_heads, n_rows, n_partitions, disp.active_row_begin + disp.n_bulk, disp.n_exact,
            static_cast<float2 *>(disp.dev0_hot_meta));
        if (hipGetLastError() != hipSuccess ||
            (!disp.direct_hot_meta && hipMemcpyAsync(disp.host_hot_meta, disp.dev0_hot_meta, exact_meta_b, hipMemcpyDeviceToHost, ctx.stream()) != hipSuccess) ||
            hipEventRecord(rt.hot_ready[disp.ev_idx], ctx.stream()) != hipSuccess) {
            (void)hipStreamSynchronize(ctx.stream()); halo_mark_step_failed(desc, rt); return false;
        }
        const size_t hot_off = static_cast<uint8_t *>(disp.host_hot_meta) - rt.io_host;
        const size_t score_plane_b = disp.score_scratch_b / 2;
        auto * score_lc = reinterpret_cast<float *>(rt.scratch);
        auto * score_bup = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(rt.scratch) + score_plane_b);
        auto * sp_acc = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(rt.scratch) + disp.score_scratch_b);
        auto * sp_meta = reinterpret_cast<float2 *>(sp_acc + (size_t)HALO_ZOOM_SPLIT * exact_rows * D);
        HaloDeviceScope worker(rt.halo_dev);
        if (!worker.selected || hipStreamWaitEvent(rt.s1, rt.hot_ready[disp.ev_idx], 0) != hipSuccess) {
            halo_mark_step_failed(desc, rt); return false;
        }
        bool ok = false;
        if constexpr (D == 256) {
            ok = (gqa == 6)
                ? halo_finish_exact_g<256, 6>(rt, desc, disp, score_lc, score_bup, sp_acc, sp_meta, hot_off, gqa)
                : halo_finish_exact_g<256, 1>(rt, desc, disp, score_lc, score_bup, sp_acc, sp_meta, hot_off, gqa);
        } else {
            ok = (gqa % 4 == 0)
                ? halo_finish_exact_g<128, 4>(rt, desc, disp, score_lc, score_bup, sp_acc, sp_meta, hot_off, gqa)
                : halo_finish_exact_g<128, 1>(rt, desc, disp, score_lc, score_bup, sp_acc, sp_meta, hot_off, gqa);
        }
        if (!ok) return false;
        hipLaunchKernelGGL(halo_mark_layer_complete_kernel, dim3(1), dim3(1), 0, rt.s1,
            rt.st_ptr<uint64_t>(rt.layout.completed_step), disp.lyr, disp.step_id);
        if (hipGetLastError() != hipSuccess || hipEventRecord(rt.cold_ready[disp.ev_idx], rt.s1) != hipSuccess) {
            halo_mark_step_failed(desc, rt); return false;
        }
    }
    if (hipStreamWaitEvent(ctx.stream(), rt.cold_ready[disp.ev_idx], 0) != hipSuccess) {
        (void)hipStreamSynchronize(ctx.stream()); halo_mark_step_failed(desc, rt); return false;
    }
    if (desc && desc->layers_merged) ++*desc->layers_merged;
    return true;
}

static bool halo_finish_layer(
        ggml_backend_cuda_context & ctx, const HaloLayerDispatch & disp,
        const float2 * partial_meta, int n_partitions, int n_rows) {
    if (disp.head_dim == 128) return halo_finish_layer_impl<128>(ctx, disp, partial_meta, n_partitions, n_rows);
    if (disp.head_dim == 256) return halo_finish_layer_impl<256>(ctx, disp, partial_meta, n_partitions, n_rows);
    return false;
}

} // anonymous namespace

bool ggml_backend_cuda_halo_split_attn_active(void) { return g_halo_split_attn_desc != nullptr; }
extern "C" void ggml_backend_cuda_set_halo_split_attn(const struct ggml_halo_split_attn_desc * desc) {
    if (!desc && g_halo_split_attn_desc) {
        HaloSplitAttnRuntime & rt = halo_runtime();
        if (!rt.drain_worker()) {
            rt.sticky_error |= GGML_HALO_STATUS_ERROR;
            rt.n_ext_bindings = 0;
            if (g_halo_split_attn_desc->step_failed) *g_halo_split_attn_desc->step_failed = 1;
        } else {
            rt.sync_external_outputs(g_halo_split_attn_desc);
        }
    }
    g_halo_split_attn_desc = desc;
}
extern "C" void ggml_backend_cuda_release_halo_split_attn(void) { g_halo_split_attn_desc = nullptr; halo_runtime().release(); }
#else
bool ggml_backend_cuda_halo_split_attn_active(void) { return false; }
extern "C" int ggml_backend_cuda_halo_device(void) { return -1; }
static HaloLayerDispatch halo_begin_layer(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, float) { return {}; }
extern "C" void ggml_backend_cuda_set_halo_split_attn(const struct ggml_halo_split_attn_desc * desc) { (void)desc; }
extern "C" void ggml_backend_cuda_release_halo_split_attn(void) {}
#endif // GGML_USE_HIP

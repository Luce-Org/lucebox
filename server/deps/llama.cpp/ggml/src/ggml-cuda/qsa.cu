#include "common.cuh"
#include "qsa.cuh"
#include "gated-norm.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "qsa-decode.cuh"

typedef short v16s __attribute__((ext_vector_type(16)));
typedef short v8s  __attribute__((ext_vector_type(8)));
typedef float v8f  __attribute__((ext_vector_type(8)));

// WMMA operand fragments. gfx11: a lane holds all 16 K values of its A/B row (lanes 16-31 mirror 0-15) and C rows
// 2*e + hi. gfx12: a lane holds K values 8*hi .. 8*hi+7 and C rows 8*hi + e, so C is already in the B layout.
#if defined(RDNA4)
typedef v8s qsa3_frag;
#define qsa3_wmma __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12
#else
typedef v16s qsa3_frag;
#define qsa3_wmma __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
#endif

#define QSA3_L2E 1.4426950408889634f
#define QSA3_G 4

static __device__ __forceinline__ uint16_t qsa3_f2h(const float f) { return __builtin_bit_cast(uint16_t, (_Float16) f); }
static __device__ __forceinline__ float qsa3_h2f(const uint16_t h) { return (float) __builtin_bit_cast(_Float16, h); }

// ------------------------------------------------------------------------------------------------------------
// union builder, kernel A: per query row, check that the (validity-transformed) row is non-decreasing; if not,
// rank-sort it into srow[q] and set sflag[q]. Sentinel 0x7FFFFFFF for invalid (-1 / >= nk) entries.
#define QSA3_SENT 0x7FFFFFFF
__global__ __launch_bounds__(256) void qsa3_rows_kernel(
        const int * __restrict__ ids, const size_t i1, const int ns, const int nk, int * __restrict__ srow, int * __restrict__ sflag) {
    extern __shared__ int ent[];
    __shared__ int unsorted;
    const int q = blockIdx.x, tid = threadIdx.x;
    const int * row = reinterpret_cast<const int *>(reinterpret_cast<const char *>(ids) + (size_t) q * i1);
    for (int j = tid; j < ns; j += 256) { const int key = row[j]; ent[j] = (key >= 0 && key < nk) ? key : QSA3_SENT; }
    if (tid == 0) { unsorted = 0; }
    __syncthreads();
    for (int j = tid; j + 1 < ns; j += 256) { if (ent[j] > ent[j+1]) { unsorted = 1; } }
    __syncthreads();
    if (unsorted) {
        int * dst = srow + (size_t) q * ns;
        for (int j = tid; j < ns; j += 256) {
            const int e = ent[j];
            int rank = 0;
            for (int k = 0; k < ns; ++k) { const int f = ent[k]; rank += (f < e) || (f == e && k < j); }
            dst[rank] = e;
        }
    }
    if (tid == 0) { sflag[q] = unsorted; }
}

// kernel A, compacting variant (default; LUCE_ATTN_PREFILL_LEGACY=1 restores the previous kernels). qsa_decode_ids
// writes every row sorted by block but fills the unused budget with future blocks, i.e. -1 cells *between* the
// selected cells and the tail cells, so the legacy sortedness check fails for every query before position
// indexer_top_k and the O(ns^2) rank sort ran on half the rows (5 ms per layer at p4096). Here the valid entries
// are compacted in order (block scan), the compacted row is written to srow[q] (SENT-padded) and only a row
// that is still out of order is bitonic-sorted in LDS. sflag[q] = 1 always: the merge kernel reads srow.
__global__ __launch_bounds__(256) void qsa3_rows_compact_kernel(
        const int * __restrict__ ids, const size_t i1, const int ns, const int nk, const int sort_size,
        int * __restrict__ srow, int * __restrict__ sflag) {
    extern __shared__ int ent[];   // sort_size ints
    __shared__ int wsum[8];
    __shared__ int unsorted;
    const int q = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int * row = reinterpret_cast<const int *>(reinterpret_cast<const char *>(ids) + (size_t) q * i1);
    const int per = (ns + 255) / 256, j0 = tid * per, j1 = min(ns, j0 + per);
    int cnt = 0;
    for (int j = j0; j < j1; ++j) { const int key = row[j]; cnt += key >= 0 && key < nk; }
    int scan = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const int v = __shfl_up(scan, off); if (lane >= off) { scan += v; } }
    if (lane == 31) { wsum[w] = scan; }
    if (tid == 0) { unsorted = 0; }
    __syncthreads();
    int pos = scan - cnt, total = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { pos += i < w ? wsum[i] : 0; total += wsum[i]; }
    for (int j = j0; j < j1; ++j) { const int key = row[j]; if (key >= 0 && key < nk) { ent[pos++] = key; } }
    for (int j = total + tid; j < sort_size; j += 256) { ent[j] = QSA3_SENT; }
    __syncthreads();
    for (int j = tid; j + 1 < total; j += 256) { if (ent[j] > ent[j+1]) { unsorted = 1; } }
    __syncthreads();
    if (unsorted) {
        for (int width = 2; width <= sort_size; width <<= 1) {
            for (int stride = width >> 1; stride > 0; stride >>= 1) {
                for (int j = tid; j < sort_size; j += 256) {
                    const int peer = j ^ stride;
                    if (peer > j) {
                        const int a = ent[j], b = ent[peer];
                        if ((j & width) == 0 ? a > b : a < b) { ent[j] = b; ent[peer] = a; }
                    }
                }
                __syncthreads();
            }
        }
    }
    int * dst = srow + (size_t) q * ns;
    for (int j = tid; j < ns; j += 256) { dst[j] = ent[j]; }
    if (tid == 0) { sflag[q] = 1; }
}

// kernel B: one workgroup (128 lanes) per group of 4 queries. Lane = key sub-range; the range boundaries are the
// quantiles of the first non-empty row (block aligned), so the work per lane is balanced for the real (sorted,
// similar) rows. Each lane merges the 4 sorted rows inside its range: pass 1 counts, block-wide prefix sum,
// pass 2 writes.
#define QSA3_MERGE_LANES 128
static __device__ __forceinline__ int qsa3_get(const int * __restrict__ p, const int j, const int nk, const bool raw) {
    const int key = p[j];
    return raw ? ((key >= 0 && key < nk) ? key : QSA3_SENT) : key;
}
__global__ __launch_bounds__(QSA3_MERGE_LANES) void qsa3_merge_kernel(
        const int * __restrict__ ids, const size_t i1, const int n_q, const int ns, const int nk,
        const int * __restrict__ srow, const int * __restrict__ sflag,
        uint16_t * __restrict__ ublk, uint16_t * __restrict__ umask, int * __restrict__ ucount, const int cap) {
    extern __shared__ int rows_s[];
    __shared__ int scan_s[QSA3_MERGE_LANES];
    const int lane = threadIdx.x;
    const int g = blockIdx.x;
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        const int q = QSA3_G * g + qi;
        int * dst = rows_s + qi * ns;
        if (q < n_q) {
            const bool rw = sflag[q] == 0;
            const int * src = rw ? reinterpret_cast<const int *>(reinterpret_cast<const char *>(ids) + (size_t) q * i1) : srow + (size_t) q * ns;
            for (int j = lane; j < ns; j += QSA3_MERGE_LANES) { dst[j] = qsa3_get(src, j, nk, rw); }
        } else {
            for (int j = lane; j < ns; j += QSA3_MERGE_LANES) { dst[j] = QSA3_SENT; }
        }
    }
    __syncthreads();
    const int * rp[QSA3_G]; bool raw[QSA3_G]; int cnt[QSA3_G];
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        raw[qi] = false; rp[qi] = rows_s + qi * ns;
        int a = 0, b = ns;
        while (a < b) { const int mid = (a + b) >> 1; if (rp[qi][mid] < QSA3_SENT) { a = mid + 1; } else { b = mid; } }
        cnt[qi] = a;
    }
    int kmax = -1, ref = -1;
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        if (cnt[qi] > 0) { kmax = max(kmax, qsa3_get(rp[qi], cnt[qi] - 1, nk, raw[qi])); if (ref < 0) { ref = qi; } }
    }
    uint16_t * ob = ublk + (size_t) g * cap, * om = umask + (size_t) g * cap;
    if (kmax < 0) { if (lane == 0) { ucount[g] = 0; } return; }
    // lane range [lo, hi) in key space, block aligned, from the reference row's quantiles
    const int rc = cnt[ref];
    const int lo = lane == 0 ? 0 : (qsa3_get(rp[ref], (int) (((long long) rc * lane) / QSA3_MERGE_LANES), nk, raw[ref]) & ~3);
    const int hi = lane == QSA3_MERGE_LANES - 1 ? ((kmax + 4) & ~3)
                 : (qsa3_get(rp[ref], (int) (((long long) rc * (lane + 1)) / QSA3_MERGE_LANES), nk, raw[ref]) & ~3);
    int p[QSA3_G], pe[QSA3_G];
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        int a = 0, b = cnt[qi];
        while (a < b) { const int mid = (a + b) >> 1; if (qsa3_get(rp[qi], mid, nk, raw[qi]) < lo) { a = mid + 1; } else { b = mid; } }
        p[qi] = a; b = cnt[qi];
        while (a < b) { const int mid = (a + b) >> 1; if (qsa3_get(rp[qi], mid, nk, raw[qi]) < hi) { a = mid + 1; } else { b = mid; } }
        pe[qi] = a;
    }
    // pass 1: count union blocks in range
    int n = 0;
    {
        int pp[QSA3_G]; int head[QSA3_G];
#pragma unroll
        for (int qi = 0; qi < QSA3_G; ++qi) { pp[qi] = p[qi]; head[qi] = pp[qi] < pe[qi] ? qsa3_get(rp[qi], pp[qi], nk, raw[qi]) : QSA3_SENT; }
        while (true) {
            int b = QSA3_SENT;
#pragma unroll
            for (int qi = 0; qi < QSA3_G; ++qi) { b = min(b, head[qi]); }
            if (b == QSA3_SENT) { break; }
            b >>= 2;
#pragma unroll
            for (int qi = 0; qi < QSA3_G; ++qi) {
                if (head[qi] != QSA3_SENT && (head[qi] >> 2) == b) {
                    const int * rr = rp[qi];
                    int pn = pp[qi];
                    if ((head[qi] & 3) == 0 && pn + 3 < pe[qi] && rr[pn+3] == head[qi] + 3 && rr[pn+1] == head[qi] + 1 && rr[pn+2] == head[qi] + 2) { pn += 4; }
                    else { do { ++pn; } while (pn < pe[qi] && (rr[pn] >> 2) == b); }
                    pp[qi] = pn; head[qi] = pn < pe[qi] ? rr[pn] : QSA3_SENT;
                }
            }
            ++n;
        }
    }
    scan_s[lane] = n;
    __syncthreads();
    for (int off = 1; off < QSA3_MERGE_LANES; off <<= 1) {
        const int v = lane >= off ? scan_s[lane - off] : 0;
        __syncthreads();
        scan_s[lane] += v;
        __syncthreads();
    }
    const int total = scan_s[QSA3_MERGE_LANES - 1];
    int o = scan_s[lane] - n;
    {
        int head[QSA3_G];
#pragma unroll
        for (int qi = 0; qi < QSA3_G; ++qi) { head[qi] = p[qi] < pe[qi] ? qsa3_get(rp[qi], p[qi], nk, raw[qi]) : QSA3_SENT; }
        while (true) {
            int b = QSA3_SENT;
#pragma unroll
            for (int qi = 0; qi < QSA3_G; ++qi) { b = min(b, head[qi]); }
            if (b == QSA3_SENT) { break; }
            b >>= 2;
            uint32_t mk = 0;
#pragma unroll
            for (int qi = 0; qi < QSA3_G; ++qi) {
                if (head[qi] != QSA3_SENT && (head[qi] >> 2) == b) {
                    const int * rr = rp[qi];
                    int pn = p[qi];
                    if ((head[qi] & 3) == 0 && pn + 3 < pe[qi] && rr[pn+3] == head[qi] + 3 && rr[pn+1] == head[qi] + 1 && rr[pn+2] == head[qi] + 2) { mk |= 0xFu << (4*qi); pn += 4; }
                    else { do { mk |= 1u << (4*qi + (rr[pn] & 3)); ++pn; } while (pn < pe[qi] && (rr[pn] >> 2) == b); }
                    p[qi] = pn; head[qi] = pn < pe[qi] ? rr[pn] : QSA3_SENT;
                }
            }
            ob[o] = (uint16_t) b; om[o] = (uint16_t) mk; ++o;
        }
    }
    if (lane == QSA3_MERGE_LANES - 1) {
        int t = total;
        while (t & 3) { ob[t] = 0; om[t] = 0; ++t; }
        ucount[g] = t;
    }
}

// kernel C (default; LUCE_ATTN_PREFILL_LEGACY=1 restores rows + merge): the whole union in one pass per group.
// Each group scatters its 4 rows' valid keys into an LDS array of 16-bit masks indexed by block (ds_or_b32),
// then compacts the non-zero entries with a block scan: ascending order for free, no row sort, no 4-way merge.
// LDS is nb*4 bytes (20 KB at max-ctx 20480); the launcher falls back to rows + merge past 48 KB.
__global__ __launch_bounds__(256) void qsa3_union_bitmap_kernel(
        const int * __restrict__ ids, const size_t i1, const int n_q, const int ns, const int nk,
        uint16_t * __restrict__ ublk, uint16_t * __restrict__ umask, int * __restrict__ ucount, const int cap) {
    extern __shared__ unsigned bm[];   // nb masks, bit 4*qi + cell
    __shared__ int wsum[8];
    const int g = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int nb = (nk + 3) >> 2;
    for (int b = tid; b < nb; b += 256) { bm[b] = 0u; }
    __syncthreads();
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        const int q = QSA3_G * g + qi;
        if (q < n_q) {
            const int * row = reinterpret_cast<const int *>(reinterpret_cast<const char *>(ids) + (size_t) q * i1);
            for (int j = tid; j < ns; j += 256) {
                const int key = row[j];
                if (key >= 0 && key < nk) { atomicOr(&bm[key >> 2], 1u << (4 * qi + (key & 3))); }
            }
        }
    }
    __syncthreads();
    const int per = (nb + 255) / 256, b0 = tid * per, b1 = min(nb, b0 + per);
    int cnt = 0;
    for (int b = b0; b < b1; ++b) { cnt += bm[b] != 0u; }
    int scan = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const int v = __shfl_up(scan, off); if (lane >= off) { scan += v; } }
    if (lane == 31) { wsum[w] = scan; }
    __syncthreads();
    int pos = scan - cnt, total = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { pos += i < w ? wsum[i] : 0; total += wsum[i]; }
    uint16_t * ob = ublk + (size_t) g * cap, * om = umask + (size_t) g * cap;
    for (int b = b0; b < b1; ++b) { const unsigned m = bm[b]; if (m) { ob[pos] = (uint16_t) b; om[pos] = (uint16_t) m; ++pos; } }
    if (tid == 255) {
        int t = total;
        while (t & 3) { ob[t] = 0; om[t] = 0; ++t; }
        ucount[g] = t;
    }
}

struct qsa3_layout {
    size_t q1, q2, o1, o2, m1;
    int nk, n_q, gqa, cap;
    float scale;
    // GATED: out is F16 [d, head, query] (o1/o2 bytes), gate is the F32 [d, head, query] view (g1 head, g2 query
    // stride bytes) and the store writes gn_f2h_sat(gn_sigmoid(gate) * attn) -- gated_rms_norm_f16_kernel<256, false>.
    const float * gate;
    size_t g1, g2;
};

#if defined(__gfx1151__) || defined(RDNA4) || !defined(__HIP_DEVICE_COMPILE__)
template <bool GATED, int GQA>
__global__ __launch_bounds__(256) void qsa3_attn_kernel(
        const float * __restrict__ q, const uint16_t * __restrict__ pk, const uint16_t * __restrict__ pv,
        const uint16_t * __restrict__ mask, const uint16_t * __restrict__ ublk, const uint16_t * __restrict__ umask,
        const int * __restrict__ ucount, void * __restrict__ out, const qsa3_layout s) {
    constexpr int NROWS  = QSA3_G * GQA;
    constexpr int NTILES = NROWS / 16;
    static_assert(NROWS == NTILES * 16 && NTILES >= 2 && NTILES <= 8, "QSA3 tile geometry");
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, r = lane & 15, hi = lane >> 4;
    const int g = blockIdx.x, kvh = blockIdx.y;
    __shared__ float4 part[NTILES][8][64];
    __shared__ uint4  ptile[NTILES][32];
    __shared__ float  alpha_s[NROWS];
    __shared__ float  l_s[NROWS];

    const size_t nblk = (size_t) s.nk / 4;
    const uint16_t * pkg = pk + (size_t) kvh * nblk * 1024;
    const uint16_t * pvg = pv + (size_t) kvh * nblk * 1024;
    const uint16_t * gblk = ublk + (size_t) g * s.cap;
    const uint16_t * gmsk = umask + (size_t) g * s.cap;
    const int nchunks = ucount[g] >> 2;

    qsa3_frag qf[NTILES][2];
    {
        uint16_t * stage = reinterpret_cast<uint16_t *>(&part[0][0][0]) + w * (NROWS * 32);
        const _Float16 hs = (_Float16) s.scale;
#pragma unroll
        for (int c = 0; c < NROWS / 4; ++c) {
            const int row = 4*c + (lane >> 3), dq = 4 * (lane & 7);
            const int qi = row / GQA, h = row - GQA*qi;
            const int query = QSA3_G * g + qi;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (query < s.n_q) {
                v = *reinterpret_cast<const float4 *>(reinterpret_cast<const char *>(q) + (size_t) query * s.q1 + (size_t) (kvh * s.gqa + h) * s.q2 + (size_t) (32*w + dq) * 4);
            }
            const uint16_t h0 = __builtin_bit_cast(uint16_t, (_Float16) v.x * hs), h1 = __builtin_bit_cast(uint16_t, (_Float16) v.y * hs);
            const uint16_t h2 = __builtin_bit_cast(uint16_t, (_Float16) v.z * hs), h3 = __builtin_bit_cast(uint16_t, (_Float16) v.w * hs);
            *reinterpret_cast<uint2 *>(stage + row * 32 + dq) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NTILES; ++i)
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#if defined(RDNA4)
                qf[i][t] = __builtin_bit_cast(qsa3_frag, *reinterpret_cast<const uint4 *>(stage + (16*i + r) * 32 + 16*t + 8*hi));
#else
                const uint16_t * src = stage + (16*i + r) * 32 + 16*t;
                qf[i][t] = __builtin_bit_cast(v16s, (uint4[2]){*reinterpret_cast<const uint4 *>(src), *reinterpret_cast<const uint4 *>(src + 8)});
#endif
            }
        __syncthreads();
    }
    v8f O[NTILES][2];
#pragma unroll
    for (int i = 0; i < NTILES; ++i)
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) { O[i][t][e] = 0.f; }
    float m = -INFINITY, l = 0.f;                       // owner state (waves 0..NTILES-1): row 16w + r
    const int own_row = 16*w + r, own_qi = own_row / GQA;
    const int own_query = QSA3_G * g + own_qi;
    const uint16_t * maskq = (mask && w < NTILES && own_query < s.n_q)
        ? reinterpret_cast<const uint16_t *>(reinterpret_cast<const char *>(mask) + (size_t) own_query * s.m1) : nullptr;

    auto load_desc = [&](const int c, uint32_t & b01, uint32_t & b23, uint32_t & m01, uint32_t & m23) {
        const uint2 bb = *reinterpret_cast<const uint2 *>(gblk + 4*c);
        const uint2 mm = *reinterpret_cast<const uint2 *>(gmsk + 4*c);
        b01 = bb.x; b23 = bb.y; m01 = mm.x; m23 = mm.y;
    };
    auto blk_of = [&](const uint32_t b01, const uint32_t b23, const int j) -> int {
        return (int) (((j < 2 ? b01 : b23) >> (16 * (j & 1))) & 0xFFFFu);
    };
    auto load_k = [&](const uint32_t b01, const uint32_t b23, qsa3_frag * kf) {
        const int kb = blk_of(b01, b23, r >> 2);
        const uint16_t * krow = pkg + (size_t) kb * 1024 + (r & 3) * 16 + w * 128;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#if defined(RDNA4)
            kf[t] = __builtin_bit_cast(qsa3_frag, *reinterpret_cast<const uint4 *>(krow + t*64 + 8*hi));
#else
            const uint4 lo  = *reinterpret_cast<const uint4 *>(krow + t*64);
            const uint4 hi4 = *reinterpret_cast<const uint4 *>(krow + t*64 + 8);
            kf[t] = __builtin_bit_cast(v16s, (uint4[2]){lo, hi4});
#endif
        }
    };

    uint32_t b01 = 0, b23 = 0, m01 = 0, m23 = 0;
    qsa3_frag kf[2];
    if (nchunks > 0) { load_desc(0, b01, b23, m01, m23); load_k(b01, b23, kf); }

    for (int c = 0; c < nchunks; ++c) {
        v8f sc[NTILES];
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { sc[i][e] = 0.f; }
#pragma unroll
            for (int t = 0; t < 2; ++t) { sc[i] = qsa3_wmma(kf[t], qf[i][t], sc[i]); }
        }
        qsa3_frag vf[2];
        {
#if defined(RDNA4)
            const int kb0 = blk_of(b01, b23, 2*hi), kb1 = blk_of(b01, b23, 2*hi + 1);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int d = 32*w + 16*t + r;
                const uint2 v0 = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb0 * 1024 + d * 4);
                const uint2 v1 = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb1 * 1024 + d * 4);
                vf[t] = __builtin_bit_cast(qsa3_frag, (uint2[2]){v0, v1});
            }
#else
            const int kb0 = blk_of(b01, b23, 0), kb1 = blk_of(b01, b23, 1), kb2 = blk_of(b01, b23, 2), kb3 = blk_of(b01, b23, 3);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int d = 32*w + 16*t + r;
                const uint2 v0 = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb0 * 1024 + d * 4);
                const uint2 v1 = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb1 * 1024 + d * 4);
                const uint2 v2 = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb2 * 1024 + d * 4);
                const uint2 v3 = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb3 * 1024 + d * 4);
                vf[t] = __builtin_bit_cast(v16s, (uint2[4]){v0, v1, v2, v3});
            }
#endif
        }
        // --- prefetch next chunk's descriptor and K fragments ---
        uint32_t nb01 = 0, nb23 = 0, nm01 = 0, nm23 = 0;
        qsa3_frag kfn[2];
        if (c + 1 < nchunks) { load_desc(c + 1, nb01, nb23, nm01, nm23); load_k(nb01, nb23, kfn); }
        else { kfn[0] = kf[0]; kfn[1] = kf[1]; }
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
            if (i != w) {
                part[i][w][lane*2+0] = make_float4(sc[i][0], sc[i][1], sc[i][2], sc[i][3]);
                part[i][w][lane*2+1] = make_float4(sc[i][4], sc[i][5], sc[i][6], sc[i][7]);
            }
        }
        __syncthreads();
        if (w < NTILES) {
            float scf[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) { scf[e] = 0.f; }
#pragma unroll
            for (int w2 = 0; w2 < 8; ++w2) {
                if (w2 == w) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { scf[e] += sc[w][e]; }
                } else {
                    const float4 a = part[w][w2][lane*2+0], b = part[w][w2][lane*2+1];
                    scf[0] += a.x; scf[1] += a.y; scf[2] += a.z; scf[3] += a.w; scf[4] += b.x; scf[5] += b.y; scf[6] += b.z; scf[7] += b.w;
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(RDNA4)
                const int j = 2*hi + (e >> 2), cc = e & 3;
#else
                const int j = e >> 1, cc = 2*(e & 1) + hi;
#endif
                const uint32_t mk = ((j < 2 ? m01 : m23) >> (16 * (j & 1))) & 0xFFFFu;
                const bool kv = (mk >> (own_qi * 4 + cc)) & 1u;
                if (maskq && kv) { scf[e] += qsa3_h2f(maskq[4 * blk_of(b01, b23, j) + cc]); }
                if (!kv) { scf[e] = -INFINITY; }
            }
            float mloc = scf[0];
#pragma unroll
            for (int e = 1; e < 8; ++e) { mloc = fmaxf(mloc, scf[e]); }
            mloc = fmaxf(mloc, __shfl_xor(mloc, 16));
            const float mnew  = fmaxf(m, mloc);
            const float alpha = mnew == -INFINITY ? 1.f : exp2f((m - mnew) * QSA3_L2E);
            float p[8], ls = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) { p[e] = mnew == -INFINITY ? 0.f : exp2f((scf[e] - mnew) * QSA3_L2E); ls += p[e]; }
            ls += __shfl_xor(ls, 16);
            l = l * alpha + ls;
            m = mnew;
#if defined(RDNA4)
            // this lane's keys 8*hi .. 8*hi+7 of row r are its PV B fragment as is
            uint32_t pp[4];
#pragma unroll
            for (int e2 = 0; e2 < 4; ++e2) { pp[e2] = (uint32_t) qsa3_f2h(p[2*e2]) | ((uint32_t) qsa3_f2h(p[2*e2+1]) << 16); }
            ptile[w][r*2+hi] = make_uint4(pp[0], pp[1], pp[2], pp[3]);
            if (hi == 0) { alpha_s[own_row] = alpha; }
#else
            uint32_t pp[4], po[4];
#pragma unroll
            for (int e2 = 0; e2 < 4; ++e2) {
                pp[e2] = (uint32_t) qsa3_f2h(p[2*e2]) | ((uint32_t) qsa3_f2h(p[2*e2+1]) << 16);
                po[e2] = (uint32_t) __shfl_xor((int) pp[e2], 16);
            }
            uint16_t ph[16];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t mine  = (e & 1) ? (uint16_t) (pp[e>>1] >> 16) : (uint16_t) (pp[e>>1] & 0xffffu);
                const uint16_t other = (e & 1) ? (uint16_t) (po[e>>1] >> 16) : (uint16_t) (po[e>>1] & 0xffffu);
                ph[2*e]   = hi ? other : mine;
                ph[2*e+1] = hi ? mine  : other;
            }
            if (hi == 0) {
                ptile[w][r*2+0] = make_uint4((uint32_t) ph[0] | ((uint32_t) ph[1] << 16), (uint32_t) ph[2] | ((uint32_t) ph[3] << 16),
                                             (uint32_t) ph[4] | ((uint32_t) ph[5] << 16), (uint32_t) ph[6] | ((uint32_t) ph[7] << 16));
                ptile[w][r*2+1] = make_uint4((uint32_t) ph[8] | ((uint32_t) ph[9] << 16), (uint32_t) ph[10] | ((uint32_t) ph[11] << 16),
                                             (uint32_t) ph[12] | ((uint32_t) ph[13] << 16), (uint32_t) ph[14] | ((uint32_t) ph[15] << 16));
                alpha_s[own_row] = alpha;
            }
#endif
        }
        __syncthreads();
        float al[NTILES];
        bool any_rescale = false;
#pragma unroll
        for (int i = 0; i < NTILES; ++i) { al[i] = alpha_s[16*i + r]; any_rescale |= (al[i] != 1.f); }
        if (__ballot(any_rescale)) {
#pragma unroll
            for (int i = 0; i < NTILES; ++i)
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int e = 0; e < 8; ++e) { O[i][t][e] *= al[i]; }
        }
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
#if defined(RDNA4)
            const qsa3_frag pf = __builtin_bit_cast(qsa3_frag, ptile[i][r*2+hi]);
#else
            const v16s pf = __builtin_bit_cast(v16s, (uint4[2]){ptile[i][r*2+0], ptile[i][r*2+1]});
#endif
#pragma unroll
            for (int t = 0; t < 2; ++t) { O[i][t] = qsa3_wmma(vf[t], pf, O[i][t]); }
        }
        kf[0] = kfn[0]; kf[1] = kfn[1];
        b01 = nb01; b23 = nb23; m01 = nm01; m23 = nm23;
    }

    if (w < NTILES && hi == 0) { l_s[own_row] = l; }
    __syncthreads();
    // output: per tile, stage [16 rows x 32 dims] F32 per wave in LDS (2 KB), then coalesced 16-byte row stores
    float * ostage = reinterpret_cast<float *>(&part[0][0][0]) + w * (16 * 32);
#pragma unroll
    for (int i = 0; i < NTILES; ++i) {
        const float li = l_s[16*i + r];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(RDNA4)
                ostage[r * 32 + 16*t + 8*hi + e] = li > 0.f ? O[i][t][e] / li : 0.f;
#else
                ostage[r * 32 + 16*t + 2*e + hi] = li > 0.f ? O[i][t][e] / li : 0.f;
#endif
            }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int rr = 4*c + (lane >> 3), dq = 4 * (lane & 7);
            const int row = 16*i + rr, qi = row / GQA, h = row - GQA*qi;
            const int query = QSA3_G * g + qi;
            if (query < s.n_q) {
                const float4 o = *reinterpret_cast<const float4 *>(ostage + rr * 32 + dq);
                if constexpr (GATED) {
                    const float4 z = *reinterpret_cast<const float4 *>(reinterpret_cast<const char *>(s.gate) + (size_t) query * s.g2 + (size_t) (kvh * s.gqa + h) * s.g1 + (size_t) (32*w + dq) * 4);
                    uint16_t * dst = reinterpret_cast<uint16_t *>(reinterpret_cast<char *>(out) + (size_t) query * s.o2 + (size_t) (kvh * s.gqa + h) * s.o1) + 32*w + dq;
                    const uint16_t h0 = __half_as_ushort(gn_f2h_sat(gn_sigmoid(z.x) * o.x)), h1 = __half_as_ushort(gn_f2h_sat(gn_sigmoid(z.y) * o.y));
                    const uint16_t h2 = __half_as_ushort(gn_f2h_sat(gn_sigmoid(z.z) * o.z)), h3 = __half_as_ushort(gn_f2h_sat(gn_sigmoid(z.w) * o.w));
                    *reinterpret_cast<uint2 *>(dst) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
                } else {
                    float * dst = reinterpret_cast<float *>(reinterpret_cast<char *>(out) + (size_t) query * s.o2 + (size_t) (kvh * s.gqa + h) * s.o1) + 32*w + dq;
                    *reinterpret_cast<float4 *>(dst) = o;
                }
            }
        }
        __syncthreads();
    }
}
#endif

bool ggml_cuda_flash_attn_ext_qsa_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(RDNA4)
    (void) ctx; (void) dst;
    return false;
#else
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * ids = dst->src[5];
    const auto * packed = dst->src[6], * pv = dst->src[7];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!q || !k || !v || !ids || dst->src[4] || !packed || !pv ||
        (!GGML_CUDA_CC_IS_RDNA3_5(cc) && !GGML_CUDA_CC_IS_RDNA4(cc))) { return false; }
    if (q->ne[1] < 128) { return false; }
    float bias, softcap; memcpy(&bias, (const char *) dst->op_params + 4, 4); memcpy(&softcap, (const char *) dst->op_params + 8, 4);
    const int64_t gqa = k->ne[2] > 0 && q->ne[2] % k->ne[2] == 0 ? q->ne[2] / k->ne[2] : 0;
    if (bias != 0 || softcap != 0 || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
        dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || q->ne[0] != 256 || k->ne[0] != 256 || v->ne[0] != 256 ||
        q->ne[1] < 1 || q->ne[1] > INT_MAX || k->ne[1] < 1 || k->ne[1] > 262144 || k->ne[1] % 4 ||
        k->ne[2] < 1 || (gqa != 8 && gqa != 12 && gqa != 16) || v->ne[2] != k->ne[2] || v->ne[1] != k->ne[1] ||
        q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || q->nb[0] != 4 || k->nb[0] != 2 || v->nb[0] != 2 ||
        ids->nb[0] != 4 || ids->ne[1] < q->ne[1] || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->ne[0] < 1 || ids->ne[0] > 2560 ||
        ids->nb[1] % 4 || uintptr_t(ids->data) % 4 || q->nb[1] % 16 || q->nb[2] % 16 || uintptr_t(q->data) % 16 ||
        !ggml_is_contiguous(dst)) { return false; }
    if (packed->type != GGML_TYPE_F16 || !ggml_is_contiguous(packed) || packed->ne[0] != 16 || packed->ne[1] != 4 ||
        packed->ne[2] != 16 || packed->ne[3] != k->ne[1]/4*k->ne[2] || uintptr_t(packed->data) % 16) { return false; }
    if (pv->type != GGML_TYPE_F16 || !ggml_is_contiguous(pv) || pv->ne[0] != 4 || pv->ne[1] != 256 ||
        pv->ne[2] != k->ne[1]/4*k->ne[2] || pv->ne[3] != 1 || uintptr_t(pv->data) % 8) { return false; }
    return !m || (m->type == GGML_TYPE_F16 && m->nb[0] == 2 && m->ne[0] >= k->ne[1] && m->ne[1] >= q->ne[1] && m->ne[2] == 1 && m->ne[3] == 1);
#endif
}

// Raw launchers, exported so the prefill microbench and the LUCE_TESTS parity test can drive the
// kernels without a ggml graph. The union scratch is: ublk/umask [ngroups x cap] u16, ucount [ngroups],
// srow [n_q x ns], sflag [n_q]; cap = ggml_cuda_qsa3_union_cap(ns).
extern "C" GGML_BACKEND_API int ggml_cuda_qsa3_union_cap(int ns) { return (QSA3_G * ns + 3) & ~3; }

// variant: 0 = legacy rank-sort rows kernel + merge, 1 = compacting rows kernel + merge (phases bit 1 = rows,
// bit 2 = merge), 2 = single bitmap kernel (runs in the merge phase; srow/sflag unused).
extern "C" GGML_BACKEND_API void ggml_cuda_qsa3_union_launch(
        const int * ids, size_t i1, int n_q, int ns, int nk, int * srow, int * sflag,
        uint16_t * ublk, uint16_t * umask, int * ucount, int phases, int rows_variant, cudaStream_t stream) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(RDNA4)
    (void) ids; (void) i1; (void) n_q; (void) ns; (void) nk; (void) srow; (void) sflag; (void) ublk; (void) umask;
    (void) ucount; (void) phases; (void) rows_variant; (void) stream;
#else
    const int ngroups = (n_q + QSA3_G - 1) / QSA3_G;
    const int cap = ggml_cuda_qsa3_union_cap(ns);
    const size_t bm_bytes = (size_t) ((nk + 3) >> 2) * sizeof(unsigned);
    if (rows_variant == 2 && bm_bytes > 48 * 1024) { rows_variant = 1; }
    if (rows_variant == 2) {
        if (phases & 2) {
            qsa3_union_bitmap_kernel<<<dim3(ngroups), dim3(256), bm_bytes, stream>>>(ids, i1, n_q, ns, nk, ublk, umask, ucount, cap);
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }
    if (phases & 1) {
        if (rows_variant == 0) {
            qsa3_rows_kernel<<<dim3(n_q), dim3(256), (size_t) ns * sizeof(int), stream>>>(ids, i1, ns, nk, srow, sflag);
        } else {
            int sort_size = 1;
            while (sort_size < ns) { sort_size <<= 1; }
            qsa3_rows_compact_kernel<<<dim3(n_q), dim3(256), (size_t) sort_size * sizeof(int), stream>>>(
                ids, i1, ns, nk, sort_size, srow, sflag);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    if (phases & 2) {
        qsa3_merge_kernel<<<dim3(ngroups), dim3(QSA3_MERGE_LANES), (size_t) QSA3_G * ns * sizeof(int), stream>>>(
            ids, i1, n_q, ns, nk, srow, sflag, ublk, umask, ucount, cap);
        CUDA_CHECK(cudaGetLastError());
    }
#endif
}

template <bool GATED>
static void qsa3_attn_dispatch(
        const float * q, size_t q1, size_t q2, const uint16_t * pk, const uint16_t * pv, const uint16_t * mask, size_t m1,
        const uint16_t * ublk, const uint16_t * umask, const int * ucount, int n_q, int ns, int nk, int n_kv_head,
        int gqa, float scale, const float * gate, size_t g1, size_t g2, void * out, size_t o1, size_t o2, cudaStream_t stream) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(RDNA4)
    (void) q; (void) q1; (void) q2; (void) pk; (void) pv; (void) mask; (void) m1; (void) ublk; (void) umask; (void) ucount;
    (void) n_q; (void) ns; (void) nk; (void) n_kv_head; (void) gqa; (void) scale; (void) gate; (void) g1; (void) g2;
    (void) out; (void) o1; (void) o2; (void) stream;
#else
    const int ngroups = (n_q + QSA3_G - 1) / QSA3_G;
    qsa3_layout layout{q1, q2, o1, o2, m1, nk, n_q, gqa, ggml_cuda_qsa3_union_cap(ns), scale, gate, g1, g2};
    if (gqa == 8) {
        qsa3_attn_kernel<GATED, 8><<<dim3(ngroups, n_kv_head), dim3(256), 0, stream>>>(q, pk, pv, mask, ublk, umask, ucount, out, layout);
    } else if (gqa == 12) {
        qsa3_attn_kernel<GATED, 12><<<dim3(ngroups, n_kv_head), dim3(256), 0, stream>>>(q, pk, pv, mask, ublk, umask, ucount, out, layout);
    } else if constexpr (!GATED) {
        GGML_ASSERT(gqa == 16);
        qsa3_attn_kernel<false, 16><<<dim3(ngroups, n_kv_head), dim3(256), 0, stream>>>(q, pk, pv, mask, ublk, umask, ucount, out, layout);
    } else {
        GGML_ABORT("unsupported grouped-query ratio for gated QSA");
    }
    CUDA_CHECK(cudaGetLastError());
#endif
}

extern "C" GGML_BACKEND_API void ggml_cuda_qsa3_attn_launch(
        const float * q, size_t q1, size_t q2, const uint16_t * pk, const uint16_t * pv, const uint16_t * mask, size_t m1,
        const uint16_t * ublk, const uint16_t * umask, const int * ucount, int n_q, int ns, int nk, int n_kv_head,
        float scale, float * out, size_t o1, size_t o2, cudaStream_t stream) {
    qsa3_attn_dispatch<false>(q, q1, q2, pk, pv, mask, m1, ublk, umask, ucount, n_q, ns, nk, n_kv_head, 12,
                              scale, nullptr, 0, 0, out, o1, o2, stream);
}

extern "C" GGML_BACKEND_API void ggml_cuda_qsa3_attn_gated_launch(
        const float * q, size_t q1, size_t q2, const uint16_t * pk, const uint16_t * pv, const uint16_t * mask, size_t m1,
        const uint16_t * ublk, const uint16_t * umask, const int * ucount, int n_q, int ns, int nk, int n_kv_head,
        float scale, const float * gate, size_t g1, size_t g2, uint16_t * out, size_t o1, size_t o2, cudaStream_t stream) {
    qsa3_attn_dispatch<true>(q, q1, q2, pk, pv, mask, m1, ublk, umask, ucount, n_q, ns, nk, n_kv_head, 12,
                             scale, gate, g1, g2, out, o1, o2, stream);
}

bool ggml_cuda_qsa_gate_enabled() {
    static const bool enabled = [] { const char * e = getenv("LUCE_ATTN_FUSE_LEGACY"); return !(e && atoi(e)); }();
    return enabled;
}

bool ggml_cuda_flash_attn_ext_qsa_gate_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const ggml_tensor * gated) {
    if (!gated || gated->op != GGML_OP_GATED_RMS_NORM_F16 || gated->src[0] != dst || gated->src[1] != nullptr ||
        !ggml_cuda_flash_attn_ext_qsa_supported(ctx, dst)) { return false; }
    const ggml_tensor * q = dst->src[0], * z = gated->src[2];
    // z: the [d, head, query] F32 view of the [q | gate] projection; 16-byte rows for the float4 gate loads.
    return q->ne[2] / dst->src[1]->ne[2] != 16 &&
        gated->type == GGML_TYPE_F16 && ggml_is_contiguous(gated) && gated->ne[0] == q->ne[0] * q->ne[2] &&
        gated->ne[1] == q->ne[1] && z->type == GGML_TYPE_F32 && z->ne[0] == q->ne[0] && z->ne[1] == q->ne[2] &&
        z->ne[2] == q->ne[1] && z->ne[3] == 1 && z->nb[0] == sizeof(float) && z->nb[1] % 16 == 0 && z->nb[2] % 16 == 0 &&
        uintptr_t(z->data) % 16 == 0;
}

static void qsa_prefill_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * gated);

void ggml_cuda_flash_attn_ext_qsa(ggml_backend_cuda_context & ctx, ggml_tensor * dst) { qsa_prefill_run(ctx, dst, nullptr); }

void ggml_cuda_flash_attn_ext_qsa_gated(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * gated) {
    qsa_prefill_run(ctx, dst, gated);
}

static void qsa_prefill_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * gated) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(RDNA4)
    (void) ctx; (void) dst; (void) gated;
    return;
#else
    const auto * q = dst->src[0], * k = dst->src[1], * m = dst->src[3], * ids = dst->src[5], * pk = dst->src[6], * pv = dst->src[7];
    float scale; memcpy(&scale, dst->op_params, 4);
    const int n_q = (int) q->ne[1], ns = (int) ids->ne[0], nk = (int) k->ne[1];
    const int ngroups = (n_q + QSA3_G - 1) / QSA3_G;
    const int cap = ggml_cuda_qsa3_union_cap(ns);
    ggml_cuda_pool_alloc<uint16_t> ublk(ctx.pool(), (size_t) ngroups * cap);
    ggml_cuda_pool_alloc<uint16_t> umask(ctx.pool(), (size_t) ngroups * cap);
    ggml_cuda_pool_alloc<int>      ucount(ctx.pool(), (size_t) ngroups);
    ggml_cuda_pool_alloc<int>      srow(ctx.pool(), (size_t) n_q * ns);
    ggml_cuda_pool_alloc<int>      sflag(ctx.pool(), (size_t) n_q);
    static const int rows_variant = [] {
        const char * u = getenv("LUCE_ATTN_PREFILL_LEGACY");
        return u && atoi(u) ? 0 : 2;
    }();
    ggml_cuda_qsa3_union_launch((const int *) ids->data, ids->nb[1], n_q, ns, nk, srow.get(), sflag.get(),
                                ublk.get(), umask.get(), ucount.get(), 3, rows_variant, ctx.stream());
    const int gqa = (int) (q->ne[2] / k->ne[2]);
    if (gated != nullptr) {   // sigmoid(gate) * attn -> F16 [d*heads, query] straight from the store
        const ggml_tensor * z = gated->src[2];
        qsa3_attn_dispatch<true>((const float *) q->data, q->nb[1], q->nb[2], (const uint16_t *) pk->data,
                                 (const uint16_t *) pv->data, m ? (const uint16_t *) m->data : nullptr, m ? m->nb[1] : 0,
                                 ublk.get(), umask.get(), ucount.get(), n_q, ns, nk, (int) k->ne[2], gqa, scale,
                                 (const float *) z->data, z->nb[1], z->nb[2],
                                 (uint16_t *) gated->data, (size_t) q->ne[0] * sizeof(uint16_t), gated->nb[1], ctx.stream());
        return;
    }
    qsa3_attn_dispatch<false>((const float *) q->data, q->nb[1], q->nb[2], (const uint16_t *) pk->data,
                              (const uint16_t *) pv->data, m ? (const uint16_t *) m->data : nullptr, m ? m->nb[1] : 0,
                              ublk.get(), umask.get(), ucount.get(), n_q, ns, nk, (int) k->ne[2], gqa, scale,
                              nullptr, 0, 0, (float *) dst->data, dst->nb[1], dst->nb[2], ctx.stream());
#endif
}

static __device__ __forceinline__ double qsa_pool_rope_theta_fp64(int32_t p, float theta_scale, int exp_int) {
    if (exp_int == 0) {
        return (double) p;
    }
    if (exp_int < 0) {
        return (double) p * pow((double) theta_scale, (double) exp_int);
    }
    double base = (double) theta_scale;
    double r = 1.0;
    int e = exp_int;
    while (e) {
        if (e & 1) { r *= base; }
        base *= base;
        e >>= 1;
    }
    return (double) p * r;
}

static __device__ __forceinline__ void qsa_pool_rope_yarn(
        const double theta_extrap, const float freq_scale, const float corr_v0, const float corr_v1,
        const int64_t i0, const float ext_factor, float mscale, float & cos_theta, float & sin_theta) {
    double theta_interp = (double) freq_scale * theta_extrap;
    double theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float y = (i0 / 2 - corr_v0) / max(0.001f, corr_v1 - corr_v0);
        const float ramp_mix = (1.0f - min(1.0f, max(0.0f, y))) * ext_factor;
        theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    const double TAU = 6.2831853071795864769;
    theta -= TAU * floor(theta * (1.0 / TAU));
    cos_theta = cosf((float) theta) * mscale;
    sin_theta = sinf((float) theta) * mscale;
}

static __global__ void __launch_bounds__(256) qsa_pool_norm_rope_set_kernel(
        const ggml_cuda_qsa_pool_norm_rope_set_args a) {
    const int tid = (int) threadIdx.x;
    __shared__ float s_sum[32];
    __shared__ float row[256];

    float x = 0.0f;
    if (tid < a.ncols) {
        const int32_t r0 = a.raw_ids[0];
        const int32_t r1 = a.raw_ids[1];
        const int32_t r2 = a.raw_ids[2];
        const int32_t r3 = a.raw_ids[3];
        const float v0 = r0 >= 0 ? a.raw_cache[(int64_t) r0 * a.raw_stride + tid] : 0.0f;
        const float v1 = r1 >= 0 ? a.raw_cache[(int64_t) r1 * a.raw_stride + tid] : 0.0f;
        const float v2 = r2 >= 0 ? a.raw_cache[(int64_t) r2 * a.raw_stride + tid] : 0.0f;
        const float v3 = r3 >= 0 ? a.raw_cache[(int64_t) r3 * a.raw_stride + tid] : 0.0f;
        {
#pragma clang fp contract(off)
            x = (((v0 + v1) + v2) + v3) * 0.25f;
        }
    }

    float tmp;
    {
#pragma clang fp contract(off)
        tmp = x * x;
    }
    tmp = block_reduce<block_reduce_method::SUM, 256>(tmp, s_sum);
    const float mean = tmp / a.ncols;
    const float scale = rsqrtf(mean + a.eps);
    if (tid < a.ncols) {
        row[tid] = scale * x * a.gamma[tid];
    }
    __syncthreads();

    const int32_t dst_row = a.dst_row[0];
    if (dst_row < 0) {
        return;
    }
    float * dr = a.dst_cache + (int64_t) dst_row * a.dst_stride;
    const int j = tid;
    if (j < a.ncols / 2) {
        const int i0 = 2 * j;
        if (i0 >= a.n_dims) {
            dr[i0 + 0] = row[i0 + 0];
            dr[i0 + 1] = row[i0 + 1];
        } else {
            const int sect_dims = a.sec0 + a.sec1 + a.sec2 + a.sec3;
            const int sec_w = a.sec1 + a.sec0;
            const int sector = j % sect_dims;
            double theta_base = 0.0;
            if (a.is_imrope) {
                if (sector % 3 == 1 && sector < 3 * a.sec1) {
                    theta_base = qsa_pool_rope_theta_fp64(a.pos[1], a.theta_scale, j);
                } else if (sector % 3 == 2 && sector < 3 * a.sec2) {
                    theta_base = qsa_pool_rope_theta_fp64(a.pos[2], a.theta_scale, j);
                } else if (sector % 3 == 0 && sector < 3 * a.sec0) {
                    theta_base = qsa_pool_rope_theta_fp64(a.pos[0], a.theta_scale, j);
                } else {
                    theta_base = qsa_pool_rope_theta_fp64(a.pos[3], a.theta_scale, j);
                }
            } else {
                if (sector < a.sec0) {
                    theta_base = qsa_pool_rope_theta_fp64(a.pos[0], a.theta_scale, j);
                } else if (sector < sec_w) {
                    theta_base = qsa_pool_rope_theta_fp64(a.pos[1], a.theta_scale, j);
                } else if (sector < sec_w + a.sec2) {
                    theta_base = qsa_pool_rope_theta_fp64(a.pos[2], a.theta_scale, j);
                } else {
                    theta_base = qsa_pool_rope_theta_fp64(a.pos[3], a.theta_scale, j);
                }
            }
            float cos_theta = 0.0f, sin_theta = 0.0f;
            qsa_pool_rope_yarn(theta_base, a.freq_scale, a.corr_v0, a.corr_v1, i0, a.ext_factor, a.attn_factor,
                               cos_theta, sin_theta);
            const float x0 = row[j];
            const float x1 = row[j + a.n_dims / 2];
            dr[j]                = x0 * cos_theta - x1 * sin_theta;
            dr[j + a.n_dims / 2] = x0 * sin_theta + x1 * cos_theta;
        }
    }
}

void ggml_cuda_qsa_pool_norm_rope_set(ggml_backend_cuda_context & ctx, const ggml_cuda_qsa_pool_norm_rope_set_args & a) {
    GGML_ASSERT(a.ncols <= 256 && a.ncols % 2 == 0);
    qsa_pool_norm_rope_set_kernel<<<1, 256, 0, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

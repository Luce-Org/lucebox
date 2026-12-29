// GPU top-K + log-prob extraction for DDTree draft distributions.
// See geometric_draft_topk_cuda.h for the contract. Mirrors extract_draft_topk (ddtree.cpp).

#include "geometric_draft_topk_cuda.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace luce::common {

namespace {

constexpr int kMaxK    = 16;    // ddtree_K is 8, the DFlash 2 selector uses 16; K>kMaxK → CPU fallback
constexpr int kBlock   = 256;   // threads per block (power of two for the reduction)
constexpr int kMaxSplit = 128;  // max vocab splits per position (combine-block cap)
constexpr int kSelBlock = 64;   // threads per lane block for fused DFlash2 selector
constexpr int kMaxSelectorRank = 2048;

// The workload is tiny in rows (n_positions ~ 15) but huge in vocab (~152k),
// so it is purely DRAM-bandwidth bound: ~9 MB to read per call. We 
// split each position's vocab scan across `split` blocks (a 2D grid of
// n_positions × split) so the whole device stays busy, then a cheap second
// kernel merges the `split` partials per position into the final top-K.

// Merge two sorted-descending top-K lists (av/ai, bv/bi) into dst (dv/di),
// keeping the K largest; ties resolve toward the lower id. dst may alias av/ai
// safely only via the temporary below, so callers pass a distinct dst when the
// inputs come from shared memory.
template <int K>
__device__ __forceinline__ void merge_topk(const float * av, const int * ai,
                                            const float * bv, const int * bi,
                                            float * dv, int * di) {
    int ia = 0, ib = 0;
#pragma unroll
    for (int k = 0; k < K; k++) {
        bool takeA;
        if      (ib >= K)         takeA = true;
        else if (ia >= K)         takeA = false;
        else if (av[ia] > bv[ib]) takeA = true;
        else if (av[ia] < bv[ib]) takeA = false;
        else                      takeA = (ai[ia] <= bi[ib]);  // tie → lower id
        if (takeA) { dv[k] = av[ia]; di[k] = ai[ia]; ia++; }
        else       { dv[k] = bv[ib]; di[k] = bi[ib]; ib++; }
    }
}

// Fold one logit (raw value `LRAW`, vocab id `ID`) into a thread's running
// online-logsumexp (lmax,lsum) and its register-resident sorted-descending
// top-K (topv,topi). K is a compile-time constant so the unrolled bubble uses
// only fixed indices — the arrays stay in registers instead of spilling to
// local memory the way a data-dependent insertion index would. The new value
// enters at slot K-1 and bubbles up only past strictly-smaller entries, so on
// ties the earlier (lower-id, since ids ascend within a thread) entry wins —
// matching the CPU heap's first-wins behaviour.
#define LUCE_TOPK_CONSUME(LRAW, ID)                                          \
    do {                                                                       \
        const float _l = (LRAW) * inv_t;                                       \
        if (_l > lmax) { lsum = lsum * __expf(lmax - _l) + 1.0f; lmax = _l; }  \
        else           { lsum += __expf(_l - lmax); }                          \
        if (_l > topv[K - 1]) {                                                \
            topv[K - 1] = _l; topi[K - 1] = (ID);                              \
            _Pragma("unroll")                                                  \
            for (int _p = K - 1; _p > 0; --_p) {                               \
                if (topv[_p] > topv[_p - 1]) {                                 \
                    const float _tv = topv[_p];                                \
                    topv[_p] = topv[_p - 1]; topv[_p - 1] = _tv;               \
                    const int _ti = topi[_p];                                  \
                    topi[_p] = topi[_p - 1]; topi[_p - 1] = _ti;               \
                }                                                              \
            }                                                                  \
        }                                                                      \
    } while (0)

// ---- pass 1: per-(position, split) partial logsumexp + local top-K ---------
// Grid: (n_positions, split). Block s of row `row` scans its contiguous vocab
// chunk and writes one partial (max, sum, sorted top-K) to part_* at index
// row*split + s. Contiguous chunks keep the strided per-warp reads coalesced.
// VEC selects 16-byte float4 loads (one coalesced transaction per 4 logits) —
// only used when every row's base pointer is 16-byte aligned (vocab % 4 == 0
// and an aligned tensor); otherwise the scalar path is used.
template <int K, bool VEC>
__global__ void geometric_draft_topk_partial(const float * __restrict__ logits,
                                   int vocab, float inv_t, int split,
                                   float * __restrict__ part_max,
                                   float * __restrict__ part_sum,
                                   float * __restrict__ part_v,
                                   int32_t * __restrict__ part_i) {
    const int row = blockIdx.x;
    const int s   = blockIdx.y;
    const int tid = threadIdx.x;
    const float * __restrict__ li = logits + (size_t)row * vocab;

    float lmax = -FLT_MAX;
    float lsum = 0.0f;
    float topv[K];
    int   topi[K];
#pragma unroll
    for (int k = 0; k < K; k++) { topv[k] = -FLT_MAX; topi[k] = -1; }

    if (VEC) {
        // Partition the float4s of the row into `split` contiguous chunks.
        const int vocab4 = vocab >> 2;                   // # of full float4s
        const int chunk4 = (vocab4 + split - 1) / split;
        const int b4 = s * chunk4;
        const int e4 = min(b4 + chunk4, vocab4);
        const float4 * __restrict__ li4 = reinterpret_cast<const float4 *>(li);
        for (int j4 = b4 + tid; j4 < e4; j4 += kBlock) {
            const float4 f = li4[j4];
            const int base = j4 << 2;
            LUCE_TOPK_CONSUME(f.x, base + 0);
            LUCE_TOPK_CONSUME(f.y, base + 1);
            LUCE_TOPK_CONSUME(f.z, base + 2);
            LUCE_TOPK_CONSUME(f.w, base + 3);
        }
        // Tail elements past the last full float4 (only when vocab % 4 != 0);
        // the last split owns them so no id is scanned twice.
        if (s == split - 1) {
            for (int64_t j = (static_cast<int64_t>(vocab4) << 2) + tid;
                 j < vocab; j += kBlock) {
                LUCE_TOPK_CONSUME(li[j], static_cast<int>(j));
            }
        }
    } else {
        const int64_t chunk = (static_cast<int64_t>(vocab) + split - 1) / split;
        const int64_t begin = static_cast<int64_t>(s) * chunk;
        const int64_t end   = min(begin + chunk, static_cast<int64_t>(vocab));
        for (int64_t j = begin + tid; j < end; j += kBlock) {
            LUCE_TOPK_CONSUME(li[j], static_cast<int>(j));
        }
    }

    // ---- block reduction over kBlock threads ------------------------------
    __shared__ float s_max[kBlock];
    __shared__ float s_sum[kBlock];
    __shared__ float s_topv[kBlock * K];
    __shared__ int32_t s_topi[kBlock * K];

    s_max[tid] = lmax;
    s_sum[tid] = lsum;
#pragma unroll
    for (int k = 0; k < K; k++) {
        s_topv[tid * K + k] = topv[k];
        s_topi[tid * K + k] = topi[k];
    }
    __syncthreads();

    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float am = s_max[tid],          as = s_sum[tid];
            const float bm = s_max[tid + stride], bs = s_sum[tid + stride];
            const float m = fmaxf(am, bm);
            s_sum[tid] = as * __expf(am - m) + bs * __expf(bm - m);
            s_max[tid] = m;

            float dv[K]; int di[K];
            merge_topk<K>(&s_topv[tid * K],            &s_topi[tid * K],
                          &s_topv[(tid + stride) * K], &s_topi[(tid + stride) * K],
                          dv, di);
#pragma unroll
            for (int k = 0; k < K; k++) {
                s_topv[tid * K + k] = dv[k];
                s_topi[tid * K + k] = di[k];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int idx = row * split + s;
        part_max[idx] = s_max[0];
        part_sum[idx] = s_sum[0];
#pragma unroll
        for (int k = 0; k < K; k++) {
            part_v[(size_t)idx * K + k] = s_topv[k];
            part_i[(size_t)idx * K + k] = s_topi[k];
        }
    }
}

#undef LUCE_TOPK_CONSUME

// ---- pass 2: merge the `split` partials per position into the final top-K --
// Grid: n_positions blocks of blockDim = pow2_ceil(split) threads. Thread t
// loads partial t (or an identity when t >= split), then a shared-memory tree
// reduction merges all partials. log_prob[k] = top_v[k] - log_z.
template <int K>
__global__ void geometric_draft_topk_combine(const float * __restrict__ part_max,
                                   const float * __restrict__ part_sum,
                                   const float * __restrict__ part_v,
                                   const int32_t * __restrict__ part_i,
                                   int split,
                                   float * __restrict__ out_lp,
                                   int32_t * __restrict__ out_ids) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;     // blockDim is pow2_ceil(split)

    __shared__ float s_max[kMaxSplit];
    __shared__ float s_sum[kMaxSplit];
    __shared__ float s_topv[kMaxSplit * K];
    __shared__ int32_t s_topi[kMaxSplit * K];

    if (tid < split) {
        const int idx = row * split + tid;
        s_max[tid] = part_max[idx];
        s_sum[tid] = part_sum[idx];
#pragma unroll
        for (int k = 0; k < K; k++) {
            s_topv[tid * K + k] = part_v[(size_t)idx * K + k];
            s_topi[tid * K + k] = part_i[(size_t)idx * K + k];
        }
    } else {
        s_max[tid] = -FLT_MAX;
        s_sum[tid] = 0.0f;
#pragma unroll
        for (int k = 0; k < K; k++) {
            s_topv[tid * K + k] = -FLT_MAX;
            s_topi[tid * K + k] = -1;
        }
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float am = s_max[tid],          as = s_sum[tid];
            const float bm = s_max[tid + stride], bs = s_sum[tid + stride];
            const float m = fmaxf(am, bm);
            s_sum[tid] = as * __expf(am - m) + bs * __expf(bm - m);
            s_max[tid] = m;

            float dv[K]; int di[K];
            merge_topk<K>(&s_topv[tid * K],            &s_topi[tid * K],
                          &s_topv[(tid + stride) * K], &s_topi[(tid + stride) * K],
                          dv, di);
#pragma unroll
            for (int k = 0; k < K; k++) {
                s_topv[tid * K + k] = dv[k];
                s_topi[tid * K + k] = di[k];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float log_z = s_max[0] + logf(s_sum[0]);
#pragma unroll
        for (int k = 0; k < K; k++) {
            out_lp[(size_t)row * K + k]  = s_topv[k] - log_z;
            out_ids[(size_t)row * K + k] = s_topi[k];
        }
    }
}

// Each worker owns its persistent scratch. Device changes and thread exit
// release allocations on their owning device without touching another worker.
struct Scratch;

struct ScratchRegistry {
    std::mutex mu;
    std::vector<Scratch *> items;
};

ScratchRegistry & scratch_registry() {
    static ScratchRegistry * reg = new ScratchRegistry();
    return *reg;
}

struct Scratch {
    std::mutex mu;
    int       device   = -1;
    size_t    cap       = 0;       // output elements (n_positions*K)
    size_t    part_cap  = 0;       // partial-list elements (n_positions*split*kMaxK)
    size_t    sel_lanes_cap = 0;   // selector last_tokens capacity
    size_t    sel_out_cap   = 0;   // selector out_tokens capacity
    float *   d_lp      = nullptr;
    int32_t * d_ids     = nullptr;
    float *   d_pmax    = nullptr; // [n_positions*split]
    float *   d_psum    = nullptr; // [n_positions*split]
    float *   d_pv      = nullptr; // [n_positions*split*kMaxK]
    int32_t * d_pi      = nullptr; // [n_positions*split*kMaxK]
    int32_t * d_last_tokens = nullptr;
    int32_t * d_out_tokens  = nullptr;
    int32_t * h_pinned_last = nullptr;
    int32_t * h_pinned_out  = nullptr;
    size_t    tree_ids_cap  = 0;
    size_t    tree_root_cap = 0;
    size_t    tree_cond_cap = 0;
    float *   d_tree_root   = nullptr;
    float *   d_tree_cond   = nullptr;
    int32_t * h_pinned_tree_ids  = nullptr;
    float *   h_pinned_tree_root = nullptr;
    float *   h_pinned_tree_cond = nullptr;

    Scratch() {
        auto & reg = scratch_registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.items.push_back(this);
    }
    Scratch(const Scratch &) = delete;
    Scratch & operator=(const Scratch &) = delete;
    ~Scratch() {
        {
            auto & reg = scratch_registry();
            std::lock_guard<std::mutex> lk(reg.mu);
            reg.items.erase(std::remove(reg.items.begin(), reg.items.end(), this), reg.items.end());
        }
        std::lock_guard<std::mutex> lk(mu);
        reset();
    }

    void reset() {
        if (device < 0) return;
        int previous = -1;
        (void)cudaGetDevice(&previous);
        if (previous != device) (void)cudaSetDevice(device);
        if (d_lp) (void)cudaFree(d_lp);
        d_lp = nullptr;
        if (d_ids) (void)cudaFree(d_ids);
        d_ids = nullptr;
        if (d_pmax) (void)cudaFree(d_pmax);
        d_pmax = nullptr;
        if (d_psum) (void)cudaFree(d_psum);
        d_psum = nullptr;
        if (d_pv) (void)cudaFree(d_pv);
        d_pv = nullptr;
        if (d_pi) (void)cudaFree(d_pi);
        d_pi = nullptr;
        if (d_last_tokens) (void)cudaFree(d_last_tokens);
        d_last_tokens = nullptr;
        if (d_out_tokens) (void)cudaFree(d_out_tokens);
        d_out_tokens = nullptr;
        if (h_pinned_last) (void)cudaFreeHost(h_pinned_last);
        h_pinned_last = nullptr;
        if (h_pinned_out) (void)cudaFreeHost(h_pinned_out);
        h_pinned_out = nullptr;
        if (d_tree_root) (void)cudaFree(d_tree_root);
        d_tree_root = nullptr;
        if (d_tree_cond) (void)cudaFree(d_tree_cond);
        d_tree_cond = nullptr;
        if (h_pinned_tree_ids) (void)cudaFreeHost(h_pinned_tree_ids);
        h_pinned_tree_ids = nullptr;
        if (h_pinned_tree_root) (void)cudaFreeHost(h_pinned_tree_root);
        h_pinned_tree_root = nullptr;
        if (h_pinned_tree_cond) (void)cudaFreeHost(h_pinned_tree_cond);
        h_pinned_tree_cond = nullptr;
        if (previous >= 0 && previous != device) (void)cudaSetDevice(previous);
        device = -1;
        cap = 0;
        part_cap = 0;
        sel_lanes_cap = 0;
        sel_out_cap = 0;
        tree_ids_cap = 0;
        tree_root_cap = 0;
        tree_cond_cap = 0;
    }
};
thread_local Scratch scratch;

// Allocate output + partial buffers. n = n_positions*K outputs;
// n_parts = n_positions*split partials (each carrying K entries).

bool ensure_tree_scratch(int device, size_t n_ids, size_t n_root, size_t n_cond) {
    if (scratch.device != device) return false;
    if (scratch.tree_ids_cap >= n_ids &&
        scratch.tree_root_cap >= n_root &&
        scratch.tree_cond_cap >= n_cond) {
        return true;
    }
    if (scratch.d_tree_root) (void)cudaFree(scratch.d_tree_root);
    scratch.d_tree_root = nullptr;
    if (scratch.d_tree_cond) (void)cudaFree(scratch.d_tree_cond);
    scratch.d_tree_cond = nullptr;
    if (scratch.h_pinned_tree_ids) (void)cudaFreeHost(scratch.h_pinned_tree_ids);
    scratch.h_pinned_tree_ids = nullptr;
    if (scratch.h_pinned_tree_root) (void)cudaFreeHost(scratch.h_pinned_tree_root);
    scratch.h_pinned_tree_root = nullptr;
    if (scratch.h_pinned_tree_cond) (void)cudaFreeHost(scratch.h_pinned_tree_cond);
    scratch.h_pinned_tree_cond = nullptr;
    scratch.tree_ids_cap = 0;
    scratch.tree_root_cap = 0;
    scratch.tree_cond_cap = 0;
    if (cudaMalloc(&scratch.d_tree_root, n_root * sizeof(float)) != cudaSuccess) return false;
    if (n_cond > 0 && cudaMalloc(&scratch.d_tree_cond, n_cond * sizeof(float)) != cudaSuccess) return false;
    if (cudaMallocHost((void **)&scratch.h_pinned_tree_ids, n_ids * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMallocHost((void **)&scratch.h_pinned_tree_root, n_root * sizeof(float)) != cudaSuccess) return false;
    if (n_cond > 0 && cudaMallocHost((void **)&scratch.h_pinned_tree_cond, n_cond * sizeof(float)) != cudaSuccess) return false;
    scratch.tree_ids_cap = n_ids;
    scratch.tree_root_cap = n_root;
    scratch.tree_cond_cap = n_cond;
    return true;
}

bool ensure_scratch(int device, size_t n, size_t n_parts) {
    const size_t n_part_lists = n_parts * (size_t)kMaxK;  // upper bound on K
    if (scratch.device == device && scratch.cap >= n &&
        scratch.part_cap >= n_part_lists)
        return true;
    scratch.reset();
    scratch.device = device; // Also owns partial allocations on failure.
    if (cudaMalloc(&scratch.d_lp,   n            * sizeof(float))   != cudaSuccess) goto fail;
    if (cudaMalloc(&scratch.d_ids,  n            * sizeof(int32_t)) != cudaSuccess) goto fail;
    if (cudaMalloc(&scratch.d_pmax, n_parts      * sizeof(float))   != cudaSuccess) goto fail;
    if (cudaMalloc(&scratch.d_psum, n_parts      * sizeof(float))   != cudaSuccess) goto fail;
    if (cudaMalloc(&scratch.d_pv,   n_part_lists * sizeof(float))   != cudaSuccess) goto fail;
    if (cudaMalloc(&scratch.d_pi,   n_part_lists * sizeof(int32_t)) != cudaSuccess) goto fail;
    scratch.cap      = n;
    scratch.part_cap = n_part_lists;
    return true;
fail:
    scratch.reset();
    return false;
}

bool ensure_selector_scratch(int device, size_t n_lanes, size_t n_out) {
    if (scratch.device != device) return false;
    if (scratch.sel_lanes_cap < n_lanes) {
        if (scratch.d_last_tokens) (void)cudaFree(scratch.d_last_tokens);
        scratch.d_last_tokens = nullptr;
        if (scratch.h_pinned_last) (void)cudaFreeHost(scratch.h_pinned_last);
        scratch.h_pinned_last = nullptr;
        scratch.sel_lanes_cap = 0;
        if (cudaMalloc(&scratch.d_last_tokens, n_lanes * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(&scratch.h_pinned_last, n_lanes * sizeof(int32_t)) != cudaSuccess) {
            if (scratch.d_last_tokens) (void)cudaFree(scratch.d_last_tokens);
            scratch.d_last_tokens = nullptr;
            if (scratch.h_pinned_last) (void)cudaFreeHost(scratch.h_pinned_last);
            scratch.h_pinned_last = nullptr;
            return false;
        }
        scratch.sel_lanes_cap = n_lanes;
    }
    if (scratch.sel_out_cap < n_out) {
        if (scratch.d_out_tokens) (void)cudaFree(scratch.d_out_tokens);
        scratch.d_out_tokens = nullptr;
        if (scratch.h_pinned_out) (void)cudaFreeHost(scratch.h_pinned_out);
        scratch.h_pinned_out = nullptr;
        scratch.sel_out_cap = 0;
        if (cudaMalloc(&scratch.d_out_tokens, n_out * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(&scratch.h_pinned_out, n_out * sizeof(int32_t)) != cudaSuccess) {
            if (scratch.d_out_tokens) (void)cudaFree(scratch.d_out_tokens);
            scratch.d_out_tokens = nullptr;
            if (scratch.h_pinned_out) (void)cudaFreeHost(scratch.h_pinned_out);
            scratch.h_pinned_out = nullptr;
            return false;
        }
        scratch.sel_out_cap = n_out;
    }
    return true;
}

struct CodebookReaderF32 {
    __device__ __forceinline__ static float load(const void * ptr, size_t idx) {
        return reinterpret_cast<const float *>(ptr)[idx];
    }
};

struct CodebookReaderF16 {
    __device__ __forceinline__ static float load(const void * ptr, size_t idx) {
        return __half2float(reinterpret_cast<const __half *>(ptr)[idx]);
    }
};

struct CodebookReaderBF16 {
    __device__ __forceinline__ static float load(const void * ptr, size_t idx) {
        const uint16_t raw = reinterpret_cast<const uint16_t *>(ptr)[idx];
        return __uint_as_float(static_cast<uint32_t>(raw) << 16);
    }
};

template <typename PredReader, typename SuccReader>
__global__ void dflash2_select_chains_kernel(
        const float * __restrict__ d_lp,
        const int32_t * __restrict__ d_ids,
        const float * __restrict__ d_hproj,
        const void * __restrict__ d_pred_cb,
        const void * __restrict__ d_succ_cb,
        const int32_t * __restrict__ d_last_tokens,
        int32_t * __restrict__ d_out_tokens,
        int n_cand,
        int q_len,
        int codebook_vocab,
        int rank,
        int K) {
    const int lane = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float s_ph[kMaxSelectorRank];
    __shared__ float s_scores[kMaxK];
    __shared__ int32_t s_cand_ids[kMaxK];
    __shared__ int32_t s_prev_tok;

    if (tid == 0) {
        const int32_t root = d_last_tokens[lane];
        d_out_tokens[(size_t)lane * q_len + 0] = root;
        s_prev_tok = root;
    }
    __syncthreads();

    for (int depth = 0; depth < n_cand; ++depth) {
        const size_t position = (size_t)lane * (size_t)n_cand + (size_t)depth;
        const int32_t prev_tok = s_prev_tok;
        const float * __restrict__ hid = d_hproj + position * (size_t)rank;

        for (int r = tid; r < rank; r += blockDim.x) {
            const float p = (prev_tok >= 0 && prev_tok < codebook_vocab)
                ? PredReader::load(d_pred_cb, (size_t)prev_tok * (size_t)rank + (size_t)r)
                : 0.0f;
            s_ph[r] = p * hid[r];
        }
        if (tid < K) {
            s_cand_ids[tid] = d_ids[position * (size_t)K + (size_t)tid];
        }
        __syncthreads();

        if (tid < K) {
            const size_t candidate_row = position * (size_t)K + (size_t)tid;
            const int32_t cand_tok = s_cand_ids[tid];
            float correction = 0.0f;
            if (cand_tok >= 0 && cand_tok < codebook_vocab) {
                const size_t base = (size_t)cand_tok * (size_t)rank;
                for (int r = 0; r < rank; ++r) {
                    correction += s_ph[r] * SuccReader::load(d_succ_cb, base + (size_t)r);
                }
            }
            s_scores[tid] = d_lp[candidate_row] + correction;
        }
        __syncthreads();

        if (tid == 0) {
            float best_score = -INFINITY;
            int best_candidate = -1;
            for (int c = 0; c < K; ++c) {
                const int32_t cid = s_cand_ids[c];
                const float sc = s_scores[c];
                if (cid >= 0 && cid < codebook_vocab && isfinite(sc) &&
                    (best_candidate < 0 || sc > best_score)) {
                    best_score = sc;
                    best_candidate = c;
                }
            }
            const int32_t chosen =
                best_candidate >= 0 ? s_cand_ids[best_candidate] : -1;
            d_out_tokens[(size_t)lane * q_len + depth + 1] = chosen;
            s_prev_tok = chosen;
        }
        __syncthreads();
    }
}

bool check_device_ptr(const void * ptr, int & out_dev) {
    if (!ptr) return false;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (attr.type != cudaMemoryTypeDevice) return false;
    out_dev = attr.device;
    return true;
}

inline int pow2_ceil(int x) {
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}

bool launch_topk_kernels(const float * lp_in,
                         int n_positions,
                         int vocab,
                         int K,
                         float inv_t,
                         int split,
                         cudaStream_t stream) {
    const dim3 grid1(n_positions, split);
    const int comb_block = pow2_ceil(split);
    const bool use_vec = (vocab % 4 == 0) &&
                         (reinterpret_cast<uintptr_t>(lp_in) % 16 == 0);
#define LUCE_TOPK_LAUNCH(KV, VEC)                                                         \
    geometric_draft_topk_partial<KV, VEC><<<grid1, kBlock, 0, stream>>>(                  \
        lp_in, vocab, inv_t, split,                                                       \
        scratch.d_pmax, scratch.d_psum, scratch.d_pv, scratch.d_pi);                      \
    geometric_draft_topk_combine<KV><<<n_positions, comb_block, 0, stream>>>(             \
        scratch.d_pmax, scratch.d_psum, scratch.d_pv, scratch.d_pi,                       \
        split, scratch.d_lp, scratch.d_ids);
#define LUCE_TOPK_CASE(KV)                                                                \
    case KV:                                                                              \
        if (use_vec) { LUCE_TOPK_LAUNCH(KV, true) }                                       \
        else         { LUCE_TOPK_LAUNCH(KV, false) }                                      \
        break;
    bool launched = true;
    switch (K) {
        LUCE_TOPK_CASE(1) LUCE_TOPK_CASE(2) LUCE_TOPK_CASE(3) LUCE_TOPK_CASE(4)
        LUCE_TOPK_CASE(5) LUCE_TOPK_CASE(6) LUCE_TOPK_CASE(7) LUCE_TOPK_CASE(8)
        LUCE_TOPK_CASE(12) LUCE_TOPK_CASE(16)
        default: launched = false; break;
    }
#undef LUCE_TOPK_CASE
#undef LUCE_TOPK_LAUNCH
    return launched;
}

// Choose how many blocks to split each position's vocab scan across. The work
// is bandwidth bound, so we want enough total blocks (n_positions × split) to
// saturate the device while keeping each chunk large enough that the strided
// reads stay coalesced and per-block overhead stays amortized.
int pick_split(int vocab, int n_positions) {
    if (const char * v = std::getenv("LUCE_TOPK_SPLIT")) {
        int s = std::atoi(v);
        if (s >= 1 && s <= kMaxSplit) return s;
    }
    // Aim for ~240 total blocks (≈3 waves on a ~80-SM device, measured sweet
    // spot for vocab~150k), but cap the chunk floor at ~2k elements so a block
    // never scans too little to be worth launching.
    int by_blocks = (240 + n_positions - 1) / n_positions;
    int by_chunk  = vocab / 2048;
    int split = by_blocks < by_chunk ? by_blocks : by_chunk;
    if (split < 1)         split = 1;
    if (split > kMaxSplit) split = kMaxSplit;
    return split;
}


template <typename PredReader, typename SuccReader>
__global__ void dflash2_tree_scores_kernel(
        const float * __restrict__ d_lp,
        const int32_t * __restrict__ d_ids,
        const float * __restrict__ d_hproj,
        const void * __restrict__ d_pred_cb,
        const void * __restrict__ d_succ_cb,
        const int32_t last_tok,
        float * __restrict__ out_root_lp,
        float * __restrict__ out_cond_lp,
        const int n_cand,
        const int codebook_vocab,
        const int rank,
        const int K,
        const float inv_score_temp) {
    const int b = (int) blockIdx.x;
    const int lane = (int) threadIdx.x; // 0..31
    const int wave = (int) threadIdx.y; // 0..3
    const int tid = wave * 32 + lane;   // 0..127

    int pos = 0;
    int32_t parent_tok = last_tok;
    float * out_row = out_root_lp;
    if (b > 0) {
        const int idx = b - 1;
        const int p_pos = idx / K;
        const int p_k = idx - p_pos * K;
        pos = p_pos + 1;
        parent_tok = d_ids[(size_t)p_pos * K + p_k];
        out_row = out_cond_lp + (size_t)idx * K;
    }
    if (pos >= n_cand || parent_tok < 0 || parent_tok >= codebook_vocab) return;

    __shared__ float s_ph[kMaxSelectorRank];
    __shared__ float s_scores[kMaxK];

    const float * hrow = d_hproj + (size_t)pos * rank;
    for (int r = tid; r < rank; r += 128) {
        s_ph[r] = PredReader::load(d_pred_cb, (size_t)parent_tok * rank + r) * hrow[r];
    }
    __syncthreads();

    for (int s = wave; s < K; s += 4) {
        const int32_t cid = d_ids[(size_t)pos * K + s];
        float dot = 0.0f;
        if (cid >= 0 && cid < codebook_vocab) {
            const size_t base = (size_t)cid * rank;
            for (int r = lane; r < rank; r += 32) {
                dot += s_ph[r] * SuccReader::load(d_succ_cb, base + r);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
            dot += __shfl_xor(dot, off, 32);
#else
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off, 32);
#endif
        }
        if (lane == 0) {
            s_scores[s] = (d_lp[(size_t)pos * K + s] + dot) * inv_score_temp;
        }
    }
    __syncthreads();

    if (wave == 0 && lane == 0) {
        float mx = s_scores[0];
        for (int s = 1; s < K; ++s) mx = fmaxf(mx, s_scores[s]);
        float sum = 0.0f;
        for (int s = 0; s < K; ++s) sum += expf(s_scores[s] - mx);
        const float lse = mx + logf(sum);
        for (int s = 0; s < K; ++s) out_row[s] = s_scores[s] - lse;
    }
}

}  // namespace

bool geometric_extract_draft_topk_cuda(const void * d_logits,
                             int n_positions, int vocab, int K,
                             float * out_log_probs,
                             int32_t * out_token_ids,
                             float temperature,
                             void * stream) {
    std::lock_guard<std::mutex> scratch_lk(scratch.mu);
    if (!d_logits || !out_log_probs || !out_token_ids || n_positions <= 0 ||
        vocab <= 0 || vocab > INT_MAX - kMaxSplit || K > vocab ||
        !geometric_draft_topk_cuda_supports_k(K) ||
        static_cast<int64_t>(n_positions) > INT_MAX / kMaxSplit ||
        static_cast<int64_t>(n_positions) > INT_MAX / kMaxK) {
        return false;
    }

    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, d_logits) != cudaSuccess) {
        (void)cudaGetLastError();  // clear the error so we don't poison the next CUDA call
        return false;
    }
    if (attr.type != cudaMemoryTypeDevice) return false;

    int prev = 0;
    (void)cudaGetDevice(&prev);
    const int dev = attr.device;
    if (dev != prev) (void)cudaSetDevice(dev);

    cudaStream_t cu_stream = stream ? static_cast<cudaStream_t>(stream) : nullptr;
    static const bool kProfile = std::getenv("LUCE_TOPK_PROFILE") != nullptr;
    bool ok = false;
    const int    split   = pick_split(vocab, n_positions);
    const size_t n       = (size_t)n_positions * K;
    const size_t n_parts = (size_t)n_positions * split;
    if (ensure_scratch(dev, n, n_parts)) {
        const float inv_t = 1.0f / fmaxf(1e-3f, temperature);
        cudaEvent_t e_k0, e_k1, e_c1;
        if (kProfile) {
            (void)cudaEventCreate(&e_k0);
            (void)cudaEventCreate(&e_k1);
            (void)cudaEventCreate(&e_c1);
            (void)cudaEventRecord(e_k0, cu_stream);
        }

        const bool launched = launch_topk_kernels(
            static_cast<const float *>(d_logits),
            n_positions, vocab, K, inv_t, split, cu_stream);

        if (kProfile) (void)cudaEventRecord(e_k1, cu_stream);
        if (launched && cudaGetLastError() == cudaSuccess) {
            if (cu_stream) {
                const cudaError_t e1 = cudaMemcpyAsync(
                    out_log_probs, scratch.d_lp, n * sizeof(float),
                    cudaMemcpyDeviceToHost, cu_stream);
                const cudaError_t e2 = cudaMemcpyAsync(
                    out_token_ids, scratch.d_ids, n * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, cu_stream);
                ok = (e1 == cudaSuccess && e2 == cudaSuccess &&
                      cudaStreamSynchronize(cu_stream) == cudaSuccess);
            } else if (cudaDeviceSynchronize() == cudaSuccess) {
                const cudaError_t e1 = cudaMemcpy(out_log_probs, scratch.d_lp,
                                                  n * sizeof(float), cudaMemcpyDeviceToHost);
                const cudaError_t e2 = cudaMemcpy(out_token_ids, scratch.d_ids,
                                                  n * sizeof(int32_t), cudaMemcpyDeviceToHost);
                ok = (e1 == cudaSuccess && e2 == cudaSuccess);
            }
        }
        if (kProfile) {
            (void)cudaEventRecord(e_c1, cu_stream);
            (void)cudaEventSynchronize(e_c1);
            float k_ms = 0, c_ms = 0;
            (void)cudaEventElapsedTime(&k_ms, e_k0, e_k1);
            (void)cudaEventElapsedTime(&c_ms, e_k1, e_c1);
            std::fprintf(stderr, "[topk] kernels=%.3f ms  sync+copy=%.3f ms (n_pos=%d vocab=%d split=%d)\n",
                         k_ms, c_ms, n_positions, vocab, split);
            (void)cudaEventDestroy(e_k0); (void)cudaEventDestroy(e_k1); (void)cudaEventDestroy(e_c1);
        }
    }
    if (!ok) (void)cudaGetLastError();
    if (dev != prev) (void)cudaSetDevice(prev);
    return ok;
}

bool geometric_select_dflash2_chains_cuda(
    const void * d_logits,
    const void * d_hproj,
    const void * d_pred_cb,
    const void * d_succ_cb,
    DFlash2CodebookDtype pred_dtype,
    DFlash2CodebookDtype succ_dtype,
    int n_lanes,
    int q_len,
    int vocab,
    int codebook_vocab,
    int rank,
    int K,
    const int32_t * last_tokens,
    int32_t * out_draft_tokens,
    void * stream) {
    std::lock_guard<std::mutex> scratch_lk(scratch.mu);
    auto valid_cb_dtype = [](DFlash2CodebookDtype dt) -> bool {
        return dt == DFlash2CodebookDtype::F32 ||
               dt == DFlash2CodebookDtype::F16 ||
               dt == DFlash2CodebookDtype::BF16;
    };
    if (!d_logits || !d_hproj || !d_pred_cb || !d_succ_cb ||
        !last_tokens || !out_draft_tokens ||
        !valid_cb_dtype(pred_dtype) || !valid_cb_dtype(succ_dtype) ||
        n_lanes <= 0 || q_len < 2 || vocab <= 0 ||
        vocab > INT_MAX - kMaxSplit || codebook_vocab <= 0 ||
        rank <= 0 || rank > kMaxSelectorRank ||
        K > vocab || !geometric_draft_topk_cuda_supports_k(K)) {
        return false;
    }

    const int64_t n_cand64 = static_cast<int64_t>(q_len) - 1;
    const int64_t n_positions64 = static_cast<int64_t>(n_lanes) * n_cand64;
    const int64_t total_out64 = static_cast<int64_t>(n_lanes) * static_cast<int64_t>(q_len);
    if (n_positions64 <= 0 ||
        n_positions64 > INT_MAX / kMaxSplit ||
        n_positions64 > INT_MAX / kMaxK ||
        total_out64 <= 0 ||
        total_out64 > INT_MAX) {
        return false;
    }

    int dev = -1;
    int dev_hproj = -1;
    int dev_pred = -1;
    int dev_succ = -1;
    if (!check_device_ptr(d_logits, dev) ||
        !check_device_ptr(d_hproj, dev_hproj) ||
        !check_device_ptr(d_pred_cb, dev_pred) ||
        !check_device_ptr(d_succ_cb, dev_succ) ||
        dev_hproj != dev || dev_pred != dev || dev_succ != dev) {
        return false;
    }

    int prev = 0;
    (void)cudaGetDevice(&prev);
    if (dev != prev) (void)cudaSetDevice(dev);

    const int n_cand = static_cast<int>(n_cand64);
    const int n_positions = static_cast<int>(n_positions64);
    const int split = pick_split(vocab, n_positions);
    const size_t n_topk = (size_t)n_positions * (size_t)K;
    const size_t n_parts = (size_t)n_positions * (size_t)split;
    const size_t total_out = static_cast<size_t>(total_out64);
    bool ok = false;
    bool stream_queued = false;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    if (ensure_scratch(dev, n_topk, n_parts) &&
        ensure_selector_scratch(dev, (size_t)n_lanes, total_out)) {
        std::memcpy(scratch.h_pinned_last, last_tokens,
                    (size_t)n_lanes * sizeof(int32_t));
        const cudaError_t e_h2d = cudaMemcpyAsync(
            scratch.d_last_tokens, scratch.h_pinned_last,
            (size_t)n_lanes * sizeof(int32_t),
            cudaMemcpyHostToDevice, cu_stream);
        if (e_h2d == cudaSuccess) {
            stream_queued = true;
        }

        const bool topk_ok = (e_h2d == cudaSuccess) &&
            launch_topk_kernels(
                static_cast<const float *>(d_logits),
                n_positions, vocab, K, 1.0f, split, cu_stream) &&
            (cudaGetLastError() == cudaSuccess);

        bool sel_launched = false;
        if (topk_ok) {
            auto launch_sel = [&](auto pred_tag, auto succ_tag) {
                using PredR = decltype(pred_tag);
                using SuccR = decltype(succ_tag);
                dflash2_select_chains_kernel<PredR, SuccR>
                    <<<n_lanes, kSelBlock, 0, cu_stream>>>(
                        scratch.d_lp,
                        scratch.d_ids,
                        static_cast<const float *>(d_hproj),
                        d_pred_cb,
                        d_succ_cb,
                        scratch.d_last_tokens,
                        scratch.d_out_tokens,
                        n_cand,
                        q_len,
                        codebook_vocab,
                        rank,
                        K);
                sel_launched = true;
            };
            auto dispatch_succ = [&](auto pred_tag) {
                switch (succ_dtype) {
                    case DFlash2CodebookDtype::F32:  launch_sel(pred_tag, CodebookReaderF32{});  break;
                    case DFlash2CodebookDtype::F16:  launch_sel(pred_tag, CodebookReaderF16{});  break;
                    case DFlash2CodebookDtype::BF16: launch_sel(pred_tag, CodebookReaderBF16{}); break;
                    default: break;
                }
            };
            switch (pred_dtype) {
                case DFlash2CodebookDtype::F32:  dispatch_succ(CodebookReaderF32{});  break;
                case DFlash2CodebookDtype::F16:  dispatch_succ(CodebookReaderF16{});  break;
                case DFlash2CodebookDtype::BF16: dispatch_succ(CodebookReaderBF16{}); break;
                default: break;
            }
        }

        if (sel_launched && cudaGetLastError() == cudaSuccess) {
            const cudaError_t e_d2h = cudaMemcpyAsync(
                scratch.h_pinned_out, scratch.d_out_tokens,
                total_out * sizeof(int32_t),
                cudaMemcpyDeviceToHost, cu_stream);
            if (e_d2h == cudaSuccess && cudaStreamSynchronize(cu_stream) == cudaSuccess) {
                stream_queued = false;
                bool tokens_valid = true;
                for (int lane = 0; lane < n_lanes && tokens_valid; ++lane) {
                    const size_t base = (size_t)lane * (size_t)q_len;
                    for (int depth = 1; depth < q_len; ++depth) {
                        const int32_t tok = scratch.h_pinned_out[base + (size_t)depth];
                        if (tok < 0 || tok >= vocab || tok >= codebook_vocab) {
                            tokens_valid = false;
                            break;
                        }
                    }
                }
                if (tokens_valid) {
                    std::memcpy(out_draft_tokens, scratch.h_pinned_out,
                                total_out * sizeof(int32_t));
                    ok = true;
                }
            }
        }
    }

    if (!ok) {
        if (stream_queued) {
            (void)cudaStreamSynchronize(cu_stream);
        }
        (void)cudaGetLastError();
    }
    if (dev != prev) (void)cudaSetDevice(prev);
    return ok;
}


bool geometric_extract_dflash2_tree_scores_cuda(
    const void * d_logits,
    const void * d_hproj,
    const void * d_pred_cb,
    const void * d_succ_cb,
    DFlash2CodebookDtype pred_dtype,
    DFlash2CodebookDtype succ_dtype,
    int q_len,
    int vocab,
    int codebook_vocab,
    int rank,
    int K,
    int32_t last_tok,
    float logit_temp,
    float score_temp,
    int32_t * out_ids,
    float * out_root_lp,
    float * out_cond_lp,
    void * stream) {
    std::lock_guard<std::mutex> scratch_lk(scratch.mu);
    auto valid_cb_dtype = [](DFlash2CodebookDtype dt) -> bool {
        return dt == DFlash2CodebookDtype::F32 ||
               dt == DFlash2CodebookDtype::F16 ||
               dt == DFlash2CodebookDtype::BF16;
    };
    if (!d_logits || !d_hproj || !d_pred_cb || !d_succ_cb ||
        !out_ids || !out_root_lp || !out_cond_lp ||
        !valid_cb_dtype(pred_dtype) || !valid_cb_dtype(succ_dtype) ||
        q_len < 2 || vocab <= 0 || codebook_vocab <= 0 ||
        rank <= 0 || rank > kMaxSelectorRank ||
        K <= 0 || K > vocab || !geometric_draft_topk_cuda_supports_k(K) ||
        last_tok < 0 || last_tok >= codebook_vocab) {
        return false;
    }

    int dev = -1, dev_h = -1, dev_p = -1, dev_s = -1;
    if (!check_device_ptr(d_logits, dev) ||
        !check_device_ptr(d_hproj, dev_h) ||
        !check_device_ptr(d_pred_cb, dev_p) ||
        !check_device_ptr(d_succ_cb, dev_s) ||
        dev_h != dev || dev_p != dev || dev_s != dev) {
        return false;
    }

    int prev = 0;
    (void)cudaGetDevice(&prev);
    if (dev != prev) (void)cudaSetDevice(dev);

    const int n_cand = q_len - 1;
    const int split = pick_split(vocab, n_cand);
    const size_t n_topk = (size_t)n_cand * (size_t)K;
    const size_t n_parts = (size_t)n_cand * (size_t)split;
    const size_t n_cond = (size_t)(n_cand > 1 ? (n_cand - 1) : 0) * (size_t)K * (size_t)K;
    const float inv_logit_t = 1.0f / fmaxf(1e-3f, logit_temp);
    const float inv_score_t = 1.0f / fmaxf(1e-3f, score_temp);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    bool ok = false;
    if (ensure_scratch(dev, n_topk, n_parts) &&
        ensure_tree_scratch(dev, n_topk, (size_t)K, n_cond)) {
        float * d_root = scratch.d_tree_root;
        float * d_cond = scratch.d_tree_cond;
        const bool topk_ok =
            launch_topk_kernels(
                static_cast<const float *>(d_logits),
                n_cand, vocab, K, inv_logit_t, split, cu_stream) &&
            (cudaGetLastError() == cudaSuccess);

        bool launched = false;
        if (topk_ok) {
            const int n_blocks = 1 + (n_cand > 1 ? (n_cand - 1) * K : 0);
            const dim3 grid((unsigned)n_blocks, 1, 1);
            const dim3 block(32, 4, 1);
            auto launch_ts = [&](auto pred_tag, auto succ_tag) {
                using PredR = decltype(pred_tag);
                using SuccR = decltype(succ_tag);
                dflash2_tree_scores_kernel<PredR, SuccR><<<grid, block, 0, cu_stream>>>(
                    scratch.d_lp, scratch.d_ids,
                    static_cast<const float *>(d_hproj),
                    d_pred_cb, d_succ_cb,
                    last_tok, d_root, d_cond,
                    n_cand, codebook_vocab, rank, K, inv_score_t);
                launched = true;
            };
            auto dispatch_succ = [&](auto pred_tag) {
                switch (succ_dtype) {
                    case DFlash2CodebookDtype::F32:  launch_ts(pred_tag, CodebookReaderF32{});  break;
                    case DFlash2CodebookDtype::F16:  launch_ts(pred_tag, CodebookReaderF16{});  break;
                    case DFlash2CodebookDtype::BF16: launch_ts(pred_tag, CodebookReaderBF16{}); break;
                    default: break;
                }
            };
            switch (pred_dtype) {
                case DFlash2CodebookDtype::F32:  dispatch_succ(CodebookReaderF32{});  break;
                case DFlash2CodebookDtype::F16:  dispatch_succ(CodebookReaderF16{});  break;
                case DFlash2CodebookDtype::BF16: dispatch_succ(CodebookReaderBF16{}); break;
                default: break;
            }
        }
        if (launched && cudaGetLastError() == cudaSuccess) {
            const cudaError_t e1 = cudaMemcpyAsync(scratch.h_pinned_tree_ids, scratch.d_ids, n_topk * sizeof(int32_t), cudaMemcpyDeviceToHost, cu_stream);
            const cudaError_t e2 = cudaMemcpyAsync(scratch.h_pinned_tree_root, d_root, (size_t)K * sizeof(float), cudaMemcpyDeviceToHost, cu_stream);
            const cudaError_t e3 = (n_cond == 0) ? cudaSuccess
                : cudaMemcpyAsync(scratch.h_pinned_tree_cond, d_cond, n_cond * sizeof(float), cudaMemcpyDeviceToHost, cu_stream);
            if (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess &&
                cudaStreamSynchronize(cu_stream) == cudaSuccess) {
                ok = true;
                for (size_t i = 0; i < n_topk; ++i) {
                    const int32_t tid_v = scratch.h_pinned_tree_ids[i];
                    if (tid_v < 0 || tid_v >= vocab || tid_v >= codebook_vocab) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    std::memcpy(out_ids, scratch.h_pinned_tree_ids, n_topk * sizeof(int32_t));
                    std::memcpy(out_root_lp, scratch.h_pinned_tree_root, (size_t)K * sizeof(float));
                    if (n_cond > 0) std::memcpy(out_cond_lp, scratch.h_pinned_tree_cond, n_cond * sizeof(float));
                }
            }
        }
    }
    if (!ok) (void)cudaGetLastError();
    if (dev != prev) (void)cudaSetDevice(prev);
    return ok;
}

void geometric_draft_topk_release_device(int device) {
    if (device < 0) return;
    auto & reg = scratch_registry();
    std::lock_guard<std::mutex> reg_lk(reg.mu);
    for (Scratch * s : reg.items) {
        std::lock_guard<std::mutex> lk(s->mu);
        if (s->device == device) {
            s->reset();
        }
    }
}

}  // namespace luce::common

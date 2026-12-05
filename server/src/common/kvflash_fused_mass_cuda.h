// Fused exact chunk-mass kernel (Amendment 10): one pass over K, per (query, plane, chunk) a local max and local sum-exp, no
// stored logits; then a small reduce per plane and a per-chunk aggregate (mean, top-8 mean, max over planes).
// Numerics follow ggml's MMQ path for q8_0 K x f32 q (quantize_mmq_q8_1, layout D4): per 32-block d_inv = 127 / amax, q = roundf(x * d_inv),
// dQ = 1 / d_inv as a float; the dot is an int8 dp4a per block, logit = scale * sum_b (dK_b * dQ_b) * isum_b in ascending block order.
// Compiled on CUDA and HIP (LANGUAGE HIP through the hip_compat shim, as geometric_draft_topk_cuda.cu); LUCE_HAVE_KVFLASH_FUSED_MASS.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

namespace luce::common {

// 2-bit centered mid-rise K block (Upgrade A1): 32 elements in 12 bytes
// (vs 34 bytes for Q8_0 -> -64.7% VRAM, 0.375 MiB per 64-tok chunk on 27B).
// Reconstructs k_hat[j] = m + d * (2 * u_j - 3), where u_j in {0, 1, 2, 3}
// maps to signed int8 {-3, -1, +1, +3} for native dp4a / gfx12 int8 WMMA.
struct KvFlashK2Block {
    uint16_t d_f16;
    uint16_t m_f16;
    uint8_t  q[8];
};
static_assert(sizeof(KvFlashK2Block) == 12, "KvFlashK2Block must be 12 bytes");

inline size_t kvflash_k2_chunk_bytes(int L, int HK, int ct, int D) {
    if (L <= 0 || HK <= 0 || ct <= 0 || D <= 0 || D % 32 != 0) return 0;
    return (size_t)L * (size_t)HK * (size_t)ct * (size_t)(D / 32) * sizeof(KvFlashK2Block);
}

// Standalone IEEE-754 fp16 <-> fp32 helpers (keeps this header free of ggml.h).
inline float kvflash_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t kvflash_fp32_to_fp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits >= 0x7F800000u) {
        // Inf or NaN
        if (abs_bits == 0x7F800000u) return (uint16_t)(sign | 0x7C00u);
        const uint16_t nan_mant = (uint16_t)((bits & 0x007FFFFFu) >> 13);
        return (uint16_t)(sign | 0x7E00u | (nan_mant ? nan_mant : 1u));
    }
    if (abs_bits >= 0x38800000u) {
        // Normal fp16 range (exp >= -14): IEEE-754 round-to-nearest-even with
        // arithmetic addition so mantissa overflow carries cleanly into exponent.
        const uint32_t lsb = (abs_bits >> 13) & 1u;
        const uint32_t rounded = (abs_bits - 0x38000000u) + 0x00000FFFu + lsb;
        const uint32_t h = rounded >> 13;
        if (h >= 0x7C00u) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | (uint16_t)h);
    }
    if (abs_bits < 0x33000000u) {
        return sign;
    }
    // Subnormal fp16 range: exp in [-25, -15], round-to-nearest-even.
    const int exp = (int)(abs_bits >> 23) - 127;
    const uint32_t shift = (uint32_t)(-14 - exp) + 13u;
    const uint32_t sig = (abs_bits & 0x007FFFFFu) | 0x00800000u;
    const uint32_t halfway = 1u << (shift - 1u);
    const uint32_t rem = sig & ((1u << shift) - 1u);
    uint32_t q = sig >> shift;
    if (rem > halfway || (rem == halfway && (q & 1u))) ++q;
    return (uint16_t)(sign | (uint16_t)q);
}

// Quantize one 34-byte Q8_0 block (32 elements) to a 12-byte KvFlashK2Block on host.
inline void kvflash_k2_quantize_q8_block_host(const uint8_t * q8_34b, KvFlashK2Block & out) {
    uint16_t dh = 0;
    std::memcpy(&dh, q8_34b, 2);
    const float d8 = kvflash_fp16_to_fp32(dh);
    float vals[32];
    float mean = 0.0f;
    for (int j = 0; j < 32; ++j) {
        vals[j] = d8 * (float)(int8_t)q8_34b[2 + j];
        mean += vals[j];
    }
    mean *= (1.0f / 32.0f);
    float var = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float diff = vals[j] - mean;
        var += diff * diff;
    }
    const float std_dev = std::sqrt(var * (1.0f / 32.0f));
    // Optimal 2-bit mid-rise uniform step matching N(0,1) Lloyd-Max levels
    const float step = std_dev > 1e-8f ? 0.502f * std_dev : 0.0f;
    const float inv_step = step > 0.0f ? 1.0f / step : 0.0f;
    out.d_f16 = kvflash_fp32_to_fp16(step);
    out.m_f16 = kvflash_fp32_to_fp16(mean);
    for (int i = 0; i < 8; ++i) {
        uint8_t packed = 0;
        for (int k = 0; k < 4; ++k) {
            const float v = (vals[i * 4 + k] - mean) * inv_step;
            const uint8_t u = (step == 0.0f) ? 1u
                : (v < -2.0f ? 0u : (v < 0.0f ? 1u : (v < 2.0f ? 2u : 3u)));
            packed |= (uint8_t)(u << (2 * k));
        }
        out.q[i] = packed;
    }
}

// Quantize f32 query vector to Q8_1 (int8 + scale + block sum) for mixed Q8_0 / K2 scoring.
inline void kvflash_quantize_q8_1_with_sum(
        const float * x, int n, int8_t * q, float * d_out, float * sum_out) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        float bsum = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = x[b * 32 + j];
            amax = std::max(amax, std::fabs(v));
            bsum += v;
        }
        sum_out[b] = bsum;
        const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        d_out[b] = amax > 0.0f ? 1.0f / d_inv : 0.0f;
        for (int j = 0; j < 32; ++j) {
            q[b * 32 + j] = amax > 0.0f ? (int8_t)std::round(x[b * 32 + j] * d_inv) : 0;
        }
    }
}

// The int8 WMMA kernel body is compiled only where the device pass defines __gfx1200__ / __gfx1201__ (see LUCE_FUSED_WMMA in the .cu).
// The host cannot see those macros, so the runtime gate must name exactly the same archs; "gfx12-generic" and other gfx12xx parts run dp4a.
// gcnArchName may carry a feature suffix ("gfx1201:sramecc-:xnack-"), so match the exact name up to ':'.
inline bool kvflash_fused_arch_has_wmma(const char * gcn_arch_name) {
    if (!gcn_arch_name) return false;
    const size_t n = std::strcspn(gcn_arch_name, ":");
    return n == 7 && (std::strncmp(gcn_arch_name, "gfx1200", 7) == 0 || std::strncmp(gcn_arch_name, "gfx1201", 7) == 0);
}

constexpr int kFusedMaxLayers = 64;

struct KvFlashFusedGeom {
    int L = 0, HK = 0, Hq = 0, D = 0, ct = 0;   // Hq % HK == 0, D % 32 == 0
    int C = 0;                                  // sealed chunks (the sealed bound: only these are read)
    int nq = 0;
    int impl = 0;   // 0 auto (int8 WMMA on gfx12, dp4a elsewhere), 1 dp4a, 2 WMMA (fails off gfx12)
};

// Where the K of each chunk lives: layer l's q8_0 tensor [D, tokens, HK] in device memory, rows of 34-byte blocks.
// src[c] >= 0: block src[c] of the pool tensors; src[c] < 0: chunk (-1 - src[c]) of the device copy.
struct KvFlashFusedK {
    std::vector<const uint8_t *> pool, copy;   // per layer, device pointers (copy may be empty when no chunk uses it)
    size_t pool_nb2 = 0, copy_nb2 = 0;         // bytes between kv heads
    std::vector<int> src;                      // [C]
};

struct KvFlashFusedTiming {
    double up_ms = 0, kernel_ms = 0, reduce_ms = 0, down_ms = 0;
    size_t partial_bytes = 0;   // peak device bytes of the partials tile
    int tiles = 0;
};

class KvFlashFusedWs;
KvFlashFusedWs * kvflash_fused_ws_new();
void kvflash_fused_ws_free(KvFlashFusedWs *);
size_t kvflash_fused_ws_bytes(const KvFlashFusedWs *);   // device bytes the workspace holds between calls
bool kvflash_fused_ws_drain_failed(const KvFlashFusedWs *);
// Retries cudaDeviceSynchronize() if a prior drain failed; returns true once
// the device is confirmed idle, false if work may still be in flight.
bool kvflash_fused_ws_try_drain(KvFlashFusedWs *);

// Whether the current device takes its memory from the host's RAM (CUDA's integrated attribute: DGX Spark GB10, Jetson).
// There an allocation larger than the memory is not refused: the driver takes host pages until the kernel's OOM killer
// runs. Always false on HIP, where an oversized hipMalloc fails cleanly.
bool kvflash_fused_device_shares_host_memory();

// q8 (host): [nq][L*Hq][D] int8 and qd: [nq][L*Hq][D/32] float scales. Outputs (host) [nq][C] each.
bool kvflash_fused_run(KvFlashFusedWs * ws, const KvFlashFusedGeom & g, const KvFlashFusedK & k, const int8_t * q8, const float * qd,
                       size_t max_partial_bytes, float * out_mean, float * out_top, float * out_max, KvFlashFusedTiming * tm,
                       std::string * err);

// ---- Upgrade A1: Paged Resident Q8_0 + Device 2-Bit K2 Archive ----

struct KvFlashFusedPagedK {
    std::vector<const uint8_t *> pool;   // [L] device Q8_0 K tensors [D, total_pool_tokens, HK]
    size_t pool_nb2 = 0;                 // bytes between KV heads in pool[l]
    int block_size = 16;                 // tokens per physical block (ct % block_size == 0)
    const void * k2_dev = nullptr;       // device K2 archive base (nullable when all chunks resident)
    // Per sealed chunk c in [0, C):
    //   chunk_k2_slot[c] >= 0 -> read K2 chunk at slot chunk_k2_slot[c] in k2_dev
    //   chunk_k2_slot[c] == -1 -> read resident Q8_0 from pool via chunk_blocks[c * bpc + (t / block_size)]
    //                             (if block < 0, chunk is treated as absent: m = -inf, s = 0)
    //   chunk_k2_slot[c] == -2 -> internal skip sentinel (handled via overflow batches below)
    std::vector<int32_t> chunk_k2_slot;  // [C]
    std::vector<int32_t> chunk_blocks;   // [C * (ct / block_size)]

    // Optional overflow streaming when a single slot has more evicted chunks
    // than k2_dev capacity: each overflow chunk is host-quantized from Q8_0
    // into `overflow_scratch_slots` (disjoint from chunk_k2_slot >= 0) in
    // batches, writing directly into the same partials buffer before reduce.
    void * k2_dev_mut = nullptr;                      // writable alias of k2_dev when overflow is used
    std::vector<int32_t> overflow_chunks;             // chunk indices in [0, C)
    std::vector<const uint8_t *> overflow_host_q8;    // [overflow_chunks.size()] Q8_0 K plane bases
    std::vector<int32_t> overflow_scratch_slots;      // disjoint k2_dev slot indices for streaming
};

void * kvflash_k2_device_alloc(size_t bytes, std::string * err = nullptr);
void   kvflash_k2_device_free(void * ptr);
bool   kvflash_k2_device_zero(void * ptr, size_t bytes, std::string * err = nullptr,
                              KvFlashFusedWs * ws = nullptr);
bool   kvflash_k2_upload_chunk(void * k2_dev, size_t slot_offset_bytes,
                               const void * host_k2, size_t bytes,
                               std::string * err = nullptr,
                               KvFlashFusedWs * ws = nullptr);

// Quantize `dst_k2_slots.size()` paged Q8_0 chunks directly on GPU into `k2_dev`.
// `phys_blocks` holds `dst_k2_slots.size() * (ct / block_size)` physical block indices.
bool kvflash_k2_quantize_paged_q8(
    KvFlashFusedWs * ws, const std::vector<const uint8_t *> & pool_k, size_t pool_nb2,
    int L, int HK, int D, int ct, int block_size,
    const std::vector<int32_t> & phys_blocks, const std::vector<int32_t> & dst_k2_slots,
    void * k2_dev, std::string * err = nullptr, bool * out_synced = nullptr);

// Batch-quantize flat host Q8_0 K archives (`host_q8_k[i]` has L*HK*ct*(D/32)*34 bytes,
// matching `evict_chunks` host layout) into `dst_k2_slots[i]` on GPU using bounded
// staging inside `ws` (<= 32 chunks / 36 MiB per batch).
bool kvflash_k2_quantize_flat_q8(
    KvFlashFusedWs * ws, int L, int HK, int D, int ct,
    const std::vector<const uint8_t *> & host_q8_k,
    const std::vector<int32_t> & dst_k2_slots,
    void * k2_dev, std::string * err = nullptr,
    bool * out_synced = nullptr);

// Mixed resident paged Q8_0 + evicted K2 device-archive fused chunk-mass scorer.
// `qsum` (host): [nq][L*Hq][D/32] float per-32-block query sums (from kvflash_quantize_q8_1_with_sum).
bool kvflash_fused_run_paged(
    KvFlashFusedWs * ws, const KvFlashFusedGeom & g, const KvFlashFusedPagedK & k,
    const int8_t * q8, const float * qd, const float * qsum,
    size_t max_partial_bytes, float * out_mean, float * out_top, float * out_max,
    KvFlashFusedTiming * tm, std::string * err);

// ---- Coalesced GPU Gather/Scatter + Double-Buffered Pinned DMA ----

struct KvFlashPlaneDesc {
    uint8_t * base = nullptr;   // device pointer (tensor->data + plane.offset)
    size_t block_bytes = 0;     // bytes per physical block in this plane
    size_t chunk_offset = 0;    // byte offset of this plane inside a flat host chunk
};

// Coalesced GPU gather (D2H) or scatter (H2D) for `n_chunks` paged KV chunks.
// Packs/unpacks all planes and scattered physical blocks on GPU into/from a
// contiguous device staging buffer and streams batches through double-buffered
// pinned host RAM (up to 2 x ~16 MiB), turning 10,000s of small strided copies
// into a handful of large contiguous PCIe DMAs.
// `phys_blocks` has `n_chunks * blocks_per_chunk` entries; entries equal to
// UINT32_MAX (partial tail chunk) zero the destination on D2H and are skipped
// on H2D.
// If `out_unsupported` is set to true on a false return, the caller may safely
// fall back to PinnedTransfer (e.g. host/CPU tensors, multi-device planes, or
// transient staging memory exhaustion prior to launching GPU work).
bool kvflash_paged_transfer_gpu(
    KvFlashFusedWs * ws,
    const std::vector<KvFlashPlaneDesc> & planes,
    int blocks_per_chunk,
    size_t chunk_bytes,
    const uint32_t * phys_blocks,
    uint8_t * const * host_chunks,
    int n_chunks,
    bool is_d2h,
    bool * out_unsupported = nullptr,
    std::string * err = nullptr,
    bool * out_synced = nullptr);

}  // namespace luce::common

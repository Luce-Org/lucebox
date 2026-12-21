// Runtime decode, verify, and WMMA prefill MoE kernels for GGML_TYPE_LUCE_LUTVQ (108).
//
// Supports both NVIDIA CUDA and AMD ROCm/HIP (RDNA3 gfx1151, RDNA4 gfx1201,
// CDNA) using ggml's logical WARP_SIZE=32, ggml_cuda_dp4a, and warp shuffles.
//
// Dispatch paths:
//   - Decode / spec-decode verify (n_tokens < 32):
//     Exact ROT Q8 + TW=8 integer dot products with supergroup-outer LDS LUT
//     caching (`s_lut` 2-8 KB, `s_xq` <= 1.5 KB for up to 6 deduplicated routes),
//     multi-row LUT amortization (`R_ITER = 2` rows per 8-lane group = 64 rows/block),
//     parallel 32-bit shift-register unpacking (zero 64-bit shifts, zero serial edge
//     dependency, zero scratch spills), and on-device route deduplication across
//     verify tokens (100% stream-sync-free, 100% CUDA/HIP-graph-capturable, 100%
//     bit-invariant between T=1 and T=5, matching `STANDALONE_REF_DECODER_PY` and
//     `ggml-luce-lutvq.h` to 0 ULP).
//   - Prefill (n_tokens >= 32 on RDNA3/4):
//     Exploits Q256 orthogonality X @ (W_rot @ Q256^T)^T = (X @ Q256) @ W_rot^T
//     to eliminate 100% of weight FWHTs, rotating activations once to FP16,
//     caching each supergroup's INT8 LUT in LDS once per 256 K-elements with
//     software-pipelined activation prefetch, and accumulating directly on
//     RDNA3/4 F16->F32 WMMA tensor cores with fused Gate+Up+SwiGLU_DS4 kept
//     strictly in registers.
//   - Direct 2D expert-slice `GGML_OP_MUL_MAT`:
//     Uses the same orthogonality identity with rotated FP16 activations +
//     zero-FWHT LDS rotated weight dequantization + cuBLAS/hipBLAS FP16->FP32 GEMM.

#include "lutvq.cuh"
#include "ggml-luce-lutvq.h"
#include "mmid.cuh"
#include "unary.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <type_traits>
#include <vector>

#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && (defined(RDNA3) || defined(RDNA4))
#define LUTVQ_WMMA_DEVICE 1
#else
#define LUTVQ_WMMA_DEVICE 0
#endif

namespace {

struct LutVqEntry {
    const void * base;                     // scales.f16 tensor base pointer (registry key)
    size_t scales_expert_stride;           // byte stride between experts in scales.f16
    size_t scales_expert_bytes;            // out * (in / 256) * 2
    int n_experts;
    int out;
    int in;
    const uint8_t * codes;                 // device slab of variable-length packed trellis codes
    size_t codes_bytes;
    const luce_lutvq_expert_desc * descs;  // device array [n_experts] of 32-byte descriptors
    const int8_t * lut_d8;                 // device [n_sg, 1024, 8] or nullptr if unused
    const int8_t * lut_d4;                 // device [n_sg, 1024, 4] or nullptr if unused
    const int8_t * lut_d2;                 // device [n_sg, 1024, 2] or nullptr if unused
    const int8_t * q256_signs;             // device [256] Rademacher +/-1 signs
    int device;                            // explicit owning GPU device index
    bool owns_device_buffers;              // true for register_host, false for register_device
    std::vector<luce_lutvq_expert_desc> host_descs; // validated host copy (avoids D2H sync in dequant)
    int8_t host_q256_signs[256];           // validated host copy (enforces matching signs in fused GLU)
};

std::recursive_mutex g_lutvq_mtx;
std::vector<LutVqEntry> g_lutvq_registry;
std::atomic<uint64_t> g_lutvq_registry_gen{1};

thread_local size_t g_lutvq_mmid_launches      = 0;
thread_local size_t g_lutvq_glu_launches       = 0;
thread_local size_t g_lutvq_wmma_launches      = 0;
thread_local size_t g_lutvq_wmma_bn64_launches = 0;
thread_local size_t g_lutvq_mm_launches        = 0;

struct LutVqCaptureQuiesceGuard {
    LutVqCaptureQuiesceGuard()  { ggml_cuda_capture_quiesce_enter(); }
    ~LutVqCaptureQuiesceGuard() { ggml_cuda_capture_quiesce_exit(); }
    LutVqCaptureQuiesceGuard(const LutVqCaptureQuiesceGuard &) = delete;
    LutVqCaptureQuiesceGuard & operator=(const LutVqCaptureQuiesceGuard &) = delete;
};

struct LutVqDeviceGuard {
    int prev = -1;
    bool active = false;
    bool valid = false;
    explicit LutVqDeviceGuard(int dev) {
        if (cudaGetDevice(&prev) != cudaSuccess) return;
        if (dev == prev) {
            valid = true;
            return;
        }
        if (cudaSetDevice(dev) == cudaSuccess) {
            active = true;
            valid = true;
        }
    }
    ~LutVqDeviceGuard() {
        if (active) (void) cudaSetDevice(prev);
    }
};

static bool lutvq_device_valid(int device) {
    int count = 0;
    if (device < 0 || cudaGetDeviceCount(&count) != cudaSuccess || device >= count) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

static void lutvq_free_entry_device(LutVqEntry & e) {
    // Always synchronize the owning device before retiring an entry so both
    // registry-owned slabs and caller-borrowed `register_device` buffers have a
    // strict completion guarantee across all queued streams and graph replays.
    LutVqDeviceGuard guard(e.device);
    if (!guard.valid) {
        GGML_ABORT("lutvq: failed to select owning device during unregister");
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!e.owns_device_buffers) {
        e.codes = nullptr;
        e.descs = nullptr;
        e.lut_d8 = nullptr;
        e.lut_d4 = nullptr;
        e.lut_d2 = nullptr;
        e.q256_signs = nullptr;
        return;
    }
    auto free_ptr = [&](const void *& p) {
        if (p) {
            const cudaError_t err = ggml_cuda_free_weight(const_cast<void *>(p), e.device);
            p = nullptr;
            if (err != cudaSuccess) CUDA_CHECK(err);
        }
    };
    const void * p_codes = e.codes;
    const void * p_descs = e.descs;
    const void * p_d8    = e.lut_d8;
    const void * p_d4    = e.lut_d4;
    const void * p_d2    = e.lut_d2;
    const void * p_signs = e.q256_signs;
    e.codes = nullptr;
    e.descs = nullptr;
    e.lut_d8 = nullptr;
    e.lut_d4 = nullptr;
    e.lut_d2 = nullptr;
    e.q256_signs = nullptr;
    free_ptr(p_codes);
    free_ptr(p_descs);
    free_ptr(p_d8);
    free_ptr(p_d4);
    free_ptr(p_d2);
    free_ptr(p_signs);
}

static bool lutvq_validate_registration(
        int device,
        const void * base,
        size_t scales_expert_stride,
        int n_experts,
        int out,
        int in,
        const void * codes_ptr,
        size_t codes_bytes,
        const void * descs_dev_or_null,
        const luce_lutvq_expert_desc * descs_host,
        const int8_t * lut_d8, size_t lut_d8_bytes,
        const int8_t * lut_d4, size_t lut_d4_bytes,
        const int8_t * lut_d2, size_t lut_d2_bytes,
        const int8_t * q256_signs_ptr,
        const int8_t * q256_signs_host,
        size_t q256_signs_bytes,
        bool check_device_ptr_align,
        size_t * scales_expert_bytes_out) {
    if (!lutvq_device_valid(device)) {
        GGML_LOG_ERROR("lutvq: invalid owning device %d\n", device);
        return false;
    }
    if (!base || !codes_ptr || !descs_host || !q256_signs_ptr || !q256_signs_host ||
        n_experts <= 0 || out <= 0 || in <= 0 || (in % QK_LUCE_LUTVQ) != 0) {
        GGML_LOG_ERROR("lutvq: invalid registration arguments (E=%d out=%d in=%d)\n",
                       n_experts, out, in);
        return false;
    }
    if (q256_signs_bytes != 256u) {
        GGML_LOG_ERROR("lutvq: q256_signs must be 256 bytes (got %zu)\n", q256_signs_bytes);
        return false;
    }
    for (int i = 0; i < 256; ++i) {
        if (q256_signs_host[i] != 1 && q256_signs_host[i] != -1) {
            GGML_LOG_ERROR("lutvq: q256_signs[%d]=%d must be +/-1\n", i, (int) q256_signs_host[i]);
            return false;
        }
    }
    if (((uintptr_t) base % alignof(uint16_t)) != 0 ||
        (scales_expert_stride % alignof(uint16_t)) != 0) {
        GGML_LOG_ERROR("lutvq: scales base/stride must be 2-byte aligned\n");
        return false;
    }
    const size_t n_sg = (size_t) (in / QK_LUCE_LUTVQ);
    if (n_sg > (size_t) std::numeric_limits<size_t>::max() / (LUCE_LUTVQ_LUT_SIZE * 8u)) {
        GGML_LOG_ERROR("lutvq: LUT byte size overflow\n");
        return false;
    }
    const size_t want_d8 = n_sg * LUCE_LUTVQ_LUT_SIZE * 8u;
    const size_t want_d4 = n_sg * LUCE_LUTVQ_LUT_SIZE * 4u;
    const size_t want_d2 = n_sg * LUCE_LUTVQ_LUT_SIZE * 2u;

    if (lut_d8 != nullptr && lut_d8_bytes != want_d8) {
        GGML_LOG_ERROR("lutvq: lut_d8 size %zu != expected %zu\n", lut_d8_bytes, want_d8);
        return false;
    }
    if (lut_d4 != nullptr && lut_d4_bytes != want_d4) {
        GGML_LOG_ERROR("lutvq: lut_d4 size %zu != expected %zu\n", lut_d4_bytes, want_d4);
        return false;
    }
    if (lut_d2 != nullptr && lut_d2_bytes != want_d2) {
        GGML_LOG_ERROR("lutvq: lut_d2 size %zu != expected %zu\n", lut_d2_bytes, want_d2);
        return false;
    }
    if (check_device_ptr_align) {
        if (descs_dev_or_null && ((uintptr_t) descs_dev_or_null % alignof(uint64_t)) != 0) {
            GGML_LOG_ERROR("lutvq: device descs pointer must be 8-byte aligned\n");
            return false;
        }
        if (lut_d8 && ((uintptr_t) lut_d8 % alignof(int32_t)) != 0) {
            GGML_LOG_ERROR("lutvq: device lut_d8 pointer must be 4-byte aligned\n");
            return false;
        }
        if (lut_d4 && ((uintptr_t) lut_d4 % alignof(int32_t)) != 0) {
            GGML_LOG_ERROR("lutvq: device lut_d4 pointer must be 4-byte aligned\n");
            return false;
        }
        if (lut_d2 && ((uintptr_t) lut_d2 % alignof(uint16_t)) != 0) {
            GGML_LOG_ERROR("lutvq: device lut_d2 pointer must be 2-byte aligned\n");
            return false;
        }
    }

    const uint64_t expected_scales = luce_lutvq_expected_scales_bytes(out, in);
    if (expected_scales == 0 || expected_scales > std::numeric_limits<size_t>::max()) {
        GGML_LOG_ERROR("lutvq: scales byte size overflow\n");
        return false;
    }
    if (scales_expert_stride < (size_t) expected_scales) {
        GGML_LOG_ERROR("lutvq: scales stride (%zu) smaller than expert scales (%llu)\n",
                       scales_expert_stride, (unsigned long long) expected_scales);
        return false;
    }
    const uintptr_t base_addr = (uintptr_t) base;
    if ((size_t) (n_experts - 1) >
            std::numeric_limits<size_t>::max() / scales_expert_stride) {
        GGML_LOG_ERROR("lutvq: expert address span overflow\n");
        return false;
    }
    const size_t span = (size_t) (n_experts - 1) * scales_expert_stride;
    if (span > std::numeric_limits<uintptr_t>::max() - base_addr ||
        (size_t) expected_scales > std::numeric_limits<uintptr_t>::max() - (base_addr + span)) {
        GGML_LOG_ERROR("lutvq: registered scales range overflows address space\n");
        return false;
    }

    for (int e = 0; e < n_experts; ++e) {
        const luce_lutvq_expert_desc & d = descs_host[e];
        if (!luce_lutvq_mode_valid(d.mode)) {
            GGML_LOG_ERROR("lutvq: expert %d has invalid mode %u\n", e, (unsigned) d.mode);
            return false;
        }
        const luce_lutvq_mode_spec sp = luce_lutvq_get_mode_spec(d.mode);
        const uint64_t want_codes = luce_lutvq_expected_codes_bytes(d.mode, out, in);
        if (want_codes == 0 || (uint64_t) d.codes_bytes != want_codes) {
            GGML_LOG_ERROR("lutvq: expert %d mode %u codes_bytes=%u != expected %llu\n",
                           e, (unsigned) d.mode, (unsigned) d.codes_bytes,
                           (unsigned long long) want_codes);
            return false;
        }
        if ((uint64_t) d.scales_bytes != expected_scales) {
            GGML_LOG_ERROR("lutvq: expert %d scales_bytes=%u != expected %llu\n",
                           e, (unsigned) d.scales_bytes,
                           (unsigned long long) expected_scales);
            return false;
        }
        if ((d.codes_offset % 256u) != 0) {
            GGML_LOG_ERROR("lutvq: expert %d codes_offset=%llu is not 256-byte aligned\n",
                           e, (unsigned long long) d.codes_offset);
            return false;
        }
        if (d.codes_offset > codes_bytes || want_codes > codes_bytes - d.codes_offset) {
            GGML_LOG_ERROR("lutvq: expert %d codes [%llu + %llu] exceed slab (%zu)\n",
                           e, (unsigned long long) d.codes_offset,
                           (unsigned long long) want_codes, codes_bytes);
            return false;
        }
        if (d.rotation_id != 0) {
            GGML_LOG_ERROR("lutvq: expert %d unsupported rotation_id=%u\n",
                           e, (unsigned) d.rotation_id);
            return false;
        }
        if (d.flags != LUCE_LUTVQ_FLAGS_V1) {
            GGML_LOG_ERROR("lutvq: expert %d unsupported flags=0x%02x (expected 0x%02x)\n",
                           e, (unsigned) d.flags, (unsigned) LUCE_LUTVQ_FLAGS_V1);
            return false;
        }
        const int8_t * need_lut = (sp.D == 8) ? lut_d8 : (sp.D == 4 ? lut_d4 : lut_d2);
        if (!need_lut) {
            GGML_LOG_ERROR("lutvq: expert %d uses D=%u but matching LUT pointer is null\n",
                           e, (unsigned) sp.D);
            return false;
        }
    }
    *scales_expert_bytes_out = (size_t) expected_scales;
    return true;
}

static const LutVqEntry * lutvq_find_base_locked(const void * vx) {
    for (const auto & e : g_lutvq_registry) {
        if (e.base == vx) return &e;
    }
    return nullptr;
}

static const LutVqEntry * lutvq_find_slice_locked(const void * vx, int * out_expert) {
    const uintptr_t addr = (uintptr_t) vx;
    for (const auto & e : g_lutvq_registry) {
        const uintptr_t b = (uintptr_t) e.base;
        if (addr < b) continue;
        const size_t diff = (size_t) (addr - b);
        const size_t idx = diff / e.scales_expert_stride;
        if (idx < (size_t) e.n_experts && diff == idx * e.scales_expert_stride) {
            if (out_expert) *out_expert = (int) idx;
            return &e;
        }
    }
    return nullptr;
}

static void lutvq_install_entry_locked(const LutVqEntry & fresh) {
    // Bump generation before syncing/freeing replaced slabs so any graph
    // checking generation under g_lutvq_mtx immediately sees invalidation.
    g_lutvq_registry_gen.fetch_add(1, std::memory_order_acq_rel);
    for (auto & e : g_lutvq_registry) {
        if (e.base == fresh.base) {
            lutvq_free_entry_device(e);
            e = fresh;
            return;
        }
    }
    g_lutvq_registry.push_back(fresh);
}

// ──────────────────── Device Helpers: FWHT256 + Parallel 32-bit Bit-Unpack ────────────────────

// Exact 8-stage Sylvester 256-point FWHT (256 threads / block):
//   - Inner 5 stages (len=1,2,4,8,16) run purely in warp shuffles (0 barriers)
//   - Outer 3 stages (len=32,64,128) run via shared memory (3 barriers total)
// Bit-for-bit IEEE-754 identical to 8-stage shared-memory FWHT.
static __device__ __forceinline__ float fwht256_warp_smem_reg(float v, float * s_x, int tid) {
    const int lane = tid & 31;
    #pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float other = __shfl_xor_sync(0xffffffff, v, len, WARP_SIZE);
        v = (lane & len) ? (other - v) : (v + other);
    }
    s_x[tid] = v;
    __syncthreads();
    #pragma unroll
    for (int len = 32; len <= 64; len <<= 1) {
        if (tid < 128) {
            const int grp = tid / len;
            const int j   = tid - grp * len;
            const int i0  = grp * (len << 1) + j;
            const int i1  = i0 + len;
            const float a = s_x[i0];
            const float b = s_x[i1];
            s_x[i0] = a + b;
            s_x[i1] = a - b;
        }
        __syncthreads();
    }
    const int j = tid & 127;
    const float a = s_x[j];
    const float b = s_x[j + 128];
    return (tid & 128) ? (a - b) : (a + b);
}

// Exact IEEE-754 float32 -> binary16 -> float32 rounding.
static __device__ __forceinline__ float lutvq_round_fp16_strict(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(x));
#endif
    return __half2float(__float2half(x));
}

// Zero-OOB little-endian unaligned loaders.
static __device__ __forceinline__ uint16_t lutvq_load_u16_unaligned(const uint8_t * __restrict__ p) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
#else
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
#endif
}

static __device__ __forceinline__ uint32_t lutvq_load_u32_unaligned(const uint8_t * __restrict__ p) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
#else
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) |
           ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
#endif
}

// Load 8 LSB-packed B-bit symbols (B in {5,6,7,8}) directly into two 32-bit
// registers (lo, hi) with zero OOB reads and zero 64-bit shift ops.
template <int B>
static __device__ __forceinline__ void lutvq_load_group_lohi(
        const uint8_t * __restrict__ p, uint32_t & lo, uint32_t & hi) {
    lo = lutvq_load_u32_unaligned(p);
    if constexpr (B == 8) {
        hi = lutvq_load_u32_unaligned(p + 4);
    } else if constexpr (B == 7) {
        hi = (uint32_t) lutvq_load_u16_unaligned(p + 4) | ((uint32_t) p[6] << 16);
    } else if constexpr (B == 6) {
        hi = (uint32_t) lutvq_load_u16_unaligned(p + 4);
    } else {
        static_assert(B == 5, "unsupported LUT-VQ symbol width");
        hi = (uint32_t) p[4];
    }
}

static __device__ __forceinline__ uint64_t lutvq_load_group_word(
        const uint8_t * __restrict__ p, int b) {
    uint32_t lo = 0, hi = 0;
    switch (b) {
        case 8: lutvq_load_group_lohi<8>(p, lo, hi); break;
        case 7: lutvq_load_group_lohi<7>(p, lo, hi); break;
        case 6: lutvq_load_group_lohi<6>(p, lo, hi); break;
        default: lutvq_load_group_lohi<5>(p, lo, hi); break;
    }
    return (uint64_t) lo | ((uint64_t) hi << 32);
}

// Pure 32-bit extraction of WIDTH bits at compile-time BIT_POS from (lo, hi).
template <int BIT_POS, int WIDTH>
static __device__ __forceinline__ uint32_t lutvq_extract_bits(uint32_t lo, uint32_t hi) {
    constexpr uint32_t mask = (1u << WIDTH) - 1u;
    if constexpr (BIT_POS + WIDTH <= 32) {
        return (lo >> BIT_POS) & mask;
    } else if constexpr (BIT_POS >= 32) {
        return (hi >> (BIT_POS - 32)) & mask;
    } else {
        constexpr int lo_bits = 32 - BIT_POS;
        return ((lo >> BIT_POS) | (hi << lo_bits)) & mask;
    }
}

// Compute all 8 trellis edge indices e[0..7] in parallel from (lo, hi) + prev0
// (zero serial dependency chain, zero 64-bit shifts!).
template <int B>
static __device__ __forceinline__ void lutvq_unpack_8_edges(
        uint32_t lo, uint32_t hi, uint32_t prev0, uint32_t e[8]) {
    constexpr uint32_t s_mask = (1u << (10 - B)) - 1u;
    const uint32_t u0 = lutvq_extract_bits<0 * B, B>(lo, hi);
    const uint32_t u1 = lutvq_extract_bits<1 * B, B>(lo, hi);
    const uint32_t u2 = lutvq_extract_bits<2 * B, B>(lo, hi);
    const uint32_t u3 = lutvq_extract_bits<3 * B, B>(lo, hi);
    const uint32_t u4 = lutvq_extract_bits<4 * B, B>(lo, hi);
    const uint32_t u5 = lutvq_extract_bits<5 * B, B>(lo, hi);
    const uint32_t u6 = lutvq_extract_bits<6 * B, B>(lo, hi);
    const uint32_t u7 = lutvq_extract_bits<7 * B, B>(lo, hi);
    e[0] = (prev0 << B) | u0;
    e[1] = ((u0 & s_mask) << B) | u1;
    e[2] = ((u1 & s_mask) << B) | u2;
    e[3] = ((u2 & s_mask) << B) | u3;
    e[4] = ((u3 & s_mask) << B) | u4;
    e[5] = ((u4 & s_mask) << B) | u5;
    e[6] = ((u5 & s_mask) << B) | u6;
    e[7] = ((u6 & s_mask) << B) | u7;
}

template <int MODE>
struct LutVqModeTraits {
    static constexpr int D = (MODE >= 5) ? 2 : (MODE >= 1 ? 4 : 8);
    static constexpr int B = (MODE >= 5) ? MODE : (MODE >= 1 ? MODE + 4 : 8);
    static constexpr int CH_BYTES = (128 / D) * B / 8;
    static constexpr int SG_BYTES = 2 * CH_BYTES;
    static constexpr int LUT_BYTES = LUCE_LUTVQ_LUT_SIZE * D;
};

static __host__ __device__ __forceinline__ const int8_t * lutvq_select_lut(
        uint8_t mode,
        const int8_t * lut_d8,
        const int8_t * lut_d4,
        const int8_t * lut_d2) {
    return (mode >= 5) ? lut_d2 : (mode >= 1 ? lut_d4 : lut_d8);
}

static __device__ __forceinline__ int lutvq_sg_code_bytes_runtime(uint8_t mode) {
    // 0->32, 1->40, 2->48, 3->56, 4->64, 5->80, 6->96, 7->112, 8->128
    return (mode >= 5) ? ((int) mode * 16) : ((mode >= 1) ? (((int) mode + 4) * 8) : 32);
}

static __device__ __forceinline__ int lutvq_lut_bytes_runtime(uint8_t mode) {
    return (mode >= 5) ? 2048 : ((mode >= 1) ? 4096 : 8192);
}

// Cooperatively load one supergroup's Direct 1024xD INT8 LUT (2, 4, or 8 KB) into 16B-aligned LDS.
// Keeps the rare unaligned fallback non-unrolled to prevent dead code bloat and register pressure.
template <int BLOCK_THREADS>
static __device__ __forceinline__ void lutvq_load_s_lut_runtime(
        int8_t * __restrict__ s_lut,
        const int8_t * __restrict__ C_sg,
        int lut_sg_bytes,
        int tid) {
    if ((((uintptr_t) C_sg) & 15u) == 0u) {
        uint4 * __restrict__ dst4 = reinterpret_cast<uint4 *>(s_lut);
        const uint4 * __restrict__ src4 = reinterpret_cast<const uint4 *>(C_sg);
        const int n4 = lut_sg_bytes >> 4;
        for (int i = tid; i < n4; i += BLOCK_THREADS) {
            dst4[i] = src4[i];
        }
    } else {
        uint16_t * __restrict__ dst2 = reinterpret_cast<uint16_t *>(s_lut);
        const uint16_t * __restrict__ src2 = reinterpret_cast<const uint16_t *>(C_sg);
        const int n2 = lut_sg_bytes >> 1;
        #pragma nounroll
        for (int i = tid; i < n2; i += BLOCK_THREADS) {
            dst2[i] = src2[i];
        }
    }
}

// Unpack one 32-weight sub-block `sub in [0..7]` of supergroup `sg` into
// 8 packed INT32 words (32 INT8 weights) using LDS-resident `s_lut`.
template <int MODE>
static __device__ __forceinline__ void lutvq_decode_sub32_words(
        const uint8_t * __restrict__ row_codes,
        const int8_t * __restrict__ s_lut,
        int sg,
        int sub,
        int32_t w32[8]) {
    const int half_idx    = sub >> 2;
    const int sub_in_half = sub & 3;
    constexpr int B        = LutVqModeTraits<MODE>::B;
    constexpr int ch_bytes = LutVqModeTraits<MODE>::CH_BYTES;
    const uint8_t * ch_ptr = row_codes + (size_t) (sg * 2 + half_idx) * (size_t) ch_bytes;

    if constexpr (MODE >= 5) {
        constexpr uint32_t s_mask = (1u << (10 - B)) - 1u;
        const int grp0 = sub_in_half * 2;
        const uint16_t * C16 = reinterpret_cast<const uint16_t *>(s_lut);

        #pragma unroll
        for (int g_off = 0; g_off < 2; ++g_off) {
            const int grp = grp0 + g_off;
            const uint32_t prev0 = (grp == 0)
                ? 0u
                : ((uint32_t) (ch_ptr[(grp - 1) * B + (B - 1)] >> (8 - B)) & s_mask);
            uint32_t lo, hi;
            lutvq_load_group_lohi<B>(ch_ptr + grp * B, lo, hi);
            uint32_t e[8];
            lutvq_unpack_8_edges<B>(lo, hi, prev0, e);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                w32[g_off * 4 + m] = (int32_t) ((uint32_t) C16[e[2 * m]] | ((uint32_t) C16[e[2 * m + 1]] << 16));
            }
        }
    } else if constexpr (MODE >= 1) {
        constexpr uint32_t s_mask = (1u << (10 - B)) - 1u;
        const int grp = sub_in_half;
        const uint32_t prev0 = (grp == 0)
            ? 0u
            : ((uint32_t) (ch_ptr[(grp - 1) * B + (B - 1)] >> (8 - B)) & s_mask);
        uint32_t lo, hi;
        lutvq_load_group_lohi<B>(ch_ptr + grp * B, lo, hi);
        uint32_t e[8];
        lutvq_unpack_8_edges<B>(lo, hi, prev0, e);
        const int32_t * C32 = reinterpret_cast<const int32_t *>(s_lut);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            w32[k] = C32[e[k]];
        }
    } else {
        const int t0 = sub_in_half * 4;
        const uint32_t prev0 = (t0 == 0) ? 0u : ((uint32_t) ch_ptr[t0 - 1] & 3u);
        const uint32_t syms = lutvq_load_u32_unaligned(ch_ptr + t0);
        const uint32_t u0 = syms & 0xFFu;
        const uint32_t u1 = (syms >> 8) & 0xFFu;
        const uint32_t u2 = (syms >> 16) & 0xFFu;
        const uint32_t u3 = (syms >> 24) & 0xFFu;
        const uint32_t e0 = (prev0 << 8) | u0;
        const uint32_t e1 = ((u0 & 3u) << 8) | u1;
        const uint32_t e2 = ((u1 & 3u) << 8) | u2;
        const uint32_t e3 = ((u2 & 3u) << 8) | u3;
        const int2 * C64 = reinterpret_cast<const int2 *>(s_lut);
        const int2 v0 = C64[e0];
        const int2 v1 = C64[e1];
        const int2 v2 = C64[e2];
        const int2 v3 = C64[e3];
        w32[0] = v0.x; w32[1] = v0.y;
        w32[2] = v1.x; w32[3] = v1.y;
        w32[4] = v2.x; w32[5] = v2.y;
        w32[6] = v3.x; w32[7] = v3.y;
    }
}

// Compact runtime mode dispatcher for decode/verify: keeps the entire outer sg loop
// and dp4a body shared across all 9 modes so kernels stay small (~3.5 KB, 100% L0 I$
// resident, low VGPR count, high wave occupancy).
static __device__ __forceinline__ void lutvq_decode_sub32_runtime(
        uint8_t mode,
        const uint8_t * __restrict__ row_codes,
        const int8_t * __restrict__ s_lut,
        int sg,
        int sub,
        int32_t w32[8]) {
    switch (mode) {
        case 0: lutvq_decode_sub32_words<0>(row_codes, s_lut, sg, sub, w32); break;
        case 1: lutvq_decode_sub32_words<1>(row_codes, s_lut, sg, sub, w32); break;
        case 2: lutvq_decode_sub32_words<2>(row_codes, s_lut, sg, sub, w32); break;
        case 3: lutvq_decode_sub32_words<3>(row_codes, s_lut, sg, sub, w32); break;
        case 4: lutvq_decode_sub32_words<4>(row_codes, s_lut, sg, sub, w32); break;
        case 5: lutvq_decode_sub32_words<5>(row_codes, s_lut, sg, sub, w32); break;
        case 6: lutvq_decode_sub32_words<6>(row_codes, s_lut, sg, sub, w32); break;
        case 7: lutvq_decode_sub32_words<7>(row_codes, s_lut, sg, sub, w32); break;
        default: lutvq_decode_sub32_words<8>(row_codes, s_lut, sg, sub, w32); break;
    }
}

// ──────────────────── Phase 1: Activation Rotation Kernels ────────────────────

// Rotate input rows with Q256 and quantize per-256 supergroup to ROT Q8 (exact silicon parity).
// Grid: (n_sg, min(n_act_rows, 65535)), Block: 256 threads.
__global__ void lutvq_rot_q8_kernel(
        const float * __restrict__ src1,
        const int8_t * __restrict__ q256_signs,
        int8_t * __restrict__ x_q8_out,
        float * __restrict__ ax_s_out,
        int n_sg,
        int ne11,
        int64_t n_act_rows,
        int64_t src1_s1,
        int64_t src1_s2) {
    const int sg  = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;

    __shared__ float s_x[256];
    __shared__ float s_wmax[8];
    __shared__ int   s_huge;

    const float sign = (float) q256_signs[tid];

    for (int64_t act_row = (int64_t) blockIdx.y; act_row < n_act_rows; act_row += (int64_t) gridDim.y) {
        const int64_t tok  = act_row / (int64_t) ne11;
        const int64_t slot = act_row - tok * (int64_t) ne11;
        const float * x_row = src1 + tok * src1_s2 + slot * src1_s1;

        const float raw = x_row[sg * 256 + tid] * sign;
        if (tid == 0) s_huge = 0;
        __syncthreads();
        if (fabsf(raw) > 1.0e35f) {
            atomicOr(&s_huge, 1);
        }
        __syncthreads();

        float v;
        if (s_huge == 0) {
            v = fwht256_warp_smem_reg(raw, s_x, tid) * 0.0625f;
        } else {
            // Exact 2^-16 pre-scale prevents intermediate FWHT overflow for all finite F32 inputs.
            v = fwht256_warp_smem_reg(raw * (1.0f / 65536.0f), s_x, tid) * 4096.0f;
        }

        float vmax = fabsf(v);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float o = __shfl_xor_sync(0xffffffff, vmax, offset, WARP_SIZE);
            if (o > vmax) vmax = o;
        }
        if ((tid & 31) == 0) {
            s_wmax[tid >> 5] = vmax;
        }
        __syncthreads();

        float gmax = s_wmax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_wmax[w] > gmax) gmax = s_wmax[w];
        }

        const float ax_s_raw = lutvq_round_fp16_strict(gmax * (1.0f / 127.0f));
        // Clamp extreme finite FP16 scale overflow (+Inf) to max finite binary16 so
        // s_axs * 0.0f cannot produce NaN while preserving exact silicon parity for
        // all ordinary inputs (ax_s_raw <= 65504.0f) and preserving NaN propagation.
        const float ax_s = (ax_s_raw > 65504.0f) ? 65504.0f : ax_s_raw;
        if (tid == 0) {
            ax_s_out[act_row * (int64_t) n_sg + sg] = ax_s;
        }

        int qi = 0;
        if (ax_s > 0.0f) {
            if (v >= 127.0f * ax_s) {
                qi = 127;
            } else if (v <= -127.0f * ax_s) {
                qi = -127;
            } else {
                qi = __float2int_rn(__fdiv_rn(v, ax_s));
                qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
            }
        }
        x_q8_out[(act_row * (int64_t) n_sg + sg) * 256 + tid] = (int8_t) qi;
        __syncthreads();
    }
}

// Rotate F32 activation rows with Q256 directly to contiguous FP16 for WMMA prefill / rotated GEMM.
// Preserves exact arithmetic for ordinary inputs (|x| <= 1e35) and applies exact power-of-2
// pre-scaling for extreme finite inputs so intermediate FWHT sums never overflow F32.
// Grid: (n_sg, min(n_act_rows, 65535)), Block: 256 threads.
__global__ void lutvq_rot_fp16_kernel(
        const float * __restrict__ src1,
        const int8_t * __restrict__ q256_signs,
        half * __restrict__ x_rot_f16_out,
        int n_sg,
        int ne11,
        int64_t n_act_rows,
        int64_t src1_s1,
        int64_t src1_s2) {
    const int sg  = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;

    __shared__ float s_x[256];
    __shared__ int   s_huge;
    const float sign = (float) q256_signs[tid];

    for (int64_t act_row = (int64_t) blockIdx.y; act_row < n_act_rows; act_row += (int64_t) gridDim.y) {
        const int64_t tok  = act_row / (int64_t) ne11;
        const int64_t slot = act_row - tok * (int64_t) ne11;
        const float * x_row = src1 + tok * src1_s2 + slot * src1_s1;

        const float raw = x_row[sg * 256 + tid] * sign;
        if (tid == 0) s_huge = 0;
        __syncthreads();
        if (fabsf(raw) > 1.0e35f) {
            atomicOr(&s_huge, 1);
        }
        __syncthreads();

        float v;
        if (s_huge == 0) {
            v = fwht256_warp_smem_reg(raw, s_x, tid) * 0.0625f;
        } else {
            // Exact 2^-16 pre-scale keeps every intermediate butterfly <= 256 * FLT_MAX * 2^-16
            // (~1.33e36 < FLT_MAX) for all finite F32 inputs while preserving Inf/NaN semantics.
            v = fwht256_warp_smem_reg(raw * (1.0f / 65536.0f), s_x, tid) * 4096.0f;
        }
        // Clamp extreme finite rotated coordinates to max finite binary16 so
        // orthogonal rotation cannot turn finite inputs into +/-Inf -> 0*Inf = NaN,
        // while preserving NaN propagation via ordered comparisons.
        const float vc = (v > 65504.0f) ? 65504.0f : ((v < -65504.0f) ? -65504.0f : v);
        x_rot_f16_out[(act_row * (int64_t) n_sg + sg) * 256 + tid] = __float2half(vc);
        __syncthreads();
    }
}

// ──────────────────── Phase 2A: Decode & Spec-Verify LDS Kernels (n_tokens < 32) ────────────────────

static constexpr int LUTVQ_GROUP_MAX_PAIRS = 512;
static constexpr int LUTVQ_GROUP_TILE_K    = 6;
static constexpr int LUTVQ_LDS_THREADS     = 256;   // 32 row-groups x 8 sub-blocks
static constexpr int LUTVQ_LDS_GROUPS      = 32;

struct LutVqRouteTile {
    int32_t eid;                          // expert id in [0..n_experts-1], or -1 for masked zero tile
    int16_t count;                        // 1..LUTVQ_GROUP_TILE_K
    int16_t pad;
    int32_t tok[LUTVQ_GROUP_TILE_K];
    int32_t slot[LUTVQ_GROUP_TILE_K];
};

// On-device route deduplicator for decode/verify batches (n_pairs <= 512):
// Packs all (tok, slot) pairs sharing the same expert into tiles of <= 6 pairs
// inside LDS (~0.2 us, zero host sync, zero cudaMemsetAsync, 100% graph-safe).
__global__ void lutvq_group_routes_kernel(
        const int32_t * __restrict__ ids,
        LutVqRouteTile * __restrict__ tiles_out,
        int32_t * __restrict__ n_tiles_out,
        int n_tokens,
        int n_expert_used,
        int n_experts,
        int64_t ids_s0,
        int64_t ids_s1) {
    __shared__ LutVqRouteTile s_tiles[LUTVQ_GROUP_MAX_PAIRS];
    __shared__ int32_t s_n_tiles;

    if (threadIdx.x == 0) {
        int32_t nt = 0;
        for (int tok = 0; tok < n_tokens; ++tok) {
            for (int slot = 0; slot < n_expert_used; ++slot) {
                int32_t eid = ids[(int64_t) tok * ids_s1 + (int64_t) slot * ids_s0];
                if (eid < 0 || eid >= n_experts) eid = -1;
                int placed = 0;
                for (int ti = 0; ti < nt; ++ti) {
                    if (s_tiles[ti].eid == eid && s_tiles[ti].count < LUTVQ_GROUP_TILE_K) {
                        const int k = s_tiles[ti].count++;
                        s_tiles[ti].tok[k]  = tok;
                        s_tiles[ti].slot[k] = slot;
                        placed = 1;
                        break;
                    }
                }
                if (!placed) {
                    LutVqRouteTile t{};
                    t.eid     = eid;
                    t.count   = 1;
                    t.tok[0]  = tok;
                    t.slot[0] = slot;
                    s_tiles[nt++] = t;
                }
            }
        }
        s_n_tiles = nt;
        *n_tiles_out = nt;
    }
    __syncthreads();

    const int32_t nt = s_n_tiles;
    for (int i = (int) threadIdx.x; i < nt; i += (int) blockDim.x) {
        tiles_out[i] = s_tiles[i];
    }
}

// Shared supergroup-outer LDS evaluator for `R_ITER` rows per 8-lane group
// (`32 * R_ITER` rows per 256-thread block) and `MAX_K` tokens (`1` direct, `6` grouped).
// Zero private scratch memory: `s_act_rows` lives in LDS and `acc` uses compile-time
// unrolled register arrays. Single shared outer loop across all 9 modes -> tiny I$ footprint.
template <int MAX_K, int R_ITER>
static __device__ __forceinline__ void lutvq_lds_eval_matrix(
        uint8_t mode,
        const uint8_t * __restrict__ exp_codes,
        const half * __restrict__ exp_scales,
        const int8_t * __restrict__ lut,
        const int8_t * __restrict__ x_q8,
        const float * __restrict__ ax_s,
        const int64_t * __restrict__ s_act_rows,
        int k_cnt,
        int row_base,
        int out,
        int n_sg,
        int tid,
        int sub,
        int8_t * __restrict__ s_lut,
        int8_t * __restrict__ s_xq,
        float * __restrict__ s_axs,
        float acc[R_ITER][MAX_K]) {
    const int sg_code_bytes = lutvq_sg_code_bytes_runtime(mode);
    const int lut_sg_bytes  = lutvq_lut_bytes_runtime(mode);
    const size_t row_code_stride = (size_t) n_sg * (size_t) sg_code_bytes;

    #pragma unroll
    for (int ri = 0; ri < R_ITER; ++ri) {
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            acc[ri][k] = 0.0f;
        }
    }

    for (int sg = 0; sg < n_sg; ++sg) {
        const int8_t * C_sg = lut + (size_t) sg * (size_t) lut_sg_bytes;
        lutvq_load_s_lut_runtime<LUTVQ_LDS_THREADS>(s_lut, C_sg, lut_sg_bytes, tid);

        if constexpr (MAX_K == 1) {
            if (tid < 16) {
                reinterpret_cast<uint4 *>(s_xq)[tid] =
                    reinterpret_cast<const uint4 *>(x_q8 + (s_act_rows[0] * (int64_t) n_sg + sg) * 256)[tid];
            }
            if (tid == 0) {
                s_axs[0] = ax_s[s_act_rows[0] * (int64_t) n_sg + sg];
            }
        } else {
            if (tid < k_cnt * 16) {
                const int kk = tid >> 4;
                const int q  = tid & 15;
                reinterpret_cast<uint4 *>(s_xq + kk * 256)[q] =
                    reinterpret_cast<const uint4 *>(x_q8 + (s_act_rows[kk] * (int64_t) n_sg + sg) * 256)[q];
            }
            if (tid < k_cnt) {
                s_axs[tid] = ax_s[s_act_rows[tid] * (int64_t) n_sg + sg];
            }
        }
        __syncthreads();

        // For MAX_K == 1, hoist this lane's 32 activation bytes into registers ONCE
        // across all R_ITER rows (eliminating R_ITER-1 redundant LDS reads!).
        int4 x0_reg, x1_reg;
        if constexpr (MAX_K == 1) {
            const int4 * xq16 = reinterpret_cast<const int4 *>(s_xq + sub * 32);
            x0_reg = xq16[0];
            x1_reg = xq16[1];
        }

        #pragma unroll
        for (int ri = 0; ri < R_ITER; ++ri) {
            const int row = row_base + ri * LUTVQ_LDS_GROUPS;
            const bool row_valid = row < out;

            int32_t w32[8];
            if (row_valid) {
                const uint8_t * row_codes = exp_codes + (size_t) row * row_code_stride;
                lutvq_decode_sub32_runtime(mode, row_codes, s_lut, sg, sub, w32);
            }

            const float eff_rs = (row_valid && sub == 0)
                ? (__half2float(exp_scales[(size_t) row * (size_t) n_sg + sg]) * LUCE_LUTVQ_EXP27_INV)
                : 0.0f;

            if constexpr (MAX_K == 1) {
                int32_t d = 0;
                if (row_valid) {
                    d = ggml_cuda_dp4a(x0_reg.x, w32[0], d);
                    d = ggml_cuda_dp4a(x0_reg.y, w32[1], d);
                    d = ggml_cuda_dp4a(x0_reg.z, w32[2], d);
                    d = ggml_cuda_dp4a(x0_reg.w, w32[3], d);
                    d = ggml_cuda_dp4a(x1_reg.x, w32[4], d);
                    d = ggml_cuda_dp4a(x1_reg.y, w32[5], d);
                    d = ggml_cuda_dp4a(x1_reg.z, w32[6], d);
                    d = ggml_cuda_dp4a(x1_reg.w, w32[7], d);
                }
                d += __shfl_xor_sync(0xffffffff, d, 4, 8);
                d += __shfl_xor_sync(0xffffffff, d, 2, 8);
                d += __shfl_xor_sync(0xffffffff, d, 1, 8);
                if (row_valid && sub == 0) {
                    acc[ri][0] += lutvq_round_fp16_strict((float) d * (s_axs[0] * eff_rs));
                }
            } else {
                #pragma unroll
                for (int k = 0; k < MAX_K; ++k) {
                    if (k < k_cnt) {
                        int32_t d = 0;
                        if (row_valid) {
                            const int4 * xq16 = reinterpret_cast<const int4 *>(s_xq + k * 256 + sub * 32);
                            const int4 x0 = xq16[0];
                            const int4 x1 = xq16[1];
                            d = ggml_cuda_dp4a(x0.x, w32[0], d);
                            d = ggml_cuda_dp4a(x0.y, w32[1], d);
                            d = ggml_cuda_dp4a(x0.z, w32[2], d);
                            d = ggml_cuda_dp4a(x0.w, w32[3], d);
                            d = ggml_cuda_dp4a(x1.x, w32[4], d);
                            d = ggml_cuda_dp4a(x1.y, w32[5], d);
                            d = ggml_cuda_dp4a(x1.z, w32[6], d);
                            d = ggml_cuda_dp4a(x1.w, w32[7], d);
                        }
                        d += __shfl_xor_sync(0xffffffff, d, 4, 8);
                        d += __shfl_xor_sync(0xffffffff, d, 2, 8);
                        d += __shfl_xor_sync(0xffffffff, d, 1, 8);
                        if (row_valid && sub == 0) {
                            acc[ri][k] += lutvq_round_fp16_strict((float) d * (s_axs[k] * eff_rs));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Direct LDS-cached kernel for T=1 decode (or ungrouped fallback when n_pairs > 512).
// Grid: (ceil(out / (32 * R_ITER)), n_expert_used, min(n_tokens, 65535)), Block: 256.
template <int GLU_MODE, int R_ITER = 2>
__launch_bounds__(LUTVQ_LDS_THREADS)
__global__ void lutvq_moe_lds_direct_kernel(
        const uint8_t * __restrict__ up_scales_base,
        size_t up_scales_stride,
        const uint8_t * __restrict__ up_codes_base,
        const luce_lutvq_expert_desc * __restrict__ up_descs,
        const int8_t * __restrict__ up_lut_d8,
        const int8_t * __restrict__ up_lut_d4,
        const int8_t * __restrict__ up_lut_d2,
        const uint8_t * __restrict__ gate_scales_base,
        size_t gate_scales_stride,
        const uint8_t * __restrict__ gate_codes_base,
        const luce_lutvq_expert_desc * __restrict__ gate_descs,
        const int8_t * __restrict__ gate_lut_d8,
        const int8_t * __restrict__ gate_lut_d4,
        const int8_t * __restrict__ gate_lut_d2,
        const int8_t * __restrict__ x_q8,
        const float * __restrict__ ax_s,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        int out,
        int n_sg,
        int n_experts,
        int n_tokens,
        int ne11,
        int64_t ids_s0,
        int64_t ids_s1,
        int64_t dst_s1,
        int64_t dst_s2,
        float glu_limit) {
    __shared__ __align__(16) int8_t s_lut[8192];
    __shared__ __align__(16) int8_t s_xq[256];
    __shared__ float   s_axs[1];
    __shared__ int64_t s_act_rows[1];

    const int tid      = (int) threadIdx.x;
    const int r_loc    = tid >> 3;
    const int sub      = tid & 7;
    const int row_base = (int) blockIdx.x * (LUTVQ_LDS_GROUPS * R_ITER) + r_loc;
    const int slot     = (int) blockIdx.y;

    for (int64_t tok = (int64_t) blockIdx.z; tok < (int64_t) n_tokens; tok += (int64_t) gridDim.z) {
        const int32_t eid = ids[tok * ids_s1 + (int64_t) slot * ids_s0];
        if (eid < 0 || eid >= n_experts) {
            if (sub == 0) {
                #pragma unroll
                for (int ri = 0; ri < R_ITER; ++ri) {
                    const int row = row_base + ri * LUTVQ_LDS_GROUPS;
                    if (row < out) {
                        dst[tok * dst_s2 + (int64_t) slot * dst_s1 + row] = 0.0f;
                    }
                }
            }
            continue;
        }

        if (tid == 0) {
            s_act_rows[0] = tok * (int64_t) ne11 + (int64_t) (slot % ne11);
        }
        __syncthreads();

        float u_acc[R_ITER][1];
        {
            const luce_lutvq_expert_desc ud = up_descs[eid];
            const uint8_t * u_codes  = up_codes_base + ud.codes_offset;
            const half    * u_scales = reinterpret_cast<const half *>(up_scales_base + (size_t) eid * up_scales_stride);
            const int8_t  * u_lut    = lutvq_select_lut(ud.mode, up_lut_d8, up_lut_d4, up_lut_d2);
            lutvq_lds_eval_matrix<1, R_ITER>(
                    ud.mode, u_codes, u_scales, u_lut, x_q8, ax_s,
                    s_act_rows, 1, row_base, out, n_sg, tid, sub,
                    s_lut, s_xq, s_axs, u_acc);
        }

        if constexpr (GLU_MODE == 1) {
            float g_acc[R_ITER][1];
            {
                const luce_lutvq_expert_desc gd = gate_descs[eid];
                const uint8_t * g_codes  = gate_codes_base + gd.codes_offset;
                const half    * g_scales = reinterpret_cast<const half *>(gate_scales_base + (size_t) eid * gate_scales_stride);
                const int8_t  * g_lut    = lutvq_select_lut(gd.mode, gate_lut_d8, gate_lut_d4, gate_lut_d2);
                lutvq_lds_eval_matrix<1, R_ITER>(
                        gd.mode, g_codes, g_scales, g_lut, x_q8, ax_s,
                        s_act_rows, 1, row_base, out, n_sg, tid, sub,
                        s_lut, s_xq, s_axs, g_acc);
            }
            if (sub == 0) {
                #pragma unroll
                for (int ri = 0; ri < R_ITER; ++ri) {
                    const int row = row_base + ri * LUTVQ_LDS_GROUPS;
                    if (row < out) {
                        dst[tok * dst_s2 + (int64_t) slot * dst_s1 + row] =
                            ggml_cuda_op_swiglu_ds4_single(g_acc[ri][0], u_acc[ri][0], glu_limit);
                    }
                }
            }
        } else {
            if (sub == 0) {
                #pragma unroll
                for (int ri = 0; ri < R_ITER; ++ri) {
                    const int row = row_base + ri * LUTVQ_LDS_GROUPS;
                    if (row < out) {
                        dst[tok * dst_s2 + (int64_t) slot * dst_s1 + row] = u_acc[ri][0];
                    }
                }
            }
        }
    }
}

// Route-deduplicated LDS-cached kernel for spec-decode verify & small batches (T=2..31, n_pairs <= 512).
// Zero private scratch memory (`ScratchSize = 0`): tile metadata cached in LDS.
// Grid: (ceil(out / (32 * R_ITER)), n_pairs, 1), Block: 256.
template <int GLU_MODE, int R_ITER = 2>
__launch_bounds__(LUTVQ_LDS_THREADS)
__global__ void lutvq_moe_lds_grouped_kernel(
        const uint8_t * __restrict__ up_scales_base,
        size_t up_scales_stride,
        const uint8_t * __restrict__ up_codes_base,
        const luce_lutvq_expert_desc * __restrict__ up_descs,
        const int8_t * __restrict__ up_lut_d8,
        const int8_t * __restrict__ up_lut_d4,
        const int8_t * __restrict__ up_lut_d2,
        const uint8_t * __restrict__ gate_scales_base,
        size_t gate_scales_stride,
        const uint8_t * __restrict__ gate_codes_base,
        const luce_lutvq_expert_desc * __restrict__ gate_descs,
        const int8_t * __restrict__ gate_lut_d8,
        const int8_t * __restrict__ gate_lut_d4,
        const int8_t * __restrict__ gate_lut_d2,
        const int8_t * __restrict__ x_q8,
        const float * __restrict__ ax_s,
        const LutVqRouteTile * __restrict__ tiles,
        const int32_t * __restrict__ n_tiles,
        float * __restrict__ dst,
        int out,
        int n_sg,
        int ne11,
        int64_t dst_s1,
        int64_t dst_s2,
        float glu_limit) {
    if ((int) blockIdx.y >= *n_tiles) return;

    __shared__ __align__(16) int8_t s_lut[8192];
    __shared__ __align__(16) int8_t s_xq[LUTVQ_GROUP_TILE_K * 256];
    __shared__ float   s_axs[LUTVQ_GROUP_TILE_K];
    __shared__ int64_t s_act_rows[LUTVQ_GROUP_TILE_K];
    __shared__ int64_t s_dst_offs[LUTVQ_GROUP_TILE_K];
    __shared__ int32_t s_eid;
    __shared__ int32_t s_k_cnt;

    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        const LutVqRouteTile t = tiles[blockIdx.y];
        s_eid   = t.eid;
        s_k_cnt = (int32_t) t.count;
        #pragma unroll
        for (int k = 0; k < LUTVQ_GROUP_TILE_K; ++k) {
            if (k < t.count) {
                s_act_rows[k] = (int64_t) t.tok[k] * (int64_t) ne11 + (int64_t) (t.slot[k] % ne11);
                s_dst_offs[k] = (int64_t) t.tok[k] * dst_s2 + (int64_t) t.slot[k] * dst_s1;
            } else {
                s_act_rows[k] = 0;
                s_dst_offs[k] = 0;
            }
        }
    }
    __syncthreads();

    const int32_t eid   = s_eid;
    const int k_cnt     = (int) s_k_cnt;
    const int r_loc     = tid >> 3;
    const int sub       = tid & 7;
    const int row_base  = (int) blockIdx.x * (LUTVQ_LDS_GROUPS * R_ITER) + r_loc;

    if (eid < 0) {
        if (sub == 0) {
            #pragma unroll
            for (int ri = 0; ri < R_ITER; ++ri) {
                const int row = row_base + ri * LUTVQ_LDS_GROUPS;
                if (row < out) {
                    #pragma unroll
                    for (int k = 0; k < LUTVQ_GROUP_TILE_K; ++k) {
                        if (k < k_cnt) {
                            dst[s_dst_offs[k] + row] = 0.0f;
                        }
                    }
                }
            }
        }
        return;
    }

    if (k_cnt == 1) {
        float u_acc[R_ITER][1];
        {
            const luce_lutvq_expert_desc ud = up_descs[eid];
            const uint8_t * u_codes  = up_codes_base + ud.codes_offset;
            const half    * u_scales = reinterpret_cast<const half *>(up_scales_base + (size_t) eid * up_scales_stride);
            const int8_t  * u_lut    = lutvq_select_lut(ud.mode, up_lut_d8, up_lut_d4, up_lut_d2);
            lutvq_lds_eval_matrix<1, R_ITER>(
                    ud.mode, u_codes, u_scales, u_lut, x_q8, ax_s,
                    s_act_rows, 1, row_base, out, n_sg, tid, sub,
                    s_lut, s_xq, s_axs, u_acc);
        }
        if constexpr (GLU_MODE == 1) {
            float g_acc[R_ITER][1];
            {
                const luce_lutvq_expert_desc gd = gate_descs[eid];
                const uint8_t * g_codes  = gate_codes_base + gd.codes_offset;
                const half    * g_scales = reinterpret_cast<const half *>(gate_scales_base + (size_t) eid * gate_scales_stride);
                const int8_t  * g_lut    = lutvq_select_lut(gd.mode, gate_lut_d8, gate_lut_d4, gate_lut_d2);
                lutvq_lds_eval_matrix<1, R_ITER>(
                        gd.mode, g_codes, g_scales, g_lut, x_q8, ax_s,
                        s_act_rows, 1, row_base, out, n_sg, tid, sub,
                        s_lut, s_xq, s_axs, g_acc);
            }
            if (sub == 0) {
                #pragma unroll
                for (int ri = 0; ri < R_ITER; ++ri) {
                    const int row = row_base + ri * LUTVQ_LDS_GROUPS;
                    if (row < out) {
                        dst[s_dst_offs[0] + row] =
                            ggml_cuda_op_swiglu_ds4_single(g_acc[ri][0], u_acc[ri][0], glu_limit);
                    }
                }
            }
        } else {
            if (sub == 0) {
                #pragma unroll
                for (int ri = 0; ri < R_ITER; ++ri) {
                    const int row = row_base + ri * LUTVQ_LDS_GROUPS;
                    if (row < out) {
                        dst[s_dst_offs[0] + row] = u_acc[ri][0];
                    }
                }
            }
        }
        return;
    }

    float u_acc[R_ITER][LUTVQ_GROUP_TILE_K];
    {
        const luce_lutvq_expert_desc ud = up_descs[eid];
        const uint8_t * u_codes  = up_codes_base + ud.codes_offset;
        const half    * u_scales = reinterpret_cast<const half *>(up_scales_base + (size_t) eid * up_scales_stride);
        const int8_t  * u_lut    = lutvq_select_lut(ud.mode, up_lut_d8, up_lut_d4, up_lut_d2);
        lutvq_lds_eval_matrix<LUTVQ_GROUP_TILE_K, R_ITER>(
                ud.mode, u_codes, u_scales, u_lut, x_q8, ax_s,
                s_act_rows, k_cnt, row_base, out, n_sg, tid, sub,
                s_lut, s_xq, s_axs, u_acc);
    }

    if constexpr (GLU_MODE == 1) {
        float g_acc[R_ITER][LUTVQ_GROUP_TILE_K];
        {
            const luce_lutvq_expert_desc gd = gate_descs[eid];
            const uint8_t * g_codes  = gate_codes_base + gd.codes_offset;
            const half    * g_scales = reinterpret_cast<const half *>(gate_scales_base + (size_t) eid * gate_scales_stride);
            const int8_t  * g_lut    = lutvq_select_lut(gd.mode, gate_lut_d8, gate_lut_d4, gate_lut_d2);
            lutvq_lds_eval_matrix<LUTVQ_GROUP_TILE_K, R_ITER>(
                    gd.mode, g_codes, g_scales, g_lut, x_q8, ax_s,
                    s_act_rows, k_cnt, row_base, out, n_sg, tid, sub,
                    s_lut, s_xq, s_axs, g_acc);
        }
        if (sub == 0) {
            #pragma unroll
            for (int ri = 0; ri < R_ITER; ++ri) {
                const int row = row_base + ri * LUTVQ_LDS_GROUPS;
                if (row < out) {
                    #pragma unroll
                    for (int k = 0; k < LUTVQ_GROUP_TILE_K; ++k) {
                        if (k < k_cnt) {
                            dst[s_dst_offs[k] + row] =
                                ggml_cuda_op_swiglu_ds4_single(g_acc[ri][k], u_acc[ri][k], glu_limit);
                        }
                    }
                }
            }
        }
    } else {
        if (sub == 0) {
            #pragma unroll
            for (int ri = 0; ri < R_ITER; ++ri) {
                const int row = row_base + ri * LUTVQ_LDS_GROUPS;
                if (row < out) {
                    #pragma unroll
                    for (int k = 0; k < LUTVQ_GROUP_TILE_K; ++k) {
                        if (k < k_cnt) {
                            dst[s_dst_offs[k] + row] = u_acc[ri][k];
                        }
                    }
                }
            }
        }
    }
}

// ──────────────────── Phase 2B: RDNA3/4 Fused WMMA FP16 Prefill (n_tokens >= 32) ────────────────────

constexpr int kWmmaBM      = 128;
constexpr int kWmmaBK      = 64;
constexpr int kWmmaLds     = kWmmaBK + 8;  // 72 halves = 144 bytes (bank-conflict-free)
constexpr int kWmmaThreads = 256;

// Expert-sorted route ranges -> compact (expert, first route) tiles.
// One block, power-of-2 threads >= n_experts (n_experts <= 1024).
__global__ void lutvq_wmma_build_tiles(
        const int32_t * __restrict__ expert_bounds,
        int n_experts,
        int2 * __restrict__ tiles,
        int * __restrict__ n_tiles,
        int bn) {
    __shared__ int s_scan[1024];
    const int e = (int) threadIdx.x;
    int count = 0, lo = 0;
    if (e < n_experts) {
        lo = expert_bounds[e];
        count = (expert_bounds[e + 1] - lo + bn - 1) / bn;
    }
    s_scan[e] = count;
    __syncthreads();
    for (int off = 1; off < (int) blockDim.x; off <<= 1) {
        const int v = e >= off ? s_scan[e - off] : 0;
        __syncthreads();
        s_scan[e] += v;
        __syncthreads();
    }
    const int first = s_scan[e] - count;
    for (int i = 0; i < count; ++i) {
        tiles[first + i] = make_int2(e, lo + i * bn);
    }
    if (e == (int) blockDim.x - 1) {
        *n_tiles = s_scan[e];
    }
}

// Gather rotated FP16 rows into expert-sorted layout: 8 halves (uint4) per work item,
// 64-bit grid-stride so gridDim.x * blockDim.x stays strictly below 2^32 on HIP/CUDA.
__global__ void lutvq_wmma_gather_f16(
        const half * __restrict__ x_rot_f16,
        const int32_t * __restrict__ ids_src1,
        half * __restrict__ x_sorted,
        int64_t n_routes,
        int k) {
    const int64_t total_vec = (n_routes * (int64_t) k) / 8;
    const int64_t stride    = (int64_t) gridDim.x * (int64_t) blockDim.x;
    for (int64_t vec = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
         vec < total_vec;
         vec += stride) {
        const int64_t i = vec * 8;
        const int64_t r = i / k;
        const int c = (int) (i % k);
        const uint4 v = *reinterpret_cast<const uint4 *>(x_rot_f16 + (int64_t) ids_src1[r] * k + c);
        *reinterpret_cast<uint4 *>(x_sorted + r * k + c) = v;
    }
}

// Clear destination columns for masked or out-of-range routes (grid-stride bounded for HIP).
__global__ void lutvq_wmma_zero_masked(
        const int32_t * __restrict__ ids,
        int si1,
        int n_expert_used,
        int n_experts,
        int64_t n_routes,
        float * __restrict__ dst,
        int64_t s1,
        int m) {
    for (int64_t r = (int64_t) blockIdx.x; r < n_routes; r += (int64_t) gridDim.x) {
        const int64_t t = r / n_expert_used;
        const int j = (int) (r % n_expert_used);
        const int32_t eid = ids[t * (int64_t) si1 + j];
        if (eid >= 0 && eid < n_experts) continue;
        float * col = dst + r * s1;
        for (int i = (int) threadIdx.x; i < m; i += (int) blockDim.x) {
            col[i] = 0.0f;
        }
    }
}

#if LUTVQ_WMMA_DEVICE
using lutvq_v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
#if defined(RDNA4)
using lutvq_wmma_frag_t = __attribute__((__vector_size__(8 * sizeof(_Float16)))) _Float16;

__device__ __forceinline__ lutvq_wmma_frag_t lutvq_wmma_frag(const half * p, int hi) {
    union { lutvq_wmma_frag_t f; uint4 u; } cvt;
    cvt.u = *reinterpret_cast<const uint4 *>(p + 8 * hi);
    return cvt.f;
}
#define LUTVQ_WMMA_MMA __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12
#define LUTVQ_WMMA_C_ROW(e, hi) (8 * (hi) + (e))
#else
using lutvq_wmma_frag_t = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;

__device__ __forceinline__ lutvq_wmma_frag_t lutvq_wmma_frag(const half * p, int /*hi*/) {
    union { lutvq_wmma_frag_t f; uint4 u[2]; } cvt;
    cvt.u[0] = *reinterpret_cast<const uint4 *>(p);
    cvt.u[1] = *reinterpret_cast<const uint4 *>(p + 8);
    return cvt.f;
}
#define LUTVQ_WMMA_MMA __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
#define LUTVQ_WMMA_C_ROW(e, hi) (2 * (e) + (hi))
#endif

// Compile-time MODE WMMA accumulation loop with INT8 LDS LUT (half the LDS bank
// conflicts of FP16 LUT!), parallel 32-bit shift-register unpack, and software-
// pipelined activation prefetch overlapped across the 4 k=16 WMMA steps.
template <int BN, int MODE>
static __device__ __forceinline__ void lutvq_wmma_accum_mode(
        const uint8_t * __restrict__ exp_codes,
        const half * __restrict__ exp_scales,
        const int8_t * __restrict__ lut,
        int m0,
        int n_sg,
        const half * const x_src[BN * 8 / kWmmaThreads],
        const int x_lds[BN * 8 / kWmmaThreads],
        const bool x_live[BN * 8 / kWmmaThreads],
        const bool frag_live[BN / 32],
        int8_t * __restrict__ s_lut,
        half * __restrict__ s_w,
        half * __restrict__ s_x,
        lutvq_v8f acc[2][BN / 32],
        int tid,
        int d_row,
        int d_half64,
        int wm,
        int wn,
        int sub,
        int hl) {
    constexpr int kNF = BN / 32;
    constexpr int kXLoads = BN * 8 / kWmmaThreads;
    constexpr size_t sg_code_bytes = (size_t) LutVqModeTraits<MODE>::SG_BYTES;
    constexpr int lut_sg_bytes     = LutVqModeTraits<MODE>::LUT_BYTES;

    const uint8_t * row_codes = exp_codes + (size_t) (m0 + d_row) * (size_t) n_sg * sg_code_bytes;
    const half * row_scales   = exp_scales + (size_t) (m0 + d_row) * (size_t) n_sg;
    uint4 * dst_w4 = reinterpret_cast<uint4 *>(&s_w[d_row * kWmmaLds + d_half64 * 32]);

    uint4 xv[kXLoads];
    #pragma unroll
    for (int i = 0; i < kXLoads; ++i) {
        xv[i] = x_live[i]
            ? *reinterpret_cast<const uint4 *>(x_src[i])
            : make_uint4(0u, 0u, 0u, 0u);
    }

    for (int sg = 0; sg < n_sg; ++sg) {
        lutvq_load_s_lut_runtime<kWmmaThreads>(
                s_lut, lut + (size_t) sg * (size_t) lut_sg_bytes, lut_sg_bytes, tid);
        const float eff_rs = __half2float(row_scales[sg]) * LUCE_LUTVQ_EXP27_INV;
        __syncthreads();

        #pragma unroll
        for (int sub_k = 0; sub_k < 4; ++sub_k) {
            int32_t w32[8];
            lutvq_decode_sub32_words<MODE>(row_codes, s_lut, sg, sub_k * 2 + d_half64, w32);
            uint32_t packed[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t u = (uint32_t) w32[j];
                const half2 h01 = __floats2half2_rn(
                        (float) (int8_t) (uint8_t) (u) * eff_rs,
                        (float) (int8_t) (uint8_t) (u >> 8) * eff_rs);
                const half2 h23 = __floats2half2_rn(
                        (float) (int8_t) (uint8_t) (u >> 16) * eff_rs,
                        (float) (int8_t) (uint8_t) (u >> 24) * eff_rs);
                __builtin_memcpy(&packed[j * 2 + 0], &h01, 4);
                __builtin_memcpy(&packed[j * 2 + 1], &h23, 4);
            }
            dst_w4[0] = make_uint4(packed[0],  packed[1],  packed[2],  packed[3]);
            dst_w4[1] = make_uint4(packed[4],  packed[5],  packed[6],  packed[7]);
            dst_w4[2] = make_uint4(packed[8],  packed[9],  packed[10], packed[11]);
            dst_w4[3] = make_uint4(packed[12], packed[13], packed[14], packed[15]);

            #pragma unroll
            for (int i = 0; i < kXLoads; ++i) {
                *reinterpret_cast<uint4 *>(&s_x[x_lds[i]]) = xv[i];
            }
            __syncthreads();

            // Prefetch next kBK=64 activation tile while the 4 WMMA steps execute!
            const int next_k_off = sg * 256 + (sub_k + 1) * kWmmaBK;
            if (sub_k < 3 || sg + 1 < n_sg) {
                #pragma unroll
                for (int i = 0; i < kXLoads; ++i) {
                    if (x_live[i]) {
                        xv[i] = *reinterpret_cast<const uint4 *>(x_src[i] + next_k_off);
                    }
                }
            }

            #pragma unroll
            for (int ks = 0; ks < kWmmaBK; ks += 16) {
                lutvq_wmma_frag_t a[2], b[kNF];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    a[i] = lutvq_wmma_frag(&s_w[(wm + i * 16 + sub) * kWmmaLds + ks], hl);
                }
                #pragma unroll
                for (int j = 0; j < kNF; ++j) {
                    if (frag_live[j]) {
                        b[j] = lutvq_wmma_frag(&s_x[(wn + j * 16 + sub) * kWmmaLds + ks], hl);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < kNF; ++j) {
                        if (frag_live[j]) {
                            acc[i][j] = LUTVQ_WMMA_MMA(a[i], b[j], acc[i][j]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <int BN>
static __device__ __forceinline__ void lutvq_wmma_accum_matrix(
        uint8_t mode,
        const uint8_t * __restrict__ exp_codes,
        const half * __restrict__ exp_scales,
        const int8_t * __restrict__ lut,
        int m0,
        int n_sg,
        const half * const x_src[BN * 8 / kWmmaThreads],
        const int x_lds[BN * 8 / kWmmaThreads],
        const bool x_live[BN * 8 / kWmmaThreads],
        const bool frag_live[BN / 32],
        int8_t * __restrict__ s_lut,
        half * __restrict__ s_w,
        half * __restrict__ s_x,
        lutvq_v8f acc[2][BN / 32],
        int tid,
        int d_row,
        int d_half64,
        int wm,
        int wn,
        int sub,
        int hl) {
    switch (mode) {
        case 0: lutvq_wmma_accum_mode<BN, 0>(exp_codes, exp_scales, lut, m0, n_sg, x_src, x_lds, x_live, frag_live, s_lut, s_w, s_x, acc, tid, d_row, d_half64, wm, wn, sub, hl); break;
        case 1: lutvq_wmma_accum_mode<BN, 1>(exp_codes, exp_scales, lut, m0, n_sg, x_src, x_lds, x_live, frag_live, s_lut, s_w, s_x, acc, tid, d_row, d_half64, wm, wn, sub, hl); break;
        case 2: lutvq_wmma_accum_mode<BN, 2>(exp_codes, exp_scales, lut, m0, n_sg, x_src, x_lds, x_live, frag_live, s_lut, s_w, s_x, acc, tid, d_row, d_half64, wm, wn, sub, hl); break;
        case 3: lutvq_wmma_accum_mode<BN, 3>(exp_codes, exp_scales, lut, m0, n_sg, x_src, x_lds, x_live, frag_live, s_lut, s_w, s_x, acc, tid, d_row, d_half64, wm, wn, sub, hl); break;
        case 4: lutvq_wmma_accum_mode<BN, 4>(exp_codes, exp_scales, lut, m0, n_sg, x_src, x_lds, x_live, frag_live, s_lut, s_w, s_x, acc, tid, d_row, d_half64, wm, wn, sub, hl); break;
        case 5: lutvq_wmma_accum_mode<BN, 5>(exp_codes, exp_scales, lut, m0, n_sg, x_src, x_lds, x_live, frag_live, s_lut, s_w, s_x, acc, tid, d_row, d_half64, wm, wn, sub, hl); break;
        case 6: lutvq_wmma_accum_mode<BN, 6>(exp_codes, exp_scales, lut, m0, n_sg, x_src, x_lds, x_live, frag_live, s_lut, s_w, s_x, acc, tid, d_row, d_half64, wm, wn, sub, hl); break;
        case 7: lutvq_wmma_accum_mode<BN, 7>(exp_codes, exp_scales, lut, m0, n_sg, x_src, x_lds, x_live, frag_live, s_lut, s_w, s_x, acc, tid, d_row, d_half64, wm, wn, sub, hl); break;
        default: lutvq_wmma_accum_mode<BN, 8>(exp_codes, exp_scales, lut, m0, n_sg, x_src, x_lds, x_live, frag_live, s_lut, s_w, s_x, acc, tid, d_row, d_half64, wm, wn, sub, hl); break;
    }
}
#endif

// Fused RDNA3/4 WMMA FP16->FP32 MoE GEMM kernel (GLU_MODE=0: plain, GLU_MODE=1: Gate+Up+SwiGLU_DS4).
template <int GLU_MODE, int BN>
__launch_bounds__(kWmmaThreads)
__global__ void lutvq_wmma_moe_kernel(
        const uint8_t * __restrict__ up_scales_base,
        size_t up_scales_stride,
        const uint8_t * __restrict__ up_codes_base,
        const luce_lutvq_expert_desc * __restrict__ up_descs,
        const int8_t * __restrict__ up_lut_d8,
        const int8_t * __restrict__ up_lut_d4,
        const int8_t * __restrict__ up_lut_d2,
        const uint8_t * __restrict__ gate_scales_base,
        size_t gate_scales_stride,
        const uint8_t * __restrict__ gate_codes_base,
        const luce_lutvq_expert_desc * __restrict__ gate_descs,
        const int8_t * __restrict__ gate_lut_d8,
        const int8_t * __restrict__ gate_lut_d4,
        const int8_t * __restrict__ gate_lut_d2,
        const half * __restrict__ x_sorted,
        const int2 * __restrict__ tiles,
        const int * __restrict__ n_tiles,
        const int32_t * __restrict__ expert_bounds,
        const int32_t * __restrict__ ids_dst,
        float * __restrict__ dst,
        int n_sg,
        int k,
        int64_t s1,
        float glu_limit) {
#if LUTVQ_WMMA_DEVICE
    if ((int) blockIdx.y >= *n_tiles) return;
    const int2 tile = tiles[blockIdx.y];
    const int expert = tile.x;
    const int r0 = tile.y;
    const int r_end = min(r0 + BN, expert_bounds[expert + 1]);
    const int m0 = (int) blockIdx.x * kWmmaBM;
    constexpr int kNF = BN / 32;
    constexpr int kXLoads = BN * 8 / kWmmaThreads;

    __shared__ __align__(16) int8_t s_lut[8192];
    __shared__ __align__(16) half   s_w[kWmmaBM * kWmmaLds];
    __shared__ __align__(16) half   s_x[BN * kWmmaLds];

    const int tid      = (int) threadIdx.x;
    const int d_row    = tid >> 1;
    const int d_half64 = tid & 1;

    const half * x_src[kXLoads];
    int x_lds[kXLoads];
    bool x_live[kXLoads];
    #pragma unroll
    for (int i = 0; i < kXLoads; ++i) {
        const int slot = tid + i * kWmmaThreads;
        const int row  = slot >> 3;
        const int col  = (slot & 7) * 8;
        x_live[i] = r0 + row < r_end;
        x_src[i]  = x_live[i] ? (x_sorted + (int64_t) (r0 + row) * k + col) : x_sorted;
        x_lds[i]  = row * kWmmaLds + col;
    }

    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm   = (wave >> 1) * 32;
    const int wn   = (wave & 1) * (BN / 2);
    const int sub  = lane & 15;
    const int hl   = lane >> 4;

    bool frag_live[kNF];
    #pragma unroll
    for (int j = 0; j < kNF; ++j) {
        frag_live[j] = r0 + wn + j * 16 < r_end;
    }

    lutvq_v8f acc_u[2][kNF] = {};
    {
        const luce_lutvq_expert_desc ud = up_descs[expert];
        const uint8_t * u_codes  = up_codes_base + ud.codes_offset;
        const half    * u_scales = reinterpret_cast<const half *>(up_scales_base + (size_t) expert * up_scales_stride);
        const int8_t  * u_lut    = lutvq_select_lut(ud.mode, up_lut_d8, up_lut_d4, up_lut_d2);
        lutvq_wmma_accum_matrix<BN>(
                ud.mode, u_codes, u_scales, u_lut, m0, n_sg,
                x_src, x_lds, x_live, frag_live, s_lut, s_w, s_x,
                acc_u, tid, d_row, d_half64, wm, wn, sub, hl);
    }

    if constexpr (GLU_MODE == 1) {
        lutvq_v8f acc_g[2][kNF] = {};
        {
            const luce_lutvq_expert_desc gd = gate_descs[expert];
            const uint8_t * g_codes  = gate_codes_base + gd.codes_offset;
            const half    * g_scales = reinterpret_cast<const half *>(gate_scales_base + (size_t) expert * gate_scales_stride);
            const int8_t  * g_lut    = lutvq_select_lut(gd.mode, gate_lut_d8, gate_lut_d4, gate_lut_d2);
            lutvq_wmma_accum_matrix<BN>(
                    gd.mode, g_codes, g_scales, g_lut, m0, n_sg,
                    x_src, x_lds, x_live, frag_live, s_lut, s_w, s_x,
                    acc_g, tid, d_row, d_half64, wm, wn, sub, hl);
        }
        #pragma unroll
        for (int j = 0; j < kNF; ++j) {
            const int r = r0 + wn + j * 16 + sub;
            if (r >= r_end) continue;
            float * out_row = dst + (int64_t) ids_dst[r] * s1 + m0;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int c = wm + i * 16 + LUTVQ_WMMA_C_ROW(v, hl);
                    out_row[c] = ggml_cuda_op_swiglu_ds4_single(
                            acc_g[i][j][v], acc_u[i][j][v], glu_limit);
                }
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < kNF; ++j) {
            const int r = r0 + wn + j * 16 + sub;
            if (r >= r_end) continue;
            float * out_row = dst + (int64_t) ids_dst[r] * s1 + m0;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    out_row[wm + i * 16 + LUTVQ_WMMA_C_ROW(v, hl)] = acc_u[i][j][v];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(
            up_scales_base, up_scales_stride, up_codes_base, up_descs,
            up_lut_d8, up_lut_d4, up_lut_d2,
            gate_scales_base, gate_scales_stride, gate_codes_base, gate_descs,
            gate_lut_d8, gate_lut_d4, gate_lut_d2,
            x_sorted, tiles, n_tiles, expert_bounds, ids_dst, dst,
            n_sg, k, s1, glu_limit);
#endif
}

// ──────────────────── Dequantization Kernels (Unrotated & Rotated FP16) ────────────────────

// Zero-FWHT LDS-cached rotated FP16 dequantizer for one expert slice (`W_rot`),
// used by `ggml_cuda_lutvq_mul_mat` together with `lutvq_rot_fp16_kernel`.
// Grid: (n_sg, ceil(out / 32)), Block: 256 threads (32 rows x 8 sub-blocks).
template <int MODE>
__launch_bounds__(256)
__global__ void dequantize_lutvq_rot_to_fp16_mode_kernel(
        const uint8_t * __restrict__ exp_codes,
        const half * __restrict__ exp_scales,
        const int8_t * __restrict__ lut,
        half * __restrict__ y,
        int out,
        int n_sg) {
    constexpr size_t sg_code_bytes = (size_t) LutVqModeTraits<MODE>::SG_BYTES;
    constexpr int lut_sg_bytes     = LutVqModeTraits<MODE>::LUT_BYTES;

    __shared__ __align__(16) int8_t s_lut[8192];

    const int sg    = (int) blockIdx.x;
    const int tid   = (int) threadIdx.x;
    const int r_loc = tid >> 3;
    const int sub   = tid & 7;

    lutvq_load_s_lut_runtime<256>(s_lut, lut + (size_t) sg * (size_t) lut_sg_bytes, lut_sg_bytes, tid);
    __syncthreads();

    for (int64_t row = (int64_t) blockIdx.y * 32 + r_loc; row < (int64_t) out; row += (int64_t) gridDim.y * 32) {
        const uint8_t * row_codes = exp_codes + (size_t) row * (size_t) n_sg * sg_code_bytes;
        const float eff_rs = __half2float(exp_scales[(size_t) row * (size_t) n_sg + sg]) * LUCE_LUTVQ_EXP27_INV;

        int32_t w32[8];
        lutvq_decode_sub32_words<MODE>(row_codes, s_lut, sg, sub, w32);

        half2 * dst2 = reinterpret_cast<half2 *>(y + ((size_t) row * (size_t) n_sg + (size_t) sg) * 256u + sub * 32);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t u = (uint32_t) w32[j];
            dst2[j * 2 + 0] = __floats2half2_rn(
                    (float) (int8_t) (uint8_t) (u) * eff_rs,
                    (float) (int8_t) (uint8_t) (u >> 8) * eff_rs);
            dst2[j * 2 + 1] = __floats2half2_rn(
                    (float) (int8_t) (uint8_t) (u >> 16) * eff_rs,
                    (float) (int8_t) (uint8_t) (u >> 24) * eff_rs);
        }
    }
}

static void launch_dequantize_lutvq_rot_to_fp16(
        const uint8_t * exp_codes,
        const half * exp_scales,
        const int8_t * lut,
        half * y,
        uint8_t mode,
        int out,
        int n_sg,
        cudaStream_t stream) {
    const unsigned int grid_y = (unsigned int) std::min<int64_t>(((int64_t) out + 31) / 32, 65535);
    const dim3 grid((unsigned int) n_sg, grid_y);
    switch (mode) {
        case 0: dequantize_lutvq_rot_to_fp16_mode_kernel<0><<<grid, 256, 0, stream>>>(exp_codes, exp_scales, lut, y, out, n_sg); break;
        case 1: dequantize_lutvq_rot_to_fp16_mode_kernel<1><<<grid, 256, 0, stream>>>(exp_codes, exp_scales, lut, y, out, n_sg); break;
        case 2: dequantize_lutvq_rot_to_fp16_mode_kernel<2><<<grid, 256, 0, stream>>>(exp_codes, exp_scales, lut, y, out, n_sg); break;
        case 3: dequantize_lutvq_rot_to_fp16_mode_kernel<3><<<grid, 256, 0, stream>>>(exp_codes, exp_scales, lut, y, out, n_sg); break;
        case 4: dequantize_lutvq_rot_to_fp16_mode_kernel<4><<<grid, 256, 0, stream>>>(exp_codes, exp_scales, lut, y, out, n_sg); break;
        case 5: dequantize_lutvq_rot_to_fp16_mode_kernel<5><<<grid, 256, 0, stream>>>(exp_codes, exp_scales, lut, y, out, n_sg); break;
        case 6: dequantize_lutvq_rot_to_fp16_mode_kernel<6><<<grid, 256, 0, stream>>>(exp_codes, exp_scales, lut, y, out, n_sg); break;
        case 7: dequantize_lutvq_rot_to_fp16_mode_kernel<7><<<grid, 256, 0, stream>>>(exp_codes, exp_scales, lut, y, out, n_sg); break;
        default: dequantize_lutvq_rot_to_fp16_mode_kernel<8><<<grid, 256, 0, stream>>>(exp_codes, exp_scales, lut, y, out, n_sg); break;
    }
}

// Generic unrotated FP16 dequantizer for one expert slice: W = W_rot @ Q256^T.
// Grid: (n_sg, min(out, 65535)), Block: 256 threads.
__global__ void dequantize_lutvq_to_fp16_kernel(
        const uint8_t * __restrict__ exp_codes,
        const half * __restrict__ exp_scales,
        const int8_t * __restrict__ lut,
        const int8_t * __restrict__ q256_signs,
        half * __restrict__ y,
        uint8_t mode,
        int out,
        int n_sg) {
    const int sg  = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;

    const int D = (mode >= 5) ? 2 : (mode >= 1 ? 4 : 8);
    const int b = (mode >= 5) ? (int) mode : (mode >= 1 ? (int) mode + 4 : 8);
    const uint32_t u_mask = (1u << b) - 1u;
    const uint32_t s_mask = (1u << (10 - b)) - 1u;
    const int sl_chunk = 128 / D;
    const int ch_bytes = (sl_chunk * b) / 8;
    const size_t sg_code_bytes = (size_t) (2 * ch_bytes);
    const int8_t * C_sg = lut + (size_t) sg * (size_t) LUCE_LUTVQ_LUT_SIZE * (size_t) D;

    __shared__ float s_w[256];

    const int half_idx = tid >> 7;        // 0 or 1
    const int w_in_ch  = tid & 127;       // 0..127
    const int sym_t    = w_in_ch / D;     // 0..sl_chunk-1
    const int d_off    = w_in_ch - sym_t * D;
    const float sign   = (float) q256_signs[tid];

    for (int64_t row = (int64_t) blockIdx.y; row < (int64_t) out; row += (int64_t) gridDim.y) {
        const uint8_t * row_codes = exp_codes + (size_t) row * (size_t) n_sg * sg_code_bytes;
        const half * row_scales   = exp_scales + (size_t) row * (size_t) n_sg;
        const uint8_t * ch_ptr    = row_codes + (size_t) (sg * 2 + half_idx) * (size_t) ch_bytes;

        uint32_t u_cur = 0;
        uint32_t u_prev = 0;
        if (b == 8) {
            u_cur = ch_ptr[sym_t];
            u_prev = (sym_t == 0) ? 0u : (uint32_t) ch_ptr[sym_t - 1];
        } else {
            const int grp = sym_t >> 3;
            const int k   = sym_t & 7;
            const uint64_t word = lutvq_load_group_word(ch_ptr + grp * b, b);
            u_cur = (uint32_t) ((word >> (k * b)) & u_mask);
            if (k > 0) {
                u_prev = (uint32_t) ((word >> ((k - 1) * b)) & u_mask);
            } else if (grp > 0) {
                u_prev = (uint32_t) (ch_ptr[(grp - 1) * b + (b - 1)] >> (8 - b));
            }
        }
        const uint32_t edge = ((u_prev & s_mask) << b) | u_cur;
        const float eff_rs = __half2float(row_scales[sg]) * LUCE_LUTVQ_EXP27_INV;
        const float w_rot  = (float) C_sg[(size_t) edge * (size_t) D + d_off] * eff_rs;

        // Unrotate: (W_rot @ Q256^T)[tid] = FWHT_256(W_rot)[tid] * 0.0625f * signs[tid]
        const float w_unrot = fwht256_warp_smem_reg(w_rot, s_w, tid) * 0.0625f * sign;
        y[(row * n_sg + sg) * 256 + tid] = __float2half(w_unrot);
        __syncthreads();
    }
}

// ──────────────────── Host Eligibility Helpers ────────────────────

static bool lutvq_wmma_prefill_enabled(
        int device,
        int in,
        int out,
        int n_experts,
        int n_tokens,
        int n_expert_used,
        int ne11,
        const ggml_tensor * ids,
        const ggml_tensor * dst,
        int * bn_out) {
#if !defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(device, in, out, n_experts, n_tokens, n_expert_used, ne11, ids, dst, bn_out);
    return false;
#else
    static const bool enabled = [] {
        const char * v = std::getenv("LUCE_LUTVQ_WMMA_PREFILL");
        return !(v && std::strcmp(v, "0") == 0);
    }();
    constexpr int kWmmaMinTokens = 32;

    if (!enabled || n_tokens < kWmmaMinTokens) return false;
    if (device < 0 || device >= ggml_cuda_info().device_count) return false;
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) return false;
    if ((in % QK_LUCE_LUTVQ) != 0 || (out % kWmmaBM) != 0) return false;
    if (n_experts <= 0 || n_experts > 1024) return false;
    if (n_tokens >= (1 << 22) || n_expert_used <= 0 || n_expert_used >= (1 << 10) || ne11 <= 0) return false;
    if (ids->nb[0] != sizeof(int32_t)) return false;
    if (dst->nb[2] != dst->nb[1] * (size_t) n_expert_used) return false;

    // Validate all signed 32-bit index expressions used by ggml_cuda_launch_mm_ids_helper
    // (`it * si1 + iex`, `it * ne11 + slot`, `n_tokens * n_expert_used`), allocation sizes,
    // and HIP's `gridDim.x * blockDim.x < 2^32` launch bound (`<= 16,777,215` blocks of 256).
    constexpr int64_t kIntMax = std::numeric_limits<int>::max();
    constexpr int64_t kMax256Blocks = 16777215;
    if ((out / kWmmaBM) > kMax256Blocks) return false;
    const uint64_t si1_u64 = ids->nb[1] / sizeof(int32_t);
    if (si1_u64 > (uint64_t) kIntMax) return false;
    const int64_t si1_64 = (int64_t) si1_u64;
    if (si1_64 > 0 && (int64_t) (n_tokens - 1) > (kIntMax - (int64_t) (n_expert_used - 1)) / si1_64) {
        return false;
    }
    const int64_t n_act_rows = (int64_t) n_tokens * (int64_t) ne11;
    if (n_act_rows > kIntMax) return false;

    const int64_t n_routes = (int64_t) n_tokens * (int64_t) n_expert_used;
    if (n_routes <= 0 || n_routes > kIntMax) return false;
    if (n_routes > std::numeric_limits<int64_t>::max() / (int64_t) in) return false;
    if ((uint64_t) n_act_rows > (std::numeric_limits<size_t>::max() / sizeof(half)) / (uint64_t) in) return false;
    if ((uint64_t) n_routes   > (std::numeric_limits<size_t>::max() / sizeof(half)) / (uint64_t) in) return false;

    const int64_t mean_routes = n_routes / std::max<int64_t>(1, n_experts);
    const int bn = (mean_routes < 48) ? 32 : 64;
    const int64_t max_tiles = (n_routes + bn - 1) / bn + n_experts;
    if (max_tiles > 65535) return false;

    *bn_out = bn;
    return true;
#endif
}

template <int GLU_MODE>
static void lutvq_launch_lds_path_locked(
        cudaStream_t stream,
        const LutVqEntry * pu,
        const LutVqEntry * pg,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        int64_t n_act_rows,
        int8_t * x_q8_buf,
        float * ax_s_buf,
        LutVqRouteTile * tiles_buf,
        int32_t * n_tiles_buf,
        float glu_limit) {
    const int in            = pu->in;
    const int out           = pu->out;
    const int n_sg          = in / QK_LUCE_LUTVQ;
    const int n_expert_used = (int) ids->ne[0];
    const int n_tokens      = (int) src1->ne[2];
    const int ne11          = (int) src1->ne[1];

    const int64_t ids_s0  = (int64_t) (ids->nb[0] / sizeof(int32_t));
    const int64_t ids_s1  = (int64_t) (ids->nb[1] / sizeof(int32_t));
    const int64_t src1_s1 = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t src1_s2 = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t dst_s1  = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t dst_s2  = (int64_t) (dst->nb[2] / sizeof(float));

    const unsigned int rot_grid_y = (unsigned int) std::min<int64_t>(n_act_rows, 65535);
    lutvq_rot_q8_kernel<<<dim3((unsigned int) n_sg, rot_grid_y), dim3(256), 0, stream>>>(
            reinterpret_cast<const float *>(src1->data),
            pu->q256_signs, x_q8_buf, ax_s_buf,
            n_sg, ne11, n_act_rows, src1_s1, src1_s2);
    CUDA_CHECK(cudaGetLastError());

    const uint8_t * g_scales_base = (GLU_MODE == 1 && pg) ? reinterpret_cast<const uint8_t *>(pg->base) : nullptr;
    const size_t    g_scales_str  = (GLU_MODE == 1 && pg) ? pg->scales_expert_stride : 0;
    const uint8_t * g_codes_base  = (GLU_MODE == 1 && pg) ? pg->codes : nullptr;
    const luce_lutvq_expert_desc * g_descs = (GLU_MODE == 1 && pg) ? pg->descs : nullptr;
    const int8_t  * g_lut_d8      = (GLU_MODE == 1 && pg) ? pg->lut_d8 : nullptr;
    const int8_t  * g_lut_d4      = (GLU_MODE == 1 && pg) ? pg->lut_d4 : nullptr;
    const int8_t  * g_lut_d2      = (GLU_MODE == 1 && pg) ? pg->lut_d2 : nullptr;

    const int64_t n_pairs = (int64_t) n_tokens * (int64_t) n_expert_used;
    constexpr int kRIter = 2;
    constexpr int kRPB   = LUTVQ_LDS_GROUPS * kRIter;
    const unsigned int grid_x = (unsigned int) ((out + kRPB - 1) / kRPB);

    if (tiles_buf != nullptr && n_tiles_buf != nullptr) {
        lutvq_group_routes_kernel<<<1, 256, 0, stream>>>(
                reinterpret_cast<const int32_t *>(ids->data),
                tiles_buf, n_tiles_buf,
                n_tokens, n_expert_used, pu->n_experts, ids_s0, ids_s1);
        CUDA_CHECK(cudaGetLastError());

        lutvq_moe_lds_grouped_kernel<GLU_MODE, kRIter>
            <<<dim3(grid_x, (unsigned int) n_pairs, 1), dim3(LUTVQ_LDS_THREADS), 0, stream>>>(
                reinterpret_cast<const uint8_t *>(pu->base), pu->scales_expert_stride,
                pu->codes, pu->descs, pu->lut_d8, pu->lut_d4, pu->lut_d2,
                g_scales_base, g_scales_str,
                g_codes_base, g_descs, g_lut_d8, g_lut_d4, g_lut_d2,
                x_q8_buf, ax_s_buf,
                tiles_buf, n_tiles_buf,
                reinterpret_cast<float *>(dst->data),
                out, n_sg, ne11, dst_s1, dst_s2, glu_limit);
    } else {
        const unsigned int grid_z = (unsigned int) std::min<int>(n_tokens, 65535);
        lutvq_moe_lds_direct_kernel<GLU_MODE, kRIter>
            <<<dim3(grid_x, (unsigned int) n_expert_used, grid_z), dim3(LUTVQ_LDS_THREADS), 0, stream>>>(
                reinterpret_cast<const uint8_t *>(pu->base), pu->scales_expert_stride,
                pu->codes, pu->descs, pu->lut_d8, pu->lut_d4, pu->lut_d2,
                g_scales_base, g_scales_str,
                g_codes_base, g_descs, g_lut_d8, g_lut_d4, g_lut_d2,
                x_q8_buf, ax_s_buf,
                reinterpret_cast<const int32_t *>(ids->data),
                reinterpret_cast<float *>(dst->data),
                out, n_sg, pu->n_experts, n_tokens, ne11,
                ids_s0, ids_s1, dst_s1, dst_s2, glu_limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int GLU_MODE>
static void lutvq_launch_wmma_path_locked(
        cudaStream_t stream,
        const LutVqEntry * pu,
        const LutVqEntry * pg,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        int64_t n_act_rows,
        int bn,
        int64_t max_tiles,
        int32_t * ids_src1,
        int32_t * ids_dst,
        int32_t * expert_bounds,
        int2 * tiles,
        int * n_tiles,
        half * x_rot_f16,
        half * x_sorted,
        float glu_limit) {
    const int in            = pu->in;
    const int out           = pu->out;
    const int n_experts     = pu->n_experts;
    const int n_sg          = in / QK_LUCE_LUTVQ;
    const int n_expert_used = (int) ids->ne[0];
    const int n_tokens      = (int) src1->ne[2];
    const int ne11          = (int) src1->ne[1];
    const int64_t n_routes  = (int64_t) n_tokens * (int64_t) n_expert_used;

    const int si1         = (int) (ids->nb[1] / sizeof(int32_t));
    const int64_t src1_s1 = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t src1_s2 = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t dst_s1  = (int64_t) (dst->nb[1] / sizeof(float));

    // 1. Sort routes by expert via ggml's mm_ids_helper.
    CUDA_CHECK(cudaMemsetAsync(ids_src1, 0, (size_t) n_routes * sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(ids_dst, 0, (size_t) n_routes * sizeof(int32_t), stream));
    ggml_cuda_launch_mm_ids_helper(
            reinterpret_cast<const int32_t *>(ids->data),
            ids_src1, ids_dst, expert_bounds,
            n_experts, n_tokens, n_expert_used, ne11, si1, ne11, stream);

    int tile_threads = 32;
    while (tile_threads < n_experts) tile_threads <<= 1;
    lutvq_wmma_build_tiles<<<1, tile_threads, 0, stream>>>(
            expert_bounds, n_experts, tiles, n_tiles, bn);
    CUDA_CHECK(cudaGetLastError());

    // 2. Rotate activations once into contiguous FP16 (`X_rot = X @ Q256`), then
    //    gather into expert-sorted FP16 layout.
    const unsigned int rot_grid_y = (unsigned int) std::min<int64_t>(n_act_rows, 65535);
    lutvq_rot_fp16_kernel<<<dim3((unsigned int) n_sg, rot_grid_y), dim3(256), 0, stream>>>(
            reinterpret_cast<const float *>(src1->data),
            pu->q256_signs, x_rot_f16,
            n_sg, ne11, n_act_rows, src1_s1, src1_s2);
    CUDA_CHECK(cudaGetLastError());

    constexpr int64_t kMax256Blocks = 16777215;
    const int64_t gather_threads = (n_routes * (int64_t) in) / 8;
    const unsigned int gather_blocks = (unsigned int) std::min<int64_t>((gather_threads + 255) / 256, kMax256Blocks);
    lutvq_wmma_gather_f16<<<gather_blocks, 256, 0, stream>>>(
            x_rot_f16, ids_src1, x_sorted, n_routes, in);
    CUDA_CHECK(cudaGetLastError());

    // 3. Zero masked/out-of-range destination routes, then run fused WMMA GEMM.
    const unsigned int zero_blocks = (unsigned int) std::min<int64_t>(n_routes, kMax256Blocks);
    lutvq_wmma_zero_masked<<<zero_blocks, 256, 0, stream>>>(
            reinterpret_cast<const int32_t *>(ids->data),
            si1, n_expert_used, n_experts, n_routes,
            reinterpret_cast<float *>(dst->data), dst_s1, out);
    CUDA_CHECK(cudaGetLastError());

    const uint8_t * g_scales_base = (GLU_MODE == 1 && pg) ? reinterpret_cast<const uint8_t *>(pg->base) : nullptr;
    const size_t    g_scales_str  = (GLU_MODE == 1 && pg) ? pg->scales_expert_stride : 0;
    const uint8_t * g_codes_base  = (GLU_MODE == 1 && pg) ? pg->codes : nullptr;
    const luce_lutvq_expert_desc * g_descs = (GLU_MODE == 1 && pg) ? pg->descs : nullptr;
    const int8_t  * g_lut_d8      = (GLU_MODE == 1 && pg) ? pg->lut_d8 : nullptr;
    const int8_t  * g_lut_d4      = (GLU_MODE == 1 && pg) ? pg->lut_d4 : nullptr;
    const int8_t  * g_lut_d2      = (GLU_MODE == 1 && pg) ? pg->lut_d2 : nullptr;

    const dim3 grid((unsigned int) (out / kWmmaBM), (unsigned int) max_tiles);
    auto launch_wmma = [&](auto bn_tag) {
        constexpr int BN = decltype(bn_tag)::value;
        lutvq_wmma_moe_kernel<GLU_MODE, BN><<<grid, kWmmaThreads, 0, stream>>>(
                reinterpret_cast<const uint8_t *>(pu->base), pu->scales_expert_stride,
                pu->codes, pu->descs, pu->lut_d8, pu->lut_d4, pu->lut_d2,
                g_scales_base, g_scales_str,
                g_codes_base, g_descs, g_lut_d8, g_lut_d4, g_lut_d2,
                x_sorted, tiles, n_tiles,
                expert_bounds, ids_dst,
                reinterpret_cast<float *>(dst->data),
                n_sg, in, dst_s1, glu_limit);
    };
    if (bn == 32) {
        launch_wmma(std::integral_constant<int, 32>{});
    } else {
        launch_wmma(std::integral_constant<int, 64>{});
        ++g_lutvq_wmma_bn64_launches;
    }
    CUDA_CHECK(cudaGetLastError());
    ++g_lutvq_wmma_launches;
}

}  // namespace

// ──────────────────── Public C-ABI Registration & Unregistration ────────────────────

extern "C" bool ggml_cuda_lutvq_register_device(
        int device,
        const void * base, size_t scales_expert_stride, int n_experts, int out, int in,
        const void * codes_dev, size_t codes_bytes,
        const void * descs_dev, const void * descs_host_for_validation,
        const int8_t * lut_d8_dev, size_t lut_d8_bytes,
        const int8_t * lut_d4_dev, size_t lut_d4_bytes,
        const int8_t * lut_d2_dev, size_t lut_d2_bytes,
        const int8_t * q256_signs_dev, const int8_t * q256_signs_host, size_t q256_signs_bytes) {
    if (!descs_dev || !descs_host_for_validation) {
        GGML_LOG_ERROR("lutvq: register_device requires both device and host descriptor pointers\n");
        return false;
    }
    const auto * descs_h = reinterpret_cast<const luce_lutvq_expert_desc *>(descs_host_for_validation);
    size_t scales_expert_bytes = 0;
    if (!lutvq_validate_registration(
            device, base, scales_expert_stride, n_experts, out, in,
            codes_dev, codes_bytes, descs_dev, descs_h,
            lut_d8_dev, lut_d8_bytes, lut_d4_dev, lut_d4_bytes, lut_d2_dev, lut_d2_bytes,
            q256_signs_dev, q256_signs_host, q256_signs_bytes,
            /*check_device_ptr_align=*/true, &scales_expert_bytes)) {
        return false;
    }
    LutVqEntry fresh{};
    fresh.base                 = base;
    fresh.scales_expert_stride = scales_expert_stride;
    fresh.scales_expert_bytes  = scales_expert_bytes;
    fresh.n_experts            = n_experts;
    fresh.out                  = out;
    fresh.in                   = in;
    fresh.codes                = reinterpret_cast<const uint8_t *>(codes_dev);
    fresh.codes_bytes          = codes_bytes;
    fresh.descs                = reinterpret_cast<const luce_lutvq_expert_desc *>(descs_dev);
    fresh.lut_d8               = lut_d8_dev;
    fresh.lut_d4               = lut_d4_dev;
    fresh.lut_d2               = lut_d2_dev;
    fresh.q256_signs           = q256_signs_dev;
    fresh.device               = device;
    fresh.owns_device_buffers  = false;
    fresh.host_descs.assign(descs_h, descs_h + (size_t) n_experts);
    std::memcpy(fresh.host_q256_signs, q256_signs_host, 256u);

    LutVqCaptureQuiesceGuard quiesce;
    std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
    lutvq_install_entry_locked(fresh);
    return true;
}

extern "C" bool ggml_cuda_lutvq_register_host(
        int device,
        const void * base, size_t scales_expert_stride, int n_experts, int out, int in,
        const void * codes_host, size_t codes_bytes,
        const void * descs_host,
        const int8_t * lut_d8_host, size_t lut_d8_bytes,
        const int8_t * lut_d4_host, size_t lut_d4_bytes,
        const int8_t * lut_d2_host, size_t lut_d2_bytes,
        const int8_t * q256_signs_host, size_t q256_signs_bytes) {
    size_t scales_expert_bytes = 0;
    const auto * descs_h = reinterpret_cast<const luce_lutvq_expert_desc *>(descs_host);
    if (!lutvq_validate_registration(
            device, base, scales_expert_stride, n_experts, out, in,
            codes_host, codes_bytes, nullptr, descs_h,
            lut_d8_host, lut_d8_bytes, lut_d4_host, lut_d4_bytes, lut_d2_host, lut_d2_bytes,
            q256_signs_host, q256_signs_host, q256_signs_bytes,
            /*check_device_ptr_align=*/false, &scales_expert_bytes)) {
        return false;
    }

    // Quiesce active CUDA/HIP graph captures BEFORE legacy-stream host uploads,
    // device synchronization, and slab retirement (outer to g_lutvq_mtx).
    LutVqCaptureQuiesceGuard quiesce;
    LutVqDeviceGuard guard(device);
    if (!guard.valid) {
        GGML_LOG_ERROR("lutvq: failed to select device %d for host upload\n", device);
        return false;
    }

    const size_t descs_bytes = (size_t) n_experts * sizeof(luce_lutvq_expert_desc);

    void * d_codes = nullptr;
    void * d_descs = nullptr;
    void * d_lut8  = nullptr;
    void * d_lut4  = nullptr;
    void * d_lut2  = nullptr;
    void * d_signs = nullptr;

    auto cleanup = [&]() {
        if (d_codes) (void) ggml_cuda_free_weight(d_codes, device);
        if (d_descs) (void) ggml_cuda_free_weight(d_descs, device);
        if (d_lut8)  (void) ggml_cuda_free_weight(d_lut8,  device);
        if (d_lut4)  (void) ggml_cuda_free_weight(d_lut4,  device);
        if (d_lut2)  (void) ggml_cuda_free_weight(d_lut2,  device);
        if (d_signs) (void) ggml_cuda_free_weight(d_signs, device);
    };

    cudaError_t err = ggml_cuda_alloc_and_copy_weight(&d_codes, codes_host, codes_bytes, device);
    if (err == cudaSuccess) err = ggml_cuda_alloc_and_copy_weight(&d_descs, descs_host, descs_bytes, device);
    if (err == cudaSuccess && lut_d8_host) err = ggml_cuda_alloc_and_copy_weight(&d_lut8, lut_d8_host, lut_d8_bytes, device);
    if (err == cudaSuccess && lut_d4_host) err = ggml_cuda_alloc_and_copy_weight(&d_lut4, lut_d4_host, lut_d4_bytes, device);
    if (err == cudaSuccess && lut_d2_host) err = ggml_cuda_alloc_and_copy_weight(&d_lut2, lut_d2_host, lut_d2_bytes, device);
    if (err == cudaSuccess) err = ggml_cuda_alloc_and_copy_weight(&d_signs, q256_signs_host, q256_signs_bytes, device);

    if (err != cudaSuccess) {
        GGML_LOG_ERROR("lutvq: device %d upload failed: %s\n", device, cudaGetErrorString(err));
        cleanup();
        return false;
    }

    LutVqEntry fresh{};
    fresh.base                 = base;
    fresh.scales_expert_stride = scales_expert_stride;
    fresh.scales_expert_bytes  = scales_expert_bytes;
    fresh.n_experts            = n_experts;
    fresh.out                  = out;
    fresh.in                   = in;
    fresh.codes                = reinterpret_cast<const uint8_t *>(d_codes);
    fresh.codes_bytes          = codes_bytes;
    fresh.descs                = reinterpret_cast<const luce_lutvq_expert_desc *>(d_descs);
    fresh.lut_d8               = reinterpret_cast<const int8_t *>(d_lut8);
    fresh.lut_d4               = reinterpret_cast<const int8_t *>(d_lut4);
    fresh.lut_d2               = reinterpret_cast<const int8_t *>(d_lut2);
    fresh.q256_signs           = reinterpret_cast<const int8_t *>(d_signs);
    fresh.device               = device;
    fresh.owns_device_buffers  = true;
    fresh.host_descs.assign(descs_h, descs_h + (size_t) n_experts);
    std::memcpy(fresh.host_q256_signs, q256_signs_host, 256u);

    std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
    lutvq_install_entry_locked(fresh);
    return true;
}

extern "C" void ggml_cuda_lutvq_unregister(const void * base) {
    LutVqCaptureQuiesceGuard quiesce;
    std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
    for (auto it = g_lutvq_registry.begin(); it != g_lutvq_registry.end(); ++it) {
        if (it->base == base) {
            g_lutvq_registry_gen.fetch_add(1, std::memory_order_acq_rel);
            lutvq_free_entry_device(*it);
            g_lutvq_registry.erase(it);
            return;
        }
    }
}

extern "C" size_t ggml_backend_cuda_get_lutvq_mmid_launch_count(void) {
    return g_lutvq_mmid_launches;
}

extern "C" size_t ggml_backend_cuda_get_lutvq_glu_launch_count(void) {
    return g_lutvq_glu_launches;
}

extern "C" size_t ggml_backend_cuda_get_lutvq_wmma_launch_count(void) {
    return g_lutvq_wmma_launches;
}

extern "C" size_t ggml_backend_cuda_get_lutvq_wmma_bn64_launch_count(void) {
    return g_lutvq_wmma_bn64_launches;
}

extern "C" size_t ggml_backend_cuda_get_lutvq_mm_launch_count(void) {
    return g_lutvq_mm_launches;
}

// ──────────────────── Internal GGML-CUDA Dispatch Entry Points ────────────────────

uint64_t ggml_cuda_lutvq_registry_generation() {
    return g_lutvq_registry_gen.load(std::memory_order_acquire);
}

void ggml_cuda_lutvq_registry_lock() {
    g_lutvq_mtx.lock();
}

void ggml_cuda_lutvq_registry_unlock() {
    g_lutvq_mtx.unlock();
}

bool ggml_cuda_lutvq_registered(const void * vx) {
    std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
    return lutvq_find_base_locked(vx) != nullptr;
}

bool ggml_cuda_lutvq_registered_slice(const void * vx) {
    std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
    return lutvq_find_slice_locked(vx, nullptr) != nullptr;
}

void dequantize_lutvq_to_fp16_cuda(const void * vx, half * y, int64_t k, cudaStream_t stream) {
    std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
    int expert_idx = -1;
    const LutVqEntry * e = lutvq_find_slice_locked(vx, &expert_idx);
    if (!e) {
        GGML_ABORT("lutvq: tensor slice %p not registered", vx);
    }
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev != e->device) {
        GGML_ABORT("lutvq: tensor slice %p owned by device %d but active device is %d",
                   vx, e->device, cur_dev);
    }
    if (k != (int64_t) e->out * (int64_t) e->in) {
        GGML_ABORT("lutvq: dequantize expects full expert slice (%lld != %lld)",
                   (long long) k, (long long) e->out * (long long) e->in);
    }
    const luce_lutvq_expert_desc & h_desc = e->host_descs[(size_t) expert_idx];
    const int out  = e->out;
    const int n_sg = e->in / QK_LUCE_LUTVQ;
    const int8_t * lut = lutvq_select_lut(h_desc.mode, e->lut_d8, e->lut_d4, e->lut_d2);
    const uint8_t * exp_codes = e->codes + h_desc.codes_offset;
    const half * exp_scales = reinterpret_cast<const half *>(
            reinterpret_cast<const uint8_t *>(e->base) + (size_t) expert_idx * e->scales_expert_stride);

    const unsigned int grid_y = (unsigned int) std::min<int>(out, 65535);
    dequantize_lutvq_to_fp16_kernel<<<dim3((unsigned int) n_sg, grid_y), dim3(256), 0, stream>>>(
            exp_codes, exp_scales, lut, e->q256_signs, y, h_desc.mode, out, n_sg);
    CUDA_CHECK(cudaGetLastError());
}

static bool lutvq_checked_act_sizes(
        int n_tokens, int ne11, int in, int n_sg,
        int64_t * n_act_rows_out, size_t * xq8_bytes_out, size_t * axs_elems_out) {
    if (n_tokens <= 0 || ne11 <= 0 || in <= 0 || n_sg <= 0 || n_sg > 65535) {
        return false;
    }
    if ((int64_t) n_tokens > std::numeric_limits<int64_t>::max() / (int64_t) ne11) {
        return false;
    }
    const int64_t n_act_rows = (int64_t) n_tokens * (int64_t) ne11;
    if ((uint64_t) n_act_rows > std::numeric_limits<size_t>::max() / (size_t) in) {
        return false;
    }
    if ((uint64_t) n_act_rows > std::numeric_limits<size_t>::max() / (size_t) n_sg) {
        return false;
    }
    *n_act_rows_out = n_act_rows;
    *xq8_bytes_out  = (size_t) n_act_rows * (size_t) in;
    *axs_elems_out  = (size_t) n_act_rows * (size_t) n_sg;
    return true;
}

static bool lutvq_src0_row_layout_ok(const ggml_tensor * src0) {
    if (!src0 || src0->type != GGML_TYPE_LUCE_LUTVQ) return false;
    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 || src0->ne[3] != 1) return false;
    if (src0->ne[0] > std::numeric_limits<int>::max() ||
        src0->ne[1] > std::numeric_limits<int>::max() ||
        src0->ne[2] > std::numeric_limits<int>::max()) {
        return false;
    }
    if ((src0->ne[0] % QK_LUCE_LUTVQ) != 0) return false;
    if ((src0->ne[0] / QK_LUCE_LUTVQ) > 65535) return false;
    if (src0->nb[0] != ggml_type_size(GGML_TYPE_LUCE_LUTVQ)) return false;
    if (src0->nb[1] != ggml_row_size(GGML_TYPE_LUCE_LUTVQ, src0->ne[0])) return false;
    return true;
}

static bool lutvq_mul_mat_id_operands_ok(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        const ggml_tensor * dst,
        int64_t * n_act_rows_out,
        size_t * xq8_bytes_out,
        size_t * axs_elems_out) {
    if (!src0 || !src1 || !ids || !dst) return false;
    if (!lutvq_src0_row_layout_ok(src0)) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (dst->op == GGML_OP_MUL_MAT_ID && dst->op_params[0] != GGML_PREC_DEFAULT) {
        return false;
    }
    if (src1->ne[3] != 1 || dst->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (src1->ne[0] != src0->ne[0] || dst->ne[0] != src0->ne[1] ||
        dst->ne[1] != ids->ne[0] || dst->ne[2] != src1->ne[2] ||
        ids->ne[1] != src1->ne[2]) {
        return false;
    }
    if (ids->ne[0] <= 0 || ids->ne[0] > 65535 ||
        src1->ne[1] <= 0 || src1->ne[1] > std::numeric_limits<int>::max() ||
        src1->ne[2] <= 0 || src1->ne[2] > std::numeric_limits<int>::max()) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) ||
        (src1->nb[1] % sizeof(float)) != 0 ||
        (src1->nb[2] % sizeof(float)) != 0 ||
        dst->nb[0] != sizeof(float) ||
        (dst->nb[1] % sizeof(float)) != 0 ||
        (dst->nb[2] % sizeof(float)) != 0 ||
        (ids->nb[0] % sizeof(int32_t)) != 0 ||
        (ids->nb[1] % sizeof(int32_t)) != 0) {
        return false;
    }
    const int in       = (int) src0->ne[0];
    const int n_sg     = in / QK_LUCE_LUTVQ;
    const int n_tokens = (int) src1->ne[2];
    const int ne11     = (int) src1->ne[1];
    return lutvq_checked_act_sizes(
            n_tokens, ne11, in, n_sg, n_act_rows_out, xq8_bytes_out, axs_elems_out);
}

static bool lutvq_entry_matches_base(
        const LutVqEntry * ent,
        int device,
        const ggml_tensor * src0) {
    return ent != nullptr &&
           ent->device == device &&
           ent->in == src0->ne[0] &&
           ent->out == src0->ne[1] &&
           ent->n_experts == src0->ne[2] &&
           ent->scales_expert_stride == src0->nb[2];
}

bool ggml_cuda_lutvq_supports_op(int device, const ggml_tensor * op) {
    if (!op || !op->src[0] || !op->src[1]) return false;
    if (device < 0 || device >= ggml_cuda_info().device_count) return false;
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    if (src0->type != GGML_TYPE_LUCE_LUTVQ) return false;

    if (op->op == GGML_OP_MUL_MAT_ID) {
        int64_t n_act_rows = 0;
        size_t xq8_bytes = 0, axs_elems = 0;
        if (!lutvq_mul_mat_id_operands_ok(
                src0, src1, op->src[2], op, &n_act_rows, &xq8_bytes, &axs_elems)) {
            return false;
        }
        if (src0->data != nullptr) {
            std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
            const LutVqEntry * ent = lutvq_find_base_locked(src0->data);
            if (!lutvq_entry_matches_base(ent, device, src0)) {
                return false;
            }
        }
        return true;
    }

    if (op->op == GGML_OP_MUL_MAT) {
        if (src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
        if (op->op_params[0] != GGML_PREC_DEFAULT) return false;
        if (!lutvq_src0_row_layout_ok(src0) || !ggml_is_contiguous(src0)) return false;
        if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
        if (src1->ne[0] != src0->ne[0] || op->ne[0] != src0->ne[1]) return false;
        if (!fast_fp16_hardware_available(ggml_cuda_info().devices[device].cc)) return false;
        if (src0->data != nullptr) {
            std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
            int expert_idx = -1;
            const LutVqEntry * ent = lutvq_find_slice_locked(src0->data, &expert_idx);
            if (!ent || ent->device != device ||
                ent->in != src0->ne[0] || ent->out != src0->ne[1]) {
                return false;
            }
        }
        return true;
    }

    return false;
}

bool ggml_cuda_lutvq_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!src0 || !src1 || !dst) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (dst->op_params[0] != GGML_PREC_DEFAULT) return false;
    if (!lutvq_src0_row_layout_ok(src0) || !ggml_is_contiguous(src0)) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) return false;
    if (src1->ne[0] != src0->ne[0] || dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1]) return false;
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
        dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!fast_fp16_hardware_available(cc)) return false;

    if (src1->ne[1] <= 0 || src1->ne[1] > std::numeric_limits<int>::max()) return false;

    const int in     = (int) src0->ne[0];
    const int out    = (int) src0->ne[1];
    const int n_cols = (int) src1->ne[1];
    const int n_sg   = in / QK_LUCE_LUTVQ;

    const uint64_t src1_s1_u64 = src1->nb[1] / sizeof(float);
    const uint64_t dst_s1_u64  = dst->nb[1] / sizeof(float);
    if (src1_s1_u64 > (uint64_t) std::numeric_limits<int64_t>::max()) return false;
    if (dst_s1_u64 < (uint64_t) out || dst_s1_u64 > (uint64_t) std::numeric_limits<int>::max()) {
        return false;
    }
    if ((uint64_t) n_cols > (std::numeric_limits<size_t>::max() / sizeof(half)) / (uint64_t) in ||
        (uint64_t) out    > (std::numeric_limits<size_t>::max() / sizeof(half)) / (uint64_t) in) {
        return false;
    }

    const int64_t src1_s1 = (int64_t) src1_s1_u64;
    const int64_t dst_s1  = (int64_t) dst_s1_u64;
    cudaStream_t stream   = ctx.stream();

    ggml_cuda_pool_alloc<half> x_rot_f16(ctx.pool(), (size_t) n_cols * (size_t) in);
    ggml_cuda_pool_alloc<half> w_rot_f16(ctx.pool(), (size_t) out * (size_t) in);

    {
        std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
        int expert_idx = -1;
        const LutVqEntry * e = lutvq_find_slice_locked(src0->data, &expert_idx);
        if (!e || e->device != ctx.device || e->in != in || e->out != out) {
            return false;
        }
        const luce_lutvq_expert_desc & h_desc = e->host_descs[(size_t) expert_idx];
        const int8_t * lut = lutvq_select_lut(h_desc.mode, e->lut_d8, e->lut_d4, e->lut_d2);
        const uint8_t * exp_codes = e->codes + h_desc.codes_offset;
        const half * exp_scales = reinterpret_cast<const half *>(
                reinterpret_cast<const uint8_t *>(e->base) + (size_t) expert_idx * e->scales_expert_stride);

        const unsigned int rot_grid_y = (unsigned int) std::min<int>(n_cols, 65535);
        lutvq_rot_fp16_kernel<<<dim3((unsigned int) n_sg, rot_grid_y), dim3(256), 0, stream>>>(
                reinterpret_cast<const float *>(src1->data),
                e->q256_signs, x_rot_f16.get(),
                n_sg, /*ne11=*/1, (int64_t) n_cols, /*src1_s1=*/0, src1_s1);
        CUDA_CHECK(cudaGetLastError());

        launch_dequantize_lutvq_rot_to_fp16(
                exp_codes, exp_scales, lut, w_rot_f16.get(),
                h_desc.mode, out, n_sg, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(ctx.device), stream));
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
            ctx.cublas_handle(ctx.device), CUBLAS_OP_T, CUBLAS_OP_N,
            out, n_cols, in,
            &alpha, w_rot_f16.get(), CUDA_R_16F, in,
                    x_rot_f16.get(), CUDA_R_16F, in,
            &beta,  reinterpret_cast<float *>(dst->data), CUDA_R_32F, (int) dst_s1,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    ++g_lutvq_mm_launches;
    return true;
}

bool ggml_cuda_lutvq_mul_mat_id(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst) {
    int64_t n_act_rows = 0;
    size_t xq8_bytes = 0, axs_elems = 0;
    if (!lutvq_mul_mat_id_operands_ok(
            src0, src1, ids, dst, &n_act_rows, &xq8_bytes, &axs_elems)) {
        return false;
    }

    const int in            = (int) src0->ne[0];
    const int out           = (int) src0->ne[1];
    const int n_experts     = (int) src0->ne[2];
    const int n_tokens      = (int) src1->ne[2];
    const int n_expert_used = (int) ids->ne[0];
    const int ne11          = (int) src1->ne[1];
    cudaStream_t stream     = ctx.stream();

    // Allocate all pool temporaries OUTSIDE g_lutvq_mtx so VMM extension or legacy
    // pool reclamation can safely quiesce captures without inverting lock ordering.
    int bn = 0;
    if (lutvq_wmma_prefill_enabled(
            ctx.device, in, out, n_experts, n_tokens, n_expert_used, ne11, ids, dst, &bn)) {
        const int64_t n_routes  = (int64_t) n_tokens * (int64_t) n_expert_used;
        const int64_t max_tiles = (n_routes + bn - 1) / bn + n_experts;
        ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), (size_t) n_routes);
        ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), (size_t) n_routes);
        ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), (size_t) (n_experts + 1));
        ggml_cuda_pool_alloc<int2>    tiles(ctx.pool(), (size_t) max_tiles);
        ggml_cuda_pool_alloc<int>     n_tiles(ctx.pool(), 1);
        ggml_cuda_pool_alloc<half>    x_rot_f16(ctx.pool(), (size_t) n_act_rows * (size_t) in);
        ggml_cuda_pool_alloc<half>    x_sorted(ctx.pool(), (size_t) n_routes * (size_t) in);

        std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
        const LutVqEntry * ent = lutvq_find_base_locked(src0->data);
        if (!lutvq_entry_matches_base(ent, ctx.device, src0)) {
            return false;
        }
        lutvq_launch_wmma_path_locked<0>(
                stream, ent, nullptr, src1, ids, dst, n_act_rows, bn, max_tiles,
                ids_src1.get(), ids_dst.get(), expert_bounds.get(),
                tiles.get(), n_tiles.get(), x_rot_f16.get(), x_sorted.get(), 0.0f);
        ++g_lutvq_mmid_launches;
        return true;
    }

    const int64_t n_pairs = (int64_t) n_tokens * (int64_t) n_expert_used;
    const bool use_grouped = (n_tokens > 1 && n_pairs <= LUTVQ_GROUP_MAX_PAIRS);
    ggml_cuda_pool_alloc<int8_t> x_q8_buf(ctx.pool(), xq8_bytes);
    ggml_cuda_pool_alloc<float>  ax_s_buf(ctx.pool(), axs_elems);
    ggml_cuda_pool_alloc<LutVqRouteTile> tiles_buf(ctx.pool());
    ggml_cuda_pool_alloc<int32_t>        n_tiles_buf(ctx.pool());
    if (use_grouped) {
        tiles_buf.alloc((size_t) n_pairs);
        n_tiles_buf.alloc(1);
    }

    std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
    const LutVqEntry * ent = lutvq_find_base_locked(src0->data);
    if (!lutvq_entry_matches_base(ent, ctx.device, src0)) {
        return false;
    }
    lutvq_launch_lds_path_locked<0>(
            stream, ent, nullptr, src1, ids, dst, n_act_rows,
            x_q8_buf.get(), ax_s_buf.get(),
            use_grouped ? tiles_buf.get() : nullptr,
            use_grouped ? n_tiles_buf.get() : nullptr,
            0.0f);
    ++g_lutvq_mmid_launches;
    return true;
}

bool ggml_cuda_lutvq_mul_mat_id_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate,
        const ggml_tensor * up,
        ggml_tensor * glu) {
    if (!gate || !up || !glu) return false;
    if (gate->op_params[0] != GGML_PREC_DEFAULT || up->op_params[0] != GGML_PREC_DEFAULT) {
        return false;
    }
    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * w_gate = gate->src[0];
    const ggml_tensor * src1   = up->src[1];
    const ggml_tensor * ids    = up->src[2];
    if (gate->src[1] != src1 || gate->src[2] != ids) {
        return false;
    }

    int64_t n_act_rows = 0;
    size_t xq8_bytes = 0, axs_elems = 0;
    if (!lutvq_mul_mat_id_operands_ok(
            w_up, src1, ids, glu, &n_act_rows, &xq8_bytes, &axs_elems) ||
        !lutvq_mul_mat_id_operands_ok(
            w_gate, src1, ids, glu, &n_act_rows, &xq8_bytes, &axs_elems)) {
        return false;
    }
    if (w_up->ne[0] != w_gate->ne[0] || w_up->ne[1] != w_gate->ne[1] ||
        w_up->ne[2] != w_gate->ne[2]) {
        return false;
    }

    const float glu_limit   = ggml_get_op_params_f32(glu, 2);
    const int in            = (int) w_up->ne[0];
    const int out           = (int) w_up->ne[1];
    const int n_experts     = (int) w_up->ne[2];
    const int n_tokens      = (int) src1->ne[2];
    const int n_expert_used = (int) ids->ne[0];
    const int ne11          = (int) src1->ne[1];
    cudaStream_t stream     = ctx.stream();

    // Quick lock-protected pre-check for matching signs before allocating large WMMA scratch.
    {
        std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
        const LutVqEntry * pu = lutvq_find_base_locked(w_up->data);
        const LutVqEntry * pg = lutvq_find_base_locked(w_gate->data);
        if (!lutvq_entry_matches_base(pu, ctx.device, w_up) ||
            !lutvq_entry_matches_base(pg, ctx.device, w_gate) ||
            std::memcmp(pu->host_q256_signs, pg->host_q256_signs, 256u) != 0) {
            return false;
        }
    }

    int bn = 0;
    if (lutvq_wmma_prefill_enabled(
            ctx.device, in, out, n_experts, n_tokens, n_expert_used, ne11, ids, glu, &bn)) {
        const int64_t n_routes  = (int64_t) n_tokens * (int64_t) n_expert_used;
        const int64_t max_tiles = (n_routes + bn - 1) / bn + n_experts;
        ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), (size_t) n_routes);
        ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), (size_t) n_routes);
        ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), (size_t) (n_experts + 1));
        ggml_cuda_pool_alloc<int2>    tiles(ctx.pool(), (size_t) max_tiles);
        ggml_cuda_pool_alloc<int>     n_tiles(ctx.pool(), 1);
        ggml_cuda_pool_alloc<half>    x_rot_f16(ctx.pool(), (size_t) n_act_rows * (size_t) in);
        ggml_cuda_pool_alloc<half>    x_sorted(ctx.pool(), (size_t) n_routes * (size_t) in);

        std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
        const LutVqEntry * pu = lutvq_find_base_locked(w_up->data);
        const LutVqEntry * pg = lutvq_find_base_locked(w_gate->data);
        if (!lutvq_entry_matches_base(pu, ctx.device, w_up) ||
            !lutvq_entry_matches_base(pg, ctx.device, w_gate) ||
            std::memcmp(pu->host_q256_signs, pg->host_q256_signs, 256u) != 0) {
            return false;
        }
        lutvq_launch_wmma_path_locked<1>(
                stream, pu, pg, src1, ids, glu, n_act_rows, bn, max_tiles,
                ids_src1.get(), ids_dst.get(), expert_bounds.get(),
                tiles.get(), n_tiles.get(), x_rot_f16.get(), x_sorted.get(), glu_limit);
        ++g_lutvq_glu_launches;
        return true;
    }

    const int64_t n_pairs = (int64_t) n_tokens * (int64_t) n_expert_used;
    const bool use_grouped = (n_tokens > 1 && n_pairs <= LUTVQ_GROUP_MAX_PAIRS);
    ggml_cuda_pool_alloc<int8_t> x_q8_buf(ctx.pool(), xq8_bytes);
    ggml_cuda_pool_alloc<float>  ax_s_buf(ctx.pool(), axs_elems);
    ggml_cuda_pool_alloc<LutVqRouteTile> tiles_buf(ctx.pool());
    ggml_cuda_pool_alloc<int32_t>        n_tiles_buf(ctx.pool());
    if (use_grouped) {
        tiles_buf.alloc((size_t) n_pairs);
        n_tiles_buf.alloc(1);
    }

    std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
    const LutVqEntry * pu = lutvq_find_base_locked(w_up->data);
    const LutVqEntry * pg = lutvq_find_base_locked(w_gate->data);
    if (!lutvq_entry_matches_base(pu, ctx.device, w_up) ||
        !lutvq_entry_matches_base(pg, ctx.device, w_gate) ||
        std::memcmp(pu->host_q256_signs, pg->host_q256_signs, 256u) != 0) {
        return false;
    }
    lutvq_launch_lds_path_locked<1>(
            stream, pu, pg, src1, ids, glu, n_act_rows,
            x_q8_buf.get(), ax_s_buf.get(),
            use_grouped ? tiles_buf.get() : nullptr,
            use_grouped ? n_tiles_buf.get() : nullptr,
            glu_limit);
    ++g_lutvq_glu_launches;
    return true;
}

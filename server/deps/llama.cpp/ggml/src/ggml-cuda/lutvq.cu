// Runtime decode, verify, and WMMA prefill MoE kernels for GGML_TYPE_LUCE_LUTVQ (108).
//
// Supports both NVIDIA CUDA and AMD ROCm/HIP (RDNA3 gfx1151, RDNA4 gfx1201,
// CDNA) using ggml's logical WARP_SIZE=32, ggml_cuda_dp4a, and warp shuffles.
//
// Dispatch paths:
//   - Decode / spec-decode verify (n_tokens < 32 or fallback):
//     Exact ROT Q8 + TW=8 integer dot products with 16-row/block (blockDim=128)
//     zero-barrier L0-cached direct/grouped matmul kernels (activation rotation
//     and route grouping still synchronize inside their own pre-pass kernels),
//     uniform-SGPR L0 V$ LUT reads, 1-cycle RDNA3/4 DPP/swizzle lane exchange,
//     parallel 32-bit shift-register unpacking (zero 64-bit shifts, zero serial
//     edge dependency, zero scratch spills), and on-device route deduplication
//     across verify tokens (100% stream-sync-free, 100% CUDA/HIP-graph-capturable,
//     100% bit-invariant between T=1 and T=5, matching `ggml-luce-lutvq.h` to 0 ULP).
//   - Prefill (n_tokens >= 32 on RDNA3/4):
//     Exploits Q256 orthogonality X @ (W_rot @ Q256^T)^T = (X @ Q256) @ W_rot^T
//     to eliminate 100% of weight FWHTs, rotating and quantizing activations once
//     to ROT Q8, unpacking Direct 1024xD INT8 LUT weights directly into LDS
//     (`BN in {16, 32, 64}`), and accumulating on RDNA3/4 INT8 WMMA tensor cores
//     with per-supergroup TW=8 rescaling and fused Gate+Up+SwiGLU_DS4 kept in
//     registers (0 ULP parity with decode/verify and `ggml-luce-lutvq.h`).
//   - Direct 2D expert-slice `GGML_OP_MUL_MAT`:
//     Uses the same orthogonality identity with rotated FP16 activations +
//     zero-FWHT L0-cached rotated weight dequantization + cuBLAS/hipBLAS FP16->FP32 GEMM.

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
thread_local size_t g_lutvq_wmma_bn16_launches = 0;
thread_local size_t g_lutvq_wmma_bn32_launches = 0;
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

// TW=8 supergroup term rounding (matches `luce::lutvq::fp16_round_term_f32`):
// exact IEEE-754 binary16 RNE for representable magnitudes (|v| <= 65504.0f),
// while retaining exact FP32 for finite overflows so cancelling supergroups
// never turn finite inputs into (+Inf)+(-Inf)=NaN.
static __device__ __forceinline__ float lutvq_round_term_tw8(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(v));
#endif
    if (isfinite(v) && fabsf(v) > 65504.0f) {
        return v;
    }
    return __half2float(__float2half(v));
}

static __device__ __forceinline__ float lutvq_fmax_nan(float a, float b) {
    return isnan(a) ? a : (isnan(b) ? b : (a > b ? a : b));
}

// Strict-aliasing-safe typed load/store helpers for aligned byte storage.
template <typename T>
static __device__ __forceinline__ T lutvq_load_aligned(const void * __restrict__ p) {
    T v;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&v, __builtin_assume_aligned(p, alignof(T)), sizeof(T));
#else
    memcpy(&v, p, sizeof(T));
#endif
    return v;
}

template <typename T>
static __device__ __forceinline__ void lutvq_store_aligned(void * __restrict__ p, const T & v) {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(__builtin_assume_aligned(p, alignof(T)), &v, sizeof(T));
#else
    memcpy(p, &v, sizeof(T));
#endif
}

// Zero-OOB little-endian unaligned loaders (on HIP, __builtin_memcpy compiles
// directly to hardware unaligned global_load_b16/b32/b64/b128 with zero UB).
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

static __device__ __forceinline__ uint64_t lutvq_load_u64_unaligned(const uint8_t * __restrict__ p) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint64_t v;
    __builtin_memcpy(&v, p, 8);
    return v;
#else
    const uint32_t lo = lutvq_load_u32_unaligned(p);
    const uint32_t hi = lutvq_load_u32_unaligned(p + 4);
    return (uint64_t) lo | ((uint64_t) hi << 32);
#endif
}

static __device__ __forceinline__ uint4 lutvq_load_u128_unaligned(const uint8_t * __restrict__ p) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint4 v;
    __builtin_memcpy(&v, p, 16);
    return v;
#else
    uint4 v;
    v.x = lutvq_load_u32_unaligned(p);
    v.y = lutvq_load_u32_unaligned(p + 4);
    v.z = lutvq_load_u32_unaligned(p + 8);
    v.w = lutvq_load_u32_unaligned(p + 12);
    return v;
#endif
}

// Fast 1-cycle RDNA3/4 DPP / swizzle primitives with portable CUDA/CDNA fallbacks.
static __device__ __forceinline__ uint32_t lutvq_lane_shr1_w8(uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(RDNA3) || defined(RDNA4))
    // ROW_SHR:1 within each 16-lane row (exact for sub_in_half in {1,2,3}).
    return __builtin_amdgcn_mov_dpp(v, 0x111, 0xf, 0xf, true);
#else
    return __shfl_up_sync(0xffffffff, v, 1, 8);
#endif
}

static __device__ __forceinline__ int32_t lutvq_reduce8_i32(int32_t dp) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(RDNA3) || defined(RDNA4))
    dp += __builtin_amdgcn_mov_dpp(dp, 0xB1, 0xf, 0xf, true); // quad_perm xor 1
    dp += __builtin_amdgcn_mov_dpp(dp, 0x4E, 0xf, 0xf, true); // quad_perm xor 2
    dp += __builtin_amdgcn_ds_swizzle(dp, 0x101F);            // bitmode xor 4 (bit 15 = 0!)
    return dp;
#else
    dp += __shfl_xor_sync(0xffffffff, dp, 4, 8);
    dp += __shfl_xor_sync(0xffffffff, dp, 2, 8);
    dp += __shfl_xor_sync(0xffffffff, dp, 1, 8);
    return dp;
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
        // Overlapping 4-byte load at p+3 (bytes [3..6], 0 OOB!).
        hi = lutvq_load_u32_unaligned(p + 3) >> 8;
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
#if defined(__HIP_DEVICE_COMPILE__) && (defined(RDNA3) || defined(RDNA4))
        return (BIT_POS == 0) ? (lo & mask) : __builtin_amdgcn_ubfe(lo, BIT_POS, WIDTH);
#else
        return (lo >> BIT_POS) & mask;
#endif
    } else if constexpr (BIT_POS >= 32) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(RDNA3) || defined(RDNA4))
        return (BIT_POS == 32) ? (hi & mask) : __builtin_amdgcn_ubfe(hi, BIT_POS - 32, WIDTH);
#else
        return (hi >> (BIT_POS - 32)) & mask;
#endif
    } else {
        constexpr int lo_bits = 32 - BIT_POS;
        return ((lo >> BIT_POS) | (hi << lo_bits)) & mask;
    }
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

static __device__ __forceinline__ uint32_t lutvq_sg_code_bytes_runtime(uint8_t mode) {
    // 0->32, 1->40, 2->48, 3->56, 4->64, 5->80, 6->96, 7->112, 8->128
    return (mode >= 5) ? ((uint32_t) mode * 16u) : ((mode >= 1) ? (((uint32_t) mode + 4u) * 8u) : 32u);
}

static __device__ __forceinline__ uint32_t lutvq_lut_bytes_runtime(uint8_t mode) {
    return (mode >= 5) ? 2048u : ((mode >= 1) ? 4096u : 8192u);
}

#if LUTVQ_WMMA_DEVICE
// Single-instruction unaligned raw code loader (u32 / u64 / u128) for RDNA3/4.
// `safe_overread` must be true iff at least 16 bytes remain from `sg_off + sub_off`
// to the end of the expert code slab; mathematically guaranteed whenever
// `(row + 1 < out) || (sg + 1 < n_sg) || (sub < 7)` for every mode 0..8.
template <int MODE>
static __device__ __forceinline__ uint4 lutvq_load_mode_raw(
        const uint8_t * __restrict__ exp_codes,
        uint32_t sg_off,
        bool safe_overread,
        int sub) {
    if constexpr (MODE == 0) {
        return make_uint4(lutvq_load_u32_unaligned(exp_codes + sg_off + (uint32_t) (sub * 4)), 0u, 0u, 0u);
    } else if constexpr (MODE >= 1 && MODE <= 4) {
        constexpr int B = MODE + 4;
        const uint32_t off = sg_off + (uint32_t) (sub * B);
        if constexpr (MODE == 4) {
            const uint64_t v = lutvq_load_u64_unaligned(exp_codes + off);
            return make_uint4((uint32_t) v, (uint32_t) (v >> 32), 0u, 0u);
        } else {
            if (safe_overread) {
                const uint64_t v = lutvq_load_u64_unaligned(exp_codes + off);
                return make_uint4((uint32_t) v, (uint32_t) (v >> 32), 0u, 0u);
            }
            uint32_t lo = 0u, hi = 0u;
            lutvq_load_group_lohi<B>(exp_codes + off, lo, hi);
            return make_uint4(lo, hi, 0u, 0u);
        }
    } else {
        constexpr int B = MODE;
        const uint32_t off = sg_off + (uint32_t) (sub * (2 * B));
        if constexpr (MODE == 8) {
            return lutvq_load_u128_unaligned(exp_codes + off);
        } else {
            if (safe_overread) {
                return lutvq_load_u128_unaligned(exp_codes + off);
            }
            uint4 v;
            v.x = lutvq_load_u32_unaligned(exp_codes + off);
            v.y = lutvq_load_u32_unaligned(exp_codes + off + 4u);
            if constexpr (MODE == 5) {
                v.z = (uint32_t) lutvq_load_u16_unaligned(exp_codes + off + 8u);
                v.w = 0u;
            } else if constexpr (MODE == 6) {
                v.z = lutvq_load_u32_unaligned(exp_codes + off + 8u);
                v.w = 0u;
            } else {
                v.z = lutvq_load_u32_unaligned(exp_codes + off + 8u);
                v.w = (uint32_t) lutvq_load_u16_unaligned(exp_codes + off + 12u);
            }
            return v;
        }
    }
}

template <int MODE>
static __device__ __forceinline__ void lutvq_decode_mode_from_raw(
        uint4 raw,
        const int8_t * __restrict__ lut_sg,
        int sih,
        int32_t w32[8]) {
    constexpr int B = LutVqModeTraits<MODE>::B;
    constexpr uint32_t s_mask = (1u << (10 - B)) - 1u;
    auto ld32 = [&](uint32_t idx) -> int32_t {
        return lutvq_load_aligned<int32_t>(lut_sg + (size_t) idx * 4u);
    };
    auto ld16 = [&](uint32_t edge) -> uint32_t {
        return (uint32_t) lutvq_load_aligned<uint16_t>(lut_sg + (size_t) edge * 2u);
    };
    if constexpr (MODE == 0) {
        const uint32_t syms = raw.x;
        const uint32_t u0 = lutvq_extract_bits<0, 8>(syms, 0u);
        const uint32_t u1 = lutvq_extract_bits<8, 8>(syms, 0u);
        const uint32_t u2 = lutvq_extract_bits<16, 8>(syms, 0u);
        const uint32_t u3 = syms >> 24;
        const uint32_t prev_u = lutvq_lane_shr1_w8(u3);
        const uint32_t prev0 = (sih == 0) ? 0u : (prev_u & 3u);
        const uint32_t e0 = (prev0 << 8) | u0;
        const uint32_t e1 = ((u0 & 3u) << 8) | u1;
        const uint32_t e2 = ((u1 & 3u) << 8) | u2;
        const uint32_t e3 = ((u2 & 3u) << 8) | u3;
        w32[0] = ld32(e0 * 2u + 0u); w32[1] = ld32(e0 * 2u + 1u);
        w32[2] = ld32(e1 * 2u + 0u); w32[3] = ld32(e1 * 2u + 1u);
        w32[4] = ld32(e2 * 2u + 0u); w32[5] = ld32(e2 * 2u + 1u);
        w32[6] = ld32(e3 * 2u + 0u); w32[7] = ld32(e3 * 2u + 1u);
    } else if constexpr (MODE >= 1 && MODE <= 4) {
        const uint32_t u0 = lutvq_extract_bits<0 * B, B>(raw.x, raw.y);
        const uint32_t u1 = lutvq_extract_bits<1 * B, B>(raw.x, raw.y);
        const uint32_t u2 = lutvq_extract_bits<2 * B, B>(raw.x, raw.y);
        const uint32_t u3 = lutvq_extract_bits<3 * B, B>(raw.x, raw.y);
        const uint32_t u4 = lutvq_extract_bits<4 * B, B>(raw.x, raw.y);
        const uint32_t u5 = lutvq_extract_bits<5 * B, B>(raw.x, raw.y);
        const uint32_t u6 = lutvq_extract_bits<6 * B, B>(raw.x, raw.y);
        const uint32_t u7 = lutvq_extract_bits<7 * B, B>(raw.x, raw.y);
        const uint32_t prev_u = lutvq_lane_shr1_w8(u7);
        const uint32_t prev0 = (sih == 0) ? 0u : (prev_u & s_mask);
        w32[0] = ld32((prev0 << B) | u0);          w32[1] = ld32(((u0 & s_mask) << B) | u1);
        w32[2] = ld32(((u1 & s_mask) << B) | u2);  w32[3] = ld32(((u2 & s_mask) << B) | u3);
        w32[4] = ld32(((u3 & s_mask) << B) | u4);  w32[5] = ld32(((u4 & s_mask) << B) | u5);
        w32[6] = ld32(((u5 & s_mask) << B) | u6);  w32[7] = ld32(((u6 & s_mask) << B) | u7);
    } else {
        uint32_t lo1, hi1;
        if constexpr (MODE == 5) {
            lo1 = (raw.y >> 8) | (raw.z << 24);
            hi1 = raw.z >> 8;
        } else if constexpr (MODE == 6) {
            lo1 = (raw.y >> 16) | (raw.z << 16);
            hi1 = raw.z >> 16;
        } else if constexpr (MODE == 7) {
            lo1 = (raw.y >> 24) | (raw.z << 8);
            hi1 = (raw.z >> 24) | (raw.w << 8);
        } else {
            lo1 = raw.z;
            hi1 = raw.w;
        }
        const uint32_t u0_7 = lutvq_extract_bits<7 * B, B>(raw.x, raw.y);
        const uint32_t u1_7 = lutvq_extract_bits<7 * B, B>(lo1, hi1);
        const uint32_t prev_u = lutvq_lane_shr1_w8(u1_7);
        const uint32_t p0 = (sih == 0) ? 0u : (prev_u & s_mask);
        {
            const uint32_t u0 = lutvq_extract_bits<0 * B, B>(raw.x, raw.y);
            const uint32_t u1 = lutvq_extract_bits<1 * B, B>(raw.x, raw.y);
            const uint32_t u2 = lutvq_extract_bits<2 * B, B>(raw.x, raw.y);
            const uint32_t u3 = lutvq_extract_bits<3 * B, B>(raw.x, raw.y);
            const uint32_t u4 = lutvq_extract_bits<4 * B, B>(raw.x, raw.y);
            const uint32_t u5 = lutvq_extract_bits<5 * B, B>(raw.x, raw.y);
            const uint32_t u6 = lutvq_extract_bits<6 * B, B>(raw.x, raw.y);
            w32[0] = (int32_t) (ld16((p0 << B) | u0)           | (ld16(((u0 & s_mask) << B) | u1) << 16));
            w32[1] = (int32_t) (ld16(((u1 & s_mask) << B) | u2) | (ld16(((u2 & s_mask) << B) | u3) << 16));
            w32[2] = (int32_t) (ld16(((u3 & s_mask) << B) | u4) | (ld16(((u4 & s_mask) << B) | u5) << 16));
            w32[3] = (int32_t) (ld16(((u5 & s_mask) << B) | u6) | (ld16(((u6 & s_mask) << B) | u0_7) << 16));
        }
        {
            const uint32_t p1 = u0_7 & s_mask;
            const uint32_t u0 = lutvq_extract_bits<0 * B, B>(lo1, hi1);
            const uint32_t u1 = lutvq_extract_bits<1 * B, B>(lo1, hi1);
            const uint32_t u2 = lutvq_extract_bits<2 * B, B>(lo1, hi1);
            const uint32_t u3 = lutvq_extract_bits<3 * B, B>(lo1, hi1);
            const uint32_t u4 = lutvq_extract_bits<4 * B, B>(lo1, hi1);
            const uint32_t u5 = lutvq_extract_bits<5 * B, B>(lo1, hi1);
            const uint32_t u6 = lutvq_extract_bits<6 * B, B>(lo1, hi1);
            w32[4] = (int32_t) (ld16((p1 << B) | u0)           | (ld16(((u0 & s_mask) << B) | u1) << 16));
            w32[5] = (int32_t) (ld16(((u1 & s_mask) << B) | u2) | (ld16(((u2 & s_mask) << B) | u3) << 16));
            w32[6] = (int32_t) (ld16(((u3 & s_mask) << B) | u4) | (ld16(((u4 & s_mask) << B) | u5) << 16));
            w32[7] = (int32_t) (ld16(((u5 & s_mask) << B) | u6) | (ld16(((u6 & s_mask) << B) | u1_7) << 16));
        }
    }
}

static __device__ __forceinline__ int32_t lutvq_dot8_i8(const int32_t w32[8], int4 x0, int4 x1) {
    int32_t d = 0;
    d = ggml_cuda_dp4a(x0.x, w32[0], d);
    d = ggml_cuda_dp4a(x0.y, w32[1], d);
    d = ggml_cuda_dp4a(x0.z, w32[2], d);
    d = ggml_cuda_dp4a(x0.w, w32[3], d);
    d = ggml_cuda_dp4a(x1.x, w32[4], d);
    d = ggml_cuda_dp4a(x1.y, w32[5], d);
    d = ggml_cuda_dp4a(x1.z, w32[6], d);
    d = ggml_cuda_dp4a(x1.w, w32[7], d);
    return lutvq_reduce8_i32(d);
}
#endif

// Zero-prev0-load, uniform-SGPR L0-cached sub32 unpacker for 8-lane row-groups
// (`sub = tid & 7`, `sub_in_half = sub & 3`). All 8 lanes in a row-group share
// one supergroup `sg` and exchange `prev0` via 1-cycle DPP/shuffle with zero
// extra global byte loads. Uses 32-bit `sg_byte_off` (proven < codes_bytes <= 2^32)
// so `exp_codes` and `lut_sg` stay uniform SGPR `saddr` base pointers.
template <int MODE>
static __device__ __forceinline__ void lutvq_decode_sub32_l0_w8(
        const uint8_t * __restrict__ exp_codes,
        uint32_t sg_byte_off,
        const int8_t * __restrict__ lut_sg,
        int sub,
        int32_t w32[8]) {
    constexpr int B        = LutVqModeTraits<MODE>::B;
    constexpr int ch_bytes = LutVqModeTraits<MODE>::CH_BYTES;
    constexpr uint32_t s_mask = (1u << (10 - B)) - 1u;
    const int half_idx = sub >> 2;
    const int sih      = sub & 3;

    if constexpr (MODE == 0) {
        const uint32_t syms = lutvq_load_u32_unaligned(exp_codes + (sg_byte_off + (uint32_t) (sub * 4)));
        const uint32_t u0 = lutvq_extract_bits<0, 8>(syms, 0u);
        const uint32_t u1 = lutvq_extract_bits<8, 8>(syms, 0u);
        const uint32_t u2 = lutvq_extract_bits<16, 8>(syms, 0u);
        const uint32_t u3 = syms >> 24;
        const uint32_t prev_u = lutvq_lane_shr1_w8(u3);
        const uint32_t prev0 = (sih == 0) ? 0u : (prev_u & 3u);
        const uint32_t e0 = (prev0 << 8) | u0;
        const uint32_t e1 = ((u0 & 3u) << 8) | u1;
        const uint32_t e2 = ((u1 & 3u) << 8) | u2;
        const uint32_t e3 = ((u2 & 3u) << 8) | u3;
        // 4-byte aligned int32_t reads (matches lutvq_validate_registration alignment guarantee).
        auto ld32 = [&](uint32_t idx) -> int32_t {
            return lutvq_load_aligned<int32_t>(lut_sg + (size_t) idx * 4u);
        };
        w32[0] = ld32(e0 * 2u + 0u); w32[1] = ld32(e0 * 2u + 1u);
        w32[2] = ld32(e1 * 2u + 0u); w32[3] = ld32(e1 * 2u + 1u);
        w32[4] = ld32(e2 * 2u + 0u); w32[5] = ld32(e2 * 2u + 1u);
        w32[6] = ld32(e3 * 2u + 0u); w32[7] = ld32(e3 * 2u + 1u);
    } else if constexpr (MODE == 4) {
        const uint64_t v = lutvq_load_u64_unaligned(exp_codes + (sg_byte_off + (uint32_t) (sub * 8)));
        const uint32_t lo = (uint32_t) v;
        const uint32_t hi = (uint32_t) (v >> 32);
        const uint32_t u0 = lutvq_extract_bits<0, 8>(lo, hi);
        const uint32_t u1 = lutvq_extract_bits<8, 8>(lo, hi);
        const uint32_t u2 = lutvq_extract_bits<16, 8>(lo, hi);
        const uint32_t u3 = lo >> 24;
        const uint32_t u4 = lutvq_extract_bits<0, 8>(hi, 0u);
        const uint32_t u5 = lutvq_extract_bits<8, 8>(hi, 0u);
        const uint32_t u6 = lutvq_extract_bits<16, 8>(hi, 0u);
        const uint32_t u7 = hi >> 24;
        const uint32_t prev_u = lutvq_lane_shr1_w8(u7);
        const uint32_t prev0 = (sih == 0) ? 0u : (prev_u & 3u);
        auto ld32 = [&](uint32_t edge) -> int32_t {
            return lutvq_load_aligned<int32_t>(lut_sg + (size_t) edge * 4u);
        };
        w32[0] = ld32((prev0 << 8) | u0);        w32[1] = ld32(((u0 & 3u) << 8) | u1);
        w32[2] = ld32(((u1 & 3u) << 8) | u2);    w32[3] = ld32(((u2 & 3u) << 8) | u3);
        w32[4] = ld32(((u3 & 3u) << 8) | u4);    w32[5] = ld32(((u4 & 3u) << 8) | u5);
        w32[6] = ld32(((u5 & 3u) << 8) | u6);    w32[7] = ld32(((u6 & 3u) << 8) | u7);
    } else if constexpr (MODE >= 1 && MODE <= 3) {
        const uint32_t off = sg_byte_off + (uint32_t) (half_idx * ch_bytes + sih * B);
        uint32_t lo, hi;
        lutvq_load_group_lohi<B>(exp_codes + off, lo, hi);
        const uint32_t u0 = lutvq_extract_bits<0 * B, B>(lo, hi);
        const uint32_t u1 = lutvq_extract_bits<1 * B, B>(lo, hi);
        const uint32_t u2 = lutvq_extract_bits<2 * B, B>(lo, hi);
        const uint32_t u3 = lutvq_extract_bits<3 * B, B>(lo, hi);
        const uint32_t u4 = lutvq_extract_bits<4 * B, B>(lo, hi);
        const uint32_t u5 = lutvq_extract_bits<5 * B, B>(lo, hi);
        const uint32_t u6 = lutvq_extract_bits<6 * B, B>(lo, hi);
        const uint32_t u7 = lutvq_extract_bits<7 * B, B>(lo, hi);
        const uint32_t prev_u = lutvq_lane_shr1_w8(u7);
        const uint32_t prev0 = (sih == 0) ? 0u : (prev_u & s_mask);
        auto ld32 = [&](uint32_t edge) -> int32_t {
            return lutvq_load_aligned<int32_t>(lut_sg + (size_t) edge * 4u);
        };
        w32[0] = ld32((prev0 << B) | u0);        w32[1] = ld32(((u0 & s_mask) << B) | u1);
        w32[2] = ld32(((u1 & s_mask) << B) | u2); w32[3] = ld32(((u2 & s_mask) << B) | u3);
        w32[4] = ld32(((u3 & s_mask) << B) | u4); w32[5] = ld32(((u4 & s_mask) << B) | u5);
        w32[6] = ld32(((u5 & s_mask) << B) | u6); w32[7] = ld32(((u6 & s_mask) << B) | u7);
    } else if constexpr (MODE == 8) {
        const uint4 v4 = lutvq_load_u128_unaligned(exp_codes + (sg_byte_off + (uint32_t) (sub * 16)));
        const uint32_t prev_u = lutvq_lane_shr1_w8(v4.w >> 24);
        uint32_t prev0 = (sih == 0) ? 0u : (prev_u & 3u);
        auto ld16 = [&](uint32_t edge) -> uint32_t {
            return (uint32_t) lutvq_load_aligned<uint16_t>(lut_sg + (size_t) edge * 2u);
        };
        const uint32_t words[4] = { v4.x, v4.y, v4.z, v4.w };
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t w = words[m];
            const uint32_t u0 = lutvq_extract_bits<0, 8>(w, 0u);
            const uint32_t u1 = lutvq_extract_bits<8, 8>(w, 0u);
            const uint32_t u2 = lutvq_extract_bits<16, 8>(w, 0u);
            const uint32_t u3 = w >> 24;
            w32[m * 2 + 0] = (int32_t) (ld16((prev0 << 8) | u0) | (ld16(((u0 & 3u) << 8) | u1) << 16));
            w32[m * 2 + 1] = (int32_t) (ld16(((u1 & 3u) << 8) | u2) | (ld16(((u2 & 3u) << 8) | u3) << 16));
            prev0 = u3 & 3u;
        }
    } else {
        const uint32_t off = sg_byte_off + (uint32_t) (half_idx * ch_bytes + sih * (2 * B));
        uint32_t lo0, hi0, lo1, hi1;
        if constexpr (MODE == 5) {
            const uint32_t a0 = lutvq_load_u32_unaligned(exp_codes + off);
            const uint32_t a1 = lutvq_load_u32_unaligned(exp_codes + (off + 4u));
            const uint32_t tail = (uint32_t) lutvq_load_u16_unaligned(exp_codes + (off + 8u));
            lo0 = a0;
            hi0 = a1;
            lo1 = (a1 >> 8) | (tail << 24);
            hi1 = tail >> 8;
        } else if constexpr (MODE == 6) {
            const uint32_t a0 = lutvq_load_u32_unaligned(exp_codes + off);
            const uint32_t a1 = lutvq_load_u32_unaligned(exp_codes + (off + 4u));
            const uint32_t a2 = lutvq_load_u32_unaligned(exp_codes + (off + 8u));
            lo0 = a0;
            hi0 = a1;
            lo1 = (a1 >> 16) | (a2 << 16);
            hi1 = a2 >> 16;
        } else {
            static_assert(MODE == 7, "expected MODE 7");
            lo0 = lutvq_load_u32_unaligned(exp_codes + off);
            hi0 = lutvq_load_u32_unaligned(exp_codes + (off + 4u));
            lo1 = lutvq_load_u32_unaligned(exp_codes + (off + 7u));
            hi1 = lutvq_load_u32_unaligned(exp_codes + (off + 10u)) >> 8;
        }
        const uint32_t u0_7 = lutvq_extract_bits<7 * B, B>(lo0, hi0);
        const uint32_t u1_7 = lutvq_extract_bits<7 * B, B>(lo1, hi1);
        const uint32_t prev_u = lutvq_lane_shr1_w8(u1_7);
        const uint32_t p0 = (sih == 0) ? 0u : (prev_u & s_mask);
        auto ld16 = [&](uint32_t edge) -> uint32_t {
            return (uint32_t) lutvq_load_aligned<uint16_t>(lut_sg + (size_t) edge * 2u);
        };
        {
            const uint32_t u0 = lutvq_extract_bits<0 * B, B>(lo0, hi0);
            const uint32_t u1 = lutvq_extract_bits<1 * B, B>(lo0, hi0);
            const uint32_t u2 = lutvq_extract_bits<2 * B, B>(lo0, hi0);
            const uint32_t u3 = lutvq_extract_bits<3 * B, B>(lo0, hi0);
            const uint32_t u4 = lutvq_extract_bits<4 * B, B>(lo0, hi0);
            const uint32_t u5 = lutvq_extract_bits<5 * B, B>(lo0, hi0);
            const uint32_t u6 = lutvq_extract_bits<6 * B, B>(lo0, hi0);
            w32[0] = (int32_t) (ld16((p0 << B) | u0)           | (ld16(((u0 & s_mask) << B) | u1) << 16));
            w32[1] = (int32_t) (ld16(((u1 & s_mask) << B) | u2) | (ld16(((u2 & s_mask) << B) | u3) << 16));
            w32[2] = (int32_t) (ld16(((u3 & s_mask) << B) | u4) | (ld16(((u4 & s_mask) << B) | u5) << 16));
            w32[3] = (int32_t) (ld16(((u5 & s_mask) << B) | u6) | (ld16(((u6 & s_mask) << B) | u0_7) << 16));
        }
        {
            const uint32_t p1 = u0_7 & s_mask;
            const uint32_t u0 = lutvq_extract_bits<0 * B, B>(lo1, hi1);
            const uint32_t u1 = lutvq_extract_bits<1 * B, B>(lo1, hi1);
            const uint32_t u2 = lutvq_extract_bits<2 * B, B>(lo1, hi1);
            const uint32_t u3 = lutvq_extract_bits<3 * B, B>(lo1, hi1);
            const uint32_t u4 = lutvq_extract_bits<4 * B, B>(lo1, hi1);
            const uint32_t u5 = lutvq_extract_bits<5 * B, B>(lo1, hi1);
            const uint32_t u6 = lutvq_extract_bits<6 * B, B>(lo1, hi1);
            w32[4] = (int32_t) (ld16((p1 << B) | u0)           | (ld16(((u0 & s_mask) << B) | u1) << 16));
            w32[5] = (int32_t) (ld16(((u1 & s_mask) << B) | u2) | (ld16(((u2 & s_mask) << B) | u3) << 16));
            w32[6] = (int32_t) (ld16(((u3 & s_mask) << B) | u4) | (ld16(((u4 & s_mask) << B) | u5) << 16));
            w32[7] = (int32_t) (ld16(((u5 & s_mask) << B) | u6) | (ld16(((u6 & s_mask) << B) | u1_7) << 16));
        }
    }
}

// Compact single-copy runtime mode dispatcher (keeps decode/verify kernel ~3.5 KB,
// 100% L0 I$ resident even across all 9 mixed modes).
static __device__ __forceinline__ void lutvq_decode_sub32_l0_runtime(
        uint8_t mode,
        const uint8_t * __restrict__ exp_codes,
        uint32_t sg_byte_off,
        const int8_t * __restrict__ lut_sg,
        int sub,
        int32_t w32[8]) {
    switch (mode) {
        case 1: lutvq_decode_sub32_l0_w8<1>(exp_codes, sg_byte_off, lut_sg, sub, w32); break;
        case 2: lutvq_decode_sub32_l0_w8<2>(exp_codes, sg_byte_off, lut_sg, sub, w32); break;
        case 3: lutvq_decode_sub32_l0_w8<3>(exp_codes, sg_byte_off, lut_sg, sub, w32); break;
        case 4: lutvq_decode_sub32_l0_w8<4>(exp_codes, sg_byte_off, lut_sg, sub, w32); break;
        case 5: lutvq_decode_sub32_l0_w8<5>(exp_codes, sg_byte_off, lut_sg, sub, w32); break;
        case 6: lutvq_decode_sub32_l0_w8<6>(exp_codes, sg_byte_off, lut_sg, sub, w32); break;
        case 7: lutvq_decode_sub32_l0_w8<7>(exp_codes, sg_byte_off, lut_sg, sub, w32); break;
        case 8: lutvq_decode_sub32_l0_w8<8>(exp_codes, sg_byte_off, lut_sg, sub, w32); break;
        default: lutvq_decode_sub32_l0_w8<0>(exp_codes, sg_byte_off, lut_sg, sub, w32); break;
    }
}

// ──────────────────── Phase 1: Activation Rotation Kernels ────────────────────

// Rotate input rows with Q256 and quantize per-256 supergroup to ROT Q8 (exact silicon parity).
// When `ids_filter` is non-null (ne11 == n_expert_used, e.g. MoE down_proj), rows whose
// route id is masked (< 0 or >= n_experts_filter) are skipped uniformly across the block.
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
        int64_t src1_s2,
        const int32_t * __restrict__ ids_filter = nullptr,
        int n_experts_filter = 0,
        int64_t ids_s0 = 0,
        int64_t ids_s1 = 0) {
    const int sg  = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;

    __shared__ float s_x[256];
    __shared__ float s_wmax[8];
    __shared__ int   s_flags;  // bit 0: huge finite (|raw| > 1e35), bit 1: any non-finite input

    const float sign = (float) q256_signs[tid];

    for (int64_t act_row = (int64_t) blockIdx.y; act_row < n_act_rows; act_row += (int64_t) gridDim.y) {
        const int64_t tok  = act_row / (int64_t) ne11;
        const int64_t slot = act_row - tok * (int64_t) ne11;
        if (ids_filter) {
            const int32_t eid = ids_filter[tok * ids_s1 + slot * ids_s0];
            if (eid < 0 || eid >= n_experts_filter) continue;
        }
        const float * x_row = src1 + tok * src1_s2 + slot * src1_s1;

        const float raw = x_row[sg * 256 + tid] * sign;
        if (tid == 0) s_flags = 0;
        __syncthreads();
        if (!isfinite(raw)) {
            atomicOr(&s_flags, 2);
        } else if (fabsf(raw) > 1.0e35f) {
            atomicOr(&s_flags, 1);
        }
        __syncthreads();

        float v;
        if ((s_flags & 1) == 0) {
            v = fwht256_warp_smem_reg(raw, s_x, tid) * 0.0625f;
        } else {
            // Exact 2^-16 pre-scale prevents intermediate FWHT overflow for all finite F32 inputs.
            v = fwht256_warp_smem_reg(raw * (1.0f / 65536.0f), s_x, tid) * 4096.0f;
        }

        float vmax = fabsf(v);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float o = __shfl_xor_sync(0xffffffff, vmax, offset, WARP_SIZE);
            vmax = lutvq_fmax_nan(vmax, o);
        }
        if ((tid & 31) == 0) {
            s_wmax[tid >> 5] = vmax;
        }
        __syncthreads();

        float gmax = s_wmax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            gmax = lutvq_fmax_nan(gmax, s_wmax[w]);
        }

        const float ax_s_raw = lutvq_round_fp16_strict(gmax * (1.0f / 127.0f));
        // Clamp extreme finite-input FP16 scale overflow (+Inf) to max finite binary16
        // so ax_s * 0.0f cannot produce NaN on zero-scale weights, while preserving
        // exact silicon parity for ordinary inputs and preserving genuine +/-Inf / NaN inputs.
        const float ax_s = ((s_flags & 2) == 0 && !isnan(ax_s_raw) && ax_s_raw > 65504.0f)
            ? 65504.0f
            : ax_s_raw;
        if (tid == 0) {
            ax_s_out[act_row * (int64_t) n_sg + sg] = ax_s;
        }

        int qi = 0;
        if (isnan(ax_s) || isnan(v)) {
            qi = 0;
        } else if (isinf(ax_s)) {
            qi = (v > 0.0f) ? 127 : ((v < 0.0f) ? -127 : 0);
        } else if (ax_s > 0.0f) {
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

// Rotate F32 activation rows with Q256 directly to contiguous FP16 for direct rotated-X MUL_MAT.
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
    __shared__ int   s_flags;
    const float sign = (float) q256_signs[tid];

    for (int64_t act_row = (int64_t) blockIdx.y; act_row < n_act_rows; act_row += (int64_t) gridDim.y) {
        const int64_t tok  = act_row / (int64_t) ne11;
        const int64_t slot = act_row - tok * (int64_t) ne11;
        const float * x_row = src1 + tok * src1_s2 + slot * src1_s1;

        const float raw = x_row[sg * 256 + tid] * sign;
        if (tid == 0) s_flags = 0;
        __syncthreads();
        if (!isfinite(raw)) {
            atomicOr(&s_flags, 2);
        } else if (fabsf(raw) > 1.0e35f) {
            atomicOr(&s_flags, 1);
        }
        __syncthreads();

        float v;
        if ((s_flags & 1) == 0) {
            v = fwht256_warp_smem_reg(raw, s_x, tid) * 0.0625f;
        } else {
            // Exact 2^-16 pre-scale keeps every intermediate butterfly <= 256 * FLT_MAX * 2^-16
            // (~1.33e36 < FLT_MAX) for all finite F32 inputs while preserving Inf/NaN semantics.
            v = fwht256_warp_smem_reg(raw * (1.0f / 65536.0f), s_x, tid) * 4096.0f;
        }
        // Clamp extreme finite rotated coordinates to max finite binary16 so
        // orthogonal rotation cannot turn finite inputs into +/-Inf -> 0*Inf = NaN,
        // while preserving genuine +/-Inf and NaN inputs.
        const float vc = ((s_flags & 2) == 0 && !isnan(v))
            ? ((v > 65504.0f) ? 65504.0f : ((v < -65504.0f) ? -65504.0f : v))
            : v;
        x_rot_f16_out[(act_row * (int64_t) n_sg + sg) * 256 + tid] = __float2half(vc);
        __syncthreads();
    }
}

// ──────────────────── Phase 2A: Decode & Spec-Verify Zero-Barrier L0 Kernels (n_tokens < 32) ────────────────────

static constexpr int LUTVQ_GROUP_LDS_MAX_PAIRS = 512;
static constexpr int LUTVQ_GROUP_MAX_PAIRS     = 2048;
static constexpr int LUTVQ_GROUP_TILE_K        = 6;
static constexpr int LUTVQ_GROUP_MAX_BUCKET    = 1024;
static constexpr int LUTVQ_L0_THREADS       = 128;   // 16 rows (GLU) or 32 rows (2-row Down), 4 wave32s/block
static constexpr int LUTVQ_L0_ROWS          = 16;

struct LutVqRouteTile {
    int32_t eid;                          // expert id in [0..n_experts-1], or -1 for masked zero tile
    int16_t count;                        // 1..LUTVQ_GROUP_TILE_K
    int16_t pad;
    int32_t tok[LUTVQ_GROUP_TILE_K];
    int32_t slot[LUTVQ_GROUP_TILE_K];
};

// Compact kernel argument block: keeps RDNA3/4 grouped kernels at ~54 SGPRs
// (0 SGPR spills vs 20 SGPR spills with 24 scalar pointer/dim arguments).
struct LutVqGroupedArgs {
    const uint8_t * up_scales_base;
    size_t up_scales_stride;
    const uint8_t * up_codes_base;
    const luce_lutvq_expert_desc * up_descs;
    const int8_t * up_lut_d8;
    const int8_t * up_lut_d4;
    const int8_t * up_lut_d2;
    const uint8_t * gate_scales_base;
    size_t gate_scales_stride;
    const uint8_t * gate_codes_base;
    const luce_lutvq_expert_desc * gate_descs;
    const int8_t * gate_lut_d8;
    const int8_t * gate_lut_d4;
    const int8_t * gate_lut_d2;
    const int8_t * x_q8;
    const float * ax_s;
    const LutVqRouteTile * tiles;
    const int32_t * n_tiles;
    float * dst;
    int out;
    int n_sg;
    int ne11;
    int64_t dst_s1;
    int64_t dst_s2;
    float glu_limit;
};

// On-device route deduplicator for decode/verify and small-prefill batches:
// Packs all (tok, slot) pairs sharing the same expert into tiles of <= LUTVQ_GROUP_TILE_K
// using an O(1) LDS bucket table (zero host sync, 100% graph-safe).
//   - LDS_TILES=true  (n_pairs <= 512): builds tiles in LDS (~1 us) then coalesced copy out.
//   - LDS_TILES=false (512 < n_pairs <= 2048): writes tiles directly to tiles_out (12 KiB LDS),
//     closing the gap up to the WMMA prefill threshold (n_experts * 4) for 128-token replay tails.
template <bool LDS_TILES>
__global__ void lutvq_group_routes_kernel(
        const int32_t * __restrict__ ids,
        LutVqRouteTile * __restrict__ tiles_out,
        int32_t * __restrict__ n_tiles_out,
        int n_tokens,
        int n_expert_used,
        int n_experts,
        int64_t ids_s0,
        int64_t ids_s1) {
    constexpr int kMaxPairs = LDS_TILES ? LUTVQ_GROUP_LDS_MAX_PAIRS : LUTVQ_GROUP_MAX_PAIRS;
    __shared__ int32_t s_ids[kMaxPairs];
    __shared__ int16_t s_last_tile[LUTVQ_GROUP_MAX_BUCKET + 1];
    __shared__ LutVqRouteTile s_tiles[LDS_TILES ? LUTVQ_GROUP_LDS_MAX_PAIRS : 1];
    __shared__ uint8_t s_tile_cnt[LDS_TILES ? 1 : LUTVQ_GROUP_MAX_PAIRS];
    __shared__ int32_t s_n_tiles;

    const int n_pairs   = n_tokens * n_expert_used;
    const int clear_lim = (n_experts < LUTVQ_GROUP_MAX_BUCKET) ? n_experts : LUTVQ_GROUP_MAX_BUCKET;
    for (int i = (int) threadIdx.x; i < clear_lim; i += (int) blockDim.x) {
        s_last_tile[i] = -1;
    }
    if (threadIdx.x == 0) {
        s_last_tile[LUTVQ_GROUP_MAX_BUCKET] = -1;
    }
    for (int idx = (int) threadIdx.x; idx < n_pairs; idx += (int) blockDim.x) {
        const int tok  = idx / n_expert_used;
        const int slot = idx - tok * n_expert_used;
        int32_t eid = ids[(int64_t) tok * ids_s1 + (int64_t) slot * ids_s0];
        if (eid < 0 || eid >= n_experts) eid = -1;
        s_ids[idx] = eid;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        LutVqRouteTile * tiles = LDS_TILES ? s_tiles : tiles_out;
        int32_t nt = 0;
        int tok = 0, slot = 0;
        for (int idx = 0; idx < n_pairs; ++idx) {
            const int32_t eid = s_ids[idx];
            int placed = 0;
            const bool in_bucket = (eid < LUTVQ_GROUP_MAX_BUCKET);
            const int bucket = (eid < 0) ? LUTVQ_GROUP_MAX_BUCKET : eid;
            if (in_bucket) {
                const int16_t ti = s_last_tile[bucket];
                if (ti >= 0) {
                    const int cnt = LDS_TILES ? (int) tiles[ti].count : (int) s_tile_cnt[ti];
                    if (cnt < LUTVQ_GROUP_TILE_K) {
                        if constexpr (!LDS_TILES) s_tile_cnt[ti] = (uint8_t) (cnt + 1);
                        tiles[ti].count     = (int16_t) (cnt + 1);
                        tiles[ti].tok[cnt]  = tok;
                        tiles[ti].slot[cnt] = slot;
                        placed = 1;
                    }
                }
            } else {
                for (int ti = 0; ti < nt; ++ti) {
                    const int cnt = LDS_TILES ? (int) tiles[ti].count : (int) s_tile_cnt[ti];
                    if (cnt < LUTVQ_GROUP_TILE_K && tiles[ti].eid == eid) {
                        if constexpr (!LDS_TILES) s_tile_cnt[ti] = (uint8_t) (cnt + 1);
                        tiles[ti].count     = (int16_t) (cnt + 1);
                        tiles[ti].tok[cnt]  = tok;
                        tiles[ti].slot[cnt] = slot;
                        placed = 1;
                        break;
                    }
                }
            }
            if (!placed) {
                tiles[nt].eid     = eid;
                tiles[nt].count   = 1;
                tiles[nt].tok[0]  = tok;
                tiles[nt].slot[0] = slot;
                if constexpr (!LDS_TILES) s_tile_cnt[nt] = 1;
                if (in_bucket) {
                    s_last_tile[bucket] = (int16_t) nt;
                }
                ++nt;
            }
            if (++slot == n_expert_used) {
                slot = 0;
                ++tok;
            }
        }
        if constexpr (LDS_TILES) s_n_tiles = nt;
        *n_tiles_out = nt;
    }
    if constexpr (LDS_TILES) {
        __syncthreads();
        const int32_t nt = s_n_tiles;
        for (int i = (int) threadIdx.x; i < nt; i += (int) blockDim.x) {
            tiles_out[i] = s_tiles[i];
        }
    }
}

static __device__ __forceinline__ float lutvq_dp4a_reduce8_term(
        const int32_t w32[8],
        const int8_t * __restrict__ x_q8,
        const float * __restrict__ ax_s,
        int64_t act_row,
        int n_sg,
        int sg,
        int sub,
        float eff_rs) {
    const int64_t idx = act_row * (int64_t) n_sg + sg;
    const int8_t * xp = x_q8 + idx * 256 + sub * 32;
    const int4 x0 = lutvq_load_aligned<int4>(xp);
    const int4 x1 = lutvq_load_aligned<int4>(xp + 16);
    int32_t d = 0;
    d = ggml_cuda_dp4a(x0.x, w32[0], d);
    d = ggml_cuda_dp4a(x0.y, w32[1], d);
    d = ggml_cuda_dp4a(x0.z, w32[2], d);
    d = ggml_cuda_dp4a(x0.w, w32[3], d);
    d = ggml_cuda_dp4a(x1.x, w32[4], d);
    d = ggml_cuda_dp4a(x1.y, w32[5], d);
    d = ggml_cuda_dp4a(x1.z, w32[6], d);
    d = ggml_cuda_dp4a(x1.w, w32[7], d);
    d = lutvq_reduce8_i32(d);
    return lutvq_round_term_tw8(__fmul_rn((float) d, __fmul_rn(ax_s[idx], eff_rs)));
}

// Direct zero-barrier L0-cached kernel for T=1 decode (or ungrouped fallback when n_pairs > LUTVQ_GROUP_MAX_PAIRS).
// Zero LDS LUT, zero __syncthreads(), 51-57 VGPRs, 16 waves/SIMD max occupancy, 0-ULP exact.
// Grid: (ceil(out / 16), n_expert_used, min(n_tokens, 65535)), Block: 128.
template <int GLU_MODE>
__launch_bounds__(LUTVQ_L0_THREADS)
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
    const int tid   = (int) threadIdx.x;
    const int r_loc = tid >> 3;
    const int sub   = tid & 7;
    const int row   = (int) blockIdx.x * LUTVQ_L0_ROWS + r_loc;
    if (row >= out) return;

    const int slot = (int) blockIdx.y;
    __shared__ float s_u[GLU_MODE ? LUTVQ_L0_ROWS : 1];

    for (int64_t tok = (int64_t) blockIdx.z; tok < (int64_t) n_tokens; tok += (int64_t) gridDim.z) {
        const int32_t eid = ids[tok * ids_s1 + (int64_t) slot * ids_s0];
        const int64_t dst_off = tok * dst_s2 + (int64_t) slot * dst_s1 + row;
        if (eid < 0 || eid >= n_experts) {
            if (sub == 0) dst[dst_off] = 0.0f;
            continue;
        }
        const int64_t act_row = tok * (int64_t) ne11 + (int64_t) (slot % ne11);

        #pragma unroll 1
        for (int pass = 0; pass < 1 + GLU_MODE; ++pass) {
            const luce_lutvq_expert_desc d = (pass == 0) ? up_descs[eid] : gate_descs[eid];
            const uint8_t mode = d.mode;
            const uint8_t * exp_codes = ((pass == 0) ? up_codes_base : gate_codes_base) + d.codes_offset;
            const half * row_scales = reinterpret_cast<const half *>(
                    ((pass == 0) ? up_scales_base : gate_scales_base) +
                    (size_t) eid * ((pass == 0) ? up_scales_stride : gate_scales_stride)) +
                    (size_t) row * (size_t) n_sg;
            const int8_t * lut_base = (pass == 0)
                ? lutvq_select_lut(mode, up_lut_d8, up_lut_d4, up_lut_d2)
                : lutvq_select_lut(mode, gate_lut_d8, gate_lut_d4, gate_lut_d2);
            const uint32_t sg_bytes  = lutvq_sg_code_bytes_runtime(mode);
            const uint32_t lut_bytes = lutvq_lut_bytes_runtime(mode);
            const uint32_t row_off   = (uint32_t) row * (uint32_t) n_sg * sg_bytes;

            float acc = 0.0f;
            for (int sg = 0; sg < n_sg; ++sg) {
                const int8_t * lut_sg = lut_base + (size_t) sg * (size_t) lut_bytes;
                int32_t w32[8];
                lutvq_decode_sub32_l0_runtime(mode, exp_codes, row_off + (uint32_t) sg * sg_bytes, lut_sg, sub, w32);
                const float eff_rs = __half2float(row_scales[sg]) * LUCE_LUTVQ_EXP27_INV;
                acc += lutvq_dp4a_reduce8_term(w32, x_q8, ax_s, act_row, n_sg, sg, sub, eff_rs);
            }

            if (sub == 0) {
                if constexpr (GLU_MODE == 1) {
                    if (pass == 0) {
                        s_u[r_loc] = acc;
                    } else {
                        dst[dst_off] = ggml_cuda_op_swiglu_ds4_single(acc, s_u[r_loc], glu_limit);
                    }
                } else {
                    dst[dst_off] = acc;
                }
            }
        }
    }
}

// Route-deduplicated zero-barrier L0-cached kernel for spec-decode verify & small batches
// (n_pairs <= LUTVQ_GROUP_MAX_PAIRS). Scalar SGPR tile metadata, zero __syncthreads(), zero scratch,
// 64-77 VGPRs, 16 waves/SIMD max occupancy, 0-ULP exact across all 9 modes.
// Grid: (ceil(out / 16), n_pairs, 1), Block: 128.
template <int GLU_MODE>
__launch_bounds__(LUTVQ_L0_THREADS)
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

    const int tid   = (int) threadIdx.x;
    const int r_loc = tid >> 3;
    const int sub   = tid & 7;
    const int row   = (int) blockIdx.x * LUTVQ_L0_ROWS + r_loc;
    if (row >= out) return;

    // Scalar uniform loads directly from tiles[blockIdx.y] -> SGPRs, 0 LDS spill!
    const LutVqRouteTile * tp = &tiles[blockIdx.y];
    const int32_t eid   = tp->eid;
    const int     k_cnt = (int) tp->count;

    auto load_ar = [&](int k) -> int64_t {
        return (int64_t) tp->tok[k] * (int64_t) ne11 + (int64_t) (tp->slot[k] % ne11);
    };
    auto load_do = [&](int k) -> int64_t {
        return (int64_t) tp->tok[k] * dst_s2 + (int64_t) tp->slot[k] * dst_s1 + (int64_t) row;
    };

    if (eid < 0) {
        if (sub == 0) {
            #pragma unroll
            for (int k = 0; k < LUTVQ_GROUP_TILE_K; ++k) {
                if (k < k_cnt) dst[load_do(k)] = 0.0f;
            }
        }
        return;
    }

    const int64_t ar0 = load_ar(0);
    const int64_t ar1 = (k_cnt >= 2) ? load_ar(1) : 0;
    const int64_t ar2 = (k_cnt >= 3) ? load_ar(2) : 0;
    const int64_t ar3 = (k_cnt >= 4) ? load_ar(3) : 0;
    const int64_t ar4 = (k_cnt >= 5) ? load_ar(4) : 0;
    const int64_t ar5 = (k_cnt >= 6) ? load_ar(5) : 0;

    __shared__ float s_u[GLU_MODE ? (LUTVQ_L0_ROWS * LUTVQ_GROUP_TILE_K) : 1];

    if (k_cnt == 1) {
        // Fast path for singleton expert tiles (~70% of secondary-owner tiles):
        // branch-free inner loop over supergroups with minimal register pressure.
        float u0 = 0.0f;
        #pragma unroll 1
        for (int pass = 0; pass < 1 + GLU_MODE; ++pass) {
            const luce_lutvq_expert_desc d = (pass == 0) ? up_descs[eid] : gate_descs[eid];
            const uint8_t mode = d.mode;
            const uint8_t * exp_codes = ((pass == 0) ? up_codes_base : gate_codes_base) + d.codes_offset;
            const half * row_scales = reinterpret_cast<const half *>(
                    ((pass == 0) ? up_scales_base : gate_scales_base) +
                    (size_t) eid * ((pass == 0) ? up_scales_stride : gate_scales_stride)) +
                    (size_t) row * (size_t) n_sg;
            const int8_t * lut_base = (pass == 0)
                ? lutvq_select_lut(mode, up_lut_d8, up_lut_d4, up_lut_d2)
                : lutvq_select_lut(mode, gate_lut_d8, gate_lut_d4, gate_lut_d2);
            const uint32_t sg_bytes  = lutvq_sg_code_bytes_runtime(mode);
            const uint32_t lut_bytes = lutvq_lut_bytes_runtime(mode);
            const uint32_t row_off   = (uint32_t) row * (uint32_t) n_sg * sg_bytes;

            float a0 = 0.0f;
            for (int sg = 0; sg < n_sg; ++sg) {
                const int8_t * lut_sg = lut_base + (size_t) sg * (size_t) lut_bytes;
                int32_t w32[8];
                lutvq_decode_sub32_l0_runtime(mode, exp_codes, row_off + (uint32_t) sg * sg_bytes, lut_sg, sub, w32);
                const float eff_rs = __half2float(row_scales[sg]) * LUCE_LUTVQ_EXP27_INV;
                a0 += lutvq_dp4a_reduce8_term(w32, x_q8, ax_s, ar0, n_sg, sg, sub, eff_rs);
            }
            if (sub == 0) {
                if constexpr (GLU_MODE == 1) {
                    if (pass == 0) u0 = a0;
                    else dst[load_do(0)] = ggml_cuda_op_swiglu_ds4_single(a0, u0, glu_limit);
                } else {
                    dst[load_do(0)] = a0;
                }
            }
        }
        return;
    }

    #pragma unroll 1
    for (int pass = 0; pass < 1 + GLU_MODE; ++pass) {
        const luce_lutvq_expert_desc d = (pass == 0) ? up_descs[eid] : gate_descs[eid];
        const uint8_t mode = d.mode;
        const uint8_t * exp_codes = ((pass == 0) ? up_codes_base : gate_codes_base) + d.codes_offset;
        const half * row_scales = reinterpret_cast<const half *>(
                ((pass == 0) ? up_scales_base : gate_scales_base) +
                (size_t) eid * ((pass == 0) ? up_scales_stride : gate_scales_stride)) +
                (size_t) row * (size_t) n_sg;
        const int8_t * lut_base = (pass == 0)
            ? lutvq_select_lut(mode, up_lut_d8, up_lut_d4, up_lut_d2)
            : lutvq_select_lut(mode, gate_lut_d8, gate_lut_d4, gate_lut_d2);
        const uint32_t sg_bytes  = lutvq_sg_code_bytes_runtime(mode);
        const uint32_t lut_bytes = lutvq_lut_bytes_runtime(mode);
        const uint32_t row_off   = (uint32_t) row * (uint32_t) n_sg * sg_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;

        for (int sg = 0; sg < n_sg; ++sg) {
            const int8_t * lut_sg = lut_base + (size_t) sg * (size_t) lut_bytes;
            int32_t w32[8];
            lutvq_decode_sub32_l0_runtime(mode, exp_codes, row_off + (uint32_t) sg * sg_bytes, lut_sg, sub, w32);
            const float eff_rs = __half2float(row_scales[sg]) * LUCE_LUTVQ_EXP27_INV;

            a0 += lutvq_dp4a_reduce8_term(w32, x_q8, ax_s, ar0, n_sg, sg, sub, eff_rs);
            if (k_cnt >= 2) a1 += lutvq_dp4a_reduce8_term(w32, x_q8, ax_s, ar1, n_sg, sg, sub, eff_rs);
            if (k_cnt >= 3) a2 += lutvq_dp4a_reduce8_term(w32, x_q8, ax_s, ar2, n_sg, sg, sub, eff_rs);
            if (k_cnt >= 4) a3 += lutvq_dp4a_reduce8_term(w32, x_q8, ax_s, ar3, n_sg, sg, sub, eff_rs);
            if (k_cnt >= 5) a4 += lutvq_dp4a_reduce8_term(w32, x_q8, ax_s, ar4, n_sg, sg, sub, eff_rs);
            if (k_cnt >= 6) a5 += lutvq_dp4a_reduce8_term(w32, x_q8, ax_s, ar5, n_sg, sg, sub, eff_rs);
        }

        if (sub == 0) {
            auto emit = [&](int k, float val) {
                if constexpr (GLU_MODE == 1) {
                    const int u_slot = r_loc * LUTVQ_GROUP_TILE_K + k;
                    if (pass == 0) {
                        s_u[u_slot] = val;
                    } else {
                        dst[load_do(k)] = ggml_cuda_op_swiglu_ds4_single(val, s_u[u_slot], glu_limit);
                    }
                } else {
                    dst[load_do(k)] = val;
                }
            };
            emit(0, a0);
            if (k_cnt >= 2) emit(1, a1);
            if (k_cnt >= 3) emit(2, a2);
            if (k_cnt >= 4) emit(3, a3);
            if (k_cnt >= 5) emit(4, a4);
            if (k_cnt >= 6) emit(5, a5);
        }
    }
}

// ──────────────────── Phase 2A-RDNA: L0$-Shared Mode-Outer Kernels (RDNA3/RDNA4) ────────────────────

#if LUTVQ_WMMA_DEVICE
// Uniform-SGPR activation supergroup base (ar[k] * n_sg), zero integer division on hot paths.
static __device__ __forceinline__ uint32_t lutvq_act_sg_base(
        const LutVqRouteTile * __restrict__ tp, int k, uint32_t ne11, uint32_t n_sg) {
    const uint32_t tok = (uint32_t) tp->tok[k];
    if (ne11 == 1u) {
        return tok * n_sg;
    }
    const uint32_t sl = (uint32_t) tp->slot[k];
    const uint32_t sm = (sl < ne11) ? sl : (sl % ne11);
    return (tok * ne11 + sm) * n_sg;
}

// Mode-outer 1-sg-per-wave fused Up+Gate helper for singleton tiles (k_cnt == 1 && mu == mg):
// Dedicated 2-accumulator inner loop (zero k>=2 branches, minimal VGPR pressure).
template <int MODE>
static __device__ __forceinline__ void lutvq_glu_1sg_same_k1(
        const LutVqGroupedArgs & args,
        const uint8_t * __restrict__ ecu,
        const uint8_t * __restrict__ ecg,
        const half * __restrict__ rsu_base,
        const half * __restrict__ rsg_base,
        const int8_t * __restrict__ lbu,
        const int8_t * __restrict__ lbg,
        int row, int sub, int sih, bool safe_row, uint32_t b0,
        float & au0, float & ag0) {
    constexpr uint32_t SGB = (uint32_t) LutVqModeTraits<MODE>::SG_BYTES;
    constexpr uint32_t LB  = (uint32_t) LutVqModeTraits<MODE>::LUT_BYTES;
    const uint32_t n_sg = (uint32_t) args.n_sg;
    const uint32_t rs_off = (uint32_t) row * n_sg;
    const uint32_t ro = rs_off * SGB;
    const int8_t * x_q8_sub = args.x_q8 + sub * 32;
    for (uint32_t sg = 0; sg < n_sg; ++sg) {
        const bool safe = safe_row || (sg + 1u < n_sg) || (sub < 7);
        const uint32_t sgo = ro + sg * SGB;
        const uint4 ru = lutvq_load_mode_raw<MODE>(ecu, sgo, safe, sub);
        const uint4 rg = lutvq_load_mode_raw<MODE>(ecg, sgo, safe, sub);
        const uint32_t idx = b0 + sg;
        const int8_t * xp = x_q8_sub + (idx << 8);
        const int4 x0 = lutvq_load_aligned<int4>(xp);
        const int4 x1 = lutvq_load_aligned<int4>(xp + 16);
        const float axs = args.ax_s[idx];
        const float eu = __half2float(rsu_base[rs_off + sg]) * LUCE_LUTVQ_EXP27_INV;
        const float eg = __half2float(rsg_base[rs_off + sg]) * LUCE_LUTVQ_EXP27_INV;
        int32_t w[8];
        lutvq_decode_mode_from_raw<MODE>(ru, lbu + (size_t) sg * LB, sih, w);
        au0 += lutvq_round_term_tw8(__fmul_rn((float) lutvq_dot8_i8(w, x0, x1), __fmul_rn(axs, eu)));
        lutvq_decode_mode_from_raw<MODE>(rg, lbg + (size_t) sg * LB, sih, w);
        ag0 += lutvq_round_term_tw8(__fmul_rn((float) lutvq_dot8_i8(w, x0, x1), __fmul_rn(axs, eg)));
    }
}

// Mode-outer 1-sg-per-wave fused Up+Gate helper when mu == mg && k_cnt in 2..6:
// All 4 rows in a wave32 share one supergroup LUT in L0$, issuing Up and Gate code
// loads back-to-back while reusing one w[8] decode register file so occupancy stays
// at 16 waves/SIMD with zero spills.
template <int MODE>
static __device__ __forceinline__ void lutvq_glu_1sg_same_flat(
        const LutVqGroupedArgs & args,
        const uint8_t * __restrict__ ecu,
        const uint8_t * __restrict__ ecg,
        const half * __restrict__ rsu_base,
        const half * __restrict__ rsg_base,
        const int8_t * __restrict__ lbu,
        const int8_t * __restrict__ lbg,
        int row, int sub, int sih, bool safe_row, int k_cnt,
        uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint32_t b4, uint32_t b5,
        float au[LUTVQ_GROUP_TILE_K], float ag[LUTVQ_GROUP_TILE_K]) {
    constexpr uint32_t SGB = (uint32_t) LutVqModeTraits<MODE>::SG_BYTES;
    constexpr uint32_t LB  = (uint32_t) LutVqModeTraits<MODE>::LUT_BYTES;
    const uint32_t n_sg = (uint32_t) args.n_sg;
    const uint32_t rs_off = (uint32_t) row * n_sg;
    const uint32_t ro = rs_off * SGB;
    const int8_t * x_q8_sub = args.x_q8 + sub * 32;
    for (uint32_t sg = 0; sg < n_sg; ++sg) {
        const bool safe = safe_row || (sg + 1u < n_sg) || (sub < 7);
        const uint32_t sgo = ro + sg * SGB;
        const uint4 ru = lutvq_load_mode_raw<MODE>(ecu, sgo, safe, sub);
        const uint4 rg = lutvq_load_mode_raw<MODE>(ecg, sgo, safe, sub);
        int32_t w[8];
        {
            const float eu = __half2float(rsu_base[rs_off + sg]) * LUCE_LUTVQ_EXP27_INV;
            lutvq_decode_mode_from_raw<MODE>(ru, lbu + (size_t) sg * LB, sih, w);
            auto step_u = [&](uint32_t b, float & acc) {
                const uint32_t idx = b + sg;
                const int8_t * xp = x_q8_sub + (idx << 8);
                const int4 x0 = lutvq_load_aligned<int4>(xp);
                const int4 x1 = lutvq_load_aligned<int4>(xp + 16);
                acc += lutvq_round_term_tw8(__fmul_rn((float) lutvq_dot8_i8(w, x0, x1), __fmul_rn(args.ax_s[idx], eu)));
            };
            step_u(b0, au[0]);
            step_u(b1, au[1]);
            if (k_cnt >= 3) step_u(b2, au[2]);
            if (k_cnt >= 4) step_u(b3, au[3]);
            if (k_cnt >= 5) step_u(b4, au[4]);
            if (k_cnt >= 6) step_u(b5, au[5]);
        }
        {
            const float eg = __half2float(rsg_base[rs_off + sg]) * LUCE_LUTVQ_EXP27_INV;
            lutvq_decode_mode_from_raw<MODE>(rg, lbg + (size_t) sg * LB, sih, w);
            auto step_g = [&](uint32_t b, float & acc) {
                const uint32_t idx = b + sg;
                const int8_t * xp = x_q8_sub + (idx << 8);
                const int4 x0 = lutvq_load_aligned<int4>(xp);
                const int4 x1 = lutvq_load_aligned<int4>(xp + 16);
                acc += lutvq_round_term_tw8(__fmul_rn((float) lutvq_dot8_i8(w, x0, x1), __fmul_rn(args.ax_s[idx], eg)));
            };
            step_g(b0, ag[0]);
            step_g(b1, ag[1]);
            if (k_cnt >= 3) step_g(b2, ag[2]);
            if (k_cnt >= 4) step_g(b3, ag[3]);
            if (k_cnt >= 5) step_g(b4, ag[4]);
            if (k_cnt >= 6) step_g(b5, ag[5]);
        }
    }
}

// Mode-outer 1-sg-per-wave single-matrix projection helper for mu != mg across ALL k_cnt in 1..6:
// Precomputed uint32_t activation bases eliminate all per-supergroup divisions and global tile loads.
template <int MODE>
static __device__ __forceinline__ void lutvq_glu_1sg_proj_flat(
        const LutVqGroupedArgs & args,
        const uint8_t * __restrict__ ec,
        const half * __restrict__ rs_base,
        const int8_t * __restrict__ lb,
        int row, int sub, int sih, bool safe_row, int k_cnt,
        uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint32_t b4, uint32_t b5,
        float a[LUTVQ_GROUP_TILE_K]) {
    constexpr uint32_t SGB = (uint32_t) LutVqModeTraits<MODE>::SG_BYTES;
    constexpr uint32_t LB  = (uint32_t) LutVqModeTraits<MODE>::LUT_BYTES;
    const uint32_t n_sg = (uint32_t) args.n_sg;
    const uint32_t rs_off = (uint32_t) row * n_sg;
    const uint32_t ro = rs_off * SGB;
    const int8_t * x_q8_sub = args.x_q8 + sub * 32;
    for (uint32_t sg = 0; sg < n_sg; ++sg) {
        const bool safe = safe_row || (sg + 1u < n_sg) || (sub < 7);
        const uint4 raw = lutvq_load_mode_raw<MODE>(ec, ro + sg * SGB, safe, sub);
        const float es = __half2float(rs_base[rs_off + sg]) * LUCE_LUTVQ_EXP27_INV;
        int32_t w[8];
        lutvq_decode_mode_from_raw<MODE>(raw, lb + (size_t) sg * LB, sih, w);
        auto step_k = [&](uint32_t b, float & acc) {
            const uint32_t idx = b + sg;
            const int8_t * xp = x_q8_sub + (idx << 8);
            const int4 x0 = lutvq_load_aligned<int4>(xp);
            const int4 x1 = lutvq_load_aligned<int4>(xp + 16);
            const float axs = args.ax_s[idx];
            acc += lutvq_round_term_tw8(__fmul_rn((float) lutvq_dot8_i8(w, x0, x1), __fmul_rn(axs, es)));
        };
        step_k(b0, a[0]);
        if (k_cnt >= 2) step_k(b1, a[1]);
        if (k_cnt >= 3) step_k(b2, a[2]);
        if (k_cnt >= 4) step_k(b3, a[3]);
        if (k_cnt >= 5) step_k(b4, a[4]);
        if (k_cnt >= 6) step_k(b5, a[5]);
    }
}

// Mode-outer 2-row-per-8-lane Down helper for singleton tiles (k_cnt == 1):
// Dedicated 2-accumulator loop with zero k>=2 branches and zero idiv.
template <int MODE>
static __device__ __forceinline__ void lutvq_down_1sg_2rows_k1(
        const LutVqGroupedArgs & args,
        const uint8_t * __restrict__ ec,
        const half * __restrict__ rs0,
        const int8_t * __restrict__ lb,
        int row0, int sub, int sih, bool has_r1, bool safe_r1, uint32_t b0,
        float & a0, float & a1) {
    constexpr uint32_t SGB = (uint32_t) LutVqModeTraits<MODE>::SG_BYTES;
    constexpr uint32_t LB  = (uint32_t) LutVqModeTraits<MODE>::LUT_BYTES;
    const uint32_t n_sg = (uint32_t) args.n_sg;
    const uint32_t rstr = n_sg * SGB;
    const uint32_t ro0 = (uint32_t) row0 * rstr;
    const uint32_t ro1 = ro0 + rstr;
    const half * rs1 = rs0 + n_sg;
    const int8_t * x_q8_sub = args.x_q8 + sub * 32;
    for (uint32_t sg = 0; sg < n_sg; ++sg) {
        const bool tail_safe = (sg + 1u < n_sg) || (sub < 7);
        const uint4 r0 = lutvq_load_mode_raw<MODE>(ec, ro0 + sg * SGB, has_r1 || tail_safe, sub);
        const uint4 r1 = has_r1 ? lutvq_load_mode_raw<MODE>(ec, ro1 + sg * SGB, safe_r1 || tail_safe, sub)
                                : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t idx = b0 + sg;
        const int8_t * xp = x_q8_sub + (idx << 8);
        const int4 x0 = lutvq_load_aligned<int4>(xp);
        const int4 x1 = lutvq_load_aligned<int4>(xp + 16);
        const float axs = args.ax_s[idx];
        const float e0 = __half2float(rs0[sg]) * LUCE_LUTVQ_EXP27_INV;
        const float e1 = has_r1 ? (__half2float(rs1[sg]) * LUCE_LUTVQ_EXP27_INV) : 0.0f;
        const int8_t * lsg = lb + (size_t) sg * LB;
        int32_t w0[8], w1[8];
        lutvq_decode_mode_from_raw<MODE>(r0, lsg, sih, w0);
        if (has_r1) lutvq_decode_mode_from_raw<MODE>(r1, lsg, sih, w1);
        a0 += lutvq_round_term_tw8(__fmul_rn((float) lutvq_dot8_i8(w0, x0, x1), __fmul_rn(axs, e0)));
        if (has_r1) a1 += lutvq_round_term_tw8(__fmul_rn((float) lutvq_dot8_i8(w1, x0, x1), __fmul_rn(axs, e1)));
    }
}

// Mode-outer 2-row-per-8-lane Down helper for grouped tiles (k_cnt in 2..6):
// Zero integer division inside the supergroup loop, back-to-back row0+row1 loads.
template <int MODE>
static __device__ __forceinline__ void lutvq_down_1sg_2rows_flat(
        const LutVqGroupedArgs & args,
        const uint8_t * __restrict__ ec,
        const half * __restrict__ rs0,
        const int8_t * __restrict__ lb,
        int row0, int sub, int sih, bool has_r1, bool safe_r1, int k_cnt,
        uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint32_t b4, uint32_t b5,
        float a0[LUTVQ_GROUP_TILE_K], float a1[LUTVQ_GROUP_TILE_K]) {
    constexpr uint32_t SGB = (uint32_t) LutVqModeTraits<MODE>::SG_BYTES;
    constexpr uint32_t LB  = (uint32_t) LutVqModeTraits<MODE>::LUT_BYTES;
    const uint32_t n_sg = (uint32_t) args.n_sg;
    const uint32_t rstr = n_sg * SGB;
    const uint32_t ro0 = (uint32_t) row0 * rstr;
    const uint32_t ro1 = ro0 + rstr;
    const half * rs1 = rs0 + n_sg;
    const int8_t * x_q8_sub = args.x_q8 + sub * 32;
    for (uint32_t sg = 0; sg < n_sg; ++sg) {
        const bool tail_safe = (sg + 1u < n_sg) || (sub < 7);
        const uint4 r0 = lutvq_load_mode_raw<MODE>(ec, ro0 + sg * SGB, has_r1 || tail_safe, sub);
        const uint4 r1 = has_r1 ? lutvq_load_mode_raw<MODE>(ec, ro1 + sg * SGB, safe_r1 || tail_safe, sub)
                                : make_uint4(0u, 0u, 0u, 0u);
        const float e0 = __half2float(rs0[sg]) * LUCE_LUTVQ_EXP27_INV;
        const float e1 = has_r1 ? (__half2float(rs1[sg]) * LUCE_LUTVQ_EXP27_INV) : 0.0f;
        const int8_t * lsg = lb + (size_t) sg * LB;
        int32_t w0[8], w1[8];
        lutvq_decode_mode_from_raw<MODE>(r0, lsg, sih, w0);
        if (has_r1) lutvq_decode_mode_from_raw<MODE>(r1, lsg, sih, w1);
        auto step_k = [&](uint32_t b, float & acc0, float & acc1) {
            const uint32_t idx = b + sg;
            const int8_t * xp = x_q8_sub + (idx << 8);
            const int4 x0 = lutvq_load_aligned<int4>(xp);
            const int4 x1 = lutvq_load_aligned<int4>(xp + 16);
            const float axs = args.ax_s[idx];
            acc0 += lutvq_round_term_tw8(__fmul_rn((float) lutvq_dot8_i8(w0, x0, x1), __fmul_rn(axs, e0)));
            if (has_r1) acc1 += lutvq_round_term_tw8(__fmul_rn((float) lutvq_dot8_i8(w1, x0, x1), __fmul_rn(axs, e1)));
        };
        step_k(b0, a0[0], a1[0]);
        step_k(b1, a0[1], a1[1]);
        if (k_cnt >= 3) step_k(b2, a0[2], a1[2]);
        if (k_cnt >= 4) step_k(b3, a0[3], a1[3]);
        if (k_cnt >= 5) step_k(b4, a0[4], a1[4]);
        if (k_cnt >= 6) step_k(b5, a0[5], a1[5]);
    }
}
#endif

#if defined(GGML_USE_HIP)
// RDNA3/4 L0$-shared mode-outer fused Up+Gate+SwiGLU kernel:
// 16 rows/block (4 wave32s, 1 row per 8-lane sub-group), 0 LDS, 0 spills,
// 16 waves/SIMD max occupancy, dedicated k_cnt==1 fast path + 1-pass mu==mg
// across k_cnt=2..6 + flat-unrolled 2-pass for mu!=mg, 0-ULP exact.
// Grid: (ceil(out / 16), max_tiles, 1), Block: 128.
__launch_bounds__(LUTVQ_L0_THREADS, 8)
__global__ void lutvq_moe_1sg_glu_kernel(const LutVqGroupedArgs args) {
#if LUTVQ_WMMA_DEVICE
    if ((int) blockIdx.y >= *args.n_tiles) return;

    const int tid   = (int) threadIdx.x;
    const int r_loc = tid >> 3;
    const int sub   = tid & 7;
    const int sih   = sub & 3;
    const int row   = (int) blockIdx.x * LUTVQ_L0_ROWS + r_loc;
    if (row >= args.out) return;

    const LutVqRouteTile * tp = &args.tiles[blockIdx.y];
    const int32_t eid   = tp->eid;
    const int     k_cnt = (int) tp->count;

    auto load_do = [&](int k) -> int64_t {
        return (int64_t) tp->tok[k] * args.dst_s2 + (int64_t) tp->slot[k] * args.dst_s1 + (int64_t) row;
    };

    if (eid < 0) {
        if (sub == 0) {
            #pragma unroll
            for (int k = 0; k < LUTVQ_GROUP_TILE_K; ++k) {
                if (k < k_cnt) args.dst[load_do(k)] = 0.0f;
            }
        }
        return;
    }

    const luce_lutvq_expert_desc du = args.up_descs[eid];
    const luce_lutvq_expert_desc dg = args.gate_descs[eid];
    const uint8_t mu = du.mode;
    const uint8_t mg = dg.mode;
    const uint8_t * ecu = args.up_codes_base + du.codes_offset;
    const uint8_t * ecg = args.gate_codes_base + dg.codes_offset;
    const int n_sg = args.n_sg;
    const uint32_t ne11_u = (uint32_t) args.ne11;
    const uint32_t n_sg_u = (uint32_t) n_sg;
    const half * rsu = reinterpret_cast<const half *>(args.up_scales_base + (size_t) eid * args.up_scales_stride);
    const half * rsg = reinterpret_cast<const half *>(args.gate_scales_base + (size_t) eid * args.gate_scales_stride);
    const int8_t * lbu = lutvq_select_lut(mu, args.up_lut_d8, args.up_lut_d4, args.up_lut_d2);
    const int8_t * lbg = lutvq_select_lut(mg, args.gate_lut_d8, args.gate_lut_d4, args.gate_lut_d2);
    const bool safe_row = (row + 1 < args.out);

    const uint32_t b0 = lutvq_act_sg_base(tp, 0, ne11_u, n_sg_u);

    if (k_cnt == 1 && mu == mg) {
        float au0 = 0.0f, ag0 = 0.0f;
        switch (mu) {
            case 1: lutvq_glu_1sg_same_k1<1>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, b0, au0, ag0); break;
            case 2: lutvq_glu_1sg_same_k1<2>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, b0, au0, ag0); break;
            case 3: lutvq_glu_1sg_same_k1<3>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, b0, au0, ag0); break;
            case 4: lutvq_glu_1sg_same_k1<4>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, b0, au0, ag0); break;
            case 5: lutvq_glu_1sg_same_k1<5>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, b0, au0, ag0); break;
            case 6: lutvq_glu_1sg_same_k1<6>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, b0, au0, ag0); break;
            case 7: lutvq_glu_1sg_same_k1<7>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, b0, au0, ag0); break;
            case 8: lutvq_glu_1sg_same_k1<8>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, b0, au0, ag0); break;
            default: lutvq_glu_1sg_same_k1<0>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, b0, au0, ag0); break;
        }
        if (sub == 0) {
            args.dst[load_do(0)] = ggml_cuda_op_swiglu_ds4_single(ag0, au0, args.glu_limit);
        }
        return;
    }

    const uint32_t b1 = (k_cnt >= 2) ? lutvq_act_sg_base(tp, 1, ne11_u, n_sg_u) : 0u;
    const uint32_t b2 = (k_cnt >= 3) ? lutvq_act_sg_base(tp, 2, ne11_u, n_sg_u) : 0u;
    const uint32_t b3 = (k_cnt >= 4) ? lutvq_act_sg_base(tp, 3, ne11_u, n_sg_u) : 0u;
    const uint32_t b4 = (k_cnt >= 5) ? lutvq_act_sg_base(tp, 4, ne11_u, n_sg_u) : 0u;
    const uint32_t b5 = (k_cnt >= 6) ? lutvq_act_sg_base(tp, 5, ne11_u, n_sg_u) : 0u;

    float au[LUTVQ_GROUP_TILE_K] = { 0.0f };
    float ag[LUTVQ_GROUP_TILE_K] = { 0.0f };

    if (mu == mg) {
        switch (mu) {
            case 1: lutvq_glu_1sg_same_flat<1>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, au, ag); break;
            case 2: lutvq_glu_1sg_same_flat<2>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, au, ag); break;
            case 3: lutvq_glu_1sg_same_flat<3>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, au, ag); break;
            case 4: lutvq_glu_1sg_same_flat<4>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, au, ag); break;
            case 5: lutvq_glu_1sg_same_flat<5>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, au, ag); break;
            case 6: lutvq_glu_1sg_same_flat<6>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, au, ag); break;
            case 7: lutvq_glu_1sg_same_flat<7>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, au, ag); break;
            case 8: lutvq_glu_1sg_same_flat<8>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, au, ag); break;
            default: lutvq_glu_1sg_same_flat<0>(args, ecu, ecg, rsu, rsg, lbu, lbg, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, au, ag); break;
        }
    } else {
        #pragma nounroll
        for (int pass = 0; pass < 2; ++pass) {
            const uint8_t   m  = (pass == 0) ? mu  : mg;
            const uint8_t * ec = (pass == 0) ? ecu : ecg;
            const half    * rs = (pass == 0) ? rsu : rsg;
            const int8_t  * lb = (pass == 0) ? lbu : lbg;
            float * a = (pass == 0) ? au : ag;
            switch (m) {
                case 1: lutvq_glu_1sg_proj_flat<1>(args, ec, rs, lb, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, a); break;
                case 2: lutvq_glu_1sg_proj_flat<2>(args, ec, rs, lb, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, a); break;
                case 3: lutvq_glu_1sg_proj_flat<3>(args, ec, rs, lb, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, a); break;
                case 4: lutvq_glu_1sg_proj_flat<4>(args, ec, rs, lb, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, a); break;
                case 5: lutvq_glu_1sg_proj_flat<5>(args, ec, rs, lb, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, a); break;
                case 6: lutvq_glu_1sg_proj_flat<6>(args, ec, rs, lb, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, a); break;
                case 7: lutvq_glu_1sg_proj_flat<7>(args, ec, rs, lb, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, a); break;
                case 8: lutvq_glu_1sg_proj_flat<8>(args, ec, rs, lb, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, a); break;
                default: lutvq_glu_1sg_proj_flat<0>(args, ec, rs, lb, row, sub, sih, safe_row, k_cnt, b0, b1, b2, b3, b4, b5, a); break;
            }
        }
    }

    if (sub == 0) {
        args.dst[load_do(0)] = ggml_cuda_op_swiglu_ds4_single(ag[0], au[0], args.glu_limit);
        if (k_cnt >= 2) args.dst[load_do(1)] = ggml_cuda_op_swiglu_ds4_single(ag[1], au[1], args.glu_limit);
        if (k_cnt >= 3) args.dst[load_do(2)] = ggml_cuda_op_swiglu_ds4_single(ag[2], au[2], args.glu_limit);
        if (k_cnt >= 4) args.dst[load_do(3)] = ggml_cuda_op_swiglu_ds4_single(ag[3], au[3], args.glu_limit);
        if (k_cnt >= 5) args.dst[load_do(4)] = ggml_cuda_op_swiglu_ds4_single(ag[4], au[4], args.glu_limit);
        if (k_cnt >= 6) args.dst[load_do(5)] = ggml_cuda_op_swiglu_ds4_single(ag[5], au[5], args.glu_limit);
    }
#else
    GGML_UNUSED_VARS(args);
#endif
}

// RDNA3/4 2-row-per-8-lane Down kernel:
// 32 rows/block (4 wave32s, 2 back-to-back rows per 8-lane sub-group), 0 spills, 0 LDS,
// 16 waves/SIMD max occupancy, dedicated k_cnt==1 fast path + flat-unrolled k_cnt=2..6.
// Grid: (ceil(out / 32), max_tiles, 1), Block: 128.
__launch_bounds__(LUTVQ_L0_THREADS, 8)
__global__ void lutvq_moe_1sg_2row_down_kernel(const LutVqGroupedArgs args) {
#if LUTVQ_WMMA_DEVICE
    if ((int) blockIdx.y >= *args.n_tiles) return;

    const int tid   = (int) threadIdx.x;
    const int r_loc = tid >> 3;
    const int sub   = tid & 7;
    const int sih   = sub & 3;
    const int row0  = (int) blockIdx.x * (LUTVQ_L0_ROWS * 2) + r_loc * 2;
    const int row1  = row0 + 1;
    if (row0 >= args.out) return;

    const LutVqRouteTile * tp = &args.tiles[blockIdx.y];
    const int32_t eid   = tp->eid;
    const int     k_cnt = (int) tp->count;
    const bool has_r1   = (row1 < args.out);
    const bool safe_r1  = (row1 + 1 < args.out);

    auto load_base_do = [&](int k) -> int64_t {
        return (int64_t) tp->tok[k] * args.dst_s2 + (int64_t) tp->slot[k] * args.dst_s1;
    };

    if (eid < 0) {
        if (sub == 0) {
            #pragma unroll
            for (int k = 0; k < LUTVQ_GROUP_TILE_K; ++k) {
                if (k < k_cnt) {
                    const int64_t bdo = load_base_do(k);
                    args.dst[bdo + row0] = 0.0f;
                    if (has_r1) args.dst[bdo + row1] = 0.0f;
                }
            }
        }
        return;
    }

    const luce_lutvq_expert_desc d = args.up_descs[eid];
    const uint8_t mode = d.mode;
    const uint8_t * ec = args.up_codes_base + d.codes_offset;
    const int n_sg = args.n_sg;
    const uint32_t ne11_u = (uint32_t) args.ne11;
    const uint32_t n_sg_u = (uint32_t) n_sg;
    const half * rs0 = reinterpret_cast<const half *>(args.up_scales_base + (size_t) eid * args.up_scales_stride) +
                       (size_t) row0 * (size_t) n_sg;
    const int8_t * lb = lutvq_select_lut(mode, args.up_lut_d8, args.up_lut_d4, args.up_lut_d2);

    const uint32_t b0 = lutvq_act_sg_base(tp, 0, ne11_u, n_sg_u);

    if (k_cnt == 1) {
        float a0 = 0.0f, a1 = 0.0f;
        switch (mode) {
            case 1: lutvq_down_1sg_2rows_k1<1>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, b0, a0, a1); break;
            case 2: lutvq_down_1sg_2rows_k1<2>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, b0, a0, a1); break;
            case 3: lutvq_down_1sg_2rows_k1<3>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, b0, a0, a1); break;
            case 4: lutvq_down_1sg_2rows_k1<4>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, b0, a0, a1); break;
            case 5: lutvq_down_1sg_2rows_k1<5>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, b0, a0, a1); break;
            case 6: lutvq_down_1sg_2rows_k1<6>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, b0, a0, a1); break;
            case 7: lutvq_down_1sg_2rows_k1<7>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, b0, a0, a1); break;
            case 8: lutvq_down_1sg_2rows_k1<8>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, b0, a0, a1); break;
            default: lutvq_down_1sg_2rows_k1<0>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, b0, a0, a1); break;
        }
        if (sub == 0) {
            const int64_t bdo = load_base_do(0);
            args.dst[bdo + row0] = a0;
            if (has_r1) args.dst[bdo + row1] = a1;
        }
        return;
    }

    const uint32_t b1 = lutvq_act_sg_base(tp, 1, ne11_u, n_sg_u);
    const uint32_t b2 = (k_cnt >= 3) ? lutvq_act_sg_base(tp, 2, ne11_u, n_sg_u) : 0u;
    const uint32_t b3 = (k_cnt >= 4) ? lutvq_act_sg_base(tp, 3, ne11_u, n_sg_u) : 0u;
    const uint32_t b4 = (k_cnt >= 5) ? lutvq_act_sg_base(tp, 4, ne11_u, n_sg_u) : 0u;
    const uint32_t b5 = (k_cnt >= 6) ? lutvq_act_sg_base(tp, 5, ne11_u, n_sg_u) : 0u;

    float a0[LUTVQ_GROUP_TILE_K] = { 0.0f };
    float a1[LUTVQ_GROUP_TILE_K] = { 0.0f };
    switch (mode) {
        case 1: lutvq_down_1sg_2rows_flat<1>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, k_cnt, b0, b1, b2, b3, b4, b5, a0, a1); break;
        case 2: lutvq_down_1sg_2rows_flat<2>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, k_cnt, b0, b1, b2, b3, b4, b5, a0, a1); break;
        case 3: lutvq_down_1sg_2rows_flat<3>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, k_cnt, b0, b1, b2, b3, b4, b5, a0, a1); break;
        case 4: lutvq_down_1sg_2rows_flat<4>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, k_cnt, b0, b1, b2, b3, b4, b5, a0, a1); break;
        case 5: lutvq_down_1sg_2rows_flat<5>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, k_cnt, b0, b1, b2, b3, b4, b5, a0, a1); break;
        case 6: lutvq_down_1sg_2rows_flat<6>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, k_cnt, b0, b1, b2, b3, b4, b5, a0, a1); break;
        case 7: lutvq_down_1sg_2rows_flat<7>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, k_cnt, b0, b1, b2, b3, b4, b5, a0, a1); break;
        case 8: lutvq_down_1sg_2rows_flat<8>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, k_cnt, b0, b1, b2, b3, b4, b5, a0, a1); break;
        default: lutvq_down_1sg_2rows_flat<0>(args, ec, rs0, lb, row0, sub, sih, has_r1, safe_r1, k_cnt, b0, b1, b2, b3, b4, b5, a0, a1); break;
    }

    if (sub == 0) {
        auto emit_k = [&](int k, float v0, float v1) {
            const int64_t bdo = load_base_do(k);
            args.dst[bdo + row0] = v0;
            if (has_r1) args.dst[bdo + row1] = v1;
        };
        emit_k(0, a0[0], a1[0]);
        emit_k(1, a0[1], a1[1]);
        if (k_cnt >= 3) emit_k(2, a0[2], a1[2]);
        if (k_cnt >= 4) emit_k(3, a0[3], a1[3]);
        if (k_cnt >= 5) emit_k(4, a0[4], a1[4]);
        if (k_cnt >= 6) emit_k(5, a0[5], a1[5]);
    }
#else
    GGML_UNUSED_VARS(args);
#endif
}
#endif // defined(GGML_USE_HIP)

// ──────────────────── Phase 2B: RDNA3/4 Fused INT8 WMMA Prefill (n_tokens >= 32) ────────────────────

constexpr int kWmmaBM      = 128;
constexpr int kWmmaBK      = 128;
constexpr int kWmmaI8Lds   = kWmmaBK + 16; // 144 bytes (16-byte aligned, bank-conflict-free)
constexpr int kWmmaThreads = 256; // 8 wave32s: 4-lane/row coalesced half-supergroup decode (zero carry)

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

// Gather rotated INT8 activations (16B/work-item) and per-supergroup scales into
// expert-sorted layout (64-bit grid-stride bounded for HIP; half the DRAM traffic
// of FP16 gather, zero extra scale launch).
__global__ void lutvq_wmma_gather_q8(
        const int8_t * __restrict__ x_q8,
        const float * __restrict__ ax_s,
        const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ expert_bounds,
        int n_experts,
        int8_t * __restrict__ x_sorted,
        float * __restrict__ ax_s_sorted,
        int64_t n_routes,
        int k,
        int n_sg) {
    const int64_t n_valid   = min(n_routes, (int64_t) expert_bounds[n_experts]);
    const int64_t total_vec = (n_valid * (int64_t) k) / 16;
    const int64_t stride    = (int64_t) gridDim.x * (int64_t) blockDim.x;
    for (int64_t vec = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
         vec < total_vec;
         vec += stride) {
        const int64_t i = vec * 16;
        const int64_t r = i / k;
        const int c = (int) (i % k);
        const int64_t src_r = (int64_t) ids_src1[r];
        const uint4 v = lutvq_load_aligned<uint4>(x_q8 + src_r * k + c);
        lutvq_store_aligned<uint4>(x_sorted + r * k + c, v);
        if ((c & 255) == 0) {
            const int sg = c >> 8;
            ax_s_sorted[r * (int64_t) n_sg + sg] = ax_s[src_r * (int64_t) n_sg + sg];
        }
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
using lutvq_v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;
#if defined(RDNA4)
using lutvq_wmma_i8_frag_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;

__device__ __forceinline__ lutvq_wmma_i8_frag_t lutvq_wmma_i8_frag(const int8_t * p, int hi) {
    return lutvq_load_aligned<lutvq_wmma_i8_frag_t>(p + 8 * hi);
}
#define LUTVQ_WMMA_I8_MMA(a, b, c) __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, (a), true, (b), (c), false)
#define LUTVQ_WMMA_C_ROW(e, hi) (8 * (hi) + (e))
#else
using lutvq_wmma_i8_frag_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;

__device__ __forceinline__ lutvq_wmma_i8_frag_t lutvq_wmma_i8_frag(const int8_t * p, int /*hi*/) {
    return lutvq_load_aligned<lutvq_wmma_i8_frag_t>(p);
}
#define LUTVQ_WMMA_I8_MMA(a, b, c) __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, (a), true, (b), (c), false)
#define LUTVQ_WMMA_C_ROW(e, hi) (2 * (e) + (hi))
#endif

// Compile-time MODE L0-cached coalesced INT8 WMMA accumulation loop (ROT Q8 + TW=8 exact!):
//   - 8 wave32s (kWmmaThreads=256) covering kWmmaBM=128 rows x BN routes.
//   - kWmmaBK=128 (2 half-supergroups/sg): 4 contiguous lanes/row decode each 128-weight
//     trellis half via `lutvq_decode_sub32_l0_w8` (zero carry, 2 unrolled row stripes for MLP,
//     LDS: 20.8 KiB BN=16 -> 3 WGs/WGP, 23.1 KiB BN=32 / 27.8 KiB BN=64 -> 2 WGs/WGP).
//   - Exact int32 dot product per 256-supergroup rescaled once by (ax_s * eff_rs),
//     matching decode/verify dp4a bit-for-bit (0 ULP!).
template <int BN, int MODE>
static __device__ __forceinline__ void lutvq_wmma_accum_mode(
        const uint8_t * __restrict__ exp_codes,
        const half * __restrict__ exp_scales,
        const int8_t * __restrict__ lut,
        const int8_t * __restrict__ x_sorted,
        const float * __restrict__ ax_s_sorted,
        int m0,
        int r0,
        int r_end,
        int n_sg,
        int k,
        const bool frag_live[(BN == 16) ? 1 : (BN / 32)],
        int8_t * __restrict__ s_w,
        int8_t * __restrict__ s_x,
        float * __restrict__ s_ws,
        float * __restrict__ s_xs,
        lutvq_v8f acc[(BN == 16) ? 1 : 2][(BN == 16) ? 1 : (BN / 32)],
        int tid,
        int wm,
        int wn,
        int sub,
        int hl) {
    constexpr int kMF = (BN == 16) ? 1 : 2;
    constexpr int kNF = (BN == 16) ? 1 : (BN / 32);
    constexpr uint32_t sg_bytes  = (uint32_t) LutVqModeTraits<MODE>::SG_BYTES;
    constexpr uint32_t lut_bytes = (uint32_t) LutVqModeTraits<MODE>::LUT_BYTES;

    const uint32_t row_stride = (uint32_t) n_sg * sg_bytes;
    const int d_row = tid >> 2;       // 0..63 (8 rows/wave32, 4 contiguous lanes/row)
    const int d_sih = tid & 3;        // 0..3
    const int dst_col = d_sih * 32;
    const int x_row0 = tid >> 3;      // 0..31
    const int x_col  = (tid & 7) * 16; // 0..112 (8 contiguous 16B loads = 128B/row)

    for (int sg = 0; sg < n_sg; ++sg) {
        const int8_t * lut_sg = lut + (size_t) sg * (size_t) lut_bytes;
        if (tid < kWmmaBM) {
            s_ws[tid] = __half2float(exp_scales[(size_t) (m0 + tid) * (size_t) n_sg + sg]) * LUCE_LUTVQ_EXP27_INV;
        }
        if (tid < BN) {
            s_xs[tid] = (r0 + tid < r_end) ? ax_s_sorted[(int64_t) (r0 + tid) * (int64_t) n_sg + sg] : 0.0f;
        }
        lutvq_v8i sg_acc[kMF][kNF] = {};

        #pragma unroll
        for (int sub_k = 0; sub_k < 2; ++sub_k) {
            const int d_sub = sub_k * 4 + d_sih;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int loc_row = r * 64 + d_row;
                const uint32_t sg_off = (uint32_t) (m0 + loc_row) * row_stride + (uint32_t) sg * sg_bytes;
                int32_t w32[8];
                lutvq_decode_sub32_l0_w8<MODE>(exp_codes, sg_off, lut_sg, d_sub, w32);
                int8_t * dst_w = s_w + loc_row * kWmmaI8Lds + dst_col;
                lutvq_store_aligned<uint4>(dst_w,      make_uint4((uint32_t) w32[0], (uint32_t) w32[1], (uint32_t) w32[2], (uint32_t) w32[3]));
                lutvq_store_aligned<uint4>(dst_w + 16, make_uint4((uint32_t) w32[4], (uint32_t) w32[5], (uint32_t) w32[6], (uint32_t) w32[7]));
            }
            #pragma unroll
            for (int xr = x_row0; xr < BN; xr += 32) {
                const uint4 xv = (r0 + xr < r_end)
                    ? lutvq_load_aligned<uint4>(x_sorted + (int64_t) (r0 + xr) * k + sg * 256 + sub_k * 128 + x_col)
                    : make_uint4(0u, 0u, 0u, 0u);
                lutvq_store_aligned<uint4>(s_x + xr * kWmmaI8Lds + x_col, xv);
            }
            __syncthreads();

            #pragma unroll 4
            for (int ks = 0; ks < kWmmaBK; ks += 16) {
                lutvq_wmma_i8_frag_t a[kMF], b[kNF];
                #pragma unroll
                for (int i = 0; i < kMF; ++i) {
                    a[i] = lutvq_wmma_i8_frag(&s_w[(wm + i * 16 + sub) * kWmmaI8Lds + ks], hl);
                }
                #pragma unroll
                for (int j = 0; j < kNF; ++j) {
                    if (frag_live[j]) {
                        b[j] = lutvq_wmma_i8_frag(&s_x[(wn + j * 16 + sub) * kWmmaI8Lds + ks], hl);
                    }
                }
                #pragma unroll
                for (int i = 0; i < kMF; ++i) {
                    #pragma unroll
                    for (int j = 0; j < kNF; ++j) {
                        if (frag_live[j]) {
                            sg_acc[i][j] = LUTVQ_WMMA_I8_MMA(a[i], b[j], sg_acc[i][j]);
                        }
                    }
                }
            }

            if (sub_k == 1) {
                #pragma unroll
                for (int j = 0; j < kNF; ++j) {
                    if (!frag_live[j]) continue;
                    const float xs = s_xs[wn + j * 16 + sub];
                    #pragma unroll
                    for (int i = 0; i < kMF; ++i) {
                        #pragma unroll
                        for (int v = 0; v < 8; ++v) {
                            const int m_loc = wm + i * 16 + LUTVQ_WMMA_C_ROW(v, hl);
                            acc[i][j][v] += lutvq_round_term_tw8(
                                    __fmul_rn((float) sg_acc[i][j][v], __fmul_rn(xs, s_ws[m_loc])));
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
        const int8_t * __restrict__ x_sorted,
        const float * __restrict__ ax_s_sorted,
        int m0,
        int r0,
        int r_end,
        int n_sg,
        int k,
        const bool frag_live[(BN == 16) ? 1 : (BN / 32)],
        int8_t * __restrict__ s_w,
        int8_t * __restrict__ s_x,
        float * __restrict__ s_ws,
        float * __restrict__ s_xs,
        lutvq_v8f acc[(BN == 16) ? 1 : 2][(BN == 16) ? 1 : (BN / 32)],
        int tid,
        int wm,
        int wn,
        int sub,
        int hl) {
    switch (mode) {
        case 1: lutvq_wmma_accum_mode<BN, 1>(exp_codes, exp_scales, lut, x_sorted, ax_s_sorted, m0, r0, r_end, n_sg, k, frag_live, s_w, s_x, s_ws, s_xs, acc, tid, wm, wn, sub, hl); break;
        case 2: lutvq_wmma_accum_mode<BN, 2>(exp_codes, exp_scales, lut, x_sorted, ax_s_sorted, m0, r0, r_end, n_sg, k, frag_live, s_w, s_x, s_ws, s_xs, acc, tid, wm, wn, sub, hl); break;
        case 3: lutvq_wmma_accum_mode<BN, 3>(exp_codes, exp_scales, lut, x_sorted, ax_s_sorted, m0, r0, r_end, n_sg, k, frag_live, s_w, s_x, s_ws, s_xs, acc, tid, wm, wn, sub, hl); break;
        case 4: lutvq_wmma_accum_mode<BN, 4>(exp_codes, exp_scales, lut, x_sorted, ax_s_sorted, m0, r0, r_end, n_sg, k, frag_live, s_w, s_x, s_ws, s_xs, acc, tid, wm, wn, sub, hl); break;
        case 5: lutvq_wmma_accum_mode<BN, 5>(exp_codes, exp_scales, lut, x_sorted, ax_s_sorted, m0, r0, r_end, n_sg, k, frag_live, s_w, s_x, s_ws, s_xs, acc, tid, wm, wn, sub, hl); break;
        case 6: lutvq_wmma_accum_mode<BN, 6>(exp_codes, exp_scales, lut, x_sorted, ax_s_sorted, m0, r0, r_end, n_sg, k, frag_live, s_w, s_x, s_ws, s_xs, acc, tid, wm, wn, sub, hl); break;
        case 7: lutvq_wmma_accum_mode<BN, 7>(exp_codes, exp_scales, lut, x_sorted, ax_s_sorted, m0, r0, r_end, n_sg, k, frag_live, s_w, s_x, s_ws, s_xs, acc, tid, wm, wn, sub, hl); break;
        case 8: lutvq_wmma_accum_mode<BN, 8>(exp_codes, exp_scales, lut, x_sorted, ax_s_sorted, m0, r0, r_end, n_sg, k, frag_live, s_w, s_x, s_ws, s_xs, acc, tid, wm, wn, sub, hl); break;
        default: lutvq_wmma_accum_mode<BN, 0>(exp_codes, exp_scales, lut, x_sorted, ax_s_sorted, m0, r0, r_end, n_sg, k, frag_live, s_w, s_x, s_ws, s_xs, acc, tid, wm, wn, sub, hl); break;
    }
}
#endif

// Fused RDNA3/4 INT8 WMMA (ROT Q8 + TW=8 exact!) MoE GEMM kernel
// (GLU_MODE=0: plain, GLU_MODE=1: Gate+Up+SwiGLU_DS4).
// 8-wave32 kWmmaBM=128, kWmmaBK=128 with 4-lane/row coalesced decode
// (BN=16: 20.8 KiB LDS, BN=32: 23.1 KiB LDS, BN=64: 27.8 KiB LDS).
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
        const int8_t * __restrict__ x_sorted,
        const float * __restrict__ ax_s_sorted,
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
    constexpr int kMF = (BN == 16) ? 1 : 2;
    constexpr int kNF = (BN == 16) ? 1 : (BN / 32);

    __shared__ __align__(16) int8_t s_w[kWmmaBM * kWmmaI8Lds];
    __shared__ __align__(16) int8_t s_x[BN * kWmmaI8Lds];
    __shared__ float s_ws[kWmmaBM];
    __shared__ float s_xs[BN];

    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm   = (BN == 16) ? (wave * 16) : ((wave >> 1) * 32);
    const int wn   = (BN == 16) ? 0           : ((wave & 1) * (BN / 2));
    const int sub  = lane & 15;
    const int hl   = lane >> 4;

    bool frag_live[kNF];
    #pragma unroll
    for (int j = 0; j < kNF; ++j) {
        frag_live[j] = r0 + wn + j * 16 < r_end;
    }

    lutvq_v8f acc[kMF][kNF] = {};
    #pragma unroll 1
    for (int pass = 0; pass < 1 + GLU_MODE; ++pass) {
        const luce_lutvq_expert_desc d = (pass == 0) ? up_descs[expert] : gate_descs[expert];
        const uint8_t * exp_codes  = ((pass == 0) ? up_codes_base : gate_codes_base) + d.codes_offset;
        const half    * exp_scales = reinterpret_cast<const half *>(
                ((pass == 0) ? up_scales_base : gate_scales_base) +
                (size_t) expert * ((pass == 0) ? up_scales_stride : gate_scales_stride));
        const int8_t  * lut        = (pass == 0)
            ? lutvq_select_lut(d.mode, up_lut_d8, up_lut_d4, up_lut_d2)
            : lutvq_select_lut(d.mode, gate_lut_d8, gate_lut_d4, gate_lut_d2);
        #pragma unroll
        for (int i = 0; i < kMF; ++i) {
            #pragma unroll
            for (int j = 0; j < kNF; ++j) {
                acc[i][j] = {};
            }
        }
        lutvq_wmma_accum_matrix<BN>(
                d.mode, exp_codes, exp_scales, lut, x_sorted, ax_s_sorted,
                m0, r0, r_end, n_sg, k, frag_live,
                s_w, s_x, s_ws, s_xs,
                acc, tid, wm, wn, sub, hl);
        // Stage pass-0 Up values directly into dst (0-ULP exact, L2-resident) instead of
        // holding a second acc_u register file live across pass 1, keeping VGPRs <= 170
        // even for GLU BN=64 so full WGP occupancy is preserved on RDNA3/RDNA4.
        #pragma unroll
        for (int j = 0; j < kNF; ++j) {
            const int r = r0 + wn + j * 16 + sub;
            if (r >= r_end) continue;
            float * out_row = dst + (int64_t) ids_dst[r] * s1 + m0;
            #pragma unroll
            for (int i = 0; i < kMF; ++i) {
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int c = wm + i * 16 + LUTVQ_WMMA_C_ROW(v, hl);
                    if constexpr (GLU_MODE == 1) {
                        if (pass == 0) {
                            out_row[c] = acc[i][j][v];
                        } else {
                            out_row[c] = ggml_cuda_op_swiglu_ds4_single(acc[i][j][v], out_row[c], glu_limit);
                        }
                    } else {
                        out_row[c] = acc[i][j][v];
                    }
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
            x_sorted, ax_s_sorted, tiles, n_tiles, expert_bounds, ids_dst, dst,
            n_sg, k, s1, glu_limit);
#endif
}

// ──────────────────── Dequantization Kernels (Unrotated & Rotated FP16) ────────────────────

// Zero-FWHT L0-cached rotated FP16 dequantizer for one expert slice (`W_rot`),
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
    constexpr uint32_t sg_code_bytes = (uint32_t) LutVqModeTraits<MODE>::SG_BYTES;
    constexpr uint32_t lut_sg_bytes  = (uint32_t) LutVqModeTraits<MODE>::LUT_BYTES;

    const int sg    = (int) blockIdx.x;
    const int tid   = (int) threadIdx.x;
    const int r_loc = tid >> 3;
    const int sub   = tid & 7;
    const int8_t * lut_sg = lut + (size_t) sg * (size_t) lut_sg_bytes;

    for (int64_t row = (int64_t) blockIdx.y * 32 + r_loc; row < (int64_t) out; row += (int64_t) gridDim.y * 32) {
        const uint32_t sg_off = ((uint32_t) row * (uint32_t) n_sg + (uint32_t) sg) * sg_code_bytes;
        const float eff_rs = __half2float(exp_scales[(size_t) row * (size_t) n_sg + sg]) * LUCE_LUTVQ_EXP27_INV;

        int32_t w32[8];
        lutvq_decode_sub32_l0_w8<MODE>(exp_codes, sg_off, lut_sg, sub, w32);

        half * dst_h = y + ((size_t) row * (size_t) n_sg + (size_t) sg) * 256u + sub * 32;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t u = (uint32_t) w32[j];
            lutvq_store_aligned<half2>(dst_h + j * 4 + 0, __floats2half2_rn(
                    (float) (int8_t) (uint8_t) (u) * eff_rs,
                    (float) (int8_t) (uint8_t) (u >> 8) * eff_rs));
            lutvq_store_aligned<half2>(dst_h + j * 4 + 2, __floats2half2_rn(
                    (float) (int8_t) (uint8_t) (u >> 16) * eff_rs,
                    (float) (int8_t) (uint8_t) (u >> 24) * eff_rs));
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
    if (dst->nb[1] < (size_t) out * sizeof(float)) return false;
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
    // Geometry-derived tile-utilization guard:
    //   - When n_routes fits in the grouped 1-SG L0 deduplicator (<= LUTVQ_GROUP_MAX_PAIRS)
    //     and average routes/expert is below its single-tile capacity (LUTVQ_GROUP_TILE_K),
    //     grouped L0 reads each active expert once without route-sorting or gather overhead.
    //   - Otherwise, BN=16 WMMA requires >= 4 routes/expert on average to amortize padding.
    const int64_t min_routes_per_expert =
            (n_routes <= LUTVQ_GROUP_MAX_PAIRS) ? LUTVQ_GROUP_TILE_K : 4;
    if (n_routes < (int64_t) n_experts * min_routes_per_expert) return false;
    const int bn = (mean_routes < 20) ? 16 : ((mean_routes < 48) ? 32 : 64);
    const int64_t max_tiles = (n_routes + bn - 1) / bn + n_experts;
    if (max_tiles > 65535) return false;

    *bn_out = bn;
    return true;
#endif
}

template <int GLU_MODE>
static void lutvq_launch_lds_path_locked(
        int device,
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
    const int32_t * ids_filter = (ne11 == n_expert_used) ? reinterpret_cast<const int32_t *>(ids->data) : nullptr;
    lutvq_rot_q8_kernel<<<dim3((unsigned int) n_sg, rot_grid_y), dim3(256), 0, stream>>>(
            reinterpret_cast<const float *>(src1->data),
            pu->q256_signs, x_q8_buf, ax_s_buf,
            n_sg, ne11, n_act_rows, src1_s1, src1_s2,
            ids_filter, pu->n_experts, ids_s0, ids_s1);
    CUDA_CHECK(cudaGetLastError());

    const uint8_t * g_scales_base = (GLU_MODE == 1 && pg) ? reinterpret_cast<const uint8_t *>(pg->base) : nullptr;
    const size_t    g_scales_str  = (GLU_MODE == 1 && pg) ? pg->scales_expert_stride : 0;
    const uint8_t * g_codes_base  = (GLU_MODE == 1 && pg) ? pg->codes : nullptr;
    const luce_lutvq_expert_desc * g_descs = (GLU_MODE == 1 && pg) ? pg->descs : nullptr;
    const int8_t  * g_lut_d8      = (GLU_MODE == 1 && pg) ? pg->lut_d8 : nullptr;
    const int8_t  * g_lut_d4      = (GLU_MODE == 1 && pg) ? pg->lut_d4 : nullptr;
    const int8_t  * g_lut_d2      = (GLU_MODE == 1 && pg) ? pg->lut_d2 : nullptr;

    const int64_t n_pairs = (int64_t) n_tokens * (int64_t) n_expert_used;
    const unsigned int grid_x = (unsigned int) ((out + LUTVQ_L0_ROWS - 1) / LUTVQ_L0_ROWS);

    if (tiles_buf != nullptr && n_tiles_buf != nullptr) {
        if (n_pairs <= LUTVQ_GROUP_LDS_MAX_PAIRS) {
            lutvq_group_routes_kernel<true><<<1, 256, 0, stream>>>(
                    reinterpret_cast<const int32_t *>(ids->data),
                    tiles_buf, n_tiles_buf,
                    n_tokens, n_expert_used, pu->n_experts, ids_s0, ids_s1);
        } else {
            lutvq_group_routes_kernel<false><<<1, 256, 0, stream>>>(
                    reinterpret_cast<const int32_t *>(ids->data),
                    tiles_buf, n_tiles_buf,
                    n_tokens, n_expert_used, pu->n_experts, ids_s0, ids_s1);
        }
        CUDA_CHECK(cudaGetLastError());

#if defined(GGML_USE_HIP)
        const int cc = (device >= 0 && device < ggml_cuda_info().device_count)
            ? ggml_cuda_info().devices[device].cc : 0;
        if ((GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) &&
            (uint64_t) n_act_rows * (uint64_t) n_sg < (1ull << 24)) {
            LutVqGroupedArgs args{};
            args.up_scales_base    = reinterpret_cast<const uint8_t *>(pu->base);
            args.up_scales_stride  = pu->scales_expert_stride;
            args.up_codes_base     = pu->codes;
            args.up_descs          = pu->descs;
            args.up_lut_d8         = pu->lut_d8;
            args.up_lut_d4         = pu->lut_d4;
            args.up_lut_d2         = pu->lut_d2;
            args.gate_scales_base  = g_scales_base;
            args.gate_scales_stride = g_scales_str;
            args.gate_codes_base   = g_codes_base;
            args.gate_descs        = g_descs;
            args.gate_lut_d8       = g_lut_d8;
            args.gate_lut_d4       = g_lut_d4;
            args.gate_lut_d2       = g_lut_d2;
            args.x_q8              = x_q8_buf;
            args.ax_s              = ax_s_buf;
            args.tiles             = tiles_buf;
            args.n_tiles           = n_tiles_buf;
            args.dst               = reinterpret_cast<float *>(dst->data);
            args.out               = out;
            args.n_sg              = n_sg;
            args.ne11              = ne11;
            args.dst_s1            = dst_s1;
            args.dst_s2            = dst_s2;
            args.glu_limit         = glu_limit;
            // Exact upper bound on deduplicated tile count (<=1 partial tile per
            // expert + 1 masked partial + full 6-route tiles).
            const int64_t max_tiles = std::min<int64_t>(
                    n_pairs, (int64_t) pu->n_experts + 1 + n_pairs / LUTVQ_GROUP_TILE_K);
            if constexpr (GLU_MODE == 1) {
                const unsigned int gx = (unsigned int) ((out + LUTVQ_L0_ROWS - 1) / LUTVQ_L0_ROWS);
                lutvq_moe_1sg_glu_kernel<<<dim3(gx, (unsigned int) max_tiles, 1), dim3(LUTVQ_L0_THREADS), 0, stream>>>(args);
            } else {
                const unsigned int gx = (unsigned int) ((out + LUTVQ_L0_ROWS * 2 - 1) / (LUTVQ_L0_ROWS * 2));
                lutvq_moe_1sg_2row_down_kernel<<<dim3(gx, (unsigned int) max_tiles, 1), dim3(LUTVQ_L0_THREADS), 0, stream>>>(args);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
#else
        GGML_UNUSED_VARS(device);
#endif

        lutvq_moe_lds_grouped_kernel<GLU_MODE>
            <<<dim3(grid_x, (unsigned int) n_pairs, 1), dim3(LUTVQ_L0_THREADS), 0, stream>>>(
                reinterpret_cast<const uint8_t *>(pu->base), pu->scales_expert_stride,
                pu->codes, pu->descs, pu->lut_d8, pu->lut_d4, pu->lut_d2,
                g_scales_base, g_scales_str,
                g_codes_base, g_descs, g_lut_d8, g_lut_d4, g_lut_d2,
                x_q8_buf, ax_s_buf,
                tiles_buf, n_tiles_buf,
                reinterpret_cast<float *>(dst->data),
                out, n_sg, ne11, dst_s1, dst_s2, glu_limit);
    } else {
        GGML_UNUSED_VARS(device);
        const unsigned int grid_z = (unsigned int) std::min<int>(n_tokens, 65535);
        lutvq_moe_lds_direct_kernel<GLU_MODE>
            <<<dim3(grid_x, (unsigned int) n_expert_used, grid_z), dim3(LUTVQ_L0_THREADS), 0, stream>>>(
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
        int8_t * x_q8_buf,
        float * ax_s_buf,
        int8_t * x_sorted,
        float * ax_s_sorted,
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

    // 2. Rotate & quantize activations once to ROT Q8 (exact silicon parity), then
    //    gather both INT8 rows and per-supergroup scales into expert-sorted layout.
    const unsigned int rot_grid_y = (unsigned int) std::min<int64_t>(n_act_rows, 65535);
    const int64_t wmma_ids_s0 = (int64_t) (ids->nb[0] / sizeof(int32_t));
    const int64_t wmma_ids_s1 = (int64_t) (ids->nb[1] / sizeof(int32_t));
    const int32_t * wmma_ids_filter = (ne11 == n_expert_used) ? reinterpret_cast<const int32_t *>(ids->data) : nullptr;
    lutvq_rot_q8_kernel<<<dim3((unsigned int) n_sg, rot_grid_y), dim3(256), 0, stream>>>(
            reinterpret_cast<const float *>(src1->data),
            pu->q256_signs, x_q8_buf, ax_s_buf,
            n_sg, ne11, n_act_rows, src1_s1, src1_s2,
            wmma_ids_filter, pu->n_experts, wmma_ids_s0, wmma_ids_s1);
    CUDA_CHECK(cudaGetLastError());

    constexpr int64_t kMax256Blocks = 16777215;
    const int64_t gather_threads = (n_routes * (int64_t) in) / 16;
    const unsigned int gather_blocks = (unsigned int) std::min<int64_t>((gather_threads + 255) / 256, kMax256Blocks);
    lutvq_wmma_gather_q8<<<gather_blocks, 256, 0, stream>>>(
            x_q8_buf, ax_s_buf, ids_src1, expert_bounds, n_experts,
            x_sorted, ax_s_sorted, n_routes, in, n_sg);
    CUDA_CHECK(cudaGetLastError());

    // 3. Zero masked/out-of-range destination routes, then run fused INT8 WMMA GEMM.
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
                x_sorted, ax_s_sorted, tiles, n_tiles,
                expert_bounds, ids_dst,
                reinterpret_cast<float *>(dst->data),
                n_sg, in, dst_s1, glu_limit);
    };
    if (bn == 16) {
        launch_wmma(std::integral_constant<int, 16>{});
        ++g_lutvq_wmma_bn16_launches;
    } else if (bn == 32) {
        launch_wmma(std::integral_constant<int, 32>{});
        ++g_lutvq_wmma_bn32_launches;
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

extern "C" size_t ggml_backend_cuda_get_lutvq_wmma_bn16_launch_count(void) {
    return g_lutvq_wmma_bn16_launches;
}

extern "C" size_t ggml_backend_cuda_get_lutvq_wmma_bn32_launch_count(void) {
    return g_lutvq_wmma_bn32_launches;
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

bool ggml_cuda_lutvq_graph_compatible(int device, const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_MUL_MAT_ID || !op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * ids  = op->src[2];
    if (src0->type != GGML_TYPE_LUCE_LUTVQ) return false;
    if (src1->ne[2] > LUTVQ_GRAPH_MAX_TOKENS) return false;
    if (!ggml_cuda_lutvq_supports_op(device, op)) return false;
    int bn = 0;
    if (lutvq_wmma_prefill_enabled(
            device, (int) src0->ne[0], (int) src0->ne[1], (int) src0->ne[2],
            (int) src1->ne[2], (int) ids->ne[0], (int) src1->ne[1], ids, op, &bn)) {
        return false;
    }
    return true;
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
        const int n_sg          = in / QK_LUCE_LUTVQ;
        ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), (size_t) n_routes);
        ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), (size_t) n_routes);
        ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), (size_t) (n_experts + 1));
        ggml_cuda_pool_alloc<int2>    tiles(ctx.pool(), (size_t) max_tiles);
        ggml_cuda_pool_alloc<int>     n_tiles(ctx.pool(), 1);
        ggml_cuda_pool_alloc<int8_t>  x_q8_buf(ctx.pool(), xq8_bytes);
        ggml_cuda_pool_alloc<float>   ax_s_buf(ctx.pool(), axs_elems);
        ggml_cuda_pool_alloc<int8_t>  x_sorted(ctx.pool(), (size_t) n_routes * (size_t) in);
        ggml_cuda_pool_alloc<float>   ax_s_sorted(ctx.pool(), (size_t) n_routes * (size_t) n_sg);

        std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
        const LutVqEntry * ent = lutvq_find_base_locked(src0->data);
        if (!lutvq_entry_matches_base(ent, ctx.device, src0)) {
            return false;
        }
        lutvq_launch_wmma_path_locked<0>(
                stream, ent, nullptr, src1, ids, dst, n_act_rows, bn, max_tiles,
                ids_src1.get(), ids_dst.get(), expert_bounds.get(),
                tiles.get(), n_tiles.get(),
                x_q8_buf.get(), ax_s_buf.get(), x_sorted.get(), ax_s_sorted.get(), 0.0f);
        ++g_lutvq_mmid_launches;
        return true;
    }

    const int64_t n_pairs = (int64_t) n_tokens * (int64_t) n_expert_used;
#if defined(GGML_USE_HIP)
    const int dev_cc = (ctx.device >= 0 && ctx.device < ggml_cuda_info().device_count)
        ? ggml_cuda_info().devices[ctx.device].cc : 0;
    const bool rdna34 = GGML_CUDA_CC_IS_RDNA3(dev_cc) || GGML_CUDA_CC_IS_RDNA4(dev_cc);
#else
    const bool rdna34 = false;
#endif
    const bool use_grouped = (n_pairs <= LUTVQ_GROUP_MAX_PAIRS) && (n_tokens > 1 || rdna34);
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
            ctx.device, stream, ent, nullptr, src1, ids, dst, n_act_rows,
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
        const int n_sg          = in / QK_LUCE_LUTVQ;
        ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), (size_t) n_routes);
        ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), (size_t) n_routes);
        ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), (size_t) (n_experts + 1));
        ggml_cuda_pool_alloc<int2>    tiles(ctx.pool(), (size_t) max_tiles);
        ggml_cuda_pool_alloc<int>     n_tiles(ctx.pool(), 1);
        ggml_cuda_pool_alloc<int8_t>  x_q8_buf(ctx.pool(), xq8_bytes);
        ggml_cuda_pool_alloc<float>   ax_s_buf(ctx.pool(), axs_elems);
        ggml_cuda_pool_alloc<int8_t>  x_sorted(ctx.pool(), (size_t) n_routes * (size_t) in);
        ggml_cuda_pool_alloc<float>   ax_s_sorted(ctx.pool(), (size_t) n_routes * (size_t) n_sg);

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
                tiles.get(), n_tiles.get(),
                x_q8_buf.get(), ax_s_buf.get(), x_sorted.get(), ax_s_sorted.get(), glu_limit);
        ++g_lutvq_glu_launches;
        return true;
    }

    const int64_t n_pairs = (int64_t) n_tokens * (int64_t) n_expert_used;
#if defined(GGML_USE_HIP)
    const int dev_cc = (ctx.device >= 0 && ctx.device < ggml_cuda_info().device_count)
        ? ggml_cuda_info().devices[ctx.device].cc : 0;
    const bool rdna34 = GGML_CUDA_CC_IS_RDNA3(dev_cc) || GGML_CUDA_CC_IS_RDNA4(dev_cc);
#else
    const bool rdna34 = false;
#endif
    const bool use_grouped = (n_pairs <= LUTVQ_GROUP_MAX_PAIRS) && (n_tokens > 1 || rdna34);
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
            ctx.device, stream, pu, pg, src1, ids, glu, n_act_rows,
            x_q8_buf.get(), ax_s_buf.get(),
            use_grouped ? tiles_buf.get() : nullptr,
            use_grouped ? n_tiles_buf.get() : nullptr,
            glu_limit);
    ++g_lutvq_glu_launches;
    return true;
}

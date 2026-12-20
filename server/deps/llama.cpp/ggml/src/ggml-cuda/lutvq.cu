// Runtime decode & fused MoE matvec kernels for GGML_TYPE_LUCE_LUTVQ (108).
//
// Supports both NVIDIA CUDA and AMD ROCm/HIP (RDNA3 gfx1151, RDNA4 gfx1201,
// CDNA) using ggml's logical WARP_SIZE=32 (4 supergroups per logical warp),
// ggml_cuda_dp4a, and warp_reduce_sum.
// Matches `STANDALONE_REF_DECODER_PY` and `ggml-luce-lutvq.h` bit-for-bit on
// ROT Q8 + TW=8 silicon evaluation.

#include "lutvq.cuh"
#include "ggml-luce-lutvq.h"
#include "unary.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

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

thread_local size_t g_lutvq_mmid_launches = 0;
thread_local size_t g_lutvq_glu_launches  = 0;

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
    if (!e.owns_device_buffers) {
        e.codes = nullptr;
        e.descs = nullptr;
        e.lut_d8 = nullptr;
        e.lut_d4 = nullptr;
        e.lut_d2 = nullptr;
        e.q256_signs = nullptr;
        return;
    }
    LutVqDeviceGuard guard(e.device);
    if (!guard.valid) {
        GGML_ABORT("lutvq: failed to select owning device during unregister");
    }
    CUDA_CHECK(cudaDeviceSynchronize());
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
    for (auto & e : g_lutvq_registry) {
        if (e.base == fresh.base) {
            lutvq_free_entry_device(e);
            e = fresh;
            return;
        }
    }
    g_lutvq_registry.push_back(fresh);
}

// ──────────────────── Device Kernels: FWHT256 + ROT Q8 + LUT-VQ ────────────────────

// Exact 8-stage Sylvester 256-point FWHT in shared memory (256 threads / block).
static __device__ __forceinline__ void fwht256_smem(float * s_x, int tid) {
    #pragma unroll
    for (int len = 1; len < 256; len <<= 1) {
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
}

// Exact IEEE-754 float32 -> binary16 -> float32 rounding.
// On AMDGPU (gfx1151/gfx1201), LLVM otherwise contracts fp_round(fmul(f32, f32))
// into v_fma_mixlo_f16, skipping the intermediate FP32 rounding step and
// diverging by 1 FP16 ULP from host/CUDA on exact halfway ties.
static __device__ __forceinline__ float lutvq_round_fp16_strict(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(x));
#endif
    return __half2float(__float2half(x));
}

// Phase 1: Rotate input rows with Q256 and quantize per-256 supergroup to ROT Q8.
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
    const int sg = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;

    __shared__ float s_x[256];
    __shared__ float s_max[256];

    for (int64_t act_row = (int64_t) blockIdx.y; act_row < n_act_rows; act_row += (int64_t) gridDim.y) {
        const int64_t tok  = act_row / (int64_t) ne11;
        const int64_t slot = act_row - tok * (int64_t) ne11;
        const float * x_row = src1 + tok * src1_s2 + slot * src1_s1;

        s_x[tid] = x_row[sg * 256 + tid] * (float) q256_signs[tid];
        __syncthreads();

        fwht256_smem(s_x, tid);

        const float v = s_x[tid] * 0.0625f;
        s_max[tid] = fabsf(v);
        __syncthreads();

        #pragma unroll
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float o = s_max[tid + stride];
                if (o > s_max[tid]) s_max[tid] = o;
            }
            __syncthreads();
        }

        const float ax_s = lutvq_round_fp16_strict(s_max[0] * (1.0f / 127.0f));
        if (tid == 0) {
            ax_s_out[act_row * (int64_t) n_sg + sg] = ax_s;
        }

        int qi = 0;
        if (ax_s > 0.0f) {
            qi = __float2int_rn(__fdiv_rn(v, ax_s));
            qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
        }
        x_q8_out[(act_row * (int64_t) n_sg + sg) * 256 + tid] = (int8_t) qi;
        __syncthreads();
    }
}

// Helper: unpack 8 LSB-packed b-bit symbols (b in {5, 6, 7, 8}) into uint64_t word.
static __device__ __forceinline__ uint64_t lutvq_load_group_word(
        const uint8_t * __restrict__ p, int b) {
    uint64_t word = 0;
    for (int j = 0; j < b; ++j) {
        word |= ((uint64_t) p[j]) << (8 * j);
    }
    return word;
}

// Compute the 32-weight partial INT32 dot product for sub-block `sub in [0..7]`
// of supergroup `sg` on output row `row`. All 8 lanes (`sub = 0..7`) cover the
// full 256-weight supergroup with zero idle lanes and exact dp4a arithmetic.
static __device__ __forceinline__ int32_t lutvq_sub32_dot(
        const uint8_t * __restrict__ row_codes,
        const int8_t * __restrict__ C_sg,
        const int8_t * __restrict__ xq_sg,
        int sg,
        int sub,
        uint8_t mode) {
    const int half = sub >> 2;
    const int sub_in_half = sub & 3;
    const int32_t * xq4 = reinterpret_cast<const int32_t *>(xq_sg + sub * 32);
    int32_t dot = 0;

    if (mode >= 5) {
        // D = 2, b in {5, 6, 7, 8}; 16 symbols = 2 groups of 8 per 32-weight sub-block.
        const int b = (int) mode;          // mode 5->5, 6->6, 7->7, 8->8
        const uint32_t u_mask = (1u << b) - 1u;
        const uint32_t s_mask = (1u << (10 - b)) - 1u;
        const int ch_bytes = 8 * b;        // 64 * b / 8
        const uint8_t * ch_ptr = row_codes + (size_t) (sg * 2 + half) * (size_t) ch_bytes;
        const int grp0 = sub_in_half * 2;
        const uint16_t * C16 = reinterpret_cast<const uint16_t *>(C_sg);

        #pragma unroll
        for (int g_off = 0; g_off < 2; ++g_off) {
            const int grp = grp0 + g_off;
            uint32_t prev = (grp == 0)
                ? 0u
                : ((uint32_t) (ch_ptr[(grp - 1) * b + (b - 1)] >> (8 - b)) & s_mask);
            const uint64_t word = lutvq_load_group_word(ch_ptr + grp * b, b);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t u0 = (uint32_t) ((word >> ((2 * m) * b)) & u_mask);
                const uint32_t e0 = (prev << b) | u0;
                prev = u0 & s_mask;
                const uint32_t u1 = (uint32_t) ((word >> ((2 * m + 1) * b)) & u_mask);
                const uint32_t e1 = (prev << b) | u1;
                prev = u1 & s_mask;
                const uint32_t w4 = (uint32_t) C16[e0] | ((uint32_t) C16[e1] << 16);
                dot = ggml_cuda_dp4a(xq4[g_off * 4 + m], (int32_t) w4, dot);
            }
        }
    } else if (mode >= 1) {
        // D = 4, b in {5, 6, 7, 8}; 8 symbols = 1 group of 8 per 32-weight sub-block.
        const int b = (int) mode + 4;      // mode 1->5, 2->6, 3->7, 4->8
        const uint32_t u_mask = (1u << b) - 1u;
        const uint32_t s_mask = (1u << (10 - b)) - 1u;
        const int ch_bytes = 4 * b;        // 32 * b / 8
        const uint8_t * ch_ptr = row_codes + (size_t) (sg * 2 + half) * (size_t) ch_bytes;
        const int grp = sub_in_half;
        uint32_t prev = (grp == 0)
            ? 0u
            : ((uint32_t) (ch_ptr[(grp - 1) * b + (b - 1)] >> (8 - b)) & s_mask);
        const uint64_t word = lutvq_load_group_word(ch_ptr + grp * b, b);
        const int32_t * C32 = reinterpret_cast<const int32_t *>(C_sg);

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t u = (uint32_t) ((word >> (k * b)) & u_mask);
            const uint32_t e = (prev << b) | u;
            prev = u & s_mask;
            dot = ggml_cuda_dp4a(xq4[k], C32[e], dot);
        }
    } else {
        // mode == 0 (lvq_10): D = 8, b = 8, S = 4; 4 symbols = 32 weights per sub-block.
        const uint8_t * ch_ptr = row_codes + (size_t) (sg * 2 + half) * 16u;
        const int t0 = sub_in_half * 4;
        uint32_t prev = (t0 == 0) ? 0u : ((uint32_t) ch_ptr[t0 - 1] & 3u);
        const int32_t * C32 = reinterpret_cast<const int32_t *>(C_sg);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t u = (uint32_t) ch_ptr[t0 + k];
            const uint32_t e = (prev << 8) | u;
            prev = u & 3u;
            dot = ggml_cuda_dp4a(xq4[k * 2 + 0], C32[e * 2 + 0], dot);
            dot = ggml_cuda_dp4a(xq4[k * 2 + 1], C32[e * 2 + 1], dot);
        }
    }
    return dot;
}

// Compute exact ROT Q8 + TW=8 output scalar for one `(expert, row)` using one logical warp.
// `WARP_SIZE / 8` supergroups run concurrently per logical 32-lane warp (`4` on CUDA, RDNA, and CDNA).
static __device__ __forceinline__ float lutvq_warp_eval_row(
        const uint8_t * __restrict__ exp_codes,
        const half * __restrict__ exp_scales,
        const int8_t * __restrict__ lut,
        uint8_t mode,
        int row,
        int n_sg,
        const int8_t * __restrict__ x_q8_row,
        const float * __restrict__ ax_s_row,
        int lane) {
    const int D = (mode >= 5) ? 2 : (mode >= 1 ? 4 : 8);
    const int b = (mode >= 5) ? (int) mode : (mode >= 1 ? (int) mode + 4 : 8);
    const size_t sg_code_bytes = (size_t) ((256 / D) * b / 8);
    const uint8_t * row_codes = exp_codes + (size_t) row * (size_t) n_sg * sg_code_bytes;
    const half * row_scales   = exp_scales + (size_t) row * (size_t) n_sg;
    const size_t lut_sg_stride = (size_t) LUCE_LUTVQ_LUT_SIZE * (size_t) D;

    const int sub = lane & 7;
    const int g_id = lane >> 3;
    const int n_groups = WARP_SIZE >> 3;

    float acc = 0.0f;
    const int n_iters = (n_sg + n_groups - 1) / n_groups;
    for (int it = 0; it < n_iters; ++it) {
        const int sg = it * n_groups + g_id;
        int32_t dot = 0;
        if (sg < n_sg) {
            const int8_t * C_sg  = lut + (size_t) sg * lut_sg_stride;
            const int8_t * xq_sg = x_q8_row + (size_t) sg * 256u;
            dot = lutvq_sub32_dot(row_codes, C_sg, xq_sg, sg, sub, mode);
        }
        // All warp lanes execute these 3 shuffles unconditionally (100% convergent
        // even when n_sg is not a multiple of n_groups, e.g. DS4.1 down_proj n_sg=9).
        dot += __shfl_xor_sync(0xffffffff, dot, 4, 8);
        dot += __shfl_xor_sync(0xffffffff, dot, 2, 8);
        dot += __shfl_xor_sync(0xffffffff, dot, 1, 8);
        if (sg < n_sg && sub == 0) {
            const float eff_rs = __half2float(row_scales[sg]) * LUCE_LUTVQ_EXP27_INV;
            const float term = lutvq_round_fp16_strict((float) dot * (ax_s_row[sg] * eff_rs));
            acc += term;
        }
    }
    return warp_reduce_sum<WARP_SIZE>(acc);
}

static __device__ __forceinline__ const int8_t * lutvq_select_lut(
        uint8_t mode,
        const int8_t * lut_d8,
        const int8_t * lut_d4,
        const int8_t * lut_d2) {
    return (mode >= 5) ? lut_d2 : (mode >= 1 ? lut_d4 : lut_d8);
}

// Phase 2: Sync-free MoE LUT-VQ matvec (GLU_MODE=0: plain; GLU_MODE=1: fused Gate+Up+SwiGLU_DS4).
// Grid: (ceil(out / WARPS_PER_BLOCK), n_expert_used, min(n_tokens, 65535)), Block: WARPS_PER_BLOCK * WARP_SIZE.
template <int GLU_MODE, int WARPS_PER_BLOCK = 4>
__global__ void lutvq_moe_matvec_kernel(
        // Up (or single) tensor registry fields
        const uint8_t * __restrict__ up_scales_base,
        size_t up_scales_stride,
        const uint8_t * __restrict__ up_codes_base,
        const luce_lutvq_expert_desc * __restrict__ up_descs,
        const int8_t * __restrict__ up_lut_d8,
        const int8_t * __restrict__ up_lut_d4,
        const int8_t * __restrict__ up_lut_d2,
        // Gate tensor registry fields (used only when GLU_MODE == 1)
        const uint8_t * __restrict__ gate_scales_base,
        size_t gate_scales_stride,
        const uint8_t * __restrict__ gate_codes_base,
        const luce_lutvq_expert_desc * __restrict__ gate_descs,
        const int8_t * __restrict__ gate_lut_d8,
        const int8_t * __restrict__ gate_lut_d4,
        const int8_t * __restrict__ gate_lut_d2,
        // Rotated Q8 activations & routing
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
    const int warp_id = (int) (threadIdx.x / WARP_SIZE);
    const int lane    = (int) (threadIdx.x % WARP_SIZE);
    const int64_t row64 = (int64_t) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row64 >= (int64_t) out) return;
    const int row = (int) row64;

    const int slot = (int) blockIdx.y;

    for (int64_t tok = (int64_t) blockIdx.z; tok < (int64_t) n_tokens; tok += (int64_t) gridDim.z) {
        const int32_t eid = ids[tok * ids_s1 + (int64_t) slot * ids_s0];
        if (eid < 0 || eid >= n_experts) {
            if (lane == 0) {
                dst[tok * dst_s2 + (int64_t) slot * dst_s1 + row] = 0.0f;
            }
            continue;
        }

        const int64_t act_row = tok * (int64_t) ne11 + (int64_t) (slot % ne11);
        const int8_t * x_q8_row = x_q8 + act_row * (int64_t) n_sg * 256;
        const float  * ax_s_row = ax_s + act_row * (int64_t) n_sg;

        const luce_lutvq_expert_desc ud = up_descs[eid];
        const uint8_t * u_codes  = up_codes_base + ud.codes_offset;
        const half    * u_scales = reinterpret_cast<const half *>(up_scales_base + (size_t) eid * up_scales_stride);
        const int8_t  * u_lut    = lutvq_select_lut(ud.mode, up_lut_d8, up_lut_d4, up_lut_d2);
        const float u_val = lutvq_warp_eval_row(
                u_codes, u_scales, u_lut, ud.mode, row, n_sg, x_q8_row, ax_s_row, lane);

        if constexpr (GLU_MODE == 1) {
            const luce_lutvq_expert_desc gd = gate_descs[eid];
            const uint8_t * g_codes  = gate_codes_base + gd.codes_offset;
            const half    * g_scales = reinterpret_cast<const half *>(gate_scales_base + (size_t) eid * gate_scales_stride);
            const int8_t  * g_lut    = lutvq_select_lut(gd.mode, gate_lut_d8, gate_lut_d4, gate_lut_d2);
            const float g_val = lutvq_warp_eval_row(
                    g_codes, g_scales, g_lut, gd.mode, row, n_sg, x_q8_row, ax_s_row, lane);
            if (lane == 0) {
                dst[tok * dst_s2 + (int64_t) slot * dst_s1 + row] =
                    ggml_cuda_op_swiglu_ds4_single(g_val, u_val, glu_limit);
            }
        } else {
            if (lane == 0) {
                dst[tok * dst_s2 + (int64_t) slot * dst_s1 + row] = u_val;
            }
        }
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
        s_w[tid] = (float) C_sg[(size_t) edge * (size_t) D + d_off] * eff_rs;
        __syncthreads();

        // Unrotate: (W_rot @ Q256^T)[tid] = FWHT_256(W_rot)[tid] * 0.0625f * signs[tid]
        fwht256_smem(s_w, tid);
        y[(row * n_sg + sg) * 256 + tid] =
            __float2half(s_w[tid] * 0.0625f * (float) q256_signs[tid]);
        __syncthreads();
    }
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
    std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
    for (auto it = g_lutvq_registry.begin(); it != g_lutvq_registry.end(); ++it) {
        if (it->base == base) {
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

// ──────────────────── Internal GGML-CUDA Dispatch Entry Points ────────────────────

bool ggml_cuda_lutvq_registered(const void * vx) {
    std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
    return lutvq_find_base_locked(vx) != nullptr;
}

bool ggml_cuda_lutvq_registered_slice(const void * vx) {
    std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
    return lutvq_find_slice_locked(vx, nullptr) != nullptr;
}

void dequantize_lutvq_to_fp16_cuda(const void * vx, half * y, int64_t k, cudaStream_t stream) {
    // Hold the registry mutex through kernel enqueue so concurrent unregister
    // or replacement cannot synchronize and free device slabs before launch.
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
    const int8_t * lut = (h_desc.mode >= 5) ? e->lut_d2 : (h_desc.mode >= 1 ? e->lut_d4 : e->lut_d8);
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
    // Innermost dimension of F32 activations and outputs must be unit-strided;
    // outer dimensions must be element-aligned.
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
    const int n_expert_used = (int) ids->ne[0];
    const int n_tokens      = (int) src1->ne[2];
    const int ne11          = (int) src1->ne[1];
    const int n_sg          = in / QK_LUCE_LUTVQ;

    ggml_cuda_pool_alloc<int8_t> x_q8_buf(ctx.pool(), xq8_bytes);
    ggml_cuda_pool_alloc<float>  ax_s_buf(ctx.pool(), axs_elems);

    const int64_t ids_s0  = (int64_t) (ids->nb[0] / sizeof(int32_t));
    const int64_t ids_s1  = (int64_t) (ids->nb[1] / sizeof(int32_t));
    const int64_t src1_s1 = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t src1_s2 = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t dst_s1  = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t dst_s2  = (int64_t) (dst->nb[2] / sizeof(float));

    cudaStream_t stream = ctx.stream();
    const unsigned int rot_grid_y = (unsigned int) std::min<int64_t>(n_act_rows, 65535);
    constexpr int WARPS_PER_BLOCK = 4;
    const unsigned int grid_x = (unsigned int) ((out + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    const unsigned int grid_z = (unsigned int) std::min<int>(n_tokens, 65535);

    // Hold the registry mutex through the final kernel enqueue so concurrent
    // unregister or replacement cannot synchronize and free device slabs before
    // these launches are submitted to the stream.
    std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
    const LutVqEntry * ent = lutvq_find_base_locked(src0->data);
    if (!lutvq_entry_matches_base(ent, ctx.device, src0)) {
        return false;
    }

    lutvq_rot_q8_kernel<<<dim3((unsigned int) n_sg, rot_grid_y), dim3(256), 0, stream>>>(
            reinterpret_cast<const float *>(src1->data),
            ent->q256_signs, x_q8_buf.get(), ax_s_buf.get(),
            n_sg, ne11, n_act_rows, src1_s1, src1_s2);
    CUDA_CHECK(cudaGetLastError());

    lutvq_moe_matvec_kernel<0, WARPS_PER_BLOCK>
        <<<dim3(grid_x, (unsigned int) n_expert_used, grid_z), dim3(WARPS_PER_BLOCK * WARP_SIZE), 0, stream>>>(
            reinterpret_cast<const uint8_t *>(ent->base), ent->scales_expert_stride,
            ent->codes, ent->descs, ent->lut_d8, ent->lut_d4, ent->lut_d2,
            nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr,
            x_q8_buf.get(), ax_s_buf.get(),
            reinterpret_cast<const int32_t *>(ids->data),
            reinterpret_cast<float *>(dst->data),
            out, n_sg, ent->n_experts, n_tokens, ne11,
            ids_s0, ids_s1, dst_s1, dst_s2, 0.0f);
    CUDA_CHECK(cudaGetLastError());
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

    const int in            = (int) w_up->ne[0];
    const int out           = (int) w_up->ne[1];
    const int n_expert_used = (int) ids->ne[0];
    const int n_tokens      = (int) src1->ne[2];
    const int ne11          = (int) src1->ne[1];
    const int n_sg          = in / QK_LUCE_LUTVQ;

    ggml_cuda_pool_alloc<int8_t> x_q8_buf(ctx.pool(), xq8_bytes);
    ggml_cuda_pool_alloc<float>  ax_s_buf(ctx.pool(), axs_elems);

    const int64_t ids_s0  = (int64_t) (ids->nb[0] / sizeof(int32_t));
    const int64_t ids_s1  = (int64_t) (ids->nb[1] / sizeof(int32_t));
    const int64_t src1_s1 = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t src1_s2 = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t dst_s1  = (int64_t) (glu->nb[1] / sizeof(float));
    const int64_t dst_s2  = (int64_t) (glu->nb[2] / sizeof(float));
    const float glu_limit = ggml_get_op_params_f32(glu, 2);

    cudaStream_t stream = ctx.stream();
    const unsigned int rot_grid_y = (unsigned int) std::min<int64_t>(n_act_rows, 65535);
    constexpr int WARPS_PER_BLOCK = 4;
    const unsigned int grid_x = (unsigned int) ((out + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    const unsigned int grid_z = (unsigned int) std::min<int>(n_tokens, 65535);

    // Hold the registry mutex through the final kernel enqueue so concurrent
    // unregister or replacement cannot synchronize and free device slabs before
    // these launches are submitted to the stream.
    std::lock_guard<std::recursive_mutex> lock(g_lutvq_mtx);
    const LutVqEntry * pu = lutvq_find_base_locked(w_up->data);
    const LutVqEntry * pg = lutvq_find_base_locked(w_gate->data);
    if (!lutvq_entry_matches_base(pu, ctx.device, w_up) ||
        !lutvq_entry_matches_base(pg, ctx.device, w_gate)) {
        return false;
    }
    // Enforce shared Q256 rotation signs before sharing ROT Q8 activations.
    if (std::memcmp(pu->host_q256_signs, pg->host_q256_signs, 256u) != 0) {
        return false;
    }

    // Both gate & up verified above to share identical Q256 signs: rotate + quantize ONCE.
    lutvq_rot_q8_kernel<<<dim3((unsigned int) n_sg, rot_grid_y), dim3(256), 0, stream>>>(
            reinterpret_cast<const float *>(src1->data),
            pu->q256_signs, x_q8_buf.get(), ax_s_buf.get(),
            n_sg, ne11, n_act_rows, src1_s1, src1_s2);
    CUDA_CHECK(cudaGetLastError());

    lutvq_moe_matvec_kernel<1, WARPS_PER_BLOCK>
        <<<dim3(grid_x, (unsigned int) n_expert_used, grid_z), dim3(WARPS_PER_BLOCK * WARP_SIZE), 0, stream>>>(
            reinterpret_cast<const uint8_t *>(pu->base), pu->scales_expert_stride,
            pu->codes, pu->descs, pu->lut_d8, pu->lut_d4, pu->lut_d2,
            reinterpret_cast<const uint8_t *>(pg->base), pg->scales_expert_stride,
            pg->codes, pg->descs, pg->lut_d8, pg->lut_d4, pg->lut_d2,
            x_q8_buf.get(), ax_s_buf.get(),
            reinterpret_cast<const int32_t *>(ids->data),
            reinterpret_cast<float *>(glu->data),
            out, n_sg, pu->n_experts, n_tokens, ne11,
            ids_s0, ids_s1, dst_s1, dst_s2, glu_limit);
    CUDA_CHECK(cudaGetLastError());
    ++g_lutvq_glu_launches;
    return true;
}

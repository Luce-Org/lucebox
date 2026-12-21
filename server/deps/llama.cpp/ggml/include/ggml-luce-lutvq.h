#pragma once
// Lucechip LUT-VQ (GGML_TYPE_LUCE_LUTVQ = 108) shared binary & math specification.
//
// Format contract (LuceQuant LUT-VQ):
//   - L = 10 shift-register trellis (1024-entry Direct INT8 LUT per (layer, part, supergroup, D))
//   - 1-sided right 256-pt signed FWHT (Q256, seed = 2026)
//   - 128-weight independent reset chunks (2 chunks per 256-weight supergroup)
//   - 8-symbol LSB bit-packing for b_step in {5, 6, 7}; raw bytes for b_step == 8
//   - EXP_BIAS = -27 FP16 supergroup scales (stored as eff_rs * 256.0f in IEEE-754 fp16)
//   - Silicon evaluation: ROT Q8 per-256 supergroup + TW=8 FP16 supergroup accumulation
//
// In GGML, a 3D MoE expert tensor `blk.{L}.ffn_{part}_exps.weight` of type
// GGML_TYPE_LUCE_LUTVQ has shape [in_f, out_f, n_expert], blck_size = 256, type_size = 2:
// its backing tensor payload IS literally the contiguous `scales.f16` array
// (`fp16[n_expert][out_f][in_f / 256]`, zero wasted bytes!). Variable-length packed codes,
// 32-byte per-expert descriptors, Direct INT8 LUTs, and Q256 signs live in companion tensors
// and are bound via `ggml_cuda_lutvq_register_{device,host}`.

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
#include <cmath>
#include <cstring>
#include <algorithm>
extern "C" {
#endif

#define QK_LUCE_LUTVQ              256
#define LUCE_LUTVQ_CHUNK_WEIGHTS   128
#define LUCE_LUTVQ_LUT_SIZE        1024
#define LUCE_LUTVQ_NUM_MODES       9
#define LUCE_LUTVQ_FLAGS_V1        0x03u
#define LUCE_LUTVQ_EXP27_SCALE     256.0f
#define LUCE_LUTVQ_EXP27_INV       (1.0f / 256.0f)

// Mode IDs in ascending bpw order (matches allocation.u8 & index.bin):
//   0: lvq_10  (D=8, b=8, S=4,  1.0625 bpw)
//   1: lvq_125 (D=4, b=5, S=32, 1.3125 bpw)
//   2: lvq_15  (D=4, b=6, S=16, 1.5625 bpw)
//   3: lvq_175 (D=4, b=7, S=8,  1.8125 bpw)
//   4: lvq_20  (D=4, b=8, S=4,  2.0625 bpw)
//   5: lvq_25  (D=2, b=5, S=32, 2.5625 bpw)
//   6: lvq_30  (D=2, b=6, S=16, 3.0625 bpw)
//   7: lvq_35  (D=2, b=7, S=8,  3.5625 bpw)
//   8: lvq_40  (D=2, b=8, S=4,  4.0625 bpw)

// Exact 32-byte little-endian descriptor (`struct.Struct("<QQIIIHBB")`).
#if defined(_MSC_VER)
#pragma pack(push, 1)
#endif
typedef struct
#if !defined(_MSC_VER)
__attribute__((packed))
#endif
luce_lutvq_expert_desc {
    uint64_t codes_offset;   // byte offset in part's codes slab (256B aligned)
    uint64_t scales_offset;  // byte offset in part's scales slab (informational in GGUF)
    uint32_t codes_bytes;    // exact packed code bytes for this expert
    uint32_t scales_bytes;   // exact fp16 scale bytes (out_f * (in_f / 256) * 2)
    uint32_t lut_id;         // part_idx * 3 + d_idx (d_idx: 0 -> D=8, 1 -> D=4, 2 -> D=2)
    uint16_t rotation_id;    // 0 = Q256 (seed 2026)
    uint8_t  mode;           // 0..8
    uint8_t  flags;          // bit0: EXP_BIAS=-27 FP16, bit1: 8-sym LSB pack
} luce_lutvq_expert_desc;
#if defined(_MSC_VER)
#pragma pack(pop)
#endif

typedef struct luce_lutvq_mode_spec {
    uint8_t  D;                     // weights per trellis step (8, 4, or 2)
    uint8_t  b_step;                // bits per step (5, 6, 7, or 8)
    uint8_t  d_idx;                 // 0 -> D=8, 1 -> D=4, 2 -> D=2
    uint8_t  s_mask;                // (1 << (10 - b_step)) - 1
    uint16_t sl_per_chunk;          // 128 / D (16, 32, or 64)
    uint16_t code_bytes_per_chunk;  // (128 / D) * b_step / 8 (16..64)
    uint16_t code_bytes_per_sg;     // 2 * code_bytes_per_chunk (32..128)
} luce_lutvq_mode_spec;

static inline int luce_lutvq_mode_valid(uint8_t mode) {
    return mode < LUCE_LUTVQ_NUM_MODES;
}

static inline luce_lutvq_mode_spec luce_lutvq_get_mode_spec(uint8_t mode) {
    static const luce_lutvq_mode_spec k_specs[LUCE_LUTVQ_NUM_MODES] = {
        /* 0: lvq_10  */ { 8, 8, 0,  3, 16, 16,  32 },
        /* 1: lvq_125 */ { 4, 5, 1, 31, 32, 20,  40 },
        /* 2: lvq_15  */ { 4, 6, 1, 15, 32, 24,  48 },
        /* 3: lvq_175 */ { 4, 7, 1,  7, 32, 28,  56 },
        /* 4: lvq_20  */ { 4, 8, 1,  3, 32, 32,  64 },
        /* 5: lvq_25  */ { 2, 5, 2, 31, 64, 40,  80 },
        /* 6: lvq_30  */ { 2, 6, 2, 15, 64, 48,  96 },
        /* 7: lvq_35  */ { 2, 7, 2,  7, 64, 56, 112 },
        /* 8: lvq_40  */ { 2, 8, 2,  3, 64, 64, 128 },
    };
    return k_specs[mode < LUCE_LUTVQ_NUM_MODES ? mode : 0];
}

static inline uint64_t luce_lutvq_expected_codes_bytes(uint8_t mode, int out_f, int in_f) {
    if (!luce_lutvq_mode_valid(mode) || out_f <= 0 || in_f <= 0 || (in_f % QK_LUCE_LUTVQ) != 0) {
        return 0;
    }
    const luce_lutvq_mode_spec sp = luce_lutvq_get_mode_spec(mode);
    return (uint64_t) out_f * (uint64_t) (in_f / QK_LUCE_LUTVQ) * (uint64_t) sp.code_bytes_per_sg;
}

static inline uint64_t luce_lutvq_expected_scales_bytes(int out_f, int in_f) {
    if (out_f <= 0 || in_f <= 0 || (in_f % QK_LUCE_LUTVQ) != 0) {
        return 0;
    }
    return (uint64_t) out_f * (uint64_t) (in_f / QK_LUCE_LUTVQ) * 2ull;
}

#ifdef __cplusplus
}  // extern "C"

static_assert(sizeof(luce_lutvq_expert_desc) == 32, "luce_lutvq_expert_desc must be 32 bytes");

// ──────────────────── Host IEEE-754 FP16 & Exact Reference Codec ────────────────────

namespace luce::lutvq {

// Exact IEEE-754 binary16 -> binary32 conversion (matches __half2float / np.float16).
static inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even (matches __float2half / np.float16).
static inline uint16_t f32_to_fp16_bits(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = (uint16_t) ((bits >> 16) & 0x8000u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits >= 0x7F800000u) {
        if (abs_bits > 0x7F800000u) {
            return (uint16_t) (sign | 0x7E00u | ((abs_bits & 0x007FFFFFu) >> 13));
        }
        return (uint16_t) (sign | 0x7C00u);
    }
    if (abs_bits >= 0x477FF000u) {
        // Overflow to +/- inf (IEEE-754 RNE threshold is 65520.0f = 0x477FF000; 65504.0f stays 0x7BFF)
        return (uint16_t) (sign | 0x7C00u);
    }
    const int32_t exp = (int32_t) ((abs_bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = abs_bits & 0x007FFFFFu;
    if (exp < -14) {
        // Subnormal or underflow: half of smallest subnormal is 2^-25 (shift == 11).
        // Anything strictly smaller (shift > 11) always rounds to +/-0.0 without shifting >= 32.
        const int shift = -14 - exp;
        if (shift > 11) return sign;
        const uint32_t sig = 0x00800000u | mant;
        const uint32_t round_bit = 1u << (shift + 12);
        const uint32_t sticky_mask = round_bit - 1u;
        uint32_t half_mant = sig >> (shift + 13);
        const bool round_up = ((sig & round_bit) != 0) &&
                              (((sig & sticky_mask) != 0) || ((half_mant & 1u) != 0));
        if (round_up) half_mant++;
        return (uint16_t) (sign | half_mant);
    }
    const uint32_t half_exp = (uint32_t) (exp + 15);
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t half_mant = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant++;
        if (half_mant == 0x0400u) {
            half_mant = 0;
            return (uint16_t) (sign | ((half_exp + 1u) << 10));
        }
    }
    return (uint16_t) (sign | (half_exp << 10) | half_mant);
}

static inline float fp16_round_f32(float f) {
    return fp16_bits_to_f32(f32_to_fp16_bits(f));
}

// TW=8 supergroup term rounding: exact IEEE-754 binary16 RNE for all representable
// magnitudes (|f| <= 65504.0f), while retaining exact FP32 for finite overflows
// (|f| > 65504.0f) so cancelling supergroups never turn finite inputs into (+Inf)+(-Inf)=NaN.
// Non-finite inputs (+/-Inf, NaN) propagate unchanged via fp16_round_f32.
static inline float fp16_round_term_f32(float f) {
    if (std::isfinite(f) && std::fabs(f) > 65504.0f) {
        return f;
    }
    return fp16_round_f32(f);
}

static inline float fmax_nan_host(float a, float b) {
    if (std::isnan(a)) return a;
    if (std::isnan(b)) return b;
    return a > b ? a : b;
}

// In-place unnormalized 256-point Sylvester Walsh-Hadamard transform.
static inline void fwht256_inplace(float v[256]) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

// Compute x_rot = (x @ Q256) and quantize per-256 supergroup to ROT Q8 (exact silicon match).
// Q256[i, j] = signs[i] * H_256[i, j] / 16.0f.
// Matches `lutvq_rot_q8_kernel` bit-for-bit including extreme finite and non-finite inputs:
//   - Huge finite inputs (any finite |raw| > 1e35) use exact 2^-16 FWHT pre-scaling
//   - NaN-preserving amax reduction propagates NaN cleanly
//   - Finite-input FP16 activation-scale overflow clamps to 65504.0f (preventing Inf*0 = NaN
//     on zero-scale weights), while genuine +/-Inf inputs retain ax_s = +Inf
//   - Explicit NaN / Inf handling before integer rounding avoids UB on all inputs
static inline void rot_q8_quantize_host(
        const float * x,
        const int8_t signs[256],
        int n_sg,
        int8_t * x_q8_out,
        float * ax_s_out) {
    float buf[256];
    for (int sg = 0; sg < n_sg; ++sg) {
        const float * xs = x + (size_t) sg * 256;
        bool huge_finite = false;
        bool any_nonfinite = false;
        for (int i = 0; i < 256; ++i) {
            const float raw = xs[i] * (float) signs[i];
            buf[i] = raw;
            if (!std::isfinite(raw)) {
                any_nonfinite = true;
            } else if (std::fabs(raw) > 1.0e35f) {
                huge_finite = true;
            }
        }
        if (huge_finite) {
            for (int i = 0; i < 256; ++i) {
                buf[i] *= (1.0f / 65536.0f);
            }
            fwht256_inplace(buf);
            for (int i = 0; i < 256; ++i) {
                buf[i] *= 4096.0f;
            }
        } else {
            fwht256_inplace(buf);
            for (int i = 0; i < 256; ++i) {
                buf[i] *= 0.0625f;
            }
        }
        float amax = std::fabs(buf[0]);
        for (int i = 1; i < 256; ++i) {
            amax = fmax_nan_host(amax, std::fabs(buf[i]));
        }
        const float ax_s_raw = fp16_round_f32(amax * (1.0f / 127.0f));
        const float ax_s = (!any_nonfinite && !std::isnan(ax_s_raw) && ax_s_raw > 65504.0f)
            ? 65504.0f
            : ax_s_raw;
        ax_s_out[sg] = ax_s;
        int8_t * dst = x_q8_out + (size_t) sg * 256;
        if (std::isnan(ax_s)) {
            std::memset(dst, 0, 256);
        } else if (std::isinf(ax_s)) {
            for (int i = 0; i < 256; ++i) {
                const float v = buf[i];
                dst[i] = std::isnan(v) ? 0 : (v > 0.0f ? 127 : (v < 0.0f ? -127 : 0));
            }
        } else if (ax_s > 0.0f) {
            for (int i = 0; i < 256; ++i) {
                const float v = buf[i];
                int qi = 0;
                if (std::isnan(v)) {
                    qi = 0;
                } else if (v >= 127.0f * ax_s) {
                    qi = 127;
                } else if (v <= -127.0f * ax_s) {
                    qi = -127;
                } else {
                    const float r = std::nearbyint(v / ax_s);
                    qi = (int) std::max(-127.0f, std::min(127.0f, r));
                }
                dst[i] = (int8_t) qi;
            }
        } else {
            std::memset(dst, 0, 256);
        }
    }
}

// Unpack one 128-weight reset chunk into `sl = 128 / D` 10-bit edge indices in [0, 1023].
static inline void unpack_chunk_edges_host(
        const uint8_t * chunk_bytes,
        uint8_t mode,
        uint16_t * edges_out) {
    const luce_lutvq_mode_spec sp = luce_lutvq_get_mode_spec(mode);
    const int sl = (int) sp.sl_per_chunk;
    const int b = (int) sp.b_step;
    const uint32_t u_mask = (1u << b) - 1u;
    const uint32_t s_mask = (uint32_t) sp.s_mask;
    uint32_t prev = 0;
    if (b == 8) {
        for (int t = 0; t < sl; ++t) {
            const uint32_t u = chunk_bytes[t];
            edges_out[t] = (uint16_t) ((prev << 8) | u);
            prev = u & s_mask;
        }
    } else {
        const int n_grp = sl >> 3;
        for (int g = 0; g < n_grp; ++g) {
            const uint8_t * p = chunk_bytes + g * b;
            uint64_t word = 0;
            for (int j = 0; j < b; ++j) {
                word |= ((uint64_t) p[j]) << (8 * j);
            }
            for (int k = 0; k < 8; ++k) {
                const uint32_t u = (uint32_t) ((word >> (k * b)) & u_mask);
                edges_out[(g << 3) + k] = (uint16_t) ((prev << b) | u);
                prev = u & s_mask;
            }
        }
    }
}

// Bit-exact silicon ROT Q8 + TW=8 dot product for one output row of an expert matrix.
static inline float matvec_row_tw8_host(
        const uint8_t * row_codes,
        const uint16_t * row_scales_f16,
        const int8_t * lut,          // [n_sg, 1024, D]
        uint8_t mode,
        int in_f,
        const int8_t * x_q8,         // [in_f]
        const float * ax_s) {        // [in_f / 256]
    const luce_lutvq_mode_spec sp = luce_lutvq_get_mode_spec(mode);
    const int n_sg = in_f / QK_LUCE_LUTVQ;
    const int D = (int) sp.D;
    const int sl = (int) sp.sl_per_chunk;
    const size_t lut_sg_stride = (size_t) LUCE_LUTVQ_LUT_SIZE * (size_t) D;
    uint16_t edges[64];  // max sl_per_chunk is 64 (D=2)

    float acc = 0.0f;
    for (int sg = 0; sg < n_sg; ++sg) {
        const int8_t * C_sg = lut + (size_t) sg * lut_sg_stride;
        const int8_t * xq_sg = x_q8 + (size_t) sg * 256;
        int32_t dot = 0;
        for (int half = 0; half < 2; ++half) {
            const uint8_t * ch_ptr = row_codes + (size_t) (sg * 2 + half) * (size_t) sp.code_bytes_per_chunk;
            unpack_chunk_edges_host(ch_ptr, mode, edges);
            const int8_t * xq_ch = xq_sg + half * 128;
            for (int t = 0; t < sl; ++t) {
                const int8_t * c_vec = C_sg + (size_t) edges[t] * (size_t) D;
                const int8_t * x_vec = xq_ch + t * D;
                for (int d = 0; d < D; ++d) {
                    dot += (int32_t) x_vec[d] * (int32_t) c_vec[d];
                }
            }
        }
        const float eff_rs = fp16_bits_to_f32(row_scales_f16[sg]) * LUCE_LUTVQ_EXP27_INV;
        const float term = fp16_round_term_f32((float) dot * (ax_s[sg] * eff_rs));
        acc += term;
    }
    return acc;
}

// Dequantize one output row in unrotated (standard) coordinates: W_row = W_rot @ Q256^T.
static inline void dequant_row_unrot_host(
        const uint8_t * row_codes,
        const uint16_t * row_scales_f16,
        const int8_t * lut,
        const int8_t signs[256],
        uint8_t mode,
        int in_f,
        float * out_row) {
    const luce_lutvq_mode_spec sp = luce_lutvq_get_mode_spec(mode);
    const int n_sg = in_f / QK_LUCE_LUTVQ;
    const int D = (int) sp.D;
    const int sl = (int) sp.sl_per_chunk;
    const size_t lut_sg_stride = (size_t) LUCE_LUTVQ_LUT_SIZE * (size_t) D;
    uint16_t edges[64];
    float buf[256];

    for (int sg = 0; sg < n_sg; ++sg) {
        const int8_t * C_sg = lut + (size_t) sg * lut_sg_stride;
        const float eff_rs = fp16_bits_to_f32(row_scales_f16[sg]) * LUCE_LUTVQ_EXP27_INV;
        for (int half = 0; half < 2; ++half) {
            const uint8_t * ch_ptr = row_codes + (size_t) (sg * 2 + half) * (size_t) sp.code_bytes_per_chunk;
            unpack_chunk_edges_host(ch_ptr, mode, edges);
            for (int t = 0; t < sl; ++t) {
                const int8_t * c_vec = C_sg + (size_t) edges[t] * (size_t) D;
                for (int d = 0; d < D; ++d) {
                    buf[half * 128 + t * D + d] = (float) c_vec[d] * eff_rs;
                }
            }
        }
        // Apply Q256^T: (W_rot @ Q256^T)[i] = signs[i] * FWHT_256(W_rot)[i] / 16.0f
        fwht256_inplace(buf);
        float * dst = out_row + (size_t) sg * 256;
        for (int i = 0; i < 256; ++i) {
            dst[i] = buf[i] * 0.0625f * (float) signs[i];
        }
    }
}

}  // namespace luce::lutvq
#endif  // __cplusplus

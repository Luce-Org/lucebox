// Test-only CPU reference for the fused chunk-mass GPU kernel (kvflash_fused_mass_cuda.cu).
// Lives strictly under server/test/unit/ (production exact-mass CPU scorers are retired).
#pragma once

#include "common/kvflash_fused_mass_cuda.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

namespace luce::common {

struct KvFlashQkDims {
    int n_layers   = 0;
    int n_q_heads  = 0;
    int n_kv_heads = 0;
    int head_dim   = 0;
};

using KvFlashKSegFn = std::function<const uint8_t *(int c, int l, int h)>;

struct KvFlashExactKeys {
    int           n_chunks     = 0;
    int           chunk_tokens = 0;
    ggml_type     type         = GGML_TYPE_F16;
    KvFlashKSegFn seg;
};

constexpr int kExactTopPlanes = 8;

struct KvFlashMassPlanes {
    std::vector<float> top;
    std::vector<float> max;
};

struct KvFlashExactTiming {
    std::atomic<int64_t> dequant_ns{0}, dot_ns{0}, exp_ns{0};
};

struct KvFlashFusedPartials {
    int nq = 0, planes = 0, chunks = 0;
    std::vector<float> v;
    float & m(int i, int x, int c) { return v[(((size_t)i * planes + x) * chunks + c) * 2]; }
    float & s(int i, int x, int c) { return v[(((size_t)i * planes + x) * chunks + c) * 2 + 1]; }
    float m(int i, int x, int c) const { return v[(((size_t)i * planes + x) * chunks + c) * 2]; }
    float s(int i, int x, int c) const { return v[(((size_t)i * planes + x) * chunks + c) * 2 + 1]; }
};

inline bool kvflash_fused_partials_ref(const KvFlashExactKeys & keys, const KvFlashQkDims & d,
                                       const std::vector<const float *> & qs, KvFlashFusedPartials & out) {
    const int nq = (int)qs.size(), C = keys.n_chunks, ct = keys.chunk_tokens, D = d.head_dim;
    const int group = d.n_kv_heads > 0 ? d.n_q_heads / d.n_kv_heads : 0;
    if (nq == 0 || C <= 0 || ct <= 0 || D <= 0 || group <= 0 || !keys.seg) return false;
    const auto * tt = ggml_get_type_traits(keys.type);
    if (keys.type != GGML_TYPE_F32 && (!tt || !tt->to_float)) return false;
    out.nq = nq; out.planes = d.n_layers * d.n_q_heads; out.chunks = C;
    out.v.assign((size_t)nq * out.planes * C * 2, 0.0f);
    const float scale = 1.0f / std::sqrt((float)D);
    std::vector<float> rows((size_t)ct * D);
    for (int c = 0; c < C; c++)
        for (int l = 0; l < d.n_layers; l++)
            for (int hk = 0; hk < d.n_kv_heads; hk++) {
                const uint8_t * p = keys.seg(c, l, hk);
                const float * kr = nullptr;
                if (p) {
                    if (keys.type == GGML_TYPE_F32) kr = (const float *)p;
                    else { tt->to_float(p, rows.data(), (int64_t)ct * D); kr = rows.data(); }
                }
                for (int i = 0; i < nq; i++)
                    for (int g = 0; g < group; g++) {
                        const int hq = hk * group + g, x = l * d.n_q_heads + hq;
                        if (!kr) { out.m(i, x, c) = -INFINITY; out.s(i, x, c) = 0.0f; continue; }
                        const float * q = qs[(size_t)i] + (size_t)x * D;
                        std::vector<float> lg((size_t)ct);
                        float mx = -INFINITY;
                        for (int t = 0; t < ct; t++) {
                            float dot = 0.0f;
                            for (int j = 0; j < D; j++) dot += q[j] * kr[(size_t)t * D + j];
                            lg[(size_t)t] = dot * scale;
                            mx = std::max(mx, lg[(size_t)t]);
                        }
                        float sum = 0.0f;
                        for (int t = 0; t < ct; t++) sum += std::exp(lg[(size_t)t] - mx);
                        out.m(i, x, c) = mx; out.s(i, x, c) = sum;
                    }
            }
    return true;
}

inline void kvflash_quantize_q8_1(const float * x, int n, int8_t * q, float * d_out) {
    for (int b = 0; b < n / 32; b++) {
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) amax = std::max(amax, std::fabs(x[b * 32 + j]));
        const float d_inv = 127.0f / amax;
        d_out[b] = amax == 0.0f ? 0.0f : 1.0f / d_inv;
        for (int j = 0; j < 32; j++) q[b * 32 + j] = amax == 0.0f ? 0 : (int8_t)std::round(x[b * 32 + j] * d_inv);
    }
}

inline bool kvflash_fused_partials_q8_ref(const KvFlashExactKeys & keys, const KvFlashQkDims & d, int nq, const int8_t * qs8,
                                          const float * qd, KvFlashFusedPartials & out) {
    const int C = keys.n_chunks, ct = keys.chunk_tokens, D = d.head_dim, nblk = D / 32;
    const int group = d.n_kv_heads > 0 ? d.n_q_heads / d.n_kv_heads : 0;
    if (nq <= 0 || C <= 0 || ct <= 0 || D % 32 || group <= 0 || !keys.seg || keys.type != GGML_TYPE_Q8_0) return false;
    out.nq = nq; out.planes = d.n_layers * d.n_q_heads; out.chunks = C;
    out.v.assign((size_t)nq * out.planes * C * 2, 0.0f);
    const float scale = 1.0f / std::sqrt((float)D);
    std::vector<float> lg((size_t)ct);
    for (int c = 0; c < C; c++)
        for (int l = 0; l < d.n_layers; l++)
            for (int hk = 0; hk < d.n_kv_heads; hk++) {
                const uint8_t * p = keys.seg(c, l, hk);
                for (int i = 0; i < nq; i++)
                    for (int g = 0; g < group; g++) {
                        const int x = l * d.n_q_heads + hk * group + g;
                        if (!p) { out.m(i, x, c) = -INFINITY; out.s(i, x, c) = 0.0f; continue; }
                        const size_t qi = (size_t)i * out.planes + x;
                        float mx = -INFINITY;
                        for (int t = 0; t < ct; t++) {
                            float acc = 0.0f;
                            for (int b = 0; b < nblk; b++) {
                                const uint8_t * bk = p + ((size_t)t * nblk + b) * 34;
                                uint16_t dk; std::memcpy(&dk, bk, 2);
                                int isum = 0;
                                for (int j = 0; j < 32; j++) isum += (int)(int8_t)bk[2 + j] * (int)qs8[qi * D + (size_t)b * 32 + j];
                                acc += (ggml_fp16_to_fp32(dk) * qd[qi * nblk + b]) * (float)isum;
                            }
                            lg[(size_t)t] = acc * scale;
                            mx = std::max(mx, lg[(size_t)t]);
                        }
                        float sum = 0.0f;
                        for (int t = 0; t < ct; t++) sum += std::exp(lg[(size_t)t] - mx);
                        out.m(i, x, c) = mx; out.s(i, x, c) = sum;
                    }
            }
    return true;
}

inline void kvflash_fused_reduce_ref(const KvFlashFusedPartials & p, const KvFlashQkDims &,
                                     std::vector<std::vector<float>> & outs, std::vector<KvFlashMassPlanes> & planes) {
    constexpr int K = kExactTopPlanes;
    const int C = p.chunks, LH = p.planes;
    const std::vector<float> zeros((size_t)C, 0.0f);
    outs.assign((size_t)p.nq, zeros);
    planes.assign((size_t)p.nq, KvFlashMassPlanes{zeros, zeros});
    std::vector<float> lse((size_t)C), top((size_t)C * K);
    for (int i = 0; i < p.nq; i++) {
        std::fill(top.begin(), top.end(), 0.0f);
        for (int x = 0; x < LH; x++) {
            float mx = -INFINITY;
            for (int c = 0; c < C; c++) if (p.s(i, x, c) > 0.0f) mx = std::max(mx, p.m(i, x, c));
            if (mx == -INFINITY) continue;
            float Z = 0.0f;
            for (int c = 0; c < C; c++) {
                lse[(size_t)c] = p.s(i, x, c) > 0.0f ? p.s(i, x, c) * std::exp(p.m(i, x, c) - mx) : 0.0f;
                Z += lse[(size_t)c];
            }
            for (int c = 0; c < C; c++) {
                const float m = lse[(size_t)c] / Z;
                outs[(size_t)i][(size_t)c] += m / (float)LH;
                float & mxp = planes[(size_t)i].max[(size_t)c];
                mxp = std::max(mxp, m);
                float * lo = std::min_element(&top[(size_t)c * K], &top[(size_t)c * K] + K);
                *lo = std::max(*lo, m);
            }
        }
        for (int c = 0; c < C; c++) {
            double s = 0.0;
            for (int k = 0; k < K; k++) s += top[(size_t)c * K + k];
            planes[(size_t)i].top[(size_t)c] = (float)(s / std::min(K, LH));
        }
    }
}

// Test-only standalone IEEE-754 fp16 <-> fp32 helpers and host K2 quantizer.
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
        if (abs_bits == 0x7F800000u) return (uint16_t)(sign | 0x7C00u);
        const uint16_t nan_mant = (uint16_t)((bits & 0x007FFFFFu) >> 13);
        return (uint16_t)(sign | 0x7E00u | (nan_mant ? nan_mant : 1u));
    }
    if (abs_bits >= 0x38800000u) {
        const uint32_t lsb = (abs_bits >> 13) & 1u;
        const uint32_t rounded = (abs_bits - 0x38000000u) + 0x00000FFFu + lsb;
        const uint32_t h = rounded >> 13;
        if (h >= 0x7C00u) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | (uint16_t)h);
    }
    if (abs_bits < 0x33000000u) {
        return sign;
    }
    const int exp = (int)(abs_bits >> 23) - 127;
    const uint32_t shift = (uint32_t)(-14 - exp) + 13u;
    const uint32_t sig = (abs_bits & 0x007FFFFFu) | 0x00800000u;
    const uint32_t halfway = 1u << (shift - 1u);
    const uint32_t rem = sig & ((1u << shift) - 1u);
    uint32_t q = sig >> shift;
    if (rem > halfway || (rem == halfway && (q & 1u))) ++q;
    return (uint16_t)(sign | (uint16_t)q);
}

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

inline bool kvflash_k2_upload_chunk(
        ggml_tensor * k2_tensor, size_t slot_offset_bytes,
        const void * host_k2, size_t bytes) {
    if (!k2_tensor || !host_k2 || bytes == 0 ||
        slot_offset_bytes + bytes > ggml_nbytes(k2_tensor)) {
        return false;
    }
    ggml_backend_tensor_set(k2_tensor, host_k2, slot_offset_bytes, bytes);
    return true;
}

}  // namespace luce::common

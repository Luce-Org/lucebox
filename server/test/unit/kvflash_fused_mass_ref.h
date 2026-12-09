// Test-only CPU reference for the fused chunk-mass GPU kernel (kvflash_fused_mass_cuda.cu).
// Lives strictly under server/test/unit/ (production exact-mass CPU scorers are retired).
#pragma once

#include "ggml.h"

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

}  // namespace luce::common

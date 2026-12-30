// Universal, tokenizer-agnostic, domain-agnostic vocabulary priority ranking
// via Softmax Anti-Cone geometry.
//
// Under cross-entropy training, the ~85-90% rare/unused rows of a large output
// projection concentrate along the negative mean hidden direction, so the
// vocabulary mean vector `mean_w = (1/V) * sum_i W_out[i]` points into the
// rare-token cone. High-frequency tokens across all languages, code, and math
// point anti-parallel to `mean_w`, so sorting rows by `dot(W_out[i], mean_w)`
// ascending recovers 95-100% of active generation tokens at 32K rows purely
// from frozen model weights -- with zero corpus files, zero tokenizer ID
// assumptions, and zero new environment variables.
//
// Self-calibrating fallback: when anisotropy `||mean_w||_2 / median(||w_i||_2)`
// is below 0.05 (isotropic or synthetic test matrices), falls back to canonical
// 0..V-1 order.
#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace luce::common {

// Pure host ranking helper (unit-testable without a GPU).
// Places unique valid `required` IDs first, then fills up to `min(budget, n_vocab)`
// tokens in ascending `scores[id]` order (tie-breaking by id ascending, pushing
// non-finite scores last). If `scores == nullptr`, uses canonical 0..n_vocab-1.
inline std::vector<int32_t> anticone_rank_scores(
        const float * scores,
        int n_vocab,
        int budget,
        const std::vector<int32_t> & required) {
    if (n_vocab <= 0 || budget <= 0) return {};
    const int target = std::min(n_vocab, budget);
    std::vector<uint8_t> used((size_t) n_vocab, 0);
    std::vector<int32_t> out;
    out.reserve((size_t) target);

    for (int32_t id : required) {
        if (id >= 0 && id < n_vocab && !used[(size_t) id] && (int) out.size() < target) {
            used[(size_t) id] = 1;
            out.push_back(id);
        }
    }
    if ((int) out.size() >= target) return out;

    if (!scores) {
        for (int32_t id = 0; id < n_vocab && (int) out.size() < target; ++id) {
            if (!used[(size_t) id]) {
                used[(size_t) id] = 1;
                out.push_back(id);
            }
        }
        return out;
    }

    std::vector<int32_t> rest;
    rest.reserve((size_t) n_vocab - out.size());
    for (int32_t id = 0; id < n_vocab; ++id) {
        if (!used[(size_t) id]) rest.push_back(id);
    }
    const size_t need = (size_t) target - out.size();
    auto cmp = [scores](int32_t a, int32_t b) {
        const float sa = scores[(size_t) a];
        const float sb = scores[(size_t) b];
        const bool fa = std::isfinite(sa);
        const bool fb = std::isfinite(sb);
        if (fa != fb) return fa;
        if (!fa) return a < b;
        if (sa != sb) return sa < sb;
        return a < b;
    };
    if (need < rest.size()) {
        std::nth_element(rest.begin(), rest.begin() + (std::ptrdiff_t) need, rest.end(), cmp);
        std::sort(rest.begin(), rest.begin() + (std::ptrdiff_t) need, cmp);
        out.insert(out.end(), rest.begin(), rest.begin() + (std::ptrdiff_t) need);
    } else {
        std::sort(rest.begin(), rest.end(), cmp);
        out.insert(out.end(), rest.begin(), rest.end());
    }
    return out;
}

inline bool anticone_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

// Compute Anti-Cone vocabulary shortlist directly from frozen output projection
// weights `w_out` ([n_embd, >= n_vocab]) residing on `backend`.
// Runs in ~1-3 ms once at model/slot initialization and works on any standard
// ggml quantized or floating-point type supported by ggml_mul_mat + to_float.
inline std::vector<int32_t> anticone_rank_vocab(
        ggml_backend_t backend,
        ggml_tensor * w_out,
        int n_vocab,
        int budget,
        const std::vector<int32_t> & required) {
    if (!backend || !w_out || !w_out->buffer || n_vocab <= 0 || budget <= 0 ||
        w_out->ne[0] <= 0 || w_out->ne[1] < n_vocab ||
        w_out->ne[2] != 1 || w_out->ne[3] != 1 ||
        !ggml_is_contiguous(w_out) || !anticone_type_supported(w_out->type)) {
        return anticone_rank_scores(nullptr, n_vocab, budget, required);
    }

    const int64_t n_embd = w_out->ne[0];
    const size_t row_bytes = (size_t) w_out->nb[1];
    const ggml_type_traits * traits = ggml_get_type_traits(w_out->type);
    const bool is_f32 = (w_out->type == GGML_TYPE_F32);
    if (!is_f32 && (!traits || !traits->to_float)) {
        return anticone_rank_scores(nullptr, n_vocab, budget, required);
    }

    // Sample up to 4096 rows uniformly across [0, n_vocab) in <= 128 evenly spaced
    // slabs of 32 rows (or exact full scan when n_vocab <= 4096) so D2H stays < 1 ms
    // while resisting prefix-sorted / clustered vocabulary layouts.
    constexpr int kSlabs = 128;
    constexpr int kRowsPerSlab = 32;
    const int total_slabs = (n_vocab <= kSlabs * kRowsPerSlab)
        ? (n_vocab + kRowsPerSlab - 1) / kRowsPerSlab
        : kSlabs;
    std::vector<uint8_t> slab_raw((size_t) kRowsPerSlab * row_bytes);
    std::vector<float> row_f32((size_t) n_embd);
    std::vector<double> mean_d((size_t) n_embd, 0.0);
    std::vector<float> row_norms;
    row_norms.reserve((size_t) std::min(n_vocab, kSlabs * kRowsPerSlab));

    for (int s = 0; s < total_slabs; ++s) {
        const int64_t row0 = (n_vocab <= kSlabs * kRowsPerSlab)
            ? (int64_t) s * kRowsPerSlab
            : ((total_slabs == 1)
                ? 0
                : (int64_t) s * (int64_t) (n_vocab - kRowsPerSlab) / (int64_t) (total_slabs - 1));
        const int cnt = (int) std::min<int64_t>(kRowsPerSlab, (int64_t) n_vocab - row0);
        if (cnt <= 0) continue;
        ggml_backend_tensor_get(w_out, slab_raw.data(),
                                (size_t) row0 * row_bytes, (size_t) cnt * row_bytes);
        for (int r = 0; r < cnt; ++r) {
            const uint8_t * src = slab_raw.data() + (size_t) r * row_bytes;
            if (is_f32) {
                std::memcpy(row_f32.data(), src, (size_t) n_embd * sizeof(float));
            } else {
                traits->to_float(src, row_f32.data(), n_embd);
            }
            double sq = 0.0;
            bool finite = true;
            for (int64_t d = 0; d < n_embd; ++d) {
                const float v = row_f32[(size_t) d];
                if (!std::isfinite(v)) { finite = false; break; }
                sq += (double) v * (double) v;
            }
            if (!finite) continue;
            for (int64_t d = 0; d < n_embd; ++d) {
                mean_d[(size_t) d] += (double) row_f32[(size_t) d];
            }
            row_norms.push_back((float) std::sqrt(sq));
        }
    }
    if (row_norms.size() < 32) {
        return anticone_rank_scores(nullptr, n_vocab, budget, required);
    }

    const double inv_n = 1.0 / (double) row_norms.size();
    std::vector<float> mean_f32((size_t) n_embd);
    double mean_sq = 0.0;
    for (int64_t d = 0; d < n_embd; ++d) {
        const double v = mean_d[(size_t) d] * inv_n;
        mean_f32[(size_t) d] = (float) v;
        mean_sq += v * v;
    }
    const double mean_norm = std::sqrt(mean_sq);
    std::nth_element(row_norms.begin(),
                     row_norms.begin() + (std::ptrdiff_t) (row_norms.size() / 2),
                     row_norms.end());
    const double med_norm = (double) row_norms[row_norms.size() / 2];

    // Self-calibrating anisotropy check: skip ranking on isotropic / synthetic weights.
    if (!(med_norm > 0.0) || (mean_norm / med_norm) < 0.05) {
        return anticone_rank_scores(nullptr, n_vocab, budget, required);
    }

    // One-shot matvec: dots = w_out @ mean_f32 ([w_out->ne[1], 1] F32) on `backend`.
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false) + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return anticone_rank_scores(nullptr, n_vocab, budget, required);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16, false);
    ggml_tensor * mean_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
    ggml_set_input(mean_t);
    ggml_tensor * dots_t = ggml_mul_mat(ctx, w_out, mean_t);
    if (!ggml_backend_supports_op(backend, dots_t)) {
        ggml_free(ctx);
        return anticone_rank_scores(nullptr, n_vocab, budget, required);
    }
    ggml_set_output(dots_t);
    ggml_build_forward_expand(gf, dots_t);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    std::vector<float> dots;
    if (alloc && ggml_gallocr_alloc_graph(alloc, gf)) {
        ggml_backend_tensor_set(mean_t, mean_f32.data(), 0, (size_t) n_embd * sizeof(float));
        if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
            dots.resize((size_t) n_vocab);
            ggml_backend_tensor_get(dots_t, dots.data(), 0, (size_t) n_vocab * sizeof(float));
        }
    }
    if (alloc) ggml_gallocr_free(alloc);
    ggml_free(ctx);

    if ((int) dots.size() != n_vocab) {
        return anticone_rank_scores(nullptr, n_vocab, budget, required);
    }
    return anticone_rank_scores(dots.data(), n_vocab, budget, required);
}

}  // namespace luce::common

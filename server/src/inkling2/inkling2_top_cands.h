// Subop 32 returns count, maximum, GPU denominator, padding and up to 256
// (logit, global token) pairs in arbitrary order. The denominator is rounded
// and skips very small terms. It cannot certify a nucleus boundary.
#pragma once

#include "common/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace luce::common {

inline constexpr int kInkling2TopCandsRow = 516;
inline constexpr int kInkling2TopCandsMax = 256;
inline constexpr float kInkling2TopCandsSpan = 12.0f;

using Inkling2Distribution = std::vector<std::pair<float, int>>;

inline bool inkling2_can_use_candidates(const SamplerCfg & cfg) {
    return cfg.temp > 0 && std::isfinite(cfg.temp) && cfg.min_p <= 0 &&
           cfg.rep_pen <= 1 && cfg.freq_pen == 0 && cfg.pres_pen == 0 && !cfg.constraint;
}

namespace detail {

inline bool inkling2_parse_top_cands(const int32_t * row, int vocab, const SamplerCfg & cfg,
                                     std::pair<int, float> (&entries)[kInkling2TopCandsMax],
                                     int & out_count, float & out_peak) {
    if (!row || !inkling2_can_use_candidates(cfg)) return false;
    const int count = row[0];
    if (count <= 0 || count > kInkling2TopCandsMax || count > vocab) return false;
    float peak, z;
    std::memcpy(&peak, row + 1, sizeof(float));
    std::memcpy(&z, row + 2, sizeof(float));
    if (!std::isfinite(peak) || !std::isfinite(z) || !(z > 0)) return false;

    float high = -INFINITY;
    for (int i = 0; i < count; ++i) {
        auto & e = entries[i];
        e.first = row[5 + 2 * i];
        std::memcpy(&e.second, row + 4 + 2 * i, sizeof(float));
        if (e.first < 0 || e.first >= vocab || !std::isfinite(e.second)) return false;
        high = std::max(high, e.second);
    }
    if (high != peak) return false;
    // Dense local IDs must preserve global ID order for the sampler's tie rule.
    std::sort(entries, entries + count);
    for (int i = 1; i < count; ++i) {
        if (entries[i - 1].first == entries[i].first) return false;
    }
    out_count = count;
    out_peak = peak;
    return true;
}

// Upper bound on any omitted token's logit from subop 32's threshold
// (covering both fused and separately rounded subtraction).
inline float inkling2_cut_upper_bound(float peak, float temp) {
    const float t = std::max(temp, 1e-6f);
    return std::max(peak - kInkling2TopCandsSpan * t, std::fma(-kInkling2TopCandsSpan, t, peak));
}

inline double inkling2_exp_double_upper(float x, float inv, float maxv) {
    return std::max(std::exp((double) x * inv - maxv),
                    std::exp(std::fma((double) x, (double) inv, -(double) maxv)));
}

inline double inkling2_exp_float_upper(float x, float inv, float maxv) {
    return std::max((double) std::exp(x * inv - maxv),
                    (double) std::exp(std::fma(x, inv, -maxv)));
}

} // namespace detail

// Certify the exact same distribution as sampler_distribution(), matching its
// weight-based ranking for unrestricted top_p and float softmax for top_k.
inline bool inkling2_top_cands_distribution(const int32_t * row, int vocab, const SamplerCfg & cfg,
                                            Inkling2Distribution & out) {
    out.clear();
    std::pair<int, float> entries[kInkling2TopCandsMax];
    int count = 0;
    float peak = -INFINITY;
    if (!detail::inkling2_parse_top_cands(row, vocab, cfg, entries, count, peak)) return false;

    const bool top_k = cfg.top_k > 0 && cfg.top_k < vocab;
    if (count == vocab || (top_k && cfg.top_k <= count)) {
        // With exactly k entries the sentinel keeps the sampler on its top_k
        // branch. It cannot survive the cut.
        float logits[kInkling2TopCandsMax + 1];
        for (int i = 0; i < count; ++i) logits[i] = entries[i].second;
        logits[count] = -INFINITY;
        sampler_distribution(logits, count + (count < vocab), cfg, {}, out);
        for (auto & p : out) p.second = entries[p.second].first;
        return !out.empty();
    }

    if (!(cfg.top_p > 0 && cfg.top_p < 1)) return false;
    const float cut = detail::inkling2_cut_upper_bound(peak, cfg.temp);
    const float inv = 1.0f / std::max(cfg.temp, 1e-3f);
    const float maxv = peak * inv;
    const int n = top_k ? cfg.top_k : vocab;
    const double eps = 8.0 * n * std::numeric_limits<double>::epsilon();

    if (top_k) {
        std::sort(entries, entries + count, [](auto a, auto b) {
            return a.second > b.second || (a.second == b.second && a.first < b.first);
        });
        double sum = 0;
        const double w0 = std::exp(entries[0].second * inv - maxv);
        sum = w0;
        for (int i = 1; i < count; ++i) sum += std::exp(entries[i].second * inv - maxv);
        const double omitted_max = detail::inkling2_exp_float_upper(cut, inv, maxv);
        const double upper = sum + (n - count) * omitted_max;
        if (!(sum > 0) || !std::isfinite(upper)) return false;
        // Normalization to float BEFORE top_p depends on missing weights.
        // Only a guaranteed singleton is independent of that rounding.
        if ((float) (w0 / (upper * (1 + eps))) < cfg.top_p) return false;
        out.emplace_back(1.0f, entries[0].first);
        return true;
    }

    // Unrestricted top_p in sampler_distribution ranks exponentiated double
    // weights (breaking ties by lowest token ID) and normalizes in double.
    std::pair<double, int> ranked[kInkling2TopCandsMax];
    double sum = 0;
    for (int i = 0; i < count; ++i) {
        const double w = std::exp((double) entries[i].second * inv - maxv);
        ranked[i] = {w, entries[i].first};
        sum += w;
    }
    std::sort(ranked, ranked + count, [](auto a, auto b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    const double omitted_max = detail::inkling2_exp_double_upper(cut, inv, maxv);
    const double upper = sum + (vocab - count) * omitted_max;
    if (!(sum > 0) || !std::isfinite(upper)) return false;

    double prefix = 0;
    for (int i = 0; i < count; ++i) {
        prefix += ranked[i].first;
        if (prefix < cfg.top_p * sum * (1 - eps)) continue;
        if (prefix < cfg.top_p * upper * (1 + eps)) return false;
        // No omitted token may tie with or outrank any kept nucleus entry.
        if (!(ranked[i].first > omitted_max)) return false;
        // nucleus_cutoff's std::sort uses value-only comparisons and leaves
        // tied retained elements in unspecified order. Fall back when any two
        // retained entries tie so vector order and CDF draws match bit-for-bit.
        for (int j = 1; j <= i; ++j) {
            if (!(ranked[j - 1].first > ranked[j].first)) return false;
        }
        // Beyond 4096 survivors sampler_distribution partitions the nucleus and
        // sums weights in another order. Certify full_sort by bounding every
        // omitted weight below its prefilter threshold tau.
        const double tau_lo = (1.0 - cfg.top_p) * sum * (1 - eps) / vocab;
        if (i > 0 && vocab > 4096 && omitted_max >= tau_lo) return false;
        for (int j = 0; j <= i; ++j) {
            out.emplace_back((float) (ranked[j].first / prefix), ranked[j].second);
        }
        return true;
    }
    return false;
}

// Certify the exact same probabilities and draw order as sample_logits()
// (draw_after_cut): raw-logit ranking with double weights for the nucleus cut,
// followed by float softmax normalization without extra top_k+top_p re-rounding.
inline bool inkling2_top_cands_sample_distribution(const int32_t * row, int vocab,
                                                   const SamplerCfg & cfg,
                                                   Inkling2Distribution & out) {
    out.clear();
    // When sample_logits() dispatches to the GPU softmax/sampling kernels
    // (e.g. unrestricted top_p with LUCE_GPU_SAMPLE=1), float-normalized GPU
    // probabilities can cross a nucleus cut differently from host double math;
    // fall back to sample_logits() directly.
    if (!sample_logits_host_only(cfg, vocab)) return false;
    std::pair<int, float> entries[kInkling2TopCandsMax];
    int count = 0;
    float peak = -INFINITY;
    if (!detail::inkling2_parse_top_cands(row, vocab, cfg, entries, count, peak)) return false;

    const bool top_k = cfg.top_k > 0 && cfg.top_k < vocab;
    const bool need_top_p = cfg.top_p > 0 && cfg.top_p < 1;
    const float inv = 1.0f / std::max(cfg.temp, 1e-3f);
    const float maxv = peak * inv;

    if (count == vocab && !top_k && !need_top_p) {
        double Z = 0.0;
        float pf[kInkling2TopCandsMax];
        for (int i = 0; i < count; ++i) {
            pf[i] = std::exp(entries[i].second * inv - maxv);
            Z += pf[i];
        }
        if (!(Z > 0.0) || !std::isfinite(Z)) return false;
        for (int i = 0; i < count; ++i) out.emplace_back((float) (pf[i] / Z), entries[i].first);
        return true;
    }

    std::sort(entries, entries + count, [](auto a, auto b) {
        return a.second > b.second || (a.second == b.second && a.first < b.first);
    });

    if (top_k && cfg.top_k <= count) {
        const int k = cfg.top_k;
        double Z = 0.0;
        float pf[kInkling2TopCandsMax];
        for (int i = 0; i < k; ++i) {
            pf[i] = std::exp(entries[i].second * inv - maxv);
            Z += pf[i];
        }
        if (!(Z > 0.0) || !std::isfinite(Z)) return false;
        for (int i = 0; i < k; ++i) pf[i] = (float) (pf[i] / Z);
        int cut = k;
        if (need_top_p) {
            double cum = 0.0;
            for (int i = 0; i < k; ++i) {
                cum += pf[i];
                if (cum >= cfg.top_p) { cut = i + 1; break; }
            }
        }
        for (int i = 0; i < cut; ++i) out.emplace_back(pf[i], entries[i].first);
        return !out.empty();
    }

    if (!need_top_p) return false;
    const float cut_bound = detail::inkling2_cut_upper_bound(peak, cfg.temp);
    const int n = top_k ? cfg.top_k : vocab;
    const double eps = 8.0 * n * std::numeric_limits<double>::epsilon();

    if (top_k) {
        double sum = 0.0;
        const double w0 = std::exp(entries[0].second * inv - maxv);
        sum = w0;
        for (int i = 1; i < count; ++i) sum += std::exp(entries[i].second * inv - maxv);
        const double omitted_max = detail::inkling2_exp_float_upper(cut_bound, inv, maxv);
        const double upper = sum + (n - count) * omitted_max;
        if (!(sum > 0.0) || !std::isfinite(upper)) return false;
        if ((float) (w0 / (upper * (1 + eps))) < cfg.top_p) return false;
        out.emplace_back(1.0f, entries[0].first);
        return true;
    }

    double w[kInkling2TopCandsMax], sum = 0.0;
    for (int i = 0; i < count; ++i) {
        sum += (w[i] = std::exp((double) entries[i].second * inv - maxv));
    }
    const double omitted_max = (count == vocab)
        ? 0.0
        : detail::inkling2_exp_double_upper(cut_bound, inv, maxv);
    const double upper = sum + (vocab - count) * omitted_max;
    if (!(sum > 0.0) || !std::isfinite(upper)) return false;

    double prefix = 0.0;
    for (int i = 0; i < count; ++i) {
        prefix += w[i];
        if (prefix < cfg.top_p * sum * (1 - eps)) continue;
        if (prefix < cfg.top_p * upper * (1 + eps)) return false;
        if (count < vocab && !(entries[i].second > cut_bound)) return false;
        // nucleus_cutoff uses value-only std::sort without an ID tie-breaker
        // inside [0, cut); require strictly decreasing retained logits so the
        // order of kept entries and identical-RNG draws match bit-for-bit.
        for (int j = 1; j <= i; ++j) {
            if (!(entries[j - 1].second > entries[j].second)) return false;
        }
        // If distinct raw logits collapse to equal float weights at the cut
        // boundary, CPU and GPU sample_logits tie-breaking can diverge; fall
        // back to sample_logits directly.
        if (i + 1 < count && entries[i].second != entries[i + 1].second &&
            !(std::exp(entries[i].second * inv - maxv) >
              std::exp(entries[i + 1].second * inv - maxv))) {
            return false;
        }
        // For cut <= 32, draw_after_cut's nucleus_cutoff keeps lo == 0 on every
        // vocabulary size and finishes with std::sort over [0, hi) descending.
        if (vocab > 64 && i >= 32) return false;
        double Zf = 0.0;
        float pf[kInkling2TopCandsMax];
        for (int j = 0; j <= i; ++j) {
            pf[j] = std::exp(entries[j].second * inv - maxv);
            Zf += pf[j];
        }
        if (!(Zf > 0.0) || !std::isfinite(Zf)) return false;
        for (int j = 0; j <= i; ++j) out.emplace_back((float) (pf[j] / Zf), entries[j].first);
        return true;
    }
    return false;
}

// Compatibility for the DSpark drafter.
inline bool inkling2_top_cands_weights(const int32_t * row, int vocab, const SamplerCfg & cfg,
                                       std::vector<std::pair<double, int32_t>> & out) {
    Inkling2Distribution dist;
    const bool ok = inkling2_top_cands_distribution(row, vocab, cfg, dist);
    out.assign(dist.begin(), dist.end());
    return ok;
}

} // namespace luce::common

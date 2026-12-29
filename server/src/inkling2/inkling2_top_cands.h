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

// Certify the same distribution as sampler_distribution, including its
// different rounding rules for top_k and unrestricted softmax.
inline bool inkling2_top_cands_distribution(const int32_t * row, int vocab, const SamplerCfg & cfg,
                                             Inkling2Distribution & out) {
    out.clear();
    if (!row || !inkling2_can_use_candidates(cfg)) return false;
    const int count = row[0];
    if (count <= 0 || count > kInkling2TopCandsMax || count > vocab) return false;
    float peak, z;
    std::memcpy(&peak, row + 1, sizeof(float));
    std::memcpy(&z, row + 2, sizeof(float));
    if (!std::isfinite(peak) || !std::isfinite(z) || !(z > 0)) return false;

    std::pair<int, float> entries[kInkling2TopCandsMax];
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
    float logits[kInkling2TopCandsMax + 1];
    for (int i = 0; i < count; ++i) {
        if (i && entries[i - 1].first == entries[i].first) return false;
        logits[i] = entries[i].second;
    }
    const bool top_k = cfg.top_k > 0 && cfg.top_k < vocab;
    if (count == vocab || (top_k && cfg.top_k <= count)) {
        // With exactly k entries the sentinel keeps the sampler on its top_k
        // branch. It cannot survive the cut.
        logits[count] = -INFINITY;
        sampler_distribution(logits, count + (count < vocab), cfg, {}, out);
        for (auto & p : out) p.second = entries[p.second].first;
        return !out.empty();
    }

    if (!(cfg.top_p > 0 && cfg.top_p < 1)) return false;
    // Bound the weight of *every* missing token from the kernel's logit
    // threshold (allow either a fused or a separately rounded subtraction).
    const float t = std::max(cfg.temp, 1e-6f);
    const float cut = std::max(peak - kInkling2TopCandsSpan * t, std::fma(-kInkling2TopCandsSpan, t, peak));
    const float inv = 1.0f / std::max(cfg.temp, 1e-3f);
    const float maxv = peak * inv;
    const auto weight = [&](float x) -> double {
        return top_k ? std::exp(x * inv - maxv) : std::exp((double) x * inv - maxv);
    };
    const int n = top_k ? cfg.top_k : vocab;
    std::sort(entries, entries + count, [](auto a, auto b) {
        return a.second > b.second || (a.second == b.second && a.first < b.first);
    });
    double w[kInkling2TopCandsMax], sum = 0;
    for (int i = 0; i < count; ++i) sum += (w[i] = weight(entries[i].second));
    const double omitted_max = weight(cut);
    const double upper = sum + (n - count) * omitted_max;
    if (!(sum > 0) || !std::isfinite(upper)) return false;
    // Cover summation in any order, including the partitioned nucleus cut.
    const double eps = 8.0 * n * std::numeric_limits<double>::epsilon();
    if (top_k) {
        // Normalization to float BEFORE top_p depends on missing weights.
        // Only a guaranteed singleton is independent of that rounding.
        if ((float) (w[0] / (upper * (1 + eps))) < cfg.top_p) return false;
        out.emplace_back(1.0f, entries[0].first);
        return true;
    }
    double prefix = 0;
    for (int i = 0; i < count; ++i) {
        prefix += w[i];
        if (prefix < cfg.top_p * sum * (1 - eps)) continue;
        if (prefix < cfg.top_p * upper * (1 + eps)) return false;
        // Beyond 4096 survivors the sampler can partition the nucleus and
        // sum its weights in another order. Certify the same sorted sum by
        // bounding every omitted weight below its prefilter threshold.
        const double tau_lo = (1.0 - cfg.top_p) * sum * (1 - eps) / vocab;
        if (i > 0 && vocab > 4096 && omitted_max >= tau_lo) return false;
        for (int j = 0; j <= i; ++j) out.emplace_back((float) (w[j] / prefix), entries[j].first);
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

#pragma once

#include "common/output_constraint.h"
#include "common/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace luce::common {

// Sampled verify of a deterministic chain draft. The target draws each
// position from its own sampler; a drafted token is kept while it equals the
// draw. Every committed token is then a single target draw at its position,
// so the output follows autoregressive sampling exactly, and the draft only
// decides how far one verify goes.

// LUCE_SAMPLED_VERIFY: 1 turns sampled verify on, 0 turns it off (sampled
// requests then decode one token at a time); unset or any other value keeps
// the backend's default, which is on where it was measured.
inline bool sampled_verify_switch(bool default_on) {
    const char * e = std::getenv("LUCE_SAMPLED_VERIFY");
    if (e != nullptr && std::strcmp(e, "1") == 0) return true;
    if (e != nullptr && std::strcmp(e, "0") == 0) return false;
    return default_on;
}

// Whether a lane's sampler lets it join a batched chain round. A greedy lane
// verifies by argmax; a sampled lane only with sampled verify on. A grammar
// masks one position at a time, which a block verify cannot honour (the
// scheduler already keeps such lanes out).
inline bool chain_sampler_spec_capable(const SamplerCfg & cfg,
                                       bool sampled_verify) {
    if (!cfg.needs_logit_processing()) return true;
    return sampled_verify && !cfg.constraint;
}

struct SampledVerifyWalk {
    int     accepted = 1;  // the root plus the drafts that matched a draw
    int32_t bonus = -1;    // the draw that ended the walk; -1 when all matched
};

// rows[i] holds the target's logits after tokens[0..i]; tokens[0] is the root,
// already a target sample. Row i is drawn and tokens[i + 1] kept while it
// equals the draw, so a walk that ends at a bonus drew rows 0..accepted - 1.
// stops(token, position) ends the walk at a draw the caller will rewrite at
// that position (an EOS the min-token floor replaces), matching or not, so
// the rewrite applies once, as in autoregressive decoding. history is the
// penalty history before the root; the walk appends the root and each kept
// draft, so every draw sees the history autoregressive sampling would.
// cfg.constraint is at the position of tokens[0] (the commit point has not
// kept it yet); the walk draws from a snapshot it advances over the root and
// each kept draft, so every draw sees the grammar state decoding would.
//
// draw(i, cfg, history, rng) samples row i as sample_logits would, or returns
// -1 when the row cannot be read (the walk then returns accepted 0). The walk
// draws a row only when it reaches it, so a caller can leave the rows after
// the first mismatch on the device, or draw from each row's top candidates.
template <typename Draw, typename Stops>
inline SampledVerifyWalk sampled_verify_walk_draws(
        Draw draw, int width, const int32_t * tokens,
        const SamplerCfg & cfg, std::vector<int32_t> & history,
        std::mt19937_64 & rng, Stops stops) {
    SampledVerifyWalk walk;
    SamplerCfg round = cfg;
    if (round.constraint) {
        round.constraint = cfg.constraint->snapshot();
        round.constraint->accept(tokens[0]);
    }
    history.push_back(tokens[0]);
    for (int i = 0; i + 1 < width; ++i) {
        const int32_t token = draw(i, static_cast<const SamplerCfg &>(round), history, rng);
        if (token < 0) return SampledVerifyWalk{0, -1};
        if (token != tokens[i + 1] || stops(token, i + 1)) {
            walk.bonus = token;
            break;
        }
        history.push_back(token);
        if (round.constraint) round.constraint->accept(token);
        ++walk.accepted;
    }
    return walk;
}

// The same walk over rows already on the host: rows[i] at rows + i * vocab.
template <typename Stops>
inline SampledVerifyWalk sampled_verify_walk(
        const float * rows, int vocab, int width, const int32_t * tokens,
        const SamplerCfg & cfg, std::vector<int32_t> & history,
        std::mt19937_64 & rng, Stops stops) {
    return sampled_verify_walk_draws(
        [rows, vocab](int i, const SamplerCfg & round, std::vector<int32_t> & h,
                      std::mt19937_64 & r) {
            return sample_logits(
                rows + static_cast<size_t>(i) * static_cast<size_t>(vocab),
                vocab, round, h, r);
        },
        width, tokens, cfg, history, rng, stops);
}

inline SampledVerifyWalk sampled_verify_walk(
        const float * rows, int vocab, int width, const int32_t * tokens,
        const SamplerCfg & cfg, std::vector<int32_t> & history,
        std::mt19937_64 & rng) {
    return sampled_verify_walk(rows, vocab, width, tokens, cfg, history, rng,
                               [](int32_t, int) { return false; });
}

// Greedy verify of a chain draft under a grammar (cfg.greedy_under_constraint(),
// cfg.constraint at the position of the root tokens[0]). argmax[i] is the
// target's argmax of row i, the logits after tokens[0..i]. Where the grammar
// rejects it, row(i, vocab) returns the row's logits (null when they cannot
// be read) and the sampler picks the token as autoregressive decoding does.
// The walk rewrites argmax[i] with that token for every row it reaches (the
// last one included) and returns how many tokens it keeps, the root and the
// drafts that equal it, as the unconstrained greedy accept does; 0 when a
// row could not be read.
template <typename Row>
inline int constrained_greedy_walk(int32_t * argmax, int width, const int32_t * tokens,
                                   const SamplerCfg & cfg, Row row) {
    SamplerCfg round = cfg;
    round.constraint = cfg.constraint->snapshot();
    OutputConstraint & grammar = *round.constraint;
    grammar.accept(tokens[0]);
    static const std::vector<int32_t> no_history;  // greedy: no penalties
    std::mt19937_64 unused_rng;                     // greedy: no draws
    int accepted = 1;
    for (int i = 0; i < width; ++i) {
        if (!grammar.allows(argmax[i])) {
            int vocab = 0;
            const float * logits = row(i, vocab);
            if (logits == nullptr) return 0;
            argmax[i] = sample_logits(logits, vocab, round, no_history, unused_rng);
        }
        if (i + 1 == width || tokens[i + 1] != argmax[i]) break;
        grammar.accept(argmax[i]);
        ++accepted;
    }
    return accepted;
}

// The token after the first `kept` committed tokens (root included), which
// the next round feeds as its root. When the walk drew the row of the kept
// tip, that draw is the sample there, and drawing again would spend a second
// uniform on the position:
// - kept < accepted (a clamp cut the walk's prefix): the draw at row
//   kept - 1 matched tokens[kept];
// - kept == accepted with a bonus: the bonus (fast rollback leaves it
//   uncommitted).
// Otherwise nothing was drawn at the tip: every draft matched, or the bonus
// itself was committed (kept == accepted + 1), and draw(kept - 1) samples the
// tip's row once. Any min-token floor on the result is the caller's.
template <typename Draw>
inline int32_t sampled_verify_next(const SampledVerifyWalk & walk,
                                   const int32_t * tokens, int kept,
                                   Draw draw) {
    if (kept <= 0) return -1;
    if (kept < walk.accepted) return tokens[kept];
    if (kept == walk.accepted && walk.bonus >= 0) return walk.bonus;
    return draw(kept - 1);
}

// ── Lossless Stochastic Speculative Sampling (Leviathan et al. / Chen et al.) ──
//
// When drafting from a distribution q and verifying against target distribution p,
// accepting a draft d ~ q with probability min(1, p(d) / q(d)) and otherwise
// drawing from the residual norm(max(0, p - q)) emits every token with exact
// target marginal probability p(x), regardless of how q approximates p.
//
// Stochastic speculative drafting applies to unseeded sampled requests
// (temp > 0, no grammar, not effectively greedy) so seeded and greedy
// requests keep bit-for-bit autoregressive parity.
inline bool stochastic_spec_eligible(const SamplerCfg & cfg) {
    if (cfg.seeded() || cfg.temp <= 0.0f || cfg.constraint != nullptr) return false;
    const bool effective_greedy =
        cfg.top_k == 1 && cfg.rep_pen <= 1.0f &&
        cfg.freq_pen == 0.0f && cfg.pres_pen == 0.0f;
    return !effective_greedy;
}

// Build a normalized sparse probability distribution directly from GPU top-k
// candidates (values and token ids in arbitrary order).
//
// When `has_expert` is true, entries [0, k_per_split) come from the target
// vocab shard and [k_per_split, n_cand) come from the expert vocab shard; every
// omitted vocabulary token has logit <= max(floor_target, floor_expert).
//
// When `require_exact` is true (target distribution p), returns false unless
// every candidate is finite, in-range, deduplicated, and the omitted tail is
// provably excluded by either:
//   (a) min_p > 0 with max_logit + log(min(min_p, 1)) > floor_all, or
//   (b) min_p <= 0 with 0 < top_k < n_cand and top_k-th logit > floor_all.
// Callers then fall back to full-row sampler_distribution().
//
// When `require_exact` is false (draft distribution q), any valid finite
// candidate distribution is exact under Leviathan/Chen rejection sampling.
inline bool topk_sampler_distribution(
        const float * vals, const int32_t * ids,
        int n_cand, int k_per_split, bool has_expert,
        int vocab, const SamplerCfg & cfg, bool require_exact,
        std::vector<std::pair<float, int>> & out) {
    out.clear();
    if (!vals || !ids || n_cand <= 0 || vocab <= 0 ||
        cfg.temp <= 0.0f || cfg.constraint != nullptr) {
        return false;
    }
    if (has_expert && (k_per_split <= 0 || k_per_split >= n_cand)) {
        return false;
    }

    float max_l = -std::numeric_limits<float>::infinity();
    float floor_t = std::numeric_limits<float>::infinity();
    float floor_e = std::numeric_limits<float>::infinity();
    for (int i = 0; i < n_cand; ++i) {
        const float v = vals[i];
        const int32_t id = ids[i];
        if (!std::isfinite(v) || id < 0 || id >= vocab) return false;
        if (v > max_l) max_l = v;
        if (has_expert && i >= k_per_split) {
            if (v < floor_e) floor_e = v;
        } else {
            if (v < floor_t) floor_t = v;
        }
    }
    const float floor_all = has_expert ? std::max(floor_t, floor_e) : floor_t;

    const bool has_min_p = cfg.min_p > 0.0f;
    const bool has_top_k = cfg.top_k > 0 && cfg.top_k < vocab;
    const bool has_top_p = cfg.top_p > 0.0f && cfg.top_p < 1.0f;
    const float min_p_thr = has_min_p
        ? (max_l + std::log(std::min(cfg.min_p, 1.0f)))
        : -std::numeric_limits<float>::infinity();

    if (require_exact && has_min_p && !(min_p_thr > floor_all)) {
        return false;
    }
    if (require_exact && !has_min_p && (!has_top_k || cfg.top_k >= n_cand)) {
        return false;
    }

    out.reserve((size_t) n_cand);
    for (int i = 0; i < n_cand; ++i) {
        if (!has_min_p || vals[i] >= min_p_thr) {
            out.push_back({vals[i], (int) ids[i]});
        }
    }
    if (out.empty()) return false;

    // Reject duplicate candidate IDs (O(n log n) over small candidate set).
    std::sort(out.begin(), out.end(),
              [](const std::pair<float, int> & a, const std::pair<float, int> & b) {
                  return a.second != b.second ? a.second < b.second : a.first > b.first;
              });
    for (size_t i = 1; i < out.size(); ++i) {
        if (out[i].second == out[i - 1].second) {
            out.clear();
            return false;
        }
    }

    const auto ranks_before = [](const std::pair<float, int> & a,
                                 const std::pair<float, int> & b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };

    if (has_top_k && (int) out.size() > cfg.top_k) {
        std::partial_sort(out.begin(), out.begin() + cfg.top_k, out.end(), ranks_before);
        if (require_exact && !has_min_p && !(out[(size_t) cfg.top_k - 1].first > floor_all)) {
            out.clear();
            return false;
        }
        out.resize((size_t) cfg.top_k);
    } else {
        if (require_exact && !has_min_p) {
            out.clear();
            return false;
        }
        if (has_top_p) {
            std::sort(out.begin(), out.end(), ranks_before);
        }
    }

    const float inv_t = 1.0f / std::max(1e-3f, cfg.temp);
    float max_kept = -std::numeric_limits<float>::infinity();
    for (const auto & e : out) {
        if (e.first > max_kept) max_kept = e.first;
    }
    const float maxv = max_kept * inv_t;
    thread_local std::vector<double> wd;
    wd.resize(out.size());
    double Z = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double w = std::exp((double) out[i].first * inv_t - maxv);
        wd[i] = w;
        Z += w;
    }
    if (!std::isfinite(Z) || !(Z > 0.0)) {
        out.clear();
        return false;
    }

    if (has_top_p) {
        const double target = (double) cfg.top_p * Z;
        double cum = 0.0;
        size_t cut = out.size();
        for (size_t i = 0; i < out.size(); ++i) {
            cum += wd[i];
            if (cum >= target) {
                cut = i + 1;
                break;
            }
        }
        out.resize(cut);
        wd.resize(cut);
        double Zc = 0.0;
        for (double w : wd) Zc += w;
        if (!std::isfinite(Zc) || !(Zc > 0.0)) {
            out.clear();
            return false;
        }
        Z = Zc;
    }

    for (size_t i = 0; i < out.size(); ++i) {
        out[i].first = (float) (wd[i] / Z);
    }
    return true;
}

// One lossless Leviathan/Chen accept-or-residual step for a single draft token.
// Returns true if `draft_tok` is accepted (out_token = draft_tok), or false if
// rejected and `out_token` was drawn from norm(max(0, p - q)). Returns false
// with out_token = -1 only if `p_dist` is empty.
inline bool stochastic_spec_accept_or_residual(
        int32_t draft_tok,
        const std::vector<std::pair<float, int>> & p_dist,
        const std::vector<std::pair<float, int>> & q_dist,
        int vocab,
        std::mt19937_64 & rng,
        int32_t & out_token) {
    if (p_dist.empty() || vocab <= 0) {
        out_token = -1;
        return false;
    }
    thread_local std::vector<float> q_lut;
    if ((int) q_lut.size() < vocab) {
        q_lut.assign((size_t) vocab, 0.0f);
    }
    struct LutGuard {
        std::vector<float> & lut;
        const std::vector<std::pair<float, int>> & dist;
        int n_vocab;
        ~LutGuard() {
            for (const auto & e : dist) {
                if (e.second >= 0 && e.second < n_vocab) {
                    lut[(size_t) e.second] = 0.0f;
                }
            }
        }
    } guard{q_lut, q_dist, vocab};

    for (const auto & qe : q_dist) {
        if (qe.second >= 0 && qe.second < vocab &&
            std::isfinite(qe.first) && qe.first > 0.0f) {
            q_lut[(size_t) qe.second] = qe.first;
        }
    }

    const float q_d = (draft_tok >= 0 && draft_tok < vocab) ? q_lut[(size_t) draft_tok] : 0.0f;
    float p_d = 0.0f;
    for (const auto & pe : p_dist) {
        if (pe.second == draft_tok && std::isfinite(pe.first) && pe.first > 0.0f) {
            p_d = pe.first;
            break;
        }
    }

    std::uniform_real_distribution<double> unif(0.0, 1.0);
    if (q_d > 0.0f && p_d > 0.0f && unif(rng) * (double) q_d < (double) p_d) {
        out_token = draft_tok;
        return true;
    }

    thread_local std::vector<std::pair<float, int>> res_dist;
    res_dist.clear();
    double rsum = 0.0;
    for (const auto & pe : p_dist) {
        if (pe.second < 0 || pe.second >= vocab || !std::isfinite(pe.first)) continue;
        const float diff = pe.first - q_lut[(size_t) pe.second];
        if (diff > 0.0f) {
            res_dist.push_back({diff, pe.second});
            rsum += (double) diff;
        }
    }
    out_token = (rsum > 0.0)
        ? sampler_draw(res_dist, unif(rng))
        : sampler_draw(p_dist, unif(rng));
    return false;
}

}  // namespace luce::common

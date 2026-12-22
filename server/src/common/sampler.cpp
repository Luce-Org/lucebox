// Shared CPU sampler chain. See sampler.h for the protocol overview.

#include "sampler.h"

#include "output_constraint.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>

#ifdef LUCE_HAVE_GPU_SAMPLER
#include "geometric_sampler_cuda.h"
#endif

namespace luce::common {

namespace {
// The order of every top_k cut: the higher logit first, the lower id on ties. A cut and its order then do not
// depend on the sort implementation, so a device top-k can reproduce them (sample_logits_top).
bool ranks_before(const std::pair<float, int> & a, const std::pair<float, int> & b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
}

// Greedy with no penalty configured: sample_logits_chain scans the host row for its maximum.
bool greedy_scan(const SamplerCfg & cfg) {
    return cfg.temp <= 0.0f && cfg.rep_pen <= 1.0f && cfg.freq_pen == 0.0f && cfg.pres_pen == 0.0f;
}

#ifdef LUCE_HAVE_GPU_SAMPLER
// The two GPU paths sample_logits_chain may take; sample_logits_host_only
// reads the same decisions.
bool gpu_full_sample_path(const SamplerCfg & cfg) {
    return gpu_sampler_enabled() && gpu_sampler_supports(cfg);
}
bool gpu_probs_path(const SamplerCfg & cfg, int vocab) {
    const bool need_top_k = cfg.top_k > 0 && cfg.top_k < vocab;
    const bool need_top_p = cfg.top_p > 0.0f && cfg.top_p < 1.0f;
    return cfg.temp > 0.0f && need_top_p && !need_top_k && gpu_sampler_enabled();
}
#endif

// Binary search (quickselect via std::nth_element) for the smallest index
// `cut` such that the descending-by-value prefix cand[0,cut) has cumulative
// mass >= target, where "mass" of an element is given by `mass_of`. At each
// level, partitioning [lo,hi) at its midpoint puts exactly the top (mid-lo)
// elements of that range into [lo,mid) (in some order) — whichever half still
// contains the boundary is recursed into and the other is discarded. Mutates
// `cand` in place; only the final small base-case range ends up sorted, since
// order doesn't matter for the caller's draw, only which elements make the
// cut. Each level's cost is proportional to its (shrinking) range, so total
// work is O(cand.size()), not O(cand.size() log cand.size()) like a full sort,
// regardless of where the cutoff lands.
template <typename Mass, typename MassFn>
size_t nucleus_cutoff(std::vector<std::pair<Mass, int>> & cand, double target, MassFn mass_of,
                      bool full_sort = false) {
    constexpr size_t kBaseCase = 64;
    const auto desc = [](const auto & a, const auto & b) { return a.first > b.first; };
    size_t lo = 0, hi = cand.size();
    while (!full_sort && hi - lo > kBaseCase) {
        const size_t mid = lo + (hi - lo) / 2;
        std::nth_element(cand.begin() + lo, cand.begin() + mid, cand.begin() + hi, desc);
        double mass = 0.0;
        for (size_t i = lo; i < mid; i++) mass += mass_of(cand[i]);
        if (mass >= target) {
            hi = mid;        // cutoff lies within [lo, mid)
        } else {
            target -= mass;  // [lo, mid) fully included; keep searching [mid, hi)
            lo = mid;
        }
    }
    // Base case: small enough range left, sort it and walk the exact cumulative
    // cutoff (cand[0, lo) is already fully confirmed included from above).
    std::sort(cand.begin() + lo, cand.begin() + hi, desc);
    size_t cut = hi;
    double cum = 0.0;
    for (size_t i = lo; i < hi; i++) {
        cum += mass_of(cand[i]);
        if (cum >= target) { cut = i + 1; break; }
    }
    // Break a tie at the cut by lowest ID, as for top_k. The first excluded
    // entry is either in the sorted range or the pivot that set hi. Equal
    // masses can span earlier partitions, so collect them on both sides.
    if (cut < cand.size() && cand[cut - 1].first == cand[cut].first) {
        const Mass edge = cand[cut].first;
        const auto mid = cand.begin() + cut;
        const auto first = std::partition(cand.begin(), mid,
                                          [edge](const auto & c) { return c.first > edge; });
        const auto last = std::partition(mid, cand.end(),
                                         [edge](const auto & c) { return c.first == edge; });
        std::nth_element(first, mid, last,
                         [](const auto & a, const auto & b) { return a.second < b.second; });
    }
    return cut;
}

// Draws a token from `cand`, whose .first fields are proportional
// probabilities (need not already sum to 1 or be sorted). `r_uniform` is a
// pre-drawn uniform in [0,1) supplied by the caller (drawn once per
// sample_logits call) so every path — GPU, GPU-assisted top_p, or CPU —
// consumes the same single RNG value.
int draw_from_weights(const std::vector<std::pair<float, int>> & cand, double r_uniform) {
    double Z = 0.0;
    for (auto & c : cand) Z += c.first;
    const double r = r_uniform * Z;
    double acc = 0.0;
    for (auto & c : cand) {
        acc += c.first;
        if (r <= acc) return c.second;
    }
    return cand.back().second;
}

#ifdef LUCE_HAVE_GPU_SAMPLER
// Given probabilities the GPU already computed (penalties + softmax(temp)
// applied, summing to ~1) for a pure top_p (no top_k) config, find the
// nucleus and draw. Skips all exp()/Z bookkeeping the raw-logit path needs,
// since the input is already normalized.
//
// Only worth calling for top_p without top_k: top_k's CPU cost is already
// cheap (partial_sort scales with k, not vocab — measured ~270-300us at
// vocab=151936), so a GPU round trip (kernel + D2H copy, ~500-800us) makes it
// slower, not faster. top_p's CPU cost without top_k is dominated by
// nucleus_cutoff's O(vocab) std::nth_element passes regardless of who
// computed the input probabilities, so skipping the CPU-side exp() pass here
// is a net win (measured ~1.4x faster end-to-end at vocab=151936).
int sample_from_gpu_probs(std::vector<float> & probs, double top_p, double r_uniform) {
    thread_local std::vector<std::pair<float, int>> cand;
    cand.resize(probs.size());
    for (size_t i = 0; i < probs.size(); i++) cand[i] = {probs[i], (int)i};

    double Z = 0.0;
    for (auto & c : cand) Z += c.first;
    const double target = top_p * Z;
    const size_t cut = nucleus_cutoff(cand, target, [](auto & c){ return (double)c.first; });
    cand.resize(cut);

    return draw_from_weights(cand, r_uniform);
}
#endif

// Repetition penalty, then the frequency and presence penalties, applied to
// the logit `logit_at(token)` refers to. sample_logits and
// sampler_distribution both use it, so the speculative verifier's rows see
// exactly the logits the AR draw does.
template <typename LogitAt>
void apply_sampler_penalties(const SamplerCfg & cfg, const int32_t * history,
                             size_t history_len, int vocab, LogitAt logit_at) {
    if (!history || history_len == 0 || cfg.rep_window <= 0) return;
    const bool do_rep = cfg.rep_pen > 1.0f;
    const bool do_add = cfg.freq_pen != 0.0f || cfg.pres_pen != 0.0f;
    if (!do_rep && !do_add) return;

    const size_t win = std::min<size_t>(history_len, static_cast<size_t>(cfg.rep_window));
    const int32_t * src = history + (history_len - win);

    // Sort the window's valid tokens to count occurrences in one pass; the
    // thread-local buffer stops allocating once it has seen the longest window.
    thread_local std::vector<int32_t> buf_storage;
    if (buf_storage.size() < win) buf_storage.resize(win);
    int32_t * buf = buf_storage.data();
    size_t n = 0;
    for (size_t i = 0; i < win; ++i) {
        const int32_t t = src[i];
        if (t >= 0 && t < vocab) buf[n++] = t;
    }
    if (n == 0) return;
    std::sort(buf, buf + n);
    for (size_t i = 0; i < n;) {
        const int32_t t = buf[i];
        size_t j = i + 1;
        while (j < n && buf[j] == t) ++j;
        const int count = static_cast<int>(j - i);
        float & l = logit_at(t);
        if (do_rep) {
            l = (l > 0.0f) ? l / cfg.rep_pen : l * cfg.rep_pen;
        }
        if (do_add) {
            l -= cfg.freq_pen * count;
            l -= cfg.pres_pen;
        }
        i = j;
    }
}

int draw_after_cut(std::vector<std::pair<float, int>> & cand, const SamplerCfg & cfg, bool need_top_k,
                   bool need_top_p, double r_uniform);

int sample_logits_chain(const float * logits_in,
                        int vocab,
                        const SamplerCfg & cfg,
                        const int32_t * history,
                        size_t history_len,
                        std::mt19937_64 & rng) {
    // Greedy with no penalty to apply: the highest logit, the lowest id on ties (as the CPU chain below and the
    // GPU kernel pick). The row is already on the host, so one scan beats both the candidate copy below and the
    // GPU path, which uploads the whole row again (a vocab-wide copy per sampled row, over PCIe on a discrete
    // card) to scan it there.
    if (vocab > 0 && (greedy_scan(cfg) || (cfg.temp <= 0.0f && history_len == 0))) {
        int best = 0;
        float best_v = -INFINITY;
        for (int i = 0; i < vocab; ++i) {
            const float v = logits_in[i];
            if (std::isfinite(v) && v > best_v) {
                best_v = v;
                best = i;
            }
        }
        return best;
    }
    // Draw the single uniform up front, exactly once, and only when we will
    // actually sample (temp>0; greedy returns before any draw). It is then
    // threaded through every path below — the full-GPU draw, the GPU-assisted
    // top_p draw, and the CPU draw all consume this same value — so the RNG
    // stream advances identically no matter which path resolves the token
    // (including a GPU→CPU fallback), keeping decode reproducible whether the
    // GPU sampler is on or off.
    double r_uniform = 0.0;
    if (cfg.temp > 0.0f) {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        r_uniform = u(rng);
    }

#ifdef LUCE_HAVE_GPU_SAMPLER
    auto fill_gpu_hist = [&](std::vector<int32_t> & out) {
        out.clear();
        const bool has_pen = cfg.rep_pen > 1.0f || cfg.freq_pen != 0.0f || cfg.pres_pen != 0.0f;
        if (!history || history_len == 0 || !has_pen || cfg.rep_window <= 0) return;
        const size_t win = std::min<size_t>(history_len, static_cast<size_t>(cfg.rep_window));
        out.assign(history + (history_len - win), history + history_len);
    };
    // GPU path (on by default; set LUCE_GPU_SAMPLE=0 to disable). top_k>0,
    // top_p in (0,1) (both unsupported on the GPU, see geometric_sampler_cuda.h),
    // and any CUDA error return -1 and fall through to the CPU chain below.
    if (gpu_full_sample_path(cfg)) {
        thread_local std::vector<int32_t> gpu_hist;
        fill_gpu_hist(gpu_hist);
        const int g = geometric_sample_logits_cuda(logits_in, vocab, cfg, gpu_hist, r_uniform,
                                         /*logits_on_device=*/false);
        if (g >= 0) return g;
    }
#endif
    const bool need_top_k = cfg.top_k > 0 && cfg.top_k < vocab;
    const bool need_top_p = cfg.top_p > 0.0f && cfg.top_p < 1.0f;

#ifdef LUCE_HAVE_GPU_SAMPLER
    // Reaching here means the GPU either can't fully handle this config
    // (top_k/top_p above) or is disabled. For pure top_p (no top_k), the GPU
    // can still compute the shared, vocab-wide penalty+softmax prefix and
    // hand back normalized probabilities, letting the CPU skip straight to
    // nucleus_cutoff — worth it because that search's O(vocab) cost dominates
    // regardless of who computed its input. top_k (with or without top_p) is
    // deliberately excluded: its CPU cost is already cheap (partial_sort
    // scales with k, not vocab), so the GPU round trip would make it slower,
    // not faster (measured regression, not just "no win").
    if (gpu_probs_path(cfg, vocab)) {
        thread_local std::vector<float> gpu_probs;
        gpu_probs.resize((size_t) vocab);
        thread_local std::vector<int32_t> gpu_hist;
        fill_gpu_hist(gpu_hist);
        if (geometric_compute_probs_cuda(logits_in, vocab, cfg, gpu_hist,
                                         gpu_probs.data(), /*logits_on_device=*/false)) {
            return sample_from_gpu_probs(gpu_probs, cfg.top_p, r_uniform);
        }
        // else: fall through to the full CPU chain below.
    }
#endif

    // temp=0 → deterministic argmax (after penalties have been applied).
    // Independent of top_k/top_p: copy only the float logits (half the bytes of
    // (float, int) pairs) into a thread-local buffer, apply penalties, and scan.
    // Ties go to the lowest token id (max_element returns the first maximum).
    if (cfg.temp <= 0.0f) {
        thread_local std::vector<float> z;
        z.assign(logits_in, logits_in + vocab);
        apply_sampler_penalties(cfg, history, history_len, vocab,
                                [&](int t) -> float & { return z[(size_t) t]; });
        int best = 0;
        float best_v = -INFINITY;
        for (int i = 0; i < vocab; ++i) {
            const float v = z[(size_t) i];
            if (std::isfinite(v) && v > best_v) {
                best_v = v;
                best = i;
            }
        }
        return best;
    }

    thread_local std::vector<std::pair<float, int>> cand;
    const bool has_penalties = history && history_len > 0 && cfg.rep_window > 0 &&
        (cfg.rep_pen > 1.0f || cfg.freq_pen != 0.0f || cfg.pres_pen != 0.0f);
    if (cfg.min_p > 0.0f && !has_penalties) {
        // Fast exact min_p pre-filter: find max over contiguous floats and collect
        // only surviving tokens instead of materializing/compacting all `vocab` pairs.
        float max_logit = -INFINITY;
        for (int i = 0; i < vocab; i++) {
            const float v = logits_in[i];
            if (std::isfinite(v) && v > max_logit) max_logit = v;
        }
        if (!std::isfinite(max_logit)) return 0;
        const float threshold = max_logit + std::log(std::min(cfg.min_p, 1.0f));
        cand.clear();
        for (int i = 0; i < vocab; i++) {
            const float v = logits_in[i];
            if (std::isfinite(v) && v >= threshold) cand.emplace_back(v, i);
        }
        if (cand.empty()) return 0;
    } else {
        cand.resize((size_t) vocab);
        for (int i = 0; i < vocab; i++) cand[(size_t) i] = {logits_in[i], i};

        // cand[i] is still token i here.
        apply_sampler_penalties(cfg, history, history_len, vocab,
                                [&](int t) -> float & { return cand[(size_t) t].first; });
        for (auto & c : cand) {
            if (!std::isfinite(c.first)) c.first = -INFINITY;
        }

        // Min-p: drop tokens whose softmax probability is below min_p times the
        // peak probability. On pre-temperature logits that is logit < max + log(p)
        // (llama.cpp and vLLM both filter raw logits this way). Filtering before
        // top_k/top_p keeps the surviving candidates' order intact.
        if (cfg.min_p > 0.0f) {
            float max_logit = -INFINITY;
            for (const auto & c : cand) {
                if (std::isfinite(c.first) && c.first > max_logit) max_logit = c.first;
            }
            if (!std::isfinite(max_logit)) return 0;
            const float threshold = max_logit + std::log(std::min(cfg.min_p, 1.0f));
            cand.erase(std::remove_if(cand.begin(), cand.end(),
                                      [&](const auto & c) { return !(c.first >= threshold); }),
                       cand.end());
            if (cand.empty()) return 0;
        }
    }

    // Only sort/truncate when top_k or top_p actually need it. Softmax and the
    // inverse-CDF draw below are order-independent, so the common case (plain
    // temperature sampling, no truncation) skips sorting entirely.
    const bool cut_top_k = need_top_k && (size_t) cfg.top_k < cand.size();
    if (cut_top_k) {
        std::partial_sort(cand.begin(), cand.begin() + cfg.top_k, cand.end(), ranks_before);
        cand.resize(cfg.top_k);
    }
    return draw_after_cut(cand, cfg, cut_top_k, need_top_p, r_uniform);
}

// The chain after the top_k cut: softmax(temp), top_p, the draw. `cand` holds the top_k candidates in rank order
// when need_top_k, otherwise the whole row.
int draw_after_cut(std::vector<std::pair<float, int>> & cand, const SamplerCfg & cfg, bool need_top_k,
                   bool need_top_p, double r_uniform) {
    if (cand.empty()) return 0;
    const float inv_t = 1.0f / std::max(1e-3f, cfg.temp);
    const float maxv_logit = need_top_k
        ? cand.front().first
        : std::max_element(cand.begin(), cand.end(),
                           [](auto & a, auto & b){ return a.first < b.first; })->first;
    if (!std::isfinite(maxv_logit)) return 0;
    const float maxv = maxv_logit * inv_t;

    if (need_top_p && !need_top_k) {
        // Nucleus cutoff over the full (untruncated) vocab. Z is the true
        // full-vocab softmax denominator (one O(vocab) exp() pass, needed
        // regardless to know the absolute mass threshold).
        double Z = 0.0;
        for (auto & c : cand) Z += std::exp((double)c.first * inv_t - maxv);
        const double target = (double)cfg.top_p * Z;
        const size_t cut = nucleus_cutoff(cand, target, [&](auto & c) {
            return std::exp((double)c.first * inv_t - maxv);
        });
        cand.resize(cut);
    }

    double Z = 0.0;
    thread_local std::vector<float> probs;
    probs.resize(cand.size());
    for (size_t i = 0; i < cand.size(); i++) {
        probs[i] = std::exp(cand[i].first * inv_t - maxv);
        Z       += probs[i];
    }
    for (auto & p : probs) p = (float)(p / Z);

    // top_k+top_p combined: cut the already top_k-truncated (and thus
    // already-sorted) subset further to the top_p nucleus within it.
    if (need_top_p && need_top_k) {
        double cum = 0.0;
        size_t cut = probs.size();
        for (size_t i = 0; i < probs.size(); i++) {
            cum += probs[i];
            if (cum >= cfg.top_p) { cut = i + 1; break; }
        }
        probs.resize(cut); cand.resize(cut);
    }

    // Draw from the final candidate set. Same CDF walk as draw_from_weights
    // above (it renormalizes internally, which is a no-op cost here since
    // probs already sums to ~1) — reuse it instead of re-deriving the same
    // loop a second time.
    for (size_t i = 0; i < cand.size(); i++) cand[i].first = probs[i];
    return draw_from_weights(cand, r_uniform);
}

}  // namespace

bool sample_logits_is_argmax(const SamplerCfg & cfg) {
    return greedy_scan(cfg) && !cfg.constraint;
}

bool gpu_argmax_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LUCE_GPU_ARGMAX");
        return e == nullptr || e[0] != '0';
    }();
    return on;
}

int sample_logits_top_n(const SamplerCfg & cfg, int vocab) {
    // A sampled top_k draw or a penalized greedy draw, no grammar, and penalties that can only
    // lower a logit: an outside token then stays at or below the candidates' floor.
    if (cfg.constraint || (cfg.temp > 0.0f && cfg.min_p > 0.0f) ||
        cfg.freq_pen < 0.0f || cfg.pres_pen < 0.0f) {
        return 0;
    }
    const bool penalized = cfg.rep_pen > 1.0f || cfg.freq_pen > 0.0f || cfg.pres_pen > 0.0f;
    if (cfg.temp <= 0.0f) {
        // Pure unpenalized greedy uses device argmax directly (sample_logits_is_argmax).
        // Penalized greedy only needs enough top candidates to settle the winning token (cut = 1).
        return (penalized && 32 < vocab) ? 32 : 0;
    }
    if (cfg.top_k <= 0 || cfg.top_k >= vocab) {
        return 0;
    }
    // Penalized candidates can drop out of the top_k: keep twice as many then. Always keep more than that: the
    // value below the cut tells a tie at the cut from a clean one (with exactly top_k, no draw could settle).
    const int need = penalized ? 2 * cfg.top_k : cfg.top_k;
    int n = 32;
    while (n <= need) n *= 2;
    return n <= 2048 && n < vocab ? n : 0;
}

int sample_logits_top(const float * vals, const int32_t * ids, int n, int vocab, const SamplerCfg & cfg,
                      const int32_t * history, size_t history_len, std::mt19937_64 & rng) {
    const int need = sample_logits_top_n(cfg, vocab);
    if (need == 0 || n < need || n >= vocab) return -1;
    thread_local std::vector<std::pair<float, int>> cand;
    cand.resize((size_t) n);
    float floor = INFINITY;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(vals[i])) return -1;   // the whole row's chain decides how nonfinite logits rank
        cand[(size_t) i] = {vals[i], (int) ids[i]};
        floor = std::min(floor, vals[i]);
    }
    float outside = 0.0f;   // a token outside the candidates: its penalized logit stays at or below floor
    apply_sampler_penalties(cfg, history, history_len, vocab, [&](int t) -> float & {
        for (auto & c : cand) {
            if (c.second == t) return c.first;
        }
        return outside;
    });
    for (const auto & c : cand) {
        if (!std::isfinite(c.first)) return -1;
    }
    if (cfg.temp <= 0.0f) {
        const auto best = std::min_element(cand.begin(), cand.end(), ranks_before);
        return (best->first > floor) ? best->second : -1;
    }
    std::partial_sort(cand.begin(), cand.begin() + cfg.top_k, cand.end(), ranks_before);
    // Settled when the cut's last entry is above floor: every token outside is at or below it. At floor, an
    // outside token could tie it and rank before it by id.
    if (!(cand[(size_t) cfg.top_k - 1].first > floor)) return -1;
    cand.resize((size_t) cfg.top_k);
    // The chain's one uniform, drawn as sample_logits_chain draws it.
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double r_uniform = u(rng);
    const bool need_top_p = cfg.top_p > 0.0f && cfg.top_p < 1.0f;
    return draw_after_cut(cand, cfg, true, need_top_p, r_uniform);
}

bool sample_logits_host_only(const SamplerCfg & cfg, int vocab) {
#ifdef LUCE_HAVE_GPU_SAMPLER
    return greedy_scan(cfg) || (!gpu_full_sample_path(cfg) && !gpu_probs_path(cfg, vocab));
#else
    (void) cfg;
    (void) vocab;
    return true;
#endif
}

int sample_logits(const float * logits_in,
                  int vocab,
                  const SamplerCfg & cfg,
                  const int32_t * history,
                  size_t history_len,
                  std::mt19937_64 & rng) {
    const int token = sample_logits_chain(logits_in, vocab, cfg, history, history_len, rng);
    OutputConstraint * constraint = cfg.constraint.get();
    if (!constraint || !constraint->engaged() || constraint->allows(token)) return token;
    // The grammar rejects the draw: draw again from the tokens it allows
    // (llama.cpp's grammar rejection sampling). With temperature and
    // penalties alone this is exactly the masked distribution; top_k and
    // top_p rank before the mask, so tokens the unmasked draw could reach
    // weigh a little more than the masked chain would give them, in exchange
    // for not masking the whole vocabulary every step. A rejected draw is
    // the request writing its reply, so the redraw keeps to the reply and
    // leaves a tool call out, unless a tool call is all the grammar allows.
    thread_local std::vector<float> masked;
    masked.assign(logits_in, logits_in + vocab);
    if (constraint->mask(masked.data(), vocab, /*content_only=*/true) == 0) {
        masked.assign(logits_in, logits_in + vocab);
        if (constraint->mask(masked.data(), vocab) == 0) return token;
    }
    return sample_logits_chain(masked.data(), vocab, cfg, history, history_len, rng);
}

void sampler_distribution(const float * logits_in,
                          int vocab,
                          const SamplerCfg & cfg,
                          const int32_t * history,
                          size_t history_len,
                          std::vector<std::pair<float, int>> & cand) {
    // Same chain as sample_logits (penalties, top_k, temperature, top_p). The
    // no-top_k path computes each exponential once in double, as
    // sample_logits' cutoff does, keeps only the tokens at or above a mass
    // bound tau that the nucleus cannot extend below, and sorts those
    // (nucleus_cutoff when more than 4096 survive): the verifier builds this
    // for up to five rows per speculative step over the full vocabulary.
    if (vocab <= 0) {
        cand.clear();
        return;
    }
    thread_local std::vector<float> z;
    thread_local std::vector<double> zd;
    z.assign(logits_in, logits_in + vocab);
    if (cfg.constraint && cfg.constraint->engaged()) cfg.constraint->mask(z.data(), vocab);
    apply_sampler_penalties(cfg, history, history_len, vocab, [&](int t) -> float & { return z[(size_t) t]; });
    for (float & v : z) {
        if (!std::isfinite(v)) v = -INFINITY;
    }
    int survivors = vocab;
    if (cfg.min_p > 0.0f) {
        float max_logit = -INFINITY;
        for (float v : z) {
            if (std::isfinite(v) && v > max_logit) max_logit = v;
        }
        if (!std::isfinite(max_logit)) {
            cand.assign(1, {1.0f, 0});
            return;
        }
        const float threshold = max_logit + std::log(std::min(cfg.min_p, 1.0f));
        survivors = 0;
        for (float & v : z) {
            if (v >= threshold) {
                ++survivors;
            } else {
                v = -INFINITY;
            }
        }
        if (survivors == 0) {
            cand.assign(1, {1.0f, 0});
            return;
        }
    }
    if (cfg.temp <= 0.0f) {
        int best = 0;
        float best_v = -INFINITY;
        for (int i = 0; i < vocab; ++i) {
            if (std::isfinite(z[(size_t) i]) && z[(size_t) i] > best_v) {
                best_v = z[(size_t) i];
                best = i;
            }
        }
        cand.assign(1, {1.0f, best});
        return;
    }

    const bool need_top_k = cfg.top_k > 0 && cfg.top_k < vocab;
    const bool cut_top_k = need_top_k && (cfg.min_p <= 0.0f || cfg.top_k < survivors);
    const bool need_top_p = cfg.top_p > 0.0f && cfg.top_p < 1.0f;
    const float inv_t = 1.0f / std::max(1e-3f, cfg.temp);
    if (cut_top_k) {
        if (cfg.min_p > 0.0f) {
            cand.clear();
            cand.reserve((size_t) survivors);
            for (int i = 0; i < vocab; i++) {
                if (std::isfinite(z[(size_t) i])) cand.emplace_back(z[(size_t) i], i);
            }
        } else {
            cand.resize(vocab);
            for (int i = 0; i < vocab; i++) cand[i] = {z[i], i};
        }
        std::partial_sort(cand.begin(), cand.begin() + cfg.top_k, cand.end(), ranks_before);
        cand.resize(cfg.top_k);
    } else {
        // Masses as sample_logits computes them for its cutoff:
        // exp((double) logit * inv_t - maxv) with a float maxv.
        float max_z = -INFINITY;
        for (float v : z) {
            if (std::isfinite(v) && v > max_z) max_z = v;
        }
        if (!std::isfinite(max_z)) {
            cand.assign(1, {1.0f, 0});
            return;
        }
        const float maxv = max_z * inv_t;
        zd.resize((size_t) vocab);
        double Z = 0.0;
        const bool sparse_min_p = cfg.min_p > 0.0f;
        for (int i = 0; i < vocab; i++) {
            if (!std::isfinite(z[i])) {
                zd[(size_t) i] = 0.0;
                continue;
            }
            const double w = std::exp((double) z[i] * inv_t - maxv);
            zd[(size_t) i] = w;
            Z += w;
        }
        if (!std::isfinite(Z) || !(Z > 0.0)) {
            cand.assign(1, {1.0f, 0});
            return;
        }
        if (!need_top_p) {
            if (sparse_min_p) {
                cand.clear();
                for (int i = 0; i < vocab; i++) {
                    if (zd[(size_t) i] > 0.0) cand.push_back({(float) (zd[(size_t) i] / Z), i});
                }
                if (cand.empty()) cand.assign(1, {1.0f, 0});
            } else {
                cand.resize(vocab);
                for (int i = 0; i < vocab; i++) cand[i] = {(float) (zd[(size_t) i] / Z), i};
            }
            return;
        }
        const double target = (double) cfg.top_p * Z;
        // Every token below tau = (1 - top_p) * Z / vocab lies outside the
        // nucleus: together they weigh less than (1 - top_p) * Z, so the
        // tokens at or above tau already reach the target mass and the cut
        // falls among them. Only those need sorting.
        const double tau = (1.0 - (double) cfg.top_p) * Z / vocab;
        thread_local std::vector<std::pair<double, int>> cd;
        cd.clear();
        for (int i = 0; i < vocab; i++) {
            if (zd[(size_t) i] > 0.0 && zd[(size_t) i] >= tau) cd.push_back({zd[(size_t) i], i});
        }
        if (cd.empty()) {
            cand.assign(1, {1.0f, 0});
            return;
        }
        const size_t cut = nucleus_cutoff(cd, target, [](auto & c) { return c.first; },
                                          /*full_sort=*/cd.size() <= 4096);
        double Zc = 0.0;
        for (size_t i = 0; i < cut; i++) Zc += cd[i].first;
        if (cut == 0 || !std::isfinite(Zc) || !(Zc > 0.0)) {
            cand.assign(1, {1.0f, 0});
            return;
        }
        cand.resize(cut);
        for (size_t i = 0; i < cut; i++) cand[i] = {(float) (cd[i].first / Zc), cd[i].second};
        return;
    }
    // top_k path: softmax over the kept candidates, then top_p within them.
    float max_k = -INFINITY;
    for (const auto & e : cand) {
        if (std::isfinite(e.first) && e.first > max_k) max_k = e.first;
    }
    if (!std::isfinite(max_k)) {
        cand.assign(1, {1.0f, 0});
        return;
    }
    const float maxv = max_k * inv_t;
    thread_local std::vector<float> probs;
    probs.resize(cand.size());
    double Z = 0.0;
    for (size_t i = 0; i < cand.size(); i++) {
        probs[i] = std::isfinite(cand[i].first) ? std::exp(cand[i].first * inv_t - maxv) : 0.0f;
        Z       += probs[i];
    }
    if (!std::isfinite(Z) || !(Z > 0.0)) {
        cand.assign(1, {1.0f, 0});
        return;
    }
    for (auto & p : probs) p = (float)(p / Z);
    if (need_top_p) {
        double cum = 0.0;
        size_t cut = probs.size();
        for (size_t i = 0; i < probs.size(); i++) {
            cum += probs[i];
            if (cum >= cfg.top_p) { cut = i + 1; break; }
        }
        probs.resize(cut); cand.resize(cut);
        double Zc = 0.0;
        for (float p : probs) Zc += p;
        if (cut == 0 || !std::isfinite(Zc) || !(Zc > 0.0)) {
            cand.assign(1, {1.0f, 0});
            return;
        }
        for (auto & p : probs) p = (float)(p / Zc);
    }
    for (size_t i = 0; i < cand.size(); i++) cand[i].first = probs[i];
}

int sampler_draw(const std::vector<std::pair<float, int>> & cand, double r_uniform) {
    // Same inverse-CDF walk as draw_from_weights, but zero-weight entries are
    // never returned: speculative sampling zeroes a rejected candidate in place
    // and a uniform of exactly 0 would otherwise select it when it leads.
    if (cand.empty()) return 0;
    double Z = 0.0;
    for (auto & c : cand) {
        if (std::isfinite(c.first) && c.first > 0.0f) Z += c.first;
    }
    const double r = r_uniform * Z;
    double acc = 0.0;
    int last = -1;
    for (auto & c : cand) {
        if (!std::isfinite(c.first) || c.first <= 0.0f) continue;
        acc += c.first;
        last = c.second;
        if (r <= acc) return c.second;
    }
    return last >= 0 ? last : cand.back().second;
}

bool parse_sampler_token(std::string & line, SamplerCfg & out) {
    auto pos = line.find(" samp=");
    if (pos == std::string::npos) return false;
    auto end = line.find(' ', pos + 1);
    std::string tok = (end == std::string::npos)
                          ? line.substr(pos + 6)
                          : line.substr(pos + 6, end - (pos + 6));
    line.erase(pos, (end == std::string::npos ? std::string::npos : end - pos));
    float t = 0.0f, tp = 1.0f, rp = 1.0f, fp = 0.0f, pp = 0.0f;
    int   tk = 0;
    unsigned long long sd = 0;
    int n = std::sscanf(tok.c_str(), "%f,%f,%d,%f,%llu,%f,%f",
                        &t, &tp, &tk, &rp, &sd, &fp, &pp);
    if (n < 1) return false;
    out.temp     = t;
    out.top_p    = tp;
    out.top_k    = tk;
    out.rep_pen  = rp;
    out.seed     = sd;
    out.freq_pen = fp;
    out.pres_pen = pp;
    return true;
}

}  // namespace luce::common

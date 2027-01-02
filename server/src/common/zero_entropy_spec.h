// Zero Entropy Speculative Decoding (ZE & MZE, arXiv:2612.25280).
//
// Pre-fixes a stateless uniform random tape u_{t,i} ~ Uniform(0,1) keyed by
// (seed, output_position t, vocab_id i) so target exponential-race sampling
//   z_t = argmax_{i: p_i > 0} (log u_{t,i} / p_i)
// is deterministic and distributionally exact (Pr[z_t = i] = p_i).
//
// - ZE (Exact, Algorithm 1): transforms draft probabilities q into
//     Phi_beta(q; u_t)_i proportional to exp(beta * log u_{t,i} / q_i)
//   before best-first draft tree construction, then walks target draws z_t.
//   Output is token-for-token identical to target exponential-race sampling
//   under the same random tape (100% distributionally exact).
//
// - MZE (Monotone, Algorithm 2): builds the best-first tree from untransformed
//   draft probabilities q, marks every child edge a with p_v(a) >= p_v(z_v),
//   commits the deepest reachable node (tie-broken by earliest tree insertion),
//   and appends z_{v*} as the bonus token.
#pragma once

#include "common/ddtree.h"
#include "common/sampler.h"
#ifdef LUCE_HAVE_GPU_SAMPLER
#include "common/geometric_sampler_cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace luce::common {

enum class ZeSpecMode : int {
    Off      = 0,  // standard sampled tree verification
    Exact    = 1,  // ZE (100% distributionally exact)
    Monotone = 2,  // MZE (counterfactual p(a) >= p(z_v) certificate)
};

inline constexpr float kZeDefaultBeta = 0.25f;

inline bool parse_ze_spec_mode(const char * s, ZeSpecMode & out) {
    if (!s || !s[0]) return false;
    if (std::strcmp(s, "standard") == 0 || std::strcmp(s, "off") == 0) {
        out = ZeSpecMode::Off;
        return true;
    }
    if (std::strcmp(s, "ze") == 0 || std::strcmp(s, "exact") == 0) {
        out = ZeSpecMode::Exact;
        return true;
    }
    if (std::strcmp(s, "mze") == 0 || std::strcmp(s, "monotone") == 0) {
        out = ZeSpecMode::Monotone;
        return true;
    }
    return false;
}

inline const char * ze_spec_mode_name(ZeSpecMode m) {
    switch (m) {
        case ZeSpecMode::Exact:    return "ze";
        case ZeSpecMode::Monotone: return "mze";
        default:                   return "standard";
    }
}

struct ZeDraftCtx {
    uint64_t seed     = 0;
    uint64_t base_pos = 0;  // output sequence position of the tree root (depth 0)
    float    beta     = kZeDefaultBeta;

    bool active() const { return seed != 0 && beta > 0.0f; }
};

// Eligible for ZE/MZE: unseeded stochastic sampling without grammar constraints
// (keeps seeded and greedy requests bit-identical to existing paths).
inline bool ze_spec_eligible(const SamplerCfg & cfg) {
    if (cfg.seeded() || cfg.temp <= 0.0f || cfg.constraint != nullptr) return false;
    const bool effective_greedy =
        cfg.top_k == 1 && cfg.rep_pen <= 1.0f &&
        cfg.freq_pen == 0.0f && cfg.pres_pen == 0.0f;
    return !effective_greedy;
}

inline bool ze_sampler_has_penalties(const SamplerCfg & cfg) {
    return cfg.rep_pen > 1.0f || cfg.freq_pen != 0.0f || cfg.pres_pen != 0.0f;
}

// Stateless SplitMix64 uniform strictly in (0, 1) for (seed, pos, token_id).
inline double ze_uniform(uint64_t seed, uint64_t pos, int32_t token_id) {
    uint64_t x = seed ^
                 (pos * 0x9E3779B97F4A7C15ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(token_id)) * 0xBF58476D1CE4E5B9ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return (static_cast<double>(x >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

// Exact exponential-race draw from normalized distribution `dist` = [(p_i, id_i)].
// Returns argmax_{i: p_i > 0} (log u_{pos,i} / p_i), evaluated monotonically via
// log(p_i) - log(-log(u_{pos,i})) to avoid underflow/overflow at tiny p_i.
// Ties break toward lowest token id.
inline int32_t ze_sample_distribution(
        const std::vector<std::pair<float, int>> & dist,
        uint64_t seed,
        uint64_t pos,
        float * out_prob = nullptr) {
    int32_t best_id = -1;
    float best_p = 0.0f;
    double best_score = -std::numeric_limits<double>::infinity();
    for (const auto & e : dist) {
        const double p = static_cast<double>(e.first);
        if (!(p > 0.0) || !std::isfinite(p)) continue;
        const double u = ze_uniform(seed, pos, e.second);
        const double score = std::log(p) - std::log(-std::log(u));
        if (score > best_score ||
            (score == best_score && (best_id < 0 || e.second < best_id))) {
            best_score = score;
            best_id = e.second;
            best_p = e.first;
        }
    }
    if (out_prob) *out_prob = best_p;
    return best_id;
}

// Paper Eq. (9): transform candidate log-probabilities `cands[k] = {log_q_k, id_k}`
// into log Phi_beta(q; u_pos)_k = log_softmax_k(beta * log(u_{pos, id_k}) / q_k),
// where q is normalized over the provided candidates. Mutates `cands[k].first`
// in place without reordering (caller sorts descending).
inline void ze_transform_draft_log_probs(
        std::vector<std::pair<float, int32_t>> & cands,
        uint64_t seed,
        uint64_t pos,
        float beta) {
    const size_t n = cands.size();
    if (n == 0 || !(beta > 0.0f)) return;

    double max_lp = -std::numeric_limits<double>::infinity();
    for (const auto & c : cands) {
        if (std::isfinite(c.first) && static_cast<double>(c.first) > max_lp) {
            max_lp = static_cast<double>(c.first);
        }
    }
    if (!std::isfinite(max_lp)) return;

    thread_local std::vector<double> q;
    thread_local std::vector<double> scores;
    q.resize(n);
    scores.resize(n);

    double Z = 0.0;
    for (size_t k = 0; k < n; ++k) {
        const double w = std::isfinite(cands[k].first)
            ? std::exp(static_cast<double>(cands[k].first) - max_lp)
            : 0.0;
        q[k] = w;
        Z += w;
    }
    if (!(Z > 0.0) || !std::isfinite(Z)) return;

    const double inv_Z = 1.0 / Z;
    double q_max = 0.0;
    for (size_t k = 0; k < n; ++k) {
        const double pk = q[k] * inv_Z;
        if (pk > q_max) q_max = pk;
    }
    // Self-calibrating relative-likelihood scaling (beta * q_max): preserves
    // exact argmax and losslessness while adapting automatically between sharp
    // code/math distributions and flat high-entropy prose.
    const double bd = static_cast<double>(beta) * (q_max > 0.0 ? q_max : 1.0);
    double max_s = -std::numeric_limits<double>::infinity();
    for (size_t k = 0; k < n; ++k) {
        const double pk = q[k] * inv_Z;
        if (pk > 1e-12) {
            const double u = ze_uniform(seed, pos, cands[k].second);
            const double s = bd * std::log(u) / pk;
            scores[k] = s;
            if (s > max_s) max_s = s;
        } else {
            scores[k] = -1e30;
        }
    }
    if (!std::isfinite(max_s)) return;

    double sum_exp = 0.0;
    for (size_t k = 0; k < n; ++k) {
        if (scores[k] > -1e29) {
            sum_exp += std::exp(scores[k] - max_s);
        }
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) return;
    const double lse = max_s + std::log(sum_exp);
    for (size_t k = 0; k < n; ++k) {
        cands[k].first = (scores[k] > -1e29)
            ? static_cast<float>(scores[k] - lse)
            : -1e9f;
    }
}

struct ZeTreeVerifyResult {
    std::vector<int> accepted_nodes;  // flat tree indices starting at 0 (root)
    int32_t          bonus_token = -1;
};

// Algorithm 1 (ZE): exact verification walk over `tree` using fixed randomness
// `seed` starting from root at `base_pos`.
//
// `eval_row(int node, const std::vector<int32_t> & hist, std::vector<std::pair<float, int>> & dist)`
// populates normalized target distribution `dist` for tree node `node` given
// penalty history `hist` (already including tokens up to and including `node`),
// returning false on readback error.
//
// `is_eos(int32_t tok)` reports whether `tok` is an EOS/EOT token.
// `allow_accept_child(int32_t tok, int next_depth)` returns false if accepting
// `tok` at `next_depth` (1-based) would violate max_ctx or min_tokens_floor.
template <typename EvalRow, typename IsEos, typename AllowAccept>
inline bool ze_verify_tree_exact(
        const DDTree & tree,
        int32_t root_token,
        uint64_t seed,
        uint64_t base_pos,
        const std::vector<int32_t> & base_history,
        EvalRow && eval_row,
        IsEos && is_eos,
        AllowAccept && allow_accept_child,
        ZeTreeVerifyResult & out) {
    out.accepted_nodes.clear();
    out.bonus_token = -1;

    thread_local std::vector<int32_t> hist;
    thread_local std::vector<std::pair<float, int>> dist;
    hist.assign(base_history.begin(), base_history.end());
    hist.push_back(root_token);
    dist.clear();

    int cur = 0;
    int cur_depth = 0;
    out.accepted_nodes.push_back(0);

    if (!eval_row(cur, hist, dist)) return false;
    int32_t z = ze_sample_distribution(dist, seed, base_pos + 1);
    if (z < 0) return false;

    while (true) {
        if (!allow_accept_child(z, cur_depth + 1)) break;
        const auto it = tree.child_maps[(size_t)cur].find(z);
        if (it == tree.child_maps[(size_t)cur].end()) break;
        cur = it->second;
        cur_depth = tree.depths[(size_t)(cur - 1)];
        out.accepted_nodes.push_back(cur);
        hist.push_back(z);
        const bool committed_eos = is_eos(z);
        if (!eval_row(cur, hist, dist)) return false;
        const int32_t nxt = ze_sample_distribution(
            dist, seed, base_pos + static_cast<uint64_t>(cur_depth) + 1);
        if (committed_eos) {
            z = (nxt >= 0) ? nxt : z;
            break;
        }
        if (nxt < 0) return false;
        z = nxt;
    }

    out.bonus_token = z;
    return true;
}

// Algorithm 2 (MZE): monotone verification over `tree` using fixed randomness
// `seed` starting from root at `base_pos`.
//
// Lazily evaluates only reachable internal nodes (plus the single winning leaf
// for its bonus token). At each reachable node v, child edge a is admissible
// iff p_v(a) >= p_v(z_v) and p_v(a) > 0. Selects the deepest reachable node v*,
// breaking equal-depth ties by smallest node index (earliest best-first
// insertion order in DDTree), and appends z_{v*} as the bonus token.
template <typename EvalRow, typename IsEos, typename AllowAccept>
inline bool ze_verify_tree_monotone(
        const DDTree & tree,
        int32_t root_token,
        uint64_t seed,
        uint64_t base_pos,
        const std::vector<int32_t> & base_history,
        bool has_penalties,
        EvalRow && eval_row,
        IsEos && is_eos,
        AllowAccept && allow_accept_child,
        ZeTreeVerifyResult & out) {
    out.accepted_nodes.clear();
    out.bonus_token = -1;

    const int N = 1 + tree.n_nodes;
    if (N <= 0) return false;

    thread_local std::vector<int32_t> node_z;
    thread_local std::vector<uint8_t> reachable;
    thread_local std::vector<std::pair<float, int>> dist;
    thread_local std::vector<int32_t> hist;
    thread_local std::vector<int> chain;
    thread_local std::vector<int> bfs;
    thread_local std::vector<int> rev_path;

    node_z.assign((size_t)N, -1);
    reachable.assign((size_t)N, 0);
    dist.clear();
    bfs.clear();

    auto build_hist = [&](int node) -> const std::vector<int32_t> & {
        if (!has_penalties) return base_history;
        hist.assign(base_history.begin(), base_history.end());
        chain.clear();
        for (int u = node; u >= 0; u = tree.parents[(size_t)u]) chain.push_back(u);
        for (int i = (int)chain.size() - 1; i >= 0; --i) {
            const int u = chain[(size_t)i];
            hist.push_back(u == 0 ? root_token : tree.token_ids[(size_t)(u - 1)]);
        }
        return hist;
    };

    auto prob_of = [](const std::vector<std::pair<float, int>> & d, int32_t tok) -> float {
        for (const auto & e : d) {
            if (e.second == tok) return e.first;
        }
        return 0.0f;
    };

    reachable[0] = 1;
    bfs.push_back(0);

    int best_node = 0;
    int best_depth = 0;

    for (size_t head = 0; head < bfs.size(); ++head) {
        const int v = bfs[head];
        const int v_depth = (v == 0) ? 0 : tree.depths[(size_t)(v - 1)];
        if (v_depth > best_depth || (v_depth == best_depth && v < best_node)) {
            best_depth = v_depth;
            best_node = v;
        }

        // Stop expanding past an already-committed EOS node or leaf node.
        if (v > 0 && is_eos(tree.token_ids[(size_t)(v - 1)])) continue;
        if (tree.child_maps[(size_t)v].empty()) continue;

        const auto & h_v = build_hist(v);
        if (!eval_row(v, h_v, dist)) return false;
        float p_zv = 0.0f;
        const int32_t z_v = ze_sample_distribution(
            dist, seed, base_pos + static_cast<uint64_t>(v_depth) + 1, &p_zv);
        if (z_v < 0) return false;
        node_z[(size_t)v] = z_v;

        for (const auto & kv : tree.child_maps[(size_t)v]) {
            const int32_t child_tok = kv.first;
            const int child_node = kv.second;
            if (!allow_accept_child(child_tok, v_depth + 1)) continue;
            const float p_a = prob_of(dist, child_tok);
            if (p_a > 0.0f && p_a >= p_zv) {
                if (!reachable[(size_t)child_node]) {
                    reachable[(size_t)child_node] = 1;
                    bfs.push_back(child_node);
                }
            }
        }
    }

    // Reconstruct root -> best_node path.
    rev_path.clear();
    for (int u = best_node; u >= 0; u = tree.parents[(size_t)u]) {
        rev_path.push_back(u);
    }
    out.accepted_nodes.assign(rev_path.rbegin(), rev_path.rend());

    // Compute bonus token at best_node if it wasn't evaluated yet (e.g. a leaf).
    if (node_z[(size_t)best_node] < 0) {
        const auto & h_b = build_hist(best_node);
        if (!eval_row(best_node, h_b, dist)) return false;
        const int32_t z_b = ze_sample_distribution(
            dist, seed, base_pos + static_cast<uint64_t>(best_depth) + 1);
        if (z_b < 0) return false;
        node_z[(size_t)best_node] = z_b;
    }
    out.bonus_token = node_z[(size_t)best_node];
    return true;
}

// Unified ZE / MZE tree-verify dispatcher.
template <typename EvalRow, typename IsEos, typename AllowAccept>
inline bool ze_verify_tree(
        ZeSpecMode mode,
        const DDTree & tree,
        int32_t root_token,
        uint64_t seed,
        uint64_t base_pos,
        const std::vector<int32_t> & base_history,
        bool has_penalties,
        EvalRow && eval_row,
        IsEos && is_eos,
        AllowAccept && allow_accept_child,
        ZeTreeVerifyResult & out) {
    return (mode == ZeSpecMode::Monotone)
        ? ze_verify_tree_monotone(tree, root_token, seed, base_pos, base_history,
                                  has_penalties, eval_row, is_eos, allow_accept_child, out)
        : ze_verify_tree_exact(tree, root_token, seed, base_pos, base_history,
                               eval_row, is_eos, allow_accept_child, out);
}

// Evaluate one tree row's normalized sampling distribution: tries zero-copy
// device extraction first when `d_logits_base` is provided, falling back to
// `read_host_row(node)` (which returns a pointer to `vocab` host floats or
// nullptr on error) + CPU `sampler_distribution()`.
template <typename ReadHostRow>
inline bool ze_eval_logits_row_dist(
        const float * d_logits_base,
        int max_rows,
        void * stream,
        int node,
        int vocab,
        const SamplerCfg & cfg,
        const std::vector<int32_t> & hist,
        bool has_penalties,
        ReadHostRow && read_host_row,
        std::vector<std::pair<float, int>> & dist) {
    if (node < 0 || node >= max_rows) return false;
    bool gpu_ok = false;
#ifdef LUCE_HAVE_GPU_SAMPLER
    if (d_logits_base && gpu_sampler_enabled() && !cfg.constraint) {
        static const std::vector<int32_t> kEmptyHist;
        const float * d_row = d_logits_base + (size_t)node * (size_t)vocab;
        gpu_ok = geometric_device_distribution_cuda(
            d_row, vocab, cfg, has_penalties ? hist : kEmptyHist, dist, stream);
    }
#else
    (void)d_logits_base;
    (void)stream;
#endif
    if (!gpu_ok) {
        const float * host_row = read_host_row(node);
        if (!host_row) return false;
        sampler_distribution(host_row, vocab, cfg,
                             has_penalties ? hist.data() : nullptr,
                             has_penalties ? hist.size() : 0, dist);
    }
    return !dist.empty();
}

// Single-step Monotone ZE (Algorithm 2 of arXiv:2612.25280) certificate for a
// chain speculative draft `draft_tok` against target distribution `p_dist`:
// draws z ~ p_dist under `(seed, pos)` and accepts `draft_tok` iff
// p(draft_tok) >= p(z); otherwise emits z as the bonus token.
inline bool ze_mze_accept_candidate(
        int32_t draft_tok,
        const std::vector<std::pair<float, int>> & p_dist,
        uint64_t seed,
        uint64_t pos,
        int32_t & emitted_tok) {
    float p_z = 0.0f;
    const int32_t z = ze_sample_distribution(p_dist, seed, pos, &p_z);
    if (z < 0) {
        emitted_tok = -1;
        return false;
    }
    float p_d = 0.0f;
    for (const auto & e : p_dist) {
        if (e.second == draft_tok) { p_d = e.first; break; }
    }
    if (p_d > 0.0f && p_d >= p_z) {
        emitted_tok = draft_tok;
        return true;
    }
    emitted_tok = z;
    return false;
}

}  // namespace luce::common

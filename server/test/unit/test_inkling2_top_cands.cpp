#include "CppUnitTestFramework.hpp"
#include "common/sampler.h"
#include "ggml-cpu.h"
#include "inkling2/inkling2_2dsd_sampling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace luce::common;

namespace {
struct Inkling2TopCandsFixture {};

// The row inkling2_top_cands_stage2_kernel writes for `logits`: every token whose logit is at
// least max - 12 * temp, in shuffled order (the kernel's atomic slots), the maximum, and
// Z = sum exp((x - max) / temp) over the vocabulary. False when more than 256 tokens qualify:
// the kernel stores none of them then, and the backend samples the full row.
bool kernel_row(const std::vector<float> & logits, float temp, std::mt19937_64 & rng,
                std::vector<int32_t> & row) {
    const float t = std::max(temp, 1e-6f);
    const float inv_t = 1.0f / t;
    const float gmax = *std::max_element(logits.begin(), logits.end());
    const float cut = gmax - kInkling2TopCandsSpan * t;
    double z = 0.0;
    std::vector<std::pair<float, int32_t>> cands;
    for (size_t v = 0; v < logits.size(); ++v) {
        const float scaled = (logits[v] - gmax) * inv_t;
        if (scaled > -40.0f) z += std::exp(scaled);
        if (logits[v] >= cut) cands.push_back({logits[v], (int32_t) v});
    }
    if ((int) cands.size() > kInkling2TopCandsMax) return false;
    std::shuffle(cands.begin(), cands.end(), rng);
    row.assign(kInkling2TopCandsRow, 0);
    row[0] = (int32_t) cands.size();
    const float zf = (float) z;
    std::memcpy(&row[1], &gmax, sizeof(float));
    std::memcpy(&row[2], &zf, sizeof(float));
    for (size_t j = 0; j < cands.size(); ++j) {
        std::memcpy(&row[4 + 2 * j], &cands[j].first, sizeof(float));
        row[4 + 2 * j + 1] = cands[j].second;
    }
    return true;
}

// Logit rows shaped like a language model's: a few leading tokens over a long tail. `head`
// sets how many lead and how far, so some rows keep fewer candidates than top_k.
std::vector<float> lm_row(int vocab, int head, float lead, std::mt19937_64 & rng) {
    std::normal_distribution<float> tail(0.0f, 2.0f);
    std::uniform_real_distribution<float> up(0.0f, lead);
    std::vector<float> logits((size_t) vocab);
    for (auto & x : logits) x = tail(rng);
    for (int i = 0; i < head; ++i) logits[(size_t) (rng() % (uint64_t) vocab)] += 5.0f + up(rng);
    return logits;
}
}  // namespace

// The fast sampler draws from the distribution the shared chain gives the full row:
// top_k, softmax(temp) over those, then top_p within them (common/sampler.h). With top_k and
// top_p together the nucleus is a share of the top_k tokens' mass, not of the vocabulary's.
TEST_CASE(Inkling2TopCandsFixture, weights_match_the_sampler_chain) {
    std::mt19937_64 rng(20261124);
    const int vocab = 2048;
    int checked = 0, eligible = 0, settled = 0, settled_past_cands = 0;
    std::string failures;
    for (int r = 0; r < 60; ++r) {
        const int head = r % 3 == 0 ? 3 : r % 3 == 1 ? 30 : 120;
        const float lead = r % 3 == 0 ? 15.0f : 10.0f;
        const std::vector<float> logits = lm_row(vocab, head, lead, rng);
        for (const float temp : {0.5f, 0.7f, 1.0f}) {
            std::vector<int32_t> row;
            if (!kernel_row(logits, temp, rng, row)) continue;
            for (const int top_k : {0, 1, 5, 20, 40, 200}) {
                for (const float top_p : {0.2f, 0.5f, 0.8f, 0.9f, 0.95f}) {
                    SamplerCfg cfg;
                    cfg.temp = temp;
                    cfg.top_k = top_k;
                    cfg.top_p = top_p;
                    ++checked;
                    Inkling2Distribution fast, ref;
                    sampler_distribution(logits.data(), vocab, cfg, {}, ref);
                    if (top_k <= row[0] || ref.size() == 1) ++eligible;
                    if (!inkling2_top_cands_distribution(row.data(), vocab, cfg, fast)) {
                        CHECK(fast.empty());
                        CHECK(top_k == 0 || top_k > row[0]);
                        continue;
                    }
                    ++settled;
                    if (top_k > row[0]) ++settled_past_cands;
                    if (fast != ref) {
                        failures += "row " + std::to_string(r) + " temp " + std::to_string(temp) +
                                    " top_k " + std::to_string(top_k) + " top_p " + std::to_string(top_p) + "\n";
                    }
                }
            }
        }
    }
    std::fprintf(stderr, "%d checked, %d settled by the candidates (%d with top_k beyond them)\n%s",
                 checked, settled, settled_past_cands, failures.c_str());
    CHECK(failures.empty());
    // Exclude cases where unknown top_k normalization can change the
    // retained float probabilities. Require high coverage on the rest.
    CHECK(checked > 1000);
    CHECK(settled * 100 >= eligible * 99);
    CHECK(settled < checked);
    // Rows with fewer candidates than top_k take the bounded path.
    CHECK(settled_past_cands > 100);
}

TEST_CASE(Inkling2TopCandsFixture, top_k_precedes_nucleus_and_uncertified_rows_fall_back) {
    std::mt19937_64 rng(42);
    SamplerCfg cfg;
    cfg.temp = 1.0f;
    cfg.top_k = 2;
    cfg.top_p = 0.60f;
    std::vector<int32_t> row;
    std::vector<std::pair<double, int32_t>> fast;
    CHECK(kernel_row({std::log(0.50f), std::log(0.30f), std::log(0.20f)}, cfg.temp, rng, row));
    CHECK(inkling2_top_cands_weights(row.data(), 3, cfg, fast));
    CHECK(fast.size() == 1 && fast[0].second == 0);
    cfg.min_p = 0.25f;
    CHECK(!inkling2_top_cands_weights(row.data(), 3, cfg, fast));
    CHECK(fast.empty());

    cfg.min_p = 0;
    cfg.top_p = 1;
    CHECK(kernel_row({0.0f, -13.0f}, cfg.temp, rng, row));
    for (int k : {0, 2, 3}) {
        cfg.top_k = k;
        CHECK(!inkling2_top_cands_weights(row.data(), 2, cfg, fast));
        CHECK(fast.empty());
    }
    CHECK(kernel_row({0.0f, -24.0f}, cfg.temp, rng, row));
    CHECK(!inkling2_top_cands_weights(row.data(), 2, cfg, fast)); // Z rounded to 1
    CHECK(kernel_row({0.0f, -13.0f}, cfg.temp, rng, row));
    cfg.top_p = 0.999999f;
    CHECK(!inkling2_top_cands_weights(row.data(), 2, cfg, fast));
}

TEST_CASE(Inkling2TopCandsFixture, exhaustive_ties_boundaries_and_temperature_floor) {
    std::mt19937_64 rng(157);
    std::vector<int32_t> row;
    std::vector<float> logits(4);
    const float choices[] = {0, -0.0004f, -1, -14};
    for (int pattern = 0; pattern < 256; ++pattern) {
        for (int i = 0; i < 4; ++i) logits[i] = choices[(pattern >> (2 * i)) & 3];
        for (float t : {1e-5f, 0.5f, 1.0f, 2.0f}) {
            CHECK(kernel_row(logits, t, rng, row));
            for (int k = 0; k <= 5; ++k) {
                for (float top_p : {0.f, 0.25f, 0.5f, 0.75f, 0.999999f, 1.f}) {
                    SamplerCfg cfg;
                    cfg.temp = t;
                    cfg.top_k = k;
                    cfg.top_p = top_p;
                    Inkling2Distribution fast, ref;
                    if (!inkling2_top_cands_distribution(row.data(), 4, cfg, fast)) {
                        CHECK(row[0] < 4 && (!k || k > row[0]));
                        continue;
                    }
                    sampler_distribution(logits.data(), 4, cfg, {}, ref);
                    CHECK(fast == ref);
                }
            }
        }
    }
}

// Regression for weight-tie ranking and float vs double softmax normalization:
// inkling2_top_cands_distribution must match sampler_distribution bit-for-bit,
// and inkling2_top_cands_sample_distribution + sampler_draw must match sample_logits
// bit-for-bit for identical RNG streams.
TEST_CASE(Inkling2TopCandsFixture, exact_weight_tie_and_sample_logits_parity) {
    std::mt19937_64 rng(7331);
    std::vector<int32_t> row;

    // Counterexample 1: distinct raw logits [0, 1e-17] collapse to identical
    // double exp weights (1.0). sampler_distribution breaks weight ties by lowest ID
    // (token 0), while sample_logits ranks raw logits first (token 1).
    {
        std::vector<float> logits(2048, -20.0f);
        logits[0] = 0.0f;
        logits[1] = 1e-17f;
        SamplerCfg cfg;
        cfg.temp = 1.0f;
        cfg.top_k = 0;
        cfg.top_p = 0.25f;
        CHECK(kernel_row(logits, cfg.temp, rng, row));

        Inkling2Distribution fast_dist, ref_dist;
        sampler_distribution(logits.data(), (int) logits.size(), cfg, {}, ref_dist);
        CHECK(inkling2_top_cands_distribution(row.data(), (int) logits.size(), cfg, fast_dist));
        CHECK(fast_dist == ref_dist);
        CHECK(fast_dist.size() == 1 && fast_dist[0].second == 0);

        Inkling2Distribution fast_samp;
        // Distinct logits [0, 1e-17] collapse to identical float/double weights at the
        // cut boundary, so sample_distribution falls back to sample_logits directly.
        CHECK(!inkling2_top_cands_sample_distribution(row.data(), (int) logits.size(), cfg, fast_samp));
        CHECK(fast_samp.empty());
    }

    // Counterexample 2: low temperature (0.001 -> inv_t = 1000) where float
    // exp(x * inv_t - maxv) in sample_logits differs from double exp((double)x * inv_t - maxv).
    {
        const int vocab = 1024;
        std::vector<float> logits(vocab, -10.0f);
        logits[0] = 12.3456f;
        logits[1] = 12.3455f;
        logits[2] = 12.3440f;
        logits[3] = 12.3420f;
        SamplerCfg cfg;
        cfg.temp = 0.001f;
        cfg.top_k = 0;
        cfg.top_p = 0.23f;
        CHECK(kernel_row(logits, cfg.temp, rng, row));

        Inkling2Distribution fast_dist, ref_dist;
        sampler_distribution(logits.data(), vocab, cfg, {}, ref_dist);
        if (inkling2_top_cands_distribution(row.data(), vocab, cfg, fast_dist)) {
            std::sort(fast_dist.begin(), fast_dist.end());
            std::sort(ref_dist.begin(), ref_dist.end());
            CHECK(fast_dist == ref_dist);
        }

        Inkling2Distribution fast_samp;
        const bool host_only = sample_logits_host_only(cfg, vocab);
        CHECK(inkling2_top_cands_sample_distribution(row.data(), vocab, cfg, fast_samp) == host_only);
        if (host_only) {
            for (uint64_t seed = 1; seed <= 256; ++seed) {
                std::mt19937_64 r1(seed), r2(seed);
                const int got = sampler_draw(fast_samp, std::uniform_real_distribution<double>()(r1));
                const int ref = sample_logits(logits.data(), vocab, cfg, {}, r2);
                CHECK(got == ref);
            }
        }
    }

    // Counterexample 3: tied retained entries in unrestricted top_p must fall
    // back because nucleus_cutoff's value-only sort leaves tied survivors in
    // unspecified order (distribution order and identical-RNG draws could differ).
    {
        const int vocab = 256;
        std::vector<float> logits(vocab, -20.0f);
        logits[0] = 1.0f;
        logits[5] = 1.0f;
        logits[9] = 0.0f;
        SamplerCfg cfg;
        cfg.temp = 1.0f;
        cfg.top_k = 0;
        cfg.top_p = 0.80f; // retains both tied tokens 0 and 5
        CHECK(kernel_row(logits, cfg.temp, rng, row));
        Inkling2Distribution fast_dist, fast_samp;
        CHECK(!inkling2_top_cands_distribution(row.data(), vocab, cfg, fast_dist));
        CHECK(fast_dist.empty());
        CHECK(!inkling2_top_cands_sample_distribution(row.data(), vocab, cfg, fast_samp));
        CHECK(fast_samp.empty());
    }

    // Broad randomized sweep verifying inkling2_top_cands_sample_distribution matches
    // sample_logits on identical uniform draws across temperatures, top_k, and top_p.
    {
        const int vocab = 1024;
        int sampled_settled = 0;
        for (int r = 0; r < 24; ++r) {
            const auto logits = lm_row(vocab, r % 2 ? 4 : 20, 14.0f, rng);
            for (float temp : {0.001f, 0.6f, 0.8f, 1.0f}) {
                if (!kernel_row(logits, temp, rng, row)) continue;
                for (int top_k : {0, 1, 5, 20, 40}) {
                    for (float top_p : {0.23f, 0.5f, 0.9f, 0.95f, 1.0f}) {
                        SamplerCfg cfg;
                        cfg.temp = temp;
                        cfg.top_k = top_k;
                        cfg.top_p = top_p;
                        Inkling2Distribution fast_samp;
                        if (!inkling2_top_cands_sample_distribution(row.data(), vocab, cfg, fast_samp)) continue;
                        ++sampled_settled;
                        for (uint64_t seed = 1; seed <= 8; ++seed) {
                            std::mt19937_64 r1(seed * 17 + (uint64_t) r), r2(seed * 17 + (uint64_t) r);
                            const int got = sampler_draw(fast_samp, std::uniform_real_distribution<double>()(r1));
                            const int ref = sample_logits(logits.data(), vocab, cfg, {}, r2);
                            CHECK(got == ref);
                        }
                    }
                }
            }
        }
        CHECK(sampled_settled > 200);
    }
}

TEST_CASE(Inkling2TopCandsFixture, malformed_and_history_dependent_rows) {
    std::mt19937_64 rng(2);
    std::vector<int32_t> row;
    CHECK(kernel_row({1, 0, 0}, 1, rng, row));
    SamplerCfg cfg;
    cfg.temp = 1;
    cfg.top_k = 1;
    Inkling2Distribution p;
    for (int i : {0, 1, 2, 4, 5}) {
        auto bad = row;
        bad[i] = -1;
        CHECK(!inkling2_top_cands_distribution(bad.data(), 3, cfg, p));
        CHECK(p.empty());
        CHECK(!inkling2_top_cands_sample_distribution(bad.data(), 3, cfg, p));
        CHECK(p.empty());
    }
    auto bad = row;
    bad[0] = 257;
    CHECK(!inkling2_top_cands_distribution(bad.data(), 1000, cfg, p));
    CHECK(!inkling2_top_cands_sample_distribution(bad.data(), 1000, cfg, p));
    bad = row;
    bad[5] = bad[7];
    CHECK(!inkling2_top_cands_distribution(bad.data(), 3, cfg, p));
    CHECK(!inkling2_top_cands_sample_distribution(bad.data(), 3, cfg, p));
    for (auto modifier : {&SamplerCfg::freq_pen, &SamplerCfg::pres_pen, &SamplerCfg::rep_pen}) {
        auto modified = cfg;
        modified.*modifier = 1.1f;
        CHECK(!inkling2_top_cands_distribution(row.data(), 3, modified, p));
        CHECK(!inkling2_top_cands_sample_distribution(row.data(), 3, modified, p));
    }
}

namespace {
struct Inkling2TwoDSDSamplingFixture {};

// Exercise the real 2DSD executor (including d1 freezes, d2 forks, and bonus restarts).
// Target logits depend on the parent and position, so a stale branch changes the AR reference.
struct SamplingRunner final : Inkling2TwoDSDRunner {
    int prefix = 11;
    int proposal = 0;
    bool stationary = false;
    std::vector<std::vector<float>> readouts;
    int prefix_length() const override { return prefix; }
    int max_nodes() const override { return 128; }
    int max_ctx() const override { return 512; }
    bool commit_nodes(const int *, int n) override { prefix += n; return true; }

    std::vector<float> target(int pos, int parent) const {
        std::vector<float> p = {1.1f, 0.8f, 0.4f, 0.1f, -0.7f, -1.3f};
        if (!stationary) std::rotate(p.begin(), p.begin() + (pos + parent) % 6, p.end());
        return p;
    }

    bool advance_nodes(const std::vector<Inkling2TwoDSDNodeDesc> & nodes, uint32_t mask,
                       std::vector<int> & rows, std::vector<int32_t> & greedy) override {
        readouts.clear();
        for (int i = 0; i < (int) nodes.size(); ++i) {
            const auto & n = nodes[i];
            if (!(mask & (1u << (n.depth + 1)))) continue;
            rows.push_back(i);
            readouts.push_back(target(n.pos + 1, n.token));
            const auto & p = readouts.back();
            greedy.push_back(n.depth == 2 ? int(std::max_element(p.begin(), p.end()) - p.begin())
                                          : (n.token + n.depth + 2) % 6);
        }
        return true;
    }

    bool draft_batch(const std::vector<Inkling2TwoDSDDraftReq> & reqs,
                     std::vector<Inkling2TwoDSDDraftOut> & out) override {
        for (const auto & r : reqs) {
            auto & d = out.emplace_back();
            int parent = r.head_token;
            for (int step = 1; step <= 4; ++step) {
                const int pos = r.anchor_pos + step;
                auto q = target(pos, parent);
                if (proposal == 1) std::reverse(q.begin(), q.end());
                if (proposal == 2) std::fill(q.begin(), q.end(), 0.f);
                parent = (int) (std::max_element(q.begin(), q.end()) - q.begin());
                d.tokens.push_back(parent);
            }
        }
        return true;
    }
};

bool run_sampled_2dsd(SamplingRunner & runner, const SamplerCfg & cfg, uint64_t seed, int length,
                      Inkling2TwoDSDStats & stats, std::vector<int32_t> & tokens, bool missing = false) {
    std::mt19937_64 rng(seed);
    Inkling2TwoDSDSamplerHooks hooks;
    hooks.capture = [&](int row, Inkling2TwoDSDDepthRSample & payload) {
        if (!missing) payload.logits = runner.readouts[row];
    };
    int draws = 0;
    hooks.sample = [&](const Inkling2TwoDSDDepthRSample & payload, int pos) {
        ++draws;
        if (pos != 11 + draws) return -1;
        return inkling2_sample_target(payload, 6, cfg, tokens, rng);
    };
    Inkling2TwoDSDDepthRSample first;
    first.logits = runner.target(11, 0);
    const int first_tok = inkling2_sample_target(first, 6, cfg, tokens, rng);
    auto commit = [&](int32_t & tok) {
        tokens.push_back(tok);
        return (int) tokens.size() < length;
    };
    std::string err;
    const bool ok = inkling2_2dsd_run(runner, inkling2_2dsd_default_config(3, 5),
                                      first_tok, length, commit, &hooks, stats, err);
    if (missing) return !ok && draws == 0 && err.find("payload") != std::string::npos;
    return ok && draws == length - 1 && (int) tokens.size() == length;
}
} // namespace

TEST_CASE(Inkling2TwoDSDSamplingFixture, identical_to_autoregression_across_proposals_and_seeds) {
    int forks = 0, bonus = 0, main = 0;
    for (int mode = 0; mode < 6; ++mode) {
        SamplerCfg cfg;
        cfg.temp = 0.82f;
        cfg.top_k = mode % 2 ? 4 : 0;
        cfg.top_p = mode % 3 ? 0.85f : 1.f;
        if (mode >= 2) {
            cfg.min_p = 0.15f;
            cfg.rep_pen = 1.2f;
            cfg.freq_pen = 0.35f;
            cfg.pres_pen = -0.2f;
        }
        cfg.has_seed = mode == 4;
        cfg.seed = mode == 5 ? 971 : 0;
        for (int n = 0; n < 8; ++n) {
            const uint64_t seed = cfg.seeded() ? cfg.seed : uint64_t(971 + n);
            std::mt19937_64 rng(seed);
            SamplingRunner runner;
            std::vector<int32_t> ref;
            for (int pos = 11; pos < 75; ++pos) {
                auto logits = runner.target(pos, ref.empty() ? 0 : ref.back());
                ref.push_back(sample_logits(logits.data(), 6, cfg, ref, rng));
            }
            for (int proposal = 0; proposal < 3; ++proposal) {
                SamplingRunner tree;
                tree.proposal = proposal;
                Inkling2TwoDSDStats stats;
                std::vector<int32_t> got;
                CHECK(run_sampled_2dsd(tree, cfg, seed, 64, stats, got));
                CHECK(got == ref);
                forks += stats.commit_fork;
                bonus += stats.commit_bonus;
                main += stats.commit_main;
            }
        }
    }
    CHECK(forks > 0 && bonus > 0 && main > 0);
}

TEST_CASE(Inkling2TwoDSDSamplingFixture, missing_payload_cannot_emit_argmax) {
    SamplerCfg cfg;
    cfg.temp = 1;
    SamplingRunner runner;
    Inkling2TwoDSDStats stats;
    std::vector<int32_t> got;
    CHECK(run_sampled_2dsd(runner, cfg, 79, 10, stats, got, true));
    CHECK(got.size() == 1);
}

TEST_CASE(Inkling2TwoDSDSamplingFixture, sampled_tree_marginals) {
    std::mt19937_64 seeds(5968);
    for (int mode = 0; mode < 3; ++mode) {
        SamplerCfg cfg;
        cfg.temp = mode == 0 ? 1.2f : 0.9f;
        cfg.top_k = mode == 1 ? 4 : 0;
        cfg.top_p = mode == 0 ? 1.0f : 0.86f;
        cfg.min_p = mode == 2 ? 0.45f : 0.f;
        constexpr int rounds = 4000, length = 8;
        int hist[6] = {};
        for (int r = 0; r < rounds; ++r) {
            SamplingRunner runner;
            runner.stationary = true;
            runner.proposal = mode;
            Inkling2TwoDSDStats stats;
            std::vector<int32_t> got;
            CHECK(run_sampled_2dsd(runner, cfg, seeds(), length, stats, got));
            for (int id : got) ++hist[id];
        }
        Inkling2Distribution p;
        SamplingRunner reference;
        reference.stationary = true;
        sampler_distribution(reference.target(0, 0).data(), 6, cfg, {}, p);
        double chi2 = 0;
        int supported = 0;
        for (auto [prob, id] : p) {
            const double expected = prob * rounds * length;
            chi2 += (hist[id] - expected) * (hist[id] - expected) / expected;
            supported += hist[id];
        }
        CHECK(supported == rounds * length);
        CHECK(chi2 < 30); // at most 5 degrees of freedom
    }
}

TEST_CASE(Inkling2TopCandsFixture, capture_falls_back_to_the_correct_full_row) {
    std::mt19937_64 rng(213);
    ggml_context * ctx = ggml_init({4096, nullptr, true});
    auto * cpu = ggml_backend_cpu_init();
    Inkling2TwoDSDAdvanceSampleOut batch;
    batch.n_vocab = 4;
    batch.logits_dev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    std::vector<float> logits = {1, 0, 0, 0, -13, -2, -1, 0};
    ggml_backend_tensor_set(batch.logits_dev, logits.data(), 0, 8 * sizeof(float));
    std::vector<int32_t> row;
    CHECK(kernel_row({-13, -2, -1, 0}, 1, rng, row));
    batch.top_cands.resize(kInkling2TopCandsRow);
    batch.top_cands.insert(batch.top_cands.end(), row.begin(), row.end());
    SamplerCfg cfg;
    cfg.temp = 1;
    Inkling2TwoDSDDepthRSample payload;
    for (int mode = 0; mode < 4; ++mode) {
        cfg.top_k = mode ? 2 : 0;
        cfg.min_p = mode == 2 ? 0.5f : 0;
        cfg.has_seed = mode == 3;
        inkling2_capture_target(batch, 1, cfg, payload);
        if (mode == 1) {
            CHECK(payload.logits.empty() && payload.probs.size() == 2);
        } else {
            CHECK(payload.probs.empty());
            CHECK(payload.logits == std::vector<float>(logits.begin() + 4, logits.end()));
        }
        for (uint64_t seed = 1; seed <= 64; ++seed) {
            std::mt19937_64 r1(seed), r2(seed);
            CHECK(inkling2_sample_target(payload, 4, cfg, {}, r1) ==
                  sample_logits(logits.data() + 4, 4, cfg, {}, r2));
        }
    }
    inkling2_capture_target(batch, 2, cfg, payload);
    CHECK(inkling2_sample_target(payload, 4, cfg, {}, rng) < 0);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

namespace {
struct Inkling2ShortlistFixture {};
} // namespace

TEST_CASE(Inkling2ShortlistFixture, isolation_wrap_and_ood) {
    using Map = Inkling2ShortlistMap;
    Map a, b;
    a.begin(60000, 59000, 59001, {4, 40000, 40000, 50000});
    b.begin(60000, 59000, 59001, {});
    CHECK(a.row(4) == 4 && a.row(40000) >= Map::base && b.row(40000) == -1);
    CHECK(a.row(59000) >= Map::base && a.row(59001) >= Map::base);
    a.observe(Map::base); // displaced identity now lives in a later slot
    CHECK(a.row(Map::base) > Map::base);
    a.begin(60000, 59000, 59001, {});
    CHECK(a.ids() == b.ids());
    CHECK(a.row(40000) == -1 && a.row(50000) == -1);
    a.begin(60000, Map::base, 59001, {Map::base + 1, 40000, 40001});
    CHECK(a.row(Map::base) == Map::base && a.row(Map::base + 1) == Map::base + 1);
    CHECK(a.row(40000) >= Map::base && a.row(40001) >= Map::base && a.row(59001) >= Map::base);
    a.begin(60000, -1, -1, {});
    for (int i = 0; i < Map::rows; ++i) CHECK(a.row(i) == i);
    std::vector<int32_t> prompt(Map::capacity);
    std::iota(prompt.begin(), prompt.end(), 40000);
    a.begin(60000, 59000, 59001, prompt);
    a.uploaded();
    a.observe(55000);
    CHECK(a.row(55000) == Map::base && a.pending() == 1);
    for (int i = 1; i < 23; ++i) a.observe(55000 + i);
    CHECK(a.active());
    a.observe(4);
    CHECK(!a.active());
    a.begin(60000, -1, -1, {});
    for (int i = 0; i < 24; ++i) a.observe(i < 5 ? 50000 + i : 0);
    CHECK(a.active()); // 5/24 < 0.22
    a.observe(50006);
    CHECK(!a.active());
}

TEST_CASE(Inkling2ShortlistFixture, physical_q4_rows_match_the_map_after_slot_reuse) {
    using Map = Inkling2ShortlistMap;
    auto * cpu = ggml_backend_cpu_init();
    auto * ctx = ggml_init({4096, nullptr, true});
    Inkling2Weights w;
    w.twodsd.vocab_size = 40000;
    w.eos_id = 39999;
    w.eos_chat_id = 39998;
    w.twodsd.lm_head_q4 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, w.twodsd.vocab_size);
    auto * full = w.twodsd.lm_head_q4;
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    std::vector<uint8_t> bytes(ggml_nbytes(full), 0);
    // Store row ID at byte offset +2 (inside Q4_0 payload, leaving FP16 scale 0.0
    // so dequantized values stay finite and isotropic -> identity fallback).
    for (int i = 0; i < w.twodsd.vocab_size; ++i) std::memcpy(&bytes[i * full->nb[1] + 2], &i, sizeof(i));
    ggml_backend_tensor_set(full, bytes.data(), 0, bytes.size());

    Inkling2DraftShortlist shortlist;
    shortlist.begin(w, {39001, 39002});
    // Observe a pre-prepare cold token (like first prefill token) and verify it
    // survives cold Anti-Cone initialization in prepare().
    shortlist.observe(37777);
    CHECK(shortlist.prepare(cpu));
    auto * compact = shortlist.projection();
    auto * ids = shortlist.global_ids();
    if (compact && ids) {
        std::vector<int32_t> map(Map::rows);
        std::vector<uint8_t> got(ggml_nbytes(compact));
        for (int pass = 0; pass < 3; ++pass) {
            if (pass == 1) {
                shortlist.observe(Map::base);
                shortlist.observe(38000);
            }
            if (pass == 2) shortlist.begin(w, {33000});
            CHECK(shortlist.prepare(cpu));
            CHECK(compact == shortlist.projection() && ids == shortlist.global_ids());
            ggml_backend_tensor_get(ids, map.data(), 0, ggml_nbytes(ids));
            ggml_backend_tensor_get(compact, got.data(), 0, got.size());
            for (int i = 0; i < Map::rows; ++i) {
                CHECK(map[i] >= 0 && map[i] < w.twodsd.vocab_size &&
                      !std::memcmp(&got[i * compact->nb[1]], &bytes[map[i] * full->nb[1]], full->nb[1]));
            }
            if (pass == 0) {
                CHECK(std::find(map.begin(), map.end(), 37777) != map.end());
            }
            if (pass == 2) {
                CHECK(map[Map::base] == 33000);
                CHECK(std::find(map.begin(), map.end(), 39002) == map.end());
                CHECK(std::find(map.begin(), map.end(), 38000) == map.end());
                CHECK(std::find(map.begin(), map.end(), 37777) == map.end());
            }
        }
    }
    shortlist.release();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

// Regression for P1: if replayed cold observations disable the shortlist during
// cold prepare(), the newly allocated device buffer must be released so the
// next request performs a full cold upload instead of reading uninitialized IDs.
TEST_CASE(Inkling2ShortlistFixture, cold_init_failure_releases_buffer_for_next_request) {
    using Map = Inkling2ShortlistMap;
    auto * cpu = ggml_backend_cpu_init();
    auto * ctx = ggml_init({4096, nullptr, true});
    Inkling2Weights w;
    w.twodsd.vocab_size = 40000;
    w.eos_id = 39999;
    w.eos_chat_id = 39998;
    w.twodsd.lm_head_q4 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, w.twodsd.vocab_size);
    auto * full = w.twodsd.lm_head_q4;
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    std::vector<uint8_t> bytes(ggml_nbytes(full), 0);
    // Make low IDs [0..7231] strongly parallel (+56) to mean_w so mean_w > 0,
    // while high IDs [7232..39999] are anti-parallel (-8). Anti-Cone then selects
    // [7232..39999] as canonical top-32K and excludes [0..7231].
    const uint16_t fp16_one = 0x3c00u;
    const uint16_t fp16_eight = 0x4800u;
    for (int i = 0; i < w.twodsd.vocab_size; ++i) {
        uint8_t * row = &bytes[(size_t) i * full->nb[1]];
        const uint16_t scale = (i >= 7232) ? fp16_one : fp16_eight;
        const uint8_t qbyte = (i >= 7232) ? 0x00u : 0xFFu;
        std::memcpy(row, &scale, sizeof(scale));
        std::memset(row + 2, qbyte, full->nb[1] - 2);
        std::memcpy(row + 6, &i, sizeof(i));
    }
    ggml_backend_tensor_set(full, bytes.data(), 0, bytes.size());

    Inkling2DraftShortlist shortlist;
    shortlist.begin(w, {});
    // Before cold prepare(), map uses identity [0..32767], so observing [0..29]
    // looks like 100% hits (active stays true), while accumulating in pending_cold_obs_.
    // Once cold prepare() re-ranks via Anti-Cone, [0..29] all miss -> disables map!
    for (int i = 0; i < 30; ++i) shortlist.observe(i);
    CHECK(!shortlist.prepare(cpu));
    CHECK(shortlist.device_bytes() == 0);
    CHECK(shortlist.projection() == nullptr && shortlist.global_ids() == nullptr);

    // Next request must cleanly allocate and upload ALL 32,768 IDs and rows.
    shortlist.begin(w, {123});
    CHECK(shortlist.prepare(cpu));
    auto * compact = shortlist.projection();
    auto * ids = shortlist.global_ids();
    CHECK(compact != nullptr && ids != nullptr);
    std::vector<int32_t> map(Map::rows);
    std::vector<uint8_t> got(ggml_nbytes(compact));
    ggml_backend_tensor_get(ids, map.data(), 0, ggml_nbytes(ids));
    ggml_backend_tensor_get(compact, got.data(), 0, got.size());
    for (int i = 0; i < Map::rows; ++i) {
        CHECK(map[i] >= 0 && map[i] < w.twodsd.vocab_size);
        CHECK(std::memcmp(&got[(size_t) i * compact->nb[1]],
                          &bytes[(size_t) map[i] * full->nb[1]], full->nb[1]) == 0);
    }

    shortlist.release();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

TEST_CASE(Inkling2ShortlistFixture, anticone_recovers_high_id_antiparallel_q4_rows) {
    using Map = Inkling2ShortlistMap;
    auto * cpu = ggml_backend_cpu_init();
    auto * ctx = ggml_init({4096, nullptr, true});
    Inkling2Weights w;
    w.twodsd.vocab_size = 40000;
    w.eos_id = 39999;
    w.eos_chat_id = 39998;
    w.twodsd.lm_head_q4 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, w.twodsd.vocab_size);
    auto * full = w.twodsd.lm_head_q4;
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    // Construct genuinely anisotropic Q4_0 rows:
    // scale d = +1.0 (FP16 0x3c00). Rare rows have qs=0xFF (+7), so mean_w points along +1.
    // Three high-ID "frequent" rows (35000, 36000, 37000) have qs=0x00 (-8), anti-parallel to mean_w!
    std::vector<uint8_t> bytes(ggml_nbytes(full), 0);
    const uint16_t fp16_one = 0x3c00u;
    for (int i = 0; i < w.twodsd.vocab_size; ++i) {
        uint8_t * row = &bytes[(size_t) i * full->nb[1]];
        std::memcpy(row, &fp16_one, sizeof(fp16_one));
        const uint8_t qbyte = (i == 35000 || i == 36000 || i == 37000) ? 0x00u : 0xFFu;
        std::memset(row + 2, qbyte, full->nb[1] - 2);
    }
    ggml_backend_tensor_set(full, bytes.data(), 0, bytes.size());

    Inkling2DraftShortlist shortlist;
    shortlist.begin(w, {});
    CHECK(shortlist.prepare(cpu));
    std::vector<int32_t> map(Map::rows);
    ggml_backend_tensor_get(shortlist.global_ids(), map.data(), 0, ggml_nbytes(shortlist.global_ids()));
    // EOS tokens pinned first, followed immediately by the anti-parallel high-ID rows inside static base!
    CHECK(map[0] == 39999 && map[1] == 39998);
    CHECK(std::find(map.begin(), map.begin() + 8, 35000) != map.begin() + 8);
    CHECK(std::find(map.begin(), map.begin() + 8, 36000) != map.begin() + 8);
    CHECK(std::find(map.begin(), map.begin() + 8, 37000) != map.begin() + 8);

    shortlist.release();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

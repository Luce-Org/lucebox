// Single-chain sampled verify (Qwen35Backend::do_spec_decode, sampled verify
// on): the committed tokens must be distributed exactly as AR sampling of
// the target. A fake target and drafter run the backend's
// step: sampled_verify_walk over the verify rows, the budget clamp, the
// fast-rollback bonus drop, then the next seed from sampled_verify_next.
// Under a grammar, sampled and greedy verify must also match constrained AR
// decoding, the grammar advanced over each committed token.

#include "CppUnitTestFramework.hpp"
#include "common/gbnf.h"
#include "common/output_constraint.h"
#include "common/sampled_verify.h"
#include "common/sampler.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace luce::common;

namespace {
struct SampledVerifyFixture {};

constexpr int kVocab = 6;

// Next-token logits are a fixed random function of the last two tokens.
class FakeModel {
public:
    FakeModel(uint64_t seed, float scale)
        : table_((size_t)kVocab * kVocab * kVocab) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> normal(0.0f, scale);
        for (float & logit : table_) logit = normal(rng);
    }
    const float * logits(const std::vector<int32_t> & seq) const {
        const int32_t a = seq.size() >= 2 ? seq[seq.size() - 2] : 0;
        const int32_t b = seq.empty() ? 0 : seq.back();
        return table_.data() + (size_t)(a * kVocab + b) * kVocab;
    }
    int32_t argmax(const std::vector<int32_t> & seq) const {
        const float * row = logits(seq);
        int32_t best = 0;
        for (int32_t v = 1; v < kVocab; ++v) {
            if (row[v] > row[best]) best = v;
        }
        return best;
    }

private:
    std::vector<float> table_;
};

using Drafter = std::function<std::vector<int32_t>(
    const std::vector<int32_t> & prefix, int count)>;

// Proposes the target's argmax chain: most drafts accepted, misses still
// happen whenever the sample leaves the mode.
Drafter greedy_drafter(const FakeModel & model) {
    return [&model](const std::vector<int32_t> & prefix, int count) {
        std::vector<int32_t> seq = prefix, out;
        for (int i = 0; i < count; ++i) {
            out.push_back(model.argmax(seq));
            seq.push_back(out.back());
        }
        return out;
    };
}

// Uniform noise: right only by chance.
Drafter noise_drafter(uint64_t seed) {
    auto rng = std::make_shared<std::mt19937_64>(seed);
    return [rng](const std::vector<int32_t> &, int count) {
        std::vector<int32_t> out;
        for (int i = 0; i < count; ++i) {
            out.push_back((int32_t)((*rng)() % kVocab));
        }
        return out;
    };
}

constexpr int kNeverFastRollback = INT_MAX;

// kBackend: sampled_verify_next. The others spend a second draw on a row the
// walk already drew: kAlwaysRedraw draws the tip row fresh every step;
// kRedrawAfterClamp keeps an uncommitted bonus but draws fresh when a clamp
// cut the walk's prefix.
enum class Seed { kBackend, kAlwaysRedraw, kRedrawAfterClamp };

// Letters a..f, one per token, under a grammar that alternates [abc] and
// [def]: the tokens it allows flip at every position, so a verify that checks
// a row against the grammar one position off is caught.
std::shared_ptr<OutputConstraint> alternating_grammar() {
    std::vector<std::string> pieces;
    for (int t = 0; t < kVocab; ++t) pieces.push_back(std::string(1, (char)('a' + t)));
    std::string error;
    auto matcher = gbnf::Matcher::compile("root ::= ([abc] [def])*", "root", error);
    if (!matcher) std::fprintf(stderr, "grammar error: %s\n", error.c_str());
    return std::make_shared<OutputConstraint>(ConstraintVocab::build(std::move(pieces), {}),
                                              std::move(matcher),
                                              OutputConstraint::Options{});
}

struct StepPolicy {
    // rollback_policy.fast_rollback_threshold on a target that supports fast
    // rollback; kNeverFastRollback is legacy replay, which commits the bonus.
    int fast_rollback_threshold = 1;
    // A per-step cap on committed tokens that does not depend on the draws,
    // like the budget clamp but without ending the generation.
    int max_commit = INT_MAX;
    Seed seed = Seed::kBackend;
    // Hand the walk a grammar one token ahead of the root's position.
    bool grammar_off_by_one = false;
};

// One generation of `length` tokens through the backend's chain step. The
// target sees the prompt; the penalty history is the generated tokens only,
// as the backend's out_tokens.
std::vector<int32_t> generate(const FakeModel & target, const Drafter & drafter,
                              const SamplerCfg & sampler,
                              const std::vector<int32_t> & prompt, int width,
                              int length, const StepPolicy & policy,
                              std::mt19937_64 & rng) {
    std::vector<int32_t> context = prompt;
    std::vector<int32_t> out;
    // The commit point advances the grammar over every kept token.
    if (sampler.constraint) sampler.constraint->reset();
    // The prefill's first token is sampled like any other.
    int32_t last_tok = sample_logits(target.logits(context), kVocab, sampler,
                                     out, rng);
    std::vector<float> rows;
    std::vector<int32_t> verify_history;
    while ((int)out.size() < length) {
        const int need_commit_budget =
            std::min(length - (int)out.size(), policy.max_commit);
        std::vector<int32_t> draft_tok = {last_tok};
        std::vector<int32_t> seq = context;
        seq.push_back(last_tok);
        for (int32_t token : drafter(seq, width - 1)) draft_tok.push_back(token);
        const int v_len = (int)draft_tok.size();

        // Verify rows: row i is the target after context + draft_tok[0..i].
        rows.clear();
        for (int i = 0; i < v_len; ++i) {
            if (i > 0) seq.push_back(draft_tok[(size_t)i]);
            const float * row = target.logits(seq);
            rows.insert(rows.end(), row, row + kVocab);
        }
        verify_history = out;
        SamplerCfg walk_sampler = sampler;
        if (policy.grammar_off_by_one && sampler.constraint) {
            walk_sampler.constraint = sampler.constraint->snapshot();
            walk_sampler.constraint->accept(last_tok);
        }
        const SampledVerifyWalk walk = sampled_verify_walk(
            rows.data(), kVocab, v_len, draft_tok.data(), walk_sampler,
            verify_history, rng);
        const int accept_n = walk.accepted;
        int bonus_tok = walk.bonus;
        int commit_n = accept_n + (bonus_tok >= 0 ? 1 : 0);
        if (commit_n > need_commit_budget) {
            commit_n = need_commit_budget;
            if (commit_n <= accept_n) bonus_tok = -1;
        }
        if (accept_n >= policy.fast_rollback_threshold) {
            bonus_tok = -1;
            commit_n = std::min(accept_n, need_commit_budget);
        }
        for (int i = 0; i < commit_n; ++i) {
            const int32_t token = (i < accept_n) ? draft_tok[(size_t)i] : bonus_tok;
            context.push_back(token);
            out.push_back(token);
            if (sampler.constraint) sampler.constraint->accept(token);
        }

        // The tip row (commit_n - 1) is the target after the committed tokens.
        auto draw = [&](int) {
            return sample_logits(target.logits(context), kVocab, sampler, out,
                                 rng);
        };
        switch (policy.seed) {
        case Seed::kBackend:
            last_tok = sampled_verify_next(walk, draft_tok.data(), commit_n, draw);
            break;
        case Seed::kAlwaysRedraw:
            last_tok = draw(commit_n - 1);
            break;
        case Seed::kRedrawAfterClamp:
            last_tok = commit_n == accept_n && walk.bonus >= 0
                ? walk.bonus : draw(commit_n - 1);
            break;
        }
    }
    return out;
}

// P(tokens) under AR sampling, for every sequence of `length` tokens.
std::vector<double> exact_distribution(const FakeModel & target,
                                       const SamplerCfg & sampler,
                                       const std::vector<int32_t> & prompt,
                                       int length) {
    size_t cells = 1;
    for (int i = 0; i < length; ++i) cells *= kVocab;
    std::vector<double> probs(cells, 0.0);
    std::vector<std::pair<float, int>> dist;
    SamplerCfg position = sampler;
    for (size_t cell = 0; cell < cells; ++cell) {
        std::vector<int32_t> seq = prompt, generated;
        double p = 1.0;
        size_t code = cell;
        if (sampler.constraint) {
            sampler.constraint->reset();
            position.constraint = sampler.constraint->snapshot();
        }
        for (int i = 0; i < length && p > 0.0; ++i) {
            const int32_t token = (int32_t)(code % kVocab);
            code /= kVocab;
            sampler_distribution(target.logits(seq), kVocab, position, generated,
                                 dist);
            double q = 0.0;
            for (const auto & entry : dist) {
                if (entry.second == token) q += entry.first;
            }
            p *= q;
            seq.push_back(token);
            generated.push_back(token);
            if (position.constraint) position.constraint->accept(token);
        }
        probs[cell] = p;
    }
    return probs;
}

size_t cell_of(const std::vector<int32_t> & tokens) {
    size_t cell = 0, scale = 1;
    for (int32_t token : tokens) {
        cell += (size_t)token * scale;
        scale *= kVocab;
    }
    return cell;
}

// 200K generations of 4 tokens over 6^4 cells, fixed seeds. The target is
// peaked (logit scale 2), so sampling noise alone gives a total variation of a
// few thousandths here; the bound is 0.025. A flat target would need a looser
// bound: 200K draws over 1296 equal cells give about 0.03.
constexpr int kRuns = 200000;
constexpr int kLength = 4;
constexpr int kWidth = 3;  // seed + 2 drafts: 4 tokens span step boundaries
constexpr double kTvBound = 0.025;

double total_variation(const FakeModel & target, const Drafter & drafter,
                       const SamplerCfg & sampler, const StepPolicy & policy,
                       uint64_t seed) {
    const std::vector<int32_t> prompt = {1, 2};
    const std::vector<double> exact =
        exact_distribution(target, sampler, prompt, kLength);
    std::vector<double> counts(exact.size(), 0.0);
    std::mt19937_64 rng(seed);
    for (int run = 0; run < kRuns; ++run) {
        counts[cell_of(generate(target, drafter, sampler, prompt, kWidth,
                                kLength, policy, rng))] += 1.0;
    }
    double tv = 0.0;
    for (size_t cell = 0; cell < exact.size(); ++cell) {
        tv += std::fabs(counts[cell] / kRuns - exact[cell]);
    }
    tv *= 0.5;
    std::fprintf(stderr, "  threshold=%d max_commit=%d tv=%.4f\n",
                 policy.fast_rollback_threshold == kNeverFastRollback
                     ? -1 : policy.fast_rollback_threshold,
                 policy.max_commit == INT_MAX ? -1 : policy.max_commit, tv);
    return tv;
}

SamplerCfg thinking_sampler() {
    SamplerCfg sampler;
    sampler.temp = 1.0f;
    sampler.top_p = 0.95f;
    sampler.top_k = 20;
    return sampler;
}

// top_k below the vocab and a repetition penalty: the seed must be drawn
// with the same history a fresh AR draw would use.
SamplerCfg penalized_sampler() {
    SamplerCfg sampler;
    sampler.temp = 0.8f;
    sampler.top_p = 0.9f;
    sampler.top_k = 4;
    sampler.rep_pen = 1.3f;
    return sampler;
}

// Temperature alone: under a grammar, rejection sampling then draws from the
// masked distribution exactly, which is what exact_distribution computes.
SamplerCfg constrained_sampler() {
    SamplerCfg sampler;
    sampler.temp = 0.9f;
    sampler.constraint = alternating_grammar();
    return sampler;
}

// Greedy decoding under the sampler's grammar, as the backend's chain step
// runs it: the target's argmax rows, constrained_greedy_walk, the budget
// clamp, fast rollback or replay, and the next root checked against the
// grammar at the commit point. With `walk_grammar_off_by_one` the walk is
// handed a grammar a token ahead.
std::vector<int32_t> generate_greedy(const FakeModel & target, const Drafter & drafter,
                                     const SamplerCfg & sampler,
                                     const std::vector<int32_t> & prompt, int width,
                                     int length, int fast_rollback_threshold,
                                     bool walk_grammar_off_by_one = false) {
    std::vector<int32_t> context = prompt;
    std::vector<int32_t> out;
    std::mt19937_64 rng(0);
    sampler.constraint->reset();
    auto constrained_argmax = [&](const std::vector<int32_t> & seq) {
        const int32_t best = target.argmax(seq);
        if (sampler.constraint->allows(best)) return best;
        return (int32_t)sample_logits(target.logits(seq), kVocab, sampler, out, rng);
    };
    int32_t last_tok = constrained_argmax(context);
    while ((int)out.size() < length) {
        const int need_commit_budget = length - (int)out.size();
        std::vector<int32_t> draft_tok = {last_tok};
        std::vector<int32_t> seq = context;
        seq.push_back(last_tok);
        for (int32_t token : drafter(seq, width - 1)) draft_tok.push_back(token);
        const int v_len = (int)draft_tok.size();
        std::vector<int32_t> target_tok;
        std::vector<std::vector<int32_t>> row_seq;
        for (int i = 0; i < v_len; ++i) {
            if (i > 0) seq.push_back(draft_tok[(size_t)i]);
            target_tok.push_back(target.argmax(seq));
            row_seq.push_back(seq);
        }
        SamplerCfg walk_sampler = sampler;
        if (walk_grammar_off_by_one) {
            walk_sampler.constraint = sampler.constraint->snapshot();
            walk_sampler.constraint->accept(last_tok);
        }
        const int accept_n = constrained_greedy_walk(
            target_tok.data(), v_len, draft_tok.data(), walk_sampler,
            [&](int row, int & vocab) {
                vocab = kVocab;
                return target.logits(row_seq[(size_t)row]);
            });
        int bonus_tok = accept_n < v_len ? target_tok[(size_t)accept_n - 1] : -1;
        int commit_n = accept_n + (bonus_tok >= 0 ? 1 : 0);
        if (commit_n > need_commit_budget) {
            commit_n = need_commit_budget;
            if (commit_n <= accept_n) bonus_tok = -1;
        }
        int32_t replay_last_tok = -1;
        if (accept_n >= fast_rollback_threshold) {
            bonus_tok = -1;
            commit_n = std::min(accept_n, need_commit_budget);
            replay_last_tok = target_tok[(size_t)commit_n - 1];
        }
        for (int i = 0; i < commit_n; ++i) {
            const int32_t token = (i < accept_n) ? draft_tok[(size_t)i] : bonus_tok;
            context.push_back(token);
            out.push_back(token);
            sampler.constraint->accept(token);
        }
        // Replay: the target's plain argmax after the committed tokens.
        if (replay_last_tok < 0) replay_last_tok = target.argmax(context);
        last_tok = sampler.constraint->allows(replay_last_tok)
            ? replay_last_tok : constrained_argmax(context);
    }
    return out;
}

std::vector<int32_t> generate_greedy_ar(const FakeModel & target, const SamplerCfg & sampler,
                                        const std::vector<int32_t> & prompt, int length) {
    std::vector<int32_t> context = prompt;
    std::vector<int32_t> out;
    std::mt19937_64 rng(0);
    sampler.constraint->reset();
    while ((int)out.size() < length) {
        const int32_t token = sample_logits(target.logits(context), kVocab, sampler, out, rng);
        context.push_back(token);
        out.push_back(token);
        sampler.constraint->accept(token);
    }
    return out;
}

// Each draw's row index, returned as 1000 + row.
struct DrawRecorder {
    std::vector<int> rows;
    int32_t operator()(int row) {
        rows.push_back(row);
        return 1000 + row;
    }
};
}  // namespace

// Fast rollback from one accepted token (the default policy), fast rollback
// from two, and legacy replay that commits the bonus: all exact.
TEST_CASE(SampledVerifyFixture, committed_tokens_match_ar_sampling) {
    const FakeModel target(11, 2.0f);
    const Drafter drafters[] = {greedy_drafter(target), noise_drafter(5)};
    for (const SamplerCfg & sampler : {thinking_sampler(), penalized_sampler()}) {
        for (const Drafter & drafter : drafters) {
            for (int threshold : {1, 2, kNeverFastRollback}) {
                StepPolicy policy;
                policy.fast_rollback_threshold = threshold;
                CHECK(total_variation(target, drafter, sampler, policy, 7) <
                      kTvBound);
            }
        }
    }
}

// A clamp that keeps fewer tokens than the walk accepted, and lets the
// generation go on, still commits exact samples: the seed is the walk's draw
// at the kept tip's row, which matched the next draft.
TEST_CASE(SampledVerifyFixture, clamped_steps_match_ar_sampling) {
    const FakeModel target(11, 2.0f);
    StepPolicy policy;
    policy.max_commit = 1;
    CHECK(total_variation(target, greedy_drafter(target), thinking_sampler(),
                          policy, 7) < kTvBound);
}

// The bound has power: redrawing the tip row after the walk drew it gives
// the draft token a second chance after a miss (fast rollback), and takes
// one away after a clamp.
TEST_CASE(SampledVerifyFixture, redrawing_a_drawn_row_is_caught) {
    const FakeModel target(11, 2.0f);
    StepPolicy miss;
    miss.seed = Seed::kAlwaysRedraw;
    CHECK(total_variation(target, greedy_drafter(target), thinking_sampler(),
                          miss, 7) > 2 * kTvBound);
    StepPolicy clamp;
    clamp.seed = Seed::kRedrawAfterClamp;
    clamp.max_commit = 1;
    CHECK(total_variation(target, greedy_drafter(target), thinking_sampler(),
                          clamp, 7) > 2 * kTvBound);
}

TEST_CASE(SampledVerifyFixture, walk_keeps_drafts_while_they_match) {
    // Rows peaked on 3, then 4, then 5 (temperature 0: post-penalty argmax).
    std::vector<float> rows(3 * kVocab, 0.0f);
    rows[0 * kVocab + 3] = 10.0f;
    rows[1 * kVocab + 4] = 10.0f;
    rows[2 * kVocab + 5] = 10.0f;
    const SamplerCfg greedy;
    std::mt19937_64 rng(1);
    std::vector<int32_t> history = {9};
    const int32_t whole[] = {2, 3, 4};
    SampledVerifyWalk walk = sampled_verify_walk(rows.data(), kVocab, 3, whole,
                                                 greedy, history, rng);
    CHECK(walk.accepted == 3);
    CHECK(walk.bonus == -1);
    CHECK((history == std::vector<int32_t>{9, 2, 3, 4}));

    history = {9};
    const int32_t miss[] = {2, 3, 1};
    walk = sampled_verify_walk(rows.data(), kVocab, 3, miss, greedy, history,
                               rng);
    CHECK(walk.accepted == 2);
    CHECK(walk.bonus == 4);
    CHECK((history == std::vector<int32_t>{9, 2, 3}));

    // A draw the caller rewrites ends the walk even when it matches.
    history = {9};
    walk = sampled_verify_walk(rows.data(), kVocab, 3, whole, greedy, history,
                               rng, [](int32_t token, int) { return token == 4; });
    CHECK(walk.accepted == 2);
    CHECK(walk.bonus == 4);
}

TEST_CASE(SampledVerifyFixture, walk_draws_rows_only_up_to_the_first_mismatch) {
    // Sampled rows (thinking sampler) drawn row by row give the same walk, RNG
    // stream and history as the walk over the whole block, and the rows after
    // the mismatch are never asked for.
    const int width = 6;
    std::vector<float> rows(width * kVocab);
    std::mt19937_64 fill(5);
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    for (float & x : rows) x = u(fill);
    const SamplerCfg cfg = thinking_sampler();
    for (uint64_t seed = 1; seed <= 64; ++seed) {
        int32_t tokens[width] = {7};
        std::mt19937_64 probe(seed);
        std::vector<int32_t> probe_history = {9, 7};
        for (int i = 0; i + 1 < width; ++i) {   // drafts equal to the draws up to row 2, then a miss
            const int32_t t = sample_logits(rows.data() + (size_t)i * kVocab, kVocab, cfg,
                                            probe_history, probe);
            tokens[i + 1] = i < 2 ? t : (t + 1) % kVocab;
            probe_history.push_back(tokens[i + 1]);
        }
        std::mt19937_64 rng_all(seed), rng_rows(seed);
        std::vector<int32_t> hist_all = {9}, hist_rows = {9};
        const SampledVerifyWalk all = sampled_verify_walk(rows.data(), kVocab, width, tokens,
                                                          cfg, hist_all, rng_all);
        std::vector<int> asked;
        const SampledVerifyWalk lazy = sampled_verify_walk_draws(
            [&](int i, const SamplerCfg & round, const std::vector<int32_t> & h,
                std::mt19937_64 & r) {
                asked.push_back(i);
                return sample_logits(rows.data() + (size_t)i * kVocab, kVocab, round, h, r);
            },
            width, tokens, cfg, hist_rows, rng_rows, [](int32_t, int) { return false; });
        CHECK(lazy.accepted == all.accepted);
        CHECK(lazy.bonus == all.bonus);
        CHECK(hist_rows == hist_all);
        CHECK(rng_rows() == rng_all());
        CHECK(all.accepted == 3);
        CHECK(all.bonus >= 0);
        CHECK((asked == std::vector<int>{0, 1, 2}));
    }
    // A row that cannot be read ends the walk with nothing kept.
    std::mt19937_64 rng(1);
    std::vector<int32_t> history = {9};
    const int32_t tokens[] = {2, 3, 4};
    const SampledVerifyWalk failed = sampled_verify_walk_draws(
        [](int, const SamplerCfg &, const std::vector<int32_t> &, std::mt19937_64 &) {
            return -1;
        },
        3, tokens, cfg, history, rng, [](int32_t, int) { return false; });
    CHECK(failed.accepted == 0);
    CHECK(failed.bonus == -1);
}

TEST_CASE(SampledVerifyFixture, next_reuses_the_draw_at_the_kept_tip) {
    const int32_t tokens[] = {10, 11, 12, 13};
    SampledVerifyWalk walk;
    walk.accepted = 3;
    walk.bonus = 77;
    DrawRecorder rec;
    // Fast rollback: the bonus ended the walk at row 2 and was not committed.
    CHECK(sampled_verify_next(walk, tokens, 3, std::ref(rec)) == 77);
    // A clamp kept 2 of 3: row 1 drew tokens[2].
    CHECK(sampled_verify_next(walk, tokens, 2, std::ref(rec)) == 12);
    CHECK(rec.rows.empty());
    // The replay committed the bonus: one draw from the row after it.
    CHECK(sampled_verify_next(walk, tokens, 4, std::ref(rec)) == 1003);
    // Every draft matched: one draw from the last row.
    walk.bonus = -1;
    CHECK(sampled_verify_next(walk, tokens, 3, std::ref(rec)) == 1002);
    CHECK((rec.rows == std::vector<int>{3, 2}));
    CHECK(sampled_verify_next(walk, tokens, 0, std::ref(rec)) == -1);
}

// Under a grammar the walk draws from a snapshot advanced over the root and
// each kept draft: still exact against constrained AR sampling, and a grammar
// one token off is caught.
TEST_CASE(SampledVerifyFixture, constrained_tokens_match_constrained_ar_sampling) {
    const FakeModel target(11, 2.0f);
    const SamplerCfg sampler = constrained_sampler();
    const Drafter drafters[] = {greedy_drafter(target), noise_drafter(5)};
    for (const Drafter & drafter : drafters) {
        for (int threshold : {1, kNeverFastRollback}) {
            StepPolicy policy;
            policy.fast_rollback_threshold = threshold;
            CHECK(total_variation(target, drafter, sampler, policy, 7) < kTvBound);
        }
    }
    StepPolicy clamp;
    clamp.max_commit = 1;
    CHECK(total_variation(target, greedy_drafter(target), sampler, clamp, 7) < kTvBound);
    StepPolicy off;
    off.grammar_off_by_one = true;
    CHECK(total_variation(target, greedy_drafter(target), sampler, off, 7) > 2 * kTvBound);
}

// Greedy verify under a grammar commits exactly the tokens constrained greedy
// AR decoding does, whichever drafter, width and rollback policy.
TEST_CASE(SampledVerifyFixture, constrained_greedy_matches_constrained_ar) {
    SamplerCfg sampler;
    sampler.constraint = alternating_grammar();
    const std::vector<int32_t> prompt = {1, 2};
    constexpr int kTokens = 24;
    int rewritten_runs = 0;
    for (uint64_t model_seed = 1; model_seed <= 40; ++model_seed) {
        const FakeModel target(model_seed, 2.0f);
        const std::vector<int32_t> ar = generate_greedy_ar(target, sampler, prompt, kTokens);
        // The grammar changes the argmax path for most models.
        std::vector<int32_t> context = prompt, plain;
        for (int i = 0; i < kTokens; ++i) {
            plain.push_back(target.argmax(context));
            context.push_back(plain.back());
        }
        if (plain != ar) ++rewritten_runs;
        const Drafter drafters[] = {greedy_drafter(target), noise_drafter(model_seed)};
        for (const Drafter & drafter : drafters) {
            for (int width : {1, 2, 4}) {
                for (int threshold : {1, 3, kNeverFastRollback}) {
                    CHECK((generate_greedy(target, drafter, sampler, prompt, width, kTokens,
                                           threshold) == ar));
                }
            }
        }
    }
    CHECK(rewritten_runs >= 30);
    // A grammar one token off commits other tokens.
    const FakeModel target(3, 2.0f);
    CHECK((generate_greedy(target, greedy_drafter(target), sampler, prompt, 4, kTokens, 1,
                           /*walk_grammar_off_by_one=*/true) !=
           generate_greedy_ar(target, sampler, prompt, kTokens)));
}

TEST_CASE(SampledVerifyFixture, topk_sampler_distribution_matches_exact_sampler_distribution) {
    constexpr int V = 128;
    constexpr int KTop = 32;
    std::mt19937_64 rng(99);
    std::normal_distribution<float> norm(0.0f, 3.0f);

    auto compare_dist = [](const std::vector<std::pair<float, int>> & a,
                           const std::vector<std::pair<float, int>> & b) {
        std::vector<float> pa(V, 0.0f), pb(V, 0.0f);
        for (const auto & e : a) pa[(size_t) e.second] += e.first;
        for (const auto & e : b) pb[(size_t) e.second] += e.first;
        float max_diff = 0.0f;
        for (int i = 0; i < V; ++i) {
            max_diff = std::max(max_diff, std::fabs(pa[(size_t) i] - pb[(size_t) i]));
        }
        return max_diff;
    };

    for (int trial = 0; trial < 20; ++trial) {
        std::vector<float> logits(V);
        for (float & x : logits) x = norm(rng);
        // Extract exact top-KTop in shuffled order (simulating unsorted GPU top_k).
        std::vector<std::pair<float, int32_t>> ranked(V);
        for (int i = 0; i < V; ++i) ranked[(size_t) i] = {logits[(size_t) i], i};
        std::partial_sort(ranked.begin(), ranked.begin() + KTop, ranked.end(),
                          [](const auto & a, const auto & b) {
                              return a.first > b.first || (a.first == b.first && a.second < b.second);
                          });
        std::vector<float> vals(KTop);
        std::vector<int32_t> ids(KTop);
        for (int i = 0; i < KTop; ++i) {
            const int idx = (i * 7 + trial) % KTop;
            vals[(size_t) idx] = ranked[(size_t) i].first;
            ids[(size_t) idx]  = ranked[(size_t) i].second;
        }

        // Case 1: top_k + top_p exact match.
        {
            SamplerCfg cfg;
            cfg.temp = 0.8f;
            cfg.top_k = 20;
            cfg.top_p = 0.9f;
            std::vector<std::pair<float, int>> exact_d, fast_d;
            sampler_distribution(logits.data(), V, cfg, nullptr, 0, exact_d);
            CHECK(topk_sampler_distribution(vals.data(), ids.data(), KTop, KTop, false,
                                            V, cfg, /*require_exact=*/true, fast_d));
            CHECK(compare_dist(exact_d, fast_d) < 1e-5f);
        }

        // Case 2: min_p only (boost top logit so min_p threshold clears floor).
        {
            std::vector<float> peaked = logits;
            peaked[(size_t) ranked[0].second] = 20.0f;
            std::vector<float> pvals = vals;
            for (int i = 0; i < KTop; ++i) {
                if (ids[(size_t) i] == ranked[0].second) pvals[(size_t) i] = 20.0f;
            }
            SamplerCfg cfg;
            cfg.temp = 1.0f;
            cfg.min_p = 0.05f;
            std::vector<std::pair<float, int>> exact_d, fast_d;
            sampler_distribution(peaked.data(), V, cfg, nullptr, 0, exact_d);
            CHECK(topk_sampler_distribution(pvals.data(), ids.data(), KTop, KTop, false,
                                            V, cfg, /*require_exact=*/true, fast_d));
            CHECK(compare_dist(exact_d, fast_d) < 1e-5f);
        }

        // Case 3: split target+expert top-k (2 shards of KTop/2 each).
        {
            constexpr int Half = V / 2;
            constexpr int KS = 16;
            std::vector<std::pair<float, int32_t>> r0(Half), r1(Half);
            for (int i = 0; i < Half; ++i) {
                r0[(size_t) i] = {logits[(size_t) i], i};
                r1[(size_t) i] = {logits[(size_t) (Half + i)], Half + i};
            }
            auto cmp = [](const auto & a, const auto & b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            };
            std::partial_sort(r0.begin(), r0.begin() + KS, r0.end(), cmp);
            std::partial_sort(r1.begin(), r1.begin() + KS, r1.end(), cmp);
            std::vector<float> svals(2 * KS);
            std::vector<int32_t> sids(2 * KS);
            for (int i = 0; i < KS; ++i) {
                svals[(size_t) i]      = r0[(size_t) i].first;
                sids[(size_t) i]       = r0[(size_t) i].second;
                svals[(size_t) (KS+i)] = r1[(size_t) i].first;
                sids[(size_t) (KS+i)]  = r1[(size_t) i].second;
            }
            SamplerCfg cfg;
            cfg.temp = 1.0f;
            cfg.top_k = 10;
            cfg.top_p = 0.95f;
            std::vector<std::pair<float, int>> exact_d, fast_d;
            sampler_distribution(logits.data(), V, cfg, nullptr, 0, exact_d);
            if (topk_sampler_distribution(svals.data(), sids.data(), 2 * KS, KS, true,
                                          V, cfg, /*require_exact=*/true, fast_d)) {
                CHECK(compare_dist(exact_d, fast_d) < 1e-5f);
            }
        }
    }

    // Boundary safety checks: tie at floor, duplicate id, and top_k >= n_cand must return false when require_exact.
    {
        float vals[4] = {5.0f, 3.0f, 1.0f, 1.0f};
        int32_t ids[4] = {0, 1, 2, 3};
        SamplerCfg cfg;
        cfg.temp = 1.0f;
        cfg.top_k = 3; // 3rd entry equals floor (1.0f) -> unsafe tie!
        std::vector<std::pair<float, int>> out;
        CHECK(!topk_sampler_distribution(vals, ids, 4, 4, false, V, cfg, true, out));
        cfg.top_k = 2; // 2nd entry (3.0f) > floor (1.0f) -> safe!
        CHECK(topk_sampler_distribution(vals, ids, 4, 4, false, V, cfg, true, out));
        // Duplicate ID must be rejected even when require_exact is false.
        int32_t dup_ids[4] = {0, 1, 1, 3};
        CHECK(!topk_sampler_distribution(vals, dup_ids, 4, 4, false, V, cfg, false, out));
    }
}

TEST_CASE(SampledVerifyFixture, stochastic_spec_coupling_preserves_exact_target_marginal) {
    // Verify Leviathan/Chen accept-or-residual reproduces target distribution p
    // identically across matched, mismatched, temperature-skewed, and disjoint-support q,
    // and strictly raises acceptance over 1-hot greedy drafting.
    const std::vector<std::pair<float, int>> p = {
        {0.40f, 0}, {0.25f, 1}, {0.15f, 2}, {0.10f, 3}, {0.06f, 4}, {0.04f, 5}
    };
    const std::vector<std::vector<std::pair<float, int>>> qs = {
        // 1. Exact match q == p (acceptance should be 100%)
        p,
        // 2. Realistic slightly off drafter
        {{0.32f, 0}, {0.30f, 1}, {0.12f, 2}, {0.14f, 3}, {0.08f, 4}, {0.04f, 5}},
        // 3. Truncated / support-mismatched drafter (includes token 6 outside p, omits token 5)
        {{0.50f, 0}, {0.20f, 1}, {0.10f, 2}, {0.20f, 6}},
        // 4. 1-hot greedy drafter (argmax = token 0 -> acceptance = p(0) = 0.40)
        {{1.0f, 0}},
    };

    constexpr int kVocabTest = 8;
    constexpr int kDraws = 250000;
    std::mt19937_64 rng(20261227);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    double acc_rates[4] = {};
    for (size_t qi = 0; qi < qs.size(); ++qi) {
        const auto & q = qs[qi];
        std::vector<int> counts(kVocabTest, 0);
        int accepted = 0;
        for (int n = 0; n < kDraws; ++n) {
            const int32_t d = sampler_draw(q, u01(rng));
            int32_t tok = -1;
            if (stochastic_spec_accept_or_residual(d, p, q, kVocabTest, rng, tok)) {
                ++accepted;
            }
            CHECK(tok >= 0 && tok < kVocabTest);
            ++counts[(size_t) tok];
        }
        acc_rates[qi] = (double) accepted / (double) kDraws;
        std::vector<double> p_ref(kVocabTest, 0.0);
        for (const auto & e : p) p_ref[(size_t) e.second] = e.first;
        double tv = 0.0;
        for (int v = 0; v < kVocabTest; ++v) {
            const double emp = (double) counts[(size_t) v] / (double) kDraws;
            tv += 0.5 * std::fabs(emp - p_ref[(size_t) v]);
        }
        CHECK(tv < 0.005);
        // Token 6 has p(6) == 0 -> must NEVER be emitted even when q(6) == 0.20!
        CHECK(counts[6] == 0);
    }
    CHECK(acc_rates[0] > 0.999);
    CHECK(acc_rates[1] > acc_rates[3] + 0.40); // realistic q beats 1-hot greedy (0.40) by > +40pp
    CHECK(std::fabs(acc_rates[3] - 0.40) < 0.01);

    // Eligibility guard: unseeded temp > 0 without grammar or effective greedy.
    {
        SamplerCfg cfg;
        cfg.temp = 0.8f;
        CHECK(stochastic_spec_eligible(cfg));
        cfg.seed = 42;
        CHECK(!stochastic_spec_eligible(cfg));
        cfg.seed = 0;
        cfg.has_seed = true;
        CHECK(!stochastic_spec_eligible(cfg));
        cfg.has_seed = false;
        cfg.temp = 0.0f;
        CHECK(!stochastic_spec_eligible(cfg));
        cfg.temp = 0.8f;
        cfg.top_k = 1;
        CHECK(!stochastic_spec_eligible(cfg));
        cfg.top_k = 20;
        cfg.constraint = alternating_grammar();
        CHECK(!stochastic_spec_eligible(cfg));
    }
}

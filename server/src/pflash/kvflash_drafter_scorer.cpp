#include "kvflash_drafter_scorer.h"

#include "common/kvflash_pflash_map.h"
#include "pflash_chat_turn.h"
#include "qwen35_drafter.h"
#include "server/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace luce::common {

namespace {

constexpr int kPflash2Lookahead = 128;  // the release PFlash2 request lookahead (score_chunks)
constexpr int kLookahead  = 8;
constexpr int kPoolKernel = 13;
constexpr int kMinSegment = 4096;

// Tail-attention token scores for `ids` from the Qwen3.5-0.8B drafter:
// the all-layer running-max scorer with AvgPool smoothing. Same math as
// drafter_score_and_compress with the legacy scorer.
bool score_tokens_direct(DrafterContext & ctx, const std::vector<int32_t> & ids,
                         std::vector<float> & out) {
    if (!ctx.state) return false;
    const luce::pflash::PFlashSelectionConfig experiment;
    std::vector<float> scores;
    if (qwen35_score_and_compress(ctx.state->weights, ids,
                                  /*keep_ratio=*/1.0f, /*chunk_size=*/64,
                                  kLookahead, kPoolKernel,
                                  /*score_query_end=*/-1,
                                  experiment,
                                  /*required_instruction_spans=*/{},
                                  &scores).empty() ||
        scores.size() != ids.size()) {
        return false;
    }
    out = std::move(scores);
    return true;
}

void z_normalize(float * v, size_t n) {
    if (n == 0) return;
    double mean = 0;
    for (size_t i = 0; i < n; i++) mean += v[i];
    mean /= n;
    double var = 0;
    for (size_t i = 0; i < n; i++) var += (v[i] - mean) * (v[i] - mean);
    const float inv = 1.0f / ((float)std::sqrt(var / n) + 1e-6f);
    for (size_t i = 0; i < n; i++) v[i] = (float)((v[i] - mean) * inv);
}

// Score `ids` with allocation-failure resilience: try the full forward;
// on failure split into two equal halves, score each with the TRUE query
// tail (last kLookahead ids) appended so relevance stays query-aware, and
// z-normalize per segment so the merged ranking is comparable. Recursion
// floor kMinSegment. The drafter's per-call buffers (~10 KB/token) can
// fail on a fragmented CUDA heap at 32K+ even when total free VRAM is
// ample; segmented scoring trades exact cross-segment calibration for
// robustness.
bool score_tokens_resilient(DrafterContext & ctx, const std::vector<int32_t> & ids,
                            std::vector<float> & out) {
    if (score_tokens_direct(ctx, ids, out)) {
        z_normalize(out.data(), out.size());
        return true;
    }
    const int S = (int)ids.size();
    if (S <= kMinSegment) return false;

    std::fprintf(stderr, "[kvflash-scorer] forward failed at S=%d, bisecting\n", S);
    const int mid = S / 2;
    std::vector<int32_t> tail(ids.end() - kLookahead, ids.end());

    std::vector<int32_t> left(ids.begin(), ids.begin() + mid);
    left.insert(left.end(), tail.begin(), tail.end());
    std::vector<float> ls;
    if (!score_tokens_resilient(ctx, left, ls)) return false;

    std::vector<int32_t> right(ids.begin() + mid, ids.end());
    std::vector<float> rs;
    if (!score_tokens_resilient(ctx, right, rs)) return false;

    out.assign((size_t)S, 0.0f);
    std::copy(ls.begin(), ls.begin() + mid, out.begin());          // drop tail scores
    std::copy(rs.begin(), rs.begin() + (S - mid), out.begin() + mid);
    return true;
}

// Ids the target vocabulary has beyond the drafter's fold into its range (see KvFlashDrafterScorer).
std::vector<int32_t> fold_to_drafter_vocab(const std::vector<int32_t> & ids, int32_t vocab_clamp) {
    std::vector<int32_t> out = ids;
    if (vocab_clamp > 1001) {   // fold range must stay positive
        for (auto & t : out) {
            if (t >= vocab_clamp) t = 1000 + t % (vocab_clamp - 1000);
        }
    }
    return out;
}

bool score_cross_tok_tail_attention(
        DrafterContext & ctx,
        const DecodedPrompt & tgt,
        const Tokenizer & drf_tok,
        const std::vector<int32_t> & dids,
        int chunk_tokens,
        std::vector<float> & out) {
    const int S = (int) tgt.token_begin.size();
    const int D = (int) dids.size();
    if (S <= 0 || D < kLookahead + 1 || chunk_tokens <= 0) return false;
    std::vector<float> dmid((size_t) D);
    std::vector<int32_t> one(1);
    size_t pos = 0;
    for (int i = 0; i < D; i++) {
        one[0] = dids[(size_t) i];
        const size_t len = drf_tok.decode(one).size();
        dmid[(size_t) i] = (float) pos + (float) len * 0.5f;
        pos += len;
    }
    std::vector<float> dscore;
    if (!score_tokens_resilient(ctx, dids, dscore)) return false;

    const int n_chunks = (S + chunk_tokens - 1) / chunk_tokens;
    out.assign((size_t) n_chunks, 0.0f);
    std::vector<int> counts((size_t) n_chunks, 0);
    int d = 0;
    for (int c = 0; c < n_chunks; c++) {
        const int end_tok = std::min(S, (c + 1) * chunk_tokens);
        const float span_end = (float) (end_tok < S ? tgt.token_begin[(size_t) end_tok]
                                                    : tgt.text.size());
        while (d < D && dmid[(size_t) d] < span_end) {
            out[(size_t) c] += dscore[(size_t) d];
            counts[(size_t) c]++;
            d++;
        }
        if (counts[(size_t) c] > 0) out[(size_t) c] /= (float) counts[(size_t) c];
    }
    return true;
}

} // namespace

bool KvFlashDrafterScorer::score_chunks(const std::vector<int32_t> & ids,
                                   int chunk_tokens,
                                   std::vector<float> & out) {
    const int S = (int)ids.size();
    out.clear();
    if (!ctx_ || !ctx_->loaded || S < kLookahead + 1 || chunk_tokens <= 0) return false;

    const std::vector<int32_t> score_ids = fold_to_drafter_vocab(ids, vocab_clamp_);

    std::vector<float> smooth;
    if (!score_tokens_resilient(*ctx_, score_ids, smooth)) return false;

    const int n_chunks = (S + chunk_tokens - 1) / chunk_tokens;
    out.assign((size_t)n_chunks, 0.0f);
    for (int c = 0; c < n_chunks; c++) {
        const int s_ = c * chunk_tokens, e_ = std::min(S, (c + 1) * chunk_tokens);
        float m = 0.0f;
        for (int j = s_; j < e_; j++) m += smooth[j];
        out[c] = m / std::max(1, e_ - s_);
    }
    return true;
}

bool KvFlashPFlash2Scorer::score_chunks(const std::vector<int32_t> & ids, int chunk_tokens,
                                        std::vector<float> & out) {
    const int S = (int)ids.size();
    out.clear();
    segments_ = 0;
    stats_ = {};
    if (!ctx_ || !ctx_->loaded || S < kPflash2Lookahead + 1 || chunk_tokens <= 0) return false;

    // The drafter shares the target's tokenizer: the ids go through unchanged.
    std::string err;
    const int64_t n_vocab = ctx_->state ? ctx_->state->weights.embedder.n_vocab : 0;
    if (!kvflash_pflash2_ids_fit(ids, n_vocab, err)) { std::fprintf(stderr, "[kvflash] pflash2: %s\n", err.c_str()); return false; }

    // The release request: lookahead 128, the query ends at the last message's content,
    // keep 1.0, chunk 256, pool 1, suffix candidates, every message mapped.
    const PFlashRequestMessages msgs = kvflash_message_map(ids, roles_);
    if (!msgs.all_error.empty()) { std::fprintf(stderr, "[kvflash] pflash2: message map: %s\n", msgs.all_error.c_str()); return false; }
    // The request path's strict selection records every candidate with its density (the attention lift);
    // the selection itself is not used.
    const int query_end = kvflash_message_query_end(msgs);
    if (query_end <= 0) { std::fprintf(stderr, "[kvflash] pflash2: the last message is empty, no query\n"); return false; }
    const std::vector<int32_t> kept = drafter_score_and_compress(
        *ctx_, ids, /*keep_ratio=*/1.0f, /*chunk_size=*/256, /*n_lookahead=*/kPflash2Lookahead, /*pool_kernel=*/1,
        query_end, {}, /*query_suffix_candidates=*/true, {}, {-1, -1}, &msgs);
    const auto & lifts = pflash_last_candidate_lifts();
    if (kept.empty() || lifts.empty()) return false;

    std::vector<PFlashTokenSpan> spans;
    std::vector<double> density;
    for (const auto & l : lifts) {
        spans.push_back(l.span);
        density.push_back(kvflash_pflash_rank_score(l.lift, l.rank_score));
    }
    out = kvflash_pflash_chunk_scores(spans, density, S, chunk_tokens);
    stats_ = pflash_last_scoring_stats();
    segments_ = (int)spans.size();
    return !out.empty();
}

// ── KvFlashCrossTokScorer ───────────────────────────────────────────────

struct KvFlashCrossTokScorer::Toks {
    Tokenizer target;
    Tokenizer drafter;
};

KvFlashCrossTokScorer::~KvFlashCrossTokScorer() { delete toks_; }

bool KvFlashCrossTokScorer::ensure_tokenizers() {
    if (toks_) return true;
    if (toks_failed_) return false;
    auto * t = new Toks();
    if (!t->target.load_from_gguf(target_gguf_.c_str()) ||
        !t->drafter.load_from_gguf(drafter_gguf_.c_str())) {
        std::fprintf(stderr, "[kvflash] cross-tokenizer scorer: tokenizer load "
                             "failed (%s / %s)\n",
                     target_gguf_.c_str(), drafter_gguf_.c_str());
        delete t;
        toks_failed_ = true;
        return false;
    }
    toks_ = t;
    return true;
}

bool KvFlashCrossTokScorer::score_chunks(const std::vector<int32_t> & ids,
                                         int chunk_tokens,
                                         std::vector<float> & out) {
    const int S = (int)ids.size();
    out.clear();
    if (!ctx_ || !ctx_->loaded || S < kLookahead + 1 || chunk_tokens <= 0) return false;
    if (!ensure_tokenizers()) return false;

    const DecodedPrompt tgt = decode_prompt_with_offsets(toks_->target, ids);
    const std::vector<int32_t> dids = toks_->drafter.encode(tgt.text);
    return score_cross_tok_tail_attention(*ctx_, tgt, toks_->drafter, dids, chunk_tokens, out);
}

// ── KvFlashCrossTokPFlash2Scorer ────────────────────────────────────────

struct KvFlashCrossTokPFlash2Scorer::Toks {
    Tokenizer target;
    Tokenizer drafter;
    ChatMarkers markers;
    bool markers_ok = false;
};

KvFlashCrossTokPFlash2Scorer::~KvFlashCrossTokPFlash2Scorer() { delete toks_; }

bool KvFlashCrossTokPFlash2Scorer::ensure_tokenizers() {
    if (toks_) return true;
    if (toks_failed_) return false;
    auto * t = new Toks();
    if (!t->target.load_from_gguf(target_gguf_.c_str()) ||
        !t->drafter.load_from_gguf(drafter_gguf_.c_str())) {
        std::fprintf(stderr, "[kvflash] cross-tok pflash2 scorer: tokenizer load "
                             "failed (%s / %s)\n",
                     target_gguf_.c_str(), drafter_gguf_.c_str());
        delete t;
        toks_failed_ = true;
        return false;
    }
    t->markers_ok = resolve_chat_markers(t->target, t->markers);
    toks_ = t;
    return true;
}

bool KvFlashCrossTokPFlash2Scorer::score_chunks(const std::vector<int32_t> & ids,
                                                int chunk_tokens,
                                                std::vector<float> & out) {
    const int S = (int) ids.size();
    out.clear();
    segments_ = 0;
    stats_ = {};
    if (!ctx_ || !ctx_->loaded || S < kLookahead + 1 || chunk_tokens <= 0) return false;
    if (!ensure_tokenizers()) return false;

    const DecodedPrompt tgt = decode_prompt_with_offsets(toks_->target, ids);
    const std::vector<int32_t> dids = toks_->drafter.encode(tgt.text);
    const int D = (int) dids.size();
    const int64_t n_vocab = ctx_->state ? ctx_->state->weights.embedder.n_vocab : 0;
    std::string err;
    if (D >= kPflash2Lookahead + 1 && kvflash_pflash2_ids_fit(dids, n_vocab, err) &&
        toks_->markers_ok) {
        const PflashChatTurnSpan turn =
            pflash_chat_query_turn(toks_->target, toks_->markers, toks_->drafter, dids);
        const PFlashRequestMessages msgs = kvflash_chat_turn_request_messages(turn);
        const int query_end = kvflash_message_query_end(msgs);
        if (msgs.all_error.empty() && query_end > 0) {
            const std::vector<int32_t> kept = drafter_score_and_compress(
                *ctx_, dids, /*keep_ratio=*/1.0f, /*chunk_size=*/256,
                /*n_lookahead=*/kPflash2Lookahead, /*pool_kernel=*/1,
                query_end, {}, /*query_suffix_candidates=*/true, {}, {-1, -1}, &msgs);
            const auto & lifts = pflash_last_candidate_lifts();
            if (!kept.empty() && !lifts.empty()) {
                const DecodedPrompt drf = decode_prompt_with_offsets(toks_->drafter, dids);
                std::vector<PFlashTokenSpan> drf_spans, tgt_spans;
                std::vector<double> drf_dens, tgt_dens;
                drf_spans.reserve(lifts.size());
                drf_dens.reserve(lifts.size());
                for (const auto & l : lifts) {
                    drf_spans.push_back(l.span);
                    drf_dens.push_back(kvflash_pflash_rank_score(l.lift, l.rank_score));
                }
                kvflash_map_drafter_spans_to_target(
                    drf_spans, drf_dens, drf, tgt, tgt_spans, tgt_dens);
                out = kvflash_pflash_chunk_scores(tgt_spans, tgt_dens, S, chunk_tokens);
                if (!out.empty()) {
                    stats_ = pflash_last_scoring_stats();
                    segments_ = (int) tgt_spans.size();
                    return true;
                }
            }
        }
    }
    return score_cross_tok_tail_attention(*ctx_, tgt, toks_->drafter, dids, chunk_tokens, out);
}

} // namespace luce::common

#pragma once

// Exact drafter-session resume for the strict scorer (qwen35_drafter.cpp).
//
// A fresh scoring call over S tokens runs blocks 0..14 in 1024-token ubatches from token 0, cut once at S - 64, and
// projects keys / probe / request logits in 1024-token chunks from token 0. A resumed call reproduces those values
// bit for bit only when it uses the same partition for every token it recomputes and reads stored values that a
// fresh call would also have computed in that partition:
//   * it resumes at a multiple of kScoringResumeGrid (1024, a multiple of the 1024 ubatch), so its ubatches and key
//     chunks fall on the fresh call's grid, and at or before S - 64, so the cut stays where the fresh call has it;
//   * the session keeps one recurrent-state snapshot, at pflash_scoring_checkpoint(S) of the call that stored it;
//   * stored block-14 rows are exact only below pflash_scoring_exact_rows_end(S) of the call that computed them
//     (they sit in full grid ubatches there; later rows met the S - 64 cut).
// Nothing here approximates: a value that is not exactly available sends the call back to token 0.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace luce::pflash {

constexpr int kScoringResumeGrid = 1024;
constexpr int kScoringUbatch = 1024;
constexpr int kScoringCutBack = 64;

// The snapshot position a call over ``S`` tokens keeps: the last multiple of the grid at or before S - 64 (0 when
// there is none: nothing to resume from).
int pflash_scoring_checkpoint(int S);

// Rows this call computes at positions below this are exact for any later prompt that shares them.
int pflash_scoring_exact_rows_end(int S);

// Where a call over ``S`` tokens resumes from a session whose snapshot is ``checkpoint`` and that shares
// ``shared`` leading tokens with it: the checkpoint when it is on the grid, > 0, <= shared, <= S - 64 and
// <= ``cap``; else 0 (a fresh call).
int pflash_scoring_resume(int checkpoint, int shared, int S, int cap);

// Token capacity of a new or regrown scoring session for an ``S``-token prompt: S + S/2 + 4096 (headroom, so later
// turns of the conversation append without reallocating), but never past ``ctx_limit`` rounded up to 256 (the
// longest prompt the session can be asked to hold: the target's max context and the drafter's trained context;
// <= 0 = no limit) and never below S rounded up to 256 (what this call needs).
int pflash_session_capacity(int S, int ctx_limit);

// The session token limit from the drafter's trained context and the serving engine's max context: the smaller of
// the two that are > 0, or 0 when neither is.
int pflash_session_ctx_limit(int drafter_ctx, int engine_max_ctx);

// Node/tensor capacity for the chunked key + probe projection graph.
// Each chunk emits <= 41 nodes (K projection + segment/subunit/container + request probes);
// 64/chunk (48 without request probe) keeps >50% headroom for any n_new.
inline size_t pflash_key_graph_nodes(int n_new, int key_chunk, bool request_probe) {
    if (n_new <= 0 || key_chunk <= 0) return 4096;
    const size_t chunks = (size_t) ((n_new + key_chunk - 1) / key_chunk);
    const size_t per_chunk = request_probe ? 64 : 48;
    return std::max<size_t>(4096, (size_t) 64 + per_chunk * chunks);
}

// The token positions of the window [begin, end), ascending; empty when end <= begin.
std::vector<int> pflash_span_tokens(int begin, int end);

// Exact F32 block-14 rows of query token sets (the query step's candidate and END sets), kept per session for later
// turns whose activations are gone. Only sets whose last token is below the storing call's exact-rows end are put.
class PFlashExactRowSets {
public:
    explicit PFlashExactRowSets(size_t max_sets = 8) : max_sets_(max_sets) {}

    // Store ``rows`` ([hidden, tokens.size()]) for the ascending ``tokens``; replaces an equal set, evicts the
    // least recently stored past max_sets. False (nothing stored) when tokens are empty, not ascending, reach
    // ``exact_end``, or rows have the wrong size.
    bool put(const std::vector<int> & tokens, const float * rows, int hidden, int exact_end);
    // The rows of exactly this token set, when stored.
    bool lookup(const std::vector<int> & tokens, int hidden, std::vector<float> & rows) const;
    // Drop every set with a token at or after ``position`` (the prompt diverged there). Returns how many.
    int invalidate_from(int position);
    void clear() { sets_.clear(); }
    size_t size() const { return sets_.size(); }

private:
    struct Set {
        std::vector<int> tokens;
        std::vector<float> rows;
    };
    size_t max_sets_;
    std::vector<Set> sets_;   // oldest first
};

inline constexpr long long kPFlashScoringBytesPerToken = 56LL * 1024;

// Device memory concurrent serving leaves free beside the paged KV pool for the
// PFlash drafter (weights + linear workspace from 33K to 206K tokens).
inline long long pflash_concurrent_reserve_bytes(long long drafter_weight_bytes, int max_prompt_tokens) {
    return std::max(0LL, drafter_weight_bytes) +
           static_cast<long long>(std::max(0, max_prompt_tokens)) * kPFlashScoringBytesPerToken;
}

} // namespace luce::pflash

// Pure host checks of the QSA-indexer KVFlash recall scorer (LUCE_Q4_INDEXER_RECALL): vote aggregation, newer-chunk
// tie-break, top list, the two-pass tail's start and knob. No model, backend or GPU.
#include "qwen4exp/qwen4exp_recall.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
using namespace luce::common;
int main() {
    // 2 layers x 2 queries x budget 3, 4 blocks per chunk, 3 chunks (blocks 0..11).
    // Blend 0.5 * (max_q + mean_q) of per-query layer sums:
    //   q0: L0={0,0,1} + L1={1,1,1} -> chunk 0: 2, chunk 1: 4, chunk 2: 0
    //   q1: L0={1,1,2} + L1={0,2,2} -> chunk 0: 1, chunk 1: 2, chunk 2: 3
    //   max_q={2,4,3}, mean_q={1.5,3,1.5} -> blend={1.75, 3.5, 2.25}
    const std::vector<int32_t> ids = {
        0, 1, 5,    // L0 q0: chunk 0, 0, 1
        5, 6, 11,   // L0 q1: chunk 1, 1, 2
        4, 4, 4,    // L1 q0: chunk 1 x3 (duplicates count)
        2, 9, 10,   // L1 q1: chunk 0, 2, 2
    };
    auto v = q4_recall_chunk_votes(ids, 2, 2, 3, 4, 3);
    assert(v.size() == 3);
    assert(std::fabs(v[0] - 1.75f) < 1e-5f && std::fabs(v[1] - 3.5f) < 1e-5f && std::fabs(v[2] - 2.25f) < 1e-5f);

    // Out-of-range ids (negative, past the last chunk) are dropped.
    auto o = q4_recall_chunk_votes({-1, 12, 99, 3}, 1, 1, 4, 4, 3);
    assert(o[0] == 1.f && o[1] == 0.f && o[2] == 0.f);

    // Per-query visibility: query 0 sees blocks < 2, query 1 sees blocks < 12; invisible picks (top-k padding) drop.
    const std::vector<int> visible = {2, 12};
    auto m = q4_recall_chunk_votes(ids, 2, 2, 3, 4, 3, &visible);
    // q0: L0 keeps 0,1 (chunk 0: 2), L1 drops all 4 >= 2. q1 keeps all (0:1, 1:2, 2:3).
    // max_q={2,2,3}, mean_q={1.5,1,1.5} -> blend={1.75, 1.5, 2.25}.
    assert(std::fabs(m[0] - 1.75f) < 1e-5f && std::fabs(m[1] - 1.5f) < 1e-5f && std::fabs(m[2] - 2.25f) < 1e-5f);

    // Multi-needle resistance to distractor drowning: 192 boilerplate queries each hit chunk 0 once (1 hit/query),
    // while 8 distinct needle queries each hit their own needle chunk (10..17) 4 times across 2 layers.
    // Under 0.5*(max_q+mean_q), distractor scores 0.5*(1+0.96)=0.98 while each needle scores 0.5*(4+0.02)=2.01.
    {
        const int n_layers = 2, n_q = 200, budget = 2, bpc = 4, n_chunks = 20;
        std::vector<int32_t> mn((size_t)n_layers * n_q * budget, -1);
        for (int q = 0; q < 192; ++q) {
            mn[((size_t)0 * n_q + q) * budget + 0] = 0;          // L0 hits distractor chunk 0 once
        }
        for (int k = 0; k < 8; ++k) {
            const int q = 192 + k;
            const int base = (10 + k) * bpc;
            for (int l = 0; l < n_layers; ++l) {
                mn[((size_t)l * n_q + q) * budget + 0] = base;
                mn[((size_t)l * n_q + q) * budget + 1] = base + 1;
            }
        }
        auto mv = q4_recall_chunk_votes(mn, n_layers, n_q, budget, bpc, n_chunks);
        assert(std::fabs(mv[0] - 0.98f) < 1e-4f);
        for (int k = 0; k < 8; ++k) assert(std::fabs(mv[(size_t)(10 + k)] - 2.01f) < 1e-4f);
        auto top8 = q4_recall_top(q4_recall_chunk_scores(mv), 8);
        for (int c : top8) assert(c >= 10 && c < 18);

        // Mid-decode mode (blend_mean=false): preserves pure per-query max so a 1-query 4-hit spike across
        // 16+ accumulated decode queries still clears min_votes=4.
        auto mv_max = q4_recall_chunk_votes(mn, n_layers, n_q, budget, bpc, n_chunks, nullptr, /*blend_mean=*/false);
        assert(mv_max[0] == 1.f);
        for (int k = 0; k < 8; ++k) assert(mv_max[(size_t)(10 + k)] == 4.f);
    }

    // Exact newer-chunk tie-break in q4_recall_top even at high scores (192.f) across 4,000 chunks where float ULP > 1e-5.
    {
        std::vector<float> big(4000, 192.f);
        auto top3 = q4_recall_top(big, 3);
        assert(top3 == (std::vector<int>{3999, 3998, 3997}));
    }

    // Scores: integer votes, ties broken to the newer chunk, never overturning a vote difference.
    auto s = q4_recall_chunk_scores({3.f, 3.f, 0.f, 0.f, 4.f});
    assert(s[1] > s[0] && s[3] > s[2]);
    assert(s[4] > s[1] && s[0] > s[3]);
    for (size_t i = 0; i < s.size(); ++i) assert(std::floor(s[i]) == std::floor(std::vector<float>{3, 3, 0, 0, 4}[i]));

    // Top list.
    assert((q4_recall_top(s, 3) == std::vector<int>{4, 1, 0}));
    assert(q4_recall_top(s, 99).size() == 5);

    // Two-pass tail: starts `tail` tokens before the prompt's end, never before the restored prefix, and only past the pool.
    assert(q4_recall_tail_pos(0, 10000, 2048, 4096) == 10000 - 2048);
    assert(q4_recall_tail_pos(9500, 10000, 2048, 4096) == 9500);     // a restored prefix inside the tail: start there
    assert(q4_recall_tail_pos(0, 6000, 2048, 4096) == -1);           // tail starts at 3952 <= pool: single pass
    assert(q4_recall_tail_pos(0, 6144, 2048, 4096) == -1);           // tail starts exactly at the pool: nothing paged before it
    assert(q4_recall_tail_pos(0, 6145, 2048, 4096) == 4097);
    assert(q4_recall_tail_pos(0, 10000, 0, 4096) == -1);             // tail off
    assert(q4_recall_tail_pos(0, 100, 2048, 4096) == -1);            // tail longer than the prompt
    // The path a mode-2 request takes, as the one [q4-tail] line names it.
    using P = Q4TailPath;
    assert(q4_recall_tail_path(0, 10000, 0, 4096, 1) == P::Off);
    assert(q4_recall_tail_path(0, 3000, 2048, 4096, 1) == P::FitsPool);       // nothing is paged out
    assert(q4_recall_tail_path(0, 4096, 2048, 4096, 1) == P::FitsPool);
    assert(q4_recall_tail_path(0, 6000, 2048, 4096, 1) == P::TailInPool);     // pool < P <= pool + tail: recall after prefill
    assert(q4_recall_tail_path(0, 10000, 2048, 4096, 1) == P::TwoPass);
    assert(q4_recall_tail_path(9990, 10000, 2048, 4096, 1) == P::TwoPass);    // a restored prefix shortens the tail
    assert(q4_recall_tail_path(9999, 10000, 2048, 4096, 1) == P::TwoPass);     // a one-token tail still recalls from the earlier rows
    assert(q4_recall_tail_path(0, 10000, 2048, 4096, 0) == P::NoDecode);     // nothing to generate: no two-pass tail
    assert(q4_recall_tail_path(0, 10000, 2048, 4096, -1) == P::NoDecode);
    assert(q4_recall_tail_path(0, 10000, 0, 4096, 0) == P::Off);
    assert(q4_recall_tail_path(10000, 10000, 2048, 4096, 1) == P::NoForward);   // exact repeat: no forward at all
    // A one-row forward restarts the captured query run, unless it is the prompt's last (the rows before it stay).
    assert(q4_recall_run_breaks(1, 150, 200));
    assert(!q4_recall_run_breaks(1, 200, 200));
    assert(!q4_recall_run_breaks(2, 150, 200) && !q4_recall_run_breaks(64, 150, 200));
    // Recall pages out-of-pool chunks only: a prompt the pool holds needs no queries. No pool (mode 1): always.
    assert(q4_recall_pages(40000, 32768) && q4_recall_pages(100, 0));
    assert(!q4_recall_pages(32768, 32768) && !q4_recall_pages(1000, 32768));
    // Forward starts: restore points, the snapshot, the query span and the tail start, past pos. The replay passes -1
    // for the query and tail cuts (its queries are taken), so the tail runs in as few forwards as the snapshot allows.
    assert((q4_prefill_cuts({500, 900}, 400, 994, 936, 600) == std::vector<int>{500, 600, 900, 936, 994}));
    assert((q4_prefill_cuts({500, 900}, 600, 994, -1, -1) == std::vector<int>{500, 900, 994}));
    assert((q4_prefill_cuts({}, 950, -1, 936, 600) == std::vector<int>{}));   // cuts at or before pos add nothing
    // Recall storage per full-attention layer: 640 B/pos F32 raw (384 B/pos F16 raw under KVFlash), plus one pooled block.
    assert(q4_recall_layer_bytes(131072, 128, 4) == 640LL * 131072 + 512);
    assert(q4_recall_layer_bytes(131072, 128, 4, true) == 384LL * 131072 + 512);
    assert(q4_recall_layer_bytes(131072, 128, 0) == 0 && q4_recall_layer_bytes(131072, 0, 4) == 0);   // no indexer
    // The [q4-tail] line names what ran: a planned two-pass run reports how far it got, every other path is itself.
    using S = Q4TailStage;
    assert(std::string(q4_tail_outcome(P::FitsPool, S::Planned)) == q4_tail_outcome(P::FitsPool, S::Rewound));
    const std::string two[] = {q4_tail_outcome(P::TwoPass, S::Planned), q4_tail_outcome(P::TwoPass, S::SnapFailed),
                               q4_tail_outcome(P::TwoPass, S::RewindFailed), q4_tail_outcome(P::TwoPass, S::Rewound),
                               q4_tail_outcome(P::TwoPass, S::NothingRecalled)};
    for (int i = 0; i < 5; ++i) for (int j = i + 1; j < 5; ++j) assert(two[i] != two[j]);
    assert(two[1].find("single pass") == 0);                              // a failed tail snapshot runs a single pass
    assert(two[2].find("prefilled twice") == std::string::npos);          // a failed rewind never replayed the tail
    assert(two[3].find("rewound") != std::string::npos);
    assert(two[4].find("replay") != std::string::npos && two[4].find("prefilled twice") == std::string::npos);   // pass 1 recalled nothing: no rewind
    // The mode after context fitting settled the layout: attention on the expert device refuses recall, no pool left
    // downgrades recall to score only, and each change carries the one startup line's reason.
    auto st = q4_recall_settle(2, 0, true);
    assert(st.mode == 2 && st.why == nullptr);
    st = q4_recall_settle(2, 0, false);
    assert(st.mode == 1 && st.why != nullptr);
    st = q4_recall_settle(2, 3, false);
    assert(st.mode == 0 && st.why != nullptr);
    st = q4_recall_settle(1, 3, false);
    assert(st.mode == 0 && st.why != nullptr);
    st = q4_recall_settle(1, 0, false);                         // score only needs no pool
    assert(st.mode == 1 && st.why == nullptr);
    st = q4_recall_settle(0, 3, false);                         // off stays off, silently
    assert(st.mode == 0 && st.why == nullptr);
    // Recall pins an adaptive MTP verify width (0) to 3; an explicit width and the other modes keep theirs.
    assert(q4_recall_verify_width(2, 0) == 3);
    assert(q4_recall_verify_width(2, 5) == 5 && q4_recall_verify_width(2, 1) == 1);
    assert(q4_recall_verify_width(1, 0) == 0 && q4_recall_verify_width(0, 0) == 0);
    // Pool QSA inputs: chunk 8 tokens (2 blocks), 4 chunks, 7 visible-block columns, 2 rows. Chunks 0 and 2 resident
    // (arena blocks 3 and 0), 1 and 3 not; chunk 3's second block lies past the columns.
    struct { int block_of(int c) const { return c == 0 ? 3 : c == 2 ? 0 : -1; } } pg;
    std::vector<int32_t> crow;
    std::vector<float> vis(14, 0.f);
    vis[6] = -INFINITY;
    q4_pool_qsa_inputs(pg, 8, 4, 7, 2, crow, vis);
    assert((crow == std::vector<int32_t>{24, -1, 0, -1}));
    for (int t = 0; t < 2; ++t) {
        for (int i = 0; i < 7; ++i) assert(std::isinf(vis[t * 7 + i]) == (i == 2 || i == 3 || i == 6));
    }
    // Env integers: the whole string, in range; unset or empty is the default without complaint, anything else the
    // default and a refusal for the caller to name.
    auto e = q4_parse_env_int(nullptr, 0, 2, 0);
    assert(e.value == 0 && !e.refused);
    e = q4_parse_env_int("", 2, 256, 64);
    assert(e.value == 64 && !e.refused);
    e = q4_parse_env_int("128", 2, 256, 64);
    assert(e.value == 128 && !e.refused);
    e = q4_parse_env_int("2", 2, 256, 64);                      // both bounds are in range
    assert(e.value == 2 && !e.refused);
    e = q4_parse_env_int("256", 2, 256, 64);
    assert(e.value == 256 && !e.refused);
    for (const char * bad : {"2048junk", " 5", "5 ", "x", "-", "+", "1.5", "0x10", "1", "257", "-5", "99999999999999999999",
                             "2147483648", "-99999999999999999999"}) {
        e = q4_parse_env_int(bad, 2, 256, 64);
        assert(e.value == 64 && e.refused);
    }
    e = q4_parse_env_int("-5", -10, 10, 0);                     // a sign is fine when the range allows it
    assert(e.value == -5 && !e.refused);
    // LUCE_Q4_RECALL_TAIL: 0 = off, up to the largest context (2^24 - 1) the cache accepts.
    assert(q4_parse_env_int("0", 0, kQ4RecallTailMax, kQ4RecallTailDefault).value == 0);
    assert(q4_parse_env_int("16777216", 0, kQ4RecallTailMax, kQ4RecallTailDefault).refused);

    // Empty inputs.
    assert(q4_recall_chunk_votes({}, 0, 0, 0, 4, 0).empty());
    assert(q4_recall_chunk_votes({}, 1, 1, 1, 0, 3) == std::vector<float>(3, 0.f));  // bad blocks_per_chunk: no votes

    // Bounded mid-decode QSA page-in selection: decay, min_votes floor, evictable-cutoff, max_page_ins, and generated
    // chunk protection.
    {
        // Chunks 0..7 are prompt (0 = sink), chunks 8..9 are generated.
        // Resident: 0 (sink), 1 (score 10), 2 (score 5), 3 (score 3), 8, 9.
        // Non-resident: 4 (fresh 12), 5 (fresh 6), 6 (fresh 6), 7 (fresh 3 < min_votes=4).
        std::vector<float> live = {20.f, 10.f, 5.f, 3.f, 0.f, 0.f, 0.f, 0.f};
        std::vector<float> fresh = {0.f, 0.f, 0.f, 0.f, 12.f, 6.f, 6.f, 3.f, 1.f, 2.f};
        auto res = [](int c) { return c <= 3 || c >= 8; };
        auto ev = [](int c) { return c >= 1 && c <= 3; };
        // After 0.9 decay: resident evictables have scores {2.7, 4.5, 9.0}.
        // Candidates >= min_votes (4.0): 4 (12), 6 (6, newer tie-break), 5 (6).
        // Pairwise: 12 > 2.7 (pick 4), 6 > 4.5 (pick 6), 6 < 9.0 (stop — 5 does not beat 9.0).
        auto picks = q4_mid_decode_picks(live, fresh, /*prompt_chunks=*/8, /*sink_chunks=*/1,
                                         /*max_page_ins=*/8, /*decay=*/0.9f, /*min_votes=*/4.f, res, ev);
        assert((picks == std::vector<int>{4, 6}));
        assert(std::fabs(live[1] - 9.0f) < 1e-4f);
        assert(std::fabs(live[4] - 12.0f) < 1e-4f);
        assert(live[8] >= 1e6f && live[9] >= 1e6f);   // generated chunks stay protected

        // max_page_ins cap limits the batch even when more candidates beat evictable victims.
        std::vector<float> live2 = {20.f, 1.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f};
        auto capped = q4_mid_decode_picks(live2, fresh, 8, 1, /*max_page_ins=*/2, 0.9f, 4.f, res, ev);
        assert((capped == std::vector<int>{4, 6}));

        // No evictable victims (all resident prompt chunks pinned) -> returns empty.
        std::vector<float> live3 = {20.f, 1.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f};
        auto none = q4_mid_decode_picks(live3, fresh, 8, 1, 8, 0.9f, 4.f, res, [](int) { return false; });
        assert(none.empty());
    }
    std::printf("test_qwen4exp_recall OK\n");
    return 0;
}

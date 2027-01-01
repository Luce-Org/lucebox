// Unit test for the mode-5 segment-to-chunk mapping (no GPU).

#include "CppUnitTestFramework.hpp"

#include "kvflash_pflash_map.h"
#include "pflash/pflash_chat_turn.h"

#include <map>
#include <set>
#include <vector>

using namespace luce::common;

namespace {
struct KvflashPflashMapFixture {};
}

TEST_CASE(KvflashPflashMapFixture, a_chunk_takes_the_max_density_of_the_segments_overlapping_it) {
    // chunks of 64: [0,64) [64,128) [128,192) [192,256)
    const auto s = kvflash_pflash_chunk_scores({{10, 70}, {70, 100}, {200, 210}}, {2.0, 5.0, 3.0}, 256, 64);
    CHECK((s == std::vector<float>{2.0f, 5.0f, 0.0f, 3.0f}));
}

TEST_CASE(KvflashPflashMapFixture, a_segment_spanning_chunks_scores_each_of_them_and_gaps_stay_zero) {
    // [100, 300) touches chunks 1..4 (299 / 64 = 4); chunks 0 and 5 are gaps
    const auto s = kvflash_pflash_chunk_scores({{100, 300}}, {4.0}, 384, 64);
    CHECK((s == std::vector<float>{0.0f, 4.0f, 4.0f, 4.0f, 4.0f, 0.0f}));
}

TEST_CASE(KvflashPflashMapFixture, the_end_is_exclusive_and_the_partial_last_chunk_counts) {
    const auto s = kvflash_pflash_chunk_scores({{0, 64}, {128, 129}}, {1.0, 2.0}, 130, 64);
    CHECK((s == std::vector<float>{1.0f, 0.0f, 2.0f}));
}

TEST_CASE(KvflashPflashMapFixture, spans_past_the_prompt_are_clipped_and_empty_or_mismatched_input_scores_zero) {
    CHECK((kvflash_pflash_chunk_scores({{100, 900}}, {1.0}, 192, 64) == std::vector<float>{0.0f, 1.0f, 1.0f}));
    CHECK((kvflash_pflash_chunk_scores({{70, 70}, {-5, 3}}, {9.0, 1.0}, 128, 64) == std::vector<float>{1.0f, 0.0f}));
    CHECK((kvflash_pflash_chunk_scores({{0, 64}}, {}, 128, 64) == std::vector<float>{0.0f, 0.0f}));
    CHECK(kvflash_pflash_chunk_scores({{0, 64}}, {1.0}, 0, 64).empty());
    CHECK(kvflash_pflash_chunk_scores({{0, 64}}, {1.0}, 64, 0).empty());
}

// ---- the drafter gets the target's ids unchanged ----------------
TEST_CASE(KvflashPflashMapFixture, drafter_ids_are_the_prompt_ids_unchanged) {
    std::string err;
    const std::vector<int32_t> ids = {5, 99999, 100000, 248068, 248076};   // <think> = 248068
    CHECK(kvflash_pflash2_ids_fit(ids, 248077, err));
    CHECK(err.empty());
}
TEST_CASE(KvflashPflashMapFixture, an_id_outside_the_drafter_vocab_is_refused_by_name) {
    std::string err;
    CHECK(!kvflash_pflash2_ids_fit({1, 248077}, 248077, err));
    CHECK(err.find("248077") != std::string::npos);
}

// ---- the message map of a rendered prompt ----------------------
namespace {
constexpr int32_t kS = 1, kU = 2, kA = 3, kSys = 4, kNL = 5, kEnd = 6, kTR = 7;
const KvFlashChatIds kChat{kS, kU, kNL, kEnd, kTR, kA, kSys};
}
TEST_CASE(KvflashPflashMapFixture, the_message_map_has_role_and_content_span_per_message) {
    const std::vector<int32_t> ids = {kS, kSys, kNL, 10, 11, kEnd, kNL,           // 0-6   system [3,5)
                                      kS, kU, kNL, 20, 21, kEnd, kNL,             // 7-13  user [10,12)
                                      kS, kA, kNL, 30, kEnd, kNL,                 // 14-19 assistant [17,18)
                                      kS, kU, kNL, kTR, kNL, 40, 41, kEnd, kNL,   // 20-28 tool result [25,27)
                                      kS, kA, kNL};                               // 29-31 generation prompt: no message
    const auto m = kvflash_message_map(ids, kChat);
    CHECK(m.all_error.empty());
    CHECK((m.all_roles == std::vector<std::string>{"system", "user", "assistant", "tool"}));
    REQUIRE(m.all_spans.size() == 4);
    CHECK((m.all_spans[0].begin == 3 && m.all_spans[0].end == 5));
    CHECK((m.all_spans[1].begin == 10 && m.all_spans[1].end == 12));
    CHECK((m.all_spans[2].begin == 17 && m.all_spans[2].end == 18));
    CHECK((m.all_spans[3].begin == 25 && m.all_spans[3].end == 27));
    REQUIRE(m.human.size() == 1);                       // the tool result is not human
    CHECK((m.human[0].begin == 10 && m.human_index == std::vector<int>{1}));
    CHECK(kvflash_message_query_end(m) == 27);
}
TEST_CASE(KvflashPflashMapFixture, the_message_map_gives_the_last_two_human_turns_latest_first_and_empty_content_is_0_0) {
    const std::vector<int32_t> ids = {kS, kU, kNL, 1, kEnd, kNL, kS, kU, kNL, kEnd, kNL, kS, kU, kNL, 2, 3, kEnd, kNL, kS, kA, kNL};
    const auto m = kvflash_message_map(ids, kChat);
    REQUIRE(m.all_spans.size() == 3);
    CHECK((m.all_spans[1].begin == 0 && m.all_spans[1].end == 0));
    CHECK((m.all_spans[2].begin == 14 && m.all_spans[2].end == 16));
    REQUIRE(m.human.size() == 2);
    CHECK((m.human[0].begin == 14 && m.human[1].end == 0));   // an empty user message still counts, as in the daemon
    CHECK((m.human_index == std::vector<int>{2, 1}));
}
TEST_CASE(KvflashPflashMapFixture, an_unknown_role_token_is_a_named_error_and_no_spans) {
    const auto m = kvflash_message_map({kS, 99, kNL, 1, kEnd, kNL}, kChat);
    CHECK(!m.all_error.empty());
    CHECK(m.all_spans.empty());
    CHECK(!kvflash_message_map({}, kChat).all_error.empty());   // nothing to map
}

// ---- reranker score preference over Stage-1 lift --------
TEST_CASE(KvflashPflashMapFixture, rank_score_overrides_stage1_lift_when_positive) {
    CHECK(kvflash_pflash_rank_score(1.5, 4.25) == 4.25);
    CHECK(kvflash_pflash_rank_score(1.5, 0.0) == 1.5);
    CHECK(kvflash_pflash_rank_score(1.5, -1.0) == 1.5);
}

// ---- the mode-5 startup gate ----------------------------
namespace {
std::map<std::string, std::string> release_env() {
    return {{"PFLASH_SCORING_HEAD_GGUF", "/models/pflash/seg-scoring-head.gguf"},
            {"PFLASH_SEGMENT_PROBE_GGUF", "/models/pflash/segment-probe.gguf"},
            {"PFLASH_REQUEST_PROBE_GGUF", "/models/pflash/request-probe.gguf"},
            {"PFLASH_SEG_RERANKER_GGUF", "/models/pflash/seg-reranker.gguf"},
            {"PFLASH_DRAFTER_SESSIONS", "2"}};
}
std::string gate(const std::map<std::string, std::string> & e, int slots,
                 const std::set<std::string> & files = {}) {
    return kvflash_pflash2_config_error(
        [&](const char * k) { auto i = e.find(k); return i == e.end() ? std::string() : i->second; },
        slots,
        [&](const std::string & path) { return files.count(path) > 0; });
}
}
TEST_CASE(KvflashPflashMapFixture, the_release_profile_passes_the_mode_5_gate) {
    CHECK(gate(release_env(), 1).empty());
    CHECK(gate(release_env(), 2).empty());
}
TEST_CASE(KvflashPflashMapFixture, sibling_auto_discovery_beside_scoring_head_passes_the_mode_5_gate) {
    const std::map<std::string, std::string> head_only = {
        {"PFLASH_SCORING_HEAD_GGUF", "/models/pflash/seg-scoring-head.gguf"},
        {"PFLASH_DRAFTER_SESSIONS", "2"},
    };
    const std::set<std::string> all_siblings = {
        "/models/pflash/segment-probe.gguf",
        "/models/pflash/request-probe.gguf",
        "/models/pflash/seg-reranker.gguf",
    };
    CHECK(gate(head_only, 2, all_siblings).empty());

    // Dropping seg-reranker.gguf from disk refuses naming PFLASH_SEG_RERANKER_GGUF.
    auto no_reranker = all_siblings;
    no_reranker.erase("/models/pflash/seg-reranker.gguf");
    const std::string err = gate(head_only, 1, no_reranker);
    CHECK(err.find("PFLASH_SEG_RERANKER_GGUF") != std::string::npos);

    // Explicitly disabling a sibling refuses even when the file exists beside the head.
    auto disabled = head_only;
    disabled["PFLASH_SEG_RERANKER_GGUF"] = "off";
    CHECK(gate(disabled, 1, all_siblings).find("PFLASH_SEG_RERANKER_GGUF") != std::string::npos);
}
TEST_CASE(KvflashPflashMapFixture, a_missing_pflash_component_is_refused_naming_it) {
    for (const char * k : {"PFLASH_SCORING_HEAD_GGUF", "PFLASH_SEGMENT_PROBE_GGUF",
                           "PFLASH_REQUEST_PROBE_GGUF", "PFLASH_SEG_RERANKER_GGUF"}) {
        auto e = release_env(); e.erase(k);
        CHECK(gate(e, 1).find(k) != std::string::npos);
    }
}
TEST_CASE(KvflashPflashMapFixture, fewer_drafter_sessions_than_slots_is_refused) {
    auto e = release_env();
    CHECK(gate(e, 3).find("PFLASH_DRAFTER_SESSIONS") != std::string::npos);
    e.erase("PFLASH_DRAFTER_SESSIONS");                     // default 2
    CHECK(gate(e, 2).empty());
    CHECK(!gate(e, 3).empty());
}
TEST_CASE(KvflashPflashMapFixture, a_malformed_or_overflowing_drafter_session_count_is_refused) {
    for (const char * v : {"2junk", "abc", "2 ", " 2", "2.5", "0x2", "99999999999999999999", "-"}) {
        auto e = release_env(); e["PFLASH_DRAFTER_SESSIONS"] = v;
        const std::string err = gate(e, 1);
        CHECK(err.find("PFLASH_DRAFTER_SESSIONS") != std::string::npos);
        CHECK(err.find(v) != std::string::npos);
    }
    auto e = release_env(); e["PFLASH_DRAFTER_SESSIONS"] = "3";
    CHECK(gate(e, 3).empty());
}
TEST_CASE(KvflashPflashMapFixture, an_empty_final_message_has_no_query_end) {
    const std::vector<int32_t> ids = {kS, kSys, kNL, 10, 11, kEnd, kNL,   // system [3,5)
                                      kS, kU, kNL, kEnd, kNL,             // user, empty content
                                      kS, kA, kNL};
    const auto m = kvflash_message_map(ids, kChat);
    REQUIRE(m.all_spans.size() == 2);
    CHECK(kvflash_message_query_end(m) == 0);   // not the system message's end (5)
}

// A tool output may hold the literal chat markers (the server tokenizes them as the special tokens).
TEST_CASE(KvflashPflashMapFixture, literal_chat_markers_inside_a_message_do_not_split_it) {
    //                      0  1   2   3   4  5   6   7   8    9   10   11   12 13  14  15   16   17   18 19  20
    const std::vector<int32_t> ids = {kS, kU, kNL, 20, kS, kU, kNL, 21, kEnd, 22, kEnd, kNL, kS, kA, kNL, 30, kEnd, kNL, kS, kA, kNL};
    const auto m = kvflash_message_map(ids, kChat);
    CHECK(m.all_error.empty());
    REQUIRE(m.all_spans.size() == 2);
    CHECK((m.all_spans[0].begin == 3 && m.all_spans[0].end == 10));   // not cut at the literal <|im_end|> at 8
    CHECK((m.all_spans[1].begin == 15 && m.all_spans[1].end == 16));
    // a literal <|im_end|> followed by a newline and text still belongs to the message
    const std::vector<int32_t> ids2 = {kS, kU, kNL, 20, kEnd, kNL, 21, kEnd, kNL, kS, kA, kNL};
    const auto m2 = kvflash_message_map(ids2, kChat);
    REQUIRE(m2.all_spans.size() == 1);
    CHECK((m2.all_spans[0].begin == 3 && m2.all_spans[0].end == 7));
}

TEST_CASE(KvflashPflashMapFixture, chat_turn_request_messages_and_cross_tok_span_mapping) {
    // Muse-style decoded text with empty special token and straddling "|><|" merge on drafter side.
    PflashChatTurnSpan turn;
    turn.turns = {
        {0, 1, 3, 4, "system", false},
        {4, 5, 7, 8, "user", false},
        {8, 9, 9, 10, "assistant", false}, // empty content -> {0,0}
        {10, 11, 13, 14, "user", false},
    };
    const auto msgs = kvflash_chat_turn_request_messages(turn);
    CHECK(msgs.all_error.empty());
    CHECK((msgs.all_roles == std::vector<std::string>{"system", "user", "assistant", "user"}));
    REQUIRE(msgs.all_spans.size() == 4);
    CHECK((msgs.all_spans[2].begin == 0 && msgs.all_spans[2].end == 0));
    REQUIRE(msgs.human.size() == 2);
    CHECK((msgs.human_index == std::vector<int>{3, 1}));
    CHECK(kvflash_message_query_end(msgs) == 13);
    CHECK(!kvflash_chat_turn_request_messages(PflashChatTurnSpan{}).all_error.empty());

    // Target tokens: ["<|eot|>"(0B), "<|start|>"(9B), "user"(4B), "hello"(5B), " world"(6B)]
    // Total text: "<|start|>userhello world" (24B)
    DecodedPrompt tgt;
    tgt.text = "<|start|>userhello world";
    tgt.token_begin = {0, 0, 9, 13, 18};
    // Drafter merges boundary into "|><|" across [6,10): ["<|sta"(0..5), "rt|><|"(5..11), "userhe"(11..17), "llo world"(17..26)]
    DecodedPrompt drf;
    drf.text = tgt.text;
    drf.token_begin = {0, 5, 11, 17};

    std::vector<PFlashTokenSpan> tgt_spans;
    std::vector<double> tgt_dens;
    kvflash_map_drafter_spans_to_target(
        {{1, 2}, {2, 4}, {3, 3}}, {3.0, 7.5, 99.0}, drf, tgt, tgt_spans, tgt_dens);
    REQUIRE(tgt_spans.size() == 2);
    CHECK((tgt_spans[0].begin == 1 && tgt_spans[0].end == 3)); // [5,11) overlaps token 1 [0,9) and token 2 [9,13)
    CHECK(tgt_dens[0] == 3.0);
    CHECK((tgt_spans[1].begin == 2 && tgt_spans[1].end == 5)); // [11,24) covers tokens 2,3,4
    CHECK(tgt_dens[1] == 7.5);
    const auto cs = kvflash_pflash_chunk_scores(tgt_spans, tgt_dens, 8, 4);
    CHECK((cs == std::vector<float>{7.5f, 7.5f}));
}

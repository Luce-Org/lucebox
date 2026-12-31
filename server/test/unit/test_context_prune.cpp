// Unit tests for overflow-only context pruning (server/context_prune.h):
// prefix-invariant Stage-1 thinking stripping across mega-turn trajectories,
// TurnMemory miss after stripping, replayed <think>...</think> stripping,
// Stage 2A coarse monotonic epochs + Stage 2A-fine/2B/2C UTF-8-safe tool
// truncation, and preservation of system/user messages.

#include "CppUnitTestFramework.hpp"
#include "server/chat_codec.h"
#include "server/context_prune.h"

#include <string>
#include <vector>

using namespace luce::common;

namespace {

struct ContextPruneFixture {};

int fake_tokens(const std::vector<ChatMessage> & msgs) {
    size_t chars = 0;
    for (const auto & m : msgs) {
        chars += m.content.size() + m.reasoning_content.size() + 8;
    }
    return (int)chars;
}

ChatMessage make_msg(std::string role, std::string content) {
    ChatMessage m;
    m.role = std::move(role);
    m.content = std::move(content);
    return m;
}

std::vector<ChatMessage> make_agent_history(int turns, size_t think_len, size_t tool_len,
                                            bool replayed_think = false) {
    std::vector<ChatMessage> msgs;
    msgs.push_back(make_msg("system", "You are a coding agent."));
    msgs.push_back(make_msg("user", "Solve the task."));
    for (int t = 0; t < turns; ++t) {
        ChatMessage a;
        a.role = "assistant";
        if (replayed_think) {
            a.tool_calls_replayed = true;
            if (t % 2 == 0) {
                a.content = "<think>\n" + std::string(think_len, 'x') + "\n</think>\n<tool_call>cmd</tool_call>";
            } else {
                // started_in_thinking raw replay (no opening <think> tag)
                a.content = std::string(think_len, 'y') + "</think>\n<tool_call>cmd</tool_call>";
            }
        } else {
            a.reasoning_content = std::string(think_len, 'r');
            a.reasoning_sent = true;
            a.content = "running step " + std::to_string(t);
        }
        msgs.push_back(std::move(a));

        ChatMessage tr;
        tr.role = "tool";
        tr.content = std::string(tool_len, 't');
        msgs.push_back(std::move(tr));
    }
    return msgs;
}

}  // namespace

TEST_CASE(ContextPruneFixture, under_budget_is_untouched) {
    auto msgs = make_agent_history(10, 100, 100);
    int calls = 0;
    const int raw = fake_tokens(msgs);
    auto st = prune_messages_to_fit(msgs, raw, raw + 100, [&](const auto & m) {
        ++calls;
        return fake_tokens(m);
    });
    CHECK_FALSE(st.pruned);
    CHECK_EQUAL(0, calls);
    CHECK_EQUAL(0, st.thinking_stripped);
    CHECK_EQUAL(0, st.tools_truncated);
}

TEST_CASE(ContextPruneFixture, stage1_prefix_invariance_across_many_turns_zero_jumps) {
    // Once raw_tokens > max_prompt, Stage 1 strips thinking from all historical
    // assistant turns [0, n). Across turns 50..130 (spanning multiple old 32-msg
    // boundaries), every prior message [0, prev_n) stays bit-for-bit identical.
    auto prev = make_agent_history(50, 2000, 100);
    auto st0 = prune_messages_to_fit(prev, fake_tokens(prev), 30000, fake_tokens);
    CHECK_TRUE(st0.pruned);
    CHECK_EQUAL((int)prev.size(), st0.cut);
    CHECK_EQUAL(50, st0.thinking_stripped);
    CHECK_EQUAL(0, st0.tools_truncated);
    CHECK_TRUE(prev[2].reasoning_content.empty());
    CHECK_TRUE(prev[2].reasoning_sent);  // stays true so TurnMemory misses
    CHECK_TRUE(prev[prev.size() - 2].reasoning_content.empty());
    CHECK_EQUAL(std::string("You are a coding agent."), prev[0].content);
    CHECK_EQUAL(std::string("Solve the task."), prev[1].content);

    for (int turns : {51, 64, 65, 96, 128, 130}) {
        auto cur = make_agent_history(turns, 2000, 100);
        auto st = prune_messages_to_fit(cur, fake_tokens(cur), 60000, fake_tokens);
        CHECK_TRUE(st.pruned);
        CHECK_EQUAL((int)cur.size(), st.cut);
        CHECK_EQUAL(0, st.tools_truncated);
        for (size_t i = 0; i < prev.size(); ++i) {
            CHECK_EQUAL(prev[i].content, cur[i].content);
            CHECK_EQUAL(prev[i].reasoning_content, cur[i].reasoning_content);
            CHECK_EQUAL(prev[i].reasoning_sent, cur[i].reasoning_sent);
        }
        prev = std::move(cur);
    }
}

TEST_CASE(ContextPruneFixture, stage2a_coarse_epochs_hold_64_turns_and_stay_monotonic) {
    // Monotonicity of coarse_tool_cut across n = 0..600.
    int last_cut = 0;
    for (int n = 0; n <= 600; n += 2) {
        const int c = context_prune_detail::coarse_tool_cut(n, 8);
        CHECK_TRUE(c >= last_cut);
        last_cut = c;
    }
    CHECK_EQUAL(32, context_prune_detail::coarse_tool_cut(40, 8));
    CHECK_EQUAL(64, context_prune_detail::coarse_tool_cut(82, 8));
    CHECK_EQUAL(128, context_prune_detail::coarse_tool_cut(136, 8));
    CHECK_EQUAL(384, context_prune_detail::coarse_tool_cut(396, 8));
    CHECK_EQUAL(384, context_prune_detail::coarse_tool_cut(518, 8));
    CHECK_EQUAL(512, context_prune_detail::coarse_tool_cut(520, 8));

    // Simulate a 200..258-turn Stage-2A session (n = 402..518): cut locks at 384
    // for all 58 turns with exact prefix invariance on [0, prev_n).
    auto m1 = make_agent_history(200, 0, 5000);
    auto st1 = prune_messages_to_fit(m1, fake_tokens(m1), 900000, fake_tokens);
    CHECK_TRUE(st1.pruned);
    CHECK_EQUAL(384, st1.cut);
    CHECK_TRUE(st1.tools_truncated > 0);
    // Recent messages at/after 384 stay verbatim.
    CHECK_EQUAL((size_t)5000, m1[385].content.size());

    auto m2 = make_agent_history(258, 0, 5000);
    auto st2 = prune_messages_to_fit(m2, fake_tokens(m2), 1100000, fake_tokens);
    CHECK_TRUE(st2.pruned);
    CHECK_EQUAL(384, st2.cut);
    for (size_t i = 0; i < m1.size(); ++i) {
        CHECK_EQUAL(m1[i].content, m2[i].content);
    }
}

TEST_CASE(ContextPruneFixture, stage2a_fine_fallback_avoids_harsh_stage2b_and_is_monotonic) {
    // 100 turns (202 msgs): coarse_tool_cut(202, 8) = 128, leaving 37 unpruned tools
    // (37 * 8000 = 296000) which exceed budget=250000, so Stage 2A-fine extends the
    // 4096-byte cap to snapped_cut(202, 8, 32) = 192 while keeping the latest 5 tools verbatim.
    auto m1 = make_agent_history(100, 0, 8000);
    auto st1 = prune_messages_to_fit(m1, fake_tokens(m1), 390000, fake_tokens);
    CHECK_TRUE(st1.pruned);
    CHECK_EQUAL(192, st1.cut);
    CHECK_EQUAL((size_t)8000, m1.back().content.size());
    CHECK_TRUE(m1[191].content.find("bytes omitted for context limit") != std::string::npos);

    // At 101 turns (204 msgs), fine_tool_cut stays 192 -> exact prefix invariance.
    auto m2 = make_agent_history(101, 0, 8000);
    auto st2 = prune_messages_to_fit(m2, fake_tokens(m2), 390000, fake_tokens);
    CHECK_TRUE(st2.pruned);
    CHECK_EQUAL(192, st2.cut);
    for (size_t i = 0; i < m1.size(); ++i) {
        CHECK_EQUAL(m1[i].content, m2[i].content);
    }
}

TEST_CASE(ContextPruneFixture, stripped_turn_misses_turn_memory) {
    TurnMemory mem(1024 * 1024);
    ChatMessage orig;
    orig.role = "assistant";
    orig.content = "running step 0";
    orig.reasoning_content = std::string(4000, 'r');
    orig.reasoning_sent = true;

    TurnMemory::Turn saved;
    saved.context = "ctx";
    saved.text = "assistant\n<think>\n" + orig.reasoning_content + "\n</think>\n\nrunning step 0";
    saved.reasoning = orig.reasoning_content;
    mem.remember(orig, saved);

    // Unstripped message hits TurnMemory.
    TurnMemory::Turn hit;
    CHECK_TRUE(mem.lookup(orig, "ctx", hit));

    // Stripped message keeps reasoning_sent=true with empty reasoning_content, so TurnMemory misses
    // and cannot re-inject the original <think> reasoning.
    CHECK_TRUE(context_prune_detail::strip_assistant_thinking(orig));
    CHECK_TRUE(orig.reasoning_content.empty());
    CHECK_TRUE(orig.reasoning_sent);
    TurnMemory::Turn miss;
    CHECK_FALSE(mem.lookup(orig, "ctx", miss));

    // Client echo that omitted reasoning_content (reasoning_sent=false) also hits TurnMemory
    // before stripping, and must miss after strip_assistant_thinking marks reasoning_sent=true.
    ChatMessage echo;
    echo.role = "assistant";
    echo.content = "running step 0";
    echo.reasoning_sent = false;
    CHECK_TRUE(mem.lookup(echo, "ctx", hit));
    CHECK_TRUE(context_prune_detail::strip_assistant_thinking(echo));
    CHECK_TRUE(echo.reasoning_sent);
    CHECK_FALSE(mem.lookup(echo, "ctx", miss));
}

TEST_CASE(ContextPruneFixture, literal_close_think_in_visible_or_tool_arg_is_preserved) {
    ChatMessage prose;
    prose.role = "assistant";
    prose.content = "In Qwen templates the closing tag is </think> and nothing before it should vanish.";
    prose.reasoning_sent = true;
    CHECK_FALSE(context_prune_detail::strip_assistant_thinking(prose));
    CHECK_EQUAL(
        std::string("In Qwen templates the closing tag is </think> and nothing before it should vanish."),
        prose.content);

    ChatMessage call_with_tag;
    call_with_tag.role = "assistant";
    call_with_tag.tool_calls_replayed = true;
    call_with_tag.reasoning_sent = true;
    call_with_tag.content = "<tool_call>{\"cmd\":\"grep '</think>' file.txt\"}</tool_call>";
    CHECK_FALSE(context_prune_detail::strip_assistant_thinking(call_with_tag));
    CHECK_EQUAL(
        std::string("<tool_call>{\"cmd\":\"grep '</think>' file.txt\"}</tool_call>"),
        call_with_tag.content);

    // Gemma replayed tool call containing literal `</think>` in argument.
    ChatMessage gemma_call;
    gemma_call.role = "assistant";
    gemma_call.tool_calls_replayed = true;
    gemma_call.reasoning_sent = true;
    gemma_call.content = "<|tool_call>call:run{cmd:<|\"|>echo '</think>'<|\"|>}<tool_call|>";
    CHECK_FALSE(context_prune_detail::strip_assistant_thinking(gemma_call));
    CHECK_EQUAL(
        std::string("<|tool_call>call:run{cmd:<|\"|>echo '</think>'<|\"|>}<tool_call|>"),
        gemma_call.content);

    // Separate reasoning_content + leading literal `<think>...</think>` in visible content:
    // clears reasoning_content while preserving the visible literal example.
    ChatMessage separate_reasoning;
    separate_reasoning.role = "assistant";
    separate_reasoning.reasoning_sent = true;
    separate_reasoning.reasoning_content = "private thought";
    separate_reasoning.content = "<think>literal example</think>";
    CHECK_TRUE(context_prune_detail::strip_assistant_thinking(separate_reasoning));
    CHECK_TRUE(separate_reasoning.reasoning_content.empty());
    CHECK_EQUAL(std::string("<think>literal example</think>"), separate_reasoning.content);

    // Qwen 3.5/3.6 inline open-think turn (`OLD_REASONING</think>VISIBLE`) with reasoning_sent=false:
    // must keep reasoning_sent=false so QwenCodec's inline split does not leak OLD_REASONING.
    ChatMessage qwen36_inline;
    qwen36_inline.role = "assistant";
    qwen36_inline.reasoning_sent = false;
    qwen36_inline.content = "OLD_REASONING</think>VISIBLE_ANSWER";
    CHECK_FALSE(context_prune_detail::strip_assistant_thinking(qwen36_inline));
    CHECK_FALSE(qwen36_inline.reasoning_sent);
    CHECK_EQUAL(std::string("OLD_REASONING</think>VISIBLE_ANSWER"), qwen36_inline.content);
}

// Gemma 4 closes its thinking with <channel|>, and a replayed turn holds it as generated.
TEST_CASE(ContextPruneFixture, replayed_gemma_turn_loses_its_thinking) {
    const auto stripped = [](const std::string & content) {
        ChatMessage turn;
        turn.role = "assistant";
        turn.tool_calls_replayed = true;
        turn.reasoning_sent = true;
        turn.content = content;
        context_prune_detail::strip_assistant_thinking(turn);
        return turn.content;
    };
    const std::string call = "<|tool_call>call:run{cmd:<|\"|>echo '<channel|>'<|\"|>}<tool_call|>";
    CHECK_EQUAL("Now: " + call, stripped("<|channel>thought\nQwen writes </think>.\n<channel|>Now: " + call));
    CHECK_EQUAL("Now: " + call, stripped("Now: " + call));
    // An answer that quotes a tag keeps its beginning.
    const std::string qwen_call = "<tool_call>{\"cmd\":\"ls\"}</tool_call>";
    CHECK_EQUAL("Not <channel|>: " + call, stripped("<|channel>thought\nA.\n<channel|>Not <channel|>: " + call));
    CHECK_EQUAL("Not </think>: " + call, stripped("<|channel>thought\nA.\n<channel|>Not </think>: " + call));
    CHECK_EQUAL("Not <channel|>: " + qwen_call, stripped("A.\n</think>\n\nNot <channel|>: " + qwen_call));
}

TEST_CASE(ContextPruneFixture, stage2b_marker_is_invariant_across_stage2a_epoch) {
    // 35 turns = 72 msgs -> coarse_tool_cut(72, 8) = 64 (before 128 epoch).
    // 36 turns = 74 msgs -> coarse_tool_cut(74, 8) = 64; compare 35 turns (cut=64)
    // vs 34 turns (70 msgs -> coarse_tool_cut(70, 8) = 32), both forced into Stage 2B.
    // Message 35 (index 71? Wait: msg index 41 is in [32, 64)) is untouched by 2A
    // at 34 turns and truncated by 2A at 35 turns; Stage 2B must produce the exact
    // same omitted-byte marker in both cases.
    auto m1 = make_agent_history(34, 0, 8000);
    auto st1 = prune_messages_to_fit(m1, fake_tokens(m1), 60000, fake_tokens);
    CHECK_TRUE(st1.pruned);

    auto m2 = make_agent_history(35, 0, 8000);
    auto st2 = prune_messages_to_fit(m2, fake_tokens(m2), 60000, fake_tokens);
    CHECK_TRUE(st2.pruned);

    // Every older tool output in [0, m1.size() - 2) must match bit-for-bit,
    // including indices [32, 64) that crossed the Stage 2A boundary.
    for (size_t i = 0; i < m1.size() - 2; ++i) {
        CHECK_EQUAL(m1[i].content, m2[i].content);
    }
}

TEST_CASE(ContextPruneFixture, stage1_strips_replayed_think_blocks) {
    auto msgs = make_agent_history(40, 3000, 80, /*replayed_think=*/true);
    const int raw = fake_tokens(msgs);
    auto st = prune_messages_to_fit(msgs, raw, 40000, fake_tokens);
    CHECK_TRUE(st.pruned);
    CHECK_TRUE(st.thinking_stripped > 0);
    CHECK_EQUAL(std::string("<tool_call>cmd</tool_call>"), msgs[2].content);
    CHECK_EQUAL(std::string("<tool_call>cmd</tool_call>"), msgs[4].content);
    CHECK_TRUE(msgs[2].tool_calls_replayed);
    CHECK_TRUE(msgs[2].reasoning_sent);
}

TEST_CASE(ContextPruneFixture, stage1b_strips_recent_thinking_when_needed) {
    auto msgs = make_agent_history(4, 10000, 100);
    const int raw = fake_tokens(msgs);
    auto st = prune_messages_to_fit(msgs, raw, 5000, fake_tokens);
    CHECK_TRUE(st.pruned);
    CHECK_EQUAL((int)msgs.size(), st.cut);
    CHECK_EQUAL(4, st.thinking_stripped);
    CHECK_EQUAL(0, st.tools_truncated);
    for (const auto & m : msgs) {
        if (m.role == "assistant") {
            CHECK_TRUE(m.reasoning_content.empty());
            CHECK_TRUE(m.reasoning_sent);
        }
    }
}

TEST_CASE(ContextPruneFixture, stage2a_utf8_mid_codepoint_truncation) {
    auto msgs = make_agent_history(40, 0, 8000);
    // Prefix with 1 ASCII byte so 1536 lands inside a 3-byte UTF-8 sequence ("€" = E2 82 AC).
    std::string utf8_tool = "x";
    while (utf8_tool.size() < 8000) utf8_tool += "\xE2\x82\xAC";
    msgs[3].content = utf8_tool;
    const int raw = fake_tokens(msgs);
    auto st = prune_messages_to_fit(msgs, raw, 180000, fake_tokens);
    CHECK_TRUE(st.pruned);
    CHECK_TRUE(st.tools_truncated > 0);
    const size_t pos = msgs[3].content.find("\n... [");
    CHECK_TRUE(pos != std::string::npos);
    CHECK_EQUAL((size_t)0, (pos - 1) % 3);
    const size_t end_marker = msgs[3].content.find(" bytes omitted for context limit] ...\n");
    CHECK_TRUE(end_marker != std::string::npos);
    const size_t tail = end_marker + std::string(" bytes omitted for context limit] ...\n").size();
    CHECK_EQUAL((size_t)0, (msgs[3].content.size() - tail) % 3);
    CHECK_EQUAL(std::string("You are a coding agent."), msgs[0].content);
    CHECK_EQUAL(std::string("Solve the task."), msgs[1].content);
}

TEST_CASE(ContextPruneFixture, stage2b_truncates_medium_tool_outputs_preserving_latest) {
    // 20 turns with 2500-byte tool outputs (< 4096 so Stage 2A skips them; > 1024 so Stage 2B runs).
    auto msgs = make_agent_history(20, 0, 2500);
    const int raw = fake_tokens(msgs);
    auto st = prune_messages_to_fit(msgs, raw, 25000, fake_tokens);
    CHECK_TRUE(st.pruned);
    CHECK_TRUE(st.tools_truncated >= 18);
    CHECK_TRUE(msgs[3].content.find("bytes omitted for context limit") != std::string::npos);
    // Very latest tool output (last message) remains untouched in Stage 2B.
    CHECK_EQUAL((size_t)2500, msgs.back().content.size());
}

TEST_CASE(ContextPruneFixture, stage2c_recovers_single_giant_latest_tool_dump) {
    auto msgs = make_agent_history(2, 0, 100);
    msgs.back().content = std::string(50000, 'z');
    const int raw = fake_tokens(msgs);
    auto st = prune_messages_to_fit(msgs, raw, 12000, fake_tokens);
    CHECK_TRUE(st.pruned);
    CHECK_EQUAL(1, st.tools_truncated);
    CHECK_TRUE(st.pruned_tokens <= 12000);
}

TEST_CASE(ContextPruneFixture, giant_user_prompt_is_never_pruned) {
    std::vector<ChatMessage> msgs = {
        make_msg("system", "sys"),
        make_msg("user", std::string(50000, 'u')),
    };
    const int raw = fake_tokens(msgs);
    auto st = prune_messages_to_fit(msgs, raw, 10000, fake_tokens);
    CHECK_FALSE(st.pruned);
    CHECK_EQUAL((size_t)50000, msgs[1].content.size());
}

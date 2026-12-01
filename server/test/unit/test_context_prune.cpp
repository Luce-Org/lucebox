// Pure host checks of overflow-only context pruning (server/context_prune.h):
// deterministic 32-message cut prefix invariance, thinking stripping (both
// reasoning_content and replayed <think>...</think>), UTF-8-safe tool truncation,
// and preservation of system/user messages. No model, backend, or GPU.
#include "server/context_prune.h"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace luce::common;

static int fake_tokens(const std::vector<ChatMessage> & msgs) {
    size_t chars = 0;
    for (const auto & m : msgs) {
        chars += m.content.size() + m.reasoning_content.size() + 8;
    }
    return (int)chars;
}

static ChatMessage make_msg(std::string role, std::string content) {
    ChatMessage m;
    m.role = std::move(role);
    m.content = std::move(content);
    return m;
}

static std::vector<ChatMessage> make_agent_history(int turns, size_t think_len, size_t tool_len,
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

int main() {
    // 1. Under budget: untouched, zero re-renders.
    {
        auto msgs = make_agent_history(10, 100, 100);
        int calls = 0;
        const int raw = fake_tokens(msgs);
        auto st = prune_messages_to_fit(msgs, raw, raw + 100, [&](const auto & m) {
            ++calls;
            return fake_tokens(m);
        });
        assert(!st.pruned && calls == 0 && st.thinking_stripped == 0 && st.tools_truncated == 0);
    }

    // 2. Stage 1A: deterministic 32-message cut strips old reasoning_content while keeping
    // recent turns' reasoning intact AND keeping [0, cut) identical across consecutive turns.
    {
        // 50 turns = 102 messages -> snapped_cut(102, 4, 32) = 96 (47 old assistant turns stripped,
        // last 3 assistant turns kept with reasoning intact).
        auto m1 = make_agent_history(50, 2000, 100);
        const int raw1 = fake_tokens(m1);
        auto st1 = prune_messages_to_fit(m1, raw1, 30000, fake_tokens);
        assert(st1.pruned);
        assert(st1.cut == 96);
        assert(st1.thinking_stripped > 0 && st1.tools_truncated == 0);
        assert(m1[2].reasoning_content.empty() && !m1[2].reasoning_sent);
        assert(m1[96].reasoning_content.size() == 2000);   // recent assistant turn preserved
        assert(m1[0].content == "You are a coding agent." && m1[1].content == "Solve the task.");

        // Next turn (51 turns = 104 messages -> snapped_cut(104, 4, 32) = 96): prefix [0, 96) matches m1!
        auto m2 = make_agent_history(51, 2000, 100);
        const int raw2 = fake_tokens(m2);
        auto st2 = prune_messages_to_fit(m2, raw2, 30000, fake_tokens);
        assert(st2.pruned && st2.cut == 96);
        for (int i = 0; i < 96; ++i) {
            assert(m1[(size_t)i].content == m2[(size_t)i].content);
            assert(m1[(size_t)i].reasoning_content == m2[(size_t)i].reasoning_content);
        }
    }

    // 3. Replayed tool-memory turns (<think>...</think> and open-think ...</think> in content).
    {
        auto msgs = make_agent_history(40, 3000, 80, /*replayed_think=*/true);
        const int raw = fake_tokens(msgs);
        auto st = prune_messages_to_fit(msgs, raw, 40000, fake_tokens);
        assert(st.pruned && st.thinking_stripped > 0);
        assert(msgs[2].content == "<tool_call>cmd</tool_call>");
        assert(msgs[4].content == "<tool_call>cmd</tool_call>");
        assert(msgs[2].tool_calls_replayed);
    }

    // 4. Stage 1B: huge recent thinking falls back to stripping all assistant thinking.
    {
        auto msgs = make_agent_history(4, 10000, 100);
        const int raw = fake_tokens(msgs);
        auto st = prune_messages_to_fit(msgs, raw, 5000, fake_tokens);
        assert(st.pruned && st.cut == (int)msgs.size() && st.thinking_stripped == 4 && st.tools_truncated == 0);
        for (const auto & m : msgs) {
            if (m.role == "assistant") assert(m.reasoning_content.empty());
        }
    }

    // 5. Stage 2A/2B: oversized old tool outputs middle-truncated with UTF-8 boundary safety;
    // system and user messages never touched.
    {
        auto msgs = make_agent_history(40, 0, 8000);
        // Put 3-byte UTF-8 characters ("€" = E2 82 AC) across the 1536-byte cut point.
        std::string utf8_tool;
        while (utf8_tool.size() < 8000) utf8_tool += "\xE2\x82\xAC";
        msgs[3].content = utf8_tool;
        const int raw = fake_tokens(msgs);
        auto st = prune_messages_to_fit(msgs, raw, 180000, fake_tokens);
        assert(st.pruned && st.tools_truncated > 0);
        assert(msgs[3].content.find("chars omitted for context limit") != std::string::npos);
        // Verify no split UTF-8 code points around the marker.
        const size_t pos = msgs[3].content.find("\n... [");
        assert(pos % 3 == 0);
        const size_t tail = msgs[3].content.find("] ...\n") + 6;
        assert((msgs[3].content.size() - tail) % 3 == 0);
        assert(msgs[0].content == "You are a coding agent." && msgs[1].content == "Solve the task.");
    }

    // 6. Stage 2C: single giant latest tool dump recovers cleanly.
    {
        auto msgs = make_agent_history(2, 0, 100);
        msgs.back().content = std::string(50000, 'z');
        const int raw = fake_tokens(msgs);
        auto st = prune_messages_to_fit(msgs, raw, 12000, fake_tokens);
        assert(st.pruned && st.tools_truncated == 1 && st.pruned_tokens <= 12000);
    }

    // 7. Single giant user message is NEVER pruned -> returns pruned=false (preserves HTTP 400).
    {
        std::vector<ChatMessage> msgs = {
            make_msg("system", "sys"),
            make_msg("user", std::string(50000, 'u')),
        };
        const int raw = fake_tokens(msgs);
        auto st = prune_messages_to_fit(msgs, raw, 10000, fake_tokens);
        assert(!st.pruned && msgs[1].content.size() == 50000);
    }

    std::printf("test_context_prune OK\n");
    return 0;
}

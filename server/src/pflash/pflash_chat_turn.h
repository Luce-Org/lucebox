// Pure chat-turn boundary parsing & byte-offset span mapping shared by
// http_server (PFlash compression) and KvFlashCrossTokPFlash2Scorer (Mode 5
// cross-tokenizer KVFlash recall).

#pragma once

#include "common/kv/chat_boundaries.h"
#include "common/pflash_types.h"
#include "server/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace luce::common {

// Decoded prompt text plus the character offset each token starts at.
// Tokenizer::decode concatenates per-token text, so the offsets are exact.
struct DecodedPrompt {
    std::string text;
    std::vector<size_t> token_begin;   // size == prompt.size()
};

inline DecodedPrompt decode_prompt_with_offsets(
        const Tokenizer & tokenizer,
        const std::vector<int32_t> & prompt) {
    DecodedPrompt out;
    out.token_begin.reserve(prompt.size());
    std::vector<int32_t> one(1, 0);
    for (int32_t id : prompt) {
        out.token_begin.push_back(out.text.size());
        one[0] = id;
        out.text += tokenizer.decode(one);
    }
    return out;
}

// The token containing character offset `at`, clamped into the prompt.
inline int token_at_offset(const DecodedPrompt & decoded, size_t at) {
    const auto upper = std::upper_bound(
        decoded.token_begin.begin(), decoded.token_begin.end(), at);
    if (upper == decoded.token_begin.begin()) return 0;
    return (int) (upper - decoded.token_begin.begin() - 1);
}

// The chat turn the scorer query comes from, located by the model's own
// chat control markers in the rendered prompt rather than message
// bookkeeping: the latest user turn (tool output wrapped in a user turn does
// not count), else the latest turn with content. An assistant turn left open
// at the prompt end is the generation prompt -- whatever think or channel
// prefix the template adds to it -- and never a candidate.
// ``role_begin`` is the marker opening the turn (the header to pin);
// ``content_begin`` skips the role-name line ("<|im_start|>user\n") when the
// family uses generic role markers; ``content_end`` sits before the turn's
// closing marker. Both trim the whitespace the template wraps content in.
// ``turn_end`` sits past that closing marker; ``generation_begin`` is the
// generation prompt's marker (the prompt end when there is none);
// ``later_turns`` says assistant or tool turns sit between the two.
// Offsets are token indices in ``prompt``'s own vocabulary. ``markers`` were
// resolved on ``marker_tokenizer`` (the target model's); its marker strings
// are searched in the decoded prompt text, so a drafter whose vocabulary
// lacks the control tokens still maps correctly. Invalid when the prompt
// carries no chat markers.
struct PflashChatTurn {
    int role_begin = -1;
    int content_begin = -1;
    int content_end = -1;
    int turn_end = -1;
    std::string role;        // "user", "assistant", "system", "tool", ...
    bool headerless = false; // implicit turn with no opening role marker (Mistral 5 assistant)
};

struct PflashChatTurnSpan {
    int role_begin = -1;
    int content_begin = -1;
    int content_end = -1;
    int turn_end = -1;
    int generation_begin = -1;
    // Byte offset of the generation prompt start in the decoded prompt text,
    // or npos when unset. Lets apply_unified_view resolve the target tail
    // exactly even when a drafter merges "|><|" across "<|eot|><|start|>".
    size_t generation_byte = std::string::npos;
    bool later_turns = false;
    // Every turn before the generation prompt, in order; ``query_turn``
    // indexes the one above. Tool output wrapped in a user turn has role
    // "tool".
    std::vector<PflashChatTurn> turns;
    int query_turn = -1;

    bool valid() const {
        return content_begin >= 0 && content_end > content_begin;
    }
    // The prompt ends at its last turn's closing marker with no generation
    // prompt after it (Inkling 2), so ``generation_begin`` is the prompt end.
    bool ends_at_closed_turn(int prompt_end) const {
        return valid() && generation_begin == prompt_end && !turns.empty() &&
               turns.back().turn_end == prompt_end && turns.back().content_end > 0 &&
               turns.back().content_end < prompt_end;
    }
};

inline PflashChatTurnSpan pflash_chat_query_turn(
        const Tokenizer & marker_tokenizer,
        const ChatMarkers & markers,
        const Tokenizer & tokenizer,
        const std::vector<int32_t> & prompt) {
    PflashChatTurnSpan chosen;
    if (prompt.empty()) return chosen;

    // Marker strings, searched in the decoded prompt text so a drafter whose
    // vocabulary spells the control tokens differently still maps.
    struct Mark {
        size_t at = 0;
        size_t len = 0;
        bool role = false;
        std::string text;
    };
    const auto seq_text = [&marker_tokenizer](
            const std::vector<int32_t> & seq) {
        std::string text;
        for (const int32_t id : seq) text += marker_tokenizer.token_text(id);
        return text;
    };
    std::vector<std::pair<std::string, bool>> needles;
    for (const auto & seq : markers.next_role_starts) {
        std::string text = seq_text(seq);
        if (!text.empty()) needles.emplace_back(std::move(text), true);
    }
    for (const auto & seq : markers.end_msg_seqs) {
        std::string text = seq_text(seq);
        if (!text.empty()) needles.emplace_back(std::move(text), false);
    }
    if (needles.empty()) return chosen;

    const DecodedPrompt decoded =
        decode_prompt_with_offsets(tokenizer, prompt);
    const std::string & text = decoded.text;
    std::vector<Mark> marks;
    for (const auto & [needle, role] : needles) {
        for (size_t at = text.find(needle); at != std::string::npos;
             at = text.find(needle, at + needle.size())) {
            marks.push_back({at, needle.size(), role, needle});
        }
    }
    if (marks.empty()) return chosen;
    std::sort(marks.begin(), marks.end(),
              [] (const Mark & a, const Mark & b) { return a.at < b.at; });

    // Families whose markers name the role (DeepSeek "<｜User｜>", Laguna
    // "<user>", Inkling 2 "<|message_user|>", Mistral "[INST]") carry the role
    // in the marker; generic markers (Qwen "<|im_start|>", Gemma "<|turn>",
    // Muse "<|start|>") are followed by a role name.
    const bool marker_carries_role =
        markers.role_starts_delimit || markers.family == "laguna" ||
        markers.family == "inkling2" || markers.family == "mistral";
    const auto role_from_marker = [] (const std::string & marker) {
        std::string role;
        for (const char c : marker) {
            if (std::isalpha((unsigned char) c)) {
                role += (char) std::tolower((unsigned char) c);
            }
        }
        return role;
    };
    const auto is_space = [] (char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    };
    const auto starts_with = [&text] (size_t at, const char * prefix) {
        return text.compare(at, std::strlen(prefix), prefix) == 0;
    };

    struct Turn {
        size_t role_at = 0;
        size_t content_at = 0;
        size_t content_end = 0;
        size_t close_end = 0;   // past the closing marker, if any
        std::string role;
        bool closed = false;
        bool headerless = false;
    };
    std::vector<Turn> turns;
    for (size_t index = 0; index < marks.size(); ++index) {
        const Mark & mark = marks[index];
        if (!mark.role) {
            // In Mistral 5 (NemochonkCodec), assistant turns have no opening
            // marker: they sit between a closing [/INST] or [/TOOL_RESULTS]
            // and the following </s>.
            if (markers.family == "mistral" &&
                (mark.text == "[/INST]" || mark.text == "[/TOOL_RESULTS]") &&
                index + 1 < marks.size() && marks[index + 1].text == "</s>") {
                const Mark & next = marks[index + 1];
                size_t content_at = mark.at + mark.len;
                size_t content_end = next.at;
                while (content_at < content_end && is_space(text[content_at])) {
                    ++content_at;
                }
                while (content_end > content_at && is_space(text[content_end - 1])) {
                    --content_end;
                }
                if (content_end > content_at) {
                    Turn turn;
                    turn.role = "assistant";
                    turn.role_at = mark.at + mark.len;
                    turn.content_at = content_at;
                    turn.content_end = content_end;
                    turn.close_end = next.at + next.len;
                    turn.closed = true;
                    turn.headerless = true;
                    turns.push_back(std::move(turn));
                }
            }
            continue;
        }
        Turn turn;
        turn.role_at = mark.at;
        size_t content_at = mark.at + mark.len;
        if (marker_carries_role) {
            if (markers.family == "mistral") {
                if (mark.text == "[INST]") turn.role = "user";
                else if (mark.text == "[SYSTEM_PROMPT]" ||
                         mark.text == "[MODEL_SETTINGS]") turn.role = "system";
                else if (mark.text == "[TOOL_RESULTS]") turn.role = "tool";
                else if (mark.text == "[AVAILABLE_TOOLS]") turn.role = "tools";
                else turn.role = role_from_marker(mark.text);
            } else {
                turn.role = role_from_marker(mark.text);
                if (markers.family == "inkling2" &&
                    turn.role.rfind("message", 0) == 0) {
                    turn.role.erase(0, 7);
                }
            }
        } else {
            size_t name_end = content_at;
            while (name_end < text.size() && name_end - content_at < 16 &&
                   std::isalpha((unsigned char) text[name_end])) {
                ++name_end;
            }
            turn.role = text.substr(content_at, name_end - content_at);
            if (name_end < text.size() && text[name_end] == '\n') {
                content_at = name_end + 1;
            }
        }
        // A turn ends at its end marker, or -- when role markers delimit
        // (DeepSeek user turns) -- at the next role marker. Nothing after
        // it leaves the turn open to the prompt end.
        size_t content_end = text.size();
        turn.close_end = text.size();
        if (index + 1 < marks.size()) {
            const Mark & next = marks[index + 1];
            content_end = next.at;
            turn.closed = !next.role || markers.role_starts_delimit;
            turn.close_end = next.role ? next.at : next.at + next.len;
        }
        // Inkling 2 opens every message with
        // "<|message_<role>|>[<name>]<|content_<kind>|>", so the content tag
        // terminates the role header before the message body.
        if (markers.family == "inkling2") {
            const size_t tag = text.find("<|content_", content_at);
            if (tag != std::string::npos && tag < content_end &&
                tag - content_at <= 128 &&
                text.find('\n', content_at) >= tag) {
                const size_t tag_end = text.find("|>", tag + 10);
                if (tag_end != std::string::npos && tag_end + 2 <= content_end) {
                    content_at = tag_end + 2;
                }
            }
        } else if (markers.family == "muse") {
            const size_t tag = text.find("<|message|>", content_at);
            if (tag != std::string::npos && tag < content_end &&
                tag - content_at <= 128 &&
                text.find('\n', content_at) >= tag) {
                content_at = tag + 11;
            }
        }
        // Content ignores the whitespace the template wraps it in.
        while (content_at < content_end && is_space(text[content_at])) {
            ++content_at;
        }
        while (content_end > content_at && is_space(text[content_end - 1])) {
            --content_end;
        }
        turn.content_at = content_at;
        turn.content_end = content_end;
        // Tool output travels in user turns on some templates.
        if (starts_with(content_at, "<tool_response>") ||
            starts_with(content_at, "<tool_result>")) {
            turn.role = "tool";
        }
        turns.push_back(std::move(turn));
    }
    if (turns.empty()) return chosen;

    // An assistant turn left open at the prompt end is the generation prompt
    // ("<|im_start|>assistant\n<think>\n"): template machinery, never query.
    size_t usable = turns.size();
    const Turn & last = turns.back();
    if (!last.closed && (last.role == "assistant" || last.role == "model")) {
        --usable;
    }
    // The query comes from the latest user turn; a conversation without one
    // falls back to its latest turn with content.
    size_t query_index = turns.size();
    for (size_t index = usable; index-- > 0;) {
        const Turn & turn = turns[index];
        if (turn.content_end <= turn.content_at) continue;
        if (turn.role == "user") { query_index = index; break; }
        if (query_index == turns.size()) query_index = index;
    }
    if (query_index == turns.size()) return chosen;
    const Turn * query = &turns[query_index];

    // Content bounds in tokens: the first token starting at-or-after each
    // character offset, so a token merged across a boundary stays with the
    // content it ends.
    const auto token_from = [&decoded] (size_t at) {
        return (int) (std::lower_bound(
            decoded.token_begin.begin(), decoded.token_begin.end(), at) -
            decoded.token_begin.begin());
    };
    chosen.role_begin = token_at_offset(decoded, query->role_at);
    chosen.content_begin = token_from(query->content_at);
    chosen.content_end = token_from(query->content_end);
    chosen.turn_end = token_from(query->close_end);
    chosen.generation_begin = usable < turns.size()
        ? token_at_offset(decoded, turns.back().role_at)
        : (int) prompt.size();
    chosen.generation_byte = usable < turns.size()
        ? turns.back().role_at
        : text.size();
    chosen.later_turns = query_index + 1 < usable;
    if (chosen.role_begin > chosen.content_begin) {
        chosen.role_begin = chosen.content_begin;
    }
    for (size_t index = 0; index < usable; ++index) {
        const Turn & turn = turns[index];
        PflashChatTurn out;
        out.role_begin = token_at_offset(decoded, turn.role_at);
        out.content_begin = token_from(turn.content_at);
        out.content_end = token_from(turn.content_end);
        out.turn_end = token_from(turn.close_end);
        out.role_begin = (std::min)(out.role_begin, out.content_begin);
        out.role = turn.role;
        out.headerless = turn.headerless;
        chosen.turns.push_back(std::move(out));
    }
    chosen.query_turn = (int) query_index;
    return chosen;
}

// The tokens whose character extent [token_begin[t], token_begin[t+1]) overlaps [begin, end) (the last token ends
// at ``text_size``); {0, 0} when the range is empty.
inline PFlashTokenSpan pflash_char_span_tokens(
        const std::vector<size_t> & token_begin, size_t text_size, size_t begin, size_t end) {
    if (end <= begin || begin >= text_size || token_begin.empty()) return {0, 0};
    // First token whose extent reaches past ``begin`` (the one containing it), and the first token starting at or
    // after ``end``.
    const auto upper = std::upper_bound(token_begin.begin(), token_begin.end(), begin);
    const int first = upper == token_begin.begin() ? 0 : (int) (upper - token_begin.begin() - 1);
    const int last = (int) (std::lower_bound(token_begin.begin(), token_begin.end(), end) - token_begin.begin());
    return last > first ? PFlashTokenSpan{first, last} : PFlashTokenSpan{0, 0};
}

// Convert a parsed PflashChatTurnSpan (in drafter token offsets) into the
// PFlashRequestMessages structure expected by drafter_score_and_compress().
inline PFlashRequestMessages kvflash_chat_turn_request_messages(const PflashChatTurnSpan & turn) {
    PFlashRequestMessages m;
    if (turn.turns.empty()) {
        m.all_error = "no chat turns in prompt";
        return m;
    }
    m.all_roles.reserve(turn.turns.size());
    m.all_spans.reserve(turn.turns.size());
    for (const PflashChatTurn & t : turn.turns) {
        m.all_roles.push_back(t.role);
        const bool non_empty = t.content_begin >= 0 && t.content_end > t.content_begin;
        m.all_spans.push_back(non_empty ? PFlashTokenSpan{t.content_begin, t.content_end}
                                        : PFlashTokenSpan{0, 0});
    }
    for (size_t i = m.all_roles.size(); i-- > 0 && m.human.size() < 2;) {
        if (m.all_roles[i] != "user") continue;
        m.human.push_back(m.all_spans[i]);
        m.human_index.push_back((int) i);
    }
    return m;
}

// Map drafter-token candidate spans onto target-token spans using exact byte
// offsets in the shared decoded prompt text. Empty or out-of-range spans drop.
inline void kvflash_map_drafter_spans_to_target(
        const std::vector<PFlashTokenSpan> & drf_spans,
        const std::vector<double> & drf_densities,
        const DecodedPrompt & drf_decoded,
        const DecodedPrompt & tgt_decoded,
        std::vector<PFlashTokenSpan> & out_spans,
        std::vector<double> & out_densities) {
    out_spans.clear();
    out_densities.clear();
    const size_t n = std::min(drf_spans.size(), drf_densities.size());
    const int d_toks = (int) drf_decoded.token_begin.size();
    if (n == 0 || d_toks == 0 || tgt_decoded.token_begin.empty()) return;
    out_spans.reserve(n);
    out_densities.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const int db = std::max(0, drf_spans[i].begin);
        const int de = std::min(d_toks, drf_spans[i].end);
        if (de <= db) continue;
        const size_t b_byte = drf_decoded.token_begin[(size_t) db];
        const size_t e_byte = de < d_toks ? drf_decoded.token_begin[(size_t) de]
                                          : drf_decoded.text.size();
        const PFlashTokenSpan tgt = pflash_char_span_tokens(
            tgt_decoded.token_begin, tgt_decoded.text.size(), b_byte, e_byte);
        if (tgt.end <= tgt.begin) continue;
        out_spans.push_back(tgt);
        out_densities.push_back(drf_densities[i]);
    }
}

}  // namespace luce::common

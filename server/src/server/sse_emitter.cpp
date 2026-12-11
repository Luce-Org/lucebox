// SSE emitter implementation — streaming state machine for all 3 API formats.

#include "sse_emitter.h"
#include "chat_codec.h"
#include "utf8_utils.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>

namespace luce::common {

static const char THINK_OPEN[]  = "<think>";
static const char THINK_CLOSE[] = "</think>";
static constexpr size_t THINK_OPEN_LEN  = 7;
static constexpr size_t THINK_CLOSE_LEN = 8;

static bool has_request_tools(const json & tools) {
    return tools.is_array() && !tools.empty();
}

static bool starts_with_potential_bare_json_tool(const std::string & text,
                                                 const json & tools) {
    if (!has_request_tools(tools)) return false;
    size_t first = text.find_first_not_of(" \t\n\r");
    return first != std::string::npos && text[first] == '{';
}


static std::string gen_prefixed_item_id(const char * prefix) {
    static std::atomic<uint64_t> ctr{0};
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%s%016llx", prefix, (unsigned long long)ctr.fetch_add(1));
    return buf;
}

static std::string gen_item_id() {
    return gen_prefixed_item_id("item_");
}

static int64_t unix_timestamp() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string escape_for_logging(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\\': out += "\\\\"; break;
        case '\'': out += "\\'"; break;
        default:
            if (c < 0x20 || c == 0x7f) {
                char hex[8];
                std::snprintf(hex, sizeof(hex), "\\u00%02x", (unsigned int) c);
                out += hex;
            } else {
                out += (char) c;
            }
            break;
        }
    }
    return out;
}

// Round `x` to 1 decimal place. JSON serialization of doubles can emit
// 17 significant digits which is noisy in client logs and bench output;
// caller-side rounding keeps the wire format stable across runs.
static double round1(double x) {
    return std::round(x * 10.0) / 10.0;
}

json build_timings_json(const GenTimings & t, int completion_tokens) {
    const double prefill_ms = round1(t.prefill_s * 1000.0);
    const double decode_ms  = round1(t.decode_s  * 1000.0);
    const double tps = t.decode_s > 0.0
        ? round1((double)completion_tokens / t.decode_s) : 0.0;
    json out{
        {"prefill_ms",            prefill_ms},
        {"queue_ms",              round1(t.queue_s * 1000.0)},
        {"decode_ms",             decode_ms},
        {"decode_tokens_per_sec", tps},
        {"cache_hit",             t.cache_hit},
        {"cached_prefix_tokens",  t.cached_prefix_tokens},
        {"prefilled_tokens",      t.prefilled_tokens},
        {"effective_prompt_tokens", t.effective_prompt_tokens},
        {"agent_turn_cache_hit",  t.agent_turn_cache_hit}
    };
    if (!t.pflash.is_null()) out["pflash"] = t.pflash;
    return out;
}

json responses_output_items(const std::string & message_id,
                            const std::string & text,
                            const std::vector<ToolCall> & calls,
                            const std::string & reasoning,
                            const std::string & reasoning_id) {
    json items = json::array();
    if (!reasoning.empty()) {
        const std::string rid = reasoning_id.empty() ? gen_prefixed_item_id("rs_") : reasoning_id;
        items.push_back({
            {"type", "reasoning"},
            {"id", rid},
            {"status", "completed"},
            {"summary", json::array({
                {{"type", "summary_text"}, {"text", reasoning}}
            })}
        });
    }
    items.push_back({
        {"type", "message"}, {"id", message_id},
        {"status", "completed"}, {"role", "assistant"},
        {"content", json::array({{
            {"type", "output_text"}, {"text", text},
            {"annotations", json::array()}
        }})}
    });
    for (const auto & tc : calls) {
        items.push_back({
            {"type", "function_call"}, {"id", tc.id},
            {"status", "completed"}, {"call_id", tc.id},
            {"name", tc.name}, {"arguments", tc.arguments}
        });
    }
    return items;
}

CompletionTokenCounts emitter_token_counts(const SseEmitter & emitter, int total_tokens) {
    CompletionTokenCounts counts;
    counts.total = total_tokens;
    counts.reasoning = emitter.reasoning_token_count();
    counts.content = emitter.content_token_count();
    return counts;
}

json build_finish_details_json(const SseEmitter & emitter,
                               int total_tokens,
                               bool budget_forced_close,
                               bool degenerate_decode_close) {
    const auto counts = emitter_token_counts(emitter, total_tokens);
    const bool thinking_open = emitter.mode() == StreamMode::REASONING;
    const char * close_kind = budget_forced_close ? "hard"
                            : thinking_open       ? "open"
                                                  : "natural";
    json fd = {
        {"close_kind", close_kind},
        {"thinking_tokens", counts.reasoning},
        {"content_tokens", counts.content},
        {"total_tokens", counts.reasoning + counts.content},
    };
    if (degenerate_decode_close) fd["degenerate_decode"] = true;
    return fd;
}

void set_responses_status(json & response, bool incomplete,
                          const char * incomplete_reason) {
    if (incomplete) {
        response["status"] = "incomplete";
        response["incomplete_details"] = {
            {"reason", incomplete_reason ? incomplete_reason : "max_output_tokens"}
        };
    } else {
        response["status"] = "completed";
        response["incomplete_details"] = nullptr;
    }
}

std::optional<bool> openai_stream_include_usage(const json & request) {
    const auto options = request.find("stream_options");
    if (options == request.end() || !options->is_object()) return std::nullopt;
    const auto usage = options->find("include_usage");
    if (usage == options->end() || !usage->is_boolean()) return std::nullopt;
    return usage->get<bool>();
}

// ─── Constructor ────────────────────────────────────────────────────────

SseEmitter::SseEmitter(ApiFormat format,
                       const std::string & request_id,
                       const std::string & model_name,
                       int prompt_tokens,
                       const json & tools,
                       ToolMemory * tool_memory,
                       const std::vector<std::string> & stop_sequences,
                       bool started_in_thinking,
                       bool tool_calls_allowed)
    : format_(format)
    , request_id_(request_id)
    , model_name_(model_name)
    , prompt_tokens_(prompt_tokens)
    , tools_(tools)
    , tool_calls_allowed_(tool_calls_allowed)
    , tool_memory_(tool_memory)
    , mode_(started_in_thinking ? StreamMode::REASONING : StreamMode::CONTENT)
    , active_kind_(started_in_thinking ? "thinking" : "text")
    , stop_sequences_(stop_sequences)
    , created_at_(unix_timestamp())
    , rs_item_id_(gen_prefixed_item_id("rs_"))
    , msg_item_id_(gen_item_id())
{
    // Compute stop holdback: max length of any stop sequence
    for (const auto & s : stop_sequences_) {
        if (s.size() > stop_holdback_) stop_holdback_ = s.size();
    }
}

bool SseEmitter::suppress_undeclared_tool_protocol_token(
        const std::string & raw_token) {
    if (tool_calls_allowed_ && has_request_tools(tools_)) return false;

    if (raw_token == "<tool_call>") {
        suppress_undeclared_tool_protocol_ = true;
        return true;
    }
    if (suppress_undeclared_tool_protocol_) {
        if (raw_token == "</tool_call>") {
            suppress_undeclared_tool_protocol_ = false;
        }
        return true;
    }

    // Stray protocol delimiters are control tokens, not assistant content.
    return raw_token == "</tool_call>" ||
           raw_token == "<arg_key>" || raw_token == "</arg_key>" ||
           raw_token == "<arg_value>" || raw_token == "</arg_value>";
}

int SseEmitter::consume_inkling_protocol_token(
        const std::string & raw_token,
        const std::string & piece_text,
        std::string & out_text) {
    // 0 = not Inkling protocol, 1 = skip, 2 = text, 3 = think tag
    if (raw_token == "<|message_model|>") {
        suppress_inkling_tool_ = false;
        inkling_header_ = true;
        inkling_header_name_.clear();
        return 1;
    }
    if (inkling_header_) {
        if (raw_token == "<|content_thinking|>") {
            inkling_header_ = false;
            inkling_header_name_.clear();
            out_text = "<think>";
            return 3;
        }
        if (raw_token == "<|content_text|>" ||
            raw_token == "<|content_invoke_tool_text|>") {
            inkling_header_ = false;
            inkling_header_name_.clear();
            if (mode_ == StreamMode::REASONING) {
                out_text = "</think>\n";
                return 3;
            }
            return 1;
        }
        if (raw_token == "<|content_invoke_tool_json|>") {
            inkling_header_ = false;
            inkling_header_name_.clear();
            if (!tool_calls_allowed_ || !has_request_tools(tools_)) {
                suppress_inkling_tool_ = true;
                return 1;
            }
            out_text = "<|content_invoke_tool_json|>";
            return 2;
        }
        if (raw_token == "<|end_message|>") {
            inkling_header_ = false;
            inkling_header_name_.clear();
            return 1;
        }
        // Absorb optional header name (e.g. tool name between <|message_model|>
        // and <|content_invoke_tool_json|>) so it never leaks into content.
        if (!(raw_token.size() >= 2 && raw_token[0] == '<' && raw_token[1] == '|')) {
            inkling_header_name_ += piece_text;
            if (inkling_header_name_.size() > 128) {
                // Safety fallback if the model went off-format without a content marker.
                out_text = std::move(inkling_header_name_);
                inkling_header_name_.clear();
                inkling_header_ = false;
                return 2;
            }
        }
        return 1;
    }
    if (suppress_inkling_tool_) {
        if (raw_token == "<|end_message|>") {
            suppress_inkling_tool_ = false;
        }
        return 1;
    }
    if (raw_token == "<|content_thinking|>") {
        out_text = "<think>";
        return 3;
    }
    if (raw_token == "<|content_text|>" ||
        raw_token == "<|content_invoke_tool_text|>") {
        if (mode_ == StreamMode::REASONING) {
            out_text = "</think>\n";
            return 3;
        }
        return 1;
    }
    if (raw_token == "<|content_invoke_tool_json|>") {
        if (!tool_calls_allowed_ || !has_request_tools(tools_)) {
            suppress_inkling_tool_ = true;
            return 1;
        }
        out_text = "<|content_invoke_tool_json|>";
        return 2;
    }
    if (raw_token == "<|end_message|>") {
        if (mode_ == StreamMode::REASONING) {
            out_text = "</think>\n";
            return 3;
        }
        if (mode_ == StreamMode::TOOL_BUFFER) {
            out_text = "<|end_message|>";
            return 2;
        }
        return 1;
    }
    return 0;
}

// ─── SSE formatting helpers ─────────────────────────────────────────────

std::string SseEmitter::sse_data(const std::string & json_str) {
    return "data: " + json_str + "\n\n";
}

std::string SseEmitter::sse_event(const std::string & type, const std::string & json_str) {
    return "event: " + type + "\ndata: " + json_str + "\n\n";
}

std::string SseEmitter::format_openai_delta(const json & delta, const char * finish) {
    json chunk = {
        {"id", request_id_},
        {"object", "chat.completion.chunk"},
        {"created", created_at_},
        {"model", model_name_},
        {"choices", json::array({{
            {"index", 0},
            {"delta", delta},
            {"finish_reason", finish ? json(finish) : json(nullptr)}
        }})}
    };
    if (openai_include_usage_ == true) chunk["usage"] = nullptr;
    return sse_data(chunk.dump());
}

std::string SseEmitter::format_anthropic_event(const std::string & event_type,
                                                const json & data) {
    json d = data;
    d["type"] = event_type;
    return sse_event(event_type, d.dump());
}

std::string SseEmitter::format_responses_event(const std::string & event_type,
                                                const json & data) {
    json d = data;
    d["type"] = event_type;
    d["sequence_number"] = resp_seq_++;
    return sse_event(event_type, d.dump());
}

// ─── emit_start ─────────────────────────────────────────────────────────

std::vector<std::string> SseEmitter::emit_start() {
    if (terminal_) return {};
    std::vector<std::string> out;

    switch (format_) {
    case ApiFormat::OPENAI_CHAT:
        // Role delta
        out.push_back(format_openai_delta({{"role", "assistant"}}));
        break;

    case ApiFormat::ANTHROPIC: {
        // message_start
        json msg_start = {
            {"type", "message_start"},
            {"message", {
                {"id", request_id_}, {"type", "message"},
                {"role", "assistant"}, {"model", model_name_},
                {"content", json::array()},
                {"stop_reason", nullptr}, {"stop_sequence", nullptr},
                {"usage", {{"input_tokens", prompt_tokens_}, {"output_tokens", 0}}}
            }}
        };
        out.push_back(sse_event("message_start", msg_start.dump()));

        // First content block
        json block;
        if (active_kind_ == "thinking") {
            block = {{"type", "thinking"}, {"thinking", ""}};
        } else {
            block = {{"type", "text"}, {"text", ""}};
        }
        json block_start = {
            {"type", "content_block_start"},
            {"index", block_index_},
            {"content_block", block}
        };
        out.push_back(sse_event("content_block_start", block_start.dump()));
        break;
    }

    case ApiFormat::RESPONSES: {
        // response.created; reasoning/message items are opened lazily on first
        // delta (or at emit_finish if empty) so reasoning takes output_index 0.
        json shell = {
            {"id", request_id_}, {"object", "response"},
            {"created_at", created_at_}, {"status", "in_progress"},
            {"model", model_name_}, {"output", json::array()}
        };
        out.push_back(format_responses_event("response.created", {{"response", shell}}));
        break;
    }

    default:
        break;
    }

    return out;
}

// ─── emit_token ─────────────────────────────────────────────────────────

std::vector<std::string> SseEmitter::emit_token(const std::string & raw_piece, bool think_tag) {
    if (terminal_ || stop_hit_) return {};  // already stopped
    // With thinking-boundary tokens, only they open and close the thinking.
    const bool boundary = think_tags_are_tokens_ && think_tag;

    // Track the first emit_token call whose mode-on-entry is CONTENT —
    // that's the first token attributed to the visible reply. Mode-on-
    // entry matters because a token whose text *contains* `</think>`
    // arrives while mode is still REASONING; the transition fires
    // mid-emit. The token AFTER that transition is the first content
    // token. Captured here so http_server can compute the natural-close
    // split without a parallel bump_count loop.
    //
    // Exception: a leading `<think>` opener (Qwen3.6's thinking-enabled
    // first token, or the synthesized `<|channel>` → `<think>` map for
    // gemma4) arrives while mode is still CONTENT — the emitter's
    // default — but the piece immediately transitions to REASONING.
    // Capturing fci=0 in that case would misreport thinking_tokens as 0
    // for any streamed-thinking response. Detect the `<think>` opener
    // here (lookahead in the unsanitized piece, before the state
    // machine runs) and skip the capture so it can fire on a later
    // CONTENT-mode token after the natural </think> close.
    const bool inc_pending_exit_to_content =
        mode_ == StreamMode::TOOL_BUFFER && inc_tool_active_ &&
        (inc_state_ == IncToolState::AFTER_CALL ||
         (inc_fmt_ == IncToolFormat::LAGUNA && !inc_laguna_wrapped_ &&
          inc_state_ == IncToolState::PARAM_LOOKAHEAD));
    const bool entry_is_think_opener =
        (mode_ == StreamMode::CONTENT &&
         (think_tags_are_tokens_ ? boundary && raw_piece.rfind(THINK_OPEN, 0) == 0
                                 : raw_piece.find(THINK_OPEN) != std::string::npos)) ||
        (inc_pending_exit_to_content && boundary && raw_piece.rfind(THINK_OPEN, 0) == 0);
    const bool in_reasoning_phase =
        mode_ == StreamMode::REASONING || entry_is_think_opener ||
        (mode_ == StreamMode::TOOL_BUFFER && tool_buffer_in_reasoning_);
    if (in_reasoning_phase) {
        reasoning_token_count_++;
    } else {
        content_token_count_++;
    }
    if (first_content_token_index_ < 0 && mode_ == StreamMode::CONTENT &&
        !entry_is_think_opener) {
        first_content_token_index_ = emit_token_count_;
    }
    emit_token_count_++;

    std::vector<std::string> out;
    if (boundary) {
        // A held-back UTF-8 tail can no longer complete.
        const std::string before = utf8_sanitize(utf8_tail_);
        utf8_tail_.clear();
        accumulated_raw_ += before + raw_piece;
        take_think_tag(out, before, raw_piece);
        return out;
    }

    // Sanitize input to prevent json::dump() from throwing on invalid UTF-8.
    // First re-join any incomplete multi-byte tail held back from the previous
    // piece, then hold back a new incomplete tail (if any) so codepoints split
    // across tokens are emitted intact instead of as U+FFFD pairs.
    std::string joined = utf8_tail_ + raw_piece;
    utf8_tail_.clear();
    {
        size_t i = joined.size();
        int cont = 0;
        while (i > 0 && cont < 3 &&
               (static_cast<unsigned char>(joined[i - 1]) & 0xC0) == 0x80) {
            --i; ++cont;
        }
        if (i > 0) {
            const unsigned char lead = static_cast<unsigned char>(joined[i - 1]);
            int need = 0;
            if ((lead & 0xE0) == 0xC0) need = 2;
            else if ((lead & 0xF0) == 0xE0) need = 3;
            else if ((lead & 0xF8) == 0xF0) need = 4;
            if (need > 0 && joined.size() - (i - 1) < static_cast<size_t>(need)) {
                utf8_tail_ = joined.substr(i - 1);
                joined.resize(i - 1);
            }
        }
    }
    std::string piece = utf8_sanitize(joined);
    accumulated_raw_ += piece;
    window_ += piece;

    // Stop sequence detection (not in tool_buffer mode, matching Python logic).
    if (!stop_sequences_.empty() && mode_ != StreamMode::TOOL_BUFFER) {
        size_t best = std::string::npos;
        for (const auto & seq : stop_sequences_) {
            size_t pos = window_.find(seq);
            if (pos != std::string::npos && (best == std::string::npos || pos < best)) {
                best = pos;
            }
        }
        if (best != std::string::npos) {
            // Emit everything before the stop sequence
            std::string pre = window_.substr(0, best);
            if (!pre.empty()) {
                if (mode_ == StreamMode::REASONING) {
                    reasoning_text_ += pre;
                    emit_reasoning_delta(out, pre);
                } else {
                    accumulated_content_ += pre;
                    emit_content_delta(out, pre);
                }
            }
            window_.clear();
            stop_hit_ = true;
            return out;
        }
    }

    run_window(out);
    return out;
}

// A real thinking-boundary token: the text before it is settled, as nothing
// after the token can extend it, then the token switches the mode.
void SseEmitter::take_think_tag(std::vector<std::string> & out, const std::string & before,
                                const std::string & tag) {
    window_ += before;
    run_window(out);
    if (mode_ == StreamMode::TOOL_BUFFER && inc_tool_active_ &&
        (inc_state_ == IncToolState::AFTER_CALL ||
         (inc_fmt_ == IncToolFormat::LAGUNA && !inc_laguna_wrapped_ &&
          inc_state_ == IncToolState::PARAM_LOOKAHEAD))) {
        // A boundary token right after a completed tool call (or pending
        // stripped-Laguna </arg_value>) settles the call so token-boundary
        // models switch modes cleanly instead of treating the marker as text.
        run_incremental_tool(out, /*at_eof=*/true);
        if (mode_ == StreamMode::TOOL_BUFFER && inc_tool_active_ &&
            inc_state_ == IncToolState::AFTER_CALL && inc_buf_.empty()) {
            inc_tool_active_ = false;
            inc_fmt_ = IncToolFormat::NONE;
            inc_state_ = IncToolState::HEADER;
            tool_buffer_.clear();
            mode_ = StreamMode::CONTENT;
        }
    }
    if (mode_ == StreamMode::TOOL_BUFFER) {
        // A buffered call splits on the text form at finish.
        window_ += tag;
        run_window(out);
        return;
    }
    if (!window_.empty()) {
        if (mode_ == StreamMode::REASONING) {
            reasoning_text_ += window_;
            emit_reasoning_delta(out, window_);
        } else {
            accumulated_content_ += window_;
            emit_content_delta(out, window_);
        }
        window_.clear();
    }
    const bool close = tag.rfind(THINK_CLOSE, 0) == 0;
    const size_t tag_len = close ? THINK_CLOSE_LEN : THINK_OPEN_LEN;
    if (close) {
        // In content it is dropped, as its text form is.
        if (mode_ == StreamMode::REASONING) mode_ = StreamMode::CONTENT;
    } else if (mode_ == StreamMode::CONTENT) {
        mode_ = StreamMode::REASONING;
        checked_think_prefix_ = true;
    } else if (reasoning_text_.find_first_not_of(" \t\r\n") != std::string::npos) {
        // Inside the thinking it is part of it, as its text form is; the
        // leading one is dropped.
        reasoning_text_ += THINK_OPEN;
        emit_reasoning_delta(out, THINK_OPEN);
    }
    window_ += tag.substr(tag_len);
    run_window(out);
}

size_t SseEmitter::find_text_tag(const char * tag) const {
    return think_tags_are_tokens_ ? std::string::npos : window_.find(tag);
}

void SseEmitter::run_window(std::vector<std::string> & out) {
    // State machine loop — processes the window
    while (true) {
        if (mode_ == StreamMode::TOOL_BUFFER) {
            if (inc_tool_active_) {
                inc_buf_ += window_;
                if (!inc_call_started_) {
                    tool_buffer_ += window_;
                }
                window_.clear();
                run_incremental_tool(out, false);
                if (mode_ == StreamMode::CONTENT) {
                    continue;
                }
                break;
            }
            if (tool_from_reasoning_ && (first_content_token_index_ < 0 || tool_buffer_in_reasoning_)) {
                const std::string full = tool_buffer_ + window_;
                const size_t fc_close = full.find("</function_calls>");
                if (fc_close != std::string::npos) {
                    const size_t search_start = fc_close + std::strlen("</function_calls>");
                    const size_t think_close = full.find(THINK_CLOSE, search_start);
                    if (think_close != std::string::npos) {
                        tool_buffer_in_reasoning_ = false;
                        const size_t after_think = think_close + THINK_CLOSE_LEN;
                        if (first_content_token_index_ < 0) {
                            if (after_think < full.size() &&
                                full.find_first_not_of(" \t\r\n", after_think) != std::string::npos) {
                                first_content_token_index_ = emit_token_count_ - 1;
                            } else {
                                first_content_token_index_ = emit_token_count_;
                            }
                        }
                    }
                }
            }
            tool_buffer_ += window_;
            window_.clear();
            break;
        }

        if (mode_ == StreamMode::REASONING) {
            // Strip leading <think> tag from reasoning (ds4 pattern).
            // The model may emit whitespace before <think>, so we skip leading
            // whitespace first, then check for the tag.
            if (!checked_think_prefix_ && !think_tags_are_tokens_) {
                // Skip leading whitespace to find potential <think> tag
                size_t ws = 0;
                while (ws < window_.size() && (window_[ws] == '\n' || window_[ws] == ' ' || window_[ws] == '\r'))
                    ws++;
                if (ws + THINK_OPEN_LEN > window_.size()) break;  // wait for more
                if (window_.compare(ws, THINK_OPEN_LEN, THINK_OPEN) == 0) {
                    window_ = window_.substr(ws + THINK_OPEN_LEN);
                }
                checked_think_prefix_ = true;
            }

            size_t idx = find_text_tag(THINK_CLOSE);
            size_t tool_idx = std::string::npos;
            bool tool_hit = has_request_tools(tools_) &&
                            find_tool_syntax_start(window_, tools_, tool_idx);

            if (idx != std::string::npos && (tool_idx == std::string::npos || idx < tool_idx)) {
                std::string pre = window_.substr(0, idx);
                if (!pre.empty()) {
                    reasoning_text_ += pre;
                    emit_reasoning_delta(out, pre);
                }
                window_ = window_.substr(idx + THINK_CLOSE_LEN);
                mode_ = StreamMode::CONTENT;
                continue;
            }
            if (tool_hit) {
                std::string pre = window_.substr(0, tool_idx);
                if (!pre.empty()) {
                    reasoning_text_ += pre;
                    emit_reasoning_delta(out, pre);
                }
                tool_buffer_ = window_.substr(tool_idx);
                tool_from_reasoning_ = true;
                tool_buffer_in_reasoning_ = true;
                window_.clear();
                mode_ = StreamMode::TOOL_BUFFER;
                continue;
            }
            // No close tag yet — emit safe prefix if window is large enough
            const size_t holdback = std::max(tool_syntax_holdback(tools_), stop_holdback_);
            if (window_.size() > holdback) {
                size_t cut = utf8_safe_len(window_, window_.size() - holdback);
                if (cut == 0) break;  // not enough complete chars yet
                std::string safe = window_.substr(0, cut);
                reasoning_text_ += safe;
                emit_reasoning_delta(out, safe);
                window_ = window_.substr(cut);
            }
            break;
        }

        // mode_ == StreamMode::CONTENT
        // The reply starts at its first line of text: the newlines a template
        // puts after </think> are not part of it (apps would show them as
        // blank lines on top). Spaces stay: they can indent its first line.
        if (accumulated_content_.empty()) {
            const size_t first = window_.find_first_not_of("\r\n");
            if (first == std::string::npos) {
                window_.clear();
                break;
            }
            window_.erase(0, first);
        }
        // Look for <think>, </think>, or supported tool-call starts.
        size_t think_idx = find_text_tag(THINK_OPEN);
        size_t think_close_idx = find_text_tag(THINK_CLOSE);
        size_t tool_idx = std::string::npos;
        bool tool_hit = has_request_tools(tools_) &&
                        find_tool_syntax_start(window_, tools_, tool_idx);

        struct Hit { size_t pos; int type; };  // type: 0=think, 1=think_close, 2=tool-ish
        std::vector<Hit> hits;
        if (think_idx != std::string::npos)       hits.push_back({think_idx, 0});
        if (think_close_idx != std::string::npos) hits.push_back({think_close_idx, 1});
        if (tool_hit)                             hits.push_back({tool_idx, 2});

        if (!hits.empty()) {
            std::sort(hits.begin(), hits.end(),
                      [](const Hit & a, const Hit & b) { return a.pos < b.pos; });
            auto & h = hits[0];
            std::string pre = window_.substr(0, h.pos);
            if (!pre.empty()) {
                accumulated_content_ += pre;
                emit_content_delta(out, pre);
            }

            if (h.type == 0) {
                // <think>
                window_ = window_.substr(h.pos + THINK_OPEN_LEN);
                mode_ = StreamMode::REASONING;
            } else if (h.type == 1) {
                // </think> in content — just skip it
                window_ = window_.substr(h.pos + THINK_CLOSE_LEN);
            } else {
                std::string slice = window_.substr(h.pos);
                window_.clear();
                tool_from_reasoning_ = false;
                mode_ = StreamMode::TOOL_BUFFER;
                if (tool_calls_allowed_ && try_start_incremental_tool(out, slice)) {
                    run_incremental_tool(out, false);
                } else {
                    tool_buffer_ = std::move(slice);
                }
            }
            continue;
        }

        if (accumulated_content_.find_first_not_of(" \t\n\r") == std::string::npos &&
            starts_with_potential_bare_json_tool(window_, tools_)) {
            tool_buffer_ = window_;
            tool_from_reasoning_ = false;
            tool_buffer_fallback_to_content_ = true;
            window_.clear();
            mode_ = StreamMode::TOOL_BUFFER;
            continue;
        }

        // No tags found — emit safe prefix
        const size_t holdback = std::max(tool_syntax_holdback(tools_),
                                         stop_holdback_);
        if (window_.size() > holdback) {
            size_t cut = utf8_safe_len(window_, window_.size() - holdback);
            // When tools are declared, a trailing identifier run may be a
            // Laguna tool name whose <arg_key> has not streamed in yet (the
            // <tool_call> wrapper is a stripped special token). Hold it back
            // (bounded to 64 chars, the OpenAI function-name limit) so the
            // name is still in the window when the trigger fires.
            if (cut > 0 && has_request_tools(tools_)) {
                auto is_ident = [](char c) {
                    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                           (c >= '0' && c <= '9') || c == '_' || c == '-';
                };
                size_t name_hold = cut;
                while (name_hold > 0 && cut - name_hold < 64 &&
                       is_ident(window_[name_hold - 1])) name_hold--;
                if (cut - name_hold < 64) cut = name_hold;
            }
            if (cut > 0) {
                std::string safe = window_.substr(0, cut);
                accumulated_content_ += safe;
                emit_content_delta(out, safe);
                window_ = window_.substr(cut);
            }
        }
        break;
    }
}

void SseEmitter::record_responses_item(int output_index, json item) {
    if (output_index < 0) return;
    if (resp_emitted_items_.size() <= static_cast<size_t>(output_index)) {
        resp_emitted_items_.resize(static_cast<size_t>(output_index) + 1);
    }
    resp_emitted_items_[static_cast<size_t>(output_index)] = std::move(item);
}

void SseEmitter::close_responses_reasoning(std::vector<std::string> & out) {
    if (format_ != ApiFormat::RESPONSES) return;
    if (resp_reasoning_open_ && !resp_reasoning_closed_) {
        out.push_back(format_responses_event("response.reasoning_summary_text.done", {
            {"item_id", rs_item_id_},
            {"output_index", resp_reasoning_output_index_},
            {"summary_index", 0},
            {"text", resp_reasoning_item_text_}
        }));
        out.push_back(format_responses_event("response.reasoning_summary_part.done", {
            {"item_id", rs_item_id_},
            {"output_index", resp_reasoning_output_index_},
            {"summary_index", 0},
            {"part", {{"type", "summary_text"}, {"text", resp_reasoning_item_text_}}}
        }));
        json done_item = {
            {"type", "reasoning"},
            {"id", rs_item_id_},
            {"status", "completed"},
            {"summary", json::array({
                {{"type", "summary_text"}, {"text", resp_reasoning_item_text_}}
            })}
        };
        out.push_back(format_responses_event("response.output_item.done", {
            {"output_index", resp_reasoning_output_index_},
            {"item", done_item}
        }));
        record_responses_item(resp_reasoning_output_index_, std::move(done_item));
        resp_reasoning_closed_ = true;
        resp_reasoning_open_ = false;
    }
}

void SseEmitter::close_responses_message(std::vector<std::string> & out) {
    if (format_ != ApiFormat::RESPONSES) return;
    close_responses_reasoning(out);
    if (!resp_msg_open_ && !resp_msg_closed_) {
        resp_msg_output_index_ = resp_output_index_++;
        resp_msg_open_ = true;
        resp_msg_item_text_.clear();
        out.push_back(format_responses_event("response.output_item.added", {
            {"output_index", resp_msg_output_index_},
            {"item", {{"type", "message"}, {"id", msg_item_id_},
                      {"status", "in_progress"}, {"role", "assistant"},
                      {"content", json::array()}}}
        }));
        out.push_back(format_responses_event("response.content_part.added", {
            {"item_id", msg_item_id_}, {"output_index", resp_msg_output_index_},
            {"content_index", 0},
            {"part", {{"type", "output_text"}, {"text", ""}, {"annotations", json::array()}}}
        }));
    }
    if (resp_msg_open_ && !resp_msg_closed_) {
        out.push_back(format_responses_event("response.output_text.done", {
            {"item_id", msg_item_id_}, {"output_index", resp_msg_output_index_},
            {"content_index", 0}, {"text", resp_msg_item_text_},
            {"logprobs", json::array()}
        }));
        out.push_back(format_responses_event("response.content_part.done", {
            {"item_id", msg_item_id_}, {"output_index", resp_msg_output_index_},
            {"content_index", 0},
            {"part", {{"type", "output_text"}, {"text", resp_msg_item_text_},
                      {"annotations", json::array()}}}
        }));
        json done_item = {
            {"type", "message"}, {"id", msg_item_id_},
            {"status", "completed"}, {"role", "assistant"},
            {"content", json::array({{
                {"type", "output_text"}, {"text", resp_msg_item_text_},
                {"annotations", json::array()}
            }})}
        };
        out.push_back(format_responses_event("response.output_item.done", {
            {"output_index", resp_msg_output_index_},
            {"item", done_item}
        }));
        record_responses_item(resp_msg_output_index_, std::move(done_item));
        resp_msg_closed_ = true;
    }
}

// ─── Incremental tool-call streaming ────────────────────────────────────

namespace {

std::string json_escape_fragment(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b";  break;
        case '\f': out += "\\f";  break;
        case '\n': out += "\\n";  break;
        case '\r': out += "\\r";  break;
        case '\t': out += "\\t";  break;
        default:
            if (c < 0x20) {
                char hex[8];
                std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned int>(c));
                out += hex;
            } else {
                out += static_cast<char>(c);
            }
            break;
        }
    }
    return out;
}

std::string trim_ws_str(const std::string & s) {
    const char * ws = " \t\r\n";
    const size_t a = s.find_first_not_of(ws);
    if (a == std::string::npos) return {};
    const size_t b = s.find_last_not_of(ws);
    return s.substr(a, b - a + 1);
}

bool starts_at(const std::string & buf, size_t pos, const char * tok) {
    const size_t n = std::strlen(tok);
    return buf.size() >= pos + n && buf.compare(pos, n, tok) == 0;
}

bool starts_at(const std::string & buf, size_t pos, const std::string & tok) {
    return buf.size() >= pos + tok.size() && buf.compare(pos, tok.size(), tok) == 0;
}

bool is_proper_prefix_at(const std::string & buf, size_t pos, const char * tok) {
    const size_t rem = buf.size() - pos;
    const size_t n = std::strlen(tok);
    return rem > 0 && rem < n && buf.compare(pos, rem, tok, rem) == 0;
}

bool is_proper_prefix_at(const std::string & buf, size_t pos, const std::string & tok) {
    const size_t rem = buf.size() - pos;
    return rem > 0 && rem < tok.size() && tok.compare(0, rem, buf, pos, rem) == 0;
}

bool is_ident_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c == '-';
}

bool schema_is_pure_string(const json & props, const std::string & key) {
    if (!props.is_object() || !props.contains(key)) return false;
    const auto & cfg = props[key];
    if (!cfg.is_object()) return false;
    if (cfg.contains("anyOf") || cfg.contains("oneOf") || cfg.contains("allOf")) return false;
    if (cfg.contains("const") && !cfg["const"].is_string()) return false;
    if (cfg.contains("enum") && cfg["enum"].is_array()) {
        for (const auto & v : cfg["enum"]) {
            if (!v.is_string()) return false;
        }
    }
    if (!cfg.contains("type")) return true;
    const auto & t = cfg["type"];
    if (t.is_string()) {
        const std::string s = t.get<std::string>();
        return s == "string" || s == "str" || s == "enum" || s == "text";
    }
    return false;
}

// Match <｜DSML｜tag or <｜DSML｜ tag (or closing </｜DSML｜tag or </｜DSML｜ tag).
// Returns npos if not matched; sets `prefix_wait` if `buf` at `pos` could still
// become a match with more bytes.
size_t match_dsml_prefix(const std::string & buf, size_t pos, bool closing,
                         const char * tag, bool & prefix_wait) {
    static const char * kOpen = "<｜DSML｜";
    static const char * kClose = "</｜DSML｜";
    const char * pfx = closing ? kClose : kOpen;
    const size_t pfx_len = std::strlen(pfx);
    if (is_proper_prefix_at(buf, pos, pfx)) {
        prefix_wait = true;
        return std::string::npos;
    }
    if (!starts_at(buf, pos, pfx)) return std::string::npos;
    size_t cur = pos + pfx_len;
    if (cur == buf.size()) {
        prefix_wait = true;
        return std::string::npos;
    }
    if (buf[cur] == ' ') {
        ++cur;
        if (cur == buf.size()) {
            prefix_wait = true;
            return std::string::npos;
        }
    }
    if (is_proper_prefix_at(buf, cur, tag)) {
        prefix_wait = true;
        return std::string::npos;
    }
    if (!starts_at(buf, cur, tag)) return std::string::npos;
    return cur + std::strlen(tag);
}

// Match closing DSML tag `</｜DSML｜ ?TAG\s*>`. Returns end pos (past '>'), or npos.
size_t match_dsml_close_tag(const std::string & buf, size_t pos, const char * tag,
                            bool & prefix_wait) {
    size_t cur = match_dsml_prefix(buf, pos, true, tag, prefix_wait);
    if (cur == std::string::npos) return std::string::npos;
    while (cur < buf.size() && (buf[cur] == ' ' || buf[cur] == '\t' || buf[cur] == '\r' || buf[cur] == '\n')) {
        ++cur;
    }
    if (cur == buf.size()) {
        prefix_wait = true;
        return std::string::npos;
    }
    if (buf[cur] != '>') return std::string::npos;
    return cur + 1;
}

// Find closing '>' of an open XML tag starting at `pos` (after tag name),
// respecting single/double quoted attribute values.
size_t find_tag_gt(const std::string & buf, size_t pos) {
    char quote = 0;
    for (size_t i = pos; i < buf.size(); ++i) {
        const char c = buf[i];
        if (quote) {
            if (c == quote) quote = 0;
        } else {
            if (c == '"' || c == '\'') quote = c;
            else if (c == '>') return i;
        }
    }
    return std::string::npos;
}

void parse_dsml_attrs(const std::string & attrs, std::string & out_name,
                      std::string & out_string_attr) {
    out_name.clear();
    out_string_attr.clear();
    size_t i = 0;
    while (i < attrs.size()) {
        while (i < attrs.size() && (attrs[i] == ' ' || attrs[i] == '\t' || attrs[i] == '\r' || attrs[i] == '\n')) ++i;
        if (i >= attrs.size()) break;
        const size_t kstart = i;
        while (i < attrs.size() && attrs[i] != '=' && attrs[i] != ' ' && attrs[i] != '\t') ++i;
        const std::string k = attrs.substr(kstart, i - kstart);
        while (i < attrs.size() && (attrs[i] == ' ' || attrs[i] == '\t')) ++i;
        if (i >= attrs.size() || attrs[i] != '=') { ++i; continue; }
        ++i;
        while (i < attrs.size() && (attrs[i] == ' ' || attrs[i] == '\t')) ++i;
        if (i >= attrs.size()) break;
        std::string v;
        if (attrs[i] == '"' || attrs[i] == '\'') {
            const char q = attrs[i++];
            const size_t vstart = i;
            while (i < attrs.size() && attrs[i] != q) ++i;
            v = attrs.substr(vstart, i - vstart);
            if (i < attrs.size()) ++i;
        } else {
            const size_t vstart = i;
            while (i < attrs.size() && attrs[i] != ' ' && attrs[i] != '\t' && attrs[i] != '\r' && attrs[i] != '\n') ++i;
            v = attrs.substr(vstart, i - vstart);
        }
        if (k == "name" || k == "tool") out_name = v;
        else if (k == "string") out_string_attr = v;
    }
}

// Parse a JSON-wrapped header `{ "name": "TOOL", "args": {` up to the args '{'
// (or '}' for zero-arg Inkling 2 calls). Returns true on success; if more bytes
// are needed sets `need_more = true` and returns false; if unsupported/malformed
// sets `need_more = false` and returns false (triggering TOOL_BUFFER fallback).
bool parse_json_wrap_header(const std::string & buf, const json & tools,
                            bool allow_zero_arg, std::string & out_name,
                            size_t & out_args_open_pos,
                            size_t & out_zero_arg_end_pos,
                            bool & need_more) {
    out_args_open_pos = std::string::npos;
    out_zero_arg_end_pos = std::string::npos;
    need_more = false;
    size_t i = 0;
    auto skip_ws_idx = [&]() {
        while (i < buf.size() && (buf[i] == ' ' || buf[i] == '\t' || buf[i] == '\r' || buf[i] == '\n')) ++i;
    };
    auto read_json_str = [&](std::string & out) -> bool {
        if (i >= buf.size()) { need_more = true; return false; }
        if (buf[i] != '"') return false;
        size_t j = i + 1;
        while (j < buf.size()) {
            if (buf[j] == '\\') {
                if (j + 1 >= buf.size()) { need_more = true; return false; }
                j += 2;
                continue;
            }
            if (buf[j] == '"') {
                const json parsed = json::parse(buf.substr(i, j - i + 1), nullptr, false);
                if (parsed.is_discarded() || !parsed.is_string()) return false;
                out = parsed.get<std::string>();
                i = j + 1;
                return true;
            }
            ++j;
        }
        need_more = true;
        return false;
    };

    skip_ws_idx();
    if (i >= buf.size()) { need_more = true; return false; }
    if (buf[i] != '{') return false;
    ++i;
    skip_ws_idx();

    std::string k1;
    if (!read_json_str(k1)) return false;
    if (k1 != "name") return false;
    skip_ws_idx();
    if (i >= buf.size()) { need_more = true; return false; }
    if (buf[i] != ':') return false;
    ++i;
    skip_ws_idx();

    std::string name;
    if (!read_json_str(name)) return false;
    if (name.empty() || !is_tool_allowed(tools, name)) return false;
    out_name = std::move(name);

    skip_ws_idx();
    if (i >= buf.size()) { need_more = true; return false; }
    if (buf[i] == '}') {
        if (!allow_zero_arg) return false;
        out_zero_arg_end_pos = i + 1;
        return true;
    }
    if (buf[i] != ',') return false;
    ++i;
    skip_ws_idx();

    std::string k2;
    if (!read_json_str(k2)) return false;
    if (k2 != "args" && k2 != "arguments" && k2 != "parameters" &&
        k2 != "params" && k2 != "input") {
        return false;
    }
    skip_ws_idx();
    if (i >= buf.size()) { need_more = true; return false; }
    if (buf[i] != ':') return false;
    ++i;
    skip_ws_idx();
    if (i >= buf.size()) { need_more = true; return false; }
    if (buf[i] != '{') return false;
    out_args_open_pos = i;
    return true;
}

}  // namespace

void SseEmitter::emit_tool_call_start(std::vector<std::string> & out,
                                      const std::string & call_id,
                                      const std::string & name,
                                      int call_idx) {
    switch (format_) {
    case ApiFormat::OPENAI_CHAT:
        out.push_back(format_openai_delta({{"tool_calls", json::array({{
            {"index", call_idx},
            {"id", call_id},
            {"type", "function"},
            {"function", {{"name", name}, {"arguments", ""}}}
        }})}}));
        break;
    case ApiFormat::ANTHROPIC:
        if (!active_kind_.empty()) {
            out.push_back(sse_event("content_block_stop",
                json({{"type", "content_block_stop"}, {"index", block_index_}}).dump()));
            active_kind_.clear();
        }
        block_index_++;
        out.push_back(sse_event("content_block_start",
            json({{"type", "content_block_start"},
                  {"index", block_index_},
                  {"content_block", {
                      {"type", "tool_use"},
                      {"id", call_id},
                      {"name", name},
                      {"input", json::object()}
                  }}}).dump()));
        break;
    case ApiFormat::RESPONSES:
        close_responses_message(out);
        inc_resp_output_index_ = resp_output_index_++;
        out.push_back(format_responses_event("response.output_item.added", {
            {"output_index", inc_resp_output_index_},
            {"item", {
                {"type", "function_call"},
                {"id", call_id},
                {"status", "in_progress"},
                {"call_id", call_id},
                {"name", name},
                {"arguments", ""}
            }}
        }));
        break;
    default:
        break;
    }
}

void SseEmitter::emit_tool_call_arg_delta(std::vector<std::string> & out,
                                          const std::string & fragment,
                                          int call_idx) {
    if (fragment.empty()) return;
    inc_accumulated_args_ += fragment;
    switch (format_) {
    case ApiFormat::OPENAI_CHAT:
        out.push_back(format_openai_delta({{"tool_calls", json::array({{
            {"index", call_idx},
            {"function", {{"arguments", fragment}}}
        }})}}));
        break;
    case ApiFormat::ANTHROPIC:
        out.push_back(sse_event("content_block_delta",
            json({{"type", "content_block_delta"},
                  {"index", block_index_},
                  {"delta", {{"type", "input_json_delta"},
                             {"partial_json", fragment}}}}).dump()));
        break;
    case ApiFormat::RESPONSES:
        out.push_back(format_responses_event("response.function_call_arguments.delta", {
            {"item_id", inc_call_id_},
            {"output_index", inc_resp_output_index_},
            {"delta", fragment}
        }));
        break;
    default:
        break;
    }
}

void SseEmitter::emit_tool_call_end(std::vector<std::string> & out, bool completed) {
    switch (format_) {
    case ApiFormat::ANTHROPIC:
        out.push_back(sse_event("content_block_stop",
            json({{"type", "content_block_stop"}, {"index", block_index_}}).dump()));
        break;
    case ApiFormat::RESPONSES: {
        const char * status_str = completed ? "completed" : "incomplete";
        out.push_back(format_responses_event("response.function_call_arguments.done", {
            {"item_id", inc_call_id_},
            {"output_index", inc_resp_output_index_},
            {"arguments", inc_accumulated_args_},
            {"name", inc_call_name_}
        }));
        json item = {
            {"type", "function_call"},
            {"id", inc_call_id_},
            {"status", status_str},
            {"call_id", inc_call_id_},
            {"name", inc_call_name_},
            {"arguments", inc_accumulated_args_}
        };
        out.push_back(format_responses_event("response.output_item.done", {
            {"output_index", inc_resp_output_index_},
            {"item", item}
        }));
        record_responses_item(inc_resp_output_index_, std::move(item));
        break;
    }
    default:
        break;
    }
    if (completed) {
        tool_calls_.push_back({inc_call_id_, inc_call_name_, inc_accumulated_args_});
    } else {
        inc_truncated_call_ = true;
    }
}

void SseEmitter::fallback_to_tool_buffer() {
    inc_tool_active_ = false;
    inc_fmt_ = IncToolFormat::NONE;
    inc_state_ = IncToolState::HEADER;
    inc_buf_.clear();
}

bool SseEmitter::try_start_incremental_tool(std::vector<std::string> & /*out*/,
                                            const std::string & slice) {
    IncToolFormat fmt = IncToolFormat::NONE;
    bool qwen_wrapped = false;
    bool laguna_wrapped = false;
    std::string json_close_tag;
    bool json_zero_arg = false;
    size_t consume = 0;

    if (starts_at(slice, 0, "<tool_call>")) {
        fmt = IncToolFormat::QWEN;
        qwen_wrapped = true;
        consume = 11;
    } else if (starts_at(slice, 0, "<function=")) {
        fmt = IncToolFormat::QWEN;
        qwen_wrapped = false;
        consume = 10;
    } else if (starts_at(slice, 0, "<｜DSML｜")) {
        fmt = IncToolFormat::DSML;
        consume = 0;
    } else if (starts_at(slice, 0, "<|content_invoke_tool_json|>")) {
        fmt = IncToolFormat::JSON_WRAP;
        json_close_tag = "<|end_message|>";
        json_zero_arg = true;
        consume = 28;
    } else if (starts_at(slice, 0, "<tool_code>")) {
        fmt = IncToolFormat::JSON_WRAP;
        json_close_tag = "</tool_code>";
        consume = 11;
    } else if (starts_at(slice, 0, "<function_call>")) {
        fmt = IncToolFormat::JSON_WRAP;
        json_close_tag = "</function_call>";
        consume = 15;
    } else if (starts_at(slice, 0, "<function>")) {
        fmt = IncToolFormat::JSON_WRAP;
        json_close_tag = "</function>";
        consume = 10;
    } else {
        size_t i = 0;
        while (i < slice.size() && is_ident_char(slice[i])) ++i;
        if (i > 0 && starts_at(slice, i, "<arg_key>")) {
            fmt = IncToolFormat::LAGUNA;
            laguna_wrapped = false;
            consume = 0;
        }
    }

    if (fmt == IncToolFormat::NONE) return false;

    inc_tool_active_ = true;
    inc_fmt_ = fmt;
    inc_state_ = IncToolState::HEADER;
    inc_buf_ = slice.substr(consume);
    tool_buffer_ = slice;
    inc_call_started_ = false;
    inc_param_count_ = 0;
    inc_qwen_wrapped_ = qwen_wrapped;
    inc_qwen_saw_fn_tag_ = (fmt == IncToolFormat::QWEN && !qwen_wrapped);
    inc_qwen_lead_nl_ = 0;
    inc_laguna_wrapped_ = laguna_wrapped;
    inc_trim_ws_ = (fmt == IncToolFormat::LAGUNA);
    inc_laguna_lead_ws_ = false;
    inc_laguna_ws_hold_.clear();
    inc_dsml_str_attr_.clear();
    inc_json_close_tag_ = std::move(json_close_tag);
    inc_json_allow_zero_arg_ = json_zero_arg;
    inc_json_brace_depth_ = 0;
    inc_json_in_str_ = false;
    inc_json_escape_ = false;
    inc_json_outer_closed_ = false;
    inc_json_outer_depth_ = 0;
    inc_json_outer_in_str_ = false;
    inc_json_outer_escape_ = false;
    inc_json_outer_tail_.clear();
    inc_param_buf_.clear();
    inc_pending_tail_.clear();
    inc_lookahead_ws_.clear();
    inc_qhold_tail_.clear();
    inc_qhold_close_.clear();
    inc_qhold_ws_.clear();
    inc_qhold_scan_ = 0;
    inc_quote_depth_ = 0;
    inc_quote_tc_depth_ = 0;
    inc_scan_pos_ = 0;
    inc_skipping_undeclared_ = false;
    return true;
}

void SseEmitter::run_incremental_tool(std::vector<std::string> & out, bool at_eof) {
    auto skip_buf_ws = [&]() {
        const size_t n = inc_buf_.find_first_not_of(" \t\r\n");
        if (n == std::string::npos) inc_buf_.clear();
        else if (n > 0) inc_buf_.erase(0, n);
    };
    auto param_prefix = [&]() {
        const std::string escaped = json_escape_fragment(inc_param_key_);
        return inc_param_count_ == 0
            ? ("{\"" + escaped + "\":")
            : (",\"" + escaped + "\":");
    };
    auto emit_param_bytes = [&](const std::string & raw_bytes) {
        if (inc_skipping_undeclared_) return;
        std::string clean;
        if (inc_trim_ws_) {
            clean.reserve(raw_bytes.size() + inc_laguna_ws_hold_.size());
            for (char c : raw_bytes) {
                const bool ws = (c == ' ' || c == '\t' || c == '\r' || c == '\n');
                if (inc_laguna_lead_ws_) {
                    if (!ws) {
                        inc_laguna_lead_ws_ = false;
                        clean += c;
                    }
                } else if (ws) {
                    inc_laguna_ws_hold_ += c;
                } else {
                    if (!inc_laguna_ws_hold_.empty()) {
                        clean += inc_laguna_ws_hold_;
                        inc_laguna_ws_hold_.clear();
                    }
                    clean += c;
                }
            }
        } else {
            clean = raw_bytes;
        }
        if (clean.empty()) return;
        if (inc_param_prefix_pending_) {
            inc_param_buf_ += clean;
            if (std::string("null").rfind(inc_param_buf_, 0) != 0) {
                emit_tool_call_arg_delta(out, param_prefix() + "\"", inc_call_idx_);
                inc_param_count_++;
                inc_param_prefix_pending_ = false;
                inc_param_is_str_ = true;
                emit_tool_call_arg_delta(out, json_escape_fragment(inc_param_buf_), inc_call_idx_);
                inc_param_buf_.clear();
            }
        } else if (inc_param_is_str_) {
            emit_tool_call_arg_delta(out, json_escape_fragment(clean), inc_call_idx_);
        } else {
            inc_param_buf_ += clean;
        }
    };
    auto finalize_param = [&]() {
        if (inc_param_prefix_pending_) {
            const json v = (inc_param_buf_ == "null") ? json(nullptr) : json(inc_param_buf_);
            emit_tool_call_arg_delta(out, param_prefix() + v.dump(), inc_call_idx_);
            inc_param_count_++;
            inc_param_prefix_pending_ = false;
            inc_param_buf_.clear();
        } else if (inc_param_is_str_) {
            emit_tool_call_arg_delta(out, "\"", inc_call_idx_);
        } else {
            const json props = tool_parameter_properties(tools_, inc_call_name_);
            std::string coerced_dump;
            if (inc_fmt_ == IncToolFormat::DSML && inc_dsml_str_attr_ == "false") {
                const json parsed = json::parse(inc_param_buf_, nullptr, false);
                coerced_dump = (!parsed.is_discarded()
                    ? parsed
                    : coerce_tool_param_value(trim_ws_str(inc_param_buf_), inc_param_key_, props, false)).dump();
            } else if (inc_fmt_ == IncToolFormat::QWEN) {
                const bool py_lit = chat_codec_ &&
                                    chat_codec_->id().rfind("qwen3.5", 0) == 0;
                coerced_dump = qwen_parameter_value(inc_param_buf_, props, inc_param_key_, py_lit).dump();
            } else {
                coerced_dump = coerce_tool_param_value(inc_param_buf_, inc_param_key_, props, false).dump();
            }
            emit_tool_call_arg_delta(out, param_prefix() + coerced_dump, inc_call_idx_);
            inc_param_count_++;
            inc_param_buf_.clear();
        }
        inc_laguna_ws_hold_.clear();
        inc_laguna_lead_ws_ = false;
        inc_trim_ws_ = (inc_fmt_ == IncToolFormat::LAGUNA);
        inc_qwen_lead_nl_ = 0;
        inc_quote_depth_ = 0;
        inc_quote_tc_depth_ = 0;
        inc_scan_pos_ = 0;
    };

    while (inc_tool_active_) {
        if (inc_state_ == IncToolState::HEADER) {
            if (inc_fmt_ == IncToolFormat::QWEN) {
                if (inc_qwen_wrapped_ && !inc_qwen_saw_fn_tag_) {
                    skip_buf_ws();
                    if (inc_buf_.empty()) break;
                    if (is_proper_prefix_at(inc_buf_, 0, "<function=")) break;
                    if (starts_at(inc_buf_, 0, "<function=")) {
                        inc_buf_.erase(0, 10);
                        inc_qwen_saw_fn_tag_ = true;
                        // Now read NAME> below (keep inc_qwen_wrapped_ = true for closing </tool_call>).
                    } else if (inc_buf_[0] == '<' || inc_buf_[0] == '{') {
                        fallback_to_tool_buffer();
                        return;
                    } else {
                        // Candidate Laguna wrapped: NAME<arg_key> or NAME</tool_call>
                        const size_t lt = inc_buf_.find('<');
                        if (lt == std::string::npos) {
                            if (inc_buf_.size() > 128) { fallback_to_tool_buffer(); }
                            return;
                        }
                        if (is_proper_prefix_at(inc_buf_, lt, "<arg_key>") ||
                            is_proper_prefix_at(inc_buf_, lt, "</tool_call>")) {
                            return;
                        }
                        if (starts_at(inc_buf_, lt, "<arg_key>") ||
                            starts_at(inc_buf_, lt, "</tool_call>")) {
                            const std::string name = trim_ws_str(inc_buf_.substr(0, lt));
                            if (name.empty() || !is_tool_allowed(tools_, name)) {
                                fallback_to_tool_buffer();
                                return;
                            }
                            inc_fmt_ = IncToolFormat::LAGUNA;
                            inc_laguna_wrapped_ = true;
                            inc_trim_ws_ = true;
                            inc_call_id_ = new_tool_call_id();
                            inc_call_name_ = name;
                            inc_accumulated_args_.clear();
                            inc_call_started_ = true;
                            inc_any_call_started_ = true;
                            tool_buffer_.clear();
                            emit_tool_call_start(out, inc_call_id_, inc_call_name_, inc_call_idx_);
                            if (starts_at(inc_buf_, lt, "</tool_call>")) {
                                inc_buf_.erase(0, lt + 12);
                                emit_tool_call_arg_delta(out, "{}", inc_call_idx_);
                                emit_tool_call_end(out, true);
                                inc_call_started_ = false;
                                inc_call_idx_++;
                                inc_state_ = IncToolState::AFTER_CALL;
                            } else {
                                inc_buf_.erase(0, lt);
                                inc_state_ = IncToolState::PARAM_SEEK;
                            }
                            continue;
                        }
                        fallback_to_tool_buffer();
                        return;
                    }
                }
                // Read NAME> after "<function="
                const size_t gt = inc_buf_.find('>');
                const size_t bad = inc_buf_.find_first_of("(\n\r<");
                if (bad != std::string::npos && (gt == std::string::npos || bad < gt)) {
                    fallback_to_tool_buffer();
                    return;
                }
                if (gt == std::string::npos) {
                    if (inc_buf_.size() > 128) fallback_to_tool_buffer();
                    return;
                }
                const std::string name = trim_ws_str(inc_buf_.substr(0, gt));
                if (name.empty() || !is_tool_allowed(tools_, name)) {
                    fallback_to_tool_buffer();
                    return;
                }
                inc_buf_.erase(0, gt + 1);
                inc_call_id_ = new_tool_call_id();
                inc_call_name_ = name;
                inc_accumulated_args_.clear();
                inc_call_started_ = true;
                inc_any_call_started_ = true;
                tool_buffer_.clear();
                emit_tool_call_start(out, inc_call_id_, inc_call_name_, inc_call_idx_);
                inc_state_ = IncToolState::PARAM_SEEK;
                continue;
            } else if (inc_fmt_ == IncToolFormat::LAGUNA) {
                // Stripped Laguna: NAME<arg_key>...
                const size_t kpos = inc_buf_.find("<arg_key>");
                if (kpos == std::string::npos) { fallback_to_tool_buffer(); return; }
                const std::string name = trim_ws_str(inc_buf_.substr(0, kpos));
                if (name.empty() || !is_tool_allowed(tools_, name)) {
                    fallback_to_tool_buffer();
                    return;
                }
                inc_buf_.erase(0, kpos);
                inc_call_id_ = new_tool_call_id();
                inc_call_name_ = name;
                inc_accumulated_args_.clear();
                inc_call_started_ = true;
                inc_any_call_started_ = true;
                tool_buffer_.clear();
                emit_tool_call_start(out, inc_call_id_, inc_call_name_, inc_call_idx_);
                inc_state_ = IncToolState::PARAM_SEEK;
                continue;
            } else if (inc_fmt_ == IncToolFormat::DSML) {
                skip_buf_ws();
                if (inc_buf_.empty()) return;
                bool wait1 = false, wait2 = false;
                size_t e1 = match_dsml_prefix(inc_buf_, 0, false, "tool_calls>", wait1);
                size_t e2 = match_dsml_prefix(inc_buf_, 0, false, "calls>", wait2);
                if (e1 != std::string::npos) {
                    inc_buf_.erase(0, e1);
                    inc_state_ = IncToolState::DSML_INVOKE_SEEK;
                    continue;
                }
                if (e2 != std::string::npos) {
                    inc_buf_.erase(0, e2);
                    inc_state_ = IncToolState::DSML_INVOKE_SEEK;
                    continue;
                }
                if (wait1 || wait2) return;
                fallback_to_tool_buffer();
                return;
            } else if (inc_fmt_ == IncToolFormat::JSON_WRAP) {
                std::string name;
                size_t args_open = std::string::npos;
                size_t zero_end = std::string::npos;
                bool need_more = false;
                if (!parse_json_wrap_header(inc_buf_, tools_, inc_json_allow_zero_arg_,
                                            name, args_open, zero_end, need_more)) {
                    if (need_more && inc_buf_.size() <= 512) return;
                    fallback_to_tool_buffer();
                    return;
                }
                inc_call_id_ = new_tool_call_id();
                inc_call_name_ = std::move(name);
                inc_accumulated_args_.clear();
                inc_call_started_ = true;
                inc_any_call_started_ = true;
                tool_buffer_.clear();
                emit_tool_call_start(out, inc_call_id_, inc_call_name_, inc_call_idx_);
                if (zero_end != std::string::npos) {
                    inc_buf_.erase(0, zero_end);
                    emit_tool_call_arg_delta(out, "{}", inc_call_idx_);
                    inc_json_outer_closed_ = true;
                    inc_state_ = IncToolState::JSON_AFTER_ARGS;
                } else {
                    inc_buf_.erase(0, args_open + 1);
                    emit_tool_call_arg_delta(out, "{", inc_call_idx_);
                    inc_json_brace_depth_ = 1;
                    inc_json_in_str_ = false;
                    inc_json_escape_ = false;
                    inc_json_outer_closed_ = false;
                    inc_state_ = IncToolState::JSON_STREAM_ARGS;
                }
                continue;
            }
        } else if (inc_state_ == IncToolState::DSML_INVOKE_SEEK) {
            skip_buf_ws();
            if (inc_buf_.empty()) return;
            bool w_tc = false, w_c = false, w_inv = false;
            size_t e_tc = match_dsml_close_tag(inc_buf_, 0, "tool_calls", w_tc);
            size_t e_c  = match_dsml_close_tag(inc_buf_, 0, "calls", w_c);
            if (e_tc != std::string::npos || e_c != std::string::npos) {
                inc_buf_.erase(0, e_tc != std::string::npos ? e_tc : e_c);
                inc_state_ = IncToolState::AFTER_CALL;
                continue;
            }
            size_t inv_after = match_dsml_prefix(inc_buf_, 0, false, "invoke", w_inv);
            if (inv_after != std::string::npos && inv_after < inc_buf_.size() &&
                (inc_buf_[inv_after] == ' ' || inc_buf_[inv_after] == '\t' || inc_buf_[inv_after] == '>')) {
                const size_t gt = find_tag_gt(inc_buf_, inv_after);
                if (gt == std::string::npos) return;
                std::string name, dummy;
                parse_dsml_attrs(inc_buf_.substr(inv_after, gt - inv_after), name, dummy);
                // Always start a fresh wrapped fallback buffer for each uncommitted
                // invoke so a JSON-bodied second call after a streamed first call
                // retains the outer <｜DSML｜tool_calls> wrapper.
                tool_buffer_ = "<｜DSML｜tool_calls>\n" + inc_buf_;
                inc_buf_.erase(0, gt + 1);
                if (name.empty() || !is_tool_allowed(tools_, name)) {
                    if (!inc_any_call_started_) {
                        fallback_to_tool_buffer();
                        return;
                    }
                    inc_skipping_undeclared_ = true;
                    inc_state_ = IncToolState::PARAM_SEEK;
                    continue;
                }
                // Defer emit_tool_call_start until the first parameter or invoke
                // close so JSON-bodied <｜DSML｜invoke name="...">{...}</｜DSML｜invoke>
                // can fall back cleanly to TOOL_BUFFER.
                inc_skipping_undeclared_ = false;
                inc_call_name_ = std::move(name);
                inc_accumulated_args_.clear();
                inc_param_count_ = 0;
                inc_state_ = IncToolState::PARAM_SEEK;
                continue;
            }
            if (w_tc || w_c || w_inv ||
                (inv_after != std::string::npos && inv_after == inc_buf_.size())) {
                return;
            }
            if (!inc_any_call_started_) {
                fallback_to_tool_buffer();
            }
            return;
        } else if (inc_state_ == IncToolState::PARAM_SEEK) {
            skip_buf_ws();
            if (inc_buf_.empty()) {
                if (at_eof && inc_fmt_ == IncToolFormat::LAGUNA && !inc_laguna_wrapped_ &&
                    inc_call_started_) {
                    emit_tool_call_arg_delta(out, inc_param_count_ == 0 ? "{}" : "}", inc_call_idx_);
                    emit_tool_call_end(out, true);
                    inc_call_started_ = false;
                    inc_call_idx_++;
                    inc_state_ = IncToolState::AFTER_CALL;
                    continue;
                }
                return;
            }
            if (inc_fmt_ == IncToolFormat::QWEN) {
                if (is_proper_prefix_at(inc_buf_, 0, "</function>") ||
                    is_proper_prefix_at(inc_buf_, 0, "<parameter=") ||
                    (inc_qwen_wrapped_ && is_proper_prefix_at(inc_buf_, 0, "</tool_call>"))) {
                    return;
                }
                if (starts_at(inc_buf_, 0, "</function>") ||
                    (inc_qwen_wrapped_ && starts_at(inc_buf_, 0, "</tool_call>"))) {
                    if (starts_at(inc_buf_, 0, "</function>")) {
                        inc_buf_.erase(0, 11);
                    }
                    emit_tool_call_arg_delta(out, inc_param_count_ == 0 ? "{}" : "}", inc_call_idx_);
                    emit_tool_call_end(out, true);
                    inc_call_started_ = false;
                    inc_call_idx_++;
                    inc_state_ = IncToolState::AFTER_CALL;
                    continue;
                }
                if (starts_at(inc_buf_, 0, "<parameter=")) {
                    const size_t gt = inc_buf_.find('>', 11);
                    if (gt == std::string::npos) return;
                    inc_param_key_ = trim_ws_str(inc_buf_.substr(11, gt - 11));
                    inc_buf_.erase(0, gt + 1);
                    inc_qwen_lead_nl_ = 1;
                    inc_quote_depth_ = 0;
                    inc_quote_tc_depth_ = 0;
                    inc_scan_pos_ = 0;
                    inc_param_buf_.clear();
                    const json props = tool_parameter_properties(tools_, inc_call_name_);
                    if (qwen_schema_guarantees_string(props, inc_param_key_)) {
                        inc_param_is_str_ = true;
                        inc_param_prefix_pending_ = false;
                        emit_tool_call_arg_delta(out, param_prefix() + "\"", inc_call_idx_);
                        inc_param_count_++;
                        inc_state_ = IncToolState::PARAM_STR;
                    } else if (!props.contains(inc_param_key_)) {
                        inc_param_is_str_ = false;
                        inc_param_prefix_pending_ = true;
                        inc_state_ = IncToolState::PARAM_STR;
                    } else {
                        inc_param_is_str_ = false;
                        inc_param_prefix_pending_ = false;
                        inc_state_ = IncToolState::PARAM_NONSTR;
                    }
                    continue;
                }
                return;
            } else if (inc_fmt_ == IncToolFormat::DSML) {
                auto ensure_dsml_call_started = [&]() {
                    if (inc_skipping_undeclared_ || inc_call_started_) return;
                    inc_call_id_ = new_tool_call_id();
                    inc_accumulated_args_.clear();
                    inc_param_count_ = 0;
                    inc_call_started_ = true;
                    inc_any_call_started_ = true;
                    tool_buffer_.clear();
                    emit_tool_call_start(out, inc_call_id_, inc_call_name_, inc_call_idx_);
                };
                bool w_ic = false, w_tc = false, w_c = false, w_inv = false, w_p1 = false, w_p2 = false;
                size_t e_ic = match_dsml_close_tag(inc_buf_, 0, "invoke", w_ic);
                if (e_ic != std::string::npos) {
                    inc_buf_.erase(0, e_ic);
                    if (!inc_skipping_undeclared_) {
                        ensure_dsml_call_started();
                        emit_tool_call_arg_delta(out, inc_param_count_ == 0 ? "{}" : "}", inc_call_idx_);
                        emit_tool_call_end(out, true);
                        inc_call_started_ = false;
                        inc_call_idx_++;
                    }
                    inc_skipping_undeclared_ = false;
                    inc_state_ = IncToolState::DSML_INVOKE_SEEK;
                    continue;
                }
                size_t e_tc = match_dsml_close_tag(inc_buf_, 0, "tool_calls", w_tc);
                size_t e_c  = match_dsml_close_tag(inc_buf_, 0, "calls", w_c);
                size_t a_inv = match_dsml_prefix(inc_buf_, 0, false, "invoke", w_inv);
                if (e_tc != std::string::npos || e_c != std::string::npos ||
                    (a_inv != std::string::npos && a_inv < inc_buf_.size() &&
                     (inc_buf_[a_inv] == ' ' || inc_buf_[a_inv] == '\t' || inc_buf_[a_inv] == '>'))) {
                    if (!inc_skipping_undeclared_) {
                        ensure_dsml_call_started();
                        emit_tool_call_arg_delta(out, inc_param_count_ == 0 ? "{}" : "}", inc_call_idx_);
                        emit_tool_call_end(out, true);
                        inc_call_started_ = false;
                        inc_call_idx_++;
                    }
                    inc_skipping_undeclared_ = false;
                    inc_state_ = IncToolState::DSML_INVOKE_SEEK;
                    continue;
                }
                size_t p_after = match_dsml_prefix(inc_buf_, 0, false, "parameter", w_p1);
                if (p_after == std::string::npos) {
                    p_after = match_dsml_prefix(inc_buf_, 0, false, "param", w_p2);
                }
                if (p_after != std::string::npos && p_after < inc_buf_.size() &&
                    (inc_buf_[p_after] == ' ' || inc_buf_[p_after] == '\t' || inc_buf_[p_after] == '>')) {
                    const size_t gt = find_tag_gt(inc_buf_, p_after);
                    if (gt == std::string::npos) return;
                    std::string key, str_attr;
                    parse_dsml_attrs(inc_buf_.substr(p_after, gt - p_after), key, str_attr);
                    inc_buf_.erase(0, gt + 1);
                    if (inc_skipping_undeclared_) {
                        // Consume until invoke close.
                        inc_param_key_ = key;
                        inc_dsml_str_attr_ = "false";
                        inc_param_is_str_ = false;
                        inc_param_prefix_pending_ = false;
                        inc_trim_ws_ = false;
                        inc_laguna_lead_ws_ = false;
                        inc_laguna_ws_hold_.clear();
                        inc_param_buf_.clear();
                        inc_quote_depth_ = 0;
                        inc_quote_tc_depth_ = 0;
                        inc_scan_pos_ = 0;
                        inc_state_ = IncToolState::PARAM_NONSTR;
                        continue;
                    }
                    ensure_dsml_call_started();
                    inc_param_key_ = std::move(key);
                    inc_dsml_str_attr_ = std::move(str_attr);
                    inc_quote_depth_ = 0;
                    inc_quote_tc_depth_ = 0;
                    inc_scan_pos_ = 0;
                    inc_param_buf_.clear();
                    inc_laguna_ws_hold_.clear();
                    if (inc_dsml_str_attr_ == "true") {
                        inc_trim_ws_ = false;
                        inc_laguna_lead_ws_ = false;
                        inc_param_is_str_ = true;
                        inc_param_prefix_pending_ = false;
                        emit_tool_call_arg_delta(out, param_prefix() + "\"", inc_call_idx_);
                        inc_param_count_++;
                        inc_state_ = IncToolState::PARAM_STR;
                    } else if (inc_dsml_str_attr_ == "false") {
                        inc_trim_ws_ = false;
                        inc_laguna_lead_ws_ = false;
                        inc_param_is_str_ = false;
                        inc_param_prefix_pending_ = false;
                        inc_state_ = IncToolState::PARAM_NONSTR;
                    } else {
                        inc_trim_ws_ = true;
                        inc_laguna_lead_ws_ = true;
                        const json props = tool_parameter_properties(tools_, inc_call_name_);
                        if (schema_is_pure_string(props, inc_param_key_)) {
                            inc_param_is_str_ = true;
                            inc_param_prefix_pending_ = false;
                            emit_tool_call_arg_delta(out, param_prefix() + "\"", inc_call_idx_);
                            inc_param_count_++;
                            inc_state_ = IncToolState::PARAM_STR;
                        } else {
                            inc_param_is_str_ = false;
                            inc_param_prefix_pending_ = !props.contains(inc_param_key_);
                            inc_state_ = inc_param_prefix_pending_ ? IncToolState::PARAM_STR
                                                                   : IncToolState::PARAM_NONSTR;
                        }
                    }
                    continue;
                }
                if (w_ic || w_tc || w_c || w_inv || w_p1 || w_p2 ||
                    a_inv == inc_buf_.size() || p_after == inc_buf_.size()) {
                    return;
                }
                if (!inc_skipping_undeclared_ && !inc_call_started_) {
                    // Non-parameter body (e.g. JSON object {...}) inside <｜DSML｜invoke>.
                    fallback_to_tool_buffer();
                    return;
                }
                return;
            } else if (inc_fmt_ == IncToolFormat::LAGUNA) {
                if (inc_laguna_wrapped_ && is_proper_prefix_at(inc_buf_, 0, "</tool_call>")) return;
                if (is_proper_prefix_at(inc_buf_, 0, "<arg_key>")) return;
                if (inc_laguna_wrapped_ && starts_at(inc_buf_, 0, "</tool_call>")) {
                    inc_buf_.erase(0, 12);
                    emit_tool_call_arg_delta(out, inc_param_count_ == 0 ? "{}" : "}", inc_call_idx_);
                    emit_tool_call_end(out, true);
                    inc_call_started_ = false;
                    inc_call_idx_++;
                    inc_state_ = IncToolState::AFTER_CALL;
                    continue;
                }
                if (starts_at(inc_buf_, 0, "<arg_key>")) {
                    const size_t kend = inc_buf_.find("</arg_key>", 9);
                    if (kend == std::string::npos) return;
                    const size_t vpos = inc_buf_.find("<arg_value>", kend + 10);
                    if (vpos == std::string::npos) return;
                    inc_param_key_ = trim_ws_str(inc_buf_.substr(9, kend - 9));
                    inc_buf_.erase(0, vpos + 11);
                    inc_laguna_lead_ws_ = true;
                    inc_laguna_ws_hold_.clear();
                    inc_quote_depth_ = 0;
                    inc_quote_tc_depth_ = 0;
                    inc_scan_pos_ = 0;
                    inc_param_buf_.clear();
                    const json props = tool_parameter_properties(tools_, inc_call_name_);
                    if (qwen_schema_guarantees_string(props, inc_param_key_)) {
                        inc_param_is_str_ = true;
                        inc_param_prefix_pending_ = false;
                        emit_tool_call_arg_delta(out, param_prefix() + "\"", inc_call_idx_);
                        inc_param_count_++;
                        inc_state_ = IncToolState::PARAM_STR;
                    } else if (!props.contains(inc_param_key_)) {
                        inc_param_is_str_ = false;
                        inc_param_prefix_pending_ = true;
                        inc_state_ = IncToolState::PARAM_STR;
                    } else {
                        inc_param_is_str_ = false;
                        inc_param_prefix_pending_ = false;
                        inc_state_ = IncToolState::PARAM_NONSTR;
                    }
                    continue;
                }
                if (!inc_laguna_wrapped_) {
                    // Stripped Laguna call ended (next call or prose).
                    emit_tool_call_arg_delta(out, inc_param_count_ == 0 ? "{}" : "}", inc_call_idx_);
                    emit_tool_call_end(out, true);
                    inc_call_started_ = false;
                    inc_call_idx_++;
                    inc_state_ = IncToolState::AFTER_CALL;
                    continue;
                }
                return;
            }
        } else if (inc_state_ == IncToolState::PARAM_STR ||
                   inc_state_ == IncToolState::PARAM_NONSTR) {
            if (inc_fmt_ == IncToolFormat::QWEN) {
                while (inc_qwen_lead_nl_ > 0 && !inc_buf_.empty()) {
                    if (inc_qwen_lead_nl_ == 1) {
                        if (inc_buf_[0] == '\n') { inc_buf_.erase(0, 1); inc_qwen_lead_nl_ = 0; }
                        else if (inc_buf_[0] == '\r') { inc_buf_.erase(0, 1); inc_qwen_lead_nl_ = 2; }
                        else { inc_qwen_lead_nl_ = 0; }
                    } else {
                        if (inc_buf_[0] == '\n') { inc_buf_.erase(0, 1); inc_qwen_lead_nl_ = 0; }
                        else { inc_buf_.insert(inc_buf_.begin(), '\r'); inc_qwen_lead_nl_ = 0; }
                    }
                }
                if (inc_qwen_lead_nl_ > 0) return;
            }

            size_t close_pos = std::string::npos;
            size_t close_len = 0;
            size_t hold = 14;
            if (inc_fmt_ == IncToolFormat::QWEN) {
                close_pos = inc_buf_.find("</parameter>", inc_scan_pos_);
                close_len = 12;
                hold = 14;
            } else if (inc_fmt_ == IncToolFormat::LAGUNA) {
                close_pos = inc_buf_.find("</arg_value>", inc_scan_pos_);
                close_len = 12;
                hold = 12;
            } else {
                // DSML close tag: </｜DSML｜ ?(parameter|param)\s*>
                hold = 24;
                for (size_t p = inc_scan_pos_; p < inc_buf_.size(); ++p) {
                    if (inc_buf_[p] != '<') continue;
                    bool w1 = false, w2 = false;
                    size_t e1 = match_dsml_close_tag(inc_buf_, p, "parameter", w1);
                    size_t e2 = match_dsml_close_tag(inc_buf_, p, "param", w2);
                    if (e1 != std::string::npos) { close_pos = p; close_len = e1 - p; break; }
                    if (e2 != std::string::npos) { close_pos = p; close_len = e2 - p; break; }
                    if (w1 || w2) {
                        // Wait before scanning past partial close tag.
                        hold = std::max(hold, inc_buf_.size() - p);
                        break;
                    }
                }
            }

            const size_t safe_limit = (close_pos != std::string::npos)
                ? close_pos
                : (inc_buf_.size() > hold ? utf8_safe_len(inc_buf_, inc_buf_.size() - hold) : 0);

            // Track quoted call depth across [inc_scan_pos_, safe_limit).
            while (inc_scan_pos_ < safe_limit) {
                if (inc_buf_[inc_scan_pos_] == '<') {
                    if (inc_fmt_ == IncToolFormat::QWEN) {
                        if (starts_at(inc_buf_, inc_scan_pos_, "<function=")) ++inc_quote_depth_;
                        else if (starts_at(inc_buf_, inc_scan_pos_, "</function>")) --inc_quote_depth_;
                        else if (starts_at(inc_buf_, inc_scan_pos_, "<tool_call>")) ++inc_quote_tc_depth_;
                        else if (starts_at(inc_buf_, inc_scan_pos_, "</tool_call>")) --inc_quote_tc_depth_;
                    } else if (inc_fmt_ == IncToolFormat::LAGUNA) {
                        if (starts_at(inc_buf_, inc_scan_pos_, "<tool_call>")) ++inc_quote_depth_;
                        else if (starts_at(inc_buf_, inc_scan_pos_, "</tool_call>")) --inc_quote_depth_;
                    } else {
                        bool w_o = false, w_c = false;
                        size_t eo = match_dsml_prefix(inc_buf_, inc_scan_pos_, false, "invoke", w_o);
                        size_t ec = match_dsml_close_tag(inc_buf_, inc_scan_pos_, "invoke", w_c);
                        if (eo != std::string::npos && eo < inc_buf_.size() &&
                            (inc_buf_[eo] == ' ' || inc_buf_[eo] == '\t' || inc_buf_[eo] == '>')) {
                            ++inc_quote_depth_;
                        } else if (ec != std::string::npos) {
                            --inc_quote_depth_;
                        }
                    }
                }
                ++inc_scan_pos_;
            }

            if (close_pos != std::string::npos) {
                inc_pending_tail_ = inc_buf_.substr(0, close_pos);
                inc_json_close_tag_ = inc_buf_.substr(close_pos, close_len);
                inc_buf_.erase(0, close_pos + close_len);
                inc_scan_pos_ = 0;
                inc_lookahead_ws_.clear();
                inc_state_ = IncToolState::PARAM_LOOKAHEAD;
                continue;
            }

            if (safe_limit > 0) {
                emit_param_bytes(inc_buf_.substr(0, safe_limit));
                inc_buf_.erase(0, safe_limit);
                inc_scan_pos_ = 0;
            }
            return;
        } else if (inc_state_ == IncToolState::PARAM_LOOKAHEAD) {
            while (!inc_buf_.empty() && (inc_buf_[0] == ' ' || inc_buf_[0] == '\t' ||
                                         inc_buf_[0] == '\r' || inc_buf_[0] == '\n')) {
                inc_lookahead_ws_ += inc_buf_[0];
                inc_buf_.erase(0, 1);
            }
            if (inc_buf_.empty()) {
                if (at_eof && inc_fmt_ == IncToolFormat::LAGUNA && !inc_laguna_wrapped_) {
                    // Stripped Laguna at EOF: parameter close is confirmed.
                    if (!inc_skipping_undeclared_) {
                        emit_param_bytes(inc_pending_tail_);
                        finalize_param();
                    }
                    inc_pending_tail_.clear();
                    inc_lookahead_ws_.clear();
                    inc_state_ = IncToolState::PARAM_SEEK;
                    continue;
                }
                return;
            }

            bool wait_more = false;
            bool is_valid_successor = false;
            if (inc_fmt_ == IncToolFormat::QWEN) {
                if (is_proper_prefix_at(inc_buf_, 0, "<parameter=") ||
                    is_proper_prefix_at(inc_buf_, 0, "</function>") ||
                    (inc_qwen_wrapped_ && is_proper_prefix_at(inc_buf_, 0, "</tool_call>"))) {
                    wait_more = true;
                } else if (starts_at(inc_buf_, 0, "<parameter=") ||
                           (inc_qwen_wrapped_ && starts_at(inc_buf_, 0, "</tool_call>"))) {
                    is_valid_successor = true;
                } else if (starts_at(inc_buf_, 0, "</function>")) {
                    if (!inc_qwen_wrapped_) {
                        is_valid_successor = true;
                    } else {
                        // In wrapped <tool_call><function=...> calls, confirm that
                        // </function> is followed by </tool_call> or <function=
                        // (or EOF) so literal "</parameter></function> prose"
                        // inside a string value is not cut short.
                        size_t after_fn = 11;
                        while (after_fn < inc_buf_.size() &&
                               (inc_buf_[after_fn] == ' ' || inc_buf_[after_fn] == '\t' ||
                                inc_buf_[after_fn] == '\r' || inc_buf_[after_fn] == '\n')) {
                            ++after_fn;
                        }
                        if (after_fn == inc_buf_.size()) {
                            wait_more = !at_eof;
                            if (at_eof) is_valid_successor = true;
                        } else if (is_proper_prefix_at(inc_buf_, after_fn, "</tool_call>") ||
                                   is_proper_prefix_at(inc_buf_, after_fn, "<function=")) {
                            wait_more = !at_eof;
                            if (at_eof) is_valid_successor = true;
                        } else if (starts_at(inc_buf_, after_fn, "</tool_call>") ||
                                   starts_at(inc_buf_, after_fn, "<function=")) {
                            is_valid_successor = true;
                        }
                    }
                }
            } else if (inc_fmt_ == IncToolFormat::DSML) {
                bool w1 = false, w2 = false, w3 = false, w4 = false, w5 = false, w6 = false;
                size_t p1 = match_dsml_prefix(inc_buf_, 0, false, "parameter", w1);
                size_t p2 = match_dsml_prefix(inc_buf_, 0, false, "param", w2);
                size_t c1 = match_dsml_close_tag(inc_buf_, 0, "invoke", w3);
                size_t c2 = match_dsml_close_tag(inc_buf_, 0, "tool_calls", w4);
                size_t c3 = match_dsml_close_tag(inc_buf_, 0, "calls", w5);
                size_t n1 = match_dsml_prefix(inc_buf_, 0, false, "invoke", w6);
                if (w1 || w2 || w3 || w4 || w5 || w6 ||
                    p1 == inc_buf_.size() || p2 == inc_buf_.size() || n1 == inc_buf_.size()) {
                    wait_more = true;
                } else if ((p1 != std::string::npos && (inc_buf_[p1] == ' ' || inc_buf_[p1] == '\t' || inc_buf_[p1] == '>')) ||
                           (p2 != std::string::npos && (inc_buf_[p2] == ' ' || inc_buf_[p2] == '\t' || inc_buf_[p2] == '>')) ||
                           c1 != std::string::npos || c2 != std::string::npos || c3 != std::string::npos ||
                           (n1 != std::string::npos && (inc_buf_[n1] == ' ' || inc_buf_[n1] == '\t' || inc_buf_[n1] == '>'))) {
                    is_valid_successor = true;
                }
            } else if (inc_fmt_ == IncToolFormat::LAGUNA) {
                if (is_proper_prefix_at(inc_buf_, 0, "<arg_key>") ||
                    (inc_laguna_wrapped_ && is_proper_prefix_at(inc_buf_, 0, "</tool_call>"))) {
                    wait_more = true;
                } else if (starts_at(inc_buf_, 0, "<arg_key>") ||
                           (inc_laguna_wrapped_ && starts_at(inc_buf_, 0, "</tool_call>"))) {
                    is_valid_successor = true;
                } else if (!inc_laguna_wrapped_) {
                    // Stripped Laguna: check for NAME<arg_key> (up to 64 ident chars).
                    size_t n = 0;
                    while (n < inc_buf_.size() && n <= 64 && is_ident_char(inc_buf_[n])) ++n;
                    if (n > 0 && n <= 64) {
                        if (n == inc_buf_.size()) {
                            wait_more = !at_eof;
                            if (at_eof && inc_quote_depth_ <= 0) is_valid_successor = true;
                        } else if (is_proper_prefix_at(inc_buf_, n, "<arg_key>")) {
                            wait_more = !at_eof;
                            if (at_eof && inc_quote_depth_ <= 0) is_valid_successor = true;
                        } else if (starts_at(inc_buf_, n, "<arg_key>")) {
                            is_valid_successor = true;
                        } else if (inc_quote_depth_ <= 0) {
                            is_valid_successor = true; // prose after call
                        }
                    } else if (inc_quote_depth_ <= 0) {
                        is_valid_successor = true;
                    }
                }
            }

            if (wait_more && !at_eof) return;

            if (is_valid_successor && inc_quote_depth_ <= 0) {
                if (inc_fmt_ == IncToolFormat::QWEN) {
                    if (inc_pending_tail_.size() >= 2 &&
                        inc_pending_tail_.compare(inc_pending_tail_.size() - 2, 2, "\r\n") == 0) {
                        inc_pending_tail_.erase(inc_pending_tail_.size() - 2);
                    } else if (!inc_pending_tail_.empty() && inc_pending_tail_.back() == '\n') {
                        inc_pending_tail_.pop_back();
                    }
                }
                if (!inc_skipping_undeclared_) {
                    emit_param_bytes(inc_pending_tail_);
                    finalize_param();
                }
                inc_pending_tail_.clear();
                inc_lookahead_ws_.clear();
                inc_json_close_tag_.clear();
                inc_state_ = IncToolState::PARAM_SEEK;
                continue;
            }

            if (is_valid_successor && inc_quote_depth_ > 0) {
                // Candidate close while a <function= / <tool_call> / <invoke was
                // opened inside the value. Hold it tentatively until we see
                // whether a matching close + another parameter close arrives
                // (balanced QuotedCall) or whether this was an unclosed tag
                // inside string content.
                inc_qhold_tail_ = std::move(inc_pending_tail_);
                inc_qhold_close_ = std::move(inc_json_close_tag_);
                inc_qhold_ws_ = std::move(inc_lookahead_ws_);
                inc_pending_tail_.clear();
                inc_json_close_tag_.clear();
                inc_lookahead_ws_.clear();
                inc_qhold_scan_ = 0;
                inc_state_ = IncToolState::PARAM_QUOTED_HOLD;
                continue;
            }

            // False close (not a valid successor tag).
            if (!inc_skipping_undeclared_) {
                emit_param_bytes(inc_pending_tail_);
                emit_param_bytes(inc_json_close_tag_);
                emit_param_bytes(inc_lookahead_ws_);
            }
            inc_pending_tail_.clear();
            inc_lookahead_ws_.clear();
            inc_json_close_tag_.clear();
            inc_scan_pos_ = 0;
            inc_state_ = (inc_param_is_str_ || inc_param_prefix_pending_)
                ? IncToolState::PARAM_STR : IncToolState::PARAM_NONSTR;
            continue;
        } else if (inc_state_ == IncToolState::PARAM_QUOTED_HOLD) {
            auto confirm_quoted_close = [&]() {
                if (inc_fmt_ == IncToolFormat::QWEN) {
                    if (inc_qhold_tail_.size() >= 2 &&
                        inc_qhold_tail_.compare(inc_qhold_tail_.size() - 2, 2, "\r\n") == 0) {
                        inc_qhold_tail_.erase(inc_qhold_tail_.size() - 2);
                    } else if (!inc_qhold_tail_.empty() && inc_qhold_tail_.back() == '\n') {
                        inc_qhold_tail_.pop_back();
                    }
                }
                if (!inc_skipping_undeclared_) {
                    emit_param_bytes(inc_qhold_tail_);
                    finalize_param();
                }
                inc_buf_ = inc_qhold_ws_ + inc_buf_;
                inc_qhold_tail_.clear();
                inc_qhold_close_.clear();
                inc_qhold_ws_.clear();
                inc_qhold_scan_ = 0;
                inc_quote_depth_ = 0;
                inc_quote_tc_depth_ = 0;
                inc_state_ = IncToolState::PARAM_SEEK;
            };

            const size_t qhold_hold = (inc_fmt_ == IncToolFormat::DSML) ? 24 : 14;
            const size_t scan_limit = at_eof
                ? inc_buf_.size()
                : (inc_buf_.size() > qhold_hold ? utf8_safe_len(inc_buf_, inc_buf_.size() - qhold_hold) : 0);
            bool decided = false;
            bool need_more_lookahead = false;
            auto qhold_has_valid_successor = [&](size_t after_close, bool & wait_more) -> bool {
                wait_more = false;
                size_t nxt = after_close;
                while (nxt < inc_buf_.size() &&
                       (inc_buf_[nxt] == ' ' || inc_buf_[nxt] == '\t' ||
                        inc_buf_[nxt] == '\r' || inc_buf_[nxt] == '\n')) {
                    ++nxt;
                }
                if (nxt == inc_buf_.size()) {
                    wait_more = !at_eof;
                    return false;
                }
                if (inc_fmt_ == IncToolFormat::QWEN) {
                    if (is_proper_prefix_at(inc_buf_, nxt, "<parameter=") ||
                        is_proper_prefix_at(inc_buf_, nxt, "</function>") ||
                        (inc_qwen_wrapped_ && is_proper_prefix_at(inc_buf_, nxt, "</tool_call>"))) {
                        wait_more = !at_eof;
                        return false;
                    }
                    return starts_at(inc_buf_, nxt, "<parameter=") ||
                           starts_at(inc_buf_, nxt, "</function>") ||
                           (inc_qwen_wrapped_ && starts_at(inc_buf_, nxt, "</tool_call>"));
                }
                if (inc_fmt_ == IncToolFormat::LAGUNA) {
                    if (is_proper_prefix_at(inc_buf_, nxt, "<arg_key>") ||
                        (inc_laguna_wrapped_ && is_proper_prefix_at(inc_buf_, nxt, "</tool_call>"))) {
                        wait_more = !at_eof;
                        return false;
                    }
                    if (starts_at(inc_buf_, nxt, "<arg_key>") ||
                        (inc_laguna_wrapped_ && starts_at(inc_buf_, nxt, "</tool_call>"))) {
                        return true;
                    }
                    if (!inc_laguna_wrapped_) {
                        size_t n = nxt;
                        while (n < inc_buf_.size() && (n - nxt) <= 64 && is_ident_char(inc_buf_[n])) ++n;
                        if (n > nxt && (n - nxt) <= 64) {
                            if (n == inc_buf_.size() || is_proper_prefix_at(inc_buf_, n, "<arg_key>")) {
                                wait_more = !at_eof;
                                return false;
                            }
                            return true;
                        }
                        return true;
                    }
                    return false;
                }
                // DSML
                bool w1 = false, w2 = false, w3 = false, w4 = false, w5 = false, w6 = false;
                size_t p1 = match_dsml_prefix(inc_buf_, nxt, false, "parameter", w1);
                size_t p2 = match_dsml_prefix(inc_buf_, nxt, false, "param", w2);
                size_t c1 = match_dsml_close_tag(inc_buf_, nxt, "invoke", w3);
                size_t c2 = match_dsml_close_tag(inc_buf_, nxt, "tool_calls", w4);
                size_t c3 = match_dsml_close_tag(inc_buf_, nxt, "calls", w5);
                size_t n1 = match_dsml_prefix(inc_buf_, nxt, false, "invoke", w6);
                if (w1 || w2 || w3 || w4 || w5 || w6 ||
                    p1 == inc_buf_.size() || p2 == inc_buf_.size() || n1 == inc_buf_.size()) {
                    wait_more = !at_eof;
                    return false;
                }
                return (p1 != std::string::npos && (inc_buf_[p1] == ' ' || inc_buf_[p1] == '\t' || inc_buf_[p1] == '>')) ||
                       (p2 != std::string::npos && (inc_buf_[p2] == ' ' || inc_buf_[p2] == '\t' || inc_buf_[p2] == '>')) ||
                       c1 != std::string::npos || c2 != std::string::npos || c3 != std::string::npos ||
                       (n1 != std::string::npos && (inc_buf_[n1] == ' ' || inc_buf_[n1] == '\t' || inc_buf_[n1] == '>'));
            };
            while (inc_qhold_scan_ < scan_limit) {
                if (inc_buf_[inc_qhold_scan_] == '<') {
                    if (inc_fmt_ == IncToolFormat::QWEN) {
                        if (starts_at(inc_buf_, inc_qhold_scan_, "<function=")) {
                            ++inc_quote_depth_;
                        } else if (starts_at(inc_buf_, inc_qhold_scan_, "</function>")) {
                            --inc_quote_depth_;
                        } else if (starts_at(inc_buf_, inc_qhold_scan_, "<tool_call>")) {
                            ++inc_quote_tc_depth_;
                        } else if (starts_at(inc_buf_, inc_qhold_scan_, "</tool_call>")) {
                            if (inc_qwen_wrapped_ && inc_quote_depth_ <= 0 &&
                                inc_quote_tc_depth_ == 0) {
                                confirm_quoted_close();
                                decided = true;
                                break;
                            }
                            --inc_quote_tc_depth_;
                        } else if (starts_at(inc_buf_, inc_qhold_scan_, "</parameter>") &&
                                   inc_quote_depth_ <= 0 && inc_quote_tc_depth_ <= 0) {
                            bool wait_more = false;
                            const bool valid_succ = qhold_has_valid_successor(inc_qhold_scan_ + 12, wait_more);
                            if (wait_more) {
                                need_more_lookahead = true;
                                break;
                            }
                            if (valid_succ) {
                                // Balanced quoted call ended and another valid </parameter> followed:
                                // the held close was genuinely quoted text.
                                if (!inc_skipping_undeclared_) {
                                    emit_param_bytes(inc_qhold_tail_);
                                    emit_param_bytes(inc_qhold_close_);
                                    emit_param_bytes(inc_qhold_ws_);
                                    emit_param_bytes(inc_buf_.substr(0, inc_qhold_scan_));
                                }
                                inc_buf_.erase(0, inc_qhold_scan_);
                                inc_qhold_tail_.clear();
                                inc_qhold_close_.clear();
                                inc_qhold_ws_.clear();
                                inc_qhold_scan_ = 0;
                                inc_scan_pos_ = 0;
                                inc_state_ = (inc_param_is_str_ || inc_param_prefix_pending_)
                                    ? IncToolState::PARAM_STR : IncToolState::PARAM_NONSTR;
                                decided = true;
                                break;
                            }
                        }
                    } else if (inc_fmt_ == IncToolFormat::LAGUNA) {
                        if (starts_at(inc_buf_, inc_qhold_scan_, "<tool_call>")) {
                            ++inc_quote_depth_;
                        } else if (starts_at(inc_buf_, inc_qhold_scan_, "</tool_call>")) {
                            if (inc_laguna_wrapped_ && inc_quote_depth_ <= 0) {
                                confirm_quoted_close();
                                decided = true;
                                break;
                            }
                            --inc_quote_depth_;
                        } else if (starts_at(inc_buf_, inc_qhold_scan_, "</arg_value>") &&
                                   inc_quote_depth_ <= 0) {
                            bool wait_more = false;
                            const bool valid_succ = qhold_has_valid_successor(inc_qhold_scan_ + 12, wait_more);
                            if (wait_more) {
                                need_more_lookahead = true;
                                break;
                            }
                            if (valid_succ) {
                                if (!inc_skipping_undeclared_) {
                                    emit_param_bytes(inc_qhold_tail_);
                                    emit_param_bytes(inc_qhold_close_);
                                    emit_param_bytes(inc_qhold_ws_);
                                    emit_param_bytes(inc_buf_.substr(0, inc_qhold_scan_));
                                }
                                inc_buf_.erase(0, inc_qhold_scan_);
                                inc_qhold_tail_.clear();
                                inc_qhold_close_.clear();
                                inc_qhold_ws_.clear();
                                inc_qhold_scan_ = 0;
                                inc_scan_pos_ = 0;
                                inc_state_ = (inc_param_is_str_ || inc_param_prefix_pending_)
                                    ? IncToolState::PARAM_STR : IncToolState::PARAM_NONSTR;
                                decided = true;
                                break;
                            }
                        }
                    } else {
                        // DSML
                        bool w_o = false, w_c = false, w_p1 = false, w_p2 = false;
                        size_t eo = match_dsml_prefix(inc_buf_, inc_qhold_scan_, false, "invoke", w_o);
                        size_t ec = match_dsml_close_tag(inc_buf_, inc_qhold_scan_, "invoke", w_c);
                        size_t ep1 = match_dsml_close_tag(inc_buf_, inc_qhold_scan_, "parameter", w_p1);
                        size_t ep2 = match_dsml_close_tag(inc_buf_, inc_qhold_scan_, "param", w_p2);
                        if (eo != std::string::npos && eo < inc_buf_.size() &&
                            (inc_buf_[eo] == ' ' || inc_buf_[eo] == '\t' || inc_buf_[eo] == '>')) {
                            ++inc_quote_depth_;
                        } else if (ec != std::string::npos) {
                            --inc_quote_depth_;
                        } else if ((ep1 != std::string::npos || ep2 != std::string::npos) &&
                                   inc_quote_depth_ <= 0) {
                            const size_t ep_end = ep1 != std::string::npos ? ep1 : ep2;
                            bool wait_more = false;
                            const bool valid_succ = qhold_has_valid_successor(ep_end, wait_more);
                            if (wait_more) {
                                need_more_lookahead = true;
                                break;
                            }
                            if (valid_succ) {
                                if (!inc_skipping_undeclared_) {
                                    emit_param_bytes(inc_qhold_tail_);
                                    emit_param_bytes(inc_qhold_close_);
                                    emit_param_bytes(inc_qhold_ws_);
                                    emit_param_bytes(inc_buf_.substr(0, inc_qhold_scan_));
                                }
                                inc_buf_.erase(0, inc_qhold_scan_);
                                inc_qhold_tail_.clear();
                                inc_qhold_close_.clear();
                                inc_qhold_ws_.clear();
                                inc_qhold_scan_ = 0;
                                inc_scan_pos_ = 0;
                                inc_state_ = (inc_param_is_str_ || inc_param_prefix_pending_)
                                    ? IncToolState::PARAM_STR : IncToolState::PARAM_NONSTR;
                                decided = true;
                                break;
                            }
                        }
                    }
                }
                ++inc_qhold_scan_;
            }
            if (decided) continue;
            if (need_more_lookahead && !at_eof) return;
            if (at_eof) {
                confirm_quoted_close();
                continue;
            }
            return;
        } else if (inc_state_ == IncToolState::JSON_STREAM_ARGS) {
            size_t i = 0;
            bool closed = false;
            for (; i < inc_buf_.size(); ++i) {
                const char c = inc_buf_[i];
                if (inc_json_escape_) {
                    inc_json_escape_ = false;
                    continue;
                }
                if (inc_json_in_str_) {
                    if (c == '\\') inc_json_escape_ = true;
                    else if (c == '"') inc_json_in_str_ = false;
                    continue;
                }
                if (c == '"') inc_json_in_str_ = true;
                else if (c == '{') ++inc_json_brace_depth_;
                else if (c == '}') {
                    --inc_json_brace_depth_;
                    if (inc_json_brace_depth_ == 0) {
                        emit_tool_call_arg_delta(out, inc_buf_.substr(0, i + 1), inc_call_idx_);
                        inc_buf_.erase(0, i + 1);
                        inc_json_outer_closed_ = false;
                        inc_json_outer_depth_ = 1;
                        inc_json_outer_in_str_ = false;
                        inc_json_outer_escape_ = false;
                        inc_json_outer_tail_.clear();
                        inc_state_ = IncToolState::JSON_AFTER_ARGS;
                        closed = true;
                        break;
                    }
                }
            }
            if (closed) continue;
            if (!inc_buf_.empty()) {
                emit_tool_call_arg_delta(out, inc_buf_, inc_call_idx_);
                inc_buf_.clear();
            }
            return;
        } else if (inc_state_ == IncToolState::JSON_AFTER_ARGS) {
            if (!inc_json_outer_closed_) {
                if (inc_buf_.empty()) return;
                size_t j = 0;
                for (; j < inc_buf_.size(); ++j) {
                    const char c = inc_buf_[j];
                    if (inc_json_outer_escape_) {
                        inc_json_outer_escape_ = false;
                        continue;
                    }
                    if (inc_json_outer_in_str_) {
                        if (c == '\\') inc_json_outer_escape_ = true;
                        else if (c == '"') inc_json_outer_in_str_ = false;
                        continue;
                    }
                    if (c == '"') inc_json_outer_in_str_ = true;
                    else if (c == '{') ++inc_json_outer_depth_;
                    else if (c == '}') {
                        --inc_json_outer_depth_;
                        if (inc_json_outer_depth_ == 0) {
                            inc_json_outer_tail_ += inc_buf_.substr(0, j + 1);
                            inc_buf_.erase(0, j + 1);
                            inc_json_outer_closed_ = true;
                            break;
                        }
                    }
                }
                if (!inc_json_outer_closed_) {
                    inc_json_outer_tail_ += inc_buf_;
                    inc_buf_.clear();
                    if (inc_json_outer_tail_.size() > 4096) {
                        emit_tool_call_end(out, false);
                        inc_call_started_ = false;
                        inc_call_idx_++;
                        inc_state_ = IncToolState::AFTER_CALL;
                        continue;
                    }
                    return;
                }
            }
            bool close_tag_ok = true;
            if (!inc_json_close_tag_.empty()) {
                skip_buf_ws();
                if (inc_buf_.empty()) {
                    if (!at_eof) return;
                } else if (is_proper_prefix_at(inc_buf_, 0, inc_json_close_tag_)) {
                    if (!at_eof) return;
                    close_tag_ok = false;
                } else if (starts_at(inc_buf_, 0, inc_json_close_tag_)) {
                    inc_buf_.erase(0, inc_json_close_tag_.size());
                } else if (inc_json_allow_zero_arg_) {
                    // Inkling message must end at <|end_message|> (or EOF) with
                    // no unexpected trailing junk after the outer JSON object;
                    // consume through <|end_message|> so rejected junk cannot
                    // leak out as answer prose.
                    close_tag_ok = false;
                    const size_t end_pos = inc_buf_.find(inc_json_close_tag_);
                    if (end_pos != std::string::npos) {
                        inc_buf_.erase(0, end_pos + inc_json_close_tag_.size());
                    } else {
                        inc_buf_.clear();
                    }
                }
            }
            bool outer_valid = true;
            if (!inc_json_outer_tail_.empty()) {
                outer_valid = !json::parse(
                    "{\"a\":{}" + inc_json_outer_tail_, nullptr, false).is_discarded();
            }
            // Inkling requires valid JSON arguments and outer object (matching
            // parse_tool_calls); heuristic <function_call>/<tool_code> wrappers
            // preserve raw malformed JSON arguments when the outer object closes.
            const bool args_valid = close_tag_ok && outer_valid &&
                (!inc_json_allow_zero_arg_ ||
                 !json::parse(inc_accumulated_args_, nullptr, false).is_discarded());
            emit_tool_call_end(out, args_valid);
            inc_call_started_ = false;
            inc_call_idx_++;
            inc_json_outer_closed_ = false;
            inc_json_outer_tail_.clear();
            inc_state_ = IncToolState::AFTER_CALL;
            continue;
        } else if (inc_state_ == IncToolState::AFTER_CALL) {
            bool preserve_qwen_wrapped = false;
            if (inc_fmt_ == IncToolFormat::QWEN && inc_qwen_wrapped_) {
                skip_buf_ws();
                if (inc_buf_.empty()) {
                    if (at_eof) { tool_buffer_.clear(); return; }
                    return;
                }
                if (is_proper_prefix_at(inc_buf_, 0, "</tool_call>")) {
                    if (!at_eof) return;
                }
                if (starts_at(inc_buf_, 0, "</tool_call>")) {
                    inc_buf_.erase(0, 12);
                    inc_qwen_wrapped_ = false;
                } else if (is_proper_prefix_at(inc_buf_, 0, "<function=")) {
                    if (!at_eof) return;
                } else if (starts_at(inc_buf_, 0, "<function=")) {
                    // Multiple <function=...> inside one <tool_call>...</tool_call>.
                    preserve_qwen_wrapped = true;
                } else {
                    inc_qwen_wrapped_ = false;
                }
            }
            skip_buf_ws();
            if (inc_buf_.empty()) {
                if (at_eof) tool_buffer_.clear();
                return;
            }
            if (!at_eof) {
                const size_t holdback = std::max(tool_syntax_holdback(tools_), BASE_HOLDBACK);
                if (inc_buf_[0] == '<' && inc_buf_.size() <= holdback) {
                    // Could be a split opener like <tool_call> or <function=.
                    size_t dummy = 0;
                    if (!find_tool_syntax_start(inc_buf_, tools_, dummy)) {
                        return;
                    }
                }
                if (has_request_tools(tools_) && is_ident_char(inc_buf_[0])) {
                    size_t n = 0;
                    while (n < inc_buf_.size() && n < 64 && is_ident_char(inc_buf_[n])) ++n;
                    if (n == inc_buf_.size() || is_proper_prefix_at(inc_buf_, n, "<arg_key>")) {
                        return;
                    }
                }
            }
            std::string rest = std::move(inc_buf_);
            inc_buf_.clear();
            if (try_start_incremental_tool(out, rest)) {
                if (preserve_qwen_wrapped) {
                    inc_qwen_wrapped_ = true;
                }
                continue;
            }
            size_t dummy_pos = std::string::npos;
            if (has_request_tools(tools_) && find_tool_syntax_start(rest, tools_, dummy_pos) && dummy_pos == 0) {
                // Unsupported tool syntax after a streamed call: fall back for this remainder.
                tool_buffer_ = std::move(rest);
                inc_tool_active_ = false;
                inc_fmt_ = IncToolFormat::NONE;
                inc_state_ = IncToolState::HEADER;
                return;
            }
            // Trailing prose (or prose before a later call): return to CONTENT mode.
            window_ = std::move(rest);
            tool_buffer_.clear();
            inc_tool_active_ = false;
            inc_fmt_ = IncToolFormat::NONE;
            inc_state_ = IncToolState::HEADER;
            mode_ = StreamMode::CONTENT;
            return;
        }
    }
}

// ─── Content delta emission (format-specific) ───────────────────────────

void SseEmitter::emit_content_delta(std::vector<std::string> & out,
                                    const std::string & text) {
    if (text.empty()) return;

    switch (format_) {
    case ApiFormat::OPENAI_CHAT:
        out.push_back(format_openai_delta({{"content", text}}));
        break;

    case ApiFormat::ANTHROPIC:
        if (active_kind_ != "text") {
            if (!active_kind_.empty()) {
                out.push_back(sse_event("content_block_stop",
                    json({{"type", "content_block_stop"}, {"index", block_index_}}).dump()));
            }
            block_index_++;
            active_kind_ = "text";
            json new_block = {{"type", "text"}, {"text", ""}};
            out.push_back(sse_event("content_block_start",
                json({{"type", "content_block_start"}, {"index", block_index_},
                      {"content_block", new_block}}).dump()));
        }
        out.push_back(sse_event("content_block_delta",
            json({{"type", "content_block_delta"}, {"index", block_index_},
                  {"delta", {{"type", "text_delta"}, {"text", text}}}}).dump()));
        break;

    case ApiFormat::RESPONSES:
        close_responses_reasoning(out);
        if (resp_msg_closed_) {
            resp_msg_open_ = false;
            resp_msg_closed_ = false;
            msg_item_id_ = gen_item_id();
            resp_msg_item_text_.clear();
        }
        if (!resp_msg_open_) {
            resp_msg_output_index_ = resp_output_index_++;
            resp_msg_open_ = true;
            resp_msg_item_text_.clear();
            out.push_back(format_responses_event("response.output_item.added", {
                {"output_index", resp_msg_output_index_},
                {"item", {{"type", "message"}, {"id", msg_item_id_},
                          {"status", "in_progress"}, {"role", "assistant"},
                          {"content", json::array()}}}
            }));
            out.push_back(format_responses_event("response.content_part.added", {
                {"item_id", msg_item_id_}, {"output_index", resp_msg_output_index_},
                {"content_index", 0},
                {"part", {{"type", "output_text"}, {"text", ""}, {"annotations", json::array()}}}
            }));
        }
        resp_msg_item_text_ += text;
        out.push_back(format_responses_event("response.output_text.delta", {
            {"item_id", msg_item_id_}, {"output_index", resp_msg_output_index_},
            {"content_index", 0}, {"delta", text}, {"logprobs", json::array()}
        }));
        break;

    default:
        break;
    }
}

// ─── Reasoning delta emission (format-specific) ─────────────────────────

void SseEmitter::emit_tool_buffer_text(std::vector<std::string> & out,
                                       const std::string & text) {
    if (text.empty()) return;
    size_t think_close = text.find(THINK_CLOSE);
    if (think_close != std::string::npos) {
        emit_thinking_then_content(out, text.substr(0, think_close), text.substr(think_close + THINK_CLOSE_LEN));
    } else if (tool_from_reasoning_) {
        reasoning_text_ += text;
        emit_reasoning_delta(out, text);
    } else {
        accumulated_content_ += text;
        emit_content_delta(out, text);
    }
}

// The thinking up to its close, then the reply text after it.
void SseEmitter::emit_thinking_then_content(std::vector<std::string> & out, const std::string & reasoning,
                                            const std::string & content) {
    if (first_content_token_index_ == -1) {
        first_content_token_index_ = content.empty() ? emit_token_count_ : std::max(0, emit_token_count_ - 1);
        if (!content.empty() && reasoning_token_count_ > 0) {
            reasoning_token_count_--;
            content_token_count_++;
        }
    }
    if (!reasoning.empty()) {
        reasoning_text_ += reasoning;
        emit_reasoning_delta(out, reasoning);
    }
    if (!content.empty()) {
        accumulated_content_ += content;
        emit_content_delta(out, content);
    }
}

void SseEmitter::emit_reasoning_delta(std::vector<std::string> & out,
                                      const std::string & text) {
    if (text.empty()) return;

    switch (format_) {
    case ApiFormat::OPENAI_CHAT:
        out.push_back(format_openai_delta({{"reasoning_content", text}}));
        break;

    case ApiFormat::ANTHROPIC:
        if (active_kind_ != "thinking") {
            if (!active_kind_.empty()) {
                out.push_back(sse_event("content_block_stop",
                    json({{"type", "content_block_stop"}, {"index", block_index_}}).dump()));
            }
            block_index_++;
            active_kind_ = "thinking";
            json new_block = {{"type", "thinking"}, {"thinking", ""}};
            out.push_back(sse_event("content_block_start",
                json({{"type", "content_block_start"}, {"index", block_index_},
                      {"content_block", new_block}}).dump()));
        }
        out.push_back(sse_event("content_block_delta",
            json({{"type", "content_block_delta"}, {"index", block_index_},
                  {"delta", {{"type", "thinking_delta"}, {"thinking", text}}}}).dump()));
        break;

    case ApiFormat::RESPONSES:
        if (resp_msg_open_ && !resp_msg_closed_) {
            close_responses_message(out);
        }
        if (!resp_reasoning_open_) {
            if (resp_reasoning_closed_) {
                rs_item_id_ = gen_prefixed_item_id("rs_");
            }
            resp_reasoning_output_index_ = resp_output_index_++;
            resp_reasoning_open_ = true;
            resp_reasoning_closed_ = false;
            resp_reasoning_item_text_.clear();
            out.push_back(format_responses_event("response.output_item.added", {
                {"output_index", resp_reasoning_output_index_},
                {"item", {{"type", "reasoning"}, {"id", rs_item_id_},
                          {"status", "in_progress"}, {"summary", json::array()}}}
            }));
            out.push_back(format_responses_event("response.reasoning_summary_part.added", {
                {"item_id", rs_item_id_},
                {"output_index", resp_reasoning_output_index_},
                {"summary_index", 0},
                {"part", {{"type", "summary_text"}, {"text", ""}}}
            }));
        }
        resp_reasoning_item_text_ += text;
        out.push_back(format_responses_event("response.reasoning_summary_text.delta", {
            {"item_id", rs_item_id_},
            {"output_index", resp_reasoning_output_index_},
            {"summary_index", 0},
            {"delta", text}
        }));
        break;

    default:
        break;
    }
}

// ─── think_close_outside_calls ──────────────────────────────────────────
//
// The first </think> outside any tool-call block: in each format's call
// wrapper, a function, or an argument value, more openers than closers
// before it. A thinking that quotes whole calls closes after them; one that
// quotes an opener alone never closes here (npos), as a call it then makes
// would not either.
static size_t think_close_outside_calls(const std::string & buf) {
    static const std::pair<const char *, const char *> kBlocks[] = {
        {"<tool_call>", "</tool_call>"},
        {"<function=", "</function>"},
        {"<arg_value>", "</arg_value>"},
        {"<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>"},
        {"<｜DSML｜ calls>", "</｜DSML｜ calls>"},
    };
    std::vector<QuotedCall> blocks;
    for (const auto & [open, close] : kBlocks) blocks.emplace_back(buf, 0, open, close);
    for (size_t at = buf.find(THINK_CLOSE); at != std::string::npos; at = buf.find(THINK_CLOSE, at + 1)) {
        bool inside = false;
        for (QuotedCall & block : blocks) inside = block.open_before(at) || inside;
        if (!inside) return at;
    }
    return std::string::npos;
}

// ─── find_top_level_think_close ─────────────────────────────────────────

static size_t find_top_level_think_close(const std::string & buf, const json & tools) {
    bool in_single_quote = false;
    bool in_double_quote = false;
    std::vector<std::string> open_tags;

    auto is_word_char = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '_';
    };

    auto is_tool_tag = [&](const std::string & name) {
        if (name.rfind("｜DSML｜", 0) == 0) return true;
        if (name == "tool_call" || name == "tool_calls" ||
            name == "function_call" || name == "function_calls" ||
            name == "function" || name == "invoke" ||
            name == "parameter" || name == "param" ||
            name == "arguments" || name == "params" ||
            name == "tool_code" || name == "funcname") {
            return true;
        }
        if (tools.is_array()) {
            for (const auto & t : tools) {
                const auto & fn = t.contains("function") ? t["function"] : t;
                if (fn.is_object() && fn.value("name", "") == name) {
                    return true;
                }
            }
        }
        return false;
    };

    for (size_t i = 0; i < buf.size(); ) {
        if (buf[i] == '\\' && i + 1 < buf.size()) {
            i += 2;
            continue;
        }
        if (buf[i] == '\'' && !in_double_quote) {
            const bool apostrophe_in_word =
                i > 0 && i + 1 < buf.size() &&
                is_word_char(buf[i - 1]) && is_word_char(buf[i + 1]);
            if (!apostrophe_in_word) {
                in_single_quote = !in_single_quote;
            }
            i++;
            continue;
        }
        if (buf[i] == '"' && !in_single_quote) {
            in_double_quote = !in_double_quote;
            i++;
            continue;
        }

        if (!in_single_quote && !in_double_quote && buf[i] == '<') {
            // Check for </think>
            if (buf.compare(i, THINK_CLOSE_LEN, THINK_CLOSE) == 0) {
                // If not inside any active unclosed tool tags, this is top-level
                if (open_tags.empty()) {
                    return i;
                }
            }

            // Check for closing tag </tag_name>
            if (i + 1 < buf.size() && buf[i + 1] == '/') {
                size_t close_bracket = buf.find('>', i + 2);
                if (close_bracket != std::string::npos) {
                    std::string raw_name = buf.substr(i + 2, close_bracket - (i + 2));
                    size_t first = raw_name.find_first_not_of(" \t\r\n");
                    size_t last = raw_name.find_last_not_of(" \t\r\n");
                    std::string tag_name = (first == std::string::npos) ? "" : raw_name.substr(first, last - first + 1);
                    for (int idx = (int)open_tags.size() - 1; idx >= 0; --idx) {
                        if (open_tags[idx] == tag_name) {
                            open_tags.resize(idx);
                            break;
                        }
                    }
                    i = close_bracket + 1;
                    continue;
                }
            }

            // Check for opening tag <tag_name ...>
            size_t close_bracket = buf.find('>', i + 1);
            if (close_bracket != std::string::npos) {
                std::string tag_content = buf.substr(i + 1, close_bracket - (i + 1));
                size_t ws_pos = tag_content.find_first_of(" \t\r\n=");
                std::string tag_name = (ws_pos == std::string::npos) ? tag_content : tag_content.substr(0, ws_pos);
                if (is_tool_tag(tag_name)) {
                    if (!tag_content.empty() && tag_content.back() != '/') {
                        open_tags.push_back(tag_name);
                    }
                }
                i = close_bracket + 1;
                continue;
            }
        }
        i++;
    }

    return std::string::npos;
}

// ─── emit_finish ────────────────────────────────────────────────────────

std::vector<std::string> SseEmitter::emit_finish(int completion_tokens,
                                                 const GenTimings * timings,
                                                 int generation_cap,
                                                 bool ended_on_eos,
                                                 bool degenerate,
                                                 bool budget_forced_close) {
    if (terminal_) return {};
    terminal_ = true;
    std::vector<std::string> out;

    // A tail still pending at end-of-stream is a genuinely truncated
    // codepoint; sanitize it into the window so nothing is silently lost.
    if (!utf8_tail_.empty()) {
        const std::string flushed = utf8_sanitize(utf8_tail_);
        utf8_tail_.clear();
        accumulated_raw_ += flushed;
        window_ += flushed;
    }

    // Flush remaining window / incremental tool state
    if (mode_ == StreamMode::TOOL_BUFFER && inc_tool_active_) {
        inc_buf_ += window_;
        if (!inc_call_started_) {
            tool_buffer_ += window_;
        }
        window_.clear();
        run_incremental_tool(out, /*at_eof=*/true);
        if (mode_ == StreamMode::CONTENT) {
            if (!window_.empty()) {
                accumulated_content_ += window_;
                emit_content_delta(out, window_);
                window_.clear();
            }
        } else if (inc_call_started_) {
            // An opened tool call was cut off before its closing tag.
            emit_tool_call_end(out, /*completed=*/false);
            inc_call_started_ = false;
            inc_tool_active_ = false;
            tool_buffer_.clear();
            if (tool_calls_.empty()) {
                dropped_tool_call_ = true;
            }
        } else if (inc_state_ == IncToolState::AFTER_CALL &&
                   trim_ws_str(tool_buffer_).empty()) {
            inc_tool_active_ = false;
            tool_buffer_.clear();
        } else {
            // Unstarted header / fallback remainder at EOF: parse via tool_buffer_.
            fallback_to_tool_buffer();
        }
    } else if (mode_ == StreamMode::REASONING && !window_.empty()) {
        reasoning_text_ += window_;
        emit_reasoning_delta(out, window_);
    } else if (mode_ == StreamMode::CONTENT && !window_.empty()) {
        // Zero-argument Laguna calls in the stripped form are just the bare
        // declared tool name (the <tool_call> wrapper is special tokens the
        // detokenizer removed, and with no <arg_key> there is no trigger).
        // Only accept a tool-only content section: matching the final word of
        // ordinary prose would turn text such as "I cannot read" into a call.
        // Under tool_choice "none" the bare name stays the answer.
        bool zero_arg_call = false;
        const char * ws = " \t\r\n";
        const bool prior_content_is_whitespace =
            accumulated_content_.find_first_not_of(ws) == std::string::npos;
        const size_t name_start = window_.find_first_not_of(ws);
        if (tool_calls_allowed_ && has_request_tools(tools_) &&
            prior_content_is_whitespace && name_start != std::string::npos) {
            const size_t name_end = window_.find_last_not_of(ws);
            const std::string candidate =
                window_.substr(name_start, name_end - name_start + 1);
            if (!candidate.empty()) {
                for (const auto & t : tools_) {
                    const auto & fn = t.contains("function")
                        ? t["function"] : t;
                    if (fn.is_object() &&
                        fn.value("name", "") == candidate) {
                        // Re-wrap in the canonical form the parser's wrapped
                        // path accepts (it emits name-only bodies as
                        // zero-argument calls).
                        tool_buffer_ =
                            "<tool_call>" + candidate + "</tool_call>";
                        mode_ = StreamMode::TOOL_BUFFER;
                        zero_arg_call = true;
                        break;
                    }
                }
            }
        }
        if (!zero_arg_call) {
            accumulated_content_ += window_;
            emit_content_delta(out, window_);
        }
    } else if (mode_ == StreamMode::TOOL_BUFFER) {
        tool_buffer_ += window_;
    }
    window_.clear();

    // Parse tool calls from buffer
    std::string fr = "stop";
    // A codec's template puts the calls after the thinking, so tool syntax the
    // thinking quotes is text when the thinking closes after it and the reply
    // goes on (a model that reasons about a tool-call format quotes its tags).
    // The thinking and the text before the calls go out now, without the blank
    // lines around that text; the calls are read from the rest. A thinking
    // followed by nothing keeps the calls it made.
    if (mode_ == StreamMode::TOOL_BUFFER && chat_codec_ && tool_from_reasoning_) {
        // Not a </think> inside a call (a command that greps for it).
        const size_t think_close = think_close_outside_calls(tool_buffer_);
        const auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
        const size_t after = think_close == std::string::npos ? std::string::npos : think_close + THINK_CLOSE_LEN;
        if (after != std::string::npos && tool_buffer_.find_first_not_of(" \t\r\n", after) != std::string::npos) {
            size_t start = std::string::npos;
            const size_t cut = find_tool_syntax_start(tool_buffer_.substr(after), tools_, start)
                ? after + start : tool_buffer_.size();
            size_t text_begin = after, text_end = cut;
            while (text_begin < text_end && is_ws(tool_buffer_[text_begin])) ++text_begin;
            while (text_end > text_begin && is_ws(tool_buffer_[text_end - 1])) --text_end;
            emit_thinking_then_content(out, tool_buffer_.substr(0, think_close),
                                       tool_buffer_.substr(text_begin, text_end - text_begin));
            tool_buffer_.erase(0, cut);
            tool_from_reasoning_ = false;
        }
    }
    const size_t already_emitted_calls = tool_calls_.size();
    if (mode_ == StreamMode::TOOL_BUFFER && !tool_buffer_.empty()) {
        ToolParseResult parsed;
        if (!chat_codec_ || !chat_codec_->parse_tool_calls(tool_buffer_, tools_, parsed)) {
            if (chat_codec_) {
                std::fprintf(stderr, "[server] [tool_call] request_id=%s: not in the %s template's "
                             "format, read heuristically\n", request_id_.c_str(), chat_codec_->id().c_str());
            }
            parsed = parse_tool_calls(tool_buffer_, tools_);
        }
        // Under tool_choice "none" a call the model makes anyway is dropped:
        // the text around it is the answer and the finish reason stays stop.
        const bool drop_calls = !tool_calls_allowed_ && !parsed.tool_calls.empty();
        if (!drop_calls) {
            for (auto & tc : parsed.tool_calls) {
                tool_calls_.push_back(std::move(tc));
            }
        }

        if (drop_calls) {
            emit_tool_buffer_text(out, parsed.cleaned_text);
        } else if (tool_calls_.size() > already_emitted_calls) {
            emit_tool_buffer_text(out, parsed.cleaned_text);

            // Format-specific tool call events for buffered calls only
            switch (format_) {
            case ApiFormat::OPENAI_CHAT: {
                json tc_list = json::array();
                for (size_t i = already_emitted_calls; i < tool_calls_.size(); i++) {
                    tc_list.push_back({
                        {"index", static_cast<int>(i)},
                        {"id", tool_calls_[i].id},
                        {"type", "function"},
                        {"function", {
                            {"name", tool_calls_[i].name},
                            {"arguments", tool_calls_[i].arguments}
                        }}
                    });
                }
                out.push_back(format_openai_delta({{"tool_calls", tc_list}}));
                break;
            }
            case ApiFormat::ANTHROPIC: {
                if (!active_kind_.empty()) {
                    out.push_back(sse_event("content_block_stop",
                        json({{"type", "content_block_stop"}, {"index", block_index_}}).dump()));
                    active_kind_.clear();
                }
                for (size_t i = already_emitted_calls; i < tool_calls_.size(); i++) {
                    const auto & tc = tool_calls_[i];
                    block_index_++;
                    json tu_block = {
                        {"type",  "tool_use"},
                        {"id",    tc.id},
                        {"name",  tc.name},
                        {"input", json::object()}
                    };
                    out.push_back(sse_event("content_block_start",
                        json({{"type", "content_block_start"},
                              {"index", block_index_},
                              {"content_block", tu_block}}).dump()));
                    if (!tc.arguments.empty()) {
                        out.push_back(sse_event("content_block_delta",
                            json({{"type",  "content_block_delta"},
                                  {"index", block_index_},
                                  {"delta", {{"type",         "input_json_delta"},
                                             {"partial_json", tc.arguments}}}}).dump()));
                    }
                    out.push_back(sse_event("content_block_stop",
                        json({{"type", "content_block_stop"},
                              {"index", block_index_}}).dump()));
                }
                break;
            }
            case ApiFormat::RESPONSES: {
                close_responses_message(out);
                for (size_t i = already_emitted_calls; i < tool_calls_.size(); i++) {
                    const auto & tc = tool_calls_[i];
                    const int fc_idx = resp_output_index_++;
                    json done = {
                        {"type", "function_call"},
                        {"id", tc.id},
                        {"status", "completed"},
                        {"call_id", tc.id},
                        {"name", tc.name},
                        {"arguments", tc.arguments}
                    };
                    json added = done;
                    added["status"] = "in_progress";
                    added["arguments"] = "";
                    out.push_back(format_responses_event("response.output_item.added", {
                        {"output_index", fc_idx}, {"item", added}
                    }));
                    out.push_back(format_responses_event(
                        "response.function_call_arguments.delta", {
                            {"item_id", tc.id}, {"output_index", fc_idx},
                            {"delta", tc.arguments}
                        }));
                    out.push_back(format_responses_event(
                        "response.function_call_arguments.done", {
                            {"item_id", tc.id}, {"output_index", fc_idx},
                            {"arguments", tc.arguments}, {"name", tc.name}
                        }));
                    out.push_back(format_responses_event("response.output_item.done", {
                        {"output_index", fc_idx}, {"item", done}
                    }));
                    record_responses_item(fc_idx, std::move(done));
                }
                break;
            }
            default: break;
            }
        } else if (tool_buffer_fallback_to_content_) {
            accumulated_content_ += tool_buffer_;
            emit_content_delta(out, tool_buffer_);
        } else {
            // Tool syntax was detected but no valid call parsed. Do not leak
            // malformed/incomplete XML back to the user or reasoning channel.
            std::string escaped = escape_for_logging(tool_buffer_);
            std::fprintf(stderr,
                "[server] tool_call parse failed; suppressing buffered tool text "
                "request_id=%s format=%d bytes=%zu text='%s'\n",
                request_id_.c_str(), (int)format_, tool_buffer_.size(),
                escaped.c_str());
            // Any call that failed to parse is a lost turn: the text is not
            // sent and nothing runs, whatever the reason the parser rejected it.
            if (tool_calls_.empty()) {
                dropped_tool_call_ = true;
            }

            if (tool_from_reasoning_) {
                size_t think_close = find_top_level_think_close(tool_buffer_, tools_);
                if (think_close != std::string::npos) {
                    std::string content = tool_buffer_.substr(think_close + THINK_CLOSE_LEN);
                    if (!content.empty()) {
                        if (first_content_token_index_ == -1) {
                            first_content_token_index_ = std::max(0, emit_token_count_ - 1);
                        }
                        accumulated_content_ += content;
                        emit_content_delta(out, content);
                    }
                }
            }
        }
    }

    if (inc_truncated_call_ && tool_calls_.empty()) {
        dropped_tool_call_ = true;
    }

    if (!tool_calls_.empty()) {
        static const bool log_tools = []() {
            const char * e = std::getenv("LUCE_LOG_TOOL_CALLS");
            if (!e || !*e) return false;
            std::string v(e);
            std::transform(v.begin(), v.end(), v.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return v != "0" && v != "false" && v != "no" && v != "off";
        }();
        if (log_tools) {
            std::string escaped_buf = escape_for_logging(accumulated_raw_);
            std::fprintf(stderr,
                "[server] [tool_call] request_id=%s count=%zu bytes=%zu raw='%s'\n",
                request_id_.c_str(), tool_calls_.size(), accumulated_raw_.size(),
                escaped_buf.c_str());
            for (size_t i = 0; i < tool_calls_.size(); ++i) {
                const auto & tc = tool_calls_[i];
                std::string escaped_args = escape_for_logging(tc.arguments);
                std::fprintf(stderr,
                    "[server] [tool_call]   [%zu] name='%s' id='%s' args='%s'\n",
                    i, tc.name.c_str(), tc.id.c_str(), escaped_args.c_str());
            }
        }

        if (tool_memory_) {
            std::vector<std::string> ids;
            ids.reserve(tool_calls_.size());
            for (const auto & tc : tool_calls_) ids.push_back(tc.id);
            tool_memory_->remember(ids, accumulated_raw_);
        }

        fr = "tool_calls";
    }

    hit_output_cap_ = degenerate || (!stop_hit_ && !ended_on_eos &&
        generation_cap >= 0 && completion_tokens >= generation_cap);
    if (degenerate || (fr == "stop" && hit_output_cap_)) fr = "length";
    finish_reason_ = fr;

    const CompletionTokenCounts counts = emitter_token_counts(*this, completion_tokens);

    // Format-specific final events
    switch (format_) {
    case ApiFormat::OPENAI_CHAT: {
        // Finish reason chunk
        json choice = {
            {"index", 0},
            {"delta", json::object()},
            {"finish_reason", fr}
        };
        if (thinking_opt_in_) {
            choice["finish_details"] = build_finish_details_json(
                *this, completion_tokens, budget_forced_close, degenerate);
        }
        json finish_chunk = {
            {"id", request_id_},
            {"object", "chat.completion.chunk"},
            {"created", created_at_},
            {"model", model_name_},
            {"choices", json::array({std::move(choice)})}
        };
        if (openai_include_usage_ == true) finish_chunk["usage"] = nullptr;
        out.push_back(sse_data(finish_chunk.dump()));
        // Usage chunk — includes timings sub-object when caller supplied
        // generation wall-clock breakdown (see spec §6.3).
        // Preserve Lucebox's usage chunk when the caller omits the option.
        if (openai_include_usage_.value_or(true)) {
            json usage_body = {
                {"prompt_tokens", prompt_tokens_},
                {"completion_tokens", completion_tokens},
                {"total_tokens", prompt_tokens_ + completion_tokens},
                {"completion_tokens_details", {
                    {"reasoning_tokens", counts.reasoning}
                }}
            };
            if (timings) {
                // OpenAI's field for the prompt tokens a cache served.
                usage_body["prompt_tokens_details"] = {{"cached_tokens", timings->cached_prefix_tokens}};
                usage_body["timings"] = build_timings_json(*timings, completion_tokens);
            }
            json usage = {
                {"id", request_id_}, {"object", "chat.completion.chunk"},
                {"created", created_at_}, {"model", model_name_},
                {"choices", json::array()},
                {"usage", usage_body}
            };
            out.push_back(sse_data(usage.dump()));
        }
        out.push_back(sse_data("[DONE]"));
        break;
    }

    case ApiFormat::ANTHROPIC: {
        if (!active_kind_.empty()) {
            out.push_back(sse_event("content_block_stop",
                json({{"type", "content_block_stop"}, {"index", block_index_}}).dump()));
            active_kind_.clear();
        }
        const char * stop_reason = degenerate ? "max_tokens"
            : !tool_calls_.empty() ? "tool_use"
            : fr == "length" ? "max_tokens" : "end_turn";
        json anth_usage = {{"output_tokens", completion_tokens}};
        if (timings) {
            anth_usage["timings"] = build_timings_json(*timings, completion_tokens);
        }
        json msg_delta = {
            {"type", "message_delta"},
            {"delta", {{"stop_reason", stop_reason}, {"stop_sequence", nullptr}}},
            {"usage", anth_usage}
        };
        if (thinking_opt_in_) {
            msg_delta["finish_details"] = build_finish_details_json(
                *this, completion_tokens, budget_forced_close, degenerate);
        }
        out.push_back(sse_event("message_delta", msg_delta.dump()));
        // message_stop
        out.push_back(sse_event("message_stop",
            json({{"type", "message_stop"}}).dump()));
        break;
    }

    case ApiFormat::RESPONSES: {
        // Close any open reasoning / message item (or emit an empty message item
        // if no message item was opened in this turn).
        close_responses_message(out);
        json final_output = json::array();
        for (const auto & item : resp_emitted_items_) {
            if (!item.is_null()) final_output.push_back(item);
        }

        // response.completed, or response.incomplete when the turn hit the
        // output-token cap, tool calls or not.
        json resp_usage = {
            {"input_tokens", prompt_tokens_},
            {"output_tokens", completion_tokens},
            {"total_tokens", prompt_tokens_ + completion_tokens},
            {"output_tokens_details", {
                {"reasoning_tokens", counts.reasoning}
            }}
        };
        if (timings) {
            resp_usage["input_tokens_details"] = {{"cached_tokens", timings->cached_prefix_tokens}};
            resp_usage["timings"] = build_timings_json(*timings, completion_tokens);
        }
        json shell = {
            {"id", request_id_}, {"object", "response"},
            {"created_at", created_at_},
            {"model", model_name_},
            {"output", final_output},
            {"output_text", accumulated_content_},
            {"usage", resp_usage}
        };
        const bool resp_incomplete = hit_output_cap_ || inc_truncated_call_;
        const char * incomplete_reason = hit_output_cap_ ? "max_output_tokens" : "content_filter";
        set_responses_status(shell, resp_incomplete, incomplete_reason);
        out.push_back(format_responses_event(
            resp_incomplete ? "response.incomplete" : "response.completed",
            {{"response", shell}}));
        break;
    }

    default:
        out.push_back(sse_data("[DONE]"));
        break;
    }

    return out;
}

std::vector<std::string> SseEmitter::emit_error(
        const ResponseError & error) {
    if (terminal_) return {};
    terminal_ = true;
    finish_reason_ = "error";

    switch (format_) {
    case ApiFormat::OPENAI_CHAT:
    case ApiFormat::COMPLETIONS:
        return {
            sse_data(build_error_response(format_, error, request_id_).dump()),
            sse_data("[DONE]"),
        };

    case ApiFormat::ANTHROPIC:
        return {sse_event(
            "error",
            build_error_response(format_, error, request_id_).dump())};

    case ApiFormat::RESPONSES: {
        json shell = {
            {"id", request_id_},
            {"object", "response"},
            {"created_at", created_at_},
            {"status", "failed"},
            {"model", model_name_},
            {"output", json::array()},
            {"error", {
                {"code", error.code},
                {"message", error.message},
            }},
        };
        return {format_responses_event(
            "response.failed", {{"response", std::move(shell)}})};
    }
    }

    return {};
}

std::string SseEmitter::finish_reason() const {
    return finish_reason_;
}

}  // namespace luce::common

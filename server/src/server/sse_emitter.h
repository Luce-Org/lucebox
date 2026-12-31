// SSE stream emitter — format-specific SSE event sequences.
//
// Encapsulates the streaming state machine (reasoning/content/tool_buffer modes)
// and emits correctly formatted SSE events for OpenAI, Anthropic, and Responses APIs.

#pragma once

#include "tool_parser.h"
#include "tool_memory.h"
#include "api_types.h"
#include "response_error.h"
#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace luce::common {

using json = nlohmann::json;

// Stream state machine modes
enum class StreamMode { REASONING, CONTENT, TOOL_BUFFER };

struct CompletionTokenCounts {
    int total = 0;
    int reasoning = 0;
    int content = 0;
};

// Per-request generation timings surfaced under `usage.timings` in every
// response shape (OpenAI Chat Completions, Anthropic Messages, OpenAI
// Responses). See docs/specs/thinking-budget.md §6.3.
//
// `prefill_s` and `decode_s` come straight from GenerateResult. Cache fields
// describe the effective prompt seen by the backend, after any PFlash
// rewrite, so benchmarks can distinguish a real prefix restore from a merely
// fast cold prefill.
struct GenTimings {
    double prefill_s            = 0.0;
    double decode_s             = 0.0;
    bool   cache_hit            = false;
    int    cached_prefix_tokens = 0;
    int    prefilled_tokens     = 0;
    int    effective_prompt_tokens = 0;
    bool   agent_turn_cache_hit = false;
    // PFlash compression details (compress time, kept/served tokens, the
    // multi-turn view and drafter-session outcome); null when not compressed.
    nlohmann::json pflash;
    // Last: the positional initializers end at pflash. The wait for admission (the slot scheduler's Deferred retries), not in prefill_s.
    double queue_s              = 0.0;
};

// Build the `timings` sub-object emitted under `usage`.
//   prefill_ms              = prefill_s * 1000.0  (1 decimal)
//   queue_ms                = queue_s   * 1000.0  (1 decimal), the wait for admission, not in prefill_ms
//   decode_ms               = decode_s  * 1000.0  (1 decimal)
//   decode_tokens_per_sec   = completion_tokens / decode_s (0.0 when
//                              decode_s == 0 to avoid div-by-zero on
//                              prefill-only / count_tokens responses)
//   cache_hit               = whether a prefix snapshot was restored
//   cached_prefix_tokens    = effective-prompt tokens supplied by that snapshot
//   prefilled_tokens        = effective-prompt tokens computed for this request
//   effective_prompt_tokens = total prompt tokens seen by the backend
nlohmann::json build_timings_json(const GenTimings & t, int completion_tokens);

// The Responses API output items of a completed turn, shared by the stream's
// response.completed and the non-streaming response: optional reasoning item
// first (when non-empty), then the assistant message (its text, possibly empty),
// then one function_call item per call.
nlohmann::json responses_output_items(const std::string & message_id,
                                      const std::string & text,
                                      const std::vector<ToolCall> & calls,
                                      const std::string & reasoning = "",
                                      const std::string & reasoning_id = "");

// Sets a Responses API response object's terminal status. A turn that hit
// the output-token cap is "incomplete" with incomplete_details.reason
// "max_output_tokens" (the OpenAI Responses contract; clients retry on it),
// any other turn is "completed".
void set_responses_status(nlohmann::json & response, bool incomplete,
                          const char * incomplete_reason = "max_output_tokens");

// A boolean stream_options.include_usage set by an OpenAI Chat client.
std::optional<bool> openai_stream_include_usage(const json & request);

// Manages SSE streaming for a single request.
class ChatCodec;

class SseEmitter {
public:
    SseEmitter(ApiFormat format,
               const std::string & request_id,
               const std::string & model_name,
               int prompt_tokens,
               const json & tools,
               ToolMemory * tool_memory,
               const std::vector<std::string> & stop_sequences = {},
               bool started_in_thinking = false,
               bool tool_calls_allowed = true);

    void set_openai_stream_usage(std::optional<bool> include_usage) {
        openai_include_usage_ = include_usage;
    }

    // The request's grammar admits JSON or a call in the model's own syntax: a
    // reply that begins with JSON is the answer, not a call's bare arguments,
    // and no call or thinking follows. A string in it can name their tags.
    void set_json_answer(bool on) { json_answer_ = on; }
    bool in_json_answer() const { return in_json_answer_; }

    // A stripped-Laguna zero-argument call is just the bare declared tool
    // name (the <tool_call> wrapper is a special token removed before the
    // emitter). Enable for that model family only; otherwise a plain reply
    // equal to a tool name must remain text.
    void set_bare_tool_name_call(bool on) { bare_tool_name_call_ = on; }

    // Emit the initial SSE events (role delta, message_start, etc.)
    // Returns the formatted SSE strings to send.
    std::vector<std::string> emit_start();

    // Process a text token and return SSE chunks to send. `think_tag`: the
    // piece is a thinking-boundary token ("<think>" or "</think>\n", from
    // classify_generated_token's kThinkTag).
    std::vector<std::string> emit_token(const std::string & piece, bool think_tag = false);

    // The vocabulary has thinking-boundary tokens (think_close_token): only
    // they open and close the thinking, and "<think>" or "</think>" spelled in
    // ordinary pieces stay text, as the codec shows them in a message
    // (RenderedPrompt::markup). A buffered tool call still splits on the text.
    void set_think_tags_are_tokens(bool on) { think_tags_are_tokens_ = on; }

    // The architecture's raw thinking-boundary tokens (NemoChonk's
    // "[THINK]" / "[/THINK]" control tokens). classify_generated_token maps
    // them to the canonical <think> / </think> form; the raw strings also let
    // a marker split across text pieces still switch modes.
    void set_think_token_markers(std::string open, std::string close) {
        think_open_marker_ = std::move(open);
        think_close_marker_ = std::move(close);
    }
    const std::string & think_open_marker() const { return think_open_marker_; }
    const std::string & think_close_marker() const { return think_close_marker_; }

    // Flush remaining buffered content and emit final events.
    // `completion_tokens` is the total token count. `timings`, when
    // non-null, is folded into the terminal `usage` block (OpenAI:
    // usage chunk; Anthropic: message_delta usage; Responses:
    // response.completed usage). Pass nullptr to suppress, matching
    // the pre-timings API for unit tests that don't exercise that
    // shape. ended_on_eos keeps EOS-at-cap completions classified as "stop"
    // instead of "length". A degenerate decode (the repetition watchdog
    // closed it) finishes as "length", the reply being unreliable.
    std::vector<std::string> emit_finish(int completion_tokens,
                                         const GenTimings * timings = nullptr,
                                         int generation_cap = -1,
                                         bool ended_on_eos = false,
                                         bool degenerate = false,
                                         bool budget_forced_close = false);

    // Emit the selected API's terminal failure sequence. Error and success
    // terminals are mutually exclusive; repeated terminal calls are no-ops.
    std::vector<std::string> emit_error(const ResponseError & error);

    void set_thinking_opt_in(bool on) { thinking_opt_in_ = on; }
    bool thinking_opt_in() const { return thinking_opt_in_; }
    const std::string & reasoning_item_id() const { return rs_item_id_; }
    int reasoning_token_count() const { return reasoning_token_count_; }
    int content_token_count() const { return content_token_count_; }
    bool has_incomplete_tool_call() const { return inc_truncated_call_; }
    const std::vector<json> & responses_items() const { return resp_emitted_items_; }

    // Get the finish_reason for non-streaming responses.
    std::string finish_reason() const;

    // Check if a stop sequence was hit (signals caller to stop generation).
    bool stop_hit() const { return stop_hit_; }

    // Whether generation ran into generation_cap (after emit_finish): not
    // ended by EOS or a stop sequence. A reply with tool calls can hit it too.
    bool hit_output_cap() const { return hit_output_cap_; }

    // Get accumulated content (for non-streaming).
    const std::string & accumulated_text() const { return accumulated_content_; }

    // Exact model text before structured tool-call normalization.
    const std::string & accumulated_raw() const { return accumulated_raw_; }

    // Get the parsed tool calls (after emit_finish).
    const std::vector<ToolCall> & tool_calls() const { return tool_calls_; }

    // True when the reply carried tool-call syntax that produced no call this
    // request was allowed to make (an undeclared name, or a body the parser
    // could not read), so the text was dropped instead of sent as content.
    bool dropped_tool_call() const { return dropped_tool_call_; }

    // Valid tool names dropped because they were not declared in `tools_`.
    const std::vector<std::string> & dropped_tool_names() const { return dropped_tool_names_; }

    // Get the reasoning text (after emit_finish).
    const std::string & reasoning_text() const { return reasoning_text_; }

    // Current stream mode — callers tracking per-mode token counts use
    // this to attribute a token to either REASONING or CONTENT. Sampled
    // before each emit_token() call so tokens that span a </think>
    // transition are attributed to the mode they entered with.
    StreamMode mode() const { return mode_; }

    // Zero-based index of the first emit_token() call that produced
    // CONTENT-mode output (i.e., the first token after the model's
    // natural `</think>`). Returns -1 if the model never closed
    // `<think>` and the emitter stayed in REASONING for the whole
    // stream.
    //
    // Callers use this to split a single phase-1 token vector into
    // its reasoning prefix and content suffix when the model
    // self-closed mid-stream: `finish_details.thinking_tokens` =
    // first_content_token_index() (or the full size if -1), the
    // remainder counts as content. Equivalent to the per-call
    // bump_count(mode()) tracking but pushed into the emitter so
    // both streaming and non-streaming response builders can read
    // the same split. (Codex r1 P2 follow-up.)
    int first_content_token_index() const { return first_content_token_index_; }

    // Total number of emit_token() calls observed so far. Used in
    // tandem with first_content_token_index() to compute the
    // content-token count without depending on the caller's own
    // counter; the difference is the natural-close content suffix.
    int emit_token_count() const { return emit_token_count_; }

    // Discard a model-emitted Bailing tool block when the request did not
    // declare tools, or the reply may not call them. Returns true for every
    // token from <tool_call> through </tool_call>, including the delimiters.
    bool suppress_undeclared_tool_protocol_token(
        const std::string & raw_token);

    // Inkling 2 sub-message protocol state (<|message_model|> [name]
    // <|content_thinking| | <|content_text|> | <|content_invoke_tool_json|>>
    // ... <|end_message|>). Returns 0 if the token is not Inkling protocol,
    // 1 to skip, 2 to emit `out_text` as text, 3 to emit `out_text` as a
    // thinking-boundary tag.
    int consume_inkling_protocol_token(
        const std::string & raw_token,
        const std::string & piece_text,
        std::string & out_text);

    // Muse Glimmer turn envelope: the model generates
    // "start|>assistant to=<recipient><|message|>" as ordinary text tokens
    // (only the "...|>" specials are single tokens). When the Muse Glimmer
    // codec is active, this strips the envelope: the recipient header and
    // "message|>" open a turn, "eot|>" / "eom|>" close it. Returns 0 when not
    // Muse protocol, 1 to skip, 2 to emit `out_text` as content, 3 to emit a
    // thinking-boundary tag.
    int consume_muse_envelope_token(const std::string & raw_token,
                                    const std::string & piece_text,
                                    std::string & out_text);

    // Read tool calls with the chat codec's parser (the reverse of its
    // template) before the heuristic one. Null: the heuristic parser only.
    void set_chat_codec(const ChatCodec * codec);

    // Gemma 4, which has no chat codec, writes its calls behind the thinking as
    // <|tool_call>call:NAME{key:<|"|>text<|"|>}<tool_call|> and ends the reply
    // with <|tool_response>. `forced`: the request requires a call.
    void set_gemma_tool_calls(bool on, bool forced);
    // The tokens of such calls. Returns 0 if the token is none of them, 1 to
    // skip it, 2 to emit `out_text` as text.
    int consume_gemma_call_token(
        const std::string & raw_token,
        const std::string & piece_text,
        std::string & out_text);

    // Forget an open suppressed block before the same tokens are classified
    // again from the start (the non-streaming replay).
    void restart_tool_protocol_suppression() {
        suppress_undeclared_tool_protocol_ = false;
        suppress_inkling_tool_ = false;
        inkling_header_ = false;
        inkling_header_name_.clear();
        muse_envelope_ = MuseEnvelope::kNone;
        muse_envelope_recipient_.clear();
        muse_envelope_header_.clear();
        muse_envelope_stage_ = 0;
        gemma_opener_ = gemma_call_ = gemma_string_ = gemma_handed_over_ = false;
        if (gemma_tool_calls_) codec_extra_tool_openers_.clear();
    }

private:
    // Format helpers
    std::string format_openai_delta(const json & delta, const char * finish = nullptr);
    std::string format_anthropic_event(const std::string & event_type, const json & data);
    std::string format_responses_event(const std::string & event_type, const json & data);

    // Emit a content delta (format-specific).
    void emit_content_delta(std::vector<std::string> & out, const std::string & text);

    // Emit a reasoning/thinking delta (format-specific).
    void emit_reasoning_delta(std::vector<std::string> & out, const std::string & text);

    // Responses API item lifecycle helpers.
    void close_responses_reasoning(std::vector<std::string> & out);
    void close_responses_message(std::vector<std::string> & out);
    void record_responses_item(int output_index, json item);

    // Incremental tool-call streaming helpers.
    enum class IncToolFormat { NONE, QWEN, DSML, LAGUNA, JSON_WRAP };
    enum class IncToolState {
        HEADER,
        PARAM_SEEK,
        PARAM_STR,
        PARAM_NONSTR,
        PARAM_LOOKAHEAD,
        PARAM_QUOTED_HOLD,
        DSML_INVOKE_SEEK,
        JSON_STREAM_ARGS,
        JSON_AFTER_ARGS,
        AFTER_CALL,
    };
    bool try_start_incremental_tool(std::vector<std::string> & out, const std::string & slice);
    void run_incremental_tool(std::vector<std::string> & out, bool at_eof = false);
    void fallback_to_tool_buffer();
    void emit_tool_call_start(std::vector<std::string> & out, const std::string & call_id,
                              const std::string & name, int call_idx);
    void emit_tool_call_arg_delta(std::vector<std::string> & out, const std::string & fragment,
                                  int call_idx);
    void emit_tool_call_finish_events(std::vector<std::string> & out, int output_index,
                                      const std::string & call_id, const std::string & name,
                                      const std::string & arguments, bool completed);
    void emit_tool_call_end(std::vector<std::string> & out, bool completed);

    // Emit the text the tool parser left around the calls in tool_buffer_.
    void emit_tool_buffer_text(std::vector<std::string> & out, const std::string & text);
    void emit_thinking_then_content(std::vector<std::string> & out, const std::string & reasoning,
                                    const std::string & content);

    // Run the state machine over window_.
    void run_window(std::vector<std::string> & out);
    // Position and byte length of the first text thinking marker in window_
    // (canonical form when text tags switch modes, plus the architecture's
    // configured raw marker strings). npos, 0 when none.
    std::pair<size_t, size_t> find_text_think_tag(const char * canonical,
                                                  size_t canonical_len,
                                                  const std::string & raw_marker) const;
    // Whether text can be one: not where the tags are tokens, nor in JSON.
    bool text_think_tags() const { return !think_tags_are_tokens_ && !in_json_answer_; }
    std::pair<size_t, size_t> find_text_think_open() const;
    std::pair<size_t, size_t> find_text_think_close() const;
    size_t think_marker_holdback() const;
    // A thinking-boundary token (`tag`), after the held-back text `before`.
    void take_think_tag(std::vector<std::string> & out, const std::string & before, const std::string & tag);

    // SSE data line
    static std::string sse_data(const std::string & json_str);
    static std::string sse_event(const std::string & type, const std::string & json_str);

    ApiFormat    format_;
    std::string  request_id_;
    std::string  model_name_;
    int          prompt_tokens_;
    json         tools_;
    std::optional<bool> openai_include_usage_;
    // False under tool_choice "none": tool syntax is still detected and
    // parsed against tools_, and the calls are dropped at finish.
    bool         tool_calls_allowed_;
    const ChatCodec * chat_codec_ = nullptr;
    ToolMemory * tool_memory_;

    StreamMode   mode_;
    bool         think_tags_are_tokens_ = false;
    std::string  think_open_marker_;
    std::string  think_close_marker_;
    bool         bare_tool_name_call_ = false;
    bool         json_answer_ = false;
    bool         in_json_answer_ = false;
    bool         tool_from_reasoning_ = false;
    bool         tool_buffer_in_reasoning_ = false;
    size_t       reasoning_think_close_pos_ = std::string::npos;
    bool         suppress_undeclared_tool_protocol_ = false;
    bool         suppress_inkling_tool_ = false;
    bool         inkling_header_ = false;
    std::string  inkling_header_name_;
    // Muse Glimmer envelope state (only active with the muse-glimmer codec).
    enum class MuseEnvelope { kNone, kHeader, kBody };
    MuseEnvelope muse_envelope_ = MuseEnvelope::kNone;
    std::string  muse_envelope_recipient_;
    std::string  muse_envelope_header_;
    int          muse_envelope_stage_ = 0;
    std::string  window_;           // holdback buffer
    // Incomplete trailing UTF-8 bytes from the previous token piece.
    // BPE tokens can split a multi-byte codepoint (emoji arrive as two
    // 2-byte halves); sanitizing halves independently turned every such
    // codepoint into two U+FFFD. The tail is carried into the next piece.
    std::string  utf8_tail_;
    std::string  tool_buffer_;      // accumulated tool text
    bool         tool_buffer_fallback_to_content_ = false;
    bool         dropped_tool_call_ = false;
    std::vector<std::string> dropped_tool_names_;
    std::string  accumulated_content_;
    std::string  accumulated_raw_;  // all raw text for tool memory
    std::string  reasoning_text_;
    std::vector<ToolCall> tool_calls_;

    // Anthropic block tracking
    int          block_index_ = 0;
    std::string  active_kind_;  // "thinking" or "text"

    // Strip leading <think> tag from reasoning (ds4 pattern).
    bool         checked_think_prefix_ = false;

    // Track the index (in emit_token calls) at which CONTENT mode
    // first started, and the total emit_token call count. Used by
    // http_server to derive thinking/content token counts from the
    // emitter's REASONING → CONTENT transition. See
    // first_content_token_index() docs.
    int          first_content_token_index_ = -1;
    int          emit_token_count_ = 0;
    int          reasoning_token_count_ = 0;
    int          content_token_count_ = 0;

    // Stop sequences support
    std::vector<std::string> stop_sequences_;
    size_t       stop_holdback_ = 0;  // max length of any stop sequence
    bool         stop_hit_ = false;
    bool         hit_output_cap_ = false;

    int64_t      created_at_;
    std::string  finish_reason_ = "stop";
    bool         terminal_ = false;
    bool         thinking_opt_in_ = false;

    // Responses API state & IDs
    int          resp_seq_ = 0;
    int          resp_output_index_ = 0;
    std::string  rs_item_id_;
    bool         resp_reasoning_open_ = false;
    bool         resp_reasoning_closed_ = false;
    int          resp_reasoning_output_index_ = -1;
    std::string  resp_reasoning_item_text_;
    std::string  msg_item_id_;
    bool         resp_msg_open_ = false;
    bool         resp_msg_closed_ = false;
    int          resp_msg_output_index_ = -1;
    std::string  resp_msg_item_text_;
    std::vector<json> resp_emitted_items_;

    // Incremental tool-call streaming state
    struct JsonBraceScanner {
        int  depth = 0;
        bool in_str = false;
        bool escape = false;
        // Scan `buf` until a matching '}' drops `depth` to 0; returns its index or npos.
        size_t scan_object_end(const std::string & buf);
    };
    struct IncToolStateData {
        bool             active = false;
        IncToolFormat    fmt = IncToolFormat::NONE;
        IncToolState     state = IncToolState::HEADER;
        std::string      buf;
        bool             call_started = false;
        int              resp_output_index = -1;
        std::string      call_id;
        std::string      call_name;
        std::string      accumulated_args;
        std::string      param_key;
        std::string      param_buf;
        bool             param_is_str = false;
        bool             param_prefix_pending = false;
        int              param_count = 0;
        bool             qwen_wrapped = false;
        bool             qwen_saw_fn_tag = false;
        int              qwen_lead_nl = 0; // 0=done, 1=check \r or \n, 2=saw \r wait \n
        bool             laguna_wrapped = false;
        bool             trim_ws = false;
        bool             laguna_lead_ws = false;
        std::string      laguna_ws_hold;
        std::string      dsml_str_attr;
        std::string      param_close_tag;  // XML parameter close tag held in lookahead
        std::string      json_close_tag;   // outer close tag for JSON_WRAP formats
        bool             json_allow_zero_arg = false;
        JsonBraceScanner json_args;
        bool             json_outer_closed = false;
        JsonBraceScanner json_outer;
        std::string      json_outer_tail;
        std::string      pending_tail;
        std::string      lookahead_ws;
        std::string      qhold_tail;
        std::string      qhold_close;
        std::string      qhold_ws;
        size_t           qhold_scan = 0;
        int              quote_depth = 0;
        int              quote_tc_depth = 0;
        size_t           scan_pos = 0;
        bool             skipping_undeclared = false;

        bool can_exit_on_think_tag() const {
            return active &&
                   (state == IncToolState::AFTER_CALL ||
                    (fmt == IncToolFormat::LAGUNA && !laguna_wrapped &&
                     state == IncToolState::PARAM_LOOKAHEAD));
        }
    };
    // Stream-lifetime incremental counters (persist across sequential calls / resets).
    bool             inc_any_call_started_ = false;
    int              inc_call_idx_ = 0;
    bool             inc_truncated_call_ = false;
    IncToolStateData inc_;

    // Codec-scoped tool-call openers (e.g. NemoChonk's "[TOOL_CALLS]") that
    // are not part of the generic XML opener table.
    std::vector<std::string> codec_extra_tool_openers_;
    bool gemma_tool_calls_ = false;
    bool gemma_call_forced_ = false;
    bool gemma_opener_ = false;       // held back until it is known what it opens
    bool gemma_call_ = false;         // a call was opened
    bool gemma_string_ = false;       // inside one of its strings
    bool gemma_handed_over_ = false;  // the reply waits for the results of its calls
    bool find_tool_start(const std::string & text, size_t & pos) const;
    size_t tool_holdback() const;

    // Longest tool/reasoning opener minus one, retained so an opener split
    // across streamed tokens is still recognized on the next token.
    static constexpr size_t BASE_HOLDBACK = 15;  // len("<parameter name=") - 1
};

CompletionTokenCounts emitter_token_counts(const SseEmitter & emitter, int total_tokens);

nlohmann::json build_finish_details_json(const SseEmitter & emitter,
                                         bool budget_forced_close,
                                         bool degenerate_decode_close);

std::string escape_for_logging(const std::string & s);

}  // namespace luce::common

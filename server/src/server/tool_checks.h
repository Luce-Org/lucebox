// Tool-use checks: the model looks at its own agent turn before it goes out.
//
// For an OpenAI chat request that carries tools, the server
//   1. adds short working rules to the system message and turns thinking on,
//      unless the client chose a thinking setting itself;
//   2. re-asks once when a reply carried tool-call syntax that produced no
//      callable call - it named a tool the request never declared, or its
//      arguments did not parse: the call was dropped, so the model is told
//      which tools this session has and asked to make a call that can run;
//   3. re-plans a turn that calls two or more different tools at once: the
//      calls would run together, so the model is asked to make now only the
//      ones that need nothing from the others;
//   4. checks a final answer given after tool results, once per user request:
//      the model goes through the request part by part, and its new turn is
//      kept only if it makes tool calls that have not already failed;
//   5. draws an empty reply again, the same request without a note, up to
//      twice: a turn that ended with no text and no call (often inside its
//      thinking) gives the agent nothing to run, and agents take it as the
//      final answer;
//   6. if the model calls a tool when tool_choice is "none", retry once with
//      a note that tools are unavailable and skip the other tool checks; if
//      the retry still calls one, its calls are dropped and its text is the
//      answer, so no tool call reaches the client.
//
// Every pass is the same model on the same cached conversation; there is no
// second model and nothing specific to one model family. The functions below
// only read and build OpenAI chat JSON, so they are tested without a model.

#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace luce::common::tool_checks {

using json = nlohmann::json;

// Thinking effort for a request that did not choose a thinking setting.
extern const char kEffort[];
extern const char kRules[];
extern const char kReplanNote[];
extern const char kFinalNote[];
extern const char kNoToolsNote[];

// Ids of the tool calls a final check added, so the next final answer of the
// same user request goes out as is. The ids stay as the model made them, so
// tool memory still replays the turn exactly. Bounded: the oldest ids go first.
class CheckedCalls {
public:
    explicit CheckedCalls(size_t capacity = 4096) : capacity_(capacity) {}

    void add(const json & calls);
    // An assistant message after the last user message made one of these calls.
    bool since_last_user(const json & messages) const;

private:
    mutable std::mutex mu_;
    size_t capacity_;
    std::deque<std::string> order_;
    std::unordered_set<std::string> ids_;
};

// The request gets checks: it has tools, the server has checks on, and the
// client did not set "tool_checks": false (top level or extra_body).
bool requested(const json & body, bool server_default);

bool tool_choice_is_none(const json & tool_choice);
bool tools_off(const json & body);

// Whether a reply may call the request's tools: not under tool_choice "none".
// The emitter drops a call the model makes anyway, so no tool call reaches the
// client, with or without tool checks. A tool-checks pass keeps its calls:
// rule 4 has to see that call to retry.
bool tool_calls_allowed(const json & tool_choice, bool checks_pass);

// The request the model answers: rules added to the system message, thinking
// on at `effort` unless the client chose, non-streaming, and checks off so the
// inner request takes the plain path.
json agent_request(const json & body, const std::string & effort);

// `request` continued with the model's `reply` and a note from the server.
json with_note(const json & request, const json & reply, const char * note);
json with_note(const json & request, const json & reply, const std::string & note);

// Note for a turn whose tool call was dropped, either because it named a tool
// the request never declared or because its arguments did not parse: lists the
// tools that do exist (and names any undeclared tool(s) in `dropped_names`)
// and asks for a call that can run.
std::string dropped_call_note(const json & request,
                              const std::vector<std::string> & dropped_names = {});

// The assistant message of a chat.completion response, or nullptr.
json * reply_message(json & response);
// How many times an empty reply is drawn again.
constexpr int kEmptyRedraws = 2;
// How many times a reply whose tool call was dropped is retried with a note.
constexpr int kDroppedCallRetries = 2;
// The model ended its turn (finish_reason "stop") with no text and no call.
bool empty_reply(const json & response);
// `request` to draw again for the `draw`th time: a seed the client set moves
// on by `draw`, so the sample can differ. The log says empty=redrawn|kept.
json redraw(const json & request, int draw);

// The reply calls two or more different tools.
bool needs_replan(const json & reply);

// Returns true if the reply calls a tool even though the request set
// tool_choice "none".
bool needs_tool_free_reply(const json & body, const json & reply);

// Removes the tool calls from the reply of a chat.completion response, so it
// goes out as a plain answer with finish_reason "stop".
void drop_calls(json & response);

// The reply is a final answer after tool results, does not end by asking the
// user something, and no check has added work since the last user message.
bool needs_final_check(const json & messages, const json & reply,
                       const CheckedCalls & checked);

// The calls of `reply` that did not already fail earlier in `messages`. A call
// failed when its tool result says so by its shape (an "error" field, a false
// "success", a failed "status", or text starting with "error"), not when the
// result merely mentions an error.
json fresh_calls(const json & messages, const json & reply);

// A chat.completion response as the SSE events a streaming client expects.
// `include_reasoning` and `include_role` allow callers that streamed role or
// reasoning_content live to emit only the remaining checked deltas.
std::string as_sse(const json & response,
                   bool include_reasoning = true,
                   bool include_role = true,
                   std::optional<bool> include_usage = std::nullopt);
inline std::string as_sse(const json & response, std::optional<bool> include_usage) {
    return as_sse(response, /*include_reasoning=*/true, /*include_role=*/true, include_usage);
}

}  // namespace luce::common::tool_checks

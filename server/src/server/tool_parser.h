// Tool call parser — extracts structured tool calls from generated text.
//
// Supports 12 detection patterns:
//   1. <tool_call><function=name>...</function></tool_call>  (Qwen XML)
//   2. <function=name>...</function>                          (bare function XML)
//   3. <function=name(k="v")></function>                      (function signature)
//   4. <name><parameter=k>v</parameter></function>            (bare tool tag)
//   5. <parameter name="name">...</function>                  (attribute XML)
//   6. <funcname>name<parameter=k>v</parameter></function>    (malformed XML)
//   7. <function name><parameter=k>v</parameter></function>   (malformed XML)
//   8. <tool_code>{...JSON...}</tool_code>                    (tool_code wrapper)
//   9. call:<ns>?<verb>{relaxed-JSON-args}                    (gemma plain-text)
//  10. Bare JSON objects  {"name":..., "arguments":...}       (raw JSON)
//  11. Whole-response JSON args for one declared tool          {"arg":...}
//  12. <|tool_call>call:name{k:<|"|>v<|"|>}<tool_call|>       (Gemma 4, its own format)

#pragma once

#include <nlohmann/json.hpp>
#include <cstddef>
#include <map>
#include <string>
#include <vector>
#include <utility>

namespace luce::common {

using json = nlohmann::json;

// What a Gemma 4 call opens with. Not in tool_call_openers: a reply of another
// model that starts with it quotes the format.
inline constexpr char GEMMA_CALL_OPEN[] = "<|tool_call>call:";

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;  // JSON string
};

struct ToolParseResult {
    std::string cleaned_text;
    std::vector<ToolCall> tool_calls;
    // Valid tool names rejected because they were not declared in `tools`.
    std::vector<std::string> undeclared_tools;
    // The text only quotes calls: it is an answer, and cleaned_text is all of it.
    bool quoted = false;
};

// Find the first supported tool-call opener in streamed text. In addition to
// the built-in compatibility forms, this recognizes `<DECLARED_TOOL>` so the
// streaming emitter and final parser agree on bare tool-name syntax, plus any
// codec-specific openers supplied in `extra_openers` (such as NemoChonk's
// `[TOOL_CALLS]`).
bool find_tool_syntax_start(const std::string & text, const json & tools,
                            size_t & pos,
                            const std::vector<std::string> & extra_openers = {});

// The literal openers find_tool_syntax_start recognizes (declared tools'
// `<NAME>` included): text starting with one of them is a tool call.
std::vector<std::string> tool_call_openers(const json & tools);

// Number of trailing bytes the streaming emitter must retain to recognize an
// opener split across token boundaries.
size_t tool_syntax_holdback(const json & tools,
                            const std::vector<std::string> & extra_openers = {});

// A fresh tool-call ID ("call_" + 24 hex digits).
std::string new_tool_call_id();

// Read a string property from a JSON object without throwing when the key is
// missing, null, or another type (nlohmann::json::value<std::string>() throws
// type_error when the key is present with value null).
template <typename Json>
inline std::string tool_json_string(const Json & obj, const char * key) {
    if (!obj.is_object()) return {};
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_string()) return {};
    return it->template get<std::string>();
}

// Extract the inner function schema object from either OpenAI wrapped format
// ({"type": "function", "function": {...}}) or flat Anthropic/Responses format
// ({"name": "...", ...}). Returns nullptr for non-objects or a non-object
// "function" field.
template <typename Json>
inline const Json * tool_function_object(const Json & tool) {
    if (!tool.is_object()) return nullptr;
    const auto it = tool.find("function");
    if (it != tool.end()) {
        return it->is_object() ? &(*it) : nullptr;
    }
    return &tool;
}

// Return the declared non-empty string name of a tool definition, or "" when
// the entry is null, non-object, or lacks a non-empty string name.
template <typename Json>
inline std::string tool_definition_name(const Json & tool) {
    const Json * fn = tool_function_object(tool);
    return fn ? tool_json_string(*fn, "name") : std::string();
}

// True when `tools` is an array containing at least one tool definition with
// a non-empty string name.
template <typename Json>
inline bool has_declared_tool(const Json & tools) {
    if (!tools.is_array()) return false;
    for (const auto & tool : tools) {
        if (!tool_definition_name(tool).empty()) return true;
    }
    return false;
}

// Filter a raw "tools" JSON value to an array of well-formed tool entries
// (each an object with a non-empty string name). Non-array values (including
// null) normalize to an empty array. Works for both nlohmann::json and
// nlohmann::ordered_json.
template <typename Json>
inline Json sanitize_tool_definitions(const Json & tools) {
    Json out = Json::array();
    if (!tools.is_array()) return out;
    for (const auto & tool : tools) {
        if (!tool_definition_name(tool).empty()) {
            out.push_back(tool);
        }
    }
    return out;
}

// The functions a request declares in namespaces: {"type": "namespace", "name",
// "description", "tools": [...]} in the Responses API. Codex sends the tools of
// each MCP server that way, and those for its sub-agents. A model calls a
// function by one name, so each is declared to it on its own, under a name that
// joins the two; the client gets them back apart.
class ToolNamespaces {
public:
    struct Function {
        std::string ns, name;     // as the client declared them
        std::string description;  // the namespace's
    };

    // `separator`: what the model's template puts between the two names, if it
    // has a form for namespaces and shows their descriptions (Muse: "."). Null
    // for the other templates.
    explicit ToolNamespaces(const char * separator = nullptr)
        : native_(separator != nullptr), separator_(separator ? separator : "__") {}

    // `tools` with the functions of each namespace in its place.
    template <typename Json> Json declare(const Json & tools);

    // The function declared to the model as `name`; null for one outside of
    // the namespaces.
    const Function * find(const std::string & name) const;

    // The calls in a Responses API history, named as the model made them.
    void join_call_names(json & messages) const;

private:
    std::string join(const std::string & ns, const std::string & name) const;

    bool native_;
    std::string separator_;
    std::map<std::string, Function> functions_;  // by the name the model knows
};

// The parameter schemas (`properties`) of declared tool `name`; {} if none.
json tool_parameter_properties(const json & tools, const std::string & name);

// True when `tools` is empty/null or contains a declared tool named `name`.
// An empty name matches nothing once a tool list is present: a JSON null
// name reads as "" and must not count as declared.
bool is_tool_allowed(const json & tools, const std::string & name);

// Coerce a raw parameter string `val` for parameter `key` using schema `props`
// (from tool_parameter_properties). When `python_literals` is true (Qwen 3.5),
// Python's True/False/None are also recognized for boolean/null types.
json coerce_tool_param_value(const std::string & val, const std::string & key,
                             const json & props, bool python_literals = false);

// Canonical Qwen parameter value conversion shared by ChatCodec and SseEmitter:
// respects type lists (e.g. ["string", "integer"]), anyOf/oneOf/allOf, enum,
// and const constraints.
nlohmann::ordered_json qwen_parameter_value(const std::string & text,
                                            const json & properties,
                                            const std::string & key,
                                            bool python_literals = false);

// True only when qwen_parameter_value() is guaranteed to emit a JSON string
// for any value of `key` under `properties` (safe to stream string fragments
// before the closing tag arrives).
bool qwen_schema_guarantees_string(const json & properties,
                                   const std::string & key);

// Whether a tool-call value quotes a call that is still open. A value is raw
// text in the XML-like formats and may hold a whole call (a command that
// writes a test of a tool-call parser): a close tag inside that quoted call is
// text. Counts `open` and `close` tags from `from` up to a point that only
// moves forward, so a scan over a value's candidate ends stays one pass.
class QuotedCall {
public:
    QuotedCall(const std::string & text, size_t from, std::string open, std::string close);
    // True when text[from, to) holds more `open` than `close` tags. `to` must
    // not decrease between calls.
    bool open_before(size_t to);
    // Reset nesting depth at a new forward-moving start position `from`,
    // reusing cached delimiter positions when they are still at or past `from`.
    void reset(size_t from);

private:
    const std::string & text_;
    std::string open_, close_;
    size_t floor_open_, floor_close_;
    size_t next_open_, next_close_;
    long depth_ = 0;
};

// Parse tool calls from generated text. `tools` is the tool definitions
// (used for type coercion and allow-list filtering). May be null/empty.
// `handed_over`: the reply ends where Gemma 4 waits for the results of its
// calls, so it makes them, whatever text goes with them.
ToolParseResult parse_tool_calls(const std::string & text,
                                 const json & tools = json(),
                                 bool handed_over = false);

}  // namespace luce::common

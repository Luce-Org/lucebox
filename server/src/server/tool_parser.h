// Tool call parser — extracts structured tool calls from generated text.
//
// Supports 11 detection patterns:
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

#pragma once

#include <nlohmann/json.hpp>
#include <cstddef>
#include <string>
#include <vector>
#include <utility>

namespace luce::common {

using json = nlohmann::json;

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

// True when the entry is an OpenAI tool namespace grouping member functions.
template <typename Json>
inline bool tool_is_namespace(const Json & tool) {
    return tool.is_object() && tool_json_string(tool, "type") == "namespace";
}

// Visit every callable function declared by `tools`. Namespace entries
// ({"type":"namespace","name":"ns","tools":[...]}) expose their members under
// the qualified name "ns.member", matching the Muse Glimmer prompt renderer.
template <typename Json, typename Fn>
inline void for_each_tool_function(const Json & tools, Fn && fn) {
    if (!tools.is_array()) return;
    for (const auto & tool : tools) {
        if (tool_is_namespace(tool)) {
            const std::string ns = tool_json_string(tool, "name");
            if (ns.empty() || !tool.contains("tools") || !tool["tools"].is_array()) {
                continue;
            }
            for (const auto & member : tool["tools"]) {
                const Json * fn_obj = tool_function_object(member);
                if (!fn_obj) continue;
                const std::string member_name = tool_json_string(*fn_obj, "name");
                if (member_name.empty()) continue;
                fn(ns + "." + member_name, *fn_obj);
            }
            continue;
        }
        const Json * fn_obj = tool_function_object(tool);
        if (!fn_obj) continue;
        const std::string name = tool_json_string(*fn_obj, "name");
        if (!name.empty()) fn(name, *fn_obj);
    }
}

// Return the declared non-empty string name of a single (non-namespace) tool
// definition, or "" when the entry is null, malformed, a namespace, or lacks
// a non-empty string name.
template <typename Json>
inline std::string tool_definition_name(const Json & tool) {
    if (tool_is_namespace(tool)) return {};
    const Json * fn = tool_function_object(tool);
    return fn ? tool_json_string(*fn, "name") : std::string();
}

// True when `tools` is an array declaring at least one callable function,
// including functions inside a namespace entry.
template <typename Json>
inline bool has_declared_tool(const Json & tools) {
    bool found = false;
    for_each_tool_function(tools, [&](const std::string &, const Json &) {
        found = true;
    });
    return found;
}

// Filter a raw "tools" JSON value to an array of well-formed tool entries.
// Namespace entries are kept when they contain at least one nameable member.
// Non-array values (including null) normalize to an empty array. Works for
// both nlohmann::json and nlohmann::ordered_json.
template <typename Json>
inline Json sanitize_tool_definitions(const Json & tools) {
    Json out = Json::array();
    if (!tools.is_array()) return out;
    for (const auto & tool : tools) {
        if (tool_is_namespace(tool)) {
            const std::string ns = tool_json_string(tool, "name");
            bool has_member = false;
            if (!ns.empty() && tool.contains("tools") && tool["tools"].is_array()) {
                for (const auto & member : tool["tools"]) {
                    const Json * fn_obj = tool_function_object(member);
                    if (fn_obj && !tool_json_string(*fn_obj, "name").empty()) {
                        has_member = true;
                        break;
                    }
                }
            }
            if (has_member) out.push_back(tool);
        } else if (!tool_definition_name(tool).empty()) {
            out.push_back(tool);
        }
    }
    return out;
}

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
ToolParseResult parse_tool_calls(const std::string & text,
                                 const json & tools = json());

}  // namespace luce::common

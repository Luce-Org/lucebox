// Tool call parser implementation.
//
// Seven detection patterns, tried in order:
// 1. <tool_call><function=NAME>...<parameter=K>V</parameter>...</function></tool_call>
// 2. <function=NAME>...params...</function>  (bare, outside tool_call)
// 3. <function=NAME(k="v", ...)></function>  (function-signature style)
// 4. <tool_code>{JSON}</tool_code>
// 5. call:<ns>?<verb>{relaxed-JSON args}    (gemma plain-text emissions)
// 6. Bare JSON objects with name+arguments fields
// 7. Whole-response JSON args for exactly one declared tool
// 8. <TOOL_NAME>...<parameter=K>V</parameter>...</function>  (bare tool tag)
// 9. <parameter name="TOOL"><parameter name="K">V</parameter></function>
// 10. <funcname>TOOL<parameter=K>V</parameter>...</function>
// 11. <function TOOL><parameter=K>V</parameter>...</function>
//
// Pattern 5 runs *before* pattern 6 so that args like
//   call:outer{"name": "inner", "arguments": {}}
// don't get hijacked by the bare-JSON sweep into a spurious `inner` tool
// call. The brace-balanced span pattern 5 records in `removals` shadows
// the inner JSON from pattern 6's view via `overlaps()`.

#include "tool_parser.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#if defined(_WIN32)
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#endif

namespace luce::common {

// ─── Helpers ────────────────────────────────────────────────────────────

static std::string trim_ws(const std::string & v) {
    const char * ws = " \t\r\n";
    const size_t a = v.find_first_not_of(ws);
    if (a == std::string::npos) return std::string();
    const size_t b = v.find_last_not_of(ws);
    return v.substr(a, b - a + 1);
}

static std::string generate_call_id() {
    static std::mutex rng_mu;
    static std::mt19937_64 rng(std::random_device{}());
    static const char hex[] = "0123456789abcdef";
    std::string id = "call_";
    std::lock_guard<std::mutex> lk(rng_mu);
    for (int i = 0; i < 24; i++) {
        id += hex[rng() % 16];
    }
    return id;
}

static const char TOOL_OPEN[] = "<tool_call>";
static const char TOOL_CALLS_OPEN[] = "<tool_calls>";
static const char DSML_PREFIX[] = "<｜DSML｜";
static const char INVOKE_OPEN[] = "<invoke";
static const char FUNCTION_CALL_OPEN[] = "<function_call>";
static const char FUNCTION_CALLS_OPEN[] = "<function_calls>";
static const char ATEM_FUNCTION_CALLS_OPEN[] = "<atem:function_calls>";
static const char FUNCTION_OPEN[] = "<function=";
static const char BARE_FUNCTION_OPEN[] = "<function>";
static const char FUNCTION_SPACE_OPEN[] = "<function ";
static const char FUNCNAME_OPEN[] = "<funcname>";
static const char TOOL_CODE_OPEN[] = "<tool_code>";
static const char ATTRIBUTE_PARAMETER_OPEN[] = "<parameter name=";
static const char ARG_KEY_OPEN[] = "<arg_key>";
static const char INKLING_TOOL_OPEN[] = "<|content_invoke_tool_json|>";

// Parameter names may start with '-': Claude Code's Grep takes -i, -n, -A, -B
// and -C, and a call whose names no pattern matches is dropped whole.
//
// Where an unclosed attribute-style parameter value ends: at a line break that
// is followed by a complete sibling open tag carrying only name/string
// attributes. Anything looser fires on literal tag text inside verbatim values
// (echo '<param>', or XML content such as <param name="x" value="y"/>).
#define SIBLING_PARAM_BOUNDARY \
    R"(\n(?=\s*<(?:｜DSML｜)?(?:param|parameter)\s+)" \
    R"((?:name\s*=\s*["']?-?[A-Za-z_][\w.\-]*["']?(?:\s+string\s*=\s*["']?[^\s"'>]+["']?)?)" \
    R"(|string\s*=\s*["']?[^\s"'>]+["']?\s+name\s*=\s*["']?-?[A-Za-z_][\w.\-]*["']?)\s*>))"



static bool valid_tool_name(const std::string & name) {
    if (name.empty() || name.size() > 64) return false;
    auto is_alpha_or_underscore = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    };
    if (!is_alpha_or_underscore(name.front())) return false;
    for (const char c : name) {
        if (!is_alpha_or_underscore(c) && !(c >= '0' && c <= '9') &&
            c != '.' && c != '-') {
            return false;
        }
    }
    return true;
}

static std::string declared_tool_name(const json & tool) {
    const std::string name = tool_definition_name(tool);
    return valid_tool_name(name) ? name : std::string();
}

// Literal openers of the tool-call forms above. ARG_KEY_OPEN is not one: it
// sits after the tool name it belongs to. FUNCTION_SPACE_OPEN is handled by
// declared_space_function_open_at() so Python reprs such as
// `<function foo at 0x...>` in ordinary prose are not swallowed as tool syntax.
static const char * const TOOL_OPENERS[] = {
    TOOL_OPEN, TOOL_CALLS_OPEN, DSML_PREFIX, INVOKE_OPEN, FUNCTION_CALL_OPEN,
    FUNCTION_CALLS_OPEN, ATEM_FUNCTION_CALLS_OPEN, FUNCTION_OPEN, BARE_FUNCTION_OPEN,
    FUNCNAME_OPEN, TOOL_CODE_OPEN, ATTRIBUTE_PARAMETER_OPEN, INKLING_TOOL_OPEN,
};

static bool declared_tool_open_at(const std::string & text, size_t pos,
                                  const json & tools) {
    if (!tools.is_array()) return false;
    for (const auto & tool : tools) {
        const std::string name = declared_tool_name(tool);
        if (name.empty()) continue;
        const std::string opener = "<" + name + ">";
        if (text.compare(pos, opener.size(), opener) == 0) return true;
    }
    return false;
}

static bool declared_space_function_open_at(const std::string & text, size_t pos,
                                            const json & tools) {
    if (!tools.is_array()) return false;
    static constexpr size_t kPrefixLen = sizeof("<function") - 1;
    if (text.compare(pos, kPrefixLen, "<function") != 0) return false;
    auto is_space = [](char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    };
    size_t cursor = pos + kPrefixLen;
    const size_t ws_start = cursor;
    while (cursor < text.size() && is_space(text[cursor])) ++cursor;
    if (cursor == ws_start) return false;
    for (const auto & tool : tools) {
        const std::string name = declared_tool_name(tool);
        if (name.empty()) continue;
        if (text.compare(cursor, name.size(), name) != 0) continue;
        size_t after = cursor + name.size();
        while (after < text.size() && is_space(text[after])) ++after;
        if (after < text.size() && text[after] == '>') return true;
    }
    return false;
}

std::vector<std::string> tool_call_openers(const json & tools) {
    std::vector<std::string> openers(std::begin(TOOL_OPENERS), std::end(TOOL_OPENERS));
    if (tools.is_array()) {
        for (const auto & tool : tools) {
            const std::string name = declared_tool_name(tool);
            if (!name.empty()) {
                openers.push_back("<" + name + ">");
                openers.push_back(std::string(FUNCTION_SPACE_OPEN) + name + ">");
            }
        }
    }
    return openers;
}

bool find_tool_syntax_start(const std::string & text, const json & tools,
                            size_t & pos,
                            const std::vector<std::string> & extra_openers) {
    size_t found = std::string::npos;
    size_t idx = text.find('<');
    while (idx != std::string::npos) {
        const bool opener = std::any_of(
            std::begin(TOOL_OPENERS), std::end(TOOL_OPENERS),
            [&](const char * open) {
                return text.compare(idx, std::strlen(open), open) == 0;
            });
        // The atem opener is Muse-only syntax, but this detector is
        // model-agnostic: a bare quote of the literal in prose must not
        // swallow following text. Require an invoke tag shortly after it;
        // real Muse calls carry one immediately.
        bool atem_only = opener &&
            text.compare(idx, sizeof(ATEM_FUNCTION_CALLS_OPEN) - 1,
                         ATEM_FUNCTION_CALLS_OPEN) == 0;
        if (atem_only) {
            const size_t window = std::min(text.size(), idx + 512);
            atem_only = text.find("<atem:invoke", idx) > window &&
                        text.find("<invoke", idx) > window;
        }
        if ((opener && !atem_only) || declared_tool_open_at(text, idx, tools) ||
            declared_space_function_open_at(text, idx, tools)) {
            found = idx;
            break;
        }
        if (text.compare(idx, sizeof(ARG_KEY_OPEN) - 1, ARG_KEY_OPEN) == 0) {
            size_t start = idx;
            auto is_ident = [](char c) {
                return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                       (c >= '0' && c <= '9') || c == '_' || c == '-';
            };
            while (start > 0 && is_ident(text[start - 1])) start--;
            if (start < idx) {
                found = start;
                break;
            }
        }
        // Check for bare tool tag without angle brackets if it follows a newline
        // or start of text, e.g. "tool_name\n<arg_key>..."
        if (idx == 0 || text[idx - 1] == '\n') {
            size_t start = idx;
            auto is_ident = [](char c) {
                return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                       (c >= '0' && c <= '9') || c == '_' || c == '-';
            };
            while (start > 0 && is_ident(text[start - 1])) start--;
            if (start < idx) {
                found = start;
                break;
            }
        }
        idx = text.find('<', idx + 1);
    }
    for (const std::string & extra : extra_openers) {
        if (extra.empty()) continue;
        const size_t at = text.find(extra);
        if (at != std::string::npos && (found == std::string::npos || at < found)) {
            found = at;
        }
    }
    if (found != std::string::npos) {
        pos = found;
        return true;
    }
    return false;
}

size_t tool_syntax_holdback(const json & tools,
                            const std::vector<std::string> & extra_openers) {
    size_t holdback = std::max({(size_t)21,
                                sizeof(ATTRIBUTE_PARAMETER_OPEN) - 2,
                                sizeof(FUNCTION_CALLS_OPEN) - 2,
                                sizeof(ATEM_FUNCTION_CALLS_OPEN) - 2,
                                sizeof(FUNCTION_CALL_OPEN) - 2,
                                sizeof(TOOL_CALLS_OPEN) - 2,
                                sizeof(TOOL_OPEN) - 2,
                                sizeof(BARE_FUNCTION_OPEN) - 2});
    for (const std::string & extra : extra_openers) {
        if (extra.size() > 1) {
            holdback = std::max(holdback, extra.size() - 1);
        }
    }
    if (!tools.is_array()) return holdback;
    for (const auto & tool : tools) {
        const std::string name = declared_tool_name(tool);
        if (!name.empty()) {
            // Retain all but the final `>` of `<NAME>` and `<function NAME>`.
            holdback = std::max(holdback, name.size() + 1);
            holdback = std::max(holdback, (sizeof(FUNCTION_SPACE_OPEN) - 1) + name.size());
        }
    }
    return holdback;
}

// Check if a function name is in the allowed tools list.
bool is_tool_allowed(const json & tools, const std::string & name) {
    if (tools.is_null() || !tools.is_array() || tools.empty()) return true;
    // tool_definition_name maps a null/malformed name to "". An empty parsed
    // name (<function=>) must not treat that definition as declared.
    if (name.empty()) return false;
    for (const auto & t : tools) {
        const std::string declared = tool_definition_name(t);
        if (!declared.empty() && declared == name) return true;
    }
    return false;
}

static bool tool_allowed(const json & tools, const std::string & name) {
    return is_tool_allowed(tools, name);
}

template <typename Json>
Json ToolNamespaces::declare(const Json & tools) {
    if (!tools.is_array()) return tools;
    const auto is_namespace = [](const Json & tool) {
        return tool_json_string(tool, "type") == "namespace";
    };
    std::set<std::string> taken;
    for (const auto & tool : tools) {
        if (!is_namespace(tool)) taken.insert(tool_definition_name(tool));
    }
    functions_.clear();
    Json out = Json::array();
    for (const auto & tool : tools) {
        if (!is_namespace(tool)) {
            out.push_back(tool);
            continue;
        }
        const std::string ns = tool_json_string(tool, "name");
        const std::string description = tool_json_string(tool, "description");
        // Codex has the instructions of an MCP server here and nowhere else.
        // Without a place of their own they go ahead of the first function's.
        std::string intro;
        if (!native_ && !description.empty()) intro = "About all " + ns + " tools: " + description;
        for (Json member : sanitize_tool_definitions(tool.value("tools", Json()))) {
            if (is_namespace(member)) continue;
            Json & function = member.contains("function") ? member["function"] : member;
            const std::string name = tool_json_string(function, "name");
            const std::string joined = join(ns, name);
            std::string declared = joined;
            for (int n = 2; !taken.insert(declared).second; ++n) {
                declared = joined + "_" + std::to_string(n);
            }
            function["name"] = declared;
            if (!intro.empty()) {
                const std::string own = tool_json_string(function, "description");
                function["description"] = own.empty() ? intro : intro + "\n\n" + own;
                intro.clear();
            }
            functions_[declared] = {ns, name, description};
            out.push_back(std::move(member));
        }
    }
    return out;
}

template json ToolNamespaces::declare(const json & tools);
template nlohmann::ordered_json ToolNamespaces::declare(const nlohmann::ordered_json & tools);

const ToolNamespaces::Function * ToolNamespaces::find(const std::string & name) const {
    const auto it = functions_.find(name);
    return it == functions_.end() ? nullptr : &it->second;
}

void ToolNamespaces::join_call_names(json & messages) const {
    if (!messages.is_array()) return;
    for (auto & item : messages) {
        const std::string ns = tool_json_string(item, "namespace");
        if (ns.empty() || tool_json_string(item, "type") != "function_call") continue;
        const std::string name = tool_json_string(item, "name");
        const auto it = std::find_if(functions_.begin(), functions_.end(), [&](const auto & entry) {
            return entry.second.ns == ns && entry.second.name == name;
        });
        // A function that is no longer declared keeps the name it would have.
        item["name"] = it == functions_.end() ? join(ns, name) : it->first;
        item.erase("namespace");
    }
}

std::string ToolNamespaces::join(const std::string & ns, const std::string & name) const {
    if (native_) return ns + separator_ + name;
    // As Codex does where it needs one name. The namespace may end in the
    // separator already.
    return ns.substr(0, ns.find_last_not_of('_') + 1) + separator_ +
           name.substr(std::min(name.find_first_not_of('_'), name.size()));
}

// Find parameter schema properties for a function.
static json find_tool_properties(const json & tools, const std::string & name) {
    if (name.empty() || tools.is_null() || !tools.is_array()) return json::object();
    for (const auto & t : tools) {
        const json * fn = tool_function_object(t);
        if (!fn) continue;
        const std::string declared = tool_json_string(*fn, "name");
        if (declared.empty() || declared != name) continue;
        if (fn->contains("parameters") && (*fn)["parameters"].is_object()) {
            const auto & params = (*fn)["parameters"];
            if (params.contains("properties") && params["properties"].is_object()) {
                return params["properties"];
            }
        }
        if (fn->contains("input_schema") && (*fn)["input_schema"].is_object()) {
            const auto & params = (*fn)["input_schema"];
            if (params.contains("properties") && params["properties"].is_object()) {
                return params["properties"];
            }
        }
    }
    return json::object();
}

std::string new_tool_call_id() { return generate_call_id(); }

json tool_parameter_properties(const json & tools, const std::string & name) {
    return find_tool_properties(tools, name);
}

// Convert a string value to its JSON-schema-typed equivalent.
json coerce_tool_param_value(const std::string & val, const std::string & key,
                             const json & props, bool python_literals) {
    if (!props.contains(key)) return val == "null" ? nullptr : json(val);

    const auto & cfg = props[key];
    std::string ptype = "string";
    bool allows_null = false;
    if (cfg.is_object() && cfg.contains("type")) {
        const auto & t = cfg["type"];
        if (t.is_string()) {
            ptype = t.get<std::string>();
            allows_null = (ptype == "null");
        } else if (t.is_array()) {
            // JSON Schema allows "type": ["string","null"]; take the first
            // non-null string entry instead of throwing.
            bool picked = false;
            for (const auto & e : t) {
                if (!e.is_string()) continue;
                const std::string s = e.get<std::string>();
                if (s == "null") {
                    allows_null = true;
                } else if (!picked) {
                    ptype = s;
                    picked = true;
                }
            }
            if (!picked && allows_null) ptype = "null";
        }
    } else if (cfg.is_object()) {
        for (const char * branch_key : {"anyOf", "oneOf"}) {
            if (!cfg.contains(branch_key) || !cfg[branch_key].is_array()) continue;
            bool picked = false;
            for (const auto & b : cfg[branch_key]) {
                if (!b.is_object() || !b.contains("type")) continue;
                const auto & bt = b["type"];
                if (bt.is_string()) {
                    const std::string s = bt.get<std::string>();
                    if (s == "null") {
                        allows_null = true;
                    } else if (!picked) {
                        ptype = s;
                        picked = true;
                    }
                }
            }
            if (picked || allows_null) break;
        }
    }

    const bool is_null_lit = (val == "null") || (python_literals && val == "None");
    if (allows_null && is_null_lit) return nullptr;

    // string types
    if (ptype == "string" || ptype == "str" || ptype == "enum" || ptype == "text") return val;
    if (is_null_lit) return nullptr;

    // integer types
    if (ptype.substr(0, 3) == "int" || ptype == "integer") {
        try {
            size_t idx = 0;
            long long v = std::stoll(val, &idx);
            if (idx == val.size()) return v;
            return val;
        } catch (...) { return val; }
    }

    // number / float
    if (ptype == "number" || ptype.substr(0, 5) == "float") {
        try {
            size_t idx = 0;
            double f = std::stod(val, &idx);
            if (idx == val.size()) {
                if (std::isfinite(f) && f >= -9223372036854775808.0 &&
                    f < 9223372036854775808.0 && f == std::trunc(f)) {
                    return (long long)f;
                }
                return f;
            }
            return val;
        } catch (...) { return val; }
    }

    // boolean
    if (ptype == "boolean" || ptype == "bool") {
        if (python_literals) {
            if (val == "True") return true;
            if (val == "False") return false;
        }
        std::string lower = val;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
        return lower == "true";
    }

    // object / array — try JSON parse
    if (ptype == "object" || ptype == "array") {
        try { return json::parse(val); } catch (...) { return val; }
    }

    // fallback: try JSON parse, then return as string
    try { return json::parse(val); } catch (...) { return val; }
}

static json convert_param_value(const std::string & val, const std::string & key,
                                const json & props) {
    return coerce_tool_param_value(val, key, props, false);
}

namespace {

void qwen_schema_types(const json & schema, std::vector<std::string> & types, int depth = 0) {
    if (!schema.is_object() || depth > 4) return;
    const auto add = [&](std::string type) {
        if (type == "str" || type == "text" || type == "enum") type = "string";
        else if (type == "int") type = "integer";
        else if (type == "float") type = "number";
        else if (type == "bool") type = "boolean";
        else if (type == "dict") type = "object";
        else if (type == "list") type = "array";
        if (std::find(types.begin(), types.end(), type) == types.end()) types.push_back(std::move(type));
    };
    const auto type_of = [](const json & v) -> std::string {
        if (v.is_string()) return "string";
        if (v.is_boolean()) return "boolean";
        if (v.is_number_integer()) return "integer";
        if (v.is_number()) return "number";
        if (v.is_null()) return "null";
        return v.is_array() ? "array" : "object";
    };
    if (schema.contains("type")) {
        const auto & t = schema["type"];
        if (t.is_string()) add(t.get<std::string>());
        for (const auto & e : t.is_array() ? t : json::array()) {
            if (e.is_string()) add(e.get<std::string>());
        }
    }
    for (const char * key : {"anyOf", "oneOf", "allOf"}) {
        const auto branches = schema.find(key);
        if (branches == schema.end() || !branches->is_array()) continue;
        for (const auto & branch : *branches) qwen_schema_types(branch, types, depth + 1);
    }
    if (schema.contains("enum") && schema["enum"].is_array()) {
        for (const auto & v : schema["enum"]) add(type_of(v));
    }
    if (schema.contains("const")) add(type_of(schema["const"]));
}

bool qwen_schema_accepts(const json & schema, const json & value, int depth = 0) {
    if (!schema.is_object() || depth > 8) return true;
    if (schema.contains("type")) {
        const auto & t = schema["type"];
        const auto is = [&](const std::string & type) {
            if (type == "null") return value.is_null();
            if (type == "boolean") return value.is_boolean();
            if (type == "integer") {
                return value.is_number_integer() ||
                       (value.is_number_float() && value.get<double>() == std::trunc(value.get<double>()));
            }
            if (type == "number") return value.is_number();
            if (type == "string") return value.is_string();
            if (type == "object") return value.is_object();
            if (type == "array") return value.is_array();
            return true;
        };
        bool any = false;
        if (t.is_string()) any = is(t.get<std::string>());
        for (const auto & e : t.is_array() ? t : json::array()) {
            if (e.is_string() && is(e.get<std::string>())) any = true;
        }
        if ((t.is_string() || t.is_array()) && !any) return false;
    }
    if (schema.contains("enum") && schema["enum"].is_array() &&
        std::find(schema["enum"].begin(), schema["enum"].end(), value) == schema["enum"].end()) {
        return false;
    }
    if (schema.contains("const") && schema["const"] != value) return false;
    const auto count = [&](const char * key) {
        const auto branches = schema.find(key);
        if (branches == schema.end() || !branches->is_array()) return -1;
        return (int) std::count_if(branches->begin(), branches->end(), [&](const json & branch) {
            return qwen_schema_accepts(branch, value, depth + 1);
        });
    };
    if (count("anyOf") == 0 || count("oneOf") == 0) return false;
    if (const auto all = schema.find("allOf"); all != schema.end() && all->is_array()) {
        for (const auto & branch : *all) {
            if (!qwen_schema_accepts(branch, value, depth + 1)) return false;
        }
    }
    return true;
}

nlohmann::ordered_json qwen_typed_value(const std::string & text,
                                        const std::vector<std::string> & types,
                                        bool python) {
    const auto allows = [&](const char * type) {
        return std::find(types.begin(), types.end(), type) != types.end();
    };
    if (allows("null") && (text == "null" || (python && text == "None"))) return nullptr;
    if (allows("boolean")) {
        if (text == "true" || (python && text == "True")) return true;
        if (text == "false" || (python && text == "False")) return false;
    }
    const auto parsed = nlohmann::ordered_json::parse(text, nullptr, false);
    if (!parsed.is_discarded()) {
        if (allows("integer")) {
            if (parsed.is_number_integer()) return parsed;
            if (parsed.is_number_float()) {
                const double d = parsed.get<double>();
                if (d >= -9223372036854775808.0 && d < 9223372036854775808.0 && d == std::trunc(d)) {
                    return (int64_t) d;
                }
            }
        }
        if (allows("number") && parsed.is_number()) return parsed;
        if (allows("object") && parsed.is_object()) return parsed;
        if (allows("array") && parsed.is_array()) return parsed;
    }
    static const char * const kKnown[] = {"null", "boolean", "integer", "number", "object", "array", "string"};
    const bool unknown = std::any_of(types.begin(), types.end(), [](const std::string & type) {
        return std::none_of(std::begin(kKnown), std::end(kKnown), [&](const char * k) { return type == k; });
    });
    return unknown && !parsed.is_discarded() ? parsed : nlohmann::ordered_json(text);
}

}  // namespace

nlohmann::ordered_json qwen_parameter_value(const std::string & text,
                                            const json & properties,
                                            const std::string & key,
                                            bool python) {
    const auto schema = properties.find(key);
    if (schema == properties.end()) return text == "null" ? nlohmann::ordered_json() : nlohmann::ordered_json(text);
    std::vector<std::string> types;
    qwen_schema_types(*schema, types);
    if (types.empty()) return text;
    nlohmann::ordered_json value = qwen_typed_value(text, types, python);
    if (!qwen_schema_accepts(*schema, json::parse(value.dump())) &&
        qwen_schema_accepts(*schema, json(text))) {
        return text;
    }
    return value;
}

bool qwen_schema_guarantees_string(const json & properties, const std::string & key) {
    if (!properties.is_object()) return false;
    const auto schema = properties.find(key);
    if (schema == properties.end() || !schema->is_object()) return false;
    std::vector<std::string> types;
    qwen_schema_types(*schema, types);
    // Empty types -> qwen_parameter_value returns text as a string.
    // Otherwise guaranteed string only when the sole collected type is "string".
    return types.empty() || (types.size() == 1 && types[0] == "string");
}

// ─── Removal tracking ───────────────────────────────────────────────────

struct Span {
    size_t start, end;
};

static bool overlaps(const std::vector<Span> & spans, size_t pos) {
    for (const auto & s : spans) {
        if (s.start <= pos && pos < s.end) return true;
    }
    return false;
}

static size_t include_preceding_tool_call_open(const std::string & text, size_t pos) {
    size_t wrapper = text.rfind("<tool_call>", pos);
    if (wrapper == std::string::npos) return pos;
    for (size_t i = wrapper + std::strlen("<tool_call>"); i < pos; i++) {
        char c = text[i];
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') return pos;
    }
    return wrapper;
}

static size_t include_following_tool_call_close(const std::string & text,
                                                size_t pos,
                                                const std::string & fn_name = {}) {
    size_t close_pos = pos;
    while (close_pos < text.size()) {
        const char c = text[close_pos];
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
        close_pos++;
    }
    static constexpr char TOOL_CALL_CLOSE[] = "</tool_call>";
    if (text.compare(close_pos, sizeof(TOOL_CALL_CLOSE) - 1,
                     TOOL_CALL_CLOSE) == 0) {
        return close_pos + sizeof(TOOL_CALL_CLOSE) - 1;
    }
    if (!fn_name.empty()) {
        const std::string tool_close = "</" + fn_name + ">";
        if (text.compare(close_pos, tool_close.size(), tool_close) == 0) {
            return close_pos + tool_close.size();
        }
    }
    return pos;
}

// ─── Where a value ends when it may hold the tags ──────────────────────
//
// Values in the XML-like formats are raw text, so a value may hold the
// format's own tags (a command that writes a test of a tool-call parser). A
// close tag then ends a block only where what follows can come after it in
// a reply: another block, or the end. When none qualifies, the first one
// does.

QuotedCall::QuotedCall(const std::string & text, size_t from, std::string open, std::string close)
    : text_(text), open_(std::move(open)), close_(std::move(close)),
      floor_open_(text.find(open_, from)), floor_close_(text.find(close_, from)),
      next_open_(floor_open_), next_close_(floor_close_) {}

bool QuotedCall::open_before(size_t to) {
    for (; next_open_ != std::string::npos && next_open_ + open_.size() <= to;
         next_open_ = text_.find(open_, next_open_ + open_.size())) {
        ++depth_;
    }
    for (; next_close_ != std::string::npos && next_close_ + close_.size() <= to;
         next_close_ = text_.find(close_, next_close_ + close_.size())) {
        --depth_;
    }
    return depth_ > 0;
}

void QuotedCall::reset(size_t from) {
    if (floor_open_ != std::string::npos && floor_open_ < from) {
        floor_open_ = text_.find(open_, from);
    }
    if (floor_close_ != std::string::npos && floor_close_ < from) {
        floor_close_ = text_.find(close_, from);
    }
    next_open_ = floor_open_;
    next_close_ = floor_close_;
    depth_ = 0;
}

static bool is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static size_t skip_ws(const std::string & text, size_t pos) {
    return std::min(text.find_first_not_of(" \t\r\n", pos), text.size());
}

// Where a function's body from `from` ends: at its last </function> if only
// whitespace follows it, else at the first one (npos: none).
static size_t function_close(const std::string & body, size_t from) {
    static const std::string kClose = "</function>";
    const size_t last = body.rfind(kClose);
    if (last != std::string::npos && last >= from && skip_ws(body, last + kClose.size()) == body.size()) return last;
    return body.find(kClose, from);
}

// Whether positions, visited in increasing order, lie inside a value still
// open there (an `open` tag with no `close` after it yet). Cursors only move
// forward, so the visits together are one pass over the text.
class OpenValue {
  public:
    OpenValue(const std::string & text, size_t from, std::string open, std::string close)
        : text_(text), open_(std::move(open)), close_(std::move(close)),
          next_open_(text.find(open_, from)), next_close_(text.find(close_, from)) {}

    // Where the value open at `at` closes (the text's end if it never does);
    // npos when no value is open at `at`.
    size_t close_after(size_t at) {
        for (;;) {
            const bool opens = next_open_ < at, closes = next_close_ < at;
            if (opens && (!closes || next_open_ < next_close_)) {
                inside_ = true;
                next_open_ = text_.find(open_, next_open_ + 1);
            } else if (closes) {
                inside_ = false;
                next_close_ = text_.find(close_, next_close_ + 1);
            } else {
                break;
            }
        }
        if (!inside_) return std::string::npos;
        return next_close_ == std::string::npos ? text_.size() : next_close_;
    }

  private:
    const std::string & text_;
    const std::string open_, close_;
    size_t next_open_, next_close_;
    bool inside_ = false;
};

// Where the <tool_call> that opened before `from` closes (npos: none): at the
// first </tool_call> outside any call the value quotes whole, unless the
// call's own ending (</function> or </arg_value>, then </tool_call>) comes
// later, before the next <tool_call> and before any <function=: then this one
// is text inside the value. Tags inside a value still open at this close are
// text too, not the next call. So a value holding a lone </tool_call> stays
// whole, whatever call tags it quotes before or after it, and two calls stay
// two with a sentence between them, or when the second lacks its <tool_call>.
// Else at the first </tool_call>. One pass.
static size_t tool_call_close(const std::string & text, size_t from) {
    static const std::string kOpen = TOOL_OPEN, kClose = "</tool_call>", kFunction = FUNCTION_OPEN;
    static const std::string kEndings[] = {"</function>", "</arg_value>"};
    // Whether the </tool_call> at `at` ends a call: the last tag before it,
    // past whitespace, is a value's or a function's close.
    const auto ends_call = [&](size_t at) {
        size_t end = at;
        while (end > from && is_ws(text[end - 1])) --end;
        for (const std::string & tag : kEndings) {
            if (end >= from + tag.size() && text.compare(end - tag.size(), tag.size(), tag) == 0) return true;
        }
        return false;
    };
    const size_t first = text.find(kClose, from);
    std::vector<size_t> closes;
    for (size_t at = first; at != std::string::npos; at = text.find(kClose, at + 1)) closes.push_back(at);
    // For each close, the next close after it that ends a call (npos: none).
    std::vector<size_t> next_ending(closes.size(), std::string::npos);
    for (size_t i = closes.size(); i-- > 1;) {
        next_ending[i - 1] = ends_call(closes[i]) ? closes[i] : next_ending[i];
    }
    QuotedCall quoted(text, from, kOpen, kClose);
    OpenValue values[] = {{text, from, "<parameter=", "</parameter>"}, {text, from, "<arg_value>", "</arg_value>"}};
    size_t next_open = from, next_function = from;  // cursors: they only move forward
    for (size_t i = 0; i < closes.size(); ++i) {
        const size_t at = closes[i];
        if (quoted.open_before(at)) continue;
        // The next call starts after this close, and after the value it sits in.
        size_t after = at + kClose.size();
        for (OpenValue & value : values) {
            const size_t value_close = value.close_after(at);
            if (value_close != std::string::npos) after = std::max(after, value_close);
        }
        if (next_open != std::string::npos && next_open < after) next_open = text.find(kOpen, after);
        if (next_function != std::string::npos && next_function < after) next_function = text.find(kFunction, after);
        const size_t later = next_ending[i];
        if (later == std::string::npos || later > next_open || later > next_function) return at;
    }
    return first;
}

// Where an <arg_value> that starts at `from` ends: at the first </arg_value>
// outside any call the value itself quotes (more <tool_call> than
// </tool_call> before it) that the next <arg_key> or the end follows (in
// `text` with its wrapper stripped, also the next call's NAME<arg_key>), or
// that no other </arg_value> follows before the next <arg_key>; else at the
// first one.
static size_t arg_value_end(const std::string & text, size_t from, bool stripped_wrapper) {
    static const std::string kClose = "</arg_value>", kKey = "<arg_key>";
    const auto is_ident = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    };
    QuotedCall quoted(text, from, TOOL_OPEN, "</tool_call>");
    const size_t first = text.find(kClose, from);
    size_t key = from;  // the next <arg_key>: a cursor that only moves forward
    for (size_t at = first; at != std::string::npos; at = text.find(kClose, at + 1)) {
        if (quoted.open_before(at)) continue;
        const size_t next = skip_ws(text, at + kClose.size());
        size_t name_end = next;
        while (stripped_wrapper && name_end < text.size() && is_ident(text[name_end])) ++name_end;
        if (next == text.size() || text.compare(name_end, kKey.size(), kKey) == 0) return at;
        // Prose after it: still the close, unless another </arg_value> comes
        // before the next <arg_key> (a value holding a lone close).
        if (key != std::string::npos && key < at + kClose.size()) key = text.find(kKey, at + kClose.size());
        const size_t later = text.find(kClose, at + kClose.size());
        if (later == std::string::npos || (key != std::string::npos && key < later)) return at;
    }
    return first;
}

// ─── Pattern regexes ────────────────────────────────────────────────────

// We use std::regex for portability. Compiled once (function-local static).

static const std::regex & re_bare_function_xml() {
    static std::regex r(R"(<function=([A-Za-z_][\w.\-]*?)>([\s\S]*?)</function>(?:\s*</tool_call>)?)");
    return r;
}

static const std::regex & re_function_signature() {
    static std::regex r(R"(<function=([A-Za-z_][\w.\-]*?)\(([\s\S]*?)\)</function>)");
    return r;
}

static const std::regex & re_bare_tool_name_xml() {
    static std::regex r(R"(<([A-Za-z_][\w.\-]*?)>([\s\S]*?)(?:</function>|</\1>))");
    return r;
}

static const std::regex & re_attribute_tool_xml() {
    static std::regex r(
        R"re(<parameter\s+name\s*=\s*"(-?[A-Za-z_][\w.\-]*)"\s*>([\s\S]*?)</function>)re");
    return r;
}

static const std::regex & re_attribute_parameter_xml() {
    static std::regex r(
        R"re(<parameter\s+name\s*=\s*"(-?[A-Za-z_][\w.\-]*)"\s*>([\s\S]*?)</parameter>)re");
    return r;
}

static const std::regex & re_funcname_tool_xml() {
    static std::regex r(
        R"(<funcname>\s*([A-Za-z_][\w.\-]*)\s*([\s\S]*?)</function>)");
    return r;
}

static const std::regex & re_space_function_xml() {
    static std::regex r(
        R"(<function\s+([A-Za-z_][\w.\-]*)\s*>([\s\S]*?)</function>(?:\s*</tool_call>)?)");
    return r;
}

static const std::regex & re_complete_parameter_xml() {
    static std::regex r(
        R"(<parameter=(-?[A-Za-z_][\w.\-]*)>([\s\S]*?)</parameter>)");
    return r;
}

static const std::regex & re_tool_code() {
    static std::regex r(R"(<tool_code>([\s\S]*?)</tool_code>)");
    return r;
}

static const std::regex & re_function_call() {
    static std::regex r(R"(<function_call>([\s\S]*?)</function_call>)");
    return r;
}

static const std::regex & re_bare_function_json() {
    static std::regex r(R"(<function>([\s\S]*?)</function>)");
    return r;
}



// Pattern 5: `call:<ns>?<verb>{` opener. The sentinel alternation in front
// rejects narrative usages like "I'll call:foo{x:1}" where `call:` is glued
// to a preceding word — whitespace, common punctuation, and open/close
// brackets are the realistic boundaries seen in the snapshot data. `\s`
// covers `\n` so a `call:` at the start of any line is matched without
// relying on std::regex multiline support (which is non-portable).
//
// Note that `}` is in the sentinel list — gemma frequently emits multiple
// invocations back-to-back: `call:a{x:1}call:b{y:2}`. Without `}` as a
// sentinel the second match would be missed.
//
// `_` is also in the sentinel list to handle a SentencePiece / chat-template
// artifact: post-bragi-channel-routing (commit 4b757d1) the gemma server
// occasionally emits raw tokens like `_call:get_country_info{...}` where
// the leading `_` is residual tokenizer serialization. Without `_` here
// the parser misses every such invocation — empirically confirmed against
// gemma-4-26b 2026-05-31 smoke test. Tradeoff: `my_call:foo{}` mid-
// identifier could match, but real model output doesn't emit `my_call:`
// strings (tool names come from the request's tool definitions).
static const std::regex & re_call_verb_open() {
    static std::regex r(R"((^|[\s,;:\(\[\{\}\)\]\>_])call:([A-Za-z0-9_.:\-]+)\s*\{)");
    return r;
}

// Find the index one past the `}` that matches `text[open] == '{'`.
// Respects nested {}/[] depth and skips over "..." / '...' / `...`
// string literals (with backslash escapes). Returns std::string::npos if
// no matching close is found.
static size_t balanced_braces_end(const std::string & text, size_t open) {
    int depth = 0;
    char in_str = 0;  // 0, or one of '"', '\'', '`'
    for (size_t i = open; i < text.size(); i++) {
        char c = text[i];
        if (in_str) {
            if (c == '\\' && i + 1 < text.size()) { i++; continue; }
            if (c == in_str) in_str = 0;
            continue;
        }
        if (c == '"' || c == '\'' || c == '`') { in_str = c; continue; }
        if (c == '{' || c == '[') {
            depth++;
        } else if (c == '}' || c == ']') {
            depth--;
            if (depth == 0 && c == '}') return i + 1;
            if (depth < 0) return std::string::npos;
        }
    }
    return std::string::npos;
}

// Preserve syntax-error forwarding only for bodies that still have the
// structure of a JSON object. A pair of braces around prose is not enough to
// identify tool arguments.
static bool looks_like_malformed_json_object(const std::string & text) {
    if (text.size() < 2 || text.front() != '{' || text.back() != '}' ||
        balanced_braces_end(text, 0) != text.size()) {
        return false;
    }

    auto is_object_ws = [](char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    };

    size_t i = 1;
    while (i < text.size() && is_object_ws(text[i])) i++;
    if (i >= text.size() - 1) return false;

    const char first = text[i];
    if (first == '"' || first == '\'' || first == '`') {
        const char quote = first;
        bool closed = false;
        for (i++; i < text.size() - 1; i++) {
            if (text[i] == '\\' && i + 1 < text.size() - 1) {
                i++;
                continue;
            }
            if (text[i] == quote) {
                i++;
                closed = true;
                break;
            }
        }
        if (!closed) return false;
    } else {
        auto is_ident_start = [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                   c == '_';
        };
        auto is_ident_continue = [&](char c) {
            return is_ident_start(c) || (c >= '0' && c <= '9') ||
                   c == '.' || c == '-';
        };
        if (!is_ident_start(first)) return false;
        while (i < text.size() - 1 && is_ident_continue(text[i])) i++;
    }

    while (i < text.size() - 1 && is_object_ws(text[i])) i++;
    return i < text.size() - 1 && text[i] == ':';
}

// Try strict json::parse first; on failure rewrite single- and
// backtick-quoted strings to double-quoted, wrap bare identifier keys
// in double quotes, and retry. Returns true and populates `out` on
// success; returns false on irrecoverable failure (and `out` is unset).
//
// The rewrite walks the buffer char-by-char tracking string state so it
// doesn't mangle identifiers that live inside string values.
static bool coerce_relaxed_json(const std::string & payload, json & out) {
    {
        json parsed = json::parse(payload, nullptr, false);
        if (!parsed.is_discarded()) {
            out = std::move(parsed);
            return true;
        }
    }

    // Permissive pass.
    static const std::regex re_bare_key(R"(([A-Za-z_][A-Za-z0-9_]*)(\s*:))");

    std::string rewritten;
    rewritten.reserve(payload.size() + 16);
    char in_str = 0;  // 0, or the *opening* quote we saw
    for (size_t i = 0; i < payload.size(); ) {
        char c = payload[i];
        if (in_str) {
            // Inside a string we already opened. Mirror escapes verbatim.
            if (c == '\\' && i + 1 < payload.size()) {
                rewritten += c;
                rewritten += payload[i + 1];
                i += 2;
                continue;
            }
            if (c == in_str) {
                // Close — always emit a double-quote regardless of which
                // quote style opened the string. The opening side already
                // emitted a `"`.
                rewritten += '"';
                in_str = 0;
                i++;
                continue;
            }
            // Escape inner `"` when we opened the string with a non-`"`
            // quote (single or backtick). Without this, content like
            // `'he said "hi"'` rewrites to `"he said "hi""` which is
            // invalid JSON and silently drops the whole tool call.
            // When in_str == '"', a `"` inside should have arrived via
            // the `\\` escape branch above; a bare `"` here is malformed
            // input we pass through unchanged.
            if (in_str != '"' && c == '"') {
                rewritten += "\\\"";
                i++;
                continue;
            }
            rewritten += c;
            i++;
            continue;
        }
        if (c == '"' || c == '\'' || c == '`') {
            rewritten += '"';
            in_str = c;
            i++;
            continue;
        }
        // Try to match a bare-key identifier here. Don't fire if the
        // previous emitted char is `"` — that would indicate we're sitting
        // right after a JSON string boundary and the "identifier" is
        // probably part of a value continuation (e.g. `"k": foo: 1` would
        // be malformed JSON anyway, but better to leave it untouched).
        std::smatch m;
        std::string tail = payload.substr(i);
        if (std::regex_search(tail, m, re_bare_key,
                              std::regex_constants::match_continuous) &&
            (rewritten.empty() || rewritten.back() != '"')) {
            rewritten += '"';
            rewritten += m[1].str();
            rewritten += '"';
            rewritten += m[2].str();
            i += m.length();
            continue;
        }
        rewritten += c;
        i++;
    }

    json parsed = json::parse(rewritten, nullptr, false);
    if (parsed.is_discarded()) return false;
    out = std::move(parsed);
    return true;
}


// ─── XML parameter parser ───────────────────────────────────────────────

static json parse_xml_params(const std::string & region, const std::string & fn_name,
                             const json & tools) {
    static const std::string kOpen = "<parameter=", kClose = "</parameter>";
    json props = find_tool_properties(tools, fn_name);
    json args = json::object();
    const auto key_at = [&](size_t open) {
        const size_t gt = region.find('>', open + kOpen.size());
        if (gt == std::string::npos) return std::string();
        std::string k = region.substr(open + kOpen.size(), gt - open - kOpen.size());
        while (!k.empty() && k.back() == ' ') k.pop_back();
        while (!k.empty() && k.front() == ' ') k.erase(k.begin());
        return k;
    };
    // A value ends at the first </parameter> that another <parameter= or the
    // end follows, or at a <parameter=KEY> for another argument the tool
    // declares (any, when it declares none): at the </parameter> before that
    // argument if there is one, else (unclosed) right before it; else at the
    // first </parameter>, or at the end. Tags inside a call the
    // value itself quotes (more <function= than </function> before them) are
    // text.
    for (size_t open = region.find(kOpen); open != std::string::npos;) {
        const size_t gt = region.find('>', open + kOpen.size());
        if (gt == std::string::npos) break;
        const std::string k = key_at(open);
        const size_t start = gt + 1;
        QuotedCall quoted(region, start, "<function=", "</function>");
        size_t end = std::string::npos, resume = std::string::npos, first_close = std::string::npos,
               free_close = std::string::npos;  // the first </parameter> outside a quoted call
        // Cursors that only move forward: each scan is one pass over the region.
        size_t close = region.find(kClose, start), next_open = region.find(kOpen, start);
        while (close != std::string::npos || next_open != std::string::npos) {
            if (next_open != std::string::npos && (close == std::string::npos || next_open < close)) {
                const std::string next_key = key_at(next_open);
                if (!next_key.empty() && next_key != k && !args.contains(next_key) &&
                    (props.empty() || props.contains(next_key)) && !quoted.open_before(next_open)) {
                    // Text between a close and the next argument is not this value.
                    end = free_close == std::string::npos ? next_open : free_close;
                    resume = free_close == std::string::npos ? next_open : free_close + kClose.size();
                    break;
                }
                next_open = region.find(kOpen, next_open + 1);
                continue;
            }
            if (first_close == std::string::npos) first_close = close;
            const bool free = !quoted.open_before(close);
            const size_t after = skip_ws(region, close + kClose.size());
            if ((after == region.size() || region.compare(after, kOpen.size(), kOpen) == 0) && free) {
                end = close;
                resume = close + kClose.size();
                break;
            }
            if (free && free_close == std::string::npos) free_close = close;
            close = region.find(kClose, close + 1);
        }
        if (end == std::string::npos && first_close != std::string::npos) {
            end = first_close;
            resume = first_close + kClose.size();
        }
        if (end == std::string::npos) end = region.size();

        std::string v = region.substr(start, end - start);
        if (v.rfind("\r\n", 0) == 0) v.erase(0, 2);
        else if (!v.empty() && v.front() == '\n') v.erase(v.begin());
        if (v.size() >= 2 && v.compare(v.size() - 2, 2, "\r\n") == 0) {
            v.erase(v.size() - 2);
        } else if (!v.empty() && v.back() == '\n') {
            v.pop_back();
        }

        args[k] = convert_param_value(v, k, props);
        open = resume == std::string::npos ? std::string::npos : region.find(kOpen, resume);
    }
    return args;
}

// Parse only a body composed entirely of complete <parameter=KEY>...</parameter>
// elements. Compatibility patterns for malformed function openers use this
// stricter path so partial model output never becomes guessed arguments.
static bool parse_complete_parameter_body(const std::string & body,
                                          const std::string & fn_name,
                                          const json & tools,
                                          json & args) {
    const json props = find_tool_properties(tools, fn_name);
    args = json::object();
    bool found_param = false;
    size_t cursor = 0;

    auto begin = std::sregex_iterator(body.begin(), body.end(),
                                      re_complete_parameter_xml());
    auto end = std::sregex_iterator();
    for (auto it = begin; it != end; ++it) {
        const size_t pos = it->position();
        if (!trim_ws(body.substr(cursor, pos - cursor)).empty()) return false;

        const std::string key = (*it)[1].str();
        if (args.contains(key)) return false;
        args[key] = convert_param_value(trim_ws((*it)[2].str()), key, props);
        found_param = true;
        cursor = pos + it->length();
    }

    return found_param && trim_ws(body.substr(cursor)).empty();
}

// ─── XML tool call parser (<function_call> / <tool_call> / <｜DSML｜tool_calls> with tags) ────

static bool parse_xml_tool_call_body(const std::string & body, const json & tools,
                                     std::string & name, json & args, std::string & raw_args) {
    std::string trimmed = trim_ws(body);
    if (trimmed.empty() || trimmed.front() == '{' || trimmed.find('<') == std::string::npos) {
        return false;
    }

    // Skip legacy Qwen function bodies (<function=...>, <function>, <function >)
    if (trimmed.find("<function=") != std::string::npos ||
        trimmed.find("<function>") != std::string::npos ||
        trimmed.find("<function ") != std::string::npos) {
        return false;
    }

    // 1. Look for function name in top-level XML envelope:
    // a. <invoke name="...">...</invoke> or <invoke tool="...">...</invoke> (with optional ｜DSML｜ prefix)
    std::string param_section;
    static const std::regex re_invoke_envelope(
        R"(^\s*<(?:｜DSML｜)?invoke\s+(?:name|tool)\s*=\s*["']?([A-Za-z_][\w.\-]*)["']?\s*>([\s\S]*?)</(?:｜DSML｜)?invoke>\s*$)");
    std::smatch m_inv;
    if (std::regex_match(trimmed, m_inv, re_invoke_envelope)) {
        name = m_inv[1].str();
        param_section = m_inv[2].str();
    } else {
        // b. <invoke_name>NAME</invoke_name>, <tool_name>NAME</tool_name>, <function_name>NAME</function_name>, or leading <name>NAME</name>
        static const std::regex re_tag_name(
            R"(^\s*<(?:｜DSML｜)?(invoke_name|name|tool_name|function_name)>\s*([A-Za-z_][\w.\-]*)\s*</(?:｜DSML｜)?\1>([\s\S]*)$)");
        std::smatch m_tag;
        if (std::regex_match(trimmed, m_tag, re_tag_name)) {
            name = m_tag[2].str();
            param_section = m_tag[3].str();
        }
    }

    if (name.empty()) {
        return false;
    }

    const json props = find_tool_properties(tools, name);
    args = json::object();

    // 2. Look for parameters section in <parameters>, <arguments>, etc.
    static const std::regex re_section(R"(^\s*<(?:｜DSML｜)?(parameters|arguments|tool_calls|function_calls)>([\s\S]*?)</(?:｜DSML｜)?\1>\s*$)");
    std::smatch m_sec;
    std::string trimmed_params_sec = trim_ws(param_section);
    if (std::regex_match(trimmed_params_sec, m_sec, re_section)) {
        param_section = m_sec[2].str();
    }

    std::string trimmed_params = trim_ws(param_section);
    if (trimmed_params.empty()) {
        // Genuinely zero-argument call
        raw_args = "{}";
        return true;
    }

    // Check if param_section is a JSON object
    if (trimmed_params.front() == '{') {
        json j = json::parse(trimmed_params, nullptr, false);
        if (!j.is_discarded() && j.is_object()) {
            for (auto & [k, v] : j.items()) {
                if (v.is_string()) {
                    args[k] = convert_param_value(v.get<std::string>(), k, props);
                } else {
                    args[k] = v;
                }
            }
            raw_args = args.dump();
            return true;
        }
        return false;
    }

    // 3. Extract parameter key-value pairs:
    // a. Attribute style: <(param|parameter) name="key" string="true|false">value</...> or <parameter=key>value</parameter>
    static const std::regex re_attr_param(
        R"(<(?:｜DSML｜)?(?:param|parameter)\s+(?:name\s*=\s*["']?(-?[A-Za-z_][\w.\-]*)["']?\s+string\s*=\s*["']?true["']?|string\s*=\s*["']?true["']?\s+name\s*=\s*["']?(-?[A-Za-z_][\w.\-]*)["']?)\s*>([\s\S]*?)(?:</(?:｜DSML｜)?(?:param|parameter)\s*>|)" SIBLING_PARAM_BOUNDARY R"(|(?![\s\S])))"
        R"(|<(?:｜DSML｜)?(?:param|parameter)\s+name\s*=\s*["']?(-?[A-Za-z_][\w.\-]*)["']?(?:\s+string\s*=\s*["']?([^\s"'>]+)["']?)?\s*>([\s\S]*?)(?:</(?:｜DSML｜)?(?:param|parameter)\s*>|)" SIBLING_PARAM_BOUNDARY R"(|(?![\s\S]))|<parameter=(-?[A-Za-z_][\w.\-]*)>([\s\S]*?)</parameter>)");
    auto pbegin = std::sregex_iterator(trimmed_params.begin(), trimmed_params.end(), re_attr_param);
    auto pend = std::sregex_iterator();
    if (pbegin != pend) {
        size_t cursor = 0;
        bool valid = true;
        for (auto it = pbegin; it != pend; ++it) {
            size_t pos = it->position();
            if (!trim_ws(trimmed_params.substr(cursor, pos - cursor)).empty()) {
                valid = false;
                break;
            }
            std::string k;
            std::string v;
            std::string is_str;
            if ((*it)[1].matched || (*it)[2].matched) {
                k = (*it)[1].matched ? (*it)[1].str() : (*it)[2].str();
                v = (*it)[3].str();
                is_str = "true";
            } else if ((*it)[4].matched) {
                k = (*it)[4].str();
                if ((*it)[5].matched) is_str = (*it)[5].str();
                v = (*it)[6].str();
            } else {
                k = (*it)[7].str();
                v = trim_ws((*it)[8].str());
            }
            if (args.contains(k)) {
                valid = false;
                break;
            }
            if (is_str == "true") {
                args[k] = v;
            } else if (is_str == "false") {
                json j = json::parse(v, nullptr, false);
                if (!j.is_discarded()) {
                    args[k] = std::move(j);
                } else {
                    args[k] = convert_param_value(trim_ws(v), k, props);
                }
            } else {
                std::string val = is_str.empty() ? trim_ws(v) : v;
                args[k] = convert_param_value(val, k, props);
            }
            cursor = pos + it->length();
        }
        if (valid && trim_ws(trimmed_params.substr(cursor)).empty()) {
            raw_args = args.dump();
            return true;
        }
        return false;
    }

    // b. Element tag style: <key>value</key>
    static const std::regex re_elem_param(R"(<(?:｜DSML｜)?([A-Za-z_][\w.\-]*)>([\s\S]*?)</(?:｜DSML｜)?\1>)");
    auto ebegin = std::sregex_iterator(trimmed_params.begin(), trimmed_params.end(), re_elem_param);
    auto eend = std::sregex_iterator();
    if (ebegin != eend) {
        size_t cursor = 0;
        bool valid = true;
        for (auto it = ebegin; it != eend; ++it) {
            size_t pos = it->position();
            if (!trim_ws(trimmed_params.substr(cursor, pos - cursor)).empty()) {
                valid = false;
                break;
            }
            std::string tag = (*it)[1].str();
            if (tag == "invoke_name" || tag == "name" || tag == "tool_name" ||
                tag == "function_name" || tag == "parameters" || tag == "arguments" ||
                tag == "function_call" || tag == "tool_call" || tag == "tool_calls" ||
                tag == "function_calls" || tag == "invoke") {
                valid = false;
                break;
            }
            if (args.contains(tag)) {
                valid = false;
                break;
            }
            std::string v = trim_ws((*it)[2].str());
            args[tag] = convert_param_value(v, tag, props);
            cursor = pos + it->length();
        }
        if (valid && trim_ws(trimmed_params.substr(cursor)).empty() && !args.empty()) {
            raw_args = args.dump();
            return true;
        }
        return false;
    }

    return false;
}

// ─── JSON tool call parser ──────────────────────────────────────────────

static bool parse_arg_string_or_obj(const json & val, json & out_args,
                                    std::string & out_raw_args) {
    if (val.is_object()) {
        out_args = val;
        out_raw_args = val.dump();
        return true;
    }
    if (val.is_string()) {
        out_raw_args = val.get<std::string>();
        std::string trimmed = trim_ws(out_raw_args);
        json parsed = json::parse(out_raw_args, nullptr, false);
        if (!parsed.is_discarded()) {
            if (parsed.is_object()) {
                out_args = std::move(parsed);
                return true;
            }
            return false;  // reject valid scalar, array, or boolean arguments string
        }
        // Preserve object-shaped syntax errors (for example 5o1), but do not
        // promote an arbitrary scalar string merely because it has braces.
        if (looks_like_malformed_json_object(trimmed)) {
            out_args = json::object();
            return true;
        }
        return false;
    }
    return false;
}

// Parse the named JSON tool-call envelopes emitted by supported chat models.
static bool parse_json_tool_call(const json & obj, std::string & out_name,
                                 json & out_args, std::string & out_raw_args) {
    if (!obj.is_object()) return false;

    if (obj.contains("name") && obj["name"].is_string()) {
        out_name = obj["name"].get<std::string>();
        if (out_name.empty()) return false;
        for (const char * k : {"arguments", "parameters", "args", "params", "input"}) {
            if (obj.contains(k)) return parse_arg_string_or_obj(obj[k], out_args, out_raw_args);
        }
        return false;
    }

    if (obj.contains("function") && obj["function"].is_string()) {
        out_name = obj["function"].get<std::string>();
        if (out_name.empty()) return false;
        for (const char * k : {"parameters", "arguments", "args", "params", "input"}) {
            if (obj.contains(k)) return parse_arg_string_or_obj(obj[k], out_args, out_raw_args);
        }
        return false;
    }

    for (const char * sub : {"function", "function_call", "tool_call"}) {
        if (obj.contains(sub) && obj[sub].is_object()) {
            if (parse_json_tool_call(
                    obj[sub], out_name, out_args, out_raw_args)) {
                return true;
            }
        }
    }

    return false;
}

static bool parse_json_tool_call(const json & obj, std::string & out_name, json & out_args) {
    std::string raw;
    return parse_json_tool_call(obj, out_name, out_args, raw);
}


static bool span_covers_non_ws(const std::string & text, size_t start, size_t end) {
    for (size_t i = 0; i < start; i++) {
        if (!is_ws(text[i])) return false;
    }
    for (size_t i = end; i < text.size(); i++) {
        if (!is_ws(text[i])) return false;
    }
    return true;
}

static const json * single_tool_function(const json & tools) {
    if (!tools.is_array() || tools.size() != 1) return nullptr;
    return tool_function_object(tools[0]);
}

static const json * tool_input_schema(const json & fn) {
    if (fn.contains("parameters") && fn["parameters"].is_object()) {
        return &fn["parameters"];
    }
    if (fn.contains("input_schema") && fn["input_schema"].is_object()) {
        return &fn["input_schema"];
    }
    return nullptr;
}

static bool value_matches_type(const json & value, const std::string & type) {
    if (type == "string" || type == "str") return value.is_string();
    if (type == "integer" || type == "int") return value.is_number_integer();
    if (type == "number" || type == "float") return value.is_number();
    if (type == "boolean" || type == "bool") return value.is_boolean();
    if (type == "object") return value.is_object();
    if (type == "array") return value.is_array();
    if (type == "null") return value.is_null();
    return true;
}

static bool value_matches_type_spec(const json & value, const json & spec) {
    if (spec.is_string()) return value_matches_type(value, spec.get<std::string>());
    if (spec.is_array()) {
        for (const auto & t : spec) {
            if (t.is_string() && value_matches_type(value, t.get<std::string>())) {
                return true;
            }
        }
        return false;
    }
    return true;
}

static bool object_matches_tool_schema(const json & obj, const json * schema) {
    if (!obj.is_object()) return false;
    if (!schema) return !obj.empty();
    if (schema->contains("type") &&
        !value_matches_type_spec(obj, (*schema)["type"])) {
        return false;
    }

    const json * props = nullptr;
    if (schema->contains("properties") && (*schema)["properties"].is_object()) {
        props = &(*schema)["properties"];
    }

    bool has_required = false;
    if (schema->contains("required") && (*schema)["required"].is_array()) {
        for (const auto & key_json : (*schema)["required"]) {
            if (!key_json.is_string()) continue;
            has_required = true;
            std::string key = key_json.get<std::string>();
            if (!obj.contains(key)) return false;
        }
    }

    const bool additional_forbidden =
        schema->contains("additionalProperties") &&
        (*schema)["additionalProperties"].is_boolean() &&
        !(*schema)["additionalProperties"].get<bool>();

    bool saw_declared_key = false;
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        const bool declared = props && props->contains(it.key());
        if (!declared) {
            if (additional_forbidden) return false;
            continue;
        }
        saw_declared_key = true;
        const auto & prop_schema = (*props)[it.key()];
        if (prop_schema.is_object() && prop_schema.contains("type") &&
            !value_matches_type_spec(it.value(), prop_schema["type"])) {
            return false;
        }
    }

    return has_required || saw_declared_key || obj.empty() ||
           props == nullptr || props->empty();
}

static bool parse_single_tool_arg_object(const json & obj, const json & tools,
                                         std::string & out_name, json & out_args) {
    const json * fn = single_tool_function(tools);
    if (!fn) return false;
    const std::string name = tool_json_string(*fn, "name");
    if (name.empty()) return false;
    const json * schema = tool_input_schema(*fn);
    if (!object_matches_tool_schema(obj, schema)) return false;
    out_name = name;
    out_args = obj;
    return true;
}

// ─── Function signature parser ──────────────────────────────────────────

// Parse key=value pairs from `<function=name(k="v", k2=123)></function>`.
// Simplified: we parse key="string" and key=number/bool/null pairs.
static bool parse_function_sig_args(const std::string & arg_text, json & out_args) {
    out_args = json::object();
    if (arg_text.empty()) return true;

    size_t pos = 0;
    while (pos < arg_text.size()) {
        // Skip whitespace and commas
        while (pos < arg_text.size() && (arg_text[pos] == ' ' || arg_text[pos] == ',' ||
               arg_text[pos] == '\n' || arg_text[pos] == '\r' || arg_text[pos] == '\t'))
            pos++;
        if (pos >= arg_text.size()) break;

        // key
        size_t eq = arg_text.find('=', pos);
        if (eq == std::string::npos) return false;
        std::string key = arg_text.substr(pos, eq - pos);
        while (!key.empty() && key.back() == ' ') key.pop_back();
        if (key.empty()) return false;
        pos = eq + 1;

        // skip whitespace after =
        while (pos < arg_text.size() && arg_text[pos] == ' ') pos++;
        if (pos >= arg_text.size()) return false;

        // value
        if (arg_text[pos] == '"' || arg_text[pos] == '\'') {
            char quote = arg_text[pos];
            pos++;
            std::string val;
            while (pos < arg_text.size() && arg_text[pos] != quote) {
                if (arg_text[pos] == '\\' && pos + 1 < arg_text.size()) {
                    val += arg_text[pos + 1];
                    pos += 2;
                } else {
                    val += arg_text[pos];
                    pos++;
                }
            }
            if (pos < arg_text.size()) pos++;  // skip closing quote
            out_args[key] = val;
        } else {
            // non-string value — read until comma or end
            size_t end = pos;
            int depth = 0;
            while (end < arg_text.size()) {
                char c = arg_text[end];
                if (c == '(' || c == '[' || c == '{') depth++;
                else if (c == ')' || c == ']' || c == '}') {
                    if (depth == 0) break;
                    depth--;
                }
                else if (c == ',' && depth == 0) break;
                end++;
            }
            std::string raw = arg_text.substr(pos, end - pos);
            while (!raw.empty() && raw.back() == ' ') raw.pop_back();
            pos = end;

            // Try to parse as JSON literal
            try {
                out_args[key] = json::parse(raw);
            } catch (...) {
                out_args[key] = raw;
            }
        }
    }
    return true;
}

static bool extract_raw_json_tool_fallback(const std::string & text,
                                           std::string & out_name,
                                           std::string & out_raw_args) {
    static const std::regex re_args_open(
        R"re("(?:arguments|parameters|args|params|input)"\s*:\s*\{)re");
    static const char marker_key[] = "__lucebox_raw_args_marker__";
    static const std::string marker_object =
        std::string("{\"") + marker_key + "\":true}";

    // The compatibility case is malformed JSON *inside* an otherwise valid
    // arguments object (for example 5o1 instead of 501). Replace each
    // candidate with a marker object and let the normal structural parser
    // select the envelope and tool name. Requiring that same marker in the
    // selected call prevents pairing arguments from one object with the name
    // from another, while preserving the exact malformed arguments for the
    // client to report back to the model.
    auto begin = std::sregex_iterator(text.begin(), text.end(), re_args_open);
    auto end = std::sregex_iterator();
    for (auto it = begin; it != end; ++it) {
        const size_t brace_open = it->position() + it->length() - 1;
        const size_t brace_close = balanced_braces_end(text, brace_open);
        if (brace_close == std::string::npos) continue;

        std::string repaired = text;
        repaired.replace(
            brace_open, brace_close - brace_open, marker_object);
        json obj = json::parse(repaired, nullptr, false);
        if (obj.is_discarded()) continue;

        std::string name;
        json args;
        if (!parse_json_tool_call(obj, name, args)) continue;
        if (!args.is_object() || args.size() != 1 ||
            !args.value(marker_key, false)) {
            continue;
        }

        out_name = std::move(name);
        out_raw_args = text.substr(
            brace_open, brace_close - brace_open);
        return true;
    }
    return false;
}

// DeepSeek V4.1 writes DSML tags with a leading-space name (<｜DSML｜ invoke>,
// </｜DSML｜ parameter>, <｜DSML｜ calls>); V4 writes <｜DSML｜invoke> and
// <｜DSML｜tool_calls>. Map the V4.1 spelling onto the V4 one so every pattern
// below accepts both. Only tag positions change; other text is kept.
static std::string normalize_dsml_tags(const std::string & text) {
    static const std::string dsml = "｜DSML｜";
    size_t hit = text.find(dsml);
    if (hit == std::string::npos) return text;
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    while (hit != std::string::npos) {
        size_t end = hit + dsml.size();
        out.append(text, pos, end - pos);
        const bool in_tag = hit >= 1 && (text[hit - 1] == '<' ||
                                         (text[hit - 1] == '/' && hit >= 2 && text[hit - 2] == '<'));
        if (in_tag && end < text.size() && text[end] == ' ') {
            ++end;
            if (text.compare(end, 6, "calls>") == 0) out += "tool_";
        }
        pos = end;
        hit = text.find(dsml, pos);
    }
    out.append(text, pos, std::string::npos);
    return out;
}

// ─── Main parser ────────────────────────────────────────────────────────

static ToolParseResult parse_tool_calls_on_this_stack(const std::string & raw_text,
                                                     const json & tools) {
    const std::string text = normalize_dsml_tags(raw_text);
    ToolParseResult result;
    std::vector<Span> removals;
    std::vector<std::pair<size_t, ToolCall>> positioned_calls;

    // JSON lines may be siblings of invoke envelopes, but JSON nested inside
    // an invoke always belongs to that envelope. Track all invoke spans,
    // including malformed or disallowed ones, so no later JSON sweep can
    // reinterpret their bodies as independent calls.
    static const std::regex re_invoke_span(
        R"(<(?:｜DSML｜)?invoke\s+(?:name|tool)\s*=\s*["']?[A-Za-z_][\w.\-]*["']?[^>]*>[\s\S]*?(?:</(?:｜DSML｜)?invoke\s*>|(?=<(?:｜DSML｜)?invoke[\s/>])|(?=</(?:｜DSML｜)?(?:function_calls|tool_calls)\s*>)|(?![\s\S]))|<(?:｜DSML｜)?invoke(?:\s[^>]*)?>[\s\S]*?</(?:｜DSML｜)?invoke\s*>)");
    std::vector<Span> invoke_spans;
    auto invoke_begin = std::sregex_iterator(
        text.begin(), text.end(), re_invoke_span);
    auto invoke_end = std::sregex_iterator();
    for (auto it = invoke_begin; it != invoke_end; ++it) {
        const size_t start = it->position();
        invoke_spans.push_back({start, start + it->length()});
    }

    auto record_undeclared = [&](const std::string & fn_name) {
        if (!valid_tool_name(fn_name)) return;
        if (std::find(result.undeclared_tools.begin(), result.undeclared_tools.end(), fn_name) ==
            result.undeclared_tools.end()) {
            result.undeclared_tools.push_back(fn_name);
        }
    };

    auto add_call = [&](const std::string & fn_name, const json & args,
                        size_t start, size_t end,
                        const std::string & raw_args = "") {
        if (!tool_allowed(tools, fn_name)) {
            record_undeclared(fn_name);
            return;
        }
        ToolCall tc;
        tc.id = generate_call_id();
        tc.name = fn_name;
        tc.arguments = raw_args.empty() ? args.dump() : raw_args;
        positioned_calls.emplace_back(start, std::move(tc));
        removals.push_back({start, end});
    };

    // Pattern 8 (Laguna): <tool_call>NAME\n<arg_key>K</arg_key>\n
    // <arg_value>V</arg_value>...\n</tool_call>. Values are raw strings or
    // JSON (the template emits non-strings via tojson); coerce via the
    // declared tool schema like the other patterns. Checked before pattern 1
    // so the shared <tool_call> wrapper is not half-consumed by pattern 1.
    {
        size_t pos = 0;
        while ((pos = text.find("<tool_call>", pos)) != std::string::npos) {
            const size_t body_start = pos + 11;
            const size_t close = tool_call_close(text, body_start);
            if (close == std::string::npos) break;
            const std::string body = text.substr(body_start, close - body_start);
            // A Qwen body: a <function tag before any <arg_key> (one after it
            // is text inside a value).
            const size_t function_tag =
                std::min({body.find("<function="), body.find("<function>"), body.find("<function ")});
            const bool is_legacy_qwen = function_tag != std::string::npos && function_tag < body.find("<arg_key>");
            if (is_legacy_qwen) {
                pos = close + 12;
                continue;
            }
            std::string xml_name;
            json xml_args;
            std::string xml_raw;
            if (parse_xml_tool_call_body(body, tools, xml_name, xml_args, xml_raw)) {
                add_call(xml_name, xml_args, pos, close + 12, xml_raw);
                pos = close + 12;
                continue;
            }

            const size_t first_key = body.find("<arg_key>");
            // Only claim bodies in the Laguna shape: bare name then arg tags
            // (or a bare name alone for zero-arg calls); leave <function=...>
            // bodies to the Qwen patterns below.
            // Laguna bodies are `NAME<arg_key>...` (values may contain JSON —
            // the template serializes non-string args via tojson). Only leave
            // <function=...> and pure-JSON bodies to the Qwen patterns.
            if (!is_legacy_qwen &&
                (first_key != std::string::npos ||
                 body.find('{') == std::string::npos)) {
                std::string name = trim_ws(
                    first_key == std::string::npos ? body : body.substr(0, first_key));
                if (!name.empty() && name.find('<') == std::string::npos) {
                    const json props = find_tool_properties(tools, name);
                    json args = json::object();
                    size_t kpos = first_key;
                    while (kpos != std::string::npos) {
                        const size_t kend = body.find("</arg_key>", kpos);
                        if (kend == std::string::npos) break;
                        const std::string key =
                            trim_ws(body.substr(kpos + 9, kend - (kpos + 9)));
                        const size_t vpos = body.find("<arg_value>", kend);
                        if (vpos == std::string::npos) break;
                        const size_t vend = arg_value_end(body, vpos, false);
                        if (vend == std::string::npos) break;
                        const std::string val =
                            trim_ws(body.substr(vpos + 11, vend - (vpos + 11)));
                        if (!key.empty()) {
                            args[key] = convert_param_value(val, key, props);
                        }
                        kpos = body.find("<arg_key>", vend);
                    }
                    add_call(name, args, pos, close + 12);
                }
            }
            pos = close + 12;
        }

        // Stripped-wrapper variant: <tool_call>/</tool_call> are SPECIAL
        // tokens in the laguna vocab and detokenization removes them, so the
        // visible text is `NAME<arg_key>K</arg_key><arg_value>V</arg_value>…`.
        // Anchor on <arg_key> and walk back over identifier chars for the
        // name. No other family emits bare <arg_key>, so this cannot
        // misfire cross-family.
        size_t apos = 0;
        while ((apos = text.find("<arg_key>", apos)) != std::string::npos) {
            if (overlaps(removals, apos)) { apos += 9; continue; }
            size_t name_end = apos;
            size_t name_start = name_end;
            auto is_ident = [](char c) {
                // OpenAI-shape function names: [A-Za-z0-9_-] only. '.' must
                // stay out or prose immediately before the name gets eaten
                // ("...the weather tool.get_weather<arg_key>").
                return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                       (c >= '0' && c <= '9') || c == '_' || c == '-';
            };
            while (name_start > 0 && is_ident(text[name_start - 1])) name_start--;
            const std::string name = text.substr(name_start, name_end - name_start);
            if (name.empty()) { apos += 9; continue; }
            const json props = find_tool_properties(tools, name);
            json args = json::object();
            size_t kpos = apos;
            size_t span_end = apos;
            while (kpos != std::string::npos && kpos == span_end) {
                const size_t kend = text.find("</arg_key>", kpos);
                if (kend == std::string::npos) break;
                const size_t vpos = text.find("<arg_value>", kend);
                if (vpos == std::string::npos) break;
                const size_t vend = arg_value_end(text, vpos, true);
                if (vend == std::string::npos) break;
                const std::string key = trim_ws(text.substr(kpos + 9, kend - (kpos + 9)));
                const std::string val = trim_ws(text.substr(vpos + 11, vend - (vpos + 11)));
                if (!key.empty()) args[key] = convert_param_value(val, key, props);
                span_end = vend + 12;
                // consume whitespace between pairs, then check for the next key
                size_t nxt = span_end;
                while (nxt < text.size() && (text[nxt] == '\n' || text[nxt] == ' ' ||
                                             text[nxt] == '\t' || text[nxt] == '\r')) nxt++;
                kpos = (text.compare(nxt, 9, "<arg_key>") == 0) ? nxt : std::string::npos;
                if (kpos != std::string::npos) span_end = nxt;
            }
            if (!args.empty()) {
                add_call(name, args, name_start, span_end);
            }
            apos = span_end > apos ? span_end : apos + 9;
        }
    }

    // Pattern 1: <tool_call>...<function=NAME>...params...</function>...</tool_call>
    {
        static const std::string kCallClose = "</tool_call>", kFunction = FUNCTION_OPEN;
        for (size_t pos = text.find(TOOL_OPEN); pos != std::string::npos;) {
            const size_t body_start = pos + std::strlen(TOOL_OPEN);
            const size_t close = tool_call_close(text, body_start);
            if (close == std::string::npos) break;
            const std::string body = text.substr(body_start, close - body_start);
            const size_t fn = body.find(kFunction);
            if (fn != std::string::npos && !overlaps(removals, pos)) {  // not a call the GLM reader read
                const size_t fn_start = fn + kFunction.size();
                size_t fn_end = function_close(body, fn_start);
                if (fn_end == std::string::npos) fn_end = body.size();
                const std::string fn_text = body.substr(fn_start, fn_end - fn_start);
                const size_t gt = fn_text.find('>');
                if (gt != std::string::npos) {
                    std::string fn_name = fn_text.substr(0, gt);
                    while (!fn_name.empty() && fn_name.back() == ' ') fn_name.pop_back();
                    while (!fn_name.empty() && fn_name.front() == ' ') fn_name.erase(fn_name.begin());
                    add_call(fn_name, parse_xml_params(fn_text.substr(gt + 1), fn_name, tools),
                             pos, close + kCallClose.size());
                }
            }
            pos = text.find(TOOL_OPEN, close + kCallClose.size());
        }
    }

    // Pattern 2: <function=NAME>...</function> (bare, not inside tool_call)
    {
        auto begin = std::sregex_iterator(text.begin(), text.end(), re_bare_function_xml());
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            size_t pos = it->position();
            if (overlaps(removals, pos)) continue;
            std::string fn_name = (*it)[1].str();
            std::string params = (*it)[2].str();
            size_t removal_start = include_preceding_tool_call_open(text, pos);
            add_call(fn_name, parse_xml_params(params, fn_name, tools),
                     removal_start, pos + it->length());
        }
    }

    // Pattern 3: <function=NAME(args)></function>
    {
        auto begin = std::sregex_iterator(text.begin(), text.end(), re_function_signature());
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            size_t pos = it->position();
            if (overlaps(removals, pos)) continue;
            json args;
            if (!parse_function_sig_args((*it)[2].str(), args)) continue;
            add_call((*it)[1].str(), args, pos, pos + it->length());
        }
    }

    // Pattern 3b: <TOOL_NAME>...params...</function>. Some agents/models
    // emit the selected tool name as the XML tag itself, then close with the
    // Qwen </function> tag. Only accept requested tools and real parameter
    // tags so arbitrary XML-ish prose remains visible text.
    if (tools.is_array() && !tools.empty()) {
        auto begin = std::sregex_iterator(text.begin(), text.end(), re_bare_tool_name_xml());
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            size_t pos = it->position();
            if (overlaps(removals, pos)) continue;
            std::string fn_name = (*it)[1].str();
            std::string params = (*it)[2].str();
            if (!tool_allowed(tools, fn_name)) continue;
            if (params.find("<parameter=") == std::string::npos) continue;
            add_call(fn_name, parse_xml_params(params, fn_name, tools), pos,
                     include_following_tool_call_close(text,
                                                       pos + it->length(),
                                                       fn_name));
        }
    }

    // Pattern 3c: <parameter name="TOOL"><parameter name="KEY">VALUE...
    // Some Qwen outputs confuse the tool wrapper with an attribute-style
    // parameter tag. Accept this only when the outer name is a requested
    // tool and the entire body consists of fully closed parameter elements.
    // This strict body check prevents partial or guessed arguments.
    if (tools.is_array() && !tools.empty()) {
        auto begin = std::sregex_iterator(text.begin(), text.end(), re_attribute_tool_xml());
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            const size_t pos = it->position();
            if (overlaps(removals, pos)) continue;

            const std::string fn_name = (*it)[1].str();
            if (!tool_allowed(tools, fn_name)) continue;

            const std::string body = (*it)[2].str();
            const json props = find_tool_properties(tools, fn_name);
            json args = json::object();
            bool valid = true;
            bool found_param = false;
            size_t cursor = 0;

            auto pbegin =
                std::sregex_iterator(body.begin(), body.end(), re_attribute_parameter_xml());
            auto pend = std::sregex_iterator();
            for (auto pit = pbegin; pit != pend; ++pit) {
                const size_t ppos = pit->position();
                if (!trim_ws(body.substr(cursor, ppos - cursor)).empty()) {
                    valid = false;
                    break;
                }

                const std::string key = (*pit)[1].str();
                if (args.contains(key)) {
                    valid = false;
                    break;
                }
                args[key] =
                    convert_param_value(trim_ws((*pit)[2].str()), key, props);
                found_param = true;
                cursor = ppos + pit->length();
            }

            if (!trim_ws(body.substr(cursor)).empty()) valid = false;
            if (!valid || !found_param) continue;

            add_call(fn_name, args, include_preceding_tool_call_open(text, pos),
                     include_following_tool_call_close(text,
                                                       pos + it->length()));
        }
    }

    // Pattern 3d: <funcname>TOOL<parameter=KEY>VALUE...</function>.
    // Qwen occasionally substitutes the literal `funcname` tag for
    // `<function=TOOL>`. Accept it only for a requested tool and only when
    // the remaining body is composed entirely of complete parameter blocks.
    if (tools.is_array() && !tools.empty()) {
        auto begin = std::sregex_iterator(text.begin(), text.end(), re_funcname_tool_xml());
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            const size_t pos = it->position();
            if (overlaps(removals, pos)) continue;

            const std::string fn_name = (*it)[1].str();
            if (!tool_allowed(tools, fn_name)) continue;

            json args;
            if (!parse_complete_parameter_body((*it)[2].str(), fn_name,
                                               tools, args)) {
                continue;
            }

            add_call(fn_name, args, include_preceding_tool_call_open(text, pos),
                     include_following_tool_call_close(text,
                                                       pos + it->length()));
        }
    }

    // Pattern 3e: <function TOOL><parameter=KEY>VALUE...</function>.
    // This is a malformed Qwen variant of <function=TOOL>. Accept it only
    // for a requested tool and only when every argument is fully delimited.
    if (tools.is_array() && !tools.empty()) {
        auto begin = std::sregex_iterator(text.begin(), text.end(),
                                          re_space_function_xml());
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            const size_t pos = it->position();
            if (overlaps(removals, pos)) continue;

            const std::string fn_name = (*it)[1].str();
            if (!tool_allowed(tools, fn_name)) continue;

            json args;
            if (!parse_complete_parameter_body((*it)[2].str(), fn_name,
                                               tools, args)) {
                continue;
            }
            add_call(fn_name, args, include_preceding_tool_call_open(text, pos),
                     pos + it->length());
        }
    }

    // Pattern 4: <tool_code>{JSON}</tool_code>
    {
        auto begin = std::sregex_iterator(text.begin(), text.end(), re_tool_code());
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            size_t pos = it->position();
            if (overlaps(removals, pos)) continue;
            std::string inner = (*it)[1].str();
            // trim
            size_t s = inner.find_first_not_of(" \t\n\r");
            if (s != std::string::npos) inner = inner.substr(s);
            size_t e = inner.find_last_not_of(" \t\n\r");
            if (e != std::string::npos) inner = inner.substr(0, e + 1);
            try {
                json obj = json::parse(inner);
                std::string name;
                json args;
                if (parse_json_tool_call(obj, name, args)) {
                    size_t pos = it->position();
                    add_call(name, args, pos, pos + it->length());
                }
            } catch (...) {}
        }
    }

    // Pattern 4b: <function_call>{JSON}</function_call>
    {
        auto begin = std::sregex_iterator(text.begin(), text.end(), re_function_call());
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            size_t pos = it->position();
            if (overlaps(removals, pos)) continue;
            std::string inner = (*it)[1].str();
            size_t s = inner.find_first_not_of(" \t\n\r");
            if (s != std::string::npos) inner = inner.substr(s);
            size_t e = inner.find_last_not_of(" \t\n\r");
            if (e != std::string::npos) inner = inner.substr(0, e + 1);
            json obj = json::parse(inner, nullptr, false);
            std::string name;
            json args;
            std::string raw_args;
            if (!obj.is_discarded() && parse_json_tool_call(obj, name, args, raw_args)) {
                add_call(name, args, pos, pos + it->length(), raw_args);
            } else if (parse_xml_tool_call_body(inner, tools, name, args, raw_args)) {
                add_call(name, args, pos, pos + it->length(), raw_args);
            } else if (extract_raw_json_tool_fallback(inner, name, raw_args)) {
                add_call(name, json::object(), pos, pos + it->length(), raw_args);
            }
        }
    }

    // Pattern 4c: <function>{JSON}</function>
    {
        auto begin = std::sregex_iterator(text.begin(), text.end(), re_bare_function_json());
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            size_t pos = it->position();
            if (overlaps(removals, pos)) continue;
            std::string inner = (*it)[1].str();
            size_t s = inner.find_first_not_of(" \t\n\r");
            if (s != std::string::npos) inner = inner.substr(s);
            size_t e = inner.find_last_not_of(" \t\n\r");
            if (e != std::string::npos) inner = inner.substr(0, e + 1);
            json obj = json::parse(inner, nullptr, false);
            std::string name;
            json args;
            std::string raw_args;
            if (!obj.is_discarded() && parse_json_tool_call(obj, name, args, raw_args)) {
                add_call(name, args, pos, pos + it->length(), raw_args);
            } else if (extract_raw_json_tool_fallback(inner, name, raw_args)) {
                add_call(name, json::object(), pos, pos + it->length(), raw_args);
            }
        }
    }

    // Pattern 4d: <function_calls> or <tool_calls> containing <invoke> blocks or JSON lines
    {
        static const std::regex re_block(R"(<(?:｜DSML｜)?(?:function_calls|tool_calls)>([\s\S]*?)</(?:｜DSML｜)?(?:function_calls|tool_calls)>)");
        static const std::regex re_invoke(
            R"(<(?:｜DSML｜)?invoke\s+(?:name|tool)\s*=\s*["']?([A-Za-z_][\w.\-]*)["']?\s*>)"
            R"(([\s\S]*?))"
            R"((?:</(?:｜DSML｜)?invoke\s*>(?=\s*(?:<(?:｜DSML｜)?invoke[\s/>]|</(?:｜DSML｜)?(?:function_calls|tool_calls)\s*>|\{|(?![\s\S])))|(?=<(?:｜DSML｜)?invoke[\s/>])|(?=</(?:｜DSML｜)?(?:function_calls|tool_calls)\s*>)|(?![\s\S])))");
        static const std::regex re_param(
            R"(<(?:｜DSML｜)?(param|parameter)\s+(?:name\s*=\s*["']?(-?[A-Za-z_][\w.\-]*)["']?\s+string\s*=\s*["']?true["']?|string\s*=\s*["']?true["']?\s+name\s*=\s*["']?(-?[A-Za-z_][\w.\-]*)["']?)\s*>([\s\S]*?)(?:</(?:｜DSML｜)?\1\s*>|)" SIBLING_PARAM_BOUNDARY R"(|(?![\s\S])))"
            R"(|<(?:｜DSML｜)?(param|parameter)\s+name\s*=\s*["']?(-?[A-Za-z_][\w.\-]*)["']?(?:\s+string\s*=\s*["']?([^\s"'>]+)["']?)?\s*>([\s\S]*?)(?:</(?:｜DSML｜)?\5\s*>|)" SIBLING_PARAM_BOUNDARY R"(|(?![\s\S])))");

        auto fbegin = std::sregex_iterator(text.begin(), text.end(), re_block);
        auto fend = std::sregex_iterator();
        for (auto fit = fbegin; fit != fend; ++fit) {
            size_t bstart = fit->position();
            size_t bend = bstart + fit->length();
            if (overlaps(removals, bstart)) continue;

            std::string block_content = (*fit)[1].str();
            size_t inner_start = fit->position(1);
            struct CallMatch { std::string name; json args; std::string raw_args; size_t start, end; };
            std::vector<CallMatch> block_calls;

            // 1. Try <invoke> tags
            auto begin = std::sregex_iterator(block_content.begin(), block_content.end(), re_invoke);
            auto end = std::sregex_iterator();
            for (auto it = begin; it != end; ++it) {
                size_t istart = inner_start + it->position();
                size_t iend = istart + it->length();
                invoke_spans.push_back({istart, iend});

                std::string fn_name = (*it)[1].str();
                std::string body = trim_ws((*it)[2].str());
                json args = json::object();
                std::string raw_args;
                if (!body.empty() && body.front() == '{') {
                    json raw_json = json::parse(body, nullptr, false);
                    if (!raw_json.is_discarded() && raw_json.is_object()) {
                        json props = find_tool_properties(tools, fn_name);
                        for (auto & [k, v] : raw_json.items()) {
                            if (v.is_string()) {
                                args[k] = convert_param_value(v.get<std::string>(), k, props);
                            } else {
                                args[k] = v;
                            }
                        }
                        raw_args = args.dump();
                    } else if (looks_like_malformed_json_object(body)) {
                        raw_args = body;
                    } else {
                        continue;
                    }
                } else {
                    size_t cursor = 0;
                    bool valid_body = true;
                    bool found_param = false;
                    auto pbegin = std::sregex_iterator(body.begin(), body.end(), re_param);
                    auto pend = std::sregex_iterator();
                    for (auto pit = pbegin; pit != pend; ++pit) {
                        size_t ppos = pit->position();
                        if (!trim_ws(body.substr(cursor, ppos - cursor)).empty()) { valid_body = false; break; }
                        std::string k;
                        std::string v;
                        std::string is_str;
                        if ((*pit)[1].matched) {
                            k = (*pit)[2].matched ? (*pit)[2].str() : (*pit)[3].str();
                            v = (*pit)[4].str();
                            is_str = "true";
                        } else {
                            k = (*pit)[6].str();
                            v = (*pit)[8].str();
                            if ((*pit)[7].matched) is_str = (*pit)[7].str();
                        }
                        if (args.contains(k)) { valid_body = false; break; }
                        if (is_str == "true") {
                            args[k] = v;
                        } else if (is_str == "false") {
                            json j = json::parse(v, nullptr, false);
                            if (!j.is_discarded()) {
                                args[k] = std::move(j);
                            } else {
                                args[k] = convert_param_value(trim_ws(v), k, find_tool_properties(tools, fn_name));
                            }
                        } else {
                            std::string val = is_str.empty() ? trim_ws(v) : v;
                            args[k] = convert_param_value(val, k, find_tool_properties(tools, fn_name));
                        }
                        found_param = true;
                        cursor = ppos + pit->length();
                    }
                    if (!valid_body) continue;
                    if (!found_param && !trim_ws(body).empty()) continue;
                    if (!trim_ws(body.substr(cursor)).empty()) continue;
                    if (raw_args.empty()) raw_args = args.dump();
                }
                if (!tool_allowed(tools, fn_name)) {
                    record_undeclared(fn_name);
                    continue;
                }
                block_calls.push_back({fn_name, std::move(args), raw_args, istart, iend});
            }

            // 2. Also scan for JSON objects in spans not covered by <invoke> calls
            size_t cursor = 0;
            while (cursor < block_content.size()) {
                size_t s = block_content.find('{', cursor);
                if (s == std::string::npos) break;
                const size_t abs_s = inner_start + s;
                bool inside_invoke = false;
                for (const auto & span : invoke_spans) {
                    if (abs_s >= span.start && abs_s < span.end) {
                        inside_invoke = true;
                        cursor = span.end - inner_start;
                        break;
                    }
                }
                if (!inside_invoke) {
                    for (const auto & bc : block_calls) {
                        if (abs_s >= bc.start && abs_s < bc.end) {
                            inside_invoke = true;
                            cursor = bc.end - inner_start;
                            break;
                        }
                    }
                }
                if (inside_invoke) continue;

                size_t e = balanced_braces_end(block_content, s);
                if (e == std::string::npos) { cursor = s + 1; continue; }
                std::string jstr = block_content.substr(s, e - s);
                json obj = json::parse(jstr, nullptr, false);
                std::string name;
                json args;
                std::string raw;
                if (!obj.is_discarded() && parse_json_tool_call(obj, name, args, raw)) {
                    if (tool_allowed(tools, name)) {
                        block_calls.push_back({name, std::move(args), raw, inner_start + s, inner_start + e});
                    } else {
                        record_undeclared(name);
                    }
                } else if (extract_raw_json_tool_fallback(jstr, name, raw)) {
                    if (tool_allowed(tools, name)) {
                        block_calls.push_back({name, json::object(), raw, inner_start + s, inner_start + e});
                    } else {
                        record_undeclared(name);
                    }
                }
                cursor = e;
            }

            if (!block_calls.empty()) {
                std::sort(block_calls.begin(), block_calls.end(),
                          [](const CallMatch & a, const CallMatch & b) { return a.start < b.start; });

                // If the block contains only whitespace around the calls, remove the whole block
                bool clean_block = true;
                size_t last_end = 0;
                for (const auto & bc : block_calls) {
                    size_t rel_start = bc.start - inner_start;
                    if (!trim_ws(block_content.substr(last_end, rel_start - last_end)).empty()) {
                        clean_block = false;
                        break;
                    }
                    last_end = bc.end - inner_start;
                }
                if (!trim_ws(block_content.substr(last_end)).empty()) clean_block = false;

                if (clean_block) {
                    for (auto & bc : block_calls) {
                        add_call(bc.name, bc.args, bstart, bend, bc.raw_args);
                    }
                } else {
                    for (auto & bc : block_calls) {
                        add_call(bc.name, bc.args, bc.start, bc.end, bc.raw_args);
                    }
                }
            }
        }
    }

    // Pattern 5: call:<ns>?<verb>{relaxed-JSON args}
    //
    // Runs before the bare-JSON sweep so that inner JSON of the form
    //   call:outer{"name": "inner", "arguments": {}}
    // doesn't get hijacked into a spurious `inner` ToolCall.
    {
        auto begin = std::sregex_iterator(text.begin(), text.end(), re_call_verb_open());
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            // Group 1: sentinel char (may be empty if matched at `^`).
            // Group 2: full verb including any embedded namespaces.
            size_t prefix_len = (*it)[1].matched ? (*it)[1].length() : 0;
            size_t call_start = it->position() + prefix_len;
            if (overlaps(removals, call_start)) continue;

            // The matched substring runs from call_start through the `{`
            // (consuming the opener and any whitespace between verb and
            // brace). Compute the brace index from the match end.
            size_t brace_open = it->position() + it->length() - 1;
            if (brace_open >= text.size() || text[brace_open] != '{') continue;

            size_t brace_close = balanced_braces_end(text, brace_open);
            if (brace_close == std::string::npos) continue;

            std::string raw_args = text.substr(brace_open, brace_close - brace_open);
            json args;
            if (!coerce_relaxed_json(raw_args, args)) continue;
            if (!args.is_object()) continue;

            std::string verb = (*it)[2].str();
            size_t colon = verb.find_last_of(':');
            if (colon != std::string::npos) verb = verb.substr(colon + 1);
            if (verb.empty()) continue;

            add_call(verb, args, call_start, brace_close);
        }
    }

    // Pattern 6: Bare JSON objects
    {
        size_t cursor = 0;
        while (cursor < text.size()) {
            size_t start = text.find('{', cursor);
            if (start == std::string::npos) break;
            if (overlaps(removals, start) || overlaps(invoke_spans, start)) {
                cursor = start + 1;
                continue;
            }
            // Find balanced braces first to extract exact JSON boundaries.
            int depth = 0;
            size_t end_pos = start;
            bool in_string = false;
            for (size_t i = start; i < text.size(); i++) {
                char c = text[i];
                if (in_string) {
                    if (c == '\\') { i++; continue; }
                    if (c == '"') in_string = false;
                    continue;
                }
                if (c == '"') { in_string = true; continue; }
                if (c == '{') depth++;
                else if (c == '}') {
                    depth--;
                    if (depth == 0) { end_pos = i + 1; break; }
                }
            }
            if (end_pos <= start) {
                cursor = start + 1;
                continue;
            }

            // Parse the exact brace-balanced substring.
            std::string json_str = text.substr(start, end_pos - start);
            json obj2 = json::parse(json_str, nullptr, false);
            if (obj2.is_discarded()) {
                std::string name;
                std::string raw_args;
                if (extract_raw_json_tool_fallback(json_str, name, raw_args)) {
                    if (tool_allowed(tools, name)) {
                        add_call(name, json::object(), start, end_pos, raw_args);
                        cursor = end_pos;
                        continue;
                    }
                    record_undeclared(name);
                }
                cursor = start + 1;
                continue;
            }

            std::string name;
            json args;
            std::string raw_args;
            if (parse_json_tool_call(obj2, name, args, raw_args)) {
                add_call(name, args, start, end_pos, raw_args);
            } else if (span_covers_non_ws(text, start, end_pos) &&
                       parse_single_tool_arg_object(obj2, tools, name, args)) {
                add_call(name, args, start, end_pos);
            }
            cursor = end_pos;
        }
    }

    // Detection runs by syntax family, so restore the calls' source order
    // before exposing them to clients. Dependent calls must execute in the
    // same order in which the model emitted them.
    std::stable_sort(positioned_calls.begin(), positioned_calls.end(),
                     [](const auto & a, const auto & b) {
                         return a.first < b.first;
                     });
    result.tool_calls.reserve(positioned_calls.size());
    for (auto & entry : positioned_calls) {
        result.tool_calls.push_back(std::move(entry.second));
    }

    // Build cleaned text by removing all matched spans
    if (removals.empty()) {
        result.cleaned_text = text;
    } else {
        // Sort and deduplicate spans
        std::sort(removals.begin(), removals.end(),
                  [](const Span & a, const Span & b) { return a.start < b.start; });

        std::string cleaned;
        size_t cursor = 0;
        for (const auto & span : removals) {
            if (span.start < cursor) continue;
            cleaned += text.substr(cursor, span.start - cursor);
            cursor = span.end;
        }
        cleaned += text.substr(cursor);

        // Trim
        size_t s = cleaned.find_first_not_of(" \t\n\r");
        size_t e = cleaned.find_last_not_of(" \t\n\r");
        if (s != std::string::npos && e != std::string::npos) {
            result.cleaned_text = cleaned.substr(s, e - s + 1);
        } else {
            result.cleaned_text.clear();
        }
    }

    return result;
}

// ─── Stack for the regex matcher ───────────────────────────────────────
//
// libstdc++'s std::regex matches by recursion: every character a
// `[\s\S]*?` group spans costs one more level, roughly 150 bytes of stack
// in a release build and 300 in a debug one. A tool call that writes a file
// spans tens of KB, more than a thread's default stack holds (2 MiB when the
// stack rlimit is unlimited), and the overflow kills the server with
// SIGSEGV and no log line. Every text is parsed on a thread whose stack is
// sized to it, since the caller's stack size is unknown (512 KiB for a macOS
// secondary thread). A text too long for the largest stack, or one whose
// thread cannot start, is returned unparsed rather than risk the overflow.

namespace {

constexpr size_t kParseStackBaseBytes = 8u << 20;
constexpr size_t kParseStackPerTextByte = 1024;
constexpr size_t kParseStackMaxBytes = size_t(1) << 30;
// Longest text the largest stack still covers.
constexpr size_t kParseMaxTextBytes =
    (kParseStackMaxBytes - kParseStackBaseBytes) / kParseStackPerTextByte;

struct StackJob {
    void (*run)(void *);
    void * arg;
};

#if defined(_WIN32)
DWORD WINAPI run_stack_job(LPVOID p) {
    auto * job = static_cast<StackJob *>(p);
    job->run(job->arg);
    return 0;
}
#else
void * run_stack_job(void * p) {
    auto * job = static_cast<StackJob *>(p);
    job->run(job->arg);
    return nullptr;
}
#endif

// Runs job on a new thread with a stack of stack_bytes and waits for it.
// False when the thread could not be created; job did not run.
bool run_with_stack(size_t stack_bytes, StackJob & job) {
#if defined(_WIN32)
    HANDLE thread = CreateThread(nullptr, stack_bytes, run_stack_job, &job,
                                 STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (thread == nullptr) return false;
    WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return true;
#else
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) return false;
    pthread_t thread;
    const bool started =
        pthread_attr_setstacksize(&attr, stack_bytes) == 0 &&
        pthread_create(&thread, &attr, run_stack_job, &job) == 0;
    pthread_attr_destroy(&attr);
    if (!started) return false;
    pthread_join(thread, nullptr);
    return true;
#endif
}

}  // namespace

// ─── Gemma 4 ────────────────────────────────────────────────────────────
//
//   <|tool_call>call:NAME{key:<|"|>text<|"|>,n:3,list:[1,2]}<tool_call|>
//
// Keys are bare, and a string stands between two <|"|> tokens without escapes.
// A text about this format holds such calls and strings too, so nothing is
// guessed here: a call that does not read to its end is none.

namespace {

constexpr char GEMMA_CALL_CLOSE[] = "<tool_call|>";
constexpr char GEMMA_QUOTE[] = "<|\"|>";

class GemmaArguments {
public:
    GemmaArguments(const std::string & text, size_t at, const json & properties)
        : text_(text), at_(at), properties_(properties) {}

    // Reads `{key:value,...}` and leaves at() behind it. False when it is cut
    // off or malformed.
    bool read(json & out) { return object(out, 0); }
    size_t at() const { return at_; }

private:
    static constexpr int kMaxDepth = 64;

    size_t skip_ws(size_t at) const { return std::min(text_.find_first_not_of(" \t\r\n", at), text_.size()); }
    bool starts(size_t at, const char * token) const { return text_.compare(at, std::strlen(token), token) == 0; }

    char peek() {
        at_ = skip_ws(at_);
        return at_ < text_.size() ? text_[at_] : '\0';
    }

    bool take(char c) {
        if (peek() != c) return false;
        ++at_;
        return true;
    }

    // The tool's parameter that `name:` at `at` gives, if any.
    json::const_iterator parameter(size_t at) const {
        for (auto it = properties_.begin(); it != properties_.end(); ++it) {
            if (!starts(at, it.key().c_str())) continue;
            const size_t colon = skip_ws(at + it.key().size());
            if (colon < text_.size() && text_[colon] == ':') return it;
        }
        return properties_.end();
    }

    bool object(json & out, int depth) {
        out = json::object();
        if (depth > kMaxDepth || !take('{')) return false;
        if (take('}')) return true;
        do {
            std::string key;
            const char c = peek();
            auto schema = depth == 0 ? parameter(at_) : properties_.end();
            if (schema != properties_.end()) {
                key = schema.key();
                at_ += key.size();
            } else if (at_quote(c) ? !quoted(key) : !bare(key, ":", ",{}[]<>\"'`")) {
                return false;
            } else if (depth == 0) {
                schema = properties_.find(key);
            }
            // Twice the same key: a text without quotes was read wrong.
            if (!take(':') || out.contains(key) || !value(out[key], depth, schema)) return false;
        } while (take(','));
        return take('}');
    }

    bool array(json & out, int depth) {
        out = json::array();
        if (depth > kMaxDepth || !take('[')) return false;
        if (take(']')) return true;
        do {
            out.push_back(nullptr);
            if (!value(out.back(), depth, properties_.end())) return false;
        } while (take(','));
        return take(']');
    }

    // `schema`: the parameter this is the value of, if the tool has it.
    bool value(json & out, int depth, json::const_iterator schema) {
        const bool known = schema != properties_.end();
        const auto fits = [&](const json & value) { return !known || qwen_schema_accepts(*schema, value); };
        const size_t begin = at_;
        const char c = peek();
        if (c == '{' && fits(json::object())) return object(out, depth + 1);
        if (c == '[' && fits(json::array())) return array(out, depth + 1);
        std::string text;
        if (at_quote(c)) {
            if (!quoted(text)) return false;
            out = text;
        } else if (known ? parameter_text(text, begin, *schema) : word(text)) {
            out = json::parse(text, nullptr, false);
            if (out.is_discarded()) out = text;
        } else {
            // An object or a list, but not for a parameter that takes one.
            const size_t open = at_ = skip_ws(begin);
            if (!(c == '{' ? object(out, depth + 1) : array(out, depth + 1))) return false;
            text = text_.substr(open, at_ - open);
            if (text.find(GEMMA_QUOTE) != std::string::npos) text = out.dump();
        }
        // As written, unless the tool wants another type.
        if (!out.is_null() && !fits(out)) out = qwen_parameter_value(text, properties_, schema.key());
        return true;
    }

    bool at_quote(char c) const { return c == '"' || c == '\'' || starts(at_, GEMMA_QUOTE); }

    // A string in Gemma's quotes, in JSON's or in single ones. The caller takes
    // nothing but the next key, value or bracket behind it.
    bool quoted(std::string & out) {
        if (text_[at_] == '"') {
            size_t end = at_ + 1;
            while (end < text_.size() && text_[end] != '"') end += text_[end] == '\\' ? 2 : 1;
            const json string = json::parse(text_.substr(at_, end + 1 - at_), nullptr, false);
            if (!string.is_string()) return false;
            out = string.get<std::string>();
            at_ = end + 1;
            return true;
        }
        const bool single = text_[at_] == '\'';
        const std::string quote = single ? "'" : GEMMA_QUOTE;
        const size_t begin = at_ + quote.size();
        const size_t end = text_.find(quote, begin);
        if (end == std::string::npos) return false;
        out = text_.substr(begin, end - begin);
        at_ = end + quote.size();
        // The model may close a single quote with both: 'text'<|"|>.
        if (single && starts(at_, GEMMA_QUOTE)) at_ += std::strlen(GEMMA_QUOTE);
        return true;
    }

    // Text without quotes up to one of `stops`. False if it holds one of
    // `never`, which could hide where it ends.
    bool bare(std::string & out, const char * stops, const char * never) {
        const size_t end = text_.find_first_of(stops, at_);
        if (end == std::string::npos) return false;
        out = trim_ws(text_.substr(at_, end - at_));
        at_ = end;
        return !out.empty() && out.find_first_of(never) == std::string::npos;
    }

    bool word(std::string & out) { return bare(out, ",}]", " \t\r\n:{[<>\"'`"); }

    // A parameter's text that the model did not quote. It runs to the tool's
    // next parameter, or to the brace and the token that end the call. False if
    // that is not certain, or if white space around it may be part of it.
    bool parameter_text(std::string & out, size_t begin, const json & schema) {
        if (word(out)) {
            const json literal = json::parse(out, nullptr, false);
            if (!literal.is_discarded() && qwen_schema_accepts(schema, literal)) return true;
        }
        int braces = 0;
        for (at_ = begin; at_ < text_.size(); ++at_) {
            const char c = text_[at_];
            if (starts(at_, GEMMA_QUOTE) || starts(at_, GEMMA_CALL_CLOSE)) return false;
            if (c == '{') ++braces;
            if (c == '}' && braces-- == 0) {
                if (!starts(skip_ws(at_ + 1), GEMMA_CALL_CLOSE)) return false;
                break;
            }
            if (c != ',' || braces > 0) continue;
            const size_t next = skip_ws(at_ + 1);
            if (parameter(next) != properties_.end()) {
                const auto even = [&](char quote) {
                    return std::count(text_.begin() + begin, text_.begin() + at_, quote) % 2 == 0;
                };
                if (!even('"') || !even('\'') || !even('`')) return false;
                break;
            }
            // Another key may be a parameter the tool does not have.
            const size_t end = text_.find_first_of(" \t\r\n,:{}[]<>\"'`", next);
            if (end != std::string::npos && text_[end] == ':') return false;
        }
        if (at_ >= text_.size()) return false;
        out = text_.substr(begin, at_ - begin);
        if (!out.empty() && out.front() == ' ') out.erase(0, 1);
        if (!out.empty() && out.back() == ' ') out.pop_back();
        return !out.empty() && trim_ws(out) == out;
    }

    const std::string & text_;
    size_t at_;
    const json & properties_;
};

enum class GemmaCall { read, broken, text };

// Reads the call whose `call:` ends at `at`, and leaves `at` behind it. It is
// `broken` when it is cut off or malformed, and text when no name follows, or
// when text follows without the token that ends it.
GemmaCall read_gemma_call(const std::string & text, size_t & at, const json & tools, ToolParseResult & result) {
    const size_t brace = std::min(text.find('{', at), text.size());
    std::string name = trim_ws(text.substr(at, brace - at));
    // The model may qualify it: default_api:NAME.
    if (!tool_allowed(tools, name)) name.erase(0, name.rfind(':') + 1);
    const bool declared = tool_allowed(tools, name);
    if (!declared && !valid_tool_name(name)) return GemmaCall::text;

    const json properties = tool_parameter_properties(tools, name);
    GemmaArguments arguments(text, brace, properties);
    json args;
    if (!arguments.read(args)) return GemmaCall::broken;
    at = arguments.at();
    const auto next_is = [&](const char * token) {
        at = std::min(text.find_first_not_of(" \t\r\n", at), text.size());
        return text.compare(at, std::strlen(token), token) == 0;
    };
    if (!next_is(GEMMA_CALL_CLOSE) && !next_is(GEMMA_CALL_OPEN) && at < text.size()) return GemmaCall::text;
    while (next_is(GEMMA_CALL_CLOSE)) at += std::strlen(GEMMA_CALL_CLOSE);  // the model may repeat it
    auto & undeclared = result.undeclared_tools;
    if (declared) {
        result.tool_calls.push_back({generate_call_id(), name, args.dump()});
    } else if (std::find(undeclared.begin(), undeclared.end(), name) == undeclared.end()) {
        undeclared.push_back(name);
    }
    return GemmaCall::read;
}

// Reads a text that opens with a call. False when it does not: the other
// patterns may read it, but never look into the arguments of such a call.
//
// Gemma hands over to the application behind its calls. In a reply that does
// not, calls are made only if no text follows them: that would be about them.
// Behind a broken call nothing is read, as that may be text it quotes.
bool parse_gemma_tool_calls(const std::string & text, const json & tools, bool handed_over,
                            ToolParseResult & result) {
    if (text.compare(0, std::strlen(GEMMA_CALL_OPEN), GEMMA_CALL_OPEN) != 0) return false;
    std::string rest;  // the text between the calls and behind them
    for (size_t at = 0; at != std::string::npos;) {
        at += std::strlen(GEMMA_CALL_OPEN);
        size_t next = std::string::npos;
        const GemmaCall call = read_gemma_call(text, at, tools, result);
        if (call == GemmaCall::read) {
            next = text.find(GEMMA_CALL_OPEN, at);
        } else if (call == GemmaCall::broken) {
            const size_t close = text.rfind(GEMMA_CALL_CLOSE);
            at = close == std::string::npos || close < at ? text.size() : close + std::strlen(GEMMA_CALL_CLOSE);
        }
        rest += text.substr(at, next - at);
        at = next;
    }
    rest = trim_ws(rest);
    if (rest == "</think>") rest.clear();  // of the thinking that made them

    if (!rest.empty() && !handed_over) {
        result = {};
        result.quoted = true;
        rest = trim_ws(text);
    }
    result.cleaned_text = rest;
    return true;
}

}  // namespace

ToolParseResult parse_tool_calls(const std::string & raw_text, const json & tools, bool handed_over) {
    // Text no stack is sized for is returned unparsed: the caller treats it
    // as a failed parse instead of the matcher overflowing the stack.
    ToolParseResult unparsed{raw_text, {}};
    if (raw_text.size() > kParseMaxTextBytes) {
        std::fprintf(stderr,
            "[server] tool_call text of %zu bytes exceeds the %zu-byte parse "
            "limit; not parsed\n", raw_text.size(), kParseMaxTextBytes);
        return unparsed;
    }
    struct Call {
        const std::string & text;
        const json & tools;
        bool handed_over;
        ToolParseResult result;
        std::exception_ptr error;
    } call{raw_text, tools, handed_over, {}, nullptr};
    StackJob job{[](void * p) {
        auto * c = static_cast<Call *>(p);
        try {
            if (!parse_gemma_tool_calls(c->text, c->tools, c->handed_over, c->result)) {
                c->result = parse_tool_calls_on_this_stack(c->text, c->tools);
            }
        } catch (...) {
            c->error = std::current_exception();
        }
    }, &call};
    constexpr size_t kParseStackAlignBytes = 64u << 10;
    const size_t raw_stack =
        kParseStackBaseBytes + raw_text.size() * kParseStackPerTextByte;
    const size_t stack_bytes = std::min(
        kParseStackMaxBytes,
        (raw_stack + kParseStackAlignBytes - 1) & ~(kParseStackAlignBytes - 1));
    if (!run_with_stack(stack_bytes, job)) {
        std::fprintf(stderr,
            "[server] tool_call parse thread with a %zu-byte stack could not "
            "start; %zu bytes not parsed\n", stack_bytes, raw_text.size());
        return unparsed;
    }
    if (call.error) std::rethrow_exception(call.error);
    return std::move(call.result);
}

}  // namespace luce::common

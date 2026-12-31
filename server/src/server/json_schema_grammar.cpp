// JSON Schema -> GBNF grammar, for structured output (response_format and
// its equivalents) and anything else that constrains output to a schema.
//
// Adapted from llama.cpp common/json-schema-to-grammar.cpp (release b6500),
// MIT License, Copyright (c) 2023-2024 The ggml authors. The conversion is
// upstream's own, so a schema behaves here as it does in llama-server.
// Changes: the luce::common namespace, the llguidance path left out, and
// the string helpers from llama.cpp's common.h inlined below.

#include "json_schema_grammar.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace luce::common {

namespace {

using json = nlohmann::ordered_json;

std::string string_join(const std::vector<std::string> & values, const std::string & separator) {
    std::ostringstream result;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) result << separator;
        result << values[i];
    }
    return result.str();
}

std::vector<std::string> string_split(const std::string & str, const std::string & delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);
    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }
    parts.push_back(str.substr(start));
    return parts;
}

// True for `true`, `{}` and schemas whose keywords only describe the value, such
// as the {"title": ...} Pydantic writes for `Any`. Other keywords may constrain it.
static bool allows_any_value(const json & schema) {
    // OpenAPI's `nullable` only has an effect next to a `type`.
    static const std::unordered_set<std::string> annotations = {
        "$anchor", "$comment", "$defs", "$dynamicAnchor", "$id", "$schema", "$vocabulary",
        "default", "definitions", "deprecated", "description", "example", "examples",
        "nullable", "readOnly", "title", "writeOnly",
    };
    if (schema.is_boolean()) return schema.get<bool>();
    if (!schema.is_object()) return false;
    for (const auto & member : schema.items()) {
        if (member.key() == "allOf") {
            const json & parts = member.value();
            if (!parts.is_array() || parts.empty() ||
                !std::all_of(parts.begin(), parts.end(), allows_any_value)) return false;
        } else if (annotations.count(member.key()) == 0) {
            return false;
        }
    }
    return true;
}

static std::string build_repetition(const std::string & item_rule, int min_items, int max_items, const std::string & separator_rule = "") {
    auto has_max = max_items != std::numeric_limits<int>::max();

    if (max_items == 0) {
        return "";
    }
    if (min_items == 0 && max_items == 1) {
        return item_rule + "?";
    }

    if (separator_rule.empty()) {
        if (min_items == 1 && !has_max) {
            return item_rule + "+";
        } else if (min_items == 0 && !has_max) {
            return item_rule + "*";
        } else {
            return item_rule + "{" + std::to_string(min_items) + "," + (has_max ? std::to_string(max_items) : "") + "}";
        }
    }

    auto result = item_rule + " " + build_repetition("(" + separator_rule + " " + item_rule + ")", min_items == 0 ? 0 : min_items - 1, has_max ? max_items - 1 : max_items);
    if (min_items == 0) {
        result = "(" + result + ")?";
    }
    return result;
}

// Match the 16-digit integral-part rule. Keep one value beyond either end
// so an impossible bound stays impossible, even after rounding or +/- 1.
constexpr int64_t kMaxInteger = 9'999'999'999'999'999;

static int64_t integer_bound(const json & value, bool round_up) {
    constexpr int64_t outside = kMaxInteger + 1;
    if (value.is_number_unsigned()) {
        return static_cast<int64_t>(std::min<uint64_t>(value.get<uint64_t>(), outside));
    }
    if (value.is_number_integer()) {
        return std::clamp(value.get<int64_t>(), -outside, outside);
    }
    if (!value.is_number_float() || !std::isfinite(value.get<double>())) {
        throw std::runtime_error("integer bounds must be finite numbers");
    }
    const double n = std::clamp<double>(value.get<double>(), -outside, outside);
    return static_cast<int64_t>(round_up ? std::ceil(n) : std::floor(n));
}

// Appends the alternatives that match the integers from lo to hi, both >= 0.
static void append_integer_range(std::ostringstream & out, int64_t lo, int64_t hi) {
    auto digit_range = [&](char from, char to) {
        out << "[";
        if (from == to) {
            out << from;
        } else {
            out << from << "-" << to;
        }
        out << "]";
    };
    auto more_digits = [&](size_t min_digits, size_t max_digits) {
        out << "[0-9]";
        if (min_digits == max_digits && min_digits == 1) {
            return;
        }
        out << "{";
        out << min_digits;
        if (max_digits != min_digits) {
            out << "," << max_digits;
        }
        out << "}";
    };
    std::function<void(const std::string_view &, const std::string_view &)> uniform_range =
        [&](const std::string_view & from, const std::string_view & to) {
            size_t i = 0;
            while (i < from.length() && i < to.length() && from[i] == to[i]) {
                i++;
            }
            if (i > 0) {
                out << "\"" << from.substr(0, i) << "\"";
            }
            if (i < from.length() && i < to.length()) {
                if (i > 0) {
                    out << " ";
                }
                auto sub_len = from.length() - i - 1;
                if (sub_len > 0) {
                    auto from_sub = from.substr(i + 1);
                    auto to_sub = to.substr(i + 1);
                    const std::string sub_zeros(sub_len, '0');
                    const std::string sub_nines(sub_len, '9');
                    if (from_sub == sub_zeros && to_sub == sub_nines) {
                        digit_range(from[i], to[i]);
                        out << " ";
                        more_digits(sub_len, sub_len);
                        return;
                    }

                    auto to_reached = false;
                    out << "(";
                    if (from_sub == sub_zeros) {
                        digit_range(from[i], to[i] - 1);
                        out << " ";
                        more_digits(sub_len, sub_len);
                    } else {
                        out << "[" << from[i] << "] ";
                        out << "(";
                        uniform_range(from_sub, sub_nines);
                        out << ")";
                        if (from[i] < to[i] - 1) {
                            out << " | ";
                            if (to_sub == sub_nines) {
                                digit_range(from[i] + 1, to[i]);
                                to_reached = true;
                            } else {
                                digit_range(from[i] + 1, to[i] - 1);
                            }
                            out << " ";
                            more_digits(sub_len, sub_len);
                        }
                    }
                    if (!to_reached) {
                        out << " | ";
                        digit_range(to[i], to[i]);
                        out << " ";
                        uniform_range(sub_zeros, to_sub);
                    }
                    out << ")";
                } else {
                    out << "[" << from[i] << "-" << to[i] << "]";
                }
            }
        };

    // Compare endpoints at their original widths: the suffix of 105 is
    // "05", not "5". All complete widths in between share one repetition.
    const auto from = std::to_string(lo), to = std::to_string(hi);
    if (from.size() == to.size()) {
        uniform_range(from, to);
        return;
    }
    uniform_range(from, std::string(from.size(), '9'));
    const bool full_last = to.find_first_not_of('9') == std::string::npos;
    const size_t last_width = full_last ? to.size() : to.size() - 1;
    if (last_width > from.size()) {
        out << " | [1-9] ";
        more_digits(from.size(), last_width - 1);
    }
    if (!full_last) {
        out << " | ";
        uniform_range("1" + std::string(to.size() - 1, '0'), to);
    }
}

static std::string bounded_integer_rule(const json & schema) {
    int64_t lower = -kMaxInteger, upper = kMaxInteger;
    if (schema.contains("minimum")) lower = std::max(lower, integer_bound(schema["minimum"], true));
    if (schema.contains("maximum")) upper = std::min(upper, integer_bound(schema["maximum"], false));
    if (schema.contains("exclusiveMinimum")) {
        lower = std::max(lower, integer_bound(schema["exclusiveMinimum"], false) + 1);
    }
    if (schema.contains("exclusiveMaximum")) {
        upper = std::min(upper, integer_bound(schema["exclusiveMaximum"], true) - 1);
    }
    if (lower > upper) throw std::runtime_error("no integer within the schema's bounds and 16-digit limit");

    std::ostringstream out;
    out << "(";
    if (lower <= 0) {
        out << "\"-\" (";
        append_integer_range(out, std::max<int64_t>(0, -upper), -lower);
        out << ")";
        if (upper >= 0) out << " | ";
    }
    if (upper >= 0) append_integer_range(out, std::max<int64_t>(0, lower), upper);
    return out.str() + ") space";
}

// The number rule writes at most 16 digits on each side of the point. Bounds
// are compared as fixed-width digit strings, which stay exact where a double
// would not. One extra leading digit holds the bounds beyond that limit.
// Precision contract: bounds arrive through nlohmann::ordered_json (IEEE-754
// binary64 for floats, 64-bit integer for integers), so float bounds are
// enforced at their shortest round-trip IEEE-754 decimal representation.
// Exponents are emitted only when every exponent of that sign keeps values
// within the schema's bounds (sound subset of RFC 8259 scientific notation).
constexpr size_t kWholeDigits = 17, kFractionDigits = 16;

struct DecimalBound {
    bool negative = false;
    bool zero = true;
    bool exact = true;  // false when digits past the 16th decimal were cut
    std::string digits = std::string(kWholeDigits + kFractionDigits, '0');
};

static DecimalBound decimal_bound(const json & value) {
    if (!value.is_number() || !std::isfinite(value.get<double>())) {
        throw std::runtime_error("number bounds must be finite numbers");
    }
    std::string text;
    if (value.is_number_float()) {
        // The shortest form that parses back is the decimal the schema wrote;
        // dump() may add digits to it (0.09656 -> 0.09656000000000001).
        char buffer[32];
        const auto res = std::to_chars(buffer, buffer + sizeof(buffer), value.get<double>());
        if (res.ec != std::errc{}) {
            throw std::runtime_error("failed to format finite number bound");
        }
        text.assign(buffer, res.ptr);
    } else {
        text = value.dump();
    }
    DecimalBound bound;
    std::string digits;
    int point = 0;
    bool seen_point = false;
    for (size_t i = 0; i < text.size(); i++) {
        const char c = text[i];
        if (c == '-') {
            bound.negative = true;
        } else if (c == '.') {
            seen_point = true;
        } else if (c == 'e' || c == 'E') {
            point += std::stoi(text.substr(i + 1));
            break;
        } else {
            digits += c;
            if (!seen_point) point++;
        }
    }
    for (size_t i = 0; i < digits.size(); i++) {
        if (digits[i] == '0') continue;
        bound.zero = false;
        const int at = static_cast<int>(kWholeDigits) - point + static_cast<int>(i);
        if (at < 0) {
            bound.digits.assign(bound.digits.size(), '9');
            break;
        }
        if (at < static_cast<int>(bound.digits.size())) {
            bound.digits[at] = digits[i];
        } else {
            bound.exact = false;
        }
    }
    return bound;
}

// The next representable decimal up or down. Never called on the last one.
static std::string step_decimal(std::string digits, bool up) {
    const char wrap = up ? '9' : '0';
    size_t i = digits.size();
    while (i > 0 && digits[i - 1] == wrap) {
        digits[--i] = up ? '0' : '9';
    }
    if (i > 0) digits[i - 1] += up ? 1 : -1;
    return digits;
}

// The magnitudes allowed for one sign. An empty `high` allows none.
struct MagnitudeRange {
    std::string low = std::string(kWholeDigits + kFractionDigits, '0');
    std::string high = "0" + std::string(kWholeDigits + kFractionDigits - 1, '9');
    // A negative exponent only moves a value toward zero and a positive one only
    // away from it, so each is safe unless a bound lies in that direction.
    bool can_shrink = true, can_grow = true;

    bool empty() const { return high < low; }

    void at_least(const DecimalBound & bound, bool exclusive) {
        const bool beyond = bound.digits[0] != '0';
        low = std::max(low, !beyond && (exclusive || !bound.exact) ? step_decimal(bound.digits, true) : bound.digits);
        can_shrink = can_shrink && bound.zero;
    }
    void at_most(const DecimalBound & bound, bool exclusive) {
        if (exclusive && bound.exact) {
            if (bound.digits.find_first_not_of('0') == std::string::npos) {
                high.clear();
            } else {
                high = std::min(high, step_decimal(bound.digits, false));
            }
        } else {
            high = std::min(high, bound.digits);
        }
        can_grow = false;
    }
};

// Applies `value >= bound`. For `value <= bound`, negate the bound and swap the signs.
static void apply_lower_bound(DecimalBound bound, bool exclusive, MagnitudeRange & positive, MagnitudeRange & negative) {
    if (bound.negative && !bound.zero) {
        negative.at_most(bound, exclusive);
        return;
    }
    positive.at_least(bound, exclusive);
    if (bound.zero && !exclusive) {
        negative.at_most(bound, false);  // "-0" is still zero
    } else {
        negative.high.clear();
    }
}

// Appends a rule for the decimals from low to high, digit strings of the same
// width. Trailing zeros may be left out, down to min_digits.
static void append_fraction_range(std::ostringstream & out, const std::string & low, const std::string & high, size_t min_digits) {
    const size_t width = low.size();
    if (width == 0) return;
    const bool from_zero = low.find_first_not_of('0') == std::string::npos;
    const bool only_zeros = high.find_first_not_of('0') == std::string::npos;
    const bool to_nines = high.find_first_not_of('9') == std::string::npos;
    if (only_zeros || (from_zero && to_nines)) {
        out << (only_zeros ? "[0]{" : "[0-9]{") << min_digits << "," << width << "}";
        return;
    }
    const std::string low_rest = low.substr(1), high_rest = high.substr(1);
    const std::string zeros(width - 1, '0'), nines(width - 1, '9');
    out << "(";
    if (low[0] == high[0]) {
        out << "[" << low[0] << "] ";
        append_fraction_range(out, low_rest, high_rest, 0);
    } else {
        // Digits whose remaining decimals are all allowed share one class.
        const char first = low_rest == zeros ? low[0] : low[0] + 1;
        const char last = high_rest == nines ? high[0] : high[0] - 1;
        const char * separator = "";
        if (first != low[0]) {
            out << "[" << low[0] << "] ";
            append_fraction_range(out, low_rest, nines, 0);
            separator = " | ";
        }
        if (first <= last) {
            out << separator << "[" << first << "-" << last << "] ";
            append_fraction_range(out, zeros, nines, 0);
            separator = " | ";
        }
        if (last != high[0]) {
            out << separator << "[" << high[0] << "] ";
            append_fraction_range(out, zeros, high_rest, 0);
        }
    }
    out << ")";
    if (from_zero && min_digits == 0) out << "?";
}

static void append_decimal_range(std::ostringstream & out, const MagnitudeRange & range) {
    const std::string zeros(kFractionDigits, '0'), nines(kFractionDigits, '9');
    const int64_t low = std::stoll(range.low.substr(0, kWholeDigits));
    const int64_t high = std::stoll(range.high.substr(0, kWholeDigits));
    const std::string low_fraction = range.low.substr(kWholeDigits);
    const std::string high_fraction = range.high.substr(kWholeDigits);

    const char * separator = "";
    const auto append = [&](int64_t from, int64_t to, const std::string & from_fraction, const std::string & to_fraction) {
        out << separator << "(";
        append_integer_range(out, from, to);
        out << ") (\".\" ";
        append_fraction_range(out, from_fraction, to_fraction, 1);
        out << ")" << (from_fraction == zeros ? "?" : "");
        separator = " | ";
    };
    out << "(";
    if (low == high) {
        append(low, high, low_fraction, high_fraction);
    } else {
        // Only the whole parts at either end restrict the decimals.
        const int64_t first = low_fraction == zeros ? low : low + 1;
        const int64_t last = high_fraction == nines ? high : high - 1;
        if (first != low) append(low, low, low_fraction, nines);
        if (first <= last) append(first, last, zeros, nines);
        if (last != high) append(high, high, zeros, high_fraction);
    }
    out << ")";
    if (range.can_shrink || range.can_grow) {
        const char * sign = !range.can_grow ? "\"-\"" : !range.can_shrink ? "\"+\"?" : "[-+]?";
        out << " ([eE] " << sign << " [0-9]{1,16})?";
    }
}

static std::string bounded_number_rule(const json & schema) {
    MagnitudeRange positive, negative;
    for (const bool exclusive : {false, true}) {
        const char * minimum = exclusive ? "exclusiveMinimum" : "minimum";
        const char * maximum = exclusive ? "exclusiveMaximum" : "maximum";
        if (schema.contains(minimum)) {
            apply_lower_bound(decimal_bound(schema[minimum]), exclusive, positive, negative);
        }
        if (schema.contains(maximum)) {
            DecimalBound bound = decimal_bound(schema[maximum]);
            bound.negative = !bound.negative;
            apply_lower_bound(bound, exclusive, negative, positive);
        }
    }
    if (positive.empty() && negative.empty()) {
        throw std::runtime_error("no number within the schema's bounds and 16-digit limits");
    }
    std::ostringstream out;
    out << "(";
    if (!negative.empty()) {
        out << "\"-\" ";
        append_decimal_range(out, negative);
        if (!positive.empty()) out << " | ";
    }
    if (!positive.empty()) append_decimal_range(out, positive);
    return out.str() + ") space";
}

const std::string SPACE_RULE = "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}";

struct BuiltinRule {
    std::string content;
    std::vector<std::string> deps;
};

std::unordered_map<std::string, BuiltinRule> PRIMITIVE_RULES = {
    {"boolean", {"(\"true\" | \"false\") space", {}}},
    {"decimal-part", {"[0-9]{1,16}", {}}},
    {"integral-part", {"[0] | [1-9] [0-9]{0,15}", {}}},
    {"number", {"(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)? space", {"integral-part", "decimal-part"}}},
    {"integer", {"(\"-\"? integral-part) space", {"integral-part"}}},
    {"value", {"object | array | string | number | boolean | null", {"object", "array", "string", "number", "boolean", "null"}}},
    {"object", {"\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? \"}\" space", {"string", "value"}}},
    {"array", {"\"[\" space ( value (\",\" space value)* )? \"]\" space", {"value"}}},
    {"uuid", {"\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\" space", {}}},
    {"char",   {"[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})", {}}},
    {"string", {"\"\\\"\" char* \"\\\"\" space", {"char"}}},
    {"null", {"\"null\" space", {}}},
};

std::unordered_map<std::string, BuiltinRule> STRING_FORMAT_RULES = {
    {"date", {"[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )", {}}},
    {"time", {"([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )", {}}},
    {"date-time", {"date \"T\" time", {"date", "time"}}},
    {"date-string", {"\"\\\"\" date \"\\\"\" space", {"date"}}},
    {"time-string", {"\"\\\"\" time \"\\\"\" space", {"time"}}},
    {"date-time-string", {"\"\\\"\" date-time \"\\\"\" space", {"date-time"}}}
};

static bool is_reserved_name(const std::string & name) {
    static const std::unordered_set<std::string> RESERVED_NAMES = [] {
        std::unordered_set<std::string> s;
        s.insert("root");
        for (const auto & p : PRIMITIVE_RULES) s.insert(p.first);
        for (const auto & p : STRING_FORMAT_RULES) s.insert(p.first);
        return s;
    }();
    return RESERVED_NAMES.find(name) != RESERVED_NAMES.end();
}

std::regex INVALID_RULE_CHARS_RE("[^a-zA-Z0-9-]+");
std::regex GRAMMAR_LITERAL_ESCAPE_RE("[\r\n\"\\\\]");
std::regex GRAMMAR_RANGE_LITERAL_ESCAPE_RE("[\r\n\"\\]\\-\\\\]");
std::unordered_map<char, std::string> GRAMMAR_LITERAL_ESCAPES = {
    {'\r', "\\r"}, {'\n', "\\n"}, {'"', "\\\""}, {'-', "\\-"}, {']', "\\]"}, {'\\', "\\\\"}
};

std::unordered_set<char> NON_LITERAL_SET = {'|', '.', '(', ')', '[', ']', '{', '}', '*', '+', '?'};

using CodePointRanges = std::vector<std::pair<uint32_t, uint32_t>>;

// Reads one pattern character at `pos`, plain or escaped, as a code point and
// moves past it. Returns false on an escape that is not a single character
// (such as \d) or on malformed UTF-8.
bool read_pattern_char(const std::string & pattern, size_t & pos, uint32_t & code_point, bool in_class) {
    const auto byte = [&](size_t i) -> uint32_t {
        return i < pattern.size() ? static_cast<unsigned char>(pattern[i]) : 0;
    };
    const auto read_hex = [&](size_t digits, uint32_t & value) {
        value = 0;
        for (size_t i = 0; i < digits; ++i) {
            const char digit = static_cast<char>(byte(pos++));
            if (!std::isxdigit(static_cast<unsigned char>(digit))) return false;
            value = value * 16 + std::stoi(std::string(1, digit), nullptr, 16);
        }
        return true;
    };
    uint32_t c = byte(pos++);
    if (c == '\\' && pos < pattern.size()) {
        c = byte(pos++);
        switch (c) {
            case 'f': code_point = '\f'; return true;
            case 'n': code_point = '\n'; return true;
            case 'r': code_point = '\r'; return true;
            case 't': code_point = '\t'; return true;
            case 'x': return read_hex(2, code_point);
            case 'u': {
                if (!read_hex(4, code_point)) return false;
                // A high and a low surrogate in a row spell one character above U+FFFF.
                if (code_point < 0xD800 || code_point > 0xDBFF) return true;
                if (byte(pos) != '\\' || byte(pos + 1) != 'u') return true;
                const size_t after_high = pos;
                uint32_t low = 0;
                pos += 2;
                if (read_hex(4, low) && low >= 0xDC00 && low <= 0xDFFF) {
                    code_point = 0x10000 + ((code_point - 0xD800) << 10) + (low - 0xDC00);
                } else {
                    pos = after_high;
                }
                return true;
            }
            case 'b':
                // Backspace in a character class, a word boundary outside one.
                code_point = '\b';
                return in_class;
            default: break;
        }
        if (std::isalnum(static_cast<int>(c))) return false;
    }
    const int n_continuation = c < 0x80 ? 0 : (c & 0xE0) == 0xC0 ? 1 : (c & 0xF0) == 0xE0 ? 2
                             : (c & 0xF8) == 0xF0 ? 3 : -1;
    if (n_continuation < 0) return false;
    code_point = n_continuation == 0 ? c : c & (0x3F >> n_continuation);
    for (int i = 0; i < n_continuation; ++i) {
        const uint32_t next = byte(pos++);
        if ((next & 0xC0) != 0x80) return false;
        code_point = (code_point << 6) | (next & 0x3F);
    }
    return true;
}

// The code point as it is written in a grammar literal or character class.
std::string grammar_char(uint32_t code_point) {
    if (code_point < 0x80 && std::isalnum(static_cast<int>(code_point))) {
        return std::string(1, static_cast<char>(code_point));
    }
    char buffer[16];
    std::snprintf(buffer, sizeof(buffer),
                  code_point <= 0xFF ? "\\x%02X" : code_point <= 0xFFFF ? "\\u%04X" : "\\U%08X", code_point);
    return buffer;
}

// Characters a JSON string must escape, with the letter that follows the backslash.
const std::vector<std::pair<uint32_t, char>> JSON_SHORT_ESCAPES = {
    {'"', '"'}, {'\\', '\\'}, {'\b', 'b'}, {'\f', 'f'}, {'\n', 'n'}, {'\r', 'r'}, {'\t', 't'},
};

// The grammar literal (without its quotes) for a character inside a JSON string.
std::string json_string_literal(uint32_t code_point) {
    for (const auto & [escaped, letter] : JSON_SHORT_ESCAPES) {
        if (code_point == escaped) return "\\\\" + grammar_char(static_cast<unsigned char>(letter));
    }
    if (code_point < 0x20) {
        char buffer[16];
        std::snprintf(buffer, sizeof(buffer), "\\\\u%04X", code_point);
        return buffer;
    }
    return grammar_char(code_point);
}

// A grammar expression for one character of a JSON string that is inside
// `ranges` (outside them when `negated`). Quotes, backslashes and control
// characters only match in their escaped form, so the string stays valid JSON.
// Empty when no character can match.
std::string json_string_char_class(CodePointRanges ranges, bool negated) {
    std::sort(ranges.begin(), ranges.end());
    if (negated) {
        CodePointRanges complement;
        uint32_t next = 0;
        for (const auto & [first, last] : ranges) {
            if (first > next) complement.emplace_back(next, first - 1);
            next = std::max(next, last + 1);
        }
        if (next <= 0x10FFFF) complement.emplace_back(next, 0x10FFFF);
        ranges = std::move(complement);
    }

    const auto in_ranges = [&](uint32_t code_point) {
        return std::any_of(ranges.begin(), ranges.end(), [&](const auto & range) {
            return range.first <= code_point && code_point <= range.second;
        });
    };
    std::vector<std::string> alternatives;
    std::string escapes;
    for (const auto & [escaped, letter] : JSON_SHORT_ESCAPES) {
        if (in_ranges(escaped)) escapes += grammar_char(static_cast<unsigned char>(letter));
    }
    // The other control characters are written \u0000 to \u001F.
    std::string unicode_escapes[2];
    for (uint32_t control = 0; control < 0x20; ++control) {
        const bool has_short_escape = std::any_of(JSON_SHORT_ESCAPES.begin(), JSON_SHORT_ESCAPES.end(),
                                                  [&](const auto & escape) { return escape.first == control; });
        if (!has_short_escape && in_ranges(control)) {
            unicode_escapes[control / 16] += "0123456789ABCDEF"[control % 16];
        }
    }

    std::string plain;
    const CodePointRanges allowed = {{0x20, '"' - 1}, {'"' + 1, '\\' - 1}, {'\\' + 1, 0x10FFFF}};
    for (const auto & [first, last] : ranges) {
        for (const auto & [allowed_first, allowed_last] : allowed) {
            const uint32_t low = std::max(first, allowed_first);
            const uint32_t high = std::min(last, allowed_last);
            if (low > high) continue;
            plain += grammar_char(low);
            if (low < high) plain += "-" + grammar_char(high);
        }
    }

    if (!plain.empty()) alternatives.push_back("[" + plain + "]");
    if (!escapes.empty()) alternatives.push_back("\"\\\\\" [" + escapes + "]");
    for (int i = 0; i < 2; ++i) {
        if (unicode_escapes[i].empty()) continue;
        alternatives.push_back("\"\\\\u00" + std::to_string(i) + "\" [" + unicode_escapes[i] + "]");
    }
    if (alternatives.empty()) return "";
    if (alternatives.size() == 1 && !plain.empty()) return alternatives[0];
    std::string joined;
    for (const auto & alternative : alternatives) {
        joined += (joined.empty() ? "" : " | ") + alternative;
    }
    return "(" + joined + ")";
}

static std::string replacePattern(const std::string & input, const std::regex & regex, const std::function<std::string(const std::smatch  &)> & replacement) {
    std::smatch match;
    std::string result;

    std::string::const_iterator searchStart(input.cbegin());
    std::string::const_iterator searchEnd(input.cend());

    while (std::regex_search(searchStart, searchEnd, match, regex)) {
        result.append(searchStart, searchStart + match.position());
        result.append(replacement(match));
        searchStart = match.suffix().first;
    }

    result.append(searchStart, searchEnd);

    return result;
}

static std::string format_literal(const std::string & literal) {
    std::string escaped = replacePattern(literal, GRAMMAR_LITERAL_ESCAPE_RE, [&](const std::smatch & match) {
        char c = match.str()[0];
        return GRAMMAR_LITERAL_ESCAPES.at(c);
    });
    return "\"" + escaped + "\"";
}

class SchemaConverter {
public:
    std::function<json(const std::string &)> _fetch_json;
    bool _dotall;
    std::map<std::string, std::string> _rules;
    std::unordered_map<std::string, json> _refs;
    std::unordered_set<std::string> _refs_being_resolved;
    std::unordered_set<std::string> _allof_being_merged;
    std::vector<std::string> _errors;
    std::vector<std::string> _warnings;

    static bool is_allof_annotation_key(const std::string & key) {
        static const std::unordered_set<std::string> annotations = {
            "$anchor", "$comment", "$defs", "$dynamicAnchor", "$id", "$schema", "$vocabulary",
            "default", "definitions", "deprecated", "description", "example", "examples",
            "readOnly", "title", "writeOnly",
        };
        return annotations.count(key) > 0;
    }

    static bool allof_wrapper_has_only_annotations(const json & schema) {
        for (const auto & member : schema.items()) {
            if (member.key() != "allOf" && !is_allof_annotation_key(member.key())) {
                return false;
            }
        }
        return true;
    }

    std::string _add_rule(const std::string & name, const std::string & rule) {
        std::string esc_name = regex_replace(name, INVALID_RULE_CHARS_RE, "-");
        if (_rules.find(esc_name) == _rules.end() || _rules[esc_name] == rule) {
            _rules[esc_name] = rule;
            return esc_name;
        } else {
            int i = 0;
            while (_rules.find(esc_name + std::to_string(i)) != _rules.end() && _rules[esc_name + std::to_string(i)] != rule) {
                i++;
            }
            std::string key = esc_name + std::to_string(i);
            _rules[key] = rule;
            return key;
        }
    }

    std::string _generate_union_rule(const std::string & name, const std::vector<json> & alt_schemas) {
        std::vector<std::string> rules;
        for (size_t i = 0; i < alt_schemas.size(); i++) {
            rules.push_back(visit(alt_schemas[i], name + (name.empty() ? "alternative-" : "-") + std::to_string(i)));
        }
        return string_join(rules, " | ");
    }

    std::string _visit_pattern(const std::string & pattern, const std::string & name) {
        if (pattern.empty()) {
            // An empty JSON Schema pattern matches every string.
            return _add_primitive(name == "root" ? "root" : "string",
                                  PRIMITIVE_RULES.at("string"));
        }
        if (pattern.size() < 2 || pattern.front() != '^' || pattern.back() != '$') {
            _errors.push_back("Pattern must start with '^' and end with '$'");
            return "";
        }
        std::string sub_pattern = pattern.substr(1, pattern.length() - 2);
        if (sub_pattern.empty()) {
            return _add_rule(name, "\"\\\"\" \"\\\"\" space");
        }
        std::unordered_map<std::string, std::string> sub_rule_ids;

        size_t i = 0;
        size_t length = sub_pattern.length();

        using literal_or_rule = std::pair<std::string, bool>;
        auto to_rule = [&](const literal_or_rule & ls) {
            auto is_literal = ls.second;
            auto s = ls.first;
            return is_literal ? "\"" + s + "\"" : s;
        };
        std::function<literal_or_rule(bool, bool *)> transform =
            [&](bool nested, bool * saw_close) -> literal_or_rule {
            size_t start = i;
            std::vector<literal_or_rule> seq;

            auto get_dot = [&]() {
                CodePointRanges excluded;
                if (!_dotall) excluded = {{'\n', '\n'}, {'\r', '\r'}};
                return _add_rule("dot", json_string_char_class(excluded, true));
            };

            // Joins the sequence, merging consecutive literals together.
            auto join_seq = [&]() {
                std::vector<literal_or_rule> ret;

                std::string literal;
                auto flush_literal = [&]() {
                    if (literal.empty()) {
                        return false;
                    }
                    ret.emplace_back(literal, true);
                    literal.clear();
                    return true;
                };

                for (const auto & item : seq) {
                    auto is_literal = item.second;
                    if (is_literal) {
                        literal += item.first;
                    } else {
                        flush_literal();
                        ret.push_back(item);
                    }
                }
                flush_literal();

                std::vector<std::string> results;
                for (const auto & item : ret) {
                    results.push_back(to_rule(item));
                }
                return std::make_pair(string_join(results, " "), false);
            };

            while (i < length) {
                char c = sub_pattern[i];
                if (c == '.') {
                    seq.emplace_back(get_dot(), false);
                    i++;
                } else if (c == '(') {
                    i++;
                    if (i < length && sub_pattern[i] == '?') {
                        if (i + 1 < length && sub_pattern[i + 1] == ':') {
                            i += 2;  // non-capturing group
                        } else {
                            _errors.push_back("Unsupported pattern group syntax");
                            return std::make_pair("", false);
                        }
                    }
                    bool inner_closed = false;
                    auto inner = transform(true, &inner_closed);
                    if (!inner_closed) {
                        _errors.push_back("Unbalanced parentheses");
                    }
                    seq.emplace_back("(" + to_rule(inner) + ")", false);
                } else if (c == ')') {
                    i++;
                    if (!nested) {
                        _errors.push_back("Unbalanced parentheses");
                        return std::make_pair("", false);
                    }
                    if (saw_close) *saw_close = true;
                    return join_seq();
                } else if (c == '[') {
                    i++;
                    const bool negated = i < length && sub_pattern[i] == '^';
                    if (negated) i++;
                    CodePointRanges ranges;
                    while (i < length && sub_pattern[i] != ']') {
                        uint32_t first = 0;
                        bool ok = read_pattern_char(sub_pattern, i, first, true);
                        uint32_t last = first;
                        if (ok && i + 1 < length && sub_pattern[i] == '-' && sub_pattern[i + 1] != ']') {
                            i++;
                            ok = read_pattern_char(sub_pattern, i, last, true);
                        }
                        if (!ok || last < first) {
                            _errors.push_back("Unsupported character class in pattern");
                            return std::make_pair("", false);
                        }
                        ranges.emplace_back(first, last);
                    }
                    if (i >= length) {
                        _errors.push_back("Unbalanced square brackets");
                    }
                    i++;
                    const std::string char_class = json_string_char_class(ranges, negated);
                    if (char_class.empty()) {
                        _errors.push_back("Character class in pattern matches nothing");
                    }
                    seq.emplace_back(char_class, false);
                } else if (c == '|') {
                    seq.emplace_back("|", false);
                    i++;
                } else if (c == '*' || c == '+' || c == '?') {
                    if (seq.empty() || (seq.back().first == "|" && !seq.back().second)) {
                        _errors.push_back("Pattern quantifier has no preceding expression");
                        return std::make_pair("", false);
                    }
                    seq.back() = std::make_pair(to_rule(seq.back()) + c, false);
                    i++;
                } else if (c == '{') {
                    std::string curly_brackets = std::string(1, c);
                    i++;
                    while (i < length && sub_pattern[i] != '}') {
                        curly_brackets += sub_pattern[i];
                        i++;
                    }
                    if (i >= length) {
                        _errors.push_back("Unbalanced curly brackets");
                    }
                    curly_brackets += '}';
                    i++;
                    auto nums = string_split(curly_brackets.substr(1, curly_brackets.length() - 2), ",");
                    int min_times = 0;
                    int max_times = std::numeric_limits<int>::max();
                    try {
                        if (nums.size() == 1) {
                            min_times = max_times = std::stoi(nums[0]);
                        } else if (nums.size() != 2) {
                            _errors.push_back("Wrong number of values in curly brackets");
                        } else {
                            if (!nums[0].empty()) {
                                min_times = std::stoi(nums[0]);
                            }
                            if (!nums[1].empty()) {
                                max_times = std::stoi(nums[1]);
                            }
                        }
                    } catch (const std::exception & e) {
                        _errors.push_back("Invalid number in curly brackets");
                        return std::make_pair("", false);
                    }
                    if (seq.empty() || (seq.back().first == "|" && !seq.back().second)) {
                        _errors.push_back("Pattern quantifier has no preceding expression");
                        return std::make_pair("", false);
                    }
                    auto &last = seq.back();
                    auto &sub = last.first;
                    auto sub_is_literal = last.second;

                    if (!sub_is_literal) {
                        std::string & sub_id = sub_rule_ids[sub];
                        if (sub_id.empty()) {
                            sub_id = _add_rule(name + "-" + std::to_string(sub_rule_ids.size()), sub);
                        }
                        sub = sub_id;
                    }
                    seq.back().first = build_repetition(
                        sub_is_literal ? "\"" + sub + "\"" : sub,
                        min_times,
                        max_times,
                        ""
                    );
                    seq.back().second = false;
                } else {
                    std::string literal;
                    auto is_non_literal = [&](char c) {
                        return NON_LITERAL_SET.find(c) != NON_LITERAL_SET.end();
                    };
                    while (i < length && !is_non_literal(sub_pattern[i])) {
                        size_t next = i;
                        uint32_t code_point = 0;
                        if (!read_pattern_char(sub_pattern, next, code_point, false)) {
                            _errors.push_back("Unsupported escape sequence in pattern");
                            return std::make_pair("", false);
                        }
                        // A quantifier applies to the last character only, so
                        // that character becomes a literal of its own.
                        const bool quantified = next < length &&
                            std::string_view("*+?{").find(sub_pattern[next]) != std::string_view::npos;
                        if (quantified && !literal.empty()) break;
                        literal += json_string_literal(code_point);
                        i = next;
                        if (quantified) break;
                    }
                    if (!literal.empty()) {
                        seq.emplace_back(literal, true);
                    }
                }
            }
            return join_seq();
        };
        return _add_rule(name, "\"\\\"\" (" + to_rule(transform(false, nullptr)) + ") \"\\\"\" space");
    }

    /*
        Returns a rule that matches a JSON string that is none of the provided strings

        not_strings({"a"})
            -> ["] ( [a] char+ | [^"a] char* )? ["] space
        not_strings({"and", "also"})
            -> ["] ( [a] ([l] ([s] ([o] char+ | [^"o] char*) | [^"s] char*) | [n] ([d] char+ | [^"d] char*) | [^"ln] char*) | [^"a] char* )? ["] space
    */
    std::string _not_strings(const std::vector<std::string> & strings) {

        struct TrieNode {
            std::map<char, TrieNode> children;
            bool is_end_of_string;

            TrieNode() : is_end_of_string(false) {}

            void insert(const std::string & string) {
                auto node = this;
                for (char c : string) {
                    node = &node->children[c];
                }
                node->is_end_of_string = true;
            }
        };

        TrieNode trie;
        for (const auto & s : strings) {
            trie.insert(s);
        }

        std::string char_rule = _add_primitive("char", PRIMITIVE_RULES.at("char"));
        std::ostringstream out;
        out << "[\"] ( ";
        std::function<void(const TrieNode &)> visit = [&](const TrieNode & node) {
            std::ostringstream rejects;
            auto first = true;
            for (const auto & kv : node.children) {
                rejects << kv.first;
                if (first) {
                    first = false;
                } else {
                    out << " | ";
                }
                out << "[" << kv.first << "]";
                if (!kv.second.children.empty()) {
                    out << " (";
                    visit(kv.second);
                    out << ")";
                } else if (kv.second.is_end_of_string) {
                    out << " " << char_rule << "+";
                }
            }
            if (!node.children.empty()) {
                if (!first) {
                    out << " | ";
                }
                out << "[^\"" << rejects.str() << "] " << char_rule << "*";
            }
        };
        visit(trie);

        out << " )";
        if (!trie.is_end_of_string) {
            out << "?";
        }
        out << " [\"] space";
        return out.str();
    }

    std::string _resolve_ref(const std::string & ref) {
        std::string ref_name = ref.substr(ref.find_last_of('/') + 1);
        if (_rules.find(ref_name) == _rules.end() && _refs_being_resolved.find(ref) == _refs_being_resolved.end()) {
            _refs_being_resolved.insert(ref);
            json resolved = _refs[ref];
            ref_name = visit(resolved, ref_name);
            _refs_being_resolved.erase(ref);
        }
        return ref_name;
    }

    std::string _build_object_rule(
        const std::vector<std::pair<std::string, json>> & properties,
        const std::unordered_set<std::string> & required,
        const std::string & name,
        const json & additional_properties)
    {
        std::vector<std::string> required_props;
        std::vector<std::string> optional_props;
        std::unordered_map<std::string, std::string> prop_kv_rule_names;
        std::vector<std::string> prop_names;
        for (const auto & kv : properties) {
            const auto &prop_name = kv.first;
            const auto &prop_schema = kv.second;

            std::string prop_rule_name = visit(prop_schema, name + (name.empty() ? "" : "-") + prop_name);
            prop_kv_rule_names[prop_name] = _add_rule(
                name + (name.empty() ? "" : "-") + prop_name + "-kv",
                format_literal(json(prop_name).dump()) + " space \":\" space " + prop_rule_name
            );
            if (required.find(prop_name) != required.end()) {
                required_props.push_back(prop_name);
            } else {
                optional_props.push_back(prop_name);
            }
            prop_names.push_back(prop_name);
        }
        if ((additional_properties.is_boolean() && additional_properties.get<bool>()) || additional_properties.is_object()) {
            std::string sub_name = name + (name.empty() ? "" : "-") + "additional";
            std::string value_rule =
                additional_properties.is_object() ? visit(additional_properties, sub_name + "-value")
                : _add_primitive("value", PRIMITIVE_RULES.at("value"));

            auto key_rule =
                prop_names.empty() ? _add_primitive("string", PRIMITIVE_RULES.at("string"))
                : _add_rule(sub_name + "-k", _not_strings(prop_names));
            std::string kv_rule = _add_rule(sub_name + "-kv", key_rule + " \":\" space " + value_rule);
            prop_kv_rule_names["*"] = kv_rule;
            optional_props.push_back("*");
        }

        std::string rule = "\"{\" space ";
        for (size_t i = 0; i < required_props.size(); i++) {
            if (i > 0) {
                rule += " \",\" space ";
            }
            rule += prop_kv_rule_names[required_props[i]];
        }

        if (!optional_props.empty()) {
            rule += " (";
            if (!required_props.empty()) {
                rule += " \",\" space ( ";
            }

            std::function<std::string(const std::vector<std::string> &, bool)> get_recursive_refs = [&](const std::vector<std::string> & ks, bool first_is_optional) {
                std::string res;
                if (ks.empty()) {
                    return res;
                }
                std::string k = ks[0];
                std::string kv_rule_name = prop_kv_rule_names[k];
                std::string comma_ref = "( \",\" space " + kv_rule_name + " )";
                if (first_is_optional) {
                    res = comma_ref + (k == "*" ? "*" : "?");
                } else {
                    res = kv_rule_name + (k == "*" ? " " + comma_ref + "*" : "");
                }
                if (ks.size() > 1) {
                    res += " " + _add_rule(
                        name + (name.empty() ? "" : "-") + k + "-rest",
                        get_recursive_refs(std::vector<std::string>(ks.begin() + 1, ks.end()), true)
                    );
                }
                return res;
            };

            for (size_t i = 0; i < optional_props.size(); i++) {
                if (i > 0) {
                    rule += " | ";
                }
                rule += get_recursive_refs(std::vector<std::string>(optional_props.begin() + i, optional_props.end()), false);
            }
            if (!required_props.empty()) {
                rule += " )";
            }
            rule += " )?";
        }

        rule += " \"}\" space";

        return rule;
    }

    std::string _add_primitive(const std::string & name, const BuiltinRule & rule) {
        auto n = _add_rule(name, rule.content);
        for (const auto & dep : rule.deps) {
            BuiltinRule dep_rule;
            auto it = PRIMITIVE_RULES.find(dep);
            if (it == PRIMITIVE_RULES.end()) {
                it = STRING_FORMAT_RULES.find(dep);
                if (it == STRING_FORMAT_RULES.end()) {
                    _errors.push_back("Rule " + dep + " not known");
                    continue;
                }
            }
            if (_rules.find(dep) == _rules.end()) {
                _add_primitive(dep, it->second);
            }
        }
        return n;
    }

public:
    SchemaConverter(
        const std::function<json(const std::string &)> & fetch_json,
        bool dotall)
          : _fetch_json(fetch_json), _dotall(dotall)
    {
        _rules["space"] = SPACE_RULE;
    }

    void resolve_refs(json & schema, const std::string & url) {
        /*
        * Resolves all $ref fields in the given schema, fetching any remote schemas,
        * replacing each $ref with absolute reference URL and populates _refs with the
        * respective referenced (sub)schema dictionaries.
        */
        auto is_data_keyword = [](const std::string & key) {
            return key == "const" || key == "default" || key == "enum" ||
                   key == "example" || key == "examples";
        };
        auto is_schema_map_keyword = [](const std::string & key) {
            return key == "$defs" || key == "definitions" || key == "properties" ||
                   key == "patternProperties" || key == "dependentSchemas" ||
                   key == "dependencies";
        };

        std::function<void(json &, bool)> visit_refs = [&](json & n, bool in_map) {
            if (n.is_array()) {
                for (auto & x : n) {
                    visit_refs(x, false);
                }
            } else if (n.is_object()) {
                if (in_map) {
                    for (auto & kv : n.items()) {
                        visit_refs(kv.value(), false);
                    }
                    return;
                }
                if (n.contains("$ref") && n["$ref"].is_string()) {
                    std::string ref = n["$ref"];
                    if (_refs.find(ref) == _refs.end()) {
                        json target;
                        if (ref.find("https://") == 0) {
                            std::string base_url = ref.substr(0, ref.find('#'));
                            auto it = _refs.find(base_url);
                            if (it != _refs.end()) {
                                target = it->second;
                            } else {
                                // Fetch the referenced schema and resolve its refs
                                auto referenced = _fetch_json(ref);
                                resolve_refs(referenced, base_url);
                                _refs[base_url] = referenced;
                            }
                            if (ref.find('#') == std::string::npos || ref.substr(ref.find('#') + 1).empty()) {
                                return;
                            }
                        } else if (ref.find("#/") == 0) {
                            target = schema;
                            n["$ref"] = url + ref;
                            ref = url + ref;
                        } else {
                            _errors.push_back("Unsupported ref: " + ref);
                            return;
                        }
                        std::string pointer = ref.substr(ref.find('#') + 1);
                        std::vector<std::string> tokens = string_split(pointer, "/");
                        for (size_t i = 1; i < tokens.size(); ++i) {
                            std::string sel = tokens[i];
                            if (target.is_null() || !target.contains(sel)) {
                                _errors.push_back("Error resolving ref " + ref + ": " + sel + " not in " + target.dump());
                                return;
                            }
                            target = target[sel];
                        }
                        _refs[ref] = target;
                    }
                }
                // Also visit schema-bearing siblings next to a $ref (e.g. a recursive model's $defs),
                // while skipping literal data keywords like default/examples/const/enum.
                for (auto & kv : n.items()) {
                    const std::string & key = kv.key();
                    if (key == "$ref" || is_data_keyword(key)) continue;
                    visit_refs(kv.value(), is_schema_map_keyword(key));
                }
            }
        };

        visit_refs(schema, false);
    }

    std::string _generate_constant_rule(const json & value) {
        return format_literal(value.dump());
    }

    bool _read_array_bounds(const json & schema, int & min_items, int & max_items) {
        min_items = 0;
        max_items = std::numeric_limits<int>::max();
        auto read_nonneg_bound = [&](const char * key, int & out, bool allow_null) -> bool {
            if (!schema.contains(key)) return true;
            const json & val = schema[key];
            if (allow_null && val.is_null()) return true;
            if (!val.is_number_integer()) {
                _errors.push_back(std::string(key) + " must be a non-negative integer: " + schema.dump());
                return false;
            }
            if (val.is_number_unsigned()) {
                const uint64_t u = val.get<uint64_t>();
                out = u >= static_cast<uint64_t>(std::numeric_limits<int>::max())
                    ? std::numeric_limits<int>::max()
                    : static_cast<int>(u);
                return true;
            }
            const int64_t s = val.get<int64_t>();
            if (s < 0) {
                _errors.push_back(std::string(key) + " must be non-negative: " + schema.dump());
                return false;
            }
            out = s >= static_cast<int64_t>(std::numeric_limits<int>::max())
                ? std::numeric_limits<int>::max()
                : static_cast<int>(s);
            return true;
        };
        if (!read_nonneg_bound("minItems", min_items, false) ||
            !read_nonneg_bound("maxItems", max_items, true)) {
            return false;
        }
        if (min_items > max_items) {
            _errors.push_back("Unsatisfiable array schema: " + schema.dump());
            return false;
        }
        return true;
    }

    // Array made of the `prefixItems` elements (all required, like a plain tuple)
    // followed by elements matching `items`, where true is any value and false none.
    std::string _generate_rest_array_rule(const json & schema, const std::string & name) {
        const std::string dash = name.empty() ? "" : "-";
        const json & items = schema["items"];
        const json prefix = schema.contains("prefixItems") && schema["prefixItems"].is_array()
            ? schema["prefixItems"] : json::array();
        const int prefix_len = static_cast<int>(prefix.size());

        int min_items = 0;
        int max_items = std::numeric_limits<int>::max();
        if (!_read_array_bounds(schema, min_items, max_items)) {
            return "";
        }
        const bool closed = items.is_boolean() && !items.get<bool>();
        if (closed && min_items > prefix_len) {
            _errors.push_back("Unsatisfiable array schema: " + schema.dump());
            return "";
        }
        if (closed) {
            max_items = std::min(max_items, prefix_len);
        }

        std::string rule = "\"[\" space ";
        const int used = std::min(prefix_len, max_items);
        for (int i = 0; i < used; i++) {
            if (i > 0) {
                rule += " \",\" space ";
            }
            rule += visit(prefix[i], name + dash + "tuple-" + std::to_string(i));
        }

        const int rest_min = std::max(0, min_items - used);
        const int rest_max = max_items == std::numeric_limits<int>::max() ? max_items : max_items - used;
        if (rest_max > 0) {
            const std::string item_rule = items.is_boolean()
                ? _add_primitive("value", PRIMITIVE_RULES.at("value"))
                : visit(items, name + dash + "item");
            if (used == 0) {
                rule += build_repetition(item_rule, rest_min, rest_max, "\",\" space");
            } else {
                const std::string more = _add_rule(name + dash + "more", "\",\" space " + item_rule);
                rule += " " + build_repetition(more, rest_min, rest_max);
            }
        }
        rule += " \"]\" space";
        return rule;
    }

    // Reject schema keywords this converter cannot enforce in GBNF so a
    // constrained reply cannot silently violate the caller's schema.
    // Trivial no-ops (uniqueItems: false, minProperties: 0) are accepted.
    bool _check_unsupported_constraints(const json & schema) {
        const size_t errors_before = _errors.size();
        if (schema.contains("multipleOf")) {
            const json & val = schema["multipleOf"];
            bool valid_positive = false;
            if (val.is_number_unsigned()) {
                valid_positive = val.get<uint64_t>() > 0;
            } else if (val.is_number_integer()) {
                valid_positive = val.get<int64_t>() > 0;
            } else if (val.is_number_float()) {
                const double d = val.get<double>();
                valid_positive = std::isfinite(d) && d > 0.0;
            }
            _errors.push_back(valid_positive
                ? "Unsupported JSON schema keyword 'multipleOf': " + schema.dump()
                : "multipleOf must be a positive finite number: " + schema.dump());
        }
        if (schema.contains("uniqueItems")) {
            const json & val = schema["uniqueItems"];
            if (!val.is_boolean()) {
                _errors.push_back("uniqueItems must be a boolean: " + schema.dump());
            } else if (val.get<bool>()) {
                _errors.push_back("Unsupported JSON schema keyword 'uniqueItems': " + schema.dump());
            }
        }
        if (schema.contains("minProperties")) {
            const json & val = schema["minProperties"];
            if (val.is_number_unsigned()) {
                if (val.get<uint64_t>() > 0) {
                    _errors.push_back("Unsupported JSON schema keyword 'minProperties': " + schema.dump());
                }
            } else if (val.is_number_integer()) {
                const int64_t s = val.get<int64_t>();
                if (s < 0) {
                    _errors.push_back("minProperties must be non-negative: " + schema.dump());
                } else if (s > 0) {
                    _errors.push_back("Unsupported JSON schema keyword 'minProperties': " + schema.dump());
                }
            } else if (val.is_number_float()) {
                const double d = val.get<double>();
                if (!std::isfinite(d) || std::trunc(d) != d) {
                    _errors.push_back("minProperties must be a non-negative integer: " + schema.dump());
                } else if (d < 0.0) {
                    _errors.push_back("minProperties must be non-negative: " + schema.dump());
                } else if (d > 0.0) {
                    _errors.push_back("Unsupported JSON schema keyword 'minProperties': " + schema.dump());
                }
            } else {
                _errors.push_back("minProperties must be a non-negative integer: " + schema.dump());
            }
        }
        if (schema.contains("contains")) {
            _errors.push_back("Unsupported JSON schema keyword 'contains': " + schema.dump());
        }
        return _errors.size() == errors_before;
    }

    std::string visit(const json & schema, const std::string & name) {
        if (schema.is_object() && !_check_unsupported_constraints(schema)) {
            return "";
        }
        json schema_type = schema.contains("type") ? schema["type"] : json();
        std::string schema_format = schema.contains("format") ? schema["format"].get<std::string>() : "";
        std::string rule_name = is_reserved_name(name) ? name + "-" : name.empty() ? "root" : name;

        if (schema.contains("$ref")) {
            return _add_rule(rule_name, _resolve_ref(schema["$ref"]));
        } else if (allows_any_value(schema)) {
            return _add_rule(rule_name, _add_primitive("value", PRIMITIVE_RULES.at("value")));
        } else if (schema.contains("oneOf") || schema.contains("anyOf")) {
            std::vector<json> alt_schemas = schema.contains("oneOf") ? schema["oneOf"].get<std::vector<json>>() : schema["anyOf"].get<std::vector<json>>();
            return _add_rule(rule_name, _generate_union_rule(name, alt_schemas));
        } else if (schema_type.is_array()) {
            std::vector<json> schema_types;
            for (const auto & t : schema_type) {
                json schema_copy(schema);
                schema_copy["type"] = t;
                schema_types.push_back(schema_copy);
            }
            return _add_rule(rule_name, _generate_union_rule(name, schema_types));
        } else if (schema.contains("const")) {
            return _add_rule(rule_name, _generate_constant_rule(schema["const"]) + " space");
        } else if (schema.contains("enum")) {
            std::vector<std::string> enum_values;
            for (const auto & v : schema["enum"]) {
                enum_values.push_back(_generate_constant_rule(v));
            }
            return _add_rule(rule_name, "(" + string_join(enum_values, " | ") + ") space");
        } else if ((schema_type.is_null() || schema_type == "object")
                && (schema.contains("properties") ||
                    (schema.contains("additionalProperties") && schema["additionalProperties"] != true))) {
            std::unordered_set<std::string> required;
            if (schema.contains("required") && schema["required"].is_array()) {
                for (const auto & item : schema["required"]) {
                    if (item.is_string()) {
                        required.insert(item.get<std::string>());
                    }
                }
            }
            std::vector<std::pair<std::string, json>> properties;
            if (schema.contains("properties")) {
                for (const auto & prop : schema["properties"].items()) {
                    properties.emplace_back(prop.key(), prop.value());
                }
            }
            return _add_rule(rule_name,
                _build_object_rule(
                    properties, required, name,
                    schema.contains("additionalProperties") ? schema["additionalProperties"] : json()));
        } else if ((schema_type.is_null() || schema_type == "object" || schema_type == "string") && schema.contains("allOf")) {
            // One component is that component when the wrapper only adds
            // annotations (description, default, title, ...). Visiting it keeps
            // the target's own type and required list, and a recursive model
            // goes through _resolve_ref instead of being copied in forever.
            if (schema["allOf"].is_array() && schema["allOf"].size() == 1 &&
                allof_wrapper_has_only_annotations(schema)) {
                return visit(schema["allOf"][0], name);
            }
            for (const auto & member : schema.items()) {
                const auto & k = member.key();
                if (k != "allOf" && k != "type" && k != "required" && !is_allof_annotation_key(k)) {
                    _errors.push_back("Unsupported sibling keyword with allOf: " + k);
                    return "";
                }
            }
            // A merge copies the referenced properties in, so a model that
            // reaches this same allOf again would never finish.
            const std::string merge_key = schema.dump();
            if (!_allof_being_merged.insert(merge_key).second) {
                _errors.push_back("Recursive allOf is not supported: " + merge_key);
                return "";
            }
            struct MergeGuard {
                std::unordered_set<std::string> & set;
                const std::string & key;
                ~MergeGuard() { set.erase(key); }
            } merge_guard{_allof_being_merged, merge_key};
            std::unordered_set<std::string> required;
            std::unordered_set<std::string> wrapper_required;
            if (schema.contains("required") && schema["required"].is_array()) {
                for (const auto & item : schema["required"]) {
                    if (item.is_string()) {
                        const auto req_key = item.get<std::string>();
                        required.insert(req_key);
                        wrapper_required.insert(req_key);
                    }
                }
            }
            std::vector<std::pair<std::string, json>> properties;
            std::map<std::string, size_t> enum_values;
            std::string hybrid_name = name;
            std::unordered_set<std::string> ref_chain;
            std::function<void(const json &, bool)> add_component = [&](const json & comp_schema, bool is_required) {
                if (comp_schema.is_object() && !_check_unsupported_constraints(comp_schema)) {
                    return;
                }
                if (comp_schema.contains("$ref")) {
                    if (!comp_schema["$ref"].is_string()) {
                        _errors.push_back("Invalid $ref in allOf");
                        return;
                    }
                    const std::string ref = comp_schema["$ref"];
                    if (_refs.find(ref) == _refs.end()) {
                        _errors.push_back("Unresolved $ref in allOf: " + ref);
                        return;
                    }
                    if (!ref_chain.insert(ref).second) {
                        _errors.push_back("Circular $ref in allOf: " + ref);
                        return;
                    }
                    add_component(_refs[ref], is_required);
                    ref_chain.erase(ref);
                } else {
                    if (schema_type.is_string()) {
                        if (comp_schema.contains("type") && comp_schema["type"].is_string() &&
                            comp_schema["type"] != schema_type) {
                            _errors.push_back("Conflicting type in allOf: " +
                                schema_type.get<std::string>() + " vs " +
                                comp_schema["type"].get<std::string>());
                            return;
                        }
                        if (schema_type == "string" && comp_schema.contains("properties")) {
                            _errors.push_back("Conflicting type in allOf: string wrapper with object properties");
                            return;
                        }
                    }
                    if (comp_schema.contains("properties")) {
                        const bool has_explicit_required =
                            comp_schema.contains("required") && comp_schema["required"].is_array();
                        if (has_explicit_required) {
                            for (const auto & item : comp_schema["required"]) {
                                if (item.is_string()) {
                                    required.insert(item.get<std::string>());
                                }
                            }
                        }
                        for (const auto & prop : comp_schema["properties"].items()) {
                            properties.emplace_back(prop.key(), prop.value());
                            if (is_required && !has_explicit_required) {
                                required.insert(prop.key());
                            }
                        }
                    } else if (comp_schema.contains("enum")) {
                        for (const auto & v : comp_schema["enum"]) {
                            const auto rule = _generate_constant_rule(v);
                            if (enum_values.find(rule) == enum_values.end()) {
                                enum_values[rule] = 0;
                            }
                            enum_values[rule] += 1;
                        }
                    } else if (schema["allOf"].is_array() && schema["allOf"].size() == 1) {
                        _errors.push_back("Unsupported allOf component with sibling constraints");
                    } else {
                      // todo warning
                    }
                }
            };
            for (auto & t : schema["allOf"]) {
                if (t.contains("anyOf")) {
                    for (auto & tt : t["anyOf"]) {
                        add_component(tt, false);
                    }
                } else {
                    add_component(t, true);
                }
            }
            if (!_errors.empty()) {
                return "";
            }
            for (const auto & req_key : wrapper_required) {
                const bool found = std::any_of(properties.begin(), properties.end(),
                    [&](const auto & kv) { return kv.first == req_key; });
                if (!found) {
                    _errors.push_back("Required property not declared in allOf properties: " + req_key);
                    return "";
                }
            }
            std::string merged_rule;
            if (!enum_values.empty()) {
                std::vector<std::string> enum_intersection;
                for (const auto & p : enum_values) {
                    if (p.second == schema["allOf"].size()) {
                        enum_intersection.push_back(p.first);
                    }
                }
                if (!enum_intersection.empty()) {
                    merged_rule = "(" + string_join(enum_intersection, " | ") + ") space";
                }
            }
            if (merged_rule.empty()) {
                if (schema_type == "string") {
                    _errors.push_back("Unsupported string allOf without enum intersection");
                    return "";
                }
                merged_rule = _build_object_rule(properties, required, hybrid_name, json());
            }
            return _add_rule(rule_name, merged_rule);
        } else if ((schema_type.is_null() || schema_type == "array") && (schema.contains("items") || schema.contains("prefixItems"))) {
            const bool has_prefix = schema.contains("prefixItems") && schema["prefixItems"].is_array();
            // `items` next to `prefixItems`, or a boolean `items`, only describes the
            // elements after the prefix.
            if (schema.contains("items") && (schema["items"].is_boolean() || (has_prefix && !schema["items"].is_array()))) {
                return _add_rule(rule_name, _generate_rest_array_rule(schema, name));
            }
            json items = schema.contains("items") ? schema["items"] : schema["prefixItems"];
            if (items.is_array()) {
                std::string rule = "\"[\" space ";
                for (size_t i = 0; i < items.size(); i++) {
                    if (i > 0) {
                        rule += " \",\" space ";
                    }
                    rule += visit(items[i], name + (name.empty() ? "" : "-") + "tuple-" + std::to_string(i));
                }
                rule += " \"]\" space";
                return _add_rule(rule_name, rule);
            } else {
                int min_items = 0;
                int max_items = std::numeric_limits<int>::max();
                if (!_read_array_bounds(schema, min_items, max_items)) {
                    return "";
                }
                std::string item_rule_name = visit(items, name + (name.empty() ? "" : "-") + "item");

                return _add_rule(rule_name, "\"[\" space " + build_repetition(item_rule_name, min_items, max_items, "\",\" space") + " \"]\" space");
            }
        } else if (schema_type == "array" && (schema.contains("minItems") || schema.contains("maxItems"))) {
            // Without `items` the elements can be any value; the length bounds still apply.
            int min_items = 0;
            int max_items = std::numeric_limits<int>::max();
            if (!_read_array_bounds(schema, min_items, max_items)) {
                return "";
            }
            const std::string value_rule = _add_primitive("value", PRIMITIVE_RULES.at("value"));

            return _add_rule(rule_name, "\"[\" space " + build_repetition(value_rule, min_items, max_items, "\",\" space") + " \"]\" space");
        } else if ((schema_type.is_null() || schema_type == "string") && schema.contains("pattern")) {
            return _visit_pattern(schema["pattern"], rule_name);
        } else if ((schema_type.is_null() || schema_type == "string") && std::regex_match(schema_format, std::regex("^uuid[1-5]?$"))) {
            return _add_primitive(rule_name == "root" ? "root" : schema_format, PRIMITIVE_RULES.at("uuid"));
        } else if ((schema_type.is_null() || schema_type == "string") && STRING_FORMAT_RULES.find(schema_format + "-string") != STRING_FORMAT_RULES.end()) {
            auto prim_name = schema_format + "-string";
            return _add_rule(rule_name, _add_primitive(prim_name, STRING_FORMAT_RULES.at(prim_name)));
        } else if (schema_type == "string" && (schema.contains("minLength") || schema.contains("maxLength"))) {
            std::string char_rule = _add_primitive("char", PRIMITIVE_RULES.at("char"));
            int min_len = schema.contains("minLength") ? schema["minLength"].get<int>() : 0;
            int max_len = schema.contains("maxLength") ? schema["maxLength"].get<int>() : std::numeric_limits<int>::max();
            return _add_rule(rule_name, "\"\\\"\" " + build_repetition(char_rule, min_len, max_len) + " \"\\\"\" space");
        } else if (schema_type == "integer" && (schema.contains("minimum") || schema.contains("exclusiveMinimum") || schema.contains("maximum") || schema.contains("exclusiveMaximum"))) {
            return _add_rule(rule_name, bounded_integer_rule(schema));
        } else if (schema_type == "number" && (schema.contains("minimum") || schema.contains("exclusiveMinimum") || schema.contains("maximum") || schema.contains("exclusiveMaximum"))) {
            return _add_rule(rule_name, bounded_number_rule(schema));
        } else if (schema_type == "object") {
            return _add_rule(rule_name, _add_primitive("object", PRIMITIVE_RULES.at("object")));
        } else {
            if (!schema_type.is_string() || PRIMITIVE_RULES.find(schema_type.get<std::string>()) == PRIMITIVE_RULES.end()) {
                _errors.push_back("Unrecognized schema: " + schema.dump());
                return "";
            }
            return _add_primitive(rule_name == "root" ? "root" : schema_type.get<std::string>(), PRIMITIVE_RULES.at(schema_type.get<std::string>()));
        }
    }

    void check_errors() {
        if (!_errors.empty()) {
            throw std::runtime_error("JSON schema conversion failed:\n" + string_join(_errors, "\n"));
        }
        if (!_warnings.empty()) {
            fprintf(stderr, "WARNING: JSON schema conversion was incomplete: %s\n", string_join(_warnings, "; ").c_str());
        }
    }

    std::string format_grammar() {
        std::stringstream ss;
        for (const auto & kv : _rules) {
            ss << kv.first << " ::= " << kv.second << std::endl;
        }
        return ss.str();
    }
};

}  // namespace

std::string json_schema_to_grammar(const nlohmann::ordered_json & schema) {
    return build_grammar([&](const GrammarBuilder & callbacks) {
        auto copy = schema;
        callbacks.resolve_refs(copy);
        callbacks.add_schema("", copy);
    });
}

std::string build_grammar(const std::function<void(const GrammarBuilder &)> & cb,
                          const GrammarOptions & options) {
    SchemaConverter converter([&](const std::string &) { return json(); }, options.dotall);
    GrammarBuilder builder {
        /* .add_rule = */ [&](const std::string & name, const std::string & rule) {
            return converter._add_rule(name, rule);
        },
        /* .add_schema = */ [&](const std::string & name, const nlohmann::ordered_json & schema) {
            return converter.visit(schema, name == "root" ? "" : name);
        },
        /* .resolve_refs = */ [&](nlohmann::ordered_json & schema) {
            converter.resolve_refs(schema, "");
        },
    };
    cb(builder);
    converter.check_errors();
    return converter.format_grammar();
}

}  // namespace luce::common

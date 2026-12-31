// Structured output: GBNF matching, JSON schema grammars, the per-request
// constraint and the sampler that honours it. Pure logic: no model or GPU.
#include "CppUnitTestFramework.hpp"

#include "common/gbnf.h"
#include "common/output_constraint.h"
#include "common/sampler.h"
#include "gguf.h"
#include "server/http_server.h"
#include "server/json_schema_grammar.h"
#include "server/tokenizer.h"
#include "server/tool_parser.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace luce::common;

namespace {

struct OutputConstraintFixture {};

std::unique_ptr<gbnf::Matcher> compile(const std::string & grammar) {
    std::string error;
    auto matcher = gbnf::Matcher::compile(grammar, "root", error);
    if (!matcher) std::fprintf(stderr, "grammar error: %s\n", error.c_str());
    return matcher;
}

bool matches(const std::string & grammar, const std::string & text) {
    auto matcher = compile(grammar);
    if (!matcher) return false;
    matcher->accept_bytes(text);
    return !matcher->dead() && matcher->can_end();
}

// A toy vocabulary: a fenced-JSON habit the grammar must break, the JSON
// pieces it should pick instead, a tool-call opener and an end token.
enum Tok : int32_t {
    FENCE, OBJ_OPEN, OBJ_CLOSE, KEY_A, COLON, ONE, NEWLINE, TOOL_CALL, THINK_END,
    PROSE, NUL_BYTE, END, CLOSE_LT, THINK_WORD, CLOSE_GT, N_TOK,
};

std::shared_ptr<const ConstraintVocab> toy_vocab() {
    std::vector<std::string> pieces(N_TOK);
    pieces[FENCE] = "```json";
    pieces[OBJ_OPEN] = "{";
    pieces[OBJ_CLOSE] = "}";
    pieces[KEY_A] = "\"a\"";
    pieces[COLON] = ":";
    pieces[ONE] = "1";
    pieces[NEWLINE] = "\n";
    pieces[TOOL_CALL] = "<tool_call>";
    pieces[THINK_END] = "</think>";
    pieces[PROSE] = "Sure";
    pieces[NUL_BYTE] = std::string(1, '\0');
    pieces[END] = "<|im_end|>";
    pieces[CLOSE_LT] = "</";
    pieces[THINK_WORD] = "think";
    pieces[CLOSE_GT] = ">";
    return ConstraintVocab::build(std::move(pieces), {END});
}

const char * kSchemaA = R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false})";

std::shared_ptr<OutputConstraint> schema_constraint(OutputConstraint::Options options = {},
                                                    std::vector<std::string> openers = {}) {
    const auto schema = nlohmann::ordered_json::parse(kSchemaA);
    auto matcher = compile(http_detail::output_constraint_grammar(schema, openers));
    options.release_prefixes = std::move(openers);
    return std::make_shared<OutputConstraint>(toy_vocab(), std::move(matcher), std::move(options));
}

// Logits that prefer `best`, then everything else equally.
std::vector<float> prefer(int32_t best) {
    std::vector<float> logits(N_TOK, 0.0f);
    logits[(size_t) best] = 10.0f;
    return logits;
}

}  // namespace

TEST_CASE(OutputConstraintFixture, gbnf_matches_literals_ranges_and_repetition) {
    const std::string grammar = "root ::= \"x\" [0-9]{1,3} (\",\" [a-z]+)*\n";
    CHECK(matches(grammar, "x1"));
    CHECK(matches(grammar, "x123,ab,c"));
    CHECK(!matches(grammar, "x1234"));
    CHECK(!matches(grammar, "y1"));
    CHECK(!matches(grammar, "x"));  // a prefix, not a sentence
}

TEST_CASE(OutputConstraintFixture, gbnf_reports_parse_errors) {
    std::string error;
    CHECK(gbnf::Matcher::compile("root ::= missing\n", "root", error) == nullptr);
    CHECK(!error.empty());
    CHECK(gbnf::Matcher::compile("start ::= \"a\"\n", "root", error) == nullptr);
    CHECK(gbnf::Matcher::compile("root ::= root \"a\"\n", "root", error) == nullptr);
}

TEST_CASE(OutputConstraintFixture, gbnf_follows_utf8_split_across_pieces) {
    auto matcher = compile("root ::= \"é\" \"!\"\n");
    CHECK(matcher != nullptr);
    matcher->accept_bytes("\xC3");     // first byte of é
    CHECK(!matcher->dead());
    matcher->accept_bytes("\xA9!");    // its continuation, then !
    CHECK(!matcher->dead());
    CHECK(matcher->can_end());
}

TEST_CASE(OutputConstraintFixture, schema_grammar_accepts_documents_and_rejects_others) {
    const auto schema = nlohmann::ordered_json::parse(kSchemaA);
    const std::string grammar = json_schema_to_grammar(schema);
    CHECK(matches(grammar, "{\"a\": 1}"));
    CHECK(matches(grammar, "{\n  \"a\": 42\n}"));
    CHECK(!matches(grammar, "{\"a\": \"one\"}"));          // wrong type
    CHECK(!matches(grammar, "{\"a\": 1, \"b\": 2}"));      // additionalProperties
    CHECK(!matches(grammar, "```json\n{\"a\": 1}\n```"));  // fenced
}

TEST_CASE(OutputConstraintFixture, integer_bounds_keep_decimal_width_and_sign) {
    using Schema = nlohmann::ordered_json;
    struct Range {
        Schema bounds;
        std::vector<std::string> valid, invalid;
    };
    const Range ranges[] = {
        {{{"minimum", 105}}, {"105", "110", "200", "1000"}, {"15", "99", "100", "104", "0105"}},
        {{{"maximum", -100}}, {"-100", "-999", "-1000"}, {"-10", "-99", "-0100", "0"}},
        {{{"minimum", -101}, {"maximum", 12}}, {"-101", "-9", "0", "12"}, {"-102", "13", "00"}},
        {{{"minimum", 1.5}, {"maximum", 3.5}}, {"2", "3"}, {"1", "4"}},
        {{{"exclusiveMinimum", -2.5}, {"exclusiveMaximum", -0.5}}, {"-2", "-1"}, {"-3", "0"}},
        {{{"minimum", 1}, {"exclusiveMinimum", 9}, {"maximum", 100}, {"exclusiveMaximum", 11}},
         {"10"}, {"1", "9", "11", "100"}},
        {{{"exclusiveMinimum", 2147483647}}, {"2147483648", "3000000000"}, {"0", "2147483647"}},
        {{{"maximum", -2147483648LL}}, {"-2147483648", "-3000000000"}, {"-2147483647", "1"}},
        {{{"minimum", 9007199254740993ULL}}, {"9007199254740993", "9999999999999999"},
         {"9007199254740992", "10000000000000000"}},
    };
    for (const auto & range : ranges) {
        auto schema = range.bounds;
        schema["type"] = "integer";
        const auto root = compile(json_schema_to_grammar(schema));
        REQUIRE(root != nullptr);
        const auto accepts = [&](const std::string & text) {
            auto matcher = *root;
            matcher.accept_bytes(text);
            return matcher.can_end();
        };
        for (const auto & text : range.valid) CHECK(accepts(text));
        for (const auto & text : range.invalid) CHECK(!accepts(text));
    }
}

TEST_CASE(OutputConstraintFixture, integer_bounds_reject_empty_intervals_before_decode) {
    using Schema = nlohmann::ordered_json;
    const auto schema = Schema::parse(R"({"type":"integer","minimum":1.1,"exclusiveMaximum":2})");
    CHECK_THROW(std::runtime_error, json_schema_to_grammar(schema));
    const auto outside = Schema::parse(R"({"type":"integer","minimum":18446744073709551615})");
    CHECK_THROW(std::runtime_error, json_schema_to_grammar(outside));
    const auto nested = Schema::parse(R"({
        "type":"object","properties":{"id":{"type":"integer","minimum":100,"maximum":99}},
        "required":["id"]})");
    CHECK_THROW(std::runtime_error, http_detail::output_constraint_grammar(nested, {}));
}

TEST_CASE(OutputConstraintFixture, number_bounds_limit_whole_part_and_decimals) {
    using Schema = nlohmann::ordered_json;
    struct Range {
        const char * bounds;
        std::vector<std::string> valid, invalid;
    };
    const Range ranges[] = {
        {R"({"minimum":0,"maximum":1})", {"0", "-0.0", "0.5", "1", "1.000", "1e-5"},
         {"-0.1", "1.0000000000000001", "1.5", "2", "1e3", "00.5", "1."}},
        {R"({"minimum":0.25})", {"0.25", "0.250", "0.3", "7", "10.01"}, {"0", "0.2", "0.249", "-1"}},
        {R"({"minimum":-1.5,"maximum":2.5})", {"-1.5", "-0.3", "0", "2.50"}, {"-1.51", "-2", "2.51", "3"}},
        {R"({"minimum":99.5,"maximum":105.25})", {"99.5", "100", "104.99", "105.25"}, {"99.4", "9.9", "105.26", "106"}},
        {R"({"minimum":0.5,"maximum":0.5})", {"0.5", "0.50"}, {"0", "0.4", "0.51", "1"}},
        {R"({"exclusiveMinimum":0,"exclusiveMaximum":1})", {"0.0000000000000001", "0.9999999999999999"},
         {"0", "0.0", "-0", "-0.0", "1", "1.0"}},
        {R"({"exclusiveMinimum":1e-20,"maximum":1})", {"0.0000000000000001"}, {"0", "0.0"}},
        {R"({"minimum":1,"exclusiveMinimum":2,"maximum":9,"exclusiveMaximum":3})", {"2.1", "2.9"}, {"1", "2", "3", "9"}},
        {R"({"maximum":-100.1})", {"-100.1", "-101", "-2000.5"}, {"-100", "-100.09", "0", "101"}},
        {R"({"maximum":-0.09656})", {"-0.09656", "-0.1"}, {"-0.09655"}},
        // An exponent is allowed only where it cannot cross a bound.
        {R"({"minimum":10})", {"10e2", "12.5E+3"}, {"10e-2", "1e5"}},
        {R"({"minimum":1,"maximum":10})", {"2"}, {"2e0", "2e-1", "2e1"}},
        {R"({"minimum":0})", {"0", "1e-5", "2.5E+3"}, {"-1", "-1e-5"}},
        {R"({"exclusiveMinimum":0})", {"1e-5", "0.1"}, {"0", "0e5", "-1"}},
    };
    for (const auto & range : ranges) {
        auto schema = Schema::parse(range.bounds);
        schema["type"] = "number";
        const auto root = compile(json_schema_to_grammar(schema));
        REQUIRE(root != nullptr);
        const auto accepts = [&](const std::string & text) {
            auto matcher = *root;
            matcher.accept_bytes(text);
            return !matcher.dead() && matcher.can_end();
        };
        for (const auto & text : range.valid) CHECK(accepts(text));
        for (const auto & text : range.invalid) CHECK(!accepts(text));
    }
    const std::string nullable = json_schema_to_grammar(Schema::parse(R"({"type":["number","null"],"maximum":1})"));
    CHECK(matches(nullable, "null"));
    CHECK(matches(nullable, "0.5"));
    CHECK(!matches(nullable, "1.5"));
    for (const char * bounds : {R"({"type":"number","minimum":2,"maximum":1})",
                                R"({"type":"number","exclusiveMinimum":1,"maximum":1})",
                                R"({"type":"number","minimum":1e16})",
                                R"({"type":"number","minimum":0,"exclusiveMinimum":true})"}) {
        CHECK_THROW(std::runtime_error, json_schema_to_grammar(Schema::parse(bounds)));
    }
}

// Differential check against an exact decimal JSON number validator:
// 1) Soundness: every accepted literal is valid JSON and satisfies all schema bounds
//    under exact decimal comparison (0 false accepts across signs, boundaries, exponents).
// 2) Fixed-point completeness: every valid fixed-point literal within the 16-whole /
//    16-fraction digit grammar window that satisfies all bounds is accepted.
TEST_CASE(OutputConstraintFixture, number_bounds_differential_soundness_and_fixed_point_completeness) {
    using Schema = nlohmann::ordered_json;

    // Exact decimal representation: value = (neg ? -1 : 1) * sig * 10^exp (sig has no leading/trailing zeros; 0 -> neg=false, sig="").
    struct ExactDec {
        bool neg = false;
        std::string sig;
        int64_t exp = 0;  // exponent of least-significant digit
    };
    auto parse_exact_dec = [](const std::string & s, ExactDec & out) -> bool {
        out = {};
        if (s.empty()) return false;
        size_t i = 0;
        if (s[i] == '-') { out.neg = true; ++i; }
        if (i >= s.size()) return false;
        if (s[i] == '0') {
            ++i;
            if (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) return false;  // leading zero
        } else if (s[i] >= '1' && s[i] <= '9') {
            while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) out.sig += s[i++];
        } else {
            return false;
        }
        int64_t frac_digits = 0;
        if (i < s.size() && s[i] == '.') {
            ++i;
            if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
            while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
                out.sig += s[i++];
                ++frac_digits;
            }
        }
        int64_t e_part = 0;
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            bool e_neg = false;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) { e_neg = (s[i] == '-'); ++i; }
            if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
            while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
                if (e_part < 1000000000000LL) e_part = e_part * 10 + (s[i] - '0');
                ++i;
            }
            if (e_neg) e_part = -e_part;
        }
        if (i != s.size()) return false;
        size_t first_nz = out.sig.find_first_not_of('0');
        if (first_nz == std::string::npos) {
            out.neg = false;
            out.sig.clear();
            out.exp = 0;
            return true;
        }
        size_t last_nz = out.sig.find_last_not_of('0');
        const int64_t trimmed_trailing = static_cast<int64_t>(out.sig.size() - 1 - last_nz);
        out.sig = out.sig.substr(first_nz, last_nz - first_nz + 1);
        out.exp = e_part - frac_digits + trimmed_trailing;
        return true;
    };
    auto cmp_exact_dec = [](const ExactDec & a, const ExactDec & b) -> int {
        const bool az = a.sig.empty(), bz = b.sig.empty();
        if (az && bz) return 0;
        if (az) return b.neg ? 1 : -1;
        if (bz) return a.neg ? -1 : 1;
        if (a.neg != b.neg) return a.neg ? -1 : 1;
        const int64_t a_msd = a.exp + static_cast<int64_t>(a.sig.size()) - 1;
        const int64_t b_msd = b.exp + static_cast<int64_t>(b.sig.size()) - 1;
        int mag = 0;
        if (a_msd != b_msd) {
            mag = (a_msd < b_msd) ? -1 : 1;
        } else {
            const size_t n = std::max(a.sig.size(), b.sig.size());
            for (size_t k = 0; k < n; ++k) {
                const char ca = k < a.sig.size() ? a.sig[k] : '0';
                const char cb = k < b.sig.size() ? b.sig[k] : '0';
                if (ca != cb) { mag = (ca < cb) ? -1 : 1; break; }
            }
        }
        return a.neg ? -mag : mag;
    };
    auto json_bound_to_exact = [&](const Schema & v) -> ExactDec {
        std::string text;
        if (v.is_number_float()) {
            char buf[32];
            auto res = std::to_chars(buf, buf + sizeof(buf), v.get<double>());
            REQUIRE(res.ec == std::errc{});
            text.assign(buf, res.ptr);
        } else {
            text = v.dump();
        }
        ExactDec d;
        REQUIRE(parse_exact_dec(text, d));
        return d;
    };

    const std::vector<std::string> candidates = {
        "-1000000", "-1000.5", "-100.1000000000000001", "-100.1", "-100.0999999999999999",
        "-100", "-10.5", "-10", "-1.51", "-1.5", "-1.49", "-1", "-0.5",
        "-0.09657", "-0.09656", "-0.09655", "-0.05", "-0.0000000000000001",
        "-0.0", "-0", "0", "0.0", "0.0000000000000001", "0.05", "0.09656",
        "0.2499", "0.25", "0.2500", "0.5", "0.9999999999999999",
        "1", "1.0", "1.0000000000000001", "1.9999999999999998", "2", "2.0000000000000001",
        "2.5", "2.51", "9.99", "10", "10.01", "99.49", "99.5", "100", "105.25", "105.26",
        "1000000", "9999999999999999",
        // Exponents and invalid JSON number syntax
        "0e0", "-0e-5", "0e+5", "1e-5", "1e-16", "1e0", "1e5", "10e-2", "10e2",
        "-1e-5", "-1e5", "-100.1e+2", "0.5e-10", "2.5E+3", "00", "01", ".5", "1.", "--1", "+1",
    };

    const char * schemas[] = {
        R"({"type":"number","minimum":0,"maximum":1})",
        R"({"type":"number","exclusiveMinimum":0,"exclusiveMaximum":1})",
        R"({"type":"number","minimum":0,"maximum":0})",
        R"({"type":"number","minimum":-0.0,"maximum":0.0})",
        R"({"type":"number","minimum":-1.5,"maximum":2.5})",
        R"({"type":"number","minimum":-100.1,"maximum":-0.09656})",
        R"({"type":"number","exclusiveMinimum":-100.1,"exclusiveMaximum":-0.09656})",
        R"({"type":"number","minimum":0.25})",
        R"({"type":"number","maximum":0})",
        R"({"type":"number","exclusiveMaximum":0})",
        R"({"type":"number","minimum":0})",
        R"({"type":"number","exclusiveMinimum":0})",
        R"({"type":"number","minimum":10})",
        R"({"type":"number","maximum":1.9999999999999998})",
        R"({"type":"number","exclusiveMaximum":2})",
        R"({"type":"number","minimum":99.5,"maximum":105.25})",
        R"({"type":"number","minimum":0,"exclusiveMaximum":1e-17})",
        R"({"type":"number","exclusiveMinimum":-1e-17,"maximum":0})",
        R"({"type":"number","minimum":-1e20,"maximum":1e20})",
    };

    for (const char * raw : schemas) {
        const auto schema = Schema::parse(raw);
        const auto root = compile(json_schema_to_grammar(schema));
        REQUIRE(root != nullptr);

        auto satisfies = [&](const ExactDec & val) -> bool {
            if (schema.contains("minimum") && cmp_exact_dec(val, json_bound_to_exact(schema["minimum"])) < 0) return false;
            if (schema.contains("exclusiveMinimum") && cmp_exact_dec(val, json_bound_to_exact(schema["exclusiveMinimum"])) <= 0) return false;
            if (schema.contains("maximum") && cmp_exact_dec(val, json_bound_to_exact(schema["maximum"])) > 0) return false;
            if (schema.contains("exclusiveMaximum") && cmp_exact_dec(val, json_bound_to_exact(schema["exclusiveMaximum"])) >= 0) return false;
            return true;
        };

        for (const auto & cand : candidates) {
            auto matcher = *root;
            matcher.accept_bytes(cand);
            const bool accepted = !matcher.dead() && matcher.can_end();
            ExactDec val;
            const bool valid_json = parse_exact_dec(cand, val);
            const bool in_bounds = valid_json && satisfies(val);

            // Soundness: grammar must NEVER accept an invalid or out-of-bounds number.
            if (accepted) {
                CHECK(valid_json);
                CHECK(in_bounds);
            }
            // Fixed-point completeness: plain decimals (no exponent) within the 16-whole/16-frac
            // digit window that satisfy the bounds must always be accepted.
            const bool has_exp = cand.find('e') != std::string::npos || cand.find('E') != std::string::npos;
            if (in_bounds && !has_exp) {
                CHECK(accepted);
            }
        }
    }
}

TEST_CASE(OutputConstraintFixture, schema_grammar_applies_items_after_prefix_items) {
    const auto grammar = [](const char * schema) {
        return json_schema_to_grammar(nlohmann::ordered_json::parse(schema));
    };

    const auto typed = grammar(R"({"type":"array","prefixItems":[{"type":"integer"}],"items":{"type":"string"}})");
    CHECK(matches(typed, "[1]"));
    CHECK(matches(typed, "[1,\"a\",\"b\"]"));
    CHECK(!matches(typed, "[\"a\"]"));
    CHECK(!matches(typed, "[1,2]"));

    const auto closed = grammar(R"({"type":"array","prefixItems":[{"type":"integer"}],"items":false})");
    CHECK(matches(closed, "[1]"));
    CHECK(!matches(closed, "[1,2]"));

    const auto open = grammar(R"({"type":"array","prefixItems":[{"type":"integer"}],"items":true,"maxItems":2})");
    CHECK(matches(open, "[1,\"a\"]"));
    CHECK(!matches(open, "[1,2,3]"));

    const auto any = grammar(R"({"type":"array","items":true,"minItems":1})");
    CHECK(matches(any, "[1,\"a\",null]"));
    CHECK(!matches(any, "[]"));

    const auto none = grammar(R"({"type":"array","items":false})");
    CHECK(matches(none, "[]"));
    CHECK(!matches(none, "[1]"));
}

TEST_CASE(OutputConstraintFixture, schema_grammar_keeps_property_order_and_enums) {
    const auto schema = nlohmann::ordered_json::parse(R"({
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "genre": {"type": "string", "enum": ["drama", "sci-fi"]}
        },
        "required": ["title", "genre"]
    })");
    const std::string grammar = json_schema_to_grammar(schema);
    CHECK(matches(grammar, R"({"title": "Alien", "genre": "sci-fi"})"));
    CHECK(!matches(grammar, R"({"title": "Alien", "genre": "horror"})"));
    CHECK(!matches(grammar, R"({"genre": "sci-fi", "title": "Alien"})"));
}

TEST_CASE(OutputConstraintFixture, schema_grammar_escapes_backslashes_in_literals) {
    const auto quoted = json_schema_to_grammar(nlohmann::ordered_json::parse(R"({"enum": ["He said \"hi\""]})"));
    CHECK(matches(quoted, R"("He said \"hi\"")"));

    const auto newline = json_schema_to_grammar(nlohmann::ordered_json::parse(R"({"const": "a\nb"})"));
    CHECK(matches(newline, R"("a\nb")"));
    CHECK(!matches(newline, "\"a\nb\""));  // a raw newline is not valid JSON

    const auto path = json_schema_to_grammar(nlohmann::ordered_json::parse(R"({"const": "C:\\tmp"})"));
    CHECK(matches(path, R"("C:\\tmp")"));
    CHECK(!matches(path, R"("C:\tmp")"));

    const auto paths = json_schema_to_grammar(nlohmann::ordered_json::parse(R"({"enum": ["C:\\tmp", "D:\\"]})"));
    CHECK(matches(paths, R"("D:\\")"));
    CHECK(!matches(paths, R"("C:\tmp")"));

    const auto key = json_schema_to_grammar(nlohmann::ordered_json::parse(
        R"({"type": "object", "properties": {"a\"b": {"type": "integer"}}, "required": ["a\"b"]})"));
    CHECK(matches(key, R"({"a\"b": 1})"));

    const auto slash_key = json_schema_to_grammar(nlohmann::ordered_json::parse(
        R"({"type": "object", "properties": {"a\\b": {"type": "integer"}}, "required": ["a\\b"]})"));
    CHECK(matches(slash_key, R"({"a\\b": 1})"));
    CHECK(!matches(slash_key, R"({"a\b": 1})"));
}

namespace {

std::string pattern_grammar(const std::string & pattern) {
    return json_schema_to_grammar({{"type", "string"}, {"pattern", pattern}});
}

}  // namespace

TEST_CASE(OutputConstraintFixture, schema_pattern_keeps_the_string_valid_json) {
    // '.' and a negated class match a quote, a backslash or a tab, but JSON
    // only allows them escaped.
    for (const char * pattern : {"^.+$", "^[^,]+$"}) {
        const auto grammar = pattern_grammar(pattern);
        CHECK(matches(grammar, R"("plain é 😀")"));
        CHECK(matches(grammar, R"("he\"llo")"));
        CHECK(matches(grammar, R"("C:\\tmp")"));
        CHECK(matches(grammar, R"("a\tb")"));
        CHECK(!matches(grammar, R"("he"llo")"));
        CHECK(!matches(grammar, R"("C:\")"));
        CHECK(!matches(grammar, R"("C:\qmp")"));
        CHECK(!matches(grammar, "\"a\tb\""));
    }
    CHECK(!matches(pattern_grammar("^.+$"), R"("a\nb")"));  // '.' excludes line breaks
    CHECK(!matches(pattern_grammar("^[^,]+$"), R"("a,b")"));
    CHECK(!matches(pattern_grammar("^[^\"]+$"), R"("a\"b")"));  // excluded, escaped or not
}

TEST_CASE(OutputConstraintFixture, schema_pattern_escapes_json_specials_in_literals) {
    const auto quoted = pattern_grammar("^a\"b$");
    CHECK(matches(quoted, R"("a\"b")"));
    CHECK(!matches(quoted, R"("a"b")"));

    const auto path = pattern_grammar(R"(^C:\\[a-z]+$)");
    CHECK(matches(path, R"("C:\\tmp")"));
    CHECK(!matches(path, R"("C:\tmp")"));

    const auto newline = pattern_grammar(R"(^a\nb$)");
    CHECK(matches(newline, R"("a\nb")"));
    CHECK(!matches(newline, "\"a\nb\""));
}

TEST_CASE(OutputConstraintFixture, schema_pattern_reads_escaped_characters) {
    // Two \u escapes spell one emoji.
    for (const char * pattern : {R"(^\uD83D\uDE00+$)", R"(^[\uD83D\uDE00]+$)"}) {
        CHECK(matches(pattern_grammar(pattern), "\"\xF0\x9F\x98\x80\xF0\x9F\x98\x80\""));
    }

    const auto backspace = pattern_grammar(R"(^[\b]$)");
    CHECK(matches(backspace, R"("\b")"));
    CHECK(!matches(backspace, R"("b")"));

    // Control characters without a short escape are written as \u00XX.
    for (const char * pattern : {"^.$", R"(^[\x01]$)", R"(^[^a]$)"}) {
        CHECK(matches(pattern_grammar(pattern), R"("\u0001")"));
    }
    CHECK(matches(pattern_grammar(R"(^[\x10-\x1F]$)"), R"("\u001F")"));
    CHECK(!matches(pattern_grammar(R"(^[^\x01]$)"), R"("\u0001")"));
}

TEST_CASE(OutputConstraintFixture, schema_pattern_quantifies_one_character) {
    const auto dots = pattern_grammar(R"(^a\.+$)");
    CHECK(matches(dots, R"("a...")"));
    CHECK(!matches(dots, R"("a.a.")"));

    const auto accents = pattern_grammar("^caf\xC3\xA9+$");
    CHECK(matches(accents, "\"caf\xC3\xA9\xC3\xA9\""));

    const auto hex = pattern_grammar(R"(^\x41+[\-\]]$)");
    CHECK(matches(hex, R"("AA-")"));
    CHECK(matches(hex, R"("A]")"));
}

TEST_CASE(OutputConstraintFixture, schema_pattern_rejects_malformed_quantifiers_without_crashing) {
    using Schema = nlohmann::ordered_json;
    for (const char * text : {
             R"({"type":"string","pattern":"^*$"})",
             R"({"type":"string","pattern":"^+$"})",
             R"({"type":"string","pattern":"^?$"})",
             R"({"type":"string","pattern":"^{2}$"})",
             R"({"type":"string","pattern":"^a|*$"})",
             R"({"type":"string","pattern":"^(a$"})",
         }) {
        const auto schema = Schema::parse(text);
        CHECK_THROW(std::runtime_error, json_schema_to_grammar(schema));
    }
}

TEST_CASE(OutputConstraintFixture, schema_pattern_handles_empty_and_non_capturing_groups) {
    using Schema = nlohmann::ordered_json;
    const auto any = json_schema_to_grammar(Schema::parse(R"({"type":"string","pattern":""})"));
    CHECK(matches(any, "\"\""));
    CHECK(matches(any, "\"anything\""));
    CHECK(!matches(any, "123"));

    const auto empty = json_schema_to_grammar(Schema::parse(R"({"type":"string","pattern":"^$"})"));
    CHECK(matches(empty, "\"\""));
    CHECK(!matches(empty, "\"a\""));

    const auto group = json_schema_to_grammar(Schema::parse(R"({"type":"string","pattern":"^(?:a|b)$"})"));
    CHECK(matches(group, "\"a\""));
    CHECK(matches(group, "\"b\""));
    CHECK(!matches(group, "\"c\""));

    // An escaped literal pipe is an expression, not the alternation operator.
    const auto escaped_pipe = json_schema_to_grammar(
        Schema::parse(R"({"type":"string","pattern":"^\\|*$"})"));
    CHECK(matches(escaped_pipe, "\"\""));
    CHECK(matches(escaped_pipe, "\"||\""));
    CHECK(!matches(escaped_pipe, "\"a\""));
}

TEST_CASE(OutputConstraintFixture, schema_grammar_applies_array_bounds_without_items) {
    const auto grammar = [](const char * schema) {
        return json_schema_to_grammar(nlohmann::ordered_json::parse(schema));
    };

    const auto at_most_one = grammar(R"({"type":"array","maxItems":1})");
    CHECK(matches(at_most_one, "[]"));
    CHECK(matches(at_most_one, "[1]"));
    CHECK(matches(at_most_one, "[[1,2,3]]"));  // only the outer array is bounded
    CHECK(!matches(at_most_one, "[1,2]"));

    const auto at_least_one = grammar(R"({"type":"array","minItems":1})");
    CHECK(matches(at_least_one, "[1]"));
    CHECK(matches(at_least_one, "[1,2,3]"));
    CHECK(!matches(at_least_one, "[]"));

    const auto mixed = grammar(R"({"type":"array","minItems":2,"maxItems":3})");
    CHECK(matches(mixed, R"([{"a": 1}, "b"])"));
    CHECK(matches(mixed, "[1.5, true, null]"));
    CHECK(!matches(mixed, "[1]"));
    CHECK(!matches(mixed, "[1,2,3,4]"));

    const auto empty = grammar(R"({"type":"array","maxItems":0})");
    CHECK(matches(empty, "[]"));
    CHECK(!matches(empty, "[1]"));

    const auto property = grammar(
        R"({"type":"object","properties":{"tags":{"type":"array","maxItems":1}},"required":["tags"]})");
    CHECK(matches(property, R"({"tags": ["a"]})"));
    CHECK(!matches(property, R"({"tags": ["a", "b"]})"));

    const auto nullable = grammar(R"({"type":["array","null"],"minItems":1})");
    CHECK(matches(nullable, "null"));
    CHECK(matches(nullable, "[1]"));
    CHECK(!matches(nullable, "[]"));

    const auto unbounded = grammar(R"({"type":"array"})");
    CHECK(matches(unbounded, "[]"));
    CHECK(matches(unbounded, "[1,2,3]"));

    // Negative or inverted bounds must fail conversion instead of recursing in build_repetition.
    for (const char * bad : {
             R"({"type":"array","maxItems":-1})",
             R"({"type":"array","minItems":-1})",
             R"({"type":"array","minItems":3,"maxItems":1})",
             R"({"type":"array","items":{"type":"string"},"maxItems":-1})",
             R"({"type":"array","items":{"type":"string"},"minItems":2,"maxItems":1})",
             R"({"type":"array","items":true,"minItems":-1,"maxItems":-1})",
         }) {
        CHECK_THROW(std::runtime_error, grammar(bad));
    }
}

// Pydantic v1 and OpenAPI 3.0 generators wrap a reference in a one-item allOf
// to give it a description or a default.
TEST_CASE(OutputConstraintFixture, schema_grammar_follows_a_ref_wrapped_in_allof) {
    // A self-referential model: copying the target's properties in never ends.
    const auto node = nlohmann::ordered_json::parse(R"({
        "$ref": "#/definitions/Node",
        "definitions": {"Node": {
            "title": "Node",
            "type": "object",
            "properties": {
                "value": {"title": "Value", "type": "integer"},
                "next": {"title": "Next", "description": "next node",
                         "allOf": [{"$ref": "#/definitions/Node"}]}
            },
            "required": ["value"]
        }}
    })");
    const std::string list = http_detail::output_constraint_grammar(node, {});
    CHECK(matches(list, R"({"value": 1})"));
    CHECK(matches(list, R"({"value": 1, "next": {"value": 2, "next": {"value": 3}}})"));
    CHECK(!matches(list, R"({"value": 1, "next": {}})"));
    CHECK(!matches(list, R"({"next": {"value": 2}})"));

    // The target keeps its own required list and its own type.
    const auto wrapped = nlohmann::ordered_json::parse(R"({
        "type": "object",
        "properties": {
            "home": {"description": "where", "allOf": [{"$ref": "#/$defs/Address"}]},
            "tags": {"default": [], "allOf": [{"$ref": "#/$defs/Tags"}]}
        },
        "required": ["home", "tags"],
        "$defs": {
            "Address": {"type": "object",
                        "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                        "required": ["city"]},
            "Tags": {"type": "array", "items": {"type": "string"}}
        }
    })");
    const std::string grammar = json_schema_to_grammar(wrapped);
    CHECK(matches(grammar, R"({"home": {"city": "x"}, "tags": ["a"]})"));
    CHECK(matches(grammar, R"({"home": {"city": "x", "zip": "1"}, "tags": []})"));
    CHECK(!matches(grammar, R"({"home": {"zip": "1"}, "tags": []})"));
    CHECK(!matches(grammar, R"({"home": {"city": "x"}, "tags": {}})"));
}

// Pydantic writes a recursive model as a $ref next to its $defs, so the
// references inside those definitions have to be resolved too.
TEST_CASE(OutputConstraintFixture, schema_grammar_resolves_refs_in_defs_beside_a_root_ref) {
    const std::string grammar = json_schema_to_grammar(nlohmann::ordered_json::parse(R"({
        "$defs": {
            "Point": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
            "Shape": {"type": "object",
                      "properties": {"center": {"$ref": "#/$defs/Point"},
                                     "children": {"type": "array", "items": {"$ref": "#/$defs/Shape"}}},
                      "required": ["center"]}
        },
        "$ref": "#/$defs/Shape"
    })"));
    CHECK(matches(grammar, R"({"center": {"x": 1}, "children": [{"center": {"x": 2}}]})"));
    CHECK(!matches(grammar, R"({"center": {}})"));
    CHECK(!matches(grammar, R"({"center": {"x": 1}, "children": [{"x": 2}]})"));
}

// Literal "$ref" keys inside data keywords (default, examples, const, enum) must
// not be treated as schema references, whereas properties literally named "default"
// or "$ref" inside "properties" still map to real subschemas.
TEST_CASE(OutputConstraintFixture, schema_grammar_skips_data_keywords_but_resolves_property_names) {
    const std::string grammar = json_schema_to_grammar(nlohmann::ordered_json::parse(R"({
        "$defs": {
            "Point": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
        },
        "type": "object",
        "properties": {
            "default": {"$ref": "#/$defs/Point"},
            "$ref": {"type": "string"}
        },
        "required": ["default", "$ref"],
        "default": {"$ref": "not-a-schema-ref"},
        "examples": [{"$ref": "#/$defs/DoesNotExist"}]
    })"));
    CHECK(matches(grammar, R"({"default": {"x": 7}, "$ref": "ok"})"));
    CHECK(!matches(grammar, R"({"default": {}, "$ref": "ok"})"));
    CHECK(!matches(grammar, R"({"default": {"x": 7}, "$ref": 123})"));
}

// Merging several components copies the referenced properties in, so a model
// that reaches the same allOf again has no finite grammar: refuse it.
TEST_CASE(OutputConstraintFixture, schema_grammar_refuses_a_recursive_allof_merge) {
    const auto throws = [](const char * text) {
        try {
            json_schema_to_grammar(nlohmann::ordered_json::parse(text));
        } catch (const std::runtime_error &) {
            return true;
        }
        return false;
    };
    CHECK(throws(R"({
        "$ref": "#/$defs/Node",
        "$defs": {"Node": {"type": "object", "properties": {
            "value": {"type": "integer"},
            "next": {"allOf": [{"$ref": "#/$defs/Node"},
                               {"properties": {"note": {"type": "string"}}}]}
        }}}
    })"));
    CHECK(throws(R"({
        "allOf": [{"$ref": "#/$defs/A"}, {"properties": {"note": {"type": "string"}}}],
        "$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}
    })"));

    // A merge that does not come back to itself still builds.
    const std::string merged = json_schema_to_grammar(nlohmann::ordered_json::parse(R"({
        "allOf": [{"$ref": "#/$defs/A"}, {"properties": {"b": {"type": "integer"}}}],
        "$defs": {"A": {"type": "object", "properties": {"a": {"type": "integer"}}}}
    })"));
    CHECK(matches(merged, R"({"a": 1, "b": 2})"));

    // Sibling validation constraints next to a 1-item allOf must not be discarded:
    // wrapper `required` intersects with the target, and conflicting/unsupported
    // sibling keywords fail conversion instead of accepting invalid instances.
    const std::string tightened = json_schema_to_grammar(nlohmann::ordered_json::parse(R"({
        "type": "object",
        "required": ["zip"],
        "allOf": [{"$ref": "#/$defs/Address"}],
        "$defs": {
            "Address": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "zip": {"type": "string"},
                    "note": {"type": "string"}
                },
                "required": ["city"]
            }
        }
    })"));
    CHECK(matches(tightened, R"({"city": "x", "zip": "1"})"));
    CHECK(matches(tightened, R"({"city": "x", "zip": "1", "note": "ok"})"));
    CHECK(!matches(tightened, R"({"city": "x"})"));
    CHECK(!matches(tightened, R"({"zip": "1"})"));

    CHECK(throws(R"({
        "type": "string",
        "allOf": [{"$ref": "#/$defs/Address"}],
        "$defs": {"Address": {"type": "object", "properties": {"city": {"type": "string"}}}}
    })"));
    CHECK(throws(R"({
        "type": "object",
        "allOf": [{"$ref": "#/$defs/Tags"}],
        "$defs": {"Tags": {"type": "array", "items": {"type": "string"}}}
    })"));
    CHECK(throws(R"({
        "minLength": 5,
        "allOf": [{"$ref": "#/$defs/Name"}],
        "$defs": {"Name": {"type": "string"}}
    })"));
}

TEST_CASE(OutputConstraintFixture, schema_grammar_accepts_any_value_without_constraints) {
    const auto grammar = [](const std::string & schema) {
        return json_schema_to_grammar(nlohmann::ordered_json::parse(schema));
    };

    for (const char * any : {"{}", "true", R"({"title":"Value"})", R"({"description":"d","default":null})",
                             R"({"$anchor":"root"})", R"({"nullable":true})", R"({"allOf":[{"title":"T"},{}]})"}) {
        const auto alone = grammar(any);
        for (const char * value : {"1", "\"a\"", "null", "true", "[1, \"a\"]", "{\"b\": 1}"}) {
            CHECK(matches(alone, value));
        }
        CHECK(!matches(alone, "nope"));

        const std::string schema = any;
        const auto property = grammar(R"({"type":"object","properties":{"value":)" + schema + R"(},"required":["value"]})");
        CHECK(matches(property, R"({"value": 1})"));
        CHECK(matches(property, R"({"value": {"b": [null]}})"));
        CHECK(!matches(property, "{}"));

        const auto items = grammar(R"({"type":"array","maxItems":2,"items":)" + schema + "}");
        CHECK(matches(items, "[1, \"a\"]"));
        CHECK(!matches(items, "[1, 2, 3]"));

        const auto additional = grammar(R"({"type":"object","additionalProperties":)" + schema + "}");
        CHECK(matches(additional, R"({"a": 1, "b": "c"})"));

        const auto optional = grammar(R"({"anyOf":[)" + schema + R"(,{"type":"null"}]})");
        CHECK(matches(optional, "1"));
        CHECK(matches(optional, "null"));
    }

    CHECK(!matches(grammar(R"({"type":"object","title":"T"})"), "1"));
    CHECK(!matches(grammar(R"({"allOf":[{"title":"T"},{"properties":{"a":{"type":"integer"}}}]})"), "1"));
    // A constraint the converter cannot apply is an error, not any value.
    for (const char * unsupported : {"false", R"({"minimum":1})", R"({"title":"T","not":{"type":"null"}})",
                                     R"({"nullable":true,"minimum":1})"}) {
        CHECK_THROW(std::runtime_error, grammar(unsupported));
    }
}

TEST_CASE(OutputConstraintFixture, schema_grammar_rejects_unsupported_constraints) {
    const auto parse = [](const char * text) {
        return nlohmann::ordered_json::parse(text);
    };
    const auto expect_rejected = [&](const char * schema_text, const char * expected_substring) {
        bool threw = false;
        try {
            (void) json_schema_to_grammar(parse(schema_text));
        } catch (const std::runtime_error & e) {
            threw = true;
            CHECK(std::string(e.what()).find(expected_substring) != std::string::npos);
        }
        CHECK(threw);
    };

    // Exact repro cases from Issue #1371 (previously accepted 7, [1,1], {}, [2]).
    expect_rejected(R"({"type":"integer","multipleOf":5})", "multipleOf");
    expect_rejected(R"({"type":"array","items":{"type":"integer"},"uniqueItems":true})", "uniqueItems");
    expect_rejected(R"({"type":"object","minProperties":1})", "minProperties");
    expect_rejected(R"({"type":"array","items":{"type":"integer"},"contains":{"const":1}})", "contains");

    // Variants, invalid keyword values, nested schemas, and HTTP wrapper path.
    for (const char * text : {
             R"({"type":"integer","minimum":0,"multipleOf":5})",
             R"({"type":"number","multipleOf":0.25})",
             R"({"type":"integer","multipleOf":0})",
             R"({"type":"integer","multipleOf":-5})",
             R"({"type":"integer","multipleOf":"5"})",
             R"({"type":"integer","multipleOf":18446744073709551615})",
             R"({"type":"array","uniqueItems":true})",
             R"({"type":"array","minItems":1,"uniqueItems":true})",
             R"({"type":"array","prefixItems":[{"type":"integer"}],"items":{"type":"integer"},"uniqueItems":true})",
             R"({"type":"array","items":{"type":"integer"},"uniqueItems":"yes"})",
             R"({"type":"object","properties":{"a":{"type":"integer"}},"minProperties":1})",
             R"({"type":"object","additionalProperties":{"type":"string"},"minProperties":2})",
             R"({"type":"object","minProperties":-1})",
             R"({"type":"object","minProperties":1.5})",
             R"({"type":"object","minProperties":"1"})",
             R"({"type":"array","contains":true})",
             R"({"type":"array","items":[{"type":"integer"}],"contains":{"type":"integer"}})",
             R"({"type":["integer","null"],"multipleOf":5})",
             R"({"anyOf":[{"type":"array","items":{"type":"integer"},"uniqueItems":true},{"type":"null"}]})",
             R"({"type":"object","properties":{"items":{"type":"array","items":{"type":"integer"},"contains":{"const":1}}}})",
             R"({"$defs":{"Obj":{"type":"object"}},"$ref":"#/$defs/Obj","minProperties":1})",
             R"({"allOf":[{"properties":{"a":{"type":"integer"}},"minProperties":1},{"properties":{"b":{"type":"integer"}}}]})",
             R"({"allOf":[{"$ref":"#/$defs/A"},{"properties":{"b":{"type":"integer"}}}],"$defs":{"A":{"properties":{"a":{"type":"integer"}},"minProperties":1}}})",
             R"({"allOf":[{"$ref":"#/$defs/A","minProperties":1},{"properties":{"b":{"type":"integer"}}}],"$defs":{"A":{"properties":{"a":{"type":"integer"}}}}})",
             R"({"allOf":[{"$ref":"#/$defs/A","multipleOf":5},{"properties":{"b":{"type":"integer"}}}],"$defs":{"A":{"properties":{"a":{"type":"integer"}}}}})",
             R"({"allOf":[{"$ref":"#/$defs/A","uniqueItems":true},{"properties":{"b":{"type":"integer"}}}],"$defs":{"A":{"properties":{"a":{"type":"integer"}}}}})",
             R"({"allOf":[{"$ref":"#/$defs/A","contains":{"const":1}},{"properties":{"b":{"type":"integer"}}}],"$defs":{"A":{"properties":{"a":{"type":"integer"}}}}})",
         }) {
        CHECK_THROW(std::runtime_error, json_schema_to_grammar(parse(text)));
    }
    expect_rejected(R"({"type":"object","minProperties":1.0})", "Unsupported JSON schema keyword 'minProperties'");
    expect_rejected(R"({"type":"object","minProperties":-1.0})", "minProperties must be non-negative");
    expect_rejected(R"({"type":"object","minProperties":1.5})", "minProperties must be a non-negative integer");
    expect_rejected(R"({"type":"object","minProperties":null})", "minProperties must be a non-negative integer");
    expect_rejected(R"({"type":"object","minProperties":false})", "minProperties must be a non-negative integer");
    CHECK_THROW(std::runtime_error, json_schema_to_grammar(
        nlohmann::ordered_json{{"type", "object"}, {"minProperties", std::numeric_limits<double>::quiet_NaN()}}));
    CHECK_THROW(std::runtime_error, json_schema_to_grammar(
        nlohmann::ordered_json{{"type", "object"}, {"minProperties", std::numeric_limits<double>::infinity()}}));
    expect_rejected(
        R"({"allOf":[{"$ref":"#/$defs/A","minProperties":1},{"properties":{"b":{"type":"integer"}}}],"$defs":{"A":{"properties":{"a":{"type":"integer"}}}}})",
        "minProperties");
    // Normal allOf with $ref continues to work without regression.
    const auto allof_ref_ok = json_schema_to_grammar(parse(
        R"({"allOf":[{"$ref":"#/$defs/A"},{"properties":{"b":{"type":"integer"}}}],"$defs":{"A":{"properties":{"a":{"type":"integer"}}}}})"));
    CHECK(matches(allof_ref_ok, R"({"a":1,"b":2})"));
    CHECK_THROW(std::runtime_error, http_detail::output_constraint_grammar(
        parse(R"({"type":"array","items":{"type":"integer"},"uniqueItems":true})"), {}));

    // Multiple unsupported keywords on the same schema are all reported.
    try {
        (void) json_schema_to_grammar(parse(
            R"({"type":"array","items":{"type":"integer"},"uniqueItems":true,"contains":{"const":1}})"));
        CHECK(false);
    } catch (const std::runtime_error & e) {
        const std::string msg = e.what();
        CHECK(msg.find("uniqueItems") != std::string::npos);
        CHECK(msg.find("contains") != std::string::npos);
    }

    // Trivial no-ops remain accepted and keep matching as before.
    const auto non_unique = json_schema_to_grammar(parse(
        R"({"type":"array","items":{"type":"integer"},"uniqueItems":false})"));
    CHECK(matches(non_unique, "[1,1]"));
    CHECK(matches(non_unique, "[1,2]"));

    const auto zero_min_props = json_schema_to_grammar(parse(
        R"({"type":"object","minProperties":0})"));
    CHECK(matches(zero_min_props, "{}"));
    CHECK(matches(zero_min_props, R"({"a":1})"));

    const auto zero_min_props_typed = json_schema_to_grammar(parse(
        R"({"type":"object","properties":{"a":{"type":"integer"}},"minProperties":0})"));
    CHECK(matches(zero_min_props_typed, "{}"));
    CHECK(matches(zero_min_props_typed, R"({"a":1})"));

    const auto zero_float_min_props = json_schema_to_grammar(parse(
        R"({"type":"object","minProperties":0.0})"));
    CHECK(matches(zero_float_min_props, "{}"));
    CHECK(matches(zero_float_min_props, R"({"a":1})"));

    const auto neg_zero_float_min_props = json_schema_to_grammar(parse(
        R"({"type":"object","minProperties":-0.0})"));
    CHECK(matches(neg_zero_float_min_props, "{}"));
    CHECK(matches(neg_zero_float_min_props, R"({"a":1})"));

    // Property names matching those keywords are ordinary keys, not constraints.
    const auto keyword_prop_names = json_schema_to_grammar(parse(R"({
        "type": "object",
        "properties": {
            "multipleOf": {"type": "integer"},
            "uniqueItems": {"type": "boolean"},
            "minProperties": {"type": "integer"},
            "contains": {"type": "string"}
        },
        "required": ["multipleOf", "uniqueItems", "minProperties", "contains"],
        "additionalProperties": false
    })"));
    CHECK(matches(keyword_prop_names, R"({"multipleOf":5,"uniqueItems":true,"minProperties":1,"contains":"x"})"));
    CHECK(!matches(keyword_prop_names, R"({"multipleOf":5})"));
}

TEST_CASE(OutputConstraintFixture, sampler_redraws_a_rejected_token_from_the_allowed_ones) {
    auto constraint = schema_constraint();
    SamplerCfg cfg;
    cfg.constraint = constraint;
    CHECK(cfg.needs_logit_processing());
    std::mt19937_64 rng(1);
    const std::vector<int32_t> history;

    // Greedy: the model wants a code fence, the grammar wants an object.
    auto logits = prefer(FENCE);
    CHECK(sample_logits(logits.data(), N_TOK, cfg, history, rng) == OBJ_OPEN);

    // A token the grammar already allows is kept as drawn.
    logits = prefer(OBJ_OPEN);
    const int32_t first = sample_logits(logits.data(), N_TOK, cfg, history, rng);
    CHECK(first == OBJ_OPEN);
    constraint->accept(first);

    // Sampled at a temperature, the draw still lands on an allowed token.
    cfg.temp = 1.0f;
    for (int i = 0; i < 50; ++i) {
        logits = prefer(PROSE);
        const int32_t token = sample_logits(logits.data(), N_TOK, cfg, history, rng);
        CHECK(token == KEY_A || token == NEWLINE);
    }
}

TEST_CASE(OutputConstraintFixture, nul_byte_token_is_never_allowed) {
    // Text is read up to a NUL, so this token would match "nothing" and slip
    // into a string (seen live: "answer_cent\0s").
    auto constraint = schema_constraint();
    CHECK(!constraint->allows(NUL_BYTE));
    constraint->accept(OBJ_OPEN);
    constraint->accept(KEY_A);
    CHECK(!constraint->allows(NUL_BYTE));
    auto logits = prefer(NUL_BYTE);
    constraint->mask(logits.data(), N_TOK);
    CHECK(logits[NUL_BYTE] == -INFINITY);
}

TEST_CASE(OutputConstraintFixture, redraw_after_a_fence_writes_the_reply_not_a_tool_call) {
    // The model wants a code fence and would call a tool before opening the
    // object; the fence says it is writing the reply.
    auto constraint = schema_constraint({}, {"<tool_call>"});
    SamplerCfg cfg;
    cfg.constraint = constraint;
    std::mt19937_64 rng(1);
    auto logits = prefer(FENCE);
    logits[TOOL_CALL] = 9.0f;
    logits[OBJ_OPEN] = 8.0f;
    CHECK(sample_logits(logits.data(), N_TOK, cfg, {}, rng) == OBJ_OPEN);
    // A tool call the model draws itself is kept.
    logits = prefer(TOOL_CALL);
    CHECK(sample_logits(logits.data(), N_TOK, cfg, {}, rng) == TOOL_CALL);
}

TEST_CASE(OutputConstraintFixture, redraw_at_the_start_skips_blank_tokens) {
    // A newline would only postpone the choice; after it the model may well
    // drift into the tool call the fence said it did not want.
    auto constraint = schema_constraint({}, {"<tool_call>"});
    SamplerCfg cfg;
    cfg.constraint = constraint;
    std::mt19937_64 rng(1);
    auto logits = prefer(FENCE);
    logits[NEWLINE] = 9.0f;
    logits[OBJ_OPEN] = 8.0f;
    CHECK(sample_logits(logits.data(), N_TOK, cfg, {}, rng) == OBJ_OPEN);
    // Drawn by the model itself, a leading newline is kept.
    logits = prefer(NEWLINE);
    CHECK(sample_logits(logits.data(), N_TOK, cfg, {}, rng) == NEWLINE);
}

TEST_CASE(OutputConstraintFixture, forced_tool_call_redraws_onto_the_opener) {
    auto matcher = compile(http_detail::output_constraint_grammar(nullptr, {"<tool_call>"}));
    OutputConstraint::Options options;
    options.release_prefixes = {"<tool_call>"};
    options.calls_only = true;
    SamplerCfg cfg;
    cfg.constraint = std::make_shared<OutputConstraint>(toy_vocab(), std::move(matcher), options);
    std::mt19937_64 rng(1);
    auto logits = prefer(PROSE);
    CHECK(sample_logits(logits.data(), N_TOK, cfg, {}, rng) == TOOL_CALL);
}

TEST_CASE(OutputConstraintFixture, end_token_only_once_the_document_is_complete) {
    auto constraint = schema_constraint();
    for (int32_t token : {OBJ_OPEN, KEY_A, COLON, ONE}) {
        CHECK(!constraint->allows(END));
        CHECK(constraint->allows(token));
        constraint->accept(token);
    }
    CHECK(!constraint->allows(END));
    constraint->accept(OBJ_CLOSE);
    CHECK(constraint->complete());
    CHECK(constraint->allows(END));
    CHECK(!constraint->allows(OBJ_OPEN));

    auto logits = prefer(PROSE);
    CHECK(constraint->mask(logits.data(), N_TOK) >= 1);
    CHECK(logits[END] != -INFINITY);
    CHECK(logits[PROSE] == -INFINITY);
}

TEST_CASE(OutputConstraintFixture, tool_call_opener_releases_the_output) {
    auto constraint = schema_constraint({}, {"<tool_call>"});
    CHECK(constraint->allows(TOOL_CALL));
    CHECK(constraint->allows(OBJ_OPEN));
    CHECK(!constraint->allows(PROSE));
    constraint->accept(TOOL_CALL);
    CHECK(constraint->released());
    CHECK(!constraint->engaged());
    CHECK(constraint->allows(PROSE));  // the tool parser reads the call
}

TEST_CASE(OutputConstraintFixture, waits_for_the_end_of_thinking) {
    OutputConstraint::Options options;
    options.wait_for = "</think>";
    auto constraint = schema_constraint(options);
    CHECK(!constraint->engaged());
    CHECK(constraint->allows(PROSE));  // free while thinking
    constraint->accept(PROSE);
    CHECK(!constraint->engaged());
    constraint->accept(THINK_END);
    CHECK(constraint->engaged());
    constraint->accept(NEWLINE);       // leading whitespace is allowed
    CHECK(!constraint->allows(PROSE));
    CHECK(constraint->allows(OBJ_OPEN));
}

// With a </think> token, only the token ends the wait: the text spelled in
// ordinary pieces, as the codec shows it in a message, is still thinking.
TEST_CASE(OutputConstraintFixture, waits_for_the_end_of_thinking_token) {
    OutputConstraint::Options options;
    options.wait_for = "</think>";
    options.wait_for_token = THINK_END;
    auto constraint = schema_constraint(options);
    for (const Tok token : {CLOSE_LT, THINK_WORD, CLOSE_GT}) constraint->accept(token);
    CHECK(!constraint->engaged());
    CHECK(constraint->allows(PROSE));
    constraint->accept(THINK_END);
    CHECK(constraint->engaged());
    CHECK(!constraint->allows(PROSE));
}

TEST_CASE(OutputConstraintFixture, off_grammar_token_breaks_instead_of_dead_ending) {
    auto constraint = schema_constraint();
    constraint->accept(PROSE);  // injected past the sampler
    CHECK(constraint->broken());
    CHECK(constraint->allows(FENCE));
    constraint->reset();
    CHECK(constraint->engaged());
    CHECK(!constraint->allows(FENCE));
}

TEST_CASE(OutputConstraintFixture, request_output_format_reads_all_three_apis) {
    using http_detail::request_output_format;
    CHECK(request_output_format(R"({"messages":[]})").is_null());
    const auto chat = request_output_format(
        R"({"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object","properties":{"b":{},"a":{}}}}}})");
    CHECK(chat.value("type", "") == "json_schema");
    // Property order survives (nlohmann::json would sort a before b).
    const auto props = chat["json_schema"]["schema"]["properties"];
    CHECK(props.begin().key() == "b");
    CHECK(request_output_format(R"({"text":{"format":{"type":"json_object"}}})")
              .value("type", "") == "json_object");
    CHECK(request_output_format(R"({"output_format":{"type":"json_schema","schema":{}}})")
              .value("type", "") == "json_schema");
}

TEST_CASE(OutputConstraintFixture, output_format_schema_normalizes_formats) {
    using http_detail::output_format_schema;
    nlohmann::ordered_json schema;
    std::string error;
    CHECK(output_format_schema(nullptr, schema, error));
    CHECK(schema.is_null());
    CHECK(output_format_schema({{"type", "text"}}, schema, error));
    CHECK(schema.is_null());
    CHECK(output_format_schema({{"type", "json_object"}}, schema, error));
    CHECK(schema.value("type", "") == "object");
    CHECK(output_format_schema(nlohmann::ordered_json::parse(
        R"({"type":"json_schema","json_schema":{"schema":{"type":"array"}}})"), schema, error));
    CHECK(schema.value("type", "") == "array");
    CHECK(output_format_schema(nlohmann::ordered_json::parse(
        R"({"type":"json_schema","schema":{"type":"string"}})"), schema, error));
    CHECK(schema.value("type", "") == "string");
    CHECK(!output_format_schema({{"type", "xml"}}, schema, error));
    CHECK(!error.empty());
    // A non-string type is the client's mistake: an error, not an exception.
    error.clear();
    CHECK(!output_format_schema({{"type", 1}}, schema, error));
    CHECK(!error.empty());
    CHECK(!output_format_schema(nlohmann::ordered_json::parse(R"({"type":null})"), schema, error));
}

TEST_CASE(OutputConstraintFixture, tool_choice_requires_call_covers_each_api) {
    using http_detail::tool_choice_requires_call;
    CHECK(tool_choice_requires_call("required"));
    CHECK(!tool_choice_requires_call("auto"));
    CHECK(!tool_choice_requires_call(nullptr));
    CHECK(tool_choice_requires_call(json::parse(R"({"type":"function","function":{"name":"f"}})")));
    CHECK(tool_choice_requires_call(json::parse(R"({"type":"function","name":"f"})")));
    CHECK(tool_choice_requires_call(json::parse(R"({"type":"any"})")));
    CHECK(tool_choice_requires_call(json::parse(R"({"type":"tool","name":"f"})")));
    CHECK(!tool_choice_requires_call(json::parse(R"({"type":"auto"})")));
    CHECK(!tool_choice_requires_call(json::parse(R"({"type":1})")));
}

TEST_CASE(OutputConstraintFixture, forced_tool_call_grammar_admits_only_openers) {
    const json tools = json::parse(R"([{"type":"function","function":{"name":"get_weather"}}])");
    const auto openers = tool_call_openers(tools);
    CHECK(std::find(openers.begin(), openers.end(), "<tool_call>") != openers.end());
    CHECK(std::find(openers.begin(), openers.end(), "<get_weather>") != openers.end());
    const std::string grammar = http_detail::output_constraint_grammar(nullptr, openers);
    CHECK(matches(grammar, "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>"));
    CHECK(matches(grammar, "\n<｜DSML｜ calls>"));
    CHECK(!matches(grammar, "I will call the tool."));
}

TEST_CASE(OutputConstraintFixture, parse_grammar_from_body_top_level_and_extra_body) {
    std::string grammar;
    bool has_grammar = false;
    std::string error;

    // Absent or empty body
    CHECK(parse_grammar_from_body(json::object(), grammar, has_grammar, error));
    CHECK(!has_grammar);
    CHECK(grammar.empty());

    // Top-level grammar string
    CHECK(parse_grammar_from_body(json{{"grammar", "root ::= [0-9]+"}}, grammar, has_grammar, error));
    CHECK(has_grammar);
    CHECK(grammar == "root ::= [0-9]+");

    // Top-level empty grammar preserves presence
    CHECK(parse_grammar_from_body(json{{"grammar", ""}}, grammar, has_grammar, error));
    CHECK(has_grammar);
    CHECK(grammar.empty());

    // Top-level null grammar
    CHECK(parse_grammar_from_body(json{{"grammar", nullptr}}, grammar, has_grammar, error));
    CHECK(!has_grammar);
    CHECK(grammar.empty());

    // Top-level non-string grammar
    CHECK(!parse_grammar_from_body(json{{"grammar", 123}}, grammar, has_grammar, error));
    CHECK(error == "grammar must be a string");

    // extra_body grammar string
    CHECK(parse_grammar_from_body(json{{"extra_body", {{"grammar", "root ::= [a-z]+"}}}}, grammar, has_grammar, error));
    CHECK(has_grammar);
    CHECK(grammar == "root ::= [a-z]+");

    // extra_body null grammar falls back to top-level grammar
    CHECK(parse_grammar_from_body(
        json{{"grammar", "root ::= \"top\""}, {"extra_body", {{"grammar", nullptr}}}},
        grammar, has_grammar, error));
    CHECK(has_grammar);
    CHECK(grammar == "root ::= \"top\"");

    // extra_body null grammar leaves empty if top-level is absent
    CHECK(parse_grammar_from_body(json{{"extra_body", {{"grammar", nullptr}}}}, grammar, has_grammar, error));
    CHECK(!has_grammar);
    CHECK(grammar.empty());

    // extra_body takes precedence over top-level
    CHECK(parse_grammar_from_body(
        json{{"grammar", "root ::= \"top\""}, {"extra_body", {{"grammar", "root ::= \"extra\""}}}},
        grammar, has_grammar, error));
    CHECK(has_grammar);
    CHECK(grammar == "root ::= \"extra\"");

    // extra_body non-string grammar reports error
    CHECK(!parse_grammar_from_body(json{{"extra_body", {{"grammar", false}}}}, grammar, has_grammar, error));
    CHECK(error == "grammar must be a string");
}

TEST_CASE(OutputConstraintFixture, parse_session_id_from_body_extra_body_then_top_level) {
    CHECK(parse_session_id_from_body(json{{"session_id", "top"}}) == "top");
    CHECK(parse_session_id_from_body(json{{"extra_body", {{"session_id", "nested"}}}}) == "nested");
    CHECK(parse_session_id_from_body(
        json{{"session_id", "top"}, {"extra_body", {{"session_id", "nested"}}}}) == "nested");
    // A non-string id is ignored: extra_body falls through to the top level.
    CHECK(parse_session_id_from_body(
        json{{"session_id", "top"}, {"extra_body", {{"session_id", 42}}}}) == "top");
    CHECK(parse_session_id_from_body(json{{"session_id", nullptr}}).empty());
}

TEST_CASE(OutputConstraintFixture, parse_pflash_query_from_body_top_level_and_extra_body) {
    json top = {{"pflash_query", "Which function has the deliberate error?"}};
    CHECK(parse_pflash_query_from_body(top) == "Which function has the deliberate error?");
    json nested = {{"extra_body", {{"pflash_query", "What is the major tributary of the Rhine?"}}}};
    CHECK(parse_pflash_query_from_body(nested) == "What is the major tributary of the Rhine?");
    json absent = {{"messages", json::array()}};
    CHECK(parse_pflash_query_from_body(absent).empty());
    json wrong_type = {{"pflash_query", 7}};
    CHECK(parse_pflash_query_from_body(wrong_type).empty());
}

TEST_CASE(OutputConstraintFixture, output_format_schema_supports_grammar_type) {
    using http_detail::output_format_schema;
    nlohmann::ordered_json schema;
    std::string error;

    // Valid response_format type grammar
    CHECK(output_format_schema(nlohmann::ordered_json::parse(
        R"json({"type":"grammar","grammar":"root ::= [0-9]+"})json"), schema, error));
    CHECK(schema.is_null());

    // Reject combining type grammar with schema or json_schema
    error.clear();
    CHECK(!output_format_schema(nlohmann::ordered_json::parse(
        R"json({"type":"grammar","grammar":"root ::= [0-9]+","schema":{"type":"object"}})json") , schema, error));
    CHECK(error.find("cannot specify schema") != std::string::npos);

    error.clear();
    CHECK(!output_format_schema(nlohmann::ordered_json::parse(
        R"json({"type":"grammar","grammar":"root ::= [0-9]+","json_schema":{"type":"object"}})json") , schema, error));
    CHECK(error.find("cannot specify schema") != std::string::npos);

    // Missing grammar key in type grammar
    error.clear();
    CHECK(!output_format_schema(nlohmann::ordered_json::parse(R"({"type":"grammar"})"), schema, error));
    CHECK(error == "response_format grammar must be a string");

    // Non-string grammar key
    error.clear();
    CHECK(!output_format_schema(nlohmann::ordered_json::parse(R"({"type":"grammar","grammar":42})"), schema, error));
    CHECK(error == "response_format grammar must be a string");

    // Unknown type mentions grammar in error message
    error.clear();
    CHECK(!output_format_schema(nlohmann::ordered_json::parse(R"({"type":"unknown"})"), schema, error));
    CHECK(error.find("grammar") != std::string::npos);
}

TEST_CASE(OutputConstraintFixture, custom_grammar_constrains_tokens) {
    enum Tok : int32_t { YES, NO, MAYBE, END, N_TOK };
    std::vector<std::string> pieces(N_TOK);
    pieces[YES] = "yes";
    pieces[NO] = "no";
    pieces[MAYBE] = "maybe";
    pieces[END] = "<|im_end|>";

    std::string error;
    auto matcher = gbnf::Matcher::compile("root ::= \"yes\" | \"no\"", "root", error);
    CHECK(matcher != nullptr);

    OutputConstraint constraint(ConstraintVocab::build(pieces, {END}), std::move(matcher), {});
    CHECK(constraint.allows(YES));
    CHECK(constraint.allows(NO));
    CHECK(!constraint.allows(MAYBE));
    CHECK(!constraint.allows(END));

    constraint.accept(YES);
    CHECK(constraint.complete());
    CHECK(constraint.allows(END));
    CHECK(!constraint.allows(YES));
    CHECK(!constraint.allows(NO));
}

namespace {

// Minimal GGUF v3 fixture for testing production thinking-marker resolution with
// real Tokenizer control vs. ordinary BPE tokens.
struct ThinkingMarkerTokenizerFixture {
    Tokenizer tokenizer;
    std::filesystem::path path;

    ThinkingMarkerTokenizerFixture(const std::vector<std::string> & control_tokens,
                                   const std::vector<std::string> & normal_tokens) {
        std::vector<std::string> tokens;
        std::vector<uint32_t> types;
        const auto add = [&](const std::string & tok, uint32_t type) {
            if (std::find(tokens.begin(), tokens.end(), tok) == tokens.end()) {
                tokens.push_back(tok);
                types.push_back(type);
            }
        };
        add("<bos>", 3);
        add("<eos>", 3);
        for (const auto & tok : control_tokens) add(tok, 3);
        for (const auto & tok : normal_tokens) add(tok, 1);
        // Ensure printable ASCII single-byte tokens exist so encode() always succeeds.
        for (int ch = 32; ch < 127; ++ch) {
            add(std::string(1, static_cast<char>(ch)), 1);
        }

        std::vector<const char *> ptrs;
        ptrs.reserve(tokens.size());
        for (const auto & t : tokens) ptrs.push_back(t.c_str());

        gguf_context * g = gguf_init_empty();
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", ptrs.data(), (int32_t) ptrs.size());
        gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_UINT32,
                          types.data(), (int32_t) types.size());
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(g, "tokenizer.ggml.pre", "qwen35");
        gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 0);
        gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 1);

        static int serial = 0;
        path = std::filesystem::temp_directory_path() /
            ("luce_test_think_marker_" + std::to_string(++serial) + ".gguf");
        gguf_write_to_file(g, path.string().c_str(), /*only_meta=*/false);
        gguf_free(g);

        if (!tokenizer.load_from_gguf(path.string().c_str())) {
            throw std::runtime_error("failed to load tokenizer fixture: " + path.string());
        }
    }

    ~ThinkingMarkerTokenizerFixture() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    std::shared_ptr<const ConstraintVocab> constraint_vocab() const {
        std::vector<std::string> pieces((size_t) tokenizer.vocab_size());
        for (int32_t id = 0; id < tokenizer.vocab_size(); ++id) {
            pieces[(size_t) id] = tokenizer.token_text(id);
        }
        return ConstraintVocab::build(std::move(pieces), {tokenizer.eos_id()});
    }
};

}  // namespace

TEST_CASE(OutputConstraintFixture, configures_thinking_boundaries_through_production_path) {
    // 1. NemoChonk with [/THINK] as an added control token and reply budget disabled (0):
    //    think_marker_token_ids is still populated, think_close_token_ids stays empty,
    //    and OutputConstraint matches only the control token (ignoring ordinary text).
    {
        ThinkingMarkerTokenizerFixture fx({"[THINK]", "[/THINK]"}, {"[/", "THINK]", "Sure"});
        ServerConfig cfg;
        cfg.arch = "nemochonk";
        cfg.hard_limit_reply_budget = 0;
        http_detail::configure_thinking_markers(cfg, fx.tokenizer);

        const int32_t close_id = fx.tokenizer.token_to_id("[/THINK]");
        CHECK(close_id >= 0);
        CHECK(cfg.think_marker_token_ids == std::vector<int32_t>{close_id});
        CHECK(cfg.think_close_token_ids.empty());
        CHECK(http_detail::thinking_tags_are_tokens(cfg, fx.tokenizer, "nemochonk/1"));

        OutputConstraint::Options opts;
        http_detail::configure_thinking_wait(opts, cfg, fx.tokenizer, "nemochonk/1");
        CHECK(opts.wait_for == "[/THINK]");
        CHECK(opts.wait_for_token == close_id);
        CHECK(opts.wait_for_tokens == std::vector<int32_t>{close_id});

        OutputConstraint c(fx.constraint_vocab(),
            compile(json_schema_to_grammar(nlohmann::ordered_json::parse(kSchemaA))), opts);
        CHECK(!c.engaged());
        c.accept(fx.tokenizer.token_to_id("[/"));
        c.accept(fx.tokenizer.token_to_id("THINK]"));
        CHECK(!c.engaged());
        c.accept(close_id);
        CHECK(c.engaged());
    }

    // 2. NemoChonk tokenizer where "[/THINK]" is NOT an added/control token (only BPE pieces):
    //    must NOT promote ordinary BPE pieces to wait_for_tokens; retains text matching.
    {
        ThinkingMarkerTokenizerFixture fx({}, {"[/", "THINK]", "Sure"});
        ServerConfig cfg;
        cfg.arch = "nemochonk";
        cfg.hard_limit_reply_budget = 0;
        http_detail::configure_thinking_markers(cfg, fx.tokenizer);

        CHECK(!cfg.think_marker_token_ids.empty());
        CHECK(!http_detail::thinking_tags_are_tokens(cfg, fx.tokenizer, "nemochonk/1"));

        OutputConstraint::Options opts;
        http_detail::configure_thinking_wait(opts, cfg, fx.tokenizer, "nemochonk/1");
        CHECK(opts.wait_for == "[/THINK]");
        CHECK(opts.wait_for_token == -1);
        CHECK(opts.wait_for_tokens.empty());
    }

    // 3. Inkling2 (<|end_message|>) with hard_limit_reply_budget == 0.
    {
        ThinkingMarkerTokenizerFixture fx({"<|end_message|>"}, {"<|end_", "message|>", "Sure"});
        ServerConfig cfg;
        cfg.arch = "inkling2_loop";
        cfg.hard_limit_reply_budget = 0;
        http_detail::configure_thinking_markers(cfg, fx.tokenizer);

        const int32_t end_id = fx.tokenizer.token_to_id("<|end_message|>");
        CHECK(end_id >= 0);
        CHECK(cfg.think_marker_token_ids == std::vector<int32_t>{end_id});
        CHECK(cfg.think_close_token_ids.empty());
        CHECK(http_detail::thinking_tags_are_tokens(cfg, fx.tokenizer, "inkling2/1"));

        OutputConstraint::Options opts;
        http_detail::configure_thinking_wait(opts, cfg, fx.tokenizer, "inkling2/1");
        CHECK(opts.wait_for == "<|end_message|>");
        CHECK(opts.wait_for_token == end_id);
        CHECK(opts.wait_for_tokens == std::vector<int32_t>{end_id});

        OutputConstraint c(fx.constraint_vocab(),
            compile(json_schema_to_grammar(nlohmann::ordered_json::parse(kSchemaA))), opts);
        c.accept(fx.tokenizer.token_to_id("<|end_"));
        c.accept(fx.tokenizer.token_to_id("message|>"));
        CHECK(!c.engaged());
        c.accept(end_id);
        CHECK(c.engaged());
    }

    // 4. Gemma4 (<channel|>) with hard_limit_reply_budget == 0 and no chat codec.
    {
        ThinkingMarkerTokenizerFixture fx({"<channel|>"}, {"<channel", "|>", "Sure"});
        ServerConfig cfg;
        cfg.arch = "gemma4";
        cfg.hard_limit_reply_budget = 0;
        http_detail::configure_thinking_markers(cfg, fx.tokenizer);

        const int32_t ch_id = fx.tokenizer.token_to_id("<channel|>");
        CHECK(ch_id >= 0);
        CHECK(cfg.think_marker_token_ids == std::vector<int32_t>{ch_id});
        CHECK(cfg.think_close_token_ids.empty());
        CHECK(http_detail::thinking_tags_are_tokens(cfg, fx.tokenizer, ""));

        OutputConstraint::Options opts;
        http_detail::configure_thinking_wait(opts, cfg, fx.tokenizer, "");
        CHECK(opts.wait_for == "<channel|>");
        CHECK(opts.wait_for_token == ch_id);
        CHECK(opts.wait_for_tokens == std::vector<int32_t>{ch_id});

        OutputConstraint c(fx.constraint_vocab(),
            compile(json_schema_to_grammar(nlohmann::ordered_json::parse(kSchemaA))), opts);
        c.accept(fx.tokenizer.token_to_id("<channel"));
        c.accept(fx.tokenizer.token_to_id("|>"));
        CHECK(!c.engaged());
        c.accept(ch_id);
        CHECK(c.engaged());
    }

    // 5. Canonical reasoning architecture (</think>): works with budget=0 and keeps
    //    force-close independently controlled by hard_limit_reply_budget > 0.
    {
        ThinkingMarkerTokenizerFixture fx({"<think>", "</think>"}, {"</", "think>", "Sure"});
        ServerConfig cfg;
        cfg.arch = "qwen35";
        cfg.hard_limit_reply_budget = 0;
        http_detail::configure_thinking_markers(cfg, fx.tokenizer);

        const int32_t close_id = fx.tokenizer.token_to_id("</think>");
        CHECK(close_id >= 0);
        CHECK(cfg.think_marker_token_ids == std::vector<int32_t>{close_id});
        CHECK(cfg.think_close_token_ids.empty());

        OutputConstraint::Options opts;
        http_detail::configure_thinking_wait(opts, cfg, fx.tokenizer, "qwen35/1");
        CHECK(opts.wait_for == "</think>");
        CHECK(opts.wait_for_token == close_id);
        CHECK(opts.wait_for_tokens == std::vector<int32_t>{close_id});

        // Enabling hard_limit_reply_budget populates think_close_token_ids without
        // disturbing the resolved marker token IDs.
        cfg.hard_limit_reply_budget = 512;
        http_detail::configure_thinking_markers(cfg, fx.tokenizer);
        CHECK(cfg.think_marker_token_ids == std::vector<int32_t>{close_id});
        CHECK(cfg.think_close_token_ids == std::vector<int32_t>{close_id});
    }
}

TEST_CASE(OutputConstraintFixture, waits_for_architecture_thinking_token_not_literal_text) {
    enum ArchTok : int32_t {
        A_OBJ_OPEN, A_OBJ_CLOSE, A_KEY_A, A_COLON, A_ONE, A_PROSE,
        A_BRACKET_SLASH, A_THINK_WORD, A_NEMOCHONK_CLOSE, A_END, A_N_TOK,
    };
    std::vector<std::string> pieces(A_N_TOK);
    pieces[A_OBJ_OPEN] = "{";
    pieces[A_OBJ_CLOSE] = "}";
    pieces[A_KEY_A] = "\"a\"";
    pieces[A_COLON] = ":";
    pieces[A_ONE] = "1";
    pieces[A_PROSE] = "Sure";
    pieces[A_BRACKET_SLASH] = "[/";
    pieces[A_THINK_WORD] = "THINK]";
    pieces[A_NEMOCHONK_CLOSE] = "[/THINK]";
    pieces[A_END] = "</s>";
    auto vocab = ConstraintVocab::build(std::move(pieces), {A_END});

    // NemoChonk with natural marker resolved (even when hard_limit_reply_budget == 0
    // or default): wait_for="[/THINK]" and wait_for_tokens={A_NEMOCHONK_CLOSE}.
    OutputConstraint::Options options;
    options.wait_for = "[/THINK]";
    options.wait_for_token = A_NEMOCHONK_CLOSE;
    options.wait_for_tokens = {A_NEMOCHONK_CLOSE};
    OutputConstraint constraint(vocab, compile(json_schema_to_grammar(nlohmann::ordered_json::parse(kSchemaA))), options);

    CHECK(!constraint.engaged());
    CHECK(constraint.allows(A_PROSE));

    // Ordinary text pieces spelling "[/THINK]" must not engage the grammar.
    constraint.accept(A_PROSE);
    constraint.accept(A_BRACKET_SLASH);
    constraint.accept(A_THINK_WORD);
    CHECK(!constraint.engaged());
    CHECK(constraint.allows(A_PROSE));

    // The actual [/THINK] control token engages the JSON grammar.
    constraint.accept(A_NEMOCHONK_CLOSE);
    CHECK(constraint.engaged());
    CHECK(!constraint.allows(A_PROSE));
    CHECK(constraint.allows(A_OBJ_OPEN));

    // Gemma4 <channel|> control token vs. literal "<channel|>" text pieces.
    enum GemmaTok : int32_t {
        G_OBJ_OPEN, G_PROSE, G_CH_PREFIX, G_CH_SUFFIX, G_CH_CLOSE, G_END, G_N_TOK,
    };
    std::vector<std::string> g_pieces(G_N_TOK);
    g_pieces[G_OBJ_OPEN] = "{";
    g_pieces[G_PROSE] = "Sure";
    g_pieces[G_CH_PREFIX] = "<channel";
    g_pieces[G_CH_SUFFIX] = "|>";
    g_pieces[G_CH_CLOSE] = "<channel|>";
    g_pieces[G_END] = "<eos>";
    auto g_vocab = ConstraintVocab::build(std::move(g_pieces), {G_END});

    OutputConstraint::Options g_opts;
    g_opts.wait_for = "<channel|>";
    g_opts.wait_for_token = G_CH_CLOSE;
    g_opts.wait_for_tokens = {G_CH_CLOSE};
    OutputConstraint g_constraint(g_vocab, compile(json_schema_to_grammar(nlohmann::ordered_json::parse(kSchemaA))), g_opts);
    g_constraint.accept(G_CH_PREFIX);
    g_constraint.accept(G_CH_SUFFIX);
    CHECK(!g_constraint.engaged());
    CHECK(g_constraint.allows(G_PROSE));
    g_constraint.accept(G_CH_CLOSE);
    CHECK(g_constraint.engaged());
    CHECK(!g_constraint.allows(G_PROSE));
    CHECK(g_constraint.allows(G_OBJ_OPEN));
}

TEST_CASE(OutputConstraintFixture, waits_for_multi_token_thinking_sequence_with_overlap) {
    enum SeqTok : int32_t {
        S_OBJ_OPEN, S_OBJ_CLOSE, S_KEY_A, S_COLON, S_ONE, S_PROSE,
        S_TOK_A, S_TOK_B, S_TEXT_AB, S_END, S_N_TOK,
    };
    std::vector<std::string> pieces(S_N_TOK);
    pieces[S_OBJ_OPEN] = "{";
    pieces[S_OBJ_CLOSE] = "}";
    pieces[S_KEY_A] = "\"a\"";
    pieces[S_COLON] = ":";
    pieces[S_ONE] = "1";
    pieces[S_PROSE] = "Sure";
    pieces[S_TOK_A] = "<t1>";
    pieces[S_TOK_B] = "<t2>";
    pieces[S_TEXT_AB] = "<t1><t1><t2>";
    pieces[S_END] = "</s>";
    auto vocab = ConstraintVocab::build(std::move(pieces), {S_END});

    OutputConstraint::Options options;
    options.wait_for = "<t1><t1><t2>";
    options.wait_for_tokens = {S_TOK_A, S_TOK_A, S_TOK_B};
    OutputConstraint constraint(vocab, compile(json_schema_to_grammar(nlohmann::ordered_json::parse(kSchemaA))), options);

    // Ordinary text token with identical spelling must not engage.
    constraint.accept(S_TEXT_AB);
    CHECK(!constraint.engaged());

    // Overlapping prefix: <t1>, <t1>, <t1>, <t2> must match at the last three tokens.
    constraint.accept(S_TOK_A);
    constraint.accept(S_TOK_A);
    CHECK(!constraint.engaged());
    constraint.accept(S_TOK_A);
    CHECK(!constraint.engaged());
    constraint.accept(S_TOK_B);
    CHECK(constraint.engaged());
    CHECK(!constraint.allows(S_PROSE));
    CHECK(constraint.allows(S_OBJ_OPEN));
}

TEST_CASE(OutputConstraintFixture, multi_token_thinking_sequence_snapshot_and_reset) {
    enum SeqTok : int32_t {
        S_OBJ_OPEN, S_OBJ_CLOSE, S_KEY_A, S_COLON, S_ONE, S_PROSE,
        S_TOK_A, S_TOK_B, S_END, S_N_TOK,
    };
    std::vector<std::string> pieces(S_N_TOK);
    pieces[S_OBJ_OPEN] = "{";
    pieces[S_OBJ_CLOSE] = "}";
    pieces[S_KEY_A] = "\"a\"";
    pieces[S_COLON] = ":";
    pieces[S_ONE] = "1";
    pieces[S_PROSE] = "Sure";
    pieces[S_TOK_A] = "<t1>";
    pieces[S_TOK_B] = "<t2>";
    pieces[S_END] = "</s>";
    auto vocab = ConstraintVocab::build(std::move(pieces), {S_END});

    OutputConstraint::Options options;
    options.wait_for = "<t1><t1><t2>";
    options.wait_for_tokens = {S_TOK_A, S_TOK_A, S_TOK_B};
    OutputConstraint constraint(vocab, compile(json_schema_to_grammar(nlohmann::ordered_json::parse(kSchemaA))), options);

    // Feed first token of multi-token marker, then snapshot while token_match_len_ > 0.
    constraint.accept(S_TOK_A);
    CHECK(!constraint.engaged());
    auto snap = constraint.snapshot();
    CHECK(!snap->engaged());

    // Snapshot preserves partial match: second <t1> does not engage yet, <t2> engages.
    snap->accept(S_TOK_A);
    CHECK(!snap->engaged());
    snap->accept(S_TOK_B);
    CHECK(snap->engaged());
    CHECK(!snap->allows(S_PROSE));
    CHECK(snap->allows(S_OBJ_OPEN));

    // Original constraint remains independent and still waiting.
    CHECK(!constraint.engaged());
    CHECK(constraint.allows(S_PROSE));

    // Advance original to 2/3 matched, then reset() and verify old partial match is cleared.
    constraint.accept(S_TOK_A);
    CHECK(!constraint.engaged());
    constraint.reset();
    CHECK(!constraint.engaged());
    constraint.accept(S_TOK_B);
    CHECK(!constraint.engaged());  // Must not combine pre-reset <t1><t1> with post-reset <t2>.

    // A complete new marker after reset engages cleanly.
    constraint.accept(S_TOK_A);
    constraint.accept(S_TOK_A);
    CHECK(!constraint.engaged());
    constraint.accept(S_TOK_B);
    CHECK(constraint.engaged());
    CHECK(!constraint.allows(S_PROSE));
    CHECK(constraint.allows(S_OBJ_OPEN));
}

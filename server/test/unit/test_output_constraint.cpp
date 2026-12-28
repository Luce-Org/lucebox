// Structured output: GBNF matching, JSON schema grammars, the per-request
// constraint and the sampler that honours it. Pure logic: no model or GPU.
#include "CppUnitTestFramework.hpp"

#include "common/gbnf.h"
#include "common/output_constraint.h"
#include "common/sampler.h"
#include "server/http_server.h"
#include "server/json_schema_grammar.h"
#include "server/tool_parser.h"

#include <cmath>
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

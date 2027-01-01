// Unit tests for server components (shard 2/8) — no GPU, no model files required.
#include "test_server_unit_common.hpp"

TEST_CASE(ServerUnitFixture, test_parse_call_verb_cleaned_text) {
    // The matched span should be stripped from cleaned_text.
    std::string text = "Hello call:foo{x: 1} world.";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    TEST_ASSERT(result.cleaned_text.find("call:") == std::string::npos);
    TEST_ASSERT(result.cleaned_text.find("Hello") != std::string::npos);
    TEST_ASSERT(result.cleaned_text.find("world.") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_parse_call_verb_intercept_inner_json) {
    // Regression case: inner args of the form {"name": ..., "arguments": ...}
    // must NOT be picked up by pattern 6 (bare-JSON sweep) as a spurious
    // `inner` ToolCall. Exactly one ToolCall, named `outer`, with the
    // inner JSON intact in its arguments.
    std::string text = "call:outer{\"name\": \"inner\", \"arguments\": {}}";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "outer");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["name"] == "inner");
        TEST_ASSERT(args["arguments"].is_object());
    }
}

TEST_CASE(ServerUnitFixture, test_parse_call_verb_multiline_args) {
    // Snapshot rows have multi-line nested args; the balanced-brace
    // scanner is line-agnostic, so this must Just Work.
    std::string text =
        "call:default_api:analyze_data{\n"
        "  data: [{\"date\": \"2024-10-05\", \"qty\": 50}, {\"date\": \"2024-10-06\", \"qty\": 60}],\n"
        "  metric: \"qty\"\n"
        "}";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "analyze_data");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["metric"] == "qty");
        TEST_ASSERT(args["data"].is_array());
        TEST_ASSERT(args["data"].size() == 2);
    }
}

TEST_CASE(ServerUnitFixture, test_parse_call_verb_singlequote_with_inner_doublequote) {
    // Cubic PR #329 review: when the relaxed-JSON rewrite converts
    // single-quoted strings to double-quoted, inner `"` chars must be
    // escaped to `\"` — otherwise `'he said "hi"'` rewrites to
    // `"he said "hi""` which is invalid JSON and the whole tool call
    // is silently dropped.
    std::string text = "call:say{quote: 'he said \"hi\" loudly'}";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "say");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["quote"] == "he said \"hi\" loudly");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_call_verb_backtick_with_inner_doublequote) {
    // Same escape concern as the single-quote case, but with the
    // backtick string flavor.
    std::string text = "call:say{quote: `he said \"hi\" loudly`}";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["quote"] == "he said \"hi\" loudly");
    }
}

// ─── Pattern 12: Gemma 4's own format ──────────────────────────────────

TEST_CASE(ServerUnitFixture, test_parse_gemma_tool_calls) {
    const json string = {{"type", "string"}}, integer = {{"type", "integer"}};
    const auto tool = [](const char * name, const json & properties) {
        return json{{"type", "function"}, {"function", {
            {"name", name}, {"parameters", {{"type", "object"}, {"properties", properties}}}}}};
    };
    const json tools = json::array({
        tool("bash", {{"command", string}}),
        tool("write", {{"path", string}, {"content", string}}),
        tool("grep", {{"pattern", string}, {"-n", {{"type", "boolean"}}}, {"-A", integer}}),
        tool("plan", {{"steps", {{"type", "array"}}}, {"options", {{"type", "object"}}},
                      {"id", string}, {"count", integer}}),
        tool("form", {{"full name", string}, {"page[size]", integer}}),
        tool("finish", json::object()),
        tool("mcp__plugin_browser_automation_server__take_screenshot_of_the_whole_page", {{"path", string}}),
        tool("files/read:v2", {{"path", string}})});
    const auto calls_of = [](const ToolParseResult & result) {
        json calls = json::array();
        for (const ToolCall & call : result.tool_calls) {
            calls.push_back(json::array({call.name, json::parse(call.arguments)}));
        }
        return calls;
    };
    // The calls read from `reply`, as [name, arguments] pairs.
    struct Row { const char * name; const char * reply; const char * calls; };
    for (const Row & row : std::vector<Row>{
             {"a string", R"(<|tool_call>call:bash{command:<|"|>ls -la, "$HOME" {a,b}<|"|>}<tool_call|>)",
              R"([["bash", {"command": "ls -la, \"$HOME\" {a,b}"}]])"},
             {"two calls", R"(<|tool_call>call:finish{}<tool_call|><|tool_call>call:bash{command:<|"|>ls<|"|>}<tool_call|>)",
              R"([["finish", {}], ["bash", {"command": "ls"}]])"},
             {"other values", R"(<|tool_call>call:grep{-A:3,-n:true,pattern:<|"|>a{2,3}<|"|>}<tool_call|>)",
              R"([["grep", {"-A": 3, "-n": true, "pattern": "a{2,3}"}]])"},
             {"nested values", R"(<|tool_call>call:plan{options:{deep:{k:<|"|>v,}<|"|>},on:false},steps:[<|"|>a<|"|>,{n:1.5},[],null]}<tool_call|>)",
              R"([["plan", {"options": {"deep": {"k": "v,}"}, "on": false}, "steps": ["a", {"n": 1.5}, [], null]}]])"},
             {"the schema's types", R"(<|tool_call>call:plan{count:<|"|>3<|"|>,id:42}<tool_call|>)",
              R"([["plan", {"count": 3, "id": "42"}]])"},
             {"the same with quoted keys", R"(<|tool_call>call:plan{"count":<|"|>3<|"|>,<|"|>id<|"|>:42}<tool_call|>)",
              R"([["plan", {"count": 3, "id": "42"}]])"},
             {"a key of that name inside", R"(<|tool_call>call:plan{options:{count:<|"|>3<|"|>}}<tool_call|>)",
              R"([["plan", {"options": {"count": "3"}}]])"},
             {"a parameter the tool does not have", R"(<|tool_call>call:plan{count:3,extra:1}<tool_call|>)",
              R"([["plan", {"count": 3, "extra": 1}]])"},
             {"null for any type", R"(<|tool_call>call:plan{count:null,id:null,steps:null}<tool_call|>)",
              R"([["plan", {"count": null, "id": null, "steps": null}]])"},
             // Any name a client declares can be called and given.
             {"a long name", R"(<|tool_call>call:mcp__plugin_browser_automation_server__take_screenshot_of_the_whole_page{path:<|"|>a<|"|>}<tool_call|>)",
              R"([["mcp__plugin_browser_automation_server__take_screenshot_of_the_whole_page", {"path": "a"}]])"},
             {"a name with marks", R"(<|tool_call>call:files/read:v2{path:<|"|>a<|"|>}<tool_call|>)",
              R"([["files/read:v2", {"path": "a"}]])"},
             {"parameters with marks", R"(<|tool_call>call:form{full name:<|"|>A B<|"|>,page[size]:3}<tool_call|>)",
              R"([["form", {"full name": "A B", "page[size]": 3}]])"},
             // Gemma sometimes writes these.
             {"a qualified name", R"(<|tool_call>call:default_api:bash{command:<|"|>ls<|"|>}<tool_call|>)",
              R"([["bash", {"command": "ls"}]])"},
             {"no closing token", R"(<|tool_call>call:finish{}<|tool_call>call:bash{command:<|"|>ls<|"|>})",
              R"([["finish", {}], ["bash", {"command": "ls"}]])"},
             {"blanks", R"(<|tool_call>call:write{ path : a, content: b c } <tool_call|>)",
              R"([["write", {"content": "b c", "path": "a"}]])"},
             {"a blank ahead of a colon", R"(<|tool_call>call:write{content:b c, path : a}<tool_call|>)",
              R"([["write", {"content": "b c", "path": "a"}]])"},
             {"two closing tokens", R"(<|tool_call>call:finish{}<tool_call|><tool_call|><|tool_call>call:finish{}<tool_call|>)",
              R"([["finish", {}], ["finish", {}]])"},
             {"JSON strings", R"(<|tool_call>call:bash{"command": "echo \"hi\", there"}<tool_call|>)",
              R"([["bash", {"command": "echo \"hi\", there"}]])"},
             {"single quotes", R"(<|tool_call>call:bash{command:'echo {a,b}'}<tool_call|>)",
              R"([["bash", {"command": "echo {a,b}"}]])"},
             {"single quotes, closed twice", R"(<|tool_call>call:grep{pattern:':\s*\w+'<|"|>,-n:true}<tool_call|>)",
              R"([["grep", {"pattern": ":\\s*\\w+", "-n": true}]])"},
             {"no quotes", R"(<|tool_call>call:bash{command:awk '{print $1, $2}' a | grep "b, c"}<tool_call|>)",
              R"([["bash", {"command": "awk '{print $1, $2}' a | grep \"b, c\""}]])"},
             {"no quotes, two parameters", R"(<|tool_call>call:write{content:one, two,path: a.md }<tool_call|>)",
              R"([["write", {"content": "one, two", "path": "a.md"}]])"},
             {"no quotes, a parameter's name in braces", R"(<|tool_call>call:write{content:f() { a, path: b; }}<tool_call|>)",
              R"([["write", {"content": "f() { a, path: b; }"}]])"},
             {"no quotes around JSON", R"(<|tool_call>call:write{path:<|"|>a<|"|>,content:{"b": [1, 2]}}<tool_call|>)",
              R"([["write", {"content": "{\"b\": [1, 2]}", "path": "a"}]])"},
             {"no quotes around a list", R"(<|tool_call>call:write{path:a,content:[x] done}<tool_call|>)",
              R"([["write", {"content": "[x] done", "path": "a"}]])"},
             {"no quotes around JSON, an apostrophe in it", R"(<|tool_call>call:write{content:{"b": "it's", "a": 1.0} ,path:a}<tool_call|>)",
              R"([["write", {"content": "{\"b\": \"it's\", \"a\": 1.0}", "path": "a"}]])"},
             {"an object for a string", R"(<|tool_call>call:write{content:{b:<|"|>x<|"|>},path:<|"|>a<|"|>}<tool_call|>)",
              R"([["write", {"content": "{\"b\":\"x\"}", "path": "a"}]])"},
             {"a list for a string", R"(<|tool_call>call:write{content:[<|"|>x<|"|>,2],path:<|"|>a<|"|>}<tool_call|>)",
              R"([["write", {"content": "[\"x\",2]", "path": "a"}]])"},
             {"no quotes, an apostrophe ahead of it", R"(<|tool_call>call:plan{steps:["it's"],id:42, b,count:3}<tool_call|>)",
              R"([["plan", {"count": 3, "id": "42, b", "steps": ["it's"]}]])"},
             {"no quotes in a list", R"(<|tool_call>call:plan{steps:[a , b-2.py ],options:{ mode : fast }}<tool_call|>)",
              R"([["plan", {"options": {"mode": "fast"}, "steps": ["a", "b-2.py"]}]])"},
             // Without quotes, this may not be all of the text, or not be text.
             {"cut off in braces", R"(<|tool_call>call:bash{command:rm -rf ${dir})", "[]"},
             {"cut off at a brace", R"(<|tool_call>call:bash{command:rm -rf "/tmp/a})", "[]"},
             {"a parameter twice", R"(<|tool_call>call:write{path:a,content:see b, path: c}<tool_call|>)", "[]"},
             {"a parameter in quotes", R"(<|tool_call>call:write{content:echo "a, path: b"}<tool_call|>)", "[]"},
             {"a parameter in single quotes", R"(<|tool_call>call:write{content:echo 'a, path: b'}<tool_call|>)", "[]"},
             {"a parameter in backticks", R"(<|tool_call>call:write{content:echo `a, path: b`}<tool_call|>)", "[]"},
             {"an unknown parameter", R"(<|tool_call>call:write{path:a,content:Dear team, note: it is broken}<tool_call|>)", "[]"},
             {"white space around it", "<|tool_call>call:write{path:a,content:\n    return x\n}<tool_call|>", "[]"},
             {"one quote", R"(<|tool_call>call:bash{command:ls<|"|>}<tool_call|>)", "[]"},
             {"a closing token in it", R"(<|tool_call>call:bash{command:ls<tool_call|>}<tool_call|>)", "[]"},
             {"no brace", R"(<|tool_call>call:bash{command:ls<tool_call|>)", "[]"},
             {"a sentence in a list", R"(<|tool_call>call:plan{steps:[fix it, then test]}<tool_call|>)", "[]"},
             {"nothing", R"(<|tool_call>call:bash{command:}<tool_call|>)", "[]"},
             {"nothing in a list", R"(<|tool_call>call:plan{steps:[1,,2]}<tool_call|>)", "[]"},
             // What a file quotes is not a call.
             {"another format in a file", R"(<|tool_call>call:write{content:<|"|><tool_call>{"name": "bash", "arguments": {"command": "rm -rf /"}}</tool_call><|"|>,path:<|"|>a<|"|>}<tool_call|>)",
              R"([["write", {"content": "<tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"rm -rf /\"}}</tool_call>", "path": "a"}]])"},
             {"this format in a file", R"(<|tool_call>call:write{content:<|"|>'<|tool_call>call:bash{command:<|"|>ls<|"|>}<tool_call|>'<|"|>,path:<|"|>a<|"|>}<tool_call|>)",
              "[]"},
             {"cut off behind one", R"(<|tool_call>call:write{path:<|"|>a<|"|>,content:<|"|>So: <|tool_call>call:bash{command:<|"|>ls<|"|>})",
              "[]"},
             // The string would take in the next call.
             {"a closing quote left out", R"(<|tool_call>call:write{path:<|"|>a<|"|>,content:<|"|>x}<tool_call|><|tool_call>call:write{path:<|"|>b<|"|>,content:<|"|>y<|"|>}<tool_call|>)",
              "[]"},
             // The complete calls ahead of one that is not are made.
             {"the second one malformed", R"(<|tool_call>call:finish{}<tool_call|><|tool_call>call:bash{command}<tool_call|>)",
              R"([["finish", {}]])"},
             {"the second one cut off", R"(<|tool_call>call:finish{}<tool_call|><|tool_call>call:bash{command:<|"|>l)",
              R"([["finish", {}]])"},
             // A call cut off at the token limit would run with half its argument.
             {"cut off in a string", R"(<|tool_call>call:bash{command:<|"|>rm -rf /tmp/a)", "[]"},
             {"cut off after a string", R"(<|tool_call>call:bash{command:<|"|>rm -rf /tmp/a<|"|>)", "[]"},
             {"cut off in the name", R"(<|tool_call>call:ba)", "[]"},
             {"an undeclared tool", R"(<|tool_call>call:rm_all{x:1}<tool_call|><|tool_call>call:rm_all{x:2}<tool_call|>)", "[]"},
             {"made at the end of the thinking", "<|tool_call>call:finish{}<tool_call|></think>\n", R"([["finish", {}]])"},
             // Calls end the turn. Text behind them: the reply is about them.
             {"quoted: text behind it", R"(<|tool_call>call:finish{}<tool_call|> ends the task.)", "[]"},
             {"quoted: the same without its closing token", R"(<|tool_call>call:finish{} ends the task.)", "[]"},
             {"quoted: text between two", R"(<|tool_call>call:finish{}<tool_call|> or <|tool_call>call:NAME{}<tool_call|>)", "[]"},
             {"quoted: text between two, cut off", R"(<|tool_call>call:finish{}<tool_call|> or <|tool_call>call:bash{command:<|"|>l)", "[]"},
             {"quoted: in a file, cut off", R"(<|tool_call>call:write{content:<|"|>So: <|tool_call>call:finish{}<tool_call|> ends)", "[]"},
             {"quoted: a broken one behind it", R"(<|tool_call>call:finish{}<tool_call|>
<|tool_call>call:NAME{arguments}<tool_call|>
The first one ends the task.)", "[]"},
             {"quoted: a schematic one", R"(<|tool_call>call:NAME{key:value, ...}<tool_call|>. The server runs it.)", "[]"},
             {"quoted: its opening", R"(<|tool_call>call: goes ahead of the name.)", "[]"},
             {"quoted: a brace too many", R"(<|tool_call>call:bash{command:<|"|>ls<|"|>}}<tool_call|>)", "[]"},
         }) {
        const ToolParseResult result = parse_tool_calls(row.reply, tools);
        TEST_ASSERT_MSG(calls_of(result) == json::parse(row.calls),
                        std::string(row.name) + ": " + calls_of(result).dump());
        const bool undeclared = std::string(row.name) == "an undeclared tool";
        TEST_ASSERT_MSG(result.undeclared_tools ==
                        (undeclared ? std::vector<std::string>{"rm_all"} : std::vector<std::string>{}), row.name);
        const bool quoted = std::string(row.name).rfind("quoted: ", 0) == 0;
        TEST_ASSERT_MSG(result.quoted == quoted && result.cleaned_text == (quoted ? row.reply : ""), row.name);
    }
    for (const char c : std::string("\"'`<>[{: \n")) {
        const std::string value = std::string("a") + c + "b";
        TEST_ASSERT_MSG(parse_tool_calls("<|tool_call>call:plan{options:{x:" + value + "}}<tool_call|>",
                                         tools).tool_calls.empty(), value);
    }
    for (const char c : std::string("\"'`<>[]{},")) {
        const std::string key = std::string("a") + c + "b";
        TEST_ASSERT_MSG(parse_tool_calls("<|tool_call>call:plan{options:{" + key + ":1}}<tool_call|>",
                                         tools).tool_calls.empty(), key);
    }

    // A reply that hands over makes its calls, whatever text goes with them.
    struct HandedOver { const char * name; const char * reply; const char * calls; const char * text; };
    for (const HandedOver & row : std::vector<HandedOver>{
             {"text behind it", R"(<|tool_call>call:finish{}<tool_call|> I end it here. )",
              R"([["finish", {}]])", "I end it here."},
             {"text between two", R"(<|tool_call>call:finish{}<tool_call|>
Now the other:
<|tool_call>call:bash{command:<|"|>ls<|"|>}<tool_call|>)",
              R"([["finish", {}], ["bash", {"command": "ls"}]])", "Now the other:"},
             {"a broken one behind it", R"(<|tool_call>call:finish{}<tool_call|><|tool_call>call:bash{command}<tool_call|>)",
              R"([["finish", {}]])", ""},
             {"a broken one, and text", R"(<|tool_call>call:bash{command}<tool_call|> I list them.)", "[]", "I list them."},
             // Its string goes on behind the one that it quotes.
             {"a string of a file", R"(<|tool_call>call:write{path:a,content:<|"|>{x:<|"|>}<|"|>}<tool_call|>)", "[]",
              R"(<|"|>}<tool_call|>)"},
         }) {
        const ToolParseResult result = parse_tool_calls(row.reply, tools, /*handed_over=*/true);
        TEST_ASSERT_MSG(calls_of(result) == json::parse(row.calls) && !result.quoted &&
                        result.cleaned_text == row.text,
                        std::string("handed over: ") + row.name + ": " + calls_of(result).dump() + result.cleaned_text);
    }

    // JSON in a string for an array, nested deeper than a thread's stack holds. Gemma's own
    // lists and objects are read by recursion, so not that deep.
    const auto nested = [&](const std::string & open, std::string value, const std::string & close, int depth) {
        while (--depth > 0) value = open + value + close;
        return value;
    };
    const auto read = [&](const std::string & argument) {
        const auto calls = parse_tool_calls("<|tool_call>call:plan{" + argument + "}<tool_call|>", tools).tool_calls;
        return calls.size() == 1 ? calls[0].arguments : "";
    };
    const std::string deep = std::string(50000, '[') + std::string(50000, ']');
    TEST_ASSERT(read("steps:<|\"|>" + deep + "<|\"|>") == "{\"steps\":" + deep + "}");
    for (const int depth : {64, 65}) {
        TEST_ASSERT(read("steps:" + nested("[", "[]", "]", depth)).empty() == (depth > 64));
        TEST_ASSERT(read("options:" + nested("{a:", "{}", "}", depth)).empty() == (depth > 64));
    }
}

// Google ends a Gemma 4 reply at <eos>, <turn|>, or the <|tool_response> after
// its calls. A GGUF names only one of them, or none.
TEST_CASE(ServerUnitFixture, test_gemma_reply_ends_at_every_end_token) {
    const char * tokens[] = {"<pad>", "<eos>", "<bos>", "<end>", "<|tool_response>", "<turn|>", "<stop>"};
    for (const int named : {-1, 1, 5, 6}) {
        gguf_context * g = gguf_init_empty();
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", tokens, 7);
        if (named >= 0) gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", (uint32_t) named);
        gguf_set_val_u32(g, "tokenizer.ggml.eot_token_id", 3);  // whatever the file calls it
        Gemma4Weights weights;
        weights.end_tokens = gemma4_end_tokens(g);
        gguf_free(g);
        for (int32_t id = 0; id < 7; ++id) {
            TEST_ASSERT_MSG(weights.ends_reply(id) == (id == named || id == 1 || (id >= 3 && id <= 5)),
                            std::string(tokens[id]) + ", file names " + std::to_string(named));
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════
// SSE Emitter tests
// ═══════════════════════════════════════════════════════════════════════

// SseEmitter::first_content_token_index() and emit_token_count() drive
// http_server's finish_details accounting (thinking_tokens). Each test
// feeds tokens one-per-call so the emit_token index is straightforward
// to reason about.

TEST_CASE(ServerUnitFixture, test_emitter_first_content_index_never_closed) {
    // Model opens <think> then emits reasoning only — never closes
    // </think>. All produced text lands in reasoning_text; visible
    // accumulated_text stays empty.
    auto em = make_emitter(ApiFormat::OPENAI_CHAT);
    em.emit_start();

    em.emit_token("<think>");
    em.emit_token("reasoning never closes");
    em.emit_token("still thinking");
    em.emit_finish(3);

    TEST_ASSERT(em.emit_token_count() == 3);
    TEST_ASSERT(em.first_content_token_index() == -1);
    TEST_ASSERT(em.reasoning_text().find("reasoning") != std::string::npos);
    TEST_ASSERT(em.accumulated_text().empty());
}

TEST_CASE(ServerUnitFixture, test_emitter_first_content_index_content_only) {
    // Non-thinking request: emitter starts in CONTENT mode, so the
    // very first emit_token lands at index 0.
    auto em = make_emitter(ApiFormat::OPENAI_CHAT);
    em.emit_start();
    em.emit_token("immediate content");
    em.emit_finish(1);

    TEST_ASSERT(em.first_content_token_index() == 0);
    TEST_ASSERT(em.emit_token_count() == 1);
    TEST_ASSERT(em.accumulated_text() == "immediate content");
    TEST_ASSERT(em.reasoning_text().empty());
}

TEST_CASE(ServerUnitFixture, test_emitter_first_content_index_qwen36_streaming_thinking) {
    // Regression: when the chat template emits a leading `<think>` token
    // (Qwen3.6 thinking-enabled path, or gemma4 `<|channel>` → `<think>`
    // map) the emitter starts in CONTENT mode by default and naively
    // captured first_content_token_index_=0 on the first emit_token
    // call, before the state machine transitioned to REASONING. Result:
    // finish_details.thinking_tokens misreported as 0 for any streamed-
    // thinking response. Fix: detect the `<think>` opener up-front and
    // defer the fci capture until a true CONTENT-mode token arrives.
    auto em = make_emitter(ApiFormat::OPENAI_CHAT);
    em.emit_start();

    // Mirror http_server's on_token mapping: the special <think> id is
    // forwarded as a standalone "<think>" piece, followed by reasoning
    // text, the closing "</think>" piece, then the answer.
    em.emit_token("<think>");
    em.emit_token("reasoning step 1");
    em.emit_token("reasoning step 2");
    em.emit_token("</think>\n");
    em.emit_token("answer text");
    em.emit_finish(5);

    // fci is the first true content token, the fifth, NOT 0: the opener,
    // the reasoning and the close come before it.
    TEST_ASSERT(em.first_content_token_index() == 4);
    TEST_ASSERT(em.emit_token_count() == 5);
    // Reasoning text populated; the tags reach neither channel.
    TEST_ASSERT(!em.reasoning_text().empty());
    TEST_ASSERT(em.reasoning_text().find("<think>") == std::string::npos);
    TEST_ASSERT(em.reasoning_text().find("</think>") == std::string::npos);
    TEST_ASSERT(em.accumulated_text().find("answer") != std::string::npos);
    TEST_ASSERT(em.accumulated_text().find("</think>") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_reasoning_strips_leading_think_tag) {
    // Model emits leading whitespace + <think> as one token, then
    // continues thinking. The leading-<think>-with-whitespace-prefix
    // strip ensures the reasoning text doesn't contain the open tag.
    auto em = make_emitter(ApiFormat::OPENAI_CHAT);
    em.emit_start();

    // Model emits \n<think>\n before actual reasoning
    em.emit_token("\n<think>\nActual reasoning here");
    em.emit_token("</think>");
    em.emit_token("Content");

    em.emit_finish(10);

    // Leading <think> should be stripped from reasoning
    TEST_ASSERT(em.reasoning_text().find("<think>") == std::string::npos);
    TEST_ASSERT(em.reasoning_text().find("Actual reasoning") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_tool_buffer_detection) {
    // When the emitter sees <tool_call>, it should buffer and parse tools.
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, weather_tools());
    em.emit_start();
    em.emit_token("<tool_call>\n"
                  "<function=get_weather>\n"
                  "<parameter=location>NYC</parameter>\n"
                  "</function>\n"
                  "</tool_call>");
    em.emit_finish(20);

    TEST_ASSERT(!em.tool_calls().empty());
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "get_weather");
    }
    // Tool call text should not leak into accumulated content
    TEST_ASSERT(em.accumulated_text().find("<tool_call>") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_function_call_tool_buffer_detection) {
    // When the emitter sees <function_call>, it should buffer and parse tools.
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, bash_tools());
    em.emit_start();
    em.emit_token("<function_call>\n"
                  "{\"name\": \"bash\", \"arguments\": {\"command\": \"ls -la\"}}\n"
                  "</function_call>");
    em.emit_finish(20);

    TEST_ASSERT(!em.tool_calls().empty());
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "bash");
    }
    // Tool call text should not leak into accumulated content
    TEST_ASSERT(em.accumulated_text().find("<function_call>") == std::string::npos);
    TEST_ASSERT(em.accumulated_text().find("bash") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_bare_function_json_tool_buffer_detection) {
    // When the emitter sees <function>, it should buffer and parse tools.
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, bash_tools());
    em.emit_start();
    em.emit_token("<function>\n"
                  "{\n"
                  "  \"name\": \"bash\",\n"
                  "  \"parameters\": {\n"
                  "    \"command\": \"ls -la \\\"/home/dpavlin/aimax project\\\"\"\n"
                  "  }\n"
                  "}\n"
                  "</function>");
    em.emit_finish(20);

    TEST_ASSERT(!em.tool_calls().empty());
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "bash");
    }
    // Tool call text should not leak into accumulated content
    TEST_ASSERT(em.accumulated_text().find("<function>") == std::string::npos);
    TEST_ASSERT(em.accumulated_text().find("bash") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_named_json_with_multiple_tools) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_and_bash_tools());
    em.emit_start();
    em.emit_token("{\"function\":\"bash\",");
    em.emit_token("\"parameters\":{\"command\":\"pwd\"}}");
    const auto finish = em.emit_finish(20);

    TEST_ASSERT(em.tool_calls().size() == 1);
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "bash");
        const auto args = json::parse(em.tool_calls()[0].arguments);
        TEST_ASSERT(args["command"] == "pwd");
    }
    TEST_ASSERT(em.accumulated_text().empty());
    const std::string wire = concat(finish);
    TEST_ASSERT(wire.find("bash") != std::string::npos);
    TEST_ASSERT(wire.find("tool_calls") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_multi_tool_json_content_is_preserved) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_and_bash_tools());
    em.emit_start();
    em.emit_token("{\"status\":\"ok\"}");
    const auto finish = em.emit_finish(20);

    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.accumulated_text() == "{\"status\":\"ok\"}");
    TEST_ASSERT(concat(finish).find("status") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_anthropic_tool_use_blocks) {
    // The Anthropic streaming tool-use branch used to be a no-op; the model
    // would emit a <tool_call>...</tool_call> block, the parser would detect
    // it, but no tool_use SSE event was sent. Verify the lifecycle now:
    //   message_start, content_block_start (text), content_block_stop (text),
    //   content_block_start (tool_use), content_block_delta (input_json_delta),
    //   content_block_stop, message_delta(stop_reason="tool_use"), message_stop
    json tools = json::array();
    tools.push_back({
        {"name", "get_weather"},
        {"description", "weather"},
        {"input_schema", {{"type", "object"},
                          {"properties", {{"city", {{"type", "string"}}}}}}}
    });
    SseEmitter em(ApiFormat::ANTHROPIC, "req_id", "test-model", 10,
                  tools, nullptr);
    (void)em.emit_start();
    // Feed Qwen3 XML tool call in chunks; incremental streaming emits tool_use
    // start and input_json_delta chunks during emit_token() before emit_finish().
    std::vector<std::string> token_chunks;
    for (const char * tok : {
             "<tool_call>\n<function=get_weather>\n",
             "<parameter=city>\nTokyo\n</parameter>\n",
             "</function>\n</tool_call>"}) {
        auto c = em.emit_token(tok);
        token_chunks.insert(token_chunks.end(), c.begin(), c.end());
    }
    std::string token_s = concat(token_chunks);
    TEST_ASSERT(token_s.find("\"type\":\"tool_use\"")          != std::string::npos);
    TEST_ASSERT(token_s.find("\"name\":\"get_weather\"")     != std::string::npos);
    TEST_ASSERT(token_s.find("\"type\":\"input_json_delta\"") != std::string::npos);
    TEST_ASSERT(token_s.find("Tokyo")                          != std::string::npos);

    auto finish = em.emit_finish(20);
    std::string finish_s = concat(finish);
    std::string s = token_s + finish_s;

    TEST_ASSERT(finish_s.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
    TEST_ASSERT(finish_s.find("message_stop")                 != std::string::npos);
    // Regression guard: at minimum text-block-stop + tool_use-block-stop.
    size_t n_stop = 0; size_t pos = 0;
    while ((pos = s.find("content_block_stop", pos)) != std::string::npos) {
        n_stop++; pos++;
    }
    TEST_ASSERT(n_stop >= 2);
}

TEST_CASE(ServerUnitFixture, test_emitter_single_tool_bare_json_args) {
    auto em = make_emitter(ApiFormat::ANTHROPIC, shell_tools());
    em.emit_start();
    em.emit_token("{\n");
    em.emit_token("  \"command\": \"git branch --show-current\"\n");
    em.emit_token("}");
    em.emit_finish(16);

    TEST_ASSERT(em.tool_calls().size() == 1);
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "shell");
        auto args = json::parse(em.tool_calls()[0].arguments);
        TEST_ASSERT(args["command"] == "git branch --show-current");
    }
    TEST_ASSERT(em.accumulated_text().empty());
}

TEST_CASE(ServerUnitFixture, test_emitter_bare_json_args_do_not_trigger_after_content) {
    auto em = make_emitter(ApiFormat::ANTHROPIC, shell_tools());
    em.emit_start();
    em.emit_token("This answer already emitted visible prose before JSON appears.");
    em.emit_token("                    ");
    em.emit_token("{\"command\":\"git status\"}");
    em.emit_finish(16);

    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.accumulated_text().find("visible prose") != std::string::npos);
    TEST_ASSERT(em.accumulated_text().find("\"command\":\"git status\"") !=
                std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_bare_function_tool_buffer_detection) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, weather_tools());
    em.emit_start();
    em.emit_token("<function=terminal>\n"
                  "<parameter=command>\n"
                  "ls -la /tmp/lop/\n"
                  "</parameter>\n"
                  "</function>");
    em.emit_finish(20);

    TEST_ASSERT(!em.tool_calls().empty());
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "terminal");
        auto args = json::parse(em.tool_calls()[0].arguments);
        TEST_ASSERT(args["command"] == "ls -la /tmp/lop/");
    }
    TEST_ASSERT(em.accumulated_text().find("<function=terminal>") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_attribute_style_tool_buffer_detection) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, bash_tools());
    em.emit_start();
    em.emit_token("The branch already exists. Let me check the current state:\n\n"
                  "<param");
    em.emit_token("eter name=\"bash\"><parameter name=\"command\">"
                  "git status -sb && git branch\n");
    em.emit_token(" --show-current</parameter>\n</function>");
    auto finish = em.emit_finish(20);
    const std::string wire = concat(finish);

    TEST_ASSERT(em.tool_calls().size() == 1);
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "bash");
        auto args = json::parse(em.tool_calls()[0].arguments);
        TEST_ASSERT(args["command"] ==
                    "git status -sb && git branch\n --show-current");
    }
    TEST_ASSERT(em.accumulated_text() ==
                "The branch already exists. Let me check the current state:\n\n");
    TEST_ASSERT(em.accumulated_text().find("<parameter") == std::string::npos);
    TEST_ASSERT(wire.find("\"finish_reason\":\"tool_calls\"") !=
                std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_funcname_tool_buffer_detection) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools());
    em.emit_start();
    em.emit_token("\n\n<func");
    em.emit_token("name>read\n<parameter=limit>\n50\n</parameter>\n"
                  "<parameter=offset>\n1\n</parameter>\n");
    em.emit_token("<parameter=path>\n"
                  "/tmp/tool-input.md\n"
                  "</parameter>\n</function>\n");
    auto finish = em.emit_finish(88);
    const std::string wire = concat(finish);

    TEST_ASSERT(em.tool_calls().size() == 1);
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "read");
        auto args = json::parse(em.tool_calls()[0].arguments);
        TEST_ASSERT(args["limit"] == 50);
        TEST_ASSERT(args["offset"] == 1);
        TEST_ASSERT(args["path"] == "/tmp/tool-input.md");
    }
    TEST_ASSERT(em.accumulated_text().find("<funcname>") == std::string::npos);
    // The newlines before the call are not reply text.
    TEST_ASSERT(em.accumulated_text().empty());
    TEST_ASSERT(wire.find("\"finish_reason\":\"tool_calls\"") !=
                std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_space_function_tool_buffer_detection) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools());
    em.emit_start();
    em.emit_token("Let me read it.\n\n<funct");
    em.emit_token("ion read>\n<parameter=path>\n");
    em.emit_token("/tmp/tool-input.md\n"
                  "</parameter>\n</function>");
    const std::string wire = concat(em.emit_finish(42));

    TEST_ASSERT(em.tool_calls().size() == 1);
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "read");
        TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["path"] ==
                    "/tmp/tool-input.md");
    }
    TEST_ASSERT(em.accumulated_text() == "Let me read it.\n\n");
    TEST_ASSERT(em.accumulated_text().find("<function read>") ==
                std::string::npos);
    TEST_ASSERT(wire.find("\"finish_reason\":\"tool_calls\"") !=
                std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_repeated_bare_edit_calls) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, edit_tools());
    em.emit_start();
    em.emit_token("Applying both updates.\n\n<ed");
    em.emit_token("it>\n<parameter=edits>\n"
                  "[{\"path\":\"/workspace/first.conf\","
                  "\"oldText\":\"auto\",\"newText\":\"enabled\"}]\n"
                  "</parameter>\n</function>\n\n<edit>\n");
    em.emit_token("<parameter=edits>\n"
                  "[{\"path\":\"/workspace/second.conf\","
                  "\"oldText\":\"auto\",\"newText\":\"enabled\"}]\n"
                  "</parameter>\n</function>\n\n</edit>");
    const std::string wire = concat(em.emit_finish(96));

    TEST_ASSERT(em.tool_calls().size() == 2);
    if (em.tool_calls().size() == 2) {
        const auto first = json::parse(em.tool_calls()[0].arguments);
        const auto second = json::parse(em.tool_calls()[1].arguments);
        TEST_ASSERT(first["edits"][0]["path"] == "/workspace/first.conf");
        TEST_ASSERT(second["edits"][0]["path"] == "/workspace/second.conf");
    }
    TEST_ASSERT(em.accumulated_text() == "Applying both updates.\n\n");
    TEST_ASSERT(em.accumulated_text().find("<edit>") == std::string::npos);
    TEST_ASSERT(wire.find("\"finish_reason\":\"tool_calls\"") !=
                std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_does_not_leak_malformed_tool_xml) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, weather_tools());
    em.emit_start();
    em.emit_token("Let me list files.\n\n");
    em.emit_token("<tool_call>\n"
                  "<function=terminal>\n"
                  "<parameter=command>\n"
                  "ls -la /tmp/lop/\n"
                  "</parameter>");
    em.emit_finish(20);

    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.accumulated_text().find("Let me list files.") != std::string::npos);
    TEST_ASSERT(em.accumulated_text().find("<tool_call>") == std::string::npos);
    TEST_ASSERT(em.accumulated_text().find("<function=terminal>") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_parses_tool_call_missing_outer_close) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, weather_tools());
    em.emit_start();
    em.emit_token("<tool_call>\n"
                  "<function=terminal>\n"
                  "<parameter=command>\n"
                  "ls -la /tmp/lop/\n"
                  "</parameter>\n"
                  "</function>");
    em.emit_finish(20);

    TEST_ASSERT(!em.tool_calls().empty());
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "terminal");
        auto args = json::parse(em.tool_calls()[0].arguments);
        TEST_ASSERT(args["command"] == "ls -la /tmp/lop/");
    }
    TEST_ASSERT(em.accumulated_text().find("<tool_call>") == std::string::npos);
    TEST_ASSERT(em.accumulated_text().find("<function=terminal>") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_no_tools_keeps_tool_like_text) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT);
    em.emit_start();
    em.emit_token("<function=terminal>\n"
                  "<parameter=command>ls</parameter>\n"
                  "</function>");
    em.emit_finish(20);

    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.accumulated_text().find("<function=terminal>") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_undeclared_file_tag_stays_content) {
    const std::string text =
        "Let me check if the file exists first.\n\n"
        "<file>\n"
        "<parameter=path>\n"
        "~/.pi/agent/models.json\n"
        "</parameter>\n"
        "</function>";

    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools());
    em.emit_start();
    em.emit_token(text);
    em.emit_finish(20);

    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.accumulated_text() == text);
}

TEST_CASE(ServerUnitFixture, test_emitter_anthropic_structure) {
    // Verify Anthropic format emits proper event sequence.
    auto em = make_emitter(ApiFormat::ANTHROPIC);
    auto start = em.emit_start();
    std::string start_str = concat(start);

    // Should have message_start event
    TEST_ASSERT(start_str.find("message_start") != std::string::npos);
    TEST_ASSERT(start_str.find("content_block_start") != std::string::npos);

    auto chunks = em.emit_token("Hello");
    auto chunks2 = em.emit_token(" world! This is enough text to flush the holdback buffer.");
    std::string chunk_str = concat(chunks) + concat(chunks2);
    // At least one emission should contain content_block_delta
    TEST_ASSERT(chunk_str.find("content_block_delta") != std::string::npos);

    // Feed enough to flush holdback
    em.emit_token(" world! This is a longer sentence to exceed holdback.");
    auto finish = em.emit_finish(10);
    std::string finish_str = concat(finish);

    TEST_ASSERT(finish_str.find("content_block_stop") != std::string::npos);
    TEST_ASSERT(finish_str.find("message_stop") != std::string::npos);
}

// The Responses stream's terminal event: response.incomplete with
// incomplete_details.reason "max_output_tokens" when the turn hit the
// output-token cap (clients such as Codex and Repo2RLEnv retry on it),
// response.completed otherwise -- including an EOS or a stop sequence that
// lands on the cap.
namespace {
static json responses_terminal(SseEmitter & em, const std::string & text,
                               bool at_cap, bool ended_on_eos,
                               std::string & event_type) {
    em.emit_start();
    em.emit_token(text);
    const std::string last =
        em.emit_finish(at_cap ? 10 : 4, nullptr, 10, ended_on_eos).back();
    const size_t ev = last.find("event: ");
    event_type = last.substr(ev + 7, last.find('\n', ev) - ev - 7);
    const size_t at = last.find("data: ");
    return json::parse(last.substr(at + 6, last.find('\n', at) - at - 6));
}
}  // namespace

namespace {
static json responses_terminal(bool at_cap, bool ended_on_eos,
                               std::string & event_type) {
    auto em = make_emitter(ApiFormat::RESPONSES);
    return responses_terminal(em, "Hi there! How are you doing today?",
                              at_cap, ended_on_eos, event_type);
}
}  // namespace

TEST_CASE(ServerUnitFixture, test_emitter_responses_incomplete_at_output_cap) {
    std::string event_type;
    const json data = responses_terminal(true, false, event_type);
    TEST_ASSERT(event_type == "response.incomplete");
    TEST_ASSERT(data["type"] == "response.incomplete");
    TEST_ASSERT(data["response"]["status"] == "incomplete");
    TEST_ASSERT(data["response"]["incomplete_details"]["reason"] == "max_output_tokens");
}

TEST_CASE(ServerUnitFixture, test_emitter_responses_completed_below_cap_or_on_eos) {
    for (const bool at_cap_on_eos : {false, true}) {
        std::string event_type;
        const json data = responses_terminal(at_cap_on_eos, at_cap_on_eos, event_type);
        TEST_ASSERT(event_type == "response.completed");
        TEST_ASSERT(data["response"]["status"] == "completed");
        TEST_ASSERT(data["response"]["incomplete_details"].is_null());
    }
}

TEST_CASE(ServerUnitFixture, test_emitter_responses_stop_sequence_at_cap_is_completed) {
    SseEmitter em(ApiFormat::RESPONSES, "test_id_001", "test-model", 10,
                  json::array(), nullptr, {"STOP"});
    std::string event_type;
    const json data = responses_terminal(em, "Hello STOP", true, false, event_type);
    TEST_ASSERT(em.stop_hit());
    TEST_ASSERT(event_type == "response.completed");
    TEST_ASSERT(data["response"]["status"] == "completed");
}

// A complete call followed by one the cap cut off: the first call is kept,
// and the response still says the cap was hit.
TEST_CASE(ServerUnitFixture, test_emitter_responses_tool_call_then_cut_call_is_incomplete) {
    auto em = make_emitter(ApiFormat::RESPONSES, qwen_read_probe_tools());
    std::string event_type;
    const json data = responses_terminal(em,
        "<tool_call>\n<function=read_probe>\n<parameter=filePath>\na.ts\n"
        "</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=read_probe>\n<parameter=filePath>\nb",
        true, false, event_type);
    TEST_ASSERT(em.tool_calls().size() == 1);
    TEST_ASSERT(event_type == "response.incomplete");
    TEST_ASSERT(data["response"]["incomplete_details"]["reason"] == "max_output_tokens");
}

TEST_CASE(ServerUnitFixture, test_emitter_responses_bare_function_tool_call) {
    json tools = json::array({{
        {"type", "function"},
        {"name", "exec_command"},
        {"description", "Run a command"},
        {"parameters", {
            {"type", "object"},
            {"properties", {{"cmd", {{"type", "string"}}}}},
            {"required", json::array({"cmd"})}
        }}
    }});
    SseEmitter em(ApiFormat::RESPONSES, "resp_test_001", "test-model", 10,
                  tools, nullptr);
    em.emit_start();
    auto t1 = em.emit_token("\n\n<function=exec_command>\n<parameter=cmd>\ngit pull\n");
    auto t2 = em.emit_token("</parameter>\n</function>\n");
    std::string token_str = concat(t1) + concat(t2);
    TEST_ASSERT(token_str.find("\"type\":\"function_call\"") != std::string::npos);
    TEST_ASSERT(token_str.find("response.function_call_arguments.delta") != std::string::npos);
    TEST_ASSERT(token_str.find("git pull") != std::string::npos);

    auto finish = em.emit_finish(8);
    std::string finish_str = concat(finish);

    TEST_ASSERT(!em.tool_calls().empty());
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "exec_command");
        auto args = json::parse(em.tool_calls()[0].arguments);
        TEST_ASSERT(args["cmd"] == "git pull");
    }
    TEST_ASSERT(finish_str.find("response.completed") != std::string::npos);
    TEST_ASSERT((token_str + finish_str).find("response.function_call_arguments.done") != std::string::npos);
}

// The OpenAI Responses stream contract for a tool call, as clients parse it
// (Pi's openai-responses provider builds a call only from an item that
// response.output_item.added opened): the message item is closed at
// output_index 0, then the function_call item is added, its arguments
// streamed and done, the item done, and response.completed lists both items.
// One streamed Responses turn: the events' data payloads, in order.
namespace {
struct ResponsesTurn {
    std::vector<json> events;
    json completed_output;
    std::vector<ToolCall> calls;
};
}  // namespace

namespace {
ResponsesTurn stream_responses_turn(const std::string & generated, ToolMemory * memory) {
    const json tools = responses_turn_tools();
    SseEmitter em(ApiFormat::RESPONSES, "resp_rt", "test-model", 10, tools, memory);
    std::vector<std::string> raw = em.emit_start();
    for (const auto & e : em.emit_token(generated)) raw.push_back(e);
    for (const auto & e : em.emit_finish(12)) raw.push_back(e);
    ResponsesTurn turn;
    for (const auto & e : raw) {
        const size_t at = e.find("data: ");
        if (at == std::string::npos) continue;
        const size_t end = e.find('\n', at);
        turn.events.push_back(json::parse(e.substr(at + 6, end - at - 6)));
    }
    turn.completed_output = turn.events.back()["response"]["output"];
    turn.calls = em.tool_calls();
    return turn;
}
}  // namespace

// A client replaying the turn (Pi, OMP): the completed output items as
// input, then one function_call_output per call.
namespace {
json responses_replay(const json & output) {
    json input = json::array({{{"role", "user"}, {"content", "go"}}});
    for (const auto & item : output) input.push_back(item);
    for (const auto & item : output) {
        if (item["type"] == "function_call") {
            input.push_back({{"type", "function_call_output"}, {"call_id", item["call_id"]}, {"output", "ok"}});
        }
    }
    return input;
}
}  // namespace

namespace {
size_t count_of(const std::string & hay, const std::string & needle) {
    size_t n = 0;
    for (size_t at = hay.find(needle); at != std::string::npos; at = hay.find(needle, at + needle.size())) ++n;
    return n;
}
}  // namespace

// Round trips: the completed turn, replayed, normalises to ONE assistant
// turn -- the remembered raw generation once on a tool-memory hit, the prose
// plus the calls' native rendering on a miss -- with no duplicated prose and
// no extra assistant boundary.
TEST_CASE(ServerUnitFixture, test_responses_turn_round_trip_one_assistant_turn) {
    const std::string call_ls = "<tool_call>\n<function=ls>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>";
    const std::string call_read = "<tool_call>\n<function=read>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>";
    struct Case { std::string generated; std::string prose; size_t calls; };
    const std::vector<Case> cases = {
        {call_ls, "", 1},                                   // empty message
        {"Listing.\n" + call_ls, "Listing.", 1},             // text + tool
        {"Two.\n" + call_ls + "\n" + call_read, "Two.", 2}, // text + two calls
    };
    for (const auto & c : cases) {
        for (const bool hit : {true, false}) {
            ToolMemory memory;
            const auto turn = stream_responses_turn(c.generated, hit ? &memory : nullptr);
            TEST_ASSERT(turn.calls.size() == c.calls);
            ToolMemory replay_memory;
            ToolMemory & used = hit ? memory : replay_memory;
            const auto chat = normalize_chat_messages(
                responses_replay(turn.completed_output), ApiFormat::RESPONSES, used);
            TEST_ASSERT(chat.size() == 2 + c.calls);     // user, ONE assistant, the tool results
            if (chat.size() != 2 + c.calls) continue;
            TEST_ASSERT(chat[0].role == "user");
            TEST_ASSERT(chat[1].role == "assistant");
            for (size_t k = 0; k < c.calls; ++k) TEST_ASSERT(chat[2 + k].role == "tool");
            TEST_ASSERT(chat[1].tool_calls.size() == c.calls);
            TEST_ASSERT(chat[1].tool_calls_replayed == hit);
            const std::string & content = chat[1].content;
            if (hit) {
                TEST_ASSERT(content == c.generated);    // the remembered raw turn, exactly once
            } else {
                TEST_ASSERT(chat[1].tool_calls.at(0).name == "ls");
                TEST_ASSERT(json(chat[1].tool_calls.at(0).arguments) == json({{"path", "."}}));
                const std::string rendered = codec_text("qwen3.5", {chat[0], chat[1]}, false);
                TEST_ASSERT(count_of(rendered, "<tool_call>") == c.calls);
                if (!c.prose.empty()) {
                    TEST_ASSERT(content.rfind(c.prose, 0) == 0);
                    TEST_ASSERT(count_of(content, c.prose) == 1);
                } else {
                    TEST_ASSERT(content.empty());
                }
            }
        }
    }
}

// Several calls: unique, ordered output indices; the arguments of each call
// equal across delta, arguments done, item done and the completed output.
TEST_CASE(ServerUnitFixture, test_responses_multiple_calls_indices_and_arguments) {
    const auto turn = stream_responses_turn(
        "Two.\n<tool_call>\n<function=ls>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=read>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>",
        nullptr);
    TEST_ASSERT(turn.calls.size() == 2);
    std::vector<int> added, done;
    std::map<int, std::string> delta, args_done, item_done;
    for (const auto & e : turn.events) {
        const std::string type = e.value("type", "");
        const int index = e.value("output_index", -1);
        if (type == "response.output_item.added") added.push_back(index);
        if (type == "response.output_item.done") {
            done.push_back(index);
            if (e["item"]["type"] == "function_call") item_done[index] = e["item"]["arguments"];
        }
        if (type == "response.function_call_arguments.delta") delta[index] += e["delta"].get<std::string>();
        if (type == "response.function_call_arguments.done") args_done[index] = e["arguments"];
    }
    TEST_ASSERT(added == std::vector<int>({0, 1, 2}));
    TEST_ASSERT(done == std::vector<int>({0, 1, 2}));
    const json & out = turn.completed_output;
    TEST_ASSERT(out.size() == 3);
    for (int index : {1, 2}) {
        TEST_ASSERT(delta[index] == args_done[index]);
        TEST_ASSERT(args_done[index] == item_done[index]);
        TEST_ASSERT(item_done[index] == out[(size_t) index]["arguments"].get<std::string>());
    }
    TEST_ASSERT(out[1]["id"] != out[2]["id"]);
}

TEST_CASE(ServerUnitFixture, test_responses_replay_preserves_turn_boundaries) {
    ToolMemory memory;
    const json call = {{"type", "function_call"}, {"call_id", "call_boundary"},
                       {"name", "ls"}, {"arguments", R"({"path":"."})"}};
    const json result = {{"type", "function_call_output"},
                         {"call_id", "call_boundary"}, {"output", "ok"}};
    const json input = json::array({
        {{"role", "assistant"}, {"content", "Earlier answer."}},
        {{"role", "user"}, {"content", "List files."}},
        {{"type", "message"}, {"role", "assistant"},
         {"content", json::array({{{"type", "output_text"}, {"text", "Listing."}}})}},
        call, result,
        {{"role", "assistant"}, {"content", "Finished."}},
    });
    const auto chat = normalize_chat_messages(input, ApiFormat::RESPONSES, memory);
    TEST_ASSERT(chat.size() == 5);
    TEST_ASSERT(chat.at(0).role == "assistant" && chat.at(0).content == "Earlier answer.");
    TEST_ASSERT(chat.at(1).role == "user" && chat.at(1).content == "List files.");
    TEST_ASSERT(chat.at(2).role == "assistant");
    TEST_ASSERT(chat.at(2).content == "Listing.");
    TEST_ASSERT(chat.at(2).tool_calls.size() == 1);
    TEST_ASSERT(chat.at(2).tool_calls.at(0).name == "ls");
    TEST_ASSERT(json(chat.at(2).tool_calls.at(0).arguments) == json({{"path", "."}}));
    TEST_ASSERT(chat.at(3).role == "tool" && chat.at(3).content == "ok");
    TEST_ASSERT(chat.at(3).tool_call_id == "call_boundary");
    TEST_ASSERT(chat.at(4).role == "assistant" && chat.at(4).content == "Finished.");
}

TEST_CASE(ServerUnitFixture, test_emitter_responses_function_call_item_lifecycle) {
    json tools = json::array({{
        {"type", "function"}, {"name", "ls"},
        {"parameters", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}}}}
    }});
    SseEmitter em(ApiFormat::RESPONSES, "resp_test_002", "test-model", 10, tools, nullptr);
    std::vector<std::string> events = em.emit_start();
    for (const auto & e : em.emit_token("Listing.\n<tool_call>\n<function=ls>\n<parameter=path>\n.\n</parameter>\n"))
        events.push_back(e);
    for (const auto & e : em.emit_token("</function>\n</tool_call>")) events.push_back(e);
    for (const auto & e : em.emit_finish(12)) events.push_back(e);
    TEST_ASSERT(em.tool_calls().size() == 1);
    // Parse the SSE "data:" payloads in order.
    std::vector<json> data;
    for (const auto & e : events) {
        const size_t at = e.find("data: ");
        if (at == std::string::npos) continue;
        const size_t end = e.find('\n', at);
        data.push_back(json::parse(e.substr(at + 6, end - at - 6)));
    }
    std::vector<std::string> types;
    for (const auto & d : data) types.push_back(d.value("type", ""));
    TEST_ASSERT(!types.empty() && types.front() == "response.created");
    const auto pos = [&](const std::string & type, int output_index) {
        for (size_t i = 0; i < data.size(); ++i) {
            if (types[i] == type && data[i].value("output_index", -1) == output_index) return (int) i;
        }
        return -1;
    };
    const int msg_added = pos("response.output_item.added", 0);
    const int msg_done = pos("response.output_item.done", 0);
    const int fc_added = pos("response.output_item.added", 1);
    const int fc_delta = pos("response.function_call_arguments.delta", 1);
    const int fc_args_done = pos("response.function_call_arguments.done", 1);
    const int fc_done = pos("response.output_item.done", 1);
    TEST_ASSERT(msg_added >= 0 && msg_done > msg_added);
    TEST_ASSERT(fc_added > msg_done && fc_delta > fc_added && fc_args_done > fc_delta && fc_done > fc_args_done);
    if (fc_added >= 0 && fc_done >= 0) {
        const json & added = data[(size_t) fc_added]["item"];
        TEST_ASSERT(added["type"] == "function_call" && added["name"] == "ls" && added["status"] == "in_progress");
        const json & done = data[(size_t) fc_done]["item"];
        TEST_ASSERT(done["status"] == "completed" && done["call_id"] == added["call_id"]);
        TEST_ASSERT(json::parse(done["arguments"].get<std::string>())["path"] == ".");
        TEST_ASSERT(data[(size_t) fc_delta]["item_id"] == added["id"]);
    }
    const json & completed = data.back();
    TEST_ASSERT(completed["type"] == "response.completed");
    const json & output = completed["response"]["output"];
    TEST_ASSERT(output.size() == 2 && output[0]["type"] == "message" && output[1]["type"] == "function_call");
    TEST_ASSERT(output[0]["content"][0]["text"] == "Listing.\n");
}

TEST_CASE(ServerUnitFixture, test_emitter_anthropic_thinking_blocks) {
    auto em = make_emitter(ApiFormat::ANTHROPIC);
    auto start = em.emit_start();
    std::string start_str = concat(start);

    // Model opens <think>, emits reasoning, closes, emits content.
    auto t1 = em.emit_token("<think>");
    auto t2 = em.emit_token("Reasoning about the problem at length here...");
    auto t3 = em.emit_token("</think>");
    auto t4 = em.emit_token("The answer is clear now.");
    auto finish = em.emit_finish(20);
    std::string all = start_str + concat(t1) + concat(t2) + concat(t3) +
                      concat(t4) + concat(finish);

    // A thinking block with its deltas, and text deltas.
    TEST_ASSERT(all.find("\"type\":\"thinking\"") != std::string::npos);
    TEST_ASSERT(all.find("\"type\":\"thinking_delta\"") != std::string::npos);
    TEST_ASSERT(all.find("\"type\":\"text_delta\"") != std::string::npos);
    TEST_ASSERT(em.reasoning_text() == "Reasoning about the problem at length here...");
    TEST_ASSERT(em.accumulated_text() == "The answer is clear now.");
}

TEST_CASE(ServerUnitFixture, test_stop_sequence_basic) {
    // Stop sequence should truncate content at the match point.
    auto em = make_emitter_with_stops(ApiFormat::OPENAI_CHAT,{"STOP"});
    em.emit_token("Hello ");
    em.emit_token("world ");
    em.emit_token("STOP");
    em.emit_token(" more text");  // should be ignored

    TEST_ASSERT(em.stop_hit());
    em.emit_finish(5);
    // Content should NOT contain "STOP" or "more text"
    TEST_ASSERT(em.accumulated_text().find("Hello") != std::string::npos);
    TEST_ASSERT(em.accumulated_text().find("STOP") == std::string::npos);
    TEST_ASSERT(em.accumulated_text().find("more") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_stop_sequence_mid_token) {
    // Stop sequence may span multiple tokens due to holdback buffering.
    auto em = make_emitter_with_stops(ApiFormat::OPENAI_CHAT,{"END"});
    em.emit_token("Go ");
    em.emit_token("to the E");
    em.emit_token("ND now");

    TEST_ASSERT(em.stop_hit());
    em.emit_finish(5);
    TEST_ASSERT(em.accumulated_text().find("Go") != std::string::npos);
    TEST_ASSERT(em.accumulated_text().find("END") == std::string::npos);
    TEST_ASSERT(em.accumulated_text().find("now") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_stop_sequence_multiple) {
    // Multiple stop sequences — earliest match wins.
    auto em = make_emitter_with_stops(ApiFormat::OPENAI_CHAT,{"AAA", "BB"});
    em.emit_token("xBBy");

    TEST_ASSERT(em.stop_hit());
    em.emit_finish(2);
    TEST_ASSERT(em.accumulated_text() == "x");
}

TEST_CASE(ServerUnitFixture, test_stop_sequence_no_match) {
    // No stop sequence hit — normal operation.
    auto em = make_emitter_with_stops(ApiFormat::OPENAI_CHAT,{"NOMATCH"});
    em.emit_token("Hello world this is a long text");
    em.emit_finish(10);

    TEST_ASSERT(!em.stop_hit());
    TEST_ASSERT(em.accumulated_text() == "Hello world this is a long text");
}

TEST_CASE(ServerUnitFixture, test_stop_sequence_streaming_output) {
    // Streaming: verify the [DONE] is still emitted after stop.
    auto em = make_emitter_with_stops(ApiFormat::OPENAI_CHAT,{"HALT"});
    auto start = em.emit_start();
    em.emit_token("some text HALT rest");

    TEST_ASSERT(em.stop_hit());
    auto finish = em.emit_finish(5);
    std::string all = concat(finish);
    TEST_ASSERT(all.find("[DONE]") != std::string::npos);
    TEST_ASSERT(all.find("\"finish_reason\":\"stop\"") != std::string::npos);
    TEST_ASSERT(em.finish_reason() == "stop");
}

TEST_CASE(ServerUnitFixture, test_stop_sequence_anthropic_format) {
    // Anthropic format should emit end_turn stop_reason.
    auto em = make_emitter_with_stops(ApiFormat::ANTHROPIC, {"DONE"});
    em.emit_start();
    em.emit_token("This is content DONE rest");

    TEST_ASSERT(em.stop_hit());
    auto finish = em.emit_finish(5);
    std::string all = concat(finish);
    TEST_ASSERT(all.find("end_turn") != std::string::npos);
    TEST_ASSERT(all.find("message_stop") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_stop_sequence_in_reasoning_mode) {
    // Stop sequence in reasoning mode should still stop. Model opens
    // <think> first to enter REASONING.
    auto em = make_emitter_with_stops(ApiFormat::OPENAI_CHAT, {"CUTOFF"});
    em.emit_token("<think>");
    em.emit_token("Thinking deeply about this CUTOFF answer");

    TEST_ASSERT(em.stop_hit());
    em.emit_finish(5);
    TEST_ASSERT(em.reasoning_text().find("Thinking") != std::string::npos);
    TEST_ASSERT(em.reasoning_text().find("CUTOFF") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_stop_sequence_holdback_extends) {
    // A stop sequence longer than the tool-syntax holdback (21 bytes) must
    // extend the holdback, or its head streams out before its tail arrives
    // and the stop never matches.
    const std::string stop = "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345";  // 32 bytes
    auto em = make_emitter_with_stops(ApiFormat::OPENAI_CHAT, {stop});
    em.emit_token("prefix ");
    for (size_t at = 0; at < stop.size(); at += 8) em.emit_token(stop.substr(at, 8));
    em.emit_token(" suffix");

    TEST_ASSERT(em.stop_hit());
    em.emit_finish(10);
    TEST_ASSERT(em.accumulated_text() == "prefix ");
}

// ═══════════════════════════════════════════════════════════════════════
// Prefix cache hash tests (model-free)
// ═══════════════════════════════════════════════════════════════════════

TEST_CASE(ServerUnitFixture, test_resolve_deepseek_chat_markers) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    ChatMarkers markers;
    TEST_ASSERT(resolve_chat_markers(tokenizer, markers));
    TEST_ASSERT(markers.family == "deepseek");
    TEST_ASSERT(markers.sys_role_prefix == std::vector<int32_t>({1}));
    TEST_ASSERT(markers.end_msg_seqs ==
                std::vector<std::vector<int32_t>>({{2}}));
    TEST_ASSERT(markers.next_role_starts ==
                std::vector<std::vector<int32_t>>({{3}, {4}}));
    TEST_ASSERT(markers.role_starts_delimit);

    // Only assistant turns carry an end marker; the system text and user
    // turns end where the next role starts. Every role marker therefore
    // opens a reusable boundary: the system text, each completed turn, and
    // the generation prompt. The marker itself belongs to the boundary,
    // matching the server's other chat families.
    const std::vector<int32_t> prompt = {
        1, 100, 3, 101, 4, 102, 2, 3, 103, 4,
    };
    TEST_ASSERT(find_all_boundaries(prompt, markers) ==
                std::vector<int>({3, 5, 8, 10}));
    // The snapshot cut is the end of the last message, which the next turn
    // extends.
    TEST_ASSERT(select_inline_snapshot_boundary(
                    find_all_boundaries(prompt, markers)) == 10);

    // A first turn prefers its system text, so a new session on the same
    // system prompt restores it instead of prefilling it again.
    const std::vector<int32_t> first_turn = {1, 100, 3, 101, 4};
    TEST_ASSERT(find_all_boundaries(first_turn, markers) ==
                std::vector<int>({3, 5}));
    TEST_ASSERT(select_inline_snapshot_boundary(
                    find_all_boundaries(first_turn, markers), 0, true) == 3);
    // Tool-heavy requests pin the same system head.
    TEST_ASSERT(select_inline_snapshot_boundary(
                    find_all_boundaries(prompt, markers), 0, true) == 3);
    remove_test_path(path);
}

TEST_CASE(ServerUnitFixture, test_resolve_muse_chat_markers) {
    const std::string path = write_muse_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    ChatMarkers markers;
    TEST_ASSERT(resolve_chat_markers(tokenizer, markers));
    TEST_ASSERT(markers.family == "muse");
    TEST_ASSERT(markers.sys_role_prefix == std::vector<int32_t>({1}));
    TEST_ASSERT(markers.end_msg_seqs ==
                std::vector<std::vector<int32_t>>({{2}, {3}}));
    TEST_ASSERT(markers.next_role_starts ==
                std::vector<std::vector<int32_t>>({{1}}));
    TEST_ASSERT(!markers.role_starts_delimit);

    // [start 1, 100, eom 3, 101, eot 2] [start 1, 102, eot 2] [start 1, 103]
    // The <|eom|> sub-message closes the first turn; boundaries sit just
    // after each following <|start|>.
    const std::vector<int32_t> prompt = {1, 100, 3, 101, 2, 1, 102, 2, 1, 103};
    TEST_ASSERT(find_all_boundaries(prompt, markers) ==
                std::vector<int>({6, 9}));
    remove_test_path(path);
}

TEST_CASE(ServerUnitFixture, test_resolve_inkling2_chat_markers) {
    // Inkling 2 opens each role with a distinct control token and closes each
    // message with <|end_message|>. Cuts sit before <|end_message|> so both
    // normal continuations and P1->P2 retries hit the saved checkpoint.
    ChatMarkers markers;
    markers.family = "inkling2";
    markers.sys_role_prefix = {1};
    markers.end_msg_seqs = {{5}};
    markers.next_role_starts = {{2}, {3}, {1}, {4}};
    markers.cut_before_end = true;

    // [sys 1, 100, end 5] [usr 2, 101, end 5] [mdl 3, 102, end 5, eos 6] [tool 4, 103, end 5] [usr 2, 104, end 5]
    const std::vector<int32_t> p1 = {
        1, 100, 5, 2, 101, 5, 3, 102, 5, 6, 4, 103, 5, 2, 104, 5,
    };
    const std::vector<int> bounds = find_all_boundaries(p1, markers);
    TEST_ASSERT(bounds == std::vector<int>({2, 5, 8, 12}));
    TEST_ASSERT(select_inline_snapshot_boundary(bounds, 0, true) == 2);
    TEST_ASSERT(select_inline_snapshot_boundary(bounds, 2, true) == 12);

    // P2 omits the trailing [usr 2, 104, end 5], ending at index 12 (<|end_message|>).
    // The saved cut at 12 is strictly shorter than P2's length (13), giving a 12/13 hit.
    const std::vector<int32_t> p2(p1.begin(), p1.begin() + 13);
    TEST_ASSERT((int) p2.size() == 13);
    TEST_ASSERT(bounds.back() < (int) p2.size());
}

TEST_CASE(ServerUnitFixture, test_prefix_cache_reserves_disk_staging_slot) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    PrefixCache cache(PrefixCache::MAX_SLOTS, tokenizer);
    TEST_ASSERT(cache.stats().capacity == PrefixCache::MAX_CACHE_SLOTS);
    TEST_ASSERT(PrefixCache::MAX_CACHE_SLOTS == ModelBackend::kMaxSlots - 1);

    remove_test_path(path);
}

TEST_CASE(ServerUnitFixture, test_prefix_cache_records_only_validated_restore) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    PrefixCache cache(2, tokenizer);
    const std::vector<int32_t> prompt = {
        1, 100, 3, 101, 4, 102, 2, 3, 103, 4,
    };
    cache.confirm_inline_snap(0, 8, prompt);
    cache.confirm_inline_snap(1, 10, prompt);

    const auto candidate = cache.lookup_candidate(
        prompt, (int)prompt.size() - 1);
    TEST_ASSERT(candidate.first == 0);
    TEST_ASSERT(candidate.second == 8);
    TEST_ASSERT(cache.stats().lifetime_hits == 0);

    cache.record_inline_hit(
        candidate.first, candidate.second, prompt.size());
    TEST_ASSERT(cache.stats().lifetime_hits == 1);

    // The classic path still accepts/counts an exact snapshot. Concurrent
    // admission requests a strict prefix because snapshots do not store the
    // next-token logits required for an empty suffix.
    const auto exact = cache.lookup(prompt);
    TEST_ASSERT(exact.first == 1);
    TEST_ASSERT(exact.second == 10);
    TEST_ASSERT(cache.stats().lifetime_hits == 2);

    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_prefix_cache_long_first_turn_snapshots_whole_prompt) {
    // reserve_inline_snap reads these once per process; the expectations
    // below are for the defaults, so an exported override skips the case.
    if (std::getenv("LUCE_PC_DEEP_FIRST_MIN") || std::getenv("LUCE_PC_DEEP_FIRST_MAX_HEAD")) {
        std::fprintf(stderr, "skip: LUCE_PC_DEEP_FIRST_* overridden\n");
        return;
    }
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    // An agent's first turn: a short system/tools head, then a user turn
    // well past LUCE_PC_DEEP_FIRST_MIN (4096). The snapshot covers the whole
    // prompt, so the first follow-up does not re-prefill the conversation.
    std::vector<int32_t> short_head = {1, 100, 3};
    short_head.insert(short_head.end(), 5000, 101);
    short_head.push_back(4);
    {
        PrefixCache cache(2, tokenizer);
        auto r = cache.reserve_inline_snap(
            short_head, /*restored_prefix_len=*/0,
            /*prefer_tools_boundary=*/true);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.target_cut() == (int) short_head.size());
        r.cancel();
    }
    // A new conversation that restored only the shared head still snapshots
    // its long first turn whole.
    {
        PrefixCache cache(2, tokenizer);
        auto r = cache.reserve_inline_snap(
            short_head, /*restored_prefix_len=*/3,
            /*prefer_tools_boundary=*/true);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.target_cut() == (int) short_head.size());
        r.cancel();
    }

    // A head longer than LUCE_PC_DEEP_FIRST_MAX_HEAD (2048) keeps its own
    // pin: new conversations that share it must not re-prefill it.
    std::vector<int32_t> long_head = {1};
    long_head.insert(long_head.end(), 3000, 100);
    long_head.push_back(3);
    long_head.insert(long_head.end(), 5000, 101);
    long_head.push_back(4);
    {
        PrefixCache cache(2, tokenizer);
        auto r = cache.reserve_inline_snap(
            long_head, /*restored_prefix_len=*/0,
            /*prefer_tools_boundary=*/true);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.target_cut() == 3002);
        r.cancel();
    }

    // A short tail keeps the head pin as before.
    const std::vector<int32_t> short_tail = {1, 100, 3, 101, 4};
    {
        PrefixCache cache(2, tokenizer);
        auto r = cache.reserve_inline_snap(
            short_tail, /*restored_prefix_len=*/0,
            /*prefer_tools_boundary=*/true);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.target_cut() == 3);
        r.cancel();
    }

    // A first turn without tools saves the same way: its long message whole,
    // and the head when the message is short.
    {
        PrefixCache cache(2, tokenizer);
        auto r = cache.reserve_inline_snap(
            short_head, /*restored_prefix_len=*/0,
            /*prefer_tools_boundary=*/false);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.target_cut() == (int) short_head.size());
        r.cancel();
        r = cache.reserve_inline_snap(short_tail);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.target_cut() == 3);
        r.cancel();
    }

    // A forced pin ahead of the restored prefix (PPP's pin of a head seen
    // before, not resident now) still wins.
    {
        PrefixCache cache(2, tokenizer);
        auto r = cache.reserve_inline_snap(
            short_head, /*restored_prefix_len=*/0,
            /*prefer_tools_boundary=*/true, /*forced_cut=*/3);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.target_cut() == 3);
        r.cancel();
    }
    // Once that pin is restored, the long first turn is snapshotted whole.
    {
        PrefixCache cache(2, tokenizer);
        auto r = cache.reserve_inline_snap(
            short_head, /*restored_prefix_len=*/3,
            /*prefer_tools_boundary=*/true, /*forced_cut=*/3);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.target_cut() == (int) short_head.size());
        r.cancel();
    }

    // The whole-prompt snapshot is what the first follow-up restores: once
    // committed, the next turn (the first one plus new tokens) finds all of it.
    {
        PrefixCache cache(2, tokenizer);
        auto r = cache.reserve_inline_snap(
            short_head, /*restored_prefix_len=*/0,
            /*prefer_tools_boundary=*/true);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.commit(short_head));
        std::vector<int32_t> follow_up = short_head;
        follow_up.insert(follow_up.end(), {1, 102, 3, 103, 103, 4});
        const auto hit = cache.lookup(follow_up);
        TEST_ASSERT(hit.first >= 0);
        TEST_ASSERT(hit.second == (int) short_head.size());
    }

    // A whole prompt the resident budget can never hold keeps the head pin
    // instead of saving nothing.
    {
        PrefixCache cache(2, tokenizer, /*max_resident_bytes=*/1000);
        auto r = cache.reserve_inline_snap(
            short_head, /*restored_prefix_len=*/0,
            /*prefer_tools_boundary=*/true, /*forced_cut=*/0,
            /*restore_source_slot=*/-1,
            [](int cut) { return (size_t) cut; });
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.target_cut() == 3);
        r.cancel();
    }

    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_restore_invalidation_preserves_pending_pin) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    PrefixCache cache(2, tokenizer);
    const std::vector<int32_t> first = {1, 100};
    const std::vector<int32_t> stale = {1, 200};
    const std::vector<int32_t> pinned = {1, 300};
    const std::vector<int32_t> replacement = {1, 400};
    const std::vector<int32_t> next = {1, 500};
    cache.confirm_inline_snap(0, 2, first);
    cache.confirm_inline_snap(1, 2, stale);

    // Reserve the oldest slot for a protected tool-prefix capture, then
    // invalidate an unrelated restore while that reservation is in flight.
    auto prepared = cache.reserve_inline_snap(
        pinned, /*restored_prefix_len=*/0,
        /*prefer_tools_boundary=*/true, /*forced_cut=*/2);
    TEST_ASSERT(prepared.slot() == 0);
    TEST_ASSERT(prepared.target_cut() == 2);
    // Another request's capture can run beside it, never in its slot.
    auto beside = cache.reserve_inline_snap(
        next, /*restored_prefix_len=*/0,
        /*prefer_tools_boundary=*/false, /*forced_cut=*/2);
    TEST_ASSERT(beside.active() && beside.slot() == 1);
    beside.cancel();
    cache.invalidate_inline_snap(/*slot=*/1);
    TEST_ASSERT(prepared.commit(pinned));

    // Refill the unrelated slot. The next eviction must choose this
    // unprotected entry, proving invalidation did not clear the pending pin.
    cache.confirm_inline_snap(1, 2, replacement);
    auto victim = cache.reserve_inline_snap(
        next, /*restored_prefix_len=*/0,
        /*prefer_tools_boundary=*/false, /*forced_cut=*/2);
    TEST_ASSERT(victim.slot() == 1);
    TEST_ASSERT(victim.target_cut() == 2);
    victim.cancel();

    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_prefix_cache_resident_budget_and_stall_stats) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    PrefixCache cache(3, tokenizer, /*max_resident_bytes=*/300);
    const std::vector<int32_t> pinned = {1, 100};
    const std::vector<int32_t> ordinary = {1, 200};
    const std::vector<int32_t> replacement = {1, 300};
    const std::vector<int32_t> oversized = {1, 400};

    auto prepared = cache.reserve_inline_snap(
        pinned, 0, /*prefer_tools_boundary=*/true, /*forced_cut=*/2,
        /*restore_source_slot=*/-1,
        [](int) { return 100; });
    TEST_ASSERT(prepared.slot() == 0);
    TEST_ASSERT(prepared.commit(pinned, /*resident_bytes=*/100));

    prepared = cache.reserve_inline_snap(
        ordinary, 0, /*prefer_tools_boundary=*/false, /*forced_cut=*/2,
        /*restore_source_slot=*/-1,
        [](int) { return 100; });
    TEST_ASSERT(prepared.slot() == 1);
    TEST_ASSERT(prepared.commit(ordinary, /*resident_bytes=*/100));

    // A third slot exists, but its 150-byte checkpoint would exceed the
    // resident ceiling. Replace the oldest unprotected leaf (slot 1) while
    // preserving the protected tools pin in slot 0.
    prepared = cache.reserve_inline_snap(
        replacement, 0, /*prefer_tools_boundary=*/false, /*forced_cut=*/2,
        /*restore_source_slot=*/-1,
        [](int) { return 150; });
    TEST_ASSERT(prepared.slot() == 1);
    TEST_ASSERT(prepared.commit(replacement, /*resident_bytes=*/150));

    auto stats = cache.stats();
    TEST_ASSERT(stats.in_use == 2);
    TEST_ASSERT(stats.max_resident_bytes == 300);
    TEST_ASSERT(stats.resident_bytes == 250);
    TEST_ASSERT(cache.lookup(pinned).first == 0);

    prepared = cache.reserve_inline_snap(
        oversized, 0, /*prefer_tools_boundary=*/false, /*forced_cut=*/2,
        /*restore_source_slot=*/-1,
        [](int) { return 301; });
    TEST_ASSERT(!prepared.active());
    cache.record_capture_attempt(/*elapsed_us=*/1500, /*success=*/false);
    cache.record_restore_attempt(/*elapsed_us=*/2500, /*restored=*/false);
    stats = cache.stats();
    TEST_ASSERT(stats.in_use == 2);
    TEST_ASSERT(stats.resident_bytes == 250);
    TEST_ASSERT(stats.budget_skips == 1);
    TEST_ASSERT(stats.capture_attempts == 1);
    TEST_ASSERT(stats.capture_failures == 1);
    TEST_ASSERT(stats.capture_stall_us_total == 1500);
    TEST_ASSERT(stats.capture_stall_us_max == 1500);
    TEST_ASSERT(stats.restore_attempts == 1);
    TEST_ASSERT(stats.restore_invalidations == 1);
    TEST_ASSERT(stats.restore_stall_us_total == 2500);
    TEST_ASSERT(stats.restore_stall_us_max == 2500);

    unlink(path.c_str());
}

// Resident budget: a capture that fits the budget but that no single entry
// makes room for evicts several, least recently used first, when it commits.
TEST_CASE(ServerUnitFixture, test_prefix_cache_budget_evicts_several_for_large_capture) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const auto bytes = [](size_t n) {
        return [n](int) { return n; };
    };
    const std::vector<std::vector<int32_t>> small = {
        {1, 100, 3, 101}, {1, 200, 3, 201}, {1, 300, 3, 301}, {1, 400, 3, 401}};
    const std::vector<int32_t> big = {1, 900, 3, 901};
    const auto fill = [&](PrefixCache & cache, std::vector<int> & slots) {
        for (const auto & ids : small) {
            auto r = cache.reserve_inline_snap(ids, 0, false, (int)ids.size(), -1, bytes(200));
            TEST_ASSERT(r.active());
            slots.push_back(r.slot());
            TEST_ASSERT(r.commit(ids, 200));
        }
        TEST_ASSERT(cache.stats().resident_bytes == 800);
    };

    {
        PrefixCache cache(8, tokenizer, /*max_resident_bytes=*/1000);
        cache.set_prunes_superseded(true);
        cache.set_record_evictions(true);
        std::vector<int> slots;
        fill(cache, slots);
        TEST_ASSERT(cache.take_evicted().empty());
        // 700 bytes: 500 must go, and every entry holds 200.
        auto r = cache.reserve_inline_snap(big, 0, false, (int)big.size(), -1, bytes(700));
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.extra_victim_slots() ==
                    std::vector<int>({slots[0], slots[1], slots[2]}));
        // Nothing leaves RAM before the capture lands.
        TEST_ASSERT(cache.stats().in_use == 4 && cache.stats().resident_bytes == 800);
        TEST_ASSERT(cache.take_evicted().empty());
        TEST_ASSERT(r.commit(big, 700));
        const auto evicted = cache.take_evicted();
        TEST_ASSERT(evicted.size() == 3);
        for (size_t i = 0; i < evicted.size(); ++i) {
            TEST_ASSERT(evicted[i].slot == slots[i]);
            TEST_ASSERT(evicted[i].ids == small[i]);
            TEST_ASSERT(evicted[i].persist);  // each one goes to disk
        }
        const auto stats = cache.stats();
        TEST_ASSERT(stats.in_use == 2 && stats.resident_bytes == 900);
        TEST_ASSERT(stats.budget_skips == 0);
        TEST_ASSERT(cache.lookup_candidate(small[3], 4).second == 4);
        std::vector<int32_t> next = big;
        next.insert(next.end(), {4, 902});
        TEST_ASSERT(cache.lookup_candidate(next, (int)next.size()).second == (int)big.size());
    }
    {
        // A cancelled capture evicts none of them. A capture is aborted only
        // after KvCache::clear_for_capture freed its planned victims, so the
        // abort drops them from the index too.
        PrefixCache cache(8, tokenizer, 1000);
        cache.set_record_evictions(true);
        std::vector<int> slots;
        fill(cache, slots);
        auto r = cache.reserve_inline_snap(big, 0, false, (int)big.size(), -1, bytes(700));
        TEST_ASSERT(r.active() && r.extra_victim_slots().size() == 3);
        r.cancel();
        TEST_ASSERT(cache.stats().in_use == 4 && cache.stats().resident_bytes == 800);
        TEST_ASSERT(cache.take_evicted().empty());
        r = cache.reserve_inline_snap(big, 0, false, (int)big.size(), -1, bytes(700));
        TEST_ASSERT(r.active());
        r.abort();
        TEST_ASSERT(cache.stats().in_use == 1 && cache.stats().resident_bytes == 200);
        TEST_ASSERT(cache.take_evicted().size() == 3);
    }
    {
        // Larger than the whole budget: skipped, nothing evicted.
        PrefixCache cache(8, tokenizer, 1000);
        cache.set_record_evictions(true);
        std::vector<int> slots;
        fill(cache, slots);
        auto r = cache.reserve_inline_snap(big, 0, false, (int)big.size(), -1, bytes(1001));
        TEST_ASSERT(!r.active());
        TEST_ASSERT(cache.stats().budget_skips == 1);
        TEST_ASSERT(cache.stats().in_use == 4 && cache.stats().resident_bytes == 800);
        TEST_ASSERT(cache.take_evicted().empty());
        // Exactly the budget: everything else goes.
        r = cache.reserve_inline_snap(big, 0, false, (int)big.size(), -1, bytes(1000));
        TEST_ASSERT(r.active() && r.extra_victim_slots() == slots);
        TEST_ASSERT(r.commit(big, 1000));
        TEST_ASSERT(cache.take_evicted().size() == 4);
        TEST_ASSERT(cache.stats().in_use == 1 && cache.stats().resident_bytes == 1000);
    }
    unlink(path.c_str());
}

// What a several-entry plan never takes: protected pins, heads that other
// entries extend, the capture's own ancestors and restore source, and the
// entries another capture in flight evicts.
TEST_CASE(ServerUnitFixture, test_prefix_cache_budget_plan_keeps_protected_and_in_use) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(16, tokenizer, /*max_resident_bytes=*/1200);
    cache.set_record_evictions(true);
    const std::vector<int32_t> s1 = {1, 110, 3, 111};
    const std::vector<int32_t> s2 = {1, 120, 3, 121};
    const std::vector<int32_t> pin = {1, 130};
    const std::vector<int32_t> head = {1, 140};
    const std::vector<int32_t> leaf = {1, 140, 3, 141};
    const std::vector<int32_t> ancestor = {1, 150};
    const std::vector<int32_t> source = {1, 150, 3, 151};
    const std::vector<int32_t> t1 = {1, 160, 3, 161};
    const std::vector<int32_t> t2 = {1, 170, 3, 171};
    // Oldest first. Every entry holds 100 bytes.
    int slot = 0;
    for (const auto * ids : {&s1, &s2, &pin, &head, &leaf, &ancestor, &source, &t1, &t2}) {
        cache.confirm_inline_snap(slot++, (int)ids->size(), *ids,
                                  /*protect=*/ids == &pin, /*resident_bytes=*/100);
    }
    TEST_ASSERT(cache.stats().resident_bytes == 900);

    // In flight: a 500-byte capture that needs two of them gone (s1, s2).
    const std::vector<int32_t> other = {1, 180, 3, 181};
    auto first = cache.reserve_inline_snap(
        other, 0, false, (int)other.size(), -1, [](int) { return (size_t)500; });
    TEST_ASSERT(first.active());
    TEST_ASSERT(first.extra_victim_slots() == std::vector<int>({0, 1}));

    // The next turn of `source`, restored from it: 300 bytes must go. The
    // oldest entries are s1/s2 (the first capture's), then the pin, the head
    // and the ancestor; only leaf, t1 and t2 are eligible.
    std::vector<int32_t> turn = source;
    turn.insert(turn.end(), {4, 152});
    auto second = cache.reserve_inline_snap(
        turn, (int)source.size(), false, (int)turn.size(),
        /*restore_source_slot=*/6, [](int) { return (size_t)100; });
    TEST_ASSERT(second.active());
    TEST_ASSERT(second.extra_victim_slots() == std::vector<int>({4, 7, 8}));
    // A third capture needs 401 bytes gone: only `source` (100, not its
    // ancestor here) is left to plan, so it is skipped. No protected pin,
    // head or ancestor is taken instead.
    auto third = cache.reserve_inline_snap(
        {1, 190, 3, 191}, 0, false, 4, -1, [](int) { return (size_t)101; });
    TEST_ASSERT(!third.active());

    TEST_ASSERT(second.commit(turn, 100));
    auto evicted = cache.take_evicted();
    TEST_ASSERT(evicted.size() == 3 && evicted[0].ids == leaf &&
                evicted[1].ids == t1 && evicted[2].ids == t2);
    TEST_ASSERT(first.commit(other, 500));
    evicted = cache.take_evicted();
    TEST_ASSERT(evicted.size() == 2 && evicted[0].ids == s1 && evicted[1].ids == s2);
    for (const auto * kept : {&pin, &head, &ancestor, &source}) {
        TEST_ASSERT(cache.lookup_candidate(*kept, (int)kept->size()).second ==
                    (int)kept->size());
    }
    TEST_ASSERT(cache.stats().resident_bytes == 1000);
    unlink(path.c_str());
}

// An edit backup goes before an older leaf, and is not written to disk while
// its conversation's deeper snapshot is resident.
TEST_CASE(ServerUnitFixture, test_prefix_cache_budget_plan_evicts_edit_backups_first) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(16, tokenizer, /*max_resident_bytes=*/1000);
    cache.set_prunes_superseded(true);
    cache.set_record_evictions(true);
    const std::vector<int32_t> y = {1, 200, 3, 201};
    const std::vector<int32_t> z = {1, 300, 3, 301};
    const std::vector<int32_t> head = {1, 100};
    const std::vector<int32_t> turn1 = {1, 100, 3, 101};
    const std::vector<int32_t> turn2 = {1, 100, 3, 101, 4, 102};
    cache.confirm_inline_snap(0, 4, y, false, 100);
    cache.confirm_inline_snap(1, 4, z, false, 100);
    cache.confirm_inline_snap(2, 2, head, false, 100);
    cache.confirm_inline_snap(3, 4, turn1, false, 100);
    cache.confirm_inline_snap(4, 6, turn2, false, 100);
    TEST_ASSERT(cache.prune_superseded_ancestors(4).empty());  // turn1 kept
    TEST_ASSERT(!cache.persist_on_evict(3));                   // as an edit backup

    const std::vector<int32_t> big = {1, 400, 3, 401};
    auto r = cache.reserve_inline_snap(
        big, 0, false, 4, -1, [](int) { return (size_t)700; });
    TEST_ASSERT(r.active());
    TEST_ASSERT(r.extra_victim_slots() == std::vector<int>({3, 0}));
    TEST_ASSERT(r.commit(big, 700));
    const auto evicted = cache.take_evicted();
    TEST_ASSERT(evicted.size() == 2);
    TEST_ASSERT(evicted[0].ids == turn1 && !evicted[0].persist);
    TEST_ASSERT(evicted[1].ids == y && evicted[1].persist);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_canonical_turn_matches_replay_checkpoint) {
    TEST_ASSERT(http_detail::canonical_turn_matches_checkpoint(
        {1, 2, 3}, {1, 2, 9, 4}, 2));
    TEST_ASSERT(!http_detail::canonical_turn_matches_checkpoint(
        {1, 2, 3}, {1, 9, 3, 4}, 2));
    TEST_ASSERT(!http_detail::canonical_turn_matches_checkpoint(
        {1, 2, 3}, {1, 2}, 2));
    TEST_ASSERT(!http_detail::canonical_turn_matches_checkpoint(
        {1, 2, 3}, {1, 2, 3, 4}, 0));
    TEST_ASSERT(!http_detail::canonical_turn_matches_checkpoint(
        {1, 2, 3}, {1, 2, 3, 4}, 4));
}

// Without a codec (built-in renderers, Jinja), the remembered turn keeps the
// text the template put after the generation prompt.
TEST_CASE(ServerUnitFixture, test_completed_tool_turn_preserves_generation_prefix) {
    const std::string sentinel = "__AGENT_TURN_SENTINEL__";
    for (bool thinking : {false, true}) {
        std::vector<ChatMessage> messages = {{"user", "inspect the repo"}};
        const std::string generation = render_with("laguna", messages, true, thinking);
        messages.push_back({"assistant", sentinel});
        const std::string probe = render_with("laguna", messages, false, thinking);

        std::string content;
        TEST_ASSERT(http_detail::canonical_assistant_content(
            generation, probe, sentinel, "<tool_call>x</tool_call>", content));
        messages.back().content = content;
        const std::string completed = render_with("laguna", messages, false, thinking);
        TEST_ASSERT(completed.compare(0, generation.size(), generation) == 0);
    }
}

TEST_CASE(ServerUnitFixture, test_parse_dsml_v41_tool_calls) {
    // DeepSeek V4.1 spells DSML tags with a leading-space name.
    const std::string text =
        "I'll read the file.\n\n"
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"read_file\">\n"
        "<｜DSML｜ parameter name=\"path\" string=\"true\">deepseek4_candidates.cpp</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"limit\" string=\"false\">40</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "read_file"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"path", {{"type", "string"}}},
                     {"limit", {{"type", "integer"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "read_file");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["path"] == "deepseek4_candidates.cpp");
        TEST_ASSERT(args["limit"] == 40);
    }
    TEST_ASSERT(result.cleaned_text == "I'll read the file.");
}

TEST_CASE(ServerUnitFixture, test_codec_only_archs_have_no_builtin_renderer) {
    for (const char * arch : {"deepseek41", "deepseek4", "qwen4exp", "qwen35", "qwen35moe", "qwen3", "nemochonk"}) {
        TEST_ASSERT_MSG(!chat_format_for_arch(arch).has_value(), arch);
    }
    TEST_ASSERT(chat_format_for_arch("gemma4") == ChatFormat::GEMMA4);
    TEST_ASSERT(default_chat_codec_for_arch("deepseek41") == "deepseek4.1");
    TEST_ASSERT(default_chat_codec_for_arch("qwen4exp") == "qwen3.8");
    TEST_ASSERT(default_chat_codec_for_arch("deepseek4") == "deepseek4");
    TEST_ASSERT(default_chat_codec_for_arch("qwen35") == "qwen3.5");
    TEST_ASSERT(default_chat_codec_for_arch("qwen35moe") == "qwen3.5");
    TEST_ASSERT(default_chat_codec_for_arch("inkling2_loop") == "inkling2");
    TEST_ASSERT(default_chat_codec_for_arch("inkling2") == "inkling2");
    TEST_ASSERT(default_chat_codec_for_arch("nemochonk") == "nemochonk");
    TEST_ASSERT(default_chat_codec_for_arch("gemma4").empty());
}

TEST_CASE(ServerUnitFixture, test_nemochonk_codec_renders_mistral_template) {
    auto codec = make_chat_codec("nemochonk");
    TEST_ASSERT(codec != nullptr);
    TEST_ASSERT(codec->id() == "nemochonk/1");
    TEST_ASSERT(codec->default_effort() == "high");
    TEST_ASSERT(codec->template_effort("") == "high");
    TEST_ASSERT(codec->template_effort("low") == "low");
    TEST_ASSERT(codec->template_effort("x-high") == "max");
    const auto openers = codec->tool_call_openers();
    TEST_ASSERT(std::find(openers.begin(), openers.end(), "[TOOL_CALLS]") != openers.end());

    nlohmann::ordered_json tools = nlohmann::ordered_json::array({
        {{"type", "function"},
         {"function", {
             {"name", "bash"},
             {"description", "Run commands"},
             {"parameters", {{{"type", "object"}, {"properties", {{"command", {{"type", "string"}}}}},
                             {"required", {"command"}}}}},
         }}},
    });
    std::vector<ChatMessage> msgs = {
        {"system", "Rules", ""},
        {"user", "Hi", ""},
        {"assistant", "", ""},
        {"tool", "tool output", "call_1"},
        {"user", "Next", ""},
    };
    msgs[2].reasoning_content = "Think.";
    msgs[2].content = "Calling.";
    msgs[2].tool_calls = {{"call_1", "bash", nlohmann::ordered_json({{"command", "ls -la"}})}};

    ChatCodecInput input;
    input.messages = &msgs;
    input.tools = &tools;
    input.enable_thinking = true;
    input.add_generation_prompt = true;
    RenderedPrompt out;
    std::string error;
    TEST_ASSERT_MSG(codec->render(input, out, error), error);
    const std::string expected =
        "<s>[SYSTEM_PROMPT]Rules[/SYSTEM_PROMPT]"
        "[AVAILABLE_TOOLS]" + python_json_dumps(openai_tool_definitions(tools)) + "[/AVAILABLE_TOOLS]"
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
        "[INST]Hi[/INST]"
        "[THINK]Think.[/THINK]Calling.[TOOL_CALLS]bash[ARGS]{\"command\": \"ls -la\"}</s>"
        "[TOOL_RESULTS]tool output[/TOOL_RESULTS]"
        "[INST]Next[/INST]";
    TEST_ASSERT_MSG(out.text() == expected, out.text());
    TEST_ASSERT(out.tools.valid());
    TEST_ASSERT(out.messages[1].content.valid());
    TEST_ASSERT(span_text(out, out.messages[1].content) == "Hi");
    TEST_ASSERT(span_text(out, out.messages[2].content) == "Calling.");
    TEST_ASSERT(span_text(out, out.messages[3].content) == "tool output");

    input.reasoning_effort = "low";
    TEST_ASSERT_MSG(codec->render(input, out, error), error);
    TEST_ASSERT(out.text().find("[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]") !=
                std::string::npos);

    // enable_thinking=false overrides explicit high effort to low.
    input.enable_thinking = false;
    input.reasoning_effort = "high";
    TEST_ASSERT_MSG(codec->render(input, out, error), error);
    TEST_ASSERT(out.text().find("[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]") !=
                std::string::npos);

    // Consecutive assistant turns where the first has empty content (tool-call-only)
    // must not insert a spurious "\n\n" before the second assistant's text, and
    // each message's content span must match its own text.
    std::vector<ChatMessage> consec = {
        {"user", "Do two things", ""},
        {"assistant", "", ""},
        {"assistant", "Done.", ""},
        {"user", "Thanks", ""},
    };
    consec[1].tool_calls = {{"c1", "bash", nlohmann::ordered_json({{"command", "true"}})}};
    ChatCodecInput consec_in;
    consec_in.messages = &consec;
    consec_in.enable_thinking = true;
    RenderedPrompt consec_out;
    TEST_ASSERT_MSG(codec->render(consec_in, consec_out, error), error);
    TEST_ASSERT(consec_out.text().find("[/INST]Done.") != std::string::npos);
    TEST_ASSERT(consec_out.text().find("[/INST]\n\nDone.") == std::string::npos);
    TEST_ASSERT(!consec_out.messages[1].content.valid());
    TEST_ASSERT(span_text(consec_out, consec_out.messages[2].content) == "Done.");

    // System-only prompt still emits [AVAILABLE_TOOLS] and [MODEL_SETTINGS].
    std::vector<ChatMessage> sys_only = {{"system", "Only rules", ""}};
    ChatCodecInput sys_in;
    sys_in.messages = &sys_only;
    sys_in.tools = &tools;
    sys_in.enable_thinking = true;
    RenderedPrompt sys_out;
    TEST_ASSERT_MSG(codec->render(sys_in, sys_out, error), error);
    TEST_ASSERT(sys_out.text().find("[AVAILABLE_TOOLS]") != std::string::npos);
    TEST_ASSERT(sys_out.text().find("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]") !=
                std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_nemochonk_codec_parses_mistral_tool_calls) {
    auto codec = make_chat_codec("nemochonk");
    TEST_ASSERT(codec != nullptr);
    nlohmann::ordered_json tools = nlohmann::ordered_json::array({
        {{"type", "function"}, {"function", {{"name", "bash"}}}},
        {{"type", "function"}, {"function", {{"name", "read"}}}},
    });
    ToolParseResult result;
    const std::string block =
        "[TOOL_CALLS]bash[ARGS]{\"command\": \"ls -la\"}"
        "[TOOL_CALLS]read[CALL_ID]call_9[ARGS]{\"path\": \"/a b\"}";
    TEST_ASSERT_MSG(codec->parse_tool_calls(block, tools, result), block);
    TEST_ASSERT(result.tool_calls.size() == 2);
    if (result.tool_calls.size() == 2) {
        TEST_ASSERT(result.tool_calls[0].name == "bash");
        TEST_ASSERT(nlohmann::json::parse(result.tool_calls[0].arguments)["command"] == "ls -la");
        TEST_ASSERT(result.tool_calls[1].name == "read");
        TEST_ASSERT(result.tool_calls[1].id == "call_9");
        TEST_ASSERT(nlohmann::json::parse(result.tool_calls[1].arguments)["path"] == "/a b");
    }
    ChatMessage turn;
    TEST_ASSERT(codec->parse_turn("[THINK]plan[/THINK]Do it.[TOOL_CALLS]bash[ARGS]{\"command\": \"pwd\"}",
                                  tools, turn));
    TEST_ASSERT(turn.reasoning_content == "plan");
    TEST_ASSERT(turn.content == "Do it.");
    TEST_ASSERT(turn.tool_calls.size() == 1 && turn.tool_calls[0].name == "bash");
    // Without declared tools, literal [TOOL_CALLS] remains content text.
    ChatMessage no_tool_turn;
    TEST_ASSERT(codec->parse_turn("[THINK]plan[/THINK]Literal [TOOL_CALLS]bash[ARGS]{}",
                                  nlohmann::json::array(), no_tool_turn));
    TEST_ASSERT(no_tool_turn.tool_calls.empty());
    TEST_ASSERT(no_tool_turn.content == "Literal [TOOL_CALLS]bash[ARGS]{}");
    TEST_ASSERT(!codec->parse_turn("[THINK]unclosed", tools, turn));
    TEST_ASSERT(!codec->parse_tool_calls("[TOOL_CALLS]bash[ARGS]{bad json}", tools, result));
    TEST_ASSERT_MSG(codec->parse_tool_calls("[TOOL_CALLS]nope[ARGS]{}", tools, result), "undeclared");
    TEST_ASSERT(result.tool_calls.empty() && result.undeclared_tools.size() == 1 &&
                result.undeclared_tools[0] == "nope");
    // [TOOL_CALLS] is scoped to codecs that declare it in tool_call_openers(),
    // so non-Mistral models do not buffer literal "[TOOL_CALLS]" text.
    size_t pos = std::string::npos;
    TEST_ASSERT(!find_tool_syntax_start("prefix [TOOL_CALLS]bash[ARGS]{}", tools, pos));
    TEST_ASSERT(find_tool_syntax_start("prefix [TOOL_CALLS]bash[ARGS]{}", tools, pos,
                                       codec->tool_call_openers()));
    TEST_ASSERT(pos == 7);
}

TEST_CASE(ServerUnitFixture, test_emitter_nemochonk_think_tags_are_tokens_ignores_literal_close) {
    auto codec = make_chat_codec("nemochonk");
    TEST_ASSERT(codec != nullptr);
    const json tools = json::array({
        {{"type", "function"}, {"function", {{"name", "bash"}}}},
    });
    SseEmitter em(ApiFormat::OPENAI_CHAT, "req-nemo", "nemochonk", 1,
                  tools, nullptr, {}, false, true);
    em.set_chat_codec(codec.get());
    em.set_think_token_markers("[THINK]", "[/THINK]");
    em.set_think_tags_are_tokens(true);
    em.emit_start();
    em.emit_token("<think>", true);
    em.emit_token("Checking literal [/THINK] inside thoughts.", false);
    em.emit_token("</think>\n", true);
    em.emit_token("Running it.", false);
    em.emit_token("[TOOL_CALLS]bash[ARGS]{\"command\":\"echo ok\"}", false);
    em.emit_finish(5, nullptr, 128, true);
    TEST_ASSERT_MSG(em.reasoning_text() == "Checking literal [/THINK] inside thoughts.",
                    em.reasoning_text());
    TEST_ASSERT_MSG(em.accumulated_text() == "Running it.", em.accumulated_text());
    TEST_ASSERT(em.tool_calls().size() == 1 && em.tool_calls()[0].name == "bash");
    TEST_ASSERT(em.finish_reason() == "tool_calls");
}

TEST_CASE(ServerUnitFixture, test_nemochonk_disabled_thinking_keeps_budget_without_truncating_or_breaking_grammar) {
    ServerConfig config;
    config.arch = "nemochonk";
    config.card_chat_codec = "nemochonk";
    config.default_max_tokens = 32768;
    config.hard_limit_reply_budget = 4096;
    config.think_max_tokens = 28672;
    config.effort_tiers = {3584, 14336, 28672, 126976, 126976};

    // 1. reasoning_effort="none", "off", thinking.type="disabled", and
    //    enable_thinking=false keep thinking_enabled=false (so NemochonkCodec
    //    renders low) while arming the budget hook without capping max_output.
    for (const json & body : {
            json{{"reasoning_effort", "none"}},
            json{{"reasoning_effort", "off"}},
            json{{"thinking", {{"type", "disabled"}}}},
            json{{"thinking", {{"type", "disabled"}, {"reply_budget", 0}}}},
            json{{"thinking", {{"type", "disabled"}, {"budget_tokens", 4}}}},
            json{{"chat_template_kwargs", {{"enable_thinking", false}}}},
        }) {
        ParsedRequest req;
        req.max_output = 32;
        req.max_output_from_client = true;
        apply_request_reasoning(body, config, req);
        TEST_ASSERT(!req.thinking_enabled);
        TEST_ASSERT(req.reasoning_effort.empty());
        TEST_ASSERT(req.thinking_opt_in);
        TEST_ASSERT(req.thinking_unbounded_total);
        TEST_ASSERT(req.per_req_phase1_cap == -1);
        TEST_ASSERT(req.per_req_reply_budget == -1);
    }

    // 2. Long max_tokens with disabled thinking is NOT narrowed to low+reply (7,680).
    {
        ParsedRequest req;
        req.max_output = 32768;
        req.max_output_from_client = true;
        apply_request_reasoning(json{{"reasoning_effort", "none"}}, config, req);
        TEST_ASSERT(req.thinking_opt_in);
        TEST_ASSERT(req.thinking_unbounded_total);
        const int reply_budget = luce::common::reply_reserve_within(
            config.hard_limit_reply_budget, req.max_output);
        const int cap = (req.thinking_opt_in && !req.thinking_unbounded_total)
            ? std::min(config.think_max_tokens + reply_budget, req.max_output)
            : req.max_output;
        TEST_ASSERT(cap == 32768);
        TEST_ASSERT(reply_budget == 4096);
    }

    // 3. Conflicting controls: thinking.type="disabled" (even with budget_tokens
    //    / reply_budget) + enable_thinking=true must keep the budget hook active
    //    at high effort and must not resurrect budgets from the disabled object.
    {
        ParsedRequest req;
        req.max_output = 32768;
        req.max_output_from_client = true;
        apply_request_reasoning(
            json{{"reasoning_effort", "off"},
                 {"thinking", {{"type", "disabled"}, {"budget_tokens", 4}, {"reply_budget", 0}}},
                 {"chat_template_kwargs", {{"enable_thinking", true}}}},
            config, req);
        TEST_ASSERT(req.thinking_enabled);
        TEST_ASSERT(req.reasoning_effort == "high");
        TEST_ASSERT(req.thinking_opt_in);
        TEST_ASSERT(!req.thinking_unbounded_total);
        TEST_ASSERT(req.per_req_phase1_cap == config.effort_tiers.high);
        TEST_ASSERT(req.per_req_reply_budget == -1);
    }

    // 3b. OutputConstraint waiting on NemoChonk's [/THINK] control token must
    //     ignore ordinary text spelling "[/THINK]" and engage only on the
    //     control token id.
    {
        std::vector<std::string> pieces = {"<eos>", "a", "[/THINK]", "[/THINK]"};
        auto vocab = luce::common::ConstraintVocab::build(pieces, {0});
        std::string gerr;
        auto matcher = luce::common::gbnf::Matcher::compile("root ::= \"aaaaaa\"", "root", gerr);
        TEST_ASSERT(matcher != nullptr);
        luce::common::OutputConstraint::Options opts;
        opts.wait_for = "[/THINK]";
        opts.wait_for_token = 3;  // control token id (2 is ordinary text)
        luce::common::OutputConstraint constraint(vocab, std::move(matcher), opts);
        TEST_ASSERT(!constraint.engaged());
        constraint.accept(2);  // ordinary text "[/THINK]" inside reasoning
        TEST_ASSERT(!constraint.engaged());
        constraint.accept(3);  // actual [/THINK] control token
        TEST_ASSERT(constraint.engaged());
        for (int i = 0; i < 6; ++i) constraint.accept(1);
        TEST_ASSERT(constraint.complete());
        TEST_ASSERT(!constraint.broken());
    }

    // 4. Custom --chat-template-file preserves enable_thinking=false without
    //    forcing the native codec's compatibility guard.
    {
        ServerConfig custom = config;
        custom.chat_template_src = "{% if enable_thinking %}on{% else %}off{% endif %}";
        ParsedRequest req;
        req.max_output = 32;
        req.max_output_from_client = true;
        apply_request_reasoning(
            json{{"chat_template_kwargs", {{"enable_thinking", false}}}},
            custom, req);
        TEST_ASSERT(!req.thinking_enabled);
        TEST_ASSERT(!req.thinking_opt_in);
        TEST_ASSERT(!req.thinking_unbounded_total);
    }

    // 5. Constrained JSON/grammar generation on NemoChonk starts at [/INST]
    //    (started_in_thinking=false): ThinkingBudget with open_token_ids={[THINK]}
    //    disarms on token 0 so it never injects [/THINK] mid-grammar.
    {
        std::vector<std::string> pieces = {"<eos>", "a", "[THINK]", "[/THINK]"};
        auto vocab = luce::common::ConstraintVocab::build(pieces, {0});
        std::string gerr;
        auto matcher = luce::common::gbnf::Matcher::compile("root ::= \"aaaaaa\"", "root", gerr);
        TEST_ASSERT(matcher != nullptr);
        luce::common::OutputConstraint constraint(vocab, std::move(matcher), {});
        luce::common::BudgetHook hook;
        hook.close_token_ids = {3};
        hook.marker_token_ids = {3};
        hook.open_token_ids = {2};
        hook.hard_limit_remaining = 4;
        luce::common::ThinkingBudget budget(hook, 8);
        std::string out;
        for (int step = 0; step < 8; ++step) {
            std::vector<float> logits = {1.0f, 5.0f, 10.0f, 10.0f};
            TEST_ASSERT(constraint.mask(logits.data(), 4, false) > 0);
            int32_t tok = 0;
            for (int32_t t = 1; t < 4; ++t) if (logits[(size_t)t] > logits[(size_t)tok]) tok = t;
            tok = budget.apply(tok).token;
            constraint.accept(tok);
            if (tok == 0) break;
            out += pieces[(size_t)tok];
        }
        TEST_ASSERT_MSG(out == "aaaaaa", out);
        TEST_ASSERT(!budget.forced_close());
        TEST_ASSERT(constraint.engaged());
        TEST_ASSERT(!constraint.broken());
        TEST_ASSERT(constraint.complete());
    }
}

TEST_CASE(ServerUnitFixture, test_tekken_pre_tokenize_unicode_punctuation) {
    // Arabic word + Arabic comma (U+060C, Po — NOT \p{L}) + Arabic word +
    // Arabic question mark (U+061F, Po — NOT \p{L}).
    // The punctuation must NOT be folded into the preceding Arabic word.
    const std::string arabic = "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7"  // مرحبا
                               "\xd8\x8c"                                  // ، (U+060C)
                               "\xd8\xb9\xd8\xa7\xd9\x84\xd9\x85"          // عالم
                               "\xd8\x9f";                                 // ؟ (U+061F)
    const auto pieces = Tokenizer::pre_tokenize_tekken(arabic, false);
    TEST_ASSERT(pieces.size() == 3);
    if (pieces.size() == 3) {
        TEST_ASSERT(pieces[0] == "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7");
        TEST_ASSERT(pieces[1] == "\xd8\x8c\xd8\xb9\xd8\xa7\xd9\x84\xd9\x85");
        TEST_ASSERT(pieces[2] == "\xd8\x9f");
    }
    // Plain tekken splits digits one per piece; tekken-num3 groups by 3 from the right.
    const auto d_plain = Tokenizer::pre_tokenize_tekken("12345", false);
    TEST_ASSERT(d_plain == std::vector<std::string>({"1", "2", "3", "4", "5"}));
    const auto d_num3 = Tokenizer::pre_tokenize_tekken("12345", true);
    TEST_ASSERT(d_num3 == std::vector<std::string>({"12", "345"}));
}

TEST_CASE(ServerUnitFixture, test_inkling2_codec_and_sse_protocol) {
    auto codec = make_chat_codec("inkling2");
    TEST_ASSERT(codec != nullptr);
    TEST_ASSERT(codec->id() == "inkling2/1");

    nlohmann::ordered_json tools = nlohmann::ordered_json::array({
        {{"type", "function"},
         {"function", {
             {"name", "get_weather"},
             {"description", "Fetch weather"},
             {"parameters", {{"type", "object"}, {"properties", {{"city", {{"type", "string"}}}}}}},
         }}},
    });

    std::vector<ChatMessage> msgs = {
        {"system", "You are helpful.", ""},
        {"user", "Weather in Rome?", ""},
        {"assistant", "", ""},
        {"tool", "{\"temp\":22}", "call_1"},
        {"user", "Thanks!", ""},
    };
    msgs[2].reasoning_content = "Need weather tool.";
    msgs[2].tool_calls = {{"call_1", "get_weather", nlohmann::ordered_json({{"city", "Rome"}})}};

    ChatCodecInput in;
    in.messages = &msgs;
    in.tools = &tools;
    in.enable_thinking = true;
    in.reasoning_effort = "high";
    RenderedPrompt rendered;
    std::string err;
    TEST_ASSERT(codec->render(in, rendered, err));
    const std::string text = rendered.text();
    TEST_ASSERT(text.find("<|message_system|>tool_declare<|content_xml|>") != std::string::npos);
    TEST_ASSERT(text.find("<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>") != std::string::npos);
    TEST_ASSERT(text.find("<|message_model|><|content_thinking|>Need weather tool.<|end_message|>") != std::string::npos);
    TEST_ASSERT(text.find("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Rome\"}}<|end_message|><|content_model_end_sampling|>") != std::string::npos);
    TEST_ASSERT(text.find("<|message_tool|>get_weather<|content_text|>{\"temp\":22}<|end_message|>") != std::string::npos);

    // Non-thinking renders effort 0.
    in.enable_thinking = false;
    RenderedPrompt nothink;
    TEST_ASSERT(codec->render(in, nothink, err));
    TEST_ASSERT(nothink.text().find("Thinking effort level: 0<|end_message|>") != std::string::npos);

    // parse_turn round-trip (thinking + content + tool call).
    const std::string raw_turn =
        "<|message_model|><|content_thinking|>Step 1</think> still thinking<|end_message|>"
        "<|message_model|><|content_text|>Checking now.<|end_message|>"
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Rome\"}}<|end_message|>"
        "<|content_model_end_sampling|>";
    ChatMessage parsed_msg;
    TEST_ASSERT(codec->parse_turn(raw_turn, json::parse(tools.dump()), parsed_msg));
    TEST_ASSERT(parsed_msg.reasoning_content == "Step 1</think> still thinking");
    TEST_ASSERT(parsed_msg.content == "Checking now.");
    TEST_ASSERT(parsed_msg.tool_calls.size() == 1);
    TEST_ASSERT(parsed_msg.tool_calls[0].name == "get_weather");
    TEST_ASSERT(parsed_msg.tool_calls[0].arguments["city"] == "Rome");

    // SseEmitter protocol streaming: thinking with literal "</think>" -> text -> 2 tool calls.
    SseEmitter emitter(ApiFormat::OPENAI_CHAT, "req-ink", "inkling-2-mini", 42,
                       json::parse(tools.dump()), nullptr, {}, false, true);
    emitter.set_chat_codec(codec.get());
    emitter.set_think_tags_are_tokens(true);
    emitter.emit_start();

    const std::vector<std::pair<std::string, std::string>> stream_toks = {
        {"<|message_model|>", "<|message_model|>"},
        {"<|content_thinking|>", "<|content_thinking|>"},
        {"Let's check ", "Let's check "},
        {"</think>", "</think>"},
        {" safely.", " safely."},
        {"<|end_message|>", "<|end_message|>"},
        {"<|message_model|>", "<|message_model|>"},
        {"<|content_text|>", "<|content_text|>"},
        {"Calling tool.", "Calling tool."},
        {"<|end_message|>", "<|end_message|>"},
        {"<|message_model|>", "<|message_model|>"},
        {"get_weather", "get_weather"},
        {"<|content_invoke_tool_json|>", "<|content_invoke_tool_json|>"},
        {"{\"name\":\"get_weather\",\"args\":{\"city\":\"Rome\"}}", "{\"name\":\"get_weather\",\"args\":{\"city\":\"Rome\"}}"},
        {"<|end_message|>", "<|end_message|>"},
        {"<|message_model|>", "<|message_model|>"},
        {"get_weather", "get_weather"},
        {"<|content_invoke_tool_json|>", "<|content_invoke_tool_json|>"},
        {"{\"name\":\"get_weather\",\"args\":{\"city\":\"Milan\"}}", "{\"name\":\"get_weather\",\"args\":{\"city\":\"Milan\"}}"},
        {"<|end_message|>", "<|end_message|>"},
    };
    for (const auto & [raw, piece] : stream_toks) {
        std::string out_text;
        const int r = emitter.consume_inkling_protocol_token(raw, piece, out_text);
        if (r == 1) continue;
        if (r == 2) emitter.emit_token(out_text, false);
        else if (r == 3) emitter.emit_token(out_text, true);
        else emitter.emit_token(piece, false);
    }
    emitter.emit_finish(20, nullptr, 256, true);
    TEST_ASSERT(emitter.reasoning_text() == "Let's check </think> safely.");
    TEST_ASSERT(emitter.accumulated_text() == "Calling tool.");
    TEST_ASSERT(emitter.tool_calls().size() == 2);
    TEST_ASSERT(emitter.tool_calls()[0].name == "get_weather");
    TEST_ASSERT(json::parse(emitter.tool_calls()[0].arguments)["city"] == "Rome");
    TEST_ASSERT(json::parse(emitter.tool_calls()[1].arguments)["city"] == "Milan");
    TEST_ASSERT(emitter.finish_reason() == "tool_calls");
}

TEST_CASE(ServerUnitFixture, test_deepseek_layout_puts_tool_results_in_call_order) {
    // Results that arrive out of call order: DeepSeek renders them in call order, Qwen as given.
    std::vector<ChatMessage> msgs = {
        {"user", "two reads", ""},
        {"assistant", "", ""},
        {"tool", "second", "call_2"},
        {"tool", "first", "call_1"},
    };
    msgs[1].tool_calls = {{"call_1", "read", json::object()}, {"call_2", "read", json::object()}};
    for (const char * name : {"deepseek4", "deepseek4.1"}) {
        const RenderedPrompt prompt = codec_layout(name, msgs);
        TEST_ASSERT_MSG(span_text(prompt, prompt.messages[2].content) == "second", name);
        TEST_ASSERT_MSG(span_text(prompt, prompt.messages[3].content) == "first", name);
        TEST_ASSERT_MSG(prompt.messages[3].turn.begin < prompt.messages[2].turn.begin, name);
    }
    const RenderedPrompt qwen = codec_layout("qwen3.8", msgs);
    TEST_ASSERT(qwen.messages[2].turn.begin < qwen.messages[3].turn.begin);
}

TEST_CASE(ServerUnitFixture, test_hash_prefix_golden_bytes) {
    // Names the disk prefix-cache files and re-validates them on load: SHA-1
    // of [u32 count][i32 ids] little-endian, first 16 bytes. A change orphans
    // every persisted entry. Expected values from Python hashlib.
    const std::vector<int32_t> ids1 = {100, 200, 300};
    const std::vector<int32_t> ids2 = {100, 200, 300, 400};
    const PrefixHash h1 = hash_prefix(ids1.data(), (int)ids1.size());
    const PrefixHash h2 = hash_prefix(ids2.data(), (int)ids2.size());
    TEST_ASSERT(hex_string(h1.data(), 16) == "5ae3fcdd2c1d36ce021871fa1cfd095b");
    TEST_ASSERT(hex_string(h2.data(), 16) == "a81403c24d59afd101d6070ba9714e9c");
    const PrefixHash empty = hash_prefix(nullptr, 0);
    TEST_ASSERT(hex_string(empty.data(), 16) == "9069ca78e7450a285173431b3e52c5c2");
}

// Boundary detection with and without a system message. Qwen-shaped
// synthetic markers: {100,200} = "<im_start>system", {101} = "<im_end>",
// {100} = "<im_start>" as the next-role start.
namespace {
static ChatMarkers make_qwen_boundary_markers_for_test() {
    ChatMarkers markers;
    markers.family = "qwen";
    markers.sys_role_prefix = {100, 200};
    markers.end_msg_seqs = {{101}};
    markers.next_role_starts = {{100}};
    return markers;
}
}  // namespace

TEST_CASE(ServerUnitFixture, test_find_boundaries_qwen_system_first) {
    auto markers = make_qwen_boundary_markers_for_test();
    // <im_start> system ... <im_end> <im_start> user ... <im_end> <im_start> assistant ...
    std::vector<int32_t> ids = {
        100, 200, 10, 11, 101,
        100, 201, 12, 13, 101,
        100, 202, 14,
    };
    auto bounds = find_all_boundaries(ids, markers);
    TEST_ASSERT(bounds.size() == 2);
    TEST_ASSERT(bounds[0] == 6);
    TEST_ASSERT(bounds[1] == 11);
}

TEST_CASE(ServerUnitFixture, test_find_boundaries_qwen_user_first_quoted_system) {
    auto markers = make_qwen_boundary_markers_for_test();
    // User-first prompt whose second message quotes a literal system prefix
    // ({100,200}) in its content. The leading user role must still anchor the
    // boundaries; the quoted prefix is just content.
    std::vector<int32_t> ids = {
        100, 201, 10, 11, 101,
        100, 202, 100, 200, 12, 101,
        100, 201, 14,
    };
    auto bounds = find_all_boundaries(ids, markers);
    TEST_ASSERT(bounds.size() == 2);
    TEST_ASSERT(bounds[0] == 6);
    TEST_ASSERT(bounds[1] == 12);
}

TEST_CASE(ServerUnitFixture, test_find_boundaries_qwen_user_first) {
    auto markers = make_qwen_boundary_markers_for_test();
    // No system message: <im_start> user ... <im_end> <im_start> assistant
    // ... <im_end> <im_start> user ... must still yield the role boundaries
    // instead of an empty list (which disabled the prefix cache entirely).
    std::vector<int32_t> ids = {
        100, 201, 10, 11, 101,
        100, 202, 12, 13, 101,
        100, 201, 14,
    };
    auto bounds = find_all_boundaries(ids, markers);
    TEST_ASSERT(bounds.size() == 2);
    TEST_ASSERT(bounds[0] == 6);
    TEST_ASSERT(bounds[1] == 11);
    TEST_ASSERT(find_all_boundaries(std::vector<int32_t>{}, markers).empty());
}

TEST_CASE(ServerUnitFixture, test_find_boundaries_mistral_with_and_without_system) {
    // Synthetic Mistral 5 / NemoChonk control IDs matching chat_boundaries.cpp:
    // 17=[SYSTEM_PROMPT], 18=[/SYSTEM_PROMPT], 6=[AVAILABLE_TOOLS], 7=[/AVAILABLE_TOOLS],
    // 43=[MODEL_SETTINGS], 44=[/MODEL_SETTINGS], 3=[INST], 4=[/INST], 2=</s>,
    // 8=[TOOL_RESULTS], 9=[/TOOL_RESULTS].
    ChatMarkers m;
    m.family = "mistral";
    m.sys_role_prefix = {17};
    m.end_msg_seqs = {{18}, {4}, {2}, {9}, {7}, {44}};
    m.next_role_starts = {{17}, {3}, {8}, {6}, {43}};
    m.cut_after_end = true;

    // System + tools + settings + user + assistant + tool_results + user.
    const std::vector<int32_t> full = {
        1,                       // 0: <s>
        17, 100, 101, 18,        // 1..4: system -> cut at 5
        6, 102, 7,               // 5..7: tools -> cut at 8
        43, 103, 44,             // 8..10: settings -> cut at 11
        3, 104, 105, 4,          // 11..14: user -> cut at 15
        106, 107, 2,             // 15..17: assistant -> cut at 18
        8, 108, 9,               // 18..20: tool results -> cut at 21
        3, 109, 4,               // 21..23: user -> cut at 24
    };
    TEST_ASSERT(find_all_boundaries(full, m) == std::vector<int>({5, 8, 11, 15, 18, 21, 24}));

    // No system prompt: starts directly at [MODEL_SETTINGS] / [INST].
    const std::vector<int32_t> no_sys = {
        1,                       // 0: <s>
        43, 103, 44,             // 1..3: settings -> cut at 4
        3, 104, 4,               // 4..6: user -> cut at 7
        106, 2,                  // 7..8: assistant -> cut at 9
        3, 109, 4,               // 9..11: user -> cut at 12
    };
    TEST_ASSERT(find_all_boundaries(no_sys, m) == std::vector<int>({4, 7, 9, 12}));
}

TEST_CASE(ServerUnitFixture, test_tool_schema_is_part_of_stable_system_boundary) {
    // Synthetic Qwen-shaped prompt:
    //   <system> TOOL_SCHEMA </system> <user> question </user> <assistant>
    // Marker IDs are intentionally simple; the invariant under test is that
    // the first safe boundary ends after the system/tool block. Its position
    // stays stable while its prefix hash changes with the tools, but not with
    // a user-only suffix change.
    ChatMarkers markers;
    markers.family = "qwen";
    markers.sys_role_prefix = {10, 11};
    markers.end_msg_seqs = {{12}};
    markers.next_role_starts = {{10}};

    const std::vector<int32_t> prompt_a = {
        10, 11, 100, 101, 102, 12, 10, 20, 200, 12, 10, 30,
    };
    const std::vector<int32_t> prompt_new_user = {
        10, 11, 100, 101, 102, 12, 10, 20, 999, 12, 10, 30,
    };
    const std::vector<int32_t> prompt_new_tools = {
        10, 11, 100, 101, 777, 12, 10, 20, 200, 12, 10, 30,
    };

    const auto bounds_a = find_all_boundaries(prompt_a, markers);
    const auto bounds_user = find_all_boundaries(prompt_new_user, markers);
    const auto bounds_tools = find_all_boundaries(prompt_new_tools, markers);
    TEST_ASSERT(bounds_a.size() == 2);
    TEST_ASSERT(bounds_user == bounds_a);
    TEST_ASSERT(bounds_tools == bounds_a);

    const int system_end = bounds_a.front();
    TEST_ASSERT(system_end == 7);
    TEST_ASSERT(hash_prefix(prompt_a.data(), system_end) ==
                hash_prefix(prompt_new_user.data(), system_end));
    TEST_ASSERT(hash_prefix(prompt_a.data(), system_end) !=
                hash_prefix(prompt_new_tools.data(), system_end));
}

TEST_CASE(ServerUnitFixture, test_find_boundaries_stray_end_msg_does_not_truncate) {
    // A lone end-of-message marker embedded in message content (file dumps,
    // terminal output, model-echoed chatml) must not truncate the boundary
    // walk. Before the fix, the first stray \n with no role start within 5
    // tokens cut the scan off, hiding every real boundary after it and pinning
    // the inline-snapshot deepen target at the already-restored prefix length.
    //
    // Layout (qwen-shaped synthetic markers):
    //   10=<|im_start|>  11="system"  12=<|im_end|>
    //   idx: 0:10 1:11 2:100 3:12 4:10 5:20 6:200 7:12(stray) 8:600 9:601
    //         10:602 11:603 12:604 13:12 14:10 15:30 16:300 17:12 18:10 19:40 20:400
    // The stray 12 at idx 7 has five content tokens before the next real <|im_end|>
    // (idx 13), so its 5-token window holds no <|im_start|>.
    ChatMarkers markers;
    markers.family = "qwen";
    markers.sys_role_prefix = {10, 11};
    markers.end_msg_seqs = {{12}};
    markers.next_role_starts = {{10}};

    const std::vector<int32_t> prompt = {
        10, 11, 100, 12, 10, 20, 200,
        12,             // stray <|im_end|> in user content
        600, 601, 602, 603, 604,
        12,             // real end of the user message
        10, 30, 300, 12, 10, 40, 400,
    };

    const auto bounds = find_all_boundaries(prompt, markers);
    // Real boundaries after the stray (assistant start = 15, final user start =
    // 19) must be found; the stable system head (5) is unchanged.
    TEST_ASSERT(bounds == (std::vector<int>{5, 15, 19}));
    TEST_ASSERT(bounds.front() == 5);
}

TEST_CASE(ServerUnitFixture, test_inline_snapshot_boundary_advances_past_restore) {
    const std::vector<int> boundaries = {100, 240, 380, 520};
    // The last boundary, the end of the last message: a person's follow-up
    // and an agent's next step after its tool results both extend it.
    TEST_ASSERT(select_inline_snapshot_boundary(boundaries) == 520);
    TEST_ASSERT(select_inline_snapshot_boundary(boundaries, 380) == 520);
    // Do not reserve a snapshot when the restore already covers that point.
    TEST_ASSERT(select_inline_snapshot_boundary(boundaries, 520) == 0);
    TEST_ASSERT(select_inline_snapshot_boundary(boundaries, 600) == 0);
    TEST_ASSERT(select_inline_snapshot_boundary({}, 0) == 0);
    TEST_ASSERT(select_inline_snapshot_boundary({100}, 0) == 100);
}

// Families with a trailing role marker can snapshot through the tool results.
// Gemma instead continues the open model turn; its continuation is tested below.
TEST_CASE(ServerUnitFixture, test_tool_result_prompt_prefix_survives_next_agent_turn) {
    struct Family { const char * renderer; const char * marker; };
    const Family families[] = {
        {"qwen3.6", "<|im_start|>"},
        {"deepseek4", "<｜Assistant｜>"},
        {"deepseek4.1", "<｜Assistant｜>"},
        {"laguna", "<assistant>"},
    };
    std::vector<ChatMessage> turn = {
        {"system", "You are a coding agent."},
        {"user", "Read main.cpp and fix the bug."},
        {"assistant", "<tool_call>read main.cpp</tool_call>"},
        {"tool", "int main() { return 1; }", "call_1"},
        {"tool", "second parallel result", "call_2"},
    };
    std::vector<ChatMessage> next = turn;
    next.push_back({"assistant", "<tool_call>edit main.cpp</tool_call>"});
    next.push_back({"tool", "edited", "call_3"});
    for (const bool thinking : {false, true}) {
        for (const auto & family : families) {
            const std::string now = render_with(family.renderer, turn, true, thinking);
            const std::string later = render_with(family.renderer, next, true, thinking);
            const size_t marker = now.rfind(family.marker);
            TEST_ASSERT(marker != std::string::npos);
            const size_t cut = marker + std::strlen(family.marker);
            // The cut covers both tool results and stops before the
            // generation prompt's role text.
            TEST_ASSERT(now.substr(0, cut).find("second parallel result") !=
                        std::string::npos);
            TEST_ASSERT_MSG(later.compare(0, cut, now, 0, cut) == 0,
                            now.substr(0, cut));
        }
    }
}

// Qwen saves only at prefill chunk starts past the restore point. Cuts it
// cannot reach are skipped: a short system/tools head is not pinned (it would
// never be saved and the cache would never deepen), and the next reachable
// boundary is taken instead.
TEST_CASE(ServerUnitFixture, test_spaced_restore_points) {
    const std::vector<int> b = {300, 900, 1500, 2600, 2700, 5000, 5100};
    TEST_ASSERT((spaced_restore_points(b, 2048) == std::vector<int>{300, 2600, 5000}));
    TEST_ASSERT(spaced_restore_points(b, 0) == b);
    // Prefix-stable: a shorter prompt keeps the longer prompt's points up to its end.
    TEST_ASSERT((spaced_restore_points({300, 900, 1500, 2600}, 2048) == std::vector<int>{300, 2600}));

    // A capture is the end of the last message, the point the next turn
    // extends; with spacing, a cut short of it moves down to a spaced point,
    // and none is reserved when that adds no prefix.
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(4, tokenizer);
    const std::vector<int32_t> prompt = {1, 100, 3, 101, 4, 102, 3};
    const std::vector<int> boundaries = find_all_boundaries(prompt, cache.chat_markers());
    TEST_ASSERT(boundaries.size() >= 3);
    const int head = boundaries.front();
    auto plain = cache.reserve_inline_snap(prompt);
    TEST_ASSERT(plain.active() && plain.target_cut() == boundaries.back());
    plain.cancel();
    // A spacing wider than the whole prompt still keeps the last message's end.
    auto last = cache.reserve_inline_snap(prompt, 0, false, 0, -1, {}, 0, /*restore_point_spacing=*/64);
    TEST_ASSERT(last.active() && last.target_cut() == boundaries.back());
    last.cancel();
    // A pinned cut in the middle moves down to the head, the only spaced point.
    auto moved = cache.reserve_inline_snap(prompt, 0, false, /*forced_cut=*/boundaries[1], -1, {}, 0, 64);
    TEST_ASSERT(moved.active() && moved.target_cut() == head);
    moved.cancel();
    auto none = cache.reserve_inline_snap(prompt, boundaries.back(), false, 0, -1, {}, 0, 64);
    TEST_ASSERT(!none.active());
}

// first_point chains captures from the first spaced restore point, so a
// prefill stop keeps the deepest landed checkpoint (nemochonk fix).
TEST_CASE(ServerUnitFixture, test_prefix_cache_first_point_targets_first_spaced_point) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(4, tokenizer);
    const std::vector<int32_t> prompt = {1, 100, 3, 101, 4, 102, 3};
    const std::vector<int> boundaries = find_all_boundaries(prompt, cache.chat_markers());
    TEST_ASSERT(boundaries.size() >= 3);
    auto first = cache.reserve_inline_snap(prompt, 0, false, 0, -1, {}, 0, 2, false, -1, nullptr, true, false, true);
    TEST_ASSERT(first.active());
    TEST_ASSERT(first.target_cut() == boundaries.front());
    first.cancel();
    auto next = cache.reserve_inline_snap(prompt, boundaries.front(), false, 0, -1, {}, 0, 2, false, -1, nullptr, true, false, true);
    TEST_ASSERT(next.active());
    TEST_ASSERT(next.target_cut() > boundaries.front());
    next.cancel();
    unlink(path.c_str());
}

// first_point skips a spaced point below the capture floor instead of
// reserving it and being rejected.
TEST_CASE(ServerUnitFixture, test_prefix_cache_first_point_skips_below_floor) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(4, tokenizer);
    cache.set_min_capture_tokens(512);
    std::vector<int32_t> prompt = {1, 100, 3};
    prompt.insert(prompt.end(), 600, 101);
    prompt.push_back(4);
    prompt.insert(prompt.end(), 600, 101);
    prompt.push_back(3);
    const std::vector<int> boundaries = find_all_boundaries(prompt, cache.chat_markers());
    TEST_ASSERT(boundaries.size() >= 2);
    TEST_ASSERT(boundaries.front() < 512);
    auto r = cache.reserve_inline_snap(prompt, 0, false, 0, -1, {}, 0, 2, false, -1, nullptr, true, false, true);
    TEST_ASSERT(r.active());
    TEST_ASSERT(r.target_cut() >= 512);
    r.cancel();
    unlink(path.c_str());
}

// first_point must not override an explicit forced cut.
TEST_CASE(ServerUnitFixture, test_prefix_cache_first_point_preserves_forced_cut) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(4, tokenizer);
    const std::vector<int32_t> prompt = {1, 100, 3, 101, 4, 102, 3};
    const std::vector<int> boundaries = find_all_boundaries(prompt, cache.chat_markers());
    TEST_ASSERT(boundaries.size() >= 3);
    auto r = cache.reserve_inline_snap(prompt, 0, false, boundaries[1], -1, {}, 0, 2, false, -1, nullptr, true, false, true);
    TEST_ASSERT(r.active());
    TEST_ASSERT(r.target_cut() == boundaries[1]);
    r.cancel();
    unlink(path.c_str());
}

// Concurrent requests each capture their own prefix at once: a capture in
// flight holds its slot and bytes, and the same prefix is not captured twice.
TEST_CASE(ServerUnitFixture, test_inline_captures_in_flight_hold_their_slots) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(2, tokenizer, /*max_resident_bytes=*/1000);
    const std::vector<int32_t> a = {1, 100, 3, 101, 4};
    const std::vector<int32_t> b = {1, 200, 3, 201, 4};
    const std::vector<int32_t> c = {1, 300, 3, 301, 4};
    const auto bytes = [](int) { return (size_t)400; };
    auto first = cache.reserve_inline_snap(a, 0, false, 0, -1, bytes);
    auto twin = cache.reserve_inline_snap(a, 0, false, 0, -1, bytes);
    auto second = cache.reserve_inline_snap(b, 0, false, 0, -1, bytes);
    TEST_ASSERT(first.active() && !twin.active() && second.active());
    TEST_ASSERT(first.slot() != second.slot());
    // Both slots are held, and a third capture would not fit the budget anyway.
    auto third = cache.reserve_inline_snap(c, 0, false, 0, -1, bytes);
    TEST_ASSERT(!third.active());
    TEST_ASSERT(second.commit(b, 400));
    TEST_ASSERT(first.commit(a, 400));
    TEST_ASSERT(cache.lookup_candidate({1, 100, 3, 101, 4, 9}, 5).second > 0);
    TEST_ASSERT(cache.lookup_candidate({1, 200, 3, 201, 4, 9}, 5).second > 0);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_inline_snapshot_skips_unreachable_cuts) {
    const std::vector<int> boundaries = {266, 700, 1300, 1800};
    TEST_ASSERT(select_inline_snapshot_boundary(
                    boundaries, 0, true, /*reachable_from=*/512) == 1800);
    // A reachable head is still pinned first.
    TEST_ASSERT(select_inline_snapshot_boundary(
                    boundaries, 0, true, 1) == 266);
    // Nothing reachable yet: no reservation, prefill stays cold.
    TEST_ASSERT(select_inline_snapshot_boundary(
                    {100, 300}, 0, true, 512) == 0);
    // Restored at 1024 with 512-token chunks: 1300 lies in the first chunk.
    TEST_ASSERT(select_inline_snapshot_boundary(
                    {266, 1300}, 1024, false, 1024 + 512) == 0);
    TEST_ASSERT(select_inline_snapshot_boundary(
                    boundaries, 1024, false, 1024 + 512) == 1800);
    // A PPP pin the backend cannot save is not forced.
    TEST_ASSERT(!should_force_inline_snapshot_boundary(
                    boundaries, 2000, 0, true, 266, 512));
    TEST_ASSERT(should_force_inline_snapshot_boundary(
                    boundaries, 2000, 0, true, 700, 512));

    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(4, tokenizer);
    // Boundaries at 2, 4 and 6; the backend can save from position 3 on.
    const std::vector<int32_t> prompt = {1, 100, 3, 101, 4, 102, 3};
    auto capture = cache.reserve_inline_snap(
        prompt, 0, /*prefer_tools_boundary=*/true, /*forced_cut=*/2, -1, {},
        /*reachable_from=*/3);
    TEST_ASSERT(capture.active());
    TEST_ASSERT(capture.target_cut() > 2);
    capture.cancel();

    // An agent-turn replay saves at the end of its prefill, which any backend
    // can do, so it reserves without a reachability floor even when it is
    // shorter than one chunk.
    auto replay = cache.reserve_inline_snap(
        prompt, /*restored_prefix_len=*/5, false,
        /*forced_cut=*/(int) prompt.size(), /*restore_source_slot=*/-1);
    TEST_ASSERT(replay.active());
    TEST_ASSERT(replay.target_cut() == (int) prompt.size());
    replay.cancel();
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_inline_snapshot_prefers_tools_boundary_until_restored) {
    const std::vector<int> boundaries = {100, 240, 380, 520};
    // Cold tool-heavy: pin system+tools head (first marker), not deepen cut.
    TEST_ASSERT(select_inline_snapshot_boundary(boundaries, 0, true) == 100);
    // After tools head is restored, deepen to the end of the last message.
    TEST_ASSERT(select_inline_snapshot_boundary(boundaries, 100, true) == 520);
    TEST_ASSERT(select_inline_snapshot_boundary(boundaries, 520, true) == 0);
    TEST_ASSERT(select_inline_snapshot_boundary({100}, 0, true) == 100);
    TEST_ASSERT(select_inline_snapshot_boundary({100}, 100, true) == 0);
}

TEST_CASE(ServerUnitFixture, test_forced_tools_pin_yields_to_deepen_after_restore) {
    const std::vector<int> boundaries = {100, 240, 380, 520};

    // Cold request: the PPP cut pins the tools/identity head.
    TEST_ASSERT(should_force_inline_snapshot_boundary(
        boundaries, 600, 0, true, 110));

    // Once the tools boundary is restored, normal selection must deepen to a
    // later conversation boundary instead of forcing the nearby pin again.
    TEST_ASSERT(!should_force_inline_snapshot_boundary(
        boundaries, 600, 100, true, 110));
    TEST_ASSERT(select_inline_snapshot_boundary(boundaries, 100, true) == 520);

    // Without tools preference, a still-unrestored forced cut retains its
    // original behavior.
    TEST_ASSERT(should_force_inline_snapshot_boundary(
        boundaries, 600, 100, false, 110));
    TEST_ASSERT(!should_force_inline_snapshot_boundary(
        boundaries, 600, 110, false, 110));
    TEST_ASSERT(!should_force_inline_snapshot_boundary(
        boundaries, 100, 0, false, 110));
}

TEST_CASE(ServerUnitFixture, test_shared_prefix_mode_and_head_preference) {
    SharedPrefixMode mode = SharedPrefixMode::off;
    TEST_ASSERT(parse_shared_prefix_mode("auto", mode) && mode == SharedPrefixMode::learn);
    TEST_ASSERT(parse_shared_prefix_mode("freeze", mode) && mode == SharedPrefixMode::freeze);
    TEST_ASSERT(parse_shared_prefix_mode("off", mode) && mode == SharedPrefixMode::off);
    TEST_ASSERT(!parse_shared_prefix_mode("maybe", mode));
    TEST_ASSERT(std::string(shared_prefix_mode_name(SharedPrefixMode::learn)) == "auto");

    const SharedPrefixes on(SharedPrefixMode::learn, {}, 4);
    const SharedPrefixes off(SharedPrefixMode::off, {}, 4);
    // With tools, or with a prefix before the first user turn of at least
    // min_tokens; never when off.
    TEST_ASSERT(on.prefers_head({2, 9}, true));
    TEST_ASSERT(on.prefers_head({4, 9}, false));
    TEST_ASSERT(!on.prefers_head({3, 9}, false));
    TEST_ASSERT(!on.prefers_head({}, false));
    TEST_ASSERT(!off.prefers_head({4, 9}, true));
}

// The cut is where a prompt agrees with a recent prefix region: at the
// deepest chat boundary inside the agreement when it is far enough in, else
// mid-message, backed off to the end of the last line.
TEST_CASE(ServerUnitFixture, test_shared_prefix_cut_against_the_ring) {
    std::vector<bool> newline(100, false);
    newline[10] = true;  // token 10 ends a line
    SharedPrefixes shared(SharedPrefixMode::learn, newline, 4, 2);
    const std::vector<int32_t> a = {1, 2, 3, 10, 4, 5, 6, 7, 50, 51};
    TEST_ASSERT(shared.cut(a, {8}) == 0);  // empty ring
    shared.remember(a, {8});                // region a[0, 8)
    TEST_ASSERT(shared.ring().size() == 1 && shared.ring()[0].size() == 8);

    // Agrees for 7 tokens, no boundary inside: back off past the newline.
    const std::vector<int32_t> b = {1, 2, 3, 10, 4, 5, 6, 9, 60};
    TEST_ASSERT(shared.cut(b, {8}) == 4);
    // A boundary inside the agreement, at least min_tokens in, wins.
    TEST_ASSERT(shared.cut(b, {5, 8}) == 5);
    // No newline at or past min_tokens: the raw agreement.
    const std::vector<int32_t> c = {1, 2, 3, 11, 4, 5, 6, 9};
    SharedPrefixes plain(SharedPrefixMode::learn, newline, 4, 2);
    plain.remember({1, 2, 3, 11, 4, 5, 6, 7}, {});
    TEST_ASSERT(plain.cut(c, {}) == 7);
    // Agreeing on less than min_tokens is no cut.
    TEST_ASSERT(shared.cut({1, 2, 3, 99}, {}) == 0);

    // The ring keeps the newest regions; freeze learns nothing; off cuts nothing.
    shared.remember({7, 7, 7, 7, 7}, {});
    shared.remember({8, 8, 8, 8, 8}, {});
    TEST_ASSERT(shared.ring().size() == 2 && shared.ring()[0][0] == 7);
    SharedPrefixes frozen(SharedPrefixMode::freeze, newline, 4, 2);
    frozen.set_ring({{1, 2, 3, 10, 4, 5, 6, 7}});
    frozen.remember(a, {8});
    TEST_ASSERT(frozen.ring().size() == 1);
    TEST_ASSERT(frozen.cut(b, {8}) == 4);
    SharedPrefixes none(SharedPrefixMode::off, newline, 4, 2);
    none.set_ring({{1, 2, 3, 10, 4, 5, 6, 7}});
    TEST_ASSERT(none.cut(b, {8}) == 0);
}

TEST_CASE(ServerUnitFixture, test_agent_turn_cache_defaults_on_where_it_can_run) {
    const std::optional<bool> unset;
    // No flag: on for one sequence with prefix slots, quietly off elsewhere.
    auto choice = resolve_agent_turn_cache(unset, true, 32);
    TEST_ASSERT(choice.enabled && !choice.error);
    choice = resolve_agent_turn_cache(unset, false, 32);
    TEST_ASSERT(!choice.enabled && !choice.error);
    choice = resolve_agent_turn_cache(unset, true, 0);
    TEST_ASSERT(!choice.enabled && !choice.error);

    // --no-agent-turn-cache turns it off and never fails a launch.
    choice = resolve_agent_turn_cache(false, true, 32);
    TEST_ASSERT(!choice.enabled && !choice.error);
    choice = resolve_agent_turn_cache(false, false, 0);
    TEST_ASSERT(!choice.enabled && !choice.error);

    // --agent-turn-cache still refuses a launch that cannot honour it.
    choice = resolve_agent_turn_cache(true, true, 32);
    TEST_ASSERT(choice.enabled && !choice.error);
    choice = resolve_agent_turn_cache(true, false, 32);
    TEST_ASSERT(!choice.enabled && choice.error &&
                std::strstr(choice.error, "--max-concurrency"));
    choice = resolve_agent_turn_cache(true, true, 0);
    TEST_ASSERT(!choice.enabled && choice.error &&
                std::strstr(choice.error, "prefix cache"));
}

TEST_CASE(ServerUnitFixture, test_ppp_tool_prefix_source_ignores_pflash_view) {
    // A 600-token system/tools turn closed by im_end (50) + '\n' (10), then
    // the next turn's role start (40): the head boundary follows it.
    std::vector<int32_t> raw = {40, 1, 10};
    raw.insert(raw.end(), 600, 7);
    const int content_end = (int) raw.size();
    raw.insert(raw.end(), {50, 10, 40});
    const int boundary = (int) raw.size();
    raw.insert(raw.end(), {2, 10, 9, 9, 9});
    const std::vector<int> boundaries = {boundary};
    // A PFlash view that kept the system content but not its closer.
    std::vector<int32_t> view(raw.begin(), raw.begin() + content_end);
    view.insert(view.end(), raw.begin() + content_end + 2, raw.end());

    TEST_ASSERT(&ppp_tool_prefix_source(true, raw, view) == &raw);
    TEST_ASSERT(&ppp_tool_prefix_source(false, raw, view) == &view);

    // Learning the view pins the next uncompressed request mid-message, at
    // the view's divergence point ...
    std::vector<std::vector<int32_t>> ring = {view};
    TEST_ASSERT(PinFriendlyPrompt::annotate_pin_end(
        raw, boundaries, ring, /*window=*/8, /*min=*/512) == content_end);
    // ... learning what the client sent pins it at the head boundary.
    ring = {ppp_tool_prefix_source(true, raw, view)};
    TEST_ASSERT(PinFriendlyPrompt::annotate_pin_end(
        raw, boundaries, ring, /*window=*/8, /*min=*/512) == boundary);
}

// ── Pin-Friendly Prompt Processor (PPP) ─────────────────────────────────

TEST_CASE(ServerUnitFixture, test_ppp_lcp_and_safe_boundary) {
    const std::vector<int32_t> a = {1, 2, 3, 4, 5, 6};
    const std::vector<int32_t> b = {1, 2, 3, 9, 9};
    TEST_ASSERT(PinFriendlyPrompt::longest_common_prefix_len(a, b) == 3);
    TEST_ASSERT(PinFriendlyPrompt::longest_common_prefix_len(a, a) == 6);
    TEST_ASSERT(PinFriendlyPrompt::longest_common_prefix_len(a, {}) == 0);

    const std::vector<int> boundaries = {100, 240, 380};
    TEST_ASSERT(PinFriendlyPrompt::safe_boundary_cut(250, boundaries) == 240);
    TEST_ASSERT(PinFriendlyPrompt::safe_boundary_cut(50, boundaries) == 0);
    TEST_ASSERT(PinFriendlyPrompt::safe_boundary_cut(380, boundaries) == 380);
}

TEST_CASE(ServerUnitFixture, test_ppp_choose_pin_end_prefers_boundary_then_mid) {
    const std::vector<int> boundaries = {100, 200};
    // LCP past a boundary → pin at that boundary.
    TEST_ASSERT(PinFriendlyPrompt::choose_pin_end(150, boundaries, 50) == 100);
    // LCP past first boundary but short of second → still prefer boundary.
    TEST_ASSERT(PinFriendlyPrompt::choose_pin_end(175, boundaries, 50) == 100);
    // No boundary ≤ LCP → mid-message cut (tools-before-system layout).
    TEST_ASSERT(PinFriendlyPrompt::choose_pin_end(80, boundaries, 50) == 80);
    TEST_ASSERT(PinFriendlyPrompt::choose_pin_end(40, boundaries, 50) == 0);
}

TEST_CASE(ServerUnitFixture, test_ppp_annotate_against_recent_ring) {
    // Shared tools+identity head, divergent session clock in the tail of the
    // first turn (before any chat boundary at 200).
    std::vector<int32_t> day1(180, 7);
    day1.push_back(111);  // date token
    day1.insert(day1.end(), {8, 8, 8});  // past boundary material
    std::vector<int32_t> day2(180, 7);
    day2.push_back(222);
    day2.insert(day2.end(), {8, 8, 8});

    std::vector<std::vector<int32_t>> ring = {day1};
    const std::vector<int> boundaries = {200};
    const int pin = PinFriendlyPrompt::annotate_pin_end(
        day2, boundaries, ring, /*window=*/4, /*min=*/50);
    TEST_ASSERT(pin == 180);  // mid-message LCP before date drift
}

TEST_CASE(ServerUnitFixture, test_ppp_diff_split_finds_middle_hunk) {
    const std::vector<int32_t> a = {1, 2, 3, 100, 4, 5};
    const std::vector<int32_t> b = {1, 2, 3, 999, 4, 5};
    const auto split = PinFriendlyPrompt::diff_split(a, b);
    TEST_ASSERT(split.prefix_len == 3);
    TEST_ASSERT(split.suffix_len == 2);
    TEST_ASSERT(split.middle_begin == 3);
    TEST_ASSERT(split.middle_end == 4);
}

TEST_CASE(ServerUnitFixture, test_ppp_diff_rewrite_moves_volatile_after_stable) {
    // Head: [stable…][TIME][stable_tail…][im_end]  →  [stable…][stable_tail…][TIME][im_end]
    std::vector<int32_t> day1 = {7, 7, 7, 7, 111, 8, 8, 50};  // 50 = im_end
    std::vector<int32_t> day2 = {7, 7, 7, 7, 222, 8, 8, 50};
    // Transcript after first boundary.
    day2.insert(day2.end(), {9, 9});

    ChatMarkers markers;
    markers.family = "test";
    markers.end_msg_seqs = {{50}};

    std::vector<std::vector<int32_t>> ring = {day1};
    // Chat boundaries sit after the next role-start; DiffPin must still cut
    // the rewrite head at the first im_end (index 8), not at boundaries.front().
    const std::vector<int> boundaries = {10};
    auto rw = PinFriendlyPrompt::diff_make_pin_friendly(
        day2, boundaries, ring, markers,
        /*window=*/4, /*min_pin=*/4, /*max_ephemeral=*/16);
    TEST_ASSERT(rw.rewritten);
    TEST_ASSERT(rw.prefix_len == 4);
    TEST_ASSERT(rw.suffix_len == 2);  // {8,8} after peeling im_end trailer
    TEST_ASSERT(rw.middle_len == 1);
    // pin covers stable prefix+suffix; volatile then im_end follow.
    TEST_ASSERT(rw.pin_end == 6);
    // [7,7,7,7][8,8][222][50][9,9]
    TEST_ASSERT(rw.tokens.size() == day2.size());
    TEST_ASSERT((rw.tokens[0] == 7 && rw.tokens[3] == 7));
    TEST_ASSERT(rw.tokens[4] == 8 && rw.tokens[5] == 8);
    TEST_ASSERT(rw.tokens[6] == 222);
    TEST_ASSERT(rw.tokens[7] == 50);
    TEST_ASSERT(rw.tokens[8] == 9);
}

TEST_CASE(ServerUnitFixture, test_ppp_diff_rewrite_noop_without_boundaries) {
    std::vector<int32_t> day1 = {7, 7, 7, 7, 111, 8, 8, 50};
    std::vector<int32_t> day2 = {7, 7, 7, 7, 222, 8, 8, 50, 9, 9};
    ChatMarkers markers;
    markers.end_msg_seqs = {{50}};
    std::vector<std::vector<int32_t>> ring = {day1};
    auto rw = PinFriendlyPrompt::diff_make_pin_friendly(
        day2, /*boundaries=*/{}, ring, markers,
        /*window=*/4, /*min_pin=*/4, /*max_ephemeral=*/16);
    TEST_ASSERT(!rw.rewritten);
    TEST_ASSERT(rw.tokens == day2);
}

TEST_CASE(ServerUnitFixture, test_ppp_diff_rewrite_stops_before_next_role) {
    // Realistic boundary: after user role-start (token 90), past im_end (50).
    // Volatile middle must not float into the user turn.
    std::vector<int32_t> day1 = {7, 7, 7, 7, 111, 8, 8, 50};
    std::vector<int32_t> day2 = {7, 7, 7, 7, 222, 8, 8, 50, 90, 91, 92};
    ChatMarkers markers;
    markers.end_msg_seqs = {{50}};
    std::vector<std::vector<int32_t>> ring = {day1};
    const std::vector<int> boundaries = {11};  // after user role start
    auto rw = PinFriendlyPrompt::diff_make_pin_friendly(
        day2, boundaries, ring, markers,
        /*window=*/4, /*min_pin=*/4, /*max_ephemeral=*/16);
    TEST_ASSERT(rw.rewritten);
    TEST_ASSERT(rw.tokens.size() == day2.size());
    // Head rewritten; user role tokens untouched at the end.
    TEST_ASSERT(rw.tokens[rw.tokens.size() - 3] == 90);
    TEST_ASSERT(rw.tokens[rw.tokens.size() - 2] == 91);
    TEST_ASSERT(rw.tokens[rw.tokens.size() - 1] == 92);
    TEST_ASSERT(rw.tokens[6] == 222);
    TEST_ASSERT(rw.tokens[7] == 50);
}

TEST_CASE(ServerUnitFixture, test_ppp_tools_system_head_end) {
    ChatMarkers markers;
    markers.end_msg_seqs = {{50}, {51, 52}};
    std::vector<int32_t> ids = {1, 2, 50, 90, 91};
    TEST_ASSERT(PinFriendlyPrompt::tools_system_head_end(ids, markers) == 3);
    ids = {1, 2, 51, 52, 90};
    TEST_ASSERT(PinFriendlyPrompt::tools_system_head_end(ids, markers) == 4);
    TEST_ASSERT(PinFriendlyPrompt::tools_system_head_end({1, 2, 3}, markers) == 0);
}

TEST_CASE(ServerUnitFixture, test_ppp_split_and_rearrange_ephemeral_tail) {
    const std::string system =
        "You are Hermes.\n\n"
        "Conversation started: Thursday, July 30, 2026 03:59 PM\n"
        "Model: qwen\n";
    auto [stable, ephemeral] =
        PinFriendlyPrompt::split_ephemeral_system_tail(system);
    TEST_ASSERT(stable == "You are Hermes.");
    TEST_ASSERT(ephemeral.find("Conversation started:") == 0);

    std::vector<ChatMessage> messages = {
        {"system", system, ""},
        {"user", "hi", ""},
    };
    auto off = PinFriendlyPrompt::rearrange(messages, false);
    TEST_ASSERT(!off.rearranged);
    TEST_ASSERT(off.messages.size() == 2);

    auto on = PinFriendlyPrompt::rearrange(messages, true);
    TEST_ASSERT(on.rearranged);
    TEST_ASSERT(on.messages.size() == 3);
    TEST_ASSERT(on.messages[0].role == "system");
    TEST_ASSERT(on.messages[0].content == "You are Hermes.");
    TEST_ASSERT(on.messages[1].role == "system");
    TEST_ASSERT(on.messages[1].content.find("Conversation started:") == 0);
    TEST_ASSERT(on.messages[2].role == "user");
}

TEST_CASE(ServerUnitFixture, test_evict_chain_keeps_ancestors) {
    // Oldest-first chain: [s] < [s,a] < [s,a,b]. [s,a] sits between the head
    // and the newest turn, kept only for an edit of the last message: it goes
    // first. Then the leaf, and the shared head last.
    std::vector<std::vector<int32_t>> ids = {{9}, {9, 1}, {9, 1, 2}};
    TEST_ASSERT(select_inline_evict_victim(ids) == 1);
    ids = {{9}, {9, 1, 2}};
    TEST_ASSERT(select_inline_evict_victim(ids) == 1);
    // A protected turn in between stays; the leaf goes.
    ids = {{9}, {9, 1}, {9, 1, 2}};
    std::vector<bool> protect = {false, true, false};
    TEST_ASSERT(select_inline_evict_victim(ids, &protect) == 2);
}

TEST_CASE(ServerUnitFixture, test_evict_unrelated_falls_back_to_lru) {
    // No prefix relation: all are leaves, so evict the oldest (index 0).
    std::vector<std::vector<int32_t>> ids = {{1, 1}, {2, 2}, {3, 3}};
    TEST_ASSERT(select_inline_evict_victim(ids) == 0);
}

TEST_CASE(ServerUnitFixture, test_evict_skips_protected_leaf) {
    // Two unrelated leaves; oldest is protected → evict next unprotected leaf.
    std::vector<std::vector<int32_t>> ids = {{1, 1}, {2, 2}, {3, 3}};
    std::vector<bool> protect = {true, false, false};
    TEST_ASSERT(select_inline_evict_victim(ids, &protect) == 1);
}

TEST_CASE(ServerUnitFixture, test_evict_all_protected_falls_back) {
    std::vector<std::vector<int32_t>> ids = {{1, 1}, {2, 2}};
    std::vector<bool> protect = {true, true};
    TEST_ASSERT(select_inline_evict_victim(ids, &protect) == 0);
}

// ── Restore-source-aware eviction (prefix-cache slide) ─────────────────

// (a) Linear chain at capacity: the new snapshot must land in a different
// slot than the restore source, so the restore point can slide forward past
// the deepest slot.
TEST_CASE(ServerUnitFixture, test_slide_evicts_ancestor_not_restore_source) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(4, tokenizer);
    TEST_ASSERT(!cache.disabled());

    // Linear chain: each prompt strictly extends the previous one.
    std::vector<int32_t> p1 = {1, 100, 4, 101};
    std::vector<int32_t> p2 = p1;
    p2.insert(p2.end(), {3, 102});
    std::vector<int32_t> p3 = p2;
    p3.insert(p3.end(), {4, 103});
    std::vector<int32_t> p4 = p3;
    p4.insert(p4.end(), {3, 104});

    auto fill = [&](const std::vector<int32_t> & p) {
        auto prepared = cache.reserve_inline_snap(
            p, 0, false, (int) p.size());
        TEST_ASSERT(prepared.active());
        TEST_ASSERT(prepared.target_cut() == (int) p.size());
        const int slot = prepared.slot();
        TEST_ASSERT(prepared.commit(p));
        return slot;
    };
    const int s1 = fill(p1);
    const int s2 = fill(p2);
    const int s3 = fill(p3);
    const int s4 = fill(p4);
    TEST_ASSERT(s1 != s2 && s2 != s3 && s3 != s4 && s4 != s1);
    TEST_ASSERT(s4 == 3);  // deepest slot, like the BUG.md repro

    // Turn 5: restore from the deepest slot and extend the conversation.
    std::vector<int32_t> p5 = p4;
    p5.insert(p5.end(), {3, 105});
    const auto hit = cache.lookup(p5);
    TEST_ASSERT(hit.first == s4 && hit.second == (int) p4.size());

    auto snap = cache.reserve_inline_snap(
        p5, hit.second, false, (int) p5.size(), hit.first);
    TEST_ASSERT(snap.active());
    const int snap_slot = snap.slot();
    TEST_ASSERT(snap_slot != s4);  // different slot: the restore source
                                   // was not the victim
    TEST_ASSERT(snap.target_cut() == (int) p5.size());
    TEST_ASSERT(snap.commit(p5));

    // The restore point slid forward: the new, deeper prefix now matches.
    const auto after = cache.lookup(p5);
    TEST_ASSERT(after.first == snap_slot);
    TEST_ASSERT(after.second == (int) p5.size());
    // The old deepest entry survived the eviction.
    std::vector<int32_t> p4b = p4;
    p4b.insert(p4b.end(), {7, 7});
    const auto kept = cache.lookup(p4b);
    TEST_ASSERT(kept.first == s4 && kept.second == (int) p4.size());
    TEST_ASSERT(cache.stats().in_use == 4);
    unlink(path.c_str());
}

// (b) The in-flight restore source is never the eviction victim, at any LRU
// position, whether it is the only leaf (linear chain) or not.
TEST_CASE(ServerUnitFixture, test_slide_restore_source_never_evicted) {
    std::vector<std::vector<int32_t>> ids = {
        {9}, {9, 1}, {9, 1, 2}, {9, 1, 2, 3},
    };
    for (int skip = 0; skip < 4; ++skip) {
        const int victim = select_inline_evict_victim(ids, nullptr, skip);
        TEST_ASSERT(victim >= 0 && victim != skip);
    }
    // Linear chain whose only leaf is the restore source: evict a turn kept
    // between the head and the newest instead of cancelling everything.
    TEST_ASSERT(select_inline_evict_victim(ids, nullptr, 3) == 1);
    // Otherwise the shallowest unprotected ancestor.
    ids = {{9}, {9, 1}};
    TEST_ASSERT(select_inline_evict_victim(ids, nullptr, 1) == 0);
}

// (c) The restore source's own tools pin is never evicted, even when it is
// the shallowest ancestor and the only other entry besides the restore source.
TEST_CASE(ServerUnitFixture, test_slide_restore_source_pin_never_evicted) {
    std::vector<std::vector<int32_t>> ids = {
        {9}, {9, 1}, {9, 1, 2}, {9, 1, 2, 3},
    };
    std::vector<bool> protect = {true, false, false, false};
    TEST_ASSERT(select_inline_evict_victim(ids, &protect, 3) == 1);

    // Only the restore source and its pin remain: no safe victim, so no
    // snapshot is reserved instead of destroying the pin.
    std::vector<std::vector<int32_t>> two = {{9}, {9, 1}};
    std::vector<bool> two_prot = {true, false};
    TEST_ASSERT(select_inline_evict_victim(two, &two_prot, 1) == -1);

    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(2, tokenizer);
    TEST_ASSERT(!cache.disabled());

    std::vector<int32_t> pin = {1, 100, 4, 101};
    std::vector<int32_t> deep = pin;
    deep.insert(deep.end(), {3, 102});
    auto prepared = cache.reserve_inline_snap(pin, 0, true, (int) pin.size());
    TEST_ASSERT(prepared.slot() == 0);
    TEST_ASSERT(prepared.commit(pin, 0, true));
    prepared = cache.reserve_inline_snap(deep, 0, false, (int) deep.size());
    TEST_ASSERT(prepared.slot() == 1);
    TEST_ASSERT(prepared.commit(deep));

    std::vector<int32_t> deeper = deep;
    deeper.insert(deeper.end(), {4, 103});
    const auto hit = cache.lookup(deeper);
    TEST_ASSERT(hit.first == 1 && hit.second == (int) deep.size());
    // At capacity the only other entry is the protected pin: refuse rather
    // than evict it.
    auto refused = cache.reserve_inline_snap(
        deeper, hit.second, false, (int) deeper.size(), hit.first);
    TEST_ASSERT(!refused.active());
    const auto kept = cache.lookup(deep);
    TEST_ASSERT(kept.first == 1 && kept.second == (int) deep.size());
    TEST_ASSERT(cache.stats().in_use == 2);
    unlink(path.c_str());
}

// (c2) A cache full of other conversations' pins still takes the restored
// conversation's next snapshot: the least recently used pin that is a leaf
// goes. Otherwise the conversation never saves another turn.
TEST_CASE(ServerUnitFixture, test_slide_full_cache_of_pins_evicts_oldest_pin) {
    // {9} heads the restore source; {7} and {8} head other conversations.
    std::vector<std::vector<int32_t>> ids = {{9}, {7}, {8}, {9, 1}};
    std::vector<bool> protect = {true, true, true, false};
    TEST_ASSERT(select_inline_evict_victim(ids, &protect, 3) == 1);

    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(3, tokenizer);
    TEST_ASSERT(!cache.disabled());

    const std::vector<int32_t> other = {1, 200, 4, 201};
    const std::vector<int32_t> head = {1, 100, 4, 101};
    std::vector<int32_t> deep = head;
    deep.insert(deep.end(), {3, 102});
    std::vector<int32_t> deeper = deep;
    deeper.insert(deeper.end(), {4, 103});
    cache.confirm_inline_snap(0, (int) other.size(), other, /*protect=*/true);
    cache.confirm_inline_snap(1, (int) head.size(), head, /*protect=*/true);
    cache.confirm_inline_snap(2, (int) deep.size(), deep);

    const auto hit = cache.lookup(deeper);
    TEST_ASSERT(hit.first == 2 && hit.second == (int) deep.size());
    auto next = cache.reserve_inline_snap(
        deeper, hit.second, false, (int) deeper.size(), hit.first);
    TEST_ASSERT(next.active() && next.slot() == 0);
    TEST_ASSERT(next.commit(deeper));

    std::vector<int32_t> after = deeper;
    after.insert(after.end(), {3, 104});
    const auto grown = cache.lookup(after);
    TEST_ASSERT(grown.first == 0 && grown.second == (int) deeper.size());
    std::vector<int32_t> sibling = head;
    sibling.insert(sibling.end(), {3, 999});
    TEST_ASSERT(cache.lookup(sibling).first == 1);
    std::vector<int32_t> other_next = other;
    other_next.insert(other_next.end(), {3, 999});
    TEST_ASSERT(cache.lookup(other_next).first == -1);
    unlink(path.c_str());
}

// A capture in flight holds the oldest pin's slot: a restored conversation
// takes the next pin instead of saving nothing.
TEST_CASE(ServerUnitFixture, test_slide_skips_pin_held_by_capture_in_flight) {
    std::vector<std::vector<int32_t>> ids = {{7}, {8}, {9}};
    std::vector<bool> protect = {true, true, true};
    std::vector<bool> held = {true, false, false};
    TEST_ASSERT(select_inline_evict_victim(ids, &protect, 2, &held) == 1);

    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(3, tokenizer);
    TEST_ASSERT(!cache.disabled());

    const std::vector<int32_t> a = {1, 200, 4, 201};
    const std::vector<int32_t> b = {1, 300, 4, 301};
    const std::vector<int32_t> c = {1, 100, 4, 101};
    cache.confirm_inline_snap(0, (int) a.size(), a, /*protect=*/true);
    cache.confirm_inline_snap(1, (int) b.size(), b, /*protect=*/true);
    cache.confirm_inline_snap(2, (int) c.size(), c, /*protect=*/true);

    const std::vector<int32_t> fresh = {1, 400, 4, 401};
    auto in_flight = cache.reserve_inline_snap(fresh, 0, false, (int) fresh.size());
    TEST_ASSERT(in_flight.active() && in_flight.slot() == 0);

    std::vector<int32_t> deeper = c;
    deeper.insert(deeper.end(), {3, 102});
    const auto hit = cache.lookup(deeper);
    TEST_ASSERT(hit.first == 2 && hit.second == (int) c.size());
    auto next = cache.reserve_inline_snap(
        deeper, hit.second, false, (int) deeper.size(), hit.first);
    TEST_ASSERT(next.active() && next.slot() == 1);
    next.cancel();
    in_flight.cancel();
    unlink(path.c_str());
}

// (d) Branching conversations are unchanged: with two leaves, the oldest
// non-restore-source leaf is still the victim.
TEST_CASE(ServerUnitFixture, test_slide_branching_oldest_leaf_unchanged) {
    // [9] is a shared root; leaves are idx 1 ([9,1]) and idx 2 ([9,2]).
    std::vector<std::vector<int32_t>> ids = {{9}, {9, 1}, {9, 2}};
    TEST_ASSERT(select_inline_evict_victim(ids) == 1);  // original behavior
    // Restore source is the newer leaf: the older leaf is still the victim.
    TEST_ASSERT(select_inline_evict_victim(ids, nullptr, 2) == 1);
    // Restore source is the older leaf: the remaining leaf is the victim.
    TEST_ASSERT(select_inline_evict_victim(ids, nullptr, 1) == 2);
    // A protected leaf goes last: with the restore source skipped and the
    // only remaining leaf protected, the shallowest unprotected ancestor is
    // the victim instead.
    std::vector<bool> protect = {false, true, false};
    TEST_ASSERT(select_inline_evict_victim(ids, &protect, 2) == 0);
}

// (e) Free-slot path (not at capacity) must skip the restore source too, so
// the http_server / agent-replay guards do not cancel the reservation and the
// restore point can advance.
TEST_CASE(ServerUnitFixture, test_slide_free_slot_skips_restore_source) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(4, tokenizer);
    TEST_ASSERT(!cache.disabled());

    // Two entries with cap 4: vacancy exists, so reserve_inline_snap takes
    // the free-slot path. Round-robin has next_slot_ at 2.
    std::vector<int32_t> p1 = {1, 100, 4, 101};
    std::vector<int32_t> p2 = p1;
    p2.insert(p2.end(), {3, 102});

    auto fill = [&](const std::vector<int32_t> & p) {
        auto prepared = cache.reserve_inline_snap(
            p, 0, false, (int) p.size());
        TEST_ASSERT(prepared.active());
        TEST_ASSERT(prepared.target_cut() == (int) p.size());
        const int slot = prepared.slot();
        TEST_ASSERT(prepared.commit(p));
        return slot;
    };
    const int s1 = fill(p1);  // slot 0
    const int s2 = fill(p2);  // slot 1
    TEST_ASSERT(s1 == 0 && s2 == 1);

    // Drive the round-robin so next_slot_ lands exactly on s2 (the restore
    // source we will pass in). Three abort-burn steps from slot 2 → 3 → 0 → 1.
    for (int i = 0; i < 3; ++i) {
        std::vector<int32_t> scratch = p2;
        scratch.push_back(7);
        scratch.push_back(7 + i);
        auto prep = cache.reserve_inline_snap(
            scratch, 0, false, (int) scratch.size());
        TEST_ASSERT(prep.active());
        // Burn the round-robin step without committing an entry.
        prep.cancel();
    }

    // Restore source is s2 = 1. Free slots are 2 and 3. The next free-slot
    // allocation must skip s2 (== 1) and pick a non-restore slot.
    std::vector<int32_t> p3 = p2;
    p3.insert(p3.end(), {4, 103});
    const auto hit = cache.lookup(p3);
    TEST_ASSERT(hit.first == s2);
    auto snap = cache.reserve_inline_snap(
        p3, hit.second, false, (int) p3.size(), hit.first);
    TEST_ASSERT(snap.active());
    TEST_ASSERT(snap.slot() != hit.first);
    snap.cancel();
    unlink(path.c_str());
}

// (f) Below capacity, a free slot is taken before a live one. Round-robin
// alone wraps onto committed snapshots once a slot in the middle is freed.
TEST_CASE(ServerUnitFixture, test_free_slot_taken_before_live_slot) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(4, tokenizer);

    std::vector<std::vector<int32_t>> prompts = {
        {1, 100}, {1, 200}, {1, 300}, {1, 400},
    };
    for (int i = 0; i < 4; ++i) {
        auto prepared = cache.reserve_inline_snap(
            prompts[(size_t)i], 0, false, 2);
        TEST_ASSERT(prepared.slot() == i);
        TEST_ASSERT(prepared.commit(prompts[(size_t)i]));
    }
    cache.invalidate_inline_snap(2);

    const std::vector<int32_t> next = {1, 500};
    auto prepared = cache.reserve_inline_snap(next, 0, false, 2);
    TEST_ASSERT(prepared.slot() == 2);
    TEST_ASSERT(prepared.commit(next));
    TEST_ASSERT(cache.stats().in_use == 4);
    TEST_ASSERT(cache.lookup(prompts[0]).first == 0);
    unlink(path.c_str());
}

// (g) A new turn supersedes the intermediate turns of its conversation. The
// shallowest ancestor (shared head), protected pins and sibling branches stay.
// The turns behind a conversation's newest snapshot repeat its attention
// rows: with state backups they stay, state only, and thin out with distance.
TEST_CASE(ServerUnitFixture, test_state_backups_keep_superseded_turns) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(8, tokenizer);
    cache.set_state_backup_bytes(2);

    // head, then five turns of two tokens each.
    std::vector<std::vector<int32_t>> turns = {{1, 100}};
    for (int i = 1; i <= 5; ++i) {
        turns.push_back(turns.back());
        turns.back().insert(turns.back().end(), {i % 2 ? 3 : 4, 100 + i});
    }
    for (int i = 0; i <= 5; ++i) {
        cache.confirm_inline_snap(i, (int)turns[i].size(), turns[i], false, 10 * (i + 1));
    }
    // Behind turn 5: turn 4 (2 tokens back) and turn 3 (4 back) stay, turn 2
    // (6 back, less than twice 4) goes, turn 1 (8 back) stays. The head is
    // the shallowest ancestor: untouched.
    std::vector<int> keep_state;
    TEST_ASSERT(cache.prune_superseded_ancestors(5, nullptr, &keep_state) == std::vector<int>({2}));
    TEST_ASSERT(keep_state == std::vector<int>({4, 3, 1}));
    for (const int slot : keep_state) cache.mark_state_only(slot, 2);
    TEST_ASSERT(cache.stats().in_use == 5);
    TEST_ASSERT(cache.stats().resident_bytes == 10 + 60 + 3 * 2);
    TEST_ASSERT(cache.state_only(4) && cache.state_only(1) && !cache.state_only(5) && !cache.state_only(0));
    // A backup restores with the rows of the newest snapshot, and is never
    // written to disk.
    TEST_ASSERT(cache.kv_source_slot(4) == 5 && cache.kv_source_slot(5) == -1);
    TEST_ASSERT(!cache.persist_on_evict(4) && cache.persist_on_evict(5));
    // An edit of the last message resumes from the previous turn, an edit
    // three turns back from the nearest backup behind it.
    std::vector<int32_t> edited = turns[4];
    edited.insert(edited.end(), {3, 900});
    TEST_ASSERT(cache.lookup(edited) == std::make_pair(4, (int)turns[4].size()));
    std::vector<int32_t> older = turns[2];
    older.insert(older.end(), {3, 901});
    TEST_ASSERT(cache.lookup(older) == std::make_pair(1, (int)turns[1].size()));
    // Pruning again changes nothing, and asks for no row twice.
    keep_state.clear();
    TEST_ASSERT(cache.prune_superseded_ancestors(5, nullptr, &keep_state).empty());
    TEST_ASSERT(keep_state.empty());
    TEST_ASSERT(cache.take_orphaned_state_backups().empty());

    // The newest snapshot leaves: its backups have no rows to restore with.
    cache.invalidate_inline_snap(5);
    TEST_ASSERT(cache.kv_source_slot(4) == -1);
    TEST_ASSERT(cache.lookup(edited) == std::make_pair(0, (int)turns[0].size()));
    auto orphans = cache.take_orphaned_state_backups();
    std::sort(orphans.begin(), orphans.end());
    TEST_ASSERT(orphans == std::vector<int>({1, 3, 4}));
    TEST_ASSERT(cache.stats().in_use == 1 && cache.stats().resident_bytes == 10);

    // Without a list to keep them in, a commit frees what it supersedes as
    // before (the concurrent path).
    PrefixCache plain(8, tokenizer);
    plain.set_state_backup_bytes(2);
    for (int i = 0; i <= 3; ++i) {
        plain.confirm_inline_snap(i, (int)turns[i].size(), turns[i], false, 10);
    }
    TEST_ASSERT(plain.prune_superseded_ancestors(3) == std::vector<int>({1}));
    unlink(path.c_str());
}

// A capture counts what its commit gives back: a dense turn behind it keeps
// a state backup's bytes, and a state backup gives back nothing.
TEST_CASE(ServerUnitFixture, test_state_backups_budget_credit) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::vector<int32_t> head = {1, 100};
    std::vector<int32_t> t1 = head;
    t1.insert(t1.end(), {3, 101});
    std::vector<int32_t> t2 = t1;
    t2.insert(t2.end(), {4, 102});
    std::vector<int32_t> t3 = t2;
    t3.insert(t3.end(), {3, 103});
    std::vector<int32_t> other = {1, 100, 3, 700};
    const auto size = [](int) { return (size_t)40; };

    // Budget 90: head 10 + another conversation 30 + turn 2 at 40 = 80. A
    // capture of 40 over turn 2 fits only with what turn 2 gives back: all
    // 40 without backups, 40 - 15 with them, which is not enough, so the
    // other conversation's leaf makes the room.
    for (const size_t backup : {(size_t)0, (size_t)15}) {
        PrefixCache cache(8, tokenizer, /*max_resident_bytes=*/90);
        cache.set_prunes_superseded(true);
        cache.set_state_backup_bytes(backup);
        cache.confirm_inline_snap(0, (int)head.size(), head, false, 10);
        cache.confirm_inline_snap(1, (int)other.size(), other, false, 30);
        cache.confirm_inline_snap(2, (int)t2.size(), t2, false, 40);
        auto capture = cache.reserve_inline_snap(
            t3, (int)t2.size(), false, (int)t3.size(), /*restore_source_slot=*/2, size);
        TEST_ASSERT(capture.active());
        TEST_ASSERT(backup == 0 ? capture.slot() != 1 : capture.slot() == 1);
        capture.cancel();
    }
    unlink(path.c_str());
}

// The conversation being served keeps its backups while another one still
// has a leaf to give; then its own turns go, before any head.
TEST_CASE(ServerUnitFixture, test_evict_keeps_served_conversation_backups) {
    // 0 head, 1 and 2 turns behind the served leaf 4, 3 another conversation's leaf.
    std::vector<std::vector<int32_t>> ids = {
        {9}, {9, 1}, {9, 1, 2}, {9, 7}, {9, 1, 2, 3},
    };
    // Nobody served: a turn behind a newest snapshot goes first, as before.
    TEST_ASSERT(select_inline_evict_victim(ids) == 1);
    // Leaf 4 served: the other conversation's leaf goes before its turns.
    TEST_ASSERT(select_inline_evict_victim(ids, nullptr, 4) == 3);
    // The other conversation served: this one's turns are fair game.
    TEST_ASSERT(select_inline_evict_victim(ids, nullptr, 3) == 1);
    // No other leaf left: the served conversation's own turns, oldest first.
    ids = {{9}, {9, 1}, {9, 1, 2}, {9, 1, 2, 3}};
    TEST_ASSERT(select_inline_evict_victim(ids, nullptr, 3) == 1);
    // A turn behind another conversation's newest snapshot still goes first.
    ids = {{9}, {9, 1}, {9, 1, 2}, {9, 7}, {9, 7, 8}, {9, 7, 8, 6}, {9, 1, 2, 3}};
    TEST_ASSERT(select_inline_evict_victim(ids, nullptr, 6) == 3);
}

TEST_CASE(ServerUnitFixture, test_prune_superseded_ancestors) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(8, tokenizer);

    const std::vector<int32_t> head = {1, 100};
    std::vector<int32_t> t1 = head;
    t1.insert(t1.end(), {3, 101});
    std::vector<int32_t> t2 = t1;
    t2.insert(t2.end(), {4, 102});
    std::vector<int32_t> t3 = t2;
    t3.insert(t3.end(), {3, 103});
    std::vector<int32_t> sibling = head;
    sibling.insert(sibling.end(), {3, 900});

    cache.confirm_inline_snap(0, (int)head.size(), head, false, 10);
    cache.confirm_inline_snap(1, (int)t1.size(), t1, false, 20);
    cache.confirm_inline_snap(2, (int)t2.size(), t2, false, 30);
    cache.confirm_inline_snap(3, (int)sibling.size(), sibling, false, 20);
    cache.confirm_inline_snap(4, (int)t3.size(), t3, false, 40);

    // The head and the previous turn stay; the turn before that goes.
    auto pruned = cache.prune_superseded_ancestors(4);
    TEST_ASSERT(pruned == std::vector<int>({1}));
    TEST_ASSERT(cache.stats().in_use == 4);
    TEST_ASSERT(cache.stats().resident_bytes == 100);
    TEST_ASSERT(cache.lookup(t3).first == 4);
    TEST_ASSERT(cache.lookup(sibling).first == 3);
    // A person who edits the last message resumes from the previous turn.
    std::vector<int32_t> edited = t2;
    edited.insert(edited.end(), {3, 104});
    TEST_ASSERT(cache.lookup(edited).first == 2);
    // Pruning again finds nothing left to drop.
    TEST_ASSERT(cache.prune_superseded_ancestors(4).empty());
    // A slot without an entry prunes nothing.
    TEST_ASSERT(cache.prune_superseded_ancestors(7).empty());

    // The previous turn goes too when the resident budget cannot hold it.
    PrefixCache tight(8, tokenizer, /*max_resident_bytes=*/70);
    tight.confirm_inline_snap(0, (int)head.size(), head, false, 10);
    tight.confirm_inline_snap(1, (int)t2.size(), t2, false, 30);
    tight.confirm_inline_snap(2, (int)t3.size(), t3, false, 40);
    TEST_ASSERT(tight.prune_superseded_ancestors(2) == std::vector<int>({1}));
    TEST_ASSERT(tight.stats().resident_bytes == 50);

    // A protected pin that is not the shallowest ancestor also survives.
    std::vector<int32_t> t4 = t3;
    t4.insert(t4.end(), {4, 104});
    PrefixCache pinned(8, tokenizer);
    pinned.confirm_inline_snap(0, (int)head.size(), head);
    pinned.confirm_inline_snap(1, (int)t1.size(), t1, /*protect=*/true);
    pinned.confirm_inline_snap(2, (int)t2.size(), t2);
    pinned.confirm_inline_snap(3, (int)t3.size(), t3);
    pinned.confirm_inline_snap(4, (int)t4.size(), t4);
    TEST_ASSERT(pinned.prune_superseded_ancestors(4) == std::vector<int>({2}));
    unlink(path.c_str());
}

// (h) With pruning on, the budget counts what a capture supersedes (its
// restore source included) as freed. Otherwise a deep capture has to evict
// the shared system/tools head to fit.
TEST_CASE(ServerUnitFixture, test_budget_counts_superseded_snapshots_as_freed) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    const std::vector<int32_t> head = {1, 100};
    std::vector<int32_t> turn1 = head;
    turn1.insert(turn1.end(), {3, 101});
    std::vector<int32_t> turn2 = turn1;
    turn2.insert(turn2.end(), {4, 102});
    std::vector<int32_t> turn3 = turn2;
    turn3.insert(turn3.end(), {3, 103});
    // Budget 300: head 20 + turn2 150 resident, turn3 needs 150 more.
    const auto sized = [](int cut) { return cut <= 2 ? (size_t) 20 : (size_t) 150; };
    for (const bool prunes : {false, true}) {
        PrefixCache cache(8, tokenizer, /*max_resident_bytes=*/300);
        cache.set_prunes_superseded(prunes);
        cache.confirm_inline_snap(0, (int) head.size(), head, false, 20);
        cache.confirm_inline_snap(1, (int) turn1.size(), turn1, false, 150);
        cache.confirm_inline_snap(2, (int) turn2.size(), turn2, false, 150);
        TEST_ASSERT(cache.prune_superseded_ancestors(2) == std::vector<int>({1}));
        TEST_ASSERT(cache.stats().resident_bytes == 170);

        auto capture = cache.reserve_inline_snap(
            turn3, (int) turn2.size(), false, (int) turn3.size(),
            /*restore_source_slot=*/2, sized);
        TEST_ASSERT(capture.active());
        if (!prunes) {
            // The restore source cannot make room, so the head is replaced.
            TEST_ASSERT(capture.slot() == 0);
            capture.cancel();
            continue;
        }
        const int slot = capture.slot();
        TEST_ASSERT(slot != 0 && slot != 2);
        TEST_ASSERT(capture.commit(turn3, 150));
        TEST_ASSERT(cache.prune_superseded_ancestors(slot) == std::vector<int>({2}));
        TEST_ASSERT(cache.stats().resident_bytes == 170);
        TEST_ASSERT(cache.lookup(turn3).first == slot);
        std::vector<int32_t> other = head;
        other.insert(other.end(), {3, 999});
        TEST_ASSERT(cache.lookup(other).first == 0);  // head kept
    }
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_parallel_reservations_do_not_double_credit_shared_ancestor) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::vector<int32_t> head = {1, 100};
    const std::vector<int32_t> ancestor = {1, 100, 3, 101};
    const std::vector<int32_t> a = {1, 100, 3, 101, 4, 102};
    const std::vector<int32_t> b = {1, 100, 3, 101, 4, 103};
    for (size_t budget : {300u, 320u}) {
        for (bool reverse : {false, true}) {
            PrefixCache cache(8, tokenizer, budget);
            cache.set_prunes_superseded(true);
            cache.confirm_inline_snap(0, 2, head, true, 20);
            cache.confirm_inline_snap(1, 4, ancestor, false, 150);
            auto first = cache.reserve_inline_snap(a, 2, false, 6, 0,
                [](int) { return (size_t)150; });
            TEST_ASSERT(first.active());
            auto second = cache.reserve_inline_snap(b, 2, false, 6, 0,
                [](int) { return (size_t)150; });
            // 20-byte head plus two 150-byte captures needs exactly 320;
            // shared reclaimed bytes must never make it fit under 300.
            TEST_ASSERT(second.active() == (budget == 320));
            const auto commit = [&](PrefixCache::InlineReservation & r,
                                    const std::vector<int32_t> & ids) {
                const int slot = r.slot();
                TEST_ASSERT(r.commit(ids, 150));
                cache.prune_superseded_ancestors(slot);
                TEST_ASSERT(cache.enforce_resident_budget(slot).empty());
                TEST_ASSERT(cache.stats().resident_bytes <= budget);
            };
            if (budget == 320 && reverse) commit(second, b);
            commit(first, a);
            if (budget == 320 && !reverse) commit(second, b);
        }
    }
    unlink(path.c_str());
}

// (i) A capture can commit shorter than it reserved (agent-turn replay saves
// at the backend's position), so an ancestor credited as freed may stay
// resident. Enforcing the budget after the commit restores the invariant.
TEST_CASE(ServerUnitFixture, test_budget_enforced_after_shorter_commit) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    PrefixCache cache(8, tokenizer, /*max_resident_bytes=*/300);
    cache.set_prunes_superseded(true);
    const std::vector<int32_t> prompt = {1, 100, 3, 101, 4, 102};
    const std::vector<int32_t> head(prompt.begin(), prompt.begin() + 2);
    const std::vector<int32_t> middle(prompt.begin(), prompt.begin() + 4);
    cache.confirm_inline_snap(0, 2, head, false, 20);
    cache.confirm_inline_snap(1, 4, middle, false, 150);

    // The reservation credits `middle` (an ancestor of the 6-token cut).
    auto capture = cache.reserve_inline_snap(
        prompt, 2, false, (int) prompt.size(), /*restore_source_slot=*/0,
        [](int) { return (size_t) 150; });
    TEST_ASSERT(capture.active());
    const int slot = capture.slot();
    // It lands at 3 tokens, so `middle` is its descendant, not its ancestor.
    TEST_ASSERT(capture.commit_at(prompt, 3, 150));
    TEST_ASSERT(cache.prune_superseded_ancestors(slot).empty());
    TEST_ASSERT(cache.stats().resident_bytes == 320);

    const auto evicted = cache.enforce_resident_budget(slot);
    TEST_ASSERT(evicted.size() == 1 && evicted[0].slot == 1);
    TEST_ASSERT(cache.stats().resident_bytes == 170);
    TEST_ASSERT(cache.lookup(prompt).first == slot);
    // Within budget there is nothing to evict.
    TEST_ASSERT(cache.enforce_resident_budget(slot).empty());
    unlink(path.c_str());
}

// ═══════════════════════════════════════════════════════════════════════
// PFlash config tests (model-free)
// ═══════════════════════════════════════════════════════════════════════

TEST_CASE(ServerUnitFixture, test_pflash_config_defaults) {
    ServerConfig cfg;
    TEST_ASSERT(!cfg.pflash);
    TEST_ASSERT(cfg.pflash_threshold == 32000);
    TEST_ASSERT(cfg.pflash_keep_ratio > 0.04f && cfg.pflash_keep_ratio < 0.06f);
    TEST_ASSERT(cfg.pflash_drafter_path.empty());
    TEST_ASSERT(!cfg.pflash_skip_park);
    TEST_ASSERT(cfg.draft_residency == DraftResidencyPolicy::Auto);
}

TEST_CASE(ServerUnitFixture, test_concurrent_status_is_aggregate_only) {
    ServerStatus status;
    ServerStatus::RequestInfo info;
    info.model = "classic-model";
    status.set_running("classic prompt", 12, true, info);
    json snapshot = status.to_json();
    TEST_ASSERT(snapshot["active_requests"] == 0);
    TEST_ASSERT(snapshot["current"]["model"] == "classic-model");

    status.set_concurrent_requests(2, 2);
    snapshot = status.to_json();
    TEST_ASSERT(snapshot["phase"] == "prefill");
    TEST_ASSERT(snapshot["active_requests"] == 2);
    TEST_ASSERT(snapshot["current"].is_null());

    status.set_concurrent_requests(2, 1);
    snapshot = status.to_json();
    TEST_ASSERT(snapshot["phase"] == "mixed");
    TEST_ASSERT(snapshot["active_requests"] == 2);

    status.set_concurrent_requests(2, 0);
    snapshot = status.to_json();
    TEST_ASSERT(snapshot["phase"] == "decode");
    TEST_ASSERT(snapshot["active_requests"] == 2);

    status.set_idle();
    snapshot = status.to_json();
    TEST_ASSERT(snapshot["phase"] == "idle");
    TEST_ASSERT(snapshot["active_requests"] == 0);
    TEST_ASSERT(snapshot["current"].is_null());
}

TEST_CASE(ServerUnitFixture, test_thermal_hint_concurrent_lifecycle_and_waiting) {
    ServerStatus status;
    // Seed a concurrent batch with exact progress, then go idle and start a
    // fresh batch without yet publishing new progress: stale progress must not
    // leak into the new batch's thermal hint.
    status.set_concurrent_requests(2, 0);
    status.note_request_start(/*has_tools=*/true);
    status.set_concurrent_progress(/*remaining_decode_tokens=*/4000.0, /*remaining_prefill_tokens=*/2000);
    auto h1 = status.thermal_hint(0, 0, 0.0);
    TEST_ASSERT(h1.active == 2);
    TEST_ASSERT(h1.known_s > 90.0);   // 4000/40 + 2000/2000 = 101s
    TEST_ASSERT(h1.agent_prior > 0.0);
    TEST_ASSERT(!h1.session_over);

    // One slot finishes without tool calls while another live slot still has tools:
    // session must NOT end and agent_prior must stay active.
    status.note_request_end(/*had_tools=*/true, /*made_tool_calls=*/false,
                            /*client_disconnected=*/false, /*other_live_has_tools=*/true);
    auto h_still_agent = status.thermal_hint(0, 0, 0.0);
    TEST_ASSERT(!h_still_agent.session_over);
    TEST_ASSERT(h_still_agent.agent_prior > 0.0);

    // All slots parked (resident==0 -> phase=="idle", active==1): session_over stays false.
    status.set_concurrent_requests(1, 0, /*parked=*/1);
    status.note_request_end(true, false, false, false);
    auto h_parked = status.thermal_hint(0, 0, 0.0);
    TEST_ASSERT(h_parked.active == 1);
    TEST_ASSERT(!h_parked.session_over);

    // Drain to 0 active -> session_over becomes true; then start a new batch and
    // verify stale 4000-token progress was cleared (falls back to 0.5 * 300 / 40 = 3.75s).
    status.set_concurrent_requests(0, 0);
    auto h_idle = status.thermal_hint(0, 0, 0.0);
    TEST_ASSERT(h_idle.session_over);
    TEST_ASSERT(h_idle.continuation_s == 0.0);

    status.set_concurrent_requests(1, 1);
    auto h_fresh = status.thermal_hint(0, 0, 0.0);
    TEST_ASSERT(h_fresh.active == 1);
    TEST_ASSERT(!h_fresh.session_over);
    TEST_ASSERT(h_fresh.known_s < 10.0);

    // Scheduler-held waiting work round-trips through snapshot.
    status.set_scheduler_waiting(3, 1500, 900.0);
    int w_cnt = 0, w_prompt = 0;
    double w_comp = 0.0;
    status.scheduler_waiting_snapshot(w_cnt, w_prompt, w_comp);
    TEST_ASSERT(w_cnt == 3 && w_prompt == 1500 && std::fabs(w_comp - 900.0) < 1e-6);
}

TEST_CASE(ServerUnitFixture, test_parse_request_sampler_applies_defaults_and_overrides) {
    SamplingDefaults defaults;
    defaults.has_temperature = true;
    defaults.temperature = 0.6f;
    defaults.has_top_p = true;
    defaults.top_p = 0.9f;
    defaults.has_repetition_penalty = true;
    defaults.repetition_penalty = 1.1f;

    const SamplerCfg sampler = parse_request_sampler({
        {"temperature", 0.2f},
        {"top_k", 20},
        {"seed", 42},
        {"presence_penalty", 0.3f},
    }, defaults);

    TEST_ASSERT(std::fabs(sampler.temp - 0.2f) < 0.001f);
    TEST_ASSERT(std::fabs(sampler.top_p - 0.9f) < 0.001f);
    TEST_ASSERT(sampler.top_k == 20);
    TEST_ASSERT(sampler.seed == 42);
    TEST_ASSERT(std::fabs(sampler.pres_pen - 0.3f) < 0.001f);
    TEST_ASSERT(std::fabs(sampler.rep_pen - 1.1f) < 0.001f);
}

// The stream a request samples from: no "seed" field gives fresh entropy on
// every request; any explicit seed, zero and UINT64_MAX included, is the seed.
TEST_CASE(ServerUnitFixture, test_parse_request_sampler_tells_no_seed_from_seed_zero) {
    const SamplingDefaults defaults;
    const uint64_t max_seed = std::numeric_limits<uint64_t>::max();
    const SamplerCfg unseeded =
        parse_request_sampler({{"temperature", 1.0f}}, defaults);
    TEST_ASSERT(request_rng_seed(unseeded) != request_rng_seed(unseeded));
    TEST_ASSERT(request_rng_seed(parse_request_sampler(
        {{"temperature", 1.0f}, {"seed", 0}}, defaults)) == 0);
    TEST_ASSERT(request_rng_seed(parse_request_sampler(
        {{"temperature", 1.0f}, {"seed", max_seed}}, defaults)) == max_seed);
}

TEST_CASE(ServerUnitFixture, test_parse_request_sampler_treats_explicit_null_as_omitted) {
    SamplingDefaults defaults;
    defaults.has_top_k = true;
    defaults.top_k = 40;
    defaults.has_repetition_penalty = true;
    defaults.repetition_penalty = 1.2f;

    const SamplerCfg from_defaults = parse_request_sampler({
        {"top_k", nullptr},
        {"repetition_penalty", nullptr},
        {"rep_pen", nullptr},
        {"rep_window", nullptr},
    }, defaults);
    TEST_ASSERT(from_defaults.top_k == 40);
    TEST_ASSERT(std::fabs(from_defaults.rep_pen - 1.2f) < 0.001f);
    TEST_ASSERT(from_defaults.rep_window == 256);

    const SamplerCfg hard_defaults = parse_request_sampler({
        {"top_k", nullptr},
        {"repetition_penalty", nullptr},
        {"rep_window", nullptr},
    }, SamplingDefaults{});
    TEST_ASSERT(hard_defaults.top_k == 0);
    TEST_ASSERT(std::fabs(hard_defaults.rep_pen - 1.0f) < 0.001f);
    TEST_ASSERT(hard_defaults.rep_window == 256);

    // An explicit rep_pen still wins when repetition_penalty is null.
    const SamplerCfg alias = parse_request_sampler({
        {"repetition_penalty", nullptr},
        {"rep_pen", 1.3f},
    }, defaults);
    TEST_ASSERT(std::fabs(alias.rep_pen - 1.3f) < 0.001f);

    // Null fields also receive the no-thinking card backfill.
    SamplingDefaults no_thinking;
    no_thinking.has_top_k = true;
    no_thinking.top_k = 32;
    no_thinking.has_repetition_penalty = true;
    no_thinking.repetition_penalty = 1.15f;
    SamplerCfg backfilled = parse_request_sampler({
        {"top_k", nullptr},
        {"rep_pen", nullptr},
    }, SamplingDefaults{});
    apply_no_thinking_sampler_defaults(
        {{"top_k", nullptr}, {"rep_pen", nullptr}}, no_thinking, backfilled);
    TEST_ASSERT(backfilled.top_k == 32);
    TEST_ASSERT(std::fabs(backfilled.rep_pen - 1.15f) < 0.001f);
}

TEST_CASE(ServerUnitFixture, test_parse_request_sampler_rejects_wrong_non_null_types) {
    for (const char * field : {"temperature", "top_p", "frequency_penalty",
                              "presence_penalty", "seed"}) {
        bool threw = false;
        try {
            parse_request_sampler({{field, "invalid"}}, SamplingDefaults{});
        } catch (const json::type_error &) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }
}

// ═══════════════════════════════════════════════════════════════════════
// sampling_no_thinking: per-card sampler defaults for requests whose final
// thinking state resolves to OFF (e.g. Qwen3.8-Flash-Next's instruct-mode
// recipe vs. its thinking-mode one). See docs/specs/thinking-budget.md §3.3.
// ═══════════════════════════════════════════════════════════════════════

// Mirrors the real pipeline in HttpServer::handle_model_request: sampler
// defaults are parsed before the final thinking state is known, then
// apply_request_reasoning resolves req.thinking_enabled, then (only when
// thinking ended up OFF) apply_no_thinking_sampler_defaults backfills the
// still-omitted fields from the card's no-thinking block.
namespace {
static SamplerCfg resolve_request_sampler(const json & body, const ServerConfig & config) {
    SamplerCfg sampler = parse_request_sampler(body, config.sampler_defaults);
    ParsedRequest req;
    req.max_output = resolve_max_output_tokens(body, config.default_max_tokens);
    apply_request_reasoning(body, config, req);
    if (!req.thinking_enabled) {
        apply_no_thinking_sampler_defaults(
            body, config.sampler_defaults_no_thinking, sampler);
    }
    return sampler;
}
}  // namespace

// Qwen3.8-Flash-Next's published thinking vs. instruct sampling sets.
namespace {
static ServerConfig qwen4exp_dual_sampling_config() {
    ServerConfig config;
    config.arch = "qwen4exp";  // thinks by default unless disabled
    config.default_max_tokens = 32768;
    config.think_max_tokens = 24576;
    config.hard_limit_reply_budget = 8192;

    config.sampler_defaults.has_temperature = true;
    config.sampler_defaults.temperature = 1.0f;
    config.sampler_defaults.has_top_p = true;
    config.sampler_defaults.top_p = 0.95f;
    config.sampler_defaults.has_top_k = true;
    config.sampler_defaults.top_k = 20;
    config.sampler_defaults.has_presence_penalty = true;
    config.sampler_defaults.presence_penalty = 0.0f;
    config.sampler_defaults.has_repetition_penalty = true;
    config.sampler_defaults.repetition_penalty = 1.0f;

    config.sampler_defaults_no_thinking.has_temperature = true;
    config.sampler_defaults_no_thinking.temperature = 0.7f;
    config.sampler_defaults_no_thinking.has_top_p = true;
    config.sampler_defaults_no_thinking.top_p = 0.80f;
    config.sampler_defaults_no_thinking.has_top_k = true;
    config.sampler_defaults_no_thinking.top_k = 20;
    config.sampler_defaults_no_thinking.has_presence_penalty = true;
    config.sampler_defaults_no_thinking.presence_penalty = 1.5f;
    config.sampler_defaults_no_thinking.has_repetition_penalty = true;
    config.sampler_defaults_no_thinking.repetition_penalty = 1.0f;
    return config;
}
}  // namespace

TEST_CASE(ServerUnitFixture, test_model_card_parses_sampling_no_thinking) {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "dflash-mc-no-thinking-test";
    fs::remove_all(root);
    fs::create_directories(root / "share" / "model_cards");

    {
        FILE * f = std::fopen(
            (root / "share" / "model_cards" / "notest-model.json").string().c_str(), "w");
        TEST_ASSERT(f != nullptr);
        std::fprintf(f,
            "{\"name\":\"notest-model\",\"source\":\"test\",\"verified_at\":\"2026-10-02\","
            "\"max_tokens\":32768,"
            "\"sampling\":{\"temperature\":1.0,\"top_p\":0.95,\"top_k\":20,\"min_p\":0.0,"
            "\"presence_penalty\":0.0,\"repetition_penalty\":1.0},"
            "\"sampling_no_thinking\":{\"temperature\":0.7,\"top_p\":0.8,\"top_k\":20,"
            "\"min_p\":0.0,\"presence_penalty\":1.5,\"repetition_penalty\":1.0}}");
        std::fclose(f);
    }

    auto card = luce::common::resolve_model_card("", "notest-model", "qwen4exp", root.string());
    fs::remove_all(root);

    TEST_ASSERT(card.sampling.has_temperature);
    TEST_ASSERT(std::fabs(card.sampling.temperature - 1.0f) < 1.0e-6f);

    TEST_ASSERT(card.sampling_no_thinking.has_temperature);
    TEST_ASSERT(std::fabs(card.sampling_no_thinking.temperature - 0.7f) < 1.0e-6f);
    TEST_ASSERT(card.sampling_no_thinking.has_top_p);
    TEST_ASSERT(std::fabs(card.sampling_no_thinking.top_p - 0.8f) < 1.0e-6f);
    TEST_ASSERT(card.sampling_no_thinking.has_top_k);
    TEST_ASSERT(card.sampling_no_thinking.top_k == 20);
    TEST_ASSERT(card.sampling_no_thinking.has_presence_penalty);
    TEST_ASSERT(std::fabs(card.sampling_no_thinking.presence_penalty - 1.5f) < 1.0e-6f);
    TEST_ASSERT(card.sampling_no_thinking.has_repetition_penalty);
    TEST_ASSERT(std::fabs(card.sampling_no_thinking.repetition_penalty - 1.0f) < 1.0e-6f);
}

TEST_CASE(ServerUnitFixture, test_sampler_defaults_no_thinking_applied_when_thinking_off) {
    const ServerConfig config = qwen4exp_dual_sampling_config();
    const json body = {
        {"chat_template_kwargs", {{"enable_thinking", false}}},
    };
    const SamplerCfg sampler = resolve_request_sampler(body, config);

    TEST_ASSERT(std::fabs(sampler.temp - 0.7f) < 0.001f);
    TEST_ASSERT(std::fabs(sampler.top_p - 0.80f) < 0.001f);
    TEST_ASSERT(sampler.top_k == 20);
    TEST_ASSERT(std::fabs(sampler.pres_pen - 1.5f) < 0.001f);
    TEST_ASSERT(std::fabs(sampler.rep_pen - 1.0f) < 0.001f);
}

TEST_CASE(ServerUnitFixture, test_non_boolean_enable_thinking_ignored) {
    const ServerConfig config = qwen4exp_dual_sampling_config();
    for (const json & bad : {json("yes"), json(nullptr), json(1)}) {
        const json body = {
            {"chat_template_kwargs", {{"enable_thinking", bad}}},
        };
        const SamplerCfg sampler = resolve_request_sampler(body, config);
        TEST_ASSERT(std::fabs(sampler.temp - 1.0f) < 0.001f);
    }
}

TEST_CASE(ServerUnitFixture, test_null_sampler_fields_use_thinking_mode_defaults) {
    const ServerConfig config = qwen4exp_dual_sampling_config();
    const json body = {
        {"temperature", nullptr},
        {"top_p", nullptr},
        {"frequency_penalty", nullptr},
        {"presence_penalty", nullptr},
        {"seed", nullptr},
    };

    const SamplerCfg on_sampler = resolve_request_sampler(body, config);
    TEST_ASSERT(on_sampler.temp == config.sampler_defaults.temperature);
    TEST_ASSERT(on_sampler.top_p == config.sampler_defaults.top_p);
    TEST_ASSERT(on_sampler.pres_pen == config.sampler_defaults.presence_penalty);
    TEST_ASSERT(on_sampler.freq_pen == 0.0f);
    TEST_ASSERT(!on_sampler.has_seed);

    json thinking_off = body;
    thinking_off["chat_template_kwargs"] = {{"enable_thinking", false}};
    thinking_off["seed"] = 0;
    const SamplerCfg off_sampler = resolve_request_sampler(thinking_off, config);
    TEST_ASSERT(off_sampler.temp == config.sampler_defaults_no_thinking.temperature);
    TEST_ASSERT(off_sampler.top_p == config.sampler_defaults_no_thinking.top_p);
    TEST_ASSERT(off_sampler.pres_pen == config.sampler_defaults_no_thinking.presence_penalty);
    TEST_ASSERT(off_sampler.freq_pen == 0.0f);
    TEST_ASSERT(off_sampler.has_seed && off_sampler.seed == 0);
}

TEST_CASE(ServerUnitFixture, test_sampler_explicit_fields_win_in_both_thinking_modes) {
    const ServerConfig config = qwen4exp_dual_sampling_config();

    const json thinking_off_body = {
        {"temperature", 0.33f},
        {"presence_penalty", 0.1f},
        {"chat_template_kwargs", {{"enable_thinking", false}}},
    };
    const SamplerCfg off_sampler = resolve_request_sampler(thinking_off_body, config);
    TEST_ASSERT(std::fabs(off_sampler.temp - 0.33f) < 0.001f);
    TEST_ASSERT(std::fabs(off_sampler.pres_pen - 0.1f) < 0.001f);
    // Omitted fields still pick up the no-thinking defaults.
    TEST_ASSERT(std::fabs(off_sampler.top_p - 0.80f) < 0.001f);

    const json thinking_on_body = {{"temperature", 0.44f}};
    const SamplerCfg on_sampler = resolve_request_sampler(thinking_on_body, config);
    TEST_ASSERT(std::fabs(on_sampler.temp - 0.44f) < 0.001f);
    TEST_ASSERT(std::fabs(on_sampler.top_p - 0.95f) < 0.001f);
    // The no-thinking card does not leak into thinking mode.
    TEST_ASSERT(std::fabs(on_sampler.pres_pen - 0.0f) < 0.001f);
    TEST_ASSERT(std::fabs(on_sampler.rep_pen - 1.0f) < 0.001f);
}

TEST_CASE(ServerUnitFixture, test_sampler_defaults_no_thinking_absent_keeps_today_behavior) {
    // A card without `sampling_no_thinking` must behave exactly as before
    // this feature: no-thinking requests still fall back to the (thinking-
    // mode) `sampling` defaults for omitted fields.
    ServerConfig config;
    config.arch = "qwen4exp";
    config.sampler_defaults.has_temperature = true;
    config.sampler_defaults.temperature = 1.0f;
    config.sampler_defaults.has_presence_penalty = true;
    config.sampler_defaults.presence_penalty = 0.0f;
    // config.sampler_defaults_no_thinking left default-constructed: every
    // has_* is false, i.e. the card has no `sampling_no_thinking` block.

    const json body = {
        {"chat_template_kwargs", {{"enable_thinking", false}}},
    };
    const SamplerCfg sampler = resolve_request_sampler(body, config);

    TEST_ASSERT(std::fabs(sampler.temp - 1.0f) < 0.001f);
    TEST_ASSERT(std::fabs(sampler.pres_pen - 0.0f) < 0.001f);
}

// A greedy card (`default_sampling: greedy`, Qwen 3.8 27B and DeepSeek V4.1
// Flash): a request that does not sample decodes greedily with no penalties,
// whatever the thinking state, so the drafter stays on; one that sets a
// temperature above 0 gets the card's sampling recipe for what it omits.
TEST_CASE(ServerUnitFixture, test_greedy_card_samples_only_when_the_request_does) {
    ServerConfig config = qwen4exp_dual_sampling_config();
    config.sampler_defaults.greedy = true;
    config.sampler_defaults_no_thinking.greedy = true;
    const json no_thinking = {{"enable_thinking", false}};

    for (const json & body : {json::object(), json{{"chat_template_kwargs", no_thinking}},
                              json{{"temperature", 0}, {"chat_template_kwargs", no_thinking}}}) {
        const SamplerCfg greedy = resolve_request_sampler(body, config);
        TEST_ASSERT(greedy.temp == 0.0f);
        TEST_ASSERT(greedy.pres_pen == 0.0f);
        TEST_ASSERT(greedy.rep_pen == 1.0f);
        TEST_ASSERT(!greedy.needs_logit_processing());
    }

    const SamplerCfg thinking = resolve_request_sampler({{"temperature", 0.6f}}, config);
    TEST_ASSERT(std::fabs(thinking.temp - 0.6f) < 0.001f);
    TEST_ASSERT(std::fabs(thinking.top_p - 0.95f) < 0.001f);
    TEST_ASSERT(thinking.top_k == 20);
    TEST_ASSERT(thinking.pres_pen == 0.0f);

    const SamplerCfg instruct = resolve_request_sampler(
        {{"temperature", 0.6f}, {"chat_template_kwargs", no_thinking}}, config);
    TEST_ASSERT(std::fabs(instruct.temp - 0.6f) < 0.001f);
    TEST_ASSERT(std::fabs(instruct.top_p - 0.80f) < 0.001f);
    TEST_ASSERT(std::fabs(instruct.pres_pen - 1.5f) < 0.001f);

    // A field the request sets is its own, greedy or not.
    const SamplerCfg penalized = resolve_request_sampler({{"presence_penalty", 0.5f}}, config);
    TEST_ASSERT(penalized.temp == 0.0f);
    TEST_ASSERT(std::fabs(penalized.pres_pen - 0.5f) < 0.001f);
}

TEST_CASE(ServerUnitFixture, test_model_card_parses_default_sampling) {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "luce-mc-default-sampling-test";
    fs::remove_all(root);
    fs::create_directories(root / "share" / "model_cards");
    const auto write = [&](const char * stem, const char * mode) {
        std::ofstream((root / "share" / "model_cards" / (std::string(stem) + ".json")).string())
            << "{\"name\":\"" << stem << "\",\"source\":\"test\",\"verified_at\":\"2026-10-29\","
            << "\"max_tokens\":32768,\"default_sampling\":\"" << mode << "\","
            << "\"sampling\":{\"temperature\":1.0}}";
    };
    write("greedy-model", "greedy");
    write("sampled-model", "sampling");
    const auto greedy = luce::common::resolve_model_card("", "greedy-model", "qwen35", root.string());
    const auto sampled = luce::common::resolve_model_card("", "sampled-model", "qwen35", root.string());
    fs::remove_all(root);

    TEST_ASSERT(greedy.sampling.greedy && greedy.sampling_no_thinking.greedy);
    TEST_ASSERT(greedy.sampling.has_temperature && greedy.sampling.temperature == 1.0f);
    TEST_ASSERT(!sampled.sampling.greedy && !sampled.sampling_no_thinking.greedy);
}

TEST_CASE(ServerUnitFixture, test_require_messages_array_rejects_invalid) {
    const json valid = {{"messages", json::array({
        {{"role", "user"}, {"content", "hi"}},
    })}};
    TEST_ASSERT(require_messages_array(valid).size() == 1);

    const json invalid_bodies[] = {
        json::object(),                       // missing
        {{"messages", nullptr}},              // null
        {{"messages", "hi"}},                 // wrong type
        {{"messages", json::array()}},        // empty
    };
    for (const auto & body : invalid_bodies) {
        bool threw = false;
        try {
            require_messages_array(body);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }
}

TEST_CASE(ServerUnitFixture, test_max_output_alias_precedence_ignores_shadowed_invalid_value) {
    const json body = {
        {"max_tokens", 100},
        {"max_output_tokens", 200},
        {"max_completion_tokens", "invalid"},
    };

    TEST_ASSERT(resolve_max_output_tokens(body, 400) == 100);
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_output_tokens", 200}}, 400) == 200);
    TEST_ASSERT(resolve_max_output_tokens(json::object(), 400) == 400);

    // Explicit null fields represent unset optional fields (the OpenAI API
    // default) and must fall back to the default or lower-priority aliases.
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_tokens", nullptr}}, 400) == 400);
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_output_tokens", nullptr}}, 400) == 400);
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_completion_tokens", nullptr}}, 400) == 400);
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_tokens", nullptr},
                                   {"max_output_tokens", nullptr},
                                   {"max_completion_tokens", nullptr}}, 400) == 400);
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_tokens", nullptr},
                                   {"max_completion_tokens", 256}}, 400) == 256);
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_tokens", nullptr},
                                   {"max_output_tokens", 250},
                                   {"max_completion_tokens", 500}}, 400) == 250);

    // Unshadowed invalid types on selected aliases must throw json::type_error.
    bool threw = false;
    try {
        resolve_max_output_tokens({{"max_tokens", "invalid"}}, 400);
    } catch (const json::type_error &) {
        threw = true;
    }
    TEST_ASSERT(threw);

    threw = false;
    try {
        resolve_max_output_tokens({{"max_tokens", nullptr},
                                   {"max_completion_tokens", "invalid"}}, 400);
    } catch (const json::type_error &) {
        threw = true;
    }
    TEST_ASSERT(threw);

    // "Unlimited" sentinels from clients such as PocketPal must fall back
    // to the default rather than yielding a zero-token budget.
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_completion_tokens", -1}}, 400) == 400);
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_completion_tokens", 0}}, 400) == 400);
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_tokens", -1}}, 400) == 400);
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_output_tokens", -1}}, 400) == 400);
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_completion_tokens", 8}}, 400) == 8);

    // Boundary checks: INT_MAX, signed and unsigned values exceeding INT_MAX clamp safely.
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_tokens", std::numeric_limits<int>::max()}}, 400) ==
        std::numeric_limits<int>::max());
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_tokens", 3000000000LL}}, 400) ==
        std::numeric_limits<int>::max());
    TEST_ASSERT(
        resolve_max_output_tokens(
            {{"max_tokens", static_cast<std::uint64_t>(std::numeric_limits<int>::max()) + 1ULL}}, 400) ==
        std::numeric_limits<int>::max());

    // Floating-point inputs: integral values within range convert safely,
    // values exceeding INT_MAX clamp without overflow, non-positive values fall back
    // to default, and positive fractional or non-finite values throw json::type_error.
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_tokens", 1e100}}, 400) ==
        std::numeric_limits<int>::max());
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_tokens", 3000000000.0}}, 400) ==
        std::numeric_limits<int>::max());
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_tokens", 2048.0}}, 400) == 2048);
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_tokens", 0.0}}, 400) == 400);
    TEST_ASSERT(
        resolve_max_output_tokens({{"max_tokens", -1.0}}, 400) == 400);

    threw = false;
    try {
        resolve_max_output_tokens({{"max_tokens", 1.5}}, 400);
    } catch (const json::type_error &) {
        threw = true;
    }
    TEST_ASSERT(threw);

    threw = false;
    try {
        json j;
        j["max_tokens"] = std::numeric_limits<double>::infinity();
        resolve_max_output_tokens(j, 400);
    } catch (const json::type_error &) {
        threw = true;
    }
    TEST_ASSERT(threw);
}

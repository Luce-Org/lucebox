// Unit tests for server components (shard 4/8) — no GPU, no model files required.
#include "test_server_unit_common.hpp"

#if defined(LUCE_CHAT_GOLDEN_DIR)
#if !defined(_WIN32)  // socketpair()
// tool_choice "required" on Gemma 4: the grammar lets the reply open a call in the model's
// own format, not answer in text, and the call reads back. No other model may do that.
TEST_CASE(ServerUnitFixture, test_gemma_forced_call_grammar) {
    ChatGoldenTokenizer tok("", kGemmaControlTokens, kGemmaUserDefinedTokens);
    struct Capture : ScriptedReplyBackend {
        std::shared_ptr<OutputConstraint> constraint;
        GenerateResult generate_impl(const GenerateRequest & req, const DaemonIO & io) override {
            if (req.sampler.constraint) constraint = req.sampler.constraint->snapshot();
            return serve(req, io);
        }
    };
    for (const std::string arch : {"gemma4", "laguna"}) {
        auto backend_owner = std::make_unique<Capture>();
        Capture & backend = *backend_owner;
        backend.reply = tok.tokenizer.encode(
            "<|tool_call>call:read{path:<|\"|>/a b<|\"|>}<tool_call|>\nIt is made, whatever follows.<turn|>");
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config;
        config.arch = arch;
        config.max_ctx = 8192;
        config.prefix_cache_cap = 0;
        HttpServer server(engine, tok.tokenizer, config);
        server.set_chat_format(chat_format_for_arch(config.arch));
        TEST_ASSERT(SchedulerTestHarness::start_worker(server));
        const json body = {
            {"model", "test"}, {"max_tokens", 64}, {"tool_checks", false}, {"tool_choice", "required"},
            {"tools", json::array({{{"type", "function"}, {"function", {
                {"name", "read"}, {"parameters", {{"type", "object"}, {"properties", {
                    {"path", {{"type", "string"}}}}}}}}}}})},
            {"messages", json::array({{{"role", "user"}, {"content", "Read /a b."}}})}};
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        TEST_ASSERT(SchedulerTestHarness::route_body(server, sockets[0], "/v1/chat/completions", body.dump()));
        close(sockets[0]);
        std::string wire;
        char buf[4096];
        for (ssize_t n; (n = read(sockets[1], buf, sizeof(buf))) > 0;) wire.append(buf, (size_t) n);
        close(sockets[1]);
        const bool gemma = arch == "gemma4";
        TEST_ASSERT_MSG(backend.constraint != nullptr, wire);
        TEST_ASSERT_MSG(backend.constraint->allows(tok.tokenizer.token_to_id("<|tool_call>")) == gemma, arch);
        TEST_ASSERT_MSG(!backend.constraint->allows(tok.tokenizer.encode("I").front()), arch);
        const json response = json::parse(wire.substr(wire.find("\r\n\r\n") + 4));
        const json calls = response["choices"][0]["message"].value("tool_calls", json::array());
        TEST_ASSERT_MSG(calls.size() == (gemma ? 1u : 0u), arch + ": " + response.dump());
        if (gemma) TEST_ASSERT(calls[0]["function"]["arguments"] == "{\"path\":\"/a b\"}");
    }
}

// What the client gets of a reply that holds tool tokens.
TEST_CASE(ServerUnitFixture, test_gemma_reply_tool_tokens) {
    std::vector<std::string> user_defined = kGemmaUserDefinedTokens;
    user_defined.push_back("<table>");
    ChatGoldenTokenizer tok("", kGemmaControlTokens, user_defined);
    const json tools = json::array({{{"type", "function"}, {"function", {
        {"name", "bash"}, {"parameters", {{"type", "object"}, {"properties", {
            {"command", {{"type", "string"}}}}}}}}}}});
    const auto call_with = [](const std::string & command) {
        return "<|tool_call>call:bash{command:<|\"|>" + command + "<|\"|>}<tool_call|>";
    };
    const std::string call = call_with("ls"), end = "<|tool_response>";
    const std::string thinking = "<|channel>thought\nNot " + call + " yet.\n<channel|>";
    const std::string marked = "  <table>\n'<|turn>' <|tool_call>a <channel|>\n";
    const std::string unclosed = "Not <|tool_call>call:bash{command:<|\"|>ls yet.\n";
    enum : unsigned { kNoTools = 1, kNoCalls = 2, kForced = 4, kOtherModel = 8 };
    struct Row {
        const char * name;
        std::string reply;
        unsigned request;
        std::vector<std::string> commands;
        std::string text, reasoning;
        bool lost = false;  // tool checks ask for the call again
    };
    for (const Row & row : std::vector<Row>{
             {"text, then a call", "Let me look. " + call + end, 0, {"ls"}, "Let me look. ", ""},
             {"a stray quote, then a call", "Let me<|\"|> look. " + call + end, 0, {"ls"}, "Let me look. ", ""},
             {"a call, then text", call + "I list them first." + end, 0, {"ls"}, "I list them first.", ""},
             {"text between two", "First:\n" + call + "\nThen:\n" + call + end, 0, {"ls", "ls"}, "First:\nThen:", ""},
             {"a string with white space and markers", call_with(marked) + end, 0, {marked}, "", ""},
             {"a tool's name in tags ahead of it", "A <bash> tag. " + call_with(" ls\n") + end, 0,
              {" ls\n"}, "A <bash> tag. ", ""},
             {"the same in the thinking", "<|channel>thought\nA <bash> tag.\n<channel|>" + call_with(" ls\n") + end, 0,
              {" ls\n"}, "", "thought\nA <bash> tag.\n"},
             {"made in the thinking", "<|channel>thought\nI list them." + call + end, 0, {"ls"}, "", "thought\nI list them."},
             {"JSON in it", R"(<|tool_call>{"name": "bash", "arguments": {"command": "ls"}}<tool_call|>)" + end, 0,
              {"ls"}, "", ""},
             {"JSON in it, on a line of its own",
              "<|tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n<tool_call|>" + end, 0,
              {"ls"}, "", ""},
             {"cut off", "I list them." + call.substr(0, call.size() - 14), 0, {}, "I list them.", "", true},
             {"the second one cut off", call + call.substr(0, call.size() - 14), 0, {"ls"}, "", ""},
             // A call that a reply quotes is not made, and nothing of the reply is lost.
             {"quoted", "With " + call + " I list files.<turn|>", 0, {}, "With " + call + " I list files.", ""},
             {"quoted, schematic", "It is <|tool_call>call:NAME{key:value, ...}<tool_call|>. The server runs it.<turn|>",
              0, {}, "It is <|tool_call>call:NAME{key:value, ...}<tool_call|>. The server runs it.", ""},
             {"quoted in the thinking, then text", thinking + "Done.<turn|>", 0, {}, "Done.",
              "thought\nNot " + call + " yet.\n"},
             {"quoted in the thinking, then a call", thinking + call + end, 0, {"ls"}, "",
              "thought\nNot " + call + " yet.\n"},
             {"quoted in the thinking, cut off", "<|channel>thought\nNot " + call + " yet", 0, {}, "",
              "thought\nNot " + call + " yet"},
             {"quoted in the thinking, nothing behind it", "<|channel>thought\nNot " + call + " yet.\n<channel|>" + end, 0, {}, "",
              "thought\nNot " + call + " yet.\n"},
             {"quoted in the thinking, which hands over", "<|channel>thought\nNot " + call + " yet." + end, 0, {}, "",
              "thought\nNot " + call + " yet."},
             {"quoted without its end", "<|channel>thought\n" + unclosed + "<channel|>Done<|\"|>.<turn|>", 0, {}, "Done.",
              "thought\n" + unclosed},
             {"its opening alone", "<|channel>thought\nNot <|tool_call><channel|>Done.<turn|>", 0, {}, "Done.", "thought\nNot "},
             {"quoted without its end, then a call", "<|channel>thought\n" + unclosed + "<channel|>" + call + end, 0,
              {"ls"}, "", "thought\n" + unclosed},
             // tool_choice "required" leaves no doubt about a call, unless it is part of the thinking.
             {"forced, then text", call + "\n\nLet me check.<turn|>", kForced, {"ls"}, "Let me check.", ""},
             {"forced, but quoted", "<|channel>thought\nNot " + call + " yet", kForced, {}, "",
              "thought\nNot " + call + " yet"},
             // Elsewhere these tokens are markers like any other.
             {"stray tokens", "The token <|tool_call> opens a <|\"|>call<|\"|><tool_call|>.<turn|>", 0, {},
              "The token  opens a call.", ""},
             {"no tools", "A " + call + "B<turn|>", kNoTools, {}, "A call:bash{command:ls}B", ""},
             // tool_choice "none": a call that is made anyway is dropped, a quoted one is text.
             {"not allowed", "A " + call + end, kNoCalls, {}, "A ", ""},
             {"not allowed, but quoted", "A " + call + "B<turn|>", kNoCalls, {}, "A " + call + "B", ""},
             // At a \x01 the reply spells a marker with other tokens.
             {"spelled out, then a call", "It reads <|tool\x01_call>call:bash{command:x}<tool\x01_call|>. " + call + end, 0,
              {"ls"}, "It reads <|tool_call>call:bash{command:x}<tool_call|>. ", ""},
             {"spelled out in another model's call",
              "{\"name\": \"bash\", \"arguments\": {\"command\": \"<|tool\x01_call>call:x{}\"}}",
              kOtherModel, {"<|tool_call>call:x{}"}, "", ""},
         }) {
        std::vector<int32_t> ids;
        for (size_t at = 0, mark; at <= row.reply.size(); at = mark + 1) {
            mark = std::min(row.reply.find('\x01', at), row.reply.size());
            for (const int32_t id : tok.tokenizer.encode(row.reply.substr(at, mark - at))) ids.push_back(id);
        }
        for (const bool stream : {false, true}) {
            SseEmitter emitter(ApiFormat::OPENAI_CHAT, "id", "model", 1,
                               row.request & kNoTools ? json::array() : tools, nullptr, {}, false,
                               !(row.request & kNoCalls));
            emitter.set_think_tags_are_tokens(true);
            emitter.set_gemma_tool_calls(!(row.request & kOtherModel), (row.request & kForced) != 0);
            // Without a stream the server classifies the tokens as they come, then again.
            for (const int32_t id : ids) {
                std::string piece;
                const TokenDelivery delivery = classify_generated_token(tok.tokenizer, emitter, id, piece);
                if (stream && delivery != TokenDelivery::kSkip) {
                    emitter.emit_token(piece, delivery == TokenDelivery::kThinkTag);
                }
            }
            if (stream) {
                emitter.emit_finish((int) ids.size(), nullptr, 4096, true);
            } else {
                feed_non_streaming_tokens(ids, tok.tokenizer, emitter, 4096, /*ignore_eos=*/false);
            }
            const std::string name = row.name + std::string(stream ? ", streamed" : "");
            std::vector<std::string> commands;
            for (const ToolCall & made : emitter.tool_calls()) {
                commands.push_back(json::parse(made.arguments).value("command", "?"));
            }
            TEST_ASSERT_MSG(commands == row.commands, name + ": " + json(commands).dump());
            TEST_ASSERT_MSG(emitter.accumulated_text() == row.text, name + ": " + emitter.accumulated_text());
            TEST_ASSERT_MSG(emitter.reasoning_text() == row.reasoning, name + ": " + emitter.reasoning_text());
            TEST_ASSERT_MSG(emitter.dropped_tool_call() == row.lost, name);
        }
    }
}

// Tool checks (on by default) serve a request through inner requests; their prompt must still
// show the tools in the client's key order, as the official template does.
TEST_CASE(ServerUnitFixture, test_chat_codec_tool_checks_keep_tool_order) {
    ChatGoldenTokenizer tok("", kQwenControlTokens, kQwenUserDefinedTokens);
    const auto corpus = read_chat_golden<nlohmann::ordered_json>("cases.json");
    auto backend_owner = std::make_unique<ScriptedReplyBackend>();
    ScriptedReplyBackend & backend = *backend_owner;
    backend.reply = tok.tokenizer.encode("\n</think>\n\nDone.");
    backend.reply.push_back(tok.tokenizer.eos_chat_id());
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 32768;
    config.prefix_cache_cap = 0;
    config.chat_codec = "qwen3.8";
    TEST_ASSERT(config.tool_checks);
    HttpServer server(engine, tok.tokenizer, config);
    server.set_chat_format(chat_format_for_arch(config.arch));
    TEST_ASSERT(SchedulerTestHarness::start_worker(server));
    // "read" lists path before offset; sorted keys would put offset first.
    nlohmann::ordered_json body = {{"model", "test"}, {"max_tokens", 64}, {"tools", corpus["tools"]},
                                   {"messages", {{{"role", "user"}, {"content", "Read /a."}}}}};
    int sockets[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    TEST_ASSERT(SchedulerTestHarness::route_body(server, sockets[0], "/v1/chat/completions", body.dump()));
    close(sockets[0]);
    std::string wire;
    char buf[4096];
    for (ssize_t n; (n = read(sockets[1], buf, sizeof(buf))) > 0;) wire.append(buf, (size_t) n);
    close(sockets[1]);
    TEST_ASSERT_MSG(!backend.prompts.empty(), wire.substr(0, 300));
    const std::string prompt = tok.tokenizer.decode(backend.prompts.front());
    TEST_ASSERT_MSG(prompt.find("\"properties\": {\"path\": {\"type\": \"string\"}, \"offset\"") != std::string::npos,
                    prompt);
}

// OpenAI's schema allows null for these, so a client that sends every field must
// be served as if it had left them out.
TEST_CASE(ServerUnitFixture, test_http_null_optional_request_fields_count_as_omitted) {
    ChatGoldenTokenizer tok("", kQwenControlTokens, kQwenUserDefinedTokens);
    auto backend_owner = std::make_unique<ScriptedReplyBackend>();
    ScriptedReplyBackend & backend = *backend_owner;
    backend.reply = tok.tokenizer.encode("\n</think>\n\nDone.");
    backend.reply.push_back(tok.tokenizer.eos_chat_id());
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 32768;
    config.prefix_cache_cap = 0;
    config.chat_codec = "qwen3.8";
    HttpServer server(engine, tok.tokenizer, config);
    server.set_chat_format(chat_format_for_arch(config.arch));
    TEST_ASSERT(SchedulerTestHarness::start_worker(server));

    const auto serve = [&](const std::string & path, json body) {
        body["model"] = "test";
        body["max_tokens"] = 64;
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        TEST_ASSERT(SchedulerTestHarness::route_body(server, sockets[0], path, body.dump()));
        close(sockets[0]);
        std::string wire;
        char buf[4096];
        for (ssize_t n; (n = read(sockets[1], buf, sizeof(buf))) > 0;) wire.append(buf, (size_t) n);
        close(sockets[1]);
        TEST_ASSERT_MSG(wire.rfind("HTTP/1.1 200", 0) == 0, body.dump() + " -> " + wire);
    };

    const json messages = {{{"role", "user"}, {"content", "hi"}}};
    const json tools = {{{"type", "function"}, {"function", {{"name", "read"},
        {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}}};
    serve("/v1/chat/completions", {{"messages", messages}, {"stream", nullptr}});
    // Requests with tools go through the tool checks, which read "stream" again.
    serve("/v1/chat/completions", {{"messages", messages}, {"stream", nullptr}, {"tools", tools}});
    serve("/v1/responses", {{"input", "hi"}, {"reasoning", {{"effort", nullptr}}}});
}

// End-to-end repro of #1196: malformed tools entries (null name / null array
// entries) with tool_choice="required" must be filtered at HTTP intake rather
// than forcing a GBNF tool constraint or throwing on the serving worker.
TEST_CASE(ServerUnitFixture, test_http_chat_completions_tolerates_malformed_tools_repro_1196) {
    ChatGoldenTokenizer tok("", kQwenControlTokens, kQwenUserDefinedTokens);
    struct Capture : ScriptedReplyBackend {
        std::shared_ptr<OutputConstraint> constraint;
        GenerateResult generate_impl(const GenerateRequest & req, const DaemonIO & io) override {
            constraint = req.sampler.constraint ? req.sampler.constraint->snapshot() : nullptr;
            return serve(req, io);
        }
    };
    auto backend_owner = std::make_unique<Capture>();
    Capture & backend = *backend_owner;
    backend.reply = tok.tokenizer.encode("Hi!");
    backend.reply.push_back(tok.tokenizer.eos_chat_id());
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 32768;
    config.prefix_cache_cap = 0;
    config.chat_codec = "qwen3.8";
    HttpServer server(engine, tok.tokenizer, config);
    server.set_chat_format(chat_format_for_arch(config.arch));
    TEST_ASSERT(SchedulerTestHarness::start_worker(server));

    const auto post = [&](const nlohmann::ordered_json & body) -> std::string {
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        TEST_ASSERT(SchedulerTestHarness::route_body(
            server, sockets[0], "/v1/chat/completions", body.dump()));
        close(sockets[0]);
        std::string wire;
        char buf[4096];
        for (ssize_t n; (n = read(sockets[1], buf, sizeof(buf))) > 0;) {
            wire.append(buf, (size_t) n);
        }
        close(sockets[1]);
        return wire;
    };

    // Exact #1196 payload (non-streaming and streaming): zero valid tools survive
    // intake sanitization, so no GBNF grammar is attached and the reply succeeds.
    for (const bool stream : {false, true}) {
        const nlohmann::ordered_json body = {
            {"model", "test"},
            {"max_tokens", 32},
            {"stream", stream},
            {"tool_checks", false},
            {"tool_choice", "required"},
            {"tools", nlohmann::ordered_json::array({
                nullptr,
                {{"type", "function"},
                 {"function", {{"name", nullptr}, {"parameters", {{"type", "object"}}}}}},
            })},
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
        };
        const std::string wire = post(body);
        TEST_ASSERT_MSG(wire.rfind("HTTP/1.1 200 OK", 0) == 0, wire.substr(0, 300));
        TEST_ASSERT(backend.constraint == nullptr);
        if (!stream) {
            const json resp = json::parse(wire.substr(wire.find("\r\n\r\n") + 4));
            TEST_ASSERT(resp["choices"][0]["message"]["content"] == "Hi!");
        } else {
            TEST_ASSERT(wire.find("Hi!") != std::string::npos);
            TEST_ASSERT(wire.find("data: [DONE]") != std::string::npos);
        }
    }

    // Mixed valid + malformed tools: invalid entries are dropped while the valid
    // tool keeps its client key order and still enforces tool_choice="required".
    backend.prompts.clear();
    backend.reply = tok.tokenizer.encode(
        "<tool_call>\n<function=read>\n<parameter=path>\n/a\n</parameter>\n</function>\n</tool_call>");
    backend.reply.push_back(tok.tokenizer.eos_chat_id());
    const nlohmann::ordered_json mixed = nlohmann::ordered_json::parse(R"({
        "model": "test",
        "max_tokens": 64,
        "stream": false,
        "tool_checks": false,
        "tool_choice": "required",
        "tools": [
            null,
            {"type": "function", "function": {"name": null, "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}}}}}
        ],
        "messages": [{"role": "user", "content": "Read /a"}]
    })");
    const std::string mixed_wire = post(mixed);
    TEST_ASSERT_MSG(mixed_wire.rfind("HTTP/1.1 200 OK", 0) == 0, mixed_wire.substr(0, 300));
    TEST_ASSERT(backend.constraint != nullptr);
    TEST_ASSERT(!backend.prompts.empty());
    const std::string rendered_prompt = tok.tokenizer.decode(backend.prompts.back());
    TEST_ASSERT_MSG(rendered_prompt.find("\"name\": null") == std::string::npos, rendered_prompt);
    TEST_ASSERT_MSG(rendered_prompt.find("\"properties\": {\"path\": {\"type\": \"string\"}, \"offset\"") != std::string::npos,
                    rendered_prompt);
    const json mixed_resp = json::parse(mixed_wire.substr(mixed_wire.find("\r\n\r\n") + 4));
    const json & msg = mixed_resp["choices"][0]["message"];
    TEST_ASSERT_MSG(msg.contains("tool_calls") && msg["tool_calls"].size() == 1, mixed_resp.dump());
    TEST_ASSERT(msg["tool_calls"][0]["function"]["name"] == "read");
}

TEST_CASE(ServerUnitFixture, test_default_reasoning_effort_applies_with_tool_checks) {
    ChatGoldenTokenizer tok("", kQwenControlTokens, kQwenUserDefinedTokens);
    const auto corpus = read_chat_golden<nlohmann::ordered_json>("cases.json");
    auto backend_owner = std::make_unique<ScriptedReplyBackend>();
    ScriptedReplyBackend & backend = *backend_owner;
    backend.reply = tok.tokenizer.encode("Done.");
    backend.reply.push_back(tok.tokenizer.eos_chat_id());
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 32768;
    config.prefix_cache_cap = 0;
    config.chat_codec = "qwen3.8";
    config.default_reasoning_effort = "none";
    TEST_ASSERT(config.tool_checks);
    HttpServer server(engine, tok.tokenizer, config);
    server.set_chat_format(chat_format_for_arch(config.arch));
    TEST_ASSERT(SchedulerTestHarness::start_worker(server));

    const auto run_chat = [&](const nlohmann::ordered_json & body) -> std::string {
        const size_t before = backend.prompts.size();
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        TEST_ASSERT(SchedulerTestHarness::route_body(server, sockets[0], "/v1/chat/completions", body.dump()));
        close(sockets[0]);
        char buf[4096];
        while (read(sockets[1], buf, sizeof(buf)) > 0) {}
        close(sockets[1]);
        TEST_ASSERT(backend.prompts.size() > before);
        return tok.tokenizer.decode(backend.prompts[before]);
    };

    // Without explicit reasoning fields, tool checks must honor --reasoning-effort none.
    const std::string default_none_prompt = run_chat({
        {"model", "test"},
        {"max_tokens", 64},
        {"tools", corpus["tools"]},
        {"messages", {{{"role", "user"}, {"content", "Read /a."}}}},
    });
    TEST_ASSERT_MSG(
        default_none_prompt.find("<|im_start|>assistant\n<think>\n\n</think>\n\n") != std::string::npos,
        default_none_prompt);

    // An explicit client choice still overrides --reasoning-effort none under tool checks.
    const std::string explicit_high_prompt = run_chat({
        {"model", "test"},
        {"max_tokens", 64},
        {"reasoning_effort", "high"},
        {"tools", corpus["tools"]},
        {"messages", {{{"role", "user"}, {"content", "Read /a."}}}},
    });
    TEST_ASSERT_MSG(
        explicit_high_prompt.find("<|im_start|>assistant\n<think>\n\n</think>\n\n") == std::string::npos,
        explicit_high_prompt);
}

// The template's tags spelled in what a request carries (a file in a tool
// result, earlier reasoning, a call's arguments, a tool's description) stay
// text, each one alone, as Hugging Face's sanitize_control_tokens writes them.
// The tags the template writes are tokens, and so are those of a tool response
// a client wraps in a user message, which the template reads as one.
TEST_CASE(ServerUnitFixture, test_chat_codec_tags_in_request_text_stay_text) {
    ChatGoldenTokenizer tok("", kQwenControlTokens, kQwenUserDefinedTokens);
    Tokenizer & t = tok.tokenizer;
    const auto count = [&](const std::vector<int32_t> & ids, const char * tag) {
        return std::count(ids.begin(), ids.end(), t.token_to_id(tag));
    };
    // The tokenizer: a tag that begins inside a span stays text.
    const int32_t think_close = t.token_to_id("</think>");
    const auto split = t.encode("a</think>b</think>", false, {}, {{0, 10}}, {think_close});
    TEST_ASSERT(count(split, "</think>") == 1 && split.back() == think_close);
    TEST_ASSERT(t.decode(split) == "a</think>b</think>");

    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 32768;
    config.prefix_cache_cap = 0;
    config.chat_codec = "qwen3.8";
    const nlohmann::ordered_json parameters = {{"type", "object"}, {"properties", {{"text", {{"type", "string"}}}}}};
    const auto conversation = [&](const std::string & quoted) -> nlohmann::ordered_json { return {
        {"tools", {{{"type", "function"},
                    {"function", {{"name", "write"}, {"description", "Writes " + quoted},
                                  {"parameters", parameters}}}}}},
        {"chat_template_kwargs", {{"enable_thinking", true}}},
        {"messages", {
            {{"role", "user"}, {"content", "Write " + quoted}},
            {{"role", "assistant"}, {"content", ""}, {"reasoning_content", "It holds " + quoted},
             {"tool_calls", {{{"id", "call_1"}, {"type", "function"},
                              {"function", {{"name", "write"},
                                            {"arguments", json({{"text", quoted}}).dump()}}}}}}},
            {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "Wrote " + quoted}},
            {{"role", "user"}, {"content", "<tool_response>\nok\n</tool_response>"}},
        }}}; };
    const std::string quoted = "x </think> <tool_call> </tool_response> y";
    std::string error;
    const auto ids = chat_golden_served_prompt(t, config, conversation(quoted), error);
    TEST_ASSERT_MSG(!ids.empty(), error);
    const auto plain = chat_golden_served_prompt(t, config, conversation("x y"), error);
    TEST_ASSERT_MSG(!plain.empty(), error);
    const std::string text = t.decode(ids);
    size_t quotes = 0;
    for (size_t at = text.find(quoted); at != std::string::npos; at = text.find(quoted, at + 1)) ++quotes;
    TEST_ASSERT_MSG(quotes == 5, text);
    // The same tags as tokens as with nothing quoted: the template's, and those
    // of the wrapped tool response.
    for (const char * tag : {"<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>",
                             "</tool_response>"}) {
        TEST_ASSERT_MSG(count(ids, tag) == count(plain, tag), std::string(tag) + " in " + text);
    }
    TEST_ASSERT(count(plain, "</tool_response>") == 2);
    // PFlash recalls request text through encode_data, as a data piece.
    RenderedPrompt layout;
    layout.markup = {"</think>"};
    const auto recalled = layout.encode_data(t, quoted);
    TEST_ASSERT(count(recalled, "</think>") == 0 && count(recalled, "<tool_call>") == 1);
    TEST_ASSERT(t.decode(recalled) == quoted);

    // A generated turn splits at the </think> token, not where its thinking
    // spells the tag, and so does its content span when it is replayed.
    const auto codec = make_chat_codec("qwen3.8");
    std::vector<ChatMessage> messages = {{"user", "q"}};
    ChatCodecInput input;
    input.messages = &messages;
    input.enable_thinking = true;
    RenderedPrompt prompt;
    TEST_ASSERT(codec->render(input, prompt, error));
    const std::string reasoning = "Quote </think> Done. here.";
    std::vector<int32_t> generated = t.encode(reasoning, false, {}, {{0, reasoning.size()}}, {think_close});
    generated.push_back(think_close);
    const auto answer = t.encode("\n\nDone.");
    generated.insert(generated.end(), answer.begin(), answer.end());
    ChatMessage message;
    TurnMemory::Turn turn;
    TEST_ASSERT(codec->generated_turn(prompt.text(), prompt.tokens(t), generated, t, json(), message, turn));
    TEST_ASSERT_MSG(message.reasoning_content == reasoning, message.reasoning_content);
    TEST_ASSERT_MSG(message.content == "Done.", message.content);
    TurnMemory memory;
    turn.context = prompt.context;
    memory.remember(message, turn);
    messages = {{"user", "q"}, message, {"user", "next"}};
    input.memory = &memory;
    TEST_ASSERT(codec->render(input, prompt, error));
    const std::string replayed = prompt.text();
    const PromptSpan content = prompt.messages[1].content;
    TEST_ASSERT_MSG(content.begin == replayed.rfind("Done.") && content.end == content.begin + 5, replayed);

    // Qwen4Codec::generated_turn splits at the structural <tool_call> control token,
    // so literal mentions of "<tool_call>" in ordinary text stay content and do not prevent replay.
    {
        const auto q4 = make_chat_codec("qwen4");
        const int32_t tc_open  = t.token_to_id("<tool_call>");
        const int32_t tc_close = t.token_to_id("</tool_call>");
        TEST_ASSERT(tc_open >= 0 && tc_close >= 0);
        const nlohmann::ordered_json q4_tools = nlohmann::ordered_json::parse(
            R"([{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])");
        const json q4_tools_plain = json::parse(q4_tools.dump());
        std::vector<ChatMessage> q4_msgs = {{"user", "Explain tool calls"}};
        ChatCodecInput q4_in;
        q4_in.messages = &q4_msgs;
        q4_in.tools = &q4_tools;
        q4_in.enable_thinking = true;
        RenderedPrompt q4_prompt;
        TEST_ASSERT(q4->render(q4_in, q4_prompt, error));

        // Case 1: literal "<tool_call>" spelled with ordinary text tokens only (no control token).
        const std::string literal_reply = "The <tool_call> tag starts a call.";
        std::vector<int32_t> gen1 = {think_close};
        const auto lit_ids = t.encode(literal_reply, false, {}, {{0, literal_reply.size()}}, {tc_open, tc_close});
        gen1.insert(gen1.end(), lit_ids.begin(), lit_ids.end());
        ChatMessage m1;
        TurnMemory::Turn t1;
        TEST_ASSERT(q4->generated_turn(q4_prompt.text(), q4_prompt.tokens(t), gen1, t, q4_tools_plain, m1, t1));
        TEST_ASSERT_MSG(m1.content == literal_reply, m1.content);
        TEST_ASSERT(m1.tool_calls.empty());

        // Case 2: literal "<tool_call>" before a real structural <tool_call> control token.
        std::vector<int32_t> gen2 = gen1;
        gen2.push_back(tc_open);
        const auto call_body = t.encode("\n<function=read>\n<parameter=path>\n/a\n</parameter>\n</function>\n");
        gen2.insert(gen2.end(), call_body.begin(), call_body.end());
        gen2.push_back(tc_close);
        ChatMessage m2;
        TurnMemory::Turn t2;
        TEST_ASSERT(q4->generated_turn(q4_prompt.text(), q4_prompt.tokens(t), gen2, t, q4_tools_plain, m2, t2));
        TEST_ASSERT_MSG(m2.content == literal_reply, m2.content);
        TEST_ASSERT(m2.tool_calls.size() == 1 && m2.tool_calls[0].name == "read");
        TEST_ASSERT(m2.tool_calls[0].arguments.dump() == R"({"path":"/a"})");
    }

    // DeepSeek shows the tags in message text as text too.
    ChatGoldenTokenizer ds("", {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"},
                           {"<｜User｜>", "<｜Assistant｜>", "<｜System｜>", "<think>", "</think>", "｜DSML｜"});
    ServerConfig ds_config;
    ds_config.arch = "deepseek41";
    ds_config.max_ctx = 32768;
    ds_config.prefix_cache_cap = 0;
    ds_config.chat_codec = "deepseek4.1";
    const auto ds_prompt = [&](const std::string & quoted) {
        nlohmann::ordered_json body = {{"chat_template_kwargs", {{"enable_thinking", true}}},
                                       {"messages", {{{"role", "user"}, {"content", "Explain " + quoted}}}}};
        return chat_golden_served_prompt(ds.tokenizer, ds_config, body, error);
    };
    const auto ds_quoted = ds_prompt("x </think> <think> y");
    const auto ds_plain = ds_prompt("x y");
    TEST_ASSERT_MSG(!ds_quoted.empty() && !ds_plain.empty(), error);
    for (const char * tag : {"<think>", "</think>"}) {
        const int32_t id = ds.tokenizer.token_to_id(tag);
        TEST_ASSERT_MSG(std::count(ds_quoted.begin(), ds_quoted.end(), id) ==
                        std::count(ds_plain.begin(), ds_plain.end(), id),
                        std::string(tag) + " in " + ds.tokenizer.decode(ds_quoted));
    }
}

// An empty reply (the model ended its turn inside its thinking) is drawn
// again, the same request without a note, up to twice.
TEST_CASE(ServerUnitFixture, test_tool_checks_redraw_empty_reply) {
    ChatGoldenTokenizer tok("", kQwenControlTokens, kQwenUserDefinedTokens);
    Tokenizer & t = tok.tokenizer;
    struct QueuedReplyBackend : ScriptedReplyBackend {
        std::vector<std::vector<int32_t>> replies;
        size_t next = 0;
        void advance() {
            if (next < replies.size()) reply = replies[next++];
        }
        GenerateResult generate_impl(const GenerateRequest & req, const DaemonIO & io) override {
            advance();
            return ScriptedReplyBackend::generate_impl(req, io);
        }
        GenerateResult restore_and_generate_impl(int slot, const GenerateRequest & req,
                                                 const DaemonIO & io) override {
            advance();
            return ScriptedReplyBackend::restore_and_generate_impl(slot, req, io);
        }
    };
    const auto turn = [&](const std::string & text) {
        auto ids = t.encode(text);
        ids.push_back(t.eos_chat_id());
        return ids;
    };
    const auto run = [&](std::vector<std::vector<int32_t>> replies, std::vector<std::vector<int32_t>> & prompts) {
        auto owner = std::make_unique<QueuedReplyBackend>();
        QueuedReplyBackend & backend = *owner;
        backend.replies = std::move(replies);
        LuceEngine engine(std::move(owner));
        ServerConfig config;
        config.arch = "qwen35";
        config.max_ctx = 32768;
        config.prefix_cache_cap = 0;
        config.chat_codec = "qwen3.8";
        TEST_ASSERT(config.tool_checks);
        HttpServer server(engine, t, config);
        server.set_chat_format(chat_format_for_arch(config.arch));
        TEST_ASSERT(SchedulerTestHarness::start_worker(server));
        const nlohmann::ordered_json tools = {{{"type", "function"},
            {"function", {{"name", "write"}, {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}}};
        nlohmann::ordered_json body = {{"model", "test"}, {"max_tokens", 64}, {"tools", tools},
                                       {"messages", {{{"role", "user"}, {"content", "Write a.txt."}}}}};
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        TEST_ASSERT(SchedulerTestHarness::route_body(server, sockets[0], "/v1/chat/completions", body.dump()));
        close(sockets[0]);
        std::string wire;
        char buf[4096];
        for (ssize_t n; (n = read(sockets[1], buf, sizeof(buf))) > 0;) wire.append(buf, (size_t) n);
        close(sockets[1]);
        prompts = backend.prompts;
        const size_t at = wire.find("\r\n\r\n");
        return at == std::string::npos ? json() : json::parse(wire.substr(at + 4), nullptr, false);
    };

    std::vector<std::vector<int32_t>> prompts;
    json response = run({turn("I'll write it."), turn("\n</think>\n\nDone.")}, prompts);
    TEST_ASSERT_MSG(prompts.size() == 2 && prompts[0] == prompts[1], response.dump());
    TEST_ASSERT_MSG(response["choices"][0]["message"]["content"] == "Done.", response.dump());

    response = run({turn("I'll write it."), turn("Still thinking."), turn("And more."), turn("\n</think>\n\nLate.")},
                   prompts);
    TEST_ASSERT_MSG(prompts.size() == 3, response.dump());
    TEST_ASSERT_MSG(tool_checks::empty_reply(response), response.dump());
}

// The same with the deepseek4.1 codec: the reply in DSML, its reasoning ending in spaces. The
// encoder keeps every character, so only the reasoning exactly as the server sent it matches.
TEST_CASE(ServerUnitFixture, test_chat_codec_turn_memory_deepseek41) {
    ChatGoldenTokenizer tok("", {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"},
                            {"<｜User｜>", "<｜Assistant｜>", "<｜System｜>", "<think>", "</think>", "｜DSML｜"});
    const int32_t eos = tok.tokenizer.token_to_id("<｜end▁of▁sentence｜>");
    const auto corpus = read_chat_golden<nlohmann::ordered_json>("cases.json");
    auto backend_owner = std::make_unique<ScriptedReplyBackend>();
    ScriptedReplyBackend & backend = *backend_owner;
    const std::string reply_text =
        "Plan.  </think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n"
        "<｜DSML｜ parameter name=\"path\" string=\"true\">/a</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"offset\" string=\"false\">3</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    const auto reply = tok.tokenizer.encode(reply_text);
    backend.reply = reply;
    backend.reply.push_back(eos);
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "deepseek41";
    config.max_ctx = 32768;
    config.prefix_cache_cap = 0;
    config.chat_codec = "deepseek4.1";
    HttpServer server(engine, tok.tokenizer, config);
    server.set_chat_format(chat_format_for_arch(config.arch));
    TEST_ASSERT(SchedulerTestHarness::start_worker(server));
    const auto send = [&](const nlohmann::ordered_json & messages) {
        nlohmann::ordered_json body = {{"model", "test"}, {"max_tokens", 64}, {"tool_checks", false},
                                       {"messages", messages}, {"tools", corpus["tools"]},
                                       {"chat_template_kwargs", {{"enable_thinking", true}}}};
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        TEST_ASSERT(SchedulerTestHarness::route_body(server, sockets[0], "/v1/chat/completions", body.dump()));
        close(sockets[0]);
        std::string wire;
        char buf[4096];
        for (ssize_t n; (n = read(sockets[1], buf, sizeof(buf))) > 0;) wire.append(buf, (size_t) n);
        close(sockets[1]);
        return json::parse(wire.substr(wire.find("\r\n\r\n") + 4));
    };
    const nlohmann::ordered_json user = {{"role", "user"}, {"content", "Read /a from line 3."}};
    const json first = send(nlohmann::ordered_json::array({user}));
    const json & message = first["choices"][0]["message"];
    TEST_ASSERT_MSG(message.contains("tool_calls") && message["tool_calls"].size() == 1, first.dump());
    const auto & call = message["tool_calls"][0];
    TEST_ASSERT_MSG(call["function"]["arguments"] == "{\"path\":\"/a\",\"offset\":3}", call.dump());
    const std::vector<int32_t> prompt = backend.prompts.back();

    const auto echo = [&](const std::string & arguments, const char * reasoning,
                          const char * content = nullptr) {
        nlohmann::ordered_json assistant = {
            {"role", "assistant"}, {"content", content ? nlohmann::ordered_json(content) : nullptr},
            {"tool_calls", {{{"id", call["id"]}, {"type", "function"},
                             {"function", {{"name", "read"}, {"arguments", arguments}}}}}}};
        if (reasoning) assistant["reasoning_content"] = reasoning;
        send(nlohmann::ordered_json::array(
            {user, assistant, {{"role", "tool"}, {"tool_call_id", call["id"]}, {"content", "line 3"}}}));
        return backend.prompts.back();
    };
    std::vector<int32_t> generated = prompt;
    generated.insert(generated.end(), reply.begin(), reply.end());
    const auto continues_generation = [&](const std::vector<int32_t> & next) {
        return next.size() > generated.size() && std::equal(generated.begin(), generated.end(), next.begin()) &&
               next[generated.size()] == eos;
    };
    TEST_ASSERT_MSG(continues_generation(echo(call["function"]["arguments"], nullptr)),
                    tok.tokenizer.decode(backend.prompts.back()));
    TEST_ASSERT_MSG(message["reasoning_content"] == "Plan.  ", first.dump());
    TEST_ASSERT(continues_generation(echo(call["function"]["arguments"], "Plan.  ")));
    // Edge whitespace does not count: an API reply does not carry the model's edges.
    TEST_ASSERT(continues_generation(echo(call["function"]["arguments"], "Plan.")));
    TEST_ASSERT(continues_generation(echo(call["function"]["arguments"], nullptr, " ")));
    auto edited = echo(call["function"]["arguments"], "");
    TEST_ASSERT(!continues_generation(edited));
    TEST_ASSERT(tok.tokenizer.decode(edited).find("<think></think>") != std::string::npos);
    edited = echo("{\"path\":\"/b\",\"offset\":3}", nullptr);
    TEST_ASSERT(!continues_generation(edited));
    TEST_ASSERT(tok.tokenizer.decode(edited).find("string=\"true\">/b</｜DSML｜ parameter>") != std::string::npos);
    edited = echo(call["function"]["arguments"], "Another plan.");
    TEST_ASSERT(!continues_generation(edited));
    TEST_ASSERT(tok.tokenizer.decode(edited).find("<think>Another plan.</think>") != std::string::npos);

    // Text before the calls: the reply carries it without the model's edges,
    // and an echo of the reply as sent still gets the generated turn.
    const std::string with_text = "Plan.</think>\n\nLet me check." + reply_text.substr(reply_text.find("\n\n<"));
    const auto reply2 = tok.tokenizer.encode(with_text);
    backend.reply = reply2;
    backend.reply.push_back(eos);
    const nlohmann::ordered_json user2 = {{"role", "user"}, {"content", "Read /a again."}};
    const json again = send(nlohmann::ordered_json::array({user2}));
    const json & said = again["choices"][0]["message"];
    TEST_ASSERT_MSG(said["content"].is_string() && python_strip(said["content"].get<std::string>()) == "Let me check.",
                    again.dump());
    TEST_ASSERT_MSG(said.contains("tool_calls") && said["tool_calls"].size() == 1, again.dump());
    std::vector<int32_t> generated2 = backend.prompts.back();
    generated2.insert(generated2.end(), reply2.begin(), reply2.end());
    const nlohmann::ordered_json assistant2 = {
        {"role", "assistant"}, {"content", said["content"]},
        {"tool_calls", nlohmann::ordered_json::parse(said["tool_calls"].dump())}};
    send(nlohmann::ordered_json::array(
        {user2, assistant2, {{"role", "tool"}, {"tool_call_id", said["tool_calls"][0]["id"]}, {"content", "line 3"}}}));
    const auto & next = backend.prompts.back();
    TEST_ASSERT_MSG(next.size() > generated2.size() && std::equal(generated2.begin(), generated2.end(), next.begin()),
                    tok.tokenizer.decode(next));
}

#endif  // #if !defined(_WIN32)  // socketpair()
// The same for DeepSeek V4 and V4.1: every assistant turn DeepSeek's encoder renders with its
// thinking ("<｜Assistant｜><think>" + "REASONING</think>CONTENT" + calls) parses back into the
// message the case sent and renders to the same text.
TEST_CASE(ServerUnitFixture, test_chat_golden_deepseek_round_trip) {
    const auto corpus = read_chat_golden<nlohmann::ordered_json>("cases.json");
    const json tools = json(corpus["tools"]);
    static const std::string kOpen = "<｜Assistant｜>", kEnd = "<｜end▁of▁sentence｜>";
    for (const auto & [model, codec_name] : {std::pair<std::string, std::string>{"deepseek-v4.1-flash", "deepseek4.1"},
                                             std::pair<std::string, std::string>{"deepseek-v4-flash", "deepseek4"}}) {
        const auto codec = make_chat_codec(codec_name);
        const json expected = read_chat_golden("expected/" + model + ".json");
        std::string failures;
        int turns = 0;
        for (const auto & item : corpus["cases"]) {
            const std::string id = item["id"].get<std::string>();
            if (!expected["cases"].contains(id)) continue;
            const std::string text = expected["cases"][id]["text"].get<std::string>();
            std::vector<nlohmann::ordered_json> sent;
            for (const auto & message : item["body"]["messages"]) {
                if (message["role"] == "assistant") sent.push_back(message);
            }
            size_t index = 0;
            for (size_t at = text.find(kOpen); at != std::string::npos && index < sent.size();
                 at = text.find(kOpen, at + 1), ++index) {
                const size_t begin = at + kOpen.size();
                const size_t end = text.find(kEnd, begin);
                if (end == std::string::npos) break;  // the generation prompt
                if (text.compare(begin, 7, "<think>") != 0) continue;  // thinking dropped or off
                const std::string turn = text.substr(begin + 7, end - begin - 7);
                ++turns;
                const std::string where = "  " + id + " assistant turn " + std::to_string(index) + ": ";
                ChatMessage parsed;
                if (!codec->parse_turn(turn, tools, parsed)) {
                    failures += where + "does not parse\n";
                    continue;
                }
                const auto & message = sent[index];
                const auto calls = message.value("tool_calls", nlohmann::ordered_json::array());
                if (parsed.tool_calls.size() != calls.size()) {
                    failures += where + std::to_string(parsed.tool_calls.size()) + " calls\n";
                    continue;
                }
                for (size_t c = 0; c < calls.size(); ++c) {
                    const auto & function = calls[c]["function"];
                    const auto arguments = nlohmann::ordered_json::parse(function["arguments"].get<std::string>());
                    if (parsed.tool_calls[c].name != function["name"] ||
                        parsed.tool_calls[c].arguments.dump() != arguments.dump()) {
                        failures += where + "call " + std::to_string(c) + " reads back as " +
                                    parsed.tool_calls[c].name + " " + parsed.tool_calls[c].arguments.dump() + "\n";
                    }
                }
                const std::vector<ChatMessage> messages = {{"user", "q"}, parsed};
                ChatCodecInput input;
                input.messages = &messages;
                input.enable_thinking = true;
                input.add_generation_prompt = false;
                RenderedPrompt prompt;
                std::string error;
                TEST_ASSERT(codec->render(input, prompt, error));
                const std::string again = prompt.text();
                const size_t again_begin = again.rfind(kOpen + "<think>") + kOpen.size() + 7;
                const std::string rendered = again.substr(again_begin, again.size() - again_begin - kEnd.size());
                if (rendered != turn) failures += where + chat_golden_diff(turn, rendered) + "\n";
            }
        }
        std::fprintf(stderr, "[chat-golden] %s round trip: %d assistant turns\n", codec_name.c_str(), turns);
        TEST_ASSERT(turns >= 10);
        TEST_ASSERT_MSG(failures.empty(), "\n" + failures);
    }

    // Off-format output is left to the heuristic parser; values keep their types.
    const auto codec = make_chat_codec("deepseek4.1");
    const std::string kCall = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n"
                              "<｜DSML｜ parameter name=\"path\" string=\"true\">/a</｜DSML｜ parameter>\n"
                              "<｜DSML｜ parameter name=\"offset\" string=\"false\">7</｜DSML｜ parameter>\n"
                              "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    ToolParseResult parsed_calls;
    TEST_ASSERT(codec->parse_tool_calls(kCall + "\n", tools, parsed_calls));
    TEST_ASSERT(parsed_calls.tool_calls.size() == 1);
    TEST_ASSERT(parsed_calls.tool_calls[0].arguments == R"({"path":"/a","offset":7})");
    TEST_ASSERT(!codec->parse_tool_calls(kCall + " trailing", tools, parsed_calls));
    std::string undeclared = kCall;
    undeclared.replace(undeclared.find("read"), 4, "nope");
    TEST_ASSERT(!codec->parse_tool_calls(undeclared, tools, parsed_calls));
    std::string bad_json = kCall;
    bad_json.replace(bad_json.find(">7<"), 3, ">{7<");
    TEST_ASSERT(!codec->parse_tool_calls(bad_json, tools, parsed_calls));
    // A call without arguments, and a string value holding a parameter close.
    TEST_ASSERT(codec->parse_tool_calls(
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n\n</｜DSML｜ invoke>\n"
        "<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">"
        "a</｜DSML｜ parameter>b</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        tools, parsed_calls));
    TEST_ASSERT(parsed_calls.tool_calls.size() == 2);
    TEST_ASSERT(parsed_calls.tool_calls[0].arguments == "{}");
    TEST_ASSERT(parsed_calls.tool_calls[1].arguments == R"({"path":"a</｜DSML｜ parameter>b"})");
}

// The codec's parser is the reverse of its renderer: every assistant turn in the official
// Qwen3.8 and Qwen3.5 renders that shows its thinking (a model that kept the format would
// have generated it) parses back into the message the case sent, and renders to the same
// text again. Qwen3.5 writes scalar arguments with Python's str() (True, None).
TEST_CASE(ServerUnitFixture, test_chat_golden_qwen38_round_trip) {
    const auto corpus = read_chat_golden<nlohmann::ordered_json>("cases.json");
    const json tools = json(corpus["tools"]);
    struct Model { const char * codec; const char * expected; int min_turns; };
    for (const Model & model : {Model{"qwen3.8", "expected/qwen3.8-27b.json", 10},
                                Model{"qwen3.5", "expected/qwen3.5-27b.json", 3}}) {
        const auto codec = make_chat_codec(model.codec);
        const json expected = read_chat_golden(model.expected);
        std::string failures;
        int turns = 0;
        for (const auto & item : corpus["cases"]) {
            const std::string id = item["id"].get<std::string>();
            if (!expected["cases"].contains(id)) continue;
            const std::string text = expected["cases"][id]["text"].get<std::string>();
            // The assistant messages the case sent, in order.
            std::vector<nlohmann::ordered_json> sent;
            for (const auto & message : item["body"]["messages"]) {
                if (message["role"] == "assistant") sent.push_back(message);
            }
            static const std::string kOpen = "<|im_start|>assistant\n", kEnd = "<|im_end|>";
            size_t index = 0;
            for (size_t at = text.find(kOpen); at != std::string::npos && index < sent.size();
                 at = text.find(kOpen, at + 1), ++index) {
                const size_t begin = at + kOpen.size();
                const size_t end = text.find(kEnd, begin);
                if (end == std::string::npos) break;  // the generation prompt
                const std::string turn = text.substr(begin, end - begin);
                if (turn.rfind("<think>\n", 0) != 0) continue;  // thinking not preserved: not a whole turn
                ++turns;
                const std::string where = "  " + id + " assistant turn " + std::to_string(index) + ": ";
                ChatMessage parsed;
                if (!codec->parse_turn(turn, tools, parsed)) {
                    failures += where + "does not parse\n";
                    continue;
                }
                // Back into the message the client sent: tool-call arguments typed and in order.
                const auto & message = sent[index];
                const auto calls = message.value("tool_calls", nlohmann::ordered_json::array());
                if (parsed.tool_calls.size() != calls.size()) {
                    failures += where + std::to_string(parsed.tool_calls.size()) + " calls\n";
                    continue;
                }
                for (size_t c = 0; c < calls.size(); ++c) {
                    const auto & function = calls[c]["function"];
                    const auto arguments = nlohmann::ordered_json::parse(function["arguments"].get<std::string>());
                    if (parsed.tool_calls[c].name != function["name"] || parsed.tool_calls[c].arguments != arguments ||
                        parsed.tool_calls[c].arguments.dump() != arguments.dump()) {
                        failures += where + "call " + std::to_string(c) + " reads back as " +
                                    parsed.tool_calls[c].name + " " + parsed.tool_calls[c].arguments.dump() + "\n";
                    }
                }
                // And to the same text.
                const std::vector<ChatMessage> messages = {{"user", "q"}, parsed};
                ChatCodecInput input;
                input.messages = &messages;
                input.add_generation_prompt = false;
                RenderedPrompt prompt;
                std::string error;
                TEST_ASSERT(codec->render(input, prompt, error));
                const std::string again = prompt.text();
                const size_t again_begin = again.rfind(kOpen) + kOpen.size();
                const std::string rendered = again.substr(again_begin, again.size() - again_begin - kEnd.size() - 1);
                if (rendered != turn) failures += where + chat_golden_diff(turn, rendered) + "\n";
            }
        }
        std::fprintf(stderr, "[chat-golden] %s round trip: %d assistant turns\n", model.codec, turns);
        TEST_ASSERT(turns >= model.min_turns);
        TEST_ASSERT_MSG(failures.empty(), std::string(model.codec) + "\n" + failures);
    }

    const auto codec = make_chat_codec("qwen3.8");
    // Off-format output is left to the heuristic parser, and the reverse keeps types.
    ToolParseResult calls;
    TEST_ASSERT(!codec->parse_tool_calls("<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call> trailing", tools, calls));
    TEST_ASSERT(!codec->parse_tool_calls("<tool_call>\n<function=undeclared>\n</function>\n</tool_call>", tools, calls));
    TEST_ASSERT(!codec->parse_tool_calls("<tool_call>{\"name\": \"read\"}</tool_call>", tools, calls));
    TEST_ASSERT(codec->parse_tool_calls(
        "<tool_call>\n<function=read>\n<parameter=path>\n/a\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=read>\n<parameter=path>\nx\n</parameter>\n</parameter>\n</parameter>\n"
        "<parameter=offset>\n7\n</parameter>\n</function>\n</tool_call>\n", tools, calls));
    TEST_ASSERT(calls.tool_calls.size() == 2);
    TEST_ASSERT_MSG(calls.tool_calls[1].arguments == "{\"path\":\"x\\n</parameter>\\n</parameter>\",\"offset\":7}", calls.tool_calls[1].arguments);
    // An integer argument written as a float is the integer when it is one in int64_t's
    // range, else the text.
    for (const auto & [offset, expected] : std::vector<std::pair<std::string, std::string>>{
             {"7.0", "7"}, {"-9.0e18", "-9000000000000000000"}, {"9.3e18", "\"9.3e18\""},
             {"1e300", "\"1e300\""}, {"7.5", "\"7.5\""}}) {
        ToolParseResult one;
        TEST_ASSERT(codec->parse_tool_calls("<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n"
                                            "<parameter=offset>\n" + offset + "\n</parameter>\n</function>\n</tool_call>",
                                            tools, one));
        TEST_ASSERT_MSG(one.tool_calls.size() == 1 &&
                            one.tool_calls[0].arguments == "{\"path\":\"a\",\"offset\":" + expected + "}",
                        offset + " -> " + (one.tool_calls.empty() ? std::string() : one.tool_calls[0].arguments));
    }
    // A value is the first of its schema's types it reads as (the type, anyOf/oneOf
    // branches, enum and const values); a schema with no type reads as a string, as
    // vLLM's parser reads it, and so does text that is none of its types.
    const json typed = json::parse(R"([{"type": "function", "function": {"name": "pick", "parameters": {
        "type": "object", "properties": {
            "label": {"enum": ["1", "2"]}, "code": {"const": "7"},
            "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "level": {"enum": [1, 2]}, "any": {},
            "shape": {"anyOf": [{"type": "object"}, {"type": "array"}]},
            "note": {"type": ["string", "null"]}, "mode": {"enum": [1, "auto"]},
            "flag": {"enum": [true, false]}, "count": {"type": "integer"},
            "mixed": {"enum": [1, "2"]}, "odd": {"enum": [true, "False"]},
            "narrow": {"type": "integer", "anyOf": [{"type": "integer"}, {"const": "2"}]},
            "source": {"oneOf": [{"type": "object", "required": ["path"]},
                                 {"type": "object", "required": ["url"]}, {"type": "string"}]},
            "positive": {"allOf": [{"type": "integer"}, {"minimum": 1}]}}}}}])");
    const auto pick = [&](const std::string & name, const std::string & value) {
        ToolParseResult picked;
        if (!codec->parse_tool_calls("<tool_call>\n<function=pick>\n<parameter=" + name + ">\n" + value +
                                         "\n</parameter>\n</function>\n</tool_call>",
                                     typed, picked) ||
            picked.tool_calls.size() != 1) {
            return std::string("unparsed");
        }
        return json::parse(picked.tool_calls[0].arguments)[name].dump();
    };
    for (const auto & [name, value, expected] : std::vector<std::tuple<std::string, std::string, std::string>>{
             {"label", "1", "\"1\""}, {"code", "7", "\"7\""}, {"limit", "5", "5"}, {"limit", "null", "null"},
             {"level", "2", "2"}, {"any", "true", "\"true\""}, {"shape", "[1]", "[1]"},
             {"shape", "{\"a\": 1}", "{\"a\":1}"}, {"note", "null", "null"}, {"note", "hi", "\"hi\""},
             {"mode", "1", "1"}, {"mode", "auto", "\"auto\""}, {"flag", "True", "\"True\""},
             {"flag", "false", "false"}, {"count", "x", "\"x\""}, {"mixed", "1", "1"},
             {"mixed", "2", "\"2\""}, {"odd", "True", "\"True\""}, {"odd", "true", "true"}, {"note", "None", "\"None\""}, {"odd", "False", "\"False\""}, {"narrow", "2", "2"},
             {"source", "{\"path\": \"/tmp\"}", "{\"path\":\"/tmp\"}"}, {"source", "a.txt", "\"a.txt\""},
             {"positive", "2", "2"}}) {
        TEST_ASSERT_MSG(pick(name, value) == expected, name + "=" + value + " -> " + pick(name, value));
    }
    // Python's spellings are values only where the template writes them (Qwen3.5).
    const auto qwen35 = make_chat_codec("qwen3.5");
    for (const auto & [name, value, expected] : std::vector<std::tuple<std::string, std::string, std::string>>{
             {"flag", "True", "true"}, {"flag", "False", "false"}, {"note", "None", "null"},
             {"odd", "False", "\"False\""}}) {
        ToolParseResult picked;
        const bool parsed = qwen35->parse_tool_calls("<tool_call>\n<function=pick>\n<parameter=" + name + ">\n" +
                                                         value + "\n</parameter>\n</function>\n</tool_call>",
                                                     typed, picked);
        const std::string got = parsed && picked.tool_calls.size() == 1
                                    ? json::parse(picked.tool_calls[0].arguments)[name].dump()
                                    : std::string("unparsed");
        TEST_ASSERT_MSG(got == expected, "qwen3.5 " + name + "=" + value + " -> " + got);
    }
    TEST_ASSERT(calls.tool_calls[0].id.rfind("call_", 0) == 0 && calls.tool_calls[0].id != calls.tool_calls[1].id);

    // Qwen4 codec: compact <think>...</think>, <|im_start|>tool turns, effort high/low/xhigh/off,
    // and parallel tool calls concatenated without an intervening newline.
    const auto qwen4 = make_chat_codec("qwen4");
    TEST_ASSERT(qwen4 && qwen4->id() == "qwen4/1");
    TEST_ASSERT(qwen4->default_effort() == "high");
    TEST_ASSERT(qwen4->effort_tiers() == std::vector<std::string>({"low", "high", "xhigh"}));
    {
        std::vector<ChatMessage> msgs;
        ChatMessage u; u.role = "user"; u.content = "Check /a.";
        ChatMessage a; a.role = "assistant"; a.reasoning_content = "Need to read."; a.content = "Reading.";
        a.tool_calls.push_back({"call_1", "read", json::parse(R"({"path":"/a"})")});
        ChatMessage tr; tr.role = "tool"; tr.content = "ok";
        msgs.push_back(u); msgs.push_back(a); msgs.push_back(tr);
        const nlohmann::ordered_json ordered_tools = nlohmann::ordered_json::parse(tools.dump());
        ChatCodecInput in;
        in.messages = &msgs;
        in.tools = &ordered_tools;
        in.enable_thinking = true;
        in.add_generation_prompt = true;
        RenderedPrompt rendered;
        std::string err;
        TEST_ASSERT_MSG(qwen4->render(in, rendered, err), err);
        const std::string text = rendered.text();
        TEST_ASSERT(text.find("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n") == 0);
        TEST_ASSERT(text.find("<|im_start|>assistant\n<think>Need to read.</think>Reading.<tool_call>\n<function=read>\n<parameter=path>\n/a\n</parameter>\n</function>\n</tool_call><|im_end|>\n") != std::string::npos);
        TEST_ASSERT(text.find("<|im_start|>tool\nok\n<|im_end|>\n") != std::string::npos);
        TEST_ASSERT(text.size() >= 29 && text.compare(text.size() - 29, 29, "<|im_start|>assistant\n<think>") == 0);

        in.enable_thinking = false;
        TEST_ASSERT_MSG(qwen4->render(in, rendered, err), err);
        const std::string off_text = rendered.text();
        TEST_ASSERT(off_text.find("<|im_start|>system\nReasoning effort is set to off.") == 0);
        TEST_ASSERT(off_text.size() >= 37 && off_text.compare(off_text.size() - 37, 37, "<|im_start|>assistant\n<think></think>") == 0);

        ChatMessage parsed;
        TEST_ASSERT(qwen4->parse_turn(
            "<think>I'm\nthinking</think>Let me check."
            "<tool_call>\n<function=read>\n<parameter=path>\n/a\n</parameter>\n</function>\n</tool_call>"
            "<tool_call>\n<function=read>\n<parameter=path>\n/b\n</parameter>\n</function>\n</tool_call>",
            tools, parsed));
        TEST_ASSERT(parsed.reasoning_content == "I'm\nthinking");
        TEST_ASSERT(parsed.content == "Let me check.");
        TEST_ASSERT(parsed.tool_calls.size() == 2);
        TEST_ASSERT(parsed.tool_calls[0].arguments.dump() == R"({"path":"/a"})");
        TEST_ASSERT(parsed.tool_calls[1].arguments.dump() == R"({"path":"/b"})");
    }
}

// DeepSeek V4 / V4.1 against DeepSeek's encoder (encoding/encoding_dsv4.py, encoding.py): the
// corpus cases through the server's request path with the model's codec (<model>/codec), and
// the encoder's own golden pairs (official_N) rendered from their conversations directly. Set
// `env` to the model's GGUF to compare token IDs as well. Returns the failures.
namespace {
static std::string check_chat_golden_deepseek(const std::string & model, const char * arch,
                                              const char * codec_name, const char * env) {
    // As typed in the V4 and V4.1 vocabularies: the turn markers are user-defined.
    ChatGoldenTokenizer tok(env, {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"},
                            {"<｜User｜>", "<｜Assistant｜>", "<｜System｜>", "<think>", "</think>",
                             "｜DSML｜"});
    const std::string key = model + "/codec";
    const json all = read_chat_golden("expected/" + model + ".json");
    json corpus_cases = json::object();
    json official = json::object();
    for (const auto & [id, want] : all["cases"].items()) {
        (id.rfind("official_", 0) == 0 ? official : corpus_cases)[id] = want;
    }
    std::string failures;
    {
        const auto corpus = read_chat_golden<nlohmann::ordered_json>("cases.json");
        std::map<std::string, nlohmann::ordered_json> bodies;
        for (const auto & item : corpus["cases"]) {
            auto body = item["body"];
            if (body.contains("tools") && body["tools"] == "$tools") body["tools"] = corpus["tools"];
            bodies[item["id"].get<std::string>()] = body;
        }
        ServerConfig config;
        config.arch = arch;
        config.max_ctx = 32768;
        config.prefix_cache_cap = 0;
        config.chat_codec = codec_name;
        std::map<std::string, std::vector<int32_t>> served;
        failures += check_chat_golden(key, "text", corpus_cases,
                          [&](const std::string & id, const json & want) {
            std::string error;
            served[id] = chat_golden_served_prompt(tok.tokenizer, config, bodies.at(id), error);
            if (!error.empty()) return error;
            dump_chat_golden(key, id, tok.tokenizer.decode(served[id]));
            return want["text"] == tok.tokenizer.decode(served[id])
                ? std::string()
                : chat_golden_diff(want["text"], tok.tokenizer.decode(served[id]));
        });
        if (tok.real) {
            failures += check_chat_golden(key, "tokens", corpus_cases,
                              [&](const std::string & id, const json & want) {
                const auto ids = want["tokens"].get<std::vector<int32_t>>();
                return ids == served[id] ? std::string()
                                         : chat_golden_token_diff(ids, served[id], tok.tokenizer);
            });
        }
    }
    // The encoder's pairs through the codec, with the conversations' tools and keys in their order.
    const auto ordered = read_chat_golden<nlohmann::ordered_json>("expected/" + model + ".json");
    const auto codec = make_chat_codec(codec_name);
    std::map<std::string, std::vector<int32_t>> codec_tokens;
    failures += check_chat_golden(key, "text", official,
                      [&](const std::string & id, const json &) {
        const auto & input = ordered["cases"][id]["input"];
        const nlohmann::ordered_json messages = input.is_array() ? input : input["messages"];
        const nlohmann::ordered_json tools = input.is_object() && input.contains("tools")
            ? input["tools"] : nlohmann::ordered_json::array();
        ToolMemory memory;
        std::vector<ChatMessage> chat;
        try {
            chat = normalize_chat_messages(json(messages), ApiFormat::OPENAI_CHAT, memory, true,
                                           codec->text_part_separator());
        } catch (const std::exception & e) {
            return std::string("normalize threw: ") + e.what();
        }
        ChatCodecInput in;
        in.messages = &chat;
        in.tools = &tools;
        in.enable_thinking = input.is_object() && input.value("thinking_mode", "chat") == "thinking";
        in.reasoning_effort = input.is_object() ? input.value("reasoning_effort", "") : "";
        in.add_generation_prompt = !messages.empty() && messages.back().value("role", "") != "assistant";
        RenderedPrompt out;
        std::string error;
        if (!codec->render(in, out, error)) return "codec rejected it: " + error;
        codec_tokens[id] = out.tokens(tok.tokenizer);
        const std::string text = out.text();
        dump_chat_golden(key, id, text);
        const std::string want = ordered["cases"][id]["text"].get<std::string>();
        return want == text ? std::string() : chat_golden_diff(want, text);
    });
    if (tok.real) {
        failures += check_chat_golden(key, "tokens", official,
                          [&](const std::string & id, const json & want) {
            const auto ids = want["tokens"].get<std::vector<int32_t>>();
            const auto & got = codec_tokens[id];
            return ids == got ? std::string() : chat_golden_token_diff(ids, got, tok.tokenizer);
        });
    }
    return failures;
}
}  // namespace

TEST_CASE(ServerUnitFixture, test_chat_golden_deepseek41) {
    const std::string failures = check_chat_golden_deepseek("deepseek-v4.1-flash", "deepseek41", "deepseek4.1",
                                                            "LUCE_CHAT_GOLDEN_DS41_GGUF");
    TEST_ASSERT_MSG(failures.empty(), "\n" + failures);
}

TEST_CASE(ServerUnitFixture, test_chat_golden_deepseek4) {
    const std::string failures = check_chat_golden_deepseek("deepseek-v4-flash", "deepseek4", "deepseek4",
                                                            "LUCE_CHAT_GOLDEN_DS4_GGUF");
    TEST_ASSERT_MSG(failures.empty(), "\n" + failures);
}

#endif  // #if defined(LUCE_CHAT_GOLDEN_DIR)
// Tool memory keeps a generated turn minus its end-of-turn token, and the
// template closes the turn again. A Laguna GGUF has no EOT key, and its
// backend ends turns at </assistant> even when the vocabulary has
// <|im_end|>: the server must too, or the replayed turn holds two
// </assistant>.
TEST_CASE(ServerUnitFixture, test_laguna_end_of_turn_matches_backend) {
    gguf_context * g = gguf_init_empty();
    const char * tokens[] = {"x", "<|EOS|>", "<|im_end|>", "<assistant>", "</assistant>"};
    const uint32_t token_types[] = {1, 3, 3, 3, 3};
    gguf_set_val_str(g, "general.architecture", "laguna");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", tokens, 5);
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_UINT32, token_types, 5);
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 1);
    const std::string path = test_tmp_path("luce_test_laguna_eot.gguf").string();
    gguf_write_to_file(g, path.c_str(), /*only_meta=*/false);
    gguf_free(g);

    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    unlink(path.c_str());
    TEST_ASSERT_MSG(tokenizer.eos_chat_id() == 4,
                    "eos_chat_id=" + std::to_string(tokenizer.eos_chat_id()));
}

TEST_CASE(ServerUnitFixture, test_prepare_cache_skips_consumed_snapshot) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    auto backend_owner = std::make_unique<SlotSetBackend>();
    SlotSetBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.prefix_cache_cap = 4;
    HttpServer server(engine, tokenizer, config);
    PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);

    const std::vector<int32_t> prompt = {1, 100, 3, 101, 4, 102};
    cache.confirm_inline_snap(0, 2, prompt);
    cache.confirm_inline_snap(1, 4, prompt);
    // Slot 1 has no snapshot left: it was consumed.
    backend.positions[0] = 2;

    const auto prepared = SchedulerTestHarness::prepare_cache(server, prompt);
    TEST_ASSERT(prepared.restore_slot == 0);
    TEST_ASSERT(prepared.prefix_len == 2);
    TEST_ASSERT(cache.lookup_candidate(prompt, (int)prompt.size()).first == 0);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_prefix_replaced_ancestor_releases_metadata) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    auto owner = std::make_unique<SlotSetBackend>();
    auto & backend = *owner;
    LuceEngine engine(std::move(owner));
    ServerConfig config;
    config.prefix_cache_cap = 4;
    HttpServer server(engine, tokenizer, config);
    auto & cache = SchedulerTestHarness::prefix_cache(server);
    const std::vector<int32_t> prompt = {1, 100, 3, 101, 4, 102};
    cache.confirm_inline_snap(0, 2, prompt, true, 100);
    auto reservation = cache.reserve_inline_snap(prompt, 2, false, 4, 0);
    TEST_ASSERT(reservation.active());
    const int slot = reservation.slot();
    backend.positions[slot] = 4; // backend replaced source slot 0 under pressure
    SchedulerTestHarness::finalize_inline_snapshot(server, prompt, std::move(reservation), slot, 4, 0);
    TEST_ASSERT(cache.lookup_candidate(prompt, 2).first == -1);
    TEST_ASSERT(cache.lookup_candidate(prompt, 6).first == slot);
    TEST_ASSERT(cache.stats().resident_bytes == 0); // MockBackend estimates zero, old 100 bytes released
    unlink(path.c_str());
}

namespace {
static std::vector<int> prefill_chunk_starts(
        int kv_offset, int prompt_end, const std::vector<int> & points,
        int first_min_tokens = kQwen35MinChunkTokens) {
    std::vector<int> starts;
    for (int pos = kv_offset; pos < prompt_end;) {
        starts.push_back(pos);
        pos += qwen35_prefill_chunk_tokens(
            pos, prompt_end - pos, kQwen35PrefillUbatch, points,
            pos == kv_offset ? first_min_tokens : kQwen35MinChunkTokens);
    }
    return starts;
}
}  // namespace

// Chunks start at every restore point, keep to the 512 grid in between, and
// are never shorter than 16 tokens before the end of the prompt. The expected
// starts below assume those values of kQwen35PrefillUbatch and
// kQwen35MinChunkTokens.
TEST_CASE(ServerUnitFixture, test_qwen35_prefill_chunks) {
    TEST_ASSERT((prefill_chunk_starts(0, 1300, {}) ==
                 std::vector<int>{0, 512, 1024}));
    TEST_ASSERT((prefill_chunk_starts(0, 1300, {21, 700}) ==
                 std::vector<int>{0, 21, 512, 700, 1024}));
    // A restore point 2 tokens before the grid does not leave a 2-token chunk.
    TEST_ASSERT((prefill_chunk_starts(0, 1300, {510}) ==
                 std::vector<int>{0, 510, 1022}));
    // The prompt's last chunk may be short.
    TEST_ASSERT((prefill_chunk_starts(0, 515, {}) ==
                 std::vector<int>{0, 512}));
    // A prefill resumed at a chunk start of the cold prefill cuts alike.
    const std::vector<int> points = {40, 300, 1400, 1405, 2047, 2600};
    const auto cold = prefill_chunk_starts(0, 3000, points);
    for (int start : cold) {
        const auto resumed = prefill_chunk_starts(start, 3000, points);
        TEST_ASSERT(std::equal(resumed.begin(), resumed.end(),
                               std::find(cold.begin(), cold.end(), start)));
    }
    // An off-grid restore runs its first chunk at least 64 tokens.
    const auto off_grid = prefill_chunk_starts(
        1003, 1300, {1010, 1100}, kQwen35OffGridLeadTokens);
    TEST_ASSERT(off_grid.size() >= 2 &&
                off_grid[1] - off_grid[0] >= kQwen35OffGridLeadTokens);
}

// Long prefills trim the legacy device pools by default (a cold 125K-token
// prompt filled a 32 GB card without it); 0 opts out, and a bad value keeps
// the default rather than turning the trims off.
TEST_CASE(ServerUnitFixture, test_qwen35_prefill_pool_trim_tokens) {
    bool valid = false;
    TEST_ASSERT(kQwen35PrefillPoolTrimTokens > 0);
    TEST_ASSERT(qwen35_prefill_pool_trim_tokens(nullptr, &valid) == kQwen35PrefillPoolTrimTokens && valid);
    TEST_ASSERT(qwen35_prefill_pool_trim_tokens("", &valid) == kQwen35PrefillPoolTrimTokens && valid);
    TEST_ASSERT(qwen35_prefill_pool_trim_tokens("0", &valid) == 0 && valid);
    TEST_ASSERT(qwen35_prefill_pool_trim_tokens("2048", &valid) == 2048 && valid);
    TEST_ASSERT(qwen35_prefill_pool_trim_tokens("-1", &valid) == kQwen35PrefillPoolTrimTokens && !valid);
    TEST_ASSERT(qwen35_prefill_pool_trim_tokens("8k", &valid) == kQwen35PrefillPoolTrimTokens && !valid);
    // Past INT_MAX keeps the default too, also where long is 32 bits and
    // strtol saturates at INT_MAX (Windows).
    TEST_ASSERT(qwen35_prefill_pool_trim_tokens("2147483647", &valid) == INT_MAX && valid);
    TEST_ASSERT(qwen35_prefill_pool_trim_tokens("2147483648", &valid) == kQwen35PrefillPoolTrimTokens && !valid);
    TEST_ASSERT(qwen35_prefill_pool_trim_tokens("99999999999999999999", &valid) == kQwen35PrefillPoolTrimTokens && !valid);
}

// An agent turn that continues a generated-turn checkpoint skips its own
// snapshot while another checkpoint lies close behind; it keeps it when the
// other checkpoints are far behind, and other requests always keep it.
TEST_CASE(ServerUnitFixture, test_agent_continuation_throttles_snapshot) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    // Slot 0 holds the first 3 tokens, slot 1 a generated-turn checkpoint
    // `filler` + 5 tokens in, and the prompt adds one more turn.
    // `cuts`: the backend cuts prefill at every restore point (qwen4exp).
    const auto prepare = [&](int filler, bool ends_with_tool_result, bool cuts = true) {
        auto backend_owner = std::make_unique<SlotSetBackend>();
        SlotSetBackend & backend = *backend_owner;
        backend.cuts_at_restore_points = cuts;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config;
        config.prefix_cache_cap = 4;
        HttpServer server(engine, tokenizer, config);
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);

        std::vector<int32_t> prompt = {1, 100, 3, 101, 4};
        prompt.insert(prompt.end(), (size_t) filler, 102);
        const int checkpoint = (int) prompt.size();
        prompt.insert(prompt.end(), {3, 103, 4});
        cache.confirm_inline_snap(0, 3, prompt);
        cache.confirm_inline_snap(1, checkpoint, prompt);
        SchedulerTestHarness::mark_agent_turn(server, 1);
        backend.positions[0] = 3;
        backend.positions[1] = checkpoint;
        return SchedulerTestHarness::prepare_cache(
            server, prompt, ends_with_tool_result);
    };

    const auto near = prepare(1, /*ends_with_tool_result=*/true);
    TEST_ASSERT(near.restore_slot == 1);
    TEST_ASSERT(!near.snapshot);
    // Even a skipped capture must keep the tool-end cut: a cold request can
    // select a different snapshot, but must use the same prefill boundaries.
    TEST_ASSERT(near.restore_points.back() == 9);
    // A backend that does not cut prefill at every restore point keeps the existing boundary policy.
    const auto other = prepare(1, true, /*cuts=*/false);
    TEST_ASSERT(other.restore_slot == 1 && !other.snapshot);
    TEST_ASSERT(other.restore_points.back() == 7);

    const auto chat = prepare(1, /*ends_with_tool_result=*/false);
    TEST_ASSERT(chat.restore_slot == 1);
    TEST_ASSERT(chat.snapshot);

    // Slot 0 lies more than 2048 tokens behind the cut.
    const auto far = prepare(2100, /*ends_with_tool_result=*/true);
    TEST_ASSERT(far.restore_slot == 1);
    TEST_ASSERT(far.snapshot);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_tool_check_passes_keep_the_clients_checkpoints) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    // Slot 0 holds the head, slot 1 the previous turn's generated-turn
    // checkpoint, and the prompt adds its tool result: an ordinary agent
    // turn restores slot 1 and skips its own snapshot
    // (test_agent_continuation_throttles_snapshot). `warm` false: empty cache.
    const auto prepare = [&](bool tool_checks_pass, bool tool_checks_note,
                             bool warm = true) {
        auto backend_owner = std::make_unique<SlotSetBackend>();
        SlotSetBackend & backend = *backend_owner;
        backend.cuts_at_restore_points = true;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config;
        config.prefix_cache_cap = 4;
        HttpServer server(engine, tokenizer, config);
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);

        std::vector<int32_t> prompt = {1, 100, 3, 101, 4, 102};
        const int checkpoint = (int) prompt.size();
        prompt.insert(prompt.end(), {3, 103, 4});
        if (warm) {
            cache.confirm_inline_snap(0, 3, prompt);
            cache.confirm_inline_snap(1, checkpoint, prompt);
            SchedulerTestHarness::mark_agent_turn(server, 1);
            backend.positions[0] = 3;
            backend.positions[1] = checkpoint;
        }
        return SchedulerTestHarness::prepare_cache(
            server, prompt, /*ends_with_tool_result=*/true, tool_checks_pass,
            tool_checks_note);
    };

    const auto plain = prepare(false, false);
    TEST_ASSERT(plain.restore_slot == 1 && !plain.snapshot);
    // A note pass may replace a first pass's reply, and the client then
    // continues from the end of this prompt: the first pass keeps it.
    const auto first = prepare(true, false);
    TEST_ASSERT(first.restore_slot == 1 && first.snapshot);
    // The note pass's own conversation never comes back: it restores, and
    // checkpoints nothing, warm or cold.
    const auto note = prepare(true, true);
    TEST_ASSERT(note.restore_slot == 1 && !note.snapshot);
    TEST_ASSERT(prepare(false, false, /*warm=*/false).snapshot);
    TEST_ASSERT(!prepare(true, true, /*warm=*/false).snapshot);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_prefix_cache_budget_resolution) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    const auto budget_for = [&](std::unique_ptr<ModelBackend> backend,
                                size_t configured) {
        LuceEngine engine(std::move(backend));
        ServerConfig config;
        config.prefix_cache_cap = 2;
        config.prefix_cache_max_bytes = configured;
        HttpServer server(engine, tokenizer, config);
        return SchedulerTestHarness::prefix_cache(server)
            .stats().max_resident_bytes;
    };
    // Auto: three snapshots at the backend's full context (1000 tokens).
    TEST_ASSERT(budget_for(std::make_unique<PruningSnapshotBackend>(),
                           ServerConfig::kPrefixCacheBudgetAuto) ==
                3 * (1000 * 100 + 1000));
    TEST_ASSERT(budget_for(std::make_unique<PruningSnapshotBackend>(),
                           5000) == 5000);
    TEST_ASSERT(budget_for(std::make_unique<PruningSnapshotBackend>(),
                           0) == 0);
    // A backend that cannot size snapshots keeps the cache unbounded rather
    // than refusing every capture.
    TEST_ASSERT(budget_for(std::make_unique<MockBackend>(),
                           ServerConfig::kPrefixCacheBudgetAuto) == 0);

    // Startup rejects an explicit limit the backend cannot enforce, instead
    // of silently running without it; auto and 0 stay accepted.
    MockBackend unsized;
    PruningSnapshotBackend sized;
    ServerConfig config;
    config.prefix_cache_max_bytes = 5000;
    PrefixCacheBudget budget = resolve_prefix_cache_budget(config, unsized);
    TEST_ASSERT(budget.bytes == 0 && !budget.sized && !budget.error.empty());
    budget = resolve_prefix_cache_budget(config, sized);
    TEST_ASSERT(budget.bytes == 5000 && !budget.automatic && budget.error.empty());
    config.prefix_cache_max_bytes = 0;
    budget = resolve_prefix_cache_budget(config, unsized);
    TEST_ASSERT(budget.bytes == 0 && budget.error.empty());
    config.prefix_cache_max_bytes = ServerConfig::kPrefixCacheBudgetAuto;
    budget = resolve_prefix_cache_budget(config, unsized);
    TEST_ASSERT(budget.bytes == 0 && budget.automatic && budget.error.empty());
    budget = resolve_prefix_cache_budget(config, sized);
    TEST_ASSERT(budget.bytes == 3 * (1000 * 100 + 1000) && budget.automatic);
    // With the prefix cache off there is nothing to bound or reject.
    config.prefix_cache_cap = 0;
    config.prefix_cache_max_bytes = 5000;
    budget = resolve_prefix_cache_budget(config, unsized);
    TEST_ASSERT(budget.bytes == 0 && budget.error.empty());
    config.prefix_cache_cap = 32;
    // Concurrent paged serving keeps its own limit, whatever the backend.
    config.concurrent_prefix_cache = true;
    config.concurrent_prefix_cache_max_bytes = 4096;
    budget = resolve_prefix_cache_budget(config, unsized);
    TEST_ASSERT(budget.bytes == 4096 && budget.error.empty());
    unlink(path.c_str());
}

namespace {
struct MemoryReportBackend : MockBackend {
    MemoryReport memory_report() const override {
        MemoryReport report;
        report.available = true;
        report.cache.capacity_tokens = 4096;
        report.cache.live_tokens = 1200;
        report.cache.kv_bytes = 1000;
        report.cache.recurrent_bytes = 200;
        report.cache.draft_feature_bytes = 30;
        report.cache.other_bytes = 4;
        report.cache.host_state_bytes = 5;
        report.snapshots = {
            {0, 1024, 100, true},
            {1, 2048, 150, true},
            {3, 512, 60, true},
            {ModelBackend::kMaxSlots - 1, 256, 40, false, 8},
        };
        return report;
    }
};
}  // namespace

// /props reports where memory goes: the live cache, each saved snapshot
// labelled by its cache role, and the process's resident set.
TEST_CASE(ServerUnitFixture, test_props_memory_report) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    LuceEngine engine(std::make_unique<MemoryReportBackend>());
    ServerConfig config;
    config.prefix_cache_cap = 2;
    config.prefill_cache_cap = 2;
    HttpServer server(engine, tokenizer, config);

    // Before the first report there is nothing to show but the process.
    json memory = SchedulerTestHarness::memory_json(server);
    TEST_ASSERT(memory["cache"].is_null());
    TEST_ASSERT(memory["reports_published"] == 0);
    TEST_ASSERT(memory["snapshots"]["count"] == 0);
    TEST_ASSERT(memory["snapshots"]["slots"].is_array());
    TEST_ASSERT(memory["snapshots"]["slots"].empty());

    // The agent-turn mark belongs to the index entry in slot 1.
    SchedulerTestHarness::prefix_cache(server).confirm_inline_snap(
        1, 4, std::vector<int32_t>{1, 2, 3, 4});
    SchedulerTestHarness::mark_agent_turn(server, 1);
    SchedulerTestHarness::publish_memory_report(server);
    memory = SchedulerTestHarness::memory_json(server);
    TEST_ASSERT(memory["reports_published"] == 1);
    const json & cache = memory["cache"];
    TEST_ASSERT(cache["location"] == "device");
    TEST_ASSERT(cache["capacity_tokens"] == 4096);
    TEST_ASSERT(cache["live_tokens"] == 1200);
    TEST_ASSERT(cache["kv_bytes"] == 1000);
    TEST_ASSERT(cache["recurrent_bytes"] == 200);
    TEST_ASSERT(cache["draft_feature_bytes"] == 30);
    TEST_ASSERT(cache["other_bytes"] == 4);
    TEST_ASSERT(cache["host_state_bytes"] == 5);

    const json & snapshots = memory["snapshots"];
    TEST_ASSERT(snapshots["count"] == 4);
    // The device snapshot's host-side copies count as host memory.
    TEST_ASSERT(snapshots["host_bytes"] == 310 + 8);
    TEST_ASSERT(snapshots["device_bytes"] == 40);
    const json & slots = snapshots["slots"];
    TEST_ASSERT(slots.size() == 4);
    TEST_ASSERT(slots[0]["kind"] == "prefix");
    TEST_ASSERT(slots[0]["tokens"] == 1024);
    TEST_ASSERT(slots[1]["kind"] == "agent_turn");
    TEST_ASSERT(slots[2]["kind"] == "prefill_cache");
    TEST_ASSERT(slots[3]["kind"] == "disk_staging");
    TEST_ASSERT(slots[3]["location"] == "device");
    TEST_ASSERT(slots[3]["bytes"] == 48);
#if defined(__linux__)
    TEST_ASSERT(memory["process"]["rss_bytes"].get<uint64_t>() > 0);
    TEST_ASSERT(memory["process"]["peak_rss_bytes"].get<uint64_t>() >=
                memory["process"]["rss_bytes"].get<uint64_t>());
#endif

    // A backend without a report still yields a well-formed section.
    LuceEngine plain_engine(std::make_unique<MockBackend>());
    HttpServer plain(plain_engine, tokenizer, config);
    SchedulerTestHarness::publish_memory_report(plain);
    memory = SchedulerTestHarness::memory_json(plain);
    TEST_ASSERT(memory["cache"].is_null());
    TEST_ASSERT(memory["snapshots"]["count"] == 0);
    unlink(path.c_str());
}

#if !defined(_WIN32)
namespace {
struct SchedulerPrefixBackend : MockBackend {
    SchedulerPrefixEngine engine;
    BatchEngine * batch_engine() override { return &engine; }
};
}  // namespace

// Concurrent serving: two requests admitted together both capture, and a
// conversation's new checkpoint frees the ones it supersedes (keeping the
// shallowest, the shared head, and the previous turn for an edit).
TEST_CASE(ServerUnitFixture,
          test_scheduler_captures_concurrently_and_prunes_superseded) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend_owner = std::make_unique<SchedulerPrefixBackend>();
    SchedulerPrefixBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 8;
    config.concurrent_prefix_cache_max_bytes = 4096;
    config.concurrent_prefix_cache = true;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);
    PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);

    std::vector<std::unique_ptr<ServerJob>> jobs;
    std::vector<int> fds;
    const auto make_job = [&](std::vector<int32_t> prompt, const char * id) {
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        fds.push_back(sockets[0]);
        fds.push_back(sockets[1]);
        auto job = std::make_unique<ServerJob>();
        job->fd = sockets[0];
        job->req.format = ApiFormat::OPENAI_CHAT;
        job->req.prompt_tokens = std::move(prompt);
        job->req.max_output = 1;
        job->req.stream = false;
        job->req.model = "scheduler-test";
        job->req.response_id = id;
        jobs.push_back(std::move(job));
        return jobs.back().get();
    };
    const auto wait_done = [](ServerJob * job) {
        std::unique_lock<std::mutex> lock(job->mu);
        return job->cv.wait_for(lock, std::chrono::seconds(5), [&] { return job->done; });
    };

    // Admitted in one pass: both capture their head.
    ServerJob * a = make_job({1, 100, 3, 101, 4}, "a");
    ServerJob * b = make_job({1, 200, 3, 201, 4}, "b");
    SchedulerTestHarness::enqueue(server, a);
    SchedulerTestHarness::enqueue(server, b);
    std::thread scheduler([&] {
        SchedulerTestHarness::run(server, backend.engine);
    });
    const bool ab_done = wait_done(a) && wait_done(b);

    // One conversation, three more turns, each saved at its end: the fourth
    // turn's checkpoint supersedes the second's, which is freed; the head and
    // the third turn stay.
    const std::vector<int32_t> turn2 = {1, 100, 3, 101, 4, 102, 2, 3, 103, 4};
    std::vector<int32_t> turn3 = turn2;
    turn3.insert(turn3.end(), {104, 2, 3, 105, 4});
    std::vector<int32_t> turn4 = turn3;
    turn4.insert(turn4.end(), {106, 2, 3, 107, 4});
    ServerJob * second = make_job(turn2, "turn2");
    SchedulerTestHarness::enqueue(server, second);
    const bool second_done = wait_done(second);
    ServerJob * third = make_job(turn3, "turn3");
    SchedulerTestHarness::enqueue(server, third);
    const bool third_done = wait_done(third);
    ServerJob * fourth = make_job(turn4, "turn4");
    SchedulerTestHarness::enqueue(server, fourth);
    const bool fourth_done = wait_done(fourth);

    SchedulerTestHarness::stop(server);
    scheduler.join();
    for (const int fd : fds) close(fd);
    unlink(path.c_str());

    TEST_ASSERT(ab_done && second_done && third_done && fourth_done);
    // Both heads were captured although their requests prefilled together.
    TEST_ASSERT(cache.lookup_candidate({1, 100, 3, 101, 4, 9}, 5).second == 3);
    TEST_ASSERT(cache.lookup_candidate({1, 200, 3, 201, 4, 9}, 5).second == 3);
    std::vector<int32_t> next = turn4;
    next.push_back(9);
    TEST_ASSERT(cache.lookup_candidate(next, (int)next.size() - 1).second == 20);
    // An edit of the last message resumes from the third turn's end.
    std::vector<int32_t> edited = turn3;
    edited.insert(edited.end(), {106, 2, 3, 999, 4});
    TEST_ASSERT(cache.lookup_candidate(edited, (int)edited.size() - 1).second == 15);
    // The turn-2 checkpoint is gone from the cache and freed in the engine.
    std::vector<int32_t> after_turn2 = turn2;
    after_turn2.push_back(9);
    TEST_ASSERT(cache.lookup_candidate(after_turn2, 10).second == 3);
    bool freed_turn2 = false;
    for (const auto & ref : backend.engine.discarded) freed_turn2 |= ref.tokens == 10;
    TEST_ASSERT(freed_turn2);
}

// Subagents launched together share their head: the first one admitted saves
// it, and the next one waits for that checkpoint and restores it instead of
// prefilling the same tokens beside it. With the wait off, both prefill cold.
// `task_in_system`: each task ends the system message (as hermes's
// subagents' do, after the tools), so the shared prefix ends mid-message.
namespace {
static std::vector<PrefixStoreRef> run_shared_head_pair(int wait_min_tokens,
                                                        bool task_in_system = false) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend_owner = std::make_unique<SchedulerPrefixBackend>();
    SchedulerPrefixBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 8;
    config.concurrent_prefix_cache_max_bytes = 4096;
    config.concurrent_prefix_cache = true;
    config.admission_coalesce_ms = 0;
    config.shared_prefix_wait_min_tokens = wait_min_tokens;
    HttpServer server(engine, tokenizer, config);

    std::vector<std::unique_ptr<ServerJob>> jobs;
    std::vector<int> fds;
    for (const int32_t task : {101, 201}) {
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        fds.push_back(sockets[0]);
        fds.push_back(sockets[1]);
        auto job = std::make_unique<ServerJob>();
        job->fd = sockets[0];
        job->req.format = ApiFormat::OPENAI_CHAT;
        job->req.prompt_tokens = task_in_system
            ? std::vector<int32_t>{1, 100, 101, 102, task, 3, 50, 4}
            : std::vector<int32_t>{1, 100, 3, task, 4};
        job->req.max_output = 1;
        job->req.stream = false;
        job->req.model = "scheduler-test";
        job->req.response_id = "subagent-" + std::to_string(task);
        SchedulerTestHarness::enqueue(server, job.get());
        jobs.push_back(std::move(job));
    }
    std::thread scheduler([&] {
        SchedulerTestHarness::run(server, backend.engine);
    });
    bool done = true;
    for (const auto & job : jobs) {
        std::unique_lock<std::mutex> lock(job->mu);
        done &= job->cv.wait_for(lock, std::chrono::seconds(5),
                                 [&] { return job->done; });
    }
    SchedulerTestHarness::stop(server);
    scheduler.join();
    for (const int fd : fds) close(fd);
    unlink(path.c_str());

    TEST_ASSERT(done);
    return backend.engine.restored;
}
}  // namespace

TEST_CASE(ServerUnitFixture,
          test_scheduler_subagents_restore_the_head_the_first_one_saves) {
    const auto restored = run_shared_head_pair(/*wait_min_tokens=*/2);
    TEST_ASSERT(restored.size() == 1);
    TEST_ASSERT(restored[0].tokens == 3);
    TEST_ASSERT(run_shared_head_pair(/*wait_min_tokens=*/0).empty());
    // A head shorter than the minimum is not worth the wait.
    TEST_ASSERT(run_shared_head_pair(/*wait_min_tokens=*/4).empty());
}

// The system messages differ at their end: the first one admitted captures
// what it shares with the one still queued, not its whole system message.
TEST_CASE(ServerUnitFixture,
          test_scheduler_subagents_share_a_prefix_that_ends_mid_message) {
    const auto restored = run_shared_head_pair(/*wait_min_tokens=*/2, /*task_in_system=*/true);
    TEST_ASSERT(restored.size() == 1);
    TEST_ASSERT(restored[0].tokens == 4);
    TEST_ASSERT(run_shared_head_pair(/*wait_min_tokens=*/0, /*task_in_system=*/true).empty());
}

// A subagent waiting for another's prefix whose client leaves is finished at
// once, even while every slot is busy and nothing can be admitted.
TEST_CASE(ServerUnitFixture,
          test_scheduler_finishes_a_prefix_waiter_whose_client_left) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    auto backend_owner = std::make_unique<SchedulerPrefixBackend>();
    SchedulerPrefixBackend & backend = *backend_owner;
    backend.engine.decode_token = 7;     // not EOS: both slots keep decoding
    backend.engine.step_delay_ms = 20;   // ~60 steps: over a second
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 8;
    config.concurrent_prefix_cache_max_bytes = 4096;
    config.concurrent_prefix_cache = true;
    config.admission_coalesce_ms = 0;
    config.shared_prefix_wait_min_tokens = 2;
    HttpServer server(engine, tokenizer, config);

    // The leader and the waiter share their head; the third takes the other
    // slot, so the waiter has nowhere to go.
    std::vector<std::unique_ptr<ServerJob>> jobs;
    std::vector<int> fds;
    for (const auto & prompt : {std::vector<int32_t>{1, 100, 3, 101, 4},
                                std::vector<int32_t>{1, 100, 3, 201, 4},
                                std::vector<int32_t>{1, 300, 5, 301, 4}}) {
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        fds.push_back(sockets[0]);
        fds.push_back(sockets[1]);
        auto job = std::make_unique<ServerJob>();
        job->fd = sockets[0];
        job->req.format = ApiFormat::OPENAI_CHAT;
        job->req.prompt_tokens = prompt;
        job->req.max_output = 400;
        job->req.stream = false;
        job->req.model = "scheduler-test";
        job->req.response_id = "job-" + std::to_string(jobs.size());
        SchedulerTestHarness::enqueue(server, job.get());
        jobs.push_back(std::move(job));
    }
    std::thread scheduler([&] {
        SchedulerTestHarness::run(server, backend.engine);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    ServerJob & waiter = *jobs[1];
    waiter.client_disconnected.store(true, std::memory_order_release);
    bool waiter_done = false;
    {
        std::unique_lock<std::mutex> lock(waiter.mu);
        waiter_done = waiter.cv.wait_for(lock, std::chrono::milliseconds(500),
                                         [&] { return waiter.done; });
    }
    bool slots_busy = true;
    for (const size_t i : {(size_t)0, (size_t)2}) {
        std::lock_guard<std::mutex> lock(jobs[i]->mu);
        slots_busy &= !jobs[i]->done;
    }
    SchedulerTestHarness::stop(server);
    scheduler.join();
    for (const int fd : fds) close(fd);
    unlink(path.c_str());

    TEST_ASSERT(slots_busy);   // both other requests were still decoding
    TEST_ASSERT(waiter_done);
}

TEST_CASE(ServerUnitFixture,
          test_scheduler_counts_restore_only_after_engine_attempts_it) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend_owner = std::make_unique<SchedulerPrefixBackend>();
    SchedulerPrefixBackend & backend = *backend_owner;
    backend.engine.defer_restore.store(true, std::memory_order_relaxed);
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 2;
    config.concurrent_prefix_cache_max_bytes = 1024;
    config.concurrent_prefix_cache = true;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);
    PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
    cache.confirm_inline_snap(
        /*slot=*/0, /*target_cut=*/2, {1, 100}, false, 128);

    int sockets[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);

    ServerJob job;
    job.fd = sockets[0];
    job.req.format = ApiFormat::OPENAI_CHAT;
    job.req.prompt_tokens = {1, 100, 999};
    job.req.max_output = 1;
    job.req.stream = false;
    job.req.model = "scheduler-test";
    job.req.response_id = "restore-after-busy";

    SchedulerTestHarness::enqueue(server, &job);
    std::thread scheduler([&] {
        SchedulerTestHarness::run(server, backend.engine);
    });

    const auto busy_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!backend.engine.returned_busy_before_restore.load(
               std::memory_order_relaxed) &&
           std::chrono::steady_clock::now() < busy_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool returned_busy =
        backend.engine.returned_busy_before_restore.load(
            std::memory_order_relaxed);
    const auto pre_attempt_stats = cache.stats();
    backend.engine.defer_restore.store(false, std::memory_order_relaxed);

    std::unique_lock<std::mutex> lock(job.mu);
    const bool done = job.cv.wait_for(
        lock, std::chrono::seconds(5), [&] { return job.done; });
    lock.unlock();
    SchedulerTestHarness::stop(server);
    scheduler.join();

    close(sockets[0]);
    close(sockets[1]);
    unlink(path.c_str());

    TEST_ASSERT(done);
    TEST_ASSERT(returned_busy);
    TEST_ASSERT(pre_attempt_stats.restore_attempts == 0);
    TEST_ASSERT(pre_attempt_stats.restore_invalidations == 0);
    TEST_ASSERT(pre_attempt_stats.restore_stall_us_total == 0);
    TEST_ASSERT(pre_attempt_stats.restore_stall_us_max == 0);

    const auto stats = cache.stats();
    TEST_ASSERT(stats.restore_attempts == 1);
    TEST_ASSERT(stats.restore_invalidations == 0);
    TEST_ASSERT(stats.restore_stall_us_total == 2500);
}

TEST_CASE(ServerUnitFixture,
          test_scheduler_rejects_malformed_restore_and_drops_stale_entry) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend_owner = std::make_unique<SchedulerPrefixBackend>();
    SchedulerPrefixBackend & backend = *backend_owner;
    backend.engine.malformed_restore.store(true, std::memory_order_relaxed);
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 2;
    config.concurrent_prefix_cache_max_bytes = 1024;
    config.concurrent_prefix_cache = true;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);
    PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
    cache.confirm_inline_snap(
        /*slot=*/0, /*target_cut=*/2, {1, 100}, false, 128);

    int sockets[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);

    ServerJob job;
    job.fd = sockets[0];
    job.req.format = ApiFormat::OPENAI_CHAT;
    job.req.prompt_tokens = {1, 100, 999};
    job.req.max_output = 1;
    job.req.stream = false;
    job.req.model = "scheduler-test";
    job.req.response_id = "malformed-restore";

    SchedulerTestHarness::enqueue(server, &job);
    std::thread scheduler([&] {
        SchedulerTestHarness::run(server, backend.engine);
    });

    std::unique_lock<std::mutex> lock(job.mu);
    const bool done = job.cv.wait_for(
        lock, std::chrono::seconds(5), [&] { return job.done; });
    lock.unlock();
    SchedulerTestHarness::stop(server);
    scheduler.join();

    close(sockets[0]);
    close(sockets[1]);
    unlink(path.c_str());

    TEST_ASSERT(done);
    TEST_ASSERT(cache.lookup_candidate({1, 100, 999}, 2).first == -1);
    TEST_ASSERT(backend.engine.discarded ==
                std::vector<PrefixStoreRef>({{1, 2}}));
    const auto stats = cache.stats();
    TEST_ASSERT(stats.restore_attempts == 1);
    TEST_ASSERT(stats.restore_invalidations == 1);
    TEST_ASSERT(stats.restore_stall_us_total == 2500);
}

// A long prompt shares the time with a decoding request: after each of its
// chunks the decoder steps alone for as long as the chunk took. Prompt steps
// here take 40 ms and decode steps 2 ms.
namespace {
class TimeShareEngine final : public BatchEngine {
public:
    explicit TimeShareEngine(int long_prompt_tokens = 0)
        : long_prompt_tokens_(long_prompt_tokens) {}
    int slot_count() const override { return (int)slots_.size(); }
    int max_context() const override { return 4096; }
    bool token_is_eos(int32_t) const override { return false; }
    StepPlanLimits step_plan_limits(int decode_rows) const override {
        return {decode_rows > 0 ? 1 : 2, 16, 32, 16, /*prefill_time_share=*/0.5,
                long_prompt_tokens_};
    }
    AdmitResult admit(uint64_t, const std::vector<int32_t> & prompt, const SamplerCfg &) override {
        AdmitResult result;
        int slot = -1;
        for (int i = 0; i < (int)slots_.size() && slot < 0; ++i)
            if (!slots_[(size_t)i].active) slot = i;
        if (slot < 0) {
            result.status = AdmitResult::Status::busy;
            return result;
        }
        slots_[(size_t)slot] = {true, (int)prompt.size()};
        result.status = AdmitResult::Status::admitted;
        result.slot = slot;
        return result;
    }
    StepResult step(const StepPlan & plan) override {
        StepResult result;
        for (const StepInput & input : plan.decode) result.decode.push_back({input.slot, 7, false, {}});
        for (const PrefillSlice & slice : plan.prefills) {
            Slot & slot = slots_[(size_t)slice.slot];
            slot.remaining -= std::min(slot.remaining, slice.max_tokens);
            PrefillOutput out;
            out.slot = slice.slot;
            out.status = slot.remaining == 0 ? PrefillOutput::Status::completed
                                             : PrefillOutput::Status::advanced;
            if (slot.remaining == 0) out.token = 7;
            result.prefills.push_back(out);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(plan.prefills.empty() ? 2 : 40));
        std::unique_lock<std::mutex> lock(mu);
        steps.push_back({(int)plan.decode.size(), (int)plan.prefills.size()});
        std::vector<int> chunk_slots;
        for (const PrefillSlice & slice : plan.prefills) chunk_slots.push_back(slice.slot);
        prompt_slots.push_back(std::move(chunk_slots));
        stepped_.notify_all();
        released_.wait(lock, [&] { return !held_; });
        return result;
    }
    void retire(int slot) override { slots_[(size_t)slot] = {}; }

    // While held, the scheduler waits after each step, so a test can queue
    // work at a known point of the schedule.
    void hold() { std::lock_guard<std::mutex> lock(mu); held_ = true; }
    void release() {
        { std::lock_guard<std::mutex> lock(mu); held_ = false; }
        released_.notify_all();
    }
    bool wait_steps(size_t n) {
        std::unique_lock<std::mutex> lock(mu);
        return stepped_.wait_for(lock, std::chrono::seconds(10), [&] { return steps.size() >= n; });
    }

    std::mutex mu;
    std::vector<std::pair<int, int>> steps;  // (decode rows, prompt chunks)
    std::vector<std::vector<int>> prompt_slots;  // the slots each step prefilled

private:
    struct Slot { bool active = false; int remaining = 0; };
    std::array<Slot, 3> slots_{};
    int long_prompt_tokens_;
    std::condition_variable stepped_, released_;
    bool held_ = false;
};
}  // namespace

namespace {
struct TimeShareBackend : MockBackend {
    explicit TimeShareBackend(int long_prompt_tokens = 0) : engine(long_prompt_tokens) {}
    TimeShareEngine engine;
    BatchEngine * batch_engine() override { return &engine; }
};
}  // namespace

// A chat that decodes, then prompts (128 tokens each: 8 chunks) beside it.
// Returns the most decode-only steps the chat took between two prompt chunks.
namespace {
static int decode_only_steps_between_chunks(int long_prompt_tokens,
                                            int prompts = 1) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    auto backend_owner = std::make_unique<TimeShareBackend>(long_prompt_tokens);
    TimeShareBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 4096;
    config.prefix_cache_cap = 0;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);

    int fds[6] = {-1, -1, -1, -1, -1, -1};
    for (int i = 0; i <= prompts; ++i)
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds + 2 * i) == 0);
    const auto make_job = [](ServerJob & job, int fd, int prompt, int output, const char * id) {
        job.fd = fd;
        job.req.format = ApiFormat::OPENAI_CHAT;
        job.req.prompt_tokens.assign((size_t)prompt, 100);
        job.req.max_output = output;
        job.req.stream = false;
        job.req.model = "scheduler-test";
        job.req.response_id = id;
    };
    ServerJob chat, documents[2];
    make_job(chat, fds[0], 4, 400, "chat");
    for (int i = 0; i < prompts; ++i)
        make_job(documents[i], fds[2 + 2 * i], 128, 1, i ? "document-2" : "document");
    SchedulerTestHarness::enqueue(server, &chat);
    std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    // Queue the prompts while the scheduler waits after a step, so they are
    // admitted together and prefill side by side.
    backend.engine.hold();
    size_t stepped = 0;
    {
        std::lock_guard<std::mutex> lock(backend.engine.mu);
        stepped = backend.engine.steps.size();
    }
    TEST_ASSERT(backend.engine.wait_steps(stepped + 1));
    for (int i = 0; i < prompts; ++i) SchedulerTestHarness::enqueue(server, &documents[i]);
    backend.engine.release();
    const auto wait_done = [](ServerJob & job) {
        std::unique_lock<std::mutex> lock(job.mu);
        return job.cv.wait_for(lock, std::chrono::seconds(10), [&] { return job.done; });
    };
    bool done = true;
    for (int i = 0; i < prompts; ++i) done &= wait_done(documents[i]);
    done &= wait_done(chat);
    SchedulerTestHarness::stop(server);
    scheduler.join();
    for (const int fd : fds) if (fd >= 0) close(fd);
    unlink(path.c_str());
    TEST_ASSERT(done);

    int chunks_beside = 0, alone_between = 0, alone_run = 0;
    bool after_chunk = false;
    for (const auto & [decode, chunks] : backend.engine.steps) {
        if (chunks > 0 && decode > 0) {
            if (after_chunk) alone_between = std::max(alone_between, alone_run);
            ++chunks_beside;
            after_chunk = true;
            alone_run = 0;
        } else if (chunks == 0 && decode > 0 && after_chunk) {
            ++alone_run;
        }
    }
    TEST_ASSERT(chunks_beside >= 2);
    return alone_between;
}
}  // namespace

TEST_CASE(ServerUnitFixture, test_scheduler_gives_decoders_time_beside_a_long_prompt) {
    // Between two chunks of the long prompt that ran beside the chat, the chat
    // stepped alone: several decode-only steps, not none.
    TEST_ASSERT(decode_only_steps_between_chunks(/*long_prompt_tokens=*/0) >= 5);
    // A prompt under the engine's long-prompt size keeps every step.
    TEST_ASSERT(decode_only_steps_between_chunks(/*long_prompt_tokens=*/256) == 0);
}

// Subagents starting together: two prompts, each under the long-prompt size,
// are long work together, and the chat beside them gets its time back.
TEST_CASE(ServerUnitFixture, test_scheduler_gives_decoders_time_beside_prompts_together) {
    TEST_ASSERT(decode_only_steps_between_chunks(/*long_prompt_tokens=*/200, /*prompts=*/2) >= 5);
    TEST_ASSERT(decode_only_steps_between_chunks(/*long_prompt_tokens=*/300, /*prompts=*/2) == 0);
}

// Shutdown while a residency operation waits behind a decoding chat: the
// scheduler answers the request queued behind it, and the operation's client
// gives up once the serving thread is gone.
TEST_CASE(ServerUnitFixture, test_scheduler_shutdown_answers_requests_behind_a_residency_operation) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    auto backend_owner = std::make_unique<TimeShareBackend>();
    TimeShareBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 4096;
    config.prefix_cache_cap = 0;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);

    int fds[4] = {-1, -1, -1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds + 2) == 0);
    const auto make_job = [](ServerJob & job, int fd, const char * id) {
        job.fd = fd;
        job.req.format = ApiFormat::OPENAI_CHAT;
        job.req.prompt_tokens.assign(4, 100);
        job.req.max_output = 400;
        job.req.stream = false;
        job.req.model = "scheduler-test";
        job.req.response_id = id;
    };
    ServerJob chat, queued;
    make_job(chat, fds[0], "chat");
    make_job(queued, fds[2], "queued");
    SchedulerTestHarness::enqueue(server, &chat);
    std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    backend.engine.hold();
    size_t stepped = 0;
    {
        std::lock_guard<std::mutex> lock(backend.engine.mu);
        stepped = backend.engine.steps.size();
    }
    TEST_ASSERT(backend.engine.wait_steps(stepped + 1));

    bool release_ok = true;
    std::string error;
    std::thread client([&] { release_ok = SchedulerTestHarness::request_release(server, {0}, error); });
    while (!SchedulerTestHarness::residency_pending(server)) std::this_thread::yield();
    SchedulerTestHarness::enqueue(server, &queued);
    SchedulerTestHarness::stop(server);
    backend.engine.release();
    scheduler.join();
    bool queued_done = false;
    {
        std::lock_guard<std::mutex> lock(queued.mu);
        queued_done = queued.done;
    }
    SchedulerTestHarness::cancel_residency(server);
    client.join();
    for (const int fd : fds) close(fd);
    unlink(path.c_str());
    TEST_ASSERT(queued_done);
    TEST_ASSERT(!release_ok);
}

// A prompt that fits in one step runs before a longer one, alone.
TEST_CASE(ServerUnitFixture, test_scheduler_runs_a_short_prompt_before_a_long_one) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    auto backend_owner = std::make_unique<TimeShareBackend>();
    TimeShareBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 4096;
    config.prefix_cache_cap = 0;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);

    int fds[4] = {-1, -1, -1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds + 2) == 0);
    ServerJob document, question;
    for (auto [job, fd, prompt, id] : {std::tuple{&document, fds[0], 128, "document"},
                                       std::tuple{&question, fds[2], 4, "question"}}) {
        job->fd = fd;
        job->req.format = ApiFormat::OPENAI_CHAT;
        job->req.prompt_tokens.assign((size_t)prompt, 100);
        job->req.max_output = 1;
        job->req.stream = false;
        job->req.model = "scheduler-test";
        job->req.response_id = id;
    }
    SchedulerTestHarness::enqueue(server, &document);
    std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    SchedulerTestHarness::enqueue(server, &question);
    const auto wait_done = [](ServerJob & job) {
        std::unique_lock<std::mutex> lock(job.mu);
        return job.cv.wait_for(lock, std::chrono::seconds(10), [&] { return job.done; });
    };
    const bool done = wait_done(question) && wait_done(document);
    SchedulerTestHarness::stop(server);
    scheduler.join();
    for (const int fd : fds) close(fd);
    unlink(path.c_str());
    TEST_ASSERT(done);

    // The question's step carried only the question; the document went on after.
    int question_step = -1, last_document_step = -1;
    for (int i = 0; i < (int)backend.engine.prompt_slots.size(); ++i) {
        const auto & chunk_slots = backend.engine.prompt_slots[(size_t)i];
        if (chunk_slots == std::vector<int>{1}) question_step = i;
        if (std::find(chunk_slots.begin(), chunk_slots.end(), 0) != chunk_slots.end()) last_document_step = i;
    }
    TEST_ASSERT(question_step > 0);
    TEST_ASSERT(last_document_step > question_step);
}

// An engine that thinks in a loop of 10, 11, 12 and answers (EOS) once the
// close marker is fed back. It bursts four tokens when allowed.
namespace {
class LoopingThinkerEngine final : public BatchEngine {
public:
    int slot_count() const override { return 1; }
    int max_context() const override { return 4096; }
    bool token_is_eos(int32_t token) const override { return token == 2; }
    int max_decode_tokens() const override { return 4; }
    StepPlanLimits step_plan_limits(int) const override { return {1, 64, 64, 64}; }
    AdmitResult admit(uint64_t, const std::vector<int32_t> &, const SamplerCfg &) override {
        AdmitResult result;
        result.status = active_ ? AdmitResult::Status::busy : AdmitResult::Status::admitted;
        result.slot = 0;
        active_ = true;
        return result;
    }
    StepResult step(const StepPlan & plan) override {
        StepResult result;
        for (const PrefillSlice & slice : plan.prefills) {
            PrefillOutput out;
            out.slot = slice.slot;
            out.status = PrefillOutput::Status::completed;
            out.token = next();
            result.prefills.push_back(out);
        }
        for (const StepInput & input : plan.decode) {
            closed_ |= input.token == 31;
            DecodeOutput out;
            out.slot = input.slot;
            const int burst = input.allow_speculation ? 4 : 1;
            for (int i = 1; i < burst; ++i) out.committed_tokens.push_back(next());
            out.token = next();
            steps.push_back({input.token, input.allow_speculation, (int)out.committed_tokens.size()});
            result.decode.push_back(std::move(out));
        }
        return result;
    }
    void retire(int) override { active_ = false; }

    struct Step { int32_t input; bool speculation; int committed; };
    std::vector<Step> steps;

private:
    int32_t next() { return closed_ ? 2 : (int32_t)(10 + n_++ % 3); }
    bool active_ = false;
    bool closed_ = false;
    int n_ = 0;
};
}  // namespace

namespace {
struct LoopingThinkerBackend : MockBackend {
    LoopingThinkerEngine engine;
    BatchEngine * batch_engine() override { return &engine; }
};
}  // namespace

// Runs one greedy thinking request whose thinking loops through the
// scheduler; loop_repeats < 0 keeps the default --thinking-loop-repeats.
namespace {
static std::vector<LoopingThinkerEngine::Step> run_looping_thinker(int loop_repeats) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    auto backend_owner = std::make_unique<LoopingThinkerBackend>();
    LoopingThinkerBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 4096;
    config.prefix_cache_cap = 0;
    config.admission_coalesce_ms = 0;
    config.think_close_token_ids = {30, 31};
    config.think_marker_token_ids = {31};
    if (loop_repeats >= 0) config.thinking_loop_repeats = loop_repeats;
    HttpServer server(engine, tokenizer, config);

    int fds[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    ServerJob job;
    job.fd = fds[0];
    job.req.format = ApiFormat::OPENAI_CHAT;
    job.req.prompt_tokens = {1, 100, 3, 101, 4};
    job.req.max_output = 400;
    job.req.thinking_opt_in = true;
    job.req.per_req_phase1_cap = 300;
    job.req.per_req_reply_budget = 50;
    job.req.stream = false;
    job.req.model = "scheduler-test";
    job.req.response_id = "thinker";
    SchedulerTestHarness::enqueue(server, &job);
    std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
    bool done = false;
    {
        std::unique_lock<std::mutex> lock(job.mu);
        done = job.cv.wait_for(lock, std::chrono::seconds(10), [&] { return job.done; });
    }
    SchedulerTestHarness::stop(server);
    scheduler.join();
    close(fds[0]);
    close(fds[1]);
    unlink(path.c_str());
    TEST_ASSERT(done);
    return backend.engine.steps;
}
}  // namespace

// Tokens generated before the step that feeds the first close token, or -1
// when thinking never closed.
namespace {
static int tokens_before_close(const std::vector<LoopingThinkerEngine::Step> & steps) {
    int generated = 1;
    for (const auto & step : steps) {
        if (step.input == 30) return generated;
        generated += step.committed + 1;
    }
    return -1;
}
}  // namespace

// Thinking speculates while the budget is far from its close, and with
// --thinking-loop-repeats a loop closes it: the close starts on a step that
// emitted one token, never inside a burst, and the request answers instead of
// looping to its cap.
TEST_CASE(ServerUnitFixture, test_scheduler_thinking_speculates_and_a_loop_closes_it) {
    const auto steps = run_looping_thinker(6);
    int bursts = 0, close_step = -1;
    for (int i = 0; i < (int)steps.size(); ++i) {
        if (close_step < 0 && steps[(size_t)i].input == 30) close_step = i;
        bursts += close_step < 0 && steps[(size_t)i].committed > 0;
    }
    TEST_ASSERT(bursts > 0);           // thinking speculated before its close
    TEST_ASSERT(close_step > 0);       // the loop was closed
    TEST_ASSERT(!steps[(size_t)close_step - 1].speculation);
    TEST_ASSERT(steps[(size_t)close_step - 1].committed == 0);
    TEST_ASSERT(tokens_before_close(steps) < 120);  // well short of the thinking cap
}

// By default the server leaves looping thinking alone, as vLLM and SGLang do:
// only the thinking budget the request asked for closes it.
TEST_CASE(ServerUnitFixture, test_scheduler_thinking_loop_runs_to_its_budget_by_default) {
    // The loop closes thinking at ~80 tokens when the closer is on; by
    // default it runs to the request's 300-token thinking cap.
    TEST_ASSERT(tokens_before_close(run_looping_thinker(-1)) >= 300);
}

// Short prompts arriving one after another hold a longer one back for a
// few steps at most.
TEST_CASE(ServerUnitFixture, test_scheduler_short_prompts_do_not_stall_a_long_one) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    auto backend_owner = std::make_unique<TimeShareBackend>();
    TimeShareBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 4096;
    config.prefix_cache_cap = 0;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);

    constexpr int kQuestions = 12;
    std::vector<int> fds;
    std::vector<ServerJob> jobs(kQuestions + 1);
    for (int i = 0; i <= kQuestions; ++i) {
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        fds.push_back(sockets[0]);
        fds.push_back(sockets[1]);
        ServerJob & job = jobs[(size_t)i];
        job.fd = sockets[0];
        job.req.format = ApiFormat::OPENAI_CHAT;
        job.req.prompt_tokens.assign(i ? 4 : 128, 100);
        job.req.max_output = 1;
        job.req.stream = false;
        job.req.model = "scheduler-test";
        job.req.response_id = i ? "question" : "document";
    }
    // The questions arrive after the document's first chunk, with seven left.
    backend.engine.hold();
    SchedulerTestHarness::enqueue(server, &jobs[0]);
    std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
    const bool started = backend.engine.wait_steps(1);
    for (int i = 1; i <= kQuestions; ++i) SchedulerTestHarness::enqueue(server, &jobs[(size_t)i]);
    backend.engine.release();
    TEST_ASSERT(started);
    bool done = true;
    for (ServerJob & job : jobs) {
        std::unique_lock<std::mutex> lock(job.mu);
        done &= job.cv.wait_for(lock, std::chrono::seconds(10), [&] { return job.done; });
    }
    SchedulerTestHarness::stop(server);
    scheduler.join();
    for (const int fd : fds) close(fd);
    unlink(path.c_str());
    TEST_ASSERT(done);

    // The longest run of steps that prefilled questions while the document,
    // with chunks left, sat out.
    int last_document_step = -1;
    for (int i = 0; i < (int)backend.engine.prompt_slots.size(); ++i) {
        const auto & chunk_slots = backend.engine.prompt_slots[(size_t)i];
        if (std::find(chunk_slots.begin(), chunk_slots.end(), 0) != chunk_slots.end()) last_document_step = i;
    }
    int run = 0, longest = 0;
    for (int i = 0; i < last_document_step; ++i) {
        const auto & chunk_slots = backend.engine.prompt_slots[(size_t)i];
        if (chunk_slots.empty()) continue;
        const bool document = std::find(chunk_slots.begin(), chunk_slots.end(), 0) != chunk_slots.end();
        run = document ? 0 : run + 1;
        longest = std::max(longest, run);
    }
    TEST_ASSERT(longest >= 1);  // the questions still go first
    TEST_ASSERT(longest <= 4);
}

// Regression test: an empty step plan produced by KV reservation recovery
// must not erase the short-first anti-starvation streak, or short prompts get
// another full 4-step preferential window ahead of a waiting long prompt.
TEST_CASE(ServerUnitFixture, test_scheduler_empty_plan_preserves_short_first_streak) {
    class EmptyPlanShortFirstEngine final : public BatchEngine {
    public:
        int slot_count() const override { return 2; }
        int max_context() const override { return 4096; }
        bool token_is_eos(int32_t) const override { return false; }
        StepPlanLimits step_plan_limits(int) const override {
            return {2, 16, 32, 16, /*prefill_time_share=*/0.5, 0};
        }
        AdmitResult admit(uint64_t, const std::vector<int32_t> & prompt,
                          const SamplerCfg &) override {
            AdmitResult result;
            for (int i = 0; i < 2; ++i) {
                if (!slots_[(size_t)i].active) {
                    slots_[(size_t)i] = {true, false, (int)prompt.size()};
                    result.status = AdmitResult::Status::admitted;
                    result.slot = i;
                    return result;
                }
            }
            result.status = AdmitResult::Status::busy;
            return result;
        }
        bool reserve_decode(const StepPlan & plan) override {
            if (!injected_empty_plan_ && short_only_steps_ == 4 &&
                !plan.decode.empty()) {
                return false;
            }
            if (!injected_empty_plan_ && short_only_steps_ == 4 &&
                plan.decode.empty() && plan.prefills.empty()) {
                injected_empty_plan_ = true;
            }
            return true;
        }
        KvOffloadState kv_offload_state(int slot) const override {
            const bool p = slots_[(size_t)slot].parked;
            return {p, false, p ? 64u : 0u};
        }
        bool offload_kv(int slot, size_t, std::string &) override {
            if (slot != 0 || !slots_[0].active || slots_[0].parked) return false;
            slots_[0].parked = true;
            return true;
        }
        bool kv_restore_feasible(int slot) const override {
            return slots_[(size_t)slot].parked;
        }
        bool restore_kv(int slot, std::string &) override {
            if (!slots_[(size_t)slot].parked) return false;
            slots_[(size_t)slot].parked = false;
            return true;
        }
        StepResult step(const StepPlan & plan) override {
            StepResult result;
            for (const StepInput & input : plan.decode) {
                result.decode.push_back({input.slot, 7, false, {}});
            }
            bool had_long = false;
            for (const PrefillSlice & slice : plan.prefills) {
                Slot & slot = slots_[(size_t)slice.slot];
                slot.remaining -= std::min(slot.remaining, slice.max_tokens);
                if (slice.slot == 0) had_long = true;
                PrefillOutput out;
                out.slot = slice.slot;
                out.status = slot.remaining == 0 ? PrefillOutput::Status::completed
                                                 : PrefillOutput::Status::advanced;
                if (slot.remaining == 0) out.token = 7;
                result.prefills.push_back(out);
            }
            if (!plan.prefills.empty()) {
                if (had_long) {
                    short_only_steps_ = 0;
                } else {
                    ++short_only_steps_;
                }
            }
            std::unique_lock<std::mutex> lock(mu_);
            std::vector<int> chunk_slots;
            for (const PrefillSlice & slice : plan.prefills) {
                chunk_slots.push_back(slice.slot);
            }
            prompt_slots.push_back(std::move(chunk_slots));
            stepped_.notify_all();
            released_.wait(lock, [&] { return !held_; });
            return result;
        }
        void retire(int slot) override { slots_[(size_t)slot] = {}; }

        void hold() { std::lock_guard<std::mutex> lock(mu_); held_ = true; }
        void release() {
            { std::lock_guard<std::mutex> lock(mu_); held_ = false; }
            released_.notify_all();
        }
        bool wait_steps(size_t n) {
            std::unique_lock<std::mutex> lock(mu_);
            return stepped_.wait_for(lock, std::chrono::seconds(10),
                                     [&] { return prompt_slots.size() >= n; });
        }

        std::vector<std::vector<int>> prompt_slots;
        bool injected_empty_plan() const { return injected_empty_plan_; }

    private:
        struct Slot { bool active = false; bool parked = false; int remaining = 0; };
        std::array<Slot, 2> slots_{};
        int short_only_steps_ = 0;
        bool injected_empty_plan_ = false;
        std::mutex mu_;
        std::condition_variable stepped_, released_;
        bool held_ = false;
    };

    struct EmptyPlanBackend : MockBackend {
        EmptyPlanShortFirstEngine engine;
        BatchEngine * batch_engine() override { return &engine; }
    };

    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    auto backend_owner = std::make_unique<EmptyPlanBackend>();
    EmptyPlanBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 4096;
    config.prefix_cache_cap = 0;
    config.admission_coalesce_ms = 0;
    config.decode_kv_offload_bytes = 1024;
    HttpServer server(engine, tokenizer, config);

    constexpr int kShort = 9;
    std::vector<int> fds;
    std::vector<ServerJob> jobs(kShort + 1);
    for (int i = 0; i <= kShort; ++i) {
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        fds.push_back(sockets[0]);
        fds.push_back(sockets[1]);
        ServerJob & job = jobs[(size_t)i];
        job.fd = sockets[0];
        job.req.format = ApiFormat::OPENAI_CHAT;
        job.req.prompt_tokens.assign(i ? 4 : 128, 100);
        // Short #4 (i == 4) decodes 1 extra token so reserve_decode() can
        // trigger an empty plan right after the 4th short-first step.
        job.req.max_output = (i == 4) ? 2 : 1;
        job.req.stream = false;
        job.req.model = "scheduler-test";
        job.req.response_id = i ? ("short-" + std::to_string(i)) : "document";
    }

    backend.engine.hold();
    SchedulerTestHarness::enqueue(server, &jobs[0]);
    std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
    const bool started = backend.engine.wait_steps(1);
    for (int i = 1; i <= kShort; ++i) {
        SchedulerTestHarness::enqueue(server, &jobs[(size_t)i]);
    }
    backend.engine.release();

    bool done = started;
    if (started) {
        for (ServerJob & job : jobs) {
            std::unique_lock<std::mutex> lock(job.mu);
            done &= job.cv.wait_for(lock, std::chrono::seconds(10),
                                    [&] { return job.done; });
        }
    }
    SchedulerTestHarness::stop(server);
    scheduler.join();
    for (const int fd : fds) close(fd);
    unlink(path.c_str());

    TEST_ASSERT(started);
    TEST_ASSERT(done);
    TEST_ASSERT(backend.engine.injected_empty_plan());

    int last_doc_step = -1;
    for (int i = 0; i < (int)backend.engine.prompt_slots.size(); ++i) {
        const auto & s = backend.engine.prompt_slots[(size_t)i];
        if (std::find(s.begin(), s.end(), 0) != s.end()) last_doc_step = i;
    }
    int run = 0, longest = 0;
    for (int i = 0; i < last_doc_step; ++i) {
        const auto & s = backend.engine.prompt_slots[(size_t)i];
        if (s.empty()) continue;
        const bool doc = std::find(s.begin(), s.end(), 0) != s.end();
        run = doc ? 0 : run + 1;
        longest = std::max(longest, run);
    }
    TEST_ASSERT(longest == 4);
}

// Every decode step verifies a drafted chain of 8 positions; the first step
// accepts 4 of them, the second 2.
namespace {
class SpecRoundEngine final : public BatchEngine {
public:
    int slot_count() const override { return 1; }
    int max_context() const override { return 4096; }
    bool token_is_eos(int32_t) const override { return false; }
    StepPlanLimits step_plan_limits(int) const override { return {1, 16, 16, 16}; }
    AdmitResult admit(uint64_t, const std::vector<int32_t> &, const SamplerCfg &) override {
        AdmitResult result;
        result.status = AdmitResult::Status::admitted;
        result.slot = 0;
        return result;
    }
    StepResult step(const StepPlan & plan) override {
        StepResult result;
        for (const StepInput & input : plan.decode) {
            DecodeOutput out;
            out.slot = input.slot;
            out.committed_tokens = {8, 7, 8};
            out.token = 7;
            out.spec_offered = 8;
            out.spec_accepted = rounds++ == 0 ? 4 : 2;
            result.decode.push_back(std::move(out));
        }
        for (const PrefillSlice & slice : plan.prefills) {
            PrefillOutput out;
            out.slot = slice.slot;
            out.status = PrefillOutput::Status::completed;
            out.token = 7;
            result.prefills.push_back(out);
        }
        return result;
    }
    void retire(int) override {}

    int rounds = 0;
};
}  // namespace

namespace {
struct SpecRoundBackend : MockBackend {
    SpecRoundEngine engine;
    BatchEngine * batch_engine() override { return &engine; }
};
}  // namespace

// A request the parallel scheduler decoded with drafted rounds reports, in
// its response usage and its /status perf record, that it speculated and
// the rounds' acceptance.
TEST_CASE(ServerUnitFixture, test_scheduler_perf_record_reports_speculative_rounds) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    auto backend_owner = std::make_unique<SpecRoundBackend>();
    SpecRoundBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 4096;
    config.prefix_cache_cap = 0;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);

    int fds[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    ServerJob job;
    job.fd = fds[0];
    job.req.format = ApiFormat::OPENAI_CHAT;
    job.req.prompt_tokens.assign(4, 100);
    job.req.max_output = 9;  // the prefill's token, then two rounds of 4
    job.req.stream = false;
    job.req.model = "scheduler-test";
    job.req.response_id = "spec";
    SchedulerTestHarness::enqueue(server, &job);
    std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
    bool done = false;
    {
        std::unique_lock<std::mutex> lock(job.mu);
        done = job.cv.wait_for(lock, std::chrono::seconds(10), [&] { return job.done; });
    }
    SchedulerTestHarness::stop(server);
    scheduler.join();
    std::string reply;
    char buf[4096];
    ssize_t got;
    while ((got = recv(fds[1], buf, sizeof(buf), MSG_DONTWAIT)) > 0) {
        reply.append(buf, (size_t)got);
    }
    for (const int fd : fds) close(fd);
    unlink(path.c_str());
    TEST_ASSERT(done);
    TEST_ASSERT(backend.engine.rounds == 2);

    // The response's usage reports the same speculation as /status.
    const size_t body = reply.find("\r\n\r\n");
    TEST_ASSERT(body != std::string::npos);
    const json usage = json::parse(reply.substr(body + 4))["usage"];
    TEST_ASSERT(usage["spec_decode_ran"] == true);
    TEST_ASSERT(std::abs(usage["accept_rate"].get<double>() - 6.0 / 12.0) < 1e-6);

    const json perf = SchedulerTestHarness::status_json(server)["perf_history"];
    TEST_ASSERT(perf.size() == 1);
    TEST_ASSERT(perf[0]["completion_tokens"] == 9);
    TEST_ASSERT(perf[0]["spec_decode"] == true);
    // The second round had room for 4 of its 8 positions, as single-lane
    // decode counts a round that reaches the output budget.
    TEST_ASSERT(std::abs(perf[0]["accept_rate"].get<double>() - 6.0 / 12.0) < 1e-6);
}

TEST_CASE(ServerUnitFixture,
          test_scheduler_discards_unrequested_restored_checkpoint) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend_owner = std::make_unique<SchedulerPrefixBackend>();
    SchedulerPrefixBackend & backend = *backend_owner;
    backend.engine.unrequested_restore.store(true, std::memory_order_relaxed);
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 2;
    config.concurrent_prefix_cache_max_bytes = 1024;
    config.concurrent_prefix_cache = true;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);
    PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
    cache.confirm_inline_snap(
        /*slot=*/0, /*target_cut=*/2, {1, 100}, false, 128);

    int sockets[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);

    ServerJob job;
    job.fd = sockets[0];
    job.req.format = ApiFormat::OPENAI_CHAT;
    job.req.prompt_tokens = {1, 100, 999};
    job.req.max_output = 1;
    job.req.stream = false;
    job.req.model = "scheduler-test";
    job.req.response_id = "unrequested-restore";

    SchedulerTestHarness::enqueue(server, &job);
    std::thread scheduler([&] {
        SchedulerTestHarness::run(server, backend.engine);
    });

    std::unique_lock<std::mutex> lock(job.mu);
    const bool done = job.cv.wait_for(
        lock, std::chrono::seconds(5), [&] { return job.done; });
    lock.unlock();
    SchedulerTestHarness::stop(server);
    scheduler.join();

    close(sockets[0]);
    close(sockets[1]);
    unlink(path.c_str());

    TEST_ASSERT(done);
    TEST_ASSERT(backend.engine.discarded ==
                std::vector<PrefixStoreRef>({{2, 2}}));
    TEST_ASSERT(cache.lookup_candidate({1, 100, 999}, 2).first == 0);
}

TEST_CASE(ServerUnitFixture,
          test_scheduler_stale_restore_preserves_other_protected_capture) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend_owner = std::make_unique<SchedulerPrefixBackend>();
    SchedulerPrefixBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 2;
    config.concurrent_prefix_cache_max_bytes = 1024;
    config.concurrent_prefix_cache = true;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);
    PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
    cache.confirm_inline_snap(
        /*slot=*/0, /*target_cut=*/2, {1, 100}, false, 128);
    cache.confirm_inline_snap(
        /*slot=*/1, /*target_cut=*/2, {1, 200}, false, 128);

    int capture_sockets[2] = {-1, -1};
    int restore_sockets[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, capture_sockets) == 0);
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, restore_sockets) == 0);

    ServerJob capture_job;
    capture_job.fd = capture_sockets[0];
    capture_job.req.format = ApiFormat::OPENAI_CHAT;
    capture_job.req.prompt_tokens = {1, 300, 999};
    capture_job.req.max_output = 1;
    capture_job.req.stream = false;
    capture_job.req.model = "scheduler-test";
    capture_job.req.response_id = "capture";
    capture_job.req.pin_end_token = 2;
    capture_job.req.tools = json::array(
        {{{"type", "function"},
          {"function", {{"name", "probe"}, {"parameters", json::object()}}}}});

    ServerJob restore_job;
    restore_job.fd = restore_sockets[0];
    restore_job.req.format = ApiFormat::OPENAI_CHAT;
    restore_job.req.prompt_tokens = {1, 200, 999};
    restore_job.req.max_output = 1;
    restore_job.req.stream = false;
    restore_job.req.model = "scheduler-test";
    restore_job.req.response_id = "restore";

    SchedulerTestHarness::enqueue(server, &capture_job);
    SchedulerTestHarness::enqueue(server, &restore_job);
    std::thread scheduler([&] {
        SchedulerTestHarness::run(server, backend.engine);
    });

    const auto wait_done = [](ServerJob & job) {
        std::unique_lock<std::mutex> lock(job.mu);
        return job.cv.wait_for(lock, std::chrono::seconds(5),
                               [&] { return job.done; });
    };
    const bool capture_done = wait_done(capture_job);
    const bool restore_done = wait_done(restore_job);
    SchedulerTestHarness::stop(server);
    scheduler.join();

    close(capture_sockets[0]);
    close(capture_sockets[1]);
    close(restore_sockets[0]);
    close(restore_sockets[1]);
    unlink(path.c_str());

    TEST_ASSERT(capture_done);
    TEST_ASSERT(restore_done);
    TEST_ASSERT(backend.engine.saw_capture);
    TEST_ASSERT(backend.engine.saw_stale_restore);
    auto stats = cache.stats();
    TEST_ASSERT(stats.in_use == 1);
    TEST_ASSERT(stats.resident_bytes == 256);
    TEST_ASSERT(stats.capture_attempts == 1);
    TEST_ASSERT(stats.capture_failures == 0);
    TEST_ASSERT(stats.capture_stall_us_total == 1500);
    TEST_ASSERT(stats.restore_attempts == 1);
    TEST_ASSERT(stats.restore_invalidations == 1);
    TEST_ASSERT(stats.restore_stall_us_total == 2500);

    // Refill the stale slot. The next capture must evict this unprotected
    // entry, proving the real scheduler preserved the other request's pin.
    cache.confirm_inline_snap(
        /*slot=*/1, /*target_cut=*/2, {1, 400}, false, 128);
    auto victim = cache.reserve_inline_snap(
        {1, 500}, 0, /*prefer_tools_boundary=*/false, /*forced_cut=*/2,
        /*restore_source_slot=*/-1,
        [](int) { return 128; });
    TEST_ASSERT(victim.slot() == 1);
    victim.cancel();
}

#endif  // #if !defined(_WIN32)
namespace {
struct MockPflashCompressBackend : MockBackend {
    int compress_calls = 0;
    CompressRequest last_request;

    CompressResult compress(const CompressRequest & request) override {
        ++compress_calls;
        last_request = request;
        return CompressResult::from_compressed_ids(request.input_ids);
    }
};
}  // namespace

TEST_CASE(ServerUnitFixture,
        test_pflash_strict_chat_query_is_the_prompt_end) {
    // The server's own Qwen rendering, generation prompt and its think
    // prefix included.
    const std::string rendered = codec_text("qwen3.5",
        {{"system", "You are helpful.", ""},
         {"user", "What is the answer?", ""}},
        /*add_generation_prompt=*/true,
        /*enable_thinking=*/true);
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"What", " is", " the", " answer", "?", "user", "assistant",
         "system", "\n", "You", " are", " helpful", "."},
        rendered);
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend_owner = std::make_unique<MockPflashCompressBackend>();
    MockPflashCompressBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.pflash_keep_ratio = 1.0f;
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    config.pflash_threshold = 0;   // every message is a candidate
    {
        HttpServer server(engine, tokenizer, config);
        server.set_drafter_tokenizer(&tokenizer);

        ParsedRequest request;
        request.format = ApiFormat::OPENAI_CHAT;
        request.messages = json::array({
            {{"role", "system"}, {"content", "You are helpful."}},
            {{"role", "user"}, {"content", "What is the answer?"}},
        });
        request.prompt_tokens = tokenizer.encode(rendered);

        const std::string error =
            HttpServerTestAccess::apply_pflash_compression(server, request);
        TEST_ASSERT_MSG(error.empty(), error);
    }

    TEST_ASSERT(backend.compress_calls == 1);
    const auto & ids = backend.last_request.input_ids;
    const int im_end = tokenizer.token_to_id("<|im_end|>");
    int last_im_end = -1;
    for (int i = 0; i < (int) ids.size(); ++i) {
        if (ids[i] == im_end) last_im_end = i;
    }
    TEST_ASSERT(last_im_end > 0);
    // The scorer query is the prompt's last token, where the model starts
    // answering; nothing is parsed out of the user's text.
    TEST_ASSERT(backend.last_request.score_query_end == (int) ids.size());
    TEST_ASSERT(backend.last_request.score_query_tokens == 1);
    // The user turn's tail scores as a second query window.
    const auto turn = backend.last_request.turn_query_span;
    TEST_ASSERT(turn.begin >= 0 && turn.end == last_im_end);
    TEST_ASSERT(tokenizer.decode({ids.begin() + turn.begin, ids.begin() + turn.end})
                == "What is the answer?");
    // The generation prompt, the turn's role header and -- a short turn --
    // the whole question stay.
    bool header_pinned = false;
    bool question_pinned = false;
    bool generation_pinned = false;
    for (const auto & span : backend.last_request.required_instruction_spans) {
        const std::string text = tokenizer.decode(
            {ids.begin() + span.begin, ids.begin() + span.end});
        if (text.find("<|im_start|>user\n") != std::string::npos) {
            header_pinned = true;
        }
        if (text.find("What is the answer?") != std::string::npos) {
            question_pinned = true;
        }
        if (span.begin <= last_im_end + 2 && span.end == (int) ids.size()) {
            generation_pinned = true;
        }
    }
    TEST_ASSERT(header_pinned);
    TEST_ASSERT(question_pinned);
    TEST_ASSERT(generation_pinned);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture,
        test_pflash_strict_budget_spends_keep_ratio_on_droppable_tokens) {
    // A system prompt larger than keep_ratio x prompt used to exhaust the
    // budget (mandatory_query_exceeds_budget). It is kept and the ratio now
    // applies to the rest.
    const auto prompt = pflash_long_system_prompt_case();
    const std::string path =
        write_pflash_bpe_tokenizer_fixture(prompt.vocab, prompt.rendered);
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend_owner = std::make_unique<MockPflashBudgetBackend>();
    MockPflashBudgetBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.pflash_keep_ratio = 0.05f;
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    config.pflash_threshold = 0;   // every message is a candidate
    std::string error;
    {
        HttpServer server(engine, tokenizer, config);
        server.set_drafter_tokenizer(&tokenizer);
        ParsedRequest request;
        request.format = ApiFormat::OPENAI_CHAT;
        request.messages = prompt.messages;
        request.prompt_tokens = tokenizer.encode(prompt.rendered);
        error = HttpServerTestAccess::apply_pflash_compression(server, request);
    }
    TEST_ASSERT_MSG(error.empty(), error);
    TEST_ASSERT(backend.compress_calls == 1);
    const auto & request = backend.last_request;
    const int input = (int) request.input_ids.size();
    int system_end = -1;
    for (const auto & span : request.required_instruction_spans) {
        const std::string text = tokenizer.decode(
            {request.input_ids.begin() + span.begin,
             request.input_ids.begin() + span.end});
        if (text.find("You are helpful") != std::string::npos) {
            system_end = span.end;
        }
    }
    TEST_ASSERT(system_end > 0);   // the system prompt is still kept
    // Its tokens are charged on top of 5 % of the droppable rest.
    TEST_ASSERT(request.keep_ratio > (double) system_end / input);
    TEST_ASSERT(request.keep_ratio < 1.0f);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture,
        test_pflash_strict_refuses_system_prompt_that_overflows_context) {
    // The system prompt is never compressed: when it alone does not fit the
    // context the request fails instead of losing part of it.
    const auto prompt = pflash_long_system_prompt_case();
    const std::string path =
        write_pflash_bpe_tokenizer_fixture(prompt.vocab, prompt.rendered);
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    LuceEngine engine(std::make_unique<MockPflashBudgetBackend>());
    ServerConfig config;
    config.pflash = true;
    config.pflash_keep_ratio = 0.3f;
    config.pflash_threshold = 0;   // every message is a candidate
    config.max_ctx = 200;   // smaller than the system prompt + max_output
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    {
        HttpServer server(engine, tokenizer, config);
        server.set_drafter_tokenizer(&tokenizer);
        ParsedRequest request;
        request.format = ApiFormat::OPENAI_CHAT;
        request.messages = prompt.messages;
        request.prompt_tokens = tokenizer.encode(prompt.rendered);
        request.max_output = 16;
        const auto prepared = HttpServerTestAccess::prepare_prompt(server, request);
        TEST_ASSERT_MSG(prepared.error.find("maximum context length") != std::string::npos, prepared.error);
    }
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture,
        test_pflash_auto_threshold_counts_droppable_tokens) {
    // Auto mode: the whole prompt clears the threshold, the droppable part
    // does not -- nothing worth selecting, so the prompt goes through as is.
    const auto prompt = pflash_long_system_prompt_case();
    const std::string path =
        write_pflash_bpe_tokenizer_fixture(prompt.vocab, prompt.rendered);
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const auto ids = tokenizer.encode(prompt.rendered);

    auto backend_owner = std::make_unique<MockPflashBudgetBackend>();
    MockPflashBudgetBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.pflash = true;
    config.pflash_threshold = (int) ids.size() - 20;
    config.pflash_keep_ratio = 0.3f;
    config.max_ctx = 8192;
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    {
        HttpServer server(engine, tokenizer, config);
        server.set_drafter_tokenizer(&tokenizer);
        ParsedRequest request;
        request.format = ApiFormat::OPENAI_CHAT;
        request.messages = prompt.messages;
        request.prompt_tokens = ids;
        const auto prepared =
            HttpServerTestAccess::prepare_prompt(server, request);
        TEST_ASSERT_MSG(prepared.error.empty(), prepared.error);
        TEST_ASSERT(!prepared.compressed);
        TEST_ASSERT(prepared.tokens == ids);
    }
    TEST_ASSERT(backend.compress_calls == 0);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_pflash_fail_closed_switch_keeps_the_error) {
    luce_test::ScopedEnvVar fail_closed{"PFLASH_FAIL_CLOSED", "1"};
    const auto run = run_pflash_fallback_case<MockPflashFailingBackend>(8192, 16);
    TEST_ASSERT_MSG(run.prepared.error == "PFlash unified view: the drafter pass gave no scores", run.prepared.error);
    TEST_ASSERT(run.prepared.error_status == 500);
    TEST_ASSERT(run.view_records.empty());
    TEST_ASSERT(run.counters.value("fail_closed", false));
    TEST_ASSERT(run.counters.value("fallback_served", 0) == 0);
    TEST_ASSERT(run.counters["refused_reasons"].value("fail_closed", 0) == 1);
}

TEST_CASE(ServerUnitFixture, test_pflash_success_path_has_no_fallback) {
    luce_test::ScopedEnvVar fail_closed{"PFLASH_FAIL_CLOSED", nullptr};
    const auto run = run_pflash_fallback_case<MockPflashBudgetBackend>(8192, 16);
    TEST_ASSERT(run.compress_calls >= 1);
    TEST_ASSERT_MSG(run.prepared.error.empty(), run.prepared.error);
    TEST_ASSERT(run.prepared.compressed);
    TEST_ASSERT(run.prepared.tokens.size() < run.ids.size());
    TEST_ASSERT(!run.prepared.pflash_stats.contains("pflash_fallback"));
    TEST_ASSERT(run.counters.value("fallback_served", 0) == 0);
    TEST_ASSERT(run.counters.value("fallback_refused", 0) == 0);
    TEST_ASSERT(run.view_records.size() == 1);
    TEST_ASSERT(run.view_records[0].value("kind", "") == "compressed");
    TEST_ASSERT(!run.view_records[0].contains("pflash_fallback"));
}

TEST_CASE(ServerUnitFixture, test_pflash_fallback_decision_and_reasons) {
    using luce::common::http_detail::pflash_fallback_decision;
    using luce::common::http_detail::pflash_failure_reason;
    // Config / request-contract errors never fall back.
    TEST_ASSERT(pflash_fallback_decision("invalid PFlash strict selection config: x",
                                         false, 100, 10, 1000).refused == "config_error");
    TEST_ASSERT(pflash_fallback_decision("PFlash pflash_required needs strict budget selection",
                                         false, 100, 10, 1000).refused == "config_error");
    TEST_ASSERT(pflash_fallback_decision("PFlash compression failed", true, 100, 10, 1000).refused
                == "fail_closed");
    TEST_ASSERT(pflash_fallback_decision("PFlash compression failed", false, 991, 10, 1000).refused
                == "raw_exceeds_max_ctx");
    TEST_ASSERT(pflash_fallback_decision("PFlash compression failed", false, 990, 10, 1000).fallback);
    TEST_ASSERT(pflash_fallback_decision(
        "PFlash strict selection final prompt exceeds target-token ceiling (5 > 4)",
        false, 100, 10, 1000).fallback);
    TEST_ASSERT(pflash_failure_reason("PFlash compression failed", "") == "compress_failed");
    TEST_ASSERT(pflash_failure_reason("PFlash compression failed",
                                      "non-finite Qwen3.5 scoring-head scores: 3/9") == "nonfinite_scores");
    TEST_ASSERT(pflash_failure_reason("remote PFlash drafter compression failed", "") == "remote_drafter");
    TEST_ASSERT(pflash_failure_reason(
        "PFlash strict selection final prompt exceeds target-token ceiling (5 > 4)", "") == "ceiling_exceeded");
    TEST_ASSERT(pflash_failure_reason("PFlash scorer query mapping failed", "") == "mapping_failed");
    TEST_ASSERT(pflash_failure_reason("PFlash strict selection: the system prompt alone does not fit", "")
                == "selection_failed");
}

TEST_CASE(ServerUnitFixture,
        test_pflash_strict_multi_turn_keeps_skeleton_and_history_queries) {
    std::string material;
    for (int i = 0; i < 80; ++i) material += "filler words here. ";
    const std::vector<ChatMessage> messages{
        {"system", "You are helpful.", ""},
        {"user", "Here is text: " + material + "What is the first answer?", ""},
        {"assistant", "Sure.", ""},
        {"user", "What is the answer?", ""},
    };
    const std::string rendered = codec_text("qwen3.5", messages, /*add_generation_prompt=*/true,
        /*enable_thinking=*/true);
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"What", " is", " the", " answer", " first", "?", "user", "assistant",
         "system", "\n", "Sure", ".", " filler", " words", " here"},
        rendered);
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend_owner = std::make_unique<MockPflashCompressBackend>();
    MockPflashCompressBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.pflash_keep_ratio = 1.0f;
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    config.pflash_threshold = 0;   // every message is a candidate
    {
        HttpServer server(engine, tokenizer, config);
        server.set_drafter_tokenizer(&tokenizer);
        ParsedRequest request;
        request.format = ApiFormat::OPENAI_CHAT;
        json wire = json::array();
        for (const auto & message : messages) {
            wire.push_back({{"role", message.role}, {"content", message.content}});
        }
        request.messages = wire;
        request.prompt_tokens = tokenizer.encode(rendered);
        const std::string error =
            HttpServerTestAccess::apply_pflash_compression(server, request);
        TEST_ASSERT_MSG(error.empty(), error);
    }
    TEST_ASSERT(backend.compress_calls == 1);
    const auto & request = backend.last_request;
    const auto & ids = request.input_ids;
    const auto text_of = [&] (const PFlashTokenSpan & span) {
        return tokenizer.decode({ids.begin() + span.begin, ids.begin() + span.end});
    };
    // The short assistant answer stays whole; the long first user turn keeps
    // only its header, its material competes for the budget.
    bool answer_kept = false;
    bool material_kept = false;
    for (const auto & span : request.required_instruction_spans) {
        const std::string text = text_of(span);
        answer_kept = answer_kept || text.find("Sure.") != std::string::npos;
        material_kept = material_kept ||
            text.find("filler words") != std::string::npos;
    }
    TEST_ASSERT(answer_kept);
    TEST_ASSERT(!material_kept);
    // The earlier question scores alongside the current one, through the
    // last token of the header of the reply that followed it.
    TEST_ASSERT(request.history_query_spans.size() == 1);
    const auto history = request.history_query_spans[0];
    TEST_ASSERT(history.end - history.begin == 1);
    // Qwen3.5 keeps the reply's (empty) thinking, which opens its content.
    TEST_ASSERT_MSG(tokenizer.decode({ids.begin() + history.end, ids.end()})
                        .rfind("<think>\n\n</think>\n\nSure.", 0) == 0,
                    text_of(history));
    // A chat whose prompt ends at the latest question's reply has nothing to
    // keep: that question's window is the query itself.
    TEST_ASSERT(request.keep_query_spans.empty());
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture,
        test_pflash_strict_multi_turn_mistral_anchors_history_query_on_inst_close) {
    // Include a leading newline in the assistant reply to verify headerless
    // Mistral replies still anchor on [/INST] rather than whitespace tokens.
    const std::vector<ChatMessage> messages{
        {"user", "q1", ""},
        {"assistant", "\na1", ""},
        {"user", "q2", ""},
    };
    const std::string rendered = codec_text("nemochonk", messages, /*add_generation_prompt=*/true,
                                            /*enable_thinking=*/true);
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"q1", "\n", "a1", "q2"},
        rendered,
        {"<s>", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
         "[INST]", "[/INST]", "</s>", "[TOOL_RESULTS]", "[/TOOL_RESULTS]"});
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend_owner = std::make_unique<MockPflashCompressBackend>();
    MockPflashCompressBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "nemochonk";
    config.card_chat_codec = "nemochonk";
    config.pflash = true;
    config.pflash_keep_ratio = 1.0f;
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    config.pflash_threshold = 0;
    {
        HttpServer server(engine, tokenizer, config);
        server.set_drafter_tokenizer(&tokenizer);
        ParsedRequest request;
        request.format = ApiFormat::OPENAI_CHAT;
        json wire = json::array();
        for (const auto & message : messages) {
            wire.push_back({{"role", message.role}, {"content", message.content}});
        }
        request.messages = wire;
        request.prompt_tokens = tokenizer.encode(rendered);
        const std::string error =
            HttpServerTestAccess::apply_pflash_compression(server, request);
        TEST_ASSERT_MSG(error.empty(), error);
    }
    TEST_ASSERT(backend.compress_calls == 1);
    const auto & request = backend.last_request;
    const auto & ids = request.input_ids;
    const auto text_of = [&] (const PFlashTokenSpan & span) {
        return tokenizer.decode({ids.begin() + span.begin, ids.begin() + span.end});
    };
    TEST_ASSERT(request.history_query_spans.size() == 1);
    const auto history = request.history_query_spans[0];
    TEST_ASSERT(history.end - history.begin == 1);
    TEST_ASSERT_MSG(text_of(history) == "[/INST]", text_of(history));
    TEST_ASSERT_MSG(tokenizer.decode({ids.begin() + history.end, ids.end()})
                        .rfind("\na1", 0) == 0,
                    tokenizer.decode({ids.begin() + history.end, ids.end()}));
    TEST_ASSERT(request.keep_query_spans.empty());
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture,
        test_pflash_strict_selection_owns_chat_continuations) {
    const std::string rendered = codec_text("qwen3.5",
        {{"user", "first", ""},
         {"assistant", "Sure.", ""},
         {"user", "second question", ""}},
        /*add_generation_prompt=*/true,
        /*enable_thinking=*/false);
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"first", "second", " question", "user", "assistant", "\n", "Sure",
         "."},
        rendered);
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend_owner = std::make_unique<MockPflashCompressBackend>();
    MockPflashCompressBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.pflash = true;
    config.pflash_threshold = 0;   // every prompt
    config.pflash_keep_ratio = 1.0f;
    config.max_ctx = 8192;
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    {
        HttpServer server(engine, tokenizer, config);
        server.set_drafter_tokenizer(&tokenizer);

        ParsedRequest request;
        request.format = ApiFormat::OPENAI_CHAT;
        request.messages = json::array({
            {{"role", "user"}, {"content", "first"}},
            {{"role", "assistant"}, {"content", "Sure."}},
            {{"role", "user"}, {"content", "second question"}},
        });
        request.prompt_tokens = tokenizer.encode(rendered);
        request.thinking_enabled = false;

        const auto prepared =
            HttpServerTestAccess::prepare_prompt(server, request);
        TEST_ASSERT_MSG(prepared.error.empty(), prepared.error);
    }

    // PFlash's view ran on the multi-turn prompt and scored
    // against the prompt's last token.
    TEST_ASSERT(backend.compress_calls == 1);
    const auto & ids = backend.last_request.input_ids;
    TEST_ASSERT(backend.last_request.score_query_end == (int) ids.size());
    TEST_ASSERT(backend.last_request.score_query_tokens == 1);
    unlink(path.c_str());
}

// The shared PFlash window (pflash_window.h): what every backend's
// compress_batch runs, checked through its hooks without a GPU or a drafter.
namespace {
struct PFlashWindowProbe {
    int drains = 0, parks = 0, unparks = 0, releases = 0;
    bool park_ok = true;
    PFlashWindow window() {
        PFlashWindow w;
        w.tag = "test-pflash";
        w.drain = [this] { ++drains; };
        w.park = [this] { ++parks; return park_ok; };
        w.unpark = [this] { ++unparks; return true; };
        w.release = [this] { ++releases; };
        return w;
    }
};
}  // namespace

namespace {
static ModelBackend::CompressRequest pflash_window_request(const char * drafter) {
    ModelBackend::CompressRequest request;
    request.input_ids = {1, 2, 3};
    request.keep_ratio = 0.5f;
    request.drafter_path = drafter;
    return request;
}
}  // namespace

TEST_CASE(ServerUnitFixture, test_pflash_window_skips_unscorable_requests) {
    PFlashWindowProbe probe;
    DrafterContext drafter;
    bool loaded = false;
    ModelBackend::CompressRequest empty;
    auto bad_ratio = pflash_window_request("/nonexistent/drafter.gguf");
    bad_ratio.keep_ratio = std::numeric_limits<float>::quiet_NaN();
    const auto results = pflash_compress_batch(drafter, loaded, {empty, bad_ratio}, probe.window());
    TEST_ASSERT(results.size() == 2 && !results[0].ok && !results[1].ok);
    TEST_ASSERT(probe.drains == 0 && probe.parks == 0 && probe.unparks == 0);
}

TEST_CASE(ServerUnitFixture, test_pflash_window_failed_park_scores_nothing) {
    PFlashWindowProbe probe;
    probe.park_ok = false;
    DrafterContext drafter;
    bool loaded = false;
    const auto results = pflash_compress_batch(
        drafter, loaded, {pflash_window_request("/nonexistent/drafter.gguf")}, probe.window());
    TEST_ASSERT(results.size() == 1 && !results[0].ok);
    TEST_ASSERT(probe.drains == 1 && probe.parks == 1 && probe.unparks == 0);
    TEST_ASSERT(!loaded && drafter.backend == nullptr);
}

TEST_CASE(ServerUnitFixture, test_pflash_window_failed_load_frees_backend_and_unparks) {
    PFlashWindowProbe probe;
    DrafterContext drafter;
    // A supplied CPU backend runs the real load failure without a GPU.
    drafter.backend = ggml_backend_cpu_init();
    drafter.gpu = 0;
    TEST_ASSERT(drafter.backend != nullptr);
    bool loaded = false;
    const auto results = pflash_compress_batch(
        drafter, loaded, {pflash_window_request("/nonexistent/drafter.gguf")}, probe.window());
    TEST_ASSERT(results.size() == 1 && !results[0].ok);
    TEST_ASSERT(probe.parks == 1 && probe.unparks == 1);
    TEST_ASSERT(!loaded && drafter.backend == nullptr && drafter.gpu == -1);
    free_drafter(drafter);
}

TEST_CASE(ServerUnitFixture, test_pflash_window_reloads_another_drafter) {
    PFlashWindowProbe probe;
    DrafterContext drafter;
    // A drafter "loaded" from another file is released before this load.
    drafter.path = "/other/drafter.gguf";
    drafter.gpu = 0;
    bool loaded = true;
    auto window = probe.window();
    window.release = [&] { ++probe.releases; free_drafter(drafter); loaded = false; };
    auto request = pflash_window_request("/nonexistent/drafter.gguf");
    request.skip_park = true;
    const auto results = pflash_compress_batch(drafter, loaded, {request}, window);
    TEST_ASSERT(results.size() == 1 && !results[0].ok);
    TEST_ASSERT(probe.releases == 1);
    TEST_ASSERT(probe.parks == 0 && probe.unparks == 0);
    TEST_ASSERT(!loaded);
    free_drafter(drafter);
}

TEST_CASE(ServerUnitFixture, test_pflash_window_splits_mixed_batches) {
    PFlashWindowProbe probe;
    DrafterContext drafter;
    bool loaded = false;
    auto parked = pflash_window_request("/nonexistent/a.gguf");
    auto beside = pflash_window_request("/nonexistent/a.gguf");
    beside.skip_park = true;
    const auto results = pflash_compress_batch(drafter, loaded, {parked, beside}, probe.window());
    TEST_ASSERT(results.size() == 2 && !results[0].ok && !results[1].ok);
    // One window each; only the first parks.
    TEST_ASSERT(probe.drains == 2 && probe.parks == 1 && probe.unparks == 1);
    free_drafter(drafter);
}

TEST_CASE(ServerUnitFixture, test_pflash_parse_compress_line) {
    const std::string ids_path = test_tmp_path("luce_test_pflash_parse_ids.bin").string();
    remove_test_path(ids_path);
    TEST_ASSERT(write_int32_file(ids_path, {7, 8, 9}));
    ModelBackend::CompressRequest request;
    TEST_ASSERT(pflash_parse_compress_line("compress " + ids_path + " 250 /a drafter.gguf nopark", request));
    TEST_ASSERT(request.input_ids == std::vector<int32_t>({7, 8, 9}));
    TEST_ASSERT(std::abs(request.keep_ratio - 0.25f) < 1e-6f);
    TEST_ASSERT(request.drafter_path == "/a drafter.gguf" && request.skip_park);
    TEST_ASSERT(request.drafter_gpu == 0 &&
                request.residency_action == DraftResidencyAction::KeepLoaded);
    TEST_ASSERT(pflash_parse_compress_line("compress " + ids_path + " 250 nopark", request));
    TEST_ASSERT(request.drafter_path.empty() && request.skip_park);
    TEST_ASSERT(pflash_parse_compress_line("compress " + ids_path + " 250", request));
    TEST_ASSERT(request.drafter_path.empty() && !request.skip_park);
    TEST_ASSERT(!pflash_parse_compress_line("compress " + ids_path, request));
    // A keep outside 0..1000 or an ids file that is missing or empty is a bad line.
    TEST_ASSERT(!pflash_parse_compress_line("compress " + ids_path + " 1001", request));
    TEST_ASSERT(!pflash_parse_compress_line("compress " + ids_path + " -1", request));
    TEST_ASSERT(pflash_parse_compress_line("compress " + ids_path + " 1000", request));
    remove_test_path(ids_path);
    TEST_ASSERT(!pflash_parse_compress_line("compress " + ids_path + " 250", request));
}

namespace {
struct MockMemoryOnlySnapshotBackend : MockBackend {
    bool snapshot_used(int slot) const override { return slot == 0; }
};
}  // namespace

TEST_CASE(ServerUnitFixture, test_disk_cache_policy_parse) {
    DiskPrefixCachePolicy policy;
    TEST_ASSERT(parse_disk_prefix_cache_policy("off", policy));
    TEST_ASSERT(policy.mode == DiskPrefixCacheMode::Off);
    TEST_ASSERT(parse_disk_prefix_cache_policy("full", policy));
    TEST_ASSERT(policy.mode == DiskPrefixCacheMode::Full);
    // The retired `auto` scope is still accepted, as `full`.
    TEST_ASSERT(parse_disk_prefix_cache_policy("off", policy));
    TEST_ASSERT(parse_disk_prefix_cache_policy("auto", policy));
    TEST_ASSERT(policy.mode == DiskPrefixCacheMode::Full);
    TEST_ASSERT(parse_disk_prefix_cache_policy("off", policy));
    TEST_ASSERT(parse_disk_prefix_cache_policy("auto:30", policy));
    TEST_ASSERT(policy.mode == DiskPrefixCacheMode::Full);
    TEST_ASSERT(parse_disk_prefix_cache_policy("1000", policy));
    TEST_ASSERT(policy.mode == DiskPrefixCacheMode::Fixed);
    TEST_ASSERT(policy.fixed_tokens == 1000);
    TEST_ASSERT(!parse_disk_prefix_cache_policy("core", policy));
    TEST_ASSERT(!parse_disk_prefix_cache_policy("task", policy));
    TEST_ASSERT(!parse_disk_prefix_cache_policy("auto:0", policy));

    // A request-level scope replaces the server policy; an invalid one leaves it unchanged.
    DiskPrefixCachePolicy server;
    server.mode = DiskPrefixCacheMode::Off;
    TEST_ASSERT(apply_request_scope_override(server, "1000"));
    TEST_ASSERT(server.mode == DiskPrefixCacheMode::Fixed && server.fixed_tokens == 1000);
    TEST_ASSERT(!apply_request_scope_override(server, "core"));
    TEST_ASSERT(server.mode == DiskPrefixCacheMode::Fixed && server.fixed_tokens == 1000);
}

TEST_CASE(ServerUnitFixture, test_disk_cache_fixed_boundary) {
    DiskPrefixCachePolicy policy;
    TEST_ASSERT(parse_disk_prefix_cache_policy("1000", policy));
    TEST_ASSERT(disk_prefix_cache_fixed_boundary(policy, 2000) == 1000);
    TEST_ASSERT(disk_prefix_cache_fixed_boundary(policy, 500) == 0);
    TEST_ASSERT(disk_prefix_cache_fixed_boundary(policy, 2000, 1001) == 0);
    TEST_ASSERT(disk_prefix_cache_fixed_boundary(policy, 2000, 1000) == 1000);
}

TEST_CASE(ServerUnitFixture, test_disk_cache_disabled_when_no_dir) {
    MockBackend backend;
    DiskCacheConfig cfg;
    cfg.cache_dir = "";
    DiskPrefixCache cache(cfg, backend);
    TEST_ASSERT(cache.disabled());
    // Operations should be no-ops.
    std::vector<int32_t> ids = {1, 2, 3, 4, 5};
    TEST_ASSERT(!cache.lookup(ids, Checkpoint::of_cache_slot(0)));
    TEST_ASSERT(!cache.save(Checkpoint::of_cache_slot(0), ids));
}

TEST_CASE(ServerUnitFixture, test_disk_cache_disables_memory_only_backend) {
    MockMemoryOnlySnapshotBackend backend;
    DiskCacheConfig cfg;
    cfg.cache_dir = "/tmp/luce_test_disk_cache_memory_only";
    DiskPrefixCache cache(cfg, backend);
    TEST_ASSERT(!cache.disabled());

    // A live in-memory snapshot with no SnapshotRef means this backend cannot
    // serialize or adopt disk entries. Detect it once and skip later disk work.
    cache.learn_layout(Checkpoint::of_cache_slot(0));
    TEST_ASSERT(cache.disabled());
}

TEST_CASE(ServerUnitFixture, test_disk_cache_learn_layout_skips_pooled_snapshot) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    TEST_ASSERT(cpu != nullptr);
    if (!cpu) return;

    ggml_init_params ip{ggml_tensor_overhead() * 4 + 1024, nullptr, true};
    ggml_context * sctx = ggml_init(ip);
    ggml_tensor * tk = ggml_new_tensor_2d(sctx, GGML_TYPE_F16, 4, 8);
    ggml_set_name(tk, "k_0");
    ggml_backend_buffer_t sbuf = ggml_backend_alloc_ctx_tensors(sctx, cpu);
    TEST_ASSERT(sbuf != nullptr);

    class PooledGateBackend final : public ModelBackend {
    public:
        ggml_context * sctx = nullptr;
        ggml_backend_buffer_t sbuf = nullptr;
        bool pooled = true;
        void print_ready_banner() const override {}
        bool park(ParkTarget) override { return false; }
        bool unpark(ParkTarget) override { return false; }
        bool is_target_parked() const override { return false; }
        GenerateResult generate_impl(const GenerateRequest &, const DaemonIO & io) override {
            io.emit(-1); GenerateResult r; r.succeed(); return r;
        }
        bool snapshot_save(int) override { return false; }
        void snapshot_free(int) override {}
        bool snapshot_used(int slot) const override { return slot == 0; }
        int snapshot_cur_pos(int slot) const override { return slot == 0 ? 8 : 0; }
        SnapshotRef snapshot_ref(int slot) const override {
            SnapshotRef r;
            if (slot == 0) {
                r.ctx = sctx;
                r.buf = sbuf;
                r.cur_pos = 8;
                r.pooled = pooled;
            }
            return r;
        }
        GenerateResult restore_and_generate_impl(int, const GenerateRequest &, const DaemonIO & io) override {
            io.emit(-1); GenerateResult r; r.succeed(); return r;
        }
        bool handle_compress(const std::string &, const DaemonIO & io) override { io.emit(-1); return false; }
        void free_drafter() override {}
        void shutdown() override {}
    };

    const std::string ldir = test_tmp_path("luce_disk_cache_pooled_layout_gate").string();
    rm_rf(ldir);
    {
        PooledGateBackend pbe;
        pbe.sctx = sctx;
        pbe.sbuf = sbuf;
        DiskCacheConfig dcfg;
        dcfg.cache_dir = ldir;
        dcfg.min_tokens = 1;
        DiskPrefixCache disk(dcfg, pbe);
        TEST_ASSERT(disk.init());
        pbe.pooled = true;
        disk.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(disk.layout_name().empty());
        TEST_ASSERT(!disk.disabled());
        pbe.pooled = false;
        disk.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(!disk.layout_name().empty());
        TEST_ASSERT(!disk.disabled());
    }
    rm_rf(ldir);
    ggml_backend_buffer_free(sbuf);
    ggml_free(sctx);
    ggml_backend_free(cpu);
}

TEST_CASE(ServerUnitFixture, test_disk_cache_full_lookup_lengths) {
    // Whole prompt first, then every boundary deepest first, skipping cuts
    // below the persistence minimum and the prompt end itself.
    TEST_ASSERT(disk_prefix_cache_full_lookup_lengths(
                    6000, {300, 2000, 4000, 6000}, 512) ==
                std::vector<int>({6000, 4000, 2000}));
    TEST_ASSERT(disk_prefix_cache_full_lookup_lengths(6000, {}, 512) ==
                std::vector<int>({6000}));
    TEST_ASSERT(disk_prefix_cache_full_lookup_lengths(0, {100}, 512).empty());
    // Below the persistence minimum nothing was ever written: no probes.
    TEST_ASSERT(disk_prefix_cache_full_lookup_lengths(300, {100}, 512).empty());
}

// A key shorter than min_tokens is not persisted; one at the minimum is.
TEST_CASE(ServerUnitFixture, test_disk_cache_save_below_min_tokens) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_save_below").string();
    std::vector<int32_t> key;
    for (int i = 0; i < MockBackendWithLayout::kMaxPos; ++i) key.push_back(i + 1);  // covers the snapshot
    for (const int min_tokens : {MockBackendWithLayout::kMaxPos + 1, MockBackendWithLayout::kMaxPos}) {
        rm_rf(dir);
        DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = min_tokens;
        DiskPrefixCache cache(cfg, backend);
        TEST_ASSERT(cache.init());
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        const bool saved = cache.save(Checkpoint::of_cache_slot(0), key);
        TEST_ASSERT(saved == (min_tokens <= (int) key.size()));
        TEST_ASSERT((cache.total_bytes() > 0) == saved);
    }
    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_disk_cache_failed_init_disables_pending_writes) {
    MockBackendWithAdopt backend;
    const std::string file = test_tmp_path("luce_test_disk_init_blocker").string();
    rm_rf(file);
    FILE * blocker = std::fopen(file.c_str(), "wb");
    TEST_ASSERT(blocker != nullptr);
    std::fclose(blocker);
    for (const std::string & dir : {file, file + "/cache"}) {
        DiskCacheConfig cfg;
        cfg.cache_dir = dir;
        cfg.min_tokens = 1;
        cfg.max_pending_bytes = 1;  // a second queued write would block without a writer
        DiskPrefixCache cache(cfg, backend);
        TEST_ASSERT(!cache.init());
        TEST_ASSERT(cache.disabled());
        const auto ref = backend.snapshot_ref(0);
        std::vector<int32_t> key(40, 1);
        for (int turn = 0; turn < 2; ++turn) {
            ++key.back();
            TEST_ASSERT(!cache.save(Checkpoint::of_cache_slot(0), key));
            TEST_ASSERT(!cache.save_async(OwnedSnapshot::clone_to_host(
                ref.ctx, ref.cur_pos, ref.last_tok), key));
        }
        TEST_ASSERT(cache.entry_count() == 0);
        TEST_ASSERT(cache.stats().pending_bytes == 0);
        TEST_ASSERT(cache.stats().backpressure_waits == 0);
    }
    rm_rf(file);
}

TEST_CASE(ServerUnitFixture, test_disk_cache_rejects_snapshot_past_key) {
    // A snapshot of kMaxPos positions may only be filed under a key that
    // covers at least kMaxPos tokens; shorter keys are refused on save and,
    // for files that already exist, on read.
    MockBackendWithAdopt backend;
    std::string dir = test_tmp_path("luce_test_past_key").string();
    rm_rf(dir);
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
    std::vector<int32_t> short_key;
    for (int i = 0; i < MockBackendWithLayout::kMaxPos - 4; ++i) short_key.push_back(i + 1);
    std::vector<int32_t> full_key;
    for (int i = 0; i < MockBackendWithLayout::kMaxPos; ++i) full_key.push_back(i + 1);
    {
        DiskPrefixCache cache(cfg, backend);
        TEST_ASSERT(cache.init());
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(!cache.save(Checkpoint::of_cache_slot(0), short_key));
        TEST_ASSERT(cache.total_bytes() == 0);
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), full_key));
        TEST_ASSERT(cache.total_bytes() > 0);
        TEST_ASSERT(!cache.lookup(short_key, Checkpoint::of_cache_slot(1)));
        TEST_ASSERT(cache.lookup(full_key, Checkpoint::of_cache_slot(1)));
        TEST_ASSERT(backend.adopted_cur_pos_ == MockBackendWithLayout::kMaxPos);
    }  // the writer finishes and the directory lock is released

    // Forge the pre-fix shape on disk: key shorter than the snapshot. The
    // scan keys entries by the header's token hash, so only the header
    // fields need rewriting (token_count at byte 32, token_hash at byte 36
    // of the 80-byte field-by-field header).
    {
        std::string forged;
        for (auto & entry : fs::recursive_directory_iterator(dir)) {
            if (entry.path().extension() == ".dkv") {
                forged = (entry.path().parent_path() /
                          (std::string(32, 'f') + ".dkv")).string();
                fs::copy_file(entry.path(), forged, fs::copy_options::overwrite_existing);
                break;
            }
        }
        TEST_ASSERT(!forged.empty());
        FILE * f = std::fopen(forged.c_str(), "r+b");
        TEST_ASSERT(f != nullptr);
        if (f) {
            const uint32_t short_count = (uint32_t)short_key.size();
            PrefixHash ph = hash_prefix(short_key.data(), (int)short_key.size());
            std::fseek(f, 32, SEEK_SET);
            TEST_ASSERT(std::fwrite(&short_count, 4, 1, f) == 1);
            TEST_ASSERT(std::fwrite(ph.data(), 16, 1, f) == 1);
            std::fclose(f);
        }
        DiskPrefixCache reopened(cfg, backend);
        TEST_ASSERT(reopened.init());
        reopened.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(!reopened.lookup(short_key, Checkpoint::of_cache_slot(2)));   // rejected + removed
        TEST_ASSERT(!fs::exists(forged));
        TEST_ASSERT(reopened.lookup(full_key, Checkpoint::of_cache_slot(2)));     // consistent file survives
    }
    rm_rf(dir);
}

// Two models of one process on one directory share its store (one lock,
// one index, one writer, one budget); each restores only what it wrote. A
// directory another process holds turns the cache off.
TEST_CASE(ServerUnitFixture, test_disk_store_shared_by_models_of_one_process) {
    MockBackendWithAdopt backend_a, backend_b;
    std::vector<int32_t> prompt;
    for (int i = 0; i < MockBackendWithLayout::kMaxPos; ++i) prompt.push_back(i + 1);
    std::array<uint8_t, 16> salt_a{}, salt_b{};
    salt_a[0] = 0x0A;
    salt_b[0] = 0x0B;
    const std::string dir = test_tmp_path("luce_test_disk_store_shared").string();
    rm_rf(dir);
    {
        DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
        auto a = std::make_unique<DiskPrefixCache>(cfg, backend_a);
        DiskPrefixCache b(cfg, backend_b);
        a->set_identity_salt(salt_a);
        b.set_identity_salt(salt_b);
        TEST_ASSERT(a->init());
        TEST_ASSERT(b.init());
        TEST_ASSERT(!a->disabled() && !b.disabled());  // no lock conflict

        a->learn_layout(Checkpoint::of_cache_slot(0));
        b.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(a->save(Checkpoint::of_cache_slot(0), prompt));
        TEST_ASSERT(b.save(Checkpoint::of_cache_slot(0), prompt));
        // Each drain waits for its own model's writes only.
        a->drain();
        b.drain();
        // One index and one budget: both see both files.
        TEST_ASSERT(a->entry_count() == 2 && b.entry_count() == 2);
        TEST_ASSERT(a->total_bytes() == b.total_bytes());
        TEST_ASSERT(a->stats().writes == 2);
        // Each model restores its own state only (same tokens, other salt).
        TEST_ASSERT(a->lookup(prompt, Checkpoint::of_cache_slot(1)));
        TEST_ASSERT(b.lookup(prompt, Checkpoint::of_cache_slot(1)));
        TEST_ASSERT(a->longest_prefix(prompt).len == (int)prompt.size());

        // The first model leaves; the store stays open for the second.
        a.reset();
        TEST_ASSERT(b.lookup(prompt, Checkpoint::of_cache_slot(2)));
        std::vector<int32_t> other(prompt);
        other.back() = 999;
        backend_b.cur_pos_ = (int)other.size();
        TEST_ASSERT(b.save(Checkpoint::of_cache_slot(0), other));
        b.drain();
        TEST_ASSERT(b.stats().writes == 3);
    }
#if !defined(_WIN32)
    {
        // Another process holds the directory: its lock is not this
        // process's store, so the cache turns itself off.
        const std::string lock_path = dir + "/.lock";
        const int fd = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        TEST_ASSERT(fd >= 0 && ::flock(fd, LOCK_EX | LOCK_NB) == 0);
        DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
        DiskPrefixCache c(cfg, backend_a);
        TEST_ASSERT(c.init());
        TEST_ASSERT(c.disabled());
        ::close(fd);
    }
    {
        // Released: a new store opens and finds the three files.
        DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
        DiskPrefixCache d(cfg, backend_a);
        d.set_identity_salt(salt_a);
        TEST_ASSERT(d.init() && !d.disabled());
        TEST_ASSERT(d.entry_count() == 3);
        TEST_ASSERT(d.lookup(prompt, Checkpoint::of_cache_slot(1)));
    }
#endif
    rm_rf(dir);
}

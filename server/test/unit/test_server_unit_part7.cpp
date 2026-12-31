// Unit tests for server components (shard 7/8) — no GPU, no model files required.
#include "test_server_unit_common.hpp"

TEST_CASE(ServerUnitFixture, test_pflash_on_refuses_ipc_drafter_and_unscored_backend) {
    // PFlash pages with the trained head's per-candidate scores from a drafter in this process. With an IPC
    // drafter or with a target whose drafter pass gives no candidate scores, startup fails.
    const std::string error = pflash_startup_error(true);
    TEST_ASSERT_MSG(error.find("drafter in this process") != std::string::npos, error);
    TEST_ASSERT_MSG(pflash_startup_error(false).empty(), pflash_startup_error(false));
    const std::string unscored = pflash_startup_error(false, /*candidate_scores=*/false);
    TEST_ASSERT_MSG(unscored.find("per-candidate scores") != std::string::npos, unscored);
}

TEST_CASE(ServerUnitFixture, test_unified_reread_holds_unit_ending_in_blank_line) {
    // Units are paragraphs ending in a blank line. A short user message that pastes paragraph 10 again covers its
    // four lines; the blank line after it, next to an uncovered line, does not keep the unit from being held, so
    // the question recalls other paragraphs, not that one again.
    const std::map<int, std::string> marks{{3, "kiwi"}, {10, "mango"}};
    const std::string doc = unified_paragraph_doc(16, marks);
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which line mentions KIWI?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "P3 line 3."}});
    turn2.push_back({{"role", "user"}, {"content", "Here it is again:\n" + unified_paragraph_lines(10, marks) +
                                                   "\nWhich line mentions MANGO?"}});
    UnifiedOptions options;
    options.paragraphs = true;
    const auto run = run_unified_session({turn1, turn2}, nullptr, nullptr, 400, unified_fruit_score, 0, 0.3f,
                                         nullptr, 65536, options);
    TEST_ASSERT_MSG(run.prepared[0].pflash_stats["unified"].value("decision", "") == "region",
                    run.prepared[0].pflash_stats.dump());
    TEST_ASSERT(run.served_text[0].find("mango") == std::string::npos);
    const json & u2 = run.prepared[1].pflash_stats["unified"];
    TEST_ASSERT_MSG(u2["admission"][0].value("decision", "") == "small", u2.dump());
    TEST_ASSERT_MSG(u2.value("reread_held_units", 0) == 1, u2.dump());
    TEST_ASSERT_MSG(u2.value("decision", "") == "recall", u2.dump());
    TEST_ASSERT_MSG(unified_occurrences(run.served_text[1], "mango") == 1, run.served_text[1]);
}

TEST_CASE(ServerUnitFixture, test_unified_reread_coverage_counts_fallen_back_messages) {
    // A big user message is a region candidate, but its cap does not cover the preamble and marker, so it falls
    // back to verbatim while paging. It still repeats paragraph 10: that unit is held, never recalled again.
    const std::map<int, std::string> marks{{10, "mango"}};
    const std::string doc = unified_paragraph_doc(16, marks);
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Summarise this."}},
    });
    std::string message = "Here it is again:\n" + unified_paragraph_lines(10, marks);
    for (int i = 1; i <= 20; ++i) message += "Extra note " + std::to_string(i) + " about the plan\n";
    message += "Which line mentions MANGO?";
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "A list of paragraphs."}});
    turn2.push_back({{"role", "user"}, {"content", message}});
    UnifiedOptions options;
    options.paragraphs = true;
    const auto run = run_unified_session({turn1, turn2}, nullptr, nullptr, 400, unified_fruit_score, 0, 0.15f,
                                         nullptr, 65536, options);
    TEST_ASSERT_MSG(run.prepared[0].pflash_stats["unified"].value("decision", "") == "region",
                    run.prepared[0].pflash_stats.dump());
    TEST_ASSERT(run.served_text[0].find("mango") == std::string::npos);
    const json & u2 = run.prepared[1].pflash_stats["unified"];
    TEST_ASSERT_MSG(u2["admission"][0].value("decision", "") == "cap_below_overhead", u2.dump());
    TEST_ASSERT_MSG(u2.value("decision", "") == "recall", u2.dump());
    TEST_ASSERT_MSG(u2.value("reread_held_units", 0) == 1, u2.dump());
    TEST_ASSERT_MSG(unified_occurrences(run.served_text[1], "mango") == 1, run.served_text[1]);
}

TEST_CASE(ServerUnitFixture, test_unified_reset_pages_the_history_again) {
    // Recall overheads can grow a view past the raw prompt. A turn whose view no longer fits goes back to admission
    // on the raw prompt; that history is uncached, so a new view pages it instead of a raw prefill.
    const std::string doc = unified_doc(80, {});
    json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Question 0?"}},
    });
    std::vector<json> turns{turn};
    for (int q = 1; q <= 8; ++q) {
        turn.push_back({{"role", "assistant"}, {"content", "Ok."}});
        turn.push_back({{"role", "user"}, {"content", "Question " + std::to_string(q) + "?"}});
        turns.push_back(turn);
    }
    const auto probe = run_unified_session(turns, nullptr, nullptr, 64, nullptr);
    size_t over = 0;
    for (size_t t = 1; t < probe.prepared.size() && over == 0; ++t) {
        if (probe.prepared[t].tokens.size() > probe.ids[t].size()) over = t;
    }
    TEST_ASSERT_MSG(over > 0 && over + 1 < turns.size(), "no turn whose view is larger than its raw prompt");
    const std::vector<json> session(turns.begin(), turns.begin() + (long) over + 2);

    // The view of turn ``over`` does not fit with a long output allowance; its raw prompt does. The next turn, with a
    // short allowance again, continues the new view, not the one it replaced (nor an ancestor of it).
    UnifiedOptions options;
    options.max_outputs.assign(session.size(), 16);
    options.max_outputs[over] = 4096;
    const int fits_raw = (int) probe.ids[over].size() + 4096;
    const auto run = run_unified_session(session, nullptr, nullptr, 64, nullptr, 0, 0.3f, nullptr, fits_raw, options);
    const json & reset = run.prepared[over].pflash_stats["unified"];
    TEST_ASSERT_MSG(run.prepared[over].compressed &&
                    reset.value("reset", "") == "context" && reset.value("decision", "") == "region" &&
                    !reset.value("continued", true), reset.dump());
    TEST_ASSERT(run.prepared[over].error.empty());
    TEST_ASSERT(run.unified["counts"].value("reset.context", 0) == 1);
    TEST_ASSERT(run.unified["counts"].value("raw.reset", 0) == 0);
    const json & next = run.prepared[over + 1].pflash_stats["unified"];
    TEST_ASSERT_MSG(next.value("continued", false) && next.value("lineage", 0) == reset.value("lineage", -1) &&
                    reset.value("lineage", 0) != run.prepared[over - 1].pflash_stats["unified"].value("lineage", 0),
                    next.dump());

    // Nothing fits (the output allowance alone is the context): the paged prompt is refused for its length.
    const int fits_view = (int) probe.prepared[over].tokens.size() + 16;
    UnifiedOptions tight;
    tight.max_outputs.assign(session.size(), 16);
    tight.max_outputs[over] = fits_view;
    tight.allow_errors = true;
    const auto again = run_unified_session(session, nullptr, nullptr, 64, nullptr, 0, 0.3f, nullptr, fits_view, tight);
    TEST_ASSERT_MSG(again.prepared[over].error.find("maximum context length") != std::string::npos,
                    again.prepared[over].error);

    // The refused turn keeps the conversation's views: a retry with a short allowance continues the view.
    std::vector<json> retry(session.begin(), session.begin() + (long) over + 1);
    retry.push_back(session[over]);
    const auto retried = run_unified_session(retry, nullptr, nullptr, 64, nullptr, 0, 0.3f, nullptr, fits_view, tight);
    TEST_ASSERT(!retried.prepared[over].error.empty());
    TEST_ASSERT_MSG(retried.prepared[over + 1].unified_view,
                    retried.prepared[over + 1].pflash_stats.dump());
}

TEST_CASE(ServerUnitFixture, test_pflash_prepare_prompt_trims_max_output_after_pflash) {
    // Post-PFlash prompt preparation trims max_output against the compressed prompt
    // length, reserves hard_limit_reply_budget (not default_max_tokens) when continuing
    // unified views, propagates the trimmed cap to GenerationInputs, refuses explicit
    // >= max_ctx and routed client-sized overflows, and trims on fail-open raw fallback.
    luce_test::ScopedEnvVar region{"PFLASH_REGION_TOOLS", ""};
    luce_test::ScopedEnvVar recall_gate{"PFLASH_RECALL_GATE", "off"};
    const std::string doc = unified_doc(40, {});
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Question 0?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "Ok."}});
    turn2.push_back({{"role", "user"}, {"content", "Question 1?"}});

    auto render = [](const json & messages) {
        ToolMemory tool_memory;
        const auto chat = normalize_chat_messages(messages, ApiFormat::OPENAI_CHAT, tool_memory);
        return codec_text("qwen3.5", chat, /*add_generation_prompt=*/true, /*enable_thinking=*/true);
    };
    const std::string raw1 = render(turn1);
    const std::string raw2 = render(turn2);
    const std::string path = write_pflash_bpe_tokenizer_fixture({}, raw1 + raw2);
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    const std::vector<int32_t> ids1 = tokenizer.encode(raw1);
    const std::vector<int32_t> ids2 = tokenizer.encode(raw2);
    const int raw1_len = (int) ids1.size();
    const int max_ctx = raw1_len + 16;

    auto backend_owner = std::make_unique<MockUnifiedBackend>();
    MockUnifiedBackend & backend = *backend_owner;
    backend.tokenizer = &tokenizer;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.pflash = true;
    config.pflash_threshold = 64;
    config.pflash_keep_ratio = 0.3f;
    config.max_ctx = max_ctx;
    config.hard_limit_reply_budget = 8;
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    {
        HttpServer server(engine, tokenizer, config);
        server.set_drafter_tokenizer(&tokenizer);

        ParsedRequest req1;
        req1.format = ApiFormat::OPENAI_CHAT;
        req1.messages = turn1;
        req1.prompt_tokens = ids1;
        req1.max_output = max_ctx;
        req1.max_output_from_client = false;

        // Case 1: omitted max_tokens (default == max_ctx) compresses, trims to compressed fit,
        // and propagates into prepare_generation_inputs.
        const auto prep1 = HttpServerTestAccess::prepare_prompt(server, req1);
        TEST_ASSERT_MSG(prep1.error.empty(), prep1.error);
        TEST_ASSERT(prep1.error_status == 0);
        TEST_ASSERT(backend.compress_calls == 1);
        TEST_ASSERT(prep1.compressed);
        TEST_ASSERT(!prep1.pflash_stats.contains("pflash_fallback"));
        const int comp1_len = (int) prep1.tokens.size();
        TEST_ASSERT(comp1_len < raw1_len);
        TEST_ASSERT(prep1.max_output == max_ctx - comp1_len);
        TEST_ASSERT(prep1.max_output > max_ctx - raw1_len);

        const auto gen_inputs = HttpServerTestAccess::prepare_generation_inputs(server, req1, prep1);
        TEST_ASSERT(gen_inputs.generation_cap == prep1.max_output);
        TEST_ASSERT(gen_inputs.request.n_gen == prep1.max_output);

        // Case 2: continuing turn with omitted default (== max_ctx) keeps the view instead of
        // triggering reset.context, and trims to remaining context.
        ParsedRequest req2 = req1;
        req2.messages = turn2;
        req2.prompt_tokens = ids2;
        const auto prep2 = HttpServerTestAccess::prepare_prompt(server, req2);
        TEST_ASSERT_MSG(prep2.error.empty(), prep2.error);
        TEST_ASSERT(prep2.compressed);
        TEST_ASSERT_MSG(prep2.pflash_stats["unified"].value("continued", false),
                        prep2.pflash_stats.dump());
        TEST_ASSERT(HttpServerTestAccess::pflash_unified(server)["counts"].value("reset.context", 0) == 0);
        TEST_ASSERT(prep2.max_output == max_ctx - (int) prep2.tokens.size());

        // Case 3: direct client cap < max_ctx that overflows remaining room -> trimmed to compressed fit.
        ParsedRequest req_client = req1;
        req_client.max_output = max_ctx - 1;
        req_client.max_output_from_client = true;
        const auto prep_client = HttpServerTestAccess::prepare_prompt(server, req_client);
        TEST_ASSERT_MSG(prep_client.error.empty(), prep_client.error);
        TEST_ASSERT(prep_client.compressed);
        TEST_ASSERT(prep_client.max_output == max_ctx - (int) prep_client.tokens.size());

        // Case 4: explicit client cap >= max_ctx -> refused with 400.
        ParsedRequest req_too_big = req1;
        req_too_big.max_output = max_ctx;
        req_too_big.max_output_from_client = true;
        const auto prep_too_big = HttpServerTestAccess::prepare_prompt(server, req_too_big);
        TEST_ASSERT(prep_too_big.error_status == 400);
        TEST_ASSERT(!prep_too_big.error.empty());

        // Case 5: routed client-sized request that overflows after compression -> refused with 400.
        ParsedRequest req_routed = req1;
        req_routed.routed = true;
        req_routed.max_output = max_ctx - 1;
        req_routed.max_output_from_client = true;
        const auto prep_routed = HttpServerTestAccess::prepare_prompt(server, req_routed);
        TEST_ASSERT(prep_routed.error_status == 400);
        TEST_ASSERT(!prep_routed.error.empty());

        // Case 6: drafter failure on an uncached prompt falls back to raw and trims omitted default.
        backend.fail = true;
        HttpServer fallback_server(engine, tokenizer, config);
        fallback_server.set_drafter_tokenizer(&tokenizer);
        const auto prep_raw = HttpServerTestAccess::prepare_prompt(fallback_server, req1);
        TEST_ASSERT_MSG(prep_raw.error.empty(), prep_raw.error);
        TEST_ASSERT(prep_raw.error_status == 0);
        TEST_ASSERT(!prep_raw.compressed);
        TEST_ASSERT_MSG(prep_raw.pflash_stats["unified"].value("reason", "") == "no_region_paged",
                        prep_raw.pflash_stats.dump());
        TEST_ASSERT((int) prep_raw.tokens.size() == raw1_len);
        TEST_ASSERT(prep_raw.max_output == max_ctx - raw1_len);

        // Case 7: disabled thinking reply reserve (hard_limit_reply_budget == 0) with omitted
        // default (== max_ctx) still continues Turn 2 without spurious reset.context.
        backend.fail = false;
        ServerConfig no_budget_cfg = config;
        no_budget_cfg.hard_limit_reply_budget = 0;
        HttpServer no_budget_server(engine, tokenizer, no_budget_cfg);
        no_budget_server.set_drafter_tokenizer(&tokenizer);
        const auto nb1 = HttpServerTestAccess::prepare_prompt(no_budget_server, req1);
        TEST_ASSERT_MSG(nb1.error.empty(), nb1.error);
        TEST_ASSERT(nb1.compressed);
        const auto nb2 = HttpServerTestAccess::prepare_prompt(no_budget_server, req2);
        TEST_ASSERT_MSG(nb2.error.empty(), nb2.error);
        TEST_ASSERT_MSG(nb2.pflash_stats["unified"].value("continued", false),
                        nb2.pflash_stats.dump());
        TEST_ASSERT(HttpServerTestAccess::pflash_unified(no_budget_server)["counts"].value("reset.context", 0) == 0);
    }
    unlink(path.c_str());

    // Case 8: fail-open raw fallback in prepare_prompt trims omitted default (== max_ctx)
    // before pflash_fallback_decision so admissible prompts are served rather than HTTP 500.
    {
        luce_test::ScopedEnvVar fail_closed{"PFLASH_FAIL_CLOSED", nullptr};
        const auto fb = run_pflash_fallback_case<MockPflashFailingBackend>(8192, 8192);
        TEST_ASSERT_MSG(fb.prepared.error.empty(), fb.prepared.error);
        TEST_ASSERT(fb.prepared.error_status == 0);
        TEST_ASSERT(!fb.prepared.compressed);
        TEST_ASSERT(fb.prepared.max_output == 8192 - (int) fb.ids.size());
    }
}

TEST_CASE(ServerUnitFixture, test_unified_distinct_tokenizers_keep_lines_whole) {
    // Target and drafter merge differently: the target has "\n\n" and "\n\n\n" as one token (a blank line then
    // starts inside a token, so it can be cut only at its separator, and the second of two blank lines not at all),
    // and the escaped piece backslash + "nitem" (an escaped line "item ..." starts inside it); the drafter has its
    // own words. Lines stay whole, markers count what they hide, and turn 2 reuses turn 1's served prompt token for
    // token.
    UnifiedOptions options;
    options.distinct_drafter = true;
    options.target_words = {"\n\n", "\n\n\n", "\\nitem", " filler", " mentions"};
    options.drafter_words = {" text", " line", "Which"};

    const std::map<int, std::string> marks{{3, "kiwi"}, {10, "mango"}};
    const std::string doc = unified_paragraph_doc(16, marks, /*gap=*/6);
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which line mentions KIWI?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "P3 line 3."}});
    turn2.push_back({{"role", "user"}, {"content", "Which line mentions MANGO?"}});
    const auto run = run_unified_session({turn1, turn2}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f,
                                         nullptr, 65536, options);
    // The scenario holds: a blank line starts inside a target token, at a drafter token start.
    const std::string & raw1 = run.raw_text[0];
    const size_t blank = raw1.find("text\n\nP2");
    const size_t gap = raw1.find("text\n\n\nP7");
    TEST_ASSERT(blank != std::string::npos && gap != std::string::npos);
    const auto starts_at = [] (const std::vector<size_t> & starts, size_t at) {
        return std::binary_search(starts.begin(), starts.end(), at);
    };
    TEST_ASSERT(starts_at(run.target_starts[0], blank + 4) && !starts_at(run.target_starts[0], blank + 5));
    TEST_ASSERT(starts_at(run.drafter_starts[0], blank + 5));
    TEST_ASSERT(!starts_at(run.target_starts[0], gap + 5) && !starts_at(run.target_starts[0], gap + 6));
    TEST_ASSERT(run.ids[0].size() != run.drafter_starts[0].size());

    TEST_ASSERT_MSG(run.prepared[0].pflash_stats["unified"].value("decision", "") == "region",
                    run.prepared[0].pflash_stats.dump());
    const std::string broke = unified_check_paged(unified_rendered_content(run.served_text[0], "user", 0),
                                                  doc + "Which line mentions KIWI?");
    TEST_ASSERT_MSG(broke.empty(), broke + "\n" + run.served_text[0]);
    TEST_ASSERT(run.served_text[0].find("P3 line 3: filler text kiwi\n") != std::string::npos);
    const int cut = run.prepared[0].snapshot_cut;
    TEST_ASSERT(cut > 0 && std::equal(run.prepared[0].tokens.begin(), run.prepared[0].tokens.begin() + cut,
                                      run.prepared[1].tokens.begin()));
    TEST_ASSERT_MSG(run.prepared[1].pflash_stats["unified"].value("decision", "") == "recall",
                    run.prepared[1].pflash_stats.dump());
    const std::string & s2 = run.served_text[1];
    const size_t block = s2.find("[Earlier in this conversation]\n[From an earlier user message]\n");
    TEST_ASSERT(block != std::string::npos);
    TEST_ASSERT(s2.find("P10 line 3: filler text mango\n", block) != std::string::npos);
    TEST_ASSERT(unified_occurrences(s2, "mango") == 1);

    // An escaped (JSON-string) tool output with the same two tokenizers: the result stays valid JSON and its lines
    // whole, and the line the scores favour is kept (the mark is long enough to lie whole in some 7-token chunk;
    // the cap leaves room for it next to the long tool preamble).
    std::string body;
    for (int i = 1; i <= 80; ++i) {
        body += "item " + std::to_string(i) + " value" + (i == 33 ? " kiwikiwikiwikiwi" : "") + "\n";
    }
    const std::string wrapped = json({{"content", body}, {"total_lines", 80}}).dump();
    const json tools = json::array({{{"type", "function"}, {"function", {{"name", "read_file"}}}}});
    const json tool_turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "Which item mentions KIWI?"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
            unified_tool_call("call_1", "read_file", {{"path", "items.txt"}})})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", wrapped}},
    });
    const auto tool_run = run_unified_session({tool_turn}, tools, "read_file", 64, unified_fruit_score,
                                              /*chunk=*/7, 0.5f, nullptr, 65536, options);
    const size_t escaped = tool_run.raw_text[0].find("value\\nitem 40 ");
    TEST_ASSERT(escaped != std::string::npos);
    TEST_ASSERT(starts_at(tool_run.target_starts[0], escaped + 5) &&
                !starts_at(tool_run.target_starts[0], escaped + 7));
    TEST_ASSERT(starts_at(tool_run.drafter_starts[0], escaped + 7));
    const auto & prepared = tool_run.prepared[0];
    TEST_ASSERT_MSG(prepared.compressed, prepared.pflash_stats.dump());
    TEST_ASSERT(prepared.pflash_stats["unified"]["admission"][0].value("escaped_lines", false));
    const std::string & served = tool_run.served_text[0];
    const size_t open = served.rfind("<tool_response>\n");
    const size_t close = served.find("\n</tool_response>", open);
    TEST_ASSERT(open != std::string::npos && close != std::string::npos);
    const json result = json::parse(served.substr(open + 16, close - open - 16), nullptr, false);
    TEST_ASSERT_MSG(!result.is_discarded(), served.substr(open, 400));
    TEST_ASSERT(result.value("total_lines", 0) == 80);
    const std::string content = result.value("content", "");
    const std::string content_broke = unified_check_paged(content, body);
    TEST_ASSERT_MSG(content_broke.empty(), content_broke + "\n" + content);
    TEST_ASSERT(content.find("item 33 value kiwikiwikiwikiwi\n") != std::string::npos);
}

// PFlash on the concurrent scheduler. The engine counts the steps that ran
// while the drafter scored.
namespace {
class PflashStageEngine final : public BatchEngine {
public:
    explicit PflashStageEngine(const std::atomic<bool> & scoring) : scoring_(scoring) {}
    int slot_count() const override { return 2; }
    int max_context() const override { return 4096; }
    bool token_is_eos(int32_t) const override { return false; }
    StepPlanLimits step_plan_limits(int) const override {
        StepPlanLimits limits;
        limits.max_prefill_sequences = 2;
        limits.max_prefill_tokens_per_sequence = 16;
        limits.max_prefill_tokens_total = 32;
        limits.prefill_allocation_quantum = 16;
        return limits;
    }
    AdmitResult admit(uint64_t, const std::vector<int32_t> & prompt, const SamplerCfg &) override {
        AdmitResult result;
        const int slot = !slots_[0].active ? 0 : !slots_[1].active ? 1 : -1;
        if (slot < 0) {
            result.status = AdmitResult::Status::busy;
            return result;
        }
        slots_[(size_t)slot] = {true, (int)prompt.size()};
        {
            std::lock_guard<std::mutex> lock(mu);
            admitted_sizes.push_back((int)prompt.size());
        }
        result.status = AdmitResult::Status::admitted;
        result.slot = slot;
        return result;
    }
    StepResult step(const StepPlan & plan) override {
        if (scoring_.load()) steps_beside_drafter.fetch_add(1);
        StepResult result;
        for (const StepInput & input : plan.decode) result.decode.push_back({input.slot, 7, false, {}});
        for (const PrefillSlice & slice : plan.prefills) {
            int & left = slots_[(size_t)slice.slot].remaining;
            left -= std::min(left, slice.max_tokens);
            PrefillOutput out;
            out.slot = slice.slot;
            out.status = left == 0 ? PrefillOutput::Status::completed
                                   : PrefillOutput::Status::advanced;
            if (left == 0) out.token = 7;
            result.prefills.push_back(out);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return result;
    }
    void retire(int slot) override { slots_[(size_t)slot] = {}; }

    std::mutex mu;
    std::vector<int> admitted_sizes;
    std::atomic<int> steps_beside_drafter{0};

private:
    struct Slot { bool active = false; int remaining = 0; };
    const std::atomic<bool> & scoring_;
    std::array<Slot, 2> slots_{};
};
}  // namespace

namespace {
struct PflashStageBackend : MockPflashBudgetBackend {
    std::atomic<bool> scoring{false};
    PflashStageEngine engine{scoring};
    BatchEngine * batch_engine() override { return &engine; }
    CompressResult compress(const CompressRequest & request) override {
        scoring = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CompressResult result = MockPflashBudgetBackend::compress(request);
        // Per-candidate scores over 4-token chunks, so the unified view can page what it is offered.
        const int n = (int) request.input_ids.size();
        for (int begin = 0; begin < n; begin += 4) {
            result.candidate_lifts.push_back({{begin, (std::min)(n, begin + 4)}, begin % 12 == 0 ? 2.0 : 1.0});
        }
        scoring = false;
        return result;
    }
};
}  // namespace

namespace {
struct PflashStageRun {
    bool done = false;
    int raw_tokens = 0;
    int compress_calls = 0;
    int steps_beside_drafter = 0;
    std::vector<int> admitted_sizes;
    std::vector<int> usage_prompt_tokens;  // per job, from its JSON reply
    std::vector<RoutingAdmission> admissions;
};
}  // namespace

// Long prompts (PFlash) and short chats (served as they are) on a 2-slot
// engine; a chat starts first and the long prompts arrive while it decodes.
// Routed long prompts report their admission to a model router.
namespace {
static PflashStageRun run_pflash_stage_case(int chats, int long_prompts,
                                            bool routed = false) {
    const auto prompt = pflash_long_system_prompt_case();
    const std::string path =
        write_pflash_bpe_tokenizer_fixture(prompt.vocab, prompt.rendered);
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::vector<int32_t> ids = tokenizer.encode(prompt.rendered);

    auto backend_owner = std::make_unique<PflashStageBackend>();
    PflashStageBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.pflash = true;
    config.pflash_threshold = 64;
    config.pflash_keep_ratio = 0.3f;
    config.max_ctx = 4096;
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    config.admission_coalesce_ms = 0;
    PflashStageRun run;
    run.raw_tokens = (int)ids.size();
    {
        HttpServer server(engine, tokenizer, config);
        server.set_drafter_tokenizer(&tokenizer);
        const int n = chats + long_prompts;
        std::vector<int> fds((size_t)n * 2, -1);
        std::vector<std::unique_ptr<ServerJob>> jobs;
        for (int i = 0; i < n; ++i) {
            TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, &fds[(size_t)i * 2]) == 0);
            auto job = std::make_unique<ServerJob>();
            job->fd = fds[(size_t)i * 2];
            job->req.format = ApiFormat::OPENAI_CHAT;
            job->req.stream = false;
            job->req.model = "scheduler-test";
            job->req.response_id = "job-" + std::to_string(i);
            if (i < chats) {
                job->req.prompt_tokens.assign(ids.begin(), ids.begin() + 4);
                job->req.max_output = 60;
            } else {
                job->req.messages = prompt.messages;
                job->req.prompt_tokens = ids;
                job->req.max_output = 1;
                job->report_admission = routed;
            }
            jobs.push_back(std::move(job));
        }
        for (int i = 0; i < chats; ++i) SchedulerTestHarness::enqueue(server, jobs[(size_t)i].get());
        std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
        if (chats > 0) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        for (int i = chats; i < n; ++i) SchedulerTestHarness::enqueue(server, jobs[(size_t)i].get());
        run.done = true;
        for (auto & job : jobs) {
            std::unique_lock<std::mutex> lock(job->mu);
            run.done &= job->cv.wait_for(lock, std::chrono::seconds(10), [&] { return job->done; });
            run.admissions.push_back(job->admission);
        }
        SchedulerTestHarness::stop(server);
        scheduler.join();
        for (int i = 0; i < n; ++i) {
            std::string reply;
            char buf[4096];
            ssize_t got;
            while ((got = recv(fds[(size_t)i * 2 + 1], buf, sizeof(buf), MSG_DONTWAIT)) > 0) {
                reply.append(buf, (size_t)got);
            }
            const size_t body = reply.find("\r\n\r\n");
            TEST_ASSERT(body != std::string::npos);
            const auto j = nlohmann::json::parse(reply.substr(body + 4));
            run.usage_prompt_tokens.push_back(j["usage"]["prompt_tokens"].get<int>());
        }
        for (const int fd : fds) close(fd);
    }
    run.compress_calls = backend.compress_calls;
    run.steps_beside_drafter = backend.engine.steps_beside_drafter.load();
    run.admitted_sizes = backend.engine.admitted_sizes;
    unlink(path.c_str());
    return run;
}
}  // namespace

// A long prompt on an idle server is scored, then served compressed; its
// usage counts the prompt the client sent.
TEST_CASE(ServerUnitFixture, test_scheduler_pflash_serves_a_long_prompt_on_an_idle_server) {
    const auto run = run_pflash_stage_case(/*chats=*/0, /*long_prompts=*/1);
    TEST_ASSERT(run.done);
    TEST_ASSERT(run.compress_calls == 1);
    TEST_ASSERT(run.admitted_sizes.size() == 1);
    TEST_ASSERT(run.admitted_sizes[0] < run.raw_tokens);
    TEST_ASSERT(run.usage_prompt_tokens.size() == 1);
    TEST_ASSERT(run.usage_prompt_tokens[0] == run.raw_tokens);
}

// The chat already decoding keeps its slot stepping while the drafter
// scores the long prompt beside it.
TEST_CASE(ServerUnitFixture, test_scheduler_pflash_decodes_while_the_drafter_scores) {
    const auto run = run_pflash_stage_case(/*chats=*/1, /*long_prompts=*/1);
    TEST_ASSERT(run.done);
    TEST_ASSERT(run.compress_calls == 1);
    TEST_ASSERT(run.steps_beside_drafter > 0);
    TEST_ASSERT(run.admitted_sizes.size() == 2);
    TEST_ASSERT(run.admitted_sizes[1] < run.raw_tokens);
}

// Two long prompts that arrive together are both served compressed. They are
// the same prompt: the second repeats the first's view when that view is
// stored before it is prepared, without a drafter pass of its own.
TEST_CASE(ServerUnitFixture, test_scheduler_pflash_serves_two_long_prompts) {
    const auto run = run_pflash_stage_case(/*chats=*/0, /*long_prompts=*/2);
    TEST_ASSERT(run.done);
    TEST_ASSERT(run.compress_calls == 1 || run.compress_calls == 2);
    TEST_ASSERT(run.admitted_sizes.size() == 2);
    TEST_ASSERT(run.admitted_sizes[0] < run.raw_tokens);
    TEST_ASSERT(run.admitted_sizes[1] < run.raw_tokens);
}

// A routed long prompt is scored too, and served by the model that scored it.
TEST_CASE(ServerUnitFixture, test_scheduler_pflash_compresses_a_routed_prompt) {
    const auto run = run_pflash_stage_case(/*chats=*/0, /*long_prompts=*/1,
                                           /*routed=*/true);
    TEST_ASSERT(run.done);
    TEST_ASSERT(run.compress_calls == 1);
    TEST_ASSERT(run.admitted_sizes.size() == 1);
    TEST_ASSERT(run.admitted_sizes[0] < run.raw_tokens);
    TEST_ASSERT(run.admissions.size() == 1);
    TEST_ASSERT(run.admissions[0] == RoutingAdmission::handled);
    TEST_ASSERT(run.usage_prompt_tokens[0] == run.raw_tokens);
}

// Each thread reads the error its own failing call set: the PFlash thread
// scores beside the scheduler, and neither may see, or free, the other's.
TEST_CASE(ServerUnitFixture, test_last_error_is_per_thread) {
    luce::common::set_last_error("scheduler error");
    std::string seen_by_other;
    std::thread other([&] {
        luce::common::set_last_error("drafter error");
        seen_by_other = luce_last_error();
    });
    other.join();
    TEST_ASSERT(seen_by_other == "drafter error");
    TEST_ASSERT(std::string(luce_last_error()) == "scheduler error");
}

// ---------------------------------------------------------------------------
// Undeclared-tool recovery: the emitter reports a buffered call that produced
// no callable call, and the tool-check note names the tools that do exist.
// ---------------------------------------------------------------------------

TEST_CASE(ServerUnitFixture, test_emitter_flags_dropped_undeclared_tool_call) {
    const json tools = shell_tools();
    const std::string declared = tools[0]["name"].get<std::string>();

    // A call to a tool that was never declared keeps no call and is reported.
    SseEmitter dropped = make_emitter(ApiFormat::ANTHROPIC, tools);
    dropped.emit_start();
    for (const auto & e : dropped.emit_token(
             "Looking around.\n<tool_call>\n<function=search_files>\n"
             "<parameter=pattern>\n*.db\n</parameter>\n</function>\n</tool_call>"))
        (void) e;
    for (const auto & e : dropped.emit_finish(20)) (void) e;
    TEST_ASSERT(dropped.tool_calls().empty());
    TEST_ASSERT(dropped.dropped_tool_call());

    // The same syntax naming the declared tool stays a normal call.
    SseEmitter kept = make_emitter(ApiFormat::ANTHROPIC, tools);
    kept.emit_start();
    for (const auto & e : kept.emit_token(
             "Running.\n<tool_call>\n<function=" + declared +
             ">\n<parameter=command>\ngit status\n</parameter>\n</function>\n</tool_call>"))
        (void) e;
    for (const auto & e : kept.emit_finish(20)) (void) e;
    TEST_ASSERT(kept.tool_calls().size() == 1);
    TEST_ASSERT(!kept.dropped_tool_call());
}

TEST_CASE(ServerUnitFixture, test_dropped_note_names_declared_tools) {
    const json tools = shell_tools();
    const std::string declared = tools[0]["name"].get<std::string>();
    const json request = {{"model", "test-model"}, {"tools", tools}};
    const std::string note = tool_checks::dropped_call_note(request);
    TEST_ASSERT(note.find("not available in this session") != std::string::npos);
    TEST_ASSERT(note.find(declared) != std::string::npos);

    // Without declared tools the note still explains the situation.
    const json bare = {{"model", "test-model"}};
    const std::string bare_note = tool_checks::dropped_call_note(bare);
    TEST_ASSERT(!bare_note.empty());
    TEST_ASSERT(bare_note.find("The tools you can call here are") == std::string::npos);

    // Naming rejected undeclared tool(s) tells the model which call failed.
    const std::string specific = tool_checks::dropped_call_note(request, {"rlm.end_turn"});
    TEST_ASSERT(specific.find("rlm.end_turn") != std::string::npos);
    TEST_ASSERT(specific.find(declared) != std::string::npos);
    TEST_ASSERT(specific.find("run it through that tool instead") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_undeclared_qwen4_tool_records_name_without_parse_failure) {
    const json tools = json::array({
        {{"type", "function"},
         {"function", {{"name", "ipython"},
                       {"parameters", {{"type", "object"},
                                       {"properties", {{"code", {{"type", "string"}}}}}}}}}}
    });
    const auto codec = make_chat_codec("qwen4");
    TEST_ASSERT(codec != nullptr);

    StderrCapture capture;
    SseEmitter em(ApiFormat::OPENAI_CHAT, "req_rlm_end_turn", "luceqwen4-35b-fast", 10, tools, nullptr);
    em.set_chat_codec(codec.get());
    em.emit_start();
    const std::string payload = "<tool_call>\n<function=rlm.end_turn>\n</function>\n</tool_call>";
    TEST_ASSERT(payload.size() == 60);
    for (const auto & e : em.emit_token(payload)) (void) e;
    for (const auto & e : em.emit_finish(18)) (void) e;
    const std::string log = capture.str();

    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.dropped_tool_call());
    TEST_ASSERT((em.dropped_tool_names() == std::vector<std::string>{"rlm.end_turn"}));
    TEST_ASSERT_MSG(log.find("[server] tool_call undeclared; suppressing buffered tool text") != std::string::npos, log);
    TEST_ASSERT_MSG(log.find("bytes=60 count=1") != std::string::npos, log);
    TEST_ASSERT_MSG(log.find("tool_call parse failed") == std::string::npos, log);
    TEST_ASSERT_MSG(log.find("not in the qwen4/1 template's format") == std::string::npos, log);
    // Privacy: never log model tool names to stderr.
    TEST_ASSERT_MSG(log.find("rlm.end_turn") == std::string::npos, log);
}

TEST_CASE(ServerUnitFixture, test_emitter_python_function_repr_stays_prose) {
    const json tools = json::array({
        {{"type", "function"},
         {"function", {{"name", "ipython"},
                       {"parameters", {{"type", "object"},
                                       {"properties", {{"code", {{"type", "string"}}}}}}}}}}
    });

    // Python reprs like `<function foo at 0x...>` and even `<function ipython at 0x...>`
    // must remain ordinary content rather than entering TOOL_BUFFER and failing parse.
    StderrCapture capture;
    SseEmitter em(ApiFormat::OPENAI_CHAT, "req_py_repr", "luceqwen4-35b-fast", 10, tools, nullptr);
    em.emit_start();
    for (const char * tok : {
             "Handler is <funct", "ion handle_batch at 0x7f123456>",
             " and wrapper is <funct", "ion ipython at 0x7f999999>. Done."}) {
        for (const auto & e : em.emit_token(tok)) (void) e;
    }
    for (const auto & e : em.emit_finish(20)) (void) e;
    const std::string log = capture.str();

    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(!em.dropped_tool_call());
    TEST_ASSERT_MSG(em.accumulated_text() ==
        "Handler is <function handle_batch at 0x7f123456> and wrapper is <function ipython at 0x7f999999>. Done.",
        em.accumulated_text());
    TEST_ASSERT_MSG(log.find("tool_call parse failed") == std::string::npos, log);

    // Malformed `<function DECLARED_TOOL>` syntax still triggers detection and parses.
    SseEmitter call_em(ApiFormat::OPENAI_CHAT, "req_space_fn", "luceqwen4-35b-fast", 10, tools, nullptr);
    call_em.emit_start();
    for (const char * tok : {
             "Running.\n<funct", "ion ipython>\n<parameter=code>\nprint(1)\n</parameter>\n</function>"}) {
        for (const auto & e : call_em.emit_token(tok)) (void) e;
    }
    for (const auto & e : call_em.emit_finish(20)) (void) e;
    TEST_ASSERT(call_em.tool_calls().size() == 1);
    if (!call_em.tool_calls().empty()) {
        TEST_ASSERT(call_em.tool_calls()[0].name == "ipython");
        TEST_ASSERT(json::parse(call_em.tool_calls()[0].arguments)["code"] == "print(1)");
    }
}

#if !defined(_WIN32)  // socketpair(), poll(), MSG_DONTWAIT
// ─── HTTP edge bounds: status-event fan-out ─────────────────────────────

namespace {
struct SseRig {
    std::string tok_path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    std::unique_ptr<LuceEngine> engine;
    std::unique_ptr<HttpServer> server;
    SseRig() {
        TEST_ASSERT(tokenizer.load_from_gguf(tok_path.c_str()));
        engine = std::make_unique<LuceEngine>(std::make_unique<MockBackend>());
        ServerConfig config;
        config.arch = "qwen35";
        config.max_ctx = 4096;
        config.prefix_cache_cap = 0;
        server = std::make_unique<HttpServer>(*engine, tokenizer, config);
    }
    ~SseRig() { server.reset(); unlink(tok_path.c_str()); }
};
}  // namespace

TEST_CASE(ServerUnitFixture, test_a_stuck_status_subscriber_does_not_block_a_broadcast_to_another) {
    SseRig rig;
    int stuck[2], live[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, stuck) == 0);
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, live) == 0);
    // Fill the stuck subscriber's send buffer: its peer (stuck[1]) never reads.
    const std::string chunk(4096, 'x');
    while (send(stuck[0], chunk.data(), chunk.size(), MSG_DONTWAIT | MSG_NOSIGNAL) > 0) {}
    HttpServerTestAccess::add_sse_subscriber(*rig.server, stuck[0]);   // first in the list
    HttpServerTestAccess::add_sse_subscriber(*rig.server, live[0]);

    const auto t0 = std::chrono::steady_clock::now();
    std::thread broadcaster([&] { HttpServerTestAccess::broadcast_token(*rig.server, "hello"); });
    pollfd pfd{live[1], POLLIN, 0};
    const int ready = poll(&pfd, 1, 400);
    const auto reached = std::chrono::steady_clock::now() - t0;
    broadcaster.join();
    const auto returned = std::chrono::steady_clock::now() - t0;
    TEST_ASSERT(ready == 1);                                                   // the live subscriber got it within 400 ms
    TEST_ASSERT(reached < std::chrono::milliseconds(400));
    TEST_ASSERT(returned < std::chrono::milliseconds(400));                    // and the caller was not stalled
    TEST_ASSERT(HttpServerTestAccess::sse_subscribers(*rig.server) == 1);      // the stuck one was dropped
    close(stuck[1]);
    close(live[1]);
}

TEST_CASE(ServerUnitFixture, test_status_subscriber_handshake_during_shutdown_closes_fd_without_registering) {
    SseRig rig;
    int sp[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
    // Fill the server-to-client send buffer so send_all() blocks between the
    // sse_pending_ reservation and the registration step.
    const std::string fill(4096, 'x');
    while (send(sp[0], fill.data(), fill.size(), MSG_DONTWAIT | MSG_NOSIGNAL) > 0) {}
    const char req[] = "GET /status/events HTTP/1.1\r\nHost: localhost\r\n\r\n";
    TEST_ASSERT(send(sp[1], req, sizeof(req) - 1, MSG_NOSIGNAL) == (ssize_t)(sizeof(req) - 1));

    std::thread handler([&] { HttpServerTestAccess::handle_client(*rig.server, sp[0]); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (HttpServerTestAccess::sse_pending(*rig.server) == 0 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    TEST_ASSERT(HttpServerTestAccess::sse_pending(*rig.server) == 1);

    // shutdown() runs while the handshake is in flight.
    rig.server->shutdown();

    // Drain the client side so send_all() completes and the handler reaches registration.
    char buf[4096];
    ssize_t n = 1;
    while (n > 0) {
        n = recv(sp[1], buf, sizeof(buf), 0);
    }
    handler.join();
    TEST_ASSERT(n == 0);  // server closed sp[0] instead of leaking it
    TEST_ASSERT(HttpServerTestAccess::sse_pending(*rig.server) == 0);
    TEST_ASSERT(HttpServerTestAccess::sse_subscribers(*rig.server) == 0);
    close(sp[1]);
}

TEST_CASE(ServerUnitFixture, test_classic_worker_reports_queue_ms_from_arrived_at) {
    struct OkBackend : MockBackend {
        GenerateResult generate_impl(const GenerateRequest &, const DaemonIO & io) override {
            GenerateResult res;
            res.tokens = {2};
            res.prefill_s = 0.01;
            res.decode_s = 0.02;
            io.emit(2);
            res.succeed();
            return res;
        }
    };
    const std::string tok_path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(tok_path.c_str()));
    LuceEngine engine(std::make_unique<OkBackend>());
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 4096;
    config.prefix_cache_cap = 0;
    HttpServer server(engine, tokenizer, config);
    auto run_case = [&](std::chrono::steady_clock::time_point arrived) -> double {
        int sp[2];
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        ServerJob job;
        job.fd = sp[0];
        job.arrived_at = arrived;
        job.req.stream = false;
        job.req.format = ApiFormat::OPENAI_CHAT;
        job.req.response_id = "chatcmpl-queue-test";
        job.req.model = "test-model";
        job.req.prompt_tokens = {1, 2};
        job.req.max_output = 4;
        HttpServerTestAccess::process_job(server, &job);
        shutdown(sp[0], SHUT_WR);
        close(sp[0]);
        std::string raw;
        char buf[4096];
        for (;;) {
            const ssize_t n = recv(sp[1], buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, (size_t) n);
        }
        close(sp[1]);
        const size_t body_pos = raw.find("\r\n\r\n");
        TEST_ASSERT(body_pos != std::string::npos);
        const json body = json::parse(raw.substr(body_pos + 4));
        TEST_ASSERT(body.contains("usage") && body["usage"].contains("timings"));
        TEST_ASSERT(body["usage"]["timings"].contains("queue_ms"));
        return body["usage"]["timings"]["queue_ms"].get<double>();
    };

    const double queued_ms = run_case(
        std::chrono::steady_clock::now() - std::chrono::milliseconds(250));
    TEST_ASSERT(queued_ms >= 200.0);

    const double unqueued_ms = run_case(std::chrono::steady_clock::time_point{});
    TEST_ASSERT(unqueued_ms == 0.0);
    unlink(tok_path.c_str());
}

#endif  // #if !defined(_WIN32)  // socketpair(), poll(), MSG_DONTWAIT
TEST_CASE(ServerUnitFixture, test_inkling2_chat_boundaries_and_pflash_unified_session) {
    const std::vector<std::string> inkling_controls = {
        "<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>",
        "<|content_text|>", "<|content_thinking|>", "<|content_xml|>",
        "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>",
    };

    // 1. Chat boundary detection across Inkling 2 turns (including
    //    <|content_model_end_sampling|> between a model turn and the next turn).
    const std::vector<ChatMessage> sample_msgs = {
        {"system", "You are helpful.", ""},
        {"user", "First question", ""},
        {"assistant", "First answer", ""},
        {"user", "Second question", ""},
    };
    const std::string sample_rendered =
        codec_text("inkling2", sample_msgs, /*add_generation_prompt=*/true, /*enable_thinking=*/true);
    const std::string tok_path = write_pflash_bpe_tokenizer_fixture(
        {"You", " are", " helpful", ".", "First", " Second", " question", " answer"},
        sample_rendered, inkling_controls);
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(tok_path.c_str()));
    unlink(tok_path.c_str());
    ChatMarkers markers;
    TEST_ASSERT(resolve_chat_markers(tok, markers));
    TEST_ASSERT(markers.family == "inkling2");
    const auto sample_ids = tok.encode(sample_rendered);
    const auto bounds = find_all_boundaries(sample_ids, markers);
    // Boundaries after: system->effort, effort->user1, user1->model1, model1(+end_sampling)->user2.
    TEST_ASSERT_MSG(bounds.size() == 4, "expected 4 Inkling 2 turn boundaries");

    // 2. Full end-to-end PFlash unified view on Inkling 2 with a distinct
    //    Qwen-style drafter tokenizer: Turn 1 pages a long user paste, Turn 2
    //    continues the view and recalls the dropped mango line, Turn 3 repeats.
    //    Like Qwen3.5's, the drafter spells the markers as text and merges
    //    "|>" with the next marker's "<|", so a prompt's closing "|>" is not
    //    a token prefix of the next turn's prompt.
    UnifiedOptions opts;
    opts.codec = "inkling2";
    opts.control_tokens = inkling_controls;
    opts.distinct_drafter = true;
    opts.drafter_words = {"|>", "|><|"};

    const std::string doc = unified_doc(80, {{7, "kiwi"}, {60, "mango"}});
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which line mentions KIWI?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "Line 7."}});
    turn2.push_back({{"role", "user"}, {"content", "Which line mentions MANGO?"}});
    const auto run = run_unified_session(
        {turn1, turn2, turn2}, nullptr, nullptr, 64, unified_fruit_score,
        /*chunk=*/0, /*keep_ratio=*/0.3f, /*recall=*/nullptr, /*max_ctx=*/65536, opts);

    const auto & p1 = run.prepared[0];
    TEST_ASSERT(p1.compressed);
    TEST_ASSERT_MSG(p1.pflash_stats["unified"].value("decision", "") == "region", p1.pflash_stats.dump());
    const std::string & s1 = run.served_text[0];
    TEST_ASSERT(s1.find("You are helpful.") != std::string::npos);
    TEST_ASSERT(s1.find("Line 7: plain filler text here kiwi\n") != std::string::npos);
    TEST_ASSERT(s1.find("mango") == std::string::npos);
    // No generation prompt: the served prompt ends with the question and its closing marker, kept verbatim.
    const auto ends_with = [] (const std::string & text, const std::string & tail) {
        return text.size() >= tail.size() && text.compare(text.size() - tail.size(), tail.size(), tail) == 0;
    };
    TEST_ASSERT(ends_with(s1, "Which line mentions KIWI?<|end_message|>"));
    TEST_ASSERT(p1.tokens.size() < run.ids[0].size());

    // Turn 2 continues Turn 1's view (prefix reused verbatim) and recalls mango.
    const auto & p2 = run.prepared[1];
    TEST_ASSERT(p2.compressed);
    TEST_ASSERT_MSG(p2.pflash_stats["unified"].value("decision", "") == "recall", p2.pflash_stats.dump());
    TEST_ASSERT(p2.pflash_stats["unified"].value("continued", false));
    TEST_ASSERT(p2.tokens.size() >= p1.tokens.size());
    TEST_ASSERT(std::equal(p1.tokens.begin(), p1.tokens.end(), p2.tokens.begin()));
    const std::string & s2 = run.served_text[1];
    TEST_ASSERT(s2.find("Line 60: plain filler text here mango\n") != std::string::npos);
    TEST_ASSERT(ends_with(s2, "Which line mentions MANGO?<|end_message|>"));

    // Turn 3 repeats Turn 2 without re-running the drafter.
    const auto & p3 = run.prepared[2];
    TEST_ASSERT_MSG(p3.pflash_stats["unified"].value("decision", "") == "repeat", p3.pflash_stats.dump());
    TEST_ASSERT(p3.tokens == p2.tokens);
    TEST_ASSERT(run.calls_after[2] == run.calls_after[1]);

    // 3. Tool-output paging on Inkling 2 (agent loop ending with <|message_tool|>...<|end_message|>).
    const json tools = json::array({
        {{"type", "function"},
         {"function", {
             {"name", "read_file"},
             {"description", "Read file"},
             {"parameters", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}}}},
         }}},
    });
    const json tool_turn = json::array({
        {{"role", "user"}, {"content", "Which line mentions KIWI?"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
            unified_tool_call("call_1", "read_file", {{"path", "notes.txt"}})
        })}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", doc}},
    });
    const auto tool_run = run_unified_session(
        {tool_turn}, tools, "read_file", 64, unified_fruit_score,
        /*chunk=*/0, /*keep_ratio=*/0.3f, /*recall=*/nullptr, /*max_ctx=*/65536, opts);
    const auto & tp = tool_run.prepared[0];
    TEST_ASSERT(tp.compressed);
    TEST_ASSERT_MSG(tp.pflash_stats["unified"].value("decision", "") == "region", tp.pflash_stats.dump());
    TEST_ASSERT(tool_run.served_text[0].find("Line 7: plain filler text here kiwi\n") != std::string::npos);
    TEST_ASSERT(tool_run.served_text[0].find("mango") == std::string::npos);
    TEST_ASSERT(tool_run.served_text[0].find("<|message_tool|>read_file<|content_text|>") != std::string::npos);
    TEST_ASSERT(ends_with(tool_run.served_text[0], "<|end_message|>"));
    TEST_ASSERT(tp.tokens.size() < tool_run.ids[0].size());
}

// ═══════════════════════════════════════════════════════════════════════
// Milestone 3: Streaming reasoning, Responses reasoning, metadata parity,
// incremental tool-call streaming, and standard endpoint guarantees (R1-R5)
// ═══════════════════════════════════════════════════════════════════════


namespace {
std::vector<json> parse_chat_sse_payloads(const std::string & wire, bool * saw_done = nullptr) {
    std::vector<json> events;
    size_t pos = wire.find("\r\n\r\n");
    size_t at = (pos == std::string::npos) ? 0 : pos + 4;
    while ((at = wire.find("data: ", at)) != std::string::npos) {
        const size_t end = wire.find("\n\n", at);
        if (end == std::string::npos) break;
        const std::string payload = wire.substr(at + 6, end - at - 6);
        if (payload == "[DONE]") {
            if (saw_done) *saw_done = true;
        } else {
            events.push_back(json::parse(payload));
        }
        at = end + 2;
    }
    return events;
}
}  // namespace

namespace {
std::vector<std::pair<std::string, json>> parse_named_sse_events(const std::string & raw) {
    std::vector<std::pair<std::string, json>> events;
    size_t pos = raw.find("\r\n\r\n");
    size_t at = (pos == std::string::npos) ? 0 : pos + 4;
    std::string cur_event;
    while (at < raw.size()) {
        const size_t nl = raw.find('\n', at);
        const std::string line = (nl == std::string::npos) ? raw.substr(at) : raw.substr(at, nl - at);
        at = (nl == std::string::npos) ? raw.size() : nl + 1;
        if (line.rfind("event: ", 0) == 0) {
            cur_event = line.substr(7);
        } else if (line.rfind("data: ", 0) == 0) {
            const std::string payload = line.substr(6);
            if (payload != "[DONE]") {
                events.emplace_back(cur_event, json::parse(payload));
            }
            cur_event.clear();
        }
    }
    return events;
}
}  // namespace

namespace {
struct QueuedScriptedBackend : ScriptedReplyBackend {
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
}  // namespace

#if !defined(_WIN32)
TEST_CASE(ServerUnitFixture, test_serial_stop_sequence_ends_decode_before_cap) {
    const auto path = write_thinking_tool_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    unlink(path.c_str());

    // Inkling 2 and Qwen4Exp report Cancelled when emit() asks them to stop.
    struct Backend : MockBackend {
        std::vector<int32_t> reply;
        size_t generated = 0;
        std::optional<GenerateErrorCode> failure;

        GenerateResult generate_impl(const GenerateRequest &, const DaemonIO & io) override {
            GenerateResult result;
            result.succeed();
            for (const auto token : reply) {
                result.tokens.push_back(token);
                io.emit(token);
                if (io.is_cancelled()) {
                    result.fail(GenerateErrorCode::Cancelled);
                    break;
                }
            }
            generated = result.tokens.size();
            if (failure) result.fail(*failure);
            return result;
        }
    };
    auto owner = std::make_unique<Backend>();
    Backend & backend = *owner;
    backend.reply = tokenizer.encode("Hello END and more text");
    const int cap = (int) backend.reply.size();
    const size_t through_stop = tokenizer.encode("Hello END").size();
    LuceEngine engine(std::move(owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 4096;
    config.prefix_cache_cap = 0;
    HttpServer server(engine, tokenizer, config);
    TEST_ASSERT(SchedulerTestHarness::start_worker(server));

    for (bool anthropic : {false, true}) {
        const auto body = json::parse(stop_sequence_response(server, cap, anthropic, false, "END"));
        CHECK(backend.generated == through_stop);
        CHECK(!body.contains("error"));
        if (body.contains("error")) continue;
        CHECK(body["usage"][anthropic ? "output_tokens" : "completion_tokens"] == through_stop);
        CHECK((anthropic ? body["content"][0]["text"] : body["choices"][0]["message"]["content"]) == "Hello ");
    }

    bool done = false;
    const auto events = parse_chat_sse_payloads(stop_sequence_response(server, cap, false, true, "END"), &done);
    CHECK(done && backend.generated == through_stop);
    std::string content;
    int stops = 0;
    int usage = 0;
    for (const auto & event : events) {
        CHECK(!event.contains("error"));
        if (event.contains("usage") && !event["usage"].is_null()) {
            usage = event["usage"].at("completion_tokens");
        }
        if (!event.contains("choices") || event["choices"].empty()) continue;
        const auto & choice = event["choices"][0];
        content += choice["delta"].value("content", "");
        if (choice["finish_reason"] == "stop") ++stops;
    }
    CHECK(content == "Hello " && stops == 1);
    CHECK(usage == (int) through_stop);

    const auto messages = parse_named_sse_events(stop_sequence_response(server, cap, true, true, "END"));
    CHECK(backend.generated == through_stop);
    CHECK(!messages.empty() && messages.back().first == "message_stop");
    content.clear();
    stops = 0;
    for (const auto & [name, event] : messages) {
        CHECK(name != "error");
        if (name == "content_block_delta") content += event.at("delta").value("text", "");
        if (name == "message_delta") {
            CHECK(event.at("usage").at("output_tokens") == through_stop);
            if (event.at("delta").at("stop_reason") == "end_turn") ++stops;
        }
    }
    CHECK(content == "Hello " && stops == 1);

    // No match: neither replay the text twice nor swallow backend errors.
    const auto full = json::parse(stop_sequence_response(server, cap, false, false, "OTHER"));
    CHECK(full["choices"][0]["message"]["content"] == "Hello END and more text");
    CHECK(full["choices"][0]["finish_reason"] == "length");
    backend.failure = GenerateErrorCode::Cancelled;
    CHECK(json::parse(stop_sequence_response(server, cap, false, false, "OTHER")).contains("error"));
    backend.failure = GenerateErrorCode::DecodeFailed;
    CHECK(json::parse(stop_sequence_response(server, cap, false, false, "END"))["error"]["code"] == "decode_failed");
}

#endif  // #if !defined(_WIN32)
// /v1/chat/completions with stream=true, tools, and tool_checks enabled
// streams delta.reasoning_content live BEFORE the check gate completes, while
// holding post-</think> content and tool_calls until the check passes.
TEST_CASE(ServerUnitFixture, test_tool_checks_streaming_single_pass_live_reasoning) {
    ChatGoldenTokenizer tok("", kQwenControlTokens, kQwenUserDefinedTokens);
    Tokenizer & t = tok.tokenizer;

    struct CausalLiveBackend : MockBackend {
        std::vector<int32_t> phase_reasoning;
        std::vector<int32_t> phase_tail;
        std::mutex mu;
        std::condition_variable cv;
        bool reasoning_seen_by_client = false;
        bool tail_leaked_early = false;
        std::function<void()> on_before_tail;

        GenerateResult serve(const GenerateRequest & req, const DaemonIO & io) {
            GenerateResult result;
            result.succeed();
            for (const int32_t id : phase_reasoning) {
                result.tokens.push_back(id);
                if (io.on_token && !io.on_token(id)) return result;
            }
            // Wait until the outer HTTP client observes live reasoning_content
            // BEFORE emitting </think>, content, or tool_calls.
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::seconds(5), [&] { return reasoning_seen_by_client; });
            }
            if (on_before_tail) on_before_tail();
            for (const int32_t id : phase_tail) {
                result.tokens.push_back(id);
                if (io.on_token && !io.on_token(id)) return result;
            }
            return result;
        }
        GenerateResult generate_impl(const GenerateRequest & req, const DaemonIO & io) override {
            return serve(req, io);
        }
        GenerateResult restore_and_generate_impl(int, const GenerateRequest & req,
                                                 const DaemonIO & io) override {
            return serve(req, io);
        }
    };

    auto owner = std::make_unique<CausalLiveBackend>();
    CausalLiveBackend & backend = *owner;
    backend.phase_reasoning = t.encode(
        "Step 1 plan with enough reasoning tokens to flush live before closing think.");
    backend.phase_tail = t.encode(
        "</think>\n\nChecked text.\n"
        "<tool_call>\n<function=write>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>");
    backend.phase_tail.push_back(t.eos_chat_id());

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

    int sockets[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);

    std::mutex wire_mu;
    std::string wire;
    std::atomic<bool> saw_tail_before_gate{false};
    backend.on_before_tail = [&]() {
        std::lock_guard<std::mutex> lk(wire_mu);
        if (wire.find("Checked text.") != std::string::npos ||
            wire.find("\"tool_calls\"") != std::string::npos) {
            saw_tail_before_gate.store(true);
        }
    };

    std::thread reader([&]() {
        char buf[4096];
        std::string live_reasoning;
        size_t scan_pos = 0;
        for (;;) {
            const ssize_t n = read(sockets[1], buf, sizeof(buf));
            if (n <= 0) break;
            std::lock_guard<std::mutex> lk(wire_mu);
            wire.append(buf, (size_t) n);
            for (;;) {
                const size_t nl = wire.find('\n', scan_pos);
                if (nl == std::string::npos) break;
                const std::string line = wire.substr(scan_pos, nl - scan_pos);
                scan_pos = nl + 1;
                if (line.rfind("data: ", 0) == 0 && line.compare(6, 6, "[DONE]") != 0) {
                    const json ev = json::parse(line.substr(6), nullptr, false);
                    if (ev.is_object() && ev.contains("choices") && !ev["choices"].empty()) {
                        const json & delta = ev["choices"][0]["delta"];
                        if (delta.contains("reasoning_content") &&
                            delta["reasoning_content"].is_string()) {
                            live_reasoning += delta["reasoning_content"].get<std::string>();
                        }
                    }
                }
            }
            if (live_reasoning.find("Step 1 plan with") != std::string::npos) {
                std::lock_guard<std::mutex> blk(backend.mu);
                backend.reasoning_seen_by_client = true;
                backend.cv.notify_all();
            }
        }
    });

    const json tools = {{{"type", "function"},
        {"function", {{"name", "write"},
                      {"parameters", {{"type", "object"},
                                      {"properties", {{"path", {{"type", "string"}}}}}}}}}}};
    const json body = {
        {"model", "test"},
        {"max_tokens", 128},
        {"stream", true},
        {"reasoning_effort", "high"},
        {"tools", tools},
        {"messages", {{{"role", "user"}, {"content", "Write a.txt"}}}},
    };
    TEST_ASSERT(SchedulerTestHarness::route_body(server, sockets[0], "/v1/chat/completions", body.dump()));
    close(sockets[0]);
    reader.join();
    close(sockets[1]);

    TEST_ASSERT(backend.reasoning_seen_by_client);
    TEST_ASSERT(!saw_tail_before_gate.load());

    bool saw_done = false;
    const auto events = parse_chat_sse_payloads(wire, &saw_done);
    TEST_ASSERT(saw_done);
    TEST_ASSERT(!events.empty());

    int role_count = 0;
    std::string acc_reasoning;
    std::string acc_content;
    bool saw_tool_calls = false;
    bool saw_finish_details = false;
    int usage_reasoning_tokens = -1;
    for (const auto & ev : events) {
        if (ev.contains("choices") && !ev["choices"].empty()) {
            const auto & ch = ev["choices"][0];
            const auto & delta = ch["delta"];
            TEST_ASSERT(!delta.contains("reasoning"));
            if (delta.contains("role")) {
                TEST_ASSERT(delta["role"] == "assistant");
                role_count++;
            }
            if (delta.contains("reasoning_content")) {
                acc_reasoning += delta["reasoning_content"].get<std::string>();
            }
            if (delta.contains("content")) {
                acc_content += delta["content"].get<std::string>();
            }
            if (delta.contains("tool_calls")) {
                saw_tool_calls = true;
                TEST_ASSERT(delta["tool_calls"][0]["function"]["name"] == "write");
            }
            if (ch.contains("finish_reason") && !ch["finish_reason"].is_null()) {
                TEST_ASSERT(ch["finish_reason"] == "tool_calls");
                TEST_ASSERT(ch.contains("finish_details"));
                saw_finish_details = true;
                TEST_ASSERT(ch["finish_details"]["close_kind"] == "natural");
            }
        }
        if (ev.contains("usage")) {
            usage_reasoning_tokens = ev["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>();
        }
    }
    TEST_ASSERT(role_count == 1);
    TEST_ASSERT_MSG(acc_reasoning ==
                    "Step 1 plan with enough reasoning tokens to flush live before closing think.",
                    acc_reasoning);
    TEST_ASSERT_MSG(acc_content == "Checked text.\n", acc_content);
    TEST_ASSERT(saw_tool_calls);
    TEST_ASSERT(saw_finish_details);
    TEST_ASSERT(usage_reasoning_tokens > 0);
}

// Multi-pass tool_checks (empty-reply redraw, dropped-call retry, final check)
// continues streaming reasoning_content live across passes and releases only final checked output.
TEST_CASE(ServerUnitFixture, test_tool_checks_streaming_multipass_continues_live_reasoning) {
    ChatGoldenTokenizer tok("", kQwenControlTokens, kQwenUserDefinedTokens);
    Tokenizer & t = tok.tokenizer;

    const auto turn = [&](const std::string & text) {
        auto ids = t.encode(text);
        ids.push_back(t.eos_chat_id());
        return ids;
    };
    const json tools = {{{"type", "function"},
        {"function", {{"name", "write"},
                      {"parameters", {{"type", "object"},
                                      {"properties", {{"path", {{"type", "string"}}}}}}}}}}};

    const auto run_stream = [&](std::vector<std::vector<int32_t>> replies, const json & messages) {
        auto owner = std::make_unique<QueuedScriptedBackend>();
        owner->replies = std::move(replies);
        LuceEngine engine(std::move(owner));
        ServerConfig config;
        config.arch = "qwen35";
        config.max_ctx = 32768;
        config.prefix_cache_cap = 0;
        config.chat_codec = "qwen3.8";
        HttpServer server(engine, t, config);
        server.set_chat_format(chat_format_for_arch(config.arch));
        TEST_ASSERT(SchedulerTestHarness::start_worker(server));
        const json body = {
            {"model", "test"},
            {"max_tokens", 128},
            {"stream", true},
            {"tools", tools},
            {"messages", messages},
        };
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        TEST_ASSERT(SchedulerTestHarness::route_body(server, sockets[0], "/v1/chat/completions", body.dump()));
        close(sockets[0]);
        std::string wire;
        char buf[4096];
        for (ssize_t n; (n = read(sockets[1], buf, sizeof(buf))) > 0;) wire.append(buf, (size_t) n);
        close(sockets[1]);
        return wire;
    };

    const auto extract = [](const std::string & wire) {
        bool done = false;
        const auto events = parse_chat_sse_payloads(wire, &done);
        TEST_ASSERT(done);
        int roles = 0;
        std::string reasoning, content, finish_reason;
        json tool_calls = json::array();
        for (const auto & ev : events) {
            if (!ev.contains("choices") || ev["choices"].empty()) continue;
            const auto & ch = ev["choices"][0];
            const auto & d = ch["delta"];
            TEST_ASSERT(!d.contains("reasoning"));
            if (d.contains("role")) roles++;
            if (d.contains("reasoning_content")) reasoning += d["reasoning_content"].get<std::string>();
            if (d.contains("content")) content += d["content"].get<std::string>();
            if (d.contains("tool_calls")) {
                for (const auto & tc : d["tool_calls"]) tool_calls.push_back(tc);
            }
            if (ch.contains("finish_reason") && !ch["finish_reason"].is_null()) {
                finish_reason = ch["finish_reason"].get<std::string>();
            }
        }
        return std::make_tuple(roles, reasoning, content, tool_calls, finish_reason);
    };

    // Case A: empty-reply redraw -> pass 1 reasoning + "\n\n" + pass 2 reasoning + checked content.
    {
        const std::string wire = run_stream(
            {turn("Pass 1 thought."), turn("Pass 2 thought.</think>\n\nRedrawn answer.")},
            {{{"role", "user"}, {"content", "Write a.txt"}}});
        auto [roles, reasoning, content, calls, fr] = extract(wire);
        TEST_ASSERT(roles == 1);
        TEST_ASSERT_MSG(reasoning == "Pass 1 thought.\n\nPass 2 thought.", reasoning);
        TEST_ASSERT(content == "Redrawn answer.");
        TEST_ASSERT(calls.empty());
        TEST_ASSERT(fr == "stop");
    }

    // Case B: dropped-call retry -> pass 1 undeclared call dropped, pass 2 valid call kept.
    {
        const std::string wire = run_stream(
            {turn("Try 1.</think>\n<tool_call>\n<function=missing_tool>\n</function>\n</tool_call>"),
             turn("Try 2.</think>\n<tool_call>\n<function=write>\n<parameter=path>\nb.txt\n</parameter>\n</function>\n</tool_call>")},
            {{{"role", "user"}, {"content", "Write b.txt"}}});
        auto [roles, reasoning, content, calls, fr] = extract(wire);
        TEST_ASSERT(roles == 1);
        TEST_ASSERT_MSG(reasoning == "Try 1.\n\nTry 2.", reasoning);
        TEST_ASSERT(calls.size() == 1);
        TEST_ASSERT(calls[0]["function"]["name"] == "write");
        TEST_ASSERT(fr == "tool_calls");
    }

    // Case C: final check after tool result -> both passes stream reasoning, fresh tool call replaces draft.
    {
        const json msgs = json::array({
            {{"role", "user"}, {"content", "Write c.txt and d.txt."}},
            {{"role", "assistant"}, {"content", ""},
             {"tool_calls", json::array({{{"id", "c1"}, {"type", "function"},
                              {"function", {{"name", "write"}, {"arguments", "{\"path\":\"c.txt\"}"}}}}})}},
            {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "wrote c.txt"}},
        });
        const std::string wire = run_stream(
            {turn("Draft check.</think>\n\nFirst draft."),
             turn("Final check.</think>\n\n<tool_call>\n<function=write>\n<parameter=path>\nd.txt\n</parameter>\n</function>\n</tool_call>")},
            msgs);
        auto [roles, reasoning, content, calls, fr] = extract(wire);
        TEST_ASSERT(roles == 1);
        TEST_ASSERT_MSG(reasoning == "Draft check.\n\nFinal check.", reasoning);
        TEST_ASSERT(calls.size() == 1);
        TEST_ASSERT(calls[0]["function"]["name"] == "write");
        TEST_ASSERT(fr == "tool_calls");
    }
}

TEST_CASE(ServerUnitFixture, test_tool_checks_undeclared_tool_recovery_names_tool_retries_and_skips_final_check) {
    ChatGoldenTokenizer tok("", kQwenControlTokens, kQwenUserDefinedTokens);
    Tokenizer & t = tok.tokenizer;

    const auto turn = [&](const std::string & text) {
        auto ids = t.encode(text);
        ids.push_back(t.eos_chat_id());
        return ids;
    };
    const json tools = {{{"type", "function"},
        {"function", {{"name", "ipython"},
                      {"parameters", {{"type", "object"},
                                      {"properties", {{"code", {{"type", "string"}}}}}}}}}}};
    // Include prior tool history so needs_final_check() would fire on a final text/empty reply.
    const json history_msgs = json::array({
        {{"role", "user"}, {"content", "Run the batch and finish."}},
        {{"role", "assistant"}, {"content", ""},
         {"tool_calls", json::array({{{"id", "c1"}, {"type", "function"},
                          {"function", {{"name", "ipython"}, {"arguments", "{\"code\":\"1+1\"}"}}}}})}},
        {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "2"}},
    });

    const auto run_req = [&](std::vector<std::vector<int32_t>> replies,
                             std::vector<std::string> & decoded_prompts) {
        auto owner = std::make_unique<QueuedScriptedBackend>();
        QueuedScriptedBackend & backend = *owner;
        backend.replies = std::move(replies);
        LuceEngine engine(std::move(owner));
        ServerConfig config;
        config.arch = "qwen35";
        config.max_ctx = 32768;
        config.prefix_cache_cap = 0;
        config.chat_codec = "qwen4";
        HttpServer server(engine, t, config);
        server.set_chat_format(chat_format_for_arch(config.arch));
        TEST_ASSERT(SchedulerTestHarness::start_worker(server));
        const json body = {
            {"model", "test"},
            {"max_tokens", 128},
            {"stream", false},
            {"tools", tools},
            {"messages", history_msgs},
        };
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        TEST_ASSERT(SchedulerTestHarness::route_body(server, sockets[0], "/v1/chat/completions", body.dump()));
        close(sockets[0]);
        std::string wire;
        char buf[4096];
        for (ssize_t n; (n = read(sockets[1], buf, sizeof(buf))) > 0;) wire.append(buf, (size_t) n);
        close(sockets[1]);
        decoded_prompts.clear();
        for (const auto & p : backend.prompts) decoded_prompts.push_back(t.decode(p));
        const size_t at = wire.find("\r\n\r\n");
        return at == std::string::npos ? json() : json::parse(wire.substr(at + 4), nullptr, false);
    };

    // Case 1: Undeclared `rlm.end_turn` -> retry note names `rlm.end_turn` and `ipython` and recovers.
    {
        std::vector<std::string> prompts;
        const json resp = run_req({
            turn("Done.</think><tool_call>\n<function=rlm.end_turn>\n</function>\n</tool_call>"),
            turn("Use ipython.</think><tool_call>\n<function=ipython>\n<parameter=code>\nrlm.end_turn()\n</parameter>\n</function>\n</tool_call>"),
        }, prompts);
        TEST_ASSERT_MSG(prompts.size() == 2, resp.dump());
        TEST_ASSERT_MSG(prompts[1].find("tried to call rlm.end_turn") != std::string::npos, prompts[1]);
        TEST_ASSERT_MSG(prompts[1].find("ipython") != std::string::npos, prompts[1]);
        TEST_ASSERT_MSG(resp["choices"][0]["finish_reason"] == "tool_calls", resp.dump());
        TEST_ASSERT_MSG(resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "ipython", resp.dump());
    }

    // Case 2: Pass 1 and Retry 1 both drop calls -> Retry 2 updates the note and recovers.
    {
        std::vector<std::string> prompts;
        const json resp = run_req({
            turn("Try 1.</think><tool_call>\n<function=rlm.end_turn>\n</function>\n</tool_call>"),
            turn("Try 2.</think><tool_call>\n<function=rlm.finish>\n</function>\n</tool_call>"),
            turn("Try 3.</think><tool_call>\n<function=ipython>\n<parameter=code>\nprint('ok')\n</parameter>\n</function>\n</tool_call>"),
        }, prompts);
        TEST_ASSERT_MSG(prompts.size() == 3, resp.dump());
        TEST_ASSERT_MSG(prompts[1].find("rlm.end_turn") != std::string::npos, prompts[1]);
        TEST_ASSERT_MSG(prompts[2].find("rlm.finish") != std::string::npos, prompts[2]);
        TEST_ASSERT_MSG(resp["choices"][0]["finish_reason"] == "tool_calls", resp.dump());
        TEST_ASSERT_MSG(resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "ipython", resp.dump());
    }

    // Case 3: Retry 1 returns an empty reply -> rejected, Retry 2 recovers with valid call.
    {
        std::vector<std::string> prompts;
        const json resp = run_req({
            turn("Try 1.</think><tool_call>\n<function=rlm.end_turn>\n</function>\n</tool_call>"),
            turn("Just thinking without closing."),
            turn("Try 3.</think><tool_call>\n<function=ipython>\n<parameter=code>\nprint('recovered')\n</parameter>\n</function>\n</tool_call>"),
        }, prompts);
        TEST_ASSERT_MSG(prompts.size() == 3, resp.dump());
        TEST_ASSERT_MSG(resp["choices"][0]["finish_reason"] == "tool_calls", resp.dump());
        TEST_ASSERT_MSG(resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "ipython", resp.dump());
    }

    // Case 4: All dropped-call retries fail -> must NOT invoke kFinalNote on the suppressed empty reply.
    {
        std::vector<std::string> prompts;
        const json resp = run_req({
            turn("Try 1.</think><tool_call>\n<function=rlm.end_turn>\n</function>\n</tool_call>"),
            turn("Try 2.</think><tool_call>\n<function=rlm.end_turn>\n</function>\n</tool_call>"),
            turn("Try 3.</think><tool_call>\n<function=rlm.end_turn>\n</function>\n</tool_call>"),
            turn("Unexpected final check.</think>Should never run."),
        }, prompts);
        TEST_ASSERT_MSG(prompts.size() == 1 + tool_checks::kDroppedCallRetries,
                        "expected no kFinalNote pass; got " + std::to_string(prompts.size()));
        for (const auto & p : prompts) {
            TEST_ASSERT_MSG(p.find(tool_checks::kFinalNote) == std::string::npos, p);
        }
        TEST_ASSERT_MSG(tool_checks::empty_reply(resp), resp.dump());
    }
}

// Thinking-only / unclosed <think> turn hitting max_tokens under tool_checks.
TEST_CASE(ServerUnitFixture, test_tool_checks_streaming_thinking_only_unclosed_think) {
    ChatGoldenTokenizer tok("", kQwenControlTokens, kQwenUserDefinedTokens);
    Tokenizer & t = tok.tokenizer;
    auto owner = std::make_unique<QueuedScriptedBackend>();
    owner->replies = {t.encode("Still thinking without closing tag")};
    LuceEngine engine(std::move(owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 32768;
    config.prefix_cache_cap = 0;
    config.chat_codec = "qwen3.8";
    HttpServer server(engine, t, config);
    server.set_chat_format(chat_format_for_arch(config.arch));
    TEST_ASSERT(SchedulerTestHarness::start_worker(server));

    const json tools = {{{"type", "function"},
        {"function", {{"name", "write"},
                      {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}}};
    const json body = {
        {"model", "test"},
        {"max_tokens", 3},
        {"stream", true},
        {"reasoning_effort", "high"},
        {"tools", tools},
        {"messages", {{{"role", "user"}, {"content", "Think only"}}}},
    };
    int sockets[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    TEST_ASSERT(SchedulerTestHarness::route_body(server, sockets[0], "/v1/chat/completions", body.dump()));
    close(sockets[0]);
    std::string wire;
    char buf[4096];
    for (ssize_t n; (n = read(sockets[1], buf, sizeof(buf))) > 0;) wire.append(buf, (size_t) n);
    close(sockets[1]);

    bool done = false;
    const auto events = parse_chat_sse_payloads(wire, &done);
    TEST_ASSERT(done);
    int role_count = 0;
    std::string reasoning, content, fr, close_kind;
    for (const auto & ev : events) {
        if (!ev.contains("choices") || ev["choices"].empty()) continue;
        const auto & ch = ev["choices"][0];
        const auto & d = ch["delta"];
        TEST_ASSERT(!d.contains("reasoning"));
        if (d.contains("role")) role_count++;
        if (d.contains("reasoning_content")) reasoning += d["reasoning_content"].get<std::string>();
        if (d.contains("content")) content += d["content"].get<std::string>();
        if (ch.contains("finish_reason") && !ch["finish_reason"].is_null()) {
            fr = ch["finish_reason"].get<std::string>();
            if (ch.contains("finish_details")) {
                close_kind = ch["finish_details"].value("close_kind", "");
            }
        }
    }
    TEST_ASSERT(role_count == 1);
    TEST_ASSERT(!reasoning.empty());
    TEST_ASSERT(content.empty());
    TEST_ASSERT(fr == "length");
    TEST_ASSERT(close_kind == "open");
}

// Routed inner request returning RoutingAdmission::busy must write 0 bytes to outer fd.
TEST_CASE(ServerUnitFixture, test_tool_checks_streaming_routed_busy_writes_zero_bytes) {
    ChatGoldenTokenizer tok("", kQwenControlTokens, kQwenUserDefinedTokens);
    auto owner = std::make_unique<ScriptedReplyBackend>();
    LuceEngine engine(std::move(owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 32768;
    config.prefix_cache_cap = 0;
    config.chat_codec = "qwen3.8";
    HttpServer server(engine, tok.tokenizer, config);
    server.set_chat_format(chat_format_for_arch(config.arch));
    // Stopping server forces enqueue() to return RoutingAdmission::busy immediately.
    SchedulerTestHarness::stop(server);

    const json tools = {{{"type", "function"},
        {"function", {{"name", "write"},
                      {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}}};
    const json body = {
        {"model", "test"},
        {"max_tokens", 32},
        {"stream", true},
        {"tools", tools},
        {"messages", {{{"role", "user"}, {"content", "hi"}}}},
    };
    int sockets[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    RoutingAdmission admission = RoutingAdmission::handled;
    TEST_ASSERT(SchedulerTestHarness::handle_model_request_with_admission(
        server, sockets[0], "/v1/chat/completions", body, admission));
    close(sockets[0]);
    std::string wire;
    char buf[256];
    for (ssize_t n; (n = read(sockets[1], buf, sizeof(buf))) > 0;) wire.append(buf, (size_t) n);
    close(sockets[1]);

    TEST_ASSERT(admission == RoutingAdmission::busy);
    TEST_ASSERT_MSG(wire.empty(), wire);
}

// Non-streaming /v1/responses reasoning output item and output_tokens_details.
TEST_CASE(ServerUnitFixture, test_responses_non_streaming_reasoning_item) {
    const std::vector<ToolCall> calls = {{"call_1", "ls", R"({"path":"."})"}};
    const json with_reasoning = responses_output_items("msg_1", "Done.", calls, "Plan first.", "rs_fixed");
    TEST_ASSERT(with_reasoning.size() == 3);
    TEST_ASSERT(with_reasoning[0]["type"] == "reasoning");
    TEST_ASSERT(with_reasoning[0]["id"] == "rs_fixed");
    TEST_ASSERT(with_reasoning[0]["status"] == "completed");
    TEST_ASSERT(with_reasoning[0]["summary"].size() == 1);
    TEST_ASSERT(with_reasoning[0]["summary"][0]["type"] == "summary_text");
    TEST_ASSERT(with_reasoning[0]["summary"][0]["text"] == "Plan first.");
    TEST_ASSERT(with_reasoning[1]["type"] == "message");
    TEST_ASSERT(with_reasoning[2]["type"] == "function_call");

    const json without_reasoning = responses_output_items("msg_1", "Done.", calls);
    TEST_ASSERT(without_reasoning.size() == 2);
    TEST_ASSERT(without_reasoning[0]["type"] == "message");
    TEST_ASSERT(without_reasoning[1]["type"] == "function_call");

    ParsedRequest req;
    req.format = ApiFormat::RESPONSES;
    req.response_id = "resp_ns_reason";
    req.model = "test-model";
    req.prompt_tokens = {1, 2, 3};
    GenerateResult result;
    result.succeed();
    const GenTimings timings{};
    CompletionTokenCounts counts{7, 4, 3};
    auto em = make_emitter(ApiFormat::RESPONSES, responses_turn_tools(), /*started_in_thinking=*/true);
    em.emit_start();
    em.emit_token("Deep thought");
    em.emit_token("</think>");
    em.emit_token("Answer.");
    em.emit_finish(7, &timings, 100, true);
    const json body = build_non_streaming_response(req, result, 100, timings, counts, em);
    TEST_ASSERT(body["status"] == "completed");
    TEST_ASSERT(body["output"].size() == 2);
    TEST_ASSERT(body["output"][0]["type"] == "reasoning");
    TEST_ASSERT(body["output"][0]["summary"][0]["text"] == "Deep thought");
    TEST_ASSERT(body["output"][1]["type"] == "message");
    TEST_ASSERT(body["output"][1]["content"][0]["text"] == "Answer.");
    TEST_ASSERT(body["usage"]["output_tokens"] == 7);
    TEST_ASSERT(body["usage"]["output_tokens_details"]["reasoning_tokens"] == 4);
}

// Streaming /v1/responses reasoning lifecycle, ordering, <think> re-entry,
// stop-sequence REASONING flush, and response.completed.response.output alignment.
TEST_CASE(ServerUnitFixture, test_responses_streaming_reasoning_lifecycle_and_reentry) {
    {
        SseEmitter em(ApiFormat::RESPONSES, "resp_stream_r", "test-model", 10,
                      responses_turn_tools(), nullptr, {}, /*started_in_thinking=*/true);
        std::vector<std::string> live_raw = em.emit_start();
        for (const char * p : {
                 "Step A. ",
                 "Step B.",
                 "</think>",
                 "Answer.",
                 "<tool_call>\n<function=ls>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>"}) {
            auto c = em.emit_token(p);
            live_raw.insert(live_raw.end(), c.begin(), c.end());
        }
        const std::string live_str = concat(live_raw);
        TEST_ASSERT(live_str.find("response.reasoning_summary_part.added") != std::string::npos);
        TEST_ASSERT(live_str.find("response.reasoning_summary_text.delta") != std::string::npos);
        TEST_ASSERT(live_str.find("Step A.") != std::string::npos);

        auto fin_raw = em.emit_finish(15);
        std::vector<std::string> all_raw = live_raw;
        all_raw.insert(all_raw.end(), fin_raw.begin(), fin_raw.end());
        const auto events = parse_named_sse_events(concat(all_raw));

        int expected_seq = 0;
        std::string streamed_reasoning;
        std::vector<std::pair<int, std::string>> added_items;
        std::vector<std::pair<int, std::string>> done_items;
        for (const auto & [et, d] : events) {
            TEST_ASSERT(d.contains("sequence_number"));
            TEST_ASSERT(d["sequence_number"].get<int>() == expected_seq++);
            if (et == "response.reasoning_summary_text.delta") {
                TEST_ASSERT(d["output_index"] == 0);
                streamed_reasoning += d["delta"].get<std::string>();
            } else if (et == "response.output_item.added") {
                added_items.emplace_back(d["output_index"].get<int>(), d["item"]["type"].get<std::string>());
            } else if (et == "response.output_item.done") {
                done_items.emplace_back(d["output_index"].get<int>(), d["item"]["type"].get<std::string>());
            }
        }
        TEST_ASSERT(streamed_reasoning == "Step A. Step B.");
        TEST_ASSERT((added_items == std::vector<std::pair<int, std::string>>{
            {0, "reasoning"}, {1, "message"}, {2, "function_call"}}));
        TEST_ASSERT((done_items == added_items));
        const json & completed_out = events.back().second["response"]["output"];
        TEST_ASSERT(completed_out.size() == 3);
        TEST_ASSERT(completed_out[0]["type"] == "reasoning");
        TEST_ASSERT(completed_out[0]["summary"][0]["text"] == "Step A. Step B.");
        TEST_ASSERT(completed_out[1]["type"] == "message");
        TEST_ASSERT(completed_out[1]["content"][0]["text"] == "Answer.");
        TEST_ASSERT(completed_out[2]["type"] == "function_call");
    }

    // <think> re-entry after content: message(0) -> reasoning(1) -> fresh message(2).
    {
        auto em = make_emitter(ApiFormat::RESPONSES);
        std::vector<std::string> raw = em.emit_start();
        for (const char * p : {"First.", "<think>Re-thought</think>", "Second."}) {
            auto c = em.emit_token(p);
            raw.insert(raw.end(), c.begin(), c.end());
        }
        auto fin = em.emit_finish(8);
        raw.insert(raw.end(), fin.begin(), fin.end());
        const auto events = parse_named_sse_events(concat(raw));
        const json & out = events.back().second["response"]["output"];
        TEST_ASSERT(out.size() == 3);
        TEST_ASSERT(out[0]["type"] == "message");
        TEST_ASSERT(out[0]["content"][0]["text"] == "First.");
        TEST_ASSERT(out[1]["type"] == "reasoning");
        TEST_ASSERT(out[1]["summary"][0]["text"] == "Re-thought");
        TEST_ASSERT(out[2]["type"] == "message");
        TEST_ASSERT(out[2]["content"][0]["text"] == "Second.");
        TEST_ASSERT(out[0]["id"] != out[2]["id"]);
    }

    // Stop sequence hit inside REASONING mode on ApiFormat::RESPONSES.
    {
        SseEmitter em(ApiFormat::RESPONSES, "resp_stop_r", "test-model", 10,
                      json::array(), nullptr, {"HALT"}, /*started_in_thinking=*/true);
        std::vector<std::string> raw = em.emit_start();
        auto c1 = em.emit_token("Thinking before HALT and after");
        raw.insert(raw.end(), c1.begin(), c1.end());
        TEST_ASSERT(em.stop_hit());
        auto fin = em.emit_finish(5);
        raw.insert(raw.end(), fin.begin(), fin.end());
        const auto events = parse_named_sse_events(concat(raw));
        const json & out = events.back().second["response"]["output"];
        TEST_ASSERT(out.size() == 2);
        TEST_ASSERT(out[0]["type"] == "reasoning");
        TEST_ASSERT(out[0]["summary"][0]["text"] == "Thinking before ");
        TEST_ASSERT(out[1]["type"] == "message");
    }
}

// Multi-turn replay via normalize_chat_messages attaches non-empty reasoning items
// while still skipping empty reasoning items.
TEST_CASE(ServerUnitFixture, test_normalize_responses_replays_non_empty_reasoning_and_skips_empty) {
    ToolMemory memory;
    const json input = json::array({
        {{"type", "message"}, {"role", "user"}, {"content", "go"}},
        {{"type", "reasoning"}, {"id", "rs_0"}, {"summary", json::array({
            {{"type", "summary_text"}, {"text", "Inspect directory first."}}})}},
        {{"type", "message"}, {"role", "assistant"}, {"content", "Listing."}},
        {{"type", "function_call"}, {"call_id", "call_1"}, {"name", "ls"}, {"arguments", R"({"path":"."})"}},
        {{"type", "function_call_output"}, {"call_id", "call_1"}, {"output", "ok"}},
        {{"type", "reasoning"}, {"id", "rs_empty"}, {"summary", json::array()}},
        {{"type", "message"}, {"role", "user"}, {"content", "next"}},
    });
    const auto chat = normalize_chat_messages(input, ApiFormat::RESPONSES, memory);
    TEST_ASSERT(chat.size() == 4);
    TEST_ASSERT(chat[0].role == "user");
    TEST_ASSERT(chat[1].role == "assistant");
    TEST_ASSERT(chat[1].reasoning_sent);
    TEST_ASSERT(chat[1].reasoning_content == "Inspect directory first.");
    TEST_ASSERT(chat[1].content == "Listing.");
    TEST_ASSERT(chat[1].tool_calls.size() == 1);
    TEST_ASSERT(chat[2].role == "tool");
    TEST_ASSERT(chat[3].role == "user" && chat[3].content == "next");
}

// Exact streaming vs non-streaming parity for finish_details and reasoning_tokens
// across /v1/chat/completions, /v1/responses, and /v1/messages.
TEST_CASE(ServerUnitFixture, test_streaming_vs_non_streaming_metadata_parity) {
    const std::string tok_path = write_thinking_tool_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(tok_path.c_str()));
    unlink(tok_path.c_str());

    const int32_t eos = tokenizer.eos_chat_id();
    const std::vector<int32_t> natural_tokens = [&] {
        auto ids = tokenizer.encode("<think>step 1 step 2</think>\n\nDone.");
        ids.push_back(eos);
        return ids;
    }();
    const std::vector<int32_t> open_tokens = tokenizer.encode("<think>unclosed thought");

    struct ParityCase {
        std::vector<int32_t> tokens;
        int cap;
        bool opt_in;
        bool budget_forced;
        bool degenerate;
    };
    const std::vector<ParityCase> cases = {
        {natural_tokens, 100, true,  false, false},
        {natural_tokens, 100, false, false, false},
        {open_tokens,    100, true,  false, false},
        {open_tokens,    100, true,  true,  false},
        {open_tokens,    100, true,  false, true},
    };

    for (const auto fmt : {ApiFormat::OPENAI_CHAT, ApiFormat::RESPONSES, ApiFormat::ANTHROPIC}) {
        for (const auto & c : cases) {
            const GenTimings timings{0.01, 0.02, false, 0, 10, 10, false};

            // Non-streaming path via feed_non_streaming_tokens + build_non_streaming_response.
            ParsedRequest ns_req;
            ns_req.format = fmt;
            ns_req.response_id = "parity_id";
            ns_req.model = "test-model";
            ns_req.prompt_tokens = {1, 2, 3, 4};
            ns_req.thinking_opt_in = c.opt_in;
            GenerateResult ns_res;
            ns_res.succeed();
            ns_res.tokens = c.tokens;
            ns_res.budget_forced_close = c.budget_forced;
            ns_res.degenerate_decode_close = c.degenerate;

            SseEmitter ns_em(fmt, ns_req.response_id, ns_req.model, 4, json::array(), nullptr);
            const CompletionTokenCounts ns_counts = feed_non_streaming_tokens(
                ns_res.tokens, tokenizer, ns_em, c.cap, /*ignore_eos=*/false);
            const json ns_body = build_non_streaming_response(
                ns_req, ns_res, c.cap, timings, ns_counts, ns_em, &tokenizer);

            // Streaming path via classify_generated_token + emit_token (including empty pieces).
            SseEmitter st_em(fmt, ns_req.response_id, ns_req.model, 4, json::array(), nullptr);
            st_em.set_thinking_opt_in(c.opt_in);
            std::vector<std::string> raw = st_em.emit_start();
            int gen_count = 0;
            bool ended_on_eos = false;
            for (const int32_t id : c.tokens) {
                std::string piece;
                const TokenDelivery delivery = classify_generated_token(tokenizer, st_em, id, piece);
                if (delivery == TokenDelivery::kSkip) {
                    ended_on_eos = true;
                    break;
                }
                gen_count++;
                auto ev = st_em.emit_token(piece, delivery == TokenDelivery::kThinkTag);
                raw.insert(raw.end(), ev.begin(), ev.end());
            }
            // Also verify empty-text emit_token keeps token count parity.
            auto fin = st_em.emit_finish((int) c.tokens.size(), &timings, c.cap, ended_on_eos,
                                         c.degenerate, c.budget_forced);
            raw.insert(raw.end(), fin.begin(), fin.end());
            const std::string wire = concat(raw);

            if (fmt == ApiFormat::OPENAI_CHAT) {
                const auto events = parse_chat_sse_payloads(wire);
                json st_fd, st_usage;
                for (const auto & ev : events) {
                    if (ev.contains("choices") && !ev["choices"].empty() &&
                        ev["choices"][0].contains("finish_details")) {
                        st_fd = ev["choices"][0]["finish_details"];
                    }
                    if (ev.contains("usage")) st_usage = ev["usage"];
                }
                TEST_ASSERT(st_usage["completion_tokens_details"]["reasoning_tokens"] ==
                            ns_body["usage"]["completion_tokens_details"]["reasoning_tokens"]);
                if (c.opt_in) {
                    TEST_ASSERT(st_fd == ns_body["choices"][0]["finish_details"]);
                    if (c.degenerate) TEST_ASSERT(st_fd["degenerate_decode"] == true);
                } else {
                    TEST_ASSERT(st_fd.is_null());
                    TEST_ASSERT(!ns_body["choices"][0].contains("finish_details"));
                }
            } else if (fmt == ApiFormat::RESPONSES) {
                const auto events = parse_named_sse_events(wire);
                const json & st_resp = events.back().second["response"];
                TEST_ASSERT(st_resp["usage"]["output_tokens_details"]["reasoning_tokens"] ==
                            ns_body["usage"]["output_tokens_details"]["reasoning_tokens"]);
            } else {
                const auto events = parse_named_sse_events(wire);
                json st_fd;
                for (const auto & [et, d] : events) {
                    if (et == "message_delta" && d.contains("finish_details")) {
                        st_fd = d["finish_details"];
                    }
                }
                if (c.opt_in) {
                    TEST_ASSERT(st_fd == ns_body["finish_details"]);
                    if (c.degenerate) TEST_ASSERT(st_fd["degenerate_decode"] == true);
                } else {
                    TEST_ASSERT(st_fd.is_null());
                    TEST_ASSERT(!ns_body.contains("finish_details"));
                }
            }
        }
    }

    // Empty-text token parity + unconditional reasoning_tokens without timings.
    for (const auto fmt : {ApiFormat::OPENAI_CHAT, ApiFormat::RESPONSES}) {
        auto em = make_emitter(fmt, json::array(), /*started_in_thinking=*/true);
        em.emit_start();
        (void) em.emit_token("", false);
        (void) em.emit_token("thought", false);
        (void) em.emit_token("</think>", true);
        (void) em.emit_token("answer", false);
        const std::string wire = concat(em.emit_finish(4, /*timings=*/nullptr));
        const char * key = fmt == ApiFormat::OPENAI_CHAT
            ? "\"completion_tokens_details\":{\"reasoning_tokens\":3}"
            : "\"output_tokens_details\":{\"reasoning_tokens\":3}";
        TEST_ASSERT_MSG(wire.find(key) != std::string::npos, wire);
    }
}

// Incremental tool-call argument streaming across OPENAI_CHAT, ANTHROPIC, RESPONSES
// for Qwen XML, DeepSeek DSML, Laguna, Inkling 2 (including zero-arg), multi-call, and typed params.
TEST_CASE(ServerUnitFixture, test_emitter_incremental_tool_args_qwen_dsml_laguna_inkling) {
    const json tools = json::array({
        {{"type", "function"}, {"function", {
            {"name", "edit_file"},
            {"parameters", {{"type", "object"}, {"properties", {
                {"path", {{"type", "string"}}},
                {"count", {{"type", "integer"}}},
                {"dry_run", {{"type", "boolean"}}},
            }}}}}}},
        {{"type", "function"}, {"function", {
            {"name", "ping"},
            {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}},
    });

    auto collect_streamed = [&](ApiFormat fmt, const std::vector<std::string> & pieces,
                                bool use_inkling = false, bool split_chars = false) {
        SseEmitter em(fmt, "req_inc", "test-model", 10, tools, nullptr);
        std::vector<std::string> tok_chunks = em.emit_start();
        auto feed = [&](const std::string & s) {
            if (use_inkling) {
                std::string out_text;
                const int act = em.consume_inkling_protocol_token(s, s, out_text);
                if (act == 1) return;
                if (act == 0) out_text = s;
                auto c = em.emit_token(out_text, act == 3);
                tok_chunks.insert(tok_chunks.end(), c.begin(), c.end());
            } else {
                auto c = em.emit_token(s);
                tok_chunks.insert(tok_chunks.end(), c.begin(), c.end());
            }
        };
        for (const auto & p : pieces) {
            if (split_chars && !use_inkling) {
                for (size_t i = 0; i < p.size(); i += 3) feed(p.substr(i, 3));
            } else {
                feed(p);
            }
        }
        const std::string before_finish = concat(tok_chunks);
        const std::string finish_str = concat(em.emit_finish(20));

        std::map<int, std::string> streamed_args;
        if (fmt == ApiFormat::OPENAI_CHAT) {
            for (const auto & ev : parse_chat_sse_payloads(before_finish)) {
                if (!ev.contains("choices") || ev["choices"].empty()) continue;
                const auto & d = ev["choices"][0]["delta"];
                if (d.contains("tool_calls")) {
                    for (const auto & tc : d["tool_calls"]) {
                        streamed_args[tc.value("index", 0)] += tc["function"].value("arguments", "");
                    }
                }
            }
        } else if (fmt == ApiFormat::ANTHROPIC) {
            int cur_tool = -1;
            std::map<int, int> block_to_tool;
            for (const auto & [et, d] : parse_named_sse_events(before_finish)) {
                if (et == "content_block_start" && d["content_block"]["type"] == "tool_use") {
                    block_to_tool[d["index"].get<int>()] = ++cur_tool;
                } else if (et == "content_block_delta" && d["delta"]["type"] == "input_json_delta") {
                    streamed_args[block_to_tool[d["index"].get<int>()]] += d["delta"]["partial_json"].get<std::string>();
                }
            }
        } else {
            int cur_tool = -1;
            std::map<int, int> out_to_tool;
            for (const auto & [et, d] : parse_named_sse_events(before_finish)) {
                if (et == "response.output_item.added" && d["item"]["type"] == "function_call") {
                    out_to_tool[d["output_index"].get<int>()] = ++cur_tool;
                } else if (et == "response.function_call_arguments.delta") {
                    streamed_args[out_to_tool[d["output_index"].get<int>()]] += d["delta"].get<std::string>();
                }
            }
        }
        return std::make_tuple(em.tool_calls(), streamed_args, before_finish, finish_str);
    };

    // 1. Qwen XML (multi-call + typed params + string escaping) across all 3 formats.
    // Feed <function=NAME> in one piece and split parameter keys/values across 3-byte chunks.
    const std::vector<std::string> qwen_pieces = {
        "<tool_call>\n<function=edit_file>\n",
        "<pa", "ram", "ete", "r=p", "ath", ">\ns", "rc/", "\"ma", "in\"", ".cp", "p\n<", "/pa", "ram", "ete", "r>\n",
        "<pa", "ram", "ete", "r=c", "oun", "t>\n", "42\n", "</p", "ara", "met", "er>", "\n<p", "ara", "met", "er=", "dry", "_ru", "n>\n", "tru", "e\n<", "/pa", "ram", "ete", "r>\n",
        "</f", "unc", "tio", "n>\n", "</t", "ool", "_ca", "ll>", "\n<t", "ool", "_ca", "ll>", "\n<function=ping>\n",
        "</f", "unc", "tio", "n>\n", "</t", "ool", "_ca", "ll>", "\nTr", "ail", "ing", " pr", "ose", "."
    };
    for (const auto fmt : {ApiFormat::OPENAI_CHAT, ApiFormat::ANTHROPIC, ApiFormat::RESPONSES}) {
        auto [calls, streamed, before_fin, fin] = collect_streamed(fmt, qwen_pieces, false, false);
        TEST_ASSERT(calls.size() == 2);
        TEST_ASSERT_MSG(streamed.size() == 2,
                        "fmt=" + std::to_string((int)fmt) + " calls=" + std::to_string(calls.size()) +
                        " streamed=" + std::to_string(streamed.size()) + " before_fin=" + before_fin);
        TEST_ASSERT_MSG(streamed[0] == calls[0].arguments,
                        "fmt=" + std::to_string((int)fmt) + " streamed=" + streamed[0] +
                        " args=" + calls[0].arguments + " before_fin=" + before_fin);
        TEST_ASSERT(streamed[1] == calls[1].arguments);
        const json a0 = json::parse(calls[0].arguments);
        TEST_ASSERT(a0["path"] == "src/\"main\".cpp");
        TEST_ASSERT(a0["count"] == 42);
        TEST_ASSERT(a0["dry_run"] == true);
        TEST_ASSERT(json::parse(calls[1].arguments) == json::object());
        (void) before_fin;
        (void) fin;
    }

    // 2. DeepSeek DSML (string="true" and string="false").
    // Feed DSML openers intact across the space boundary (see dsml_space_boundary reproducer)
    // and split parameter keys/values into small chunks.
    const std::vector<std::string> dsml_pieces = {
        "<｜DSML｜ calls>\n", "<｜DSML｜ invoke ", "name=\"edit_file\">\n",
        "<｜DSML｜ parameter ", "name=\"path\" ", "string=\"true\">", "a/b", ".txt", "</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter ", "name=\"count\" ", "string=\"false\">", "7", "</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n", "</｜DSML｜ calls>"
    };
    for (const auto fmt : {ApiFormat::OPENAI_CHAT, ApiFormat::ANTHROPIC, ApiFormat::RESPONSES}) {
        auto [calls, streamed, before_fin, fin] = collect_streamed(fmt, dsml_pieces, false, false);
        TEST_ASSERT(calls.size() == 1);
        TEST_ASSERT_MSG(streamed[0] == calls[0].arguments,
                        "fmt=" + std::to_string((int)fmt) + " streamed=" + streamed[0] +
                        " args=" + calls[0].arguments + " before_fin=" + before_fin);
        const json a0 = json::parse(calls[0].arguments);
        TEST_ASSERT(a0["path"] == "a/b.txt");
        TEST_ASSERT(a0["count"] == 7);
        (void) before_fin;
        (void) fin;
    }

    // 3. Laguna / Bailing (trimmed leading/trailing arg_value whitespace).
    const std::string laguna =
        "<tool_call>edit_file<arg_key>path</arg_key><arg_value>  trim.txt  </arg_value>"
        "<arg_key>count</arg_key><arg_value> 9 </arg_value></tool_call>";
    for (const auto fmt : {ApiFormat::OPENAI_CHAT, ApiFormat::ANTHROPIC, ApiFormat::RESPONSES}) {
        auto [calls, streamed, before_fin, fin] = collect_streamed(fmt, {laguna}, false, true);
        TEST_ASSERT(calls.size() == 1);
        TEST_ASSERT_MSG(streamed[0] == calls[0].arguments,
                        "fmt=" + std::to_string((int)fmt) + " streamed=" + streamed[0] +
                        " args=" + calls[0].arguments + " before_fin=" + before_fin);
        const json a0 = json::parse(calls[0].arguments);
        TEST_ASSERT(a0["path"] == "trim.txt");
        TEST_ASSERT(a0["count"] == 9);
        (void) before_fin;
        (void) fin;
    }

    // 4. Inkling 2 JSON (normal args and zero-arg {"name":"ping"}).
    for (const auto fmt : {ApiFormat::OPENAI_CHAT, ApiFormat::ANTHROPIC, ApiFormat::RESPONSES}) {
        auto [calls, streamed, before_fin, fin] = collect_streamed(
            fmt,
            {"<|content_invoke_tool_json|>", "{\"name\":\"edit_file\",", "\"args\":{\"path\":", "\"ink.txt\",", "\"count\":3}}", "<|end_message|>"},
            /*use_inkling=*/true);
        TEST_ASSERT(calls.size() == 1);
        TEST_ASSERT_MSG(streamed[0] == calls[0].arguments,
                        "fmt=" + std::to_string((int)fmt) + " streamed=" + streamed[0] +
                        " args=" + calls[0].arguments + " before_fin=" + before_fin);
        TEST_ASSERT(json::parse(calls[0].arguments) == json({{"path", "ink.txt"}, {"count", 3}}));
        (void) before_fin;
        (void) fin;

        auto [zcalls, zstreamed, zb, zf] = collect_streamed(
            fmt,
            {"<|content_invoke_tool_json|>", "{\"name\":\"ping\"}", "<|end_message|>"},
            /*use_inkling=*/true);
        TEST_ASSERT(zcalls.size() == 1);
        TEST_ASSERT(zstreamed[0] == "{}");
        TEST_ASSERT(zcalls[0].arguments == "{}");
        (void) zb;
        (void) zf;
    }
}

// Safety fallbacks: tool_choice="none", tool_from_reasoning_, undeclared tools,
// QuotedCall containing <function=, and cut-off call after header opened.
TEST_CASE(ServerUnitFixture, test_emitter_incremental_tool_safety_fallbacks) {
    const json tools = weather_tools();

    // 1. tool_choice "none": never emit tool calls on wire.
    {
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_none", "test-model", 10,
                      tools, nullptr, {}, false, /*tool_calls_allowed=*/false);
        auto out = em.emit_start();
        auto c = em.emit_token("<tool_call>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>");
        auto f = em.emit_finish(10);
        out.insert(out.end(), c.begin(), c.end());
        out.insert(out.end(), f.begin(), f.end());
        TEST_ASSERT(em.tool_calls().empty());
        TEST_ASSERT(concat(out).find("\"tool_calls\"") == std::string::npos);
    }

    // 2. Quoted <tool_call> inside <think> before </think> (tool_from_reasoning_).
    {
        auto em = make_emitter(ApiFormat::OPENAI_CHAT, tools, /*started_in_thinking=*/true);
        auto s = em.emit_start();
        auto t1 = em.emit_token("I could call <tool_call><function=terminal><parameter=command>ls</parameter></function></tool_call>");
        // Nothing tool-related emitted while still inside thinking.
        TEST_ASSERT(concat(t1).find("\"tool_calls\"") == std::string::npos);
        auto t2 = em.emit_token("</think>Plain answer.");
        auto f = em.emit_finish(10);
        const std::string all = concat(s) + concat(t1) + concat(t2) + concat(f);
        TEST_ASSERT(all.find("Plain answer.") != std::string::npos);
    }

    // 3. Undeclared tool name: dropped, not streamed, dropped_tool_call() == true.
    {
        auto em = make_emitter(ApiFormat::OPENAI_CHAT, tools);
        auto s = em.emit_start();
        auto t = em.emit_token("<tool_call>\n<function=undeclared_fn>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>");
        auto f = em.emit_finish(10);
        TEST_ASSERT(em.tool_calls().empty());
        TEST_ASSERT(em.dropped_tool_call());
        TEST_ASSERT((concat(s) + concat(t) + concat(f)).find("undeclared_fn") == std::string::npos);
    }

    // 4. QuotedCall (balanced): <parameter=command> containing <function=fake></function>.
    {
        auto em = make_emitter(ApiFormat::OPENAI_CHAT, tools);
        em.emit_start();
        auto t = em.emit_token(
            "<tool_call>\n<function=terminal>\n<parameter=command>\necho \"<function=fake></function>\"\n"
            "</parameter>\n</function>\n</tool_call>");
        auto f = em.emit_finish(12);
        TEST_ASSERT(em.tool_calls().size() == 1);
        TEST_ASSERT(em.tool_calls()[0].name == "terminal");
        TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["command"] ==
                    "echo \"<function=fake></function>\"");
        (void) t;
        (void) f;
    }

    // 5. Cut-off call on RESPONSES after header opened -> incomplete item + dropped_tool_call().
    {
        auto em = make_emitter(ApiFormat::RESPONSES, tools);
        std::vector<std::string> raw = em.emit_start();
        auto t = em.emit_token("<tool_call>\n<function=terminal>\n<parameter=command>\necho hi");
        raw.insert(raw.end(), t.begin(), t.end());
        auto f = em.emit_finish(/*completion_tokens=*/10, nullptr, /*generation_cap=*/10);
        raw.insert(raw.end(), f.begin(), f.end());
        TEST_ASSERT(em.tool_calls().empty());
        TEST_ASSERT(em.dropped_tool_call());
        const auto events = parse_named_sse_events(concat(raw));
        TEST_ASSERT(events.back().first == "response.incomplete");
        const json & resp = events.back().second["response"];
        TEST_ASSERT(resp["incomplete_details"]["reason"] == "max_output_tokens");
        TEST_ASSERT(resp["output"].size() == 2);
        TEST_ASSERT(resp["output"][0]["type"] == "message");
        TEST_ASSERT(resp["output"][1]["type"] == "function_call");
        TEST_ASSERT(resp["output"][1]["status"] == "incomplete");
    }
}

// Qwen <tool_call><function=NAME> split across tokens must stream
// arguments incrementally rather than re-entering wrapped HEADER and falling back to TOOL_BUFFER.
TEST_CASE(ServerUnitFixture, test_emitter_incremental_tool_split_qwen_function_header) {
    const json tools = weather_tools();
    SseEmitter em(ApiFormat::OPENAI_CHAT, "req_split_hdr", "test-model", 10, tools, nullptr);
    (void) em.emit_start();
    std::string before_fin;
    for (const char * p : {
             "<tool_call>\n", "<function=ter", "minal>\n",
             "<parameter=command>\n", "echo hi\n", "</parameter>\n",
             "</function>\n</tool_call>"}) {
        before_fin += concat(em.emit_token(p));
    }
    TEST_ASSERT_MSG(before_fin.find("echo hi") != std::string::npos, before_fin);
    (void) em.emit_finish(12);
    TEST_ASSERT(em.tool_calls().size() == 1);
}

// Batched Qwen calls where </tool_call> is omitted between </function> and the
// next <tool_call> must still terminate call 1 cleanly and stream both calls.
TEST_CASE(ServerUnitFixture, test_emitter_incremental_qwen_missing_tool_call_close_between_batched_calls) {
    const json tools = weather_tools();
    SseEmitter em(ApiFormat::OPENAI_CHAT, "req_qwen_missing_close", "test-model", 10, tools, nullptr);
    (void) em.emit_start();
    for (const char * p : {
             "<tool_call>\n<function=terminal>\n<parameter=command>\necho first\n</parameter>\n</function>\n",
             "<tool", "_call>\n<function=terminal>\n<parameter=command>\necho second\n</parameter>\n</function>\n</tool_call>"}) {
        (void) em.emit_token(p);
    }
    (void) em.emit_finish(24);
    TEST_ASSERT_MSG(em.tool_calls().size() == 2, std::to_string(em.tool_calls().size()));
    if (em.tool_calls().size() == 2) {
        TEST_ASSERT(em.tool_calls()[0].name == "terminal");
        TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["command"] == "echo first");
        TEST_ASSERT(em.tool_calls()[1].name == "terminal");
        TEST_ASSERT(json::parse(em.tool_calls()[1].arguments)["command"] == "echo second");
    }
}

// With token-boundary thinking (Qwen4), an unclosed tool tag quoted inside
// <think> must not hide the real </think> boundary token from emit_finish().
TEST_CASE(ServerUnitFixture, test_emitter_think_close_token_recovers_after_unclosed_tool_tag_in_reasoning) {
    const auto codec = make_chat_codec("qwen4");
    TEST_ASSERT(codec != nullptr);
    const json tools = json::array({
        {{"type", "function"},
         {"function", {{"name", "ipython"},
                       {"parameters", {{"type", "object"},
                                       {"properties", {{"code", {{"type", "string"}}}}}}}}}}
    });

    // 1. Unclosed <tool_call> in thinking + real </think> token + plain answer.
    {
        StderrCapture capture;
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_unclosed_think_prose", "luceqwen4-35b-fast",
                      10, tools, nullptr, {}, /*started_in_thinking=*/true);
        em.set_chat_codec(codec.get());
        em.set_think_tags_are_tokens(true);
        (void) em.emit_start();
        (void) em.emit_token("I should not emit <tool_call> here, even with literal ");
        (void) em.emit_token("</think>");  // literal text, NOT boundary token
        (void) em.emit_token(" in my thought.");
        (void) em.emit_token("</think>", /*think_tag=*/true);
        (void) em.emit_token("Final answer after thinking.");
        (void) em.emit_finish(5);
        const std::string log = capture.str();
        TEST_ASSERT(em.tool_calls().empty());
        TEST_ASSERT(!em.dropped_tool_call());
        TEST_ASSERT_MSG(em.reasoning_text() ==
            "I should not emit <tool_call> here, even with literal </think> in my thought.",
            em.reasoning_text());
        TEST_ASSERT_MSG(em.accumulated_text() == "Final answer after thinking.",
                        em.accumulated_text());
        TEST_ASSERT(em.first_content_token_index() == 4);
        TEST_ASSERT(em.reasoning_token_count() == 4);
        TEST_ASSERT(em.content_token_count() == 1);
        TEST_ASSERT_MSG(log.find("tool_call parse failed") == std::string::npos, log);
    }

    // 2. Unclosed <function=ipython> in thinking + real </think> token + real Qwen4 call ->
    //    must parse cleanly via codec with no heuristic fallback and no duplicate tool calls.
    {
        StderrCapture capture;
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_unclosed_think_call", "luceqwen4-35b-fast",
                      10, tools, nullptr, {}, /*started_in_thinking=*/true);
        em.set_chat_codec(codec.get());
        em.set_think_tags_are_tokens(true);
        (void) em.emit_start();
        (void) em.emit_token("Let me invoke <function=ipython> next.");
        (void) em.emit_token("</think>", /*think_tag=*/true);
        (void) em.emit_token("\n<tool_call>\n<function=ipython>\n<parameter=code>\nprint(42)\n</parameter>\n</function>\n</tool_call>");
        (void) em.emit_finish(3);
        const std::string log = capture.str();
        TEST_ASSERT_MSG(em.tool_calls().size() == 1, std::to_string(em.tool_calls().size()));
        TEST_ASSERT(em.tool_calls()[0].name == "ipython");
        TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["code"] == "print(42)");
        TEST_ASSERT_MSG(em.reasoning_text() == "Let me invoke <function=ipython> next.",
                        em.reasoning_text());
        TEST_ASSERT(em.accumulated_text().empty());
        TEST_ASSERT_MSG(log.find("not in the qwen4/1 template's format") == std::string::npos, log);
    }

    // 3. Complete drafted call in thinking followed by real </think> and nothing else still executes.
    {
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_drafted_only", "luceqwen4-35b-fast",
                      10, tools, nullptr, {}, /*started_in_thinking=*/true);
        em.set_chat_codec(codec.get());
        em.set_think_tags_are_tokens(true);
        (void) em.emit_start();
        (void) em.emit_token("Drafting <tool_call>\n<function=ipython>\n<parameter=code>\n1+1\n</parameter>\n</function>\n</tool_call>");
        (void) em.emit_token("</think>", /*think_tag=*/true);
        (void) em.emit_finish(2);
        TEST_ASSERT_MSG(em.tool_calls().size() == 1, std::to_string(em.tool_calls().size()));
        TEST_ASSERT(em.tool_calls()[0].name == "ipython");
        TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["code"] == "1+1");
    }
}

// DeepSeek DSML token ending right after "<｜DSML｜ " must set
// prefix_wait=true in match_dsml_prefix() rather than falling back to TOOL_BUFFER.
TEST_CASE(ServerUnitFixture, test_emitter_incremental_tool_dsml_space_boundary) {
    const json tools = weather_tools();
    SseEmitter em(ApiFormat::OPENAI_CHAT, "req_dsml_sp", "test-model", 10, tools, nullptr);
    (void) em.emit_start();
    std::string before_fin;
    for (const char * p : {
             "<｜DSML｜ ", "calls>\n",
             "<｜DSML｜ ", "invoke name=\"terminal\">\n",
             "<｜DSML｜ parameter name=\"command\" string=\"true\">echo hi</｜DSML｜ parameter>\n",
             "</｜DSML｜ invoke>\n</｜DSML｜ calls>"}) {
        before_fin += concat(em.emit_token(p));
    }
    TEST_ASSERT_MSG(before_fin.find("echo hi") != std::string::npos, before_fin);
    (void) em.emit_finish(12);
    TEST_ASSERT(em.tool_calls().size() == 1);
}

// Unclosed <function= inside a string parameter value (e.g., echo "<function=fake>")
// must parse cleanly like parse_tool_calls() rather than leaving inc_quote_depth_ > 0 and dropping the call.
TEST_CASE(ServerUnitFixture, test_emitter_incremental_tool_quoted_unclosed_function_tag) {
    const json tools = weather_tools();
    const std::string xml =
        "<tool_call>\n<function=terminal>\n<parameter=command>\necho \"<function=fake>\"\n"
        "</parameter>\n</function>\n</tool_call>";
    const auto parsed = parse_tool_calls(xml, tools);
    TEST_ASSERT(parsed.tool_calls.size() == 1);
    TEST_ASSERT(json::parse(parsed.tool_calls[0].arguments)["command"] == "echo \"<function=fake>\"");

    auto em = make_emitter(ApiFormat::OPENAI_CHAT, tools);
    em.emit_start();
    (void) em.emit_token(xml);
    (void) em.emit_finish(12);
    TEST_ASSERT(em.tool_calls().size() == 1);
    TEST_ASSERT(em.tool_calls()[0].name == "terminal");
    TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["command"] == "echo \"<function=fake>\"");
}

// Multi-byte UTF-8 holdback boundary inside PARAM_STR must not
// slice mid-codepoint (causing nlohmann::json UTF-8 errors) across any format or API.
TEST_CASE(ServerUnitFixture, test_emitter_incremental_tool_utf8_holdback_boundaries) {
    const json tools = json::array({
        {{"type", "function"}, {"function", {
            {"name", "write_file"},
            {"parameters", {{"type", "object"}, {"properties", {
                {"content", {{"type", "string"}}},
                {"path", {{"type", "string"}}},
            }}}}}}},
    });
    const std::string emoji = "\xF0\x9F\x98\x80";  // 😀 (4-byte UTF-8)
    const std::string cjk = "\xE4\xB8\xAD\xE6\x96\x87\xE6\xB5\x8B\xE8\xAF\x95";  // 中文测试

    for (const auto fmt : {ApiFormat::OPENAI_CHAT, ApiFormat::ANTHROPIC, ApiFormat::RESPONSES}) {
        // Test 1-byte-at-a-time across padding lengths that place emoji right on holdback boundary.
        for (const int pad : {0, 1, 2, 3, 13, 14, 15, 16}) {
            const std::string val = std::string((size_t) pad, 'a') + emoji + std::string(20, 'b');
            const std::string xml =
                "<tool_call>\n<function=write_file>\n<parameter=content>\n" + val +
                "\n</parameter>\n</function>\n</tool_call>\nTrailing.";
            SseEmitter em(fmt, "req_utf8", "test-model", 10, tools, nullptr);
            (void) em.emit_start();
            std::string before_fin;
            for (size_t i = 0; i < xml.size(); ++i) {
                before_fin += concat(em.emit_token(xml.substr(i, 1)));
            }
            TEST_ASSERT(!before_fin.empty());
            if (fmt == ApiFormat::OPENAI_CHAT) {
                TEST_ASSERT(before_fin.find("\"tool_calls\"") != std::string::npos);
            } else if (fmt == ApiFormat::ANTHROPIC) {
                TEST_ASSERT(before_fin.find("\"input_json_delta\"") != std::string::npos);
            } else {
                TEST_ASSERT(before_fin.find("response.function_call_arguments.delta") != std::string::npos);
            }
            (void) em.emit_finish(20);
            TEST_ASSERT(em.tool_calls().size() == 1);
            TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["content"] == val);
        }

        // Also test multi-byte emoji + CJK across Qwen XML, DeepSeek DSML, and Laguna.
        const std::string mixed = "hello " + emoji + " " + cjk + " 123456789012345";
        const std::vector<std::string> payloads = {
            "<tool_call>\n<function=write_file>\n<parameter=content>\n" + mixed + "\n</parameter>\n</function>\n</tool_call>\n",
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write_file\">\n<｜DSML｜ parameter name=\"content\" string=\"true\">" + mixed + "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            "<tool_call>write_file<arg_key>content</arg_key><arg_value>" + mixed + "</arg_value></tool_call>",
        };
        for (const auto & p : payloads) {
            SseEmitter em(fmt, "req_utf8_mix", "test-model", 10, tools, nullptr);
            (void) em.emit_start();
            std::string before_fin;
            for (size_t i = 0; i < p.size(); i += 2) {
                before_fin += concat(em.emit_token(p.substr(i, 2)));
            }
            TEST_ASSERT(!before_fin.empty());
            (void) em.emit_finish(20);
            TEST_ASSERT(em.tool_calls().size() == 1);
            TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["content"] == mixed);
        }
    }
}

// DSML <｜DSML｜ invoke> with JSON object body (and mixed/split invokes)
// must fall back cleanly rather than dropping the call, matching parse_tool_calls().
TEST_CASE(ServerUnitFixture, test_emitter_incremental_dsml_json_object_body) {
    const json tools = json::array({
        {{"type", "function"}, {"function", {
            {"name", "edit_file"},
            {"parameters", {{"type", "object"}, {"properties", {
                {"key", {{"type", "string"}}},
                {"path", {{"type", "string"}}},
                {"count", {{"type", "integer"}}},
            }}}}}}},
        {{"type", "function"}, {"function", {
            {"name", "ping"},
            {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}},
    });

    const std::string single =
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"edit_file\">{\"key\":\"val\"}</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    const auto parsed_single = parse_tool_calls(single, tools);
    TEST_ASSERT(parsed_single.tool_calls.size() == 1);
    TEST_ASSERT(json::parse(parsed_single.tool_calls[0].arguments) == json({{"key", "val"}}));

    for (const auto fmt : {ApiFormat::OPENAI_CHAT, ApiFormat::ANTHROPIC, ApiFormat::RESPONSES}) {
        SseEmitter em(fmt, "req_dsml_json", "test-model", 10, tools, nullptr);
        std::vector<std::string> raw = em.emit_start();
        for (size_t i = 0; i < single.size(); i += 5) {
            auto c = em.emit_token(single.substr(i, 5));
            raw.insert(raw.end(), c.begin(), c.end());
        }
        auto fin = em.emit_finish(15);
        raw.insert(raw.end(), fin.begin(), fin.end());
        TEST_ASSERT(em.tool_calls().size() == 1);
        TEST_ASSERT(em.tool_calls()[0].name == "edit_file");
        TEST_ASSERT(json::parse(em.tool_calls()[0].arguments) == json({{"key", "val"}}));
        TEST_ASSERT(!em.dropped_tool_call());
        TEST_ASSERT(concat(raw).find("val") != std::string::npos);
    }

    // Multi-invoke mix: JSON-bodied invoke followed by parameter-based invoke.
    const std::string mixed =
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"edit_file\">{\"path\":\"a.txt\",\"count\":2}</｜DSML｜ invoke>\n"
        "<｜DSML｜ invoke name=\"ping\"></｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>";
    SseEmitter em(ApiFormat::OPENAI_CHAT, "req_dsml_mix", "test-model", 10, tools, nullptr);
    (void) em.emit_start();
    for (const char * p : {
             "<｜DSML｜ calls>\n",
             "<｜DSML｜ invoke name=\"edit_file\">",
             "{\"path\":\"a.txt\",", "\"count\":2}", "</｜DSML｜ invoke>\n",
             "<｜DSML｜ invoke name=\"ping\"></｜DSML｜ invoke>\n",
             "</｜DSML｜ calls>"}) {
        (void) em.emit_token(p);
    }
    (void) em.emit_finish(20);
    TEST_ASSERT(em.tool_calls().size() == 2);
    TEST_ASSERT(em.tool_calls()[0].name == "edit_file");
    TEST_ASSERT(json::parse(em.tool_calls()[0].arguments) == json({{"path", "a.txt"}, {"count", 2}}));
    TEST_ASSERT(em.tool_calls()[1].name == "ping");
    TEST_ASSERT(json::parse(em.tool_calls()[1].arguments) == json::object());
}

// PARAM_QUOTED_HOLD handles bare Qwen and wrapped Laguna values
// containing unclosed call openers without swallowing trailing prose or close tags.
TEST_CASE(ServerUnitFixture, test_emitter_incremental_quoted_hold_bare_qwen_and_wrapped_laguna) {
    const json tools = json::array({
        {{"type", "function"}, {"function", {
            {"name", "write_file"},
            {"parameters", {{"type", "object"}, {"properties", {
                {"content", {{"type", "string"}}},
                {"path", {{"type", "string"}}},
            }}}}}}},
    });

    // Bare Qwen with unclosed <function=ping> inside content + trailing prose containing </parameter>.
    {
        const std::string bare_qwen =
            "<function=write_file>\n<parameter=content>\nsee <function=ping> here\n</parameter>\n"
            "<parameter=path>\nx.txt\n</parameter>\n</function>\nNote: ignore </parameter> in prose.";
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_qhold_qwen", "test-model", 10, tools, nullptr);
        (void) em.emit_start();
        for (size_t i = 0; i < bare_qwen.size(); i += 7) {
            (void) em.emit_token(bare_qwen.substr(i, 7));
        }
        (void) em.emit_finish(20);
        TEST_ASSERT(em.tool_calls().size() == 1);
        TEST_ASSERT(em.tool_calls()[0].name == "write_file");
        const json args = json::parse(em.tool_calls()[0].arguments);
        TEST_ASSERT_MSG(args["content"] == "see <function=ping> here", args.dump());
        TEST_ASSERT_MSG(args["path"] == "x.txt", args.dump());
        TEST_ASSERT_MSG(em.accumulated_text() == "Note: ignore </parameter> in prose.", em.accumulated_text());
    }

    // Wrapped Laguna with unclosed <tool_call> inside content + trailing prose containing </arg_value>.
    {
        const std::string wrapped_laguna =
            "<tool_call>write_file<arg_key>content</arg_key><arg_value>see <tool_call>x</arg_value>"
            "<arg_key>path</arg_key><arg_value>x.txt</arg_value></tool_call>Note </arg_value>.";
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_qhold_lag", "test-model", 10, tools, nullptr);
        (void) em.emit_start();
        for (size_t i = 0; i < wrapped_laguna.size(); i += 7) {
            (void) em.emit_token(wrapped_laguna.substr(i, 7));
        }
        (void) em.emit_finish(20);
        TEST_ASSERT(em.tool_calls().size() == 1);
        TEST_ASSERT(em.tool_calls()[0].name == "write_file");
        const json args = json::parse(em.tool_calls()[0].arguments);
        TEST_ASSERT_MSG(args["content"] == "see <tool_call>x", args.dump());
        TEST_ASSERT_MSG(args["path"] == "x.txt", args.dump());
        TEST_ASSERT_MSG(em.accumulated_text() == "Note </arg_value>.", em.accumulated_text());
    }
}

// parse_tool_calls() parity edge cases:
// (a) wrapped Qwen missing </function>; (b) two <function=...> inside one <tool_call>...</tool_call>;
// (c) DSML parameter with omitted string attribute and surrounding whitespace.
TEST_CASE(ServerUnitFixture, test_emitter_parse_tool_calls_parity_edge_cases) {
    const json tools = json::array({
        {{"type", "function"}, {"function", {
            {"name", "edit_file"},
            {"parameters", {{"type", "object"}, {"properties", {
                {"k", {{"type", "string"}}},
                {"path", {{"type", "string"}}},
            }}}}}}},
        {{"type", "function"}, {"function", {
            {"name", "ping"},
            {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}},
    });

    // (a) Wrapped Qwen missing </function>
    {
        const std::string xml =
            "<tool_call>\n<function=edit_file>\n<parameter=k>\nv\n</parameter>\n</tool_call>";
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_missing_fn_end", "test-model", 10, tools, nullptr);
        (void) em.emit_start();
        for (size_t i = 0; i < xml.size(); i += 5) (void) em.emit_token(xml.substr(i, 5));
        (void) em.emit_finish(12);
        TEST_ASSERT(em.tool_calls().size() == 1);
        TEST_ASSERT(em.tool_calls()[0].name == "edit_file");
        TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["k"] == "v");
        TEST_ASSERT_MSG(em.accumulated_text().empty(), em.accumulated_text());
    }

    // (b) Two <function=...> inside one <tool_call>...</tool_call>
    {
        const std::string xml =
            "<tool_call>\n<function=edit_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n"
            "<function=ping>\n</function>\n</tool_call>";
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_two_fns_one_tc", "test-model", 10, tools, nullptr);
        (void) em.emit_start();
        for (size_t i = 0; i < xml.size(); i += 6) (void) em.emit_token(xml.substr(i, 6));
        (void) em.emit_finish(15);
        TEST_ASSERT(em.tool_calls().size() == 2);
        TEST_ASSERT(em.tool_calls()[0].name == "edit_file");
        TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["path"] == "a.txt");
        TEST_ASSERT(em.tool_calls()[1].name == "ping");
        TEST_ASSERT(json::parse(em.tool_calls()[1].arguments) == json::object());
        TEST_ASSERT_MSG(em.accumulated_text().empty(), em.accumulated_text());
    }

    // (c) DSML parameter with omitted string attribute trims surrounding whitespace.
    {
        const std::string dsml =
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"edit_file\">\n"
            "<｜DSML｜ parameter name=\"path\">  a.txt  </｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_dsml_no_str_attr", "test-model", 10, tools, nullptr);
        (void) em.emit_start();
        std::string before_fin;
        for (size_t i = 0; i < dsml.size(); i += 4) before_fin += concat(em.emit_token(dsml.substr(i, 4)));
        (void) em.emit_finish(12);
        TEST_ASSERT(em.tool_calls().size() == 1);
        TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["path"] == "a.txt");
        // Streamed fragments must not include trimmed leading/trailing whitespace.
        TEST_ASSERT(before_fin.find("\"  a.txt") == std::string::npos);
        TEST_ASSERT(before_fin.find("a.txt  \"") == std::string::npos);
    }
}

// Skipped undeclared DSML invoke (with its parameters) amidst declared invokes
// must neither emit the undeclared call/parameters nor disrupt subsequent declared invokes.
TEST_CASE(ServerUnitFixture, test_emitter_incremental_dsml_skips_undeclared_parameter) {
    const json tools = json::array({
        {{"type", "function"}, {"function", {
            {"name", "edit_file"},
            {"parameters", {{"type", "object"}, {"properties", {
                {"path", {{"type", "string"}}},
            }}}}}}},
        {{"type", "function"}, {"function", {
            {"name", "ping"},
            {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}},
    });
    const std::string dsml =
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"edit_file\">\n"
        "<｜DSML｜ parameter name=\"path\" string=\"true\">first.txt</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "<｜DSML｜ invoke name=\"undeclared_helper\">\n"
        "<｜DSML｜ parameter name=\"secret_param\" string=\"true\">should_not_emit</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"count\" string=\"false\">99</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "<｜DSML｜ invoke name=\"ping\"></｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>";
    SseEmitter em(ApiFormat::OPENAI_CHAT, "req_dsml_skip_undec", "test-model", 10, tools, nullptr);
    std::vector<std::string> raw = em.emit_start();
    for (size_t i = 0; i < dsml.size(); i += 5) {
        auto c = em.emit_token(dsml.substr(i, 5));
        raw.insert(raw.end(), c.begin(), c.end());
    }
    auto fin = em.emit_finish(20);
    raw.insert(raw.end(), fin.begin(), fin.end());
    const std::string wire = concat(raw);
    TEST_ASSERT(em.tool_calls().size() == 2);
    TEST_ASSERT(em.tool_calls()[0].name == "edit_file");
    TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["path"] == "first.txt");
    TEST_ASSERT(em.tool_calls()[1].name == "ping");
    TEST_ASSERT(json::parse(em.tool_calls()[1].arguments) == json::object());
    TEST_ASSERT(wire.find("undeclared_helper") == std::string::npos);
    TEST_ASSERT(wire.find("secret_param") == std::string::npos);
    TEST_ASSERT(wire.find("should_not_emit") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_incremental_tool_edge_cases) {
    const json tools = json::array({
        {{"type", "function"}, {"function", {
            {"name", "run"},
            {"parameters", {{"type", "object"}, {"properties", {
                {"code", {{"type", "string"}}},
                {"n", {{"type", json::array({"string", "integer"})}}},
            }}}}}}},
    });

    // 1. Inkling trailing comma, unclosed outer JSON, or trailing junk before
    //    <|end_message|> must not commit, must set dropped_tool_call(), and must
    //    emit response.incomplete without falsely reporting max_output_tokens.
    for (const std::string & bad : {
            std::string("<|content_invoke_tool_json|>{\"name\":\"run\",\"args\":{\"code\":\"x\",}}<|end_message|>"),
            std::string("<|content_invoke_tool_json|>{\"name\":\"run\",\"args\":{\"code\":\"x\"}"),
            std::string("<|content_invoke_tool_json|>{\"name\":\"run\",\"args\":{}}junk<|end_message|>")}) {
        SseEmitter em(ApiFormat::RESPONSES, "resp_bad_ink", "test-model", 10, tools, nullptr);
        std::string wire = concat(em.emit_start());
        for (size_t i = 0; i < bad.size(); i += 7) wire += concat(em.emit_token(bad.substr(i, 7)));
        wire += concat(em.emit_finish(12, nullptr, -1, /*ended_on_eos=*/true));
        TEST_ASSERT(em.tool_calls().empty());
        TEST_ASSERT(em.has_incomplete_tool_call());
        TEST_ASSERT(em.dropped_tool_call());
        TEST_ASSERT(em.accumulated_text().find("junk") == std::string::npos);
        TEST_ASSERT(wire.find("event: response.incomplete\n") != std::string::npos);
        TEST_ASSERT(wire.find("event: response.completed\n") == std::string::npos);
        TEST_ASSERT(wire.find("\"max_output_tokens\"") == std::string::npos);
    }

    // Inkling outer object with extra sibling keys after args commits cleanly.
    {
        const std::string body =
            "{\"name\":\"run\",\"args\":{\"code\":\"ok\"},\"id\":\"call_x\"}<|end_message|>";
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_ink_extra", "test-model", 10, tools, nullptr);
        (void) em.emit_start();
        (void) em.emit_token("<|content_invoke_tool_json|>");
        for (size_t i = 0; i < body.size(); i += 6) (void) em.emit_token(body.substr(i, 6));
        (void) em.emit_finish(12);
        TEST_ASSERT(em.tool_calls().size() == 1);
        TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["code"] == "ok");
    }

    // 2. Qwen wrapped string parameter containing literal "</parameter></function> trailing"
    //    must not terminate early.
    {
        const std::string qwen =
            "<tool_call>\n<function=run>\n<parameter=code>\n"
            "before </parameter></function> after"
            "\n</parameter>\n</function>\n</tool_call>";
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_qwen_lit", "test-model", 10, tools, nullptr);
        (void) em.emit_start();
        for (size_t i = 0; i < qwen.size(); i += 5) (void) em.emit_token(qwen.substr(i, 5));
        (void) em.emit_finish(15);
        TEST_ASSERT(em.tool_calls().size() == 1);
        TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["code"] ==
                    "before </parameter></function> after");
    }

    // 3. Qwen union schema ["string", "integer"] coerces "7" to integer 7 (matching ChatCodec).
    {
        const std::string qwen =
            "<tool_call>\n<function=run>\n<parameter=n>\n7\n</parameter>\n</function>\n</tool_call>";
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_qwen_union", "test-model", 10, tools, nullptr);
        (void) em.emit_start();
        for (size_t i = 0; i < qwen.size(); i += 4) (void) em.emit_token(qwen.substr(i, 4));
        (void) em.emit_finish(10);
        TEST_ASSERT(em.tool_calls().size() == 1);
        const json args = json::parse(em.tool_calls()[0].arguments);
        TEST_ASSERT(args["n"].is_number_integer() && args["n"].get<int>() == 7);
    }

    // 4. DSML 2nd invoke with JSON body after a streamed 1st invoke retains both calls.
    {
        const std::string dsml =
            "<｜DSML｜tool_calls>\n"
            "<｜DSML｜invoke name=\"run\">\n"
            "<｜DSML｜parameter name=\"code\" string=\"true\">first</｜DSML｜parameter>\n"
            "</｜DSML｜invoke>\n"
            "<｜DSML｜invoke name=\"run\">{\"code\":\"second\"}</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>";
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_dsml_json2", "test-model", 10, tools, nullptr);
        (void) em.emit_start();
        for (size_t i = 0; i < dsml.size(); i += 6) (void) em.emit_token(dsml.substr(i, 6));
        (void) em.emit_finish(15);
        TEST_ASSERT(em.tool_calls().size() == 2);
        TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["code"] == "first");
        TEST_ASSERT(json::parse(em.tool_calls()[1].arguments)["code"] == "second");
    }

    // 5. Stripped Laguna call followed by "</arg_value> Done" and EOS keeps both call and prose.
    {
        const std::string lag = "run<arg_key>code</arg_key><arg_value>hi</arg_value> Done";
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_lag_done", "test-model", 10, tools, nullptr);
        (void) em.emit_start();
        for (size_t i = 0; i < lag.size(); i += 5) (void) em.emit_token(lag.substr(i, 5));
        (void) em.emit_finish(12);
        TEST_ASSERT(em.tool_calls().size() == 1);
        TEST_ASSERT(json::parse(em.tool_calls()[0].arguments)["code"] == "hi");
        TEST_ASSERT(em.accumulated_text() == "Done");
    }

    // 6. Real <think> boundary token right after a completed Qwen call or a
    //    pending stripped-Laguna </arg_value> enters REASONING (counted as reasoning).
    for (const std::string & call_prefix : {
            std::string("<tool_call>\n<function=run>\n<parameter=code>\nx\n</parameter>\n</function>\n</tool_call>"),
            std::string("run<arg_key>code</arg_key><arg_value>x</arg_value>")}) {
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_think_after_call", "test-model", 10, tools, nullptr);
        em.set_think_tags_are_tokens(true);
        (void) em.emit_start();
        (void) em.emit_token(call_prefix);
        (void) em.emit_token("<think>", /*think_tag=*/true);
        (void) em.emit_token("more thought");
        (void) em.emit_token("</think>", /*think_tag=*/true);
        (void) em.emit_token("final");
        (void) em.emit_finish(12);
        TEST_ASSERT(em.tool_calls().size() == 1);
        TEST_ASSERT(em.reasoning_text().find("more thought") != std::string::npos);
        TEST_ASSERT(em.accumulated_text().find("<think>") == std::string::npos);
        TEST_ASSERT(em.accumulated_text() == "final");
        TEST_ASSERT(em.reasoning_token_count() == 3);
    }
}

TEST_CASE(ServerUnitFixture, test_responses_sdk_and_finish_details_edge_cases) {
    // 1. response.created includes output:[], output_text.delta/.done include logprobs:[].
    {
        SseEmitter em(ApiFormat::RESPONSES, "resp_sdk", "test-model", 10, json::array(), nullptr);
        const std::string s0 = concat(em.emit_start());
        const std::string s1 = concat(em.emit_token("hello world from responses streaming"));
        const std::string s2 = concat(em.emit_finish(5));
        TEST_ASSERT(s0.find("\"output\":[]") != std::string::npos);
        TEST_ASSERT(s1.find("\"type\":\"response.output_text.delta\"") != std::string::npos);
        TEST_ASSERT(s1.find("\"logprobs\":[]") != std::string::npos);
        TEST_ASSERT(s2.find("\"type\":\"response.output_text.done\"") != std::string::npos);
        TEST_ASSERT(s2.find("\"logprobs\":[]") != std::string::npos);
    }

    // 2. Non-streaming Responses preserves emitter's ordered items (call then message).
    {
        const json tools = json::array({
            {{"type", "function"}, {"function", {
                {"name", "ping"},
                {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}},
        });
        SseEmitter em(ApiFormat::RESPONSES, "resp_order", "test-model", 10, tools, nullptr);
        std::string wire = concat(em.emit_start());
        wire += concat(em.emit_token("<tool_call><function=ping></function></tool_call>After call"));
        wire += concat(em.emit_finish(10));
        ParsedRequest req;
        req.format = ApiFormat::RESPONSES;
        req.response_id = "resp_order";
        req.model = "test-model";
        GenerateResult gr;
        GenTimings gt;
        const json resp = build_non_streaming_response(
            req, gr, 64, gt, emitter_token_counts(em, 10), em, nullptr);
        // Must preserve exact generation order (matching response.completed.output):
        // empty message -> function_call -> trailing "After call" message.
        TEST_ASSERT(resp["output"].size() == 3);
        TEST_ASSERT(resp["output"][0]["type"] == "message");
        TEST_ASSERT(resp["output"][1]["type"] == "function_call");
        TEST_ASSERT(resp["output"][2]["type"] == "message");
        TEST_ASSERT(resp["output"][2]["content"][0]["text"] == "After call");
    }

    // 3. Reasoning-only Responses history item retains role="assistant".
    {
        const json input = json::array({
            {{"type", "message"}, {"role", "user"}, {"content", "hi"}},
            {{"type", "reasoning"}, {"summary", json::array({{{"type", "summary_text"}, {"text", "thought only"}}})}},
            {{"type", "message"}, {"role", "user"}, {"content", "next"}},
        });
        ToolMemory tm;
        const auto msgs = normalize_chat_messages(input, ApiFormat::RESPONSES, tm);
        TEST_ASSERT(msgs.size() == 3);
        TEST_ASSERT(msgs[1].role == "assistant");
        TEST_ASSERT(msgs[1].reasoning_content == "thought only");
    }

    // 4. Re-entering <think> after prose reports close_kind="open", accurate phase counts,
    //    and finish_details.total_tokens == thinking_tokens + content_tokens (excluding skipped EOS).
    {
        SseEmitter em(ApiFormat::OPENAI_CHAT, "req_reenter", "test-model", 10, json::array(), nullptr);
        em.set_thinking_opt_in(true);
        (void) em.emit_start();
        (void) em.emit_token("prose1");
        (void) em.emit_token("prose2");
        (void) em.emit_token("<think>");
        (void) em.emit_token("deep1");
        (void) em.emit_token("deep2");
        // Pass completion_tokens=6 (5 emitted + 1 skipped EOS).
        const std::string fin = concat(em.emit_finish(6, nullptr, 100, true));
        const size_t fd_pos = fin.find("\"finish_details\":");
        TEST_ASSERT(fd_pos != std::string::npos);
        const json fd = build_finish_details_json(em, false, false);
        TEST_ASSERT(fd["close_kind"] == "open");
        TEST_ASSERT(fd["thinking_tokens"] == 3);
        TEST_ASSERT(fd["content_tokens"] == 2);
        TEST_ASSERT(fd["total_tokens"] == 5);
    }
}

#if !defined(_WIN32)  // socketpair(), close(), unlink()
// Prefix-leader disconnect handoff: when a prefilling slot disconnects while
// another request is waiting on its in-flight shared-prefix capture, the
// scheduler finishes the capture as an orphaned leader so the waiter restores
// the newly committed checkpoint instead of restarting prefill from scratch.
TEST_CASE(ServerUnitFixture, test_prefix_leader_disconnect_handoff_serves_waiter) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    struct MultiStepPrefixEngine final : BatchEngine {
        DiskPayloadBackend & backend;
        std::mutex mu;
        std::condition_variable cv;
        bool hold_first_chunk = true;
        int prefill_steps = 0;
        std::vector<PrefixStoreRef> restores;
        struct Slot {
            bool active = false;
            int chunks_done = 0;
            PrefixCaptureTicket capture;
        };
        std::vector<Slot> slots{2};

        explicit MultiStepPrefixEngine(DiskPayloadBackend & b) : backend(b) {}
        int slot_count() const override { return 2; }
        int max_context() const override { return 64; }
        bool supports_prefix_store() const override { return true; }
        bool prefix_store_in_backend_snapshots() const override { return true; }
        size_t estimate_prefix_store_bytes(int) const override { return 256; }
        bool token_is_eos(int32_t token) const override { return token == 2; }
        StepPlanLimits step_plan_limits(int) const override { return {2, 2, 4, 2}; }
        AdmitResult admit(uint64_t id, const std::vector<int32_t> & p, const SamplerCfg & s) override {
            return admit_with_prefix(id, p, s, {});
        }
        AdmitResult admit_with_prefix(uint64_t, const std::vector<int32_t> & prompt,
                                      const SamplerCfg &, const PrefixStorePlan & plan) override {
            std::lock_guard<std::mutex> lk(mu);
            AdmitResult r;
            int chosen = -1;
            for (int i = 0; i < 2; ++i) if (!slots[(size_t)i].active) { chosen = i; break; }
            if (prompt.empty() || chosen < 0) { r.status = AdmitResult::Status::busy; return r; }
            slots[(size_t)chosen] = Slot{true, 0, {}};
            r.status = AdmitResult::Status::admitted;
            r.slot = chosen;
            if (plan.restore.valid()) {
                r.prefix_store.restore_attempted = true;
                const int idx = (int)plan.restore.id - 1;
                if (backend.snapshot_cur_pos(idx) == plan.restore.tokens) {
                    r.prefix_store.restored = plan.restore;
                    restores.push_back(plan.restore);
                } else {
                    r.prefix_store.invalidated = plan.restore;
                }
            }
            if (!r.prefix_store.invalidated.valid() && plan.capture.valid()) {
                slots[(size_t)chosen].capture = plan.capture;
                r.prefix_store.capture = plan.capture;
            }
            cv.notify_all();
            return r;
        }
        StepResult step(const StepPlan & plan) override {
            std::unique_lock<std::mutex> lk(mu);
            StepResult res;
            for (const StepInput & in : plan.decode) res.decode.push_back({in.slot, 2, false, {}});
            for (const PrefillSlice & sl : plan.prefills) {
                Slot & s = slots[(size_t)sl.slot];
                ++s.chunks_done;
                ++prefill_steps;
                PrefillOutput out;
                out.slot = sl.slot;
                if (hold_first_chunk && s.chunks_done == 1 && s.capture.valid()) {
                    out.status = PrefillOutput::Status::advanced;
                    cv.notify_all();
                    cv.wait_for(lk, std::chrono::seconds(5), [&] { return !hold_first_chunk; });
                } else {
                    out.status = PrefillOutput::Status::completed;
                    out.token = 2;
                    if (s.capture.valid()) {
                        const int idx = (int)s.capture.checkpoint.id - 1;
                        backend.slots[idx] = DiskPayloadBackend::make(s.capture.checkpoint.tokens);
                        out.prefix_store.status = PrefixStoreEvent::Status::saved;
                        out.prefix_store.ticket = s.capture;
                        out.prefix_store.bytes = 256;
                        s.capture = {};
                    }
                }
                res.prefills.push_back(std::move(out));
            }
            cv.notify_all();
            return res;
        }
        void retire(int slot) override {
            std::lock_guard<std::mutex> lk(mu);
            slots[(size_t)slot] = Slot{};
            cv.notify_all();
        }
        void discard_prefix_store(PrefixStoreRef cp) override { backend.drop((int)cp.id - 1); }
    };
    struct HandoffBackend : DiskPayloadBackend {
        MultiStepPrefixEngine engine{*this};
        BatchEngine * batch_engine() override { return &engine; }
    };

    auto backend_owner = std::make_unique<HandoffBackend>();
    HandoffBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 4;
    config.concurrent_prefix_cache = true;
    config.concurrent_prefix_cache_max_bytes = 4096;
    config.admission_coalesce_ms = 0;
    config.shared_prefix_wait_min_tokens = 2;
    HttpServer server(engine, tokenizer, config);

    auto make_job = [&](std::vector<int32_t> prompt, const char * id, int (&fds)[2]) {
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        auto job = std::make_unique<ServerJob>();
        job->fd = fds[0];
        job->req.format = ApiFormat::OPENAI_CHAT;
        job->req.prompt_tokens = std::move(prompt);
        job->req.max_output = 1;
        job->req.stream = false;
        job->req.model = "scheduler-test";
        job->req.response_id = id;
        return job;
    };
    int lf[2]{-1, -1}, wf[2]{-1, -1};
    auto leader = make_job({1, 100, 3, 201, 4}, "leader", lf);
    auto waiter = make_job({1, 100, 3, 301, 4}, "waiter", wf);

    std::thread sched([&] { SchedulerTestHarness::run(server, backend.engine); });
    SchedulerTestHarness::enqueue(server, leader.get());
    {
        std::unique_lock<std::mutex> lk(backend.engine.mu);
        TEST_ASSERT(backend.engine.cv.wait_for(lk, std::chrono::seconds(5),
            [&] { return backend.engine.prefill_steps >= 1; }));
    }
    SchedulerTestHarness::enqueue(server, waiter.get());
    {
        std::lock_guard<std::mutex> lk(backend.engine.mu);
        backend.engine.hold_first_chunk = false;
    }
    leader->client_disconnected.store(true, std::memory_order_release);
    backend.engine.cv.notify_all();

    {
        std::unique_lock<std::mutex> lk(leader->mu);
        TEST_ASSERT(leader->cv.wait_for(lk, std::chrono::seconds(5), [&] { return leader->done; }));
    }
    {
        std::unique_lock<std::mutex> lk(waiter->mu);
        TEST_ASSERT(waiter->cv.wait_for(lk, std::chrono::seconds(5), [&] { return waiter->done; }));
    }
    SchedulerTestHarness::stop(server);
    sched.join();
    for (int fd : {lf[0], lf[1], wf[0], wf[1]}) close(fd);
    unlink(path.c_str());

    TEST_ASSERT(backend.engine.restores.size() == 1);
    TEST_ASSERT(backend.engine.restores[0].tokens == 3);
}

#endif  // #if !defined(_WIN32)  // socketpair(), close(), unlink()
// The prefix-aware queue's score: the longest resident entry that is a strict
// prefix of the prompt; a state-only entry without its KV does not count.
TEST_CASE(ServerUnitFixture, test_fast_cached_prefix_len_scores_restorable_strict_prefix) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    PrefixCache cache(4, tokenizer);
    std::vector<int32_t> warm_prefix(600, 10);
    warm_prefix.front() = 1;
    warm_prefix.back() = 3;
    cache.confirm_inline_snap(0, 600, warm_prefix, /*protect=*/false, 4096);

    std::vector<int32_t> warm_prompt = warm_prefix;
    warm_prompt.push_back(42);
    std::vector<int32_t> cold_prompt(605, 99);

    TEST_ASSERT(cache.fast_cached_prefix_len(warm_prompt) == 600);
    TEST_ASSERT(cache.fast_cached_prefix_len(warm_prefix) == 0);
    TEST_ASSERT(cache.fast_cached_prefix_len(cold_prompt) == 0);

    cache.mark_state_only(0, 128);
    TEST_ASSERT(cache.fast_cached_prefix_len(warm_prompt) == 0);

    unlink(path.c_str());
}

// A queued job whose cached prefix beats the head's by min_gain tokens goes
// first, the head is passed over at most max_skips times, and taking the tail
// keeps the queue linked.
TEST_CASE(ServerUnitFixture, test_prefix_aware_dequeue_promotes_warm_job_with_bounded_skips) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    LuceEngine engine(std::make_unique<DiskCheckpointBackend>());
    HttpServer server(engine, tokenizer, ServerConfig{});

    ServerJob head, warm, cold, warmer, late;
    const std::map<const ServerJob *, int> cached = {
        {&head, 0}, {&warm, 600}, {&cold, 100}, {&warmer, 1000}, {&late, 700}};
    const auto score = [&](const ServerJob * job) { return cached.at(job); };
    const auto next = [&] {
        return SchedulerTestHarness::try_dequeue_prefix_aware(server, score, 16, 2, 512);
    };
    for (ServerJob * job : {&head, &warm, &cold}) SchedulerTestHarness::enqueue(server, job);
    TEST_ASSERT(next() == &warm);    // 600 >= 0 + 512
    SchedulerTestHarness::enqueue(server, &warmer);
    TEST_ASSERT(next() == &warmer);  // the tail
    SchedulerTestHarness::enqueue(server, &late);
    TEST_ASSERT(next() == &head);    // skipped twice already
    TEST_ASSERT(next() == &late);    // 700 >= 100 + 512
    TEST_ASSERT(next() == &cold);
    TEST_ASSERT(SchedulerTestHarness::try_dequeue(server) == nullptr);
    unlink(path.c_str());
}

#if !defined(_WIN32)
// A warm-prefix promotion that returns busy must return to its original queue
// slot and let the FIFO head admit instead of stalling the head behind `deferred`.
TEST_CASE(ServerUnitFixture, test_busy_prefix_promotion_falls_back_to_fifo_head) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    struct PromoBusyEngine final : BatchEngine {
        DiskPayloadBackend & backend;
        std::mutex mu;
        std::condition_variable cv;
        bool hold_slot0 = true;
        bool capture_saved = false;
        bool block_decode_step = false;
        bool inside_decode_step = false;
        bool warm_tried_busy_before_cold = false;
        size_t max_admit_len = 2000;
        std::vector<size_t> admitted_lens;
        std::array<bool, 2> active{false, false};
        std::array<PrefixCaptureTicket, 2> captures{};

        explicit PromoBusyEngine(DiskPayloadBackend & b) : backend(b) {}
        int slot_count() const override { return 2; }
        int max_context() const override { return 2048; }
        bool supports_prefix_store() const override { return true; }
        bool prefix_store_in_backend_snapshots() const override { return true; }
        size_t estimate_prefix_store_bytes(int) const override { return 256; }
        KvPoolTokens kv_pool_tokens() const override { return {2048, 700}; }
        bool token_is_eos(int32_t token) const override { return token == 2; }
        StepPlanLimits step_plan_limits(int) const override { return {2, 2048, 2048}; }
        AdmitResult admit(uint64_t, const std::vector<int32_t> & prompt,
                          const SamplerCfg &) override {
            return admit_with_prefix(0, prompt, {}, {});
        }
        AdmitResult admit_with_prefix(uint64_t, const std::vector<int32_t> & prompt,
                                      const SamplerCfg &,
                                      const PrefixStorePlan & plan) override {
            std::lock_guard<std::mutex> lk(mu);
            if (prompt.size() > max_admit_len) {
                if (prompt.size() == 1000 && admitted_lens.size() == 1) {
                    warm_tried_busy_before_cold = true;
                }
                return {AdmitResult::Status::busy, -1, "KV headroom occupied"};
            }
            for (int i = 0; i < 2; ++i) {
                if (active[(size_t)i]) continue;
                active[(size_t)i] = true;
                admitted_lens.push_back(prompt.size());
                AdmitResult r;
                r.status = AdmitResult::Status::admitted;
                r.slot = i;
                if (plan.restore.valid()) {
                    r.prefix_store.restore_attempted = true;
                    const int idx = (int)plan.restore.id - 1;
                    if (backend.snapshot_cur_pos(idx) == plan.restore.tokens) {
                        r.prefix_store.restored = plan.restore;
                    } else {
                        r.prefix_store.invalidated = plan.restore;
                    }
                }
                if (!r.prefix_store.invalidated.valid() && plan.capture.valid()) {
                    captures[(size_t)i] = plan.capture;
                    r.prefix_store.capture = plan.capture;
                }
                cv.notify_all();
                return r;
            }
            return {AdmitResult::Status::busy, -1, {}};
        }
        StepResult step(const StepPlan & plan) override {
            std::unique_lock<std::mutex> lk(mu);
            if (!plan.decode.empty() && block_decode_step) {
                inside_decode_step = true;
                cv.notify_all();
                cv.wait(lk, [&] { return !block_decode_step; });
                inside_decode_step = false;
            }
            StepResult res;
            for (const auto & s : plan.prefills) {
                PrefillOutput o;
                o.slot = s.slot;
                o.status = PrefillOutput::Status::completed;
                o.token = (s.slot == 0 && hold_slot0) ? 1 : 2;
                if (captures[(size_t)s.slot].valid()) {
                    const int idx = (int)captures[(size_t)s.slot].checkpoint.id - 1;
                    backend.slots[idx] = DiskPayloadBackend::make(
                        captures[(size_t)s.slot].checkpoint.tokens);
                    o.prefix_store.status = PrefixStoreEvent::Status::saved;
                    o.prefix_store.ticket = captures[(size_t)s.slot];
                    o.prefix_store.bytes = 256;
                    captures[(size_t)s.slot] = {};
                    capture_saved = true;
                    cv.notify_all();
                }
                res.prefills.push_back(o);
            }
            for (const auto & d : plan.decode) {
                res.decode.push_back({d.slot, (d.slot == 0 && hold_slot0) ? 1 : 2, false, {}});
            }
            lk.unlock();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            return res;
        }
        void retire(int slot) override {
            std::lock_guard<std::mutex> lk(mu);
            active[(size_t)slot] = false;
            captures[(size_t)slot] = {};
            cv.notify_all();
        }
        void discard_prefix_store(PrefixStoreRef cp) override { backend.drop((int)cp.id - 1); }
    };
    struct PromoBusyBackend final : DiskPayloadBackend {
        PromoBusyEngine engine{*this};
        BatchEngine * batch_engine() override { return &engine; }
    };

    auto backend_owned = std::make_unique<PromoBusyBackend>();
    PromoBusyBackend & backend = *backend_owned;
    LuceEngine engine(std::move(backend_owned));
    ServerConfig config;
    config.prefix_cache_cap = 4;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);
    auto make_job = [&](const std::string & id, std::vector<int32_t> prompt) {
        auto job = std::make_unique<ServerJob>();
        int fds[2];
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        job->fd = fds[0];
        job->req.response_id = id;
        job->req.model = "m";
        job->req.stream = false;
        job->req.prompt_tokens = std::move(prompt);
        job->req.max_output = 10000;
        return std::pair{std::move(job), fds[1]};
    };
    std::vector<int32_t> shared_prefix(520, 10);
    shared_prefix.front() = 1;
    shared_prefix.back() = 3;
    std::vector<int32_t> seed_prompt = shared_prefix;
    seed_prompt.push_back(42);
    std::vector<int32_t> cold_prompt(600, 99);
    cold_prompt.front() = 1;
    std::vector<int32_t> warm_prompt = shared_prefix;
    warm_prompt.resize(1000, 77);
    auto [seed, seed_peer] = make_job("seed", seed_prompt);
    auto [cold, cold_peer] = make_job("cold", cold_prompt);
    auto [warm, warm_peer] = make_job("warm", warm_prompt);

    std::thread sched([&] { SchedulerTestHarness::run(server, backend.engine); });
    struct SchedGuard {
        HttpServer & srv;
        std::thread & t;
        ~SchedGuard() {
            SchedulerTestHarness::stop(srv);
            if (t.joinable()) t.join();
        }
    } sched_guard{server, sched};

    // 1. Seed a 520-token prefix in RAM cache while keeping slot 0 decoding,
    //    then pause inside slot 0's decode step so both cold and warm are in
    //    the queue before the next admission pass runs.
    SchedulerTestHarness::enqueue(server, seed.get());
    {
        std::unique_lock<std::mutex> lk(backend.engine.mu);
        TEST_ASSERT(backend.engine.cv.wait_for(lk, std::chrono::seconds(5),
            [&] { return backend.engine.capture_saved; }));
        backend.engine.max_admit_len = 700;  // cold_head (600) fits; warm (1000) is busy
        backend.engine.block_decode_step = true;
        TEST_ASSERT(backend.engine.cv.wait_for(lk, std::chrono::seconds(5),
            [&] { return backend.engine.inside_decode_step; }));
    }

    // 2. Enqueue cold_head (600 > 1000/2, so cannot backfill) then warm (1000).
    SchedulerTestHarness::enqueue(server, cold.get());
    SchedulerTestHarness::enqueue(server, warm.get());
    {
        std::lock_guard<std::mutex> lk(backend.engine.mu);
        backend.engine.block_decode_step = false;
        backend.engine.cv.notify_all();
    }

    // cold_head MUST finish while slot 0 is still held and warm is busy.
    {
        std::unique_lock<std::mutex> lk(cold->mu);
        TEST_ASSERT(cold->cv.wait_for(lk, std::chrono::seconds(5),
            [&] { return cold->done; }));
    }
    {
        std::lock_guard<std::mutex> lk(backend.engine.mu);
        backend.engine.max_admit_len = 2000;
        backend.engine.hold_slot0 = false;
    }
    for (ServerJob * j : {seed.get(), warm.get()}) {
        std::unique_lock<std::mutex> lk(j->mu);
        TEST_ASSERT(j->cv.wait_for(lk, std::chrono::seconds(5), [&] { return j->done; }));
    }
    SchedulerTestHarness::stop(server);
    sched.join();
    for (int fd : {seed->fd, seed_peer, cold->fd, cold_peer, warm->fd, warm_peer}) close(fd);
    unlink(path.c_str());

    TEST_ASSERT(backend.engine.warm_tried_busy_before_cold);
    TEST_ASSERT(backend.engine.admitted_lens.size() == 3);
    TEST_ASSERT(backend.engine.admitted_lens[1] == 600);
    TEST_ASSERT(backend.engine.admitted_lens[2] == 1000);
}

// When a clean mixed prefill+decode step fails with multiple prefills, the
// scheduler narrows mixed prefill concurrency so each slice can succeed alone
// instead of failing both after 3 sheds.
TEST_CASE(ServerUnitFixture, test_clean_mixed_step_failure_shrinks_prefill_batch_before_failing) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    struct NarrowMixedEngine final : BatchEngine {
        std::mutex mu;
        std::condition_variable cv;
        bool hold_decoder = true;
        bool block_decode_step = false;
        bool inside_decode_step = false;
        int decode_steps = 0;
        int multi_prefill_sheds = 0;
        std::array<bool, 3> active{false, false, false};

        int slot_count() const override { return 3; }
        int max_context() const override { return 64; }
        bool token_is_eos(int32_t token) const override { return token == 2; }
        StepPlanLimits step_plan_limits(int) const override { return {2, 64, 128}; }
        AdmitResult admit(uint64_t, const std::vector<int32_t> &, const SamplerCfg &) override {
            std::lock_guard<std::mutex> lk(mu);
            for (int i = 0; i < 3; ++i) {
                if (active[(size_t)i]) continue;
                active[(size_t)i] = true;
                cv.notify_all();
                return {AdmitResult::Status::admitted, i, {}};
            }
            return {AdmitResult::Status::busy, -1, {}};
        }
        StepResult step(const StepPlan & plan) override {
            std::unique_lock<std::mutex> lk(mu);
            if (!plan.decode.empty() && block_decode_step) {
                inside_decode_step = true;
                cv.notify_all();
                cv.wait(lk, [&] { return !block_decode_step; });
                inside_decode_step = false;
            }
            StepResult res;
            if (!plan.decode.empty() && plan.prefills.size() > 1) {
                ++multi_prefill_sheds;
                res.error = "two mixed prefills exceed scratch";
                res.state_clean = true;
                cv.notify_all();
                return res;
            }
            for (const auto & s : plan.prefills) {
                res.prefills.push_back({s.slot, PrefillOutput::Status::completed,
                                        s.slot == 0 ? 1 : 2, {}});
            }
            for (const auto & d : plan.decode) {
                if (d.slot == 0) ++decode_steps;
                res.decode.push_back({d.slot, (d.slot == 0 && hold_decoder) ? 1 : 2, false, {}});
            }
            cv.notify_all();
            lk.unlock();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            return res;
        }
        void retire(int slot) override {
            std::lock_guard<std::mutex> lk(mu);
            active[(size_t)slot] = false;
            cv.notify_all();
        }
    };
    struct NarrowMixedBackend final : DiskPayloadBackend {
        NarrowMixedEngine engine;
        BatchEngine * batch_engine() override { return &engine; }
    };

    auto backend_owned = std::make_unique<NarrowMixedBackend>();
    NarrowMixedBackend & backend = *backend_owned;
    LuceEngine engine(std::move(backend_owned));
    ServerConfig config;
    config.prefix_cache_cap = 0;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);
    auto make_job = [&](const std::string & id) {
        auto job = std::make_unique<ServerJob>();
        int fds[2];
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        job->fd = fds[0];
        job->req.response_id = id;
        job->req.model = "m";
        job->req.stream = false;
        job->req.prompt_tokens = {1, 3, 4};
        job->req.max_output = 1000;
        return std::pair{std::move(job), fds[1]};
    };
    auto [dec, dec_peer] = make_job("dec");
    auto [p1, p1_peer] = make_job("p1");
    auto [p2, p2_peer] = make_job("p2");

    std::thread sched([&] { SchedulerTestHarness::run(server, backend.engine); });
    struct SchedGuard {
        HttpServer & srv;
        std::thread & t;
        ~SchedGuard() {
            SchedulerTestHarness::stop(srv);
            if (t.joinable()) t.join();
        }
    } sched_guard{server, sched};

    auto read_all = [](int fd) {
        std::string out;
        char buf[512];
        for (;;) {
            ssize_t n = recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            out.append(buf, (size_t)n);
        }
        return out;
    };

    SchedulerTestHarness::enqueue(server, dec.get());
    {
        std::unique_lock<std::mutex> lk(backend.engine.mu);
        TEST_ASSERT(backend.engine.cv.wait_for(lk, std::chrono::seconds(5),
            [&] { return backend.engine.decode_steps >= 1; }));
        backend.engine.block_decode_step = true;
        TEST_ASSERT(backend.engine.cv.wait_for(lk, std::chrono::seconds(5),
            [&] { return backend.engine.inside_decode_step; }));
    }
    SchedulerTestHarness::enqueue(server, p1.get());
    SchedulerTestHarness::enqueue(server, p2.get());
    {
        std::lock_guard<std::mutex> lk(backend.engine.mu);
        backend.engine.block_decode_step = false;
        backend.engine.cv.notify_all();
    }
    for (ServerJob * j : {p1.get(), p2.get()}) {
        std::unique_lock<std::mutex> lk(j->mu);
        TEST_ASSERT(j->cv.wait_for(lk, std::chrono::seconds(5), [&] { return j->done; }));
    }
    {
        std::lock_guard<std::mutex> lk(backend.engine.mu);
        backend.engine.hold_decoder = false;
    }
    {
        std::unique_lock<std::mutex> lk(dec->mu);
        TEST_ASSERT(dec->cv.wait_for(lk, std::chrono::seconds(5), [&] { return dec->done; }));
    }
    SchedulerTestHarness::stop(server);
    sched.join();
    for (int fd : {dec->fd, p1->fd, p2->fd}) close(fd);
    TEST_ASSERT(read_all(p1_peer).rfind("HTTP/1.1 200 ", 0) == 0);
    TEST_ASSERT(read_all(p2_peer).rfind("HTTP/1.1 200 ", 0) == 0);
    TEST_ASSERT(read_all(dec_peer).rfind("HTTP/1.1 200 ", 0) == 0);
    for (int fd : {dec_peer, p1_peer, p2_peer}) close(fd);
    unlink(path.c_str());
    TEST_ASSERT(backend.engine.multi_prefill_sheds >= 1);
}

// #1104 shared scheduler behavior: leader-SRPT prefill ordering prioritizes a
// prefix leader with waiting followers first, then shorter remaining prompts
// ahead of longer ones.
TEST_CASE(ServerUnitFixture, test_leader_srpt_prefill_order_prioritizes_leader_and_shorter_remaining) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    struct SrptEngine final : BatchEngine {
        DiskPayloadBackend & backend;
        std::mutex mu;
        std::condition_variable cv;
        bool hold_leader_first_chunk = true;
        int prefill_steps = 0;
        std::vector<int> step_slots;
        struct Slot {
            bool active = false;
            int remaining = 0;
            PrefixCaptureTicket capture;
        };
        std::vector<Slot> slots{4};

        explicit SrptEngine(DiskPayloadBackend & b) : backend(b) {}
        int slot_count() const override { return 4; }
        int max_context() const override { return 64; }
        bool supports_prefix_store() const override { return true; }
        bool prefix_store_in_backend_snapshots() const override { return true; }
        size_t estimate_prefix_store_bytes(int) const override { return 256; }
        bool token_is_eos(int32_t token) const override { return token == 2; }
        // 1 prefill slice per step of up to 4 tokens so step_slots records exact order.
        StepPlanLimits step_plan_limits(int) const override { return {1, 4, 4, 4}; }
        AdmitResult admit(uint64_t id, const std::vector<int32_t> & p, const SamplerCfg & s) override {
            return admit_with_prefix(id, p, s, {});
        }
        AdmitResult admit_with_prefix(uint64_t, const std::vector<int32_t> & prompt,
                                      const SamplerCfg &, const PrefixStorePlan & plan) override {
            std::lock_guard<std::mutex> lk(mu);
            int chosen = -1;
            for (int i = 0; i < 4; ++i) if (!slots[(size_t)i].active) { chosen = i; break; }
            if (prompt.empty() || chosen < 0) return {AdmitResult::Status::busy, -1, {}};
            slots[(size_t)chosen] = Slot{true, (int)prompt.size(), {}};
            AdmitResult r;
            r.status = AdmitResult::Status::admitted;
            r.slot = chosen;
            if (plan.restore.valid()) {
                r.prefix_store.restore_attempted = true;
                const int idx = (int)plan.restore.id - 1;
                if (backend.snapshot_cur_pos(idx) == plan.restore.tokens) {
                    r.prefix_store.restored = plan.restore;
                    slots[(size_t)chosen].remaining = std::max(1, (int)prompt.size() - plan.restore.tokens);
                } else {
                    r.prefix_store.invalidated = plan.restore;
                }
            }
            if (!r.prefix_store.invalidated.valid() && plan.capture.valid()) {
                slots[(size_t)chosen].capture = plan.capture;
                r.prefix_store.capture = plan.capture;
            }
            cv.notify_all();
            return r;
        }
        StepResult step(const StepPlan & plan) override {
            std::unique_lock<std::mutex> lk(mu);
            StepResult res;
            for (const auto & d : plan.decode) res.decode.push_back({d.slot, 2, false, {}});
            for (const auto & sl : plan.prefills) {
                Slot & s = slots[(size_t)sl.slot];
                step_slots.push_back(sl.slot);
                ++prefill_steps;
                if (sl.slot == 0 && hold_leader_first_chunk) {
                    cv.notify_all();
                    cv.wait_for(lk, std::chrono::seconds(5), [&] { return !hold_leader_first_chunk; });
                }
                s.remaining -= std::min(s.remaining, sl.max_tokens);
                PrefillOutput out;
                out.slot = sl.slot;
                if (s.remaining <= 0) {
                    out.status = PrefillOutput::Status::completed;
                    out.token = 2;
                    if (s.capture.valid()) {
                        const int idx = (int)s.capture.checkpoint.id - 1;
                        backend.slots[idx] = DiskPayloadBackend::make(s.capture.checkpoint.tokens);
                        out.prefix_store.status = PrefixStoreEvent::Status::saved;
                        out.prefix_store.ticket = s.capture;
                        out.prefix_store.bytes = 256;
                        s.capture = {};
                    }
                } else {
                    out.status = PrefillOutput::Status::advanced;
                }
                res.prefills.push_back(std::move(out));
            }
            cv.notify_all();
            return res;
        }
        void retire(int slot) override {
            std::lock_guard<std::mutex> lk(mu);
            slots[(size_t)slot] = Slot{};
            cv.notify_all();
        }
        void discard_prefix_store(PrefixStoreRef cp) override { backend.drop((int)cp.id - 1); }
    };
    struct SrptBackend final : DiskPayloadBackend {
        SrptEngine engine{*this};
        BatchEngine * batch_engine() override { return &engine; }
    };

    auto backend_owner = std::make_unique<SrptBackend>();
    SrptBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 4;
    config.concurrent_prefix_cache = true;
    config.concurrent_prefix_cache_max_bytes = 4096;
    config.admission_coalesce_ms = 0;
    config.shared_prefix_wait_min_tokens = 2;
    HttpServer server(engine, tokenizer, config);

    auto make_job = [&](std::vector<int32_t> prompt, const char * id, int (&fds)[2]) {
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        auto job = std::make_unique<ServerJob>();
        job->fd = fds[0];
        job->req.format = ApiFormat::OPENAI_CHAT;
        job->req.prompt_tokens = std::move(prompt);
        job->req.max_output = 1;
        job->req.stream = false;
        job->req.model = "scheduler-test";
        job->req.response_id = id;
        return job;
    };
    int f0[2]{-1,-1}, f1[2]{-1,-1}, f2[2]{-1,-1}, f3[2]{-1,-1};
    // Leader (slot 0, 12 tokens -> rem 8 after chunk 1): captures prefix {1, 100, 3}.
    std::vector<int32_t> p_leader = {1, 100, 3, 201, 202, 203, 204, 205, 206, 207, 208, 4};
    // Long cold prompt (slot 1, 12 tokens): arrives BEFORE short cold prompt.
    std::vector<int32_t> p_long = {1, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 4};
    // Short cold prompt (slot 2, 6 tokens): arrives AFTER p_long, still > 4 so fits_one_step is false.
    std::vector<int32_t> p_short = {1, 600, 601, 602, 603, 4};
    // Waiter on leader's prefix (waits in prefix_waiters until leader finishes capture).
    std::vector<int32_t> p_waiter = {1, 100, 3, 701, 702, 4};

    auto j_leader = make_job(p_leader, "leader", f0);
    auto j_long   = make_job(p_long, "long", f1);
    auto j_short  = make_job(p_short, "short", f2);
    auto j_waiter = make_job(p_waiter, "waiter", f3);

    struct SchedGuard {
        HttpServer & srv;
        std::thread & t;
        ~SchedGuard() {
            SchedulerTestHarness::stop(srv);
            if (t.joinable()) t.join();
        }
    };

    std::thread sched([&] { SchedulerTestHarness::run(server, backend.engine); });
    SchedGuard sched_guard{server, sched};
    SchedulerTestHarness::enqueue(server, j_leader.get());
    {
        std::unique_lock<std::mutex> lk(backend.engine.mu);
        TEST_ASSERT(backend.engine.cv.wait_for(lk, std::chrono::seconds(5),
            [&] { return backend.engine.prefill_steps >= 1; }));
    }
    // Leader (slot 0) is paused inside step() chunk 1. Enqueue long (12),
    // short (6), and waiter (binds to leader=slot 0) before releasing chunk 1,
    // so all three enter the cohort together ahead of chunk 2.
    SchedulerTestHarness::enqueue(server, j_long.get());
    SchedulerTestHarness::enqueue(server, j_short.get());
    SchedulerTestHarness::enqueue(server, j_waiter.get());
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    {
        std::lock_guard<std::mutex> lk(backend.engine.mu);
        backend.engine.hold_leader_first_chunk = false;
        backend.engine.cv.notify_all();
    }
    for (ServerJob * j : {j_leader.get(), j_long.get(), j_short.get(), j_waiter.get()}) {
        std::unique_lock<std::mutex> lk(j->mu);
        TEST_ASSERT(j->cv.wait_for(lk, std::chrono::seconds(5), [&] { return j->done; }));
    }
    SchedulerTestHarness::stop(server);
    sched.join();
    for (int fd : {f0[0], f0[1], f1[0], f1[1], f2[0], f2[1], f3[0], f3[1]}) close(fd);
    unlink(path.c_str());

    // Leader (slot 0) must finish its 2nd/3rd chunks before cold prompts despite rem=8 > rem=6,
    // and then short cold (slot 2, rem=6) must run before long cold (slot 1, rem=12).
    const auto & s = backend.engine.step_slots;
    auto first_slot1 = std::find(s.begin(), s.end(), 1);
    auto first_slot2 = std::find(s.begin(), s.end(), 2);
    TEST_ASSERT(first_slot2 != s.end() && first_slot1 != s.end());
    TEST_ASSERT(first_slot2 < first_slot1);
    // Leader (slot 0) ran its remaining chunks before slot 2 started.
    TEST_ASSERT(s.size() >= 4 && s[0] == 0 && s[1] == 0 && s[2] == 0);
}

// #1104 shared scheduler behavior: once an intermediate prefill chunk saves a
// prefix capture, the scheduler calls KvCache::plan_followup_capture() and
// BatchEngine::arm_followup_capture() for deeper turn boundaries.
TEST_CASE(ServerUnitFixture, test_arm_followup_capture_arms_deep_capture_after_first_capture) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    struct FollowupEngine final : BatchEngine {
        DiskPayloadBackend & backend;
        std::mutex mu;
        std::condition_variable cv;
        int arm_calls = 0;
        int armed_restored_tokens = 0;
        int armed_target_tokens = 0;
        int saved_events = 0;
        int prefill_chunks = 0;
        PrefixCaptureTicket active_capture;
        bool active = false;

        explicit FollowupEngine(DiskPayloadBackend & b) : backend(b) {}
        int slot_count() const override { return 2; }
        int max_context() const override { return 64; }
        bool supports_prefix_store() const override { return true; }
        bool prefix_store_in_backend_snapshots() const override { return true; }
        size_t estimate_prefix_store_bytes(int) const override { return 256; }
        bool token_is_eos(int32_t token) const override { return token == 2; }
        StepPlanLimits step_plan_limits(int) const override { return {1, 3, 3, 3}; }
        AdmitResult admit(uint64_t id, const std::vector<int32_t> & p, const SamplerCfg & s) override {
            return admit_with_prefix(id, p, s, {});
        }
        AdmitResult admit_with_prefix(uint64_t, const std::vector<int32_t> & prompt,
                                      const SamplerCfg &, const PrefixStorePlan & plan) override {
            std::lock_guard<std::mutex> lk(mu);
            if (active || prompt.empty()) return {AdmitResult::Status::busy, -1, {}};
            active = true;
            active_capture = plan.capture;
            AdmitResult r;
            r.status = AdmitResult::Status::admitted;
            r.slot = 0;
            r.prefix_store.capture = plan.capture;
            return r;
        }
        bool arm_followup_capture(int slot, PrefixCaptureTicket ticket, int restored_tokens) override {
            std::lock_guard<std::mutex> lk(mu);
            if (slot != 0 || !ticket.valid()) return false;
            ++arm_calls;
            armed_restored_tokens = restored_tokens;
            armed_target_tokens = ticket.checkpoint.tokens;
            active_capture = ticket;
            return true;
        }
        StepResult step(const StepPlan & plan) override {
            std::lock_guard<std::mutex> lk(mu);
            StepResult res;
            for (const auto & d : plan.decode) res.decode.push_back({d.slot, 2, false, {}});
            for (const auto & sl : plan.prefills) {
                ++prefill_chunks;
                PrefillOutput out;
                out.slot = sl.slot;
                // Prompt has 10 tokens; chunks of 3 complete on chunk 4 (tokens 3, 6, 9, 10).
                out.status = prefill_chunks >= 4
                    ? PrefillOutput::Status::completed
                    : PrefillOutput::Status::advanced;
                if (out.status == PrefillOutput::Status::completed) out.token = 2;
                if (active_capture.valid() &&
                    prefill_chunks * 3 >= active_capture.checkpoint.tokens) {
                    const int idx = (int)active_capture.checkpoint.id - 1;
                    backend.slots[idx] = DiskPayloadBackend::make(active_capture.checkpoint.tokens);
                    out.prefix_store.status = PrefixStoreEvent::Status::saved;
                    out.prefix_store.ticket = active_capture;
                    out.prefix_store.bytes = 256;
                    active_capture = {};
                    ++saved_events;
                }
                res.prefills.push_back(std::move(out));
            }
            cv.notify_all();
            return res;
        }
        void retire(int) override {
            std::lock_guard<std::mutex> lk(mu);
            active = false;
            active_capture = {};
        }
        void discard_prefix_store(PrefixStoreRef cp) override { backend.drop((int)cp.id - 1); }
    };
    struct FollowupBackend final : DiskPayloadBackend {
        FollowupEngine engine{*this};
        BatchEngine * batch_engine() override { return &engine; }
    };

    auto backend_owner = std::make_unique<FollowupBackend>();
    FollowupBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 4;
    config.concurrent_prefix_cache = true;
    config.concurrent_prefix_cache_max_bytes = 4096;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);

    int fds[2]{-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    auto job = std::make_unique<ServerJob>();
    job->fd = fds[0];
    job->req.format = ApiFormat::OPENAI_CHAT;
    // Tools declared -> first capture prefers the head boundary (3), then
    // plan_followup_capture + arm_followup_capture arms the deeper boundary (10).
    job->req.tools = json::array({{{"type", "function"}, {"function", {{"name", "ls"}}}}});
    // Boundaries at {3, 5, 8, 10}: first capture at 3 triggers follow-up capture at 10.
    job->req.prompt_tokens = {1, 100, 3, 101, 4, 102, 2, 3, 103, 4};
    job->req.max_output = 1;
    job->req.stream = false;
    job->req.model = "scheduler-test";
    job->req.response_id = "followup";

    std::thread sched([&] { SchedulerTestHarness::run(server, backend.engine); });
    SchedulerTestHarness::enqueue(server, job.get());
    {
        std::unique_lock<std::mutex> lk(job->mu);
        TEST_ASSERT(job->cv.wait_for(lk, std::chrono::seconds(5), [&] { return job->done; }));
    }
    SchedulerTestHarness::stop(server);
    sched.join();
    close(fds[0]);
    close(fds[1]);
    unlink(path.c_str());

    TEST_ASSERT(backend.engine.arm_calls >= 1);
    TEST_ASSERT(backend.engine.armed_restored_tokens == 3);
    TEST_ASSERT(backend.engine.armed_target_tokens > 3);
    TEST_ASSERT(backend.engine.saved_events >= 2);
}

TEST_CASE(ServerUnitFixture, test_prefix_cache_structural_index_parity) {
    // Verify select_inline_evict_victim() with colliding lengths, shared ancestors,
    // protected, skip, and held masks.
    {
        std::vector<std::vector<int32_t>> ids = {
            {1, 10},                // 0: ancestor of 1, 2
            {1, 10, 20},            // 1: ancestor of 2 (edit backup)
            {1, 10, 20, 30},        // 2: leaf (len=4)
            {2, 10, 20, 30},        // 3: same len=4 leaf, distinct root
            {3, 10, 20, 30},        // 4: same len=4 leaf, distinct root
            {4, 10},                // 5: same len=2 leaf, distinct root
        };
        std::vector<const std::vector<int32_t> *> ptrs;
        for (const auto & v : ids) ptrs.push_back(&v);
        std::vector<bool> prot = {true, false, false, false, false, false};
        std::vector<bool> held = {false, false, false, true, false, false};
        // Backup 1 is behind leaf 2; skipping leaf 2 spares backup 1 and evicts leaf 4 (3 is held).
        TEST_ASSERT(select_inline_evict_victim(ptrs, &prot, /*skip_index=*/-1, &held) == 1);
        TEST_ASSERT(select_inline_evict_victim(ptrs, &prot, /*skip_index=*/2, &held) == 4);
    }

    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    PrefixCache cache(16, tokenizer);
    std::vector<std::vector<int32_t>> stored;
    std::vector<int> slots;

    // Populate 14 entries across 4 conversation trees with varying depths and shared prefixes.
    const std::vector<int32_t> sys_a = {1, 100, 101, 102, 3};
    const std::vector<int32_t> sys_b = {1, 200, 201, 202, 3};
    for (int t = 0; t < 4; ++t) {
        std::vector<int32_t> conv = sys_a;
        for (int k = 0; k <= t; ++k) {
            conv.push_back(1000 + k);
            conv.push_back(4);
        }
        stored.push_back(conv);
        slots.push_back(t);
        cache.confirm_inline_snap(t, static_cast<int>(conv.size()), conv, t == 0, 100);
    }
    for (int t = 0; t < 4; ++t) {
        std::vector<int32_t> conv = sys_b;
        for (int k = 0; k <= t; ++k) {
            conv.push_back(2000 + k);
            conv.push_back(4);
        }
        stored.push_back(conv);
        slots.push_back(4 + t);
        cache.confirm_inline_snap(4 + t, static_cast<int>(conv.size()), conv, false, 100);
    }
    // Same-length distinct prefixes (colliding lengths in structural bucket).
    for (int j = 0; j < 6; ++j) {
        std::vector<int32_t> flat = {1, 3000 + j, 3001 + j, 3002 + j, 4};
        stored.push_back(flat);
        slots.push_back(8 + j);
        cache.confirm_inline_snap(8 + j, static_cast<int>(flat.size()), flat, false, 100);
    }

    // Check lookup_candidate() & fast_cached_prefix_len() against exact brute-force longest prefix.
    // Note: lookup_candidate's `precomputed_boundaries` is an optional hint only and does not
    // filter candidate matches; lookup_candidate returns the longest matching cached prefix <= max_prefix_tokens.
    auto check_query = [&](const std::vector<int32_t> & query,
                           const std::vector<int> & bounds,
                           int max_prefix_tokens = -1) {
        const int cap = max_prefix_tokens >= 0
            ? max_prefix_tokens
            : static_cast<int>(query.size());
        int best_slot = -1;
        int best_len = 0;
        for (size_t i = 0; i < stored.size(); ++i) {
            const auto & e = stored[i];
            if (e.size() > query.size()) continue;
            if (static_cast<int>(e.size()) > cap) continue;
            if (!std::equal(e.begin(), e.end(), query.begin())) continue;
            const int len = static_cast<int>(e.size());
            if (len > best_len) {
                best_len = len;
                best_slot = slots[i];
            }
        }
        const auto got = cache.lookup_candidate(
            query, cap,
            bounds.empty() ? nullptr : &bounds);
        TEST_ASSERT(got.second == best_len);
        if (best_len > 0) TEST_ASSERT(got.first == best_slot);

        // fast_cached_prefix_len requires strict prefix (< query.size()).
        int best_strict = 0;
        for (size_t i = 0; i < stored.size(); ++i) {
            const auto & e = stored[i];
            if (e.size() < query.size() &&
                std::equal(e.begin(), e.end(), query.begin())) {
                best_strict = std::max(best_strict, static_cast<int>(e.size()));
            }
        }
        TEST_ASSERT(cache.fast_cached_prefix_len(query) == best_strict);
    };

    // Exact boundary hits, capped max_prefix_tokens probes, and misses.
    {
        auto q1 = stored[3];
        q1.push_back(999);
        check_query(q1, {static_cast<int>(stored[1].size()),
                         static_cast<int>(stored[3].size())});
        // max_prefix_tokens caps the candidate down to an earlier turn boundary.
        check_query(q1, {}, static_cast<int>(stored[1].size()));
        // Unmatched prompt.
        check_query({1, 99999, 4}, {3});
        // Same-length colliding bucket lookups.
        for (int j = 0; j < 6; ++j) {
            auto qf = stored[8 + (size_t)j];
            qf.push_back(42);
            check_query(qf, {static_cast<int>(stored[8 + (size_t)j].size())});
        }
    }

    // Reserve + evict when cache is full (16 slots) and verify victim is always valid.
    for (int j = 0; j < 2; ++j) {
        std::vector<int32_t> extra = {1, 4000 + j, 4001, 4002, 4};
        cache.confirm_inline_snap(14 + j, static_cast<int>(extra.size()), extra, false, 100);
    }
    {
        std::vector<int32_t> new_turn = {1, 5000, 3, 5001, 4};
        auto res = cache.reserve_inline_snap(
            new_turn, /*restored_prefix_len=*/0, /*prefer_tools_boundary=*/false,
            /*forced_cut=*/3);
        TEST_ASSERT(res.active());
        // Slot 0 was protected; eviction must not pick slot 0.
        TEST_ASSERT(res.slot() != 0);
        res.cancel();
    }

    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_scheduler_ready_waiter_wave_coalescing) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    struct CoalesceEngine final : BatchEngine {
        DiskPayloadBackend & backend;
        std::mutex mu;
        std::condition_variable cv;
        bool hold_leader_first_chunk = true;
        int prefill_steps = 0;
        int max_waiter_batch = 0;
        struct Slot {
            bool active = false;
            int remaining = 0;
            PrefixCaptureTicket capture;
        };
        std::array<Slot, 10> slots{};

        explicit CoalesceEngine(DiskPayloadBackend & b) : backend(b) {}
        int slot_count() const override { return 10; }
        int max_context() const override { return 64; }
        bool supports_prefix_store() const override { return true; }
        bool prefix_store_in_backend_snapshots() const override { return true; }
        size_t estimate_prefix_store_bytes(int) const override { return 128; }
        bool token_is_eos(int32_t token) const override { return token == 2; }
        StepPlanLimits step_plan_limits(int) const override { return {10, 8, 80, 4}; }

        AdmitResult admit(uint64_t id, const std::vector<int32_t> & p, const SamplerCfg & s) override {
            return admit_with_prefix(id, p, s, {});
        }
        AdmitResult admit_with_prefix(uint64_t, const std::vector<int32_t> & prompt,
                                      const SamplerCfg &, const PrefixStorePlan & plan) override {
            std::lock_guard<std::mutex> lk(mu);
            int chosen = -1;
            for (int i = 0; i < 10; ++i) {
                if (!slots[(size_t)i].active) { chosen = i; break; }
            }
            if (prompt.empty() || chosen < 0) return {AdmitResult::Status::busy, -1, {}};
            slots[(size_t)chosen] = Slot{true, static_cast<int>(prompt.size()), {}};
            AdmitResult r;
            r.status = AdmitResult::Status::admitted;
            r.slot = chosen;
            if (plan.restore.valid()) {
                r.prefix_store.restore_attempted = true;
                const int idx = static_cast<int>(plan.restore.id) - 1;
                if (backend.snapshot_cur_pos(idx) == plan.restore.tokens) {
                    r.prefix_store.restored = plan.restore;
                    slots[(size_t)chosen].remaining = std::max(
                        1, static_cast<int>(prompt.size()) - plan.restore.tokens);
                } else {
                    r.prefix_store.invalidated = plan.restore;
                }
            }
            if (!r.prefix_store.invalidated.valid() && plan.capture.valid()) {
                slots[(size_t)chosen].capture = plan.capture;
                r.prefix_store.capture = plan.capture;
            }
            cv.notify_all();
            return r;
        }
        StepResult step(const StepPlan & plan) override {
            std::unique_lock<std::mutex> lk(mu);
            StepResult res;
            for (const auto & d : plan.decode) res.decode.push_back({d.slot, 2, false, {}});
            if (plan.prefills.size() > 1) {
                max_waiter_batch = std::max(max_waiter_batch, static_cast<int>(plan.prefills.size()));
            }
            for (const auto & sl : plan.prefills) {
                Slot & s = slots[(size_t)sl.slot];
                ++prefill_steps;
                if (sl.slot == 0 && hold_leader_first_chunk) {
                    cv.notify_all();
                    cv.wait_for(lk, std::chrono::seconds(5), [&] { return !hold_leader_first_chunk; });
                }
                s.remaining -= std::min(s.remaining, sl.max_tokens);
                PrefillOutput out;
                out.slot = sl.slot;
                if (s.remaining <= 0) {
                    out.status = PrefillOutput::Status::completed;
                    out.token = 2;
                    if (s.capture.valid()) {
                        const int idx = static_cast<int>(s.capture.checkpoint.id) - 1;
                        backend.slots[idx] = DiskPayloadBackend::make(s.capture.checkpoint.tokens);
                        out.prefix_store.status = PrefixStoreEvent::Status::saved;
                        out.prefix_store.ticket = s.capture;
                        out.prefix_store.bytes = 128;
                        s.capture = {};
                    }
                } else {
                    out.status = PrefillOutput::Status::advanced;
                }
                res.prefills.push_back(std::move(out));
            }
            cv.notify_all();
            return res;
        }
        void retire(int slot) override {
            std::lock_guard<std::mutex> lk(mu);
            slots[(size_t)slot] = Slot{};
            cv.notify_all();
        }
        void discard_prefix_store(PrefixStoreRef cp) override {
            backend.drop(static_cast<int>(cp.id) - 1);
        }
    };
    struct CoalesceBackend final : DiskPayloadBackend {
        CoalesceEngine engine{*this};
        BatchEngine * batch_engine() override { return &engine; }
    };

    auto backend_owner = std::make_unique<CoalesceBackend>();
    CoalesceBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 16;
    config.concurrent_prefix_cache = true;
    config.concurrent_prefix_cache_max_bytes = 8192;
    config.admission_coalesce_ms = 200;
    config.shared_prefix_wait_min_tokens = 2;
    HttpServer server(engine, tokenizer, config);

    auto make_job = [&](std::vector<int32_t> prompt, const char * id, int (&fds)[2]) {
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        auto job = std::make_unique<ServerJob>();
        job->fd = fds[0];
        job->req.format = ApiFormat::OPENAI_CHAT;
        job->req.prompt_tokens = std::move(prompt);
        job->req.max_output = 1;
        job->req.stream = false;
        job->req.model = "scheduler-test";
        job->req.response_id = id;
        return job;
    };

    int fds[10][2];
    for (auto & pair : fds) { pair[0] = -1; pair[1] = -1; }
    std::vector<std::unique_ptr<ServerJob>> jobs;
    jobs.push_back(make_job({1, 100, 3, 201, 202, 203, 204, 4}, "leader", fds[0]));
    for (int i = 1; i <= 9; ++i) {
        jobs.push_back(make_job({1, 100, 3, 300 + i, 4}, "waiter", fds[i]));
    }

    struct SchedGuard {
        HttpServer & srv;
        std::thread & t;
        ~SchedGuard() {
            SchedulerTestHarness::stop(srv);
            if (t.joinable()) t.join();
        }
    };
    std::thread sched([&] { SchedulerTestHarness::run(server, backend.engine); });
    SchedGuard guard{server, sched};

    SchedulerTestHarness::enqueue(server, jobs[0].get());
    {
        std::unique_lock<std::mutex> lk(backend.engine.mu);
        TEST_ASSERT(backend.engine.cv.wait_for(lk, std::chrono::seconds(5),
            [&] { return backend.engine.prefill_steps >= 1; }));
    }
    for (int i = 1; i <= 9; ++i) {
        SchedulerTestHarness::enqueue(server, jobs[(size_t)i].get());
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    {
        std::lock_guard<std::mutex> lk(backend.engine.mu);
        backend.engine.hold_leader_first_chunk = false;
        backend.engine.cv.notify_all();
    }
    for (auto & j : jobs) {
        std::unique_lock<std::mutex> lk(j->mu);
        TEST_ASSERT(j->cv.wait_for(lk, std::chrono::seconds(5), [&] { return j->done; }));
    }
    SchedulerTestHarness::stop(server);
    sched.join();
    for (auto & pair : fds) { close(pair[0]); close(pair[1]); }
    unlink(path.c_str());

    // All 9 ReadyWaiters must drain into a single 9-lane prefill wave together!
    TEST_ASSERT(backend.engine.max_waiter_batch == 9);
}

#endif  // #if !defined(_WIN32)

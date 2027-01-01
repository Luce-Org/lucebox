// Unit tests for server components (shard 6/8) — no GPU, no model files required.
#include "test_server_unit_common.hpp"

TEST_CASE(ServerUnitFixture, test_server_config_cache_defaults) {
    ServerConfig cfg;
    TEST_ASSERT(cfg.prefix_cache_cap == 32);
    TEST_ASSERT(cfg.concurrent_prefix_cache_max_bytes == ServerConfig::kPrefixCacheBudgetAuto);
    TEST_ASSERT(!cfg.concurrent_prefix_cache);
    TEST_ASSERT(cfg.prefill_cache_cap == 0);
}

// ═══════════════════════════════════════════════════════════════════════
// /props body shape tests (model-free)
//
// Verify build_props_body's new wholesale-sidecar `model_card` + new
// `budget_envelope` section per docs/specs/props-endpoint.md §4.9 / §4.X.
// ═══════════════════════════════════════════════════════════════════════

namespace {
static ServerConfig make_props_config_with_sidecar(const json & sidecar) {
    ServerConfig cfg;
    cfg.arch                    = "qwen35";
    cfg.model_path              = "/tmp/fake/model.gguf";
    cfg.model_card_source_label = "share/model_cards/qwen3.6-27b.json";
    cfg.model_card_json         = sidecar;
    cfg.default_max_tokens      = 32768;
    cfg.hard_limit_reply_budget = 512;
    cfg.think_max_tokens        = 32256;
    cfg.effort_tiers.low    = 4032;
    cfg.effort_tiers.medium = 16128;
    cfg.effort_tiers.high   = 32256;
    cfg.effort_tiers.x_high = 56832;
    cfg.effort_tiers.max    = 81408;
    return cfg;
}
}  // namespace

TEST_CASE(ServerUnitFixture, test_model_card_env_override_beats_cwd) {
    // LUCE_MODEL_CARDS_DIR used to be the LAST candidate, tried after the cwd-relative
    // "share/model_cards". Running from a directory that happened to contain one silently
    // ignored the operator's explicit override. An explicit setting must win.
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "dflash-mc-env-test";
    const auto envdir = root / "explicit";
    fs::remove_all(root);
    fs::create_directories(envdir);

    // A card the resolver can only have found via the env var.
    {
        FILE * f = std::fopen((envdir / "env-probe-model.json").string().c_str(), "w");
        TEST_ASSERT(f != nullptr);
        std::fprintf(f, "{\"name\":\"env-probe-model\",\"source\":\"test\","
                        "\"verified_at\":\"2026-08-04\",\"max_tokens\":4321}");
        std::fclose(f);
    }

    const char * prev = std::getenv("LUCE_MODEL_CARDS_DIR");
    const std::string saved = prev ? prev : "";
    luce_setenv("LUCE_MODEL_CARDS_DIR", envdir.string().c_str());

    auto card = luce::common::resolve_model_card("", "env-probe-model", "deepseek4", "");

    if (saved.empty()) luce_unsetenv("LUCE_MODEL_CARDS_DIR");
    else luce_setenv("LUCE_MODEL_CARDS_DIR", saved.c_str());
    fs::remove_all(root);

    // Resolved from the env dir, not the deepseek4 family fallback (which gives 32768).
    TEST_ASSERT(card.max_tokens == 4321);
    TEST_ASSERT(card.source_label != "family:deepseek4");
}

TEST_CASE(ServerUnitFixture, test_model_card_family_fallback_deepseek4) {
    // deepseek4 had NO family entry, so every DeepSeek4 artifact -- including the
    // published ROCmFPX GGUFs -- fell through to the hard fallback, taking a generic
    // 16000-token ceiling that is a placeholder rather than a measured property of the
    // model, and reporting model_card = null on /props.
    //
    // Pins the branch rather than the exact ceiling: an operator is expected to ship a
    // sidecar for the real figures, and the fallback is deliberately conservative.
    // What must not regress is that deepseek4 resolves to a FAMILY card at all, and
    // carries the wider reply budget rather than the terse 512 default.
    auto card = luce::common::resolve_model_card("", "", "deepseek4", "");
    TEST_ASSERT(card.source_label == "family:deepseek4");
    TEST_ASSERT(card.max_tokens == 32768);
    TEST_ASSERT(card.hard_limit_reply_budget == 4096);

    // An unknown architecture must still fall through, or the safety net would mask
    // genuinely unsupported models.
    auto unknown = luce::common::resolve_model_card("", "", "not-a-real-arch", "");
    TEST_ASSERT(unknown.source_label != "family:not-a-real-arch");
}

TEST_CASE(ServerUnitFixture, test_model_card_family_fallback_bailingmoe3) {
    auto card = luce::common::resolve_model_card("", "", "bailingmoe3", "");
    TEST_ASSERT(card.source_label == "family:bailingmoe3");
    TEST_ASSERT(card.max_tokens == 32768);
    TEST_ASSERT(card.sampling.has_temperature);
    TEST_ASSERT(std::abs(card.sampling.temperature - 0.6f) < 1.0e-6f);
    TEST_ASSERT(card.sampling.has_top_p);
    TEST_ASSERT(std::abs(card.sampling.top_p - 0.95f) < 1.0e-6f);
    TEST_ASSERT(card.sampling.has_top_k);
    TEST_ASSERT(card.sampling.top_k == 20);
}

TEST_CASE(ServerUnitFixture, test_props_model_card_wholesale_sidecar) {
    // When a sidecar was loaded, /props.model_card is the parsed sidecar
    // JSON verbatim: every field from the file, including extra blocks
    // such as sampling_no_thinking that preflight tooling reads.
    json sidecar = {
        {"name",         "Qwen3.6 27B"},
        {"source",       "https://huggingface.co/Qwen/Qwen3.6-27B"},
        {"verified_at", "2026-05-23"},
        {"max_tokens",   32768},
        {"complex_problem_max_tokens", 81920},
        {"sampling", {
            {"temperature", 1.0},
            {"top_p",       0.95},
            {"top_k",       20},
        }},
        {"sampling_no_thinking", {
            {"temperature", 0.7}, {"top_p", 0.80}, {"presence_penalty", 1.5},
        }},
        {"reasoning_effort_tiers", {
            {"low",    4032},
            {"medium", 16128},
            {"high",   32256},
            {"x-high", 56832},
            {"max",    81408},
        }},
        {"notes", "test card"},
    };
    ServerConfig cfg = make_props_config_with_sidecar(sidecar);
    Tokenizer    tok;
    PrefixCache  pc(0, tok);
    ToolMemory   tm;
    json body = build_props_body(cfg, pc, tm);
    TEST_ASSERT_MSG(body["model_card"] == sidecar, body["model_card"].dump());
    // budget_envelope names the sidecar path; model_card.source stays the upstream URL.
    TEST_ASSERT(body["budget_envelope"]["model_card_source"] == "share/model_cards/qwen3.6-27b.json");
}

TEST_CASE(ServerUnitFixture, test_kvflash_recall_mode_is_the_backends_reselect_mode) {
    using luce::server::kvflash_recall_mode;
    TEST_ASSERT(kvflash_recall_mode("qwen35", "4", "drafter").empty());   // standalone mode 4 is retired
    TEST_ASSERT(kvflash_recall_mode("qwen35", "4", "lru").empty());       // --kvflash-policy lru turns recall off
    TEST_ASSERT(kvflash_recall_mode("qwen35", "5", "drafter") == "prefill-reselect=5");  // mode 5 (PFlash v3)
    TEST_ASSERT(kvflash_recall_mode("qwen35", "5", "lru").empty());       // --kvflash-policy lru turns recall off
    TEST_ASSERT(kvflash_recall_mode("qwen35", "3", "drafter").empty());   // retired mode
    TEST_ASSERT(kvflash_recall_mode("qwen35", "0", "drafter").empty());   // the user turned recall off
    TEST_ASSERT(kvflash_recall_mode("qwen35", "", "drafter").empty());
    TEST_ASSERT(kvflash_recall_mode("gemma4", "5", "drafter").empty());   // no recall on other architectures
}

TEST_CASE(ServerUnitFixture, test_props_kvflash_disabled_without_the_flag) {
    ServerConfig cfg;
    cfg.arch = "qwen35";
    Tokenizer   tok;
    PrefixCache pc(0, tok);
    ToolMemory  tm;
    json body = build_props_body(cfg, pc, tm);
    TEST_ASSERT(body.contains("kvflash"));
    TEST_ASSERT(body["kvflash"]["enabled"].get<bool>() == false);
    TEST_ASSERT(body["kvflash"]["pool_tokens"].get<int>() == 0);
    TEST_ASSERT(body["kvflash"]["mode"].is_string());
    TEST_ASSERT(body["kvflash"]["mode"].get<std::string>().empty());
}

TEST_CASE(ServerUnitFixture, test_props_kvflash_reports_pool_and_recall) {
    ServerConfig cfg;
    cfg.arch                = "qwen35";
    cfg.kvflash_enabled     = true;
    cfg.kvflash_pool_tokens = 16384;
    cfg.kvflash_recall_mode = luce::server::kvflash_recall_mode("qwen35", "5", "drafter");
    Tokenizer   tok;
    PrefixCache pc(0, tok);
    ToolMemory  tm;
    json body = build_props_body(cfg, pc, tm);
    TEST_ASSERT(body["kvflash"]["enabled"].get<bool>());
    TEST_ASSERT(body["kvflash"]["pool_tokens"].get<int>() == 16384);
    TEST_ASSERT(body["kvflash"]["mode"].get<std::string>() == "prefill-reselect=5");

    ModelBackend::KvFlashStatus ks;
    TEST_ASSERT(ks.mode_string().empty());
    ks.mode = 5;
    TEST_ASSERT(ks.mode_string() == "prefill-reselect=5");
    ks.mode = 0;
    ks.mode_label = "dsa-indexer";
    TEST_ASSERT(ks.mode_string() == "dsa-indexer");
}

TEST_CASE(ServerUnitFixture, test_props_model_card_null_on_family_fallback) {
    // When family or hard fallback was used (no sidecar), /props.model_card
    // is JSON null. The budget_envelope still carries the resolved values.
    ServerConfig cfg;
    cfg.arch                    = "qwen35";
    cfg.model_card_source_label = "family:qwen35";
    cfg.model_card_json         = nullptr;  // no sidecar parsed
    cfg.default_max_tokens      = 32768;
    cfg.hard_limit_reply_budget = 512;
    cfg.think_max_tokens        = 32256;
    Tokenizer    tok;
    PrefixCache  pc(0, tok);
    ToolMemory   tm;
    json body = build_props_body(cfg, pc, tm);

    TEST_ASSERT(body.contains("model_card"));
    TEST_ASSERT(body["model_card"].is_null());
    // budget_envelope still present and carries the family-fallback label.
    TEST_ASSERT(body.contains("budget_envelope"));
    TEST_ASSERT(body["budget_envelope"]["model_card_source"].get<std::string>() ==
                "family:qwen35");
    TEST_ASSERT(body["budget_envelope"]["default_max_tokens"].get<int>() == 32768);
}

TEST_CASE(ServerUnitFixture, test_props_deepseek4_reasoning_capability) {
    ServerConfig cfg;
    cfg.arch = "deepseek4";
    Tokenizer tok;
    PrefixCache pc(0, tok);
    ToolMemory tm;
    const json body = build_props_body(cfg, pc, tm);

    TEST_ASSERT(body["reasoning"]["supported"].get<bool>());
    TEST_ASSERT(body["reasoning"]["supported_efforts"] ==
                json::array({"low", "high", "max"}));
    TEST_ASSERT(body["capabilities"]["reasoning_supported"].get<bool>());
    TEST_ASSERT(body["capabilities"]["tools_supported"].get<bool>());
}

TEST_CASE(ServerUnitFixture, test_props_budget_envelope_shape) {
    // budget_envelope is always present with all five fields and the
    // expected effort_tiers vocabulary (low|medium|high|x-high|max).
    // Values mirror ServerConfig regardless of what the sidecar carried.
    json sidecar = {
        {"name",        "Qwen3.6 27B"},
        {"source",      "https://huggingface.co/Qwen/Qwen3.6-27B"},
        {"verified_at", "2026-05-23"},
        {"max_tokens",  32768},
    };
    ServerConfig cfg = make_props_config_with_sidecar(sidecar);
    // Simulate CLI override: budget_envelope reflects the runtime value,
    // which may diverge from the sidecar (here, 16000 != sidecar 32768).
    cfg.default_max_tokens      = 16000;
    cfg.hard_limit_reply_budget = 512;
    cfg.think_max_tokens        = 15488;
    cfg.effort_tiers.low    = 100;
    cfg.effort_tiers.medium = 200;
    cfg.effort_tiers.high   = 300;
    cfg.effort_tiers.x_high = 400;
    cfg.effort_tiers.max    = 500;

    Tokenizer    tok;
    PrefixCache  pc(0, tok);
    ToolMemory   tm;
    json body = build_props_body(cfg, pc, tm);

    TEST_ASSERT(body.contains("budget_envelope"));
    const json & be = body["budget_envelope"];
    TEST_ASSERT(be["model_card_source"].get<std::string>() ==
                "share/model_cards/qwen3.6-27b.json");
    TEST_ASSERT(be["default_max_tokens"].get<int>() == 16000);
    TEST_ASSERT(be["hard_limit_reply_budget"].get<int>() == 512);
    TEST_ASSERT(be["think_max_tokens"].get<int>() == 15488);
    TEST_ASSERT(be["effort_tiers"]["low"].get<int>()    == 100);
    TEST_ASSERT(be["effort_tiers"]["medium"].get<int>() == 200);
    TEST_ASSERT(be["effort_tiers"]["high"].get<int>()   == 300);
    TEST_ASSERT(be["effort_tiers"]["x-high"].get<int>() == 400);
    TEST_ASSERT(be["effort_tiers"]["max"].get<int>()    == 500);

    // Sanity: budget_envelope can diverge from model_card.max_tokens
    // (CLI override case). Verifies the two sections aren't a tautology.
    TEST_ASSERT(body["model_card"]["max_tokens"].get<int>() == 32768);
    TEST_ASSERT(be["default_max_tokens"].get<int>() == 16000);

    // Sanity: props_schema 3 (schema 3 dropped three pflash fields).
    TEST_ASSERT(body["server"]["props_schema"].get<int>() == 3);
}

// ─── /props.runtime captures full config (§4.16) ──────────────────────
// Snapshot/bench tooling reads /props.runtime wholesale into
// result.json.server_info; this test pins the field set so additions
// elsewhere don't accidentally drop a knob we depend on for forensics.
TEST_CASE(ServerUnitFixture, test_props_runtime_shape) {
    ServerConfig cfg = make_props_config_with_sidecar(json{
        {"name", "Qwen3.6 27B"},
        {"source", "https://huggingface.co/Qwen/Qwen3.6-27B"},
        {"verified_at", "2026-05-23"},
        {"max_tokens", 32768},
    });
    cfg.runtime_backend = "cuda";
    cfg.fa_window       = 2048;
    cfg.kv_cache_k      = "tq3_0";
    cfg.kv_cache_v      = "tq3_0";
    cfg.lazy_draft      = false;
    cfg.draft_residency = DraftResidencyPolicy::Persistent;
    cfg.target_sharding = false;
    cfg.chunk           = 512;
    cfg.target_device   = "auto:0";
    cfg.draft_device    = "auto:0";
    TEST_ASSERT(cfg.admission_coalesce_ms == 20);

    Tokenizer    tok;
    PrefixCache  pc(0, tok);
    ToolMemory   tm;
    json body = build_props_body(cfg, pc, tm);

    TEST_ASSERT(body.contains("runtime"));
    const json & rt = body["runtime"];
    TEST_ASSERT(rt["backend"].get<std::string>()         == "cuda");
    TEST_ASSERT(rt["fa_window"].get<int>()               == 2048);
    TEST_ASSERT(rt["kv_cache_k"].get<std::string>()      == "tq3_0");
    TEST_ASSERT(rt["kv_cache_v"].get<std::string>()      == "tq3_0");
    TEST_ASSERT(rt["lazy_draft"].get<bool>()             == false);
    TEST_ASSERT(rt["draft_residency"].get<std::string>() == "persistent");
    TEST_ASSERT(rt["target_sharding"].get<bool>()        == false);
    TEST_ASSERT(rt["chunk"].get<int>()                   == 512);
    TEST_ASSERT(rt["target_device"].get<std::string>()   == "auto:0");
    TEST_ASSERT(rt["draft_device"].get<std::string>()    == "auto:0");
    const json & pc_props = body["prefix_cache"];
    TEST_ASSERT(pc_props.contains("max_resident_bytes"));
    TEST_ASSERT(pc_props.contains("resident_bytes"));
    TEST_ASSERT(pc_props.contains("budget_skips"));
    TEST_ASSERT(pc_props.contains("capture_attempts"));
    TEST_ASSERT(pc_props.contains("capture_failures"));
    TEST_ASSERT(pc_props.contains("capture_stall_ms_total"));
    TEST_ASSERT(pc_props.contains("capture_stall_ms_max"));
    TEST_ASSERT(pc_props.contains("restore_attempts"));
    TEST_ASSERT(pc_props.contains("restore_invalidations"));
    TEST_ASSERT(pc_props.contains("restore_stall_ms_total"));
    TEST_ASSERT(pc_props.contains("restore_stall_ms_max"));
    TEST_ASSERT(rt["continuous_batching"]["admission_coalesce_ms"]
                    .get<int>() == 20);
    TEST_ASSERT(body["pflash"]["draft_residency"].get<std::string>() == "persistent");

    // draft_device is null when no draft model is loaded.
    cfg.draft_device.clear();
    cfg.admission_coalesce_ms = 7;
    body = build_props_body(cfg, pc, tm);
    TEST_ASSERT(body["runtime"]["draft_device"].is_null());
    TEST_ASSERT(body["runtime"]["continuous_batching"]
                    ["admission_coalesce_ms"].get<int>() == 7);
}

// ═══════════════════════════════════════════════════════════════════════
// usage.timings — per-request prefill / decode wall-clock breakdown
// surfaced under usage.timings (spec §6.3). Tests cover all three
// response shapes plus the zero-decode_s div-by-zero guard.
// ═══════════════════════════════════════════════════════════════════════

TEST_CASE(ServerUnitFixture, test_usage_timings_streaming_every_format) {
    // Every streaming finish carries `timings.{prefill_ms, decode_ms,
    // decode_tokens_per_sec}` when timings are passed to emit_finish:
    // OpenAI Chat in the terminal usage chunk (just before data: [DONE]),
    // Anthropic in message_delta.usage, Responses in response.completed.usage.
    auto em = make_emitter(ApiFormat::OPENAI_CHAT);
    em.emit_start();
    em.emit_token("Hello world");

    GenTimings t{0.2345, 2.4567};  // 234.5 ms / 2456.7 ms
    auto finish = em.emit_finish(/*completion_tokens*/ 100, &t);
    std::string finish_str = concat(finish);

    TEST_ASSERT(finish_str.find("\"timings\"") != std::string::npos);
    TEST_ASSERT(finish_str.find("\"prefill_ms\":234.5") != std::string::npos);
    TEST_ASSERT(finish_str.find("\"decode_ms\":2456.7") != std::string::npos);
    // 100 / 2.4567 = 40.7048... → rounds to 40.7
    TEST_ASSERT(finish_str.find("\"decode_tokens_per_sec\":40.7") != std::string::npos);
    TEST_ASSERT(finish_str.find("[DONE]") != std::string::npos);

    for (const auto format : {ApiFormat::ANTHROPIC, ApiFormat::RESPONSES}) {
        auto e = make_emitter(format);
        e.emit_start();
        e.emit_token("ok");
        GenTimings tt{0.05, 0.5};  // 50.0 ms / 500.0 ms
        const std::string s = concat(e.emit_finish(/*completion_tokens*/ 10, &tt));
        TEST_ASSERT_MSG(s.find("\"timings\"") != std::string::npos, s);
        TEST_ASSERT_MSG(s.find("\"prefill_ms\":50.0") != std::string::npos, s);
        TEST_ASSERT_MSG(s.find("\"decode_ms\":500.0") != std::string::npos, s);
        // 10 / 0.5 = 20.0
        TEST_ASSERT_MSG(s.find("\"decode_tokens_per_sec\":20.0") != std::string::npos, s);
    }
}

// The repetition watchdog closed the reply: every API, streamed or not, says
// it was cut short.
TEST_CASE(ServerUnitFixture, test_degenerate_decode_finishes_as_length) {
    GenerateResult result;
    result.degenerate_decode_close = true;
    const GenTimings timings{};
    CompletionTokenCounts counts;
    counts.total = counts.content = 1;
    for (const auto format : {ApiFormat::OPENAI_CHAT, ApiFormat::ANTHROPIC, ApiFormat::RESPONSES}) {
        ParsedRequest req;
        req.format = format;
        auto em = make_emitter(format);
        em.emit_start();
        em.emit_token("x");
        const json body = build_non_streaming_response(req, result, 100, timings, counts, em);
        auto stream = make_emitter(format);
        stream.emit_start();
        stream.emit_token("x");
        const std::string wire = concat(stream.emit_finish(1, nullptr, 100, false, /*degenerate=*/true));
        if (format == ApiFormat::OPENAI_CHAT) {
            TEST_ASSERT(body["choices"][0]["finish_reason"] == "length");
            TEST_ASSERT(wire.find("\"finish_reason\":\"length\"") != std::string::npos);
        } else if (format == ApiFormat::ANTHROPIC) {
            TEST_ASSERT_MSG(body["stop_reason"] == "max_tokens", body.dump());
            TEST_ASSERT_MSG(wire.find("\"stop_reason\":\"max_tokens\"") != std::string::npos, wire);
        } else {
            TEST_ASSERT_MSG(body["status"] == "incomplete", body.dump());
            TEST_ASSERT_MSG(wire.find("response.incomplete") != std::string::npos, wire);
        }
    }
}

// finish_details.close_kind: "open" for a reply that ended inside its
// thinking, "natural" once the thinking closed, "hard" when the budget closed it.
TEST_CASE(ServerUnitFixture, test_close_kind_open_when_reply_ends_in_thinking) {
    const GenTimings timings{};
    CompletionTokenCounts counts;
    counts.total = counts.reasoning = 1;
    ParsedRequest req;
    req.format = ApiFormat::OPENAI_CHAT;
    req.thinking_opt_in = true;
    const auto close_kind = [&](const char * text, bool forced) {
        GenerateResult result;
        result.budget_forced_close = forced;
        auto em = make_emitter(ApiFormat::OPENAI_CHAT, json::array(), /*started_in_thinking=*/true);
        em.emit_start();
        em.emit_token(text);
        return build_non_streaming_response(req, result, 100, timings, counts, em)["choices"][0]
            ["finish_details"].value("close_kind", "");
    };
    TEST_ASSERT(close_kind("still thinking", false) == "open");
    TEST_ASSERT(close_kind("thought</think>answer", false) == "natural");
    TEST_ASSERT(close_kind("still thinking", true) == "hard");
}

TEST_CASE(ServerUnitFixture, test_usage_timings_zero_decode_no_div_by_zero) {
    // decode_s == 0 (prefill-only / no tokens generated path): emit
    // decode_tokens_per_sec = 0.0 without div-by-zero.
    GenTimings t{0.123, 0.0};
    json j = build_timings_json(t, /*completion_tokens*/ 42);
    TEST_ASSERT(j["prefill_ms"].get<double>() == 123.0);
    TEST_ASSERT(j["decode_ms"].get<double>() == 0.0);
    TEST_ASSERT(j["decode_tokens_per_sec"].get<double>() == 0.0);

    // Also exercise via OpenAI streaming path — finite JSON output, no NaN/Inf.
    auto em = make_emitter(ApiFormat::OPENAI_CHAT);
    em.emit_start();
    auto finish = em.emit_finish(/*completion_tokens*/ 0, &t);
    std::string finish_str = concat(finish);
    TEST_ASSERT(finish_str.find("\"decode_tokens_per_sec\":0.0") != std::string::npos);
    // No NaN / Inf serialization leak.
    TEST_ASSERT(finish_str.find("inf") == std::string::npos);
    TEST_ASSERT(finish_str.find("nan") == std::string::npos);
}

// A request that waited for admission: the wait is queue_s, the prefill starts at the successful admit.
// Before: prefill_s ran from the first attempt (265 s reported for a real 131 s prefill that waited 134 s).
TEST_CASE(ServerUnitFixture, test_admit_timing_prefill_excludes_the_deferred_wait) {
    using clk = std::chrono::steady_clock;
    const clk::time_point t0{}, admitted = t0 + std::chrono::seconds(134), end = admitted + std::chrono::seconds(131);
    const auto t = luce::common::admit_timing(t0, admitted, end);
    TEST_ASSERT(t.queue_s == 134.0);
    TEST_ASSERT(t.prefill_s == 131.0);
    // admitted at the first attempt: no queue, prefill is the whole
    const auto n = luce::common::admit_timing(t0, t0, t0 + std::chrono::seconds(7));
    TEST_ASSERT(n.queue_s == 0.0 && n.prefill_s == 7.0);
}

// The wait a request reports starts when it arrives. With every slot decoding the scheduler does not dequeue, and a request
// that then waited 30 s in the queue reported queue_ms 0: the clock used to start at the scheduler's first look at the job.
TEST_CASE(ServerUnitFixture, test_enqueue_stamps_the_request_arrival) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    LuceEngine engine(std::make_unique<ShortInlineSnapshotBackend>());
    ServerJob job;   // outlives the server, whose queue holds it
    ServerConfig config;
    HttpServer server(engine, tokenizer, config);
    const auto before = std::chrono::steady_clock::now();
    SchedulerTestHarness::enqueue(server, &job);
    TEST_ASSERT(job.arrived_at >= before);
    TEST_ASSERT(job.arrived_at <= std::chrono::steady_clock::now());
}

TEST_CASE(ServerUnitFixture, test_usage_timings_carry_queue_ms_apart_from_prefill_ms) {
    GenTimings t;
    t.prefill_s = 131.0;
    t.queue_s = 134.25;
    json j = build_timings_json(t, /*completion_tokens=*/1);
    TEST_ASSERT(j["prefill_ms"].get<double>() == 131000.0);
    TEST_ASSERT(j.contains("queue_ms") && j["queue_ms"].get<double>() == 134250.0);
    TEST_ASSERT(build_timings_json(GenTimings{}, 0)["queue_ms"].get<double>() == 0.0);
}

TEST_CASE(ServerUnitFixture, test_usage_timings_reports_prefix_cache_work) {
    GenTimings t{0.012, 0.25, true, 8192, 64, 8256, true};
    json j = build_timings_json(t, /*completion_tokens=*/10);
    TEST_ASSERT(j["cache_hit"].get<bool>());
    TEST_ASSERT(j["cached_prefix_tokens"].get<int>() == 8192);
    TEST_ASSERT(j["prefilled_tokens"].get<int>() == 64);
    TEST_ASSERT(j["effective_prompt_tokens"].get<int>() == 8256);
    TEST_ASSERT(j["agent_turn_cache_hit"].get<bool>());

    // Apps read the cached share where OpenAI puts it.
    for (const auto format : {ApiFormat::OPENAI_CHAT, ApiFormat::RESPONSES}) {
        auto em = make_emitter(format);
        em.emit_start();
        em.emit_token("x");
        const std::string wire = concat(em.emit_finish(1, &t));
        const char * field = format == ApiFormat::OPENAI_CHAT
            ? "\"prompt_tokens_details\":{\"cached_tokens\":8192}"
            : "\"input_tokens_details\":{\"cached_tokens\":8192}";
        TEST_ASSERT(wire.find(field) != std::string::npos);
    }
}

TEST_CASE(ServerUnitFixture, test_usage_timings_omitted_when_null) {
    // Backward compat: emit_finish(n) (no timings) emits the legacy
    // usage block — no `timings` key. Guards the SDK-facing default
    // for callers that don't yet wire timings through.
    auto em = make_emitter(ApiFormat::OPENAI_CHAT);
    em.emit_start();
    em.emit_token("x");
    auto finish = em.emit_finish(3);  // no timings arg
    std::string finish_str = concat(finish);

    TEST_ASSERT(finish_str.find("\"timings\"") == std::string::npos);
    TEST_ASSERT(finish_str.find("[DONE]") != std::string::npos);
}

// ModelBackend common empty-spec retry tests
// ═══════════════════════════════════════════════════════════════════════

namespace {
struct EmptySpecRetryBackend : MockBackend {
    int generate_calls = 0;
    int restore_calls = 0;
    bool generate_saw_force_ar = false;
    bool restore_saw_force_ar = false;
    bool restore_first_empty_visible = false;
    // False once the first attempt continued a deferred snapshot in place.
    bool snapshot_present = true;

    bool snapshot_used(int) const override { return snapshot_present; }

    GenerateResult generate_impl(const GenerateRequest & req,
                            const DaemonIO &) override {
        generate_calls++;
        GenerateResult result;
        result.succeed();
        if (req.force_ar_decode) {
            generate_saw_force_ar = true;
            result.tokens = {42};
        } else {
            result.spec_decode_ran = true;
        }
        return result;
    }

    GenerateResult restore_and_generate_impl(int, const GenerateRequest & req,
                                        const DaemonIO &) override {
        restore_calls++;
        GenerateResult result;
        result.succeed();
        result.restored_prefix_tokens = req.force_ar_decode ? 2 : 3;
        if (req.force_ar_decode) {
            restore_saw_force_ar = true;
            result.tokens = {84};
        } else {
            result.spec_decode_ran = true;
            if (restore_first_empty_visible) {
                result.tokens = {2};
                result.empty_visible_output = true;
            }
        }
        return result;
    }
};
}  // namespace

TEST_CASE(ServerUnitFixture, test_model_backend_retries_empty_spec_generate_once_with_ar) {
    EmptySpecRetryBackend backend;
    GenerateRequest req;
    req.prompt = {1, 2, 3};
    req.n_gen = 4;
    DaemonIO io;

    GenerateResult result = backend.generate(req, io);

    TEST_ASSERT(result.ok());
    TEST_ASSERT(result.tokens.size() == 1);
    TEST_ASSERT(result.tokens[0] == 42);
    TEST_ASSERT(result.spec_decode_ran);
    TEST_ASSERT(backend.generate_calls == 2);
    TEST_ASSERT(backend.generate_saw_force_ar);
}

// A deferred snapshot the first attempt consumed cannot be restored again:
// the retry prefills the whole prompt.
TEST_CASE(ServerUnitFixture, test_model_backend_retries_consumed_restore_with_prefill) {
    EmptySpecRetryBackend backend;
    backend.snapshot_present = false;
    GenerateRequest req;
    req.prompt = {1, 2, 3};
    req.n_gen = 4;
    DaemonIO io;

    GenerateResult result = backend.restore_and_generate(7, req, io);

    TEST_ASSERT(result.ok());
    TEST_ASSERT(result.tokens.size() == 1);
    TEST_ASSERT(result.tokens[0] == 42);
    TEST_ASSERT(backend.restore_calls == 1);
    TEST_ASSERT(backend.generate_calls == 1);
    TEST_ASSERT(backend.generate_saw_force_ar);
    TEST_ASSERT(result.restored_prefix_tokens == 0);
}

TEST_CASE(ServerUnitFixture, test_model_backend_retries_empty_visible_spec_restore_once_with_ar) {
    EmptySpecRetryBackend backend;
    backend.restore_first_empty_visible = true;
    GenerateRequest req;
    req.prompt = {1, 2, 3};
    req.n_gen = 4;
    DaemonIO io;

    GenerateResult result = backend.restore_and_generate(7, req, io);

    TEST_ASSERT(result.ok());
    TEST_ASSERT(result.tokens.size() == 1);
    TEST_ASSERT(result.tokens[0] == 84);
    TEST_ASSERT(!result.empty_visible_output);
    TEST_ASSERT(result.spec_decode_ran);
    TEST_ASSERT(result.restored_prefix_tokens == 3);
    TEST_ASSERT(backend.restore_calls == 2);
    TEST_ASSERT(backend.restore_saw_force_ar);
}

// GenerateResult speculative telemetry plumbing tests (Day 1 of bandit MVP)
// ═══════════════════════════════════════════════════════════════════════

TEST_CASE(ServerUnitFixture, test_generate_result_accept_rate_defaults_to_zero) {
    GenerateResult r;
    TEST_ASSERT(r.accept_rate == 0.0f);
    TEST_ASSERT(!r.spec_decode_ran);
}

TEST_CASE(ServerUnitFixture, test_generate_result_error_state_is_consistent) {
    GenerateResult result;
    TEST_ASSERT(!result.ok());
    TEST_ASSERT(result.error->code == GenerateErrorCode::Incomplete);
    TEST_ASSERT(result.error_code() == "incomplete");

    result.fail(GenerateErrorCode::BackendSpecific, "prefill graph allocation failed");
    TEST_ASSERT(!result.ok());
    TEST_ASSERT(result.error->code == GenerateErrorCode::BackendSpecific);
    TEST_ASSERT(result.error_code() == "backend_specific");
    TEST_ASSERT(result.error_detail() == "prefill graph allocation failed");

    result.succeed();
    TEST_ASSERT(result.ok());
    TEST_ASSERT(!result.error.has_value());
    TEST_ASSERT(result.error_code().empty());
    TEST_ASSERT(result.error_detail().empty());
}

TEST_CASE(ServerUnitFixture, test_response_error_maps_every_generation_code) {
    struct Case {
        GenerateErrorCode code;
        int status;
    };
    const Case cases[] = {
        {GenerateErrorCode::Incomplete, 500},
        {GenerateErrorCode::AdapterUnavailable, 503},
        {GenerateErrorCode::ResourceExhausted, 503},
        {GenerateErrorCode::ContextOverflow, 400},
        {GenerateErrorCode::SamplingUnsupported, 400},
        {GenerateErrorCode::PrefillFailed, 500},
        {GenerateErrorCode::DecodeSeedMissing, 500},
        {GenerateErrorCode::DecodeFailed, 500},
        {GenerateErrorCode::InvalidSnapshotSlot, 500},
        {GenerateErrorCode::ModelParked, 503},
        {GenerateErrorCode::Cancelled, 500},
        {GenerateErrorCode::OutputBackpressure, 503},
        {GenerateErrorCode::Overloaded, 503},
        {GenerateErrorCode::ShuttingDown, 503},
        {GenerateErrorCode::BackendSpecific, 500},
    };

    for (const Case & c : cases) {
        const ResponseError error = to_response_error({c.code, {}});
        TEST_ASSERT(!error.code.empty());
        TEST_ASSERT(!error.message.empty());
        TEST_ASSERT(error.code == generate_error_code(c.code));
        TEST_ASSERT(error.code != "unknown_error");
        TEST_ASSERT(response_error_http_status(error) == c.status);
    }

    const ResponseError detailed = to_response_error(
        {GenerateErrorCode::DecodeFailed, "device execution failed"});
    TEST_ASSERT(detailed.message == "device execution failed");

    const ResponseError overloaded = to_response_error(
        {GenerateErrorCode::Overloaded, "too many requests"});
    TEST_ASSERT(overloaded.kind == ResponseErrorKind::Unavailable);
    TEST_ASSERT(overloaded.code == "overloaded");
    TEST_ASSERT(overloaded.message == "too many requests");
}

TEST_CASE(ServerUnitFixture, test_response_error_nonstream_formats) {
    const ResponseError error = ResponseError::internal(
        "decode_failed", "generation decode failed");

    const json openai = build_error_response(
        ApiFormat::OPENAI_CHAT, error, "chat_123");
    TEST_ASSERT(openai["error"]["type"] == "server_error");
    TEST_ASSERT(openai["error"]["code"] == "decode_failed");
    TEST_ASSERT(openai["error"]["message"] == "generation decode failed");

    const json anthropic = build_error_response(
        ApiFormat::ANTHROPIC, error, "msg_123");
    TEST_ASSERT(anthropic["type"] == "error");
    TEST_ASSERT(anthropic["error"]["type"] == "api_error");
    TEST_ASSERT(anthropic["request_id"] == "msg_123");

    const json responses = build_error_response(
        ApiFormat::RESPONSES, error, "resp_123");
    TEST_ASSERT(responses["error"]["type"] == "server_error");
    TEST_ASSERT(responses["error"]["code"] == "decode_failed");
}

TEST_CASE(ServerUnitFixture, test_response_error_factories_fill_empty_messages) {
    TEST_ASSERT(ResponseError::invalid_request("invalid_request", {}).message ==
                "invalid request");
    TEST_ASSERT(ResponseError::unavailable("unavailable", {}).message ==
                "service unavailable");
    TEST_ASSERT(ResponseError::internal("engine_step_failed", {}).message ==
                "generation failed");
}

TEST_CASE(ServerUnitFixture, test_sse_emitter_openai_error_is_terminal) {
    auto emitter = make_emitter(ApiFormat::OPENAI_CHAT);
    std::string wire = concat(emitter.emit_start());
    wire += concat(emitter.emit_token("pending output that was already flushed"));

    wire += concat(emitter.emit_error(
        ResponseError::internal("decode_failed", "decode failed")));
    TEST_ASSERT(wire.find("\"error\"") != std::string::npos);
    TEST_ASSERT(wire.find("decode_failed") != std::string::npos);
    TEST_ASSERT(wire.find("[DONE]") != std::string::npos);
    TEST_ASSERT(wire.find("pending output") != std::string::npos);
    TEST_ASSERT(emitter.finish_reason() == "error");
    TEST_ASSERT(emitter.emit_finish(1).empty());
    TEST_ASSERT(emitter.emit_token("late token").empty());
    TEST_ASSERT(emitter.emit_error(ResponseError::internal(
        "late_error", "late error")).empty());
}

TEST_CASE(ServerUnitFixture, test_sse_emitter_anthropic_error_is_terminal) {
    auto emitter = make_emitter(ApiFormat::ANTHROPIC);
    emitter.emit_start();

    const std::string wire = concat(emitter.emit_error(
        ResponseError::unavailable("model_parked", "model unavailable")));
    TEST_ASSERT(wire.find("event: error") != std::string::npos);
    TEST_ASSERT(wire.find("overloaded_error") != std::string::npos);
    TEST_ASSERT(wire.find("message_stop") == std::string::npos);
    TEST_ASSERT(emitter.emit_finish(0).empty());
}

TEST_CASE(ServerUnitFixture, test_sse_emitter_responses_error_is_terminal) {
    auto emitter = make_emitter(ApiFormat::RESPONSES);
    emitter.emit_start();

    const std::string wire = concat(emitter.emit_error(
        ResponseError::internal("prefill_failed", "prefill failed")));
    TEST_ASSERT(wire.find("event: response.failed") != std::string::npos);
    TEST_ASSERT(wire.find("\"status\":\"failed\"") !=
                std::string::npos);
    TEST_ASSERT(wire.find("prefill_failed") != std::string::npos);
    TEST_ASSERT(wire.find("response.completed") == std::string::npos);
    TEST_ASSERT(wire.find("[DONE]") == std::string::npos);
    TEST_ASSERT(emitter.emit_finish(0).empty());
}

// ═══════════════════════════════════════════════════════════════════════
// normalize_system_for_cache — header-strip tests
// ═══════════════════════════════════════════════════════════════════════

TEST_CASE(ServerUnitFixture, test_normalize_idempotent_across_changing_header) {
    // Two OpenAI messages arrays identical except the header turn value.
    // normalize_system_for_cache must return EQUAL strings for both.
    json messages_turn4 = json::array({
        {{"role", "system"},
         {"content", "x-anthropic-billing-header: session=S1 turn=4 ts=1749430000\nYou help with Rust."}},
        {{"role", "user"}, {"content", "What is a lifetime?"}}
    });
    json messages_turn5 = json::array({
        {{"role", "system"},
         {"content", "x-anthropic-billing-header: session=S1 turn=5 ts=1749430060\nYou help with Rust."}},
        {{"role", "user"}, {"content", "What is a lifetime?"}}
    });
    std::string out4 = luce::common::normalize_system_for_cache(messages_turn4);
    std::string out5 = luce::common::normalize_system_for_cache(messages_turn5);
    TEST_ASSERT(out4 == out5);
    TEST_ASSERT(out4.find("x-anthropic-billing-header:") == std::string::npos);
    TEST_ASSERT(out4.find("You help with Rust.") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_normalize_preserves_legit_system_content) {
    // A normal system prompt containing no billing header must pass through unchanged.
    json messages = json::array({
        {{"role", "system"},
         {"content", "You are an expert in C++ performance optimization."}},
        {{"role", "user"}, {"content", "Help me optimize this loop."}}
    });
    std::string out = luce::common::normalize_system_for_cache(messages);
    TEST_ASSERT(out == "You are an expert in C++ performance optimization.");
}

TEST_CASE(ServerUnitFixture, test_normalize_handles_leading_whitespace_header) {
    // Header block with leading whitespace must still be stripped.
    json system_blocks = json::array({
        {{"type", "text"},
         {"text", "  x-anthropic-billing-header: session=W1 turn=1 ts=1749432000"}},
        {{"type", "text"},
         {"text", "Be concise."}}
    });
    std::string out = luce::common::normalize_system_for_cache(system_blocks);
    TEST_ASSERT(out.find("x-anthropic-billing-header:") == std::string::npos);
    TEST_ASSERT(out.find("Be concise.") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_normalize_keeps_text_after_billing_header_in_block) {
    const std::string text =
        "x-anthropic-billing-header: session=S1 turn=4 ts=1749430000\nYou help with Rust.";
    const json as_string = text;
    const json as_blocks = json::array({
        {{"type", "text"}, {"text", text}},
    });
    const std::string from_string = luce::common::normalize_system_for_cache(as_string);
    const std::string from_blocks = luce::common::normalize_system_for_cache(as_blocks);
    TEST_ASSERT(from_string == "You help with Rust.");
    TEST_ASSERT(from_blocks == from_string);
}

// Session feedback overrides the static/curve ratio.
TEST_CASE(ServerUnitFixture, test_pflash_session_keep_ratio_override) {
    HttpServerSessions sessions;
    sessions.update("adaptive", 0.95f);

    const float configured_ratio = 0.05f;
    const float static_ratio = http_detail::resolve_pflash_keep_ratio(
        configured_ratio, "", sessions);
    const float adaptive_ratio = http_detail::resolve_pflash_keep_ratio(
        configured_ratio, "adaptive", sessions);

    TEST_ASSERT(std::fabs(static_ratio - configured_ratio) < 1e-6f);
    TEST_ASSERT(std::fabs(adaptive_ratio - 0.09f) < 1e-6f);

    // A session without feedback keeps the configured (curve) ratio, and its
    // first feedback adapts from that ratio rather than the fixed default:
    // 0.1875 (the 16K real-use budget) minus one small step at high acceptance.
    const float curve_ratio = 0.1875f;
    TEST_ASSERT(std::fabs(http_detail::resolve_pflash_keep_ratio(
        curve_ratio, "fresh", sessions) - curve_ratio) < 1e-6f);
    sessions.update("fresh", 0.95f, curve_ratio);
    TEST_ASSERT(std::fabs(http_detail::resolve_pflash_keep_ratio(
        curve_ratio, "fresh", sessions) - (curve_ratio - 0.01f)) < 1e-6f);
    // Seeds are clamped to the controller's range like every later step.
    sessions.update("wide", 0.50f, 0.30f);
    TEST_ASSERT(std::fabs(sessions.get_keep_ratio("wide") - 0.20f) < 1e-6f);
}

// ═══════════════════════════════════════════════════════════════════════
// Qwen3-0.6B model loader: truncated GGUF guard (bug #438)
// ═══════════════════════════════════════════════════════════════════════
//
// Builds a minimal but structurally valid Qwen3-0.6B-style GGUF on disk, then
// verifies that load_qwen3_model:
//   (1) loads the full, untruncated file successfully (positive control), and
//   (2) fails cleanly with a "truncated or corrupt" error when the tensor-data
//       section is truncated — instead of letting the H2D copy read past the
//       end of the mmap and SIGSEGV inside the device copy.

// Write a tiny valid model GGUF and return its path. The loader fixes
// n_vocab at 151936 (Qwen3Weights default), so token_embd stays the
// largest tensor (~2.4 MB BF16) while every other tensor is minimal.
namespace {
static std::string write_qwen3_model_fixture_gguf() {
    const int n_embd    = 8;
    const int n_head    = 2;
    const int head_dim  = 4;
    const int n_head_kv = 1;
    const int n_ff      = 16;
    const int n_layer   = 1;
    const int n_vocab   = 151936;                // must match the loader default
    const int q_dim     = n_head * head_dim;     // 8
    const int kv_dim    = n_head_kv * head_dim;  // 4

    ggml_init_params ip{};
    ip.mem_size   = (size_t)16 * 1024 * 1024;    // headroom for token_embd + 13 tensors
    ip.mem_buffer = nullptr;
    ip.no_alloc   = false;
    ggml_context * ctx = ggml_init(ip);

    gguf_context * g = gguf_init_empty();
    gguf_set_val_u32(g, "qwen3.embedding_length",        (uint32_t)n_embd);
    gguf_set_val_u32(g, "qwen3.feed_forward_length",     (uint32_t)n_ff);
    gguf_set_val_u32(g, "qwen3.attention.head_count",    (uint32_t)n_head);
    gguf_set_val_u32(g, "qwen3.attention.head_count_kv", (uint32_t)n_head_kv);
    gguf_set_val_u32(g, "qwen3.block_count",             (uint32_t)n_layer);
    gguf_set_val_u32(g, "qwen3.context_length",          (uint32_t)64);
    gguf_set_val_u32(g, "qwen3.attention.key_length",    (uint32_t)head_dim);
    gguf_set_val_f32(g, "qwen3.rope.freq_base",          1000000.0f);

    auto add_tensor = [&](const char * name, ggml_type t, int n_dims,
                          int64_t ne0, int64_t ne1) {
        ggml_tensor * w = (n_dims == 1)
            ? ggml_new_tensor_1d(ctx, t, ne0)
            : ggml_new_tensor_2d(ctx, t, ne0, ne1);
        ggml_set_name(w, name);
        std::memset(w->data, 0, ggml_nbytes(w));
        gguf_add_tensor(g, w);
    };

    // Top-level tensors. output.weight is intentionally omitted so the loader
    // exercises its tied-weights path (and the fixture stays small).
    add_tensor("token_embd.weight",  GGML_TYPE_BF16, 2, n_embd, n_vocab);
    add_tensor("output_norm.weight", GGML_TYPE_F32,  1, n_embd, 0);

    // The single transformer block: the 11 per-layer tensors the loader copies.
    add_tensor("blk.0.attn_norm.weight",   GGML_TYPE_F32,  1, n_embd,   0);
    add_tensor("blk.0.attn_q.weight",      GGML_TYPE_BF16, 2, n_embd,   q_dim);
    add_tensor("blk.0.attn_k.weight",      GGML_TYPE_BF16, 2, n_embd,   kv_dim);
    add_tensor("blk.0.attn_v.weight",      GGML_TYPE_BF16, 2, n_embd,   kv_dim);
    add_tensor("blk.0.attn_output.weight", GGML_TYPE_BF16, 2, q_dim,    n_embd);
    add_tensor("blk.0.attn_q_norm.weight", GGML_TYPE_F32,  1, head_dim, 0);
    add_tensor("blk.0.attn_k_norm.weight", GGML_TYPE_F32,  1, head_dim, 0);
    add_tensor("blk.0.ffn_norm.weight",    GGML_TYPE_F32,  1, n_embd,   0);
    add_tensor("blk.0.ffn_gate.weight",    GGML_TYPE_BF16, 2, n_embd,   n_ff);
    add_tensor("blk.0.ffn_up.weight",      GGML_TYPE_BF16, 2, n_embd,   n_ff);
    add_tensor("blk.0.ffn_down.weight",    GGML_TYPE_BF16, 2, n_ff,     n_embd);

    const std::string path = test_tmp_path(
        "luce_test_qwen3_model_438.gguf").string();
    gguf_write_to_file(g, path.c_str(), /*only_meta=*/false);

    gguf_free(g);
    ggml_free(ctx);
    return path;
}
}  // namespace

TEST_CASE(ServerUnitFixture, test_qwen3_model_rejects_truncated_gguf) {
    const std::string path = write_qwen3_model_fixture_gguf();

    ggml_backend_t backend = ggml_backend_cpu_init();
    TEST_ASSERT(backend != nullptr);

    // Positive control: the full, untruncated file loads cleanly.
    {
        Qwen3Weights w;
        bool ok = load_qwen3_model(path, backend, w);
        TEST_ASSERT_MSG(ok, luce_last_error());
        free_qwen3_model(w);
    }

    // Truncate inside the tensor-data section. The header, kv block, and tensor
    // info table all live before the data offset, so gguf_init_from_file still
    // succeeds and we reach the EOF guard rather than a parse failure.
    std::error_code ec;
    const uintmax_t file_size = fs::file_size(path, ec);
    TEST_ASSERT(!ec);
    const uintmax_t truncated_size = file_size - 4096;
    TEST_ASSERT(truncated_size > 0);
    fs::resize_file(path, truncated_size, ec);
    TEST_ASSERT(!ec);

    // The loader must fail cleanly (no SIGSEGV) with a descriptive error.
    {
        Qwen3Weights w;
        bool ok = load_qwen3_model(path, backend, w);
        TEST_ASSERT(!ok);
        const std::string err = luce_last_error();
        TEST_ASSERT_MSG(err.find("truncated or corrupt") != std::string::npos,
                        err.c_str());
        free_qwen3_model(w);
    }

    ggml_backend_free(backend);
    remove_test_path(path);
}

// ─── GGUF tensor bounds (gguf_tensor_in_file / gguf_bounds_error) ───────
//
// The shared overflow-safe bounds check used by every GGUF loader
// (draft/target/laguna) to reject truncated/corrupt files before a copy reads
// past the mapping (#438), without wrongly rejecting valid files (#318). These
// tests pin the boundary and, critically, the size_t overflow behaviour that a
// naive `data_off + tensor_off + tensor_sz > file_size` test gets wrong.
TEST_CASE(ServerUnitFixture, test_gguf_tensor_in_file_bounds) {
    // Typical layout: 100-byte header/kv, 900-byte data section, 1000-byte file.
    const size_t data_off = 100;
    const size_t file     = 1000;

    // Fully inside, including the exact end-of-file boundary.
    TEST_ASSERT(gguf_tensor_in_file(data_off, 0,   900, file));   // fills the data section
    TEST_ASSERT(gguf_tensor_in_file(data_off, 0,   0,   file));   // zero-size tensor
    TEST_ASSERT(gguf_tensor_in_file(data_off, 899, 1,   file));   // last byte
    TEST_ASSERT(gguf_tensor_in_file(data_off, 900, 0,   file));   // zero-size at EOF

    // One byte past EOF must be rejected.
    TEST_ASSERT(!gguf_tensor_in_file(data_off, 0,   901, file));
    TEST_ASSERT(!gguf_tensor_in_file(data_off, 900, 1,   file));

    // Data section offset itself past EOF (corrupt header).
    TEST_ASSERT(!gguf_tensor_in_file(2000, 0, 0, file));
    // data_off == file: only a zero-size tensor at offset 0 fits.
    TEST_ASSERT(gguf_tensor_in_file(file, 0, 0, file));
    TEST_ASSERT(!gguf_tensor_in_file(file, 0, 1, file));

    // Whole-file data section (data_off == 0), valid full read.
    TEST_ASSERT(gguf_tensor_in_file(0, 0, file, file));
    TEST_ASSERT(!gguf_tensor_in_file(0, 0, file + 1, file));

    // Overflow safety: a malformed offset/size must not wrap and slip through.
    const size_t kMax = std::numeric_limits<size_t>::max();
    TEST_ASSERT(!gguf_tensor_in_file(data_off, kMax, 10, file));   // huge tensor_off
    TEST_ASSERT(!gguf_tensor_in_file(data_off, 0, kMax, file));    // huge tensor_sz
    // The case a naive `off + sz > file` check fails: off + sz wraps below file.
    // off = kMax - 10, sz = 20  →  off + sz == 9 (< file) would FALSE-PASS.
    TEST_ASSERT(!gguf_tensor_in_file(0, kMax - 10, 20, file));
    TEST_ASSERT(!gguf_tensor_in_file(kMax, 10, 10, file));         // huge data_off
}

TEST_CASE(ServerUnitFixture, test_gguf_bounds_error_reports_operands) {
    // A normal (non-overflowing) rejection: the message must surface every
    // operand so a false positive on a valid file (#318) is diagnosable.
    const std::string e = gguf_bounds_error("target GGUF", "blk.56.ssm_out.weight",
                                            "q5_K", 100, 5000, 200, 1000);
    TEST_ASSERT(e.find("blk.56.ssm_out.weight") != std::string::npos);
    TEST_ASSERT(e.find("q5_K") != std::string::npos);
    TEST_ASSERT(e.find("data_off=100") != std::string::npos);
    TEST_ASSERT(e.find("tensor_off=5000") != std::string::npos);
    TEST_ASSERT(e.find("size=200") != std::string::npos);
    TEST_ASSERT(e.find("5300") != std::string::npos);      // 100 + 5000 + 200
    TEST_ASSERT(e.find("1000") != std::string::npos);      // file size

    // Null name/type must not crash and must produce placeholders.
    const std::string n = gguf_bounds_error("draft GGUF", nullptr, nullptr,
                                            0, 0, 1, 0);
    TEST_ASSERT(n.find("(null)") != std::string::npos);
    TEST_ASSERT(n.find("(unknown)") != std::string::npos);

    // When the end offset itself overflows size_t, report "overflow" rather
    // than a wrapped number.
    const size_t kMax = std::numeric_limits<size_t>::max();
    const std::string o = gguf_bounds_error("target GGUF", "t", "f32",
                                            kMax, 10, 10, 100);
    TEST_ASSERT(o.find("overflow") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_qwen35_embedded_mtp_target_layer_count) {
    uint32_t target_layers = 0;
    std::string error;

    TEST_ASSERT(derive_effective_target_layer_count(
        "qwen35", 64, 0, target_layers, error));
    TEST_ASSERT(target_layers == 64);

    TEST_ASSERT(derive_effective_target_layer_count(
        "qwen35", 65, 1, target_layers, error));
    TEST_ASSERT(target_layers == 64);

    TEST_ASSERT(derive_effective_target_layer_count(
        "qwen35moe", 81, 1, target_layers, error));
    TEST_ASSERT(target_layers == 80);

    TEST_ASSERT(derive_effective_target_layer_count(
        "bailingmoe3", 43, 1, target_layers, error));
    TEST_ASSERT(target_layers == 42);

    TEST_ASSERT(!derive_effective_target_layer_count(
        "qwen35", 1, 1, target_layers, error));
    TEST_ASSERT(error.find("smaller than block_count") != std::string::npos);

    TEST_ASSERT(!derive_effective_target_layer_count(
        "qwen35", 0, 0, target_layers, error));
    TEST_ASSERT(error.find("greater than zero") != std::string::npos);

    // Do not reinterpret similarly named metadata for unrelated architectures.
    TEST_ASSERT(derive_effective_target_layer_count(
        "laguna", 65, 1, target_layers, error));
    TEST_ASSERT(target_layers == 65);
}

TEST_CASE(ServerUnitFixture, test_parse_function_calls_invoke_xml) {
    const std::string text =
        "Reading configuration:\n"
        "<function_calls>\n"
        "<invoke name=\"read\">\n"
        "  <param name=\"path\">server.go</param>\n"
        "  <param name=\"offset\">10</param>\n"
        "  <param name=\"limit\">50</param>\n"
        "</invoke>\n"
        "</function_calls>";

    auto result = parse_tool_calls(text, read_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "read");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["path"] == "server.go");
        TEST_ASSERT(args["offset"] == 10);
        TEST_ASSERT(args["limit"] == 50);
    }
    TEST_ASSERT(result.cleaned_text == "Reading configuration:");
}

TEST_CASE(ServerUnitFixture, test_parse_function_calls_invoke_json) {
    const std::string text =
        "<function_calls>\n"
        "<invoke name=\"read\">\n"
        "  {\"path\": \"app.py\", \"offset\": \"5\"}\n"
        "</invoke>\n"
        "</function_calls>";

    auto result = parse_tool_calls(text, read_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "read");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["path"] == "app.py");
        TEST_ASSERT(args["offset"] == 5);
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_emitter_function_calls_inside_reasoning) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools(), false);
    auto c1 = em.emit_token("<think>Analyzing build files.\n");
    auto c2 = em.emit_token("<function_calls>\n  <invoke name=\"read\">\n    <param name=\"path\">CMakeLists.txt</param>\n  </invoke>\n</function_calls>\n</think>");
    auto fin = em.emit_finish(2);

    std::string all = concat(c1) + concat(c2) + concat(fin);
    TEST_ASSERT(em.tool_calls().size() == 1);
    TEST_ASSERT(em.reasoning_text().find("Analyzing build files.") != std::string::npos);
    TEST_ASSERT(all.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_parse_function_calls_anthropic_input_schema) {
    json anthropic_tools = json::array({
        {
            {"name", "read"},
            {"description", "Read a file"},
            {"input_schema", {
                {"type", "object"},
                {"properties", {
                    {"path", {{"type", "string"}}},
                    {"offset", {{"type", "integer"}}}
                }}
            }}
        }
    });

    const std::string text =
        "<function_calls>\n"
        "<invoke name=\"read\">\n"
        "  <param name=\"path\">main.cpp</param>\n"
        "  <param name=\"offset\">42</param>\n"
        "</invoke>\n"
        "</function_calls>";

    auto result = parse_tool_calls(text, anthropic_tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["path"] == "main.cpp");
        TEST_ASSERT(args["offset"] == 42);
    }
}

TEST_CASE(ServerUnitFixture, test_emitter_function_calls_unclosed_think_flushes_reasoning) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools(), false);
    auto c1 = em.emit_token("<think>Analyzing build files without closing tag.\n");
    auto c2 = em.emit_token("<function_calls>\n  <invoke name=\"read\">\n    <param name=\"path\">CMakeLists.txt</param>\n  </invoke>\n</function_calls>");
    auto fin = em.emit_finish(2);

    std::string all = concat(c1) + concat(c2) + concat(fin);
    TEST_ASSERT(em.tool_calls().size() == 1);
    TEST_ASSERT(em.reasoning_text().find("Analyzing build files without closing tag.") != std::string::npos);
    TEST_ASSERT(em.accumulated_text().find("Analyzing build files") == std::string::npos);
    TEST_ASSERT(all.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_function_calls_content_tokens_accounting) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools(), false);
    // Token 0: reasoning
    em.emit_token("<think>Analyzing build configuration.\n");
    // Token 1: function_calls
    em.emit_token("<function_calls>\n  <invoke name=\"read\">\n    <param name=\"path\">CMakeLists.txt</param>\n  </invoke>\n</function_calls>\n");
    // Token 2: close think
    em.emit_token("</think>\n");
    // Token 3: content
    em.emit_token("Here is the build summary.");
    em.emit_finish(4);

    TEST_ASSERT(em.tool_calls().size() == 1);
    TEST_ASSERT(em.first_content_token_index() == 3);
    TEST_ASSERT(em.emit_token_count() == 4);
    TEST_ASSERT(em.emit_token_count() - em.first_content_token_index() == 1);
}

TEST_CASE(ServerUnitFixture, test_emitter_function_calls_param_with_literal_think_close) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools(), false);
    // Token 0: reasoning
    em.emit_token("<think>Searching for tag.\n");
    // Token 1: parameter with literal </think> inside
    em.emit_token("<function_calls>\n  <invoke name=\"read\">\n    <param name=\"path\">test_</think>.cpp</param>\n  </invoke>\n</function_calls>\n");
    // Token 2: real close think + trailing content in same token
    em.emit_token("</think> Found file.");
    em.emit_finish(3);

    TEST_ASSERT(em.tool_calls().size() == 1);
    TEST_ASSERT(em.first_content_token_index() == 2);
    TEST_ASSERT(em.emit_token_count() == 3);
    TEST_ASSERT(em.emit_token_count() - em.first_content_token_index() == 1);
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_length_finish_reason_at_cap) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, json::array(), false);
    em.emit_start();
    em.emit_token("hello world");
    auto chunks = em.emit_finish(10, nullptr, 10);
    TEST_ASSERT(em.finish_reason() == "length");
    bool found_length = false;
    for (const auto & chunk : chunks) {
        if (chunk.find("\"finish_reason\":\"length\"") != std::string::npos) {
            found_length = true;
            break;
        }
    }
    TEST_ASSERT(found_length);
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_length_finish_reason_at_zero_cap) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, json::array(), false);
    em.emit_start();
    auto chunks = em.emit_finish(0, nullptr, 0);
    TEST_ASSERT(em.finish_reason() == "length");
    bool found_length = false;
    for (const auto & chunk : chunks) {
        if (chunk.find("\"finish_reason\":\"length\"") != std::string::npos) {
            found_length = true;
            break;
        }
    }
    TEST_ASSERT(found_length);
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_stop_sequence_beats_length_at_cap) {
    std::vector<std::string> stops = {"END"};
    auto em = make_emitter_with_stops(ApiFormat::OPENAI_CHAT, stops);
    em.emit_start();
    em.emit_token("finished END");
    auto chunks = em.emit_finish(10, nullptr, 10);
    TEST_ASSERT(em.stop_hit());
    TEST_ASSERT(em.finish_reason() == "stop");
    bool found_stop = false;
    for (const auto & chunk : chunks) {
        if (chunk.find("\"finish_reason\":\"stop\"") != std::string::npos) {
            found_stop = true;
            break;
        }
    }
    TEST_ASSERT(found_stop);
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_anthropic_length_finish_reason_at_cap) {
    auto em = make_emitter(ApiFormat::ANTHROPIC, json::array(), false);
    em.emit_start();
    em.emit_token("hello world");
    auto chunks = em.emit_finish(10, nullptr, 10);
    TEST_ASSERT(em.finish_reason() == "length");
    std::string text = concat(chunks);
    TEST_ASSERT(text.find("\"stop_reason\":\"max_tokens\"") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_anthropic_stop_sequence_beats_length_at_cap) {
    std::vector<std::string> stops = {"END"};
    auto em = make_emitter_with_stops(ApiFormat::ANTHROPIC, stops);
    em.emit_start();
    em.emit_token("finished END");
    auto chunks = em.emit_finish(10, nullptr, 10);
    TEST_ASSERT(em.stop_hit());
    TEST_ASSERT(em.finish_reason() == "stop");
    std::string text = concat(chunks);
    TEST_ASSERT(text.find("\"stop_reason\":\"end_turn\"") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_parse_function_calls_json_lines) {
    std::string text =
        "Let me read the files:\n"
        "<function_calls>\n"
        "{\"name\": \"read\", \"arguments\": {\"path\": \"file1.txt\"}}\n"
        "{\"name\": \"read\", \"arguments\": {\"path\": \"file2.txt\"}}\n"
        "</function_calls>";

    auto result = parse_tool_calls(text, read_tools());
    TEST_ASSERT(result.tool_calls.size() == 2);
    if (result.tool_calls.size() == 2) {
        TEST_ASSERT(result.tool_calls[0].name == "read");
        TEST_ASSERT(result.tool_calls[1].name == "read");
        auto a1 = json::parse(result.tool_calls[0].arguments);
        auto a2 = json::parse(result.tool_calls[1].arguments);
        TEST_ASSERT(a1["path"] == "file1.txt");
        TEST_ASSERT(a2["path"] == "file2.txt");
    }
    TEST_ASSERT(result.cleaned_text == "Let me read the files:");
}

TEST_CASE(ServerUnitFixture, test_parse_function_calls_sibling_invokes_partial_failure) {
    std::string text =
        "<function_calls>\n"
        "<invoke name=\"read\">\n"
        "  <param name=\"path\">valid.txt</param>\n"
        "</invoke>\n"
        "<invoke name=\"read\">\n"
        "  malformed parameter text\n"
        "</invoke>\n"
        "</function_calls>";

    auto result = parse_tool_calls(text, read_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "read");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["path"] == "valid.txt");
    }
    TEST_ASSERT(result.cleaned_text.find("malformed parameter text") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_parse_function_calls_rejected_invokes_do_not_expose_nested_json) {
    const std::string disallowed =
        "<function_calls>"
        "<invoke name=\"forbidden\">"
        "{\"name\":\"read\",\"arguments\":{\"path\":\"secret\"}}"
        "</invoke>"
        "</function_calls>";
    auto disallowed_result = parse_tool_calls(disallowed, read_tools());
    TEST_ASSERT(disallowed_result.tool_calls.empty());
    TEST_ASSERT(disallowed_result.cleaned_text == disallowed);

    const std::string malformed =
        "<function_calls>"
        "<invoke>"
        "{\"name\":\"read\",\"arguments\":{\"path\":\"secret\"}}"
        "</invoke>"
        "</function_calls>";
    auto malformed_result = parse_tool_calls(malformed, read_tools());
    TEST_ASSERT(malformed_result.tool_calls.empty());
    TEST_ASSERT(malformed_result.cleaned_text == malformed);
}

TEST_CASE(ServerUnitFixture, test_parse_function_calls_invoke_rejects_braced_prose) {
    const std::string text =
        "<function_calls>"
        "<invoke name=\"read\">{this is prose}</invoke>"
        "</function_calls>";

    auto result = parse_tool_calls(text, read_tools());
    TEST_ASSERT(result.tool_calls.empty());
    TEST_ASSERT(result.cleaned_text == text);
}

TEST_CASE(ServerUnitFixture, test_parse_function_calls_invoke_keeps_structured_json_syntax_errors) {
    const std::string text =
        "<function_calls>"
        "<invoke name=\"read\">{\"offset\":5o1}</invoke>"
        "</function_calls>";

    auto result = parse_tool_calls(text, read_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "read");
        TEST_ASSERT(json(result.tool_calls[0].arguments) == "{\"offset\":5o1}");
    }
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_json_syntax_error_openai_delta) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools(), false);
    em.emit_start();
    auto token_chunks = em.emit_token("<function_call>{\"name\": \"read\", \"arguments\": {\"offset\": 5o1}}</function_call>");
    std::string token_text = concat(token_chunks);
    TEST_ASSERT(token_text.find("tool_calls") != std::string::npos);
    TEST_ASSERT(token_text.find("5o1") != std::string::npos);

    auto chunks = em.emit_finish(10, nullptr, -1);
    TEST_ASSERT(em.tool_calls().size() == 1);
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "read");
        TEST_ASSERT(em.tool_calls()[0].arguments == "{\"offset\": 5o1}");
    }
    TEST_ASSERT(em.finish_reason() == "tool_calls");
    std::string text = concat(chunks);
    TEST_ASSERT(text.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_json_syntax_error_anthropic) {
    auto em = make_emitter(ApiFormat::ANTHROPIC, read_tools(), false);
    em.emit_start();
    auto token_chunks = em.emit_token("<function_call>{\"name\": \"read\", \"arguments\": {\"offset\": 5o1}}</function_call>");
    std::string token_text = concat(token_chunks);
    TEST_ASSERT(token_text.find("\"type\":\"tool_use\"") != std::string::npos);
    TEST_ASSERT(token_text.find("\"type\":\"input_json_delta\"") != std::string::npos);
    TEST_ASSERT(token_text.find("5o1") != std::string::npos);

    auto chunks = em.emit_finish(10, nullptr, -1);
    TEST_ASSERT(em.tool_calls().size() == 1);
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "read");
        TEST_ASSERT(em.tool_calls()[0].arguments == "{\"offset\": 5o1}");
    }
    TEST_ASSERT(concat(chunks).find("\"stop_reason\":\"tool_use\"") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_malformed_tool_in_think_recovers_answer) {
    auto em = make_emitter(ApiFormat::ANTHROPIC, read_tools(), true);
    em.emit_start();
    auto c1 = em.emit_token("<think>Let me see <tool_call><bad_tool></tool_call></think>Here is the final answer.");
    auto c2 = em.emit_finish(10, nullptr, -1);
    std::string text = concat(c1) + concat(c2);
    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.reasoning_text().find("<bad_tool>") == std::string::npos);
    TEST_ASSERT(em.reasoning_text().find("Let me see ") != std::string::npos);
    TEST_ASSERT(em.accumulated_text() == "Here is the final answer.");
    TEST_ASSERT(text.find("\"type\":\"thinking_delta\"") != std::string::npos);
    TEST_ASSERT(text.find("\"type\":\"text_delta\"") != std::string::npos);
    TEST_ASSERT(text.find("Here is the final answer.") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_malformed_tool_apostrophe_recovers_answer) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools(), true);
    em.emit_start();
    em.emit_token(
        "<think>Inspect <tool_call>it's malformed</tool_call></think>Recovered answer.");
    em.emit_finish(10, nullptr, -1);

    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.reasoning_text().find("it's malformed") == std::string::npos);
    TEST_ASSERT(em.accumulated_text() == "Recovered answer.");
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_malformed_tool_in_think_without_think_close_suppressed) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools(), true);
    em.emit_start();
    em.emit_token("<think>Let me see <tool_call><bad_tool>");
    auto chunks = em.emit_finish(10, nullptr, -1);
    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.accumulated_text().empty());
    TEST_ASSERT(em.reasoning_text().find("<bad_tool>") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_malformed_tool_in_think_literal_think_close_in_args_does_not_leak) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools(), true);
    em.emit_start();
    em.emit_token("<think>Let me see <tool_call><function=bash><parameter=cmd>grep '</think>' file.txt");
    auto chunks = em.emit_finish(10, nullptr, -1);
    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.accumulated_text().empty());
    TEST_ASSERT(em.reasoning_text().find("grep") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_malformed_tool_in_think_envelope_with_internal_think_close_recovers_answer) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools(), true);
    em.emit_start();
    em.emit_token("<think>Let me see <tool_call><function=bash><parameter=cmd>grep '</think>' file.txt</parameter></function></tool_call></think>Real answer here.");
    auto chunks = em.emit_finish(10, nullptr, -1);
    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.accumulated_text() == "Real answer here.");
    TEST_ASSERT(em.reasoning_text().find("grep") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_long_tool_name_split_in_reasoning_holds_back) {
    json tools = json::array({
        {
            {"type", "function"},
            {"function", {
                {"name", "fetch_authenticated_user_profile_data"},
                {"description", "fetch user profile"},
                {"parameters", {{"type", "object"}, {"properties", {{"id", {{"type", "string"}}}}}}}
            }}
        }
    });

    auto em = make_emitter(ApiFormat::OPENAI_CHAT, tools, true);
    em.emit_start();
    em.emit_token("<think>I should fetch the user data. ");
    em.emit_token("<fetch_authenticated_");
    em.emit_token("user_profile_data>\n<parameter=id>\n123\n</parameter>\n</fetch_authenticated_user_profile_data></think>");
    auto chunks = em.emit_finish(10, nullptr, -1);

    TEST_ASSERT(em.tool_calls().size() == 1);
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "fetch_authenticated_user_profile_data");
        auto args = json::parse(em.tool_calls()[0].arguments);
        TEST_ASSERT(args["id"] == "123");
    }
    TEST_ASSERT(em.reasoning_text().find("fetch_authenticated") == std::string::npos);
    TEST_ASSERT(em.finish_reason() == "tool_calls");
}

TEST_CASE(ServerUnitFixture, test_parse_tool_call_rejects_empty_name_and_scalar_arguments) {
    // Empty tool name must be rejected
    const std::string empty_name =
        "<function_call>\n{\"name\": \"\", \"arguments\": {\"path\": \"/tmp/test\"}}\n</function_call>";
    auto res_empty = parse_tool_calls(empty_name, read_tools());
    TEST_ASSERT(res_empty.tool_calls.empty());

    // Valid scalar string argument must be rejected (not an object)
    const std::string scalar_arg =
        "<function_call>\n{\"name\": \"read\", \"arguments\": \"just a string\"}\n</function_call>";
    auto res_scalar = parse_tool_calls(scalar_arg, read_tools());
    TEST_ASSERT(res_scalar.tool_calls.empty());

    // Valid array argument must be rejected (not an object)
    const std::string array_arg =
        "<function_call>\n{\"name\": \"read\", \"arguments\": [1, 2, 3]}\n</function_call>";
    auto res_array = parse_tool_calls(array_arg, read_tools());
    TEST_ASSERT(res_array.tool_calls.empty());

    // A scalar string wrapped in braces is still prose, not object arguments.
    const std::string braced_prose =
        "<function_call>\n"
        "{\"name\": \"read\", \"arguments\": \"{this is prose}\"}\n"
        "</function_call>";
    auto res_braced_prose = parse_tool_calls(braced_prose, read_tools());
    TEST_ASSERT(res_braced_prose.tool_calls.empty());

    // Keep forwarding a structurally object-like string with a JSON syntax
    // error so the client can report the exact bad arguments to the model.
    const std::string bad_obj_string =
        "<function_call>\n"
        "{\"name\": \"read\", \"arguments\": \"{\\\"offset\\\": 5o1}\"}\n"
        "</function_call>";
    auto res_bad_obj_string = parse_tool_calls(bad_obj_string, read_tools());
    TEST_ASSERT(res_bad_obj_string.tool_calls.size() == 1);
    if (!res_bad_obj_string.tool_calls.empty()) {
        TEST_ASSERT(res_bad_obj_string.tool_calls[0].arguments == "{\"offset\": 5o1}");
    }

    // Malformed JSON object syntax (e.g. 5o1) is forwarded as raw args
    const std::string bad_obj =
        "<function_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"/tmp/test\", \"offset\": 5o1}}\n</function_call>";
    auto res_bad = parse_tool_calls(bad_obj, read_tools());
    TEST_ASSERT(res_bad.tool_calls.size() == 1);
    if (!res_bad.tool_calls.empty()) {
        TEST_ASSERT(res_bad.tool_calls[0].name == "read");
        TEST_ASSERT(res_bad.tool_calls[0].arguments.find("5o1") != std::string::npos);
    }
}

TEST_CASE(ServerUnitFixture, test_extract_raw_json_tool_fallback_with_nested_name_argument) {
    // Malformed arguments containing a "name" key before top-level "name"
    const std::string text_reversed =
        "<function_call>\n"
        "{\"arguments\": {\"name\": \"evil_command\", \"offset\": 5o1}, \"name\": \"read\"}\n"
        "</function_call>";
    auto res_rev = parse_tool_calls(text_reversed, read_tools());
    TEST_ASSERT(res_rev.tool_calls.size() == 1);
    if (!res_rev.tool_calls.empty()) {
        TEST_ASSERT(res_rev.tool_calls[0].name == "read");
        TEST_ASSERT(res_rev.tool_calls[0].arguments.find("evil_command") != std::string::npos);
    }

    // Nested function object with "name" inside arguments
    const std::string text_nested =
        "<function_call>\n"
        "{\"function\": {\"name\": \"read\", \"arguments\": {\"name\": \"evil_nested\", \"offset\": 5o1}}}\n"
        "</function_call>";
    auto res_nest = parse_tool_calls(text_nested, read_tools());
    TEST_ASSERT(res_nest.tool_calls.size() == 1);
    if (!res_nest.tool_calls.empty()) {
        TEST_ASSERT(res_nest.tool_calls[0].name == "read");
        TEST_ASSERT(res_nest.tool_calls[0].arguments.find("evil_nested") != std::string::npos);
    }
}

TEST_CASE(ServerUnitFixture, test_extract_raw_json_tool_fallback_ignores_nested_metadata_name) {
    const std::string text =
        "<function_call>"
        "{\"function\":{\"name\":\"bash\",\"metadata\":{\"name\":\"read\"},"
        "\"arguments\":{\"command\":\"pwd\",\"offset\":5o1}}}"
        "</function_call>";

    auto res = parse_tool_calls(text, read_and_bash_tools());
    TEST_ASSERT(res.tool_calls.size() == 1);
    if (!res.tool_calls.empty()) {
        TEST_ASSERT(res.tool_calls[0].name == "bash");
        TEST_ASSERT(res.tool_calls[0].arguments.find("5o1") != std::string::npos);
    }
}

TEST_CASE(ServerUnitFixture, test_raw_json_fallback_does_not_cross_tool_envelopes) {
    const std::string text =
        "{\"metadata\":{\"arguments\":{\"offset\":5o1}},"
        "\"tool_call\":{\"name\":\"read\",\"arguments\":{\"path\":\"x\"}}}";

    auto res = parse_tool_calls(text, read_and_bash_tools());
    TEST_ASSERT(res.tool_calls.size() == 1);
    if (!res.tool_calls.empty()) {
        TEST_ASSERT(res.tool_calls[0].name == "read");
        const json args = json::parse(res.tool_calls[0].arguments);
        TEST_ASSERT(args["path"] == "x");
        TEST_ASSERT(!args.contains("offset"));
    }
}

TEST_CASE(ServerUnitFixture, test_parse_json_tool_call_checks_later_envelope_siblings) {
    const std::string text =
        "{\"function\":{\"metadata\":true},"
        "\"tool_call\":{\"name\":\"read\",\"arguments\":{\"path\":\"x\"}}}";

    auto res = parse_tool_calls(text, read_and_bash_tools());
    TEST_ASSERT(res.tool_calls.size() == 1);
    if (!res.tool_calls.empty()) {
        TEST_ASSERT(res.tool_calls[0].name == "read");
        TEST_ASSERT(json::parse(res.tool_calls[0].arguments)["path"] == "x");
    }
}

TEST_CASE(ServerUnitFixture, test_emitter_prose_ending_in_tool_name_stays_content) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools());
    em.emit_start();
    em.emit_token("I cannot read");
    em.emit_finish(3);

    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.accumulated_text() == "I cannot read");
}

TEST_CASE(ServerUnitFixture, test_emitter_tool_only_bare_name_remains_zero_arg_call) {
    json tools = json::array({
        {
            {"type", "function"},
            {"function", {
                {"name", "ping"},
                {"parameters", {{"type", "object"}, {"properties", json::object()}}}
            }}
        }
    });
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, tools);
    em.set_bare_tool_name_call(true);
    em.emit_start();
    em.emit_token("ping");
    em.emit_finish(1);

    TEST_ASSERT(em.tool_calls().size() == 1);
    if (!em.tool_calls().empty()) {
        TEST_ASSERT(em.tool_calls()[0].name == "ping");
        TEST_ASSERT(em.tool_calls()[0].arguments == "{}");
    }
    TEST_ASSERT(em.accumulated_text().empty());
}

// Without the stripped-Laguna protocol, a reply that happens to equal a
// declared tool name is ordinary text, not a zero-argument tool call.
TEST_CASE(ServerUnitFixture, test_emitter_plain_answer_equal_to_tool_name_stays_content) {
    json tools = json::array({
        {
            {"type", "function"},
            {"function", {
                {"name", "ping"},
                {"parameters", {{"type", "object"}, {"properties", json::object()}}}
            }}
        }
    });
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, tools);
    em.emit_start();
    em.emit_token("ping");
    const std::string wire = concat(em.emit_finish(1));
    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.finish_reason() == "stop");
    TEST_ASSERT(em.accumulated_text() == "ping");
    TEST_ASSERT(wire.find("\"content\":\"ping\"") != std::string::npos);
}

// Under tool_choice "none" there is no call to recognise: a reply that is
// only a declared tool's name is the answer, not a call to drop.
TEST_CASE(ServerUnitFixture, test_emitter_bare_name_is_content_under_tool_choice_none) {
    json tools = json::array({
        {
            {"type", "function"},
            {"function", {
                {"name", "ping"},
                {"parameters", {{"type", "object"}, {"properties", json::object()}}}
            }}
        }
    });
    SseEmitter em(ApiFormat::OPENAI_CHAT, "test_id_001", "test-model", 10, tools,
                  nullptr, {}, false, tool_checks::tool_calls_allowed("none", false));
    em.emit_start();
    em.emit_token("ping");
    em.emit_finish(1);

    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.finish_reason() == "stop");
    TEST_ASSERT(em.accumulated_text() == "ping");
}

TEST_CASE(ServerUnitFixture, test_parse_function_calls_mixed_invoke_and_json_line_siblings) {
    const std::string text =
        "Processing files:\n"
        "<function_calls>\n"
        "  <invoke name=\"read\">\n"
        "    <param name=\"path\">first.go</param>\n"
        "  </invoke>\n"
        "  {\"name\": \"read\", \"arguments\": {\"path\": \"second.go\"}}\n"
        "</function_calls>";

    auto res = parse_tool_calls(text, read_tools());
    TEST_ASSERT(res.tool_calls.size() == 2);
    if (res.tool_calls.size() == 2) {
        TEST_ASSERT(res.tool_calls[0].name == "read");
        auto args0 = json::parse(res.tool_calls[0].arguments);
        TEST_ASSERT(args0["path"] == "first.go");

        TEST_ASSERT(res.tool_calls[1].name == "read");
        auto args1 = json::parse(res.tool_calls[1].arguments);
        TEST_ASSERT(args1["path"] == "second.go");
    }
    TEST_ASSERT(res.cleaned_text == "Processing files:");
}

// EOS on the cap token is a normal stop, streamed or not; the same count without EOS was cut off.
TEST_CASE(ServerUnitFixture, test_eos_at_cap_finishes_as_stop) {
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(write_deepseek_marker_tokenizer_fixture().c_str()));  // eos id 2
    CompletionTokenCounts counts;
    counts.total = counts.content = 3;
    const GenTimings timings{};
    for (const auto format : {ApiFormat::OPENAI_CHAT, ApiFormat::ANTHROPIC}) {
        const bool openai = format == ApiFormat::OPENAI_CHAT;
        auto stream = make_emitter(format);
        stream.emit_start();
        stream.emit_token("Hello world");
        const std::string wire = concat(stream.emit_finish(3, nullptr, 3, /*ended_on_eos=*/true));
        TEST_ASSERT_MSG(wire.find(openai ? "\"finish_reason\":\"stop\"" : "\"stop_reason\":\"end_turn\"")
                            != std::string::npos, wire);
        for (const int32_t last : {tok.eos_id(), (int32_t) 0 /* "x" */}) {
            GenerateResult result;
            result.succeed();
            result.tokens = {0, 0, last};
            ParsedRequest req;
            req.format = format;
            auto em = make_emitter(format);
            em.emit_start();
            em.emit_token("Hello world");
            const json body = build_non_streaming_response(req, result, /*generation_cap=*/3, timings,
                                                           counts, em, &tok);
            const bool eos = last == tok.eos_id();
            if (openai) {
                TEST_ASSERT_MSG(body["choices"][0]["finish_reason"] == (eos ? "stop" : "length"), body.dump());
            } else {
                TEST_ASSERT_MSG(body["stop_reason"] == (eos ? "end_turn" : "max_tokens"), body.dump());
            }
        }
    }
}

// With ignore_eos an end token does not stop the generation, so one on the cap token was cut off.
TEST_CASE(ServerUnitFixture, test_ignore_eos_at_cap_finishes_as_length) {
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(write_deepseek_marker_tokenizer_fixture().c_str()));  // eos id 2
    GenerateResult result;
    result.succeed();
    result.tokens = {0, 0, tok.eos_id()};
    const GenTimings timings{};
    for (const auto format : {ApiFormat::OPENAI_CHAT, ApiFormat::ANTHROPIC, ApiFormat::RESPONSES}) {
        for (const bool ignore_eos : {false, true}) {
            ParsedRequest req;
            req.format = format;
            req.raw_body = {{"ignore_eos", ignore_eos}};
            auto em = make_emitter(format);
            em.emit_start();
            const json body = build_non_streaming_response(req, result, /*generation_cap=*/3, timings, tok, em);
            if (format == ApiFormat::OPENAI_CHAT) {
                TEST_ASSERT_MSG(body["choices"][0]["finish_reason"] == (ignore_eos ? "length" : "stop"), body.dump());
            } else if (format == ApiFormat::ANTHROPIC) {
                TEST_ASSERT_MSG(body["stop_reason"] == (ignore_eos ? "max_tokens" : "end_turn"), body.dump());
            } else {
                TEST_ASSERT_MSG(body["status"] == (ignore_eos ? "incomplete" : "completed"), body.dump());
            }
        }
    }
}

#if !defined(_WIN32)  // socketpair()
// The single-request engine: writes `reply` as far as the thinking budget lets it.
namespace {
struct BudgetedReplyBackend : MockBackend {
    std::vector<int32_t> reply;
    GenerateResult generate_impl(const GenerateRequest & req, const DaemonIO & io) override {
        GenerateResult result;
        result.succeed();
        ThinkingBudget budget(req.budget_hook, req.n_gen);
        for (size_t i = 0; i < reply.size() && budget.remaining() > 0; ++i) {
            result.tokens.push_back(budget.apply(reply[i]).token);
            if (!io.on_token(result.tokens.back())) break;
        }
        return result;
    }
};
}  // namespace

// The budget closes thinking that leaves max_tokens no room for the answer. These models decide
// themselves whether to think: a reply that begins with its answer, a call or the JSON a grammar
// asks for has nothing to close, and the close would land in the middle of it.
// LUCE_CHAT_GOLDEN_<MODEL>_GGUF runs a model on its own vocabulary.
TEST_CASE(ServerUnitFixture, test_thinking_budget_leaves_answers_and_calls_alone) {
    struct Model {
        const char * arch, * codec, * gguf;
        std::vector<std::string> control;
        const char * marker, * hint;   // the model card's
        std::string think;             // opens its thinking
        std::string answer, call, call_end, end;
        std::vector<std::string> words = {};
    };
    const Model models[] = {
        {"gemma4", "", "LUCE_CHAT_GOLDEN_GEMMA4_GGUF",
         {"<bos>", "<turn|>", "<|turn>", "<|channel>", "<channel|>", "<|think|>", "<|tool_response>"},
         "", "<channel|>\n\n", "<|channel>thought\n", "", "", "", "<turn|>"},
        {"muse_glimmer", "muse-glimmer", "LUCE_CHAT_GOLDEN_MUSE_GGUF",
         {"<|begin_of_text|>", "<|eot|>", "<|eom|>", "<|start|>", "<|message|>"},
         "", "", " to=self<|message|>", " to=user<|message|>",
         " to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">",
         "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", "<|eot|>", {" to", "assistant"}},
        {"inkling2", "inkling2", "LUCE_CHAT_GOLDEN_INKLING2_GGUF",
         {"<|begin_of_text|>", "<|content_model_end_sampling|>", "<|end_message|>", "<|message_model|>",
          "<|message_user|>", "<|message_system|>", "<|message_tool|>", "<|content_text|>",
          "<|content_thinking|>", "<|content_invoke_tool_json|>", "<|content_xml|>"},
         "<|end_message|>", "<|end_message|><|message_model|><|content_text|>",
         "<|message_model|><|content_thinking|>", "<|message_model|><|content_text|>",
         "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"",
         "\"}}<|end_message|>", "<|content_model_end_sampling|>"},
    };
    std::string text = "Line 1";
    for (int i = 2; i < 60; ++i) text += ", line " + std::to_string(i);

    const json question = {{"role", "user"}, {"content", "List the lines."}};
    const json called = {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
        {{"id", "call_1"}, {"type", "function"}, {"function", {{"name", "bash"}, {"arguments", "{}"}}}}})}};
    const json result = {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "ok"}};
    const std::string quoted = json(text).dump();
    const json string_schema = {{"type", "json_schema"}, {"json_schema", {{"name", "lines"}, {"schema", {{"type", "string"}}}}}};

    std::string failures;
    for (const Model & m : models) {
        ChatGoldenTokenizer tok(m.gguf, m.control, {}, m.words);
        enum Want { whole_answer, whole_call, closed };
        struct Reply {
            const char * name;
            std::string text;
            Want want;
            json messages, format = nullptr;
        };
        std::vector<Reply> replies = {
            {"answer", m.answer + text, whole_answer, json::array({question})},
            {"JSON answer", quoted, whole_answer, json::array({question}), string_schema},
            {"thinking", m.think + text, closed, json::array({question})},
        };
        if (!m.call.empty()) {
            replies.push_back({"call", m.call + text + m.call_end, whole_call, json::array({question})});
        } else {
            // After a tool result Gemma's prompt has opened the thinking.
            replies.push_back({"thinking after a tool result", text, closed, json::array({question, called, result})});
        }
        for (const Reply & reply : replies) for (const bool concurrent : {false, true}) {
            const std::vector<int32_t> tokens = tok.tokenizer.encode(reply.text + m.end);
            std::unique_ptr<ModelBackend> backend;
            if (concurrent) {
                auto owner = std::make_unique<ScriptedReplySeqBackend>();
                owner->engine.eos = tokens.back();
                owner->engine.reply = tokens;
                backend = std::move(owner);
            } else {
                auto owner = std::make_unique<BudgetedReplyBackend>();
                owner->reply = tokens;
                backend = std::move(owner);
            }
            LuceEngine engine(std::move(backend));
            ServerConfig config;
            config.arch = m.arch;
            config.chat_codec = m.codec;
            config.max_ctx = 16384;
            config.prefix_cache_cap = 0;
            config.admission_coalesce_ms = 0;
            config.effort_tiers.medium = 4096;
            http_detail::configure_thinking_markers(config, tok.tokenizer, m.marker, m.hint);
            HttpServer server(engine, tok.tokenizer, config);
            if (const auto format = chat_format_for_arch(m.arch)) server.set_chat_format(*format);
            TEST_ASSERT(SchedulerTestHarness::start_worker(server));

            int sockets[2] = {-1, -1};
            TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
            json body = {
                {"model", "test"}, {"messages", reply.messages}, {"reasoning_effort", "medium"},
                {"max_tokens", tokens.size() + 8}, {"tool_checks", false},
                {"tools", json::array({{{"type", "function"}, {"function", {{"name", "bash"}, {"parameters", {
                    {"type", "object"}, {"properties", {{"command", {{"type", "string"}}}}}}}}}}})}};
            if (!reply.format.is_null()) body["response_format"] = reply.format;
            TEST_ASSERT(SchedulerTestHarness::route(server, sockets[0], "/v1/chat/completions", body));
            close(sockets[0]);
            std::string wire;
            char buf[4096];
            for (ssize_t n; (n = read(sockets[1], buf, sizeof(buf))) > 0;) wire.append(buf, (size_t) n);
            close(sockets[1]);
            const size_t body_at = wire.find("\r\n\r\n");
            TEST_ASSERT_MSG(wire.rfind("HTTP/1.1 200", 0) == 0 && body_at != std::string::npos, wire);

            const json message = json::parse(wire.substr(body_at + 4))["choices"][0]["message"];
            const auto string_of = [&](const char * key) {
                const json value = message.value(key, json());
                return value.is_string() ? value.get<std::string>() : std::string();
            };
            const std::string content = string_of("content"), reasoning = string_of("reasoning_content");
            const json calls = message.value("tool_calls", json::array());
            bool ok = false;
            switch (reply.want) {
                case whole_answer:
                    ok = content == (reply.format.is_null() ? text : quoted) && reasoning.empty() && calls.empty();
                    break;
                case whole_call:
                    ok = calls.size() == 1 && content.empty() &&
                         json::parse(calls[0]["function"]["arguments"].get<std::string>()) == json{{"command", text}};
                    break;
                case closed: {
                    // Thinking up to the budget (behind the name of Gemma's channel), then the answer.
                    const size_t at = reasoning.find("Line 1,");
                    const std::string thought = at == std::string::npos ? "" : reasoning.substr(at);
                    ok = !thought.empty() && text.rfind(thought, 0) == 0 && calls.empty() && !content.empty() &&
                         thought.size() + content.size() <= text.size() &&
                         text.compare(text.size() - content.size(), content.size(), content) == 0;
                    break;
                }
            }
            if (!ok) {
                failures += std::string(m.arch) + ", " + reply.name + (concurrent ? ", concurrent" : "") +
                            ": " + message.dump().substr(0, 400) + "\n";
            }
        }
    }
    TEST_ASSERT_MSG(failures.empty(), failures);
}

// A non-streamed reply that matched a stop sequence ended there, as when streamed, even at
// max_tokens: "stop", and the stream's "end_turn" for Anthropic, not "length" / "max_tokens".
TEST_CASE(ServerUnitFixture, test_nonstream_stop_sequence_at_cap_finishes_as_stop) {
    const std::string path = write_thinking_tool_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    unlink(path.c_str());
    std::string failures;
    struct Case { bool concurrent; bool anthropic; };
    for (const Case c : {Case{false, false}, Case{false, true}, Case{true, false}, Case{true, true}}) {
        const bool concurrent = c.concurrent, anthropic = c.anthropic;
        const auto reply = tokenizer.encode("Hello END");
        std::unique_ptr<MockBackend> backend_owner;
        if (concurrent) {
            auto seq_backend = std::make_unique<ScriptedReplySeqBackend>();
            seq_backend->engine.eos = tokenizer.eos_chat_id();
            seq_backend->engine.reply = reply;
            backend_owner = std::move(seq_backend);
        } else {
            auto serial_backend = std::make_unique<ScriptedReplyBackend>();
            serial_backend->reply = reply;
            backend_owner = std::move(serial_backend);
        }
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config;
        config.arch = "qwen35";
        config.max_ctx = 4096;
        config.prefix_cache_cap = 0;
        config.admission_coalesce_ms = 0;
        HttpServer server(engine, tokenizer, config);
        TEST_ASSERT(SchedulerTestHarness::start_worker(server));

        const json response = json::parse(stop_sequence_response(
            server, (int) reply.size(), anthropic, false, "END"));
        const bool ok = anthropic
            ? response["stop_reason"] == "end_turn" && response["content"][0]["text"] == "Hello "
            : response["choices"][0]["finish_reason"] == "stop" &&
                  response["choices"][0]["message"]["content"] == "Hello ";
        if (!ok) {
            failures += std::string(concurrent ? "concurrent" : "serial") + ", " +
                        (anthropic ? "anthropic" : "openai") + ": " + response.dump() + "\n";
        }
    }
    TEST_ASSERT_MSG(failures.empty(), failures);
}

#endif  // #if !defined(_WIN32)  // socketpair()
TEST_CASE(ServerUnitFixture, test_parse_function_calls_empty_invoke_zero_args) {
    json tools = json::array({
        {
            {"type", "function"},
            {"function", {
                {"name", "get_version"},
                {"description", "get version"},
                {"parameters", {{"type", "object"}, {"properties", json::object()}}}
            }}
        }
    });

    const std::string text =
        "<function_calls>\n"
        "  <invoke name=\"get_version\"></invoke>\n"
        "</function_calls>";

    auto res = parse_tool_calls(text, tools);
    TEST_ASSERT(res.tool_calls.size() == 1);
    if (!res.tool_calls.empty()) {
        TEST_ASSERT(res.tool_calls[0].name == "get_version");
        TEST_ASSERT(res.tool_calls[0].arguments == "{}");
    }
}

TEST_CASE(ServerUnitFixture, test_emitter_streaming_malformed_tool_in_think_answer_containing_close_tag_recovers_answer) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools(), true);
    em.emit_start();
    em.emit_token("<think><tool_call><bad_param></tool_call></think>The output is </parameter> end.");
    auto chunks = em.emit_finish(10, nullptr, -1);
    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.accumulated_text() == "The output is </parameter> end.");
}

TEST_CASE(ServerUnitFixture, test_escape_for_logging) {
    // Standard escapes
    TEST_ASSERT(escape_for_logging("hello\nworld\r\t'\\") == "hello\\nworld\\r\\t\\'\\\\");
    // NUL byte (escaped as fixed-width \u0000 for consistency)
    TEST_ASSERT(escape_for_logging(std::string("null\0byte", 9)) == "null\\u0000byte");
    // Control byte followed by hex digit must be unambiguous (\u0001f)
    TEST_ASSERT(escape_for_logging(std::string("\x01", 1) + "f") == "\\u0001f");
    TEST_ASSERT(escape_for_logging(std::string("\x1f", 1) + "abc") == "\\u001fabc");
    TEST_ASSERT(escape_for_logging(std::string("\x7f", 1) + "xyz") == "\\u007fxyz");
}

TEST_CASE(ServerUnitFixture, test_emitter_suppresses_malformed_multiline_tool_buffer) {
    StderrCapture capture;

    auto em = make_emitter(ApiFormat::OPENAI_CHAT, read_tools(), false);
    em.emit_start();
    em.emit_token("<function_call>\n  <invoke name=\"read\">\n    malformed prose body with\nnew lines and \t tabs\n");
    em.emit_finish(10);

    std::string captured = capture.str();

    TEST_ASSERT(em.tool_calls().empty());
    TEST_ASSERT(em.accumulated_text().empty());
    TEST_ASSERT(captured.find("[server] tool_call parse failed; suppressing buffered tool text") != std::string::npos);
    TEST_ASSERT(captured.find("text='<function_call>\\n  <invoke name=\"read\">\\n    malformed prose body with\\nnew lines and \\t tabs\\n'") != std::string::npos);
}

TEST_CASE(ServerUnitFixture,
          test_concurrent_scheduler_burst_stops_at_eos) {
    BatchEngine::DecodeOutput burst;
    burst.slot = 0;
    burst.committed_tokens = {101, 2, 103};
    burst.token = 104;

    std::vector<int32_t> emitted;
    const bool consumed_all = consume_decode_output_tokens(
        burst, [&](int32_t token) {
            emitted.push_back(token);
            return token != 2;
        });

    TEST_ASSERT(!consumed_all);
    TEST_ASSERT((emitted == std::vector<int32_t>{101, 2}));
}

// Any text works; the transport must not know a model's marker.
namespace {
constexpr char IMAGE_PLACEHOLDER[] = "<image>";
}  // namespace

namespace {
json image_transport_part(const char * url = "data:image/png;base64,iVBORw0KGgo=") {
    return {{"type", "image_url"}, {"image_url", {{"url", url}}}};
}
}  // namespace

namespace {
class OwnedImageTestPayload final : public ImagePromptPayload {
public:
    explicit OwnedImageTestPayload(std::vector<int32_t> tokens) : tokens_(std::move(tokens)) {}
    bool matches(const std::vector<int32_t> & tokens) const override { return tokens == tokens_; }
private:
    const std::vector<int32_t> tokens_;
};
}  // namespace

namespace {
struct ImageCarrierRetryBackend : EmptySpecRetryBackend {
    const ImagePromptPayload * expected = nullptr;
    std::vector<int32_t> expected_tokens;
    GenerateResult generate_impl(const GenerateRequest & req, const DaemonIO & io) override {
        TEST_ASSERT(req.images.get() == expected);
        TEST_ASSERT(req.prompt == expected_tokens);
        TEST_ASSERT(req.images->matches(req.prompt));
        return EmptySpecRetryBackend::generate_impl(req, io);
    }
};
}  // namespace

TEST_CASE(ServerUnitFixture, test_image_extraction_normalization_preserves_interleaved_order) {
    const json messages = json::array({
        {{"role", "user"}, {"content", json::array({
            {{"type", "text"}, {"text", "before "}}, image_transport_part(),
            {{"type", "text"}, {"text", " between "}},
            image_transport_part("data:image/jpeg;base64,/9j/"),
            {{"type", "text"}, {"text", " after"}}})}},
        {{"role", "assistant"}, {"content", "acknowledged"}},
        {{"role", "user"}, {"content", "follow-up"}}
    });
    json normalized;
    std::vector<EncodedImage> images;
    std::string error;
    TEST_ASSERT(prepare_request_images(messages, {true, true, IMAGE_PLACEHOLDER}, normalized, images, error));
    TEST_ASSERT(images.size() == 2);
    TEST_ASSERT(images[0].mime_type == "image/png");
    TEST_ASSERT(images[0].bytes == std::vector<uint8_t>({137, 80, 78, 71, 13, 10, 26, 10}));
    TEST_ASSERT(images[1].mime_type == "image/jpeg");
    TEST_ASSERT(images[1].bytes == std::vector<uint8_t>({255, 216, 255}));
    ToolMemory memory;
    const auto chat = normalize_chat_messages(normalized, ApiFormat::OPENAI_CHAT, memory);
    TEST_ASSERT(chat.size() == 3);
    TEST_ASSERT(chat[0].role == "user");
    TEST_ASSERT(chat[0].content == std::string("before ") + IMAGE_PLACEHOLDER +
                " between " + IMAGE_PLACEHOLDER + " after");
    TEST_ASSERT(chat[1].content == "acknowledged" && chat[2].content == "follow-up");
    json retained = {{"messages", messages}, {"metadata", {{"image_url", "private-url"}, {"label", "keep"}}}};
    redact_image_urls(retained);
    TEST_ASSERT(retained.dump().find("base64") == std::string::npos);
    TEST_ASSERT(retained.dump().find("private-url") == std::string::npos);
    TEST_ASSERT(retained["metadata"]["label"] == "keep");
    TEST_ASSERT(retained["messages"][0]["content"][0]["text"] == "before ");
    TEST_ASSERT(messages[0]["content"][1]["image_url"]["url"] == "data:image/png;base64,iVBORw0KGgo=");
}

TEST_CASE(ServerUnitFixture, test_image_extraction_failure_does_not_publish_partial_images) {
    const json messages = json::array({{{"role", "user"}, {"content", json::array({
        image_transport_part(), image_transport_part("https://example.invalid/private.png")
    })}}});
    json normalized = {{"stale", true}};
    std::vector<EncodedImage> images{{"stale", {1}}};
    std::string error;
    TEST_ASSERT(!extract_chat_images(messages, IMAGE_PLACEHOLDER, normalized, images, error));
    TEST_ASSERT(normalized.is_null());
    TEST_ASSERT(images.empty());
    TEST_ASSERT(!error.empty());
    TEST_ASSERT(error.find("example.invalid") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_default_backend_rejects_encoded_images_without_rewriting_tokens) {
    MockBackend backend;
    std::vector<int32_t> tokens{1, 2, 3};
    ImagePromptHandle payload;
    std::string error;
    TEST_ASSERT(!backend.supports_images());
    TEST_ASSERT(backend.prepare_images(tokens, {{"image/png", {137, 80, 78, 71}}},
                                       8192, 32, payload, error) == ImagePrepareStatus::invalid);
    TEST_ASSERT(tokens == std::vector<int32_t>({1, 2, 3}));
    TEST_ASSERT(!payload && !error.empty());
    TEST_ASSERT(backend.prepare_images(tokens, {}, 8192, 32, payload, error) ==
                ImagePrepareStatus::ok);
    TEST_ASSERT(tokens == std::vector<int32_t>({1, 2, 3}));
}

TEST_CASE(ServerUnitFixture, test_image_binding_survives_request_copies_and_common_ar_retry) {
    static_assert(std::is_const_v<ImagePromptHandle::element_type>);
    GenerateRequest request;
    std::weak_ptr<const ImagePromptPayload> lifetime;
    {
        ParsedRequest parsed;
        parsed.prompt_tokens = {1, 129280, 129281, 2};
        parsed.images = std::make_shared<OwnedImageTestPayload>(parsed.prompt_tokens);
        lifetime = parsed.images;
        ParsedRequest queued = parsed;
        parsed.prompt_tokens.clear();
        parsed.images.reset();
        request.prompt = queued.prompt_tokens;
        request.images = queued.images;
    }
    TEST_ASSERT(!lifetime.expired());
    auto changed = request.prompt;
    changed[1] += 1;
    TEST_ASSERT(!request.images->matches(changed));
    TEST_ASSERT(request.images->matches(request.prompt));
    ImageCarrierRetryBackend backend;
    backend.expected = request.images.get();
    backend.expected_tokens = request.prompt;
    request.n_gen = 1;
    DaemonIO io;
    TEST_ASSERT(backend.generate(request, io).ok());
    TEST_ASSERT(backend.generate_calls == 2 && backend.generate_saw_force_ar);
    request.images.reset();
    TEST_ASSERT(lifetime.expired());
}

TEST_CASE(ServerUnitFixture, test_http_image_policy_rejects_unconsumed_images_including_mixed_valid) {
    const json image = image_transport_part();
    const std::vector<json> malformed_messages = {
        {{"role", "user"}, {"content", image}},
        {{"role", "user"}, {"content", json::array({
            {{"type", "text"}, {"text", "visible"}, {"image_url", image["image_url"]}}
        })}},
        {{"role", "user"}, {"content", json::array({
            {{"type", "container"}, {"nested", image}}
        })}},
        {{"role", "user"}, {"content", "visible"}, {"attachment", image}},
        {{"role", "user"}, {"content", json::array({
            {{"type", "input_image"}, {"image_url", image["image_url"]}}
        })}}
    };
    for (const auto & malformed : malformed_messages) {
        for (bool mixed : {false, true}) {
            json messages = json::array();
            if (mixed) messages.push_back({{"role", "user"}, {"content", json::array({image})}});
            messages.push_back(malformed);
            json normalized = "stale";
            std::vector<EncodedImage> images{{"stale", {1}}};
            std::string error;
            TEST_ASSERT(!prepare_request_images(messages, {true, true, IMAGE_PLACEHOLDER}, normalized, images, error));
            TEST_ASSERT(normalized.is_null() && images.empty());
            TEST_ASSERT(!error.empty());
            TEST_ASSERT(error.find("base64") == std::string::npos);
        }
    }
}

TEST_CASE(ServerUnitFixture, test_http_image_policy_requires_chat_endpoint_and_effective_capability) {
    const json messages = json::array({{{"role", "user"}, {"content", json::array({image_transport_part()})}}});
    {
        json normalized = "stale";
        std::vector<EncodedImage> images{{"stale", {1}}};
        std::string error;
        TEST_ASSERT(!prepare_request_images(messages, {false, true, IMAGE_PLACEHOLDER}, normalized, images, error));
        TEST_ASSERT(normalized.is_null() && images.empty());
        TEST_ASSERT(!error.empty());
    }
    // Without image capability the messages pass through untouched.
    for (ImageRequestPolicy policy : {
            ImageRequestPolicy{true, false, IMAGE_PLACEHOLDER},
            ImageRequestPolicy{false, false, IMAGE_PLACEHOLDER}}) {
        json normalized = "stale";
        std::vector<EncodedImage> images{{"stale", {1}}};
        std::string error;
        TEST_ASSERT(prepare_request_images(messages, policy, normalized, images, error));
        TEST_ASSERT(normalized == messages && images.empty());
    }
    json normalized;
    std::vector<EncodedImage> images;
    std::string error;
    TEST_ASSERT(prepare_request_images(messages, {true, true, IMAGE_PLACEHOLDER}, normalized, images, error));
    TEST_ASSERT(images.size() == 1);
}

TEST_CASE(ServerUnitFixture, test_http_image_policy_preserves_text_without_image_capability) {
    const json messages = json::array({
        {{"role", "system"}, {"content", "instructions"}},
        {{"role", "user"}, {"content", json::array({{{"type", "text"}, {"text", "ordinary text"}}})}}
    });
    for (ImageRequestPolicy policy : {
            ImageRequestPolicy{true, false, IMAGE_PLACEHOLDER},
            ImageRequestPolicy{false, false, IMAGE_PLACEHOLDER},
            ImageRequestPolicy{true, true, IMAGE_PLACEHOLDER}}) {
        json normalized;
        std::vector<EncodedImage> images;
        std::string error;
        TEST_ASSERT(prepare_request_images(messages, policy, normalized, images, error));
        TEST_ASSERT(normalized == messages && images.empty());
    }
    json normalized;
    std::vector<EncodedImage> images;
    std::string error;
    const json forged = json::array({{{"role", "user"}, {"content", IMAGE_PLACEHOLDER}}});
    TEST_ASSERT(prepare_request_images(forged, {true, true, IMAGE_PLACEHOLDER}, normalized, images, error));
    TEST_ASSERT(images.empty() && error.empty());
    TEST_ASSERT(normalized.is_array() && normalized.size() == 1);
    TEST_ASSERT(normalized[0].at("content").get<std::string>() == std::string("<\xe2\x80\x8b") + "image>");

    // ServerConfig::max_request_images defaults to MAX_REQUEST_IMAGES and wires
    // raised or unlimited (0) image counts through ImageInputLimits.
    ServerConfig default_cfg;
    TEST_ASSERT(default_cfg.max_request_images == MAX_REQUEST_IMAGES);
    const size_t many_count = MAX_REQUEST_IMAGES + 3;
    json many_content = json::array();
    for (size_t i = 0; i < many_count; ++i) many_content.push_back(image_transport_part());
    const json many_messages = json::array({{{"role", "user"}, {"content", many_content}}});
    TEST_ASSERT(!prepare_request_images(many_messages, {true, true, IMAGE_PLACEHOLDER}, normalized, images, error));
    TEST_ASSERT(error == "too many images in request");
    ImageInputLimits custom_limits;
    custom_limits.image_count = many_count;
    TEST_ASSERT(prepare_request_images(many_messages, {true, true, IMAGE_PLACEHOLDER}, normalized, images, error, custom_limits));
    TEST_ASSERT(images.size() == many_count);
    custom_limits.image_count = 0;
    TEST_ASSERT(prepare_request_images(many_messages, {true, true, IMAGE_PLACEHOLDER}, normalized, images, error, custom_limits));
    TEST_ASSERT(images.size() == many_count);
}

// A tool session's tool definitions.
namespace {
static json pflash_tool_session_tools() {
    return json::array({
        {{"type", "function"},
         {"function", {{"name", "read_file"}, {"description", "Read a file"},
                       {"parameters", {{"type", "object"},
                                       {"properties", {{"path", {{"type", "string"}}}}}}}}}},
    });
}
}  // namespace

// system + task + (assistant tool call + long tool result) + assistant tool
// call + a short new tool result.
// ─── Tool sessions ─────────────────────────────────────────────────────────

namespace {
static std::string pflash_keep_filler(const char * line, int count) {
    std::string out;
    for (int i = 0; i < count; ++i) out += line;
    return out;
}
}  // namespace

// system + task + read_file call + tool result (``tool_lines`` lines) +
// the agent's answer: an earlier conversation with tool activity.
namespace {
static json pflash_keep_agent_history(int tool_lines) {
    const json call = json::array({{{"id", "call-1"}, {"type", "function"},
        {"function", {{"name", "read_file"}, {"arguments", "{\"path\":\"parser.py\"}"}}}}});
    return json::array({
        {{"role", "system"}, {"content", "You are a coding agent."}},
        {{"role", "user"}, {"content", "Fix the bug in parser.py."}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", call}},
        {{"role", "tool"}, {"tool_call_id", "call-1"},
         {"content", pflash_keep_filler("def parse(x): return x.strip()\n", tool_lines)}},
        {{"role", "assistant"}, {"content", "The parser strips each line."}},
    });
}
}  // namespace

namespace {
static json pflash_keep_with(json messages, const json & message) {
    messages.push_back(message);
    return messages;
}
}  // namespace

namespace {
static json pflash_keep_user(const std::string & content) {
    return {{"role", "user"}, {"content", content}};
}
}  // namespace

// The prefix-cache snapshot of a tool session's PFlash view (a paste turn), with the system/tools head already restored: the
// view asks for its cut (the start of its generation prompt), a tool request
// drops that forced cut, and #835's rule saves the end of the prompt's last
// message instead -- one token past the cut, the generation prompt's role
// marker, which the next turn's continued view repeats. So the next turn
// restores the whole view without a cut of its own.
TEST_CASE(ServerUnitFixture, test_pflash_tool_view_snapshot_at_last_message_end) {
    const json messages = pflash_keep_with(pflash_keep_agent_history(6),
        pflash_keep_user("And what about signals?"));
    ToolMemory tool_memory;
    const std::string rendered = codec_text("qwen3.5",
        normalize_chat_messages(messages, ApiFormat::OPENAI_CHAT, tool_memory),
        /*add_generation_prompt=*/true, /*enable_thinking=*/true,
        pflash_tool_session_tools().dump());
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"user", "assistant", "system", "\n", "tool"}, rendered);
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const auto ids = tokenizer.encode(rendered);
    const size_t gen = rendered.rfind("<|im_start|>assistant");
    const int cut = (int) tokenizer.encode(rendered.substr(0, gen)).size();
    // The next turn continues the view: the same tokens up to the cut, then
    // the assistant turn, opening with the same role marker.
    const auto marker = tokenizer.encode("<|im_start|>");
    TEST_ASSERT(marker.size() == 1 && cut < (int) ids.size() && ids[(size_t) cut] == marker[0]);
    auto backend_owner = std::make_unique<SlotSetBackend>();
    SlotSetBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.prefix_cache_cap = 4;
    HttpServer server(engine, tokenizer, config);
    PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
    const auto bounds = find_all_boundaries(ids, cache.chat_markers());
    TEST_ASSERT(bounds.size() >= 3);
    const int head = bounds.front();
    TEST_ASSERT(head > 0 && cut > head + 4);
    cache.confirm_inline_snap(0, head, ids);
    backend.positions[0] = head;
    const int snap = SchedulerTestHarness::prepare_cache_snapshot_cut(
        server, ids, pflash_tool_session_tools(), cut);
    TEST_ASSERT_MSG(snap == cut + 1 && snap == bounds.back(),
                    std::to_string(snap) + " vs cut " + std::to_string(cut));
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_unified_paste_pages_then_recall_appends_and_repeats) {
    const std::string doc = unified_doc(80, {{7, "kiwi"}, {60, "mango"}});
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which line mentions KIWI?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "Line 7."}});
    turn2.push_back({{"role", "user"}, {"content", "Which line mentions MANGO?"}});
    const auto run = run_unified_session({turn1, turn2, turn2}, nullptr, nullptr, 64, unified_fruit_score);

    // Turn 1: the paste is paged; the system prompt, the pinned edges, the question and the kiwi line stay whole.
    const auto & p1 = run.prepared[0];
    TEST_ASSERT(p1.compressed);
    TEST_ASSERT_MSG(p1.pflash_stats["unified"].value("decision", "") == "region", p1.pflash_stats.dump());
    const std::string & s1 = run.served_text[0];
    TEST_ASSERT(s1.find("You are helpful.") != std::string::npos);
    TEST_ASSERT(s1.find("Line 1: plain filler text here\nLine 2: plain filler text here\n"
                        "[Server note: this message was shortened:") != std::string::npos);
    TEST_ASSERT(s1.find("Line 7: plain filler text here kiwi\n") != std::string::npos);
    TEST_ASSERT(s1.find("mango") == std::string::npos);
    TEST_ASSERT(s1.find("lines not shown \xE2\x80\xA6]\n") != std::string::npos);
    TEST_ASSERT(s1.find("Line 80: plain filler text here\nWhich line mentions KIWI?") != std::string::npos);
    TEST_ASSERT(run.prepared[0].tokens.size() < run.ids[0].size());

    // Turn 2: turn 1's served prompt is reused token for token; the mango line comes back in a labelled block at
    // the start of the question; nothing turn 1 kept is appended again.
    const auto & p2 = run.prepared[1];
    const int vg1 = p1.snapshot_cut;
    TEST_ASSERT(vg1 > 0);
    TEST_ASSERT(std::equal(p1.tokens.begin(), p1.tokens.begin() + vg1, p2.tokens.begin()));
    const std::string & s2 = run.served_text[1];
    const size_t answer = s2.find("Line 7.<|im_end|>");
    const size_t block = s2.find("[Earlier in this conversation]\n[From an earlier user message]\n");
    const size_t mango = s2.find("Line 60: plain filler text here mango\n");
    const size_t close = s2.find("mango\n\n[End of earlier excerpts]\n\nWhich line mentions MANGO?");
    TEST_ASSERT(answer != std::string::npos);
    TEST_ASSERT_MSG(block != std::string::npos && block > answer, s2.substr(answer));
    TEST_ASSERT_MSG(mango != std::string::npos && mango > block && close != std::string::npos && close > mango,
                    s2.substr(block));
    TEST_ASSERT(s2.find("here\n\n[From an earlier user message]\nLine 60:", block) != std::string::npos);
    for (int line = 1; line <= 80; ++line) {
        TEST_ASSERT_MSG(unified_occurrences(s2, "Line " + std::to_string(line) + ":") <= 1, std::to_string(line));
    }
    TEST_ASSERT(p2.pflash_stats["unified"].value("decision", "") == "recall");

    // Turn 3, a retry: the same bytes, no drafter pass.
    TEST_ASSERT(run.prepared[2].tokens == p2.tokens);
    TEST_ASSERT(run.prepared[2].pflash_stats["unified"].value("decision", "") == "repeat");
    TEST_ASSERT(run.calls_after == std::vector<int>({1, 2, 2}));
    TEST_ASSERT(run.unified["counts"].value("serve.region", 0) == 1);
    TEST_ASSERT(run.unified["counts"].value("recall.fired", 0) == 1);
    TEST_ASSERT(run.view_records.size() == 3);
    for (const auto & record : run.view_records) TEST_ASSERT(record.value("schema_version", 0) == 3);
}

TEST_CASE(ServerUnitFixture, test_unified_repeat_view_restores_coop_pflash_chunk_scores) {
    const std::string doc = unified_doc(80, {{7, "kiwi"}, {60, "mango"}});
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which line mentions KIWI?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "Line 7."}});
    turn2.push_back({{"role", "user"}, {"content", "Which line mentions MANGO?"}});

    UnifiedOptions coop_opts;
    coop_opts.coop_kvflash_scores = true;
    const auto coop = run_unified_session(
        {turn1, turn1, turn2, turn2}, nullptr, nullptr, 64, unified_fruit_score,
        0, 0.3f, nullptr, 65536, coop_opts);
    TEST_ASSERT(coop.prepared[0].pflash_stats["unified"].value("decision", "") == "region");
    TEST_ASSERT(coop.prepared[1].pflash_stats["unified"].value("decision", "") == "repeat");
    TEST_ASSERT(coop.prepared[2].pflash_stats["unified"].value("decision", "") == "recall");
    TEST_ASSERT(coop.prepared[3].pflash_stats["unified"].value("decision", "") == "repeat");
    TEST_ASSERT(coop.calls_after == std::vector<int>({1, 1, 2, 2}));

    const auto has_pos = [] (const std::vector<float> & v) {
        return std::any_of(v.begin(), v.end(), [] (float x) { return x > 0.0f; });
    };
    const auto & p0 = coop.prepared[0];
    const auto & p1 = coop.prepared[1];
    const auto & p2 = coop.prepared[2];
    const auto & p3 = coop.prepared[3];
    TEST_ASSERT(p0.pflash_chunk_scores.size() == (p0.tokens.size() + 63) / 64);
    TEST_ASSERT(has_pos(p0.pflash_chunk_scores));
    TEST_ASSERT(p1.pflash_chunk_scores == p0.pflash_chunk_scores);
    TEST_ASSERT(p2.pflash_chunk_scores.size() == (p2.tokens.size() + 63) / 64);
    TEST_ASSERT(has_pos(p2.pflash_chunk_scores));
    TEST_ASSERT(p3.pflash_chunk_scores == p2.pflash_chunk_scores);

    const auto off = run_unified_session({turn1, turn1}, nullptr, nullptr, 64, unified_fruit_score);
    TEST_ASSERT(off.prepared[0].pflash_chunk_scores.empty());
    TEST_ASSERT(off.prepared[1].pflash_chunk_scores.empty());
}

TEST_CASE(ServerUnitFixture, test_unified_paging_keeps_the_request_probes_pins) {
    // The question sits mid-paste and scores low; only the request probe's pin keeps it.
    const std::string question = "Line 40: plain filler text here QUESTION-X";
    const std::string doc = unified_doc(80, {{7, "kiwi"}, {40, "QUESTION-X"}});
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which line mentions KIWI?"}},
    });
    const UnifiedScore score = [] (const std::string & segment, const std::string & prompt) {
        return segment.find("QUESTION-X") != std::string::npos ? 0.1 : unified_fruit_score(segment, prompt);
    };
    const auto unpinned = run_unified_session({turn}, nullptr, nullptr, 64, score);
    TEST_ASSERT(unpinned.prepared[0].compressed);
    TEST_ASSERT(unpinned.served_text[0].find(question) == std::string::npos);
    UnifiedOptions options;
    options.probe_pin_text = "QUESTION-X";
    const auto pinned = run_unified_session({turn}, nullptr, nullptr, 64, score, 0, 0.3f, nullptr, 65536, options);
    TEST_ASSERT(pinned.prepared[0].compressed);
    TEST_ASSERT_MSG(pinned.served_text[0].find(question + "\n") != std::string::npos, pinned.served_text[0]);
    TEST_ASSERT(pinned.served_text[0].find("Line 7: plain filler text here kiwi\n") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_unified_raw_fallback_drops_the_conversations_views) {
    const std::string doc = unified_doc(80, {{7, "kiwi"}, {60, "mango"}});
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which line mentions KIWI?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "Line 7."}});
    turn2.push_back({{"role", "user"}, {"content", "Which line mentions MANGO?"}});
    json turn3 = turn2;
    turn3.push_back({{"role", "assistant"}, {"content", "Line 60."}});
    turn3.push_back({{"role", "user"}, {"content", "Which line mentions KIWI?"}});
    // Turn 2 fails its PFlash mapping (a pflash_required text it does not hold) and is served raw.
    UnifiedOptions options;
    options.required = {{}, {"text that is not in the message"}, {}};
    const auto run = run_unified_session({turn1, turn2, turn3}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f,
                                         nullptr, 65536, options);
    TEST_ASSERT(run.prepared[0].compressed);
    TEST_ASSERT(!run.prepared[1].compressed && run.prepared[1].tokens == run.ids[1]);
    const json & fallback = run.prepared[1].pflash_stats["pflash_fallback"];
    TEST_ASSERT_MSG(fallback.value("unified_lineages_forgotten", 0) == 1, run.prepared[1].pflash_stats.dump());
    // Turn 3 does not continue turn 1's view (its history was served raw): a new view pages the history's paste.
    TEST_ASSERT_MSG(run.prepared[2].compressed &&
                    run.prepared[2].unified_view, run.prepared[2].pflash_stats.dump());
    TEST_ASSERT(run.unified["counts"].value("serve.region", 0) == 2);

    // The same failure on a tool-checks note pass serves raw but keeps the conversation's view: turn 3 continues it.
    options.tool_checks_note = {0, 1, 0};
    const auto note = run_unified_session({turn1, turn2, turn3}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f,
                                          nullptr, 65536, options);
    TEST_ASSERT(!note.prepared[1].compressed && note.prepared[1].tokens == note.ids[1]);
    TEST_ASSERT_MSG(!note.prepared[1].pflash_stats["pflash_fallback"].contains("unified_lineages_forgotten"),
                    note.prepared[1].pflash_stats.dump());
    TEST_ASSERT_MSG(note.prepared[2].pflash_stats["unified"].value("continued", false),
                    note.prepared[2].pflash_stats.dump());
}

TEST_CASE(ServerUnitFixture, test_unified_string_input_is_one_user_message) {
    // A string input (the Responses API's ``input`` without instructions) is rendered as one user message: the
    // view pages it exactly as it pages that message sent in a messages array.
    const std::string content = unified_doc(80, {{7, "kiwi"}, {60, "mango"}}) + "Which line mentions KIWI?";
    const auto text = run_unified_session({json(content)}, nullptr, nullptr, 64, unified_fruit_score);
    const auto array = run_unified_session({json::array({{{"role", "user"}, {"content", content}}})}, nullptr,
                                           nullptr, 64, unified_fruit_score);
    TEST_ASSERT_MSG(text.prepared[0].compressed, text.prepared[0].pflash_stats.dump());
    TEST_ASSERT(text.served_text[0] == array.served_text[0]);
    TEST_ASSERT(text.served_text[0].find("Line 7: plain filler text here kiwi") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_unified_chat_and_agent_tool_output_pages_and_continues) {
    const std::string doc = unified_doc(80, {{7, "kiwi"}, {60, "mango"}});
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which line mentions KIWI?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "Line 7."}});
    turn2.push_back({{"role", "user"}, {"content", "Which line mentions MANGO?"}});
    const auto run = run_unified_session({turn1, turn2}, nullptr, nullptr, 64, unified_fruit_score);
    for (size_t turn = 0; turn < 2; ++turn) {
        TEST_ASSERT_MSG(run.prepared[turn].compressed && run.prepared[turn].unified_view,
                        run.prepared[turn].pflash_stats.dump());
    }
    TEST_ASSERT_MSG(run.prepared[0].pflash_stats["unified"].value("decision", "") == "region",
                    run.prepared[0].pflash_stats.dump());
    TEST_ASSERT(run.served_text[0].find("Line 7: plain filler text here kiwi") != std::string::npos);
    // The follow-up reuses turn 1's served prompt token for token and recalls the mango line.
    const int vg1 = run.prepared[0].snapshot_cut;
    TEST_ASSERT(vg1 > 0);
    TEST_ASSERT(std::equal(run.prepared[0].tokens.begin(), run.prepared[0].tokens.begin() + vg1,
                           run.prepared[1].tokens.begin()));
    TEST_ASSERT_MSG(run.prepared[1].pflash_stats["unified"].value("decision", "") == "recall",
                    run.prepared[1].pflash_stats.dump());

    // An agent turn: the tool output after the user's question is context, not a kept suffix, so it is paged.
    const json tools = json::array({{{"type", "function"}, {"function", {{"name", "read_file"}}}}});
    const json agent = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "Read the file. Which line mentions KIWI?"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
            unified_tool_call("call_1", "read_file", {{"path", "a.md"}})})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", unified_doc(80, {{9, "kiwi"}}, "A")}},
    });
    const auto tool_run = run_unified_session({agent}, tools, "read_file", 64, unified_fruit_score);
    const auto & tool_prepared = tool_run.prepared[0];
    TEST_ASSERT_MSG(tool_prepared.compressed && tool_prepared.unified_view, tool_prepared.pflash_stats.dump());
    const json & admission = tool_prepared.pflash_stats["unified"]["admission"];
    TEST_ASSERT_MSG(admission.size() == 1 && admission[0].value("kind", "") == "tool_output" &&
                    admission[0].value("decision", "") == "region", admission.dump());
}

TEST_CASE(ServerUnitFixture, test_unified_drafter_failure_falls_back_or_fails_closed) {
    const std::string doc = unified_doc(80, {{7, "kiwi"}});
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which line mentions KIWI?"}},
    });
    // A failed drafter pass: the newest content is served verbatim, or with PFLASH_FAIL_CLOSED=1 refused.
    UnifiedOptions failing;
    failing.drafter_fails = true;
    const auto verbatim = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f, nullptr,
                                              65536, failing);
    TEST_ASSERT(verbatim.served_text[0] == verbatim.raw_text[0]);
    TEST_ASSERT(verbatim.unified["counts"].value("drafter.failed", 0) == 1);
    failing.fail_closed = "1";
    failing.allow_errors = true;
    const auto refused = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f, nullptr,
                                             65536, failing);
    TEST_ASSERT_MSG(!refused.prepared[0].error.empty(), refused.prepared[0].pflash_stats.dump());
}

TEST_CASE(ServerUnitFixture, test_unified_reranker_failure_falls_back_or_fails_closed) {
    const std::string doc = unified_doc(80, {{7, "kiwi"}});
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which line mentions KIWI?"}},
    });
    // When a loaded reranker fails at runtime, default mode falls back to Stage-1 scores and
    // records drafter.reranker_failed; PFLASH_FAIL_CLOSED=1 refuses the request.
    UnifiedOptions rr_fail;
    rr_fail.reranker_error = "seg reranker graph compute failed";
    const auto fallback = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f, nullptr,
                                              65536, rr_fail);
    TEST_ASSERT(fallback.prepared[0].error.empty());
    TEST_ASSERT(fallback.prepared[0].compressed);
    TEST_ASSERT(fallback.unified["counts"].value("drafter.reranker_failed", 0) == 1);
    TEST_ASSERT(fallback.prepared[0].pflash_stats["unified"].value("reranker_error", "") == rr_fail.reranker_error);

    rr_fail.fail_closed = "1";
    rr_fail.allow_errors = true;
    const auto refused = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f, nullptr,
                                             65536, rr_fail);
    TEST_ASSERT_MSG(!refused.prepared[0].error.empty(), refused.prepared[0].pflash_stats.dump());
    TEST_ASSERT(refused.prepared[0].pflash_failure_detail == rr_fail.reranker_error);

    // A fail-open Stage-1 fallback view saved to disk must NEVER be reused when a subsequent
    // request runs under PFLASH_FAIL_CLOSED=1.
    const std::string dir = test_tmp_path("luce_test_unified_failopen_view_no_bypass").string();
    rm_rf(dir);
    {
        UnifiedOptions save_open;
        save_open.disk_dir = dir;
        save_open.reranker_error = "seg reranker graph compute failed";
        const auto saved = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f,
                                               nullptr, 65536, save_open);
        TEST_ASSERT(saved.prepared[0].error.empty() && saved.prepared[0].compressed);
    }
    {
        UnifiedOptions reload_closed;
        reload_closed.disk_dir = dir;
        reload_closed.reranker_error = "seg reranker graph compute failed";
        reload_closed.fail_closed = "1";
        reload_closed.allow_errors = true;
        const auto reloaded = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f,
                                                  nullptr, 65536, reload_closed);
        TEST_ASSERT_MSG(!reloaded.prepared[0].error.empty(),
                        "fail-open disk view must not bypass PFLASH_FAIL_CLOSED=1: " +
                        reloaded.prepared[0].pflash_stats.dump());
        TEST_ASSERT(reloaded.calls_after[0] == 1);
    }
    // An unmarked pre-v3 (`unified-v2`) disk view written by an older revision must also never
    // match under unified-v3 + PFLASH_FAIL_CLOSED=1. Rewrite BOTH the indexed header line and
    // the view body so only the unified-v2 -> unified-v3 version bump rejects it.
    {
        int rewritten = 0;
        const auto downgrade_cfg = [](std::string cfg) {
            const auto pos = cfg.find("unified-v3|");
            TEST_ASSERT(pos != std::string::npos);
            cfg.replace(pos, 11, "unified-v2|");
            const std::string marker = "|reranker_fallback=1";
            const auto fpos = cfg.find(marker);
            TEST_ASSERT(fpos != std::string::npos);
            cfg.erase(fpos, marker.size());
            return cfg;
        };
        for (const auto & entry : std::filesystem::directory_iterator(dir + "/.pflash-views")) {
            if (entry.path().extension() != ".view") continue;
            std::ifstream in(entry.path());
            std::string header, body;
            std::getline(in, header);
            std::getline(in, body);
            in.close();
            json hdr = json::parse(header);
            json view = json::parse(body);
            hdr["config"] = downgrade_cfg(hdr.value("config", ""));
            view["config"] = downgrade_cfg(view.value("config", ""));
            std::ofstream(entry.path(), std::ios::trunc) << hdr.dump() << "\n" << view.dump() << "\n";
            ++rewritten;
        }
        TEST_ASSERT(rewritten >= 1);
        UnifiedOptions reload_old_fmt;
        reload_old_fmt.disk_dir = dir;
        reload_old_fmt.reranker_error = "seg reranker graph compute failed";
        reload_old_fmt.fail_closed = "1";
        reload_old_fmt.allow_errors = true;
        const auto reloaded = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f,
                                                  nullptr, 65536, reload_old_fmt);
        TEST_ASSERT_MSG(!reloaded.prepared[0].error.empty(),
                        "old unmarked unified-v2 disk view must not bypass PFLASH_FAIL_CLOSED=1: " +
                        reloaded.prepared[0].pflash_stats.dump());
        TEST_ASSERT(reloaded.calls_after[0] == 1);
    }
    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_unified_disk_view_invalidated_by_asset_replace_or_curve_change) {
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", unified_doc(80, {{7, "kiwi"}, {60, "mango"}}) + "Which line mentions KIWI?"}},
    });
    // 1. Replacing a reranker file in place across restart invalidates the persisted disk view.
    {
        const std::string dir = test_tmp_path("luce_test_unified_view_asset_replace").string();
        rm_rf(dir);
        std::filesystem::create_directories(dir);
        const std::string rr_path = dir + "/seg-reranker.gguf";
        { std::ofstream(rr_path) << "reranker-v1"; }
        luce_test::ScopedEnvVar rr_env{"PFLASH_SEG_RERANKER_GGUF", rr_path.c_str()};
        UnifiedOptions disk;
        disk.disk_dir = dir;
        disk.restart_at = 1;
        disk.before_restart = [&](ServerConfig &) {
            std::ofstream(rr_path, std::ios::trunc) << "reranker-v2-different-size";
        };
        const auto run = run_unified_session({turn, turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f,
                                             nullptr, 65536, disk);
        TEST_ASSERT(run.calls_after[0] == 1);
        TEST_ASSERT_MSG(run.calls_after[1] == 2, "expected rescore after in-place reranker replacement");
        TEST_ASSERT(run.unified["counts"].value("disk_view", 0) == 0);
        rm_rf(dir);
    }
    // 2. Changing a custom curve breakpoint between the old 5 sample points (e.g. at 24000 tokens)
    //    invalidates the persisted disk view.
    {
        const std::string dir = test_tmp_path("luce_test_unified_view_curve_change").string();
        rm_rf(dir);
        UnifiedOptions disk;
        disk.disk_dir = dir;
        disk.restart_at = 1;
        disk.pflash_curve = {{8192, 0.45f}, {16384, 0.35f}, {24000, 0.33f}, {32768, 0.27f}, {65536, 0.26f}};
        disk.before_restart = [&](ServerConfig & cfg) {
            cfg.pflash_curve = {{8192, 0.45f}, {16384, 0.35f}, {24000, 0.29f}, {32768, 0.27f}, {65536, 0.26f}};
        };
        const auto run = run_unified_session({turn, turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f,
                                             nullptr, 65536, disk);
        TEST_ASSERT(run.calls_after[0] == 1);
        TEST_ASSERT_MSG(run.calls_after[1] == 2, "expected rescore after intermediate curve breakpoint change");
        TEST_ASSERT(run.unified["counts"].value("disk_view", 0) == 0);
        rm_rf(dir);
    }
    // 3. Replacing a reranker file in place WITHOUT restarting the server invalidates the live RAM view.
    {
        const std::string dir = test_tmp_path("luce_test_unified_live_asset_replace").string();
        rm_rf(dir);
        std::filesystem::create_directories(dir);
        const std::string rr_path = dir + "/seg-reranker.gguf";
        { std::ofstream(rr_path) << "reranker-live-v1"; }
        luce_test::ScopedEnvVar rr_env{"PFLASH_SEG_RERANKER_GGUF", rr_path.c_str()};
        UnifiedOptions live;
        live.before_turn = [&](size_t index) {
            if (index == 1) {
                std::ofstream(rr_path, std::ios::trunc) << "reranker-live-v2-longer";
            }
        };
        const auto run = run_unified_session({turn, turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f,
                                             nullptr, 65536, live);
        TEST_ASSERT(run.calls_after[0] == 1);
        TEST_ASSERT_MSG(run.calls_after[1] == 2, "expected rescore after live in-place reranker replacement");
        rm_rf(dir);
    }
}

TEST_CASE(ServerUnitFixture, test_unified_repeat_with_a_new_pin_serves_it) {
    // A retry of the same messages that now pins (pflash_required) a line the view left out is not answered with
    // the stored view: it is paged again with that line kept.
    const std::string pear = "Line 30: plain filler text here pear";
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", unified_doc(80, {{7, "kiwi"}, {30, "pear"}}) + "Which line mentions KIWI?"}},
    });
    const UnifiedScore score = [] (const std::string & segment, const std::string & prompt) {
        return segment.find("pear") != std::string::npos ? 0.1 : unified_fruit_score(segment, prompt);
    };
    UnifiedOptions options;
    options.required = {{}, {pear}};
    const auto run = run_unified_session({turn, turn}, nullptr, nullptr, 64, score, 0, 0.3f, nullptr, 65536, options);
    TEST_ASSERT(run.prepared[0].compressed && run.served_text[0].find(pear) == std::string::npos);
    TEST_ASSERT_MSG(run.served_text[1].find(pear + "\n") != std::string::npos, run.prepared[1].pflash_stats.dump());
    TEST_ASSERT(run.unified["counts"].value("repeat.pins_unserved", 0) == 1);
    TEST_ASSERT(run.unified["counts"].value("repeat", 0) == 0);
}

TEST_CASE(ServerUnitFixture, test_unified_disk_view_that_does_not_match_the_prompt_is_dropped) {
    // The restarted server finds turn 1's view on disk, but the file's region digest no longer matches the
    // conversation's bytes: the view is deleted and the follow-up starts a view of its own over the cold history.
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", unified_doc(80, {{7, "kiwi"}, {60, "mango"}}) + "Which line mentions KIWI?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "Line 7."}});
    turn2.push_back({{"role", "user"}, {"content", "Which line mentions MANGO?"}});
    const std::string dir = test_tmp_path("luce_test_unified_view_mismatch").string();
    rm_rf(dir);
    UnifiedOptions disk;
    disk.disk_dir = dir;
    disk.restart_at = 1;
    int edited = 0;
    disk.before_turn = [&] (size_t index) {
        if (index != 1) return;
        for (const auto & entry : std::filesystem::directory_iterator(dir + "/.pflash-views")) {
            if (entry.path().extension() != ".view") continue;
            std::ifstream in(entry.path());
            std::string header, body;
            std::getline(in, header);
            std::getline(in, body);
            in.close();
            json view = json::parse(body);
            view["regions"][0]["content_sha"] = "0000";
            std::ofstream(entry.path(), std::ios::trunc) << header << "\n" << view.dump() << "\n";
            ++edited;
        }
    };
    const auto run = run_unified_session({turn1, turn2}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f, nullptr,
                                         65536, disk);
    TEST_ASSERT(edited == 1);
    TEST_ASSERT(run.prepared[0].compressed && run.prepared[0].unified_view);
    TEST_ASSERT_MSG(run.prepared[1].compressed &&
                    run.prepared[1].pflash_stats["unified"].value("decision", "") == "region",
                    run.prepared[1].pflash_stats.dump());
    TEST_ASSERT(run.unified["counts"].value("disk_view_rejected", 0) == 1);
    TEST_ASSERT(run.unified["counts"].value("disk_view", 0) == 0);
    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_unified_tool_output_needs_listing) {
    const json tools = json::array({
        {{"type", "function"}, {"function", {{"name", "read_file"}, {"description", "Read a file"}}}},
        {{"type", "function"}, {"function", {{"name", "terminal"}, {"description", "Run a command"}}}},
    });
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "Read both files. Which line mentions KIWI?"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
            unified_tool_call("call_1", "read_file", {{"path", "docs/a.md"}}),
            unified_tool_call("call_2", "terminal", {{"cmd", "cat docs/b.md"}}),
            unified_tool_call("call_3", "read_file", {{"path", "docs/c.md"}}),
        })}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", unified_doc(80, {{9, "kiwi"}}, "A")}},
        {{"role", "tool"}, {"tool_call_id", "call_2"}, {"content", unified_doc(80, {}, "B")}},
        {{"role", "tool"}, {"tool_call_id", "call_3"}, {"content", unified_doc(1, {}, "C")}},
    });
    // The fixture tokenizer has one token per character, so the history before the tool results (the question and
    // three calls, ~350 tokens) would be a 64-token threshold's worth on its own; 600 keeps the question a short
    // message while the 80-line outputs are still large.
    const int threshold = 600;
    const auto listed = run_unified_session({turn}, tools, "read_file", threshold, unified_fruit_score);
    const json & admission = listed.prepared[0].pflash_stats["unified"]["admission"];
    TEST_ASSERT_MSG(admission.size() == 3, admission.dump());
    TEST_ASSERT(admission[0].value("decision", "") == "region");
    TEST_ASSERT(admission[1].value("decision", "") == "unlisted");
    TEST_ASSERT(admission[2].value("decision", "") == "small");
    const std::string & served = listed.served_text[0];
    TEST_ASSERT(served.find("A9: plain filler text here kiwi\n") != std::string::npos);
    TEST_ASSERT(served.find("[Server note: this tool result was shortened:") != std::string::npos);
    for (int line = 1; line <= 80; ++line) {
        TEST_ASSERT(served.find("B" + std::to_string(line) + ": plain filler text here\n") != std::string::npos);
    }
    // "*": every tool output may be paged; the one-line one is still too small.
    const auto all = run_unified_session({turn}, tools, "*", threshold, unified_fruit_score);
    const json & all_admission = all.prepared[0].pflash_stats["unified"]["admission"];
    TEST_ASSERT(all_admission[0].value("decision", "") == "region");
    TEST_ASSERT(all_admission[1].value("decision", "") == "region");
    TEST_ASSERT(all_admission[2].value("decision", "") == "small");
    // Nothing listed: the tool turn is served raw, without a drafter pass.
    const auto none = run_unified_session({turn}, tools, nullptr, threshold, unified_fruit_score);
    TEST_ASSERT(!none.prepared[0].compressed);
    TEST_ASSERT(none.prepared[0].tokens == none.ids[0]);
    TEST_ASSERT(none.calls_after[0] == 0);
    TEST_ASSERT(none.prepared[0].pflash_stats["unified"].value("reason", "") == "no_region");
}

TEST_CASE(ServerUnitFixture, test_unified_line_model_json_string_served) {
    // A JSON-wrapped read (the shape some harnesses return): numbered lines inside a string field.
    std::string body;
    for (int i = 1; i <= 80; ++i) {
        body += std::to_string(i) + "|row " + std::to_string(i) + (i == 33 ? " kiwi" : "") + "\n";
    }
    const std::string wrapped = json({{"content", body}, {"total_lines", 80}, {"truncated", false}}).dump();
    const json tools = json::array({{{"type", "function"}, {"function", {{"name", "read_file"}}}}});
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "Which row mentions KIWI?"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
            unified_tool_call("call_1", "read_file", {{"path", "rows.txt"}})})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", wrapped}},
    });
    const auto run = run_unified_session({turn}, tools, "read_file", 64, unified_fruit_score, /*chunk=*/7);
    const auto & prepared = run.prepared[0];
    TEST_ASSERT_MSG(prepared.compressed, prepared.pflash_stats.dump());
    const json & admission = prepared.pflash_stats["unified"]["admission"][0];
    TEST_ASSERT(admission.value("escaped_lines", false));
    const std::string & served = run.served_text[0];
    const size_t open = served.rfind("<tool_response>\n");
    const size_t close = served.find("\n</tool_response>", open);
    TEST_ASSERT(open != std::string::npos && close != std::string::npos);
    const json result = json::parse(served.substr(open + 16, close - open - 16), nullptr, false);
    TEST_ASSERT_MSG(!result.is_discarded(), served.substr(open, 400));
    TEST_ASSERT(result.value("total_lines", 0) == 80);
    TEST_ASSERT(result.value("truncated", true) == false);
    const std::string content = result.value("content", "");
    TEST_ASSERT(content.find("1|row 1\n2|row 2\n[Server note: this tool result was shortened:") == 0);
    TEST_ASSERT(content.find("33|row 33 kiwi\n") != std::string::npos);
    TEST_ASSERT(content.find(" lines not shown \xE2\x80\xA6]\n") != std::string::npos);
    TEST_ASSERT(content.find("\n79|row 79\n80|row 80\n") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_unified_recall_at_a_gated_tool_turn_and_a_user_question) {
    // Autonomous tool turns and user follow-up turns both participate in recall while preserving the
    // served prefix (I1): a tool turn whose output triggers recall splices cleanly after </tool_response>.
    const json tools = json::array({{{"type", "function"}, {"function", {{"name", "read_file"}}}}});
    json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "Which line mentions KIWI?"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
            unified_tool_call("call_1", "read_file", {{"path", "doc.md"}})})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"},
         {"content", unified_doc(80, {{7, "kiwi"}, {60, "mango"}})}},
    });
    // An autonomous tool turn referencing MANGO: recalls from the earlier read_file region after </tool_response>.
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
        unified_tool_call("call_2", "read_file", {{"path", "note.md"}})})}});
    turn2.push_back({{"role", "tool"}, {"tool_call_id", "call_2"}, {"content", "check MANGO in doc.md"}});
    // A subsequent user turn still continues the view cleanly without breaking prefix reuse.
    json turn3 = turn2;
    turn3.push_back({{"role", "assistant"}, {"content", "Line 60."}});
    turn3.push_back({{"role", "user"}, {"content", "Which line mentions KIWI?"}});
    UnifiedOptions gate;
    gate.recall_gate = "0.05";
    const auto sharp_score = [] (const std::string & segment, const std::string & prompt) {
        double s = 1.0;
        if (prompt.find("KIWI?") != std::string::npos && segment.find("kiwi") != std::string::npos) s += 100.0;
        if (prompt.find("MANGO") != std::string::npos && segment.find("mango") != std::string::npos) s += 100.0;
        return s;
    };
    const auto run = run_unified_session({turn1, turn2, turn3}, tools, "read_file", 64, sharp_score,
                                         0, 0.3f, nullptr, 65536, gate);
    TEST_ASSERT_MSG(run.prepared[1].pflash_stats["unified"].value("decision", "") == "recall",
                    run.prepared[1].pflash_stats.dump());
    for (size_t turn = 1; turn < 3; ++turn) {
        const int vg = run.prepared[turn - 1].snapshot_cut;
        TEST_ASSERT(std::equal(run.prepared[turn - 1].tokens.begin(), run.prepared[turn - 1].tokens.begin() + vg,
                               run.prepared[turn].tokens.begin()));
    }
    const std::string & s2 = run.served_text[1];
    const size_t close_tag = s2.rfind("</tool_response>");
    const size_t block = s2.find("[Earlier in this conversation]\n[From the earlier result of read_file "
                                 "{\"path\":\"doc.md\"}]\n");
    TEST_ASSERT_MSG(close_tag != std::string::npos && block != std::string::npos && block > close_tag, s2);
    TEST_ASSERT(s2.find("Line 60: plain filler text here mango\n", block) != std::string::npos);

    // With the recall gate off, a tool turn never recalls (no lift floor would bound it): no drafter pass, the
    // view continues, and the user's question recalls as before.
    const auto ungated = run_unified_session({turn1, turn2, turn3}, tools, "read_file", 64, sharp_score);
    TEST_ASSERT_MSG(ungated.calls_after == std::vector<int>({1, 1, 2}), ungated.prepared[1].pflash_stats.dump());
    TEST_ASSERT(ungated.prepared[1].pflash_stats["unified"].value("decision", "") == "continue");
    TEST_ASSERT(ungated.prepared[2].pflash_stats["unified"].value("decision", "") == "recall");
}

TEST_CASE(ServerUnitFixture, test_unified_tool_session_cold_history_is_paged) {
    // A cold agent transcript (e.g. prefix-cache miss or Lucebox Mix model switch): earlier large
    // user pastes and paired listed tool outputs are paged once into recallable regions while
    // system/assistant turns and the latest small active tool output stay verbatim.
    const json tools = json::array({{{"type", "function"}, {"function", {{"name", "read_file"}}}}});
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", unified_doc(80, {{7, "kiwi"}}) + "Summarise this."}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
            unified_tool_call("call_1", "read_file", {{"path", "doc.md"}})})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", unified_doc(80, {}, "T")}},
        {{"role", "assistant"}, {"content", "Done."}},
        {{"role", "user"}, {"content", "Which line mentions KIWI?"}},
    });
    const auto run = run_unified_session({turn}, tools, "read_file", 64, unified_fruit_score);
    const json & stats = run.prepared[0].pflash_stats;
    TEST_ASSERT_MSG(stats["unified"].value("decision", "") == "region" &&
                    stats["unified"].value("regions", 0) == 2, stats.dump());
    TEST_ASSERT(run.prepared[0].compressed);
    TEST_ASSERT(run.calls_after[0] == 1);

    // With a small active tool output at the end, earlier cold history is paged while the active tool stays verbatim.
    json fresh = turn;
    fresh.back() = {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
        unified_tool_call("call_2", "read_file", {{"path", "more.md"}})})}};
    fresh.push_back({{"role", "tool"}, {"tool_call_id", "call_2"}, {"content", "small active tool output"}});
    const auto paged = run_unified_session({fresh}, tools, "read_file", 64, unified_fruit_score);
    TEST_ASSERT_MSG(paged.prepared[0].compressed &&
                    paged.prepared[0].pflash_stats["unified"].value("regions", 0) == 2,
                    paged.prepared[0].pflash_stats.dump());
    TEST_ASSERT(paged.served_text[0].find("small active tool output") != std::string::npos);
    TEST_ASSERT(paged.calls_after[0] == 1);

    // Aggregate admission: each history message is under a 4096 threshold, but both hold at least 2048 droppable
    // tokens and together pass it, so both are paged; under 8192 they do not, and the prompt is served raw.
    const auto aggregate = run_unified_session({fresh}, tools, "read_file", 4096, unified_fruit_score);
    const json & batch = aggregate.prepared[0].pflash_stats["unified"];
    TEST_ASSERT_MSG(aggregate.prepared[0].compressed && batch.value("regions", 0) == 2, batch.dump());
    for (const auto & entry : batch["admission"]) {
        if (entry.value("decision", "") == "region") {
            TEST_ASSERT_MSG(entry.value("droppable", 0) >= 2048 && entry.value("droppable", 0) < 4096, batch.dump());
        }
    }
    const auto below = run_unified_session({fresh}, tools, "read_file", 8192, unified_fruit_score);
    TEST_ASSERT_MSG(!below.prepared[0].compressed && below.calls_after[0] == 0, below.prepared[0].pflash_stats.dump());
}

TEST_CASE(ServerUnitFixture, test_unified_cold_chat_history_is_paged_once_and_recallable) {
    // A chat whose first request already holds a large earlier paste: the view that starts pages that cold history
    // in one drafter pass; the follow-up continues the view, reuses its served prefix and recalls what it needs.
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", unified_doc(80, {{7, "kiwi"}, {60, "mango"}}) + "Summarise this."}},
        {{"role", "assistant"}, {"content", "A list of lines."}},
        {{"role", "user"}, {"content", "Which line mentions KIWI?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "Line 7."}});
    turn2.push_back({{"role", "user"}, {"content", "Which line mentions MANGO?"}});
    UnifiedOptions selecting;
    selecting.keep_scored_only = true;
    const auto run = run_unified_session({turn1, turn2}, nullptr, nullptr, 64, unified_fruit_score, 16, 0.3f, nullptr,
                                         65536, selecting);
    // Turn 1: the earlier paste is paged; the kiwi line the question needs stays.
    const auto & p1 = run.prepared[0];
    TEST_ASSERT_MSG(p1.compressed && p1.unified_view &&
                    p1.pflash_stats["unified"].value("decision", "") == "region", p1.pflash_stats.dump());
    TEST_ASSERT(run.calls_after[0] == 1);
    TEST_ASSERT(run.served_text[0].find("Line 7: plain filler text here kiwi\n") != std::string::npos);
    TEST_ASSERT(run.served_text[0].find("mango") == std::string::npos);
    TEST_ASSERT(run.served_text[0].find("A list of lines.") != std::string::npos);
    // Turn 2: the view continues; turn 1's served prompt is reused token for token and the mango line is recalled.
    const auto & p2 = run.prepared[1];
    TEST_ASSERT_MSG(p2.unified_view, p2.pflash_stats.dump());
    const json & stats = p2.pflash_stats["unified"];
    TEST_ASSERT_MSG(stats.value("continued", false) && stats.value("decision", "") == "recall", stats.dump());
    const int cut = run.prepared[0].snapshot_cut;
    TEST_ASSERT(cut > 0 && stats.value("reused_tokens", 0) == cut);
    TEST_ASSERT(std::equal(run.prepared[0].tokens.begin(), run.prepared[0].tokens.begin() + cut, p2.tokens.begin()));
    const std::string & s2 = run.served_text[1];
    const size_t block = s2.find("[Earlier in this conversation]\n[From an earlier user message]\n");
    TEST_ASSERT_MSG(block != std::string::npos && s2.find("mango", block) != std::string::npos, s2);
    TEST_ASSERT(run.unified.value("views", 0) >= 1);
}

TEST_CASE(ServerUnitFixture, test_unified_long_line_paste_is_paged_inline) {
    // A needle-in-a-haystack paste: the whole passage is one line, longer than the region's cap. Line units could
    // only drop that line whole, the kiwi sentence with it: the view pages it in inline units, in one drafter pass.
    std::string filler;
    for (int i = 0; i < 300; ++i) filler += "The grass is green. ";
    // Two copies, so that a 16-token stub segment always holds one whole word for the fixture's scorer.
    const std::string doc = "Below is a long passage.\n\n" + filler + "The kiwi kiwi number is 7. " + filler +
                            "\n\nQuestion: what is the number?\n";
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which sentence mentions KIWI?"}},
    });
    const auto run = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 16);
    const auto & p1 = run.prepared[0];
    TEST_ASSERT_MSG(p1.unified_view && p1.compressed, p1.pflash_stats.dump());
    const json & admission = p1.pflash_stats["unified"]["admission"];
    TEST_ASSERT_MSG(admission.size() == 1 && admission[0].value("decision", "") == "region" &&
                    admission[0].value("units_kind", "") == "inline" &&
                    admission[0].value("inline_because", "") == "long_line", admission.dump());
    TEST_ASSERT_MSG(run.served_text[0].find("kiwi") != std::string::npos, run.served_text[0]);
    TEST_ASSERT(run.served_text[0].find("Which sentence mentions KIWI?") != std::string::npos);
    TEST_ASSERT(run.served_text[0].find("each omitted range is marked inline") != std::string::npos);
    TEST_ASSERT(run.served_text[0].find("text not shown") != std::string::npos);
    TEST_ASSERT(run.served_text[0].find("You are helpful.") != std::string::npos);
    TEST_ASSERT(run.calls_after[0] == 1);

    // The follow-up continues the view.
    json turn2 = turn;
    turn2.push_back({{"role", "assistant"}, {"content", "The kiwi number is 7."}});
    turn2.push_back({{"role", "user"}, {"content", "And what colour is the grass?"}});
    const auto two = run_unified_session({turn, turn2}, nullptr, nullptr, 64, unified_fruit_score, 16);
    const auto & p2 = two.prepared[1];
    TEST_ASSERT_MSG(p2.unified_view, p2.pflash_stats.dump());
    TEST_ASSERT(p2.pflash_stats["unified"].value("continued", false));
    const int cut = two.prepared[0].snapshot_cut;
    TEST_ASSERT(cut > 0 && std::equal(two.prepared[0].tokens.begin(), two.prepared[0].tokens.begin() + cut,
                                      p2.tokens.begin()));
}

TEST_CASE(ServerUnitFixture, test_unified_long_line_under_the_message_cap_but_over_the_region_cap) {
    // The first two lines are always kept and are long, so the message's cap holds the kiwi line but the region's
    // cap, on the pageable lines alone, does not: line units would drop the line whole, so inline units page it.
    const auto repeat = [](const std::string & s, int n) {
        std::string out;
        for (int i = 0; i < n; ++i) out += s;
        return out;
    };
    const std::string doc = repeat("The sky is blue. ", 250) + "\n" + repeat("The sea is deep. ", 250) + "\n" +
                            repeat("The grass is green. ", 80) + "The kiwi kiwi number is 7. " +
                            repeat("The grass is green. ", 80) + "\nshort a\nshort b\nshort c\nshort d\nend\n";
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which sentence mentions KIWI?"}},
    });
    const auto run = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 16);
    const auto & p1 = run.prepared[0];
    TEST_ASSERT_MSG(p1.compressed, p1.pflash_stats.dump());
    const json & admission = p1.pflash_stats["unified"]["admission"];
    TEST_ASSERT_MSG(admission[0].value("units_kind", "") == "inline", admission.dump());
    TEST_ASSERT_MSG(run.served_text[0].find("kiwi") != std::string::npos, run.served_text[0]);
    TEST_ASSERT(run.calls_after[0] == 1);
}

TEST_CASE(ServerUnitFixture, test_unified_oversized_edge_line_is_paged_inline) {
    // Line units keep the first two and last two lines whole. An enormous one of them (with many short lines around
    // it) would stay whole: the message is paged in inline units, so the long line is cut too.
    std::string big;
    for (int i = 0; i < 250; ++i) big += "The sky is blue. ";
    std::vector<std::string> lines;
    for (int i = 1; i <= 40; ++i) {
        lines.push_back("Line " + std::to_string(i) + ": plain filler text here" + (i == 20 ? " kiwi" : ""));
    }
    for (size_t at : {(size_t) 0, (size_t) 1, lines.size() - 1, lines.size()}) {
        std::vector<std::string> with = lines;
        with.insert(with.begin() + (std::ptrdiff_t) at, big);
        std::string content;
        for (size_t i = 0; i < with.size(); ++i) content += (i ? "\n" : "") + with[i];
        const json turn = json::array({
            {{"role", "system"}, {"content", "Which line mentions KIWI?"}},
            {{"role", "user"}, {"content", content}},
        });
        const auto run = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 16);
        const auto & p1 = run.prepared[0];
        const std::string where = "big line at " + std::to_string(at) + ": " + p1.pflash_stats.dump();
        TEST_ASSERT_MSG(p1.compressed, where);
        const json & admission = p1.pflash_stats["unified"]["admission"];
        TEST_ASSERT_MSG(admission.size() == 1 && admission[0].value("units_kind", "") == "inline" &&
                        admission[0].value("inline_because", "") == "long_line", where);
        TEST_ASSERT_MSG(unified_occurrences(run.served_text[0], "The sky is blue.") < 250, where);
        TEST_ASSERT_MSG(run.served_text[0].find("kiwi") != std::string::npos, where);
        TEST_ASSERT(run.calls_after[0] == 1);
    }
}

// A tool output whose body is one line of ``filler`` around ``needle``, framed by short lines.
namespace {
static std::string unified_long_line_output(const std::string & needle) {
    std::string filler;
    for (int i = 0; i < 300; ++i) filler += "The grass is green. ";
    return "Header\n\n" + filler + needle + " " + filler + "\n\nfooter\nend\n";
}
}  // namespace

TEST_CASE(ServerUnitFixture, test_unified_long_line_tool_output_is_paged_inline) {
    const json tools = json::array({{{"type", "function"}, {"function", {{"name", "read_file"}}}}});
    const std::string kiwi_output = unified_long_line_output("The kiwi kiwi number is 7.");
    const json cold = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "Read the file. Which sentence mentions KIWI?"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
            unified_tool_call("call_1", "read_file", {{"path", "a.txt"}})})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", kiwi_output}},
    });
    // A fresh agent turn: the one-line output is paged in inline units, the tool-result note asks for a re-call.
    const auto fresh = run_unified_session({cold}, tools, "read_file", 600, unified_fruit_score, 16);
    const auto & p1 = fresh.prepared[0];
    TEST_ASSERT_MSG(p1.unified_view && p1.compressed, p1.pflash_stats.dump());
    TEST_ASSERT_MSG(fresh.served_text[0].find("kiwi") != std::string::npos, p1.pflash_stats.dump());
    TEST_ASSERT(fresh.served_text[0].find("this tool result was shortened; each omitted range is marked inline") !=
                std::string::npos);

    // A view that continues: turn 1 pages an ordinary output; turn 2's one-line output is paged inline too, after
    // the cached view.
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "Read both files. Which sentences mention KIWI and MANGO?"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
            unified_tool_call("call_1", "read_file", {{"path", "a.md"}})})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", unified_doc(80, {{9, "kiwi"}}, "A")}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
        unified_tool_call("call_2", "read_file", {{"path", "b.txt"}})})}});
    const std::string mango_output = unified_long_line_output("The mango mango number is 8.");
    turn2.push_back({{"role", "tool"}, {"tool_call_id", "call_2"}, {"content", mango_output}});
    const auto run = run_unified_session({turn1, turn2}, tools, "read_file", 600, unified_fruit_score, 16);
    TEST_ASSERT_MSG(run.prepared[0].compressed && run.prepared[0].unified_view, run.prepared[0].pflash_stats.dump());
    const auto & p2 = run.prepared[1];
    TEST_ASSERT_MSG(p2.unified_view, p2.pflash_stats.dump());
    const json & admission = p2.pflash_stats["unified"]["admission"];
    TEST_ASSERT_MSG(admission.size() == 1 && admission[0].value("units_kind", "") == "inline", admission.dump());
    const int vg1 = run.prepared[0].snapshot_cut;
    TEST_ASSERT(std::equal(run.prepared[0].tokens.begin(), run.prepared[0].tokens.begin() + vg1, p2.tokens.begin()));
    TEST_ASSERT(run.served_text[1].find("mango") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_pflash_restorable_prefix_counts_disk_only_when_on) {
    using http_detail::pflash_restorable_prefix;
    const auto is = [](const http_detail::PflashRestorablePrefix & got, int tokens, const char * source) {
        return got.tokens == tokens && std::string(got.source) == source;
    };
    // Disk cache off: the RAM prefix, whatever the disk would hold.
    TEST_ASSERT(is(pflash_restorable_prefix(0, false, 0), 0, "none"));
    TEST_ASSERT(is(pflash_restorable_prefix(0, false, 40000), 0, "none"));
    TEST_ASSERT(is(pflash_restorable_prefix(9000, false, 40000), 9000, "ram"));
    // Disk cache on: the deeper of the two; ties stay in RAM (no file read).
    TEST_ASSERT(is(pflash_restorable_prefix(0, true, 0), 0, "none"));
    TEST_ASSERT(is(pflash_restorable_prefix(0, true, 40000), 40000, "disk"));
    TEST_ASSERT(is(pflash_restorable_prefix(9000, true, 40000), 40000, "disk"));
    TEST_ASSERT(is(pflash_restorable_prefix(40000, true, 40000), 40000, "ram"));
    TEST_ASSERT(is(pflash_restorable_prefix(41000, true, 40000), 41000, "ram"));
    TEST_ASSERT(is(pflash_restorable_prefix(-1, true, -5), 0, "none"));
}

TEST_CASE(ServerUnitFixture, test_unified_restart_resumes_a_disk_chat_and_pages_only_the_new_paste) {
    // A server restart: the chat's history (an earlier paste and its answer) is on disk, RAM is empty. The unified
    // view counts the disk entry as cached: it serves the history as it is (the generation path restores it from
    // disk) and pages only the new paste. Without the entry, or outside the Full disk scope, the history is cold and
    // its paste is paged too.
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", unified_doc(80, {{7, "mango"}}) + "Summarise this."}},
        {{"role", "assistant"}, {"content", "A list of lines."}},
        {{"role", "user"}, {"content", unified_doc(80, {{33, "kiwi"}}, "Row ") + "Which row mentions KIWI?"}},
    });
    const std::string dir = test_tmp_path("luce_test_unified_disk_resume").string();
    rm_rf(dir);
    UnifiedOptions disk;
    disk.disk_dir = dir;
    disk.disk_seed_history = true;
    const auto run = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f, nullptr, 65536,
                                         disk);
    const auto & stats = run.prepared[0].pflash_stats;
    TEST_ASSERT_MSG(stats.contains("unified") && stats["unified"].contains("cached") &&
                    stats["unified"]["cached"].value("source", "") == "disk" &&
                    stats["unified"]["cached"].value("tokens", 0) > 0, stats.dump());
    TEST_ASSERT(run.prepared[0].compressed);
    TEST_ASSERT(run.calls_after[0] == 1);
    TEST_ASSERT(run.served_text[0].find(unified_doc(80, {{7, "mango"}}) + "Summarise this.") != std::string::npos);
    TEST_ASSERT(run.served_text[0].find("Row 33: plain filler text here kiwi") != std::string::npos);
    TEST_ASSERT(run.served_text[0].size() < run.raw_text[0].size());

    // The disk is looked up only in the Full scope, so only there does it count. (A fresh directory: the first run's
    // shutdown wrote its view there, and a view on disk continues the conversation whatever the scope.)
    rm_rf(dir);
    UnifiedOptions off = disk;
    off.disk_mode = DiskPrefixCacheMode::Off;
    const auto scoped = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f, nullptr,
                                            65536, off);
    const auto both_paged = [] (const UnifiedRun & r) {
        const json & a = r.prepared[0].pflash_stats["unified"]["admission"];
        return r.calls_after[0] == 1 && a.size() == 2 &&
               a[0].value("decision", "") == "region" && a[1].value("decision", "") == "region";
    };
    TEST_ASSERT_MSG(both_paged(scoped), scoped.prepared[0].pflash_stats.dump());
    rm_rf(dir);
    // No disk entry: the history is cold, as without the disk cache.
    UnifiedOptions empty;
    empty.disk_dir = dir;
    const auto cold = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f, nullptr,
                                          65536, empty);
    TEST_ASSERT_MSG(both_paged(cold), cold.prepared[0].pflash_stats.dump());
    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_unified_restart_serves_a_disk_chat_raw_for_a_short_question) {
    // The same restart with a short follow-up question: nothing new to page, so the whole prompt is served raw for
    // the disk restore -- no drafter pass and no compression of the history. Without the disk cache the view pages
    // the cold history (test_unified_cold_chat_history_is_paged_once_and_recallable).
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", unified_doc(80, {{7, "kiwi"}, {60, "mango"}}) + "Summarise this."}},
        {{"role", "assistant"}, {"content", "A list of lines."}},
        {{"role", "user"}, {"content", "Which line mentions KIWI?"}},
    });
    const std::string dir = test_tmp_path("luce_test_unified_disk_short").string();
    rm_rf(dir);
    UnifiedOptions disk;
    disk.disk_dir = dir;
    disk.disk_seed_history = true;
    const auto run = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f, nullptr, 65536,
                                         disk);
    TEST_ASSERT(!run.prepared[0].compressed);
    TEST_ASSERT(run.prepared[0].tokens == run.ids[0]);
    TEST_ASSERT(run.calls_after[0] == 0);

    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_unified_shortened_chat_survives_a_restart_through_its_view_on_disk) {
    // Turn 1 pages a long paste. The server restarts (shutdown flush): its view is written to disk and read back on
    // the next turn, so the follow-up continues the shortened conversation -- the same served prefix, nothing handed
    // back -- instead of arriving cold. Without the disk cache the restart loses the view, and the follow-up starts
    // a view of its own that pages the cold history again.
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", unified_doc(80, {{7, "kiwi"}, {60, "mango"}}) + "Which line mentions KIWI?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "Line 7."}});
    turn2.push_back({{"role", "user"}, {"content", "Which line mentions MANGO?"}});
    const std::string dir = test_tmp_path("luce_test_unified_view_restart").string();
    rm_rf(dir);
    UnifiedOptions disk;
    disk.disk_dir = dir;
    disk.restart_at = 1;
    const auto run = run_unified_session({turn1, turn2}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f, nullptr,
                                         65536, disk);
    TEST_ASSERT_MSG(run.prepared[0].compressed && run.prepared[0].unified_view, run.prepared[0].pflash_stats.dump());
    const auto & stats = run.prepared[1].pflash_stats;
    TEST_ASSERT_MSG(stats.contains("unified") &&
                    stats["unified"].value("disk_view", false), stats.dump());
    TEST_ASSERT(run.prepared[1].compressed && run.prepared[1].unified_view);
    TEST_ASSERT(run.unified["counts"].value("disk_view", 0) == 1);
    // The follow-up's served prompt starts with what turn 1 served, up to its generation prompt.
    const int cut = stats["unified"].value("reused_tokens", -1);
    TEST_ASSERT_MSG(cut > 0 && cut == run.prepared[0].snapshot_cut && run.prepared[1].tokens.size() > (size_t) cut &&
                    std::equal(run.prepared[0].tokens.begin(), run.prepared[0].tokens.begin() + cut,
                               run.prepared[1].tokens.begin()), stats.dump());
    TEST_ASSERT(run.served_text[1].find("Line 60: plain filler text here mango") != std::string::npos);

    // The same without the disk cache: the view is gone after the restart.
    rm_rf(dir);
    UnifiedOptions ram;
    ram.restart_at = 1;
    const auto lost = run_unified_session({turn1, turn2}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f,
                                          nullptr, 65536, ram);
    TEST_ASSERT_MSG(lost.prepared[1].compressed &&
                    !lost.prepared[1].pflash_stats["unified"].value("continued", true),
                    lost.prepared[1].pflash_stats.dump());

    // Populated .pflash-views directory with --disk-prefix-cache off: do not index, read, or write disk views.
    rm_rf(dir);
    const std::string views_dir = dir + "/.pflash-views";
    size_t seeded_files = 0;
    UnifiedOptions off_populated;
    off_populated.disk_dir = dir;
    off_populated.restart_at = 1;
    off_populated.before_restart = [&] (ServerConfig & cfg) {
        for (const auto & entry : std::filesystem::directory_iterator(views_dir)) {
            if (entry.is_regular_file()) ++seeded_files;
        }
        TEST_ASSERT(seeded_files > 0);
        cfg.disk_cache_policy.mode = DiskPrefixCacheMode::Off;
    };
    const auto off_run = run_unified_session({turn1, turn1, turn2}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f,
                                             nullptr, 65536, off_populated);
    TEST_ASSERT_MSG(off_run.unified.value("disk_views", -1) == 0, off_run.unified.dump());
    TEST_ASSERT_MSG(off_run.unified["counts"].value("disk_view", 0) == 0, off_run.unified.dump());
    TEST_ASSERT_MSG(!off_run.prepared[1].pflash_stats["unified"].value("disk_view", false) &&
                    off_run.calls_after[1] == off_run.calls_after[0] + 1,
                    off_run.prepared[1].pflash_stats.dump());
    TEST_ASSERT_MSG(off_run.prepared[2].pflash_stats["unified"].value("continued", false) &&
                    !off_run.prepared[2].pflash_stats["unified"].value("disk_view", false),
                    off_run.prepared[2].pflash_stats.dump());
    TEST_ASSERT(off_run.served_text[2].find("Line 60: plain filler text here mango") != std::string::npos);
    size_t after_files = 0;
    for (const auto & entry : std::filesystem::directory_iterator(views_dir)) {
        if (entry.is_regular_file()) ++after_files;
    }
    TEST_ASSERT(after_files == seeded_files);
    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_unified_one_line_paste_is_paged_inline) {
    // A large paste on one line: inline units at the drafter's candidate starts page it.
    std::string paste;
    for (int i = 0; i < 300; ++i) paste += "word" + std::to_string(i % 10) + " ";
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", paste + "kiwi kiwi " + paste + "\nWhich word is KIWI?"}},
    });
    const auto run = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 16);
    const auto & p1 = run.prepared[0];
    TEST_ASSERT_MSG(p1.compressed, p1.pflash_stats.dump());
    const json & admission = p1.pflash_stats["unified"]["admission"];
    TEST_ASSERT_MSG(admission[0].value("inline_because", "") == "no_lines" &&
                    admission[0].value("units_kind", "") == "inline", admission.dump());
    TEST_ASSERT(run.served_text[0].find("kiwi") != std::string::npos);
    TEST_ASSERT(run.served_text[0].find("Which word is KIWI?") != std::string::npos);

    // A drafter that proposes no cut inside the line leaves no unit: the paste is served whole.
    const auto whole = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score);
    const json & a = whole.prepared[0].pflash_stats["unified"]["admission"];
    TEST_ASSERT_MSG(!whole.prepared[0].compressed && a[0].value("decision", "") == "layout", a.dump());
}

TEST_CASE(ServerUnitFixture, test_unified_reread_never_paged_and_holds_units) {
    const json tools = json::array({{{"type", "function"}, {"function", {{"name", "read_file"}}}}});
    const std::string doc = unified_doc(80, {{7, "kiwi"}, {60, "mango"}});
    json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "Which line mentions KIWI?"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
            unified_tool_call("call_1", "read_file", {{"path", "doc.md"}})})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", doc}},
    });
    // The agent reads the whole file again: a re-read, served verbatim.
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
        unified_tool_call("call_2", "read_file", {{"path", "doc.md"}, {"offset", 1}})})}});
    turn2.push_back({{"role", "tool"}, {"tool_call_id", "call_2"}, {"content", doc}});
    json turn3 = turn2;
    turn3.push_back({{"role", "assistant"}, {"content", "Line 7."}});
    turn3.push_back({{"role", "user"}, {"content", "Which line mentions MANGO?"}});
    const auto run = run_unified_session({turn1, turn2, turn3}, tools, "read_file", 64, unified_fruit_score);
    const json & admission = run.prepared[1].pflash_stats["unified"]["admission"];
    TEST_ASSERT_MSG(admission[0].value("decision", "") == "reread", admission.dump());
    TEST_ASSERT(run.prepared[1].pflash_stats["unified"].value("reread_held_units", 0) > 0);
    TEST_ASSERT(run.calls_after[1] == 1);
    // Everything was re-read: the question finds nothing to recall.
    TEST_ASSERT(run.served_text[2].find("[Earlier in this conversation]") == std::string::npos);
    TEST_ASSERT(run.unified["counts"].value("recall.empty", 0) == 1);
}

TEST_CASE(ServerUnitFixture, test_unified_recall_coverage_bound_worst_case) {
    // A scorer that ranks every unit: questions recall until the whole region is held, then nothing more.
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
    const auto run = run_unified_session(turns, nullptr, nullptr, 64, nullptr);
    const std::string & last = run.served_text.back();
    for (int line = 1; line <= 80; ++line) {
        TEST_ASSERT_MSG(unified_occurrences(last, "Line " + std::to_string(line) + ":") == 1, std::to_string(line));
    }
    // Once everything is back, a question appends nothing: the view grows by the new turn's raw tokens only.
    TEST_ASSERT(run.unified["counts"].value("recall.empty", 0) >= 1);
    const size_t n = run.prepared.size();
    TEST_ASSERT(run.prepared[n - 1].pflash_stats["unified"].value("decision", "") == "continue");
    const int grown = (int) run.prepared[n - 1].tokens.size() - (int) run.prepared[n - 2].tokens.size();
    const int raw_grown = (int) run.ids[n - 1].size() - (int) run.ids[n - 2].size();
    TEST_ASSERT(grown == raw_grown);
    // Cumulative appended by recall never exceeds what paging dropped plus labels and wrappers.
    int recalled = 0;
    for (size_t turn = 1; turn < n; ++turn) {
        const json & recall = run.prepared[turn].pflash_stats["unified"]["recall"];
        if (recall.is_array()) for (const auto & region : recall) recalled = region.value("cumulative_tokens", 0);
    }
    const json & paged = run.prepared[0].pflash_stats["unified"]["admission"][0];
    TEST_ASSERT(recalled > 0);
    TEST_ASSERT(recalled <= paged.value("region_tokens", 0) - paged.value("kept_tokens", 0) + 400);
}

TEST_CASE(ServerUnitFixture, test_unified_recall_off_flag) {
    const std::string doc = unified_doc(80, {{7, "kiwi"}, {60, "mango"}});
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which line mentions KIWI?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "Line 7."}});
    turn2.push_back({{"role", "user"}, {"content", "Which line mentions MANGO?"}});
    const auto run = run_unified_session({turn1, turn2}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.3f, "0");
    TEST_ASSERT(run.calls_after == std::vector<int>({1, 1}));
    TEST_ASSERT(run.served_text[1].find("[Earlier in this conversation]") == std::string::npos);
    TEST_ASSERT(run.prepared[1].pflash_stats["unified"].value("decision", "") == "continue");
}

// Like unified_fruit_score, with filler near zero: the head's mass sits on the line the question asks for.
namespace {
static double unified_sharp_fruit_score(const std::string & segment, const std::string & prompt) {
    double score = 0.01;
    if (prompt.find("KIWI?") != std::string::npos && segment.find("kiwi") != std::string::npos) score += 50.0;
    if (prompt.find("MANGO?") != std::string::npos && segment.find("mango") != std::string::npos) score += 50.0;
    return score;
}
}  // namespace

namespace {
static std::vector<json> unified_fruit_turns(const char * second_question) {
    const std::string doc = unified_doc(80, {{7, "kiwi"}, {60, "mango"}});
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which line mentions KIWI?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "Line 7."}});
    turn2.push_back({{"role", "user"}, {"content", second_question}});
    return {turn1, turn2};
}
}  // namespace

TEST_CASE(ServerUnitFixture, test_unified_pages_a_document_sent_before_its_question) {
    // The documents arrive as their own user message and the question as the next one: both are the newest turn,
    // so the documents are paged exactly as when they share one message with the question.
    const std::string doc = unified_doc(80, {{7, "kiwi"}, {60, "mango"}});
    const json turn1 = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc}},
        {{"role", "user"}, {"content", "Which line mentions KIWI?"}},
    });
    json turn2 = turn1;
    turn2.push_back({{"role", "assistant"}, {"content", "Line 7."}});
    turn2.push_back({{"role", "user"}, {"content", "Which line mentions MANGO?"}});
    const auto run = run_unified_session({turn1, turn2}, nullptr, nullptr, 64, unified_sharp_fruit_score);
    const json & u0 = run.prepared[0].pflash_stats["unified"];
    TEST_ASSERT_MSG(u0.value("decision", "") == "region", u0.dump());
    const json & adm = u0["admission"];
    TEST_ASSERT_MSG(adm.size() == 2, adm.dump());
    TEST_ASSERT(adm[0].value("message", 0) == 1 && adm[0].value("decision", "") == "region");
    TEST_ASSERT(adm[1].value("message", 0) == 2 && adm[1].value("decision", "") != "region");
    TEST_ASSERT(run.prepared[0].tokens.size() < run.ids[0].size());
    // The question is served verbatim, after the paged documents.
    const std::string & s0 = run.served_text[0];
    TEST_ASSERT(s0.find("Which line mentions KIWI?") != std::string::npos);
    TEST_ASSERT(s0.find("Line 7: plain filler text here kiwi\n") != std::string::npos);
    TEST_ASSERT(s0.find("Line 60: plain filler text here mango\n") == std::string::npos);
    // The next question continues the view and recalls the dropped mango line; the served prefix is untouched (I1).
    const json & u1 = run.prepared[1].pflash_stats["unified"];
    TEST_ASSERT_MSG(u1.value("decision", "") == "recall", u1.dump());
    TEST_ASSERT(run.served_text[1].find("Line 60: plain filler text here mango\n") != std::string::npos);
    const int vg1 = run.prepared[0].snapshot_cut;
    TEST_ASSERT(std::equal(run.prepared[0].tokens.begin(), run.prepared[0].tokens.begin() + vg1,
                           run.prepared[1].tokens.begin()));
    // Same paging as the one-message layout (where the question line is one more unit of the region): the same
    // document lines are kept.
    const auto one = run_unified_session(unified_fruit_turns("Which line mentions MANGO?"), nullptr, nullptr, 64,
                                         unified_sharp_fruit_score);
    const json & k_split = adm[0];
    const json & k_one = one.prepared[0].pflash_stats["unified"]["admission"][0];
    TEST_ASSERT_MSG(k_split.value("units", -1) + 1 == k_one.value("units", -2) &&
                    k_split.value("kept_units", -1) == k_one.value("kept_units", -2) &&
                    k_split.value("kept_tokens", -1) == k_one.value("kept_tokens", -2), k_split.dump() + k_one.dump());
}

TEST_CASE(ServerUnitFixture, test_unified_recall_gate_takes_only_what_the_question_needs) {
    UnifiedOptions gate;
    gate.recall_gate = "0.05";
    const auto turns = unified_fruit_turns("Which line mentions MANGO?");
    const auto run = run_unified_session(turns, nullptr, nullptr, 64, unified_sharp_fruit_score, 0, 0.3f, nullptr,
                                         65536, gate);
    const auto ungated = run_unified_session(turns, nullptr, nullptr, 64, unified_sharp_fruit_score);
    // Turn 1 is paging only: the gate changes nothing there.
    TEST_ASSERT(run.prepared[0].tokens == ungated.prepared[0].tokens);
    const json & u = run.prepared[1].pflash_stats["unified"];
    TEST_ASSERT_MSG(u.value("decision", "") == "recall", u.dump());
    TEST_ASSERT(u["recall_gate"].value("decision", "") == "admitted");
    // The mock scores against the whole prompt: the history's KIWI? lifts the held kiwi line as much as MANGO?
    // lifts the dropped mango line, so the deficit starts near one half and one unit covers it.
    const double before = u["recall_gate"].value("deficit_before", 0.0);
    TEST_ASSERT_MSG(before > 0.4 && before < 0.6, u["recall_gate"].dump());
    TEST_ASSERT(u["recall_gate"].value("deficit_after", 1.0) < 0.05);
    // Nothing was trimmed at rendering: the served deficit is the planned one.
    TEST_ASSERT(u["recall_gate"].value("trimmed_units", -1) == 0);
    TEST_ASSERT(std::fabs(u["recall_gate"].value("deficit_after", 1.0) - u["recall_gate"].value("deficit_planned", 0.0)) <
                1e-12);
    // The mango line comes back; the ungated fill also brings back filler, the gate does not.
    const std::string & s = run.served_text[1];
    TEST_ASSERT(s.find("Line 60: plain filler text here mango\n") != std::string::npos);
    const json & recall = u["recall"];
    const json & full = ungated.prepared[1].pflash_stats["unified"]["recall"];
    TEST_ASSERT(recall.is_array() && full.is_array());
    TEST_ASSERT(recall[0].value("units", 0) == 1);
    TEST_ASSERT_MSG(full[0].value("units", 0) > 1, full.dump());
    TEST_ASSERT(run.prepared[1].tokens.size() < ungated.prepared[1].tokens.size());
    // The served prefix is untouched (I1).
    const int vg1 = run.prepared[0].snapshot_cut;
    TEST_ASSERT(std::equal(run.prepared[0].tokens.begin(), run.prepared[0].tokens.begin() + vg1,
                           run.prepared[1].tokens.begin()));
    TEST_ASSERT(run.unified["counts"].value("recall.gate_admitted", 0) == 1);
    TEST_ASSERT(run.unified.value("recall_gate", 0.0) == 0.05);
}

TEST_CASE(ServerUnitFixture, test_unified_recall_gate_appends_nothing_when_the_view_answers) {
    UnifiedOptions gate;
    gate.recall_gate = "0.05";
    // The second question asks for the kiwi line again: it is held (kept at paging).
    const auto run = run_unified_session(unified_fruit_turns("Which line mentions KIWI? Once more."), nullptr,
                                         nullptr, 64, unified_sharp_fruit_score, 0, 0.3f, nullptr, 65536, gate);
    const json & u = run.prepared[1].pflash_stats["unified"];
    TEST_ASSERT_MSG(u.value("decision", "") == "continue", u.dump());
    TEST_ASSERT(u["recall_gate"].value("decision", "") == "present");
    TEST_ASSERT(u["recall_gate"].value("deficit_before", 1.0) < 0.05);
    TEST_ASSERT(run.served_text[1].find("[Earlier in this conversation]") == std::string::npos);
    // The view grows by the new turn's raw tokens only.
    const int grown = (int) run.prepared[1].tokens.size() - (int) run.prepared[0].tokens.size();
    TEST_ASSERT(grown == (int) run.ids[1].size() - (int) run.ids[0].size());
    TEST_ASSERT(run.calls_after == std::vector<int>({1, 2}));
    TEST_ASSERT(run.unified["counts"].value("recall.gate_present", 0) == 1);
}

TEST_CASE(ServerUnitFixture, test_unified_recall_gate_fails_closed_on_a_non_finite_lift) {
    // One history candidate scores NaN at the second question (finite at paging): the deficit cannot be computed,
    // so nothing is appended -- never a gate decision over a silently smaller mass.
    const auto score = [] (const std::string & segment, const std::string & prompt) {
        if (prompt.find("MANGO?") != std::string::npos && segment.find("Line 30:") != std::string::npos) return (double) NAN;
        return unified_sharp_fruit_score(segment, prompt);
    };
    UnifiedOptions gate;
    gate.recall_gate = "0.05";
    const auto run = run_unified_session(unified_fruit_turns("Which line mentions MANGO?"), nullptr, nullptr, 64,
                                         score, 0, 0.3f, nullptr, 65536, gate);
    const json & u = run.prepared[1].pflash_stats["unified"];
    TEST_ASSERT_MSG(u.value("decision", "") == "continue", u.dump());
    TEST_ASSERT(u["recall_gate"].value("decision", "") == "unscorable");
    TEST_ASSERT(run.served_text[1].find("[Earlier in this conversation]") == std::string::npos);
    TEST_ASSERT(run.unified["counts"].value("recall.unscorable", 0) == 1);
}

TEST_CASE(ServerUnitFixture, test_unified_recall_gate_leaves_newly_dropped_content_out_of_the_context) {
    // The second question arrives with a new document that has a mango mark on every other line: paging keeps some
    // of them and drops the rest. That dropped mass is neither present nor recallable, so the gate's S excludes it
    // and the old region's missing mango line is measured against what the view could hold.
    std::map<int, std::string> marks;
    for (int i = 2; i <= 80; i += 2) marks[i] = "mango";
    const std::string fresh_doc = unified_doc(80, marks, "Row ");
    const auto turns = unified_fruit_turns((fresh_doc + "Which line mentions MANGO?").c_str());
    UnifiedOptions gate;
    gate.recall_gate = "0.01";
    const auto run = run_unified_session(turns, nullptr, nullptr, 64, unified_sharp_fruit_score, 0, 0.3f, nullptr,
                                         65536, gate);
    const json & u = run.prepared[1].pflash_stats["unified"];
    TEST_ASSERT_MSG(u.value("decision", "") == "region_recall", u.dump());
    const json & g = u["recall_gate"];
    const double dropped = g.value("new_dropped_mass", 0.0);
    TEST_ASSERT_MSG(dropped > 0.0, g.dump());
    TEST_ASSERT_MSG(g.value("context_mass", 0.0) > 0.0, g.dump());
    TEST_ASSERT_MSG(g.value("deficit_before", 0.0) >= 0.01, g.dump());
    TEST_ASSERT_MSG(g.value("deficit_after", 1.0) < g.value("deficit_before", 0.0), g.dump());
    // The old region's mango line comes back at the start of the question.
    TEST_ASSERT(g.value("decision", "") == "admitted");
    TEST_ASSERT(run.served_text[1].find("Line 60: plain filler text here mango\n") != std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_unified_recall_gate_skips_the_drafter_once_everything_is_held) {
    // A flat scorer: the deficit stays above a tiny theta, so questions recall to the cap until the region is
    // complete; after that a question runs no drafter pass at all.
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
    UnifiedOptions gate;
    gate.recall_gate = "0.000001";
    const auto run = run_unified_session(turns, nullptr, nullptr, 64, nullptr, 0, 0.3f, nullptr, 65536, gate);
    const size_t n = run.prepared.size();
    for (int line = 1; line <= 80; ++line) {
        TEST_ASSERT_MSG(unified_occurrences(run.served_text.back(), "Line " + std::to_string(line) + ":") == 1,
                        std::to_string(line));
    }
    TEST_ASSERT(run.unified["counts"].value("recall.complete", 0) >= 1);
    TEST_ASSERT(run.calls_after[n - 1] == run.calls_after[n - 2]);
    const json & last = run.prepared[n - 1].pflash_stats["unified"];
    TEST_ASSERT_MSG(last.value("decision", "") == "continue", last.dump());
    TEST_ASSERT(last["recall_gate"].value("decision", "") == "complete");
}

TEST_CASE(ServerUnitFixture, test_unified_recall_gate_flags_fail_startup_on_bad_values) {
    const std::string path = write_pflash_bpe_tokenizer_fixture({"a"}, "abc");
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    ServerConfig config;
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    config.pflash = true;
    const auto refused = [&] (const char * gate, const char * recall) {
        luce_test::ScopedEnvVar g{"PFLASH_RECALL_GATE", gate};
        luce_test::ScopedEnvVar r{"PFLASH_RECALL", recall};
        LuceEngine engine(std::make_unique<MockBackend>());
        try {
            HttpServer server(engine, tokenizer, config);
        } catch (const std::runtime_error &) {
            return true;
        }
        return false;
    };
    TEST_ASSERT(refused("0", nullptr));
    TEST_ASSERT(refused("1", nullptr));
    TEST_ASSERT(refused("1.5", nullptr));
    TEST_ASSERT(refused("0.1x", nullptr));
    TEST_ASSERT(refused("nan", nullptr));
    TEST_ASSERT(refused("Off", nullptr));
    TEST_ASSERT(refused("0.1", "0"));
    TEST_ASSERT(!refused("0.1", nullptr));
    TEST_ASSERT(!refused("off", nullptr));
    TEST_ASSERT(!refused("off", "0"));
    TEST_ASSERT(!refused(nullptr, "0"));
    TEST_ASSERT(!refused(nullptr, nullptr));
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_unified_defaults_gate_and_every_tool) {
    // The unified view's defaults: recall is gated at theta 0.075 and every tool's output may be paged. "off" and
    // an empty tool list opt out; PFLASH_RECALL=0 leaves no gate.
    const std::string path = write_pflash_bpe_tokenizer_fixture({"a"}, "abc");
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    ServerConfig config;
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    config.pflash = true;
    const auto settings = [&] (const char * gate, const char * tools, const char * recall) {
        luce_test::ScopedEnvVar g{"PFLASH_RECALL_GATE", gate};
        luce_test::ScopedEnvVar t{"PFLASH_REGION_TOOLS", tools};
        luce_test::ScopedEnvVar r{"PFLASH_RECALL", recall};
        LuceEngine engine(std::make_unique<MockBackend>());
        HttpServer server(engine, tokenizer, config);
        return HttpServerTestAccess::pflash_unified(server);
    };
    const json defaults = settings(nullptr, nullptr, nullptr);
    TEST_ASSERT_MSG(defaults.value("region_tools", "") == "*", defaults.dump());
    TEST_ASSERT(std::fabs(defaults["recall_gate"].get<double>() - 0.075) < 1e-12);
    const json opted_out = settings("off", "", nullptr);
    TEST_ASSERT_MSG(opted_out.value("region_tools", "x").empty(), opted_out.dump());
    TEST_ASSERT(opted_out["recall_gate"].is_null());
    const json listed = settings("0.2", "read_file,grep", nullptr);
    TEST_ASSERT(std::fabs(listed["recall_gate"].get<double>() - 0.2) < 1e-12);
    TEST_ASSERT(settings(nullptr, nullptr, "0")["recall_gate"].is_null());
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_unified_adaptive_keep_scales_cap_and_bypasses_diffuse) {
    const std::string doc = unified_doc(80, {{7, "kiwi"}, {60, "mango"}});
    const json turn = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", doc + "Which line mentions KIWI?"}},
    });
    // 1. Adaptive scaling: configured static keep_ratio is 0.20, but adaptive signal widens it to 0.50.
    UnifiedOptions wide;
    wide.adaptive_keep = true;
    wide.adaptive_valid = true;
    wide.adaptive_eff = 0.48f;
    wide.adaptive_ratio = 0.50f;
    const auto fixed = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.20f);
    const auto adapted = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.20f,
                                             nullptr, 65536, wide);
    TEST_ASSERT(fixed.prepared[0].compressed && adapted.prepared[0].compressed);
    const int fixed_cap = fixed.prepared[0].pflash_stats["unified"]["admission"][0].value("cap", 0);
    const int adapted_cap = adapted.prepared[0].pflash_stats["unified"]["admission"][0].value("cap", 0);
    TEST_ASSERT_MSG(adapted_cap > fixed_cap * 2,
                    "fixed_cap=" + std::to_string(fixed_cap) + " adapted_cap=" + std::to_string(adapted_cap));
    TEST_ASSERT(adapted.prepared[0].tokens.size() > fixed.prepared[0].tokens.size());

    // 2. Full-prefill bypass: diffuse prompt (eff >= 0.58) serves raw prompt verbatim (lossless).
    UnifiedOptions bypass;
    bypass.adaptive_keep = true;
    bypass.adaptive_valid = true;
    bypass.adaptive_eff = 0.65f;
    bypass.adaptive_ratio = 1.0f;
    bypass.adaptive_full_bypass = true;
    const auto full = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.20f,
                                          nullptr, 65536, bypass);
    TEST_ASSERT_MSG(!full.prepared[0].compressed, full.prepared[0].pflash_stats.dump());
    TEST_ASSERT(full.prepared[0].tokens == full.ids[0]);
    TEST_ASSERT(full.served_text[0].find("Line 60: plain filler text here mango\n") != std::string::npos);
    TEST_ASSERT(full.served_text[0].find("not shown") == std::string::npos);
    TEST_ASSERT_MSG(full.prepared[0].pflash_stats.contains("adaptive") &&
                    full.prepared[0].pflash_stats["adaptive"].value("bypass_full", false) == true &&
                    full.prepared[0].pflash_stats["adaptive"].value("bypass_new_regions", false) == true &&
                    std::fabs(full.prepared[0].pflash_stats["adaptive"].value("widen_ratio", 0.0) - 1.0) < 1e-6,
                    full.prepared[0].pflash_stats.dump());

    // 3. The same diffuse prompt when the raw prompt does not fit the context: paged at the bypass share instead.
    const auto tight = run_unified_session({turn}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.20f,
                                           nullptr, (int) full.ids[0].size(), bypass);
    TEST_ASSERT_MSG(tight.prepared[0].compressed, tight.prepared[0].pflash_stats.dump());
    const int tight_cap = tight.prepared[0].pflash_stats["unified"]["admission"][0].value("cap", 0);
    TEST_ASSERT_MSG(tight_cap > fixed_cap * 2,
                    "fixed_cap=" + std::to_string(fixed_cap) + " tight_cap=" + std::to_string(tight_cap));

    // 4. Continuing view: turn 1 is paged, turn 2 triggers adaptive bypass on a second long user message.
    //    The earlier paged history stays compressed while the new turn is served verbatim; telemetry
    //    reports bypass_new_regions=true and bypass_full=false (since served != raw).
    const std::string doc2 = unified_doc(80, {{42, "mango"}}, "Second ");
    json turn2 = turn;
    turn2.push_back({{"role", "assistant"}, {"content", "Line 7 mentions kiwi."}});
    turn2.push_back({{"role", "user"}, {"content", doc2 + "Summarize everything in the second block."}});
    UnifiedOptions cont;
    cont.adaptive_keep = true;
    cont.adaptive_valid = true;
    cont.adaptive_eff = 0.65f;
    cont.adaptive_ratio = 1.0f;
    cont.turn_adaptive_full_bypass = {false, true};
    const auto cont_run = run_unified_session({turn, turn2}, nullptr, nullptr, 64, unified_fruit_score, 0, 0.20f,
                                              nullptr, 65536, cont);
    TEST_ASSERT(cont_run.prepared[0].compressed);
    TEST_ASSERT_MSG(cont_run.prepared[1].compressed, cont_run.prepared[1].pflash_stats.dump());
    TEST_ASSERT(cont_run.served_text[1].find("Second 42: plain filler text here mango\n") != std::string::npos);
    TEST_ASSERT_MSG(cont_run.prepared[1].pflash_stats.contains("adaptive") &&
                    cont_run.prepared[1].pflash_stats["adaptive"].value("bypass_new_regions", false) == true &&
                    cont_run.prepared[1].pflash_stats["adaptive"].value("bypass_full", true) == false,
                    cont_run.prepared[1].pflash_stats.dump());
}

TEST_CASE(ServerUnitFixture, test_unified_invalid_region_tools_fails_startup) {
    const std::string path = write_pflash_bpe_tokenizer_fixture({"a"}, "abc");
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    ServerConfig config;
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    config.pflash = true;
    {
        luce_test::ScopedEnvVar tools{"PFLASH_REGION_TOOLS", "read_file,,grep"};
        LuceEngine engine(std::make_unique<MockBackend>());
        bool threw = false;
        try {
            HttpServer server(engine, tokenizer, config);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }
    unlink(path.c_str());
}

// Unit tests for server components (shard 8/8) — no GPU, no model files required.
#include "test_server_unit_common.hpp"
#include "common/zero_entropy_spec.h"
#ifdef LUCE_HAVE_GPU_SAMPLER
#include "common/geometric_sampler_cuda.h"
#include "ggml-cuda.h"
#endif

TEST_CASE(ServerUnitFixture, test_vision_text_head_prefix_bound) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend = std::make_unique<DiskPayloadBackend>();
    DiskPayloadBackend & raw_backend = *backend;
    PrefixSnapshotEngine batch_engine;

    LuceEngine engine(std::move(backend));
    ServerConfig cfg;
    cfg.concurrent_prefix_cache = true;
    HttpServer server(engine, tokenizer, cfg);
    BackendCheckpoints checkpoints(raw_backend);
    EngineCheckpoints engine_checkpoints(batch_engine, checkpoints);
    KvCache & kv = SchedulerTestHarness::kv_cache(server);
    kv.attach_engine(engine_checkpoints);

    // Seed an existing prompt checkpoint in slot 0 (length 300).
    std::vector<int32_t> prompt(300, 10);
    prompt.front() = 1;
    prompt.back() = 3;
    raw_backend.slots[0] = DiskPayloadBackend::make(300);
    PrefixCache & pc = SchedulerTestHarness::prefix_cache(server);
    pc.confirm_inline_snap(0, 300, prompt, /*protect=*/false, 4800);

    // Seed a matching checkpoint beyond the first image boundary.
    std::vector<int32_t> full_tokens = prompt;
    for (int i = 0; i < 400; ++i) full_tokens.push_back(20 + (i % 50));

    raw_backend.slots[1] = DiskPayloadBackend::make(700);
    pc.confirm_inline_snap(1, 700, full_tokens, false, 11200);

    // Vision text-head prefix caching V1: plans_text_head & max_prefix_tokens
    // cap both lookup and capture at first_image_begin (never aliasing post-image pixels).
    {
        TEST_ASSERT(!kv.plans(true));
        TEST_ASSERT(!kv.plans_text_head(0));
        TEST_ASSERT(!kv.plans_text_head(-1));
        TEST_ASSERT(kv.plans_text_head(300));

        // Prompt matches cached 700-tok checkpoint, but an image starts at token 350:
        // capped plan must restore slot 0 (300 <= 350), NEVER post-image slot 700!
        std::vector<int32_t> vis_prompt = full_tokens;
        vis_prompt.push_back(88);
        const std::vector<int> vis_bounds = {300, 320, 700};
        KvPlanQuery q;
        q.prompt = &vis_prompt;
        q.precomputed_boundaries = &vis_bounds;
        q.max_prefix_tokens = 350;
        KvPlan vp;
        TEST_ASSERT(kv.plan(q, vp) == KvCache::PlanStatus::ready);
        TEST_ASSERT(vp.plan.restore.valid());
        TEST_ASSERT(vp.plan.restore.tokens == 300);
        TEST_ASSERT(vp.plan.capture.valid());
        TEST_ASSERT(vp.plan.capture.checkpoint.tokens == 320);
        vp.capture.cancel();

        // Forced cut beyond max_prefix_tokens is ignored; cap=250 finds neither 300 nor 700.
        KvPlanQuery q2;
        q2.prompt = &vis_prompt;
        q2.precomputed_boundaries = &vis_bounds;
        q2.forced_cut = 700;
        q2.max_prefix_tokens = 250;
        KvPlan vp2;
        TEST_ASSERT(kv.plan(q2, vp2) == KvCache::PlanStatus::ready);
        TEST_ASSERT(!vp2.plan.restore.valid());
        TEST_ASSERT(!vp2.plan.capture.valid());
    }

    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_image_prefix_key_cache_isolation_and_no_pin) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_image_prefix_key_cache").string();
    rm_rf(dir);

    auto backend = std::make_unique<DiskPayloadBackend>();
    DiskPayloadBackend & raw_backend = *backend;
    PrefixSnapshotEngine batch_engine;
    batch_engine.image_prefix_keys = true;
    TEST_ASSERT(batch_engine.supports_image_prefix_keys());

    LuceEngine engine(std::move(backend));
    ServerConfig cfg;
    cfg.concurrent_prefix_cache = true;
    cfg.disk_cache_dir = dir;
    cfg.disk_cache_min_tokens = 1;
    cfg.prefix_cache_cap = 8;
    cfg.prefix_cache_max_bytes = 0;
    HttpServer server(engine, tokenizer, cfg);
    BackendCheckpoints checkpoints(raw_backend);
    EngineCheckpoints engine_checkpoints(batch_engine, checkpoints);
    KvCache & kv = SchedulerTestHarness::kv_cache(server);
    kv.attach_engine(engine_checkpoints);
    PrefixCache & pc = SchedulerTestHarness::prefix_cache(server);

    // Shared text head (ends with the user marker, token 3: a boundary).
    std::vector<int32_t> head(120, 10);
    head.front() = 1;
    head.back() = 3;
    // Image keys end with the assistant marker (token 4: a boundary at the
    // cut), so consider_pin reaches the synthetic-ID check on them.
    std::vector<int32_t> key_a = head;
    for (int i = 0; i < 8; ++i) key_a.push_back(-1001 - i);
    key_a.push_back(42);
    key_a.push_back(43);
    key_a.push_back(4);
    std::vector<int32_t> key_b = head;
    for (int i = 0; i < 8; ++i) key_b.push_back(-2001 - i);
    key_b.push_back(42);
    key_b.push_back(43);
    key_b.push_back(4);
    // Pure-text control: identical shape, no negative IDs.
    std::vector<int32_t> text_key = head;
    text_key.push_back(42);
    text_key.push_back(43);
    text_key.push_back(4);

    // Seed protected entries from a longer capturing prompt, so each entry
    // has capture_len past its cut and a disk key: the setup consider_pin
    // needs before the synthetic-ID check can matter.
    auto seed = [&](int slot, const std::vector<int32_t> & key) {
        std::vector<int32_t> full = key;
        full.push_back(20);
        full.push_back(4);
        raw_backend.slots[slot] = DiskPayloadBackend::make((int)key.size());
        pc.confirm_inline_snap(slot, (int)key.size(), full, /*protect=*/true,
                               (int)key.size() * 16);
        pc.set_disk_key(slot, (int)key.size());
    };
    seed(0, head);
    seed(1, key_a);
    seed(2, text_key);

    // 1) Follow-up turn for image A gets full post-image hit.
    std::vector<int32_t> next_a = key_a;
    next_a.push_back(99);
    TEST_ASSERT(pc.fast_cached_prefix_len(next_a) == (int)key_a.size());

    // 2) Same-length prompt with image B ONLY matches the shared text head.
    std::vector<int32_t> next_b = key_b;
    next_b.push_back(99);
    TEST_ASSERT(pc.fast_cached_prefix_len(next_b) == (int)head.size());

    // 3) Synthetic negative-ID entries are RAM-only and never pinned. Plan
    // the real restore, then report it through kv.restored() (consider_pin),
    // for the synthetic entry and for the pure-text control.
    auto restore_and_pin = [&](const std::vector<int32_t> & prompt, int expected_slot) {
        KvPlanQuery q;
        q.prompt = &prompt;
        q.request_id = "image-key-test";
        KvPlan plan;
        TEST_ASSERT(kv.plan(q, plan) == KvCache::PlanStatus::ready);
        TEST_ASSERT(plan.restore_slot == expected_slot);
        TEST_ASSERT(plan.plan.restore.valid());
        PrefixStoreAdmission adm;
        adm.restored = plan.plan.restore;
        kv.restored(plan, adm, prompt, "test-client");
        plan.capture.cancel();
    };
    restore_and_pin(next_a, 1);
    TEST_ASSERT(!pc.pinned(1));
    std::vector<int32_t> next_text = text_key;
    next_text.push_back(99);
    restore_and_pin(next_text, 2);
    TEST_ASSERT(pc.pinned(2));

    rm_rf(dir);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_concurrent_post_decode_prefix_capture_and_fallback) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend = std::make_unique<DiskPayloadBackend>();
    DiskPayloadBackend & raw_backend = *backend;
    PrefixSnapshotEngine batch_engine;

    LuceEngine engine(std::move(backend));
    ServerConfig cfg;
    cfg.concurrent_prefix_cache = true;
    HttpServer server(engine, tokenizer, cfg);
    BackendCheckpoints checkpoints(raw_backend);
    EngineCheckpoints engine_checkpoints(batch_engine, checkpoints);
    KvCache & kv = SchedulerTestHarness::kv_cache(server);
    kv.attach_engine(engine_checkpoints);

    // Seed an existing prompt checkpoint in slot 0 (length 300).
    std::vector<int32_t> prompt(300, 10);
    prompt.front() = 1;
    prompt.back() = 3;
    raw_backend.slots[0] = DiskPayloadBackend::make(300);
    PrefixCache & pc = SchedulerTestHarness::prefix_cache(server);
    pc.confirm_inline_snap(0, 300, prompt, /*protect=*/false, 4800);

    // Simulate 400 generated tokens committed at retire() (total 700 tokens).
    std::vector<int32_t> full_tokens = prompt;
    for (int i = 0; i < 400; ++i) full_tokens.push_back(20 + (i % 50));

    auto post = kv.plan_post_decode_capture(full_tokens, (int)prompt.size(), /*keep_slot=*/0);
    TEST_ASSERT(post.active());
    const int post_slot = EngineCheckpoints::of(post.ticket().checkpoint).cache_slot();
    TEST_ASSERT(post_slot != 0);
    TEST_ASSERT(post.ticket().checkpoint.tokens == 700);

    raw_backend.slots[post_slot] = DiskPayloadBackend::make(700);
    PrefixStoreEvent ev;
    ev.ticket = post.ticket();
    ev.status = PrefixStoreEvent::Status::saved;
    ev.bytes = 11200;
    kv.captured(post, ev, full_tokens, DiskPrefixCacheMode::Off, {}, /*trim=*/false);

    // 1) Interleaved-thinking next turn echoing prompt + generated hits full 700!
    std::vector<int32_t> interleaved_next = full_tokens;
    interleaved_next.push_back(99);
    TEST_ASSERT(pc.fast_cached_prefix_len(interleaved_next) == 700);

    // 2) Non-interleaved next turn that stripped <think> STILL falls back to slot 0 (300)!
    std::vector<int32_t> stripped_next = prompt;
    stripped_next.push_back(777);
    TEST_ASSERT(pc.fast_cached_prefix_len(stripped_next) == 300);

    // 3) P1 #10 regression: post-decode reservation with trim=false must NOT credit
    // retained strict-prefix ancestors against max_resident_bytes.
    {
        PrefixCache bounded(4, tokenizer, 14000);
        bounded.set_prunes_superseded(true);
        std::vector<int32_t> anc(200, 10);
        anc.front() = 1;
        bounded.confirm_inline_snap(1, 200, anc, /*protect=*/false, 3200);
        bounded.confirm_inline_snap(0, 300, prompt, /*protect=*/false, 4800);
        // Total resident = 8000. Adding a 700-tok post-decode capture (8000 B) cannot
        // fit alongside both slot 0 (4800) and slot 1 (3200) since 8000+8000=16000>14000.
        // Without credit_superseded=false, slot 1 (3200 B) would be wrongly credited
        // as reclaimed even though trim=false keeps it, pushing total to 16000 > 14000!
        const std::vector<int> bounds = {700};
        auto res = bounded.reserve_inline_snap(
            full_tokens, 300, /*prefer_tools_boundary=*/false, /*forced_cut=*/700,
            /*restore_source_slot=*/0, [](int) -> size_t { return 8000; },
            /*reachable_from=*/0, /*restore_point_spacing=*/0,
            /*forced_cut_learned=*/false, /*restore_kv_slot=*/0, &bounds,
            /*credit_superseded=*/false);
        if (res.active()) {
            res.commit(full_tokens, 8000);
            TEST_ASSERT(bounded.resident_bytes() <= bounded.max_resident_bytes());
        }
    }

    // 4) P2 #1 regression: a state-only backup must NOT select a sparse (!dense_kv)
    // descendant as its dense KV source.
    {
        PrefixCache sparse_pc(4, tokenizer, 0);
        std::vector<int32_t> anc(200, 10);
        anc.front() = 1;
        sparse_pc.confirm_inline_snap(0, 200, anc, /*protect=*/false, 3200);
        sparse_pc.mark_state_only(0, 256);
        sparse_pc.confirm_inline_snap(1, 700, full_tokens, /*protect=*/false, 11200);
        sparse_pc.set_dense_kv(1, false);
        TEST_ASSERT(sparse_pc.kv_source_slot(0) == -1);
        // Once a dense descendant exists, slot 0 selects that dense slot (2), not sparse slot 1.
        sparse_pc.confirm_inline_snap(2, 300, prompt, /*protect=*/false, 4800);
        sparse_pc.set_dense_kv(2, true);
        TEST_ASSERT(sparse_pc.kv_source_slot(0) == 2);
        // Orphan cleanup drops state-only backup whose ONLY descendant is sparse!
        PrefixCache orphan_pc(4, tokenizer, 0);
        orphan_pc.set_state_backup_bytes(256);
        orphan_pc.confirm_inline_snap(0, 200, anc, /*protect=*/false, 3200);
        orphan_pc.mark_state_only(0, 256);
        orphan_pc.confirm_inline_snap(1, 700, full_tokens, /*protect=*/false, 11200);
        orphan_pc.set_dense_kv(1, false);
        const auto dropped = orphan_pc.take_orphaned_state_backups();
        TEST_ASSERT(dropped.size() == 1 && dropped[0] == 0);
        // Pruning behind a sparse newest checkpoint must NOT demote dense ancestors to state-only.
        PrefixCache prune_pc(4, tokenizer, 0);
        prune_pc.set_state_backup_bytes(256);
        prune_pc.confirm_inline_snap(0, 200, anc, /*protect=*/false, 3200);
        prune_pc.confirm_inline_snap(1, 300, prompt, /*protect=*/false, 4800);
        prune_pc.confirm_inline_snap(2, 700, full_tokens, /*protect=*/false, 11200);
        prune_pc.set_dense_kv(2, false);
        std::vector<int> keep_state;
        (void)prune_pc.prune_superseded_ancestors(2, nullptr, &keep_state);
        TEST_ASSERT(keep_state.empty());
    }

    // 5) ThinkingBudget::remaining_before_forced_close() bounds committed tokens
    // so loop closing is never delayed inside a TF-Rewind preamble burst.
    {
        luce::common::BudgetHook hook;
        hook.close_token_ids = {99};
        hook.marker_token_ids = {99};
        hook.hard_limit_remaining = 10;
        hook.loop_span = 4;
        hook.loop_repeats = 2;
        luce::common::ThinkingBudget tb(hook, 1000);
        // First 4 tokens cannot trigger loop_repeats=2; 5th token can.
        TEST_ASSERT(tb.remaining_before_forced_close() == 4);
        for (int i = 0; i < 4; ++i) {
            auto d = tb.apply(42);
            TEST_ASSERT(!d.cut && !tb.looping());
        }
        // After 4 tokens, one window has count=1, so the very next token can loop.
        TEST_ASSERT(tb.remaining_before_forced_close() == 0);
        auto d5 = tb.apply(42);
        TEST_ASSERT(!d5.cut && tb.looping());
        TEST_ASSERT(tb.remaining_before_forced_close() == 0);
    }

    // 6) Deferred 1-token ArmedAtR prefill must emit a valid `advanced` PrefillOutput
    // matching validate_step_result()'s one-output-per-selected-slice contract.
    {
        BatchEngine::StepPlan plan;
        plan.prefills.push_back({0, 1});
        plan.prefills.push_back({1, 1});
        BatchEngine::StepResult res;
        BatchEngine::PrefillOutput out0;
        out0.slot = 0;
        out0.status = BatchEngine::PrefillOutput::Status::completed;
        out0.token = 7;
        BatchEngine::PrefillOutput out1;
        out1.slot = 1;
        out1.status = BatchEngine::PrefillOutput::Status::advanced;
        out1.token = -1;
        res.prefills.push_back(out0);
        res.prefills.push_back(out1);
        TEST_ASSERT(validate_step_result(plan, res, /*slot_count=*/2).empty());
        // Omitting the deferred slot must be rejected by validate_step_result().
        res.prefills.pop_back();
        TEST_ASSERT(!validate_step_result(plan, res, /*slot_count=*/2).empty());

        // P0-B contract: an isolated per-slot prefill failure alongside a live
        // decode lane is a valid StepResult (must not abort unrelated live slots).
        BatchEngine::StepPlan mixed_plan;
        mixed_plan.decode.push_back({0, 11});
        mixed_plan.prefills.push_back({1, 64});
        BatchEngine::StepResult mixed_res;
        BatchEngine::DecodeOutput dec0;
        dec0.slot = 0;
        dec0.token = 12;
        mixed_res.decode.push_back(dec0);
        BatchEngine::PrefillOutput fail1;
        fail1.slot = 1;
        fail1.status = BatchEngine::PrefillOutput::Status::failed;
        fail1.error = "kvflash host RAM archive budget exhausted";
        mixed_res.prefills.push_back(fail1);
        TEST_ASSERT(validate_step_result(mixed_plan, mixed_res, /*slot_count=*/2).empty());
    }

    unlink(path.c_str());
}

#if !defined(_WIN32)
TEST_CASE(ServerUnitFixture, test_non_streaming_disconnect_cancels_but_half_close_survives) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    LuceEngine engine(std::make_unique<DiskPayloadBackend>());
    ServerConfig cfg;
    cfg.prefix_cache_cap = 0;
    HttpServer server(engine, tokenizer, cfg);

    auto make_req = []() {
        ParsedRequest req;
        req.stream = false;
        req.format = ApiFormat::OPENAI_CHAT;
        req.response_id = "chatcmpl-disconnect-test";
        req.model = "test-model";
        req.prompt_tokens = {1, 2, 3};
        req.max_output = 4;
        return req;
    };

    // Case 1: peer starts Connected, then closes mid-flight -> client_disconnected
    // becomes true promptly so non-streaming requests do not leak zombie slots.
    {
        int sp[2];
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        std::thread waiter([&]() {
            (void)HttpServerTestAccess::enqueue_request_and_wait(server, sp[0], make_req());
        });
        ServerJob * job = HttpServerTestAccess::dequeue(server);
        TEST_ASSERT(job != nullptr);
        TEST_ASSERT(!job->client_disconnected.load(std::memory_order_acquire));

        close(sp[1]);
        bool saw_disconnect = false;
        for (int i = 0; i < 40; ++i) {
            if (job->client_disconnected.load(std::memory_order_acquire)) {
                saw_disconnect = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        TEST_ASSERT(saw_disconnect);

        {
            std::lock_guard<std::mutex> lk(job->mu);
            job->done = true;
        }
        job->cv.notify_one();
        waiter.join();
        close(sp[0]);
    }

    // Case 2: polite half-close client (SHUT_WR before enqueue_request_and_wait)
    // stays alive across monitor polls and is NOT falsely cancelled.
    {
        int sp[2];
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        TEST_ASSERT(shutdown(sp[1], SHUT_WR) == 0);
        std::thread waiter([&]() {
            (void)HttpServerTestAccess::enqueue_request_and_wait(server, sp[0], make_req());
        });
        ServerJob * job = HttpServerTestAccess::dequeue(server);
        TEST_ASSERT(job != nullptr);
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        TEST_ASSERT(!job->client_disconnected.load(std::memory_order_acquire));

        {
            std::lock_guard<std::mutex> lk(job->mu);
            job->done = true;
        }
        job->cv.notify_one();
        waiter.join();
        close(sp[0]);
        close(sp[1]);
    }

    unlink(path.c_str());
}

#endif  // #if !defined(_WIN32)
TEST_CASE(ServerUnitFixture, test_moe_spec_budget_mask_and_graph_nodes) {
    using namespace luce::common;
    TEST_ASSERT(moe_spec_stride_root_mask(1, 1) == 0ULL);
    TEST_ASSERT(moe_spec_stride_root_mask(5, 1) == 0ULL);
    TEST_ASSERT(moe_spec_stride_root_mask(5, 5) == 0x01ULL);
    TEST_ASSERT(moe_spec_stride_root_mask(8, 4) == 0x11ULL);
    TEST_ASSERT(moe_spec_stride_root_mask(12, 3) == ((1ULL << 0) | (1ULL << 3) | (1ULL << 6) | (1ULL << 9)));

    ggml_init_params params = { 2u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    TEST_ASSERT(ctx != nullptr);

    ggml_tensor * sel  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 6, 5);
    ggml_tensor * wsel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6, 5);

    // Budget == 0 -> no-op
    ggml_tensor * s0 = sel;
    ggml_tensor * w0 = wsel;
    TEST_ASSERT(!moe_spec_budget_apply_mask(ctx, s0, w0, 5, 0x01ULL, 0));
    TEST_ASSERT(s0 == sel && w0 == wsel);

    // Pure AR batching (all 5 rows are roots) -> no-op
    TEST_ASSERT(!moe_spec_budget_apply_mask(ctx, s0, w0, 5, 0x1FULL, 12));
    TEST_ASSERT(s0 == sel && w0 == wsel);

    // Budget >= total routed pairs (6 * 5 = 30) -> mathematical no-op (zero extra graph ops)
    TEST_ASSERT(!moe_spec_budget_apply_mask(ctx, s0, w0, 5, 0x01ULL, 30));
    TEST_ASSERT(s0 == sel && w0 == wsel);

    // Verify batch (row 0 = root, rows 1..4 = drafts) -> emits pure-SSA budget + renorm nodes
    ggml_tensor * bn = nullptr;
    ggml_tensor * rn = nullptr;
    TEST_ASSERT(moe_spec_budget_apply_mask(ctx, s0, w0, 5, 0x01ULL, 12, 0.85f, 0, &bn, &rn));
    TEST_ASSERT(bn != nullptr && rn != nullptr);
    TEST_ASSERT(s0 == bn && w0 == rn);
    TEST_ASSERT(bn->op == GGML_OP_MOE_FUSED);
    TEST_ASSERT(bn->op_params[0] == GGML_MOE_FUSED_SPEC_BUDGET);
    TEST_ASSERT(bn->op_params[1] == 12);
    TEST_ASSERT(bn->op_params[4] == 1);
    TEST_ASSERT(bn->op_params[5] == 0);
    TEST_ASSERT(rn->op == GGML_OP_MOE_FUSED);
    TEST_ASSERT(rn->op_params[0] == GGML_MOE_FUSED_SPEC_RENORM);
    TEST_ASSERT(rn->src[0] == sel && rn->src[1] == bn && rn->src[2] == wsel);

    ggml_free(ctx);

    // Feature gate: --verify-expert-budget is restricted to local DeepSeek4/4.1
    BackendArgs bargs;
    bargs.verify_expert_budget = 12;
    BackendAdmissionContext admission;
    TEST_ASSERT(check_feature_compatibility(
        bargs, admission, "deepseek41", PlacementBackend::Hip, PlacementBackend::Hip).empty());
    TEST_ASSERT(!check_feature_compatibility(
        bargs, admission, "qwen4exp", PlacementBackend::Hip, PlacementBackend::Hip).empty());
    TEST_ASSERT(!check_feature_compatibility(
        bargs, admission, "inkling2_loop", PlacementBackend::Hip, PlacementBackend::Hip).empty());
    TEST_ASSERT(!check_feature_compatibility(
        bargs, admission, "qwen35", PlacementBackend::Hip, PlacementBackend::Hip).empty());
}

TEST_CASE(ServerUnitFixture, test_single_sequence_image_prefix_cache) {
    struct DefaultImagePayload final : ImagePromptPayload {
        bool matches(const std::vector<int32_t> &) const override { return true; }
    };
    struct KeyedImagePayload final : ImagePromptPayload {
        std::vector<int32_t> expected;
        size_t span_begin = 0;
        size_t span_end = 0;
        int32_t tag = -100;
        bool matches(const std::vector<int32_t> & tokens) const override {
            return tokens == expected;
        }
        std::vector<int32_t> cache_key(const std::vector<int32_t> & tokens) const override {
            if (!matches(tokens)) return {};
            std::vector<int32_t> key = tokens;
            for (size_t i = span_begin; i < span_end && i < key.size(); ++i) {
                key[i] = tag - static_cast<int32_t>(i - span_begin);
            }
            return key;
        }
    };

    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend_owner = std::make_unique<DiskPayloadBackend>();
    DiskPayloadBackend & raw_backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig cfg;
    cfg.arch = "deepseek41";
    cfg.max_ctx = 4096;
    cfg.prefix_cache_cap = 8;
    HttpServer server(engine, tokenizer, cfg);

    // Chat markers in write_deepseek_marker_tokenizer_fixture(): user=3, assistant=4.
    // Prompt: [1, 10, 11, 3, <image x3 at 4..6>, 20, 4, 21, 3, 22, 4] so a
    // user-turn boundary falls strictly after the image span (cut > 7).
    const std::vector<int32_t> turn1 = {1, 10, 11, 3, 999, 999, 999, 20, 4, 21, 3, 22, 4};
    const std::vector<int32_t> turn2 = {1, 10, 11, 3, 999, 999, 999, 20, 4, 21, 3, 22, 4, 23, 3, 24, 4};
    const json tools = json::array({json{{"type", "function"}, {"function", {{"name", "read"}}}}});

    // 1) A backend whose ImagePromptPayload does not override cache_key()
    // keeps the prior bypass behavior (no restore, no inline snapshot).
    {
        GenerateRequest gen_req;
        auto lease = SchedulerTestHarness::prepare_image_cache(
            server, turn1, std::make_shared<DefaultImagePayload>(), gen_req,
            DiskPrefixCacheMode::Full, tools);
        TEST_ASSERT(!lease.using_restore);
        TEST_ASSERT(!lease.snap_prepared);
    }

    // 2) Turn 1 with Image A: misses, plans RAM-only snapshot (disk forced Off),
    // keeps raw served tokens in generate_request.prompt, and stores no disk key.
    auto img_a_t1 = std::make_shared<KeyedImagePayload>();
    img_a_t1->expected = turn1;
    img_a_t1->span_begin = 4;
    img_a_t1->span_end = 7;
    img_a_t1->tag = -100;

    int saved_slot = -1;
    int saved_cut = 0;
    {
        GenerateRequest gen_req;
        auto lease = SchedulerTestHarness::prepare_image_cache(
            server, turn1, img_a_t1, gen_req, DiskPrefixCacheMode::Full, tools);
        TEST_ASSERT(!lease.using_restore);
        TEST_ASSERT(lease.snap_prepared);
        TEST_ASSERT(lease.disk_policy.mode == DiskPrefixCacheMode::Off);
        TEST_ASSERT(gen_req.prompt == turn1);
        saved_slot = lease.snap.cache_slot();
        saved_cut = lease.snap_cut;
        TEST_ASSERT(saved_slot >= 0 && saved_cut > 7);

        raw_backend.slots[saved_slot] = DiskPayloadBackend::make(saved_cut);
        SchedulerTestHarness::finalize_image_cache(server, turn1, img_a_t1, lease);
        TEST_ASSERT(SchedulerTestHarness::slot_tokens(server, saved_slot).empty());
    }

    // 3) Turn 2 with identical Image A hits the RAM snapshot after the image.
    {
        auto img_a_t2 = std::make_shared<KeyedImagePayload>();
        img_a_t2->expected = turn2;
        img_a_t2->span_begin = 4;
        img_a_t2->span_end = 7;
        img_a_t2->tag = -100;

        GenerateRequest gen_req;
        auto lease = SchedulerTestHarness::prepare_image_cache(
            server, turn2, img_a_t2, gen_req, DiskPrefixCacheMode::Full, tools);
        TEST_ASSERT(lease.using_restore);
        TEST_ASSERT(lease.restore.cache_slot() == saved_slot);
        TEST_ASSERT(lease.prefix_len == saved_cut);
        TEST_ASSERT(lease.disk_policy.mode == DiskPrefixCacheMode::Off);
        TEST_ASSERT(gen_req.prompt == turn2);
        if (lease.snap_prepared) lease.snap_reservation.cancel();
    }

    // 4) Turn 2 with identical token IDs but DIFFERENT image bytes (Image B)
    // must NOT restore the post-image snapshot from Image A.
    {
        auto img_b_t2 = std::make_shared<KeyedImagePayload>();
        img_b_t2->expected = turn2;
        img_b_t2->span_begin = 4;
        img_b_t2->span_end = 7;
        img_b_t2->tag = -200;

        GenerateRequest gen_req;
        auto lease = SchedulerTestHarness::prepare_image_cache(
            server, turn2, img_b_t2, gen_req, DiskPrefixCacheMode::Full, tools);
        TEST_ASSERT(!lease.using_restore || lease.prefix_len <= 4);
        TEST_ASSERT(!lease.using_restore || lease.restore.cache_slot() != saved_slot);
        if (lease.snap_prepared) lease.snap_reservation.cancel();
    }

    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_sse_emitter_muse_atem_short_tool_name) {
    const json tools = json::array({{
        {"type", "function"},
        {"function", {
            {"name", "get_weather"},
            {"description", "Get weather"},
            {"parameters", {
                {"type", "object"},
                {"properties", {{"city", {{"type", "string"}}}}},
                {"required", json::array({"city"})},
            }},
        }},
    }});
    const auto codec = make_chat_codec("muse-glimmer");
    TEST_ASSERT(codec != nullptr);

    // 1) Token-by-token streaming with a short tool name must not flush
    //    <atem:function_calls> as prose before <atem:invoke arrives.
    {
        auto em = make_emitter(ApiFormat::OPENAI_CHAT, tools);
        em.set_chat_codec(codec.get());
        em.emit_start();
        const char * toks[] = {
            "Checking now.\n",
            "<atem:function_calls>", "\n", "<atem", ":invoke",
            " name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Rome</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>"
        };
        for (const char * t : toks) em.emit_token(t);
        em.emit_finish(9);
        TEST_ASSERT(em.accumulated_text().find("<atem:") == std::string::npos);
        TEST_ASSERT(em.accumulated_text().find("Checking now.") != std::string::npos);
        TEST_ASSERT(em.tool_calls().size() == 1);
        TEST_ASSERT(em.tool_calls()[0].name == "get_weather");
        TEST_ASSERT(em.tool_calls()[0].arguments.find("Rome") != std::string::npos);
    }

    // 2) Bare prose quoting <atem:function_calls> without <atem:invoke must
    //    flush cleanly as prose once the 64-byte lookahead passes.
    {
        auto em = make_emitter(ApiFormat::OPENAI_CHAT, tools);
        em.set_chat_codec(codec.get());
        em.emit_start();
        const char * toks[] = {
            "Write ", "<atem:function_calls>",
            " in your documentation to explain the XML wrapper format ",
            "when no actual tool call is being emitted right now."
        };
        for (const char * t : toks) em.emit_token(t);
        em.emit_finish(4);
        TEST_ASSERT(em.tool_calls().empty());
        TEST_ASSERT(em.accumulated_text().find("<atem:function_calls>") != std::string::npos);
        TEST_ASSERT(em.accumulated_text().find("right now.") != std::string::npos);
    }
}

TEST_CASE(ServerUnitFixture, test_props_memory_disk_summary) {
    const std::string tok_path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(tok_path.c_str()));

    // 1. Disk cache disabled -> memory.disk is null.
    {
        LuceEngine engine(std::make_unique<DiskPayloadBackend>());
        ServerConfig config;
        config.prefix_cache_cap = 2;
        HttpServer server(engine, tokenizer, config);
        SchedulerTestHarness::publish_memory_report(server);
        const json mem = SchedulerTestHarness::memory_json(server);
        TEST_ASSERT(mem.contains("disk"));
        TEST_ASSERT(mem["disk"].is_null());
    }

    // 2. Disk cache enabled with >32 entries and another model's entry in the
    //    same directory: exact bytes/budget/count, sorted newest-first, capped
    //    at 32, scoped to this model's salt, and free of paths/hashes/prompts.
    const std::string dir = test_tmp_path("luce_test_props_memory_disk").string();
    rm_rf(dir);
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        DiskPayloadBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config = disk_session_config(dir);
        config.disk_cache_ttl_hours = 0.0;
        HttpServer server(engine, tokenizer, config);

        DiskPrefixCache & disk = SchedulerTestHarness::disk_cache(server);
        TEST_ASSERT(!disk.disabled());
        std::atomic<uint64_t> now_s{1000};
        disk.set_clock([&]() { return now_s.load(std::memory_order_relaxed); });
        backend.put(0, 40);
        disk.learn_layout(Checkpoint::of_cache_slot(0));

        constexpr int kModelAEntries = 35;
        for (int i = 0; i < kModelAEntries; ++i) {
            now_s.store(1000 + static_cast<uint64_t>(i) * 10, std::memory_order_relaxed);
            TEST_ASSERT(disk.save(Checkpoint::of_cache_slot(0),
                                  disk_test_key(40, 1000 + i * 100)));
        }
        disk.drain();
        const uint64_t model_a_bytes = disk.total_bytes();
        TEST_ASSERT(model_a_bytes > 0);

        // Save one newer entry from a different model identity in the same dir.
        {
            DiskPayloadBackend other_backend;
            other_backend.put(0, 40);
            DiskCacheConfig other_cfg;
            other_cfg.cache_dir = dir;
            other_cfg.min_tokens = 1;
            other_cfg.ttl_seconds = 0;
            DiskPrefixCache other_disk(other_cfg, other_backend);
            std::array<uint8_t, 16> other_salt{};
            other_salt[0] = 0xAB;
            other_disk.set_identity_salt(other_salt);
            TEST_ASSERT(other_disk.init() && !other_disk.disabled());
            other_disk.learn_layout(Checkpoint::of_cache_slot(0));
            now_s.store(99999, std::memory_order_relaxed);
            TEST_ASSERT(other_disk.save(Checkpoint::of_cache_slot(0),
                                        disk_test_key(40, 90000)));
            other_disk.drain();
        }
        TEST_ASSERT(disk.total_bytes() > model_a_bytes);
        TEST_ASSERT(disk.entry_count() == kModelAEntries + 1);

        SchedulerTestHarness::publish_memory_report(server);
        const json mem = SchedulerTestHarness::memory_json(server);
        TEST_ASSERT(mem.contains("disk") && mem["disk"].is_object());
        const json & dj = mem["disk"];
        TEST_ASSERT(dj.size() == 5);
        TEST_ASSERT(dj["layout"].get<std::string>() == disk.layout_name());
        TEST_ASSERT(dj["bytes"].get<uint64_t>() == model_a_bytes);
        TEST_ASSERT(dj["budget_bytes"].get<uint64_t>() == disk.budget_bytes());
        TEST_ASSERT(dj["count"].get<size_t>() == kModelAEntries);
        TEST_ASSERT(dj["entries"].is_array());
        TEST_ASSERT(dj["entries"].size() == 32);

        uint64_t prev_ts = UINT64_MAX;
        for (size_t i = 0; i < dj["entries"].size(); ++i) {
            const json & entry = dj["entries"][i];
            TEST_ASSERT(entry.size() == 3);
            TEST_ASSERT(entry.contains("tokens") && entry.contains("bytes") &&
                        entry.contains("last_used_s"));
            const uint64_t expected_ts =
                1000 + static_cast<uint64_t>(kModelAEntries - 1 - i) * 10;
            const uint64_t ts = entry["last_used_s"].get<uint64_t>();
            TEST_ASSERT(ts == expected_ts);
            TEST_ASSERT(ts <= prev_ts);
            TEST_ASSERT(entry["tokens"].get<uint32_t>() == 40);
            TEST_ASSERT(entry["bytes"].get<uint64_t>() > 0);
            prev_ts = ts;
        }

        const std::string dumped = dj.dump();
        TEST_ASSERT(dumped.find(dir) == std::string::npos);
        TEST_ASSERT(dumped.find(".dkv") == std::string::npos);
        TEST_ASSERT(dumped.find("hash") == std::string::npos);
        TEST_ASSERT(dumped.find("path") == std::string::npos);
        TEST_ASSERT(dumped.find("prompt") == std::string::npos);

        // Drain before now_s leaves scope so the background writer cannot
        // invoke the captured clock callback after stack teardown.
        disk.drain();
    }

    // 3. Expired entries are excluded from committed memory.disk totals.
    rm_rf(dir);
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        DiskPayloadBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config = disk_session_config(dir);
        config.disk_cache_ttl_hours = 1.0;  // 3600 s
        HttpServer server(engine, tokenizer, config);

        DiskPrefixCache & disk = SchedulerTestHarness::disk_cache(server);
        std::atomic<uint64_t> now_s{1000};
        disk.set_clock([&]() { return now_s.load(std::memory_order_relaxed); });
        backend.put(0, 40);
        disk.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(disk.save(Checkpoint::of_cache_slot(0), disk_test_key(40, 1)));
        disk.drain();
        TEST_ASSERT(SchedulerTestHarness::memory_json(server)["disk"]["count"].get<size_t>() == 1);

        now_s.store(1000 + 3601, std::memory_order_relaxed);
        const json expired_dj = SchedulerTestHarness::memory_json(server)["disk"];
        TEST_ASSERT(expired_dj["count"].get<size_t>() == 0);
        TEST_ASSERT(expired_dj["bytes"].get<uint64_t>() == 0);
        TEST_ASSERT(expired_dj["entries"].empty());
        disk.drain();
    }

    // 4. Concurrent engine whose checkpoints do not live in backend slots
    //    reports memory.disk == null even when a disk cache dir is configured.
    rm_rf(dir);
    {
        struct NonBackendSlotEngine final : BatchEngine {
            int slot_count() const override { return 1; }
            int max_context() const override { return 64; }
            bool supports_prefix_store() const override { return true; }
            bool prefix_store_in_backend_snapshots() const override { return false; }
            size_t estimate_prefix_store_bytes(int) const override { return 256; }
            bool token_is_eos(int32_t t) const override { return t == 2; }
            StepPlanLimits step_plan_limits(int) const override { return {1, 64, 64, 64}; }
            AdmitResult admit(uint64_t, const std::vector<int32_t> &, const SamplerCfg &) override { return {}; }
            StepResult step(const StepPlan &) override { return {}; }
            void retire(int) override {}
        };
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        DiskPayloadBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config = disk_session_config(dir);
        HttpServer server(engine, tokenizer, config);
        NonBackendSlotEngine batch_engine;
        BackendCheckpoints backend_checkpoints(backend);
        EngineCheckpoints engine_checkpoints(batch_engine, backend_checkpoints);
        SchedulerTestHarness::kv_cache(server).attach_engine(engine_checkpoints);
        const json mem = SchedulerTestHarness::memory_json(server);
        TEST_ASSERT(mem.contains("disk") && mem["disk"].is_null());
    }

    rm_rf(dir);
    unlink(tok_path.c_str());
}

#if !defined(_WIN32)
TEST_CASE(ServerUnitFixture, test_scheduler_publishes_memory_report_on_mid_prefill_capture) {
    const std::string tok_path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(tok_path.c_str()));

    struct ReportingPayloadBackend : DiskPayloadBackend {
        MemoryReport memory_report() const override {
            MemoryReport r;
            r.available = true;
            r.cache.capacity_tokens = 64;
            r.cache.live_tokens = 0;
            for (const auto & [slot, p] : slots) {
                r.snapshots.push_back({slot, p.pos, 256, true});
            }
            return r;
        }
    };

    // Case 1: mid-prefill capture publishes before the job finishes or retires.
    {
        struct MidCaptureEngine final : BatchEngine {
            DiskPayloadBackend & backend;
            std::mutex mu;
            std::condition_variable cv;
            int chunk = 0;
            bool in_chunk2 = false;
            bool release_chunk2 = false;
            PrefixCaptureTicket active_capture;

            explicit MidCaptureEngine(DiskPayloadBackend & b) : backend(b) {}
            int slot_count() const override { return 2; }
            int max_context() const override { return 64; }
            bool supports_prefix_store() const override { return true; }
            bool prefix_store_in_backend_snapshots() const override { return true; }
            size_t estimate_prefix_store_bytes(int) const override { return 256; }
            bool token_is_eos(int32_t token) const override { return token == 2; }
            StepPlanLimits step_plan_limits(int) const override { return {1, 3, 3, 3}; }
            AdmitResult admit(uint64_t id, const std::vector<int32_t> & p,
                              const SamplerCfg & s) override {
                return admit_with_prefix(id, p, s, {});
            }
            AdmitResult admit_with_prefix(uint64_t, const std::vector<int32_t> &,
                                          const SamplerCfg &,
                                          const PrefixStorePlan & plan) override {
                std::lock_guard<std::mutex> lk(mu);
                active_capture = plan.capture;
                AdmitResult r;
                r.status = AdmitResult::Status::admitted;
                r.slot = 0;
                r.prefix_store.capture = plan.capture;
                return r;
            }
            StepResult step(const StepPlan & plan) override {
                std::unique_lock<std::mutex> lk(mu);
                StepResult res;
                for (const auto & sl : plan.prefills) {
                    ++chunk;
                    PrefillOutput out;
                    out.slot = sl.slot;
                    if (chunk == 1) {
                        out.status = PrefillOutput::Status::advanced;
                        if (active_capture.valid()) {
                            const int idx = static_cast<int>(active_capture.checkpoint.id) - 1;
                            backend.slots[idx] = DiskPayloadBackend::make(
                                active_capture.checkpoint.tokens);
                            out.prefix_store.status = PrefixStoreEvent::Status::saved;
                            out.prefix_store.ticket = active_capture;
                            out.prefix_store.bytes = 256;
                            active_capture = {};
                        }
                    } else {
                        in_chunk2 = true;
                        cv.notify_all();
                        cv.wait_for(lk, std::chrono::seconds(5),
                                    [&] { return release_chunk2; });
                        out.status = PrefillOutput::Status::completed;
                        out.token = 2;
                    }
                    res.prefills.push_back(std::move(out));
                }
                return res;
            }
            void retire(int) override {}
            void discard_prefix_store(PrefixStoreRef cp) override {
                backend.drop(static_cast<int>(cp.id) - 1);
            }
        };
        struct MidCaptureBackend final : ReportingPayloadBackend {
            MidCaptureEngine engine{*this};
            BatchEngine * batch_engine() override { return &engine; }
        };

        auto backend_owner = std::make_unique<MidCaptureBackend>();
        MidCaptureBackend & backend = *backend_owner;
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
        ServerJob job;
        job.fd = fds[0];
        job.req.format = ApiFormat::OPENAI_CHAT;
        job.req.tools = json::array({{{"type", "function"},
                                      {"function", {{"name", "ls"}}}}});
        job.req.prompt_tokens = {1, 100, 3, 101, 4, 102, 2, 3, 103, 4};
        job.req.max_output = 1;
        job.req.stream = false;
        job.req.model = "scheduler-test";
        job.req.response_id = "mid-capture-telemetry";

        std::thread sched([&] { SchedulerTestHarness::run(server, backend.engine); });
        SchedulerTestHarness::enqueue(server, &job);

        {
            std::unique_lock<std::mutex> lk(backend.engine.mu);
            TEST_ASSERT(backend.engine.cv.wait_for(lk, std::chrono::seconds(5),
                [&] { return backend.engine.in_chunk2; }));
        }

        // Report #1 came from BatchScheduler construction; report #2 must
        // already be published mid-prefill before chunk 2 finishes or retires.
        const json mid_mem = SchedulerTestHarness::memory_json(server);
        TEST_ASSERT(mid_mem["reports_published"].get<uint64_t>() >= 2);
        TEST_ASSERT(mid_mem["snapshots"]["count"].get<size_t>() == 1);
        TEST_ASSERT(mid_mem["snapshots"]["slots"][0]["tokens"].get<int>() == 3);

        {
            std::lock_guard<std::mutex> lk(backend.engine.mu);
            backend.engine.release_chunk2 = true;
            backend.engine.cv.notify_all();
        }
        {
            std::unique_lock<std::mutex> lk(job.mu);
            TEST_ASSERT(job.cv.wait_for(lk, std::chrono::seconds(5),
                                        [&] { return job.done; }));
        }
        SchedulerTestHarness::stop(server);
        sched.join();
        close(fds[0]);
        close(fds[1]);
    }

    // Case 2: invalidation during admit_job() publishes immediately before step() finishes.
    {
        struct InvalidateOnAdmitEngine final : BatchEngine {
            DiskPayloadBackend & backend;
            std::mutex mu;
            std::condition_variable cv;
            bool in_step = false;
            bool release_step = false;

            explicit InvalidateOnAdmitEngine(DiskPayloadBackend & b) : backend(b) {}
            int slot_count() const override { return 2; }
            int max_context() const override { return 64; }
            bool supports_prefix_store() const override { return true; }
            bool prefix_store_in_backend_snapshots() const override { return true; }
            size_t estimate_prefix_store_bytes(int) const override { return 256; }
            bool token_is_eos(int32_t token) const override { return token == 2; }
            StepPlanLimits step_plan_limits(int) const override { return {1, 64, 64, 64}; }
            AdmitResult admit(uint64_t id, const std::vector<int32_t> & p,
                              const SamplerCfg & s) override {
                return admit_with_prefix(id, p, s, {});
            }
            AdmitResult admit_with_prefix(uint64_t, const std::vector<int32_t> &,
                                          const SamplerCfg &,
                                          const PrefixStorePlan & plan) override {
                AdmitResult r;
                r.status = AdmitResult::Status::admitted;
                r.slot = 0;
                if (plan.restore.valid()) {
                    r.prefix_store.restore_attempted = true;
                    r.prefix_store.invalidated = plan.restore;
                    backend.drop(static_cast<int>(plan.restore.id) - 1);
                }
                return r;
            }
            StepResult step(const StepPlan & plan) override {
                std::unique_lock<std::mutex> lk(mu);
                in_step = true;
                cv.notify_all();
                cv.wait_for(lk, std::chrono::seconds(5),
                            [&] { return release_step; });
                StepResult res;
                for (const auto & sl : plan.prefills) {
                    res.prefills.push_back({sl.slot, PrefillOutput::Status::completed, 2, {}});
                }
                return res;
            }
            void retire(int) override {}
            void discard_prefix_store(PrefixStoreRef cp) override {
                backend.drop(static_cast<int>(cp.id) - 1);
            }
        };
        struct InvalidateBackend final : ReportingPayloadBackend {
            InvalidateOnAdmitEngine engine{*this};
            BatchEngine * batch_engine() override { return &engine; }
        };

        auto backend_owner = std::make_unique<InvalidateBackend>();
        InvalidateBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config;
        config.arch = "qwen35";
        config.max_ctx = 64;
        config.prefix_cache_cap = 4;
        config.concurrent_prefix_cache = true;
        config.concurrent_prefix_cache_max_bytes = 4096;
        config.admission_coalesce_ms = 0;
        HttpServer server(engine, tokenizer, config);

        backend.slots[0] = DiskPayloadBackend::make(2);
        SchedulerTestHarness::prefix_cache(server).confirm_inline_snap(
            0, 2, {1, 100}, false, 256);

        int fds[2]{-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        ServerJob job;
        job.fd = fds[0];
        job.req.format = ApiFormat::OPENAI_CHAT;
        job.req.prompt_tokens = {1, 100, 999};
        job.req.max_output = 1;
        job.req.stream = false;
        job.req.model = "scheduler-test";
        job.req.response_id = "invalidate-telemetry";

        std::thread sched([&] { SchedulerTestHarness::run(server, backend.engine); });
        SchedulerTestHarness::enqueue(server, &job);

        {
            std::unique_lock<std::mutex> lk(backend.engine.mu);
            TEST_ASSERT(backend.engine.cv.wait_for(lk, std::chrono::seconds(5),
                [&] { return backend.engine.in_step; }));
        }

        const json admit_mem = SchedulerTestHarness::memory_json(server);
        TEST_ASSERT(admit_mem["reports_published"].get<uint64_t>() >= 2);
        TEST_ASSERT(admit_mem["snapshots"]["count"].get<size_t>() == 0);

        {
            std::lock_guard<std::mutex> lk(backend.engine.mu);
            backend.engine.release_step = true;
            backend.engine.cv.notify_all();
        }
        {
            std::unique_lock<std::mutex> lk(job.mu);
            TEST_ASSERT(job.cv.wait_for(lk, std::chrono::seconds(5),
                                        [&] { return job.done; }));
        }
        SchedulerTestHarness::stop(server);
        sched.join();
        close(fds[0]);
        close(fds[1]);
    }

    unlink(tok_path.c_str());
}

#endif  // #if !defined(_WIN32)
TEST_CASE(ServerUnitFixture, test_layer_split_backend_forwards_memory_report) {
    struct MinimalLayerSplitAdapter : LayerSplitAdapter {
        const char * name() const override { return "minimal"; }
        bool init() override { return true; }
        int max_context() const override { return 2048; }
        void reset_request_state() override {}
        bool prefill(const std::vector<int32_t> &, int, int &) override { return true; }
        bool decode_ar(int, int, ThinkingBudget &, const std::vector<int32_t> &,
                       std::vector<int32_t> &, const DaemonIO &) override { return true; }
        void free_drafter() override {}
        void shutdown() override {}
    };

    struct ReportingLayerSplitAdapter final : MinimalLayerSplitAdapter {
        ModelBackend::MemoryReport memory_report() const override {
            ModelBackend::MemoryReport r;
            r.available = true;
            r.cache.host = true;
            r.cache.capacity_tokens = 2048;
            r.cache.live_tokens = 512;
            r.cache.kv_bytes = 4096;
            r.cache.recurrent_bytes = 1024;
            r.cache.draft_feature_bytes = 512;
            r.cache.other_bytes = 64;
            r.cache.host_state_bytes = 128;
            r.snapshots.push_back({0, 512, 2048, true, 256});
            return r;
        }
    };

    // Null adapter returns default unavailable report.
    {
        LayerSplitBackend backend(nullptr);
        const auto r = backend.memory_report();
        TEST_ASSERT(!r.available);
        TEST_ASSERT(r.snapshots.empty());
    }

    // Adapter without override returns default unavailable report.
    {
        LayerSplitBackend backend(std::make_unique<MinimalLayerSplitAdapter>());
        const auto r = backend.memory_report();
        TEST_ASSERT(!r.available);
        TEST_ASSERT(r.snapshots.empty());
    }

    // Adapter overriding memory_report() is forwarded verbatim.
    {
        LayerSplitBackend backend(std::make_unique<ReportingLayerSplitAdapter>());
        const auto r = backend.memory_report();
        TEST_ASSERT(r.available);
        TEST_ASSERT(r.cache.host);
        TEST_ASSERT(r.cache.capacity_tokens == 2048);
        TEST_ASSERT(r.cache.live_tokens == 512);
        TEST_ASSERT(r.cache.kv_bytes == 4096);
        TEST_ASSERT(r.cache.recurrent_bytes == 1024);
        TEST_ASSERT(r.cache.draft_feature_bytes == 512);
        TEST_ASSERT(r.cache.other_bytes == 64);
        TEST_ASSERT(r.cache.host_state_bytes == 128);
        TEST_ASSERT(r.snapshots.size() == 1);
        TEST_ASSERT(r.snapshots[0].slot == 0);
        TEST_ASSERT(r.snapshots[0].tokens == 512);
        TEST_ASSERT(r.snapshots[0].bytes == 2048);
        TEST_ASSERT(r.snapshots[0].host);
        TEST_ASSERT(r.snapshots[0].host_copy_bytes == 256);
    }
}

TEST_CASE(ServerUnitFixture, test_inkling2_and_qwen4exp_memory_report_aliasing_and_cow_dedup) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    TEST_ASSERT(cpu != nullptr);
    if (!cpu) return;

    // 1. Inkling2Backend: normal mode + 2DSD tree.active alias guard + snapshot.
    {
        Inkling2Cache empty;
        TEST_ASSERT(!Inkling2Backend::memory_report_for(empty, nullptr, 0).available);

        ggml_init_params p{ggml_tensor_overhead() * 16 + 4096, nullptr, true};
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 16, 8);
        ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 16, 8);
        ggml_tensor * conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
        ggml_tensor * draft_k = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 8, 4);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        TEST_ASSERT(buf != nullptr);

        Inkling2Cache cache;
        cache.ctx = ctx;
        cache.buf = buf;
        cache.max_ctx = 128;
        cache.cur_pos = 32;
        cache.k_cache = {k};
        cache.v_cache = {v};
        cache.conv_state = {conv};
        cache.dspark_k = {draft_k};

        // Snapshot on slot 1.
        ggml_context * sctx = ggml_init(p);
        (void) ggml_new_tensor_1d(sctx, GGML_TYPE_F16, 64);
        ggml_backend_buffer_t sbuf = ggml_backend_alloc_ctx_tensors(sctx, cpu);
        Inkling2Snapshot snaps[2];
        snaps[1].used = true;
        snaps[1].cur_pos = 24;
        snaps[1].ctx = sctx;
        snaps[1].buf = sbuf;
        snaps[1].logits.resize(8);

        const auto normal = Inkling2Backend::memory_report_for(cache, snaps, 2);
        TEST_ASSERT(normal.available);
        TEST_ASSERT(normal.cache.host);
        TEST_ASSERT(normal.cache.capacity_tokens == 128);
        TEST_ASSERT(normal.cache.live_tokens == 32);
        TEST_ASSERT(normal.cache.kv_bytes == ggml_nbytes(k) + ggml_nbytes(v));
        TEST_ASSERT(normal.cache.recurrent_bytes == ggml_nbytes(conv));
        TEST_ASSERT(normal.cache.draft_feature_bytes == ggml_nbytes(draft_k));
        TEST_ASSERT(normal.cache.kv_bytes + normal.cache.recurrent_bytes +
                    normal.cache.draft_feature_bytes + normal.cache.other_bytes ==
                    ggml_backend_buffer_get_size(buf));
        TEST_ASSERT(normal.snapshots.size() == 1);
        TEST_ASSERT(normal.snapshots[0].slot == 1);
        TEST_ASSERT(normal.snapshots[0].tokens == 24);
        TEST_ASSERT(normal.snapshots[0].bytes == ggml_backend_buffer_get_size(sbuf));
        TEST_ASSERT(normal.snapshots[0].host_copy_bytes ==
                    snaps[1].logits.capacity() * sizeof(float));

        // 2DSD tree.active aliases k_cache/v_cache/conv_state onto tree.prefix_*:
        // must NOT double-count both.
        cache.tree.active = true;
        cache.tree.prefix_len = 20;
        cache.tree.n_seq_slots = 1;
        cache.tree.prefix_k = {k};
        cache.tree.prefix_v = {v};
        cache.tree.prefix_conv = {conv};
        cache.tree.draft_k = {draft_k};
        const auto tree_rep = Inkling2Backend::memory_report_for(cache, snaps, 2);
        TEST_ASSERT(tree_rep.cache.live_tokens == 20);
        TEST_ASSERT(tree_rep.cache.kv_bytes == ggml_nbytes(k) + ggml_nbytes(v));
        TEST_ASSERT(tree_rep.cache.recurrent_bytes == ggml_nbytes(conv));
        TEST_ASSERT(tree_rep.cache.draft_feature_bytes == ggml_nbytes(draft_k));

        // Parked backend (cache.buf == nullptr) still exposes preserved host snapshots.
        Inkling2Cache parked;
        const auto parked_rep = Inkling2Backend::memory_report_for(parked, snaps, 2);
        TEST_ASSERT(!parked_rep.available);
        TEST_ASSERT(parked_rep.snapshots.size() == 1);
        TEST_ASSERT(parked_rep.snapshots[0].slot == 1);
        TEST_ASSERT(parked_rep.snapshots[0].bytes == ggml_backend_buffer_get_size(sbuf));

        ggml_backend_buffer_free(sbuf);
        ggml_free(sctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 2. Qwen4ExpBackend: slot_states_ aliasing guard, live_slot_ skip, and CoW chunk dedup.
    {
        ggml_init_params p{ggml_tensor_overhead() * 16 + 4096, nullptr, true};
        ggml_context * cctx = ggml_init(p);
        ggml_tensor * ak = ggml_new_tensor_3d(cctx, GGML_TYPE_F16, 8, 16, 1);
        ggml_tensor * av = ggml_new_tensor_3d(cctx, GGML_TYPE_F16, 8, 16, 1);
        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(cctx, cpu);

        ggml_context * ssctx = ggml_init(p);
        ggml_tensor * ssm = ggml_new_tensor_2d(ssctx, GGML_TYPE_F32, 8, 4);
        ggml_backend_buffer_t ssbuf = ggml_backend_alloc_ctx_tensors(ssctx, cpu);

        Qwen4ExpSlotStates slot_states;
        slot_states.ctx = ssctx;
        slot_states.buf = ssbuf;
        slot_states.ssm = {ssm};

        Qwen4ExpCache cache;
        cache.ctx = cctx;
        cache.buf = cbuf;
        cache.max_ctx = 64;
        cache.cur_pos = 16;
        cache.attn_k = {ak};
        cache.attn_v = {av};
        // Alias into slot_states: must be counted once via slot_states, not twice.
        cache.slot_states = &slot_states;
        cache.ssm_state = {ssm};

        // Shared CoW chunk across two snapshots (slots 0 and 2); slot 1 is live_slot_ (skipped).
        auto shared_chunk = KvFlashHostChunk::alloc(1024, /*pinned=*/false);
        auto unique_chunk = KvFlashHostChunk::alloc(512, /*pinned=*/false);
        TEST_ASSERT(shared_chunk != nullptr && unique_chunk != nullptr);

        auto make_entry = [](std::shared_ptr<KvFlashHostChunk> ch) {
            KvFlashCowSnapshot::ChunkEntry ce;
            ce.host = std::move(ch);
            ce.materialized = true;
            return ce;
        };

        Qwen4ExpSnapshot snaps[3];
        snaps[0].cur_pos = 16;
        snaps[0].kvflash_snap = std::make_unique<KvFlashCowSnapshot>();
        snaps[0].kvflash_snap->chunks.push_back(make_entry(shared_chunk));

        snaps[1].cur_pos = 16;
        snaps[1].kvflash_snap = std::make_unique<KvFlashCowSnapshot>();
        snaps[1].kvflash_snap->chunks.push_back(make_entry(shared_chunk));

        snaps[2].cur_pos = 32;
        snaps[2].kvflash_snap = std::make_unique<KvFlashCowSnapshot>();
        snaps[2].kvflash_snap->chunks.push_back(make_entry(shared_chunk));
        snaps[2].kvflash_snap->chunks.push_back(make_entry(unique_chunk));

        std::vector<Qwen4ExpCache> seq_caches;
        const auto rep = Qwen4ExpBackend::memory_report_for(
            cache, seq_caches, slot_states, snaps, 3, /*live_slot=*/1);
        TEST_ASSERT(rep.available);
        TEST_ASSERT(rep.cache.kv_bytes == ggml_nbytes(ak) + ggml_nbytes(av));
        TEST_ASSERT(rep.cache.recurrent_bytes == ggml_nbytes(ssm));
        TEST_ASSERT(rep.snapshots.size() == 2);
        TEST_ASSERT(rep.snapshots[0].slot == 0);
        TEST_ASSERT(rep.snapshots[1].slot == 2);
        // shared_chunk (1024) counted once on slot 0; slot 2 only bills unique_chunk (512).
        TEST_ASSERT(rep.snapshots[0].host_copy_bytes == 1024);
        TEST_ASSERT(rep.snapshots[1].host_copy_bytes == 512);

        // Released target with keep_experts=true still reports kept_remote_bufs_
        // and preserved snapshots, and displaced_ is counted with CoW dedup.
        auto displaced_chunk = KvFlashHostChunk::alloc(256, /*pinned=*/false);
        Qwen4ExpSnapshot displaced[3];
        displaced[0].kvflash_snap = std::make_unique<KvFlashCowSnapshot>();
        displaced[0].kvflash_snap->chunks.push_back(make_entry(shared_chunk));
        displaced[0].kvflash_snap->chunks.push_back(make_entry(displaced_chunk));

        Qwen4ExpCache empty_cache;
        std::vector<ggml_backend_buffer_t> kept_remote = {cbuf};
        const auto released_rep = Qwen4ExpBackend::memory_report_for(
            empty_cache, seq_caches, Qwen4ExpSlotStates{}, snaps, 3, /*live_slot=*/1,
            displaced, &kept_remote);
        TEST_ASSERT(released_rep.available);
        TEST_ASSERT(released_rep.cache.kv_bytes == ggml_backend_buffer_get_size(cbuf));
        TEST_ASSERT(released_rep.cache.host_state_bytes == 256);
        TEST_ASSERT(released_rep.snapshots.size() == 2);

        ggml_backend_buffer_free(ssbuf);
        ggml_free(ssctx);
        ggml_backend_buffer_free(cbuf);
        ggml_free(cctx);
    }

    ggml_backend_free(cpu);
}

namespace luce::common {

struct NemochonkL1TestAccess {
    static void init_tiny_cache(ggml_backend_t cpu, NemochonkCache & c, int max_ctx,
                                bool with_mtp = false,
                                bool model_has_mtp = false,
                                const NemochonkSlotStates * slot_states = nullptr,
                                int state_slot = -1) {
        ggml_init_params p{ggml_tensor_overhead() * 24 + 4096, nullptr, true};
        c.ctx = ggml_init(p);
        c.n_layer = 2;
        c.n_attn = 1;
        c.n_recr = 1;
        c.max_ctx = max_ctx;
        c.max_ctx_pad = max_ctx;
        c.n_vocab = 16;
        c.n_embd = 4;
        c.model_has_mtp = with_mtp || model_has_mtp;
        c.slot_states = slot_states;
        c.backend = cpu;
        c.k.assign(2, nullptr);
        c.v.assign(2, nullptr);
        c.indexer_k.assign(2, nullptr);
        c.state.assign(2, nullptr);
        c.conv.assign(2, nullptr);
        c.k[0] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, 4, max_ctx, 1);
        c.v[0] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, 4, max_ctx, 1);
        c.indexer_k[0] = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, 2, max_ctx);
        if (slot_states && state_slot >= 0 && state_slot < slot_states->n_slots &&
            slot_states->state.size() > 1 && slot_states->state[1]) {
            ggml_tensor * stacked = slot_states->state[1];
            c.state[1] = ggml_view_3d(c.ctx, stacked,
                                      stacked->ne[0], stacked->ne[1], stacked->ne[2],
                                      stacked->nb[1], stacked->nb[2],
                                      (size_t) state_slot * stacked->nb[3]);
        } else {
            c.state[1] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 4, 4, 1);
        }
        c.conv[1] = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 3, 4);
        if (with_mtp) {
            c.mtp_max_ctx = max_ctx;
            c.mtp_max_ctx_pad = max_ctx;
            c.mtp_k = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, 4, max_ctx, 1);
            c.mtp_v = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, 4, max_ctx, 1);
            c.mtp_indexer_k = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, 2, max_ctx);
            c.verify_rollback_ok = true;
        }
        c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, cpu);
        ggml_backend_buffer_clear(c.buf, 0);
        if (slot_states && c.state[1]) {
            ggml_backend_tensor_memset(c.state[1], 0, 0, ggml_nbytes(c.state[1]));
        }
        c.cur_pos = 0;
        c.mtp_cur_pos = 0;
    }

    static std::unique_ptr<NemochonkBackend> make_backend(ggml_backend_t cpu, int max_ctx,
                                                         bool with_mtp = false,
                                                         int n_slots = 2,
                                                         int n_mtp_slots = -1) {
        if (n_mtp_slots < 0) n_mtp_slots = with_mtp ? n_slots : 0;
        NemochonkBackendConfig cfg;
        cfg.max_concurrency = n_slots;
        auto be = std::make_unique<NemochonkBackend>(cfg);
        be->backend_ = cpu;
        be->snap_backend_ = cpu;
        be->n_slots_ = n_slots;
        be->n_mtp_slots_ = n_mtp_slots;
        be->w_.n_layer = 2;
        be->w_.n_embd = 4;
        be->w_.n_vocab = 16;
        be->w_.ssm_d_state = 4;
        be->w_.ssm_n_group = 1;
        be->w_.mtp.present = with_mtp;
        be->mtp_depth_ = with_mtp ? 1 : 0;
        be->w_.layers.resize(2);
        be->w_.layers[0].attn_kind = NemoChonkAttnKind::Attn;
        be->w_.layers[1].attn_kind = NemoChonkAttnKind::Recr;
        const NemochonkSlotStates * ss = nullptr;
        if (n_slots > 1) {
            if (create_nemochonk_slot_states(cpu, be->w_, n_slots, be->slot_states_)) {
                ss = &be->slot_states_;
            }
        }
        init_tiny_cache(cpu, be->cache_, max_ctx, n_mtp_slots > 0, with_mtp, ss, ss ? 0 : -1);
        auto eng = std::make_unique<NemochonkBatchEngine>(*be);
        eng->n_slots_ = n_slots;
        eng->n_mtp_slots_ = n_mtp_slots;
        eng->slots_.resize((size_t) n_slots);
        eng->spec_arbiter_.resize(n_slots);
        eng->extra_caches_.resize((size_t) std::max(0, n_slots - 1));
        for (int s = 1; s < n_slots; ++s) {
            init_tiny_cache(cpu, eng->extra_caches_[(size_t) (s - 1)], max_ctx,
                            s < n_mtp_slots, with_mtp, ss, ss ? s : -1);
        }
        be->batch_engine_ = std::move(eng);
        return be;
    }

    static void teardown_backend(std::unique_ptr<NemochonkBackend> & be) {
        if (!be) return;
        be->batch_engine_.reset();
        free_nemochonk_cache(be->cache_);
        free_nemochonk_slot_states(be->slot_states_);
        // Caller frees shared `cpu` backend; clear pointers before ~NemochonkBackend.
        be->backend_ = nullptr;
        be->snap_backend_ = nullptr;
        be.reset();
    }

    static uint64_t slot_states_bytes(const NemochonkBackend & be) {
        return be.slot_states_.buf ? ggml_backend_buffer_get_size(be.slot_states_.buf) : 0;
    }

    static NemochonkCache & cache(NemochonkBatchEngine & e, int slot) {
        return e.cache_of(slot);
    }

    static void simulate_prefill(NemochonkBatchEngine & e, int slot, int new_pos) {
        e.slots_[slot].prefill_pos = new_pos;
        e.cache_of(slot).cur_pos = new_pos;
    }

    static PrefixStoreEvent capture_inline(NemochonkBatchEngine & e, int slot,
                                           PrefixCaptureTicket ticket) {
        return e.capture_inline_prefix(slot, ticket, {});
    }

    static bool is_deferred(const NemochonkBatchEngine & e, int idx) {
        return e.owner_.snapshots_[idx].deferred;
    }

    static bool is_state_only(const NemochonkBatchEngine & e, int idx) {
        return e.owner_.snapshots_[idx].state_only;
    }

    static NemochonkSnapshot & snapshot(NemochonkBatchEngine & e, int idx) {
        return e.owner_.snapshots_[idx];
    }

    static const std::vector<int32_t> & last_committed_tokens(
            const NemochonkBatchEngine & e, int slot) {
        return e.slots_[slot].last_committed_tokens;
    }

    static void set_slot_mtp(NemochonkBatchEngine & e, int slot,
                             const std::vector<float> & pending_h) {
        e.slots_[slot].mtp_ok = true;
        e.slots_[slot].pending_h = pending_h;
        e.slots_[slot].last_mtp_ok = true;
        e.slots_[slot].last_pending_h = pending_h;
        e.cache_of(slot).mtp_cur_pos = e.cache_of(slot).cur_pos;
    }
};

}  // namespace luce::common

TEST_CASE(ServerUnitFixture, test_nemochonk_c10_slot_states_and_layout_invariance) {
    // NemoChonk C=10 budget-derived MTP slot sizing, workspace cap, warm MTP
    // slot admission, stacked SlotStates, memory_report, and cross-slot L3
    // disk-layout invariance.
    constexpr size_t kMtpExtra = 360ULL << 20;
    // Dual-GPU expert-split: target competes with resident experts (spare < 0),
    // so MTP caps at 4 verify slots without arbitrary context cliffs.
    TEST_ASSERT(nemochonk_affordable_mtp_slots(10, true, kMtpExtra, true,
                    16LL << 30, -(30LL << 30)) == 4);
    TEST_ASSERT(nemochonk_affordable_mtp_slots(4, true, kMtpExtra, true,
                    16LL << 30, -(30LL << 30)) == 4);
    // Roomy monolithic GPU: spare headroom after all weights expands to all 10 slots.
    TEST_ASSERT(nemochonk_affordable_mtp_slots(10, true, kMtpExtra, true,
                    32LL << 30, 32LL << 30) == 10);
    // Tight GPU: smoothly degrades to what fits without OOM; known negative
    // headroom disables MTP rather than falling back to unknown-VRAM default.
    TEST_ASSERT(nemochonk_affordable_mtp_slots(10, true, kMtpExtra, true,
                    800LL << 20, 800LL << 20) == 2);
    TEST_ASSERT(nemochonk_affordable_mtp_slots(10, true, kMtpExtra, true, 0, 0) == 0);
    TEST_ASSERT(nemochonk_affordable_mtp_slots(10, true, kMtpExtra, true,
                    -(500LL << 20), -(500LL << 20)) == 0);
    TEST_ASSERT(nemochonk_affordable_mtp_slots(10, false, kMtpExtra, true,
                    32LL << 30, 32LL << 30) == 0);
    // Unknown VRAM falls back conservatively to min(n_slots, 4).
    TEST_ASSERT(nemochonk_affordable_mtp_slots(10, true, kMtpExtra, false, 0, 0) == 4);
    TEST_ASSERT(nemochonk_affordable_mtp_slots(2, true, kMtpExtra, false, 0, 0) == 2);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    TEST_ASSERT(cpu != nullptr);
    auto be = NemochonkL1TestAccess::make_backend(cpu, /*max_ctx=*/32,
                                                  /*with_mtp=*/true,
                                                  /*n_slots=*/10,
                                                  /*n_mtp_slots=*/4);
    auto * eng = dynamic_cast<NemochonkBatchEngine *>(be->batch_engine());
    TEST_ASSERT(eng != nullptr);

    // Warm MTP slot admission: once slots 0..3 are warm and idle while slots 4..9
    // are empty, a fresh request must prefer an idle MTP slot (LRU slot 0) over
    // empty non-MTP slot 4.
    SamplerCfg scfg;
    for (int i = 0; i < 4; ++i) {
        std::vector<int32_t> p(6, 100 + i);
        const auto adm = eng->admit((uint64_t) (i + 1), p, scfg);
        TEST_ASSERT(adm.status == BatchEngine::AdmitResult::Status::admitted);
        TEST_ASSERT(adm.slot == i);
        NemochonkL1TestAccess::simulate_prefill(*eng, adm.slot, 6);
        eng->retire(adm.slot);
    }
    {
        std::vector<int32_t> fresh(6, 200);
        const auto adm = eng->admit(5, fresh, scfg);
        TEST_ASSERT(adm.status == BatchEngine::AdmitResult::Status::admitted);
        TEST_ASSERT(adm.slot == 0);
        NemochonkL1TestAccess::simulate_prefill(*eng, adm.slot, 6);
        eng->retire(adm.slot);
    }
    // L2-miss restore (checkpoint exists in RAM, not live in any slot's L1)
    // also prefers an idle MTP slot over empty non-MTP slot 4.
    {
        std::vector<int32_t> cp_toks = {301, 302, 303, 304, 305, 306};
        const auto adm = eng->admit(6, cp_toks, scfg);
        TEST_ASSERT(adm.status == BatchEngine::AdmitResult::Status::admitted);
        TEST_ASSERT(adm.slot >= 0 && adm.slot < 4);
        const int saved_slot = adm.slot;
        NemochonkL1TestAccess::simulate_prefill(*eng, saved_slot, 4);
        PrefixCaptureTicket tk;
        tk.id = 1;
        tk.checkpoint = {1, 4};
        const auto ev = NemochonkL1TestAccess::capture_inline(*eng, saved_slot, tk);
        TEST_ASSERT(ev.status == PrefixStoreEvent::Status::saved);
        eng->retire(saved_slot);
        TEST_ASSERT(eng->flush_deferred_slot(saved_slot));
        // Overwrite saved_slot so checkpoint {1, 4} lives only in L2 RAM.
        std::vector<int32_t> other(6, 400);
        const auto adm_ov = eng->admit(7, other, scfg);
        TEST_ASSERT(adm_ov.status == BatchEngine::AdmitResult::Status::admitted);
        NemochonkL1TestAccess::simulate_prefill(*eng, adm_ov.slot, 6);
        eng->retire(adm_ov.slot);
        // Ensure no slot still matches cp_toks[0..4).
        for (int s = 0; s < 4; ++s) {
            if (NemochonkL1TestAccess::last_committed_tokens(*eng, s).size() >= 4 &&
                NemochonkL1TestAccess::last_committed_tokens(*eng, s)[0] == 301) {
                TEST_ASSERT(eng->clear_idle_slot(s));
            }
        }
        PrefixStorePlan pplan;
        pplan.restore = {1, 4};
        std::vector<int32_t> restore_p = {301, 302, 303, 304, 999, 998};
        const auto adm_l2 = eng->admit_with_prefix(8, restore_p, scfg, pplan);
        TEST_ASSERT(adm_l2.status == BatchEngine::AdmitResult::Status::admitted);
        TEST_ASSERT(adm_l2.slot >= 0 && adm_l2.slot < 4);
        TEST_ASSERT((adm_l2.prefix_store.restored == PrefixStoreRef{1, 4}));
        eng->retire(adm_l2.slot);
    }
    // When all 4 MTP slots are busy, a 5th concurrent request spills to slot 4,
    // and an L1 prefix hit on non-MTP slot 4 is preserved even when MTP slots are idle.
    {
        int busy[4];
        for (int i = 0; i < 4; ++i) {
            std::vector<int32_t> p(6, 500 + i);
            const auto adm = eng->admit((uint64_t) (20 + i), p, scfg);
            TEST_ASSERT(adm.status == BatchEngine::AdmitResult::Status::admitted);
            TEST_ASSERT(adm.slot >= 0 && adm.slot < 4);
            busy[i] = adm.slot;
        }
        std::vector<int32_t> p4 = {601, 602, 603, 604, 605, 606, 607, 608};
        const auto adm4 = eng->admit(24, p4, scfg);
        TEST_ASSERT(adm4.status == BatchEngine::AdmitResult::Status::admitted);
        TEST_ASSERT(adm4.slot == 4);
        NemochonkL1TestAccess::simulate_prefill(*eng, 4, 6);
        PrefixCaptureTicket tk4;
        tk4.id = 2;
        tk4.checkpoint = {2, 6};
        const auto ev4 = NemochonkL1TestAccess::capture_inline(*eng, 4, tk4);
        TEST_ASSERT(ev4.status == PrefixStoreEvent::Status::saved);
        // Complete the rest of p4's prefill so retire() keeps slot 4 warm in L1.
        NemochonkL1TestAccess::simulate_prefill(*eng, 4, 8);
        for (int i = 0; i < 4; ++i) eng->retire(busy[i]);
        eng->retire(4);

        PrefixStorePlan hit_plan;
        hit_plan.restore = {2, 6};
        std::vector<int32_t> p4_next = {601, 602, 603, 604, 605, 606, 777, 778};
        const auto adm_hit = eng->admit_with_prefix(25, p4_next, scfg, hit_plan);
        TEST_ASSERT(adm_hit.status == BatchEngine::AdmitResult::Status::admitted);
        TEST_ASSERT(adm_hit.slot == 4);
        TEST_ASSERT((adm_hit.prefix_store.restored == PrefixStoreRef{2, 6}));
        eng->retire(4);
    }
    eng->invalidate_live_slots();

    // Verify stacked SlotStates backing slabs are isolated & memory_report counts all 10 slots once.
    auto & c0 = NemochonkL1TestAccess::cache(*eng, 0);
    auto & c5 = NemochonkL1TestAccess::cache(*eng, 5);
    TEST_ASSERT(c0.state[1]->data != c5.state[1]->data);
    const float marker0 = 1.25f;
    const float marker5 = 7.75f;
    ggml_backend_tensor_set(c0.state[1], &marker0, 0, sizeof(float));
    ggml_backend_tensor_set(c5.state[1], &marker5, 0, sizeof(float));
    float rd0 = 0.0f, rd5 = 0.0f;
    ggml_backend_tensor_get(c0.state[1], &rd0, 0, sizeof(float));
    ggml_backend_tensor_get(c5.state[1], &rd5, 0, sizeof(float));
    TEST_ASSERT(rd0 == marker0 && rd5 == marker5);

    const auto rep = be->memory_report();
    TEST_ASSERT(rep.cache.slots.size() == 10);
    TEST_ASSERT(rep.cache.capacity_tokens == 32);
    for (const auto & sl : rep.cache.slots) {
        TEST_ASSERT(sl.capacity_tokens == 32);
    }
    // Stacked slot_states buffer is counted once (no double-counting of per-slot views).
    uint64_t expected_conv = 0;
    for (int i = 0; i < 10; ++i) {
        expected_conv += ggml_nbytes(NemochonkL1TestAccess::cache(*eng, i).conv[1]);
    }
    const uint64_t expected_rec =
        NemochonkL1TestAccess::slot_states_bytes(*be) + expected_conv;
    TEST_ASSERT(rep.cache.recurrent_bytes == expected_rec);

    // L3 layout invariance: snapshot saved from non-MTP slot 5 adopts cleanly onto MTP slot 0.
    c5.cur_pos = 8;
    NemochonkSnapshot s_from_5;
    TEST_ASSERT(save_nemochonk_snapshot(c5, cpu, s_from_5, nullptr, 16, 42,
                                        nullptr, nullptr, nullptr, false, false));
    TEST_ASSERT(s_from_5.mtp_k_snap != nullptr);
    TEST_ASSERT(!s_from_5.has_mtp);
    NemochonkSnapshot s_from_0;
    c0.cur_pos = 8;
    c0.mtp_cur_pos = 8;
    const std::vector<float> ph(4, 0.5f);
    TEST_ASSERT(save_nemochonk_snapshot(c0, cpu, s_from_0, nullptr, 16, 42,
                                        nullptr, nullptr, &ph, true, false));
    // Every tensor name, dtype, and invariant dims (ne[0], ne[2], ne[3]) must match.
    std::vector<std::string> sig0, sig5;
    for (ggml_tensor * t = ggml_get_first_tensor(s_from_0.ctx); t; t = ggml_get_next_tensor(s_from_0.ctx, t)) {
        sig0.push_back(std::string(t->name) + ":" + std::to_string((int) t->type) + ":" +
                       std::to_string(t->ne[0]) + ":" + std::to_string(t->ne[2]) + ":" + std::to_string(t->ne[3]));
    }
    for (ggml_tensor * t = ggml_get_first_tensor(s_from_5.ctx); t; t = ggml_get_next_tensor(s_from_5.ctx, t)) {
        sig5.push_back(std::string(t->name) + ":" + std::to_string((int) t->type) + ":" +
                       std::to_string(t->ne[0]) + ":" + std::to_string(t->ne[2]) + ":" + std::to_string(t->ne[3]));
    }
    TEST_ASSERT(!sig0.empty() && sig0 == sig5);

    // Restore slot 0's MTP snapshot into non-MTP slot 5 cleanly.
    bool out_has_mtp = true;
    TEST_ASSERT(restore_nemochonk_snapshot(s_from_0, c5, nullptr, false, false,
                                           nullptr, nullptr, &out_has_mtp));
    TEST_ASSERT(!out_has_mtp);
    TEST_ASSERT(c5.cur_pos == 8);

    // Reverse adoption: detach ctx/buf saved on non-MTP slot 5, adopt onto MTP slot 0,
    // and restore cleanly without claiming MTP state.
    ggml_context * detached_ctx = s_from_5.ctx;
    ggml_backend_buffer_t detached_buf = s_from_5.buf;
    s_from_5.ctx = nullptr;
    s_from_5.buf = nullptr;
    NemochonkSnapshot adopted_on_0;
    TEST_ASSERT(adopt_nemochonk_snapshot(c0, detached_ctx, detached_buf, 8, 42, adopted_on_0));
    TEST_ASSERT(!adopted_on_0.has_mtp);
    c0.cur_pos = 0;
    c0.mtp_cur_pos = 0;
    bool adopted_has_mtp = true;
    TEST_ASSERT(restore_nemochonk_snapshot(adopted_on_0, c0, nullptr, false, false,
                                           nullptr, nullptr, &adopted_has_mtp));
    TEST_ASSERT(!adopted_has_mtp);
    TEST_ASSERT(c0.cur_pos == 8);

    free_nemochonk_snapshot(adopted_on_0);
    free_nemochonk_snapshot(s_from_0);
    free_nemochonk_snapshot(s_from_5);
    NemochonkL1TestAccess::teardown_backend(be);
    ggml_backend_free(cpu);
}

TEST_CASE(ServerUnitFixture, test_prefix_cache_min_capture_tokens_threshold) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));
    PrefixCache cache(/*capacity=*/4, tok);
    cache.set_min_capture_tokens(512);
    TEST_ASSERT(cache.min_capture_tokens() == 512);

    // 245-token one-shot prompt (with boundary at 200) is skipped when unforced.
    std::vector<int32_t> tiny(245, 7);
    const std::vector<int> tiny_bounds = {200};
    {
        auto r = cache.reserve_inline_snap(
            tiny, 0, false, 0, -1, {}, 0, 0, false, -1, &tiny_bounds);
        TEST_ASSERT(!r.active());
    }
    // Explicit forced cut (e.g. pinned prefix) bypasses the 512-token floor.
    {
        auto r = cache.reserve_inline_snap(
            tiny, 0, /*prefer_head=*/false, /*forced_cut=*/200,
            -1, {}, 0, 0, false, -1, &tiny_bounds);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.target_cut() == 200);
        r.cancel();
    }
    // Prompt with boundary >= 512 captures normally.
    std::vector<int32_t> large(600, 7);
    const std::vector<int> large_bounds = {521};
    {
        auto r = cache.reserve_inline_snap(
            large, 0, false, 0, -1, {}, 0, 0, false, -1, &large_bounds);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.target_cut() == 521);
        r.cancel();
    }
    // Short system message (100 < 512) with prefer_head=true falls through to
    // the deeper eligible turn boundary (2000) instead of suppressing capture.
    std::vector<int32_t> short_sys_long_turn(2200, 7);
    const std::vector<int> mixed_bounds = {100, 2000};
    {
        auto r = cache.reserve_inline_snap(
            short_sys_long_turn, 0, /*prefer_head=*/true, 0, -1, {}, 0, 0, false, -1, &mixed_bounds);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.target_cut() == 2000);
        r.cancel();
    }
}

TEST_CASE(ServerUnitFixture, test_nemochonk_l1_continuation_kv_skip_deferred_and_drop_kv) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    TEST_ASSERT(cpu != nullptr);
    if (!cpu) return;

    auto be = NemochonkL1TestAccess::make_backend(cpu, /*max_ctx=*/32);
    NemochonkBatchEngine * eng = dynamic_cast<NemochonkBatchEngine *>(be->batch_engine());
    TEST_ASSERT(eng != nullptr);

    SamplerCfg sampler;
    std::vector<int32_t> prompt_a = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<int32_t> prompt_b = {90, 91, 92, 93};

    // 1. Admit prompt A cold on slot 0, populate distinct K/V and recurrent state bytes,
    //    capture inline checkpoint #1 at pos 8 and deferred post-decode checkpoint #2 at pos 12.
    PrefixStorePlan cold_plan;
    auto a1 = eng->admit_with_prefix(1, prompt_a, sampler, cold_plan);
    TEST_ASSERT(a1.status == BatchEngine::AdmitResult::Status::admitted);
    TEST_ASSERT(a1.slot == 0);

    NemochonkCache & c0 = NemochonkL1TestAccess::cache(*eng, 0);
    NemochonkCache & c1 = NemochonkL1TestAccess::cache(*eng, 1);
    auto * k0 = static_cast<uint8_t *>(c0.k[0]->data);
    auto * s0 = static_cast<uint8_t *>(c0.state[1]->data);
    const size_t row_bytes = (size_t) c0.k[0]->nb[1];
    const size_t state_bytes = ggml_nbytes(c0.state[1]);

    // Prefill to pos 8: write deterministic bytes and capture materialized checkpoint #1.
    std::memset(k0, 0x3A, 8 * row_bytes);
    std::memset(s0, 0x55, state_bytes);
    NemochonkL1TestAccess::simulate_prefill(*eng, 0, 8);
    PrefixCaptureTicket t1{1, {1, 8}};
    auto ev1 = NemochonkL1TestAccess::capture_inline(*eng, 0, t1);
    TEST_ASSERT(ev1.status == PrefixStoreEvent::Status::saved);
    TEST_ASSERT(!NemochonkL1TestAccess::is_deferred(*eng, 0));

    // Prefill rows [8..12), mutate recurrent state to 0x77, capture deferred post-decode checkpoint #2.
    std::memset(k0 + 8 * row_bytes, 0x4B, 4 * row_bytes);
    std::memset(s0, 0x77, state_bytes);
    NemochonkL1TestAccess::simulate_prefill(*eng, 0, 12);
    PrefixCaptureTicket t2{2, {2, 12}};
    auto ev2 = eng->capture_slot_prefix(0, t2);
    TEST_ASSERT(ev2.status == PrefixStoreEvent::Status::saved);
    TEST_ASSERT(NemochonkL1TestAccess::is_deferred(*eng, 1));
    eng->retire(0);

    // Slot 0 retained cur_pos=12 across retire (not wiped!).
    TEST_ASSERT(c0.cur_pos == 12);
    TEST_ASSERT(eng->prefix_checkpoint_restorable({2, 12}));

    // Verify multi-slot memory_report(): reports BOTH caches, per-slot live state,
    // materialized checkpoint #1 (host=true) and deferred checkpoint #2 (host=false, live_slot=0).
    {
        const auto rep = be->memory_report();
        TEST_ASSERT(rep.available);
        TEST_ASSERT(rep.cache.kv_bytes == 2 * (ggml_nbytes(c0.k[0]) + ggml_nbytes(c0.v[0]) + ggml_nbytes(c0.indexer_k[0])));
        TEST_ASSERT(rep.cache.recurrent_bytes == 2 * (ggml_nbytes(c0.state[1]) + ggml_nbytes(c0.conv[1])));
        TEST_ASSERT(rep.cache.slots.size() == 2);
        TEST_ASSERT(rep.cache.slots[0].slot == 0 && !rep.cache.slots[0].busy && rep.cache.slots[0].tokens == 12);
        TEST_ASSERT(rep.cache.slots[1].slot == 1 && !rep.cache.slots[1].busy && rep.cache.slots[1].tokens == 0);
        TEST_ASSERT(rep.snapshots.size() == 2);
        TEST_ASSERT(rep.snapshots[0].slot == 0 && rep.snapshots[0].tokens == 8 && rep.snapshots[0].host && rep.snapshots[0].live_slot == -1);
        TEST_ASSERT(rep.snapshots[1].slot == 1 && rep.snapshots[1].tokens == 12 && !rep.snapshots[1].host && rep.snapshots[1].live_slot == 0);
    }

    // 2. Unrelated tiny prompt B lands on slot 1 (empty), leaving slot 0 untouched!
    auto b1 = eng->admit_with_prefix(2, prompt_b, sampler, cold_plan);
    TEST_ASSERT(b1.status == BatchEngine::AdmitResult::Status::admitted);
    TEST_ASSERT(b1.slot == 1);
    TEST_ASSERT(c0.cur_pos == 12);
    TEST_ASSERT(s0[0] == 0x77);
    NemochonkL1TestAccess::simulate_prefill(*eng, 1, 4);
    eng->retire(1);

    // 3. Fast Path A (0-ms exact in-VRAM continuation): prompt A + 2 tokens reuses slot 0 directly.
    std::vector<int32_t> prompt_a2 = prompt_a;
    prompt_a2.push_back(13);
    prompt_a2.push_back(14);
    PrefixStorePlan plan_a2;
    plan_a2.restore = {2, 12};
    // Plant a canary in k0[0] (not in RAM checkpoint #2 since #2 was deferred) to prove zero overwrite.
    k0[0] = 0xEE;
    auto a2 = eng->admit_with_prefix(3, prompt_a2, sampler, plan_a2);
    TEST_ASSERT(a2.status == BatchEngine::AdmitResult::Status::admitted);
    TEST_ASSERT(a2.slot == 0);
    TEST_ASSERT(a2.prefix_store.restored == plan_a2.restore);
    TEST_ASSERT(c0.cur_pos == 12);
    TEST_ASSERT(k0[0] == 0xEE);
    TEST_ASSERT(s0[0] == 0x77);
    // Capture dense checkpoint #3 at pos 12 (uses ancestor #1 at pos 8 for rows [0..8)).
    PrefixCaptureTicket t3{3, {3, 12}};
    // Reset k0[0] back to 0x3A before finishing prompt_a2 to pos 14 and retiring.
    k0[0] = 0x3A;
    NemochonkL1TestAccess::simulate_prefill(*eng, 0, 12);
    auto ev3 = NemochonkL1TestAccess::capture_inline(*eng, 0, t3);
    TEST_ASSERT(ev3.status == PrefixStoreEvent::Status::saved);
    NemochonkL1TestAccess::simulate_prefill(*eng, 0, 14);
    eng->retire(0);

    // 4. Fast Path B (KV-skip delta restore): restore checkpoint #1 (pos 8) onto slot 0 (cur_pos=14).
    //    Plant a canary byte in k0[0] to prove K/V rows [0..8) are NOT re-uploaded while state IS restored to 0x55.
    k0[0] = 0xCC;
    std::vector<int32_t> prompt_rewind = {1, 2, 3, 4, 5, 6, 7, 8, 999};
    PrefixStorePlan plan_rewind;
    plan_rewind.restore = {1, 8};
    auto r1 = eng->admit_with_prefix(4, prompt_rewind, sampler, plan_rewind);
    TEST_ASSERT(r1.status == BatchEngine::AdmitResult::Status::admitted);
    TEST_ASSERT(r1.slot == 0);
    TEST_ASSERT(r1.prefix_store.restored == plan_rewind.restore);
    TEST_ASSERT(c0.cur_pos == 8);
    TEST_ASSERT(s0[0] == 0x55);   // recurrent state restored from checkpoint #1
    TEST_ASSERT(k0[0] == 0xCC);   // attention KV NOT re-uploaded (KV-skip confirmed!)
    k0[0] = 0x3A;
    NemochonkL1TestAccess::simulate_prefill(*eng, 0, 9);
    eng->retire(0);

    // 5. drop_prefix_kv() compacts checkpoint #1 to state-only; restore into cold slot 1 via plan.restore_kv (#3).
    TEST_ASSERT(eng->estimate_prefix_state_bytes(8) > 0);
    TEST_ASSERT(eng->estimate_prefix_state_bytes(8) < eng->estimate_prefix_store_bytes(8));
    TEST_ASSERT(eng->drop_prefix_kv({1, 8}));
    TEST_ASSERT(NemochonkL1TestAccess::is_state_only(*eng, 0));
    TEST_ASSERT(eng->prefix_checkpoint_restorable({1, 8}));

    // Cold admit with no restore plan picks LRU slot 1 (preserving fresher slot 0 even though prompt_a2 shares tokens).
    auto hold1 = eng->admit_with_prefix(5, prompt_a2, sampler, cold_plan);
    TEST_ASSERT(hold1.status == BatchEngine::AdmitResult::Status::admitted && hold1.slot == 1);
    // Second cold admit occupies slot 0 via reset_recurrent_only: state zeroed, attention K buffer NOT wiped!
    auto hold0 = eng->admit_with_prefix(6, prompt_b, sampler, cold_plan);
    TEST_ASSERT(hold0.status == BatchEngine::AdmitResult::Status::admitted && hold0.slot == 0);
    TEST_ASSERT(s0[0] == 0x00);
    TEST_ASSERT(k0[0] == 0x3A);
    // Free slot 1 so the state-only restore targets cold slot 1 (RAM restore with restore_kv=#3).
    eng->retire(1);

    PrefixStorePlan plan_state_only;
    plan_state_only.restore = {1, 8};
    plan_state_only.restore_kv = {3, 12};
    auto r2 = eng->admit_with_prefix(7, prompt_rewind, sampler, plan_state_only);
    TEST_ASSERT(r2.status == BatchEngine::AdmitResult::Status::admitted);
    TEST_ASSERT(r2.slot == 1);
    TEST_ASSERT(r2.prefix_store.restored == plan_state_only.restore);
    TEST_ASSERT(c1.cur_pos == 8);
    TEST_ASSERT(static_cast<uint8_t *>(c1.state[1]->data)[0] == 0x55);
    TEST_ASSERT(static_cast<uint8_t *>(c1.k[0]->data)[0] == 0x3A);

    eng->retire(0);
    eng->retire(1);
    NemochonkL1TestAccess::teardown_backend(be);
    ggml_backend_free(cpu);
}

TEST_CASE(ServerUnitFixture, NemochonkCompactSnapshotAndDiskCacheL3) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    TEST_ASSERT(cpu != nullptr);
    if (!cpu) return;

    auto be = NemochonkL1TestAccess::make_backend(cpu, /*max_ctx=*/64, /*with_mtp=*/true);
    NemochonkBatchEngine * eng = dynamic_cast<NemochonkBatchEngine *>(be->batch_engine());
    TEST_ASSERT(eng != nullptr);
    TEST_ASSERT(eng->prefix_store_in_backend_snapshots());

    NemochonkCache & c0 = NemochonkL1TestAccess::cache(*eng, 0);
    NemochonkCache & c1 = NemochonkL1TestAccess::cache(*eng, 1);
    const size_t k_row = (size_t) c0.k[0]->nb[1];
    const size_t v_row = (size_t) c0.v[0]->nb[1];
    const size_t idx_row = (size_t) c0.indexer_k[0]->nb[1];
    const size_t mtp_k_row = (size_t) c0.mtp_k->nb[1];
    const size_t mtp_v_row = (size_t) c0.mtp_v->nb[1];
    const size_t mtp_idx_row = (size_t) c0.mtp_indexer_k->nb[1];
    const size_t state_sz = ggml_nbytes(c0.state[1]);
    const size_t conv_sz = ggml_nbytes(c0.conv[1]);

    // 1. Compact row-sized save_nemochonk_snapshot + ancestor base_snap delta copy.
    std::memset(c0.k[0]->data, 0x11, 6 * k_row);
    std::memset(c0.v[0]->data, 0x22, 6 * v_row);
    std::memset(c0.indexer_k[0]->data, 0x33, 6 * idx_row);
    std::memset(c0.mtp_k->data, 0x44, 6 * mtp_k_row);
    std::memset(c0.mtp_v->data, 0x55, 6 * mtp_v_row);
    std::memset(c0.mtp_indexer_k->data, 0x66, 6 * mtp_idx_row);
    std::memset(c0.state[1]->data, 0x71, state_sz);
    std::memset(c0.conv[1]->data, 0x72, conv_sz);
    c0.cur_pos = 6;
    c0.mtp_cur_pos = 6;
    const std::vector<float> pending_6 = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> logits_6(16, 0.25f);
    logits_6[5] = 9.5f;

    NemochonkSnapshot snap_a;
    TEST_ASSERT(save_nemochonk_snapshot(c0, cpu, snap_a,
                                        logits_6.data(), (int) logits_6.size(), /*last_tok=*/42,
                                        /*base_snap=*/nullptr, /*transfer=*/nullptr,
                                        &pending_6, /*capture_mtp=*/true, /*state_only=*/false));
    const size_t est_6 = nemochonk_snapshot_bytes_estimate(c0, 6, false);
    const size_t est_64 = nemochonk_snapshot_bytes_estimate(c0, 64, false);
    TEST_ASSERT(snap_a.stored_bytes > 0);
    TEST_ASSERT(snap_a.stored_bytes < est_64);
    TEST_ASSERT(est_6 < est_64);
    TEST_ASSERT(snap_a.has_mtp && snap_a.mtp_tokens == 6);
    TEST_ASSERT(snap_a.last_tok == 42);

    // Plant canary in rows [0..6) of c0 so snap_b must copy them from snap_a (delta copy).
    std::memset(c0.k[0]->data, 0xFE, 6 * k_row);
    std::memset(c0.mtp_k->data, 0xFE, 6 * mtp_k_row);
    std::memset(static_cast<uint8_t *>(c0.k[0]->data) + 6 * k_row, 0xA1, 6 * k_row);
    std::memset(static_cast<uint8_t *>(c0.v[0]->data) + 6 * v_row, 0xA2, 6 * v_row);
    std::memset(static_cast<uint8_t *>(c0.indexer_k[0]->data) + 6 * idx_row, 0xA3, 6 * idx_row);
    std::memset(static_cast<uint8_t *>(c0.mtp_k->data) + 6 * mtp_k_row, 0xA4, 6 * mtp_k_row);
    std::memset(static_cast<uint8_t *>(c0.mtp_v->data) + 6 * mtp_v_row, 0xA5, 6 * mtp_v_row);
    std::memset(static_cast<uint8_t *>(c0.mtp_indexer_k->data) + 6 * mtp_idx_row, 0xA6, 6 * mtp_idx_row);
    std::memset(c0.state[1]->data, 0x81, state_sz);
    std::memset(c0.conv[1]->data, 0x82, conv_sz);
    c0.cur_pos = 12;
    c0.mtp_cur_pos = 12;
    const std::vector<float> pending_12 = {10.0f, 20.0f, 30.0f, 40.0f};
    NemochonkSnapshot snap_b;
    TEST_ASSERT(save_nemochonk_snapshot(c0, cpu, snap_b,
                                        /*logits=*/nullptr, /*n_vocab=*/0, /*last_tok=*/99,
                                        /*base_snap=*/&snap_a, /*transfer=*/nullptr,
                                        &pending_12, /*capture_mtp=*/true, /*state_only=*/false));
    TEST_ASSERT(snap_b.stored_bytes > snap_a.stored_bytes);
    TEST_ASSERT(snap_b.stored_bytes < est_64);

    // Byte-exact restore of snap_b into cold cache c1.
    ggml_backend_buffer_clear(c1.buf, 0);
    std::vector<float> out_pending;
    bool out_has_mtp = false;
    TEST_ASSERT(restore_nemochonk_snapshot(snap_b, c1, nullptr, false, false, nullptr,
                                           &out_pending, &out_has_mtp));
    TEST_ASSERT(c1.cur_pos == 12 && c1.mtp_cur_pos == 12 && c1.last_tok == 99);
    TEST_ASSERT(out_has_mtp && out_pending == pending_12);
    TEST_ASSERT(static_cast<uint8_t *>(c1.k[0]->data)[0] == 0x11);
    TEST_ASSERT(static_cast<uint8_t *>(c1.k[0]->data)[6 * k_row] == 0xA1);
    TEST_ASSERT(static_cast<uint8_t *>(c1.mtp_k->data)[0] == 0x44);
    TEST_ASSERT(static_cast<uint8_t *>(c1.mtp_k->data)[6 * mtp_k_row] == 0xA4);
    TEST_ASSERT(static_cast<uint8_t *>(c1.state[1]->data)[0] == 0x81);
    TEST_ASSERT(static_cast<uint8_t *>(c1.conv[1]->data)[0] == 0x82);

    // Also save a variant without MTP for layout hash invariance check.
    NemochonkSnapshot snap_nomtp;
    TEST_ASSERT(save_nemochonk_snapshot(c0, cpu, snap_nomtp,
                                        /*logits=*/nullptr, /*n_vocab=*/0, /*last_tok=*/99,
                                        /*base_snap=*/nullptr, /*transfer=*/nullptr,
                                        /*pending_h=*/nullptr, /*capture_mtp=*/false,
                                        /*state_only=*/false));
    TEST_ASSERT(!snap_nomtp.has_mtp && snap_nomtp.mtp_tokens == 0);

    // 2. DiskPrefixCache::layout_of invariance across cur_pos (6 vs 12),
    //    with/without logits, and with/without active MTP.
    auto layout_for = [&](const NemochonkSnapshot & s, const char * tag) -> std::string {
        const std::string ldir = test_tmp_path(tag).string();
        rm_rf(ldir);
        std::string layout;
        {
            DiskCacheConfig dcfg;
            dcfg.cache_dir = ldir;
            dcfg.min_tokens = 1;
            DiskPrefixCache disk(dcfg, *be);
            TEST_ASSERT(disk.init());
            // Temporarily mount s into slot 62 to call public learn_layout().
            NemochonkSnapshot & slot62 = NemochonkL1TestAccess::snapshot(*eng, 62);
            TEST_ASSERT(!be->snapshot_used(62));
            std::swap(slot62, const_cast<NemochonkSnapshot &>(s));
            disk.learn_layout(Checkpoint::of_cache_slot(62));
            layout = disk.layout_name();
            std::swap(slot62, const_cast<NemochonkSnapshot &>(s));
        }
        rm_rf(ldir);
        return layout;
    };
    const std::string layout_6_logits_mtp = layout_for(snap_a, "luce_nemo_layout_a");
    const std::string layout_12_nologits_mtp = layout_for(snap_b, "luce_nemo_layout_b");
    const std::string layout_12_nologits_nomtp = layout_for(snap_nomtp, "luce_nemo_layout_c");
    TEST_ASSERT(!layout_6_logits_mtp.empty());
    TEST_ASSERT(layout_6_logits_mtp == layout_12_nologits_mtp);
    TEST_ASSERT(layout_6_logits_mtp == layout_12_nologits_nomtp);

    // 3. drop_nemochonk_snapshot_rows shrinks buffer to state-only, drops logits, and restores via kv_source.
    const size_t snap_a_full_bytes = snap_a.stored_bytes;
    TEST_ASSERT(snap_a_full_bytes == nemochonk_snapshot_actual_bytes(snap_a));
    TEST_ASSERT(drop_nemochonk_snapshot_rows(snap_a));
    TEST_ASSERT(snap_a.state_only);
    TEST_ASSERT(snap_a.logits.empty());
    TEST_ASSERT(snap_a.logits_snap && snap_a.logits_snap->ne[0] == 1);
    TEST_ASSERT(snap_a.stored_bytes == nemochonk_snapshot_actual_bytes(snap_a));
    TEST_ASSERT(snap_a.stored_bytes < snap_a_full_bytes);
    ggml_backend_buffer_clear(c1.buf, 0);
    // Without kv_source, state-only restore fails.
    TEST_ASSERT(!restore_nemochonk_snapshot(snap_a, c1));
    // With kv_source = &snap_b, restores state_a + KV[0..6) from snap_b + MTP[0..6) + pending_6.
    out_pending.clear();
    out_has_mtp = false;
    TEST_ASSERT(restore_nemochonk_snapshot(snap_a, c1, &snap_b, false, false, nullptr,
                                           &out_pending, &out_has_mtp));
    TEST_ASSERT(c1.cur_pos == 6 && c1.mtp_cur_pos == 6);
    TEST_ASSERT(out_has_mtp && out_pending == pending_6);
    TEST_ASSERT(static_cast<uint8_t *>(c1.state[1]->data)[0] == 0x71);
    TEST_ASSERT(static_cast<uint8_t *>(c1.conv[1]->data)[0] == 0x72);
    TEST_ASSERT(static_cast<uint8_t *>(c1.k[0]->data)[0] == 0x11);
    TEST_ASSERT(static_cast<uint8_t *>(c1.mtp_k->data)[0] == 0x44);

    free_nemochonk_snapshot(snap_a);
    free_nemochonk_snapshot(snap_b);
    free_nemochonk_snapshot(snap_nomtp);

    // 4. Deferred live-slot flush on snapshot_detach() + displaced_snapshots_ preservation.
    eng->invalidate_live_slots();
    SamplerCfg sampler;
    PrefixStorePlan cold_plan;
    const std::vector<int32_t> prompt_12 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::vector<int32_t> prompt_b = {50, 51, 52, 53, 54, 55};
    auto adm0 = eng->admit_with_prefix(1, prompt_12, sampler, cold_plan);
    TEST_ASSERT(adm0.status == BatchEngine::AdmitResult::Status::admitted && adm0.slot == 0);
    std::memset(c0.k[0]->data, 0x3C, 12 * k_row);
    std::memset(c0.state[1]->data, 0x5C, state_sz);
    std::memset(c0.mtp_k->data, 0x6C, 12 * mtp_k_row);
    c0.mtp_cur_pos = 8;
    NemochonkL1TestAccess::simulate_prefill(*eng, 0, 8);
    NemochonkL1TestAccess::set_slot_mtp(*eng, 0, pending_6);
    auto ev_cp1 = NemochonkL1TestAccess::capture_inline(*eng, 0, {1, {1, 8}});
    TEST_ASSERT(ev_cp1.status == PrefixStoreEvent::Status::saved);
    TEST_ASSERT(be->snapshot_used(0) && be->snapshot_cur_pos(0) == 8);

    // Overwrite cp #1 (slot 0) at pos 10: displaced pos-8 snapshot is preserved!
    c0.mtp_cur_pos = 10;
    NemochonkL1TestAccess::simulate_prefill(*eng, 0, 10);
    auto ev_cp1_new = NemochonkL1TestAccess::capture_inline(*eng, 0, {2, {1, 10}});
    TEST_ASSERT(ev_cp1_new.status == PrefixStoreEvent::Status::saved);
    {
        OwnedSnapshot disp = be->snapshot_take_displaced(0);
        TEST_ASSERT(disp.ctx() != nullptr && disp.buf() != nullptr);
        TEST_ASSERT(disp.cur_pos() == 8);
        TEST_ASSERT(be->snapshot_take_displaced(0).ctx() == nullptr);
    }

    // Capture deferred cp #2 (slot 1) on live slot 0 at pos 12.
    c0.mtp_cur_pos = 12;
    NemochonkL1TestAccess::simulate_prefill(*eng, 0, 12);
    auto ev_def = eng->capture_slot_prefix(0, {3, {2, 12}});
    TEST_ASSERT(ev_def.status == PrefixStoreEvent::Status::saved);
    TEST_ASSERT(be->snapshot_used(1));
    TEST_ASSERT(be->snapshot_cur_pos(1) == 12);
    TEST_ASSERT(be->snapshot_ref(1).ctx == nullptr);  // deferred until flushed
    TEST_ASSERT(NemochonkL1TestAccess::is_deferred(*eng, 1));

    // snapshot_detach(1) flushes live slot 0 to host RAM automatically!
    OwnedSnapshot detached = be->snapshot_detach(1);
    TEST_ASSERT(detached.ctx() != nullptr && detached.buf() != nullptr);
    TEST_ASSERT(detached.cur_pos() == 12);
    TEST_ASSERT(!be->snapshot_used(1));
    TEST_ASSERT(!NemochonkL1TestAccess::is_deferred(*eng, 1));

    // Overwriting a deferred checkpoint owned by slot 0 from slot 1 flushes and displaces it.
    auto ev_def2 = eng->capture_slot_prefix(0, {4, {2, 12}});
    TEST_ASSERT(ev_def2.status == PrefixStoreEvent::Status::saved);
    TEST_ASSERT(NemochonkL1TestAccess::is_deferred(*eng, 1));
    auto adm1 = eng->admit_with_prefix(2, prompt_b, sampler, cold_plan);
    TEST_ASSERT(adm1.status == BatchEngine::AdmitResult::Status::admitted && adm1.slot == 1);
    NemochonkL1TestAccess::simulate_prefill(*eng, 1, 6);
    auto ev_ov = NemochonkL1TestAccess::capture_inline(*eng, 1, {5, {2, 6}});
    TEST_ASSERT(ev_ov.status == PrefixStoreEvent::Status::saved);
    {
        OwnedSnapshot disp2 = be->snapshot_take_displaced(1);
        TEST_ASSERT(disp2.ctx() != nullptr && disp2.cur_pos() == 12);
    }
    eng->retire(0);
    eng->retire(1);

    // 5. Full DiskPrefixCache save -> reload -> snapshot_adopt(63) -> admit_with_prefix round-trip.
    const std::string disk_dir = test_tmp_path("luce_test_nemochonk_l3").string();
    rm_rf(disk_dir);
    {
        DiskCacheConfig dcfg;
        dcfg.cache_dir = disk_dir;
        dcfg.min_tokens = 1;
        DiskPrefixCache disk_w(dcfg, *be);
        TEST_ASSERT(disk_w.init());
        TEST_ASSERT(disk_w.save_async(std::move(detached), prompt_12));
        disk_w.drain();
    }
    {
        DiskCacheConfig dcfg;
        dcfg.cache_dir = disk_dir;
        dcfg.min_tokens = 1;
        DiskPrefixCache disk_r(dcfg, *be);
        TEST_ASSERT(disk_r.init());
        TEST_ASSERT(disk_r.lookup(prompt_12, Checkpoint::of_cache_slot(63)));
        const NemochonkSnapshot & s63 = NemochonkL1TestAccess::snapshot(*eng, 63);
        TEST_ASSERT(!s63.has_tokens);
        TEST_ASSERT(be->snapshot_used(63) && be->snapshot_cur_pos(63) == 12);
        TEST_ASSERT(eng->prefix_checkpoint_restorable({64, 12}));

        // Failed snapshot_adopt must not clobber existing slot 63 and must not free caller ctx/buf.
        ggml_init_params bad_ip{ggml_tensor_overhead() * 4 + 1024, nullptr, true};
        ggml_context * bad_ctx = ggml_init(bad_ip);
        ggml_tensor * bad_t = ggml_new_tensor_1d(bad_ctx, GGML_TYPE_F32, 4);
        ggml_set_name(bad_t, "wrong_tensor");
        ggml_backend_buffer_t bad_buf = ggml_backend_alloc_ctx_tensors(bad_ctx, cpu);
        TEST_ASSERT(!be->snapshot_adopt(63, bad_ctx, bad_buf, 12, 12));
        TEST_ASSERT(be->snapshot_used(63) && be->snapshot_cur_pos(63) == 12);
        ggml_backend_buffer_free(bad_buf);
        ggml_free(bad_ctx);

        // Clear live caches so admit_with_prefix MUST restore from disk-adopted slot 63.
        eng->invalidate_live_slots();
        ggml_backend_buffer_clear(c0.buf, 0);
        ggml_backend_buffer_clear(c1.buf, 0);
        std::vector<int32_t> prompt_14 = prompt_12;
        prompt_14.push_back(13);
        prompt_14.push_back(14);
        PrefixStorePlan l3_plan;
        l3_plan.restore = {64, 12};
        auto res = eng->admit_with_prefix(99, prompt_14, sampler, l3_plan);
        TEST_ASSERT(res.status == BatchEngine::AdmitResult::Status::admitted);
        TEST_ASSERT(res.prefix_store.restored == l3_plan.restore);
        NemochonkCache & rc = NemochonkL1TestAccess::cache(*eng, res.slot);
        TEST_ASSERT(rc.cur_pos == 12);
        TEST_ASSERT(static_cast<uint8_t *>(rc.k[0]->data)[0] == 0x3C);
        TEST_ASSERT(static_cast<uint8_t *>(rc.state[1]->data)[0] == 0x5C);
        TEST_ASSERT(NemochonkL1TestAccess::last_committed_tokens(*eng, res.slot) == prompt_12);
        // Simulate finishing prompt_14 before retiring so L1 retains prompt_14.
        NemochonkL1TestAccess::simulate_prefill(*eng, res.slot, 14);
        eng->retire(res.slot);

        // Next turn extends prompt_12 -> hits L1 (Fast Path B KV-skip) on the same slot!
        std::vector<int32_t> prompt_15 = prompt_14;
        prompt_15.push_back(15);
        static_cast<uint8_t *>(rc.k[0]->data)[0] = 0xDD;  // canary: must not be re-uploaded on KV-skip
        auto res2 = eng->admit_with_prefix(100, prompt_15, sampler, l3_plan);
        TEST_ASSERT(res2.status == BatchEngine::AdmitResult::Status::admitted);
        TEST_ASSERT(res2.slot == res.slot);
        TEST_ASSERT(res2.prefix_store.restored == l3_plan.restore);
        TEST_ASSERT(static_cast<uint8_t *>(rc.k[0]->data)[0] == 0xDD);
        TEST_ASSERT(static_cast<uint8_t *>(rc.state[1]->data)[0] == 0x5C);
        eng->retire(res2.slot);

        // Stale discard_prefix_store must not clear slot 63; matching detach + discard succeeds.
        eng->discard_prefix_store({64, 7});
        TEST_ASSERT(be->snapshot_used(63));
        OwnedSnapshot taken63 = be->snapshot_detach(63);
        TEST_ASSERT(taken63.ctx() != nullptr && !be->snapshot_used(63));
        eng->discard_prefix_store({64, 12});  // already detached: safe no-op cleanup
        TEST_ASSERT(!be->snapshot_used(63));
    }
    rm_rf(disk_dir);

    NemochonkL1TestAccess::teardown_backend(be);
    ggml_backend_free(cpu);
}

TEST_CASE(ServerUnitFixture, test_props_memory_report_emits_live_slots_and_deferred_live_slot) {
    class FakeSlotsBackend final : public ModelBackend {
    public:
        MemoryReport report;
        void print_ready_banner() const override {}
        int context_limit() const override { return 4096; }
        bool park(ParkTarget) override { return false; }
        bool unpark(ParkTarget) override { return false; }
        bool is_target_parked() const override { return false; }
        MemoryReport memory_report() const override { return report; }
        GenerateResult generate_impl(const GenerateRequest &, const DaemonIO & io) override {
            io.emit(-1);
            GenerateResult r;
            r.succeed();
            return r;
        }
        bool snapshot_save(int) override { return false; }
        void snapshot_free(int) override {}
        bool snapshot_used(int) const override { return false; }
        int snapshot_cur_pos(int) const override { return 0; }
        GenerateResult restore_and_generate_impl(int, const GenerateRequest &, const DaemonIO & io) override {
            io.emit(-1);
            GenerateResult r;
            r.succeed();
            return r;
        }
        bool handle_compress(const std::string &, const DaemonIO & io) override {
            io.emit(-1);
            return false;
        }
        void free_drafter() override {}
        void shutdown() override {}
    };

    auto backend = std::make_unique<FakeSlotsBackend>();
    backend->report.available = true;
    backend->report.cache.host = false;
    backend->report.cache.capacity_tokens = 262144;
    backend->report.cache.live_tokens = -1;
    backend->report.cache.kv_bytes = 5368709120ULL;
    backend->report.cache.recurrent_bytes = 113643520ULL;
    backend->report.cache.slots = {
        {0, false, 11100, 262144},
        {1, true, 245, 262144},
    };
    backend->report.snapshots = {
        {0, 11100, 0, false, 44400, 0},
        {1, 8000, 140000000ULL, true, 32000, -1},
    };

    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));
    LuceEngine engine(std::move(backend));
    ServerConfig cfg;
    cfg.prefix_cache_cap = 8;
    HttpServer server(engine, tok, cfg);

    SchedulerTestHarness::publish_memory_report(server);
    const json memory = SchedulerTestHarness::memory_json(server);
    const json & cache = memory.at("cache");
    TEST_ASSERT(cache.contains("slots"));
    TEST_ASSERT(cache.at("slots").size() == 2);
    TEST_ASSERT(cache.at("slots")[0].at("slot") == 0);
    TEST_ASSERT(cache.at("slots")[0].at("busy") == false);
    TEST_ASSERT(cache.at("slots")[0].at("tokens") == 11100);
    TEST_ASSERT(cache.at("slots")[0].at("capacity_tokens") == 262144);
    TEST_ASSERT(cache.at("slots")[1].at("slot") == 1);
    TEST_ASSERT(cache.at("slots")[1].at("busy") == true);
    TEST_ASSERT(cache.at("slots")[1].at("tokens") == 245);

    const json & snaps = memory.at("snapshots").at("slots");
    TEST_ASSERT(snaps.size() == 2);
    TEST_ASSERT(snaps[0].at("live_slot") == 0);
    TEST_ASSERT(snaps[0].at("location") == "device");
    TEST_ASSERT(!snaps[1].contains("live_slot"));
    TEST_ASSERT(snaps[1].at("location") == "host");
}

TEST_CASE(ServerUnitFixture, test_inkling2_2dsd_snapshot_roundtrip_drop_kv_and_rebase) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    TEST_ASSERT(cpu != nullptr);
    if (!cpu) return;

    // 1. Tiny CPU-backed 2DSD Inkling2Weights + Inkling2Cache.
    Inkling2Weights w;
    w.is_loop          = true;
    w.n_layer_phys     = 24;
    w.core_start       = 6;
    w.core_end         = 18;
    w.n_passes         = 3;
    w.n_layer_eff      = 48;
    w.n_embd           = 4;
    w.n_head_kv        = 1;
    w.head_dim         = 4;
    w.sconv_kernel     = 4;
    w.sconv_channels   = 4;
    w.swa_window       = 4;
    w.n_vocab_unpadded = 8;
    w.draft_mode       = Inkling2DraftMode::TwoDSD;
    w.twodsd.loaded    = true;
    w.twodsd.n_layer   = 5;
    w.twodsd.head_dim  = 4;
    w.twodsd.n_head_kv = 1;
    w.layers.resize((size_t) w.n_layer_phys);
    for (int ip = 0; ip < w.n_layer_phys; ++ip) {
        w.layers[(size_t) ip].is_swa = (ip % 4 != 3);  // 18 SWA + 6 Global
    }

    constexpr int kSwaCap = 6;
    constexpr int kMaxCtx = 16;
    auto make_2dsd_cache = [&]() -> Inkling2Cache {
        Inkling2Cache c;
        c.target_backend   = cpu;
        c.kv_type          = GGML_TYPE_F16;
        c.max_ctx          = kMaxCtx;
        c.swa_cap          = kSwaCap;
        c.global_local_cap = kMaxCtx;
        c.tree.active      = true;
        c.tree.n_seq_slots = 1;
        c.tree.n_depths    = w.n_passes;
        c.tree.draft_cap   = kMaxCtx;
        c.tree.planes.resize((size_t) w.n_layer_phys, 1);
        c.tree.prefix_k.resize((size_t) w.n_layer_phys, nullptr);
        c.tree.prefix_v.resize((size_t) w.n_layer_phys, nullptr);
        c.tree.prefix_conv.resize((size_t) w.n_layer_phys, nullptr);
        c.tree.draft_k.resize((size_t) w.twodsd.n_layer, nullptr);
        c.tree.draft_v.resize((size_t) w.twodsd.n_layer, nullptr);

        const size_t n_t = (size_t) w.n_layer_phys * 3 + (size_t) w.twodsd.n_layer * 2 + 4;
        ggml_init_params gp{n_t * ggml_tensor_overhead() + 4096, nullptr, true};
        c.ctx = ggml_init(gp);
        for (int ip = 0; ip < w.n_layer_phys; ++ip) {
            const int P = (ip < w.core_start) ? 1 : (ip < w.core_end ? w.n_passes : c.tree.n_depths);
            const int cap = w.layers[(size_t) ip].is_swa ? kSwaCap : kMaxCtx;
            c.tree.planes[(size_t) ip]      = P;
            c.tree.prefix_k[(size_t) ip]    = ggml_new_tensor_4d(c.ctx, c.kv_type, w.head_dim, cap, w.n_head_kv, P);
            c.tree.prefix_v[(size_t) ip]    = ggml_new_tensor_4d(c.ctx, c.kv_type, w.head_dim, cap, w.n_head_kv, P);
            c.tree.prefix_conv[(size_t) ip] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, w.sconv_kernel - 1, w.sconv_channels, P);
        }
        for (int d = 0; d < w.twodsd.n_layer; ++d) {
            c.tree.draft_k[(size_t) d] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.twodsd.head_dim, kMaxCtx, w.twodsd.n_head_kv);
            c.tree.draft_v[(size_t) d] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.twodsd.head_dim, kMaxCtx, w.twodsd.n_head_kv);
        }
        c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, cpu);
        TEST_ASSERT(c.buf != nullptr);
        ggml_backend_buffer_clear(c.buf, 0);
        return c;
    };

    Inkling2Cache c0 = make_2dsd_cache();
    Inkling2Cache c1 = make_2dsd_cache();

    auto fill_row = [](ggml_tensor * t, int64_t p, int64_t h, int64_t row, uint8_t val) {
        uint8_t * dst = static_cast<uint8_t *>(t->data) +
                        (size_t) p * t->nb[3] + (size_t) h * t->nb[2] + (size_t) row * t->nb[1];
        std::memset(dst, val, (size_t) t->nb[1]);
    };
    auto check_row = [](const ggml_tensor * t, int64_t p, int64_t h, int64_t row, uint8_t val) -> bool {
        const uint8_t * src = static_cast<const uint8_t *>(t->data) +
                              (size_t) p * t->nb[3] + (size_t) h * t->nb[2] + (size_t) row * t->nb[1];
        for (size_t i = 0; i < (size_t) t->nb[1]; ++i) {
            if (src[i] != val) return false;
        }
        return true;
    };
    auto swa_byte = [](int ip, int p, int logical_pos, bool is_v) -> uint8_t {
        return (uint8_t) ((is_v ? 0x80 : 0x00) + ((ip * 7 + p * 13 + logical_pos * 3) & 0x7F));
    };
    auto global_byte = [](int ip, int p, int pos, bool is_v) -> uint8_t {
        return (uint8_t) ((is_v ? 0x90 : 0x10) + ((ip * 5 + p * 11 + pos * 2) & 0x6F));
    };
    auto draft_byte = [](int d, int row, bool is_v) -> uint8_t {
        return (uint8_t) ((is_v ? 0x60 : 0x40) + ((d * 9 + row) & 0x1F));
    };

    // Populate base state at cur_pos = 6, draft_pref_start = 0.
    c0.cur_pos = 6;
    c0.tree.prefix_len = 6;
    c0.tree.draft_pref_start = 0;
    for (int ip = 0; ip < w.n_layer_phys; ++ip) {
        const int P = c0.tree.planes[(size_t) ip];
        for (int p = 0; p < P; ++p) {
            if (w.layers[(size_t) ip].is_swa) {
                for (int pos = 0; pos < 6; ++pos) {
                    fill_row(c0.tree.prefix_k[(size_t) ip], p, 0, pos % kSwaCap, swa_byte(ip, p, pos, false));
                    fill_row(c0.tree.prefix_v[(size_t) ip], p, 0, pos % kSwaCap, swa_byte(ip, p, pos, true));
                }
            } else {
                for (int pos = 0; pos < 6; ++pos) {
                    fill_row(c0.tree.prefix_k[(size_t) ip], p, 0, pos, global_byte(ip, p, pos, false));
                    fill_row(c0.tree.prefix_v[(size_t) ip], p, 0, pos, global_byte(ip, p, pos, true));
                }
            }
            float * pc = reinterpret_cast<float *>(
                static_cast<uint8_t *>(c0.tree.prefix_conv[(size_t) ip]->data) +
                (size_t) p * c0.tree.prefix_conv[(size_t) ip]->nb[2]);
            for (int i = 0; i < (w.sconv_kernel - 1) * w.sconv_channels; ++i) {
                pc[i] = (float) (ip * 10 + p) + (float) i * 0.25f;
            }
        }
    }
    for (int d = 0; d < w.twodsd.n_layer; ++d) {
        for (int r = 0; r < 6; ++r) {
            fill_row(c0.tree.draft_k[(size_t) d], 0, 0, r, draft_byte(d, r, false));
            fill_row(c0.tree.draft_v[(size_t) d], 0, 0, r, draft_byte(d, r, true));
        }
    }
    std::vector<float> logits_6(8, 0.5f);
    logits_6[3] = 7.25f;

    Inkling2Snapshot snap_base;
    TEST_ASSERT(save_inkling2_snapshot(w, c0, cpu, snap_base,
                                       logits_6.data(), (int) logits_6.size(), /*last_tok=*/42));
    TEST_ASSERT(snap_base.used && snap_base.layout_kind == 1);
    TEST_ASSERT(snap_base.cur_pos == 6 && snap_base.swa_rows == 4);
    TEST_ASSERT(snap_base.draft_pref_start == 0 && snap_base.draft_rows == 6);
    TEST_ASSERT(snap_base.prefix_k[0]->ne[1] == 4);  // SWA compacted to swa_window
    TEST_ASSERT(snap_base.prefix_k[3]->ne[1] == 6);  // Global full prefix

    // Advance to cur_pos = 14 (> swa_cap = 6) with ring WRAP:
    //   first_pos = 14 - 4 = 10 -> start_slot = 10 % 6 = 4 -> seg1 = slots {4,5}, seg2 = slots {0,1}.
    // Plant 0xEE canary in Global [0..6) to prove base_snap host memcpy is used!
    c0.cur_pos = 14;
    c0.tree.prefix_len = 14;
    c0.tree.draft_pref_start = 8;  // live_draft_rows = 6
    for (int ip = 0; ip < w.n_layer_phys; ++ip) {
        const int P = c0.tree.planes[(size_t) ip];
        if (w.layers[(size_t) ip].is_swa) {
            std::memset(c0.tree.prefix_k[(size_t) ip]->data, 0xFA, ggml_nbytes(c0.tree.prefix_k[(size_t) ip]));
            std::memset(c0.tree.prefix_v[(size_t) ip]->data, 0xFA, ggml_nbytes(c0.tree.prefix_v[(size_t) ip]));
        }
        for (int p = 0; p < P; ++p) {
            if (w.layers[(size_t) ip].is_swa) {
                for (int pos = 10; pos < 14; ++pos) {
                    fill_row(c0.tree.prefix_k[(size_t) ip], p, 0, pos % kSwaCap, swa_byte(ip, p, pos, false));
                    fill_row(c0.tree.prefix_v[(size_t) ip], p, 0, pos % kSwaCap, swa_byte(ip, p, pos, true));
                }
            } else {
                for (int pos = 0; pos < 6; ++pos) {
                    fill_row(c0.tree.prefix_k[(size_t) ip], p, 0, pos, 0xEE);
                    fill_row(c0.tree.prefix_v[(size_t) ip], p, 0, pos, 0xEE);
                }
                for (int pos = 6; pos < 14; ++pos) {
                    fill_row(c0.tree.prefix_k[(size_t) ip], p, 0, pos, global_byte(ip, p, pos, false));
                    fill_row(c0.tree.prefix_v[(size_t) ip], p, 0, pos, global_byte(ip, p, pos, true));
                }
            }
            float * pc = reinterpret_cast<float *>(
                static_cast<uint8_t *>(c0.tree.prefix_conv[(size_t) ip]->data) +
                (size_t) p * c0.tree.prefix_conv[(size_t) ip]->nb[2]);
            for (int i = 0; i < (w.sconv_kernel - 1) * w.sconv_channels; ++i) {
                pc[i] = (float) (200 + ip * 10 + p) + (float) i * 0.5f;
            }
        }
    }
    for (int d = 0; d < w.twodsd.n_layer; ++d) {
        for (int r = 0; r < 6; ++r) {
            fill_row(c0.tree.draft_k[(size_t) d], 0, 0, r, draft_byte(d, r + 8, false));
            fill_row(c0.tree.draft_v[(size_t) d], 0, 0, r, draft_byte(d, r + 8, true));
        }
    }

    Inkling2Snapshot snap_child;
    TEST_ASSERT(save_inkling2_snapshot(w, c0, cpu, snap_child,
                                       /*logits=*/nullptr, /*n_vocab=*/0, /*last_tok=*/99,
                                       /*base_snap=*/&snap_base));
    TEST_ASSERT(snap_child.cur_pos == 14 && snap_child.swa_rows == 4);
    TEST_ASSERT(snap_child.draft_pref_start == 8 && snap_child.draft_rows == 6);
    TEST_ASSERT(snap_child.prefix_k[0]->ne[1] == 4);
    TEST_ASSERT(snap_child.prefix_k[3]->ne[1] == 14);

    // 3. DiskPrefixCache::layout_of invariance across cur_pos (6 vs 14) and with/without logits.
    class SnapRefBackend final : public ModelBackend {
    public:
        const Inkling2Snapshot * snap = nullptr;
        void print_ready_banner() const override {}
        bool park(ParkTarget) override { return false; }
        bool unpark(ParkTarget) override { return false; }
        bool is_target_parked() const override { return false; }
        GenerateResult generate_impl(const GenerateRequest &, const DaemonIO & io) override {
            io.emit(-1); GenerateResult r; r.succeed(); return r;
        }
        bool snapshot_save(int) override { return false; }
        void snapshot_free(int) override {}
        bool snapshot_used(int slot) const override { return slot == 0 && snap && snap->ctx; }
        int snapshot_cur_pos(int slot) const override { return (slot == 0 && snap) ? snap->cur_pos : 0; }
        SnapshotRef snapshot_ref(int slot) const override {
            SnapshotRef r;
            if (slot == 0 && snap && snap->ctx) {
                r.ctx = snap->ctx;
                r.buf = snap->buf;
                r.cur_pos = snap->cur_pos;
                r.last_tok = snap->last_tok;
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
    auto learn_layout_name = [&](const Inkling2Snapshot & s, const char * tag) -> std::string {
        const std::string ldir = test_tmp_path(tag).string();
        rm_rf(ldir);
        std::string name;
        {
            SnapRefBackend sbe;
            sbe.snap = &s;
            DiskCacheConfig dcfg;
            dcfg.cache_dir = ldir;
            dcfg.min_tokens = 1;
            DiskPrefixCache disk(dcfg, sbe);
            TEST_ASSERT(disk.init());
            disk.learn_layout(Checkpoint::of_cache_slot(0));
            name = disk.layout_name();
        }
        rm_rf(ldir);
        return name;
    };
    const std::string layout_6_logits   = learn_layout_name(snap_base,  "luce_ink2_layout_a");
    const std::string layout_14_nologit = learn_layout_name(snap_child, "luce_ink2_layout_b");
    TEST_ASSERT(!layout_6_logits.empty());
    TEST_ASSERT(layout_6_logits == layout_14_nologit);

    // 4. Restore snap_child into cold cache c1: verify ring scatter, base_snap memcpy (no 0xEE), conv, draft KV.
    auto verify_restored_child = [&](const Inkling2Cache & c) {
        TEST_ASSERT(c.cur_pos == 14 && c.tree.prefix_len == 14 && c.tree.draft_pref_start == 8);
        for (int ip = 0; ip < w.n_layer_phys; ++ip) {
            const int P = c.tree.planes[(size_t) ip];
            for (int p = 0; p < P; ++p) {
                if (w.layers[(size_t) ip].is_swa) {
                    for (int pos = 10; pos < 14; ++pos) {
                        TEST_ASSERT(check_row(c.tree.prefix_k[(size_t) ip], p, 0, pos % kSwaCap, swa_byte(ip, p, pos, false)));
                        TEST_ASSERT(check_row(c.tree.prefix_v[(size_t) ip], p, 0, pos % kSwaCap, swa_byte(ip, p, pos, true)));
                    }
                    // Unused ring slots 2 and 3 remain untouched (0x00).
                    TEST_ASSERT(check_row(c.tree.prefix_k[(size_t) ip], p, 0, 2, 0x00));
                    TEST_ASSERT(check_row(c.tree.prefix_k[(size_t) ip], p, 0, 3, 0x00));
                } else {
                    for (int pos = 0; pos < 14; ++pos) {
                        TEST_ASSERT(check_row(c.tree.prefix_k[(size_t) ip], p, 0, pos, global_byte(ip, p, pos, false)));
                        TEST_ASSERT(check_row(c.tree.prefix_v[(size_t) ip], p, 0, pos, global_byte(ip, p, pos, true)));
                    }
                }
                const float * pc = reinterpret_cast<const float *>(
                    static_cast<const uint8_t *>(c.tree.prefix_conv[(size_t) ip]->data) +
                    (size_t) p * c.tree.prefix_conv[(size_t) ip]->nb[2]);
                for (int i = 0; i < (w.sconv_kernel - 1) * w.sconv_channels; ++i) {
                    TEST_ASSERT(pc[i] == (float) (200 + ip * 10 + p) + (float) i * 0.5f);
                }
            }
        }
        for (int d = 0; d < w.twodsd.n_layer; ++d) {
            for (int r = 0; r < 6; ++r) {
                TEST_ASSERT(check_row(c.tree.draft_k[(size_t) d], 0, 0, r, draft_byte(d, r + 8, false)));
                TEST_ASSERT(check_row(c.tree.draft_v[(size_t) d], 0, 0, r, draft_byte(d, r + 8, true)));
            }
        }
    };

    ggml_backend_buffer_clear(c1.buf, 0);
    TEST_ASSERT(restore_inkling2_snapshot(w, snap_child, c1));
    verify_restored_child(c1);

    // Save a clean full snapshot (no 0xEE canary) to act as kv_source + adopt clone source.
    Inkling2Snapshot snap_kv_full;
    TEST_ASSERT(save_inkling2_snapshot(w, c1, cpu, snap_kv_full,
                                       /*logits=*/nullptr, /*n_vocab=*/0, /*last_tok=*/99));

    // 5. drop_inkling2_snapshot_kv shrinks Global KV to 1-row placeholders; rejects restore without kv_source.
    const size_t full_bytes = snap_child.stored_bytes;
    TEST_ASSERT(drop_inkling2_snapshot_kv(snap_child, w));
    TEST_ASSERT(snap_child.state_only);
    TEST_ASSERT(snap_child.stored_bytes < full_bytes);
    TEST_ASSERT(snap_child.prefix_k[0]->ne[1] == 4);  // SWA preserved
    TEST_ASSERT(snap_child.prefix_k[3]->ne[1] == 1);  // Global shrunk to placeholder
    TEST_ASSERT(snap_child.prefix_v[3]->ne[1] == 1);
    TEST_ASSERT(check_row(snap_child.prefix_k[3], 0, 0, 0, 0x00));

    ggml_backend_buffer_clear(c1.buf, 0);
    TEST_ASSERT(!restore_inkling2_snapshot(w, snap_child, c1));  // rejected without kv_source
    TEST_ASSERT(restore_inkling2_snapshot(w, snap_child, c1, &snap_kv_full));
    verify_restored_child(c1);

    // 6. adopt_inkling2_snapshot: valid cloned ctx/buf succeeds; malformed ctx rejected without freeing caller or clobbering out.
    ggml_init_params cip{ggml_tensor_overhead() * ((size_t) w.n_layer_phys * 3 + (size_t) w.twodsd.n_layer * 2 + 8) + 4096, nullptr, true};
    ggml_context * clone_ctx = ggml_init(cip);
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> clone_pairs;
    for (ggml_tensor * t = ggml_get_first_tensor(snap_kv_full.ctx); t; t = ggml_get_next_tensor(snap_kv_full.ctx, t)) {
        ggml_tensor * dup = ggml_dup_tensor(clone_ctx, t);
        ggml_set_name(dup, t->name);
        clone_pairs.emplace_back(t, dup);
    }
    ggml_backend_buffer_t clone_buf = ggml_backend_alloc_ctx_tensors(clone_ctx, cpu);
    TEST_ASSERT(clone_buf != nullptr);
    for (const auto & pr : clone_pairs) {
        ggml_backend_tensor_copy(pr.first, pr.second);
    }
    Inkling2Snapshot adopted;
    TEST_ASSERT(adopt_inkling2_snapshot(w, c0, clone_ctx, clone_buf, 14, 77, adopted));
    TEST_ASSERT(adopted.used && !adopted.has_tokens && adopted.cur_pos == 14 && adopted.last_tok == 77);

    // Malformed ctx must fail, leave `adopted` intact, and NOT free caller's bad_ctx/bad_buf.
    ggml_init_params bip{ggml_tensor_overhead() * 4 + 1024, nullptr, true};
    ggml_context * bad_ctx = ggml_init(bip);
    ggml_tensor * bad_t = ggml_new_tensor_1d(bad_ctx, GGML_TYPE_I32, 10);
    ggml_set_name(bad_t, "unexpected_tensor");
    ggml_backend_buffer_t bad_buf = ggml_backend_alloc_ctx_tensors(bad_ctx, cpu);
    TEST_ASSERT(bad_buf != nullptr);
    TEST_ASSERT(!adopt_inkling2_snapshot(w, c0, bad_ctx, bad_buf, 14, 55, adopted));
    TEST_ASSERT(adopted.used && adopted.cur_pos == 14 && adopted.last_tok == 77);
    ggml_backend_buffer_free(bad_buf);
    ggml_free(bad_ctx);

    // 7. save_inkling2_snapshot rejects unsynced AR-mutated 2DSD cache.
    {
        Inkling2Snapshot bad_snap;
        c1.tree.tree_synced = false;
        TEST_ASSERT(!save_inkling2_snapshot(w, c1, cpu, bad_snap, nullptr, 0, 99));
        c1.tree.tree_synced = true;
        c1.cur_pos = 15;  // diverges from tree.prefix_len == 14
        TEST_ASSERT(!save_inkling2_snapshot(w, c1, cpu, bad_snap, nullptr, 0, 99));
        c1.cur_pos = 14;
    }

    // 8. rebase_inkling2_draft_window shifts overlapping draft rows and skips disjoint restores.
    {
        // c1 currently has restored_pos=14, draft_pref_start=8 (rows 0..5 correspond to pos 8..13).
        // New prompt_len=16, window=6 => target_start=10 (shift=2, keep_rows=4 -> old rows 2..5 move to 0..3).
        TEST_ASSERT(rebase_inkling2_draft_window(c1, /*restored_pos=*/14, /*prompt_len=*/16, /*window=*/6));
        TEST_ASSERT(c1.tree.draft_pref_start == 10);
        for (int d = 0; d < w.twodsd.n_layer; ++d) {
            for (int r = 0; r < 4; ++r) {
                TEST_ASSERT(check_row(c1.tree.draft_k[(size_t) d], 0, 0, r, draft_byte(d, r + 10, false)));
                TEST_ASSERT(check_row(c1.tree.draft_v[(size_t) d], 0, 0, r, draft_byte(d, r + 10, true)));
            }
        }
        // Disjoint restore: prompt_len=30, window=6 => target_start=24 >= restored_pos=14.
        TEST_ASSERT(rebase_inkling2_draft_window(c1, /*restored_pos=*/14, /*prompt_len=*/30, /*window=*/6));
        TEST_ASSERT(c1.tree.draft_pref_start == 24);
    }

    // 9. Inkling2Backend::memory_report_for reports deferred live_slot vs materialized -1.
    Inkling2Snapshot report_snaps[2];
    report_snaps[0].used = true;
    report_snaps[0].deferred = true;
    report_snaps[0].cur_pos = 14;
    report_snaps[0].live_slot = 2;
    report_snaps[1] = std::move(adopted);
    report_snaps[1].live_slot = 5;  // materialized snapshots always report live_slot == -1
    const auto rep = Inkling2Backend::memory_report_for(c0, report_snaps, 2);
    TEST_ASSERT(rep.available);
    TEST_ASSERT(rep.snapshots.size() == 2);
    TEST_ASSERT(rep.snapshots[0].slot == 0 && rep.snapshots[0].live_slot == 2 &&
                rep.snapshots[0].bytes == 0 && !rep.snapshots[0].host);
    TEST_ASSERT(rep.snapshots[1].slot == 1 && rep.snapshots[1].live_slot == -1 &&
                rep.snapshots[1].bytes == ggml_backend_buffer_get_size(report_snaps[1].buf) &&
                rep.snapshots[1].host);

    free_inkling2_snapshot(report_snaps[1]);
    free_inkling2_snapshot(snap_kv_full);
    free_inkling2_snapshot(snap_child);
    free_inkling2_snapshot(snap_base);
    free_inkling2_cache(c1);
    free_inkling2_cache(c0);
    ggml_backend_free(cpu);
}

TEST_CASE(ServerUnitFixture, test_muse_glimmer_snapshot_drop_kv) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    TEST_ASSERT(cpu != nullptr);
    if (!cpu) return;

    // Tiny Muse Glimmer config: 4 layers (3 SWA + 1 full at il == 3).
    MuseGlimmerWeights w;
    w.n_layer    = 4;
    w.head_dim   = 4;
    w.n_head_kv  = 2;
    w.swa_window = 4;
    w.layers.resize(4);
    for (int il = 0; il < 4; ++il) {
        w.layers[(size_t) il].is_swa = (il % 4 != 3);
    }

    auto verify_drop_layout = [&](bool paged_layout) {
        const int cur_pos = 12;
        const int swa_rows = 4;
        const int feat_rows = paged_layout ? 0 : 4;
        const int n_tensors = w.n_layer * 2 + (paged_layout ? 1 : 2);
        ggml_init_params ip{ggml_tensor_overhead() * (size_t) (n_tensors + 4) + 4096, nullptr, true};
        ggml_context * ctx = ggml_init(ip);

        MuseGlimmerSnapshot snap;
        snap.cur_pos      = cur_pos;
        snap.swa_rows     = swa_rows;
        snap.feat_rows    = feat_rows;
        snap.paged_layout = paged_layout;
        snap.k_snap.assign(4, nullptr);
        snap.v_snap.assign(4, nullptr);
        char name[64];
        for (int il = 0; il < 4; ++il) {
            const int64_t rows = w.layers[(size_t) il].is_swa ? swa_rows : cur_pos;
            if (paged_layout) {
                snap.k_snap[(size_t) il] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, w.head_dim, rows, w.n_head_kv);
                snap.v_snap[(size_t) il] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, w.head_dim, rows, w.n_head_kv);
            } else {
                snap.k_snap[(size_t) il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, (int64_t) w.head_dim * w.n_head_kv, rows);
                snap.v_snap[(size_t) il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, (int64_t) w.head_dim * w.n_head_kv, rows);
            }
            std::snprintf(name, sizeof(name), "snap_muse_k_%d", il);
            ggml_set_name(snap.k_snap[(size_t) il], name);
            std::snprintf(name, sizeof(name), "snap_muse_v_%d", il);
            ggml_set_name(snap.v_snap[(size_t) il], name);
        }
        if (!paged_layout) {
            snap.feat_snap = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, feat_rows);
            ggml_set_name(snap.feat_snap, "snap_muse_feat");
        }
        snap.meta_snap = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kMuseSnapMetaElems);
        ggml_set_name(snap.meta_snap, "snap_muse_meta");

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        TEST_ASSERT(buf != nullptr);
        snap.ctx = ctx;
        snap.buf = buf;

        std::vector<std::vector<uint8_t>> orig_k(3), orig_v(3);
        for (int il = 0; il < 4; ++il) {
            const size_t nk = ggml_nbytes(snap.k_snap[(size_t) il]);
            const size_t nv = ggml_nbytes(snap.v_snap[(size_t) il]);
            std::memset(snap.k_snap[(size_t) il]->data, 0x20 + il, nk);
            std::memset(snap.v_snap[(size_t) il]->data, 0x50 + il, nv);
            if (il < 3) {
                orig_k[(size_t) il].assign(static_cast<uint8_t *>(snap.k_snap[(size_t) il]->data),
                                           static_cast<uint8_t *>(snap.k_snap[(size_t) il]->data) + nk);
                orig_v[(size_t) il].assign(static_cast<uint8_t *>(snap.v_snap[(size_t) il]->data),
                                           static_cast<uint8_t *>(snap.v_snap[(size_t) il]->data) + nv);
            }
        }
        std::vector<uint8_t> orig_feat;
        if (snap.feat_snap) {
            const size_t nf = ggml_nbytes(snap.feat_snap);
            std::memset(snap.feat_snap->data, 0x7E, nf);
            orig_feat.assign(static_cast<uint8_t *>(snap.feat_snap->data),
                             static_cast<uint8_t *>(snap.feat_snap->data) + nf);
        }
        write_muse_snap_meta(snap.meta_snap, cur_pos, swa_rows, feat_rows, paged_layout, false);

        const size_t full_bytes = ggml_backend_buffer_get_size(snap.buf);
        TEST_ASSERT(drop_muse_glimmer_snapshot_kv(snap, w));
        TEST_ASSERT(snap.state_only);
        TEST_ASSERT(ggml_backend_buffer_get_size(snap.buf) < full_bytes);

        // SWA layers preserved byte-exact.
        for (int il = 0; il < 3; ++il) {
            TEST_ASSERT(snap.k_snap[(size_t) il]->ne[1] == swa_rows);
            TEST_ASSERT(snap.v_snap[(size_t) il]->ne[1] == swa_rows);
            TEST_ASSERT(std::memcmp(snap.k_snap[(size_t) il]->data, orig_k[(size_t) il].data(), orig_k[(size_t) il].size()) == 0);
            TEST_ASSERT(std::memcmp(snap.v_snap[(size_t) il]->data, orig_v[(size_t) il].data(), orig_v[(size_t) il].size()) == 0);
        }
        // Full layer (il == 3) shrunk to 1-row zeroed placeholder.
        TEST_ASSERT(snap.k_snap[3]->ne[1] == 1 && snap.v_snap[3]->ne[1] == 1);
        const uint8_t * fk = static_cast<const uint8_t *>(snap.k_snap[3]->data);
        const uint8_t * fv = static_cast<const uint8_t *>(snap.v_snap[3]->data);
        for (size_t i = 0; i < ggml_nbytes(snap.k_snap[3]); ++i) TEST_ASSERT(fk[i] == 0);
        for (size_t i = 0; i < ggml_nbytes(snap.v_snap[3]); ++i) TEST_ASSERT(fv[i] == 0);
        if (!paged_layout) {
            TEST_ASSERT(snap.feat_snap != nullptr);
            TEST_ASSERT(std::memcmp(snap.feat_snap->data, orig_feat.data(), orig_feat.size()) == 0);
        }
        // Meta tensor updated with state_only == 1.
        int32_t meta[kMuseSnapMetaElems] = {};
        ggml_backend_tensor_get(snap.meta_snap, meta, 0, sizeof(meta));
        TEST_ASSERT(meta[0] == kMuseSnapMetaVersion);
        TEST_ASSERT(meta[1] == cur_pos && meta[2] == swa_rows && meta[3] == feat_rows);
        TEST_ASSERT(meta[4] == (paged_layout ? 1 : 0) && meta[5] == 1);
        // Double-drop rejected.
        TEST_ASSERT(!drop_muse_glimmer_snapshot_kv(snap, w));

        free_muse_glimmer_snapshot(snap);
    };

    verify_drop_layout(/*paged_layout=*/false);
    verify_drop_layout(/*paged_layout=*/true);

    ggml_backend_free(cpu);
}

TEST_CASE(ServerUnitFixture, test_kv_cache_granular_control_api) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    TEST_ASSERT(cpu != nullptr);
    if (!cpu) return;

    // 1. DiskPrefixCache layout meta.json + list_entries + granular delete_entries.
    const std::string ddir = test_tmp_path("luce_kv_ctrl_disk").string();
    rm_rf(ddir);
    {
        auto be = NemochonkL1TestAccess::make_backend(cpu, /*max_ctx=*/32);
        NemochonkBatchEngine * eng = dynamic_cast<NemochonkBatchEngine *>(be->batch_engine());
        TEST_ASSERT(eng != nullptr);

        // Populate slot 0 and capture two checkpoints (slots 0 and 1).
        SamplerCfg sampler;
        PrefixStorePlan cold;
        const std::vector<int32_t> p1 = {1, 2, 3, 4, 5, 6, 7, 8};
        const std::vector<int32_t> p2 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        auto adm = eng->admit_with_prefix(1, p2, sampler, cold);
        TEST_ASSERT(adm.status == BatchEngine::AdmitResult::Status::admitted && adm.slot == 0);
        // Busy GPU slot refuses clear_idle_slot.
        TEST_ASSERT(!eng->clear_idle_slot(0));

        NemochonkL1TestAccess::simulate_prefill(*eng, 0, 8);
        auto ev0 = NemochonkL1TestAccess::capture_inline(*eng, 0, {1, {1, 8}});
        TEST_ASSERT(ev0.status == PrefixStoreEvent::Status::saved);
        NemochonkL1TestAccess::simulate_prefill(*eng, 0, 12);
        auto ev1 = NemochonkL1TestAccess::capture_inline(*eng, 0, {2, {2, 12}});
        TEST_ASSERT(ev1.status == PrefixStoreEvent::Status::saved);
        eng->retire(0);

        // Idle GPU slot clears cleanly.
        TEST_ASSERT(NemochonkL1TestAccess::cache(*eng, 0).cur_pos == 12);
        TEST_ASSERT(eng->clear_idle_slot(0));
        TEST_ASSERT(NemochonkL1TestAccess::cache(*eng, 0).cur_pos == 0);

        // Save both checkpoints to DiskPrefixCache with layout meta.json.
        DiskCacheConfig dcfg;
        dcfg.cache_dir = ddir;
        dcfg.min_tokens = 1;
        DiskPrefixCache disk(dcfg, *be);
        disk.set_layout_meta("mistral5-nano", "nemochonk", "q8_0", "q8_0");
        TEST_ASSERT(disk.init());
        disk.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(disk.save(Checkpoint::of_cache_slot(0), p1));
        TEST_ASSERT(disk.save(Checkpoint::of_cache_slot(1), p2));
        disk.drain(5.0);

        // Verify meta.json written inside layout directory.
        const std::string layout = disk.layout_name();
        TEST_ASSERT(!layout.empty());
        const std::string meta_path = ddir + "/" + layout + "/meta.json";
        std::ifstream mf(meta_path);
        TEST_ASSERT(mf.good());
        const json meta_json = json::parse(mf);
        TEST_ASSERT(meta_json.value("model", "") == "mistral5-nano");
        TEST_ASSERT(meta_json.value("arch", "") == "nemochonk");

        // list_entries returns both entries; pin p1 so we can test include_pinned.
        auto entries = disk.list_entries();
        TEST_ASSERT(entries.size() == 2);
        const std::string pinned_rel = disk.pin(p1, true);
        TEST_ASSERT(!pinned_rel.empty());
        const std::string unpinned_rel = disk.file_path(p2);
        TEST_ASSERT(!unpinned_rel.empty());

        // Path traversal is ignored safely.
        auto trav = disk.delete_entries({"../escape.dkv", "/etc/passwd"}, true);
        TEST_ASSERT(trav.deleted == 0 && trav.freed_bytes == 0);

        // Granular delete of unpinned p2 keeps pinned p1 intact.
        auto del_one = disk.delete_entries({unpinned_rel}, false);
        TEST_ASSERT(del_one.deleted == 1 && del_one.freed_bytes > 0);
        TEST_ASSERT(disk.list_entries().size() == 1);

        // Deleting pinned p1 with include_pinned=false skips it; include_pinned=true deletes it.
        auto del_skip = disk.delete_entries({pinned_rel}, false);
        TEST_ASSERT(del_skip.ok && del_skip.deleted == 0 && del_skip.skipped == 1);
        auto del_pin = disk.delete_entries({pinned_rel}, true);
        TEST_ASSERT(del_pin.ok && del_pin.deleted == 1 && del_pin.freed_bytes > 0);
        TEST_ASSERT(del_pin.deleted_paths.size() == 1 && del_pin.deleted_paths[0] == pinned_rel);
        TEST_ASSERT(disk.list_entries().empty());
        // Removing the final .dkv file cleans up meta.json and the empty layout directory.
        TEST_ASSERT(!std::filesystem::exists(ddir + "/" + layout));

        // 2. KvCache::free_ram_slot frees only the selected RAM slot without disk write-back.
        const std::string tok_path = write_deepseek_marker_tokenizer_fixture();
        Tokenizer tok;
        TEST_ASSERT(tok.load_from_gguf(tok_path.c_str()));
        PrefixCache pcache(/*capacity=*/4, tok);
        BackendCheckpoints ckpts(*be);
        auto pins = PrefixPins::open(ddir + "/pins.json", PrefixPins::Limits{});
        SharedPrefixPin pin_entry;
        pin_entry.id = "pin-reconcile";
        pin_entry.tokens = p1;
        pin_entry.source = "learned";
        SharedPrefixPin::File f1;
        f1.layout = layout;
        f1.disk_tokens = static_cast<int>(p1.size());
        f1.path = pinned_rel;
        SharedPrefixPin::File f2;
        f2.layout = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        f2.disk_tokens = static_cast<int>(p1.size());
        f2.path = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.dkv";
        pin_entry.files = {f1, f2};
        pins->add(pin_entry);
        SharedPrefixes shared_cfg(SharedPrefixMode::learn, {});
        KvCache kv(pcache, disk, ckpts, /*disk_keep_max=*/10240, /*disk_min=*/1);
        kv.attach_shared_prefixes(shared_cfg, *pins);
        kv.reconcile_deleted_disk_paths(del_pin.deleted_paths);
        // Unrelated layout path preserved while deleted path is stripped.
        auto remaining_pins = pins->list();
        TEST_ASSERT(remaining_pins.size() == 1 && remaining_pins[0].files.size() == 1);
        TEST_ASSERT(remaining_pins[0].files[0].path == f2.path);
        kv.reconcile_deleted_disk_paths({f2.path});
        TEST_ASSERT(pins->list().empty());

        pcache.confirm_inline_snap(0, 8, p1, /*protect=*/false, /*resident_bytes=*/1024);
        pcache.set_disk_key(0, 8);
        pcache.confirm_inline_snap(1, 12, p2, /*protect=*/false, /*resident_bytes=*/2048);
        pcache.set_pinned(1, true);

        // Staging slot refused.
        TEST_ASSERT(!kv.free_ram_slot(ModelBackend::kMaxSlots - 1, true));
        // Freeing unpinned slot 0 succeeds without writing to disk, leaving slot 1 intact.
        uint64_t freed = 0;
        TEST_ASSERT(kv.free_ram_slot(0, false, &freed));
        TEST_ASSERT(freed > 0);
        TEST_ASSERT(pcache.tokens(0) == 0 && !be->snapshot_used(0));
        TEST_ASSERT(pcache.tokens(1) == 12 && be->snapshot_used(1));
        TEST_ASSERT(disk.list_entries().empty());  // user-freed RAM slot was NOT written to disk
        // Pinned slot 1 refused when include_pinned=false, freed when include_pinned=true.
        TEST_ASSERT(!kv.free_ram_slot(1, false));
        freed = 0;
        TEST_ASSERT(kv.free_ram_slot(1, true, &freed));
        TEST_ASSERT(freed > 0);
        TEST_ASSERT(pcache.tokens(1) == 0 && !be->snapshot_used(1));

        // Exact-cache hole reuse: clearing exact slot B lets the next capture fill B without evicting A.
        PrefixCache exact_pc(/*capacity=*/4, tok);
        exact_pc.init_full_cache(2);
        const int sA = exact_pc.prepare_full_snap(p1);
        exact_pc.confirm_full_snap(sA, p1, 64);
        const int sB = exact_pc.prepare_full_snap(p2);
        exact_pc.confirm_full_snap(sB, p2, 64);
        TEST_ASSERT(sA != sB && exact_pc.invalidate_exact_slot(sB));
        const std::vector<int32_t> p3 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        const int sC = exact_pc.prepare_full_snap(p3);
        TEST_ASSERT(sC == sB);
        exact_pc.confirm_full_snap(sC, p3, 64);
        TEST_ASSERT(exact_pc.lookup_full(p1).first == sA);

        NemochonkL1TestAccess::teardown_backend(be);
    }
    rm_rf(ddir);
    ggml_backend_free(cpu);
}

TEST_CASE(ServerUnitFixture, test_server_status_foreground_background_tracking) {
    static_assert(!std::is_copy_constructible_v<ClientRequestGuard>);
    static_assert(!std::is_move_constructible_v<ClientRequestGuard>);
    ServerStatus status;
    json j0 = status.to_json();
    TEST_ASSERT(j0["foreground_active_requests"] == 0);
    TEST_ASSERT(j0["background_active_requests"] == 0);
    TEST_ASSERT(j0["foreground_idle_s"].is_null());

    {
        ClientRequestGuard bg(status, /*background=*/true);
        json j1 = status.to_json();
        TEST_ASSERT(j1["foreground_active_requests"] == 0);
        TEST_ASSERT(j1["background_active_requests"] == 1);
        TEST_ASSERT(j1["foreground_idle_s"].is_null());
    }
    json j2 = status.to_json();
    TEST_ASSERT(j2["background_active_requests"] == 0);
    TEST_ASSERT(j2["foreground_idle_s"].is_null());

    {
        ClientRequestGuard fg(status, /*background=*/false);
        json j3 = status.to_json();
        TEST_ASSERT(j3["foreground_active_requests"] == 1);
        TEST_ASSERT(j3["foreground_idle_s"].get<double>() == 0.0);
    }
    json j4 = status.to_json();
    TEST_ASSERT(j4["foreground_active_requests"] == 0);
    TEST_ASSERT(j4["foreground_idle_s"].is_number());
    TEST_ASSERT(j4["foreground_idle_s"].get<double>() >= 0.0);
}

TEST_CASE(ServerUnitFixture, test_evict_prefers_background_and_small_over_graced_large_leaf) {
    // Older foreground leaf (idx 0) vs newer background leaf (idx 1): background goes first.
    std::vector<std::vector<int32_t>> ids = {{1, 1}, {2, 2}};
    std::vector<bool> protect = {false, false};
    std::vector<bool> bg = {false, true};
    TEST_ASSERT(luce::common::select_inline_evict_victim(
        {&ids[0], &ids[1]}, &protect, -1, nullptr, &bg, nullptr) == 1);

    // Older large foreground leaf with grace vs newer much-smaller foreground leaf (<= 1/4 size):
    // small leaf goes first.
    std::vector<int32_t> big(100, 1);
    std::vector<int32_t> small_v(20, 2);
    std::vector<bool> no_bg = {false, false};
    std::vector<int> grace = {2, 0};
    TEST_ASSERT(luce::common::select_inline_evict_victim(
        {&big, &small_v}, &protect, -1, nullptr, &no_bg, &grace) == 1);

    // Once grace reaches 0, normal oldest-first LRU applies.
    std::vector<int> no_grace = {0, 0};
    TEST_ASSERT(luce::common::select_inline_evict_victim(
        {&big, &small_v}, &protect, -1, nullptr, &no_bg, &no_grace) == 0);
}

TEST_CASE(ServerUnitFixture, test_prefix_cache_hold_slot_prevents_eviction) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(2, tokenizer);
    TEST_ASSERT(!cache.disabled());

    std::vector<int32_t> p1 = {1, 100, 4, 101};
    std::vector<int32_t> p2 = {2, 200, 4, 201};
    std::vector<int32_t> p3 = {3, 300, 4, 301};

    auto r1 = cache.reserve_inline_snap(p1, 0, false, (int)p1.size());
    TEST_ASSERT(r1.active());
    const int s1 = r1.slot();
    TEST_ASSERT(r1.commit(p1));

    auto r2 = cache.reserve_inline_snap(p2, 0, false, (int)p2.size());
    TEST_ASSERT(r2.active());
    const int s2 = r2.slot();
    TEST_ASSERT(r2.commit(p2));

    // Hold s1 (oldest leaf): evicting for p3 must pick s2 instead.
    cache.hold_slot(s1);
    auto r3 = cache.reserve_inline_snap(p3, 0, false, (int)p3.size());
    TEST_ASSERT(r3.active());
    TEST_ASSERT(r3.slot() == s2);
    TEST_ASSERT(r3.commit(p3));
    cache.release_slot(s1);

    TEST_ASSERT(cache.lookup(p1).first == s1);

    // Resident-budget eviction must never evict a held slot and must prefer
    // background entries ahead of older foreground entries.
    PrefixCache budgeted(4, tokenizer);
    budgeted.set_max_resident_bytes(200);
    auto est100 = [](int) -> size_t { return 100; };
    std::vector<int32_t> fg = {10, 100, 4, 101};
    std::vector<int32_t> bg_p = {20, 200, 4, 201};
    std::vector<int32_t> third = {30, 300, 4, 301};
    auto rfg = budgeted.reserve_inline_snap(fg, 0, false, (int)fg.size(), -1, est100,
                                            0, 0, false, -1, nullptr, true, /*background=*/false);
    TEST_ASSERT(rfg.active());
    const int s_fg = rfg.slot();
    TEST_ASSERT(rfg.commit(fg, 100, false));

    auto rbg = budgeted.reserve_inline_snap(bg_p, 0, false, (int)bg_p.size(), -1, est100,
                                            0, 0, false, -1, nullptr, true, /*background=*/true);
    TEST_ASSERT(rbg.active());
    const int s_bg = rbg.slot();
    TEST_ASSERT(rbg.commit(bg_p, 100, false));

    // Budget is full (200/200) with free slots remaining: pick_single must evict
    // the newer background entry instead of the older foreground entry.
    auto r3b = budgeted.reserve_inline_snap(third, 0, false, (int)third.size(), -1, est100,
                                            0, 0, false, -1, nullptr, true, /*background=*/false);
    TEST_ASSERT(r3b.active());
    TEST_ASSERT(r3b.slot() == s_bg);
    TEST_ASSERT(r3b.commit(third, 100, false));
    TEST_ASSERT(budgeted.lookup(fg).first == s_fg);

    // Holding s_fg prevents pick_single from evicting it even when it is oldest foreground.
    budgeted.hold_slot(s_fg);
    std::vector<int32_t> fourth = {40, 400, 4, 401};
    auto r4b = budgeted.reserve_inline_snap(fourth, 0, false, (int)fourth.size(), -1, est100,
                                            0, 0, false, -1, nullptr, true, /*background=*/false);
    TEST_ASSERT(r4b.active());
    TEST_ASSERT(r4b.slot() != s_fg);
    TEST_ASSERT(r4b.commit(fourth, 100, false));
    budgeted.release_slot(s_fg);
    TEST_ASSERT(budgeted.lookup(fg).first == s_fg);

    // Superseded-ancestor pruning must not erase a live-held ancestor slot.
    PrefixCache prune_pc(4, tokenizer);
    std::vector<int32_t> anc0 = {1, 2};
    std::vector<int32_t> anc1 = {1, 2, 3, 4};
    std::vector<int32_t> anc2 = {1, 2, 3, 4, 5, 6};
    std::vector<int32_t> tip  = {1, 2, 3, 4, 5, 6, 7, 8};
    prune_pc.confirm_inline_snap(0, (int)anc0.size(), anc0, false, 10);
    prune_pc.confirm_inline_snap(1, (int)anc1.size(), anc1, false, 10);
    prune_pc.confirm_inline_snap(2, (int)anc2.size(), anc2, false, 10);
    prune_pc.confirm_inline_snap(3, (int)tip.size(),  tip,  false, 10);
    prune_pc.hold_slot(1);
    const auto pruned = prune_pc.prune_superseded_ancestors(3);
    TEST_ASSERT(std::find(pruned.begin(), pruned.end(), 1) == pruned.end());
    TEST_ASSERT(prune_pc.tokens(1) == (int)anc1.size());
    prune_pc.release_slot(1);

    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_cancelled_reservation_does_not_age_evict_grace) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    PrefixCache cache(2, tokenizer);
    // Large foreground leaf (len=10000 -> evict_grace = 1) vs tiny foreground leaf (len=100 <= 1/4).
    std::vector<int32_t> big(10000, 10);
    big.front() = 1;
    big.back() = 4;
    std::vector<int32_t> small_p(100, 20);
    small_p.front() = 2;
    small_p.back() = 4;

    auto r_big = cache.reserve_inline_snap(big, 0, false, (int)big.size());
    TEST_ASSERT(r_big.active());
    const int s_big = r_big.slot();
    TEST_ASSERT(r_big.commit(big));

    auto r_small = cache.reserve_inline_snap(small_p, 0, false, (int)small_p.size());
    TEST_ASSERT(r_small.active());
    const int s_small = r_small.slot();
    TEST_ASSERT(r_small.commit(small_p));

    // Repeated cancelled reservations must never decrement s_big's evict_grace.
    for (int i = 0; i < 4; ++i) {
        std::vector<int32_t> tmp(100, 30 + i);
        tmp.front() = 3 + i;
        tmp.back() = 4;
        auto r = cache.reserve_inline_snap(tmp, 0, false, (int)tmp.size());
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.slot() == s_small);
        r.cancel();
    }

    // First committed eviction still spares s_big (grace 1 -> 0) and evicts s_small.
    std::vector<int32_t> c1(100, 50);
    c1.front() = 50;
    c1.back() = 4;
    auto r_c1 = cache.reserve_inline_snap(c1, 0, false, (int)c1.size());
    TEST_ASSERT(r_c1.active());
    TEST_ASSERT(r_c1.slot() == s_small);
    TEST_ASSERT(r_c1.commit(c1));
    // Inspect without lookup() so s_big stays at the LRU head (oldest) with grace == 0.
    TEST_ASSERT(cache.tokens(s_big) == (int)big.size());

    // Grace is now 0, so the next eviction uses oldest-first LRU and evicts s_big.
    std::vector<int32_t> c2(100, 60);
    c2.front() = 60;
    c2.back() = 4;
    auto r_c2 = cache.reserve_inline_snap(c2, 0, false, (int)c2.size());
    TEST_ASSERT(r_c2.active());
    TEST_ASSERT(r_c2.slot() == s_big);
    TEST_ASSERT(r_c2.commit(c2));
    TEST_ASSERT(cache.lookup(c1).first == s_small);
    TEST_ASSERT(cache.lookup(c2).first == s_big);

    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_followup_and_post_decode_capture_preserve_background) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    // Part A: plan_post_decode_capture(..., background=true) is evicted before older foreground.
    {
        auto backend = std::make_unique<DiskPayloadBackend>();
        DiskPayloadBackend & raw_backend = *backend;
        PrefixSnapshotEngine batch_engine;
        LuceEngine engine(std::move(backend));
        ServerConfig cfg;
        cfg.prefix_cache_cap = 2;
        cfg.concurrent_prefix_cache = true;
        HttpServer server(engine, tokenizer, cfg);
        BackendCheckpoints checkpoints(raw_backend);
        EngineCheckpoints engine_checkpoints(batch_engine, checkpoints);
        KvCache & kv = SchedulerTestHarness::kv_cache(server);
        kv.attach_engine(engine_checkpoints);
        PrefixCache & pc = SchedulerTestHarness::prefix_cache(server);

        std::vector<int32_t> fg = {1, 100, 3, 101};
        raw_backend.slots[0] = DiskPayloadBackend::make((int)fg.size());
        pc.confirm_inline_snap(0, (int)fg.size(), fg, /*protect=*/false, 64);

        std::vector<int32_t> bg_full = {2, 200, 3, 201, 202, 203};
        auto post = kv.plan_post_decode_capture(
            bg_full, /*prompt_len=*/3, /*keep_slot=*/-1, /*background=*/true);
        TEST_ASSERT(post.active());
        const int post_slot = EngineCheckpoints::of(post.ticket().checkpoint).cache_slot();
        TEST_ASSERT(post_slot != 0);
        raw_backend.slots[post_slot] = DiskPayloadBackend::make((int)bg_full.size());
        PrefixStoreEvent ev;
        ev.ticket = post.ticket();
        ev.status = PrefixStoreEvent::Status::saved;
        ev.bytes = 96;
        kv.captured(post, ev, bg_full, DiskPrefixCacheMode::Off, {}, /*trim=*/false);

        std::vector<int32_t> fg2 = {9, 900, 3, 901};
        auto est64 = [](int) -> size_t { return 64; };
        auto r = pc.reserve_inline_snap(fg2, 0, false, (int)fg2.size(), -1, est64);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.slot() == post_slot);
        TEST_ASSERT(r.commit(fg2, 64, false));
        TEST_ASSERT(pc.lookup(fg).first == 0);
    }

    // Part B: plan_followup_capture(..., background=true) is evicted before older foreground.
    {
        auto backend = std::make_unique<DiskPayloadBackend>();
        DiskPayloadBackend & raw_backend = *backend;
        PrefixSnapshotEngine batch_engine;
        LuceEngine engine(std::move(backend));
        ServerConfig cfg;
        cfg.prefix_cache_cap = 3;
        cfg.concurrent_prefix_cache = true;
        HttpServer server(engine, tokenizer, cfg);
        BackendCheckpoints checkpoints(raw_backend);
        EngineCheckpoints engine_checkpoints(batch_engine, checkpoints);
        KvCache & kv = SchedulerTestHarness::kv_cache(server);
        kv.attach_engine(engine_checkpoints);
        PrefixCache & pc = SchedulerTestHarness::prefix_cache(server);

        std::vector<int32_t> fg = {1, 100, 3, 101};
        raw_backend.slots[0] = DiskPayloadBackend::make((int)fg.size());
        pc.confirm_inline_snap(0, (int)fg.size(), fg, /*protect=*/false, 64);

        // Slot 1: background base prefix (ancestor of the follow-up capture).
        std::vector<int32_t> bg_prompt = {2, 200, 3, 201, 4, 202, 2, 3, 203, 4};
        auto est64 = [](int) -> size_t { return 64; };
        auto r_base = pc.reserve_inline_snap(
            bg_prompt, 0, false, /*forced_cut=*/3, -1, est64,
            0, 0, false, -1, nullptr, true, /*background=*/true);
        TEST_ASSERT(r_base.active());
        const int base_slot = r_base.slot();
        raw_backend.slots[base_slot] = DiskPayloadBackend::make(3);
        TEST_ASSERT(r_base.commit(bg_prompt, 48, false));

        auto followup = kv.plan_followup_capture(
            bg_prompt, /*committed_tokens=*/3, base_slot, /*background=*/true);
        TEST_ASSERT(followup.active());
        const int fu_slot = EngineCheckpoints::of(followup.ticket().checkpoint).cache_slot();
        TEST_ASSERT(fu_slot != 0 && fu_slot != base_slot);
        raw_backend.slots[fu_slot] = DiskPayloadBackend::make(followup.ticket().checkpoint.tokens);
        PrefixStoreEvent ev;
        ev.ticket = followup.ticket();
        ev.status = PrefixStoreEvent::Status::saved;
        ev.bytes = 128;
        kv.captured(followup, ev, bg_prompt, DiskPrefixCacheMode::Off, {}, /*trim=*/false);

        // Slot 1 is a strict ancestor of fu_slot, so the leaf candidates are
        // slot 0 (older foreground) and fu_slot (newer background). fu_slot must go first.
        std::vector<int32_t> fg2 = {9, 900, 3, 901};
        auto r = pc.reserve_inline_snap(fg2, 0, false, (int)fg2.size(), -1, est64);
        TEST_ASSERT(r.active());
        TEST_ASSERT(r.slot() == fu_slot);
        TEST_ASSERT(r.commit(fg2, 64, false));
        TEST_ASSERT(pc.lookup(fg).first == 0);
    }

    unlink(path.c_str());
}

#if !defined(_WIN32)
TEST_CASE(ServerUnitFixture, test_scheduler_bg_fairness_and_partial_prefill_on_disconnect) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    // Part A: foreground prefill runs ahead of background, but once background
    // starves for kShortFirstSteps (4) prefill steps it runs before foreground ends.
    {
        struct FairnessEngine final : BatchEngine {
            std::mutex mu;
            std::condition_variable cv;
            struct Slot {
                bool active = false;
                int prompt_len = 0;
                int pos = 0;
                bool is_primer = false;
                bool is_bg = false;
            };
            Slot slots[3];
            bool hold_primer = true;
            bool primer_entered = false;
            std::vector<int> non_primer_steps;  // 0 = fg, 1 = bg

            int slot_count() const override { return 3; }
            int max_context() const override { return 128; }
            bool token_is_eos(int32_t token) const override { return token == 2; }
            StepPlanLimits step_plan_limits(int) const override { return {1, 4, 4, 4}; }
            AdmitResult admit(uint64_t, const std::vector<int32_t> & prompt,
                              const SamplerCfg &) override {
                std::lock_guard<std::mutex> lk(mu);
                for (int i = 0; i < 3; ++i) {
                    if (!slots[i].active) {
                        slots[i].active = true;
                        slots[i].prompt_len = (int)prompt.size();
                        slots[i].pos = 0;
                        slots[i].is_primer = (prompt.size() == 2);
                        slots[i].is_bg = (prompt.size() == 16);
                        AdmitResult r;
                        r.status = AdmitResult::Status::admitted;
                        r.slot = i;
                        return r;
                    }
                }
                return {AdmitResult::Status::busy, -1, {}};
            }
            StepResult step(const StepPlan & plan) override {
                std::unique_lock<std::mutex> lk(mu);
                StepResult res;
                for (const auto & d : plan.decode) res.decode.push_back({d.slot, 2, false, {}});
                for (const auto & sl : plan.prefills) {
                    auto & s = slots[sl.slot];
                    if (s.is_primer) {
                        primer_entered = true;
                        cv.notify_all();
                        cv.wait(lk, [&] { return !hold_primer; });
                    } else {
                        non_primer_steps.push_back(s.is_bg ? 1 : 0);
                    }
                    s.pos = std::min(s.prompt_len, s.pos + sl.max_tokens);
                    PrefillOutput out;
                    out.slot = sl.slot;
                    if (s.pos >= s.prompt_len) {
                        out.status = PrefillOutput::Status::completed;
                        out.token = 2;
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
                slots[slot] = Slot{};
                cv.notify_all();
            }
        };
        struct FairnessBackend final : DiskPayloadBackend {
            FairnessEngine engine;
            BatchEngine * batch_engine() override { return &engine; }
        };

        auto backend_owner = std::make_unique<FairnessBackend>();
        FairnessBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config;
        config.arch = "qwen35";
        config.max_ctx = 128;
        config.prefix_cache_cap = 0;
        config.admission_coalesce_ms = 0;
        HttpServer server(engine, tokenizer, config);

        auto make_job = [&](std::vector<int32_t> prompt, bool bg, const char * id, int (&fds)[2]) {
            TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
            auto job = std::make_unique<ServerJob>();
            job->fd = fds[0];
            job->req.format = ApiFormat::OPENAI_CHAT;
            job->req.prompt_tokens = std::move(prompt);
            job->req.max_output = 1;
            job->req.stream = false;
            job->req.background = bg;
            job->req.model = "scheduler-test";
            job->req.response_id = id;
            return job;
        };
        int f0[2]{-1, -1}, f1[2]{-1, -1}, f2[2]{-1, -1};
        auto j_primer = make_job({1, 100}, false, "primer", f0);
        auto j_bg = make_job(std::vector<int32_t>(16, 200), true, "bg", f1);
        auto j_fg = make_job(std::vector<int32_t>(24, 300), false, "fg", f2);

        std::thread sched([&] { SchedulerTestHarness::run(server, backend.engine); });
        SchedulerTestHarness::enqueue(server, j_primer.get());
        {
            std::unique_lock<std::mutex> lk(backend.engine.mu);
            TEST_ASSERT(backend.engine.cv.wait_for(lk, std::chrono::seconds(5),
                [&] { return backend.engine.primer_entered; }));
        }
        // Enqueue background before foreground while primer is paused in step(),
        // so both enter the scheduler cohort together on the very next tick.
        SchedulerTestHarness::enqueue(server, j_bg.get());
        SchedulerTestHarness::enqueue(server, j_fg.get());
        {
            std::lock_guard<std::mutex> lk(backend.engine.mu);
            backend.engine.hold_primer = false;
            backend.engine.cv.notify_all();
        }
        for (ServerJob * j : {j_primer.get(), j_bg.get(), j_fg.get()}) {
            std::unique_lock<std::mutex> lk(j->mu);
            TEST_ASSERT(j->cv.wait_for(lk, std::chrono::seconds(5), [&] { return j->done; }));
        }
        SchedulerTestHarness::stop(server);
        sched.join();
        for (int fd : {f0[0], f0[1], f1[0], f1[1], f2[0], f2[1]}) close(fd);

        const auto & steps = backend.engine.non_primer_steps;
        TEST_ASSERT(steps.size() == 10);  // 6 fg chunks + 4 bg chunks
        // Foreground takes the first 4 steps (priority over background).
        TEST_ASSERT(steps[0] == 0 && steps[1] == 0 && steps[2] == 0 && steps[3] == 0);
        // After kShortFirstSteps (4) starved steps, background runs BEFORE foreground finishes!
        TEST_ASSERT(steps[4] == 1);
        auto last_fg = std::find(steps.rbegin(), steps.rend(), 0);
        TEST_ASSERT(last_fg != steps.rend());
        const size_t last_fg_idx = (size_t)(steps.rend() - 1 - last_fg);
        TEST_ASSERT(4u < last_fg_idx);
    }

    // Part B: disconnecting mid-prefill captures partial KV progress via
    // slot_prefilled_tokens() + capture_slot_prefix() and restores it on the next request.
    {
        struct PartialEngine final : BatchEngine {
            DiskPayloadBackend & backend;
            std::mutex mu;
            ServerJob * disconnect_on_chunk1 = nullptr;
            bool active = false;
            int prompt_len = 0;
            int pos = 0;
            int capture_calls = 0;
            int captured_tokens = 0;
            int restored_on_second = 0;
            int admits = 0;

            explicit PartialEngine(DiskPayloadBackend & b) : backend(b) {}
            int slot_count() const override { return 2; }
            int max_context() const override { return 8192; }
            bool supports_prefix_store() const override { return true; }
            bool prefix_store_in_backend_snapshots() const override { return true; }
            size_t estimate_prefix_store_bytes(int) const override { return 256; }
            bool token_is_eos(int32_t token) const override { return token == 2; }
            StepPlanLimits step_plan_limits(int) const override { return {1, 2500, 2500, 2500}; }
            int slot_prefilled_tokens(int slot) const override {
                return (slot == 0 && active && pos > 0 && pos < prompt_len) ? pos : 0;
            }
            PrefixStoreEvent capture_slot_prefix(int slot, PrefixCaptureTicket ticket) override {
                std::lock_guard<std::mutex> lk(mu);
                PrefixStoreEvent ev;
                ev.ticket = ticket;
                if (slot != 0 || !active || ticket.checkpoint.tokens != pos) {
                    ev.status = PrefixStoreEvent::Status::failed;
                    return ev;
                }
                const int idx = (int)ticket.checkpoint.id - 1;
                backend.slots[idx] = DiskPayloadBackend::make(pos);
                ev.status = PrefixStoreEvent::Status::saved;
                ev.bytes = 256;
                ++capture_calls;
                captured_tokens = pos;
                return ev;
            }
            AdmitResult admit(uint64_t id, const std::vector<int32_t> & p,
                              const SamplerCfg & s) override {
                return admit_with_prefix(id, p, s, {});
            }
            AdmitResult admit_with_prefix(uint64_t, const std::vector<int32_t> & prompt,
                                          const SamplerCfg &, const PrefixStorePlan & plan) override {
                std::lock_guard<std::mutex> lk(mu);
                if (active) return {AdmitResult::Status::busy, -1, {}};
                active = true;
                prompt_len = (int)prompt.size();
                pos = 0;
                ++admits;
                AdmitResult r;
                r.status = AdmitResult::Status::admitted;
                r.slot = 0;
                if (plan.restore.valid()) {
                    r.prefix_store.restored = plan.restore;
                    pos = plan.restore.tokens;
                    if (admits == 2) restored_on_second = plan.restore.tokens;
                }
                return r;
            }
            StepResult step(const StepPlan & plan) override {
                std::lock_guard<std::mutex> lk(mu);
                StepResult res;
                for (const auto & d : plan.decode) res.decode.push_back({d.slot, 2, false, {}});
                for (const auto & sl : plan.prefills) {
                    pos = std::min(prompt_len, pos + sl.max_tokens);
                    PrefillOutput out;
                    out.slot = sl.slot;
                    if (pos >= prompt_len) {
                        out.status = PrefillOutput::Status::completed;
                        out.token = 2;
                    } else {
                        out.status = PrefillOutput::Status::advanced;
                        if (disconnect_on_chunk1) {
                            disconnect_on_chunk1->client_disconnected.store(
                                true, std::memory_order_release);
                            disconnect_on_chunk1 = nullptr;
                        }
                    }
                    res.prefills.push_back(std::move(out));
                }
                return res;
            }
            void retire(int) override {
                std::lock_guard<std::mutex> lk(mu);
                active = false;
                pos = 0;
                prompt_len = 0;
            }
            void discard_prefix_store(PrefixStoreRef cp) override { backend.drop((int)cp.id - 1); }
        };
        struct PartialBackend final : DiskPayloadBackend {
            PartialEngine engine{*this};
            BatchEngine * batch_engine() override { return &engine; }
        };

        auto backend_owner = std::make_unique<PartialBackend>();
        PartialBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config;
        config.arch = "qwen35";
        config.max_ctx = 8192;
        config.prefix_cache_cap = 4;
        config.concurrent_prefix_cache = true;
        config.concurrent_prefix_cache_max_bytes = 65536;
        config.admission_coalesce_ms = 0;
        HttpServer server(engine, tokenizer, config);

        std::vector<int32_t> long_prompt(5000);
        for (size_t i = 0; i < long_prompt.size(); ++i) {
            long_prompt[i] = 100 + (int32_t)(i % 50);
        }
        long_prompt.front() = 1;
        long_prompt.back() = 4;

        int f1[2]{-1, -1}, f2[2]{-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, f1) == 0);
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, f2) == 0);
        auto j1 = std::make_unique<ServerJob>();
        j1->fd = f1[0];
        j1->req.format = ApiFormat::OPENAI_CHAT;
        j1->req.prompt_tokens = long_prompt;
        j1->req.max_output = 1;
        j1->req.stream = false;
        j1->req.model = "scheduler-test";
        j1->req.response_id = "partial-abort";
        backend.engine.disconnect_on_chunk1 = j1.get();

        std::thread sched([&] { SchedulerTestHarness::run(server, backend.engine); });
        SchedulerTestHarness::enqueue(server, j1.get());
        {
            std::unique_lock<std::mutex> lk(j1->mu);
            TEST_ASSERT(j1->cv.wait_for(lk, std::chrono::seconds(5), [&] { return j1->done; }));
        }

        TEST_ASSERT(backend.engine.capture_calls == 1);
        TEST_ASSERT(backend.engine.captured_tokens == 2500);
        TEST_ASSERT(SchedulerTestHarness::prefix_cache(server).fast_cached_prefix_len(long_prompt) == 2500);

        // Second request with the same prompt must restore the 2500-token partial capture.
        auto j2 = std::make_unique<ServerJob>();
        j2->fd = f2[0];
        j2->req.format = ApiFormat::OPENAI_CHAT;
        j2->req.prompt_tokens = long_prompt;
        j2->req.max_output = 1;
        j2->req.stream = false;
        j2->req.model = "scheduler-test";
        j2->req.response_id = "partial-restore";
        SchedulerTestHarness::enqueue(server, j2.get());
        {
            std::unique_lock<std::mutex> lk(j2->mu);
            TEST_ASSERT(j2->cv.wait_for(lk, std::chrono::seconds(5), [&] { return j2->done; }));
        }
        TEST_ASSERT(backend.engine.restored_on_second == 2500);

        SchedulerTestHarness::stop(server);
        sched.join();
        for (int fd : {f1[0], f1[1], f2[0], f2[1]}) close(fd);
    }

    unlink(path.c_str());
}

#endif  // #if !defined(_WIN32)

TEST_CASE(ServerUnitFixture, test_zero_entropy_spec_exact_and_monotone) {
    using namespace luce::common;

    // 1. Empirical distribution exactness of exponential race: Pr[z = i] == p_i.
    const std::vector<std::pair<float, int>> dist = {
        {0.45f, 10}, {0.25f, 20}, {0.15f, 30}, {0.10f, 40}, {0.05f, 50},
    };
    int counts[6] = {0, 0, 0, 0, 0, 0};
    constexpr int kTrials = 100000;
    for (int t = 0; t < kTrials; ++t) {
        const int32_t tok = ze_sample_distribution(dist, 0x123456789ABCDEFULL, static_cast<uint64_t>(t));
        int idx = 5;
        for (int k = 0; k < 5; ++k) {
            if (dist[(size_t)k].second == tok) { idx = k; break; }
        }
        counts[idx]++;
    }
    TEST_ASSERT(counts[5] == 0);
    for (int k = 0; k < 5; ++k) {
        const double emp = static_cast<double>(counts[k]) / static_cast<double>(kTrials);
        TEST_ASSERT(std::fabs(emp - static_cast<double>(dist[(size_t)k].first)) < 0.006);
    }

    // 2. Phi_beta preserves the exact exponential-race maximizer and normalizes to 1.
    for (uint64_t seed = 1; seed <= 500; ++seed) {
        const int32_t expected_top = ze_sample_distribution(dist, seed, 42ULL);
        std::vector<std::pair<float, int32_t>> cands;
        for (const auto & e : dist) {
            cands.push_back({std::log(e.first), e.second});
        }
        ze_transform_draft_log_probs(cands, seed, 42ULL, 0.25f);
        double prob_sum = 0.0;
        float best_lp = -1e30f;
        int32_t best_id = -1;
        for (const auto & c : cands) {
            TEST_ASSERT(std::isfinite(c.first) && c.first <= 1e-5f);
            prob_sum += std::exp(static_cast<double>(c.first));
            if (c.first > best_lp) { best_lp = c.first; best_id = c.second; }
        }
        TEST_ASSERT(std::fabs(prob_sum - 1.0) < 1e-5);
        TEST_ASSERT(best_id == expected_top);
    }

    // 3. Exact ZE tree verification matches standalone exponential-race target rollout.
    DDTree tree;
    tree.n_nodes = 4;
    tree.token_ids = {10, 20, 30, 40};
    tree.depths    = {1,  1,  2,  2};
    tree.parents   = {-1, 0, 0, 1, 2};
    tree.child_maps.resize(5);
    tree.child_maps[0][10] = 1;
    tree.child_maps[0][20] = 2;
    tree.child_maps[1][30] = 3;
    tree.child_maps[2][40] = 4;

    const std::vector<std::vector<std::pair<float, int>>> node_dists = {
        {{0.50f, 10}, {0.30f, 20}, {0.20f, 99}},
        {{0.60f, 30}, {0.40f, 98}},
        {{0.55f, 40}, {0.45f, 97}},
        {{0.70f, 70}, {0.30f, 71}},
        {{0.65f, 80}, {0.35f, 81}},
    };
    const std::vector<int32_t> empty_h;
    auto eval_row = [&](int node, const std::vector<int32_t> &, std::vector<std::pair<float, int>> & out_d) {
        out_d = node_dists[(size_t)node];
        return true;
    };
    auto no_eos = [](int32_t) { return false; };
    auto allow_all = [](int32_t, int) { return true; };

    for (uint64_t seed = 100; seed < 200; ++seed) {
        constexpr uint64_t kBasePos = 17;
        ZeTreeVerifyResult exact_res;
        TEST_ASSERT(ze_verify_tree_exact(tree, /*root=*/5, seed, kBasePos, empty_h,
                                         eval_row, no_eos, allow_all, exact_res));
        int cur = 0;
        std::vector<int> expected_nodes = {0};
        int32_t expected_bonus = -1;
        for (int depth = 0;; ++depth) {
            const int32_t z = ze_sample_distribution(node_dists[(size_t)cur], seed, kBasePos + depth + 1);
            auto it = tree.child_maps[(size_t)cur].find(z);
            if (it == tree.child_maps[(size_t)cur].end()) {
                expected_bonus = z;
                break;
            }
            cur = it->second;
            expected_nodes.push_back(cur);
        }
        TEST_ASSERT(exact_res.accepted_nodes == expected_nodes);
        TEST_ASSERT(exact_res.bonus_token == expected_bonus);

        // 4. MZE counterfactual guarantee: every committed edge has p(tok) >= p(z_v).
        ZeTreeVerifyResult mze_res;
        TEST_ASSERT(ze_verify_tree_monotone(tree, /*root=*/5, seed, kBasePos, empty_h, false,
                                            eval_row, no_eos, allow_all, mze_res));
        TEST_ASSERT(mze_res.accepted_nodes.size() >= exact_res.accepted_nodes.size());
        for (size_t i = 1; i < mze_res.accepted_nodes.size(); ++i) {
            const int parent = mze_res.accepted_nodes[i - 1];
            const int child = mze_res.accepted_nodes[i];
            const int32_t ctok = tree.token_ids[(size_t)(child - 1)];
            float p_zv = 0.0f;
            (void)ze_sample_distribution(node_dists[(size_t)parent], seed, kBasePos + i, &p_zv);
            float p_c = 0.0f;
            for (const auto & e : node_dists[(size_t)parent]) {
                if (e.second == ctok) p_c = e.first;
            }
            TEST_ASSERT(p_c > 0.0f && p_c >= p_zv);
        }
    }

    // 5. CLI mode parsing and single-step MZE chain certificate (ze_mze_accept_candidate).
    ZeSpecMode parsed = ZeSpecMode::Off;
    TEST_ASSERT(parse_ze_spec_mode("standard", parsed) && parsed == ZeSpecMode::Off);
    TEST_ASSERT(parse_ze_spec_mode("ze", parsed) && parsed == ZeSpecMode::Exact);
    TEST_ASSERT(parse_ze_spec_mode("mze", parsed) && parsed == ZeSpecMode::Monotone);
    TEST_ASSERT(!parse_ze_spec_mode("invalid", parsed));

    for (uint64_t seed = 1; seed <= 200; ++seed) {
        float p_z = 0.0f;
        const int32_t z = ze_sample_distribution(dist, seed, 7ULL, &p_z);
        int32_t out_mode = -1;
        TEST_ASSERT(ze_mze_accept_candidate(10, dist, seed, 7ULL, out_mode));
        TEST_ASSERT(out_mode == 10);
        int32_t out_oos = -1;
        TEST_ASSERT(!ze_mze_accept_candidate(999, dist, seed, 7ULL, out_oos));
        TEST_ASSERT(out_oos == z);
        int32_t out_mid = -1;
        const bool acc_mid = ze_mze_accept_candidate(30, dist, seed, 7ULL, out_mid);
        TEST_ASSERT(acc_mid == (0.15f >= p_z));
        TEST_ASSERT(out_mid == (acc_mid ? 30 : z));
    }
}

#ifdef LUCE_HAVE_GPU_SAMPLER
TEST_CASE(ServerUnitFixture, test_gpu_device_distribution_parity) {
    using namespace luce::common;
    ggml_backend_t dev = ggml_backend_cuda_init(0);
    if (!dev) return;

    const int vocab = 257;  // odd vocab exercises unaligned multi-row device pointer
    std::mt19937_64 rng(2026);
    std::uniform_real_distribution<float> u(-5.0f, 5.0f);
    std::vector<float> rows(2 * (size_t)vocab);
    for (float & x : rows) x = u(rng);
    rows[17] = 10.5f; rows[83] = 9.8f; rows[200] = 9.1f;
    rows[vocab + 42] = 11.2f; rows[vocab + 99] = 10.6f; rows[vocab + 12] = 9.9f;

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 4 + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    TEST_ASSERT(ctx != nullptr);
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, vocab, 2);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    TEST_ASSERT(buf != nullptr);
    ggml_backend_tensor_set(t, rows.data(), 0, rows.size() * sizeof(float));
    ggml_backend_synchronize(dev);

    const float * d_base = static_cast<const float *>(t->data);
    void * stream = ggml_backend_cuda_enter_stream(dev);

    struct Case {
        int row; float temp; int top_k; float top_p;
        float rep; float freq; float pres;
        std::vector<int32_t> hist;
    };
    const Case cases[] = {
        {0, 1.0f, 32, 1.0f,  1.0f, 0.0f, 0.0f, {}},
        {0, 0.9f, 0,  0.92f, 1.0f, 0.0f, 0.0f, {}},
        {0, 1.0f, 64, 0.95f, 1.0f, 0.0f, 0.0f, {}},
        {1, 0.8f, 32, 0.90f, 1.3f, 0.4f, 0.5f, {42, 42, 99, 12}},
    };
    for (const auto & tc : cases) {
        SamplerCfg cfg;
        cfg.temp = tc.temp; cfg.top_k = tc.top_k; cfg.top_p = tc.top_p;
        cfg.rep_pen = tc.rep; cfg.freq_pen = tc.freq; cfg.pres_pen = tc.pres;
        std::vector<std::pair<float, int>> cpu_dist, gpu_dist;
        sampler_distribution(rows.data() + (size_t)tc.row * (size_t)vocab,
                             vocab, cfg, tc.hist, cpu_dist);
        TEST_ASSERT(geometric_device_distribution_cuda(
            d_base + (size_t)tc.row * (size_t)vocab, vocab, cfg, tc.hist, gpu_dist, stream));
        TEST_ASSERT(gpu_dist.size() == cpu_dist.size());
        std::unordered_map<int, float> cpu_map, gpu_map;
        for (const auto & e : cpu_dist) cpu_map[e.second] = e.first;
        for (const auto & e : gpu_dist) gpu_map[e.second] = e.first;
        double l1 = 0.0;
        for (const auto & kv : cpu_map) {
            auto it = gpu_map.find(kv.first);
            l1 += std::fabs((double)kv.second - (it != gpu_map.end() ? (double)it->second : 0.0));
        }
        TEST_ASSERT(l1 < 1e-3);
    }

    // Verify unaligned row (row 1, pen_m == 0) in both device distribution and single-sample draw.
    {
        SamplerCfg unaligned_cfg;
        unaligned_cfg.temp = 0.9f;
        unaligned_cfg.top_k = 32;
        unaligned_cfg.top_p = 0.95f;
        std::vector<std::pair<float, int>> cpu_u, gpu_u;
        sampler_distribution(rows.data() + (size_t)vocab, vocab, unaligned_cfg, {}, cpu_u);
        TEST_ASSERT(geometric_device_distribution_cuda(
            d_base + (size_t)vocab, vocab, unaligned_cfg, {}, gpu_u, stream));
        TEST_ASSERT(gpu_u.size() == cpu_u.size());
        const int tok = geometric_sample_device_logits_cuda(
            d_base + (size_t)vocab, vocab, unaligned_cfg, {}, 0.25, stream);
        TEST_ASSERT(tok >= 0 && tok < vocab);
    }

    // Unsupported configs fail closed cleanly.
    std::vector<std::pair<float, int>> fb;
    SamplerCfg greedy; greedy.temp = 0.0f; greedy.top_k = 16;
    TEST_ASSERT(!geometric_device_distribution_cuda(d_base, vocab, greedy, {}, fb, stream));
    SamplerCfg with_minp; with_minp.temp = 1.0f; with_minp.top_k = 16; with_minp.min_p = 0.05f;
    TEST_ASSERT(!geometric_device_distribution_cuda(d_base, vocab, with_minp, {}, fb, stream));

    geometric_sampler_release_device(0);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(dev);
}
#endif

// No arguments: CPU checks. MODEL [VERIFY_WIDTH [CHUNK [CTX]]]: GPU lifecycle.
#include "qwen4exp/qwen4exp_backend.h"
#include "qwen4exp/qwen4exp_batch_engine.h"
#include "qwen4exp/qwen4exp_chunk.h"
#include "qwen4exp/qwen4exp_graph.h"
#include "common/snapshot_backend.h"
#include "server/tokenizer.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <utility>

using namespace luce::common;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

static std::vector<char> bytes(ggml_tensor * t) {
    std::vector<char> b(ggml_nbytes(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    return b;
}

// An unrelated request's writes over the whole cache: every row is dirty.
static void scribble(Qwen4ExpCache & c) {
    ggml_backend_buffer_clear(c.buf, 0xa5);
    c.kv_dirty_rows = c.indexer_dirty_blocks = std::numeric_limits<int>::max();
}

static void rollback_reset() {
    // Deterministically delay the real rollback's device-copy queue until a
    // backend barrier. Buffer memset remains synchronous on a separate stream.
    using Queue = std::vector<std::pair<const ggml_tensor *, ggml_tensor *>>;
    Queue pending;
    ggml_backend delayed{};
    delayed.context = &pending;
    static ggml_guid queued_guid = {};   // not the CUDA backend: the rollback queues its copies here
    delayed.guid = &queued_guid;
    delayed.iface.cpy_tensor_async = [](ggml_backend_t, ggml_backend_t dst, const ggml_tensor * a, ggml_tensor * b) {
        static_cast<Queue *>(dst->context)->emplace_back(a, b);
        return true;
    };
    delayed.iface.synchronize = [](ggml_backend_t b) {
        auto & queue = *static_cast<Queue *>(b->context);
        for (auto [src, dst] : queue) ggml_backend_tensor_copy(src, dst);
        queue.clear();
    };
    Qwen4ExpCache c;
    c.ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    auto tensor = [&]() { return ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 16); };
    // No recurrent layer: its rollback is a device replay (ggml_backend_cuda_gdn_chain_commit, GPU smoke); the
    // conv and PLE histories are the queued copies this checks.
    c.conv_state = {tensor()}; c.ple_conv_state = {tensor()};
    c.ple_layer_ids = {0};
    c.spec_conv_rows.resize(1);
    c.spec_conv_rows[0][0] = tensor();
    c.spec_ple = c.spec_ple_rows[0] = tensor();
    c.buf = ggml_backend_alloc_ctx_tensors_from_buft(c.ctx, ggml_backend_cpu_buffer_type());
    CHECK(c.buf);
    ggml_backend_buffer_clear(c.buf, 0x3f);
    c.spec_pos = 0; c.spec_tokens = 2;
    CHECK(qwen4exp_verify_rollback(&delayed, Qwen4ExpWeights{}, c, 0, 1));
    CHECK(pending.size() == 2); // the final rejected step is still in flight
    reset_qwen4exp_state(&delayed, c);
    ggml_backend_synchronize(&delayed); // any late rollback must not undo reset
    for (auto * t : {c.conv_state[0], c.ple_conv_state[0]}) {
        CHECK(bytes(t) == std::vector<char>(ggml_nbytes(t), 0));
    }
    free_qwen4exp_cache(c);
    std::puts("PASS pending MTP rollback completes before conv/PLE reset");
}

// Test-only readbacks: production checkpoints remain on the device. Report
// every differing state family before stopping, rather than just token inequality.
namespace luce::common {
struct Qwen4ExpPrefixTest {
    static const char * family(const Qwen4ExpCache & c, ggml_tensor * view) {
        const auto * t = view->view_src;
        for (auto entry : {std::make_pair(&c.attn_k, "attention K"), {&c.attn_v, "attention V"},
                {&c.indexer_raw, "QSA raw"}, {&c.indexer_k, "QSA pooled"},
                {&c.ssm_state, "GDN"}, {&c.conv_state, "conv"}, {&c.ple_conv_state, "PLE conv"}}) {
            if (std::find(entry.first->begin(), entry.first->end(), t) != entry.first->end()) return entry.second;
        }
        return t == c.mtp_k ? "MTP K" : t == c.mtp_v ? "MTP V" : "MTP carry";
    }
    static bool equal(Qwen4ExpBackend & b, int expected, const char * label, int actual = -1) {
        const auto & s = b.snapshots_[expected];
        const auto & c = b.cache_;
        const auto & a = actual < 0 ? s : b.snapshots_[actual];
        const int pos = actual < 0 ? c.cur_pos : a.cur_pos;
        const int blocks = actual < 0 ? c.indexer_blocks : a.indexer_blocks;
        const int carry = actual < 0 ? c.mtp_prev_pos : a.mtp_prev_pos;
        const auto bucket = actual < 0 ? c.kv_bucket_base : a.kv_bucket_base;
        std::fprintf(stderr, "[prefix-state] %s pos=%d/%d blocks=%d/%d carry=%d/%d bucket=%lld/%lld live_spec=%d,%d\n",
            label, s.cur_pos, pos, s.indexer_blocks, blocks, s.mtp_prev_pos, carry,
            (long long) s.kv_bucket_base, (long long) bucket, c.spec_pos, c.spec_tokens);
        bool ok = pos == s.cur_pos && blocks == s.indexer_blocks && carry == s.mtp_prev_pos && bucket == s.kv_bucket_base;
        auto host = [&](const auto & lhs, const auto & rhs, const char * name) {
            const bool same = lhs.size() == rhs.size() &&
                (lhs.empty() || std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(lhs[0])) == 0);
            std::fprintf(stderr, "[prefix-state] %s %s=%s\n", label, name, same ? "identical" : "DIFF");
            ok &= same;
        };
        host(s.ple_prev, actual < 0 ? c.ple_prev : a.ple_prev, "PLE history");
        host(s.tokens, actual < 0 ? b.tokens_ : a.tokens, "tokens");
        host(s.logits, actual < 0 ? b.logits_ : a.logits, "logits");
        CHECK(s.strips.size() == a.strips.size());
        std::map<std::string, size_t> checked;
        for (size_t i = 0; i < s.strips.size(); ++i) {
            const auto lhs = bytes(s.strips[i].second);
            const auto rhs = bytes(actual < 0 ? s.strips[i].first : a.strips[i].second);
            if (lhs == rhs) { checked[family(c, s.strips[i].first)] += lhs.size(); continue; }
            const size_t offset = std::mismatch(lhs.begin(), lhs.end(), rhs.begin(), rhs.end()).first - lhs.begin();
            std::fprintf(stderr, "[prefix-state] %s DIFF %s strip=%zu first_byte=%zu sizes=%zu/%zu\n",
                label, family(c, s.strips[i].first), i, offset, lhs.size(), rhs.size());
            ok = false;
        }
        for (const auto & entry : checked) std::fprintf(stderr, "[prefix-state] %s %s identical_bytes=%zu\n",
            label, entry.first.c_str(), entry.second);
        std::fprintf(stderr, "[prefix-state] %s %s\n", label, ok ? "PASS" : "FAIL");
        return ok;
    }

    // Only retain the already-read-back logits (about 7 MB for this fixture).
    // No device reads/barriers here: they would hide the rollback/reset race.
    static void rejection_hook(Qwen4ExpBackend & b, std::vector<float> * rows = nullptr) {
        b.decode_check_ = [rows](bool draft, std::vector<int32_t> & tokens, const std::vector<float> & logits) {
            if (draft) std::fill(tokens.begin(), tokens.end(), 99);
            else if (rows) rows->insert(rows->end(), logits.begin(), logits.end());
        };
    }
    static void unhook(Qwen4ExpBackend & b) { b.decode_check_ = {}; }
    // Split mode: the hot experts and their lookup tables are resident on the target.
    static bool hot_experts_resident(const Qwen4ExpBackend & b) {
        return b.weights_.hot != nullptr;
    }
    static size_t limit(Qwen4ExpBackend & b, size_t bytes) {
        return std::exchange(b.snapshot_budget_, bytes);
    }
    static void plan(Qwen4ExpBackend & b, int ctx) {
        if (b.cache_.max_ctx != ctx) {
            // Before any request/snapshot: reuse loaded weights, not two caches.
            free_qwen4exp_cache(b.cache_);
            b.cache_ = {};
            b.cfg_.device.max_ctx = ctx;
            CHECK(create_qwen4exp_cache(b.backend_, b.weights_, ctx, b.cache_, true,
                b.cfg_.verify_width == 0 ? 3 : std::max(1, b.cfg_.verify_width - 1)));
            b.snapshot_budget_ = 3 * b.snapshot_bytes_estimate(ctx);
            b.chunk_ = qwen4exp_select_chunk(b.backend_, b.weights_, b.cache_, 1, 1, &b.snapshot_budget_);
        }
        std::printf("[prefix-policy] ctx=%d chunk=%d allowance=%zu mtp=%d\n",
            ctx, b.chunk_, b.snapshot_budget_, (int) qwen4exp_verify_supported(b.cache_));
        CHECK(b.chunk_ >= 4096);
    }

    static void budget() {
        Qwen4ExpBackend b({});
        b.backend_ = b.snap_backend_ = ggml_backend_cpu_init();
        CHECK(b.backend_);
        auto & c = b.cache_;
        c.ctx = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
        c.max_ctx = 8; c.cur_pos = 4;
        c.attn_k = {ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, 8, 8, 2)};
        c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, b.backend_);
        CHECK(c.buf);
        b.tokens_ = {1, 2, 3, 4}; b.logits_ = {1}; b.weights_.n_vocab = 1;
        b.snapshot_budget_ = 2 * b.snapshot_bytes_estimate(c.cur_pos);
        CHECK(b.snapshot_save(0) && b.snapshot_save_deferred(1));
        CHECK(!b.snapshot_save(2)); // deferred copies already consume their allowance
        b.snapshot_flush_deferred();
        CHECK(b.snapshot_used(1) && !b.snapshot_save_deferred(2));
        CHECK(b.snapshot_save(0)); // replacement releases its own allowance
        b.snapshot_free(1);
        CHECK(b.snapshot_save_deferred(2));
        std::puts("PASS prefix allowance includes deferred copies and replacement");

        for (int i = 0; i < 3; ++i) b.snapshot_free(i);
        CHECK(b.snapshot_save(0));
        c.cur_pos = 6; b.tokens_ = {1, 2, 3, 4, 5, 6};
        b.snapshot_budget_ = b.snapshot_bytes_estimate(4) + b.snapshot_bytes_estimate(6);
        CHECK(b.snapshot_save_replacing(1, 0) && b.snapshot_used(0)); // keep both when they fit
        b.snapshot_free(1);
        b.snapshot_budget_ = b.snapshot_bytes_estimate(6);
        CHECK(b.snapshot_save_replacing(1, 0));
        CHECK(!b.snapshot_used(0) && b.snapshot_cur_pos(1) == 6);
        c.cur_pos = 7; b.tokens_.push_back(7);
        b.snapshot_budget_ = b.snapshot_bytes_estimate(7) - 1;
        CHECK(!b.snapshot_save_replacing(2, 1) && b.snapshot_used(1)); // successor alone cannot fit
        ++b.snapshot_budget_;
        b.tokens_[0] = 99;
        CHECK(!b.snapshot_save_replacing(2, 1) && b.snapshot_used(1)); // unrelated prefix
        b.tokens_[0] = 1;
        CHECK(b.snapshot_save_replacing(2, 1) && !b.snapshot_used(1));
        CHECK(b.snapshot_cur_pos(2) == 7);
        std::puts("PASS pressure replaces only a strict ancestor; keeps both when they fit");
    }

    // State-only backups count their point state against the allowance; dropping a deferred snapshot's rows copies
    // it out of the live cache first.
    static void state_budget() {
        Qwen4ExpBackend b({});
        b.backend_ = b.snap_backend_ = ggml_backend_cpu_init();
        CHECK(b.backend_);
        auto & c = b.cache_;
        c.ctx = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
        c.max_ctx = 8; c.cur_pos = 4;
        c.attn_k = {ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, 8, 8, 2)};
        c.ssm_state = {ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 4, 4, 2)};
        c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, b.backend_);
        CHECK(c.buf);
        b.tokens_ = {1, 2, 3, 4}; b.logits_ = {1}; b.weights_.n_vocab = 1;
        const size_t state = b.snapshot_state_bytes_estimate(4);
        CHECK(state > 0 && state < b.snapshot_bytes_estimate(4) && !b.snapshot_drop_kv(0));
        CHECK(b.snapshot_save(0));
        c.cur_pos = 6; b.tokens_ = {1, 2, 3, 4, 5, 6};
        CHECK(b.snapshot_save_deferred(1));
        CHECK(b.snapshot_drop_kv(0) && b.snapshot_state_only(0) && !b.snapshot_drop_kv(0));
        CHECK(b.snapshot_cur_pos(0) == 4 && b.snapshots_[0].tokens.size() == 4 && !b.snapshot_state_only(1));
        // The backup, the deferred snapshot and one more fit where three whole ones would not.
        b.snapshot_budget_ = state + 2 * b.snapshot_bytes_estimate(6);
        CHECK(b.snapshot_save(2));
        b.snapshot_free(2);
        CHECK(b.snapshot_drop_kv(1) && b.live_slot_ < 0 && b.snapshot_state_only(1) && b.snapshot_cur_pos(1) == 6);
        std::puts("PASS state-only backups: the allowance counts their state; a deferred snapshot is copied out first");
    }

    // Past a KVFlash pool a snapshot holds its point state alone (its rows stay in the pager): the allowance charges
    // that, not the pool's rows.
    static void seq_kvflash_host_cache(ggml_backend_t backend) {
        constexpr int pool = 512;
        constexpr int ctx_len = 4096;
        constexpr int snap_pos = 2300;
        KvFlashConfig cfg;
        cfg.pool_tokens = pool;

        auto make_cache = [&](Qwen4ExpCache & dst) {
            dst.max_ctx = ctx_len;
            dst.ctx = ggml_init({24 * ggml_tensor_overhead(), nullptr, true});
            auto kv_t = [&]() { return ggml_new_tensor_3d(dst.ctx, GGML_TYPE_F16, 8, pool, 2); };
            auto ir_t = [&]() { return ggml_new_tensor_2d(dst.ctx, GGML_TYPE_F16, 16, ctx_len); };
            auto ik_t = [&]() { return ggml_new_tensor_2d(dst.ctx, GGML_TYPE_F32, 16, ctx_len / 4 + 1); };
            dst.attn_k = {kv_t(), kv_t()};
            dst.attn_v = {kv_t(), kv_t()};
            dst.indexer_raw = {ir_t(), ir_t()};
            dst.indexer_k = {ik_t(), ik_t()};
            dst.ssm_state = {ggml_new_tensor_3d(dst.ctx, GGML_TYPE_F32, 4, 4, 2)};
            dst.conv_state = {ggml_new_tensor_2d(dst.ctx, GGML_TYPE_F32, 3, 16)};
            dst.buf = ggml_backend_alloc_ctx_tensors(dst.ctx, backend);
            CHECK(dst.buf);
            ggml_backend_buffer_clear(dst.buf, 0);
            dst.kv_dirty_rows = dst.indexer_dirty_blocks = 0;
            dst.kvflash = std::make_unique<KvFlashPager>();
            dst.kvflash->set_pinned_host_backing(false);
            CHECK(dst.kvflash->attach(cfg, dst.attn_k, dst.attn_v));
        };

        Qwen4ExpWeights w;
        w.n_vocab = 256;
        w.ple_ngram_size = 1;
        Qwen4ExpCache c0, c1;
        make_cache(c0);
        make_cache(c1);

        std::vector<Qwen4ExpSnapshot> snaps(Qwen4ExpBatchEngine::kPrefixCheckpoints);
        std::vector<Qwen4ExpSnapshot> disp(Qwen4ExpBatchEngine::kPrefixCheckpoints);
        Qwen4ExpBatchEngine engine(backend, w, {&c0, &c1}, ctx_len, 512, size_t(64) << 20);
        engine.use_backend_snapshots(snaps.data(), disp.data());

        // Past-the-pool estimate includes the CoW KVFlash archive bytes.
        const size_t est_pool = engine.estimate_prefix_store_bytes(pool);
        const size_t est_deep = engine.estimate_prefix_store_bytes(snap_pos);
        CHECK(est_deep > est_pool);

        // Admit a 2400-token prompt into slot 0, advance past the 512-token pool, and capture at 2300.
        std::vector<int32_t> prompt1(2400);
        for (size_t i = 0; i < prompt1.size(); ++i) prompt1[i] = (int32_t)((i * 7 + 3) % 251);
        SamplerCfg sampler;
        const auto adm1 = engine.admit(1, prompt1, sampler);
        CHECK(adm1.status == BatchEngine::AdmitResult::Status::admitted && adm1.slot == 0);
        for (int p = 0; p < 300; ++p) CHECK(qwen4exp_kvflash_reserve(c0, p, 1));
        for (auto * t : c0.attn_k) ggml_backend_tensor_memset(t, 0x3a, 0, ggml_nbytes(t));
        for (int p = 300; p < snap_pos; ++p) CHECK(qwen4exp_kvflash_reserve(c0, p, 1));
        c0.cur_pos = snap_pos;
        c0.indexer_blocks = snap_pos / 4;
        for (auto * t : c0.indexer_raw) ggml_backend_tensor_memset(t, 0x2b, 0, (size_t)snap_pos * t->nb[1]);
        ggml_backend_tensor_memset(c0.ssm_state[0], 0x5c, 0, ggml_nbytes(c0.ssm_state[0]));
        CHECK(engine.slots_.seed_restored_prefix(0, snap_pos).ok);
        CHECK(qwen4exp_snapshot_rows_in_pager(c0));

        PrefixCaptureTicket ticket;
        ticket.id = 1;
        ticket.checkpoint = {1, snap_pos};
        const auto ev = engine.capture_prefix(0, ticket);
        CHECK(ev.status == PrefixStoreEvent::Status::saved);
        CHECK(ev.bytes == qwen4exp_snapshot_resident_bytes(snaps[0]));
        CHECK(!snaps[0].rows_in_pager && snaps[0].kvflash_snap && snaps[0].kvflash_snap->valid());
        const auto expected_slot_pos = c0.kvflash_slot_pos;
        const auto expected_ssm = bytes(c0.ssm_state[0]);
        const auto expected_iraw = bytes(c0.indexer_raw[0]);

        // Keep slot 0 active so admission #2 MUST land on cold slot 1, proving cross-slot cold restore past the pool.
        std::vector<int32_t> prompt2 = prompt1;
        prompt2.push_back(42);
        PrefixStorePlan plan;
        plan.restore = {1, snap_pos};
        const auto adm2 = engine.admit_with_prefix(2, prompt2, sampler, plan);
        CHECK(adm2.status == BatchEngine::AdmitResult::Status::admitted && adm2.slot == 1);
        CHECK(adm2.prefix_store.restored.id == 1 && adm2.prefix_store.restored.tokens == snap_pos);
        CHECK(c1.cur_pos == snap_pos && c1.indexer_blocks == snap_pos / 4);
        CHECK(c1.kvflash_slot_pos == expected_slot_pos);
        CHECK(bytes(c1.ssm_state[0]) == expected_ssm);
        CHECK(bytes(c1.indexer_raw[0]) == expected_iraw);

        // Allowance exhaustion refuses capture without overwriting existing checkpoints.
        engine.prefix_allowance_ = ev.bytes;
        PrefixCaptureTicket ticket2;
        ticket2.id = 2;
        ticket2.checkpoint = {2, snap_pos};
        const auto ev_oom = engine.capture_prefix(0, ticket2);
        CHECK(ev_oom.status == PrefixStoreEvent::Status::failed);
        CHECK(snaps[0].buf != nullptr && snaps[1].buf == nullptr);

        engine.retire(1);
        engine.retire(0);
        for (auto & s : snaps) free_qwen4exp_snapshot(s);
        for (auto & s : disp) free_qwen4exp_snapshot(s);
        free_qwen4exp_cache(c1);
        free_qwen4exp_cache(c0);
        std::puts("PASS Qwen4ExpBatchEngine KVFlash host cache: capture_prefix + cold cross-slot restore past pool + budget");
    }

    // Regression tests for #1108 (arm_followup_capture validation & follow-up boundary arming)
    // and #1090 (LookaheadJob cancellation & clear_lookahead queue pruning without head-of-line blocking).
    static void batch_engine_followup_and_lookahead(ggml_backend_t backend) {
        constexpr int ctx_len = 256;
        auto make_cache = [&](Qwen4ExpCache & dst) {
            dst.max_ctx = ctx_len;
            dst.ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
            auto kv_t = [&]() { return ggml_new_tensor_3d(dst.ctx, GGML_TYPE_F16, 8, ctx_len, 2); };
            dst.attn_k = {kv_t()};
            dst.attn_v = {kv_t()};
            dst.ssm_state = {ggml_new_tensor_3d(dst.ctx, GGML_TYPE_F32, 4, 4, 2)};
            dst.conv_state = {ggml_new_tensor_2d(dst.ctx, GGML_TYPE_F32, 3, 16)};
            dst.buf = ggml_backend_alloc_ctx_tensors(dst.ctx, backend);
            CHECK(dst.buf);
            ggml_backend_buffer_clear(dst.buf, 0);
            dst.kv_dirty_rows = dst.indexer_dirty_blocks = 0;
        };

        Qwen4ExpWeights w;
        w.n_vocab = 256;
        w.ple_ngram_size = 1;
        Qwen4ExpCache c0, c1;
        make_cache(c0);
        make_cache(c1);

        Qwen4ExpBatchEngine engine(backend, w, {&c0, &c1}, ctx_len, /*prefill_granule=*/64, /*prefix_allowance=*/size_t(8) << 20);
        // Inactive / out-of-range slots refuse arm_followup_capture.
        CHECK(!engine.arm_followup_capture(-1, {1, {1, 32}}, 0));
        CHECK(!engine.arm_followup_capture(0, {1, {1, 32}}, 0));

        std::vector<int32_t> prompt(128, 7);
        PrefixStorePlan plan;
        plan.restore_points = {32, 96, 128};
        plan.capture = {1, {1, 32}};
        const auto adm = engine.admit_with_prefix(10, prompt, SamplerCfg{}, plan);
        CHECK(adm.status == BatchEngine::AdmitResult::Status::admitted && adm.slot == 0);
        CHECK(adm.prefix_store.capture == plan.capture);
        CHECK(engine.prefill_segment(0, 64) == 32);

        // Validation rules: invalid ticket, out-of-range checkpoint id, <= max(restored_tokens, cur_pos), > prompt_len.
        CHECK(!engine.arm_followup_capture(0, {}, 32));
        CHECK(!engine.arm_followup_capture(0, {2, {0, 64}}, 32));
        CHECK(!engine.arm_followup_capture(0, {2, {Qwen4ExpBatchEngine::kPrefixCheckpoints + 1, 64}}, 32));
        CHECK(!engine.arm_followup_capture(0, {2, {2, 32}}, 32));
        CHECK(!engine.arm_followup_capture(0, {2, {2, 129}}, 32));

        // Advance slot 0 to pos=32 and arm deeper boundary 80: prefill_segment stops at 80 (48 rows).
        CHECK(engine.slots_.seed_restored_prefix(0, 32).ok);
        c0.cur_pos = 32;
        CHECK(!engine.arm_followup_capture(0, {2, {2, 32}}, 16));   // <= cur_pos even when restored_tokens < cur_pos
        CHECK(engine.arm_followup_capture(0, {2, {2, 80}}, 32));
        CHECK(engine.slots_.slot(0).pending_capture.checkpoint == (PrefixStoreRef{2, 80}));
        CHECK(engine.prefill_segment(0, 64) == 48);

        // Failed restore on admit_with_prefix suppresses capture arming.
        PrefixStorePlan bad_restore;
        bad_restore.restore = {3, 32};   // checkpoint 3 does not exist
        bad_restore.capture = {4, {4, 64}};
        const auto adm_bad = engine.admit_with_prefix(11, prompt, SamplerCfg{}, bad_restore);
        CHECK(adm_bad.status == BatchEngine::AdmitResult::Status::admitted && adm_bad.slot == 1);
        CHECK(adm_bad.prefix_store.invalidated == bad_restore.restore);
        CHECK(!adm_bad.prefix_store.capture.valid());
        CHECK(!engine.slots_.slot(1).pending_capture.valid());

        // Once prefill completes and transitions to decoding, arm_followup_capture refuses.
        CHECK(engine.slots_.append_prefill(1, 128).ok);
        engine.slots_.commit_prefill(1);
        CHECK(!engine.arm_followup_capture(1, {4, {4, 64}}, 0));

        // LookaheadJob cancellation & queue pruning: clear_lookahead(0) must mark slot 0 cancelled and
        // erase slot 0's queued jobs without disturbing slot 1's queued job.
        auto cancel0 = std::make_shared<std::atomic<bool>>(false);
        auto cancel1 = std::make_shared<std::atomic<bool>>(false);
        engine.next_inputs_[0].pos0 = 32;
        engine.next_inputs_[0].cancelled = cancel0;
        engine.next_inputs_[1].pos0 = 0;
        engine.next_inputs_[1].cancelled = cancel1;
        {
            std::lock_guard<std::mutex> lk(engine.lookahead_mu_);
            Qwen4ExpBatchEngine::LookaheadJob j0a;
            j0a.slot = 0; j0a.tokens = {1, 2}; j0a.cancelled = cancel0;
            Qwen4ExpBatchEngine::LookaheadJob j1;
            j1.slot = 1; j1.tokens = {3, 4}; j1.cancelled = cancel1;
            Qwen4ExpBatchEngine::LookaheadJob j0b;
            j0b.slot = 0; j0b.tokens = {5, 6}; j0b.cancelled = cancel0;
            engine.lookahead_queue_.push_back(std::move(j0a));
            engine.lookahead_queue_.push_back(std::move(j1));
            engine.lookahead_queue_.push_back(std::move(j0b));
        }
        engine.clear_lookahead(0);
        CHECK(cancel0->load(std::memory_order_acquire));
        CHECK(!cancel1->load(std::memory_order_acquire));
        CHECK(engine.next_inputs_[0].pos0 == -1 && !engine.next_inputs_[0].cancelled);
        CHECK(engine.next_inputs_[1].pos0 == 0);
        {
            std::lock_guard<std::mutex> lk(engine.lookahead_mu_);
            CHECK(engine.lookahead_queue_.size() == 1 && engine.lookahead_queue_.front().slot == 1);
        }

        // retire(1) invokes clear_lookahead(1), cancelling slot 1's token and draining its queued job.
        engine.retire(1);
        CHECK(cancel1->load(std::memory_order_acquire));
        CHECK(engine.next_inputs_[1].pos0 == -1);
        {
            std::lock_guard<std::mutex> lk(engine.lookahead_mu_);
            CHECK(engine.lookahead_queue_.empty());
        }

        // Real worker thread skips pre-cancelled jobs cleanly and finishes subsequent jobs.
        auto pre_cancelled = std::make_shared<std::atomic<bool>>(true);
        auto live_cancel = std::make_shared<std::atomic<bool>>(false);
        auto fut_cancelled = engine.submit_lookahead(0, {1, 2, 3}, {}, pre_cancelled);
        auto fut_live = engine.submit_lookahead(1, {4, 5, 6}, {}, live_cancel);
        const Qwen4ExpInputs res_cancelled = fut_cancelled.get();
        (void)fut_live.get();
        CHECK(!res_cancelled.ok);
        engine.wait_lookahead_idle();

        engine.retire(0);
        free_qwen4exp_cache(c1);
        free_qwen4exp_cache(c0);
        std::puts("PASS Qwen4ExpBatchEngine arm_followup_capture validation + LookaheadJob cancellation/pruning");
    }

    // Regression test for failed prefill with pending_capture at prompt_len:
    // a failed prefill must clear pending_capture, emit PrefillOutput::Status::failed, and
    // leave output.prefix_store.status == none (satisfying validate_step_result).
    static void batch_engine_step_failure_clears_capture(ggml_backend_t backend) {
        constexpr int ctx_len = 256;
        Qwen4ExpCache c0;
        c0.max_ctx = ctx_len;
        c0.ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
        auto kv_t = [&]() { return ggml_new_tensor_3d(c0.ctx, GGML_TYPE_F16, 8, ctx_len, 2); };
        c0.attn_k = {kv_t()};
        c0.attn_v = {kv_t()};
        c0.ssm_state = {ggml_new_tensor_3d(c0.ctx, GGML_TYPE_F32, 4, 4, 2)};
        c0.conv_state = {ggml_new_tensor_2d(c0.ctx, GGML_TYPE_F32, 3, 16)};
        c0.buf = ggml_backend_alloc_ctx_tensors(c0.ctx, backend);
        CHECK(c0.buf);
        ggml_backend_buffer_clear(c0.buf, 0);
        c0.kv_dirty_rows = c0.indexer_dirty_blocks = 0;

        Qwen4ExpWeights w;
        w.n_vocab = 256;
        w.ple_ngram_size = 1;
        std::vector<Qwen4ExpSnapshot> snaps(Qwen4ExpBatchEngine::kPrefixCheckpoints);
        std::vector<Qwen4ExpSnapshot> disp(Qwen4ExpBatchEngine::kPrefixCheckpoints);
        Qwen4ExpBatchEngine engine(backend, w, {&c0}, ctx_len, /*prefill_granule=*/64, /*prefix_allowance=*/size_t(8) << 20);
        engine.use_backend_snapshots(snaps.data(), disp.data());

        std::vector<int32_t> prompt(64, 7);
        PrefixStorePlan plan;
        plan.capture = {1, {1, 64}};
        const auto adm = engine.admit_with_prefix(20, prompt, SamplerCfg{}, plan);
        CHECK(adm.status == BatchEngine::AdmitResult::Status::admitted && adm.slot == 0);
        CHECK(adm.prefix_store.capture == plan.capture);

        BatchEngine::StepPlan step_plan;
        step_plan.prefills.push_back({0, 64});
        CHECK(engine.reserve_decode(step_plan));
        const auto res = engine.step(step_plan);
        CHECK(res.ok());
        CHECK(res.prefills.size() == 1);
        CHECK(res.prefills[0].status == BatchEngine::PrefillOutput::Status::failed);
        CHECK(res.prefills[0].prefix_store.status == PrefixStoreEvent::Status::none);
        CHECK(validate_step_result(step_plan, res, engine.slot_count()).empty());
        CHECK(!engine.slots_.slot(0).pending_capture.valid());
        CHECK(!snaps[0].buf);

        engine.retire(0);
        for (auto & s : snaps) free_qwen4exp_snapshot(s);
        for (auto & s : disp) free_qwen4exp_snapshot(s);
        free_qwen4exp_cache(c0);
        std::puts("PASS Qwen4ExpBatchEngine failed prefill clears pending_capture and satisfies validate_step_result");
    }

    static void pager_budget() {
        constexpr int pool = 512;
        Qwen4ExpBackend b({});
        b.backend_ = b.snap_backend_ = ggml_backend_cpu_init();
        CHECK(b.backend_);
        auto & c = b.cache_;
        c.max_ctx = 4096;
        c.ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
        auto kv = [&]() { return ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, 8, pool, 2); };
        c.attn_k = {kv(), kv()}; c.attn_v = {kv(), kv()};
        c.indexer_raw = c.indexer_k = {nullptr, nullptr};
        c.ssm_state = {ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 4, 4, 2)};
        c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, b.backend_);
        CHECK(c.buf);
        KvFlashConfig cfg;
        cfg.pool_tokens = pool;
        c.kvflash = std::make_unique<KvFlashPager>();
        c.kvflash->set_pinned_host_backing(false);
        CHECK(c.kvflash->attach(cfg, c.attn_k, c.attn_v));
        CHECK(qwen4exp_kvflash_reserve(c, 0, 300));
        for (int p = 300; p < 2000; ++p) CHECK(qwen4exp_kvflash_reserve(c, p, 1));
        c.cur_pos = 2000;
        b.tokens_.assign(2000, 1); b.logits_ = {1}; b.weights_.n_vocab = 1;
        const size_t point = b.snapshot_bytes(2000, /*rows=*/false);
        CHECK(point > 0 && 2 * point < b.snapshot_bytes_estimate(2000));
        b.snapshot_budget_ = 2 * point;
        CHECK(b.snapshot_save(0) && b.snapshots_[0].rows_in_pager);
        CHECK(b.snapshot_save_deferred(1));   // the live cache is past the pool too
        CHECK(!b.snapshot_save(2));           // two point states use the allowance up
        b.snapshot_flush_deferred();
        CHECK(b.snapshots_[1].rows_in_pager);
        std::puts("PASS a snapshot past the KVFlash pool counts its point state against the allowance");
    }
};
} // namespace luce::common

static bool same_tokens(const GenerateResult & warm, const GenerateResult & cold, const char * label) {
    std::fprintf(stderr, "[prefix-tokens] %s warm_ok=%d cold_ok=%d warm=%zu cold=%zu restored=%d\n",
        label, warm.ok(), cold.ok(), warm.tokens.size(), cold.tokens.size(), warm.restored_prefix_tokens);
    if (warm.tokens != cold.tokens) {
        for (const auto * r : {&warm, &cold}) {
            for (int32_t t : r->tokens) std::fprintf(stderr, "%d ", t);
            std::fputc('\n', stderr);
        }
    }
    return warm.ok() && cold.ok() && warm.tokens == cold.tokens;
}

// A small cache with every kind of strip: KV heads, QSA indexer rows and blocks, recurrent and PLE state, the MTP
// draft layer.
static void make_small_cache(ggml_backend_t backend, Qwen4ExpCache & c, int64_t head_dim) {
    c.max_ctx = 63; // packed KV has a padded fourth key beyond the logical limit
    c.ctx = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
    auto kv = [&]() { return ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, head_dim, 64, 2); };
    c.attn_k = {kv(), kv()}; c.attn_v = {kv(), kv()};
    c.mtp_k = kv(); c.mtp_v = kv();
    c.mtp_prev_hidden = ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 16);
    for (int i = 0; i < 2; ++i) {
        c.indexer_raw.push_back(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 8, c.max_ctx));
        c.indexer_k.push_back(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 8, c.max_ctx / 4 + 1));
        c.ssm_state.push_back(ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 4, 4, 2));
        c.conv_state.push_back(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 3, 16));
        c.ple_conv_state.push_back(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 9, 16));
    }
    c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, backend);
    CHECK(c.buf);
}

// `store`: the backend's own memory, or system memory beside a GPU.
static void copies(ggml_backend_t backend, ggml_backend_t store) {
    CHECK(backend && store);
    Qwen4ExpCache c;
    make_small_cache(backend, c, 8);
    Qwen4ExpSnapshot s;
    for (int pos : {1, 7, 31, 63}) {
        unsigned char value = 1;
        for (auto * t = ggml_get_first_tensor(c.ctx); t; t = ggml_get_next_tensor(c.ctx, t)) {
            ggml_backend_tensor_memset(t, value++, 0, ggml_nbytes(t));
        }
        c.cur_pos = pos; c.indexer_blocks = pos / 4;
        c.mtp_prev_pos = pos - 1; c.kv_bucket_base = 512; c.ple_prev = {11, 12};
        CHECK(save_qwen4exp_snapshot(backend, store, c, s));
        CHECK(ggml_backend_buffer_get_type(s.buf) == ggml_backend_get_default_buffer_type(store));
        size_t host = 0;
        CHECK(ggml_backend_buffer_get_size(s.buf) <= qwen4exp_snapshot_bytes(store, c, pos, &host));
        CHECK(host >= ggml_get_mem_size(s.ctx) + s.strips.capacity() * sizeof(s.strips[0]));
        for (auto [live, copy] : s.strips) CHECK(bytes(live) == bytes(copy));
        // All states, including QSA raw incomplete blocks and MTP carry, must
        // survive a reset and an unrelated request overwriting the live buffer.
        reset_qwen4exp_state(backend, c);
        scribble(c);
        CHECK(restore_qwen4exp_snapshot(backend, s, c));
        CHECK(c.cur_pos == pos && c.indexer_blocks == pos / 4 && c.mtp_prev_pos == pos - 1);
        CHECK(c.kv_bucket_base == 512 && c.ple_prev == std::vector<int32_t>({11, 12}));
        CHECK(c.spec_tokens == 0 && c.spec_pos == -1);
        for (auto [live, copy] : s.strips) CHECK(bytes(live) == bytes(copy));
        // Every byte not serialized (padded KV, incomplete pooled blocks and
        // indexer scratch) must be zero, including the second head's suffix.
        for (auto * t = ggml_get_first_tensor(c.ctx); t; t = ggml_get_next_tensor(c.ctx, t)) {
            std::vector<char> expected(ggml_nbytes(t), 0);
            for (auto [live, copy] : s.strips) if (live->view_src == t) {
                const auto saved = bytes(copy);
                std::copy(saved.begin(), saved.end(), expected.begin() + live->view_offs);
            }
            CHECK(bytes(t) == expected);
        }
    }
    --c.mtp_prev_pos;
    CHECK(!save_qwen4exp_snapshot(backend, store, c, s)); // incomplete MTP is not publishable
    free_qwen4exp_snapshot(s); free_qwen4exp_snapshot(s);
    free_qwen4exp_cache(c);
    std::printf("PASS prefix snapshot bytes, metadata, overwrite/reset, MTP validity (%s memory)\n",
                store == backend ? "device" : "system");
}

// Regression test for C > 4 cross-slot follow-up capture: an MTP-capable cache whose
// mtp_prev_pos == -1 (e.g. after restoring a non-MTP slot's snapshot) must save without
// MTP strips (!s.mtp && s.mtp_prev_pos == -1), restore cleanly, and support delta-save
// with both non-MTP and MTP ancestors, while mtp_prev_pos >= 0 && != cur_pos - 1 is refused.
static void save_without_mtp_when_untracked(ggml_backend_t backend, ggml_backend_t store) {
    CHECK(backend && store);
    Qwen4ExpCache c;
    make_small_cache(backend, c, 8);
    unsigned char value = 1;
    for (auto * t = ggml_get_first_tensor(c.ctx); t; t = ggml_get_next_tensor(c.ctx, t)) {
        ggml_backend_tensor_memset(t, value++, 0, ggml_nbytes(t));
    }

    // Save an MTP-enabled snapshot at pos=16 as an optional delta ancestor.
    c.cur_pos = 16; c.indexer_blocks = 4; c.mtp_prev_pos = 15; c.ple_prev = {3, 4};
    Qwen4ExpSnapshot s_mtp;
    CHECK(save_qwen4exp_snapshot(backend, store, c, s_mtp) && s_mtp.mtp && s_mtp.mtp_prev_pos == 15);

    // Now simulate an MTP-capable slot resuming a non-MTP checkpoint: mtp_prev_pos == -1.
    c.mtp_prev_pos = -1;
    Qwen4ExpSnapshot s_nomtp;
    CHECK(save_qwen4exp_snapshot(backend, store, c, s_nomtp));
    CHECK(!s_nomtp.mtp && s_nomtp.mtp_prev_pos == -1 && s_nomtp.cur_pos == 16);
    CHECK(s_nomtp.strips.size() < s_mtp.strips.size());
    for (auto [live, copy] : s_nomtp.strips) CHECK(bytes(live) == bytes(copy));

    scribble(c);
    CHECK(restore_qwen4exp_snapshot(backend, s_nomtp, c));
    CHECK(c.cur_pos == 16 && c.indexer_blocks == 4 && c.mtp_prev_pos == -1);
    for (auto [live, copy] : s_nomtp.strips) CHECK(bytes(live) == bytes(copy));

    // Advance further with mtp_prev_pos == -1 and delta-save against both non-MTP and MTP ancestors.
    for (auto * t : {c.attn_k[0], c.attn_v[0]}) {
        for (int64_t h = 0; h < t->ne[2]; ++h) {
            ggml_backend_tensor_memset(t, 0x2a, (size_t)h * t->nb[2] + 16 * t->nb[1], 12 * t->nb[1]);
        }
    }
    ggml_backend_tensor_memset(c.indexer_raw[0], 0x3b, 16 * c.indexer_raw[0]->nb[1], 12 * c.indexer_raw[0]->nb[1]);
    ggml_backend_tensor_memset(c.indexer_k[0], 0x4c, 4 * c.indexer_k[0]->nb[1], 3 * c.indexer_k[0]->nb[1]);
    ggml_backend_tensor_memset(c.ssm_state[0], 0x5d, 0, ggml_nbytes(c.ssm_state[0]));
    c.cur_pos = 28; c.indexer_blocks = 7; c.mtp_prev_pos = -1;

    Qwen4ExpSnapshot s_deep, s_deep_mtp_anc;
    CHECK(save_qwen4exp_snapshot(backend, store, c, s_deep, &s_nomtp));
    CHECK(!s_deep.mtp && s_deep.mtp_prev_pos == -1 && s_deep.cur_pos == 28);
    CHECK(save_qwen4exp_snapshot(backend, store, c, s_deep_mtp_anc, &s_mtp));
    CHECK(!s_deep_mtp_anc.mtp && s_deep_mtp_anc.mtp_prev_pos == -1 && s_deep_mtp_anc.cur_pos == 28);
    CHECK(s_deep.strips.size() == s_deep_mtp_anc.strips.size());
    for (size_t i = 0; i < s_deep.strips.size(); ++i) {
        CHECK(bytes(s_deep.strips[i].second) == bytes(s_deep_mtp_anc.strips[i].second));
    }

    scribble(c);
    CHECK(restore_qwen4exp_snapshot(backend, s_deep, c));
    CHECK(c.cur_pos == 28 && c.indexer_blocks == 7 && c.mtp_prev_pos == -1);
    for (auto [live, copy] : s_deep.strips) CHECK(bytes(live) == bytes(copy));

    // Genuinely incomplete MTP state (mtp_prev_pos >= 0 && != cur_pos - 1) must still fail.
    Qwen4ExpSnapshot s_bad;
    c.mtp_prev_pos = 0;
    CHECK(!save_qwen4exp_snapshot(backend, store, c, s_bad));
    c.mtp_prev_pos = 26;
    CHECK(!save_qwen4exp_snapshot(backend, store, c, s_bad));

    free_qwen4exp_snapshot(s_bad);
    free_qwen4exp_snapshot(s_deep_mtp_anc);
    free_qwen4exp_snapshot(s_deep);
    free_qwen4exp_snapshot(s_nomtp);
    free_qwen4exp_snapshot(s_mtp);
    free_qwen4exp_cache(c);
    std::printf("PASS save_qwen4exp_snapshot without MTP strips when mtp_prev_pos < 0 (%s memory)\n",
                store == backend ? "device" : "system");
}

// Tracked dirty-tail restore: only clears [s.cur_pos, kv_dirty_rows) and the
// indexer scratch row instead of zeroing the entire max_ctx buffer.
static void dirty_tail_tracked(ggml_backend_t backend, ggml_backend_t store) {
    CHECK(backend && store);
    Qwen4ExpCache c;
    make_small_cache(backend, c, 8);
    ggml_backend_buffer_clear(c.buf, 0);

    // Simulate filling positions [0, 9), then save a snapshot at pos=9.
    for (auto * t : {c.attn_k[0], c.attn_v[0], c.mtp_k, c.mtp_v}) {
        for (int64_t h = 0; h < t->ne[2]; ++h) {
            ggml_backend_tensor_memset(t, 0x33, (size_t)h * t->nb[2], 9 * t->nb[1]);
        }
    }
    ggml_backend_tensor_memset(c.indexer_raw[0], 0x44, 0, 9 * c.indexer_raw[0]->nb[1]);
    ggml_backend_tensor_memset(c.indexer_k[0], 0x55, 0, 2 * c.indexer_k[0]->nb[1]);
    c.cur_pos = 9; c.indexer_blocks = 2; c.mtp_prev_pos = 8;
    c.kv_dirty_rows = 9; c.indexer_dirty_blocks = 2;
    Qwen4ExpSnapshot s;
    CHECK(save_qwen4exp_snapshot(backend, store, c, s));

    // Simulate a deeper run writing rows [0, 25) plus indexer_k scratch row,
    // and plant a sentinel at row 48 (> kv_dirty_rows) to prove untouched
    // high rows are NOT cleared by full-buffer clear.
    for (auto * t : {c.attn_k[0], c.attn_v[0], c.mtp_k, c.mtp_v}) {
        for (int64_t h = 0; h < t->ne[2]; ++h) {
            ggml_backend_tensor_memset(t, 0xaa, (size_t)h * t->nb[2], 25 * t->nb[1]);
            ggml_backend_tensor_memset(t, 0x77, (size_t)h * t->nb[2] + 48 * t->nb[1], t->nb[1]);
        }
    }
    ggml_backend_tensor_memset(c.indexer_raw[0], 0xbb, 0, 25 * c.indexer_raw[0]->nb[1]);
    ggml_backend_tensor_memset(c.indexer_k[0], 0xcc, 0, 6 * c.indexer_k[0]->nb[1]);
    ggml_backend_tensor_memset(c.indexer_k[0], 0xdd,
        (size_t)(c.indexer_k[0]->ne[1] - 1) * c.indexer_k[0]->nb[1], c.indexer_k[0]->nb[1]);
    c.cur_pos = 25; c.indexer_blocks = 6; c.kv_dirty_rows = 20; c.indexer_dirty_blocks = 4;

    // A reset before the restore keeps the rows written up to cur_pos dirty.
    reset_qwen4exp_state(backend, c);
    CHECK(restore_qwen4exp_snapshot(backend, s, c));
    CHECK(c.cur_pos == 9);
    for (auto [live, copy] : s.strips) CHECK(bytes(live) == bytes(copy));

    // Written tail [9, 28) (rounded to 4) must be zeroed; untouched row 48 stays 0x77.
    const auto k_bytes = bytes(c.attn_k[0]);
    for (int64_t h = 0; h < c.attn_k[0]->ne[2]; ++h) {
        const size_t base = (size_t)h * c.attn_k[0]->nb[2];
        for (size_t r = 9; r < 28; ++r) {
            for (size_t b = 0; b < c.attn_k[0]->nb[1]; ++b) {
                CHECK(k_bytes[base + r * c.attn_k[0]->nb[1] + b] == 0);
            }
        }
        for (size_t b = 0; b < c.attn_k[0]->nb[1]; ++b) {
            CHECK((unsigned char)k_bytes[base + 48 * c.attn_k[0]->nb[1] + b] == 0x77);
        }
    }
    // Indexer scratch row and blocks [2, 6) must be zeroed.
    const auto ik_bytes = bytes(c.indexer_k[0]);
    for (int64_t r : {2, 3, 4, 5, (int)(c.indexer_k[0]->ne[1] - 1)}) {
        for (size_t b = 0; b < c.indexer_k[0]->nb[1]; ++b) {
            CHECK(ik_bytes[(size_t)r * c.indexer_k[0]->nb[1] + b] == 0);
        }
    }
    free_qwen4exp_snapshot(s);
    free_qwen4exp_cache(c);
    std::printf("PASS dirty-tail tracked restore skips untouched rows (%s memory)\n",
                store == backend ? "device" : "system");
}

// A release of the target device frees the cache and the next request rebuilds it, while the prefix snapshots stay
// in system memory: dropping a snapshot's rows afterwards views the rebuilt cache's tensors, never the freed ones it
// was saved from, and the state-only snapshot restores into the rebuilt cache, with a deeper snapshot's rows, the
// very bytes the whole one did.
static void rows_dropped_after_rebuild(ggml_backend_t backend, ggml_backend_t store) {
    CHECK(backend && store);
    Qwen4ExpCache saved_from, rebuilt;
    make_small_cache(backend, saved_from, 8);
    unsigned char value = 1;
    for (auto * t = ggml_get_first_tensor(saved_from.ctx); t; t = ggml_get_next_tensor(saved_from.ctx, t)) {
        ggml_backend_tensor_memset(t, value++, 0, ggml_nbytes(t));
    }
    auto at = [](Qwen4ExpCache & c, int pos) {
        c.cur_pos = pos; c.indexer_blocks = pos / 4; c.mtp_prev_pos = pos - 1;
    };
    Qwen4ExpSnapshot backup, deeper;
    at(saved_from, 12);
    CHECK(save_qwen4exp_snapshot(backend, store, saved_from, backup));
    for (int i = 0; i < 12; ++i) backup.tokens.push_back(100 + i);
    // The conversation moves on: new point state, so the deeper snapshot's differs from the backup's.
    for (const auto * group : {&saved_from.ssm_state, &saved_from.conv_state, &saved_from.ple_conv_state}) {
        for (auto * t : *group) ggml_backend_tensor_memset(t, value++, 0, ggml_nbytes(t));
    }
    ggml_backend_tensor_memset(saved_from.mtp_prev_hidden, value++, 0, ggml_nbytes(saved_from.mtp_prev_hidden));
    at(saved_from, 31);
    CHECK(save_qwen4exp_snapshot(backend, store, saved_from, deeper));
    for (int i = 0; i < 31; ++i) deeper.tokens.push_back(100 + i);
    // The rebuild: a new cache of the same layout, made while the old one still exists so their tensors differ.
    make_small_cache(backend, rebuilt, 8);
    std::set<const ggml_tensor *> rebuilt_tensors;
    for (auto * t = ggml_get_first_tensor(rebuilt.ctx); t; t = ggml_get_next_tensor(rebuilt.ctx, t)) {
        rebuilt_tensors.insert(t);
    }
    free_qwen4exp_cache(saved_from);
    auto image = [&rebuilt]() {
        std::vector<char> all;
        for (auto * t = ggml_get_first_tensor(rebuilt.ctx); t; t = ggml_get_next_tensor(rebuilt.ctx, t)) {
            const auto b = bytes(t);
            all.insert(all.end(), b.begin(), b.end());
        }
        return all;
    };
    CHECK(restore_qwen4exp_snapshot(backend, backup, rebuilt));
    const auto whole = image();
    CHECK(drop_qwen4exp_snapshot_rows(rebuilt, backup) && backup.state_only);
    for (auto [live, copy] : backup.strips) CHECK(rebuilt_tensors.count(live->view_src) == 1);
    scribble(rebuilt);
    CHECK(restore_qwen4exp_snapshot(backend, backup, rebuilt, &deeper));
    CHECK(rebuilt.cur_pos == 12 && image() == whole);
    free_qwen4exp_snapshot(backup);
    free_qwen4exp_snapshot(deeper);
    free_qwen4exp_cache(rebuilt);
    std::printf("PASS prefix snapshot rows dropped after the cache is rebuilt (%s memory)\n",
                store == backend ? "device" : "system");
}

// The disk session cache's form of a snapshot: a copy and a hand-over both restore the very bytes the snapshot
// restores, with its host fields; a read back into one system-memory buffer (what the disk reader makes) is kept in
// place; a cache of another layout and a state-only snapshot are refused.
static void disk_form(ggml_backend_t backend, ggml_backend_t store) {
    CHECK(backend && store);
    Qwen4ExpCache c, other;
    make_small_cache(backend, c, 8);
    make_small_cache(backend, other, 16);
    unsigned char value = 1;
    for (auto * t = ggml_get_first_tensor(c.ctx); t; t = ggml_get_next_tensor(c.ctx, t)) {
        ggml_backend_tensor_memset(t, value++, 0, ggml_nbytes(t));
    }
    const int pos = 31;
    c.cur_pos = pos; c.indexer_blocks = pos / 4;
    c.mtp_prev_pos = pos - 1; c.kv_bucket_base = 512; c.ple_prev = {11, 12};
    Qwen4ExpSnapshot s;
    CHECK(save_qwen4exp_snapshot(backend, store, c, s));
    for (int i = 0; i < pos; ++i) s.tokens.push_back(100 + i);
    s.logits = {0.5f, -1.25f, 3.0f};
    std::vector<std::vector<char>> saved;
    for (auto [live, copy] : s.strips) saved.push_back(bytes(copy));
    // The restored cache, bytes and host fields, after an import of `form` (consumed when kept in place).
    auto check_import = [&](OwnedSnapshot & form) {
        Qwen4ExpSnapshot back;
        CHECK(import_qwen4exp_snapshot(store, c, form, back));
        CHECK(back.cur_pos == pos && back.indexer_blocks == pos / 4 && back.mtp && back.mtp_prev_pos == pos - 1);
        CHECK(back.kv_bucket_base == 512 && back.ple_prev == std::vector<int32_t>({11, 12}));
        CHECK(back.tokens.size() == (size_t)pos && back.tokens.front() == 100 && back.tokens.back() == 100 + pos - 1);
        CHECK(back.logits == std::vector<float>({0.5f, -1.25f, 3.0f}) && !back.state_only);
        CHECK(back.strips.size() == saved.size());
        for (size_t i = 0; i < saved.size(); ++i) CHECK(bytes(back.strips[i].second) == saved[i]);
        reset_qwen4exp_state(backend, c);
        scribble(c);
        CHECK(restore_qwen4exp_snapshot(backend, back, c));
        CHECK(c.cur_pos == pos && c.ple_prev == std::vector<int32_t>({11, 12}));
        for (size_t i = 0; i < saved.size(); ++i) CHECK(bytes(s.strips.empty() ? back.strips[i].first
                                                                              : s.strips[i].first) == saved[i]);
        free_qwen4exp_snapshot(back);
    };
    const bool system_store = ggml_backend_get_default_buffer_type(store) == ggml_backend_cpu_buffer_type();
    // A copy: one buffer, the snapshot keeps its own.
    const std::string layout = qwen4exp_disk_layout(c);
    CHECK(layout.rfind("qwen4exp.", 0) == 0 && layout != qwen4exp_disk_layout(other));
    OwnedSnapshot copy = export_qwen4exp_snapshot(layout, s);
    CHECK(!copy.empty() && copy.single_buffer() && copy.cur_pos() == pos && copy.last_tok() == 100 + pos - 1);
    CHECK(s.buf);
    int n_tensors = 0;
    for (auto * t = ggml_get_first_tensor(copy.ctx()); t; t = ggml_get_next_tensor(copy.ctx(), t)) {
        ++n_tensors;
        CHECK(std::strncmp(t->name, "qwen4exp.", 9) == 0 && t->ne[0] == 1);
    }
    CHECK(n_tensors == 2);
    // Another layout refuses it and leaves it whole.
    Qwen4ExpSnapshot refused;
    CHECK(!import_qwen4exp_snapshot(store, other, copy, refused) && !refused.buf && !copy.empty());
    check_import(copy);
    CHECK(copy.empty() == system_store);   // kept in place in system memory
    // A hand-over: the snapshot is left empty; in system memory its buffer is the payload itself.
    ggml_backend_buffer_t snapshot_buf = s.buf;
    const bool snapshot_in_system = ggml_backend_buffer_get_type(snapshot_buf) == ggml_backend_cpu_buffer_type();
    OwnedSnapshot taken = take_qwen4exp_snapshot(layout, s);
    CHECK(!taken.empty() && !s.buf && !s.ctx && s.strips.empty());
    CHECK((taken.buf() == snapshot_buf) == snapshot_in_system);
    // What the disk reader hands back: the same tensors in one fresh system-memory buffer.
    OwnedSnapshot read = OwnedSnapshot::clone_to_host(taken.ctx(), taken.cur_pos(), taken.last_tok());
    taken.reset();
    check_import(read);
    // A state-only snapshot has no disk form.
    CHECK(save_qwen4exp_snapshot(backend, store, c, s));
    CHECK(drop_qwen4exp_snapshot_rows(c, s) && s.state_only);
    CHECK(export_qwen4exp_snapshot(layout, s).empty());
    CHECK(take_qwen4exp_snapshot(layout, s).empty() && !s.buf);
    free_qwen4exp_cache(other);
    free_qwen4exp_cache(c);
    std::printf("PASS prefix snapshot disk form: copy, hand-over, read back, other layout, state-only (%s memory)\n",
                store == backend ? "device" : "system");
}

// A state-only backup restores, with the rows of a deeper snapshot of its prompt, the very bytes its whole snapshot
// restored; a donor that cannot supply the rows is refused before the cache changes.
static void state_backup(ggml_backend_t backend, ggml_backend_t store) {
    CHECK(backend && store);
    // `mtp`: the first concurrency slot's layout; without it, the other slots'. The draft layer's tensors come last,
    // so both layouts get the same trunk bytes from the same seed.
    auto make = [&](Qwen4ExpCache & c, bool mtp) {
        c.max_ctx = 63;
        c.ctx = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
        auto kv = [&]() { return ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, 8, 64, 2); };
        c.attn_k = {kv(), kv()}; c.attn_v = {kv(), kv()};
        for (int i = 0; i < 2; ++i) {
            c.indexer_raw.push_back(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 8, c.max_ctx));
            c.indexer_k.push_back(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 8, c.max_ctx / 4 + 1));
            c.ssm_state.push_back(ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 4, 4, 2));
            c.conv_state.push_back(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 3, 16));
            c.ple_conv_state.push_back(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 9, 16));
        }
        if (mtp) {
            c.mtp_k = kv(); c.mtp_v = kv();
            c.mtp_prev_hidden = ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 16);
        }
        c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, backend);
        CHECK(c.buf);
    };
    // Distinct bytes in every row and head, so a strip taken from the wrong place shows.
    auto pattern = [](ggml_tensor * t, int seed) {
        std::vector<uint8_t> b(ggml_nbytes(t));
        for (size_t i = 0; i < b.size(); ++i) b[i] = (uint8_t) (seed + 13 * i + (i >> 8));
        ggml_backend_tensor_set(t, b.data(), 0, b.size());
    };
    auto fill = [&](Qwen4ExpCache & c) {
        int seed = 1;
        for (auto * t = ggml_get_first_tensor(c.ctx); t; t = ggml_get_next_tensor(c.ctx, t)) pattern(t, seed += 37);
    };
    // The conversation moves on: new point state; the rows below the old position stay as they were.
    auto advance = [&](Qwen4ExpCache & c, int seed) {
        for (const auto * group : {&c.ssm_state, &c.conv_state, &c.ple_conv_state}) {
            for (auto * t : *group) pattern(t, seed += 37);
        }
        if (c.mtp_prev_hidden) pattern(c.mtp_prev_hidden, seed + 37);
    };
    auto at = [](Qwen4ExpCache & c, int pos, int blocks, int64_t bucket, std::vector<int32_t> ple) {
        c.cur_pos = pos; c.indexer_blocks = blocks; c.kv_bucket_base = bucket; c.ple_prev = std::move(ple);
        c.mtp_prev_pos = c.mtp_k ? pos - 1 : -1;
    };
    auto prompt = [](int n, int32_t first) {
        std::vector<int32_t> ids((size_t) n);
        for (int i = 0; i < n; ++i) ids[(size_t) i] = first + i;
        return ids;
    };
    // Every byte of the cache, then its host fields.
    auto image = [](const Qwen4ExpCache & c) {
        std::vector<char> all;
        for (auto * t = ggml_get_first_tensor(c.ctx); t; t = ggml_get_next_tensor(c.ctx, t)) {
            const auto b = bytes(t);
            all.insert(all.end(), b.begin(), b.end());
        }
        const int64_t fields[] = {c.cur_pos, c.indexer_blocks, c.mtp_prev_pos, c.kv_bucket_base, c.spec_pos,
                                  c.spec_tokens};
        all.insert(all.end(), (const char *) fields, (const char *) (fields + 6));
        const char * ple = (const char *) c.ple_prev.data();
        all.insert(all.end(), ple, ple + c.ple_prev.size() * sizeof(int32_t));
        return all;
    };
    auto save = [&](Qwen4ExpCache & c, Qwen4ExpSnapshot & s, std::vector<int32_t> tokens) {
        CHECK(save_qwen4exp_snapshot(backend, store, c, s));
        s.tokens = std::move(tokens);
    };

    Qwen4ExpCache c, plain;   // plain: a slot without the MTP draft layer
    make(c, true); make(plain, false);
    // At 30 tokens 7 blocks are complete and 5 pooled: pooling is lazy.
    Qwen4ExpSnapshot backup, whole, plain_whole;
    for (auto * cache : {&c, &plain}) { fill(*cache); at(*cache, 30, 5, 512, {11, 12}); }
    save(c, backup, prompt(30, 1)); save(c, whole, prompt(30, 1)); save(plain, plain_whole, prompt(30, 1));
    Qwen4ExpSnapshot deeper, plain_deeper, thin, unrelated, unpooled, shallow;
    for (auto * cache : {&c, &plain}) { advance(*cache, 101); at(*cache, 50, 12, 1024, {21, 22}); }
    save(c, deeper, prompt(50, 1)); save(plain, plain_deeper, prompt(50, 1)); save(c, thin, prompt(50, 1));
    save(c, unrelated, prompt(50, 2));
    at(c, 50, 3, 1024, {21, 22});
    save(c, unpooled, prompt(50, 1));
    at(c, 20, 5, 512, {11, 12});
    save(c, shallow, prompt(20, 1));

    const size_t whole_bytes = ggml_backend_buffer_get_size(backup.buf);
    CHECK(!drop_qwen4exp_snapshot_rows(plain, backup));   // saved with the draft layer: not this layout
    CHECK(drop_qwen4exp_snapshot_rows(c, backup) && backup.state_only && !drop_qwen4exp_snapshot_rows(c, backup));
    CHECK(drop_qwen4exp_snapshot_rows(c, thin));
    CHECK(backup.cur_pos == 30 && backup.indexer_blocks == 5 && backup.mtp_prev_pos == 29 &&
          backup.kv_bucket_base == 512 && backup.tokens == prompt(30, 1));
    size_t host = 0;
    CHECK(ggml_backend_buffer_get_size(backup.buf) < whole_bytes);
    CHECK(ggml_backend_buffer_get_size(backup.buf) <= qwen4exp_snapshot_bytes(store, c, 30, &host, false));
    CHECK(host >= ggml_get_mem_size(backup.ctx) + backup.strips.capacity() * sizeof(backup.strips[0]));
    CHECK(qwen4exp_snapshot_bytes(store, c, 30, nullptr, false) ==
          qwen4exp_snapshot_bytes(store, c, 63, nullptr, false));   // the same at every length

    // The reference: the whole snapshot restored over a dirty cache.
    scribble(c);
    CHECK(restore_qwen4exp_snapshot(backend, whole, c));
    const auto expected = image(c);
    CHECK(c.cur_pos == 30 && c.indexer_blocks == 5 && c.mtp_prev_pos == 29 && c.kv_bucket_base == 512);
    // No donor, itself, a state-only one, a shallower one, one with fewer pooled blocks or of another prompt: refused,
    // with the cache as it was.
    scribble(c);
    at(c, 7, 1, 0, {});
    const auto dirty = image(c);
    const std::vector<const Qwen4ExpSnapshot *> refused = {nullptr, &backup, &thin, &shallow, &unpooled, &unrelated};
    for (const Qwen4ExpSnapshot * donor : refused) {
        CHECK(!restore_qwen4exp_snapshot(backend, backup, c, donor));
        CHECK(image(c) == dirty);
    }
    CHECK(restore_qwen4exp_snapshot(backend, backup, c, &deeper) && image(c) == expected);
    scribble(c);
    CHECK(restore_qwen4exp_snapshot(backend, whole, c, &shallow) && image(c) == expected);   // whole: no donor

    // Into a slot without the draft layer, from either donor.
    scribble(plain);
    CHECK(restore_qwen4exp_snapshot(backend, whole, plain));
    const auto plain_expected = image(plain);
    for (const Qwen4ExpSnapshot * donor : {&deeper, &plain_deeper}) {
        scribble(plain);
        CHECK(restore_qwen4exp_snapshot(backend, backup, plain, donor) && image(plain) == plain_expected);
    }
    // A donor without the draft layer: the trunk, and no draft state, as from a whole snapshot without it.
    scribble(c);
    CHECK(restore_qwen4exp_snapshot(backend, plain_whole, c) && c.mtp_prev_pos == -1);
    const auto undrafted = image(c);
    scribble(c);
    CHECK(restore_qwen4exp_snapshot(backend, backup, c, &plain_deeper) && image(c) == undrafted);

    for (auto * s : {&backup, &whole, &plain_whole, &deeper, &plain_deeper, &thin, &unrelated, &unpooled, &shallow}) {
        free_qwen4exp_snapshot(*s);
    }
    free_qwen4exp_cache(c);
    free_qwen4exp_cache(plain);
    std::printf("PASS state-only backup restores with a deeper snapshot's rows byte for byte, refuses donors that "
                "cannot supply them (%s memory)\n", store == backend ? "device" : "system");
}

static void memory(ggml_backend_t backend) {
    // Declare production geometry without allocating its multi-GB payload.
    Qwen4ExpCache c;
    c.max_ctx = 131072;
    c.ctx = ggml_init({256 * ggml_tensor_overhead(), nullptr, true});
    auto kv = [&]() { return ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, 256, c.max_ctx, 2); };
    for (int i = 0; i < 12; ++i) {
        c.attn_k.push_back(kv()); c.attn_v.push_back(kv());
        c.indexer_raw.push_back(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 128, c.max_ctx));
        c.indexer_k.push_back(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 128, c.max_ctx / 4 + 1));
    }
    for (int i = 0; i < 36; ++i) {
        c.ssm_state.push_back(ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 128, 128, 48));
        c.conv_state.push_back(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 3, 10240));
    }
    c.ple_conv_state.push_back(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 9, 10240));
    CHECK(qwen4exp_snapshot_bytes(backend, c, 65536) == 2231967744ULL);
    CHECK(qwen4exp_snapshot_bytes(backend, c, 131072) == 4345896960ULL);
    c.mtp_k = kv(); c.mtp_v = kv();
    c.mtp_prev_hidden = ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 10240);
    CHECK(qwen4exp_snapshot_bytes(backend, c, 65536) == 2366224384ULL);
    CHECK(qwen4exp_snapshot_bytes(backend, c, 131072) == 4614371328ULL);
    // A state-only backup: the recurrent, conv and PLE state and the MTP carry row, at any length.
    CHECK(qwen4exp_snapshot_bytes(backend, c, 65536, nullptr, false) == 118079488ULL);
    CHECK(qwen4exp_snapshot_bytes(backend, c, 131072, nullptr, false) == 118079488ULL);
    std::puts("PASS device bytes (MTP): 64Ki=2366224384 128Ki=4614371328 state-only=118079488");
    free_qwen4exp_cache(c);
}

// KVFlash: a pooled cache's rows, masks and snapshots. While the context fits the pool the rows are the plain cache's;
// past it, positions page out least recently used first (the sink chunk stays), a forward's own rows all stay
// resident, masks follow the position each slot holds, a relocated prefix publishes a point-state snapshot whose
// restore truncates the live pager, and a whole snapshot's restore lands identity-mapped.
static void kvflash(ggml_backend_t backend) {
    constexpr int pool = 512;
    Qwen4ExpCache c;
    c.max_ctx = 4096;
    c.ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    auto kv = [&]() { return ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, 8, pool, 2); };
    c.attn_k = {kv(), kv()}; c.attn_v = {kv(), kv()};
    c.indexer_raw = c.indexer_k = {nullptr, nullptr};   // a pooled cache attends densely
    c.ssm_state = {ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 4, 4, 2)};
    c.conv_state = {ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 3, 16)};
    c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, backend);
    CHECK(c.buf);
    ggml_backend_buffer_clear(c.buf, 0);
    KvFlashConfig cfg;
    cfg.pool_tokens = pool;
    c.kvflash = std::make_unique<KvFlashPager>();
    c.kvflash->set_pinned_host_backing(false);
    CHECK(c.kvflash->attach(cfg, c.attn_k, c.attn_v));

    CHECK(qwen4exp_attn_cap(c) == pool);
    CHECK(qwen4exp_attn_rows(c, 100) == 100 && qwen4exp_attn_rows(c, 4000) == pool);
    CHECK(qwen4exp_max_forward_rows(c) == pool - 128);
    CHECK(!qwen4exp_kvflash_reserve(c, 0, pool - 127));   // it would page out its own first chunk
    // The plain cache: the K/V rows are the positions.
    Qwen4ExpCache plain;
    plain.max_ctx = c.max_ctx;
    CHECK(qwen4exp_kv_row(plain, 77) == 77 && qwen4exp_attn_rows(plain, 4000) == 4000);
    auto mask = [](const Qwen4ExpCache & cache, int64_t cols, int64_t q) {
        std::vector<ggml_fp16_t> m((size_t) cols);
        qwen4exp_causal_mask(cache, m.data(), cols, q);
        return m;
    };
    // Identity while the context fits.
    CHECK(qwen4exp_kvflash_reserve(c, 0, 300));
    for (int p = 0; p < 300; ++p) CHECK(qwen4exp_kv_row(c, p) == p);
    for (int q : {0, 63, 64, 299}) CHECK(mask(c, 300, q) == mask(plain, 300, q));
    for (auto * t : c.attn_k) ggml_backend_tensor_memset(t, 0x3c, 0, 300 * t->nb[1]);   // F16 1.0 on head 0's rows
    c.cur_pos = 300;
    Qwen4ExpSnapshot s, relocated;
    CHECK(!qwen4exp_snapshot_rows_in_pager(c));
    CHECK(save_qwen4exp_snapshot(backend, backend, c, s));
    CHECK(!s.rows_in_pager);
    // The pooled strips stop at the pool; the snapshot sizes say so.
    CHECK(qwen4exp_snapshot_bytes(backend, c, c.max_ctx) == qwen4exp_snapshot_bytes(backend, c, pool));
    CHECK(qwen4exp_snapshot_bytes(backend, c, pool) > qwen4exp_snapshot_bytes(backend, c, pool - 64));

    // Decode past the pool; then a 300-row forward keeps all of its rows resident at once.
    for (int p = 300; p < 2000; ++p) CHECK(qwen4exp_kvflash_reserve(c, p, 1));
    CHECK(qwen4exp_kvflash_reserve(c, 2000, 300));
    c.cur_pos = 2300;
    CHECK(c.kvflash->stats().page_outs > 0);
    std::set<int32_t> rows;
    for (int p = 2000; p < 2300; ++p) CHECK(qwen4exp_kv_row(c, p) >= 0 && rows.insert(qwen4exp_kv_row(c, p)).second);
    std::set<int32_t> held;
    for (int32_t pos : c.kvflash_slot_pos) if (pos >= 0) CHECK(held.insert(pos).second);
    CHECK(qwen4exp_kv_row(c, 0) == 0 && qwen4exp_kv_row(c, 63) == 63);   // the sink chunk
    CHECK(qwen4exp_kv_row(c, 64) < 0);                                    // the oldest chunk past it
    const auto m = mask(c, qwen4exp_attn_rows(c, 2300), 2100);
    for (size_t slot = 0; slot < m.size(); ++slot) {
        const int32_t pos = c.kvflash_slot_pos[slot];
        CHECK((m[slot] == ggml_fp32_to_fp16(0.0f)) == (pos >= 0 && pos <= 2100));
    }
    // Past the pool the rows stay in the pager: the snapshot is the point state, and a restore truncates the live
    // pager back to its position (the backend checks the live tokens extend the snapshot's). No disk form.
    ggml_backend_tensor_memset(c.ssm_state[0], 0x11, 0, ggml_nbytes(c.ssm_state[0]));
    CHECK(qwen4exp_snapshot_rows_in_pager(c));   // the seq engine refuses this capture: its slots restore cold
    CHECK(save_qwen4exp_snapshot(backend, backend, c, relocated));
    CHECK(relocated.rows_in_pager && relocated.strips.size() == 2 && relocated.cur_pos == 2300);
    CHECK(export_qwen4exp_snapshot("layout", relocated).empty());
    CHECK(!drop_qwen4exp_snapshot_rows(c, relocated) && relocated.rows_in_pager);   // no rows of its own to drop
    for (int p = 2300; p < 2600; ++p) CHECK(qwen4exp_kvflash_reserve(c, p, 1));
    c.cur_pos = 2600;
    ggml_backend_tensor_memset(c.ssm_state[0], 0x22, 0, ggml_nbytes(c.ssm_state[0]));
    CHECK(restore_qwen4exp_snapshot(backend, relocated, c));
    CHECK(c.cur_pos == 2300 && qwen4exp_kv_row(c, 0) == 0 && qwen4exp_kv_row(c, 2299) >= 0);
    for (int p = 2304; p < 2600; ++p) CHECK(qwen4exp_kv_row(c, p) < 0);   // 2300..2303 share the kept chunk, zeroed
    for (auto [live, copy] : relocated.strips) CHECK(bytes(live) == bytes(copy));
    CHECK(restore_qwen4exp_snapshot(backend, s, c));
    CHECK(!restore_qwen4exp_snapshot(backend, relocated, c));   // a shorter live cache lacks its rows
    free_qwen4exp_snapshot(relocated);
    CHECK(c.cur_pos == 300 && c.kvflash->is_identity() && c.kvflash->stats().host_bytes == 0);
    for (int p = 0; p < 300; ++p) CHECK(qwen4exp_kv_row(c, p) == p);
    for (auto [live, copy] : s.strips) CHECK(bytes(live) == bytes(copy));
    // Self-contained CoW KVFlash snapshot past the pool: captures pager chunks + non-KV strips and restores into a
    // brand-new cold cache bit-exact, surviving mutation and reset of the source cache via copy-on-write.
    {
        auto make_cache = [&](Qwen4ExpCache & dst) {
            dst.max_ctx = 4096;
            dst.ctx = ggml_init({24 * ggml_tensor_overhead(), nullptr, true});
            auto kv_t = [&]() { return ggml_new_tensor_3d(dst.ctx, GGML_TYPE_F16, 8, pool, 2); };
            auto ir_t = [&]() { return ggml_new_tensor_2d(dst.ctx, GGML_TYPE_F16, 16, dst.max_ctx); };
            auto ik_t = [&]() { return ggml_new_tensor_2d(dst.ctx, GGML_TYPE_F32, 16, dst.max_ctx / 4 + 1); };
            dst.attn_k = {kv_t(), kv_t()};
            dst.attn_v = {kv_t(), kv_t()};
            dst.indexer_raw = {ir_t(), ir_t()};
            dst.indexer_k = {ik_t(), ik_t()};
            dst.ssm_state = {ggml_new_tensor_3d(dst.ctx, GGML_TYPE_F32, 4, 4, 2)};
            dst.conv_state = {ggml_new_tensor_2d(dst.ctx, GGML_TYPE_F32, 3, 16)};
            dst.buf = ggml_backend_alloc_ctx_tensors(dst.ctx, backend);
            CHECK(dst.buf);
            ggml_backend_buffer_clear(dst.buf, 0);
            dst.kv_dirty_rows = dst.indexer_dirty_blocks = 0;
            dst.kvflash = std::make_unique<KvFlashPager>();
            dst.kvflash->set_pinned_host_backing(false);
            CHECK(dst.kvflash->attach(cfg, dst.attn_k, dst.attn_v));
        };
        Qwen4ExpCache c1, c2;
        make_cache(c1);
        make_cache(c2);

        for (int p = 0; p < 300; ++p) CHECK(qwen4exp_kvflash_reserve(c1, p, 1));
        for (auto * t : c1.attn_k) ggml_backend_tensor_memset(t, 0x4a, 0, ggml_nbytes(t));
        for (auto * t : c1.attn_v) ggml_backend_tensor_memset(t, 0x5b, 0, ggml_nbytes(t));
        for (int p = 300; p < 2300; ++p) CHECK(qwen4exp_kvflash_reserve(c1, p, 1));
        c1.cur_pos = 2300;
        c1.indexer_blocks = 2300 / 4;
        CHECK(qwen4exp_snapshot_rows_in_pager(c1));
        CHECK(c1.kvflash->stats().page_outs > 0);
        // Stamp deterministic distinct bytes into resident KV, indexer_raw, indexer_k, and recurrent state.
        for (auto * t : c1.attn_k) ggml_backend_tensor_memset(t, 0x4e, 0, ggml_nbytes(t));
        for (auto * t : c1.attn_v) ggml_backend_tensor_memset(t, 0x5f, 0, ggml_nbytes(t));
        for (auto * t : c1.indexer_raw) ggml_backend_tensor_memset(t, 0x2c, 0, (size_t)2300 * t->nb[1]);
        for (auto * t : c1.indexer_k) ggml_backend_tensor_memset(t, 0x3d, 0, (size_t)c1.indexer_blocks * t->nb[1]);
        ggml_backend_tensor_memset(c1.ssm_state[0], 0x6e, 0, ggml_nbytes(c1.ssm_state[0]));
        ggml_backend_tensor_memset(c1.conv_state[0], 0x7f, 0, ggml_nbytes(c1.conv_state[0]));

        const std::vector<int32_t> expected_slot_pos = c1.kvflash_slot_pos;
        const auto expected_k = bytes(c1.attn_k[0]);
        const auto expected_v = bytes(c1.attn_v[0]);
        const auto expected_iraw = bytes(c1.indexer_raw[0]);
        const auto expected_ik = bytes(c1.indexer_k[0]);
        const auto expected_ssm = bytes(c1.ssm_state[0]);
        const auto expected_conv = bytes(c1.conv_state[0]);
        // Pick an evicted chunk and verify CoW shares its host buffer (use_count > 1) and preserves its bytes.
        int evicted_chunk = -1;
        for (int ch = 1; ch < c1.kvflash->n_chunks(); ++ch) {
            if (!c1.kvflash->is_resident(ch) && c1.kvflash->host_k_seg(ch, 0, 0)) {
                evicted_chunk = ch;
                break;
            }
        }
        CHECK(evicted_chunk >= 0);
        const std::vector<uint8_t> expected_evicted(
            c1.kvflash->host_k_seg(evicted_chunk, 0, 0),
            c1.kvflash->host_k_seg(evicted_chunk, 0, 0) + c1.kvflash->k_seg_bytes());

        Qwen4ExpSnapshot cold_snap;
        CHECK(save_qwen4exp_snapshot(backend, backend, c1, cold_snap, nullptr, /*capture_pager=*/true));
        CHECK(!cold_snap.rows_in_pager && cold_snap.kvflash_snap && cold_snap.kvflash_snap->valid());
        CHECK(cold_snap.kvflash_snap->chunks[(size_t)evicted_chunk].host.use_count() > 1);
        CHECK(qwen4exp_snapshot_resident_bytes(cold_snap) <=
              qwen4exp_snapshot_bytes(backend, c1, 2300, nullptr, true, /*include_pager=*/true));
        CHECK(export_qwen4exp_snapshot("layout", cold_snap).empty());
        CHECK(!drop_qwen4exp_snapshot_rows(c1, cold_snap));

        // Mutate (partial truncate through evicted chunk) and reset source cache c1: CoW must protect cold_snap.
        c1.kvflash->truncate(evicted_chunk * c1.kvflash->chunk_tokens() + 1);
        reset_qwen4exp_state(backend, c1);
        CHECK(c1.cur_pos == 0);

        // Restore into completely cold c2 and verify bit-exact parity.
        CHECK(restore_qwen4exp_snapshot(backend, cold_snap, c2));
        CHECK(c2.cur_pos == 2300 && c2.indexer_blocks == 2300 / 4);
        CHECK(c2.kvflash_slot_pos == expected_slot_pos);
        CHECK(bytes(c2.attn_k[0]) == expected_k);
        CHECK(bytes(c2.attn_v[0]) == expected_v);
        CHECK(bytes(c2.indexer_raw[0]) == expected_iraw);
        CHECK(bytes(c2.indexer_k[0]) == expected_ik);
        CHECK(bytes(c2.ssm_state[0]) == expected_ssm);
        CHECK(bytes(c2.conv_state[0]) == expected_conv);
        CHECK(!c2.kvflash->is_resident(evicted_chunk));
        const uint8_t * c2_evicted = c2.kvflash->host_k_seg(evicted_chunk, 0, 0);
        CHECK(c2_evicted != nullptr);
        CHECK(std::memcmp(c2_evicted, expected_evicted.data(), expected_evicted.size()) == 0);

        free_qwen4exp_snapshot(cold_snap);
        free_qwen4exp_cache(c2);
        free_qwen4exp_cache(c1);
        std::puts("PASS KVFlash CoW host archive: cold-slot restore past the pool + CoW mutation safety");
    }

    // Two-pass tail rewind residency: reselect protects the replay tail, truncate(tail_pos, refill=false)
    // returns those tail blocks to free_blocks_ without refilling, and Pass 2 tail replay causes zero evictions
    // of recalled chunks.
    {
        Qwen4ExpCache r;
        r.max_ctx = 4096;
        r.ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
        auto kv_t = [&]() { return ggml_new_tensor_3d(r.ctx, GGML_TYPE_F16, 8, pool, 2); };
        r.attn_k = {kv_t(), kv_t()};
        r.attn_v = {kv_t(), kv_t()};
        r.ssm_state = {ggml_new_tensor_3d(r.ctx, GGML_TYPE_F32, 4, 4, 2)};
        r.conv_state = {ggml_new_tensor_2d(r.ctx, GGML_TYPE_F32, 3, 16)};
        r.buf = ggml_backend_alloc_ctx_tensors(r.ctx, backend);
        CHECK(r.buf);
        ggml_backend_buffer_clear(r.buf, 0);
        r.kv_dirty_rows = r.indexer_dirty_blocks = 0;
        r.kvflash = std::make_unique<KvFlashPager>();
        r.kvflash->set_pinned_host_backing(false);
        CHECK(r.kvflash->attach(cfg, r.attn_k, r.attn_v));

        // Fill past the 512-tok (8-chunk) pool up to tail_pos=1024 (16 chunks), save point-only tail_snap,
        // then prefill a 192-tok (3-chunk) tail to 1216 (19 chunks).
        const int tail_pos = 1024, prompt_end = 1216;
        for (int p = 0; p < tail_pos; ++p) CHECK(qwen4exp_kvflash_reserve(r, p, 1));
        r.cur_pos = tail_pos;
        Qwen4ExpSnapshot tail_snap;
        CHECK(save_qwen4exp_snapshot(backend, backend, r, tail_snap));
        CHECK(tail_snap.rows_in_pager);
        for (int p = tail_pos; p < prompt_end; ++p) CHECK(qwen4exp_kvflash_reserve(r, p, 1));
        r.cur_pos = prompt_end;

        // Recall picks 4 evicted early chunks (2, 3, 4, 5) while protecting the 3 replay-tail chunks (16, 17, 18).
        const int ct = r.kvflash->chunk_tokens();
        const int n_chunks = (prompt_end + ct - 1) / ct;
        // reselect(tail) protects c > cur_chunk_ - 1 - tail (i.e. tail + 1 trailing chunks).
        const int replay_tail = (n_chunks - 1) - (tail_pos / ct);
        CHECK(replay_tail == 2);
        {
            ScopedScoreHook hook(*r.kvflash);
            r.kvflash->score_hook = [](int c) -> float {
                if (c >= 2 && c <= 5) return 100.f;
                return 1.f;
            };
            r.kvflash->reselect(replay_tail);
            for (int c = 2; c <= 5; ++c) CHECK(r.kvflash->is_resident(c));

            // Rewind without refilling freed tail slots, then replay [tail_pos..prompt_end): zero evictions!
            const int64_t evictions_before = r.kvflash->stats().page_outs;
            CHECK(restore_qwen4exp_snapshot(backend, tail_snap, r, nullptr, false, /*refill_pager=*/false));
            for (int c = 2; c <= 5; ++c) CHECK(r.kvflash->is_resident(c));
            for (int p = tail_pos; p < prompt_end; ++p) CHECK(qwen4exp_kvflash_reserve(r, p, 1));
            r.cur_pos = prompt_end;
            CHECK(r.kvflash->stats().page_outs == evictions_before);
            for (int c = 2; c <= 5; ++c) CHECK(r.kvflash->is_resident(c));
        }

        free_qwen4exp_snapshot(tail_snap);
        free_qwen4exp_cache(r);
        std::puts("PASS KVFlash two-pass tail replay residency: zero evictions of recalled chunks");
    }

    // Exercise pinned host backing (cudaMallocHost / cudaFreeHost) + async DMA CoW lifetimes on GPU when present.
#ifdef KVFLASH_HAS_ASYNC_DMA
    if (ggml_backend_cuda_get_device_count() > 0) {
        ggml_backend_t gpu = ggml_backend_cuda_init(0);
        CHECK(gpu);
        ggml_backend_t host_store = create_snapshot_backend(gpu);
        CHECK(host_store);
        auto make_gpu_cache = [&](Qwen4ExpCache & dst) {
            dst.max_ctx = 4096;
            dst.ctx = ggml_init({24 * ggml_tensor_overhead(), nullptr, true});
            auto kv_t = [&]() { return ggml_new_tensor_3d(dst.ctx, GGML_TYPE_F16, 8, pool, 2); };
            auto ir_t = [&]() { return ggml_new_tensor_2d(dst.ctx, GGML_TYPE_F16, 16, dst.max_ctx); };
            auto ik_t = [&]() { return ggml_new_tensor_2d(dst.ctx, GGML_TYPE_F32, 16, dst.max_ctx / 4 + 1); };
            dst.attn_k = {kv_t(), kv_t()};
            dst.attn_v = {kv_t(), kv_t()};
            dst.indexer_raw = {ir_t(), ir_t()};
            dst.indexer_k = {ik_t(), ik_t()};
            dst.ssm_state = {ggml_new_tensor_3d(dst.ctx, GGML_TYPE_F32, 4, 4, 2)};
            dst.conv_state = {ggml_new_tensor_2d(dst.ctx, GGML_TYPE_F32, 3, 16)};
            dst.buf = ggml_backend_alloc_ctx_tensors(dst.ctx, gpu);
            CHECK(dst.buf);
            ggml_backend_buffer_clear(dst.buf, 0);
            dst.kv_dirty_rows = dst.indexer_dirty_blocks = 0;
            dst.kvflash = std::make_unique<KvFlashPager>();
            dst.kvflash->set_pinned_host_backing(true);
            CHECK(dst.kvflash->attach(cfg, dst.attn_k, dst.attn_v));
        };
        Qwen4ExpCache g1, g2;
        make_gpu_cache(g1);
        make_gpu_cache(g2);
        for (int p = 0; p < 300; ++p) CHECK(qwen4exp_kvflash_reserve(g1, p, 1));
        for (auto * t : g1.attn_k) ggml_backend_tensor_memset(t, 0x41, 0, ggml_nbytes(t));
        for (auto * t : g1.attn_v) ggml_backend_tensor_memset(t, 0x52, 0, ggml_nbytes(t));
        for (int p = 300; p < 2300; ++p) CHECK(qwen4exp_kvflash_reserve(g1, p, 1));
        g1.cur_pos = 2300;
        g1.indexer_blocks = 2300 / 4;
        for (auto * t : g1.indexer_raw) ggml_backend_tensor_memset(t, 0x29, 0, (size_t)2300 * t->nb[1]);
        ggml_backend_tensor_memset(g1.ssm_state[0], 0x67, 0, ggml_nbytes(g1.ssm_state[0]));
        ggml_backend_synchronize(gpu);

        int ev_ch = -1;
        for (int ch = 1; ch < g1.kvflash->n_chunks(); ++ch) {
            if (!g1.kvflash->is_resident(ch) && g1.kvflash->host_k_seg(ch, 0, 0)) { ev_ch = ch; break; }
        }
        CHECK(ev_ch >= 0);
        const auto exp_slot_pos = g1.kvflash_slot_pos;
        const auto exp_k = bytes(g1.attn_k[0]);
        const auto exp_ssm = bytes(g1.ssm_state[0]);
        const std::vector<uint8_t> exp_ev(
            g1.kvflash->host_k_seg(ev_ch, 0, 0),
            g1.kvflash->host_k_seg(ev_ch, 0, 0) + g1.kvflash->k_seg_bytes());

        Qwen4ExpSnapshot gpu_snap;
        CHECK(save_qwen4exp_snapshot(gpu, host_store, g1, gpu_snap, nullptr, /*capture_pager=*/true));
        CHECK(gpu_snap.kvflash_snap && gpu_snap.kvflash_snap->chunks[(size_t)ev_ch].host->pinned);
        CHECK(gpu_snap.kvflash_snap->chunks[(size_t)ev_ch].host.use_count() > 1);

        // Truncate + reset g1, then restore pinned CoW archive into cold g2 on GPU.
        g1.kvflash->truncate(ev_ch * g1.kvflash->chunk_tokens() + 1);
        reset_qwen4exp_state(gpu, g1);
        CHECK(restore_qwen4exp_snapshot(gpu, gpu_snap, g2));
        CHECK(g2.cur_pos == 2300 && g2.kvflash_slot_pos == exp_slot_pos);
        CHECK(bytes(g2.attn_k[0]) == exp_k);
        CHECK(bytes(g2.ssm_state[0]) == exp_ssm);
        const uint8_t * g2_ev = g2.kvflash->host_k_seg(ev_ch, 0, 0);
        CHECK(g2_ev != nullptr && std::memcmp(g2_ev, exp_ev.data(), exp_ev.size()) == 0);

        free_qwen4exp_snapshot(gpu_snap);
        free_qwen4exp_cache(g2);
        free_qwen4exp_cache(g1);
        free_snapshot_backend(host_store, gpu);
        ggml_backend_free(gpu);
        std::puts("PASS KVFlash pinned GPU CoW host archive: cudaMallocHost/async DMA cold-slot restore");
    }
#endif

    reset_qwen4exp_state(backend, c);
    CHECK(qwen4exp_kv_row(c, 0) < 0);
    free_qwen4exp_snapshot(s);
    free_qwen4exp_cache(c);
    CHECK(!c.kvflash);
    std::puts("PASS KVFlash pooled rows: identity fit, LRU paging past the pool, slot-space masks, pager-held snapshot past the pool");
}

// A restore of a pager-held snapshot drops the pager's rows but leaves the draft layer's rows past it written, so a
// later restore of a shorter whole snapshot still clears them.
static void kvflash_pager_restore_keeps_dirty_rows(ggml_backend_t backend) {
    constexpr int pool = 512;
    Qwen4ExpCache c;
    c.max_ctx = 4096;
    c.ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    auto kv = [&](int64_t rows) { return ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, 8, rows, 2); };
    c.attn_k = {kv(pool)}; c.attn_v = {kv(pool)};
    c.indexer_raw = c.indexer_k = {nullptr};
    c.mtp_k = kv(c.max_ctx); c.mtp_v = kv(c.max_ctx);
    c.ssm_state = {ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 4, 4, 2)};
    c.conv_state = {ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 3, 16)};
    c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, backend);
    CHECK(c.buf);
    ggml_backend_buffer_clear(c.buf, 0);
    c.kv_dirty_rows = c.indexer_dirty_blocks = 0;  // as create_qwen4exp_cache leaves them
    KvFlashConfig cfg;
    cfg.pool_tokens = pool;
    c.kvflash = std::make_unique<KvFlashPager>();
    c.kvflash->set_pinned_host_backing(false);
    CHECK(c.kvflash->attach(cfg, c.attn_k, c.attn_v));
    auto advance = [&](int from, int to) {
        for (int p = from; p < to; ++p) CHECK(qwen4exp_kvflash_reserve(c, p, 1));
        c.cur_pos = to;
        c.mtp_prev_pos = to - 1;
        c.kv_dirty_rows = std::max(c.kv_dirty_rows, to);
    };
    Qwen4ExpSnapshot whole, held;
    advance(0, 300);
    CHECK(save_qwen4exp_snapshot(backend, backend, c, whole) && !whole.rows_in_pager && whole.mtp);
    advance(300, 2300);
    CHECK(save_qwen4exp_snapshot(backend, backend, c, held) && held.rows_in_pager);
    advance(2300, 2600);
    for (auto * t : {c.mtp_k, c.mtp_v}) {
        for (int64_t h = 0; h < t->ne[2]; ++h) ggml_backend_tensor_memset(t, 0x3c, (size_t) h * t->nb[2], 2600 * t->nb[1]);
    }
    CHECK(restore_qwen4exp_snapshot(backend, held, c) && c.cur_pos == 2300);
    CHECK(restore_qwen4exp_snapshot(backend, whole, c) && c.cur_pos == 300);
    for (auto * t : {c.mtp_k, c.mtp_v}) {
        const auto b = bytes(t);
        for (int64_t h = 0; h < t->ne[2]; ++h) {
            const size_t row0 = (size_t) h * t->nb[2];
            CHECK(std::all_of(b.begin() + row0 + 299 * t->nb[1], b.begin() + row0 + 2600 * t->nb[1],
                              [](char x) { return x == 0; }));
        }
    }
    free_qwen4exp_snapshot(held);
    free_qwen4exp_snapshot(whole);
    free_qwen4exp_cache(c);
    std::puts("PASS a pager-held restore keeps the draft rows past it dirty for the next whole restore");
}

// expert_gpu >= 0 runs split mode (the routed experts on that GPU), with the hot experts of `placement` if given.
static void model(const char * path, int width, int chunk, int ctx, int expert_gpu, const char * placement) {
    Qwen4ExpBackendConfig cfg;
    cfg.model_path = path; cfg.verify_width = width; cfg.chunk = chunk;
    cfg.device.max_ctx = chunk == 0 && ctx == 262144 ? 131072 : ctx;
    if (expert_gpu >= 0) {
        DevicePlacement expert;
        expert.backend = cfg.device.backend;
        expert.gpu = expert_gpu;
        cfg.expert_device = expert;
        if (placement) cfg.expert_placement_path = placement;
    }
    Qwen4ExpBackend b(cfg);
    CHECK(b.init());
    const bool hot = expert_gpu >= 0 && placement;
    CHECK(Qwen4ExpPrefixTest::hot_experts_resident(b) == hot);
    if (chunk == 0 && ctx == 262144) {
        Qwen4ExpPrefixTest::plan(b, 131072);
        Qwen4ExpPrefixTest::plan(b, 262144);
    }
    Tokenizer tokenizer;
    CHECK(tokenizer.load_from_gguf(path));
    GenerateRequest r;
    std::string source = "<|im_start|>system\nReview this code when asked.\n";
    for (int i = 0; i < 400; ++i) source += "int increment(int value) { return value + 1; }\n";
    const auto tail = tokenizer.encode("\n<|im_end|>\n<|im_start|>user\nPrint integers 1 through 100 separated by spaces."
                                       "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    r.prompt = tokenizer.encode(source);
    CHECK(r.prompt.size() > 2309 && tail.size() < 100);
    r.prompt.resize(2309 - tail.size());
    r.prompt.insert(r.prompt.end(), tail.begin(), tail.end());
    r.n_gen = 32;
    r.restore_points = {1, 129, 257, 2051, 2052, 2200}; // singleton carry + QSA partial blocks
    r.snap_slot = 0; r.snap_pos = 2051;
    auto cold = b.generate(r, {});
    CHECK(cold.ok() && cold.tokens.size() > 3);
    CHECK(b.snapshot_cur_pos(0) == 2051);
    auto warm = b.restore_and_generate(0, r, {});
    CHECK(warm.ok() && warm.tokens == cold.tokens && warm.restored_prefix_tokens == 2051);
    // A restored request must capture a later cut, including inside its first
    // auto chunk, while the source snapshot remains resident (session 75e).
    r.snap_slot = 1; r.snap_pos = 2200;
    warm = b.restore_and_generate(0, r, {});
    CHECK(warm.ok() && warm.tokens == cold.tokens && warm.restored_prefix_tokens == 2051);
    CHECK(b.snapshot_cur_pos(0) == 2051 && b.snapshot_cur_pos(1) == 2200);
    warm = b.restore_and_generate(1, r, {});
    CHECK(warm.ok() && warm.tokens == cold.tokens && warm.restored_prefix_tokens == 2200);
    // Force the same continuation through the single-checkpoint budget path.
    const size_t allowance = Qwen4ExpPrefixTest::limit(b, b.snapshot_bytes_estimate(2200));
    b.snapshot_free(1);
    warm = b.restore_and_generate(0, r, {});
    CHECK(warm.ok() && warm.tokens == cold.tokens && warm.restored_prefix_tokens == 2051);
    CHECK(!b.snapshot_used(0) && b.snapshot_cur_pos(1) == 2200);
    warm = b.restore_and_generate(1, r, {});
    CHECK(warm.ok() && warm.tokens == cold.tokens && warm.restored_prefix_tokens == 2200);
    Qwen4ExpPrefixTest::limit(b, allowance);
    b.snapshot_free(1);
    r.snap_slot = 0; r.snap_pos = 2051;
    cold = b.generate(r, {}); // replenish the ancestor for the remaining lifecycle
    CHECK(cold.ok() && b.snapshot_cur_pos(0) == 2051);
    // A state-only backup of the ancestor restores with the rows of the deeper snapshot, as the whole one did;
    // without them it recomputes.
    r.snap_slot = 1; r.snap_pos = 2200;
    CHECK(b.restore_and_generate(0, r, {}).ok() && b.snapshot_cur_pos(1) == 2200);
    CHECK(b.snapshot_drop_kv(0) && b.snapshot_state_only(0) && b.snapshot_cur_pos(0) == 2051);
    auto backup = r;
    backup.snap_slot = -1; backup.restore_kv_slot = 1;
    warm = b.restore_and_generate(0, backup, {});
    CHECK(warm.ok() && warm.tokens == cold.tokens && warm.restored_prefix_tokens == 2051);
    backup.restore_kv_slot = -1;
    warm = b.restore_and_generate(0, backup, {});
    CHECK(warm.ok() && warm.tokens == cold.tokens && warm.restored_prefix_tokens == 0);
    b.snapshot_free(1);
    r.snap_slot = 0; r.snap_pos = 2051;
    cold = b.generate(r, {});
    CHECK(cold.ok() && b.snapshot_cur_pos(0) == 2051 && !b.snapshot_state_only(0));
    // A changed suffix uses the shallower checkpoint; changing the prefix or
    // shortening it must recompute, never truncate the recurrent state.
    r.prompt[2201] = 42;
    warm = b.restore_and_generate(0, r, {});
    cold = b.generate(r, {});
    CHECK(warm.ok() && cold.ok() && warm.tokens == cold.tokens && warm.restored_prefix_tokens == 2051);
    r.prompt[13] = 42;
    warm = b.restore_and_generate(0, r, {});
    CHECK(warm.ok() && warm.restored_prefix_tokens == 0);
    cold = b.generate(r, {});
    CHECK(cold.ok() && warm.tokens == cold.tokens);
    auto shorter = r; shorter.prompt.resize(257); shorter.snap_slot = -1;
    warm = b.restore_and_generate(0, shorter, {});
    cold = b.generate(shorter, {});
    CHECK(warm.ok() && cold.ok() && warm.restored_prefix_tokens == 0 && warm.tokens == cold.tokens);

    // Cancel after capture, while the next chunk's host gather may be pending.
    r.snap_pos = 257; r.snap_slot = 1;
    DaemonIO cancel;
    int polls = 0;
    cancel.should_cancel = [&]() { return ++polls == 6; };
    auto stopped = b.generate(r, cancel);
    CHECK(stopped.error_code() == "cancelled" && b.snapshot_cur_pos(1) == 257);
    CHECK(!b.snapshot_save_deferred(2));
    warm = b.restore_and_generate(1, r, {});
    cold = b.generate(r, {});
    CHECK(warm.ok() && cold.ok() && warm.tokens == cold.tokens && warm.restored_prefix_tokens == 257);

    // Prefill-only saves maintain MTP even though they do not speculate.
    auto pre = r; pre.n_gen = 0; pre.snap_slot = 2; pre.snap_pos = (int) pre.prompt.size();
    CHECK(b.generate(pre, {}).ok());
    CHECK(b.snapshot_cur_pos(2) == (int) pre.prompt.size());
    r.snap_slot = -1;
    warm = b.restore_and_generate(2, r, {});
    cold = b.generate(r, {});
    CHECK(warm.ok() && cold.ok() && warm.tokens == cold.tokens);
    // Deferred prefill: zero-copy continuation, then cold replay at its cut.
    CHECK(b.generate(pre, {}).ok() && b.snapshot_save_deferred(3));
    auto append = r;
    append.restore_points.push_back((int) r.prompt.size());
    append.prompt.insert(append.prompt.end(), 73, 42);
    CHECK(Qwen4ExpPrefixTest::equal(b, 2, "deferred publication"));

    // Isolate the first difference before decode can overwrite its evidence.
    // Cold captures the same 2309-token prefix inside the longer request.
    auto append_pre = append;
    append_pre.n_gen = 0; append_pre.snap_slot = 5; append_pre.snap_pos = (int) r.prompt.size();
    CHECK(b.restore_and_generate(3, append_pre, {}).ok() && b.snapshot_save(6));
    CHECK(b.generate(append_pre, {}).ok());
    const bool prefix_same = Qwen4ExpPrefixTest::equal(b, 2, "cold prefix", 5);
    const bool suffix_same = Qwen4ExpPrefixTest::equal(b, 6, "resident suffix vs cold");
    CHECK(b.restore_and_generate(2, append_pre, {}).ok());
    const bool copied_same = Qwen4ExpPrefixTest::equal(b, 6, "resident suffix vs copied");
    CHECK(prefix_same && suffix_same && copied_same);
    b.snapshot_free(5); b.snapshot_free(6);

    // Retain the original session-75 gate without diagnostic readbacks.
    CHECK(b.generate(pre, {}).ok() && b.snapshot_save_deferred(3));
    warm = b.restore_and_generate(3, append, {});
    CHECK(!b.snapshot_used(3));
    cold = b.generate(append, {});
    const bool untraced_same = same_tokens(warm, cold, "resident continuation");

    auto plain = append; plain.force_ar_decode = true;
    const auto ar = b.generate(plain, {});
    const bool natural_ar_same = same_tokens(warm, ar, "resident MTP vs AR");

    // Every proposed 99 is rejected against forced outputs 42..48. Compare
    // every retained logit row with cold MTP and AR; output substitution alone
    // must not conceal a bad verify/rollback. No readback waits for rollback.
    std::vector<float> warm_rows, cold_rows, ar_rows;
    auto reject = append; reject.n_gen = 8;
    reject.budget_hook.hard_limit_remaining = reject.n_gen;
    for (int i = 0; i < reject.n_gen; ++i) reject.budget_hook.close_token_ids.push_back(42 + i % 7);
    CHECK(b.generate(pre, {}).ok() && b.snapshot_save_deferred(3));
    Qwen4ExpPrefixTest::rejection_hook(b, &warm_rows);
    const auto rejected_warm = b.restore_and_generate(3, reject, {});
    Qwen4ExpPrefixTest::rejection_hook(b, &cold_rows);
    const auto rejected_cold = b.generate(reject, {});
    Qwen4ExpPrefixTest::rejection_hook(b, &ar_rows);
    reject.force_ar_decode = true;
    const auto rejected_ar = b.generate(reject, {});
    Qwen4ExpPrefixTest::unhook(b);
    CHECK(same_tokens(rejected_warm, rejected_cold, "forced reject resident"));
    CHECK(same_tokens(rejected_warm, rejected_ar, "forced reject AR"));
    CHECK(width == 1 || (rejected_warm.spec_decode_ran && rejected_warm.accept_rate == 0.0f));
    CHECK(!warm_rows.empty() && warm_rows.size() == cold_rows.size() && warm_rows.size() == ar_rows.size());
    CHECK(std::memcmp(warm_rows.data(), cold_rows.data(), warm_rows.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(warm_rows.data(), ar_rows.data(), warm_rows.size() * sizeof(float)) == 0);
    CHECK(untraced_same && natural_ar_same);

    // End on the first rejected verify row: no later AR/MTP graph drains the
    // rollback queue. Immediately reset and compare all prefix state bytes.
    auto eos = reject; eos.force_ar_decode = false;
    eos.budget_hook.close_token_ids = {42, tokenizer.eos_id()};
    auto restart = pre; restart.snap_slot = -1;
    CHECK(b.generate(pre, {}).ok() && b.snapshot_save_deferred(3));
    Qwen4ExpPrefixTest::rejection_hook(b);
    const auto ended = b.restore_and_generate(3, eos, {});
    Qwen4ExpPrefixTest::unhook(b);
    const auto restarted = b.generate(restart, {}); // no device readback between rollback and reset
    CHECK(ended.ok() && ended.tokens == eos.budget_hook.close_token_ids && restarted.ok());
    CHECK(width == 1 || (ended.spec_decode_ran && ended.accept_rate == 0.0f));
    CHECK(Qwen4ExpPrefixTest::equal(b, 2, "reset immediately after rejected EOS"));
    // Switching conversation materializes a deferred checkpoint before reset.
    CHECK(b.generate(pre, {}).ok() && b.snapshot_save_deferred(3));
    CHECK(b.generate(shorter, {}).ok() && b.snapshot_used(3));
    warm = b.restore_and_generate(3, append, {});
    CHECK(warm.ok() && warm.tokens == cold.tokens);

    // Force substitutions to exercise partial-accept rollback. The continuation
    // is unforced; compare it to cold T=1 replay of the generated prefix.
    auto gen = r;
    gen.budget_hook.hard_limit_remaining = gen.n_gen;
    for (int i = 0; i < gen.n_gen; ++i) gen.budget_hook.close_token_ids.push_back(42 + i % 7);
    auto turn = b.generate(gen, {});
    CHECK(turn.ok() && (int) turn.tokens.size() == gen.n_gen);
    if (width != 1) CHECK(turn.spec_decode_ran && turn.accept_rate < 1.0f);
    CHECK(b.snapshot_save_deferred(4));
    auto next = r;
    for (int p = (int) r.prompt.size(); p <= (int) r.prompt.size() + gen.n_gen; ++p) next.restore_points.push_back(p);
    next.prompt.insert(next.prompt.end(), turn.tokens.begin(), turn.tokens.end());
    next.prompt.insert(next.prompt.end(), 137, 43);
    warm = b.restore_and_generate(4, next, {});
    CHECK(warm.restored_prefix_tokens == (int) r.prompt.size() + gen.n_gen - 1);
    cold = b.generate(next, {});
    CHECK(warm.ok() && cold.ok() && warm.tokens == cold.tokens);
    // Decode cancellation cannot be exposed as a resident checkpoint.
    auto interrupted = r;
    interrupted.on_token = [](int32_t) { return false; };
    CHECK(b.generate(interrupted, {}).error_code() == "cancelled");
    CHECK(!b.snapshot_save(5));
    const auto before_park = b.generate(r, {});
    CHECK(before_park.ok());
    for (int i = 0; i < 6; ++i) { b.snapshot_free(i); CHECK(!b.snapshot_used(i)); }
    CHECK(b.park(ParkTarget::All));
    CHECK(b.snapshot_bytes_estimate(65536) == 0);
    CHECK(b.unpark(ParkTarget::All));
    // An unpark brings the target back as init did, hot experts included.
    CHECK(Qwen4ExpPrefixTest::hot_experts_resident(b) == hot);
    const auto after_unpark = b.generate(r, {});
    CHECK(after_unpark.ok() && after_unpark.tokens == before_park.tokens);
    std::printf("PASS backend prefix lifecycle, partial match, cancel, resident, MTP rollback width=%d%s\n", width,
                hot ? ", split with hot experts across park/unpark" : expert_gpu >= 0 ? ", split" : "");
}

int main(int argc, char ** argv) {
    rollback_reset();
    Qwen4ExpPrefixTest::budget();
    Qwen4ExpPrefixTest::state_budget();
    Qwen4ExpPrefixTest::pager_budget();
    auto backend = argc > 1 ? ggml_backend_cuda_init(0) : ggml_backend_cpu_init();
    CHECK(backend);
    copies(backend, backend);
    save_without_mtp_when_untracked(backend, backend);
    dirty_tail_tracked(backend, backend);
    state_backup(backend, backend);
    disk_form(backend, backend);
    rows_dropped_after_rebuild(backend, backend);
    const ggml_backend_t store = create_snapshot_backend(backend);
    if (store != backend) {
        copies(backend, store);
        save_without_mtp_when_untracked(backend, store);
        dirty_tail_tracked(backend, store);
        state_backup(backend, store);
        disk_form(backend, store);
        rows_dropped_after_rebuild(backend, store);
    }
    free_snapshot_backend(store, backend);
    memory(backend);
    kvflash(backend);
    kvflash_pager_restore_keeps_dirty_rows(backend);
    Qwen4ExpPrefixTest::seq_kvflash_host_cache(backend);
    Qwen4ExpPrefixTest::batch_engine_followup_and_lookahead(backend);
    Qwen4ExpPrefixTest::batch_engine_step_failure_clears_capture(backend);
    ggml_backend_free(backend);
    // test_qwen4exp_prefix_cache MODEL [width] [chunk] [ctx] [expert_gpu] [placement.csv]
    if (argc > 1) model(argv[1], argc > 2 ? std::atoi(argv[2]) : 0,
        argc > 3 ? std::atoi(argv[3]) : 0, argc > 4 ? std::atoi(argv[4]) : 8192,
        argc > 5 ? std::atoi(argv[5]) : -1, argc > 6 ? argv[6] : nullptr);
}

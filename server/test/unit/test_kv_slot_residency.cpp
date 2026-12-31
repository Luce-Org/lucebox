#include "CppUnitTestFramework.hpp"
#include "kvflash_fused_mass_ref.h"
#include "common/batching/kv_slot_residency.h"
#include "common/kvflash_paged_transfer_cuda.h"
#include "common/batching/batch_slot_manager.h"
#include "common/kvflash_pager.h"
#include "common/kvflash_think_rewind.h"
#include "muse_glimmer/muse_glimmer_backend.h"
#include "muse_glimmer/muse_glimmer_batch_engine.h"
#include "placement/device_select.h"
#include "scoped_env.h"
#include "ggml-cpu.h"
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
#include "ggml-cuda.h"
#endif

#include <cmath>
#include <cstring>
#include <vector>
#include <stdexcept>
#define TEST_ASSERT(x) do { if (!(x)) throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " #x); } while (false)


using namespace luce::common;

namespace {
struct KvSlotResidencyFixture {};
}  // namespace

TEST_CASE(KvSlotResidencyFixture, test_ten_64k_agents_admit_into_160k_pool_bounded) {
    // 163,840 tokens = 10,240 blocks of 16 tokens; 10 slots x 16,384 resident cap.
    PagedKvPool pool(/*physical_block_count=*/10240, /*max_sequences=*/10, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/131072);
    sm.set_max_resident_tokens(16384);

    std::vector<int32_t> prompt(65536, 42);
    SamplerCfg sampler;
    for (int i = 0; i < 10; ++i) {
        auto ar = sm.admit((uint64_t)(i + 1), prompt, sampler);
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    }
    TEST_ASSERT(pool.active_sequence_count() == 10);
}

TEST_CASE(KvSlotResidencyFixture, test_evict_recall_dense_block_table_and_shared_pin) {
    // Small pool: 160 blocks = 2,560 tokens, 2 slots, per-slot budget = 1,024 tokens (16 chunks of 64).
    PagedKvPool pool(/*physical_block_count=*/160, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(1024);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1024;
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 128;  // 2 pinned preamble chunks
    cfg.recall_chunks = 4;              // 2 units of 2 chunks
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    // Admit slot 0 with a 1,536-token (24-chunk) prompt (> 16-chunk budget).
    std::vector<int32_t> prompt(1536, 7);
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/128);
    TEST_ASSERT(res.pinned_chunks(s0) == 2);

    // Prefill in 256-token chunks up to r_pos = 1408 (22 sealed chunks).
    std::string err;
    for (int pos = 0; pos < 1408;) {
        const int step = std::min(256, 1408 - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        auto ch = sm.append_prefill(s0, step);
        TEST_ASSERT(ch.ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }
    TEST_ASSERT(res.resident_chunks(s0) <= 16);
    TEST_ASSERT(res.is_chunk_resident(s0, 0));
    TEST_ASSERT(res.is_chunk_resident(s0, 1));
    TEST_ASSERT(res.stats(s0).evictions >= 6);

    // Pin the first 2 chunks in PagedKvPool (#1079 style) and verify eviction skips them.
    std::vector<uint32_t> pinned;
    TEST_ASSERT(pool.pin_prefix_blocks(sm.slot(s0).handle, 8, pinned) == PagedKvStatus::Ok);

    // Evict chunk 10 & 11 explicitly (already evicted if LRU, or guarantee via extra prefill) and score unit 5 (chunks 10,11) highest.
    // Candidate floor is kvflash_recall_first_chunk(2) == 10; tail window is [16..22).
    std::vector<float> scores(22, 0.1f);
    scores[10] = 9.0f;
    scores[11] = 9.0f;
    std::vector<int> picked;
    TEST_ASSERT(res.apply_recall(s0, /*r_pos=*/1408, /*prompt_end=*/1536, scores, /*unit=*/2, &picked, err));
    TEST_ASSERT(!picked.empty());
    TEST_ASSERT(picked[0] == 5);
    TEST_ASSERT(res.is_chunk_resident(s0, 10));
    TEST_ASSERT(res.is_chunk_resident(s0, 11));

    // Dense active block table has zero evicted (-1) holes and strictly <= budget tokens.
    std::vector<int32_t> active;
    int res_toks = 0, prefix_res = 0;
    TEST_ASSERT(res.build_active_block_table(s0, 1408, active, res_toks, prefix_res, 1408));
    TEST_ASSERT(res_toks <= 1024);
    TEST_ASSERT(res_toks == prefix_res);
    TEST_ASSERT((int)active.size() * 16 == res_toks);
    for (int32_t pb : active) { TEST_ASSERT(pb >= 0 && pb < 160); }

    // Finish prefill + decode 1 token, then verify Think-Rewind back to r_pos=1408.
    TEST_ASSERT(res.ensure_capacity(s0, 1408, 128, err));
    auto tail = sm.append_prefill(s0, 128);
    TEST_ASSERT(tail.ok);
    res.on_tokens_written(s0, 1408, 1536);
    sm.commit_prefill(s0);
    TEST_ASSERT(res.truncate(s0, 1408));
    TEST_ASSERT(sm.rewind_to_prefill(s0, 1408));
    TEST_ASSERT(sm.is_prefilling(s0));
    TEST_ASSERT(sm.slot(s0).cur_pos == 1408);

    pool.unpin_prefix_blocks(pinned);
    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(pool.free_block_count() == 160);
}

TEST_CASE(KvSlotResidencyFixture, test_cow_snapshot_capture_and_bounded_restore) {
    PagedKvPool pool(/*physical_block_count=*/160, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(1024);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1024;
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 128;
    cfg.recall_chunks = 4;
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    // Slot 0 prefills 1,420 tokens (> 1,024 budget, unaligned tail!).
    std::vector<int32_t> p1(1420, 7);
    auto ar0 = sm.admit(1, p1, SamplerCfg{});
    TEST_ASSERT(ar0.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar0.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/128);
    std::string err;
    for (int pos = 0; pos < 1420;) {
        const int step = std::min(256, 1420 - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        auto ch = sm.append_prefill(s0, step);
        TEST_ASSERT(ch.ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }

    KvSlotResidency::Snapshot snap;
    TEST_ASSERT(res.capture_snapshot(s0, 1420, snap, err));
    TEST_ASSERT(snap.valid());
    TEST_ASSERT(snap.tokens == 1420);
    TEST_ASSERT((int)snap.chunks.size() == 23);

    // Retire slot 0 and restore into slot 1 for a 1,548-token follow-up turn!
    res.clear(s0);
    sm.retire(s0);
    std::vector<int32_t> p2(1548, 7);
    auto ar1 = sm.admit(2, p2, SamplerCfg{});
    TEST_ASSERT(ar1.status == BatchEngine::AdmitResult::Status::admitted);
    const int s1 = ar1.slot;
    std::vector<uint8_t> blk_mask, chk_mask;
    res.build_restore_resident_mask(snap, 128, blk_mask, chk_mask);
    std::vector<uint32_t> block_table;
    TEST_ASSERT(sm.seed_evicted_prefix(s1, 1420, blk_mask, block_table));
    TEST_ASSERT(res.restore_snapshot(s1, sm.slot(s1).handle, snap, 128, chk_mask, block_table, err));
    TEST_ASSERT(res.resident_chunks(s1) <= 16);
    TEST_ASSERT(sm.slot(s1).cur_pos == 1420);

    // Append remaining 128 tokens and verify dense active block table is valid & bounded.
    TEST_ASSERT(res.ensure_capacity(s1, 1420, 128, err));
    auto tail = sm.append_prefill(s1, 128);
    TEST_ASSERT(tail.ok);
    res.on_tokens_written(s1, 1420, 1548);
    std::vector<int32_t> active;
    int res_toks = 0, pre_toks = 0;
    TEST_ASSERT(res.build_active_block_table(s1, 1548, active, res_toks, pre_toks, 1420));
    TEST_ASSERT(res_toks <= 1024);
    TEST_ASSERT(res_toks - pre_toks == 128);

    res.clear(s1);
    sm.retire(s1);
    TEST_ASSERT(pool.free_block_count() == 160);
}

TEST_CASE(KvSlotResidencyFixture, test_dynamic_pin_reserve_and_low_chunk_recall) {
    // 1) Dynamic pin_reserve_chunks charges only actually pinned preamble chunks,
    //    not the full 4096-token ceiling (zero tail waste).
    {
        PagedKvPool pool(/*physical_block_count=*/2048, /*max_sequences=*/2, /*block_size=*/16);
        BatchSlotManager sm(pool, /*max_ctx=*/32768);
        sm.set_max_resident_tokens(16384);

        KvSlotResidency::Config cfg;
        cfg.per_slot_tokens = 16384;
        cfg.chunk_tokens = 64;
        cfg.preamble_reserve_tokens = 4096;  // 64-chunk ceiling
        cfg.recall_chunks = 60;
        cfg.tail_window_chunks = 4;
        KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

        std::vector<int32_t> p(2048, 3);
        auto a0 = sm.admit(1, p, SamplerCfg{});
        auto a1 = sm.admit(2, p, SamplerCfg{});
        TEST_ASSERT(a0.status == BatchEngine::AdmitResult::Status::admitted);
        TEST_ASSERT(a1.status == BatchEngine::AdmitResult::Status::admitted);
        res.init_slot(a0.slot, sm.slot(a0.slot).handle, /*preamble_tokens=*/1595);
        res.init_slot(a1.slot, sm.slot(a1.slot).handle, /*preamble_tokens=*/0);
        TEST_ASSERT(res.pinned_chunks(a0.slot) == 25);
        TEST_ASSERT(res.effective_pin_reserve_chunks(a0.slot) == 25);
        TEST_ASSERT(res.pinned_chunks(a1.slot) == 0);
        TEST_ASSERT(res.effective_pin_reserve_chunks(a1.slot) == 0);
        res.clear(a0.slot);
        res.clear(a1.slot);
        sm.retire(a0.slot);
        sm.retire(a1.slot);
    }

    // 2) Close the [64, 640) dead zone: with pinned_chunks < 10 and unit < 10,
    //    chunks [pinned_chunks..9] are eligible for recall instead of unrecallable.
    {
        PagedKvPool pool(/*physical_block_count=*/160, /*max_sequences=*/2, /*block_size=*/16);
        BatchSlotManager sm(pool, /*max_ctx=*/8192);
        sm.set_max_resident_tokens(1024);

        KvSlotResidency::Config cfg;
        cfg.per_slot_tokens = 1024;
        cfg.chunk_tokens = 64;
        cfg.preamble_reserve_tokens = 256;  // 4-chunk cap, only 2 chunks actually pinned
        cfg.recall_chunks = 4;
        cfg.tail_window_chunks = 2;
        KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

        std::vector<int32_t> prompt(1536, 7);
        auto ar = sm.admit(10, prompt, SamplerCfg{});
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
        const int s0 = ar.slot;
        res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/128);
        TEST_ASSERT(res.pinned_chunks(s0) == 2);
        TEST_ASSERT(res.effective_pin_reserve_chunks(s0) == 2);

        std::string err;
        for (int pos = 0; pos < 1408;) {
            const int step = std::min(256, 1408 - pos);
            TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
            auto ch = sm.append_prefill(s0, step);
            TEST_ASSERT(ch.ok);
            res.on_tokens_written(s0, pos, pos + step);
            pos += step;
        }
        TEST_ASSERT(!res.is_chunk_resident(s0, 2));
        TEST_ASSERT(!res.is_chunk_resident(s0, 3));

        // Score unit 1 (chunks 2, 3 — inside old [64, 640) dead zone) highest.
        std::vector<float> scores(22, 0.1f);
        scores[2] = 9.0f;
        scores[3] = 9.0f;
        std::vector<int> picked;
        TEST_ASSERT(res.apply_recall(s0, /*r_pos=*/1408, /*prompt_end=*/1536, scores, /*unit=*/2, &picked, err));
        TEST_ASSERT(!picked.empty());
        TEST_ASSERT(picked[0] == 1);
        TEST_ASSERT(res.is_chunk_resident(s0, 2));
        TEST_ASSERT(res.is_chunk_resident(s0, 3));

        res.clear(s0);
        sm.retire(s0);
        TEST_ASSERT(pool.free_block_count() == 160);
    }
}

TEST_CASE(KvSlotResidencyFixture, test_post_prefill_mode4_recall_at_prompt_end) {
    // Post-prefill recall (r_pos == prompt_end, Graffioh Mode 4 Fix #2):
    // single-pass prefill exceeds budget, then apply_recall(slot, end, end, ...)
    // recalls the highest-scoring evicted chunks into the resident pool before decode.
    PagedKvPool pool(/*physical_block_count=*/160, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(1024);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1024;  // 16 chunks
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 256;
    cfg.recall_chunks = 4;       // 2 units of 2 chunks
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    std::vector<int32_t> prompt(1408, 11);  // 22 sealed chunks (> 16 budget)
    auto ar = sm.admit(3, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/128);  // 2 pinned chunks
    std::string err;
    for (int pos = 0; pos < 1408;) {
        const int step = std::min(256, 1408 - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        auto ch = sm.append_prefill(s0, step);
        TEST_ASSERT(ch.ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }
    TEST_ASSERT(!res.is_chunk_resident(s0, 4));
    TEST_ASSERT(!res.is_chunk_resident(s0, 5));

    // Score evicted unit 2 (chunks 4, 5) highest and apply post-prefill recall at prompt_end.
    std::vector<float> scores(22, 0.1f);
    scores[4] = scores[5] = 25.0f;
    std::vector<int> picked;
    TEST_ASSERT(res.apply_recall(s0, /*r_pos=*/1408, /*prompt_end=*/1408, scores, /*unit=*/2, &picked, err));
    TEST_ASSERT(!picked.empty());
    TEST_ASSERT(picked[0] == 2);
    TEST_ASSERT(res.is_chunk_resident(s0, 4));
    TEST_ASSERT(res.is_chunk_resident(s0, 5));
    TEST_ASSERT(res.resident_chunks(s0) <= 16);

    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(pool.free_block_count() == 160);
}

TEST_CASE(KvSlotResidencyFixture, test_think_rewind_unit_evicted_and_truncate_union_recall) {
    PagedKvPool pool(/*physical_block_count=*/200, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(1536);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1536;  // 24 chunks
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 640;  // 10 chunks
    cfg.recall_chunks = 4;       // 2 units of 2 chunks
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    // 36 chunks = 2304 tokens; R = 2176 (34 sealed chunks), suffix [2176..2304).
    std::vector<int32_t> prompt(2304, 17);
    auto ar = sm.admit(9, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/640);  // 10 pinned chunks (0..9)
    std::string err;

    // Prefill [0..R)
    const int r_pos = 2176;
    for (int pos = 0; pos < r_pos;) {
        const int step = std::min(256, r_pos - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        auto ch = sm.append_prefill(s0, step);
        TEST_ASSERT(ch.ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }

    // Mode 5 initial recall at R picks units 5 and 6 (chunks 10..13).
    std::vector<float> m5_scores(34, 0.1f);
    m5_scores[10] = m5_scores[11] = 20.0f;
    m5_scores[12] = m5_scores[13] = 19.0f;
    std::vector<int> m5_picked;
    TEST_ASSERT(res.apply_recall(s0, r_pos, 2304, m5_scores, /*unit=*/2, &m5_picked, err));
    TEST_ASSERT(m5_picked.size() == 2);
    TEST_ASSERT(!res.is_unit_evicted(s0, m5_picked[0], 2));
    TEST_ASSERT(res.is_unit_evicted(s0, 7, 2));  // chunks 14,15 evicted

    // Suffix prefill [R..2304)
    TEST_ASSERT(res.ensure_capacity(s0, r_pos, 128, err));
    auto suf = sm.append_prefill(s0, 128);
    TEST_ASSERT(suf.ok);
    res.on_tokens_written(s0, r_pos, 2304);

    // Push 4 buffered <think> preamble tokens in prefill phase.
    for (int k = 0; k < 4; ++k) {
        TEST_ASSERT(sm.push_prefill_token(s0, 100 + k));
        TEST_ASSERT(res.ensure_capacity(s0, 2304 + k, 1, err));
        auto tk = sm.append_prefill(s0, 1);
        TEST_ASSERT(tk.ok);
        res.on_tokens_written(s0, 2304 + k, 2304 + k + 1);
    }
    TEST_ASSERT(sm.slot(s0).cur_pos == 2308);
    TEST_ASSERT(sm.slot(s0).prompt_len == 2308);

    // Exact-mass scores rank evicted unit 7 (chunks 14,15) #1 -> triggers union rewind.
    std::vector<float> m4_scores(34, 0.1f);
    m4_scores[14] = m4_scores[15] = 50.0f;
    const int eff_pin = res.effective_pin_reserve_chunks(s0);
    const KvFlashRecallGate gate = kvflash_recall_gate(
        /*turn_found=*/true, r_pos, 2304, 64,
        res.budget_chunks(), eff_pin, cfg.recall_chunks);
    TEST_ASSERT(gate.skip == KvFlashRecallSkip::None);
    KvFlashRecallIn rin;
    rin.n_pool_blocks = res.budget_chunks();
    rin.cur_chunk = r_pos / 64;
    rin.recall_chunks = cfg.recall_chunks;
    rin.unit = 2;
    rin.reserve = gate.reserve;
    rin.pin_reserve_chunks = eff_pin;
    rin.pinned_chunks = res.pinned_chunks(s0);

    const auto trp = kvflash_think_rewind_plan(
        m5_picked, m4_scores, rin, 34, /*is_early_eos=*/false, KvFlashThinkRewindCfg{},
        [&](int u) { return res.is_unit_evicted(s0, u, 2); });
    TEST_ASSERT(trp.should_rewind);
    TEST_ASSERT(trp.keep_m5 == 1);

    // Rewind to R, apply union scores, and re-prefill [R..2304).
    TEST_ASSERT(res.truncate(s0, r_pos));
    TEST_ASSERT(sm.rewind_to_prefill(s0, r_pos));
    TEST_ASSERT(sm.slot(s0).cur_pos == r_pos);
    TEST_ASSERT(sm.slot(s0).prompt_len == 2304);
    TEST_ASSERT(sm.slot(s0).sample_history.size() == 2304);

    std::vector<int> union_picked;
    TEST_ASSERT(res.apply_recall(s0, r_pos, 2304, trp.union_scores, /*unit=*/2, &union_picked, err));
    TEST_ASSERT(!res.is_unit_evicted(s0, 7, 2));  // evicted unit 7 is now resident!
    TEST_ASSERT(res.ensure_capacity(s0, r_pos, 128, err));
    auto resuf = sm.append_prefill(s0, 128);
    TEST_ASSERT(resuf.ok);
    res.on_tokens_written(s0, r_pos, 2304);
    TEST_ASSERT(sm.slot(s0).cur_pos == 2304);
    TEST_ASSERT(res.resident_chunks(s0) <= 24);

    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(pool.free_block_count() == 200);

    // Non-64-aligned rewind boundary protection (both R % 16 == 0 and R % 16 != 0):
    // protecting chunk r_pos / 64 prevents Pass-1 eviction from creating pre-R holes.
    for (int rem : {16, 37}) {
        auto ar = sm.admit(99, prompt, SamplerCfg{});
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
        const int s = ar.slot;
        res.init_slot(s, sm.slot(s).handle, 0);
        const int r_unaligned = 15 * 64 + rem;  // chunk 15 partial (16 or 37 tokens)
        int pos = 0;
        while (pos < r_unaligned) {
            const int step = std::min(128, r_unaligned - pos);
            TEST_ASSERT(res.ensure_capacity(s, pos, step, err));
            TEST_ASSERT(sm.append_prefill(s, step).ok);
            res.on_tokens_written(s, pos, pos + step);
            pos += step;
        }
        const int prot_chunk = r_unaligned / 64;
        // Advance far enough past r_unaligned to force heavy eviction (> 24 chunks resident).
        while (pos < 2304) {
            const int step = std::min(128, 2304 - pos);
            TEST_ASSERT(res.ensure_capacity(s, pos, step, err, -1, prot_chunk));
            TEST_ASSERT(sm.append_prefill(s, step).ok);
            res.on_tokens_written(s, pos, pos + step);
            pos += step;
        }
        TEST_ASSERT(res.is_chunk_resident(s, prot_chunk));
        TEST_ASSERT(res.truncate(s, r_unaligned));
        std::vector<int32_t> blocks;
        int rt = 0, pt = 0;
        TEST_ASSERT(res.build_active_block_table(s, r_unaligned, blocks, rt, pt));
        res.clear(s);
        sm.retire(s);
    }
    TEST_ASSERT(pool.free_block_count() == 200);
}

TEST_CASE(KvSlotResidencyFixture, test_prefill_output_committed_tokens_protocol) {
    BatchEngine::StepPlan plan;
    plan.prefills.push_back({0, 1});

    BatchEngine::StepResult ok_res;
    BatchEngine::PrefillOutput po;
    po.slot = 0;
    po.status = BatchEngine::PrefillOutput::Status::completed;
    po.committed_tokens = {10, 11, 12};
    po.token = 13;
    ok_res.prefills.push_back(po);
    TEST_ASSERT(validate_step_result(plan, ok_res, 2).empty());

    BatchEngine::StepResult bad_adv;
    BatchEngine::PrefillOutput pa;
    pa.slot = 0;
    pa.status = BatchEngine::PrefillOutput::Status::advanced;
    pa.committed_tokens = {10};
    bad_adv.prefills.push_back(pa);
    TEST_ASSERT(!validate_step_result(plan, bad_adv, 2).empty());

    BatchEngine::StepResult bad_neg;
    BatchEngine::PrefillOutput pn;
    pn.slot = 0;
    pn.status = BatchEngine::PrefillOutput::Status::completed;
    pn.committed_tokens = {10, -1};
    pn.token = 13;
    bad_neg.prefills.push_back(pn);
    TEST_ASSERT(!validate_step_result(plan, bad_neg, 2).empty());
}

TEST_CASE(KvSlotResidencyFixture, test_prefix_pin_aba_restores_privately) {
    // Pool of 96 blocks (1,536 tokens), 2 slots, per-slot budget 768 tokens (12 chunks).
    PagedKvPool pool(/*physical_block_count=*/96, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/4096);
    sm.set_max_resident_tokens(768);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 768;
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 64;  // only chunk 0 pinned
    cfg.recall_chunks = 4;             // 2 units of 2 chunks
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    // Seed slot 0 with a 256-token (4-chunk, 16-block) shared prefix pinned in pool.
    std::vector<int32_t> p_seed(256, 5);
    auto a_seed = sm.admit(1, p_seed, SamplerCfg{});
    TEST_ASSERT(a_seed.status == BatchEngine::AdmitResult::Status::admitted);
    TEST_ASSERT(sm.append_prefill(a_seed.slot, 256).ok);
    std::vector<uint32_t> orig_pinned;
    TEST_ASSERT(pool.pin_prefix_blocks(sm.slot(a_seed.slot).handle, 16, orig_pinned) == PagedKvStatus::Ok);
    sm.retire(a_seed.slot);

    // Admit slot 0 sharing orig_pinned blocks, then grow past budget so chunk 2 & 3 evict.
    std::vector<int32_t> p0(1024, 5);
    auto a0 = sm.admit(2, p0, SamplerCfg{}, /*shared_prefix_blocks=*/16);
    TEST_ASSERT(a0.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = a0.slot;
    TEST_ASSERT(sm.seed_shared_prefix(s0, orig_pinned.data(), 16, 256).ok);
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/64,
                  /*shared_tokens=*/256);

    std::string err;
    for (int pos = 256; pos < 960;) {
        const int step = std::min(128, 960 - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        TEST_ASSERT(sm.append_prefill(s0, step).ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }
    TEST_ASSERT(!res.is_chunk_resident(s0, 2));
    TEST_ASSERT(!res.is_chunk_resident(s0, 3));

    // Unpin original prefix and have a DIFFERENT request allocate & pin those
    // recycled block IDs (ABA setup).
    pool.unpin_prefix_blocks(orig_pinned);
    std::vector<int32_t> p_other(256, 99);
    auto a1 = sm.admit(3, p_other, SamplerCfg{});
    TEST_ASSERT(a1.status == BatchEngine::AdmitResult::Status::admitted);
    TEST_ASSERT(sm.append_prefill(a1.slot, 256).ok);
    std::vector<uint32_t> foreign_pinned;
    TEST_ASSERT(pool.pin_prefix_blocks(sm.slot(a1.slot).handle, 16, foreign_pinned) == PagedKvStatus::Ok);

    // Recall chunks 2 & 3 on slot 0: must restore PRIVATELY (never reattach foreign_pinned).
    std::vector<float> scores(15, 0.1f);
    scores[2] = scores[3] = 99.0f;
    std::vector<int> picked;
    TEST_ASSERT(res.apply_recall(s0, /*r_pos=*/960, /*prompt_end=*/1024, scores, /*unit=*/2, &picked, err));
    TEST_ASSERT(res.is_chunk_resident(s0, 2));
    TEST_ASSERT(res.is_chunk_resident(s0, 3));

    PagedKvSequenceSnapshot snap0;
    TEST_ASSERT(pool.sequence(sm.slot(s0).handle, snap0) == PagedKvStatus::Ok);
    for (int lb = 8; lb < 16; ++lb) {
        const uint32_t pb = snap0.block_table[(size_t)lb];
        TEST_ASSERT(pb != PagedKvPool::kEvictedBlock);
        for (uint32_t fpb : foreign_pinned) {
            TEST_ASSERT(pb != fpb);
        }
    }

    pool.unpin_prefix_blocks(foreign_pinned);
    res.clear(s0);
    sm.retire(s0);
    sm.retire(a1.slot);
    TEST_ASSERT(pool.free_block_count() == 96);
}

TEST_CASE(KvSlotResidencyFixture, test_evict_for_recompute_uses_bounded_resident_cap) {
    // Pool holds 1,536 tokens (96 blocks), max_ctx is 4,096, resident cap is 1,024.
    // A 2,048-token sequence exceeds pool_tokens but fits max_resident_tokens,
    // so evict_for_recompute must succeed under bounded KVFlash residency.
    PagedKvPool pool(/*physical_block_count=*/96, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/4096);
    sm.set_max_resident_tokens(1024);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1024;
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 64;
    cfg.recall_chunks = 4;
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    std::vector<int32_t> prompt(2048, 13);
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/64);

    std::string err;
    for (int pos = 0; pos < 2048;) {
        const int step = std::min(256, 2048 - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        TEST_ASSERT(sm.append_prefill(s0, step).ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }
    sm.commit_prefill(s0);
    TEST_ASSERT(sm.evict_for_recompute(s0, /*pending_token=*/42));
    res.clear(s0);
    TEST_ASSERT(sm.slot(s0).recomputing());
    TEST_ASSERT(sm.resume_recompute(s0));

    sm.retire(s0);
    TEST_ASSERT(pool.free_block_count() == 96);
}

TEST_CASE(KvSlotResidencyFixture, test_detach_and_rebind_tensors_lifecycle) {
    PagedKvPool pool(/*physical_block_count=*/64, /*max_sequences=*/2, /*block_size=*/16);
    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 512;
    cfg.chunk_tokens = 64;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);
    TEST_ASSERT(res.detach_tensors());
    res.rebind_tensors(/*backend=*/nullptr, /*tensors=*/{});
    TEST_ASSERT(res.host_bytes_used() == 0);
}

TEST_CASE(KvSlotResidencyFixture, test_user_first_short_prompt_survives_long_decode) {
    // Regression for Terminus-2 user-first prompts (no system role):
    // a 905-token opening user prompt must stay pinned across long decode
    // well past per_slot_tokens.
    PagedKvPool pool(/*physical_block_count=*/256, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(2048);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 2048;         // 32 chunks
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 1024; // 16 chunks
    cfg.recall_chunks = 4;
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    constexpr int32_t kImStart = 100, kSys = 101, kUser = 102, kAsst = 103;
    std::vector<int32_t> prompt(905, 7);
    prompt[0] = kImStart;
    prompt[1] = kUser;
    prompt[900] = kImStart;
    prompt[901] = kAsst;

    const int preamble_end = kvflash_preamble_end(prompt, kImStart, kSys, kUser);
    TEST_ASSERT(preamble_end == 900);

    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, preamble_end);
    TEST_ASSERT(res.pinned_chunks(s0) == 15);  // ceil(900 / 64)

    std::string err;
    TEST_ASSERT(res.ensure_capacity(s0, 0, 905, err));
    TEST_ASSERT(sm.append_prefill(s0, 905).ok);
    res.on_tokens_written(s0, 0, 905);
    sm.commit_prefill(s0);

    // Decode 3,000 tokens (well past the 2,048-token budget).
    for (int i = 0; i < 3000; ++i) {
        const int pos = sm.slot(s0).cur_pos;
        TEST_ASSERT(res.ensure_capacity(s0, pos, 1, err));
        auto app = sm.append_token(s0, 42);
        TEST_ASSERT(app.ok);
        res.on_tokens_written(s0, app.position, app.position + 1);
        sm.commit_step(s0);
    }

    // All 15 chunks covering the opening user prompt must still be resident.
    for (int c = 0; c < 15; ++c) {
        TEST_ASSERT(res.is_chunk_resident(s0, c));
    }
    TEST_ASSERT(res.resident_chunks(s0) <= res.budget_chunks());

    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(pool.free_block_count() == 256);
}

TEST_CASE(KvSlotResidencyFixture, test_recalled_chunks_survive_long_decode_and_snapshot_restore) {
    // Regression for inverted decode eviction priority:
    // Mode-5 / TF-Rewind sets has_score=true on all sealed chunks, but only
    // explicitly picked units are marked `recalled`. Long decode must evict
    // ordinary (!recalled) stale/thinking chunks BEFORE sacrificing recalled
    // chunks, and Snapshot capture/restore must preserve `recalled` priority.
    PagedKvPool pool(/*physical_block_count=*/256, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(1024);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1024;        // 16 chunks
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 128; // 2 chunks pinned
    cfg.recall_chunks = 4;             // 2 units of 2 chunks
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    std::vector<int32_t> prompt(1536, 11);  // 24 chunks
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/128);

    std::string err;
    for (int pos = 0; pos < 1408;) {
        const int step = std::min(128, 1408 - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        TEST_ASSERT(sm.append_prefill(s0, step).ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }

    // Mode 5 / TF-Rewind recall at r_pos=1408 (22 sealed chunks):
    // unit 2 (chunks 4,5) and unit 4 (chunks 8,9) win recall; all 22 chunks
    // get has_score=true (including non-picked window chunks).
    std::vector<float> scores(22, 0.1f);
    scores[4] = scores[5] = 50.0f;
    scores[8] = scores[9] = 40.0f;
    std::vector<int> picked;
    TEST_ASSERT(res.apply_recall(s0, /*r_pos=*/1408, /*prompt_end=*/1536,
                                 scores, /*unit=*/2, &picked, err));
    TEST_ASSERT(picked.size() == 2);
    TEST_ASSERT(res.is_chunk_resident(s0, 4));
    TEST_ASSERT(res.is_chunk_resident(s0, 5));
    TEST_ASSERT(res.is_chunk_resident(s0, 8));
    TEST_ASSERT(res.is_chunk_resident(s0, 9));

    // Finish remaining prefill [1408, 1536).
    TEST_ASSERT(res.ensure_capacity(s0, 1408, 128, err));
    TEST_ASSERT(sm.append_prefill(s0, 128).ok);
    res.on_tokens_written(s0, 1408, 1536);
    sm.commit_prefill(s0);

    // Decode 2,048 tokens (32 new chunks — 2x the full 16-chunk budget!).
    for (int i = 0; i < 2048; ++i) {
        const int pos = sm.slot(s0).cur_pos;
        const bool expected_evict = res.would_evict(s0, pos, 1);
        const uint64_t ev_before = res.stats(s0).evictions;
        TEST_ASSERT(res.ensure_capacity(s0, pos, 1, err));
        TEST_ASSERT((res.stats(s0).evictions > ev_before) == expected_evict);
        auto app = sm.append_token(s0, 77);
        TEST_ASSERT(app.ok);
        res.on_tokens_written(s0, app.position, app.position + 1);
        sm.commit_step(s0);
    }

    // Both pinned chunks (0,1) AND all 4 recalled chunks (4,5,8,9) must survive,
    // while stale prompt/thinking chunks rolled out.
    TEST_ASSERT(res.is_chunk_resident(s0, 0));
    TEST_ASSERT(res.is_chunk_resident(s0, 1));
    TEST_ASSERT(res.is_chunk_resident(s0, 4));
    TEST_ASSERT(res.is_chunk_resident(s0, 5));
    TEST_ASSERT(res.is_chunk_resident(s0, 8));
    TEST_ASSERT(res.is_chunk_resident(s0, 9));
    TEST_ASSERT(!res.is_chunk_resident(s0, 24));  // oldest generated chunk evicted
    TEST_ASSERT(!res.is_chunk_resident(s0, 30));  // older generated thinking chunk evicted

    // Snapshot capture + restore into slot 1 must preserve `recalled` chunks
    // and keep protecting them across further decode.
    KvSlotResidency::Snapshot snap;
    const int snap_tokens = sm.slot(s0).cur_pos;
    TEST_ASSERT(res.capture_snapshot(s0, snap_tokens, snap, err));
    TEST_ASSERT(snap.recalled.size() == snap.chunks.size());
    TEST_ASSERT(snap.recalled[4] == 1 && snap.recalled[5] == 1);
    TEST_ASSERT(snap.recalled[8] == 1 && snap.recalled[9] == 1);
    TEST_ASSERT(snap.recalled[24] == 0);

    std::vector<uint8_t> blk_mask, chk_mask;
    res.build_restore_resident_mask(snap, /*preamble_tokens=*/128, blk_mask, chk_mask);
    TEST_ASSERT(chk_mask[4] == 1 && chk_mask[5] == 1);
    TEST_ASSERT(chk_mask[8] == 1 && chk_mask[9] == 1);

    std::vector<int32_t> prompt2((size_t)snap_tokens + 64, 11);
    auto ar1 = sm.admit(2, prompt2, SamplerCfg{});
    TEST_ASSERT(ar1.status == BatchEngine::AdmitResult::Status::admitted);
    const int s1 = ar1.slot;
    std::vector<uint32_t> bt1;
    TEST_ASSERT(sm.seed_evicted_prefix(s1, snap_tokens, blk_mask, bt1));
    TEST_ASSERT(res.restore_snapshot(s1, sm.slot(s1).handle, snap, 128, chk_mask, bt1, err));
    TEST_ASSERT(res.ensure_capacity(s1, snap_tokens, 64, err));
    TEST_ASSERT(sm.append_prefill(s1, 64).ok);
    res.on_tokens_written(s1, snap_tokens, snap_tokens + 64);
    sm.commit_prefill(s1);

    for (int i = 0; i < 1024; ++i) {
        const int pos = sm.slot(s1).cur_pos;
        TEST_ASSERT(res.ensure_capacity(s1, pos, 1, err));
        auto app = sm.append_token(s1, 88);
        TEST_ASSERT(app.ok);
        res.on_tokens_written(s1, app.position, app.position + 1);
        sm.commit_step(s1);
    }
    TEST_ASSERT(res.is_chunk_resident(s1, 4));
    TEST_ASSERT(res.is_chunk_resident(s1, 5));
    TEST_ASSERT(res.is_chunk_resident(s1, 8));
    TEST_ASSERT(res.is_chunk_resident(s1, 9));

    res.clear(s0);
    res.clear(s1);
    sm.retire(s0);
    sm.retire(s1);
    TEST_ASSERT(pool.free_block_count() == 256);
}

TEST_CASE(KvSlotResidencyFixture, test_prompt_survives_long_think_decode) {
    PagedKvPool pool(/*physical_block_count=*/256, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(1024);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1024;
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 128;
    cfg.recall_chunks = 4;
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    // Case A: short prompt < budget/2 -> 100% of prompt survives 2x-budget decode.
    {
        std::vector<int32_t> prompt(320, 5);
        auto ar = sm.admit(1, prompt, SamplerCfg{});
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
        const int s0 = ar.slot;
        res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/128);
        std::string err;
        TEST_ASSERT(res.ensure_capacity(s0, 0, 320, err));
        TEST_ASSERT(sm.append_prefill(s0, 320).ok);
        res.on_tokens_written(s0, 0, 320);
        sm.commit_prefill(s0);

        for (int i = 0; i < 1600; ++i) {
            const int pos = sm.slot(s0).cur_pos;
            TEST_ASSERT(res.ensure_capacity(s0, pos, 1, err, /*decode_start_pos=*/320));
            auto app = sm.append_token(s0, 77);
            TEST_ASSERT(app.ok);
            res.on_tokens_written(s0, app.position, app.position + 1);
            sm.commit_step(s0);
        }
        for (int c = 0; c < 5; ++c) TEST_ASSERT(res.is_chunk_resident(s0, c));
        TEST_ASSERT(!res.is_chunk_resident(s0, 5));
        TEST_ASSERT(!res.is_chunk_resident(s0, 8));
        res.clear(s0);
        sm.retire(s0);
    }

    // Case B: near-budget prompt -> pinned preamble + newest ~50% prompt + 50% <think> survive.
    {
        std::vector<int32_t> prompt(960, 9);
        auto ar = sm.admit(2, prompt, SamplerCfg{});
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
        const int s1 = ar.slot;
        res.init_slot(s1, sm.slot(s1).handle, /*preamble_tokens=*/128);
        std::string err;
        TEST_ASSERT(res.ensure_capacity(s1, 0, 960, err));
        TEST_ASSERT(sm.append_prefill(s1, 960).ok);
        res.on_tokens_written(s1, 0, 960);
        sm.commit_prefill(s1);

        for (int i = 0; i < 1600; ++i) {
            const int pos = sm.slot(s1).cur_pos;
            TEST_ASSERT(res.ensure_capacity(s1, pos, 1, err, /*decode_start_pos=*/960));
            auto app = sm.append_token(s1, 88);
            TEST_ASSERT(app.ok);
            res.on_tokens_written(s1, app.position, app.position + 1);
            sm.commit_step(s1);
        }
        TEST_ASSERT(res.is_chunk_resident(s1, 0));
        TEST_ASSERT(res.is_chunk_resident(s1, 1));
        for (int c = 9; c < 15; ++c) TEST_ASSERT(res.is_chunk_resident(s1, c));
        TEST_ASSERT(!res.is_chunk_resident(s1, 15));
        TEST_ASSERT(!res.is_chunk_resident(s1, 20));
        res.clear(s1);
        sm.retire(s1);
    }

    TEST_ASSERT(pool.free_block_count() == 256);
}

// Regression test (Astra P1 #12): serial KvFlashPager enforces the same Tier-0
// long-<think> scratchpad cap as concurrent KvSlotResidency.
TEST_CASE(KvSlotResidencyFixture, test_serial_kvflash_pager_prompt_survives_long_think_decode) {
    KvFlashConfig pc;
    pc.chunk_tokens = 64;
    pc.pool_tokens = 1024;       // 16 chunks
    pc.sink_chunks = 1;
    pc.tail_window_chunks = 2;

    KvFlashPager pager;
    TEST_ASSERT(pager.attach(pc, {}, {}));
    // Pin first 2 chunks (128 tokens) as preamble, then prefill 320-token prompt (chunks 0..4).
    pager.pin_range(0, 128);
    for (int p = 0; p < 320; ++p) TEST_ASSERT(pager.slot_for(p) >= 0);

    // Begin decode at pos 320 -> generate 1,600 tokens (25 chunks > pool).
    pager.set_decode_start(320);
    for (int p = 320; p < 1920; ++p) TEST_ASSERT(pager.slot_for(p) >= 0);

    // 100% of the 320-token prompt (chunks 0..4) must survive in exact residency!
    for (int c = 0; c < 5; ++c) TEST_ASSERT(pager.is_resident(c));
    // Early generated scratchpad chunks (5..8) were evicted instead of prompt chunks.
    TEST_ASSERT(!pager.is_resident(5));
    TEST_ASSERT(!pager.is_resident(8));

    // Reset clears decode_start_pos_.
    pager.reset();
    TEST_ASSERT(pager.decode_start() == -1);
}

// Regression test (P0-A): snapshot_host_reserve_bytes keeps dedicated host RAM
// headroom for live-slot evictions so prefix-cache snapshot captures cannot
// starve active concurrent slots.
TEST_CASE(KvSlotResidencyFixture, test_snapshot_host_reserve_protects_live_evictions) {
    ggml_backend_t be = ggml_backend_cpu_init();
    TEST_ASSERT(be != nullptr);

    const int bs = 16, ct = 64, n_phys = 64;
    PagedKvPool pool((uint32_t)n_phys, /*max_sequences=*/2, (uint32_t)bs);
    BatchSlotManager sm(pool, /*max_ctx=*/4096);
    sm.set_max_resident_tokens(512);  // 8 chunks

    ggml_init_params ip{ggml_tensor_overhead() * 4, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tk = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, (int64_t)n_phys * bs);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    TEST_ASSERT(buf != nullptr);

    const size_t blk_bytes = (size_t)bs * 4 * sizeof(float);  // 256 B/block -> 1024 B/chunk
    const size_t chunk_bytes = blk_bytes * (size_t)(ct / bs);
    std::vector<PagedKvTensor> planes = {{tk, 0, blk_bytes}};

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 512;        // 8 chunks
    cfg.chunk_tokens = ct;
    cfg.preamble_reserve_tokens = 64; // 1 chunk
    cfg.recall_chunks = 2;
    cfg.tail_window_chunks = 2;
    cfg.max_host_bytes = 10 * chunk_bytes;
    cfg.snapshot_host_reserve_bytes = 4 * chunk_bytes;  // snapshot cap = 6 chunks

    KvSlotResidency res(pool, be, planes, cfg);
    std::vector<int32_t> prompt(1024, 7);
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/64);

    // Prefill 12 chunks (768 tokens) -> 4 chunks evicted to host (4 * chunk_bytes).
    std::string err;
    for (int pos = 0; pos < 768; pos += ct) {
        TEST_ASSERT(res.ensure_capacity(s0, pos, ct, err));
        TEST_ASSERT(sm.append_prefill(s0, ct).ok);
        res.on_tokens_written(s0, pos, pos + ct);
    }
    TEST_ASSERT(res.host_bytes_used() == 4 * chunk_bytes);

    // Snapshot capture needs 8 more chunks (total 12 > snapshot cap 6) -> rejected
    // without touching the 4-chunk live-slot reserve.
    KvSlotResidency::Snapshot snap;
    TEST_ASSERT(!res.capture_snapshot(s0, 768, snap, err));
    TEST_ASSERT(err.find("budget exhausted") != std::string::npos);
    TEST_ASSERT(res.host_bytes_used() == 4 * chunk_bytes);

    // Live-slot evictions continue cleanly into the reserved 4-chunk headroom
    // (total 8 * chunk_bytes <= max_host_bytes 10 * chunk_bytes).
    for (int pos = 768; pos < 1024; pos += ct) {
        TEST_ASSERT(res.ensure_capacity(s0, pos, ct, err));
        TEST_ASSERT(sm.append_prefill(s0, ct).ok);
        res.on_tokens_written(s0, pos, pos + ct);
    }
    TEST_ASSERT(res.host_bytes_used() == 8 * chunk_bytes);

    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(res.detach_tensors());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
}

#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
// Verify K2 GPU archive overflow streaming, physical-block quarantine, and
// K2-only sparse snapshot restore + batched GPU flat-Q8 -> K2 score parity.
TEST_CASE(KvSlotResidencyFixture, test_k2_overflow_safety_and_snapshot_restore_rehydration) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) SKIP("no CUDA/HIP device");

    const int L = 1, HK = 2, Hq = 8, D = 64, ct = 64, bs = 16;
    const int total_phys_blocks = 128;  // 2,048 tokens across pool
    PagedKvPool pool((uint32_t)total_phys_blocks, /*max_sequences=*/2, (uint32_t)bs);
    BatchSlotManager sm(pool, /*max_ctx=*/4096);
    sm.set_max_resident_tokens(512);    // 8 chunks resident cap

    ggml_init_params ip{ggml_tensor_overhead() * 16, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tk = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, (int64_t)total_phys_blocks * bs, HK);
    ggml_tensor * tv = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, (int64_t)total_phys_blocks * bs, HK);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    TEST_ASSERT(buf != nullptr);

    // Fill K/V tensors with deterministic Q8_0 data.
    std::vector<uint8_t> init_kv(ggml_nbytes(tk), 0);
    for (size_t i = 0; i < init_kv.size(); i += 34) {
        const uint16_t d_h = kvflash_fp32_to_fp16(0.02f);
        std::memcpy(&init_kv[i], &d_h, 2);
        for (int j = 0; j < 32 && i + 2 + j < init_kv.size(); ++j) {
            init_kv[i + 2 + j] = (uint8_t)(int8_t)((int)((i + j) % 127) - 63);
        }
    }
    ggml_backend_tensor_set(tk, init_kv.data(), 0, init_kv.size());
    ggml_backend_tensor_set(tv, init_kv.data(), 0, init_kv.size());

    const size_t blk_bytes = (size_t)bs * ggml_row_size(GGML_TYPE_Q8_0, D);
    std::vector<PagedKvTensor> planes;
    for (int h = 0; h < HK; ++h) {
        planes.push_back({tk, (size_t)h * tk->nb[2], blk_bytes});
    }
    for (int h = 0; h < HK; ++h) {
        planes.push_back({tv, (size_t)h * tv->nb[2], blk_bytes});
    }

    // Tight K2 device budget: fits only 3 archive slots + 1 dedicated overflow slot.
    const size_t k2_cb = kvflash_k2_chunk_bytes(L, HK, ct, D);
    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 512;       // 8 chunks
    cfg.chunk_tokens = ct;
    cfg.preamble_reserve_tokens = 64;
    cfg.recall_chunks = 2;
    cfg.tail_window_chunks = 2;
    cfg.max_k2_device_bytes = 4 * k2_cb + 512;

    KvSlotResidency res(pool, be, planes, cfg);
    res.configure_k2(L, HK, D);
    TEST_ASSERT(res.k2_ws_healthy());

    // Prefill 14 chunks (896 tokens) -> forces 6 evictions: 3 get K2 slots, 3 overflow to host.
    std::vector<int32_t> prompt(896, 11);
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/64);
    std::string err;
    for (int pos = 0; pos < 896; pos += 64) {
        TEST_ASSERT(res.ensure_capacity(s0, pos, 64, err));
        TEST_ASSERT(sm.append_prefill(s0, 64).ok);
        res.on_tokens_written(s0, pos, pos + 64);
    }
    TEST_ASSERT(res.k2_slots_used() == 3);
    TEST_ASSERT(res.k2_device_bytes_allocated() >= 4 * k2_cb);

    // Score all 14 chunks on GPU (forces overflow streaming of the 3 unbacked evicted chunks).
    std::vector<float> q((size_t)L * Hq * D, 0.5f);
    std::vector<float> scores;
    TEST_ASSERT(res.score_exact_mass_gpu(s0, 14, L, Hq, HK, D, {q.data()}, scores, nullptr, &err));
    TEST_ASSERT(scores.size() == 14);
    TEST_ASSERT(res.k2_slots_used() == 3);
    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(res.k2_slots_used() == 0);
    TEST_ASSERT(res.detach_tensors());

    // Physical-block quarantine: pin_physical_blocks must succeed even when an
    // earlier logical block is evicted and the final block is partial, and must
    // keep those pages out of the free pool across retire() until unpinned.
    {
        PagedKvPool qpool(/*physical_block_count=*/8, /*max_sequences=*/2, /*block_size=*/16);
        PagedKvSequenceHandle h{};
        TEST_ASSERT(qpool.acquire(101, h) == PagedKvStatus::Ok);
        auto app = qpool.append(h, 16 * 3 + 5);  // 3 full blocks + 1 partial block
        TEST_ASSERT(app.status == PagedKvStatus::Ok);
        TEST_ASSERT(qpool.evict_logical_blocks(h, 0, 1) == PagedKvStatus::Ok);
        PagedKvSequenceSnapshot seq_snap;
        TEST_ASSERT(qpool.sequence(h, seq_snap) == PagedKvStatus::Ok);
        TEST_ASSERT(seq_snap.block_table[0] == PagedKvPool::kEvictedBlock);
        const std::vector<uint32_t> phys = {seq_snap.block_table[1], seq_snap.block_table[2]};
        std::vector<uint32_t> dummy;
        TEST_ASSERT(qpool.pin_prefix_blocks(h, 3, dummy) == PagedKvStatus::InvalidArgument);
        TEST_ASSERT(qpool.pin_physical_blocks(phys) == PagedKvStatus::Ok);
        TEST_ASSERT(qpool.release(h) == PagedKvStatus::Ok);
        TEST_ASSERT(qpool.free_block_count() == 6);
        TEST_ASSERT(qpool.unpin_prefix_blocks(phys) == PagedKvStatus::Ok);
        TEST_ASSERT(qpool.free_block_count() == 8);
    }

    // Sparse snapshot restore + batched GPU flat-Q8 -> K2 cold-miss rehydration:
    // scores after restore must match pre-capture GPU-evicted TR64 chunk scores.
    {
        PagedKvPool k2pool(/*physical_block_count=*/64, /*max_sequences=*/2, /*block_size=*/16);
        BatchSlotManager k2sm(k2pool, /*max_ctx=*/2048);
        k2sm.set_max_resident_tokens(512);
        KvSlotResidency::Config k2cfg;
        k2cfg.per_slot_tokens = 512;
        k2cfg.chunk_tokens = 64;
        k2cfg.tail_window_chunks = 2;
        k2cfg.preamble_reserve_tokens = 64;
        k2cfg.max_k2_device_bytes = 64ULL << 20;
        KvSlotResidency k2res(k2pool, be, planes, k2cfg);
        k2res.configure_k2(L, HK, D);

        std::vector<int32_t> p(896, 5);
        std::vector<int32_t> next_prompt(960, 5);
        auto a0 = k2sm.admit(10, p, SamplerCfg{});
        TEST_ASSERT(a0.status == BatchEngine::AdmitResult::Status::admitted);
        const int sl0 = a0.slot;
        k2res.init_slot(sl0, k2sm.slot(sl0).handle, 64);
        int cur = 0;
        while (cur < 896) {
            const int step = std::min(64, 896 - cur);
            TEST_ASSERT(k2res.ensure_capacity(sl0, cur, step, err));
            TEST_ASSERT(k2sm.append_prefill(sl0, step).ok);
            k2res.on_tokens_written(sl0, cur, cur + step);
            cur += step;
        }
        TEST_ASSERT(k2res.k2_slots_used() > 0);
        std::vector<float> scores_before;
        TEST_ASSERT(k2res.score_exact_mass_gpu(sl0, 14, L, Hq, HK, D, {q.data()}, scores_before, nullptr, &err));
        TEST_ASSERT(scores_before.size() == 14);

        KvSlotResidency::Snapshot k2snap;
        TEST_ASSERT(k2res.capture_snapshot(sl0, 896, k2snap, err));
        k2res.clear(sl0);
        k2sm.retire(sl0);
        TEST_ASSERT(k2res.k2_slots_used() == 0);

        std::vector<uint8_t> bm, cm;
        k2res.build_restore_resident_mask(k2snap, 64, bm, cm);
        auto a1 = k2sm.admit(11, next_prompt, SamplerCfg{});
        TEST_ASSERT(a1.status == BatchEngine::AdmitResult::Status::admitted);
        const int sl1 = a1.slot;
        std::vector<uint32_t> bt;
        TEST_ASSERT(k2sm.seed_evicted_prefix(sl1, 896, bm, bt));
        TEST_ASSERT(k2res.restore_snapshot(sl1, k2sm.slot(sl1).handle, k2snap, 64, cm, bt, err));
        TEST_ASSERT(k2res.k2_slots_used() == 0);

        std::vector<float> scores_after;
        TEST_ASSERT(k2res.score_exact_mass_gpu(sl1, 14, L, Hq, HK, D, {q.data()}, scores_after, nullptr, &err));
        TEST_ASSERT(scores_after.size() == 14);
        TEST_ASSERT(k2res.k2_slots_used() > 0);
        for (int c = 0; c < 14; ++c) {
            TEST_ASSERT(std::fabs(scores_before[(size_t)c] - scores_after[(size_t)c]) <= 1e-5f);
        }
        k2res.clear(sl1);
        k2sm.retire(sl1);
        TEST_ASSERT(k2res.detach_tensors());
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
}

TEST_CASE(KvSlotResidencyFixture, test_gpu_coalesced_paged_transfer_parity_and_partial_tail) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) return;

    // Heterogeneous plane block_bytes: 4352 (16B-aligned), 2304 (16B-aligned),
    // 100 (4B-aligned), and 34 (2B-aligned) to cover all copy_block_bytes paths.
    constexpr int bpc = 4;
    constexpr int pool_blocks = 96;
    constexpr int n_chunks = 20;  // 80 blocks
    const size_t plane_bbs[4] = {4352, 2304, 100, 34};
    size_t chunk_bytes = 0;
    for (size_t bb : plane_bbs) chunk_bytes += bb * (size_t)bpc;

    ggml_init_params ip{ggml_tensor_overhead() * 16, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> tensors;
    for (size_t bb : plane_bbs) {
        tensors.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t)(bb * pool_blocks)));
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    TEST_ASSERT(buf != nullptr);

    // Fill every plane & physical block with deterministic unique bytes.
    std::vector<std::vector<uint8_t>> orig_planes(4);
    for (int p = 0; p < 4; ++p) {
        const size_t total = plane_bbs[p] * (size_t)pool_blocks;
        orig_planes[(size_t)p].resize(total);
        for (size_t i = 0; i < total; ++i) {
            orig_planes[(size_t)p][i] = (uint8_t)(((p + 1) * 53 + i * 17 + (i >> 8) * 31) & 0xFFu);
        }
        ggml_backend_tensor_set(tensors[(size_t)p], orig_planes[(size_t)p].data(), 0, total);
    }

    // Fragmented block table (stride 7 mod 80, all unique) + partial last chunk (2 of 4 blocks).
    std::vector<uint32_t> phys_d2h((size_t)n_chunks * (size_t)bpc, 0xFFFFFFFFu);
    std::vector<uint32_t> phys_h2d((size_t)n_chunks * (size_t)bpc, 0xFFFFFFFFu);
    for (int c = 0; c < n_chunks; ++c) {
        const int n_lb = (c == n_chunks - 1) ? 2 : bpc;
        for (int b = 0; b < n_lb; ++b) {
            const int idx = c * bpc + b;
            phys_d2h[(size_t)idx] = (uint32_t)((idx * 7) % 80);
            phys_h2d[(size_t)idx] = (uint32_t)(16 + ((idx * 11) % 80));
        }
    }

    std::vector<KvFlashPlaneDesc> descs;
    size_t coff = 0;
    for (int p = 0; p < 4; ++p) {
        descs.push_back({static_cast<uint8_t *>(tensors[(size_t)p]->data), plane_bbs[p], coff});
        coff += plane_bbs[p] * (size_t)bpc;
    }

    // Pre-fill host buffers with 0xCC sentinel so partial-tail zeroing is verified.
    std::vector<std::vector<uint8_t>> host_bufs((size_t)n_chunks, std::vector<uint8_t>(chunk_bytes, 0xCCu));
    std::vector<uint8_t *> host_ptrs((size_t)n_chunks);
    for (int c = 0; c < n_chunks; ++c) host_ptrs[(size_t)c] = host_bufs[(size_t)c].data();

    KvFlashFusedWs * ws = kvflash_fused_ws_new();
    TEST_ASSERT(ws != nullptr);
    bool unsupported = true;
    bool synced = false;
    std::string err;

    // 1) Coalesced GPU D2H gather
    ggml_backend_synchronize(be);
    TEST_ASSERT(kvflash_paged_transfer_gpu(
        ws, descs, bpc, chunk_bytes, phys_d2h.data(), host_ptrs.data(),
        n_chunks, /*is_d2h=*/true, &unsupported, &err, &synced));
    TEST_ASSERT(!unsupported);
    TEST_ASSERT(synced);

    for (int c = 0; c < n_chunks; ++c) {
        size_t off = 0;
        for (int p = 0; p < 4; ++p) {
            const size_t bb = plane_bbs[p];
            for (int b = 0; b < bpc; ++b) {
                const uint32_t pb = phys_d2h[(size_t)c * (size_t)bpc + (size_t)b];
                const uint8_t * got = host_bufs[(size_t)c].data() + off + (size_t)b * bb;
                if (pb == 0xFFFFFFFFu) {
                    for (size_t i = 0; i < bb; ++i) TEST_ASSERT(got[i] == 0u);
                } else {
                    const uint8_t * exp = orig_planes[(size_t)p].data() + (size_t)pb * bb;
                    TEST_ASSERT(std::memcmp(got, exp, bb) == 0);
                }
            }
            off += bb * (size_t)bpc;
        }
    }

    // 2) Wipe device pool to 0xA5 sentinel, then coalesced GPU H2D scatter into phys_h2d.
    std::vector<std::vector<uint8_t>> wiped(4);
    for (int p = 0; p < 4; ++p) {
        wiped[(size_t)p].assign(plane_bbs[p] * (size_t)pool_blocks, 0xA5u);
        ggml_backend_tensor_set(tensors[(size_t)p], wiped[(size_t)p].data(), 0, wiped[(size_t)p].size());
    }
    ggml_backend_synchronize(be);
    TEST_ASSERT(kvflash_paged_transfer_gpu(
        ws, descs, bpc, chunk_bytes, phys_h2d.data(), host_ptrs.data(),
        n_chunks, /*is_d2h=*/false, &unsupported, &err, &synced));
    TEST_ASSERT(!unsupported);
    TEST_ASSERT(synced);

    // Read back entire device pool and verify exact scatter + untouched sentinel blocks.
    std::vector<uint8_t> touched((size_t)pool_blocks, 0);
    for (int c = 0; c < n_chunks; ++c) {
        for (int b = 0; b < bpc; ++b) {
            const uint32_t dst_pb = phys_h2d[(size_t)c * (size_t)bpc + (size_t)b];
            if (dst_pb != 0xFFFFFFFFu) touched[dst_pb] = 1;
        }
    }
    for (int p = 0; p < 4; ++p) {
        const size_t bb = plane_bbs[p];
        std::vector<uint8_t> readback(bb * (size_t)pool_blocks, 0);
        ggml_backend_tensor_get(tensors[(size_t)p], readback.data(), 0, readback.size());
        for (int c = 0; c < n_chunks; ++c) {
            for (int b = 0; b < bpc; ++b) {
                const uint32_t src_pb = phys_d2h[(size_t)c * (size_t)bpc + (size_t)b];
                const uint32_t dst_pb = phys_h2d[(size_t)c * (size_t)bpc + (size_t)b];
                if (dst_pb == 0xFFFFFFFFu) continue;
                TEST_ASSERT(std::memcmp(
                    readback.data() + (size_t)dst_pb * bb,
                    orig_planes[(size_t)p].data() + (size_t)src_pb * bb, bb) == 0);
            }
        }
        for (int pb = 0; pb < pool_blocks; ++pb) {
            if (touched[(size_t)pb]) continue;
            for (size_t i = 0; i < bb; ++i) {
                TEST_ASSERT(readback[(size_t)pb * bb + i] == 0xA5u);
            }
        }
    }

    kvflash_fused_ws_free(ws);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    // 3) Multi-batch double-buffered pipeline (> 16 MiB total -> 2 slots, 3 batches).
    {
        constexpr int mb_planes = 8;
        constexpr int mb_bpc = 4;
        constexpr size_t mb_bb = 65536;  // 64 KiB/blk -> 2 MiB/chunk (8 chunks/16MiB slot)
        constexpr int mb_pool = 80;
        constexpr int mb_chunks = 19;    // 38 MiB -> 3 batches (8 + 8 + 3)
        constexpr size_t mb_cbytes = (size_t)mb_planes * (size_t)mb_bpc * mb_bb;

        ggml_init_params mip{ggml_tensor_overhead() * 16, nullptr, true};
        ggml_context * mctx = ggml_init(mip);
        std::vector<ggml_tensor *> mtensors;
        for (int p = 0; p < mb_planes; ++p) {
            mtensors.push_back(ggml_new_tensor_1d(mctx, GGML_TYPE_I8, (int64_t)(mb_bb * mb_pool)));
        }
        ggml_backend_buffer_t mbuf = ggml_backend_alloc_ctx_tensors(mctx, be);
        TEST_ASSERT(mbuf != nullptr);

        // Stamp unique 4-byte header + trailer in every (plane, block).
        std::vector<uint8_t> tmp(mb_bb * (size_t)mb_pool, 0);
        for (int p = 0; p < mb_planes; ++p) {
            for (int pb = 0; pb < mb_pool; ++pb) {
                uint32_t tag = (uint32_t)((p << 16) | pb);
                std::memcpy(tmp.data() + (size_t)pb * mb_bb, &tag, 4);
                uint32_t tail = tag ^ 0xA55A1234u;
                std::memcpy(tmp.data() + (size_t)(pb + 1) * mb_bb - 4, &tail, 4);
            }
            ggml_backend_tensor_set(mtensors[(size_t)p], tmp.data(), 0, tmp.size());
        }

        std::vector<KvFlashPlaneDesc> mdescs;
        for (int p = 0; p < mb_planes; ++p) {
            mdescs.push_back({static_cast<uint8_t *>(mtensors[(size_t)p]->data),
                              mb_bb, (size_t)p * (size_t)mb_bpc * mb_bb});
        }
        std::vector<uint32_t> mphys_src((size_t)mb_chunks * (size_t)mb_bpc);
        std::vector<uint32_t> mphys_dst((size_t)mb_chunks * (size_t)mb_bpc);
        for (int i = 0; i < mb_chunks * mb_bpc; ++i) {
            mphys_src[(size_t)i] = (uint32_t)((i * 9) % mb_pool);
            mphys_dst[(size_t)i] = (uint32_t)(((i * 13) + 3) % mb_pool);
        }
        std::vector<std::unique_ptr<uint8_t[]>> mbufs((size_t)mb_chunks);
        std::vector<uint8_t *> mptrs((size_t)mb_chunks);
        for (int c = 0; c < mb_chunks; ++c) {
            mbufs[(size_t)c].reset(new uint8_t[mb_cbytes]);
            mptrs[(size_t)c] = mbufs[(size_t)c].get();
        }
        KvFlashFusedWs * mws = kvflash_fused_ws_new();
        ggml_backend_synchronize(be);
        bool munsup = true, msynced = false;
        std::string merr;
        TEST_ASSERT(kvflash_paged_transfer_gpu(
            mws, mdescs, mb_bpc, mb_cbytes, mphys_src.data(), mptrs.data(),
            mb_chunks, /*is_d2h=*/true, &munsup, &merr, &msynced));
        TEST_ASSERT(!munsup && msynced);

        // Verify D2H tags across all 19 chunks (3 double-buffered batches)
        for (int c = 0; c < mb_chunks; ++c) {
            for (int p = 0; p < mb_planes; ++p) {
                for (int b = 0; b < mb_bpc; ++b) {
                    const uint32_t pb = mphys_src[(size_t)c * (size_t)mb_bpc + (size_t)b];
                    const uint32_t exp = (uint32_t)((p << 16) | pb);
                    const uint8_t * ptr = mptrs[(size_t)c] +
                        ((size_t)p * (size_t)mb_bpc + (size_t)b) * mb_bb;
                    uint32_t got_h = 0, got_t = 0;
                    std::memcpy(&got_h, ptr, 4);
                    std::memcpy(&got_t, ptr + mb_bb - 4, 4);
                    TEST_ASSERT(got_h == exp);
                    TEST_ASSERT(got_t == (exp ^ 0xA55A1234u));
                }
            }
        }

        // Wipe device and H2D scatter all 19 chunks back into mphys_dst
        std::fill(tmp.begin(), tmp.end(), 0);
        for (int p = 0; p < mb_planes; ++p) {
            ggml_backend_tensor_set(mtensors[(size_t)p], tmp.data(), 0, tmp.size());
        }
        ggml_backend_synchronize(be);
        TEST_ASSERT(kvflash_paged_transfer_gpu(
            mws, mdescs, mb_bpc, mb_cbytes, mphys_dst.data(), mptrs.data(),
            mb_chunks, /*is_d2h=*/false, &munsup, &merr, &msynced));
        TEST_ASSERT(!munsup && msynced);

        for (int p = 0; p < mb_planes; ++p) {
            ggml_backend_tensor_get(mtensors[(size_t)p], tmp.data(), 0, tmp.size());
            for (int c = 0; c < mb_chunks; ++c) {
                for (int b = 0; b < mb_bpc; ++b) {
                    const uint32_t spb = mphys_src[(size_t)c * (size_t)mb_bpc + (size_t)b];
                    const uint32_t dpb = mphys_dst[(size_t)c * (size_t)mb_bpc + (size_t)b];
                    const uint32_t exp = (uint32_t)((p << 16) | spb);
                    uint32_t got_h = 0, got_t = 0;
                    std::memcpy(&got_h, tmp.data() + (size_t)dpb * mb_bb, 4);
                    std::memcpy(&got_t, tmp.data() + (size_t)(dpb + 1) * mb_bb - 4, 4);
                    TEST_ASSERT(got_h == exp);
                    TEST_ASSERT(got_t == (exp ^ 0xA55A1234u));
                }
            }
        }
        kvflash_fused_ws_free(mws);
        ggml_backend_buffer_free(mbuf);
        ggml_free(mctx);
    }

    ggml_backend_free(be);
}
#endif

// LUCE_KVFLASH_MAX_HOST_MB: a zero or unparsable value must not switch the host cap off.
TEST_CASE(KvSlotResidencyFixture, test_host_cap_env_zero_or_garbage_falls_back_to_auto) {
    using luce::common::kvflash_host_cap_bytes;
    const size_t gib = 1ULL << 30;
    bool bad = false;
    TEST_ASSERT(kvflash_host_cap_bytes("2048", 100 * gib, &bad) == 2048ULL << 20 && !bad);
    TEST_ASSERT(kvflash_host_cap_bytes(nullptr, 100 * gib, &bad) == 64 * gib && !bad);   // min(75 GiB, 64 GiB)
    TEST_ASSERT(kvflash_host_cap_bytes("", 40 * gib, &bad) == 30 * gib && !bad);         // 3/4 of available
    for (const char * v : {"0", "abc", "-5", "12x"}) {
        bad = false;
        TEST_ASSERT(kvflash_host_cap_bytes(v, 40 * gib, &bad) == 30 * gib);              // falls back to auto
        TEST_ASSERT(bad);
    }
    TEST_ASSERT(kvflash_host_cap_bytes(nullptr, 0, &bad) == 0);                          // unknown memory: unlimited as before
}

#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
TEST_CASE(KvSlotResidencyFixture, test_muse_glimmer_geometry_residency_and_q8_exact_mass_gpu) {
    // Muse Glimmer full-attention geometry: L=13, Hq=32, Hk=2, D=128, Q8_0.
    constexpr int L = 13, Hq = 32, Hk = 2, D = 128, B = 16;
    constexpr int n_blocks = 128;  // 2048 tokens pool
    constexpr int per_slot = 1024; // 16 chunks of 64
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) SKIP("no CUDA/HIP device");

    ggml_init_params ip{};
    ip.mem_size = (size_t)(L * 2 + 8) * ggml_tensor_overhead() + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> ks(L), vs(L);
    for (int l = 0; l < L; ++l) {
        ks[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, n_blocks * B, Hk);
        vs[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, n_blocks * B, Hk);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    TEST_ASSERT(buf != nullptr);
    ggml_backend_buffer_clear(buf, 0);

    std::vector<PagedKvTensor> planes;
    planes.reserve((size_t)L * 2 * Hk);
    for (int l = 0; l < L; ++l)
        for (int h = 0; h < Hk; ++h)
            planes.push_back({ks[l], (size_t)h * ks[l]->nb[2], (size_t)B * ks[l]->nb[1]});
    for (int l = 0; l < L; ++l)
        for (int h = 0; h < Hk; ++h)
            planes.push_back({vs[l], (size_t)h * vs[l]->nb[2], (size_t)B * vs[l]->nb[1]});

    PagedKvPool pool(n_blocks, 2, B);
    BatchSlotManager sm(pool, 4096);
    sm.set_max_resident_tokens(per_slot);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = per_slot;
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 128;
    cfg.recall_chunks = 4;
    cfg.tail_window_chunks = 2;
    cfg.max_k2_device_bytes = 64ULL << 20;
    KvSlotResidency res(pool, be, planes, cfg);
    res.configure_k2(L, Hk, D);

    std::vector<int32_t> prompt(1536, 11);
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, 128);
    std::string err;
    for (int pos = 0; pos < 1408;) {
        const int step = std::min(256, 1408 - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        auto ch = sm.append_prefill(s0, step);
        TEST_ASSERT(ch.ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }
    TEST_ASSERT(res.stats(s0).evictions >= 6);
    std::vector<float> q((size_t)L * Hq * D, 0.25f);
    std::vector<float> top_scores;
    TEST_ASSERT(res.score_exact_mass_gpu(s0, 22, L, Hq, Hk, D, {q.data()}, top_scores, nullptr, &err));
    TEST_ASSERT(top_scores.size() == 22);
    for (float sc : top_scores) TEST_ASSERT(std::isfinite(sc));

    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(res.detach_tensors());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
}
#endif

TEST_CASE(KvSlotResidencyFixture, test_truncate_without_pool_and_sink_partial_chunk_bound) {
    // Reproduce the Codex Astra review regressions purely on CPU:
    // 1) KvSlotResidency::truncate(slot, pos, false) + StagedAppends rolls back pool ONCE.
    // 2) At --kvflash 512 with pos=449 (partial chunk 7), safe append cap protects sink + tail.
    PagedKvPool pool(/*physical_block_count=*/64, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/4096);
    sm.set_max_resident_tokens(512);
    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 512;
    cfg.chunk_tokens = 64;
    cfg.tail_window_chunks = 4;
    cfg.preamble_reserve_tokens = 0;
    KvSlotResidency res(pool, nullptr, {}, cfg);

    std::vector<int32_t> prompt(1024, 7);
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, 0);

    std::string err;
    TEST_ASSERT(res.ensure_capacity(s0, 0, 449, err));
    TEST_ASSERT(sm.append_prefill(s0, 449).ok);
    res.on_tokens_written(s0, 0, 449);

    const int ct = res.chunk_tokens();
    const int prot_prefix = std::max(1, res.pinned_chunks(s0));
    const int partial_chunk = (449 % ct != 0) ? 1 : 0;
    const int rem_in_cur = partial_chunk ? (ct - (449 % ct)) : 0;
    const int max_new_chunks = std::max(
        0, res.budget_chunks() - prot_prefix - cfg.tail_window_chunks - partial_chunk);
    const int max_evict_tok = std::max(1, rem_in_cur + max_new_chunks * ct);
    // 449 -> 512 (63 in cur chunk) + 2 new chunks (128) = 191 max safe append tokens.
    TEST_ASSERT(max_evict_tok == 191);
    TEST_ASSERT(res.ensure_capacity(s0, 449, max_evict_tok, err));

    {
        BatchSlotManager::StagedAppends staged(sm, 0, 1);
        TEST_ASSERT(sm.append_prefill(s0, 100).ok);
        staged.prefill(s0, 100);
        res.on_tokens_written(s0, 449, 549);
        // Simulate step failure after on_tokens_written: metadata-only truncate
        // lets ~StagedAppends() truncate the pool exactly once.
        TEST_ASSERT(res.truncate(s0, 449, /*truncate_pool=*/false));
    }
    PagedKvSequenceSnapshot seq;
    TEST_ASSERT(pool.sequence(sm.slot(s0).handle, seq) == PagedKvStatus::Ok);
    TEST_ASSERT((int)seq.kv_seq_len == 449);
    TEST_ASSERT(sm.slot(s0).cur_pos == 449);
    res.clear(s0);
    sm.retire(s0);
}

TEST_CASE(KvSlotResidencyFixture, test_muse_mode5_terminal_boundary_capture_allowed) {
    // Terminal chat boundary (e.g. prompt_len - 1 before Muse's fixed "assistant"
    // generation token) spans the full turn and must remain eligible for follow-up capture.
    TEST_ASSERT(!muse_kvflash_midtail_capture_excluded(77120, 77056, 77120));
    TEST_ASSERT(!muse_kvflash_midtail_capture_excluded(77121, 77056, 77120));
    // Prefix before r_pos is causal and remains eligible.
    TEST_ASSERT(!muse_kvflash_midtail_capture_excluded(915, 77056, 77120));
    // Mid-tail checkpoint strictly between r_pos and terminal_cut remains excluded.
    TEST_ASSERT(muse_kvflash_midtail_capture_excluded(77090, 77056, 77120));
}

TEST_CASE(KvSlotResidencyFixture, test_recall_reclaims_pin_only_blocks) {
    // Two slots share 32 pinned blocks (chunks 0..7 = 512 tokens). After slot 0
    // retires, slot 1 fills chunks 8..9 (640 tokens), evicting pinned chunks 1..2
    // and consuming the last 8 free blocks (0 free remain). apply_recall() then
    // evicts pinned chunks 3..7 (still pin-only -> 0 free!) and fails private
    // page-in for chunk 1 until the pin-only blocks are reclaimed.
    const uint32_t kBlockSize = 16;
    const uint32_t kTotalBlocks = 40;  // 10 chunks x 4 blocks/chunk = 640 tokens
    PagedKvPool pool(kTotalBlocks, /*max_sequences=*/2, kBlockSize);
    BatchSlotManager sm(pool, /*max_ctx=*/2048);
    sm.set_max_resident_tokens(512);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 512;     // 8 chunks of 64 tokens (32 blocks)
    cfg.chunk_tokens = 64;         // 4 blocks/chunk
    cfg.preamble_reserve_tokens = 64;
    cfg.recall_chunks = 2;
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    // Slot 0 fills chunks 0..7 (512 tokens, 32 blocks), pins them, and retires
    // so the pin keeps those 32 blocks alive while freeing slot 0's headroom.
    std::vector<int32_t> prefix512(512, 9);
    std::vector<int32_t> prompt(640, 9);
    auto a0 = sm.admit(1, prefix512, SamplerCfg{});
    TEST_ASSERT(a0.status == BatchEngine::AdmitResult::Status::admitted);
    TEST_ASSERT(sm.append_prefill(a0.slot, 512).ok);
    std::vector<uint32_t> pinned_blocks;
    TEST_ASSERT(pool.pin_prefix_blocks(sm.slot(a0.slot).handle, 32, pinned_blocks) == PagedKvStatus::Ok);
    sm.retire(a0.slot);

    // Slot 1 shares those 32 pinned blocks (leaving 8 free blocks for chunks 8..9).
    auto a1 = sm.admit(2, prompt, SamplerCfg{}, /*pre_shared_blocks=*/32);
    TEST_ASSERT(a1.status == BatchEngine::AdmitResult::Status::admitted);
    const int s1 = a1.slot;
    TEST_ASSERT(sm.seed_shared_prefix(s1, pinned_blocks.data(), 32, 512).ok);
    res.init_slot(s1, sm.slot(s1).handle, /*preamble_tokens=*/64, /*shared_tokens=*/512);

    // Fill chunks 8..9: evicts pinned chunks 1 and 2 (8 pin-only) and consumes
    // the last 8 free blocks.
    std::string err;
    for (int pos = 512; pos < 640; pos += 64) {
        TEST_ASSERT(res.ensure_capacity(s1, pos, 64, err));
        TEST_ASSERT(sm.append_prefill(s1, 64).ok);
        res.on_tokens_written(s1, pos, pos + 64);
    }
    TEST_ASSERT(pool.pinned_only_block_count() == 8);

    // Recall chunks {1, 2} while keeping sink {0} and tail {8}: evicts pinned
    // chunks {3..7} (28 pinned-only blocks, 0 free), so restoring chunk 1 fails
    // until unpin_prefix_blocks() reclaims them.
    std::vector<float> scores(10, 0.0f);
    scores[1] = 10.0f;
    scores[2] = 10.0f;
    std::vector<int> picked;
    TEST_ASSERT(!res.apply_recall(s1, /*r_pos=*/576, /*prompt_end=*/640, scores, /*unit=*/1, &picked, err));
    TEST_ASSERT(pool.pinned_only_block_count() == 28);
    TEST_ASSERT(pool.reclaimable_on_unpin(pinned_blocks) == 28);
    TEST_ASSERT(pool.unpin_prefix_blocks(pinned_blocks) == PagedKvStatus::Ok);
    TEST_ASSERT(pool.pinned_only_block_count() == 0);

    // Retry succeeds now that the pin-only blocks were reclaimed.
    size_t restored_chunks = 0;
    TEST_ASSERT(res.apply_recall(s1, /*r_pos=*/576, /*prompt_end=*/640, scores, /*unit=*/1,
                                 &picked, err, /*forced_units=*/nullptr, &restored_chunks));
    TEST_ASSERT(picked.size() == 2);
    TEST_ASSERT(restored_chunks >= 1);
    res.clear(s1);
    sm.retire(s1);
}

TEST_CASE(KvSlotResidencyFixture, test_muse_kvflash_warm_recall_hysteresis) {
    // Exercise the actual Mode 5 arming planner used by kvflash_arm_mode5_slot.
    // Short 200-token follow-up turns after an over-budget restore must still
    // arm recall and enqueue the async scorer when no cooperative scores exist.
    const MuseMode5ArmDecision short_no_coop = muse_plan_mode5_arm(
        /*prefill_reselect_mode=*/5, /*have_coop_scores=*/false,
        /*have_drafter_path=*/true, /*async_scorer_enabled=*/true,
        /*prompt_len=*/77320, /*min_r_pos=*/77120, /*r_raw=*/77120,
        /*chunk_tokens=*/64, /*budget_chunks=*/256,
        /*pin_reserve_chunks=*/2, /*recall_chunks=*/80);
    TEST_ASSERT(short_no_coop.r_pos == 77120);
    TEST_ASSERT(short_no_coop.enqueue_scorer);

    const MuseMode5ArmDecision short_coop = muse_plan_mode5_arm(
        /*prefill_reselect_mode=*/5, /*have_coop_scores=*/true,
        /*have_drafter_path=*/true, /*async_scorer_enabled=*/true,
        /*prompt_len=*/77320, /*min_r_pos=*/77120, /*r_raw=*/77120,
        /*chunk_tokens=*/64, /*budget_chunks=*/256,
        /*pin_reserve_chunks=*/2, /*recall_chunks=*/80);
    TEST_ASSERT(short_coop.r_pos == 77120);
    TEST_ASSERT(!short_coop.enqueue_scorer);

    const MuseMode5ArmDecision no_new_tokens = muse_plan_mode5_arm(
        /*prefill_reselect_mode=*/5, /*have_coop_scores=*/false,
        /*have_drafter_path=*/true, /*async_scorer_enabled=*/true,
        /*prompt_len=*/77120, /*min_r_pos=*/77120, /*r_raw=*/77120,
        /*chunk_tokens=*/64, /*budget_chunks=*/256,
        /*pin_reserve_chunks=*/2, /*recall_chunks=*/80);
    TEST_ASSERT(no_new_tokens.r_pos == -1 && !no_new_tokens.enqueue_scorer);

    const MuseMode5ArmDecision mode_off = muse_plan_mode5_arm(
        /*prefill_reselect_mode=*/0, /*have_coop_scores=*/false,
        /*have_drafter_path=*/true, /*async_scorer_enabled=*/true,
        /*prompt_len=*/77320, /*min_r_pos=*/77120, /*r_raw=*/77120,
        /*chunk_tokens=*/64, /*budget_chunks=*/256,
        /*pin_reserve_chunks=*/2, /*recall_chunks=*/80);
    TEST_ASSERT(mode_off.r_pos == -1 && !mode_off.enqueue_scorer);

    TEST_ASSERT(!muse_kvflash_pool_may_support_mode5(512, 131072, 0, kKvFlashRecallUnit));
    TEST_ASSERT(muse_kvflash_pool_may_support_mode5(16384, 131072, 0, kKvFlashRecallUnit));
    TEST_ASSERT(muse_kvflash_pool_may_support_mode5(
        0, 131072, 0, kKvFlashRecallUnit, 0, 1, 64, KvFlashAutoBudget{}.speed_cap_tokens));
    // Explicit full-context pool with explicit pool >= max_ctx cannot enable Mode 5.
    TEST_ASSERT(!muse_kvflash_pool_may_support_mode5(131072, 131072, 0, kKvFlashRecallUnit, 131072, 1));
    // Rounding up to 256: 640 -> 768 (12 chunks -> 2 recall chunks).
    TEST_ASSERT(muse_kvflash_pool_may_support_mode5(640, 8192, 0, 2));
    // Shared physical ceiling: kv_pool_tokens=4096 across 2 slots caps per_slot to 2048 (< 8192).
    TEST_ASSERT(muse_kvflash_pool_may_support_mode5(8192, 8192, 0, kKvFlashRecallUnit, 4096, 2));
    // Capped below recall support: kv_pool_tokens=1024 across 2 slots caps per_slot to 512 (0 recall chunks).
    TEST_ASSERT(!muse_kvflash_pool_may_support_mode5(4096, 8192, 0, kKvFlashRecallUnit, 1024, 2));
    // Round 6 regressions: VRAM-limited 8128 stays deferred (true), auto under 1024/2=512 is false.
    TEST_ASSERT(muse_kvflash_pool_may_support_mode5(8128, 8192, 0, kKvFlashRecallUnit, 0, 2));
    TEST_ASSERT(!muse_kvflash_pool_may_support_mode5(
        0, 8192, 0, kKvFlashRecallUnit, 1024, 2, 64, KvFlashAutoBudget{}.speed_cap_tokens));
    // Round 7 regression: LUCE_KVFLASH_MAX_POOL=512 caps auto below recall support.
    TEST_ASSERT(!muse_kvflash_pool_may_support_mode5(0, 8192, 0, kKvFlashRecallUnit, 4096, 2, 64, 512));
    TEST_ASSERT(muse_kvflash_pool_may_support_mode5(0, 8192, 0, kKvFlashRecallUnit, 4096, 2, 64, 2048));
    // Round 8 regression: default 16,384-token auto ceiling bounds max recall chunks (max_pool_recall = 124).
    TEST_ASSERT(!muse_kvflash_pool_may_support_mode5(
        0, 131072, 15, 130, 0, 1, 64, KvFlashAutoBudget{}.speed_cap_tokens));
    TEST_ASSERT(muse_kvflash_pool_may_support_mode5(
        0, 131072, 15, 124, 0, 1, 64, KvFlashAutoBudget{}.speed_cap_tokens));
    // Round 9 regression: exercise the production no-argument auto_speed_cap lookup path.
    {
        luce_test::ScopedEnvVar unset_max_pool("LUCE_KVFLASH_MAX_POOL", nullptr);
        TEST_ASSERT(!muse_kvflash_pool_may_support_mode5(0, 131072, 15, 130));
        TEST_ASSERT(muse_kvflash_pool_may_support_mode5(0, 131072, 15, 124));
    }
    TEST_ASSERT(muse_kvflash_scorer_reserve_bytes(0, 131072) >= (2048ll << 20));
    TEST_ASSERT(muse_kvflash_scorer_reserve_bytes(1500ll << 20, 131072) >
                muse_kvflash_scorer_reserve_bytes(1500ll << 20, 65536));
}

TEST_CASE(KvSlotResidencyFixture, test_muse_standalone_scorer_reserve_fallback) {
    constexpr int64_t MiB = 1024ll << 10;
    constexpr int64_t GiB = 1024ll << 20;
    constexpr int64_t bpt = 13312;

    MusePagedKvPlanInput base;
    base.max_ctx = 65536;
    base.n_slots = 2;
    base.base_reserve_bytes = 2 * GiB;
    base.fixed_cache_bytes = 0;
    base.free_bytes = base.base_reserve_bytes + 2560 * MiB;
    base.standalone_scorer_reserve = 5 * GiB;
    base.bytes_per_token = bpt;
    base.requested_kvflash_tokens = 2048;
    base.prefill_reselect_mode = 5;

    // 1. Auto physical sizing drops standalone scorer and recovers 4096 total / 2048 per slot.
    {
        auto res = muse_plan_paged_kv(base);
        TEST_ASSERT(res.ok && res.dropped_mode5);
        TEST_ASSERT(res.pool_tokens == 4096 && res.kvflash_tokens == 2048);
    }

    // 2. Explicit --kv-pool-tokens 4096 drops standalone scorer instead of rejecting startup.
    {
        MusePagedKvPlanInput in = base;
        in.requested_kv_pool_tokens = 4096;
        auto res = muse_plan_paged_kv(in);
        TEST_ASSERT(res.ok && res.dropped_mode5);
        TEST_ASSERT(res.pool_tokens == 4096 && res.kvflash_tokens == 2048);
    }

    // 3. Explicit --kv-pool-tokens 4096 + --kvflash auto drops standalone scorer and recovers 2048/slot.
    {
        luce_test::ScopedEnvVar guard("LUCE_KVFLASH_MAX_POOL", nullptr);
        MusePagedKvPlanInput in = base;
        in.requested_kv_pool_tokens = 4096;
        in.requested_kvflash_tokens = -1;
        auto res = muse_plan_paged_kv(in);
        TEST_ASSERT(res.ok && res.dropped_mode5);
        TEST_ASSERT(res.pool_tokens == 4096 && res.kvflash_tokens == 2048);
    }

    // 4. Mandatory concurrent PFlash still refuses explicit pool when reserve does not fit.
    {
        MusePagedKvPlanInput in = base;
        in.pflash_reserve_bytes = 5 * GiB;
        in.standalone_scorer_reserve = 0;
        in.requested_kv_pool_tokens = 4096;
        auto res = muse_plan_paged_kv(in);
        TEST_ASSERT(!res.ok && res.explicit_reserve_exceeded && !res.dropped_mode5);
    }

    // 5. Explicit --kv-pool-tokens 32768 clamped to 4096 by --kvflash 2048 keeps Mode 5 when 4096 fits.
    {
        MusePagedKvPlanInput in = base;
        in.free_bytes = base.base_reserve_bytes + base.standalone_scorer_reserve + 100 * MiB;
        in.requested_kv_pool_tokens = 32768;
        auto res = muse_plan_paged_kv(in);
        TEST_ASSERT(res.ok && !res.dropped_mode5);
        TEST_ASSERT(res.pool_tokens == 4096 && res.kvflash_tokens == 2048);
    }

    // 6. Auto sizing leaving 1536 tok (768/slot -> 2 recall chunks < unit 10) drops Mode 5 and retries.
    {
        MusePagedKvPlanInput in = base;
        in.free_bytes = base.base_reserve_bytes + base.standalone_scorer_reserve + 1536 * bpt;
        auto res = muse_plan_paged_kv(in);
        TEST_ASSERT(res.ok && res.dropped_mode5);
        TEST_ASSERT(res.pool_tokens == 4096 && res.kvflash_tokens == 2048);
    }

    // 7-10. --target-device auto optional standalone scorer fallback vs mandatory PFlash.
    const uint64_t u_gib = 1024ull << 20;
    const uint64_t base_kv = 52ull << 20;
    const uint64_t scorer_res = 5ull * u_gib;
    GpuDeviceInfo d0;
    d0.index = 0;
    d0.name = "Discrete24G";
    d0.integrated = false;
    d0.total_bytes = 24ull * u_gib;
    d0.free_bytes = 24ull * u_gib;
    AutoPlacementRequest req;
    req.model_bytes = 19ull * u_gib;
    req.kv_bytes = base_kv;

    // 7. Single GPU fits recency only, unpinned standalone reserve -> retries without reserve.
    {
        uint64_t eff_kv = 0;
        bool dropped = false;
        AutoPlacement p = choose_auto_placement_with_reserve(
            {d0}, req, scorer_res, -1, /*reserve_optional=*/true, &eff_kv, &dropped);
        TEST_ASSERT(p.gpus.size() == 1 && p.gpus[0] == 0);
        TEST_ASSERT(dropped && eff_kv == base_kv);
    }

    // 8. Single GPU fits recency only, explicit GPU pinned standalone reserve -> retries without reserve.
    {
        uint64_t eff_kv = 0;
        bool dropped = false;
        AutoPlacement p = choose_auto_placement_with_reserve(
            {d0}, req, scorer_res, /*reserve_explicit_gpu=*/0,
            /*reserve_optional=*/true, &eff_kv, &dropped);
        TEST_ASSERT(p.gpus.size() == 1 && p.gpus[0] == 0);
        TEST_ASSERT(dropped && eff_kv == base_kv);
    }

    // 9. Mandatory PFlash reserve still rejects when GPU cannot fit it.
    {
        uint64_t eff_kv = 0;
        bool dropped = false;
        AutoPlacement p = choose_auto_placement_with_reserve(
            {d0}, req, scorer_res, -1, /*reserve_optional=*/false, &eff_kv, &dropped);
        TEST_ASSERT(p.gpus.empty() && !dropped);
    }

    // 10. Two GPUs where GPU 1 fits standalone scorer reserve -> preserves Mode 5 without dropping.
    {
        GpuDeviceInfo d1;
        d1.index = 1;
        d1.name = "Integrated64G";
        d1.integrated = true;
        d1.total_bytes = 64ull * u_gib;
        d1.free_bytes = 64ull * u_gib;
        uint64_t eff_kv = 0;
        bool dropped = false;
        AutoPlacement p = choose_auto_placement_with_reserve(
            {d0, d1}, req, scorer_res, -1, /*reserve_optional=*/true, &eff_kv, &dropped);
        TEST_ASSERT(p.gpus.size() == 1 && p.gpus[0] == 1);
        TEST_ASSERT(!dropped && eff_kv == base_kv + scorer_res);
    }

    // 11. Round 9 regression: concurrent local DFlash2 pinned to GPU 0 must keep auto placement
    // on GPU 0 and drop optional standalone scorer reserve instead of redirecting to GPU 1.
    {
        BackendArgs args;
        args.paged_attention = true;
        args.max_concurrency = 2;
        args.draft_path = "dflash2.gguf";
        args.fa_window = 0;
        args.draft_device.backend = compiled_placement_backend();
        args.draft_device.gpu = 0;
        TEST_ASSERT(auto_required_target_gpu("muse_glimmer", args, /*draft_device_set=*/true) == 0);
        TEST_ASSERT(auto_required_target_gpu("muse_glimmer", args, /*draft_device_set=*/false) == -1);
        args.draft_path.reset();
        TEST_ASSERT(auto_required_target_gpu("muse_glimmer", args, /*draft_device_set=*/true) == -1);

        GpuDeviceInfo d1;
        d1.index = 1;
        d1.name = "Integrated64G";
        d1.integrated = true;
        d1.total_bytes = 64ull * u_gib;
        d1.free_bytes = 64ull * u_gib;
        AutoPlacementRequest pinned_req = req;
        pinned_req.required_gpu = 0;

        uint64_t eff_kv = 0;
        bool dropped = false;
        AutoPlacement p = choose_auto_placement_with_reserve(
            {d0, d1}, pinned_req, scorer_res, /*reserve_explicit_gpu=*/0,
            /*reserve_optional=*/true, &eff_kv, &dropped);
        TEST_ASSERT(p.gpus.size() == 1 && p.gpus[0] == 0);
        TEST_ASSERT(dropped && eff_kv == base_kv);

        p = choose_auto_placement_with_reserve(
            {d0, d1}, pinned_req, scorer_res, /*reserve_explicit_gpu=*/-1,
            /*reserve_optional=*/true, &eff_kv, &dropped);
        TEST_ASSERT(p.gpus.size() == 1 && p.gpus[0] == 0);
        TEST_ASSERT(dropped && eff_kv == base_kv);

        p = choose_auto_placement_with_reserve(
            {d0, d1}, pinned_req, scorer_res, /*reserve_explicit_gpu=*/0,
            /*reserve_optional=*/false, &eff_kv, &dropped);
        TEST_ASSERT(p.gpus.empty() && !dropped);
    }
}

TEST_CASE(KvSlotResidencyFixture, test_dflash_clamps_to_eviction_boundary) {
    // Verify DFlash2 speculative width clamps strictly to the next eviction
    // boundary (matching AR eviction points with zero speculative pre-eviction).
    PagedKvPool pool(/*physical_block_count=*/64, /*max_sequences=*/1, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/4096);
    sm.set_max_resident_tokens(1024);
    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1024;    // 16 chunks of 64 tokens
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 64;
    cfg.recall_chunks = 4;
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, nullptr, {}, cfg);

    std::vector<int32_t> prompt(1536, 7);
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, 64);

    std::string err;
    for (int pos = 0; pos < 512; pos += 64) {
        TEST_ASSERT(res.ensure_capacity(s0, pos, 64, err));
        TEST_ASSERT(sm.append_prefill(s0, 64).ok);
        res.on_tokens_written(s0, pos, pos + 64);
    }
    // Half-full pool (8/16 chunks): full speculative width allowed.
    TEST_ASSERT(res.max_no_evict_tokens(s0, 512, 16) == 16);

    for (int pos = 512; pos < 1024; pos += 64) {
        TEST_ASSERT(res.ensure_capacity(s0, pos, 64, err));
        TEST_ASSERT(sm.append_prefill(s0, 64).ok);
        res.on_tokens_written(s0, pos, pos + 64);
    }
    // Full pool (16/16 chunks):
    // - pos=1023 (last token of chunk 15): only 1 safe token (AR, 0 evictions).
    TEST_ASSERT(res.max_no_evict_tokens(s0, 1023, 16) == 1);
    // - pos=1024 (exact chunk boundary): 0 safe tokens (AR).
    TEST_ASSERT(res.max_no_evict_tokens(s0, 1024, 16) == 0);
    // After 1 AR token opens chunk 16 (pos=1025): full width allowed (0 extra evictions).
    TEST_ASSERT(res.ensure_capacity(s0, 1024, 1, err));
    TEST_ASSERT(sm.append_prefill(s0, 1).ok);
    res.on_tokens_written(s0, 1024, 1025);
    TEST_ASSERT(res.max_no_evict_tokens(s0, 1025, 16) == 16);
    // 8 tokens before chunk 17 boundary (pos=1080): clamped to 8 (7 drafts).
    TEST_ASSERT(sm.append_prefill(s0, 55).ok);
    res.on_tokens_written(s0, 1025, 1080);
    TEST_ASSERT(res.max_no_evict_tokens(s0, 1080, 16) == 8);

    res.clear(s0);
    sm.retire(s0);
}

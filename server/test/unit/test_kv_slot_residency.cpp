#include "CppUnitTestFramework.hpp"
#include "kvflash_fused_mass_ref.h"
#include "common/batching/kv_slot_residency.h"
#include "common/batching/halo_split_attn_scope.h"
#include "common/kvflash_paged_transfer_cuda.h"
#include "common/batching/batch_slot_manager.h"
#include "common/kvflash_pager.h"
#include "common/kvflash_think_rewind.h"
#include "muse_glimmer/muse_glimmer_batch_engine.h"
#include "ggml-cpu.h"
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
#include "common/gpu_runtime_compat.h"
#include "ggml-cuda.h"
#endif

#include <cfloat>
#include <cmath>
#include <cstring>
#include <random>
#include <set>
#include <vector>
#include <stdexcept>
#define TEST_ASSERT(x) do { if (!(x)) throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " #x); } while (false)


using namespace luce::common;

static_assert(sizeof(HaloQ8Block) == 34 && alignof(HaloQ8Block) == 2 && offsetof(HaloQ8Block, qs) == 2);
static_assert(sizeof(DcBox16) == 272 && alignof(DcBox16) == 2 && offsetof(DcBox16, min_max) == 16);
static_assert(sizeof(DcBoxChunkPlane) == 1360 && alignof(DcBoxChunkPlane) == 2 && offsetof(DcBoxChunkPlane, mean_v) == 1088);
static_assert(sizeof(HaloPackedQ) == 288 && alignof(HaloPackedQ) == 4 && offsetof(HaloPackedQ, d_log2) == 256);
static_assert(sizeof(void *) != 8 || (sizeof(HaloStepHeader) == 216 && alignof(HaloStepHeader) == 8));

namespace {
struct KvSlotResidencyFixture {};
constexpr double kLn2 = 0.69314718055994530942;
constexpr float  kLog2EF = 1.44269504088896340736f;

int8_t nib_s4(uint8_t b, bool hi) { return (int8_t)((hi ? (b >> 4) : (b & 0x0Fu)) << 4) >> 4; }

bool fp16_ceil_bound(float amax, ggml_fp16_t & out) {
    if (!std::isfinite(amax) || amax < 0.0f) return false;
    if (amax == 0.0f) { out = 0; return true; }
    for (uint16_t h = (uint16_t)ggml_fp32_to_fp16(amax / 7.0f); h < 0x7C00u; ++h) {
        const float ds = ggml_fp16_to_fp32((ggml_fp16_t)h);
        if (std::isfinite(ds) && 7.0 * (double)ds >= (double)amax) { out = (ggml_fp16_t)h; return true; }
    }
    return false;
}
bool dcbox_encode_group(const HaloQ8Block k[16], ggml_fp16_t & d_out, uint8_t mm[32]) {
    float lo[32], hi[32], amax = 0.0f; for (int j = 0; j < 32; ++j) { lo[j] = FLT_MAX; hi[j] = -FLT_MAX; }
    for (int t = 0; t < 16; ++t) {
        const float dk = ggml_fp16_to_fp32(k[t].d); if (!std::isfinite(dk)) return false;
        for (int j = 0; j < 32; ++j) {
            const float v = dk * (float)k[t].qs[j]; if (!std::isfinite(v)) return false;
            lo[j] = std::min(lo[j], v); hi[j] = std::max(hi[j], v);
        }
    }
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::max(std::fabs(lo[j]), std::fabs(hi[j])));
    if (!fp16_ceil_bound(amax, d_out)) return false;
    const float ds = ggml_fp16_to_fp32(d_out);
    for (int j = 0; j < 32; ++j) {
        if (ds == 0.0f) { mm[j] = 0; continue; }
        int nl = std::clamp((int)std::floor(lo[j] / ds), -7, 7), nh = std::clamp((int)std::ceil(hi[j] / ds), -7, 7);
        while (nl > -7 && (double)nl * (double)ds > (double)lo[j]) --nl;
        while (nh < 7 && (double)nh * (double)ds < (double)hi[j]) ++nh;
        if (nl < -7 || nh > 7 || nl > nh) return false;
        mm[j] = (uint8_t)((nl & 0x0F) | ((nh & 0x0F) << 4));
    }
    return true;
}
bool pack_q_oracle(const float q[256], float scale, HaloPackedQ & out) {
    if (!std::isfinite(scale) || scale < 0.0f) return false;
    for (int g = 0; g < 8; ++g) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) { if (!std::isfinite(q[g * 32 + j])) return false; amax = std::max(amax, std::fabs(q[g * 32 + j])); }
        out.d_log2[g] = amax == 0.0f ? 0.0f : (amax / 127.0f) * (scale * kLog2EF);
        const float inv = amax == 0.0f ? 0.0f : (127.0f / amax);
        for (int j = 0; j < 32; ++j) out.qs[g * 32 + j] = amax == 0.0f ? 0 : (int8_t)std::clamp((int)std::llround(q[g * 32 + j] * inv), -127, 127);
    }
    return true;
}
bool dcbox_eval_interval(const DcBox16 & box, const HaloPackedQ & q, double & L_out, double & U_out) {
    constexpr double u = 5.960464477539063e-8, g5 = (5.0 * u) / (1.0 - 5.0 * u);
    double lo = 0.0, hi = 0.0, ab = 0.0;
    for (int g = 0; g < 8; ++g) {
        const float db = ggml_fp16_to_fp32(box.d[g]); if (!std::isfinite(db) || !std::isfinite(q.d_log2[g])) return false;
        int32_t glo = 0, ghi = 0;
        for (int j = 0; j < 32; ++j) {
            const int8_t nl = nib_s4(box.min_max[g * 32 + j], false), nh = nib_s4(box.min_max[g * 32 + j], true);
            if (nl == -8 || nh == -8 || nl > nh) return false;
            const int32_t qv = q.qs[g * 32 + j]; glo += qv * (qv >= 0 ? nl : nh); ghi += qv * (qv >= 0 ? nh : nl);
        }
        const double sg = (double)q.d_log2[g] * (double)db;
        lo += sg * (double)glo; hi += sg * (double)ghi; ab += std::fabs(sg) * (double)std::max(std::abs(glo), std::abs(ghi));
    }
    const double pad = g5 * ab + 1e-12 * (std::fabs(lo) + std::fabs(hi));
    L_out = lo - pad; U_out = hi + pad;
    return std::isfinite(L_out) && std::isfinite(U_out) && L_out <= U_out;
}
double exact_dot_log2_d(const HaloQ8Block k[16][8], int t, const HaloPackedQ & q) {
    double sum = 0.0;
    for (int g = 0; g < 8; ++g) {
        int32_t id = 0; for (int j = 0; j < 32; ++j) id += (int32_t)q.qs[g * 32 + j] * (int32_t)k[t][g].qs[j];
        sum += (double)q.d_log2[g] * (double)ggml_fp16_to_fp32(k[t][g].d) * (double)id;
    }
    return sum;
}

struct HeapCand { int32_t id; float b_up; float l_c; bool pageable; };
uint32_t run_cert_heap_oracle(double l_H, const std::vector<HeapCand> & cands, double eps,
                              std::vector<int32_t> & zoom, std::vector<int32_t> & bg) {
    auto better = [](const HeapCand & a, const HeapCand & b) {
        return a.l_c != b.l_c ? a.l_c > b.l_c : (a.b_up != b.b_up ? a.b_up > b.b_up : a.id < b.id);
    };
    zoom.clear(); bg.clear();
    if (cands.empty()) return GGML_HALO_STATUS_CERTIFIED;
    uint32_t st = GGML_HALO_STATUS_ACTIVE;
    double r_tot = 0.0;
    std::vector<HeapCand> heap;
    for (const auto & c : cands) {
        if (c.pageable) { r_tot += (double)c.b_up; bg.push_back(c.id); }
        else if (heap.size() < 64) { heap.push_back(c); std::push_heap(heap.begin(), heap.end(), better); }
        else {
            st |= GGML_HALO_STATUS_SATURATED;
            if (better(c, heap.front())) {
                r_tot += (double)heap.front().b_up; bg.push_back(heap.front().id);
                std::pop_heap(heap.begin(), heap.end(), better); heap.back() = c;
                std::push_heap(heap.begin(), heap.end(), better);
            } else { r_tot += (double)c.b_up; bg.push_back(c.id); }
        }
    }
    const bool hot_ok = (l_H > 0.0);
    const double limit = hot_ok ? (l_H * (eps / (1.0 - eps))) : -1.0;
    while (hot_ok && !heap.empty() && r_tot + (double)heap.front().b_up <= limit) {
        r_tot += (double)heap.front().b_up; bg.push_back(heap.front().id);
        std::pop_heap(heap.begin(), heap.end(), better); heap.pop_back();
    }
    std::sort(heap.begin(), heap.end(), better);
    for (const auto & c : heap) zoom.push_back(c.id);
    if (hot_ok && r_tot <= limit) st |= GGML_HALO_STATUS_CERTIFIED;
    return st;
}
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
    if (!be) SKIP("no CUDA/HIP device");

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

TEST_CASE(KvSlotResidencyFixture, test_halo_slab_pool_freelist_reuse_and_snapshot_lifetime) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) SKIP("no CUDA/HIP device");

    constexpr int bpc = 4;
    constexpr int pool_blocks = 256;
    constexpr size_t bb = 32768;  // 32 KiB/blk -> 256 KiB/chunk (2 planes x 4 bpc)
    constexpr size_t chunk_bytes = 2 * (size_t)bpc * bb;

    // Probe whether Halo zero-copy UMA host mapping is supported on this backend
    // (true on Strix Halo HIP UMA multi-GPU, false on discrete CUDA).
    const uint8_t * probe_dev = nullptr;
    uint8_t * probe_host = kvflash_halo_host_alloc(4096, &probe_dev);
    const bool halo_mapped_supported = (probe_host != nullptr && probe_dev != nullptr);
    if (probe_host) kvflash_halo_host_free(probe_host, 4096);

    // Direct HaloSlabPool state/reset invariant check.
    {
        KvSlotResidency::HaloSlabPool direct_pool;
        std::shared_ptr<KvSlotResidency::HaloSlabPool::Slab> s;
        size_t off = 0;
        uint64_t gen = 0;
        TEST_ASSERT(!direct_pool.alloc(0, chunk_bytes, s, off, gen));
        TEST_ASSERT(!direct_pool.alloc(chunk_bytes, 0, s, off, gen));
        TEST_ASSERT(direct_pool.allocated_bytes->load() == 0);
        if (halo_mapped_supported) {
            TEST_ASSERT(direct_pool.alloc(chunk_bytes, 4 * chunk_bytes, s, off, gen));
            TEST_ASSERT(s != nullptr && s->host_base != nullptr && s->dev_base != nullptr);
            TEST_ASSERT(direct_pool.allocated_bytes->load() == 4 * chunk_bytes);
            TEST_ASSERT(direct_pool.free_chunks.size() == 3);
            const uint64_t prev_gen = direct_pool.generation;
            direct_pool.reset(chunk_bytes);
            TEST_ASSERT(direct_pool.generation == prev_gen + 1);
            TEST_ASSERT(direct_pool.free_chunks.empty());
            s.reset();
            TEST_ASSERT(direct_pool.allocated_bytes->load() == 0);
        } else {
            TEST_ASSERT(!direct_pool.alloc(chunk_bytes, 4 * chunk_bytes, s, off, gen));
            TEST_ASSERT(direct_pool.allocated_bytes->load() == 0);
        }
    }

    ggml_init_params ip{ggml_tensor_overhead() * 8, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tk = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t)(bb * pool_blocks));
    ggml_tensor * tv = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t)(bb * pool_blocks));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    TEST_ASSERT(buf != nullptr);

    std::vector<uint8_t> k_init(bb * (size_t)pool_blocks);
    std::vector<uint8_t> v_init(bb * (size_t)pool_blocks);
    for (size_t i = 0; i < k_init.size(); ++i) {
        k_init[i] = (uint8_t)((i * 13 + 7) & 0xFFu);
        v_init[i] = (uint8_t)((i * 29 + 3) & 0xFFu);
    }
    ggml_backend_tensor_set(tk, k_init.data(), 0, k_init.size());
    ggml_backend_tensor_set(tv, v_init.data(), 0, v_init.size());

    std::vector<PagedKvTensor> planes{{tk, 0, bb}, {tv, 0, bb}};
    PagedKvPool pool(/*physical_block_count=*/pool_blocks, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/2048);
    sm.set_max_resident_tokens(256);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 256;         // 4 resident chunks
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 64;  // 1 chunk
    cfg.tail_window_chunks = 1;
    cfg.force_halo_mapped = true;
    cfg.max_host_bytes = 16 * chunk_bytes;  // mapped_cap = 8 * chunk_bytes (exact fit for 8 evicted chunks)

    auto res = std::make_unique<KvSlotResidency>(pool, be, planes, cfg);
    std::set<const uint8_t *> first_ptrs;
    KvSlotResidency::Snapshot snap;
    std::vector<uint8_t> expected_c1;
    std::string err;

    // 3 rounds x 8 evictions = 24 cumulative chunk evictions inside an 8-chunk mapped_cap:
    // proves HaloSlabPool O(1) freelist reuse without exhausting mapped_cap on UMA, and
    // clean pageable fallback + Snapshot lifetime preservation across both CUDA and HIP.
    for (int round = 0; round < 3; ++round) {
        std::vector<int32_t> prompt(768, 10 + round);
        auto ar = sm.admit((uint64_t)(round + 1), prompt, SamplerCfg{});
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
        const int s0 = ar.slot;
        res->init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/64);

        for (int pos = 0; pos < 768; pos += 64) {
            TEST_ASSERT(res->ensure_capacity(s0, pos, 64, err));
            TEST_ASSERT(sm.append_prefill(s0, 64).ok);
            res->on_tokens_written(s0, pos, pos + 64);
        }
        for (int c = 1; c <= 8; ++c) {
            TEST_ASSERT(!res->is_chunk_resident(s0, c));
            TEST_ASSERT(res->host_chunk_data(s0, c) != nullptr);
        }

        if (halo_mapped_supported) {
            TEST_ASSERT(res->count_evicted_halo_chunks(s0) == 8);
            TEST_ASSERT(res->live_halo_mapped_bytes() == 8 * chunk_bytes);
            std::vector<const uint8_t *> ptrs;
            for (int c = 1; c <= 8; ++c) ptrs.push_back(res->host_chunk_data(s0, c));
            TEST_ASSERT(ptrs.size() == 8);
            if (round == 0) {
                first_ptrs.insert(ptrs.begin(), ptrs.end());
                TEST_ASSERT(first_ptrs.size() == 8);
            } else {
                for (const uint8_t * p : ptrs) {
                    TEST_ASSERT(first_ptrs.count(p) == 1);
                }
            }
        } else {
            TEST_ASSERT(res->count_evicted_halo_chunks(s0) == 0);
            TEST_ASSERT(res->live_halo_mapped_bytes() == 0);
        }

        if (round == 2) {
            TEST_ASSERT(res->capture_snapshot(s0, 768, snap, err));
            TEST_ASSERT(snap.valid());
            TEST_ASSERT(snap.chunks.size() == 12);
            TEST_ASSERT(snap.chunks[1] != nullptr);
            if (halo_mapped_supported) {
                TEST_ASSERT(snap.chunks[1]->halo_slab != nullptr);
                TEST_ASSERT(snap.chunks[1]->halo_host_ptr != nullptr);
                TEST_ASSERT(snap.chunks[1]->halo_dev_ptr != nullptr);
            }
            expected_c1.assign(snap.chunks[1]->data(), snap.chunks[1]->data() + chunk_bytes);
        }

        res->clear(s0);
        sm.retire(s0);
        if (!halo_mapped_supported) {
            TEST_ASSERT(res->live_halo_mapped_bytes() == 0);
        } else {
            TEST_ASSERT(res->live_halo_mapped_bytes() == 8 * chunk_bytes);
        }
    }

    // Snapshot outliving detach_tensors() and ~KvSlotResidency() must keep slab/host memory valid.
    TEST_ASSERT(res->detach_tensors());
    res.reset();
    if (halo_mapped_supported) {
        TEST_ASSERT(snap.chunks[1]->halo_slab != nullptr);
    }
    TEST_ASSERT(std::memcmp(snap.chunks[1]->data(), expected_c1.data(), chunk_bytes) == 0);
    snap = {};

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
}

TEST_CASE(KvSlotResidencyFixture, test_gpu_paged_transfer_pinned_cached_fence_and_rebind) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) SKIP("no CUDA/HIP device");

    // Part A: Multi-batch (> 16 MiB) kvflash_paged_transfer_gpu with mixed pinned/pageable
    // host_is_pinned flags, explicit target_dev, and GPU fence_stream (no host sync before call).
    {
        constexpr int n_planes = 4;
        constexpr int bpc = 4;
        constexpr size_t bb = 65536;  // 64 KiB/blk -> 1 MiB/chunk
        constexpr int pool_blocks = 128;
        constexpr int n_chunks = 20;  // 20 MiB -> spans 2 batches across 16 MiB slot
        constexpr size_t chunk_bytes = (size_t)n_planes * (size_t)bpc * bb;

        ggml_init_params ip{ggml_tensor_overhead() * 8, nullptr, true};
        ggml_context * ctx = ggml_init(ip);
        std::vector<ggml_tensor *> tensors;
        for (int p = 0; p < n_planes; ++p) {
            tensors.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t)(bb * pool_blocks)));
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        TEST_ASSERT(buf != nullptr);

        std::vector<std::vector<uint8_t>> orig_planes((size_t)n_planes);
        for (int p = 0; p < n_planes; ++p) {
            const size_t total = bb * (size_t)pool_blocks;
            orig_planes[(size_t)p].resize(total);
            for (size_t i = 0; i < total; ++i) {
                orig_planes[(size_t)p][i] = (uint8_t)(((p + 3) * 41 + i * 19 + (i >> 9) * 7) & 0xFFu);
            }
            ggml_backend_tensor_set_async(be, tensors[(size_t)p], orig_planes[(size_t)p].data(), 0, total);
        }

        std::vector<uint32_t> phys_d2h((size_t)n_chunks * (size_t)bpc);
        std::vector<uint32_t> phys_h2d((size_t)n_chunks * (size_t)bpc);
        for (int c = 0; c < n_chunks; ++c) {
            for (int b = 0; b < bpc; ++b) {
                const int idx = c * bpc + b;
                phys_d2h[(size_t)idx] = (uint32_t)((idx * 5) % 80);
                phys_h2d[(size_t)idx] = (uint32_t)(24 + ((idx * 3) % 80));
            }
        }

        std::vector<KvFlashPlaneDesc> descs;
        size_t coff = 0;
        for (int p = 0; p < n_planes; ++p) {
            descs.push_back({static_cast<uint8_t *>(tensors[(size_t)p]->data), bb, coff});
            coff += bb * (size_t)bpc;
        }

        struct PinnedGuard {
            std::vector<uint8_t *> ptrs;
            ~PinnedGuard() {
                for (uint8_t * p : ptrs) {
                    if (p) (void)cudaFreeHost(p);
                }
            }
        } pinned_guard;

        std::vector<std::vector<uint8_t>> pageable_bufs((size_t)n_chunks);
        std::vector<uint8_t *> host_ptrs((size_t)n_chunks, nullptr);
        std::vector<uint8_t> host_is_pinned((size_t)n_chunks, 0);
        int pinned_count = 0;
        for (int c = 0; c < n_chunks; ++c) {
            if (c % 2 == 0) {
                void * p = nullptr;
                if (cudaMallocHost(&p, chunk_bytes) == cudaSuccess && p != nullptr) {
                    uint8_t * up = static_cast<uint8_t *>(p);
                    pinned_guard.ptrs.push_back(up);
                    std::memset(up, 0xCCu, chunk_bytes);
                    host_ptrs[(size_t)c] = up;
                    host_is_pinned[(size_t)c] = 1;
                    ++pinned_count;
                    continue;
                }
                (void)cudaGetLastError();
            }
            pageable_bufs[(size_t)c].assign(chunk_bytes, 0xCCu);
            host_ptrs[(size_t)c] = pageable_bufs[(size_t)c].data();
            host_is_pinned[(size_t)c] = 0;
        }
        TEST_ASSERT(pinned_count == n_chunks / 2);

        KvFlashFusedWs * ws = kvflash_fused_ws_new();
        TEST_ASSERT(ws != nullptr);
        const int target_dev = ggml_backend_cuda_get_device_id(be);
        void * fence_stream = ggml_backend_cuda_enter_stream(be);
        TEST_ASSERT(fence_stream != nullptr);

        bool unsupported = true;
        bool synced = false;
        std::string err;
        // Direct D2H ordered behind async tensor_set_async via fence_stream (no host sync).
        TEST_ASSERT(kvflash_paged_transfer_gpu(
            ws, descs, bpc, chunk_bytes, phys_d2h.data(), host_ptrs.data(),
            n_chunks, /*is_d2h=*/true, &unsupported, &err, &synced,
            target_dev, fence_stream, host_is_pinned.data()));
        TEST_ASSERT(!unsupported);
        TEST_ASSERT(synced);

        for (int c = 0; c < n_chunks; ++c) {
            size_t off = 0;
            for (int p = 0; p < n_planes; ++p) {
                for (int b = 0; b < bpc; ++b) {
                    const uint32_t pb = phys_d2h[(size_t)c * (size_t)bpc + (size_t)b];
                    TEST_ASSERT(std::memcmp(
                        host_ptrs[(size_t)c] + off + (size_t)b * bb,
                        orig_planes[(size_t)p].data() + (size_t)pb * bb, bb) == 0);
                }
                off += bb * (size_t)bpc;
            }
        }

        // Async wipe followed immediately by fenced H2D scatter (no host sync between).
        std::vector<uint8_t> wiped(bb * (size_t)pool_blocks, 0xA5u);
        for (int p = 0; p < n_planes; ++p) {
            ggml_backend_tensor_set_async(be, tensors[(size_t)p], wiped.data(), 0, wiped.size());
        }
        TEST_ASSERT(kvflash_paged_transfer_gpu(
            ws, descs, bpc, chunk_bytes, phys_h2d.data(), host_ptrs.data(),
            n_chunks, /*is_d2h=*/false, &unsupported, &err, &synced,
            target_dev, fence_stream, host_is_pinned.data()));
        TEST_ASSERT(!unsupported);
        TEST_ASSERT(synced);

        std::vector<uint8_t> touched((size_t)pool_blocks, 0);
        for (uint32_t pb : phys_h2d) touched[pb] = 1;
        for (int p = 0; p < n_planes; ++p) {
            std::vector<uint8_t> readback(bb * (size_t)pool_blocks, 0);
            ggml_backend_tensor_get(tensors[(size_t)p], readback.data(), 0, readback.size());
            for (int c = 0; c < n_chunks; ++c) {
                for (int b = 0; b < bpc; ++b) {
                    const uint32_t src_pb = phys_d2h[(size_t)c * (size_t)bpc + (size_t)b];
                    const uint32_t dst_pb = phys_h2d[(size_t)c * (size_t)bpc + (size_t)b];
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
    }

    // Part B: KvSlotResidency::rebind_tensors() invalidates cached KvFlashPlaneDesc &
    // rebuilds for new device buffers with force_halo_mapped = true.
    {
        constexpr int bpc = 4;
        constexpr int pool_blocks = 96;
        constexpr size_t bb = 4096;

        ggml_init_params ip{ggml_tensor_overhead() * 12, nullptr, true};
        ggml_context * ctx1 = ggml_init(ip);
        ggml_tensor * k1 = ggml_new_tensor_1d(ctx1, GGML_TYPE_I8, (int64_t)(bb * pool_blocks));
        ggml_tensor * v1 = ggml_new_tensor_1d(ctx1, GGML_TYPE_I8, (int64_t)(bb * pool_blocks));
        ggml_backend_buffer_t buf1 = ggml_backend_alloc_ctx_tensors(ctx1, be);
        TEST_ASSERT(buf1 != nullptr);

        std::vector<uint8_t> zeros(bb * (size_t)pool_blocks, 0x11u);
        ggml_backend_tensor_set(k1, zeros.data(), 0, zeros.size());
        ggml_backend_tensor_set(v1, zeros.data(), 0, zeros.size());

        PagedKvPool pool(/*physical_block_count=*/pool_blocks, /*max_sequences=*/2, /*block_size=*/16);
        BatchSlotManager sm(pool, /*max_ctx=*/1024);
        sm.set_max_resident_tokens(512);

        KvSlotResidency::Config cfg;
        cfg.per_slot_tokens = 512;
        cfg.chunk_tokens = 64;
        cfg.preamble_reserve_tokens = 64;
        cfg.recall_chunks = 1;
        cfg.tail_window_chunks = 1;
        cfg.force_halo_mapped = true;

        KvSlotResidency res(pool, be, {{k1, 0, bb}, {v1, 0, bb}}, cfg);
        std::string err;
        {
            std::vector<int32_t> prompt(640, 1);
            auto ar = sm.admit(1, prompt, SamplerCfg{});
            TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
            const int s0 = ar.slot;
            res.init_slot(s0, sm.slot(s0).handle, 64);
            TEST_ASSERT(res.ensure_capacity(s0, 0, 512, err));
            TEST_ASSERT(sm.append_prefill(s0, 512).ok);
            res.on_tokens_written(s0, 0, 512);
            TEST_ASSERT(res.ensure_capacity(s0, 512, 128, err));
            TEST_ASSERT(sm.append_prefill(s0, 128).ok);
            res.on_tokens_written(s0, 512, 640);
            TEST_ASSERT(!res.is_chunk_resident(s0, 1));
            res.clear(s0);
            sm.retire(s0);
        }

        // Detach and rebind to completely new device buffers with distinct patterns.
        TEST_ASSERT(res.detach_tensors());
        ggml_backend_buffer_free(buf1);
        ggml_free(ctx1);

        ggml_context * ctx2 = ggml_init(ip);
        ggml_tensor * k2 = ggml_new_tensor_1d(ctx2, GGML_TYPE_I8, (int64_t)(bb * pool_blocks));
        ggml_tensor * v2 = ggml_new_tensor_1d(ctx2, GGML_TYPE_I8, (int64_t)(bb * pool_blocks));
        ggml_backend_buffer_t buf2 = ggml_backend_alloc_ctx_tensors(ctx2, be);
        TEST_ASSERT(buf2 != nullptr);

        std::vector<uint8_t> k2_pat(bb * (size_t)pool_blocks);
        std::vector<uint8_t> v2_pat(bb * (size_t)pool_blocks);
        for (size_t i = 0; i < k2_pat.size(); ++i) {
            k2_pat[i] = (uint8_t)((0x80u + i * 7) & 0xFFu);
            v2_pat[i] = (uint8_t)((0x40u + i * 11) & 0xFFu);
        }
        ggml_backend_tensor_set(k2, k2_pat.data(), 0, k2_pat.size());
        ggml_backend_tensor_set(v2, v2_pat.data(), 0, v2_pat.size());

        res.rebind_tensors(be, {{k2, 0, bb}, {v2, 0, bb}});

        std::vector<int32_t> prompt(640, 2);
        auto ar = sm.admit(2, prompt, SamplerCfg{});
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
        const int s0 = ar.slot;
        res.init_slot(s0, sm.slot(s0).handle, 64);

        // Record physical blocks for chunk 1 before eviction.
        TEST_ASSERT(res.ensure_capacity(s0, 0, 512, err));
        TEST_ASSERT(sm.append_prefill(s0, 512).ok);
        res.on_tokens_written(s0, 0, 512);
        PagedKvSequenceSnapshot snap;
        TEST_ASSERT(pool.sequence(sm.slot(s0).handle, snap) == PagedKvStatus::Ok);
        std::vector<uint32_t> c1_blocks(snap.block_table.begin() + bpc, snap.block_table.begin() + 2 * bpc);

        // Evict chunk 1 & 2 -> D2H must read from k2/v2 (rebuilt cached_planes_), not stale k1/v1.
        TEST_ASSERT(res.ensure_capacity(s0, 512, 128, err));
        TEST_ASSERT(sm.append_prefill(s0, 128).ok);
        res.on_tokens_written(s0, 512, 640);
        TEST_ASSERT(!res.is_chunk_resident(s0, 1));
        const uint8_t * h1 = res.host_chunk_data(s0, 1);
        TEST_ASSERT(h1 != nullptr);
        for (int b = 0; b < bpc; ++b) {
            const uint32_t pb = c1_blocks[(size_t)b];
            TEST_ASSERT(std::memcmp(h1 + (size_t)b * bb, k2_pat.data() + (size_t)pb * bb, bb) == 0);
            TEST_ASSERT(std::memcmp(h1 + (size_t)bpc * bb + (size_t)b * bb, v2_pat.data() + (size_t)pb * bb, bb) == 0);
        }

        // Recall chunk 1 -> H2D must write into k2/v2 cleanly.
        std::vector<float> scores(10, 0.0f);
        scores[1] = 100.0f;
        std::vector<int> picked;
        TEST_ASSERT(res.apply_recall(s0, 640, 640, scores, 1, &picked, err));
        TEST_ASSERT(!picked.empty() && picked[0] == 1);
        TEST_ASSERT(res.is_chunk_resident(s0, 1));
        TEST_ASSERT(pool.sequence(sm.slot(s0).handle, snap) == PagedKvStatus::Ok);
        for (int b = 0; b < bpc; ++b) {
            const uint32_t new_pb = snap.block_table[(size_t)bpc + (size_t)b];
            const uint32_t old_pb = c1_blocks[(size_t)b];
            std::vector<uint8_t> k_got(bb), v_got(bb);
            ggml_backend_tensor_get(k2, k_got.data(), (size_t)new_pb * bb, bb);
            ggml_backend_tensor_get(v2, v_got.data(), (size_t)new_pb * bb, bb);
            TEST_ASSERT(std::memcmp(k_got.data(), k2_pat.data() + (size_t)old_pb * bb, bb) == 0);
            TEST_ASSERT(std::memcmp(v_got.data(), v2_pat.data() + (size_t)old_pb * bb, bb) == 0);
        }

        res.clear(s0);
        sm.retire(s0);
        TEST_ASSERT(res.detach_tensors());
        ggml_backend_buffer_free(buf2);
        ggml_free(ctx2);
    }

    ggml_backend_free(be);
}

TEST_CASE(KvSlotResidencyFixture, test_kvflash_pager_host_budget_release_and_snapshot_retention) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) SKIP("no CUDA/HIP device");
    constexpr int nl = 2, nh = 2, hd = 64, ct = 64, pt = 512;
    ggml_init_params ip{ggml_tensor_overhead() * 16, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> ks(nl), vs(nl);
    for (int l = 0; l < nl; ++l) {
        ks[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hd, pt, nh);
        vs[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hd, pt, nh);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    TEST_ASSERT(buf != nullptr);
    KvFlashConfig pc{ct, pt, 1, 2, 0};
    const size_t sb = (size_t)ct * ks[0]->nb[1], cb = (size_t)nl * 2 * nh * sb;
    auto write_c = [&](KvFlashPager & p, int c, uint8_t v) {
        std::vector<uint8_t> seg(sb, v); int blk = -1;
        for (int t = 0; t < ct; ++t) { const int r = p.slot_for((int64_t)c * ct + t); TEST_ASSERT(r >= 0); if (!t) blk = r / ct; }
        for (int l = 0; l < nl; ++l) for (int h = 0; h < nh; ++h) {
            ggml_backend_tensor_set(ks[l], seg.data(), (size_t)blk * sb + (size_t)h * ks[l]->nb[2], sb);
            ggml_backend_tensor_set(vs[l], seg.data(), (size_t)blk * sb + (size_t)h * vs[l]->nb[2], sb);
        }
    };
    auto budget = std::make_shared<KvFlashHostBudget>(); budget->max_bytes = 32 * cb;
    KvFlashPager pager; pager.set_host_budget(budget);
    for (bool pinned : {true, false}) {
        pager.set_pinned_host_backing(pinned);
        TEST_ASSERT(pager.attach(pc, ks, vs));
        for (int c = 0; c < 16; ++c) write_c(pager, c, (uint8_t)((pinned ? 0x10 : 0x50) + c));
        pager.synchronize_paging();
        TEST_ASSERT(pager.stats().host_bytes == (int64_t)(8 * cb) && budget->used_bytes == 8 * cb);
        KvFlashCowSnapshot snap = pager.export_cow_snapshot();
        TEST_ASSERT(snap.valid() && snap.host_bytes() == 16 * cb && budget->used_bytes == 16 * cb);
        pager.truncate((int64_t)6 * ct);
        TEST_ASSERT(pager.stats().host_bytes < (int64_t)(16 * cb) && budget->used_bytes == 16 * cb);
        pager.truncate(0);
        TEST_ASSERT(pager.stats().host_bytes == 0 && budget->used_bytes == 16 * cb);
        snap = {};
        TEST_ASSERT(budget->used_bytes == 0);
        for (int c = 0; c < 16; ++c) write_c(pager, c, (uint8_t)((pinned ? 0x20 : 0x60) + c));
        pager.synchronize_paging();
        TEST_ASSERT(pager.stats().host_bytes == (int64_t)(8 * cb) && budget->used_bytes == 8 * cb);
        std::vector<uint8_t> got(cb); pager.read_chunk(0, got.data());
        TEST_ASSERT(got[0] == (uint8_t)(pinned ? 0x20 : 0x60));
        pager.reset();
        TEST_ASSERT(pager.stats().host_bytes == 0 && budget->used_bytes == 0);
    }
    ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(be);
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

TEST_CASE(KvSlotResidencyFixture, test_kvflash4_dcbox_oracle_and_adversarial_enclosure) {
    float qz[256]{}, qe[256]; HaloPackedQ pq{};
    TEST_ASSERT(pack_q_oracle(qz, 1.0f / 16.0f, pq));
    for (int g = 0; g < 8; ++g) TEST_ASSERT(pq.d_log2[g] == 0.0f);
    for (int i = 0; i < 256; ++i) { TEST_ASSERT(pq.qs[i] == 0); qe[i] = (i & 1) ? -3.5f : 3.5f; }
    TEST_ASSERT(pack_q_oracle(qe, 1.0f / 16.0f, pq));
    for (int g = 0; g < 8; ++g)
        TEST_ASSERT(std::fabs(pq.d_log2[g] - (3.5f / 127.0f) * (kLog2EF / 16.0f)) < 1e-7f &&
                    pq.qs[g * 32] == 127 && pq.qs[g * 32 + 1] == -127);

    HaloQ8Block k[16][8]{}, kg[16]; DcBox16 box{}; double L = 0.0, U = 0.0;
    for (ggml_fp16_t sc : {ggml_fp16_t(0x0000), ggml_fp16_t(0x0001), ggml_fp16_t(0x03FF), ggml_fp16_t(0x5900)}) {
        for (int t = 0; t < 16; ++t) for (int g = 0; g < 8; ++g) {
            k[t][g].d = sc;
            for (int j = 0; j < 32; ++j) k[t][g].qs[j] = (int8_t)(((t + j) & 1) ? -127 : 127);
        }
        for (int g = 0; g < 8; ++g) {
            for (int t = 0; t < 16; ++t) kg[t] = k[t][g];
            TEST_ASSERT(dcbox_encode_group(kg, box.d[g], &box.min_max[g * 32]));
        }
        TEST_ASSERT(dcbox_eval_interval(box, pq, L, U));
        for (int t = 0; t < 16; ++t) { const double ex = exact_dot_log2_d(k, t, pq); TEST_ASSERT(L <= ex && ex <= U); }
    }
    kg[0].d = 0x7BFF; kg[0].qs[0] = 127;
    TEST_ASSERT(!dcbox_encode_group(kg, box.d[0], box.min_max));
    ggml_fp16_t h_bad = 0;
    const float edge = std::nextafter(7.0f * ggml_fp16_to_fp32((ggml_fp16_t)0x3C01), FLT_MAX);
    TEST_ASSERT(!fp16_ceil_bound(65504.0f * 8.0f, h_bad) && !fp16_ceil_bound(INFINITY, h_bad) && !fp16_ceil_bound(NAN, h_bad));
    TEST_ASSERT(fp16_ceil_bound(edge, h_bad) && 7.0 * (double)ggml_fp16_to_fp32(h_bad) >= (double)edge);
    for (uint8_t bm : {uint8_t(0x08), uint8_t(0x80), uint8_t(0x88)}) {
        DcBox16 bad = box; bad.min_max[0] = bm; TEST_ASSERT(!dcbox_eval_interval(bad, pq, L, U));
    }
    HaloPackedQ pq_nan = pq; pq_nan.d_log2[0] = NAN;
    TEST_ASSERT(!dcbox_eval_interval(box, pq_nan, L, U));

    std::mt19937 rng(0x4B564634u);
    std::uniform_int_distribution<int> q8d(-127, 127);
    std::uniform_real_distribution<float> qfd(-4.0f, 4.0f);
    const ggml_fp16_t rsc[] = {0x0001, 0x03FF, 0x0400, 0x2E66, 0x3C00, 0x4C00};
    for (int trial = 0; trial < 100000; ++trial) {
        if ((trial & 255) == 0) {
            float qv[256]; for (int i = 0; i < 256; ++i) qv[i] = qfd(rng);
            TEST_ASSERT(pack_q_oracle(qv, 1.0f / 16.0f, pq));
            for (int t = 0; t < 16; ++t) for (int g = 0; g < 8; ++g) {
                k[t][g].d = rsc[rng() % 6];
                for (int j = 0; j < 32; ++j) k[t][g].qs[j] = (int8_t)q8d(rng);
            }
            for (int g = 0; g < 8; ++g) {
                for (int t = 0; t < 16; ++t) kg[t] = k[t][g];
                TEST_ASSERT(dcbox_encode_group(kg, box.d[g], &box.min_max[g * 32]));
            }
        } else {
            const int g = trial & 7, j = (trial >> 3) & 31, t = (trial >> 8) & 15;
            k[t][g].qs[j] = (int8_t)q8d(rng); pq.qs[g * 32 + j] = (int8_t)q8d(rng);
            for (int r = 0; r < 16; ++r) kg[r] = k[r][g];
            TEST_ASSERT(dcbox_encode_group(kg, box.d[g], &box.min_max[g * 32]));
        }
        TEST_ASSERT(dcbox_eval_interval(box, pq, L, U));
        const double ex = exact_dot_log2_d(k, trial & 15, pq);
        TEST_ASSERT(L <= ex && ex <= U);
    }
}

TEST_CASE(KvSlotResidencyFixture, test_kvflash4_cert_heap_bg_and_3lane_parity) {
    std::vector<int32_t> zoom, bg;
    std::vector<HeapCand> small(1000);
    for (int i = 0; i < 1000; ++i) small[i] = {i, 0.0009f, 0.0f, false};
    uint32_t st = run_cert_heap_oracle(1.0, small, 0.01, zoom, bg);  // sum=0.90 > 0.01
    TEST_ASSERT((st & GGML_HALO_STATUS_SATURATED) && !(st & GGML_HALO_STATUS_CERTIFIED) && zoom.size() == 64 && zoom.size() + bg.size() == 1000);
    TEST_ASSERT(!(run_cert_heap_oracle(0.0, {{0, 1e-6f, 1.0f, false}}, 0.01, zoom, bg) & GGML_HALO_STATUS_CERTIFIED));
    st = run_cert_heap_oracle(1.0, {{0, 0.001f, 0.0f, false}, {1, 0.002f, 0.0f, false}}, 0.01, zoom, bg);
    TEST_ASSERT((st & GGML_HALO_STATUS_CERTIFIED) && !(st & GGML_HALO_STATUS_SATURATED) && zoom.empty());
    // Astra Round-3 pure-FP32 soundness checks (zero double in production kernels).
    auto up_f = [](float x) { return std::nextafter(x, INFINITY); };
    auto dn_f = [](float x) { return std::nextafter(x, -INFINITY); };
    const double u24 = std::ldexp(1.0, -24), g5 = 5.0 * u24 / (1.0 - 5.0 * u24);
    uint32_t qbits = 0x3a3aa618u; float qf = 0.0f; std::memcpy(&qf, &qbits, 4);
    const double exact_a = ((double)qf * 1.375 * 1120.0 + 3.0 * u24) * (1.0 + g5);
    const float sh_f = (qf * 1.375f) * 1120.0f;
    const float ub_f = up_f(up_f(std::fmaf(9.5367431640625e-7f, std::fabs(sh_f), sh_f)) + 4.0f * FLT_MIN);
    TEST_ASSERT((double)ub_f >= exact_a);
    const double exact_cert = 256.0 + std::log2(11.0) + std::log2(0.01 / 0.99);
    const float den = up_f(1.0f - 0.01f), ratio = dn_f(dn_f(0.01f * dn_f(11.0f * 0.999f)) / den);
    int ef = 0; const float mf = std::frexp(ratio, &ef);
    const float cert_f = dn_f(256.0f + dn_f((float)(ef - 1) + (2.0f * mf - 1.0f)));
    TEST_ASSERT((double)cert_f <= exact_cert);
    std::vector<HeapCand> ties;
    for (int i = 0; i < 65; ++i) ties.push_back({i, 0.001f, i == 64 ? 0.0005f : 0.0001f, false});
    ties[2].b_up = 0.002f; ties[5].b_up = 0.002f;
    st = run_cert_heap_oracle(0.05, ties, 0.02, zoom, bg);
    TEST_ASSERT((st & GGML_HALO_STATUS_SATURATED) && (st & GGML_HALO_STATUS_CERTIFIED));
    TEST_ASSERT(zoom.size() == 64 && zoom[0] == 64 && zoom[1] == 2 && zoom[2] == 5 && bg.size() == 1 && bg[0] == 63);
    std::vector<HeapCand> mix;
    for (int i = 0; i < 80; ++i) mix.push_back({i, 1.0f + 0.01f * i, 0.0f, (i % 7) == 0});
    run_cert_heap_oracle(1.0, mix, 0.01, zoom, bg);
    std::set<int32_t> seen(zoom.begin(), zoom.end());
    for (int32_t id : bg) TEST_ASSERT(seen.insert(id).second);
    TEST_ASSERT(seen.size() == 80 && kLn2 / 6.0 > 0.115 && kLn2 / 6.0 < 0.116);
    for (int i = 0; i < 80; i += 7) TEST_ASSERT(std::find(zoom.begin(), zoom.end(), i) == zoom.end());
    auto comb3 = [](const float m[3], const float l[3], const float a[3]) {
        const float mx = std::max(m[0], std::max(m[1], m[2]));
        float n = 0.0f, d = 0.0f;
        for (int i = 0; i < 3; ++i) if (l[i] > 0.0f) { const float w = std::exp2(m[i] - mx); n += w * a[i]; d += w * l[i]; }
        return d > 0.0f ? n / d : 0.0f;
    };
    const float nm[3] = {1.5f, -FLT_MAX, -FLT_MAX}, nl[3] = {2.0f, 0.0f, 0.0f}, na[3] = {6.0f, 0.0f, 0.0f};
    TEST_ASSERT(std::fabs(comb3(nm, nl, na) - 3.0f) < 1e-6f);
    for (int np : {1, 128}) {
        double mr = -1e30, lr = 0.0, ar = 0.0;
        float m3[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX}, l3[3]{}, a3[3]{};
        for (int p = 0; p < np; ++p) {
            const float mp = -3.0f + 0.05f * p, lp = 1.0f + 0.1f * (p & 3), ap = lp * (0.25f * p - 1.0f);
            const int ln = p % 3;
            const float mx = std::max(m3[ln], mp), w0 = l3[ln] > 0.0f ? std::exp2(m3[ln] - mx) : 0.0f, w1 = std::exp2(mp - mx);
            a3[ln] = w0 * a3[ln] + w1 * ap; l3[ln] = w0 * l3[ln] + w1 * lp; m3[ln] = mx;
            const double mn = std::max(mr, (double)mp);
            ar = (lr > 0.0 ? std::exp2(mr - mn) * ar : 0.0) + std::exp2((double)mp - mn) * ap;
            lr = (lr > 0.0 ? std::exp2(mr - mn) * lr : 0.0) + std::exp2((double)mp - mn) * lp; mr = mn;
        }
        TEST_ASSERT(std::fabs((double)comb3(m3, l3, a3) - (ar / lr)) < 1e-5);
    }
}

#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
TEST_CASE(KvSlotResidencyFixture, test_kvflash4_dcbox256_residency_and_flat_quant) {
    constexpr int L = 1, HK = 2, Hq = 4, D = 256, B = 16, ct = 64;
    TEST_ASSERT(kvflash_dcbox256_chunk_bytes(0, HK) == 0 && kvflash_dcbox256_chunk_bytes(L, 0) == 0);
    TEST_ASSERT(kvflash_dcbox256_chunk_bytes(L, HK) == (size_t)L * HK * sizeof(DcBoxChunkPlane));
    // 1. Check 4-chunk Q8_0 DC-Box flat quantizer CPU path (ws == nullptr).
    constexpr size_t pbytes = (size_t)ct * 8 * sizeof(HaloQ8Block);
    std::vector<uint8_t> fk((size_t)L * HK * pbytes), fv((size_t)L * HK * pbytes);
    for (int h = 0; h < HK; ++h) for (int t = 0; t < ct; ++t) for (int g = 0; g < 8; ++g) {
        HaloQ8Block kb{}, vb{}; kb.d = ggml_fp32_to_fp16(0.0625f); vb.d = ggml_fp32_to_fp16(0.25f);
        for (int j = 0; j < 32; ++j) { kb.qs[j] = (int8_t)((t * 3 + g * 5 + j * 7 + h) % 251 - 125); vb.qs[j] = (int8_t)(4 * (h + 1)); }
        const size_t off = ((size_t)h * ct + t) * 8 * sizeof(HaloQ8Block) + g * sizeof(HaloQ8Block);
        std::memcpy(fk.data() + off, &kb, sizeof(kb)); std::memcpy(fv.data() + off, &vb, sizeof(vb));
    }
    std::vector<DcBoxChunkPlane> out_pl((size_t)L * HK); std::string err;
    TEST_ASSERT(kvflash_dcbox256_quantize_flat_q8(nullptr, L, HK, ct, {fk.data()}, {fv.data()}, {0}, out_pl.data(), &err));
    float qv[256]; for (int i = 0; i < 256; ++i) qv[i] = (i & 3) - 1.5f;
    HaloPackedQ pq{}; TEST_ASSERT(pack_q_oracle(qv, 1.0f / 16.0f, pq));
    for (int h = 0; h < HK; ++h) {
        const float mv = ggml_fp16_to_fp32(out_pl[h].mean_v[0].d) * out_pl[h].mean_v[0].qs[0];
        TEST_ASSERT(std::isfinite(mv) && std::fabs(mv - (float)(h + 1)) < 0.1f);
        for (int bi = 0; bi < 4; ++bi) {
            double Lo = 0.0, Hi = 0.0; TEST_ASSERT(dcbox_eval_interval(out_pl[h].boxes[bi], pq, Lo, Hi));
            HaloQ8Block k16[16][8];
            std::memcpy(k16, fk.data() + ((size_t)h * ct + bi * 16) * 8 * sizeof(HaloQ8Block), sizeof(k16));
            for (int t = 0; t < 16; ++t) { const double ex = exact_dot_log2_d(k16, t, pq); TEST_ASSERT(Lo <= ex && ex <= Hi); }
        }
    }
    ggml_backend_t be = ggml_backend_cuda_init(0); if (!be) SKIP("no CUDA/HIP device");
    constexpr int n_blocks = 64, per_slot = 256;
    ggml_init_params ip{ggml_tensor_overhead() * 8 + 1024, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tk = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, n_blocks * B, HK);
    ggml_tensor * tv = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, n_blocks * B, HK);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be); TEST_ASSERT(buf != nullptr);
    ggml_backend_buffer_clear(buf, 0);
    std::vector<PagedKvTensor> planes;
    for (int h = 0; h < HK; ++h) planes.push_back({tk, (size_t)h * tk->nb[2], (size_t)B * tk->nb[1]});
    for (int h = 0; h < HK; ++h) planes.push_back({tv, (size_t)h * tv->nb[2], (size_t)B * tv->nb[1]});
    PagedKvPool pool(n_blocks, 2, B); BatchSlotManager sm(pool, 2048); sm.set_max_resident_tokens(per_slot);
    KvSlotResidency::Config cfg; cfg.per_slot_tokens = per_slot; cfg.chunk_tokens = ct; cfg.preamble_reserve_tokens = ct;
    cfg.tail_window_chunks = 1; cfg.force_halo_mapped = true; cfg.archive_format = KvSlotResidency::ArchiveFormat::DCBOX256;
    KvSlotResidency res(pool, be, planes, cfg); res.configure_k2(L, HK, D);
    std::vector<int32_t> prompt(640, 3);
    auto ar = sm.admit(1, prompt, SamplerCfg{}); TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot; res.init_slot(s0, sm.slot(s0).handle, ct);
    for (int pos = 0; pos < 576; pos += ct) {
        TEST_ASSERT(res.ensure_capacity(s0, pos, ct, err) && sm.append_prefill(s0, ct).ok);
        res.on_tokens_written(s0, pos, pos + ct);
    }
    std::vector<float> q((size_t)L * Hq * D, 0.1f), top_scores;
    TEST_ASSERT(!res.score_exact_mass_gpu(s0, 8, L, Hq, HK, D, {q.data()}, top_scores, nullptr, &err));
    std::vector<const uint8_t *> raw_q8; std::vector<const void *> dcbox;
    TEST_ASSERT(res.collect_evicted_halo_chunks(s0, raw_q8, dcbox, err) && !dcbox.empty() && raw_q8.size() == dcbox.size());
    const size_t n_ev = dcbox.size();
    for (const void * p : dcbox) TEST_ASSERT(p != nullptr);
    TEST_ASSERT(res.host_bytes_used() >= res.live_halo_mapped_bytes());
    if (ggml_backend_cuda_halo_device() >= 0) TEST_ASSERT(res.live_halo_mapped_bytes() > 0);
    KvSlotResidency::Snapshot snap; TEST_ASSERT(res.capture_snapshot(s0, 576, snap, err));
    res.clear(s0); sm.retire(s0);
    auto ar2 = sm.admit(2, prompt, SamplerCfg{}); TEST_ASSERT(ar2.status == BatchEngine::AdmitResult::Status::admitted);
    const int s1 = ar2.slot; PagedKvSequenceSnapshot seq; std::vector<uint8_t> bmask, cmask;
    res.build_restore_resident_mask(snap, ct, bmask, cmask);
    TEST_ASSERT(sm.append_prefill(s1, 576).ok && pool.sequence(sm.slot(s1).handle, seq) == PagedKvStatus::Ok);
    TEST_ASSERT(res.restore_snapshot(s1, sm.slot(s1).handle, snap, ct, cmask, seq.block_table, err)); snap = {};
    TEST_ASSERT(res.collect_evicted_halo_chunks(s1, raw_q8, dcbox, err) && dcbox.size() == n_ev && raw_q8.size() == n_ev);
    for (const void * pv : dcbox) {
        const auto * p = static_cast<const DcBoxChunkPlane *>(pv);
        TEST_ASSERT(p != nullptr);
        if (ggml_backend_cuda_halo_device() < 0) {
            double Lo, Hi;
            TEST_ASSERT(dcbox_eval_interval(p->boxes[0], pq, Lo, Hi));
        }
    }
    TEST_ASSERT(res.truncate(s1, ct));
    TEST_ASSERT(res.collect_evicted_halo_chunks(s1, raw_q8, dcbox, err) && dcbox.empty());
    res.clear(s1); sm.retire(s1);
    TEST_ASSERT(res.host_bytes_used() >= res.live_halo_mapped_bytes() && res.host_bytes_used() > 0);
    TEST_ASSERT(res.detach_tensors());
    ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(be);
}

TEST_CASE(KvSlotResidencyFixture, test_kvflash4_dcbox128_residency_and_flat_quant) {
    constexpr int L = 1, HK = 2, D = 128, B = 16, ct = 64, NBLK = 4;
    TEST_ASSERT(kvflash_dcbox_plane_bytes(128) == 688 && kvflash_dcbox_plane_bytes(256) == 1360 && kvflash_dcbox_plane_bytes(64) == 0);
    TEST_ASSERT(kvflash_dcbox256_chunk_bytes(L, HK, 128) == (size_t)L * HK * sizeof(DcBoxChunkPlane128));
    constexpr size_t pbytes = (size_t)ct * NBLK * sizeof(HaloQ8Block);
    std::vector<uint8_t> fk((size_t)L * HK * pbytes), fv((size_t)L * HK * pbytes);
    for (int h = 0; h < HK; ++h) for (int t = 0; t < ct; ++t) for (int g = 0; g < NBLK; ++g) {
        HaloQ8Block kb{}, vb{}; kb.d = ggml_fp32_to_fp16(0.0625f); vb.d = ggml_fp32_to_fp16(0.25f);
        for (int j = 0; j < 32; ++j) { kb.qs[j] = (int8_t)((t * 3 + g * 5 + j * 7 + h) % 251 - 125); vb.qs[j] = (int8_t)(4 * (h + 1)); }
        const size_t off = ((size_t)h * ct + t) * NBLK * sizeof(HaloQ8Block) + g * sizeof(HaloQ8Block);
        std::memcpy(fk.data() + off, &kb, sizeof(kb)); std::memcpy(fv.data() + off, &vb, sizeof(vb));
    }
    std::vector<DcBoxChunkPlane128> out_pl((size_t)L * HK);
    std::memset(out_pl.data(), 0xAA, out_pl.size() * sizeof(DcBoxChunkPlane128));
    std::string err;
    TEST_ASSERT(kvflash_dcbox256_quantize_flat_q8(nullptr, L, HK, ct, {fk.data()}, {fv.data()}, {0}, out_pl.data(), &err, nullptr, 128));
    float qv[256] = {}; for (int i = 0; i < 128; ++i) qv[i] = (i & 3) - 1.5f;
    HaloPackedQ pq{}; TEST_ASSERT(pack_q_oracle(qv, 1.0f / 16.0f, pq));
    for (int h = 0; h < HK; ++h) {
        for (int pb = 0; pb < 8; ++pb) TEST_ASSERT(out_pl[h].pad[pb] == 0u);
        const float mv = ggml_fp16_to_fp32(out_pl[h].mean_v[0].d) * out_pl[h].mean_v[0].qs[0];
        TEST_ASSERT(std::isfinite(mv) && std::fabs(mv - (float)(h + 1)) < 0.1f);
        for (int bi = 0; bi < 4; ++bi) {
            double Lo = 0.0, Hi = 0.0;
            for (int g = 0; g < NBLK; ++g) {
                const double sb = (double)pq.d_log2[g] * (double)ggml_fp16_to_fp32(out_pl[h].boxes[bi].d[g]);
                for (int j = 0; j < 32; ++j) {
                    const uint8_t mm = out_pl[h].boxes[bi].min_max[g * 32 + j];
                    const int al = (mm & 8u) ? ((int)(mm & 15u) - 16) : (int)(mm & 15u);
                    const int ah = ((mm >> 4) & 8u) ? ((int)(mm >> 4) - 16) : (int)(mm >> 4);
                    TEST_ASSERT(al != -8 && ah != -8 && al <= ah);
                    const double qj = (double)pq.qs[g * 32 + j], p0 = qj * sb * al, p1 = qj * sb * ah;
                    Lo += std::min(p0, p1); Hi += std::max(p0, p1);
                }
            }
            for (int t = 0; t < 16; ++t) {
                double ex = 0.0;
                for (int g = 0; g < NBLK; ++g) {
                    HaloQ8Block kb{};
                    std::memcpy(&kb, fk.data() + ((size_t)h * ct + bi * 16 + t) * NBLK * sizeof(HaloQ8Block) + g * sizeof(HaloQ8Block), sizeof(kb));
                    const double sb = (double)pq.d_log2[g] * (double)ggml_fp16_to_fp32(kb.d);
                    for (int j = 0; j < 32; ++j) ex += sb * (double)pq.qs[g * 32 + j] * (double)kb.qs[j];
                }
                TEST_ASSERT(Lo - 1e-6 <= ex && ex <= Hi + 1e-6);
            }
        }
    }
    ggml_backend_t be = ggml_backend_cuda_init(0); if (!be) SKIP("no CUDA/HIP device");
    constexpr int n_blocks = 64, per_slot = 256;
    ggml_init_params ip{ggml_tensor_overhead() * 8 + 1024, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tk = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, n_blocks * B, HK);
    ggml_tensor * tv = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, n_blocks * B, HK);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be); TEST_ASSERT(buf != nullptr);
    ggml_backend_buffer_clear(buf, 0);
    // Populate paged pool with non-zero Q8_0 data so restored DC-Box128 descriptors are numerically verified.
    for (int h = 0; h < HK; ++h) {
        for (int c = 0; c < (n_blocks * B) / ct; ++c) {
            const size_t off = (size_t)h * tk->nb[2] + (size_t)c * pbytes;
            ggml_backend_tensor_set(tk, fk.data() + (size_t)h * pbytes, off, pbytes);
            ggml_backend_tensor_set(tv, fv.data() + (size_t)h * pbytes, off, pbytes);
        }
    }
    std::vector<PagedKvTensor> planes;
    for (int h = 0; h < HK; ++h) planes.push_back({tk, (size_t)h * tk->nb[2], (size_t)B * tk->nb[1]});
    for (int h = 0; h < HK; ++h) planes.push_back({tv, (size_t)h * tv->nb[2], (size_t)B * tv->nb[1]});
    PagedKvPool pool(n_blocks, 2, B); BatchSlotManager sm(pool, 2048); sm.set_max_resident_tokens(per_slot);
    KvSlotResidency::Config cfg; cfg.per_slot_tokens = per_slot; cfg.chunk_tokens = ct; cfg.preamble_reserve_tokens = ct;
    cfg.tail_window_chunks = 1; cfg.force_halo_mapped = true; cfg.archive_format = KvSlotResidency::ArchiveFormat::DCBOX256;
    KvSlotResidency res(pool, be, planes, cfg); res.configure_k2(L, HK, D);
    std::vector<int32_t> prompt(640, 3);
    auto ar = sm.admit(1, prompt, SamplerCfg{}); TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot; res.init_slot(s0, sm.slot(s0).handle, ct);
    for (int pos = 0; pos < 576; pos += ct) {
        TEST_ASSERT(res.ensure_capacity(s0, pos, ct, err) && sm.append_prefill(s0, ct).ok);
        res.on_tokens_written(s0, pos, pos + ct);
    }
    std::vector<const uint8_t *> raw_q8; std::vector<const void *> dcbox;
    TEST_ASSERT(res.collect_evicted_halo_chunks(s0, raw_q8, dcbox, err) && !dcbox.empty());
    const size_t n_ev = dcbox.size();
    std::vector<std::vector<uint8_t>> saved_dc;
    if (ggml_backend_cuda_halo_device() < 0) {
        for (const void * pv : dcbox) {
            const auto * p = static_cast<const DcBoxChunkPlane128 *>(pv);
            TEST_ASSERT(p != nullptr && p->boxes[0].d[0] != 0);
            for (int i = 0; i < 8; ++i) TEST_ASSERT(p->pad[i] == 0);
            const auto * b = static_cast<const uint8_t *>(pv);
            saved_dc.emplace_back(b, b + (size_t)L * HK * sizeof(DcBoxChunkPlane128));
        }
    }
    KvSlotResidency::Snapshot snap; TEST_ASSERT(res.capture_snapshot(s0, 576, snap, err));
    res.clear(s0); sm.retire(s0);
    auto ar2 = sm.admit(2, prompt, SamplerCfg{}); TEST_ASSERT(ar2.status == BatchEngine::AdmitResult::Status::admitted);
    const int s1 = ar2.slot; PagedKvSequenceSnapshot seq; std::vector<uint8_t> bmask, cmask;
    res.build_restore_resident_mask(snap, ct, bmask, cmask);
    TEST_ASSERT(sm.append_prefill(s1, 576).ok && pool.sequence(sm.slot(s1).handle, seq) == PagedKvStatus::Ok);
    TEST_ASSERT(res.restore_snapshot(s1, sm.slot(s1).handle, snap, ct, cmask, seq.block_table, err));
    TEST_ASSERT(res.collect_evicted_halo_chunks(s1, raw_q8, dcbox, err) && dcbox.size() == n_ev);
    if (ggml_backend_cuda_halo_device() < 0) {
        TEST_ASSERT(saved_dc.size() == n_ev);
        for (size_t i = 0; i < n_ev; ++i) {
            const auto * p = static_cast<const DcBoxChunkPlane128 *>(dcbox[i]);
            for (int j = 0; j < 8; ++j) TEST_ASSERT(p->pad[j] == 0);
            TEST_ASSERT(std::memcmp(dcbox[i], saved_dc[i].data(), saved_dc[i].size()) == 0);
        }
    }
    TEST_ASSERT(res.detach_tensors());
    ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(be);
}

TEST_CASE(KvSlotResidencyFixture, test_kvflash4_failed_drain_quarantine_and_scope_checks) {
    // 1. Failed-drain quarantine keeps residency poisoned and refuses buffer recycle/detach.
    ggml_backend_t be = ggml_backend_cuda_init(0); if (!be) SKIP("no CUDA/HIP device");
    constexpr int L = 1, HK = 2, D = 128, B = 16, ct = 64, n_blocks = 64, per_slot = 256;
    ggml_init_params ip{ggml_tensor_overhead() * 8 + 1024, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tk = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, n_blocks * B, HK);
    ggml_tensor * tv = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, n_blocks * B, HK);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be); TEST_ASSERT(buf != nullptr);
    ggml_backend_buffer_clear(buf, 0);
    std::vector<PagedKvTensor> planes;
    for (int h = 0; h < HK; ++h) planes.push_back({tk, (size_t)h * tk->nb[2], (size_t)B * tk->nb[1]});
    for (int h = 0; h < HK; ++h) planes.push_back({tv, (size_t)h * tv->nb[2], (size_t)B * tv->nb[1]});
    PagedKvPool pool(n_blocks, 2, B); BatchSlotManager sm(pool, 2048); sm.set_max_resident_tokens(per_slot);
    KvSlotResidency::Config cfg; cfg.per_slot_tokens = per_slot; cfg.chunk_tokens = ct; cfg.preamble_reserve_tokens = ct;
    cfg.tail_window_chunks = 1; cfg.force_halo_mapped = true; cfg.archive_format = KvSlotResidency::ArchiveFormat::DCBOX256;
    KvSlotResidency res(pool, be, planes, cfg); res.configure_k2(L, HK, D);
    std::string err;
    std::vector<int32_t> prompt(640, 3);
    auto ar = sm.admit(1, prompt, SamplerCfg{}); TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot; res.init_slot(s0, sm.slot(s0).handle, ct);
    for (int pos = 0; pos < 576; pos += ct) {
        TEST_ASSERT(res.ensure_capacity(s0, pos, ct, err) && sm.append_prefill(s0, ct).ok);
        res.on_tokens_written(s0, pos, pos + ct);
    }
    TEST_ASSERT(res.k2_ws_healthy());
    res.quarantine_external_failure();
    TEST_ASSERT(!res.k2_ws_healthy());
    res.clear(s0); sm.retire(s0);
    TEST_ASSERT(!res.k2_ws_healthy());
    TEST_ASSERT(!res.detach_tensors());
    bool poisoned = true;
    std::vector<ggml_tensor *> fk_vec{tk}, fv_vec{tv};
    std::vector<int32_t> rows{0};
    TEST_ASSERT(compute_with_halo(be, nullptr, &res, fk_vec, fv_vec, 2, rows, 0, 1, &poisoned) == GGML_STATUS_FAILED);
    ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(be);

    // 2. infer_halo_n_heads_and_layers rejects geometry-mismatched present layers instead of skipping them.
    ggml_init_params cip{ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(16, false) + 4096, nullptr, true};
    ggml_context * cctx = ggml_init(cip); TEST_ASSERT(cctx != nullptr);
    int k0_dum = 0, k1_dum = 0;
    ggml_tensor * k0 = ggml_new_tensor_3d(cctx, GGML_TYPE_Q8_0, 128, 16, 2); k0->data = &k0_dum;
    ggml_tensor * k1 = ggml_new_tensor_3d(cctx, GGML_TYPE_Q8_0, 128, 16, 2); k1->data = &k1_dum;
    ggml_tensor * k1_bad_kv = ggml_new_tensor_3d(cctx, GGML_TYPE_Q8_0, 128, 16, 4); k1_bad_kv->data = &k1_dum;
    ggml_tensor * q_ok = ggml_new_tensor_3d(cctx, GGML_TYPE_F32, 128, 8, 32);
    ggml_tensor * q_bad_rows = ggml_new_tensor_3d(cctx, GGML_TYPE_F32, 128, 4, 32);
    ggml_tensor * n0 = ggml_new_tensor_3d(cctx, GGML_TYPE_F32, 128, 8, 32); n0->op = GGML_OP_PAGED_ATTN; n0->src[0] = q_ok; n0->src[1] = k0;
    ggml_tensor * n1_ok = ggml_new_tensor_3d(cctx, GGML_TYPE_F32, 128, 8, 32); n1_ok->op = GGML_OP_PAGED_ATTN; n1_ok->src[0] = q_ok; n1_ok->src[1] = k1;
    ggml_tensor * n1_rows = ggml_new_tensor_3d(cctx, GGML_TYPE_F32, 128, 4, 32); n1_rows->op = GGML_OP_PAGED_ATTN; n1_rows->src[0] = q_bad_rows; n1_rows->src[1] = k1;
    ggml_tensor * n1_kv = ggml_new_tensor_3d(cctx, GGML_TYPE_F32, 128, 8, 32); n1_kv->op = GGML_OP_PAGED_ATTN; n1_kv->src[0] = q_ok; n1_kv->src[1] = k1_bad_kv;
    std::vector<ggml_tensor *> full_k{k0, k1};
    std::vector<uint8_t> present; int expected = 0;

    ggml_cgraph * g_prefix = ggml_new_graph_custom(cctx, 4, false);
    ggml_build_forward_expand(g_prefix, n0);
    TEST_ASSERT(infer_halo_n_heads_and_layers(g_prefix, full_k, 8, 2, present, expected) == 32);
    TEST_ASSERT(expected == 1 && present.size() == 2 && present[0] == 1 && present[1] == 0);

    ggml_cgraph * g_full = ggml_new_graph_custom(cctx, 4, false);
    ggml_build_forward_expand(g_full, n0);
    ggml_build_forward_expand(g_full, n1_ok);
    TEST_ASSERT(infer_halo_n_heads_and_layers(g_full, full_k, 8, 2, present, expected) == 32);
    TEST_ASSERT(expected == 2 && present[0] == 1 && present[1] == 1);

    ggml_cgraph * g_bad_rows = ggml_new_graph_custom(cctx, 4, false);
    ggml_build_forward_expand(g_bad_rows, n0);
    ggml_build_forward_expand(g_bad_rows, n1_rows);
    TEST_ASSERT(infer_halo_n_heads_and_layers(g_bad_rows, full_k, 8, 2, present, expected) == 0);

    ggml_cgraph * g_bad_kv = ggml_new_graph_custom(cctx, 4, false);
    ggml_build_forward_expand(g_bad_kv, n0);
    ggml_build_forward_expand(g_bad_kv, n1_kv);
    TEST_ASSERT(infer_halo_n_heads_and_layers(g_bad_kv, full_k, 8, 2, present, expected) == 0);
    ggml_free(cctx);
}

TEST_CASE(KvSlotResidencyFixture, test_kvflash4_shared_prefix_chunk_dedup) {
    uint8_t raw_a = 1, raw_b = 2, raw_c = 3, raw_d = 4;
    uint8_t dc_a = 11, dc_b = 12, dc_c = 13, dc_d = 14;
    // Two cold slots share prefix chunks (a, b) and diverge on (c vs d).
    std::vector<int> cold_slots = {0, 1};
    std::vector<std::pair<int32_t, int32_t>> ranges = {{0, 3}, {3, 3}};
    std::vector<const uint8_t *> all_raw = {&raw_a, &raw_b, &raw_c, &raw_a, &raw_b, &raw_d};
    std::vector<const void *> all_dc = {&dc_a, &dc_b, &dc_c, &dc_a, &dc_b, &dc_d};
    std::vector<const uint8_t *> out_raw;
    std::vector<const void *> out_dc;
    std::vector<int32_t> slot_chunk_ids;
    halo_dedup_slot_chunks(cold_slots, ranges, all_raw, all_dc, out_raw, out_dc, slot_chunk_ids);
    TEST_ASSERT(out_raw.size() == 4 && out_dc.size() == 4);
    TEST_ASSERT(slot_chunk_ids.size() == 6);
    TEST_ASSERT(out_raw.size() < slot_chunk_ids.size());
    for (int j = 0; j < 6; ++j) {
        const int32_t uid = slot_chunk_ids[(size_t)j];
        TEST_ASSERT(uid >= 0 && uid < (int32_t)out_raw.size());
        TEST_ASSERT(out_raw[(size_t)uid] == all_raw[(size_t)j]);
        TEST_ASSERT(out_dc[(size_t)uid] == all_dc[(size_t)j]);
    }
    TEST_ASSERT(slot_chunk_ids[0] == slot_chunk_ids[3]);
    TEST_ASSERT(slot_chunk_ids[1] == slot_chunk_ids[4]);
    TEST_ASSERT(slot_chunk_ids[2] != slot_chunk_ids[5]);

    // Zero sharing keeps identity layout with empty slot_chunk_ids.
    std::vector<const uint8_t *> dis_raw = {&raw_a, &raw_b, &raw_c, &raw_d};
    std::vector<const void *> dis_dc = {&dc_a, &dc_b, &dc_c, &dc_d};
    std::vector<std::pair<int32_t, int32_t>> dis_ranges = {{0, 2}, {2, 2}};
    halo_dedup_slot_chunks(cold_slots, dis_ranges, dis_raw, dis_dc, out_raw, out_dc, slot_chunk_ids);
    TEST_ASSERT(out_raw.size() == 4 && out_dc.size() == 4 && slot_chunk_ids.empty());
    // Same non-null raw pointer with distinct DC-Box pointer collapses (restore_snapshot case).
    std::vector<const uint8_t *> same_raw = {&raw_a, &raw_a};
    std::vector<const void *> diff_dc = {&dc_a, &dc_b};
    std::vector<std::pair<int32_t, int32_t>> s_ranges = {{0, 1}, {1, 1}};
    halo_dedup_slot_chunks(cold_slots, s_ranges, same_raw, diff_dc, out_raw, out_dc, slot_chunk_ids);
    TEST_ASSERT(out_raw.size() == 1 && out_dc.size() == 1 &&
                slot_chunk_ids.size() == 2 && slot_chunk_ids[0] == 0 && slot_chunk_ids[1] == 0);
    // Null raw pointers with distinct DC-Box pointers must NOT collapse.
    std::vector<const uint8_t *> null_raw = {nullptr, nullptr};
    halo_dedup_slot_chunks(cold_slots, s_ranges, null_raw, diff_dc, out_raw, out_dc, slot_chunk_ids);
    TEST_ASSERT(out_raw.size() == 2 && slot_chunk_ids.empty());
    // Single cold slot skips dedup and swaps cleanly.
    std::vector<const uint8_t *> one_raw = {&raw_a, &raw_b};
    std::vector<const void *> one_dc = {&dc_a, &dc_b};
    halo_dedup_slot_chunks({0}, {{0, 2}}, one_raw, one_dc, out_raw, out_dc, slot_chunk_ids);
    TEST_ASSERT(out_raw.size() == 2 && slot_chunk_ids.empty());
}
#endif

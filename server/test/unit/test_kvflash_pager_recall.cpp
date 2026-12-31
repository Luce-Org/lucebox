// Pager pieces the serial recall path leans on (CPU ggml backend, no GPU): the recency reselect that
// resets the pool before the scoring pass, and the decode mask bound that hides rows above the position.

#include "CppUnitTestFramework.hpp"
#include "scoped_env.h"

#include "kvflash_pager.h"
#include "nemochonk/nemochonk_cache.h"
#include "nemochonk/nemochonk_graph.h"
#include "qwen4exp/qwen4exp_recall.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
#include "ggml-cuda.h"
#endif

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace luce::common;

namespace {
using luce_test::ScopedEnvVar;
struct KvflashPagerRecallFixture {};
constexpr int kChunk = 64, kPool = 512;   // 8 blocks; sink 1 + tail window 4 + 2 spare = 7

struct Harness {
    ggml_context * ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<ggml_tensor *> k, v;
    Harness() {
        backend = ggml_backend_cpu_init();
        ggml_init_params ip{};
        ip.mem_size = 16 * ggml_tensor_overhead();
        ip.no_alloc = true;
        ctx = ggml_init(ip);
        for (int l = 0; l < 2; l++) {
            k.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 4, kPool, 2));
            v.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 4, kPool, 2));
        }
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    }
    ~Harness() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
        if (backend) ggml_backend_free(backend);
    }
};
KvFlashConfig cfg() {
    KvFlashConfig c;
    c.pool_tokens = kPool; c.chunk_tokens = kChunk; c.sink_chunks = 1; c.tail_window_chunks = 4;
    return c;
}
void must(bool ok) { if (!ok) throw std::runtime_error("pager recall helper precondition failed"); }
std::vector<bool> resident_set(const KvFlashPager & p, int n) {
    std::vector<bool> v;
    for (int c = 0; c < n; c++) v.push_back(p.is_resident(c));
    return v;
}
// The previous request: 14 chunks, a hook-picked old chunk (2) recalled, the hook gone.
void leave_stale_pick(KvFlashPager & p) {
    must(p.alloc_span(0, 14 * kChunk));
    p.score_hook = [](int c) { return c == 2 ? 100.0f : (float)c; };
    p.reselect(0);
    p.score_hook = nullptr;
}
}  // namespace

// truncate(C) with C not fitting keeps every current resident, so the previous request's recalled
// chunks stay resident into the next request's scoring pass. reselect_recent() restores the pool a
// pager that only ever saw C tokens under plain LRU holds.
TEST_CASE(KvflashPagerRecallFixture, recent_pool_after_truncate_equals_a_fresh_lru_pager) {
    const int C = 10 * kChunk;   // 10 chunks > 8 blocks
    Harness F;
    KvFlashPager fresh;
    fresh.set_pinned_host_backing(false);  // CPU tensors: pageable staging, no cudaMallocHost (stub-driver CI)
    REQUIRE(fresh.attach(cfg(), F.k, F.v));
    REQUIRE(fresh.alloc_span(0, C));
    const std::vector<bool> want = resident_set(fresh, 10);

    Harness A;
    KvFlashPager stale;
    stale.set_pinned_host_backing(false);  // CPU tensors: pageable staging, no cudaMallocHost (stub-driver CI)
    REQUIRE(stale.attach(cfg(), A.k, A.v));
    leave_stale_pick(stale);
    stale.truncate(C);
    CHECK(stale.is_resident(2));                       // without the recency step the stale pick survives
    CHECK(resident_set(stale, 10) != want);
    CHECK(stale.reselect_recent() > 0);
    CHECK(!stale.score_hook);                          // no hook is left behind: later evictions are plain LRU
    CHECK(resident_set(stale, 10) == want);
}

// A prefix that fits is fully resident: the recency step has nothing to do, so applying it on every
// pooled request changes no request.
TEST_CASE(KvflashPagerRecallFixture, reselect_recent_on_a_fitting_prefix_is_a_noop) {
    Harness A;
    KvFlashPager p;
    p.set_pinned_host_backing(false);  // CPU tensors: pageable staging, no cudaMallocHost (stub-driver CI)
    REQUIRE(p.attach(cfg(), A.k, A.v));
    leave_stale_pick(p);
    p.truncate(6 * kChunk);                            // 6 chunks <= 8 blocks
    const std::vector<bool> before = resident_set(p, 6);
    CHECK(p.reselect_recent() == 0);
    CHECK(resident_set(p, 6) == before);
    CHECK(!p.score_hook);
}

// AR decode builds its attention mask from fill_slot_mask. Without a position bound it exposes every
// row of a resident chunk, including rows above cur_pos that hold a previous turn's tokens.
TEST_CASE(KvflashPagerRecallFixture, slot_mask_hides_rows_above_the_decode_position) {
    Harness A;
    KvFlashPager p;
    p.set_pinned_host_backing(false);  // CPU tensors: pageable staging, no cudaMallocHost (stub-driver CI)
    REQUIRE(p.attach(cfg(), A.k, A.v));
    REQUIRE(p.alloc_span(0, 3 * kChunk));              // chunks 0..2 resident
    const int cur_pos = 2 * kChunk + 10;               // inside the tail chunk
    std::vector<uint16_t> open((size_t)p.arena_tokens()), cut((size_t)p.arena_tokens());
    p.fill_slot_mask(open.data());
    const int tail_row = p.block_of(2) * kChunk;
    CHECK(open[(size_t)tail_row + 40] == 0);           // unbounded: the row above cur_pos is attendable (the defect)
    p.fill_slot_mask(cut.data(), cur_pos + 1);         // a decode step at cur_pos attends rows <= cur_pos
    for (int i = 0; i < kChunk; i++) {
        const bool visible = 2 * kChunk + i <= cur_pos;
        CHECK(cut[(size_t)tail_row + i] == (visible ? 0 : 0xFC00));
    }
    CHECK(cut[(size_t)p.block_of(0) * kChunk + 5] == 0);   // older chunks stay visible
    CHECK(cut[(size_t)p.block_of(1) * kChunk + 63] == 0);
}

// The exact scorer keeps evicted keys on the device per chunk version (kvflash_gpu_mass.h): a version must change
// whenever the chunk's rows may have, and never because the chunk moved between the pool and the host.
TEST_CASE(KvflashPagerRecallFixture, chunk_version_changes_only_when_its_rows_are_written) {
    Harness h;
    KvFlashPager p;
    p.set_pinned_host_backing(false);  // CPU tensors: pageable staging, no cudaMallocHost (stub-driver CI)
    REQUIRE(p.attach(cfg(), h.k, h.v));
    must(p.alloc_span(0, 14 * kChunk));
    const uint64_t v2 = p.chunk_version(2), v3 = p.chunk_version(3);
    CHECK(v2 != 0u);
    CHECK(v2 != v3);
    CHECK(p.chunk_version(99) == 0u);
    REQUIRE(!p.is_resident(2));
    must(p.page_in(2));
    CHECK(p.chunk_version(2) == v2);
    must(p.page_out(2));
    p.reselect_recent();
    CHECK(p.chunk_version(2) == v2);
    p.truncate(3 * kChunk + 5);                 // chunk 3 keeps 5 rows, the rest is zeroed
    CHECK(p.chunk_version(2) == v2);
    const uint64_t v3cut = p.chunk_version(3);
    CHECK(v3cut != v3);
    must(p.alloc_span(3 * kChunk + 5, kChunk)); // the turn is prefilled again
    CHECK(p.chunk_version(3) != v3cut);
    CHECK(p.chunk_version(2) == v2);
    p.reset();
    must(p.alloc_span(0, 3 * kChunk));
    CHECK(p.chunk_version(2) != 0u);
    CHECK(p.chunk_version(2) != v2);
}

TEST_CASE(KvflashPagerRecallFixture, ds4_indexer_mask_pool_cpu_and_cuda_parity) {
    constexpr int pool_pad = 16;
    constexpr int n_tokens = 3;
    constexpr int top_k = 4;
    constexpr int map_len = 24;
    std::vector<float> base((size_t)pool_pad * n_tokens, -INFINITY);
    for (int t = 0; t < n_tokens; ++t) {
        for (int p = 0; p < pool_pad; ++p) {
            if ((p + t) % 3 != 0) base[(size_t)t * pool_pad + p] = 0.0f;
        }
    }
    // Logical indices: some map to physical rows, some evicted (-1), plus out-of-range/sentinel (-1, 99).
    std::vector<int32_t> slot_map(map_len, -1);
    slot_map[2] = 5;
    slot_map[7] = 1;
    slot_map[11] = 14;
    slot_map[20] = 3;
    std::vector<int32_t> selected = {
        2, 3, -1, 7,      // token 0: 2->5, 3 evicted, -1 sentinel, 7->1
        11, 99, 20, 2,    // token 1: 11->14, 99 OOB, 20->3, 2->5
        7, 11, 5, -1,     // token 2: 7->1, 11->14, 5 evicted, -1 sentinel
    };
    std::vector<float> expected((size_t)pool_pad * n_tokens, -1.0e30f);
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const int comp = selected[(size_t)t * top_k + k];
            if (comp < 0 || comp >= map_len) continue;
            const int phys = slot_map[(size_t)comp];
            if (phys < 0 || phys >= pool_pad) continue;
            expected[(size_t)t * pool_pad + phys] = base[(size_t)t * pool_pad + phys];
        }
    }

    auto run_on = [&](ggml_backend_t be) {
        ggml_init_params ip{16 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096, nullptr, true};
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t_base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, pool_pad, n_tokens);
        ggml_tensor * t_sel  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
        ggml_tensor * t_map  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, map_len);
        ggml_tensor * t_out  = ggml_ds4_indexer_mask_pool(ctx, t_base, t_sel, t_map);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        REQUIRE(buf != nullptr);
        ggml_backend_tensor_set(t_base, base.data(), 0, base.size() * sizeof(float));
        ggml_backend_tensor_set(t_sel, selected.data(), 0, selected.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_map, slot_map.data(), 0, slot_map.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, t_out);
        CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> got(expected.size());
        ggml_backend_tensor_get(t_out, got.data(), 0, got.size() * sizeof(float));
        for (size_t i = 0; i < expected.size(); ++i) {
            if (std::isinf(expected[i])) CHECK(std::isinf(got[i]) && got[i] < 0);
            else CHECK(got[i] == expected[i]);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    run_on(cpu);
    ggml_backend_free(cpu);

#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    if (cuda) {
        run_on(cuda);
        ggml_backend_free(cuda);
    }
#endif
}

TEST_CASE(KvflashPagerRecallFixture, nemochonk_effective_pool_and_mid_decode_init) {
    ScopedEnvVar clear_max_pool("LUCE_KVFLASH_MAX_POOL", nullptr);
    ScopedEnvVar clear_policy("LUCE_KVFLASH_POLICY", nullptr);

    CHECK(nemochonk_effective_kvflash_pool(131072, 0) == 0);
    CHECK(nemochonk_effective_kvflash_pool(131072, -1) == 16384);
    CHECK(nemochonk_effective_kvflash_pool(16384, 512) == 2048);
    CHECK(nemochonk_effective_kvflash_pool(2048, 2048) == 0);
    CHECK(nemochonk_effective_kvflash_pool(16384, 16384) == 0);

    CHECK(muse_effective_kvflash_pool(131072, 0) == 0);
    CHECK(muse_effective_kvflash_pool(131072, -1) == 16384);
    CHECK(muse_effective_kvflash_pool(16384, 100) == 512);
    CHECK(muse_effective_kvflash_pool(16384, 1025) == 1280);
    CHECK(muse_effective_kvflash_pool(16384, 16384) == 0);

    // Finding #4 & #5: VRAM-aware auto sizing on both Muse Glimmer and NemoChonk.
    {
        KvFlashAutoBudget tight;
        tight.free_bytes = 8LL * 1024;
        tight.reserve_bytes = 0;
        tight.bytes_per_token = 1;
        CHECK(muse_effective_kvflash_pool(131072, -1, tight) == 4096);
        CHECK(nemochonk_effective_kvflash_pool(131072, -1, tight) == 8192);
        tight.free_bytes = 512;
        CHECK(nemochonk_effective_kvflash_pool(131072, -1, tight) == 2048);
    }

    {
        ScopedEnvVar set_cap("LUCE_KVFLASH_MAX_POOL", "8192");
        CHECK(nemochonk_effective_kvflash_pool(131072, -1) == 8192);
        CHECK(muse_effective_kvflash_pool(131072, -1) == 8192);
    }

    // Initialize recall boundary for a prompt that initially fits the pool.
    ggml_init_params ip{ggml_tensor_overhead() * 8 + 4096, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    REQUIRE(ctx != nullptr);
    ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 64, 512, 1);
    ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 64, 512, 1);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    REQUIRE(buf != nullptr);

    NemochonkCache cache;
    cache.n_attn = 1;
    cache.pool_tokens = 512;
    cache.kvflash = std::make_unique<KvFlashPager>();
    KvFlashConfig pcfg;
    pcfg.chunk_tokens = 64;
    pcfg.pool_tokens = 512;
    pcfg.sink_chunks = 1;
    pcfg.tail_window_chunks = 2;
    REQUIRE(cache.kvflash->attach(pcfg, {k}, {v}));

    nemochonk_init_recall_state(cache, /*prompt_len=*/448);
    CHECK(cache.recall_prompt_chunks == 7);
    CHECK(cache.recall_live_scores.size() == 7);
    CHECK(cache.kvflash->score_hook != nullptr);
    CHECK(cache.kvflash->decode_start() == 448);

    // LRU policy disables recall hook but still protects prompt decode_start.
    cache.kvflash->reset();
    cache.recall_live_scores.clear();
    cache.recall_prompt_chunks = 0;
    {
        ScopedEnvVar set_lru("LUCE_KVFLASH_POLICY", "lru");
        CHECK(!nemochonk_kvflash_recall_enabled(cache));
        nemochonk_init_recall_state(cache, /*prompt_len=*/384);
        CHECK(cache.kvflash->score_hook == nullptr);
        CHECK(cache.kvflash->decode_start() == 384);
    }

    cache.kvflash.reset();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

TEST_CASE(KvflashPagerRecallFixture, nemochonk_spec_boundary_prompt_protection_and_sizing) {
    ScopedEnvVar clear_policy("LUCE_KVFLASH_POLICY", nullptr);

    // Finding #4: prefill chunk sizing honors physical pool width.
    CHECK(nemochonk_prefill_chunk_for_pos(0, 1024, 131072, 131072, 0) == 1024);
    CHECK(nemochonk_prefill_chunk_for_pos(0, 1024, 131072, 131072, 65536) < 1024);

    // Findings #1, #3, #4, #7, #11 on a 2048-token pager (32 blocks of 64).
    constexpr int pool_tok = 2048;
    ggml_init_params ip{ggml_tensor_overhead() * 8 + 4096, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    REQUIRE(ctx != nullptr);
    ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 16, pool_tok, 1);
    ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 16, pool_tok, 1);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    REQUIRE(buf != nullptr);

    NemochonkCache cache;
    cache.n_attn = 1;
    cache.pool_tokens = pool_tok;
    cache.kvflash = std::make_unique<KvFlashPager>();
    KvFlashConfig pcfg;
    pcfg.chunk_tokens = 64;
    pcfg.pool_tokens = pool_tok;
    pcfg.sink_chunks = 1;
    pcfg.tail_window_chunks = 4;
    REQUIRE(cache.kvflash->attach(pcfg, {k}, {v}));

    // With plenty of free blocks, clamp keeps full draft depth.
    REQUIRE(cache.kvflash->alloc_span(0, 64));
    CHECK(cache.kvflash->resident_row_extent() > 0);
    CHECK(cache.kvflash->resident_row_extent() <= pool_tok);
    CHECK(nemochonk_clamp_mtp_k(cache, 63, 3) == 3);

    // Fill the entire 2048-token pool so free_block_count() == 0.
    REQUIRE(cache.kvflash->alloc_span(64, pool_tok - 64));
    CHECK(cache.kvflash->free_block_count() == 0);
    CHECK(cache.kvflash->resident_row_extent() == pool_tok);
    CHECK(nemochonk_clamp_mtp_k(cache, 2045, 3) == 2);
    CHECK(nemochonk_clamp_mtp_k(cache, 2046, 3) == 1);
    CHECK(nemochonk_clamp_mtp_k(cache, 2047, 3) == 0);
    CHECK(nemochonk_clamp_mtp_k(cache, 2048, 3) == 3);

    // Finding #11: exact 1-in-16 probe cadence (accum 0..14 false, 15 true).
    cache.cur_pos = pool_tok + 1;
    for (int a = 0; a < 15; ++a) {
        cache.decode_recall_accum = a;
        CHECK(!nemochonk_should_decode_recall_probe(cache));
    }
    cache.decode_recall_accum = 15;
    CHECK(nemochonk_should_decode_recall_probe(cache));

    // Finding #3: long generation after decode_start evicts old generated chunks first.
    cache.kvflash->reset();
    nemochonk_init_recall_state(cache, /*prompt_len=*/512);  // chunks 0..7 are prompt
    CHECK(cache.kvflash->decode_start() == 512);
    REQUIRE(cache.kvflash->alloc_span(0, 2048));   // chunks 8..31 generated (24 > half pool)
    const auto victims = cache.kvflash->lru_victims(1);
    REQUIRE(victims.size() == 1);
    CHECK(victims[0] == 8);  // oldest generated chunk, not prompt chunk 1

    // Finding #7: invisible top-k padding votes are filtered by per-query visible count.
    cache.kvflash->reset();
    REQUIRE(cache.kvflash->alloc_span(0, 512));
    // prompt_len=512, n_queries=2, top_k=2:
    //   query 0 (pos 510, visible=511): picks invisible key 511 and valid key 128 (chunk 2)
    //   query 1 (pos 511, visible=512): picks valid key 128 (chunk 2) and valid key 129 (chunk 2)
    std::vector<int32_t> topk = {
        511, 128,   // query 0: 511 must be dropped
        128, 129,   // query 1: both in chunk 2
    };
    (void)nemochonk_dsa_recall_prompt(cache, topk, /*n_queries=*/2, /*top_k=*/2, /*prompt_len=*/512);
    REQUIRE(cache.recall_live_scores.size() == 8);
    // Chunk 7 (contains key 511) must have zero vote (only tie-break < 1e-3).
    CHECK(cache.recall_live_scores[7] < 1e-3f);
    // Chunk 2 must have strong positive score (0.5 * (max=2 + mean=1.5) = 1.75).
    CHECK(cache.recall_live_scores[2] > 1.7f);

    cache.kvflash.reset();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

TEST_CASE(KvflashPagerRecallFixture, nemochonk_dsa_recall_votes_and_mid_decode_picks) {
    // NemoChonk geometry: L=10 attn layers, bpc=64 tokens/chunk, top_k=2048.
    constexpr int L = 10, n_chunks = 8, bpc = 64, top_k = 4;
    // Chunk 3 receives hits across all 10 layers on query 0; chunk 5 receives 1 hit.
    std::vector<int32_t> ids((size_t)L * 2 * top_k, -1);
    for (int l = 0; l < L; ++l) {
        ids[((size_t)l * 2 + 0) * top_k + 0] = 3 * bpc + (l % bpc);
        ids[((size_t)l * 2 + 1) * top_k + 0] = 3 * bpc + ((l + 1) % bpc);
        if (l < 4) ids[((size_t)l * 2 + 0) * top_k + 1] = 5 * bpc + l;
    }
    const auto votes = q4_recall_chunk_votes(ids, L, 2, top_k, bpc, n_chunks, nullptr, true);
    REQUIRE(votes.size() == (size_t)n_chunks);
    CHECK(votes[3] == 10.0f);
    CHECK(votes[5] == 3.0f);  // 0.5 * (max=4 + mean=2)

    std::vector<float> live = q4_recall_chunk_scores(votes);
    // Mid-decode probe: chunk 6 jumps to 40 votes while chunk 2 is evictable low score.
    std::vector<float> fresh(n_chunks, 0.0f);
    fresh[6] = 40.0f;
    const auto picks = q4_mid_decode_picks(
        live, fresh, /*prompt_chunks=*/n_chunks, /*sink_chunks=*/1,
        /*max_page_ins=*/8, /*decay=*/0.85f, /*min_votes=*/32.0f,
        [](int c) { return c == 0 || c == 2 || c == 7; },
        [](int c) { return c == 2; });
    REQUIRE(picks.size() == 1);
    CHECK(picks[0] == 6);
}

TEST_CASE(KvflashPagerRecallFixture, pass3_host_budget_recall_boundary_snapshot_and_sizing) {
    ScopedEnvVar clear_policy("LUCE_KVFLASH_POLICY", nullptr);

    // Finding #6: recall capture accounts for 10x2048 top-k outputs + extra masks.
    constexpr int64_t kDetBudget = (int64_t) (96ULL << 20);
    CHECK(nemochonk_prefill_chunk_for_pos(2048, 1024, 16384, 16384, 2048, 0, kDetBudget) == 1024);
    const int recall_chunk =
        nemochonk_prefill_chunk_for_pos(2048, 1024, 16384, 16384, 2048, 10 * 2048 * 4, kDetBudget);
    CHECK(recall_chunk < 1024);
    CHECK(recall_chunk >= 1);

    // Finding #1: shared KvFlashHostBudget across two pagers + deserialize rollback.
    constexpr int pool_tok = 512;
    ggml_init_params ip{ggml_tensor_overhead() * 16 + 4096, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    REQUIRE(ctx != nullptr);
    ggml_tensor * k0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 16, pool_tok, 1);
    ggml_tensor * v0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 16, pool_tok, 1);
    ggml_tensor * k1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 16, pool_tok, 1);
    ggml_tensor * v1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 16, pool_tok, 1);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    REQUIRE(buf != nullptr);

    KvFlashConfig pcfg;
    pcfg.chunk_tokens = 64;
    pcfg.pool_tokens = pool_tok;
    pcfg.sink_chunks = 1;
    pcfg.tail_window_chunks = 4;

    KvFlashPager p0, p1;
    p0.set_pinned_host_backing(false);
    p1.set_pinned_host_backing(false);
    REQUIRE(p0.attach(pcfg, {k0}, {v0}));
    REQUIRE(p1.attach(pcfg, {k1}, {v1}));
    auto budget = std::make_shared<KvFlashHostBudget>();
    budget->max_bytes = 2 * p0.chunk_bytes();
    p0.set_host_budget(budget);
    p1.set_host_budget(budget);

    // 1st eviction on p0 (uses 1 chunk), 1st eviction on p1 (uses 2nd chunk).
    REQUIRE(p0.alloc_span(0, pool_tok));
    REQUIRE(p0.alloc_span(pool_tok, 64));
    CHECK(budget->used_bytes.load() == p0.chunk_bytes());
    REQUIRE(p1.alloc_span(0, pool_tok));
    REQUIRE(p1.alloc_span(pool_tok, 64));
    CHECK(budget->used_bytes.load() == 2 * p0.chunk_bytes());
    // 3rd eviction across shared budget fails cleanly.
    CHECK(!p1.alloc_span(pool_tok + 64, 64));
    // Resetting p0 frees 1 chunk so p1 can evict once more.
    p0.reset();
    CHECK(budget->used_bytes.load() == p0.chunk_bytes());
    REQUIRE(p1.alloc_span(pool_tok + 64, 64));
    CHECK(budget->used_bytes.load() == 2 * p0.chunk_bytes());

    // Finding #11: serialized_bytes_estimate covers actual serialize(nc).size() for partial chunks.
    const auto blob = p1.serialize(2);  // tokens = 65 -> nc = 2
    CHECK(p1.serialized_bytes_estimate(2) >= blob.size());
    // Deserialize of a 2-chunk blob into p0 fails cleanly when only 0 chunks remain in budget.
    CHECK(!p0.deserialize(blob.data(), blob.size(), 2));
    CHECK(budget->used_bytes.load() == 2 * p0.chunk_bytes());
    p1.reset();
    CHECK(budget->used_bytes.load() == 0);

    // Finding #3: MTP clamp prevents crossing the 1-in-16 recall probe row.
    NemochonkCache cache;
    cache.n_layer = 1;
    cache.n_attn = 1;
    cache.n_recr = 0;
    cache.n_vocab = 0;
    cache.max_ctx = 4096;
    cache.pool_tokens = 2048;
    cache.ctx = ctx;
    cache.buf = buf;
    cache.backend = cpu;
    cache.k.assign(1, k0);
    cache.v.assign(1, v0);
    cache.state.assign(1, nullptr);
    cache.conv.assign(1, nullptr);
    // Use separate ctx for indexer_k since buf already allocated ctx tensors.
    ggml_init_params ip2{ggml_tensor_overhead() * 4 + 1024, nullptr, true};
    ggml_context * ctx2 = ggml_init(ip2);
    REQUIRE(ctx2 != nullptr);
    cache.indexer_k.assign(1, ggml_new_tensor_2d(ctx2, GGML_TYPE_F16, 16, pool_tok));
    ggml_backend_buffer_t buf2 = ggml_backend_alloc_ctx_tensors(ctx2, cpu);
    REQUIRE(buf2 != nullptr);

    cache.kvflash = std::make_unique<KvFlashPager>();
    cache.kvflash->set_pinned_host_backing(false);
    REQUIRE(cache.kvflash->attach(pcfg, {k0}, {v0}));
    REQUIRE(cache.kvflash->alloc_span(0, 64));
    cache.decode_recall_accum = 12;
    CHECK(nemochonk_clamp_mtp_k(cache, 2050, 3) == 2);
    cache.decode_recall_accum = 13;
    CHECK(nemochonk_clamp_mtp_k(cache, 2050, 3) == 1);
    cache.decode_recall_accum = 14;
    CHECK(nemochonk_clamp_mtp_k(cache, 2050, 3) == 0);

    // Finding #7: exact snapshot save/restore preserves NemoChonk recall_live_scores.
    cache.kvflash->reset();
    REQUIRE(cache.kvflash->alloc_span(0, 512));
    std::vector<int32_t> topk = { 128, 129, 128, 129 };
    (void)nemochonk_dsa_recall_prompt(cache, topk, /*n_queries=*/2, /*top_k=*/2, /*prompt_len=*/512);
    REQUIRE(cache.recall_live_scores.size() == 8);
    CHECK(cache.recall_live_scores[2] > 1.5f);
    cache.cur_pos = 512;
    NemochonkSnapshot snap;
    REQUIRE(save_nemochonk_snapshot(cache, cpu, snap, nullptr, 0, 1));
    cache.recall_live_scores.clear();
    cache.recall_prompt_chunks = 0;
    REQUIRE(restore_nemochonk_snapshot(snap, cache));
    REQUIRE(cache.recall_live_scores.size() == 8);
    CHECK(cache.recall_prompt_chunks == 8);
    CHECK(cache.recall_live_scores[2] > 1.5f);
    free_nemochonk_snapshot(snap);

    // Pass 4 #6: tail truncate + re-alloc preserves recall scores in serialized snapshots.
    cache.recall_live_scores[6] = 4.25f;
    cache.kvflash->set_chunk_score(6, 4.25f);
    cache.kvflash->truncate(384, /*refill=*/false);
    REQUIRE(cache.kvflash->alloc_span(384, 128));
    cache.cur_pos = 512;
    NemochonkSnapshot tail_snap;
    REQUIRE(save_nemochonk_snapshot(cache, cpu, tail_snap, nullptr, 0, 1));
    cache.recall_live_scores.clear();
    cache.recall_prompt_chunks = 0;
    REQUIRE(restore_nemochonk_snapshot(tail_snap, cache));
    REQUIRE(cache.recall_live_scores.size() == 8);
    CHECK(cache.recall_live_scores[2] > 1.5f);
    CHECK(cache.recall_live_scores[6] > 4.0f);
    free_nemochonk_snapshot(tail_snap);

    // Pass 4 #3 & #4: Muse physical pool limit + exhausted-vs-unknown VRAM sizing.
    KvFlashAutoBudget ample_capped;
    ample_capped.free_bytes = (int64_t) (64ULL << 30);
    ample_capped.reserve_bytes = (int64_t) (4ULL << 30);
    ample_capped.bytes_per_token = 128 * 1024;
    ample_capped.max_pool_tokens = 2048;
    CHECK(muse_effective_kvflash_pool(8192, -1, ample_capped) == 2048);
    ample_capped.max_pool_tokens = 8000;
    CHECK(muse_effective_kvflash_pool(8192, -1, ample_capped) == 8000);
    ample_capped.max_pool_tokens = 8192;
    CHECK(muse_effective_kvflash_pool(8192, -1, ample_capped) == 0);

    // Pass 5 #4: exhausted host budget yields 0 recalled page-ins (no phantom replay).
    cache.kvflash->reset();
    REQUIRE(cache.kvflash->alloc_span(0, 512));
    REQUIRE(cache.kvflash->alloc_span(512, 64));  // evicts one chunk to host; 9 chunks total > 8 blocks
    auto zero_budget = std::make_shared<KvFlashHostBudget>();
    zero_budget->max_bytes = 1;  // smaller than one chunk -> every new page_out_ fails
    cache.kvflash->set_host_budget(zero_budget);
    // Vote strongly for chunk 1 (likely evicted) so reselect attempts page_out_ + page_in.
    std::vector<int32_t> topk_ev = { 64, 65, 64, 65 };
    CHECK(nemochonk_dsa_recall_prompt(cache, topk_ev, /*n_queries=*/2, /*top_k=*/2, /*prompt_len=*/576) == 0);
    cache.kvflash->set_host_budget(nullptr);

    // Pass 6 #3: restoring an all-resident exact snapshot charges 0 bytes to shared host budget.
    {
        auto b_full = std::make_shared<KvFlashHostBudget>();
        b_full->max_bytes = p0.chunk_bytes();
        p0.reset();
        p0.set_host_budget(b_full);
        REQUIRE(p0.alloc_span(0, 256));  // 4 resident chunks, 0 evicted
        const auto res_blob = p0.serialize(4);
        REQUIRE(!res_blob.empty());
        p1.reset();
        p1.set_host_budget(b_full);
        REQUIRE(p1.alloc_span(0, pool_tok));
        REQUIRE(p1.alloc_span(pool_tok, 64));  // consumes the sole budgeted chunk
        CHECK(b_full->used_bytes.load() == b_full->max_bytes);
        REQUIRE(p0.deserialize(res_blob.data(), res_blob.size(), 4));
        CHECK(b_full->used_bytes.load() == b_full->max_bytes);
        p0.set_host_budget(nullptr);
        p1.set_host_budget(nullptr);
        p0.reset();
        p1.reset();
    }

    // Pass 7 #5: COW snapshots share host chunks under a single KvFlashHostBudget
    // and nemochonk_restore_kvflash_scores restores finite scores after import.
    {
        auto b_cow = std::make_shared<KvFlashHostBudget>();
        b_cow->max_bytes = 9 * p0.chunk_bytes();
        p0.reset();
        p1.reset();
        p0.set_host_budget(b_cow);
        p1.set_host_budget(b_cow);
        REQUIRE(p0.alloc_span(0, pool_tok + 64));  // 9 chunks (8 resident, 1 evicted)
        p0.set_chunk_score(2, 3.75f);
        const KvFlashCowSnapshot cow = p0.export_cow_snapshot(9);
        REQUIRE(cow.valid());
        REQUIRE(cow.chunks.size() == 9);
        CHECK(cow.host_bytes() == (size_t)(9 * p0.chunk_bytes()));
        CHECK(b_cow->used_bytes.load() == b_cow->max_bytes);
        CHECK(p1.import_cow_snapshot(cow));
        CHECK(b_cow->used_bytes.load() == b_cow->max_bytes);  // zero duplicate host bytes
        cache.kvflash->set_host_budget(b_cow);
        REQUIRE(cache.kvflash->import_cow_snapshot(cow));
        CHECK(b_cow->used_bytes.load() == b_cow->max_bytes);
        cache.recall_live_scores.clear();
        cache.recall_prompt_chunks = 0;
        nemochonk_restore_kvflash_scores(cache, 9);
        REQUIRE(cache.recall_live_scores.size() == 9);
        CHECK(cache.recall_prompt_chunks == 9);
        CHECK(std::fabs(cache.recall_live_scores[2] - 3.75f) < 1e-5f);
        cache.kvflash->set_host_budget(nullptr);
        p0.set_host_budget(nullptr);
        p1.set_host_budget(nullptr);
        p0.reset();
        p1.reset();
    }

    // Pass 7 #7: overflow-safe 64-bit KVFlash pool rounding for INT_MAX inputs.
    {
        CHECK(kvflash_round_up_256(INT_MAX) == 2147483648LL);
        CHECK(nemochonk_effective_kvflash_pool(32768, INT_MAX) == 0);
        CHECK(muse_effective_kvflash_pool(32768, INT_MAX) == 0);
        ScopedEnvVar env_max_int("LUCE_KVFLASH", std::to_string(INT_MAX).c_str());
        CHECK(kvflash_pool_from_env(32768, pcfg) == 32768);
    }

    // Pass 8 #1: shared NemoChonk recall tail helper.
    {
        cache.max_ctx_pad = 8192;
        cache.indexer_top_k = 2048;
        CHECK(nemochonk_recall_tail_pos(cache, 0, cache.pool_tokens) == 0);
        const int total_long = cache.pool_tokens + 4096;
        const int tp = nemochonk_recall_tail_pos(cache, 0, total_long);
        CHECK(tp > cache.pool_tokens && tp < total_long && (tp % 64) == 0);
    }

    // Pass 8 #2: failed export_cow_snapshot preflights/preserves live eviction budget.
    {
        auto b_tight = std::make_shared<KvFlashHostBudget>();
        b_tight->max_bytes = p0.chunk_bytes();
        p0.reset();
        p0.set_host_budget(b_tight);
        REQUIRE(p0.alloc_span(0, 128));  // 2 resident chunks, 0 host bytes used
        CHECK(!p0.export_cow_snapshot(2, 0).valid());
        CHECK(b_tight->used_bytes.load() == 0);
        REQUIRE(p0.alloc_span(128, pool_tok - 128 + 64));  // live eviction still succeeds!
        CHECK(b_tight->used_bytes.load() == b_tight->max_bytes);

        auto b_res = std::make_shared<KvFlashHostBudget>();
        b_res->max_bytes = 3 * p0.chunk_bytes();
        p0.reset();
        p0.set_host_budget(b_res);
        REQUIRE(p0.alloc_span(0, 128));  // 2 chunks needed, only 1 chunk allowed with 2-chunk reserve
        CHECK(!p0.export_cow_snapshot(2, 2 * p0.chunk_bytes()).valid());
        CHECK(b_res->used_bytes.load() == 0);
        p0.set_host_budget(nullptr);
        p0.reset();
    }

    // Pass 8 #4: extending a restored prompt advances recall_prompt_chunks.
    {
        cache.kvflash->reset();
        REQUIRE(cache.kvflash->alloc_span(0, 256));
        cache.kvflash->set_chunk_score(1, 2.5f);
        nemochonk_restore_kvflash_scores(cache, 4);
        CHECK(cache.recall_prompt_chunks == 4);
        nemochonk_init_recall_state(cache, 512);
        CHECK(cache.recall_prompt_chunks == 8);
        CHECK(cache.recall_live_scores.size() == 8);
    }

    // Pass 8 #6: unique_host_bytes counts shared KvFlashHostChunks once.
    {
        auto b_uniq = std::make_shared<KvFlashHostBudget>();
        b_uniq->max_bytes = 9 * p0.chunk_bytes();
        p0.reset();
        p0.set_host_budget(b_uniq);
        REQUIRE(p0.alloc_span(0, pool_tok + 64));  // 9 chunks
        const KvFlashCowSnapshot snap_a = p0.export_cow_snapshot(9);
        const KvFlashCowSnapshot snap_b = p0.export_cow_snapshot(9);
        REQUIRE(snap_a.valid() && snap_b.valid());
        std::unordered_set<const KvFlashHostChunk *> seen;
        const size_t total_uniq =
            p0.unique_host_bytes(seen) +
            snap_a.unique_host_bytes(seen) +
            snap_b.unique_host_bytes(seen);
        CHECK(total_uniq == (size_t)(9 * p0.chunk_bytes()));
        p0.set_host_budget(nullptr);
        p0.reset();
    }

    // Pass 9 #1: explicit Muse pool respects physical ceiling before disabling KVFlash.
    {
        KvFlashAutoBudget b_ceil;
        b_ceil.max_pool_tokens = 2048;
        CHECK(muse_effective_kvflash_pool(8192, 8192, b_ceil) == 2048);
    }

    // Pass 9 #2: exclusive dirty chunk is NOT cloned during export_cow_snapshot rollback tracking.
    {
        auto b_excl = std::make_shared<KvFlashHostBudget>();
        b_excl->max_bytes = 4 * p0.chunk_bytes();
        p0.reset();
        p0.set_host_budget(b_excl);
        REQUIRE(p0.alloc_span(0, 150));  // 3 chunks (chunk 2 partial)
        {
            const KvFlashCowSnapshot s1 = p0.export_cow_snapshot(3, p0.chunk_bytes());
            REQUIRE(s1.valid());
            CHECK(b_excl->used_bytes.load() == (size_t)(3 * p0.chunk_bytes()));
        }  // s1 released -> all 3 host buffers now exclusively owned (use_count == 1)
        REQUIRE(p0.alloc_span(150, 1));  // marks chunk 2 dirty
        const KvFlashCowSnapshot s2 = p0.export_cow_snapshot(3, p0.chunk_bytes());
        REQUIRE(s2.valid());
        CHECK(b_excl->used_bytes.load() == (size_t)(3 * p0.chunk_bytes()));
        p0.set_host_budget(nullptr);
        p0.reset();
    }

    // Pass 6 #6: NemoChonk recall is disabled when max_ctx_pad <= indexer_top_k.
    cache.max_ctx_pad = 2048;
    cache.indexer_top_k = 2048;
    CHECK(!nemochonk_kvflash_recall_enabled(cache));
    cache.max_ctx_pad = 4096;
    CHECK(nemochonk_kvflash_recall_enabled(cache));

    KvFlashAutoBudget exhausted;
    exhausted.free_bytes = (int64_t) (24ULL << 30);
    exhausted.reserve_bytes = (int64_t) (30ULL << 30);
    exhausted.bytes_per_token = 64 * 1024;
    CHECK(nemochonk_effective_kvflash_pool(32768, -1, exhausted) == 2048);
    CHECK(muse_effective_kvflash_pool(32768, -1, exhausted) == 512);
    KvFlashAutoBudget unknown;
    unknown.free_bytes = 0;
    unknown.bytes_per_token = 64 * 1024;
    CHECK(nemochonk_effective_kvflash_pool(32768, -1, unknown) == kvflash_auto_speed_cap_tokens());

    // Pass 4 #7: Muse recall capacity uses pool size (not static preamble reserve).
    CHECK(muse_kvflash_recall_chunks(2304, 0) == 10);
    CHECK(muse_kvflash_recall_chunks(2560, 0) == 10);
    CHECK(muse_kvflash_recall_chunks(1536, 0) == 8);
    CHECK(muse_kvflash_recall_chunks(512, 0) == 0);

    // Pass 4 #8: unlimited KvFlashHostBudget never underflows used_bytes on release.
    {
        auto unlim = std::make_shared<KvFlashHostBudget>();
        unlim->max_bytes = 0;
        {
            auto ch = KvFlashHostChunk::alloc(1024, false, unlim);
            REQUIRE(ch != nullptr);
            CHECK(unlim->used_bytes.load() == 0);
        }
        CHECK(unlim->used_bytes.load() == 0);
    }

    cache.kvflash.reset();
    ggml_backend_buffer_free(buf2);
    ggml_free(ctx2);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

// Unit + contract tests for SlotKv v2, Inkling2SlotStateAdapter, Inkling2SlotKv,
// and Inkling2SeqEngine (Phase 3 concurrent serving on Inkling 2 Mini).
//
// Tests:
//   1. SlotKv v2: PoolSlotKv backwards-compatibility + Inkling2SlotKv dual-tier
//      build_table_patch() (Tier 0 + Tier 1.5 disjoint tables with -1 holes) & caps().
//   2. Inkling2SlotStateAdapter GPU round-trip bit-exactness (1D 48-slot layout:
//      ShortConv + SWA-1024 + DSpark last_taps_dev, plus preamble_end()).
//   3. Inkling2SlotStateAdapter GPU round-trip bit-exactness (2DSD Tree + Shared-KV
//      W=64 tail rings + 5-layer sliding drafter ring).
//   4. Full official check_seq_engine_contract(engine) on a 2-slot Inkling2SeqEngine
//      (0 violations) + offload_kv / restore_kv / evict_kv / recompute resume cycle.

#include "inkling2/inkling2_kvflash.h"
#include "inkling2/inkling2_seq_engine.h"
#include "inkling2/inkling2_slot_state.h"
#include "common/batching/slot_kv.h"
#include "common/kvflash_pool_flag.h"
#include "batch_engine_contract.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace luce::common;

namespace {

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const char * name, const char * detail = "") {
    if (ok) {
        std::printf("[PASS] %s %s\n", name, detail);
        ++g_pass;
    } else {
        std::printf("[FAIL] %s %s\n", name, detail);
        ++g_fail;
    }
}

static void fill_tensor_pattern(ggml_tensor * t, uint8_t seed) {
    if (!t) return;
    const size_t n = ggml_nbytes(t);
    std::vector<uint8_t> buf(n);
    for (size_t i = 0; i < n; ++i) {
        buf[i] = (uint8_t) ((i * 31u + seed * 17u + 13u) & 0xFFu);
    }
    ggml_backend_tensor_set(t, buf.data(), 0, n);
}

static bool tensor_matches_pattern(ggml_tensor * t, uint8_t seed) {
    if (!t) return false;
    const size_t n = ggml_nbytes(t);
    std::vector<uint8_t> got(n);
    ggml_backend_tensor_get(t, got.data(), 0, n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t exp = (uint8_t) ((i * 31u + seed * 17u + 13u) & 0xFFu);
        if (got[i] != exp) return false;
    }
    return true;
}

static Inkling2Weights make_synthetic_weights(bool with_2dsd) {
    Inkling2Weights w;
    w.n_embd = 64;
    w.n_head = 4;
    w.n_head_kv = 2;
    w.head_dim = 32;
    w.swa_window = 64;
    w.n_layer_phys = 4;
    w.n_layer_eff = 6; // 0 (SWA), core [1,3) x 2 passes -> 1,2,1,2, then 3 (Global)
    w.is_loop = true;
    w.core_start = 1;
    w.core_end = 3;
    w.n_passes = 2;
    w.n_vocab_unpadded = 256;
    w.eos_id = 2;
    w.eos_chat_id = 3;
    w.layers.resize((size_t) w.n_layer_phys);
    w.layers[0].is_swa = true;
    w.layers[1].is_swa = true;
    w.layers[2].is_swa = false;
    w.layers[3].is_swa = false;
    if (with_2dsd) {
        w.draft_mode = Inkling2DraftMode::TwoDSD;
        w.twodsd.loaded = true;
        w.twodsd.n_layer = 2;
        w.twodsd.n_head_kv = 2;
        w.twodsd.head_dim = 32;
    }
    return w;
}

// Allocate a lightweight synthetic 1D Inkling2Cache on `be` (conv_state + SWA + global + last_taps_dev)
static void alloc_synthetic_1d_cache(ggml_backend_t be, const Inkling2Weights & w, Inkling2Cache & c, int max_ctx = 512) {
    c.max_ctx = max_ctx;
    c.swa_cap = 128;
    c.kv_type = GGML_TYPE_F16;
    const size_t nt = (size_t) w.n_layer_eff * 3 + 4;
    struct ggml_init_params gp = { nt * ggml_tensor_overhead() + 4096, nullptr, true };
    c.ctx = ggml_init(gp);
    c.k_cache.resize((size_t) w.n_layer_eff, nullptr);
    c.v_cache.resize((size_t) w.n_layer_eff, nullptr);
    c.conv_state.resize((size_t) w.n_layer_eff, nullptr);
    for (int il = 0; il < w.n_layer_eff; ++il) {
        const int ip = w.phys_layer_for_slot(il);
        const int rows = w.layers[ip].is_swa ? c.swa_cap : 64;
        c.k_cache[il]    = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.head_dim, rows, w.n_head_kv);
        c.v_cache[il]    = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.head_dim, rows, w.n_head_kv);
        c.conv_state[il] = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, w.n_embd, 3);
    }
    c.last_taps_dev = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, w.n_embd, 4);
    c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, be);
}

static void free_synthetic_cache(Inkling2Cache & c) {
    if (c.kvflash) {
        c.kvflash->detach();
        c.kvflash.reset();
    }
    if (c.buf) { ggml_backend_buffer_free(c.buf); c.buf = nullptr; }
    if (c.ctx) { ggml_free(c.ctx); c.ctx = nullptr; }
}

static void test_slot_kv_v2_and_dual_tier_patch(ggml_backend_t be) {
    // 1a. PoolSlotKv backwards-compatibility + build_table_patch()
    PagedKvPool base_pool(/*blocks=*/16, /*max_seqs=*/2, /*block_size=*/64);
    PoolSlotKv pool_kv(base_pool);
    PagedKvSequenceHandle h{};
    SlotAcquireOpts opts;
    opts.total_tokens = 256;
    const bool acq_ok = (pool_kv.acquire_reserved(101, 128, opts, h) == PagedKvStatus::Ok);
    const auto app = pool_kv.append(h, 128, false);
    const bool app_ok = (app.status == PagedKvStatus::Ok);
    SlotTablePatch p;
    const bool patch_ok = pool_kv.build_table_patch(h, 128, 16, p, /*remote=*/false) &&
                          p.first_block == 0 && p.blocks.size() == 2 && p.blocks[0] >= 0 && p.blocks[1] >= 0;
    const bool remote_rejected = !pool_kv.build_table_patch(h, 128, 16, p, /*remote=*/true);
    pool_kv.release(h);

    // 1b. Inkling2SlotKv with 3-tier Inkling2KvFlash attached on slot 0
    constexpr int L = 2, D = 128, Hq = 8, Hk = 4, CT = 64;
    constexpr int T0_TOK = 320;  // 5 blocks (1 sink + 2 hot tail + 2 evictable/recall)
    constexpr int T15_TOK = 192; // 3 blocks
    constexpr int MAX_CTX = 640; // 10 chunks
    struct ggml_init_params gp = { 32 * ggml_tensor_overhead() + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    std::vector<ggml_tensor *> t0_k(L), t0_v(L), t15_k(L), t15_v(L);
    for (int l = 0; l < L; ++l) {
        t0_k[l]  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, T0_TOK, Hk);
        t0_v[l]  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, T0_TOK, Hk);
        t15_k[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, T15_TOK, Hk);
        t15_v[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, T15_TOK, Hk);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    Inkling2Cache c0, c1;
    c0.kvflash = std::make_unique<Inkling2KvFlash>();
    Inkling2KvFlashConfig cfg;
    cfg.enabled = true;
    cfg.chunk_tokens = CT;
    cfg.tier0_pool_tokens = T0_TOK;
    cfg.tier15_pool_tokens = T15_TOK;
    cfg.sink_chunks = 1;
    cfg.hot_tail_chunks = 2;
    cfg.recall_blocks = 1;
    cfg.mode4_enabled = false;
    const bool attached = c0.kvflash->attach(cfg, MAX_CTX, D, Hq, Hk, be, be, t0_k, t0_v, t15_k, t15_v);
    for (int c = 0; c < 10; ++c) c0.kvflash->prepare_span(c * CT, CT);

    Inkling2SlotKv skv(MAX_CTX, {&c0, &c1}, CT);
    const SlotKvCaps caps = skv.caps();
    PagedKvSequenceHandle h0{};
    const bool acq0 = (skv.acquire_reserved(201, MAX_CTX, h0) == PagedKvStatus::Ok);
    SlotTablePatch plocal, premote;
    const bool p0_ok = skv.build_table_patch(h0, MAX_CTX, 16, plocal, /*remote=*/false);
    const bool p1_ok = skv.build_table_patch(h0, MAX_CTX, 16, premote, /*remote=*/true);

    int n_t0 = 0, n_t15 = 0, n_hole = 0;
    bool disjoint = true;
    if (p0_ok && p1_ok && plocal.blocks.size() == 10 && premote.blocks.size() == 10) {
        for (size_t i = 0; i < 10; ++i) {
            const int b0 = plocal.blocks[i];
            const int b1 = premote.blocks[i];
            if (b0 >= 0 && b1 >= 0) disjoint = false;
            else if (b0 >= 0) ++n_t0;
            else if (b1 >= 0) ++n_t15;
            else ++n_hole;
        }
    } else {
        disjoint = false;
    }
    skv.release(h0);

    char detail[160];
    std::snprintf(detail, sizeof(detail),
                  "(pool=%d caps[mut=%d dual=%d park=%d] t0=%d t15=%d hole=%d disjoint=%d)",
                  (acq_ok && app_ok && patch_ok && remote_rejected) ? 1 : 0,
                  caps.mutates_existing_blocks ? 1 : 0, caps.dual_tier_tables ? 1 : 0,
                  caps.parkable_offload ? 1 : 0, n_t0, n_t15, n_hole, disjoint ? 1 : 0);
    check(acq_ok && app_ok && patch_ok && remote_rejected &&
          attached && acq0 && p0_ok && p1_ok && disjoint &&
          caps.mutates_existing_blocks && caps.dual_tier_tables && caps.parkable_offload &&
          n_t0 == 5 && n_t15 == 3 && n_hole == 2,
          "slot_kv_v2_and_dual_tier_patch", detail);

    c0.kvflash->detach();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_slot_state_adapter_1d(ggml_backend_t be) {
    Inkling2Weights w = make_synthetic_weights(/*with_2dsd=*/false);
    Inkling2Cache c0, c1;
    alloc_synthetic_1d_cache(be, w, c0);
    alloc_synthetic_1d_cache(be, w, c1);

    // Populate c0 with deterministic byte patterns across conv_state, SWA K/V, and last_taps_dev
    for (int il = 0; il < w.n_layer_eff; ++il) {
        fill_tensor_pattern(c0.conv_state[il], (uint8_t) (10 + il));
        if (w.layers[w.phys_layer_for_slot(il)].is_swa) {
            fill_tensor_pattern(c0.k_cache[il], (uint8_t) (40 + il));
            fill_tensor_pattern(c0.v_cache[il], (uint8_t) (70 + il));
        }
    }
    fill_tensor_pattern(c0.last_taps_dev, 99);
    c0.cur_pos = 317;
    c0.dspark_ctx_pos = 315;

    Inkling2SlotStateAdapter adapter(w, {&c0, &c1}, /*include_draft_ring=*/false);
    adapter.set_preamble_markers(/*user=*/100, /*system=*/99);
    const int p_end = adapter.preamble_end({99, 10, 11, 12, 100, 20, 21});

    SlotStateSlab slab;
    const bool saved = adapter.save_slot_state(0, slab);
    const bool size_ok = (slab.size() == adapter.slab_bytes() && slab.size() > 64);

    // Zero c0, then restore into c1 and verify bit-exact equality!
    adapter.reset_slot_state(0);
    const bool restored = adapter.restore_slot_state(1, slab);
    bool exact = (c1.cur_pos == 317 && c1.dspark_ctx_pos == 315);
    for (int il = 0; il < w.n_layer_eff; ++il) {
        if (!tensor_matches_pattern(c1.conv_state[il], (uint8_t) (10 + il))) exact = false;
        if (w.layers[w.phys_layer_for_slot(il)].is_swa) {
            if (!tensor_matches_pattern(c1.k_cache[il], (uint8_t) (40 + il))) exact = false;
            if (!tensor_matches_pattern(c1.v_cache[il], (uint8_t) (70 + il))) exact = false;
        }
    }
    if (!tensor_matches_pattern(c1.last_taps_dev, 99)) exact = false;

    // Tampered magic must fail safely
    SlotStateSlab bad = slab;
    bad[0] ^= 0xFF;
    const bool rejected_bad = !adapter.restore_slot_state(1, bad);

    char detail[128];
    std::snprintf(detail, sizeof(detail), "(slab=%zu B exact=%d preamble_end=%d bad_rej=%d)",
                  slab.size(), exact ? 1 : 0, p_end, rejected_bad ? 1 : 0);
    check(saved && size_ok && restored && exact && p_end == 4 && rejected_bad,
          "slot_state_adapter_1d_roundtrip", detail);

    free_synthetic_cache(c0);
    free_synthetic_cache(c1);
}

static void test_slot_state_adapter_2dsd_shared_kv(ggml_backend_t be) {
    Inkling2Weights w = make_synthetic_weights(/*with_2dsd=*/true);
    auto make_tree_cache = [&](Inkling2Cache & c) {
        c.max_ctx = 512;
        c.swa_cap = 128;
        c.kv_type = GGML_TYPE_F16;
        auto & tc = c.tree;
        tc.active = true;
        tc.prefix_len = 0;
        tc.global_pool_cap = 128;
        tc.shared_kv_window = 64;
        tc.shared_tail_cap = 96;
        tc.draft_cap = 128;
        tc.planes = {1, 2, 2, 3}; // ip=2 is looped global (2 planes -> 1 tail ring), ip=3 is coda global (3 planes -> 2 tail rings)

        struct ggml_init_params gp = { 64 * ggml_tensor_overhead() + 4096, nullptr, true };
        c.ctx = ggml_init(gp);
        tc.prefix_k.resize((size_t) w.n_layer_phys, nullptr);
        tc.prefix_v.resize((size_t) w.n_layer_phys, nullptr);
        tc.prefix_conv.resize((size_t) w.n_layer_phys, nullptr);
        for (int ip = 0; ip < w.n_layer_phys; ++ip) {
            const int pl = tc.planes[ip];
            if (w.layers[ip].is_swa) {
                tc.prefix_k[ip] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.head_dim, pl * c.swa_cap, w.n_head_kv);
                tc.prefix_v[ip] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.head_dim, pl * c.swa_cap, w.n_head_kv);
            } else {
                const int rows = tc.global_pool_cap + (pl - 1) * tc.shared_tail_cap;
                tc.prefix_k[ip] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.head_dim, rows, w.n_head_kv);
                tc.prefix_v[ip] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.head_dim, rows, w.n_head_kv);
            }
            tc.prefix_conv[ip] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, w.n_embd, 3, pl);
        }
        tc.draft_k.resize((size_t) w.twodsd.n_layer, nullptr);
        tc.draft_v.resize((size_t) w.twodsd.n_layer, nullptr);
        for (int dl = 0; dl < w.twodsd.n_layer; ++dl) {
            tc.draft_k[dl] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.twodsd.head_dim, tc.draft_cap, w.twodsd.n_head_kv);
            tc.draft_v[dl] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.twodsd.head_dim, tc.draft_cap, w.twodsd.n_head_kv);
        }
        c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, be);
    };

    Inkling2Cache c0, c1;
    make_tree_cache(c0);
    make_tree_cache(c1);

    // Fill c0 patterns; also place distinct canary bytes in c1's [0..global_pool_cap) global pool
    // to prove restore_slot_state ONLY overwrites the Shared-KV tail ring [global_pool_cap..rows)!
    for (int ip = 0; ip < w.n_layer_phys; ++ip) {
        fill_tensor_pattern(c0.tree.prefix_conv[ip], (uint8_t) (20 + ip));
        fill_tensor_pattern(c0.tree.prefix_k[ip], (uint8_t) (50 + ip));
        fill_tensor_pattern(c0.tree.prefix_v[ip], (uint8_t) (80 + ip));
        if (!w.layers[ip].is_swa) {
            ggml_backend_tensor_memset(c1.tree.prefix_k[ip], 0xCC, 0, ggml_nbytes(c1.tree.prefix_k[ip]));
            ggml_backend_tensor_memset(c1.tree.prefix_v[ip], 0xDD, 0, ggml_nbytes(c1.tree.prefix_v[ip]));
        }
    }
    for (int dl = 0; dl < w.twodsd.n_layer; ++dl) {
        fill_tensor_pattern(c0.tree.draft_k[dl], (uint8_t) (110 + dl));
        fill_tensor_pattern(c0.tree.draft_v[dl], (uint8_t) (130 + dl));
    }
    c0.tree.prefix_len = 412;

    Inkling2SlotStateAdapter adapter(w, {&c0, &c1}, /*include_draft_ring=*/true);
    SlotStateSlab slab;
    const bool saved = adapter.save_slot_state(0, slab);
    const bool restored = adapter.restore_slot_state(1, slab);

    bool exact = (c1.tree.prefix_len == 412);
    for (int ip = 0; ip < w.n_layer_phys; ++ip) {
        if (!tensor_matches_pattern(c1.tree.prefix_conv[ip], (uint8_t) (20 + ip))) exact = false;
        if (w.layers[ip].is_swa) {
            if (!tensor_matches_pattern(c1.tree.prefix_k[ip], (uint8_t) (50 + ip))) exact = false;
            if (!tensor_matches_pattern(c1.tree.prefix_v[ip], (uint8_t) (80 + ip))) exact = false;
        } else {
            // Verify global pool [0..pool_cap) still has 0xCC/0xDD canary, while tail [pool_cap..end) matches c0!
            const auto & tc = c1.tree;
            const size_t pool_b = (size_t) tc.global_pool_cap * tc.prefix_k[ip]->nb[1];
            const size_t tail_b = (size_t) (tc.planes[ip] - 1) * tc.shared_tail_cap * tc.prefix_k[ip]->nb[1];
            std::vector<uint8_t> pbuf(pool_b), t0(tail_b), t1(tail_b);
            for (int h = 0; h < w.n_head_kv; ++h) {
                ggml_backend_tensor_get(c1.tree.prefix_k[ip], pbuf.data(), (size_t) h * tc.prefix_k[ip]->nb[2], pool_b);
                for (uint8_t b : pbuf) if (b != 0xCC) exact = false;
                ggml_backend_tensor_get(c0.tree.prefix_k[ip], t0.data(), (size_t) h * tc.prefix_k[ip]->nb[2] + pool_b, tail_b);
                ggml_backend_tensor_get(c1.tree.prefix_k[ip], t1.data(), (size_t) h * tc.prefix_k[ip]->nb[2] + pool_b, tail_b);
                if (t0 != t1) exact = false;
                ggml_backend_tensor_get(c0.tree.prefix_v[ip], t0.data(), (size_t) h * tc.prefix_v[ip]->nb[2] + pool_b, tail_b);
                ggml_backend_tensor_get(c1.tree.prefix_v[ip], t1.data(), (size_t) h * tc.prefix_v[ip]->nb[2] + pool_b, tail_b);
                if (t0 != t1) exact = false;
            }
        }
    }
    for (int dl = 0; dl < w.twodsd.n_layer; ++dl) {
        if (!tensor_matches_pattern(c1.tree.draft_k[dl], (uint8_t) (110 + dl))) exact = false;
        if (!tensor_matches_pattern(c1.tree.draft_v[dl], (uint8_t) (130 + dl))) exact = false;
    }

    char detail[128];
    std::snprintf(detail, sizeof(detail), "(slab=%zu B exact=%d)", slab.size(), exact ? 1 : 0);
    check(saved && restored && exact, "slot_state_adapter_2dsd_shared_kv", detail);

    free_synthetic_cache(c0);
    free_synthetic_cache(c1);
}

static void test_seq_engine_contract_and_offload(ggml_backend_t be) {
    Inkling2Weights w = make_synthetic_weights(/*with_2dsd=*/false);
    Inkling2Cache c0, c1;
    alloc_synthetic_1d_cache(be, w, c0);
    alloc_synthetic_1d_cache(be, w, c1);

    // Deterministic synthetic forward hook (avoids needing a 17 GB GGUF in unit tests)
    auto fake_fwd = [&w](int slot, const int32_t * tokens, int n_tokens, int pos0,
                         bool need_logits, int /*capture_q_rows*/) -> Inkling2SeqStepResult {
        Inkling2SeqStepResult r;
        r.ok = true;
        const int32_t last = (n_tokens > 0) ? tokens[n_tokens - 1] : 1;
        const int32_t next = 10 + ((last + pos0 + slot * 7 + 1) % 200);
        r.greedy_token = next;
        if (need_logits) {
            r.logits.assign((size_t) w.n_vocab_unpadded, -5.0f);
            r.logits[(size_t) next] = 8.0f;
            r.logits[(size_t) ((next + 1) % w.n_vocab_unpadded)] = 7.5f;
        }
        return r;
    };

    Inkling2SeqEngine engine(be, w, {&c0, &c1}, /*max_ctx=*/512, /*prefill_chunk=*/64,
                             /*verify_width=*/1, fake_fwd);

    // 1. Official Lucebox BatchEngine contract checker (must return 0 violations!)
    const std::vector<std::string> violations = check_batch_engine_contract(engine);
    if (!violations.empty()) {
        for (const auto & v : violations) {
            std::fprintf(stderr, "  [CONTRACT VIOLATION] %s\n", v.c_str());
        }
    }
    char cdetail[64];
    std::snprintf(cdetail, sizeof(cdetail), "(violations=%zu)", violations.size());
    check(violations.empty(), "seq_engine_official_contract", cdetail);

    // 2. Offload -> restore -> evict -> recompute resume lifecycle
    SamplerCfg greedy{};
    auto a0 = engine.admit(9001, {11, 12, 13}, greedy);
    bool ok = (a0.status == BatchEngine::AdmitResult::Status::admitted);
    BatchEngine::StepPlan p1;
    p1.prefills.push_back({a0.slot, 3});
    auto r1 = engine.step(p1);
    ok = ok && r1.ok() && r1.prefills.size() == 1 &&
         r1.prefills[0].status == BatchEngine::PrefillOutput::Status::completed;
    const int32_t tok1 = ok ? r1.prefills[0].token : 0;

    // Plant canary pattern in slot's conv_state before offload_kv, clobber it, then restore_kv!
    fill_tensor_pattern(c0.conv_state[0], 77);
    std::string err;
    ok = ok && engine.offload_kv(a0.slot, 0, err);
    const auto st_parked = engine.kv_offload_state(a0.slot);
    ok = ok && st_parked.parked && !st_parked.recompute && st_parked.bytes == engine.state_adapter().slab_bytes();
    ggml_backend_tensor_memset(c0.conv_state[0], 0, 0, ggml_nbytes(c0.conv_state[0]));
    ok = ok && engine.kv_restore_feasible(a0.slot);
    ok = ok && engine.restore_kv(a0.slot, err);
    ok = ok && tensor_matches_pattern(c0.conv_state[0], 77);

    // Decode 1 step after restore
    BatchEngine::StepPlan p2;
    p2.decode.push_back({a0.slot, tok1});
    auto r2 = engine.step(p2);
    ok = ok && r2.ok() && r2.decode.size() == 1 && !r2.decode[0].failed;

    // Evict for recompute -> restore_kv -> re-prefill -> decode!
    ok = ok && engine.evict_kv(a0.slot, r2.decode[0].token, err);
    const auto st_rec = engine.kv_offload_state(a0.slot);
    ok = ok && st_rec.recompute && st_rec.parked;
    ok = ok && engine.restore_kv(a0.slot, err);
    BatchEngine::StepPlan p3;
    p3.prefills.push_back({a0.slot, 64});
    auto r3 = engine.step(p3);
    ok = ok && r3.ok() && r3.prefills.size() == 1 &&
         r3.prefills[0].status == BatchEngine::PrefillOutput::Status::completed;

    engine.retire(a0.slot);
    check(ok, "seq_engine_offload_restore_evict_cycle", err.c_str());

    free_synthetic_cache(c0);
    free_synthetic_cache(c1);
}

static void test_1d_release_and_reinstate_rebinds_caches(ggml_backend_t be) {
    Inkling2Weights w = make_synthetic_weights(/*with_2dsd=*/false);
    Inkling2Cache c0, c1;
    alloc_synthetic_1d_cache(be, w, c0);
    alloc_synthetic_1d_cache(be, w, c1);

    auto fake_fwd = [&w](int slot, const int32_t * tokens, int n_tokens, int pos0,
                         bool need_logits, int /*capture_q_rows*/) -> Inkling2SeqStepResult {
        Inkling2SeqStepResult r;
        r.ok = true;
        const int32_t last = (n_tokens > 0) ? tokens[n_tokens - 1] : 1;
        const int32_t next = 10 + ((last + pos0 + slot * 7 + 1) % 200);
        r.greedy_token = next;
        if (need_logits) r.logits.assign((size_t) w.n_vocab_unpadded, -5.0f);
        return r;
    };

    Inkling2SeqEngine engine(be, w, {&c0, &c1}, /*max_ctx=*/512, /*prefill_chunk=*/64,
                             /*verify_width=*/1, fake_fwd);
    BatchEngine & ref = engine;
    SamplerCfg greedy{};

    auto a0 = ref.admit(1001, {11, 12, 13}, greedy);
    bool ok = (a0.status == BatchEngine::AdmitResult::Status::admitted);
    BatchEngine::StepPlan p0;
    p0.prefills.push_back({a0.slot, 64});
    auto r0 = ref.step(p0);
    ok = ok && r0.ok() && r0.prefills.size() == 1 &&
         r0.prefills[0].status == BatchEngine::PrefillOutput::Status::completed;
    ref.retire(a0.slot);

    // Release and free device caches while keeping the BatchEngine reference alive.
    engine.release_device_state();
    free_synthetic_cache(c0);
    free_synthetic_cache(c1);

    ok = ok && (engine.state_adapter().slab_bytes() == 0);
    auto bad_admit = ref.admit(1002, {11, 12}, greedy);
    ok = ok && (bad_admit.status == BatchEngine::AdmitResult::Status::failed);
    ok = ok && !engine.reinstate_device_state(64);

    Inkling2Cache c0_new, c1_new;
    alloc_synthetic_1d_cache(be, w, c0_new);
    alloc_synthetic_1d_cache(be, w, c1_new);
    ok = ok && !engine.reinstate_device_state(64, {&c0_new});
    ok = ok && !engine.reinstate_device_state(64, {&c0_new, nullptr});
    ok = ok && engine.reinstate_device_state(64, {&c0_new, &c1_new});

    auto a1 = ref.admit(1003, {21, 22, 23}, greedy);
    ok = ok && (a1.status == BatchEngine::AdmitResult::Status::admitted);
    BatchEngine::StepPlan p1;
    p1.prefills.push_back({a1.slot, 64});
    auto r1 = ref.step(p1);
    ok = ok && r1.ok() && r1.prefills.size() == 1 &&
         r1.prefills[0].status == BatchEngine::PrefillOutput::Status::completed;

    Inkling2Cache * new_ptrs[2] = {&c0_new, &c1_new};
    fill_tensor_pattern(new_ptrs[a1.slot]->conv_state[0], 88);
    std::string err;
    ok = ok && ref.offload_kv(a1.slot, 0, err);
    ggml_backend_tensor_memset(new_ptrs[a1.slot]->conv_state[0], 0, 0,
                               ggml_nbytes(new_ptrs[a1.slot]->conv_state[0]));
    ok = ok && ref.restore_kv(a1.slot, err);
    ok = ok && tensor_matches_pattern(new_ptrs[a1.slot]->conv_state[0], 88);

    BatchEngine::StepPlan p2;
    p2.decode.push_back({a1.slot, r1.prefills[0].token});
    auto r2 = ref.step(p2);
    ok = ok && r2.ok() && r2.decode.size() == 1 && !r2.decode[0].failed;
    ref.retire(a1.slot);

    check(ok, "1d_release_and_reinstate_rebinds_caches", err.c_str());

    free_synthetic_cache(c0_new);
    free_synthetic_cache(c1_new);
}

static void test_1d_prefill_failure_rolls_back_bookkeeping(ggml_backend_t be) {
    Inkling2Weights w = make_synthetic_weights(/*with_2dsd=*/false);
    Inkling2Cache c0, c1;
    alloc_synthetic_1d_cache(be, w, c0);
    alloc_synthetic_1d_cache(be, w, c1);

    bool fail_next = false;
    std::vector<std::pair<int, int>> calls;
    auto hook = [&](int /*slot*/, const int32_t * tokens, int n_tokens, int pos0,
                    bool /*need_logits*/, int /*capture_q_rows*/) -> Inkling2SeqStepResult {
        calls.emplace_back(pos0, n_tokens);
        Inkling2SeqStepResult r;
        if (fail_next) {
            fail_next = false;
            r.ok = false;
            r.error = "injected prefill failure";
            return r;
        }
        r.ok = true;
        r.greedy_token = 10 + ((tokens[n_tokens - 1] + pos0) % 200);
        return r;
    };

    Inkling2SeqEngine engine(be, w, {&c0, &c1}, /*max_ctx=*/512, /*prefill_chunk=*/64,
                             /*verify_width=*/1, hook);
    SamplerCfg greedy{};
    std::vector<int32_t> prompt(128, 7);
    auto a0 = engine.admit(2001, prompt, greedy);
    bool ok = (a0.status == BatchEngine::AdmitResult::Status::admitted);

    BatchEngine::StepPlan p;
    p.prefills.push_back({a0.slot, 64});

    fail_next = true;
    auto rf1 = engine.step(p);
    ok = ok && !rf1.ok();

    auto rs1 = engine.step(p);
    ok = ok && rs1.ok() && rs1.prefills.size() == 1 &&
         rs1.prefills[0].status == BatchEngine::PrefillOutput::Status::advanced &&
         !calls.empty() && calls.back() == std::make_pair(0, 64);

    fail_next = true;
    auto rf2 = engine.step(p);
    ok = ok && !rf2.ok();

    auto rs2 = engine.step(p);
    ok = ok && rs2.ok() && rs2.prefills.size() == 1 &&
         rs2.prefills[0].status == BatchEngine::PrefillOutput::Status::completed &&
         calls.back() == std::make_pair(64, 64);

    BatchEngine::StepPlan pd;
    pd.decode.push_back({a0.slot, rs2.prefills[0].token});
    auto rd = engine.step(pd);
    ok = ok && rd.ok() && rd.decode.size() == 1 && !rd.decode[0].failed &&
         calls.back() == std::make_pair(128, 1);

    engine.retire(a0.slot);
    check(ok, "1d_prefill_failure_rolls_back_bookkeeping");

    free_synthetic_cache(c0);
    free_synthetic_cache(c1);
}

static void test_recompute_recomputes_mode4_rewind(ggml_backend_t be) {
    constexpr int L = 2, D = 128, Hq = 8, Hk = 4, CT = 64;
    constexpr int T0_TOK = 320, MAX_CTX = 1024;
    struct ggml_init_params gp = { 16 * ggml_tensor_overhead() + 4096, nullptr, true };
    ggml_context * kctx = ggml_init(gp);
    std::vector<ggml_tensor *> t0_k(L), t0_v(L);
    for (int l = 0; l < L; ++l) {
        t0_k[l] = ggml_new_tensor_3d(kctx, GGML_TYPE_Q8_0, D, T0_TOK, Hk);
        t0_v[l] = ggml_new_tensor_3d(kctx, GGML_TYPE_Q8_0, D, T0_TOK, Hk);
    }
    ggml_backend_buffer_t kbuf = ggml_backend_alloc_ctx_tensors(kctx, be);

    Inkling2Weights w = make_synthetic_weights(/*with_2dsd=*/false);
    Inkling2Cache c0, c1;
    alloc_synthetic_1d_cache(be, w, c0, MAX_CTX);
    alloc_synthetic_1d_cache(be, w, c1, MAX_CTX);

    c0.kvflash = std::make_unique<Inkling2KvFlash>();
    Inkling2KvFlashConfig cfg;
    cfg.enabled = true;
    cfg.chunk_tokens = CT;
    cfg.tier0_pool_tokens = T0_TOK;
    cfg.tier15_pool_tokens = 0;
    cfg.sink_chunks = 1;
    cfg.hot_tail_chunks = 2;
    cfg.recall_blocks = 1;
    cfg.select_unit = 1;
    cfg.select_queries = 16;
    cfg.mode4_enabled = true;
    bool ok = c0.kvflash->attach(cfg, MAX_CTX, D, Hq, Hk, be, nullptr, t0_k, t0_v);

    std::vector<int32_t> prompt1(384, 15);
    const int r1 = c0.kvflash->plan_mode4_rewind(prompt1, -1);
    ok = ok && (r1 == 320);

    struct FwdCall { int pos0; int n; int cap_q; };
    std::vector<FwdCall> calls;
    auto hook = [&](int /*slot*/, const int32_t * tokens, int n_tokens, int pos0,
                    bool /*need_logits*/, int capture_q_rows) -> Inkling2SeqStepResult {
        calls.push_back({pos0, n_tokens, capture_q_rows});
        Inkling2SeqStepResult r;
        r.ok = true;
        r.greedy_token = 10 + ((tokens[n_tokens - 1] + pos0) % 200);
        return r;
    };

    Inkling2SeqEngine engine(be, w, {&c0, &c1}, MAX_CTX, /*prefill_chunk=*/128,
                             /*verify_width=*/1, hook);
    SamplerCfg greedy{};
    auto a0 = engine.admit(3001, prompt1, greedy);
    ok = ok && (a0.status == BatchEngine::AdmitResult::Status::admitted) && (a0.slot == 0);

    int32_t tok = -1;
    for (int guard = 0; guard < 8; ++guard) {
        BatchEngine::StepPlan p;
        p.prefills.push_back({a0.slot, 128});
        auto r = engine.step(p);
        if (!r.ok() || r.prefills.size() != 1) { ok = false; break; }
        if (r.prefills[0].status == BatchEngine::PrefillOutput::Status::completed) {
            tok = r.prefills[0].token;
            break;
        }
    }
    ok = ok && (tok >= 0);

    for (int i = 0; i < 127 && ok; ++i) {
        BatchEngine::StepPlan pd;
        pd.decode.push_back({a0.slot, tok});
        auto rd = engine.step(pd);
        if (!rd.ok() || rd.decode.size() != 1 || rd.decode[0].failed) { ok = false; break; }
        tok = rd.decode[0].token;
    }

    std::vector<float> dummy_q((size_t) L * Hq * D, 0.0f);
    c0.kvflash->append_queries(dummy_q.data(), 1);
    ok = ok && (c0.kvflash->captured_queries() == 1);

    std::string err;
    ok = ok && engine.evict_kv(a0.slot, tok, err);
    ok = ok && engine.restore_kv(a0.slot, err);
    ok = ok && (c0.kvflash->captured_queries() == 0);

    std::vector<int32_t> prompt2(512, 15);
    const int r2 = c0.kvflash->plan_mode4_rewind(prompt2, -1);
    ok = ok && (r2 == 448) && (r2 > r1);

    calls.clear();
    bool completed = false;
    for (int guard = 0; guard < 12 && ok; ++guard) {
        BatchEngine::StepPlan p;
        p.prefills.push_back({a0.slot, 128});
        auto r = engine.step(p);
        if (!r.ok() || r.prefills.size() != 1) { ok = false; break; }
        if (r.prefills[0].status == BatchEngine::PrefillOutput::Status::completed) {
            completed = true;
            break;
        }
    }
    ok = ok && completed && calls.size() == 5;
    if (calls.size() == 5) {
        ok = ok && calls[0].pos0 == 0   && calls[0].n == 128 && calls[0].cap_q == 0;
        ok = ok && calls[1].pos0 == 128 && calls[1].n == 128 && calls[1].cap_q == 0;
        ok = ok && calls[2].pos0 == 256 && calls[2].n == 128 && calls[2].cap_q == 0;
        ok = ok && calls[3].pos0 == 384 && calls[3].n == 64  && calls[3].cap_q == 0;
        ok = ok && calls[4].pos0 == 448 && calls[4].n == 64  && calls[4].cap_q == 16;
    }

    ok = ok && kvflash_pool_requested("auto") && kvflash_pool_requested("4096") &&
         !kvflash_pool_requested("0") && !kvflash_pool_requested(nullptr);

    engine.retire(a0.slot);
    check(ok, "recompute_recomputes_mode4_rewind", err.c_str());

    free_synthetic_cache(c0);
    free_synthetic_cache(c1);
    ggml_backend_buffer_free(kbuf);
    ggml_free(kctx);
}

static void test_prefix_store_checkpoint_and_mode4_rewind(ggml_backend_t be) {
    struct FwdCall { int slot; int pos0; int n; };

    auto populate_global_slots = [](Inkling2Weights & w) {
        w.global_slots.clear();
        for (int il = 0; il < w.n_layer_eff; ++il) {
            if (!w.layers[w.phys_layer_for_slot(il)].is_swa) {
                w.global_slots.push_back(il);
            }
        }
    };

    auto alloc_1d_with_global = [&](const Inkling2Weights & w, Inkling2Cache & c,
                                    int max_ctx, int glob_rows, bool with_dspark) {
        c.target_backend = be;
        c.max_ctx = max_ctx;
        c.swa_cap = 128;
        c.kv_type = GGML_TYPE_F16;
        const size_t nt = (size_t) w.n_layer_eff * 3 + (with_dspark ? 4 : 4);
        struct ggml_init_params gp = { nt * ggml_tensor_overhead() + 4096, nullptr, true };
        c.ctx = ggml_init(gp);
        c.k_cache.resize((size_t) w.n_layer_eff, nullptr);
        c.v_cache.resize((size_t) w.n_layer_eff, nullptr);
        c.conv_state.resize((size_t) w.n_layer_eff, nullptr);
        for (int il = 0; il < w.n_layer_eff; ++il) {
            const int ip = w.phys_layer_for_slot(il);
            const int rows = w.layers[ip].is_swa ? c.swa_cap : glob_rows;
            c.k_cache[il]    = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.head_dim, rows, w.n_head_kv);
            c.v_cache[il]    = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.head_dim, rows, w.n_head_kv);
            c.conv_state[il] = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, w.n_embd, 3);
        }
        if (with_dspark) {
            c.dspark_k.resize(1, nullptr);
            c.dspark_v.resize(1, nullptr);
            c.dspark_k[0] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.head_dim, max_ctx, w.n_head_kv);
            c.dspark_v[0] = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F16, w.head_dim, max_ctx, w.n_head_kv);
        }
        c.last_taps_dev = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, w.n_embd, 4);
        c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, be);
    };

    auto zero_cache_tensors = [&](Inkling2Cache & c) {
        for (ggml_tensor * t : c.conv_state) if (t) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        for (ggml_tensor * t : c.k_cache)    if (t) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        for (ggml_tensor * t : c.v_cache)    if (t) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        if (c.last_taps_dev) ggml_backend_tensor_memset(c.last_taps_dev, 0, 0, ggml_nbytes(c.last_taps_dev));
        c.cur_pos = 0;
        c.dspark_ctx_pos = 0;
    };

    // Part A: Contiguous 1D prefix checkpoint capture, swap-group release/reinstate survival,
    // DSpark dspark_ctx_pos zeroing, and invalidation + followup capture suppression.
    bool ok_a = true;
    {
        Inkling2Weights w = make_synthetic_weights(/*with_2dsd=*/false);
        populate_global_slots(w);
        w.dspark.loaded = true;
        w.dspark.n_layer = 1;
        ok_a = ok_a && !w.global_slots.empty();

        Inkling2Cache c0, c1, c0_new, c1_new;
        alloc_1d_with_global(w, c0, 512, 512, /*with_dspark=*/true);
        alloc_1d_with_global(w, c1, 512, 512, /*with_dspark=*/true);
        std::vector<Inkling2Cache *> live_caches = {&c0, &c1};

        bool plant_on_fwd = true;
        std::vector<FwdCall> calls;
        const int glob0 = w.global_slots[0];
        auto hook = [&](int slot, const int32_t * tokens, int n_tokens, int pos0,
                        bool /*need_logits*/, int /*capture_q_rows*/) -> Inkling2SeqStepResult {
            calls.push_back({slot, pos0, n_tokens});
            if (plant_on_fwd && pos0 == 0 && n_tokens == 64) {
                plant_on_fwd = false;
                fill_tensor_pattern(live_caches[(size_t) slot]->conv_state[0], 55);
                fill_tensor_pattern(live_caches[(size_t) slot]->k_cache[glob0], 66);
                live_caches[(size_t) slot]->dspark_ctx_pos = pos0 + n_tokens;
            }
            Inkling2SeqStepResult r;
            r.ok = true;
            r.greedy_token = 10 + ((tokens[n_tokens - 1] + pos0) % 200);
            return r;
        };

        Inkling2SeqEngine engine(be, w, {&c0, &c1}, /*max_ctx=*/512, /*prefill_chunk=*/64,
                                 /*verify_width=*/1, hook);
        ok_a = ok_a && engine.supports_prefix_store() && (engine.estimate_prefix_store_bytes(64) > 0);

        SamplerCfg greedy{};
        std::vector<int32_t> prompt1(128, 17);
        const PrefixStoreRef ref1{1, 64};
        PrefixStorePlan cap_plan;
        cap_plan.capture.id = 101;
        cap_plan.capture.checkpoint = ref1;

        auto a1 = engine.admit_with_prefix(4001, prompt1, greedy, cap_plan);
        ok_a = ok_a && (a1.status == BatchEngine::AdmitResult::Status::admitted) &&
               a1.prefix_store.capture.valid() &&
               (a1.prefix_store.capture.checkpoint == ref1);

        BatchEngine::StepPlan p1;
        p1.prefills.push_back({a1.slot, 64});
        auto r1 = engine.step(p1);
        ok_a = ok_a && r1.ok() && r1.prefills.size() == 1 &&
               r1.prefills[0].status == BatchEngine::PrefillOutput::Status::advanced &&
               r1.prefills[0].prefix_store.status == PrefixStoreEvent::Status::saved &&
               (r1.prefills[0].prefix_store.ticket.checkpoint == ref1) &&
               r1.prefills[0].prefix_store.bytes > 0;
        engine.retire(a1.slot);

        // Swap-group release/reinstate must preserve prefix_checkpoints_!
        engine.release_device_state();
        ok_a = ok_a && !engine.supports_prefix_store();
        free_synthetic_cache(c0);
        free_synthetic_cache(c1);

        alloc_1d_with_global(w, c0_new, 512, 512, /*with_dspark=*/true);
        alloc_1d_with_global(w, c1_new, 512, 512, /*with_dspark=*/true);
        zero_cache_tensors(c0_new);
        zero_cache_tensors(c1_new);
        live_caches = {&c0_new, &c1_new};
        ok_a = ok_a && engine.reinstate_device_state(64, {&c0_new, &c1_new});
        ok_a = ok_a && engine.supports_prefix_store();

        std::vector<int32_t> prompt2 = prompt1;
        prompt2[100] = 29;
        PrefixStorePlan rest_plan;
        rest_plan.restore = ref1;
        auto a2 = engine.admit_with_prefix(4002, prompt2, greedy, rest_plan);
        ok_a = ok_a && (a2.status == BatchEngine::AdmitResult::Status::admitted) &&
               a2.prefix_store.restore_attempted &&
               (a2.prefix_store.restored == ref1) &&
               !a2.prefix_store.invalidated.valid();

        Inkling2Cache & c_rest = *live_caches[(size_t) a2.slot];
        ok_a = ok_a && (c_rest.cur_pos == 64) && (c_rest.dspark_ctx_pos == 0);
        ok_a = ok_a && tensor_matches_pattern(c_rest.conv_state[0], 55);
        ggml_tensor * tk = c_rest.k_cache[glob0];
        if (tk) {
            std::vector<uint8_t> got_k(ggml_nbytes(tk));
            ggml_backend_tensor_get(tk, got_k.data(), 0, got_k.size());
            const size_t seg_bytes = (size_t) 64 * tk->nb[1];
            for (int h = 0; h < w.n_head_kv && ok_a; ++h) {
                const size_t base = (size_t) h * tk->nb[2];
                for (size_t i = 0; i < seg_bytes; ++i) {
                    const size_t idx = base + i;
                    const uint8_t exp = (uint8_t) ((idx * 31u + 66u * 17u + 13u) & 0xFFu);
                    if (got_k[idx] != exp) { ok_a = false; break; }
                }
            }
        } else {
            ok_a = false;
        }

        calls.clear();
        BatchEngine::StepPlan p2;
        p2.prefills.push_back({a2.slot, 64});
        auto r2 = engine.step(p2);
        ok_a = ok_a && r2.ok() && r2.prefills.size() == 1 &&
               r2.prefills[0].status == BatchEngine::PrefillOutput::Status::completed &&
               calls.size() == 1 && calls[0].slot == a2.slot && calls[0].pos0 == 64 && calls[0].n == 64;
        engine.retire(a2.slot);

        // Mismatched restore invalidates checkpoint AND suppresses follow-up capture.
        std::vector<int32_t> prompt3(128, 31);
        PrefixStorePlan miss_plan;
        miss_plan.restore = ref1;
        miss_plan.capture.id = 102;
        miss_plan.capture.checkpoint = PrefixStoreRef{2, 96};
        auto a3 = engine.admit_with_prefix(4003, prompt3, greedy, miss_plan);
        ok_a = ok_a && (a3.status == BatchEngine::AdmitResult::Status::admitted) &&
               a3.prefix_store.restore_attempted &&
               (a3.prefix_store.invalidated == ref1) &&
               !a3.prefix_store.restored.valid() &&
               !a3.prefix_store.capture.valid();

        calls.clear();
        BatchEngine::StepPlan p3;
        p3.prefills.push_back({a3.slot, 64});
        auto r3 = engine.step(p3);
        ok_a = ok_a && r3.ok() && calls.size() == 1 && calls[0].pos0 == 0 && calls[0].n == 64;
        engine.retire(a3.slot);

        free_synthetic_cache(c0_new);
        free_synthetic_cache(c1_new);
    }

    // Part B: KVFlash Mode-4 rewind_pos == prefill_pos exact boundary saves rewind snap on restore.
    bool ok_b = true;
    {
        constexpr int D = 128, Hq = 8, Hk = 4, CT = 64, T0_TOK = 320, MAX_CTX = 1024;
        Inkling2Weights w = make_synthetic_weights(/*with_2dsd=*/false);
        w.head_dim = D;
        w.n_head = Hq;
        w.n_head_kv = Hk;
        populate_global_slots(w);
        const int L = (int) w.global_slots.size();

        struct ggml_init_params gp = { (size_t) (4 * L + 8) * ggml_tensor_overhead() + 4096, nullptr, true };
        ggml_context * kctx = ggml_init(gp);
        std::vector<ggml_tensor *> t0_k0(L), t0_v0(L), t0_k1(L), t0_v1(L);
        for (int l = 0; l < L; ++l) {
            t0_k0[l] = ggml_new_tensor_3d(kctx, GGML_TYPE_Q8_0, D, T0_TOK, Hk);
            t0_v0[l] = ggml_new_tensor_3d(kctx, GGML_TYPE_Q8_0, D, T0_TOK, Hk);
            t0_k1[l] = ggml_new_tensor_3d(kctx, GGML_TYPE_Q8_0, D, T0_TOK, Hk);
            t0_v1[l] = ggml_new_tensor_3d(kctx, GGML_TYPE_Q8_0, D, T0_TOK, Hk);
        }
        ggml_backend_buffer_t kbuf = ggml_backend_alloc_ctx_tensors(kctx, be);

        Inkling2Cache c0, c1;
        alloc_1d_with_global(w, c0, MAX_CTX, /*glob_rows=*/64, /*with_dspark=*/false);
        alloc_1d_with_global(w, c1, MAX_CTX, /*glob_rows=*/64, /*with_dspark=*/false);

        Inkling2KvFlashConfig cfg;
        cfg.enabled = true;
        cfg.chunk_tokens = CT;
        cfg.tier0_pool_tokens = T0_TOK;
        cfg.tier15_pool_tokens = 0;
        cfg.sink_chunks = 1;
        cfg.hot_tail_chunks = 2;
        cfg.recall_blocks = 1;
        cfg.select_unit = 1;
        cfg.select_queries = 16;
        cfg.mode4_enabled = true;

        c0.kvflash = std::make_unique<Inkling2KvFlash>();
        c1.kvflash = std::make_unique<Inkling2KvFlash>();
        ok_b = ok_b && c0.kvflash->attach(cfg, MAX_CTX, D, Hq, Hk, be, nullptr, t0_k0, t0_v0);
        ok_b = ok_b && c1.kvflash->attach(cfg, MAX_CTX, D, Hq, Hk, be, nullptr, t0_k1, t0_v1);

        std::vector<int32_t> prompt_kf(384, 15);
        ok_b = ok_b && (c0.kvflash->plan_mode4_rewind(prompt_kf, -1) == 320);

        std::vector<Inkling2Cache *> live_caches = {&c0, &c1};
        std::vector<FwdCall> calls;
        auto hook = [&](int slot, const int32_t * tokens, int n_tokens, int pos0,
                        bool /*need_logits*/, int /*capture_q_rows*/) -> Inkling2SeqStepResult {
            calls.push_back({slot, pos0, n_tokens});
            if (live_caches[(size_t) slot]->kvflash) {
                live_caches[(size_t) slot]->kvflash->prepare_span(pos0, n_tokens);
            }
            Inkling2SeqStepResult r;
            r.ok = true;
            r.greedy_token = 10 + ((tokens[n_tokens - 1] + pos0) % 200);
            return r;
        };

        Inkling2SeqEngine engine(be, w, {&c0, &c1}, MAX_CTX, /*prefill_chunk=*/128,
                                 /*verify_width=*/1, hook);
        SamplerCfg greedy{};
        const PrefixStoreRef ref_kf{2, 320};
        PrefixStorePlan cap_plan;
        cap_plan.capture.id = 201;
        cap_plan.capture.checkpoint = ref_kf;

        auto a1 = engine.admit_with_prefix(5001, prompt_kf, greedy, cap_plan);
        ok_b = ok_b && (a1.status == BatchEngine::AdmitResult::Status::admitted) &&
               a1.prefix_store.capture.valid();

        bool saved_kf = false;
        for (int guard = 0; guard < 6 && ok_b; ++guard) {
            BatchEngine::StepPlan p;
            p.prefills.push_back({a1.slot, 128});
            auto r = engine.step(p);
            if (!r.ok() || r.prefills.size() != 1) { ok_b = false; break; }
            if (r.prefills[0].prefix_store.status == PrefixStoreEvent::Status::saved) {
                saved_kf = true;
                break;
            }
        }
        ok_b = ok_b && saved_kf;
        engine.retire(a1.slot);

        std::vector<int32_t> prompt_kf2 = prompt_kf;
        prompt_kf2[350] = 22;
        PrefixStorePlan rest_plan;
        rest_plan.restore = ref_kf;
        auto a2 = engine.admit_with_prefix(5002, prompt_kf2, greedy, rest_plan);
        ok_b = ok_b && (a2.status == BatchEngine::AdmitResult::Status::admitted) &&
               (a2.prefix_store.restored == ref_kf) &&
               live_caches[(size_t) a2.slot]->kvflash->has_rewind_snap();

        calls.clear();
        BatchEngine::StepPlan p2;
        p2.prefills.push_back({a2.slot, 128});
        auto r2 = engine.step(p2);
        ok_b = ok_b && r2.ok() && r2.prefills.size() == 1 &&
               r2.prefills[0].status == BatchEngine::PrefillOutput::Status::completed &&
               calls.size() == 1 && calls[0].pos0 == 320 && calls[0].n == 64;
        engine.retire(a2.slot);

        free_synthetic_cache(c0);
        free_synthetic_cache(c1);
        ggml_backend_buffer_free(kbuf);
        ggml_free(kctx);
    }

    char detail[64];
    std::snprintf(detail, sizeof(detail), "(contig=%d kvflash_mode4=%d)", ok_a ? 1 : 0, ok_b ? 1 : 0);
    check(ok_a && ok_b, "prefix_store_checkpoint_and_mode4_rewind", detail);
}

} // namespace

int main() {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) {
        std::fprintf(stderr, "No GPU backend available; skipping test_inkling2_seq_engine\n");
        return 77;
    }

    test_slot_kv_v2_and_dual_tier_patch(be);
    test_slot_state_adapter_1d(be);
    test_slot_state_adapter_2dsd_shared_kv(be);
    test_seq_engine_contract_and_offload(be);
    test_1d_release_and_reinstate_rebinds_caches(be);
    test_1d_prefill_failure_rolls_back_bookkeeping(be);
    test_recompute_recomputes_mode4_rewind(be);
    test_prefix_store_checkpoint_and_mode4_rewind(be);

    ggml_backend_free(be);
    std::printf("\n=== test_inkling2_seq_engine: %d/%d PASSED ===\n", g_pass, g_pass + g_fail);
    return (g_fail == 0) ? 0 : 1;
}

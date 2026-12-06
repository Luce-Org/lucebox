#include "CppUnitTestFramework.hpp"
#include "scoped_env.h"
#include "../../src/common/dflash/dflash_draft_kv.h"
#include "../../src/common/dflash/dflash_feature_ring.h"
#include "../../src/common/step_graph.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
struct DflashWindowFixture {};
}

TEST_CASE(DflashWindowFixture, trained_window_capped_by_max_ctx) {
    using luce::common::dflash_drafter_window;
    using luce::common::DFLASH_DRAFTER_TRAINED_CTX;
    luce_test::ScopedEnvVar ring("LUCE_FEAT_RING_CAP", nullptr);
    CHECK(dflash_drafter_window(131072) == DFLASH_DRAFTER_TRAINED_CTX);
    CHECK(dflash_drafter_window(16384) == 16384);
}

TEST_CASE(DflashWindowFixture, env_valve_lowers_the_window) {
    using luce::common::dflash_drafter_window;
    using luce::common::DFLASH_DRAFTER_TRAINED_CTX;
    {
        luce_test::ScopedEnvVar ring("LUCE_FEAT_RING_CAP", "8192");
        CHECK(dflash_drafter_window(131072) == 8192);
        CHECK(dflash_drafter_window(4096) == 4096);   // max_ctx still clamps
    }
    // unset/0/negative/greater-than-trained all fall back to the trained window
    const char * const fallback_values[] = {nullptr, "0", "-5", "999999"};
    for (const char * v : fallback_values) {
        luce_test::ScopedEnvVar ring("LUCE_FEAT_RING_CAP", v);
        CHECK(dflash_drafter_window(131072) == DFLASH_DRAFTER_TRAINED_CTX);
    }
}

TEST_CASE(DflashWindowFixture, deep_history_is_opt_in) {
    using luce::common::dflash_feature_ring_cap;
    luce_test::ScopedEnvVar ring("LUCE_FEAT_RING_CAP", nullptr);
    CHECK(dflash_feature_ring_cap(131072, false) == 4096);
    CHECK(dflash_feature_ring_cap(131072, true) == 40960);
    CHECK(dflash_feature_ring_cap(2048, false) == 2048);
    CHECK(dflash_feature_ring_cap(2048, true) == 2048);
}

TEST_CASE(DflashWindowFixture, context_cap_bounds_local_and_remote_compute) {
    using luce::common::dflash_draft_context_cap;
    CHECK(dflash_draft_context_cap(40960, 4096) == 4096);
    CHECK(dflash_draft_context_cap(4096, 8192) == 4096);
    CHECK(dflash_draft_context_cap(40960, 0) == 40960);
    CHECK(dflash_draft_context_cap(40960, -1) == 40960);
}

TEST_CASE(DflashWindowFixture, step_graph_cache_rebind_eviction_and_compute) {
    using luce::common::StepGraph;
    using luce::common::StepGraphCache;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    StepGraphCache<int> cache(/*capacity=*/2);
    auto build_vec_add = [&](StepGraph & sg, int n_elems) -> bool {
        const size_t arena_bytes =
            ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false) + 4096;
        sg.meta_arena.assign(arena_bytes, 0);
        ggml_init_params gp{};
        gp.mem_size = sg.meta_arena.size();
        gp.mem_buffer = sg.meta_arena.data();
        gp.no_alloc = true;
        sg.ctx = ggml_init(gp);
        if (!sg.ctx) return false;
        sg.gf = ggml_new_graph_custom(sg.ctx, 16, false);
        sg.inp_embed = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_F32, n_elems);
        ggml_set_input(sg.inp_embed);
        ggml_tensor * doubled = ggml_add(sg.ctx, sg.inp_embed, sg.inp_embed);
        sg.logits = ggml_scale(sg.ctx, doubled, 1.5f);
        ggml_set_output(sg.logits);
        ggml_build_forward_expand(sg.gf, sg.logits);
        return true;
    };

    // Build small (key=1, n=32), then larger (key=2, n=1024), then switch BACK to key=1.
    // Must cleanly rebind intermediate/output buffers without dangling pointers.
    StepGraph * g1 = cache.acquire_or_build(1, cpu, [&](StepGraph & sg) {
        return build_vec_add(sg, 32);
    });
    CHECK(g1 != nullptr);
    CHECK(!g1->owns_alloc);
    CHECK(!g1->owned_tensors.empty());
    CHECK(cache.size() == 1);
    CHECK(cache.active_key() && *cache.active_key() == 1);

    StepGraph * g2 = cache.acquire_or_build(2, cpu, [&](StepGraph & sg) {
        return build_vec_add(sg, 1024);
    });
    CHECK(g2 != nullptr);
    CHECK(!g2->owns_alloc);
    CHECK(!g2->owned_tensors.empty());
    CHECK(cache.size() == 2);
    CHECK(cache.active_key() && *cache.active_key() == 2);

    StepGraph * g1_again = cache.acquire_or_build(1, cpu, [&](StepGraph &) {
        CHECK(false);  // must hit cache, not rebuild
        return false;
    });
    CHECK(g1_again == g1);
    CHECK(cache.active_key() && *cache.active_key() == 1);

    std::vector<float> in(32, 2.0f), out(32, 0.0f);
    ggml_backend_tensor_set(g1_again->inp_embed, in.data(), 0, in.size() * sizeof(float));
    CHECK(ggml_backend_graph_compute(cpu, g1_again->gf) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(g1_again->logits, out.data(), 0, out.size() * sizeof(float));
    for (float v : out) CHECK(v == 6.0f);

    // Inserting key=3 evicts LRU (key=2, since key=1 was just touched).
    StepGraph * g3 = cache.acquire_or_build(3, cpu, [&](StepGraph & sg) {
        return build_vec_add(sg, 64);
    });
    CHECK(g3 != nullptr);
    CHECK(cache.size() == 2);
    CHECK(cache.active_key() && *cache.active_key() == 3);
    // Switching back to key=1 hits; key=2 was evicted so requesting 2 rebuilds.
    bool rebuilt_1 = true;
    StepGraph * g1_hit = cache.acquire_or_build(1, cpu, [&](StepGraph &) { return false; }, &rebuilt_1);
    CHECK(g1_hit == g1 && !rebuilt_1);
    bool rebuilt_2 = false;
    StepGraph * g2_new = cache.acquire_or_build(2, cpu, [&](StepGraph & sg) {
        return build_vec_add(sg, 1024);
    }, &rebuilt_2);
    CHECK(g2_new != nullptr && rebuilt_2);

    cache.release_all();
    CHECK(cache.size() == 0);
    CHECK(cache.active_key() == nullptr);
    ggml_backend_free(cpu);
}

namespace {

struct SyntheticDraftModel {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    luce::common::DraftWeights dw;

    bool init(ggml_backend_t backend, int block_size, int swa_window) {
        dw.n_layer = 2;
        dw.n_head = 1;
        dw.n_head_kv = 1;
        dw.head_dim = 64;
        dw.n_embd = 64;
        dw.n_ff = 64;
        dw.swa_window = swa_window;
        dw.swa_pattern_loaded = true;
        dw.rope_theta = 10000.0f;
        dw.block_size = block_size;
        dw.n_target_layers = 1;
        dw.layers.resize(2);

        ggml_init_params p{};
        p.mem_size = ggml_tensor_overhead() * 64 + 4096;
        p.no_alloc = true;
        ctx = ggml_init(p);
        if (!ctx) return false;

        const int D = dw.n_embd;
        dw.fc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);
        dw.hidden_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        dw.out_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        for (int il = 0; il < 2; ++il) {
            auto & l = dw.layers[(size_t)il];
            l.is_swa = (il == 0);
            l.attn_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
            l.wq = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);
            l.wk = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);
            l.wv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);
            l.wo = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);
            l.q_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
            l.k_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
            l.ffn_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
            l.w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);
            l.w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);
            l.w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);
        }
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) return false;
        ggml_backend_buffer_clear(buf, 0);
        return true;
    }

    ~SyntheticDraftModel() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

}  // namespace

TEST_CASE(DflashWindowFixture, draft_kv_step_masks_and_begin_step_parity) {
    using namespace luce::common;
    constexpr uint16_t kF16NegInf = 0xFC00;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    SyntheticDraftModel model;
    CHECK(model.init(cpu, /*block_size=*/8, /*swa_window=*/16));

    // 1. Real lane (cap=32): verify begin_step masks match full-matrix draft_kv_fill_step_masks
    // across committed advances, ring wraparound, width transitions (8 -> 4 -> 8 -> 2 -> 8),
    // and draft_kv_reset().
    DraftKvState st;
    CHECK(draft_kv_init_batched(st, model.dw, cpu, /*cap=*/32));
    DraftFeatureMirror unused_ring;

    auto check_all_neg_inf = [&]() {
        const size_t full_elems = (size_t)st.kv_total * (size_t)st.q_len;
        std::vector<uint16_t> dev_full(full_elems, 0), dev_swa(full_elems, 0);
        ggml_backend_tensor_get(st.mask_full, dev_full.data(), 0, full_elems * sizeof(uint16_t));
        ggml_backend_tensor_get(st.mask_swa, dev_swa.data(), 0, full_elems * sizeof(uint16_t));
        for (size_t i = 0; i < full_elems; ++i) {
            CHECK(dev_full[i] == kF16NegInf);
            CHECK(dev_swa[i] == kF16NegInf);
        }
    };
    check_all_neg_inf();

    const std::vector<std::pair<int, int>> steps = {
        {1, 8}, {4, 4}, {4, 4}, {17, 8}, {32, 6}, {40, 4}, {44, 8}, {44, 2}, {48, 8},
    };
    auto verify_masks = [&](int committed, int width) {
        const int win = std::min(committed, st.cap);
        const int lo = committed - win;
        const int noise_w = width > 0 ? width : st.q_len;
        const size_t active_elems = (size_t)st.kv_total * (size_t)noise_w;

        std::vector<uint16_t> ref_full(active_elems, 0);
        std::vector<uint16_t> ref_swa(active_elems, 0);
        draft_kv_fill_step_masks(
            st.cap, st.q_len, st.kv_total, model.dw.swa_window,
            committed, lo, noise_w, ref_full.data(), ref_swa.data());

        std::vector<uint16_t> dev_full(active_elems, 0);
        std::vector<uint16_t> dev_swa(active_elems, 0);
        ggml_backend_tensor_get(st.mask_full, dev_full.data(), 0, active_elems * sizeof(uint16_t));
        ggml_backend_tensor_get(st.mask_swa, dev_swa.data(), 0, active_elems * sizeof(uint16_t));

        for (size_t i = 0; i < active_elems; ++i) {
            CHECK(dev_full[i] == ref_full[i]);
            CHECK(dev_swa[i] == ref_swa[i]);
        }
    };

    for (const auto & [committed, width] : steps) {
        for (int p = static_cast<int>(st.next_pos); p < committed; ++p) {
            st.slot_pos[(size_t)(p % st.cap)] = p;
        }
        st.next_pos = committed;
        CHECK(draft_kv_begin_step(st, model.dw, cpu, unused_ring, committed, width));
        verify_masks(committed, width);
    }

    draft_kv_reset(st);
    check_all_neg_inf();
    for (int p = 0; p < 5; ++p) st.slot_pos[(size_t)(p % st.cap)] = p;
    st.next_pos = 5;
    CHECK(draft_kv_begin_step(st, model.dw, cpu, unused_ring, 5, 4));
    verify_masks(5, 4);
    draft_kv_free(st);

    // 2. cap=1 dummy lane with committed=1 across width={8, 4, 2}.
    DraftKvState dummy;
    CHECK(draft_kv_init_batched(dummy, model.dw, cpu, /*cap=*/1));
    CHECK(dummy.kv_total == 32);
    for (int width : {8, 4, 2, 8}) {
        dummy.slot_pos[0] = 0;
        dummy.next_pos = 1;
        CHECK(draft_kv_begin_step(dummy, model.dw, cpu, unused_ring, /*committed=*/1, width));
        std::vector<uint16_t> ref_full((size_t)dummy.kv_total * width, 0);
        draft_kv_fill_step_masks(1, dummy.q_len, dummy.kv_total, model.dw.swa_window,
                                 1, 0, width, ref_full.data(), nullptr);
        std::vector<uint16_t> dev_full((size_t)dummy.kv_total * dummy.q_len, 0);
        ggml_backend_tensor_get(dummy.mask_full, dev_full.data(), 0, dev_full.size() * sizeof(uint16_t));
        for (size_t i = 0; i < ref_full.size(); ++i) CHECK(dev_full[i] == ref_full[i]);
    }
    draft_kv_free(dummy);

    // 3. DraftKvBatchGraphCache rebinding + LRU eviction across widths 8 -> 4 -> 2 -> 8.
    DraftKvState lane0, lane1;
    CHECK(draft_kv_init_batched(lane0, model.dw, cpu, /*cap=*/16));
    CHECK(draft_kv_init_batched(lane1, model.dw, cpu, /*cap=*/16));
    lane0.slot_pos[0] = 0; lane0.next_pos = 1;
    lane1.slot_pos[0] = 0; lane1.next_pos = 1;
    std::vector<DraftKvState *> states{&lane0, &lane1};

    DraftKvBatchGraphCache batch_cache(/*capacity=*/2);
    auto run_width = [&](int w) -> DraftKvBatchGraph * {
        CHECK(draft_kv_begin_step(lane0, model.dw, cpu, unused_ring, 1, w));
        CHECK(draft_kv_begin_step(lane1, model.dw, cpu, unused_ring, 1, w));
        return batch_cache.acquire_and_compute(model.dw, cpu, states, w, lane0.a_step);
    };
    DraftKvBatchGraph * b8 = run_width(8);
    CHECK(b8 != nullptr && b8->hidden_by_lane.size() == 2 && batch_cache.size() == 1);
    DraftKvBatchGraph * b4 = run_width(4);
    CHECK(b4 != nullptr && batch_cache.size() == 2);
    // Hit cached width=8 after width=4 (must succeed cleanly without dangling pointers).
    DraftKvBatchGraph * b8_hit = run_width(8);
    CHECK(b8_hit == b8 && batch_cache.size() == 2);
    // Width=2 evicts LRU (width=4).
    DraftKvBatchGraph * b2 = run_width(2);
    CHECK(b2 != nullptr && batch_cache.size() == 2);
    batch_cache.release_all();
    CHECK(batch_cache.size() == 0);

    draft_kv_free(lane0);
    draft_kv_free(lane1);
    ggml_backend_free(cpu);
}

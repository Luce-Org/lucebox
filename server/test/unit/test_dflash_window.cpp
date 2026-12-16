#include "CppUnitTestFramework.hpp"
#include "scoped_env.h"
#include "../../src/common/dflash/dflash_draft_kv.h"
#include "../../src/common/dflash/dflash_feature_ring.h"
#include "../../src/common/step_graph.h"
#include "ggml-cpu.h"
#include "../../deps/llama.cpp/ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
struct DflashWindowFixture {};

constexpr uint16_t kTestF16Zero   = 0x0000;
constexpr uint16_t kTestF16NegInf = 0xFC00;

void fill_step_masks_ref(int cap,
                         int q_len,
                         int kv_total,
                         int swa_window,
                         int committed,
                         int lo,
                         int noise_width,
                         uint16_t * out_mask_full,
                         uint16_t * out_mask_swa) {
    if (cap <= 0 || q_len <= 0 || kv_total <= 0 || committed <= 0 ||
        noise_width <= 0 || noise_width > q_len) {
        return;
    }
    const int win = std::min(committed, cap);
    const int eff_win = (swa_window > 0 && win > swa_window) ? swa_window : win;
    const int swa_lo = std::max(lo, committed - eff_win);

    if (out_mask_full) {
        const size_t elems = (size_t)kv_total * (size_t)noise_width;
        std::fill_n(out_mask_full, elems, kTestF16NegInf);
        for (int q = 0; q < noise_width; ++q) {
            uint16_t * row = out_mask_full + (size_t)q * (size_t)kv_total;
            for (int p = lo; p < committed; ++p) {
                row[(size_t)(p % cap)] = kTestF16Zero;
            }
            for (int j = 0; j < noise_width; ++j) {
                row[(size_t)(cap + j)] = kTestF16Zero;
            }
        }
    }
    if (out_mask_swa) {
        const size_t elems = (size_t)kv_total * (size_t)noise_width;
        std::fill_n(out_mask_swa, elems, kTestF16NegInf);
        for (int q = 0; q < noise_width; ++q) {
            uint16_t * row = out_mask_swa + (size_t)q * (size_t)kv_total;
            for (int p = swa_lo; p < committed; ++p) {
                row[(size_t)(p % cap)] = kTestF16Zero;
            }
            for (int j = 0; j <= q; ++j) {
                row[(size_t)(cap + j)] = kTestF16Zero;
            }
        }
    }
}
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

    // Regression: switching between two graphs with identical node/leaf counts
    // and tensor sizes but different liveness must recompute the offset plan
    // instead of reusing the prior graph's buffer aliasing.
    {
        StepGraphCache<int> liveness_cache(/*capacity=*/2);
        auto build_chain4 = [&](StepGraph & sg) -> bool {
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
            sg.inp_embed = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_F32, 32);
            ggml_set_input(sg.inp_embed);
            ggml_tensor * n0 = ggml_add(sg.ctx, sg.inp_embed, sg.inp_embed); // 2x
            ggml_tensor * n1 = ggml_scale(sg.ctx, n0, 1.5f);                 // 3x (n0 dies)
            ggml_tensor * n2 = ggml_add(sg.ctx, n1, sg.inp_embed);           // 4x (reuses n0 slot)
            sg.logits = ggml_add(sg.ctx, n2, sg.inp_embed);                  // 5x
            ggml_set_output(sg.logits);
            ggml_build_forward_expand(sg.gf, sg.logits);
            return true;
        };
        auto build_skip4 = [&](StepGraph & sg) -> bool {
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
            sg.inp_embed = ggml_new_tensor_1d(sg.ctx, GGML_TYPE_F32, 32);
            ggml_set_input(sg.inp_embed);
            ggml_tensor * n0 = ggml_add(sg.ctx, sg.inp_embed, sg.inp_embed); // 2x (must stay live)
            ggml_tensor * n1 = ggml_scale(sg.ctx, n0, 1.5f);                 // 3x
            ggml_tensor * n2 = ggml_add(sg.ctx, n1, sg.inp_embed);           // 4x
            sg.logits = ggml_add(sg.ctx, n0, n2);                            // 6x (8x if n2 aliases n0)
            ggml_set_output(sg.logits);
            ggml_build_forward_expand(sg.gf, sg.logits);
            return true;
        };

        StepGraph * ga = liveness_cache.acquire_or_build(1, cpu, build_chain4);
        CHECK(ga != nullptr);
        StepGraph * gb = liveness_cache.acquire_or_build(2, cpu, build_skip4);
        CHECK(gb != nullptr);
        CHECK(ggml_graph_n_nodes(ga->gf) == ggml_graph_n_nodes(gb->gf));

        std::vector<float> x(32, 1.0f), y(32, 0.0f);
        ggml_backend_tensor_set(gb->inp_embed, x.data(), 0, x.size() * sizeof(float));
        CHECK(ggml_backend_graph_compute(cpu, gb->gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(gb->logits, y.data(), 0, y.size() * sizeof(float));
        for (float v : y) CHECK(v == 6.0f);

        StepGraph * ga_hit = liveness_cache.acquire_or_build(1, cpu, [](StepGraph &) { return false; });
        CHECK(ga_hit == ga);
        ggml_backend_tensor_set(ga_hit->inp_embed, x.data(), 0, x.size() * sizeof(float));
        CHECK(ggml_backend_graph_compute(cpu, ga_hit->gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(ga_hit->logits, y.data(), 0, y.size() * sizeof(float));
        for (float v : y) CHECK(v == 5.0f);

        StepGraph * gb_hit = liveness_cache.acquire_or_build(2, cpu, [](StepGraph &) { return false; });
        CHECK(gb_hit == gb);
        ggml_backend_tensor_set(gb_hit->inp_embed, x.data(), 0, x.size() * sizeof(float));
        CHECK(ggml_backend_graph_compute(cpu, gb_hit->gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(gb_hit->logits, y.data(), 0, y.size() * sizeof(float));
        for (float v : y) CHECK(v == 6.0f);
    }

    // Regression: one-shot OOM during shared gallocr growth must recover cleanly
    // on retry after evicting a cold entry instead of dereferencing a null buffer.
    {
        struct FaultCtx {
            ggml_backend_buffer_type_t real_buft = nullptr;
            int fail_next_growth = 0;
            size_t min_fail_size = 0;
        } fctx{ggml_backend_cpu_buffer_type(), 1, 2048};

        ggml_backend_buffer_type fault_buft = *fctx.real_buft;
        fault_buft.context = &fctx;
        fault_buft.iface.get_name = [](ggml_backend_buffer_type_t b) -> const char * {
            auto * c = static_cast<FaultCtx *>(b->context);
            return c->real_buft->iface.get_name(c->real_buft);
        };
        fault_buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t b, size_t size) -> ggml_backend_buffer_t {
            auto * c = static_cast<FaultCtx *>(b->context);
            if (c->fail_next_growth > 0 && size >= c->min_fail_size) {
                --c->fail_next_growth;
                return nullptr;
            }
            return c->real_buft->iface.alloc_buffer(c->real_buft, size);
        };
        fault_buft.iface.get_alignment = [](ggml_backend_buffer_type_t b) -> size_t {
            auto * c = static_cast<FaultCtx *>(b->context);
            return c->real_buft->iface.get_alignment(c->real_buft);
        };
        fault_buft.iface.get_max_size = [](ggml_backend_buffer_type_t b) -> size_t {
            auto * c = static_cast<FaultCtx *>(b->context);
            return c->real_buft->iface.get_max_size ? c->real_buft->iface.get_max_size(c->real_buft) : SIZE_MAX;
        };
        fault_buft.iface.get_alloc_size = [](ggml_backend_buffer_type_t b, const ggml_tensor * t) -> size_t {
            auto * c = static_cast<FaultCtx *>(b->context);
            return c->real_buft->iface.get_alloc_size ? c->real_buft->iface.get_alloc_size(c->real_buft, t) : ggml_nbytes(t);
        };
        fault_buft.iface.is_host = [](ggml_backend_buffer_type_t b) -> bool {
            auto * c = static_cast<FaultCtx *>(b->context);
            return c->real_buft->iface.is_host ? c->real_buft->iface.is_host(c->real_buft) : false;
        };

        ggml_backend_device fault_dev = *cpu->device;
        fault_dev.context = &fault_buft;
        fault_dev.iface.get_buffer_type = [](ggml_backend_dev_t d) -> ggml_backend_buffer_type_t {
            return static_cast<ggml_backend_buffer_type_t>(d->context);
        };

        ggml_backend fault_backend = *cpu;
        fault_backend.device = &fault_dev;

        StepGraphCache<int> oom_cache(/*capacity=*/2);
        StepGraph * small_g = oom_cache.acquire_or_build(1, &fault_backend, [&](StepGraph & sg) {
            return build_vec_add(sg, 32);
        });
        CHECK(small_g != nullptr);
        StepGraph * big_g = oom_cache.acquire_or_build(2, &fault_backend, [&](StepGraph & sg) {
            return build_vec_add(sg, 1024);
        });
        CHECK(big_g != nullptr);
        CHECK(fctx.fail_next_growth == 0);
        std::vector<float> in(1024, 2.0f), out(1024, 0.0f);
        ggml_backend_tensor_set(big_g->inp_embed, in.data(), 0, in.size() * sizeof(float));
        CHECK(ggml_backend_graph_compute(cpu, big_g->gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(big_g->logits, out.data(), 0, out.size() * sizeof(float));
        for (float v : out) CHECK(v == 6.0f);
    }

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
        fill_step_masks_ref(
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
        fill_step_masks_ref(1, dummy.q_len, dummy.kv_total, model.dw.swa_window,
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

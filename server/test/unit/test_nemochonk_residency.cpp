// CPU-only unit tests for NemoChonk --swap-group / /v1/residency support:
//   - pure release-plan state transitions (single-GPU, dual-GPU split, 3rd vision GPU)
//   - NemochonkCache + NemochonkSnapshot round-trip across free/recreate
//   - NemochonkBatchEngine checkpoint survival & keepable invariants
//   - uninitialized NemochonkBackend residency/release/reinstate refusals

#include "CppUnitTestFramework.hpp"

#include "../../src/nemochonk/nemochonk_backend.h"
#include "../../src/nemochonk/nemochonk_batch_engine.h"
#include "../../src/nemochonk/nemochonk_cache.h"
#include "../../src/nemochonk/nemochonk_graph.h"
#include "../../src/nemochonk/nemochonk_internal.h"
#include "../../src/nemochonk/nemochonk_loader.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace luce::common;

namespace {

struct NemochonkResidencyFixture {};

NemoChonkWeights make_tiny_weights() {
    NemoChonkWeights w;
    w.n_layer = 2;
    w.n_embd = 256;
    w.n_vocab = 16;
    w.n_head = 1;
    w.n_head_kv = 1;
    w.n_embd_head_k = 256;
    w.n_embd_head_v = 256;
    w.indexer_n_head = 1;
    w.indexer_head_size = 128;
    w.indexer_top_k = 16;
    w.ssm_d_conv = 4;
    w.ssm_d_state = 128;
    w.ssm_n_group = 2;
    w.ssm_d_inner = 64 * 2;  // 128
    w.ssm_dt_rank = 2;
    w.ssm_householder = 3;
    w.layers.resize(2);
    w.layers[0].attn_kind = NemoChonkAttnKind::Attn;
    w.layers[1].attn_kind = NemoChonkAttnKind::Recr;
    w.mtp.present = false;
    return w;
}

std::vector<uint8_t> read_tensor_bytes(const ggml_tensor * t) {
    std::vector<uint8_t> out(ggml_nbytes(t));
    if (!out.empty()) ggml_backend_tensor_get(t, out.data(), 0, out.size());
    return out;
}

void fill_tensor_pattern(ggml_tensor * t, uint8_t seed) {
    std::vector<uint8_t> buf(ggml_nbytes(t));
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>((seed * 37u + i * 13u + (i >> 8)) & 0xFFu);
    }
    if (!buf.empty()) ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
}

}  // namespace

TEST_CASE(NemochonkResidencyFixture, plan_release_single_and_dual_gpu) {
    // Single-GPU release transitions.
    {
        NemochonkReleaseInput in;
        in.target_gpu = 0;
        in.expert_gpu = -1;
        in.vision_gpu = -1;
        in.held = NemochonkHeld::all;
        in.backend_loaded = true;

        const auto p_empty = nemochonk_plan_release(in, {});
        CHECK(p_empty.allowed && !p_empty.noop);
        CHECK(p_empty.next_held == NemochonkHeld::none);
        CHECK(p_empty.release_target && !p_empty.release_experts && !p_empty.keep_experts);

        const auto p_tgt = nemochonk_plan_release(in, {0});
        CHECK(p_tgt.allowed && !p_tgt.noop);
        CHECK(p_tgt.next_held == NemochonkHeld::none);
        CHECK(p_tgt.release_target && !p_tgt.keep_experts);

        const auto p_other = nemochonk_plan_release(in, {1});
        CHECK(p_other.allowed && p_other.noop && p_other.next_held == NemochonkHeld::all);

        in.held = NemochonkHeld::none;
        const auto p_again = nemochonk_plan_release(in, {0});
        CHECK(p_again.allowed && p_again.noop && p_again.next_held == NemochonkHeld::none);
    }

    // Dual-GPU monotonic transitions not covered by the live backend test below.
    {
        NemochonkReleaseInput in;
        in.target_gpu = 0;
        in.expert_gpu = 1;
        in.vision_gpu = -1;
        in.has_experts = true;
        in.backend_loaded = true;

        // Releasing target again or an unrelated GPU while holding only experts is a no-op.
        in.held = NemochonkHeld::experts;
        const auto p_rep = nemochonk_plan_release(in, {0});
        CHECK(p_rep.allowed && p_rep.noop && p_rep.next_held == NemochonkHeld::experts);

        const auto p_unrel = nemochonk_plan_release(in, {2});
        CHECK(p_unrel.allowed && p_unrel.noop && p_unrel.next_held == NemochonkHeld::experts);

        // Empty GPU list while holding experts drops to none.
        const auto p_exp_all = nemochonk_plan_release(in, {});
        CHECK(p_exp_all.allowed && !p_exp_all.noop);
        CHECK(p_exp_all.next_held == NemochonkHeld::none);
        CHECK(!p_exp_all.release_target && p_exp_all.release_experts);

        // From all, releasing expert GPU forces target release too (monotonic).
        in.held = NemochonkHeld::all;
        const auto p_force = nemochonk_plan_release(in, {1});
        CHECK(p_force.allowed && !p_force.noop);
        CHECK(p_force.next_held == NemochonkHeld::none);
        CHECK(p_force.release_target && p_force.release_experts && !p_force.keep_experts);
    }
}

TEST_CASE(NemochonkResidencyFixture, plan_release_vision_gpu_combinations) {
    // Vision on target GPU: released with target.
    {
        NemochonkReleaseInput in;
        in.target_gpu = 0;
        in.expert_gpu = 1;
        in.vision_gpu = 0;
        in.vision_on_separate_gpu = false;
        in.vision_resident = true;
        in.has_experts = true;
        in.held = NemochonkHeld::all;
        in.backend_loaded = true;
        const auto p = nemochonk_plan_release(in, {0});
        CHECK(p.allowed && !p.noop);
        CHECK(p.next_held == NemochonkHeld::experts);
        CHECK(p.release_vision);
    }
    // Vision on expert GPU: kept during target-only release, freed with experts.
    {
        NemochonkReleaseInput in;
        in.target_gpu = 0;
        in.expert_gpu = 1;
        in.vision_gpu = 1;
        in.vision_on_separate_gpu = false;
        in.vision_resident = true;
        in.has_experts = true;
        in.held = NemochonkHeld::all;
        in.backend_loaded = true;

        const auto p_tgt = nemochonk_plan_release(in, {0});
        CHECK(p_tgt.allowed && !p_tgt.noop);
        CHECK(p_tgt.next_held == NemochonkHeld::experts);
        CHECK(p_tgt.keep_experts);
        CHECK(!p_tgt.release_vision);

        in.held = NemochonkHeld::experts;
        const auto p_exp = nemochonk_plan_release(in, {1});
        CHECK(p_exp.allowed && !p_exp.noop);
        CHECK(p_exp.next_held == NemochonkHeld::none);
        CHECK(p_exp.release_experts);
        CHECK(p_exp.release_vision);
    }
    // Vision on 3rd separate GPU.
    {
        NemochonkReleaseInput in;
        in.target_gpu = 0;
        in.expert_gpu = 1;
        in.vision_gpu = 2;
        in.vision_on_separate_gpu = true;
        in.vision_resident = true;
        in.has_experts = true;
        in.held = NemochonkHeld::all;
        in.backend_loaded = true;

        // Release only the 3rd vision GPU.
        const auto p_vis = nemochonk_plan_release(in, {2});
        CHECK(p_vis.allowed && !p_vis.noop);
        CHECK(p_vis.next_held == NemochonkHeld::all);
        CHECK(!p_vis.release_target);
        CHECK(!p_vis.release_experts);
        CHECK(p_vis.release_vision);

        // Release target only: keep experts AND 3rd vision GPU.
        const auto p_tgt = nemochonk_plan_release(in, {0});
        CHECK(p_tgt.allowed && !p_tgt.noop);
        CHECK(p_tgt.next_held == NemochonkHeld::experts);
        CHECK(p_tgt.keep_experts);
        CHECK(!p_tgt.release_vision);

        // Release target + 3rd vision GPU: keep experts, drop vision.
        const auto p_both = nemochonk_plan_release(in, {0, 2});
        CHECK(p_both.allowed && !p_both.noop);
        CHECK(p_both.next_held == NemochonkHeld::experts);
        CHECK(p_both.keep_experts);
        CHECK(p_both.release_vision);

        // Release all: drop target, experts, and 3rd vision GPU.
        const auto p_all = nemochonk_plan_release(in, {});
        CHECK(p_all.allowed && !p_all.noop);
        CHECK(p_all.next_held == NemochonkHeld::none);
        CHECK(p_all.release_target);
        CHECK(p_all.release_experts);
        CHECK(p_all.release_vision);

        // Unrelated 4th GPU is a no-op.
        const auto p_other = nemochonk_plan_release(in, {3});
        CHECK(p_other.allowed && p_other.noop);
    }
}

TEST_CASE(NemochonkResidencyFixture, cpu_cache_snapshot_roundtrip_across_release) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    NemoChonkWeights w = make_tiny_weights();
    NemochonkCache cache;
    CHECK(create_nemochonk_cache(cpu, w, 256, cache));
    CHECK(cache.ctx != nullptr);
    CHECK(cache.buf != nullptr);
    CHECK(cache.n_layer == 2);
    CHECK(cache.n_attn == 1);
    CHECK(cache.n_recr == 1);
    CHECK(cache.n_vocab == 16);

    fill_tensor_pattern(cache.k[0], 11);
    fill_tensor_pattern(cache.v[0], 22);
    fill_tensor_pattern(cache.indexer_k[0], 33);
    fill_tensor_pattern(cache.state[1], 44);
    fill_tensor_pattern(cache.conv[1], 55);

    const std::vector<uint8_t> k_exp = read_tensor_bytes(cache.k[0]);
    const std::vector<uint8_t> v_exp = read_tensor_bytes(cache.v[0]);
    const std::vector<uint8_t> idx_exp = read_tensor_bytes(cache.indexer_k[0]);
    const std::vector<uint8_t> state_exp = read_tensor_bytes(cache.state[1]);
    const std::vector<uint8_t> conv_exp = read_tensor_bytes(cache.conv[1]);

    std::vector<float> logits(16);
    for (int i = 0; i < 16; ++i) logits[(size_t) i] = -3.5f + 0.5f * (float) i;

    const size_t est = nemochonk_snapshot_bytes_estimate(cache, 10);
    CHECK(est > 0);

    cache.cur_pos = 10;
    NemochonkSnapshot snap;
    CHECK(save_nemochonk_snapshot(cache, cpu, snap, logits.data(), (int) logits.size(), 7));
    CHECK(snap.ctx != nullptr);
    CHECK(snap.buf != nullptr);
    CHECK(snap.cur_pos == 10);
    CHECK(snap.last_tok == 7);
    CHECK(snap.logits == logits);

    // Free cache and verify all geometry/metadata is zeroed and guards reject safely.
    free_nemochonk_cache(cache);
    CHECK(cache.ctx == nullptr);
    CHECK(cache.buf == nullptr);
    CHECK(cache.n_layer == 0);
    CHECK(cache.n_attn == 0);
    CHECK(cache.n_recr == 0);
    CHECK(cache.n_vocab == 0);
    CHECK(cache.max_ctx == 0);
    CHECK(cache.max_ctx_pad == 0);
    CHECK(cache.mtp_max_ctx == 0);
    CHECK(cache.cur_pos == 0);

    CHECK(nemochonk_snapshot_bytes_estimate(cache, 10) == 0);
    CHECK(!restore_nemochonk_snapshot(snap, cache));
    NemochonkSnapshot adopted;
    CHECK(!adopt_nemochonk_snapshot(cache, snap.ctx, snap.buf, 10, 7, adopted));
    CHECK(adopted.ctx == nullptr);
    CHECK(adopted.buf == nullptr);

    // Recreate cache and restore bit-exact contents (compact snapshot stores rows [0..cur_pos)).
    CHECK(create_nemochonk_cache(cpu, w, 256, cache));
    CHECK(restore_nemochonk_snapshot(snap, cache));
    CHECK(cache.cur_pos == 10);
    const size_t kv_rows_bytes = (size_t) cache.cur_pos * cache.k[0]->nb[1];
    const size_t idx_rows_bytes = (size_t) cache.cur_pos * cache.indexer_k[0]->nb[1];
    CHECK(std::memcmp(read_tensor_bytes(cache.k[0]).data(), k_exp.data(), kv_rows_bytes) == 0);
    CHECK(std::memcmp(read_tensor_bytes(cache.v[0]).data(), v_exp.data(), kv_rows_bytes) == 0);
    CHECK(std::memcmp(read_tensor_bytes(cache.indexer_k[0]).data(), idx_exp.data(), idx_rows_bytes) == 0);
    CHECK(read_tensor_bytes(cache.state[1]) == state_exp);
    CHECK(read_tensor_bytes(cache.conv[1]) == conv_exp);

    // Adopting snap's ctx/buf succeeds after cache is recreated.
    ggml_context * raw_ctx = snap.ctx;
    ggml_backend_buffer_t raw_buf = snap.buf;
    snap.ctx = nullptr;
    snap.buf = nullptr;
    free_nemochonk_snapshot(snap);
    CHECK(adopt_nemochonk_snapshot(cache, raw_ctx, raw_buf, 10, 7, adopted));
    CHECK(adopted.cur_pos == 10);
    CHECK(adopted.last_tok == 7);
    CHECK(adopted.logits == logits);

    free_nemochonk_snapshot(adopted);
    free_nemochonk_cache(cache);
    ggml_backend_free(cpu);
}

TEST_CASE(NemochonkResidencyFixture, uninitialized_backend_refuses_residency_ops) {
    NemochonkBackendConfig cfg;
    cfg.device.gpu = 0;
    NemochonkBackend backend(cfg);

    const auto r = backend.residency();
    CHECK(!r.supported);
    CHECK(!r.reason.empty());
    CHECK(r.gpus.size() == 1);
    CHECK(r.gpus[0] == 0);
    CHECK(r.bytes.size() == 1);
    CHECK(r.bytes[0] == 0);

    std::string err;
    CHECK(!backend.release_gpus({}, err));
    CHECK(!err.empty());

    err.clear();
    CHECK(!backend.reinstate(err));
    CHECK(!err.empty());

    CHECK(backend.snapshot_bytes_estimate(16) == 0);
    CHECK(!backend.snapshot_save(0));
    CHECK(!backend.snapshot_adopt(0, nullptr, nullptr, 0, -1));
}

namespace luce::common {

struct NemochonkResidencyTestAccess {
    static void set_backends(NemochonkBackend & b, ggml_backend_t target,
                             ggml_backend_t expert, ggml_backend_t snap) {
        b.backend_ = target;
        b.expert_backend_ = expert;
        b.snap_backend_ = snap;
    }
    static void set_snap_backend(NemochonkBackend & b, ggml_backend_t snap) {
        b.snap_backend_ = snap;
    }
    static NemoChonkWeights & weights(NemochonkBackend & b) { return b.w_; }
    static NemochonkCache & cache(NemochonkBackend & b) { return b.cache_; }
    static NemochonkSlotStates & slot_states(NemochonkBackend & b) { return b.slot_states_; }
    static void set_slots(NemochonkBackend & b, int n_slots, int n_mtp_slots = 0) {
        b.n_slots_ = n_slots;
        b.n_mtp_slots_ = n_mtp_slots;
    }
    static void set_frozen_meta(NemochonkBackend & b, int max_ctx, size_t snap_bytes, bool has_expert_tier) {
        b.max_ctx_ = max_ctx;
        b.snapshot_bytes_ = snap_bytes;
        b.has_expert_tier_ = has_expert_tier;
    }
    static void set_held(NemochonkBackend & b, NemochonkHeld h) { b.held_ = h; }
    static void set_parked(NemochonkBackend & b, bool v) { b.parked_ = v; }
    static NemochonkHeld held(const NemochonkBackend & b) { return b.held_; }
    static std::unique_ptr<NemochonkBatchEngine> & batch_engine(NemochonkBackend & b) {
        return b.batch_engine_;
    }
    static void set_slot_prefill(NemochonkBatchEngine & e, int slot, int pos) {
        e.slots_[slot].prefill_pos = pos;
    }
    static std::vector<NemochonkBatchedWorkspace> & batched_workspaces(NemochonkBatchEngine & e) {
        return e.batched_ws_;
    }
};

}  // namespace luce::common

TEST_CASE(NemochonkResidencyFixture, cpu_batch_engine_checkpoint_and_keepable_invariants) {
    using Access = luce::common::NemochonkResidencyTestAccess;
    ggml_backend_t cpu_target = ggml_backend_cpu_init();
    ggml_backend_t cpu_expert = ggml_backend_cpu_init();
    ggml_backend_t cpu_snap = ggml_backend_cpu_init();
    REQUIRE(cpu_target && cpu_expert && cpu_snap);

    NemochonkBackendConfig cfg;
    cfg.device.gpu = 0;
    cfg.device.max_ctx = 256;
    cfg.expert_device = DevicePlacement{};
    cfg.expert_device->gpu = 1;
    NemochonkBackend backend(cfg);
    Access::set_backends(backend, cpu_target, cpu_expert, cpu_snap);

    auto & w = Access::weights(backend);
    w = make_tiny_weights();
    // Create synthetic target + expert weight tensors to verify keep_experts=true pointer clearing.
    w.ctx = ggml_init({ggml_tensor_overhead() * 8 + 4096, nullptr, true});
    REQUIRE(w.ctx != nullptr);
    ggml_tensor * t_target = ggml_new_tensor_1d(w.ctx, GGML_TYPE_F32, 32);
    ggml_tensor * t_expert = ggml_new_tensor_1d(w.ctx, GGML_TYPE_F32, 64);
    w.buf = ggml_backend_alloc_buffer(cpu_target, 4096);
    w.expert_buf = ggml_backend_alloc_buffer(cpu_expert, 4096);
    REQUIRE(w.buf && w.expert_buf);
    ggml_backend_tensor_alloc(w.buf, t_target, ggml_backend_buffer_get_base(w.buf));
    ggml_backend_tensor_alloc(w.expert_buf, t_expert, ggml_backend_buffer_get_base(w.expert_buf));
    w.kept_target_plan.valid = true;
    NemoChonkKeptTargetTensor kt;
    kt.tensor = t_target;
    w.kept_target_plan.target_tensors.push_back(kt);

    Access::set_slots(backend, 2, 0);
    REQUIRE(create_nemochonk_slot_states(cpu_target, w, 2, Access::slot_states(backend)));
    REQUIRE(create_nemochonk_cache(cpu_target, w, 256, Access::cache(backend),
                                   /*with_mtp=*/false, &Access::slot_states(backend), 0));
    const size_t snap_est = nemochonk_snapshot_bytes_estimate(Access::cache(backend), 1);
    Access::set_frozen_meta(backend, Access::cache(backend).max_ctx, snap_est, /*has_expert_tier=*/true);

    Access::batch_engine(backend) = std::make_unique<NemochonkBatchEngine>(backend);
    REQUIRE(Access::batch_engine(backend)->init(2, 0));
    auto & eng = *Access::batch_engine(backend);

    // Residency reports keepable={1} in Held::all.
    const auto r_all = backend.residency();
    CHECK(r_all.supported);
    CHECK((r_all.gpus == std::vector<int>{0, 1}));
    CHECK((r_all.keepable == std::vector<int>{1}));
    CHECK(r_all.released.empty());
    CHECK(r_all.bytes[0] > 0);
    CHECK(r_all.bytes[1] > 0);

    const size_t prefix_est_before = eng.estimate_prefix_store_bytes(10);
    CHECK(prefix_est_before > 0);

    // Admit slot 0 with a 10-token prompt, fill cache0 with distinct patterns, capture PrefixStore checkpoint.
    std::vector<int32_t> prompt(10, 5);
    std::vector<int32_t> prompt2(14, 5);
    SamplerCfg scfg;
    const auto adm = eng.admit(1, prompt, scfg);
    REQUIRE(adm.status == BatchEngine::AdmitResult::Status::admitted);
    const int slot = adm.slot;
    const int cap_pos = 10;
    Access::set_slot_prefill(eng, slot, cap_pos);
    auto & c0 = Access::cache(backend);
    c0.cur_pos = cap_pos;
    fill_tensor_pattern(c0.k[0], 71);
    fill_tensor_pattern(c0.v[0], 72);
    fill_tensor_pattern(c0.indexer_k[0], 73);
    fill_tensor_pattern(c0.state[1], 74);
    fill_tensor_pattern(c0.conv[1], 75);
    const auto k_exp = read_tensor_bytes(c0.k[0]);
    const auto v_exp = read_tensor_bytes(c0.v[0]);
    const auto idx_exp = read_tensor_bytes(c0.indexer_k[0]);
    const auto state_exp = read_tensor_bytes(c0.state[1]);
    const auto conv_exp = read_tensor_bytes(c0.conv[1]);

    PrefixCaptureTicket ticket;
    ticket.id = 9;
    ticket.checkpoint = {1, cap_pos};
    const auto cev = eng.capture_slot_prefix(slot, ticket);
    CHECK(cev.status == PrefixStoreEvent::Status::saved);
    CHECK(eng.prefix_checkpoint_restorable({1, cap_pos}));

    // Active slot blocks release_gpus.
    std::string err;
    CHECK(!backend.release_gpus({0}, err));
    CHECK(!err.empty());

    // Retire slot -> parked backend also refuses release_gpus.
    eng.retire(slot);
    Access::set_parked(backend, true);
    err.clear();
    CHECK(!backend.release_gpus({0}, err));
    CHECK(!err.empty());
    Access::set_parked(backend, false);

    // Target-only release keeps expert buffer and clears target tensor pointers.
    err.clear();
    CHECK(backend.release_gpus({0}, err));
    CHECK(Access::held(backend) == NemochonkHeld::experts);
    CHECK(w.buf == nullptr);
    CHECK(w.expert_buf == nullptr);
    CHECK(w.kept_expert_buf != nullptr);
    CHECK(t_target->buffer == nullptr && t_target->data == nullptr);
    CHECK(t_expert->buffer == w.kept_expert_buf && t_expert->data != nullptr);
    CHECK(eng.cache_count() == 0);
    CHECK(Access::slot_states(backend).buf == nullptr);

    // While released: keepable still includes 1, estimates & checkpoints survive, admit refuses cleanly.
    const auto r_exp = backend.residency();
    CHECK((r_exp.keepable == std::vector<int>{1}));
    CHECK((r_exp.released == std::vector<int>{0}));
    CHECK(r_exp.bytes[0] == 0);
    CHECK(r_exp.bytes[1] > 0);
    CHECK(eng.estimate_prefix_store_bytes(10) == prefix_est_before);
    CHECK(backend.snapshot_bytes_estimate(10) == snap_est);
    CHECK(eng.prefix_checkpoint_restorable({1, cap_pos}));
    const auto rep = backend.memory_report();
    CHECK(!rep.available);
    REQUIRE(rep.snapshots.size() == 1);
    CHECK(rep.snapshots[0].tokens == cap_pos);
    const auto bad_adm = eng.admit(2, prompt, scfg);
    CHECK(bad_adm.status == BatchEngine::AdmitResult::Status::failed);

    // Releasing expert GPU drops to Held::none, yet residency() keeps keepable={1} consistent.
    err.clear();
    CHECK(backend.release_gpus({1}, err));
    CHECK(Access::held(backend) == NemochonkHeld::none);
    CHECK(w.kept_expert_buf == nullptr);
    const auto r_none = backend.residency();
    CHECK((r_none.keepable == std::vector<int>{1}));
    CHECK((r_none.released == std::vector<int>{0, 1}));
    CHECK((r_none.bytes == std::vector<size_t>{0, 0}));

    // Recreate caches & reinstate batch engine -> admit_with_prefix restores bit-exact KV/recurrent rows.
    w = make_tiny_weights();
    REQUIRE(create_nemochonk_slot_states(cpu_target, w, 2, Access::slot_states(backend)));
    REQUIRE(create_nemochonk_cache(cpu_target, w, 256, Access::cache(backend),
                                   /*with_mtp=*/false, &Access::slot_states(backend), 0));
    REQUIRE(eng.reinstate_device_state());
    Access::set_held(backend, NemochonkHeld::all);
    PrefixStorePlan pplan;
    pplan.restore = {1, cap_pos};
    const auto radm = eng.admit_with_prefix(3, prompt2, scfg, pplan);
    REQUIRE(radm.status == BatchEngine::AdmitResult::Status::admitted);
    CHECK((radm.prefix_store.restored == PrefixStoreRef{1, cap_pos}));
    const auto & rc = eng.cache_at(radm.slot);
    const size_t kv_rows_bytes = (size_t) cap_pos * rc.k[0]->nb[1];
    const size_t idx_rows_bytes = (size_t) cap_pos * rc.indexer_k[0]->nb[1];
    CHECK(std::memcmp(read_tensor_bytes(rc.k[0]).data(), k_exp.data(), kv_rows_bytes) == 0);
    CHECK(std::memcmp(read_tensor_bytes(rc.v[0]).data(), v_exp.data(), kv_rows_bytes) == 0);
    CHECK(std::memcmp(read_tensor_bytes(rc.indexer_k[0]).data(), idx_exp.data(), idx_rows_bytes) == 0);
    CHECK(read_tensor_bytes(rc.state[1]) == state_exp);
    CHECK(read_tensor_bytes(rc.conv[1]) == conv_exp);
    eng.retire(radm.slot);

    // If kept_target_plan is invalid despite expert_buf existing, release_gpus({0}) demotes to Held::none.
    w.expert_buf = ggml_backend_alloc_buffer(cpu_expert, 1024);
    w.kept_target_plan.valid = false;
    err.clear();
    CHECK(backend.release_gpus({0}, err));
    CHECK(Access::held(backend) == NemochonkHeld::none);
    CHECK(w.expert_buf == nullptr && w.kept_expert_buf == nullptr);
}

TEST_CASE(NemochonkResidencyFixture, deferred_flush_failure_and_workspace_residency_accounting) {
    using Access = luce::common::NemochonkResidencyTestAccess;
    ggml_backend_t cpu_target = ggml_backend_cpu_init();
    ggml_backend_t cpu_snap = ggml_backend_cpu_init();
    REQUIRE(cpu_target && cpu_snap);

    NemochonkBackendConfig cfg;
    cfg.device.gpu = 0;
    cfg.device.max_ctx = 256;
    NemochonkBackend backend(cfg);
    Access::set_backends(backend, cpu_target, nullptr, cpu_snap);

    auto & w = Access::weights(backend);
    w = make_tiny_weights();
    w.ctx = ggml_init({ggml_tensor_overhead() * 4 + 4096, nullptr, true});
    REQUIRE(w.ctx != nullptr);
    w.buf = ggml_backend_alloc_buffer(cpu_target, 4096);
    REQUIRE(w.buf != nullptr);

    Access::set_slots(backend, 2, 0);
    REQUIRE(create_nemochonk_slot_states(cpu_target, w, 2, Access::slot_states(backend)));
    REQUIRE(create_nemochonk_cache(cpu_target, w, 256, Access::cache(backend),
                                   /*with_mtp=*/false, &Access::slot_states(backend), 0));
    Access::set_frozen_meta(backend, Access::cache(backend).max_ctx,
                            nemochonk_snapshot_bytes_estimate(Access::cache(backend), 1),
                            /*has_expert_tier=*/false);

    Access::batch_engine(backend) = std::make_unique<NemochonkBatchEngine>(backend);
    REQUIRE(Access::batch_engine(backend)->init(2, 0));
    auto & eng = *Access::batch_engine(backend);

    // Residency accounts for retained batched graph workspace buffers.
    const size_t base_target_bytes = backend.residency().bytes[0];
    {
        NemochonkBatchedWorkspace ws;
        ws.ctx = ggml_init({ggml_graph_overhead_custom(16, false) +
                            ggml_tensor_overhead() * 16 + 4096, nullptr, true});
        REQUIRE(ws.ctx != nullptr);
        ggml_cgraph * gf = ggml_new_graph_custom(ws.ctx, 16, false);
        ggml_tensor * a = ggml_new_tensor_1d(ws.ctx, GGML_TYPE_F32, 1024);
        ggml_tensor * b = ggml_scale(ws.ctx, a, 2.0f);
        ggml_build_forward_expand(gf, b);
        ws.gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_target));
        REQUIRE(ws.gallocr && ggml_gallocr_alloc_graph((ggml_gallocr_t) ws.gallocr, gf));
        const size_t ws_bytes = ggml_gallocr_get_buffer_size((ggml_gallocr_t) ws.gallocr, 0);
        REQUIRE(ws_bytes > 0);
        Access::batched_workspaces(eng).push_back(std::move(ws));
        CHECK(backend.residency().bytes[0] == base_target_bytes + ws_bytes);
        eng.clear_stable_graphs();
        CHECK(backend.residency().bytes[0] == base_target_bytes);
    }

    // Create an idle slot holding a live-deferred checkpoint.
    std::vector<int32_t> prompt(10, 9);
    SamplerCfg scfg;
    const auto adm = eng.admit(1, prompt, scfg);
    REQUIRE(adm.status == BatchEngine::AdmitResult::Status::admitted);
    const int slot = adm.slot;
    Access::set_slot_prefill(eng, slot, 10);
    auto & c0 = Access::cache(backend);
    c0.cur_pos = 10;
    PrefixCaptureTicket tk;
    tk.id = 1;
    tk.checkpoint = {1, 10};
    const auto ev = eng.capture_slot_prefix(slot, tk);
    REQUIRE(ev.status == PrefixStoreEvent::Status::saved);
    eng.retire(slot);
    REQUIRE(eng.prefix_checkpoint_restorable({1, 10}));

    // Simulate snapshot allocation failure: release_gpus must fail without
    // tearing down GPU caches or destroying the deferred checkpoint.
    Access::set_snap_backend(backend, nullptr);
    std::string err;
    CHECK(!backend.release_gpus({0}, err));
    CHECK(!err.empty());
    CHECK(Access::held(backend) == NemochonkHeld::all);
    CHECK(w.buf != nullptr);
    CHECK(Access::cache(backend).buf != nullptr);
    CHECK(eng.cache_count() == 2);
    CHECK(eng.prefix_checkpoint_restorable({1, 10}));

    // Once snapshot backend is available again, release_gpus flushes the
    // preserved deferred checkpoint to RAM and releases target state cleanly.
    Access::set_snap_backend(backend, cpu_snap);
    err.clear();
    CHECK(backend.release_gpus({0}, err));
    CHECK(Access::held(backend) == NemochonkHeld::none);
    CHECK(w.buf == nullptr);
    CHECK(eng.cache_count() == 0);
    CHECK(eng.prefix_checkpoint_restorable({1, 10}));
}

TEST_CASE(NemochonkResidencyFixture, batched_graph_failure_cleanup_and_gpu_mixed_logits) {
    // 1. CPU: verify failed direct ggml_gallocr_alloc_graph destroys ws
    // (including the poisoned gallocr whose node_allocs were recorded before
    // buffer allocation failed) and reports alloc_failed=true.
    {
        ggml_backend_t cpu = ggml_backend_cpu_init();
        REQUIRE(cpu != nullptr);
        NemoChonkWeights w = make_tiny_weights();
        w.hc_streams = 3;
        w.n_layer = 0;
        w.layers.clear();
        w.n_embd = 32;
        w.n_vocab = 16;
        w.backend = cpu;
        ggml_context * wctx = ggml_init({ggml_tensor_overhead() * 16 + 4096, nullptr, true});
        REQUIRE(wctx != nullptr);
        w.hc_head_read = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, 3);
        w.output_norm = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, w.n_embd);
        w.output = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, w.n_embd, w.n_vocab);

        NemochonkCache c0, c1;
        c0.max_ctx = 64;
        c0.max_ctx_pad = 64;
        c1.max_ctx = 64;
        c1.max_ctx_pad = 64;
        NemochonkSlotStates ss;
        ss.n_slots = 2;
        NemochonkBatchedWorkspace ws;
        ggml_backend_buffer_t tiny_buf = ggml_backend_alloc_buffer(cpu, 16);
        REQUIRE(tiny_buf != nullptr);
        ws.gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        REQUIRE(ws.gallocr != nullptr);
        ggml_gallocr_set_external_buffer((ggml_gallocr_t) ws.gallocr, 0, tiny_buf);

        NemochonkCache * caches[2] = {&c0, &c1};
        const int slot_ids[2] = {0, 1};
        const int positions[2] = {0, 0};
        std::vector<float> embed((size_t) (2 * w.n_embd), 0.1f);
        std::vector<float> logits, hidden;
        int32_t greedy[2] = {-1, -1};
        bool alloc_failed = false;
        CHECK(!nemochonk_graph_decode_batch(
            cpu, nullptr, nullptr, w, ss, caches, slot_ids, positions, 2,
            embed.data(), /*want_hidden=*/false, /*logits_row_mask=*/0,
            ws, logits, hidden, greedy, &alloc_failed));
        CHECK(alloc_failed);
        CHECK(ws.ctx == nullptr);
        CHECK(ws.gf == nullptr);
        CHECK(ws.gallocr == nullptr);
        CHECK(ws.sched == nullptr);
        CHECK(ws.batch_slots == 0);
        ggml_backend_buffer_free(tiny_buf);
        ggml_free(wctx);
        ggml_backend_free(cpu);
    }

    // 2. GPU: verify mixed greedy + sampled batched decode (split LM-head when
    // >=2 GPUs exist, direct otherwise) across changing logits_row_mask and
    // reordered slots on workspace reuse.
    const int n_gpu = ggml_backend_cuda_get_device_count();
    if (n_gpu <= 0) return;

    ggml_backend_t gpu0 = ggml_backend_cuda_init(0);
    REQUIRE(gpu0 != nullptr);
    ggml_backend_t gpu1 = (n_gpu >= 2) ? ggml_backend_cuda_init(1) : nullptr;

    constexpr int kEmbd = 32;
    constexpr int kVocabT = 10;
    constexpr int kVocabE = 6;
    constexpr int kVocab = kVocabT + kVocabE;

    NemoChonkWeights w;
    w.n_layer = 0;
    w.n_embd = kEmbd;
    w.n_vocab = kVocab;
    w.hc_streams = 3;
    w.rms_eps = 1e-5f;
    w.backend = gpu0;
    w.expert_backend = gpu1;

    ggml_context * wctx_t = ggml_init({ggml_tensor_overhead() * 16 + 4096, nullptr, true});
    REQUIRE(wctx_t != nullptr);
    w.hc_head_read = ggml_new_tensor_1d(wctx_t, GGML_TYPE_F32, 3);
    w.output_norm = ggml_new_tensor_1d(wctx_t, GGML_TYPE_F32, kEmbd);

    ggml_context * wctx_e = nullptr;
    ggml_backend_buffer_t wbuf_e = nullptr;
    if (gpu1) {
        w.vocab_target = kVocabT;
        w.vocab_expert = kVocabE;
        w.output_target = ggml_new_tensor_2d(wctx_t, GGML_TYPE_F32, kEmbd, kVocabT);
        wctx_e = ggml_init({ggml_tensor_overhead() * 8 + 4096, nullptr, true});
        REQUIRE(wctx_e != nullptr);
        w.output_expert = ggml_new_tensor_2d(wctx_e, GGML_TYPE_F32, kEmbd, kVocabE);
        wbuf_e = ggml_backend_alloc_ctx_tensors(wctx_e, gpu1);
        REQUIRE(wbuf_e != nullptr);
    } else {
        w.output = ggml_new_tensor_2d(wctx_t, GGML_TYPE_F32, kEmbd, kVocab);
    }
    ggml_backend_buffer_t wbuf_t = ggml_backend_alloc_ctx_tensors(wctx_t, gpu0);
    REQUIRE(wbuf_t != nullptr);

    const float hc_w[3] = {1.0f, 0.0f, 0.0f};
    const std::vector<float> gamma(kEmbd, 1.0f);
    std::vector<float> lm_w((size_t) (kVocab * kEmbd), 0.0f);
    for (int v = 0; v < kVocab; ++v) {
        for (int j = 0; j < kEmbd; ++j) {
            // Distinct non-trivial rows across both target [0..9] and expert [10..15] vocab.
            lm_w[(size_t) (v * kEmbd + j)] =
                ((v % kEmbd) == j ? 2.5f : 0.05f * std::sin((float) (v * 7 + j * 3)));
        }
    }
    ggml_backend_tensor_set(w.hc_head_read, hc_w, 0, sizeof(hc_w));
    ggml_backend_tensor_set(w.output_norm, gamma.data(), 0, gamma.size() * sizeof(float));
    if (gpu1) {
        ggml_backend_tensor_set(w.output_target, lm_w.data(), 0,
                                (size_t) (kVocabT * kEmbd) * sizeof(float));
        ggml_backend_tensor_set(w.output_expert, lm_w.data() + kVocabT * kEmbd, 0,
                                (size_t) (kVocabE * kEmbd) * sizeof(float));
    } else {
        ggml_backend_tensor_set(w.output, lm_w.data(), 0, lm_w.size() * sizeof(float));
    }

    auto ref_logits = [&](const float * emb) {
        double ss_sum = 0.0;
        for (int j = 0; j < kEmbd; ++j) ss_sum += (double) emb[j] * (double) emb[j];
        const float inv_rms = 1.0f / std::sqrt((float) (ss_sum / kEmbd) + w.rms_eps);
        std::vector<float> out(kVocab, 0.0f);
        for (int v = 0; v < kVocab; ++v) {
            float acc = 0.0f;
            for (int j = 0; j < kEmbd; ++j) {
                acc += lm_w[(size_t) (v * kEmbd + j)] * (emb[j] * inv_rms);
            }
            out[(size_t) v] = acc;
        }
        return out;
    };
    auto ref_argmax = [&](const std::vector<float> & lg) {
        int best = 0;
        for (int v = 1; v < kVocab; ++v) {
            if (lg[(size_t) v] > lg[(size_t) best]) best = v;
        }
        return best;
    };

    // 3 distinct embeddings whose argmaxes land in target (3), expert (13), target (7).
    std::vector<float> emb_by_slot[3];
    const int peaks[3] = {3, 13, 7};
    for (int s = 0; s < 3; ++s) {
        emb_by_slot[s].assign(kEmbd, 0.05f);
        emb_by_slot[s][(size_t) peaks[s]] = 4.0f;
    }

    NemochonkCache caches_storage[3];
    for (int s = 0; s < 3; ++s) {
        caches_storage[s].max_ctx = 64;
        caches_storage[s].max_ctx_pad = 64;
    }
    NemochonkSlotStates ss;
    ss.n_slots = 3;
    NemochonkBatchedWorkspace ws;

    struct Case {
        int slot_order[3];   // cache/slot order passed to graph
        int emb_order[3];    // which embedding sits in each batch row
        uint32_t mask;
        bool expect_reuse;
    };
    const Case cases[4] = {
        {{0, 1, 2}, {0, 1, 2}, 0b010u, false}, // initial build: row 1 sampled, rows 0 & 2 greedy
        {{0, 1, 2}, {0, 1, 2}, 0b101u, true},  // true workspace reuse with flipped logits_row_mask
        {{0, 1, 2}, {2, 0, 1}, 0b001u, true},  // true workspace reuse: canonical slot order, permuted rows
        {{2, 0, 1}, {2, 0, 1}, 0b011u, false}, // different cache order triggers clean rebuild
    };
    const ggml_cgraph * gf_first = nullptr;
    for (const Case & tc : cases) {
        NemochonkCache * caches[3] = {
            &caches_storage[tc.slot_order[0]],
            &caches_storage[tc.slot_order[1]],
            &caches_storage[tc.slot_order[2]],
        };
        const int positions[3] = {0, 1, 2};
        std::vector<float> embed((size_t) (3 * kEmbd));
        for (int r = 0; r < 3; ++r) {
            std::memcpy(embed.data() + (size_t) r * kEmbd,
                        emb_by_slot[tc.emb_order[r]].data(), kEmbd * sizeof(float));
        }
        std::vector<float> logits, hidden;
        int32_t greedy[3] = {-1, -1, -1};
        bool alloc_failed = false;
        REQUIRE(nemochonk_graph_decode_batch(
            gpu0, gpu1, nullptr, w, ss, caches, tc.slot_order, positions, 3,
            embed.data(), /*want_hidden=*/false, tc.mask,
            ws, logits, hidden, greedy, &alloc_failed));
        CHECK(!alloc_failed);
        if (!gf_first) {
            gf_first = ws.gf;
            REQUIRE(gf_first != nullptr);
        } else if (tc.expect_reuse) {
            CHECK(ws.gf == gf_first);
        }

        size_t sampled_row = 0;
        for (int r = 0; r < 3; ++r) {
            const std::vector<float> exp = ref_logits(emb_by_slot[tc.emb_order[r]].data());
            const int exp_best = ref_argmax(exp);
            CHECK(exp_best == peaks[tc.emb_order[r]]);
            CHECK(greedy[r] == exp_best);
            if ((tc.mask & (1u << r)) != 0) {
                REQUIRE(logits.size() >= (sampled_row + 1) * (size_t) kVocab);
                const float * got = logits.data() + sampled_row * (size_t) kVocab;
                for (int v = 0; v < kVocab; ++v) {
                    CHECK(std::fabs(got[v] - exp[(size_t) v]) < 1e-3f);
                }
                ++sampled_row;
            }
        }
        CHECK(logits.size() == sampled_row * (size_t) kVocab);
    }

    free_nemochonk_batched_workspace(ws, gpu0, gpu1);
    ggml_backend_buffer_free(wbuf_t);
    ggml_free(wctx_t);
    if (wbuf_e) ggml_backend_buffer_free(wbuf_e);
    if (wctx_e) ggml_free(wctx_e);
    if (gpu1) ggml_backend_free(gpu1);
    ggml_backend_free(gpu0);
}

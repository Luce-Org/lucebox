// Unit tests for the centralized MoE vs Dense/Hybrid-Dense batching templates:
//   - common/concurrency/batch_step_common.h
//   - common/concurrency/moe_batch_policy.h
//   - common/concurrency/dense_batch_policy.h
//   - SeqEngine contract conformance for both MoE and Dense template tracks.

#include "common/concurrency/batch_step_common.h"
#include "common/concurrency/dense_batch_policy.h"
#include "common/concurrency/moe_batch_policy.h"
#include "common/concurrency/paged_kv_pool.h"
#include "common/concurrency/seq_slot_manager.h"
#include "host_check.h"
#include "seq_engine_contract.h"

#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace luce::common;

static int g_checks = 0;

namespace {

void test_step_plan_validation_and_scratch() {
    PagedKvPool pool(/*physical_block_count=*/64, /*max_sequences=*/4, /*block_size=*/16);
    SeqSlotManager slots(pool, /*max_ctx=*/64);
    StepPlanScratch scratch;
    const SamplerCfg greedy{};

    // Admit slot 0 (move to decode) and slot 1 (leave in prefill), slot 2 (leave in prefill).
    const auto a0 = slots.admit(1, {10, 11}, greedy);
    const auto a1 = slots.admit(2, {20, 21, 22, 23}, greedy);
    const auto a2 = slots.admit(3, {30, 31, 32, 33}, greedy);
    CHECK(a0.status == SeqEngine::AdmitResult::Status::admitted && a0.slot == 0);
    CHECK(a1.status == SeqEngine::AdmitResult::Status::admitted && a1.slot == 1);
    CHECK(a2.status == SeqEngine::AdmitResult::Status::admitted && a2.slot == 2);

    const auto chunk0 = slots.append_prefill(0, 2);
    CHECK(chunk0.ok);
    slots.commit_prefill(0);
    CHECK(slots.slot(0).decoding());
    CHECK(slots.is_prefilling(1));
    CHECK(slots.is_prefilling(2));
    CHECK(!slots.is_active(3));

    const uint32_t free_before = pool.free_block_count();
    const int pos0_before = slots.slot(0).cur_pos;
    const int pos1_before = slots.slot(1).cur_pos;

    const StepPlanLimits limits{/*max_prefill_sequences=*/2,
                                /*max_prefill_tokens_per_sequence=*/4,
                                /*max_prefill_tokens_total=*/6,
                                /*prefill_allocation_quantum=*/2};
    constexpr int kVocab = 100;

    // Valid mixed plan.
    {
        SeqEngine::StepPlan valid;
        valid.decode = {{0, 42}};
        valid.prefills = {{1, 4}, {2, 2}};
        int prefill_total = -1;
        CHECK(validate_step_plan(valid, slots, limits, kVocab, scratch, &prefill_total) == nullptr);
        CHECK(prefill_total == 6);
        // Verify scratch capacity reuse across repeated calls.
        const uint8_t * seen_ptr = scratch.seen.data();
        const size_t seen_cap = scratch.seen.capacity();
        CHECK(validate_step_plan(valid, slots, limits, kVocab, scratch, &prefill_total) == nullptr);
        CHECK(scratch.seen.data() == seen_ptr && scratch.seen.capacity() == seen_cap);
    }

    // Exhaustive malformed plan rejection table.
    struct BadCase {
        const char * name;
        SeqEngine::StepPlan plan;
    };
    std::vector<BadCase> bad_cases = {
        {"missing_decoding_slot", {{}, {{1, 2}}}},
        {"duplicate_decode_slot", {{{0, 5}, {0, 6}}, {}}},
        {"decode_slot_negative", {{{-1, 5}}, {}}},
        {"decode_slot_oob", {{{4, 5}}, {}}},
        {"decode_token_negative", {{{0, -1}}, {}}},
        {"decode_token_oob_vocab", {{{0, kVocab}}, {}}},
        {"decode_on_prefill_slot", {{{1, 5}}, {}}},
        {"decode_on_free_slot", {{{3, 5}}, {}}},
        {"slot_in_both_decode_and_prefill", {{{0, 5}}, {{0, 1}}}},
        {"duplicate_prefill_slot", {{{0, 5}}, {{1, 2}, {1, 2}}}},
        {"prefill_slot_negative", {{{0, 5}}, {{-1, 2}}}},
        {"prefill_slot_oob", {{{0, 5}}, {{4, 2}}}},
        {"prefill_on_free_slot", {{{0, 5}}, {{3, 2}}}},
        {"prefill_zero_tokens", {{{0, 5}}, {{1, 0}}}},
        {"prefill_negative_tokens", {{{0, 5}}, {{1, -3}}}},
        {"prefill_exceeds_per_seq_cap", {{{0, 5}}, {{1, 5}}}},
        {"prefill_exceeds_total_cap", {{{0, 5}}, {{1, 4}, {2, 3}}}},
        {"prefill_exceeds_seq_cap", {{{0, 5}}, {{1, 1}, {2, 1}, {3, 1}}}},
        {"prefill_int_overflow_guard", {{{0, 5}}, {{1, std::numeric_limits<int>::max()}}}},
    };

    for (const BadCase & bc : bad_cases) {
        int prefill_total = 999;
        const char * err = validate_step_plan(
            bc.plan, slots, limits, kVocab, scratch, &prefill_total);
        CHECK(err != nullptr);
        CHECK(prefill_total == 0);
        // Must not mutate pool or slot state.
        CHECK(pool.free_block_count() == free_before);
        CHECK(slots.slot(0).cur_pos == pos0_before);
        CHECK(slots.slot(1).cur_pos == pos1_before);
        // reserve_decode helper must also reject and preserve pool free blocks.
        CHECK(!build_decode_reserve_growth(
            bc.plan, slots, limits, kVocab, scratch,
            [](size_t, const SeqEngine::StepInput &) { return 1; }));
        CHECK(pool.free_block_count() == free_before);
    }

    // Valid reserve growth build (e.g. speculative width W=4 for slot 0).
    {
        SeqEngine::StepPlan valid;
        valid.decode = {{0, 12}};
        CHECK(build_decode_reserve_growth(
            valid, slots, limits, kVocab, scratch,
            [](size_t, const SeqEngine::StepInput &) { return 4; }));
        CHECK(scratch.reserve_growth.size() == 4);
        CHECK(scratch.reserve_growth[0] == 4);
        CHECK(scratch.reserve_growth[1] == 0);
        CHECK(slots.reserve_decode(scratch.reserve_growth));
    }
}

void test_moe_split_minimization_policy() {
    // 1. Single GPU RDNA4: no split, 1 group up to 16 cols, wide invariant MMVQ above 8.
    {
        MoeSplitTopology topo;
        topo.has_expert_backend = false;
        topo.max_group_rows_single = 16;
        topo.rdna4_wide_mmvq = true;

        const MoeSplitPlan p4 = plan_moe_batch_split(topo, {/*B=*/4, /*R=*/1, 0, false, false});
        CHECK(!p4.split_moe_experts && !p4.use_multi_backend_sched && !p4.split_lm_head);
        CHECK(p4.n_groups == 1 && p4.mmvq_invariant_max_ncols == 0);

        const MoeSplitPlan p10 = plan_moe_batch_split(topo, {/*B=*/10, /*R=*/1, 0, false, false});
        CHECK(!p10.split_moe_experts && !p10.use_multi_backend_sched);
        CHECK(p10.n_groups == 1 && p10.mmvq_invariant_max_ncols == 16);
    }

    // 2. Classic expert offload (e.g. Flash-Next 120B across R9700 + Strix Halo):
    // routed experts live only on expert_backend; B >= 2 interleaves >= 2 groups.
    {
        MoeSplitTopology topo;
        topo.has_expert_backend = true;
        topo.expert_offload = true;
        topo.has_lm_head_tail = true;
        topo.lm_head_split_max_cols = 8;
        topo.max_group_rows_offload = 4;

        const MoeSplitPlan p2 = plan_moe_batch_split(topo, {/*B=*/2, /*R=*/1, 4, false, false});
        CHECK(p2.split_moe_experts && p2.use_multi_backend_sched && p2.split_lm_head);
        CHECK(p2.n_groups == 2);

        const MoeSplitPlan p10 = plan_moe_batch_split(topo, {/*B=*/10, /*R=*/1, 10, false, false});
        CHECK(p10.split_moe_experts && p10.use_multi_backend_sched);
        CHECK(!p10.split_lm_head);  // 10 > Q8_0 8-col limit
        CHECK(p10.n_groups == 3);   // ceil(10 / 4)
    }

    // 3. Replica split (Qwen4-35B-A3B R9700 + Strix Halo, Q6_K LM head up to 16 cols):
    {
        MoeSplitTopology topo;
        topo.has_expert_backend = true;
        topo.replica_split = true;
        topo.has_lm_head_tail = true;
        topo.replica_min_tokens = 3;
        topo.remote_kv_split_min_rows = 0;  // pin batched MoE to primary when remote KV > 0
        topo.max_group_rows_single = 16;
        topo.lm_head_split_max_cols = 16;
        topo.rdna4_wide_mmvq = true;

        // Solo T=1 decode with local KV: zero cross-GPU hops.
        const MoeSplitPlan solo1 = plan_moe_batch_split(topo, {/*B=*/1, /*R=*/1, 0, false, false});
        CHECK(!solo1.split_moe_experts && !solo1.use_multi_backend_sched && !solo1.split_lm_head);
        CHECK(solo1.n_groups == 1);

        // Solo MTP verify (B=1, R=7, T=7 >= 3): replica split active for bandwidth!
        const MoeSplitPlan solo_mtp = plan_moe_batch_split(topo, {/*B=*/1, /*R=*/7, 4, /*is_verify=*/true, false});
        CHECK(solo_mtp.split_moe_experts && solo_mtp.use_multi_backend_sched && solo_mtp.split_lm_head);
        CHECK(solo_mtp.n_groups == 1);

        // 10-user batched decode (B=10, R=1) with 10/10 remote attention layers on Strix Halo:
        // MUST pin batched MoE to GPU 0 (~5x fewer cross-GPU splits: ~100 -> ~20!),
        // keep multi-backend sched active for remote attention, keep LM-head split independent,
        // and use 1 group + 16-col invariant MMVQ.
        const MoeSplitPlan batch10_remote = plan_moe_batch_split(topo, {/*B=*/10, /*R=*/1, 10, false, false});
        CHECK(!batch10_remote.split_moe_experts);
        CHECK(batch10_remote.use_multi_backend_sched);
        CHECK(batch10_remote.split_lm_head);
        CHECK(batch10_remote.n_groups == 1);
        CHECK(batch10_remote.mmvq_invariant_max_ncols == 16);

        // 10-user batched decode with 0 remote attention layers: replica split stays active.
        const MoeSplitPlan batch10_local = plan_moe_batch_split(topo, {/*B=*/10, /*R=*/1, 0, false, false});
        CHECK(batch10_local.split_moe_experts);
        CHECK(batch10_local.use_multi_backend_sched);
        CHECK(batch10_local.split_lm_head);

        // Optional high-row verify threshold when remote KV is present:
        // B=4, R=1 (4 rows < 16) pins MoE; B=4, R=4 (16 rows >= 16) enables replica split.
        topo.remote_kv_split_min_rows = 16;
        const MoeSplitPlan batch4_decode = plan_moe_batch_split(topo, {/*B=*/4, /*R=*/1, 10, false, false});
        CHECK(!batch4_decode.split_moe_experts);
        const MoeSplitPlan batch4_verify = plan_moe_batch_split(topo, {/*B=*/4, /*R=*/4, 10, /*is_verify=*/true, false});
        CHECK(batch4_verify.split_moe_experts);

        // Explicit overrides take precedence.
        const MoeSplitPlan forced_split = plan_moe_batch_split(
            topo, {/*B=*/4, /*R=*/1, 10, false, false, MoeSplitOverride::force_split_experts});
        CHECK(forced_split.split_moe_experts);
        const MoeSplitPlan forced_pin = plan_moe_batch_split(
            topo, {/*B=*/4, /*R=*/4, 0, true, false, MoeSplitOverride::force_pin_primary});
        CHECK(!forced_pin.split_moe_experts);
    }

    CHECK(moe_split_within_budget(20, 24));
    CHECK(!moe_split_within_budget(100, 24));
    CHECK(!moe_split_within_budget(-1, 24));
}

void test_ragged_slot_mask_layout() {
    // Mixed dense + QSA slots: QSA slots take 0 bytes; dense slots align to 64
    // while keeping their exact solo spans.
    const std::vector<int64_t> spans = {256, -4096, 300, -8192, 512};
    const RaggedSlotMaskLayout layout = build_ragged_slot_mask_layout(spans);
    CHECK(layout.has_masks());
    CHECK(layout.dense_slots == 3);
    CHECK(layout.offsets.size() == 5);
    CHECK(layout.offsets[0] == 0 && layout.slot_spans[0] == 256);
    CHECK(layout.offsets[1] == -1 && layout.slot_spans[1] == 0);
    CHECK(layout.offsets[2] == 256 && layout.slot_spans[2] == 300);
    CHECK(layout.offsets[3] == -1 && layout.slot_spans[3] == 0);
    CHECK(layout.offsets[4] == 256 + 320 && layout.slot_spans[4] == 512);
    CHECK(layout.total_elems == 256 + 320 + 512);
    // Strict savings vs padded 2-D [max_span=512, 5] = 2560 elems.
    CHECK(layout.total_elems < 512 * 5);

    // O(1) metadata input budget stays far under GGML_SCHED_MAX_SPLIT_INPUTS (30)
    // even at 16 concurrent slots.
    const std::vector<int64_t> sixteen(16, 2048);
    const RaggedSlotMaskLayout layout16 = build_ragged_slot_mask_layout(sixteen);
    CHECK(layout16.dense_slots == 16);
    CHECK(layout16.packed_metadata_inputs(/*n_groups=*/1, /*has_qsa=*/true) == 6);
    CHECK(layout16.fits_split_input_limit(/*n_groups=*/1, /*has_qsa=*/true));

    // All-QSA batch: 0 mask bytes allocated.
    const std::vector<int64_t> all_qsa = {-4096, -8192, -16384};
    const RaggedSlotMaskLayout qsa_layout = build_ragged_slot_mask_layout(all_qsa);
    CHECK(!qsa_layout.has_masks());
    CHECK(qsa_layout.total_elems == 0 && qsa_layout.dense_slots == 0);
    CHECK(qsa_layout.packed_metadata_inputs(/*n_groups=*/1, /*has_qsa=*/true) == 5);

    // Reusable staging buffers retain capacity across steps.
    RaggedSlotMetaStaging staging;
    staging.resize_for(16, layout16);
    const size_t mask_cap = staging.mask_f16.capacity();
    staging.resize_for(5, layout);
    CHECK(staging.kv_rows.size() == 5);
    CHECK(staging.mask_f16.size() == static_cast<size_t>(layout.total_elems));
    CHECK(staging.mask_f16.capacity() == mask_cap);
}

void test_moe_spec_policies() {
    // <= 4 slots: all slots keep MTP.
    for (int s = 0; s < 4; ++s) {
        CHECK(MoeSpecBufferPolicy::slot_keeps_mtp(s, 4));
    }
    CHECK(MoeSpecBufferPolicy::slot_mtp_draft_cap(0, 4, 7, 4) == 7);
    CHECK(MoeSpecBufferPolicy::slot_mtp_draft_cap(1, 4, 7, 4) == 3);

    // 10 slots: only Slot 0 keeps full solo MTP; Slots 1..9 skip MTP buffers.
    CHECK(MoeSpecBufferPolicy::slot_keeps_mtp(0, 10));
    CHECK(MoeSpecBufferPolicy::slot_mtp_draft_cap(0, 10, 7, 4) == 7);
    for (int s = 1; s < 10; ++s) {
        CHECK(!MoeSpecBufferPolicy::slot_keeps_mtp(s, 10));
        CHECK(MoeSpecBufferPolicy::slot_mtp_draft_cap(s, 10, 7, 4) == 0);
    }

    // EWMA verify-vs-plain throughput arbiter.
    MoeBatchedSpecArbiter arbiter(/*max_slots=*/4, /*decay=*/0.9, /*explore=*/8, /*verify_first=*/2);
    // First 2 steps probe verify.
    CHECK(arbiter.verify_pays(2));
    arbiter.record(2, /*verify=*/true, 6.0, 0.05);   // 120 tok/s
    CHECK(arbiter.verify_pays(2));
    arbiter.record(2, /*verify=*/true, 6.0, 0.05);
    // Next step probes plain baseline.
    CHECK(!arbiter.verify_pays(2));
    arbiter.record(2, /*verify=*/false, 2.0, 0.04);  // 50 tok/s
    // Verify wins (120 > 50).
    CHECK(arbiter.verify_pays(2));
    // Advance to exploration step (steps == 7 -> 7 % 8 == 7 flips to explore plain).
    for (int i = 0; i < 4; ++i) arbiter.record(2, /*verify=*/true, 6.0, 0.05);
    CHECK(!arbiter.verify_pays(2));
    // Forced modes override measurement.
    arbiter.set_mode(MoeBatchedSpecArbiter::Mode::plain);
    CHECK(!arbiter.verify_pays(2));
    arbiter.set_mode(MoeBatchedSpecArbiter::Mode::verify);
    CHECK(arbiter.verify_pays(2));
}

void test_dense_batch_policy() {
    DenseStepLimitsConfig cfg;
    cfg.max_prefills = 8;
    cfg.idle_prefill_chunk = 2048;
    cfg.mixed_prefill_chunk = 512;
    cfg.idle_prefill_tokens = 4096;
    cfg.mixed_prefill_tokens = 2048;
    cfg.long_mixed_prefill_tokens = 4096;
    cfg.prefill_quantum = 512;
    cfg.mixed_prefill_time_share = 0.5;
    cfg.time_share_prompt_tokens = 8192;

    const StepPlanLimits idle = plan_dense_step_limits(cfg, /*decode_rows=*/0, false);
    CHECK(idle.max_prefill_sequences == 8);
    CHECK(idle.max_prefill_tokens_per_sequence == 2048);
    CHECK(idle.max_prefill_tokens_total == 4096);
    CHECK(idle.prefill_time_share == 1.0);

    const StepPlanLimits mixed_short = plan_dense_step_limits(cfg, /*decode_rows=*/3, false);
    CHECK(mixed_short.max_prefill_tokens_per_sequence == 512);
    CHECK(mixed_short.max_prefill_tokens_total == 2048);
    CHECK(mixed_short.prefill_time_share == 0.5);

    const StepPlanLimits mixed_long = plan_dense_step_limits(cfg, /*decode_rows=*/3, true);
    CHECK(mixed_long.max_prefill_tokens_total == 4096);

    const size_t cap = dense_max_packed_embed_rows(cfg, /*slot_count=*/10);
    CHECK(cap == 4096u + static_cast<size_t>(chain_decode_bucket_width(10)));

    // Weight-amortized batch shape planning.
    const DenseBatchShape decode_only = plan_dense_batch_shape(/*live_decode=*/5, 0, 0);
    CHECK(decode_only.with_decode && !decode_only.with_prefill);
    CHECK(decode_only.decode_bucket == 6);
    CHECK(decode_only.n_total == 6 && decode_only.gather_rows == 0);
    CHECK(decode_only.decode_row0 == 0 && decode_only.argmax_rows == 6);

    const DenseBatchShape mixed = plan_dense_batch_shape(/*live_decode=*/5, 1024, 2);
    CHECK(mixed.with_decode && mixed.with_prefill);
    CHECK(mixed.decode_bucket == 6 && mixed.n_total == 1030);
    CHECK(mixed.gather_rows == 8 && mixed.decode_row0 == 2 && mixed.argmax_rows == 8);
    CHECK(mixed.fits_embed_cap(cap));

    const DenseBatchShape prefill_no_commit = plan_dense_batch_shape(0, 512, 0);
    CHECK(!prefill_no_commit.with_decode && prefill_no_commit.with_prefill);
    CHECK(prefill_no_commit.gather_rows == 1 && prefill_no_commit.argmax_rows == 1);

    // Dense speculative width policy.
    const auto widths = DenseSpecBatchPolicy::normalize_verify_widths(16);
    CHECK(widths == (std::vector<int>{4, 6, 8, 16}));
    CHECK(DenseSpecBatchPolicy::resolve_batched_draft_cap(8, 16, 8, widths) == 8);
    CHECK(DenseSpecBatchPolicy::resolve_batched_draft_cap(1, 16, 8, widths) == 0);
    CHECK(DenseSpecBatchPolicy::resolve_batched_draft_cap(8, 16, 7, widths) == 0);
    CHECK(DenseSpecBatchPolicy::draft_width(1, 16, 8) == 16);
    CHECK(DenseSpecBatchPolicy::draft_width(2, 16, 8) == 8);
    CHECK(DenseSpecBatchPolicy::draft_width(std::vector<uint8_t>{1, 0, 1}, 16, 8) == 8);
}

// Minimal template-backed fake engines to exercise SeqEngine contract end-to-end.
class TemplateBackedFakeEngine final : public SeqEngine {
public:
    enum class Kind { moe, dense };

    TemplateBackedFakeEngine(Kind kind, int n_slots, int max_ctx, int n_vocab)
        : kind_(kind),
          n_vocab_(n_vocab),
          pool_(static_cast<uint32_t>(n_slots * ((max_ctx + 15) / 16)),
                static_cast<uint32_t>(n_slots), 16),
          slots_(pool_, max_ctx),
          arbiter_(n_slots) {}

    int slot_count() const override { return slots_.slot_count(); }
    int max_context() const override { return slots_.max_context(); }
    KvPoolTokens kv_pool_tokens() const override { return slots_.kv_pool_tokens(); }

    AdmitResult admit(uint64_t request_id, const std::vector<int32_t> & prompt,
                      const SamplerCfg & sampler) override {
        return slots_.admit(request_id, prompt, sampler);
    }

    StepPlanLimits step_plan_limits(int decode_rows) const override {
        if (kind_ == Kind::dense) {
            return plan_dense_step_limits(
                dense_cfg_, decode_rows,
                slots_.has_prefill_prompt_at_least(dense_cfg_.long_prefill_threshold));
        }
        const int avail = std::max(0, slot_count() - decode_rows);
        return {std::min(avail, 2), 4, std::min(avail, 2) * 4, 2};
    }

    bool reserve_decode(const StepPlan & plan) override {
        const StepPlanLimits limits = step_plan_limits(static_cast<int>(plan.decode.size()));
        if (!build_decode_reserve_growth(
                plan, slots_, limits, n_vocab_, scratch_,
                [](size_t, const StepInput &) { return 1; })) {
            return false;
        }
        return slots_.reserve_decode(scratch_.reserve_growth);
    }

    StepResult step(const StepPlan & plan) override {
        StepResult result;
        const StepPlanLimits limits = step_plan_limits(static_cast<int>(plan.decode.size()));
        int planned_prefill = 0;
        if (const char * err = validate_step_plan(
                plan, slots_, limits, n_vocab_, scratch_, &planned_prefill)) {
            result.error = err;
            return result;
        }
        if (plan.decode.empty() && plan.prefills.empty()) return result;

        if (kind_ == Kind::moe) {
            MoeSplitTopology topo;
            topo.has_expert_backend = true;
            topo.replica_split = true;
            const auto sp = plan_moe_batch_split(
                topo, {static_cast<int>(plan.decode.size()), 1, 10, false, false});
            (void)sp;
        } else {
            const auto shape = plan_dense_batch_shape(
                static_cast<int>(plan.decode.size()), planned_prefill, 0);
            (void)shape;
        }

        for (const StepInput & in : plan.decode) {
            const auto app = slots_.append_token(in.slot, in.token);
            if (!app.ok) {
                result.decode.push_back({in.slot, -1, true, "append failed"});
                continue;
            }
            slots_.commit_step(in.slot);
            result.decode.push_back({in.slot, (in.token + 1) % n_vocab_, false, {}});
        }
        for (const PrefillSlice & s : plan.prefills) {
            const SeqSlot & before = slots_.slot(s.slot);
            const int take = std::min(s.max_tokens, before.prompt_len - before.cur_pos);
            const auto chunk = slots_.append_prefill(s.slot, take);
            if (!chunk.ok) {
                result.prefills.push_back({s.slot, PrefillOutput::Status::failed, -1, "prefill failed"});
                continue;
            }
            const bool done = slots_.slot(s.slot).cur_pos == slots_.slot(s.slot).prompt_len;
            if (done) {
                slots_.commit_prefill(s.slot);
                result.prefills.push_back({s.slot, PrefillOutput::Status::completed, 7, {}});
            } else {
                result.prefills.push_back({s.slot, PrefillOutput::Status::advanced, -1, {}});
            }
        }
        return result;
    }

    void retire(int slot) override { slots_.retire(slot); }
    bool token_is_eos(int32_t token) const override { return token == 2; }

private:
    Kind kind_;
    int n_vocab_;
    PagedKvPool pool_;
    SeqSlotManager slots_;
    StepPlanScratch scratch_;
    MoeBatchedSpecArbiter arbiter_;
    DenseStepLimitsConfig dense_cfg_;
};

void test_seq_engine_contract_for_both_tracks() {
    TemplateBackedFakeEngine moe_engine(TemplateBackedFakeEngine::Kind::moe, 2, 64, 128);
    const auto moe_violations = check_seq_engine_contract(moe_engine);
    CHECK(moe_violations.empty());

    TemplateBackedFakeEngine dense_engine(TemplateBackedFakeEngine::Kind::dense, 2, 64, 128);
    const auto dense_violations = check_seq_engine_contract(dense_engine);
    CHECK(dense_violations.empty());
}

}  // namespace

int main() {
    test_step_plan_validation_and_scratch();
    test_moe_split_minimization_policy();
    test_ragged_slot_mask_layout();
    test_moe_spec_policies();
    test_dense_batch_policy();
    test_seq_engine_contract_for_both_tracks();
    std::printf("test_batching_templates: %d checks passed\n", g_checks);
    return 0;
}

// Malformed-sidecar coverage for the dense mix (dmix) entry rules.
//
// The two rules under test were missing while p4mix and gumix already had them:
//
//   mode > 1     the kernels branch on mode != 0, so an unrecognised future mode decoded as
//                adaptive against a codebook that means something else -- wrong output, no
//                diagnostic.
//   duplicates   the loader documents exact-once coverage per tensor, but a second entry for
//                the same (layer, class) silently replaced the first registration: the later
//                codebook won and the earlier one leaked.
//
// Both are content-dependent failures that a well-formed fixture never triggers, which is
// why they survived. The rules live in ds4_dmix_entry_reject_reason so the parser and this
// test share one definition -- the parser reads from a FILE*, and covering each case through
// it would need a hand-forged sidecar on disk per case.

#include "CppUnitTestFramework.hpp"
#include "common/moe_hybrid_placement.h"
#include "ggml.h"
#include "ggml-luce-lutvq.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// C linkage: the rules themselves sit in the loader's anonymous namespace (internal linkage,
// correct for the parser); a thin extern "C" wrapper there is what makes them reachable here
// without a second copy of the rules that could drift.
extern "C" const char * ds4_dmix_entry_reject_reason(
    uint32_t layer, uint32_t cls, uint32_t qtype, uint32_t nslices,
    uint32_t C, uint32_t K, uint8_t mode,
    uint32_t n_layers, bool already_covered);
extern "C" bool ds4_should_keep_lutvq_signs_for_plan(
    bool load_output, bool skip_expert_tensors, bool expert_metadata_only);
extern "C" bool ds4_should_upload_lutvq_signs_for_plan(
    bool load_output, bool skip_expert_tensors, bool expert_metadata_only);
extern "C" bool ds4_moe_owner_allows_aligned_ids(
    int gate_type, int up_type, int gate_up_type, int down_type);

using namespace CppUnitTestFramework;

namespace {
struct Ds4DmixEntryValidationFixture : CommonFixture {
    using CommonFixture::CommonFixture;
};

constexpr uint32_t Q105 = 105, Q106 = 106;
constexpr uint32_t N_LAYERS = 43;

// A well-formed qtype-106 entry: C=2, K=4. 105 wants K=8.
const char * ok106(uint8_t mode = 1, bool dup = false) {
    return ds4_dmix_entry_reject_reason(0, 0, Q106, 16, 2, 4, mode, N_LAYERS, dup);
}
}  // namespace

TEST_CASE(Ds4DmixEntryValidationFixture, rejects_malformed_dmix_entries) {
    // Baseline: a valid entry is accepted, so the rejections below are attributable.
    CHECK(ok106() == nullptr);
    CHECK(ds4_dmix_entry_reject_reason(42, 4, Q105, 4096, 2, 8, 0, N_LAYERS, false) == nullptr);

    // THE TWO REGRESSIONS.
    CHECK(ok106(/*mode=*/2) != nullptr);
    CHECK(ok106(/*mode=*/255) != nullptr);
    CHECK(ok106(/*mode=*/1, /*dup=*/true) != nullptr);
    // Both valid modes remain accepted -- the bound must not be off by one.
    CHECK(ok106(/*mode=*/0) == nullptr);
    CHECK(ok106(/*mode=*/1) == nullptr);

    // Pre-existing rules, kept covered so the extraction did not drop any of them.
    CHECK(ds4_dmix_entry_reject_reason(N_LAYERS, 0, Q106, 16, 2, 4, 1, N_LAYERS, false) != nullptr);
    CHECK(ds4_dmix_entry_reject_reason(0, 5, Q106, 16, 2, 4, 1, N_LAYERS, false) != nullptr);
    CHECK(ds4_dmix_entry_reject_reason(0, 0, 107, 16, 2, 4, 1, N_LAYERS, false) != nullptr);
    CHECK(ds4_dmix_entry_reject_reason(0, 0, Q105, 16, 2, 4, 1, N_LAYERS, false) != nullptr);
    CHECK(ds4_dmix_entry_reject_reason(0, 0, Q106, 16, 2, 8, 1, N_LAYERS, false) != nullptr);
    CHECK(ds4_dmix_entry_reject_reason(0, 0, Q106, 16, 3, 4, 1, N_LAYERS, false) != nullptr);
    CHECK(ds4_dmix_entry_reject_reason(0, 0, Q106, 0, 2, 4, 1, N_LAYERS, false) != nullptr);
    CHECK(ds4_dmix_entry_reject_reason(0, 0, Q106, 4097, 2, 4, 1, N_LAYERS, false) != nullptr);

}

TEST_CASE(Ds4DmixEntryValidationFixture, retains_lutvq_q256_signs_for_resident_plans) {
    // Full monolithic load: keep and upload q256_signs.
    CHECK(ds4_should_keep_lutvq_signs_for_plan(/*load_output=*/true, /*skip_experts=*/false, /*meta_only=*/false));
    CHECK(ds4_should_upload_lutvq_signs_for_plan(/*load_output=*/true, /*skip_experts=*/false, /*meta_only=*/false));
    // Layer-split shard with resident experts and no output head: must STILL keep & upload signs!
    CHECK(ds4_should_keep_lutvq_signs_for_plan(/*load_output=*/false, /*skip_experts=*/false, /*meta_only=*/false));
    CHECK(ds4_should_upload_lutvq_signs_for_plan(/*load_output=*/false, /*skip_experts=*/false, /*meta_only=*/false));
    // Hybrid dense-only partial load: skip global signs (hybrid reads from mmap & uploads per owner).
    CHECK(!ds4_should_keep_lutvq_signs_for_plan(/*load_output=*/true, /*skip_experts=*/true, /*meta_only=*/false));
    CHECK(!ds4_should_upload_lutvq_signs_for_plan(/*load_output=*/true, /*skip_experts=*/true, /*meta_only=*/false));
    // Expert-metadata-only probe: never uploads.
    CHECK(!ds4_should_keep_lutvq_signs_for_plan(/*load_output=*/true, /*skip_experts=*/false, /*meta_only=*/true));
    CHECK(!ds4_should_upload_lutvq_signs_for_plan(/*load_output=*/true, /*skip_experts=*/false, /*meta_only=*/true));
}

TEST_CASE(Ds4DmixEntryValidationFixture, exact_per_expert_budget_fitting_handles_variable_modes) {
    // Two layers x 4 experts where experts 0,1 are heavy (4 bpw = 400 B) and experts 2,3 are light (1 bpw = 100 B).
    // Average would estimate 250 B/expert (500 B for 2 primary experts), underestimating heavy experts [0,1] (800 B)!
    // fit_budgets_exact must demote based on actual per-expert byte costs.
    luce::common::MoeExpertOwnership own;
    CHECK(own.init(/*layers=*/2, /*experts=*/4, luce::common::MoeExpertOwnership::Secondary));
    own.set(0, 0, luce::common::MoeExpertOwnership::Primary);
    own.set(0, 1, luce::common::MoeExpertOwnership::Primary);
    own.set(1, 0, luce::common::MoeExpertOwnership::Primary);
    own.set(1, 1, luce::common::MoeExpertOwnership::Primary);

    const std::vector<uint64_t> exact_bytes = {
        400, 400, 100, 100,
        400, 400, 100, 100,
    };
    // Primary budget 1000 fits at most 2 heavy experts (800 B <= 1000 B); secondary budget 1200 fits the rest.
    std::string err;
    CHECK(own.fit_budgets_exact(exact_bytes, /*primary=*/1000, /*secondary=*/1200, nullptr, &err));
    CHECK(own.bytes_exact(luce::common::MoeExpertOwnership::Primary, exact_bytes) <= 1000u);
    CHECK(own.bytes_exact(luce::common::MoeExpertOwnership::Secondary, exact_bytes) <= 1200u);
    CHECK(own.count(luce::common::MoeExpertOwnership::Stream) == 0);
    CHECK(own.count(luce::common::MoeExpertOwnership::Primary) == 2);
}

TEST_CASE(Ds4DmixEntryValidationFixture, exact_per_expert_budget_fitting_promotes_secondary_to_primary_on_overflow) {
    // Two layers x 4 experts (100 B each = 800 B total). Placement requests only 2 primary (200 B)
    // while primary budget is 400 B (+200 B spare) and secondary budget is 400 B (secondary wants 600 B).
    const std::vector<uint64_t> exact_bytes(8, 100u);
    {
        // Default promote_to_primary=false keeps legacy behavior: secondary overflow demotes to stream.
        luce::common::MoeExpertOwnership own;
        CHECK(own.init(/*layers=*/2, /*experts=*/4, luce::common::MoeExpertOwnership::Secondary));
        own.set(0, 0, luce::common::MoeExpertOwnership::Primary);
        own.set(1, 0, luce::common::MoeExpertOwnership::Primary);
        std::string err;
        CHECK(own.fit_budgets_exact(exact_bytes, /*primary=*/400, /*secondary=*/400, nullptr, &err, false));
        CHECK(own.count(luce::common::MoeExpertOwnership::Primary) == 2);
        CHECK(own.count(luce::common::MoeExpertOwnership::Secondary) == 4);
        CHECK(own.count(luce::common::MoeExpertOwnership::Stream) == 2);
    }
    {
        // promote_to_primary=true absorbs secondary overflow into primary's spare 200 B budget, keeping Stream == 0.
        luce::common::MoeExpertOwnership own;
        CHECK(own.init(/*layers=*/2, /*experts=*/4, luce::common::MoeExpertOwnership::Secondary));
        own.set(0, 0, luce::common::MoeExpertOwnership::Primary);
        own.set(1, 0, luce::common::MoeExpertOwnership::Primary);
        std::string err;
        CHECK(own.fit_budgets_exact(exact_bytes, /*primary=*/400, /*secondary=*/400, nullptr, &err, true));
        CHECK(own.count(luce::common::MoeExpertOwnership::Primary) == 4);
        CHECK(own.count(luce::common::MoeExpertOwnership::Secondary) == 4);
        CHECK(own.count(luce::common::MoeExpertOwnership::Stream) == 0);
        CHECK(own.bytes_exact(luce::common::MoeExpertOwnership::Primary, exact_bytes) <= 400u);
        CHECK(own.bytes_exact(luce::common::MoeExpertOwnership::Secondary, exact_bytes) <= 400u);
    }
    {
        // When secondary already fits, promote_to_primary=true must not disturb primary placement.
        luce::common::MoeExpertOwnership own;
        CHECK(own.init(/*layers=*/2, /*experts=*/4, luce::common::MoeExpertOwnership::Secondary));
        own.set(0, 0, luce::common::MoeExpertOwnership::Primary);
        own.set(1, 0, luce::common::MoeExpertOwnership::Primary);
        std::string err;
        CHECK(own.fit_budgets_exact(exact_bytes, /*primary=*/400, /*secondary=*/600, nullptr, &err, true));
        CHECK(own.count(luce::common::MoeExpertOwnership::Primary) == 2);
        CHECK(own.count(luce::common::MoeExpertOwnership::Secondary) == 6);
        CHECK(own.count(luce::common::MoeExpertOwnership::Stream) == 0);
    }
    {
        // Variable-size LUT-VQ feasibility regression:
        // Expert 0 (B, pinned primary), Expert 1 (S, secondary), Experts 2 & 3 (B, secondary).
        // Primary budget = 2B (spare = B), Secondary budget = B + S (overflow = B).
        // Naive greedy promotes S first and fails; size-aware fallback must pick one B expert.
        constexpr uint64_t B = 9123936u;
        constexpr uint64_t S = 6912096u;
        const std::vector<uint64_t> var_bytes = {B, S, B, B};
        luce::common::MoeExpertOwnership own;
        CHECK(own.init(/*layers=*/1, /*experts=*/4, luce::common::MoeExpertOwnership::Secondary));
        own.pin_primary(0, 0);
        std::string err;
        CHECK(own.fit_budgets_exact(var_bytes, /*primary=*/2u * B, /*secondary=*/B + S, nullptr, &err, true));
        CHECK(own.count(luce::common::MoeExpertOwnership::Stream) == 0);
        CHECK(own.count(luce::common::MoeExpertOwnership::Primary) == 2);
        CHECK(own.bytes_exact(luce::common::MoeExpertOwnership::Primary, var_bytes) <= 2u * B);
        CHECK(own.bytes_exact(luce::common::MoeExpertOwnership::Secondary, var_bytes) <= B + S);
    }
    {
        // Multi-expert replacement feasibility regression:
        // Expert 0 (B, pinned primary), Expert 1 (B, secondary), Experts 2 & 3 (S, secondary).
        // Primary budget = B + 2S (spare = 2S), Secondary budget = B (overflow = 2S).
        // Greedy and 1-for-1 swaps promote B and strand one S; exact size-class search must promote both S.
        constexpr uint64_t B = 9123936u;
        constexpr uint64_t S = 6912096u;
        const std::vector<uint64_t> var_bytes = {B, B, S, S};
        luce::common::MoeExpertOwnership own;
        CHECK(own.init(/*layers=*/1, /*experts=*/4, luce::common::MoeExpertOwnership::Secondary));
        own.pin_primary(0, 0);
        std::string err;
        CHECK(own.fit_budgets_exact(var_bytes, /*primary=*/B + 2u * S, /*secondary=*/B, nullptr, &err, true));
        CHECK(own.count(luce::common::MoeExpertOwnership::Stream) == 0);
        CHECK(own.count(luce::common::MoeExpertOwnership::Primary) == 3);
        CHECK(own.count(luce::common::MoeExpertOwnership::Secondary) == 1);
        CHECK(own.bytes_exact(luce::common::MoeExpertOwnership::Primary, var_bytes) <= B + 2u * S);
        CHECK(own.bytes_exact(luce::common::MoeExpertOwnership::Secondary, var_bytes) <= B);
    }
    {
        // 40x384 8-class LUT-VQ promotion check (realistic 128 GB slack):
        const int modes[8][3] = {
            {0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {2, 2, 4},
            {2, 4, 4}, {4, 4, 4}, {4, 5, 5}, {5, 6, 6},
        };
        uint64_t cls_bytes[8] = {};
        for (int c = 0; c < 8; ++c) {
            for (int m : modes[c]) {
                cls_bytes[c] += 32u +
                    luce_lutvq_expected_scales_bytes(5120, 2304) +
                    luce_lutvq_expected_codes_bytes(m, 5120, 2304);
            }
        }
        std::vector<uint64_t> v(40u * 384u);
        uint64_t total = 0;
        for (size_t j = 0; j < v.size(); ++j) {
            v[j] = cls_bytes[j % 8];
            total += v[j];
        }
        luce::common::MoeExpertOwnership own;
        CHECK(own.init(/*layers=*/40, /*experts=*/384, luce::common::MoeExpertOwnership::Secondary));
        own.pin_primary(0, 0);
        const uint64_t p = cls_bytes[0] + 1280u * cls_bytes[4];
        std::string err;
        CHECK(own.fit_budgets_exact(v, p, total - p + (16u << 20), nullptr, &err, true));
        CHECK(own.count(luce::common::MoeExpertOwnership::Stream) == 0);
        CHECK(own.bytes_exact(luce::common::MoeExpertOwnership::Primary, v) <= p);
        CHECK(own.bytes_exact(luce::common::MoeExpertOwnership::Secondary, v) <= total - p + (16u << 20));
    }
}

TEST_CASE(Ds4DmixEntryValidationFixture, skips_aligned_ids_for_lutvq_owners) {
    const int q4k = static_cast<int>(GGML_TYPE_Q4_K);
    const int lvq = static_cast<int>(GGML_TYPE_LUCE_LUTVQ);
    const int none = -1;

    // Conventional MMVQ quantized owners allow aligned shared IDs.
    CHECK(ds4_moe_owner_allows_aligned_ids(q4k, q4k, none, q4k));
    CHECK(ds4_moe_owner_allows_aligned_ids(none, none, q4k, q4k));

    // Any LUT-VQ projection on the owner (gate, up, gate_up, or down) must skip aligned IDs.
    CHECK(!ds4_moe_owner_allows_aligned_ids(lvq, lvq, none, lvq));
    CHECK(!ds4_moe_owner_allows_aligned_ids(lvq, q4k, none, q4k));
    CHECK(!ds4_moe_owner_allows_aligned_ids(q4k, lvq, none, q4k));
    CHECK(!ds4_moe_owner_allows_aligned_ids(q4k, q4k, none, lvq));
    CHECK(!ds4_moe_owner_allows_aligned_ids(none, none, lvq, q4k));
    CHECK(!ds4_moe_owner_allows_aligned_ids(none, none, q4k, lvq));
}

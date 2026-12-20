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

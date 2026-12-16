// batch_step_common.h — model-neutral step-plan validation and reusable
// per-step host scratch shared by MoE and Dense/Hybrid-Dense BatchEngines.
//
// Deliberately narrow and pure host C++ (no ggml dependency): BatchEngine stays
// scheduler-agnostic (no block tables, graph shapes, or device state leak into
// the interface). Concrete engines compose this with their own extra checks
// (e.g. cache position sync or model-specific state guards).

#pragma once

#include "common/batching/batch_engine.h"
#include "common/batching/batch_slot_manager.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace luce::common {

// Reusable host-side validation/reservation scratch owned by a BatchEngine so
// hot step() / reserve_decode() calls avoid per-iteration heap allocations.
struct StepPlanScratch {
    std::vector<uint8_t> seen;
    std::vector<int> reserve_growth;

    void prepare(int slot_count) {
        const size_t n = slot_count > 0 ? static_cast<size_t>(slot_count) : 0;
        if (seen.capacity() < n) seen.reserve(n);
        seen.assign(n, 0);
    }

    void prepare_growth(int slot_count) {
        const size_t n = slot_count > 0 ? static_cast<size_t>(slot_count) : 0;
        if (reserve_growth.capacity() < n) reserve_growth.reserve(n);
        reserve_growth.assign(n, 0);
    }
};

// Validate a StepPlan against `slots`, `limits`, and optional `n_vocab`
// (> 0 checks token < n_vocab). Returns nullptr when valid, or a short static
// diagnostic message on violation without mutating `slots`.
// If `out_planned_prefill_tokens` is non-null, writes the total planned
// prefill token count on success.
inline const char * validate_step_plan(
        const BatchEngine::StepPlan & plan,
        const BatchSlotManager & slots,
        const StepPlanLimits & limits,
        int n_vocab,
        StepPlanScratch & scratch,
        int * out_planned_prefill_tokens = nullptr) {
    if (out_planned_prefill_tokens) *out_planned_prefill_tokens = 0;

    const int n_slots = slots.slot_count();
    if (n_slots < 1) return "engine has no slots";

    if (static_cast<int>(plan.decode.size()) != slots.decoding_count()) {
        return "decode plan does not cover every live slot";
    }

    constexpr uint8_t kDecodeSeen  = 1u << 0;
    constexpr uint8_t kPrefillSeen = 1u << 1;
    scratch.prepare(n_slots);

    for (const BatchEngine::StepInput & in : plan.decode) {
        if (in.slot < 0 || in.slot >= n_slots) {
            return "decode plan contains an out-of-range slot";
        }
        if (in.token < 0 || (n_vocab > 0 && in.token >= n_vocab)) {
            return "decode plan contains an invalid token";
        }
        if (scratch.seen[static_cast<size_t>(in.slot)] & kDecodeSeen) {
            return "decode plan contains a duplicate slot";
        }
        if (!slots.slot(in.slot).decoding()) {
            return "decode plan names a non-decoding slot";
        }
        scratch.seen[static_cast<size_t>(in.slot)] |= kDecodeSeen;
    }

    int64_t planned_prefill_tokens = 0;
    if (!plan.prefills.empty()) {
        if (static_cast<int>(plan.prefills.size()) > limits.max_prefill_sequences) {
            return "prefill plan exceeds engine sequence capacity";
        }
        for (const PrefillSlice & slice : plan.prefills) {
            if (slice.slot < 0 || slice.slot >= n_slots) {
                return "prefill plan contains an out-of-range slot";
            }
            if (slice.max_tokens < 1 ||
                slice.max_tokens > limits.max_prefill_tokens_per_sequence) {
                return "prefill slice exceeds per-sequence token limit";
            }
            if (scratch.seen[static_cast<size_t>(slice.slot)] &
                (kDecodeSeen | kPrefillSeen)) {
                return "step plan assigns a slot more than once";
            }
            if (!slots.is_prefilling(slice.slot)) {
                return "prefill plan names a non-prefilling slot";
            }
            planned_prefill_tokens += slice.max_tokens;
            if (planned_prefill_tokens > limits.max_prefill_tokens_total) {
                return "prefill plan exceeds engine total-token capacity";
            }
            scratch.seen[static_cast<size_t>(slice.slot)] |= kPrefillSeen;
        }
    }

    if (out_planned_prefill_tokens) {
        *out_planned_prefill_tokens = planned_prefill_tokens > std::numeric_limits<int>::max()
            ? std::numeric_limits<int>::max()
            : static_cast<int>(planned_prefill_tokens);
    }
    return nullptr;
}

// Validate `plan` and populate `scratch.reserve_growth` for BatchSlotManager::reserve_decode().
// `growth_for_decode(decode_index, input)` returns the positive token growth (>= 1)
// needed by `plan.decode[decode_index]` (e.g. 1 for plain decode or W for spec verify).
// Returns false on any invalid plan without mutating `slots`.
template <typename GrowthFn>
inline bool build_decode_reserve_growth(
        const BatchEngine::StepPlan & plan,
        const BatchSlotManager & slots,
        const StepPlanLimits & limits,
        int n_vocab,
        StepPlanScratch & scratch,
        GrowthFn && growth_for_decode) {
    if (validate_step_plan(plan, slots, limits, n_vocab, scratch) != nullptr) {
        return false;
    }
    scratch.prepare_growth(slots.slot_count());
    for (size_t i = 0; i < plan.decode.size(); ++i) {
        const int g = growth_for_decode(i, plan.decode[i]);
        if (g < 1) return false;
        scratch.reserve_growth[static_cast<size_t>(plan.decode[i].slot)] = g;
    }
    return true;
}

}  // namespace luce::common

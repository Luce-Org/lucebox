#pragma once

#include "ggml.h"

#include <cstdint>

namespace luce::common {

constexpr float kMoeSpecDefaultPosDecay = 0.85f;
constexpr int   kMoeSpecMaxBudgetPairs  = 512;

inline uint64_t moe_spec_stride_root_mask(int n_tokens, int verify_stride) {
    if (verify_stride < 2 || n_tokens < 2 || n_tokens > 64) return 0;
    uint64_t mask = 0;
    for (int t = 0; t < n_tokens; t += verify_stride) {
        mask |= (1ULL << t);
    }
    return mask;
}

inline bool moe_spec_budget_apply_mask(
        ggml_context * ctx,
        ggml_tensor *& sel,
        ggml_tensor *& wsel,
        int n_tokens,
        uint64_t root_mask,
        int budget,
        float pos_decay = kMoeSpecDefaultPosDecay,
        int flags = 0,
        ggml_tensor ** out_budget_node = nullptr,
        ggml_tensor ** out_renorm_node = nullptr) {
    if (budget <= 0 || n_tokens < 2 || n_tokens > 64 || root_mask == 0 || !sel || !wsel) return false;
    // Never budget when every row is a root (pure AR batching).
    const uint64_t all_bits = (n_tokens == 64) ? ~0ULL : ((1ULL << n_tokens) - 1ULL);
    if ((root_mask & all_bits) == all_bits) return false;
    if (sel->ne[0] * sel->ne[1] <= budget) return false;
    if (sel->ne[0] * sel->ne[1] > kMoeSpecMaxBudgetPairs) return false;

    ggml_tensor * orig_sel = sel;
    ggml_tensor * kept_sel = ggml_moe_spec_budget(ctx, orig_sel, wsel, budget, pos_decay, root_mask, flags);
    ggml_tensor * new_w    = ggml_moe_spec_renorm(ctx, orig_sel, kept_sel, wsel);
    sel  = kept_sel;
    wsel = new_w;
    if (out_budget_node) *out_budget_node = kept_sel;
    if (out_renorm_node) *out_renorm_node = new_w;
    return true;
}

}  // namespace luce::common

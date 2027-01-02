// Pure Qwen4Exp `--max-ctx auto` (fit_ctx) and KVFlash auto-pool sizing policy.
//
// Dependency-free header so both Qwen4ExpBackend::load_target() and CPU unit
// tests (test_feature_gate) verify the exact interaction between QSA context
// capping, `--kvflash auto`, MTP K/V, recall indexer rows, and colocated PFlash.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace luce::common {

inline constexpr int kQwen4ExpStableQsaMaxCtxPolicy = 262144;
inline constexpr int kQwen4ExpMinFitCtx = 4096;

struct Qwen4ExpKvFlashReserveInput {
    int64_t free_bytes = 0;
    int64_t base_overhead_bytes = (2ll << 30);  // graphs + chunk planner baseline
    int64_t vision_scratch_bytes = 0;
    int64_t pflash_fixed_bytes = 0;             // drafter weights on target GPU (0 if off-target)
    int64_t pflash_bytes_per_token = 0;         // scoring workspace per ctx token on target GPU
    int64_t mtp_bytes_per_token = 0;            // resident MTP draft K/V per ctx token
    int64_t recall_bytes_per_token = 0;         // recall indexer rows per ctx token (f16 or f32)
    int     max_ctx = 0;
    bool    fit_ctx = false;
};

// Cap trained context to QSA's stable ceiling under `--max-ctx auto` before
// KVFlash pool sizing so 1M trained contexts do not inflate recall/PFlash
// reserves by 4x or break pool_qsa eligibility.
inline int qwen4exp_fit_ctx_ceiling(int max_ctx, bool fit_ctx, bool qsa_active,
                                    int qsa_cap = kQwen4ExpStableQsaMaxCtxPolicy) {
    if (fit_ctx && qsa_active && qsa_cap > 0 && max_ctx > qsa_cap) {
        return qsa_cap;
    }
    return max_ctx;
}

// Compute the reserve subtracted from `free_bytes` when sizing `--kvflash auto`.
//
// Under explicit `--max-ctx`, the context is committed so all ctx-proportional
// terms (colocated PFlash workspace, MTP K/V, recall indexer rows) are charged
// at `max_ctx`.
//
// Under `--max-ctx auto` (`fit_ctx`), context shrinks to fit remaining memory;
// charging full `max_ctx` (up to 15+ GiB for colocated PFlash at 256K) would
// collapse `--kvflash auto` to 0 even when a shorter context + 16K KVFlash pool
// fits cleanly. Cap context's claim during pool sizing to at most 3/4 of usable
// memory (with a 4096-token floor), leaving up to 1/4 for `(usable)/2` pool
// sizing with zero mod-4096 jitter.
inline int64_t qwen4exp_kvflash_auto_reserve_bytes(const Qwen4ExpKvFlashReserveInput & in) {
    const int64_t fixed_base =
        std::max<int64_t>(0, in.base_overhead_bytes) +
        std::max<int64_t>(0, in.vision_scratch_bytes) +
        std::max<int64_t>(0, in.pflash_fixed_bytes);
    const int64_t per_tok =
        std::max<int64_t>(0, in.pflash_bytes_per_token) +
        std::max<int64_t>(0, in.mtp_bytes_per_token) +
        std::max<int64_t>(0, in.recall_bytes_per_token);
    const int ctx = std::max(0, in.max_ctx);
    const int64_t ctx_full = per_tok * (int64_t) ctx;
    if (!in.fit_ctx) {
        return fixed_base + ctx_full;
    }
    const int64_t usable = std::max<int64_t>(0, in.free_bytes - fixed_base);
    const int64_t ctx_min = per_tok * (int64_t) std::min(ctx, kQwen4ExpMinFitCtx);
    const int64_t ctx_claim = std::min(ctx_full, std::max(ctx_min, (usable * 3) / 4));
    return fixed_base + ctx_claim;
}

struct Qwen4ExpPreClampInput {
    size_t free_bytes = 0;
    size_t base_reserve_bytes = (3ull << 30);
    size_t vision_scratch_bytes = 0;
    size_t pflash_fixed_bytes = 0;
    size_t pflash_bytes_per_token = 0;
    size_t mtp_bytes_per_token = 0;
    size_t pool_fixed_bytes = 0;           // pooled full-attn K/V bytes (0 when unpooled)
    size_t local_ctx_kv_bytes_per_token = 0; // unpooled full-attn+idx (single-GPU) OR pooled recall_f16
    int    max_ctx = 0;
};

// Pre-cache context clamp under `--max-ctx auto` for bytes that cannot overflow
// to `expert_backend` (colocated PFlash workspace, MTP K/V, pooled recall rows,
// and unpooled single-GPU K/V). Avoids allocating a doomed 256K/1M cache only
// to shrink repeatedly in the post-cache fit loop.
inline int qwen4exp_pre_cache_fit_ctx_clamp(const Qwen4ExpPreClampInput & in) {
    if (in.max_ctx <= kQwen4ExpMinFitCtx) return in.max_ctx;
    const size_t local_per_tok =
        in.pflash_bytes_per_token + in.mtp_bytes_per_token + in.local_ctx_kv_bytes_per_token;
    if (local_per_tok == 0) return in.max_ctx;
    const size_t fixed_floor =
        in.base_reserve_bytes + in.vision_scratch_bytes +
        in.pflash_fixed_bytes + in.pool_fixed_bytes;
    const size_t avail = in.free_bytes > fixed_floor ? (in.free_bytes - fixed_floor) : 0;
    const size_t raw_cap = (avail / local_per_tok) / kQwen4ExpMinFitCtx * kQwen4ExpMinFitCtx;
    const int cap = std::max(kQwen4ExpMinFitCtx, (int) std::min<size_t>((size_t) in.max_ctx, raw_cap));
    return std::min(in.max_ctx, cap);
}

// When `--max-ctx auto` fails to fit under a fixed KVFlash pool and
// `position_bytes` is tiny (e.g. recall off, verify_width=1, host snapshots),
// shrinking by shortfall can return 0 even though dropping context to or below
// `kvflash_pool` disables paging (`kvflash_pool_for(ctx) == 0`) so a smaller
// unpooled context can fit. Probe the unpooled boundary (and then 4096) before
// declaring that no context fits.
inline int qwen4exp_unpooled_fallback_ctx(int cur_ctx, int kvflash_pool, bool has_kvflash,
                                          int step = kQwen4ExpMinFitCtx) {
    if (cur_ctx <= step) return 0;
    if (has_kvflash && kvflash_pool > 0) {
        const int boundary = (kvflash_pool / step) * step;
        if (boundary >= step && boundary < cur_ctx) {
            return boundary;
        }
    }
    return step;
}

}  // namespace luce::common

// dense_batch_policy.h — centralized batching policy for Dense and Hybrid-Dense
// backends (qwen35, gemma4, laguna, etc.).
//
// Pure host C++ (no ggml dependency). Dense/hybrid-dense models amortize 100%
// of dense matmul weights across all rows in the step, so batching policy
// focuses on:
//   1. Idle vs mixed vs long-mixed prefill step limits (`plan_dense_step_limits`)
//      with hardware-aware defaults (discrete vs UMA).
//   2. Weight-amortized bucketed decode + packed prefill shape planning
//      (`plan_dense_batch_shape`) built atop `chain_spec_shapes.h`.
//   3. Solo-vs-batched speculative draft width capping and verify-width
//      choice normalization (`DenseSpecBatchPolicy`), kept cleanly decoupled
//      from backend-specific KV residency/eviction loops.

#pragma once

#include "common/batching/chain_spec_shapes.h"
#include "common/batching/batch_engine.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace luce::common {

// Envelope parameters for a dense/hybrid-dense continuous-batching engine.
struct DenseStepLimitsConfig {
    int max_prefills = 8;
    int idle_prefill_chunk = 2048;
    int mixed_prefill_chunk = 512;
    int idle_prefill_tokens = 4096;
    int mixed_prefill_tokens = 2048;
    int long_mixed_prefill_tokens = 4096;
    int long_prefill_threshold = 768;
    int prefill_quantum = 512;
    double mixed_prefill_time_share = 0.5;
    int time_share_prompt_tokens = 8192;
};

inline void normalize_dense_step_limits(
        DenseStepLimitsConfig & cfg,
        int slot_count) {
    if (slot_count > 1 && cfg.max_prefills == 8) {
        cfg.max_prefills = std::max(cfg.max_prefills, slot_count);
    }
    // On discrete GPUs with multi-slot headroom (slot_count >= 4, non-UMA
    // budgets), avoid fragmenting long prompts into tiny 512-token chunks or
    // stalling behind 50% decode pauses once a short prompt enters decode.
    if (slot_count >= 4 &&
        cfg.mixed_prefill_tokens >= 1024 &&
        cfg.idle_prefill_tokens >= 2048) {
        if (cfg.mixed_prefill_chunk == 512) {
            cfg.mixed_prefill_chunk = 1024;
        }
        if (cfg.mixed_prefill_tokens == 1024) {
            cfg.mixed_prefill_tokens = std::min(cfg.idle_prefill_tokens, 2048);
        }
        if (cfg.long_mixed_prefill_tokens <= 1536) {
            cfg.long_mixed_prefill_tokens = std::min(cfg.idle_prefill_tokens, 3072);
        }
        if (cfg.mixed_prefill_time_share <= 0.5) {
            cfg.mixed_prefill_time_share = 0.75;
        }
    }
}

inline StepPlanLimits plan_dense_step_limits(
        const DenseStepLimitsConfig & cfg,
        int decode_rows,
        bool has_long_prefill,
        int active_prefills = 0) {
    const int max_prefills = std::max(1, cfg.max_prefills);
    const bool mixed = decode_rows > 0;
    int per_sequence = std::max(
        1, mixed ? cfg.mixed_prefill_chunk : cfg.idle_prefill_chunk);
    int total_cap = std::max(1, cfg.idle_prefill_tokens);
    if (mixed) {
        total_cap = std::max(1, cfg.mixed_prefill_tokens);
        if (has_long_prefill) {
            total_cap = std::max(total_cap, cfg.long_mixed_prefill_tokens);
        }
    }
    if (!mixed && active_prefills == 1) {
        per_sequence = std::max(per_sequence, cfg.idle_prefill_tokens);
    } else if (mixed && active_prefills == 1 && has_long_prefill) {
        per_sequence = std::max(
            per_sequence, std::min(total_cap, cfg.idle_prefill_chunk));
    }
    return {
        max_prefills,
        per_sequence,
        std::min(max_prefills * per_sequence, total_cap),
        std::max(1, cfg.prefill_quantum),
        /*prefill_time_share=*/mixed ? cfg.mixed_prefill_time_share : 1.0,
        /*time_share_prompt_tokens=*/cfg.time_share_prompt_tokens,
    };
}

// Compute the maximum packed embedding rows any step under `cfg` can require
// across `slot_count` concurrent slots.
inline size_t dense_max_packed_embed_rows(
        const DenseStepLimitsConfig & cfg,
        int slot_count) {
    const int max_per_seq = std::max({
        1, cfg.idle_prefill_chunk, cfg.mixed_prefill_chunk, cfg.idle_prefill_tokens});
    const int max_prefill_total = std::min(
        std::max(1, cfg.max_prefills) * max_per_seq,
        std::max({cfg.idle_prefill_tokens,
                  cfg.mixed_prefill_tokens,
                  cfg.long_mixed_prefill_tokens}));
    return static_cast<size_t>(std::max(0, max_prefill_total)) +
           static_cast<size_t>(chain_decode_bucket_width(std::max(0, slot_count)));
}

// Weight-amortized packed prefill + bucketed decode step layout.
struct DenseBatchShape {
    int live_decode = 0;
    int decode_bucket = 0;
    int n_prefill = 0;
    int n_prefill_commits = 0;
    int n_total = 0;
    int gather_rows = 0;
    int decode_row0 = 0;
    int argmax_rows = 0;
    bool with_decode = false;
    bool with_prefill = false;

    bool fits_embed_cap(size_t embed_rows_cap) const {
        return n_total >= 0 && static_cast<size_t>(n_total) <= embed_rows_cap;
    }
};

inline DenseBatchShape plan_dense_batch_shape(
        int live_decode_count,
        int n_prefill_tokens,
        int n_prefill_commits) {
    DenseBatchShape s;
    s.live_decode = std::max(0, live_decode_count);
    s.with_decode = s.live_decode > 0;
    s.decode_bucket = s.with_decode ? chain_decode_bucket_width(s.live_decode) : 0;
    s.n_prefill = std::max(0, n_prefill_tokens);
    s.n_prefill_commits = std::max(0, n_prefill_commits);
    s.with_prefill = s.n_prefill > 0;
    s.n_total = s.n_prefill + s.decode_bucket;
    s.gather_rows = s.with_prefill
        ? (s.with_decode ? s.n_prefill_commits + s.decode_bucket
                         : std::max(1, s.n_prefill_commits))
        : 0;
    s.decode_row0 = s.with_prefill ? s.n_prefill_commits : 0;
    s.argmax_rows = s.with_prefill ? s.gather_rows : s.decode_bucket;
    return s;
}

// Solo-vs-batched speculative drafting width policy for dense/hybrid-dense
// engines (DFlash2 / chain drafters).
struct DenseSpecBatchPolicy {
    // A long draft block pays off when one request decodes alone; with >= 2
    // concurrent lanes, verify cost grows as lanes * width while acceptance
    // stays per lane, so batched rounds cap drafting at `batched_draft_width`.
    static int draft_width(int selected_lanes,
                           int solo_block_width,
                           int batched_draft_width) {
        const bool batched = batched_draft_width > 0 && selected_lanes >= 2;
        return batched ? std::min(batched_draft_width, solo_block_width)
                       : solo_block_width;
    }

    static int draft_width(const std::vector<uint8_t> & selected,
                           int solo_block_width,
                           int batched_draft_width) {
        const int lanes = static_cast<int>(
            std::count(selected.begin(), selected.end(), uint8_t{1}));
        return draft_width(lanes, solo_block_width, batched_draft_width);
    }

    // Build sorted, deduplicated candidate verify widths in [2, block_width].
    static std::vector<int> normalize_verify_widths(
            int block_width,
            const std::vector<int> & candidates = {4, 6, 8}) {
        std::vector<int> out;
        auto push_valid = [&](int w) {
            if (w >= 2 && w <= block_width &&
                std::find(out.begin(), out.end(), w) == out.end()) {
                out.push_back(w);
            }
        };
        for (int w : candidates) push_valid(w);
        push_valid(block_width);
        std::sort(out.begin(), out.end());
        return out;
    }

    // Resolve an optional batched draft cap against `slot_count` and the
    // normalized verify width choices. Returns 0 when disabled or unsupported.
    static int resolve_batched_draft_cap(int slot_count,
                                         int block_width,
                                         int requested_cap,
                                         const std::vector<int> & verify_widths) {
        if (slot_count <= 1 || requested_cap < 2 || requested_cap >= block_width) {
            return 0;
        }
        return std::find(verify_widths.begin(), verify_widths.end(), requested_cap) !=
                       verify_widths.end()
            ? requested_cap
            : 0;
    }
};

}  // namespace luce::common

// Pure host-side state and policy helpers for the continuous-batching scheduler.
//
// Kept header-only and free of HttpServer/socket dependencies so admission
// deferral, source classification, victim ranking, and suspend cooldown math
// can be tested directly in CPU unit tests.

#pragma once

#include "common/batching/batch_engine.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace luce::common {

// Origin of a candidate job selected during one iteration of admit_phase().
// Replaces the overlapping set of per-iteration admission booleans.
enum class JobSource {
    None,
    FreshQueue,         // normal FIFO dequeue (may join an active prefix leader)
    FreshWokeFromIdle,  // woke from blocking idle dequeue (arms coalesce window + may join leader)
    PromotedPrefix,     // warm-prefix queue promotion (requeue w/ undo_skips on Deferred)
    BackfilledQueue,    // short prompt backfilled from queue while DeferredHead waits
    DiskLoading,        // polled from disk_loading side queue
    BackfilledDisk,     // short prompt backfilled from disk_loading while DeferredHead waits
    DeferredRetry,      // DeferredHead whose backoff expired
    ReadyWaiter,        // prefix_waiter whose leader resolved
};

inline bool job_source_is_fresh(JobSource src) {
    return src == JobSource::FreshQueue ||
           src == JobSource::FreshWokeFromIdle ||
           src == JobSource::PromotedPrefix;
}

inline bool job_source_is_backfilled(JobSource src) {
    return src == JobSource::BackfilledQueue ||
           src == JobSource::BackfilledDisk;
}

inline bool job_source_from_disk(JobSource src) {
    return src == JobSource::DiskLoading ||
           src == JobSource::BackfilledDisk;
}

inline bool job_source_woke_from_idle(JobSource src) {
    return src == JobSource::FreshWokeFromIdle;
}

inline bool job_source_was_deferred(JobSource src) {
    return src == JobSource::DeferredRetry;
}

inline bool job_source_promoted_from_queue(JobSource src) {
    return src == JobSource::PromotedPrefix;
}

inline bool job_source_is_ready_waiter(JobSource src) {
    return src == JobSource::ReadyWaiter;
}

// Admission-deferred head job (KV pool blocks/slots exhausted). Kept at the
// head of the line so FIFO order survives backoff, while allowing bounded
// short-prompt backfill when free KV pool tokens can serve smaller requests
// without starving the deferred head.
template <typename JobT>
struct DeferredHead {
    static constexpr int kMaxBackfillSkips = 4;

    JobT * job = nullptr;
    std::chrono::steady_clock::time_point retry_at{};
    int backfill_skips = 0;
    // Monotonic epoch incremented whenever the deferred head is retried or
    // dropped. Backfill candidates that come back busy are stamped with this
    // epoch so they are skipped until the head is retried.
    uint64_t wait_epoch = 1;

    bool active() const { return job != nullptr; }

    void clear_backoff() { retry_at = {}; }

    bool ready(std::chrono::steady_clock::time_point now) const {
        return job != nullptr && now >= retry_at;
    }

    // Longest prompt that may backfill behind the deferred job while its
    // backoff runs (0 when backfill is disallowed): strictly at most half the
    // deferred prompt length, bounded by currently free KV pool tokens, and
    // capped at kMaxBackfillSkips admissions per deferred job.
    size_t backfill_limit(std::chrono::steady_clock::time_point now,
                          size_t deferred_prompt_tokens,
                          BatchEngine::KvPoolTokens pool_tokens,
                          bool backfill_blocked) const {
        if (!job || now >= retry_at || backfill_blocked ||
            backfill_skips >= kMaxBackfillSkips) {
            return 0;
        }
        if (pool_tokens.total <= 0 || pool_tokens.free <= 0) return 0;
        return std::min<size_t>(deferred_prompt_tokens / 2,
                                static_cast<size_t>(pool_tokens.free));
    }

    // Pop the deferred job when its backoff has expired and advance wait_epoch.
    JobT * take_ready(std::chrono::steady_clock::time_point now) {
        if (!ready(now)) return nullptr;
        JobT * out = job;
        job = nullptr;
        ++wait_epoch;
        return out;
    }

    // Drop the deferred head (e.g. client disconnected) and advance wait_epoch.
    JobT * drop() {
        JobT * out = job;
        job = nullptr;
        retry_at = {};
        ++wait_epoch;
        return out;
    }

    // Park a newly or repeatedly deferred job with the given retry deadline.
    void defer(JobT * j, bool was_deferred,
               std::chrono::steady_clock::time_point next_retry_at) {
        if (!was_deferred) backfill_skips = 0;
        job = j;
        retry_at = next_retry_at;
    }

    void record_backfill_admitted() { ++backfill_skips; }
};

// Resident slot ranked for KV offload / eviction when reserve_decode() fails.
struct ResidentCandidate {
    int slot = -1;
    // 0: mostly exclusive/unknown, 1: mostly shared (<25% reclaimable), 2: zero reclaimable
    int tier = 0;
    int64_t reclaimable = -1;
    uint64_t order = 0;
};

inline int classify_resident_tier(const BatchEngine::KvOffloadFootprint & fp) {
    if (fp.reclaimable_tokens == 0) return 2;
    if (fp.reclaimable_tokens > 0 && fp.total_tokens > 0 &&
        fp.reclaimable_tokens * 4 < fp.total_tokens) {
        return 1;
    }
    return 0;
}

inline void rank_resident_victims(std::vector<ResidentCandidate> & residents,
                                  bool offload_budget_enabled) {
    std::sort(residents.begin(), residents.end(),
        [offload_budget_enabled](const ResidentCandidate & a,
                                 const ResidentCandidate & b) {
            if (offload_budget_enabled) {
                if (a.tier != b.tier) return a.tier < b.tier;
                if (a.tier == 1 && a.reclaimable != b.reclaimable) {
                    return a.reclaimable > b.reclaimable;
                }
            }
            return a.order > b.order;
        });
}

// Repeat suspensions apply a bounded step cooldown while residents remain
// active to suppress ping-pong thrashing: 0 on first suspension, then
// 4, 8, 16, 32 steps from the second suspension onward.
inline uint64_t suspend_cooldown_steps(int suspend_count) {
    if (suspend_count < 2) return 0;
    return uint64_t(4) << std::min(suspend_count - 2, 3);
}

}  // namespace luce::common

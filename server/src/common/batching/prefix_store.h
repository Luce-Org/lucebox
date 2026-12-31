// Model-neutral checkpoint protocol for continuous-batching prefix reuse.
//
// The scheduler owns token-prefix lookup and LRU policy. A BatchEngine receives
// only opaque checkpoint identities and logical token positions. The concrete
// engine owns checkpoint payloads and cache-layout-specific copies. Copied
// pages today and a shared-page/radix engine later use the same protocol.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace luce::common {

struct PrefixStoreRef {
    uint64_t id = 0;
    int tokens = 0;

    bool empty() const { return id == 0 && tokens == 0; }
    bool valid() const { return id != 0 && tokens > 0; }
};

inline bool operator==(PrefixStoreRef a, PrefixStoreRef b) {
    return a.id == b.id && a.tokens == b.tokens;
}

inline bool operator!=(PrefixStoreRef a, PrefixStoreRef b) {
    return !(a == b);
}

struct PrefixCaptureTicket {
    uint64_t id = 0;
    PrefixStoreRef checkpoint;

    bool valid() const { return id != 0 && checkpoint.valid(); }
};

inline bool operator==(const PrefixCaptureTicket & a,
                       const PrefixCaptureTicket & b) {
    return a.id == b.id && a.checkpoint == b.checkpoint;
}

inline bool operator!=(const PrefixCaptureTicket & a,
                       const PrefixCaptureTicket & b) {
    return !(a == b);
}

struct PrefixStorePlan {
    PrefixStoreRef restore;
    // Set when `restore` is a state-only checkpoint (BatchEngine::drop_prefix_kv):
    // the deeper whole checkpoint whose attention rows it restores with.
    PrefixStoreRef restore_kv;
    PrefixCaptureTicket capture;
    // Every prompt position a later request may restore this prefix from
    // (chat boundaries plus the capture and restore cuts), ascending. An engine
    // whose prompt numerics depend on where a forward ends cuts prefill at each,
    // so a prompt's text does not depend on what the cache holds. Empty: no cuts.
    std::vector<int> restore_points;
    // Set when HTTP Unified PFlash v3 already scored & compressed this prompt:
    // skip the duplicate Mode-5 0.8B drafter pass and let KVFlash manage its
    // VRAM pool directly with GPU-K2 exact-mass TF-Rewind.
    bool skip_mode5_drafter = false;
    // Pre-computed 64-token chunk scores from HTTP Unified PFlash v3 (for
    // served prompt_tokens) so backends without GPU-K2 TF-Rewind (e.g. Muse
    // Glimmer) can run Mode-5 recall directly with zero duplicate drafter pass.
    std::vector<float> pflash_chunk_scores;
};

struct PrefixStoreAdmission {
    PrefixStoreRef restored;
    PrefixStoreRef invalidated;
    PrefixCaptureTicket capture;
    // True only after the engine begins validating/copying a requested
    // restore. Keep this independent from the result references: malformed
    // references must still count as attempts and be rejected by the caller.
    bool restore_attempted = false;
    // Wall time spent validating/copying a requested restore. Non-zero for
    // both successful restores and invalidations so operators can see stalls.
    uint64_t restore_elapsed_us = 0;

    bool malformed_restore_state() const {
        const bool has_result = !restored.empty() || !invalidated.empty();
        return restore_attempted != has_result ||
            (!restored.empty() && !restored.valid()) ||
            (!invalidated.empty() && !invalidated.valid());
    }
};

struct PrefixStoreEvent {
    enum class Status {
        none,
        saved,
        failed,
    };

    Status status = Status::none;
    PrefixCaptureTicket ticket;
    std::string error;
    // Actual committed payload size. Present only for `saved`.
    size_t bytes = 0;
    // True when the checkpoint stores a sparse KVFlash chunk archive rather than
    // a dense attention slab (cannot serve as a dense KV source for state-only backups).
    bool sparse = false;
    // Wall time spent in the capture attempt, including a failed copy.
    uint64_t elapsed_us = 0;

    bool attempted() const { return status != Status::none; }
};

}  // namespace luce::common

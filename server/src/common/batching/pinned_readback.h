// pinned_readback.h — single-sync coalesced async D2H readback over PinnedStage.
//
// Safety invariants enforced here:
//   1. Caller must pass a PinnedStage that has NO async uploads in flight
//      (either a dedicated readback stage separate from upload staging, or a
//      shared stage after compute has already synchronized). Growing a
//      PinnedStage via reserve() frees the previous pinned buffer.
//   2. Any tensor not owned by `backend` (e.g. residing on a peer GPU in a
//      multi-backend split schedule) or exceeding pinned capacity falls back
//      to blocking ggml_backend_tensor_get() — NEVER ggml_backend_tensor_get_async
//      on a mismatched backend, which trips GGML_ASSERT.
//   3. Multi-backend split graphs pass `sched` so finish() synchronizes the
//      entire schedule (`ggml_backend_sched_synchronize`), not just the primary
//      backend.

#pragma once

#include "common/pinned_stage.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace luce::common {

class PinnedReadbackBatch {
public:
    struct Entry {
        const ggml_tensor * tensor = nullptr;
        size_t offset = 0;
        size_t bytes = 0;
        void * dst = nullptr;
        const void * staged = nullptr;
    };

    void clear() {
        entries_.clear();
        total_staged_bytes_ = 0;
    }

    // Register a readback before calling execute(). `dst` may be nullptr only if
    // the caller intends to read via staged_ptr() before the next stage reset.
    size_t add(const ggml_tensor * tensor, size_t offset, size_t bytes, void * dst) {
        const size_t idx = entries_.size();
        entries_.push_back({tensor, offset, bytes, dst, nullptr});
        if (tensor && bytes > 0) {
            total_staged_bytes_ += align64(bytes);
        }
        return idx;
    }

    bool empty() const { return entries_.empty(); }
    size_t count() const { return entries_.size(); }
    size_t planned_bytes() const { return total_staged_bytes_; }

    // Reserve `stage`, queue all eligible async D2H transfers onto `backend`,
    // perform ONE synchronization (`sched` if non-null, else `backend`), copy
    // staged bytes into each non-null `dst`, and run blocking fallback reads
    // for any entries that could not be staged.
    //
    // If `already_synced_compute` is true and no async reads were queued, the
    // sync is skipped (avoiding a redundant wait when compute was synchronous
    // and every read fell back to blocking ggml_backend_tensor_get).
    void execute(ggml_backend_t backend,
                 PinnedStage & stage,
                 ggml_backend_sched_t sched = nullptr,
                 bool already_synced_compute = false) {
        if (entries_.empty()) return;

        const bool have_stage = total_staged_bytes_ > 0 &&
            stage.reserve(backend, total_staged_bytes_ + 64);
        if (have_stage) stage.reset();

        bool any_async = false;
        for (Entry & e : entries_) {
            e.staged = nullptr;
            if (!e.tensor || e.bytes == 0) continue;
            if (have_stage) {
                e.staged = stage.get(backend, e.tensor, e.offset, e.bytes);
                if (e.staged) any_async = true;
            }
        }

        if (any_async || !already_synced_compute) {
            if (sched) {
                ggml_backend_sched_synchronize(sched);
            } else if (backend) {
                ggml_backend_synchronize(backend);
            }
        }

        for (const Entry & e : entries_) {
            if (!e.tensor || e.bytes == 0 || !e.dst) continue;
            if (e.staged) {
                std::memcpy(e.dst, e.staged, e.bytes);
            } else {
                ggml_backend_tensor_get(e.tensor, e.dst, e.offset, e.bytes);
            }
        }
    }

    // Valid after execute() until `stage` is next reset/released. Null if the
    // entry fell back to blocking read (in which case `dst` already holds it).
    const void * staged_ptr(size_t idx) const {
        return idx < entries_.size() ? entries_[idx].staged : nullptr;
    }

private:
    static constexpr size_t align64(size_t n) {
        return (n + 63u) & ~static_cast<size_t>(63u);
    }

    std::vector<Entry> entries_;
    size_t total_staged_bytes_ = 0;
};

}  // namespace luce::common

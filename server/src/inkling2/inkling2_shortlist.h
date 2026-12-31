#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace luce::common {

struct Inkling2Weights;

// Per decoding slot. Start each request from the same identity map, even
// after cancellation, ring wrap, or a request that switched to full vocab.
class Inkling2ShortlistMap {
public:
    static constexpr int rows = 32768;
    static constexpr int base = 28672;
    static constexpr int capacity = rows - base;

    void begin(int vocab, int eos, int chat_eos, const std::vector<int32_t> & prompt,
               const std::vector<int32_t> * canonical_ids = nullptr) {
        if (vocab < rows) { disable(); return; }
        const bool new_canon = canonical_ids && (int) canonical_ids->size() == rows &&
                               (*canonical_ids != orig_ids_);
        if ((int) inverse_.size() != vocab || new_canon) {
            inverse_.assign(vocab, -1);
            orig_ids_.resize(rows);
            if (canonical_ids && (int) canonical_ids->size() == rows) {
                orig_ids_ = *canonical_ids;
            } else {
                std::iota(orig_ids_.begin(), orig_ids_.end(), 0);
            }
            ids_ = orig_ids_;
            for (int i = 0; i < rows; ++i) {
                if (ids_[i] >= 0 && ids_[i] < vocab) inverse_[ids_[i]] = i;
            }
            dirty_ = 0;
        }
        // A displaced canonical ring token may now occupy another dirty slot.
        // Invalidate ALL old mappings before restoring ANY canonical IDs.
        for (int i = base; i < base + dirty_; ++i) {
            if (ids_[i] >= 0 && ids_[i] < vocab) inverse_[ids_[i]] = -1;
        }
        for (int i = base; i < base + dirty_; ++i) {
            ids_[i] = orig_ids_[i];
            if (orig_ids_[i] >= 0 && orig_ids_[i] < vocab) inverse_[orig_ids_[i]] = i;
        }
        first_ = 0;
        pending_ = std::max(pending_, dirty_);
        dirty_ = cursor_ = observations_ = 0;
        miss_ema_ = 0;
        active_ = true;
        // Select distinct stop tokens and the most recent prompt tokens not in static base.
        // Mark selections before inserting: warming a non-resident ID must not
        // evict a selected token already in the canonical part of the ring.
        constexpr int reserved = -2;
        std::vector<int32_t> warm;
        std::vector<int32_t> saved_ring_slot;
        const auto select = [&](int token) {
            if (token < 0 || token >= vocab) return;
            const int cur = inverse_[token];
            if (cur == reserved) return;
            if (cur >= 0 && cur < base) return;  // already permanently resident in static base
            warm.push_back(token);
            saved_ring_slot.push_back(cur);      // >= base if already in canonical ring, else -1
            inverse_[token] = reserved;
        };
        select(eos);
        select(chat_eos);
        for (auto it = prompt.rbegin(); it != prompt.rend() && warm.size() < capacity; ++it) select(*it);
        // Insert oldest first so the next online miss evicts it first.
        for (int idx = (int) warm.size() - 1; idx >= 0; --idx) {
            if (saved_ring_slot[(size_t) idx] >= base) continue;
            while (cursor_ < capacity && inverse_[orig_ids_[base + cursor_]] == reserved) ++cursor_;
            if (cursor_ >= capacity) break;
            insert(warm[(size_t) idx]);
        }
        for (size_t idx = 0; idx < warm.size(); ++idx) {
            if (saved_ring_slot[idx] >= base) {
                inverse_[warm[idx]] = saved_ring_slot[idx];
            }
        }
        first_ = 0;
        pending_ = std::max(pending_, dirty_);
    }

    void observe(int token) {
        if (!active_ || token < 0 || token >= (int) inverse_.size()) return;
        const bool missed = inverse_[token] < 0;
        if (missed) insert(token);
        miss_ema_ += (double(missed) - miss_ema_) / std::min(++observations_, 24);
        if (observations_ >= 24 && miss_ema_ > 0.22) active_ = false;
    }

    bool active() const { return active_; }
    void disable() { active_ = false; }
    const std::vector<int32_t> & ids() const { return ids_; }
    int row(int token) const { return inverse_[token]; }
    int pending() const { return pending_; }
    int first_pending() const { return first_; }
    void uploaded() { pending_ = 0; }

private:
    void insert(int token) {
        if (token < 0 || token >= (int) inverse_.size() || inverse_[token] >= 0) return;
        const int i = base + cursor_;
        inverse_[ids_[i]] = -1;
        ids_[i] = token;
        inverse_[token] = i;
        dirty_ = std::max(dirty_, cursor_ + 1);
        if (!pending_) first_ = cursor_;
        pending_ = std::max(pending_, (cursor_ - first_ + capacity) % capacity + 1);
        cursor_ = (cursor_ + 1) % capacity;
    }

    std::vector<int32_t> orig_ids_, ids_, inverse_;
    int dirty_ = 0, cursor_ = 0, first_ = 0, pending_ = 0, observations_ = 0;
    double miss_ema_ = 0;
    bool active_ = false;
};

// Device storage lives as long as the graph cache referencing it. Only
// contents change at request boundaries. No pointers are shared across slots.
class Inkling2DraftShortlist {
public:
    Inkling2DraftShortlist() = default;
    Inkling2DraftShortlist(const Inkling2DraftShortlist &) = delete;
    Inkling2DraftShortlist & operator=(const Inkling2DraftShortlist &) = delete;
    ~Inkling2DraftShortlist() { release(); }

    void begin(const Inkling2Weights & w, const std::vector<int32_t> & prompt);
    void observe(int32_t id) {
        if (canonical_ids_.empty() && map_.active()) {
            pending_cold_obs_.push_back(id);
        }
        map_.observe(id);
    }
    void clear_pending_prompt() {
        last_prompt_.clear();
        last_prompt_.shrink_to_fit();
        pending_cold_obs_.clear();
        pending_cold_obs_.shrink_to_fit();
    }
    bool prepare(ggml_backend_t backend);
    void disable() { map_.disable(); }
    void release();
    size_t device_bytes() const { return buffer_ ? ggml_backend_buffer_get_size(buffer_) : 0; }
    ggml_tensor * projection() const { return projection_; }
    ggml_tensor * global_ids() const { return global_ids_; }

private:
    Inkling2ShortlistMap map_;
    std::vector<int32_t> canonical_ids_;
    std::vector<int32_t> last_prompt_;
    std::vector<int32_t> pending_cold_obs_;
    int vocab_size_ = 0;
    int eos_id_ = -1;
    int eos_chat_id_ = -1;
    ggml_context * ctx_ = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
    ggml_tensor * full_ = nullptr; // borrowed until the graph cache is retired
    ggml_tensor * projection_ = nullptr;
    ggml_tensor * global_ids_ = nullptr;
};

// Request-local 32K Anti-Cone shortlist for ordinary DSpark drafting: compacts
// BOTH lm_head_q4 (248 -> 40.5 MiB) AND fold_weight/fold_bias (52.9 -> 8.6 MiB)
// so the entire DSpark head stays 6.1x smaller (49 MiB < 64 MiB R9700 L3) while
// target verification remains 100% full-vocabulary lossless.
class Inkling2DSparkShortlist {
public:
    Inkling2DSparkShortlist() = default;
    Inkling2DSparkShortlist(const Inkling2DSparkShortlist &) = delete;
    Inkling2DSparkShortlist & operator=(const Inkling2DSparkShortlist &) = delete;
    Inkling2DSparkShortlist(Inkling2DSparkShortlist && o) noexcept
        : map_(std::move(o.map_)),
          canonical_ids_(std::move(o.canonical_ids_)),
          last_prompt_(std::move(o.last_prompt_)),
          pending_cold_obs_(std::move(o.pending_cold_obs_)),
          vocab_size_(std::exchange(o.vocab_size_, 0)),
          eos_id_(std::exchange(o.eos_id_, -1)),
          eos_chat_id_(std::exchange(o.eos_chat_id_, -1)),
          ctx_(std::exchange(o.ctx_, nullptr)),
          buffer_(std::exchange(o.buffer_, nullptr)),
          full_lm_(std::exchange(o.full_lm_, nullptr)),
          full_fw_(std::exchange(o.full_fw_, nullptr)),
          full_fb_(std::exchange(o.full_fb_, nullptr)),
          lm_head_(std::exchange(o.lm_head_, nullptr)),
          fold_w_(std::exchange(o.fold_w_, nullptr)),
          fold_b_(std::exchange(o.fold_b_, nullptr)),
          global_ids_(std::exchange(o.global_ids_, nullptr)) {}
    Inkling2DSparkShortlist & operator=(Inkling2DSparkShortlist && o) noexcept {
        if (this != &o) {
            release();
            map_ = std::move(o.map_);
            canonical_ids_ = std::move(o.canonical_ids_);
            last_prompt_ = std::move(o.last_prompt_);
            pending_cold_obs_ = std::move(o.pending_cold_obs_);
            vocab_size_ = std::exchange(o.vocab_size_, 0);
            eos_id_ = std::exchange(o.eos_id_, -1);
            eos_chat_id_ = std::exchange(o.eos_chat_id_, -1);
            ctx_ = std::exchange(o.ctx_, nullptr);
            buffer_ = std::exchange(o.buffer_, nullptr);
            full_lm_ = std::exchange(o.full_lm_, nullptr);
            full_fw_ = std::exchange(o.full_fw_, nullptr);
            full_fb_ = std::exchange(o.full_fb_, nullptr);
            lm_head_ = std::exchange(o.lm_head_, nullptr);
            fold_w_ = std::exchange(o.fold_w_, nullptr);
            fold_b_ = std::exchange(o.fold_b_, nullptr);
            global_ids_ = std::exchange(o.global_ids_, nullptr);
        }
        return *this;
    }
    ~Inkling2DSparkShortlist() { release(); }

    void begin(const Inkling2Weights & w, const std::vector<int32_t> & prompt);
    void observe(int32_t id) {
        if (canonical_ids_.empty() && map_.active()) {
            pending_cold_obs_.push_back(id);
        }
        map_.observe(id);
    }
    void clear_pending_prompt() {
        last_prompt_.clear();
        last_prompt_.shrink_to_fit();
        pending_cold_obs_.clear();
        pending_cold_obs_.shrink_to_fit();
    }
    bool prepare(ggml_backend_t backend);
    void disable() { map_.disable(); }
    void release();
    size_t device_bytes() const { return buffer_ ? ggml_backend_buffer_get_size(buffer_) : 0; }
    const std::vector<int32_t> & ids() const { return map_.ids(); }
    ggml_tensor * lm_head() const { return lm_head_; }
    ggml_tensor * fold_weight() const { return fold_w_; }
    ggml_tensor * fold_bias() const { return fold_b_; }
    ggml_tensor * global_ids() const { return global_ids_; }

private:
    Inkling2ShortlistMap map_;
    std::vector<int32_t> canonical_ids_;
    std::vector<int32_t> last_prompt_;
    std::vector<int32_t> pending_cold_obs_;
    int vocab_size_ = 0;
    int eos_id_ = -1;
    int eos_chat_id_ = -1;
    ggml_context * ctx_ = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
    ggml_tensor * full_lm_ = nullptr;
    ggml_tensor * full_fw_ = nullptr;
    ggml_tensor * full_fb_ = nullptr;
    ggml_tensor * lm_head_ = nullptr;     // Q4_0 [n_embd, 32768]
    ggml_tensor * fold_w_ = nullptr;      // Q8_0/F16 [rank, 32768]
    ggml_tensor * fold_b_ = nullptr;      // F32 [32768]
    ggml_tensor * global_ids_ = nullptr;  // I32 [1, 32768]
};

} // namespace luce::common

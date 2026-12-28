// Shared asynchronous Mode 5 KVFlash scoring worker for concurrent paged
// engines (Qwen3.5 and Muse Glimmer). Single-threaded callers enqueue scoring
// jobs per slot with generation counters so stale results from retired slots
// are dropped cleanly.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace luce::common {

class KvFlashAsyncScorer {
public:
    using ScoreFn = std::function<bool(const std::vector<int32_t> & prompt,
                                       int chunk_tokens,
                                       std::vector<float> & out_scores,
                                       double & out_ms,
                                       int & out_segs)>;

    KvFlashAsyncScorer() = default;
    ~KvFlashAsyncScorer() { stop(); }

    KvFlashAsyncScorer(const KvFlashAsyncScorer &) = delete;
    KvFlashAsyncScorer & operator=(const KvFlashAsyncScorer &) = delete;

    void resize(int n_slots) {
        std::lock_guard<std::mutex> lk(mu_);
        slots_.resize(n_slots > 0 ? static_cast<size_t>(n_slots) : 0);
    }

    bool enabled() const { return enabled_; }

    void start(ScoreFn fn) {
        if (thread_.joinable() || !fn) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = false;
            q_.clear();
            for (Slot & sl : slots_) {
                ++sl.gen;
                sl.pending = false;
                sl.ready = false;
                sl.scores.clear();
            }
        }
        fn_ = std::move(fn);
        enabled_ = true;
        thread_ = std::thread([this]() {
            while (true) {
                Job job;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [this]() { return stop_ || !q_.empty(); });
                    if (stop_) return;
                    job = std::move(q_.front());
                    q_.pop_front();
                    if (job.slot < 0 || job.slot >= static_cast<int>(slots_.size()) ||
                        slots_[static_cast<size_t>(job.slot)].gen != job.gen) {
                        continue;
                    }
                }
                std::vector<float> scores;
                double ms = 0.0;
                int segs = 0;
                const bool ok = fn_(job.prompt, job.chunk_tokens, scores, ms, segs);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (job.slot >= 0 && job.slot < static_cast<int>(slots_.size())) {
                        Slot & sl = slots_[static_cast<size_t>(job.slot)];
                        if (sl.gen == job.gen) {
                            sl.pending = false;
                            sl.ready = true;
                            sl.ok = ok;
                            sl.ms = ms;
                            sl.segs = segs;
                            sl.scores = std::move(scores);
                        }
                    }
                }
                cv_.notify_all();
            }
        });
    }

    void stop() {
        if (!thread_.joinable()) {
            enabled_ = false;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            q_.clear();
        }
        cv_.notify_all();
        thread_.join();
        enabled_ = false;
        fn_ = {};
    }

    void clear_slot(int slot) {
        if (!enabled_ || slot < 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= static_cast<int>(slots_.size())) return;
        Slot & sl = slots_[static_cast<size_t>(slot)];
        ++sl.gen;
        sl.pending = false;
        sl.ready = false;
        sl.scores.clear();
    }

    void enqueue(int slot, int chunk_tokens, const std::vector<int32_t> & prompt) {
        if (!enabled_ || slot < 0) return;
        Job job;
        job.slot = slot;
        job.chunk_tokens = chunk_tokens;
        job.prompt = prompt;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (slot >= static_cast<int>(slots_.size())) return;
            Slot & sl = slots_[static_cast<size_t>(slot)];
            ++sl.gen;
            sl.pending = true;
            sl.ready = false;
            sl.ok = false;
            sl.scores.clear();
            job.gen = sl.gen;
            q_.push_back(std::move(job));
        }
        cv_.notify_one();
    }

    bool pending(int slot) const {
        if (!enabled_ || slot < 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= static_cast<int>(slots_.size())) return false;
        const Slot & sl = slots_[static_cast<size_t>(slot)];
        return sl.pending && !sl.ready;
    }

    bool take(int slot, std::vector<float> & out_scores, double & out_ms, int & out_segs) {
        if (!enabled_ || slot < 0) return false;
        std::unique_lock<std::mutex> lk(mu_);
        if (slot >= static_cast<int>(slots_.size())) return false;
        Slot & sl = slots_[static_cast<size_t>(slot)];
        if (!sl.pending && !sl.ready) return false;
        cv_.wait(lk, [this, &sl]() { return stop_ || !sl.pending; });
        if (!sl.ready) return false;
        const bool ok = sl.ok;
        out_ms = sl.ms;
        out_segs = sl.segs;
        out_scores = std::move(sl.scores);
        sl.ready = false;
        return ok;
    }

private:
    struct Job {
        int slot = -1;
        uint64_t gen = 0;
        int chunk_tokens = 64;
        std::vector<int32_t> prompt;
    };
    struct Slot {
        uint64_t gen = 0;
        bool pending = false;
        bool ready = false;
        bool ok = false;
        double ms = 0.0;
        int segs = 0;
        std::vector<float> scores;
    };

    ScoreFn fn_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> q_;
    std::vector<Slot> slots_;
    std::thread thread_;
    bool stop_ = false;
    bool enabled_ = false;
};

}  // namespace luce::common

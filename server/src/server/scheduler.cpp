// Concurrent scheduler for --max-concurrency serving: the worker thread's
// iteration-level loop over a backend's BatchEngine decode slots.
//
// Split from http_server.cpp: this TU owns non-blocking admission (one
// prefill chunk per engine step, fused with the live decode batch), FIFO
// pool-full deferrals, per-slot streaming through ClientSendBuffer, and
// retirement. SSE emission, terminal errors, and HTTP response
// formatting are shared with the classic worker so both paths emit
// matching wire formats.

#include "admit_timing.h"
#include "http_server.h"
#include "scheduler_state.h"
#include "common/batching/batch_engine.h"
#include "common/output_constraint.h"
#include "common/spec_acceptance.h"
#include "common/kv/parallel_prefix_txn.h"
#include "response_error.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace luce::common {

namespace {

// Per-slot request state for the iteration-level scheduler. Indexed by the
// engine slot id returned from admit(), so scheduler and engine agree on
// which engine-owned state record a request owns. This remains the one
// external phase: sockets stay here, prompt/KV/sampler/progress stay in Qwen.
struct SchedSlot {
    ServerJob * job = nullptr;
    SocketHandle fd = kInvalidSocket;
    std::unique_ptr<SseEmitter> emitter;
    bool prefilling = false;
    // Prompt tokens still to prefill, less each step's grant (a step can end
    // its chunk early, so it may run low), and the new tokens the prompt
    // brought (StepPlanLimits::time_share_prompt_tokens). A recomputed
    // request counts as long.
    int prompt_left = 0;
    int prompt_new = 0;
    uint64_t admission_order = 0;
    // started_at: the request's arrival (total wall, DONE elapsed).
    // admitted_at: the successful attempt, where prefill_s starts;
    // the wait between them is queue_s (see admit_timing.h).
    std::chrono::steady_clock::time_point started_at{};
    std::chrono::steady_clock::time_point admitted_at{};
    std::chrono::steady_clock::time_point decode_started_at{};
    double prefill_s = 0.0;
    double queue_s = 0.0;
    int cached_prefix_tokens = 0;
    std::vector<int32_t> image_prefix_key;
    PrefixCaptureTxn cache_capture;
    // O(1) sampled cut fingerprint for find_prefix_leader() rejection.
    int leader_fp_cut = 0;
    uint64_t leader_fp = 0;
    int keep_prefix_slot = -1;
    int prefill_starved_steps = 0;
    int n_gen_cap = 0;
    int completion_tokens = 0;
    bool client_disconnected = false;
    bool stream_started = false;
    // Orphaned prefix leader: client disconnected mid-prefill while other
    // queued requests wait on this slot's in-flight cache_capture. Kept alive
    // solely until cache_capture resolves (or all waiters leave).
    bool capture_orphan = false;
    int suspend_count = 0;
    uint64_t resume_after_step = 0;
    int mixed_shed_count = 0;
    std::optional<ResponseError> error;
    bool finished = false;
    std::vector<int32_t> gen_tokens;   // committed + pending, in order
    int32_t pending_tok = -1;          // sampled, fed back next step
    // Buffered client output (see client_send_buffer.h): chunks append here and
    // a non-blocking flush runs every scheduler iteration, so one slow
    // reader can never head-of-line-block the shared decode loop.
    luce::common::ClientSendBuffer send_buffer;
    // Thinking-budget force-close, applied scheduler-side before the token
    // is fed back (the same rule as do_ar_decode, common/thinking_budget.h).
    luce::common::BudgetHook hook;
    luce::common::ThinkingBudget budget;
    bool degenerate_close = false;
    bool loop_close_armed = false;
    // Speculative verifier positions over the request's rounds (see
    // BatchEngine::DecodeOutput), for its /status perf record.
    luce::common::SpecAcceptanceStats acceptance;
};

// Outcome of one admission attempt. The cases differ in who owns the job
// afterwards: Admitted hands it to a slot, Deferred hands it back to the
// caller to retry at the head of the line, Loading parks it in disk_loading,
// and Retired means the job is already answered and holds nothing.
enum class AdmissionDisposition {
    Admitted,  // job owns an engine slot and its first token is on the wire
    Deferred,  // engine had no room; caller keeps the job and retries it first
    Loading,   // its disk snapshot is being read; retried first, without backoff
    Retired,   // job finished or failed during admission; no slot was taken
};

// Long prompts handed to the PFlash compression thread: the scheduler
// pushes, the compression thread pops. `inflight` counts jobs queued or
// currently running on the compression thread so swap-group release never
// runs while PFlash is touching backend drafter/GPU state.
struct PflashStageQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable done_cv;
    std::deque<ServerJob *> jobs;
    size_t inflight = 0;
    bool has_active = false;
    int active_prompt_tokens = 0;
    bool active_thinking = false;
    int active_max_output = 0;
    bool stop = false;
};

// Requests waiting for the prefix another slot is prefilling to be
// saved (see find_prefix_leader), oldest first. They hold no slot, so
// the line behind them keeps moving.
struct PrefixWaiter {
    ServerJob * job = nullptr;
    int leader = -1;
    uint64_t leader_order = 0;
    int cut = 0;
    int leader_left = 0;
    std::chrono::steady_clock::time_point since{};
    std::chrono::steady_clock::time_point progressed_at{};
};

// Final payloads of retired slots still draining to their sockets. The
// job is signalled done only once its bytes are out (or the deadline /
// hard error gives up) because the parked client thread closes the fd
// the moment it wakes.
struct DrainJob {
    ServerJob * job = nullptr;
    SocketHandle fd = kInvalidSocket;
    ClientSendBuffer send_buffer;
    std::chrono::steady_clock::time_point deadline{};
};

struct AdmissionCandidate {
    ServerJob * job = nullptr;
    ServerJob * dequeued_prev = nullptr;
    JobSource source = JobSource::None;
};

int resolve_degenerate_repeat_guard() {
    // Degenerate-run guard shared with do_ar_decode: explicit env override,
    // else 32 when the min-tokens floor is active, else off.
    static const int repeat_guard = [] {
        if (const char * s = std::getenv("LUCE_DEGENERATE_RUN_TOKENS")) {
            const int v = std::atoi(s);
            if (v >= 0) return v;
        }
        const char * f = std::getenv("LUCE_MIN_TOKENS");
        return (f && std::atoi(f) > 0) ? 32 : 0;
    }();
    return repeat_guard;
}

}  // namespace

// Iteration-level continuous-batching scheduler driving one BatchEngine on the
// serving thread. Owns per-slot state, deferred-head backoff, off-thread disk
// prefix reads, shared-prefix waiters, KV residency suspend/resume, non-blocking
// socket drains, and optional concurrent PFlash prompt compression.
class HttpServer::BatchScheduler {
public:
    BatchScheduler(HttpServer & server, BatchEngine & engine)
        : server_(server),
          engine_(engine),
          engine_checkpoints_(
              server.engine_checkpoints_.emplace(engine, server.checkpoints_)),
          n_slots_(engine.slot_count()),
          slots_((size_t)n_slots_),
          offload_budget_(server.config_.decode_kv_offload_bytes),
          max_decode_tokens_(engine.max_decode_tokens()),
          pflash_concurrent_(server.pflash_concurrent_serving()) {
        configure_prefix_cache();

        // The cache plans this engine's checkpoints; whether the disk cache
        // takes part is logged there.
        server_.kv_cache_.attach_engine(engine_checkpoints_);
        // Pins: disk marks checked against the catalog, and the pins with no KV
        // for these settings queued to warm at idle.
        server_.kv_cache_.load_pins(
            server_.shared_prefix_ram_cap(
                engine_checkpoints_.estimate_bytes(engine_.max_context())),
            engine_.max_context());
        publish_memory_report();

        // Hoisted per-iteration buffers — capacity persists across iterations.
        step_plan_.decode.reserve((size_t)n_slots_);
        step_plan_.prefills.reserve((size_t)n_slots_);
        prefill_candidates_.reserve((size_t)n_slots_);
        validation_scratch_.flags.reserve((size_t)n_slots_);
        residents_.reserve((size_t)n_slots_);

        start_pflash_worker();
    }

    ~BatchScheduler() { stop_pflash_worker(); }

    BatchScheduler(const BatchScheduler &) = delete;
    BatchScheduler & operator=(const BatchScheduler &) = delete;

    // Main scheduler loop. Every iteration walks the same five phases:
    //
    //   1. Admit    — fill every available slot (disk loads, deferred/backfill,
    //                 ready waiters, queue). Prefills advance inside later steps.
    //   2. Idle     — nothing live: service drains and loop back, where the
    //                 admission phase parks in the blocking dequeue.
    //   3. Step     — restore parked KV when feasible, plan/reserve the resident
    //                 cohort, and execute one batched engine step.
    //   4. Flush    — non-blocking write of buffered chunks; stalled readers drop.
    //   5. Reap     — service drains and retire finished slots so blocks are free.
    void run() {
        while (true) {
            reap_disconnected_waiters();
            if (server_.stopping_.load()) break;
            server_.service_cache_ops(&engine_);
            admit_phase();
            if (server_.stopping_.load()) break;

            if (live_slots_ == 0) {
                idle_phase();
                continue;
            }

            retire_disconnected_slots();
            if (live_slots_ == 0) continue;

            ++scheduler_step_;
            residency_phase();
            if (!plan_and_reserve_step()) continue;

            if (!execute_and_commit_step()) continue;
            flush_live_slots();
            reap_finished_slots();
        }
        shutdown();
    }

private:
    static constexpr auto kPrefixLeaderStall = std::chrono::seconds(30);
    static constexpr size_t kMaxSlotSendBuffer = 1u << 20;
    static constexpr auto kClientStallTimeout = std::chrono::seconds(30);
    static constexpr int kShortFirstSteps = 4;

    HttpServer & server_;
    BatchEngine & engine_;
    EngineCheckpoints & engine_checkpoints_;
    int n_slots_ = 0;
    std::vector<SchedSlot> slots_;
    uint64_t next_request_id_ = 1;
    uint64_t next_admission_order_ = 0;

    DeferredHead<ServerJob> deferred_;
    // Jobs whose disk prefix snapshot is currently being read off-thread (or
    // waiting for the active disk read slot). Held aside so unrelated RAM-hit
    // or cold requests are not head-of-line blocked by SSD I/O.
    std::vector<ServerJob *> disk_loading_;
    std::vector<PrefixWaiter> prefix_waiters_;
    std::vector<DrainJob> drains_;

    uint64_t scheduler_step_ = 0;
    int mixed_prefill_limit_ = 0;
    int mixed_prefill_token_limit_ = 0;

    // Cached live-slot count — incremented on admit, decremented on retire.
    int live_slots_ = 0;
    int published_live_count_ = -1;
    int published_prefill_count_ = -1;
    int published_parked_count_ = -1;
    size_t published_offloaded_bytes_ = 0;
    uint64_t published_dynamic_memory_bytes_ = 0;
    std::chrono::steady_clock::time_point last_memory_report_at_{};
    size_t offload_budget_ = 0;

    // Hoisted per-step planning, validation, and victim-ranking scratch.
    BatchEngine::StepPlan step_plan_;
    std::vector<PrefillCandidate> prefill_candidates_;
    StepValidationScratch validation_scratch_;
    std::vector<ResidentCandidate> residents_;
    size_t prefill_round_robin_start_ = 0;

    // Decode-turn time-sharing and short-prompt anti-starvation state.
    std::chrono::steady_clock::time_point decode_only_until_{};
    int max_decode_tokens_ = 0;
    int short_first_steps_ = 0;
    bool held_long_prompts_ = false;
    bool long_prompt_waiting_ = false;
    bool long_prompt_in_step_ = false;

    // Concurrent PFlash compression stage.
    bool pflash_concurrent_ = false;
    PflashStageQueue pflash_stage_;
    std::thread pflash_thread_;

    // ── Setup & Status Helpers ──────────────────────────────────────────────

    void configure_prefix_cache() {
        // State-only backups are the engine's on this path (0: it keeps none).
        server_.prefix_cache_.set_state_backup_bytes(
            engine_checkpoints_.supported()
                ? engine_checkpoints_.estimate_state_bytes(engine_.max_context()) : 0);
        if (!server_.config_.concurrent_prefix_cache) return;

        if (!engine_checkpoints_.supported()) {
            server_.prefix_cache_.disable();
            std::fprintf(stderr,
                "[pc] concurrent prefix cache disabled: engine does not support prefix store\n");
            return;
        }
        if (server_.backend_.snapshot_allowance_bytes() == 0) {
            server_.prefix_cache_.disable();
            std::fprintf(stderr,
                "[pc] concurrent prefix cache disabled: backend snapshot allowance is 0 bytes\n");
            return;
        }
        if (server_.config_.concurrent_prefix_cache_max_bytes ==
            ServerConfig::kPrefixCacheBudgetAuto) {
            const size_t per = engine_checkpoints_.estimate_bytes(engine_.max_context());
            if (per > 0) {
                const size_t bytes = server_.concurrent_prefix_budget(per, n_slots_);
                if (bytes == 0) {
                    server_.prefix_cache_.disable();
                    std::fprintf(stderr,
                        "[pc] concurrent prefix cache disabled: concurrent prefix budget is 0 bytes\n");
                } else {
                    server_.prefix_cache_.set_max_resident_bytes(bytes);
                    std::fprintf(stderr,
                        "[pc] concurrent prefix budget (auto): %zu MiB = %d slots, %zu MiB per "
                        "checkpoint at %d tokens\n",
                        bytes / (1024 * 1024), n_slots_, per / (1024 * 1024),
                        engine_.max_context());
                }
            } else {
                server_.prefix_cache_.disable();
                std::fprintf(stderr,
                    "[pc] concurrent prefix cache disabled: estimated checkpoint size is 0 bytes\n");
            }
            return;
        }

        const size_t configured = server_.config_.concurrent_prefix_cache_max_bytes;
        const size_t allowance = server_.backend_.snapshot_allowance_bytes();
        const bool bounded = (configured > 0) || (allowance != SIZE_MAX);
        const size_t bytes = configured > 0
            ? std::min(configured, allowance)
            : (allowance != SIZE_MAX ? allowance : 0);
        if (bounded && bytes == 0) {
            server_.prefix_cache_.disable();
            std::fprintf(stderr,
                "[pc] concurrent prefix cache disabled: backend snapshot allowance is 0 bytes\n");
        } else {
            if (configured > 0 && bytes < configured) {
                std::fprintf(stderr,
                    "[pc] concurrent prefix budget clamped to backend allowance: %zu MiB (configured %zu MiB)\n",
                    bytes / (1024 * 1024), configured / (1024 * 1024));
            }
            server_.prefix_cache_.set_resident_budget(bytes, bounded);
        }
    }

    bool parked(int slot) const {
        return offload_budget_ && engine_.kv_offload_state(slot).parked;
    }

    void set_keep_prefix_slot(SchedSlot & s, int new_slot) {
        if (s.keep_prefix_slot == new_slot) return;
        if (s.keep_prefix_slot >= 0) {
            server_.kv_cache_.release_prefix_slot(s.keep_prefix_slot);
        }
        s.keep_prefix_slot = new_slot;
        if (s.keep_prefix_slot >= 0) {
            server_.kv_cache_.hold_prefix_slot(s.keep_prefix_slot);
        }
    }

    void publish_live_count() {
        int prefilling = 0, parked_count = 0;
        size_t bytes = 0;
        for (int i = 0; i < n_slots_; ++i) {
            const SchedSlot & s = slots_[(size_t)i];
            if (!s.job) continue;
            const auto state = offload_budget_ ? engine_.kv_offload_state(i)
                                               : BatchEngine::KvOffloadState{};
            parked_count += state.parked;
            bytes += state.bytes;
            if (s.prefilling && !state.parked) ++prefilling;
        }
        if (live_slots_ == published_live_count_ &&
            prefilling == published_prefill_count_ &&
            parked_count == published_parked_count_ &&
            bytes == published_offloaded_bytes_) {
            return;
        }
        published_live_count_ = live_slots_;
        published_prefill_count_ = prefilling;
        published_parked_count_ = parked_count;
        published_offloaded_bytes_ = bytes;
        if (live_slots_ > 0) {
            server_.status_.set_concurrent_requests(
                live_slots_, prefilling, parked_count, bytes);
        } else {
            server_.status_.set_idle();
        }
        server_.broadcast_status();
    }

    void publish_memory_report() {
        server_.publish_memory_report();
        published_dynamic_memory_bytes_ = engine_.dynamic_memory_bytes();
        last_memory_report_at_ = std::chrono::steady_clock::now();
    }

    void finish_job(ServerJob * job) {
        server_.stop_job_stream(job);
        {
            std::lock_guard<std::mutex> lk(job->mu);
            job->done = true;
            job->cv.notify_one();
        }
        publish_memory_report();
    }

    // ── Non-blocking Drain Helpers ──────────────────────────────────────────

    void service_drains() {
        if (drains_.empty()) return;
        const auto now = std::chrono::steady_clock::now();
        for (size_t i = 0; i < drains_.size();) {
            DrainJob & d = drains_[i];
            const size_t pending_before = d.send_buffer.pending();
            bool ok = false;
            if (d.job) {
                std::lock_guard<std::mutex> lock(d.job->write_mu);
                ok = d.send_buffer.flush(d.fd);
            } else {
                ok = d.send_buffer.flush(d.fd);
            }
            if (d.send_buffer.pending() < pending_before) {
                d.deadline = std::chrono::steady_clock::now() + kClientStallTimeout;
            }
            if (!ok || d.send_buffer.empty() || now > d.deadline) {
                finish_job(d.job);
                drains_[i] = std::move(drains_.back());
                drains_.pop_back();
                continue;
            }
            ++i;
        }
    }

    // Non-blocking immediate response delivery for un-admitted jobs (errors,
    // n_gen_cap < 1, PFlash prep failures): flushes once without blocking and
    // hands any remainder to `drains_`, so a stalled client can never stall
    // scheduler_loop.
    void drain_buffer(ServerJob * job, ClientSendBuffer buf) {
        if (job->client_disconnected.load(std::memory_order_acquire)) {
            finish_job(job);
            return;
        }
        buf.mark_progress(std::chrono::steady_clock::now());
        bool drained = false;
        {
            std::lock_guard<std::mutex> lock(job->write_mu);
            drained = buf.flush(job->fd) ? buf.empty() : true;
        }
        if (drained || buf.pending() > kMaxSlotSendBuffer) {
            finish_job(job);
        } else {
            DrainJob d;
            d.job = job;
            d.fd = job->fd;
            d.send_buffer = std::move(buf);
            d.deadline = std::chrono::steady_clock::now() + kClientStallTimeout;
            drains_.push_back(std::move(d));
        }
    }

    void send_or_drain(ServerJob * job, std::string payload) {
        ClientSendBuffer buf;
        buf.append(payload);
        drain_buffer(job, std::move(buf));
    }

    // ── PFlash Staging Thread ───────────────────────────────────────────────

    bool pflash_wants(const ServerJob * job) const {
        if (!pflash_concurrent_ || job->pflash_prepared || job->req.images ||
            job->req.context_pruned) {
            return false;
        }
        return (int)job->req.prompt_tokens.size() >= server_.config_.pflash_threshold;
    }

    void pflash_prepare(ServerJob * job) {
        if (job->client_disconnected.load(std::memory_order_acquire)) return;
        const auto started = std::chrono::steady_clock::now();
        const int raw_tokens = (int)job->req.prompt_tokens.size();
        HttpServer::PreparedPrompt prepared = server_.prepare_prompt(job->req);
        if (prepared.error_status != 0) {
            job->pflash_error_status = prepared.error_status;
            job->pflash_error = std::move(prepared.error);
            return;
        }
        job->pflash_stats = std::move(prepared.pflash_stats);
        if (prepared.max_output > 0) {
            job->req.max_output = prepared.max_output;
        }
        job->req.pflash_chunk_scores = std::move(prepared.pflash_chunk_scores);
        if (prepared.compressed) {
            job->req.client_prompt_tokens = raw_tokens;
            job->req.prompt_tokens = std::move(prepared.tokens);
            // A view's generation prompt is where its next turn branches off.
            if (job->req.pin_end_token <= 0 && prepared.snapshot_cut > 0) {
                job->req.pin_end_token = prepared.snapshot_cut;
            }
            // A compressed prompt is not raw history: never persist it.
            job->req.disk_cache_policy.mode = DiskPrefixCacheMode::Off;
        }
        std::fprintf(stderr,
            "[pflash-concurrent] %s: %d -> %zu tokens in %.2fs\n",
            job->req.response_id.c_str(), raw_tokens,
            job->req.prompt_tokens.size(),
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count());
    }

    // Prepared jobs return to the head of the queue, behind the prepared
    // ones already waiting there, so they keep their order.
    void requeue_prepared(ServerJob * job) {
        std::lock_guard<std::mutex> lk(server_.queue_mu_);
        ServerJob ** link = &server_.queue_head_;
        while (*link && (*link)->pflash_prepared) link = &(*link)->next;
        job->next = *link;
        *link = job;
        if (!job->next) server_.queue_tail_ = job;
        server_.queue_cv_.notify_one();
    }

    void start_pflash_worker() {
        if (!pflash_concurrent_) return;
        pflash_thread_ = std::thread([this] {
            int head_bypasses = 0;
            for (;;) {
                ServerJob * job = nullptr;
                {
                    std::unique_lock<std::mutex> lk(pflash_stage_.mu);
                    pflash_stage_.cv.wait(lk, [this] {
                        return pflash_stage_.stop || !pflash_stage_.jobs.empty();
                    });
                    if (pflash_stage_.stop) return;
                    // Avoid head-of-line stalls where ~0.5s ViewStore continuations
                    // queue behind ~23s cold Turn-1 PFlash compresses. Cap overtaking
                    // at 2 consecutive picks so cold jobs never starve, and let a
                    // disconnected head drain immediately.
                    size_t pick = 0;
                    const ServerJob * head = pflash_stage_.jobs.front();
                    if (!head->client_disconnected.load(std::memory_order_acquire) &&
                        head_bypasses < 2 &&
                        server_.pflash_unified_views_.lineages_continued_by(
                            head->req.prompt_tokens).empty()) {
                        const size_t scan = std::min<size_t>(pflash_stage_.jobs.size(), 8);
                        for (size_t i = 1; i < scan; ++i) {
                            const ServerJob * cand = pflash_stage_.jobs[i];
                            if (cand->client_disconnected.load(std::memory_order_acquire)) {
                                continue;
                            }
                            if (!server_.pflash_unified_views_.lineages_continued_by(
                                    cand->req.prompt_tokens).empty()) {
                                pick = i;
                                break;
                            }
                        }
                    }
                    job = pflash_stage_.jobs[pick];
                    pflash_stage_.jobs.erase(pflash_stage_.jobs.begin() + (ptrdiff_t)pick);
                    pflash_stage_.has_active = true;
                    pflash_stage_.active_prompt_tokens = (int)job->req.prompt_tokens.size();
                    pflash_stage_.active_thinking = job->req.thinking_enabled;
                    pflash_stage_.active_max_output = job->req.max_output;
                    head_bypasses = (pick == 0) ? 0 : (head_bypasses + 1);
                }
                pflash_prepare(job);
                job->pflash_prepared = true;
                requeue_prepared(job);
                {
                    std::lock_guard<std::mutex> lk(pflash_stage_.mu);
                    pflash_stage_.has_active = false;
                    pflash_stage_.active_prompt_tokens = 0;
                    if (pflash_stage_.inflight > 0) --pflash_stage_.inflight;
                }
                pflash_stage_.done_cv.notify_all();
            }
        });
    }

    bool pflash_busy() {
        std::lock_guard<std::mutex> lk(pflash_stage_.mu);
        return pflash_stage_.inflight > 0;
    }

    void stop_pflash_worker() {
        if (!pflash_thread_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(pflash_stage_.mu);
            pflash_stage_.stop = true;
        }
        pflash_stage_.cv.notify_all();
        pflash_thread_.join();
    }

    // No response bytes are committed before admission, so a failed
    // preparation answers like a failed admission.
    void fail_preparation(ServerJob * job) {
        if (job->report_admission && job->pflash_error_status == 400) {
            job->admission = RoutingAdmission::unfit;
            finish_job(job);
            return;
        }
        const ParsedRequest & req = job->req;
        std::fprintf(stderr, "[server] request failed: %s\n",
                     job->pflash_error.c_str());
        const ResponseError error = job->pflash_error_status == 400
            ? ResponseError::invalid_request("invalid_request", job->pflash_error)
            : job->pflash_error_status == 503
            ? ResponseError::unavailable("unavailable", job->pflash_error)
            : ResponseError::internal("server_error", job->pflash_error);
        const json body = build_error_response(
            req.format, error, req.response_id);
        send_or_drain(job, server_.format_http_response(
            response_error_http_status(error),
            "application/json", body.dump() + "\n"));
    }

    // ── Shared-Prefix Waiters & Disconnect Handoff ──────────────────────────

    // The slot whose prefill will save the deepest prefix of this prompt, at
    // least shared_prefix_wait_min_tokens past what the prompt restores now
    // and short of the whole prompt; -1 when no live capture is worth the wait.
    int find_prefix_leader(const ServerJob * job) {
        const int min_tokens = server_.config_.shared_prefix_wait_min_tokens;
        const std::vector<int32_t> & prompt = job->req.prompt_tokens;
        if (min_tokens <= 0 || job->req.images ||
            !engine_checkpoints_.supported() || server_.prefix_cache_.disabled()) {
            return -1;
        }
        int leader = -1, best_cut = 0;
        for (int i = 0; i < n_slots_; ++i) {
            SchedSlot & s = slots_[(size_t)i];
            if (!s.job || !s.prefilling || parked(i)) continue;
            const int cut = s.cache_capture.target_tokens();
            const std::vector<int32_t> & other = !s.image_prefix_key.empty() ? s.image_prefix_key : s.job->req.prompt_tokens;
            if (cut < min_tokens || cut <= best_cut ||
                cut >= (int)prompt.size() || cut > (int)other.size()) {
                continue;
            }
            if (s.leader_fp_cut != cut) {
                s.leader_fp = luce::common::prefix_fp64(other.data(), cut);
                s.leader_fp_cut = cut;
            }
            if (luce::common::prefix_fp64(prompt.data(), cut) != s.leader_fp ||
                !std::equal(prompt.begin(), prompt.begin() + cut,
                            other.begin())) {
                continue;
            }
            leader = i;
            best_cut = cut;
        }
        if (leader < 0) return -1;
        const int restorable = server_.prefix_cache_.lookup_candidate(
            prompt, (int)prompt.size() - 1).second;
        return best_cut - restorable >= min_tokens ? leader : -1;
    }

    // The oldest waiter whose wait is over: its leader saved the prefix (or
    // gave up on it), stopped prefilling, stalled, or its client left.
    ServerJob * take_ready_waiter() {
        const auto now = std::chrono::steady_clock::now();
        for (auto it = prefix_waiters_.begin(); it != prefix_waiters_.end(); ++it) {
            PrefixWaiter & w = *it;
            const SchedSlot & leader = slots_[(size_t)w.leader];
            const char * reason = nullptr;
            if (w.job->client_disconnected.load(std::memory_order_acquire)) {
                reason = "client left";
            } else if (!leader.job || leader.admission_order != w.leader_order ||
                       !leader.prefilling ||
                       leader.cache_capture.target_tokens() != w.cut) {
                reason = "prefix capture resolved";
            } else if (leader.prompt_left != w.leader_left) {
                w.leader_left = leader.prompt_left;
                w.progressed_at = now;
            } else if (now - w.progressed_at > kPrefixLeaderStall) {
                reason = "leader stalled";
            }
            if (!reason) continue;
            ServerJob * job = w.job;
            std::fprintf(stderr,
                "[pc] %s waited %.1fs for a %d-token shared prefix: %s\n",
                job->req.response_id.c_str(),
                std::chrono::duration<double>(now - w.since).count(),
                w.cut, reason);
            prefix_waiters_.erase(it);
            return job;
        }
        return nullptr;
    }

    bool has_live_waiters(int leader_idx, uint64_t leader_order, int cut) const {
        if (cut <= 0) return false;
        for (const PrefixWaiter & w : prefix_waiters_) {
            if (w.leader == leader_idx && w.leader_order == leader_order &&
                w.cut == cut &&
                !w.job->client_disconnected.load(std::memory_order_acquire)) {
                return true;
            }
        }
        return false;
    }

    // Returns true when the disconnected slot stays alive as a capture_orphan
    // to finish its shared-prefix capture for connected waiters.
    bool handle_slot_disconnect(int idx) {
        SchedSlot & s = slots_[(size_t)idx];
        s.client_disconnected = true;
        const bool keep_for_waiters =
            s.prefilling && !parked(idx) && s.cache_capture.active() &&
            has_live_waiters(idx, s.admission_order,
                             s.cache_capture.target_tokens());
        if (!keep_for_waiters) return false;
        if (!s.capture_orphan) {
            s.capture_orphan = true;
            server_.stop_job_stream(s.job, &s.send_buffer);
            s.send_buffer = ClientSendBuffer{};
            std::fprintf(stderr,
                "[pc] %s disconnected while prefilling %d-token shared "
                "prefix for waiting requests — finishing capture\n",
                s.job->req.response_id.c_str(),
                s.cache_capture.target_tokens());
        }
        return true;
    }

    // ── Slot Advancement & Retirement ───────────────────────────────────────

    // Advances one slot by a single sampled token — the post-sample path
    // shared by the first (prefill-logits) token and every decode-step token.
    void advance_slot(SchedSlot & s, int32_t tok) {
        const int repeat_guard = resolve_degenerate_repeat_guard();
        tok = s.budget.apply(tok).token;
        // The grammar moves with the token fed back, the budget's included.
        if (OutputConstraint * constraint = s.job->req.sampler.constraint.get()) {
            constraint->accept(tok);
        }
        s.gen_tokens.push_back(tok);
        const bool cont = server_.deliver_generation_token(
            s.job, s.job->req, *s.emitter, tok, s.completion_tokens,
            s.send_buffer);
        s.pending_tok = tok;
        if (!cont || (!request_ignores_eos(s.job->req) && engine_.token_is_eos(tok)) ||
            (int)s.gen_tokens.size() >= s.n_gen_cap) {
            s.finished = true;
            return;
        }
        // Single-token run guard (matches do_ar_decode's repeat break).
        if (repeat_guard > 0 && (int)s.gen_tokens.size() >= repeat_guard) {
            int run = 1;
            for (int j = (int)s.gen_tokens.size() - 2; j >= 0; --j) {
                if (s.gen_tokens[(size_t)j] != tok) break;
                run++;
            }
            if (run >= repeat_guard) {
                std::fprintf(stderr,
                    "[parallel] token %d repeated %d times — stopping slot\n",
                    tok, run);
                s.degenerate_close = true;
                s.finished = true;
                return;
            }
        }
        // Post-close repetition watchdog (periods 12..80), mirrors
        // do_ar_decode's sweep once the close sequence has fully injected.
        if (s.budget.forced_close() && !s.budget.injecting()) {
            const auto end = s.gen_tokens.end();
            const int avail = (int)s.gen_tokens.size();
            for (int P = 12; P <= 80; P++) {
                if (avail < 2 * P) break;
                if (std::equal(end - 2 * P, end - P, end - P)) {
                    std::fprintf(stderr,
                        "[parallel] post-close period=%d repeated — "
                        "stopping slot\n", P);
                    s.degenerate_close = true;
                    s.finished = true;
                    return;
                }
            }
        }
    }

    void retire_slot(int idx) {
        SchedSlot & s = slots_[(size_t)idx];
        if (!s.job) return;
        const ParsedRequest & req = s.job->req;
        s.cache_capture.cancel();
        // Stop monitor-thread heartbeats before queuing terminal frames.
        server_.stop_job_stream(s.job, &s.send_buffer);
        const auto retire_now = std::chrono::steady_clock::now();
        double decode_s = 0.0;
        if (s.prefilling && s.gen_tokens.empty()) {
            if (s.prefill_s == 0.0) {
                s.prefill_s = admit_timing(
                    s.started_at, s.admitted_at, retire_now).prefill_s;
            }
        } else {
            decode_s = std::chrono::duration<double>(
                retire_now - s.decode_started_at).count();
        }
        const int prompt_tokens = (int)req.prompt_tokens.size();
        GenTimings gen_timings{
            s.prefill_s,
            decode_s,
            /*cache_hit=*/s.cached_prefix_tokens > 0,
            /*cached_prefix_tokens=*/s.cached_prefix_tokens,
            /*prefilled_tokens=*/prompt_tokens - s.cached_prefix_tokens,
            /*effective_prompt_tokens=*/prompt_tokens,
        };
        gen_timings.queue_s = s.queue_s;
        gen_timings.pflash = s.job->pflash_stats;

        if (!s.error && !s.capture_orphan) {
            PerfRecord perf;
            perf.prompt_tokens = (int)req.prompt_tokens.size();
            perf.pflash = req.client_prompt_tokens >= 0;
            perf.completion_tokens = s.completion_tokens;
            const int computed_prompt_tokens =
                prompt_tokens - s.cached_prefix_tokens;
            perf.prefill_tok_s = s.prefill_s > 0.0
                ? (double)computed_prompt_tokens / s.prefill_s : 0.0;
            perf.decode_tok_s = decode_s > 0.0
                ? (double)s.completion_tokens / decode_s : 0.0;
            perf.spec_decode = s.acceptance.offered() > 0;
            perf.accept_rate = s.acceptance.rate();
            perf.thinking_enabled = req.thinking_enabled;
            perf.max_output = req.max_output;
            perf.has_tools = req.tools.is_array() && !req.tools.empty();
            server_.status_.record_perf(perf);
        }

        if (s.error) {
            if (!s.client_disconnected) {
                if (req.stream) {
                    for (const std::string & chunk :
                         s.emitter->emit_error(*s.error)) {
                        s.send_buffer.append(chunk);
                    }
                } else {
                    const json body = build_error_response(
                        req.format, *s.error, req.response_id);
                    s.send_buffer.append(server_.format_http_response(
                        response_error_http_status(*s.error),
                        "application/json", body.dump() + "\n"));
                }
            }
        } else if (req.stream && !s.client_disconnected) {
            const bool is_eos = !request_ignores_eos(req) &&
                !s.gen_tokens.empty() && engine_.token_is_eos(s.gen_tokens.back());
            auto final_chunks =
                s.emitter->emit_finish(
                    s.completion_tokens, &gen_timings,
                    s.n_gen_cap, is_eos, s.degenerate_close,
                    s.budget.forced_close());
            if (req.dropped_tool_call_out && s.emitter->dropped_tool_call()) {
                *req.dropped_tool_call_out = true;
            }
            if (req.dropped_tool_names_out && !s.emitter->dropped_tool_names().empty()) {
                *req.dropped_tool_names_out = s.emitter->dropped_tool_names();
            }
            if (req.finalized_tool_calls_out && req.finalized_tool_calls_set) {
                *req.finalized_tool_calls_out = s.emitter->tool_calls();
                *req.finalized_tool_calls_set = true;
            }
            for (const auto & chunk : final_chunks) {
                s.send_buffer.append(chunk);
            }
        } else if (!req.stream && !s.client_disconnected) {
            server_.send_nonstream_response(
                req, s.fd, *s.emitter, s.gen_tokens,
                s.n_gen_cap, s.budget.forced_close(),
                s.degenerate_close, gen_timings,
                &s.send_buffer, &s.acceptance);
        }
        // Before the reply goes out, which the client's next request follows.
        if (!s.error && !s.client_disconnected) {
            server_.remember_codec_turn(req, s.gen_tokens);
            if (s.completion_tokens > 0) {
                server_.remember_tool_turn(req, s.gen_tokens, *s.emitter);
            }
        }
        // Record session-end thermal hint AFTER emit_finish()/send_nonstream_response()
        // populated emitter->tool_calls(), and skip orphans or batches where
        // another live slot still carries tools.
        if (!s.capture_orphan) {
            bool other_live_has_tools = false;
            for (int i = 0; i < n_slots_; ++i) {
                if (i == idx) continue;
                const SchedSlot & other = slots_[(size_t)i];
                if (other.job && !other.finished && !other.capture_orphan &&
                    other.job->req.tools.is_array() && !other.job->req.tools.empty()) {
                    other_live_has_tools = true;
                    break;
                }
            }
            const bool made_tool_calls = s.emitter &&
                (s.emitter->finish_reason() == "tool_calls" || !s.emitter->tool_calls().empty());
            server_.status_.note_request_end(
                req.tools.is_array() && !req.tools.empty(),
                made_tool_calls,
                s.client_disconnected,
                other_live_has_tools);
        }

        const double elapsed_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - s.started_at).count();
        const int out_tokens = (int)s.gen_tokens.size();
        std::fprintf(stderr,
            "[server] chat DONE %s ok=%s in=%zu out=%d %.1fs %.1f tok/s "
            "finish=%s slot=%d queue=%.1fs prefill=%.1fs decode=%.1fs(%.1ftok/s) parallel\n",
            req.response_id.c_str(),
            s.error ? "false" : "true",
            req.prompt_tokens.size(), out_tokens, elapsed_s,
            elapsed_s > 0.0 ? out_tokens / elapsed_s : 0.0,
            s.client_disconnected ? "client_disconnect"
                                  : s.emitter->finish_reason().c_str(),
            idx, s.queue_s, s.prefill_s, decode_s,
            decode_s > 0.0 ? out_tokens / decode_s : 0.0);

        // Post-decode prefix capture: preserve long generated turns (e.g.
        // interleaved-thinking traces) before retire() discards live KV/GDN
        // state, eliminating 100s+ re-prefills on the next turn while keeping
        // s.keep_prefix_slot (the prompt checkpoint) as fallback.
        if (!s.error && !s.client_disconnected && !s.capture_orphan &&
            !s.degenerate_close && (!s.emitter || !s.emitter->stop_hit()) &&
            server_.kv_cache_.plans(req.images != nullptr && s.image_prefix_key.empty())) {
            constexpr size_t kMinPostDecodeTokens = 256;
            std::vector<int32_t> full_tokens;
            const auto & key_tokens = !s.image_prefix_key.empty()
                ? s.image_prefix_key : req.prompt_tokens;
            const size_t prompt_len = key_tokens.size();
            if (engine_.slot_committed_history(idx, full_tokens) &&
                full_tokens.size() >= prompt_len + kMinPostDecodeTokens &&
                std::equal(key_tokens.begin(), key_tokens.end(),
                           full_tokens.begin())) {
                const size_t gen_n = full_tokens.size() - prompt_len;
                // Require the engine's committed generated suffix to match the
                // scheduler's retained gen_tokens (allowing at most the final
                // pending AR token not yet fed back). Rejects DFlash overshoot
                // past EOS/cap/repeat-guard and any mid-burst substitution.
                const bool suffix_ok =
                    gen_n <= s.gen_tokens.size() &&
                    (gen_n == s.gen_tokens.size() || gen_n + 1 == s.gen_tokens.size()) &&
                    std::equal(full_tokens.begin() + static_cast<ptrdiff_t>(prompt_len),
                               full_tokens.end(), s.gen_tokens.begin());
                if (suffix_ok) {
                    auto post = server_.kv_cache_.plan_post_decode_capture(
                        full_tokens, (int)prompt_len, s.keep_prefix_slot, req.background);
                    if (post.active()) {
                        // The reply goes out first: the capture is ~70 ms at 32K
                        // and nothing the client reads depends on it. This thread
                        // admits the next request only after it finishes.
                        if (!s.client_disconnected) {
                            if (s.job) {
                                std::lock_guard<std::mutex> lock(s.job->write_mu);
                                s.send_buffer.flush(s.fd);
                            } else {
                                s.send_buffer.flush(s.fd);
                            }
                        }
                        const PrefixStoreEvent ev =
                            engine_.capture_slot_prefix(idx, post.ticket());
                        server_.kv_cache_.captured(
                            post, ev, full_tokens,
                            req.images ? DiskPrefixCacheMode::Off : req.disk_cache_policy.mode,
                            [&]() { return server_.session_replay_blob(req, s.emitter.get()); },
                            /*trim=*/false);
                        publish_memory_report();
                    }
                }
            }
        }

        // Preserve completed partial prefill progress on client disconnect so a
        // subsequent prompt after abort does not restart from scratch.
        if (s.client_disconnected && s.prefilling && !s.error && !parked(idx) &&
            server_.kv_cache_.plans(req.images != nullptr && s.image_prefix_key.empty())) {
            const int prefilled = engine_.slot_prefilled_tokens(idx);
            const auto & key_tokens = !s.image_prefix_key.empty()
                ? s.image_prefix_key : req.prompt_tokens;
            constexpr int kMinPartialPrefillGain = 2048;
            if (prefilled >= s.cached_prefix_tokens + kMinPartialPrefillGain &&
                prefilled < (int)key_tokens.size()) {
                auto partial = server_.kv_cache_.plan_partial_prefill_capture(
                    key_tokens, prefilled, s.keep_prefix_slot, req.background);
                if (partial.active()) {
                    const PrefixStoreEvent ev =
                        engine_.capture_slot_prefix(idx, partial.ticket());
                    server_.kv_cache_.captured(
                        partial, ev, key_tokens, DiskPrefixCacheMode::Off,
                        []() { return std::string{}; }, /*trim=*/false);
                }
            }
        }

        engine_.retire(idx);
        published_dynamic_memory_bytes_ = engine_.dynamic_memory_bytes();
        set_keep_prefix_slot(s, -1);
        // A retirement may have released the blocks the head job needs.
        deferred_.clear_backoff();
        // Before the reply goes out: the client's next request finds the
        // slot free.
        live_slots_--;
        server_.load_.vacate(
            req.tool_checks_pass ? s.job->waiting : nullptr,
            live_slots_, engine_.kv_pool_tokens().free);

        // Hand any undrained bytes to the drain list; the job stays parked
        // until they are out (or the drain gives up).
        bool drained = s.client_disconnected;
        if (!drained) {
            if (s.job) {
                std::lock_guard<std::mutex> lock(s.job->write_mu);
                drained = s.send_buffer.flush(s.fd) ? s.send_buffer.empty() : true;
            } else {
                drained = s.send_buffer.flush(s.fd) ? s.send_buffer.empty() : true;
            }
        }
        if (drained) {
            finish_job(s.job);
        } else if (s.send_buffer.pending() > kMaxSlotSendBuffer) {
            // Non-streaming output is materialized only at retirement, after
            // the live-slot cap check. Do not park an oversized final
            // response in drains when the client cannot accept it now.
            std::fprintf(stderr,
                "[parallel] slot %d final response exceeds client buffer "
                "cap -- dropping response\n", idx);
            finish_job(s.job);
        } else {
            DrainJob d;
            d.job = s.job;
            d.fd = s.fd;
            d.send_buffer = std::move(s.send_buffer);
            d.deadline = std::chrono::steady_clock::now() + kClientStallTimeout;
            drains_.push_back(std::move(d));
            // Publish freed live slot memory immediately rather than waiting
            // up to kClientStallTimeout for slow socket drains.
            publish_memory_report();
        }
        s = SchedSlot{};
        publish_live_count();
    }

    // ── Phase 1: Waiter Cleanup & Admission ─────────────────────────────────

    void reap_disconnected_waiters() {
        server_.kv_cache_.reap_reads();
        // Decode grows the slots' KV every step; parking and resuming move it.
        server_.load_.publish(live_slots_, engine_.kv_pool_tokens().free);
        // A waiter whose client left is finished now, even while every slot
        // is busy and nothing is admitted: the scheduler took it off the
        // queue, so nothing else would notice.
        for (auto it = prefix_waiters_.begin(); it != prefix_waiters_.end();) {
            if (!it->job->client_disconnected.load(std::memory_order_acquire)) {
                ++it;
                continue;
            }
            std::fprintf(stderr,
                "[pc] %s stopped waiting for a shared prefix: client left\n",
                it->job->req.response_id.c_str());
            finish_job(it->job);
            it = prefix_waiters_.erase(it);
        }
        // Drop disconnected disk-loading and deferred jobs immediately so
        // cancelled clients never hold up the head of the queue.
        for (auto it = disk_loading_.begin(); it != disk_loading_.end();) {
            if (!(*it)->client_disconnected.load(std::memory_order_acquire)) {
                ++it;
                continue;
            }
            server_.kv_cache_.drop_read(*it);
            finish_job(*it);
            it = disk_loading_.erase(it);
        }
        if (deferred_.active() &&
            deferred_.job->client_disconnected.load(std::memory_order_acquire)) {
            ServerJob * dropped = deferred_.drop();
            server_.kv_cache_.drop_read(dropped);
            finish_job(dropped);
        }
    }

    size_t current_backfill_limit(std::chrono::steady_clock::time_point now,
                                  bool backfill_blocked) const {
        if (!deferred_.active()) return 0;
        return deferred_.backfill_limit(
            now, deferred_.job->req.prompt_tokens.size(),
            engine_.kv_pool_tokens(), backfill_blocked);
    }

    AdmissionCandidate next_admission_candidate(
        std::chrono::steady_clock::time_point now,
        std::chrono::steady_clock::time_point & idle_admission_deadline,
        bool & disk_loading_checked,
        bool backfill_blocked,
        bool prefix_aware_blocked) {
        AdmissionCandidate cand;

        // 1. Poll off-thread disk prefix reads without head-of-line
        // blocking unrelated queued requests. Behind a deferred job only
        // the ones that may backfill.
        if (!disk_loading_checked && !disk_loading_.empty()) {
            const size_t max_len = deferred_.active()
                ? current_backfill_limit(now, backfill_blocked)
                : std::numeric_limits<size_t>::max();
            int ready_idx = -1;
            int first_idx = -1;
            for (size_t i = 0; i < disk_loading_.size(); ++i) {
                const ServerJob * item = disk_loading_[i];
                if (deferred_.active() &&
                    (item->req.prompt_tokens.size() > max_len ||
                     item->backfill_busy_wait == deferred_.wait_epoch)) {
                    continue;
                }
                if (first_idx < 0) first_idx = (int)i;
                if (server_.kv_cache_.read_done(item)) {
                    ready_idx = (int)i;
                    break;
                }
            }
            if (ready_idx < 0 && !server_.kv_cache_.has_active_read()) {
                ready_idx = first_idx;  // kick off the next queued disk read
            }
            if (ready_idx >= 0) {
                cand.job = disk_loading_[(size_t)ready_idx];
                disk_loading_.erase(disk_loading_.begin() + ready_idx);
                cand.source = deferred_.active() ? JobSource::BackfilledDisk
                                                 : JobSource::DiskLoading;
                return cand;
            }
            if (!deferred_.active()) {
                disk_loading_checked = true;
            }
        }

        // 2. Retry the deferred job when its backoff expires; while its
        // backoff is active, allow bounded backfilling of strictly shorter
        // prompts that fit the currently free KV pool without starving it.
        if (deferred_.active()) {
            if (ServerJob * ready_deferred = deferred_.take_ready(now)) {
                cand.job = ready_deferred;
                cand.source = JobSource::DeferredRetry;
                return cand;
            }
            if (const size_t max_short = current_backfill_limit(now, backfill_blocked)) {
                cand.job = server_.try_dequeue_shorter_than(
                    max_short, 16, deferred_.wait_epoch, &cand.dequeued_prev);
                if (cand.job) {
                    cand.source = JobSource::BackfilledQueue;
                }
            }
            return cand;  // either backfilled job or empty (stop admitting)
        }

        // 3. Waiters whose shared prefix is ready (they were dequeued
        // before anything still in the queue).
        if (ServerJob * waiter = take_ready_waiter()) {
            cand.job = waiter;
            cand.source = JobSource::ReadyWaiter;
            return cand;
        }

        // 4. Dequeue a fresh job from the queue (blocking only when fully idle).
        if (live_slots_ == 0 && drains_.empty() && disk_loading_.empty() && !pflash_busy()) {
            // Fully idle: no stream is waiting on us, so give the scratch
            // memory back and park in a blocking dequeue.
            publish_live_count();
            server_.backend_.release_scratch();
            // Prefixes pinned while busy reach disk now, and the catalog's
            // timed save and expiry run.
            server_.kv_cache_.flush_pins();
            // Then the pins with no KV here are warmed, one at a time, once
            // the server has been idle for a moment.
            const bool can_warm =
                !server_.residency_released_.load(std::memory_order_acquire);
            if (can_warm && server_.kv_cache_.warm_pending() &&
                server_.config_.shared_prefix_warm_grace_ms > 0) {
                cand.job = server_.dequeue_for(
                    std::chrono::milliseconds(
                        server_.config_.shared_prefix_warm_grace_ms));
                server_.service_cache_ops(&engine_);
            }
            while (can_warm && !cand.job && !server_.stopping_.load() &&
                   server_.kv_cache_.warm_pending() &&
                   !server_.has_pending_jobs() &&
                   server_.kv_cache_.warm_next_on_engine([this] {
                       return server_.has_pending_jobs() || server_.stopping_.load();
                   })) {
                server_.backend_.release_scratch();
                publish_memory_report();
            }
            if (!cand.job) {
                cand.job = !server_.kv_cache_.reads_to_reap()
                    ? server_.dequeue(&engine_)
                    : server_.dequeue_for(std::chrono::milliseconds(5));
                server_.service_cache_ops(&engine_);
            }
            if (cand.job) cand.source = JobSource::FreshWokeFromIdle;
            return cand;
        }

        if (live_slots_ == 0 && drains_.empty()) {
            // Disk reads or PFlash compression may still be in flight.
            cand.job = server_.dequeue_for(std::chrono::milliseconds(2));
            server_.service_cache_ops(&engine_);
            if (!cand.job && pflash_busy()) {
                std::unique_lock<std::mutex> lk(pflash_stage_.mu);
                pflash_stage_.done_cv.wait_for(lk, std::chrono::milliseconds(2), [this] {
                    return pflash_stage_.inflight == 0;
                });
            }
            if (cand.job) cand.source = JobSource::FreshQueue;
            return cand;
        }

        // A fresh idle transition may spend its bounded batching window here;
        // all ongoing decode paths only poll.
        if (idle_admission_deadline > now) {
            cand.job = server_.dequeue_for(idle_admission_deadline - now);
            server_.service_cache_ops(&engine_);
            if (!cand.job) {
                idle_admission_deadline = {};
            } else {
                cand.source = JobSource::FreshQueue;
            }
            return cand;
        }

        if (!prefix_aware_blocked && server_.kv_cache_.plans(false)) {
            cand.job = server_.try_dequeue_prefix_aware(
                [this](const ServerJob * item) {
                    return server_.prefix_cache_.fast_cached_prefix_len(
                        item->req.prompt_tokens);
                },
                /*max_scan=*/16, /*max_skips=*/4, /*min_gain=*/512,
                &cand.dequeued_prev);
            if (cand.job) {
                cand.source = cand.dequeued_prev != nullptr
                    ? JobSource::PromotedPrefix
                    : JobSource::FreshQueue;
            }
            return cand;
        }

        cand.job = server_.try_dequeue();
        if (cand.job) cand.source = JobSource::FreshQueue;
        return cand;
    }

    AdmissionDisposition admit_job(ServerJob * job) {
        const ParsedRequest & req = job->req;
        const auto started_at = job->arrived_at;
        // Everything before this attempt is queue_ms: the HTTP queue, Deferred retries,
        // a shared-prefix wait and PFlash compression. This attempt, if admitted,
        // is where prefill starts.
        const auto attempt_at = std::chrono::steady_clock::now();

        // Same thinking-budget n_gen math as the classic worker loop.
        const bool budget_active = req.thinking_opt_in;
        const int effective_think_ceiling = (req.per_req_phase1_cap >= 0)
            ? req.per_req_phase1_cap
            : server_.config_.think_max_tokens;
        const int eff_reply_for_n_gen = luce::common::reply_reserve_within(
            req.per_req_reply_budget >= 0 ? req.per_req_reply_budget
                                          : server_.config_.hard_limit_reply_budget,
            req.max_output);
        const int n_gen_cap = (budget_active && !req.thinking_unbounded_total)
            ? (std::min)(effective_think_ceiling + eff_reply_for_n_gen,
                         req.max_output)
            : req.max_output;

        if (n_gen_cap < 1) {
            // Degenerate ask: reply with an empty completion, no slot needed.
            auto emitter = server_.make_sse_emitter(req, usage_prompt_tokens(req));
            GenTimings t{
                0.0,
                0.0,
                /*cache_hit=*/false,
                /*cached_prefix_tokens=*/0,
                /*prefilled_tokens=*/0,
                /*effective_prompt_tokens=*/(int)req.prompt_tokens.size(),
            };
            if (req.stream) {
                ClientSendBuffer buf;
                buf.append(server_.format_sse_headers());
                for (const auto & c : emitter->emit_start()) buf.append(c);
                for (const auto & c : emitter->emit_finish(0, &t, n_gen_cap)) buf.append(c);
                drain_buffer(job, std::move(buf));
            } else {
                ClientSendBuffer buf;
                server_.send_nonstream_response(
                    req, job->fd, *emitter, {}, n_gen_cap, false, false, t, &buf);
                drain_buffer(job, std::move(buf));
            }
            return AdmissionDisposition::Retired;
        }

        if (!job->announced) {
            job->announced = true;
            std::fprintf(stderr,
                "[server] chat START %s format=%s stream=%s prompt_tokens=%zu "
                "max_tokens=%d live=%d parallel\n",
                req.response_id.c_str(), api_format_name(req.format),
                req.stream ? "true" : "false", req.prompt_tokens.size(),
                req.max_output, live_slots_);
        }

        // KvCache owns token policy; BatchEngine owns checkpoint payloads.
        // Unsupported engines never receive a plan, so cold fallback cannot
        // invalidate a valid entry.
        KvPlan cache_plan;
        std::vector<int32_t> image_key;
        if (req.images && engine_.supports_image_prefix_keys()) {
            image_key = req.images->cache_key(req.prompt_tokens);
        }
        const bool use_image_key = !image_key.empty();
        const auto & key_tokens = use_image_key ? image_key : req.prompt_tokens;
        const int img_prefix_cap = (req.images && !use_image_key)
            ? req.images->first_image_begin() : -1;
        const bool prefix_supported = (req.images && !use_image_key)
            ? server_.kv_cache_.plans_text_head(img_prefix_cap)
            : server_.kv_cache_.plans(false);
        if (prefix_supported) {
            KvPlanQuery query;
            query.owner = job;
            query.request_id = req.response_id.c_str();
            query.prompt = &key_tokens;
            query.disk_policy = req.images
                ? DiskPrefixCachePolicy{DiskPrefixCacheMode::Off, 0}
                : req.disk_cache_policy;
            query.max_prefix_tokens = img_prefix_cap;
            query.background = req.background;
            // The shared-prefix cut, as on the single-sequence path: found
            // once, before this request's own region joins the ring.
            const auto boundaries = find_all_boundaries(
                key_tokens, server_.prefix_cache_.chat_markers());
            query.precomputed_boundaries = &boundaries;
            query.prefer_head = !req.images &&
                server_.shared_prefixes_.prefers_head(boundaries, !req.tools.empty());
            query.forced_cut = req.pin_end_token;
            if (query.prefer_head && query.forced_cut <= 0) {
                if (job->shared_prefix_cut < 0) {
                    job->shared_prefix_cut =
                        server_.shared_prefixes_.cut(key_tokens, boundaries);
                    if (job->shared_prefix_cut > 0) {
                        std::fprintf(stderr, "[shared-prefix] %s cut=%d prompt=%zu\n",
                                     req.response_id.c_str(), job->shared_prefix_cut,
                                     key_tokens.size());
                    }
                    server_.kv_cache_.remember_prefix(key_tokens, boundaries);
                }
                query.forced_cut = job->shared_prefix_cut;
                query.learned_cut = query.forced_cut > 0;
            }
            query.queued_shared_prefix = [this, &key_tokens]() {
                return server_.queued_shared_prefix(key_tokens);
            };
            query.shared_prefix_min_tokens = server_.config_.shared_prefix_wait_min_tokens;
            if (server_.kv_cache_.plan(query, cache_plan) == KvCache::PlanStatus::loading) {
                return AdmissionDisposition::Loading;
            }
        }

        // Admission only claims the slot and queues the prompt. Prefill
        // advances one chunk per engine step alongside live decode.
        // When HTTP Unified PFlash v3 already compressed this prompt (preserving
        // discarded units in ViewStore), skip Mode 5's duplicate 0.8B drafter
        // forward on hip:1 and manage KVFlash's pool via GPU-K2 TF-Rewind.
        cache_plan.plan.skip_mode5_drafter = (req.client_prompt_tokens >= 0);
        cache_plan.plan.pflash_chunk_scores = req.pflash_chunk_scores;
        const bool pass_plan = prefix_supported ||
            (engine_.supports_coop_kvflash_scores() &&
             (cache_plan.plan.skip_mode5_drafter ||
              !cache_plan.plan.pflash_chunk_scores.empty()));
        const PrefixStorePlan & requested_plan = cache_plan.plan;
        auto ar = req.images
            ? engine_.admit_images(
                  next_request_id_, req.prompt_tokens, req.sampler, req.images,
                  pass_plan ? &requested_plan : nullptr)
            : pass_plan
            ? engine_.admit_with_prefix(
                  next_request_id_, req.prompt_tokens, req.sampler,
                  requested_plan)
            : engine_.admit_bounded(
                  next_request_id_, req.prompt_tokens, req.sampler,
                  (std::min)(n_gen_cap, engine_.max_context() -
                                            (int)req.prompt_tokens.size() + 1));

        const PrefixStoreAdmission & prefix = ar.prefix_store;
        const std::string prefix_protocol_error = server_.kv_cache_.admitted(
            cache_plan, prefix,
            ar.status == BatchEngine::AdmitResult::Status::admitted,
            req.response_id.c_str());
        if (!prefix_protocol_error.empty() || prefix.invalidated.valid() ||
            cache_plan.disk_restore) {
            publish_memory_report();
        }
        PrefixCaptureTxn & prepared_capture = cache_plan.capture;
        if (!prefix_protocol_error.empty()) {
            if (ar.status == BatchEngine::AdmitResult::Status::admitted)
                engine_.retire(ar.slot);
            ar.status = BatchEngine::AdmitResult::Status::failed;
            ar.error = "prefix admission protocol violation: " +
                prefix_protocol_error;
        }

        // Invalid restore cleanup deliberately precedes the status handling
        // below. Every non-admitted outcome releases the untouched capture
        // reservation so the next request can plan its own.
        if (ar.status == BatchEngine::AdmitResult::Status::capacity_exceeded) {
            prepared_capture.cancel();
            if (job->report_admission) {
                job->admission = RoutingAdmission::unfit;
                finish_job(job);
            } else {
                const ResponseError error = ResponseError::invalid_request(
                    "admission_failed", "admission failed: " + ar.error);
                const json body = build_error_response(
                    req.format, error, req.response_id);
                send_or_drain(job, server_.format_http_response(
                    response_error_http_status(error),
                    "application/json", body.dump() + "\n"));
            }
            return AdmissionDisposition::Retired;
        }
        if (ar.status == BatchEngine::AdmitResult::Status::busy) {
            prepared_capture.cancel();
            // A routed prompt the drafter already scored waits for this
            // model rather than being scored again for another.
            if (job->report_admission && !job->pflash_prepared) {
                job->admission = RoutingAdmission::busy;
                finish_job(job);
                return AdmissionDisposition::Retired;
            }
            return AdmissionDisposition::Deferred;
        }
        if (ar.status != BatchEngine::AdmitResult::Status::admitted) {
            prepared_capture.cancel();
            std::fprintf(stderr, "[server] admit failed: %s\n",
                         ar.error.c_str());
            const ResponseError error = ResponseError::internal(
                "admission_failed", "admission failed: " + ar.error);
            const json body = build_error_response(
                req.format, error, req.response_id);
            send_or_drain(job, server_.format_http_response(
                response_error_http_status(error),
                "application/json", body.dump() + "\n"));
            return AdmissionDisposition::Retired;
        }
        next_request_id_++;
        server_.kv_cache_.restored(cache_plan, prefix, key_tokens, req.client);

        // Commit response bytes only after admission. A busy routed request
        // can still try another model; no tokenizer/model identity is on wire.
        auto emitter = server_.make_sse_emitter(req, usage_prompt_tokens(req));
        ClientSendBuffer init_send_buffer;
        bool stream_started = false;
        const auto admit_now = std::chrono::steady_clock::now();
        init_send_buffer.mark_progress(admit_now);
        if (req.stream) {
            init_send_buffer.append(server_.format_sse_headers());
            for (const auto & c : emitter->emit_start()) {
                init_send_buffer.append(c);
            }
            bool ok = false;
            {
                std::lock_guard<std::mutex> lock(job->write_mu);
                ok = !job->client_disconnected.load(std::memory_order_acquire) &&
                     init_send_buffer.flush(job->fd);
            }
            if (!ok) {
                prepared_capture.cancel();
                engine_.retire(ar.slot);
                finish_job(job);
                return AdmissionDisposition::Retired;
            }
            // Only arm monitor-thread heartbeats once HTTP/SSE headers have
            // completely drained to the socket, preventing a heartbeat comment
            // from interleaving into partial response headers.
            if (init_send_buffer.empty()) {
                server_.start_job_stream(job);
                stream_started = true;
            }
        }

        SchedSlot & s = slots_[(size_t)ar.slot];
        s = SchedSlot{};
        s.job = job;
        s.fd = job->fd;
        s.prefilling = true;
        s.stream_started = stream_started;
        s.admission_order = next_admission_order_++;
        s.started_at = started_at;
        s.admitted_at = attempt_at;
        s.queue_s = admit_timing(started_at, attempt_at, attempt_at).queue_s;
        s.decode_started_at = attempt_at;  // sane on prefill failure
        s.cached_prefix_tokens = prefix.restored.tokens;
        s.image_prefix_key = std::move(image_key);
        s.prompt_left = (int)req.prompt_tokens.size() - prefix.restored.tokens;
        s.prompt_new = s.prompt_left;
        s.cache_capture = std::move(prepared_capture);
        set_keep_prefix_slot(s, cache_plan.restore_slot);
        s.n_gen_cap = std::min(
            n_gen_cap,
            engine_.max_context() - (int)req.prompt_tokens.size() + 1);
        s.emitter = std::move(emitter);
        s.send_buffer = std::move(init_send_buffer);
        if (budget_active && !server_.config_.think_close_token_ids.empty() &&
            server_.config_.hard_limit_reply_budget > 0) {
            s.hook.close_token_ids = server_.config_.think_close_token_ids;
            s.hook.marker_token_ids = server_.config_.think_marker_token_ids;
            if (!req.started_in_thinking) {
                s.hook.open_token_ids = server_.resolve_think_open_token_ids();
            }
            s.hook.hard_limit_remaining = eff_reply_for_n_gen;
            s.hook.loop_repeats = server_.config_.thinking_loop_repeats;
        }
        s.budget = luce::common::ThinkingBudget(s.hook, s.n_gen_cap);
        live_slots_++;
        server_.load_.seat(job->waiting, live_slots_, engine_.kv_pool_tokens().free);
        server_.status_.note_request_start(req.tools.is_array() && !req.tools.empty());
        publish_live_count();
        publish_memory_report();
        publish_thermal_state();
        return AdmissionDisposition::Admitted;
    }

    void admit_phase() {
        auto idle_admission_deadline = std::chrono::steady_clock::time_point{};
        bool disk_loading_checked = false;
        bool backfill_blocked = false;
        bool prefix_aware_blocked = false;
        bool admitted_ready_waiter = false;
        int admit_attempts = 0;
        const int max_admit_attempts =
            std::max(16, n_slots_ * 4 + static_cast<int>(prefix_waiters_.size()));

        while (live_slots_ < n_slots_ && !server_.stopping_.load() &&
               admit_attempts < max_admit_attempts) {
            ++admit_attempts;
            const auto now = std::chrono::steady_clock::now();
            AdmissionCandidate cand = next_admission_candidate(
                now, idle_admission_deadline, disk_loading_checked,
                backfill_blocked, prefix_aware_blocked);
            ServerJob * job = cand.job;
            if (!job) break;  // queue empty: go decode what is already live

            if (job->client_disconnected.load(std::memory_order_acquire)) {
                server_.kv_cache_.drop_read(job);
                finish_job(job);
                continue;
            }
            if (pflash_wants(job)) {
                job->req.pflash_cached_prefix = server_.restorable_prefix_tokens(
                    job->req.prompt_tokens, job->req.disk_cache_policy);
                {
                    std::lock_guard<std::mutex> lk(pflash_stage_.mu);
                    pflash_stage_.jobs.push_back(job);
                    ++pflash_stage_.inflight;
                }
                pflash_stage_.cv.notify_one();
                continue;
            }
            if (job->pflash_error_status != 0) {
                fail_preparation(job);
                continue;
            }
            if (job_source_is_fresh(cand.source)) {
                const int leader = find_prefix_leader(job);
                if (leader >= 0) {
                    const SchedSlot & l = slots_[(size_t)leader];
                    const auto wnow = std::chrono::steady_clock::now();
                    PrefixWaiter w;
                    w.job = job;
                    w.leader = leader;
                    w.leader_order = l.admission_order;
                    w.cut = l.cache_capture.target_tokens();
                    w.leader_left = l.prompt_left;
                    w.since = wnow;
                    w.progressed_at = wnow;
                    std::fprintf(stderr,
                        "[pc] %s waits for the %d-token prefix %s is "
                        "prefilling (prompt %zu tokens)\n",
                        job->req.response_id.c_str(), w.cut,
                        l.job->req.response_id.c_str(),
                        job->req.prompt_tokens.size());
                    prefix_waiters_.push_back(w);
                    continue;
                }
            }

            const AdmissionDisposition outcome = admit_job(job);
            if (outcome == AdmissionDisposition::Loading) {
                disk_loading_.push_back(job);
                if (job_source_from_disk(cand.source)) disk_loading_checked = true;
                continue;  // non-blocking: admit other queued jobs while SSD reads
            }
            if (outcome == AdmissionDisposition::Deferred) {
                if (job_source_is_backfilled(cand.source)) {
                    job->backfill_busy_wait = deferred_.wait_epoch;
                    if (job_source_from_disk(cand.source)) {
                        disk_loading_.insert(disk_loading_.begin(), job);
                    } else {
                        server_.requeue_after(job, cand.dequeued_prev);
                    }
                    backfill_blocked = true;
                    break;
                }
                if (job_source_promoted_from_queue(cand.source)) {
                    // A promoted warm-prefix job that cannot fit must not
                    // displace the FIFO head into `deferred_`: return it to its
                    // queue spot and let the FIFO head try next.
                    server_.requeue_after(job, cand.dequeued_prev, /*undo_skips=*/true);
                    prefix_aware_blocked = true;
                    continue;
                }
                deferred_.defer(
                    job, job_source_was_deferred(cand.source),
                    std::chrono::steady_clock::now() + std::chrono::seconds(1));
                break;  // wait for a retire to free blocks
            }
            if (outcome == AdmissionDisposition::Admitted) {
                if (job_source_is_backfilled(cand.source)) {
                    deferred_.record_backfill_admitted();
                }
                if (job_source_is_ready_waiter(cand.source)) {
                    admitted_ready_waiter = true;
                    idle_admission_deadline = {};
                }
                if (!admitted_ready_waiter &&
                    job_source_woke_from_idle(cand.source) && n_slots_ > 1 &&
                    server_.config_.admission_coalesce_ms > 0) {
                    idle_admission_deadline =
                        std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(
                            server_.config_.admission_coalesce_ms);
                }
                continue;  // fill the remaining slots before step()
            }
        }
    }

    // ── Phase 2: Idle & Pre-Step Cancellations ──────────────────────────────

    void idle_phase() {
        service_drains();
        if (!disk_loading_.empty()) {
            if (!drains_.empty() || deferred_.active()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            return;
        }
        if (deferred_.active()) {
            // A defensive busy response with no live sequence must not turn
            // the worker into a tight retry loop. Real capacity releases clear
            // deferred_.retry_at in retire_slot().
            const auto now = std::chrono::steady_clock::now();
            if (deferred_.retry_at > now) {
                std::this_thread::sleep_until(std::min(
                    deferred_.retry_at, now + std::chrono::milliseconds(5)));
            }
            return;
        }
        if (!drains_.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    // Retire cancellations before spending another model step — except an
    // orphaned prefix leader whose in-flight capture is actively awaited
    // by connected waiters (handoff completes the capture then retires).
    void retire_disconnected_slots() {
        for (int i = 0; i < n_slots_; ++i) {
            SchedSlot & s = slots_[(size_t)i];
            if (!s.job) continue;
            const bool disconnected =
                s.client_disconnected ||
                s.job->client_disconnected.load(std::memory_order_acquire);
            if (!disconnected) continue;
            if (handle_slot_disconnect(i)) continue;
            s.finished = true;
            retire_slot(i);
        }
    }

    // ── Phase 3a: Residency Restore ─────────────────────────────────────────

    void residency_phase() {
        if (!offload_budget_) return;
        int resident = 0, oldest = -1;
        for (int i = 0; i < n_slots_; ++i) {
            if (!slots_[(size_t)i].job) continue;
            if (!parked(i)) { ++resident; continue; }
            if (oldest < 0 || slots_[(size_t)i].admission_order <
                              slots_[(size_t)oldest].admission_order) {
                oldest = i;
            }
        }
        // Drain resident requests before restoring the oldest parked slot,
        // unless the engine reports comfortable headroom. Repeat suspensions
        // apply a bounded step cooldown while residents remain active.
        const bool cooldown_clear = oldest >= 0 &&
            (resident == 0 || scheduler_step_ >= slots_[(size_t)oldest].resume_after_step);
        if (!cooldown_clear || (resident != 0 && !engine_.kv_restore_feasible(oldest))) {
            return;
        }
        const bool drained = resident == 0;
        const auto oldest_state = engine_.kv_offload_state(oldest);
        std::string error;
        if (engine_.restore_kv(oldest, error)) {
            auto & s = slots_[(size_t)oldest];
            if (oldest_state.recompute) {
                s.prefilling = true;
                s.prompt_left = std::numeric_limits<int>::max();
                s.prompt_new = std::numeric_limits<int>::max();
                s.pending_tok = -1;
                std::fprintf(stderr,
                    "[parallel] slot %d resumed via re-prefill\n", oldest);
            } else {
                std::fprintf(stderr,
                    "[parallel] slot %d resumed from RAM\n", oldest);
            }
            publish_live_count();
            publish_memory_report();
        } else if (!error.empty() && !oldest_state.recompute &&
                   engine_.evict_kv(oldest, slots_[(size_t)oldest].pending_tok, error)) {
            // A checkpoint copy that fails for a real reason does not
            // self-heal: drop the payload and park for recompute.
            std::fprintf(stderr,
                "[parallel] slot %d checkpoint lost; parked for recompute\n",
                oldest);
            publish_live_count();
            publish_memory_report();
        } else if (drained || !error.empty()) {
            auto & s = slots_[(size_t)oldest];
            s.error = to_response_error({GenerateErrorCode::DecodeFailed,
                error.empty()
                    ? "parked request cannot fit its KV state and next token in the pool"
                    : error});
            retire_slot(oldest);
        }
    }

    // ── Phase 3b: Cohort Planning & KV Reservation ──────────────────────────

    void arm_loop_close(int idx) {
        SchedSlot & s = slots_[(size_t)idx];
        if (!s.budget.looping() || s.loop_close_armed) return;
        s.budget.arm_loop_close();
        s.loop_close_armed = true;
        std::fprintf(stderr,
            "[parallel] %s thinking repeats itself after %zu tokens: "
            "closing it\n", s.job->req.response_id.c_str(),
            s.gen_tokens.size());
    }

    void build_step_plan() {
        step_plan_.decode.clear();
        prefill_candidates_.clear();
        for (int i = 0; i < n_slots_; ++i) {
            const auto & s = slots_[(size_t)i];
            if (!s.job || parked(i)) continue;
            if (!s.prefilling) {
                // A grammar masks one position at a time: no bursts.
                // While thinking, a burst must not reach the token the
                // budget replaces: none closes inside it.
                const bool budget_clear = s.budget.settled() ||
                    (max_decode_tokens_ > 0 &&
                     !s.budget.needs_ar_tail(max_decode_tokens_));
                if (!budget_clear) arm_loop_close(i);
                step_plan_.decode.push_back(
                    {i, s.pending_tok,
                     budget_clear && !s.job->req.sampler.constraint});
            } else {
                prefill_candidates_.push_back({i, s.admission_order});
            }
        }
        if (prefill_candidates_.empty()) {
            step_plan_.prefills.clear();
            long_prompt_waiting_ = false;
            held_long_prompts_ = false;
            long_prompt_in_step_ = false;
            return;
        }
        const bool decoders_turn = !step_plan_.decode.empty() &&
            std::chrono::steady_clock::now() < decode_only_until_;
        const auto limits = engine_.step_plan_limits((int)step_plan_.decode.size());
        const auto fits_one_step = [&](const PrefillCandidate & c) {
            return slots_[(size_t)c.slot].prompt_left <=
                   limits.max_prefill_tokens_per_sequence;
        };
        const auto is_bg_cand = [&](const PrefillCandidate & c) {
            const auto & s = slots_[(size_t)c.slot];
            return s.job && s.job->req.background;
        };
        long_prompt_waiting_ = !std::all_of(
            prefill_candidates_.begin(), prefill_candidates_.end(), fits_one_step);
        const bool all_long_are_bg = std::all_of(
            prefill_candidates_.begin(), prefill_candidates_.end(),
            [&](const PrefillCandidate & c) {
                return fits_one_step(c) || is_bg_cand(c);
            });
        held_long_prompts_ = !decoders_turn && long_prompt_waiting_ &&
            short_first_steps_ < kShortFirstSteps &&
            std::any_of(prefill_candidates_.begin(), prefill_candidates_.end(),
                        [&](const PrefillCandidate & c) {
                            return fits_one_step(c) && (!is_bg_cand(c) || all_long_are_bg);
                        });
        if (held_long_prompts_) {
            prefill_candidates_.erase(
                std::remove_if(prefill_candidates_.begin(), prefill_candidates_.end(),
                    [&](const PrefillCandidate & c) { return !fits_one_step(c); }),
                prefill_candidates_.end());
        }
        if (decoders_turn) {
            step_plan_.prefills.clear();
        } else {
            auto effective_limits = limits;
            if (mixed_prefill_limit_ > 0 && !step_plan_.decode.empty()) {
                effective_limits.max_prefill_sequences =
                    std::min(effective_limits.max_prefill_sequences, mixed_prefill_limit_);
                if (mixed_prefill_token_limit_ > 0) {
                    effective_limits.max_prefill_tokens_total = std::min(
                        effective_limits.max_prefill_tokens_total,
                        mixed_prefill_token_limit_);
                    effective_limits.max_prefill_tokens_per_sequence = std::min(
                        effective_limits.max_prefill_tokens_per_sequence,
                        mixed_prefill_token_limit_);
                }
            }
            // Leader-first + SRPT priority: unblock prefix_waiters in 1x prefill time,
            // and drive closest-to-done prefills to completion instead of stalling all
            // slots in lockstep.
            size_t rr_start = prefill_round_robin_start_;
            const bool anti_starve_long =
                !held_long_prompts_ && long_prompt_waiting_ &&
                short_first_steps_ >= kShortFirstSteps;
            if (prefill_candidates_.size() > 1 && !anti_starve_long) {
                auto is_prefix_leader = [this](int slot_idx) {
                    for (const auto & w : prefix_waiters_) {
                        if (w.leader == slot_idx) return true;
                    }
                    return false;
                };
                for (auto & c : prefill_candidates_) {
                    const auto & s = slots_[(size_t)c.slot];
                    const bool is_bg = s.job && s.job->req.background;
                    const bool starved = s.prefill_starved_steps >= kShortFirstSteps;
                    const uint64_t tier = is_prefix_leader(c.slot) ? 0ULL
                        : (!is_bg && starved) ? 1ULL
                        : starved ? 2ULL
                        : (!is_bg) ? 3ULL
                        : 4ULL;
                    const uint64_t rem = starved
                        ? 0ULL
                        : (uint64_t)std::max(0, s.prompt_left);
                    c.order = (tier << 56) | ((rem & 0xFFFFFFULL) << 32) |
                              (c.order & 0xFFFFFFFFULL);
                }
                if (step_plan_.decode.empty() && long_prompt_waiting_) {
                    const int needed = std::max(
                        1,
                        (effective_limits.max_prefill_tokens_total +
                         effective_limits.max_prefill_tokens_per_sequence - 1) /
                            effective_limits.max_prefill_tokens_per_sequence);
                    effective_limits.max_prefill_sequences =
                        std::min(effective_limits.max_prefill_sequences, needed);
                    rr_start = 0;
                }
            }
            plan_prefill_slices_in_place(
                prefill_candidates_, effective_limits, step_plan_.prefills,
                rr_start);
            for (PrefillSlice & slice : step_plan_.prefills) {
                const SchedSlot & ps = slots_[(size_t)slice.slot];
                if (!ps.job) continue;
                // Bound any engine-internal generation buffer (e.g. TF-Rewind)
                // strictly below the earliest ThinkingBudget forced-close token
                // (and disable buffering under active grammar constraints) so
                // committed KV always matches emitted tokens 1-to-1.
                if (ps.job->req.sampler.constraint) {
                    slice.max_tr_gen_tokens = 0;
                } else if (!ps.budget.settled()) {
                    slice.max_tr_gen_tokens =
                        ps.budget.remaining_before_forced_close();
                }
            }
        }
        long_prompt_in_step_ = std::any_of(
            step_plan_.prefills.begin(), step_plan_.prefills.end(),
            [&](const PrefillSlice & slice) {
                return slots_[(size_t)slice.slot].prompt_left >
                       limits.max_prefill_tokens_per_sequence;
            });
    }

    int find_orphan_eviction_victim() const {
        int orphan_victim = -1;
        int64_t orphan_reclaim = -1;
        uint64_t orphan_order = 0;
        for (int i = 0; i < n_slots_; ++i) {
            const SchedSlot & s = slots_[(size_t)i];
            if (!s.job || !s.capture_orphan || parked(i)) continue;
            const auto fp = engine_.kv_offload_footprint(i);
            if (orphan_victim < 0 ||
                fp.reclaimable_tokens > orphan_reclaim ||
                (fp.reclaimable_tokens == orphan_reclaim &&
                 s.admission_order > orphan_order)) {
                orphan_victim = i;
                orphan_reclaim = fp.reclaimable_tokens;
                orphan_order = s.admission_order;
            }
        }
        return orphan_victim;
    }

    void record_suspend_backoff(int victim) {
        SchedSlot & vs = slots_[(size_t)victim];
        const uint64_t cooldown = suspend_cooldown_steps(++vs.suspend_count);
        if (cooldown > 0) {
            vs.resume_after_step = scheduler_step_ + cooldown;
        }
    }

    // Attempts to free KV pool capacity by suspending, parking for recompute,
    // or failing one resident victim. Returns false when no decoder victim exists.
    bool evict_or_suspend_for_reserve() {
        residents_.clear();
        size_t used_bytes = 0;
        for (int i = 0; i < n_slots_; ++i) {
            if (!slots_[(size_t)i].job) continue;
            const auto state = engine_.kv_offload_state(i);
            used_bytes += state.bytes;
            if (!state.parked) {
                const auto fp = engine_.kv_offload_footprint(i);
                residents_.push_back({
                    i, classify_resident_tier(fp), fp.reclaimable_tokens,
                    slots_[(size_t)i].admission_order});
            }
        }
        rank_resident_victims(residents_, offload_budget_ != 0);

        bool saved = false;
        std::string error;
        if (offload_budget_ && residents_.size() > 1) {
            const size_t available =
                offload_budget_ - std::min(offload_budget_, used_bytes);
            for (const ResidentCandidate & cand : residents_) {
                const int victim = cand.slot;
                if (engine_.offload_kv(victim, available, error)) {
                    record_suspend_backoff(victim);
                    std::fprintf(stderr,
                        "[parallel] slot %d suspended to RAM (%zu bytes)\n",
                        victim, engine_.kv_offload_state(victim).bytes);
                    saved = true;
                    publish_live_count();
                    publish_memory_report();
                    break;
                }
            }
        }
        if (saved) return true;

        // No checkpoint fit the RAM cap: with recovery enabled, park the
        // highest-priority recomputable decoder for recompute; otherwise fail
        // the newest decoder before compute and retry the remaining cohort.
        int victim = -1, fallback = -1;
        for (const ResidentCandidate & cand : residents_) {
            const int candidate = cand.slot;
            if (slots_[(size_t)candidate].prefilling) continue;
            if (fallback < 0) fallback = candidate;
            if (offload_budget_ && engine_.kv_recomputable(candidate)) {
                victim = candidate;
                break;
            }
        }
        if (victim < 0) victim = fallback;
        if (victim < 0) return false;  // engines reserve prefills at admission

        auto & s = slots_[(size_t)victim];
        if (offload_budget_ && engine_.evict_kv(victim, s.pending_tok, error)) {
            record_suspend_backoff(victim);
            std::fprintf(stderr,
                "[parallel] slot %d parked for KV recompute\n", victim);
            publish_live_count();
            publish_memory_report();
        } else {
            s.error = to_response_error({GenerateErrorCode::DecodeFailed,
                error.empty()
                    ? "paged KV pool cannot fit the request's next decode token"
                    : "paged KV growth could not be preserved: " + error});
            retire_slot(victim);
        }
        return true;
    }

    bool plan_and_reserve_step() {
        build_step_plan();
        while (!engine_.reserve_decode(step_plan_)) {
            // A speculative burst is optional. Try a one-token round before
            // suspending a request to make room for a wider accepted chain.
            for (auto & input : step_plan_.decode) input.allow_speculation = false;
            if (engine_.reserve_decode(step_plan_)) break;

            // Drop any orphaned prefix leader directly instead of copying its
            // KV to RAM only to retire it on the next pass.
            const int orphan_victim = find_orphan_eviction_victim();
            if (orphan_victim >= 0) {
                retire_slot(orphan_victim);
                build_step_plan();
                continue;
            }
            if (!evict_or_suspend_for_reserve()) break;
            build_step_plan();
        }
        if (!prefill_candidates_.empty()) ++prefill_round_robin_start_;
        if (step_plan_.decode.empty() && step_plan_.prefills.empty()) {
            return false;
        }
        if (!step_plan_.prefills.empty()) {
            for (int i = 0; i < n_slots_; ++i) {
                SchedSlot & s = slots_[(size_t)i];
                if (!s.job || !s.prefilling || parked(i)) continue;
                const bool scheduled = std::any_of(
                    step_plan_.prefills.begin(), step_plan_.prefills.end(),
                    [i](const PrefillSlice & sl) { return sl.slot == i; });
                if (scheduled) {
                    s.prefill_starved_steps = 0;
                } else {
                    ++s.prefill_starved_steps;
                }
            }
        }
        if (held_long_prompts_) {
            ++short_first_steps_;
        } else if (long_prompt_in_step_ || !long_prompt_waiting_) {
            short_first_steps_ = 0;
        }
        return true;
    }

    // ── Phase 3c: Step Execution, Shedding & Commit ─────────────────────────

    BatchEngine::StepResult run_validated_step() {
        BatchEngine::StepResult result = engine_.step(step_plan_);
        const uint64_t dyn_bytes = engine_.dynamic_memory_bytes();
        if (dyn_bytes != published_dynamic_memory_bytes_ ||
            (live_slots_ > 0 &&
             std::chrono::steady_clock::now() - last_memory_report_at_ >=
                 std::chrono::milliseconds(500))) {
            publish_memory_report();
        }
        const std::string protocol_error =
            validate_step_result(step_plan_, result, n_slots_, validation_scratch_);
        if (!protocol_error.empty()) {
            result.decode.clear();
            result.prefills.clear();
            result.state_clean = false;
            result.error = "engine step protocol violation: " + protocol_error;
        }
        return result;
    }

    // Clean mixed-step failure isolation: when a mixed prefill+decode step
    // fails before mutating device state (e.g. mixed graph VRAM OOM), shed
    // the prefill slices and retry decode-only so live decoding clients stay
    // healthy instead of failing the entire batch.
    void try_mixed_step_shedding(BatchEngine::StepResult & step_result) {
        if (step_result.ok() || !step_result.state_clean ||
            step_plan_.decode.empty() || step_plan_.prefills.empty()) {
            return;
        }
        const std::vector<PrefillSlice> shed = step_plan_.prefills;
        const std::string shed_error = step_result.error;
        std::fprintf(stderr,
            "[parallel] mixed step failed cleanly (%s) — shedding %zu "
            "prefill slice(s) and retrying decode-only\n",
            shed_error.c_str(), shed.size());
        step_plan_.prefills.clear();
        // One token per sequence: without the prefills a chain round could
        // reserve more pages than the step that just fit.
        for (auto & input : step_plan_.decode) input.allow_speculation = false;
        if (!engine_.reserve_decode(step_plan_)) return;

        step_result = run_validated_step();
        if (!step_result.ok()) return;

        decode_only_until_ =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
        if (shed.size() > 1) {
            // Try a narrower mixed batch (both sequence count and total
            // prefill rows) before charging any individual prefill a strike.
            mixed_prefill_limit_ =
                std::max(1, static_cast<int>(shed.size()) / 2);
            int shed_tokens = 0;
            for (const PrefillSlice & slice : shed) {
                shed_tokens += slice.max_tokens;
            }
            mixed_prefill_token_limit_ = std::max(1, shed_tokens / 2);
        } else {
            SchedSlot & ps = slots_[(size_t)shed[0].slot];
            if (ps.job && ++ps.mixed_shed_count >= 3) {
                ps.error = to_response_error(
                    {GenerateErrorCode::PrefillFailed, shed_error});
                ps.finished = true;
            }
        }
    }

    void update_prefill_time_share(
        std::chrono::steady_clock::time_point step_started) {
        if (step_plan_.prefills.empty()) return;
        if (!step_plan_.decode.empty()) {
            mixed_prefill_limit_ = 0;
            mixed_prefill_token_limit_ = 0;
        }
        const auto step_limits =
            engine_.step_plan_limits((int)step_plan_.decode.size());
        const int long_prompt_tokens = step_limits.time_share_prompt_tokens > 0
            ? step_limits.time_share_prompt_tokens
            : step_limits.max_prefill_tokens_per_sequence;
        long long prompt_work = 0;
        for (int i = 0; i < n_slots_; ++i) {
            const SchedSlot & s = slots_[(size_t)i];
            if (s.job && s.prefilling) prompt_work += s.prompt_new;
        }
        const bool long_prompt = prompt_work > long_prompt_tokens;
        for (const PrefillSlice & slice : step_plan_.prefills) {
            SchedSlot & s = slots_[(size_t)slice.slot];
            s.mixed_shed_count = 0;
            if (s.prompt_left != std::numeric_limits<int>::max()) {
                s.prompt_left = std::max(0, s.prompt_left - slice.max_tokens);
            }
        }
        if (long_prompt && !step_plan_.decode.empty()) {
            const double share = step_limits.prefill_time_share;
            if (share > 0.0 && share < 1.0) {
                const auto now = std::chrono::steady_clock::now();
                decode_only_until_ = now + std::chrono::duration_cast<
                    std::chrono::steady_clock::duration>(
                        (now - step_started) * ((1.0 - share) / share));
            }
        }
    }

    void commit_decode_outputs(const BatchEngine::StepResult & step_result) {
        for (const auto & out : step_result.decode) {
            if (out.slot < 0 || out.slot >= n_slots_) continue;
            SchedSlot & s = slots_[(size_t)out.slot];
            if (!s.job) continue;
            if (out.failed) {
                s.error = to_response_error(
                    {GenerateErrorCode::DecodeFailed, out.error});
                s.finished = true;
                continue;
            }
            const int room = s.n_gen_cap - (int)s.gen_tokens.size();
            const size_t generated = s.gen_tokens.size();
            consume_decode_output_tokens(out, [&](int32_t token) {
                if (s.finished) return false;
                advance_slot(s, token);
                return !s.finished;
            });
            if (out.spec_offered > 0) {
                s.acceptance.record_chain(
                    out.spec_accepted, out.spec_offered,
                    (int)(s.gen_tokens.size() - generated), room);
            }
        }
    }

    void commit_prefill_outputs(const BatchEngine::StepResult & step_result) {
        using PrefillStatus = BatchEngine::PrefillOutput::Status;
        for (const auto & out : step_result.prefills) {
            if (out.slot < 0 || out.slot >= n_slots_) continue;
            SchedSlot & s = slots_[(size_t)out.slot];
            if (!s.job) continue;
            if (out.prefix_store.attempted()) {
                const ParsedRequest & captured_req = s.job->req;
                const auto & key_tokens = !s.image_prefix_key.empty()
                    ? s.image_prefix_key : captured_req.prompt_tokens;
                server_.kv_cache_.captured(
                    s.cache_capture, out.prefix_store, key_tokens,
                    captured_req.images
                        ? DiskPrefixCacheMode::Off
                        : captured_req.disk_cache_policy.mode,
                    [this, &captured_req]() {
                        return server_.session_replay_blob(captured_req, nullptr);
                    });
                publish_memory_report();
                if (out.prefix_store.status == PrefixStoreEvent::Status::saved) {
                    set_keep_prefix_slot(
                        s,
                        EngineCheckpoints::of(out.prefix_store.ticket.checkpoint).cache_slot());
                }
                if (out.prefix_store.status == PrefixStoreEvent::Status::saved &&
                    out.status != PrefillStatus::completed &&
                    out.status != PrefillStatus::failed &&
                    !s.capture_orphan && !s.cache_capture.active() &&
                    (!captured_req.images || !s.image_prefix_key.empty())) {
                    const int committed_tok =
                        out.prefix_store.ticket.checkpoint.tokens;
                    const int committed_slot =
                        EngineCheckpoints::of(out.prefix_store.ticket.checkpoint)
                            .cache_slot();
                    auto followup = server_.kv_cache_.plan_followup_capture(
                        key_tokens, committed_tok, committed_slot, captured_req.background);
                    if (followup.active() &&
                        engine_.arm_followup_capture(
                            out.slot, followup.ticket(), committed_tok)) {
                        s.cache_capture = std::move(followup);
                    } else {
                        followup.cancel();
                    }
                }
            }
            if (out.status == PrefillStatus::failed) {
                s.error = to_response_error(
                    {GenerateErrorCode::PrefillFailed, out.error});
                s.finished = true;
                continue;
            }
            if (s.capture_orphan) {
                // Orphaned leader retires immediately once its capture lands
                // (or prefill finishes) so waiting requests can restore it.
                if (!s.cache_capture.active() ||
                    out.status == PrefillStatus::completed) {
                    s.finished = true;
                }
                continue;
            }
            if (out.status == PrefillStatus::completed) {
                s.prefilling = false;
                s.stream_started = true;  // never re-arm prefill heartbeats after decode starts
                publish_live_count();
                // A prefill lane just became reusable, so the FIFO head may
                // be admissible even though no KV blocks were retired.
                deferred_.clear_backoff();
                // Recompute continues the same generation: keep its original
                // timing boundary when gen_tokens is already non-empty.
                if (s.gen_tokens.empty()) {
                    s.decode_started_at = std::chrono::steady_clock::now();
                    s.prefill_s = admit_timing(
                        s.started_at, s.admitted_at, s.decode_started_at).prefill_s;
                }
                for (int32_t tok : out.committed_tokens) {
                    if (s.finished) break;
                    advance_slot(s, tok);
                    if (!s.gen_tokens.empty() && s.gen_tokens.back() != tok) {
                        // Fail-closed defense: committed engine KV holds `tok`, so never
                        // ignore or continue past an unexpected budget substitution.
                        s.error = to_response_error(
                            {GenerateErrorCode::DecodeFailed,
                             "prefill committed token diverged from budget substitution"});
                        s.finished = true;
                        break;
                    }
                }
                if (!s.finished) {
                    advance_slot(s, out.token);
                }
            }
        }
    }

    bool execute_and_commit_step() {
        const auto step_started =
            !step_plan_.prefills.empty() && !step_plan_.decode.empty()
                ? std::chrono::steady_clock::now()
                : std::chrono::steady_clock::time_point{};

        BatchEngine::StepResult step_result = run_validated_step();
        try_mixed_step_shedding(step_result);

        if (!step_result.ok()) {
            const std::string & error = step_result.error;
            std::fprintf(stderr,
                "[parallel] engine step failed: %s — "
                "failing all live requests\n", error.c_str());
            for (int i = 0; i < n_slots_; i++) {
                if (slots_[(size_t)i].job) {
                    slots_[(size_t)i].error = ResponseError::internal(
                        "engine_step_failed", error);
                    retire_slot(i);
                }
            }
            return false;
        }

        update_prefill_time_share(step_started);
        commit_decode_outputs(step_result);
        commit_prefill_outputs(step_result);
        return true;
    }

    // ── Phase 4 & 5: Non-blocking Flush & Reap ──────────────────────────────

    void flush_live_slots() {
        std::chrono::steady_clock::time_point now{};
        bool have_now = false;
        for (int i = 0; i < n_slots_; i++) {
            SchedSlot & s = slots_[(size_t)i];
            if (!s.job || s.client_disconnected || s.send_buffer.empty()) continue;
            bool flush_ok = false;
            {
                std::lock_guard<std::mutex> lock(s.job->write_mu);
                flush_ok = s.send_buffer.flush(s.fd);
            }
            if (!flush_ok) {
                if (!handle_slot_disconnect(i)) {
                    s.finished = true;
                }
                continue;
            }
            if (s.send_buffer.empty()) {
                if (s.job->req.stream && s.prefilling && !s.stream_started) {
                    server_.start_job_stream(s.job);
                    s.stream_started = true;
                }
                continue;
            }
            if (!have_now) {
                now = std::chrono::steady_clock::now();
                have_now = true;
            }
            if (s.send_buffer.should_drop(now, kClientStallTimeout,
                                          kMaxSlotSendBuffer)) {
                std::fprintf(stderr,
                    "[parallel] slot %d client stalled — dropping stream\n", i);
                if (!handle_slot_disconnect(i)) {
                    s.finished = true;
                }
            }
        }
    }

    void publish_thermal_state() {
        // Live-slot remaining prefill/decode work.
        if (live_slots_ > 0) {
            double remaining_decode = 0.0;
            int remaining_prefill = 0;
            for (int i = 0; i < n_slots_; i++) {
                const SchedSlot & s = slots_[(size_t)i];
                if (!s.job || s.finished) continue;
                const ParsedRequest & req = s.job->req;
                if (s.prefilling) {
                    int pleft = s.prompt_left;
                    if (pleft == std::numeric_limits<int>::max()) {
                        // Parked slot resumed via KV recompute.
                        const size_t recompute = req.prompt_tokens.size() + s.gen_tokens.size();
                        pleft = recompute > (size_t)std::numeric_limits<int>::max()
                            ? std::numeric_limits<int>::max() : (int)recompute;
                    }
                    if (s.capture_orphan) {
                        const int target = s.cache_capture.target_tokens();
                        const int prompt_done = (std::max)(0, (int)req.prompt_tokens.size() - pleft);
                        pleft = target > prompt_done ? (target - prompt_done) : 0;
                    }
                    if (pleft > 0) remaining_prefill += pleft;
                }
                if (s.capture_orphan) continue;  // orphans retire once capture finishes; no decode
                const double expected = server_.status_.expected_completion_len(
                    req.thinking_enabled, req.max_output);
                double left = expected - s.completion_tokens;
                if (left < ServerStatus::kMinRemainingTokens) left = ServerStatus::kMinRemainingTokens;
                if (s.n_gen_cap > 0 && (double)(s.n_gen_cap - s.completion_tokens) < left) {
                    left = (double)(s.n_gen_cap - s.completion_tokens);
                }
                if (left > 0.0) remaining_decode += left;
            }
            server_.status_.set_concurrent_progress(remaining_decode, remaining_prefill);
        }

        // Scheduler-held waiting work (already dequeued from HttpServer::queue_head_).
        int wait_count = 0;
        int wait_prompt = 0;
        double wait_completion = 0.0;
        auto add_waiting = [&](const ParsedRequest & req, int skip_prefix) {
            ++wait_count;
            const int rem_p = (std::max)(0, (int)req.prompt_tokens.size() - skip_prefix);
            wait_prompt += rem_p;
            wait_completion += server_.status_.expected_completion_len(
                req.thinking_enabled, req.max_output);
        };
        if (deferred_.job) {
            add_waiting(deferred_.job->req, 0);
        }
        for (const ServerJob * loading : disk_loading_) {
            if (loading) add_waiting(loading->req, 0);
        }
        for (const PrefixWaiter & w : prefix_waiters_) {
            if (w.job) add_waiting(w.job->req, w.cut);
        }
        {
            std::lock_guard<std::mutex> lk(pflash_stage_.mu);
            for (const ServerJob * pj : pflash_stage_.jobs) {
                if (pj) add_waiting(pj->req, 0);
            }
            if (pflash_stage_.has_active) {
                ++wait_count;
                wait_prompt += (std::max)(0, pflash_stage_.active_prompt_tokens);
                wait_completion += server_.status_.expected_completion_len(
                    pflash_stage_.active_thinking, pflash_stage_.active_max_output);
            }
        }
        server_.status_.set_scheduler_waiting(wait_count, wait_prompt, wait_completion);
    }

    void reap_finished_slots() {
        service_drains();
        for (int i = 0; i < n_slots_; i++) {
            if (slots_[(size_t)i].job && slots_[(size_t)i].finished) {
                retire_slot(i);
            }
        }
        publish_thermal_state();
    }

    // ── Shutdown ────────────────────────────────────────────────────────────

    void fail_shutdown_job(ServerJob * job) {
        const ParsedRequest & req = job->req;
        const ResponseError error = ResponseError::unavailable(
            "server_shutting_down", "server shutting down");
        const json body = build_error_response(
            req.format, error, req.response_id);
        server_.send_response(job->fd, response_error_http_status(error),
                      "application/json", body.dump() + "\n");
        finish_job(job);
    }

    void shutdown() {
        // A prompt still being compressed returns to the queue below; the ones
        // not started yet are answered here.
        stop_pflash_worker();
        for (ServerJob * waiting : pflash_stage_.jobs) {
            fail_shutdown_job(waiting);
        }
        pflash_stage_.jobs.clear();

        server_.kv_cache_.join_reads();

        // Shutdown: unblock every parked client thread.
        for (int i = 0; i < n_slots_; i++) {
            if (slots_[(size_t)i].job) {
                slots_[(size_t)i].error = ResponseError::unavailable(
                    "server_shutting_down", "server shutting down");
                retire_slot(i);
            }
        }
        service_drains();
        for (DrainJob & d : drains_) finish_job(d.job);
        drains_.clear();

        for (const PrefixWaiter & w : prefix_waiters_) {
            fail_shutdown_job(w.job);
        }
        prefix_waiters_.clear();
        for (ServerJob * loading : disk_loading_) {
            fail_shutdown_job(loading);
        }
        disk_loading_.clear();
        if (ServerJob * d = deferred_.drop()) {
            fail_shutdown_job(d);
        }
        // Drain the raw queue before returning so run() does not hit its
        // client-shutdown timeout.
        while (ServerJob * queued = server_.take_queued_job()) {
            fail_shutdown_job(queued);
        }
        server_.cancel_queued_cache_ops();
        server_.status_.set_scheduler_waiting(0, 0, 0.0);
    }
};

void HttpServer::scheduler_loop(BatchEngine & engine) {
    BatchScheduler scheduler(*this, engine);
    scheduler.run();
}

}  // namespace luce::common

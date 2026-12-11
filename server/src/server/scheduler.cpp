// Concurrent scheduler for --max-concurrency serving: the worker thread's
// iteration-level loop over a backend's SeqEngine decode slots.
//
// Split from http_server.cpp: this TU owns non-blocking admission (one
// prefill chunk per engine step, fused with the live decode batch), FIFO
// pool-full deferrals, per-slot streaming through ClientSendBuffer, and
// retirement. SSE emission, terminal errors, and HTTP response
// formatting are shared with the classic worker so both paths emit
// matching wire formats.

#include "admit_timing.h"
#include "http_server.h"
#include "common/concurrency/seq_engine.h"
#include "common/output_constraint.h"
#include "common/spec_acceptance.h"
#include "server/kv/parallel_prefix_txn.h"
#include "response_error.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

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
    PrefixCaptureTxn cache_capture;
    int keep_prefix_slot = -1;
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
    // SeqEngine::DecodeOutput), for its /status perf record.
    luce::common::SpecAcceptanceStats acceptance;
};

// Outcome of one admission attempt. The three cases differ in who owns the
// job afterwards: Admitted hands it to a slot, Deferred hands it back to the
// caller to retry at the head of the line, Retired means the job is already
// answered and holds nothing.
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
    bool stop = false;
};

}  // namespace

void HttpServer::scheduler_loop(SeqEngine & engine) {
    // The engine's checkpoint ids are Checkpoint ids; payloads in backend
    // snapshot slots go through checkpoints_.
    EngineCheckpoints engine_checkpoints(engine, checkpoints_);
    const int n_slots = engine.slot_count();
    // State-only backups are the engine's on this path (0: it keeps none).
    prefix_cache_.set_state_backup_bytes(
        engine_checkpoints.supported()
            ? engine_checkpoints.estimate_state_bytes(engine.max_context()) : 0);
    if (config_.concurrent_prefix_cache) {
        if (!engine_checkpoints.supported()) {
            prefix_cache_.disable();
            std::fprintf(stderr,
                "[pc] concurrent prefix cache disabled: engine does not support prefix store\n");
        } else if (backend_.snapshot_allowance_bytes() == 0) {
            prefix_cache_.disable();
            std::fprintf(stderr,
                "[pc] concurrent prefix cache disabled: backend snapshot allowance is 0 bytes\n");
        } else if (config_.concurrent_prefix_cache_max_bytes == ServerConfig::kPrefixCacheBudgetAuto) {
            const size_t per = engine_checkpoints.estimate_bytes(engine.max_context());
            if (per > 0) {
                const size_t bytes = concurrent_prefix_budget(per, n_slots);
                if (bytes == 0) {
                    prefix_cache_.disable();
                    std::fprintf(stderr,
                        "[pc] concurrent prefix cache disabled: concurrent prefix budget is 0 bytes\n");
                } else {
                    prefix_cache_.set_max_resident_bytes(bytes);
                    std::fprintf(stderr,
                        "[pc] concurrent prefix budget (auto): %zu MiB = %d slots, %zu MiB per "
                        "checkpoint at %d tokens\n",
                        bytes / (1024 * 1024), n_slots, per / (1024 * 1024), engine.max_context());
                }
            } else {
                prefix_cache_.disable();
                std::fprintf(stderr,
                    "[pc] concurrent prefix cache disabled: estimated checkpoint size is 0 bytes\n");
            }
        } else {
            const size_t configured = config_.concurrent_prefix_cache_max_bytes;
            const size_t allowance = backend_.snapshot_allowance_bytes();
            const size_t bytes = std::min(configured, allowance);
            if (bytes == 0) {
                prefix_cache_.disable();
                std::fprintf(stderr,
                    "[pc] concurrent prefix cache disabled: %s\n",
                    allowance == 0 ? "backend snapshot allowance is 0 bytes"
                                   : "configured budget is 0 bytes");
            } else {
                if (bytes < configured) {
                    std::fprintf(stderr,
                        "[pc] concurrent prefix budget clamped to backend allowance: %zu MiB (configured %zu MiB)\n",
                        bytes / (1024 * 1024), configured / (1024 * 1024));
                }
                prefix_cache_.set_max_resident_bytes(bytes);
            }
        }
    }
    std::vector<SchedSlot> slots((size_t)n_slots);
    uint64_t next_request_id = 1;
    uint64_t next_admission_order = 0;
    // Admission-deferred job (pool blocks/slots exhausted). Kept at the head
    // of the line so FIFO order survives the deferral.
    ServerJob * deferred = nullptr;
    std::chrono::steady_clock::time_point deferred_retry_at{};
    int deferred_backfill_skips = 0;
    constexpr int kMaxDeferredBackfill = 4;
    // Numbers each wait of the deferred job. A backfill that came back busy
    // is marked with it and not tried again until the deferred job is
    // retried, so it is not retried on every step and the next candidate gets
    // its turn.
    uint64_t deferred_wait = 1;
    // Jobs whose disk prefix snapshot is currently being read off-thread (or
    // waiting for the active disk read slot). Held aside so unrelated RAM-hit
    // or cold requests are not head-of-line blocked by SSD I/O.
    std::vector<ServerJob *> disk_loading;
    uint64_t scheduler_step = 0;
    int mixed_prefill_limit = 0;
    int mixed_prefill_token_limit = 0;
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
    std::vector<PrefixWaiter> prefix_waiters;
    // A leader that prefills nothing for this long (parked, or starved by
    // longer prompts) releases its waiters to prefill on their own.
    constexpr auto kPrefixLeaderStall = std::chrono::seconds(30);

    // The cache plans this engine's checkpoints; whether the disk cache
    // takes part is logged there.
    kv_cache_.attach_engine(engine_checkpoints);
    // Pins: disk marks checked against the catalog, and the pins with no KV
    // for these settings queued to warm at idle.
    kv_cache_.load_pins(
        shared_prefix_ram_cap(engine_checkpoints.estimate_bytes(engine.max_context())),
        engine.max_context());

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

    // Cached live-slot count — incremented on admit, decremented on retire.
    // Replaces the O(n_slots) scan that was called 2-3× per iteration.
    int live_slots = 0;

    // Capture tickets are never reused during this scheduler run.

    int published_live_count = -1;
    int published_prefill_count = -1, published_parked_count = -1;
    size_t published_offloaded_bytes = 0;
    const size_t offload_budget = config_.decode_kv_offload_bytes;
    auto parked = [&](int slot) {
        return offload_budget && engine.kv_offload_state(slot).parked;
    };
    auto publish_live_count = [&]() {
        int prefilling = 0, parked_count = 0;
        size_t bytes = 0;
        for (int i = 0; i < n_slots; ++i) {
            const SchedSlot & s = slots[(size_t)i];
            if (!s.job) continue;
            const auto state = offload_budget ? engine.kv_offload_state(i)
                                             : SeqEngine::KvOffloadState{};
            parked_count += state.parked;
            bytes += state.bytes;
            if (s.prefilling && !state.parked) ++prefilling;
        }
        if (live_slots == published_live_count &&
            prefilling == published_prefill_count &&
            parked_count == published_parked_count && bytes == published_offloaded_bytes) return;
        published_live_count = live_slots;
        published_prefill_count = prefilling;
        published_parked_count = parked_count;
        published_offloaded_bytes = bytes;
        if (live_slots > 0) {
            status_.set_concurrent_requests(live_slots, prefilling, parked_count, bytes);
        } else status_.set_idle();
        broadcast_status();
    };

    auto finish_job = [this](ServerJob * job) {
        stop_job_stream(job);
        {
            std::lock_guard<std::mutex> lk(job->mu);
            job->done = true;
            job->cv.notify_one();
        }
        publish_memory_report();
    };
    publish_memory_report();

    // A stalled reader may buffer at most this much before being dropped.
    constexpr size_t kMaxSlotSendBuffer = 1u << 20;
    constexpr auto kClientStallTimeout = std::chrono::seconds(30);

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
    std::vector<DrainJob> drains;

    auto service_drains = [&]() {
        if (drains.empty()) return;
        const auto now = std::chrono::steady_clock::now();
        for (size_t i = 0; i < drains.size();) {
            DrainJob & d = drains[i];
            const size_t pending_before = d.send_buffer.pending();
            bool ok = false;
            if (d.job) {
                std::lock_guard<std::mutex> lock(d.job->write_mu);
                ok = d.send_buffer.flush(d.fd);
            } else {
                ok = d.send_buffer.flush(d.fd);
            }
            if (d.send_buffer.pending() < pending_before) {
                d.deadline = std::chrono::steady_clock::now() +
                             kClientStallTimeout;
            }
            if (!ok || d.send_buffer.empty() || now > d.deadline) {
                finish_job(d.job);
                drains[i] = std::move(drains.back());
                drains.pop_back();
                continue;
            }
            ++i;
        }
    };

    // Non-blocking immediate response delivery for un-admitted jobs (errors,
    // n_gen_cap < 1, PFlash prep failures): flushes once without blocking and
    // hands any remainder to `drains`, so a stalled client can never stall
    // scheduler_loop.
    auto drain_buffer = [&](ServerJob * job, ClientSendBuffer buf) {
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
            drains.push_back(std::move(d));
        }
    };
    auto send_or_drain = [&](ServerJob * job, std::string payload) {
        ClientSendBuffer buf;
        buf.append(payload);
        drain_buffer(job, std::move(buf));
    };

    // Advances one slot by a single sampled token — the post-sample path
    // shared by the first (prefill-logits) token and every decode-step token.
    // Note `tok` is by value but not passthrough: the shared budget may
    // substitute a close token, and that substitute is what gets
    // recorded, emitted, and fed back. Appends to gen_tokens, streams the
    // delta into send_buffer, and parks the token in pending_tok as the next
    // step's input for this slot. Sets s.finished — but never retires the
    // slot — on EOS, gen cap, stop-sequence hit, or degenerate repetition.
    auto advance_slot = [&](SchedSlot & s, int32_t tok) {
        tok = s.budget.apply(tok).token;
        // The grammar moves with the token fed back, the budget's included.
        if (OutputConstraint * constraint = s.job->req.sampler.constraint.get()) {
            constraint->accept(tok);
        }
        s.gen_tokens.push_back(tok);
        const bool cont = deliver_generation_token(
            s.job, s.job->req, *s.emitter, tok, s.completion_tokens,
            s.send_buffer);
        s.pending_tok = tok;
        if (!cont || (!request_ignores_eos(s.job->req) && engine.token_is_eos(tok)) ||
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
    };

    auto retire_slot = [&](int idx) {
        SchedSlot & s = slots[(size_t)idx];
        if (!s.job) return;
        const ParsedRequest & req = s.job->req;
        s.cache_capture.cancel();
        // Stop monitor-thread heartbeats before queuing terminal frames.
        stop_job_stream(s.job, &s.send_buffer);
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
            status_.record_perf(perf);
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
                    s.send_buffer.append(format_http_response(
                        response_error_http_status(*s.error),
                        "application/json", body.dump() + "\n"));
                }
            }
        } else if (req.stream && !s.client_disconnected) {
            const bool is_eos = !request_ignores_eos(req) && !s.gen_tokens.empty() &&
                engine.token_is_eos(s.gen_tokens.back());
            auto final_chunks =
                s.emitter->emit_finish(
                    s.completion_tokens, &gen_timings,
                    s.n_gen_cap, is_eos, s.degenerate_close);
            for (const auto & chunk : final_chunks) {
                s.send_buffer.append(chunk);
            }
        } else if (!req.stream && !s.client_disconnected) {
            send_nonstream_response(req, s.fd, *s.emitter, s.gen_tokens,
                                    s.n_gen_cap, s.budget.forced_close(),
                                    s.degenerate_close, gen_timings,
                                    &s.send_buffer, &s.acceptance);
        }
        // Before the reply goes out, which the client's next request follows.
        if (!s.error && !s.client_disconnected) {
            remember_codec_turn(req, s.gen_tokens);
            if (s.completion_tokens > 0) remember_tool_turn(req, s.gen_tokens, *s.emitter);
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
            kv_cache_.plans(req.images != nullptr)) {
            constexpr size_t kMinPostDecodeTokens = 256;
            std::vector<int32_t> full_tokens;
            const size_t prompt_len = req.prompt_tokens.size();
            if (engine.slot_committed_history(idx, full_tokens) &&
                full_tokens.size() >= prompt_len + kMinPostDecodeTokens &&
                std::equal(req.prompt_tokens.begin(), req.prompt_tokens.end(),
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
                    auto post = kv_cache_.plan_post_decode_capture(
                        full_tokens, (int)prompt_len, s.keep_prefix_slot);
                    if (post.active()) {
                        const PrefixStoreEvent ev =
                            engine.capture_slot_prefix(idx, post.ticket());
                        kv_cache_.captured(
                            post, ev, full_tokens, req.disk_cache_policy.mode,
                            [&]() { return session_replay_blob(req, s.emitter.get()); },
                            /*trim=*/false);
                    }
                }
            }
        }

        engine.retire(idx);
        // A retirement may have released the blocks the head job needs.
        deferred_retry_at = {};
        // Before the reply goes out: the client's next request finds the
        // slot free.
        live_slots--;
        load_.vacate(req.tool_checks_pass ? s.job->waiting : nullptr, live_slots,
                     engine.kv_pool_tokens().free);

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
            // the live-slot cap check.  Do not park an oversized final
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
            d.deadline = std::chrono::steady_clock::now() +
                         kClientStallTimeout;
            drains.push_back(std::move(d));
        }
        s = SchedSlot{};
        publish_live_count();
    };

    auto admit_job = [&](ServerJob * job) -> AdmissionDisposition {
        const ParsedRequest & req = job->req;
        const auto include_usage = req.stream
            ? openai_stream_include_usage(req.raw_body) : std::nullopt;
        const auto started_at = job->arrived_at;
        // Everything before this attempt is queue_ms: the HTTP queue, Deferred retries,
        // a shared-prefix wait and PFlash compression (its own compress_ms is in
        // timings.pflash). This attempt, if it is admitted, is where prefill starts.
        const auto attempt_at = std::chrono::steady_clock::now();

        // Same thinking-budget n_gen math as the classic worker loop.
        const bool budget_active = req.thinking_opt_in;
        const int effective_think_ceiling = (req.per_req_phase1_cap >= 0)
            ? req.per_req_phase1_cap
            : config_.think_max_tokens;
        const int eff_reply_for_n_gen = luce::common::reply_reserve_within(
            req.per_req_reply_budget >= 0 ? req.per_req_reply_budget
                                          : config_.hard_limit_reply_budget,
            req.max_output);
        const int n_gen_cap = budget_active
            ? (std::min)(effective_think_ceiling + eff_reply_for_n_gen,
                         req.max_output)
            : req.max_output;

        if (n_gen_cap < 1) {
            // Degenerate ask: reply with an empty completion, no slot needed.
            SseEmitter emitter(req.format, req.response_id, req.model,
                               usage_prompt_tokens(req), req.tools,
                               &tool_memory_, req.stop_sequences,
                               req.started_in_thinking,
                               tool_checks::tool_calls_allowed(
                                   req.tool_choice, req.tool_checks_pass));
            GenTimings t{
                0.0,
                0.0,
                /*cache_hit=*/false,
                /*cached_prefix_tokens=*/0,
                /*prefilled_tokens=*/0,
                /*effective_prompt_tokens=*/(int)req.prompt_tokens.size(),
            };
            if (req.stream) {
                emitter.set_openai_stream_usage(include_usage);
                ClientSendBuffer buf;
                buf.append(format_sse_headers());
                for (const auto & c : emitter.emit_start()) buf.append(c);
                for (const auto & c : emitter.emit_finish(0, &t, n_gen_cap)) buf.append(c);
                drain_buffer(job, std::move(buf));
            } else {
                ClientSendBuffer buf;
                send_nonstream_response(req, job->fd, emitter, {}, n_gen_cap,
                                        false, false, t, &buf);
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
                req.max_output, live_slots);
        }

        // KvCache owns token policy; SeqEngine owns checkpoint payloads.
        // Unsupported engines never receive a plan, so cold fallback cannot
        // invalidate a valid entry.
        KvPlan cache_plan;
        const int img_prefix_cap = req.images ? req.images->first_image_begin() : -1;
        const bool prefix_supported = req.images
            ? kv_cache_.plans_text_head(img_prefix_cap)
            : kv_cache_.plans(false);
        if (prefix_supported) {
            KvPlanQuery query;
            query.owner = job;
            query.request_id = req.response_id.c_str();
            query.prompt = &req.prompt_tokens;
            query.disk_policy = req.images
                ? DiskPrefixCachePolicy{DiskPrefixCacheMode::Off, 0}
                : req.disk_cache_policy;
            query.max_prefix_tokens = img_prefix_cap;
            // The shared-prefix cut, as on the single-sequence path: found
            // once, before this request's own region joins the ring (a
            // request planned again after a disk read keeps it).
            const auto boundaries = find_all_boundaries(
                req.prompt_tokens, prefix_cache_.chat_markers());
            query.precomputed_boundaries = &boundaries;
            query.prefer_head = shared_prefixes_.prefers_head(boundaries, !req.tools.empty());
            query.forced_cut = req.pin_end_token;
            if (query.prefer_head && query.forced_cut <= 0) {
                if (job->shared_prefix_cut < 0) {
                    job->shared_prefix_cut = shared_prefixes_.cut(req.prompt_tokens, boundaries);
                    if (job->shared_prefix_cut > 0) {
                        std::fprintf(stderr, "[shared-prefix] %s cut=%d prompt=%zu\n",
                                     req.response_id.c_str(), job->shared_prefix_cut,
                                     req.prompt_tokens.size());
                    }
                    kv_cache_.remember_prefix(req.prompt_tokens, boundaries);
                }
                query.forced_cut = job->shared_prefix_cut;
                query.learned_cut = query.forced_cut > 0;
            }
            query.queued_shared_prefix = [&]() {
                return queued_shared_prefix(req.prompt_tokens);
            };
            query.shared_prefix_min_tokens = config_.shared_prefix_wait_min_tokens;
            if (kv_cache_.plan(query, cache_plan) == KvCache::PlanStatus::loading) {
                return AdmissionDisposition::Loading;
            }
        }

        // Admission only claims the slot and queues the prompt. Prefill
        // advances one chunk per engine step alongside live decode.
        // When HTTP Unified PFlash v3 already compressed this prompt (preserving
        // discarded units in ViewStore), skip Mode 5's duplicate 0.8B drafter
        // forward on hip:1 and manage KVFlash's pool via GPU-K2 TF-Rewind.
        cache_plan.plan.skip_mode5_drafter = (req.client_prompt_tokens >= 0);
        const PrefixStorePlan & requested_plan = cache_plan.plan;
        auto ar = req.images
            ? engine.admit_images(
                  next_request_id, req.prompt_tokens, req.sampler, req.images,
                  prefix_supported ? &requested_plan : nullptr)
            : prefix_supported
            ? engine.admit_with_prefix(
                  next_request_id, req.prompt_tokens, req.sampler,
                  requested_plan)
            : engine.admit_bounded(
                  next_request_id, req.prompt_tokens, req.sampler,
                  (std::min)(n_gen_cap, engine.max_context() -
                                            (int)req.prompt_tokens.size() + 1));

        const PrefixStoreAdmission & prefix = ar.prefix_store;
        const std::string prefix_protocol_error = kv_cache_.admitted(
            cache_plan, prefix,
            ar.status == SeqEngine::AdmitResult::Status::admitted,
            req.response_id.c_str());
        PrefixCaptureTxn & prepared_capture = cache_plan.capture;
        if (!prefix_protocol_error.empty()) {
            if (ar.status == SeqEngine::AdmitResult::Status::admitted)
                engine.retire(ar.slot);
            ar.status = SeqEngine::AdmitResult::Status::failed;
            ar.error = "prefix admission protocol violation: " +
                prefix_protocol_error;
        }


        // Invalid restore cleanup deliberately precedes the status handling
        // below. Every non-admitted outcome releases the untouched capture
        // reservation so the next request can plan its own.
        if (ar.status == SeqEngine::AdmitResult::Status::capacity_exceeded) {
            prepared_capture.cancel();
            if (job->report_admission) {
                job->admission = RoutingAdmission::unfit;
                finish_job(job);
            } else {
                const ResponseError error = ResponseError::invalid_request(
                    "admission_failed", "admission failed: " + ar.error);
                const json body = build_error_response(
                    req.format, error, req.response_id);
                send_or_drain(job, format_http_response(
                    response_error_http_status(error),
                    "application/json", body.dump() + "\n"));
            }
            return AdmissionDisposition::Retired;
        }
        if (ar.status == SeqEngine::AdmitResult::Status::busy) {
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
        if (ar.status != SeqEngine::AdmitResult::Status::admitted) {
            prepared_capture.cancel();
            std::fprintf(stderr, "[server] admit failed: %s\n",
                         ar.error.c_str());
            const ResponseError error = ResponseError::internal(
                "admission_failed", "admission failed: " + ar.error);
            const json body = build_error_response(
                req.format, error, req.response_id);
            send_or_drain(job, format_http_response(
                response_error_http_status(error),
                "application/json", body.dump() + "\n"));
            return AdmissionDisposition::Retired;
        }
        next_request_id++;
        kv_cache_.restored(cache_plan, prefix, req.prompt_tokens, req.client);

        // Commit response bytes only after admission. A busy routed request
        // can still try another model; no tokenizer/model identity is on wire.
        auto emitter = std::make_unique<SseEmitter>(
            req.format, req.response_id, req.model,
            usage_prompt_tokens(req), req.tools, chat_codec_ ? nullptr : &tool_memory_,
            req.stop_sequences, req.started_in_thinking,
            tool_checks::tool_calls_allowed(req.tool_choice,
                                            req.tool_checks_pass));
        emitter->set_chat_codec(chat_codec_.get());
        emitter->set_think_tags_are_tokens(think_tags_are_tokens());
        ClientSendBuffer init_send_buffer;
        bool stream_started = false;
        const auto admit_now = std::chrono::steady_clock::now();
        init_send_buffer.mark_progress(admit_now);
        if (req.stream) {
            emitter->set_openai_stream_usage(include_usage);
            init_send_buffer.append(format_sse_headers());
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
                engine.retire(ar.slot);
                finish_job(job);
                return AdmissionDisposition::Retired;
            }
            // Only arm monitor-thread heartbeats once HTTP/SSE headers have
            // completely drained to the socket, preventing a heartbeat comment
            // from interleaving into partial response headers.
            if (init_send_buffer.empty()) {
                start_job_stream(job);
                stream_started = true;
            }
        }


        SchedSlot & s = slots[(size_t)ar.slot];
        s = SchedSlot{};
        s.job = job;
        s.fd = job->fd;
        s.prefilling = true;
        s.stream_started = stream_started;
        s.admission_order = next_admission_order++;
        s.started_at = started_at;
        s.admitted_at = attempt_at;
        s.queue_s = admit_timing(started_at, attempt_at, attempt_at).queue_s;
        s.decode_started_at = attempt_at;  // sane on prefill failure
        s.cached_prefix_tokens = prefix.restored.tokens;
        s.prompt_left = (int)req.prompt_tokens.size() - prefix.restored.tokens;
        s.prompt_new = s.prompt_left;
        s.cache_capture = std::move(prepared_capture);
        s.keep_prefix_slot = cache_plan.restore_slot;
        s.n_gen_cap = std::min(
            n_gen_cap,
            engine.max_context() - (int)req.prompt_tokens.size() + 1);
        s.emitter = std::move(emitter);
        s.send_buffer = std::move(init_send_buffer);
        if (budget_active && !config_.think_close_token_ids.empty() &&
            config_.hard_limit_reply_budget > 0) {
            s.hook.close_token_ids = config_.think_close_token_ids;
            s.hook.marker_token_ids = config_.think_marker_token_ids;
            s.hook.hard_limit_remaining = eff_reply_for_n_gen;
            s.hook.loop_repeats = config_.thinking_loop_repeats;
        }
        s.budget = luce::common::ThinkingBudget(s.hook, s.n_gen_cap);
        live_slots++;
        load_.seat(job->waiting, live_slots, engine.kv_pool_tokens().free);
        publish_live_count();
        return AdmissionDisposition::Admitted;
    };

    // The slot whose prefill will save the deepest prefix of this prompt, at
    // least shared_prefix_wait_min_tokens past what the prompt restores now
    // and short of the whole prompt; -1 when no live capture is worth the
    // wait. Subagents launched together share their system prompt and tools:
    // the first one admitted saves them, the others restore them instead of
    // prefilling the same tokens beside it.
    auto find_prefix_leader = [&](const ServerJob * job) {
        const int min_tokens = config_.shared_prefix_wait_min_tokens;
        const std::vector<int32_t> & prompt = job->req.prompt_tokens;
        if (min_tokens <= 0 || job->req.images ||
            !engine_checkpoints.supported() || prefix_cache_.disabled()) {
            return -1;
        }
        int leader = -1, best_cut = 0;
        for (int i = 0; i < n_slots; ++i) {
            const SchedSlot & s = slots[(size_t)i];
            if (!s.job || !s.prefilling || parked(i)) continue;
            const int cut = s.cache_capture.target_tokens();
            const std::vector<int32_t> & other = s.job->req.prompt_tokens;
            if (cut < min_tokens || cut <= best_cut ||
                cut >= (int)prompt.size() || cut > (int)other.size() ||
                !std::equal(prompt.begin(), prompt.begin() + cut,
                            other.begin())) {
                continue;
            }
            leader = i;
            best_cut = cut;
        }
        if (leader < 0) return -1;
        const int restorable = prefix_cache_.lookup_candidate(
            prompt, (int)prompt.size() - 1).second;
        return best_cut - restorable >= min_tokens ? leader : -1;
    };
    // The oldest waiter whose wait is over: its leader saved the prefix (or
    // gave up on it), stopped prefilling, stalled, or its client left.
    auto take_ready_waiter = [&]() -> ServerJob * {
        const auto now = std::chrono::steady_clock::now();
        for (auto it = prefix_waiters.begin(); it != prefix_waiters.end(); ++it) {
            PrefixWaiter & w = *it;
            const SchedSlot & leader = slots[(size_t)w.leader];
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
            prefix_waiters.erase(it);
            return job;
        }
        return nullptr;
    };

    // Scheduler loop. Every iteration walks the same five phases:
    //
    //   1. Admit    — fill every available slot (deferred first, then the
    //                 queue). Their prefills advance inside later steps.
    //   2. Idle     — nothing live: service drains and loop back, where the
    //                 admission phase parks in the blocking dequeue.
    //   3. Step     — advance one pending prefill chunk alongside every
    //                 decoding slot in one engine pass.
    //   4. Flush    — non-blocking write of the buffered chunks; readers that
    //                 stall or overflow their buffer are dropped.
    //   5. Reap     — service drains, then retire whatever finished this
    //                 iteration so its blocks are free for the next admit.
    //
    // Exits on stopping_ (checked after admission), leaving the teardown
    // below to answer every client still parked in a slot, drain, or queue.
    // Hoisted per-iteration buffers — capacity persists across iterations.
    SeqEngine::StepPlan step_plan;
    step_plan.decode.reserve((size_t)n_slots);
    step_plan.prefills.reserve((size_t)n_slots);
    std::vector<PrefillCandidate> prefill_candidates;
    prefill_candidates.reserve((size_t)n_slots);
    StepValidationScratch validation_scratch;
    validation_scratch.flags.reserve((size_t)n_slots);
    size_t prefill_round_robin_start = 0;
    // The decoding requests' turn beside a long prompt
    // (StepPlanLimits::prefill_time_share): no prompt chunk joins a step that
    // has them until it ends.
    std::chrono::steady_clock::time_point decode_only_until{};
    // Longest burst a decode output carries (0: unknown, no bursts while a
    // thinking budget can still replace a token).
    const int max_decode_tokens = engine.max_decode_tokens();
    // Steps in a row that ran short prompts while longer ones waited. After
    // kShortFirstSteps, the longer ones join the next step: short prompts
    // arriving one after another (agents' next turns) cannot stall them.
    constexpr int kShortFirstSteps = 4;
    int short_first_steps = 0;
    bool held_long_prompts = false, long_prompt_waiting = false, long_prompt_in_step = false;

    // PFlash. A prompt over the compression threshold leaves the line for
    // the compression thread: live slots keep decoding while the drafter
    // scores it, and it comes back to the head of the queue with the prompt
    // to serve. That thread owns what prompt preparation touches (the
    // drafter, the chat-view store); the prefix cache stays with this
    // thread, which measures the prompt's restorable prefix before the
    // hand-off.
    const bool pflash_concurrent = pflash_concurrent_serving();
    PflashStageQueue pflash_stage;
    auto pflash_wants = [&](const ServerJob * job) {
        if (!pflash_concurrent || job->pflash_prepared || job->req.images ||
            job->req.context_pruned) {
            return false;
        }
        return (int)job->req.prompt_tokens.size() >= config_.pflash_threshold;
    };
    auto pflash_prepare = [this](ServerJob * job) {
        if (job->client_disconnected.load(std::memory_order_acquire)) return;
        const auto started = std::chrono::steady_clock::now();
        const int raw_tokens = (int)job->req.prompt_tokens.size();
        PreparedPrompt prepared = prepare_prompt(job->req);
        if (prepared.error_status != 0) {
            job->pflash_error_status = prepared.error_status;
            job->pflash_error = std::move(prepared.error);
            return;
        }
        job->pflash_stats = std::move(prepared.pflash_stats);
        if (prepared.max_output > 0) {
            job->req.max_output = prepared.max_output;
        }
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
    };
    // Prepared jobs return to the head of the queue, behind the prepared
    // ones already waiting there, so they keep their order.
    auto requeue_prepared = [this](ServerJob * job) {
        std::lock_guard<std::mutex> lk(queue_mu_);
        ServerJob ** link = &queue_head_;
        while (*link && (*link)->pflash_prepared) link = &(*link)->next;
        job->next = *link;
        *link = job;
        if (!job->next) queue_tail_ = job;
        queue_cv_.notify_one();
    };
    std::thread pflash_thread;
    if (pflash_concurrent) {
        pflash_thread = std::thread([this, &pflash_stage, pflash_prepare,
                                     requeue_prepared] {
            int head_bypasses = 0;
            for (;;) {
                ServerJob * job = nullptr;
                {
                    std::unique_lock<std::mutex> lk(pflash_stage.mu);
                    pflash_stage.cv.wait(lk, [&] {
                        return pflash_stage.stop || !pflash_stage.jobs.empty();
                    });
                    if (pflash_stage.stop) return;
                    // Avoid head-of-line stalls where ~0.5s ViewStore continuations
                    // queue behind ~23s cold Turn-1 PFlash compresses. Cap overtaking
                    // at 2 consecutive picks so cold jobs never starve, and let a
                    // disconnected head drain immediately.
                    size_t pick = 0;
                    const ServerJob * head = pflash_stage.jobs.front();
                    if (!head->client_disconnected.load(std::memory_order_acquire) &&
                        head_bypasses < 2 &&
                        pflash_unified_views_.lineages_continued_by(
                            head->req.prompt_tokens).empty()) {
                        const size_t scan = std::min<size_t>(pflash_stage.jobs.size(), 8);
                        for (size_t i = 1; i < scan; ++i) {
                            const ServerJob * cand = pflash_stage.jobs[i];
                            if (cand->client_disconnected.load(std::memory_order_acquire)) {
                                continue;
                            }
                            if (!pflash_unified_views_.lineages_continued_by(
                                    cand->req.prompt_tokens).empty()) {
                                pick = i;
                                break;
                            }
                        }
                    }
                    job = pflash_stage.jobs[pick];
                    pflash_stage.jobs.erase(pflash_stage.jobs.begin() + (ptrdiff_t)pick);
                    head_bypasses = (pick == 0) ? 0 : (head_bypasses + 1);
                }
                pflash_prepare(job);
                job->pflash_prepared = true;
                requeue_prepared(job);
                {
                    std::lock_guard<std::mutex> lk(pflash_stage.mu);
                    if (pflash_stage.inflight > 0) --pflash_stage.inflight;
                }
                pflash_stage.done_cv.notify_all();
            }
        });
    }
    auto pflash_busy = [&]() {
        std::lock_guard<std::mutex> lk(pflash_stage.mu);
        return pflash_stage.inflight > 0;
    };
    auto stop_pflash_thread = [&]() {
        if (!pflash_thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(pflash_stage.mu);
            pflash_stage.stop = true;
        }
        pflash_stage.cv.notify_all();
        pflash_thread.join();
    };
    struct StopOnExit {
        decltype(stop_pflash_thread) & stop;
        ~StopOnExit() { stop(); }
    } pflash_thread_guard{stop_pflash_thread};
    // No response bytes are committed before admission, so a failed
    // preparation answers like a failed admission.
    auto fail_preparation = [&](ServerJob * job) {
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
        send_or_drain(job, format_http_response(
            response_error_http_status(error),
            "application/json", body.dump() + "\n"));
    };

    auto has_live_waiters = [&](int leader_idx, uint64_t leader_order, int cut) {
        if (cut <= 0) return false;
        for (const PrefixWaiter & w : prefix_waiters) {
            if (w.leader == leader_idx && w.leader_order == leader_order &&
                w.cut == cut &&
                !w.job->client_disconnected.load(std::memory_order_acquire)) {
                return true;
            }
        }
        return false;
    };

    // Returns true when the disconnected slot stays alive as a capture_orphan
    // to finish its shared-prefix capture for connected waiters.
    auto handle_slot_disconnect = [&](int idx) -> bool {
        SchedSlot & s = slots[(size_t)idx];
        s.client_disconnected = true;
        const bool keep_for_waiters =
            s.prefilling && !parked(idx) && s.cache_capture.active() &&
            has_live_waiters(idx, s.admission_order,
                             s.cache_capture.target_tokens());
        if (!keep_for_waiters) return false;
        if (!s.capture_orphan) {
            s.capture_orphan = true;
            stop_job_stream(s.job, &s.send_buffer);
            s.send_buffer = ClientSendBuffer{};
            std::fprintf(stderr,
                "[pc] %s disconnected while prefilling %d-token shared "
                "prefix for waiting requests — finishing capture\n",
                s.job->req.response_id.c_str(),
                s.cache_capture.target_tokens());
        }
        return true;
    };

    while (true) {
        kv_cache_.reap_reads();
        // Decode grows the slots' KV every step; parking and resuming move it.
        load_.publish(live_slots, engine.kv_pool_tokens().free);
        // A waiter whose client left is finished now, even while every slot
        // is busy and nothing is admitted: the scheduler took it off the
        // queue, so nothing else would notice.
        for (auto it = prefix_waiters.begin(); it != prefix_waiters.end();) {
            if (!it->job->client_disconnected.load(std::memory_order_acquire)) {
                ++it;
                continue;
            }
            std::fprintf(stderr,
                "[pc] %s stopped waiting for a shared prefix: client left\n",
                it->job->req.response_id.c_str());
            finish_job(it->job);
            it = prefix_waiters.erase(it);
        }
        // Drop disconnected disk-loading and deferred jobs immediately so
        // cancelled clients never hold up the head of the queue.
        for (auto it = disk_loading.begin(); it != disk_loading.end();) {
            if (!(*it)->client_disconnected.load(std::memory_order_acquire)) {
                ++it;
                continue;
            }
            kv_cache_.drop_read(*it);
            finish_job(*it);
            it = disk_loading.erase(it);
        }
        if (deferred &&
            deferred->client_disconnected.load(std::memory_order_acquire)) {
            kv_cache_.drop_read(deferred);
            finish_job(deferred);
            deferred = nullptr;
            deferred_retry_at = {};
            ++deferred_wait;
        }
        // Phase 1 — Admission: ready disk-loads, deferred head (with bounded
        // short-prompt backfill while waiting on KV backoff), ready prefix
        // waiters, then the queue (with bounded warm-prefix ordering).
        // Blocking dequeue only when idle; between decode steps only a poll.
        // Engines reject atomically when their current slot, staging, or
        // reserved-capacity limit is reached, so policy stays model-neutral.
        auto idle_admission_deadline =
            std::chrono::steady_clock::time_point{};
        bool disk_loading_checked = false;
        bool backfill_blocked = false;
        bool prefix_aware_blocked = false;
        int admit_attempts = 0;
        const int max_admit_attempts = std::max(16, n_slots * 4);
        // The longest prompt that may backfill behind the deferred job while
        // its backoff runs, 0 for none: shorter than half of it, within the
        // free KV pool, a bounded number of times per deferred job.
        const auto backfill_limit = [&](std::chrono::steady_clock::time_point now) -> size_t {
            if (!deferred || now >= deferred_retry_at || backfill_blocked ||
                deferred_backfill_skips >= kMaxDeferredBackfill) {
                return 0;
            }
            const auto pool_tok = engine.kv_pool_tokens();
            if (pool_tok.total <= 0 || pool_tok.free <= 0) return 0;
            return std::min<size_t>(deferred->req.prompt_tokens.size() / 2,
                                    static_cast<size_t>(pool_tok.free));
        };
        while (live_slots < n_slots && !stopping_.load() &&
               admit_attempts < max_admit_attempts) {
            ++admit_attempts;
            const auto now = std::chrono::steady_clock::now();
            ServerJob * job = nullptr;
            ServerJob * dequeued_prev = nullptr;
            bool woke_from_idle = false;
            bool from_disk_loading = false;
            bool was_deferred = false;
            bool backfilled = false;
            bool promoted_from_queue = false;

            // 1. Poll off-thread disk prefix reads without head-of-line
            // blocking unrelated queued requests. Behind a deferred job only
            // the ones that may backfill.
            if (!disk_loading_checked && !disk_loading.empty()) {
                const size_t max_len = deferred ? backfill_limit(now)
                                                : std::numeric_limits<size_t>::max();
                int ready_idx = -1;
                int first_idx = -1;
                for (size_t i = 0; i < disk_loading.size(); ++i) {
                    const ServerJob * cand = disk_loading[i];
                    if (deferred && (cand->req.prompt_tokens.size() > max_len ||
                                     cand->backfill_busy_wait == deferred_wait)) {
                        continue;
                    }
                    if (first_idx < 0) first_idx = (int)i;
                    if (kv_cache_.read_done(cand)) {
                        ready_idx = (int)i;
                        break;
                    }
                }
                if (ready_idx < 0 && !kv_cache_.has_active_read()) {
                    ready_idx = first_idx;  // kick off the next queued disk read
                }
                if (ready_idx >= 0) {
                    job = disk_loading[(size_t)ready_idx];
                    disk_loading.erase(disk_loading.begin() + ready_idx);
                    from_disk_loading = true;
                    backfilled = deferred != nullptr;
                } else if (!deferred) {
                    disk_loading_checked = true;
                }
            }

            // 2. Retry the deferred job when its backoff expires; while its
            // backoff is active, allow bounded backfilling of strictly shorter
            // prompts that fit the currently free KV pool without starving it.
            if (!job && deferred) {
                if (now >= deferred_retry_at) {
                    job = deferred;
                    deferred = nullptr;
                    was_deferred = true;
                    ++deferred_wait;
                } else if (const size_t max_short = backfill_limit(now)) {
                    job = try_dequeue_shorter_than(max_short, 16, deferred_wait,
                                                   &dequeued_prev);
                    backfilled = job != nullptr;
                    if (!job) break;
                } else {
                    break;
                }
            }
            // 3. Waiters whose shared prefix is ready (they were dequeued
            // before anything still in the queue).
            if (!job) job = take_ready_waiter();
            const bool fresh = job == nullptr;
            if (!job) {
                if (live_slots == 0 && drains.empty() && disk_loading.empty() && !pflash_busy()) {
                    // Fully idle: no stream is waiting on us, so give the
                    // scratch memory back and park in a blocking dequeue.
                    publish_live_count();
                    backend_.release_scratch();
                    // Prefixes pinned while busy reach disk now, and the
                    // catalog's timed save and expiry run.
                    kv_cache_.flush_pins();
                    // Then the pins with no KV here are warmed, one at a
                    // time, once the server has been idle for a moment. A
                    // request arriving during a warm waits for its current
                    // engine step (KvCache::warm_next_on_engine).
                    // A released model has no caches to warm (residency.cpp).
                    const bool can_warm = !residency_released_.load(std::memory_order_acquire);
                    if (can_warm && kv_cache_.warm_pending() && config_.shared_prefix_warm_grace_ms > 0) {
                        job = dequeue_for(
                            std::chrono::milliseconds(config_.shared_prefix_warm_grace_ms));
                    }
                    while (can_warm && !job && !stopping_.load() && kv_cache_.warm_pending() &&
                           !has_pending_jobs() &&
                           kv_cache_.warm_next_on_engine([this] {
                               return has_pending_jobs() || stopping_.load();
                           })) {
                        backend_.release_scratch();
                        publish_memory_report();
                    }
                    if (!job) {
                        job = !kv_cache_.reads_to_reap() ? dequeue()
                            : dequeue_for(std::chrono::milliseconds(5));
                    }
                    woke_from_idle = job != nullptr;
                } else if (live_slots == 0 && drains.empty()) {
                    // Disk read(s) or PFlash compression in flight while idle:
                    // wake on new arrivals or poll without running residency release.
                    job = dequeue_for(std::chrono::milliseconds(2));
                    if (!job && pflash_busy()) {
                        std::unique_lock<std::mutex> lk(pflash_stage.mu);
                        pflash_stage.done_cv.wait_for(lk, std::chrono::milliseconds(2), [&] {
                            return pflash_stage.inflight == 0;
                        });
                    }
                } else {
                    // A fresh idle transition may spend its bounded batching
                    // window here; all ongoing decode paths only poll.
                    if (idle_admission_deadline > now) {
                        job = dequeue_for(idle_admission_deadline - now);
                        if (!job) idle_admission_deadline = {};
                    } else if (!prefix_aware_blocked && kv_cache_.plans(false)) {
                        job = try_dequeue_prefix_aware(
                            [&](const ServerJob * cand) {
                                return prefix_cache_.fast_cached_prefix_len(
                                    cand->req.prompt_tokens);
                            },
                            /*max_scan=*/16, /*max_skips=*/4, /*min_gain=*/512,
                            &dequeued_prev);
                        promoted_from_queue = job != nullptr && dequeued_prev != nullptr;
                    } else {
                        job = try_dequeue();
                    }
                }
            }
            if (!job) break;  // queue empty: go decode what is already live
            if (job->client_disconnected.load(std::memory_order_acquire)) {
                kv_cache_.drop_read(job);
                finish_job(job);
                continue;
            }
            if (pflash_wants(job)) {
                job->req.pflash_cached_prefix = restorable_prefix_tokens(
                    job->req.prompt_tokens, job->req.disk_cache_policy);
                {
                    std::lock_guard<std::mutex> lk(pflash_stage.mu);
                    pflash_stage.jobs.push_back(job);
                    ++pflash_stage.inflight;
                }
                pflash_stage.cv.notify_one();
                continue;
            }
            if (job->pflash_error_status != 0) {
                fail_preparation(job);
                continue;
            }
            if (fresh) {
                const int leader = find_prefix_leader(job);
                if (leader >= 0) {
                    const SchedSlot & l = slots[(size_t)leader];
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
                    prefix_waiters.push_back(w);
                    continue;
                }
            }
            const AdmissionDisposition outcome = admit_job(job);
            if (outcome == AdmissionDisposition::Loading) {
                disk_loading.push_back(job);
                if (from_disk_loading) disk_loading_checked = true;
                continue;  // non-blocking: admit other queued jobs while SSD reads
            }
            if (outcome == AdmissionDisposition::Deferred) {
                if (backfilled) {
                    job->backfill_busy_wait = deferred_wait;
                    if (from_disk_loading) {
                        disk_loading.insert(disk_loading.begin(), job);
                    } else {
                        requeue_after(job, dequeued_prev);
                    }
                    backfill_blocked = true;
                    break;
                }
                if (promoted_from_queue) {
                    // A promoted warm-prefix job that cannot fit must not
                    // displace the FIFO head into `deferred`: return it to its
                    // queue spot and let the FIFO head try next.
                    requeue_after(job, dequeued_prev, /*undo_skips=*/true);
                    prefix_aware_blocked = true;
                    continue;
                }
                if (!was_deferred) deferred_backfill_skips = 0;
                deferred = job;
                deferred_retry_at = std::chrono::steady_clock::now() +
                                    std::chrono::seconds(1);
                break;  // wait for a retire to free blocks
            }
            if (outcome == AdmissionDisposition::Admitted) {
                if (backfilled) ++deferred_backfill_skips;
                if (woke_from_idle && n_slots > 1 &&
                    config_.admission_coalesce_ms > 0) {
                    idle_admission_deadline =
                        std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(
                            config_.admission_coalesce_ms);
                }
                continue;  // fill the remaining slots before step()
            }
        }
        if (stopping_.load()) break;

        // Phase 2 — Idle: no slot to step, so only the drains need service.
        if (live_slots == 0) {
            service_drains();
            if (!disk_loading.empty()) {
                if (!drains.empty() || deferred) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                continue;
            }
            if (deferred) {
                // A defensive busy response with no live sequence must not
                // turn the worker into a tight retry loop. Real capacity
                // releases clear deferred_retry_at in retire_slot().
                const auto now = std::chrono::steady_clock::now();
                if (deferred_retry_at > now) {
                    std::this_thread::sleep_until(std::min(
                        deferred_retry_at, now + std::chrono::milliseconds(5)));
                }
                continue;
            }
            if (!drains.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;             // keep draining; don't block in dequeue
            }
            continue;                 // dequeue() blocks in admission
        }

        // Retire cancellations before spending another model step — except an
        // orphaned prefix leader whose in-flight capture is actively awaited
        // by connected waiters (handoff completes the capture then retires).
        for (int i = 0; i < n_slots; ++i) {
            SchedSlot & s = slots[(size_t)i];
            if (!s.job) continue;
            const bool disconnected =
                s.client_disconnected ||
                s.job->client_disconnected.load(std::memory_order_acquire);
            if (!disconnected) continue;
            if (handle_slot_disconnect(i)) continue;
            s.finished = true;
            retire_slot(i);
        }
        if (live_slots == 0) continue;
        ++scheduler_step;

        if (offload_budget) {
            int resident = 0, oldest = -1;
            for (int i = 0; i < n_slots; ++i) {
                if (!slots[(size_t)i].job) continue;
                if (!parked(i)) { ++resident; continue; }
                if (oldest < 0 || slots[(size_t)i].admission_order <
                                  slots[(size_t)oldest].admission_order) oldest = i;
            }
            // Drain resident requests before restoring the oldest parked slot,
            // unless the engine reports comfortable headroom — restoring then
            // cannot re-trigger eviction on the next step, and a parked
            // request behind one long resident would otherwise wait the whole
            // generation. One resume per pass keeps the cadence bounded.
            // Repeat suspensions apply a bounded step cooldown while residents
            // remain active to suppress ping-pong thrashing.
            const bool cooldown_clear = oldest >= 0 &&
                (resident == 0 || scheduler_step >= slots[(size_t)oldest].resume_after_step);
            if (cooldown_clear &&
                (resident == 0 || engine.kv_restore_feasible(oldest))) {
                const bool drained = resident == 0;
                const auto oldest_state = engine.kv_offload_state(oldest);
                std::string error;
                if (engine.restore_kv(oldest, error)) {
                    auto & s = slots[(size_t)oldest];
                    if (oldest_state.recompute) {
                        s.prefilling = true;
                        s.prompt_left = std::numeric_limits<int>::max();
                        s.prompt_new = std::numeric_limits<int>::max();
                        s.pending_tok = -1;
                        std::fprintf(stderr,
                            "[parallel] slot %d resumed via re-prefill\n",
                            oldest);
                    } else {
                        std::fprintf(stderr,
                            "[parallel] slot %d resumed from RAM\n", oldest);
                    }
                    publish_live_count();
                } else if (!error.empty() && !oldest_state.recompute &&
                           engine.evict_kv(oldest,
                               slots[(size_t)oldest].pending_tok, error)) {
                    // A checkpoint copy that fails for a real reason does not
                    // self-heal: drop the payload and park for recompute,
                    // keeping the request alive through its retained history.
                    std::fprintf(stderr,
                        "[parallel] slot %d checkpoint lost; parked for recompute\n",
                        oldest);
                    publish_live_count();
                } else if (drained || !error.empty()) {
                    // Capacity failure (empty error) with an empty cohort
                    // means the request cannot fit even alone; recompute
                    // cannot help either, so this remains legitimately fatal.
                    // A real restore error that evict_kv could not convert to
                    // recompute leaves no recovery path — also fatal, rather
                    // than retrying a broken checkpoint every pass.
                    auto & s = slots[(size_t)oldest];
                    s.error = to_response_error({GenerateErrorCode::DecodeFailed,
                        error.empty()
                            ? "parked request cannot fit its KV state and next token in the pool"
                            : error});
                    retire_slot(oldest);
                }
                // A feasibility hint is not a reservation. Even when restore
                // cannot proceed, let residents advance and release capacity.
            }
        }

        // Phase 3 — Build the resident cohort. Parked requests retain their
        // socket/emitter and pending token, but never enter a device graph.
        // A slot whose thinking loops closes it at its next single-token
        // step: the close replaces that token, never one inside a burst.
        const auto arm_loop_close = [&](int i) {
            SchedSlot & s = slots[(size_t)i];
            if (!s.budget.looping() || s.loop_close_armed) return;
            s.budget.arm_loop_close();
            s.loop_close_armed = true;
            std::fprintf(stderr,
                "[parallel] %s thinking repeats itself after %zu tokens: "
                "closing it\n", s.job->req.response_id.c_str(),
                s.gen_tokens.size());
        };
        auto build_plan = [&]() {
            step_plan.decode.clear();
            prefill_candidates.clear();
            for (int i = 0; i < n_slots; ++i) {
                const auto & s = slots[(size_t)i];
                if (!s.job || parked(i)) continue;
                if (!s.prefilling) {
                    // A grammar masks one position at a time: no bursts.
                    // While thinking, a burst must not reach the token the
                    // budget replaces: none closes inside it.
                    const bool budget_clear = s.budget.settled() ||
                        (max_decode_tokens > 0 &&
                         !s.budget.needs_ar_tail(max_decode_tokens));
                    if (!budget_clear) arm_loop_close(i);
                    step_plan.decode.push_back(
                        {i, s.pending_tok,
                         budget_clear && !s.job->req.sampler.constraint});
                } else {
                    prefill_candidates.push_back({i, s.admission_order});
                }
            }
            if (prefill_candidates.empty()) {
                step_plan.prefills.clear();
                long_prompt_waiting = false;
                held_long_prompts = false;
                long_prompt_in_step = false;
                return;
            }
            const bool decoders_turn = !step_plan.decode.empty() &&
                std::chrono::steady_clock::now() < decode_only_until;
            const auto limits = engine.step_plan_limits((int)step_plan.decode.size());
            // Prompts that finish in one step go first, without the longer
            // ones: a question asked beside a long document answers after one
            // short forward, not after the document's next chunk.
            const auto fits_one_step = [&](const PrefillCandidate & c) {
                return slots[(size_t)c.slot].prompt_left <= limits.max_prefill_tokens_per_sequence;
            };
            long_prompt_waiting =
                !std::all_of(prefill_candidates.begin(), prefill_candidates.end(), fits_one_step);
            held_long_prompts = !decoders_turn && long_prompt_waiting &&
                short_first_steps < kShortFirstSteps &&
                std::any_of(prefill_candidates.begin(), prefill_candidates.end(), fits_one_step);
            if (held_long_prompts) {
                prefill_candidates.erase(std::remove_if(prefill_candidates.begin(), prefill_candidates.end(),
                    [&](const PrefillCandidate & c) { return !fits_one_step(c); }),
                    prefill_candidates.end());
            }
            if (decoders_turn) {
                step_plan.prefills.clear();
            } else {
                auto effective_limits = limits;
                if (mixed_prefill_limit > 0 && !step_plan.decode.empty()) {
                    effective_limits.max_prefill_sequences =
                        std::min(effective_limits.max_prefill_sequences, mixed_prefill_limit);
                    if (mixed_prefill_token_limit > 0) {
                        effective_limits.max_prefill_tokens_total =
                            std::min(effective_limits.max_prefill_tokens_total, mixed_prefill_token_limit);
                        effective_limits.max_prefill_tokens_per_sequence =
                            std::min(effective_limits.max_prefill_tokens_per_sequence, mixed_prefill_token_limit);
                    }
                }
                // Leader-first + SRPT priority: unblock prefix_waiters in 1x prefill time,
                // and drive closest-to-done prefills to completion instead of stalling all
                // slots in lockstep. Idle long-prefill waves concentrate across only enough
                // slots to saturate max_prefill_tokens_total (same GPU tok/s, ~2x lower mean TTFT).
                size_t rr_start = prefill_round_robin_start;
                const bool anti_starve_long = !held_long_prompts && long_prompt_waiting && short_first_steps >= kShortFirstSteps;
                if (prefill_candidates.size() > 1 && !anti_starve_long) {
                    auto is_prefix_leader = [&](int slot_idx) {
                        for (const auto & w : prefix_waiters) {
                            if (w.leader == slot_idx) return true;
                        }
                        return false;
                    };
                    for (auto & c : prefill_candidates) {
                        const uint64_t tier = is_prefix_leader(c.slot) ? 0ULL : 1ULL;
                        const uint64_t rem = (uint64_t)std::max(0, slots[(size_t)c.slot].prompt_left);
                        c.order = (tier << 56) | ((rem & 0xFFFFFFULL) << 32) |
                                  (c.order & 0xFFFFFFFFULL);
                    }
                    if (step_plan.decode.empty() && long_prompt_waiting) {
                        const int needed = std::max(
                            1,
                            (effective_limits.max_prefill_tokens_total +
                             effective_limits.max_prefill_tokens_per_sequence - 1) /
                                effective_limits.max_prefill_tokens_per_sequence);
                        effective_limits.max_prefill_sequences = std::min(
                            effective_limits.max_prefill_sequences, needed);
                        rr_start = 0;
                    }
                }
                plan_prefill_slices_in_place(
                    prefill_candidates, effective_limits, step_plan.prefills,
                    rr_start);
                for (PrefillSlice & slice : step_plan.prefills) {
                    const SchedSlot & ps = slots[(size_t)slice.slot];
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
            long_prompt_in_step = std::any_of(step_plan.prefills.begin(), step_plan.prefills.end(),
                [&](const PrefillSlice & slice) {
                    return slots[(size_t)slice.slot].prompt_left > limits.max_prefill_tokens_per_sequence;
                });
        };
        build_plan();
        while (!engine.reserve_decode(step_plan)) {
            // A speculative burst is optional. Try a one-token round before
            // suspending a request to make room for a wider accepted chain.
            for (auto & input : step_plan.decode) input.allow_speculation = false;
            if (engine.reserve_decode(step_plan)) break;

            // Drop any orphaned prefix leader directly instead of copying its
            // KV to RAM only to retire it on the next pass (or suspending a
            // connected client).
            int orphan_victim = -1;
            int64_t orphan_reclaim = -1;
            uint64_t orphan_order = 0;
            for (int i = 0; i < n_slots; ++i) {
                const SchedSlot & s = slots[(size_t)i];
                if (!s.job || !s.capture_orphan || parked(i)) continue;
                const auto fp = engine.kv_offload_footprint(i);
                if (orphan_victim < 0 ||
                    fp.reclaimable_tokens > orphan_reclaim ||
                    (fp.reclaimable_tokens == orphan_reclaim &&
                     s.admission_order > orphan_order)) {
                    orphan_victim = i;
                    orphan_reclaim = fp.reclaimable_tokens;
                    orphan_order = s.admission_order;
                }
            }
            if (orphan_victim >= 0) {
                retire_slot(orphan_victim);
                build_plan();
                continue;
            }
            struct ResidentCandidate {
                int slot = -1;
                int tier = 0;  // 0: mostly exclusive/unknown, 1: mostly shared, 2: zero reclaimable
                int64_t reclaimable = -1;
                uint64_t order = 0;
            };
            std::vector<ResidentCandidate> residents;
            size_t used_bytes = 0;
            for (int i = 0; i < n_slots; ++i) {
                if (!slots[(size_t)i].job) continue;
                const auto state = engine.kv_offload_state(i);
                used_bytes += state.bytes;
                if (!state.parked) {
                    const auto fp = engine.kv_offload_footprint(i);
                    int tier = 0;
                    if (fp.reclaimable_tokens == 0) {
                        tier = 2;
                    } else if (fp.reclaimable_tokens > 0 && fp.total_tokens > 0 &&
                               fp.reclaimable_tokens * 4 < fp.total_tokens) {
                        tier = 1;
                    }
                    residents.push_back({
                        i, tier, fp.reclaimable_tokens,
                        slots[(size_t)i].admission_order});
                }
            }
            std::sort(residents.begin(), residents.end(),
                [&](const ResidentCandidate & a, const ResidentCandidate & b) {
                    if (offload_budget) {
                        if (a.tier != b.tier) return a.tier < b.tier;
                        if (a.tier == 1 && a.reclaimable != b.reclaimable)
                            return a.reclaimable > b.reclaimable;
                    }
                    return a.order > b.order;
                });
            auto record_suspend_backoff = [&](int victim) {
                SchedSlot & vs = slots[(size_t)victim];
                // 4, 8, 16, then 32 steps from its second suspension on.
                if (++vs.suspend_count >= 2) {
                    vs.resume_after_step = scheduler_step +
                        (uint64_t(4) << std::min(vs.suspend_count - 2, 3));
                }
            };
            bool saved = false;
            std::string error;
            if (offload_budget && residents.size() > 1) {
                const size_t available = offload_budget - std::min(offload_budget, used_bytes);
                for (const ResidentCandidate & cand : residents) {
                    const int victim = cand.slot;
                    if (engine.offload_kv(victim, available, error)) {
                        record_suspend_backoff(victim);
                        std::fprintf(stderr, "[parallel] slot %d suspended to RAM (%zu bytes)\n",
                                     victim, engine.kv_offload_state(victim).bytes);
                        saved = true;
                        publish_live_count();
                        break;
                    }
                }
            }
            if (!saved) {
                // No checkpoint fit the RAM cap: with recovery enabled, park
                // the highest-priority recomputable decoder for recompute;
                // otherwise fail the newest decoder before compute and retry
                // the remaining cohort.
                int victim = -1, fallback = -1;
                for (const ResidentCandidate & cand : residents) {
                    const int candidate = cand.slot;
                    if (slots[(size_t)candidate].prefilling) continue;
                    if (fallback < 0) fallback = candidate;
                    if (offload_budget && engine.kv_recomputable(candidate)) {
                        victim = candidate;
                        break;
                    }
                }
                if (victim < 0) victim = fallback;
                if (victim < 0) break; // engines reserve prefills at admission
                auto & s = slots[(size_t)victim];
                if (offload_budget && engine.evict_kv(victim, s.pending_tok, error)) {
                    record_suspend_backoff(victim);
                    std::fprintf(stderr,
                        "[parallel] slot %d parked for KV recompute\n", victim);
                    publish_live_count();
                } else {
                    s.error = to_response_error({GenerateErrorCode::DecodeFailed,
                        error.empty()
                            ? "paged KV pool cannot fit the request's next decode token"
                            : "paged KV growth could not be preserved: " + error});
                    retire_slot(victim);
                }
            }
            build_plan();
        }
        if (!prefill_candidates.empty()) ++prefill_round_robin_start;
        if (step_plan.decode.empty() && step_plan.prefills.empty()) continue;
        if (held_long_prompts) ++short_first_steps;
        else if (long_prompt_in_step || !long_prompt_waiting) short_first_steps = 0;

        const auto step_started = !step_plan.prefills.empty() && !step_plan.decode.empty()
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};
        // A result that breaks the step protocol fails the whole step.
        const auto run_step = [&] {
            SeqEngine::StepResult result = engine.step(step_plan);
            const std::string protocol_error =
                validate_step_result(step_plan, result, n_slots, validation_scratch);
            if (!protocol_error.empty()) {
                result.decode.clear();
                result.prefills.clear();
                result.state_clean = false;
                result.error = "engine step protocol violation: " + protocol_error;
            }
            return result;
        };
        SeqEngine::StepResult step_result = run_step();

        // Clean mixed-step failure isolation: when a mixed prefill+decode step
        // fails before mutating device state (e.g. mixed graph VRAM OOM), shed
        // the prefill slices and retry decode-only so live decoding clients
        // stay healthy instead of failing the entire batch.
        if (!step_result.ok() && step_result.state_clean &&
            !step_plan.decode.empty() && !step_plan.prefills.empty()) {
            const std::vector<PrefillSlice> shed = step_plan.prefills;
            const std::string shed_error = step_result.error;
            std::fprintf(stderr,
                "[parallel] mixed step failed cleanly (%s) — shedding %zu "
                "prefill slice(s) and retrying decode-only\n",
                shed_error.c_str(), shed.size());
            step_plan.prefills.clear();
            // One token per sequence: without the prefills a chain round
            // could reserve more pages than the step that just fit.
            for (auto & input : step_plan.decode) input.allow_speculation = false;
            if (engine.reserve_decode(step_plan)) {
                step_result = run_step();
                if (step_result.ok()) {
                    decode_only_until = std::chrono::steady_clock::now() +
                                        std::chrono::milliseconds(50);
                    if (shed.size() > 1) {
                        // Try a narrower mixed batch (both sequence count and
                        // total prefill rows) before charging any individual
                        // prefill with a failure strike.
                        mixed_prefill_limit =
                            std::max(1, static_cast<int>(shed.size()) / 2);
                        int shed_tokens = 0;
                        for (const PrefillSlice & slice : shed) {
                            shed_tokens += slice.max_tokens;
                        }
                        mixed_prefill_token_limit = std::max(1, shed_tokens / 2);
                    } else {
                        SchedSlot & ps = slots[(size_t)shed[0].slot];
                        if (ps.job && ++ps.mixed_shed_count >= 3) {
                            ps.error = to_response_error(
                                {GenerateErrorCode::PrefillFailed, shed_error});
                            ps.finished = true;
                        }
                    }
                }
            }
        }

        if (!step_result.ok()) {
            const std::string & error = step_result.error;
            std::fprintf(stderr,
                "[parallel] engine step failed: %s — "
                "failing all live requests\n", error.c_str());
            for (int i = 0; i < n_slots; i++) {
                if (slots[(size_t)i].job) {
                    slots[(size_t)i].error = ResponseError::internal(
                        "engine_step_failed", error);
                    retire_slot(i);
                }
            }
            continue;
        }
        // Long prompt work shares the time with the decoding requests, from
        // its first chunk to its last; a short prompt (an agent's next turn,
        // even when a prefix capture splits it in two forwards) does not hold
        // them up. The work is every prompt still prefilling, not one: an
        // agent's subagents arrive together, each prompt short, and the
        // decoding requests beside them would otherwise wait for all of them.
        if (!step_plan.prefills.empty()) {
            if (!step_plan.decode.empty()) {
                mixed_prefill_limit = 0;
                mixed_prefill_token_limit = 0;
            }
            const auto step_limits = engine.step_plan_limits((int)step_plan.decode.size());
            const int long_prompt_tokens = step_limits.time_share_prompt_tokens > 0
                ? step_limits.time_share_prompt_tokens
                : step_limits.max_prefill_tokens_per_sequence;
            long long prompt_work = 0;
            for (int i = 0; i < n_slots; ++i) {
                const SchedSlot & s = slots[(size_t)i];
                if (s.job && s.prefilling) prompt_work += s.prompt_new;
            }
            const bool long_prompt = prompt_work > long_prompt_tokens;
            for (const PrefillSlice & slice : step_plan.prefills) {
                SchedSlot & s = slots[(size_t)slice.slot];
                s.mixed_shed_count = 0;
                if (s.prompt_left != std::numeric_limits<int>::max())
                    s.prompt_left = std::max(0, s.prompt_left - slice.max_tokens);
            }
            if (long_prompt && !step_plan.decode.empty()) {
                const double share = step_limits.prefill_time_share;
                if (share > 0.0 && share < 1.0) {
                    const auto now = std::chrono::steady_clock::now();
                    decode_only_until = now + std::chrono::duration_cast<
                        std::chrono::steady_clock::duration>(
                            (now - step_started) * ((1.0 - share) / share));
                }
            }
        }
        for (const auto & out : step_result.decode) {
            if (out.slot < 0 || out.slot >= n_slots) continue;
            SchedSlot & s = slots[(size_t)out.slot];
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
            // Capped as the single-lane decode caps it: positions past the
            // output budget, or past an EOS, could not be used.
            if (out.spec_offered > 0) {
                s.acceptance.record_chain(
                    out.spec_accepted, out.spec_offered,
                    (int)(s.gen_tokens.size() - generated), room);
            }
        }
        using PrefillStatus = SeqEngine::PrefillOutput::Status;
        for (const auto & out : step_result.prefills) {
            if (out.slot < 0 || out.slot >= n_slots) continue;
            SchedSlot & s = slots[(size_t)out.slot];
            if (!s.job) continue;
            if (out.prefix_store.attempted()) {
                const ParsedRequest & captured_req = s.job->req;
                kv_cache_.captured(
                    s.cache_capture, out.prefix_store, captured_req.prompt_tokens,
                    captured_req.images
                        ? DiskPrefixCacheMode::Off
                        : captured_req.disk_cache_policy.mode,
                    [&]() { return session_replay_blob(captured_req, nullptr); });
                if (out.prefix_store.status == PrefixStoreEvent::Status::saved) {
                    s.keep_prefix_slot =
                        EngineCheckpoints::of(out.prefix_store.ticket.checkpoint).cache_slot();
                }
                if (out.prefix_store.status == PrefixStoreEvent::Status::saved &&
                    out.status != PrefillStatus::completed && out.status != PrefillStatus::failed &&
                    !s.capture_orphan && !s.cache_capture.active() &&
                    !captured_req.images) {
                    const int committed_tok = out.prefix_store.ticket.checkpoint.tokens;
                    const int committed_slot =
                        EngineCheckpoints::of(out.prefix_store.ticket.checkpoint).cache_slot();
                    auto followup = kv_cache_.plan_followup_capture(
                        captured_req.prompt_tokens, committed_tok, committed_slot);
                    if (followup.active() &&
                        engine.arm_followup_capture(out.slot, followup.ticket(), committed_tok)) {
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
                deferred_retry_at = {};
                // Recompute continues the same generation. Keep its original
                // timing boundary so decode wall time includes parking and
                // replay, matching the full response's completion-token count.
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
                continue;
            }
        }
        // Phase 4 — Non-blocking flush of every live slot's chunks. Progress
        // resets the stall clock; a reader that makes no progress for 30 s
        // or lets the buffer hit the cap is dropped (its slot retires).
        {
            std::chrono::steady_clock::time_point now{};
            bool have_now = false;
            for (int i = 0; i < n_slots; i++) {
                SchedSlot & s = slots[(size_t)i];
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
                        start_job_stream(s.job);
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
        // Phase 5 — Reap: finish the drains, then hand back the blocks of
        // every slot that ended this iteration so the next admit can use them.
        service_drains();
        for (int i = 0; i < n_slots; i++) {
            if (slots[(size_t)i].job && slots[(size_t)i].finished) {
                retire_slot(i);
            }
        }
    }

    // A prompt still being compressed returns to the queue below; the ones
    // not started yet are answered here.
    stop_pflash_thread();
    for (ServerJob * waiting : pflash_stage.jobs) {
        const ParsedRequest & req = waiting->req;
        const ResponseError error = ResponseError::unavailable(
            "server_shutting_down", "server shutting down");
        const json body = build_error_response(
            req.format, error, req.response_id);
        send_response(waiting->fd, response_error_http_status(error),
                      "application/json", body.dump() + "\n");
        finish_job(waiting);
    }
    pflash_stage.jobs.clear();

    kv_cache_.join_reads();

    // Shutdown: unblock every parked client thread.
    for (int i = 0; i < n_slots; i++) {
        if (slots[(size_t)i].job) {
            slots[(size_t)i].error = ResponseError::unavailable(
                "server_shutting_down", "server shutting down");
            retire_slot(i);
        }
    }
    service_drains();
    for (DrainJob & d : drains) finish_job(d.job);
    drains.clear();
    // Neither has a response committed: both are answered like the queue.
    for (const PrefixWaiter & w : prefix_waiters) {
        const ParsedRequest & req = w.job->req;
        const ResponseError error = ResponseError::unavailable(
            "server_shutting_down", "server shutting down");
        const json body = build_error_response(
            req.format, error, req.response_id);
        send_response(w.job->fd, response_error_http_status(error),
                      "application/json", body.dump() + "\n");
        finish_job(w.job);
    }
    prefix_waiters.clear();
    for (ServerJob * loading : disk_loading) {
        const ParsedRequest & req = loading->req;
        const ResponseError error = ResponseError::unavailable(
            "server_shutting_down", "server shutting down");
        const json body = build_error_response(
            req.format, error, req.response_id);
        send_response(loading->fd, response_error_http_status(error),
                      "application/json", body.dump() + "\n");
        finish_job(loading);
    }
    disk_loading.clear();
    if (deferred) {
        // No response has been committed for a deferred admission.
        const ParsedRequest & req = deferred->req;
        const ResponseError error = ResponseError::unavailable(
            "server_shutting_down", "server shutting down");
        const json body = build_error_response(
            req.format, error, req.response_id);
        send_response(deferred->fd, response_error_http_status(error),
                      "application/json", body.dump() + "\n");
        finish_job(deferred);
    }
    // Jobs that never reached admission are still parked in their client
    // threads too. Drain the raw queue before returning so run() does not hit
    // its client-shutdown timeout and the destructor never has to wake threads
    // after the server/backend teardown has already started.
    // A queued residency operation or a released model stops admission, not
    // this drain.
    while (ServerJob * queued = take_queued_job()) {
        const ParsedRequest & req = queued->req;
        const ResponseError error = ResponseError::unavailable(
            "server_shutting_down", "server shutting down");
        const json body = build_error_response(
            req.format, error, req.response_id);
        send_response(queued->fd, response_error_http_status(error),
                      "application/json", body.dump() + "\n");
        finish_job(queued);
    }
}


}  // namespace luce::common

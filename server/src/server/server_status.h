// Server status tracking for the /status introspection page.
//
// Thread-safe status tracker: worker thread writes, HTTP client threads read.
// Designed for minimal overhead on the inference hot path.

#pragma once

#include <nlohmann/json.hpp>

#include <chrono>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace luce::common {

using json = nlohmann::json;

// Performance record for one completed request.
struct PerfRecord {
    double prefill_tok_s    = 0.0;
    double decode_tok_s     = 0.0;
    float  accept_rate      = 0.0f;
    int    prompt_tokens    = 0;
    int    completion_tokens = 0;
    bool   cache_hit        = false;
    bool   pflash           = false;
    bool   spec_decode      = false;
    std::chrono::steady_clock::time_point timestamp;
    // Request shape, for the per-type completion-length averages of the thermal hint.
    bool   thinking_enabled = false;
    int    max_output       = 0;
    bool   has_tools        = false;
};

// Live inference phase.
enum class InferencePhase {
    IDLE,
    PREFILL,
    DECODE,
    MIXED,
};

static inline const char * phase_name(InferencePhase p) {
    switch (p) {
    case InferencePhase::IDLE:    return "idle";
    case InferencePhase::PREFILL: return "prefill";
    case InferencePhase::DECODE:  return "decode";
    case InferencePhase::MIXED:   return "mixed";
    default:                      return "unknown";
    }
}

class ServerStatus {
public:
    static constexpr int kMaxHistory = 50;

    // Request details passed at set_running time.
    struct RequestInfo {
        std::string model;
        std::string format;       // "chat", "anthropic", "responses"
        std::string session_id;
        int         max_output       = 0;
        float       temperature      = 0.0f;
        float       top_p            = 1.0f;
        int         top_k            = 0;
        bool        thinking_enabled = false;
        bool        has_tools        = false;   // tool definitions present: an agent loop, not a chat turn
    };

    // Called by worker thread to update live state.
    void set_running(const std::string & prompt_excerpt, int prompt_tokens,
                     bool is_stream, const RequestInfo & info) {
        std::lock_guard<std::mutex> lk(mu_);
        note_busy_locked(true);
        phase_ = InferencePhase::PREFILL;
        active_requests_ = 0;
        parked_requests_ = 0;
        offloaded_kv_bytes_ = 0;
        prompt_excerpt_ = prompt_excerpt;
        prompt_tokens_ = prompt_tokens;
        prefill_tokens_ = prompt_tokens;   // refined by set_prefill_tokens once the prefix cache is consulted
        completion_tokens_ = 0;
        session_over_ = false;
        if (info.has_tools) last_tools_at_ = std::chrono::steady_clock::now();
        is_stream_ = is_stream;
        draft_tokens_.clear();
        request_info_ = info;
        cache_hit_ = false;
        pflash_ = false;
        spec_decode_ = false;
        progress_decode_tokens_ = 0.0;
        progress_prefill_tokens_ = 0;
        progress_at_ = std::chrono::steady_clock::time_point{};
        started_at_ = std::chrono::steady_clock::now();
    }

    // Outer client request lifecycle (foreground vs X-Lucebox-Background: 1).
    void note_client_request_start(bool background) {
        std::lock_guard<std::mutex> lk(mu_);
        if (background) {
            ++background_active_requests_;
        } else {
            ++foreground_active_requests_;
            saw_foreground_request_ = true;
        }
    }

    void note_client_request_end(bool background) {
        std::lock_guard<std::mutex> lk(mu_);
        if (background) {
            if (background_active_requests_ > 0) --background_active_requests_;
        } else {
            if (foreground_active_requests_ > 0) --foreground_active_requests_;
            last_foreground_end_at_ = Clock::now();
        }
    }

    // Start of a concurrent request (set_running handles single-request mode):
    // clears session_over_ and refreshes the agent tool-use prior.
    void note_request_start(bool has_tools) {
        std::lock_guard<std::mutex> lk(mu_);
        session_over_ = false;
        if (has_tools) last_tools_at_ = std::chrono::steady_clock::now();
    }

    // End of a request: an agent that answered without calling a tool, or a
    // client that went away, is a session that is probably over, so the
    // continuation forecast stops until the next request arrives.
    void note_request_end(bool had_tools, bool made_tool_calls,
                          bool client_disconnected,
                          bool other_live_has_tools = false) {
        std::lock_guard<std::mutex> lk(mu_);
        if (other_live_has_tools) {
            session_over_ = false;
            last_tools_at_ = std::chrono::steady_clock::now();
            return;
        }
        if ((had_tools && !made_tool_calls) || client_disconnected) {
            session_over_ = true;
            last_tools_at_ = std::chrono::steady_clock::time_point{};
        }
    }

    // Concurrent scheduler: requests already dequeued from HttpServer's queue
    // that are still waiting in scheduler-internal queues (deferred, disk load,
    // prefix waiters, PFlash staging).
    void set_scheduler_waiting(int count, int prompt_tokens, double completion_tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        sched_waiting_count_ = count < 0 ? 0 : count;
        sched_waiting_prompt_tokens_ = prompt_tokens < 0 ? 0 : prompt_tokens;
        sched_waiting_completion_tokens_ = completion_tokens < 0.0 ? 0.0 : completion_tokens;
    }

    void scheduler_waiting_snapshot(int & count, int & prompt_tokens,
                                    double & completion_tokens) const {
        std::lock_guard<std::mutex> lk(mu_);
        count = sched_waiting_count_;
        prompt_tokens = sched_waiting_prompt_tokens_;
        completion_tokens = sched_waiting_completion_tokens_;
    }

    // Concurrent scheduler: exact remaining work over the live slots, refreshed
    // every few iterations. Used instead of the half-a-completion estimate
    // while fresh (kProgressMaxAgeS).
    void set_concurrent_progress(double remaining_decode_tokens, int remaining_prefill_tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        progress_decode_tokens_ = remaining_decode_tokens < 0.0 ? 0.0 : remaining_decode_tokens;
        progress_prefill_tokens_ = remaining_prefill_tokens < 0 ? 0 : remaining_prefill_tokens;
        progress_at_ = std::chrono::steady_clock::now();
    }

    // Tokens the backend actually has to prefill (prompt minus the restored prefix).
    void set_prefill_tokens(int n) {
        std::lock_guard<std::mutex> lk(mu_);
        prefill_tokens_ = n < 0 ? 0 : n;
    }

    void set_messages(const std::string & messages_json) {
        std::lock_guard<std::mutex> lk(mu_);
        messages_json_ = messages_json;
    }

    void set_decode() {
        std::lock_guard<std::mutex> lk(mu_);
        phase_ = InferencePhase::DECODE;
    }

    void set_flags(bool cache_hit, bool pflash, bool spec_decode) {
        std::lock_guard<std::mutex> lk(mu_);
        cache_hit_ = cache_hit;
        pflash_ = pflash;
        spec_decode_ = spec_decode;
    }

    void update_completion_tokens(int n) {
        std::lock_guard<std::mutex> lk(mu_);
        completion_tokens_ = n;
    }

    void set_draft_tokens(const std::vector<std::string> & tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        draft_tokens_ = tokens;
    }

    void set_idle() {
        std::lock_guard<std::mutex> lk(mu_);
        note_busy_locked(false);
        phase_ = InferencePhase::IDLE;
        active_requests_ = 0;
        parked_requests_ = 0;
        offloaded_kv_bytes_ = 0;
        progress_decode_tokens_ = 0.0;
        progress_prefill_tokens_ = 0;
        progress_at_ = std::chrono::steady_clock::time_point{};
        prompt_excerpt_.clear();
        draft_tokens_.clear();
    }

    // Concurrent serving intentionally exposes only aggregate live state.
    // A single request record/token feed cannot represent multiple slots
    // without mixing unrelated requests.
    void set_concurrent_requests(int n, int prefilling, int parked = 0,
                                  size_t offloaded_bytes = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        if (n < 0 || parked < 0 || parked > n ||
            prefilling < 0 || prefilling > n - parked) {
            throw std::invalid_argument("invalid concurrent request counts");
        }
        if (n == 0 || (active_requests_ == 0 && n > 0)) {
            progress_decode_tokens_ = 0.0;
            progress_prefill_tokens_ = 0;
            progress_at_ = std::chrono::steady_clock::time_point{};
        }
        if (active_requests_ == 0 && n > 0) {
            started_at_ = std::chrono::steady_clock::now();
            session_over_ = false;
        }
        note_busy_locked(n - parked > 0);
        active_requests_ = n;
        parked_requests_ = parked;
        offloaded_kv_bytes_ = offloaded_bytes;
        const int resident = n - parked;
        phase_ = resident == 0 ? InferencePhase::IDLE
               : prefilling == resident ? InferencePhase::PREFILL
               : prefilling == 0 ? InferencePhase::DECODE
                                 : InferencePhase::MIXED;
        prompt_excerpt_.clear();
        draft_tokens_.clear();
    }

    void record_perf(const PerfRecord & rec) {
        std::lock_guard<std::mutex> lk(mu_);
        if ((int)perf_history_.size() >= kMaxHistory) {
            perf_history_.erase(perf_history_.begin());
        }
        perf_history_.push_back(rec);
        total_requests_++;
        // Running rates for the thermal hint: cache hits and errors report
        // zero rates, which must not drag the estimate down.
        if (rec.prefill_tok_s > 0.0) prefill_tps_ema_ = ema(prefill_tps_ema_, rec.prefill_tok_s);
        if (rec.decode_tok_s > 0.0) decode_tps_ema_ = ema(decode_tps_ema_, rec.decode_tok_s);
        if (rec.completion_tokens > 0) {
            completion_len_ema_ = ema(completion_len_ema_, (double)rec.completion_tokens);
            double & bucket = completion_len_by_type_[len_bucket(rec.thinking_enabled, rec.max_output)];
            bucket = ema(bucket, (double)rec.completion_tokens);
        }
    }

    // Expected completion length for a request of this shape: the running
    // average of completed requests with the same thinking flag and
    // max_tokens bucket, else the global average, else the default. A
    // thinking request that runs 1500 tokens must not be forecast from
    // 200-token chat turns.
    static int len_bucket(bool thinking, int max_output) {
        const int b = max_output <= 0 ? 3 : max_output <= 256 ? 0 : max_output <= 1024 ? 1 : max_output <= 4096 ? 2 : 3;
        return b + (thinking ? 4 : 0);
    }
    double expected_completion_len(bool thinking, int max_output) const {
        std::lock_guard<std::mutex> lk(mu_);
        return expected_completion_len_locked(thinking, max_output);
    }

    // ─── Thermal hint ───────────────────────────────────────────────────
    // How many seconds of full-power GPU work the engine expects ahead: the
    // live request's remaining prefill and decode plus everything queued,
    // estimated from the phase, the request's progress and the running
    // prefill / decode rates. The box fan controller uses it to pick the
    // slowest fan that keeps the die under its limit at the end of the work,
    // instead of reacting to temperature after the fact. Rates before the
    // first completed request fall back to conservative defaults.
    struct ThermalHint {
        double      busy_s_ahead = 0.0;
        const char * phase = "idle";
        int         active = 0;               // requests being served
        int         queued = 0;               // requests waiting in the queue
        int         queued_prompt_tokens = 0;
        double      prefill_tok_s = 0.0;      // rate used for the estimate
        double      decode_tok_s = 0.0;
        double      completion_len = 0.0;     // expected tokens per completion
        double      elapsed_s = 0.0;          // of the live request / batch
        double      known_s = 0.0;            // live request + queue, no forecast
        double      duty_60s = 0.0;           // busy fraction of the last minute
        double      agent_prior = 0.0;        // duty assumed for a tool-using client before it is measured
        double      continuation_s = 0.0;     // forecast from max(duty, prior); 0 once the session is over
        bool        session_over = false;     // last request ended the session (final answer / client gone)
    };

    static constexpr double kDefaultPrefillTokS   = 2000.0;
    static constexpr double kDefaultDecodeTokS    = 40.0;
    static constexpr double kDefaultCompletionLen = 300.0;
    static constexpr double kMinRemainingTokens   = 50.0;   // never call a live request "almost done"
    // The engine sees one request at a time, but sessions repeat: an agent
    // loop that kept the GPU busy 80 % of the last minute will very likely
    // keep doing so. The hint therefore adds a continuation forecast: the
    // rest of a kLookaheadS window is assumed busy at the recent duty cycle.
    static constexpr double kLookaheadS = 60.0;
    // A request carrying tool definitions comes from an agent loop, which
    // will very likely call again within seconds: assume this duty from the
    // first request instead of waiting a minute for the measured fraction.
    static constexpr double kAgentDutyPrior = 0.5;
    static constexpr double kAgentPriorHoldS = 120.0;
    static constexpr double kProgressMaxAgeS = 5.0;

    // queued_completion_tokens: the sum of expected_completion_len() over the
    // queued requests, or a negative value to use the global average per request.
    ThermalHint thermal_hint(int queued_requests, int queued_prompt_tokens,
                             double queued_completion_tokens = -1.0) const {
        std::lock_guard<std::mutex> lk(mu_);
        ThermalHint h;
        h.prefill_tok_s  = prefill_tps_ema_ > 0.0 ? prefill_tps_ema_ : kDefaultPrefillTokS;
        h.decode_tok_s   = decode_tps_ema_ > 0.0 ? decode_tps_ema_ : kDefaultDecodeTokS;
        const double global_len = completion_len_ema_ > 0.0 ? completion_len_ema_ : kDefaultCompletionLen;
        h.completion_len = active_requests_ > 0
            ? global_len
            : expected_completion_len_locked(request_info_.thinking_enabled, request_info_.max_output);
        h.phase = phase_name(phase_);
        h.queued = queued_requests < 0 ? 0 : queued_requests;
        h.queued_prompt_tokens = queued_prompt_tokens < 0 ? 0 : queued_prompt_tokens;
        if (phase_ != InferencePhase::IDLE) {
            h.elapsed_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started_at_).count();
        }
        auto remaining_tokens = [&](int done, int cap) {
            double rem = h.completion_len - done;
            if (rem < kMinRemainingTokens) rem = kMinRemainingTokens;
            if (cap > 0 && (double)(cap - done) < rem) rem = (double)(cap - done);
            return rem < 0.0 ? 0.0 : rem;
        };
        double ahead = 0.0;
        if (active_requests_ > 0) {
            h.active = active_requests_;
            const bool fresh = progress_at_ != std::chrono::steady_clock::time_point{} &&
                std::chrono::duration<double>(std::chrono::steady_clock::now() - progress_at_).count() <= kProgressMaxAgeS;
            if (fresh) {
                // Concurrent scheduler with exact per-slot progress.
                ahead += progress_decode_tokens_ / h.decode_tok_s +
                         (double)progress_prefill_tokens_ / h.prefill_tok_s;
            } else {
                // Only aggregate counts: assume each resident request is
                // halfway through a completion.
                const int resident = active_requests_ - parked_requests_;
                ahead += resident * (0.5 * global_len / h.decode_tok_s);
            }
        } else if (phase_ == InferencePhase::PREFILL) {
            h.active = 1;
            double prefill_left = (double)prefill_tokens_ / h.prefill_tok_s - h.elapsed_s;
            if (prefill_left < 0.0) prefill_left = 0.0;
            ahead += prefill_left +
                     remaining_tokens(0, request_info_.max_output) / h.decode_tok_s;
        } else if (phase_ != InferencePhase::IDLE) {
            h.active = 1;
            ahead += remaining_tokens(completion_tokens_, request_info_.max_output) / h.decode_tok_s;
        }
        const double queued_len = queued_completion_tokens >= 0.0 ? queued_completion_tokens
                                                                  : h.queued * global_len;
        ahead += queued_len / h.decode_tok_s + (double)h.queued_prompt_tokens / h.prefill_tok_s;
        h.known_s = ahead;
        const auto now = std::chrono::steady_clock::now();
        h.duty_60s = busy_fraction_locked(now, kLookaheadS);
        if (last_tools_at_ != std::chrono::steady_clock::time_point{} &&
            std::chrono::duration<double>(now - last_tools_at_).count() <= kAgentPriorHoldS) {
            h.agent_prior = kAgentDutyPrior;
        }
        h.session_over = session_over_ && phase_ == InferencePhase::IDLE && active_requests_ == 0;
        const double duty = h.session_over ? 0.0 : (h.duty_60s > h.agent_prior ? h.duty_60s : h.agent_prior);
        h.continuation_s = duty * (kLookaheadS - ahead > 0.0 ? kLookaheadS - ahead : 0.0);
        h.busy_s_ahead = ahead + h.continuation_s;
        return h;
    }

    // Busy fraction of the last `window_s` seconds (0..1), for tests and tools.
    double busy_fraction(double window_s = kLookaheadS) const {
        std::lock_guard<std::mutex> lk(mu_);
        return busy_fraction_locked(std::chrono::steady_clock::now(), window_s);
    }

    static json thermal_hint_to_json(const ThermalHint & h) {
        const double ts = std::chrono::duration<double>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        return json{
            {"busy_s_ahead", h.busy_s_ahead},
            {"phase", h.phase},
            {"active", h.active},
            {"queued", h.queued},
            {"queued_prompt_tokens", h.queued_prompt_tokens},
            {"prefill_tok_s", h.prefill_tok_s},
            {"decode_tok_s", h.decode_tok_s},
            {"completion_len", h.completion_len},
            {"elapsed_s", h.elapsed_s},
            {"known_s", h.known_s},
            {"duty_60s", h.duty_60s},
            {"agent_prior", h.agent_prior},
            {"continuation_s", h.continuation_s},
            {"session_over", h.session_over},
            {"ts", ts},
        };
    }

    // Snapshot current state as JSON (thread-safe).
    json to_json() const {
        InferencePhase phase;
        std::string prompt_excerpt;
        int prompt_tokens = 0;
        int completion_tokens = 0;
        bool is_stream = false;
        std::vector<std::string> draft_tokens;
        std::vector<PerfRecord> history;
        int total_requests = 0;
        double elapsed_s = 0.0;
        RequestInfo info;
        bool cache_hit = false, pflash = false, spec_decode = false;
        std::string messages_json;
        int active_requests = 0, parked_requests = 0;
        int foreground_active = 0, background_active = 0;
        bool saw_foreground = false;
        double foreground_idle_s = -1.0;
        size_t offloaded_kv_bytes = 0;

        {
            std::lock_guard<std::mutex> lk(mu_);
            phase = phase_;
            prompt_excerpt = prompt_excerpt_;
            prompt_tokens = prompt_tokens_;
            completion_tokens = completion_tokens_;
            is_stream = is_stream_;
            draft_tokens = draft_tokens_;
            history = perf_history_;
            total_requests = total_requests_;
            info = request_info_;
            cache_hit = cache_hit_;
            pflash = pflash_;
            spec_decode = spec_decode_;
            messages_json = messages_json_;
            active_requests = active_requests_;
            parked_requests = parked_requests_;
            foreground_active = foreground_active_requests_;
            background_active = background_active_requests_;
            saw_foreground = saw_foreground_request_;
            if (foreground_active > 0) {
                foreground_idle_s = 0.0;
            } else if (saw_foreground) {
                foreground_idle_s = std::chrono::duration<double>(
                    Clock::now() - last_foreground_end_at_).count();
                if (foreground_idle_s < 0.0) foreground_idle_s = 0.0;
            }
            offloaded_kv_bytes = offloaded_kv_bytes_;
            if (phase != InferencePhase::IDLE) {
                elapsed_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - started_at_).count();
            }
        }

        json j;
        j["phase"] = phase_name(phase);
        j["total_requests"] = total_requests;
        j["active_requests"] = active_requests;
        j["parked_requests"] = parked_requests;
        j["foreground_active_requests"] = foreground_active;
        j["background_active_requests"] = background_active;
        if (saw_foreground) {
            j["foreground_idle_s"] = foreground_idle_s;
        } else {
            j["foreground_idle_s"] = nullptr;
        }
        j["offloaded_kv_bytes"] = offloaded_kv_bytes;

        if (phase != InferencePhase::IDLE && active_requests == 0) {
            j["current"] = {
                {"prompt_excerpt", prompt_excerpt},
                {"prompt_tokens", prompt_tokens},
                {"completion_tokens", completion_tokens},
                {"stream", is_stream},
                {"elapsed_s", elapsed_s},
                {"draft_tokens", draft_tokens},
                {"model", info.model},
                {"format", info.format},
                {"max_output", info.max_output},
                {"temperature", info.temperature},
                {"top_p", info.top_p},
                {"top_k", info.top_k},
                {"thinking_enabled", info.thinking_enabled},
                {"session_id", info.session_id},
                {"cache_hit", cache_hit},
                {"pflash", pflash},
                {"spec_decode", spec_decode},
                {"messages", messages_json},
            };
        } else {
            j["current"] = nullptr;
        }

        json perf = json::array();
        for (const auto & r : history) {
            perf.push_back({
                {"prefill_tok_s", r.prefill_tok_s},
                {"decode_tok_s", r.decode_tok_s},
                {"accept_rate", r.accept_rate},
                {"prompt_tokens", r.prompt_tokens},
                {"completion_tokens", r.completion_tokens},
                {"cache_hit", r.cache_hit},
                {"pflash", r.pflash},
                {"spec_decode", r.spec_decode},
            });
        }
        j["perf_history"] = perf;

        return j;
    }

    std::string to_sse_event() const {
        std::string data = to_json().dump(-1, ' ', false, json::error_handler_t::replace);
        return "event: status\ndata: " + data + "\n\n";
    }

private:
    mutable std::mutex mu_;

    // Live state.
    InferencePhase phase_ = InferencePhase::IDLE;
    std::string prompt_excerpt_;
    int prompt_tokens_ = 0;
    int prefill_tokens_ = 0;
    std::chrono::steady_clock::time_point last_tools_at_{};
    bool session_over_ = false;
    double progress_decode_tokens_ = 0.0;
    int progress_prefill_tokens_ = 0;
    std::chrono::steady_clock::time_point progress_at_{};
    int sched_waiting_count_ = 0;
    int sched_waiting_prompt_tokens_ = 0;
    double sched_waiting_completion_tokens_ = 0.0;
    int completion_tokens_ = 0;
    bool is_stream_ = false;
    std::vector<std::string> draft_tokens_;
    std::chrono::steady_clock::time_point started_at_;
    RequestInfo request_info_;
    bool cache_hit_ = false;
    bool pflash_ = false;
    bool spec_decode_ = false;
    std::string messages_json_;
    int active_requests_ = 0;
    int parked_requests_ = 0;
    int foreground_active_requests_ = 0;
    int background_active_requests_ = 0;
    bool saw_foreground_request_ = false;
    std::chrono::steady_clock::time_point last_foreground_end_at_{};
    size_t offloaded_kv_bytes_ = 0;

    // History.
    std::vector<PerfRecord> perf_history_;
    int total_requests_ = 0;

    // Running rates for the thermal hint (exponential moving averages).
    static double ema(double cur, double x) { return cur <= 0.0 ? x : 0.8 * cur + 0.2 * x; }
    double prefill_tps_ema_ = 0.0;
    double decode_tps_ema_ = 0.0;
    double completion_len_ema_ = 0.0;
    std::map<int, double> completion_len_by_type_;

    double expected_completion_len_locked(bool thinking, int max_output) const {
        const auto it = completion_len_by_type_.find(len_bucket(thinking, max_output));
        if (it != completion_len_by_type_.end() && it->second > 0.0) return it->second;
        return completion_len_ema_ > 0.0 ? completion_len_ema_ : kDefaultCompletionLen;
    }

    // Busy intervals of the recent past for the duty-cycle forecast. Written
    // only on phase transitions (a few per request), pruned on read.
    using Clock = std::chrono::steady_clock;
    std::deque<std::pair<Clock::time_point, Clock::time_point>> busy_intervals_;
    bool busy_ = false;
    Clock::time_point busy_since_{};

    void note_busy_locked(bool busy) {
        const auto now = Clock::now();
        if (busy && !busy_) {
            busy_ = true;
            busy_since_ = now;
        } else if (!busy && busy_) {
            busy_ = false;
            busy_intervals_.emplace_back(busy_since_, now);
            while (busy_intervals_.size() > 1024) busy_intervals_.pop_front();
        }
    }

    double busy_fraction_locked(Clock::time_point now, double window_s) const {
        if (window_s <= 0.0) return 0.0;
        const auto window_start = now - std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(window_s));
        double busy_s = 0.0;
        for (const auto & iv : busy_intervals_) {
            const auto s = iv.first > window_start ? iv.first : window_start;
            if (iv.second > s) busy_s += std::chrono::duration<double>(iv.second - s).count();
        }
        if (busy_) {
            const auto s = busy_since_ > window_start ? busy_since_ : window_start;
            if (now > s) busy_s += std::chrono::duration<double>(now - s).count();
        }
        const double f = busy_s / window_s;
        return f < 0.0 ? 0.0 : (f > 1.0 ? 1.0 : f);
    }
};

// RAII guard that resets status to idle on scope exit.
struct StatusGuard {
    ServerStatus & status;
    ~StatusGuard() { status.set_idle(); }
};

// RAII guard tracking an outer client request (foreground vs background).
struct ClientRequestGuard {
    ServerStatus & status;
    bool background = false;
    ClientRequestGuard(ServerStatus & s, bool bg) : status(s), background(bg) {
        status.note_client_request_start(background);
    }
    ClientRequestGuard(const ClientRequestGuard &) = delete;
    ClientRequestGuard & operator=(const ClientRequestGuard &) = delete;
    ClientRequestGuard(ClientRequestGuard &&) = delete;
    ClientRequestGuard & operator=(ClientRequestGuard &&) = delete;
    ~ClientRequestGuard() {
        status.note_client_request_end(background);
    }
};

}  // namespace luce::common

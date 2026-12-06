// Real HTTP + existing batch schedulers, with deterministic host-only engines.
// Protects cross-model admission, tokenization, retirement and worker ownership.
#include "CppUnitTestFramework.hpp"
#include "server/http_server.h"
#include "engine/luce_engine.h"
#include "common/batching/batch_engine.h"
#include "gguf.h"

#if !defined(_WIN32)
#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace {
using namespace luce::common;
using luce::engine::LuceEngine;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
struct ModelRoutingFixture {};
HttpReadLimits g_read_limits;   // a test sets short deadlines before building RunningModels
#define ROUTING_CHECK(expression) do { \
    if (!(expression)) throw std::runtime_error( \
        std::string("routing check at line ") + std::to_string(__LINE__) + ": " #expression); \
} while (false)

class Socket {
public:
    explicit Socket(int fd) : fd_(fd) { ROUTING_CHECK(fd >= 0); }
    ~Socket() { close(); }
    Socket(Socket && other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
    Socket(const Socket &) = delete;
    int get() const { return fd_; }
    void close() { if (fd_ >= 0) ::close(fd_); fd_ = -1; }
    void send(const std::string & data) {
        size_t offset = 0;
        while (offset < data.size()) {
            const auto n = ::send(fd_, data.data() + offset, data.size() - offset, MSG_NOSIGNAL);
            ROUTING_CHECK(n > 0);
            offset += (size_t)n;
        }
    }
    std::string read() {
        std::string response;
        const auto deadline = Clock::now() + 5s;
        for (;;) {
            ROUTING_CHECK(Clock::now() < deadline);
            pollfd pfd{fd_, POLLIN, 0};
            const int ready = poll(&pfd, 1, 100);
            ROUTING_CHECK(ready >= 0);
            if (!ready) continue;
            char bytes[4096];
            const auto n = recv(fd_, bytes, sizeof(bytes), 0);
            ROUTING_CHECK(n >= 0);
            if (n == 0) return response;
            response.append(bytes, (size_t)n);
        }
    }
private:
    int fd_;
};

json response_body(const std::string & response, int status = 200) {
    ROUTING_CHECK(response.rfind("HTTP/1.1 " + std::to_string(status) + " ", 0) == 0);
    const auto boundary = response.find("\r\n\r\n");
    ROUTING_CHECK(boundary != std::string::npos);
    return json::parse(response.substr(boundary + 4));
}

class HeldEngine final : public BatchEngine {
public:
    int slot_count() const override { return 2; }
    int max_context() const override { return 64; }
    // A 128-token pool: each resident slot holds 32 tokens, a parked one none.
    KvPoolTokens kv_pool_tokens() const override {
        std::lock_guard<std::mutex> lock(mu);
        int resident = 0;
        for (size_t i = 0; i < active.size(); ++i) resident += active[i] && !suspended[i];
        return {128, 128 - 32 * resident};
    }
    bool token_is_eos(int32_t token) const override { return token == 2; }
    StepPlanLimits step_plan_limits(int) const override { return {2, 64, 128}; }
    AdmitResult admit(uint64_t, const std::vector<int32_t> & prompt,
                      const SamplerCfg & sampler) override {
        std::lock_guard<std::mutex> lock(mu);
        ++attempts;
        attempted_sizes.push_back(prompt.size());
        cv.notify_all();
        if (prompt.size() > prompt_capacity) return {AdmitResult::Status::capacity_exceeded, -1, "prompt exceeds pool"};
        if (capacity_busy || prompt.size() > max_admit_tokens_now || prompt == busy_prompt ||
            suspended[0] || suspended[1])
            return {AdmitResult::Status::busy, -1, "KV headroom occupied"};
        if (fail_next) {
            fail_next = false;
            return {AdmitResult::Status::failed, -1, "injected admission failure"};
        }
        for (int i = 0; i < 2; ++i) {
            if (active[i]) continue;
            active[i] = true;
            prompts.push_back(prompt);
            temperatures.push_back(sampler.temp);
            admission_of[(size_t)i] = ++admissions;
            cv.notify_all();
            return {AdmitResult::Status::admitted, i, {}};
        }
        return {AdmitResult::Status::busy, -1, {}};
    }
    StepResult step(const StepPlan & plan) override {
        std::unique_lock<std::mutex> lock(mu);
        if (block_step) {
            inside_block = true;
            cv.notify_all();
            cv.wait(lock, [&] { return !block_step; });
        }
        StepResult result;
        if (fail_mixed_clean && !plan.decode.empty() && !plan.prefills.empty()) {
            ++mixed_clean_failures;
            result.error = "mixed prefill+decode scratch OOM";
            result.state_clean = true;
            cv.notify_all();
            return result;
        }
        if (speculative_pressure && plan.decode.size() > 1 &&
            std::any_of(plan.decode.begin(), plan.decode.end(),
                [](const auto & input) { return input.allow_speculation; })) {
            result.error = "unreserved speculative step";
            return result;
        }
        for (const auto & slice : plan.prefills) {
            const int32_t first = admission_of[(size_t)slice.slot] > 1 ? subsequent_first_token : 0;
            result.prefills.push_back({slice.slot,
                release ? PrefillOutput::Status::completed : PrefillOutput::Status::advanced,
                release ? first : -1, {}});
        }
        for (const auto & input : plan.decode) {
            ROUTING_CHECK(!suspended[(size_t)input.slot]);
            auto & steps = decode_steps[(size_t)input.slot];
            if (steps == 0 && first_decode_delay.count() > 0) {
                std::this_thread::sleep_for(first_decode_delay);
            }
            const int token = non_eos[(size_t)input.slot] ? 1 :
                decode_pressure && !suspensions && steps < 2 ? 1 : 2;
            ++steps;
            result.decode.push_back({input.slot, token, false, {}});
        }
        if (!plan.decode.empty()) cv.notify_all();
        const auto step_delay = !plan.decode.empty() ? decode_step_delay : std::chrono::milliseconds{0};
        // An unfinished fake prefill yields control to the real scheduler,
        // allowing admission and cancellation without timing-based completion.
        lock.unlock();
        if (step_delay.count() > 0) std::this_thread::sleep_for(step_delay);
        else std::this_thread::yield();
        return result;
    }
    void retire(int slot) override {
        std::lock_guard<std::mutex> lock(mu);
        active.at((size_t)slot) = false;
        suspended.at((size_t)slot) = false;
        recompute.at((size_t)slot) = false;
        ++retirements;
        cv.notify_all();
    }
    bool reserve_decode(const StepPlan & plan) override {
        std::lock_guard<std::mutex> lock(mu);
        // Chain rounds run only in steps without prompt work; here they never fit.
        if (speculation_without_prefill_overflows && plan.prefills.empty() &&
            std::any_of(plan.decode.begin(), plan.decode.end(),
                [](const auto & input) { return input.allow_speculation; })) {
            return false;
        }
        if (speculative_pressure && plan.decode.size() > 1 &&
            std::any_of(plan.decode.begin(), plan.decode.end(),
                [](const auto & input) { return input.allow_speculation; })) {
            ++speculative_retries;
            return false;
        }
        return !decode_pressure || plan.decode.size() < 2 ||
               decode_steps[0] == 0 || decode_steps[1] == 0;
    }
    size_t kv_offload_capacity() const override { return 64; }
    KvOffloadState kv_offload_state(int slot) const override {
        std::lock_guard<std::mutex> lock(mu);
        const bool parked = suspended.at((size_t)slot);
        const bool recomputing = recompute.at((size_t)slot);
        return {parked, recomputing, parked && !recomputing ? 64u : 0u};
    }
    KvOffloadFootprint kv_offload_footprint(int slot) const override {
        std::lock_guard<std::mutex> lock(mu);
        return footprint.at((size_t)slot);
    }
    bool offload_kv(int slot, size_t available, std::string & error) override {
        std::lock_guard<std::mutex> lock(mu);
        if (available < 64) { error = "RAM budget exhausted"; return false; }
        ROUTING_CHECK(active.at((size_t)slot) && !suspended.at((size_t)slot));
        suspended[(size_t)slot] = true;
        last_suspended_slot = slot;
        ++suspensions;
        block_step = hold_on_suspend;
        cv.notify_all();
        return true;
    }
    bool restore_kv(int slot, std::string & error) override {
        std::lock_guard<std::mutex> lock(mu);
        ++restore_attempts;
        if (defer_restore_while_resident) {
            for (size_t other = 0; other < active.size(); ++other) {
                if ((int)other != slot && active[other] && !suspended[other]) {
                    error.clear();
                    return false;
                }
            }
        }
        // Inject a copy failure only for RAM checkpoints. Recompute has no
        // payload to copy, but can still wait for capacity above.
        if (fail_restore && !recompute.at((size_t)slot)) {
            error = "injected restore failure";
            return false;
        }
        ROUTING_CHECK(suspended.at((size_t)slot));
        for (size_t other = 0; other < active.size(); ++other) {
            resumed_with_resident |= (int)other != slot &&
                active[other] && !suspended[other];
        }
        suspended[(size_t)slot] = false;
        recompute[(size_t)slot] = false;
        ++resumptions;
        cv.notify_all();
        return true;
    }
    bool evict_kv(int slot, int32_t, std::string & error) override {
        std::lock_guard<std::mutex> lock(mu);
        if (fail_evict) { error = "injected evict failure"; return false; }
        ROUTING_CHECK(active.at((size_t)slot));
        suspended[(size_t)slot] = true;
        recompute[(size_t)slot] = true;
        ++evictions;
        block_step = hold_on_suspend;
        cv.notify_all();
        return true;
    }
    bool kv_restore_feasible(int slot) const override {
        std::lock_guard<std::mutex> lock(mu);
        return feasible_restore && suspended.at((size_t)slot);
    }
    void start_decode_pressure(bool hold = true) {
        std::lock_guard<std::mutex> lock(mu);
        decode_pressure = true;
        hold_on_suspend = hold;
        release = true;
    }
    void wait_suspension() {
        std::unique_lock<std::mutex> lock(mu);
        ROUTING_CHECK(cv.wait_for(lock, 5s, [&] { return suspensions + evictions == 1 && inside_block; }));
    }
    void wait_suspensions(int count) {
        std::unique_lock<std::mutex> lock(mu);
        ROUTING_CHECK(cv.wait_for(lock, 5s, [&] { return suspensions >= count; }));
    }
    void wait_admissions(int count) {
        std::unique_lock<std::mutex> lock(mu);
        ROUTING_CHECK(cv.wait_for(lock, 5s, [&] { return admissions >= count; }));
    }
    void wait_retirements(int count) {
        std::unique_lock<std::mutex> lock(mu);
        ROUTING_CHECK(cv.wait_for(lock, 5s, [&] { return retirements >= count; }));
    }
    void wait_resumptions(int count) {
        std::unique_lock<std::mutex> lock(mu);
        ROUTING_CHECK(cv.wait_for(lock, 5s, [&] { return resumptions >= count; }));
    }
    void wait_evictions(int count) {
        std::unique_lock<std::mutex> lock(mu);
        ROUTING_CHECK(cv.wait_for(lock, 5s, [&] { return evictions >= count; }));
    }
    void finish() {
        std::lock_guard<std::mutex> lock(mu);
        release = true;
        block_step = false;
        cv.notify_all();
    }
    mutable std::mutex mu;
    std::condition_variable cv;
    std::array<bool, 2> active{}, suspended{}, recompute{}, non_eos{};
    std::array<int, 2> decode_steps{};
    std::chrono::milliseconds first_decode_delay{0};
    std::chrono::milliseconds decode_step_delay{0};
    bool decode_pressure = false, hold_on_suspend = false, fail_restore = false;
    bool speculative_pressure = false;
    int speculative_retries = 0;
    bool fail_evict = false, feasible_restore = false;
    bool defer_restore_while_resident = false;
    int restore_attempts = 0;
    bool resumed_with_resident = false;
    int suspensions = 0, resumptions = 0, evictions = 0;
    size_t prompt_capacity = 64;
    size_t max_admit_tokens_now = 64;
    std::vector<int32_t> busy_prompt;  // this prompt never fits
    bool capacity_busy = false;
    bool fail_mixed_clean = false;
    bool speculation_without_prefill_overflows = false;
    int mixed_clean_failures = 0;
    std::array<KvOffloadFootprint, 2> footprint{};
    int last_suspended_slot = -1;
    bool release = false, fail_next = false, block_step = false, inside_block = false;
    int attempts = 0;
    std::vector<size_t> attempted_sizes;
    int admissions = 0, retirements = 0;
    int32_t subsequent_first_token = 0;
    std::array<int, 2> admission_of{};
    std::vector<std::vector<int32_t>> prompts;
    std::vector<float> temperatures;
};

struct RoutedBackend : ModelBackend {
    HeldEngine engine;
    BatchEngine * batch_engine() override { return &engine; }
    void print_ready_banner() const override {}
    bool park(ParkTarget) override { return true; }
    bool unpark(ParkTarget) override { return true; }
    bool is_target_parked() const override { return false; }
    GenerateResult generate_impl(const GenerateRequest &, const DaemonIO &) override { return {}; }
    bool snapshot_save(int) override { return false; }
    void snapshot_free(int) override {}
    bool snapshot_used(int) const override { return false; }
    int snapshot_cur_pos(int) const override { return 0; }
    GenerateResult restore_and_generate_impl(int, const GenerateRequest &, const DaemonIO &) override { return {}; }
    bool handle_compress(const std::string &, const DaemonIO &) override { return false; }
    bool pflash_gives_candidate_scores() const override { return true; }
    void free_drafter() override {}
    void shutdown() override {}
};

// Exercises the existing ModelBackend::generate path without a BatchEngine.
// The gate models work boundaries where real backends poll DaemonIO cancellation.
struct HeldSingleBackend final : RoutedBackend {
    BatchEngine * batch_engine() override { return nullptr; }
    GenerateResult generate_impl(const GenerateRequest & req, const DaemonIO & io) override {
        std::unique_lock<std::mutex> lock(mu);
        ++calls;
        prompts.push_back(req.prompt);
        temperatures.push_back(req.sampler.temp);
        cv.notify_all();
        const auto deadline = Clock::now() + 5s;
        while (!released && !io.is_cancelled() && Clock::now() < deadline) {
            cv.wait_for(lock, 10ms);
        }
        GenerateResult result;
        if (io.is_cancelled()) {
            ++cancellations;
            cv.notify_all();
        } else if (!released) {
            return result; // Bounded failure if the server never cancels or releases us.
        } else {
            result.tokens = {0, 2};
            for (int32_t token : result.tokens) io.emit(token);
        }
        result.succeed();
        return result;
    }
    void wait_calls(int count) {
        std::unique_lock<std::mutex> lock(mu);
        ROUTING_CHECK(cv.wait_for(lock, 5s, [&] { return calls >= count; }));
    }
    void wait_cancellations(int count) {
        std::unique_lock<std::mutex> lock(mu);
        ROUTING_CHECK(cv.wait_for(lock, 5s, [&] { return cancellations >= count; }));
    }
    void finish() {
        std::lock_guard<std::mutex> lock(mu);
        released = true;
        cv.notify_all();
    }
    std::mutex mu;
    std::condition_variable cv;
    bool released = false;
    int calls = 0, cancellations = 0;
    std::vector<std::vector<int32_t>> prompts;
    std::vector<float> temperatures;
};

void load_tokenizer(Tokenizer & tokenizer, bool second, const char * first_output,
                    bool pflash_chat_tokens = false) {
    gguf_context * ctx = gguf_init_empty();
    const char * first[] = {first_output, "x", "<eos>", "y", "s"};
    const char * pflash_first[] = {first_output, "x", "<eos>", "y", "s",
                                   "<|im_start|>", "<|im_end|>", "\xC4\x8A",
                                   "u", "e", "r", "a", "i", "t", "n",
                                   "<", ">", "/", "h", "k"};
    const char * other[] = {"s", "y", "<eos>", "x", "q"};
    const uint32_t types[] = {1, 1, 3, 1, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    const int n_tokens = (!second && pflash_chat_tokens) ? 20 : 5;
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens",
                     second ? other : (pflash_chat_tokens ? pflash_first : first), n_tokens);
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_UINT32, types, n_tokens);
    gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", 2);
    const auto path = std::filesystem::temp_directory_path() /
        ("luce-routing-" + std::to_string(getpid()) + (second ? "-b.gguf" : "-a.gguf"));
    gguf_write_to_file(ctx, path.c_str(), false);
    gguf_free(ctx);
    const bool loaded = tokenizer.load_from_gguf(path.c_str());
    std::filesystem::remove(path);
    ROUTING_CHECK(loaded);
}

class RunningModels {
public:
    // Owners precede the refs so refs bind to live backends; whichever owner is
    // moved into a LuceEngine leaves the ref usable while the engine lives.
    std::unique_ptr<RoutedBackend> first_owned =
        std::make_unique<RoutedBackend>();
    std::unique_ptr<RoutedBackend> second_owned =
        std::make_unique<RoutedBackend>();
    std::unique_ptr<HeldSingleBackend> single_owned =
        std::make_unique<HeldSingleBackend>();
    std::unique_ptr<HeldSingleBackend> first_single_owned =
        std::make_unique<HeldSingleBackend>();
    RoutedBackend & first = *first_owned;
    RoutedBackend & second = *second_owned;
    HeldSingleBackend & single = *single_owned;
    HeldSingleBackend & first_single = *first_single_owned;
    std::unique_ptr<LuceEngine> listener_engine, peer_engine;
    Tokenizer first_tok, second_tok;
    std::unique_ptr<HttpServer> listener, peer;
    std::thread runner;
    int port = 0;
    std::atomic<int> result{-1};

    explicit RunningModels(bool single_peer = false, bool single_listener = false,
                           bool load_balancing = true, int queue_limit = 0,
                           bool reverse_priority = false, size_t offload_bytes = 0,
                           const char * first_output = "q", int model_queue_limit = -1,
                           int first_max_ctx = 64, bool first_pflash = false,
                           int default_max_tokens = -1) {
        load_tokenizer(first_tok, false, first_output, first_pflash);
        load_tokenizer(second_tok, true, "s");
        // Obtain a loopback test port from the OS, then hand it to HttpServer.
        Socket reservation(socket(AF_INET, SOCK_STREAM, 0));
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        ROUTING_CHECK(bind(reservation.get(), (sockaddr *)&address, sizeof(address)) == 0);
        socklen_t length = sizeof(address);
        ROUTING_CHECK(getsockname(reservation.get(), (sockaddr *)&address, &length) == 0);
        port = ntohs(address.sin_port);
        ServerConfig config;
        config.host = "127.0.0.1";
        config.port = port;
        config.model_name = "qwen";
        config.max_ctx = first_max_ctx;
        config.http_read = g_read_limits;
        config.pflash = first_pflash;
        if (first_pflash) {
            config.pflash_threshold = 4;
        }
        config.routing_queue_limit = queue_limit;
        config.queue_limit = model_queue_limit;
        config.decode_kv_offload_bytes = offload_bytes;
        config.default_max_tokens = default_max_tokens >= 0
            ? default_max_tokens
            : (first_pflash ? first_max_ctx : 4);
        config.prefix_cache_cap = 0;
        config.shared_prefix = SharedPrefixMode::off;
        config.admission_coalesce_ms = 0;
        config.chat_template_src = first_pflash ? "" : "{{ messages[0]['content'] }}";
        config.chat_codec = first_pflash ? "qwen3.5" : "";
        config.sampler_defaults.has_temperature = true;
        config.sampler_defaults.temperature = 0.2f;
        listener_engine = std::make_unique<LuceEngine>(
            single_listener ? std::move(first_single_owned)
                            : std::move(first_owned));
        listener =
            std::make_unique<HttpServer>(*listener_engine, first_tok, config);
        if (first_pflash) {
            listener->set_drafter_tokenizer(&first_tok);
        }
        config.model_name = "ds4";
        config.max_ctx = 64;
        config.pflash = false;
        config.default_max_tokens = 4;
        config.chat_codec = "";
        config.chat_template_src = "y{{ messages[0]['content'] }}";
        config.sampler_defaults.temperature = 0.7f;
        peer_engine = std::make_unique<LuceEngine>(
            single_peer ? std::move(single_owned) : std::move(second_owned));
        peer = std::make_unique<HttpServer>(*peer_engine, second_tok, config);
        if (reverse_priority) std::swap(listener, peer);
        reservation.close();
        runner = std::thread([this, load_balancing] {
            result = load_balancing ? listener->run({listener.get(), peer.get()})
                                    : listener->run();
        });
        try {
            // Wait on actual listener readiness, not a fixed startup sleep.
            const auto deadline = Clock::now() + 5s;
            for (;;) {
                ROUTING_CHECK(result.load() == -1);
                Socket probe(socket(AF_INET, SOCK_STREAM, 0));
                address.sin_port = htons(port);
                if (connect(probe.get(), (sockaddr *)&address, sizeof(address)) == 0) break;
                ROUTING_CHECK(Clock::now() < deadline);
                std::this_thread::yield();
            }
        } catch (...) { stop(); throw; }
    }
    ~RunningModels() { stop(); }
    void stop() {
        listener->request_stop();
        first.engine.finish();
        second.engine.finish();
        single.finish();
        first_single.finish();
        if (runner.joinable()) runner.join();
    }
    Socket connect_client() {
        Socket client(socket(AF_INET, SOCK_STREAM, 0));
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(port);
        ROUTING_CHECK(connect(client.get(), (sockaddr *)&address, sizeof(address)) == 0);
        return client;
    }
    Socket post(json body, const std::string & path = "/v1/chat/completions") {
        auto client = connect_client();
        const auto text = body.dump();
        client.send("POST " + path + " HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                    std::to_string(text.size()) + "\r\n\r\n" + text);
        return client;
    }
    json get(const std::string & path) {
        auto client = connect_client();
        client.send("GET " + path + " HTTP/1.1\r\nHost: localhost\r\n\r\n");
        return response_body(client.read());
    }
    // Polls the listener's /props until `busy` slots are taken and `waiting`
    // requests wait; returns that load.
    json wait_engine_load(int busy, int waiting) {
        const auto deadline = Clock::now() + 5s;
        for (;;) {
            json load = get("/props")["load"];
            if (load["slots_busy"] == busy && load["waiting"] == waiting) return load;
            ROUTING_CHECK(Clock::now() < deadline);
            std::this_thread::yield();
        }
    }
    void wait_load(int first_count, int second_count) {
        const auto deadline = Clock::now() + 5s;
        for (;;) {
            const auto status = get("/status/json")["models"];
            if (status[0]["in_flight"] == first_count && status[1]["in_flight"] == second_count) return;
            ROUTING_CHECK(Clock::now() < deadline);
            std::this_thread::yield();
        }
    }
};

json chat(const char * model = "qwen", bool stream = false) {
    return {{"model", model}, {"stream", stream}, {"max_tokens", 4},
            {"messages", {{{"role", "user"}, {"content", "x"}}}}};
}

// One model served alone, as a box runs it, with --queue-limit `limit`
// (negative: none). `single`: the single-request worker instead of slots.
struct OneModel : RunningModels {
    explicit OneModel(int limit, bool single = false, int default_max_tokens = 4)
        : RunningModels(false, single, false, 0, false, 0, "q", limit, 64, false,
                        default_max_tokens) {}
};

json chat_saying(const char * content) {
    json body = chat();
    body["messages"][0]["content"] = content;
    return body;
}
} // namespace

TEST_CASE(ModelRoutingFixture, test_two_plus_two_preserves_batching_and_independent_progress) {
    RunningModels models;
    std::vector<Socket> clients;
    for (int i = 0; i < 4; ++i) {
        clients.push_back(models.post(chat(i % 2 ? "ds4" : "qwen")));
        (i < 2 ? models.first : models.second).engine.wait_admissions(i % 2 + 1);
    }
    models.wait_load(2, 2);
    response_body(models.post(chat("ds4")).read(), 503);
    models.first.engine.finish();
    for (int i : {0, 1}) {
        const auto body = response_body(clients[i].read());
        ROUTING_CHECK(body["model"] == "qwen");
        ROUTING_CHECK(body["choices"][0]["message"]["content"] == "q");
    }
    models.wait_load(0, 2); // DS4 cannot stall Qwen's worker or response path.
    models.second.engine.finish();
    for (int i : {2, 3}) {
        const auto body = response_body(clients[i].read());
        ROUTING_CHECK(body["model"] == "ds4");
        ROUTING_CHECK(body["choices"][0]["message"]["content"] == "s");
    }
    models.wait_load(0, 0);
    ROUTING_CHECK(models.first.engine.prompts[0] == std::vector<int32_t>({1}));
    ROUTING_CHECK(models.second.engine.prompts[0] == std::vector<int32_t>({1, 3}));
    ROUTING_CHECK(models.first.engine.temperatures[0] == 0.2f);
    ROUTING_CHECK(models.second.engine.temperatures[0] == 0.7f);
    const auto list = models.get("/v1/models")["data"];
    ROUTING_CHECK(list.size() == 2);
    ROUTING_CHECK(list[0]["id"] == "qwen" && list[1]["id"] == "ds4");
    const auto codex = models.get("/v1/models?client_version=test")["models"];
    ROUTING_CHECK(codex.size() == 2 && codex[1]["slug"] == "ds4");
    const auto props = models.get("/props");
    ROUTING_CHECK(props["server"]["props_schema"] == 3);
    ROUTING_CHECK(props["models"][1]["props"]["model_alias"] == "ds4");
}

TEST_CASE(ModelRoutingFixture, test_rejected_requests_and_engine_failure_release_capacity) {
    RunningModels models;
    response_body(models.post(chat("missing"), "/v1/messages/count_tokens").read(), 404);
    auto invalid = chat(); invalid.erase("messages");
    response_body(models.post(invalid).read(), 400);
    invalid = chat(); invalid["model"] = 42;
    response_body(models.post(invalid).read(), 400);
    invalid = chat(); invalid["messages"][0]["content"] = std::string(100, 'x');
    response_body(models.post(invalid).read(), 400);
    response_body(models.post(chat("auto"), "/v1/messages/count_tokens").read(), 400);
    ROUTING_CHECK(response_body(models.post(chat("ds4"), "/v1/messages/count_tokens").read())["input_tokens"] == 2);
    ROUTING_CHECK(response_body(models.post(chat("qwen"), "/v1/messages/count_tokens").read())["input_tokens"] == 1);
    {
        std::lock_guard<std::mutex> lock(models.first.engine.mu);
        models.first.engine.fail_next = true;
    }
    response_body(models.post(chat("qwen")).read(), 500);
    models.wait_load(0, 0);
    models.first.engine.finish();
    ROUTING_CHECK(response_body(models.post(chat("qwen")).read())["model"] == "qwen");
}

TEST_CASE(ModelRoutingFixture, test_disconnect_holds_capacity_until_engine_retirement) {
    RunningModels models;
    auto a = models.post(chat("qwen"));
    auto b = models.post(chat("qwen"));
    models.first.engine.wait_admissions(2);
    {
        std::unique_lock<std::mutex> lock(models.first.engine.mu);
        models.first.engine.block_step = true;
        ROUTING_CHECK(models.first.engine.cv.wait_for(lock, 5s, [&] { return models.first.engine.inside_block; }));
    }
    // A TCP reset is an unambiguous disconnect. FIN alone also represents a
    // legitimate HTTP client that half-closes its write side and keeps reading.
    linger reset{1, 0};
    ROUTING_CHECK(setsockopt(a.get(), SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)) == 0);
    a.close(); // A running step still owns this request's state.
    models.second.engine.finish();
    ROUTING_CHECK(response_body(models.post(chat("qwen")).read())["model"] == "ds4");
    models.wait_load(2, 0); // Fallback did not reclaim a primary slot mid-step.
    {
        std::lock_guard<std::mutex> lock(models.first.engine.mu);
        models.first.engine.block_step = false;
        models.first.engine.cv.notify_all();
    }
    models.first.engine.wait_retirements(1);
    models.wait_load(1, 0);
    auto replacement = models.post(chat("qwen"));
    models.first.engine.wait_admissions(3);
    models.first.engine.finish();
    ROUTING_CHECK(response_body(b.read())["model"] == "qwen");
    ROUTING_CHECK(response_body(replacement.read())["model"] == "qwen");
    models.wait_load(0, 0);
}

TEST_CASE(ModelRoutingFixture, test_response_protocols_use_selected_model_and_terminal_event) {
    RunningModels models;
    {
        std::lock_guard<std::mutex> lock(models.first.engine.mu);
        models.first.engine.capacity_busy = true;
    }
    models.second.engine.finish();
    const auto stream = models.post(chat("ds4", true)).read();
    ROUTING_CHECK(stream.rfind("HTTP/1.1 200 ", 0) == 0);
    ROUTING_CHECK(stream.find("\"model\":\"ds4\"") != std::string::npos);
    ROUTING_CHECK(stream.find("\"content\":\"s\"") != std::string::npos);
    ROUTING_CHECK(stream.find("data: [DONE]") != std::string::npos);
    const auto message = response_body(models.post(chat("ds4"), "/v1/messages").read());
    ROUTING_CHECK(message["model"] == "ds4");
    ROUTING_CHECK(message["content"][0]["text"] == "s");
    json request = {{"model", "ds4"}, {"input", {{{"role", "user"}, {"content", "x"}}}},
                    {"max_output_tokens", 4}};
    const auto response = response_body(models.post(request, "/v1/responses").read());
    ROUTING_CHECK(response["model"] == "ds4");
    ROUTING_CHECK(response["output"][0]["content"][0]["text"] == "s");
    models.wait_load(0, 0);
}

TEST_CASE(ModelRoutingFixture, test_responses_nonstream_preserves_prose_and_multiple_calls) {
    const char * generated =
        "Listing.\n<tool_call>\n<function=ls>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=read>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>";
    for (bool single : {false, true}) {
        RunningModels models(false, single, false, 0, false, 0, generated);
        models.first.engine.finish();
        models.first_single.finish();
        const json request = json::parse(R"({
            "model": "qwen",
            "input": [{"role": "user", "content": "x"}],
            "max_output_tokens": 4,
            "tools": [
                {"type": "function", "name": "ls",
                 "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
                {"type": "function", "name": "read",
                 "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}
            ]
        })");
        const auto body = response_body(models.post(request, "/v1/responses").read());
        const auto & output = body.at("output");
        ROUTING_CHECK(output.size() == 3);
        ROUTING_CHECK(output.at(0).at("type") == "message");
        ROUTING_CHECK(output.at(0).at("role") == "assistant");
        ROUTING_CHECK(output.at(0).at("content").at(0).at("text") == "Listing.\n");
        for (size_t index : {1, 2}) {
            const auto & call = output.at(index);
            ROUTING_CHECK(call.at("type") == "function_call");
            ROUTING_CHECK(call.at("status") == "completed");
            ROUTING_CHECK(call.at("name") == (index == 1 ? "ls" : "read"));
            ROUTING_CHECK(json::parse(call.at("arguments").get<std::string>()) ==
                          json({{"path", index == 1 ? "." : "README.md"}}));
        }
        ROUTING_CHECK(output.at(1).at("call_id") != output.at(2).at("call_id"));
    }
}

TEST_CASE(ModelRoutingFixture, test_tool_choice_none_re_asks_once_for_a_tool_free_reply) {
    const char * calls =
        "Listing.\n<tool_call>\n<function=ls>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=read>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>";
    json request = chat();
    request["tool_choice"] = "none";
    request["tools"] = json::parse(R"([
        {"type": "function", "function": {"name": "ls",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "read",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
    ])");
    // Test both a successful retry and one that still calls tools.
    for (int32_t re_ask_token : {3, 0}) {
        RunningModels models(false, false, false, 0, false, 0, calls);
        {
            std::lock_guard<std::mutex> lock(models.first.engine.mu);
            models.first.engine.subsequent_first_token = re_ask_token;
        }
        models.first.engine.finish();
        const auto body = response_body(models.post(request).read());
        const auto & choice = body.at("choices").at(0);
        // Either way no tool call reaches the client: a retry that still
        // calls tools goes out as its text alone.
        const std::string content = choice.at("message").at("content");
        ROUTING_CHECK(re_ask_token == 3 ? content == "y" : content.rfind("Listing.", 0) == 0);
        ROUTING_CHECK(!choice.at("message").contains("tool_calls"));
        ROUTING_CHECK(choice.at("finish_reason") == "stop");
        std::lock_guard<std::mutex> lock(models.first.engine.mu);
        ROUTING_CHECK(models.first.engine.admissions == 2);
    }
}

TEST_CASE(ModelRoutingFixture, test_shutdown_drains_both_models_and_incomplete_upload) {
    RunningModels models;
    auto a = models.post(chat("qwen"));
    models.first.engine.wait_admissions(1);
    auto extra = models.post(chat("auto"));
    models.first.engine.wait_admissions(2);
    auto b = models.post(chat("ds4"));
    auto incomplete = models.connect_client();
    incomplete.send("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n{");
    models.first.engine.wait_admissions(1);
    models.second.engine.wait_admissions(1);
    models.listener->request_stop();
    models.runner.join();
    ROUTING_CHECK(models.result == 0);
    ROUTING_CHECK(models.first.engine.retirements == 2);
    ROUTING_CHECK(models.second.engine.retirements == 1);
}

TEST_CASE(ModelRoutingFixture, test_hybrid_admission_uses_single_capacity_and_independent_workers) {
    RunningModels models(true);
    const auto props = models.get("/props")["models"];
    ROUTING_CHECK(props[0]["capacity"] == 2 && props[0]["execution_mode"] == "batched");
    ROUTING_CHECK(props[1]["capacity"] == 1 && props[1]["execution_mode"] == "single-request");
    auto first = models.post(chat());
    models.first.engine.wait_admissions(1);
    auto third = models.post(chat());
    models.first.engine.wait_admissions(2);
    auto second = models.post(chat("ds4"));
    models.single.wait_calls(1);
    models.wait_load(2, 1);
    response_body(models.post(chat("ds4")).read(), 503);
    models.first.engine.finish();
    ROUTING_CHECK(response_body(first.read())["model"] == "qwen");
    ROUTING_CHECK(response_body(third.read())["model"] == "qwen");
    models.wait_load(0, 1);
    models.single.finish();
    const auto body = response_body(second.read());
    ROUTING_CHECK(body["model"] == "ds4");
    ROUTING_CHECK(body["choices"][0]["message"]["content"] == "s");
    models.wait_load(0, 0);
    ROUTING_CHECK(models.single.prompts[0] == std::vector<int32_t>({1, 3}));
    ROUTING_CHECK(models.single.temperatures[0] == 0.7f);
}

TEST_CASE(ModelRoutingFixture, test_hybrid_disconnect_cancels_single_worker_and_reuses_capacity) {
    RunningModels models(true);
    {
        std::lock_guard<std::mutex> lock(models.first.engine.mu);
        models.first.engine.capacity_busy = true;
    }
    auto client = models.post(chat("ds4", true));
    models.single.wait_calls(1);
    linger reset{1, 0};
    ROUTING_CHECK(setsockopt(client.get(), SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)) == 0);
    client.close();
    models.single.wait_cancellations(1);
    models.wait_load(0, 0);
    models.single.finish();
    const auto stream = models.post(chat("ds4", true)).read();
    ROUTING_CHECK(stream.find("\"model\":\"ds4\"") != std::string::npos);
    ROUTING_CHECK(stream.find("\"content\":\"s\"") != std::string::npos);
    ROUTING_CHECK(stream.find("data: [DONE]") != std::string::npos);
}

TEST_CASE(ModelRoutingFixture, test_hybrid_shutdown_drains_single_worker_before_destroying_contexts) {
    RunningModels models(true);
    auto first = models.post(chat("qwen"));
    models.first.engine.wait_admissions(1);
    auto extra = models.post(chat("auto"));
    models.first.engine.wait_admissions(2);
    auto second = models.post(chat("ds4", true));
    models.single.wait_calls(1);
    models.listener->request_stop();
    models.single.finish();
    models.runner.join();
    ROUTING_CHECK(models.result == 0);
    ROUTING_CHECK(models.single.cancellations == 0);
    const auto stream = second.read();
    ROUTING_CHECK(stream.find("data: [DONE]") != std::string::npos);
    ROUTING_CHECK(stream.find("\"content\":\"s\"") != std::string::npos);
    ROUTING_CHECK(models.first.engine.retirements == 2);
}

// The prior fixtures cover batched/batched and batched/native. These protect
// the pilot's native/native ownership, including the listener's own worker.
TEST_CASE(ModelRoutingFixture, test_two_native_workers_preserve_priority_and_capacity) {
    RunningModels models(true, true);
    const auto props = models.get("/props");
    ROUTING_CHECK(props["routing"] == "primary-first");
    for (const auto & model : props["models"]) {
        ROUTING_CHECK(model["capacity"] == 1);
        ROUTING_CHECK(model["execution_mode"] == "single-request");
    }
    auto first = models.post(chat("qwen"));
    models.first_single.wait_calls(1);
    auto second = models.post(chat("ds4"));
    models.single.wait_calls(1);
    models.wait_load(1, 1);
    response_body(models.post(chat("ds4")).read(), 503);
    models.first_single.finish();
    const auto qwen = response_body(first.read());
    ROUTING_CHECK(qwen["model"] == "qwen");
    ROUTING_CHECK(qwen["choices"][0]["message"]["content"] == "q");
    models.wait_load(0, 1);
    models.single.finish();
    const auto ds4 = response_body(second.read());
    ROUTING_CHECK(ds4["model"] == "ds4");
    ROUTING_CHECK(ds4["choices"][0]["message"]["content"] == "s");
    models.wait_load(0, 0);
    ROUTING_CHECK(models.first_single.prompts[0] == std::vector<int32_t>({1}));
    ROUTING_CHECK(models.single.prompts[0] == std::vector<int32_t>({1, 3}));
    ROUTING_CHECK(response_body(models.post(chat("auto")).read())["model"] == "qwen");
}

TEST_CASE(ModelRoutingFixture, test_two_native_workers_finish_before_shutdown_returns) {
    RunningModels models(true, true);
    auto first = models.post(chat("qwen", true));
    models.first_single.wait_calls(1);
    auto second = models.post(chat("ds4"));
    models.single.wait_calls(1);
    models.listener->request_stop();
    models.first_single.finish();
    models.single.finish();
    models.runner.join();
    ROUTING_CHECK(models.result == 0);
    ROUTING_CHECK(models.first_single.cancellations == 0);
    ROUTING_CHECK(models.single.cancellations == 0);
    const auto stream = first.read();
    ROUTING_CHECK(stream.find("data: [DONE]") != std::string::npos);
    ROUTING_CHECK(stream.find("\"content\":\"q\"") != std::string::npos);
    ROUTING_CHECK(response_body(second.read())["choices"][0]["message"]["content"] == "s");
}

TEST_CASE(ModelRoutingFixture, test_default_native_worker_finishes_active_response_on_shutdown) {
    for (bool stream : {false, true}) {
        RunningModels models(false, true, false);
        auto client = models.post(chat("alias", stream));
        models.first_single.wait_calls(1);
        models.listener->request_stop();
        models.first_single.finish();
        models.runner.join();
        ROUTING_CHECK(models.result == 0);
        ROUTING_CHECK(models.first_single.cancellations == 0);
        const auto response = client.read();
        if (stream) {
            ROUTING_CHECK(response.find("data: [DONE]") != std::string::npos);
            ROUTING_CHECK(response.find("\"content\":\"q\"") != std::string::npos);
        } else {
            ROUTING_CHECK(response_body(response)["choices"][0]["message"]["content"] == "q");
        }
    }
}

// Exercise primary preference, engine KV pressure below slot capacity, and
// listener-owned waiting/cancellation independently of request model names.
TEST_CASE(ModelRoutingFixture, test_model_names_and_auto_fill_primary_then_secondary_and_drain_waiter) {
    RunningModels models(false, false, true, 1);
    auto omitted = chat(); omitted.erase("model");
    auto a = models.post(omitted);
    models.first.engine.wait_admissions(1);
    auto b = models.post(chat("ds4"));
    models.first.engine.wait_admissions(2);
    auto c = models.post(chat("auto"));
    models.second.engine.wait_admissions(1);
    auto d = models.post(chat("qwen"));
    models.second.engine.wait_admissions(2);
    auto waiting = models.post(chat("unrecognized-client-alias"));
    const auto deadline = Clock::now() + 5s;
    while (models.get("/status/json")["waiting"] != 1) {
        ROUTING_CHECK(Clock::now() < deadline);
        std::this_thread::yield();
    }
    response_body(models.post(chat("qwen")).read(), 503);
    models.first.engine.finish();
    ROUTING_CHECK(response_body(a.read())["model"] == "qwen");
    ROUTING_CHECK(response_body(b.read())["model"] == "qwen");
    ROUTING_CHECK(response_body(waiting.read())["model"] == "qwen");
    models.wait_load(0, 2);
    models.second.engine.finish();
    ROUTING_CHECK(response_body(c.read())["model"] == "ds4");
    ROUTING_CHECK(response_body(d.read())["model"] == "ds4");
}

TEST_CASE(ModelRoutingFixture, test_kv_busy_falls_back_before_stream_headers_and_retokenizes) {
    RunningModels models;
    {
        std::lock_guard<std::mutex> lock(models.first.engine.mu);
        models.first.engine.capacity_busy = true;
    }
    models.second.engine.finish();
    ROUTING_CHECK(response_body(models.post(chat("qwen")).read())["model"] == "ds4");
    const auto stream = models.post(chat("auto", true)).read();
    ROUTING_CHECK(stream.find("HTTP/1.1 200 ") == 0);
    ROUTING_CHECK(stream.find("HTTP/1.1", 1) == std::string::npos);
    ROUTING_CHECK(stream.find("\"model\":\"qwen\"") == std::string::npos);
    ROUTING_CHECK(stream.find("\"model\":\"ds4\"") != std::string::npos);
    ROUTING_CHECK(stream.find("data: [DONE]") != std::string::npos);
    models.wait_load(0, 0);
    ROUTING_CHECK(models.second.engine.prompts[0] == std::vector<int32_t>({1, 3}));
    ROUTING_CHECK(models.second.engine.temperatures[0] == 0.7f);
}

TEST_CASE(ModelRoutingFixture, test_permanent_capacity_falls_back_or_rejects_without_waiting) {
    RunningModels models;
    {
        std::lock_guard<std::mutex> lock(models.first.engine.mu);
        models.first.engine.prompt_capacity = 0;
    }
    models.second.engine.finish();
    ROUTING_CHECK(response_body(models.post(chat("auto")).read())["model"] == "ds4");
    models.wait_load(0, 0);
    {
        std::lock_guard<std::mutex> lock(models.second.engine.mu);
        models.second.engine.prompt_capacity = 0;
    }
    response_body(models.post(chat("auto")).read(), 400);
    ROUTING_CHECK(models.get("/status/json")["waiting"] == 0);
    auto oversized = chat("auto");
    oversized["messages"][0]["content"] = std::string(100, 'x');
    response_body(models.post(oversized).read(), 400);
    ROUTING_CHECK(models.get("/status/json")["waiting"] == 0);
}

TEST_CASE(ModelRoutingFixture, test_busy_engines_retry_without_retirement_notification) {
    RunningModels models(false, false, true, 1);
    {
        std::scoped_lock lock(models.first.engine.mu, models.second.engine.mu);
        models.first.engine.capacity_busy = true;
        models.second.engine.capacity_busy = true;
    }
    auto waiting = models.post(chat("auto"));
    const auto deadline = Clock::now() + 5s;
    while (models.get("/status/json")["waiting"] != 1) {
        ROUTING_CHECK(Clock::now() < deadline);
        std::this_thread::yield();
    }
    {
        std::lock_guard<std::mutex> lock(models.second.engine.mu);
        models.second.engine.capacity_busy = false;
    }
    models.second.engine.wait_admissions(1);
    ROUTING_CHECK(models.get("/status/json")["waiting"] == 0);
    models.second.engine.finish();
    ROUTING_CHECK(response_body(waiting.read())["model"] == "ds4");
}

TEST_CASE(ModelRoutingFixture, test_waiting_disconnect_and_shutdown_release_requests) {
    RunningModels models(true, true, true, 1);
    auto a = models.post(chat("auto"));
    models.first_single.wait_calls(1);
    auto b = models.post(chat("auto"));
    models.single.wait_calls(1);
    auto waiting = models.post(chat("auto"));
    auto wait_count = [&](int count) {
        const auto deadline = Clock::now() + 5s;
        while (models.get("/status/json")["waiting"] != count) {
            ROUTING_CHECK(Clock::now() < deadline);
            std::this_thread::yield();
        }
    };
    wait_count(1);
    linger reset{1, 0};
    ROUTING_CHECK(setsockopt(waiting.get(), SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)) == 0);
    waiting.close();
    wait_count(0);
    auto replacement = models.post(chat("auto"));
    wait_count(1);
    models.listener->request_stop();
    models.first_single.finish();
    models.single.finish();
    models.runner.join();
    ROUTING_CHECK(models.result == 0);
    response_body(replacement.read(), 503);
}

// Busy probes must not wake each other into an unbounded admission loop.
// Existing retry coverage has only one waiter, so it cannot expose that loop.
TEST_CASE(ModelRoutingFixture, test_busy_waiters_do_not_trigger_each_others_retries) {
    RunningModels models(false, false, true, 2);
    {
        std::scoped_lock lock(models.first.engine.mu, models.second.engine.mu);
        models.first.engine.capacity_busy = true;
        models.second.engine.capacity_busy = true;
    }
    auto a = models.post(chat());
    auto b = models.post(chat());
    {
        std::unique_lock<std::mutex> lock(models.first.engine.mu);
        // Over one 250 ms retry interval, two clients should make only a
        // handful of attempts. Allow ample scheduling/spurious-wakeup slack.
        ROUTING_CHECK(!models.first.engine.cv.wait_for(lock, 250ms, [&] {
            return models.first.engine.attempts >= 32;
        }));
    }
    models.listener->request_stop();
    models.runner.join();
    response_body(a.read(), 503);
    response_body(b.read(), 503);
}

// The routed test covers this error only with admission feedback enabled.
TEST_CASE(ModelRoutingFixture, test_single_model_permanent_capacity_is_client_error) {
    RunningModels models(false, false, false);
    {
        std::lock_guard<std::mutex> lock(models.first.engine.mu);
        models.first.engine.prompt_capacity = 0;
    }
    for (bool stream : {false, true}) {
        response_body(models.post(chat("qwen", stream)).read(), 400);
    }
}

// Disabled balancing must not route or let a client alias change identity.
TEST_CASE(ModelRoutingFixture, test_single_model_run_does_not_enable_balancing) {
    RunningModels models(false, false, false);
    ROUTING_CHECK(!models.get("/props").contains("routing"));
    ROUTING_CHECK(models.get("/v1/models")["data"].size() == 1);
    models.first.engine.finish();
    auto request = chat(); request.erase("model");
    ROUTING_CHECK(response_body(models.post(request).read())["model"] == "qwen");
    ROUTING_CHECK(response_body(models.post(chat("ds4")).read())["model"] == "qwen");
}

// Protect priority reversal and removal of secondary-name pinning. The old
// suite only selected the first registered model when both had capacity.
TEST_CASE(ModelRoutingFixture, test_reversed_priority_ignores_generation_model_names) {
    RunningModels models(false, false, true, 0, true);
    models.first.engine.finish();
    models.second.engine.finish();
    for (const char * name : {"qwen", "ds4", "auto", "", "client-alias"}) {
        ROUTING_CHECK(response_body(models.post(chat(name)).read())["model"] == "ds4");
    }
    ROUTING_CHECK(models.first.engine.admissions == 0);
    ROUTING_CHECK(response_body(models.post(chat("qwen"), "/v1/messages/count_tokens").read())["input_tokens"] == 1);
    {
        std::lock_guard<std::mutex> lock(models.second.engine.mu);
        models.second.engine.capacity_busy = true;
    }
    ROUTING_CHECK(response_body(models.post(chat("ds4")).read())["model"] == "qwen");
}

// These tests exercise live HTTP ownership during decode growth. Earlier
// routing tests stop at admission; they cannot expose lost suspended streams.
TEST_CASE(ModelRoutingFixture, test_decode_pressure_preserves_stream_and_routes_new_work) {
    // Exercise startup auto resolution through the actual HTTP scheduler,
    // then verify the resulting capacity is sufficient to preserve a stream.
    if (luce::common::available_kv_offload_memory().value_or(0) < 512) {
        throw CppUnitTestFramework::TestSkippedException("automatic RAM sizing unavailable");
    }
    RunningModels models(false, false, true, 1, false, luce::common::kAutoKvOffloadBytes);
    auto a = models.post(chat("qwen", true));
    models.first.engine.wait_admissions(1);
    auto b = models.post(chat("qwen", true));
    models.first.engine.wait_admissions(2);
    models.first.engine.start_decode_pressure();
    models.first.engine.wait_suspension();
    const auto status = models.get("/status/json")["models"][0];
    ROUTING_CHECK(status["in_flight"] == 2);
    ROUTING_CHECK(status["status"]["parked_requests"] == 1);
    ROUTING_CHECK(status["status"]["offloaded_kv_bytes"] == 64);
    ROUTING_CHECK(models.get("/props")["models"][0]["props"]["runtime"]["continuous_batching"]["decode_kv_offload_bytes"] == 64);
    models.second.engine.finish();
    ROUTING_CHECK(response_body(models.post(chat("qwen")).read())["model"] == "ds4");
    models.first.engine.finish();
    for (Socket * client : {&a, &b}) {
        const auto response = client->read();
        ROUTING_CHECK(response.find("HTTP/1.1 200 ") == 0);
        ROUTING_CHECK(response.find("HTTP/1.1", 1) == std::string::npos);
        ROUTING_CHECK(response.find("data: [DONE]") != std::string::npos);
        std::string content;
        size_t start = 0;
        while ((start = response.find("data: {", start)) != std::string::npos) {
            start += 6;
            const auto end = response.find('\n', start);
            const auto event = json::parse(response.substr(start, end - start));
            if (event.contains("choices") && !event["choices"].empty()) {
                content += event["choices"][0]["delta"].value("content", std::string());
            }
            start = end;
        }
        ROUTING_CHECK(content == "qx"); // pending token neither lost nor replayed
    }
    models.wait_load(0, 0);
    ROUTING_CHECK(models.first.engine.admissions == 2);
    ROUTING_CHECK(models.first.engine.suspensions == 1 && models.first.engine.resumptions == 1);
    ROUTING_CHECK(models.get("/status/json")["models"][0]["status"]["offloaded_kv_bytes"] == 0);
}

TEST_CASE(ModelRoutingFixture, test_suspended_disconnect_and_shutdown_release_all_state) {
    for (bool shutdown : {false, true}) for (size_t budget : {size_t(64), size_t(1)}) {
        RunningModels models(false, false, true, 1, false, budget);
        auto a = models.post(chat());
        models.first.engine.wait_admissions(1);
        auto b = models.post(chat());
        models.first.engine.wait_admissions(2);
        models.first.engine.start_decode_pressure();
        models.first.engine.wait_suspension();
        if (shutdown) {
            models.listener->request_stop();
        } else {
            linger reset{1, 0};
            ROUTING_CHECK(setsockopt(b.get(), SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)) == 0);
            b.close();
        }
        models.first.engine.finish();
        if (shutdown) {
            models.runner.join();
            ROUTING_CHECK(models.result == 0);
        } else {
            ROUTING_CHECK(response_body(a.read())["model"] == "qwen");
            models.wait_load(0, 0);
        }
        ROUTING_CHECK(models.first.engine.retirements == 2);
        ROUTING_CHECK(!models.first.engine.kv_offload_state(0).parked);
        ROUTING_CHECK(!models.first.engine.kv_offload_state(1).parked);
    }
}

// When a checkpoint cannot be taken (RAM budget) or cannot be restored
// (copy failure), the request must still survive: it parks without a
// payload and re-prefills its retained history once capacity returns.
TEST_CASE(ModelRoutingFixture, test_evict_for_recompute_preserves_request) {
    for (bool restore_error : {false, true}) {
        RunningModels models(false, false, true, 1, false, restore_error ? 64 : 1);
        auto a = models.post(chat());
        models.first.engine.wait_admissions(1);
        auto b = models.post(chat());
        models.first.engine.wait_admissions(2);
        {
            std::lock_guard<std::mutex> lock(models.first.engine.mu);
            models.first.engine.fail_restore = restore_error;
            // Both requests decode before B is evicted. Its response timings
            // must retain this interval across completion of the re-prefill.
            models.first.engine.first_decode_delay = 100ms;
        }
        models.first.engine.start_decode_pressure(false);
        ROUTING_CHECK(response_body(a.read())["model"] == "qwen");
        const auto resumed = response_body(b.read());
        ROUTING_CHECK(resumed["model"] == "qwen");
        ROUTING_CHECK(resumed["usage"]["timings"]["decode_ms"].get<double>() >= 100.0);
        models.wait_load(0, 0);
        ROUTING_CHECK(models.first.engine.evictions == 1);
        ROUTING_CHECK(models.first.engine.retirements == 2);
        ROUTING_CHECK(models.first.engine.kv_offload_state(1).bytes == 0);
    }
}

// A suspended request need not wait for a full drain when the engine can
// prove its resume reservation fits the free pool with growth headroom.
TEST_CASE(ModelRoutingFixture, test_suspension_resumes_before_drain_when_feasible) {
    RunningModels models(false, false, true, 1, false, 64);
    auto a = models.post(chat("qwen", true));
    models.first.engine.wait_admissions(1);
    auto b = models.post(chat("qwen", true));
    models.first.engine.wait_admissions(2);
    {
        // A cannot finish between the suspension and the next pass's resume
        // check: its decode emits non-EOS tokens, and feasibility is armed
        // before pressure so the restore cannot wait for a drain.
        std::lock_guard<std::mutex> lock(models.first.engine.mu);
        models.first.engine.non_eos[0] = true;
        models.first.engine.feasible_restore = true;
    }
    models.first.engine.start_decode_pressure(false);
    models.first.engine.wait_resumptions(1);
    {
        std::lock_guard<std::mutex> lock(models.first.engine.mu);
        ROUTING_CHECK(models.first.engine.resumed_with_resident);
        models.first.engine.non_eos[0] = false;
        models.first.engine.decode_pressure = false;
    }
    models.first.engine.finish();
    for (Socket * client : {&a, &b}) {
        const auto response = client->read();
        ROUTING_CHECK(response.find("HTTP/1.1 200 ") == 0);
        ROUTING_CHECK(response.find("data: [DONE]") != std::string::npos);
    }
    models.wait_load(0, 0);
    ROUTING_CHECK(models.first.engine.suspensions >= 1);
    ROUTING_CHECK(models.first.engine.retirements == 2);
}

// Disabling RAM recovery must not disable preflight: speculation can still
// shrink to one token, and an impossible AR row must not poison the cohort.
TEST_CASE(ModelRoutingFixture, test_disabled_offload_still_preflights_decode) {
    for (bool speculation_only : {true, false}) {
        RunningModels models(false, false, true, 1, false, 0);
        auto a = models.post(chat());
        models.first.engine.wait_admissions(1);
        auto b = models.post(chat());
        models.first.engine.wait_admissions(2);
        {
            std::lock_guard<std::mutex> lock(models.first.engine.mu);
            models.first.engine.speculative_pressure = speculation_only;
            models.first.engine.decode_pressure = !speculation_only;
            models.first.engine.release = true;
        }
        ROUTING_CHECK(response_body(a.read())["model"] == "qwen");
        const auto result = response_body(b.read(), speculation_only ? 200 : 500);
        if (speculation_only) {
            ROUTING_CHECK(result["model"] == "qwen");
            ROUTING_CHECK(models.first.engine.speculative_retries > 0);
        } else {
            ROUTING_CHECK(result["error"]["code"] == "decode_failed");
        }
        models.wait_load(0, 0);
        ROUTING_CHECK(models.first.engine.suspensions == 0);
        ROUTING_CHECK(models.first.engine.evictions == 0);
        ROUTING_CHECK(models.first.engine.retirements == 2);
    }
}

// A feasibility hint is not a reservation. If restore cannot obtain capacity,
// the resident must still decode and eventually release its allocation.
TEST_CASE(ModelRoutingFixture, test_deferred_restore_keeps_resident_progressing) {
    for (size_t budget : {size_t(64), size_t(1)}) {
        RunningModels models(false, false, true, 1, false, budget);
        auto request = chat();
        auto a = models.post(request);
        models.first.engine.wait_admissions(1);
        auto b = models.post(request);
        models.first.engine.wait_admissions(2);
        {
            std::lock_guard<std::mutex> lock(models.first.engine.mu);
            models.first.engine.non_eos[0] = true;
            models.first.engine.feasible_restore = true;
            models.first.engine.defer_restore_while_resident = true;
        }
        models.first.engine.start_decode_pressure(false);
        const auto resident = response_body(a.read());
        ROUTING_CHECK(resident["usage"]["completion_tokens"] == 4);
        ROUTING_CHECK(response_body(b.read())["model"] == "qwen");
        models.wait_load(0, 0);
        ROUTING_CHECK(models.first.engine.restore_attempts > 1);
        ROUTING_CHECK(models.first.engine.resumptions == 1);
        ROUTING_CHECK(models.first.engine.retirements == 2);
    }
}

// Termination is now reserved for requests whose context cannot fit the
// pool even alone — exercised here by refusing eviction as well.
TEST_CASE(ModelRoutingFixture, test_offload_budget_and_restore_errors_fail_one_request_cleanly) {
    for (bool restore_error : {false, true}) for (bool stream : {false, true}) {
        RunningModels models(false, false, true, 1, false, restore_error ? 64 : 1);
        auto a = models.post(chat());
        models.first.engine.wait_admissions(1);
        auto b = models.post(chat("qwen", stream));
        models.first.engine.wait_admissions(2);
        {
            std::lock_guard<std::mutex> lock(models.first.engine.mu);
            models.first.engine.fail_evict = true;
            models.first.engine.fail_restore = restore_error;
        }
        models.first.engine.start_decode_pressure(false);
        ROUTING_CHECK(response_body(a.read())["model"] == "qwen");
        const auto response = b.read();
        json failure;
        if (stream) {
            ROUTING_CHECK(response.find("HTTP/1.1 200 ") == 0);
            ROUTING_CHECK(response.find("HTTP/1.1", 1) == std::string::npos);
            ROUTING_CHECK(response.find("data: [DONE]") != std::string::npos);
            size_t start = 0;
            int errors = 0;
            while ((start = response.find("data: {", start)) != std::string::npos) {
                start += 6;
                const auto end = response.find('\n', start);
                const auto event = json::parse(response.substr(start, end - start));
                if (event.contains("error")) { failure = event["error"]; ++errors; }
                for (const auto & choice : event.value("choices", json::array())) {
                    ROUTING_CHECK(choice.value("finish_reason", json()).is_null());
                }
                start = end;
            }
            ROUTING_CHECK(errors == 1);
        } else {
            failure = response_body(response, 500)["error"];
        }
        ROUTING_CHECK(failure["code"] == "decode_failed");
        ROUTING_CHECK(failure["message"].get<std::string>().find("evict failure") != std::string::npos);
        models.wait_load(0, 0);
        ROUTING_CHECK(models.first.engine.retirements == 2);
        ROUTING_CHECK(models.first.engine.kv_offload_state(1).bytes == 0);
    }
}

// --queue-limit: one request past the line is refused at the gate, before it
// is tokenized (the over-long prompt gets 503, not the 400 of the context
// check), in each API's shape, streaming or not. It leaves no trace: the
// line, the engine and the counts are as before, and every request let in is
// served. Model metadata and residency answer throughout.
TEST_CASE(ModelRoutingFixture, test_queue_limit_refuses_past_the_line_before_tokenizing) {
    OneModel model(1);
    auto & engine = model.first.engine;
    auto a = model.post(chat());
    auto b = model.post(chat());
    engine.wait_admissions(2);  // both slots prefill until finish()
    auto queued = model.post(chat());
    json load = model.wait_engine_load(2, 1);
    ROUTING_CHECK(load["slots"] == 2 && load["queue_limit"] == 1);
    ROUTING_CHECK(load["kv_tokens"] == 128 && load["kv_free_tokens"] == 64);

    auto refused = [&](const json & body, const std::string & path) {
        const auto response = model.post(body, path).read();
        ROUTING_CHECK(response.find("\r\nRetry-After: 1\r\n") != std::string::npos);
        return response_body(response, 503);
    };
    for (bool stream : {false, true}) {
        const auto body = refused(chat("qwen", stream), "/v1/chat/completions");
        ROUTING_CHECK(body["error"]["type"] == "server_error");
        ROUTING_CHECK(body["error"]["code"] == "queue_full");
        const auto anthropic = refused(chat("qwen", stream), "/v1/messages");
        ROUTING_CHECK(anthropic["type"] == "error");
        ROUTING_CHECK(anthropic["error"]["type"] == "overloaded_error");
        ROUTING_CHECK(anthropic["request_id"].get<std::string>().rfind("msg", 0) == 0);
        const json responses = {{"model", "qwen"}, {"stream", stream},
                                {"input", "x"}, {"max_output_tokens", 4}};
        ROUTING_CHECK(refused(responses, "/v1/responses")["error"]["code"] == "queue_full");
    }
    auto too_long = chat();
    too_long["messages"][0]["content"] = std::string(100, 'x');
    ROUTING_CHECK(refused(too_long, "/v1/chat/completions")["error"]["code"] == "queue_full");

    ROUTING_CHECK(response_body(
        model.post(chat(), "/v1/messages/count_tokens").read())["input_tokens"] == 1);
    ROUTING_CHECK(model.get("/health")["status"] == "ok");
    ROUTING_CHECK(model.get("/v1/models")["data"].size() == 1);
    model.get("/v1/residency");
    load = model.get("/props")["load"];
    ROUTING_CHECK(load["slots_busy"] == 2 && load["waiting"] == 1);

    engine.finish();
    for (Socket * client : {&a, &b, &queued}) {
        ROUTING_CHECK(response_body(client->read())["model"] == "qwen");
    }
    load = model.wait_engine_load(0, 0);
    ROUTING_CHECK(load["kv_free_tokens"] == 128);
    ROUTING_CHECK(engine.admissions == 3 && engine.retirements == 3);
}

// A request with tool checks waits in one place, from the gate into its
// passes: it counts once against the limit, like any other request.
TEST_CASE(ModelRoutingFixture, test_queue_limit_counts_a_tool_checked_request_once) {
    OneModel model(1);
    auto & engine = model.first.engine;
    json checked = chat();
    checked["tools"] = json::parse(R"([{"type": "function", "function": {"name": "ls",
        "parameters": {"type": "object", "properties": {}}}}])");
    auto a = model.post(chat());
    auto b = model.post(chat());
    engine.wait_admissions(2);
    auto queued = model.post(checked);
    model.wait_engine_load(2, 1);
    response_body(model.post(checked).read(), 503);
    ROUTING_CHECK(model.get("/props")["load"]["waiting"] == 1);
    engine.finish();
    for (Socket * client : {&a, &b, &queued}) {
        ROUTING_CHECK(response_body(client->read())["model"] == "qwen");
    }
    model.wait_engine_load(0, 0);
}

// A refusal leaves the line in order: the request the engine deferred for KV
// keeps the head and takes the next slot before the one queued behind it.
TEST_CASE(ModelRoutingFixture, test_queue_limit_keeps_the_order_of_the_line) {
    OneModel model(1);
    auto & engine = model.first.engine;
    auto a = model.post(chat_saying("x"));
    engine.wait_admissions(1);
    {
        std::lock_guard<std::mutex> lock(engine.mu);
        engine.capacity_busy = true;  // the free slot has no KV for the next request
    }
    auto c = model.post(chat_saying("y"));
    {
        std::unique_lock<std::mutex> lock(engine.mu);
        ROUTING_CHECK(engine.cv.wait_for(lock, 5s, [&] { return engine.attempts >= 2; }));
    }
    // Two wait under a limit of one: c found a slot free and was let in, and
    // waits there for KV. The engine holds slots + limit.
    auto d = model.post(chat_saying("s"));
    model.wait_engine_load(1, 2);
    response_body(model.post(chat_saying("q")).read(), 503);
    {
        std::lock_guard<std::mutex> lock(engine.mu);
        engine.capacity_busy = false;
    }
    engine.wait_admissions(2);
    engine.finish();
    for (Socket * client : {&a, &c, &d}) {
        ROUTING_CHECK(response_body(client->read())["model"] == "qwen");
    }
    ROUTING_CHECK(engine.prompts == std::vector<std::vector<int32_t>>({{1}, {3}, {4}}));
    model.wait_engine_load(0, 0);
}

// The single-request worker is one slot whose cache is the whole context,
// taken while a request runs; the limit counts the queue behind it.
TEST_CASE(ModelRoutingFixture, test_single_request_worker_reports_one_slot_and_limits_its_queue) {
    OneModel model(1, true);
    auto & backend = model.first_single;
    json load = model.get("/props")["load"];
    ROUTING_CHECK(load["slots"] == 1 && load["slots_busy"] == 0 && load["waiting"] == 0);
    ROUTING_CHECK(load["kv_tokens"] == 64 && load["kv_free_tokens"] == 64);
    auto running = model.post(chat());
    backend.wait_calls(1);
    auto queued = model.post(chat("qwen", true));
    load = model.wait_engine_load(1, 1);
    ROUTING_CHECK(load["kv_free_tokens"] == 0);
    response_body(model.post(chat("qwen", true)).read(), 503);
    backend.finish();
    ROUTING_CHECK(response_body(running.read())["model"] == "qwen");
    ROUTING_CHECK(queued.read().find("data: [DONE]") != std::string::npos);
    load = model.wait_engine_load(0, 0);
    ROUTING_CHECK(load["kv_free_tokens"] == 64);
    ROUTING_CHECK(backend.calls == 2);
}

// Without --queue-limit nothing is refused: requests past the slots wait,
// and /props counts them.
TEST_CASE(ModelRoutingFixture, test_no_queue_limit_by_default) {
    OneModel model(-1);
    auto & engine = model.first.engine;
    std::vector<Socket> clients;
    for (int i = 0; i < 5; ++i) clients.push_back(model.post(chat("qwen", i % 2 == 1)));
    engine.wait_admissions(2);
    ROUTING_CHECK(model.wait_engine_load(2, 3)["queue_limit"].is_null());
    engine.finish();
    for (auto & client : clients) ROUTING_CHECK(client.read().rfind("HTTP/1.1 200 ", 0) == 0);
    model.wait_engine_load(0, 0);
    ROUTING_CHECK(engine.admissions == 5);
}

// /props reads the load without the scheduler: it answers while a step runs.
TEST_CASE(ModelRoutingFixture, test_load_answers_while_a_step_runs) {
    OneModel model(-1);
    auto & engine = model.first.engine;
    auto a = model.post(chat());
    engine.wait_admissions(1);
    {
        std::unique_lock<std::mutex> lock(engine.mu);
        engine.block_step = true;
        ROUTING_CHECK(engine.cv.wait_for(lock, 5s, [&] { return engine.inside_block; }));
    }
    const json load = model.get("/props")["load"];
    ROUTING_CHECK(load["slots_busy"] == 1 && load["kv_free_tokens"] == 96);
    engine.finish();
    ROUTING_CHECK(response_body(a.read())["model"] == "qwen");
}

// When PFlash preparation on the first routed model still overflows a client-sized
// reply cap, it reports RoutingAdmission::unfit (without committing SSE bytes) so
// automatic routing falls through to a peer model with enough context.
TEST_CASE(ModelRoutingFixture, test_routed_post_pflash_overflow_falls_through_to_next_model) {
    RunningModels models(/*single_peer=*/false, /*single_listener=*/true,
                         /*load_balancing=*/true, /*queue_limit=*/0,
                         /*reverse_priority=*/false, /*offload_bytes=*/0,
                         /*first_output=*/"q", /*model_queue_limit=*/-1,
                         /*first_max_ctx=*/48, /*first_pflash=*/true);
    models.second.engine.finish();

    for (bool stream : {false, true}) {
        const json body = {
            {"model", "auto"},
            {"messages", {{{"role", "user"}, {"content", "xxxxxxxx"}}}},
            {"max_tokens", 24},
            {"stream", stream},
            {"chat_template_kwargs", {{"enable_thinking", false}}},
        };
        const std::string resp = models.post(body).read();
        ROUTING_CHECK(resp.rfind("HTTP/1.1 200 ", 0) == 0);
        if (stream) {
            ROUTING_CHECK(resp.find("\"model\":\"ds4\"") != std::string::npos);
            ROUTING_CHECK(resp.find("data: [DONE]") != std::string::npos);
        } else {
            ROUTING_CHECK(response_body(resp)["model"] == "ds4");
        }
    }
    ROUTING_CHECK(models.first_single.calls == 0);
    ROUTING_CHECK(models.second.engine.admissions == 2);
}

struct ReadLimitsGuard {
    explicit ReadLimitsGuard(HttpReadLimits limits) { g_read_limits = limits; }
    ~ReadLimitsGuard() { g_read_limits = HttpReadLimits{}; }
};

TEST_CASE(ModelRoutingFixture, test_connection_cap_answers_503_above_256_and_serves_the_rest) {
    RunningModels models;
    std::this_thread::sleep_for(150ms);   // the readiness probe's own handler has retired
    std::vector<Socket> held;
    for (int i = 0; i < 256; ++i) held.push_back(models.connect_client());
    auto extra = models.connect_client();
    const auto t0 = Clock::now();
    const auto response = extra.read();
    ROUTING_CHECK(Clock::now() - t0 < 1s);
    ROUTING_CHECK(response.rfind("HTTP/1.1 503 ", 0) == 0);
    ROUTING_CHECK(response.find("Retry-After: 1\r\n") != std::string::npos);
    for (int i : {0, 100, 255}) {   // the 256 admitted connections are still served
        held[i].send("GET /status/json HTTP/1.1\r\nHost: localhost\r\n\r\n");
        ROUTING_CHECK(held[i].read().rfind("HTTP/1.1 200 ", 0) == 0);
    }
}

TEST_CASE(ModelRoutingFixture, test_half_a_header_is_closed_with_408_at_the_deadline) {
    ReadLimitsGuard guard({60000, 300, 60000, 600000});
    RunningModels models;
    auto client = models.connect_client();
    client.send("GET /status/json HTTP/1.1\r\nHost");
    const auto t0 = Clock::now();
    const auto response = client.read();
    ROUTING_CHECK(Clock::now() - t0 < 2s);
    ROUTING_CHECK(response.rfind("HTTP/1.1 408 ", 0) == 0);
}

TEST_CASE(ModelRoutingFixture, test_a_connection_that_never_sends_is_closed_at_the_first_byte_deadline) {
    ReadLimitsGuard guard({300, 60000, 60000, 600000});
    RunningModels models;
    auto client = models.connect_client();
    const auto t0 = Clock::now();
    const auto response = client.read();
    ROUTING_CHECK(Clock::now() - t0 < 2s);
    ROUTING_CHECK(response.rfind("HTTP/1.1 408 ", 0) == 0);
}

TEST_CASE(ModelRoutingFixture, test_a_body_that_stops_mid_way_is_closed_at_the_idle_deadline) {
    ReadLimitsGuard guard({60000, 60000, 300, 600000});
    RunningModels models;
    auto client = models.connect_client();
    client.send("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\nabc");
    const auto t0 = Clock::now();
    const auto response = client.read();
    ROUTING_CHECK(Clock::now() - t0 < 2s);
    ROUTING_CHECK(response.rfind("HTTP/1.1 408 ", 0) == 0);
}

TEST_CASE(ModelRoutingFixture, test_a_trickled_body_is_closed_at_the_total_deadline) {
    ReadLimitsGuard guard({60000, 60000, 400, 600});
    RunningModels models;
    auto client = models.connect_client();
    client.send("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n\r\n");
    const auto t0 = Clock::now();
    // One byte every 100 ms never trips the 400 ms idle limit; the 600 ms total limit must.
    while (Clock::now() - t0 < 1500ms) {
        char byte = 'a';
        if (send(client.get(), &byte, 1, MSG_NOSIGNAL) != 1) break;
        std::this_thread::sleep_for(100ms);
    }
    const auto response = client.read();
    ROUTING_CHECK(Clock::now() - t0 < 1500ms);
    ROUTING_CHECK(response.rfind("HTTP/1.1 408 ", 0) == 0);
}

TEST_CASE(ModelRoutingFixture, test_status_subscriber_33_gets_503_and_the_first_32_stay_open) {
    RunningModels models(false, false, false);   // /status/events is a single-model endpoint
    std::vector<Socket> subscribers;
    for (int i = 0; i < 32; ++i) {
        subscribers.push_back(models.connect_client());
        subscribers.back().send("GET /status/events HTTP/1.1\r\nHost: localhost\r\n\r\n");
        pollfd pfd{subscribers.back().get(), POLLIN, 0};   // headers + initial event: registered
        ROUTING_CHECK(poll(&pfd, 1, 2000) == 1);
    }
    std::this_thread::sleep_for(200ms);   // the handlers register right after their first event
    auto extra = models.connect_client();
    extra.send("GET /status/events HTTP/1.1\r\nHost: localhost\r\n\r\n");
    const auto response = extra.read();
    ROUTING_CHECK(response.rfind("HTTP/1.1 503 ", 0) == 0);
    char byte;
    ROUTING_CHECK(recv(subscribers[0].get(), &byte, 1, MSG_PEEK) == 1);   // still open, not closed
}

// A closed status page (a reload) keeps its subscriber slot until a send to it fails: an event, or the second idle
// heartbeat 60 s later. At the cap the closed ones leave before a new subscriber is refused.
TEST_CASE(ModelRoutingFixture, test_a_status_subscriber_is_admitted_when_the_cap_is_held_by_closed_pages) {
    RunningModels models(false, false, false);
    std::vector<Socket> subscribers;
    for (int i = 0; i < 32; ++i) {
        subscribers.push_back(models.connect_client());
        subscribers.back().send("GET /status/events HTTP/1.1\r\nHost: localhost\r\n\r\n");
        pollfd pfd{subscribers.back().get(), POLLIN, 0};
        ROUTING_CHECK(poll(&pfd, 1, 2000) == 1);
    }
    std::this_thread::sleep_for(200ms);   // the handlers register right after their first event
    for (int i = 1; i < 32; ++i) subscribers[i].close();   // 31 pages reloaded, one still open
    std::this_thread::sleep_for(100ms);
    auto extra = models.connect_client();
    extra.send("GET /status/events HTTP/1.1\r\nHost: localhost\r\n\r\n");
    pollfd pfd{extra.get(), POLLIN, 0};
    ROUTING_CHECK(poll(&pfd, 1, 2000) == 1);
    char head[12];
    ROUTING_CHECK(recv(extra.get(), head, sizeof head, MSG_WAITALL) == (ssize_t)sizeof head);
    ROUTING_CHECK(std::string(head, sizeof head) == "HTTP/1.1 200");
    char byte;
    ROUTING_CHECK(recv(subscribers[0].get(), &byte, 1, MSG_PEEK) == 1);   // the open page keeps its stream
}

// Shared-block-aware offload victim selection: when the newer slot shares 100%
// of its KV blocks (0 reclaimable tokens) and the older slot holds exclusive
// blocks, the scheduler suspends the older slot instead of wasting a RAM copy.
TEST_CASE(ModelRoutingFixture, test_offload_victim_skips_zero_reclaimable_shared_slot) {
    RunningModels models(false, false, true, 1, false, 64);
    {
        std::lock_guard<std::mutex> lock(models.first.engine.mu);
        models.first.engine.footprint[0] = {128, 128};  // older, exclusive
        models.first.engine.footprint[1] = {128, 0};    // newer, 100% shared
    }
    auto a = models.post(chat("qwen", false));
    models.first.engine.wait_admissions(1);
    auto b = models.post(chat("qwen", false));
    models.first.engine.wait_admissions(2);
    models.first.engine.start_decode_pressure(false);
    ROUTING_CHECK(response_body(a.read())["model"] == "qwen");
    ROUTING_CHECK(response_body(b.read())["model"] == "qwen");
    models.wait_load(0, 0);
    ROUTING_CHECK(models.first.engine.suspensions == 1);
    ROUTING_CHECK(models.first.engine.last_suspended_slot == 0);
}

// Clean mixed-step failure isolation: when a mixed prefill+decode step fails
// with state_clean=true, the scheduler sheds prefills and retries decode-only,
// keeping the live decoder healthy and failing only the unservable prefill.
TEST_CASE(ModelRoutingFixture, test_clean_mixed_step_failure_sheds_prefill_preserves_decoder) {
    OneModel model(-1, false, 60);
    auto & engine = model.first.engine;
    {
        std::lock_guard<std::mutex> lock(engine.mu);
        engine.release = true;
        engine.non_eos[0] = true;
        engine.decode_step_delay = 10ms;
        engine.speculation_without_prefill_overflows = true;
    }
    json decode_req = chat("qwen", false);
    decode_req["max_tokens"] = 60;
    auto decoder = model.post(decode_req);
    engine.wait_admissions(1);
    // Let slot 0 transition into decode before admitting the failing prefill.
    {
        std::unique_lock<std::mutex> lock(engine.mu);
        ROUTING_CHECK(engine.cv.wait_for(lock, 5s, [&] { return engine.decode_steps[0] >= 1; }));
        engine.fail_mixed_clean = true;
    }
    auto prefiller = model.post(chat("qwen", false));
    // Wait until the prefill has been cleanly shed 3 times and retired.
    const auto prefill_resp = response_body(prefiller.read(), 500);
    ROUTING_CHECK(prefill_resp["error"]["code"] == "prefill_failed");
    {
        std::lock_guard<std::mutex> lock(engine.mu);
        ROUTING_CHECK(engine.mixed_clean_failures >= 3);
        engine.non_eos[0] = false;
        engine.decode_step_delay = 0ms;
    }
    const auto decode_resp = response_body(decoder.read(), 200);
    ROUTING_CHECK(decode_resp["model"] == "qwen");
    model.wait_engine_load(0, 0);
}

// Bounded short-prompt backfill: while a large prompt is deferred for KV
// capacity, a strictly shorter prompt that fits the free pool backfills into
// the open slot instead of being head-of-line blocked.
TEST_CASE(ModelRoutingFixture, test_deferred_short_prompt_backfills_behind_large_prompt) {
    OneModel model(-1);
    auto & engine = model.first.engine;
    auto a = model.post(chat_saying("x"));
    engine.wait_admissions(1);
    {
        std::lock_guard<std::mutex> lock(engine.mu);
        engine.max_admit_tokens_now = 4;
    }
    // Large prompt (16 tokens) gets deferred on KV capacity.
    auto large = model.post(chat_saying("yyyyyyyyyyyyyyyy"));
    {
        std::unique_lock<std::mutex> lock(engine.mu);
        ROUTING_CHECK(engine.cv.wait_for(lock, 5s, [&] { return engine.attempts >= 2; }));
    }
    // A short prompt that does not fit is not retried while the large one
    // waits: the equally short one behind it backfills into slot 1.
    {
        std::lock_guard<std::mutex> lock(engine.mu);
        engine.busy_prompt = {3, 3};
    }
    auto busy = model.post(chat_saying("yy"));
    {
        std::unique_lock<std::mutex> lock(engine.mu);
        ROUTING_CHECK(engine.cv.wait_for(lock, 5s, [&] {
            return std::count(engine.attempted_sizes.begin(), engine.attempted_sizes.end(), 2u) > 0;
        }));
    }
    auto small = model.post(chat_saying("ss"));
    engine.wait_admissions(2);
    {
        std::lock_guard<std::mutex> lock(engine.mu);
        ROUTING_CHECK(engine.prompts.size() == 2 &&
                      engine.prompts[1] == std::vector<int32_t>({4, 4}));
        engine.max_admit_tokens_now = 64;
        engine.busy_prompt.clear();
    }
    engine.finish();
    ROUTING_CHECK(response_body(a.read())["model"] == "qwen");
    ROUTING_CHECK(response_body(small.read())["model"] == "qwen");
    ROUTING_CHECK(response_body(large.read())["model"] == "qwen");
    ROUTING_CHECK(response_body(busy.read())["model"] == "qwen");
    model.wait_engine_load(0, 0);
}

// When offload is disabled, decode KV pressure fails the newest decoder instead
// of applying shared-block offload tiers that could terminate an older slot.
TEST_CASE(ModelRoutingFixture, test_offload_disabled_fails_newest_decoder_over_older_exclusive) {
    RunningModels models(false, false, true, 1, false, /*offload_bytes=*/0);
    {
        std::lock_guard<std::mutex> lock(models.first.engine.mu);
        models.first.engine.footprint[0] = {128, 128};  // older, 100% exclusive (tier 0)
        models.first.engine.footprint[1] = {128, 16};   // newer, <25% exclusive (tier 1)
    }
    auto older = models.post(chat("qwen", false));
    models.first.engine.wait_admissions(1);
    auto newer = models.post(chat("qwen", false));
    models.first.engine.wait_admissions(2);
    models.first.engine.start_decode_pressure(false);
    ROUTING_CHECK(response_body(older.read(), 200)["model"] == "qwen");
    ROUTING_CHECK(response_body(newer.read(), 500)["error"]["code"] == "decode_failed");
    models.wait_load(0, 0);
}

// A busy backfill must return to its original queue position instead of jumping
// ahead of older queued requests that were too long to backfill.
TEST_CASE(ModelRoutingFixture, test_busy_backfill_keeps_queue_order_behind_older_job) {
    OneModel model(-1);
    auto & engine = model.first.engine;
    auto holder = model.post(chat_saying("x"));
    engine.wait_admissions(1);
    {
        std::lock_guard<std::mutex> lock(engine.mu);
        engine.max_admit_tokens_now = 4;
    }
    // Large prompt (16 tokens) becomes deferred; backfill limit is <= 8 (capped by max_admit_tokens_now=4).
    auto large = model.post(chat_saying("yyyyyyyyyyyyyyyy"));
    {
        std::unique_lock<std::mutex> lock(engine.mu);
        ROUTING_CHECK(engine.cv.wait_for(lock, 5s, [&] { return engine.attempts >= 2; }));
        engine.busy_prompt = {3, 3};
    }
    // Enqueue an older mid-size prompt (10 tokens, > backfill limit) and wait
    // until it is queued before posting the short prompt (2 tokens) that
    // attempts backfill and returns busy.
    auto mid = model.post(chat_saying("ssssssssss"));
    model.wait_engine_load(1, 2);
    auto busy_short = model.post(chat_saying("yy"));
    {
        std::unique_lock<std::mutex> lock(engine.mu);
        ROUTING_CHECK(engine.cv.wait_for(lock, 5s, [&] {
            return std::count(engine.attempted_sizes.begin(), engine.attempted_sizes.end(), 2u) > 0;
        }));
        engine.max_admit_tokens_now = 64;
        engine.busy_prompt.clear();
    }
    engine.finish();
    ROUTING_CHECK(response_body(holder.read())["model"] == "qwen");
    ROUTING_CHECK(response_body(large.read())["model"] == "qwen");
    ROUTING_CHECK(response_body(mid.read())["model"] == "qwen");
    ROUTING_CHECK(response_body(busy_short.read())["model"] == "qwen");
    model.wait_engine_load(0, 0);
    // Admission order after `holder` (1) and `large` (16): `mid` (10) MUST precede `busy_short` (2).
    std::lock_guard<std::mutex> lock(engine.mu);
    ROUTING_CHECK(engine.prompts.size() == 4);
    ROUTING_CHECK(engine.prompts[1].size() == 16);
    ROUTING_CHECK(engine.prompts[2].size() == 10);
    ROUTING_CHECK(engine.prompts[3].size() == 2);
}

#undef ROUTING_CHECK
#endif

#pragma once

// Unit tests for server components — no GPU, no model files required.
//
// Tests: SseEmitter, ToolParser, Reasoning, PrefixCache (hash/boundary),
//        UTF-8 utilities.
//
// Build: cmake --build . --target test_server_unit
// Run:   ./test_server_unit

#include "CppUnitTestFramework.hpp"
#include "scoped_env.h"
#include <cstdint>
#include <fstream>

#include "server/admit_timing.h"
#include "server/sse_emitter.h"
#include "server/tool_parser.h"
#include "server/tool_hint.h"
#include "server/tool_checks.h"
#include "server/model_card.h"
#include "server/response_error.h"
#include "common/kv/prefix_cache.h"
#include "server/pin_friendly_prompt.h"
#include "common/kv/disk_prefix_cache.h"
#include "server/utf8_utils.h"
#include "server/api_types.h"
#include "server/http_server.h"
#include "server/swap_group.h"
#include "server/launch_profiles.h"
#include "server/api_adapters.h"
#include "server/image_input.h"
#include "qwen35/qwen35_backend.h"
#include "gemma4/gemma4_internal.h"
#include "inkling2/inkling2_backend.h"
#include "inkling2/inkling2_seq_engine.h"
#include "muse_glimmer/muse_glimmer_backend.h"
#include "gemma4/gemma4_backend.h"
#include "qwen4exp/qwen4exp_backend.h"
#include "qwen4exp/qwen4exp_batch_engine.h"
#include "qwen4exp/qwen4exp_graph.h"
#include "nemochonk/nemochonk_backend.h"
#include "nemochonk/nemochonk_batch_engine.h"
#include "common/cuda_graph_overrides.h"
#include "engine/luce_engine.h"
#include "server/chat_template.h"
#include "common/batching/batch_engine.h"
#include "common/sampler.h"
#include "common/backend_precision.h"
#include "common/moe_spec_budget.h"
#include "common/feature_gate.h"
#include "common/backend_ipc.h"
#include "common/pflash_drafter_ipc.h"
#include "common/moe_hybrid_ffn_eval.h"
#include "common/moe_overlap.h"
#include "common/moe_hybrid_placement.h"
#include "placement/pflash_placement.h"
#include "common/io_utils.h"
#include "placement/placement_config.h"
#include "common/layer_split_backend.h"
#include "common/layer_split_kvflash.h"
#include "common/layer_split_utils.h"
#include "common/kvflash_pager.h"
#include "placement/device_select.h"
#include "placement/draft_residency.h"
#include "common/gguf_bounds.h"
#include "common/sha256.h"
#include "common/gguf_inspect.h"
#include "qwen35/prefill_helpers.h"
#include "qwen35moe/qwen35moe_ffn.h"
#include "ggml-cpu.h"
#include "server/prompt_normalize.h"
#include "pflash/pflash_drafter.h"
#include "qwen3_model.h"
#include "pflash/pflash_compress.h"
#include "pflash/pflash_window.h"
#include "luce.h"
#include "gguf.h"
#include <nlohmann/json.hpp>

#include <filesystem>
#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <unordered_set>
#include <type_traits>
#include <array>
#include <mutex>
#include <thread>
#include <chrono>
#include <tuple>
#include <vector>
#include <limits>
#if !defined(_WIN32)
#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <sys/socket.h>
#else
#include <io.h>
#include <process.h>
#endif

#if defined(_WIN32)
#define luce_setenv(name, value) _putenv_s(name, value)
#define luce_unsetenv(name) _putenv_s(name, "")
#else
#define luce_setenv(name, value) setenv(name, value, 1)
#define luce_unsetenv(name) unsetenv(name)
#endif

using json = nlohmann::json;
using namespace luce::common;
using luce::engine::LuceEngine;
namespace fs = std::filesystem;

inline long long current_pid() {
#if defined(_WIN32)
    return (long long) _getpid();
#else
    return (long long) getpid();
#endif
}

// Fixtures use fixed names. Individual ctest runs execute each case in its
// own process, while check-cpu batches pure-CPU cases sequentially inside
// parallel worker processes; each process writes into a PID-scoped
// directory removed at exit.
inline fs::path test_tmp_path(const char * name) {
    struct ProcessDir {
        long long owner = current_pid();
        fs::path path;
        ProcessDir() {
            std::error_code ec;
            const fs::path root = fs::temp_directory_path(ec);
            if (ec) {
                throw std::runtime_error("failed to resolve temporary directory: " +
                                         ec.message());
            }
            path = root / ("luce-unit-" + std::to_string(owner));
            fs::create_directories(path, ec);
            if (ec) {
                throw std::runtime_error("failed to create " + path.string() + ": " +
                                         ec.message());
            }
        }
        ~ProcessDir() {
            // A forked child that exits normally leaves its parent's files.
            if (current_pid() != owner) return;
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };
    static const ProcessDir dir;
    return dir.path / name;
}

inline void remove_test_path(const fs::path & path) {
    std::error_code ec;
    fs::remove(path, ec);
}

// What a chat codec renders for `messages`, as render_chat_template's
// arguments give them; on a rejected conversation, the codec's error.
inline std::string codec_text(const std::string & codec_name, const std::vector<ChatMessage> & messages,
                              bool add_generation_prompt = true, bool enable_thinking = false,
                              const std::string & tools_json = "", const std::string & reasoning_effort = "") {
    const auto codec = make_chat_codec(codec_name);
    const nlohmann::ordered_json tools = tools_json.empty() ? nlohmann::ordered_json()
                                                            : nlohmann::ordered_json::parse(tools_json);
    ChatCodecInput input;
    input.messages = &messages;
    input.tools = &tools;
    input.add_generation_prompt = add_generation_prompt;
    input.enable_thinking = enable_thinking;
    input.reasoning_effort = reasoning_effort;
    RenderedPrompt prompt;
    std::string error;
    if (!codec->render(input, prompt, error)) return "<codec rejected: " + error + ">";
    return prompt.text();
}

// A chat codec's render of `messages`, with where each message and the tools landed.
inline RenderedPrompt codec_layout(const std::string & codec_name, const std::vector<ChatMessage> & messages,
                                   const std::string & tools_json = "") {
    const auto codec = make_chat_codec(codec_name);
    const nlohmann::ordered_json tools = tools_json.empty() ? nlohmann::ordered_json()
                                                            : nlohmann::ordered_json::parse(tools_json);
    ChatCodecInput input;
    input.messages = &messages;
    input.tools = &tools;
    RenderedPrompt prompt;
    std::string error;
    if (!codec->render(input, prompt, error)) throw std::runtime_error(codec_name + ": " + error);
    return prompt;
}

inline std::string span_text(const RenderedPrompt & prompt, const PromptSpan & span) {
    if (!span.valid()) return "<none>";
    return prompt.text().substr(span.begin, span.end - span.begin);
}

namespace luce::common {

struct SchedulerTestHarness {
    static PrefixCache & prefix_cache(HttpServer & server) {
        return server.prefix_cache_;
    }

    static size_t concurrent_prefix_budget(
            const HttpServer & server, size_t per_checkpoint, int slots) {
        return server.concurrent_prefix_budget(per_checkpoint, slots);
    }

    static int ram_restorable_prefix_tokens(
            HttpServer & server, const std::vector<int32_t> & prompt) {
        return server.ram_restorable_prefix_tokens(prompt);
    }

    static http_detail::PflashRestorablePrefix restorable_prefix_tokens(
            HttpServer & server, const std::vector<int32_t> & prompt,
            const DiskPrefixCachePolicy & disk_policy) {
        return server.restorable_prefix_tokens(prompt, disk_policy);
    }

    static void attach_engine_checkpoints(
            HttpServer & server, BatchEngine & engine) {
        server.engine_checkpoints_.emplace(engine, server.checkpoints_);
    }

    static void enqueue(HttpServer & server, ServerJob * job) {
        server.enqueue(job);
    }

    // Residency (residency.cpp): a client's release request, and the serving
    // thread's dequeues.
    static bool request_release(HttpServer & server, std::vector<int> gpus, std::string & error) {
        HttpServer::ResidencyOp op;
        op.release = true;
        op.gpus = std::move(gpus);
        const bool ok = server.run_residency_op(op);
        error = op.error;
        return ok;
    }
    static bool residency_pending(HttpServer & server) {
        std::lock_guard<std::mutex> lk(server.queue_mu_);
        return server.residency_head_ != nullptr;
    }
    static ServerJob * dequeue(HttpServer & server) { return server.dequeue(); }
    static void cancel_residency(HttpServer & server) { server.cancel_queued_residency_ops(); }
    static void residency_post(HttpServer & server, SocketHandle fd, const std::string & body) {
        server.handle_residency_request(fd, "POST", body);
    }
    static bool residency_release(HttpServer & server, const std::vector<int> & gpus, std::string & error) {
        return server.residency_release(gpus, error);
    }
    static bool ensure_resident(HttpServer & server, std::string & error) {
        return server.ensure_resident(error);
    }
    static ServerJob * try_dequeue(HttpServer & server) { return server.try_dequeue(); }
    static ServerJob * try_dequeue_prefix_aware(
            HttpServer & server, const std::function<int(const ServerJob *)> & score,
            int max_scan, uint32_t max_skips, int min_gain) {
        return server.try_dequeue_prefix_aware(score, max_scan, max_skips, min_gain);
    }
    static void refresh_residency(HttpServer & server) { server.refresh_residency(); }
    static json residency_info(HttpServer & server) {
        std::lock_guard<std::mutex> lk(server.residency_info_mu_);
        return server.residency_info_;
    }

    static void run(HttpServer & server, BatchEngine & engine) {
        server.scheduler_loop(engine);
    }

    static void stop(HttpServer & server) {
        server.stopping_.store(true, std::memory_order_relaxed);
        server.queue_cv_.notify_all();
    }

    static json status_json(const HttpServer & server) {
        return server.status_.to_json();
    }

    static void finalize_inline_snapshot(
            HttpServer & server, const std::vector<int32_t> & prompt,
            PrefixCache::InlineReservation reservation,
            int slot, int requested_cut, int restore_slot = -1,
            bool compressed = false) {
        ParsedRequest req;
        req.prompt_tokens = prompt;
        HttpServer::PreparedPrompt prepared;
        prepared.tokens = prompt;
        prepared.compressed = compressed;
        KvLease cache;
        cache.snap_reservation = std::move(reservation);
        cache.snap = Checkpoint::of_cache_slot(slot);
        cache.snap_cut = requested_cut;
        cache.snap_prepared = true;
        cache.using_restore = restore_slot >= 0;
        cache.restore = Checkpoint::of_cache_slot(restore_slot);
        GenerateResult result;
        result.error.reset();
        server.finalize_generation_cache(
            req, prepared, cache, result,
            /*completion_tokens=*/1,
            /*visible_output_seen=*/true,
            /*client_disconnected=*/false);
    }

    // The disk key of the entry in `slot` (empty when it has none).
    static std::vector<int32_t> slot_tokens(const HttpServer & server, int slot) {
        return server.prefix_cache_.entry(slot).disk_key;
    }

    // Give the entry in `slot` a disk key: its first tokens.size() ids.
    static void set_slot_tokens(HttpServer & server, int slot,
                                const std::vector<int32_t> & tokens) {
        server.prefix_cache_.set_disk_key(slot, (int)tokens.size());
    }

    static DiskPrefixCache & disk_cache(HttpServer & server) {
        return server.disk_cache_;
    }
    static json props(const HttpServer & server) {
        return build_props_body(server.config_, server.prefix_cache_, server.tool_memory_);
    }

    static void flush_sessions(HttpServer & server) {
        server.flush_sessions_to_disk("shutdown");
    }

    static void flush_pins(HttpServer & server) { server.kv_cache_.flush_pins(); }
    static KvCache & kv_cache(HttpServer & server) { return server.kv_cache_; }
    static PrefixPins & pins(HttpServer & server) { return *server.shared_prefix_pins_; }
    static bool unpin(HttpServer & server, const std::string & id) {
        return server.kv_cache_.unpin(id);
    }
    static void load_pins(HttpServer & server) {
        server.kv_cache_.load_pins(size_t(1) << 30, server.config_.max_ctx);
    }

    // What prepare_generation_cache does with a reservation's slot before
    // the new snapshot overwrites it.
    static void clear_for_capture(HttpServer & server,
                                  const PrefixCache::InlineReservation & reservation) {
        server.kv_cache_.clear_for_capture(reservation);
    }

    static void evict_inline_slot(HttpServer & server, int slot) {
        server.kv_cache_.evict(slot, "ram eviction");
        server.backend_.snapshot_free(slot);
    }

    static void publish_memory_report(HttpServer & server) {
        server.publish_memory_report();
    }

    static json memory_json(const HttpServer & server) {
        return server.memory_json();
    }

    static void mark_agent_turn(HttpServer & server, int slot) {
        server.prefix_cache_.mark_agent_turn(slot);
    }

    static bool is_agent_turn(const HttpServer & server, int slot) {
        return server.prefix_cache_.agent_turn(slot);
    }

    // One HTTP request through the serving path: parsing, rendering, the
    // worker started by start_worker(), and the response written to `fd`.
    static bool start_worker(HttpServer & server) { return server.start_worker(); }
    static bool route(HttpServer & server, SocketHandle fd, const std::string & path,
                      const json & body) {
        return route_body(server, fd, path, body.dump());
    }
    static bool route_body(HttpServer & server, SocketHandle fd, const std::string & path,
                           const std::string & body) {
        HttpServer::HttpRequest request;
        request.method = "POST";
        request.path = path;
        request.body = body;
        return server.route_request(fd, request);
    }
    static void handle_client(HttpServer & server, SocketHandle fd) {
        server.handle_client(fd);
    }
    static bool handle_model_request_with_admission(
            HttpServer & server, SocketHandle fd, const std::string & path,
            const json & body, RoutingAdmission & admission) {
        ParsedRequest req;
        bool count_tokens_only = false;
        req.raw_body = body;
        req.output_format = http_detail::request_output_format(body.dump());
        if (!server.parse_endpoint_request(path, req.raw_body, req, count_tokens_only)) {
            return false;
        }
        return server.handle_model_request(fd, req, count_tokens_only, &admission);
    }

    // `own_snapshot_slot` is the inline snapshot the request itself took,
    // `restored_slot` the checkpoint it restored from.
    static bool save_generated_turn(
            HttpServer & server, const std::vector<int32_t> & prompt,
            const std::vector<int32_t> & generated,
            const std::vector<int32_t> & canonical,
            int own_snapshot_slot = -1,
            DiskPrefixCacheMode disk_scope = DiskPrefixCacheMode::Full,
            int restored_slot = -1) {
        KvLease cache;
        cache.disk_policy.mode = disk_scope;
        cache.snap_prepared = own_snapshot_slot >= 0;
        cache.snap = Checkpoint::of_cache_slot(own_snapshot_slot);
        cache.using_restore = restored_slot >= 0;
        cache.restore = Checkpoint::of_cache_slot(restored_slot);
        return server.save_generated_turn(prompt, generated, canonical, cache);
    }

    struct PreparedCache {
        int restore_slot;   // -1 without a restore
        int prefix_len;
        bool snapshot;      // an inline snapshot is planned
        std::vector<int> restore_points;
    };

    // The inline snapshot cut a compressed (PFlash) tool request plans:
    // -1 none.
    static int prepare_cache_snapshot_cut(
            HttpServer & server, const std::vector<int32_t> & prompt,
            const json & tools, int snapshot_cut) {
        ParsedRequest req;
        req.prompt_tokens = prompt;
        req.response_id = "test";
        req.tools = tools;
        HttpServer::PreparedPrompt prepared;
        prepared.tokens = prompt;
        prepared.compressed = true;
        prepared.snapshot_cut = snapshot_cut;
        GenerateRequest generate_request;
        generate_request.prompt = prompt;
        const auto cache = server.prepare_generation_cache(
            req, prepared, generate_request);
        return cache.snap_prepared ? cache.snap_cut : -1;
    }

    static KvLease prepare_image_cache(
            HttpServer & server, const std::vector<int32_t> & prompt,
            ImagePromptHandle images, GenerateRequest & generate_request,
            DiskPrefixCacheMode disk_mode = DiskPrefixCacheMode::Full,
            const json & tools = json::array()) {
        ParsedRequest req;
        req.prompt_tokens = prompt;
        req.response_id = "image-cache-test";
        req.images = std::move(images);
        req.disk_cache_policy.mode = disk_mode;
        req.tools = tools;
        HttpServer::PreparedPrompt prepared;
        prepared.tokens = prompt;
        prepared.images = req.images;
        generate_request.prompt = prompt;
        generate_request.images = req.images;
        return server.prepare_generation_cache(req, prepared, generate_request);
    }

    static void finalize_image_cache(
            HttpServer & server, const std::vector<int32_t> & prompt,
            ImagePromptHandle images, KvLease & cache) {
        ParsedRequest req;
        req.prompt_tokens = prompt;
        req.images = std::move(images);
        HttpServer::PreparedPrompt prepared;
        prepared.tokens = prompt;
        prepared.images = req.images;
        GenerateResult result;
        result.error.reset();
        server.finalize_generation_cache(
            req, prepared, cache, result,
            /*completion_tokens=*/1,
            /*visible_output_seen=*/true,
            /*client_disconnected=*/false);
    }

    static PreparedCache prepare_cache(
            HttpServer & server, const std::vector<int32_t> & prompt,
            bool ends_with_tool_result = false, bool tool_checks_pass = false,
            bool tool_checks_note = false) {
        ParsedRequest req;
        req.prompt_tokens = prompt;
        req.response_id = "test";
        req.ends_with_tool_result = ends_with_tool_result;
        req.tool_checks_pass = tool_checks_pass;
        req.tool_checks_note = tool_checks_note;
        HttpServer::PreparedPrompt prepared;
        prepared.tokens = prompt;
        GenerateRequest generate_request;
        generate_request.prompt = prompt;
        const auto cache = server.prepare_generation_cache(
            req, prepared, generate_request);
        return {cache.using_restore ? cache.restore.cache_slot() : -1, cache.prefix_len,
                cache.snap_prepared, generate_request.restore_points};
    }
};

struct HttpServerTestAccess {
    using PreparedPrompt = HttpServer::PreparedPrompt;
#if !defined(_WIN32)
    static void add_sse_subscriber(HttpServer & server, int fd) {
        std::lock_guard<std::mutex> lk(server.sse_mu_);
        server.sse_fds_.push_back(fd);
    }
    static size_t sse_subscribers(HttpServer & server) {
        std::lock_guard<std::mutex> lk(server.sse_mu_);
        return server.sse_fds_.size();
    }
    static size_t sse_pending(HttpServer & server) {
        std::lock_guard<std::mutex> lk(server.sse_mu_);
        return server.sse_pending_;
    }
    static void handle_client(HttpServer & server, int fd) { server.handle_client(fd); }
    static void process_job(HttpServer & server, ServerJob * job) { server.process_job(job); }
    static RoutingAdmission enqueue_request_and_wait(HttpServer & server, int fd, ParsedRequest req) {
        return server.enqueue_request_and_wait(fd, std::move(req));
    }
    static ServerJob * dequeue(HttpServer & server) { return server.dequeue(); }
    static void broadcast_token(HttpServer & server, const std::string & text) { server.broadcast_token(text); }
#endif
    static std::string apply_pflash_compression(
            HttpServer & server, const ParsedRequest & req) {
        HttpServer::PreparedPrompt prepared;
        return server.apply_pflash_compression(req, prepared);
    }
    static HttpServer::PreparedPrompt prepare_prompt(
            HttpServer & server, const ParsedRequest & req) {
        return server.prepare_prompt(req);
    }
    static HttpServer::GenerationInputs prepare_generation_inputs(
            HttpServer & server, const ParsedRequest & req,
            const HttpServer::PreparedPrompt & prepared) {
        HttpServer::GenerationInputs inputs;
        server.prepare_generation_inputs(req, prepared, inputs);
        return inputs;
    }
    static json pflash_failure_counters(const HttpServer & server) {
        return server.pflash_failure_counters_json();
    }
    static json pflash_unified(const HttpServer & server) {
        return server.pflash_unified_json();
    }
};
}

struct ServerUnitFixture {};

// This file still uses free helper functions outside fixture-member scope, so
// keep a local shim where the README's direct REQUIRE/CHECK macros are not
// available without refactoring those helpers into CommonFixture members.
#define TEST_ASSERT(expr) do { \
    if (!(expr)) { \
        throw std::runtime_error(std::string(__FILE__) + ":" + \
            std::to_string(__LINE__) + ": " + #expr); \
    } \
} while (0)
#define TEST_ASSERT_MSG(expr, msg) do { \
    if (!(expr)) { \
        throw std::runtime_error(std::string(__FILE__) + ":" + \
            std::to_string(__LINE__) + ": " + #expr + " — " + std::string(msg)); \
    } \
} while (0)


// Shared mocks and helper fixtures used across test_server_unit shards.

// ─── Explicit query / required-text span mapping ────────────────────────
// A minimal GPT-2 byte-BPE tokenizer whose vocab reproduces the runtime
// failure shape: " What" and "What" are distinct tokens, so a standalone
// query encoding cannot match a prompt where the question's first character
// merges with the preceding space.

inline std::string test_gpt2_encode(const std::string & text) {
    static const auto fwd = []() {
        std::array<uint32_t, 256> table{};
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool printable =
                (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                (b >= 174 && b <= 255);
            table[b] = printable ? (uint32_t) b : (uint32_t) (256 + n++);
        }
        return table;
    }();
    std::string out;
    for (char ch : text) {
        const uint32_t cp = fwd[(uint8_t) ch];
        if (cp < 0x80) {
            out.push_back((char) cp);
        } else {
            out.push_back((char) (0xC0 | (cp >> 6)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

inline std::string write_pflash_bpe_tokenizer_fixture(
        const std::vector<std::string> & raw_tokens,
        const std::string & byte_cover,
        const std::vector<std::string> & control_tokens =
            {"<|im_start|>", "<|im_end|>"},
        const std::vector<std::string> & user_defined_tokens = {},
        const char * pre = "qwen35",
        const std::vector<std::string> & merges = {}) {
    std::vector<std::string> tokens = control_tokens;
    std::vector<uint32_t> types(tokens.size(), 3);
    tokens.insert(tokens.end(), user_defined_tokens.begin(), user_defined_tokens.end());
    types.resize(tokens.size(), 4);
    const auto add = [&](const std::string & encoded, uint32_t type) {
        if (std::find(tokens.begin(), tokens.end(), encoded) == tokens.end()) {
            tokens.push_back(encoded);
            types.push_back(type);
        }
    };
    for (const auto & raw : raw_tokens) add(test_gpt2_encode(raw), 1);
    for (char ch : byte_cover) add(test_gpt2_encode(std::string(1, ch)), 1);

    std::vector<const char *> token_ptrs;
    for (const auto & token : tokens) token_ptrs.push_back(token.c_str());
    gguf_context * g = gguf_init_empty();
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(),
                     (int32_t) tokens.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_UINT32,
                      types.data(), (int32_t) types.size());
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", pre);
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 0);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 1);
    std::vector<const char *> merge_ptrs;
    for (const auto & merge : merges) merge_ptrs.push_back(merge.c_str());
    if (!merges.empty()) {
        gguf_set_arr_str(g, "tokenizer.ggml.merges", merge_ptrs.data(),
                         (int32_t) merge_ptrs.size());
    }
    // A case may build several (test_tmp_path is per process).
    static int fixture_serial = 0;
    const std::string path = test_tmp_path((
        "luce_test_pflash_bpe_" + std::to_string(++fixture_serial) + ".gguf").c_str()).string();
    gguf_write_to_file(g, path.c_str(), /*only_meta=*/false);
    gguf_free(g);
    return path;
}

inline std::string write_deepseek_marker_tokenizer_fixture() {
    gguf_context * g = gguf_init_empty();
    const char * tokens[] = {
        "x",
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
    };
    const uint32_t token_types[] = {1, 3, 3, 3, 3};
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", tokens,
                     sizeof(tokens) / sizeof(tokens[0]));
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_UINT32,
                      token_types, sizeof(token_types) / sizeof(token_types[0]));
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "qwen35");
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);

    const std::string path = test_tmp_path("luce_test_deepseek_markers.gguf").string();
    gguf_write_to_file(g, path.c_str(), /*only_meta=*/false);
    gguf_free(g);
    return path;
}

inline std::string write_muse_marker_tokenizer_fixture() {
    gguf_context * g = gguf_init_empty();
    const char * tokens[] = {
        "x",
        "<|start|>",
        "<|eot|>",
        "<|eom|>",
    };
    const uint32_t token_types[] = {1, 3, 3, 3};
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", tokens,
                     sizeof(tokens) / sizeof(tokens[0]));
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_UINT32,
                      token_types, sizeof(token_types) / sizeof(token_types[0]));
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "qwen35");
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);

    const std::string path = test_tmp_path("luce_test_muse_markers.gguf").string();
    gguf_write_to_file(g, path.c_str(), /*only_meta=*/false);
    gguf_free(g);
    return path;
}

// `renderer`: a chat codec's name, or "gemma4" / "laguna" / "bailingmoe3" for those built-in renderers.
inline std::string render_with(const std::string & renderer, const std::vector<ChatMessage> & messages,
                               bool add_generation_prompt, bool thinking) {
    if (renderer == "gemma4") return render_chat_template(messages, ChatFormat::GEMMA4, add_generation_prompt, thinking);
    if (renderer == "laguna") return render_chat_template(messages, ChatFormat::LAGUNA, add_generation_prompt, thinking);
    if (renderer == "bailingmoe3") {
        return render_chat_template(messages, ChatFormat::BAILINGMOE3, add_generation_prompt, thinking);
    }
    return codec_text(renderer, messages, add_generation_prompt, thinking);
}

// ─── Helper: create an SseEmitter with minimal config ──────────────────

inline json weather_tools() {
    return json::array({
        {{"type", "function"},
         {"function", {
             {"name", "get_weather"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"location", {{"type", "string"}}},
                     {"command", {{"type", "string"}}}
                 }}
             }}
         }}},
        {{"type", "function"},
         {"function", {
             {"name", "terminal"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"command", {{"type", "string"}}}
                 }}
             }}
         }}}
    });
}

inline json shell_tools() {
    return json::array({
        {
            {"name", "shell"},
            {"description", "Run one read-only shell command in the repository."},
            {"input_schema", {
                {"type", "object"},
                {"properties", {
                    {"command", {
                        {"type", "string"},
                        {"description", "The shell command to run."}
                    }}
                }},
                {"required", json::array({"command"})},
                {"additionalProperties", false}
            }}
        }
    });
}

inline json bash_tools() {
    json tools = shell_tools();
    tools[0]["name"] = "bash";
    return tools;
}

inline json read_tools() {
    return json::array({
        {{"type", "function"},
         {"function", {
             {"name", "read"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"path", {{"type", "string"}}},
                     {"offset", {{"type", "integer"}}},
                     {"limit", {{"type", "integer"}}}
                 }},
                 {"required", json::array({"path"})}
             }}
         }}}
    });
}

inline json qwen_read_probe_tools() {
    return json::array({
        {{"type", "function"},
         {"function", {
             {"name", "read_probe"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"filePath", {{"type", "string"}}},
                     {"limit", {{"type", "integer"}}},
                     {"content", {{"type", "string"}}}
                 }},
                 {"required", json::array({"filePath"})}
             }}
         }}}
    });
}

inline json read_and_bash_tools() {
    json tools = read_tools();
    tools.push_back(bash_tools()[0]);
    return tools;
}

inline json edit_tools() {
    return json::array({
        {{"type", "function"},
         {"function", {
             {"name", "edit"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"edits", {
                         {"type", "array"},
                         {"items", {{"type", "object"}}}
                     }}
                 }},
                 {"required", json::array({"edits"})}
             }}
         }}}
    });
}

inline SseEmitter make_emitter(ApiFormat fmt, json tools = json::array(),
                               bool started_in_thinking = false) {
    return SseEmitter(fmt, "test_id_001", "test-model", 10,
                      tools, nullptr, {}, started_in_thinking);
}

// Concatenate all SSE chunks into a single string.
inline std::string concat(const std::vector<std::string> & chunks) {
    std::string out;
    for (const auto & c : chunks) out += c;
    return out;
}

inline json responses_turn_tools() {
    return json::array({
        {{"type", "function"}, {"name", "ls"},
         {"parameters", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}}}}},
        {{"type", "function"}, {"name", "read"},
         {"parameters", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}}}}}});
}

// ═══════════════════════════════════════════════════════════════════════
// Stop sequences tests
// ═══════════════════════════════════════════════════════════════════════

inline SseEmitter make_emitter_with_stops(ApiFormat fmt,
                                           const std::vector<std::string> & stops) {
    return SseEmitter(fmt, "test_id_001", "test-model", 10,
                      json::array(), nullptr, stops);
}

// ── Prefix-aware eviction policy (model-free) ───────────────────────────

// The policy over token vectors held by value.
inline int select_inline_evict_victim(const std::vector<std::vector<int32_t>> & ids_lru,
                                      const std::vector<bool> * protected_lru = nullptr,
                                      int skip_index = -1,
                                      const std::vector<bool> * held_lru = nullptr) {
    std::vector<const std::vector<int32_t> *> ptrs;
    ptrs.reserve(ids_lru.size());
    for (const auto & v : ids_lru) ptrs.push_back(&v);
    return luce::common::select_inline_evict_victim(ptrs, protected_lru, skip_index, held_lru);
}

// Disk Prefix Cache Tests
// ═══════════════════════════════════════════════════════════════════════

// Minimal mock backend for testing (no GPU needed).
struct MockBackend : ModelBackend {
    void print_ready_banner() const override {}
    bool pflash_gives_candidate_scores() const override { return candidate_scores; }
    bool candidate_scores = true;
    bool park(ParkTarget) override { return true; }
    bool unpark(ParkTarget) override { return true; }
    bool is_target_parked() const override { return false; }
    GenerateResult generate_impl(const GenerateRequest &, const DaemonIO &) override { return {}; }
    bool snapshot_save(int) override { return false; }
    void snapshot_free(int) override {}
    bool snapshot_used(int) const override { return false; }
    int  snapshot_cur_pos(int) const override { return 0; }
    GenerateResult restore_and_generate_impl(int, const GenerateRequest &, const DaemonIO &) override { return {}; }
    bool handle_compress(const std::string &, const DaemonIO &) override { return false; }
    void free_drafter() override {}
    void shutdown() override {}
};

struct ShortInlineSnapshotBackend : MockBackend {
    int saved_slot = -1;
    int saved_position = 0;

    bool snapshot_used(int slot) const override {
        return slot == saved_slot && saved_position > 0;
    }
    int snapshot_cur_pos(int slot) const override {
        return snapshot_used(slot) ? saved_position : 0;
    }
};

struct PruningSnapshotBackend : ShortInlineSnapshotBackend {
    std::vector<int> freed;
    int max_tokens = 1000;

    void snapshot_free(int slot) override { freed.push_back(slot); }
    size_t snapshot_bytes_estimate(int tokens) const override {
        return (size_t)std::min(tokens, max_tokens) * 100 + 1000;
    }
};

#if !defined(_WIN32)  // socketpair()
// Serves every generation with `reply`, keeping the state a real backend
// would: an inline snapshot at the planned cut, and after decode the prompt
// plus every generated token but the last (sampled, never decoded).
struct ScriptedReplyBackend : MockBackend {
    std::vector<int32_t> reply;
    std::vector<std::vector<int32_t>> prompts;
    int restored_prefix = 0;
    std::map<int, int> positions;
    int live_position = 0;

    bool snapshot_save(int slot) override {
        positions[slot] = live_position;
        return true;
    }
    void snapshot_free(int slot) override { positions.erase(slot); }
    bool snapshot_used(int slot) const override { return positions.count(slot) != 0; }
    int snapshot_cur_pos(int slot) const override {
        const auto it = positions.find(slot);
        return it == positions.end() ? 0 : it->second;
    }

    GenerateResult serve(const GenerateRequest & req, const DaemonIO & io) {
        prompts.push_back(req.prompt);
        if (req.snap_slot >= 0 && req.snap_pos > 0) positions[req.snap_slot] = req.snap_pos;
        GenerateResult result;
        result.succeed();
        for (const int32_t token : reply) {
            result.tokens.push_back(token);
            if (io.on_token && !io.on_token(token)) break;
        }
        live_position = (int) (req.prompt.size() + result.tokens.size()) - 1;
        return result;
    }
    GenerateResult generate_impl(const GenerateRequest & req, const DaemonIO & io) override {
        return serve(req, io);
    }
    GenerateResult restore_and_generate_impl(int slot, const GenerateRequest & req,
                                             const DaemonIO & io) override {
        restored_prefix = snapshot_cur_pos(slot);
        GenerateResult result = serve(req, io);
        result.restored_prefix_tokens = restored_prefix;
        return result;
    }
};

// Qwen-shaped vocabulary: the think and tool markers are single tokens, and
// "\n\n" and "\n\n\n" are distinct newline tokens.
inline std::string write_thinking_tool_tokenizer_fixture() {
    std::string printable = "\n";
    for (char c = ' '; c <= '~'; ++c) printable += c;
    return write_pflash_bpe_tokenizer_fixture(
        {"\n\n", "\n\n\n"}, printable,
        {"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>",
         "</tool_call>", "<tool_response>", "</tool_response>"});
}

// The concurrent engine samples `reply` for every request: the token that
// ends each prompt's prefill, then one token per decode step.
class ScriptedReplyEngine final : public BatchEngine {
public:
    int32_t eos = -1;
    std::vector<int32_t> reply;
    std::vector<std::vector<int32_t>> prompts;

    int slot_count() const override { return 1; }
    int max_context() const override { return 4096; }
    bool token_is_eos(int32_t token) const override { return token == eos; }
    StepPlanLimits step_plan_limits(int) const override { return {1, 4096, 4096, 4096}; }
    AdmitResult admit(uint64_t, const std::vector<int32_t> & prompt, const SamplerCfg &) override {
        prompts.push_back(prompt);
        next_ = 0;
        AdmitResult result;
        result.status = AdmitResult::Status::admitted;
        result.slot = 0;
        return result;
    }
    StepResult step(const StepPlan & plan) override {
        StepResult result;
        for (const StepInput & input : plan.decode) {
            result.decode.push_back({input.slot, reply[std::min(next_++, reply.size() - 1)], false, {}});
        }
        for (const PrefillSlice & slice : plan.prefills) {
            PrefillOutput out;
            out.slot = slice.slot;
            out.status = PrefillOutput::Status::completed;
            out.token = reply[std::min(next_++, reply.size() - 1)];
            result.prefills.push_back(out);
        }
        return result;
    }
    void retire(int) override {}

private:
    size_t next_ = 0;
};

struct ScriptedReplySeqBackend : MockBackend {
    ScriptedReplyEngine engine;
    BatchEngine * batch_engine() override { return &engine; }
};

#endif  // #if !defined(_WIN32)  // socketpair()
#if defined(LUCE_CHAT_GOLDEN_DIR)
// ── Chat golden corpus (test/chat_golden) ──────────────────────────────────
// The prompt Lucebox serves must be the one the model's official chat template
// renders; test/chat_golden/generate.py writes those references.
// known_divergences.json lists the cases that still differ, each with the
// reason. A case that differs without a listing fails, and so does a listed
// case that now matches, so the list stays the current state.

template <typename Json = json>
inline Json read_chat_golden(const std::string & name) {
    std::ifstream in(std::string(LUCE_CHAT_GOLDEN_DIR) + "/" + name);
    TEST_ASSERT_MSG(in.good(), "missing test/chat_golden/" + name);
    return Json::parse(in);
}

// Where `got` first leaves `want`, with the text around it.
inline std::string chat_golden_diff(const std::string & want, const std::string & got) {
    size_t at = 0;
    while (at < want.size() && at < got.size() && want[at] == got[at]) ++at;
    const size_t from = at > 80 ? at - 80 : 0;
    const auto quote = [&](const std::string & text) {
        return json(text.substr((std::min)(from, text.size()), 200))
            .dump(-1, ' ', false, json::error_handler_t::replace);
    };
    return "differs at byte " + std::to_string(at) + "\n      official: " + quote(want) +
           "\n      lucebox:  " + quote(got);
}

inline std::string chat_golden_token_diff(const std::vector<int32_t> & want,
                                          const std::vector<int32_t> & got,
                                          const Tokenizer & tokenizer) {
    size_t at = 0;
    while (at < want.size() && at < got.size() && want[at] == got[at]) ++at;
    const auto piece = [&](const std::vector<int32_t> & ids) {
        const size_t end = (std::min)(ids.size(), at + 6);
        return json(tokenizer.decode({ids.begin() + (long) (std::min)(at, ids.size()),
                                      ids.begin() + (long) end}))
            .dump(-1, ' ', false, json::error_handler_t::replace);
    };
    return "tokens differ at " + std::to_string(at) + " of " + std::to_string(want.size()) +
           "\n      official: " + piece(want) + "\n      lucebox:  " + piece(got);
}

// Compares every case against its listing in known_divergences.json[`section`][`model`];
// `check` returns "" when the case matches, else what differs. Returns the failures.
inline std::string check_chat_golden(
        const std::string & model, const std::string & section, const json & cases,
        const std::function<std::string(const std::string &, const json &)> & check) {
    const json known = read_chat_golden("known_divergences.json");
    const json listed = known.value(section, json::object()).value(model, json::object());
    std::string failures;
    int matched = 0;
    for (const auto & [id, expected] : cases.items()) {
        const std::string diff = check(id, expected);
        const bool is_listed = listed.contains(id);
        if (diff.empty()) ++matched;
        if (!diff.empty() && !is_listed) {
            failures += "  " + model + " " + id + " (not in known_divergences." + section +
                        "): " + diff + "\n";
        } else if (diff.empty() && is_listed) {
            failures += "  " + model + " " + id + " now matches: remove it from known_divergences." +
                        section + "\n";
        } else if (!diff.empty()) {
            std::fprintf(stderr, "[chat-golden] %s %s (known: %s): %s\n", model.c_str(),
                         id.c_str(), listed[id].get<std::string>().c_str(), diff.c_str());
        }
    }
    std::fprintf(stderr, "[chat-golden] %s %s: %d of %zu cases match the official template\n",
                 model.c_str(), section.c_str(), matched, cases.size());
    return failures;
}

// With LUCE_CHAT_GOLDEN_DUMP set to a directory, Lucebox's prompt for each case is written
// there as <model>.<path>.<case>.txt, to read beside expected/<model>.json.
inline void dump_chat_golden(std::string key, const std::string & id,
                             const std::string & text) {
    const char * dir = std::getenv("LUCE_CHAT_GOLDEN_DUMP");
    if (!dir || !*dir) return;
    std::replace(key.begin(), key.end(), '/', '.');
    std::ofstream(std::string(dir) + "/" + key + "." + id + ".txt", std::ios::binary) << text;
}

// The tokenizer the checks render with: the real one when `env` names the model's GGUF
// (token IDs are then compared too), else a byte-level fixture with the model's control
// tokens, which round-trips any prompt text exactly.
struct ChatGoldenTokenizer {
    Tokenizer tokenizer;
    bool real = false;
    std::string fixture;

    ChatGoldenTokenizer(const char * env, const std::vector<std::string> & control,
                        const std::vector<std::string> & user_defined = {},
                        const std::vector<std::string> & words = {}) {
        const char * gguf = std::getenv(env);
        if (gguf && *gguf) {
            real = true;
            TEST_ASSERT_MSG(tokenizer.load_from_gguf(gguf), std::string("cannot load ") + gguf);
            return;
        }
        std::string bytes;
        for (int b = 0; b < 256; ++b) bytes.push_back((char) b);
        fixture = write_pflash_bpe_tokenizer_fixture(words, bytes, control, user_defined);
        TEST_ASSERT(tokenizer.load_from_gguf(fixture.c_str()));
    }
    ~ChatGoldenTokenizer() {
        if (!fixture.empty()) unlink(fixture.c_str());
    }
};

// As typed in the Qwen3.8 GGUFs: control, then user-defined.
inline const std::vector<std::string> kQwenControlTokens = {
    "<|endoftext|>", "<|im_end|>", "<|im_start|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"};

inline const std::vector<std::string> kQwenUserDefinedTokens = {
    "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"};

#if !defined(_WIN32)  // socketpair()
// The prompt the server builds for an OpenAI chat request `body`, through the whole
// request path (API parsing, normalization, rendering, tokenization).
// `reply` (end of turn appended) is what the model generates; `wire` gets the response.
inline std::vector<int32_t> chat_golden_served_prompt(
        Tokenizer & tokenizer, const ServerConfig & config, nlohmann::ordered_json body,
        std::string & error, std::vector<int32_t> reply = {}, std::string * wire_out = nullptr) {
    auto backend_owner = std::make_unique<ScriptedReplyBackend>();
    ScriptedReplyBackend & backend = *backend_owner;
    backend.reply = std::move(reply);
    backend.reply.push_back(tokenizer.eos_chat_id());
    LuceEngine engine(std::move(backend_owner));
    HttpServer server(engine, tokenizer, config);
    server.set_chat_format(chat_format_for_arch(config.arch));
    TEST_ASSERT(SchedulerTestHarness::start_worker(server));

    body["model"] = "test";
    body["max_tokens"] = 1;
    // The checks add messages of their own; the corpus is about rendering.
    body["tool_checks"] = false;
    int sockets[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    // As written: the client's key order is part of the prompt.
    TEST_ASSERT(SchedulerTestHarness::route_body(server, sockets[0], "/v1/chat/completions", body.dump()));
    close(sockets[0]);
    std::string wire;
    char buf[4096];
    ssize_t n = 0;
    while ((n = read(sockets[1], buf, sizeof(buf))) > 0) wire.append(buf, (size_t) n);
    close(sockets[1]);
    if (wire_out) *wire_out = wire;
    if (backend.prompts.empty()) {
        error = "request failed: " + wire.substr(0, 300);
        return {};
    }
    return backend.prompts[0];
}

// Gemma 4's special tokens, typed as its GGUFs type them.
inline const std::vector<std::string> kGemmaControlTokens = {
    "<pad>", "<eos>", "<bos>", "<unk>", "<|turn>", "<turn|>", "<|think|>", "<|tool>", "<tool|>"};

inline const std::vector<std::string> kGemmaUserDefinedTokens = {
    "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|\"|>"};

#endif  // #if !defined(_WIN32)  // socketpair()
#endif  // #if defined(LUCE_CHAT_GOLDEN_DIR)
// A hit whose backend snapshot is gone (a deferred snapshot a live
// continuation consumed) is dropped and the next deepest entry restored.
struct SlotSetBackend : MockBackend {
    std::map<int, int> positions;
    bool cuts_at_restore_points = false;
    bool prefill_cuts_at_restore_points() const override { return cuts_at_restore_points; }
    bool snapshot_used(int slot) const override {
        return positions.count(slot) != 0;
    }
    int snapshot_cur_pos(int slot) const override {
        const auto it = positions.find(slot);
        return it == positions.end() ? 0 : it->second;
    }
};

#if !defined(_WIN32)
class SchedulerPrefixEngine final : public BatchEngine {
public:
    SchedulerPrefixEngine() : slots_(2) {}

    int slot_count() const override { return (int)slots_.size(); }
    int max_context() const override { return 64; }
    bool supports_prefix_store() const override { return true; }
    size_t estimate_prefix_store_bytes(int) const override { return 256; }
    bool token_is_eos(int32_t token) const override { return token == 2; }
    StepPlanLimits step_plan_limits(int) const override {
        return {/*max_prefill_sequences=*/2,
                /*max_prefill_tokens_per_sequence=*/64,
                /*max_prefill_tokens_total=*/128,
                /*prefill_allocation_quantum=*/64};
    }

    AdmitResult admit(
            uint64_t request_id,
            const std::vector<int32_t> & prompt,
            const SamplerCfg & sampler) override {
        return admit_with_prefix(
            request_id, prompt, sampler, PrefixStorePlan{});
    }

    AdmitResult admit_with_prefix(
            uint64_t,
            const std::vector<int32_t> & prompt,
            const SamplerCfg &,
            const PrefixStorePlan & plan) override {
        AdmitResult result;
        if (prompt.empty()) {
            result.error = "empty prompt";
            return result;
        }
        if (defer_restore.load(std::memory_order_relaxed) &&
            plan.restore.valid()) {
            returned_busy_before_restore.store(true, std::memory_order_relaxed);
            result.status = AdmitResult::Status::busy;
            result.error = "restore admission deferred";
            return result;
        }
        int chosen = -1;
        for (int i = 0; i < (int)slots_.size(); ++i) {
            if (!slots_[(size_t)i].active) {
                chosen = i;
                break;
            }
        }
        if (chosen < 0) {
            result.status = AdmitResult::Status::busy;
            result.error = "all slots live";
            return result;
        }

        Slot & slot = slots_[(size_t)chosen];
        slot.active = true;
        slot.prefilling = true;
        slot.capture = {};
        result.status = AdmitResult::Status::admitted;
        result.slot = chosen;

        if (plan.restore.valid()) {
            result.prefix_store.restore_attempted = true;
            result.prefix_store.restore_elapsed_us = 2500;
            if (unrequested_restore.load(std::memory_order_relaxed)) {
                result.prefix_store.restored = {
                    plan.restore.id + 1, plan.restore.tokens};
            } else if (malformed_restore.load(std::memory_order_relaxed)) {
                result.prefix_store.restored = {plan.restore.id, 0};
            } else if (plan.restore == PrefixStoreRef{2, 2}) {
                saw_stale_restore = true;
                discarded.push_back(plan.restore);
                result.prefix_store.invalidated = plan.restore;
            } else {
                result.prefix_store.restored = plan.restore;
                restored.push_back(plan.restore);
            }
        }
        if (!result.prefix_store.invalidated.valid() &&
            plan.capture.valid()) {
            saw_capture = true;
            slot.capture = plan.capture;
            result.prefix_store.capture = plan.capture;
        }
        return result;
    }

    StepResult step(const StepPlan & plan) override {
        StepResult result;
        if (const int ms = step_delay_ms.load(std::memory_order_relaxed))
            std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        for (const StepInput & input : plan.decode) {
            result.decode.push_back({input.slot, decode_token.load(std::memory_order_relaxed), false, {}});
        }
        for (const PrefillSlice & slice : plan.prefills) {
            if (slice.slot < 0 || slice.slot >= (int)slots_.size() ||
                !slots_[(size_t)slice.slot].active ||
                !slots_[(size_t)slice.slot].prefilling) {
                result.error = "invalid prefill";
                result.prefills.clear();
                result.decode.clear();
                return result;
            }
            Slot & slot = slots_[(size_t)slice.slot];
            slot.prefilling = false;
            PrefillOutput output;
            output.slot = slice.slot;
            output.status = PrefillOutput::Status::completed;
            output.token = decode_token.load(std::memory_order_relaxed);
            if (slot.capture.valid()) {
                output.prefix_store.status = PrefixStoreEvent::Status::saved;
                output.prefix_store.ticket = slot.capture;
                output.prefix_store.bytes = 256;
                output.prefix_store.elapsed_us = 1500;
                slot.capture = {};
            }
            result.prefills.push_back(std::move(output));
        }
        return result;
    }

    void retire(int slot) override {
        if (slot >= 0 && slot < (int)slots_.size()) {
            slots_[(size_t)slot] = Slot{};
        }
    }

    void discard_prefix_store(PrefixStoreRef checkpoint) override {
        discarded.push_back(checkpoint);
    }

    bool saw_capture = false;
    bool saw_stale_restore = false;
    std::atomic<bool> defer_restore{false};
    std::atomic<bool> returned_busy_before_restore{false};
    std::atomic<bool> unrequested_restore{false};
    std::atomic<bool> malformed_restore{false};
    std::atomic<int> decode_token{2};   // every token; 2 is EOS: one per request
    std::atomic<int> step_delay_ms{0};
    std::vector<PrefixStoreRef> discarded;
    std::vector<PrefixStoreRef> restored;

private:
    struct Slot {
        bool active = false;
        bool prefilling = false;
        PrefixCaptureTicket capture;
    };
    std::vector<Slot> slots_;
};

#endif  // #if !defined(_WIN32)
// Keeps a prefix of the input that fits the requested ratio, so the target
// ceiling check sees a real compression.
struct MockPflashBudgetBackend : MockBackend {
    int compress_calls = 0;
    CompressRequest last_request;

    CompressResult compress(const CompressRequest & request) override {
        ++compress_calls;
        last_request = request;
        const size_t keep = (size_t) std::max(1.0, std::floor(
            (double) request.input_ids.size() * request.keep_ratio) - 2.0);
        auto result = CompressResult::from_compressed_ids(std::vector<int32_t>(
            request.input_ids.begin(),
            request.input_ids.begin() + (long) std::min(keep, request.input_ids.size())));
        // Per-candidate scores over 4-token chunks, for the view to page with.
        const int n = (int) request.input_ids.size();
        for (int begin = 0; begin < n; begin += 4) {
            result.candidate_lifts.push_back({{begin, (std::min)(n, begin + 4)}, begin % 12 == 0 ? 2.0 : 1.0});
        }
        return result;
    }
};

struct PflashSystemPromptCase {
    std::string rendered;
    json messages;
    std::vector<std::string> vocab;
};

inline PflashSystemPromptCase pflash_long_system_prompt_case(
        const std::string & instruction_role = "system") {
    std::string system;
    for (int i = 0; i < 30; ++i) system += "You are helpful. ";
    // Longer than the multi-turn skeleton and default 256-token chunk grid keep whole: droppable material.
    std::string history;
    for (int i = 0; i < 200; ++i) history += "Sure. ";
    PflashSystemPromptCase out;
    out.rendered = codec_text("qwen3.5",
        {{instruction_role, system, ""},
         {"user", history, ""},
         {"assistant", "Sure.", ""},
         {"user", "What is the answer?", ""}},
        // As the server renders it: ParsedRequest defaults to thinking on,
        // and the instruction spans come from re-renders of this prompt.
        /*add_generation_prompt=*/true,
        /*enable_thinking=*/true);
    out.messages = json::array({
        {{"role", instruction_role}, {"content", system}},
        {{"role", "user"}, {"content", history}},
        {{"role", "assistant"}, {"content", "Sure."}},
        {{"role", "user"}, {"content", "What is the answer?"}},
    });
    out.vocab = {"What", " is", " the", " answer", "?", "user", "assistant",
                 "system", "\n", "You", " are", " helpful", ".", " ", "Sure"};
    return out;
}

// Failure policy D5: the drafter fails the way the R9700 did on 9 Oct
// (non-finite request-probe scores, empty result).
namespace luce::common { void set_last_error(std::string msg); }

struct MockPflashFailingBackend : MockBackend {
    int compress_calls = 0;
    CompressResult compress(const CompressRequest &) override {
        ++compress_calls;
        luce::common::set_last_error(
            "non-finite Qwen3.5 scoring-head scores (request probe): 7/7");
        return {};
    }
};

struct PflashFallbackRun {
    HttpServerTestAccess::PreparedPrompt prepared;
    json counters;
    std::vector<int32_t> ids;
    int compress_calls = 0;
    std::vector<json> view_records;
};

template <typename Backend>
inline PflashFallbackRun run_pflash_fallback_case(int max_ctx, int max_output) {
    char trace_path[] = "/tmp/pflash_fallback_view_XXXXXX";
    const int trace_fd = mkstemp(trace_path);
    TEST_ASSERT(trace_fd >= 0);
    close(trace_fd);
    luce_test::ScopedEnvVar view_trace{"PFLASH_VIEW_TRACE_PATH", trace_path};
    const auto prompt = pflash_long_system_prompt_case();
    const std::string path =
        write_pflash_bpe_tokenizer_fixture(prompt.vocab, prompt.rendered);
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PflashFallbackRun run;
    run.ids = tokenizer.encode(prompt.rendered);

    auto backend_owner = std::make_unique<Backend>();
    Backend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.pflash = true;
    config.pflash_threshold = 0;   // every prompt
    config.pflash_keep_ratio = 0.3f;
    config.max_ctx = max_ctx;
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    {
        HttpServer server(engine, tokenizer, config);
        server.set_drafter_tokenizer(&tokenizer);
        ParsedRequest request;
        request.format = ApiFormat::OPENAI_CHAT;
        request.messages = prompt.messages;
        request.prompt_tokens = run.ids;
        request.max_output = max_output;
        run.prepared = HttpServerTestAccess::prepare_prompt(server, request);
        run.counters = HttpServerTestAccess::pflash_failure_counters(server);
    }
    run.compress_calls = backend.compress_calls;
    std::ifstream in(trace_path);
    for (std::string line; std::getline(in, line);) {
        if (!line.empty()) run.view_records.push_back(json::parse(line));
    }
    unlink(trace_path);
    unlink(path.c_str());
    return run;
}

// ─── MockBackendWithLayout ──────────────────────────────────────────────
// Extends MockBackend with a real ggml_context so DiskPrefixCache can
// iterate tensors in compute_layout_id and write a real .dkv file.
// KV: one layer, K=[16,32,4,1] F32 + V=[32,16,4,1] F32.
struct MockBackendWithLayout : MockBackend {
    static constexpr int     kNLayer  = 1;
    static constexpr int64_t kHeadDim = 16;
    static constexpr int64_t kNHead   = 4;
    static constexpr int     kMaxPos  = 32;

    ggml_context         * kv_ctx_ = nullptr;
    ggml_backend_t         cpu_be_ = nullptr;
    ggml_backend_buffer_t  kv_buf_ = nullptr;
    ggml_tensor          * k_[kNLayer] = {};
    ggml_tensor          * v_[kNLayer] = {};

    MockBackendWithLayout() {
        cpu_be_ = ggml_backend_cpu_init();
        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * (kNLayer * 2 + 4) + 4096;
        ip.no_alloc = true;
        kv_ctx_ = ggml_init(ip);
        int64_t ne_k[4] = {kHeadDim, kMaxPos, kNHead, 1};
        int64_t ne_v[4] = {kMaxPos, kHeadDim, kNHead, 1};
        char name[64];
        for (int il = 0; il < kNLayer; ++il) {
            k_[il] = ggml_new_tensor(kv_ctx_, GGML_TYPE_F32, 4, ne_k);
            std::snprintf(name, sizeof(name), "snap_k_%d", il);
            ggml_set_name(k_[il], name);
            v_[il] = ggml_new_tensor(kv_ctx_, GGML_TYPE_F32, 4, ne_v);
            std::snprintf(name, sizeof(name), "snap_v_%d", il);
            ggml_set_name(v_[il], name);
        }
        kv_buf_ = ggml_backend_alloc_ctx_tensors(kv_ctx_, cpu_be_);
        for (int il = 0; il < kNLayer; ++il) {
            std::vector<float> ones(ggml_nelements(k_[il]), 1.0f);
            std::vector<float> twos(ggml_nelements(v_[il]), 2.0f);
            ggml_backend_tensor_set(k_[il], ones.data(), 0, ggml_nbytes(k_[il]));
            ggml_backend_tensor_set(v_[il], twos.data(), 0, ggml_nbytes(v_[il]));
        }
    }
    ~MockBackendWithLayout() {
        if (kv_buf_) ggml_backend_buffer_free(kv_buf_);
        if (kv_ctx_) ggml_free(kv_ctx_);
        if (cpu_be_) ggml_backend_free(cpu_be_);
    }

    SnapshotRef snapshot_ref(int /*slot*/) const override {
        SnapshotRef ref;
        ref.ctx      = kv_ctx_;
        ref.buf      = kv_buf_;
        ref.cur_pos  = kMaxPos;
        ref.last_tok = 42;
        return ref;
    }

    bool snapshot_save(int) override { return true; }
    bool snapshot_used(int) const override { return true; }
    int  snapshot_cur_pos(int) const override { return kMaxPos; }
};

// Helper: recursively remove a directory.
inline void rm_rf(const std::string & path) {
    std::error_code ec;
    fs::remove_all(path, ec);
}

// Layout mock with a settable live position that can also adopt
// deserialized snapshots (lookup path).
struct MockBackendWithAdopt : MockBackendWithLayout {
    std::vector<std::pair<ggml_context *, ggml_backend_buffer_t>> adopted_;
    int adopted_cur_pos_ = 0;
    int cur_pos_ = kMaxPos;
    ~MockBackendWithAdopt() {
        for (auto & p : adopted_) {
            if (p.second) ggml_backend_buffer_free(p.second);
            if (p.first) ggml_free(p.first);
        }
    }
    SnapshotRef snapshot_ref(int slot) const override {
        SnapshotRef ref = MockBackendWithLayout::snapshot_ref(slot);
        ref.cur_pos = cur_pos_;
        return ref;
    }
    int snapshot_cur_pos(int) const override { return cur_pos_; }
    bool snapshot_adopt(int, ggml_context * ctx, ggml_backend_buffer_t buf,
                        int cur_pos, int32_t) override {
        adopted_.push_back({ctx, buf});
        adopted_cur_pos_ = cur_pos;
        return true;
    }
};

// ─── Session persistence: TTL, LRU budget, restart, validation ──────────


inline std::vector<int32_t> disk_test_key(int n, int32_t base = 1) {
    std::vector<int32_t> key;
    for (int i = 0; i < n; ++i) key.push_back(base + i);
    return key;
}

inline std::vector<std::string> dkv_files(const std::string & dir) {
    std::vector<std::string> out;
    std::error_code ec;
    for (auto & e : fs::recursive_directory_iterator(dir, ec)) {
        if (e.is_regular_file() && e.path().extension() == ".dkv") {
            out.push_back(e.path().string());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

// Size of one snapshot file the mock produces for a key of `n` tokens.
inline uint64_t one_file_size(MockBackendWithAdopt & backend, const std::string & dir, int n) {
    rm_rf(dir);
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
    uint64_t size = 0;
    {
        DiskPrefixCache cache(cfg, backend);
        cache.init();
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        cache.save(Checkpoint::of_cache_slot(0), disk_test_key(n));
        size = cache.total_bytes();
    }
    rm_rf(dir);
    return size;
}

// ─── SSD session cache: eviction writes, edit backups, shutdown, paged ──


// Snapshot payloads in real host ggml buffers, one per slot, so the server
// can detach them for the disk writer and adopt them back. A payload of
// `pos` positions holds one F32 tensor [4, pos] filled with `pos`.
struct DiskPayloadBackend : MockBackend {
    struct Payload {
        ggml_context * ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        int pos = 0;
    };
    std::map<int, Payload> slots;
    std::map<int, Payload> displaced;
    std::vector<int> freed;
    std::vector<int> adopted;
    int live_position = 0;  // what snapshot_save() captures

    static Payload make(int pos) {
        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * 4 + 1024;
        ip.no_alloc = true;
        Payload p;
        p.ctx = ggml_init(ip);
        ggml_tensor * t = ggml_new_tensor_2d(p.ctx, GGML_TYPE_F32, 4, pos);
        ggml_set_name(t, "snap_k_0");
        p.buf = ggml_backend_alloc_ctx_tensors_from_buft(p.ctx, ggml_backend_cpu_buffer_type());
        std::vector<float> fill((size_t)ggml_nelements(t), (float)pos);
        ggml_backend_tensor_set(t, fill.data(), 0, ggml_nbytes(t));
        p.pos = pos;
        return p;
    }
    static void release(Payload & p) {
        if (p.buf) ggml_backend_buffer_free(p.buf);
        if (p.ctx) ggml_free(p.ctx);
        p = Payload{};
    }
    void put(int slot, int pos) {
        drop(slot);
        slots[slot] = make(pos);
    }
    void drop(int slot) {
        auto it = slots.find(slot);
        if (it == slots.end()) return;
        release(it->second);
        slots.erase(it);
    }
    ~DiskPayloadBackend() override {
        for (auto & [slot, p] : slots) release(p);
        for (auto & [slot, p] : displaced) release(p);
    }
    void snapshot_free(int slot) override {
        if (slots.count(slot)) freed.push_back(slot);
        drop(slot);
    }
    bool snapshot_save(int slot) override {
        if (live_position <= 0) return false;
        put(slot, live_position);
        return true;
    }
    bool snapshot_used(int slot) const override { return slots.count(slot) != 0; }
    int snapshot_cur_pos(int slot) const override {
        auto it = slots.find(slot);
        return it == slots.end() ? 0 : it->second.pos;
    }
    SnapshotRef snapshot_ref(int slot) const override {
        SnapshotRef ref;
        auto it = slots.find(slot);
        if (it == slots.end()) return ref;
        ref.ctx = it->second.ctx;
        ref.buf = it->second.buf;
        ref.cur_pos = it->second.pos;
        ref.last_tok = 7;
        return ref;
    }
    bool snapshot_adopt(int slot, ggml_context * ctx, ggml_backend_buffer_t buf,
                        int cur_pos, int32_t) override {
        drop(slot);
        slots[slot] = {ctx, buf, cur_pos};
        adopted.push_back(slot);
        return true;
    }
    OwnedSnapshot snapshot_take_displaced(int slot) override {
        auto it = displaced.find(slot);
        if (it == displaced.end()) return {};
        OwnedSnapshot out(it->second.ctx, it->second.buf, it->second.pos, -1);
        displaced.erase(it);
        return out;
    }
    size_t snapshot_bytes_estimate(int tokens) const override {
        return (size_t)tokens * 100 + 1000;
    }
};

inline ServerConfig disk_session_config(const std::string & dir) {
    ServerConfig config;
    config.prefix_cache_cap = 8;
    config.prefix_cache_max_bytes = 0;
    config.disk_cache_dir = dir;
    config.disk_cache_min_tokens = 1;
    config.disk_cache_cold_max_tokens = 2;  // the 2-token head is "short"
    return config;
}

#if !defined(_WIN32)
// A concurrent engine whose checkpoints live in the backend's snapshot
// slots (as Qwen's paged checkpoints do): a capture replaces the slot's
// payload and leaves the old one displaced; restoring checkpoint 64 reads
// the disk staging slot.
class DiskCheckpointEngine final : public BatchEngine {
public:
    explicit DiskCheckpointEngine(DiskPayloadBackend & backend)
        : backend_(backend), slots_(2) {}
    int slot_count() const override { return (int)slots_.size(); }
    int max_context() const override { return 64; }
    bool supports_prefix_store() const override { return true; }
    bool prefix_store_in_backend_snapshots() const override { return true; }
    size_t estimate_prefix_store_bytes(int tokens) const override {
        return bytes_per_token ? (size_t)tokens * bytes_per_token : 256;
    }
    size_t bytes_per_token = 0;  // 0: every checkpoint is 256 bytes
    bool token_is_eos(int32_t token) const override { return token == 2; }
    StepPlanLimits step_plan_limits(int) const override {
        return {2, 64, 128, 64};
    }
    KvPoolTokens kv_pool_tokens() const override { return {pool_tokens, pool_tokens}; }
    std::atomic<bool> busy{false};   // admissions find no KV room
    std::atomic<int> pool_tokens{0};
    std::atomic<int> busy_restores{0};  // restoring admissions turned away
    AdmitResult admit(uint64_t id, const std::vector<int32_t> & prompt,
                      const SamplerCfg & sampler) override {
        return admit_with_prefix(id, prompt, sampler, PrefixStorePlan{});
    }
    AdmitResult admit_with_prefix(uint64_t, const std::vector<int32_t> & prompt,
                                  const SamplerCfg &,
                                  const PrefixStorePlan & plan) override {
        AdmitResult result;
        int chosen = -1;
        for (int i = 0; i < (int)slots_.size(); ++i) {
            if (!slots_[(size_t)i].active) { chosen = i; break; }
        }
        if (prompt.empty() || chosen < 0 || busy) {
            if (busy && plan.restore.valid()) ++busy_restores;
            result.status = AdmitResult::Status::busy;
            return result;
        }
        Slot & slot = slots_[(size_t)chosen];
        slot = Slot{true, true, {}};
        result.status = AdmitResult::Status::admitted;
        result.slot = chosen;
        if (plan.restore.valid()) {
            result.prefix_store.restore_attempted = true;
            const int index = (int)plan.restore.id - 1;
            if (backend_.snapshot_cur_pos(index) == plan.restore.tokens) {
                result.prefix_store.restored = plan.restore;
                restores.push_back(plan.restore);
            } else {
                result.prefix_store.invalidated = plan.restore;
            }
        }
        if (!result.prefix_store.invalidated.valid() && plan.capture.valid()) {
            slot.capture = plan.capture;
            result.prefix_store.capture = plan.capture;
        }
        return result;
    }
    StepResult step(const StepPlan & plan) override {
        StepResult result;
        for (const StepInput & input : plan.decode) {
            result.decode.push_back({input.slot, 2, false, {}});
        }
        for (const PrefillSlice & slice : plan.prefills) {
            Slot & slot = slots_[(size_t)slice.slot];
            slot.prefilling = false;
            PrefillOutput output;
            output.slot = slice.slot;
            output.status = PrefillOutput::Status::completed;
            output.token = 2;
            if (slot.capture.valid()) {
                const int index = (int)slot.capture.checkpoint.id - 1;
                auto old = backend_.slots.find(index);
                if (old != backend_.slots.end()) {
                    DiskPayloadBackend::release(backend_.displaced[index]);
                    backend_.displaced[index] = old->second;
                    backend_.slots.erase(old);
                }
                backend_.slots[index] =
                    DiskPayloadBackend::make(slot.capture.checkpoint.tokens);
                output.prefix_store.status = PrefixStoreEvent::Status::saved;
                output.prefix_store.ticket = slot.capture;
                output.prefix_store.bytes =
                    estimate_prefix_store_bytes(slot.capture.checkpoint.tokens);
                slot.capture = {};
            }
            result.prefills.push_back(std::move(output));
        }
        return result;
    }
    void retire(int slot) override { slots_[(size_t)slot] = Slot{}; }
    void discard_prefix_store(PrefixStoreRef checkpoint) override {
        backend_.drop((int)checkpoint.id - 1);
    }
    std::vector<PrefixStoreRef> restores;

private:
    struct Slot {
        bool active = false;
        bool prefilling = false;
        PrefixCaptureTicket capture;
    };
    DiskPayloadBackend & backend_;
    std::vector<Slot> slots_;
};

struct DiskCheckpointBackend : DiskPayloadBackend {
    DiskCheckpointEngine engine{*this};
    BatchEngine * batch_engine() override { return &engine; }
};

#endif  // #if !defined(_WIN32)
#if !defined(_WIN32)  // socketpair()
inline std::string stop_sequence_response(HttpServer & server, int cap, bool anthropic,
                                          bool stream, const std::string & stop) {
    json body = {
        {"model", "test"},
        {"messages", json::array({{{"role", "user"}, {"content", "Say hello."}}})},
        {"max_tokens", cap},
        {"stream", stream},
        {"chat_template_kwargs", {{"enable_thinking", false}}},
        {"tool_checks", false},
    };
    body[anthropic ? "stop_sequences" : "stop"] = json::array({stop});
    int sockets[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    TEST_ASSERT(SchedulerTestHarness::route(
        server, sockets[0], anthropic ? "/v1/messages" : "/v1/chat/completions", body));
    close(sockets[0]);
    std::string wire;
    char buf[4096];
    for (ssize_t n; (n = read(sockets[1], buf, sizeof(buf))) > 0;) wire.append(buf, (size_t) n);
    close(sockets[1]);
    const size_t body_at = wire.find("\r\n\r\n");
    TEST_ASSERT_MSG(body_at != std::string::npos, wire);
    return wire.substr(body_at + 4);
}

#endif  // #if !defined(_WIN32)  // socketpair()
struct StderrCapture {
    int old_stderr = -1;
    std::FILE * file = nullptr;

    StderrCapture() {
        std::fflush(stderr);
        file = std::tmpfile();
        if (file == nullptr) return;

#if defined(_WIN32)
        old_stderr = _dup(_fileno(stderr));
        if (old_stderr == -1 || _dup2(_fileno(file), _fileno(stderr)) == -1) {
            if (old_stderr != -1) _close(old_stderr);
#else
        old_stderr = dup(STDERR_FILENO);
        if (old_stderr == -1 || dup2(fileno(file), STDERR_FILENO) == -1) {
            if (old_stderr != -1) close(old_stderr);
#endif
            old_stderr = -1;
            std::fclose(file);
            file = nullptr;
        }
    }

    std::string str() {
        restore();
        if (file == nullptr) return "";

        std::rewind(file);
        std::string out;
        char buf[1024];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), file)) > 0) {
            out.append(buf, n);
        }
        std::fclose(file);
        file = nullptr;
        return out;
    }

    void restore() {
        if (old_stderr != -1) {
            std::fflush(stderr);
#if defined(_WIN32)
            _dup2(old_stderr, _fileno(stderr));
            _close(old_stderr);
#else
            dup2(old_stderr, STDERR_FILENO);
            close(old_stderr);
#endif
            old_stderr = -1;
        }
    }

    ~StderrCapture() {
        restore();
        if (file != nullptr) std::fclose(file);
    }
};

// ── The unified view ─────────────────────────────────────────────────────

// Scores every candidate (a line, a paragraph ending in a blank line, or ``chunk`` tokens) with
// ``score(segment text, prompt text)`` and returns the candidate scores the unified path admits units by; the
// selection itself is ignored there.
// ``Base`` MockBackend, or DiskPayloadBackend for a server with the disk session cache.
template <class Base>
struct MockUnifiedBackendT : Base {
    const Tokenizer * tokenizer = nullptr;
    int chunk = 0;
    bool paragraphs = false;
    bool adaptive_valid = false;
    float adaptive_eff = 0.0f;
    float adaptive_ratio = 0.0f;
    bool adaptive_full_bypass = false;
    std::vector<bool> turn_adaptive_full_bypass;
    std::string reranker_error;
    bool keep_scored_only = false;   // kept_spans = the candidates scored above 1 (the selection keeps only them)
    std::string probe_pin_text;      // non-empty: the request probe pins its last occurrence in the input
    bool fail = false;               // the drafter pass fails
    bool coop_kvflash_scores = false;
    bool supports_coop_kvflash_scores() const override { return coop_kvflash_scores; }
    std::function<double(const std::string &, const std::string &)> score;
    int compress_calls = 0;
    ModelBackend::CompressRequest last_request;

    ModelBackend::CompressResult compress(const ModelBackend::CompressRequest & request) override {
        ++compress_calls;
        last_request = request;
        const auto & ids = request.input_ids;
        const int n = (int) ids.size();
        std::vector<std::string> pieces((size_t) n);
        std::string whole;
        for (int i = 0; i < n; ++i) {
            pieces[(size_t) i] = tokenizer->decode(std::vector<int32_t>{ids[(size_t) i]});
            whole += pieces[(size_t) i];
        }
        ModelBackend::CompressResult result;
        if (fail) return result;
        if (!probe_pin_text.empty()) {
            const size_t at = whole.rfind(probe_pin_text);
            if (at != std::string::npos) {
                int b = -1, e = -1;
                size_t offset = 0;
                for (int i = 0; i < n; ++i) {
                    if (b < 0 && offset + pieces[(size_t) i].size() > at) b = i;
                    offset += pieces[(size_t) i].size();
                    if (e < 0 && offset >= at + probe_pin_text.size()) e = i + 1;
                }
                result.probe_pins.push_back({b, e});
            }
        }
        int begin = 0;
        std::string segment;
        for (int i = 0; i < n; ++i) {
            segment += pieces[(size_t) i];
            const bool cut = chunk > 0 ? i + 1 - begin >= chunk
                           : paragraphs ? segment.size() >= 2 && segment.compare(segment.size() - 2, 2, "\n\n") == 0
                                        : pieces[(size_t) i].find('\n') != std::string::npos;
            if (!cut && i + 1 < n) continue;
            result.candidate_lifts.push_back({{begin, i + 1}, score ? score(segment, whole) : 1.0});
            segment.clear();
            begin = i + 1;
        }
        result.compressed_ids = ids;
        result.kept_spans = {{0, n}};
        if (keep_scored_only) {
            // As strict selection: the candidates scored above 1, plus what it always keeps (the required spans,
            // the query window and, unless the suffix is scored, everything after it).
            std::vector<PFlashTokenSpan> kept = request.required_instruction_spans;
            for (const auto & lift : result.candidate_lifts) {
                if (lift.second > 1.0) kept.push_back(lift.first);
            }
            if (request.score_query_end > 0) {
                kept.push_back({(std::max)(0, request.score_query_end - request.score_query_tokens),
                                request.query_suffix_candidates ? request.score_query_end : n});
            }
            result.kept_spans = http_detail::canonicalize_pflash_token_spans(std::move(kept));
        }
        result.adaptive_valid = adaptive_valid;
        result.adaptive_eff = adaptive_eff;
        result.adaptive_keep_ratio = adaptive_ratio;
        const size_t call_idx = (size_t) (compress_calls - 1);
        result.adaptive_full_bypass = call_idx < turn_adaptive_full_bypass.size()
            ? turn_adaptive_full_bypass[call_idx]
            : adaptive_full_bypass;
        result.reranker_error = reranker_error;
        result.ok = true;
        return result;
    }
};

using MockUnifiedBackend = MockUnifiedBackendT<MockBackend>;

struct UnifiedRun {
    std::vector<HttpServerTestAccess::PreparedPrompt> prepared;
    std::vector<std::vector<int32_t>> ids;
    std::vector<std::string> served_text;
    std::vector<std::string> raw_text;
    std::vector<int> calls_after;
    std::vector<json> view_records;
    json unified;
    std::vector<std::vector<size_t>> target_starts;     // per turn, byte offsets where a raw target token starts
    std::vector<std::vector<size_t>> drafter_starts;
};

using UnifiedScore = std::function<double(const std::string &, const std::string &)>;

struct UnifiedOptions {
    std::vector<int> max_outputs;               // per turn; 16 when absent
    std::vector<std::string> target_words;      // whole pre-tokeniser pieces the target has as one token
    bool distinct_drafter = false;              // a drafter tokenizer of its own, with ``drafter_words``
    std::vector<std::string> drafter_words;
    bool paragraphs = false;                    // drafter candidates end at blank lines
    bool adaptive_keep = false;                 // ServerConfig::pflash_adaptive_keep
    bool adaptive_valid = false;
    float adaptive_eff = 0.0f;
    float adaptive_ratio = 0.0f;
    bool adaptive_full_bypass = false;
    std::vector<bool> turn_adaptive_full_bypass;
    std::string reranker_error;
    std::vector<std::pair<int, float>> pflash_curve;
    bool allow_errors = false;                  // a turn may be refused (context overflow)
    const char * recall_gate = "off";           // PFLASH_RECALL_GATE (nullptr: unset, the 0.075 default)
    bool keep_scored_only = false;              // the drafter selection keeps only candidates scored above 1
    std::string disk_dir;                       // non-empty: the disk session cache in this directory
    bool disk_seed_history = false;             // first, a server restart: turn 0 up to its newest user message on disk
    DiskPrefixCacheMode disk_mode = DiskPrefixCacheMode::Full;   // the disk scope of the requests
    int restart_at = -1;                        // a server restart (shutdown flush, a new process) before this turn
    std::function<void(ServerConfig &)> before_restart;   // runs after shutdown and before the restarted HttpServer starts
    std::string probe_pin_text;                 // the request probe pins this text's last occurrence
    bool drafter_fails = false;                 // every drafter pass fails
    const char * fail_closed = nullptr;         // PFLASH_FAIL_CLOSED
    std::vector<std::vector<std::string>> required;   // per turn, pflash_required
    std::vector<char> tool_checks_note;         // per turn, an internal tool-checks note pass
    std::function<void(size_t)> before_turn;    // runs before each turn (after a restart)
    std::string codec = "qwen3.5";              // chat codec used to render and parse the session
    std::vector<std::string> control_tokens;    // target tokenizer control tokens (empty = default Qwen)
    bool coop_kvflash_scores = false;
};

// One server with the unified view, the turns in order. By default one fixture tokenizer is target and drafter, so
// every token boundary is shared; ``distinct_drafter`` gives the drafter its own merges. ``region_tools`` nullptr
// lists no tool (PFLASH_REGION_TOOLS set empty; unset would be the "*" default).
inline UnifiedRun run_unified_session(const std::vector<json> & turns, const json & tools, const char * region_tools,
                                      int threshold, const UnifiedScore & score, int chunk = 0,
                                      float keep_ratio = 0.3f, const char * recall = nullptr,
                                      int max_ctx = 65536, const UnifiedOptions & options = UnifiedOptions()) {
    luce_test::ScopedEnvVar region{"PFLASH_REGION_TOOLS", region_tools ? region_tools : ""};
    luce_test::ScopedEnvVar recall_env{"PFLASH_RECALL", recall};
    luce_test::ScopedEnvVar recall_gate{"PFLASH_RECALL_GATE", options.recall_gate};
    luce_test::ScopedEnvVar fail_closed{"PFLASH_FAIL_CLOSED", options.fail_closed};
    char trace_path[] = "/tmp/pflash_unified_view_XXXXXX";
    const int trace_fd = mkstemp(trace_path);
    TEST_ASSERT(trace_fd >= 0);
    close(trace_fd);
    luce_test::ScopedEnvVar view_trace{"PFLASH_VIEW_TRACE_PATH", trace_path};
    std::vector<std::string> rendered;
    std::string cover;
    for (const auto & messages : turns) {
        ToolMemory tool_memory;
        const auto chat = normalize_chat_messages(messages, ApiFormat::OPENAI_CHAT, tool_memory);
        rendered.push_back(codec_text(options.codec, chat, /*add_generation_prompt=*/true, /*enable_thinking=*/true,
            tools.is_array() && !tools.empty() ? tools.dump() : ""));
        cover += rendered.back();
    }
    cover += "[]\xE2\x80\xA6" "0123456789:;,.-|\\\"" "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ";
    const auto vocabulary = [] (const std::vector<std::string> & words) {
        std::vector<std::string> out{"user", "assistant", "system", "\n", "tool"};
        out.insert(out.end(), words.begin(), words.end());
        return out;
    };
    const std::string path = options.control_tokens.empty()
        ? write_pflash_bpe_tokenizer_fixture(vocabulary(options.target_words), cover)
        : write_pflash_bpe_tokenizer_fixture(vocabulary(options.target_words), cover, options.control_tokens);
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    std::string drafter_path;
    Tokenizer drafter_tokenizer;
    if (options.distinct_drafter) {
        drafter_path = write_pflash_bpe_tokenizer_fixture(vocabulary(options.drafter_words), cover);
        TEST_ASSERT(drafter_tokenizer.load_from_gguf(drafter_path.c_str()));
    }
    Tokenizer & drafter = options.distinct_drafter ? drafter_tokenizer : tokenizer;
    UnifiedRun run;
    const auto starts = [] (const Tokenizer & tok, const std::vector<int32_t> & ids) {
        std::vector<size_t> out;
        size_t at = 0;
        for (int32_t id : ids) {
            out.push_back(at);
            at += tok.decode(std::vector<int32_t>{id}).size();
        }
        return out;
    };
    for (const auto & text : rendered) {
        run.ids.push_back(tokenizer.encode(text));
        run.raw_text.push_back(text);
        run.target_starts.push_back(starts(tokenizer, run.ids.back()));
        run.drafter_starts.push_back(starts(drafter, drafter.encode(text)));
    }
    std::unique_ptr<ModelBackend> backend_owner;
    std::function<int()> compress_calls;
    const auto setup = [&] (auto backend) {
        backend->tokenizer = &drafter;
        backend->chunk = chunk;
        backend->paragraphs = options.paragraphs;
        backend->adaptive_valid = options.adaptive_valid;
        backend->adaptive_eff = options.adaptive_eff;
        backend->adaptive_ratio = options.adaptive_ratio;
        backend->adaptive_full_bypass = options.adaptive_full_bypass;
        backend->turn_adaptive_full_bypass = options.turn_adaptive_full_bypass;
        backend->reranker_error = options.reranker_error;
        backend->keep_scored_only = options.keep_scored_only;
        backend->probe_pin_text = options.probe_pin_text;
        backend->fail = options.drafter_fails;
        backend->coop_kvflash_scores = options.coop_kvflash_scores;
        backend->score = score;
        compress_calls = [mock = backend.get()] { return mock->compress_calls; };
        backend_owner = std::move(backend);
    };
    if (options.disk_dir.empty()) {
        setup(std::make_unique<MockUnifiedBackend>());
    } else {
        setup(std::make_unique<MockUnifiedBackendT<DiskPayloadBackend>>());
    }
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.pflash = true;
    config.pflash_threshold = threshold;
    config.pflash_keep_ratio = keep_ratio;
    config.pflash_curve = options.pflash_curve;
    config.pflash_adaptive_keep = options.adaptive_keep;
    config.max_ctx = max_ctx;
    if (options.codec != "qwen3.5") config.chat_codec = options.codec;
    config.prefix_cache_cap = 0;
    config.prefill_cache_cap = 0;
    if (!options.disk_dir.empty()) {
        config.prefix_cache_cap = 8;
        config.prefix_cache_max_bytes = 0;
        config.disk_cache_dir = options.disk_dir;
        config.disk_cache_min_tokens = 1;
    }
    if (options.disk_seed_history) {
        // The previous process: its session (turn 0 before the newest user message) leaves RAM at shutdown.
        const size_t at = run.raw_text[0].rfind("<|im_start|>user");
        const auto & starts0 = run.target_starts[0];
        const auto it = std::find(starts0.begin(), starts0.end(), at);
        TEST_ASSERT(at != std::string::npos && it != starts0.end());
        const std::vector<int32_t> history(run.ids[0].begin(), run.ids[0].begin() + (it - starts0.begin()));
        auto seed_owner = std::make_unique<DiskPayloadBackend>();
        DiskPayloadBackend & seed_backend = *seed_owner;
        LuceEngine seed_engine(std::move(seed_owner));
        HttpServer seed(seed_engine, tokenizer, config);
        seed_backend.put(0, (int) history.size());
        SchedulerTestHarness::prefix_cache(seed).confirm_inline_snap(0, (int) history.size(), history);
        SchedulerTestHarness::set_slot_tokens(seed, 0, history);
        SchedulerTestHarness::flush_sessions(seed);
        TEST_ASSERT(SchedulerTestHarness::disk_cache(seed).longest_prefix(history).len == (int) history.size());
    }
    config.disk_cache_policy.mode = options.disk_mode;
    {
        auto start = [&] {
            auto server = std::make_unique<HttpServer>(engine, tokenizer, config);
            server->set_drafter_tokenizer(&drafter);
            return server;
        };
        auto owned = start();
        for (size_t index = 0; index < turns.size(); ++index) {
            if ((int) index == options.restart_at) {
                SchedulerTestHarness::flush_sessions(*owned);
                owned.reset();
                if (options.before_restart) options.before_restart(config);
                owned = start();
            }
            if (options.before_turn) options.before_turn(index);
            HttpServer & server = *owned;
            ParsedRequest request;
            request.format = ApiFormat::OPENAI_CHAT;
            request.messages = turns[index];
            if (tools.is_array() && !tools.empty()) request.tools = tools;
            request.prompt_tokens = run.ids[index];
            request.max_output = index < options.max_outputs.size() ? options.max_outputs[index] : 16;
            request.max_output_from_client = index < options.max_outputs.size();
            if (index < options.required.size()) request.pflash_required = options.required[index];
            request.tool_checks_note = index < options.tool_checks_note.size() && options.tool_checks_note[index];
            request.disk_cache_policy = config.disk_cache_policy;   // as the request parser sets it
            run.prepared.push_back(HttpServerTestAccess::prepare_prompt(server, request));
            if (!options.allow_errors) TEST_ASSERT_MSG(run.prepared.back().error.empty(), run.prepared.back().error);
            run.served_text.push_back(tokenizer.decode(run.prepared.back().tokens));
            run.calls_after.push_back(compress_calls());
        }
        run.unified = HttpServerTestAccess::pflash_unified(*owned);
    }
    std::ifstream in(trace_path);
    for (std::string line; std::getline(in, line);) {
        if (!line.empty()) run.view_records.push_back(json::parse(line));
    }
    unlink(trace_path);
    unlink(path.c_str());
    if (!drafter_path.empty()) unlink(drafter_path.c_str());
    return run;
}

// "Line i: plain filler text here[ mark]\n" for i in 1..lines.
inline std::string unified_doc(int lines, const std::map<int, std::string> & marks,
                               const std::string & prefix = "Line ") {
    std::string out;
    for (int i = 1; i <= lines; ++i) {
        out += prefix + std::to_string(i) + ": plain filler text here";
        const auto it = marks.find(i);
        if (it != marks.end()) out += " " + it->second;
        out += "\n";
    }
    return out;
}

inline size_t unified_occurrences(const std::string & text, const std::string & needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

// Wants the kiwi line when the prompt asks KIWI?, the mango line when it asks MANGO?.
inline double unified_fruit_score(const std::string & segment, const std::string & prompt) {
    double score = 1.0;
    if (prompt.find("KIWI?") != std::string::npos && segment.find("kiwi") != std::string::npos) score += 50.0;
    if (prompt.find("MANGO?") != std::string::npos && segment.find("mango") != std::string::npos) score += 50.0;
    return score;
}

inline json unified_tool_call(const std::string & id, const std::string & name, const json & arguments) {
    return {{"id", id}, {"type", "function"}, {"function", {{"name", name}, {"arguments", arguments.dump()}}}};
}

// The error HttpServer's constructor throws with --pflash on (empty: it started), under the caller's environment.
inline std::string pflash_startup_error(bool remote_drafter, bool candidate_scores = true) {
    Tokenizer tokenizer;
    auto backend = std::make_unique<MockBackend>();
    backend->candidate_scores = candidate_scores;
    LuceEngine engine(std::move(backend));
    ServerConfig config;
    config.pflash = true;
    config.pflash_remote_drafter = remote_drafter;
    try {
        HttpServer server(engine, tokenizer, config);
    } catch (const std::runtime_error & e) {
        return e.what();
    }
    return "";
}

// The four lines of paragraph ``p`` of unified_paragraph_doc().
inline std::string unified_paragraph_lines(int p, const std::map<int, std::string> & marks) {
    std::string out;
    for (int i = 1; i <= 4; ++i) {
        out += "P" + std::to_string(p) + " line " + std::to_string(i) + ": filler text";
        const auto it = marks.find(p);
        if (i == 3 && it != marks.end()) out += " " + it->second;
        out += "\n";
    }
    return out;
}

// Paragraphs of four lines "P<p> line <i>: filler text[ mark]\n", each followed by a blank line; a mark goes on line
// 3 of its paragraph, and paragraph ``gap`` gets a second blank line.
inline std::string unified_paragraph_doc(int paragraphs, const std::map<int, std::string> & marks, int gap = -1) {
    std::string out;
    for (int p = 1; p <= paragraphs; ++p) {
        out += unified_paragraph_lines(p, marks);
        out += p == gap ? "\n\n" : "\n";
    }
    return out;
}

// ``served`` is a paged form of ``raw``: every served line is the next raw line, a marker for the raw lines it
// hides, or the one preamble, whose counts agree. "" when it holds, else what broke.
inline std::string unified_check_paged(const std::string & served, const std::string & raw) {
    const auto split = [] (const std::string & text) {
        std::vector<std::string> out;
        size_t at = 0;
        for (;;) {
            const size_t nl = text.find('\n', at);
            out.push_back(text.substr(at, nl == std::string::npos ? std::string::npos : nl - at));
            if (nl == std::string::npos) break;
            at = nl + 1;
        }
        if (!text.empty() && text.back() == '\n') out.pop_back();
        return out;
    };
    const auto raw_lines = split(raw);
    const std::string open = "[\xE2\x80\xA6 ";
    const std::string close = " not shown \xE2\x80\xA6]";
    size_t next = 0;
    int shown = 0;
    int preambles = 0;
    int said_shown = -1;
    int said_total = -1;
    for (const auto & line : split(served)) {
        if (line.rfind("[Server note: this ", 0) == 0) {
            ++preambles;
            const size_t counts = line.find("shortened: ");
            if (counts == std::string::npos ||
                std::sscanf(line.c_str() + counts + 11, "%d of %d", &said_shown, &said_total) != 2) {
                return "preamble: " + line;
            }
            continue;
        }
        if (line.rfind(open, 0) == 0 && line.size() > close.size() &&
            line.compare(line.size() - close.size(), close.size(), close) == 0) {
            next += (size_t) std::atoi(line.c_str() + open.size());
            continue;
        }
        if (next >= raw_lines.size() || line != raw_lines[next]) {
            return "served line '" + line + "' at raw line " + std::to_string(next);
        }
        ++next;
        ++shown;
    }
    if (next != raw_lines.size()) return "ended at raw line " + std::to_string(next) + " of " +
                                          std::to_string(raw_lines.size());
    if (preambles != 1 || said_shown != shown || said_total != (int) raw_lines.size()) {
        return "preamble says " + std::to_string(said_shown) + " of " + std::to_string(said_total) + ", served " +
               std::to_string(shown) + " of " + std::to_string(raw_lines.size());
    }
    return "";
}

// The content of the ``nth`` (0-based) message of ``role`` in a rendered Qwen prompt.
inline std::string unified_rendered_content(const std::string & text, const std::string & role, int nth) {
    const std::string open = "<|im_start|>" + role + "\n";
    size_t at = 0;
    for (int k = 0; k <= nth; ++k) {
        at = text.find(open, k == 0 ? 0 : at + 1);
        if (at == std::string::npos) return "";
    }
    const size_t begin = at + open.size();
    const size_t end = text.find("<|im_end|>", begin);
    return end == std::string::npos ? "" : text.substr(begin, end - begin);
}

struct PrefixSnapshotEngine final : BatchEngine {
    int max_restorable_tokens = 0;
    bool image_prefix_keys = false;
    bool supports_image_prefix_keys() const override { return image_prefix_keys; }
    bool prefix_checkpoint_restorable(PrefixStoreRef ref) const override {
        return max_restorable_tokens <= 0 || ref.tokens <= max_restorable_tokens;
    }
    int slot_count() const override { return 2; }
    int max_context() const override { return 2048; }
    bool supports_prefix_store() const override { return true; }
    bool prefix_store_in_backend_snapshots() const override { return true; }
    size_t estimate_prefix_store_bytes(int tokens) const override {
        return (size_t)tokens * 16;
    }
    bool token_is_eos(int32_t token) const override { return token == 2; }
    StepPlanLimits step_plan_limits(int) const override { return {2, 2, 4, 2}; }
    AdmitResult admit(uint64_t, const std::vector<int32_t> &, const SamplerCfg &) override {
        return {};
    }
    StepResult step(const StepPlan &) override { return {}; }
    void retire(int) override {}
};

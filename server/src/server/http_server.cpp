// HTTP server implementation.
//
// Core infrastructure: socket listen/accept, client threads, HTTP parsing,
// job queue, worker thread with SSE streaming and disconnect detection.

// On Windows, winsock2.h must be included BEFORE windows.h (which comes
// transitively via internal.h → http_server.h). Classic MSVC ordering.
#if defined(_WIN32)
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#if !defined(WIN32_LEAN_AND_MEAN)
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include "http_server.h"
#include "api_adapters.h"
#include "context_prune.h"
#include "image_input.h"
#include "engine/luce_engine.h"
#include "admission.h"
#include "admit_timing.h"
#include "common/platform_env.h"
#include "luce.h"
#include "common/batching/batch_engine.h"
#include "common/model_capabilities.h"
#include "response_error.h"
#include "sse_emitter.h"
#include "prompt_normalize.h"
#include "tool_hint.h"
#include "tool_parser.h"
#include "json_schema_grammar.h"
#include "pin_friendly_prompt.h"
#include "common/kv_rotation.h"
#include "common/kvflash_pflash_map.h"
#include "common/lora.h"
#include "common/sha1.h"
#include "pflash/pflash_drafter.h"
#include "pflash/pflash_selection.h"
#include "pflash/pflash_request_probe.h"
#include "pflash/pflash_seg_reranker.h"

#ifdef LUCE_HAS_CURL
#include <curl/curl.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <memory>
#include <climits>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <system_error>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

using luce::common::SocketHandle;

#if defined(_WIN32)
#include <io.h>
#include <sys/stat.h>
typedef long ssize_t;
#define MSG_NOSIGNAL   0
#define MSG_DONTWAIT   0
#define SHUT_RDWR      SD_BOTH
#define SHUT_WR        SD_SEND
#define socklen_t      int
#define poll(fds,nfds,timeout)  WSAPoll(fds,nfds,timeout)
// Replace fcntl(F_GETFL) / fcntl(F_SETFL, O_NONBLOCK) with ioctlsocket
static inline int sock_get_flags(SocketHandle fd) { (void)fd; return 0; /* stub */ }
static inline void sock_set_nonblock(SocketHandle fd) { u_long m = 1; ioctlsocket(fd, FIONBIO, &m); }
static inline void sock_set_block(SocketHandle fd) { u_long m = 0; ioctlsocket(fd, FIONBIO, &m); }
static inline void socket_close(SocketHandle fd) { closesocket(fd); }
#define SETSOCKOPT_CAST (const char *)
static inline const char* sock_strerror() {
    static thread_local char buf[64];
    // On Windows, use FormatMessage for WSA errors
    snprintf(buf, sizeof(buf), "WSA error %d", WSAGetLastError());
    return buf;
}
static inline int  sock_errno()          { return WSAGetLastError(); }
static inline bool sock_is_eintr (int e) { return e == WSAEINTR; }
static inline bool sock_is_eagain(int e) { return e == WSAEWOULDBLOCK; }
#else
#include <fcntl.h>
#include <sys/stat.h>
static inline int sock_get_flags(SocketHandle fd) { return fcntl(fd, F_GETFL, 0); }
static inline void sock_set_nonblock(SocketHandle fd) { int f = fcntl(fd, F_GETFL, 0); if (f >= 0) fcntl(fd, F_SETFL, f | O_NONBLOCK); }
static inline void sock_set_block(SocketHandle fd) { int f = fcntl(fd, F_GETFL, 0); if (f >= 0) fcntl(fd, F_SETFL, f & ~O_NONBLOCK); }
static inline void socket_close(SocketHandle fd) { ::close(fd); }
#define SETSOCKOPT_CAST  /* empty on POSIX */
#include <unistd.h>
static inline const char* sock_strerror() { return strerror(errno); }
static inline int  sock_errno()          { return errno; }
static inline bool sock_is_eintr (int e) { return e == EINTR; }
static inline bool sock_is_eagain(int e) { return e == EAGAIN || e == EWOULDBLOCK; }
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace luce::common {

// JSON for the wire. A string cut mid-character, or bytes a client sent that
// are not UTF-8, become U+FFFD instead of an exception: valid text is unchanged.
template <class Json>
static std::string wire_json(const Json & value) {
    return value.dump(-1, ' ', false, Json::error_handler_t::replace);
}

namespace {
constexpr auto kClientMonitorInterval = std::chrono::milliseconds(250);
constexpr auto kSseHeartbeatInterval = std::chrono::seconds(15);
constexpr auto kReadClosedProbeInterval = std::chrono::seconds(1);
constexpr char kSseHeartbeat[] = ": keep-alive\n\n";
// Retry-After on a --queue-limit refusal. The line moves as requests finish,
// so a caller with somewhere else to go goes now, and one without asks again
// soon instead of backing off for long.
constexpr int kQueueFullRetryAfterSeconds = 1;

// The whole value as a non-negative int, else `fallback` (also when unset).
int env_nonneg_int(const char * name, int fallback) {
    const char * v = std::getenv(name);
    if (!v || !*v) return fallback;
    char * end = nullptr;
    errno = 0;
    const long n = std::strtol(v, &end, 10);
    if (errno != 0 || *end != '\0' || n < 0 || n > INT_MAX) {
        std::fprintf(stderr, "[pc] ignoring %s=%s (want a non-negative integer); using %d\n",
                     name, v, fallback);
        return fallback;
    }
    return (int) n;
}
}

namespace http_detail {

bool validate_pflash_environment(std::string & error) {
    if (const char * raw = std::getenv("PFLASH_FAIL_CLOSED");
        raw && *raw && std::strcmp(raw, "0") != 0 && std::strcmp(raw, "1") != 0) {
        error = "PFLASH_FAIL_CLOSED must be 0 or 1";
        return false;
    }
    if (const char * raw = std::getenv("PFLASH_DRAFTER_SESSIONS"); raw && *raw) {
        errno = 0;
        char * end = nullptr;
        const long value = std::strtol(raw, &end, 10);
        if (errno == ERANGE || end == raw || *end != '\0' || value < 0) {
            error = "PFLASH_DRAFTER_SESSIONS must be an integer >= 0";
            return false;
        }
    }
    return true;
}

PeerSocketState inspect_peer_socket(SocketHandle fd) {
    struct pollfd pfd = {fd, POLLIN, 0};
#if defined(POLLRDHUP)
    pfd.events |= POLLRDHUP;
#endif

    int ret;
    do {
        ret = poll(&pfd, 1, 0);
    } while (ret < 0 && sock_is_eintr(sock_errno()));
    if (ret == 0) return PeerSocketState::Connected;
    if (ret < 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        return PeerSocketState::Disconnected;
    }
    bool read_closed = false;
#if defined(POLLRDHUP)
    read_closed = (pfd.revents & POLLRDHUP) != 0;
#endif
    if (!(pfd.revents & POLLIN)) {
        return read_closed ? PeerSocketState::ReadClosed
                           : PeerSocketState::Connected;
    }

    char byte = 0;
    const ssize_t n = recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return PeerSocketState::ReadClosed;
    if (n > 0) return PeerSocketState::Connected;
    const int error = sock_errno();
    return (sock_is_eintr(error) || sock_is_eagain(error))
        ? PeerSocketState::Connected
        : PeerSocketState::Disconnected;
}

bool sse_chunk_has_done(
        std::string & partial_line, const char * data, size_t size) {
    static constexpr char kDoneLine[] = "data: [DONE]";
    static constexpr size_t kDoneLineSize = sizeof(kDoneLine) - 1;

    bool found = false;
    for (size_t i = 0; i < size; ++i) {
        const char ch = data[i];
        if (ch == '\r' || ch == '\n') {
            found = found || partial_line == kDoneLine;
            partial_line.clear();
        } else if (partial_line.size() <= kDoneLineSize) {
            // One byte beyond the marker length is an overflow sentinel. It
            // prevents a non-terminal SSE line from growing without bound.
            partial_line.push_back(ch);
        }
    }
    return found;
}

HeartbeatSendResult try_send_sse_heartbeat(
        SocketHandle fd, size_t & offset) {
    constexpr size_t heartbeat_size = sizeof(kSseHeartbeat) - 1;
    if (offset > heartbeat_size) {
        offset = 0;
        return HeartbeatSendResult::Disconnected;
    }
    while (offset < heartbeat_size) {
        const ssize_t n = send(
            fd, kSseHeartbeat + offset, heartbeat_size - offset,
            MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n > 0) {
            offset += (size_t)n;
            continue;
        }
        if (n < 0) {
            const int error = sock_errno();
            if (sock_is_eintr(error)) continue;
            if (sock_is_eagain(error)) return HeartbeatSendResult::Retry;
        }
        offset = 0;
        return HeartbeatSendResult::Disconnected;
    }
    offset = 0;
    return HeartbeatSendResult::Complete;
}

PflashQueryWindow find_pflash_query_window(
        const std::vector<int32_t> & prompt,
        const std::vector<int32_t> & query,
        int max_tokens,
        int search_end,
        int search_begin,
        bool anchored) {
    PflashQueryWindow result;
    if (prompt.empty() || query.empty() || max_tokens < 1) return result;

    const int limit = search_end < 0
        ? (int) prompt.size()
        : (std::min)((int) prompt.size(), search_end);
    if (limit < 1 || search_begin < 0 || search_begin >= limit) return result;
    const int widest = (std::min)(max_tokens, (int) query.size());
    // For a short query, require all available tokens. For a normal query,
    // four matching suffix tokens are enough to tolerate a BPE boundary
    // difference without accidentally selecting a lone punctuation token.
    const int narrowest = (std::min)(4, widest);
    // A configured semantic boundary is the exact content end. Shorten only
    // the suffix width there; accepting an earlier occurrence would silently
    // turn a failed latest-user mapping into preceding context.
    if (search_end >= 0 && anchored) {
        const int bounded_widest = (std::min)(widest, limit - search_begin);
        for (int width = bounded_widest; width >= narrowest; --width) {
            const auto query_begin = query.end() - width;
            if (std::equal(query_begin, query.end(),
                           prompt.begin() + limit - width)) {
                result.end = limit;
                result.tokens = width;
                return result;
            }
        }
        return result;
    }
    // Unanchored: the latest occurrence of the (suffix-trimmed) query inside
    // [search_begin, limit). An explicit query may sit before trailing
    // instructions, so it is not required to end at the content boundary.
    // Its last token may also merge with what follows it in the prompt
    // (trailing whitespace before a newline), so up to two trailing query
    // tokens may be dropped; the untrimmed query is always preferred.
    const int floor = (std::max)(0, search_begin);
    const int max_trailing = (std::min)(2, (int) query.size() - narrowest);
    for (int drop = 0; drop <= max_trailing; ++drop) {
        const auto query_end = query.end() - drop;
        const int available = (int) query.size() - drop;
        const int drop_widest = (std::min)(max_tokens, available);
        for (int width = drop_widest; width >= narrowest; --width) {
            const auto query_begin = query_end - width;
            for (int end = limit; end - width >= floor; --end) {
                if (std::equal(query_begin, query_end,
                               prompt.begin() + end - width)) {
                    result.end = end;
                    result.tokens = width;
                    result.trailing_trimmed = drop;
                    return result;
                }
            }
        }
    }
    return result;
}

PflashQueryWindow pflash_tail_query_window(
        const std::vector<int32_t> & prompt,
        int max_tokens,
        int query_end,
        int query_begin) noexcept {
    PflashQueryWindow result;
    if (prompt.empty() || max_tokens < 1) return result;
    result.end = query_end < 0
        ? static_cast<int>(prompt.size())
        : query_end;
    if (result.end < 1 || result.end > static_cast<int>(prompt.size()) ||
        query_begin < 0 || query_begin >= result.end) {
        return {};
    }
    result.tokens = (std::min)(max_tokens, result.end - query_begin);
    return result;
}

PFlashTokenSpan pflash_decoded_text_span(
        const Tokenizer & tokenizer,
        const std::vector<int32_t> & prompt,
        int begin,
        int end,
        const std::string & needle) {
    if (needle.empty() || begin < 0 || end <= begin ||
        end > (int) prompt.size()) {
        return {-1, -1};
    }
    std::string decoded;
    std::vector<size_t> offsets;
    offsets.reserve((size_t)(end - begin));
    for (int index = begin; index < end; ++index) {
        offsets.push_back(decoded.size());
        decoded += tokenizer.token_text(prompt[(size_t) index]);
    }
    const size_t pos = decoded.rfind(needle);
    if (pos == std::string::npos) {
        return {-1, -1};
    }
    const size_t needle_end = pos + needle.size();
    int first = begin;
    while (first + 1 < end && offsets[(size_t)(first + 1 - begin)] <= pos) {
        ++first;
    }
    int after = first;
    while (after < end && offsets[(size_t)(after - begin)] < needle_end) {
        ++after;
    }
    return {first, after};
}


PflashInstructionMessagePlan plan_pflash_instruction_messages(
        const std::vector<ChatMessage> & messages) {
    PflashInstructionMessagePlan plan;
    for (size_t index = 0; index < messages.size(); ++index) {
        const auto & message = messages[index];
        const bool instruction_role =
            message.role == "system" || message.role == "developer";
        // A blank instruction has nothing to keep (Qwen's template drops it).
        if (instruction_role && !python_strip(message.content).empty()) {
            plan.instruction_messages.push_back(index);
        }
    }
    return plan;
}


std::vector<PFlashTokenSpan> canonicalize_pflash_token_spans(
        std::vector<PFlashTokenSpan> spans) {
    std::sort(spans.begin(), spans.end(), [] (
            const PFlashTokenSpan & left,
            const PFlashTokenSpan & right) {
        return left.begin < right.begin ||
            (left.begin == right.begin && left.end < right.end);
    });
    std::vector<PFlashTokenSpan> result;
    for (const PFlashTokenSpan & span : spans) {
        if (!result.empty() && span.begin <= result.back().end) {
            result.back().end = std::max(result.back().end, span.end);
        } else {
            result.push_back(span);
        }
    }
    return result;
}

std::string pflash_token_fingerprint(
        const std::vector<int32_t> & ids) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (int32_t token : ids) {
        const uint32_t value = static_cast<uint32_t>(token);
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= static_cast<uint8_t>(value >> shift);
            hash *= UINT64_C(1099511628211);
        }
    }

    char encoded[17];
    std::snprintf(encoded, sizeof(encoded), "%016llx",
                  static_cast<unsigned long long>(hash));
    return encoded;
}

int pflash_kept_tokens(
        int input_tokens,
        int chunk_size,
        int query_begin,
        int query_end,
        const std::vector<PFlashTokenSpan> & kept_spans,
        bool query_suffix_structural) noexcept {
    if (input_tokens <= 0 || chunk_size <= 0) return 0;
    int kept = 0;
    for (int begin = 0; begin < input_tokens; begin += chunk_size) {
        const int end = (std::min)(input_tokens, begin + chunk_size);
        if (luce::pflash::pflash_chunk_is_structurally_required(
                begin, end, query_begin, query_end, input_tokens,
                kept_spans, query_suffix_structural)) {
            kept += end - begin;
        }
    }
    return kept;
}

double pflash_effective_keep_ratio(
        int input_tokens, int kept_tokens, double keep_ratio) noexcept {
    if (input_tokens <= 0 || !std::isfinite(keep_ratio) || keep_ratio <= 0.0) {
        return keep_ratio;
    }
    const int kept = (std::max)(0, (std::min)(kept_tokens, input_tokens));
    // One token of slack so flooring the budget never lands below `kept`.
    const double budget =
        (double) kept + keep_ratio * (double) (input_tokens - kept) + 1.0;
    return (std::min)(1.0, budget / (double) input_tokens);
}

bool pflash_has_tool_activity(const json & tools,
                              const std::vector<ChatMessage> & messages) noexcept {
    if ((tools.is_array() || tools.is_object()) && !tools.empty()) return true;
    for (const auto & message : messages) {
        if (message.role == "tool" || message.role == "function") return true;
        if (!message.tool_calls.empty()) return true;
    }
    return false;
}

PflashRestorablePrefix pflash_restorable_prefix(
        int ram_tokens, bool disk_enabled, int disk_tokens) noexcept {
    const int ram = (std::max)(0, ram_tokens);
    const int disk = disk_enabled ? (std::max)(0, disk_tokens) : 0;
    if (disk > ram) return {disk, "disk"};
    return {ram, ram > 0 ? "ram" : "none"};
}

int pflash_span_tokens_within(
        const std::vector<PFlashTokenSpan> & spans, int begin, int end) noexcept {
    int tokens = 0;
    for (const auto & span : spans) {
        const int lo = (std::max)(span.begin, begin);
        const int hi = (std::min)(span.end, end);
        if (hi > lo) tokens += hi - lo;
    }
    return tokens;
}

std::vector<PFlashTokenSpan> pflash_complement_token_spans(
        const std::vector<PFlashTokenSpan> & spans, int n) {
    std::vector<PFlashTokenSpan> out;
    int at = 0;
    for (const auto & span : spans) {
        const int begin = (std::max)(0, (std::min)(span.begin, n));
        const int end = (std::max)(0, (std::min)(span.end, n));
        if (begin > at) out.push_back({at, begin});
        at = (std::max)(at, end);
    }
    if (at < n) out.push_back({at, n});
    return out;
}

bool pflash_fail_closed_from_env() noexcept {
    const char * value = std::getenv("PFLASH_FAIL_CLOSED");
    return value != nullptr && *value && std::strcmp(value, "0") != 0;
}

std::string pflash_failure_reason(const std::string & error,
                                  const std::string & detail) {
    const auto has = [](const std::string & text, const char * needle) {
        return text.find(needle) != std::string::npos;
    };
    if (has(detail, "non-finite") || has(error, "non-finite")) return "nonfinite_scores";
    if (has(error, "remote PFlash drafter")) return "remote_drafter";
    if (has(error, "PFlash compression failed")) return "compress_failed";
    if (has(error, "target-token ceiling")) return "ceiling_exceeded";
    if (has(error, "mapping failed") || has(error, "boundary") ||
        has(error, "normalization failed")) return "mapping_failed";
    if (has(error, "PFlash strict selection") || has(error, "PFlash query head") ||
        has(error, "PFlash region plan")) return "selection_failed";
    return "other";
}

bool pflash_failure_is_config_error(const std::string & error) {
    // Deterministic for every request of the run (a bad PFLASH_* setting) or
    // a request contract the raw prompt cannot honour: falling back would
    // hide the misconfiguration behind a counter.
    return error.rfind("invalid PFlash strict selection config", 0) == 0 ||
           error.rfind("PFlash pflash_required needs strict budget selection", 0) == 0;
}

PflashFallbackDecision pflash_fallback_decision(
        const std::string & error, bool fail_closed, int raw_prompt_tokens,
        int max_output, int max_ctx) {
    PflashFallbackDecision decision;
    if (fail_closed) {
        decision.refused = "fail_closed";
    } else if (pflash_failure_is_config_error(error)) {
        decision.refused = "config_error";
    } else if (effective_prompt_overflows(raw_prompt_tokens, -1, max_output, max_ctx)) {
        // The admission an uncompressed request gets (validate_request_context /
        // prepare_prompt): the raw prompt plus the reply budget within max_ctx.
        decision.refused = "raw_exceeds_max_ctx";
    } else {
        decision.fallback = true;
    }
    return decision;
}

}  // namespace http_detail

static std::string context_overflow_message(int max_ctx, int prompt_tokens, int max_output) {
    const int requested_tokens = prompt_tokens + max_output;
    return "This model's maximum context length is " + std::to_string(max_ctx) +
           " tokens. However, you requested " + std::to_string(requested_tokens) +
           " tokens (" + std::to_string(prompt_tokens) + " in the messages, " +
           std::to_string(max_output) +
           " in the completion). Please reduce the length of the messages or completion.";
}

static bool prompt_ends_in_open_think(const std::string & prompt,
                                      const std::string & arch = {}) {
    static constexpr const char * kThinkOpen = "<think>";
    static constexpr size_t kThinkOpenLen = 7;
    static constexpr const char * kNemoThinkOpen = "[THINK]";
    static constexpr size_t kNemoThinkOpenLen = 7;
    size_t end = prompt.size();
    while (end > 0) {
        char c = prompt[end - 1];
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t') break;
        --end;
    }
    if (end >= kThinkOpenLen &&
        prompt.compare(end - kThinkOpenLen, kThinkOpenLen, kThinkOpen) == 0) {
        return true;
    }
    // Gemma 4 names its thinking channel. The prompt leaves it open after a
    // tool result; the closed one of a turn without thinking ends in
    // <channel|>.
    static constexpr char kGemmaThinkOpen[] = "<|channel>thought";
    static constexpr size_t kGemmaThinkOpenLen = sizeof(kGemmaThinkOpen) - 1;
    if (arch == "gemma4" && end >= kGemmaThinkOpenLen &&
        prompt.compare(end - kGemmaThinkOpenLen, kGemmaThinkOpenLen, kGemmaThinkOpen) == 0) {
        return true;
    }
    return arch == "nemochonk" && end >= kNemoThinkOpenLen &&
           prompt.compare(end - kNemoThinkOpenLen, kNemoThinkOpenLen, kNemoThinkOpen) == 0;
}

// ─── piecewise keep-ratio curve ─────────────────────────────────────────

static float pflash_keep_ratio(const ServerConfig & cfg, int n_tokens) {
    if (cfg.pflash_curve.empty()) return cfg.pflash_keep_ratio;
    const auto & curve = cfg.pflash_curve;
    if (n_tokens <= curve.front().first) return curve.front().second;
    if (n_tokens >= curve.back().first)  return curve.back().second;
    for (size_t i = 0; i + 1 < curve.size(); ++i) {
        if (n_tokens <= curve[i + 1].first) {
            float t = (float)(n_tokens - curve[i].first) /
                      (float)(curve[i + 1].first - curve[i].first);
            return curve[i].second + t * (curve[i + 1].second - curve[i].second);
        }
    }
    return curve.back().second;
}

namespace http_detail {

float resolve_pflash_keep_ratio(float configured_ratio,
                                const std::string & session_id,
                                const HttpServerSessions & sessions) {
    // A session adapts from the configured (curve) ratio: until its first
    // acceptance feedback it keeps that ratio, afterwards the controller's.
    return session_id.empty()
        ? configured_ratio
        : sessions.get_keep_ratio(session_id, configured_ratio);
}

bool ends_with_tool_result(const std::vector<ChatMessage> & messages) {
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (it->role == "system") continue;
        return it->role == "tool" || it->role == "function";
    }
    return false;
}

bool canonical_turn_matches_checkpoint(
        const std::vector<int32_t> & prompt,
        const std::vector<int32_t> & completed_turn,
        int checkpoint) {
    return checkpoint > 0 && checkpoint <= (int) prompt.size() &&
           checkpoint < (int) completed_turn.size() &&
           std::equal(prompt.begin(), prompt.begin() + checkpoint,
                      completed_turn.begin());
}

bool canonical_assistant_content(
        const std::string & generation_prompt,
        const std::string & sentinel_rendered,
        const std::string & sentinel,
        const std::string & generated_text,
        std::string & content) {
    const size_t pos = sentinel_rendered.find(sentinel);
    if (pos == std::string::npos ||
        sentinel_rendered.find(sentinel, pos + 1) != std::string::npos) {
        return false;
    }
    const std::string assistant_head = sentinel_rendered.substr(0, pos);
    if (generation_prompt.compare(0, assistant_head.size(), assistant_head) != 0) {
        return false;
    }
    content = generation_prompt.substr(assistant_head.size()) + generated_text;
    return true;
}

}  // namespace http_detail

// ─── curl helpers for upstream proxy ─────────────────────────────────────
#ifdef LUCE_HAS_CURL

struct CurlWriteCtx {
    bool streaming;
    bool first_chunk;
    bool chat_rewrite;   // rewrite completions → chat format
    std::string buffer;  // accumulates non-streaming response
    std::string sse_partial_line;
    std::string response_id;
    std::string model;
    std::function<bool(const void *, size_t)> send_bytes;
    std::function<void()> stop_stream;
    std::function<bool()> cancelled;
};

static size_t curl_write_passthrough(char * ptr, size_t size, size_t nmemb, void * userdata) {
    size_t total = size * nmemb;
    auto * ctx = static_cast<CurlWriteCtx *>(userdata);
    if (ctx->streaming) {
        if (http_detail::sse_chunk_has_done(
                ctx->sse_partial_line, ptr, total)) {
            ctx->stop_stream();
        }
        if (!ctx->send_bytes(ptr, total)) return 0;
    } else {
        ctx->buffer.append(ptr, total);
    }
    return total;
}

static size_t curl_write_rewrite(char * ptr, size_t size, size_t nmemb, void * userdata) {
    size_t total = size * nmemb;
    auto * ctx = static_cast<CurlWriteCtx *>(userdata);

    if (!ctx->streaming) {
        ctx->buffer.append(ptr, total);
        return total;
    }

    // Streaming: rewrite completions SSE chunks → chat completions format.
    ctx->buffer.append(ptr, total);
    std::string & buf = ctx->buffer;
    size_t pos = 0;
    while (true) {
        size_t nl = buf.find('\n', pos);
        if (nl == std::string::npos) break;
        std::string line = buf.substr(pos, nl - pos);
        pos = nl + 1;
        if (line.empty() || line == "\r") {
            std::string out = "\n";
            if (!ctx->send_bytes(out.data(), out.size())) return 0;
            continue;
        }
        if (line.size() > 0 && line.back() == '\r') line.pop_back();
        if (line.rfind("data: ", 0) != 0) {
            line += "\n";
            if (!ctx->send_bytes(line.data(), line.size())) return 0;
            continue;
        }
        std::string payload = line.substr(6);
        if (payload == "[DONE]") {
            std::string out = "data: [DONE]\n\n";
            ctx->stop_stream();
            if (!ctx->send_bytes(out.data(), out.size())) return 0;
            continue;
        }
        try {
            auto j = json::parse(payload);
            j["object"] = "chat.completion.chunk";
            if (j.contains("choices") && j["choices"].is_array()) {
                for (auto & c : j["choices"]) {
                    json delta;
                    if (ctx->first_chunk) {
                        delta["role"] = "assistant";
                        ctx->first_chunk = false;
                    }
                    if (c.contains("text")) {
                        delta["content"] = c["text"];
                        c.erase("text");
                    }
                    c["delta"] = delta;
                    c.erase("index"); // re-add below
                    if (!c.contains("index")) c["index"] = 0;
                }
            }
            std::string out = "data: " + j.dump() + "\n\n";
            if (!ctx->send_bytes(out.data(), out.size())) return 0;
        } catch (...) {
            std::string out = line + "\n";
            if (!ctx->send_bytes(out.data(), out.size())) return 0;
        }
    }
    buf.erase(0, pos);
    return total;
}

static json rewrite_completions_to_chat(const json & comp_resp) {
    json chat_resp;
    chat_resp["id"] = comp_resp.value("id", "");
    chat_resp["object"] = "chat.completion";
    chat_resp["created"] = comp_resp.value("created", 0);
    chat_resp["model"] = comp_resp.value("model", "");
    if (comp_resp.contains("usage")) chat_resp["usage"] = comp_resp["usage"];
    json choices = json::array();
    if (comp_resp.contains("choices") && comp_resp["choices"].is_array()) {
        for (const auto & c : comp_resp["choices"]) {
            json choice;
            choice["index"] = c.value("index", 0);
            choice["finish_reason"] = c.value("finish_reason", "stop");
            json msg = {{"role", "assistant"}, {"content", c.value("text", "")}};
            choice["message"] = msg;
            choices.push_back(choice);
        }
    }
    chat_resp["choices"] = choices;
    return chat_resp;
}

static int curl_progress_cancelled(
        void * userdata, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
    auto * ctx = static_cast<CurlWriteCtx *>(userdata);
    return ctx->cancelled && ctx->cancelled() ? 1 : 0;
}

static bool curl_forward(const std::string & url,
                         const std::string & api_key, const json & body,
                         bool streaming, bool rewrite_to_chat,
                         const std::string & response_id,
                         const std::string & model,
                         std::function<bool(const void *, size_t)> send_bytes,
                         std::function<void()> stop_stream,
                         std::function<bool()> cancelled) {
    CURL * curl = curl_easy_init();
    if (!curl) return false;

    std::string body_str = wire_json(body);

    struct curl_slist * headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    if (!api_key.empty()) {
        std::string auth = "Authorization: Bearer " + api_key;
        headers = curl_slist_append(headers, auth.c_str());
    }

    CurlWriteCtx ctx;
    ctx.streaming = streaming;
    ctx.first_chunk = true;
    ctx.chat_rewrite = rewrite_to_chat;
    ctx.response_id = response_id;
    ctx.model = model;
    ctx.send_bytes = std::move(send_bytes);
    ctx.stop_stream = std::move(stop_stream);
    ctx.cancelled = std::move(cancelled);

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body_str.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, (long)body_str.size());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 3600L);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &ctx);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, curl_progress_cancelled);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &ctx);

    if (rewrite_to_chat) {
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_rewrite);
    } else {
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_passthrough);
    }

    CURLcode res = curl_easy_perform(curl);
    ctx.stop_stream();  // before a buffered response goes out below

    bool response_sent = true;
    if (!streaming && res == CURLE_OK) {
        // Non-streaming: send accumulated response.
        if (rewrite_to_chat) {
            try {
                json resp = json::parse(ctx.buffer);
                json chat_resp = rewrite_completions_to_chat(resp);
                std::string out = chat_resp.dump();
                std::string http =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json\r\n"
                    "Content-Length: " + std::to_string(out.size()) + "\r\n"
                    "\r\n" + out;
                response_sent = ctx.send_bytes(http.data(), http.size());
            } catch (...) {
                std::string http =
                    "HTTP/1.1 502 Bad Gateway\r\n"
                    "Content-Type: application/json\r\n"
                    "\r\n{\"error\":\"upstream response parse failed\"}";
                response_sent = ctx.send_bytes(http.data(), http.size());
            }
        } else {
            std::string http =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: " + std::to_string(ctx.buffer.size()) + "\r\n"
                "\r\n" + ctx.buffer;
            response_sent = ctx.send_bytes(http.data(), http.size());
        }
    }

    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    return res == CURLE_OK && response_sent;
}
#endif // LUCE_HAS_CURL

// ─── /props constants ───────────────────────────────────────────────────
//
// SERVER_NAME / SERVER_VERSION mirror the Python server's identity strings
// so cross-server consumers (autotune, dashboards) see a stable
// `build_info` shape. Bump PROPS_SCHEMA on breaking changes only:
//   - field renamed
//   - field removed
//   - existing field's semantics change (units, nullability, type)
// Do NOT bump for additive changes (new fields, new sections).
static constexpr int  kPropsSchema  = 3;
static constexpr char kServerName[] = "luce-dflash";
#ifndef LUCE_SERVER_VERSION
#define LUCE_SERVER_VERSION "0.0.0+cpp"
#endif

// API endpoint registry served by /props. Keep in sync with the route
// handlers in handle_client() and route_request().
static const std::vector<std::string> kApiEndpoints = {
    "GET /health",
    "GET /props",
    "GET /status",
    "GET /status/events",
    "GET /status/json",
    "GET /v1/cache/entries",
    "GET /v1/models",
    "POST /v1/cache/clear",
    "POST /v1/chat/completions",
    "POST /v1/messages",
    "POST /v1/messages/count_tokens",
    "POST /v1/responses",
};

// ─── Utilities ──────────────────────────────────────────────────────────

static std::string generate_id(const char * prefix) {
    static std::atomic<uint64_t> counter{0};
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s_%016llx",
                  prefix, (unsigned long long)counter.fetch_add(1));
    return buf;
}

static size_t json_array_size(const json & value) {
    return value.is_array() ? value.size() : 0;
}

int resolve_max_output_tokens_ceiling(
        int default_max_tokens, int complex_problem_max_tokens,
        int max_ctx, bool cli_set_default_max_tokens) {
    int ceiling = default_max_tokens;
    if (!cli_set_default_max_tokens && complex_problem_max_tokens > ceiling) {
        ceiling = complex_problem_max_tokens;
    }
    if (max_ctx > 0 && ceiling > max_ctx) {
        ceiling = max_ctx;
    }
    return ceiling;
}

void resolve_request_max_output(
        const json & body, const ServerConfig & config, ParsedRequest & req) {
    // Accept the output-token names used by each supported API dialect.
    // Default when the client omits all three: --default-max-tokens, so
    // thinking-budget requests that omit max_tokens keep headroom for the
    // visible reply after thinking.
    req.max_output = resolve_max_output_tokens(body, config.default_max_tokens);
    req.max_output_from_client = resolve_max_output_tokens(body, 0) > 0;
    // Spec §4.4: clamp request max_tokens to the server's combined ceiling
    // (card complex_problem_max_tokens when higher than default_max_tokens,
    // explicit --default-max-tokens cap, bounded by max_ctx).
    const int ceiling = config.effective_max_output_ceiling();
    if (req.max_output > ceiling) {
        std::fprintf(stderr,
            "[server] max_tokens=%d clamped to max_output_tokens_ceiling=%d\n",
            req.max_output, ceiling);
        req.max_output = ceiling;
    }
}

int resolve_max_output_tokens(const json & body, int default_max_tokens) {
    // OpenAI-compatible clients (e.g. PocketPal's "Unlimited") send
    // max_completion_tokens: -1 to mean "no explicit limit"; 0 is also
    // invalid as a budget. Treat non-positive values as unset so they
    // fall back to the server default instead of yielding zero tokens.
    //
    // Explicit JSON nulls represent unset optional fields (the OpenAI API
    // default) and continue to lower-priority aliases or default_max_tokens.
    // Malformed non-null types on the selected alias throw json::type_error
    // so route_request can reject them with a 400.
    for (const char * key : {"max_tokens", "max_output_tokens", "max_completion_tokens"}) {
        const auto it = body.find(key);
        if (it == body.end() || it->is_null()) {
            continue;
        }
        if (it->is_number_unsigned()) {
            const uint64_t uval = it->get<uint64_t>();
            if (uval > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                return std::numeric_limits<int>::max();
            }
            if (uval == 0) {
                return default_max_tokens;
            }
            return static_cast<int>(uval);
        } else if (it->is_number_float()) {
            const double fval = it->get<double>();
            if (!std::isfinite(fval)) {
                throw json::type_error::create(
                    302, "type must be finite number, but is non-finite", &(*it));
            }
            if (fval <= 0.0) {
                return default_max_tokens;
            }
            if (fval > static_cast<double>(std::numeric_limits<int>::max())) {
                return std::numeric_limits<int>::max();
            }
            if (std::floor(fval) != fval) {
                throw json::type_error::create(
                    302, "type must be integer, but is fractional number", &(*it));
            }
            return static_cast<int>(fval);
        } else {
            const int64_t raw_value = it->get<int64_t>();
            if (raw_value <= 0) {
                return default_max_tokens;
            }
            if (raw_value > std::numeric_limits<int>::max()) {
                return std::numeric_limits<int>::max();
            }
            return static_cast<int>(raw_value);
        }
    }
    return default_max_tokens;
}


AgentTurnCacheChoice resolve_agent_turn_cache(
        std::optional<bool> requested, bool single_sequence,
        int prefix_cache_slots) {
    const char * unsupported =
        !single_sequence
            ? "--agent-turn-cache is not yet supported with "
              "--paged-attention or --max-concurrency"
        : prefix_cache_slots <= 0
            ? "--agent-turn-cache requires an enabled inline prefix cache"
            : nullptr;
    if (!requested) return {unsupported == nullptr, nullptr};
    if (*requested && unsupported) return {false, unsupported};
    return {*requested, nullptr};
}

const std::vector<int32_t> & ppp_tool_prefix_source(
        bool compressed, const std::vector<int32_t> & request_tokens,
        const std::vector<int32_t> & served_tokens) {
    return compressed ? request_tokens : served_tokens;
}

static const json * non_null_request_field(const json & body, const char * name) {
    const auto it = body.find(name);
    return it == body.end() || it->is_null() ? nullptr : &*it;
}

// Sampler parameters. When the request omits a value, fall back to the
// model card's sampling defaults (spec §3.3); when the card doesn't
// supply one either, use the hard-coded default. A greedy card's values
// apply only to a request that sets a temperature above 0.
SamplerCfg parse_request_sampler(const json & body,
                                 const SamplingDefaults & defaults) {
    // OpenAI-compatible sampling options accept explicit null as omission.
    const auto nullable_float = [&body](const char * name, float fallback) {
        const auto * value = non_null_request_field(body, name);
        return value ? value->get<float>() : fallback;
    };
    const auto nullable_int = [&body](const char * name, int fallback) {
        const auto * value = non_null_request_field(body, name);
        return value ? value->get<int>() : fallback;
    };
    SamplerCfg sampler;
    sampler.temp = nullable_float(
        "temperature",
        defaults.has_temperature && !defaults.greedy ? defaults.temperature : 0.0f);
    const bool card = !defaults.greedy || sampler.temp > 0.0f;
    sampler.top_p = nullable_float(
        "top_p", card && defaults.has_top_p ? defaults.top_p : 1.0f);
    sampler.top_k = nullable_int(
        "top_k", card && defaults.has_top_k ? defaults.top_k : 0);
    const json * min_p_field = non_null_request_field(body, "min_p");
    if (!min_p_field && body.contains("extra_body") && body["extra_body"].is_object()) {
        min_p_field = non_null_request_field(body["extra_body"], "min_p");
    }
    sampler.min_p = std::max(0.0f, min_p_field
        ? min_p_field->get<float>()
        : (card && defaults.has_min_p ? defaults.min_p : 0.0f));
    if (const auto * seed = non_null_request_field(body, "seed")) {
        sampler.seed = seed->get<uint64_t>();
        sampler.has_seed = true;
    }

    // OpenAI-style additive penalties.
    sampler.freq_pen = nullable_float("frequency_penalty", 0.0f);
    sampler.pres_pen = nullable_float(
        "presence_penalty",
        card && defaults.has_presence_penalty ? defaults.presence_penalty : 0.0f);
    // HuggingFace-style multiplicative repetition penalty (also used by
    // vLLM, llama.cpp, etc.). Accepts both "repetition_penalty" and the
    // shorter "rep_pen" for daemon compatibility.
    const json * rep_pen = non_null_request_field(body, "repetition_penalty");
    if (!rep_pen) rep_pen = non_null_request_field(body, "rep_pen");
    sampler.rep_pen = rep_pen
        ? rep_pen->get<float>()
        : (card && defaults.has_repetition_penalty
               ? defaults.repetition_penalty
               : 1.0f);
    if (const auto * window = non_null_request_field(body, "rep_window")) {
        sampler.rep_window = window->get<int>();
    }
    return sampler;
}

void apply_no_thinking_sampler_defaults(const json & body,
                                        const SamplingDefaults & no_thinking,
                                        SamplerCfg & sampler) {
    // Mirrors the body-key checks in parse_request_sampler: only backfill a
    // field the request left unset, and only when the card actually
    // supplied a no-thinking value for it. A greedy card backfills only a
    // request that samples.
    if (no_thinking.greedy && !(sampler.temp > 0.0f)) return;
    if (no_thinking.has_temperature && !non_null_request_field(body, "temperature")) {
        sampler.temp = no_thinking.temperature;
    }
    if (no_thinking.has_top_p && !non_null_request_field(body, "top_p")) {
        sampler.top_p = no_thinking.top_p;
    }
    if (no_thinking.has_top_k && !non_null_request_field(body, "top_k")) {
        sampler.top_k = no_thinking.top_k;
    }
    if (no_thinking.has_min_p) {
        const bool min_p_set = non_null_request_field(body, "min_p") != nullptr ||
            (body.contains("extra_body") && body["extra_body"].is_object() &&
             non_null_request_field(body["extra_body"], "min_p") != nullptr);
        if (!min_p_set) sampler.min_p = (std::max)(0.0f, no_thinking.min_p);
    }
    if (no_thinking.has_presence_penalty &&
        !non_null_request_field(body, "presence_penalty")) {
        sampler.pres_pen = no_thinking.presence_penalty;
    }
    if (no_thinking.has_repetition_penalty &&
        !non_null_request_field(body, "repetition_penalty") &&
        !non_null_request_field(body, "rep_pen")) {
        sampler.rep_pen = no_thinking.repetition_penalty;
    }
}

json require_messages_array(const json & body) {
    if (!body.contains("messages") || !body["messages"].is_array() ||
        body["messages"].empty()) {
        throw std::invalid_argument("messages must be a non-empty array");
    }
    return body["messages"];
}


static const json * find_tool_function(const json & tools,
                                       const std::string & name) {
    if (!tools.is_array() || name.empty()) return nullptr;
    for (const auto & tool : tools) {
        const json * fn = tool_function_object(tool);
        if (fn && tool_json_string(*fn, "name") == name) return fn;
    }
    return nullptr;
}

static std::string first_tool_parameter_name(const json & function_def) {
    json params = json::object();
    if (function_def.is_object()) {
        const auto it = function_def.find("parameters");
        if (it != function_def.end() && it->is_object()) params = *it;
    }
    if (params.contains("required") && params["required"].is_array()) {
        for (const auto & name : params["required"]) {
            if (name.is_string()) return name.get<std::string>();
        }
    }
    if (params.contains("properties") && params["properties"].is_object()) {
        for (const auto & item : params["properties"].items()) {
            return item.key();
        }
    }
    return "";
}

// The unique tool in `tools` whose function name is a non-empty string,
// ignoring null/malformed entries. Returns nullptr when zero or >1 valid
// tools exist.
static const json * named_singleton_function(const json & tools) {
    if (!tools.is_array()) return nullptr;
    const json * only = nullptr;
    for (const auto & tool : tools) {
        const json * fn = tool_function_object(tool);
        if (!fn || tool_json_string(*fn, "name").empty()) continue;
        if (only) return nullptr;
        only = fn;
    }
    return only;
}

static const json * select_stall_recovery_function(const json & tools,
                                                   const json & tool_choice) {
    if (!tools.is_array() || tools.empty()) return nullptr;

    if (tool_choice.is_object() && tool_choice.contains("function") &&
        tool_choice["function"].is_object()) {
        const std::string forced_name =
            tool_json_string(tool_choice["function"], "name");
        // If the request forced a concrete function, recovery must honor it;
        // falling back to terminal here would synthesize invalid tool XML.
        return find_tool_function(tools, forced_name);
    }

    if (tool_choice.is_string() && tool_choice.get<std::string>() == "required") {
        if (const json * only = named_singleton_function(tools)) return only;
    }

    if (const json * terminal = find_tool_function(tools, "terminal")) {
        return terminal;
    }
    return named_singleton_function(tools);
}

std::string build_stall_tool_prefix(const json & tools,
                                    const json & tool_choice) {
    const json * function_def =
        select_stall_recovery_function(tools, tool_choice);
    if (!function_def) return "\n<function=";

    const std::string name = tool_json_string(*function_def, "name");
    if (name.empty()) return "\n<function=";

    std::string prefix = "\n<function=" + name + ">\n";
    std::string param = first_tool_parameter_name(*function_def);
    if (!param.empty()) {
        prefix += "<parameter=" + param + ">\n";
    }
    return prefix;
}

// The codec of the model's family. It renders the prompt unless a Jinja
// template does; its request rules (the reasoning controls) hold either way.
static std::unique_ptr<ChatCodec> model_chat_codec(const ServerConfig & config) {
    if (!config.chat_codec.empty()) return make_chat_codec(config.chat_codec);
    if (!config.card_chat_codec.empty()) return make_chat_codec(config.card_chat_codec);
    return make_chat_codec(default_chat_codec_for_arch(config.arch.empty() ? "qwen35" : config.arch));
}

// Build the /props response body.
//
// Non-static so unit tests can call it directly (declared in http_server.h).
json build_props_body(const ServerConfig & config,
                      const PrefixCache & prefix_cache,
                      const ToolMemory & tool_memory) {
    // The Qwen and DeepSeek families reason and call tools, through their codecs.
    const bool is_qwen = (config.arch.rfind("qwen", 0) == 0);
    const auto codec = model_chat_codec(config);
    const bool reasoning_supported = codec != nullptr;
    const bool speculative_supported = is_qwen;
    const bool tools_supported = codec != nullptr;

    auto pcs  = prefix_cache.stats();
    auto pcfs = prefix_cache.full_stats();
    auto tms  = tool_memory.stats();

    const bool pflash_enabled =
        (config.pflash);
    // speculative_mode reports the *active* path, not arch capability. A
    // Qwen-family model started without --ddtree has the capability but no
    // active speculative decode, so it must report "off" — otherwise clients
    // see `speculative_mode == "dflash"` paired with `speculative.enabled ==
    // false` and the two contradict (codex review feedback on 8d6ff04).
    std::string speculative_mode;
    if (pflash_enabled)                    speculative_mode = "pflash";
    else if (config.speculative_enabled)   speculative_mode = "dflash";
    else                                   speculative_mode = "off";

    // Spec §4.2: the five-tier vocabulary (low | medium | high | x-high | max)
    // all activate the phase-1 envelope. Advertise the full set when the
    // arch supports reasoning so clients can negotiate the higher tiers.
    json reasoning_efforts = json::array();
    if (codec) {
        for (const auto & tier : codec->effort_tiers()) reasoning_efforts.push_back(tier);
    }

    json server = {
        {"name",         kServerName},
        {"version",      LUCE_SERVER_VERSION},
        {"props_schema", kPropsSchema},
    };

    json pflash;
    if (!pflash_enabled) {
        pflash = {
            {"enabled",      false},
            {"mode",         "off"},
            {"threshold",    nullptr},
            {"keep_ratio",   nullptr},
            {"drafter_gguf", nullptr},
            {"skip_park",    nullptr},
            {"draft_residency", draft_residency_policy_name(config.draft_residency)},
        };
    } else {
        pflash = {
            {"enabled",      true},
            {"mode",         "on"},
            {"threshold",    config.pflash_threshold},
            {"keep_ratio",   config.pflash_keep_ratio},
            {"drafter_gguf", config.pflash_drafter_path.empty()
                              ? json(nullptr)
                              : json(config.pflash_drafter_path)},
            {"skip_park",    config.pflash_skip_park},
            {"draft_residency", draft_residency_policy_name(config.draft_residency)},
        };
    }

    // Reflect actual sampler defaults the server applies when a request
    // omits the field — these come from the loaded model card's sampling
    // section (spec §3.3), not from a hard-coded greedy fallback. Clients
    // that read /props to pick their sampling shape were getting greedy
    // here regardless of what the model card said, which caused gemma4
    // benchmarks to silently run at temp=0 (degenerate-decode collapse)
    // when the model card specifies temp=1.0/top_p=0.95/top_k=64.
    // A greedy card's values are for requests that sample, not defaults.
    const auto & smp = config.sampler_defaults;
    const bool card = !smp.greedy;
    json body = {
        {"default_generation_settings", {
            {"n_ctx",          config.max_ctx},
            {"temperature",    card && smp.has_temperature        ? smp.temperature        : 0.0f},
            {"top_p",          card && smp.has_top_p              ? smp.top_p              : 1.0f},
            {"top_k",          card && smp.has_top_k              ? smp.top_k              : 0},
            {"min_p",          card && smp.has_min_p              ? smp.min_p              : 0.0f},
            {"repeat_penalty", card && smp.has_repetition_penalty ? smp.repetition_penalty : 1.0f},
        }},
        {"model_alias", config.model_name},
        {"model_path",  config.model_path},
        {"build_info",  std::string(kServerName) + " v" LUCE_SERVER_VERSION
                        " props_schema=" + std::to_string(kPropsSchema)},
        {"speculative_mode", speculative_mode},
        {"server", server},
        {"model", {
            {"arch",         config.arch},
            {"draft_path",   config.draft_path.empty() ? json(nullptr) : json(config.draft_path)},
            {"tokenizer_id", config.tokenizer_id.empty() ? json(nullptr) : json(config.tokenizer_id)},
        }},
        {"runtime", {
            {"backend",         config.runtime_backend.empty() ? "cuda" : config.runtime_backend},
            {"fa_window",       config.fa_window},
            {"kv_cache_k",      config.kv_cache_k},
            {"kv_cache_v",      config.kv_cache_v},
            {"lazy_draft",      config.lazy_draft},
            {"draft_residency", draft_residency_policy_name(config.draft_residency)},
            {"target_sharding", config.target_sharding},
            // Prefill chunk size (bargs.chunk). Surfaced so snapshot
            // tooling captures the full config — bench consumers
            // (server/scripts/bench_http_capability.py) read
            // /props.runtime wholesale into result.json.server_info.
            {"chunk",           config.chunk},
            {"continuous_batching", {
                {"admission_coalesce_ms", config.admission_coalesce_ms},
                {"shared_prefix_wait_min_tokens", config.shared_prefix_wait_min_tokens},
                {"decode_kv_offload_bytes", config.decode_kv_offload_bytes},
            }},
            {"thermal_hint", {
                {"file", config.thermal_hint_file},
                {"interval_ms", config.thermal_hint_interval_ms},
            }},
            // Device placement strings (e.g. "auto:0", "cuda:0"). Empty
            // string when no draft model is loaded.
            {"target_device",   config.target_device},
            {"draft_device",    config.draft_device.empty() ? json(nullptr) : json(config.draft_device)},
            {"loras", [&]() {
                json arr = json::array();
                for (const LoraAdapterSpec & spec : config.loras) {
                    arr.push_back({{"path", spec.path}, {"scale", spec.scale}});
                }
                return arr;
            }()},
        }},
        {"reasoning", {
            {"supported",         reasoning_supported},
            {"default",           config.default_reasoning_effort.empty()
                                      ? json(nullptr)
                                      : json(config.default_reasoning_effort)},
            {"supported_efforts", reasoning_efforts},
        }},
        // `model_card`: 1:1 with the on-disk sidecar JSON when one was
        // loaded; null when family fallback or hard fallback was used.
        // Validates against share/model_cards/_schema.json. The `source`
        // field here is the upstream model-card URL (authored in the
        // sidecar) — NOT a filepath. See spec §4.9.
        {"model_card", config.model_card_json.is_null()
                           ? json(nullptr)
                           : config.model_card_json},
        // `budget_envelope`: runtime-resolved values driving the
        // thinking-budget envelope. May differ from the authored card
        // values because of CLI overrides and max_ctx-based tier clamping
        // (spec §3.5). Always emitted regardless of model_card source.
        // See spec §4.2.
        {"budget_envelope", {
            {"model_card_source",       config.model_card_source_label},
            {"default_max_tokens",      config.default_max_tokens},
            {"hard_limit_reply_budget", config.hard_limit_reply_budget},
            {"thinking_loop_repeats", config.thinking_loop_repeats},
            {"think_max_tokens",        config.think_max_tokens},
            {"effort_tiers", {
                {"low",    config.effort_tiers.low},
                {"medium", config.effort_tiers.medium},
                {"high",   config.effort_tiers.high},
                {"x-high", config.effort_tiers.x_high},
                {"max",    config.effort_tiers.max},
            }},
        }},
        {"speculative", {
            {"enabled",       config.speculative_enabled},
            {"ddtree_budget", config.speculative_enabled
                                ? json(config.ddtree_budget) : json(nullptr)},
        }},
        {"sampling", {
            {"capabilities", {
                {"supports_temperature",        true},
                {"supports_top_p",              true},
                {"supports_top_k",              true},
                {"supports_frequency_penalty",  true},
                {"supports_seed",               true},
            }},
        }},
        {"pflash", pflash},
        {"prefix_cache", {
            {"capacity",           pcs.capacity},
            {"in_use",             pcs.in_use},
            {"lifetime_hits",      pcs.lifetime_hits},
            {"agent_turn_enabled", config.agent_turn_cache},
            {"max_resident_bytes", pcs.max_resident_bytes},
            {"resident_bytes",     pcs.resident_bytes},
            {"budget_skips",        pcs.budget_skips},
            {"capture_attempts",    pcs.capture_attempts},
            {"capture_failures",    pcs.capture_failures},
            {"capture_stall_ms_total",
                (double)pcs.capture_stall_us_total / 1000.0},
            {"capture_stall_ms_max",
                (double)pcs.capture_stall_us_max / 1000.0},
            {"restore_attempts",    pcs.restore_attempts},
            {"restore_invalidations", pcs.restore_invalidations},
            {"restore_stall_ms_total",
                (double)pcs.restore_stall_us_total / 1000.0},
            {"restore_stall_ms_max",
                (double)pcs.restore_stall_us_max / 1000.0},
        }},
        {"full_cache", {
            {"enabled",       pcfs.enabled},
            {"capacity",      pcfs.capacity},
            {"in_use",        pcfs.in_use},
            {"disk_bytes",    pcfs.disk_bytes},
            {"lifetime_hits", pcfs.lifetime_hits},
            {"disk_policy",   disk_prefix_cache_policy_name(config.disk_cache_policy)},
            {"disk_enabled",  !config.disk_cache_dir.empty()},
            {"disk_budget_mb", config.disk_cache_budget_mb},
            {"disk_ttl_hours", config.disk_cache_ttl_hours},
        }},
        {"tool_replay", {
            {"max_entries",     tms.max_entries},
            {"max_bytes",       tms.max_bytes},
            {"current_entries", tms.current_entries},
            {"current_bytes",   tms.current_bytes},
        }},
        // The C++ daemon is linked in-process; if /props is responding,
        // the daemon is alive by construction.
        {"daemon", {{"alive", true}}},
        {"kvflash", {
            {"enabled",         config.kvflash_enabled},
            {"pool_tokens",     config.kvflash_pool_tokens},
            {"per_slot_tokens", config.kvflash_per_slot_tokens},
            {"mode",            config.kvflash_recall_mode},
            {"think_rewind",    config.kvflash_think_rewind},
            {"scorer_gpu",      config.kvflash_scorer_gpu},
        }},
        {"api", {{"endpoints", kApiEndpoints}}},
        // Capability flags surfaced for clients that don't want to crack
        // open `reasoning` / `speculative` / etc. — matches the Python
        // server's _capabilities() helper.
        {"capabilities", {
            {"reasoning_supported",   reasoning_supported},
            {"speculative_supported", speculative_supported},
            {"tools_supported",       tools_supported},
            {"image_input_supported", config.image_input_enabled},
        }},
    };
    return body;
}

static void overlay_live_kvflash_props(json & body, const ModelBackend & backend) {
    const auto ks = backend.kvflash_status();
    if (!ks.active) return;
    body["kvflash"] = {
        {"enabled",         true},
        {"pool_tokens",     ks.pool_tokens},
        {"per_slot_tokens", ks.per_slot_tokens},
        {"mode",            ks.mode_string()},
        {"think_rewind",    ks.think_rewind},
        {"scorer_gpu",      ks.scorer_gpu},
    };
}

// ─── Disk-cache identity salt ───────────────────────────────────────────
// Compute a 16-byte salt from inputs that affect KV cache validity:
//   model path + stat(size + mtime)  [covers rope/yarn — GGUF-derived],
//   max_ctx, sha1(chat_template_src), and the effective K-rotation basis
//   (LUCE_KV_ROTATE resolves against the K-cache type; a cache written
//   rotated must never be adopted by an un-rotated session or vice versa).
// Also covered: the KV cache types (a q8_0 snapshot must never be adopted by
// a q4_0 session), the draft model (it decides the captured target-feature
// layers), and a content fingerprint of the model file (SHA-1 of its first
// and last MiB plus its size; hashing the whole multi-GB file at every
// startup would cost tens of seconds, and a re-quantized or replaced file
// changes its header and tail).
// Returns all-zeroes if model_path is empty (back-compat / disk disabled).
static void append_file_identity(std::vector<uint8_t> & buf,
                                 const std::string & path, bool content) {
    uint32_t plen = (uint32_t)path.size();
    buf.insert(buf.end(), (uint8_t *)&plen, (uint8_t *)&plen + 4);
    buf.insert(buf.end(), path.begin(), path.end());
    if (path.empty()) return;
    struct stat st{};
    int64_t file_size = 0, file_mtime = 0;
    if (::stat(path.c_str(), &st) == 0) {
        file_size  = (int64_t)st.st_size;
        file_mtime = (int64_t)st.st_mtime;
    }
    buf.insert(buf.end(), (uint8_t *)&file_size,  (uint8_t *)&file_size  + 8);
    buf.insert(buf.end(), (uint8_t *)&file_mtime, (uint8_t *)&file_mtime + 8);
    if (!content) return;
    uint8_t digest[20] = {};
    std::ifstream in(path, std::ios::binary);
    if (in) {
        constexpr int64_t kChunk = 1 << 20;
        std::vector<uint8_t> data;
        auto read_at = [&](int64_t off, int64_t len) {
            if (len <= 0) return;
            in.clear();
            in.seekg((std::streamoff)off);
            const size_t start = data.size();
            data.resize(start + (size_t)len);
            in.read((char *)data.data() + start, (std::streamsize)len);
            data.resize(start + (size_t)std::max<std::streamsize>(0, in.gcount()));
        };
        read_at(0, std::min(kChunk, file_size));
        if (file_size > kChunk) {
            const int64_t tail = std::max(kChunk, file_size - kChunk);
            read_at(tail, file_size - tail);
        }
        sha1_hash(data.data(), data.size(), digest);
    }
    buf.insert(buf.end(), digest, digest + 20);
}

// Hashes full file contents (up to 64 MiB) plus path/size/mtime so small
// configuration/routing assets (even padded > 2 MiB) have zero middle blind spots.
static void append_full_file_identity(std::vector<uint8_t> & buf, const std::string & path) {
    uint32_t plen = (uint32_t)path.size();
    buf.insert(buf.end(), (uint8_t *)&plen, (uint8_t *)&plen + 4);
    buf.insert(buf.end(), path.begin(), path.end());
    if (path.empty()) return;
    struct stat st{};
    int64_t file_size = 0, file_mtime = 0;
    if (::stat(path.c_str(), &st) == 0) {
        file_size  = (int64_t)st.st_size;
        file_mtime = (int64_t)st.st_mtime;
    }
    buf.insert(buf.end(), (uint8_t *)&file_size,  (uint8_t *)&file_size  + 8);
    buf.insert(buf.end(), (uint8_t *)&file_mtime, (uint8_t *)&file_mtime + 8);
    constexpr int64_t kMaxFullHashBytes = 64LL << 20;
    if (file_size > kMaxFullHashBytes) {
        append_file_identity(buf, path, /*content=*/true);
        return;
    }
    uint8_t digest[20] = {};
    std::ifstream in(path, std::ios::binary);
    if (in && file_size > 0) {
        std::vector<uint8_t> data((size_t)file_size);
        in.read(reinterpret_cast<char *>(data.data()), (std::streamsize)file_size);
        data.resize((size_t)std::max<std::streamsize>(0, in.gcount()));
        sha1_hash(data.data(), data.size(), digest);
    }
    buf.insert(buf.end(), digest, digest + 20);
}

static uint64_t disk_cache_ttl_seconds(double hours) {
    if (!(hours > 0.0)) return 0;  // 0 (or invalid) = never expire
    const double secs = hours * 3600.0;
    return secs < 1.0 ? 1 : (uint64_t)std::llround(secs);
}

// The token identity pins are kept under: the vocabulary and the prompt
// format (chat template, codec). The KV salt covers the rest; a pin outlives
// a change of it and is warmed again.
static std::string shared_prefix_identity(const ServerConfig & cfg, const Tokenizer & tokenizer) {
    std::string buf;
    for (int32_t id = 0; id < tokenizer.vocab_size(); ++id) {
        buf += tokenizer.raw_token(id);
        buf.push_back('\0');
    }
    buf += "\x01template:" + cfg.chat_template_src;
    if (const auto codec = make_chat_codec(cfg.chat_codec)) buf += "\x01codec:" + codec->id();
    uint8_t digest[20] = {};
    sha1_hash(buf.data(), buf.size(), digest);
    static const char * hex = "0123456789abcdef";
    std::string out;
    for (int i = 0; i < 8; ++i) {
        out.push_back(hex[digest[i] >> 4]);
        out.push_back(hex[digest[i] & 15]);
    }
    return out;
}

static std::array<uint8_t, 16> compute_disk_cache_salt(const ServerConfig & cfg) {
    std::array<uint8_t, 16> salt{};
    if (cfg.model_path.empty()) return salt;

    const std::string & path = cfg.model_path;
    struct stat st{};
    int64_t file_size  = 0;
    int64_t file_mtime = 0;
    if (::stat(path.c_str(), &st) == 0) {
        file_size  = (int64_t)st.st_size;
        file_mtime = (int64_t)st.st_mtime;
    } else {
        std::fprintf(stderr, "[disk-cache] salt: stat(%s) failed — path-only fingerprint\n",
                     path.c_str());
    }

    // Hash chat_template_src separately (can be large; fold as digest). A chat
    // codec's ID (name and version) joins it: a rendering change invalidates.
    uint8_t tmpl_digest[20] = {};
    std::string prompt_format = cfg.chat_template_src;
    if (const auto codec = make_chat_codec(cfg.chat_codec)) {
        prompt_format += std::string(1, '\0') + "chat-codec:" + codec->id();
    }
    sha1_hash(prompt_format.data(), prompt_format.size(), tmpl_digest);

    // Serialization: path_len(4) + path + file_size(8) + file_mtime(8) + max_ctx(4) + tmpl_digest(20) + k_rotated(1).
    std::vector<uint8_t> buf;
    uint32_t plen = (uint32_t)path.size();
    buf.insert(buf.end(), (uint8_t *)&plen,        (uint8_t *)&plen        + 4);
    buf.insert(buf.end(), (uint8_t *)path.data(),  (uint8_t *)path.data()  + path.size());
    buf.insert(buf.end(), (uint8_t *)&file_size,   (uint8_t *)&file_size   + 8);
    buf.insert(buf.end(), (uint8_t *)&file_mtime,  (uint8_t *)&file_mtime  + 8);
    int32_t mc = (int32_t)cfg.max_ctx;
    buf.insert(buf.end(), (uint8_t *)&mc,          (uint8_t *)&mc          + 4);
    buf.insert(buf.end(), tmpl_digest, tmpl_digest + 20);
    uint8_t k_rotated = dflash_kv_k_rotation_enabled(cfg.kv_cache_k) ? 1 : 0;
    buf.push_back(k_rotated);
    // Snapshot bytes are stored in the cache's own type.
    for (const std::string * kv : {&cfg.kv_cache_k, &cfg.kv_cache_v}) {
        uint32_t n = (uint32_t)kv->size();
        buf.insert(buf.end(), (uint8_t *)&n, (uint8_t *)&n + 4);
        buf.insert(buf.end(), kv->begin(), kv->end());
    }
    append_file_identity(buf, cfg.model_path, /*content=*/true);
    append_file_identity(buf, cfg.draft_path, /*content=*/false);
    if (!cfg.ple_path.empty()) {
        append_file_identity(buf, cfg.ple_path, /*content=*/true);
    }
    if (cfg.ds4_routing_digest.has_value()) {
        static constexpr char kRoutingDigestTag[] = "ds4-routing-digest";
        buf.insert(buf.end(), std::begin(kRoutingDigestTag), std::end(kRoutingDigestTag));
        buf.insert(buf.end(), cfg.ds4_routing_digest->begin(), cfg.ds4_routing_digest->end());
    } else {
        if (!cfg.ds4_router_bias_path.empty()) {
            static constexpr char kRouterBiasTag[] = "ds4-router-bias";
            buf.insert(buf.end(), std::begin(kRouterBiasTag), std::end(kRouterBiasTag));
            append_full_file_identity(buf, cfg.ds4_router_bias_path);
        }
        if (!cfg.ds4_protected_experts_path.empty()) {
            static constexpr char kProtectedExpertsTag[] = "ds4-protected-experts";
            buf.insert(buf.end(), std::begin(kProtectedExpertsTag), std::end(kProtectedExpertsTag));
            append_full_file_identity(buf, cfg.ds4_protected_experts_path);
        }
    }
    if (!cfg.loras.empty()) {
        static constexpr char kLoraTag[] = "lora";
        buf.insert(buf.end(), std::begin(kLoraTag), std::end(kLoraTag));
        const bool have_pinned = (cfg.lora_digests.size() == cfg.loras.size());
        for (size_t i = 0; i < cfg.loras.size(); ++i) {
            const LoraAdapterSpec & spec = cfg.loras[i];
            if (have_pinned) {
                buf.insert(buf.end(),
                           cfg.lora_digests[i].begin(), cfg.lora_digests[i].end());
            } else {
                uint8_t lora_digest[20] = {};
                std::string sha_err;
                if (luce::common::compute_lora_file_sha1(spec.path, lora_digest, sha_err)) {
                    buf.insert(buf.end(), std::begin(lora_digest), std::end(lora_digest));
                } else {
                    append_file_identity(buf, spec.path, /*content=*/true);
                }
            }
            const float norm_scale = (spec.scale == 0.0f) ? 0.0f : spec.scale;
            uint32_t scale_bits = 0;
            static_assert(sizeof(scale_bits) == sizeof(norm_scale));
            std::memcpy(&scale_bits, &norm_scale, sizeof(scale_bits));
            buf.insert(buf.end(),
                       reinterpret_cast<const uint8_t *>(&scale_bits),
                       reinterpret_cast<const uint8_t *>(&scale_bits) + sizeof(scale_bits));
        }
    }

    uint8_t digest[20];
    sha1_hash(buf.data(), buf.size(), digest);
    std::memcpy(salt.data(), digest, 16);
    return salt;
}

// One source for model discovery in both single- and multi-model serving.
static json model_list(const ServerConfig & config, bool codex_schema) {
    // Codex sends ?client_version= — serve the Codex-specific schema.
    if (codex_schema) {
        json codex_models = {
            {"models", json::array({
                {{"slug", config.model_name},
                 {"display_name", config.model_name},
                 {"description", "Local DFlash speculative-decoding server"},
                 {"default_reasoning_level", "low"},
                 // Spec §4.2: every tier activates the phase-1 envelope;
                 // the difference is the budget cap selected from the
                 // model card's effort_tiers. Descriptions surface the
                 // resolved cap so clients can pick a tier purposefully.
                 {"supported_reasoning_levels", json::array({
                     {{"effort", "low"},
                      {"description", "Phase-1 budget at the model card's low tier ("
                                      + std::to_string(config.effort_tiers.low)
                                      + " tokens)"}},
                     {{"effort", "medium"},
                      {"description", "Phase-1 budget at the model card's medium tier ("
                                      + std::to_string(config.effort_tiers.medium)
                                      + " tokens)"}},
                     {{"effort", "high"},
                      {"description", "Phase-1 budget at the model card's standard recommendation ("
                                      + std::to_string(config.effort_tiers.high)
                                      + " tokens)"}},
                     {{"effort", "x-high"},
                      {"description", "Phase-1 budget between high and the complex-problem ceiling ("
                                      + std::to_string(config.effort_tiers.x_high)
                                      + " tokens)"}},
                     {{"effort", "max"},
                      {"description", "Phase-1 budget at the model card's complex-problem ceiling ("
                                      + std::to_string(config.effort_tiers.max)
                                      + " tokens)"}},
                 })},
                 {"shell_type", "shell_command"},
                 {"visibility", "list"},
                 {"supported_in_api", true},
                 {"priority", 1},
                 {"context_window", config.max_ctx},
                 {"supports_reasoning_summaries", false},
                 {"supports_parallel_tool_calls", false}}
            })}
        };
        return codex_models;
    }
    json models = {
        {"object", "list"},
        {"data", json::array({
            {{"id", config.model_name},
             {"object", "model"},
             {"owned_by", "luce"},
             {"created", 1700000000},
             {"context_length", config.max_ctx},
             {"max_context_length", config.max_ctx}}
        })}
    };
    return models;
}

// ─── HttpServer ─────────────────────────────────────────────────────────

// Memory the auto budget takes a quarter of: what is available once the
// model has loaded (a container's cgroup v2 limit included; Windows too),
// else total physical memory where the probe cannot read it.
size_t budgetable_memory_bytes() {
    if (const auto available = available_kv_offload_memory()) return *available;
#if !defined(_WIN32)
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) return (size_t)pages * (size_t)page_size;
#endif
    return 0;
}

size_t auto_concurrent_prefix_budget(size_t per_checkpoint, int slots, size_t memory) {
    // Each decode slot keeps its conversation's restore point and the capture
    // in flight, plus one shared system/tools head: 2 x slots + 1 checkpoints
    // at --max-ctx. Never less than the former fixed 4096 MiB; above that,
    // never more than a quarter of the memory available (when known).
    const size_t floor = ServerConfig::kConcurrentPrefixBudgetFloor;
    size_t bytes = std::max(floor, per_checkpoint * (2 * (size_t)std::max(1, slots) + 1));
    if (memory > 0) bytes = std::min(bytes, std::max(floor, memory / 4));
    return bytes;
}

size_t HttpServer::concurrent_prefix_budget(size_t per_checkpoint, int slots) const {
    const size_t auto_budget = auto_concurrent_prefix_budget(per_checkpoint, slots, budgetable_memory_bytes());
    return std::min(auto_budget, backend_.snapshot_allowance_bytes());
}

PrefixCacheBudget resolve_prefix_cache_budget(const ServerConfig & config,
                                              const ModelBackend & backend) {
    PrefixCacheBudget out;
    const size_t allowance = backend.snapshot_allowance_bytes();
    // Neither inline nor full-prompt prefix caching enabled: still expose any
    // finite backend allowance (including 0) so disk staging stays bounded.
    if (config.prefix_cache_cap <= 0 && config.prefill_cache_cap <= 0) {
        if (allowance != SIZE_MAX) {
            out.bytes = allowance;
            out.bounded = true;
        }
        return out;
    }
    if (config.concurrent_prefix_cache) {
        out.automatic = config.concurrent_prefix_cache_max_bytes ==
            ServerConfig::kPrefixCacheBudgetAuto;
        // Auto starts at the old 4 GiB default; the scheduler resizes it once
        // the batch engine, which owns paged checkpoints, can size one
        // (concurrent_prefix_budget below).
        const size_t base = out.automatic ? ServerConfig::kConcurrentPrefixBudgetFloor
                                          : config.concurrent_prefix_cache_max_bytes;
        out.uncapped_bytes = base;
        out.uncapped_bounded = (base > 0);
        out.bytes = out.uncapped_bounded
            ? std::min(base, allowance)
            : (allowance != SIZE_MAX ? allowance : 0);
        out.bounded = out.uncapped_bounded || (allowance != SIZE_MAX);
        return out;
    }
    out.automatic =
        config.prefix_cache_max_bytes == ServerConfig::kPrefixCacheBudgetAuto;
    const size_t full_context_bytes =
        backend.snapshot_bytes_estimate(std::numeric_limits<int>::max());
    out.sized = full_context_bytes > 0;
    if (!out.sized) {
        // The cache cannot check a capture it cannot size, so a requested
        // limit would never apply. Auto stays unlimited unless the backend
        // reports zero allowance (no snapshots permitted).
        if (!out.automatic && config.prefix_cache_max_bytes != 0) {
            out.error = "--prefix-cache-max-mib needs a backend that can size "
                        "prefix snapshots (Qwen or DeepSeek4 single-sequence "
                        "serving); this one cannot. Use --prefix-cache-slots "
                        "to bound memory.";
        } else if (allowance == 0) {
            out.bytes = 0;
            out.bounded = true;
        }
        return out;
    }
    if (!out.automatic) {
        if (config.prefix_cache_max_bytes == 0) {
            out.uncapped_bytes = 0;
            out.uncapped_bounded = false;
            if (allowance != SIZE_MAX) {
                out.bytes = allowance;
                out.bounded = true;
            }
        } else {
            out.uncapped_bytes = config.prefix_cache_max_bytes;
            out.uncapped_bounded = true;
            out.bytes = std::min(config.prefix_cache_max_bytes, allowance);
            out.bounded = true;
        }
        return out;
    }
    // Room for three snapshots at the backend's full context: the
    // system/tools head, the conversation's restore point, and the capture
    // in flight. Never more than a quarter of the memory available.
    size_t base = full_context_bytes * 3;
    const size_t memory = budgetable_memory_bytes();
    if (memory > 0) base = std::min(base, memory / 4);
    out.uncapped_bytes = base;
    out.uncapped_bounded = true;
    // A backend that sized its snapshot allowance against device/shared memory
    // refuses captures past it; enforce even when allowance is 0.
    out.bytes = std::min(base, allowance);
    out.bounded = true;
    return out;
}

// The codec the server renders with: the configured one, else (without a
// Jinja template) the arch's when the arch has no built-in renderer. An
// unset arch (tests) is the Qwen3.5 dense one.
static std::string server_chat_codec(const ServerConfig & config) {
    if (!config.chat_codec.empty() || !config.chat_template_src.empty()) return config.chat_codec;
    const std::string arch = config.arch.empty() ? std::string("qwen35") : config.arch;
    return chat_format_for_arch(arch) ? std::string() : default_chat_codec_for_arch(arch);
}

HttpServer::HttpServer(luce::engine::LuceEngine & engine,
                       Tokenizer & tokenizer,
                       const ServerConfig & config)
    : engine_(engine)
    , backend_(engine.backend())
    , tokenizer_(tokenizer)
    , config_(config)
    , chat_format_(chat_format_for_arch(config.arch))
    , chat_codec_(make_chat_codec(server_chat_codec(config)))
    , prefix_cache_(config.prefix_cache_cap, tokenizer,
          resolve_prefix_cache_budget(config, engine.backend()).bytes)
    , checkpoints_(engine.backend())
    , disk_cache_({config.disk_cache_dir,
                   config.disk_cache_budget_mb * (size_t)(1024 * 1024),
                   config.disk_cache_min_tokens,
                   disk_cache_ttl_seconds(config.disk_cache_ttl_hours)}, checkpoints_)
    , kv_cache_(prefix_cache_, disk_cache_, checkpoints_,
                config.disk_cache_cold_max_tokens, config.disk_cache_min_tokens)
    , load_(config.queue_limit)
{
    if (!config_.chat_codec.empty() && !chat_codec_) {
        throw std::invalid_argument("unknown chat codec: " + config_.chat_codec);
    }
    config_.image_input_enabled = backend_.supports_images() &&
        config_.pflash_upstream_base.empty() &&
        (!backend_.batch_engine() || backend_.batch_engine()->supports_images());
    if (backend_.supports_images() && !config_.image_input_enabled) {
        std::fprintf(stderr,
            "[server] WARNING: a vision projector is loaded but image input is off: it is "
            "not available with upstream forwarding or concurrent sequence scheduling\n");
    }
    #ifdef LUCE_HAS_CURL
    curl_global_init(CURL_GLOBAL_DEFAULT);
    #endif
    {
        const PrefixCacheBudget init_budget = resolve_prefix_cache_budget(config_, backend_);
        // Apply resident and peak bounds unconditionally: full-prompt caching
        // (--prefill-cache-slots) and disk staging remain active even when
        // inline prefix caching (--prefix-cache-slots 0) is disabled.
        prefix_cache_.set_resident_budget(init_budget.bytes, init_budget.bounded);
        // Preserve the pre-allowance ceiling separately from the applied budget so
        // rebudget_prefix_cache() can recover up to the configured/auto limit if
        // backend allowance increases after reinstatement.
        prefix_budget_cap_ = init_budget.uncapped_bytes;
        prefix_budget_cap_bounded_ = init_budget.uncapped_bounded;
        prefix_budget_applied_ = init_budget.bytes;
        prefix_budget_applied_bounded_ = init_budget.bounded;
    }
    prefix_cache_.init_full_cache(config.prefill_cache_cap);
    // Commits prune the snapshots they supersede: single-sequence serving in
    // KvCache::trim_after_commit, the concurrent scheduler as each capture lands.
    prefix_cache_.set_prunes_superseded(true);
    const int min_capture = env_nonneg_int(
        "LUCE_PC_MIN_CAPTURE_TOKENS",
        config.min_prefix_capture_tokens > 0 ? config.min_prefix_capture_tokens : 0);
    prefix_cache_.set_min_capture_tokens(min_capture);
    // Where the backend can drop a snapshot's attention rows, the turns a
    // commit supersedes stay as state-only backups (0: it cannot, and they
    // are freed as before). Concurrent serving asks its engine instead.
    prefix_cache_.set_state_backup_bytes(
        checkpoints_.estimate_state_bytes(config.max_ctx));
    // Fold model+config identity into the layout fingerprint BEFORE init()
    // so compute_layout_id sees it on every learn/verify call. Prevents stale
    // KV hits when the server restarts over the same --kv-cache-dir with a
    // different model, max_ctx, or chat_template (gemma4 ↔ qwen3.6, etc.).
    if (!disk_cache_.disabled()) {
        disk_cache_.set_identity_salt(compute_disk_cache_salt(config));
        disk_cache_.set_layout_meta(
            config.model_name, config.arch, config.kv_cache_k, config.kv_cache_v);
    }
    disk_cache_.init();
    // Report the effective state after initialization failure or a directory
    // lock conflict; serving continues with the ordinary RAM cache.
    if (disk_cache_.disabled()) config_.disk_cache_dir.clear();
    // Entries reach disk when they leave the RAM prefix cache (and at
    // shutdown): without RAM slots nothing new is written.
    if (!disk_cache_.disabled() && prefix_cache_.disabled()) {
        std::fprintf(stderr,
            "[disk-cache] no RAM prefix slots (--prefix-cache-slots 0): serving the "
            "entries on disk, writing only fixed-scope prefixes\n");
    }
    restore_replay_blobs();
    status_html_path_ = resolve_status_html();

    // The unified view serves every PFlash request. Read once here; a configuration it cannot serve (a target
    // without per-candidate scores, an IPC drafter), a bad tool list, or an invalid recall gate fails startup.
    // Defaults: every tool's output may be paged (PFLASH_REGION_TOOLS unset = "*"; set it empty for none) and
    // recall is gated at theta 0.075 (PFLASH_RECALL_GATE; "off" = ungated recall).
    if (config_.pflash) {
        const auto fail = [] (const std::string & message) {
            std::fprintf(stderr, "[pflash-unified] ERROR: %s\n", message.c_str());
            std::fflush(stderr);
            throw std::runtime_error(message);
        };
        // PFlash pages with the trained head's per-candidate scores, from a drafter in this process.
        if (!backend_.pflash_gives_candidate_scores()) {
            fail("--pflash on needs a target whose drafter pass returns the trained head's per-candidate scores "
                 "(Qwen3, Qwen3.5/3.6/3.8, Qwen3.8-Flash, DeepSeek V4/V4.1 and Inkling 2); this model's does not");
        }
        if (config_.pflash_remote_drafter) {
            fail("--pflash on needs the PFlash drafter in this process (an IPC drafter is not supported)");
        }
        std::string tools_error;
        const char * tools = std::getenv("PFLASH_REGION_TOOLS");
        if (!pflash_unified::parse_tool_list(tools ? tools : "*", pflash_region_tools_, tools_error)) {
            fail(tools_error);
        }
        const char * recall = std::getenv("PFLASH_RECALL");
        pflash_unified_recall_ = !(recall && std::strcmp(recall, "0") == 0);
        // The default theta was frozen from the dev replay (largest theta whose served gold stays within 3 of
        // ungated recall); see the recall-gate notes in server/README.md.
        pflash_recall_gate_ = 0.075;
        bool gate_given = false;
        if (const char * gate = std::getenv("PFLASH_RECALL_GATE"); gate && *gate) {
            if (std::strcmp(gate, "off") == 0) {
                pflash_recall_gate_ = -1.0;
            } else {
                gate_given = true;
                char * end = nullptr;
                const double theta = std::strtod(gate, &end);
                if (end == gate || *end != '\0' || !std::isfinite(theta) || theta <= 0.0 || theta >= 1.0) {
                    fail(std::string("PFLASH_RECALL_GATE must be a number in (0, 1) or 'off', got '") + gate + "'");
                }
                pflash_recall_gate_ = theta;
            }
        }
        if (gate_given && !pflash_unified_recall_) {
            fail("PFLASH_RECALL_GATE needs recall on (PFLASH_RECALL=0 is set)");
        }
        if (!pflash_unified_recall_) pflash_recall_gate_ = -1.0;
        const auto env = [] (const char * name) {
            const char * value = std::getenv(name);
            return std::string(value ? value : "");
        };
        pflash_head_path_ = env("PFLASH_SCORING_HEAD_GGUF");
        pflash_reranker_path_ = env("PFLASH_SEG_RERANKER_GGUF");
        pflash_probe_path_ = env("PFLASH_SEGMENT_PROBE_GGUF");
        pflash_request_probe_path_ = env("PFLASH_REQUEST_PROBE_GGUF");
        pflash_unified_config_ = "unified-v3|tools=" + pflash_region_tools_.identity +
            "|recall=" + (pflash_unified_recall_ ? "1" : "0") +
            (pflash_recall_gate_ > 0.0 ? "|recall_gate=" + std::to_string(pflash_recall_gate_) : std::string()) +
            "|threshold=" + std::to_string(config_.pflash_threshold) +
            "|adaptive=" + (config_.pflash_adaptive_keep ? "1" : "0") +
            "|curve=";
        if (config_.pflash_curve.empty()) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "flat=%.9g", (double) config_.pflash_keep_ratio);
            pflash_unified_config_ += buf;
        } else {
            auto curve = config_.pflash_curve;
            std::stable_sort(curve.begin(), curve.end(),
                             [](const auto & a, const auto & b) { return a.first < b.first; });
            for (size_t i = 0; i < curve.size(); ++i) {
                char buf[64];
                std::snprintf(buf, sizeof buf, "%s%d:%.9g", i ? "," : "",
                              curve[i].first, (double) curve[i].second);
                pflash_unified_config_ += buf;
            }
        }
        char gate_text[32] = "off";
        if (pflash_recall_gate_ > 0.0) std::snprintf(gate_text, sizeof gate_text, "%g", pflash_recall_gate_);
        std::fprintf(stderr,
                     "[pflash-unified] on: region tools=%s recall=%d recall_gate=%s adaptive=%d%s%s\n",
                     pflash_region_tools_.identity.empty() ? "(none)" : pflash_region_tools_.identity.c_str(),
                     (int) pflash_unified_recall_, gate_text,
                     (int) config_.pflash_adaptive_keep,
                     pflash_reranker_path_.empty() ? "" : " reranker=",
                     pflash_reranker_path_.empty() ? "" : pflash_reranker_path_.c_str());
        // With the disk session cache on, the views of shortened conversations are kept on disk too: written when
        // they leave the RAM store and at shutdown, read on a RAM miss, so neither a restart nor an eviction turns a
        // shortened conversation cold. Their identity is the disk cache's (model, template, context) and the paging
        // rules' version; the directory starts with a dot, so the KV cache's scan skips it.
        if (!disk_cache_.disabled() &&
            config_.disk_cache_policy.mode != DiskPrefixCacheMode::Off) {
            std::string identity;
            for (uint8_t b : compute_disk_cache_salt(config_)) {
                char hex_byte[3];
                std::snprintf(hex_byte, sizeof hex_byte, "%02x", b);
                identity += hex_byte;
            }
            identity += "-paging" + std::to_string(pflash_unified::kViewPagingVersion);
            pflash_unified_disk_views_.init(config_.disk_cache_dir + "/.pflash-views", identity,
                                            disk_cache_ttl_seconds(config_.disk_cache_ttl_hours), 256);
            // A new conversation must not take the lineage of one on disk (forget_lineage would drop that one).
            pflash_unified_lineage_ = pflash_unified_disk_views_.max_lineage();
        }
        std::fflush(stderr);
    }

    // The PPP env vars: the old names of --shared-prefix and its constants
    // are read for one release; the opt-in DiffPin rewrite keeps its own.
    auto env_truthy = [](const char * v) -> bool {
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    };
    if (const char * e = std::getenv("LUCE_PPP")) {
        if (!env_truthy(e)) config_.shared_prefix = SharedPrefixMode::off;
        std::fprintf(stderr, "[shared-prefix] LUCE_PPP is deprecated: use --shared-prefix %s\n",
                     shared_prefix_mode_name(config_.shared_prefix));
    }
    if (const char * e = std::getenv("LUCE_PPP_LCP_WINDOW")) {
        const int n = std::atoi(e);
        if (n > 0) config_.shared_prefix_ring = n;
        std::fprintf(stderr, "[shared-prefix] LUCE_PPP_LCP_WINDOW is deprecated (ring of %d)\n",
                     config_.shared_prefix_ring);
    }
    if (const char * e = std::getenv("LUCE_PPP_MIN_PIN_TOKENS")) {
        const int n = std::atoi(e);
        if (n > 0) config_.shared_prefix_min_tokens = n;
        std::fprintf(stderr, "[shared-prefix] LUCE_PPP_MIN_PIN_TOKENS is deprecated (min %d tokens)\n",
                     config_.shared_prefix_min_tokens);
    }
    if (const char * e = std::getenv("LUCE_PPP_REARRANGE")) {
        config_.ppp_rearrange = env_truthy(e);
    }
    if (const char * e = std::getenv("LUCE_PPP_MAX_EPHEMERAL")) {
        const int n = std::atoi(e);
        if (n > 0) config_.ppp_max_ephemeral_tokens = n;
    }
    shared_prefixes_ = SharedPrefixes(
        config_.shared_prefix, newline_token_ids(tokenizer_),
        config_.shared_prefix_min_tokens, config_.shared_prefix_ring);
    // The pins of this model's token identity (tokenizer and chat template),
    // with the ring, so cuts and pins survive a restart.
    if (shared_prefixes_.on()) {
        const std::string pins_path = disk_cache_.disabled() ? std::string()
            : config_.disk_cache_dir + "/pins/" + shared_prefix_identity(config_, tokenizer_) + ".json";
        shared_prefix_pins_ = PrefixPins::open(pins_path, PrefixPins::Limits{});
        shared_prefixes_.set_ring(shared_prefix_pins_->ring());
        if (shared_prefix_pins_->size() > 0 || !shared_prefixes_.ring().empty()) {
            std::fprintf(stderr, "[shared-prefix] %zu pins and %zu prefix regions from %s\n",
                         shared_prefix_pins_->size(), shared_prefixes_.ring().size(),
                         pins_path.c_str());
        }
        kv_cache_.attach_shared_prefixes(shared_prefixes_, *shared_prefix_pins_);
    }
    std::fprintf(stderr,
        "[shared-prefix] mode=%s ring=%d min=%d rearrange=%d max_ephemeral=%d\n",
        shared_prefix_mode_name(config_.shared_prefix), shared_prefixes_.ring_size(),
        shared_prefixes_.min_tokens(), (int)config_.ppp_rearrange,
        config_.ppp_max_ephemeral_tokens);
}

// Resolve path to share/status.html at startup.
std::string HttpServer::resolve_status_html() {
    // 1. LUCE_SHARE_DIR env var
    if (const char * dir = std::getenv("LUCE_SHARE_DIR")) {
        std::string path = std::string(dir) + "/status.html";
        struct stat st;
        if (::stat(path.c_str(), &st) == 0) return path;
    }
    // 2. share/ relative to exe path (build dir or installed prefix)
    {
    std::string exe_dir;
#if defined(_WIN32)
    char exe_buf[MAX_PATH] = {};
    DWORD n = GetModuleFileNameA(nullptr, exe_buf, sizeof(exe_buf));
    if (n > 0 && n < sizeof(exe_buf)) {
        exe_dir = std::string(exe_buf, n);
        auto slash = exe_dir.find_last_of("/\\");
        if (slash != std::string::npos) exe_dir = exe_dir.substr(0, slash);
    }
#else
    char exe_buf[1024] = {};
    ssize_t len = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (len > 0) {
        exe_buf[len] = '\0';
        exe_dir = exe_buf;
        auto slash = exe_dir.rfind('/');
        if (slash != std::string::npos) exe_dir = exe_dir.substr(0, slash);
    }
#endif
    if (!exe_dir.empty()) {
            // 2a. <exe_dir>/share/status.html  (build directory layout)
            {
                std::string path = exe_dir + "/share/status.html";
                struct stat st;
                if (::stat(path.c_str(), &st) == 0) return path;
            }
            // 2b. <exe_dir>/../share/status.html  (installed prefix layout)
            {
                std::string path = exe_dir + "/../share/status.html";
                struct stat st;
                if (::stat(path.c_str(), &st) == 0) return path;
            }
        }
    }
    // 3. ./share/status.html (development)
    {
        struct stat st;
        if (::stat("share/status.html", &st) == 0) return "share/status.html";
    }
    return {};
}

// Ceilings of the HTTP edge. One handler thread per live connection,
// 256 at most; a /status/events subscriber holds a descriptor but no thread, so
// it is capped on its own at 32 and does not count against the 256.
static constexpr int kMaxConnections = 256;
static constexpr size_t kMaxStatusSubscribers = 32;

// 503 + Retry-After, one non-blocking send: the caller (the accept loop, or a
// handler about to close) must never wait on the peer.
void HttpServer::send_busy_503(SocketHandle fd) {
    std::string payload = format_http_response(503, "application/json",
        "{\"error\":{\"message\":\"server busy\"}}\n");
    payload.insert(payload.find("\r\n") + 2, "Retry-After: 1\r\n");
    ::send(fd, payload.data(), payload.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
}

// Send one SSE event to every subscriber. The list is snapshotted under sse_mu_
// and the sends run outside it, so registration never waits on a slow reader.
// A send that fails or would block (event not fully accepted) drops the
// subscriber. sse_send_mu_ serializes fan-outs, heartbeats and shutdown, the only
// places that close a subscriber, so a snapshot never holds a closed fd.
void HttpServer::sse_fanout(const std::string & event) {
    std::lock_guard<std::mutex> send_lk(sse_send_mu_);
    std::vector<SocketHandle> snapshot;
    {
        std::lock_guard<std::mutex> lk(sse_mu_);
        snapshot = sse_fds_;
    }
    std::vector<SocketHandle> dead;
    for (SocketHandle fd : snapshot) {
        const ssize_t n = ::send(fd, event.data(), event.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n != (ssize_t)event.size()) dead.push_back(fd);
    }
    if (dead.empty()) return;
    std::lock_guard<std::mutex> lk(sse_mu_);
    for (SocketHandle fd : dead) {
        socket_close(fd);
        sse_fds_.erase(std::remove(sse_fds_.begin(), sse_fds_.end(), fd), sse_fds_.end());
    }
}

// Broadcast current status as SSE event to all connected /status/events clients.
void HttpServer::broadcast_status() {
    sse_fanout(status_.to_sse_event());
}

// Broadcast a token text delta as an incremental SSE event.
void HttpServer::broadcast_token(const std::string & text) {
    // Token text may contain incomplete UTF-8 (tokens can split multi-byte
    // codepoints). Manually build the SSE payload with json string escaping
    // that replaces invalid UTF-8 with U+FFFD instead of throwing.
    json j;
    j["text"] = text;
    sse_fanout("event: token\ndata: " +
        j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n");
}

// Send an SSE comment as a heartbeat to detect disconnected clients when idle.
// Uses non-blocking sends to avoid stalling the worker thread on slow clients.
void HttpServer::sse_heartbeat() {
    static const char ping[] = ":heartbeat\n\n";
    std::lock_guard<std::mutex> send_lk(sse_send_mu_);
    std::lock_guard<std::mutex> lk(sse_mu_);
    std::vector<SocketHandle> dead;
    for (SocketHandle fd : sse_fds_) {
        // Non-blocking send: if the socket buffer can't accept 12 bytes
        // immediately, the client is too far behind — treat as dead.
        ssize_t n = ::send(fd, ping, sizeof(ping) - 1, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n <= 0) {
            dead.push_back(fd);
        }
    }
    for (SocketHandle fd : dead) {
        socket_close(fd);
        sse_fds_.erase(std::remove(sse_fds_.begin(), sse_fds_.end(), fd),
                       sse_fds_.end());
    }
}

// A closed status page keeps its slot until a send to it fails (an event, or the second idle heartbeat). When the
// list is full, the subscribers whose peer has closed leave first, so reloads do not use up the cap.
void HttpServer::sse_drop_closed_at_cap() {
    std::lock_guard<std::mutex> send_lk(sse_send_mu_);
    std::lock_guard<std::mutex> lk(sse_mu_);
    if (sse_fds_.size() + sse_pending_ < kMaxStatusSubscribers) return;
    sse_fds_.erase(std::remove_if(sse_fds_.begin(), sse_fds_.end(), [](SocketHandle fd) {
        if (http_detail::inspect_peer_socket(fd) == http_detail::PeerSocketState::Connected) return false;
        socket_close(fd);
        return true;
    }), sse_fds_.end());
}

HttpServer::~HttpServer() {
    shutdown();
    #ifdef LUCE_HAS_CURL
    curl_global_cleanup();
    #endif
}

void HttpServer::shutdown() {
    // Signal worker and accept loop to stop.
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        stopping_.store(true);
    }
    queue_cv_.notify_all();
    if (socket_is_valid(listen_fd_)) {
        socket_close(listen_fd_);
        listen_fd_ = kInvalidSocket;
    }
    engine_.stop_serving();
    cancel_queued_residency_ops();
    cancel_queued_cache_ops();
    if (thermal_hint_thread_.joinable()) thermal_hint_thread_.join();

    // Close SSE client connections.
    {
        std::lock_guard<std::mutex> send_lk(sse_send_mu_);
        std::lock_guard<std::mutex> lk(sse_mu_);
        for (SocketHandle fd : sse_fds_) socket_close(fd);
        sse_fds_.clear();
    }

    // Drain any pending jobs.
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        while (queue_head_) {
            ServerJob * j = queue_head_;
            queue_head_ = j->next;
            j->next = nullptr;
            std::lock_guard<std::mutex> jlk(j->mu);
            j->done = true;
            j->cv.notify_one();
        }
        queue_tail_ = nullptr;
    }

    // Graceful shutdown is one last eviction: write each conversation's
    // newest snapshot and the heads. Safe without locking — the worker is
    // joined. A crash or kill -9 loses what was only in RAM.
    flush_sessions_to_disk("shutdown");
}

bool HttpServer::start_worker() {
    refresh_residency();
    // LuceEngine owns the serving thread: a backend-provided sequence engine
    // replaces the one-request worker with the concurrent scheduler.
    // Upstream forwarding stays on the classic path even when the local
    // backend exposes an engine.
    const bool allow_concurrent = config_.pflash_upstream_base.empty();
    // The load's slots and KV pool, before the first request can read them
    // and before the serving thread, the engine's one caller, starts. The
    // one-request worker has one slot whose cache holds the whole context.
    if (BatchEngine * engine = allow_concurrent ? backend_.batch_engine() : nullptr) {
        has_batch_engine_.store(true, std::memory_order_release);
        load_.configure(engine->slot_count(), engine->kv_pool_tokens().total);
    } else {
        has_batch_engine_.store(false, std::memory_order_release);
        load_.configure(1, config_.max_ctx);
    }
    luce::engine::LuceEngine::ServingLoops loops;
    loops.serial = [this]() { worker_loop(); };
    loops.concurrent =
        [this](BatchEngine & engine) { scheduler_loop(engine); };
    loops.request_stop = [this]() {
        request_stop();
        queue_cv_.notify_all();
    };
    if (!engine_.start_serving(std::move(loops), allow_concurrent)) {
        std::fprintf(stderr, "[server] failed to start LuceEngine\n");
        return false;
    }
    return true;
}

int HttpServer::run(const std::vector<HttpServer *> & models) {
    if (!models.empty()) {
        if (models.size() < 2 || models.front() != this) {
            std::fprintf(stderr, "[server] model routing requires this listener first and at least two models\n");
            return 2;
        }
        std::unordered_set<std::string> names;
        std::unordered_set<ModelBackend *> backends;
        for (HttpServer * model : models) {
            BatchEngine * engine = model ? model->backend_.batch_engine() : nullptr;
            if (!model || (engine && engine->slot_count() < 1) ||
                model->engine_.is_serving() ||
                !model->config_.pflash_upstream_base.empty() ||
                model->config_.model_name.empty() || model->config_.model_name == "auto" ||
                !names.insert(model->config_.model_name).second ||
                !backends.insert(&model->backend_).second) {
                std::fprintf(stderr, "[server] model routing requires distinct local backends and unique names other than auto\n");
                return 2;
            }
        }
        for (HttpServer * model : models) {
            BatchEngine * engine = model->backend_.batch_engine();
            models_.push_back({model, engine ? engine->slot_count() : 1});
            // CORS belongs to the one listener even when a peer formats output.
            model->config_.enable_cors = config_.enable_cors;
        }
    }

    // Every model is loaded and no worker has started: resolve one shared
    // host-memory allowance without granting each model the whole machine.
    const std::vector<HttpServer *> budget_models = models.empty()
        ? std::vector<HttpServer *>{this} : models;
    size_t explicit_bytes = 0, automatic_models = 0;
    for (auto * model : budget_models) {
        const size_t requested = model->config_.decode_kv_offload_bytes;
        auto * engine = model->backend_.batch_engine();
        if (requested == luce::common::kAutoKvOffloadBytes) {
            if (engine && engine->slot_count() > 1 && engine->kv_offload_capacity()) ++automatic_models;
        } else {
            explicit_bytes += std::min(requested,
                luce::common::kAutoKvOffloadBytes - explicit_bytes);
        }
    }
    const size_t available = automatic_models
        ? luce::common::available_kv_offload_memory().value_or(0) : 0;
    for (auto * model : budget_models) {
        auto & budget = model->config_.decode_kv_offload_bytes;
        if (budget != luce::common::kAutoKvOffloadBytes) continue;
        auto * engine = model->backend_.batch_engine();
        budget = engine && engine->slot_count() > 1
            ? luce::common::auto_kv_offload_budget(engine->kv_offload_capacity(),
                available, explicit_bytes, automatic_models) : 0;
        std::fprintf(stderr, "[server] model %s automatic decode KV offload budget: %zu bytes\n",
                     model->config_.model_name.c_str(), budget);
    }

#if !defined(_WIN32)
    // Ignore SIGPIPE so send() returns EPIPE instead of killing the process.
    signal(SIGPIPE, SIG_IGN);
#else
    // Initialise Winsock — required before any socket call on Windows.
    WSADATA wsa_data;
    const int wsa_error = WSAStartup(MAKEWORD(2, 2), &wsa_data);
    if (wsa_error != 0) {
        std::fprintf(stderr, "[server] WSAStartup() failed: %d\n", wsa_error);
        return 1;
    }
#endif

    // Create listen socket.
    listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (!socket_is_valid(listen_fd_)) {
        std::fprintf(stderr, "[server] socket() failed: %s\n", sock_strerror());
        return 1;
    }

    int yes = 1;
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, SETSOCKOPT_CAST &yes, sizeof(yes));

    struct sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)config_.port);
    if (inet_pton(AF_INET, config_.host.c_str(), &sa.sin_addr) != 1) {
        std::fprintf(stderr, "[server] invalid host address: %s\n", config_.host.c_str());
        socket_close(listen_fd_);
        listen_fd_ = kInvalidSocket;
        return 1;
    }

    if (bind(listen_fd_, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        std::fprintf(stderr, "[server] bind(%s:%d) failed: %s\n",
                     config_.host.c_str(), config_.port, sock_strerror());
        socket_close(listen_fd_);
        listen_fd_ = kInvalidSocket;
        return 1;
    }

    if (listen(listen_fd_, 128) < 0) {
        std::fprintf(stderr, "[server] listen() failed: %s\n", sock_strerror());
        socket_close(listen_fd_);
        listen_fd_ = kInvalidSocket;
        return 1;
    }

    // Non-blocking listen socket so the accept loop polls stopping_ on a short
    // timeout. This guarantees the loop exits on SIGTERM/SIGINT regardless of
    // which thread the signal handler runs on (it only sets the atomic flag).
    {
        int fl = sock_get_flags(listen_fd_);
        if (fl < 0) { /* Windows: ioctlsocket sets non-block directly */ }
        sock_set_nonblock(listen_fd_);
        if (false) {
            std::fprintf(stderr, "[server] fcntl(O_NONBLOCK) failed: %s\n", "n/a");
            socket_close(listen_fd_);
            listen_fd_ = kInvalidSocket;
            return 1;
        }
    }

    std::fprintf(stderr, "[server] listening on http://%s:%d\n",
                 config_.host.c_str(), config_.port);

    if (models_.empty()) {
        if (!start_worker()) return 1;
    } else {
        for (size_t i = 0; i < models_.size(); ++i) {
            if (!models_[i].server->start_worker()) {
                for (size_t j = 0; j < i; ++j)
                    models_[j].server->engine_.stop_serving();
                return 1;
            }
        }
    }
    if (!config_.thermal_hint_file.empty()) {
        thermal_hint_thread_ = std::thread([this]() { thermal_hint_writer_loop(); });
    }

    // Accept loop.
    while (!stopping_.load()) {
        struct pollfd pfd{listen_fd_, POLLIN, 0};
        int pr = poll(&pfd, 1, 200 /* ms */);
        if (pr <= 0) {
            // 0 = timeout (re-check stopping_); <0 with EINTR = signal. Both loop.
            if (pr < 0 && !sock_is_eintr(sock_errno())) {
                std::fprintf(stderr, "[server] poll() error: %s\n", sock_strerror());
            }
            continue;
        }

        struct sockaddr_in client_sa{};
        socklen_t client_len = sizeof(client_sa);
        SocketHandle client_fd = accept(
            listen_fd_, (struct sockaddr *)&client_sa, &client_len);
        if (!socket_is_valid(client_fd)) {
            if (stopping_.load()) break;
            if (sock_is_eintr(sock_errno()) || sock_is_eagain(sock_errno())) continue;
            std::fprintf(stderr, "[server] accept() error: %s\n", sock_strerror());
            continue;
        }

        // Disable Nagle for low-latency SSE streaming.
        int flag = 1;
        setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, SETSOCKOPT_CAST &flag, sizeof(flag));

        if (active_clients_.load() >= kMaxConnections) {
            send_busy_503(client_fd);
            socket_close(client_fd);
            continue;
        }

        // Spawn client thread (detached — client_main owns the fd).
        active_clients_.fetch_add(1);
        const auto client_done = [this]() {
            // Publish completion under the same lock used by run()'s wait.
            // Once it observes zero, no detached handler may touch this object.
            std::lock_guard<std::mutex> lk(clients_mu_);
            if (active_clients_.fetch_sub(1) == 1) clients_cv_.notify_all();
        };
        try {
            std::thread([this, client_fd, client_done]() {
                // One request must never end the server: what its handler
                // throws stops that request only. The handler closes the
                // socket, or hands it to the status stream, as the last thing
                // before it returns, so one that threw left it open: it is
                // closed here, or each such request would leak a descriptor.
                try {
                    handle_client(client_fd);
                } catch (const std::exception & e) {
                    std::fprintf(stderr, "[server] request failed: %s\n", e.what());
                    socket_close(client_fd);
                } catch (...) {
                    std::fprintf(stderr, "[server] request failed: unknown error\n");
                    socket_close(client_fd);
                }
                client_done();
            }).detach();
        } catch (const std::system_error & e) {
            // No thread for this connection (too many open): drop it, keep serving.
            std::fprintf(stderr, "[server] could not start a request thread: %s\n", e.what());
            socket_close(client_fd);
            client_done();
        }
    }

    auto stop_worker = [](HttpServer * server) {
        server->request_stop();
        server->queue_cv_.notify_all();
    };
    routing_cv_.notify_all();
    stop_worker(this);
    for (auto & model : models_) stop_worker(model.server);
    engine_.stop_serving();
    for (auto & model : models_) model.server->engine_.stop_serving();
    if (thermal_hint_thread_.joinable()) thermal_hint_thread_.join();
    // The serving thread is gone: residency and cache operations still queued never run.
    cancel_queued_residency_ops();
    cancel_queued_cache_ops();
    for (auto & model : models_) {
        if (model.server == this) continue;
        model.server->cancel_queued_residency_ops();
        model.server->cancel_queued_cache_ops();
    }

    // Every handler borrows a model context. Do not destroy those contexts
    // after an arbitrary grace period. Reads poll stopping_; workers have
    // retired all jobs and unblocked their client monitors before this wait.
    {
        std::unique_lock<std::mutex> lk(clients_mu_);
        clients_cv_.wait(lk, [this]() { return active_clients_.load() == 0; });
    }

    // Graceful shutdown is one last eviction (worker joined: no race on the
    // prefix cache).
    flush_sessions_to_disk("shutdown");

#if defined(_WIN32)
    // Status-event sockets remain owned until shutdown(). Keep Winsock alive
    // for their cleanup; the process reclaims the global runtime on exit.
#endif

    return 0;
}

// ─── Client thread ──────────────────────────────────────────────────────

void HttpServer::handle_client(SocketHandle fd) {
    HttpRequest hr;
    if (const int status = read_http_request(fd, hr)) {
        send_error(fd, status, status == 408 ? "request timeout" : "bad HTTP request");
        socket_close(fd);
        return;
    }

    // CORS preflight.
    if (hr.method == "OPTIONS") {
        send_response(fd, 204, "", "");
        socket_close(fd);
        return;
    }

    // Health check.
    if (hr.method == "GET" && (hr.path == "/health" || hr.path == "/")) {
        send_response(fd, 200, "application/json", "{\"status\":\"ok\"}\n");
        socket_close(fd);
        return;
    }

    // Model switching: what the model holds on its GPUs, and releasing or
    // reinstating them (residency.cpp, docs/specs/model-swap.md).
    if (hr.path == "/v1/residency" && (hr.method == "GET" || hr.method == "POST")) {
        handle_residency_request(fd, hr.method, hr.body);
        socket_close(fd);
        return;
    }

    // Thermal hint for the box fan controller (see ServerStatus::thermal_hint).
    if (hr.method == "GET" && hr.path == "/v1/lucebox/thermal") {
        send_response(fd, 200, "application/json", thermal_hint_json().dump() + "\n");
        socket_close(fd);
        return;
    }

    if (!models_.empty() && hr.method == "GET") {
        if (hr.path == "/props" || hr.path == "/status/json") {
            json body = hr.path == "/props"
                ? build_props_body(config_, prefix_cache_, tool_memory_)
                : status_.to_json();
            if (hr.path == "/props") {
                overlay_live_kvflash_props(body, backend_);
                body["memory"] = memory_json();
                body["load"] = load_.to_json();
                body["shared_prefixes"] = {
                    {"mode", shared_prefix_mode_name(config_.shared_prefix)},
                    {"pins", shared_prefix_pins_ ? shared_prefix_pins_->size() : 0}};
            }
            if (hr.path == "/props" && body.contains("pflash") &&
                body["pflash"].value("enabled", false)) {
                body["pflash"]["failures"] = pflash_failure_counters_json();
                if (auto unified = pflash_unified_json(); !unified.is_null()) {
                    body["pflash"]["unified"] = std::move(unified);
                }
            }
            body.update(model_routing_status());
            send_response(fd, 200, "application/json", wire_json(body) + "\n");
            socket_close(fd);
            return;
        }
        if (hr.path == "/status" || hr.path == "/status/events") {
            send_error(fd, 404, "multi-model status is available at /status/json");
            socket_close(fd);
            return;
        }
    }

    // Introspection: server config + cache stats + arch + capabilities.
    if (hr.method == "GET" && hr.path == "/props") {
        json body = build_props_body(config_, prefix_cache_, tool_memory_);
        overlay_live_kvflash_props(body, backend_);
        body["memory"] = memory_json();
        body["load"] = load_.to_json();
        body["shared_prefixes"] = {
            {"mode", shared_prefix_mode_name(config_.shared_prefix)},
            {"pins", shared_prefix_pins_ ? shared_prefix_pins_->size() : 0}};
        if (body.contains("pflash") && body["pflash"].value("enabled", false)) {
            body["pflash"]["failures"] = pflash_failure_counters_json();
            if (auto unified = pflash_unified_json(); !unified.is_null()) {
                body["pflash"]["unified"] = std::move(unified);
            }
        }
        send_response(fd, 200, "application/json", wire_json(body) + "\n");
        socket_close(fd);
        return;
    }

    // Status page: serve HTML file from disk.
    if (hr.method == "GET" && hr.path == "/status") {
        if (status_html_path_.empty()) {
            send_error(fd, 404,
                "status.html not found. Set LUCE_SHARE_DIR or place it in share/status.html");
            socket_close(fd);
            return;
        }
        std::ifstream ifs(status_html_path_);
        if (!ifs.is_open()) {
            send_error(fd, 500, "failed to open status.html");
            socket_close(fd);
            return;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        send_response(fd, 200, "text/html; charset=utf-8", oss.str());
        socket_close(fd);
        return;
    }

    // Status JSON snapshot (for non-SSE clients / debugging).
    if (hr.method == "GET" && hr.path == "/status/json") {
        send_response(fd, 200, "application/json",
            status_.to_json().dump(-1, ' ', false, json::error_handler_t::replace) + "\n");
        socket_close(fd);
        return;
    }

    // Status SSE stream: hold connection open and push updates.
    if (hr.method == "GET" && hr.path == "/status/events") {
        sse_drop_closed_at_cap();
        {
            std::lock_guard<std::mutex> lk(sse_mu_);
            if (stopping_.load()) {
                socket_close(fd);
                return;
            }
            // A slot is reserved here, counting live and pending subscribers, so
            // two handlers cannot both pass for the last slot. The socket writes
            // below stay outside the mutex.
            if (sse_fds_.size() + sse_pending_ >= kMaxStatusSubscribers) {
                send_busy_503(fd);
                socket_close(fd);
                return;
            }
            ++sse_pending_;
        }
        // Send SSE headers.
        const char * headers =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: keep-alive\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "\r\n";
        // Send initial state immediately.
        const std::string initial = status_.to_sse_event();
        if (!send_all(fd, headers, std::strlen(headers)) ||
            !send_all(fd, initial.data(), initial.size())) {
            std::lock_guard<std::mutex> lk(sse_mu_);
            --sse_pending_;
            socket_close(fd);
            return;
        }
        // Register for future broadcasts. The fd is NOT closed here — it stays
        // open until the client disconnects (detected on next broadcast send).
        {
            std::lock_guard<std::mutex> lk(sse_mu_);
            --sse_pending_;   // the reservation becomes the registration
            if (stopping_.load()) {
                socket_close(fd);
                return;
            }
            sse_fds_.push_back(fd);
        }
        return;  // Do NOT close fd — it's now owned by the SSE broadcast loop.
    }

    // Models endpoint (including the existing Codex discovery schema).
    // Shared prefixes (kv/prefix_pins.h): list the pins, or drop one.
    static const std::string kSharedPrefixes = "/v1/cache/shared-prefixes";
    if (hr.path == kSharedPrefixes && hr.method == "GET") {
        json data = shared_prefixes_json();
        for (const auto & routed : models_) {
            if (routed.server == this) continue;
            for (auto pin : routed.server->shared_prefixes_json()) {
                pin["model"] = routed.server->config_.model_name;
                data.push_back(std::move(pin));
            }
        }
        send_response(fd, 200, "application/json",
                      wire_json(json{{"object", "list"}, {"data", data}}) + "\n");
        socket_close(fd);
        return;
    }
    if (hr.method == "DELETE" && hr.path.rfind(kSharedPrefixes + "/", 0) == 0) {
        const std::string id = hr.path.substr(kSharedPrefixes.size() + 1);
        bool removed = kv_cache_.unpin(id);
        for (const auto & routed : models_) {
            if (routed.server != this) removed = routed.server->kv_cache_.unpin(id) || removed;
        }
        if (removed) {
            send_response(fd, 200, "application/json",
                          wire_json(json{{"id", id}, {"object", "shared_prefix"}, {"deleted", true}}) + "\n");
        } else {
            send_error(fd, 404, "no shared prefix " + id);
        }
        socket_close(fd);
        return;
    }

    if (hr.method == "GET" && hr.path == "/v1/cache/entries") {
        json models_arr = json::array();
        models_arr.push_back(cache_entries_json());
        for (const auto & routed : models_) {
            if (routed.server == this) continue;
            models_arr.push_back(routed.server->cache_entries_json());
        }
        if (models_arr.size() > 1) {
            std::unordered_map<std::string, std::unordered_set<std::string>> active_layouts_by_dir;
            for (const auto & model_obj : models_arr) {
                const std::string dir = model_obj.value("disk_dir", std::string());
                if (dir.empty()) continue;
                const std::string layout = model_obj.value("disk_layout", std::string());
                if (!layout.empty()) active_layouts_by_dir[dir].insert(layout);
                const auto entries_it = model_obj.find("disk_entries");
                if (entries_it == model_obj.end() || !entries_it->is_array()) continue;
                for (const auto & e : *entries_it) {
                    if (e.value("active_layout", false)) {
                        const std::string lid = e.value("layout_id", std::string());
                        if (!lid.empty()) active_layouts_by_dir[dir].insert(lid);
                    }
                }
            }
            std::unordered_map<std::string, std::unordered_set<std::string>> seen_inactive_by_dir;
            for (auto & model_obj : models_arr) {
                const std::string dir = model_obj.value("disk_dir", std::string());
                if (dir.empty()) continue;
                auto entries_it = model_obj.find("disk_entries");
                if (entries_it == model_obj.end() || !entries_it->is_array()) continue;
                const auto & active_layouts = active_layouts_by_dir[dir];
                auto & seen_inactive = seen_inactive_by_dir[dir];
                json filtered = json::array();
                for (auto & e : *entries_it) {
                    if (e.value("active_layout", false)) {
                        filtered.push_back(std::move(e));
                        continue;
                    }
                    const std::string lid = e.value("layout_id", std::string());
                    if (!lid.empty() && active_layouts.count(lid) != 0) continue;
                    const std::string rel = e.value("rel_path", std::string());
                    if (!rel.empty() && !seen_inactive.insert(rel).second) continue;
                    filtered.push_back(std::move(e));
                }
                *entries_it = std::move(filtered);
            }
        }
        send_response(fd, 200, "application/json",
                      wire_json(json{{"object", "cache_entries"},
                                     {"models", std::move(models_arr)}}) + "\n");
        socket_close(fd);
        return;
    }
    if (hr.method == "POST" && hr.path == "/v1/cache/clear") {
        handle_cache_clear_request(fd, hr.body);
        socket_close(fd);
        return;
    }

    if (hr.method == "GET" && hr.path == "/v1/models") {
        const bool codex_schema = hr.query.find("client_version") != std::string::npos;
        json response = model_list(config_, codex_schema);
        if (!models_.empty()) {
            const char * key = codex_schema ? "models" : "data";
            for (size_t i = 0; i < models_.size(); ++i) {
                const auto & cfg = models_[i].server->config_;
                if (i != 0) response[key].push_back(model_list(cfg, codex_schema)[key][0]);
            }
        }
        send_response(fd, 200, "application/json", wire_json(response) + "\n");
        socket_close(fd);
        return;
    }

    // Route POST endpoints.
    if (!route_request(fd, hr)) {
        send_error(fd, 404, "unknown endpoint");
    }
    socket_close(fd);
}

// Endpoint structure is parsed once by the listener. Model defaults, templates
// and token IDs are resolved only by the selected model's handler.
bool HttpServer::route_model_request(SocketHandle fd, ParsedRequest & req,
                                     bool count_only) {
    json & body = req.raw_body;
    const std::string requested = body.value("model", std::string());
    const bool unnamed = requested.empty() || requested == "auto";
    if (count_only && unnamed) {
        send_error(fd, 400, "token counting requires an explicit model name");
        return true;
    }
    // Generation always follows operator priority. Only token counting needs
    // an explicit tokenizer, since no generating model has been selected yet.
    const bool automatic = !count_only;

    // A routing reservation owns a backend slot through retirement and output
    // draining. Engine admission, on its worker, remains the KV authority.
    struct Reservation {
        HttpServer & owner;
        RoutedModel * model;
        RoutingAdmission admission = RoutingAdmission::handled;
        ~Reservation() {
            if (!model) return;
            std::lock_guard<std::mutex> lock(owner.routing_mu_);
            --model->in_flight;
            // Busy/unfit probes released no engine capacity. Waking peers
            // here makes waiting clients repeatedly trigger each other.
            if (admission == RoutingAdmission::handled) owner.routing_cv_.notify_all();
        }
    };
    struct Waiting {
        HttpServer & owner;
        bool active = false;
        ~Waiting() {
            if (!active) return;
            std::lock_guard<std::mutex> lock(owner.routing_mu_);
            --owner.routing_waiters_;
        }
    } waiting{*this};

    std::unordered_set<HttpServer *> unfit;
    for (;;) {
        if (http_detail::inspect_peer_socket(fd) ==
                http_detail::PeerSocketState::Disconnected) return true;
        bool known = automatic;
        for (auto & model : models_) {
            if (!automatic && requested != model.server->config_.model_name) continue;
            known = true;
            if (unfit.count(model.server)) continue;
            {
                std::lock_guard<std::mutex> lock(routing_mu_);
                if (stopping_.load()) break;
                if (!count_only && model.in_flight >= model.capacity) continue;
                if (!count_only) ++model.in_flight;
                if (waiting.active) {
                    --routing_waiters_;
                    waiting.active = false;
                }
            }
            Reservation reservation{*this, count_only ? nullptr : &model};
            std::optional<luce::common::ClientRequestGuard> model_req_guard;
            if (!count_only) {
                model_req_guard.emplace(model.server->status_, req.background);
            }
            // Always restart from the endpoint parse, before any model-specific
            // template, tokenizer, reasoning or sampler defaults were applied.
            ParsedRequest attempt = req;
            attempt.raw_body["model"] = model.server->config_.model_name;
            model.server->handle_model_request(fd, attempt, count_only,
                                               &reservation.admission);
            if (reservation.admission == RoutingAdmission::handled) return true;
            if (reservation.admission == RoutingAdmission::unfit) {
                if (!automatic) {
                    send_error(fd, 400, "request exceeds model context or KV pool capacity");
                    return true;
                }
                unfit.insert(model.server);
            }
        }
        if (unfit.size() == models_.size()) {
            send_error(fd, 400, "request exceeds the context or KV pool capacity of every model");
            return true;
        }
        if (!known) {
            send_error(fd, 404, "unknown model '" + requested + "'");
            return true;
        }
        if (!automatic || stopping_.load()) {
            send_error(fd, 503, "no available model capacity or server stopping");
            return true;
        }
        std::unique_lock<std::mutex> lock(routing_mu_);
        if (!waiting.active) {
            if (routing_waiters_ >= config_.routing_queue_limit) {
                lock.unlock();
                send_error(fd, 503, "model routing waiting queue is full");
                return true;
            }
            ++routing_waiters_;
            waiting.active = true;
        }
        // Capacity can also change inside an engine without HTTP retirement.
        // A bounded retry probes that state on its owning worker and observes
        // cancellation/shutdown even when all model reservations stay occupied.
        routing_cv_.wait_for(lock, kClientMonitorInterval);
        lock.unlock();
        if (http_detail::inspect_peer_socket(fd) ==
                http_detail::PeerSocketState::Disconnected) return true;
    }
}

json HttpServer::model_routing_status() {
    json models = json::array();
    std::lock_guard<std::mutex> lock(routing_mu_);
    for (const auto & model : models_) {
        HttpServer & server = *model.server;
        json props = build_props_body(
            server.config_, server.prefix_cache_, server.tool_memory_);
        overlay_live_kvflash_props(props, server.backend_);
        props["memory"] = server.memory_json();
        props["load"] = server.load_.to_json();
        models.push_back({{"id", server.config_.model_name},
            {"capacity", model.capacity}, {"in_flight", model.in_flight},
            {"execution_mode", server.backend_.batch_engine() ? "batched" : "single-request"},
            {"target_device", server.config_.target_device},
            {"draft_device", server.config_.draft_device},
            {"max_context", server.config_.max_ctx},
            {"props", std::move(props)},
            {"status", server.status_.to_json()}});
    }
    return {{"routing", "primary-first"}, {"waiting", routing_waiters_},
            {"queue_limit", config_.routing_queue_limit}, {"models", models}};
}

// ─── Structured output ──────────────────────────────────────────────────

namespace http_detail {

nlohmann::ordered_json request_output_format(const std::string & body) {
    if (body.find("\"response_format\"") == std::string::npos &&
        body.find("\"output_format\"") == std::string::npos &&
        body.find("\"format\"") == std::string::npos) {
        return nullptr;
    }
    const auto ordered = nlohmann::ordered_json::parse(body, nullptr, false);
    if (!ordered.is_object()) return nullptr;
    if (ordered.contains("response_format")) return ordered["response_format"];
    if (ordered.contains("output_format")) return ordered["output_format"];
    const auto text = ordered.find("text");
    if (text != ordered.end() && text->is_object() && text->contains("format")) {
        return (*text)["format"];
    }
    return nullptr;
}

// A string member of a client object; "" when it is absent or not a string.
// (json::value would throw on a client's {"type": 1}.)
template <typename Json>
std::string string_member(const Json & object, const char * key) {
    if (!object.is_object()) return {};
    const auto it = object.find(key);
    return it != object.end() && it->is_string() ? it->template get<std::string>()
                                                 : std::string();
}

bool output_format_schema(const nlohmann::ordered_json & format,
                          nlohmann::ordered_json & schema, std::string & error) {
    schema = nullptr;
    if (format.is_null()) return true;
    if (!format.is_object()) {
        error = "response_format must be an object";
        return false;
    }
    if (format.contains("type") && !format["type"].is_string()) {
        error = "response_format type must be a string";
        return false;
    }
    const std::string type = string_member(format, "type");
    if (type.empty() || type == "text") return true;
    if (type == "grammar") {
        if (format.contains("schema") || format.contains("json_schema")) {
            error = "cannot specify schema with type grammar in response_format";
            return false;
        }
        if (!format.contains("grammar") || !format["grammar"].is_string()) {
            error = "response_format grammar must be a string";
            return false;
        }
        return true;
    }
    if (type == "json_object") {
        // A schema beside json_object narrows it, as in llama-server.
        schema = format.contains("schema") ? format["schema"]
                                           : nlohmann::ordered_json::object();
    } else if (type == "json_schema") {
        // Chat completions nest the schema under json_schema; responses and
        // messages put it on the format itself.
        const auto & holder = format.contains("json_schema") ? format["json_schema"] : format;
        schema = holder.is_object() && holder.contains("schema")
            ? holder["schema"] : nlohmann::ordered_json::object();
    } else {
        error = "response_format type must be text, json_object, json_schema or grammar, not '" +
                type + "'";
        return false;
    }
    if (!schema.is_object()) {
        error = "the response_format schema must be a JSON object";
        return false;
    }
    if (schema.empty()) schema["type"] = "object";  // an empty schema means any object
    return true;
}

bool tool_choice_requires_call(const json & tool_choice) {
    if (tool_choice.is_string()) {
        return tool_choice == "required" || tool_choice == "any";
    }
    if (!tool_choice.is_object()) return false;
    const std::string type = string_member(tool_choice, "type");
    return type == "any" || type == "tool" || type == "function" ||
           tool_choice.contains("function");
}

static std::string gbnf_literal(const std::string & text) {
    std::string out = "\"";
    for (const char c : text) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out += c;
        }
    }
    return out + "\"";
}

std::string output_constraint_grammar(const nlohmann::ordered_json & schema,
                                      const std::vector<std::string> & tool_openers) {
    return build_grammar([&](const GrammarBuilder & builder) {
        std::string replies;
        if (!schema.is_null()) {
            auto resolved = schema;
            builder.resolve_refs(resolved);
            replies = builder.add_schema("reply", resolved);
        }
        if (!tool_openers.empty()) {
            std::string openers;
            for (const auto & opener : tool_openers) {
                if (!openers.empty()) openers += " | ";
                openers += gbnf_literal(opener);
            }
            // The grammar only admits the opener; the tool parser reads the
            // call, and the constraint lets go of the output once it starts.
            if (!replies.empty()) replies += " | ";
            replies += builder.add_rule("tool-call", "(" + openers + ") .*");
        }
        builder.add_rule("root", "[ \\t\\n]{0,4} (" + replies + ")");
    });
}

std::string default_thinking_marker(const std::string & arch,
                                    const std::string & card_marker) {
    if (!card_marker.empty()) return card_marker;
    if (arch == "gemma4") return "<channel|>";
    if (arch_is_inkling2_family(arch)) return "<|end_message|>";
    if (arch == "muse_glimmer" || arch == "muse-glimmer") return "<|eom|>";
    if (arch == "nemochonk") return "[/THINK]";
    return "</think>";
}

// What a model that decides itself whether to think opens its thinking with.
// Empty for one whose prompt opens it.
static std::string default_thinking_open(const std::string & arch) {
    if (arch == "gemma4") return "<|channel>";
    if (arch_is_inkling2_family(arch)) return "<|message_model|><|content_thinking|>";
    if (arch == "muse_glimmer" || arch == "muse-glimmer") return " to=self<|message|>";
    if (arch == "nemochonk") return "[THINK]";
    return {};
}

static bool thinking_marker_is_structural(const Tokenizer & tokenizer,
                                          const std::vector<int32_t> & ids) {
    if (ids.empty()) return false;
    for (int32_t id : ids) {
        if (id < 0 || !tokenizer.is_added_token(id)) return false;
    }
    return true;
}

std::string configure_thinking_markers(ServerConfig & config,
                                       const Tokenizer & tokenizer,
                                       const std::string & card_marker,
                                       const std::string & card_hint) {
    const std::string marker = default_thinking_marker(config.arch, card_marker);
    const int32_t marker_id = tokenizer.token_to_id(marker);
    if (marker_id >= 0 && tokenizer.is_added_token(marker_id)) {
        config.think_marker_token_ids = {marker_id};
    } else {
        config.think_marker_token_ids = tokenizer.encode(marker);
    }
    const std::string open = default_thinking_open(config.arch);
    if (!open.empty()) {
        const int32_t open_id = tokenizer.token_to_id(open);
        config.think_open_token_ids = open_id >= 0
            ? std::vector<int32_t>{open_id}
            : tokenizer.encode(open);
    }
    config.think_close_token_ids.clear();
    if (config.hard_limit_reply_budget <= 0) {
        return {};
    }
    const bool muse = config.arch == "muse_glimmer" || config.arch == "muse-glimmer";
    // Muse's assistant turn is recipient-envelope messages; closing
    // thinking ends the current self message and opens a user answer.
    const std::string muse_close = "<|eom|><|start|>assistant to=user<|message|>";
    const std::string close_text = !card_hint.empty()
                                       ? card_hint
                                       : (muse ? muse_close : marker);
    config.think_close_token_ids = tokenizer.encode(close_text);
    return close_text;
}

bool thinking_tags_are_tokens(const ServerConfig & config,
                              const Tokenizer & tokenizer,
                              const std::string & chat_codec_id) {
    const auto has_added_marker = [&](const char * text) {
        const int32_t id = tokenizer.token_to_id(text);
        return id >= 0 && tokenizer.is_added_token(id);
    };
    if (config.arch == "nemochonk" || chat_codec_id.rfind("nemochonk/", 0) == 0) {
        return has_added_marker("[/THINK]");
    }
    if (config.arch == "gemma4") {
        return has_added_marker("<channel|>");
    }
    if (arch_is_inkling2_family(config.arch) || chat_codec_id.rfind("inkling2/", 0) == 0) {
        return has_added_marker("<|end_message|>") || think_close_token(tokenizer) >= 0;
    }
    if (!chat_codec_id.empty()) {
        return think_close_token(tokenizer) >= 0 ||
               thinking_marker_is_structural(tokenizer, config.think_marker_token_ids);
    }
    return false;
}

void configure_thinking_wait(OutputConstraint::Options & options,
                             const ServerConfig & config,
                             const Tokenizer & tokenizer,
                             const std::string & chat_codec_id) {
    const bool is_nemochonk = config.arch == "nemochonk" ||
        chat_codec_id.rfind("nemochonk/", 0) == 0;
    const std::string fallback_arch = is_nemochonk ? std::string("nemochonk") : config.arch;
    options.wait_for = config.think_marker_token_ids.empty()
        ? default_thinking_marker(fallback_arch)
        : tokenizer.decode(config.think_marker_token_ids);
    options.wait_for_token = -1;
    options.wait_for_tokens.clear();
    if (!thinking_tags_are_tokens(config, tokenizer, chat_codec_id)) {
        return;
    }
    if (!config.think_marker_token_ids.empty()) {
        // Only promote to structural token matching when every marker token is a
        // verified added/control token; ordinary BPE pieces must stay text-matched.
        if (thinking_marker_is_structural(tokenizer, config.think_marker_token_ids)) {
            options.wait_for_tokens = config.think_marker_token_ids;
            if (config.think_marker_token_ids.size() == 1) {
                options.wait_for_token = config.think_marker_token_ids.front();
            }
        }
        return;
    }
    int32_t close_id = -1;
    if (is_nemochonk) {
        const int32_t id = tokenizer.token_to_id("[/THINK]");
        if (id >= 0 && tokenizer.is_added_token(id)) close_id = id;
    } else if (config.arch == "gemma4") {
        const int32_t id = tokenizer.token_to_id("<channel|>");
        if (id >= 0 && tokenizer.is_added_token(id)) close_id = id;
    } else if (arch_is_inkling2_family(config.arch) || chat_codec_id.rfind("inkling2/", 0) == 0) {
        const int32_t id = tokenizer.token_to_id("<|end_message|>");
        if (id >= 0 && tokenizer.is_added_token(id)) close_id = id;
    } else {
        close_id = think_close_token(tokenizer);
    }
    if (close_id >= 0) {
        options.wait_for_token = close_id;
        options.wait_for_tokens = {close_id};
    }
}

json pflash_passthrough_body(
        const ServerConfig & config, const ParsedRequest & req,
        const std::string & upstream_model, int effective_max_output) {
    json body = req.raw_body;
    body["model"] = upstream_model;
    if (effective_max_output > 0) {
        body["max_tokens"] = effective_max_output;
        body.erase("max_completion_tokens");
        body.erase("max_output_tokens");
    }
    if (req.default_reasoning_applied && !config.default_reasoning_effort.empty()) {
        body["reasoning_effort"] = config.default_reasoning_effort;
    }
    return body;
}

}  // namespace http_detail

std::shared_ptr<const ConstraintVocab> HttpServer::output_constraint_vocab() {
    std::call_once(constraint_vocab_once_, [this] {
        std::vector<std::string> pieces((size_t) tokenizer_.vocab_size());
        for (int32_t id = 0; id < tokenizer_.vocab_size(); ++id) {
            pieces[(size_t) id] = tokenizer_.token_text(id);
        }
        constraint_vocab_ = ConstraintVocab::build(
            std::move(pieces), {tokenizer_.eos_id(), tokenizer_.eos_chat_id()});
    });
    return constraint_vocab_;
}

bool HttpServer::attach_output_constraint(SocketHandle fd, ParsedRequest & req) {
    nlohmann::ordered_json schema;
    std::string error;
    if (!http_detail::output_format_schema(req.output_format, schema, error)) {
        send_error(fd, 400, error);
        return false;
    }

    bool has_custom = req.has_custom_grammar;
    std::string custom_grammar = req.custom_grammar;
    if (!has_custom && !req.output_format.is_null() && req.output_format.is_object()) {
        const std::string type = http_detail::string_member(req.output_format, "type");
        if (type == "grammar" && req.output_format.contains("grammar") &&
            req.output_format["grammar"].is_string()) {
            custom_grammar = req.output_format["grammar"].get<std::string>();
            has_custom = true;
        }
    }

    if (has_custom && !schema.is_null()) {
        send_error(fd, 400, "cannot specify both grammar and response_format schema");
        return false;
    }

    const bool tools_off = tool_checks::tool_choice_is_none(req.tool_choice);
    const bool has_tools = has_declared_tool(req.tools) && !tools_off;
    const bool must_call = has_tools && http_detail::tool_choice_requires_call(req.tool_choice);

    if (has_custom && must_call) {
        send_error(fd, 400, "cannot specify custom grammar with required tool_choice");
        return false;
    }

    if (!has_custom && schema.is_null() && !must_call) return true;

    // With tools the reply may call one first; a forced call must. A codec
    // allows only its template's call format.
    std::vector<std::string> openers;
    if (has_tools) openers = chat_codec_ ? chat_codec_->tool_call_openers() : tool_call_openers(req.tools);
    if (has_tools && config_.arch == "gemma4") openers.push_back(GEMMA_CALL_OPEN);

    const bool is_custom = has_custom && !must_call;
    std::string grammar;
    if (is_custom) {
        grammar = std::move(custom_grammar);
    } else {
        try {
            grammar = http_detail::output_constraint_grammar(
                must_call ? nlohmann::ordered_json() : schema, openers);
        } catch (const std::exception & e) {
            send_error(fd, 400, std::string("response_format: ") + e.what());
            return false;
        }
    }

    auto matcher = gbnf::Matcher::compile(grammar, "root", error);
    if (!matcher) {
        send_error(fd, 400, (is_custom ? "grammar: " : "response_format: ") + error);
        return false;
    }
    OutputConstraint::Options options;
    if (req.started_in_thinking) {
        http_detail::configure_thinking_wait(
            options, config_, tokenizer_, chat_codec_ ? chat_codec_->id() : std::string());
    }
    options.release_prefixes = std::move(openers);
    options.calls_only = must_call;
    req.sampler.constraint = std::make_shared<OutputConstraint>(
        output_constraint_vocab(), std::move(matcher), std::move(options));
    return true;
}

// ─── Request parsing ────────────────────────────────────────────────────

// Fields shared by every endpoint: stream/model/max-tokens, sampler,
// tools, prefix-cache overrides, stop sequences.
bool HttpServer::parse_common_request_fields(
        SocketHandle fd, const json & body, ParsedRequest & req) {
    req.stream = body.value("stream", false);
    req.model = config_.model_name;
    req.disk_cache_policy = config_.disk_cache_policy;

    std::string grammar_error;
    if (!parse_grammar_from_body(body, req.custom_grammar, req.has_custom_grammar, grammar_error)) {
        send_error(fd, 400, grammar_error);
        return false;
    }

    resolve_request_max_output(body, config_, req);

    req.sampler = parse_request_sampler(body, config_.sampler_defaults);
    if (body.contains("tools")) {
        req.tools = sanitize_tool_definitions(body["tools"]);
    }
    if (!req.ordered_tools.is_null()) {
        req.ordered_tools = sanitize_tool_definitions(req.ordered_tools);
    }
    // Tool choice constraint for hint generation.
    if (body.contains("tool_choice")) req.tool_choice = body["tool_choice"];

    if (body.contains("prefix_cache") && body["prefix_cache"].is_object()) {
        const auto & prefix_cache = body["prefix_cache"];
        if (prefix_cache.contains("scope") && prefix_cache["scope"].is_string() &&
            !apply_request_scope_override(
                req.disk_cache_policy, prefix_cache["scope"].get<std::string>())) {
            send_error(fd, 400,
                "prefix_cache.scope must be off, full or a positive token count");
            return false;
        }
    }

    // Stop sequences — OpenAI uses "stop" (string or array), Anthropic
    // uses "stop_sequences" (array).
    if (body.contains("stop")) {
        const auto & stop = body["stop"];
        if (stop.is_string()) {
            std::string value = stop.get<std::string>();
            if (!value.empty()) req.stop_sequences.push_back(std::move(value));
        } else if (stop.is_array()) {
            for (const auto & item : stop) {
                if (!item.is_string()) continue;
                std::string value = item.get<std::string>();
                if (!value.empty()) req.stop_sequences.push_back(std::move(value));
            }
        }
    }
    if (body.contains("stop_sequences") && body["stop_sequences"].is_array()) {
        for (const auto & item : body["stop_sequences"]) {
            if (!item.is_string()) continue;
            std::string value = item.get<std::string>();
            if (!value.empty()) req.stop_sequences.push_back(std::move(value));
        }
    }
    return true;
}

// Path dispatch: sets the API format, response id, and message
// extraction for each supported dialect.
bool HttpServer::parse_endpoint_request(
        const std::string & path, const json & body, ParsedRequest & req,
        bool & count_tokens_only) {
    count_tokens_only = false;
    if (path == "/v1/chat/completions") {
        req.format = ApiFormat::OPENAI_CHAT;
        req.response_id = generate_id("chatcmpl");
        req.messages = require_messages_array(body);
        // Strip volatile billing header from messages[0] (OpenAI system).
        if (req.messages.is_array() && !req.messages.empty()) {
            auto & first_message = req.messages[0];
            if (first_message.is_object() &&
                first_message.value("role", "") == "system" &&
                first_message.contains("content") &&
                first_message["content"].is_string()) {
                first_message["content"] = normalize_system_for_cache(req.messages);
            }
        }
        return true;
    }
    if (path == "/v1/messages/count_tokens") {
        // Shares Anthropic's message parsing; the flag makes route_request
        // short-circuit before enqueueing a generation job.
        req.format = ApiFormat::ANTHROPIC;
        req.response_id = generate_id("count");
        req.messages = body.value("messages", json::array());
        normalize_anthropic_system(body, req.messages);
        count_tokens_only = true;
        return true;
    }
    if (path == "/v1/messages") {
        req.format = ApiFormat::ANTHROPIC;
        req.response_id = generate_id("msg");
        req.messages = require_messages_array(body);
        normalize_anthropic_system(body, req.messages);
        return true;
    }
    if (path == "/v1/responses") {
        req.format = ApiFormat::RESPONSES;
        req.response_id = generate_id("resp");
        // Responses API uses "input" instead of "messages".
        if (body.contains("input")) req.messages = body["input"];
        if (body.contains("instructions")) {
            // Strip billing header from codex instructions before hashing.
            std::string instructions = normalize_system_for_cache(body["instructions"]);
            json system_message = {{"role", "system"}, {"content", instructions}};
            if (req.messages.is_array()) {
                req.messages.insert(req.messages.begin(), system_message);
            } else {
                req.messages = json::array({
                    system_message,
                    {{"role", "user"},
                     {"content", body.value("input", json())}},
                });
            }
        }
        return true;
    }
    return false;
}

void apply_request_reasoning(
        const json & body, const ServerConfig & config, ParsedRequest & req) {
    // Explicit thinking budgets override reasoning-effort tiers. Template
    // kwargs can still override whether the rendered prompt enables thinking.
    // Default: thinking OFF (Qwen3.6 thinking wrecks DFlash acceptance
    // rates; clients opt in explicitly). Qwen3.8-Flash-Next's and NemoChonk's
    // own templates think by default, so they keep the budget envelope on
    // unless disabled.
    bool enable_thinking = config.arch == "qwen4exp" || config.arch == "nemochonk";
    int request_budget_tokens = -1;
    int request_reply_budget = -1;
    int effort_phase1_cap = -1;
    bool effort_set = false;
    bool effort_is_complex = false;
    bool client_chose_thinking = false;
    std::string normalized_effort;

    req.thinking_opt_in = enable_thinking;
    req.thinking_unbounded_total = false;
    req.per_req_phase1_cap = -1;
    req.per_req_reply_budget = -1;
    req.preserve_thinking = -1;
    // The model's API reads the effort words and the template's kwargs.
    const auto codec = model_chat_codec(config);

    auto apply_reasoning_effort = [&](const std::string & effort) {
        if (effort == "none" || (effort == "off" && codec && codec->off_disables_thinking())) {
            enable_thinking = false;
            normalized_effort.clear();
            effort_is_complex = false;
            effort_set = true;
            return;
        }

        // Five-tier vocabulary (spec §4.2), as the model's API reads the word.
        const std::string tier = codec ? codec->effort_tier(effort) : lucebox_effort_tier(effort);
        int tier_value = config.effort_tiers.high;
        if (tier == "low") tier_value = config.effort_tiers.low;
        else if (tier == "medium") tier_value = config.effort_tiers.medium;
        else if (tier == "x-high") tier_value = config.effort_tiers.x_high;
        else if (tier == "max") tier_value = config.effort_tiers.max;
        normalized_effort = codec ? codec->template_effort(tier) : tier;

        effort_phase1_cap = tier_value;
        effort_is_complex = (tier == "x-high" || tier == "max");
        effort_set = true;
        enable_thinking = true;
        // Spec §4.2: reasoning effort activates the budget envelope.
        req.thinking_opt_in = true;
    };

    if (body.contains("reasoning") && body["reasoning"].is_object()) {
        client_chose_thinking = true;
        const auto & reasoning = body["reasoning"];
        if (reasoning.contains("effort")) {
            apply_reasoning_effort(reasoning.value("effort", "high"));
        } else {
            enable_thinking = true;
        }
    }
    // An integer effort, where the template has its own scale.
    auto apply_integer_effort = [&](const json & value) {
        if (!codec || !codec->integer_effort() || !value.is_number_integer()) return;
        const int64_t effort = value.get<int64_t>();
        if (effort < 1 || effort > 100) return;
        client_chose_thinking = true;
        apply_reasoning_effort("high");
        normalized_effort = std::to_string(effort);
    };
    if (!effort_set && body.contains("reasoning_effort") &&
        body["reasoning_effort"].is_string()) {
        client_chose_thinking = true;
        apply_reasoning_effort(body["reasoning_effort"].get<std::string>());
    }
    if (!effort_set && body.contains("reasoning_effort")) apply_integer_effort(body["reasoning_effort"]);
    if (!effort_set && req.format == ApiFormat::ANTHROPIC &&
        body.contains("output_config") && body["output_config"].is_object() &&
        body["output_config"].contains("effort") &&
        body["output_config"]["effort"].is_string()) {
        client_chose_thinking = true;
        apply_reasoning_effort(body["output_config"]["effort"].get<std::string>());
    }
    if (body.contains("thinking") && body["thinking"].is_object()) {
        const auto & thinking = body["thinking"];
        bool thinking_disabled = false;
        // "adaptive" (Claude Code's default) leaves thinking to the model: the
        // same as no thinking field.
        if (thinking.contains("type") && thinking.value("type", "") != "adaptive") {
            client_chose_thinking = true;
            const bool enabled = thinking.value("type", "") == "enabled";
            enable_thinking = enabled;
            req.thinking_opt_in = enabled;
            thinking_disabled = !enabled;
        }
        // Ignore budget_tokens / reply_budget on an explicitly disabled
        // thinking object so a later enable_thinking=true kwarg cannot
        // resurrect tiny budgets from a disabled block.
        if (!thinking_disabled && thinking.contains("budget_tokens") &&
            thinking["budget_tokens"].is_number_integer()) {
            client_chose_thinking = true;
            request_budget_tokens = thinking["budget_tokens"].get<int>();
        }
        if (!thinking_disabled && thinking.contains("reply_budget") &&
            thinking["reply_budget"].is_number_integer()) {
            const int reply_budget = thinking["reply_budget"].get<int>();
            if (reply_budget >= 0) {
                client_chose_thinking = true;
                request_reply_budget = reply_budget;
            }
        }
    }
    if (body.contains("chat_template_kwargs") &&
        body["chat_template_kwargs"].is_object()) {
        const auto & kwargs = body["chat_template_kwargs"];
        if (!effort_set && kwargs.contains("reasoning_effort") &&
            kwargs["reasoning_effort"].is_string()) {
            client_chose_thinking = true;
            apply_reasoning_effort(
                kwargs["reasoning_effort"].get<std::string>());
        }
        if (!effort_set && kwargs.contains("reasoning_effort")) apply_integer_effort(kwargs["reasoning_effort"]);
        if (kwargs.contains("thinking") && kwargs["thinking"].is_boolean()) {
            client_chose_thinking = true;
            enable_thinking = kwargs["thinking"].get<bool>();
        }
        if (kwargs.contains("enable_thinking") &&
            kwargs["enable_thinking"].is_boolean()) {
            client_chose_thinking = true;
            enable_thinking = kwargs["enable_thinking"].get<bool>();
        }
        if (kwargs.contains("preserve_thinking") &&
            kwargs["preserve_thinking"].is_boolean()) {
            req.preserve_thinking = kwargs["preserve_thinking"].get<bool>() ? 1 : 0;
        }
        // DeepSeek's encoder option (encode_messages' drop_thinking).
        if (codec && codec->drop_thinking_kwarg() && kwargs.contains("drop_thinking") &&
            kwargs["drop_thinking"].is_boolean()) {
            req.preserve_thinking = kwargs["drop_thinking"].get<bool>() ? 0 : 1;
        }
    }
    // Server-level default (--reasoning-effort) when the request omits any
    // explicit thinking or reasoning control.
    req.default_reasoning_applied =
        !client_chose_thinking && !config.default_reasoning_effort.empty();
    if (req.default_reasoning_applied) {
        apply_reasoning_effort(config.default_reasoning_effort);
    }
    // Native codecs whose template cannot disable thinking (e.g. Mistral 5 /
    // NemoChonk, whose [MODEL_SETTINGS] only accepts low/high/max) still emit
    // [THINK] when thinking is disabled. Keep the budget force-close hook
    // armed whenever the native codec renders the prompt, without mutating
    // enable_thinking (custom --chat-template-file stays untouched) and
    // without shrinking the client's total max_tokens allowance.
    const bool native_cannot_disable =
        codec && !codec->supports_disabling_thinking() &&
        config.chat_template_src.empty() && config.chat_codec != "none";
    if (native_cannot_disable) {
        req.thinking_opt_in = true;
    }
    // The template's effort when thinking is on without one (DeepSeek: high).
    // Only API-style thinking.type="enabled" also selects the high budget
    // tier; bare template toggles affect rendering alone.
    if (enable_thinking && codec && normalized_effort.empty() &&
        !codec->default_effort().empty()) {
        normalized_effort = codec->default_effort();
        if (req.thinking_opt_in) {
            effort_phase1_cap = config.effort_tiers.high;
            effort_set = true;
        }
    }
    if (!enable_thinking) {
        normalized_effort.clear();
        if (native_cannot_disable) {
            req.thinking_unbounded_total = true;
        } else {
            req.thinking_opt_in = false;
        }
    }
    req.thinking_enabled = enable_thinking;
    req.reasoning_effort = normalized_effort;

    // Spec §4.3 combined precedence + §4.4 clamping: thinking.budget_tokens
    // (if set) wins over reasoning.effort for the phase-1 cap; either is
    // clamped to the server ceilings. When thinking was disabled on a native
    // codec that cannot disable it, keep per_req_phase1_cap / reply_budget
    // unset so the force-close guard preserves the client's max_tokens.
    if (req.thinking_enabled && req.thinking_opt_in && request_budget_tokens >= 0) {
        req.per_req_phase1_cap =
            (std::min)(request_budget_tokens, config.think_max_tokens);
        if (request_budget_tokens > config.think_max_tokens) {
            std::fprintf(stderr,
                "[server] thinking.budget_tokens=%d clamped to "
                "think_max_tokens=%d\n",
                request_budget_tokens, config.think_max_tokens);
        }
    } else if (req.thinking_enabled && req.thinking_opt_in && effort_set) {
        // Spec §4.4: when the client omitted max_tokens (leaving req.max_output
        // at default_max_tokens) and selected a complex tier ("x-high"/"max")
        // backed by a higher card ceiling (complex_problem_max_tokens), expand
        // req.max_output up to tier + reply reserve (bounded by the ceiling) so
        // the tier is not silently narrowed. Explicit client max_tokens and
        // non-complex tiers (low/medium/high) are never raised.
        if (!req.max_output_from_client &&
            effort_is_complex &&
            req.max_output == config.default_max_tokens &&
            effort_phase1_cap > 0) {
            const int64_t tier_needed =
                (int64_t) effort_phase1_cap +
                (int64_t) (std::max)(0, config.hard_limit_reply_budget);
            const int ceiling = config.effective_max_output_ceiling();
            const int target = (int) (std::min)(tier_needed, (int64_t) ceiling);
            if (target > req.max_output) {
                req.max_output = target;
            }
        }
        // Effective cap is min(tier value, max_tokens - reply reserve).
        const int reply_reserve = luce::common::reply_reserve_within(
            config.hard_limit_reply_budget, req.max_output);
        const int max_output_phase1_room =
            (std::max)(0, req.max_output - reply_reserve);
        req.per_req_phase1_cap =
            (std::min)(effort_phase1_cap, max_output_phase1_room);
        if (effort_phase1_cap > max_output_phase1_room) {
            std::fprintf(stderr,
                "[server] reasoning.effort tier=%d narrowed to %d "
                "(max_tokens=%d - reply reserve=%d); "
                "pass a larger max_tokens to use the full tier budget\n",
                effort_phase1_cap, req.per_req_phase1_cap,
                req.max_output, reply_reserve);
        }
    }
    if (req.thinking_enabled && req.thinking_opt_in && request_reply_budget >= 0) {
        req.per_req_reply_budget =
            (std::min)(request_reply_budget, config.hard_limit_reply_budget);
        if (request_reply_budget > config.hard_limit_reply_budget) {
            std::fprintf(stderr,
                "[server] thinking.reply_budget=%d clamped to "
                "hard_limit_reply_budget=%d\n",
                request_reply_budget, config.hard_limit_reply_budget);
        }
    }
    // (The effort tier doesn't influence reply_budget — spec §4.2: the
    // reply reserve falls back to --hard-limit-reply-budget.)
}

// The request's tool definitions in the client's key order (none once a
// caller has emptied req.tools).
static nlohmann::ordered_json prompt_tools(const ParsedRequest & req) {
    if (!req.tools.is_array() || req.tools.empty()) return nullptr;
    if (req.ordered_tools.is_array() && req.ordered_tools.size() == req.tools.size()) {
        return req.ordered_tools;
    }
    return req.tools;
}

static bool render_with_codec(
        const ChatCodec & codec, const std::string & image_marker, TurnMemory & memory,
        const std::vector<ChatMessage> & chat_messages, const ParsedRequest & req,
        bool add_generation_prompt, RenderedPrompt & prompt, std::string & error) {
    const nlohmann::ordered_json tools = prompt_tools(req);
    ChatCodecInput input;
    input.messages = &chat_messages;
    input.tools = &tools;
    input.add_generation_prompt = add_generation_prompt;
    input.enable_thinking = req.thinking_enabled;
    input.reasoning_effort = req.reasoning_effort;
    input.preserve_thinking = req.preserve_thinking;
    input.image_marker = image_marker;
    input.memory = &memory;
    if (codec.render(input, prompt, error)) return true;
    error = "chat template rejected the messages: " + error;
    return false;
}

bool HttpServer::render_messages_to_tokens(
        const std::vector<ChatMessage> & chat_messages,
        const ParsedRequest & req, bool add_generation_prompt,
        std::string & rendered, std::vector<int32_t> & tokens,
        std::string & error, std::string * context) {
    if (context) context->clear();
    if (!chat_codec_) {
        if (!render_messages_to_text(chat_messages, req, add_generation_prompt, rendered, error)) {
            return false;
        }
        tokens = tokenizer_.encode(rendered);
        return true;
    }
    RenderedPrompt prompt;
    if (!render_with_codec(*chat_codec_, backend_.image_placeholder(), turn_memory_, chat_messages, req,
                           add_generation_prompt, prompt, error)) {
        return false;
    }
    rendered = prompt.text();
    tokens = prompt.tokens(tokenizer_);
    if (context) *context = std::move(prompt.context);
    return true;
}

bool HttpServer::render_messages_to_text(
        const std::vector<ChatMessage> & chat_messages,
        const ParsedRequest & req, bool add_generation_prompt,
        std::string & rendered, std::string & error) {
    if (chat_codec_) {
        RenderedPrompt prompt;
        if (!render_with_codec(*chat_codec_, backend_.image_placeholder(), turn_memory_, chat_messages, req,
                               add_generation_prompt, prompt, error)) {
            return false;
        }
        rendered = prompt.text();
        return true;
    }
    std::string tools_json;
    if (req.tools.is_array() && !req.tools.empty()) {
        tools_json = req.tools.dump();
    }

    if (!config_.chat_template_src.empty()) {
        // Templates see the client's key order, as with Hugging Face.
        if (!tools_json.empty()) tools_json = prompt_tools(req).dump();
        // Custom templates receive structured calls and normalized schemas;
        // unlike the built-in renderers, they cannot safely replay raw turns.
        //
        // Special tokens like <|im_start|> / <|im_end|> are stored verbatim
        // in the GGUF vocab — use raw_token() to skip the GPT-2 byte decode
        // (otherwise <0xC4><0x91> nonsense appears).
        const std::string & bos = tokenizer_.bos_id() >= 0
            ? tokenizer_.raw_token(tokenizer_.bos_id())
            : std::string();
        const std::string & eos = tokenizer_.eos_id() >= 0
            ? tokenizer_.raw_token(tokenizer_.eos_id())
            : std::string();
        std::string template_effort;
        if (config_.arch == "qwen4exp") {
            template_effort = qwen4exp_template_effort(req.reasoning_effort);
        } else if (config_.arch == "nemochonk") {
            template_effort = req.thinking_enabled
                ? nemochonk_template_effort(req.reasoning_effort)
                : std::string("low");
        }
        try {
            rendered = render_chat_template_jinja(
                config_.chat_template_src, chat_messages, bos, eos,
                add_generation_prompt,
                req.thinking_enabled, tools_json,
                template_effort,
                req.preserve_thinking);
        } catch (const std::exception & e) {
            error = std::string("chat template (jinja) render failed: ") + e.what();
            return false;
        }
    } else if (!chat_format_) {
        error = "this model renders only with its chat codec or a --chat-template-file";
        return false;
    } else {
        rendered = render_chat_template(
            chat_messages, *chat_format_, add_generation_prompt,
            req.thinking_enabled, tools_json);
    }

    return true;
}

// Render messages to prompt text and tokenize into req.prompt_tokens.
bool HttpServer::render_and_tokenize_request(
        SocketHandle fd, const std::vector<ChatMessage> & chat_messages,
        ParsedRequest & req) {
    std::string error;
    if (!render_messages_to_tokens(chat_messages, req,
                                   /*add_generation_prompt=*/true,
                                   req.rendered_prompt, req.prompt_tokens, error,
                                   &req.prompt_context)) {
        // The template rejected these messages: a client error, which a
        // client must not retry as it would a server failure.
        send_error(fd, 400, error);
        return false;
    }
    req.started_in_thinking = prompt_ends_in_open_think(req.rendered_prompt, config_.arch);
    return true;
}

// Context-length gate. Oversized prompts pass through when compression
// (pflash) will run — the post-compress check is the real gate.
bool HttpServer::validate_request_context(
        SocketHandle fd, ParsedRequest & req, bool routed) {
    req.routed = routed;
    const int prompt_tokens = (int) req.prompt_tokens.size();
    const bool pflash_will_run =
        !req.images && !req.context_pruned && http_pflash_active() &&
        prompt_tokens >= config_.pflash_threshold;
    if (trims_reply(routed, req.max_output_from_client, pflash_will_run)) {
        const int fitted =
            fit_reply_to_context(prompt_tokens, req.max_output, config_.max_ctx);
        if (fitted > 0 && fitted < req.max_output) {
            std::fprintf(stderr,
                "[server] max_tokens=%d trimmed to %d: the prompt takes %d of "
                "the %d-token context\n",
                req.max_output, fitted, prompt_tokens, config_.max_ctx);
            req.max_output = fitted;
        }
    }
    if (!should_reject_oversized(
            prompt_tokens, req.max_output, config_.max_ctx, pflash_will_run)) {
        return true;
    }
    if (!routed) {
        if (pflash_will_run) {
            // PFlash takes raw prompts up to --max-ctx (it makes room for the reply), so only the prompt counts.
            send_error(fd, 400,
                "This model's maximum context length is " + std::to_string(config_.max_ctx) +
                " tokens. However, your messages resulted in " + std::to_string(prompt_tokens) +
                " tokens. Please reduce the length of the messages.");
        } else {
            send_error(fd, 400,
                context_overflow_message(
                    config_.max_ctx, prompt_tokens, req.max_output));
        }
    }
    return false;
}

void HttpServer::log_parsed_request(const ParsedRequest & req) const {
    std::fprintf(stderr,
        "[server] chat %s format=%s stream=%s msgs=%zu tools=%zu prompt_tokens=%zu "
        "max_tokens=%d max_ctx=%d thinking=%s reasoning_effort=%s "
        "started_in_thinking=%s stops=%zu grammar=%s model=%s\n",
        req.response_id.c_str(), api_format_name(req.format),
        req.stream ? "true" : "false",
        json_array_size(req.messages), json_array_size(req.tools),
        req.prompt_tokens.size(), req.max_output, config_.max_ctx,
        req.thinking_enabled ? "true" : "false",
        !req.thinking_enabled ? "none" :
            (req.reasoning_effort.empty() ? "default" :
                req.reasoning_effort.c_str()),
        req.started_in_thinking ? "true" : "false",
        req.stop_sequences.size(), req.sampler.constraint ? "on" : "off",
        req.model.c_str());
}

RoutingAdmission HttpServer::enqueue_request_and_wait(SocketHandle fd, ParsedRequest req,
                                           bool report_admission,
                                           EngineLoad::Place * waiting) {
    // Set socket non-blocking for send() stall detection during streaming.
    sock_set_nonblock(fd);

    ServerJob job;
    job.fd = fd;
    job.req = std::move(req);
    job.report_admission = report_admission;
    job.waiting = waiting;
    // A polite client that half-closes immediately after sending its request
    // (`write + shutdown(SHUT_WR)`) is already ReadClosed on entry. Track
    // whether the peer started Connected so a later Connected -> ReadClosed
    // transition while no SSE prefill heartbeat is active cancels the job
    // instead of leaking a zombie slot until generation completes.
    bool saw_connected =
        http_detail::inspect_peer_socket(fd) == http_detail::PeerSocketState::Connected;
    enqueue(&job);

    // The worker can spend minutes in prefill before its first token. Keep the
    // SSE response active and watch the read side independently so an orderly
    // client close is observed before the kernel send buffer eventually fills.
    std::unique_lock<std::mutex> lock(job.mu);
    while (!job.done) {
        if (job.cv.wait_for(lock, kClientMonitorInterval,
                            [&]() { return job.done; })) {
            break;
        }

        lock.unlock();
        const auto peer_state = http_detail::inspect_peer_socket(fd);
        if (peer_state == http_detail::PeerSocketState::Disconnected) {
            job.client_disconnected.store(true, std::memory_order_release);
        } else if (peer_state == http_detail::PeerSocketState::Connected) {
            saw_connected = true;
            maybe_send_job_heartbeat(&job, /*peer_read_closed=*/false);
        } else {
            // PeerSocketState::ReadClosed: probe with 1s SSE heartbeats when a
            // prefill stream is open; otherwise a Connected -> ReadClosed
            // transition means the peer closed mid-flight (e.g. non-streaming
            // timeout or queued request abort).
            bool stream_ready = false;
            {
                std::lock_guard<std::mutex> wlock(job.write_mu);
                stream_ready = job.stream_ready;
            }
            if (stream_ready) {
                maybe_send_job_heartbeat(&job, /*peer_read_closed=*/true);
            } else if (saw_connected && !job.req.stream) {
                job.client_disconnected.store(true, std::memory_order_release);
            }
        }
        lock.lock();
    }
    return job.admission;
}

bool HttpServer::route_request(SocketHandle fd, const HttpRequest & hr) {
    if (hr.method != "POST") return false;

    std::fprintf(stderr, "[server] request path=%s body_bytes=%zu\n",
                 hr.path.c_str(), hr.body.size());

    ParsedRequest req;
    req.background = hr.background;
    bool count_tokens_only = false;
    // "claude-cli/2.1.317 (external, cli)" -> "claude-cli".
    // The User-Agent's product token, kept to token characters (RFC 9110)
    // and 64 of them: it is stored in the pin catalog and served as JSON.
    req.client.clear();
    for (const char ch : hr.user_agent.substr(0, hr.user_agent.find_first_of("/ "))) {
        const unsigned char c = (unsigned char)ch;
        if (req.client.size() >= 64) break;
        if (std::isalnum(c) || std::strchr("!#$%&'*+-.^_`|~", c)) req.client.push_back(ch);
    }
    try {
        req.raw_body = json::parse(hr.body);
        req.output_format = http_detail::request_output_format(hr.body);
        if (!parse_endpoint_request(
                hr.path, req.raw_body, req, count_tokens_only)) return false;
        if (hr.body.find("\"tools\"") != std::string::npos) {
            // json sorts object keys; the prompt shows tools as the client wrote them.
            const auto ordered = nlohmann::ordered_json::parse(hr.body, nullptr, false);
            if (ordered.is_object() && ordered.contains("tools")) req.ordered_tools = ordered["tools"];
        }
        if (req.format == ApiFormat::ANTHROPIC && hr.body.find("\"tool_use\"") != std::string::npos) {
            // json sorts object keys; a call's input renders as the client wrote it.
            const auto ordered = nlohmann::ordered_json::parse(hr.body, nullptr, false);
            if (ordered.is_object() && ordered.contains("messages")) {
                keep_anthropic_input_order(ordered["messages"], req.messages);
            }
        }
        if (!count_tokens_only) {
            luce::common::ClientRequestGuard req_guard(status_, req.background);
            return models_.empty()
                ? handle_model_request(fd, req, count_tokens_only)
                : route_model_request(fd, req, count_tokens_only);
        }
        return models_.empty()
            ? handle_model_request(fd, req, count_tokens_only)
            : route_model_request(fd, req, count_tokens_only);
    } catch (const std::exception & e) {
        send_error(fd, 400, std::string("JSON parse error: ") + e.what());
        return true;
    }
}

bool HttpServer::handle_model_request(SocketHandle fd, ParsedRequest & req,
                                      bool count_tokens_only,
                                      RoutingAdmission * admission) {
    // The --queue-limit gate, before anything is tokenized. A routed request
    // is counted but not refused: the router bounds its waiting
    // (--routing-queue-limit) and takes a busy model's turn-away itself. A
    // tool-check pass belongs to a request the gate already let in, and waits
    // in its place: from the gate to the first pass's slot, then from each
    // pass's end to the next pass's slot or the reply.
    EngineLoad::Place own_place(load_);
    EngineLoad::Place & waiting = req.tool_checks_place ? *req.tool_checks_place : own_place;
    if (!count_tokens_only &&
        !load_.enter(waiting, !admission && !req.tool_checks_pass)) {
        send_queue_full(fd, req);
        return true;
    }
    if (!count_tokens_only && req.format == ApiFormat::OPENAI_CHAT &&
        tool_checks::requested(req.raw_body, config_.tool_checks)) {
        return serve_with_tool_checks(fd, req, admission, waiting);
    }
    try {
        const json & body = req.raw_body;
        if (!parse_common_request_fields(fd, body, req)) return true;
        // Image extraction and redaction apply only to an image-capable
        // backend; every other backend sees the request exactly as before.
        std::vector<EncodedImage> encoded_images;
        if (config_.image_input_enabled) {
            json normalized;
            std::string extraction_error;
            const ImageRequestPolicy image_policy{
                req.format == ApiFormat::OPENAI_CHAT,
                config_.image_input_enabled,
                backend_.image_placeholder(),
                backend_.image_part_separator()};
            ImageInputLimits image_limits;
            image_limits.image_count = config_.max_request_images;
            if (!prepare_request_images(req.messages, image_policy, normalized,
                                        encoded_images, extraction_error, image_limits)) {
                send_error(fd, 400, extraction_error);
                return true;
            }
            req.messages = std::move(normalized);
            redact_image_urls(req.raw_body);
            redact_image_urls(req.messages);
        }

        const std::vector<ChatMessage> chat_messages =
            normalize_chat_messages(req.messages, req.format, tool_memory_,
                                    replays_call_ids(), text_part_separator());
        req.ends_with_tool_result =
            http_detail::ends_with_tool_result(chat_messages);
        // Reasoning must be applied BEFORE rendering: the template injects
        // the empty <think>\n\n</think>\n\n block when thinking is disabled.
        apply_request_reasoning(body, config_, req);
        // req.sampler was built by parse_common_request_fields above, before
        // the final thinking state was known — it can only have applied the
        // thinking-mode `sampler_defaults`. Now that req.thinking_enabled is
        // resolved, backfill any still-omitted fields from the card's
        // no-thinking defaults when thinking ended up OFF.
        if (!req.thinking_enabled) {
            apply_no_thinking_sampler_defaults(
                body, config_.sampler_defaults_no_thinking, req.sampler);
        }
        // Bandit: parse session_id from extra_body (opt-in adaptive keep_ratio).
        req.session_id = parse_session_id_from_body(body);
        req.pflash_query = parse_pflash_query_from_body(body);
        req.pflash_required = parse_pflash_required_from_body(body);

        // PPP rearrange (optional): peel ephemeral system banners into a
        // following system message so the first chat boundary is stable.
        std::vector<ChatMessage> render_messages = chat_messages;
        if (encoded_images.empty() && shared_prefixes_.on() && config_.ppp_rearrange && !req.tools.empty()) {
            auto layout = PinFriendlyPrompt::rearrange(chat_messages, true);
            if (layout.rearranged) {
                render_messages = std::move(layout.messages);
                // Keep PFlash and response formatting aligned with the served
                // layout (both read req.messages).
                if (req.messages.is_array() && !req.messages.empty() &&
                    req.messages[0].value("role", "") == "system" &&
                    render_messages.size() >= 2) {
                    req.messages[0]["content"] = render_messages[0].content;
                    json meta = {
                        {"role", "system"},
                        {"content", render_messages[1].content},
                    };
                    req.messages.insert(req.messages.begin() + 1, std::move(meta));
                }
                std::fprintf(stderr,
                    "[ppp] rearranged: peeled ephemeral system tail\n");
            }
        }

        if (!render_and_tokenize_request(fd, render_messages, req)) return true;

        // Overflow-only context pruning (server/context_prune.h): normal turns
        // stay untouched (preserving interleaved thinking and prefix cache hits).
        // When a multi-turn tool/thinking history would starve the reply or hit
        // ContextWindowExceededError, strip stale assistant thinking (prefix-
        // invariant across all subsequent turns) and, if still over budget,
        // middle-truncate oversized tool outputs at coarse monotonic epochs.
        if (!count_tokens_only && !admission && encoded_images.empty() && config_.max_ctx > 0) {
            const int raw_tokens = (int) req.prompt_tokens.size();
            // PFlash only accepts prompts <= max_ctx (admission.h:95); prompts
            // above max_ctx cannot be compressed and must fall through to prune.
            const bool pflash_will_run =
                config_.pflash && drafter_tokenizer_ != nullptr &&
                raw_tokens >= config_.pflash_threshold &&
                raw_tokens <= config_.max_ctx;
            const int reply_floor = std::min(
                std::max(config_.hard_limit_reply_budget, 1024),
                std::max(1, config_.max_ctx / 8));
            const int min_reply = trims_reply(/*routed=*/false, req.max_output_from_client, pflash_will_run)
                ? std::min(req.max_output, reply_floor)
                : req.max_output;
            const int max_prompt = config_.max_ctx - std::max(0, min_reply);
            if (!pflash_will_run && max_prompt > 0 && raw_tokens > max_prompt) {
                std::vector<ChatMessage> pruned_msgs = render_messages;
                std::string best_rendered;
                std::vector<int32_t> best_tokens;
                decltype(req.prompt_context) best_ctx;
                const ContextPruneStats stats = prune_messages_to_fit(
                    pruned_msgs, raw_tokens, max_prompt,
                    [&](const std::vector<ChatMessage> & cand) -> int {
                        std::string err;
                        if (!render_messages_to_tokens(cand, req, /*add_generation_prompt=*/true,
                                                       best_rendered, best_tokens, err, &best_ctx)) {
                            return -1;
                        }
                        return (int) best_tokens.size();
                    });
                if (stats.pruned) {
                    req.rendered_prompt = std::move(best_rendered);
                    req.prompt_tokens = std::move(best_tokens);
                    req.prompt_context = std::move(best_ctx);
                    req.started_in_thinking = prompt_ends_in_open_think(req.rendered_prompt, config_.arch);
                    req.context_pruned = true;
                    std::fprintf(stderr,
                        "[server] context-prune %s: %d -> %d tokens (max_prompt=%d, "
                        "thinking_stripped=%d, tools_truncated=%d, cut=%d)\n",
                        req.response_id.c_str(), stats.raw_tokens, stats.pruned_tokens,
                        max_prompt, stats.thinking_stripped, stats.tools_truncated, stats.cut);
                }
            }
        }

        std::string image_error;
        const ImagePrepareStatus image_status = backend_.prepare_images(
                req.prompt_tokens, std::move(encoded_images),
                uint64_t(std::max(0, config_.max_ctx)),
                uint64_t(image_output_reserve(req.max_output, config_.hard_limit_reply_budget)),
                req.images, image_error);
        if (image_status != ImagePrepareStatus::ok) {
            // A full image gate is capacity, not a bad request: clients retry 503.
            send_error(fd, image_status == ImagePrepareStatus::busy ? 503 : 400, image_error);
            return true;
        }

        // count_tokens: short-circuit after tokenization. Skip generation
        // entirely — Anthropic's contract is just {"input_tokens": N}.
        if (count_tokens_only) {
            const json response = {
                {"input_tokens", (int) req.prompt_tokens.size()},
            };
            send_response(fd, 200, "application/json", wire_json(response) + "\n");
            return true;
        }
        if (!attach_output_constraint(fd, req)) return true;
    } catch (const json::parse_error & e) {
        send_error(fd, 400, std::string("JSON parse error: ") + e.what());
        return true;
    } catch (const std::exception & e) {
        send_error(fd, 400, std::string("Invalid request: ") + e.what());
        return true;
    }

    if (!validate_request_context(fd, req, admission != nullptr)) {
        if (admission) *admission = RoutingAdmission::unfit;
        return true;
    }
    log_parsed_request(req);
    const auto outcome = enqueue_request_and_wait(fd, std::move(req), admission != nullptr, &waiting);
    if (admission) *admission = outcome;
    return true;
}

namespace {

// Keeps a held SSE response open with comment lines while the checks run.
class SseKeepAlive {
public:
    explicit SseKeepAlive(std::function<bool()> beat)
        : beat_(std::move(beat)), thread_([this] { run(); }) {}
    ~SseKeepAlive() { stop(); }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopped_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

private:
    void run() {
        std::unique_lock<std::mutex> lock(mu_);
        while (!cv_.wait_for(lock, kSseHeartbeatInterval, [this] { return stopped_; })) {
            if (!beat_()) return;
        }
    }

    std::function<bool()> beat_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stopped_ = false;
    std::thread thread_;
};

}  // namespace

namespace {

// shutdown() half-close that means "no more sending" on each platform.
constexpr int kShutdownWrite = SHUT_WR;

// A connected, blocking socket pair for an in-process round trip. POSIX has
// socketpair(2); Windows does not, so a loopback listener stands in: the
// writer and the reader only ever talk to each other.
bool create_socket_pair(SocketHandle pair[2]) {
#if defined(_WIN32)
    SOCKET listener = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listener == INVALID_SOCKET) return false;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    int addr_len = static_cast<int>(sizeof(addr));
    bool ok = ::bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0 &&
              ::listen(listener, 1) == 0 &&
              ::getsockname(listener, reinterpret_cast<sockaddr *>(&addr), &addr_len) == 0;
    SOCKET writer = INVALID_SOCKET;
    SOCKET reader = INVALID_SOCKET;
    if (ok) {
        writer = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        ok = writer != INVALID_SOCKET &&
             ::connect(writer, reinterpret_cast<sockaddr *>(&addr), addr_len) == 0;
    }
    if (ok) {
        // Only the socket connected above may be accepted: another local
        // process could otherwise win this accept race on our listener.
        sockaddr_in expect{};
        int expect_len = static_cast<int>(sizeof(expect));
        ok = ::getsockname(writer, reinterpret_cast<sockaddr *>(&expect), &expect_len) == 0;
        for (int attempt = 0; ok && attempt < 8 && reader == INVALID_SOCKET; ++attempt) {
            sockaddr_in peer{};
            int peer_len = static_cast<int>(sizeof(peer));
            SOCKET candidate = ::accept(listener, reinterpret_cast<sockaddr *>(&peer), &peer_len);
            if (candidate == INVALID_SOCKET) {
                ok = false;
                break;
            }
            if (peer.sin_family == expect.sin_family &&
                peer.sin_port == expect.sin_port &&
                peer.sin_addr.s_addr == expect.sin_addr.s_addr) {
                reader = candidate;
            } else {
                ::closesocket(candidate);
            }
        }
        ok = ok && reader != INVALID_SOCKET;
    }
    ::closesocket(listener);
    if (!ok) {
        if (writer != INVALID_SOCKET) ::closesocket(writer);
        if (reader != INVALID_SOCKET) ::closesocket(reader);
        return false;
    }
    pair[0] = writer;
    pair[1] = reader;
    return true;
#else
    int fd[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fd) != 0) return false;
    pair[0] = fd[0];
    pair[1] = fd[1];
    return true;
#endif
}

}  // namespace

struct HttpServer::InnerSseAccumulator {
    HttpServer * server = nullptr;
    InnerStreamSink * sink = nullptr;
    bool prev_pass_streamed_reasoning = false;
    bool this_pass_streamed_reasoning = false;
    bool headers_done = false;
    bool is_sse = false;
    int parsed_status = 500;
    std::string hdr_buf;
    std::string sse_line_buf;
    std::string non_sse_body;
    bool saw_sse_error = false;
    std::string sse_error_body;
    bool saw_done = false;
    std::string reasoning;
    std::string content;
    std::vector<json> tool_calls;
    std::vector<bool> tool_call_seen;
    json finish_reason = "stop";
    json finish_details;
    bool has_finish_details = false;
    json usage;
    bool has_usage = false;

    InnerSseAccumulator(HttpServer * srv, InnerStreamSink * s)
        : server(srv), sink(s),
          prev_pass_streamed_reasoning(s && s->reasoning_streamed) {}

    bool emit_outer_chunk(const json & delta) {
        if (!sink || !sink->outer_write_mu || sink->outer_fd == kInvalidSocket) return false;
        std::lock_guard<std::mutex> lk(*sink->outer_write_mu);
        if (sink->outer_disconnected &&
            sink->outer_disconnected->load(std::memory_order_acquire)) {
            return false;
        }
        json chunk = {
            {"id", sink->outer_id},
            {"object", "chat.completion.chunk"},
            {"created", sink->outer_created},
            {"model", sink->outer_model},
            {"choices", json::array({{
                {"index", 0},
                {"delta", delta},
                {"finish_reason", nullptr},
            }})},
        };
        if (sink->include_usage == true) chunk["usage"] = nullptr;
        const std::string frame = "data: " + wire_json(chunk) + "\n\n";
        if (!server->send_all(sink->outer_fd, frame.data(), frame.size())) {
            if (sink->outer_disconnected) {
                sink->outer_disconnected->store(true, std::memory_order_release);
            }
            return false;
        }
        return true;
    }

    bool process_sse_line(std::string & line) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == ':' || line.rfind("data:", 0) != 0) return true;
        size_t off = 5;
        if (off < line.size() && line[off] == ' ') ++off;
        std::string_view payload(line.data() + off, line.size() - off);
        if (payload == "[DONE]") {
            saw_done = true;
            return true;
        }
        json ev = json::parse(payload.begin(), payload.end(), nullptr, false);
        if (ev.is_discarded() || !ev.is_object()) return true;
        if (ev.contains("error")) {
            saw_sse_error = true;
            sse_error_body = wire_json(ev);
            return true;
        }
        if (ev.contains("choices") && ev["choices"].is_array() && !ev["choices"].empty()) {
            const json & ch0 = ev["choices"][0];
            if (ch0.is_object()) {
                if (ch0.contains("delta") && ch0["delta"].is_object()) {
                    const json & delta = ch0["delta"];
                    if (delta.contains("reasoning_content") &&
                        delta["reasoning_content"].is_string()) {
                        const std::string & rc =
                            delta["reasoning_content"].get_ref<const std::string &>();
                        if (!rc.empty()) {
                            reasoning += rc;
                            if (!sink->role_emitted) {
                                if (!emit_outer_chunk(json{{"role", "assistant"}})) return false;
                                sink->role_emitted = true;
                            }
                            if (prev_pass_streamed_reasoning && !this_pass_streamed_reasoning) {
                                if (!emit_outer_chunk(json{{"reasoning_content", "\n\n"}})) {
                                    return false;
                                }
                            }
                            if (!emit_outer_chunk(json{{"reasoning_content", rc}})) return false;
                            this_pass_streamed_reasoning = true;
                            sink->reasoning_streamed = true;
                        }
                    }
                    if (delta.contains("content") && delta["content"].is_string()) {
                        content += delta["content"].get_ref<const std::string &>();
                    }
                    if (delta.contains("tool_calls") && delta["tool_calls"].is_array()) {
                        for (const auto & tc_d : delta["tool_calls"]) {
                            if (!tc_d.is_object()) continue;
                            int idx = 0;
                            if (tc_d.contains("index")) {
                                const json & iv = tc_d["index"];
                                if (!iv.is_number_integer()) continue;
                                if (iv.is_number_unsigned()) {
                                    const uint64_t u = iv.get<uint64_t>();
                                    if (u >= 1024) continue;
                                    idx = static_cast<int>(u);
                                } else {
                                    const int64_t s = iv.get<int64_t>();
                                    if (s < 0 || s >= 1024) continue;
                                    idx = static_cast<int>(s);
                                }
                            }
                            if ((size_t) idx >= tool_calls.size()) {
                                tool_calls.resize(
                                    (size_t) idx + 1,
                                    json{{"id", ""},
                                         {"type", "function"},
                                         {"function", {{"name", ""}, {"arguments", ""}}}});
                                tool_call_seen.resize((size_t) idx + 1, false);
                            }
                            tool_call_seen[(size_t) idx] = true;
                            json & dst = tool_calls[(size_t) idx];
                            if (tc_d.contains("id") && tc_d["id"].is_string()) {
                                const auto & id_val = tc_d["id"].get_ref<const std::string &>();
                                if (!id_val.empty()) dst["id"] = id_val;
                            }
                            if (tc_d.contains("type") && tc_d["type"].is_string()) {
                                const auto & ty = tc_d["type"].get_ref<const std::string &>();
                                if (!ty.empty()) dst["type"] = ty;
                            }
                            if (tc_d.contains("function") && tc_d["function"].is_object()) {
                                const json & fn = tc_d["function"];
                                if (fn.contains("name") && fn["name"].is_string()) {
                                    dst["function"]["name"].get_ref<std::string &>() +=
                                        fn["name"].get_ref<const std::string &>();
                                }
                                if (fn.contains("arguments") && fn["arguments"].is_string()) {
                                    dst["function"]["arguments"].get_ref<std::string &>() +=
                                        fn["arguments"].get_ref<const std::string &>();
                                }
                            }
                        }
                    }
                }
                if (ch0.contains("finish_reason") && !ch0["finish_reason"].is_null()) {
                    finish_reason = ch0["finish_reason"];
                }
                if (ch0.contains("finish_details") && !ch0["finish_details"].is_null()) {
                    finish_details = ch0["finish_details"];
                    has_finish_details = true;
                }
            }
        }
        if (ev.contains("usage") && !ev["usage"].is_null()) {
            usage = ev["usage"];
            has_usage = true;
        }
        return true;
    }

    bool feed_sse_bytes(const char * data, size_t len) {
        sse_line_buf.append(data, len);
        size_t start = 0;
        for (;;) {
            const size_t nl = sse_line_buf.find('\n', start);
            if (nl == std::string::npos) break;
            std::string line = sse_line_buf.substr(start, nl - start);
            start = nl + 1;
            if (!process_sse_line(line)) return false;
        }
        if (start > 0) sse_line_buf.erase(0, start);
        return true;
    }

    bool feed_chunk(const char * data, size_t len) {
        if (!headers_done) {
            hdr_buf.append(data, len);
            const size_t hend = hdr_buf.find("\r\n\r\n");
            if (hend == std::string::npos) return true;
            headers_done = true;
            parsed_status = hdr_buf.size() > 12 && hdr_buf.rfind("HTTP/1.1 ", 0) == 0
                ? std::atoi(hdr_buf.c_str() + 9) : 500;
            std::string remainder = hdr_buf.substr(hend + 4);
            hdr_buf.clear();
            if (parsed_status != 200) {
                is_sse = false;
                non_sse_body = std::move(remainder);
                return true;
            }
            is_sse = true;
            if (sink->on_stream_open) sink->on_stream_open();
            if (sink->outer_disconnected &&
                sink->outer_disconnected->load(std::memory_order_acquire)) {
                return false;
            }
            return remainder.empty() || feed_sse_bytes(remainder.data(), remainder.size());
        }
        if (!is_sse) {
            non_sse_body.append(data, len);
            return true;
        }
        return feed_sse_bytes(data, len);
    }

    void finish_eof() {
        if (headers_done && is_sse && !sse_line_buf.empty()) {
            process_sse_line(sse_line_buf);
            sse_line_buf.clear();
        }
    }

    void finalize_response(int & status, std::string & body, bool dropped_here,
                           const std::vector<ToolCall> & finalized_calls,
                           bool finalized_calls_set) {
        if (!headers_done) {
            status = 500;
            body.clear();
            return;
        }
        if (!is_sse) {
            status = parsed_status;
            body = std::move(non_sse_body);
            return;
        }
        if (saw_sse_error) {
            status = 500;
            body = std::move(sse_error_body);
            return;
        }
        if (!saw_done) {
            status = 500;
            body.clear();
            return;
        }
        json message = {
            {"role", "assistant"},
            {"content", content},
        };
        if (!reasoning.empty()) {
            message["reasoning_content"] = reasoning;
            message["reasoning"] = reasoning;
            message["reasoning_details"] = json::array({
                {{"type", "reasoning.text"}, {"text", reasoning}},
            });
        }
        if (finalized_calls_set) {
            if (!finalized_calls.empty()) {
                json tc_arr = json::array();
                for (const auto & tc : finalized_calls) {
                    tc_arr.push_back({
                        {"id", tc.id},
                        {"type", "function"},
                        {"function", {
                            {"name", tc.name},
                            {"arguments", tc.arguments},
                        }},
                    });
                }
                message["tool_calls"] = std::move(tc_arr);
            }
        } else if (!dropped_here) {
            json tc_arr = json::array();
            for (size_t i = 0; i < tool_calls.size(); ++i) {
                if (tool_call_seen[i]) tc_arr.push_back(std::move(tool_calls[i]));
            }
            if (!tc_arr.empty()) message["tool_calls"] = std::move(tc_arr);
        }
        json choice = {
            {"index", 0},
            {"message", std::move(message)},
            {"finish_reason", finish_reason},
        };
        if (has_finish_details) choice["finish_details"] = finish_details;
        json response = {
            {"id", sink->outer_id},
            {"object", "chat.completion"},
            {"created", sink->outer_created},
            {"model", sink->outer_model},
            {"choices", json::array({std::move(choice)})},
        };
        if (has_usage) response["usage"] = usage;
        status = 200;
        body = wire_json(response);
    }
};

bool HttpServer::inner_chat_completion(const json & request, RoutingAdmission * admission,
                                       int & status, std::string & body,
                                       SocketHandle client_fd, bool * dropped_tool_call,
                                       bool note_pass,
                                       const nlohmann::ordered_json * ordered_tools,
                                       const std::string & client,
                                       EngineLoad::Place * waiting,
                                       InnerStreamSink * stream_sink,
                                       std::vector<std::string> * dropped_tool_names,
                                       bool background) {
    SocketHandle pair[2];
    if (!create_socket_pair(pair)) {
        status = 500;
        body = json({{"error", {{"message", std::string("socketpair: ") + sock_strerror()}}}}).dump();
        return true;
    }
    std::string raw;
    InnerSseAccumulator acc(this, stream_sink);

    std::thread reader([&] {
        const SocketHandle in = pair[1];
        try {
            char buf[65536];
            auto last_client_check = std::chrono::steady_clock::now();
            auto last_read_closed_probe = std::chrono::steady_clock::time_point{};
            bool saw_connected = client_fd != kInvalidSocket &&
                http_detail::inspect_peer_socket(client_fd) ==
                    http_detail::PeerSocketState::Connected;
            for (;;) {
                if (stream_sink && stream_sink->outer_disconnected &&
                    stream_sink->outer_disconnected->load(std::memory_order_acquire)) {
                    ::shutdown(in, SHUT_RDWR);
                    break;
                }
                // The client leaving ends the inner request too: shutting the pair
                // down reads as a disconnect to the job waiting on it, which the
                // scheduler retires instead of generating for nobody. Check on a
                // wall-clock timer regardless of poll ready so Phase 2 held tokens
                // never starve disconnect detection.
                int poll_ms = (int) kClientMonitorInterval.count();
                if (client_fd != kInvalidSocket) {
                    const auto now = std::chrono::steady_clock::now();
                    const auto elapsed = now - last_client_check;
                    if (elapsed >= kClientMonitorInterval) {
                        const auto peer_state = http_detail::inspect_peer_socket(client_fd);
                        if (peer_state == http_detail::PeerSocketState::Disconnected) {
                            if (stream_sink && stream_sink->outer_disconnected) {
                                stream_sink->outer_disconnected->store(
                                    true, std::memory_order_release);
                            }
                            ::shutdown(in, SHUT_RDWR);
                            break;
                        } else if (peer_state == http_detail::PeerSocketState::Connected) {
                            saw_connected = true;
                        } else {
                            // PeerSocketState::ReadClosed: probe open SSE streams at 1s
                            // (instead of waiting for the 15s SseKeepAlive tick).
                            if (stream_sink && stream_sink->outer_write_mu &&
                                stream_sink->stream_opened) {
                                std::lock_guard<std::mutex> lock(*stream_sink->outer_write_mu);
                                if (*stream_sink->stream_opened) {
                                    if (last_read_closed_probe ==
                                            std::chrono::steady_clock::time_point{} ||
                                        now - last_read_closed_probe >=
                                            kReadClosedProbeInterval) {
                                        last_read_closed_probe = now;
                                        if (!send_all(client_fd, kSseHeartbeat,
                                                      sizeof(kSseHeartbeat) - 1)) {
                                            if (stream_sink->outer_disconnected) {
                                                stream_sink->outer_disconnected->store(
                                                    true, std::memory_order_release);
                                            }
                                            ::shutdown(in, SHUT_RDWR);
                                            break;
                                        }
                                    }
                                }
                            } else if (!stream_sink && saw_connected) {
                                ::shutdown(in, SHUT_RDWR);
                                break;
                            }
                        }
                        last_client_check = now;
                    } else {
                        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                            kClientMonitorInterval - elapsed).count();
                        poll_ms = (int) (std::max<int64_t>)(1, rem);
                    }
                }
                struct pollfd pfd = {in, POLLIN, 0};
                const int ready = ::poll(&pfd, 1, poll_ms);
                if (ready < 0 && sock_is_eintr(sock_errno())) continue;
                if (ready == 0) continue;
                const ssize_t n = ::recv(in, buf, sizeof(buf), 0);
                if (n > 0) {
                    if (!stream_sink) {
                        raw.append(buf, (size_t) n);
                    } else if (!acc.feed_chunk(buf, (size_t) n)) {
                        ::shutdown(in, SHUT_RDWR);
                        break;
                    }
                } else if (n == 0 || !sock_is_eintr(sock_errno())) {
                    if (stream_sink) acc.finish_eof();
                    break;
                }
            }
        } catch (const std::exception & e) {
            acc.saw_sse_error = true;
            acc.sse_error_body = wire_json(json{{"error", {{"message", e.what()}, {"type", "server_error"}}}});
            ::shutdown(in, SHUT_RDWR);
        } catch (...) {
            acc.saw_sse_error = true;
            acc.sse_error_body = R"({"error":{"message":"inner stream reader error","type":"server_error"}})";
            ::shutdown(in, SHUT_RDWR);
        }
    });
    RoutingAdmission outcome = RoutingAdmission::handled;
    bool dropped_here = false;
    auto finalized_calls = std::make_shared<std::vector<ToolCall>>();
    auto finalized_calls_set = std::make_shared<bool>(false);
    try {
        ParsedRequest inner;
        bool count_only = false;
        inner.raw_body = request;
        if (stream_sink) inner.raw_body["stream"] = true;
        inner.output_format = http_detail::request_output_format(inner.raw_body.dump());
        parse_endpoint_request("/v1/chat/completions", inner.raw_body, inner, count_only);
        inner.client = client;
        auto dropped = std::make_shared<bool>(false);
        auto dropped_names = std::make_shared<std::vector<std::string>>();
        inner.dropped_tool_call_out = dropped;
        inner.dropped_tool_names_out = dropped_names;
        inner.finalized_tool_calls_out = finalized_calls;
        inner.finalized_tool_calls_set = finalized_calls_set;
        if (ordered_tools && ordered_tools->is_array() && inner.raw_body.contains("tools") &&
            json(*ordered_tools) == inner.raw_body["tools"]) {
            inner.ordered_tools = *ordered_tools;
        }
        inner.tool_checks_pass = true;
        inner.tool_checks_note = note_pass;
        inner.tool_checks_place = waiting;
        inner.background = background;
        handle_model_request(pair[0], inner, false, admission ? &outcome : nullptr);
        dropped_here = *dropped;
        if (dropped_tool_call) *dropped_tool_call = dropped_here;
        if (dropped_tool_names) *dropped_tool_names = *dropped_names;
    } catch (const std::exception & e) {
        send_error(pair[0], 500, e.what());
    }
    ::shutdown(pair[0], kShutdownWrite);
    reader.join();
    socket_close(pair[0]);
    socket_close(pair[1]);
    if (admission) {
        *admission = outcome;
        if (outcome != RoutingAdmission::handled) return false;
    }
    if (!stream_sink) {
        const size_t head_end = raw.find("\r\n\r\n");
        status = raw.size() > 12 && raw.rfind("HTTP/1.1 ", 0) == 0 ? std::atoi(raw.c_str() + 9) : 500;
        body = head_end == std::string::npos ? raw : raw.substr(head_end + 4);
        return true;
    }
    acc.finalize_response(status, body, dropped_here, *finalized_calls, *finalized_calls_set);
    return true;
}

bool HttpServer::serve_with_tool_checks(SocketHandle fd, ParsedRequest & req,
                                        RoutingAdmission * admission,
                                        EngineLoad::Place & waiting) {
    namespace tc = tool_checks;
    const auto started = std::chrono::steady_clock::now();
    const bool stream = req.raw_body.value("stream", false);
    const auto include_usage = stream
        ? openai_stream_include_usage(req.raw_body) : std::nullopt;
    const std::string tool_effort = config_.default_reasoning_effort.empty()
        ? std::string(tc::kEffort)
        : config_.default_reasoning_effort;
    const json request = tc::agent_request(req.raw_body, tool_effort);
    const json & messages = request["messages"];
    const std::string outer_id = req.response_id;
    const int64_t outer_created = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const std::string outer_model = config_.model_name;

    std::mutex outer_write_mu;
    std::atomic<bool> outer_disconnected{false};
    bool stream_opened = false;
    std::unique_ptr<SseKeepAlive> keepalive;
    auto open_stream = [&] {
        if (!stream) return;
        {
            std::lock_guard<std::mutex> lock(outer_write_mu);
            if (stream_opened) return;
            stream_opened = true;
            std::string header = "HTTP/1.1 200 OK\r\n";
            if (config_.enable_cors) header += "Access-Control-Allow-Origin: *\r\n";
            header += "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                      "Connection: keep-alive\r\n\r\n";
            if (!send_all(fd, header.data(), header.size())) {
                outer_disconnected.store(true, std::memory_order_release);
                return;
            }
        }
        keepalive = std::make_unique<SseKeepAlive>(
            [this, fd, &outer_write_mu, &outer_disconnected] {
                std::lock_guard<std::mutex> lock(outer_write_mu);
                if (outer_disconnected.load(std::memory_order_acquire)) return false;
                if (!send_all(fd, kSseHeartbeat, sizeof(kSseHeartbeat) - 1)) {
                    outer_disconnected.store(true, std::memory_order_release);
                    return false;
                }
                return true;
            });
    };

    // Direct (non-routed) requests open the outer stream immediately so queued
    // requests still receive keep-alive heartbeats before admission; routed
    // requests defer until admission succeeds to preserve 0-byte busy failover.
    if (!admission) open_stream();

    InnerStreamSink sink;
    sink.outer_fd = fd;
    sink.outer_id = outer_id;
    sink.outer_created = outer_created;
    sink.outer_model = outer_model;
    sink.outer_write_mu = &outer_write_mu;
    sink.outer_disconnected = &outer_disconnected;
    sink.on_stream_open = open_stream;
    sink.include_usage = include_usage;
    sink.stream_opened = &stream_opened;

    // Accumulate completion/reasoning usage across all passes in a multi-pass
    // tool-checks turn (both streaming and non-streaming) while keeping
    // prompt_tokens on the selected pass's basis so prompt_tokens_details and
    // usage.timings stay consistent.
    int passes_completed = 0;
    int total_completion_tokens = 0;
    int total_reasoning_tokens = 0;
    int total_content_tokens = 0;
    auto record_pass_usage = [&](const json & pass_resp) {
        ++passes_completed;
        if (pass_resp.contains("usage") && pass_resp["usage"].is_object()) {
            const json & u = pass_resp["usage"];
            if (u.contains("completion_tokens") && u["completion_tokens"].is_number_integer()) {
                total_completion_tokens += u["completion_tokens"].get<int>();
            }
            if (u.contains("completion_tokens_details") && u["completion_tokens_details"].is_object() &&
                u["completion_tokens_details"].contains("reasoning_tokens") &&
                u["completion_tokens_details"]["reasoning_tokens"].is_number_integer()) {
                total_reasoning_tokens += u["completion_tokens_details"]["reasoning_tokens"].get<int>();
            }
        }
        if (pass_resp.contains("choices") && pass_resp["choices"].is_array() &&
            !pass_resp["choices"].empty() && pass_resp["choices"][0].is_object() &&
            pass_resp["choices"][0].contains("finish_details") &&
            pass_resp["choices"][0]["finish_details"].is_object()) {
            const json & fd_obj = pass_resp["choices"][0]["finish_details"];
            if (fd_obj.contains("content_tokens") && fd_obj["content_tokens"].is_number_integer()) {
                total_content_tokens += fd_obj["content_tokens"].get<int>();
            }
        }
    };

    // A pass that fails leaves the reply it would have replaced. A note pass
    // (the default) keeps no checkpoint or turn of its own.
    auto pass = [&](const json & body, json & response, bool * dropped = nullptr,
                    bool note_pass = true,
                    std::vector<std::string> * dropped_names_out = nullptr) {
        if (outer_disconnected.load(std::memory_order_acquire) ||
            http_detail::inspect_peer_socket(fd) == http_detail::PeerSocketState::Disconnected) {
            outer_disconnected.store(true, std::memory_order_release);
            return false;
        }
        int status = 0;
        std::string raw;
        bool dropped_here = false;
        std::vector<std::string> dropped_names_here;
        if (!inner_chat_completion(body, nullptr, status, raw, fd, &dropped_here,
                                   note_pass, &req.ordered_tools, req.client,
                                   &waiting, stream ? &sink : nullptr,
                                   &dropped_names_here, req.background) ||
            status != 200) {
            return false;
        }
        if (dropped) *dropped = dropped_here;
        if (dropped_names_out) *dropped_names_out = std::move(dropped_names_here);
        response = json::parse(raw, nullptr, false);
        if (response.is_discarded() || tc::reply_message(response) == nullptr) {
            return false;
        }
        record_pass_usage(response);
        return true;
    };

    int status = 0;
    std::string raw;
    bool dropped_call = false;
    std::vector<std::string> dropped_names;
    if (!inner_chat_completion(request, admission, status, raw, fd, &dropped_call,
                               /*note_pass=*/false, &req.ordered_tools, req.client,
                               &waiting, stream ? &sink : nullptr, &dropped_names,
                               req.background)) {
        return true;
    }
    json response = json::parse(raw, nullptr, false);
    json * reply = status == 200 && !response.is_discarded() ? tc::reply_message(response) : nullptr;
    if (!reply) {
        load_.leave(waiting);  // before the reply: the client's next request may follow it
        if (keepalive) keepalive->stop();
        if (stream_opened) {
            if (!outer_disconnected.load(std::memory_order_acquire)) {
                const size_t last_non_ws = raw.find_last_not_of(" \r\n");
                if (last_non_ws == std::string::npos) {
                    raw = R"({"error":{"message":"inner stream ended unexpectedly","type":"server_error"}})";
                } else {
                    raw.erase(last_non_ws + 1);
                }
                const std::string error = "data: " + raw + "\n\ndata: [DONE]\n\n";
                send_all(fd, error.data(), error.size());
            }
        } else {
            send_response(fd, status ? status : 500, "application/json", raw);
        }
        return true;
    }
    open_stream();
    record_pass_usage(response);

    // An empty reply (the model ended its turn with no text and no call, often
    // inside its thinking) gives the agent nothing to run, and agents take it
    // as the final answer. Draw it again: the same request, no note, so the
    // conversation and its cache are those of the first pass. A dropped call
    // also leaves the reply empty; its own check below handles it.
    int draws = 0;
    while (draws < tc::kEmptyRedraws && !dropped_call && tc::empty_reply(response)) {
        json again;
        bool again_dropped = false;  // a pass that fails can still set it
        std::vector<std::string> again_dropped_names;
        if (!pass(tc::redraw(request, ++draws), again, &again_dropped,
                  /*note_pass=*/false, &again_dropped_names)) break;
        response = std::move(again);
        reply = tc::reply_message(response);
        dropped_call = again_dropped;
        dropped_names = std::move(again_dropped_names);
    }
    const char * empty = draws == 0 ? "-"
                       : dropped_call || !tc::empty_reply(response) ? "redrawn" : "kept";

    // If the model calls a tool when tool_choice is "none", retry
    // once with a note that tools are unavailable. If the retry still
    // calls one, drop its calls and send its text, so no tool call
    // reaches the client.
    const bool tools_off = tc::tools_off(request);
    const char * tool_free = "-";
    const char * replan = "-";
    const char * final_check = "-";
    if (tc::needs_tool_free_reply(request, *reply)) {
        json again;
        if (pass(tc::with_note(request, *reply, tc::kNoToolsNote), again)) {
            response = std::move(again);
            reply = tc::reply_message(response);
        }
        tool_free = "replaced";
        if (tc::needs_tool_free_reply(request, *reply)) {
            tc::drop_calls(response);
            tool_free = "dropped";
        }
    }
    // A reply whose tool-call syntax produced no callable call has had that
    // text dropped, so the turn would go out as prose (or empty) and the work
    // would never start. Re-ask up to kDroppedCallRetries times: the note names
    // any undeclared tool(s) that were rejected and lists the tools this session
    // has, asking for a call that can run.
    const char * dropped = "-";
    bool unresolved_dropped_call = false;
    if (!tools_off && dropped_call &&
        (!reply->contains("tool_calls") || (*reply)["tool_calls"].empty())) {
        // Record the attempt up front: a failed pass keeps the first reply, and
        // the log still has to show that recovery was tried.
        dropped = "kept";
        unresolved_dropped_call = true;
        std::vector<std::string> current_dropped_names = dropped_names;
        for (int attempt = 1; attempt <= tc::kDroppedCallRetries; ++attempt) {
            json retry_req = tc::with_note(
                request, *reply, tc::dropped_call_note(request, current_dropped_names));
            if (attempt > 1) retry_req = tc::redraw(retry_req, attempt - 1);
            json again;
            bool again_dropped = false;
            std::vector<std::string> again_dropped_names;
            if (!pass(retry_req, again, &again_dropped, /*note_pass=*/true,
                      &again_dropped_names)) {
                break;
            }
            if (again_dropped) {
                if (!again_dropped_names.empty()) {
                    current_dropped_names = std::move(again_dropped_names);
                }
                continue;
            }
            if (tc::empty_reply(again)) {
                continue;
            }
            // The first reply's tool text was suppressed, so keeping it would
            // hand the client empty content. Any retry that produced a valid
            // tool call or non-empty plain answer recovers the turn.
            json * again_reply = tc::reply_message(again);
            if (again_reply) {
                const bool retried_with_call =
                    again_reply->contains("tool_calls") &&
                    !(*again_reply)["tool_calls"].empty();
                response = std::move(again);
                reply = tc::reply_message(response);
                dropped = retried_with_call ? "replanned" : "answered";
                unresolved_dropped_call = false;
                break;
            }
        }
    }
    if (!tools_off && tc::needs_replan(*reply)) {
        json again;
        json * again_reply = pass(tc::with_note(request, *reply, tc::kReplanNote), again)
            ? tc::reply_message(again) : nullptr;
        replan = "kept";
        if (again_reply && again_reply->contains("tool_calls") &&
            !(*again_reply)["tool_calls"].empty()) {
            response = std::move(again);
            reply = tc::reply_message(response);
            replan = "replanned";
        }
    }
    if (!tools_off && !unresolved_dropped_call && !tc::empty_reply(response) &&
        tc::needs_final_check(messages, *reply, checked_calls_)) {
        json again;
        json * again_reply = pass(tc::with_note(request, *reply, tc::kFinalNote), again)
            ? tc::reply_message(again) : nullptr;
        json fresh = again_reply ? tc::fresh_calls(messages, *again_reply) : json::array();
        final_check = "done";
        if (!fresh.empty()) {
            checked_calls_.add(fresh);
            (*again_reply)["tool_calls"] = std::move(fresh);
            response = std::move(again);
            final_check = "more_work";
        }
    }
    std::fprintf(stderr,
                 "[tool-checks] %s empty=%s tool_free=%s dropped=%s replan=%s final_check=%s ms=%lld\n",
                 response.value("id", std::string()).c_str(), empty, tool_free, dropped, replan,
                 final_check,
                 (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - started).count());

    if (passes_completed > 1) {
        if (response.contains("usage") && response["usage"].is_object()) {
            json & u = response["usage"];
            const int pt = u.value("prompt_tokens", 0);
            u["completion_tokens"] = total_completion_tokens;
            u["total_tokens"] = pt + total_completion_tokens;
            u["completion_tokens_details"] = {{"reasoning_tokens", total_reasoning_tokens}};
        }
        if (response.contains("choices") && response["choices"].is_array() &&
            !response["choices"].empty() && response["choices"][0].is_object() &&
            response["choices"][0].contains("finish_details") &&
            response["choices"][0]["finish_details"].is_object()) {
            json & fd_obj = response["choices"][0]["finish_details"];
            fd_obj["thinking_tokens"] = total_reasoning_tokens;
            fd_obj["content_tokens"] = total_content_tokens;
            fd_obj["total_tokens"] = total_reasoning_tokens + total_content_tokens;
        }
    }

    load_.leave(waiting);
    if (keepalive) keepalive->stop();
    if (stream_opened) {
        if (!outer_disconnected.load(std::memory_order_acquire)) {
            const std::string events = tc::as_sse(
                response,
                /*include_reasoning=*/!sink.reasoning_streamed,
                /*include_role=*/!sink.role_emitted,
                include_usage);
            send_all(fd, events.data(), events.size());
        }
    } else {
        send_response(fd, 200, "application/json", wire_json(response) + "\n");
    }
    return true;
}

// ─── Worker thread ──────────────────────────────────────────────────────

namespace {

// PrefixCache still hands out slot numbers; payload calls take checkpoints.
Checkpoint checkpoint_of(int cache_slot) { return Checkpoint::of_cache_slot(cache_slot); }


}  // namespace

std::string HttpServer::apply_pflash_compression(
        const ParsedRequest & req, PreparedPrompt & prepared) {
    const std::string prompt_text = tokenizer_.decode(req.prompt_tokens);
    auto drafter_ids = drafter_tokenizer_->encode(prompt_text);

    if (drafter_ids.empty()) {
        return "PFlash drafter tokenizer produced an empty prompt";
    }

    luce::pflash::PFlashSelectionConfig experiment;
    std::string experiment_error;
    if (!luce::pflash::resolve_pflash_selection(
            (int) drafter_ids.size(), 32, experiment, experiment_error)) {
        return "invalid PFlash strict selection config: " + experiment_error;
    }
    if (!experiment.selection_active && !req.pflash_required.empty()) {
        return "PFlash pflash_required needs strict budget selection";
    }

    const bool messages_input =
        req.messages.is_array() && !req.messages.empty();
    const bool raw_text_input = req.messages.is_string();
    const bool tail_parser = experiment.query_parser ==
        luce::pflash::PFlashQueryParser::ArbitraryTail;
    std::string parser_selection_rule;
    std::string last_user_text;
    int query_content_begin = -1;
    int query_content_end = -1;
    // Complete token span of the scorer query: an explicit pflash_query
    // (benchmark override) mapped against the decoded token text, or the
    // tail of the latest user turn (chat default). The strict selector keeps
    // the whole span mandatory; the scorer window is its tail.
    PFlashTokenSpan query_span{-1, -1};
    std::string query_span_rule;
    // Assistant and tool turns after the query's turn are context the query
    // scores, not a kept suffix (strict selection only).
    bool query_suffix_candidates = false;
    // Earlier user questions of a multi-turn chat, most recent first: they
    // score the context alongside the current query at halving weights.
    std::vector<PFlashTokenSpan> history_query_spans;
    // The window a later request of this chat scores for the latest question
    // as a history query, when this request does not score it (below).
    std::vector<PFlashTokenSpan> keep_query_spans;
    // The latest user turn's tail (query_tokens), a second
    // query window next to the prompt-end query: literal strings in the
    // question (an identifier, a described function) match their passage.
    PFlashTokenSpan turn_query_span{-1, -1};
    // Header ("<|im_start|>user\n") opening the query's turn, when the chat
    // markers resolved it — pinned mandatory so a compressed prompt keeps
    // the current turn's role envelope.
    PFlashTokenSpan query_role_header{-1, -1};
    std::vector<PFlashTokenSpan> required_instruction_spans;
    // The latest human user messages' content spans for the request probe.
    PFlashRequestMessages request_probe_messages;
    // Kept verbatim like the required spans. The system prompt never loses
    // its pin: when it alone does not fit the context the request fails.
    // Developer messages and tool definitions that do not fit are scored
    // like any other context.
    std::vector<PFlashTokenSpan> system_spans;
    std::vector<PFlashTokenSpan> instruction_role_spans;
    // The rendered prompt's turns, located by its own control markers: the
    // view reads them, and the strict tail parser takes the latest user
    // turn's content span from them.
    http_detail::PflashChatTurnSpan chat_turn;
    // The unified view: the normalised messages the prompt was rendered from (unused otherwise).
    std::vector<ChatMessage> unified_messages;
    // Where each message and the tool definitions sit in the prompt (character
    // offsets into prompt_text), from the codec's render of the messages, and
    // the drafter tokens' offsets into the same text.
    RenderedPrompt prompt_layout;
    http_detail::DecodedPrompt drafter_text;
    // The drafter tokens overlapping a span of the prompt; {-1, -1} for none.
    const auto drafter_span = [&] (const PromptSpan & span) -> PFlashTokenSpan {
        if (!span.valid() || span.end == span.begin) return {-1, -1};
        const PFlashTokenSpan tokens = http_detail::pflash_char_span_tokens(
            drafter_text.token_begin, drafter_text.text.size(), span.begin, span.end);
        return tokens.end > tokens.begin ? tokens : PFlashTokenSpan{-1, -1};
    };
    {
        ChatMarkers chat_markers;
        if (resolve_chat_markers(tokenizer_, chat_markers)) {
            chat_turn = http_detail::pflash_chat_query_turn(
                tokenizer_, chat_markers, *drafter_tokenizer_, drafter_ids);
        }
    }
    if (experiment.configured) {
        if (!messages_input && !raw_text_input) {
            return "PFlash strict selection input has no parseable text";
        }
        try {
            auto messages =
                normalize_chat_messages(req.messages, req.format, tool_memory_,
                                        replays_call_ids(), text_part_separator());
            if (messages.empty()) {
                return "PFlash strict selection normalized messages are empty";
            }
            unified_messages = messages;
            std::string layout_error;
            if (!chat_codec_) {
                return "PFlash strict selection needs the model's chat codec";
            }
            if (!render_with_codec(*chat_codec_, backend_.image_placeholder(), turn_memory_, messages, req,
                                   /*add_generation_prompt=*/true, prompt_layout, layout_error)) {
                return "PFlash strict selection render failed: " + layout_error;
            }
            if (prompt_layout.text() != prompt_text) {
                return "PFlash strict selection: the messages do not render the prompt";
            }
            drafter_text = http_detail::decode_prompt_with_offsets(*drafter_tokenizer_, drafter_ids);
            if (drafter_text.text != prompt_text) {
                return "PFlash strict selection: the drafter tokens do not decode to the prompt";
            }

            int last_user_index = -1;
            for (int index = (int) messages.size() - 1; index >= 0; --index) {
                if (messages[(size_t) index].role == "user") {
                    last_user_index = index;
                    break;
                }
            }
            if (last_user_index >= 0) {
                last_user_text = messages[(size_t) last_user_index].content;
            }

            const bool semantic_parser = experiment.query_parser ==
                luce::pflash::PFlashQueryParser::SemanticUser;
            // The latest user message bounds the query; the chat parser
            // falls back to the last message when there is none.
            int boundary_index = (int) messages.size() - 1;
            if (!raw_text_input && (semantic_parser || last_user_index >= 0)) {
                boundary_index = last_user_index;
            }

            // Chat default: the latest user turn's content bounds come from
            // the rendered prompt's control markers.
            if (tail_parser && chat_turn.valid()) {
                query_content_begin = chat_turn.content_begin;
                query_content_end = chat_turn.content_end;
                if (chat_turn.role_begin >= 0 &&
                    chat_turn.role_begin < chat_turn.content_begin) {
                    query_role_header = {chat_turn.role_begin,
                                         chat_turn.content_begin};
                }
            }
            if (query_content_begin < 0) {
                // Otherwise (the benchmark's latest_user parser) the
                // boundary message's content, where the codec rendered it.
                if (boundary_index < 0 ||
                    (semantic_parser && !raw_text_input &&
                     last_user_text.empty())) {
                    return "PFlash strict selection latest-user boundary is unavailable";
                }
                const PFlashTokenSpan content =
                    drafter_span(prompt_layout.messages[(size_t) boundary_index].content);
                query_content_begin = content.begin;
                query_content_end = content.end;
            }
            if (query_content_begin < 0 ||
                query_content_end <= query_content_begin ||
                query_content_end > (int) drafter_ids.size()) {
                return "PFlash strict selection content boundary mapping failed";
            }
            // Chat default: without an explicit pflash_query the scorer
            // query is the prompt's last token -- where the model starts
            // answering, having read the whole request wherever the question
            // sits in it. Nothing is parsed out of the user's text: the
            // latest turn is scored like the rest of the conversation. A
            // prompt without chat markers falls back to its content's tail.
            if (tail_parser && req.pflash_query.empty()) {
                const int prompt_end = (int) drafter_ids.size();
                const bool has_generation_prompt =
                    chat_turn.valid() && chat_turn.generation_begin > 0 &&
                    chat_turn.generation_begin < prompt_end;
                // A template that appends no generation prompt (Inkling 2)
                // still ends at a token that sees the whole request.
                if (has_generation_prompt ||
                    chat_turn.ends_at_closed_turn(prompt_end)) {
                    query_span = {prompt_end - 1, prompt_end};
                    query_span_rule = "prompt_end";
                    const auto tail = http_detail::pflash_tail_query_window(
                        drafter_ids, experiment.query_tokens,
                        chat_turn.content_end, chat_turn.content_begin);
                    if (tail.valid()) {
                        turn_query_span = {tail.end - tail.tokens, tail.end};
                    }
                } else {
                    const auto window = http_detail::pflash_tail_query_window(
                        drafter_ids, experiment.query_tokens,
                        query_content_end, query_content_begin);
                    if (window.valid()) {
                        query_span = {window.end - window.tokens, window.end};
                        query_span_rule =
                            raw_text_input ? "content_tail" : "prompt_tail";
                    }
                }
            }
            const bool prompt_end_query = query_span_rule == "prompt_end";

            if (experiment.selection_active) {
                const auto instruction_plan =
                    http_detail::plan_pflash_instruction_messages(messages);
                for (size_t instruction_index :
                        instruction_plan.instruction_messages) {
                    const PFlashTokenSpan instruction_span =
                        drafter_span(prompt_layout.messages[instruction_index].turn);
                    if (instruction_span.begin < 0) {
                        return "PFlash strict selection instruction mapping failed: "
                            "the message did not map to a prompt span";
                    }
                    (messages[instruction_index].role == "system"
                        ? system_spans : instruction_role_spans)
                        .push_back(instruction_span);
                }

                if (!req.tools.is_null() && !req.tools.empty()) {
                    const PFlashTokenSpan tool_span = drafter_span(prompt_layout.tools);
                    if (tool_span.begin < 0) {
                        return "PFlash strict selection tool mapping failed: "
                            "tools did not produce a retained prompt span";
                    }
                    instruction_role_spans.push_back(tool_span);
                }

                // Client-declared literal text that must survive compression
                // (e.g. an answer-format directive embedded in the user
                // message). Each string maps to its last occurrence inside
                // the boundary content; mapping failure fails the request
                // rather than silently keeping a shorter span.
                for (const auto & required : req.pflash_required) {
                    if (required.empty()) continue;
                    const PFlashTokenSpan required_span =
                        http_detail::pflash_decoded_text_span(
                            *drafter_tokenizer_, drafter_ids,
                            query_content_begin, query_content_end, required);
                    if (required_span.begin < 0) {
                        return "PFlash strict selection required-text mapping "
                            "failed: a pflash_required string does not occur "
                            "in the latest user content";
                    }
                    required_instruction_spans.push_back(required_span);
                }
                // An explicit scorer query replaces the chat-derived one and
                // pins its complete span: the whole question is mandatory
                // even though the scorer only consumes its bounded tail.
                // Mapping against the decoded content text (not a standalone
                // encoding) keeps BPE boundary merges like " What" inside the
                // span. Benchmark-only: under the chat tail parser the query
                // may sit anywhere before the user turn's closing marker;
                // latest_user still scopes it to the user message.
                if (!req.pflash_query.empty()) {
                    const int query_search_begin =
                        semantic_parser ? query_content_begin : 0;
                    query_span = http_detail::pflash_decoded_text_span(
                        *drafter_tokenizer_, drafter_ids,
                        query_search_begin, query_content_end,
                        req.pflash_query);
                    query_span_rule = "explicit_query_span";
                    if (query_span.begin < 0) {
                        return semantic_parser
                            ? "PFlash strict selection explicit query mapping "
                              "failed: pflash_query does not occur in the "
                              "latest user content"
                            : "PFlash strict selection explicit query mapping "
                              "failed: pflash_query does not occur in the "
                              "prompt";
                    }
                }
                if (query_span.begin >= 0) {
                    required_instruction_spans.push_back(query_span);
                }
                if (prompt_end_query) {
                    // The whole generation prompt (or the closing marker when
                    // the template appends no assistant header) stays verbatim;
                    // the query is its last token.
                    const int pin_begin =
                        chat_turn.generation_begin < (int) drafter_ids.size()
                            ? chat_turn.generation_begin
                            : chat_turn.turns.back().content_end;
                    required_instruction_spans.push_back(
                        {pin_begin, (int) drafter_ids.size()});
                }
                if (query_role_header.begin >= 0) {
                    required_instruction_spans.push_back(query_role_header);
                }
                // An agent loop puts assistant and tool turns after the
                // user's: they compete for the budget like the context before
                // the query. What stays is the rest of the query's turn
                // through its closing marker, and the generation prompt.
                if (chat_turn.valid() && chat_turn.later_turns &&
                    query_span.begin >= chat_turn.content_begin &&
                    query_span.end <= chat_turn.content_end) {
                    query_suffix_candidates = true;
                    if (chat_turn.turn_end > query_span.end) {
                        required_instruction_spans.push_back(
                            {query_span.end, chat_turn.turn_end});
                    }
                    if (chat_turn.generation_begin < (int) drafter_ids.size()) {
                        required_instruction_spans.push_back(
                            {chat_turn.generation_begin,
                             (int) drafter_ids.size()});
                    }
                }
                // Multi-turn skeleton: every other turn keeps its role
                // header, and short user turns and assistant answers stay
                // whole -- what the conversation said rather than the
                // material it quoted. Like instructions, they are scored as
                // context when they alone would not fit.
                if (chat_turn.valid()) {
                    constexpr int skeleton_tokens = 256;
                    for (size_t index = 0; index < chat_turn.turns.size();
                         ++index) {
                        // With a prompt-end query the latest user turn is
                        // no longer pinned as the query: it follows the same
                        // rule as every other turn.
                        if ((int) index == chat_turn.query_turn &&
                            !prompt_end_query) {
                            continue;
                        }
                        const auto & turn = chat_turn.turns[index];
                        if (turn.role == "system") continue;
                        if (turn.content_begin > turn.role_begin) {
                            instruction_role_spans.push_back(
                                {turn.role_begin, turn.content_begin});
                        }
                        const bool conversational = turn.role == "user" ||
                            turn.role == "assistant" || turn.role == "model";
                        if (conversational && skeleton_tokens > 0 &&
                            turn.content_end - turn.content_begin <=
                                skeleton_tokens &&
                            turn.turn_end > turn.role_begin) {
                            instruction_role_spans.push_back(
                                {turn.role_begin, turn.turn_end});
                        }
                    }
                    const auto reply_query_end = [&](
                            const http_detail::PflashChatTurn & user_turn,
                            const http_detail::PflashChatTurn & reply_turn) -> int {
                        // Headerless reply (Mistral 5 [/INST]<reply>): anchor on the
                        // closing delimiter of the preceding user turn even if the
                        // reply begins with leading whitespace/newline tokens.
                        if (reply_turn.headerless) {
                            return user_turn.turn_end > user_turn.content_end
                                ? user_turn.turn_end : -1;
                        }
                        if (reply_turn.content_begin > reply_turn.role_begin) {
                            return reply_turn.content_begin;
                        }
                        return -1;
                    };
                    constexpr size_t history_queries = 3;
                    for (int index = chat_turn.query_turn - 1;
                         index >= 0 &&
                             history_query_spans.size() < history_queries;
                         --index) {
                        const auto & turn = chat_turn.turns[(size_t) index];
                        if (turn.role != "user") continue;
                        if (prompt_end_query) {
                            // The earlier question's counterpart of the
                            // prompt's last token: the last token of the
                            // header of the reply that followed it.
                            const size_t reply = (size_t) index + 1;
                            if (reply < chat_turn.turns.size() &&
                                chat_turn.turns[reply].role != "user") {
                                const int end = reply_query_end(turn, chat_turn.turns[reply]);
                                if (end > 0) {
                                    history_query_spans.push_back({end - 1, end});
                                }
                            }
                            continue;
                        }
                        const auto window = http_detail::pflash_tail_query_window(
                            drafter_ids, experiment.query_tokens,
                            turn.content_end, turn.content_begin);
                        if (window.valid()) {
                            history_query_spans.push_back(
                                {window.end - window.tokens, window.end});
                        }
                    }
                    // A tool session's prompt ends after tool output, so the
                    // latest question's history window (the header of the
                    // reply that followed it) is no query here. The next
                    // question scores it; the drafter keeps its rows so that
                    // request resumes the scoring session instead of
                    // scoring the whole prompt again.
                    const size_t reply = (size_t) chat_turn.query_turn + 1;
                    if (prompt_end_query && history_queries > 0 &&
                        chat_turn.query_turn >= 0 &&
                        reply < chat_turn.turns.size() &&
                        chat_turn.turns[reply].role != "user") {
                        const int end = reply_query_end(
                            chat_turn.turns[(size_t) chat_turn.query_turn],
                            chat_turn.turns[reply]);
                        if (end > 0) {
                            keep_query_spans.push_back({end - 1, end});
                        }
                    }
                }
                // The content spans of the latest ``count`` human messages
                // (role "user" after normalisation: tool results are role
                // "tool" from every API format, also when the template renders
                // them inside a user turn), latest first; {0, 0} for one that
                // renders empty.
                std::vector<size_t> mapped_human;   // indices of the last map_human_messages call
                const auto map_human_messages = [&] (
                        size_t count, std::vector<PFlashTokenSpan> & out) {
                    mapped_human.clear();
                    out.clear();
                    for (size_t index = messages.size();
                         index-- > 0 && mapped_human.size() < count;) {
                        if (messages[index].role != "user") continue;
                        mapped_human.push_back(index);
                        const PFlashTokenSpan span = drafter_span(prompt_layout.messages[index].content);
                        out.push_back(span.begin < 0 ? PFlashTokenSpan{0, 0} : span);
                    }
                };
                // V2-A3 candidates: the content spans of the last ``count``
                // non-system messages (latest first); {0, 0} for one that
                // renders empty.
                const auto map_recent_messages = [&] (
                        int count, std::vector<PFlashTokenSpan> & spans,
                        std::vector<int> & indices) {
                    for (size_t index = messages.size();
                         index-- > 0 && (int) spans.size() < count;) {
                        if (messages[index].role == "system") continue;
                        const PFlashTokenSpan span = drafter_span(prompt_layout.messages[index].content);
                        spans.push_back(span.begin < 0 ? PFlashTokenSpan{0, 0} : span);
                        indices.push_back((int) index);
                    }
                };
                if (experiment.query_probe) {
                    map_human_messages(luce::pflash::kRequestMessages, request_probe_messages.human);
                    for (size_t index : mapped_human) {
                        request_probe_messages.human_index.push_back((int) index);
                    }
                    map_recent_messages(INT_MAX,   // every non-system message (V2-A5)
                                        request_probe_messages.recent,
                                        request_probe_messages.recent_index);
                    // cand_v5 / stage 2 (STAGE2-CONTRACT.md section 1): every message's role and the tokens
                    // overlapping its exact content, where the codec rendered it (read only by a cand_v5 probe;
                    // any failure falls the request back to today's windows).
                    {
                        auto & all = request_probe_messages;
                        // The messages in the order the template renders them (DeepSeek sorts each run of tool
                        // results by call), so the spans ascend. One with no part of its own sits after the one
                        // before it.
                        std::vector<size_t> order(messages.size());
                        std::vector<size_t> at(messages.size(), 0);
                        for (size_t index = 0; index < messages.size(); ++index) {
                            order[index] = index;
                            const PromptSpan & turn = prompt_layout.messages[index].turn;
                            at[index] = turn.valid() ? turn.begin : (index == 0 ? 0 : at[index - 1]);
                        }
                        std::stable_sort(order.begin(), order.end(),
                                         [&](size_t a, size_t b) { return at[a] < at[b]; });
                        for (size_t index : order) {
                            const std::string & role = messages[index].role;
                            if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
                                all.all_error = "unsupported message role " + role;
                                all.all_roles.clear();
                                all.all_spans.clear();
                                break;
                            }
                            all.all_roles.push_back(role);
                            // A system message is never a candidate nor in E; an empty content (an assistant
                            // turn that only calls tools) has no tokens.
                            const PFlashTokenSpan span = role == "system"
                                ? PFlashTokenSpan{-1, -1}
                                : drafter_span(prompt_layout.messages[index].content);
                            all.all_spans.push_back(span.begin < 0 ? PFlashTokenSpan{0, 0} : span);
                        }
                    }
                    std::string spans;
                    for (const auto & span : request_probe_messages.human) {
                        spans += " [" + std::to_string(span.begin) + "," +
                            std::to_string(span.end) + ")";
                    }
                    std::string turn_spans;
                    for (const auto & span : request_probe_messages.recent) {
                        turn_spans += " [" + std::to_string(span.begin) + "," +
                            std::to_string(span.end) + ")";
                    }
                    std::fprintf(stderr,
                        "[pflash-request-probe] human messages=%zu:%s recent:%s\n",
                        request_probe_messages.human.size(),
                        spans.empty() ? " none" : spans.c_str(),
                        turn_spans.empty() ? " none" : turn_spans.c_str());
                    std::fflush(stderr);
                }
                required_instruction_spans =
                    http_detail::canonicalize_pflash_token_spans(
                        std::move(required_instruction_spans));
                instruction_role_spans =
                    http_detail::canonicalize_pflash_token_spans(
                        std::move(instruction_role_spans));
                system_spans =
                    http_detail::canonicalize_pflash_token_spans(
                        std::move(system_spans));
                std::string instruction_error;
                if (!luce::pflash::validate_pflash_instruction_spans(
                        required_instruction_spans,
                        (int) drafter_ids.size(), instruction_error) ||
                    !luce::pflash::validate_pflash_instruction_spans(
                        instruction_role_spans,
                        (int) drafter_ids.size(), instruction_error) ||
                    !luce::pflash::validate_pflash_instruction_spans(
                        system_spans,
                        (int) drafter_ids.size(), instruction_error)) {
                    return "PFlash strict selection instruction mapping failed: " +
                        instruction_error;
                }
            }
        } catch (const std::exception & error) {
            return std::string("PFlash retention normalization failed: ") +
                   error.what();
        }
    } else if (raw_text_input) {
        last_user_text = req.messages.get<std::string>();
    } else if (req.messages.is_array()) {
        for (int index = (int) req.messages.size() - 1; index >= 0; --index) {
            if (req.messages[index].value("role", "") != "user") continue;
            const auto & content = req.messages[index]["content"];
            if (content.is_string()) {
                last_user_text = content.get<std::string>();
            } else if (content.is_array()) {
                for (const auto & part : content) {
                    const std::string type = part.value("type", "");
                    if (type == "text" || type == "input_text" ||
                        type == "output_text") {
                        last_user_text += part.value("text", "");
                    }
                }
            }
            break;
        }
    }

    std::vector<int32_t> semantic_query_ids;
    std::vector<int32_t> expected_query_ids;
    http_detail::PflashQueryWindow query_window;
    if (!req.pflash_query.empty()) {
        // An explicit query replaces the message-tail heuristic; it must occur
        // inside the latest user content so the window maps onto real tokens.
        last_user_text = req.pflash_query;
        parser_selection_rule = "explicit_query";
    }
    if (!last_user_text.empty()) {
        semantic_query_ids = drafter_tokenizer_->encode(last_user_text);
    }
    // Unconfigured (legacy) chat mode derives the query the same way, from
    // the latest user turn's tail.
    if (!experiment.configured && req.pflash_query.empty() &&
        chat_turn.valid()) {
        const auto window = http_detail::pflash_tail_query_window(
            drafter_ids, experiment.query_tokens,
            chat_turn.content_end, chat_turn.content_begin);
        if (window.valid()) {
            query_span = {window.end - window.tokens, window.end};
            query_span_rule = "chat_user_tail";
        }
    }
    if (query_span.begin >= 0) {
        // The query span — explicit or chat-derived — was mapped onto the
        // prompt's own tokens and, under strict selection, pinned mandatory.
        // The scorer consumes the span's bounded tail window; the complete
        // span stays in the target prompt.
        parser_selection_rule = query_span_rule;
        query_window.end = query_span.end;
        query_window.tokens = (std::min)(
            experiment.query_tokens, query_span.end - query_span.begin);
        expected_query_ids.assign(
            drafter_ids.begin() + (query_window.end - query_window.tokens),
            drafter_ids.begin() + query_window.end);
    } else if (experiment.configured && (raw_text_input || tail_parser)) {
        // Content located, but no query span (a parser without a derived
        // query, or selection inactive): score the content's tail.
        parser_selection_rule = raw_text_input ? "content_tail" : "prompt_tail";
        query_window = http_detail::pflash_tail_query_window(
            drafter_ids, experiment.query_tokens,
            query_content_end, query_content_begin);
    } else if (!semantic_query_ids.empty()) {
        if (experiment.configured) parser_selection_rule = "semantic_suffix";
        query_window = http_detail::find_pflash_query_window(
            drafter_ids, semantic_query_ids,
            experiment.configured ? experiment.query_tokens : 8,
            query_content_end,
            experiment.configured ? query_content_begin : 0,
            /*anchored=*/ req.pflash_query.empty());
        if (experiment.configured && query_window.valid()) {
            const auto matched_end =
                semantic_query_ids.end() - query_window.trailing_trimmed;
            expected_query_ids.assign(
                matched_end - query_window.tokens, matched_end);
        }
    }

    // An agent loop's later turns are context: when the final query window sits in the user's
    // turn, what stays is the rest of the turn and the generation prompt.
    if (!query_suffix_candidates && chat_turn.valid() && chat_turn.later_turns && query_window.valid() &&
        query_window.end - query_window.tokens >= chat_turn.content_begin &&
        query_window.end <= chat_turn.content_end) {
        query_suffix_candidates = true;
        if (chat_turn.turn_end > query_window.end) {
            required_instruction_spans.push_back({query_window.end, chat_turn.turn_end});
        }
        if (chat_turn.generation_begin < (int) drafter_ids.size()) {
            required_instruction_spans.push_back({chat_turn.generation_begin, (int) drafter_ids.size()});
        }
    }

    // The unified view takes over after the shared query and pins.
    ModelBackend::CompressRequest unified_request;
    auto pins = required_instruction_spans;
    pins.insert(pins.end(), system_spans.begin(), system_spans.end());
    pins.insert(pins.end(), instruction_role_spans.begin(), instruction_role_spans.end());
    unified_request.required_instruction_spans =
        http_detail::canonicalize_pflash_token_spans(std::move(pins));
    unified_request.query_suffix_candidates = query_suffix_candidates;
    unified_request.history_query_spans = history_query_spans;
    unified_request.keep_query_spans = keep_query_spans;
    unified_request.turn_query_span = turn_query_span;
    unified_request.request_messages = request_probe_messages;
    unified_request.use_release_profile = true;
    if (query_window.valid()) {
        unified_request.score_query_end = query_window.end;
        unified_request.score_query_tokens = query_window.tokens;
    }
    unified_request.input_ids = drafter_ids;
    std::string not_ready;
    // A string input (the Responses API's `input`) is rendered as one user message and paged as one.
    if (!messages_input && !raw_text_input) not_ready = "not_messages";
    else if (!experiment.selection_active) not_ready = "no_strict_selection";
    else if (!query_window.valid()) not_ready = "no_query";
    else if (!chat_turn.valid()) not_ready = "turns_unparsed";
    else if (unified_messages.empty()) not_ready = "messages_unreadable";
    // What the view cannot read is served raw (the reason is in the trace and the counters).
    return apply_unified_view(req, prepared, chat_turn, unified_messages, prompt_layout, std::move(unified_request),
                              experiment.chunk_size, not_ready);
}

http_detail::PflashRestorablePrefix HttpServer::restorable_prefix_tokens(
        const std::vector<int32_t> & prompt,
        const DiskPrefixCachePolicy & disk_policy) {
    const int ram = ram_restorable_prefix_tokens(prompt);
    const bool engine_private =
        engine_checkpoints_.has_value() && engine_checkpoints_->supported() &&
        !engine_checkpoints_->in_backend_slots();
    // The generation path looks the whole prompt up on disk only in Full
    // scope; its probe is index-only, so is this one. Engines with private
    // concurrent checkpoints do not use the concurrent disk cache.
    const bool disk_enabled = !engine_private && !disk_cache_.disabled() &&
        disk_policy.mode == DiskPrefixCacheMode::Full;
    int disk = 0;
    if (disk_enabled) {
        const auto probe = disk_cache_.longest_prefix(prompt);
        disk = (std::min)(probe.len, probe.cur_pos);
    }
    return http_detail::pflash_restorable_prefix(ram, disk_enabled, disk);
}

int HttpServer::ram_restorable_prefix_tokens(
        const std::vector<int32_t> & prompt) {
    // Engines whose concurrent checkpoints live privately in the BatchEngine
    // (MuseGlimmerBatchEngine, NemochonkBatchEngine) do not populate
    // BackendCheckpoints::used(). Probe them directly via engine_checkpoints_.
    const bool engine_private =
        engine_checkpoints_.has_value() && engine_checkpoints_->supported() &&
        !engine_checkpoints_->in_backend_slots();
    // The snapshot the generation path would restore, if any; the backend then
    // says what a restore really skips (a KVFlash live session can cover more,
    // or a pooled snapshot less, than the snapshot itself holds).
    Checkpoint snapshot;
    int snapshot_tokens = 0;
    int limit = prefix_cache_.disabled()
        ? 0
        : (engine_private ? (int) prompt.size() - 1 : (int) prompt.size());
    while (limit > 0) {
        const auto [slot, length] =
            prefix_cache_.lookup_candidate(prompt, limit);
        if (slot < 0 || length <= 0) break;
        const Checkpoint candidate = checkpoint_of(slot);
        if (engine_private) {
            if (engine_checkpoints_->restorable(candidate, length)) {
                return length;
            }
        } else if (checkpoints_.used(candidate)) {
            const int position = checkpoints_.position(candidate);
            if (position > 0) {
                snapshot = candidate;
                snapshot_tokens = (std::min)(length, position);
                break;
            }
        }
        // A key whose snapshot is gone: try the next shorter one; the
        // generation path invalidates it when it gets there.
        limit = length - 1;
    }
    if (engine_private) return 0;
    return checkpoints_.restorable_prefix(prompt, snapshot, snapshot_tokens);
}

json HttpServer::pflash_failure_counters_json() const {
    std::lock_guard<std::mutex> lk(pflash_failure_mu_);
    return {
        {"fail_closed", http_detail::pflash_fail_closed_from_env()},
        {"fallback_served", pflash_fallback_served_},
        {"fallback_refused", pflash_fallback_refused_},
        {"fallback_reasons", pflash_fallback_reasons_},
        {"refused_reasons", pflash_refused_reasons_},
    };
}

json HttpServer::pflash_unified_json() const {
    if (!config_.pflash) return nullptr;
    std::lock_guard<std::mutex> lk(pflash_failure_mu_);
    return {{"region_tools", pflash_region_tools_.identity},
            {"recall", pflash_unified_recall_},
            {"recall_gate", pflash_recall_gate_ > 0.0 ? json(pflash_recall_gate_) : json(nullptr)},
            {"views", pflash_unified_views_.size()},
            {"view_bytes", pflash_unified_views_.bytes()},
            {"disk_views", pflash_unified_disk_views_.size()},
            {"counts", pflash_unified_counts_}};
}

void HttpServer::trace_pflash_served(
        const ParsedRequest & req, const PreparedPrompt & prepared) {
    const char * path = std::getenv("PFLASH_VIEW_TRACE_PATH");
    if (!path || !*path) return;
    json record = {
        {"schema_version", 3},
        {"kind", prepared.compressed ? "compressed" : "raw"},
        {"request_id", req.response_id},
        {"prompt_tokens", req.prompt_tokens.size()},
        {"served_tokens", prepared.tokens.size()},
        {"pflash", prepared.pflash_stats},
        {"served_text", tokenizer_.decode(prepared.tokens)},
    };
    // Failure policy D5: a raw record served because compression failed says so.
    if (prepared.pflash_stats.is_object() && prepared.pflash_stats.contains("pflash_fallback")) {
        record["pflash_fallback"] = prepared.pflash_stats["pflash_fallback"];
    }
    std::ofstream out(path, std::ios::app);
    if (out) out << record.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
}

std::vector<int32_t> HttpServer::pflash_generation_tokens(const std::vector<int32_t> & drafter_ids,
                                                         int generation_begin) const {
    return tokenizer_.encode(drafter_tokenizer_->decode(
        std::vector<int32_t>(drafter_ids.begin() + generation_begin, drafter_ids.end())));
}

size_t HttpServer::forget_unified_views(const std::vector<int32_t> & raw_tokens) {
    if (!config_.pflash) return 0;
    auto lineages = pflash_unified_views_.lineages_continued_by(raw_tokens);
    const auto on_disk = pflash_unified_disk_views_.lineages_continued_by(raw_tokens);
    lineages.insert(lineages.end(), on_disk.begin(), on_disk.end());
    std::sort(lineages.begin(), lineages.end());
    lineages.erase(std::unique(lineages.begin(), lineages.end()), lineages.end());
    for (const uint64_t lineage : lineages) {
        pflash_unified_views_.forget_lineage(lineage);
        pflash_unified_disk_views_.forget_lineage(lineage);
    }
    return lineages.size();
}

namespace {

// Active tool-turn query steering: promote an unpaged active tool observation
// (e.g. a test failure on an autonomous tool turn, or the live tool response on
// a cold Lucebox Mix switch) to the latest query role inside `call` so
// query-candidate scoring scores earlier regions against the NEW observation
// instead of a stale user turn.
void promote_active_tool_query(ModelBackend::CompressRequest & call, int active_db, int active_de) {
    int tool_idx = -1;
    for (size_t i = call.request_messages.all_roles.size(); i-- > 0;) {
        if (call.request_messages.all_roles[i] == "tool" &&
            i < call.request_messages.all_spans.size() &&
            call.request_messages.all_spans[i].begin == active_db &&
            call.request_messages.all_spans[i].end == active_de) {
            tool_idx = (int) i;
            break;
        }
    }
    if (tool_idx < 0) {
        for (size_t i = call.request_messages.all_roles.size(); i-- > 0;) {
            if (call.request_messages.all_roles[i] == "tool" &&
                i < call.request_messages.all_spans.size() &&
                call.request_messages.all_spans[i].end > call.request_messages.all_spans[i].begin) {
                tool_idx = (int) i;
                break;
            }
        }
    }
    if (tool_idx >= 0) {
        call.request_messages.all_roles[(size_t) tool_idx] = "user";
        const PFlashTokenSpan & sp = call.request_messages.all_spans[(size_t) tool_idx];
        const int tail_len = (std::min)(128, sp.end - sp.begin);
        if (tail_len > 0) {
            call.turn_query_span = {sp.end - tail_len, sp.end};
        }
    }
}

// Cross-region global budget allocation: when multiple regions are paged together
// in a cold-history / parallel-tool batch, allocate `total_budget` across regions
// in descending reranked score order instead of giving every irrelevant file an
// equal flat share. Each region keeps a small structural floor (<= 160 tokens)
// so irrelevant old files collapse to clean recallable stubs while the 1-2
// query-relevant files receive up to 100% of their droppable tokens.
struct BatchRegionSlot {
    int db = 0;
    int de = 0;
    int droppable = 0;
};

std::vector<int> allocate_batch_region_caps(
        const std::vector<BatchRegionSlot> & slots,
        int total_budget,
        const std::vector<std::pair<PFlashTokenSpan, double>> & rank_scores,
        const std::function<int(int)> & target_estimate) {
    if (slots.size() < 2 || total_budget <= 0) return {};
    const int min_region_cap = (std::min)(160, total_budget / (int) slots.size());
    std::vector<int> caps(slots.size(), min_region_cap);
    int remaining = (std::max)(0, total_budget - min_region_cap * (int) slots.size());

    struct RankedSpan {
        double score = 0.0;
        size_t slot = 0;
        int tokens = 0;
    };
    std::vector<RankedSpan> global_spans;
    for (size_t s = 0; s < slots.size(); ++s) {
        for (const auto & entry : rank_scores) {
            const int lo = (std::max)(slots[s].db, entry.first.begin);
            const int hi = (std::min)(slots[s].de, entry.first.end);
            if (hi > lo && std::isfinite(entry.second)) {
                global_spans.push_back({entry.second, s, target_estimate(hi - lo)});
            }
        }
    }
    std::stable_sort(global_spans.begin(), global_spans.end(),
                     [] (const RankedSpan & a, const RankedSpan & b) { return a.score > b.score; });
    for (const auto & gs : global_spans) {
        if (remaining <= 0) break;
        const int room = (std::max)(0, slots[gs.slot].droppable - caps[gs.slot]);
        if (room <= 0) continue;
        const int grant = (std::min)({gs.tokens, room, remaining});
        caps[gs.slot] += grant;
        remaining -= grant;
    }
    return caps;
}

} // namespace

std::string HttpServer::apply_unified_view(
        const ParsedRequest & req, PreparedPrompt & prepared,
        const http_detail::PflashChatTurnSpan & turn,
        const std::vector<ChatMessage> & messages, const RenderedPrompt & layout,
        ModelBackend::CompressRequest request, int chunk_size,
        const std::string & not_ready) {
    namespace pu = pflash_unified;
    const std::vector<int32_t> & raw = req.prompt_tokens;
    const int prompt_tokens = (int) raw.size();
    json stats = {{"version", 1}};
    const auto count = [this] (const std::string & key) {
        std::lock_guard<std::mutex> lk(pflash_failure_mu_);
        ++pflash_unified_counts_[key];
    };
    // Full prefill of the raw prompt: nothing is paged and no view continues.
    const bool want_coop_scores = backend_.supports_coop_kvflash_scores();
    std::vector<PFlashTokenSpan> raw_tgt_spans;
    std::vector<double> raw_tgt_dens;
    const auto serve_raw = [&] (const std::string & reason) {
        count("raw." + reason);
        stats["decision"] = "raw";
        stats["reason"] = reason;
        if (want_coop_scores && !raw_tgt_spans.empty()) {
            prepared.pflash_chunk_scores = luce::common::kvflash_pflash_chunk_scores(
                raw_tgt_spans, raw_tgt_dens, prompt_tokens, 64);
        }
        prepared.pflash_stats = {{"unified", stats}};
        std::fprintf(stderr, "[pflash-unified] raw prompt (%d tokens): %s\n", prompt_tokens, reason.c_str());
        std::fflush(stderr);
        return std::string();
    };
    if (!not_ready.empty()) return serve_raw(not_ready);

    const std::vector<int32_t> & drafter_ids = request.input_ids;
    const int input = (int) drafter_ids.size();
    // Templates that close the last turn without appending an assistant header
    // (Inkling 2) end at the closing marker: their generation prompt is empty.
    const bool empty_generation_prompt =
        turn.ends_at_closed_turn(input) &&
        !layout.messages.empty() && layout.messages.back().turn.valid() &&
        layout.messages.back().turn.end == layout.text().size();
    if (turn.generation_begin <= 0 ||
        (turn.generation_begin >= input && !empty_generation_prompt)) {
        return serve_raw("no_generation_prompt");
    }
    // Both tokenisations decode to one text; units are cut where both start a token.
    const auto td = http_detail::decode_prompt_with_offsets(tokenizer_, raw);
    const auto dd = http_detail::decode_prompt_with_offsets(*drafter_tokenizer_, drafter_ids);
    if (td.text != dd.text) return serve_raw("text_mismatch");
    const std::string & text = td.text;
    // The first token starting exactly at ``at`` (the text's end maps to the token count), else -1.
    const auto token_at = [] (const http_detail::DecodedPrompt & decoded, size_t at) {
        const auto it = std::lower_bound(decoded.token_begin.begin(), decoded.token_begin.end(), at);
        if (it == decoded.token_begin.end()) {
            return at == decoded.text.size() ? (int) decoded.token_begin.size() : -1;
        }
        return *it == at ? (int) (it - decoded.token_begin.begin()) : -1;
    };
    // The generation prompt, in target tokens: the raw prompt and every served prompt end with it.
    // Prefer byte-exact lookup in the target tokenisation so a drafter merge across the boundary
    // (e.g. "|><|" spanning "<|eot|><|start|>") does not corrupt the generation tail.
    std::vector<int32_t> generation;
    if (!empty_generation_prompt) {
        if (turn.generation_byte != std::string::npos && turn.generation_byte < td.text.size()) {
            const int gen_tok = token_at(td, turn.generation_byte);
            if (gen_tok > 0 && gen_tok < prompt_tokens) {
                generation.assign(raw.begin() + gen_tok, raw.end());
            }
        }
        if (generation.empty()) {
            generation = pflash_generation_tokens(drafter_ids, turn.generation_begin);
        }
    }
    if (!empty_generation_prompt &&
        (generation.empty() || generation.size() >= raw.size() ||
         !std::equal(generation.begin(), generation.end(), raw.end() - (long) generation.size()))) {
        return serve_raw("generation_mismatch");
    }
    const int raw_gen_begin = prompt_tokens - (int) generation.size();
    // The first token starting at or after ``at``.
    const auto token_from = [] (const http_detail::DecodedPrompt & decoded, size_t at) {
        return (int) (std::lower_bound(decoded.token_begin.begin(), decoded.token_begin.end(), at) -
                      decoded.token_begin.begin());
    };
    const auto target_estimate = [&] (int drafter_tokens) {
        return (int) std::ceil((double) prompt_tokens * (double) drafter_tokens / (double) input);
    };
    const auto encode_len = [&] (const std::string & piece) { return (int) tokenizer_.encode(piece).size(); };
    // Request text recalled into the prompt: counted as it is emitted, with encode_data.
    const auto data_len = [&] (const std::string & piece) { return (int) layout.encode_data(tokenizer_, piece).size(); };
    const auto & pins = request.required_instruction_spans;
    const int query_end = request.score_query_end;
    const int query_begin = request.score_query_end - request.score_query_tokens;
    // The selector's own rule for a structurally required candidate (pflash_chunk_is_structurally_required).
    const auto pinned = [&] (int begin, int end) {
        if (begin < query_end && end > query_begin) return true;
        if (!request.query_suffix_candidates && end > query_end) return true;
        for (const auto & span : pins) {
            if (begin < span.end && end > span.begin) return true;
        }
        return false;
    };

    // The newest turn -- every message since the last reply: the run of user messages (a document sent on
    // its own, then the question), or the group of tool messages -- holds the candidates.
    struct Candidate {
        size_t message = 0;
        pu::RegionKind kind = pu::RegionKind::UserContent;
        std::string brief;
        std::string call_id;
        std::string skip;          // why it cannot be a region; "" = it may be
        bool located = false;
        size_t cb = 0, ce = 0;
        int db = 0, de = 0, tb = 0, te = 0;
        pu::Lines lines;
        bool lines_ready = false;
        std::string inline_because;   // why line units cannot page it: paged in inline units
        bool history = false;         // a user paste or paired tool output before the newest turn: cold-start candidate
    };
    const auto append_tool_run = [&] (size_t first, size_t end_incl, bool is_history, std::vector<Candidate> & dst) {
        const ChatMessage * caller =
            first > 0 && messages[first - 1].role == "assistant" ? &messages[first - 1] : nullptr;
        for (size_t index = first; index <= end_incl; ++index) {
            Candidate c;
            c.message = index;
            c.kind = pu::RegionKind::ToolOutput;
            c.history = is_history;
            const std::string & id = messages[index].tool_call_id;
            int calls = 0;
            int results = 0;
            const ChatToolCall * call = nullptr;
            if (caller && !id.empty()) {
                for (const auto & entry : caller->tool_calls) {
                    if (entry.id == id) {
                        ++calls;
                        call = &entry;
                    }
                }
                for (size_t other = first; other <= end_incl; ++other) {
                    if (messages[other].tool_call_id == id) ++results;
                }
            }
            if (calls != 1 || results != 1) {
                c.skip = "unpaired";
            } else {
                c.call_id = id;
                c.brief = pu::call_brief(call->name, call->arguments);
                if (!pflash_region_tools_.listed(call->name)) c.skip = "unlisted";
            }
            dst.push_back(std::move(c));
        }
    };
    std::vector<Candidate> newest;
    const size_t last = messages.size() - 1;
    if (messages[last].role == "user") {
        size_t first = last;
        while (first > 0 && messages[first - 1].role == "user") --first;
        for (size_t index = first; index <= last; ++index) {
            Candidate c;
            c.message = index;
            newest.push_back(std::move(c));
        }
    } else if (messages[last].role == "tool") {
        size_t first = last;
        while (first > 0 && messages[first - 1].role == "tool") --first;
        append_tool_run(first, last, /*is_history=*/ false, newest);
    }
    const bool has_tool_activity = http_detail::pflash_has_tool_activity(req.tools, messages);
    // On a cold start (e.g. prefix-cache miss or Lucebox Mix model switch), offer earlier uncached
    // user pastes and paired listed tool outputs as recallable regions while keeping system,
    // assistant prose, tool calls, and the active tool turn verbatim.
    {
        const size_t newest_first = newest.empty() ? messages.size() : newest.front().message;
        std::vector<Candidate> history;
        for (size_t index = 0; index < newest_first; ) {
            if (messages[index].role == "user") {
                Candidate c;
                c.message = index;
                c.history = true;
                history.push_back(std::move(c));
                ++index;
            } else if (has_tool_activity && messages[index].role == "tool") {
                size_t run_end = index;
                while (run_end + 1 < newest_first && messages[run_end + 1].role == "tool") ++run_end;
                append_tool_run(index, run_end, /*is_history=*/ true, history);
                index = run_end + 1;
            } else {
                ++index;
            }
        }
        newest.insert(newest.begin(), std::make_move_iterator(history.begin()),
                      std::make_move_iterator(history.end()));
    }
    // Their exact content in the prompt text, where the codec rendered it.
    const bool laid_out = layout.messages.size() == messages.size() && layout.text() == text;
    if (!laid_out && !newest.empty()) {
        count("unlocated");
        std::fprintf(stderr, "[pflash-unified] newest turn not located (the layout is not this prompt's): "
                             "nothing is paged\n");
    }
    for (auto & c : newest) {
        if (!laid_out) {
            c.skip = "unlocated";
            continue;
        }
        const PromptSpan & span = layout.messages[c.message].content;
        // Rendered empty: no span; it must not pull newest_begin or recall to token 0.
        if (!span.valid() || span.end == span.begin) {
            if (c.skip.empty()) c.skip = "empty";
            continue;
        }
        c.located = true;
        c.cb = span.begin;
        c.ce = span.end;
        c.db = http_detail::token_at_offset(dd, c.cb);
        c.de = token_from(dd, c.ce);
        c.tb = http_detail::token_at_offset(td, c.cb);
        c.te = token_from(td, c.ce);
    }
    const auto candidate_lines = [&] (Candidate & c) -> const pu::Lines & {
        if (!c.lines_ready) {
            c.lines = pu::detect_lines(text, c.cb, c.ce);
            c.lines_ready = true;
        }
        return c.lines;
    };

    std::string live_unified_config = pflash_unified_config_ +
        "|drafter=" + luce::common::pflash_file_identity(config_.pflash_drafter_path) +
        "|head=" + luce::common::pflash_file_identity(pflash_head_path_) +
        "|reranker=" + luce::common::pflash_file_identity(pflash_reranker_path_) +
        "|probe=" + luce::common::pflash_file_identity(pflash_probe_path_) +
        "|request_probe=" + luce::common::pflash_file_identity(pflash_request_probe_path_);
    pu::View view;
    bool has_view = pflash_unified_views_.find(raw, drafter_ids, live_unified_config, view,
                                               /*touch=*/!req.tool_checks_note);
    // A view the RAM store no longer holds (a restart, or its eviction) may be on disk: a longer one wins.
    if (pflash_unified_disk_views_.enabled()) {
        const size_t ram_len = has_view ? (size_t) (std::max)(0, view.raw_gen_begin) : 0;
        pu::View stored;
        bool loaded = pflash_unified_disk_views_.find(raw, drafter_ids, live_unified_config, ram_len, stored,
                                                      /*read_only=*/req.tool_checks_note);
        // A view read from disk is consistent in itself (view_from_json); its regions must also be this request's
        // bytes, and its unit cuts the token starts they were taken at, in both tokenisations.
        const auto matches_text = [&] (const pu::View & v) {
            for (const auto & region : v.regions) {
                if (region.ce > text.size() ||
                    pu::sha1_hex(text.substr(region.cb, region.ce - region.cb)) != region.content_sha) {
                    return false;
                }
                const auto & cuts = region.layout.cuts;
                for (size_t u = 0; u + 1 < cuts.size(); ++u) {
                    if (token_at(td, cuts[u]) != region.unit_tb[u] || token_at(td, cuts[u + 1]) != region.unit_te[u] ||
                        token_at(dd, cuts[u]) != region.unit_db[u] || token_at(dd, cuts[u + 1]) != region.unit_de[u]) {
                        return false;
                    }
                }
            }
            return true;
        };
        if (loaded && !matches_text(stored)) {
            if (!req.tool_checks_note) {
                std::fprintf(stderr, "[pflash-unified] disk view of lineage %llu does not match the prompt: dropped\n",
                             (unsigned long long) stored.lineage);
                std::fflush(stderr);
                pflash_unified_disk_views_.forget_lineage(stored.lineage);
            }
            count("disk_view_rejected");
            loaded = false;
        }
        if (loaded) {
            count("disk_view");
            stats["disk_view"] = true;
            view = std::move(stored);
            has_view = true;
        }
    }
    // A repeat serves what was served only when the view holds every span this request pins (a pflash_required
    // text added on a retry may name lines the view left out); otherwise the request starts a new view. A chat-view
    // prompt it adopted keeps no record of the lines it kept, so with pflash_required text it never repeats.
    if (has_view && view.raw_tokens == raw && view.drafter_ids == drafter_ids) {
        const bool adopted_compressed = view.view_tokens != raw &&
            std::any_of(view.pieces.begin(), view.pieces.end(),
                        [] (const pu::Piece & piece) { return piece.kind == "chat_view"; });
        bool served = !(adopted_compressed && !req.pflash_required.empty());
        for (const auto & span : pins) {
            for (const auto & region : view.regions) {
                for (size_t u = 0; u < region.unit_db.size(); ++u) {
                    served = served && !(span.begin < region.unit_de[u] && span.end > region.unit_db[u] &&
                                         !region.held[u] && !region.mandatory[u]);
                }
            }
        }
        if (!served) {
            count("repeat.pins_unserved");
            has_view = false;
        }
    }
    const int pflash_reserve = pflash_reply_reserve(
        req.max_output_from_client, req.max_output, config_.max_ctx,
        config_.hard_limit_reply_budget);
    const bool found_view = has_view;
    const bool repeat_fits =
        config_.max_ctx <= 0 ||
        (int) view.view_tokens.size() + pflash_reserve <= config_.max_ctx ||
        (view.view_tokens != raw &&
         trims_reply_after_pflash(req.routed, req.max_output_from_client,
                                  req.max_output, config_.max_ctx));
    if (has_view && view.raw_tokens == raw && view.drafter_ids == drafter_ids && repeat_fits) {
        // The same request again: what was served.
        count("repeat");
        stats["decision"] = "repeat";
        stats["turn"] = view.turns;
        stats["served_tokens"] = view.view_tokens.size();
        prepared.tokens = view.view_tokens;
        prepared.compressed = view.view_tokens != raw;
        prepared.unified_view = true;
        prepared.snapshot_cut = view.view_gen_begin;
        if (want_coop_scores && !view.pflash_chunk_scores.empty() &&
            view.pflash_chunk_scores.size() == (view.view_tokens.size() + 63) / 64) {
            prepared.pflash_chunk_scores = view.pflash_chunk_scores;
        }
        prepared.pflash_stats = {{"unified", stats}, {"compress_ms", 0.0},
                                 {"drafter_input_tokens", input}};
        if (prepared.compressed) trace_pflash_served(req, prepared);
        std::fprintf(stderr, "[pflash-unified] repeat turn=%d served=%zu\n", view.turns, view.view_tokens.size());
        std::fflush(stderr);
        return {};
    }
    if (has_view && !(view.drafter_gen_begin < turn.generation_begin && view.raw_gen_begin <= raw_gen_begin &&
                      view.view_gen_begin > 0 && view.view_gen_begin <= (int) view.view_tokens.size())) {
        count("reset.unusable");
        stats["reset"] = "unusable";
        has_view = false;
    }
    // A conversation the disk session cache holds (a restarted server, or a session written out on eviction) counts
    // as cached. Disk cache off: no cached record, the stats are unchanged. Concurrent serving
    // measured it on the scheduler thread, which owns the prefix cache.
    const auto restorable_prefix = req.pflash_cached_prefix ? *req.pflash_cached_prefix
                                                            : restorable_prefix_tokens(raw, req.disk_cache_policy);
    const int restorable = restorable_prefix.tokens;
    if (!disk_cache_.disabled()) stats["cached"] = {{"tokens", restorable}, {"source", restorable_prefix.source}};

    // A region's cap: the release curve on its droppable tokens (kept in the region). Regions admitted together
    // (``curve_tokens``, their total) read the curve at that total, as one prompt of that length would.
    const auto base_cap = [&] (int droppable, int curve_tokens = 0) {
        const float ratio = http_detail::resolve_pflash_keep_ratio(
            pflash_keep_ratio(config_, (std::max)(1, (std::max)(droppable, curve_tokens))),
            req.session_id, sessions_);
        return (int) std::floor((double) ratio * (double) droppable);
    };
    // The longest line paging could drop (the first two and last two lines are always kept), in target tokens.
    const auto longest_pageable_line = [&] (Candidate & c) {
        const pu::Lines & lines = candidate_lines(c);
        // Every line: line units keep the edge lines whole, so an oversized one is paged inline too.
        int longest = 0;
        for (size_t l = 0; l < lines.count(); ++l) {
            longest = (std::max)(longest, token_from(td, lines.ends[l]) - token_from(td, lines.starts[l]));
        }
        return longest;
    };

    // The admission record: an earlier message the view already served (or a small earlier history
    // message that was never a paging candidate) is omitted so the record focuses on this turn's
    // candidates and any cold-history regions.
    const auto listed = [] (const json & admission) {
        json out = json::array();
        for (const auto & entry : admission) {
            const std::string dec = entry.value("decision", "");
            if (entry.value("history", false) && (dec == "not_new" || dec == "small")) continue;
            out.push_back(entry);
        }
        return out;
    };
    for (int pass = 0; pass < 2; ++pass) {
        const bool continues = has_view && pass == 0;
        const int new_from = continues ? view.drafter_gen_begin : 0;
        std::vector<pu::Region> held_regions = continues ? view.regions : std::vector<pu::Region>{};

        // Admission: eligible, new, uncached, big (individually >= threshold, or in aggregate across
        // >= 2048-token regions on cold history / parallel tool fan-outs), not a re-read.
        const int min_region_tokens = (std::min)(config_.pflash_threshold, 2048);
        std::vector<std::string> cand_why(newest.size());
        std::vector<int> cand_droppable(newest.size(), 0);
        int history_droppable = 0;
        int active_droppable = 0;
        int eligible_batch_count = 0;
        for (size_t k = 0; k < newest.size(); ++k) {
            const Candidate & c = newest[k];
            std::string why = c.skip;
            int droppable = 0;
            if (why.empty() && c.db < new_from) why = "not_new";
            if (why.empty() && c.tb < restorable) why = "cached";
            if (why.empty()) {
                droppable = target_estimate((std::max)(0, (c.de - c.db) -
                    http_detail::pflash_span_tokens_within(pins, c.db, c.de)));
                if (droppable >= min_region_tokens) {
                    if (c.history) {
                        history_droppable += droppable;
                        ++eligible_batch_count;
                    } else {
                        active_droppable += droppable;
                        ++eligible_batch_count;
                    }
                }
            }
            cand_why[k] = std::move(why);
            cand_droppable[k] = droppable;
        }
        const int total_batch_droppable = history_droppable + active_droppable;
        const int batch_curve_tokens =
            (min_region_tokens < config_.pflash_threshold && eligible_batch_count >= 2 &&
             total_batch_droppable >= config_.pflash_threshold)
                ? total_batch_droppable
                : 0;

        json admission = json::array();   // one entry per candidate, indexed like ``newest``
        std::vector<size_t> region_candidates;
        std::vector<size_t> verbatim;
        for (size_t k = 0; k < newest.size(); ++k) {
            Candidate & c = newest[k];
            std::string why = cand_why[k];
            const int droppable = cand_droppable[k];
            if (why.empty()) {
                const bool individual_ok = droppable >= config_.pflash_threshold;
                // Under aggregate admission, protect the active turn's tool output from being compressed
                // solely because earlier cold history was large; active tool turns only aggregate when
                // the current turn's tool batch itself crosses pflash_threshold (e.g. parallel fan-out).
                const bool aggregate_ok =
                    min_region_tokens < config_.pflash_threshold &&
                    droppable >= min_region_tokens &&
                    (c.history
                        ? (total_batch_droppable >= config_.pflash_threshold)
                        : (c.kind == pu::RegionKind::ToolOutput
                            ? (active_droppable >= config_.pflash_threshold)
                            : (total_batch_droppable >= config_.pflash_threshold)));
                if (!individual_ok && !aggregate_ok) why = "small";
            }
            // Content without five lines, or with a line over the cap (one long line of prose, which line units
            // could only drop whole), is paged in inline units.
            c.inline_because.clear();
            if (why.empty() && candidate_lines(c).count() < 5) c.inline_because = "no_lines";
            if (why.empty() && c.inline_because.empty()) {
                const int longest = longest_pageable_line(c);
                const int cap = base_cap(droppable, batch_curve_tokens);
                if (longest > cap) {
                    c.inline_because = "long_line";
                    std::fprintf(stderr, "[pflash-unified] message %zu: a %d-token line is over its cap %d\n",
                                 c.message, longest, cap);
                    std::fflush(stderr);
                }
            }
            if (why.empty() && c.kind == pu::RegionKind::ToolOutput) {
                const auto hashes = pu::line_hashes(text, candidate_lines(c));
                for (const auto & region : held_regions) {
                    if (pu::match_reread(hashes, region.hashes).is_reread()) {
                        why = "reread";
                        break;
                    }
                }
            }
            admission.push_back({{"message", c.message},
                                 {"kind", c.kind == pu::RegionKind::ToolOutput ? "tool_output" : "user_content"},
                                 {"decision", why.empty() ? "region" : why},
                                 {"droppable", droppable}});
            if (why.empty() && !c.inline_because.empty()) admission.back()["inline_because"] = c.inline_because;
            if (c.history) admission.back()["history"] = true;
            if (why.empty()) {
                region_candidates.push_back(k);
            } else {
                verbatim.push_back(k);
            }
        }

        // Recall trigger: a new user question or autonomous tool turn on a view with regions.
        // Never fire recall on internal tool-checks verification note passes (`req.tool_checks_note`):
        // those are throwaway checks that should reuse the existing KV prefix directly.
        bool recall = false;
        bool recall_after_tool = false;
        int recall_at = -1;
        if (!req.tool_checks_note && continues && pflash_unified_recall_ && !held_regions.empty() && !newest.empty() &&
            newest.back().located && newest.back().db >= view.drafter_gen_begin) {
            const Candidate & last_cand = newest.back();
            if (last_cand.kind == pu::RegionKind::UserContent) {
                recall_at = token_at(td, last_cand.cb);
            } else if (last_cand.kind == pu::RegionKind::ToolOutput && pflash_recall_gate_ > 0.0 &&
                       admission.back().value("decision", "") != "reread") {
                // Only the gate (with its lift floor below) keeps routine tool turns from refilling every cap.
                recall_after_tool = true;
                const size_t turn_end = layout.messages[last_cand.message].turn.valid()
                    ? layout.messages[last_cand.message].turn.end
                    : text.size();
                size_t insert_byte = last_cand.ce;
                if (turn_end > last_cand.ce) {
                    for (const char * tag : {"</tool_response>", "</tool_result>",
                                             "</tool_output>"}) {
                        const size_t tag_len = std::strlen(tag);
                        const size_t pos = text.find(tag, last_cand.ce);
                        if (pos != std::string::npos && pos + tag_len <= turn_end) {
                            insert_byte = pos + tag_len;
                            break;
                        }
                    }
                }
                recall_at = token_at(td, insert_byte);
                if (recall_at < 0) recall_at = token_from(td, insert_byte);
            }
            if (recall_at >= 0) {
                // Gate arms: no drafter pass when every unit of every region is already held.
                bool unheld = !(pflash_recall_gate_ > 0.0);
                for (const auto & region : held_regions) {
                    unheld = unheld || std::find(region.held.begin(), region.held.end(), 0) != region.held.end();
                }
                if (recall_at < view.raw_gen_begin || recall_at > raw_gen_begin) {
                    count("recall.unplaceable");
                } else if (!unheld) {
                    count("recall.complete");
                    stats["recall_gate"] = {{"decision", "complete"}};
                } else {
                    recall = true;
                }
            }
        }

        // One drafter pass scores the regions to page and, at a question/tool turn, the earlier regions.
        std::vector<std::pair<PFlashTokenSpan, double>> lifts;
        std::vector<std::pair<PFlashTokenSpan, double>> rank_scores;
        ModelBackend::CompressResult result;
        bool scored = false;
        bool reranker_fallback = false;
        bool drafter_fallback = false;
        double compress_ms = 0.0;
        if (!region_candidates.empty() || recall) {
            std::vector<PFlashTokenSpan> scored_spans;
            for (size_t k : region_candidates) scored_spans.push_back({newest[k].db, newest[k].de});
            if (recall) {
                for (const auto & region : held_regions) scored_spans.push_back({region.db, region.de});
            }
            scored_spans = http_detail::canonicalize_pflash_token_spans(std::move(scored_spans));
            // Everything outside the scored regions is kept: the selector spends its budget inside them.
            auto mandatory = pins;
            const auto outside = http_detail::pflash_complement_token_spans(scored_spans, input);
            mandatory.insert(mandatory.end(), outside.begin(), outside.end());
            mandatory = http_detail::canonicalize_pflash_token_spans(std::move(mandatory));
            const int kept = http_detail::pflash_kept_tokens(input, chunk_size, query_begin, query_end, mandatory,
                                                             !request.query_suffix_candidates);
            const float ratio = http_detail::resolve_pflash_keep_ratio(
                pflash_keep_ratio(config_, (std::max)(1, target_estimate((std::max)(0, input - kept)))),
                req.session_id, sessions_);
            ModelBackend::CompressRequest call = request;
            call.required_instruction_spans = std::move(mandatory);
            call.keep_ratio = (float) http_detail::pflash_effective_keep_ratio(input, kept, ratio);
            // When the newest message is an unpaged active tool output, promote it to the
            // query role so earlier regions score against the live tool observation.
            if (!newest.empty() && newest.back().kind == pu::RegionKind::ToolOutput &&
                !newest.back().history && newest.back().located &&
                std::find(region_candidates.begin(), region_candidates.end(), newest.size() - 1) ==
                    region_candidates.end()) {
                promote_active_tool_query(call, newest.back().db, newest.back().de);
            }
            call.drafter_path = config_.pflash_drafter_path;
            call.drafter_gpu = config_.pflash_drafter_gpu;
            call.skip_park = config_.pflash_skip_park;
            call.residency_action = resolve_draft_residency_action(
                config_.draft_residency,
                DraftResidencyContext{DraftResidencyUse::PFlashCompress, config_.lazy_draft,
                                      !config_.draft_path.empty(),
                                      config_.pflash_drafter_off_target});
            const auto started = std::chrono::steady_clock::now();
            result = backend_.compress(call);
            compress_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - started).count();
            if (result.ok && !result.candidate_lifts.empty()) {
                if (!result.reranker_error.empty()) {
                    count("drafter.reranker_failed");
                    stats["reranker_error"] = result.reranker_error;
                    if (http_detail::pflash_fail_closed_from_env()) {
                        prepared.pflash_failure_detail = result.reranker_error;
                        return "PFlash unified view: segment reranker failed: " + result.reranker_error;
                    }
                    reranker_fallback = true;
                    std::fprintf(stderr,
                        "[pflash-unified] segment reranker failed (%s): continuing with Stage-1 scores\n",
                        result.reranker_error.c_str());
                    std::fflush(stderr);
                }
                if (continues && !result.loaded_assets_identity.empty()) {
                    const std::string scored_config =
                        pflash_unified_config_ + "|" + result.loaded_assets_identity;
                    if (scored_config != live_unified_config) {
                        // An asset swap occurred between view lookup and scoring: discard stale
                        // held_regions and rebuild cleanly on the next pass under scored_config.
                        count("reset.asset_changed");
                        stats["reset"] = "asset_changed";
                        stats.erase("recall_gate");
                        has_view = false;
                        live_unified_config = scored_config;
                        continue;
                    }
                }
                lifts = result.candidate_lifts;
                rank_scores = !result.candidate_rank_scores.empty() ? result.candidate_rank_scores : lifts;
                if (want_coop_scores) {
                    std::vector<std::pair<PFlashTokenSpan, double>> mapped;
                    mapped.reserve(rank_scores.size());
                    const int d_toks = (int) dd.token_begin.size();
                    for (const auto & entry : rank_scores) {
                        const int db = (std::max)(0, entry.first.begin);
                        const int de = (std::min)(d_toks, entry.first.end);
                        if (de <= db || !std::isfinite(entry.second) || entry.second <= 0.0) continue;
                        const size_t b_byte = dd.token_begin[(size_t) db];
                        const size_t e_byte = de < d_toks ? dd.token_begin[(size_t) de] : dd.text.size();
                        const PFlashTokenSpan tgt = http_detail::pflash_char_span_tokens(
                            td.token_begin, td.text.size(), b_byte, e_byte);
                        if (tgt.end <= tgt.begin) continue;
                        mapped.push_back({tgt, entry.second});
                    }
                    std::sort(mapped.begin(), mapped.end(),
                              [](const auto & a, const auto & b) { return a.first.begin < b.first.begin; });
                    raw_tgt_spans.clear();
                    raw_tgt_dens.clear();
                    raw_tgt_spans.reserve(mapped.size());
                    raw_tgt_dens.reserve(mapped.size());
                    for (const auto & m : mapped) {
                        raw_tgt_spans.push_back(m.first);
                        raw_tgt_dens.push_back(m.second);
                    }
                }
                scored = true;
            } else {
                const char * detail = result.ok ? "no candidate scores" : luce_last_error();
                count(result.ok ? "drafter.no_lifts" : "drafter.failed");
                stats["drafter_error"] = detail ? detail : "";
                // PFLASH_FAIL_CLOSED=1 refuses the request; otherwise the newest content is served verbatim and the
                // view continues.
                if (http_detail::pflash_fail_closed_from_env()) {
                    prepared.pflash_failure_detail = detail ? detail : "";
                    return "PFlash unified view: the drafter pass gave no scores";
                }
                drafter_fallback = true;
                std::fprintf(stderr, "[pflash-unified] drafter pass gave no scores (%s): nothing paged or recalled\n",
                             detail ? detail : "");
                std::fflush(stderr);
            }
        }
        // The request probe's own pins (the question it found, its recency pin) stay whole. An earlier region kept its question's units when it was paged.
        const auto probe_pinned = [&] (int begin, int end) {
            for (const auto & span : result.probe_pins) {
                if (begin < span.end && end > span.begin) return true;
            }
            return false;
        };
        // A unit's ranking score: token-weighted mean of reranked scores (or raw Stage-1 lifts when no
        // reranker is loaded). PFLASH_RECALL_GATE continues to read raw `lifts` so its theta calibration holds.
        const auto unit_score = [&] (int begin, int end) {
            double sum = 0.0;
            double weight = 0.0;
            for (const auto & entry : rank_scores) {
                const int lo = (std::max)(begin, entry.first.begin);
                const int hi = (std::min)(end, entry.first.end);
                if (hi > lo) {
                    sum += entry.second * (double) (hi - lo);
                    weight += (double) (hi - lo);
                }
            }
            return weight > 0.0 ? sum / weight : std::nan("");
        };
        // The adaptive keep ratio only widens the curve: a prompt whose relevance spreads over a share eff of its
        // optional tokens keeps that share from kPFlashAdaptiveWidenEff (or the Stage-1 mass floor), and from
        // kPFlashAdaptiveBypassEff it is served uncompressed when the raw prompt fits max_ctx.
        const bool raw_fits_ctx = config_.max_ctx <= 0 || prompt_tokens + pflash_reserve <= config_.max_ctx;
        const bool adaptive_active = config_.pflash_adaptive_keep && scored && result.adaptive_valid;
        const bool adaptive_full = adaptive_active && result.adaptive_full_bypass && raw_fits_ctx;
        const float adaptive_widen_ratio = adaptive_active
            ? (result.adaptive_full_bypass ? luce::common::kPFlashAdaptiveBypassEff : result.adaptive_keep_ratio)
            : 0.0f;
        // The cap paging serves: the base cap, widened (never narrowed) by the adaptive ratio.
        const auto paging_cap = [&] (int droppable, int curve_tokens = 0) {
            const int cap = base_cap(droppable, curve_tokens);
            return adaptive_active ? (std::max)(cap, (int) std::floor((double) adaptive_widen_ratio * droppable)) : cap;
        };

        // Paging, per region: units between clean line cuts, admitted by score under the cap.
        struct Splice {
            int begin = 0;                   // raw target tokens [begin, end) replaced by ``tokens``
            int end = 0;
            std::vector<int32_t> tokens;
            std::vector<float> tok_scores;   // parallel to ``tokens`` (for KVFlash chunk scores)
            std::vector<pu::Piece> pieces;   // relative to ``tokens``
        };
        std::vector<Splice> splices;
        std::vector<pu::Region> new_regions;
        const int region_base = (int) held_regions.size();
        std::vector<int> batch_alloc_caps;
        if (scored && !adaptive_full && region_candidates.size() >= 2 && batch_curve_tokens > 0) {
            std::vector<BatchRegionSlot> slots;
            slots.reserve(region_candidates.size());
            int total_region_droppable = 0;
            for (size_t k : region_candidates) {
                total_region_droppable += cand_droppable[k];
                slots.push_back({newest[k].db, newest[k].de, cand_droppable[k]});
            }
            const int total_budget = paging_cap(total_region_droppable, batch_curve_tokens);
            batch_alloc_caps = allocate_batch_region_caps(slots, total_budget, rank_scores, target_estimate);
        }
        for (size_t slot = 0; slot < region_candidates.size(); ++slot) {
            const size_t k = region_candidates[slot];
            Candidate & c = newest[k];
            const auto verbatim_because = [&] (const std::string & why) {
                admission[k]["decision"] = why;
                count("verbatim." + why);
                verbatim.push_back(k);
            };
            if (!scored) {
                verbatim_because("unscored");
                continue;
            }
            if (adaptive_full) {
                verbatim_because("adaptive_full");
                continue;
            }
            // Page the message in line units, or in inline units; "" when it became a region, else why not.
            const auto page = [&] (bool inline_units) -> std::string {
                const pu::Lines & lines = candidate_lines(c);
                std::vector<size_t> common;
                {
                    const auto t0 = std::lower_bound(td.token_begin.begin(), td.token_begin.end(), lines.begin);
                    const auto t1 = std::upper_bound(td.token_begin.begin(), td.token_begin.end(), lines.end);
                    const auto d0 = std::lower_bound(dd.token_begin.begin(), dd.token_begin.end(), lines.begin);
                    const auto d1 = std::upper_bound(dd.token_begin.begin(), dd.token_begin.end(), lines.end);
                    std::set_intersection(t0, t1, d0, d1, std::back_inserter(common));
                    common.erase(std::unique(common.begin(), common.end()), common.end());
                }
                std::vector<size_t> proposed;
                for (const auto & lift : lifts) {
                    if (lift.first.begin > c.db && lift.first.begin < c.de) {
                        proposed.push_back(dd.token_begin[(size_t) lift.first.begin]);
                    }
                }
                pu::Region region;
                std::string why;
                // Inline units keep a short first or last line whole (a question under a one-line paste).
                const int est_drop = admission[k].value("droppable", 0);
                const int est_cap = slot < batch_alloc_caps.size()
                    ? (std::min)(est_drop, batch_alloc_caps[slot])
                    : paging_cap(est_drop, batch_curve_tokens);
                const int edge_limit = est_cap / 4;
                const auto line_tokens = [&] (size_t l) {
                    return token_from(td, lines.ends[l]) - token_from(td, lines.starts[l]);
                };
                const bool keep_first = lines.count() >= 2 && line_tokens(0) <= edge_limit;
                const bool keep_last = lines.count() >= 2 && line_tokens(lines.count() - 1) <= edge_limit;
                if (!(inline_units ? pu::layout_region_inline(text, lines, common, proposed, keep_first, keep_last,
                                                              region.layout, why)
                                   : pu::layout_region(lines, common, proposed, region.layout, why))) {
                    admission[k]["layout"] = why;
                    return std::string("layout");
                }
                const int units = region.layout.units();
                std::vector<int> cut_t;
                std::vector<int> cut_d;
                for (size_t cut : region.layout.cuts) {
                    cut_t.push_back(token_at(td, cut));
                    cut_d.push_back(token_at(dd, cut));
                }
                if (std::count(cut_t.begin(), cut_t.end(), -1) || std::count(cut_d.begin(), cut_d.end(), -1)) {
                    return std::string("unmapped_cut");
                }
                std::vector<int> cost((size_t) units);
                std::vector<double> score((size_t) units);
                region.mandatory.assign((size_t) units, 0);
                int droppable = 0;
                for (int u = 0; u < units; ++u) {
                    region.unit_tb.push_back(cut_t[(size_t) u]);
                    region.unit_te.push_back(cut_t[(size_t) u + 1]);
                    region.unit_db.push_back(cut_d[(size_t) u]);
                    region.unit_de.push_back(cut_d[(size_t) u + 1]);
                    cost[(size_t) u] = cut_t[(size_t) u + 1] - cut_t[(size_t) u];
                    score[(size_t) u] = unit_score(cut_d[(size_t) u], cut_d[(size_t) u + 1]);
                    region.mandatory[(size_t) u] =
                        pinned(cut_d[(size_t) u], cut_d[(size_t) u + 1]) ||
                        probe_pinned(cut_d[(size_t) u], cut_d[(size_t) u + 1]) ? 1 : 0;
                    if (!region.mandatory[(size_t) u]) droppable += cost[(size_t) u];
                }
                if (droppable <= 0) {
                    return std::string("all_pinned");
                }
                const int recall_cap = base_cap(droppable, batch_curve_tokens);
                const int cap = slot < batch_alloc_caps.size()
                    ? (std::min)(droppable, batch_alloc_caps[slot])
                    : paging_cap(droppable, batch_curve_tokens);
                std::map<std::pair<int, int>, int> marker_costs;
                const auto marker_line = [&] (int first, int last_unit) {
                    return pu::inserted_line(text, lines, region.layout.cuts[(size_t) first],
                                             region.layout.cuts[(size_t) last_unit + 1],
                                             pu::unit_marker_text(region.layout, first, last_unit));
                };
                const auto marker_cost = [&] (int first, int last_unit) {
                    const auto key = std::make_pair(first, last_unit);
                    const auto it = marker_costs.find(key);
                    if (it != marker_costs.end()) return it->second;
                    const int tokens = encode_len(marker_line(first, last_unit));
                    marker_costs.emplace(key, tokens);
                    return tokens;
                };
                const int total_lines = (int) lines.count();
                const auto preamble_line = [&] (int shown) {
                    return pu::inserted_line(text, lines, region.layout.head_end, region.layout.head_end,
                                             pu::region_preamble_text(c.kind, region.layout, shown, total_lines));
                };
                int fixed = encode_len(preamble_line(total_lines));
                // A line this cap cannot take even alone (one long line of prose) could only be dropped whole, whatever
                // it scores. The message's line check above budgets on all of its tokens, the always-kept lines too;
                // this is the region's own cap: the message is paged in inline units instead. A cap with no room past
                // the overheads takes no line at all: cap_below_overhead below.
                if (!inline_units) {
                    const int base = pu::admit_paging(cost, region.mandatory, {}, fixed, cap, marker_cost).cost;
                    const int widest_marker = marker_cost(0, units - 1);  // the whole run's: the most lines not shown
                    const int room = cap - base - widest_marker;
                    const auto line_cost = [&] (int l) {
                        return token_from(td, lines.ends[(size_t) l]) - token_from(td, lines.starts[(size_t) l]);
                    };
                    int longest = 0;
                    for (int u = 0; u < units; ++u) {
                        if (region.mandatory[(size_t) u]) continue;
                        for (int l = region.layout.cut_line[(size_t) u]; l < region.layout.cut_line[(size_t) u + 1]; ++l) {
                            longest = (std::max)(longest, line_cost(l));
                        }
                    }
                    // The head and tail lines are always kept: one of them past the room (or any, with no room) is
                    // paged inline too.
                    int longest_edge = 0;
                    for (int l = 0; l < region.layout.cut_line.front(); ++l) {
                        longest_edge = (std::max)(longest_edge, line_cost(l));
                    }
                    for (int l = region.layout.cut_line.back(); l < total_lines; ++l) {
                        longest_edge = (std::max)(longest_edge, line_cost(l));
                    }
                    if ((room > 0 && longest > room) || longest_edge > (std::max)(room, 0)) {
                        std::fprintf(stderr, "[pflash-unified] message %zu: a %d-token line is over its region's cap %d\n",
                                     c.message, longest, cap);
                        std::fflush(stderr);
                        return std::string("long_line");
                    }
                }
                const auto order = pu::rank_units(score, region.mandatory);
                pu::Admission admitted;
                std::string preamble;
                for (int attempt = 0; attempt < 3; ++attempt) {
                    admitted = pu::admit_paging(cost, region.mandatory, order, fixed, cap, marker_cost);
                    if (!admitted.ok) break;
                    int dropped_lines = 0;
                    for (int u = 0; u < units; ++u) {
                        if (!admitted.admitted[(size_t) u]) dropped_lines += region.layout.line_count(u, u);
                    }
                    preamble = preamble_line(total_lines - dropped_lines);
                    const int actual = encode_len(preamble);
                    if (admitted.cost - fixed + actual <= cap) {
                        admitted.cost += actual - fixed;
                        break;
                    }
                    fixed = actual;
                    admitted.ok = false;
                }
                if (!admitted.ok) {
                    return std::string("cap_below_overhead");
                }
                if (std::find(admitted.admitted.begin(), admitted.admitted.end(), 0) == admitted.admitted.end()) {
                    return std::string("nothing_dropped");
                }
                const int region_index = region_base + (int) new_regions.size();
                Splice splice;
                splice.begin = cut_t.front();
                splice.end = cut_t.back();
                const auto add = [&] (std::vector<int32_t> tokens, const char * kind, float sc = 0.0f) {
                    const int at = (int) splice.tokens.size();
                    const size_t nt = tokens.size();
                    splice.tokens.insert(splice.tokens.end(), tokens.begin(), tokens.end());
                    if (want_coop_scores) splice.tok_scores.insert(splice.tok_scores.end(), nt, sc);
                    splice.pieces.push_back({at, (int) splice.tokens.size(), kind, region_index, -1});
                };
                add(tokenizer_.encode(preamble), "preamble");
                int kept_tokens = 0;
                for (int u = 0; u < units;) {
                    if (admitted.admitted[(size_t) u]) {
                        int b = u;
                        while (b + 1 < units && admitted.admitted[(size_t) b + 1]) ++b;
                        const int at = (int) splice.tokens.size();
                        for (int uu = u; uu <= b; ++uu) {
                            const int tb = cut_t[(size_t) uu];
                            const int te = cut_t[(size_t) uu + 1];
                            splice.tokens.insert(splice.tokens.end(), raw.begin() + tb, raw.begin() + te);
                            if (want_coop_scores) {
                                const float sc = (std::isfinite(score[(size_t) uu]) && score[(size_t) uu] > 0.0)
                                    ? (float) score[(size_t) uu] : 0.0f;
                                splice.tok_scores.insert(splice.tok_scores.end(), (size_t) (te - tb), sc);
                            }
                            kept_tokens += te - tb;
                        }
                        splice.pieces.push_back({at, (int) splice.tokens.size(), "paged_text", region_index, -1, u, b + 1});
                        u = b + 1;
                        continue;
                    }
                    int b = u;
                    while (b + 1 < units && !admitted.admitted[(size_t) b + 1]) ++b;
                    add(tokenizer_.encode(marker_line(u, b)), "marker");
                    u = b + 1;
                }
                region.kind = c.kind;
                region.brief = c.brief;
                region.tool_call_id = c.call_id;
                region.content_sha = pu::sha1_hex(text.substr(c.cb, c.ce - c.cb));
                region.cb = c.cb;
                region.ce = c.ce;
                region.tb = c.tb;
                region.te = c.te;
                region.db = c.db;
                region.de = c.de;
                region.lines = lines;
                region.hashes = pu::line_hashes(text, lines);
                region.kept = admitted.admitted;
                region.held = admitted.admitted;
                region.reread.assign(lines.count(), 0);
                region.cap = recall_cap;
                region.droppable = droppable;
                admission[k]["units"] = units;
                admission[k]["kept_units"] = (int) std::count(admitted.admitted.begin(), admitted.admitted.end(), 1);
                admission[k]["mandatory_units"] =
                    (int) std::count(region.mandatory.begin(), region.mandatory.end(), 1);
                admission[k]["cap"] = cap;
                admission[k]["optional_served"] = admitted.cost;
                admission[k]["region_tokens"] = splice.end - splice.begin;
                admission[k]["served_tokens"] = splice.tokens.size();
                admission[k]["kept_tokens"] = kept_tokens;
                admission[k]["lines"] = total_lines;
                admission[k]["escaped_lines"] = lines.escaped;
                if (inline_units) admission[k]["units_kind"] = "inline";
                admission[k]["region"] = region_index;
                count(c.kind == pu::RegionKind::ToolOutput ? "region.tool_output" : "region.user_content");
                new_regions.push_back(std::move(region));
                splices.push_back(std::move(splice));
                return std::string();
            };
            std::string why = page(!c.inline_because.empty());
            if (c.inline_because.empty() &&
                (why == "layout" || why == "unmapped_cut" || why == "long_line" || why == "cap_below_overhead")) {
                // Line units cannot page it: inline units can (one long line, no clean head or tail cut, always-kept
                // lines that fill the cap).
                count("inline." + why);
                admission[k]["inline_because"] = why;
                why = page(true);
            }
            if (!why.empty()) verbatim_because(why);
        }

        // Re-reads: a newest message served verbatim (rejected above, or fallen back while paging) that repeats lines of
        // an earlier region covers them; a unit whose informative lines are all covered is held (never recalled).
        int covered_units = 0;
        for (size_t k : verbatim) {
            Candidate & c = newest[k];
            // An earlier message is where a region came from, not a repeat of it.
            if (c.history || !c.located || c.ce <= c.cb || held_regions.empty()) continue;
            const auto hashes = pu::line_hashes(text, candidate_lines(c));
            for (auto & region : held_regions) {
                const auto match = pu::match_reread(hashes, region.hashes);
                if (match.matched_candidate == 0) continue;
                for (size_t line = 0; line < region.reread.size(); ++line) {
                    if (match.region_covered[line]) region.reread[line] = 1;
                }
                for (int u = 0; u < region.layout.units(); ++u) {
                    if (region.held[(size_t) u]) continue;
                    const auto unit = pu::unit_lines(region.lines, region.layout, u, u);
                    if (pu::lines_covered(region.reread, match.region_informative, unit.first, unit.second)) {
                        region.held[(size_t) u] = 1;
                        ++covered_units;
                    }
                }
            }
        }

        // Recall: each earlier region's unheld units, best first, under the region's cap, appended as
        // labelled excerpts at the start of the question; nothing served before is touched.
        json recall_stats = nullptr;
        json gate_stats = nullptr;
        bool recall_fired = false;
        if (recall && scored) {
            Splice block;
            block.begin = block.end = recall_at;
            const std::string open = recall_after_tool ? pu::recall_open_after_tool() : std::string(pu::recall_open());
            const std::string close = recall_after_tool ? pu::recall_close_after_tool() : pu::recall_close();
            const int wrapper = encode_len(open) + encode_len(close);
            size_t largest = 0;
            for (size_t ri = 1; ri < held_regions.size(); ++ri) {
                if (held_regions[ri].cap > held_regions[largest].cap) largest = ri;
            }
            // Each region's candidates: unheld units, their scores, costs and the region's cap.
            const size_t region_count = held_regions.size();
            std::vector<pu::RecallRegion> candidates(region_count);
            std::vector<std::vector<int>> orders(region_count);
            std::vector<int> region_caps(region_count);
            for (size_t ri = 0; ri < region_count; ++ri) {
                pu::Region & region = held_regions[ri];
                pu::RecallRegion & rc = candidates[ri];
                const int units = region.layout.units();
                rc.score.assign((size_t) units, 0.0);
                rc.unit_cost.assign((size_t) units, 0);
                rc.held = region.held;
                for (int u = 0; u < units; ++u) {
                    rc.score[(size_t) u] = unit_score(region.unit_db[(size_t) u], region.unit_de[(size_t) u]);
                    if (region.held[(size_t) u]) continue;
                    if (region.lines.escaped) {
                        const size_t from = region.layout.cuts[(size_t) u];
                        const size_t to = region.layout.cuts[(size_t) u + 1];
                        rc.unit_cost[(size_t) u] = data_len(pu::json_unescape(text, from, to));
                    } else {
                        rc.unit_cost[(size_t) u] = region.unit_te[(size_t) u] - region.unit_tb[(size_t) u];
                    }
                }
                rc.label_cost = data_len(pu::recall_label_text(region.kind, region.brief) + "\n") + encode_len("\n");
                region_caps[ri] = region.cap;
                rc.cap = region_caps[ri] - (ri == largest ? wrapper : 0);
                orders[ri] = pu::rank_units(rc.score, rc.held);
            }
            std::vector<pu::Admission> planned(region_count);
            const auto nothing = [&] {
                for (size_t ri = 0; ri < region_count; ++ri) {
                    planned[ri].ok = true;
                    planned[ri].admitted.assign((size_t) held_regions[ri].layout.units(), 0);
                }
            };
            // The head's mass on a span: its candidates' lift x overlap / input (the lifts are mass per token
            // relative to uniform, pflash_compress.cpp), pinned candidates excluded so that D <= S. S: every
            // candidate that is not pinned, less what this request's new regions dropped (that content is
            // neither present nor recallable here, and counting it would dilute the deficit of the older
            // regions). A non-finite lift anywhere leaves S non-finite: unscorable, never a silent zero.
            double context = 0.0;
            double new_dropped = 0.0;
            int context_tokens = 0;
            int new_dropped_tokens = 0;
            if (pflash_recall_gate_ > 0.0) {
                const auto mass_of = [&] (int begin, int end) {
                    double mass = 0.0;
                    for (const auto & lift : lifts) {
                        if (pinned(lift.first.begin, lift.first.end)) continue;
                        const int lo = (std::max)(begin, lift.first.begin);
                        const int hi = (std::min)(end, lift.first.end);
                        if (hi > lo) mass += lift.second * (double) (hi - lo);
                    }
                    return mass / (double) (std::max)(1, input);
                };
                for (const auto & lift : lifts) {
                    if (pinned(lift.first.begin, lift.first.end)) continue;
                    const int len = lift.first.end - lift.first.begin;
                    context += lift.second * (double) len / (double) (std::max)(1, input);
                    context_tokens += len;
                }
                for (const auto & region : new_regions) {
                    for (int u = 0; u < region.layout.units(); ++u) {
                        if (!region.held[(size_t) u]) {
                            new_dropped += mass_of(region.unit_db[(size_t) u], region.unit_de[(size_t) u]);
                            new_dropped_tokens += (std::max)(0, region.unit_de[(size_t) u] - region.unit_db[(size_t) u]);
                        }
                    }
                }
                const double gate_ctx_est = context - new_dropped;
                const int gate_ctx_toks = (std::max)(1, context_tokens - new_dropped_tokens);
                for (size_t ri = 0; ri < region_count; ++ri) {
                    const pu::Region & region = held_regions[ri];
                    auto & mass = candidates[ri].mass;
                    auto & ulift = candidates[ri].unit_lift;
                    mass.assign((size_t) region.layout.units(), 0.0);
                    ulift.assign((size_t) region.layout.units(), 0.0);
                    for (int u = 0; u < region.layout.units(); ++u) {
                        if (!region.held[(size_t) u]) {
                            const double m = mass_of(region.unit_db[(size_t) u], region.unit_de[(size_t) u]);
                            mass[(size_t) u] = m;
                            const int u_toks = (std::max)(1, region.unit_de[(size_t) u] - region.unit_db[(size_t) u]);
                            ulift[(size_t) u] = (gate_ctx_est > 0.0 && std::isfinite(gate_ctx_est) && std::isfinite(m))
                                ? (m / gate_ctx_est) * ((double) gate_ctx_toks / (double) u_toks)
                                : std::nan("");
                        }
                    }
                }
            }
            const double gate_context = context - new_dropped;
            if (pflash_recall_gate_ > 0.0) {
                if (!(gate_context > 0.0) || !std::isfinite(gate_context)) {
                    count("recall.unscorable");
                    gate_stats = {{"decision", "unscorable"}, {"theta", pflash_recall_gate_}};
                    nothing();
                } else {
                    // On autonomous tool turns, require at least 2.0x uniform attention lift to
                    // enter recall and stop admitting diffuse low-lift tail units after top-2
                    // reranked units so routine status outputs (git status/ls/pwd) stay lean.
                    const double min_unit_lift = recall_after_tool ? 2.0 : 0.0;
                    auto gated = pu::admit_recall_gated(candidates, gate_context, pflash_recall_gate_, min_unit_lift);
                    planned = std::move(gated.regions);
                    count(gated.gated ? "recall.gate_present" : "recall.gate_admitted");
                    gate_stats = {{"decision", gated.gated ? "present" : "admitted"},
                                  {"theta", pflash_recall_gate_}, {"context_mass", gate_context},
                                  {"new_dropped_mass", new_dropped}, {"deficit_before", gated.deficit_before},
                                  {"deficit_planned", gated.deficit_after}};
                }
            } else {
                for (size_t ri = 0; ri < region_count; ++ri) {
                    const int label_cost = candidates[ri].label_cost;
                    planned[ri] = pu::admit_recall(candidates[ri].unit_cost, candidates[ri].held, orders[ri],
                                                   candidates[ri].cap, [&] (int, int) { return label_cost; });
                }
            }
            double final_deficit = 0.0;
            int trimmed_units = 0;
            std::vector<int32_t> excerpts;
            std::vector<float> excerpt_scores;
            std::vector<pu::Piece> excerpt_pieces;
            bool excerpts_trail = true;   // the last excerpt so far ends with a newline
            recall_stats = json::array();
            for (size_t ri = 0; ri < region_count; ++ri) {
                pu::Region & region = held_regions[ri];
                const int units = region.layout.units();
                const auto run_text = [&] (int first, int last_unit) {
                    const size_t from = region.layout.cuts[(size_t) first];
                    const size_t to = region.layout.cuts[(size_t) last_unit + 1];
                    return region.lines.escaped ? pu::json_unescape(text, from, to) : text.substr(from, to - from);
                };
                const std::string label = pu::recall_label_text(region.kind, region.brief);
                const int region_cap = region_caps[ri];
                const int cap = candidates[ri].cap;
                const auto & order = orders[ri];
                auto admitted = std::move(planned[ri]);
                const int planned_taken = admitted.taken;
                // The excerpts as served; over the cap (a tokenisation join), the lowest-ranked unit goes.
                std::vector<int32_t> tokens;
                std::vector<float> tok_scores;
                std::vector<pu::Piece> pieces;
                bool trail = excerpts_trail;
                const int region_index = (int) ri;
                // Excerpts are separated by one blank line: label line, the run's lines, blank line, next label.
                const auto build = [&] {
                    tokens.clear();
                    tok_scores.clear();
                    pieces.clear();
                    trail = excerpts_trail;
                    bool first = excerpts.empty();
                    const auto add = [&] (std::vector<int32_t> part, const char * kind, float sc = 0.0f,
                                          int unit_b = -1, int unit_e = -1) {
                        const int at = (int) tokens.size();
                        const size_t nt = part.size();
                        tokens.insert(tokens.end(), part.begin(), part.end());
                        if (want_coop_scores) tok_scores.insert(tok_scores.end(), nt, sc);
                        pieces.push_back({at, (int) tokens.size(), kind, region_index, -1, unit_b, unit_e});
                    };
                    for (int u = 0; u < units;) {
                        if (!admitted.admitted[(size_t) u]) {
                            ++u;
                            continue;
                        }
                        int b = u;
                        while (b + 1 < units && admitted.admitted[(size_t) b + 1]) ++b;
                        float run_sc = 0.0f;
                        if (want_coop_scores) {
                            for (int uu = u; uu <= b; ++uu) {
                                if ((size_t) uu < candidates[ri].score.size() &&
                                    std::isfinite(candidates[ri].score[(size_t) uu]) &&
                                    candidates[ri].score[(size_t) uu] > run_sc) {
                                    run_sc = (float) candidates[ri].score[(size_t) uu];
                                }
                            }
                        }
                        const std::string body = run_text(u, b);
                        const bool lead = !body.empty() && body.front() == '\n';
                        if (!first) add(tokenizer_.encode(trail ? "\n" : "\n\n"), "recall_wrapper");
                        first = false;
                        // The label names the request's call, and the body is
                        // its text: both encode as the codec encodes message text.
                        add(layout.encode_data(tokenizer_, label + (lead ? "" : "\n")), "recall_label");
                        if (region.lines.escaped) {
                            add(layout.encode_data(tokenizer_, body), "recall_text", run_sc, u, b + 1);
                        } else {
                            add(std::vector<int32_t>(raw.begin() + region.unit_tb[(size_t) u],
                                                     raw.begin() + region.unit_te[(size_t) b]),
                                "recall_text", run_sc, u, b + 1);
                        }
                        trail = !body.empty() && body.back() == '\n';
                        u = b + 1;
                    }
                };
                build();
                for (auto it = admitted.taken > 0 ? order.rbegin() : order.rend();
                     (int) tokens.size() > cap && it != order.rend(); ++it) {
                    if (!admitted.admitted[(size_t) *it]) continue;
                    admitted.admitted[(size_t) *it] = 0;
                    --admitted.taken;
                    build();
                }
                int appended_units = 0;
                for (int u = 0; u < units; ++u) {
                    if (!admitted.admitted[(size_t) u]) {
                        // The gate's result as served: what the cap trim removed is still missing.
                        if (!candidates[ri].held[(size_t) u] && (size_t) u < candidates[ri].mass.size()) {
                            final_deficit += candidates[ri].mass[(size_t) u];
                        }
                        continue;
                    }
                    region.held[(size_t) u] = 1;
                    ++appended_units;
                }
                trimmed_units += planned_taken - admitted.taken;
                region.recalled_tokens += (int) tokens.size();
                if (!tokens.empty()) excerpts_trail = trail;
                for (auto piece : pieces) {
                    piece.begin += (int) excerpts.size();
                    piece.end += (int) excerpts.size();
                    excerpt_pieces.push_back(piece);
                }
                excerpts.insert(excerpts.end(), tokens.begin(), tokens.end());
                excerpt_scores.insert(excerpt_scores.end(), tok_scores.begin(), tok_scores.end());
                recall_stats.push_back({{"region", region_index}, {"units", appended_units},
                                        {"tokens", tokens.size()}, {"cap", region_cap},
                                        {"wrapper", ri == largest ? wrapper : 0},
                                        {"cumulative_tokens", region.recalled_tokens}});
            }
            if (gate_stats.is_object() && gate_stats.contains("deficit_planned")) {
                gate_stats["deficit_after"] = final_deficit / gate_context;
                gate_stats["trimmed_units"] = trimmed_units;
            }
            if (excerpts.empty()) {
                count("recall.empty");
            } else {
                recall_fired = true;
                count("recall.fired");
                const auto open_tokens = tokenizer_.encode(open);
                block.tokens = open_tokens;
                if (want_coop_scores) block.tok_scores.assign(open_tokens.size(), 0.0f);
                block.pieces.push_back({0, (int) open_tokens.size(), "recall_wrapper", -1, -1});
                for (auto piece : excerpt_pieces) {
                    piece.begin += (int) open_tokens.size();
                    piece.end += (int) open_tokens.size();
                    block.pieces.push_back(piece);
                }
                block.tokens.insert(block.tokens.end(), excerpts.begin(), excerpts.end());
                if (want_coop_scores) block.tok_scores.insert(block.tok_scores.end(), excerpt_scores.begin(), excerpt_scores.end());
                const int close_at = (int) block.tokens.size();
                const auto close_tokens = tokenizer_.encode(close);
                block.tokens.insert(block.tokens.end(), close_tokens.begin(), close_tokens.end());
                if (want_coop_scores) block.tok_scores.insert(block.tok_scores.end(), close_tokens.size(), 0.0f);
                block.pieces.push_back({close_at, (int) block.tokens.size(), "recall_wrapper", -1, -1});
                splices.insert(splices.begin(), std::move(block));
            }
        }

        // The served prompt = the view's served prefix, then the raw prompt from where the view ended with
        // every splice applied (raw target slices between them).
        std::stable_sort(splices.begin(), splices.end(),
                         [] (const Splice & a, const Splice & b) { return a.begin < b.begin; });
        std::vector<int32_t> served;
        std::vector<float> served_chunk_scores;
        bool coop_scores_complete = want_coop_scores && scored;
        std::vector<pu::Piece> pieces;
        const auto mark_served_score = [&] (int b, int e, float v) {
            if (!coop_scores_complete || e <= b || v <= 0.0f || !std::isfinite(v)) return;
            const int c1 = (e - 1) / 64;
            if ((int) served_chunk_scores.size() <= c1) served_chunk_scores.resize((size_t) c1 + 1, 0.0f);
            for (int c = b / 64; c <= c1; ++c) {
                if (v > served_chunk_scores[(size_t) c]) served_chunk_scores[(size_t) c] = v;
            }
        };
        const auto mark_raw_range = [&] (int dst_at, int from, int to) {
            if (!coop_scores_complete || raw_tgt_spans.empty() || to <= from) return;
            for (size_t i = 0; i < raw_tgt_spans.size(); ++i) {
                if (raw_tgt_spans[i].begin >= to) break;
                const int lo = (std::max)(from, raw_tgt_spans[i].begin);
                const int hi = (std::min)(to, raw_tgt_spans[i].end);
                if (hi > lo) mark_served_score(dst_at + (lo - from), dst_at + (hi - from), (float) raw_tgt_dens[i]);
            }
        };
        const int turn_index = (continues ? view.turns : 0) + 1;
        int position = 0;
        if (continues) {
            served.assign(view.view_tokens.begin(), view.view_tokens.begin() + view.view_gen_begin);
            int raw_pos = 0;
            std::vector<std::vector<double>> cached_unit_scores;
            if (coop_scores_complete) cached_unit_scores.resize(held_regions.size());
            auto invalidate_coop = [&] {
                coop_scores_complete = false;
                served_chunk_scores.clear();
            };
            const auto region_unit_score = [&] (int ri, int u) -> double {
                auto & vec = cached_unit_scores[(size_t) ri];
                const pu::Region & reg = held_regions[(size_t) ri];
                if (vec.empty()) vec.assign((size_t) reg.layout.units(), -1.0);
                double & val = vec[(size_t) u];
                if (val < 0.0) {
                    const double sc = unit_score(reg.unit_db[(size_t) u], reg.unit_de[(size_t) u]);
                    val = (std::isfinite(sc) && sc > 0.0) ? sc : 0.0;
                }
                return val;
            };
            int covered_end = 0;
            for (auto piece : view.pieces) {
                if (piece.begin >= view.view_gen_begin) continue;
                piece.end = (std::min)(piece.end, view.view_gen_begin);
                const int pb = piece.begin;
                const int pe = piece.end;
                const int plen = pe - pb;
                if (coop_scores_complete) {
                    if (pb != covered_end || pe < pb) {
                        invalidate_coop();
                    } else if (plen > 0) {
                        if (piece.kind == "raw" || piece.kind == "generation") {
                            if (raw_pos + plen <= view.raw_gen_begin &&
                                std::equal(view.view_tokens.begin() + pb,
                                           view.view_tokens.begin() + pe,
                                           raw.begin() + raw_pos)) {
                                mark_raw_range(pb, raw_pos, raw_pos + plen);
                                raw_pos += plen;
                            } else {
                                // Unmatched raw span: fall back to backend scorer instead of misaligning scores.
                                invalidate_coop();
                            }
                        } else if (piece.kind == "recall_wrapper" || piece.kind == "recall_label") {
                            // Synthetic wrapper/label tokens carry no source score.
                        } else if (piece.region >= 0 && piece.region < (int) held_regions.size()) {
                            const pu::Region & reg = held_regions[(size_t) piece.region];
                            if (piece.kind == "paged_text") {
                                const int n_units = reg.layout.units();
                                if (piece.unit_begin >= 0 && piece.unit_end > piece.unit_begin &&
                                    piece.unit_end <= n_units &&
                                    (int) reg.unit_tb.size() >= piece.unit_end &&
                                    (int) reg.unit_te.size() >= piece.unit_end) {
                                    int off = 0;
                                    bool match = true;
                                    for (int u = piece.unit_begin; u < piece.unit_end; ++u) {
                                        const int tb = reg.unit_tb[(size_t) u];
                                        const int te = reg.unit_te[(size_t) u];
                                        const int utok = te - tb;
                                        if (tb < 0 || te < tb || te > (int) raw.size() ||
                                            off + utok > plen ||
                                            !std::equal(view.view_tokens.begin() + pb + off,
                                                        view.view_tokens.begin() + pb + off + utok,
                                                        raw.begin() + tb)) {
                                            match = false;
                                            break;
                                        }
                                        const double sc = region_unit_score(piece.region, u);
                                        if (utok > 0 && sc > 0.0) {
                                            mark_served_score(pb + off, pb + off + utok, (float) sc);
                                        }
                                        off += utok;
                                    }
                                    if (!match || off != plen) {
                                        invalidate_coop();
                                    } else if (!reg.unit_te.empty()) {
                                        raw_pos = (std::max)(raw_pos, reg.unit_te.back());
                                    }
                                } else {
                                    invalidate_coop();
                                }
                            } else if (piece.kind == "preamble" || piece.kind == "marker") {
                                if (!reg.unit_te.empty()) raw_pos = (std::max)(raw_pos, reg.unit_te.back());
                            } else if (piece.kind == "recall_text") {
                                if (piece.unit_begin >= 0 && piece.unit_end > piece.unit_begin &&
                                    piece.unit_end <= reg.layout.units()) {
                                    double best = 0.0;
                                    for (int u = piece.unit_begin; u < piece.unit_end; ++u) {
                                        best = (std::max)(best, region_unit_score(piece.region, u));
                                    }
                                    if (best > 0.0) mark_served_score(pb, pe, (float) best);
                                } else {
                                    // Legacy view lacking excerpt unit provenance: fall back to backend scorer.
                                    invalidate_coop();
                                }
                            } else {
                                invalidate_coop();
                            }
                        } else {
                            invalidate_coop();
                        }
                    }
                    if (coop_scores_complete) covered_end = pe;
                }
                pieces.push_back(piece);
            }
            if (coop_scores_complete && covered_end != view.view_gen_begin) {
                invalidate_coop();
            }
            position = view.raw_gen_begin;
        }
        const auto add_raw = [&] (int from, int to, const char * kind) {
            if (to <= from) return;
            const int at = (int) served.size();
            served.insert(served.end(), raw.begin() + from, raw.begin() + to);
            mark_raw_range(at, from, to);
            pieces.push_back({at, (int) served.size(), kind, -1, turn_index});
        };
        bool ordered = true;
        for (auto & splice : splices) {
            if (splice.begin < position || splice.end > raw_gen_begin) {
                ordered = false;
                break;
            }
            add_raw(position, splice.begin, "raw");
            const int at = (int) served.size();
            served.insert(served.end(), splice.tokens.begin(), splice.tokens.end());
            if (coop_scores_complete) {
                if (!splice.tokens.empty() && splice.tok_scores.size() != splice.tokens.size()) {
                    coop_scores_complete = false;
                    served_chunk_scores.clear();
                } else {
                    for (size_t i = 0; i < splice.tok_scores.size(); ++i) {
                        if (splice.tok_scores[i] > 0.0f) {
                            mark_served_score(at + (int) i, at + (int) i + 1, splice.tok_scores[i]);
                        }
                    }
                }
            }
            for (auto piece : splice.pieces) {
                piece.begin += at;
                piece.end += at;
                piece.turn = turn_index;
                pieces.push_back(piece);
            }
            position = splice.end;
        }
        if (!ordered) return serve_raw("splice_order");
        add_raw(position, raw_gen_begin, "raw");
        add_raw(raw_gen_begin, prompt_tokens, "generation");

        if (continues && config_.max_ctx > 0 && (int) served.size() + pflash_reserve > config_.max_ctx) {
            // A view that cannot continue is reset to admission on the raw prompt.
            count("reset.context");
            stats["reset"] = "context";
            stats.erase("recall_gate");
            continue;
        }
        // A turn served raw instead of continuing a stored view leaves a raw view (no regions), so its
        // descendants continue what it served rather than the view it replaced. Not when the raw prompt does
        // not fit either: a retry with a smaller output allowance may still continue that view.
        const bool raw_fits = config_.max_ctx <= 0 || prompt_tokens + pflash_reserve <= config_.max_ctx;
        if (!continues && new_regions.empty() && !(found_view && raw_fits)) {
            stats["admission"] = listed(admission);
            std::string raw_err = serve_raw(region_candidates.empty()
                                                ? "no_region"
                                                : (adaptive_full ? "adaptive_full" : "no_region_paged"));
            if (adaptive_full) {
                prepared.pflash_stats["adaptive"] = {{"eff", result.adaptive_eff},
                                                     {"widen_ratio", 1.0f},
                                                     {"bypass_full", true},
                                                     {"bypass_new_regions", true}};
            }
            return raw_err;
        }

        pu::View next;
        next.lineage = continues ? view.lineage : ++pflash_unified_lineage_;
        next.version = continues ? view.version + 1 : 1;
        // Stamp the view with the asset identities that actually produced these scores
        // when the drafter reported them (or the live on-disk identities otherwise).
        // Mark fail-open fallback views so a subsequent PFLASH_FAIL_CLOSED=1 request
        // (or retry after a transient failure) never reuses a degraded view.
        next.config = (scored && !result.loaded_assets_identity.empty())
            ? (pflash_unified_config_ + "|" + result.loaded_assets_identity)
            : live_unified_config;
        if (reranker_fallback) next.config += "|reranker_fallback=1";
        if (drafter_fallback)  next.config += "|drafter_fallback=1";
        next.raw_tokens = raw;
        next.raw_gen_begin = raw_gen_begin;
        next.drafter_ids = drafter_ids;
        // With no generation prompt the drafter prompt ends at the last turn's closing marker, which a drafter that
        // spells markers as text (Qwen3.5: "|>" + "<|" -> "|><|") tokenizes differently once the next turn follows;
        // the view's drafter prefix stops at that turn's content so the next request still extends it.
        next.drafter_gen_begin = empty_generation_prompt ? turn.turns.back().content_end : turn.generation_begin;
        next.view_tokens = served;
        next.view_gen_begin = (int) (served.size() - generation.size());
        next.regions = std::move(held_regions);
        for (auto & region : new_regions) next.regions.push_back(std::move(region));
        next.pieces = pieces;
        next.turns = turn_index;

        const char * decision = !new_regions.empty() ? (recall_fired ? "region_recall" : "region")
                              : recall_fired ? "recall" : continues ? "continue" : "raw";
        if (std::strcmp(decision, "raw") == 0) {
            count("raw.reset");
            stats["reason"] = "reset";
        } else {
            count(std::string("serve.") + decision);
        }
        stats["decision"] = decision;
        stats["turn"] = turn_index;
        stats["lineage"] = next.lineage;
        stats["continued"] = continues;
        stats["reused_tokens"] = continues ? view.view_gen_begin : 0;
        stats["served_tokens"] = served.size();
        stats["over_raw"] = (int) served.size() - prompt_tokens;
        stats["admission"] = listed(admission);
        stats["regions"] = next.regions.size();
        stats["reread_held_units"] = covered_units;
        if (!recall_stats.is_null()) stats["recall"] = recall_stats;
        if (!gate_stats.is_null()) stats["recall_gate"] = gate_stats;
        if (recall && !scored) stats["recall"] = "unscored";
        json piece_list = json::array();
        for (const auto & piece : pieces) {
            piece_list.push_back({piece.begin, piece.end, piece.kind, piece.region, piece.turn});
        }
        stats["pieces"] = std::move(piece_list);

        prepared.tokens = served;
        prepared.compressed = served != raw;
        prepared.unified_view = true;
        prepared.snapshot_cut = next.view_gen_begin;
        if (coop_scores_complete && !served_chunk_scores.empty()) {
            const size_t n_chunks = (served.size() + 63) / 64;
            if (served_chunk_scores.size() != n_chunks) {
                served_chunk_scores.resize(n_chunks, 0.0f);
            }
            next.pflash_chunk_scores = served_chunk_scores;
            prepared.pflash_chunk_scores = std::move(served_chunk_scores);
        }
        prepared.pflash_stats = {
            {"unified", stats},
            {"compress_ms", std::round(compress_ms * 10.0) / 10.0},
            {"drafter_input_tokens", input},
            {"compressed_tokens", served.size()},
            {"drafter_fingerprint_fnv1a64", http_detail::pflash_token_fingerprint(drafter_ids)},
        };
        const bool whole_prompt_bypass = adaptive_full && served == raw;
        if (scored || !result.candidate_lifts.empty() || result.ok) {
            prepared.pflash_stats["scorer_resume"] = result.scorer_resume;
            prepared.pflash_stats["scorer_new_tokens"] = result.scorer_new_tokens;
            prepared.pflash_stats["scorer_forward_ms"] = std::round(result.scorer_forward_s * 10000.0) / 10.0;
            if (adaptive_active) {
                prepared.pflash_stats["adaptive"] = {{"eff", result.adaptive_eff},
                                                     {"widen_ratio", adaptive_full ? 1.0f : adaptive_widen_ratio},
                                                     {"bypass_full", whole_prompt_bypass},
                                                     {"bypass_new_regions", adaptive_full}};
            }
        }
        char adaptive_log[64] = "";
        if (adaptive_active && (adaptive_full || adaptive_widen_ratio > 0.0f)) {
            std::snprintf(adaptive_log, sizeof adaptive_log, " adaptive=%.3f(eff=%.3f%s)",
                          adaptive_full ? 1.0f : adaptive_widen_ratio, result.adaptive_eff,
                          adaptive_full ? (whole_prompt_bypass ? ",full" : ",new_verbatim") : "");
        }
        std::fprintf(stderr,
            "[pflash-unified] %s turn=%d served=%zu raw=%d reused=%d regions=+%zu/%zu recall=%s%s%s%s\n",
            decision, turn_index, served.size(), prompt_tokens, continues ? view.view_gen_begin : 0,
            new_regions.size(), next.regions.size(),
            recall_fired ? "fired" : (recall_stats.is_array() ? "empty" : (recall ? "unscored" : "no")),
            adaptive_log,
            disk_cache_.disabled() ? "" : " cached_source=",
            disk_cache_.disabled() ? "" : restorable_prefix.source);
        std::fflush(stderr);
        // A view the RAM store evicts goes to disk (with the disk session cache on), as an evicted KV snapshot does.
        // Throwaway internal tool-check note passes keep no view of their own so they never pollute or evict real sessions.
        if (!req.tool_checks_note) {
            for (const auto & evicted : pflash_unified_views_.remember(std::move(next))) {
                if (pflash_unified_disk_views_.enabled()) pflash_unified_disk_views_.save(evicted);
            }
        }
        if (prepared.compressed) trace_pflash_served(req, prepared);
        return {};
    }
    return serve_raw("reset_failed");
}

HttpServer::PreparedPrompt HttpServer::prepare_prompt(
        const ParsedRequest & req) {
    PreparedPrompt prepared;
    prepared.tokens = req.prompt_tokens;
    prepared.max_output = req.max_output;
    if (req.images) {
        if (!config_.image_input_enabled || !req.images->matches(prepared.tokens)) {
            prepared.error_status = 400;
            prepared.error = "image request binding or serving mode is invalid";
        } else {
            prepared.images = req.images;
        }
        return prepared;
    }

    if (http_pflash_active() && !req.context_pruned) {
        const int prompt_tokens = (int) req.prompt_tokens.size();
        const bool should_compress =
            prompt_tokens >= config_.pflash_threshold;
        if (should_compress) {
            PreparedPrompt uncompressed = prepared;
            prepared.error = apply_pflash_compression(req, prepared);
            if (!prepared.error.empty()) {
                // Failure policy D5: serve the raw prompt when it is admissible,
                // and record the fallback; PFLASH_FAIL_CLOSED=1 keeps the error.
                const bool fail_closed = http_detail::pflash_fail_closed_from_env();
                const bool can_trim_fallback = trims_reply_after_pflash(
                    req.routed, req.max_output_from_client, req.max_output, config_.max_ctx);
                const int fallback_fitted =
                    fit_reply_to_context(prompt_tokens, req.max_output, config_.max_ctx);
                const int fallback_max_output =
                    (can_trim_fallback && fallback_fitted > 0)
                        ? fallback_fitted : req.max_output;
                const auto decision = http_detail::pflash_fallback_decision(
                    prepared.error, fail_closed, prompt_tokens,
                    fallback_max_output, config_.max_ctx);
                const std::string reason = http_detail::pflash_failure_reason(
                    prepared.error, prepared.pflash_failure_detail);
                {
                    std::lock_guard<std::mutex> lk(pflash_failure_mu_);
                    if (decision.fallback) {
                        ++pflash_fallback_served_;
                        ++pflash_fallback_reasons_[reason];
                    } else {
                        ++pflash_fallback_refused_;
                        ++pflash_refused_reasons_[decision.refused];
                    }
                }
                if (!decision.fallback) {
                    if (!fail_closed) {
                        std::fprintf(stderr,
                            "[pflash-fallback] refused=%s reason=%s prompt_tokens=%d "
                            "max_ctx=%d error=%s\n",
                            decision.refused.c_str(), reason.c_str(), prompt_tokens,
                            config_.max_ctx, prepared.error.c_str());
                        std::fflush(stderr);
                    }
                    prepared.error_status = 500;
                    return prepared;
                }
                std::fprintf(stderr,
                    "[pflash-fallback] serving the raw prompt (%d tokens) reason=%s "
                    "error=%s detail=%s\n",
                    prompt_tokens, reason.c_str(), prepared.error.c_str(),
                    prepared.pflash_failure_detail.c_str());
                std::fflush(stderr);
                json record = {
                    {"reason", reason},
                    {"error", prepared.error},
                    {"prompt_tokens", prompt_tokens},
                };
                if (!prepared.pflash_failure_detail.empty()) {
                    record["detail"] = prepared.pflash_failure_detail;
                }
                // A raw fallback replaces the conversation's served prefix: its views
                // must not continue, or the next turn would revive dropped history.
                // A tool-checks note pass serves nothing the conversation continues.
                if (!req.tool_checks_note) {
                    const size_t unified_forgotten = forget_unified_views(req.prompt_tokens);
                    if (unified_forgotten > 0) record["unified_lineages_forgotten"] = unified_forgotten;
                }
                prepared = std::move(uncompressed);
                prepared.pflash_stats = {{"pflash_fallback", std::move(record)}};
            }
        }
    }

    // PFLASH_VIEW_TRACE_PATH: every request leaves one record, the
    // uncompressed ones too (kind "raw"), so a reader never has to infer
    // what was served from the absence of a line.
    if (!prepared.compressed && prepared.error.empty()) trace_pflash_served(req, prepared);

    const int prompt_length = (int) prepared.tokens.size();
    // validate_request_context defers reply trimming while PFlash may run;
    // apply the matching post-PFlash trim now (admission.h).
    if (trims_reply_after_pflash(
            req.routed, req.max_output_from_client, prepared.max_output, config_.max_ctx)) {
        const int fitted =
            fit_reply_to_context(prompt_length, prepared.max_output, config_.max_ctx);
        if (fitted > 0 && fitted < prepared.max_output) {
            std::fprintf(stderr,
                "[server] max_tokens=%d trimmed to %d: the prompt takes %d of "
                "the %d-token context\n",
                prepared.max_output, fitted, prompt_length, config_.max_ctx);
            prepared.max_output = fitted;
        }
    }
    if (effective_prompt_overflows(
            prompt_length, -1, prepared.max_output, config_.max_ctx)) {
        prepared.error_status = 400;
        prepared.error = context_overflow_message(
            config_.max_ctx, prompt_length, prepared.max_output);
    }
    return prepared;
}

bool HttpServer::forward_upstream(
        ServerJob * job, const ParsedRequest & req,
        const PreparedPrompt & prepared) {
    if (req.images) return false;
#ifdef LUCE_HAS_CURL
    if (config_.pflash_upstream_base.empty()) return false;

    const std::string & upstream = config_.pflash_upstream_base;
    const std::string & upstream_key = config_.pflash_upstream_key;
    const std::string & upstream_model = config_.pflash_upstream_model.empty()
        ? req.model : config_.pflash_upstream_model;

    if (prepared.compressed || req.context_pruned) {
        // The compressed or context-pruned prompt keeps the template's generation
        // prompt (the assistant header, in the model's own format): send it as it is.
        const std::string prompt_text = prepared.compressed
            ? tokenizer_.decode(prepared.tokens)
            : req.rendered_prompt;

        json body;
        body["model"] = upstream_model;
        body["prompt"] = prompt_text;
        body["stream"] = req.stream;
        const int effective_max_output =
            prepared.max_output > 0 ? prepared.max_output : req.max_output;
        if (effective_max_output > 0) {
            body["max_tokens"] = effective_max_output;
        } else if (req.raw_body.contains("max_tokens")) {
            body["max_tokens"] = req.raw_body["max_tokens"];
        }
        for (const char * key : {
                 "temperature", "top_p", "top_k", "min_p",
                 "frequency_penalty", "presence_penalty", "stop", "seed"}) {
            if (req.raw_body.contains(key)) body[key] = req.raw_body[key];
        }

        std::fprintf(stderr,
            "[pflash-proxy] compressed forward → %s/completions  "
            "prompt=%zu tokens  model=%s\n",
            upstream.c_str(), prepared.tokens.size(), upstream_model.c_str());
        curl_forward(
            upstream + "/completions", upstream_key, body,
            req.stream, /*rewrite_to_chat=*/true,
            req.response_id, upstream_model,
            [this, job](const void * data, size_t size) {
                return send_job_bytes(job, data, size);
            },
            [this, job]() { stop_job_stream(job); release_serial_slot(job); },
            [job]() {
                return job->client_disconnected.load(std::memory_order_acquire);
            });
    } else {
        const int effective_max_output =
            prepared.max_output > 0 ? prepared.max_output : req.max_output;
        const json body = http_detail::pflash_passthrough_body(
            config_, req, upstream_model, effective_max_output);

        std::fprintf(stderr,
            "[pflash-proxy] passthrough → %s/chat/completions  model=%s\n",
            upstream.c_str(), upstream_model.c_str());
        curl_forward(
            upstream + "/chat/completions", upstream_key, body,
            req.stream, /*rewrite_to_chat=*/false,
            req.response_id, upstream_model,
            [this, job](const void * data, size_t size) {
                return send_job_bytes(job, data, size);
            },
            [this, job]() { stop_job_stream(job); release_serial_slot(job); },
            [job]() {
                return job->client_disconnected.load(std::memory_order_acquire);
            });
    }
    return true;
#else
    (void) job;
    (void) req;
    (void) prepared;
    return false;
#endif
}

// Cache lookup and snapshot preparation form one lifecycle; confirmation is
// deferred until generation proves that the snapshot contains useful output.
KvLease HttpServer::prepare_generation_cache(
        const ParsedRequest & req, PreparedPrompt & prepared,
        GenerateRequest & generate_request) {
    request_session_slots_.clear();
    // An image prompt is keyed by its image-aware ids (RAM only): the
    // backend still serves prepared.tokens.
    std::vector<int32_t> image_key;
    if (req.images) {
        image_key = req.images->cache_key(prepared.tokens);
        if (image_key.empty()) return {};
    }
    auto & effective_prompt = req.images ? image_key : prepared.tokens;
    const auto & client_key = req.images ? image_key : req.prompt_tokens;
    // Tool-heavy requests capture inline even on a miss.
    const bool prefer_inline_snap = !req.tools.empty();
    const auto boundaries = find_all_boundaries(
        effective_prompt, prefix_cache_.chat_markers());
    // A request with tools or a long enough prefix before its first user
    // turn captures that head first (shared_prefixes_). Image prompts take
    // no part in the shared-prefix ring or its token rewrite.
    const bool prefer_tools_boundary = !req.images &&
        shared_prefixes_.prefers_head(boundaries, prefer_inline_snap);
    int forced_cut = req.pin_end_token;
    if (forced_cut <= 0) forced_cut = prepared.snapshot_cut;

    // The shared-prefix cut runs *before* lookup and never mutates tokens.
    // The token-level DiffPin rewrite (prefix|suffix|middle float) is opt-in
    // via LUCE_PPP_REARRANGE=1; unconstrained middle peels can scramble
    // tool-schema JSON and yield empty post-tool completions.
    bool ppp_rewrote = false;
    bool learned_cut = false;
    if (prefer_tools_boundary) {
        if (config_.ppp_rearrange) {
            auto rewrite = PinFriendlyPrompt::diff_make_pin_friendly(
                effective_prompt, boundaries, shared_prefixes_.ring(),
                prefix_cache_.chat_markers(),
                shared_prefixes_.ring_size(), shared_prefixes_.min_tokens(),
                config_.ppp_max_ephemeral_tokens);
            if (rewrite.rewritten) {
                effective_prompt = std::move(rewrite.tokens);
                generate_request.prompt = effective_prompt;
                ppp_rewrote = true;
                std::fprintf(stderr,
                    "[ppp] diff-rewrite prefix=%d suffix=%d middle=%d "
                    "pin_end=%d prompt=%zu\n",
                    rewrite.prefix_len, rewrite.suffix_len, rewrite.middle_len,
                    rewrite.pin_end, effective_prompt.size());
            }
            if (forced_cut <= 0) forced_cut = rewrite.pin_end;
            if (forced_cut > 0 && !rewrite.rewritten) {
                std::fprintf(stderr,
                    "[ppp] pin_end=%d (no rewrite; prompt=%zu)\n",
                    forced_cut, effective_prompt.size());
            }
        } else if (forced_cut <= 0) {
            forced_cut = shared_prefixes_.cut(effective_prompt, boundaries);
            learned_cut = forced_cut > 0;
            if (forced_cut > 0) {
                std::fprintf(stderr, "[shared-prefix] cut=%d prompt=%zu\n",
                             forced_cut, effective_prompt.size());
            }
        }
        const auto & remember_ids = ppp_tool_prefix_source(
            prepared.compressed, req.prompt_tokens, effective_prompt);
        kv_cache_.remember_prefix(
            remember_ids, &remember_ids == &effective_prompt
                ? boundaries
                : find_all_boundaries(remember_ids, prefix_cache_.chat_markers()));
    }

    // A compressed prompt is not raw history: only a Full-scope policy keeps its disk entry.
    DiskPrefixCachePolicy disk_policy = req.disk_cache_policy;
    if ((prepared.compressed && disk_policy.mode != DiskPrefixCacheMode::Full) || req.images) {
        disk_policy.mode = DiskPrefixCacheMode::Off;
    }

    KvMatchQuery match;
    match.prompt = &effective_prompt;
    match.client_prompt = &client_key;
    // A compressed prompt is keyed by the tokens it serves: the same messages can be served differently (a reset,
    // a new required span), and an entry keyed by the client's tokens would restore another view's KV.
    match.key_by_served = ppp_rewrote || prepared.compressed || req.images;
    match.disk_policy = disk_policy;
    match.compressed = prepared.compressed;
    match.unified_view = prepared.unified_view;
    match.forced_cut = forced_cut;
    match.client = &req.client;
    KvLease cache = kv_cache_.match(match);

    KvAdmitQuery admit;
    admit.capture_inline = prefer_inline_snap;
    admit.prefer_head = prefer_tools_boundary;
    admit.forced_cut = forced_cut;
    admit.learned_cut = learned_cut;
    admit.keep_checkpoints = !req.tool_checks_note;
    admit.agent_step = !req.tool_checks_pass && req.ends_with_tool_result;
    admit.background = req.background;
    kv_cache_.admit(cache, effective_prompt, client_key, admit, generate_request);

    if (cache.using_restore && disk_cache_digest_enabled()) {
        checkpoints_.flush_deferred();
        int n_tensors = 0;
        uint64_t n_bytes = 0;
        const uint64_t digest = snapshot_state_digest(
            checkpoints_.ref(cache.restore), &n_tensors, &n_bytes);
        std::fprintf(stderr,
            "[disk-cache] digest %s source=%s pos=%d tensors=%d bytes=%llu "
            "xxh64=%016llx\n",
            req.response_id.c_str(), cache.disk_hit ? "ssd" : "ram",
            cache.prefix_len, n_tensors, (unsigned long long)n_bytes,
            (unsigned long long)digest);
    }
    std::fprintf(stderr,
        "[server] chat CACHE %s restore=%s slot=%d prefix_len=%d "
        "effective_prompt=%zu pflash=%s disk_policy=%s disk_hit=%s "
        "snap_slot=%d snap_pos=%d full_snap_slot=%d full_snap_pos=%d\n",
        req.response_id.c_str(),
        cache.using_restore ? "true" : "false",
        cache.restore.cache_slot(), cache.prefix_len, effective_prompt.size(),
        prepared.compressed ? "true" : "false",
        disk_prefix_cache_policy_name(cache.disk_policy).c_str(),
        cache.disk_hit ? "true" : "false",
        cache.snap.cache_slot(), cache.snap_cut,
        cache.full_snap.cache_slot(), cache.full_snap_pos);

    if (!prefix_cache_.disabled() || !disk_cache_.disabled()) {
        generate_request.restore_points = kv_cache_.restore_points(
            effective_prompt,
            {forced_cut, cache.scoped_cut,
             cache.snap_prepared ? cache.snap_cut : 0});
    }

    status_.set_flags(
        cache.using_restore, prepared.compressed,
        !config_.draft_path.empty());
    status_.set_prefill_tokens((int)effective_prompt.size() -
                               (cache.using_restore ? cache.prefix_len : 0));
    broadcast_status();
    return cache;
}

void HttpServer::finalize_generation_cache(
        const ParsedRequest & req, const PreparedPrompt & prepared,
        KvLease & cache, const GenerateResult & result,
        int completion_tokens, bool visible_output_seen,
        bool client_disconnected) {
    std::vector<int32_t> image_key;
    if (req.images) {
        image_key = req.images->cache_key(prepared.tokens);
        if (image_key.empty()) return;
    }
    const bool generation_produced_output = result.ok() &&
        completion_tokens > 0 && visible_output_seen && !client_disconnected;
    // A compressed prompt gets no disk key, except one served from a
    // unified view (kept on disk too); an image prompt gets none.
    const Checkpoint keyed = kv_cache_.release(
        cache, req.images ? image_key : prepared.tokens,
        req.images ? image_key : req.prompt_tokens, generation_produced_output,
        !req.images && (!prepared.compressed || prepared.unified_view));
    note_session_slot(keyed.cache_slot());
}

void HttpServer::note_session_slot(int slot) {
    if (slot >= 0) request_session_slots_.push_back(slot);
}

std::string HttpServer::session_replay_blob(const ParsedRequest & req,
                                           const SseEmitter * emitter) {
    json entries = json::array();
    if (tool_memory_.disabled()) return std::string();
    const auto messages =
        normalize_chat_messages(req.messages, req.format, tool_memory_, true, text_part_separator());
    for (const auto & m : messages) {
        if (!m.tool_calls_replayed || m.content.empty()) continue;
        json ids = json::array();
        for (const auto & call : m.tool_calls) ids.push_back(call.id);
        entries.push_back({{"ids", ids}, {"raw", m.content}});
    }
    // This response's own calls, remembered by remember_agent_turn().
    std::vector<std::string> ids;
    if (emitter) {
        for (const auto & call : emitter->tool_calls()) ids.push_back(call.id);
    }
    if (!ids.empty()) {
        const std::string raw = tool_memory_.lookup(ids);
        if (!raw.empty()) entries.push_back({{"ids", ids}, {"raw", raw}});
    }
    if (entries.empty()) return std::string();
    return wire_json(json{{"tool_memory", entries}});  // the text is as generated
}

void HttpServer::restore_replay_blobs() {
    size_t restored = 0;
    disk_cache_.for_each_aux([&](const std::string & blob) {
        const json doc = json::parse(blob, nullptr, /*allow_exceptions=*/false);
        if (!doc.is_object() || !doc.contains("tool_memory") ||
            !doc["tool_memory"].is_array()) {
            return;
        }
        for (const auto & entry : doc["tool_memory"]) {
            if (!entry.is_object() || !entry.contains("ids") ||
                !entry["ids"].is_array() || !entry.contains("raw") ||
                !entry["raw"].is_string()) {
                continue;
            }
            std::vector<std::string> ids;
            for (const auto & id : entry["ids"]) {
                if (id.is_string()) ids.push_back(id.get<std::string>());
            }
            tool_memory_.remember(ids, entry["raw"].get<std::string>());
            ++restored;
        }
    });
    if (restored > 0) {
        std::fprintf(stderr,
            "[disk-cache] restored %zu tool-call replay entries\n", restored);
    }
}

void HttpServer::record_session_aux(const ParsedRequest & req,
                                    const SseEmitter & emitter) {
    std::vector<int> slots;
    slots.swap(request_session_slots_);
    if (disk_cache_.disabled()) return;
    std::string blob;
    bool computed = false;
    for (const int slot : slots) {
        if (!prefix_cache_.has_disk_key(slot)) continue;
        if (!computed) {
            blob = session_replay_blob(req, &emitter);
            computed = true;
        }
        prefix_cache_.set_aux(slot, blob);
    }
}

size_t HttpServer::shared_prefix_ram_cap(size_t full_bytes) const {
    const size_t budget = prefix_cache_.stats().max_resident_bytes;
    if (full_bytes == 0) return budget;
    if (budget == 0) return full_bytes;
    return budget > 2 * full_bytes ? std::min(full_bytes, budget - 2 * full_bytes) : 0;
}

json HttpServer::shared_prefixes_json() const {
    json out = json::array();
    if (!shared_prefix_pins_) return out;
    for (const auto & pin : shared_prefix_pins_->list()) {
        json files = json::array();
        for (const auto & file : pin.files) {
            files.push_back({{"layout", file.layout}, {"tokens", file.disk_tokens},
                             {"path", file.path}, {"bytes", file.bytes},
                             {"last_hit", file.last_hit}});
        }
        out.push_back({{"id", pin.id}, {"object", "shared_prefix"},
                       {"tokens", pin.tokens.size()}, {"source", pin.source},
                       {"client", pin.client}, {"bytes", pin.bytes()},
                       {"hits", pin.hits}, {"created", pin.created},
                       {"last_hit", pin.last_hit}, {"files", std::move(files)}});
    }
    return out;
}

void HttpServer::flush_sessions_to_disk(const char * reason) {
    if (disk_cache_.disabled()) return;
    // One time limit covers the views and the snapshots.
    const auto t0 = std::chrono::steady_clock::now();
    const double limit = config_.disk_cache_shutdown_flush_s;
    // The views of shortened conversations first: they are small, and a shortened conversation's KV state is only
    // reused through its view.
    if (pflash_unified_disk_views_.enabled()) {
        size_t views = 0;
        for (const auto & view : pflash_unified_views_.all()) views += pflash_unified_disk_views_.save(view) ? 1 : 0;
        std::fprintf(stderr, "[pflash-unified] %s flush: %zu views written\n", reason, views);
    }
    kv_cache_.flush(reason, limit, t0);
}

void HttpServer::publish_memory_report() {
    const ModelBackend::MemoryReport report = backend_.memory_report();
    json cache = nullptr;
    if (report.available) {
        cache = {
            {"location", report.cache.host ? "host" : "device"},
            {"capacity_tokens", report.cache.capacity_tokens},
            {"live_tokens", report.cache.live_tokens >= 0
                ? json(report.cache.live_tokens) : json(nullptr)},
            {"kv_bytes", report.cache.kv_bytes},
            {"recurrent_bytes", report.cache.recurrent_bytes},
            {"draft_feature_bytes", report.cache.draft_feature_bytes},
            {"other_bytes", report.cache.other_bytes},
            {"host_state_bytes", report.cache.host_state_bytes},
        };
        if (!report.cache.slots.empty()) {
            json cache_slots = json::array();
            for (const auto & ls : report.cache.slots) {
                cache_slots.push_back({
                    {"slot", ls.slot},
                    {"busy", ls.busy},
                    {"tokens", ls.tokens},
                    {"capacity_tokens", ls.capacity_tokens},
                });
            }
            cache["slots"] = std::move(cache_slots);
        }
    }
    // Slot ranges: inline prefix entries, then the exact-prompt cache, and
    // the last backend slot stages disk-cache hits.
    const int prefix_slots = prefix_cache_.stats().capacity;
    json slots = json::array();
    uint64_t host_bytes = 0, device_bytes = 0;
    for (const auto & snap : report.snapshots) {
        const char * kind = checkpoint_of(snap.slot) == checkpoints_.staging() ? "disk_staging"
            : snap.slot >= prefix_slots ? "prefill_cache"
            : prefix_cache_.agent_turn(snap.slot) ? "agent_turn"
            : "prefix";
        const bool is_prefix_slot = (snap.slot >= 0 && snap.slot < prefix_slots);
        // Host-side copies are system RAM wherever the buffer lives.
        (snap.host ? host_bytes : device_bytes) += snap.bytes;
        host_bytes += snap.host_copy_bytes;
        json entry = {{"slot", snap.slot}, {"kind", kind},
                      {"tokens", snap.tokens},
                      {"bytes", snap.bytes + snap.host_copy_bytes},
                      {"location", snap.host ? "host" : "device"},
                      {"state_only", is_prefix_slot ? prefix_cache_.state_only(snap.slot) : false},
                      {"pinned", is_prefix_slot ? prefix_cache_.pinned(snap.slot) : false}};
        if (snap.live_slot >= 0) {
            entry["live_slot"] = snap.live_slot;
        }
        slots.push_back(std::move(entry));
    }
    json out = {
        {"cache", std::move(cache)},
        {"snapshots", {
            {"count", report.snapshots.size()},
            {"host_bytes", host_bytes},
            {"device_bytes", device_bytes},
            {"slots", std::move(slots)},
        }},
    };
    {
        std::lock_guard<std::mutex> lock(memory_report_mu_);
        memory_report_ = std::move(out);
        ++memory_report_requests_;
    }
    refresh_residency_bytes();
}

// Resident and peak resident set of this process, read now.
static json process_memory_json() {
    json out = {{"rss_bytes", nullptr}, {"peak_rss_bytes", nullptr}};
#if defined(__linux__)
    std::ifstream status("/proc/self/status");
    std::string key;
    uint64_t kib = 0;
    std::string unit;
    std::string line;
    while (std::getline(status, line)) {
        std::istringstream fields(line);
        if (!(fields >> key >> kib >> unit) || unit != "kB") continue;
        if (key == "VmRSS:") out["rss_bytes"] = kib * 1024;
        if (key == "VmHWM:") out["peak_rss_bytes"] = kib * 1024;
    }
#endif
    return out;
}

json HttpServer::memory_json() const {
    json out;
    {
        std::lock_guard<std::mutex> lock(memory_report_mu_);
        // Before the first report, the same shape with nothing counted.
        out = memory_report_.is_null()
            ? json{{"cache", nullptr},
                   {"snapshots", {{"count", 0}, {"host_bytes", 0},
                                  {"device_bytes", 0},
                                  {"slots", json::array()}}}}
            : memory_report_;
        // Reports are taken at startup and after each request.
        out["reports_published"] = memory_report_requests_;
    }
    out["process"] = process_memory_json();
    const auto disk = kv_cache_.disk_enabled_for_serving()
        ? disk_cache_.memory_summary(32)
        : DiskPrefixCache::DiskMemorySummary{};
    if (!disk.enabled) {
        out["disk"] = nullptr;
    } else {
        json entries = json::array();
        for (const auto & e : disk.entries) {
            entries.push_back({
                {"tokens", e.tokens},
                {"bytes", e.bytes},
                {"last_used_s", e.last_used_s},
            });
        }
        json disk_json = {
            {"bytes", disk.bytes},
            {"budget_bytes", disk.budget_bytes},
            {"count", disk.count},
            {"entries", std::move(entries)},
        };
        const std::string layout_hex = disk_cache_.layout_name();
        if (!layout_hex.empty()) {
            disk_json["layout"] = layout_hex;
        }
        out["disk"] = std::move(disk_json);
    }
    return out;
}

json HttpServer::cache_entries_json() const {
    const bool has_engine = has_batch_engine_.load(std::memory_order_acquire);
    const bool released = residency_released_.load(std::memory_order_acquire);
    const bool can_clear_gpu = has_engine && !released;
    const bool single_seq_busy = !has_engine && load_.to_json().value("slots_busy", 0) > 0;

    json gpu_slots = json::array();
    json ram_snapshots = json::array();
    {
        std::lock_guard<std::mutex> lock(memory_report_mu_);
        if (memory_report_.is_object()) {
            const auto cache_it = memory_report_.find("cache");
            if (cache_it != memory_report_.end() && cache_it->is_object()) {
                const auto slots_it = cache_it->find("slots");
                if (slots_it != cache_it->end() && slots_it->is_array() && !slots_it->empty()) {
                    for (const auto & slot : *slots_it) {
                        if (!slot.is_object()) continue;
                        json entry = slot;
                        entry["freeable"] = can_clear_gpu && !entry.value("busy", false);
                        gpu_slots.push_back(std::move(entry));
                    }
                } else if (cache_it->contains("capacity_tokens") &&
                           (*cache_it)["capacity_tokens"].is_number()) {
                    const json live_tokens = cache_it->value("live_tokens", json(nullptr));
                    gpu_slots.push_back({
                        {"slot", 0},
                        {"busy", single_seq_busy},
                        {"freeable", false},
                        {"tokens", live_tokens.is_null() ? json(0) : live_tokens},
                        {"capacity_tokens", (*cache_it)["capacity_tokens"]},
                        {"location", cache_it->value("location", "device")},
                    });
                }
            }
            const auto snaps_it = memory_report_.find("snapshots");
            if (snaps_it != memory_report_.end() && snaps_it->is_object()) {
                const auto slots_it = snaps_it->find("slots");
                if (slots_it != snaps_it->end() && slots_it->is_array()) {
                    for (const auto & snap : *slots_it) {
                        if (!snap.is_object()) continue;
                        if (snap.value("kind", "") == "disk_staging") continue;
                        if (snap.value("live_slot", -1) >= 0 &&
                            snap.value("location", "") == "device") {
                            continue;
                        }
                        ram_snapshots.push_back(snap);
                    }
                }
            }
        }
    }

    json disk_entries = json::array();
    if (!disk_cache_.disabled()) {
        for (const auto & e : disk_cache_.list_entries()) {
            disk_entries.push_back({
                {"rel_path", e.rel_path},
                {"layout_id", e.layout_id},
                {"token_count", e.token_count},
                {"cur_pos", e.cur_pos},
                {"bytes", e.bytes},
                {"created_at", e.created_at},
                {"last_used", e.last_used},
                {"pinned", e.pinned},
                {"active_layout", e.active_layout},
            });
        }
    }

    return {
        {"model", config_.model_name},
        {"can_clear_gpu", can_clear_gpu},
        {"gpu_slots", std::move(gpu_slots)},
        {"ram_snapshots", std::move(ram_snapshots)},
        {"disk_enabled", kv_cache_.disk_enabled_for_serving()},
        {"disk_dir", disk_cache_.cache_dir()},
        {"disk_layout", disk_cache_.layout_name()},
        {"disk_budget_bytes", disk_cache_.budget_bytes()},
        {"disk_ttl_hours", config_.disk_cache_ttl_hours},
        {"disk_entries", std::move(disk_entries)},
    };
}

void HttpServer::handle_cache_clear_request(SocketHandle fd, const std::string & body) {
    const json parsed = json::parse(
        body.empty() ? std::string("{}") : body, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        send_error(fd, 400, "expected a JSON object");
        return;
    }

    HttpServer * target = this;
    if (parsed.contains("model")) {
        if (!parsed["model"].is_string()) {
            send_error(fd, 400, "\"model\" must be a string");
            return;
        }
        const std::string model_name = parsed["model"].get<std::string>();
        if (!model_name.empty() && model_name != config_.model_name) {
            target = nullptr;
            for (const auto & routed : models_) {
                if (routed.server->config_.model_name == model_name) {
                    target = routed.server;
                    break;
                }
            }
            if (!target) {
                send_error(fd, 404, "model not found: " + model_name);
                return;
            }
        }
    }

    static constexpr size_t kMaxSlotSelectors = 256;
    static constexpr size_t kMaxDiskPathSelectors = 512;
    auto read_int_array = [&](const char * key, std::vector<int> & out) -> bool {
        if (!parsed.contains(key)) return true;
        const auto & arr = parsed[key];
        if (!arr.is_array()) {
            send_error(fd, 400, std::string("\"") + key + "\" must be an array of integers");
            return false;
        }
        if (arr.size() > kMaxSlotSelectors) {
            send_error(fd, 400, std::string("\"") + key + "\" exceeds maximum of " +
                                std::to_string(kMaxSlotSelectors) + " entries");
            return false;
        }
        std::unordered_set<int> seen;
        seen.reserve(arr.size());
        for (const auto & el : arr) {
            if (!el.is_number_integer()) {
                send_error(fd, 400, std::string("\"") + key + "\" must contain only integers");
                return false;
            }
            int val = 0;
            if (el.is_number_unsigned()) {
                const uint64_t u = el.get<uint64_t>();
                if (u > (uint64_t) std::numeric_limits<int>::max()) {
                    send_error(fd, 400, std::string("\"") + key + "\" values must be in range [0, " +
                                        std::to_string(std::numeric_limits<int>::max()) + "]");
                    return false;
                }
                val = (int) u;
            } else {
                const int64_t s = el.get<int64_t>();
                if (s < 0 || s > (int64_t) std::numeric_limits<int>::max()) {
                    send_error(fd, 400, std::string("\"") + key + "\" values must be in range [0, " +
                                        std::to_string(std::numeric_limits<int>::max()) + "]");
                    return false;
                }
                val = (int) s;
            }
            if (seen.insert(val).second) {
                out.push_back(val);
            }
        }
        return true;
    };
    auto read_string_array = [&](const char * key, std::vector<std::string> & out) -> bool {
        if (!parsed.contains(key)) return true;
        const auto & arr = parsed[key];
        if (!arr.is_array()) {
            send_error(fd, 400, std::string("\"") + key + "\" must be an array of strings");
            return false;
        }
        if (arr.size() > kMaxDiskPathSelectors) {
            send_error(fd, 400, std::string("\"") + key + "\" exceeds maximum of " +
                                std::to_string(kMaxDiskPathSelectors) + " entries");
            return false;
        }
        std::unordered_set<std::string> seen;
        seen.reserve(arr.size());
        for (const auto & el : arr) {
            if (!el.is_string()) {
                send_error(fd, 400, std::string("\"") + key + "\" must contain only strings");
                return false;
            }
            std::string s = el.get<std::string>();
            if (seen.insert(s).second) {
                out.push_back(std::move(s));
            }
        }
        return true;
    };
    auto read_bool = [&](const char * key, bool & out) -> bool {
        if (!parsed.contains(key)) return true;
        if (!parsed[key].is_boolean()) {
            send_error(fd, 400, std::string("\"") + key + "\" must be a boolean");
            return false;
        }
        out = parsed[key].get<bool>();
        return true;
    };

    CacheClearRequest clear_req;
    std::vector<std::string> disk_paths;
    bool clear_disk = false;
    std::string clear_disk_layout;
    if (!read_int_array("gpu_slots", clear_req.gpu_slots) ||
        !read_int_array("ram_slots", clear_req.ram_slots) ||
        !read_string_array("disk_paths", disk_paths) ||
        !read_bool("clear_idle_gpu", clear_req.clear_idle_gpu) ||
        !read_bool("clear_ram", clear_req.clear_ram) ||
        !read_bool("clear_disk", clear_disk) ||
        !read_bool("include_pinned", clear_req.include_pinned)) {
        return;
    }
    if (parsed.contains("clear_disk_layout")) {
        if (!parsed["clear_disk_layout"].is_string()) {
            send_error(fd, 400, "\"clear_disk_layout\" must be a string");
            return;
        }
        clear_disk_layout = parsed["clear_disk_layout"].get<std::string>();
        if (clear_disk_layout.size() != 32) {
            send_error(fd, 400, "\"clear_disk_layout\" must be exactly 32 hex characters");
            return;
        }
        for (char & c : clear_disk_layout) {
            const unsigned char uc = (unsigned char) c;
            if (!std::isxdigit(uc)) {
                send_error(fd, 400, "\"clear_disk_layout\" must be exactly 32 hex characters");
                return;
            }
            c = (char) std::tolower(uc);
        }
    }

    const bool want_runtime =
        clear_req.clear_idle_gpu || clear_req.clear_ram ||
        !clear_req.gpu_slots.empty() || !clear_req.ram_slots.empty();
    const bool want_disk =
        clear_disk || !clear_disk_layout.empty() || !disk_paths.empty();

    CacheClearResult runtime_res;
    if (want_runtime && !target->run_cache_clear_op(clear_req, runtime_res)) {
        if (target->stopping_.load()) {
            send_error(fd, 503, "server stopping");
        } else {
            send_error(fd, 409, "cache clear timed out while model was busy");
        }
        return;
    }

    uint64_t disk_deleted = 0;
    uint64_t disk_freed_bytes = 0;
    uint64_t disk_skipped = 0;
    bool disk_ok = true;
    std::vector<std::string> all_deleted_paths;
    if (want_disk && !target->disk_cache_.disabled()) {
        const bool clear_all_layouts = clear_disk && clear_disk_layout.empty();
        if (!disk_paths.empty() && !clear_all_layouts) {
            std::vector<std::string> uncovered_paths;
            if (clear_disk_layout.empty()) {
                uncovered_paths = std::move(disk_paths);
            } else {
                const std::string layout_prefix = clear_disk_layout + "/";
                uncovered_paths.reserve(disk_paths.size());
                for (std::string & p : disk_paths) {
                    if (p.rfind(layout_prefix, 0) == 0) continue;
                    uncovered_paths.push_back(std::move(p));
                }
            }
            if (!uncovered_paths.empty()) {
                const DiskDeleteResult dr =
                    target->disk_cache_.delete_entries(uncovered_paths, clear_req.include_pinned);
                disk_deleted += dr.deleted;
                disk_freed_bytes += dr.freed_bytes;
                disk_skipped += dr.skipped;
                if (!dr.ok) disk_ok = false;
                all_deleted_paths.insert(all_deleted_paths.end(),
                                         dr.deleted_paths.begin(), dr.deleted_paths.end());
            }
        }
        if (clear_disk || !clear_disk_layout.empty()) {
            const DiskDeleteResult dr =
                target->disk_cache_.clear_disk(clear_disk_layout, clear_req.include_pinned);
            disk_deleted += dr.deleted;
            disk_freed_bytes += dr.freed_bytes;
            disk_skipped += dr.skipped;
            if (!dr.ok) disk_ok = false;
            all_deleted_paths.insert(all_deleted_paths.end(),
                                     dr.deleted_paths.begin(), dr.deleted_paths.end());
        }
    }

    if (!all_deleted_paths.empty()) {
        // Reconcile pins.json immediately on the HTTP thread across all
        // routed models sharing a catalog so updates are never lost on a
        // serving-thread timeout.
        const std::unordered_set<std::string> del_set(
            all_deleted_paths.begin(), all_deleted_paths.end());
        std::unordered_set<PrefixPins *> seen_pins;
        auto prune_server_pins = [&](HttpServer * srv) {
            if (!srv || !srv->shared_prefix_pins_) return;
            if (seen_pins.insert(srv->shared_prefix_pins_.get()).second) {
                srv->shared_prefix_pins_->prune_files(del_set);
            }
        };
        prune_server_pins(this);
        prune_server_pins(target);
        for (const auto & routed : models_) {
            prune_server_pins(routed.server);
        }

        const std::string target_dir = target->disk_cache_.cache_dir();
        std::unordered_set<HttpServer *> seen_servers;
        auto queue_reconcile = [&](HttpServer * srv) {
            if (!srv || !seen_servers.insert(srv).second) return;
            if (srv != target &&
                (target_dir.empty() || srv->disk_cache_.cache_dir() != target_dir)) {
                return;
            }
            CacheClearRequest reconcile_req;
            reconcile_req.deleted_disk_paths = all_deleted_paths;
            CacheClearResult reconcile_res;
            if (!srv->run_cache_clear_op(reconcile_req, reconcile_res)) {
                std::fprintf(stderr,
                    "[server] failed to reconcile %zu deleted disk cache path(s) on serving thread for %s\n",
                    reconcile_req.deleted_disk_paths.size(),
                    srv->config_.model_name.c_str());
            }
        };
        queue_reconcile(target);
        for (const auto & routed : models_) {
            queue_reconcile(routed.server);
        }
    }

    json out = {
        {"ok", disk_ok},
        {"model", target->config_.model_name},
        {"gpu_cleared", std::move(runtime_res.gpu_cleared)},
        {"gpu_skipped_busy", std::move(runtime_res.gpu_skipped_busy)},
        {"ram_freed", std::move(runtime_res.ram_freed)},
        {"ram_skipped", std::move(runtime_res.ram_skipped)},
        {"ram_freed_bytes", runtime_res.ram_freed_bytes},
        {"disk_deleted", disk_deleted},
        {"disk_freed_bytes", disk_freed_bytes},
        {"disk_skipped", disk_skipped},
    };
    if (!disk_ok) {
        out["error"] = "disk cache operation failed (index lock unavailable)";
    }
    send_response(fd, disk_ok ? 200 : 503, "application/json", wire_json(out) + "\n");
}

bool HttpServer::think_tags_are_tokens() const {
    return http_detail::thinking_tags_are_tokens(
        config_, tokenizer_, chat_codec_ ? chat_codec_->id() : std::string());
}

bool HttpServer::save_generated_turn(
        const std::vector<int32_t> & prompt,
        const std::vector<int32_t> & generated,
        const std::vector<int32_t> & canonical,
        const KvLease & cache,
        bool background) {
    // The live state after generation holds the prompt and the generated
    // tokens (the last one sampled may not be decoded yet). It is reusable
    // up to where those tokens stop matching the turn the next request
    // renders, which is all of it when tool memory replays the text exactly.
    const int prompt_len = (int) prompt.size();
    if (canonical.size() <= prompt.size() ||
        !std::equal(prompt.begin(), prompt.end(), canonical.begin())) {
        return false;
    }
    int matched = prompt_len;
    const int limit = (std::min)(
        (int) canonical.size(), prompt_len + (int) generated.size());
    while (matched < limit &&
           generated[(size_t) (matched - prompt_len)] == canonical[(size_t) matched]) {
        ++matched;
    }
    if (matched <= prompt_len) return false;

    // Keep this request's own checkpoints: they are the fallback when the
    // next request diverges inside the generated turn. A live restore
    // consumes its source, which leaves nothing to keep in that slot.
    const int keep_slot = cache.snap_prepared ? cache.snap.cache_slot()
        : cache.using_restore && !cache.disk_hit &&
          checkpoints_.used(cache.restore) ? cache.restore.cache_slot() : -1;
    auto reservation = prefix_cache_.reserve_inline_snap(
        canonical, prompt_len, false, matched, keep_slot,
        [this](int target_cut) {
            return checkpoints_.estimate_bytes(target_cut);
        },
        /*reachable_from=*/0, /*restore_point_spacing=*/0,
        /*forced_cut_learned=*/false, /*restore_kv_slot=*/-1,
        /*boundaries=*/nullptr, /*credit_superseded=*/true, background);
    if (!reservation.active() || reservation.target_cut() != matched) {
        const auto stats = prefix_cache_.stats();
        std::fprintf(stderr,
            "[agent-turn-cache] generated turn not saved: prefix=%d "
            "reserved_cut=%d keep_slot=%d entries=%d cap=%d\n",
            matched, reservation.target_cut(), keep_slot, stats.in_use,
            stats.capacity);
        return false;
    }
    const int slot = kv_cache_.clear_for_capture(reservation).cache_slot();
    // The next request usually continues this state, so the backend may
    // keep it live instead of copying it out.
    const bool saved = checkpoints_.save_deferred(checkpoint_of(slot));
    const int saved_pos = saved ? checkpoints_.position(checkpoint_of(slot)) : 0;
    if (saved_pos <= prompt_len || saved_pos > matched) {
        std::fprintf(stderr,
            "[agent-turn-cache] generated turn not saved: snapshot slot=%d "
            "saved=%d pos=%d outside (prompt=%d, prefix=%d]\n",
            slot, saved ? 1 : 0, saved_pos, prompt_len, matched);
        checkpoints_.free(checkpoint_of(slot));
        reservation.abort();
        return false;
    }
    kv_cache_.commit_capture(reservation, canonical, saved_pos,
                             /*key_at_saved=*/true, /*prune=*/false);
    if (cache.disk_policy.mode == DiskPrefixCacheMode::Full) {
        prefix_cache_.set_disk_key(slot, saved_pos);
        note_session_slot(slot);
    }
    prefix_cache_.mark_agent_turn(slot);
    std::fprintf(stderr,
        "[agent-turn-cache] saved generated turn slot=%d prefix=%d "
        "(prompt=%d generated=%zu)\n",
        slot, saved_pos, prompt_len, generated.size());
    return true;
}

std::vector<ChatMessage> HttpServer::remember_tool_turn(
        const ParsedRequest & req, const std::vector<int32_t> & tokens,
        const SseEmitter & emitter) {
    // What the emitter remembers of an Anthropic turn has the thinking in
    // <think> tags. Gemma 4 has its own.
    const bool supported_format = req.format == ApiFormat::OPENAI_CHAT ||
        req.format == ApiFormat::RESPONSES ||
        (req.format == ApiFormat::ANTHROPIC && config_.arch == "gemma4");
    const bool tool_turn = !req.tools.empty() && !emitter.tool_calls().empty() &&
        !emitter.accumulated_raw().empty();
    // Arbitrary Jinja templates need structured calls to render their results;
    // raw-turn caching cannot preserve that contract. A chat codec keeps the
    // turn in turn memory instead (remember_codec_turn).
    if (chat_codec_ || !supported_format || !tool_turn || !config_.chat_template_src.empty()) {
        return {};
    }

    std::vector<ChatMessage> messages =
        normalize_chat_messages(req.messages, req.format, tool_memory_, true, text_part_separator());
    static constexpr const char * kSentinel =
        "__LUCE_AGENT_TURN_CONTENT_7A21D9__";
    messages.push_back({"assistant", kSentinel});

    std::string sentinel_rendered;
    std::string render_error;
    if (!render_messages_to_text(
            messages, req, /*add_generation_prompt=*/false,
            sentinel_rendered, render_error)) {
        std::fprintf(stderr, "[agent-turn-cache] render skipped: %s\n",
                     render_error.c_str());
        return {};
    }
    // Preserve template-injected generation text (for example Qwen's
    // <think> prefix) in tool memory so the next stateless request renders the
    // same token stream as the checkpointed generation.
    // The turn is the text of the generated tokens, not the emitter's text:
    // the emitter receives the think markers in their client form (`</think>`
    // arrives as "</think>\n"), which would add a token to the replayed turn.
    // The end-of-turn token is not part of it: the template closes the turn.
    std::vector<int32_t> generated = tokens;
    if (!generated.empty() && (generated.back() == tokenizer_.eos_id() ||
                               generated.back() == tokenizer_.eos_chat_id())) {
        generated.pop_back();
    }
    std::string assistant_content;
    if (!http_detail::canonical_assistant_content(
            req.rendered_prompt, sentinel_rendered, kSentinel,
            tokenizer_.decode(generated), assistant_content)) {
        return {};
    }
    messages.back().content = assistant_content;

    // Stateless tool APIs send structured calls back on the next request.
    // Retain the exact generated text so normalization recreates the same
    // assistant turn, even when no compatible KV checkpoint is available.
    std::vector<std::string> call_ids;
    for (const auto & call : emitter.tool_calls()) call_ids.push_back(call.id);
    tool_memory_.remember(call_ids, assistant_content);
    return messages;
}

bool HttpServer::remember_codec_turn(const ParsedRequest & req, const std::vector<int32_t> & generated,
                                     TurnMemory * memory, ChatMessage & message) {
    // Only a turn the model ended: a cut-off reply is not one a client sends back as it is.
    if (!chat_codec_ || generated.empty() ||
        (generated.back() != tokenizer_.eos_chat_id() && generated.back() != tokenizer_.eos_id())) {
        return false;
    }
    const std::vector<int32_t> reply(generated.begin(), generated.end() - 1);
    TurnMemory::Turn turn;
    try {
        if (!chat_codec_->generated_turn(req.rendered_prompt, req.prompt_tokens, reply, tokenizer_,
                                         req.tools, message, turn)) {
            return false;
        }
        for (const auto & call : message.tool_calls) (void) call.arguments.dump();
    } catch (const json::exception &) {
        // A call with an unfinished character has no JSON. The client got
        // U+FFFD in its place, so this is not the turn it sends back either.
        return false;
    }
    // The turn's key: the prompt it followed. Not with images, whose markers
    // stand in the key for any image, nor for a tool-checks note pass, whose
    // prompt the client never sends back.
    turn.context = req.prompt_context;
    if (memory && !req.images && !req.tool_checks_note && !turn.context.empty()) {
        memory->remember(message, std::move(turn));
    }
    return true;
}

void HttpServer::remember_codec_turn(const ParsedRequest & req, const std::vector<int32_t> & generated) {
    ChatMessage message;
    remember_codec_turn(req, generated, &turn_memory_, message);
}

void HttpServer::remember_agent_turn(
        const ParsedRequest & req, const PreparedPrompt & prepared,
        const KvLease & cache, const GenerateResult & result,
        const SseEmitter & emitter, int completion_tokens,
        bool visible_output_seen, bool client_disconnected,
        bool replay_cache) {
    // A stop may split a token. The generated IDs would replay text the
    // client never received, and a cancelled backend may not have kept it.
    if (emitter.stop_hit()) return;
    ChatMessage codec_turn;
    const bool codec_turn_read = chat_codec_ && result.ok() && !client_disconnected &&
        remember_codec_turn(req, result.tokens, replay_cache ? nullptr : &turn_memory_, codec_turn);
    if (!result.ok() || completion_tokens <= 0 || !visible_output_seen ||
        client_disconnected) {
        return;
    }

    std::vector<int32_t> canonical_tokens;
    std::string render_error;
    if (chat_codec_) {
        const bool supported_format = req.format == ApiFormat::OPENAI_CHAT ||
            req.format == ApiFormat::RESPONSES;
        const bool tool_turn = !req.tools.empty() && !emitter.tool_calls().empty() &&
            !emitter.accumulated_raw().empty();
        if (!supported_format || !tool_turn || !config_.chat_template_src.empty()) return;
        // The next request's turn is the generated one, from turn memory.
        if (!codec_turn_read) return;
        // A tool-checks note pass renders a conversation the client never
        // sends back; a context-pruned request rewrote prompt_tokens relative
        // to raw req.messages. Skip agent-turn replay for both.
        if (!replay_cache || req.images || req.tool_checks_note || req.context_pruned) return;
        if (prefix_cache_.disabled()) return;
        // Cache only stateless-equivalent prompts. Compression and token rewrites
        // need a separate replay contract.
        if (prepared.compressed || prepared.tokens != req.prompt_tokens) return;
        std::vector<ChatMessage> messages =
            normalize_chat_messages(req.messages, req.format, tool_memory_, false, text_part_separator());
        messages.push_back(std::move(codec_turn));
        std::string canonical_rendered;
        if (!render_messages_to_tokens(messages, req, /*add_generation_prompt=*/false,
                                       canonical_rendered, canonical_tokens, render_error)) {
            return;
        }
    } else {
        std::vector<ChatMessage> messages = remember_tool_turn(req, result.tokens, emitter);
        // The prefix cache keeps chat and Responses turns only.
        if (messages.empty() || req.format == ApiFormat::ANTHROPIC) return;

        // A tool-checks note pass renders a conversation the client never sends
        // back (its calls' text is remembered above); a context-pruned request
        // rewrote prompt_tokens relative to raw req.messages. Skip replay.
        if (!replay_cache || req.images || req.tool_checks_note || req.context_pruned) return;
        if (prefix_cache_.disabled()) return;
        // Cache only stateless-equivalent prompts. Compression and token rewrites
        // need a separate replay contract.
        if (prepared.compressed || prepared.tokens != req.prompt_tokens) return;

        auto & replayed_turn = messages.back();
        replayed_turn.tool_calls_replayed = true;
        replayed_turn.tool_calls.reserve(emitter.tool_calls().size());
        for (const auto & call : emitter.tool_calls()) {
            replayed_turn.tool_calls.push_back({call.id, call.name, {}});
        }

        std::string canonical_rendered;
        if (!render_messages_to_tokens(
                messages, req, /*add_generation_prompt=*/false,
                canonical_rendered, canonical_tokens, render_error)) {
            return;
        }
    }
    if (save_generated_turn(prepared.tokens, result.tokens, canonical_tokens,
                            cache, req.background)) {
        return;
    }
    if (!config_.agent_turn_cache || has_pending_jobs()) return;

    // Reuse the deepest checkpoint ordinary prefix caching already produced.
    // Matching at the checkpoint, instead of at the prompt end, tolerates the
    // BPE boundary change caused by appending the generated assistant turn.
    int source_slot = -1;
    int source_pos = 0;
    auto consider_source = [&](int slot) {
        if (slot < 0 || !checkpoints_.used(checkpoint_of(slot))) return;
        // A state-only backup is not a whole state to prefill from.
        if (checkpoints_.state_only(checkpoint_of(slot))) return;
        const int pos = checkpoints_.position(checkpoint_of(slot));
        if (pos <= source_pos ||
            !http_detail::canonical_turn_matches_checkpoint(
                prepared.tokens, canonical_tokens, pos)) {
            return;
        }
        source_slot = slot;
        source_pos = pos;
    };
    if (cache.using_restore) consider_source(cache.restore.cache_slot());
    if (cache.snap_prepared) consider_source(cache.snap.cache_slot());
    if (source_slot < 0) {
        std::fprintf(stderr,
            "[agent-turn-cache] no compatible prefix checkpoint; skipped\n");
        return;
    }

    const int canonical_end = (int) canonical_tokens.size();
    // Never start a replay that cannot fit in max_ctx: checkpoints_.prefill
    // restores source_slot before failing ContextOverflow, which would wipe
    // the live KVFlash pager backing the checkpoint just saved for this turn.
    if (config_.max_ctx > 0 && canonical_end > config_.max_ctx) return;
    // The replay saves at the end of its prefill, which every backend can do
    // whatever its snapshot granularity.
    auto reservation = prefix_cache_.reserve_inline_snap(
        canonical_tokens, source_pos, false, canonical_end, source_slot,
        [this](int target_cut) {
            return checkpoints_.estimate_bytes(target_cut);
        },
        /*reachable_from=*/0, /*restore_point_spacing=*/0,
        /*forced_cut_learned=*/false, /*restore_kv_slot=*/-1,
        /*boundaries=*/nullptr, /*credit_superseded=*/true, req.background);
    // No safe victim (only the restore source and/or protected pins remain)
    // or no useful boundary: nothing to replay into.
    if (!reservation.active() ||
        reservation.target_cut() != canonical_end) return;

    if (reservation.slot() == source_slot) {
        reservation.cancel();
        return;
    }
    const Checkpoint capture = kv_cache_.clear_for_capture(reservation);
    const int slot = capture.cache_slot();
    // A prefill-only request from the source checkpoint; a queued client
    // request preempts it.
    const GenerateResult replay_result = checkpoints_.prefill(
        capture, canonical_tokens, {}, checkpoint_of(source_slot),
        [this]() { return has_pending_jobs(); });
    backend_.release_scratch();
    const int saved_pos = replay_result.ok() && checkpoints_.used(checkpoint_of(slot))
        ? checkpoints_.position(checkpoint_of(slot)) : 0;
    if (saved_pos > source_pos && saved_pos <= canonical_end) {
        kv_cache_.commit_capture(reservation, canonical_tokens, saved_pos,
                                 /*key_at_saved=*/true, /*prune=*/true);
        if (cache.disk_policy.mode == DiskPrefixCacheMode::Full) {
            prefix_cache_.set_disk_key(slot, saved_pos);
            note_session_slot(slot);
        }
        prefix_cache_.mark_agent_turn(slot);
        std::fprintf(stderr,
            "[agent-turn-cache] saved slot=%d prefix=%d source=%d:%d "
            "replayed=%d\n",
            slot, saved_pos, source_slot, source_pos,
            canonical_end - source_pos);
    } else {
        checkpoints_.free(checkpoint_of(slot));
        reservation.abort();
    }
}

// Populate model-ready input. GenerateRequest owns every retained token
// sequence, eliminating pointer lifetime coupling to GenerationInputs.
void HttpServer::prepare_generation_inputs(
        const ParsedRequest & req, const PreparedPrompt & prepared,
        GenerationInputs & inputs) {
    const bool budget_active = req.thinking_opt_in;
    const int thinking_ceiling = req.per_req_phase1_cap >= 0
        ? req.per_req_phase1_cap
        : config_.think_max_tokens;
    const int max_output =
        prepared.max_output > 0 ? prepared.max_output : req.max_output;
    const int reply_budget = luce::common::reply_reserve_within(
        req.per_req_reply_budget >= 0 ? req.per_req_reply_budget
                                      : config_.hard_limit_reply_budget,
        max_output);
    // When thinking was disabled on an always-thinking codec, keep the
    // force-close guard active without capping total output below max_output.
    inputs.generation_cap = (budget_active && !req.thinking_unbounded_total)
        ? (std::min)(thinking_ceiling + reply_budget, max_output)
        : max_output;

    inputs.request.prompt = prepared.tokens;
    inputs.request.images = prepared.images;
    // Image requests may speculate; each backend decides (Qwen3.5 verifies at
    // image-shifted rotary positions, DeepSeek4 drafts from the text after
    // the last image).
    inputs.request.n_gen = inputs.generation_cap;
    inputs.request.sampler = req.sampler;
    inputs.request.do_sample = req.sampler.needs_logit_processing();
    // A grammar masks one position at a time: backends that do not check
    // drafts against it decode autoregressively.
    inputs.request.force_ar_decode =
        req.sampler.constraint != nullptr && !backend_.speculates_under_constraint();
    inputs.request.ignore_eos = request_ignores_eos(req);
    // Tokens are delivered through DaemonIO so all API formats share the
    // same disconnect and streaming state machine.
    inputs.request.stream = false;

    // The budget hook injects the close sequence while KV state is live,
    // leaving the remaining reserve for a visible answer.
    if (budget_active && !config_.think_close_token_ids.empty() &&
        config_.hard_limit_reply_budget > 0) {
        inputs.request.budget_hook.close_token_ids =
            config_.think_close_token_ids;
        inputs.request.budget_hook.marker_token_ids =
            config_.think_marker_token_ids;
        if (!req.started_in_thinking) {
            inputs.request.budget_hook.open_token_ids =
                resolve_think_open_token_ids();
        }
        inputs.request.budget_hook.hard_limit_remaining = reply_budget;
        inputs.request.budget_hook.loop_repeats = config_.thinking_loop_repeats;
    }

    if (!req.tools.empty() && !req.tool_choice.is_null()) {
        ToolHintGenerator hint_generator(tokenizer_);
        auto hint = hint_generator.build_hint(req.tools, req.tool_choice);
        if (!hint.empty()) {
            inputs.request.hint_tokens = std::move(hint.prefix_tokens);
        }
    }

    if (req.tools.empty() || !env_flag_enabled("LUCE_STALL_TOOL_PREFIX")) {
        return;
    }

    inputs.request.stall_tool_prefix_tokens = tokenizer_.encode(
        build_stall_tool_prefix(req.tools, req.tool_choice));
    inputs.request.stall_action_suffix_tokens = tokenizer_.encode(":");

    // The detector matches recent terminal tokens, not the full action
    // prefix. Collect the final token for common colon spellings.
    auto add_suffix_terminal = [&](const std::string & text) {
        const auto ids = tokenizer_.encode(text);
        if (ids.empty()) return;
        const int32_t token = ids.back();
        if (std::find(inputs.request.stall_action_suffix_tokens.begin(),
                      inputs.request.stall_action_suffix_tokens.end(), token) ==
            inputs.request.stall_action_suffix_tokens.end()) {
            inputs.request.stall_action_suffix_tokens.push_back(token);
        }
    };
    add_suffix_terminal("`:");
    add_suffix_terminal("):");
    add_suffix_terminal("\":");

    inputs.request.stall_skip_tokens = tokenizer_.encode(" done");
}

void HttpServer::configure_generation_io(
        ServerJob * job, const ParsedRequest & req, SseEmitter & emitter,
        GenerationOutputState & output, DaemonIO & io) {
    io.stream_fd = -1;
    io.should_cancel = [job]() {
        return job->client_disconnected.load(std::memory_order_acquire);
    };
    io.observer = [this](const char *, const std::vector<int32_t> & tokens) {
        std::vector<std::string> token_strings;
        token_strings.reserve(tokens.size());
        for (int32_t token : tokens) {
            token_strings.push_back(tokenizer_.token_text(token));
        }
        status_.set_draft_tokens(token_strings);
        broadcast_status();
    };

    io.on_token = [this, job, &req, &emitter, &output](
            int32_t token) -> bool {
        // The grammar moves with every token the request keeps, before the
        // backend samples the next one.
        if (req.sampler.constraint) req.sampler.constraint->accept(token);
        if (output.client_disconnected ||
            job->client_disconnected.load(std::memory_order_acquire)) {
            output.client_disconnected = true;
            return false;
        }
        ++output.completion_tokens;

        if (output.completion_tokens == 1) {
            // Prefill is over: the first generated token marks the decode phase.
            // The count goes with it, so the transition a client sees is not
            // "decode with nothing generated" — the counter otherwise only
            // moves on multiples of ten.
            status_.set_decode();
            status_.update_completion_tokens(output.completion_tokens);
            broadcast_status();
        }
        if (output.completion_tokens % 10 == 0) {
            status_.update_completion_tokens(output.completion_tokens);
            broadcast_status();
        }

        std::string text;
        const TokenDelivery delivery =
            classify_generated_token(tokenizer_, emitter, token, text);
        if (delivery == TokenDelivery::kSkip) return true;

        if (!text.empty()) {
            output.visible_output_seen = true;
            broadcast_token(text);
        }
        // Even without a stream the backend needs to stop on the matching
        // token. Use the emitter's UTF-8, thinking and tool state for both.
        if (!req.stream && req.stop_sequences.empty()) return true;

        const auto chunks = emitter.emit_token(text, delivery == TokenDelivery::kThinkTag);
        if (req.stream) {
            for (const auto & chunk : chunks) {
                if (!send_job_bytes(job, chunk.data(), chunk.size())) {
                    output.client_disconnected = true;
                    return false;
                }
            }
        }
        // Only ordinary text is checked against stop sequences — think-tag
        // markers never terminate generation.
        return delivery == TokenDelivery::kThinkTag || !emitter.stop_hit();
    };
}

std::vector<int32_t> HttpServer::resolve_think_open_token_ids() const {
    if (!config_.think_open_token_ids.empty()) {
        return config_.think_open_token_ids;
    }
    const bool is_nemochonk = config_.arch == "nemochonk" ||
        (chat_codec_ && chat_codec_->id().rfind("nemochonk/", 0) == 0);
    if (!is_nemochonk) return {};
    const int32_t open_id = tokenizer_.token_to_id("[THINK]");
    if (open_id >= 0) return {open_id};
    return tokenizer_.encode("[THINK]");
}

std::unique_ptr<SseEmitter> HttpServer::make_sse_emitter(
        const ParsedRequest & req, int prompt_tokens) {
    auto emitter = std::make_unique<SseEmitter>(
        req.format, req.response_id, req.model,
        prompt_tokens, req.tools,
        chat_codec_ ? nullptr : &tool_memory_,
        req.stop_sequences,
        req.started_in_thinking,
        tool_checks::tool_calls_allowed(req.tool_choice, req.tool_checks_pass));
    emitter->set_chat_codec(chat_codec_.get());
    if (config_.arch == "nemochonk") {
        // Mistral/NemoChonk reasoning boundaries are control tokens, not
        // the generic </think> text.
        emitter->set_think_token_markers("[THINK]", "[/THINK]");
    }
    emitter->set_think_tags_are_tokens(think_tags_are_tokens());
    emitter->set_bare_tool_name_call(config_.arch == "laguna");
    emitter->set_gemma_tool_calls(config_.arch == "gemma4",
                                  http_detail::tool_choice_requires_call(req.tool_choice));
    emitter->set_thinking_opt_in(req.thinking_opt_in);
    if (req.stream) {
        emitter->set_openai_stream_usage(openai_stream_include_usage(req.raw_body));
    }
    return emitter;
}

bool HttpServer::deliver_generation_token(
        ServerJob * job, const ParsedRequest & req, SseEmitter & emitter,
        int32_t token, int & completion_tokens,
        ClientSendBuffer & send_buffer) {
    ++completion_tokens;

    std::string text;
    const TokenDelivery delivery =
        classify_generated_token(tokenizer_, emitter, token, text);
    if (delivery == TokenDelivery::kSkip) return true;

    // Non-stream replay counts every non-skipped token, including tokens
    // whose decoded text is empty. Keep streaming token-count accounting
    // identical even when an empty piece produces no SSE chunks.
    const auto chunks = emitter.emit_token(text, delivery == TokenDelivery::kThinkTag);
    if (req.stream && !chunks.empty()) {
        // Disable silent-prefill heartbeats only once there is a real frame
        // to buffer. Complete a partial comment ahead of that frame.
        stop_job_stream(job, &send_buffer);
        for (const auto & chunk : chunks) {
            send_buffer.append(chunk);
        }
    }
    return delivery == TokenDelivery::kThinkTag || !emitter.stop_hit();
}

void HttpServer::send_nonstream_response(
        const ParsedRequest & req, SocketHandle fd, SseEmitter & emitter,
        const std::vector<int32_t> & gen_tokens, int n_gen_cap,
        bool budget_forced_close, bool degenerate_decode_close,
        const GenTimings & gen_timings,
        ClientSendBuffer * send_buffer,
        const luce::common::SpecAcceptanceStats * acceptance) {
    const bool is_eos = !request_ignores_eos(req) && !gen_tokens.empty() &&
        (gen_tokens.back() == tokenizer_.eos_id() ||
         gen_tokens.back() == tokenizer_.eos_chat_id());
    emitter.emit_finish((int) gen_tokens.size(), nullptr, n_gen_cap, is_eos);
    const CompletionTokenCounts counts = emitter_token_counts(emitter, (int) gen_tokens.size());

    GenerateResult result;
    result.tokens = gen_tokens;
    result.budget_forced_close = budget_forced_close;
    result.degenerate_decode_close = degenerate_decode_close;
    if (acceptance) {
        result.spec_decode_ran = acceptance->offered() > 0;
        result.accept_rate = acceptance->rate();
    }

    const json response = build_non_streaming_response(
        req, result, n_gen_cap, gen_timings, counts, emitter, &tokenizer_);
    // The tool buffer is parsed while the response is built, so the flag is
    // only readable now.
    if (req.dropped_tool_call_out && emitter.dropped_tool_call()) {
        *req.dropped_tool_call_out = true;
    }
    if (req.dropped_tool_names_out && !emitter.dropped_tool_names().empty()) {
        *req.dropped_tool_names_out = emitter.dropped_tool_names();
    }
    if (req.finalized_tool_calls_out && req.finalized_tool_calls_set) {
        *req.finalized_tool_calls_out = emitter.tool_calls();
        *req.finalized_tool_calls_set = true;
    }

    const std::string body = wire_json(response) + "\n";
    if (send_buffer) {
        send_buffer->append(
            format_http_response(200, "application/json", body));
    } else {
        send_response(fd, 200, "application/json", body);
    }
}

void HttpServer::worker_loop() {
    publish_memory_report();
    // The pins' disk marks checked against the catalog; a pinned head is
    // then served by disk hits.
    kv_cache_.load_pins(0, config_.max_ctx);
    while (true) {
        ServerJob * job = dequeue();
        if (!job) break;  // stopping

        load_.seat(job->waiting, 1, 0);
        process_job(job);   // frees the slot before the reply's last bytes
        publish_memory_report();
    }
}

void HttpServer::process_job(ServerJob * job) {
    SocketHandle fd = job->fd;
    const auto & req = job->req;
    const auto started_at = std::chrono::steady_clock::now();
    // Wait spent in the HTTP queue before the classic serial worker picked up the job.
    // Guard against default-constructed arrived_at in unit tests that bypass enqueue().
    const double queue_s = (job->arrived_at != std::chrono::steady_clock::time_point{})
        ? (std::max)(0.0, luce::common::admit_timing(job->arrived_at, started_at, started_at).queue_s)
        : 0.0;

    // Track live status for /status page. RAII guard ensures idle on all paths.
    std::string prompt_excerpt;
    if (req.images) {
        prompt_excerpt = req.rendered_prompt.substr(0, 200);
    } else if (!req.prompt_tokens.empty()) {
        // Decode first ~40 tokens as a prompt excerpt (cheap, bounded).
        const int excerpt_len = (std::min)((int)req.prompt_tokens.size(), 40);
        std::vector<int32_t> excerpt_toks(req.prompt_tokens.begin(),
                                           req.prompt_tokens.begin() + excerpt_len);
        prompt_excerpt = tokenizer_.decode(excerpt_toks);
        if (prompt_excerpt.size() > 200) prompt_excerpt.resize(200);
    }
    {
        ServerStatus::RequestInfo info;
        info.model = req.model;
        info.format = api_format_name(req.format);
        info.session_id = req.session_id;
        info.max_output = req.max_output;
        info.temperature = req.sampler.temp;
        info.top_p = req.sampler.top_p;
        info.top_k = req.sampler.top_k;
        info.thinking_enabled = req.thinking_enabled;
        info.has_tools = req.tools.is_array() && !req.tools.empty();
        status_.set_running(prompt_excerpt, (int)req.prompt_tokens.size(), req.stream, info);
    }
    // Store messages JSON for request inspection (truncate to avoid huge payloads).
    if (!req.messages.is_null()) {
        std::string msg_str = wire_json(req.messages);
        if (msg_str.size() > 4096) msg_str.resize(4096);
        status_.set_messages(msg_str);
    }
    broadcast_status();
    StatusGuard status_guard{status_};

    auto finish_job = [&]() {
        stop_job_stream(job);
        release_serial_slot(job);  // before the client wakes
        std::lock_guard<std::mutex> lk(job->mu);
        job->done = true;
        job->cv.notify_one();
    };
    std::fprintf(stderr,
        "[server] chat START %s format=%s stream=%s prompt_tokens=%zu "
        "max_tokens=%d tools=%zu\n",
        req.response_id.c_str(),
        api_format_name(req.format),
        req.stream ? "true" : "false",
        req.prompt_tokens.size(),
        req.max_output,
        json_array_size(req.tools));

    // For routed requests, run prompt preparation before committing any SSE
    // response bytes so a post-PFlash context overflow reports unfit and lets
    // the router try another model with a larger context.
    PreparedPrompt prepared;
    bool prepared_early = false;
    if (job->report_admission) {
        prepared = prepare_prompt(req);
        prepared_early = true;
        if (prepared.error_status == 400) {
            job->admission = RoutingAdmission::unfit;
            finish_job();
            return;
        }
    }

    // The server owns the downstream SSE transport for local and proxied
    // generation so both paths share heartbeat and disconnect handling.
    if (req.stream) {
        if (!send_sse_headers(job)) {
            finish_job();
            return;
        }
    }

    // Create SSE emitter for streaming state machine.
    auto emitter_ptr = make_sse_emitter(req, usage_prompt_tokens(req));
    SseEmitter & emitter = *emitter_ptr;

    // Emit initial SSE events only for local generation. The upstream owns
    // the proxied event sequence.
    if (req.stream && config_.pflash_upstream_base.empty()) {
        bool start_ok = true;
        for (const auto & chunk : emitter.emit_start()) {
            if (!send_job_bytes(job, chunk.data(), chunk.size())) {
                start_ok = false;
                break;
            }
        }
        if (!start_ok) {
            finish_job();
            return;
        }
    }
    if (req.stream) start_job_stream(job);

    auto fail_request = [&](int status, const std::string & message) {
        std::fprintf(stderr, "[server] request failed: %s\n", message.c_str());
        ResponseError error;
        if (status == 400) {
            error = ResponseError::invalid_request(
                "invalid_request", message);
        } else if (status == 503) {
            error = ResponseError::unavailable("unavailable", message);
        } else {
            error = ResponseError::internal("server_error", message);
        }
        stop_job_stream(job);
        release_serial_slot(job);
        if (req.stream) {
            for (const std::string & chunk : emitter.emit_error(error)) {
                send_job_bytes(job, chunk.data(), chunk.size());
            }
        } else {
            const json body = build_error_response(
                req.format, error, req.response_id);
            send_response(fd, response_error_http_status(error),
                          "application/json", wire_json(body) + "\n");
        }
        finish_job();
    };

    if (!prepared_early) {
        prepared = prepare_prompt(req);
    }
    if (prepared.error_status != 0) {
        fail_request(prepared.error_status, prepared.error);
        return;
    }
    if (forward_upstream(job, req, prepared)) {
        finish_job();
        return;
    }

    auto & effective_prompt = prepared.tokens;
    const bool pflash_compressed = prepared.compressed;

    GenerationInputs generation_inputs;
    prepare_generation_inputs(req, prepared, generation_inputs);
    GenerateRequest & gen_req = generation_inputs.request;
    const int n_gen_cap = generation_inputs.generation_cap;

    KvLease cache =
        prepare_generation_cache(req, prepared, gen_req);
    const bool using_restore = cache.using_restore;
    const Checkpoint restore_from = cache.restore;
    const int prefix_len = cache.prefix_len;

    DaemonIO io;
    GenerationOutputState output;
    configure_generation_io(job, req, emitter, output, io);
    int & completion_tokens = output.completion_tokens;
    bool & visible_output_seen = output.visible_output_seen;
    bool & client_disconnected = output.client_disconnected;

    const auto dflash_residency =
        resolve_draft_residency_action(
            config_.draft_residency,
            DraftResidencyContext{
                DraftResidencyUse::DFlashDecode,
                config_.lazy_draft,
                !config_.draft_path.empty(),
            });

    // Run generation (with or without restore).
    // Request-scoped draft residency ensures decode draft is loaded only
    // around the generation window, leaving room for PFlash/target state.
    if (dflash_residency == DraftResidencyAction::ReleaseAfterUse &&
        !config_.draft_path.empty()) {
        backend_.free_drafter();    // free pflash drafter (~1.4 GB) if loaded
        backend_.unpark(ParkTarget::DraftModel);   // reload decode draft (~3.3 GB)
    }

    // The status stays in PREFILL until the first generated token (set in the
    // token callback): generate() below prefills first, so flipping here makes
    // a long prompt report decode for the whole time it is still prefilling.

    GenerateResult result;
    if (using_restore) {
        gen_req.restore_kv_slot = cache.restore_kv.cache_slot();
        result = checkpoints_.restore_and_generate(restore_from, gen_req, io);
    } else {
        result = backend_.generate(gen_req, io);
    }

    if (dflash_residency == DraftResidencyAction::ReleaseAfterUse &&
        !config_.draft_path.empty()) {
        backend_.park(ParkTarget::DraftModel);
    }

    if (job->client_disconnected.load(std::memory_order_acquire)) {
        client_disconnected = true;
    }

    // Release oversized scratch buffers (gallocr) so VRAM
    // doesn't grow monotonically across requests with different sizes.
    backend_.release_scratch();

    // Bandit: update when spec decode actually ran — including 0-accept case,
    // which signals the current keep_ratio is too low.
    if (result.ok() && !req.session_id.empty() && result.spec_decode_ran) {
        const float configured_keep =
            pflash_keep_ratio(config_, (int) req.prompt_tokens.size());
        float old_keep = sessions_.get_keep_ratio(req.session_id, configured_keep);
        int   old_turn = sessions_.turn_count(req.session_id);
        sessions_.update(req.session_id, result.accept_rate, configured_keep);
        float new_keep = sessions_.get_keep_ratio(req.session_id);
        float ema      = sessions_.get_ema(req.session_id);
        std::fprintf(stderr,
            "[pflash-bandit] session=%s turn=%d keep=%.4f->%.4f ema=%.3f accept=%.3f\n",
            req.session_id.c_str(), old_turn + 1,
            old_keep, new_keep, ema, result.accept_rate);
    }

    // Finalizing may prune the restore source, and its agent-turn mark with
    // it, once a deeper snapshot lands.
    const bool restored_agent_turn =
        prefix_cache_.agent_turn(restore_from.cache_slot());
    finalize_generation_cache(
        req, prepared, cache, result, completion_tokens,
        visible_output_seen, client_disconnected);

    // Some backends report Cancelled when on_token returns false. Keep
    // that result for cache cleanup, but a requested stop is HTTP success.
    if (emitter.stop_hit() && !client_disconnected && result.error &&
        result.error->code == GenerateErrorCode::Cancelled) {
        result.succeed();
    }

    auto log_done = [&]() {
        const auto done_at = std::chrono::steady_clock::now();
        const double elapsed_s =
            std::chrono::duration<double>(done_at - started_at).count();
        const int result_tokens = (int)result.tokens.size();
        const int out_tokens = (std::max)(completion_tokens, result_tokens);
        const double tok_s = elapsed_s > 0.0 ? out_tokens / elapsed_s : 0.0;
        const double decode_tok_s =
            result.decode_s > 0.0 ? out_tokens / result.decode_s : 0.0;
        const std::string finish = client_disconnected
            ? "client_disconnect"
            : (result.ok() ? emitter.finish_reason() : "error");
        status_.note_request_end(req.tools.is_array() && !req.tools.empty(),
                                 finish == "tool_calls" || !emitter.tool_calls().empty(),
                                 client_disconnected);

        std::fprintf(stderr,
            "[server] chat DONE %s ok=%s in=%zu effective_in=%zu out=%d "
            "%.1fs %.1f tok/s finish=%s restore=%s slot=%d prefix_len=%d "
            "prefill=%.1fs decode=%.1fs(%.1ftok/s) error=%s detail=%s\n",
            req.response_id.c_str(),
            result.ok() ? "true" : "false",
            req.prompt_tokens.size(),
            effective_prompt.size(),
            out_tokens,
            elapsed_s,
            tok_s,
            finish.c_str(),
            using_restore ? "true" : "false",
            restore_from.cache_slot(),
            // The cut the backend actually made (live-session restore, or 0 after a
            // re-prefill of a snapshot it dropped), else the server's.
            luce::common::reported_prefix_len(using_restore, prefix_len, result),
            result.prefill_s,
            result.decode_s,
            decode_tok_s,
            result.ok() ? "-" : result.error_code().data(),
            result.error_detail().empty() ? "-" : result.error_detail().data());
    };

    // A backend failure terminates the request here. Everything below this
    // branch records or frames a successful generation.
    if (!result.ok()) {
        stop_job_stream(job);
        release_serial_slot(job);
        if (job->client_disconnected.load(std::memory_order_acquire)) {
            client_disconnected = true;
        }
        if (!client_disconnected) {
            const ResponseError error = to_response_error(*result.error);
            if (req.stream) {
                for (const std::string & chunk : emitter.emit_error(error)) {
                    if (!send_job_bytes(job, chunk.data(), chunk.size())) {
                        client_disconnected = true;
                        break;
                    }
                }
            } else {
                const json body = build_error_response(
                    req.format, error, req.response_id);
                sock_set_block(fd);
                send_response(fd, response_error_http_status(error),
                              "application/json", wire_json(body) + "\n");
            }
        }
        log_done();
        finish_job();
        return;
    }

    // Per-request wall-clock timings forwarded to the response's
    // `usage.timings` (OpenAI Chat usage chunk, Anthropic
    // message_delta usage, Responses response.completed usage).
    // See docs/specs/thinking-budget.md §6.3.
    const int effective_prompt_tokens = (int) effective_prompt.size();
    const int cached_prefix_tokens = (std::clamp)(
        result.restored_prefix_tokens, 0, effective_prompt_tokens);
    const bool cache_hit = cached_prefix_tokens > 0;
    const bool agent_turn_cache_hit = cache_hit && restored_agent_turn;
    GenTimings gen_timings{
        result.prefill_s,
        result.decode_s,
        cache_hit,
        cached_prefix_tokens,
        effective_prompt_tokens - cached_prefix_tokens,
        effective_prompt_tokens,
        agent_turn_cache_hit,
        prepared.pflash_stats,
        queue_s,
    };

    // Record performance for /status page.
    PerfRecord perf;
    perf.prompt_tokens = effective_prompt_tokens;
    perf.completion_tokens = completion_tokens;
    // Use actual prefilled token count: on cache hit the backend only
    // prefills the delta beyond the cached prefix, so dividing the full
    // prompt size by delta time would be wrong.
    const int prefill_tokens =
        (std::max)(0, effective_prompt_tokens - cached_prefix_tokens);
    perf.prefill_tok_s = (result.prefill_s > 0.0)
        ? (double)prefill_tokens / result.prefill_s : 0.0;
    perf.decode_tok_s = (result.decode_s > 0.0)
        ? (double)completion_tokens / result.decode_s : 0.0;
    perf.accept_rate = result.accept_rate;
    perf.cache_hit = cache_hit;
    perf.pflash = pflash_compressed;
    perf.spec_decode = result.spec_decode_ran;
    perf.timestamp = std::chrono::steady_clock::now();
    perf.thinking_enabled = req.thinking_enabled;
    perf.max_output = req.max_output;
    perf.has_tools = req.tools.is_array() && !req.tools.empty();
    status_.record_perf(perf);
    status_.update_completion_tokens(completion_tokens);
    broadcast_status();
    // Serialize final frames after disabling heartbeat comments so no comment
    // can appear after the protocol's [DONE] marker.
    stop_job_stream(job);
    // A request let in now waits in the queue only for the bookkeeping below.
    release_serial_slot(job);
    if (job->client_disconnected.load(std::memory_order_acquire)) {
        client_disconnected = true;
    }
    const bool is_eos = !request_ignores_eos(req) && !result.tokens.empty() &&
        (result.tokens.back() == tokenizer_.eos_id() ||
         result.tokens.back() == tokenizer_.eos_chat_id());
    if (req.stream && !client_disconnected) {
        auto final_chunks = emitter.emit_finish(
            completion_tokens, &gen_timings, n_gen_cap, is_eos,
            result.degenerate_decode_close, result.budget_forced_close);
        if (req.dropped_tool_call_out && emitter.dropped_tool_call()) {
            *req.dropped_tool_call_out = true;
        }
        if (req.dropped_tool_names_out && !emitter.dropped_tool_names().empty()) {
            *req.dropped_tool_names_out = emitter.dropped_tool_names();
        }
        if (req.finalized_tool_calls_out && req.finalized_tool_calls_set) {
            *req.finalized_tool_calls_out = emitter.tool_calls();
            *req.finalized_tool_calls_set = true;
        }
        remember_agent_turn(
            req, prepared, cache, result, emitter, completion_tokens,
            visible_output_seen, client_disconnected,
            /*replay_cache=*/false);
        for (const auto & chunk : final_chunks) {
            if (!send_job_bytes(job, chunk.data(), chunk.size())) {
                client_disconnected = true;
                break;
            }
        }
    } else if (!req.stream && !client_disconnected) {
        json response;
        if (emitter.emit_token_count() > 0) {
            // Stop detection already consumed the pieces. Count through the
            // match even if the backend collected a different speculative tail.
            const int total = emitter.stop_hit() ? completion_tokens : (int) result.tokens.size();
            emitter.emit_finish(total, nullptr, n_gen_cap, is_eos);
            response = build_non_streaming_response(
                req, result, n_gen_cap, gen_timings, emitter_token_counts(emitter, total), emitter, &tokenizer_);
        } else {
            response = build_non_streaming_response(
                req, result, n_gen_cap, gen_timings, tokenizer_, emitter);
        }
        // The tool buffer is parsed while the response is built, so the flag is
        // only readable now.
        if (req.dropped_tool_call_out && emitter.dropped_tool_call()) {
            *req.dropped_tool_call_out = true;
        }
        if (req.dropped_tool_names_out && !emitter.dropped_tool_names().empty()) {
            *req.dropped_tool_names_out = emitter.dropped_tool_names();
        }
        if (req.finalized_tool_calls_out && req.finalized_tool_calls_set) {
            *req.finalized_tool_calls_out = emitter.tool_calls();
            *req.finalized_tool_calls_set = true;
        }
        remember_agent_turn(
            req, prepared, cache, result, emitter, completion_tokens,
            visible_output_seen, client_disconnected,
            /*replay_cache=*/false);
        // Streaming uses non-blocking sends; restore blocking mode before
        // writing a complete JSON response on this shared socket path.
        sock_set_block(fd);
        send_response(fd, 200, "application/json",
                      wire_json(response) + "\n");
    }

    remember_agent_turn(
        req, prepared, cache, result, emitter, completion_tokens,
        visible_output_seen, client_disconnected,
        /*replay_cache=*/true);
    record_session_aux(req, emitter);
    // Prefixes pinned by this request reach disk after its response.
    kv_cache_.flush_pins();

    if (client_disconnected) {
        std::fprintf(stderr, "[server] client disconnected — generation aborted "
                     "(prompt=%zu out=%d)\n",
                     req.prompt_tokens.size(), completion_tokens);
    }

    log_done();

    // Signal client thread that we're done.
    finish_job();
}

void HttpServer::release_serial_slot(ServerJob * job) {
    load_.vacate(job->req.tool_checks_pass ? job->waiting : nullptr, 0, config_.max_ctx);
}

// ─── Job queue ──────────────────────────────────────────────────────────

ServerStatus::ThermalHint HttpServer::thermal_hint_single() {
    int queued = 0, queued_prompt_tokens = 0;
    double queued_completion_tokens = 0.0;
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        for (ServerJob * j = queue_head_; j; j = j->next) {
            ++queued;
            queued_prompt_tokens += (int)j->req.prompt_tokens.size();
            queued_completion_tokens += status_.expected_completion_len(
                j->req.thinking_enabled, j->req.max_output);
        }
    }
    int sched_wait = 0, sched_prompt = 0;
    double sched_comp = 0.0;
    status_.scheduler_waiting_snapshot(sched_wait, sched_prompt, sched_comp);
    queued += sched_wait;
    queued_prompt_tokens += sched_prompt;
    queued_completion_tokens += sched_comp;
    return status_.thermal_hint(queued, queued_prompt_tokens, queued_completion_tokens);
}

json HttpServer::thermal_hint_json() {
    if (models_.empty()) {
        return ServerStatus::thermal_hint_to_json(thermal_hint_single());
    }
    // Multi-model routing mode: aggregate across every routed model plus
    // requests waiting at the routing gate.
    ServerStatus::ThermalHint agg;
    bool saw_prefill = false, saw_decode = false, saw_mixed = false;
    bool all_session_over = true;
    double sum_prefill_tps = 0.0;
    double sum_decode_tps = 0.0;
    double max_comp_len = 0.0;
    for (const auto & m : models_) {
        const ServerStatus::ThermalHint h = m.server->thermal_hint_single();
        agg.active += h.active;
        agg.queued += h.queued;
        agg.queued_prompt_tokens += h.queued_prompt_tokens;
        if (h.known_s > agg.known_s) agg.known_s = h.known_s;
        if (h.duty_60s > agg.duty_60s) agg.duty_60s = h.duty_60s;
        if (h.agent_prior > agg.agent_prior) agg.agent_prior = h.agent_prior;
        if (h.elapsed_s > agg.elapsed_s) agg.elapsed_s = h.elapsed_s;
        sum_prefill_tps += h.prefill_tok_s;
        sum_decode_tps += h.decode_tok_s;
        if (h.completion_len > max_comp_len) max_comp_len = h.completion_len;
        if (!h.session_over) all_session_over = false;
        if (std::strcmp(h.phase, "mixed") == 0) saw_mixed = true;
        else if (std::strcmp(h.phase, "prefill") == 0) saw_prefill = true;
        else if (std::strcmp(h.phase, "decode") == 0) saw_decode = true;
    }
    int routing_waiters = 0;
    {
        std::lock_guard<std::mutex> lk(routing_mu_);
        routing_waiters = routing_waiters_;
    }
    agg.queued += routing_waiters;
    agg.prefill_tok_s = sum_prefill_tps > 0.0 ? sum_prefill_tps : ServerStatus::kDefaultPrefillTokS;
    agg.decode_tok_s = sum_decode_tps > 0.0 ? sum_decode_tps : ServerStatus::kDefaultDecodeTokS;
    agg.completion_len = max_comp_len > 0.0 ? max_comp_len : ServerStatus::kDefaultCompletionLen;
    if (routing_waiters > 0) {
        agg.known_s += (double)routing_waiters * agg.completion_len / agg.decode_tok_s;
    }
    if (saw_mixed || (saw_prefill && saw_decode)) agg.phase = "mixed";
    else if (saw_prefill) agg.phase = "prefill";
    else if (saw_decode) agg.phase = "decode";
    else agg.phase = "idle";
    agg.session_over = all_session_over && agg.active == 0 && routing_waiters == 0;
    const double duty = agg.session_over
        ? 0.0 : (agg.duty_60s > agg.agent_prior ? agg.duty_60s : agg.agent_prior);
    agg.continuation_s = duty * (ServerStatus::kLookaheadS - agg.known_s > 0.0
                                     ? ServerStatus::kLookaheadS - agg.known_s : 0.0);
    agg.busy_s_ahead = agg.known_s + agg.continuation_s;
    return ServerStatus::thermal_hint_to_json(agg);
}

void HttpServer::thermal_hint_writer_loop() {
    // Write-then-rename so a reader never sees a partial file; a failed write
    // is logged once and retried on the next tick. std::filesystem::rename
    // uses MoveFileExW(..., MOVEFILE_REPLACE_EXISTING) on Windows and atomic
    // rename(2) on POSIX.
    const std::filesystem::path dst(config_.thermal_hint_file);
    const std::filesystem::path tmp(config_.thermal_hint_file + ".tmp");
    bool warned = false;
    while (!stopping_.load()) {
        const std::string body = thermal_hint_json().dump() + "\n";
        bool ok = false;
        {
            std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
            ofs << body;
            ofs.flush();
            ofs.close();
            ok = !ofs.fail();
        }
        std::error_code ec;
        if (ok) {
            std::filesystem::rename(tmp, dst, ec);
            ok = !ec;
        }
        if (!ok && !warned) {
            std::fprintf(stderr, "[server] thermal hint: cannot write %s%s%s\n",
                         config_.thermal_hint_file.c_str(),
                         ec ? ": " : "",
                         ec ? ec.message().c_str() : "");
            warned = true;
        }
        for (int waited = 0; waited < config_.thermal_hint_interval_ms && !stopping_.load(); waited += 50) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
}

void HttpServer::enqueue(ServerJob * job) {
    job->arrived_at = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(queue_mu_);
    if (stopping_.load()) {
        // Return routed requests to the listener for a shutdown response.
        std::lock_guard<std::mutex> jlk(job->mu);
        job->admission = RoutingAdmission::busy;
        job->done = true;
        job->cv.notify_one();
        return;
    }
    job->next = nullptr;
    if (queue_tail_) queue_tail_->next = job;
    else queue_head_ = job;
    queue_tail_ = job;
    queue_cv_.notify_one();
}

bool HttpServer::has_pending_jobs() {
    std::lock_guard<std::mutex> lock(queue_mu_);
    return queue_head_ != nullptr || residency_head_ != nullptr || cache_op_head_ != nullptr;
}

void HttpServer::unlink_cache_op_locked(CacheClearOp ** link) {
    CacheClearOp * op = *link;
    *link = op->next;
    op->next = nullptr;
    if (cache_op_tail_ == op) {
        cache_op_tail_ = nullptr;
        for (CacheClearOp * q = cache_op_head_; q; q = q->next) cache_op_tail_ = q;
    }
}

void HttpServer::cancel_queued_cache_ops() {
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        stopping_.store(true);
    }
    queue_cv_.notify_all();
    cache_op_cv_.notify_all();
}

bool HttpServer::run_cache_clear_op(const CacheClearRequest & req,
                                    CacheClearResult & out,
                                    int timeout_ms) {
    CacheClearOp op;
    op.req = req;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    std::unique_lock<std::mutex> lk(queue_mu_);
    if (stopping_.load()) return false;
    op.next = nullptr;
    if (cache_op_tail_) cache_op_tail_->next = &op;
    else cache_op_head_ = &op;
    cache_op_tail_ = &op;
    queue_cv_.notify_all();
    cache_op_cv_.wait_until(lk, deadline, [&] {
        return op.done || (stopping_.load() && !op.running);
    });
    if (!op.done && !op.running) {
        for (CacheClearOp ** p = &cache_op_head_; *p; p = &(*p)->next) {
            if (*p == &op) {
                unlink_cache_op_locked(p);
                break;
            }
        }
        return false;
    }
    if (!op.done) {
        // Execution already started on the serving thread; wait for it to
        // finish before stack-owned `op` goes out of scope.
        cache_op_cv_.wait(lk, [&] { return op.done; });
    }
    out = std::move(op.result);
    return true;
}

void HttpServer::service_cache_ops(BatchEngine * engine) {
    static constexpr int kMaxOpsPerTurn = 8;
    for (int serviced = 0; serviced < kMaxOpsPerTurn; ++serviced) {
        CacheClearOp * op = nullptr;
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            if (stopping_.load()) return;
            op = cache_op_head_;
            if (!op) return;
            unlink_cache_op_locked(&cache_op_head_);
            op->running = true;
        }
        CacheClearResult res;
        bool did_pin_reconcile = false;
        if (!op->req.deleted_disk_paths.empty()) {
            did_pin_reconcile =
                kv_cache_.reconcile_deleted_disk_paths(op->req.deleted_disk_paths);
        }
        const bool did_runtime_clear =
            op->req.clear_ram || !op->req.ram_slots.empty() ||
            op->req.clear_idle_gpu || !op->req.gpu_slots.empty();
        std::unordered_set<int> non_host_slots;
        if (op->req.clear_ram || !op->req.ram_slots.empty()) {
            const ModelBackend::MemoryReport report = backend_.memory_report();
            for (const auto & snap : report.snapshots) {
                if (!snap.host && snap.host_copy_bytes == 0) {
                    non_host_slots.insert(snap.slot);
                }
            }
        }
        // Run RAM clear before GPU clear so clear_idle_slot() on backends that
        // spill evicted slot state to host RAM doesn't repopulate RAM right
        // before clear_all_ram() frees it.
        if (op->req.clear_ram) {
            kv_cache_.clear_all_ram(
                op->req.include_pinned,
                &res.ram_freed, &res.ram_skipped, &res.ram_freed_bytes,
                &non_host_slots);
        } else if (!op->req.ram_slots.empty()) {
            std::unordered_set<int> seen_ram;
            for (int s : op->req.ram_slots) {
                if (!seen_ram.insert(s).second) continue;
                uint64_t freed_bytes = 0;
                if (kv_cache_.free_ram_slot(s, op->req.include_pinned, &freed_bytes,
                                            &non_host_slots)) {
                    res.ram_freed.push_back(s);
                    res.ram_freed_bytes += freed_bytes;
                } else {
                    res.ram_skipped.push_back(s);
                }
            }
        }
        std::unordered_set<int> seen_gpu;
        const bool released = residency_released_.load(std::memory_order_acquire);
        if (released) {
            for (int s : op->req.gpu_slots) {
                if (!seen_gpu.insert(s).second) continue;
                res.gpu_skipped_busy.push_back(s);
            }
        } else {
            if (op->req.clear_idle_gpu && engine) {
                for (int s = 0; s < engine->slot_count(); ++s) {
                    if (!seen_gpu.insert(s).second) continue;
                    if (engine->clear_idle_slot(s)) {
                        res.gpu_cleared.push_back(s);
                    } else {
                        res.gpu_skipped_busy.push_back(s);
                    }
                }
            }
            for (int s : op->req.gpu_slots) {
                if (!seen_gpu.insert(s).second) continue;
                if (engine && engine->clear_idle_slot(s)) {
                    res.gpu_cleared.push_back(s);
                } else {
                    res.gpu_skipped_busy.push_back(s);
                }
            }
        }
        if (did_runtime_clear || did_pin_reconcile) {
            publish_memory_report();
        }
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            op->result = std::move(res);
            op->done = true;
        }
        cache_op_cv_.notify_all();
    }
}

// The only dequeue that runs residency operations (residency.cpp) and brings a
// released model back: the serving loops call it once nothing runs. The
// polling dequeues below admit nothing while an operation is queued or the
// model is released, so running requests finish first.
ServerJob * HttpServer::dequeue(BatchEngine * engine) {
    std::unique_lock<std::mutex> lk(queue_mu_);
    while (true) {
        // Use timed wait so the worker periodically wakes to send SSE heartbeats.
        while (!queue_head_ && !residency_head_ && !cache_op_head_ && !stopping_.load()) {
            if (queue_cv_.wait_for(lk, std::chrono::seconds(30)) == std::cv_status::timeout) {
                // Send SSE heartbeat (comment line) to detect disconnected clients.
                lk.unlock();
                sse_heartbeat();
                lk.lock();
            }
        }
        if (stopping_.load()) {
            residency_cv_.notify_all();   // queued operations give up
            cache_op_cv_.notify_all();
            if (!queue_head_) return nullptr;
            if (residency_released_.load(std::memory_order_acquire)) {
                // Nothing to run it on: answer it instead of loading the model to stop.
                ServerJob * failed = pop_job_locked();
                lk.unlock();
                fail_unstarted_job(failed, "server stopping");
                lk.lock();
                continue;
            }
        } else if (residency_head_) {
            lk.unlock();
            service_residency_ops();
            lk.lock();
            continue;
        } else if (cache_op_head_) {
            lk.unlock();
            service_cache_ops(engine);
            lk.lock();
            if (!queue_head_ || stopping_.load() || residency_head_) {
                continue;
            }
        }
        if (!queue_head_) return nullptr;
        if (residency_released_.load(std::memory_order_acquire) && !stopping_.load()) {
            lk.unlock();
            std::string error;
            if (!ensure_resident(error)) {
                lk.lock();
                ServerJob * failed = pop_job_locked();
                lk.unlock();
                if (failed) fail_unstarted_job(failed, "the model could not be loaded: " + error);
            }
            lk.lock();
            continue;
        }
        return pop_job_locked();
    }
}

ServerJob * HttpServer::pop_job_locked() {
    ServerJob * job = queue_head_;
    if (!job) return nullptr;
    queue_head_ = job->next;
    if (!queue_head_) queue_tail_ = nullptr;
    job->next = nullptr;
    return job;
}

ServerJob * HttpServer::try_dequeue() {
    std::lock_guard<std::mutex> lk(queue_mu_);
    if (residency_blocks_admission_locked()) return nullptr;
    return pop_job_locked();
}

ServerJob * HttpServer::try_dequeue_prefix_aware(
        const std::function<int(const ServerJob *)> & score_fn,
        int max_scan, uint32_t max_skips, int min_gain,
        ServerJob ** prev_out) {
    if (prev_out) *prev_out = nullptr;
    std::lock_guard<std::mutex> lk(queue_mu_);
    if (residency_blocks_admission_locked()) return nullptr;
    if (!queue_head_ || !queue_head_->next || !score_fn || max_scan <= 1 ||
        queue_head_->queue_skips >= max_skips || queue_head_->pflash_prepared) {
        return pop_job_locked();
    }
    const int head_score = queue_head_->req.images ? 0 : score_fn(queue_head_);
    ServerJob * best_prev = nullptr;
    ServerJob * best = queue_head_;
    int best_score = head_score;
    ServerJob * prev = queue_head_;
    ServerJob * cur = queue_head_->next;
    int scanned = 1;
    while (cur && scanned < max_scan) {
        if (!cur->req.images && !cur->client_disconnected.load(std::memory_order_acquire)) {
            const int score = score_fn(cur);
            if (score >= head_score + min_gain && score > best_score) {
                best_score = score;
                best_prev = prev;
                best = cur;
            }
        }
        prev = cur;
        cur = cur->next;
        ++scanned;
    }
    if (best == queue_head_) return pop_job_locked();
    for (ServerJob * p = queue_head_; p && p != best; p = p->next) {
        ++p->queue_skips;
    }
    best_prev->next = best->next;
    if (queue_tail_ == best) queue_tail_ = best_prev;
    best->next = nullptr;
    if (prev_out) *prev_out = best_prev;
    return best;
}

ServerJob * HttpServer::try_dequeue_shorter_than(
        size_t max_prompt_tokens, int max_scan, uint64_t wait,
        ServerJob ** prev_out) {
    if (prev_out) *prev_out = nullptr;
    std::lock_guard<std::mutex> lk(queue_mu_);
    if (residency_blocks_admission_locked() || !queue_head_ || max_scan < 1) {
        return nullptr;
    }
    ServerJob * prev = nullptr;
    ServerJob * cur = queue_head_;
    int scanned = 0;
    while (cur && scanned < max_scan) {
        if (!cur->req.images && cur->backfill_busy_wait != wait &&
            cur->req.prompt_tokens.size() <= max_prompt_tokens) {
            if (prev) {
                prev->next = cur->next;
                if (queue_tail_ == cur) queue_tail_ = prev;
            } else {
                queue_head_ = cur->next;
                if (!queue_head_) queue_tail_ = nullptr;
            }
            cur->next = nullptr;
            if (prev_out) *prev_out = prev;
            return cur;
        }
        prev = cur;
        cur = cur->next;
        ++scanned;
    }
    return nullptr;
}

void HttpServer::requeue_after(ServerJob * job, ServerJob * after,
                               bool undo_skips) {
    if (!job) return;
    std::lock_guard<std::mutex> lk(queue_mu_);
    ServerJob * found = nullptr;
    if (after) {
        for (ServerJob * p = queue_head_; p; p = p->next) {
            if (p == after) {
                found = p;
                break;
            }
        }
    }
    if (found) {
        if (undo_skips) {
            for (ServerJob * p = queue_head_; p; p = p->next) {
                if (p->queue_skips > 0) --p->queue_skips;
                if (p == found) break;
            }
        }
        job->next = found->next;
        found->next = job;
        if (queue_tail_ == found) queue_tail_ = job;
    } else {
        job->next = queue_head_;
        queue_head_ = job;
        if (!queue_tail_) queue_tail_ = job;
    }
    queue_cv_.notify_one();
}

ServerJob * HttpServer::take_queued_job() {
    std::lock_guard<std::mutex> lk(queue_mu_);
    return pop_job_locked();
}

int HttpServer::queued_shared_prefix(const std::vector<int32_t> & prompt) {
    std::lock_guard<std::mutex> lk(queue_mu_);
    size_t best = 0;
    for (const ServerJob * job = queue_head_; job; job = job->next) {
        if (job->req.images) continue;
        const std::vector<int32_t> & other = job->req.prompt_tokens;
        const size_t n = std::min(prompt.size(), other.size());
        best = std::max(best, (size_t)(std::mismatch(
            prompt.begin(), prompt.begin() + n, other.begin()).first - prompt.begin()));
    }
    return (int)best;
}

ServerJob * HttpServer::dequeue_for(
        std::chrono::steady_clock::duration timeout) {
    std::unique_lock<std::mutex> lk(queue_mu_);
    if (!queue_head_ && !residency_head_ && !cache_op_head_ && !stopping_.load() &&
        timeout > std::chrono::steady_clock::duration::zero()) {
        queue_cv_.wait_for(lk, timeout, [&] {
            return queue_head_ != nullptr || residency_head_ != nullptr ||
                   cache_op_head_ != nullptr || stopping_.load();
        });
    }
    if (residency_blocks_admission_locked()) return nullptr;
    return pop_job_locked();
}

// ─── HTTP I/O ───────────────────────────────────────────────────────────

// 0 = request read; otherwise the status to answer with (400 bad request, 408 deadline).
int HttpServer::read_http_request(SocketHandle fd, HttpRequest & out) {
    sock_set_nonblock(fd);
    using Clock = std::chrono::steady_clock;
    const auto & lim = config_.http_read;
    bool timed_out = false;
    // Waits for bytes until `limit` (absolute) or `idle_ms` without any (< 0: no idle limit).
    // stopping_ ends the wait at once.
    auto receive = [&](char * data, size_t size, Clock::time_point limit, int idle_ms) -> ssize_t {
        const auto idle_end = idle_ms < 0 ? Clock::time_point::max()
                                          : Clock::now() + std::chrono::milliseconds(idle_ms);
        while (!stopping_.load()) {
            if (Clock::now() >= std::min(limit, idle_end)) { timed_out = true; return -1; }
            struct pollfd pfd{fd, POLLIN, 0};
            const int ready = poll(&pfd, 1, 100);
            if (ready < 0 && sock_is_eintr(sock_errno())) continue;
            if (ready < 0 || (pfd.revents & (POLLERR | POLLNVAL))) return -1;
            if (ready == 0) continue;
            const ssize_t n = recv(fd, data, size, 0);
            if (n < 0 && (sock_is_eintr(sock_errno()) || sock_is_eagain(sock_errno()))) continue;
            return n;
        }
        return -1;
    };
    auto fail = [&]() { return timed_out ? 408 : 400; };
    std::string buf;
    buf.reserve(8192);
    char tmp[4096];

    // Read until we find the header/body boundary (\r\n\r\n or \n\n).
    ssize_t hend = -1;
    auto limit = Clock::now() + std::chrono::milliseconds(lim.first_byte_ms);
    while (hend < 0 && buf.size() < 65536) {
        ssize_t n = receive(tmp, sizeof(tmp), limit, -1);
        if (n <= 0) return fail();
        if (buf.empty()) limit = Clock::now() + std::chrono::milliseconds(lim.header_ms);
        buf.append(tmp, n);

        // Look for end of headers.
        for (size_t i = 3; i < buf.size(); i++) {
            if (buf[i-3] == '\r' && buf[i-2] == '\n' &&
                buf[i-1] == '\r' && buf[i] == '\n') {
                hend = i + 1;
                break;
            }
        }
        if (hend < 0) {
            for (size_t i = 1; i < buf.size(); i++) {
                if (buf[i-1] == '\n' && buf[i] == '\n') {
                    hend = i + 1;
                    break;
                }
            }
        }
    }
    if (hend < 0) return 400;

    // Parse request line.
    size_t line_end = buf.find('\n');
    if (line_end == std::string::npos) return 400;
    std::string line = buf.substr(0, line_end);
    if (!line.empty() && line.back() == '\r') line.pop_back();

    // "METHOD /path HTTP/1.1"
    size_t sp1 = line.find(' ');
    size_t sp2 = line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return 400;
    out.method = line.substr(0, sp1);
    out.path = line.substr(sp1 + 1, sp2 - sp1 - 1);

    // Separate query string from path.
    std::string query_string;
    size_t q = out.path.find('?');
    if (q != std::string::npos) {
        query_string = out.path.substr(q + 1);
        out.path = out.path.substr(0, q);
    }
    out.query = std::move(query_string);

    // Find Content-Length.
    long content_length = 0;
    {
        std::string headers = buf.substr(0, hend);
        std::string lower_headers = headers;
        std::transform(lower_headers.begin(), lower_headers.end(),
                       lower_headers.begin(), ::tolower);
        const size_t ua_pos = lower_headers.find("\r\nuser-agent:");
        if (ua_pos != std::string::npos) {
            size_t start = ua_pos + 13;
            while (start < headers.size() && headers[start] == ' ') ++start;
            const size_t end = headers.find("\r\n", start);
            out.user_agent = headers.substr(start, end == std::string::npos ? std::string::npos : end - start);
        }
        const size_t bg_pos = lower_headers.find("\nx-lucebox-background:");
        if (bg_pos != std::string::npos) {
            size_t start = bg_pos + 22;
            while (start < lower_headers.size() &&
                   (lower_headers[start] == ' ' || lower_headers[start] == '\t')) ++start;
            size_t end = lower_headers.find('\n', start);
            std::string val = lower_headers.substr(
                start, end == std::string::npos ? std::string::npos : end - start);
            while (!val.empty() &&
                   (val.back() == ' ' || val.back() == '\t' || val.back() == '\r')) val.pop_back();
            out.background = (val == "1" || val == "true" || val == "yes");
        }
        size_t cl_pos = lower_headers.find("content-length:");
        if (cl_pos != std::string::npos) {
            size_t val_start = cl_pos + 15;
            while (val_start < lower_headers.size() &&
                   lower_headers[val_start] == ' ') val_start++;
            content_length = std::strtol(headers.c_str() + val_start, nullptr, 10);
        }
    }

    if (content_length < 0 || content_length > 64 * 1024 * 1024) return 400;

    // Read body.
    const auto body_limit = Clock::now() + std::chrono::milliseconds(lim.body_total_ms);
    while ((ssize_t)buf.size() < hend + content_length) {
        ssize_t n = receive(tmp, sizeof(tmp), body_limit, lim.body_idle_ms);
        if (n <= 0) return fail();
        buf.append(tmp, n);
    }

    out.body = buf.substr(hend, content_length);
    return 0;
}

bool HttpServer::send_all(SocketHandle fd, const void * data, size_t len) {
    const char * p = (const char *)data;
    size_t sent = 0;
    // Stall deadline resets on each successful write (ds4 pattern).
    const std::chrono::seconds stall(config_.client_stall_s);
    auto deadline = std::chrono::steady_clock::now() + stall;
    while (sent < len) {
        auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (remaining <= 0) return false;  // stall timeout

        struct pollfd pfd = {fd, POLLOUT, 0};
        int timeout = remaining > 50 ? 50 : (int)remaining;
        int ret;
        do {
            ret = poll(&pfd, 1, timeout);
        } while (ret < 0 && sock_is_eintr(sock_errno()));
        if (ret < 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return false;
        if (ret == 0) continue;  // poll timeout, retry until deadline

        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (sock_is_eintr(sock_errno())) continue;
            if (sock_is_eagain(sock_errno())) continue;
            return false;  // EPIPE, ECONNRESET, etc.
        }
        sent += n;
        deadline = std::chrono::steady_clock::now() + stall;
    }
    return true;
}

bool HttpServer::send_job_bytes(
        ServerJob * job, const void * data, size_t len) {
    std::lock_guard<std::mutex> lock(job->write_mu);
    if (job->client_disconnected.load(std::memory_order_acquire)) {
        return false;
    }
    // A heartbeat may have made a short write on the previous monitor tick.
    // Finish that comment before writing an SSE data frame so their bytes
    // cannot be interleaved on the stream.
    if (job->heartbeat_offset > 0) {
        constexpr size_t heartbeat_size = sizeof(kSseHeartbeat) - 1;
        if (!send_all(job->fd, kSseHeartbeat + job->heartbeat_offset,
                      heartbeat_size - job->heartbeat_offset)) {
            job->heartbeat_offset = 0;
            job->client_disconnected.store(true, std::memory_order_release);
            return false;
        }
        job->heartbeat_offset = 0;
    }
    if (!send_all(job->fd, data, len)) {
        job->client_disconnected.store(true, std::memory_order_release);
        return false;
    }
    job->last_stream_write = std::chrono::steady_clock::now();
    return true;
}

void HttpServer::start_job_stream(ServerJob * job) {
    std::lock_guard<std::mutex> lock(job->write_mu);
    if (job->client_disconnected.load(std::memory_order_acquire)) return;
    job->stream_ready = true;
    job->heartbeat_offset = 0;
    job->last_stream_write = std::chrono::steady_clock::now();
}

void HttpServer::stop_job_stream(
        ServerJob * job, ClientSendBuffer * pending_output) {
    std::lock_guard<std::mutex> lock(job->write_mu);
    job->stream_ready = false;
    if (pending_output && job->heartbeat_offset > 0) {
        constexpr size_t heartbeat_size = sizeof(kSseHeartbeat) - 1;
        pending_output->append(std::string_view(
            kSseHeartbeat + job->heartbeat_offset,
            heartbeat_size - job->heartbeat_offset));
        job->heartbeat_offset = 0;
    }
}

void HttpServer::maybe_send_job_heartbeat(
        ServerJob * job, bool peer_read_closed) {
    std::lock_guard<std::mutex> lock(job->write_mu);
    if (!job->stream_ready ||
        job->client_disconnected.load(std::memory_order_acquire)) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const auto heartbeat_interval =
        peer_read_closed ? kReadClosedProbeInterval : kSseHeartbeatInterval;
    if (now - job->last_stream_write < heartbeat_interval) {
        return;
    }

    // The scheduler also takes write_mu when it switches from prefill
    // heartbeats to buffered token output.  Never hold that shared mutex
    // across send_all()'s stall window.
    const auto result = http_detail::try_send_sse_heartbeat(
        job->fd, job->heartbeat_offset);
    if (result == http_detail::HeartbeatSendResult::Disconnected) {
        job->client_disconnected.store(true, std::memory_order_release);
        return;
    }
    if (result == http_detail::HeartbeatSendResult::Retry) return;
    job->last_stream_write = now;
}

std::string HttpServer::format_http_response(
        int status, const std::string & content_type,
        const std::string & body, const std::string & extra_headers) {
    const char * reason = "OK";
    switch (status) {
        case 200: reason = "OK"; break;
        case 204: reason = "No Content"; break;
        case 400: reason = "Bad Request"; break;
        case 404: reason = "Not Found"; break;
        case 405: reason = "Method Not Allowed"; break;
        case 408: reason = "Request Timeout"; break;
        case 413: reason = "Payload Too Large"; break;
        case 500: reason = "Internal Server Error"; break;
        case 503: reason = "Service Unavailable"; break;
    }
    std::string header = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
    if (config_.enable_cors) {
        header += "Access-Control-Allow-Origin: *\r\n"
                  "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                  "Access-Control-Allow-Headers: *\r\n";
    }
    if (!content_type.empty()) {
        header += "Content-Type: " + content_type + "\r\n";
    }
    header += extra_headers;
    header += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    header += "Connection: close\r\n\r\n";
    header += body;
    return header;
}

bool HttpServer::send_response(
        SocketHandle fd, int status, const std::string & content_type,
        const std::string & body, const std::string & extra_headers) {
    const std::string payload =
        format_http_response(status, content_type, body, extra_headers);
    if (status == 503 && stopping_.load()) {
        // Reject unstarted requests without delaying shutdown for a stalled
        // reader. Active native requests keep the normal send/drain path;
        // the socket closes when its handler returns.
        sock_set_nonblock(fd);
        ClientSendBuffer pending;
        pending.append(payload);
        return pending.flush(fd) && pending.empty();
    }
    return send_all(fd, payload.data(), payload.size());
}

bool HttpServer::send_error(
        SocketHandle fd, int status, const std::string & message) {
    json err = {{"error", {{"message", message}, {"type", "invalid_request_error"}}}};
    return send_response(fd, status, "application/json", wire_json(err) + "\n");
}

void HttpServer::send_queue_full(SocketHandle fd, const ParsedRequest & req) {
    // 503 as for the engine's other capacity refusals (a full routing queue,
    // a full image gate): the server is at capacity whoever asks, where 429
    // would tell one client it sent too much. A streaming request gets it
    // too: no stream has started.
    const ResponseError error = ResponseError::unavailable(
        "queue_full",
        "the server's slots and its queue of " + std::to_string(config_.queue_limit) +
        " are full; retry later");
    std::fprintf(stderr, "[server] refused %s: %s\n",
                 req.response_id.c_str(), error.message.c_str());
    send_response(fd, response_error_http_status(error), "application/json",
                  wire_json(build_error_response(req.format, error, req.response_id)) + "\n",
                  "Retry-After: " + std::to_string(kQueueFullRetryAfterSeconds) + "\r\n");
}

std::string HttpServer::format_sse_headers() const {
    std::string header = "HTTP/1.1 200 OK\r\n";
    if (config_.enable_cors) {
        header += "Access-Control-Allow-Origin: *\r\n";
    }
    header += "Content-Type: text/event-stream\r\n"
              "Cache-Control: no-cache\r\n"
              "Connection: keep-alive\r\n\r\n";
    return header;
}

bool HttpServer::send_sse_headers(ServerJob * job) {
    const std::string header = format_sse_headers();
    return send_job_bytes(job, header.data(), header.size());
}

}  // namespace luce::common

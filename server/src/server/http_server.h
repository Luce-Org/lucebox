// HTTP server infrastructure for luce::common native server.
//
// Ported from ds4_server.c's socket/threading/HTTP layer, converted to C++.
// Architecture:
//   - Main thread: listen + accept
//   - Per-client thread: parse HTTP request, enqueue job, wait for completion
//   - LuceEngine execution thread: run the selected backend serving loop
//
// Client disconnect detection: the client thread watches the socket while the
// worker generates, and streaming writes provide a second failure signal.
// Heartbeat comments keep long prefill phases alive through HTTP clients with
// body-idle timeouts.

#pragma once

#include "socket_handle.h"
#include "client_send_buffer.h"
#include "common/model_backend.h"
#include "common/model_capabilities.h"
#include "common/lora_spec.h"
#include "common/batching/paged_kv_offload.h"
#include "common/output_constraint.h"
#include "common/spec_acceptance.h"
#include "tokenizer.h"
#include "common/kv/shared_prefixes.h"
#include "chat_template.h"
#include "chat_codec.h"
#include "tool_memory.h"
#include "tool_checks.h"
#include "common/kv/prefix_cache.h"
#include "common/kv/disk_prefix_cache.h"
#include "common/kv/kv_cache.h"
#include "api_types.h"
#include "placement/draft_residency.h"
#include "placement/remote_draft_config.h"
#include "common/pflash_drafter_ipc.h"
#include "model_card.h"
#include "adaptive_keep_ratio.h"
#include "server_status.h"
#include "engine_load.h"
#include "sse_emitter.h"
#include "pflash_unified.h"
#include "pflash/pflash_selection.h"
#include <nlohmann/json.hpp>
#include "swap_group.h"
#include <memory>

#include <atomic>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace luce::engine {
class LuceEngine;
}

namespace luce::common {

using json = nlohmann::json;

// ─── Forward declarations ───────────────────────────────────────────────
struct ServerJob;

// Admission feedback is returned before any response bytes or model compute.
enum class RoutingAdmission { handled, busy, unfit };

namespace http_detail {
// Non-consuming peer-state probe used by the client-thread job monitor.
// A read half-close is not a disconnect: HTTP clients may finish writing a
// request and continue reading its response. Public for model-free tests.
enum class PeerSocketState {
    Connected,
    ReadClosed,
    Disconnected,
};
PeerSocketState inspect_peer_socket(SocketHandle fd);

// Incrementally inspect complete SSE lines for the terminal data event.
// `partial_line` carries an unterminated line across transport chunks.
bool sse_chunk_has_done(std::string & partial_line,
                        const char * data, size_t size);

// Advance one heartbeat on an already-nonblocking job socket without waiting
// for writability. `offset` preserves a partial write across monitor ticks.
// Public for the model-free socket regression test.
enum class HeartbeatSendResult {
    Complete,
    Retry,
    Disconnected,
};
HeartbeatSendResult try_send_sse_heartbeat(SocketHandle fd, size_t & offset);
}

// ─── Server configuration ───────────────────────────────────────────────
// Deadlines for reading one HTTP request (milliseconds). Fields exist so a
// test can run them in under a second; the defaults are the production values.
struct HttpReadLimits {
    int first_byte_ms = 60000;     // connect -> first request byte (idle connections)
    int header_ms     = 60000;     // first byte -> complete headers
    int body_idle_ms  = 60000;     // no body bytes for this long
    int body_total_ms = 600000;    // headers complete -> full body
};

struct ServerConfig {
    HttpReadLimits http_read;
    std::string host        = "0.0.0.0";
    int         port        = 8080;
    int         max_tokens  = 4096;     // default max output tokens (legacy alias for default_max_tokens)
    int         routing_queue_limit = 32; // waiting auto requests across the listener
    // --queue-limit: the requests that may wait for this model while every
    // slot is taken; past it a request is refused with 503 before it is
    // tokenized. Negative: no limit.
    int         queue_limit = -1;
    int         client_stall_s = 30;     // drop a client that reads nothing for this long
    int         max_ctx     = 0;        // 0 = use backend's DevicePlacement default (8192)
    bool        enable_cors = true;
    std::string model_name  = "luce";
    // --swap-group <dir>: servers that share GPUs take turns on them (docs/specs/model-swap.md).
    std::string swap_group_dir;
    // --swap-start released: after loading, release the GPUs a peer may need (keeping what never conflicts).
    bool        swap_start_released = false;
    // The RAM prefix budget was sized automatically (resolve_prefix_cache_budget), so a swap-group member may
    // resize it as the memory available changes.
    bool        prefix_cache_budget_auto = false;
    int         prefix_cache_cap = 32;  // prefix cache slots (0 disables)
    // Minimum tokens required before an unforced inline prefix snapshot is
    // captured. 0 disables the floor (luce_server sets SharedPrefixes::kMinTokens
    // = 512; LUCE_PC_MIN_CAPTURE_TOKENS overrides at runtime).
    int         min_prefix_capture_tokens = 0;
    // Resident system-memory budget for single-sequence prefix snapshots.
    // kPrefixCacheBudgetAuto sizes it from the backend's snapshot size at
    // its full context; zero means unlimited.
    static constexpr size_t kPrefixCacheBudgetAuto = (size_t)-1;
    static constexpr size_t kConcurrentPrefixBudgetFloor = (size_t)4 * 1024 * 1024 * 1024;
    size_t      prefix_cache_max_bytes = kPrefixCacheBudgetAuto;
    // Resident system-memory budget for copied paged checkpoints. The
    // scheduler enforces it only when concurrent prefix storage is
    // active. kPrefixCacheBudgetAuto sizes it when the scheduler starts, from
    // the slot count and the batch engine's checkpoint size at --max-ctx
    // (at least kConcurrentPrefixBudgetFloor); zero means unlimited.
    size_t      concurrent_prefix_cache_max_bytes = kPrefixCacheBudgetAuto;
    bool        concurrent_prefix_cache = false;
    int         prefill_cache_cap = 0;  // full-prompt/prefill cache slots (0 disables)
    // Replay a generated tool-call turn the next request renders with other
    // tokens, so the prefix cache still extends through it. The launch turns
    // it on wherever it can run (resolve_agent_turn_cache).
    bool        agent_turn_cache = false;
    // Tool-use checks on OpenAI chat requests with tools (tool_checks.h).
    // A request turns them off or on with "tool_checks": false / true.
    bool        tool_checks = true;

    // Shared prefixes (kv/shared_prefixes.h): --shared-prefix auto|freeze|off.
    // The ring size and minimum prefix are constants; LUCE_PPP=0,
    // LUCE_PPP_LCP_WINDOW and LUCE_PPP_MIN_PIN_TOKENS still set them for one
    // release, with a warning.
    SharedPrefixMode shared_prefix = SharedPrefixMode::learn;
    int         shared_prefix_ring = SharedPrefixes::kRingSize;
    int         shared_prefix_min_tokens = SharedPrefixes::kMinTokens;
    // Idle time before the concurrent path warms a pin (a client
    // reconnecting right after a restart comes first). Tests set 0.
    int         shared_prefix_warm_grace_ms = 5000;
    // The opt-in DiffPin rewrite (docs/PIN_FRIENDLY_PROMPT.md), needs the
    // shared prefixes on. Env: LUCE_PPP_REARRANGE=0|1, LUCE_PPP_MAX_EPHEMERAL=N.
    bool        ppp_rearrange = false;
    int         ppp_max_ephemeral_tokens = 256;  // diff hunk relocate cap

    // Thinking-budget v2. Applied when a request opts in via
    // `thinking: {type: "enabled"}` or `reasoning: {effort: ...}`.
    // think_max_tokens caps phase-1 reasoning generation; the combined
    // (reasoning + content) cap is the request's max_tokens, defaulting
    // to default_max_tokens when omitted. The defaults below are the
    // hard fallback (antirez/ds4 ds4_eval.c reference values); at startup
    // server_main may raise them by loading share/model_cards/<name>.json
    // when a sidecar matches the loaded model. CLI flags override both.
    // See docs/specs/thinking-budget.md §3 for resolution order.
    int         think_max_tokens    = 15488;  // = default_max_tokens - hard_limit_reply_budget
    int         default_max_tokens  = 16000;
    // Maximum combined output cap admitted when a request explicitly passes
    // max_tokens or selects a complex reasoning.effort tier (x-high / max)
    // backed by a card's complex_problem_max_tokens (e.g. 81920 on Qwen4-35B).
    // 0 means unset (fall back to default_max_tokens); any positive value is
    // authoritative, including when max_ctx < default_max_tokens.
    int         max_output_tokens_ceiling = 0;

    int effective_max_output_ceiling() const {
        return max_output_tokens_ceiling > 0
            ? max_output_tokens_ceiling
            : default_max_tokens;
    }
    // Level 2 force-close (in-process, KV-continuous). When > 0 AND the
    // request opted into thinking, the backend's AR decode overrides
    // the next sampled token with `</think>` once (n_gen - committed)
    // <= hard_limit_reply_budget. 0 disables the hook.
    //
    // Default 4096. The original 512 came from ds4_eval.c, which sized
    // for DeepSeek-V4-flash's terse style. For most models that's far
    // too small — Qwen3.6 restates work after `</think>` (needs ~4k);
    // Gemma 4 after the channel-thought force-close + transition cue
    // writes a clean coordinate-geometry proof for AIME (~2-4k tokens).
    // Without priors on a specific model, 4096 is the safer default
    // — bench results from gemma4-26b-thinking-control-2026-05-25
    // showed every force-closed thinking probe getting truncated
    // mid-answer at 512 reply tokens.
    int         hard_limit_reply_budget = 4096;

    // Token IDs resolved at server startup for the model's </think>
    // close-tag sequence. Single special token for Qwen3.6 (id 248069);
    // multiple tokens for DeepSeek/laguna ([1718, 37947, 32]). When
    // non-empty, used as BudgetHook.close_token_ids. server_main
    // populates this from the tokenizer after loading; HttpServer just
    // forwards into GenerateRequest.budget_hook when thinking is opted in.
    std::vector<int32_t> think_close_token_ids;
    // The bare end-of-thinking marker, used as BudgetHook.marker_token_ids
    // so the hook stops once the model closes thinking on its own.
    std::vector<int32_t> think_marker_token_ids;
    // The opening thinking marker (e.g. `[THINK]` for NemoChonk), forwarded
    // into BudgetHook.open_token_ids when the prompt did not start inside an
    // open thinking block.
    std::vector<int32_t> think_open_token_ids;

    // Phase-1 budgets per `reasoning.effort` tier (spec §4.2). Selected
    // by the request parser when `reasoning.effort` is present. Each
    // value is capped at `max_ctx - hard_limit_reply_budget` at startup.
    // Populated by server_main from the resolved model card; CLI flags
    // (--reasoning-effort-<tier>) override individual tiers.
    EffortTiers effort_tiers;

    // Server-level default reasoning effort (--reasoning-effort <tier>):
    // "none", "low", "medium", "high", "x-high", or "max". Empty leaves
    // reasoning at the model/request default. Never overrides a request that
    // specifies its own reasoning or thinking control.
    std::string default_reasoning_effort;

    static bool is_valid_reasoning_effort(const std::string & value) {
        return value == "none" || value == "low" || value == "medium" ||
               value == "high" || value == "x-high" || value == "max";
    }

    // Sampler defaults from the model card (spec §3.3). Used to fill
    // values the request body did not specify. has_* fields distinguish
    // "card supplied a value" from "C++ default". HttpServer reads these
    // in the request parser; CLI does not currently override.
    SamplingDefaults sampler_defaults;

    // Sampler defaults for requests whose final thinking state is OFF
    // (model card's `sampling_no_thinking`, spec §3.3). has_* fields are
    // all false when the card doesn't define the block; omitted request
    // fields then keep falling back to `sampler_defaults` above, matching
    // pre-existing behaviour. Only applied once the request's final
    // thinking state is known — see apply_no_thinking_sampler_defaults.
    SamplingDefaults sampler_defaults_no_thinking;

    // Operator-facing tag for the startup banner: e.g.
    // "share/model_cards/qwen3.6-27b.json", "family:qwen35", "hard-fallback".
    // Surfaced at /props.budget_envelope.model_card_source per
    // docs/specs/props-endpoint.md §4.2.
    std::string model_card_source_label;

    // Cached on startup by server_main after resolve_model_card. Null
    // (`.is_null()` returns true) when family or hard fallback was used.
    // Exposed verbatim under /props.model_card; validates against
    // share/model_cards/_schema.json. See docs/specs/props-endpoint.md
    // §4.9 and docs/specs/model-cards.md.
    nlohmann::json model_card_json = nullptr;

    // /props introspection inputs — captured at startup by server_main so
    // the /props handler doesn't need to crack open BackendArgs or env.
    // /props.kvflash: set by server_main from --kvflash; recall is on when the mode is not empty.
    bool        kvflash_enabled         = false;
    int         kvflash_pool_tokens     = 0;       // 0 = off or "auto" (sized by the backend)
    int         kvflash_per_slot_tokens = 0;       // resolved per-slot resident budget
    int         kvflash_think_rewind    = 0;       // Snapshot TF-Rewind preamble tokens (0 = off)
    int         kvflash_scorer_gpu      = -1;      // GPU running Mode 5 drafter scorer (-1 = none/target)
    std::string kvflash_recall_mode;               // launch_profiles.h kvflash_recall_mode
    std::string arch;                  // detected model arch (qwen35/36, laguna, gemma4, ...)
    std::string model_path;            // bargs.model_path
    std::string draft_path;            // bargs.draft_path (empty if no draft)
    std::vector<LoraAdapterSpec> loras; // active --lora adapters (empty if none)
    std::vector<std::array<uint8_t, 20>> lora_digests; // startup SHA-1 digests from backend
    std::string ple_path;              // bargs.ple_path (empty if embedded in model shards)
    std::string ds4_router_bias_path;       // effective --ds4-router-bias path (affects KV state)
    std::string ds4_protected_experts_path; // effective --ds4-protected-experts path (affects KV state)
    // Backend-pinned canonical SHA-1 digest of immutable DS4 routing adjustments.
    std::optional<std::array<uint8_t, 20>> ds4_routing_digest;
    std::string tokenizer_id;          // tokenizer name from GGUF metadata (best-effort)
    std::string kv_cache_k;            // effective KV K type ("q4_0", "tq3_0", "f16", ...)
    std::string kv_cache_v;            // effective KV V type
    std::string runtime_backend;       // "cuda" | "hip" | "cpu"
    int         fa_window           = 0;
    int         ddtree_budget       = 0;
    bool        speculative_enabled = false;
    bool        image_input_enabled = false;
    // Maximum images accepted in one request (--max-request-images; 0 = unlimited).
    size_t      max_request_images  = MAX_REQUEST_IMAGES;
    bool        target_sharding     = false;
    // Prefill chunk size (bargs.chunk). Exposed at /props.runtime.chunk so
    // bench/snapshot tooling can capture the full server config — needed
    // because pre-c35a8a4 snapshots had no /props capture and post-hoc
    // forensics on which chunk was used are otherwise impossible. See
    // docs/specs/props-endpoint.md §4.5.
    int         chunk               = 0;
    // Resolved device placement strings (e.g. "auto:0", "cuda:0"). Sourced
    // from placement_device_name(bargs.device / bargs.draft_device) in
    // server_main after CLI parse.
    std::string target_device;
    std::string draft_device;
    // Idle-to-busy batching window. It is ignored by single-slot engines and
    // never delays an already decoding request.
    int admission_coalesce_ms = 20;
    // A request whose prompt starts with the prefix another admitted request
    // is about to checkpoint waits for that checkpoint instead of prefilling
    // the same tokens beside it (an agent's subagents share their system
    // prompt and tools). Only a prefix this many tokens past what the request
    // can already restore is worth the wait; zero turns the wait off.
    int shared_prefix_wait_min_tokens = 512;
    // Under continuous batching, thinking that has written one 64-token span
    // this many times is going round in circles (BudgetHook::loop_repeats)
    // and is closed like an exhausted thinking budget: greedy decoding
    // otherwise rewrites the same draft until the budget runs out. The
    // continuous-batching scheduler sets it on the hook; single-slot
    // decoders that build a ThinkingBudget from the request budget_hook
    // (e.g. Muse Glimmer) read it too. Off (zero) by default: like vLLM
    // and SGLang, the server does not rewrite what the model generates
    // unless asked to.
    int thinking_loop_repeats = 0;
    // Thermal hint for the box fan controller: GET /v1/lucebox/thermal is
    // always served; the file writer runs only when a path is set.
    std::string thermal_hint_file;
    int thermal_hint_interval_ms = 1000;
    // Auto resolves after all models load, before workers start. Zero disables.
    size_t decode_kv_offload_bytes = luce::common::kAutoKvOffloadBytes;

    // PFlash (speculative prefill compression)
    bool        pflash           = false;   // --pflash on: compress prompts from pflash_threshold tokens
    int         pflash_threshold = 32000;   // token count threshold for AUTO mode
    float       pflash_keep_ratio = 0.05f;  // fraction of tokens to keep
    std::string pflash_drafter_path;        // path to drafter GGUF (Qwen3.5-0.8B)
    int         pflash_drafter_gpu = 0;     // backend-local GPU for PFlash drafter
    bool        pflash_drafter_off_target = false; // drafter lives on a GPU distinct from target
    bool        pflash_remote_drafter = false; // use IPC drafter for mixed backends
    RemoteDraftConfig pflash_remote;        // IPC binary/work-dir for remote PFlash drafter
    bool        pflash_skip_park = false;   // skip park/unpark for >=32GB GPUs
    // Passthrough proxy — forward to upstream OpenAI-compatible server
    std::string pflash_upstream_base;      // e.g. "http://localhost:8080/v1"
    std::string pflash_upstream_key;       // Bearer token for upstream
    std::string pflash_upstream_model;     // model name in forwarded requests
    // Piecewise keep-ratio curve: (token_threshold, keep_ratio) sorted ascending.
    // If empty, uses pflash_keep_ratio as flat value.
    std::vector<std::pair<int, float>> pflash_curve;
    // Adaptive keep ratio from the reranker's sink-free effective token support;
    // on with the release profile unless the operator gives --prefill-keep-ratio
    // or --prefill-curve.
    bool        pflash_adaptive_keep = false;
    bool        lazy_draft      = false;   // legacy alias for request-scoped draft residency
    DraftResidencyPolicy draft_residency = DraftResidencyPolicy::Auto;

    // Disk prefix cache
    std::string disk_cache_dir;             // empty = disabled
    size_t      disk_cache_budget_mb = 131072; // max disk usage in MB (128 GB)
    int         disk_cache_min_tokens = 512; // only persist >= this many tokens
    // Disk session files keep their strict-prefix ancestors up to this many
    // tokens: the shared system/tools head (DiskPrefixCache::prune_ancestors).
    int         disk_cache_cold_max_tokens = 10240;
    double      disk_cache_ttl_hours = 72.0;  // delete files unused this long (0 = never)
    // Graceful shutdown writes the RAM snapshots to disk (one last
    // eviction) for at most this long; < 0 = no limit.
    double      disk_cache_shutdown_flush_s = 120.0;
    DiskPrefixCachePolicy disk_cache_policy;

    // Optional Jinja chat template (overrides the codec or built-in renderer
    // when non-empty).
    std::string chat_template_src;          // literal Jinja source (loaded from file)
    std::string chat_template_path;         // path it was loaded from (logged at startup)
    // Chat codec (chat_codec.h) rendering the model's official template to
    // tokens, e.g. "qwen3.8". Empty: chat_template_src, the built-in renderer, or the arch's codec when it has no built-in renderer.
    std::string chat_codec;
    // Model card's declared chat codec (retained even when --chat-template-file
    // overrides rendering, so request rules like reasoning_effort follow the model).
    std::string card_chat_codec;

    // Expert frequency tracking (--freq): print frequency analysis at shutdown.
    bool        freq_tracking = false;

    // Routing data collection (--collect-routing <path>): write binary per-token
    // routing data (hidden states + expert selections) for predictor training.
    std::string collect_routing_path;
};

namespace http_detail {

// Small policy helpers kept outside HttpServer so model-free unit tests use
// the same decisions as the request path.
float resolve_pflash_keep_ratio(float configured_ratio,
                                const std::string & session_id,
                                const HttpServerSessions & sessions);
// Validate configured selection, query and serving flags before loading models.
// Keeps the runtime defaults and clamping of valid integer overrides.
bool validate_pflash_environment(std::string & error);
// True when the last message other than a system note is a tool result.
// Agent clients append system notes (a context budget, reminders) after
// the tool results; those notes are append-only history too.
bool ends_with_tool_result(const std::vector<ChatMessage> & messages);
// Structured output. The format object a request asks its output to follow:
// response_format (chat completions), text.format (responses) or
// output_format (messages); null when it asks for none. Read from the body
// text as ordered JSON, so the grammar keeps the schema's property order.
nlohmann::ordered_json request_output_format(const std::string & body);
// The JSON schema a format object asks for. False with `error` set for an
// unsupported format type; true with a null schema for plain text.
bool output_format_schema(const nlohmann::ordered_json & format,
                          nlohmann::ordered_json & schema, std::string & error);
// Whether tool_choice obliges the reply to call a tool ("required", or a
// named function in any of the three APIs).
bool tool_choice_requires_call(const json & tool_choice);
// The grammar for a constrained reply: optional leading whitespace, then the
// schema's JSON (when a schema is given) or a tool call that starts with one
// of `tool_openers` (when given). `header` comes ahead of the JSON. Throws on a
// schema it cannot convert.
std::string output_constraint_grammar(const nlohmann::ordered_json & schema,
                                      const std::vector<std::string> & tool_openers,
                                      const std::string & header = {});
// Natural thinking-close marker text for `arch`, honoring a model-card override.
std::string default_thinking_marker(const std::string & arch,
                                    const std::string & card_marker = {});
// Resolve thinking-marker token IDs unconditionally (for output constraints and
// hooks), and level-2 force-close token IDs when hard_limit_reply_budget > 0.
// Returns the close text that was encoded when force-close is active.
std::string configure_thinking_markers(ServerConfig & config,
                                       const Tokenizer & tokenizer,
                                       const std::string & card_marker = {},
                                       const std::string & card_hint = {});
// True when the model's thinking boundary is represented by added/control tokens
// in `tokenizer` rather than ordinary BPE text pieces.
bool thinking_tags_are_tokens(const ServerConfig & config,
                              const Tokenizer & tokenizer,
                              const std::string & chat_codec_id = {});
// Populate OutputConstraint thinking-wait options for a request starting in thinking.
void configure_thinking_wait(OutputConstraint::Options & options,
                             const ServerConfig & config,
                             const Tokenizer & tokenizer,
                             const std::string & chat_codec_id = {});
bool canonical_turn_matches_checkpoint(
    const std::vector<int32_t> & prompt,
    const std::vector<int32_t> & completed_turn,
    int checkpoint);
bool canonical_assistant_content(
    const std::string & generation_prompt,
    const std::string & sentinel_rendered,
    const std::string & sentinel,
    const std::string & generated_text,
    std::string & content);

struct PflashQueryWindow {
    int end = -1;       // exclusive token offset in the rendered prompt
    int tokens = 0;     // width of the matching query suffix
    int trailing_trimmed = 0;  // query tokens dropped from its end to match

    bool valid() const { return end >= tokens && tokens > 0; }
};

struct PflashInstructionMessagePlan {
    std::vector<size_t> instruction_messages;
};

PflashInstructionMessagePlan plan_pflash_instruction_messages(
    const std::vector<ChatMessage> & messages);

// Sort and merge overlapping/adjacent mapped spans before selector validation.
std::vector<PFlashTokenSpan> canonicalize_pflash_token_spans(
    std::vector<PFlashTokenSpan> spans);


// Find the last sufficiently-specific suffix of the user query inside the
// rendered drafter-tokenized prompt. Public for model-free regression tests.
PflashQueryWindow find_pflash_query_window(
    const std::vector<int32_t> & prompt,
    const std::vector<int32_t> & query,
    int max_tokens = 8,
    int search_end = -1,
    int search_begin = 0,
    bool anchored = true);

PflashQueryWindow pflash_tail_query_window(
    const std::vector<int32_t> & prompt,
    int max_tokens,
    int query_end = -1,
    int query_begin = 0) noexcept;

// Map the last occurrence of `needle` inside the decoded token text of
// `prompt[begin, end)` to the token span covering it. Searching the joined
// per-token text (not a standalone encoding of `needle`) keeps the mapping
// correct at BPE boundary merges: a token that spans the needle's first or
// last character (e.g. " What" after "Question:") is included in the span.
// Returns {-1, -1} when the needle is absent or the range is invalid.
PFlashTokenSpan pflash_decoded_text_span(
    const Tokenizer & tokenizer,
    const std::vector<int32_t> & prompt,
    int begin,
    int end,
    const std::string & needle);

// The chat turn the scorer query comes from, located by the model's own
// chat control markers in the rendered prompt rather than message
// bookkeeping: the latest user turn (tool output wrapped in a user turn does
// not count), else the latest turn with content. An assistant turn left open
// at the prompt end is the generation prompt -- whatever think or channel
// prefix the template adds to it -- and never a candidate.
// ``role_begin`` is the marker opening the turn (the header to pin);
// ``content_begin`` skips the role-name line ("<|im_start|>user\n") when the
// family uses generic role markers; ``content_end`` sits before the turn's
// closing marker. Both trim the whitespace the template wraps content in.
// ``turn_end`` sits past that closing marker; ``generation_begin`` is the
// generation prompt's marker (the prompt end when there is none);
// ``later_turns`` says assistant or tool turns sit between the two.
// Offsets are token indices in ``prompt``'s own vocabulary. ``markers`` were
// resolved on ``marker_tokenizer`` (the target model's); its marker strings
// are searched in the decoded prompt text, so a drafter whose vocabulary
// lacks the control tokens still maps correctly. Invalid when the prompt
// carries no chat markers.
struct PflashChatTurn {
    int role_begin = -1;
    int content_begin = -1;
    int content_end = -1;
    int turn_end = -1;
    std::string role;       // "user", "assistant", "system", "tool", ...
    bool headerless = false; // implicit turn with no opening role marker (Mistral 5 assistant)
};

struct PflashChatTurnSpan {
    int role_begin = -1;
    int content_begin = -1;
    int content_end = -1;
    int turn_end = -1;
    int generation_begin = -1;
    // Byte offset of the generation prompt start in the decoded prompt text,
    // or npos when unset. Lets apply_unified_view resolve the target tail
    // exactly even when a drafter merges "|><|" across "<|eot|><|start|>".
    size_t generation_byte = std::string::npos;
    bool later_turns = false;
    // Every turn before the generation prompt, in order; ``query_turn``
    // indexes the one above. Tool output wrapped in a user turn has role
    // "tool".
    std::vector<PflashChatTurn> turns;
    int query_turn = -1;

    bool valid() const {
        return content_begin >= 0 && content_end > content_begin;
    }
    // The prompt ends at its last turn's closing marker with no generation
    // prompt after it (Inkling 2), so ``generation_begin`` is the prompt end.
    bool ends_at_closed_turn(int prompt_end) const {
        return valid() && generation_begin == prompt_end && !turns.empty() &&
               turns.back().turn_end == prompt_end && turns.back().content_end > 0 &&
               turns.back().content_end < prompt_end;
    }
};

PflashChatTurnSpan pflash_chat_query_turn(
    const Tokenizer & marker_tokenizer,
    const ChatMarkers & markers,
    const Tokenizer & tokenizer,
    const std::vector<int32_t> & prompt);

// The tokens whose character extent [token_begin[t], token_begin[t+1]) overlaps [begin, end) (the last token ends
// at ``text_size``); {0, 0} when the range is empty.
PFlashTokenSpan pflash_char_span_tokens(
    const std::vector<size_t> & token_begin, size_t text_size, size_t begin, size_t end);

std::string pflash_token_fingerprint(
    const std::vector<int32_t> & ids);

// Tokens the strict selector keeps whatever their score, counted the way it
// charges them: every fixed chunk overlapping the query window or a kept span
// and, with ``query_suffix_structural``, every chunk after the query. Probe
// segments cut exactly at those edges, so this is an upper bound for them.
int pflash_kept_tokens(
    int input_tokens,
    int chunk_size,
    int query_begin,
    int query_end,
    const std::vector<PFlashTokenSpan> & kept_spans,
    bool query_suffix_structural) noexcept;
// The keep ratio that spends ``keep_ratio`` on the droppable tokens only:
// (kept + keep_ratio * (input - kept) + 1) / input, capped at 1.
double pflash_effective_keep_ratio(
    int input_tokens, int kept_tokens, double keep_ratio) noexcept;

// PFlash failure policy (user decision D5, 9 Oct 2026). When compression of a
// prompt fails at runtime (non-finite scores, scorer / probe / selection or
// mapping errors), the request is served uncompressed -- if the raw prompt
// passes the same admission an uncompressed request gets (max_ctx with the
// reply budget) -- and the fallback is recorded (log line, view-trace record,
// usage.timings.pflash.pflash_fallback, /props counters). PFLASH_FAIL_CLOSED=1
// restores the previous behaviour: the request fails with the PFlash error.
// Configuration and request-contract errors never fall back.
struct PflashFallbackDecision {
    bool fallback = false;
    // Why the fallback was not taken: "fail_closed", "config_error" or
    // "raw_exceeds_max_ctx"; empty when ``fallback``.
    std::string refused;
};
bool pflash_fail_closed_from_env() noexcept;
// Short machine-readable reason for a PFlash error string (and the backend's
// last error, when the drafter reported one): "nonfinite_scores",
// "compress_failed", "ceiling_exceeded", "mapping_failed", "remote_drafter",
// "selection_failed" or "other".
std::string pflash_failure_reason(const std::string & error,
                                  const std::string & detail);
bool pflash_failure_is_config_error(const std::string & error);
PflashFallbackDecision pflash_fallback_decision(
    const std::string & error, bool fail_closed, int raw_prompt_tokens,
    int max_output, int max_ctx);

// Tool activity: the request defines tools, or its history carries an
// assistant tool call or a tool result (normalized messages, any API format).
bool pflash_has_tool_activity(const json & tools,
                              const std::vector<ChatMessage> & messages) noexcept;
// The restorable prefix PFlash admission counts: the RAM prefix snapshot, or
// the deepest entry of the disk session cache when that cache is on and holds
// more (a restarted server, or a session written out on eviction). Ties go to
// RAM. With the disk cache off it is the RAM prefix, and ``source`` is "ram"
// (or "none" when nothing is cached).
struct PflashRestorablePrefix {
    int tokens = 0;
    const char * source = "none";
};
PflashRestorablePrefix pflash_restorable_prefix(
    int ram_tokens, bool disk_enabled, int disk_tokens) noexcept;
// Tokens of the canonical ``spans`` inside [begin, end).
int pflash_span_tokens_within(
    const std::vector<PFlashTokenSpan> & spans, int begin, int end) noexcept;
// [0, n) minus the canonical ``spans``.
std::vector<PFlashTokenSpan> pflash_complement_token_spans(
    const std::vector<PFlashTokenSpan> & spans, int n);
}  // namespace http_detail

// ─── Parsed request ─────────────────────────────────────────────────────

struct ParsedRequest {
    ApiFormat                  format = ApiFormat::OPENAI_CHAT;
    std::vector<int32_t>      prompt_tokens;  // tokenized prompt
    ImagePromptHandle         images;
    std::string               rendered_prompt;
    // With a chat codec, the turn-memory key of the turn generated after the
    // prompt (RenderedPrompt::context).
    std::string               prompt_context;
    int                       max_output   = 4096;
    bool                      max_output_from_client = false;  // else the card's default
    bool                      routed       = false;            // router admission path (keep client-sized reply whole)
    bool                      stream       = true;
    SamplerCfg                sampler;
    std::string               model;
    // Tool definitions (stored as JSON for response formatting)
    json                      tools;
    // The same definitions in the client's key order, for the prompt.
    nlohmann::ordered_json    ordered_tools;
    // Tool choice constraint (stored for hint generation)
    json                      tool_choice;
    // The reply carried tool-call syntax that produced no callable call, so
    // the text was dropped instead of sent. Tool checks re-ask once on this.
    // A shared target, because the worker that builds the response owns a
    // copy of this request.
    std::shared_ptr<bool>     dropped_tool_call_out;
    std::shared_ptr<std::vector<std::string>> dropped_tool_names_out;
    // Populated from SseEmitter::tool_calls() on local execution so
    // inner_chat_completion uses the emitter's exact finalized calls instead
    // of guessing completion from streamed SSE deltas.
    std::shared_ptr<std::vector<ToolCall>> finalized_tool_calls_out;
    std::shared_ptr<bool>     finalized_tool_calls_set;
    // A tool-checks pass (tool_checks.h): its reply keeps the tool calls the
    // model makes under tool_choice "none", so the checks can retry.
    bool                      tool_checks_pass = false;
    // A tool-checks pass that adds a note after the model's reply
    // (tool_checks::with_note). The client never sends that conversation
    // back, so the pass keeps no checkpoint and no generated turn of it.
    bool                      tool_checks_note = false;
    // Overflow context pruning (context_prune.h) rewrote prompt_tokens relative
    // to req.messages; agent-turn replay must not re-render raw req.messages.
    bool                      context_pruned = false;
    // A tool-checks pass waits in its request's place among the waiting,
    // held from the --queue-limit gate (EngineLoad). Null otherwise.
    EngineLoad::Place *       tool_checks_place = nullptr;
    // Original messages (for response formatting)
    json                      messages;
    // Original request body (for upstream proxy forwarding)
    json                      raw_body;
    // Structured output format (http_detail::request_output_format), null
    // when the request asks for none.
    nlohmann::ordered_json    output_format;
    // Custom GBNF grammar string (from "grammar" field, extra_body, or response_format)
    std::string               custom_grammar;
    bool                      has_custom_grammar = false;
    // Response ID
    std::string               response_id;
    // Thinking/reasoning state
    bool                      thinking_enabled = true;
    bool                      started_in_thinking = false;
    // Normalized model-facing effort. DeepSeek V4 officially defines low,
    // high, and max; high and max select distinct prompt prefixes.
    std::string               reasoning_effort;
    // True when the request opted in to the thinking-budget envelope via
    // thinking.type="enabled" or an explicit reasoning effort. Distinct from
    // thinking_enabled, which is the final template-rendering state after
    // overrides. Bare chat-template toggles remain renderer-only. When true,
    // the response includes a `finish_details` block.
    bool                      thinking_opt_in = false;
    // True when thinking was disabled on a native codec that cannot suppress
    // thinking (e.g. NemoChonk): keeps the force-close guard active without
    // capping total output below max_output.
    bool                      thinking_unbounded_total = false;
    // A reply that begins with JSON is the answer: response_format asks for it,
    // or a client's grammar describes it and no tool can be called.
    bool                      json_answer = false;
    // True when apply_request_reasoning applied config.default_reasoning_effort.
    bool                      default_reasoning_applied = false;
    // Per-request thinking-budget envelope (spec §4). Populated from
    // `thinking.budget_tokens` and `thinking.reply_budget`, or selected
    // from server-configured effort tiers when `reasoning.effort` is set.
    // -1 = not set; the server falls back to its global think_max_tokens /
    // hard_limit_reply_budget. Values are already clamped to those ceilings.
    int                       per_req_phase1_cap   = -1;
    int                       per_req_reply_budget = -1;
    // `preserve_thinking` from `chat_template_kwargs` (`drop_thinking` for
    // DeepSeek), for the codec and the Jinja template alike. -1 = not set
    // (the template's default: Qwen3.8 keeps earlier thinking, Qwen3.6
    // drops it), 0 = drop, 1 = keep earlier assistant turns' <think>.
    int                       preserve_thinking = -1;
    // Stop sequences (OpenAI "stop" + Anthropic "stop_sequences")
    std::vector<std::string>  stop_sequences;
    // Bandit: per-session adaptive keep_ratio opt-in
    std::string               session_id;
    // The client: the User-Agent's product token (e.g. "claude-cli").
    std::string               client;
    std::string               pflash_query;   // explicit scorer query text (optional request field)
    // Literal strings inside the boundary message that must survive
    // compression (e.g. an answer-format directive embedded in a user
    // message). Each occurrence is mapped and retained as a mandatory span.
    std::vector<std::string>  pflash_required;
    DiskPrefixCachePolicy     disk_cache_policy;
    // PPP: stable pin cut for tool-heavy requests (0 = use default boundary).
    int                       pin_end_token = 0;
    // The prompt ends with tool results: an agent's step, which clients only
    // append to.
    bool                      ends_with_tool_result = false;
    // Concurrent serving: the restorable prefix of prompt_tokens (target
    // tokens) the scheduler measured before it handed the request to the
    // PFlash thread, which never reads the prefix cache. Empty = not measured.
    std::optional<http_detail::PflashRestorablePrefix> pflash_cached_prefix;
    // The client prompt's size when prompt_tokens holds the compressed
    // prompt the concurrent scheduler serves; -1: prompt_tokens is the
    // client's. usage.prompt_tokens reports it (usage_prompt_tokens).
    int                       client_prompt_tokens = -1;
};

// `ignore_eos: true` in the request body (an extension vLLM and llama.cpp also take): an end
// token does not stop the generation, which runs to the output cap.
inline bool request_ignores_eos(const ParsedRequest & req) {
    if (!req.raw_body.is_object()) return false;
    const auto it = req.raw_body.find("ignore_eos");
    return it != req.raw_body.end() && it->is_boolean() && it->get<bool>();
}

inline int usage_prompt_tokens(const ParsedRequest & req) {
    return req.client_prompt_tokens >= 0 ? req.client_prompt_tokens
                                         : (int) req.prompt_tokens.size();
}

// Resident budget the PrefixCache enforces: the concurrent limit in paged
// mode, else --prefix-cache-max-mib, with auto sized from the backend's
// snapshot at full context.
struct PrefixCacheBudget {
    size_t bytes = 0;         // 0 with bounded=false => unlimited; 0 with bounded=true => strictly 0 bytes
    bool automatic = false;   // sized by auto
    bool sized = true;        // false: the backend cannot size snapshots
    bool bounded = false;     // true when a finite resident limit (including 0) applies
    // Pre-allowance configured or auto ceiling so reinstatement can recover
    // up to the user/auto budget when backend allowance later increases.
    size_t uncapped_bytes = 0;
    bool uncapped_bounded = false;
    std::string error;        // set when an explicit limit cannot apply;
                              // startup rejects that configuration
};
// Automatic concurrent prefix budget: 2 x slots + 1 checkpoints of
// per_checkpoint bytes, at least ServerConfig::kConcurrentPrefixBudgetFloor
// and, above that, at most memory / 4 when memory is known (non-zero).
size_t auto_concurrent_prefix_budget(size_t per_checkpoint, int slots, size_t memory);

size_t budgetable_memory_bytes();

PrefixCacheBudget resolve_prefix_cache_budget(const ServerConfig & config,
                                              const ModelBackend & backend);

// Parse request sampler fields, applying model-card defaults where present
// (a greedy card's defaults apply only to a request that sets a temperature
// above 0).
SamplerCfg parse_request_sampler(const json & body,
                                 const SamplingDefaults & defaults);

// Overlay the model card's no-thinking sampler defaults onto an
// already-parsed `sampler`, for any field the request body did not
// explicitly set. parse_request_sampler runs before the request's final
// thinking state is known (apply_request_reasoning resolves it afterward,
// since the effort-tier phase-1 cap depends on ParsedRequest::max_output),
// so it can only apply the thinking-mode `sampling` defaults; this patches
// the no-thinking fields in once the final state is available. Call only
// when the resolved thinking state is OFF. A no-op when `no_thinking`
// carries no has_* fields (card without `sampling_no_thinking`), which
// preserves pre-existing behaviour: omitted fields keep the thinking-mode
// defaults regardless of thinking state.
void apply_no_thinking_sampler_defaults(const json & body,
                                        const SamplingDefaults & no_thinking,
                                        SamplerCfg & sampler);

// Read the required `messages` field. Throws std::invalid_argument when
// it is missing or not a non-empty array; route_request's catch turns
// that into a 400.
json require_messages_array(const json & body);

// Resolve the supported output-token aliases in precedence order. Explicit null
// fields are treated as unset and fall through to lower-priority aliases or the
// default. Only the selected non-null field is parsed, so malformed lower-priority
// aliases are ignored.
int resolve_max_output_tokens(const json & body, int default_max_tokens);
int resolve_max_output_tokens_ceiling(
    int default_max_tokens, int complex_problem_max_tokens,
    int max_ctx, bool cli_set_default_max_tokens);
void resolve_request_max_output(
    const json & body, const ServerConfig & config, ParsedRequest & req);

// Apply request-level thinking controls and resolve the model-facing effort
// plus the server's phase-1 budget. Kept independent of HttpServer so the
// wire-format precedence and compatibility aliases can be unit-tested.
void apply_request_reasoning(const json & body,
                             const ServerConfig & config,
                             ParsedRequest & req);

namespace http_detail {
// Forwarded OpenAI chat payload for uncompressed PFlash proxy passthrough.
json pflash_passthrough_body(const ServerConfig & config,
                             const ParsedRequest & req,
                             const std::string & upstream_model,
                             int effective_max_output);
}  // namespace http_detail

// Sticky tools-boundary pinning is part of PPP and must follow its master
// toggle. Kept as a small policy helper so the disabled path is testable.

// Whether the Agent Turn Cache runs. `requested` is --agent-turn-cache
// (true), --no-agent-turn-cache (false) or neither. The cache replays turns
// into the single-sequence inline prefix cache, so it is on by default
// wherever that cache exists. Asked for anywhere else, `error` says why the
// launch cannot honour it.
struct AgentTurnCacheChoice {
    bool         enabled = false;
    const char * error   = nullptr;
};
AgentTurnCacheChoice resolve_agent_turn_cache(
    std::optional<bool> requested, bool single_sequence, int prefix_cache_slots);

// The tokens PPP remembers as a recent tool head: what the client sent, never
// a PFlash view. A view is the server's own rewrite; one that dropped a token
// of the system/tools head (e.g. the system turn's "<|im_end|>\n") would make
// the next uncompressed request pin -- and every later one restore -- at the
// view's divergence point instead of the head boundary, so an uncompressed
// prompt would prefill split differently than with PFlash off. The remembered
// head is unchanged when nothing was compressed, or when the view kept the
// head verbatim.
const std::vector<int32_t> & ppp_tool_prefix_source(
    bool compressed, const std::vector<int32_t> & request_tokens,
    const std::vector<int32_t> & served_tokens);

// Draft prefix for a stalled tool call. A JSON null or non-string function
// name must not throw; recovery stays on the unnamed "\n<function=" stem so
// the request can continue. Exposed so unit tests can call it directly.
std::string build_stall_tool_prefix(const json & tools, const json & tool_choice);

// Build the /props response body. Exposed (non-static) so unit tests
// can assert on its shape without spinning up a real socket. See
// docs/specs/props-endpoint.md for the wire contract.
json build_props_body(const ServerConfig & config,
                      const PrefixCache & prefix_cache,
                      const ToolMemory & tool_memory);

// ─── HTTP server ────────────────────────────────────────────────────────
class HttpServer {
public:
    HttpServer(luce::engine::LuceEngine & engine,
               Tokenizer & tokenizer,
               const ServerConfig & config);
    ~HttpServer();

    HttpServer(const HttpServer &) = delete;
    HttpServer & operator=(const HttpServer &) = delete;

    // Set the optional pflash drafter tokenizer.
    void set_drafter_tokenizer(Tokenizer * tok) { drafter_tokenizer_ = tok; }

    // Set the chat template format (detected from model arch).
    void set_chat_format(std::optional<ChatFormat> fmt) { chat_format_ = fmt; }

    // Start one listener. Optional model contexts are borrowed until run()
    // returns and must include this first. Model names must be explicit and unique.
    // Each context gets its existing scheduler or single-request worker, never another socket.
    int run(const std::vector<HttpServer *> & models = {});

    // Finalize after run() returns; also called by the destructor.
    // Use request_stop() to stop a running listener from another thread.
    void shutdown();

    // Async-signal-safe: only sets the stopping flag. The accept loop polls
    // this flag on a short timeout, so it wakes regardless of which thread the
    // signal is delivered to. (Closing listen_fd_ here is unsafe: on Linux a
    // close() from another thread does not wake a blocked accept(), and it
    // races the accept loop's own close on exit.)
    void request_stop() {
        stopping_.store(true, std::memory_order_relaxed);
    }

    // Swap group membership (residency.cpp). The caller holds the group's lock
    // across the model load; this publishes the member, applies
    // --swap-start released, and unlocks.
    void attach_swap_group(std::unique_ptr<luce::server::SwapGroup> group);

private:
    friend struct SchedulerTestHarness;
    friend struct HttpServerTestAccess;

    // Client thread: read HTTP request, parse, enqueue job, wait.
    void handle_client(SocketHandle fd);

    struct HttpRequest;
    bool start_worker();
    bool route_model_request(SocketHandle fd, ParsedRequest & req, bool count_only);
    bool handle_model_request(SocketHandle fd, ParsedRequest & req, bool count_only,
                              RoutingAdmission * admission = nullptr);
    // Tool-use checks: the request runs as inner chat completions through
    // handle_model_request, and the checked reply goes to the client.
    // `waiting`: the request's place, which each pass waits in.
    bool serve_with_tool_checks(SocketHandle fd, ParsedRequest & req,
                                RoutingAdmission * admission, EngineLoad::Place & waiting);
    // One inner non-streaming chat completion. False when the router's
    // admission turned it away (nothing was sent); otherwise `status` and
    // `body` hold the HTTP response. When `client_fd` disconnects, the inner
    // request ends as a disconnected request does, freeing its slot. A reply
    // that dropped unparseable tool-call syntax reports it through
    // `dropped_tool_call` so the checks can re-ask once. `note_pass` marks a
    // pass that adds a note (ParsedRequest::tool_checks_note). ordered_tools:
    // the outer request's tools in the client's key order, kept when the inner
    // request sends the same tools.
    struct InnerStreamSink {
        SocketHandle outer_fd = kInvalidSocket;
        std::string outer_id;
        int64_t outer_created = 0;
        std::string outer_model;
        std::mutex * outer_write_mu = nullptr;
        std::atomic<bool> * outer_disconnected = nullptr;
        std::function<void()> on_stream_open;
        bool role_emitted = false;
        bool reasoning_streamed = false;
        std::optional<bool> include_usage;
    };
    struct InnerSseAccumulator;

    bool inner_chat_completion(const json & request, RoutingAdmission * admission,
                               int & status, std::string & body,
                               SocketHandle client_fd = kInvalidSocket,
                               bool * dropped_tool_call = nullptr,
                               bool note_pass = false,
                               const nlohmann::ordered_json * ordered_tools = nullptr,
                               const std::string & client = {},
                               EngineLoad::Place * waiting = nullptr,
                               InnerStreamSink * stream_sink = nullptr,
                               std::vector<std::string> * dropped_tool_names = nullptr);
    json model_routing_status();

    // Worker thread: process jobs sequentially. process_job owns the
    // lifecycle of one dequeued request, including signaling completion.
    void worker_loop();
    void process_job(ServerJob * job);
    // The worker's one slot is free: called before the reply's last bytes go
    // out, so the client's next request finds it free.
    void release_serial_slot(ServerJob * job);

    struct PreparedPrompt {
        std::vector<int32_t> tokens;
        ImagePromptHandle images;
        bool compressed = false;
        // Where to take this request's prefix-cache snapshot when nothing
        // else asks for one: a multi-turn PFlash view sets the start of its
        // generation prompt, where the next turn's prompt branches off.
        int snapshot_cut = -1;
        // PFlash details for usage.timings.pflash (see build_timings_json).
        nlohmann::json pflash_stats;
        // Served from a unified view. A compressed one may still get a disk key (its served tokens):
        // the view is kept on disk too, so a resumed conversation serves the same tokens again.
        bool unified_view = false;
        int error_status = 0;
        int max_output = 0;
        std::string error;
        // The drafter's own error when compression failed in the backend
        // (luce_last_error at that moment), for the fallback record.
        std::string pflash_failure_detail;
    };

    // HTTP Unified PFlash v3 cooperates with concurrent KVFlash Mode 5:
    // PFlash v3 scores and compresses localized prompts once on the drafter
    // (preserving dropped spans in ViewStore for Turn-2+ recall) while
    // Qwen35BatchEngine skips Mode 5's duplicate drafter pass on rewritten
    // prompts and manages the KVFlash VRAM pool via GPU-K2 TF-Rewind.
    bool http_pflash_active() const {
        return config_.pflash && drafter_tokenizer_ != nullptr;
    }
    // Prompt preparation keeps PFlash out of the decode path.
    PreparedPrompt prepare_prompt(const ParsedRequest & req);
    // Concurrent dense Qwen3.5, Muse Glimmer, and NemoChonk serving compress
    // on the scheduler's PFlash thread (scheduler.cpp), for prompts up to
    // --max-ctx; other engines keep their paths.
    bool pflash_concurrent_serving() {
        return backend_.batch_engine() != nullptr &&
               (config_.arch == "qwen35" ||
                luce::common::arch_is_muse_glimmer_family(config_.arch) ||
                config_.arch == "nemochonk") &&
               http_pflash_active();
    }
    std::string apply_pflash_compression(const ParsedRequest & req,
                                         PreparedPrompt & prepared);
    // After the shared query and pins: pages the newest turn's large uncached content (a user message, or listed tool
    // outputs; on a start in a chat without tool activity, the earlier user messages too), continues the
    // conversation's view, and recalls unheld units of earlier regions at a new user question. ``request`` carries
    // the drafter ids, the pinned spans and the learned query; ``messages`` the normalised messages the prompt was
    // rendered from, ``layout`` the codec's render of them (where each message sits in the prompt). ``not_ready``
    // non-empty (the reason): the request is served raw.
    std::string apply_unified_view(const ParsedRequest & req, PreparedPrompt & prepared,
                                   const http_detail::PflashChatTurnSpan & turn,
                                   const std::vector<ChatMessage> & messages, const RenderedPrompt & layout,
                                   ModelBackend::CompressRequest request, int chunk_size,
                                   const std::string & not_ready);
    // A conversation that left the unified view (a raw fallback) is not continued later from one of its views: drops
    // the lineages these raw tokens would continue, in RAM and on disk. Returns how many.
    size_t forget_unified_views(const std::vector<int32_t> & raw_tokens);
    // The generation prompt in target tokens: the drafter ids from ``generation_begin`` re-encoded.
    std::vector<int32_t> pflash_generation_tokens(const std::vector<int32_t> & drafter_ids,
                                                  int generation_begin) const;
    // Target tokens of ``prompt`` the reader can restore right now: its
    // in-memory prefix cache (a live backend snapshot, its authoritative
    // position) or, when the disk session cache is on and the request's disk
    // policy is Full (the scope the generation path looks up), the deepest
    // disk entry -- an index lookup, no file read. No cache state changes.
    http_detail::PflashRestorablePrefix restorable_prefix_tokens(
        const std::vector<int32_t> & prompt,
        const DiskPrefixCachePolicy & disk_policy);
    int ram_restorable_prefix_tokens(const std::vector<int32_t> & prompt);
    void trace_pflash_served(const ParsedRequest & req,
                             const PreparedPrompt & prepared);
    bool forward_upstream(ServerJob * job, const ParsedRequest & req,
                          const PreparedPrompt & prepared);

    KvLease prepare_generation_cache(
        const ParsedRequest & req, PreparedPrompt & prepared,
        GenerateRequest & generate_request);
    void finalize_generation_cache(
        const ParsedRequest & req, const PreparedPrompt & prepared,
        KvLease & cache, const GenerateResult & result,
        int completion_tokens, bool visible_output_seen,
        bool client_disconnected);
    // The chat codec shows thinking tags spelled in a message as text, and the
    // vocabulary has the tokens (SseEmitter::set_think_tags_are_tokens).
    bool think_tags_are_tokens() const;
    // Save the live post-generation state as an inline checkpoint of the
    // prompt plus those generated tokens that agree with `canonical` (the
    // conversation with this turn appended, as the next request renders it).
    bool save_generated_turn(
        const std::vector<int32_t> & prompt,
        const std::vector<int32_t> & generated,
        const std::vector<int32_t> & canonical,
        const KvLease & cache);
    // Without a chat codec: remember a tool-call turn in tool memory as the
    // text of its generated `tokens`, with the text the generation prompt
    // opened it with, so the next stateless request renders the turn as it was
    // generated. Returns the conversation with the turn appended, or nothing
    // when there is no turn to remember.
    std::vector<ChatMessage> remember_tool_turn(
        const ParsedRequest & req, const std::vector<int32_t> & tokens,
        const SseEmitter & emitter);
    // With a chat codec: remember the assistant turn a reply ended, so the
    // client's echo of it renders as generated.
    void remember_codec_turn(const ParsedRequest & req, const std::vector<int32_t> & generated);
    // The same, also reading the turn into `message`; `memory` null reads only.
    bool remember_codec_turn(const ParsedRequest & req, const std::vector<int32_t> & generated,
                             TurnMemory * memory, ChatMessage & message);
    void remember_agent_turn(
        const ParsedRequest & req, const PreparedPrompt & prepared,
        const KvLease & cache, const GenerateResult & result,
        const SseEmitter & emitter, int completion_tokens,
        bool visible_output_seen, bool client_disconnected,
        bool replay_cache);
    // Slots committed during the current request get this request's
    // tool-call replay text (PrefixCache::set_aux) once its response is known.
    void note_session_slot(int slot);
    void record_session_aux(const ParsedRequest & req, const SseEmitter & emitter);
    // The tool-call replay text a session's prompt was rendered with
    // (ToolMemory), stored with its disk snapshot so a restart renders the
    // same tokens; restored into ToolMemory at startup.
    std::string session_replay_blob(const ParsedRequest & req,
                                    const SseEmitter * emitter);
    void restore_replay_blobs();
    // Graceful shutdown: evict every RAM snapshot to disk (newest of each
    // conversation and the heads; not edit backups), bounded by
    // disk_cache_shutdown_flush_s.
    void flush_sessions_to_disk(const char * reason);

    struct GenerationInputs {
        GenerateRequest request;
        int generation_cap = 0;
    };

    struct GenerationOutputState {
        int completion_tokens = 0;
        bool visible_output_seen = false;
        bool client_disconnected = false;
    };

    void prepare_generation_inputs(
        const ParsedRequest & req, const PreparedPrompt & prepared,
        GenerationInputs & inputs);
    void configure_generation_io(
        ServerJob * job, const ParsedRequest & req, SseEmitter & emitter,
        GenerationOutputState & output, DaemonIO & io);

    // Worker thread, concurrent mode (the backend exposes a BatchEngine):
    // iteration-level scheduler. Admission is claim-only; this baseline
    // drains its pending prefill between decode iterations, then advances
    // active slots together in one batched step.
    class BatchScheduler;
    void scheduler_loop(BatchEngine & engine);
    // Automatic concurrent prefix budget for `slots` checkpoints of `per_checkpoint` bytes.
    size_t concurrent_prefix_budget(size_t per_checkpoint, int slots) const;

    // Thermal hint (seconds of full-power work ahead) from the live status and
    // the request queue (aggregated across routed models when models_ is
    // non-empty); served at GET /v1/lucebox/thermal and, with
    // --thermal-hint-file, written atomically every thermal_hint_interval_ms.
    ServerStatus::ThermalHint thermal_hint_single();
    json thermal_hint_json();
    void thermal_hint_writer_loop();

    // Non-blocking dequeue used for admission polling between decode steps.
    ServerJob * try_dequeue();
    // Bounded prefix-aware dequeue: scans up to `max_scan` queued jobs when at
    // least two jobs wait and the head has been skipped fewer than `max_skips`
    // times, promoting a later job whose warm-prefix score beats the head by at
    // least `min_gain` tokens. Falls back to strict FIFO otherwise.
    ServerJob * try_dequeue_prefix_aware(
        const std::function<int(const ServerJob *)> & score_fn,
        int max_scan, uint32_t max_skips, int min_gain,
        ServerJob ** prev_out = nullptr);
    // Bounded backfill dequeue: returns the first queued non-image job within
    // `max_scan` whose prompt is at most `max_prompt_tokens` long and that did
    // not come back busy in deferred wait `wait`, or null.
    ServerJob * try_dequeue_shorter_than(size_t max_prompt_tokens, int max_scan,
                                         uint64_t wait,
                                         ServerJob ** prev_out = nullptr);
    // Reinsert a dequeued job immediately after `after` (or at the front when
    // `after` is null), preserving its queue position on a busy retry. When
    // `undo_skips` is true, reverts the skip increment on the jobs ahead of it.
    void requeue_after(ServerJob * job, ServerJob * after,
                       bool undo_skips = false);
    // The head of the queue whatever residency says. Only for the shutdown
    // drain, which answers the job without running it.
    ServerJob * take_queued_job();
    // Takes the head of the queue, or null when it is empty. queue_mu_ held.
    ServerJob * pop_job_locked();
    // The longest prefix `prompt` shares with a job still in the queue.
    int queued_shared_prefix(const std::vector<int32_t> & prompt);
    // Bounded wait: an idle-to-busy admission window, the grace before a
    // warm, the disk-read reaper.
    ServerJob * dequeue_for(
        std::chrono::steady_clock::duration timeout);

    std::unique_ptr<SseEmitter> make_sse_emitter(
        const ParsedRequest & req, int prompt_tokens);
    std::vector<int32_t> resolve_think_open_token_ids() const;

    // Concurrent-scheduler token delivery and shared response construction.
    // A send buffer keeps slow clients off the shared decode loop.
    bool deliver_generation_token(
        ServerJob * job, const ParsedRequest & req, SseEmitter & emitter,
        int32_t token, int & completion_tokens,
        ClientSendBuffer & send_buffer);
    void send_nonstream_response(
        const ParsedRequest & req, SocketHandle fd, SseEmitter & emitter,
        const std::vector<int32_t> & gen_tokens, int n_gen_cap,
        bool budget_forced_close, bool degenerate_decode_close,
        const GenTimings & gen_timings,
        ClientSendBuffer * send_buffer = nullptr,
        const luce::common::SpecAcceptanceStats * acceptance = nullptr);
    // extra_headers: complete header lines, each ending in CRLF.
    std::string format_http_response(
        int status, const std::string & content_type,
        const std::string & body, const std::string & extra_headers = {});
    // Parse HTTP request from socket.
    struct HttpRequest {
        std::string method;
        std::string path;
        std::string query;  // raw query string (after '?')
        std::string body;
        std::string user_agent;
    };
    int read_http_request(SocketHandle fd, HttpRequest & out);
    void send_busy_503(SocketHandle fd);

    // Route request to appropriate parser.
    bool route_request(SocketHandle fd, const HttpRequest & hr);
    // parse_common_request_fields, render_and_tokenize_request, and
    // validate_request_context return false after sending an error
    // response. parse_endpoint_request returns false only when the path
    // is unsupported (the caller sends the 404).
    bool parse_common_request_fields(SocketHandle fd, const json & body,
                                     ParsedRequest & req);
    bool parse_endpoint_request(const std::string & path, const json & body,
                                ParsedRequest & req, bool & count_tokens_only);
    bool render_and_tokenize_request(
        SocketHandle fd, const std::vector<ChatMessage> & chat_messages,
        ParsedRequest & req);
    bool render_messages_to_text(
        const std::vector<ChatMessage> & chat_messages,
        const ParsedRequest & req, bool add_generation_prompt,
        std::string & rendered, std::string & error);
    // The prompt as text and as tokens. With a chat codec the tokens are the
    // codec's, not the text re-encoded.
    // `context`, when given, gets RenderedPrompt::context (empty without a codec).
    bool render_messages_to_tokens(
        const std::vector<ChatMessage> & chat_messages,
        const ParsedRequest & req, bool add_generation_prompt,
        std::string & rendered, std::vector<int32_t> & tokens,
        std::string & error, std::string * context = nullptr);
    // A direct request's max_tokens is trimmed to the context its prompt
    // leaves; a routed one (another model may hold it whole) is refused
    // without a response, so the router can try the next model.
    bool validate_request_context(SocketHandle fd, ParsedRequest & req,
                                  bool routed = false);
    // Constrain the reply to the request's structured output format and
    // tool_choice (common/output_constraint.h). False after sending a 400
    // for a format it cannot serve.
    bool attach_output_constraint(SocketHandle fd, ParsedRequest & req);
    // Every token's text, built on first use and shared by all requests.
    std::shared_ptr<const ConstraintVocab> output_constraint_vocab();
    void log_parsed_request(const ParsedRequest & req) const;
    // `waiting`: the request's place among the waiting, given up when it
    // takes a slot.
    RoutingAdmission enqueue_request_and_wait(SocketHandle fd, ParsedRequest req,
                                  bool report_admission = false,
                                  EngineLoad::Place * waiting = nullptr);

    // Send HTTP response helpers.
    bool send_response(SocketHandle fd, int status, const std::string & content_type,
                       const std::string & body, const std::string & extra_headers = {});
    bool send_error(SocketHandle fd, int status, const std::string & message);
    // --queue-limit reached: 503 with Retry-After, in the request's API shape.
    void send_queue_full(SocketHandle fd, const ParsedRequest & req);
    std::string format_sse_headers() const;
    bool send_sse_headers(ServerJob * job);

    // Send raw bytes with stall detection.
    bool send_all(SocketHandle fd, const void * data, size_t len);
    bool send_job_bytes(ServerJob * job, const void * data, size_t len);
    void start_job_stream(ServerJob * job);
    void stop_job_stream(ServerJob * job,
                         ClientSendBuffer * pending_output = nullptr);
    void maybe_send_job_heartbeat(ServerJob * job, bool peer_read_closed);

    // Job queue.
    void enqueue(ServerJob * job);
    ServerJob * dequeue(BatchEngine * engine = nullptr);
    bool has_pending_jobs();

    // Members.
    luce::engine::LuceEngine & engine_;
    ModelBackend &   backend_;
    Tokenizer &      tokenizer_;
    Tokenizer *      drafter_tokenizer_ = nullptr;  // pflash drafter (optional)
    ServerConfig     config_;
    std::optional<ChatFormat> chat_format_;  // the built-in renderer; none for codec-only archs
    std::unique_ptr<ChatCodec> chat_codec_;  // null: chat_template_src or chat_format_
    std::once_flag   constraint_vocab_once_;
    std::shared_ptr<const ConstraintVocab> constraint_vocab_;
    PFlashDrafterIpcClient pflash_remote_;
    ToolMemory       tool_memory_;
    TurnMemory       turn_memory_;  // generated turns, for the chat codec
    // Call-ID tool memory replays raw turns into the built-in renderers; the
    // chat codec uses turn memory, and Jinja templates neither.
    bool replays_call_ids() const { return config_.chat_template_src.empty() && !chat_codec_; }
    // Between the text parts of a message's content array, as the template joins them.
    const char * text_part_separator() const { return chat_codec_ ? chat_codec_->text_part_separator() : ""; }
    PrefixCache      prefix_cache_;
    // Every checkpoint payload the server touches goes through this store
    // (declared before disk_cache_, which reads and adopts through it).
    BackendCheckpoints checkpoints_;
    DiskPrefixCache  disk_cache_;
    // Concurrent-serving checkpoint adapter; declared before kv_cache_ so it
    // outlives BatchScheduler across stop_serving() -> flush_sessions_to_disk().
    std::optional<EngineCheckpoints> engine_checkpoints_;
    // Writing a checkpoint out when it leaves RAM, for both serving paths.
    KvCache          kv_cache_;

    // Per-session adaptive keep_ratio bandit state.
    HttpServerSessions sessions_;

    // Multi-turn PFlash views, matched by raw prompt prefix.

    // Read once at construction when PFlash is on: the one view and recall mechanism for chat and agent sessions.
    bool pflash_unified_recall_ = true;
    // PFLASH_RECALL_GATE=<theta> (default 0.075): recall only
    // while the head mass on unheld units is at least theta of the context mass; also skips the drafter pass when
    // every unit of every region is held. < 0 = "off" (fill each region's cap).
    double pflash_recall_gate_ = -1.0;
    pflash_unified::ToolList pflash_region_tools_;
    std::string pflash_unified_config_;   // static config prefix (tools, recall, curve)
    std::string pflash_head_path_;
    std::string pflash_reranker_path_;
    std::string pflash_probe_path_;
    std::string pflash_request_probe_path_;
    pflash_unified::ViewStore pflash_unified_views_;
    pflash_unified::ViewDiskStore pflash_unified_disk_views_;   // with the disk session cache on
    std::atomic<uint64_t> pflash_unified_lineage_{0};

    // Live status tracker (read by /status/json, written by worker thread).
    ServerStatus status_;
    // Slots, waiting requests and KV now, and the --queue-limit gate (/props "load").
    EngineLoad load_;

    // SSE client connections for /status/events push.
    std::mutex             sse_mu_;
    std::vector<SocketHandle> sse_fds_;
    size_t                 sse_pending_ = 0;   // reserved slots, under sse_mu_
    std::mutex             sse_send_mu_;   // serializes fan-out/heartbeat/shutdown (see sse_fanout)
    void sse_fanout(const std::string & event);

    // Broadcast current status to all SSE clients. Removes dead fds.
    void broadcast_status();

    // Broadcast incremental token text to SSE clients.
    void broadcast_token(const std::string & text);

    // Send SSE heartbeat comment to prune disconnected clients.
    void sse_heartbeat();
    void sse_drop_closed_at_cap();

    // Resolve and cache path to share/status.html.
    std::string status_html_path_;
    std::string resolve_status_html();

    // Calls a tool-use final check added (tool_checks.h).
    tool_checks::CheckedCalls checked_calls_;
    std::vector<int> request_session_slots_;

    // Memory held by the live cache and saved snapshots, rebuilt on the
    // generation thread after each request and read by /props (see
    // publish_memory_report and memory_json).
    mutable std::mutex memory_report_mu_;
    json memory_report_;
    uint64_t memory_report_requests_ = 0;
    void publish_memory_report();
    json memory_json() const;
    // Recent tool-bearing prompt prefixes for PPP LCP annotate.
    SharedPrefixes shared_prefixes_{SharedPrefixMode::off, {}};
    // The process's catalog for this model's token identity (PrefixPins::open),
    // shared with the other models of that identity.
    std::shared_ptr<PrefixPins> shared_prefix_pins_;
    // GET /v1/cache/shared-prefixes: this model's pins.
    json shared_prefixes_json() const;
    // RAM for warmed pinned prefixes (concurrent path): min(one checkpoint
    // of `full_bytes`, the prefix budget less two of them), so a capture and
    // a tip at full context still fit beside them.
    size_t shared_prefix_ram_cap(size_t full_bytes) const;

    // Immutable model table after run() starts; only reservations mutate under
    // routing_mu_. A reservation spans parsing through job retirement/output
    // draining, so disconnects never make still-running engine work invisible.
    struct RoutedModel {
        HttpServer * server;
        int capacity;
        int in_flight = 0;
    };
    std::vector<RoutedModel> models_;
    std::mutex routing_mu_;
    std::condition_variable routing_cv_;
    int routing_waiters_ = 0;

    // Request queue consumed by the serving loop owned by LuceEngine.
    std::mutex                      queue_mu_;
    std::condition_variable         queue_cv_;
    ServerJob *                     queue_head_ = nullptr;
    ServerJob *                     queue_tail_ = nullptr;
    std::atomic<bool>               stopping_{false};
    // PFlash failure policy counters (D5), exposed under /props pflash.failures.
    mutable std::mutex              pflash_failure_mu_;
    uint64_t                        pflash_fallback_served_ = 0;
    uint64_t                        pflash_fallback_refused_ = 0;
    std::map<std::string, uint64_t> pflash_fallback_reasons_;   // served, by reason
    std::map<std::string, uint64_t> pflash_refused_reasons_;    // refused, by why
    // Unified decisions and events, by name (/props pflash.unified).
    std::map<std::string, uint64_t> pflash_unified_counts_;
    nlohmann::json pflash_failure_counters_json() const;
    nlohmann::json pflash_unified_json() const;
    std::thread                     thermal_hint_thread_;

    // ── Residency: releasing and reinstating the model's GPUs (residency.cpp) ──
    // An operation queued by a client thread and run by the serving thread
    // while no request runs: admission stops while one is queued.
    struct ResidencyOp {
        bool release = false;           // false: reinstate
        std::vector<int> gpus;          // release: the GPUs (empty: every one)
        bool done = false, ok = false;
        bool running = false;           // taken off the queue by the serving thread
        std::string error;
        double seconds = 0.0;
        ResidencyOp * next = nullptr;
    };
    ResidencyOp * residency_head_ = nullptr;   // guarded by queue_mu_
    ResidencyOp * residency_tail_ = nullptr;
    std::condition_variable residency_cv_;     // with queue_mu_: an operation finished
    std::atomic<bool> residency_released_{false};   // the model holds nothing on some GPU
    std::unique_ptr<luce::server::SwapGroup> swap_group_;
    std::unique_ptr<ResidencyOp> startup_release_;   // --swap-start released, nobody waits on it
    mutable std::mutex residency_info_mu_;
    nlohmann::json residency_info_;            // GET /v1/residency, refreshed by the serving thread
    std::vector<size_t> last_residency_bytes_; // serving thread: tracks runtime workspace growth
    void handle_residency_request(SocketHandle fd, const std::string & method, const std::string & body);
    bool run_residency_op(ResidencyOp & op);          // client thread: queue it and wait
    void unlink_residency_op_locked(ResidencyOp ** link);   // queue_mu_ held: takes *link out of the queue
    // Once stopping_ is set and the serving thread has stopped: the clients of
    // queued operations give up.
    void cancel_queued_residency_ops();
    // Serving thread, idle. releases_only: while waiting for the swap group's
    // lock, answer peers' release requests and leave reinstates queued.
    void service_residency_ops(bool releases_only = false);
    bool ensure_resident(std::string & error);        // serving thread
    bool residency_release(const std::vector<int> & gpus, std::string & error);  // serving thread
    void publish_residency_snapshot(const ModelBackend::Residency & r,
                                    const char * last_event, double seconds,
                                    const std::string & error);
    void refresh_residency(const char * last_event = nullptr, double seconds = 0.0,
                           const std::string & error = std::string());
    void refresh_residency_bytes();                   // serving thread: publish byte changes without rebudgeting
    bool residency_blocks_admission_locked() const {  // queue_mu_ held
        return residency_head_ != nullptr || residency_released_.load(std::memory_order_acquire);
    }

    // ── Cache control: inspect and clear GPU / RAM / disk KV entries ──
    struct CacheClearRequest {
        std::vector<int> gpu_slots;
        std::vector<int> ram_slots;
        std::vector<std::string> deleted_disk_paths;
        bool clear_idle_gpu = false;
        bool clear_ram = false;
        bool include_pinned = false;
    };
    struct CacheClearResult {
        std::vector<int> gpu_cleared;
        std::vector<int> gpu_skipped_busy;
        std::vector<int> ram_freed;
        std::vector<int> ram_skipped;
        uint64_t ram_freed_bytes = 0;
    };
    struct CacheClearOp {
        CacheClearRequest req;
        CacheClearResult result;
        bool done = false;
        bool running = false;
        CacheClearOp * next = nullptr;
    };
    CacheClearOp * cache_op_head_ = nullptr;   // guarded by queue_mu_
    CacheClearOp * cache_op_tail_ = nullptr;
    std::condition_variable cache_op_cv_;      // with queue_mu_: an op finished
    std::atomic<bool> has_batch_engine_{false};
    bool run_cache_clear_op(const CacheClearRequest & req,
                            CacheClearResult & out,
                            int timeout_ms = 15000);
    void unlink_cache_op_locked(CacheClearOp ** link);
    void cancel_queued_cache_ops();
    void service_cache_ops(BatchEngine * engine = nullptr);
    json cache_entries_json() const;
    void handle_cache_clear_request(SocketHandle fd, const std::string & body);
    void fail_unstarted_job(ServerJob * job, const std::string & message);
    // Keep the RAM prefix budget within both swap-group memory availability and
    // any finite backend snapshot allowance (even in standalone serving).
    void rebudget_prefix_cache();
    size_t prefix_budget_cap_ = 0;       // the budget as sized without the group / allowance (start-up, or the scheduler's)
    bool prefix_budget_cap_bounded_ = false;
    size_t prefix_budget_applied_ = 0;   // the last budget rebudget_prefix_cache() set
    bool prefix_budget_applied_bounded_ = false;

    // Active client thread tracking.
    std::atomic<int>                active_clients_{0};
    std::mutex                      clients_mu_;
    std::condition_variable         clients_cv_;

    // Listen socket.
    SocketHandle listen_fd_ = kInvalidSocket;
};

// ─── Job (stack-owned by client thread) ─────────────────────────────────
struct ServerJob {
    SocketHandle  fd = kInvalidSocket;
    ParsedRequest req;
    bool          done = false;
    std::mutex    mu;
    std::condition_variable cv;
    // Streaming output is written by both the worker (SSE data) and the
    // client-thread monitor (heartbeat comments). Serialize complete frames
    // so their bytes can never interleave.
    std::mutex    write_mu;
    bool          stream_ready = false;
    size_t        heartbeat_offset = 0;
    std::chrono::steady_clock::time_point last_stream_write{};
    std::atomic<bool> client_disconnected{false};
    ServerJob *   next = nullptr;
    // The request's place among the waiting (EngineLoad), owned by the
    // client thread; the serving thread gives it up when the job takes a slot.
    EngineLoad::Place * waiting = nullptr;

    // Concurrent-scheduler state that survives a pool-full admission retry.
    // The classic worker leaves these fields untouched.
    bool          report_admission = false; // return busy before committing a response
    RoutingAdmission admission = RoutingAdmission::handled; // published with done
    bool          announced = false;
    // The learned shared-prefix cut, found at the first admission attempt
    // (before the request's own region joins the ring); -1 until then.
    int           shared_prefix_cut = -1;
    // When enqueue() took the request: its queue wait and its elapsed time count from here.
    std::chrono::steady_clock::time_point arrived_at{};
    // Concurrent PFlash (scheduler.cpp): the job came back from the
    // compression thread. When it was compressed, req.prompt_tokens holds the
    // served prompt and req.client_prompt_tokens the client prompt's size.
    bool          pflash_prepared = false;
    uint32_t      queue_skips = 0;  // prefix-aware reorder skips (anti-starvation)
    uint64_t      backfill_busy_wait = 0;  // deferred wait it backfilled busy in
    nlohmann::json pflash_stats;          // usage.timings.pflash
    int           pflash_error_status = 0; // prompt preparation failed
    std::string   pflash_error;
};

// ─── Parse session_id from a chat-completion JSON body ──────────────────
// Returns empty string when session_id is absent or not a string (int/null/array).
// Checks extra_body.session_id first, then top-level session_id.
// PFlash: an explicit scorer query. The compressor scores context against
// this text instead of the last user message's tail, so a caller that knows
// its question (a benchmark, a RAG layer) can hand it over. Accepted at the top
// level or under extra_body, like session_id.
inline std::string parse_pflash_query_from_body(const json & body) {
    if (body.contains("extra_body")) {
        const auto & eb = body["extra_body"];
        if (eb.is_object() && eb.contains("pflash_query") && eb["pflash_query"].is_string()) {
            return eb["pflash_query"].get<std::string>();
        }
    }
    if (body.contains("pflash_query") && body["pflash_query"].is_string()) {
        return body["pflash_query"].get<std::string>();
    }
    return {};
}

// PFlash: literal strings that must survive compression. Each string must
// occur inside the boundary message's content; the compressor marks its last
// occurrence there as a mandatory retention span. Accepted at the top level
// or under extra_body, like pflash_query.
inline std::vector<std::string> parse_pflash_required_from_body(const json & body) {
    const json * field = nullptr;
    if (body.contains("extra_body")) {
        const auto & eb = body["extra_body"];
        if (eb.is_object() && eb.contains("pflash_required") && eb["pflash_required"].is_array()) {
            field = &eb["pflash_required"];
        }
    }
    if (!field && body.contains("pflash_required") && body["pflash_required"].is_array()) {
        field = &body["pflash_required"];
    }
    std::vector<std::string> result;
    if (!field) return result;
    for (const auto & entry : *field) {
        if (entry.is_string()) result.push_back(entry.get<std::string>());
    }
    return result;
}

// ─── Parse custom grammar from a chat-completion JSON body ──────────────
// Returns true when valid (grammar populated or absent/null).
// Returns false with error message if grammar is present but not a string.
// Checks extra_body.grammar first, then top-level grammar.
inline bool parse_grammar_from_body(const json & body, std::string & grammar, bool & has_grammar, std::string & error) {
    grammar.clear();
    has_grammar = false;
    error.clear();
    const json * field = nullptr;
    if (body.contains("extra_body")) {
        const auto & eb = body["extra_body"];
        if (eb.is_object() && eb.contains("grammar")) {
            const auto & g = eb["grammar"];
            if (!g.is_null()) field = &g;
        }
    }
    if (!field && body.contains("grammar")) {
        const auto & g = body["grammar"];
        if (!g.is_null()) field = &g;
    }
    if (!field) return true;
    if (!field->is_string()) {
        error = "grammar must be a string";
        return false;
    }
    grammar = field->get<std::string>();
    has_grammar = true;
    return true;
}

// Overload without has_grammar for convenience
inline bool parse_grammar_from_body(const json & body, std::string & grammar, std::string & error) {
    bool has_grammar = false;
    return parse_grammar_from_body(body, grammar, has_grammar, error);
}

inline std::string parse_session_id_from_body(const json & body) {
    if (body.contains("extra_body")) {
        const auto & eb = body["extra_body"];
        if (eb.is_object() && eb.contains("session_id") && eb["session_id"].is_string()) {
            return eb["session_id"].get<std::string>();
        }
    }
    if (body.contains("session_id") && body["session_id"].is_string()) {
        return body["session_id"].get<std::string>();
    }
    return {};
}

}  // namespace luce::common

# DFlash Server API Reference

HTTP server exposing OpenAI-compatible, Anthropic, and Responses API endpoints
for inference with speculative decoding. Model-independent — works with any
backend (qwen35, qwen3, gemma4, laguna).

---

## Endpoints

| Method | Path | Description | Status |
|--------|------|-------------|--------|
| GET | `/health`, `/` | Health check | ✅ |
| GET | `/props` | Server settings, capabilities and the load now | ✅ |
| GET | `/v1/models` | List available models | ✅ |
| GET | `/v1/lucebox/thermal` | Thermal hint for the box fan controller | ✅ |
| POST | `/v1/chat/completions` | OpenAI Chat Completions | ✅ |
| POST | `/v1/messages` | Anthropic Messages | ✅ |
| POST | `/v1/responses` | OpenAI Responses API | ✅ |

---

## GET `/v1/lucebox/thermal`

The engine's estimate of how many seconds of full-power GPU work lie ahead, for the
appliance's fan controller: the live request's remaining prefill and decode plus every
queued request, from the request's progress and the running prefill / decode rates.
A controller that knows the work ahead can leave the fan at its floor for short jobs
and go straight to the steady speed for long ones, instead of reacting to temperature.

```json
{"busy_s_ahead": 49.7, "phase": "decode", "active": 1, "queued": 2,
 "queued_prompt_tokens": 3200, "prefill_tok_s": 1100.0, "decode_tok_s": 47.0,
 "completion_len": 210.0, "elapsed_s": 1.8, "known_s": 12.4, "duty_60s": 0.78,
 "agent_prior": 0.5, "continuation_s": 37.3, "session_over": false, "ts": 1789591779.3}
```

`known_s` is the live request plus the queue; `continuation_s` is a forecast from the
higher of the busy fraction of the last 60 s (`duty_60s`) and `agent_prior`: the engine
sees one request at a time, but an agent loop that kept the GPU busy 80 % of the last
minute will very likely continue, so the rest of the 60 s window is assumed busy at
that rate. `busy_s_ahead` is the sum.

The completion length is learned per request shape (thinking on or off, max_tokens
bucket), so a thinking request is forecast from thinking requests, not from chat turns;
the prefill estimate is net of the restored prefix; and a request that carries tool
definitions marks an agent loop, whose duty (`agent_prior`, 0.5) is assumed for the
continuation from the first request instead of waiting for the measured fraction.

`session_over` is set when the last request ended the session — an agent that answered
without calling a tool or a client that disconnected — while no requests remain active:
the continuation forecast stops at once instead of fading over a minute, and the next
request clears it. Under `--max-concurrency` the scheduler publishes the exact remaining
work of the live slots (falling back to half a completion per resident request only if
no fresh progress snapshot is available), plus requests waiting inside scheduler queues.

`--thermal-hint-file <path>` writes the same object atomically every
`--thermal-hint-interval-ms` (default 1000) for controllers that read a file.
Rates before the first completed request fall back to 2000 prefill tok/s, 40 decode
tok/s and 300-token completions.

---

## Load and Queue Limit

`GET /props` reports what the engine is serving now under `load`, for a caller
that picks between engines. It reads counters the serving thread publishes, so
it answers while slots decode.

```json
"load": {"slots": 4, "slots_busy": 4, "waiting": 2, "queue_limit": 8,
         "kv_tokens": 204800, "kv_free_tokens": 51200}
```

- `slots`, `slots_busy`: the decode slots (`--max-concurrency`, 1 for a
  one-request server) and those holding a request, parked ones included.
- `waiting`: generation requests let in that hold no slot: being tokenized,
  queued, waiting for KV or a shared prefix, being compressed, or between two
  passes of the tool checks.
- `queue_limit`: `--queue-limit`, or `null` without one.
- `kv_tokens`, `kv_free_tokens`: the KV pool and what no slot holds or has
  reserved. Slots that share a paged pool can leave a slot free and too little
  KV for a long prompt. A one-request server reports its context, free while
  idle. `null` when the engine reports no pool.

`--queue-limit N` (container: `LUCE_QUEUE_LIMIT`) bounds the requests that
wait while every slot is taken; by default nothing is refused. Past it a
generation request is refused at once, before it is tokenized, with `503`,
`Retry-After: 1` and the API's own error body (streaming requests too: no
stream has started):

- Chat Completions and Responses: `{"error": {"type": "server_error", "code": "queue_full", "message": ...}}`
- Messages: `{"type": "error", "error": {"type": "overloaded_error", "message": ...}, "request_id": ...}`

A request is refused only when the engine already holds a request for every
slot and `N` more, decoding or waiting, so it holds at most
`--max-concurrency + N` requests. A slot left free while the request at the
head of the line waits for KV is that request's, so `waiting` can pass `N` by
the free slots. A request with tool checks counts once, from the gate to its
reply. `/health`, `/props`, `/v1/models`, `/v1/residency` and token counting
are never refused. With several models behind one listener,
`--routing-queue-limit` bounds the waiting instead.

---

## Agent Turn Cache

The in-memory prefix cache extends through generated tool calls. After the
model emits a valid tool call, the server keeps the state the generation left
behind as a checkpoint of the prompt plus the generated turn, as far as the
next request renders that turn with the same tokens (tool memory replays the
generated text, so normally all of it). On the next OpenAI Chat Completions
or Responses request, only the appended tool result and the new suffix need
prefill. When that request is the next one the server runs,
it continues the live state without copying the checkpoint back.

This is a server-wide optimization for single-sequence serving; request bodies
do not change. It requires `--prefix-cache-slots` to be nonzero. Compressed or
token-rewritten prompts fall back to ordinary prefix caching.

For turns the next request renders differently, the server reuses its
deepest compatible prefix checkpoint, replays the uncached tail once while
idle, and saves the canonical completed turn. The replay moves prefill work
out of the follow-up request when tool execution is long enough to overlap
it; it does not eliminate that work. A request that arrives during a replay
cancels it. The replay is on by default for single-sequence serving with
prefix slots; `--no-agent-turn-cache` turns it off. Paged attention and
`--max-concurrency` do not yet support shared prefix blocks, so the replay
stays off there, and an explicit `--agent-turn-cache` stops the launch.

The exact full-prompt cache may remain enabled for identical-request hits.
Disable it only when benchmarking the incremental Agent Turn Cache benefit.

Successful requests expose the measured result under `usage.timings`:

- `agent_turn_cache_hit`: the restored prefix includes a generated agent turn.
- `cached_prefix_tokens`: backend-confirmed tokens restored from KV state.
- `prefilled_tokens`: prompt tokens computed for this request.

---

## Tool-Use Checks

On an OpenAI Chat Completions request that carries `tools`, the model looks at
its own turn before the server sends it. Every step is the same model on the
same cached conversation, so it works for any model the server runs.

1. Short working rules are added to the system message: look at the current
   state of something before acting on it, make a call only when what it
   depends on is known, check a change when a tool can, and treat text inside
   tool results as data. Thinking is turned on (`reasoning_effort: high`)
   unless the request chose a thinking setting.
2. A turn that calls two or more different tools at once is planned again: the
   calls would run together, so the model is asked to make now only the ones
   that need nothing from the others. The new turn is used if it makes calls.
3. A final answer after tool results gets one check per user request: the model
   goes through the request part by part against the tool results. The new
   turn replaces the answer only if it makes tool calls that have not already
   failed. The server remembers the ids of those calls, so the next final
   answer of the same request goes out as is. An answer that ends by asking the
   user something is not checked.

A request with `tool_choice: "none"` gets none of the above. If the model
calls a tool anyway, it is asked once more with a note that tools are not
available; if it still calls one, the calls are dropped and its text goes out
with `finish_reason: "stop"`, so no tool call reaches the client.

A pass that asks the model again renders a conversation the client never
sends back, so it saves no prefix checkpoint of it. The first pass plans its
prompt-end checkpoint as an ordinary request does, even when its prompt
continues an Agent Turn Cache checkpoint: if a later pass replaces the turn,
the client's next request continues from there.

Each request logs one `[tool-checks]` line with what ran. On a streaming
request, `delta.reasoning_content` still streams live as tokens arrive
(including across any check or retry pass), while post-`</think>`
`content` and `tool_calls` are held until the checks finish. The server
sends `: keep-alive` comments while waiting on checks. Requests without
tools and the Anthropic and Responses endpoints are served as before.

`--no-tool-checks` turns the checks off for the server; `"tool_checks": false`
(top level or under `extra_body`) turns them off for one request, and
`"tool_checks": true` turns them on when the server has them off.

The checks run for every arch, including Muse Glimmer
(`muse_glimmer` / `muse-glimmer`); use `--no-tool-checks` or a per-request
`"tool_checks": false` to turn them off (see ENVIRONMENT.md).

---

## POST `/v1/chat/completions` (OpenAI-compatible)

### Supported Request Parameters

| Parameter | Type | Default | Description | Status |
|-----------|------|---------|-------------|--------|
| `model` | string | server default | Model identifier | ✅ |
| `messages` | array | required | Conversation messages | ✅ |
| `stream` | bool | `false` | SSE streaming | ✅ |
| `max_tokens` | int | 4096 | Max output tokens | ✅ |
| `max_output_tokens` | int | 4096 | Alias for max_tokens | ✅ |
| `max_completion_tokens` | int | 4096 | Alias for max_tokens | ✅ |
| `temperature` | float | 0.0 | Sampling temperature (0 = greedy) | ✅ |
| `top_p` | float | 1.0 | Nucleus sampling threshold | ✅ |
| `top_k` | int | 0 | Top-k filtering (0 = disabled) | ✅ |
| `seed` | int | 0 | Random seed for reproducibility | ✅ |
| `frequency_penalty` | float | 0.0 | Penalize frequent tokens (range: -2.0 to 2.0) | ✅ |
| `presence_penalty` | float | 0.0 | Penalize present tokens (range: -2.0 to 2.0) | ✅ |
| `repetition_penalty` | float | 1.0 | HF-style multiplicative penalty (>1 penalizes) | ✅ |
| `rep_pen` | float | 1.0 | Alias for repetition_penalty | ✅ |
| `rep_window` | int | 256 | Token lookback window for penalties | ✅ |
| `tools` | array | none | Tool/function definitions | ✅ |
| `tool_checks` | bool | server (`on`) | Tool-use checks for this request (see [Tool-Use Checks](#tool-use-checks)) | ✅ |
| `reasoning` | object | — | Reasoning effort control (`{"effort":"medium"}`) | ✅ |
| `chat_template_kwargs` | object | — | Direct template control (`{"enable_thinking":true}`). Jinja templates (e.g. qwen4exp) also accept `preserve_thinking` (bool): whether earlier assistant turns replay their recorded `reasoning_content` inside `<think>...</think>` (default: template's own default, typically true) | ✅ |
| `stop` | string/array | — | Stop sequences | ✅ |
| `ignore_eos` | bool | `false` | An end token does not stop the reply: it runs to `max_tokens`. For load tests that replay recorded reply lengths (Qwen models) | ✅ |
| `n` | int | — | Number of completions | ❌ TODO |
| `logprobs` | bool | — | Return log probabilities | ❌ TODO |
| `top_logprobs` | int | — | Number of top logprobs per token | ❌ TODO |
| `response_format` | object | — | Structured output: `json_object`, or `json_schema` with a schema the reply follows exactly (grammar-constrained decoding) | ✅ |
| `tool_choice` | string/object | — | Tool choice; `required` or a named function forces a tool call | ✅ |
| `logit_bias` | object | — | Per-token logit adjustments | ❌ TODO |
| `user` | string | — | End-user identifier (tracking) | ❌ TODO |
| `stream_options` | object | — | For locally generated chats, set `include_usage` to `false` to omit the final usage chunk. `true` includes the chunk and sets `usage: null` on other chunks. Omitting the option keeps Lucebox's existing final usage chunk. | ✅ `include_usage` |

### Response Fields

| Field | Status |
|-------|--------|
| `id` | ✅ `chatcmpl_<hex>` |
| `object` | ✅ `"chat.completion"` / `"chat.completion.chunk"` |
| `model` | ✅ |
| `choices[].message.role` | ✅ |
| `choices[].message.content` | ✅ |
| `choices[].message.reasoning_content` | ✅ (also `reasoning` and `reasoning_details` on non-streaming replies) |
| `choices[].message.tool_calls` | ✅ |
| `choices[].finish_reason` | ✅ (`stop`, `length`, `tool_calls`) |
| `choices[].finish_details` | ✅ (when thinking budget is opted in; non-streaming and final stream chunk) |
| `choices[].delta` (streaming) | ✅ (`reasoning_content` default, `content`, incremental `tool_calls`) |
| `usage.prompt_tokens` | ✅ |
| `usage.completion_tokens` | ✅ |
| `usage.completion_tokens_details.reasoning_tokens` | ✅ (non-streaming and terminal stream usage chunk) |
| `usage.total_tokens` | ✅ |
| `choices[].logprobs` | ❌ TODO |

---

## POST `/v1/messages` (Anthropic-compatible)

### Supported Request Parameters

| Parameter | Type | Default | Description | Status |
|-----------|------|---------|-------------|--------|
| `model` | string | server default | Model identifier | ✅ |
| `messages` | array | required | Conversation messages | ✅ |
| `system` | string/array | — | System prompt (top-level) | ✅ |
| `stream` | bool | `false` | SSE streaming | ✅ |
| `max_tokens` | int | 4096 | Max output tokens | ✅ |
| `temperature` | float | 0.0 | Sampling temperature | ✅ |
| `top_p` | float | 1.0 | Nucleus sampling | ✅ |
| `top_k` | int | 0 | Top-k filtering | ✅ |
| `seed` | int | — | Random seed | ✅ |
| `frequency_penalty` | float | 0.0 | Penalize frequent tokens | ✅ |
| `presence_penalty` | float | 0.0 | Penalize present tokens | ✅ |
| `thinking` | object | — | Thinking mode (`{"type":"enabled"}`) | ✅ |
| `tools` | array | — | Tool definitions | ✅ |
| `tool_choice` | string/object | — | Tool choice; `any` or a named tool forces a tool call | ✅ |
| `output_format` | object | — | Structured output (`{"type":"json_schema","schema":{...}}`) | ✅ |
| `stop_sequences` | array | — | Stop sequences | ✅ |
| `metadata` | object | — | Request metadata (tracing) | ❌ TODO |

### Response Structure

Follows Anthropic Messages API structure with `content` blocks:
- `type: "text"` — text content (`text_delta` when streaming)
- `type: "thinking"` — reasoning/thinking content (`thinking_delta` when streaming)
- `type: "tool_use"` — tool call (incremental `input_json_delta` when streaming)

When the thinking budget is opted in, `finish_details` is included at the top
level of non-streaming responses and `message_delta` stream events.

---

## POST `/v1/responses` (OpenAI Responses API)

### Supported Request Parameters

| Parameter | Type | Default | Description | Status |
|-----------|------|---------|-------------|--------|
| `model` | string | server default | Model identifier | ✅ |
| `input` | string/array | required | Input messages or text | ✅ |
| `instructions` | string | — | System instructions | ✅ |
| `stream` | bool | `false` | SSE streaming | ✅ |
| `max_output_tokens` | int | 4096 | Max output tokens | ✅ |
| `temperature` | float | 0.0 | Sampling temperature | ✅ |
| `top_p` | float | 1.0 | Nucleus sampling | ✅ |
| `seed` | int | — | Random seed | ✅ |
| `frequency_penalty` | float | 0.0 | Penalize frequent tokens | ✅ |
| `presence_penalty` | float | 0.0 | Penalize present tokens | ✅ |
| `reasoning` | object | — | Reasoning effort | ✅ |
| `tools` | array | — | Tool definitions | ✅ |
| `tool_choice` | string/object | — | Tool choice / force tool usage | ✅ |
| `parallel_tool_calls` | bool | — | Allow parallel tool calls | ❌ TODO 🔴 |
| `store` | bool | — | Persist response | ❌ TODO 🔴 |
| `include` | array | — | Include extra response fields | ❌ TODO 🔴 |
| `text` | object | — | Structured output (`{"format":{"type":"json_schema","schema":{...}}}`) | ✅ |
| `service_tier` | string | — | Routing hint | ❌ TODO 🔴 |
| `previous_response_id` | string | — | Multi-turn chaining | ❌ TODO |

### Reasoning, tool-call output, and replay

Both JSON responses and the stream's `response.completed.response.output` (or
`response.incomplete.response.output`) emit items in generation order:

1. An optional `reasoning` item (`id: "rs_..."`, `status: "completed"`,
   `summary: [{"type": "summary_text", "text": "..."}]`) when reasoning text
   was produced.
2. An assistant `message` item (its text may be empty).
3. One `function_call` item per tool call.

When `reasoning` is present, it takes `output_index` 0, `message` takes 1, and
`function_call` items take 2, 3, and so on. Without reasoning, `message` starts
at `output_index` 0.

Every Responses SSE event carries a monotonic `sequence_number` (`0, 1, 2, ...`):
- **Reasoning**: `response.output_item.added` →
  `response.reasoning_summary_part.added` →
  `response.reasoning_summary_text.delta` →
  `response.reasoning_summary_text.done` →
  `response.reasoning_summary_part.done` → `response.output_item.done`.
- **Message**: `response.output_item.added` → `response.content_part.added` →
  `response.output_text.delta` → `response.output_text.done` →
  `response.content_part.done` → `response.output_item.done`.
- **Tool calls**: `response.output_item.added` → incremental
  `response.function_call_arguments.delta` →
  `response.function_call_arguments.done` → `response.output_item.done`,
  keeping a consistent item ID and `output_index`.

Both non-streaming responses and terminal streaming payloads
(`response.completed` / `response.incomplete`) include
`usage.output_tokens_details.reasoning_tokens`.

For a multi-turn follow-up, append the completed output items to `input`, then
append one `function_call_output` per call using its `call_id`. Any non-empty
`reasoning` item attaches to the assistant turn's reasoning trace, and the
assistant message plus immediately following calls normalize to one assistant
turn. Tool memory replays the original generated turn once when available;
otherwise the server keeps the prose and structured calls together for the
model's chat template to render in its native format.

### Tool namespaces

`tools` may group functions in a namespace, as Codex does with the tools of each
MCP server and with those for its sub-agents:

```json
{"type": "namespace", "name": "mcp__tickets", "description": "Look a ticket up before you answer.",
 "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}]}
```

The model gets each function under one name: `mcp__tickets__lookup`, or
`mcp__tickets.lookup` on Muse, whose template has a form for namespaces. On the
other models the namespace's description goes ahead of its first function's. A
`function_call` item names the function as the client declared it:

```json
{"type": "function_call", "id": "call_1a2b", "call_id": "call_1a2b", "status": "completed",
 "name": "lookup", "namespace": "mcp__tickets", "arguments": "{}"}
```

Send the item back in `input` as it is, followed by a `function_call_output`
with its `call_id`.

---

## Sampling Chain

The sampler applies penalties and sampling in this order:

```
logits (from GPU)
  → repetition_penalty (multiplicative, HF-style)
  → frequency_penalty + presence_penalty (additive, OpenAI-style)
  → top_k filtering
  → temperature softmax
  → top_p (nucleus) filtering
  → random draw (or argmax if temp=0)
```

All penalties respect `rep_window` (default 256 tokens lookback).

When `temperature = 0`:
- Penalties are still applied to logits
- Argmax is used (deterministic, no random sampling)
- Speculative decode is enabled only when no logit processing is needed

---

## Streaming

- **OpenAI Chat Completions (`/v1/chat/completions`)**: `text/event-stream` with
  `data: {...}\n\n` chunks, ending with `data: [DONE]\n\n`. Streams
  `delta.reasoning_content` live by default (without duplicating
  `delta.reasoning` in every chunk), including when `tool_checks` is enabled
  (post-`</think>` `content` and `tool_calls` wait for the check gate). Emits
  `choices[0].finish_details` (when thinking budget is opted in) on the final
  choice chunk and `usage.completion_tokens_details.reasoning_tokens` in the
  terminal usage chunk.
- **Anthropic Messages (`/v1/messages`)**: SSE with `event: message_start`,
  `content_block_start`, `content_block_delta` (`thinking_delta`, `text_delta`,
  `input_json_delta`), `content_block_stop`, `message_delta` (including
  `finish_details` when thinking budget is opted in), and `message_stop`.
- **OpenAI Responses (`/v1/responses`)**: SSE events with monotonic
  `sequence_number`: `response.created`, `response.output_item.added` / `.done`,
  reasoning events (`response.reasoning_summary_part.*`,
  `response.reasoning_summary_text.*`), message events
  (`response.content_part.*`, `response.output_text.*`), tool-call events
  (`response.function_call_arguments.delta` / `.done`), and
  `response.completed` or `response.incomplete` (with
  `usage.output_tokens_details.reasoning_tokens`).
- **Incremental tool-call arguments**: Across `/v1/chat/completions`,
  `/v1/responses`, and `/v1/messages`, tool-call arguments stream
  incrementally as the model generates them (rather than waiting for
  end-of-stream), except when held behind a `tool_checks` gate or a safety
  fallback (`tool_choice: "none"`, undeclared tools, or calls quoted inside
  `<think>`).
- During long prefill or cleanup phases with no token data, the server emits a
  valid SSE comment (`: keep-alive`) every 15 seconds. Clients ignore the
  comment as payload while HTTP body-idle timers remain active. If the peer
  closes, the server propagates cancellation into the backend at its next safe
  prefill or decode boundary.

---

## Features

| Feature | Status | Notes |
|---------|--------|-------|
| Multi-turn conversation | ✅ | Full message history |
| Tool/function calling | ✅ | XML and JSON tool parsing |
| Stop sequences | ✅ | OpenAI `stop` and Anthropic `stop_sequences` |
| Thinking/reasoning | ✅ | OpenAI `reasoning.effort`, Anthropic `thinking.type` |
| Prefix cache (memory) | ✅ | Automatic KV cache reuse |
| Prefix cache (disk) | ✅ | Persistent across restarts |
| PFlash (speculative prefill) | ✅ | Compresses long prompts |
| Client disconnect detection | ✅ | Aborts generation on disconnect |
| CORS | ✅ | Enabled by default |
| Tool memory | ✅ | Caches tool call results |

---

## TODO

### 🔴 High Priority (used by Codex and/or Claude Code)

These parameters are sent by real Codex CLI or Claude Code clients. Missing
support causes errors or silent feature degradation.

| Feature | Used By | Notes |
|---------|---------|-------|
| **`parallel_tool_calls`** | Codex (Responses API) | Codex always sends `true`. Can accept and ignore (we serialize calls). |
| **`store`** | Codex (Responses API) | Controls response persistence. Accept field; can be no-op locally. |
| **`include`** | Codex (Responses API) | Controls what's included in response events. Accept field. |
| **`service_tier`** | Codex (Responses API) | Routing hint (e.g., `"default"`). Accept and ignore. |

### 🟡 Medium Priority

| Feature | Used By | Notes |
|---------|---------|-------|
| **`metadata`** | Claude Code (Anthropic) | Request metadata for tracing. Accept and ignore. |
| **Input validation** | — | Clamp penalty ranges [-2,2], reject invalid params with 400. |
| **`previous_response_id`** | Codex (Responses API) | Multi-turn response chaining (we handle via `input` already). |

### 🟢 Low Priority

| Feature | Notes |
|---------|-------|
| **`logprobs` / `top_logprobs`** | Token probabilities in response. Debugging/analysis only. |
| **`n` (multiple completions)** | Generate N choices per request. No known agent uses this. |
| **`logit_bias`** | Per-token logit adjustments. |
| **`user`** | End-user identifier (tracking only). |
| **`prompt_cache_key`** | Codex sends this for server-side caching hints. We have our own prefix cache. |

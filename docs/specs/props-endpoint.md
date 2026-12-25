# `/props` endpoint

A design spec for `luce_server`'s `/props` capability-advertising
endpoint. `/props` is the operator-facing introspection surface: a
single GET that returns enough JSON for a dashboard, a deployment
healthcheck, or a client SDK to know what this server can do and
how it's configured.

This spec covers the URL contract, response shape, per-field
semantics, schema versioning, and backward-compatibility rules.

## 1. Background

There is no industry-standard "what can this LLM server do?"
endpoint. OpenAI exposes `/v1/models` for the model list; Anthropic
exposes nothing equivalent; llama.cpp has `/props` historically as
a server-state snapshot. luce_server's `/props` extends that
tradition with structured capability advertising for:

- The set of HTTP endpoints exposed
- Reasoning / thinking-budget capability (which effort tiers, what
  budgets)
- Speculative-decode + tool-calling capability
- The loaded model card and its derived settings
- Prefix cache + full cache occupancy
- PFlash (speculative prefill compression) state
- Default sampler params and context length

The intent is "everything an operator needs to verify a deployment
is configured correctly without having to read the startup banner
or grep the process listing."

## 2. Request

```
GET /props HTTP/1.1
```

| Aspect | Detail |
|---|---|
| Method | `GET` |
| Path | `/props` |
| Auth | None. Same posture as `/health` — accessible without bearer token so deployment probes work. |
| Caching | Response is generated per-request and is not cacheable. Fields may change between requests (e.g. `prefix_cache.in_use`, `full_cache.lifetime_hits`). |
| CORS | Allowed by default. Operators can disable with `--no-cors`. |

`/props` never blocks on the worker thread. It reads atomic
counters and config snapshots only. A long-running generate
request will not delay a `/props` response.

## 3. Response

`Content-Type: application/json`. Top-level structure:

```json
{
  "api":                          { "endpoints": [ … ] },
  "budget_envelope":              { … },
  "build_info":                   "luce-dflash v<ver> props_schema=<n>",
  "capabilities":                 { … },
  "daemon":                       { "alive": true },
  "default_generation_settings":  { … },
  "full_cache":                   { … },
  "memory":                       { … },
  "model":                        { … },
  "model_alias":                  "<string>",
  "model_card":                   { … } | null,
  "model_path":                   "<string>",
  "pflash":                       { … },
  "prefix_cache":                 { … },
  "reasoning":                    { … },
  "runtime":                      { … },
  "sampling":                     { "capabilities": { … } },
  "server":                       { "name": "<string>", "version": "<string>", "props_schema": <int> },
  "speculative":                  { "enabled": <bool>, "ddtree_budget": <int|null> },
  "speculative_mode":             "off" | "dflash" | "pflash",
  "tool_replay":                  { … }
}
```

All top-level keys are required and always emitted, by
`build_props_body` or (for `memory`) by the `/props` handler. Optional nested fields may be `null` when the
corresponding feature is disabled (e.g. `pflash.threshold` when
`pflash.enabled = false`; `speculative.ddtree_budget` when
`speculative.enabled = false`). `model_card` itself is `null` when
the server fell through to family or hard fallback (no sidecar
matched).

## 4. Per-section field semantics

### 4.1 `api`

```json
"api": {
  "endpoints": [
    "GET /health",
    "GET /props",
    "GET /v1/models",
    "POST /v1/chat/completions",
    "POST /v1/messages",
    "POST /v1/messages/count_tokens",
    "POST /v1/responses"
  ]
}
```

`endpoints` is an unordered list of method-and-path strings the
server actually handles. Extension points (e.g. tool-call
endpoints, embedding endpoints) appear here when implemented.

### 4.2 `budget_envelope`

```json
"budget_envelope": {
  "model_card_source":       "share/model_cards/qwen3.6-27b.json",
  "default_max_tokens":      32768,
  "hard_limit_reply_budget": 512,
  "think_max_tokens":        32256,
  "effort_tiers": {
    "low":    4032,
    "medium": 16128,
    "high":   32256,
    "x-high": 56832,
    "max":    81408
  }
}
```

The runtime-resolved budget knobs driving the thinking-budget
envelope. These are always-present, even when no sidecar was loaded
(see §4.10 `model_card`). They may differ from the authored card
values because of CLI overrides (`--default-max-tokens`,
`--think-max-tokens`, `--reasoning-effort-<tier>`) and the
absolute-tier ceiling clamping (spec §3.5).

- `model_card_source` — string, always present. The lookup hit that
  produced these values: one of `share/model_cards/<file>.json`,
  `family:<arch>`, or `hard-fallback`. Matches the startup banner.
- `default_max_tokens` — effective combined cap (reasoning + reply)
  applied when a request omits `max_tokens`. May diverge from
  `model_card.max_tokens` if the operator passed `--max-tokens` or
  `--default-max-tokens`.
- `hard_limit_reply_budget` — effective reply-reserve ceiling in
  tokens.
- `think_max_tokens` — effective phase-1 (reasoning) ceiling.
  Derived as `default_max_tokens − hard_limit_reply_budget` unless
  `--think-max-tokens` overrides.
- `effort_tiers` — phase-1 budgets per `reasoning.effort` tier.
  Resolved from the card's `reasoning_effort_tiers` (if present),
  then computed from `max_tokens` / `complex_problem_max_tokens` per
  spec §3.3, then clamped to `max_ctx − hard_limit_reply_budget`
  per §3.5. May differ from `model_card.reasoning_effort_tiers`
  because of that clamp.

`budget_envelope` is the source of truth for what the server will
actually do with a request; `model_card` (§4.10) is the source of
truth for what the authored card says.

### 4.3 `build_info`

```
"build_info": "luce-dflash v0.0.0+cpp props_schema=3"
```

A single string carrying: server name, build version, and the
**`props_schema` version**. Schema version bumps when the response
shape changes in a non-backward-compatible way (see §5).

### 4.4 `capabilities`

```json
"capabilities": {
  "reasoning_supported":   true,
  "speculative_supported": true,
  "tools_supported":       true
}
```

Coarse-grained boolean feature flags. Each corresponds to a major
client capability:

- `reasoning_supported` — server accepts `thinking:{type:"enabled"}`
  and `reasoning:{effort:...}` request fields. If `false`, those
  fields are silently ignored.
- `speculative_supported` — DDTree speculative decode is wired up
  for the loaded backend. If `false`, requests run pure AR.
- `tools_supported` — server accepts `tools` and `tool_choice`
  fields and emits `tool_calls` blocks. If `false`, those fields
  are ignored.

### 4.5 `daemon`

```json
"daemon": { "alive": true }
```

`alive` is `true` if the model backend is loaded and ready. A
`false` value indicates the server is up but the daemon thread
crashed or is restarting. Healthchecks should treat `false` as a
failure even if HTTP returns 200.

### 4.6 `default_generation_settings`

```json
"default_generation_settings": {
  "min_p":          0.0,
  "n_ctx":          98304,
  "repeat_penalty": 1.0,
  "temperature":    0.0,
  "top_k":          0,
  "top_p":          1.0
}
```

The default sampler values the server applies when a request omits
the corresponding field. `n_ctx` is the maximum prompt+output
context length (= `--max-ctx`).

Field names use llama.cpp conventions (`repeat_penalty`, not
`repetition_penalty`) for compatibility with `/props` consumers
written against llama-server.

Each value is the loaded model card's `sampling` value when the card
sets one, else the server's hard-coded default (`temperature=0.0`,
`top_p=1.0`, `top_k=0`, `min_p=0.0`, `repeat_penalty=1.0`). The loaded
card is the model's sidecar card, else the family fallback for its
architecture (`model_card_source` says which). A card
with `default_sampling: greedy` reports the hard-coded values: a
request that sets no temperature decodes greedily, and the card's
`sampling` block fills in only for a request that sets a temperature
above 0. The block itself is under `model_card` (§4.10).

### 4.7 `full_cache`

```json
"full_cache": {
  "capacity":      0,
  "disk_bytes":    0,
  "enabled":       false,
  "in_use":        0,
  "lifetime_hits": 0,
  "disk_enabled": false,
  "disk_budget_mb": 131072,
  "disk_ttl_hours": 72
}
```

The full-prompt cache (disk-backed). When `enabled = false`,
`capacity`, `in_use`, `lifetime_hits`, and `disk_bytes` are all
zero and ignored.

`disk_enabled` reports whether the separate SSD session cache initialized
successfully. It can be false even when RAM caching is enabled, for example
when the cache directory cannot be created or is locked by another server.
`disk_budget_mb` is the configured disk cap in MiB (1,048,576 bytes per unit),
and `disk_ttl_hours` is the idle expiry in hours (`0` means never expire).
These configured values remain present when `disk_enabled` is false; they
do not report live disk usage or the cap after the free-space clamp.

Counters use atomic loads (`std::memory_order_relaxed`); the
snapshot is tear-free per field but the set of fields is **not
internally consistent** — e.g. `in_use` and `lifetime_hits` may
correspond to slightly different points in wall time. Acceptable
for an introspection report; not safe for control-flow decisions.

### 4.8 `model`

```json
"model": {
  "arch":         "qwen35",
  "draft_path":   "/path/to/draft.gguf" | null,
  "tokenizer_id": "qwen3" | null
}
```

`arch` is the `general.architecture` value from the loaded GGUF,
normalized. `draft_path` is the speculative-decode draft model
path, or `null` when no draft is loaded. `tokenizer_id` is a
best-effort tokenizer family hint from GGUF metadata.

### 4.9 `model_alias` and `model_path`

`model_alias` is the value clients should pass as the `model` field
in chat/responses requests (defaults to `"luce"`; override with
`--model-name`).

`model_path` is the absolute filesystem path of the loaded target
GGUF. Useful for "which weights is this server actually serving"
checks.

### 4.10 `model_card`

```json
"model_card": {
  "name":                       "Qwen3.6 27B",
  "source":                     "https://huggingface.co/Qwen/Qwen3.6-27B",
  "verified_at":                "2026-05-23",
  "max_tokens":                 32768,
  "complex_problem_max_tokens": 81920,
  "sampling": {
    "temperature":        1.0,
    "top_p":              0.95,
    "top_k":              20,
    "min_p":              0.0,
    "presence_penalty":   0.0,
    "repetition_penalty": 1.0
  },
  "reasoning_effort_tiers": {
    "low":    4032,
    "medium": 16128,
    "high":   32256,
    "x-high": 56832,
    "max":    81408
  }
}
```

The on-disk model-card sidecar that was loaded for this run,
emitted **verbatim** (1:1 with the JSON in
`share/model_cards/<name>.json`). The shape validates against
[`share/model_cards/_schema.json`](../../share/model_cards/_schema.json) —
all of `name`, `source`, `verified_at`, `max_tokens`,
`complex_problem_max_tokens`, `sampling`, `reasoning_effort_tiers`,
`download_urls`, and `notes` appear here exactly as the sidecar
author wrote them.

`model_card` is `null` when the server fell through to a per-family
fallback or the hard fallback (no `share/model_cards/<stem>.json`
matched the loaded GGUF's `general.name`). In that case the resolved
budget knobs still appear under `budget_envelope` (§4.2), tagged
with `model_card_source` = `"family:<arch>"` or `"hard-fallback"`.

The `source` field inside `model_card` is the **upstream model-card
URL** (e.g. the HuggingFace card the sidecar was transcribed from),
NOT the filepath the server loaded. The filepath / lookup-hit label
lives at `budget_envelope.model_card_source` (§4.2). This split
keeps the on-disk sidecar contract pure (authored JSON, schema-validated)
and the runtime-resolution metadata in its own section.

For the runtime-resolved budget values (`default_max_tokens`,
`think_max_tokens`, effort tiers post-clamp) the server will actually
apply, see `budget_envelope` (§4.2).

See [`docs/specs/model-cards.md`](model-cards.md) for the sidecar
format and resolution order.

### 4.11 `pflash`

```json
"pflash": {
  "drafter_gguf": null,
  "enabled":     false,
  "keep_ratio":  null,
  "mode":        "off",
  "skip_park":   null,
  "threshold":   null
}
```

PFlash (speculative prefill compression) state. When `enabled =
false` and/or `mode = "off"`, all other fields are `null`. When
enabled, fields carry the runtime configuration:

- `mode` — `"off" | "on"` (`--pflash`)
- `threshold` — prompts at least this many tokens long are compressed
- `keep_ratio` — fraction of tokens retained after compression
- `drafter_gguf` — path to the compression drafter GGUF
- `skip_park` — whether to skip park/unpark (large-VRAM GPUs)

### 4.12 `prefix_cache`

```json
"prefix_cache": {
  "capacity":                       0,
  "in_use":                         0,
  "lifetime_hits":                  0,
  "agent_turn_enabled":             false,
  "max_resident_bytes":             4294967296,
  "resident_bytes":                 0,
  "budget_skips":                   0,
  "capture_attempts":               0,
  "capture_failures":               0,
  "capture_stall_ms_total":         0.0,
  "capture_stall_ms_max":           0.0,
  "restore_attempts":               0,
  "restore_invalidations":          0,
  "restore_stall_ms_total":         0.0,
  "restore_stall_ms_max":           0.0
}
```

The inline prefix cache (system-prompt KV reuse). Same atomic /
non-strictly-consistent semantics as `full_cache` (§4.7).
`capacity = 0` means the cache is disabled. `max_resident_bytes` and
`resident_bytes` cover committed copied checkpoints used by concurrent paged
serving; a maximum of `0` means unlimited. `budget_skips` counts captures
declined because the eligible LRU entries, alone or together, could not make
enough room (or the checkpoint is larger than the whole budget).

The capture and restore counters expose synchronous time spent copying
checkpoint state on the scheduler thread. `*_attempts` include successful and
unsuccessful operations, totals are cumulative milliseconds, and maxima are
the largest single measured operation. A failed capture increments
`capture_failures`; an unusable restore increments `restore_invalidations`.

### 4.13 `reasoning`

```json
"reasoning": {
  "default":         null | "none" | "low" | "medium" | "high" | "x-high" | "max",
  "supported":       true,
  "supported_efforts": ["low", "medium", "high", "x-high", "max"]
}
```

Reasoning capability:

- `supported` — does the server accept `reasoning.effort` and
  `thinking:{type:"enabled"}` request fields. When `false`, those
  fields are silently ignored (and the rest of this section can be
  ignored).
- `supported_efforts` — the effort words the active chat codec
  natively exposes (Qwen codecs list all five: `low`, `medium`,
  `high`, `x-high`, `max`; DeepSeek codecs list `low`, `high`, `max`;
  when no codec is active the list is empty). Request controls and
  `--reasoning-effort` still accept all five Lucebox budget tiers
  plus `none`, mapping intermediate tiers (`medium`, `x-high`) to
  their configured budget tier and the codec's closest native word.
- `default` — configured via `--reasoning-effort`. Applied when a
  request omits explicit reasoning or thinking controls (`"none"`
  disables thinking by default; `"low"`..`"max"` enables thinking at
  that budget tier). `null` leaves thinking at the model's own
  default. Any explicit client control overrides `default`.

See [`docs/specs/thinking-budget.md`](thinking-budget.md) §4 for
the per-tier semantics.

### 4.14 `sampling.capabilities`

```json
"sampling": {
  "capabilities": {
    "supports_frequency_penalty": true,
    "supports_seed":              true,
    "supports_temperature":       true,
    "supports_top_k":             true,
    "supports_top_p":             true
  }
}
```

Which sampler fields the server honors on requests. A `false`
value means the field is silently ignored in request bodies.
Clients can use this to skip sending unsupported fields and avoid
confusion when behavior doesn't match the request.

The `sampling` object intentionally nests `capabilities` for
future expansion (e.g. `sampling.defaults`, though that lives in
§4.6 today).

### 4.15 `speculative`

```json
"speculative": {
  "ddtree_budget": 22
}
```

Speculative-decode runtime state. When `capabilities.speculative_supported = false`,
this section is omitted entirely.

- `ddtree_budget` — current DDTree budget (= `--ddtree-budget`).

Future fields: `accept_rate`, `lookahead_depth`, `draft_model_id`
— added as the speculative-decode surface grows.

### 4.16 `runtime`

```json
"runtime": {
  "backend":         "cuda",
  "fa_window":       2048,
  "kv_cache_k":      "q4_0",
  "kv_cache_v":      "q4_0",
  "lazy_draft":      false,
  "target_sharding": false,
  "chunk":           512,
  "target_device":   "auto:0",
  "draft_device":    "auto:0"
}
```

Runtime knobs resolved at startup. These reflect the effective
configuration the server is running with — CLI overrides, model-
card-driven defaults, and binary fallback defaults are all
collapsed into one snapshot. Bench/snapshot tooling reads this
wholesale into `result.json.server_info` so post-hoc forensics on
configuration drift between runs is possible.

- `backend` — active compute backend: `"cuda" | "hip" | "cpu"`.
- `fa_window` — sliding-window attention window in tokens.
- `kv_cache_k` / `kv_cache_v` — effective KV cache dtypes (e.g.
  `"q4_0"`, `"tq3_0"`, `"f16"`). Operator's CLI choice when set,
  otherwise the binary's auto-default (`tq3_0` when
  `max_ctx > 6144`, else `q4_0`, on CUDA).
- `lazy_draft` — whether the decode draft is parked when idle.
- `target_sharding` — true when the target model is layer-split
  across multiple GPUs.
- `chunk` — prefill chunk size in tokens. Determines how prompt
  tokens are batched into the target model during prefill.
- `target_device` — resolved target-model device placement string
  (e.g. `"auto:0"`, `"cuda:0"`).
- `draft_device` — resolved draft-model device placement, or
  `null` when no draft model is loaded.

### 4.17 `memory`

```json
"memory": {
  "cache": {
    "location":            "device",
    "capacity_tokens":     131072,
    "live_tokens":         1768,
    "kv_bytes":            908169216,
    "recurrent_bytes":     12271616,
    "draft_feature_bytes": 0,
    "other_bytes":         0,
    "host_state_bytes":    6808576
  },
  "snapshots": {
    "count":        4,
    "host_bytes":   230721792,
    "device_bytes": 0,
    "slots": [
      {"slot": 0, "kind": "prefix", "tokens": 1699, "bytes": 43188608, "location": "host"},
      {"slot": 1, "kind": "prefix", "tokens": 2013, "bytes": 45353088, "location": "host"},
      {"slot": 2, "kind": "prefix", "tokens": 4557, "bytes": 62858368, "location": "host"},
      {"slot": 3, "kind": "prefix", "tokens": 6950, "bytes": 79321728, "location": "host"}
    ]
  },
  "reports_published": 6,
  "process": {"rss_bytes": 100766515200, "peak_rss_bytes": 110348533760}
}
```

Recorded from DeepSeek V4 Flash on Strix Halo (`--profile ds4-strix`)
after a four-turn tool conversation and one compacted request: the
four turn snapshots are all still held.

Where the model's memory goes. The generation thread rebuilds
`cache` and `snapshots` from the backend's real buffers at startup,
after every request, and on snapshot, residency, or dynamic KVFlash
transitions (`reports_published` counts those rebuilds). `process`
and `disk` are read when `/props` is served. All supported backends and layer-split adapters report `cache` and
`snapshots`; when a backend releases its live cache on park or GPU
release, `cache` is `null` (unless kept remote buffers remain) while
preserved host snapshots stay listed under `snapshots`.

- `cache` — the live cache the model decodes from, allocated once
  for `--max-ctx` and reused across requests. In concurrent serving it
  is the paged cache shared by all sequences, plus DeepSeek4's
  per-slot image staging caches when vision is loaded:
  - `location` — `"device"` (a GPU allocation) or `"host"` (a CPU
    buffer). On unified-memory parts such as Strix Halo a device
    allocation is still system RAM.
  - `capacity_tokens` / `live_tokens` — positions one sequence can
    hold and positions currently committed (`null` when serving is
    paged or the cache holds several sequences).
  - `kv_bytes` — attention K/V. `recurrent_bytes` — SSM/conv state
    (Qwen) or compressor and HC state (DeepSeek4).
    `draft_feature_bytes` — DFlash target features kept in the cache
    allocation. `other_bytes` — the rest of the cache allocation
    (rollback and scratch tensors).
  - `host_state_bytes` — live decode state kept in system RAM beside
    the cache (Qwen KVFlash bookkeeping and pinned transfer buffers;
    DeepSeek4 last logits and DSpark feature window), counted by
    allocated capacity: a trimmed buffer still holds its memory.
- `snapshots` — saved prefix-cache snapshots. On discrete GPUs they
  live in system RAM, which is where RAM grows when a long agent
  conversation keeps one per turn. `bytes` includes the allocated
  capacity of host-side copies a snapshot keeps; those copies count
  toward `host_bytes` whatever the buffer's `location`. Before the
  first report the section has `count: 0` and an empty slot list. `kind`: `"prefix"` (turn-boundary cache),
  `"agent_turn"` (`--agent-turn-cache` replay), `"prefill_cache"`
  (`--prefill-cache-slots`), `"disk_staging"` (a disk-cache hit being
  restored).
- `process` — resident (`VmRSS`) and peak (`VmHWM`) memory of the
  server process; `null` where the platform does not report them. The
  peak includes model loading, when weights pass through host memory,
  so compare `rss_bytes` over time to see growth. On unified-memory
  parts RSS also counts the model weights and the cache (about 100 GB
  for the example above).
- `disk` — zero-I/O summary of committed, unexpired SSD prefix-cache
  entries scoped to this model's identity salt and layout (`null`
  when the disk cache is disabled or unused by the active concurrent
  engine):
  - `bytes` / `budget_bytes` — total committed bytes for this model
    and the directory's effective byte budget.
  - `count` — total committed entries for this model before
    truncation.
  - `entries` — up to 32 newest entries (`tokens`, `bytes`,
    `last_used_s`), sorted by `last_used_s` descending, with no
    prompt text, file paths, or hashes.

## 5. Schema versioning

`build_info` includes `props_schema=<n>`. The integer `n` bumps
when the response shape changes in a way that breaks existing
clients. The current schema is `3`.

### 5.0 Changelog

- **`3`** — `pflash` drops `bsa_enabled`, `bsa_alpha` and
  `lm_head_fix`. PFlash reads none of them; they echoed environment
  variables of the removed Qwen3-0.6B drafter.
- **`2`** — `model_card` is now the wholesale on-disk sidecar JSON
  (or `null` when family/hard fallback was used). Runtime-resolved
  budget knobs that used to live under `model_card`
  (`hard_limit_reply_budget`, `think_max_tokens`, `effort_tiers`,
  effective `max_tokens`) moved to a new top-level `budget_envelope`
  section. The `source` field inside `model_card` is now the
  upstream URL from the sidecar; the lookup-hit filepath / label
  lives at `budget_envelope.model_card_source`.
- **`1`** — Initial schema.

### 5.1 Non-breaking changes (no version bump)

- Adding a new top-level section or a new field inside an existing
  section.
- Adding a new entry to `api.endpoints` or `reasoning.supported_efforts`.
- Loosening field bounds (e.g. extending an enum's allowed values).

Clients are required to ignore unknown fields. The schema version
does not bump for additive changes.

### 5.2 Breaking changes (bump `props_schema`)

- Removing a field or section.
- Renaming a field.
- Changing a field's type.
- Tightening field bounds in a way that may invalidate previously
  valid values.

After a bump, the server may continue to emit the old shape under a
compat flag for one minor version; consult the changelog when the
version increments.

## 6. Example: full response

```json
{
  "api": {
    "endpoints": [
      "GET /health",
      "GET /props",
      "GET /v1/models",
      "POST /v1/chat/completions",
      "POST /v1/messages",
      "POST /v1/messages/count_tokens",
      "POST /v1/responses"
    ]
  },
  "budget_envelope": {
    "model_card_source":       "share/model_cards/qwen3.6-27b.json",
    "default_max_tokens":      32768,
    "hard_limit_reply_budget": 512,
    "think_max_tokens":        32256,
    "effort_tiers": {
      "low":    4032,
      "medium": 16128,
      "high":   32256,
      "x-high": 56832,
      "max":    81408
    }
  },
  "build_info": "luce-dflash v0.0.0+cpp props_schema=3",
  "capabilities": {
    "reasoning_supported":   true,
    "speculative_supported": true,
    "tools_supported":       true
  },
  "daemon": { "alive": true },
  "default_generation_settings": {
    "min_p":          0.0,
    "n_ctx":          98304,
    "repeat_penalty": 1.0,
    "temperature":    1.0,
    "top_k":          20,
    "top_p":          0.95
  },
  "full_cache": {
    "capacity":      0,
    "disk_bytes":    0,
    "enabled":       false,
    "in_use":        0,
    "lifetime_hits": 0
  },
  "memory": {
    "cache": {
      "location": "device", "capacity_tokens": 94072, "live_tokens": 9933,
      "kv_bytes": 3275210752, "recurrent_bytes": 156893184,
      "draft_feature_bytes": 209715200, "other_bytes": 2610573312,
      "host_state_bytes": 0
    },
    "snapshots": {
      "count": 1, "host_bytes": 289013760, "device_bytes": 0,
      "slots": [{"slot": 0, "kind": "prefix", "tokens": 1536,
                 "bytes": 289013760, "location": "host"}]
    },
    "reports_published": 5,
    "process": {"rss_bytes": 1460379648, "peak_rss_bytes": 14754349056}
  },
  "model": {
    "arch":         "qwen35",
    "draft_path":   "/.../dflash-draft-3.6-q4_k_m.gguf",
    "tokenizer_id": "qwen3"
  },
  "model_alias": "luce",
  "model_card": {
    "name":                       "Qwen3.6 27B",
    "source":                     "https://huggingface.co/Qwen/Qwen3.6-27B",
    "verified_at":                "2026-05-23",
    "max_tokens":                 32768,
    "complex_problem_max_tokens": 81920,
    "sampling": {
      "temperature":        1.0,
      "top_p":              0.95,
      "top_k":              20,
      "min_p":              0.0,
      "presence_penalty":   0.0,
      "repetition_penalty": 1.0
    },
    "reasoning_effort_tiers": {
      "low":    4032,
      "medium": 16128,
      "high":   32256,
      "x-high": 56832,
      "max":    81408
    }
  },
  "model_path": "/.../Qwen3.6-27B-Q4_K_M.gguf",
  "pflash": {
    "drafter_gguf": null,
    "enabled":     false,
    "keep_ratio":  null,
    "mode":        "off",
    "skip_park":   null,
    "threshold":   null
  },
  "prefix_cache": {
    "capacity":                       0,
    "in_use":                         0,
    "lifetime_hits":                  0,
    "agent_turn_enabled":             false,
    "max_resident_bytes":             4294967296,
    "resident_bytes":                 0,
    "budget_skips":                   0,
    "capture_attempts":               0,
    "capture_failures":               0,
    "capture_stall_ms_total":         0.0,
    "capture_stall_ms_max":           0.0,
    "restore_attempts":               0,
    "restore_invalidations":          0,
    "restore_stall_ms_total":         0.0,
    "restore_stall_ms_max":           0.0
  },
  "reasoning": {
    "default":           null,
    "supported":         true,
    "supported_efforts": ["low", "medium", "high", "x-high", "max"]
  },
  "sampling": {
    "capabilities": {
      "supports_frequency_penalty": true,
      "supports_seed":              true,
      "supports_temperature":       true,
      "supports_top_k":             true,
      "supports_top_p":             true
    }
  },
  "speculative": {
    "ddtree_budget": 22
  }
}
```

## 7. Out of scope

- **Authentication.** Same posture as `/health`: open. A future
  version may add an opt-in auth requirement, but that's a separate
  spec.
- **Per-client capability negotiation.** `/props` is a static
  advertise; there is no `GET /props?for_client=X` form.
- **Server-pushed updates.** `/props` is request-response. There is
  no streaming variant.
- **Runtime metrics** (tokens/sec, accept rate, queue depth).
  Those belong in a dedicated `/metrics` endpoint (Prometheus
  format), not in `/props`. The hits/usage counters here are
  *configuration* state, not *performance* metrics.
- **Multi-model.** The server loads one model; `/props` describes
  it. A multi-model server is out of scope for this design.

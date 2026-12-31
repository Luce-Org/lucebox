# Using Lucebox with Claude Code

This guide covers pointing Claude Code at a local `luce_server`, which serves
the Anthropic Messages API (`POST /v1/messages` and
`POST /v1/messages/count_tokens`), and the server settings that matter for a
coding agent.

Claude Code treats the server as an
[LLM gateway](https://code.claude.com/docs/en/llm-gateway). Anthropic does not
support routing Claude Code to non-Claude models, so report problems here, not
to Anthropic.

## Prerequisites

- **`luce_server`** built and model files downloaded (see
  [Native C++ HTTP server](README.md#native-c-http-server))
- **Claude Code** (step 1)

## 1. Install Claude Code

```bash
curl -fsSL https://claude.ai/install.sh | bash
claude --version
```

Homebrew, WinGet and npm installs are in the
[Claude Code setup guide](https://code.claude.com/docs/en/setup).

## 2. Start the Luce Server

```bash
cd server
./build/luce_server models/Qwen3.6-27B-Q4_K_M.gguf \
  --draft models/draft/dflash-draft-3.6-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 \
  --max-ctx 32768 \
  --model-name luce-dflash
```

Wait until you see:

```
[server] listening on http://127.0.0.1:8080
```

Key points:

| Flag | Why |
|---|---|
| `--host 127.0.0.1` | The server does not check an API key, so keep it on localhost |
| `--max-ctx 32768` | The default is 8192. Every Claude Code request carries its system prompt and tool definitions; the server log shows each request's `prompt_tokens=` beside `max_ctx=` |
| `--model-name luce-dflash` | The name `/v1/models` reports. With one model loaded, the server answers every request with it, whatever `model` the request names |
| No `--max-tokens` | `--max-tokens` and `--default-max-tokens` become a hard cap on every reply (see [Reply length](#reply-length)) |

### Quick smoke test

```bash
curl -s http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -d '{"model":"luce-dflash","max_tokens":64,"messages":[{"role":"user","content":[{"type":"text","text":"Say hi"}]}]}' \
  | python3 -m json.tool
```

The reply has a `content` array with a `"type": "text"` block.

## 3. Point Claude Code at the Server

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_AUTH_TOKEN=local
export ANTHROPIC_MODEL=luce-dflash
export ANTHROPIC_DEFAULT_HAIKU_MODEL=luce-dflash
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768
claude
```

To keep these for every session, put them under `env` in
`~/.claude/settings.json` instead:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8080",
    "ANTHROPIC_AUTH_TOKEN": "local",
    "ANTHROPIC_MODEL": "luce-dflash",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "luce-dflash",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "32768"
  }
}
```

Key points:

| Variable | Why |
|---|---|
| `ANTHROPIC_BASE_URL` | The server root, without `/v1`: Claude Code posts to `/v1/messages?beta=true`, and the server ignores the query string |
| `ANTHROPIC_AUTH_TOKEN` | Any value. It makes Claude Code use this token instead of a claude.ai login; the server does not read it |
| `ANTHROPIC_MODEL` | The model name Claude Code sends. The server serves any name, so use `--model-name`. A name that doesn't start with `claude-` is one Claude Code doesn't know, which `CLAUDE_CODE_MAX_CONTEXT_TOKENS` needs |
| `ANTHROPIC_DEFAULT_HAIKU_MODEL` | Claude Code's background requests use the `haiku` alias; this gives them the same name |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | Claude Code assumes a 1M-token window for a model name it doesn't know. Set it to `--max-ctx` so Claude Code compacts the conversation before the server runs out of context |

Check the connection inside Claude Code with `/status`: the
`Anthropic base URL` line shows `http://127.0.0.1:8080`.

### Non-interactive

```bash
claude -p "Say hi in one word"
```

## 4. Reply Length, Thinking and Temperature

### Reply length

Claude Code asks for up to 32000 output tokens for a model name it doesn't
know (`CLAUDE_CODE_MAX_OUTPUT_TOKENS` changes that). The server lowers a
request's `max_tokens`:

1. to its output cap: the larger of the model card's `max_tokens` and
   `complex_problem_max_tokens` (16000 when no card sets them), or exactly
   `--default-max-tokens` / `--max-tokens` when passed, never above
   `--max-ctx`. The log line is
   `[server] max_tokens=N clamped to max_output_tokens_ceiling=M`.
2. to what the prompt leaves of `--max-ctx`. The log line is
   `[server] max_tokens=N trimmed to M: the prompt takes P of the C-token context`.

With the Qwen3.6 card and `--max-ctx 32768` the cap is 32768, so only step 2
applies. A small `--max-tokens` (for example `--max-tokens 512`) stops every
Claude Code reply at that many tokens.

### Thinking

Thinking is off by default (on for Qwen3.8-Flash-Next, whose template thinks
by default). Claude Code sends `thinking: {"type": "adaptive"}` to a model name
it doesn't know, and the server treats `adaptive` the same as no `thinking`
field, so thinking stays off. To turn it on, either:

- start the server with `--reasoning-effort <tier>` (`low`, `medium`, `high`,
  `x-high` or `max`), which applies to every request that sets no thinking
  control of its own, or
- set `CLAUDE_CODE_ALWAYS_ENABLE_EFFORT=1` in Claude Code, which sends the
  `/effort` level as `output_config.effort`; the server reads it as the
  reasoning effort.

On Qwen3.6, thinking lowers the draft acceptance rate, so replies get slower.

### Temperature

The server uses the request's `temperature` when it has one, then the model
card's sampling defaults (skipped by a card with
`"default_sampling": "greedy"`), then `0` (greedy).

### Images

With a model that has its [vision projector](../docs/image-input.md), Claude
Code can look at PNG and JPEG files, at images you paste, and at screenshots
from MCP servers. The server takes no other formats: when Claude Code reads a
GIF or WebP file, the model gets a note in place of the picture and has to
convert the file first. A session sends all of its images with every request,
and the default limit is 16: start the server with `--max-request-images 0` for
longer ones.

## 5. Troubleshooting

### Claude Code still asks you to log in, or `/status` has no `Anthropic base URL` line

The variables didn't reach the session. Export them in the same shell that runs
`claude`, or use the `settings.json` block above.

### `This model's maximum context length is ...`

The prompt doesn't fit in `--max-ctx`. Restart the server with a larger
`--max-ctx` and set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to the same value.

### Replies stop early

Look for `clamped to max_output_tokens_ceiling` in the server log, and drop
`--max-tokens` or raise `--default-max-tokens`.

### Is the server up?

```bash
curl http://127.0.0.1:8080/health   # {"status":"ok"}
```

### `Model "luce-dflash" isn't recognized · context assumed to be 1m tokens`

`CLAUDE_CODE_MAX_CONTEXT_TOKENS` didn't reach the session, so Claude Code
assumes a 1M window. Set it as in step 3; once Claude Code uses that window, the
warning no longer appears.

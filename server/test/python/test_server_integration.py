"""
Integration tests for the C++ luce_server HTTP API.

Sends real HTTP requests to a running luce_server instance and validates
response structure, SSE streaming, multi-turn conversations, Responses API,
reasoning/thinking, and error handling.

Usage:
    # Start the server first:
    #   ./luce_server model.gguf [--port 8000] [...]
    #
    # Then run:
    #   pytest server/test/python/test_server_integration.py -v --base-url http://localhost:8000
    #   pytest server/test/python/test_server_integration.py -v -m "not slow"  # skip slow tests
    #
    # Or let pytest spawn one for each test module:
    #   pytest server/test/python/test_server_integration.py -v --launch model.gguf

Mirrors test coverage from test_server.py (Python/FastAPI mock tests) but
exercises the real C++ code path end-to-end.
"""

import json
import os

import pytest

pytestmark = pytest.mark.server

# ─── Configuration ─────────────────────────────────────────────────

# Allow overriding model name (must match --model-name in server args)
MODEL_NAME = os.environ.get("MODEL_NAME", "luce")
# Timeout for generation requests (seconds)
GEN_TIMEOUT = int(os.environ.get("GEN_TIMEOUT", "120"))


# ─── Helpers ───────────────────────────────────────────────────────

def post_json(client, path, body, timeout=GEN_TIMEOUT):
    return client.send("POST", path, body, timeout=timeout)


def post_stream(client, path, body, timeout=GEN_TIMEOUT):
    return client.send("POST", path, body, timeout=timeout)


def parse_sse_events(response):
    """Parse SSE stream into list of (event_type, data_dict) tuples."""
    events = []
    event_type = None
    for line in response.iter_lines():
        if line.startswith("event: "):
            event_type = line[7:]
        elif line.startswith("data: "):
            payload = line[6:]
            if payload == "[DONE]":
                events.append(("done", None))
            else:
                try:
                    events.append((event_type, json.loads(payload)))
                except json.JSONDecodeError:
                    events.append((event_type, payload))
            event_type = None
        elif line == "":
            event_type = None
    return events


# ─── Fixtures ──────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client(server_handle):
    """Client for the configured luce_server, verified reachable. Skips the
    module when no server was configured."""
    client = server_handle.client
    try:
        r = client.send("GET", "/health", timeout=5)
        assert r.status_code == 200
    except Exception as e:
        pytest.fail(f"Server not reachable at {client.base_url}: {e}")
    return client


# ═══════════════════════════════════════════════════════════════════
# Health & models endpoints
# ═══════════════════════════════════════════════════════════════════

class TestHealth:
    def test_health_endpoint(self, client):
        r = client.send("GET", "/health", timeout=5)
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_root_returns_health(self, client):
        r = client.send("GET", "/", timeout=5)
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


class TestModels:
    def test_models_endpoint(self, client):
        r = client.send("GET", "/v1/models", timeout=5)
        assert r.status_code == 200
        data = r.json()
        assert data["object"] == "list"
        assert len(data["data"]) >= 1
        assert data["data"][0]["id"] == MODEL_NAME
        assert data["data"][0]["object"] == "model"

    def test_cors_preflight(self, client):
        r = client.send("OPTIONS", "/v1/models", timeout=5,
                        headers={
                            "Origin": "http://localhost:3000",
                            "Access-Control-Request-Method": "GET",
                        })
        assert r.status_code == 204
        assert "Access-Control-Allow-Origin" in r.headers


# ═══════════════════════════════════════════════════════════════════
# POST /v1/chat/completions — non-streaming
# ═══════════════════════════════════════════════════════════════════

class TestChatCompletionsNonStreaming:
    def test_basic_response_structure(self, client):
        r = post_json(client, "/v1/chat/completions", {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "What is 2+2? Reply with just the number."}],
            "stream": False,
            "max_tokens": 16,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["object"] == "chat.completion"
        assert data["id"].startswith("chatcmpl")
        assert data["model"] == MODEL_NAME
        # choices
        assert len(data["choices"]) == 1
        choice = data["choices"][0]
        assert choice["index"] == 0
        assert choice["finish_reason"] in ("stop", "length")
        msg = choice["message"]
        assert msg["role"] == "assistant"
        assert isinstance(msg["content"], str)
        assert len(msg["content"]) > 0
        # usage
        assert data["usage"]["prompt_tokens"] > 0
        assert data["usage"]["completion_tokens"] > 0
        assert data["usage"]["total_tokens"] == (
            data["usage"]["prompt_tokens"] + data["usage"]["completion_tokens"]
        )

    def test_multi_turn_conversation(self, client):
        r = post_json(client, "/v1/chat/completions", {
            "model": MODEL_NAME,
            "messages": [
                {"role": "user", "content": "My name is Alice."},
                {"role": "assistant", "content": "Hello Alice! Nice to meet you."},
                {"role": "user", "content": "What is my name? Reply with just the name."},
            ],
            "stream": False,
            "max_tokens": 16,
        })
        assert r.status_code == 200
        content = r.json()["choices"][0]["message"]["content"]
        assert "Alice" in content

    def test_max_completion_tokens(self, client):
        """max_completion_tokens should be honored."""
        r = post_json(client, "/v1/chat/completions", {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Count from 1 to 1000."}],
            "stream": False,
            "max_completion_tokens": 8,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["usage"]["completion_tokens"] <= 10  # small tolerance

    def test_temperature_zero_is_deterministic(self, client):
        """Two requests with temperature=0 should produce the same output."""
        body = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "What is 7*8? Reply with just the number."}],
            "stream": False,
            "max_tokens": 8,
            "temperature": 0,
        }
        r1 = post_json(client, "/v1/chat/completions", body)
        r2 = post_json(client, "/v1/chat/completions", body)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert (r1.json()["choices"][0]["message"]["content"]
                == r2.json()["choices"][0]["message"]["content"])


# ═══════════════════════════════════════════════════════════════════
# Sampling parameters (temperature, top_p, penalties, seed)
# ═══════════════════════════════════════════════════════════════════

class TestSamplingParameters:
    """Sampling parameters are accepted, and a fixed seed reproduces output."""

    def test_seed_reproducibility(self, client):
        """Same seed + same temperature should produce identical output."""
        body = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Pick a number between 1 and 100."}],
            "stream": False,
            "max_tokens": 16,
            "temperature": 0.8,
            "seed": 42,
        }
        r1 = post_json(client, "/v1/chat/completions", body)
        r2 = post_json(client, "/v1/chat/completions", body)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert (r1.json()["choices"][0]["message"]["content"]
                == r2.json()["choices"][0]["message"]["content"])

    def test_all_sampling_params_combined(self, client):
        """All sampling parameters together should produce valid output."""
        r = post_json(client, "/v1/chat/completions", {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Tell me a joke."}],
            "stream": False,
            "max_tokens": 64,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
            "frequency_penalty": 0.3,
            "presence_penalty": 0.3,
            "repetition_penalty": 1.1,
            "seed": 99,
        })
        assert r.status_code == 200
        content = r.json()["choices"][0]["message"]["content"]
        assert len(content) > 0


# ═══════════════════════════════════════════════════════════════════
# POST /v1/chat/completions — streaming
# ═══════════════════════════════════════════════════════════════════

class TestChatCompletionsStreaming:
    def test_streaming_basic_structure(self, client):
        r = post_stream(client, "/v1/chat/completions", {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Say hello."}],
            "stream": True,
            "max_tokens": 16,
        })
        assert r.status_code == 200
        assert "text/event-stream" in r.headers.get("Content-Type", "")

        events = parse_sse_events(r)
        assert len(events) >= 2  # at least one content chunk + done

        # First data chunk should have role delta
        first = events[0]
        assert first[1]["object"] == "chat.completion.chunk"
        assert first[1]["choices"][0]["delta"].get("role") == "assistant"

        # Last event should be [DONE]
        assert events[-1] == ("done", None)

        # At least one chunk should have content delta
        content_chunks = [
            e for _, e in events
            if e and isinstance(e, dict) and
            e.get("choices") and
            e["choices"][0].get("delta", {}).get("content")
        ]
        assert len(content_chunks) >= 1

    def test_streaming_has_usage_chunk(self, client):
        r = post_stream(client, "/v1/chat/completions", {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
            "max_tokens": 8,
        })
        events = parse_sse_events(r)
        # The last data chunk before [DONE] should have usage info
        data_events = [e for _, e in events if e and isinstance(e, dict)]
        last_data = data_events[-1]
        assert "usage" in last_data
        assert last_data["usage"]["prompt_tokens"] > 0

    def test_streaming_finish_reason_stop(self, client):
        r = post_stream(client, "/v1/chat/completions", {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "What is 1+1? Answer with just the number."}],
            "stream": True,
            "max_tokens": 16,
        })
        events = parse_sse_events(r)
        data_events = [e for _, e in events if e and isinstance(e, dict)]
        # Find the finish_reason chunk
        finish_chunks = [
            e for e in data_events
            if e.get("choices") and e["choices"][0].get("finish_reason")
        ]
        assert len(finish_chunks) >= 1
        assert finish_chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")

    @pytest.mark.slow
    def test_streaming_tools_live_reasoning_no_duplicate_field(self, client):
        """With tools and tool_checks on, delta.reasoning_content streams without delta.reasoning."""
        r = post_stream(
            client,
            "/v1/chat/completions",
            {
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": "Check the weather in Tokyo."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather for a city.",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        },
                    }
                ],
                "reasoning_effort": "high",
                "stream": True,
                "max_tokens": 256,
            },
        )
        assert r.status_code == 200
        events = [e for _, e in parse_sse_events(r) if isinstance(e, dict)]
        role_deltas = 0
        reasoning_text = ""
        for e in events:
            if not e.get("choices"):
                continue
            delta = e["choices"][0].get("delta", {})
            assert "reasoning" not in delta
            if "role" in delta:
                assert delta["role"] == "assistant"
                role_deltas += 1
            if "reasoning_content" in delta:
                reasoning_text += delta["reasoning_content"]
        assert role_deltas == 1
        assert len(reasoning_text) > 0
        usage_chunk = next(e["usage"] for e in reversed(events) if "usage" in e)
        assert usage_chunk["completion_tokens_details"]["reasoning_tokens"] > 0


# ═══════════════════════════════════════════════════════════════════
# POST /v1/chat/completions — reasoning / thinking
# ═══════════════════════════════════════════════════════════════════

class TestReasoning:
    @pytest.mark.slow
    @pytest.mark.parametrize("fields", [
        {"chat_template_kwargs": {"enable_thinking": True}},
        {"reasoning": {"effort": "high"}},  # OpenAI Responses style
        {"reasoning_effort": "medium"},  # OpenAI Chat Completions style
    ], ids=["chat_template_kwargs", "reasoning", "reasoning_effort"])
    def test_reasoning_request_fields_accepted(self, client, fields):
        """Each way of asking for thinking is accepted and still answers."""
        r = post_json(client, "/v1/chat/completions", {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "What is 15 * 17?"}],
            "stream": False,
            "max_tokens": 512,
            **fields,
        })
        assert r.status_code == 200
        choice = r.json()["choices"][0]
        assert choice["message"]["content"]
        if "reasoning_effort" in fields:
            assert "finish_details" in choice


# ═══════════════════════════════════════════════════════════════════
# POST /v1/responses — OpenAI Responses API
# ═══════════════════════════════════════════════════════════════════

def assert_responses_status(response):
    """A 16-token cap can cut the reply: "incomplete" is then the contract."""
    if response["status"] == "incomplete":
        assert response["incomplete_details"] == {"reason": "max_output_tokens"}
    else:
        assert response["status"] == "completed"


class TestResponsesAPI:
    def test_responses_non_streaming(self, client):
        r = post_json(client, "/v1/responses", {
            "model": MODEL_NAME,
            "input": [{"type": "message", "role": "user",
                        "content": "What is 6*7? Reply with just the number."}],
            "stream": False,
            "max_tokens": 16,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["object"] == "response"
        assert_responses_status(data)
        assert data["id"].startswith("resp")
        assert data["model"] == MODEL_NAME
        # output: optional reasoning item first on thinking models, then message
        assert len(data["output"]) >= 1
        msg_items = [it for it in data["output"] if it.get("type") == "message"]
        assert len(msg_items) >= 1, f"expected message item in output: {data['output']}"
        output_item = msg_items[0]
        assert output_item["role"] == "assistant"
        assert output_item["content"][0]["type"] == "output_text"
        text = output_item["content"][0]["text"]
        reasoning_text = "".join(
            part.get("text", "")
            for it in data["output"] if it.get("type") == "reasoning"
            for part in it.get("summary", [])
        )
        assert len(text) > 0 or len(reasoning_text) > 0
        # usage
        assert data["usage"]["input_tokens"] > 0
        assert data["usage"]["output_tokens"] > 0
        assert data["usage"]["total_tokens"] == (
            data["usage"]["input_tokens"] + data["usage"]["output_tokens"]
        )

    def test_responses_string_input(self, client):
        """Responses API accepts a plain string as input."""
        r = post_json(client, "/v1/responses", {
            "model": MODEL_NAME,
            "input": "What is 9+1? Reply with just the number.",
            "stream": False,
            "max_tokens": 16,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["object"] == "response"
        assert_responses_status(data)

    def test_responses_streaming(self, client):
        """POST /v1/responses streaming emits proper SSE lifecycle events."""
        r = post_stream(client, "/v1/responses", {
            "model": MODEL_NAME,
            "input": "Say hello briefly.",
            "stream": True,
            "max_tokens": 16,
        })
        assert r.status_code == 200
        events = parse_sse_events(r)
        event_types = [et for et, _ in events if et]
        assert "response.created" in event_types
        assert "response.output_item.added" in event_types
        assert "response.content_part.added" in event_types
        terminals = {"response.completed", "response.incomplete"}
        assert terminals & set(event_types)
        delta_events = [
            data for et, data in events
            if et == "response.output_text.delta" and data
        ]
        assert any(d.get("delta") for d in delta_events)

        # Find the terminal event and validate structure
        for et, data in events:
            if et in terminals and data:
                assert_responses_status(data["response"])
                assert et == "response." + data["response"]["status"]
                assert "usage" in data["response"]

    def test_responses_developer_role(self, client):
        """Developer role should be accepted (mapped to system internally)."""
        r = post_json(client, "/v1/responses", {
            "model": MODEL_NAME,
            "input": [
                {"type": "message", "role": "developer",
                 "content": "You are a helpful assistant."},
                {"type": "message", "role": "user",
                 "content": "What is 8+8? Reply with just the number."},
            ],
            "stream": False,
            "max_tokens": 16,
        })
        assert r.status_code == 200
        assert r.json()["object"] == "response"

    def test_responses_with_tools(self, client):
        """POST /v1/responses with function tools is accepted."""
        r = post_json(client, "/v1/responses", {
            "model": MODEL_NAME,
            "input": [{"type": "message", "role": "user",
                        "content": "What is the weather in Tokyo?"}],
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "Get weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                },
            }],
            "stream": False,
            "max_tokens": 256,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["object"] == "response"

    @pytest.mark.slow
    def test_responses_reasoning_non_streaming_and_streaming(self, client):
        """/v1/responses emits reasoning items non-streaming and summary deltas streaming."""
        body = {
            "model": MODEL_NAME,
            "input": [{"type": "message", "role": "user", "content": "What is 19 * 23?"}],
            "reasoning": {"effort": "high"},
            "max_output_tokens": 256,
            "temperature": 0,
        }
        r_ns = post_json(client, "/v1/responses", {**body, "stream": False})
        assert r_ns.status_code == 200
        ns = r_ns.json()
        assert ns["output"][0]["type"] == "reasoning"
        assert ns["output"][0]["summary"][0]["type"] == "summary_text"
        assert len(ns["output"][0]["summary"][0]["text"]) > 0
        assert ns["usage"]["output_tokens_details"]["reasoning_tokens"] > 0

        r_s = post_stream(client, "/v1/responses", {**body, "stream": True})
        assert r_s.status_code == 200
        events = [(et, d) for et, d in parse_sse_events(r_s) if isinstance(d, dict)]
        seqs = [d["sequence_number"] for _, d in events]
        assert seqs == list(range(len(events)))
        event_types = [et for et, _ in events]
        assert "response.reasoning_summary_part.added" in event_types
        assert "response.reasoning_summary_text.delta" in event_types
        assert "response.reasoning_summary_text.done" in event_types
        assert "response.reasoning_summary_part.done" in event_types
        terminal = next(
            d["response"]
            for et, d in events
            if et in ("response.completed", "response.incomplete")
        )
        assert terminal["output"][0]["type"] == "reasoning"
        assert terminal["usage"]["output_tokens_details"]["reasoning_tokens"] > 0


# ═══════════════════════════════════════════════════════════════════
# POST /v1/messages — Anthropic Messages API
# ═══════════════════════════════════════════════════════════════════

class TestAnthropicAPI:
    def test_messages_non_streaming(self, client):
        r = post_json(client, "/v1/messages", {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "What is 3+3? Reply with just the number."}],
            "stream": False,
            "max_tokens": 16,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["id"].startswith("msg")
        assert data["type"] == "message"
        assert data["role"] == "assistant"
        assert data["model"] == MODEL_NAME
        assert data["stop_reason"] is not None
        assert len(data["content"]) >= 1
        assert data["content"][-1]["type"] == "text"
        assert len(data["content"][-1]["text"]) > 0
        assert data["usage"]["input_tokens"] > 0
        assert data["usage"]["output_tokens"] > 0

    def test_messages_billing_header_stripped(self, client):
        """Billing header blocks in system should be stripped, not sent to model."""
        billing = "x-anthropic-billing-header: cc_version=2.1.37.0d9; cc_entrypoint=cli; cch=fa690;"
        r = post_json(client, "/v1/messages", {
            "model": MODEL_NAME,
            "system": [
                {"type": "text", "text": billing},
                {"type": "text", "text": "You always reply in uppercase."},
            ],
            "messages": [{"role": "user", "content": "Say hi"}],
            "stream": False,
            "max_tokens": 16,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["type"] == "message"
        assert data["role"] == "assistant"
        # Model should produce output (system wasn't dropped entirely).
        assert len(data["content"]) >= 1
        assert len(data["content"][-1]["text"]) > 0

    def test_messages_billing_header_only_system(self, client):
        """If system contains only the billing header, request still succeeds."""
        billing = "x-anthropic-billing-header: cc_version=2.1.37.0d9; cc_entrypoint=cli; cch=fa690;"
        r = post_json(client, "/v1/messages", {
            "model": MODEL_NAME,
            "system": [{"type": "text", "text": billing}],
            "messages": [{"role": "user", "content": "What is 2+2? Reply with just the number."}],
            "stream": False,
            "max_tokens": 16,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["type"] == "message"
        assert len(data["content"]) >= 1

    @pytest.mark.slow
    def test_messages_streaming_incremental_tools_and_finish_details(self, client):
        """/v1/messages streams thinking_delta, incremental input_json_delta, and finish_details."""
        r = post_stream(
            client,
            "/v1/messages",
            {
                "model": MODEL_NAME,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Call the get_weather tool with city='Paris' now. "
                            "Do not answer without calling get_weather."
                        ),
                    }
                ],
                "tools": [
                    {
                        "name": "get_weather",
                        "description": "Get weather for a city.",
                        "input_schema": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    }
                ],
                "thinking": {"type": "enabled", "budget_tokens": 128},
                "max_tokens": 256,
                "temperature": 0,
                "stream": True,
            },
        )
        assert r.status_code == 200
        events = [(et, d) for et, d in parse_sse_events(r) if isinstance(d, dict)]
        deltas = [d.get("delta", {}) for et, d in events if et == "content_block_delta"]
        assert any(delta.get("type") == "thinking_delta" for delta in deltas)
        tool_starts = [
            d
            for et, d in events
            if et == "content_block_start"
            and d.get("content_block", {}).get("type") == "tool_use"
        ]
        assert len(tool_starts) >= 1
        assert tool_starts[0]["content_block"]["name"] == "get_weather"
        json_deltas = [
            delta.get("partial_json", "")
            for delta in deltas
            if delta.get("type") == "input_json_delta"
        ]
        assert len(json_deltas) >= 1
        parsed_args = json.loads("".join(json_deltas))
        assert "Paris" in parsed_args.get("city", "")
        msg_delta = next(d for et, d in events if et == "message_delta")
        assert msg_delta["delta"]["stop_reason"] == "tool_use"
        assert "finish_details" in msg_delta

class TestErrors:
    def test_unknown_endpoint_returns_404(self, client):
        r = client.send("POST", "/v1/nonexistent", {"test": True}, timeout=5)
        assert r.status_code == 404

    def test_invalid_json_returns_400(self, client):
        r = client.send("POST", "/v1/chat/completions",
                        data="not json",
                        headers={"Content-Type": "application/json"},
                        timeout=5)
        assert r.status_code == 400

    def test_get_on_post_endpoint_returns_404(self, client):
        r = client.send("GET", "/v1/chat/completions", timeout=5)
        assert r.status_code == 404


# ═══════════════════════════════════════════════════════════════════
# Consistency: streaming vs non-streaming
# ═══════════════════════════════════════════════════════════════════

class TestConsistency:
    def test_streaming_matches_non_streaming_content(self, client):
        """Streaming and non-streaming with temp=0 should produce same text."""
        body = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "What is 10+10? Reply with just the number."}],
            "max_tokens": 8,
            "temperature": 0,
        }

        # Non-streaming
        r_ns = post_json(client, "/v1/chat/completions", {**body, "stream": False})
        ns_content = r_ns.json()["choices"][0]["message"]["content"]

        # Streaming
        r_s = post_stream(client, "/v1/chat/completions", {**body, "stream": True})
        events = parse_sse_events(r_s)
        s_content = ""
        for _, e in events:
            if e and isinstance(e, dict) and e.get("choices"):
                delta = e["choices"][0].get("delta", {})
                s_content += delta.get("content", "")

        assert ns_content.strip() == s_content.strip()

    @pytest.mark.slow
    def test_streaming_vs_non_streaming_metadata_parity(self, client):
        """finish_details and reasoning_tokens match between non-streaming and streaming."""
        # Chat Completions
        chat_body = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "What is 14 + 29?"}],
            "max_tokens": 64,
            "temperature": 0,
            "reasoning_effort": "high",
        }
        r_ns = post_json(client, "/v1/chat/completions", {**chat_body, "stream": False})
        assert r_ns.status_code == 200
        ns_json = r_ns.json()
        r_s = post_stream(client, "/v1/chat/completions", {**chat_body, "stream": True})
        assert r_s.status_code == 200
        chat_events = [e for _, e in parse_sse_events(r_s) if isinstance(e, dict)]
        finish_chunk = next(
            e["choices"][0]
            for e in chat_events
            if e.get("choices") and e["choices"][0].get("finish_reason")
        )
        usage_chunk = next(e["usage"] for e in reversed(chat_events) if "usage" in e)
        assert finish_chunk["finish_details"] == ns_json["choices"][0]["finish_details"]
        assert (
            usage_chunk["completion_tokens_details"]["reasoning_tokens"]
            == ns_json["usage"]["completion_tokens_details"]["reasoning_tokens"]
        )

        # Responses API
        resp_body = {
            "model": MODEL_NAME,
            "input": [{"type": "message", "role": "user", "content": "What is 14 + 29?"}],
            "max_output_tokens": 64,
            "temperature": 0,
            "reasoning": {"effort": "high"},
        }
        rr_ns = post_json(client, "/v1/responses", {**resp_body, "stream": False})
        assert rr_ns.status_code == 200
        rr_ns_json = rr_ns.json()
        rr_s = post_stream(client, "/v1/responses", {**resp_body, "stream": True})
        assert rr_s.status_code == 200
        resp_events = parse_sse_events(rr_s)
        terminal = next(
            d["response"]
            for et, d in resp_events
            if et in ("response.completed", "response.incomplete") and isinstance(d, dict)
        )
        assert (
            terminal["usage"]["output_tokens_details"]["reasoning_tokens"]
            == rr_ns_json["usage"]["output_tokens_details"]["reasoning_tokens"]
        )

        # Anthropic Messages
        anth_body = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "What is 14 + 29?"}],
            "max_tokens": 64,
            "temperature": 0,
            "thinking": {"type": "enabled", "budget_tokens": 32},
        }
        ra_ns = post_json(client, "/v1/messages", {**anth_body, "stream": False})
        assert ra_ns.status_code == 200
        ra_ns_json = ra_ns.json()
        ra_s = post_stream(client, "/v1/messages", {**anth_body, "stream": True})
        assert ra_s.status_code == 200
        anth_events = parse_sse_events(ra_s)
        msg_delta = next(
            d for et, d in anth_events if et == "message_delta" and isinstance(d, dict)
        )
        assert msg_delta["finish_details"] == ra_ns_json["finish_details"]


# ═══════════════════════════════════════════════════════════════════════
# Stop sequences tests
# ═══════════════════════════════════════════════════════════════════════

class TestStopSequences:
    """Test stop sequence support across all API formats."""

    def test_stop_string_chat_completions(self, client):
        """OpenAI stop as a single string should truncate output."""
        body = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Count from 1 to 20, one number per line."}],
            "max_tokens": 200,
            "temperature": 0,
            "stop": "\n5",
        }
        r = post_json(client, "/v1/chat/completions", body)
        assert r.status_code == 200
        data = r.json()
        content = data["choices"][0]["message"]["content"]
        # Should have numbers before 5 but stop at/before "5"
        assert "1" in content
        assert "\n5" not in content
        assert data["choices"][0]["finish_reason"] == "stop"

    def test_stop_array_chat_completions(self, client):
        """OpenAI stop as array should stop at the first match."""
        body = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "List fruits: apple, banana, cherry, date, elderberry"}],
            "max_tokens": 100,
            "temperature": 0,
            "stop": ["cherry", "date"],
        }
        r = post_json(client, "/v1/chat/completions", body)
        assert r.status_code == 200
        content = r.json()["choices"][0]["message"]["content"]
        assert "cherry" not in content
        assert "date" not in content

    def test_stop_streaming_chat_completions(self, client):
        """Stop sequences should work in streaming mode too."""
        body = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Count from 1 to 20, one number per line."}],
            "max_tokens": 200,
            "temperature": 0,
            "stop": ["\n5"],
            "stream": True,
        }
        r = post_stream(client, "/v1/chat/completions", body)
        events = parse_sse_events(r)
        content = ""
        finish = None
        for _, e in events:
            if e and isinstance(e, dict) and e.get("choices"):
                delta = e["choices"][0].get("delta", {})
                content += delta.get("content", "")
                fr = e["choices"][0].get("finish_reason")
                if fr:
                    finish = fr
        assert "\n5" not in content
        assert finish == "stop"

    def test_stop_sequences_anthropic(self, client):
        """Anthropic stop_sequences field should work."""
        body = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Count from 1 to 20, one number per line."}],
            "max_tokens": 200,
            "temperature": 0,
            "stop_sequences": ["\n5"],
        }
        r = post_json(client, "/v1/messages", body)
        assert r.status_code == 200
        data = r.json()
        # Find text content
        text = ""
        for block in data.get("content", []):
            if block.get("type") == "text":
                text += block.get("text", "")
        assert "1" in text
        assert "\n5" not in text

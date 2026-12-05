"""Tests for the HTTP benchmark's streaming measurements."""

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "bench_server.py"
SPEC = importlib.util.spec_from_file_location("bench_server", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
bench_server = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench_server)


class StreamingBenchmarkTests(unittest.TestCase):
    def benchmark(self, usage=None):
        events = [
            {"choices": [{"delta": {"content": "first group"}}]},
            {"choices": [{"delta": {"content": " and second group"}}]},
        ]
        if usage is not None:
            events.append({"choices": [], "usage": usage})
        response = MagicMock()
        response.__enter__.return_value = [
            *(f"data: {json.dumps(event)}\n\n".encode() for event in events),
            b"data: [DONE]\n\n",
        ]
        with patch.object(bench_server.urllib.request, "urlopen", return_value=response) as opened:
            with patch.object(bench_server.time, "perf_counter", side_effect=[10, 11, 11, 12, 14]):
                report = bench_server.stream_chat("http://localhost", [], 16)
        return report, json.loads(opened.call_args.args[0].data)

    def test_coalesced_deltas_use_server_token_count_and_decode_timings(self):
        report, request = self.benchmark({
            "completion_tokens": 8,
            "timings": {"decode_ms": 400, "decode_tokens_per_sec": 20},
        })

        self.assertEqual(report["n_tok"], 8)
        self.assertEqual(report["wall_tps"], 2.0)
        self.assertEqual(report["decode_s"], 0.4)
        self.assertEqual(report["decode_tps"], 20)
        self.assertEqual(report["ttft_s"], 1)
        self.assertNotIn("stream_options", request)

    def test_stream_without_usage_keeps_observed_chunk_estimate(self):
        report, _ = self.benchmark()

        self.assertEqual(report["n_tok"], 2)
        self.assertEqual(report["wall_tps"], 0.5)
        self.assertEqual(report["decode_s"], 1)
        self.assertEqual(report["decode_tps"], 1)

    def test_token_count_without_timings_uses_observed_decode_window(self):
        report, _ = self.benchmark({"completion_tokens": 8})

        self.assertEqual(report["n_tok"], 8)
        self.assertEqual(report["wall_tps"], 2)
        self.assertEqual(report["decode_s"], 1)
        self.assertEqual(report["decode_tps"], 7)

    def test_duration_without_rate_uses_the_server_decode_window(self):
        report, _ = self.benchmark({
            "completion_tokens": 8,
            "timings": {"decode_ms": 400},
        })

        self.assertEqual(report["decode_s"], 0.4)
        self.assertEqual(report["decode_tps"], 20)

    def test_rate_without_duration_uses_observed_decode_window(self):
        report, _ = self.benchmark({"timings": {"decode_tokens_per_sec": 20}})

        self.assertEqual(report["n_tok"], 2)
        self.assertEqual(report["decode_s"], 1)
        self.assertEqual(report["decode_tps"], 20)

    def test_invalid_usage_keeps_estimates(self):
        for value in (True, -1, "8"):
            with self.subTest(value=value):
                report, _ = self.benchmark({
                    "completion_tokens": value,
                    "timings": {"decode_ms": value, "decode_tokens_per_sec": value},
                })

                self.assertEqual(report["n_tok"], 2)
                self.assertEqual(report["wall_tps"], 0.5)
                self.assertEqual(report["decode_s"], 1)
                self.assertEqual(report["decode_tps"], 1)

    def test_zero_token_count_does_not_produce_negative_rate(self):
        report, _ = self.benchmark({"completion_tokens": 0})

        self.assertEqual(report["n_tok"], 0)
        self.assertEqual(report["decode_tps"], 0)

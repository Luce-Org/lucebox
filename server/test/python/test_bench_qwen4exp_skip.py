"""CPU-only checks of the remote MTP sweep, without opening a socket."""

import io
import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from server.scripts import bench_qwen4exp_skip as bench


def test_only_approximate_runs_pass_skip_options():
    args = SimpleNamespace(
        server="new", base_server="old", model="model", draft="mtp", context=8192, chunk=1024, cap=2
    )
    for name, width, threshold in [("base", 0, 0), *bench.policies(4, args.cap)]:
        cmd = bench.server_command(args, name, width, threshold, 1234)
        assert cmd[0] == ("old" if name == "base" else "new")
        assert cmd[cmd.index("--verify-width") + 1] == str(width)
        if threshold:
            assert cmd[cmd.index("--mtp-skip-threshold") + 1] == str(threshold)
            assert cmd[cmd.index("--mtp-skip-max") + 1] == "2"
        else:
            assert "--mtp-skip-threshold" not in cmd and "--mtp-skip-max" not in cmd


@pytest.mark.parametrize(
    "answer,expected",
    [
        (r"\boxed{0} then \boxed{-1,234.50}", True),
        (r"\boxed{ -1234.5 }", True),
        (r"\boxed{-1234.51}", False),
        (r"\boxed{-12,34.5}", False),
        (r"\boxed{-1234.5} then \boxed{", False),
        ("-1234.5", False),
        (r"\boxed{NaN}", False),
    ],
)
def test_numeric_score(answer, expected):
    assert bench.correct_answer(answer, "-1234.5") is expected


def test_bad_gold(tmp_path):
    data = tmp_path / "bad.jsonl"
    data.write_text(json.dumps({"question": "What is zero?", "answer": "#### unknown"}))
    with pytest.raises(ValueError, match="numeric answers"):
        bench.cases(data, False)


def record(p=0.95, width=4):
    return (
        f"{bench.TAG}tokens=10 decode_ms=40 forwards=3 drafts=11 skipped={2 if p else 0} "
        f"extended={1 if p else 0} extended_ms=10 draft_ms=5 sync_ms=-1 "
        f"width={width} eligible={2 if p else 0} threshold={p} limit={2 if p else 0} greedy=1 checkpoint=1\n"
    )


@pytest.mark.parametrize(
    "old,new",
    [
        ("greedy=1", "greedy=0"),
        ("eligible=2", "eligible=0"),
        ("width=4", "width=0"),
        ("checkpoint=1", "checkpoint=0"),
        ("threshold=0.95", "threshold=0"),
        ("limit=2", "limit=1"),
        ("skipped=2", "skipped=3"),
        ("decode_ms=40", "decode_ms=nan"),
        ("sync_ms=-1", "sync_ms=5"),
        ("forwards=3", "forwards=0"),
    ],
)
def test_bad_runs(old, new):
    with pytest.raises(RuntimeError):
        bench.parse_stats(record().replace(old, new), 4, 0.95, 2, False)


def test_require_matching_record():
    for text in ("", record() * 2):
        with pytest.raises(RuntimeError):
            bench.parse_stats(text, 4, 0.95, 2, False)
    timed = record().replace("sync_ms=-1", "sync_ms=5")
    assert bench.parse_stats(timed, 4, 0.95, 2, True)["sync_ms"] == 5
    no_skip = record().replace("skipped=2", "skipped=0").replace("extended=1", "extended=0")
    assert bench.parse_stats(no_skip, 4, 0.95, 2, False)["skipped"] == 0


def test_sweep(tmp_path, monkeypatch):
    cases = tmp_path / "math.jsonl"
    cases.write_text(json.dumps({"question": "What is 3 + 4?", "answer": "3 + 4 = 7 #### 7"}))
    output = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--model",
            "unused",
            "--draft",
            "unused",
            "--server",
            "unused",
            "--cases",
            str(cases),
            "--output",
            str(output),
            "--repeats",
            "1",
            "--warmups",
            "1",
        ],
    )
    runs = []

    @contextmanager
    def fake_server(args, name, width, threshold):
        runs.append((name, width, threshold))
        log = io.StringIO()
        monkeypatch.setattr(log, "read", lambda: record(threshold, width))
        yield "http://unused", log

    def fake_response(request, timeout):
        body = json.loads(request.data)
        assert body["temperature"] == 0
        assert "3 + 4" in body["messages"][0]["content"]
        answer = 8 if runs[-1][2] == 0.95 else 7
        return io.StringIO(
            json.dumps(
                {
                    "usage": {
                        "spec_decode_ran": True,
                        "prompt_tokens": 25,
                        "timings": {"cache_hit": False, "cached_prefix_tokens": 0},
                    },
                    "choices": [
                        {"message": {"content": rf"\boxed{{{answer}}}"}, "finish_reason": "stop"}
                    ],
                }
            )
        )

    monkeypatch.setattr(bench, "server", fake_server)
    monkeypatch.setattr(bench.urllib.request, "urlopen", fake_response)
    bench.main()
    assert [r[1] for r in runs[:3]] == [4, 6, 0]
    assert [r[2] for r in runs[3:]] == [0.9, 0.95, 0.97, 0.99, 0.995, 0.999]
    results = json.loads((output / "summary.json").read_text())
    row = results["skip-0.95"]
    assert row["requests"] == 1
    assert row["skip_rate"] == 2 / 11
    assert row["head_rows_per_token"] == 1.2
    assert row["forwards_per_token"] == 0.3
    assert row["decode_tok_s"] == 250
    assert row["sync_ms_per_token"] is None
    assert row["lost"] == 1 and row["accuracy"] == row["output_agreement"] == 0
    assert "skip-0.95" not in json.loads((output / "frontier.json").read_text())


@pytest.mark.parametrize("diverge", [False, True])
def test_compare_base(tmp_path, monkeypatch, diverge):
    output = tmp_path / "comparison"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--server",
            "new",
            "--base-server",
            "old",
            "--model",
            "unused",
            "--draft",
            "unused",
            "--fixed-work",
            "--output",
            str(output),
            "--repeats",
            "1",
        ],
    )
    runs = []

    @contextmanager
    def fake_server(args, name, width, threshold):
        runs.append((name, width, threshold))
        yield "http://unused", io.StringIO()

    def fake_response(request, timeout):
        head = runs[-1][0] == "head"
        return io.StringIO(
            json.dumps(
                {
                    "usage": {
                        "spec_decode_ran": True,
                        "completion_tokens": 512,
                        "prompt_tokens": 20,
                        "timings": {
                            "cache_hit": False,
                            "cached_prefix_tokens": 0,
                            "decode_ms": 400 if head else 500,
                        },
                    },
                    "choices": [
                        {
                            "message": {"content": "other" if head and diverge else "same"},
                            "finish_reason": "length",
                        }
                    ],
                }
            )
        )

    monkeypatch.setattr(bench, "server", fake_server)
    monkeypatch.setattr(bench.urllib.request, "urlopen", fake_response)
    if diverge:
        with pytest.raises(RuntimeError, match="diverged"):
            bench.main()
    else:
        bench.main()
        stats = json.loads((output / "summary.json").read_text())["head"]
        assert stats["relative_throughput"] == 1.25
        assert stats["tokens"] == 511
        assert "target_forwards" not in stats
    assert runs == [("base", 0, 0), ("head", 0, 0)]


def test_frontier():
    assert bench.frontier(
        {
            "fast": {"decode_tok_s": 12, "accuracy": 0.85},
            "slow": {"decode_tok_s": 11, "accuracy": 0.85},
            "exact": {"decode_tok_s": 10, "accuracy": 0.90},
        }
    ) == ["fast", "exact"]

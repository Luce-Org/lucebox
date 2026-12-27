#!/usr/bin/env python3
"""Compare exact and approximate greedy MTP on a dedicated Lucebox GPU host."""

import argparse
import json
import math
import os
import re
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path

THRESHOLDS = (0.90, 0.95, 0.97, 0.99, 0.995, 0.999)
TAG = "[qwen4exp-mtp-stats] "
SMOKE = [
    ("A shop has 36 boxes of 24 pens. It sells 137 pens. How many are left?", "727"),
    ("What is the sum of all multiples of 7 from 1 to 200 inclusive?", "2842"),
    ("A train runs at 72 km/h for 85 minutes. How many kilometers does it cover?", "102"),
    ("What is the least positive multiple of both 84 and 90?", "1260"),
]


def number(text):
    """GSM8K integers and decimals, accepting correctly grouped thousands."""
    text = text.strip()
    if re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", text):
        return Decimal(text.replace(",", ""))
    return None


def correct_answer(content, gold):
    _, marker, tail = content.rpartition(r"\boxed{")
    answer, closed, _ = tail.partition("}")
    expected = number(gold)
    return bool(marker and closed and expected is not None and number(answer) == expected)


def cases(path, fixed_work):
    if fixed_work:
        return [("List the integers from 1 through 9000 in order, separated by spaces only.", None)]
    data = SMOKE
    if path:
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        data = [(r["question"], str(r["answer"]).split("####")[-1].strip()) for r in records]
    if not data or any(not q or number(a) is None for q, a in data):
        raise ValueError("need nonempty questions with numeric answers")
    return [(q + r" Show your work and put the final number in \boxed{}.", a) for q, a in data]


def policies(width, cap):
    # A wider exact control tests whether changing the chain length alone wins.
    return [
        ("exact", width, 0),
        ("exact-wide", width + cap, 0),
        ("adaptive", 0, 0),
        *((f"skip-{p}", width, p) for p in THRESHOLDS),
    ]


def parse_stats(log, width, threshold, cap, profile):
    lines = [line.split(TAG, 1)[1] for line in log.splitlines() if TAG in line]
    if len(lines) != 1:
        raise RuntimeError(
            "expected one MTP record per request, check for retries or other traffic"
        )
    stats = {k: float(v) for k, v in (pair.split("=") for pair in lines[0].split())}
    if not all(math.isfinite(x) for x in stats.values()) or not (
        stats["greedy"] == stats["checkpoint"] == 1
        and stats["width"] == width
        and math.isclose(stats["threshold"], threshold, abs_tol=1e-6)
        and stats["limit"] == (cap if threshold else 0)
        and 0 < stats["forwards"] <= stats["tokens"] <= stats["drafts"] + stats["forwards"]
        and 0 <= stats["extended"] <= stats["eligible"] <= stats["forwards"]
        and (stats["eligible"] > 0) == bool(threshold)
        and stats["extended"] <= stats["skipped"] <= stats["extended"] * stats["limit"]
        and stats["skipped"] < stats["drafts"]
        and stats["decode_ms"] > 0
        and (stats["sync_ms"] >= 0) == profile
    ):
        raise RuntimeError(f"invalid MTP run or configuration: {stats}")
    return stats


def server_command(args, name, width, threshold, port):
    cmd = [
        args.base_server if name == "base" else args.server,
        args.model,
        "--profile",
        "none",
        "--draft",
        args.draft,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-concurrency",
        "1",
        "--verify-width",
        str(width),
        "--max-ctx",
        str(args.context),
        "--chunk",
        str(args.chunk),
        "--prefix-cache-slots",
        "0",
        "--prefill-cache-slots",
        "0",
        "--disk-prefix-cache",
        "off",
    ]
    if threshold:
        cmd.extend(["--mtp-skip-threshold", str(threshold), "--mtp-skip-max", str(args.cap)])
    return cmd


@contextmanager
def server(args, name, width, threshold):
    env = os.environ.copy()
    if args.base_server:
        env.pop("LUCE_QWEN4EXP_MTP_STATS", None)
    else:
        env["LUCE_QWEN4EXP_MTP_STATS"] = "2" if args.profile_sync else "1"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = server_command(args, name, width, threshold, port)
    path = args.output / f"{name}.log"
    with path.open("wb") as stream, path.open(errors="replace") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + args.timeout
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(url + "/v1/models", timeout=2) as response:
                        response.read()
                    break
                except (urllib.error.URLError, TimeoutError, ConnectionResetError):
                    time.sleep(1)
            else:
                raise RuntimeError(f"server failed to start, see {path}")
            log.read()
            yield url, log
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def measure(args, url, log, width, threshold, question, gold):
    body = {
        "model": "luce",
        "messages": [{"role": "user", "content": question}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "repetition_penalty": 1,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "seed": 42,
        "stream": False,
    }
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        result = json.load(response)
    wall_ms = (time.perf_counter() - start) * 1000
    usage = result["usage"]
    timings = usage["timings"]
    if (
        usage["spec_decode_ran"] is not True
        or timings["cache_hit"]
        or timings["cached_prefix_tokens"]
    ):
        raise RuntimeError("speculative decoding did not run or a prefix was cached")
    if args.base_server:
        # Both binaries run the default adaptive policy with telemetry off.
        stats = {"tokens": usage["completion_tokens"] - 1, "decode_ms": timings["decode_ms"]}
        if not math.isfinite(stats["decode_ms"]) or stats["decode_ms"] <= 0:
            raise RuntimeError("invalid server decode time")
    else:
        stats = parse_stats(log.read(), width, threshold, args.cap, args.profile_sync)
    choice = result["choices"][0]
    content = choice["message"]["content"] or ""
    if gold is None:
        if stats["tokens"] + 1 != args.max_tokens or choice["finish_reason"] != "length":
            raise RuntimeError("fixed-work request stopped early")
        correct = None
    else:
        correct = correct_answer(content, gold)
    return dict(
        stats,
        wall_ms=wall_ms,
        correct=correct,
        content=content,
        finish=choice["finish_reason"],
        prompt_tokens=usage["prompt_tokens"],
    )


def summarize(rows, baseline):
    def total(key):
        return sum(r[key] for r in rows)

    pairs = list(zip(rows, baseline, strict=True))
    tokens = total("tokens")
    latency = sorted(r["wall_ms"] for r in rows)
    stats = {
        "requests": len(rows),
        "tokens": tokens,
        "decode_tok_s": 1000 * tokens / total("decode_ms"),
        "decode_ms_per_request": total("decode_ms") / len(rows),
        "wall_p50_ms": statistics.median(latency),
        "wall_p95_ms": latency[math.ceil(0.95 * len(rows)) - 1],
        "output_agreement": statistics.mean(r["content"] == b["content"] for r, b in pairs),
        "length_stops": sum(r["finish"] == "length" for r in rows),
    }
    if "forwards" not in rows[0]:
        return stats
    passes, drafts, skipped = (total(k) for k in ("forwards", "drafts", "skipped"))
    stats.update(
        {
            "target_forwards": passes,
            "forwards_per_token": passes / tokens,
            "trunk_rows_per_token": (passes + drafts) / tokens,
            "head_rows_per_token": (passes + drafts - skipped) / tokens,
            "draft_ms_per_token": total("draft_ms") / tokens,
            "skipped": skipped,
            "skip_rate": skipped / drafts,
            "eligible_steps": total("eligible"),
            "extended_step_rate": total("extended") / passes,
            "fused_forward_ms_per_token": total("extended_ms") / tokens,
            "sync_ms_per_token": total("sync_ms") / tokens if rows[0]["sync_ms"] >= 0 else None,
        }
    )
    if rows[0]["correct"] is not None:
        stats.update(
            accuracy=statistics.mean(r["correct"] for r in rows),
            lost=sum(b["correct"] and not r["correct"] for r, b in pairs),
            gained=sum(r["correct"] and not b["correct"] for r, b in pairs),
        )
    return stats


def frontier(summary):
    """Nondominated measured points. Repeated prompts are not independent samples."""
    return [
        name
        for name, row in summary.items()
        if not any(
            other["decode_tok_s"] >= row["decode_tok_s"]
            and other["accuracy"] >= row["accuracy"]
            and (other["decode_tok_s"] > row["decode_tok_s"] or other["accuracy"] > row["accuracy"])
            for other in summary.values()
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--base-server", help="compare two default builds without skip telemetry")
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--cases", type=Path, help="local GSM8K-style JSONL with question and answer"
    )
    group.add_argument("--fixed-work", action="store_true")
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--cap", type=int, default=2)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--profile-sync", action="store_true")
    args = parser.parse_args()
    if args.base_server and (not args.fixed_work or args.profile_sync):
        parser.error("--base-server requires --fixed-work without --profile-sync")
    if not 1 <= args.cap <= min(args.width - 1, 8 - args.width):
        parser.error("require 1 <= cap <= min(width - 1, 8 - width)")
    if (
        min(args.warmups, args.repeats, args.context, args.chunk, args.timeout) < 1
        or args.max_tokens < args.width + 2
    ):
        parser.error("require positive run parameters and at least width + 2 tokens")
    tasks = cases(args.cases, args.fixed_work)
    args.output.mkdir(parents=True)
    (args.output / "config.json").write_text(
        json.dumps(
            {"args": vars(args), "tasks": tasks, "thresholds": THRESHOLDS}, default=str, indent=2
        )
    )
    baseline = []
    summary = {}
    runs = [("base", 0, 0), ("head", 0, 0)] if args.base_server else policies(args.width, args.cap)
    for name, width, threshold in runs:
        rows = []
        with (
            server(args, name, width, threshold) as (url, log),
            (args.output / f"{name}.jsonl").open("w") as data,
        ):
            for i in range(args.warmups):
                measure(args, url, log, width, threshold, *tasks[i % len(tasks)])
            for repeat in range(args.repeats):
                for i, task in enumerate(tasks):
                    row = measure(args, url, log, width, threshold, *task)
                    print(json.dumps(dict(row, repeat=repeat, case=i)), file=data, flush=True)
                    rows.append(row)
        if not baseline:
            baseline = rows
        stats = summary[name] = summarize(rows, baseline)
        reference = summary[runs[0][0]]
        stats["relative_throughput"] = stats["decode_tok_s"] / reference["decode_tok_s"]
        if not args.base_server:
            stats["relative_passes_per_token"] = (
                stats["forwards_per_token"] / reference["forwards_per_token"]
            )
        if not threshold and stats["output_agreement"] != 1:
            raise RuntimeError(f"{name} diverged from exact MTP, investigate before comparing")
        print(name, json.dumps(stats), flush=True)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    if not args.fixed_work and not args.profile_sync:
        (args.output / "frontier.json").write_text(json.dumps(frontier(summary), indent=2))


if __name__ == "__main__":
    main()

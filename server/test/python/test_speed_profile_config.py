#!/usr/bin/env python3
"""Baseline config checks in server/scripts/profile.py (no GPU or model needed)."""
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PROFILE_PATH = REPO_ROOT / "server" / "scripts" / "profile.py"
SPEC = importlib.util.spec_from_file_location("speed_profile", PROFILE_PATH)
assert SPEC is not None and SPEC.loader is not None
profile = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = profile
SPEC.loader.exec_module(profile)


def config(**over):
    cfg = {
        "n_gen": 128, "budget": 22, "reps": 5,
        "target": "/runner-a/models/target.gguf", "draft": "/runner-a/models/draft.gguf",
        "prompt_tokens": profile.prompt_tokens_fingerprint([("a", [1, 2, 3])]),
        "gpu": "NVIDIA RTX 6000 Ada", "driver": "580.1", "power": "300.00 W",
    }
    cfg.update(over)
    return cfg


def test_same_config_matches_across_staging_dirs():
    now = config(target="/runner-b/target.gguf", draft="/runner-b/draft.gguf")
    assert profile.config_mismatch(config(), now) == {}


def test_prompt_set_or_tokenizer_change_is_a_mismatch():
    other_prompts = profile.prompt_tokens_fingerprint([("b", [1, 2, 3])])
    other_tokens = profile.prompt_tokens_fingerprint([("a", [1, 2, 4])])
    assert "prompt_tokens" in profile.config_mismatch(config(), config(prompt_tokens=other_prompts))
    assert "prompt_tokens" in profile.config_mismatch(config(), config(prompt_tokens=other_tokens))


def test_missing_values_fail_closed():
    base = config()
    del base["prompt_tokens"]  # baseline from before the fingerprint existed
    now = config(gpu="", driver=None)  # nvidia-smi failed on this run
    out = profile.config_mismatch(base, now)
    assert out["prompt_tokens"] == (profile.MISSING, now["prompt_tokens"])
    assert out["gpu"] == ("NVIDIA RTX 6000 Ada", profile.MISSING)
    assert out["driver"] == ("580.1", profile.MISSING)


def test_report_has_no_regression_verdict_when_not_comparable():
    row = {"baseline": 100.0, "now": 50.0, "delta": -50.0, "pct": -0.5, "regressed": False,
           "baseline_stddev": 1.0, "now_stddev": 1.0}
    summary = {k: 1.0 for k in ("decode_tok_s_mean", "ms_per_token_mean", "ttft_est_ms_mean",
                                "prefill_ms_mean", "al_mean", "accept_pct_mean",
                                "decode_tok_s_min", "decode_tok_s_max")}
    doc = {
        "created": "2026-12-13T00:00:00+00:00", "commit": "abc1234",
        "config": config(nsys=False), "summary": summary, "runs": [],
        "baseline_delta": {"decode_tok_s": row},
        "regression": {"threshold_pct": 0.1, "comparable": False, "regressed": False,
                       "metrics": [], "config_mismatch": {"gpu": ("A", "B")}},
    }
    md = profile.render_md(doc)
    assert "not comparable" in md
    assert "REGRESSION" not in md


def test_cross_config_delta_is_not_a_regression():
    base_doc = {"commit": "base", "config": config(), "summary": {"decode_tok_s_mean": 100.0}}
    now_summary = {"decode_tok_s_mean": 50.0}  # a 50% drop
    _, same = profile.compare_to_baseline(base_doc, now_summary, config(), 0.10)
    assert same["comparable"] and same["regressed"] and same["metrics"] == ["decode_tok_s_mean"]

    rows, other = profile.compare_to_baseline(base_doc, now_summary, config(gpu="NVIDIA L4"), 0.10)
    assert not other["comparable"]
    assert not other["regressed"] and other["metrics"] == []
    assert not rows["decode_tok_s_mean"]["regressed"]
    assert other["config_mismatch"] == {"gpu": ("NVIDIA RTX 6000 Ada", "NVIDIA L4")}

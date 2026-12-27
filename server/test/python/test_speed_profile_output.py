"""Speed profile reports from test_dflash stdout, without a GPU or model."""
import json
import sys
from unittest.mock import Mock

import pytest

from server.scripts import profile

DECODE = "[luce] generated 16 tokens in 0.200 s  ->  80.00 tok/s"
STEPS = "[luce] 4 draft steps, accepted=16/64 (25.0% per step), avg commit/step=4.00"
TIMING = f"{DECODE}\n{STEPS}\n"


def run_profile(tmp_path, monkeypatch, *timings):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["profile.py", "--target", "target.gguf",
                                     "--draft", "draft.gguf", "--reps", str(len(timings))])
    transformers = Mock()
    transformers.AutoTokenizer.from_pretrained.return_value.encode.return_value = [1, 2]
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(profile, "DEFAULT_PROMPTS", [{"name": "sample", "text": "hello"}])
    monkeypatch.setattr(profile, "gpu_info", dict)
    monkeypatch.setattr(profile, "git_commit", lambda: "test")
    ar = "[gen] 16 new tokens in 0.400 s -> 40.00 tok/s"
    monkeypatch.setattr(profile, "run", Mock(side_effect=[*timings, ar]))
    profile.main()


@pytest.mark.parametrize("prefix", ["luce", "dflash"])
def test_decoder_metrics_reach_the_report(tmp_path, monkeypatch, prefix):
    output = TIMING.replace("[luce]", f"[{prefix}]")
    run_profile(tmp_path, monkeypatch, output, output)
    doc = json.loads((tmp_path / "profile.json").read_text())
    assert doc["runs"][0]["samples"]["decode_tok_s"] == [80.0, 80.0]
    assert doc["summary"]["ms_per_token_mean"] == 12.5
    assert doc["summary"]["al_mean"] == 4.0
    assert doc["summary"]["accept_pct_mean"] == 25.0
    assert "DFlash decode (tok/s) | 80.00" in (tmp_path / "profile.md").read_text()


@pytest.mark.parametrize("invalid", [DECODE, STEPS, "", TIMING.replace("80.00", "0.00")])
def test_invalid_rep_cannot_look_stable(tmp_path, monkeypatch, invalid):
    with pytest.raises(RuntimeError, match="sample.*rep 2"):
        run_profile(tmp_path, monkeypatch, TIMING, invalid)
    assert not (tmp_path / "profile.json").exists()
    assert not (tmp_path / "profile.md").exists()

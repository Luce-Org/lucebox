import json
import runpy
import struct
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


# sys.executable stands in for both native binaries. The target argument is
# this script, so the remaining positional arguments match each binary's CLI.
BACKEND = """\
import json
import os
import struct
import sys
from pathlib import Path

draft = "--ddtree" in sys.argv
prompt, _, output = sys.argv[2:5] if draft else sys.argv[1:4]
sample, = struct.unpack("<i", Path(prompt).read_bytes())
rows = json.loads(Path(__file__).with_suffix(".json").read_text())
tokens = rows[sample][int(draft)]
if tokens is None:
    sys.exit("decoder failed on this prompt")
fd_arg = next((arg for arg in sys.argv if arg.startswith("--stream-fd=")), None)
if fd_arg is not None:
    fd = int(fd_arg.split("=")[1])
    if os.name == "nt":
        import msvcrt
        fd = msvcrt.open_osfhandle(fd, os.O_WRONLY | os.O_BINARY)
    os.write(fd, bytes.fromhex(tokens))
    os.close(fd)
# The ordinary output file includes extra tokens and differs between roles.
Path(output).write_bytes(struct.pack("<ii", sample, int(draft)))
print("12.34 tok/s avg commit/step=2.0")
"""


def ids(*tokens):
    return struct.pack(f"<{len(tokens)}i", *tokens)


class Samples(list):
    def shuffle(self, seed):
        return self

    def select(self, indices):
        return [self[i] for i in indices]


@pytest.fixture
def bench_cli(tmp_path, monkeypatch):
    target = tmp_path / "target.py"
    target.write_text(BACKEND)
    draft = tmp_path / "draft.gguf"
    draft.touch()
    monkeypatch.setenv("LUCE_TARGET", str(target))
    monkeypatch.setenv("LUCE_DRAFT", str(draft))
    monkeypatch.setenv("LUCE_BIN", sys.executable)
    monkeypatch.setenv("LUCE_BIN_AR", sys.executable)
    monkeypatch.delenv("LUCE_SAMP", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    tokenizer = SimpleNamespace(
        encode=lambda text, **kw: [int(text)],
        eos_token_id=99,
        get_vocab=lambda: {"<|im_end|>": 98},
    )
    auto_tokenizer = SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=auto_tokenizer))
    # HumanEval only exercises the decoders; no answer grading is involved.
    scoring = Mock(spec=["_extract_boxed", "_math_equiv", "_normalize_math"])
    monkeypatch.setitem(sys.modules, "math_scoring", scoring)

    def run(rows, *flags):
        samples = Samples({"prompt": str(i)} for i in range(len(rows)))
        datasets = SimpleNamespace(load_dataset=lambda *args, **kwargs: samples)
        monkeypatch.setitem(sys.modules, "datasets", datasets)
        streams = [[tokens.hex() if tokens is not None else None for tokens in pair] for pair in rows]
        target.with_suffix(".json").write_text(json.dumps(streams))
        monkeypatch.setenv("LUCE_N_SAMPLE", str(len(rows)))
        monkeypatch.setattr(sys, "argv", ["bench_llm", "--bench", "HumanEval", *flags])
        report = tmp_path / "dflash_bench" / "bench_llm_results.json"
        report.unlink(missing_ok=True)
        try:
            runpy.run_module("server.scripts.bench_llm", run_name="__main__")
        except SystemExit as exc:
            status = exc.code
        else:
            status = 0
        return status, json.loads(report.read_text())["HumanEval"] if report.exists() else None

    return run


def test_greedy_parity_report(bench_cli, capsys):
    budget = runpy.run_module("server.scripts.bench_llm")["N_GEN"]
    prefix = ids(7) * budget
    status, report = bench_cli([
        (prefix + ids(1), prefix + ids(2)),               # beyond budget
        (ids(7, 99, 1), ids(7, 99)),                     # shared EOS
        (ids(98), ids(98, 1)),                           # shared chat end
        (ids(41, 12, 73), ids(41, 12, 91)),               # first mismatch
        (ids(7, 99), ids(7)),                            # EOF before EOS
        (ids(7), ids(7) + b"x"),                         # partial int32
        (b"", b""),
    ], "--check-greedy-parity")
    assert status == 1
    parity = report["parity"]
    assert (parity["matched"], parity["divergent"], parity["incomplete"]) == (3, 1, 3)
    mismatch, *incomplete = parity["details"]
    assert mismatch == {"prompt": 4, "status": "divergent", "token_index": 2, "ar_id": 73, "dflash_id": 91}
    assert [(row["prompt"], row["token_index"]) for row in incomplete] == [(5, 1), (6, 1), (7, 0)]
    assert json.dumps(mismatch) in capsys.readouterr().out


def test_all_matched(bench_cli):
    status, report = bench_cli([(ids(42, 99), ids(42, 99))], "--check-greedy-parity")
    assert status == 0
    assert report["parity"] == {"matched": 1, "divergent": 0, "incomplete": 0, "skipped": 0, "details": []}


def test_eos_on_only_one_side_diverges(bench_cli):
    status, report = bench_cli([(ids(99), ids(1, 99))], "--check-greedy-parity")
    assert status == 1
    detail, = report["parity"]["details"]
    assert (detail["status"], detail["token_index"], detail["ar_id"], detail["dflash_id"]) == (
        "divergent", 0, 99, 1)


def test_no_pairs(bench_cli):
    status, report = bench_cli([], "--check-greedy-parity")
    assert status == 1
    assert report["parity"]["matched"] == 0


def test_failed_decoder_is_incomplete(bench_cli):
    status, report = bench_cli([(ids(99), ids(99)), (ids(7), None)], "--check-greedy-parity")
    assert status == 1
    result = report["parity"]
    assert (result["matched"], result["incomplete"]) == (1, 1)
    detail, = result["details"]
    assert detail["prompt"] == 2
    assert "decoder failed on this prompt" in detail["reason"]


def test_sampler_requires_normal_mode(bench_cli, monkeypatch, capsys):
    monkeypatch.setenv("LUCE_SAMP", "1,1,1,1,42")
    assert bench_cli([], "--check-greedy-parity") == (2, None)
    assert "LUCE_SAMP" in capsys.readouterr().err
    status, report = bench_cli([(ids(1), ids(2))])
    assert status == 0
    assert set(report) == {"ar", "dflash", "al", "speedup", "score"}

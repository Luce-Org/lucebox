"""Tests for ci_plan.py."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from ci_plan import (
    ALL,
    CARD_DS41,
    CARD_LUCELOOP,
    CARD_MUSE,
    CARD_NEMOCHONK,
    CARD_OTHER,
    CARD_QWEN4,
    CPP,
    CPP_ALL,
    CPP_DS41,
    CPP_GPU,
    CPP_LUCELOOP,
    CPP_MUSE,
    CPP_NEMOCHONK,
    CPP_QWEN4,
    DS41_PROFILE,
    JOBS,
    NONE,
    PY,
    PY_CPP,
    PY_MK,
    RULES,
    SERVE_ALL,
    main,
    plan,
)

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (["server/src/qwen35/qwen35_backend.cpp", "server/test/unit/test_qwen35_x.cpp"], CPP_QWEN4),
        (["server/src/qwen4exp/qwen4exp_backend.cpp"], CPP_QWEN4),
        (["server/src/inkling2/inkling2_backend.cpp"], CPP_LUCELOOP),
        (["server/src/nemochonk/nemochonk_backend.cpp"], CPP_NEMOCHONK),
        (["server/src/muse_glimmer/muse_glimmer_backend.cpp"], CPP_MUSE),
        (["server/src/deepseek4/deepseek4_dspark.cpp"], CPP_DS41),
        (["server/src/gemma4/gemma4_backend.cpp"], CPP_GPU),
        (["server/src/qwen3/qwen3_backend.cpp"], CPP_GPU),
        # The doc also runs the Python lane, which holds the quick-start path check.
        (["server/share/deepseek41/placement_lucebox.json", "server/docs/DS41.md"], DS41_PROFILE | PY),
        (["server/test/unit/test_server_unit.cpp"], CPP_GPU),
        (["server/test/python/test_bench_ds4_decode.py"], PY),
        (["share/model_cards/luceqwen4-winner-hf.json"], CARD_QWEN4),
        (["share/model_cards/inkling-2-mini.json"], CARD_LUCELOOP),
        (["share/model_cards/nemochonk-nano-95b-a7b-preview.json"], CARD_NEMOCHONK),
        (["share/model_cards/muse-glimmer-1.5-30b-int4-q4-k.json"], CARD_MUSE),
        (["share/model_cards/deepseek-v4.1-flash.json", "share/model_cards/README.md"], CARD_DS41 | PY),
        (["share/model_cards/qwen4-35b-a3b.json", "share/model_cards/qwen3.8-27b.json", "share/model_cards/gemma-4-31b-it.json", "share/model_cards/_schema.json"], CARD_OTHER),
        # Markdown runs the Python lane, which holds the quick-start path check.
        (["README.md", "server/docs/DS41.md", "docs/guide.md"], PY),
        ([".github/workflows/docker.yml", ".github/workflows/env-flags.yml", "Dockerfile"], NONE),
        (["server/scripts/entrypoint.sh"], PY_CPP),
        (["server/tools/export_ds4v_mmproj.py"], PY),
        (["server/tools/ds4_mix_converter/ds4_mix_converter.cpp"], CPP),
        (["server/examples/chat.py"], PY),
        (["optimizations/kvflash/tests/gate/scripts/kvlib.py"], PY),
        (["optimizations/megakernel/setup.py"], PY_MK),
        # optimizations/ selects the Python lane alone; a native source keeps a build lane.
        (["optimizations/rocm_ext/CMakeLists.txt"], PY_CPP),
        (["optimizations/new/types.hxx", "optimizations/new/config.cmake.in"], PY_CPP),
        # server/examples/ selects nothing; a native file there still gets a build.
        (["server/examples/bench.cpp"], CPP),
        # The megakernel lane compiles optimizations/megakernel's own CUDA sources.
        (["optimizations/megakernel/kernel.cu"], PY_MK),
        (["uv.lock"], PY_MK),
        # MOSS-Image is compiled only by serve-smoke-amd (HIP + LUCE_SERVER + hipBLASLt + zlib).
        (["server/src/moss_image/pipeline.cpp"], CPP_ALL),
        # Vendored gguf-py is imported by server Python scripts and unit tests.
        (["server/deps/llama.cpp/gguf-py/gguf/gguf_reader.py"], PY),
        # Multiple served models union their respective serve lanes.
        (["server/src/qwen4exp/a.cpp", "server/src/deepseek4/b.cpp"], CPP_QWEN4 | CPP_DS41),
        (["server/src/qwen35/gguf_target_loader.cpp"], CPP_ALL),
        # Shared C++ engine code, headers, deps, and CMake run all C++/GPU/serve jobs.
        (["server/src/qwen35/a.cpp", "server/src/common/dspark_head.cpp"], CPP_ALL),
        (["server/src/laguna/laguna_internal.h"], CPP_ALL),
        (["server/deps/llama.cpp/ggml/src/ggml-cuda/mmq.cu"], CPP_ALL),
        (["server/CMakeLists.txt"], CPP_ALL),
        (["server/share/status.html"], CPP_ALL),
        (["README.md", "server/docs/DS41.md", "server/include/luce/engine.h"], CPP_ALL | PY),
        # CI scripts, workflow edits, and unlisted paths still run everything.
        ([".github/ci/serve_smoke.sh"], ALL),
        ([".github/workflows/ci.yml", "README.md"], ALL),
        (["a/new/top/level/dir.cpp"], ALL),
        ([], ALL),
        (None, ALL),
    ],
)
def test_plan(paths: list[str] | None, expected: frozenset[str]) -> None:
    assert plan(paths)[0] == expected


def test_a_directory_rule_needs_the_whole_name() -> None:
    assert plan(["server/src/qwen35moe/x.cpp"])[0] == CPP_ALL
    assert plan(["server/src/deepseek4_extra.cpp"])[0] == CPP_ALL


def test_a_native_change_is_never_only_the_python_lane() -> None:
    # A new .cu, .cpp or header under optimizations/ otherwise plans the Python
    # lane alone, which compiles nothing native.
    assert plan(["optimizations/pflash/csrc/attention.cu"])[0] == PY_CPP
    # A build lane another path selects does not compile this file: the megakernel
    # job builds only optimizations/megakernel.
    both = ["optimizations/new/uint8.cuh", "optimizations/megakernel/setup.py"]
    assert plan(both)[0] == PY_MK | CPP
    assert plan(list(reversed(both)))[0] == PY_MK | CPP


def test_a_forced_build_lane_says_why_in_the_summary() -> None:
    # The summary groups changed files by what decided their jobs, so a native
    # file under a Python-only rule must not be described as Python-only.
    _, reasons = plan(["optimizations/pflash/csrc/attention.cu"])
    ((why, files),) = reasons.items()
    assert files == ["optimizations/pflash/csrc/attention.cu"]
    assert "native source" in why


NATIVE_PATTERNS = (
    "*.c",
    "*.cc",
    "*.cpp",
    "*.cu",
    "*.cuh",
    "*.cxx",
    "*.h",
    "*.hh",
    "*.hpp",
    "*.hxx",
    "*.cmake",
    "*.cmake.in",
    "*CMakeLists.txt",
)


def test_every_native_file_in_the_tree_selects_a_build_lane() -> None:
    # A new subsystem (optimizations/<name>/, a scripts/ helper) must not be able
    # to land C/C++/CUDA or CMake files that CI never compiles.
    listed = subprocess.run(
        ["git", "ls-files", "-z", *NATIVE_PATTERNS],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    files = [name for name in listed.split("\0") if name]
    assert files
    py_only = [name for name in files if plan([name])[0] <= PY]
    assert not py_only, f"native files plan the Python lane alone: {py_only}"


def test_lane_sets_pin_literal_job_names() -> None:
    # Pin literal job sets independently of ci_plan's own constants so a broken
    # lane constant cannot make test_plan pass vacuously.
    assert set(JOBS) == {
        "python", "cpp", "megakernel", "windows", "dgx", "gpu",
        "muse", "luceloop", "qwen4", "nemochonk", "ds41",
    }
    assert SERVE_ALL == frozenset({"muse", "luceloop", "qwen4", "nemochonk", "ds41"})
    assert CPP_GPU == frozenset({"cpp", "windows", "dgx", "gpu"})
    assert CPP_ALL == CPP_GPU | SERVE_ALL
    assert CPP_MUSE == frozenset({"cpp", "windows", "dgx", "gpu", "muse"})
    assert CPP_LUCELOOP == frozenset({"cpp", "windows", "dgx", "gpu", "luceloop"})
    assert CPP_QWEN4 == frozenset({"cpp", "windows", "dgx", "gpu", "qwen4"})
    assert CPP_NEMOCHONK == frozenset({"cpp", "windows", "dgx", "gpu", "nemochonk"})
    assert CPP_DS41 == frozenset({"cpp", "windows", "dgx", "gpu", "ds41"})
    assert CARD_MUSE == frozenset({"python", "cpp", "gpu", "muse"})
    assert CARD_LUCELOOP == frozenset({"python", "cpp", "gpu", "luceloop"})
    assert CARD_QWEN4 == frozenset({"python", "cpp", "gpu", "qwen4"})
    assert CARD_NEMOCHONK == frozenset({"python", "cpp", "gpu", "nemochonk"})
    assert CARD_DS41 == frozenset({"python", "cpp", "gpu", "ds41"})
    assert CARD_OTHER == frozenset({"python", "cpp"})


@pytest.mark.parametrize("pattern", [rule[0] for rule in RULES if not rule[0].startswith("*")])
def test_every_rule_names_a_path_in_the_tree(pattern: str) -> None:
    # A renamed directory would otherwise leave a rule that never matches.
    assert (REPO / pattern).exists(), f"{pattern} is gone: update ci_plan.RULES"


def test_every_markdown_change_runs_the_docs_check() -> None:
    # A directory rule (server/test/, share/model_cards/) shadows "*.md"; the
    # quick-start check would otherwise be skipped on those files.
    files = subprocess.run(
        ["git", "ls-files", "*.md"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.split()
    assert files
    missing = [name for name in files if not PY <= plan([name])[0]]
    assert not missing, f"markdown does not select the Python lane: {missing}"


def test_full_runs_everything(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert main(["--full"]) == 0
    assert capsys.readouterr().out.splitlines() == [f"{job}=true" for job in JOBS]


def test_manual_only_disables_job_and_explains_it_in_summary(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert main(["--full", "--manual-only", "dgx"]) == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        f"{job}={'false' if job == 'dgx' else 'true'}" for job in JOBS
    ]
    assert f"| {JOBS['dgx']} | no (manual dispatch only) |" in captured.err


def test_a_failed_listing_runs_everything(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert main(["--base", "no-such-ref", "--head", "HEAD"]) == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [f"{job}=true" for job in JOBS]
    assert "::warning::" in captured.err

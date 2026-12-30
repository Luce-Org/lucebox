"""Tests for scripts/uv_lock_exclusions.py."""

from __future__ import annotations

from pathlib import Path

from scripts.uv_lock_exclusions import transitive_only_exclusions

LOCK_TEXT = (Path(__file__).resolve().parents[2] / "uv.lock").read_text(encoding="utf-8")


def test_excluding_torch_drops_gpu_wheels_and_keeps_workspace_deps() -> None:
    dropped = set(
        transitive_only_exclusions(LOCK_TEXT, ["--extra", "dev", "--no-install-package", "torch"])
    )
    assert {"triton", "cuda-toolkit", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"} <= dropped
    assert dropped.isdisjoint({"datasets", "gguf", "numpy", "transformers", "pytest", "ruff"})


def test_comma_separated_extras_keep_shared_dependencies() -> None:
    # pytest (under dev) depends on pygments, so excluding rich must keep pygments.
    dropped = set(
        transitive_only_exclusions(
            LOCK_TEXT, ["--extra", "dev,megakernel", "--no-install-package", "rich"]
        )
    )
    assert "pygments" not in dropped
    assert "markdown-it-py" in dropped


def test_excluding_package_with_incoming_extras_drops_its_exclusive_deps() -> None:
    # torch requests cuda-toolkit[cublas,cudart,cufft,...]; excluding cuda-toolkit
    # must drop its exclusive nvidia-* extras while keeping shared nvidia-cublas-cu12.
    dropped = set(
        transitive_only_exclusions(LOCK_TEXT, ["--extra=DEV", "--no-install-package=CUDA_Toolkit"])
    )
    assert {"nvidia-cufft-cu12", "nvidia-cusolver-cu12", "nvidia-nvjitlink-cu12"} <= dropped
    assert "nvidia-cublas-cu12" not in dropped

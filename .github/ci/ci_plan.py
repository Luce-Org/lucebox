#!/usr/bin/env python3
"""Pick which CI jobs run for a pull request, from the files it changes.

Prints `<job>=true|false` lines for $GITHUB_OUTPUT covering Python checks,
hosted C++/megakernel/Windows builds, DGX GB10, and the self-hosted ROCm jobs.
Each changed path takes the first rule in RULES that matches it, and the pull
request runs every job any of its paths needs. A C, C++ or CUDA source, header
or CMake file always keeps a build lane, even when its directory rule would
send it to the Python lane alone. A path no rule names runs everything; so does
--full (pushes to main, merge_group, manual runs), and so does a failure to
list the changed files.

Usage: ci_plan.py --base HEAD^1 --head HEAD   (a pull request's merge commit)
       ci_plan.py --full
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

JOBS = {
    "python": "uv workspace (lock + lint + Python unit tests)",
    "cpp": "Build Linux (cmake + C++ CPU unit tests)",
    "megakernel": "Build megakernel (CUDAExtension sm_75 + sm_86)",
    "windows": "Build Windows (MSVC+CUDA and ROCm HIP)",
    "dgx": "GPU tests (DGX GB10, sm_121)",
    "gpu": "GPU tests (R9700 and Strix Halo)",
    "qwen38": "Serve Qwen 3.8 27B",
    "ds41": "Serve DeepSeek V4.1 Flash",
}
ALL = frozenset(JOBS)
NONE: frozenset[str] = frozenset()
PY = frozenset({"python"})
CPP = frozenset({"cpp"})
PY_CPP = frozenset({"python", "cpp"})
PY_MK = frozenset({"python", "megakernel"})
CPP_ALL = frozenset({"cpp", "windows", "dgx", "gpu", "qwen38", "ds41"})
CPP_GPU = frozenset({"cpp", "windows", "dgx", "gpu"})
CPP_QWEN38 = frozenset({"cpp", "windows", "dgx", "gpu", "qwen38"})
CPP_DS41 = frozenset({"cpp", "windows", "dgx", "gpu", "ds41"})
DS41_PROFILE = frozenset({"cpp", "gpu", "ds41"})
CARD_QWEN38 = frozenset({"python", "cpp", "gpu", "qwen38"})
CARD_DS41 = frozenset({"python", "cpp", "gpu", "ds41"})
CARD_OTHER = frozenset({"python", "cpp"})

# (pattern, jobs, what the paths are). A pattern ending in "/" matches everything
# under that directory, "*.md" matches by suffix, and anything else is one file.
# Order matters: more specific paths must precede parent directories.
RULES = [
    (".github/workflows/ci.yml", ALL, "the CI workflow"),
    (".github/ci/", ALL, "the CI helper scripts"),
    (".github/workflows/docker.yml", NONE, "unrelated workflow (Docker prebuilds)"),
    (".github/workflows/code-review.yml", NONE, "unrelated workflow (code review bot)"),
    (".github/workflows/compact-commits.yml", NONE, "unrelated workflow (commit compaction bot)"),
    (".github/workflows/ci-fix.yml", NONE, "unrelated workflow (CI fix bot)"),
    (".github/workflows/commit-style.yml", NONE, "unrelated workflow (commit style)"),
    (".github/workflows/env-flags.yml", NONE, "unrelated workflow (env flag policy)"),
    (".github/workflows/speed-profile.yml", NONE, "unrelated workflow (speed profile)"),
    (".github/", ALL, "other GitHub configuration"),
    # Each model's own code. qwen35 and deepseek4 include none of each other's
    # headers, and at link level (nm over a luce_server build, 2026-10-29) DeepSeek
    # links only gguf_target_loader.cpp from qwen35 (CpuEmbedder, which its prefill
    # and DSpark embed with); deepseek4's files are linked only by backend_factory
    # and the MoE IPC path, which dense Qwen 3.8 doesn't run.
    ("server/src/qwen35/gguf_target_loader.cpp", CPP_ALL, "code both models link"),
    ("server/src/qwen35/", CPP_QWEN38, "Qwen 3.8 27B's code"),
    ("server/src/deepseek4/", CPP_DS41, "DeepSeek V4.1's code"),
    # Isolated model backends: neither qwen35 nor deepseek4 includes their
    # headers (wired only into backend_factory / ipc / server_main for their
    # own architectures), so C++/GPU builds and tests cover them without
    # serving Qwen 3.8 or DeepSeek V4.1. qwen35moe, bailingmoe3, and laguna
    # stay on CPP_ALL below because qwen35 and luce_common include their
    # headers; moss_image stays on CPP_ALL because only serve-smoke-amd
    # compiles luce_server with HIP + hipBLASLt + zlib.
    ("server/src/gemma4/", CPP_GPU, "Gemma 4's code (neither served model uses it)"),
    ("server/src/inkling2/", CPP_GPU, "Inkling 2's code (neither served model uses it)"),
    ("server/src/muse_glimmer/", CPP_GPU, "Muse Glimmer's code (neither served model uses it)"),
    ("server/src/nemochonk/", CPP_GPU, "NemoChonk's code (neither served model uses it)"),
    ("server/src/qwen3/", CPP_GPU, "Qwen 3's code (neither served model uses it)"),
    ("server/src/qwen4exp/", CPP_GPU, "Qwen 4 Exp's code (neither served model uses it)"),
    ("server/share/deepseek41/", DS41_PROFILE, "the ds41-halo profile's files"),
    # The model cards: sampler defaults and launch profiles. Only the served
    # models' cards change what the serve checks run.
    ("share/model_cards/README.md", NONE, "documentation"),
    ("share/model_cards/qwen3.8-27b.json", CARD_QWEN38, "Qwen 3.8 27B's model card"),
    ("share/model_cards/deepseek-v4.1-flash.json", CARD_DS41, "DeepSeek V4.1 Flash's model card"),
    ("share/model_cards/", CARD_OTHER, "cards of models the serve jobs don't run"),
    ("server/test/python/", PY, "Python server tests"),
    ("server/test/", CPP_GPU, "C++ tests (luce_server links none of them)"),
    # Markdown runs the Python lane so test_docs_paths.py can check that the
    # quick-start commands still resolve against this tree. Other static media
    # affects no build or test target.
    ("*.md", PY, "documentation, whose quick-start paths the Python lane checks"),
    ("docs/", NONE, "documentation"),
    ("server/docs/", NONE, "documentation"),
    ("assets/", NONE, "images"),
    ("server/hero.png", NONE, "images"),
    ("server/demo.gif", NONE, "images"),
    # Python workspace and optimizations.
    ("optimizations/megakernel/", PY_MK, "megakernel CUDA extension"),
    ("optimizations/", PY, "Python optimizations outside the C++ engine"),
    ("scripts/", PY, "repository scripts"),
    ("conftest.py", PY, "pytest configuration"),
    ("pyproject.toml", PY_MK, "Python workspace configuration"),
    ("uv.lock", PY_MK, "Python lockfile"),
    (".python-version", PY_MK, "Python version pin"),
    ("server/pyproject.toml", PY_MK, "server Python package metadata"),
    ("server/scripts/entrypoint.sh", PY_CPP, "container entrypoint (covered by server_unit_entrypoint)"),
    ("server/scripts/", PY, "engine Python scripts"),
    ("server/tools/export_ds4v_mmproj.py", PY, "DS4V mmproj exporter (covered by test_export_ds4v_mmproj.py)"),
    ("server/tools/ds4_mix_converter/", CPP, "DS4 mix converter (compiled into test_ds4_mix_fitter)"),
    ("server/tools/", NONE, "standalone engine tools CI does not build"),
    ("server/examples/chat.py", PY, "chat CLI example (covered by test_chat_stream.py)"),
    ("server/examples/", NONE, "example programs CI does not build"),
    # Remaining C++/CUDA/CMake engine tree: runs every C++, Windows, GPU, and
    # serve-smoke lane, while skipping the unrelated Python workspace and
    # megakernel CUDAExtension jobs (optimizations/megakernel has no dependency
    # on server/). Specific server/ rules above still take precedence.
    ("server/deps/llama.cpp/gguf-py/", PY, "vendored gguf Python package (imported by server scripts)"),
    ("server/src/", CPP_ALL, "shared C++ engine code"),
    ("server/include/", CPP_ALL, "C++ engine headers"),
    ("server/hip_compat/", CPP_ALL, "HIP compatibility headers"),
    ("server/deps/", CPP_ALL, "vendored C++/CUDA dependencies"),
    ("server/cmake/", CPP_ALL, "CMake build modules"),
    ("server/CMakeLists.txt", CPP_ALL, "C++ build configuration"),
    ("server/share/", CPP_ALL, "server runtime assets"),
    ("Dockerfile", NONE, "container files (covered by docker.yml)"),
    ("Dockerfile.rocm", NONE, "container files (covered by docker.yml)"),
    ("docker-bake.hcl", NONE, "container files (covered by docker.yml)"),
    (".dockerignore", NONE, "container files (covered by docker.yml)"),
    (".gitignore", NONE, "repository metadata"),
    ("LICENSE", NONE, "repository metadata"),
    ("Makefile", PY, "Makefile"),
]
UNKNOWN = "unlisted paths (no rule matches)"

# Native sources are compiled, not imported: no Python test would notice a change
# that breaks their build. A directory rule may still route one to the Python
# lane (optimizations/, harness/, scripts/), so plan() keeps a build lane for
# every path with one of these names.
NATIVE_SUFFIXES = (
    ".c",
    ".cc",
    ".cmake",
    ".cmake.in",
    ".cpp",
    ".cu",
    ".cuh",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
)
NATIVE_NAMES = ("CMakeLists.txt",)


def is_native(path: str) -> bool:
    """Whether a C/C++/CUDA toolchain, or CMake, consumes this file."""
    name = path.rsplit("/", 1)[-1]
    return name.endswith(NATIVE_SUFFIXES) or name in NATIVE_NAMES


def matches(path: str, pattern: str) -> bool:
    if pattern.startswith("*"):
        return path.endswith(pattern[1:])
    if pattern.endswith("/"):
        return path.startswith(pattern)
    return path == pattern


def plan(paths: list[str] | None) -> tuple[frozenset[str], dict[str, list[str]]]:
    """The jobs to run, and the changed paths grouped by what decided them."""
    if not paths:
        return ALL, {"no changed files listed": []}
    jobs: set[str] = set()
    reasons: dict[str, list[str]] = {}
    for path in paths:
        rule = next((rule for rule in RULES if matches(path, rule[0])), None)
        needs, why = (rule[1], rule[2]) if rule else (ALL, UNKNOWN)
        # optimizations/ and harness/ select the Python lane alone, and
        # server/examples/ selects nothing; a native source filed there would run
        # no compiler at all. Judge every path on its own rule: a build lane that
        # another path selects does not compile this file.
        if is_native(path) and needs <= PY:
            needs |= CPP
            why = f"{why}; native source, so the C++ build runs"
        jobs |= needs
        # Specific directory rules shadow "*.md", but every markdown change
        # must reach the quick-start path check in the Python lane.
        if path.endswith(".md"):
            jobs |= PY
        reasons.setdefault(why, []).append(path)
    return frozenset(jobs), reasons


def changed_files(base: str, head: str) -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--no-renames", "--name-only", "-z", base, head],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [path for path in out.split("\0") if path]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--base")
    parser.add_argument("--head")
    parser.add_argument("--full", action="store_true", help="run everything")
    parser.add_argument(
        "--manual-only",
        action="append",
        default=[],
        choices=tuple(JOBS),
        help="mark a job skipped in this run (manual dispatch only)",
    )
    args = parser.parse_args(argv)

    if args.full:
        jobs, reasons = ALL, {"a full run (main, merge_group, or manual dispatch)": []}
    else:
        if not (args.base and args.head):
            parser.error("give --base and --head, or --full")
        paths = None
        try:
            paths = changed_files(args.base, args.head)
        except (OSError, subprocess.CalledProcessError) as error:
            # stdout is $GITHUB_OUTPUT, so the warning goes to stderr.
            detail = " ".join(str(getattr(error, "stderr", "") or error).split())
            print(
                f"::warning::could not list the changed files, so all eligible jobs run: {detail}",
                file=sys.stderr,
            )
        jobs, reasons = plan(paths)

    manual_only = frozenset(args.manual_only)
    effective_jobs = jobs - manual_only

    for job in JOBS:
        print(f"{job}={'true' if job in effective_jobs else 'false'}")

    def status_label(job: str) -> str:
        if job in manual_only:
            return "no (manual dispatch only)"
        return "yes" if job in effective_jobs else "no"

    lines = ["## CI plan", "", "| Job | Runs |", "|---|---|"]
    lines += [f"| {name} | {status_label(job)} |" for job, name in JOBS.items()]
    lines += ["", "Changed files, by what decided them:", ""]
    for why, group in reasons.items():
        shown = ", ".join(f"`{path}`" for path in group[:8])
        more = f" and {len(group) - 8} more" if len(group) > 8 else ""
        lines.append(f"- {why}" + (f" ({len(group)}): {shown}{more}" if group else ""))
    text = "\n".join(lines) + "\n"
    print(text, file=sys.stderr)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Derive transitive-only package exclusions from uv.lock.

`uv sync --no-install-package <pkg>` skips `<pkg>` itself but still installs its
transitive dependencies (such as ~3.1 GB of torch's CUDA and triton wheels). Given
`uv sync` CLI flags, prints one package name per line for every locked package
reachable only through the excluded packages so CPU workspace checks skip unused
GPU wheels without duplicating the lockfile.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    import tomllib
except ImportError:  # pragma: no cover - workspace requires Python 3.12+
    tomllib = None  # type: ignore[assignment]


def norm(name: str) -> str:
    """Normalize a Python distribution or extra name per PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_sync_args(args: list[str]) -> tuple[set[str], set[str], bool]:
    """Return (excluded packages, requested extras, all_extras) from uv sync flags."""
    excluded: set[str] = set()
    extras: set[str] = set()
    all_extras = False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--no-install-package" and i + 1 < len(args):
            excluded.add(norm(args[i + 1]))
            i += 2
        elif arg.startswith("--no-install-package="):
            excluded.add(norm(arg.split("=", 1)[1]))
            i += 1
        elif arg == "--extra" and i + 1 < len(args):
            extras.update(norm(x) for x in args[i + 1].split(",") if x)
            i += 2
        elif arg.startswith("--extra="):
            extras.update(norm(x) for x in arg.split("=", 1)[1].split(",") if x)
            i += 1
        elif arg == "--all-extras":
            all_extras = True
            i += 1
        else:
            i += 1
    return excluded, extras, all_extras


def transitive_only_exclusions(lock_text: str, sync_args: list[str]) -> list[str]:
    """Return sorted locked packages reachable only through excluded packages."""
    if tomllib is None:
        return []
    excluded, extras, all_extras = parse_sync_args(sync_args)
    if not excluded:
        return []

    data = tomllib.loads(lock_text)
    by_name: dict[str, list[dict]] = {}
    for pkg in data.get("package", []):
        by_name.setdefault(norm(pkg["name"]), []).append(pkg)

    def edges(pkg: dict, active_extras: tuple[str, ...]):
        for dep in pkg.get("dependencies", []):
            yield norm(dep["name"]), tuple(norm(e) for e in dep.get("extra", ()))
        opt = {norm(k): v for k, v in pkg.get("optional-dependencies", {}).items()}
        for ex in active_extras:
            for dep in opt.get(ex, ()):
                yield norm(dep["name"]), tuple(norm(e) for e in dep.get("extra", ()))

    def closure(roots: list[tuple[str, tuple[str, ...]]], skip: set[str]) -> set[str]:
        seen: set[str] = set()
        visited: set[tuple[str, tuple[str, ...]]] = set()
        stack = list(roots)
        while stack:
            name, exs = stack.pop()
            if name in skip or name not in by_name:
                continue
            seen.add(name)
            key = (name, exs)
            if key in visited:
                continue
            visited.add(key)
            for pkg in by_name[name]:
                for nxt, nxt_exs in edges(pkg, exs):
                    stack.append((nxt, nxt_exs))
        return seen

    root_pkgs = [
        p
        for p in data.get("package", [])
        if p.get("source", {}).get("virtual") == "."
        or p.get("source", {}).get("editable") == "."
    ]
    roots: list[tuple[str, tuple[str, ...]]] = []
    for root in root_pkgs:
        for dep in root.get("dependencies", []):
            roots.append((norm(dep["name"]), tuple(norm(e) for e in dep.get("extra", ()))))
        for grp_name, grp in root.get("optional-dependencies", {}).items():
            if all_extras or norm(grp_name) in extras:
                for dep in grp:
                    roots.append((norm(dep["name"]), tuple(norm(e) for e in dep.get("extra", ()))))

    full = closure(roots, skip=set())
    keep = closure(roots, skip=excluded)
    return sorted(full - keep - excluded)


def main(argv: list[str] | None = None) -> int:
    lock_path = Path("uv.lock")
    if not lock_path.is_file():
        return 0
    args = sys.argv[1:] if argv is None else argv
    for name in transitive_only_exclusions(lock_path.read_text(encoding="utf-8"), args):
        print(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

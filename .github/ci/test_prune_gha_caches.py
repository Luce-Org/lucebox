"""Unit tests for .github/ci/prune_gha_caches.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).with_name("prune_gha_caches.py")
_SPEC = importlib.util.spec_from_file_location("prune_gha_caches", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
prune_gha_caches = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prune_gha_caches)


def test_select_caches_keeps_exact_key_and_extra() -> None:
    caches = [
        {"id": 1, "key": "ccache-linux-aaa", "created_at": "2026-12-01T00:00:00Z"},
        {"id": 2, "key": "ccache-linux-bbb", "created_at": "2026-12-02T00:00:00Z"},
        {"id": 3, "key": "ccache-linux-ccc", "created_at": "2026-12-03T00:00:00Z"},
        {"id": 4, "key": "ccache-windows-ddd", "created_at": "2026-12-04T00:00:00Z"},
    ]
    stale = prune_gha_caches.select_caches_to_delete(
        caches, prefix="ccache-linux-", keep_key="ccache-linux-ccc", keep_extra=1
    )
    assert [c["id"] for c in stale] == [1]


def test_select_caches_zero_extra_deletes_all_superseded() -> None:
    caches = [
        {"id": 10, "key": "docker-ccache-cuda12-old1", "created_at": "2026-12-01T00:00:00Z"},
        {"id": 11, "key": "docker-ccache-cuda12-old2", "created_at": "2026-12-02T00:00:00Z"},
        {"id": 12, "key": "docker-ccache-cuda12-new", "created_at": "2026-12-03T00:00:00Z"},
    ]
    stale = prune_gha_caches.select_caches_to_delete(
        caches, prefix="docker-ccache-cuda12-", keep_key="docker-ccache-cuda12-new", keep_extra=0
    )
    assert [c["id"] for c in stale] == [11, 10]


def test_select_caches_without_keep_key_preserves_newest_extra() -> None:
    caches = [
        {"id": 1, "key": "p-1", "created_at": "2026-12-01T00:00:00Z"},
        {"id": 2, "key": "p-2", "created_at": "2026-12-02T00:00:00Z"},
        {"id": 3, "key": "p-3", "created_at": "2026-12-03T00:00:00Z"},
    ]
    stale = prune_gha_caches.select_caches_to_delete(caches, prefix="p-", keep_extra=1)
    assert [c["id"] for c in stale] == [2, 1]

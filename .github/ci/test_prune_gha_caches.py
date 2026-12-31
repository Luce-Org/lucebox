"""Unit tests for .github/ci/prune_gha_caches.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest import mock

_MODULE_PATH = Path(__file__).resolve().with_name("prune_gha_caches.py")
_SPEC = importlib.util.spec_from_file_location("prune_gha_caches", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
prune_gha_caches = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prune_gha_caches)


def _entry(
    cid: int,
    key: str,
    created_at: str,
    *,
    ref: str = "refs/heads/main",
    version: object = "v1",
    size: int = 1024,
) -> dict:
    return {
        "id": cid,
        "key": key,
        "ref": ref,
        "version": version,
        "created_at": created_at,
        "last_accessed_at": created_at,
        "size_in_bytes": size,
    }


def test_select_keeps_replacement_and_extra_newest() -> None:
    caches = [
        _entry(1, "ccache-linux-cuda128-sm86-aaa", "2026-04-01T00:00:00Z"),
        _entry(2, "ccache-linux-cuda128-sm86-bbb", "2026-04-02T00:00:00Z"),
        _entry(3, "ccache-linux-cuda128-sm86-ccc", "2026-04-03T00:00:00Z"),
        _entry(4, "ccache-linux-cuda128-sm86-ddd", "2026-04-04T00:00:00Z"),
        _entry(5, "ccache-windows-cuda128-sm75-eee", "2026-04-01T00:00:00Z"),
    ]
    stale = prune_gha_caches.select_caches_to_delete(
        caches,
        prefix="ccache-linux-cuda128-sm86-",
        keep_key="ccache-linux-cuda128-sm86-ddd",
        ref="refs/heads/main",
        keep_extra=1,
    )
    assert [c["id"] for c in stale] == [2, 1]


def test_select_aborts_when_replacement_missing() -> None:
    caches = [
        _entry(1, "docker-ccache-cuda12-old1", "2026-04-01T00:00:00Z"),
        _entry(2, "docker-ccache-cuda12-old2", "2026-04-02T00:00:00Z"),
    ]
    stale = prune_gha_caches.select_caches_to_delete(
        caches,
        prefix="docker-ccache-cuda12-",
        keep_key="docker-ccache-cuda12-new",
        ref="refs/heads/main",
        keep_extra=0,
    )
    assert stale == []


def test_select_isolates_ref_and_version_and_fails_closed_on_missing_version() -> None:
    caches = [
        _entry(1, "docker-ccache-cuda12-old", "2026-04-01T00:00:00Z", ref="refs/heads/main", version="v1"),
        _entry(2, "docker-ccache-cuda12-other-ver", "2026-04-01T00:00:00Z", ref="refs/heads/main", version="v2"),
        _entry(3, "docker-ccache-cuda12-tag", "2026-04-01T00:00:00Z", ref="refs/tags/v0.1.0", version="v1"),
        _entry(4, "docker-ccache-cuda12-new", "2026-04-02T00:00:00Z", ref="refs/heads/main", version="v1"),
    ]
    stale = prune_gha_caches.select_caches_to_delete(
        caches,
        prefix="docker-ccache-cuda12-",
        keep_key="docker-ccache-cuda12-new",
        ref="refs/heads/main",
        keep_extra=0,
    )
    assert [c["id"] for c in stale] == [1]

    # A tag run cannot delete main's caches even if keys share the prefix.
    tag_caches = caches + [
        _entry(5, "docker-ccache-cuda12-new", "2026-04-03T00:00:00Z", ref="refs/tags/v0.1.0", version="v1"),
    ]
    stale_tag = prune_gha_caches.select_caches_to_delete(
        tag_caches,
        prefix="docker-ccache-cuda12-",
        keep_key="docker-ccache-cuda12-new",
        ref="refs/tags/v0.1.0",
        keep_extra=0,
    )
    assert [c["id"] for c in stale_tag] == [3]

    # Missing or non-string replacement version fails closed (never deletes v2).
    bad_ver_caches = [
        _entry(1, "docker-ccache-cuda12-old", "2026-04-01T00:00:00Z", version="v2"),
        _entry(2, "docker-ccache-cuda12-new", "2026-04-02T00:00:00Z", version=""),
    ]
    assert prune_gha_caches.select_caches_to_delete(
        bad_ver_caches, "docker-ccache-cuda12-", "docker-ccache-cuda12-new", "refs/heads/main", 0
    ) == []

    list_ver_caches = [
        _entry(1, "docker-ccache-cuda12-old", "2026-04-01T00:00:00Z", version=["v1"]),
        _entry(2, "docker-ccache-cuda12-new", "2026-04-02T00:00:00Z", version="v1"),
    ]
    assert prune_gha_caches.select_caches_to_delete(
        list_ver_caches, "docker-ccache-cuda12-", "docker-ccache-cuda12-new", "refs/heads/main", 0
    ) == []

    # Duplicate IDs fail closed so a retained fallback cannot also be deleted.
    dup_caches = [
        _entry(1, "p-old", "2026-04-01T00:00:00Z"),
        _entry(1, "p-old", "2026-04-01T00:00:00Z"),
        _entry(2, "p-new", "2026-04-02T00:00:00Z"),
    ]
    assert prune_gha_caches.select_caches_to_delete(dup_caches, "p-", "p-new", "refs/heads/main", 1) == []


def test_select_rejects_empty_or_mismatched_inputs() -> None:
    caches = [_entry(1, "p-a", "2026-04-01T00:00:00Z"), _entry(2, "p-b", "2026-04-02T00:00:00Z")]
    assert prune_gha_caches.select_caches_to_delete(caches, "", "p-b", "refs/heads/main", 0) == []
    assert prune_gha_caches.select_caches_to_delete(caches, "p-", "", "refs/heads/main", 0) == []
    assert prune_gha_caches.select_caches_to_delete(caches, "p-", "p-b", "", 0) == []
    assert prune_gha_caches.select_caches_to_delete(caches, "p-", "other-b", "refs/heads/main", 0) == []
    assert prune_gha_caches.select_caches_to_delete(caches, "p-", "p-b", "refs/heads/main", -1) == []


def test_list_caches_paginates_and_aborts_on_malformed_incomplete_or_duplicate() -> None:
    page1 = [_entry(i, f"p-{i}", f"2026-04-01T00:00:{i % 60:02d}Z") for i in range(1, 101)]
    page2 = [_entry(101, "p-101", "2026-04-02T00:00:00Z")]

    with mock.patch.object(
        prune_gha_caches,
        "_api_request",
        side_effect=[
            (200, {"total_count": 101, "actions_caches": page1}),
            (200, {"total_count": 101, "actions_caches": page2}),
        ],
    ):
        res = prune_gha_caches.list_caches("https://api.github.com", "o/r", "p-", "tok", ref="refs/heads/main")
        assert res is not None and len(res) == 101

    # Short page disagreeing with total_count aborts listing.
    with mock.patch.object(
        prune_gha_caches,
        "_api_request",
        return_value=(200, {"total_count": 50, "actions_caches": page2}),
    ):
        assert prune_gha_caches.list_caches("https://api.github.com", "o/r", "p-", "tok") is None

    # Cross-page total_count discrepancy aborts listing.
    with mock.patch.object(
        prune_gha_caches,
        "_api_request",
        side_effect=[
            (200, {"total_count": 101, "actions_caches": page1}),
            (200, {"total_count": 100, "actions_caches": []}),
        ],
    ):
        assert prune_gha_caches.list_caches("https://api.github.com", "o/r", "p-", "tok") is None

    # Missing, negative, or boolean total_count aborts listing.
    for bad_total in (None, -1, True, "1"):
        with mock.patch.object(
            prune_gha_caches,
            "_api_request",
            return_value=(200, {"total_count": bad_total, "actions_caches": []}),
        ):
            assert prune_gha_caches.list_caches("https://api.github.com", "o/r", "p-", "tok") is None

    # Duplicate IDs across pages abort listing.
    with mock.patch.object(
        prune_gha_caches,
        "_api_request",
        side_effect=[
            (200, {"total_count": 101, "actions_caches": page1}),
            (200, {"total_count": 101, "actions_caches": [_entry(100, "p-100", "2026-04-01T00:00:40Z")]}),
        ],
    ):
        assert prune_gha_caches.list_caches("https://api.github.com", "o/r", "p-", "tok") is None

    # Missing actions_caches on page 2 aborts listing.
    with mock.patch.object(
        prune_gha_caches,
        "_api_request",
        side_effect=[
            (200, {"total_count": 150, "actions_caches": page1}),
            (200, {"total_count": 150}),
        ],
    ):
        assert prune_gha_caches.list_caches("https://api.github.com", "o/r", "p-", "tok") is None

    # Truncation at max_pages aborts listing.
    with mock.patch.object(
        prune_gha_caches,
        "_api_request",
        return_value=(200, {"total_count": 500, "actions_caches": page1}),
    ):
        assert prune_gha_caches.list_caches("https://api.github.com", "o/r", "p-", "tok", max_pages=2) is None

    # Malformed entry id or non-string version aborts listing rather than raising.
    with mock.patch.object(
        prune_gha_caches,
        "_api_request",
        return_value=(200, {"total_count": 1, "actions_caches": [{"id": "bad", "key": "p-1", "version": "v1"}]}),
    ):
        assert prune_gha_caches.list_caches("https://api.github.com", "o/r", "p-", "tok") is None

    with mock.patch.object(
        prune_gha_caches,
        "_api_request",
        return_value=(200, {"total_count": 1, "actions_caches": [_entry(1, "p-1", "2026-04-01T00:00:00Z", version=["v1"])]}),
    ):
        assert prune_gha_caches.list_caches("https://api.github.com", "o/r", "p-", "tok") is None


def test_main_handles_http_errors_and_bad_sizes_gracefully() -> None:
    caches = [
        {
            "id": 10,
            "key": "p-old",
            "ref": "refs/heads/main",
            "version": "v1",
            "created_at": "2026-04-01T00:00:00Z",
            "size_in_bytes": "not-a-number",
        },
        _entry(11, "p-new", "2026-04-02T00:00:00Z"),
    ]
    env = {"GITHUB_REPOSITORY": "Luce-Org/lucebox", "GH_TOKEN": "tok", "GITHUB_REF": "refs/heads/main"}
    with (
        mock.patch.dict("os.environ", env, clear=True),
        mock.patch.object(
            prune_gha_caches,
            "_api_request",
            side_effect=[
                (200, {"total_count": 2, "actions_caches": caches}),
                (403, None),
            ],
        ) as req_mock,
    ):
        rc = prune_gha_caches.main(["--prefix", "p-", "--keep-key", "p-new", "--keep-extra", "0"])
        assert rc == 0
        assert req_mock.call_count == 2

    # Missing replacement -> zero DELETE requests.
    with (
        mock.patch.dict("os.environ", env, clear=True),
        mock.patch.object(
            prune_gha_caches,
            "_api_request",
            return_value=(200, {"total_count": 1, "actions_caches": [caches[0]]}),
        ) as req_mock,
    ):
        rc = prune_gha_caches.main(["--prefix", "p-", "--keep-key", "p-missing", "--keep-extra", "0"])
        assert rc == 0
        assert req_mock.call_count == 1

#!/usr/bin/env python3
"""Prune superseded GitHub Actions cache entries matching a key prefix.

Designed to run in a trusted downstream job on refs/heads/main after cache
saving has completed, so rolling compiler caches never accumulate and evict
each other out of the 10 GB repository-wide Actions cache quota.

Safety guarantees:
  - Requires a non-empty --prefix, --ref, and --keep-key (with keep-key
    starting with --prefix).
  - Never deletes anything unless a replacement cache matching (--ref,
    --keep-key) is actually present in the API listing.
  - Restricts deletion strictly to entries matching --ref and the
    replacement's cache version (when present).
  - Aborts deletion completely if pagination is incomplete or any API page
    returns an unexpected schema.
  - Never fails the workflow on API/network/permission errors (best-effort).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

API_VERSION = "2022-11-28"
DEFAULT_MAX_PAGES = 100


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default


def _valid_cache_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    cid = entry.get("id")
    key = entry.get("key")
    if isinstance(cid, bool) or not isinstance(cid, int) or cid <= 0:
        return False
    if not isinstance(key, str) or not key:
        return False
    return True


def select_caches_to_delete(
    caches: list[dict[str, Any]],
    prefix: str,
    keep_key: str,
    ref: str,
    keep_extra: int = 1,
) -> list[dict[str, Any]]:
    """Return superseded cache entries matching `(prefix, ref)` to delete.

    Returns an empty list unless:
      - `prefix`, `keep_key`, and `ref` are all non-empty,
      - `keep_key` starts with `prefix`, and
      - at least one valid entry matching both `ref` and `keep_key` exists.

    When replacement entries carry a non-empty `version`, deletion candidates
    are restricted to entries sharing one of those versions. Preserves all
    `keep_key` entries plus the `keep_extra` newest other matching entries
    (ordered by `created_at`, `last_accessed_at`, `id` descending).
    """
    if not prefix or not keep_key or not ref or keep_extra < 0:
        return []
    if not keep_key.startswith(prefix):
        return []

    scoped = [
        c
        for c in caches
        if _valid_cache_entry(c)
        and c.get("ref") == ref
        and c["key"].startswith(prefix)
    ]

    replacements = [c for c in scoped if c["key"] == keep_key]
    if not replacements:
        return []

    replacement_versions = {
        v for c in replacements if isinstance((v := c.get("version")), str) and v
    }
    if replacement_versions:
        scoped = [c for c in scoped if c.get("version") in replacement_versions]

    scoped.sort(
        key=lambda c: (
            str(c.get("created_at") or ""),
            str(c.get("last_accessed_at") or ""),
            _safe_int(c.get("id")),
        ),
        reverse=True,
    )

    to_delete: list[dict[str, Any]] = []
    kept_others = 0
    for entry in scoped:
        if entry["key"] == keep_key:
            continue
        if kept_others < keep_extra:
            kept_others += 1
            continue
        to_delete.append(entry)
    return to_delete


def _api_request(
    url: str, token: str, method: str = "GET"
) -> tuple[int, Any]:
    req = urllib.request.Request(
        url,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": API_VERSION,
            "User-Agent": "lucebox-prune-gha-caches",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8", errors="replace").strip()
            if not body:
                return resp.status, None
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, None
    except urllib.error.HTTPError as exc:
        return exc.code, None


def list_caches(
    api_base: str,
    repo: str,
    prefix: str,
    token: str,
    ref: str = "",
    max_pages: int = DEFAULT_MAX_PAGES,
) -> list[dict[str, Any]] | None:
    """List all caches matching `prefix` (and optional `ref`).

    Returns None if any page fails, has an invalid schema, or appears
    truncated at `max_pages`, signaling the caller not to delete anything.
    """
    if not prefix or max_pages < 1:
        return None

    entries: list[dict[str, Any]] = []
    params: dict[str, str] = {"key": prefix, "per_page": "100"}
    if ref:
        params["ref"] = ref

    for page in range(1, max_pages + 1):
        params["page"] = str(page)
        query = urllib.parse.urlencode(params)
        url = f"{api_base}/repos/{repo}/actions/caches?{query}"
        status, data = _api_request(url, token, method="GET")
        if status != 200 or not isinstance(data, dict):
            print(
                f"prune_gha_caches: listing caches page {page} returned HTTP {status}; aborting cleanup",
                file=sys.stderr,
            )
            return None
        batch = data.get("actions_caches")
        if not isinstance(batch, list):
            print(
                f"prune_gha_caches: missing/invalid actions_caches on page {page}; aborting cleanup",
                file=sys.stderr,
            )
            return None
        for item in batch:
            if not _valid_cache_entry(item):
                print(
                    f"prune_gha_caches: malformed cache entry on page {page}; aborting cleanup",
                    file=sys.stderr,
                )
                return None
        entries.extend(batch)
        total_count = data.get("total_count")
        if len(batch) < 100:
            return entries
        if (
            isinstance(total_count, int)
            and not isinstance(total_count, bool)
            and len(entries) >= total_count
        ):
            return entries

    print(
        f"prune_gha_caches: pagination hit safety cap ({max_pages} pages); aborting cleanup",
        file=sys.stderr,
    )
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--keep-key", required=True)
    parser.add_argument("--ref", default=os.environ.get("GITHUB_REF", ""))
    parser.add_argument("--keep-extra", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    prefix = args.prefix.strip()
    keep_key = args.keep_key.strip()
    ref = args.ref.strip()
    if not prefix or not keep_key or not ref or args.keep_extra < 0:
        print(
            "prune_gha_caches: invalid arguments (--prefix, --keep-key, --ref must be non-empty and --keep-extra >= 0); skipping",
            file=sys.stderr,
        )
        return 0
    if not keep_key.startswith(prefix):
        print(
            f"prune_gha_caches: --keep-key '{keep_key}' does not start with --prefix '{prefix}'; skipping",
            file=sys.stderr,
        )
        return 0

    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    api_base = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    if not args.repo or not token:
        print("prune_gha_caches: missing GITHUB_REPOSITORY or token; skipping", file=sys.stderr)
        return 0

    try:
        caches = list_caches(api_base, args.repo, prefix, token, ref=ref)
    except Exception as exc:
        print(f"prune_gha_caches: failed to list caches: {exc}", file=sys.stderr)
        return 0

    if caches is None:
        return 0

    stale = select_caches_to_delete(
        caches,
        prefix=prefix,
        keep_key=keep_key,
        ref=ref,
        keep_extra=args.keep_extra,
    )
    if not stale:
        print(
            f"prune_gha_caches: no superseded caches for prefix '{prefix}' on '{ref}' "
            f"(replacement '{keep_key}' kept or absent)"
        )
        return 0

    reclaimed_bytes = 0
    deleted = 0
    for entry in stale:
        cid = _safe_int(entry.get("id"))
        key = str(entry.get("key") or "<unknown>")
        size = _safe_int(entry.get("size_in_bytes"))
        if cid <= 0:
            continue
        if args.dry_run:
            print(f"[dry-run] would delete cache id={cid} key={key} ({size / (1024 * 1024):.1f} MiB)")
            continue
        url = f"{api_base}/repos/{args.repo}/actions/caches/{cid}"
        try:
            status, _ = _api_request(url, token, method="DELETE")
        except Exception as exc:
            print(f"prune_gha_caches: failed deleting {key} (id={cid}): {exc}", file=sys.stderr)
            continue
        if status in (200, 204):
            deleted += 1
            reclaimed_bytes += size
            print(f"Deleted superseded cache {key} (id={cid}, {size / (1024 * 1024):.1f} MiB)")
        elif status == 404:
            print(f"Cache {key} (id={cid}) already gone (404)")
        else:
            print(f"prune_gha_caches: DELETE {key} (id={cid}) returned HTTP {status}", file=sys.stderr)

    if not args.dry_run:
        print(
            f"prune_gha_caches: deleted {deleted}/{len(stale)} cache(s) for "
            f"'{prefix}' on '{ref}' ({reclaimed_bytes / (1024 * 1024):.1f} MiB reclaimed)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

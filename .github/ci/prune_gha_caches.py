#!/usr/bin/env python3
"""Prune superseded GitHub Actions cache entries matching a key prefix.

Called after `actions/cache/save` on trusted refs (main / release) so rolling
compiler caches never accumulate and evict each other out of the 10 GB
repository-wide Actions cache quota.

Never fails the job on API/permission errors: cache cleanup is best-effort.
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


def select_caches_to_delete(
    caches: list[dict[str, Any]],
    prefix: str,
    keep_key: str | None = None,
    keep_extra: int = 0,
) -> list[dict[str, Any]]:
    """Return superseded cache entries matching `prefix` that should be deleted.

    Preserves any entry whose key equals `keep_key` plus up to `keep_extra`
    newest other entries (ordered by `created_at` descending, falling back to
    `last_accessed_at` and `id`).
    """
    matching = [c for c in caches if str(c.get("key", "")).startswith(prefix)]
    matching.sort(
        key=lambda c: (
            str(c.get("created_at") or ""),
            str(c.get("last_accessed_at") or ""),
            int(c.get("id") or 0),
        ),
        reverse=True,
    )

    to_delete: list[dict[str, Any]] = []
    kept_others = 0
    for entry in matching:
        if keep_key and entry.get("key") == keep_key:
            continue
        if kept_others < max(0, keep_extra):
            kept_others += 1
            continue
        to_delete.append(entry)
    return to_delete


def _api_request(
    url: str, token: str, method: str = "GET"
) -> tuple[int, dict[str, Any] | None]:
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
            return resp.status, (json.loads(body) if body else None)
    except urllib.error.HTTPError as exc:
        return exc.code, None


def list_caches(api_base: str, repo: str, prefix: str, token: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    encoded_prefix = urllib.parse.quote(prefix, safe="")
    for page in range(1, 11):
        url = (
            f"{api_base}/repos/{repo}/actions/caches"
            f"?key={encoded_prefix}&per_page=100&page={page}"
        )
        status, data = _api_request(url, token, method="GET")
        if status != 200 or not isinstance(data, dict):
            print(f"prune_gha_caches: listing caches returned HTTP {status}; skipping", file=sys.stderr)
            return []
        batch = data.get("actions_caches") or []
        entries.extend(batch)
        if len(batch) < 100:
            break
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--keep-key", default="")
    parser.add_argument("--keep-extra", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    api_base = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    if not args.repo or not token:
        print("prune_gha_caches: missing GITHUB_REPOSITORY or token; skipping", file=sys.stderr)
        return 0

    try:
        caches = list_caches(api_base, args.repo, args.prefix, token)
    except Exception as exc:
        print(f"prune_gha_caches: failed to list caches: {exc}", file=sys.stderr)
        return 0

    stale = select_caches_to_delete(
        caches,
        prefix=args.prefix,
        keep_key=args.keep_key or None,
        keep_extra=args.keep_extra,
    )
    if not stale:
        print(f"prune_gha_caches: no superseded caches for prefix '{args.prefix}'")
        return 0

    reclaimed_bytes = 0
    deleted = 0
    for entry in stale:
        cid = entry.get("id")
        key = entry.get("key", "<unknown>")
        size = int(entry.get("size_in_bytes") or 0)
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
            f"'{args.prefix}' ({reclaimed_bytes / (1024 * 1024):.1f} MiB reclaimed)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Reusable ModelScope folder upload tool. Token read ONLY from env MS_TOKEN.
Usage:
  MS_TOKEN=... python ms_upload.py <repo_id> <folder_path> [path_in_repo] [max_workers] [--include PAT] [--exclude PAT]
Example:
  MS_TOKEN=... python ms_upload.py luyanaa/Data ./corpus/ds002778 _test_lfs/ds002778 2
"""
import os
import sys
import json
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from neobert.eeg.shard_catalog import upload_manifest_last  # noqa: E402


def main():
    from modelscope.hub.api import HubApi
    token = os.environ.get("MS_TOKEN", "").strip() or os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
    if not token:
        print("ERROR: MS_TOKEN or MODELSCOPE_API_TOKEN not set", file=sys.stderr)
        return 2
    repo_id = sys.argv[1]
    folder_path = sys.argv[2]
    path_in_repo = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else ""
    max_workers = None
    include = None
    exclude = None
    # parse remaining args
    rest = sys.argv[3:]
    i = 0
    positional = []
    while i < len(rest):
        a = rest[i]
        if a == "--include":
            include = rest[i + 1]; i += 2
        elif a == "--exclude":
            exclude = rest[i + 1]; i += 2
        elif a.startswith("--"):
            i += 1
        else:
            positional.append(a); i += 1
    if len(positional) >= 1:
        path_in_repo = positional[0]
    if len(positional) >= 2:
        max_workers = int(positional[1])

    api = HubApi()
    api.login(token)
    print(f"uploading {folder_path} -> {repo_id}:{path_in_repo or '/'} workers={max_workers} (manifest-last)", flush=True)
    summary = upload_manifest_last(
        api, folder_path, path_in_repo, repo_id=repo_id, repo_type="dataset",
        commit_message=f"upload {os.path.basename(folder_path.rstrip('/'))}",
        max_workers=max_workers,
        include=[include] if isinstance(include, str) else include,
        exclude=[exclude] if isinstance(exclude, str) else exclude,
        log_fn=lambda m: print(m, flush=True),
    )
    print("UPLOAD_OK " + json.dumps(summary["phases"], default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

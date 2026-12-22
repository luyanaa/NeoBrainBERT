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


def main():
    from modelscope.hub.api import HubApi
    token = os.environ.get("MS_TOKEN", "").strip()
    if not token:
        print("ERROR: MS_TOKEN not set", file=sys.stderr)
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
    kwargs = dict(repo_id=repo_id, folder_path=folder_path, repo_type="dataset",
                  commit_message=f"upload {os.path.basename(folder_path.rstrip('/'))}",
                  path_in_repo=path_in_repo)
    if max_workers:
        kwargs["max_workers"] = max_workers
    if include:
        kwargs["allow_patterns"] = [include] if isinstance(include, str) else include
    if exclude:
        kwargs["ignore_patterns"] = [exclude] if isinstance(exclude, str) else exclude
    print(f"uploading {folder_path} -> {repo_id}:{path_in_repo or '/'} workers={max_workers}", flush=True)
    r = api.upload_folder(**kwargs)
    print("UPLOAD_OK " + json.dumps(r, default=str)[:300], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

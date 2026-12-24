#!/usr/bin/env python3
"""ModelScope auth + namespace discovery helper. Token read ONLY from env MS_TOKEN.
Never writes the token to disk. Usage: MS_TOKEN=... python ms_helper.py whoami
"""
import os
import sys
import json
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from neobert.eeg.shard_catalog import upload_manifest_last  # noqa: E402


def get_api():
    from modelscope.hub.api import HubApi
    token = os.environ.get("MS_TOKEN", "").strip() or os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
    if not token:
        print("ERROR: MS_TOKEN or MODELSCOPE_API_TOKEN env var not set", file=sys.stderr)
        sys.exit(2)
    api = HubApi()
    api.login(token)
    return api


def cmd_whoami():
    api = get_api()
    print("login OK")
    for meth in ("whoami", "get_user_info", "get_current_user", "user_info"):
        if hasattr(api, meth):
            try:
                info = getattr(api, meth)()
                print(f"{meth}: {json.dumps(info, default=str)[:800]}")
            except Exception as e:
                print(f"{meth} raised: {type(e).__name__}: {str(e)[:200]}")


def cmd_list(namespace):
    api = get_api()
    for meth in ("list_datasets", "get_datasets", "list_repos"):
        if hasattr(api, meth):
            try:
                r = getattr(api, meth)(namespace=namespace)
                print(f"{meth}: {json.dumps(r, default=str)[:1500]}")
                return
            except Exception as e:
                print(f"{meth} raised: {type(e).__name__}: {str(e)[:200]}")
    # fallback: list public methods
    print("methods:", [m for m in dir(api) if not m.startswith("_") and any(
        k in m.lower() for k in ("list", "dataset", "repo"))])


def cmd_create(namespace, repo_name):
    api = get_api()
    try:
        r = api.create_dataset(dataset_name=repo_name, namespace=namespace)
        print(f"create_dataset OK: {json.dumps(r, default=str)[:400]}")
    except Exception as e:
        print(f"create_dataset raised: {type(e).__name__}: {str(e)[:300]}")


def cmd_upload(repo_id, folder_path, commit_message="upload via ms_helper"):
    api = get_api()
    try:
        summary = upload_manifest_last(
            api, folder_path, repo_id=repo_id,
            commit_message=commit_message, repo_type="dataset",
            log_fn=lambda m: print(m, flush=True),
        )
        print(f"upload_manifest_last OK: {json.dumps(summary['phases'], default=str)}")
    except Exception as e:
        print(f"upload_manifest_last raised: {type(e).__name__}: {str(e)[:300]}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "whoami"
    if cmd == "whoami":
        cmd_whoami()
    elif cmd == "list":
        cmd_list(sys.argv[2])
    elif cmd == "create":
        cmd_create(sys.argv[2], sys.argv[3])
    elif cmd == "upload":
        cmd_upload(sys.argv[2], sys.argv[3],
                   sys.argv[4] if len(sys.argv) > 4 else "upload via ms_helper")
    else:
        print(f"unknown cmd {cmd}", file=sys.stderr)
        sys.exit(2)

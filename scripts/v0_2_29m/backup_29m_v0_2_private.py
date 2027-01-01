#!/usr/bin/env python3
"""Throttled private off-site backup & independent readback verification for 29M v0.2.

Targets dedicated private ModelScope repo ``luyanaa/NeoBrainBERT-29M-v0-2-private``.
Covers BOTH L1 research milestone bundles and optional pinned L2 recovery checkpoints.
STRICTLY forbids touching ``luyanaa/NeoBrainBERT-29M-v0-1-private`` or any public repo.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
import torch
import yaml
from modelscope.hub.api import HubApi
from safetensors.torch import load_file

REPO_ID = "luyanaa/NeoBrainBERT-29M-v0-2-private"
FORBIDDEN_REPO = "luyanaa/NeoBrainBERT-29M-v0-1-private"
EXPECTED_OWNER = "luyanaa"
CODE_ROOT = Path("/root/NeoBERT_ablation_5m")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_text(text: str) -> str:
    return text.replace("/root/", "<HOST_ROOT>/")


def _sanitize_json_obj(obj, *, mode: str = "generic"):
    if mode == "dataset_manifest" and isinstance(obj, dict):
        out = dict(obj)
        if "identity_registry" in out:
            reg = out["identity_registry"]
            out["identity_registry_sanitized"] = True
            out["identity_registry_keys_removed"] = sorted(reg.keys()) if isinstance(reg, dict) else []
            out["identity_registry"] = {}
        return _sanitize_json_obj(out, mode="generic")
    if mode == "validation_panel" and isinstance(obj, dict):
        out = dict(obj)
        if "subjects" in out:
            out["subject_count"] = len(out["subjects"]) if isinstance(out["subjects"], (list, dict)) else None
            out["subjects"] = []
        if "window_ids" in out:
            out["window_count"] = len(out["window_ids"]) if isinstance(out["window_ids"], list) else None
            out["window_ids"] = []
        return _sanitize_json_obj(out, mode="generic")
    if isinstance(obj, dict):
        return {k: _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, str):
        return _sanitize_text(obj)
    return obj


def _copy_sanitized_file(src: Path, dst: Path, *, json_mode: str = "generic") -> None:
    if src.suffix == ".json":
        obj = _sanitize_json_obj(json.loads(src.read_text(encoding="utf-8")), mode=json_mode)
        dst.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elif src.suffix in (".yaml", ".yml", ".txt", ".log", ".md"):
        dst.write_text(_sanitize_text(src.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
    else:
        shutil.copy2(src, dst)


def _write_sha256sums(root: Path) -> Tuple[int, int, str]:
    rows: List[str] = []
    total_bytes = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or (p.name == "SHA256SUMS" and p.parent == root):
            continue
        rows.append(f"{_sha256(p)}  {p.relative_to(root).as_posix()}")
        total_bytes += p.stat().st_size
    out = root / "SHA256SUMS"
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows), total_bytes, _sha256(out)


def _check_privacy(api: HubApi) -> Dict[str, object]:
    info = api.get_repo(REPO_ID, "model")
    vis = getattr(getattr(info, "visibility", None), "value", getattr(info, "visibility", None))
    if vis != 1:
        raise RuntimeError(f"ABORT: repo {REPO_ID} visibility={vis} (expected 1=private)")
    anon_statuses = {}
    for k, suffix in (("metadata", ""), ("tree", "/repo/files?Revision=master&Recursive=false")):
        with requests.Session() as sess:
            sess.trust_env = False
            res = sess.get(f"https://www.modelscope.cn/api/v1/models/{REPO_ID}{suffix}", allow_redirects=False, timeout=15)
        if res.status_code not in (401, 403, 404):
            raise RuntimeError(f"ABORT: anonymous GET {k} returned {res.status_code}")
        anon_statuses[k] = int(res.status_code)
    return {"visibility_value": int(vis), "anonymous_http": anon_statuses}


def _strip_prefix(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if sd and all(k.startswith("trunk.") for k in sd):
        return {k[len("trunk."):]: v for k, v in sd.items()}
    return sd


def _stage_pinned_l2(pinned_l2_dir: Path, stage_root: Path) -> Dict[str, object]:
    """Copy verified pinned L2 recovery checkpoints intact (preserving COMMITTED hashes)."""
    if not pinned_l2_dir.is_dir():
        raise FileNotFoundError(f"pinned_l2_dir not found: {pinned_l2_dir}")
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from neobert.eeg.checkpoint import validate as validate_l2_checkpoint

    dst_base = stage_root / "pinned_l2"
    dst_base.mkdir(parents=True, exist_ok=True)
    l2_dirs = sorted(p for p in pinned_l2_dir.iterdir() if p.is_dir() and p.name.startswith("l2_"))
    staged_names: List[str] = []
    l2_bytes = 0
    for pdir in l2_dirs:
        validate_l2_checkpoint(pdir)
        out_dir = dst_base / pdir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in sorted(pdir.rglob("*")):
            rel = item.relative_to(pdir)
            target = out_dir / rel
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif item.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
                l2_bytes += target.stat().st_size
        # Verify trainer_state.json contains zero host /root/ paths without altering COMMITTED files.
        ts_text = (out_dir / "trainer_state.json").read_text(encoding="utf-8")
        if "/root/" in ts_text:
            raise RuntimeError(f"ABORT: unsanitized /root/ path inside {out_dir / 'trainer_state.json'}")
        staged_names.append(pdir.name)
    mf_src = pinned_l2_dir / "pinned_l2_manifest.json"
    if mf_src.is_file():
        _copy_sanitized_file(mf_src, dst_base / "pinned_l2_manifest.json")
    return {"n_pinned_l2": len(staged_names), "pinned_l2_names": staged_names, "pinned_l2_bytes": l2_bytes}


def _stage_bundle_tree(arch_dir: Path, stage_root: Path, *, pinned_l2_dir: Optional[Path] = None) -> Dict[str, object]:
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)
    bdirs = sorted(p for p in arch_dir.iterdir() if p.is_dir())
    if not bdirs:
        raise RuntimeError(f"No L1 bundles found in {arch_dir}")
    n_st = 0
    sanitized = {"dataset_manifest_identity_cleared": 0, "validation_panel_stripped": 0, "exposure_npz_omitted": 0}
    for bdir in bdirs:
        bdst = stage_root / bdir.name
        bdst.mkdir(parents=True, exist_ok=True)
        for item in sorted(bdir.iterdir()):
            if not item.is_file() or item.name == "SHA256SUMS":
                continue
            if item.name == "exposure_state.npz":
                sanitized["exposure_npz_omitted"] += 1
                continue
            if item.suffix == ".safetensors":
                shutil.copy2(item, bdst / item.name)
                n_st += 1
            elif item.name == "dataset_manifest.json":
                _copy_sanitized_file(item, bdst / item.name, json_mode="dataset_manifest")
                sanitized["dataset_manifest_identity_cleared"] += 1
            elif item.name == "validation_panel.json":
                _copy_sanitized_file(item, bdst / item.name, json_mode="validation_panel")
                sanitized["validation_panel_stripped"] += 1
            else:
                _copy_sanitized_file(item, bdst / item.name)
        b_rows = [f"{_sha256(p)}  {p.name}" for p in sorted(bdst.iterdir()) if p.is_file() and p.name != "SHA256SUMS"]
        (bdst / "SHA256SUMS").write_text("\n".join(b_rows) + "\n", encoding="utf-8")

    l2_summary: Dict[str, object] = {"n_pinned_l2": 0, "pinned_l2_names": [], "pinned_l2_bytes": 0}
    if pinned_l2_dir is not None:
        l2_summary = _stage_pinned_l2(pinned_l2_dir, stage_root)

    leaks = sum(
        1 for p in stage_root.rglob("*")
        if p.is_file() and p.suffix in (".json", ".yaml", ".yml", ".txt", ".log", ".md")
        and "/root/" in p.read_text(encoding="utf-8", errors="replace")
    )
    assert leaks == 0, f"Found {leaks} unsanitized /root/ leaks!"
    n_files, total_bytes, root_sha = _write_sha256sums(stage_root)
    final_name = next((b.name for b in bdirs if b.name.endswith("_FINAL")), bdirs[-1].name)
    return {
        "n_bundles": len(bdirs),
        "n_safetensors": n_st,
        "n_staged_files_excl_root_manifest": n_files,
        "total_bytes_excl_root_manifest": total_bytes,
        "root_sha256sums_digest": root_sha,
        "sanitization": sanitized,
        "pinned_l2": l2_summary,
        "root_path_leaks": leaks,
        "readback_bundle": final_name,
    }


def _verify_readback(api: HubApi, prefix: str, arch_dir: Path, readback_root: Path, bundle_name: str, rev: str, manifest: Dict[str, Tuple[str, int]]) -> Dict[str, object]:
    if readback_root.exists():
        shutil.rmtree(readback_root)
    cache_dir = readback_root / "empty_cache"
    dl_dir = readback_root / "bundle"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dl_dir.mkdir(parents=True, exist_ok=True)
    expected = {k[len(bundle_name) + 1:]: v for k, v in manifest.items() if k.startswith(bundle_name + "/")}
    from modelscope.hub.file_download import model_file_download

    for fname, (exp_sha, exp_bytes) in sorted(expected.items()):
        lp = Path(model_file_download(model_id=REPO_ID, file_path=f"{prefix}/{bundle_name}/{fname}", revision=rev, cache_dir=str(cache_dir)))
        assert _sha256(lp) == exp_sha and lp.stat().st_size == exp_bytes, f"Mismatch on {fname}"
        shutil.copy2(lp, dl_dir / fname)

    if str(CODE_ROOT) not in sys.path:
        sys.path.insert(0, str(CODE_ROOT))
    from neobert.eeg.pilot_model import build_pilot_trunk

    raw_cfg = yaml.safe_load((dl_dir / "model_config.yaml").read_text(encoding="utf-8"))
    orig_dir = arch_dir / bundle_name
    torch.manual_seed(20270102)
    _, cfg = build_pilot_trunk(raw_cfg)
    x = torch.randn(2, 4, 8, cfg.patch_len, dtype=torch.float32)
    c = torch.randn(2, 4, 8, 4, dtype=torch.float32)
    v = torch.ones(2, 4, 8, dtype=torch.bool)
    parity = {}
    for comp in ("student", "teacher_ema"):
        m_rb, _ = build_pilot_trunk(raw_cfg)
        m_rb.load_state_dict(_strip_prefix(load_file(str(dl_dir / f"{comp}.safetensors"))), strict=True)
        m_rb.eval()
        m_og, _ = build_pilot_trunk(raw_cfg)
        m_og.load_state_dict(_strip_prefix(load_file(str(orig_dir / f"{comp}.safetensors"))), strict=True)
        m_og.eval()
        with torch.inference_mode():
            diff = float((m_rb(x, c, mask=None, valid=v, grid=(4, 8))[-1] - m_og(x, c, mask=None, valid=v, grid=(4, 8))[-1]).abs().max().item())
        assert diff == 0.0, f"{comp} parity mismatch: {diff}"
        parity[comp] = {"strict_load": True, "forward_max_abs": diff}
    return {"bundle": bundle_name, "revision": rev, "files_verified": len(expected), "mismatches": 0, "parity": parity}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch-dir", type=Path, required=True)
    parser.add_argument("--pinned-l2-dir", type=Path, default=None)
    parser.add_argument("--prefix", type=str, required=True)
    parser.add_argument("--proof-path", type=Path, required=True)
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--cleanup-stage", action="store_true")
    args = parser.parse_args()

    assert REPO_ID != FORBIDDEN_REPO
    t0 = datetime.datetime.now(datetime.timezone.utc)
    safe_prefix = args.prefix.replace("/", "_")
    stage_root = args.arch_dir.parent / f"{safe_prefix}_upload_stage"
    readback_root = args.arch_dir.parent / f"{safe_prefix}_readback_verify"
    stage_info = _stage_bundle_tree(args.arch_dir, stage_root, pinned_l2_dir=args.pinned_l2_dir)
    print(
        f"[backup:{args.prefix}] staged {stage_info['n_bundles']} L1 bundles / "
        f"{stage_info['pinned_l2']['n_pinned_l2']} L2 pins / "
        f"{stage_info['n_staged_files_excl_root_manifest']} files",
        flush=True,
    )
    if args.stage_only:
        if args.cleanup_stage:
            shutil.rmtree(stage_root, ignore_errors=True)
        return 0

    api = HubApi()
    assert getattr(api.whoami(), "username", "") == EXPECTED_OWNER
    created_now = False
    try:
        api.get_repo(REPO_ID, "model")
    except Exception:
        api.create_repo(REPO_ID, visibility=1, repo_type="model", exist_ok=False)
        created_now = True

    privacy_before = _check_privacy(api)
    if hasattr(api, "uploader") and hasattr(api.uploader, "_create_repo_fn"):
        api.uploader._create_repo_fn = None
    api.upload_folder(
        repo_id=REPO_ID, folder_path=str(stage_root), path_in_repo=args.prefix,
        commit_message=f"Archive 29M v0.2 {args.prefix} ({stage_info['n_bundles']} L1 + {stage_info['pinned_l2']['n_pinned_l2']} L2, sanitized)",
        repo_type="model", disable_tqdm=True, use_cache=False, sync_remote_repo=False, max_workers=2,
    )
    revs = api.list_repo_revisions(REPO_ID, "model")
    rev = next(x["Sha"] for x in revs if x["Revision"] == "master")
    assert re.fullmatch(r"[0-9a-f]{40}", rev)
    privacy_after = _check_privacy(api)

    manifest: Dict[str, Tuple[str, int]] = {}
    for line in (stage_root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            sha, rel = line.split("  ", 1)
            manifest[rel] = (sha, (stage_root / rel).stat().st_size)
    manifest["SHA256SUMS"] = (_sha256(stage_root / "SHA256SUMS"), (stage_root / "SHA256SUMS").stat().st_size)

    remote_files = {
        x.path: x for x in api.list_repo_files(REPO_ID, "model", revision=rev, recursive=True)
        if x.type not in ("tree", "dir", "directory") and x.path.startswith(args.prefix + "/")
    }
    assert set(remote_files) == {f"{args.prefix}/{k}" for k in manifest}
    for rel, (exp_sha, exp_bytes) in manifest.items():
        rf = remote_files[f"{args.prefix}/{rel}"]
        assert rf.size == exp_bytes
        if getattr(rf, "sha256", None):
            assert rf.sha256.lower() == exp_sha.lower()

    readback = _verify_readback(api, args.prefix, args.arch_dir, readback_root, str(stage_info["readback_bundle"]), rev, manifest)
    proof = {
        "schema": "neobrainbert-29m-v0-2-backup-proof/1",
        "repo_id": REPO_ID,
        "prefix": args.prefix,
        "created_now": created_now,
        "revision": rev,
        "previous_29m_v0_1_private_repo_untouched": True,
        "started_utc": t0.isoformat(),
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "privacy_before_upload": privacy_before,
        "privacy_after_upload": privacy_after,
        "stage_summary": stage_info,
        "remote_files_verified": len(remote_files),
        "readback_verification": readback,
    }
    args.proof_path.parent.mkdir(parents=True, exist_ok=True)
    args.proof_path.write_text(json.dumps(proof, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.cleanup_stage:
        shutil.rmtree(stage_root, ignore_errors=True)
        shutil.rmtree(readback_root, ignore_errors=True)
    print(f"[backup:{args.prefix}] PROOF SAVED to {args.proof_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Throttled private off-site backup & independent readback verification for Stage 1B.

Creates/uses dedicated private ModelScope repo ``luyanaa/NeoBrainBERT-5M-Ablation-v1-private``
(NEVER touches ``luyanaa/NeoBrainBERT-29M-v0-1-private`` or any public repo).

Steps:
  1. Sanitize & stage all 20 Stage 1B runs + metadata (clears identity_registry,
     validation_panel subjects/window_ids, replaces /root/ paths, omits exposure_state.npz;
     copies .safetensors verbatim; writes per-bundle and root SHA256SUMS).
  2. Create private repo (visibility=1) if absent, verify visibility==1 AND anonymous
     HTTP GET returns 401/403/404 BEFORE upload.
  3. Upload with max_workers=2, use_cache=False (run under nice -n 19 ionice -c 3).
  4. Verify remote commit SHA, exact file set/sizes/SHA256, and post-upload anonymous 401/403/404.
  5. Independently download a complete L1 bundle (a0_ts/lr_0p00015) into an empty
     readback dir (fresh cache), verify SHA256, CPU strict=True load for student &
     teacher_ema, predictor tensor keys/shapes/SHA256, and deterministic forward parity
     max_abs == 0.0 against the original local Stage 1B bundle.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import requests
import torch
import yaml
from modelscope.hub.api import HubApi
from safetensors.torch import load_file

REPO_ID = "luyanaa/NeoBrainBERT-5M-Ablation-v1-private"
FORBIDDEN_REPO = "luyanaa/NeoBrainBERT-29M-v0-1-private"
EXPECTED_OWNER = "luyanaa"
PREFIX = "stage1b_lr_scout"

CODE_ROOT = Path("/root/NeoBERT_ablation_5m")
SRC_ROOT = Path("/root/autodl-tmp/NeoBERT_logs/ablation_5m_v1/stage1b_lr_scout")
ARCHIVE_DIR = Path("/root/autodl-tmp/NeoBERT_archive/ablation_5m_v1")
STAGE_ROOT = ARCHIVE_DIR / "stage1b_upload_stage"
READBACK_ROOT = ARCHIVE_DIR / "stage1b_readback_verify"
PROOF_PATH = ARCHIVE_DIR / "stage1b_backup_proof.json"
READBACK_REL_BUNDLE = "a0_ts/lr_0p00015/l1/CN5_A0_TS_FINAL"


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


def _write_sha256sums(root: Path) -> Tuple[int, int, str]:
    rows = []
    total_bytes = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS" and p.parent == root:
            continue
        rel = p.relative_to(root).as_posix()
        total_bytes += p.stat().st_size
        rows.append(f"{_sha256(p)}  {rel}")
    manifest_text = "\n".join(rows) + "\n"
    out = root / "SHA256SUMS"
    out.write_text(manifest_text, encoding="utf-8")
    return len(rows), total_bytes, _sha256(out)


def _stage_sanitized_copy() -> Dict[str, object]:
    if STAGE_ROOT.exists():
        shutil.rmtree(STAGE_ROOT)
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)

    # Top-level summaries
    for fname in ("locked_lrs.json", "summary.json", "runner.log"):
        src = SRC_ROOT / fname
        if src.is_file():
            dst = STAGE_ROOT / fname
            if src.suffix == ".json":
                obj = _sanitize_json_obj(json.loads(src.read_text(encoding="utf-8")))
                dst.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            else:
                dst.write_text(_sanitize_text(src.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")

    n_runs = 0
    n_safetensors = 0
    sanitized_fields = {"dataset_manifest_identity_cleared": 0, "validation_panel_stripped": 0, "exposure_npz_omitted": 0}
    for run_res in sorted(SRC_ROOT.glob("*/*/run_result.json")):
        run_dir = run_res.parent
        rel_run = run_dir.relative_to(SRC_ROOT)
        dst_run = STAGE_ROOT / rel_run
        dst_run.mkdir(parents=True, exist_ok=True)
        n_runs += 1
        for meta in ("run_result.json", "fixed_jepa_val.json", "train.log"):
            s = run_dir / meta
            if not s.is_file():
                continue
            d = dst_run / meta
            if s.suffix == ".json":
                obj = _sanitize_json_obj(json.loads(s.read_text(encoding="utf-8")))
                d.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            else:
                d.write_text(_sanitize_text(s.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
        l1_src_parent = run_dir / "l1"
        if not l1_src_parent.is_dir():
            continue
        for bdir in sorted(p for p in l1_src_parent.iterdir() if p.is_dir()):
            bdst = dst_run / "l1" / bdir.name
            bdst.mkdir(parents=True, exist_ok=True)
            for item in sorted(bdir.iterdir()):
                if not item.is_file():
                    continue
                if item.name == "exposure_state.npz":
                    sanitized_fields["exposure_npz_omitted"] += 1
                    continue
                if item.name == "SHA256SUMS":
                    continue  # recomputed over sanitized staged bundle
                if item.suffix == ".safetensors":
                    shutil.copy2(item, bdst / item.name)
                    n_safetensors += 1
                elif item.name == "dataset_manifest.json":
                    obj = _sanitize_json_obj(json.loads(item.read_text(encoding="utf-8")), mode="dataset_manifest")
                    (bdst / item.name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    sanitized_fields["dataset_manifest_identity_cleared"] += 1
                elif item.name == "validation_panel.json":
                    obj = _sanitize_json_obj(json.loads(item.read_text(encoding="utf-8")), mode="validation_panel")
                    (bdst / item.name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    sanitized_fields["validation_panel_stripped"] += 1
                elif item.suffix in (".json",):
                    obj = _sanitize_json_obj(json.loads(item.read_text(encoding="utf-8")))
                    (bdst / item.name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                elif item.suffix in (".yaml", ".yml", ".txt"):
                    (bdst / item.name).write_text(_sanitize_text(item.read_text(encoding="utf-8")), encoding="utf-8")
                else:
                    shutil.copy2(item, bdst / item.name)
            # Per-bundle SHA256SUMS over staged bundle
            b_rows = [f"{_sha256(p)}  {p.name}" for p in sorted(bdst.iterdir()) if p.is_file() and p.name != "SHA256SUMS"]
            (bdst / "SHA256SUMS").write_text("\n".join(b_rows) + "\n", encoding="utf-8")

    # Verify zero /root/ leaks inside text files of staging tree
    root_leaks = 0
    for p in STAGE_ROOT.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".yaml", ".yml", ".txt", ".log"):
            if "/root/" in p.read_text(encoding="utf-8", errors="replace"):
                root_leaks += 1
    assert root_leaks == 0, f"Found {root_leaks} files with unsanitized /root/ paths!"

    n_files, total_bytes, root_sha = _write_sha256sums(STAGE_ROOT)
    assert n_runs == 20, f"Expected 20 Stage 1B runs, got {n_runs}"
    assert n_safetensors == 60, f"Expected 60 safetensors, got {n_safetensors}"
    return {
        "n_runs": n_runs,
        "n_safetensors": n_safetensors,
        "n_staged_files_excl_root_manifest": n_files,
        "total_bytes_excl_root_manifest": total_bytes,
        "root_sha256sums_digest": root_sha,
        "sanitization": sanitized_fields,
        "root_path_leaks": root_leaks,
    }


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
            raise RuntimeError(f"ABORT: anonymous GET {k} returned {res.status_code} (expected 401/403/404)")
        anon_statuses[k] = int(res.status_code)
    return {"visibility_value": int(vis), "anonymous_http": anon_statuses}


def _get_master_rev(api: HubApi) -> str:
    revs = api.list_repo_revisions(REPO_ID, "model")
    sha = next(x["Sha"] for x in revs if x["Revision"] == "master")
    assert re.fullmatch(r"[0-9a-f]{40}", sha), f"Invalid commit sha: {sha}"
    return sha


def _strip_prefix(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if sd and all(k.startswith("trunk.") for k in sd):
        return {k[len("trunk."):]: v for k, v in sd.items()}
    return sd


def _verify_readback_and_strict_load(api: HubApi, rev: str, staged_manifest: Dict[str, Tuple[str, int]]) -> Dict[str, object]:
    if READBACK_ROOT.exists():
        shutil.rmtree(READBACK_ROOT)
    READBACK_ROOT.mkdir(parents=True, exist_ok=True)
    cache_dir = READBACK_ROOT / "empty_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = READBACK_ROOT / "bundle"
    dl_dir.mkdir(parents=True, exist_ok=True)

    remote_prefix = f"{PREFIX}/{READBACK_REL_BUNDLE}"
    expected_bundle = {
        k[len(READBACK_REL_BUNDLE) + 1:]: v
        for k, v in staged_manifest.items()
        if k.startswith(READBACK_REL_BUNDLE + "/")
    }
    assert expected_bundle, f"No staged entries found for {READBACK_REL_BUNDLE}"

    # Download each file in bundle from immutable commit rev with fresh empty cache
    from modelscope.hub.file_download import model_file_download

    mismatches = []
    verified_files = 0
    for fname, (exp_sha, exp_bytes) in sorted(expected_bundle.items()):
        rpath = f"{remote_prefix}/{fname}"
        local_p = Path(
            model_file_download(
                model_id=REPO_ID,
                file_path=rpath,
                revision=rev,
                cache_dir=str(cache_dir),
            )
        )
        got_sha = _sha256(local_p)
        got_bytes = local_p.stat().st_size
        if got_sha != exp_sha or got_bytes != exp_bytes:
            mismatches.append({"file": fname, "exp_sha": exp_sha, "got_sha": got_sha, "exp_bytes": exp_bytes, "got_bytes": got_bytes})
        shutil.copy2(local_p, dl_dir / fname)
        verified_files += 1
    assert not mismatches, f"Readback SHA/size mismatch: {mismatches}"

    # CPU strict=True load & deterministic forward parity vs original Stage 1B bundle
    if str(CODE_ROOT) not in sys.path:
        sys.path.insert(0, str(CODE_ROOT))
    from neobert.eeg.model import EEGModelConfig, EEGNeoBERT

    orig_dir = SRC_ROOT / READBACK_REL_BUNDLE
    raw_cfg = yaml.safe_load((dl_dir / "model_config.yaml").read_text(encoding="utf-8"))
    raw_cfg.pop("model_type", None)
    for k in ("layer_types", "stem_conv_kernels", "temporal_dilations", "temporal_shifts", "coord_scale"):
        if k in raw_cfg and raw_cfg[k] is not None:
            raw_cfg[k] = tuple(raw_cfg[k])
    cfg = EEGModelConfig(**raw_cfg)

    torch.manual_seed(20261231)
    x = torch.randn(2, 4, 8, cfg.patch_len, dtype=torch.float32)
    c = torch.randn(2, 4, 8, 4, dtype=torch.float32)
    v = torch.ones(2, 4, 8, dtype=torch.bool)

    parity = {}
    for comp in ("student", "teacher_ema"):
        m_rb = EEGNeoBERT(cfg)
        m_rb.load_state_dict(_strip_prefix(load_file(str(dl_dir / f"{comp}.safetensors"))), strict=True)
        m_rb.eval()
        m_og = EEGNeoBERT(cfg)
        m_og.load_state_dict(_strip_prefix(load_file(str(orig_dir / f"{comp}.safetensors"))), strict=True)
        m_og.eval()
        with torch.inference_mode():
            o_rb = m_rb(x, c, mask=None, valid=v, grid=(4, 8))[-1]
            o_og = m_og(x, c, mask=None, valid=v, grid=(4, 8))[-1]
        max_abs = float((o_rb - o_og).abs().max().item())
        assert max_abs == 0.0, f"{comp} forward parity mismatch: {max_abs}"
        parity[comp] = {"strict_load": True, "forward_max_abs": max_abs}

    # Verify predictor safetensors keys/shapes/SHA256 match original verbatim
    pred_rb = load_file(str(dl_dir / "predictor.safetensors"))
    pred_og = load_file(str(orig_dir / "predictor.safetensors"))
    assert set(pred_rb.keys()) == set(pred_og.keys()), "Predictor key mismatch"
    pred_max_abs = max(float((pred_rb[k].float() - pred_og[k].float()).abs().max().item()) for k in pred_rb)
    assert pred_max_abs == 0.0, f"Predictor tensor mismatch: {pred_max_abs}"
    parity["predictor"] = {"keys": len(pred_rb), "tensor_max_abs": pred_max_abs, "sha256_match": _sha256(dl_dir / "predictor.safetensors") == _sha256(orig_dir / "predictor.safetensors")}

    return {
        "bundle": READBACK_REL_BUNDLE,
        "revision": rev,
        "files_verified": verified_files,
        "mismatches": 0,
        "parity": parity,
    }


def main() -> int:
    assert REPO_ID != FORBIDDEN_REPO
    t0 = datetime.datetime.now(datetime.timezone.utc)
    api = HubApi()
    me = api.whoami()
    username = getattr(me, "username", str(me))
    assert username == EXPECTED_OWNER, f"Unexpected owner: {username}"

    print("[backup] staging sanitized Stage 1B copy...", flush=True)
    stage_info = _stage_sanitized_copy()
    print(f"[backup] staged {stage_info['n_staged_files_excl_root_manifest']} files, {stage_info['total_bytes_excl_root_manifest']} bytes, root_sha={stage_info['root_sha256sums_digest'][:16]}...", flush=True)

    # Create private repo if absent (visibility=1 => private)
    created_now = False
    try:
        api.get_repo(REPO_ID, "model")
    except Exception:
        print(f"[backup] creating private repo {REPO_ID} (visibility=1)...", flush=True)
        api.create_repo(REPO_ID, visibility=1, repo_type="model", exist_ok=False)
        created_now = True

    privacy_before = _check_privacy(api)
    print(f"[backup] privacy gate BEFORE upload PASSED: {privacy_before}", flush=True)

    # Disable auto-create hook inside uploader if present
    if hasattr(api, "uploader") and hasattr(api.uploader, "_create_repo_fn"):
        api.uploader._create_repo_fn = None

    print(f"[backup] uploading {STAGE_ROOT} -> {REPO_ID}:{PREFIX} (max_workers=2, use_cache=False)...", flush=True)
    api.upload_folder(
        repo_id=REPO_ID,
        folder_path=str(STAGE_ROOT),
        path_in_repo=PREFIX,
        commit_message="Archive Stage 1B LR scout (20 runs, 60 safetensors, sanitized)",
        repo_type="model",
        disable_tqdm=True,
        use_cache=False,
        sync_remote_repo=False,
        max_workers=2,
    )

    rev = _get_master_rev(api)
    privacy_after = _check_privacy(api)
    print(f"[backup] upload done at rev={rev}; privacy AFTER={privacy_after}", flush=True)

    # Verify remote tree matches local SHA256SUMS manifest
    staged_manifest: Dict[str, Tuple[str, int]] = {}
    for line in (STAGE_ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sha, rel = line.split("  ", 1)
        staged_manifest[rel] = (sha, (STAGE_ROOT / rel).stat().st_size)
    staged_manifest["SHA256SUMS"] = (_sha256(STAGE_ROOT / "SHA256SUMS"), (STAGE_ROOT / "SHA256SUMS").stat().st_size)

    remote_files = {
        x.path: x
        for x in api.list_repo_files(REPO_ID, "model", revision=rev, recursive=True)
        if x.type not in ("tree", "dir", "directory") and x.path.startswith(PREFIX + "/")
    }
    expected_paths = {f"{PREFIX}/{k}" for k in staged_manifest}
    missing = sorted(expected_paths - set(remote_files))
    extra = sorted(set(remote_files) - expected_paths)
    assert not missing and not extra, f"Remote tree mismatch: missing={missing[:5]} extra={extra[:5]}"
    digest_mismatches = 0
    for rel, (exp_sha, exp_bytes) in staged_manifest.items():
        rf = remote_files[f"{PREFIX}/{rel}"]
        assert rf.size == exp_bytes, f"Size mismatch {rel}: {rf.size} vs {exp_bytes}"
        if getattr(rf, "sha256", None) and rf.sha256.lower() != exp_sha.lower():
            digest_mismatches += 1
    assert digest_mismatches == 0, f"Remote digest mismatches: {digest_mismatches}"
    print(f"[backup] remote tree verified: {len(remote_files)}/{len(expected_paths)} files, 0 size/digest mismatches", flush=True)

    print("[backup] running independent empty-cache readback + CPU strict load...", flush=True)
    readback_info = _verify_readback_and_strict_load(api, rev, staged_manifest)
    print(f"[backup] readback VERIFIED: {readback_info}", flush=True)

    proof = {
        "schema": "neobrainbert-5m-stage1b-backup-proof/1",
        "repo_id": REPO_ID,
        "prefix": PREFIX,
        "created_now": created_now,
        "revision": rev,
        "started_utc": t0.isoformat(),
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "previous_29m_private_repo_untouched": True,
        "stage_summary": stage_info,
        "privacy_before_upload": privacy_before,
        "privacy_after_upload": privacy_after,
        "remote_files_verified": len(remote_files),
        "remote_digest_mismatches": digest_mismatches,
        "readback_verification": readback_info,
    }
    PROOF_PATH.write_text(json.dumps(proof, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[backup] PROOF SAVED to {PROOF_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

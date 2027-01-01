#!/usr/bin/env python3
"""Throttled private off-site backup & independent readback verification for Stage 2 / Stage 2.5.

Uses dedicated private ModelScope repo ``luyanaa/NeoBrainBERT-5M-Ablation-v1-private``
under prefix ``stage2_main`` or ``stage2_5_lr_cross``
(NEVER touches ``luyanaa/NeoBrainBERT-29M-v0-1-private`` or any public repo).

Run under low priority on the remote host:
  nice -n 19 ionice -c 3 python3 scripts/ablation_5m/backup_stage2_private.py --stage stage2_main

Sanitization guarantees (originals on server remain untouched):
  - Clears ``identity_registry`` inside every ``dataset_manifest.json``.
  - Strips ``subjects`` and ``window_ids`` inside every ``validation_panel.json``.
  - Omits ``exposure_state.npz`` from the cloud copy.
  - Replaces ``/root/`` with ``<HOST_ROOT>/`` inside all JSON/YAML/text/log files
    and asserts 0 remaining ``/root/`` leaks.
  - Copies all ``.safetensors`` verbatim and writes per-bundle & root ``SHA256SUMS``.
  - Verifies repo visibility==1 (private) AND anonymous HTTP GET 401/403/404 both
    BEFORE and AFTER upload.
  - Verifies remote tree completeness, file sizes, and SHA256 digests, then runs an
    independent empty-cache download + CPU ``strict=True`` load + ``forward_max_abs == 0.0``
    parity check on a complete FINAL L1 bundle.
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
from typing import Dict, List, Tuple

import requests
import torch
import yaml
from modelscope.hub.api import HubApi
from safetensors.torch import load_file

REPO_ID = "luyanaa/NeoBrainBERT-5M-Ablation-v1-private"
FORBIDDEN_REPO = "luyanaa/NeoBrainBERT-29M-v0-1-private"
EXPECTED_OWNER = "luyanaa"

CODE_ROOT = Path("/root/NeoBERT_ablation_5m")
LOGS_BASE = Path("/root/autodl-tmp/NeoBERT_logs/ablation_5m_v1")
ARCHIVE_BASE = Path("/root/autodl-tmp/NeoBERT_archive/ablation_5m_v1")

STAGE_PRESETS: Dict[str, Dict[str, object]] = {
    "stage2_main": {
        "prefix": "stage2_main",
        "expected_runs": 15,
        "min_bundles_per_run": 6,
        "readback_rel_bundle": "seed_42/a0_ts/CN5_A0_TS_S42_FINAL",
        "top_meta": ("locked_lrs.json", "summary.json", "runner.log"),
        "min_free_gib": 15.0,
    },
    "stage2_5_lr_cross": {
        "prefix": "stage2_5_lr_cross",
        "expected_runs": 6,
        "min_bundles_per_run": 6,
        "readback_rel_bundle": "seed_42/a0_ts/CN5_A0_TS_S42_FINAL",
        "top_meta": ("cross_lrs.json", "summary.json", "stage2_5_2x2x3_summary.json", "STAGE2_5_2X2X3_SUMMARY.md", "runner.log"),
        "min_free_gib": 10.0,
    },
}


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
    rows: List[str] = []
    total_bytes = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or (p.name == "SHA256SUMS" and p.parent == root):
            continue
        rel = p.relative_to(root).as_posix()
        total_bytes += p.stat().st_size
        rows.append(f"{_sha256(p)}  {rel}")
    out = root / "SHA256SUMS"
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows), total_bytes, _sha256(out)


def _copy_sanitized_file(src: Path, dst: Path, *, json_mode: str = "generic") -> None:
    if src.suffix == ".json":
        obj = _sanitize_json_obj(json.loads(src.read_text(encoding="utf-8")), mode=json_mode)
        dst.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elif src.suffix in (".yaml", ".yml", ".txt", ".log", ".md"):
        dst.write_text(_sanitize_text(src.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
    else:
        shutil.copy2(src, dst)


def _stage_sanitized_copy(
    *,
    logs_root: Path,
    arch_root: Path,
    stage_root: Path,
    top_meta: Tuple[str, ...],
    expected_runs: int,
    min_bundles_per_run: int,
    min_free_gib: float,
) -> Dict[str, object]:
    free_gib = shutil.disk_usage(arch_root.parent).free / float(1 << 30)
    if free_gib < min_free_gib:
        raise RuntimeError(f"Insufficient free disk space: {free_gib:.2f} GiB < {min_free_gib:.2f} GiB")

    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    copied_top = []
    for fname in top_meta:
        src = logs_root / fname
        if not src.is_file():
            src = arch_root / fname
        if src.is_file():
            _copy_sanitized_file(src, stage_root / fname)
            copied_top.append(fname)

    n_runs = 0
    n_bundles = 0
    n_safetensors = 0
    missing_final = []
    missing_step0 = []
    sanitized_fields = {
        "dataset_manifest_identity_cleared": 0,
        "validation_panel_stripped": 0,
        "exposure_npz_omitted": 0,
    }

    for run_res in sorted(logs_root.glob("seed_*/*/run_result.json")):
        res_obj = json.loads(run_res.read_text(encoding="utf-8"))
        if res_obj.get("status") != "ok":
            raise RuntimeError(f"ABORT: run not ok in {run_res}: status={res_obj.get('status')}")
        run_log_dir = run_res.parent
        rel_run = run_log_dir.relative_to(logs_root)
        dst_run = stage_root / rel_run
        dst_run.mkdir(parents=True, exist_ok=True)
        n_runs += 1

        for meta in ("run_result.json", "fixed_jepa_val.json", "train.log"):
            s = run_log_dir / meta
            if s.is_file():
                _copy_sanitized_file(s, dst_run / meta)

        arch_run_dir = arch_root / rel_run
        if not arch_run_dir.is_dir():
            raise RuntimeError(f"Missing archive run dir: {arch_run_dir}")
        bdirs = sorted(p for p in arch_run_dir.iterdir() if p.is_dir())
        if len(bdirs) < min_bundles_per_run:
            raise RuntimeError(f"{rel_run}: expected >= {min_bundles_per_run} bundles, got {len(bdirs)}")
        bnames = {p.name for p in bdirs}
        if not any(b.endswith("_FINAL") for b in bnames):
            missing_final.append(rel_run.as_posix())
        if not any(b.endswith("_000000M") for b in bnames):
            missing_step0.append(rel_run.as_posix())

        for bdir in bdirs:
            bdst = dst_run / bdir.name
            bdst.mkdir(parents=True, exist_ok=True)
            n_bundles += 1
            bundle_st = 0
            for item in sorted(bdir.iterdir()):
                if not item.is_file():
                    continue
                if item.name == "exposure_state.npz":
                    sanitized_fields["exposure_npz_omitted"] += 1
                    continue
                if item.name == "SHA256SUMS":
                    continue
                if item.suffix == ".safetensors":
                    shutil.copy2(item, bdst / item.name)
                    n_safetensors += 1
                    bundle_st += 1
                elif item.name == "dataset_manifest.json":
                    _copy_sanitized_file(item, bdst / item.name, json_mode="dataset_manifest")
                    sanitized_fields["dataset_manifest_identity_cleared"] += 1
                elif item.name == "validation_panel.json":
                    _copy_sanitized_file(item, bdst / item.name, json_mode="validation_panel")
                    sanitized_fields["validation_panel_stripped"] += 1
                else:
                    _copy_sanitized_file(item, bdst / item.name)
            if bundle_st != 3:
                raise RuntimeError(f"{rel_run}/{bdir.name}: expected 3 safetensors, got {bundle_st}")
            b_rows = [f"{_sha256(p)}  {p.name}" for p in sorted(bdst.iterdir()) if p.is_file() and p.name != "SHA256SUMS"]
            (bdst / "SHA256SUMS").write_text("\n".join(b_rows) + "\n", encoding="utf-8")

    assert not missing_final, f"Missing _FINAL bundles: {missing_final}"
    assert not missing_step0, f"Missing _000000M bundles: {missing_step0}"
    assert n_runs == expected_runs, f"Expected {expected_runs} runs, got {n_runs}"
    assert n_safetensors == 3 * n_bundles, f"Safetensors mismatch: {n_safetensors} vs 3*{n_bundles}"

    root_leaks = 0
    for p in stage_root.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".yaml", ".yml", ".txt", ".log", ".md"):
            if "/root/" in p.read_text(encoding="utf-8", errors="replace"):
                root_leaks += 1
    assert root_leaks == 0, f"Found {root_leaks} files with unsanitized /root/ paths!"

    n_files, total_bytes, root_sha = _write_sha256sums(stage_root)
    return {
        "n_runs": n_runs,
        "n_bundles": n_bundles,
        "n_safetensors": n_safetensors,
        "top_meta_copied": copied_top,
        "n_staged_files_excl_root_manifest": n_files,
        "total_bytes_excl_root_manifest": total_bytes,
        "root_sha256sums_digest": root_sha,
        "sanitization": sanitized_fields,
        "root_path_leaks": root_leaks,
        "free_gib_before_stage": round(free_gib, 2),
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


def _verify_readback_and_strict_load(
    api: HubApi,
    *,
    prefix: str,
    arch_root: Path,
    readback_root: Path,
    readback_rel_bundle: str,
    rev: str,
    staged_manifest: Dict[str, Tuple[str, int]],
) -> Dict[str, object]:
    if readback_root.exists():
        shutil.rmtree(readback_root)
    cache_dir = readback_root / "empty_cache"
    dl_dir = readback_root / "bundle"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dl_dir.mkdir(parents=True, exist_ok=True)

    remote_prefix = f"{prefix}/{readback_rel_bundle}"
    expected_bundle = {
        k[len(readback_rel_bundle) + 1:]: v
        for k, v in staged_manifest.items()
        if k.startswith(readback_rel_bundle + "/")
    }
    assert expected_bundle, f"No staged entries found for {readback_rel_bundle}"

    from modelscope.hub.file_download import model_file_download

    mismatches = []
    verified_files = 0
    for fname, (exp_sha, exp_bytes) in sorted(expected_bundle.items()):
        local_p = Path(
            model_file_download(
                model_id=REPO_ID,
                file_path=f"{remote_prefix}/{fname}",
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

    if str(CODE_ROOT) not in sys.path:
        sys.path.insert(0, str(CODE_ROOT))
    from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
    from neobert.eeg.pilot_model import build_pilot_trunk

    orig_dir = arch_root / readback_rel_bundle
    raw_cfg = yaml.safe_load((dl_dir / "model_config.yaml").read_text(encoding="utf-8"))
    if str(raw_cfg.get("model_type", "neobert")).lower() == "neobert_pilot":
        _, cfg = build_pilot_trunk(raw_cfg)
        _build_fn = lambda: build_pilot_trunk(raw_cfg)[0]
    else:
        raw_cfg = dict(raw_cfg)
        raw_cfg.pop("model_type", None)
        for k in ("layer_types", "stem_conv_kernels", "temporal_dilations", "temporal_shifts", "coord_scale"):
            if k in raw_cfg and raw_cfg[k] is not None:
                raw_cfg[k] = tuple(raw_cfg[k])
        cfg = EEGModelConfig(**raw_cfg)
        _build_fn = lambda: EEGNeoBERT(cfg)

    torch.manual_seed(20270101)
    x = torch.randn(2, 4, 8, cfg.patch_len, dtype=torch.float32)
    c = torch.randn(2, 4, 8, 4, dtype=torch.float32)
    v = torch.ones(2, 4, 8, dtype=torch.bool)

    parity = {}
    for comp in ("student", "teacher_ema"):
        m_rb = _build_fn()
        m_rb.load_state_dict(_strip_prefix(load_file(str(dl_dir / f"{comp}.safetensors"))), strict=True)
        m_rb.eval()
        m_og = _build_fn()
        m_og.load_state_dict(_strip_prefix(load_file(str(orig_dir / f"{comp}.safetensors"))), strict=True)
        m_og.eval()
        with torch.inference_mode():
            o_rb = m_rb(x, c, mask=None, valid=v, grid=(4, 8))[-1]
            o_og = m_og(x, c, mask=None, valid=v, grid=(4, 8))[-1]
        max_abs = float((o_rb - o_og).abs().max().item())
        assert max_abs == 0.0, f"{comp} forward parity mismatch: {max_abs}"
        parity[comp] = {"strict_load": True, "forward_max_abs": max_abs}

    pred_rb = load_file(str(dl_dir / "predictor.safetensors"))
    pred_og = load_file(str(orig_dir / "predictor.safetensors"))
    assert set(pred_rb.keys()) == set(pred_og.keys()), "Predictor key mismatch"
    pred_max_abs = max(float((pred_rb[k].float() - pred_og[k].float()).abs().max().item()) for k in pred_rb)
    assert pred_max_abs == 0.0, f"Predictor tensor mismatch: {pred_max_abs}"
    parity["predictor"] = {
        "keys": len(pred_rb),
        "tensor_max_abs": pred_max_abs,
        "sha256_match": _sha256(dl_dir / "predictor.safetensors") == _sha256(orig_dir / "predictor.safetensors"),
    }

    return {
        "bundle": readback_rel_bundle,
        "revision": rev,
        "files_verified": verified_files,
        "mismatches": 0,
        "parity": parity,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=sorted(STAGE_PRESETS), required=True)
    parser.add_argument("--expected-runs", type=int, default=0, help="Override preset expected run count (e.g. 2 for paused Seed-42 Stage 2.5).")
    parser.add_argument("--stage-only", action="store_true", help="Sanitize & stage locally without uploading.")
    parser.add_argument("--cleanup-stage", action="store_true", help="Remove temporary stage/readback dirs after verified upload.")
    parser.add_argument("--max-workers", type=int, default=2)
    args = parser.parse_args()

    assert REPO_ID != FORBIDDEN_REPO
    preset = STAGE_PRESETS[args.stage]
    prefix = str(preset["prefix"])
    logs_root = LOGS_BASE / prefix
    arch_root = ARCHIVE_BASE / prefix
    stage_root = ARCHIVE_BASE / f"{prefix}_upload_stage"
    readback_root = ARCHIVE_BASE / f"{prefix}_readback_verify"
    proof_path = ARCHIVE_BASE / f"{prefix}_backup_proof.json"

    t0 = datetime.datetime.now(datetime.timezone.utc)
    print(f"[backup:{prefix}] staging sanitized copy from {logs_root} + {arch_root}...", flush=True)
    expected_runs = int(args.expected_runs) if int(args.expected_runs) > 0 else int(preset["expected_runs"])
    stage_info = _stage_sanitized_copy(
        logs_root=logs_root,
        arch_root=arch_root,
        stage_root=stage_root,
        top_meta=tuple(preset["top_meta"]),
        expected_runs=expected_runs,
        min_bundles_per_run=int(preset["min_bundles_per_run"]),
        min_free_gib=float(preset["min_free_gib"]),
    )
    print(
        f"[backup:{prefix}] staged {stage_info['n_runs']} runs / {stage_info['n_bundles']} bundles / "
        f"{stage_info['n_safetensors']} safetensors / {stage_info['n_staged_files_excl_root_manifest']} files / "
        f"{stage_info['total_bytes_excl_root_manifest']} bytes, root_sha={str(stage_info['root_sha256sums_digest'])[:16]}...",
        flush=True,
    )
    if args.stage_only:
        return 0

    api = HubApi()
    me = api.whoami()
    username = getattr(me, "username", str(me))
    assert username == EXPECTED_OWNER, f"Unexpected owner: {username}"

    privacy_before = _check_privacy(api)
    print(f"[backup:{prefix}] privacy gate BEFORE upload PASSED: {privacy_before}", flush=True)
    if hasattr(api, "uploader") and hasattr(api.uploader, "_create_repo_fn"):
        api.uploader._create_repo_fn = None

    print(f"[backup:{prefix}] uploading {stage_root} -> {REPO_ID}:{prefix} (max_workers={args.max_workers}, use_cache=False)...", flush=True)
    api.upload_folder(
        repo_id=REPO_ID,
        folder_path=str(stage_root),
        path_in_repo=prefix,
        commit_message=f"Archive {prefix} ({stage_info['n_runs']} runs, {stage_info['n_bundles']} bundles, {stage_info['n_safetensors']} safetensors, sanitized)",
        repo_type="model",
        disable_tqdm=True,
        use_cache=False,
        sync_remote_repo=False,
        max_workers=args.max_workers,
    )

    rev = _get_master_rev(api)
    privacy_after = _check_privacy(api)
    print(f"[backup:{prefix}] upload done at rev={rev}; privacy AFTER={privacy_after}", flush=True)

    staged_manifest: Dict[str, Tuple[str, int]] = {}
    for line in (stage_root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sha, rel = line.split("  ", 1)
        staged_manifest[rel] = (sha, (stage_root / rel).stat().st_size)
    staged_manifest["SHA256SUMS"] = (_sha256(stage_root / "SHA256SUMS"), (stage_root / "SHA256SUMS").stat().st_size)

    remote_files = {
        x.path: x
        for x in api.list_repo_files(REPO_ID, "model", revision=rev, recursive=True)
        if x.type not in ("tree", "dir", "directory") and x.path.startswith(prefix + "/")
    }
    expected_paths = {f"{prefix}/{k}" for k in staged_manifest}
    missing = sorted(expected_paths - set(remote_files))
    extra = sorted(set(remote_files) - expected_paths)
    assert not missing and not extra, f"Remote tree mismatch: missing={missing[:5]} extra={extra[:5]}"
    digest_mismatches = 0
    for rel, (exp_sha, exp_bytes) in staged_manifest.items():
        rf = remote_files[f"{prefix}/{rel}"]
        assert rf.size == exp_bytes, f"Size mismatch {rel}: {rf.size} vs {exp_bytes}"
        if getattr(rf, "sha256", None) and rf.sha256.lower() != exp_sha.lower():
            digest_mismatches += 1
    assert digest_mismatches == 0, f"Remote digest mismatches: {digest_mismatches}"
    print(f"[backup:{prefix}] remote tree verified: {len(remote_files)}/{len(expected_paths)} files, 0 size/digest mismatches", flush=True)

    print(f"[backup:{prefix}] running independent empty-cache readback + CPU strict load...", flush=True)
    readback_info = _verify_readback_and_strict_load(
        api,
        prefix=prefix,
        arch_root=arch_root,
        readback_root=readback_root,
        readback_rel_bundle=str(preset["readback_rel_bundle"]),
        rev=rev,
        staged_manifest=staged_manifest,
    )
    print(f"[backup:{prefix}] readback VERIFIED: {readback_info}", flush=True)

    proof = {
        "schema": f"neobrainbert-5m-{prefix}-backup-proof/1",
        "repo_id": REPO_ID,
        "prefix": prefix,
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
    proof_path.write_text(json.dumps(proof, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[backup:{prefix}] PROOF SAVED to {proof_path}", flush=True)

    if args.cleanup_stage:
        shutil.rmtree(stage_root, ignore_errors=True)
        shutil.rmtree(readback_root, ignore_errors=True)
        print(f"[backup:{prefix}] cleaned temp stage/readback dirs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

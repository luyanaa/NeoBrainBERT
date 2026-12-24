#!/usr/bin/env python3
"""L2 durable full checkpoint archiver + ModelScope uploader.

Creates a self-contained, WAL-safe, relocatable recovery bundle containing:
- Resolved immutable checkpoint directory (never just the latest_checkpoint symlink)
- Consistent SQLite backup of cache_state.db via sqlite3.Connection.backup()
- Dereferenced pinned snapshot directory (cache/snapshots/<pin_id>/)
- Referenced shard payloads and manifests (snapshot + frozen validation panel)
- producer_status.json / producer_state.json, catalog_ledger.jsonl, stream_ledger.jsonl
- Training/stream/accelerate configs, launch command, git commit, RELOCATE_README.md, SHA256SUMS

ModelScope token is read ONLY from env MODELSCOPE_API_TOKEN or MS_TOKEN.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from neobert.eeg.checkpoint import validate as validate_checkpoint  # noqa: E402
from neobert.eeg.shards import _read_table  # noqa: E402


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", _REPO_ROOT, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip() or "unknown"
    except Exception:
        return "unknown"


def _copy_deref_tree(src: Path, dst: Path) -> int:
    """Copy a directory tree dereferencing symlinks and breaking hardlinks."""
    count = 0
    for item in sorted(src.rglob("*")):
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, target)
            count += 1
    return count


def _backup_sqlite(src_db: Path, dst_db: Path) -> None:
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True, timeout=30.0)
    dst_conn = sqlite3.connect(str(dst_db))
    try:
        src_conn.backup(dst_conn)
        check = dst_conn.execute("PRAGMA integrity_check").fetchone()
        if not check or str(check[0]).lower() != "ok":
            raise RuntimeError(f"SQLite backup integrity_check failed: {check}")
    finally:
        dst_conn.close()
        src_conn.close()


def _shard_relpaths_from_view(view_dir: Path) -> Tuple[Set[str], Set[str]]:
    meta_file = view_dir / "build_meta.json"
    if not meta_file.is_file():
        return set(), set()
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    index_name = str(meta.get("shard_index_file") or "shard_index.parquet")
    index_path = view_dir / index_name
    if not index_path.is_file():
        return set(), set()
    fmt = "parquet" if index_name.endswith(".parquet") else "jsonl"
    shards: Set[str] = set()
    manifests: Set[str] = set()
    for row in _read_table(index_path, fmt):
        if row.get("shard_relpath"):
            shards.add(str(row["shard_relpath"]))
        if row.get("manifest_relpath"):
            manifests.add(str(row["manifest_relpath"]))
    return shards, manifests


def _collect_validation_relpaths(db_path: Path) -> Tuple[Set[str], Set[str]]:
    shards: Set[str] = set()
    manifests: Set[str] = set()
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
    try:
        rows = conn.execute(
            "SELECT shard_relpath, manifest_relpath FROM shards WHERE split='val'"
        ).fetchall()
        for rel, man in rows:
            if rel:
                shards.add(str(rel))
            if man:
                manifests.add(str(man))
    finally:
        conn.close()
    return shards, manifests


def _write_sha256sums(root: Path) -> Dict[str, str]:
    sums: Dict[str, str] = {}
    lines: List[str] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        rel = path.relative_to(root).as_posix()
        digest = _sha256_file(path)
        sums[rel] = digest
        lines.append(f"{digest}  {rel}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums


def verify_archive(archive_dir: Path) -> Dict[str, Any]:
    archive_dir = Path(archive_dir)
    manifest_path = archive_dir / "archive_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing archive_manifest.json in {archive_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    sums_path = archive_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise ValueError(f"missing SHA256SUMS in {archive_dir}")
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, _, rel = line.partition("  ")
        file_path = archive_dir / rel
        if not file_path.is_file():
            raise ValueError(f"missing archived file: {rel}")
        if _sha256_file(file_path) != expected:
            raise ValueError(f"SHA-256 mismatch: {rel}")
        checked += 1

    validate_checkpoint(archive_dir / "checkpoint")

    db_path = archive_dir / "cache" / "cache_state.db"
    if not db_path.is_file():
        raise ValueError("missing archived cache/cache_state.db")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        check = conn.execute("PRAGMA integrity_check").fetchone()
        if not check or str(check[0]).lower() != "ok":
            raise ValueError(f"archived SQLite integrity failed: {check}")
        pin_id = manifest.get("snapshot_pin_id")
        if pin_id:
            row = conn.execute(
                "SELECT generation, checkpoint_step FROM snapshot_pins WHERE pin_id=?",
                (str(pin_id),),
            ).fetchone()
            if not row:
                raise ValueError(f"snapshot_pin {pin_id!r} missing from archived SQLite")
    finally:
        conn.close()

    pin_id = manifest.get("snapshot_pin_id")
    if pin_id:
        snap_dir = archive_dir / "cache" / "snapshots" / str(pin_id)
        if not (snap_dir / "build_meta.json").is_file():
            raise ValueError(f"missing archived snapshot metadata: {snap_dir}")

    for rel in manifest.get("store_files", []):
        if not (archive_dir / "cache" / "store" / rel).is_file():
            raise ValueError(f"missing archived store file: {rel}")

    return {"ok": True, "files_verified": checked, "pin_id": pin_id, "step": manifest.get("step")}


def build_archive(
    *,
    output_dir: Path,
    cache_dir: Path,
    archive_parent: Path,
    label: str,
    checkpoint_dir: Optional[Path] = None,
    configs: Optional[List[Path]] = None,
    launch_cmd: Optional[str] = None,
) -> Path:
    output_dir = Path(output_dir).resolve()
    cache_dir = Path(cache_dir).resolve()
    archive_parent = Path(archive_parent).resolve()
    archive_parent.mkdir(parents=True, exist_ok=True)

    if checkpoint_dir is None:
        pointer = output_dir / "latest_checkpoint"
        if not pointer.exists():
            raise FileNotFoundError(f"missing latest_checkpoint: {pointer}")
        ckpt = pointer.resolve(strict=True)
    else:
        ckpt = Path(checkpoint_dir).resolve(strict=True)
    validate_checkpoint(ckpt)

    state = json.loads((ckpt / "trainer_state.json").read_text(encoding="utf-8"))
    stream_state = state.get("stream_state") or {}
    pin_id = stream_state.get("snapshot_pin_id")
    final_dir = archive_parent / label
    if final_dir.exists():
        raise FileExistsError(f"archive destination already exists: {final_dir}")
    stage = Path(tempfile.mkdtemp(dir=archive_parent, prefix=f".tmp-{label}-"))
    try:
        ckpt_dst = stage / "checkpoint"
        ckpt_dst.mkdir(parents=True, exist_ok=True)
        _copy_deref_tree(ckpt, ckpt_dst)

        cache_dst = stage / "cache"
        cache_dst.mkdir(parents=True, exist_ok=True)
        src_db = cache_dir / "cache_state.db"
        if not src_db.is_file():
            raise FileNotFoundError(f"missing cache DB: {src_db}")
        dst_db = cache_dst / "cache_state.db"
        _backup_sqlite(src_db, dst_db)

        store_rels: Set[str] = set()
        if pin_id:
            snap_src = cache_dir / "snapshots" / str(pin_id)
            if not snap_src.is_dir():
                raise FileNotFoundError(f"pinned snapshot directory missing: {snap_src}")
            snap_dst = cache_dst / "snapshots" / str(pin_id)
            snap_dst.mkdir(parents=True, exist_ok=True)
            _copy_deref_tree(snap_src, snap_dst)
            s_rels, m_rels = _shard_relpaths_from_view(snap_src)
            store_rels |= s_rels | m_rels

        vs_rels, vm_rels = _collect_validation_relpaths(dst_db)
        store_rels |= vs_rels | vm_rels

        store_src = cache_dir / "store"
        store_dst = cache_dst / "store"
        copied_store: List[str] = []
        for rel in sorted(store_rels):
            src_file = store_src / rel
            if not src_file.is_file():
                raise FileNotFoundError(f"referenced store file missing: {src_file}")
            dst_file = store_dst / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_file, dst_file)
            copied_store.append(rel)

        for name in ("producer_status.json", "producer_state.json", "catalog_ledger.jsonl", "growing_quarantine.jsonl"):
            p = cache_dir / name
            if p.is_file():
                shutil.copyfile(p, cache_dst / name)

        for name in ("stream_ledger.jsonl", "milestone_state.json", "paused_for_data.json"):
            p = output_dir / name
            if p.is_file():
                shutil.copyfile(p, stage / name)

        cfg_dst = stage / "configs"
        cfg_dst.mkdir(parents=True, exist_ok=True)
        for cfg_path in configs or []:
            p = Path(cfg_path)
            if p.is_file():
                shutil.copyfile(p, cfg_dst / p.name)

        (stage / "launch_cmd.txt").write_text((launch_cmd or "") + "\n", encoding="utf-8")
        (stage / "git_commit.txt").write_text(_git_commit() + "\n", encoding="utf-8")
        (stage / "RELOCATE_README.md").write_text(
            "# L2 Recovery Relocation Notes\n\n"
            f"- Original cache_dir: `{cache_dir}`\n"
            f"- Original checkpoint_dir: `{ckpt}`\n"
            f"- Pinned snapshot: `{pin_id}`\n\n"
            "When restoring to a different root path:\n"
            "1. Copy `cache/` to the new `cache_dir` and update `snapshot_pins.snapshot_dir` "
            "in `cache_state.db` so it points to `<new_cache_dir>/snapshots/<pin_id>`.\n"
            "2. Copy `checkpoint/` to `<new_output_dir>/checkpoints/<orig_name>` and create "
            "symlink `<new_output_dir>/latest_checkpoint -> checkpoints/<orig_name>`.\n"
            "3. Copy `stream_ledger.jsonl` and `milestone_state.json` to `<new_output_dir>/`.\n"
            "4. Run with matching `world_size`, `gradient_accumulation_steps`, and `--set trainer.resume=true`.\n",
            encoding="utf-8",
        )
        manifest = {
            "label": label,
            "checkpoint_name": ckpt.name,
            "step": int(state.get("step", 0)),
            "contract": state.get("contract"),
            "config_fingerprint": state.get("config_fingerprint"),
            "snapshot_pin_id": pin_id,
            "snapshot_generation": stream_state.get("snapshot_generation"),
            "snapshot_sha256": stream_state.get("snapshot_sha256"),
            "original_cache_dir": str(cache_dir),
            "original_output_dir": str(output_dir),
            "store_files": copied_store,
            "git_commit": _git_commit(),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (stage / "archive_manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8"
        )
        _write_sha256sums(stage)
        os.rename(stage, final_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    return final_dir


def upload_archive_modelscope(
    archive_dir: Path,
    *,
    repo_id: str,
    path_in_repo: str,
    commit_message: Optional[str] = None,
) -> Dict[str, Any]:
    """Upload an L2 archive to a ModelScope model repo with a manifest-last marker."""
    token = (
        os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
        or os.environ.get("MS_TOKEN", "").strip()
    )
    if not token:
        raise RuntimeError("MODELSCOPE_API_TOKEN or MS_TOKEN env var is required")
    from modelscope.hub.api import HubApi

    archive_dir = Path(archive_dir).resolve()
    remote_prefix = path_in_repo.strip("/")
    msg = commit_message or f"L2 archive {archive_dir.name}"
    api = HubApi()
    api.login(token)

    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(archive_dir),
        path_in_repo=remote_prefix,
        repo_type="model",
        commit_message=msg,
        ignore_patterns=["ARCHIVE_COMMITTED.json", "*.tmp"],
    )
    marker = {
        "archive": archive_dir.name,
        "sha256sums_sha256": _sha256_file(archive_dir / "SHA256SUMS"),
        "committed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
        json.dump(marker, tmp, sort_keys=True, indent=2)
        marker_path = Path(tmp.name)
    try:
        api.upload_file(
            repo_id=repo_id,
            path_or_fileobj=str(marker_path),
            path_in_repo=f"{remote_prefix}/ARCHIVE_COMMITTED.json" if remote_prefix else "ARCHIVE_COMMITTED.json",
            repo_type="model",
            commit_message=f"{msg} (commit marker)",
        )
    finally:
        marker_path.unlink(missing_ok=True)
    return {"repo_id": repo_id, "path_in_repo": remote_prefix, **marker}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, action="append", default=[])
    parser.add_argument("--launch-cmd", default="")
    parser.add_argument("--verify-restore", action="store_true")
    parser.add_argument("--upload-modelscope", action="store_true")
    parser.add_argument("--repo-id", default="luyanaa/NeoBrainBERT")
    parser.add_argument("--path-in-repo", default="")
    args = parser.parse_args(argv)

    bundle = build_archive(
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        archive_parent=args.archive_dir,
        label=args.label,
        checkpoint_dir=args.checkpoint_dir,
        configs=args.config,
        launch_cmd=args.launch_cmd,
    )
    print(f"[l2] archived to {bundle}", flush=True)
    if args.verify_restore:
        report = verify_archive(bundle)
        print(f"[l2] verify ok: {json.dumps(report)}", flush=True)
    if args.upload_modelscope:
        remote_path = args.path_in_repo or f"l2/{args.label}"
        report = upload_archive_modelscope(
            bundle,
            repo_id=args.repo_id,
            path_in_repo=remote_path,
        )
        print(f"[l2] uploaded: {json.dumps(report)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

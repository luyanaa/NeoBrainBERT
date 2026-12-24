#!/usr/bin/env python3
"""L2 durable full checkpoint archiver + ModelScope uploader.

Creates a self-contained, WAL-safe, relocatable recovery bundle containing:
- Resolved immutable checkpoint directory (never just the latest_checkpoint symlink)
- Consistent SQLite backup of cache_state.db via sqlite3.Connection.backup()
- Snapshot metadata only (cache/snapshots/<pin_id>/); restored members hardlink the store
- Single-copy shard payloads and manifests (snapshot + frozen validation + bounded future generations)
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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from neobert.eeg.cache import ShardCache, ViewLease  # noqa: E402
from neobert.eeg.checkpoint import validate as validate_checkpoint  # noqa: E402
from neobert.eeg.shards import SPLIT_TO_ID, _read_table  # noqa: E402

# v2: heavy payloads live exactly once in cache/store; snapshot metadata is
# packed verbatim and its shard members are listed in the manifest and
# materialized from canonical store by restore_archive().  v1 packed snapshot
# and store copies separately and is no longer accepted.
ARCHIVE_FORMAT_VERSION = 2


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def _copy_file_sha256(src: Path, dst: Path, expected: Optional[str] = None) -> str:
    """Copy one file, hashing the bytes in the same pass.

    Never copies a second time just to compute SHA-256SUMS; callers reuse the
    returned digest.  A mismatch removes the destination and fails loudly.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with Path(src).open("rb") as fin, dst.open("wb") as fout:
        for chunk in iter(lambda: fin.read(1 << 20), b""):
            digest.update(chunk)
            fout.write(chunk)
    actual = digest.hexdigest()
    if expected is not None and actual != expected:
        dst.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch copying {src}: expected {expected}, got {actual}")
    return actual


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", _REPO_ROOT, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip() or "unknown"
    except Exception:
        return "unknown"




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


def _open_ro(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30.0)
    conn.execute("PRAGMA busy_timeout=10000")
    return conn




def _load_validation_panel(db_path: Path) -> Dict[str, Any]:
    """Load and close the frozen validation panel membership.

    ``split`` is an INTEGER in the real cache schema (val = 1); the previous
    TEXT comparison silently skipped every validation shard on real caches.
    The frozen panel is authoritative and must be complete and resident.
    """
    conn = _open_ro(db_path)
    try:
        row = conn.execute(
            "SELECT value FROM cache_meta WHERE key='validation_panel'"
        ).fetchone()
        panel = json.loads(row[0]) if row and row[0] else None
        val_row = conn.execute(
            "SELECT shards_json, subjects_json FROM metadata WHERE generation=-1"
        ).fetchone()
        val_meta_rels = (
            set(str(r) for r in json.loads(val_row[0]))
            if val_row is not None and val_row[0]
            else set()
        )
        val_rows: Dict[str, Dict[str, Any]] = {}
        for rel, mrel, ph, mh, state in conn.execute(
            "SELECT shard_relpath, manifest_relpath, payload_sha256, manifest_sha256, state "
            "FROM shards WHERE split=?",
            (SPLIT_TO_ID["val"],),
        ):
            val_rows[str(rel)] = {
                "manifest_relpath": str(mrel),
                "payload_sha256": str(ph),
                "manifest_sha256": str(mh),
                "state": str(state),
            }
    finally:
        conn.close()

    if panel is None:
        raise ValueError("frozen validation panel missing from cache")
    if panel is not None:
        if not isinstance(panel, dict) or not isinstance(panel.get("shard_hashes"), dict):
            raise ValueError("malformed frozen validation panel in cache")
        if not all(key in panel for key in ("campaign", "dataset_ids", "subjects", "window_ids")):
            raise ValueError("malformed frozen validation panel identity")
        if not panel["shard_hashes"] or not panel["window_ids"]:
            raise ValueError("empty frozen validation panel")
        digest = panel.get("validation_panel_sha256")
        if not digest or digest != ShardCache.panel_digest(panel):
            raise ValueError("frozen validation panel SHA-256 mismatch")
        panel_rels = set(str(rel) for rel in panel["shard_hashes"])
        if val_row is None or val_meta_rels != panel_rels:
            raise ValueError("frozen validation panel membership differs from validation metadata")
        if sorted(json.loads(val_row[1])) != panel["subjects"]:
            raise ValueError("frozen validation panel subjects differ from validation metadata")
        members: Dict[str, Tuple[str, str, str]] = {}
        for rel in sorted(panel_rels):
            entry = val_rows.get(rel)
            if entry is None:
                raise ValueError(f"frozen validation panel shard missing from cache: {rel}")
            if entry["state"] != "resident":
                raise ValueError(f"frozen validation panel shard is not resident: {rel}")
            hashes = panel["shard_hashes"][rel]
            if not isinstance(hashes, (list, tuple)) or len(hashes) != 2:
                raise ValueError(f"malformed validation panel hash entry for {rel}")
            ph, mh = str(hashes[0]), str(hashes[1])
            if ph != entry["payload_sha256"] or mh != entry["manifest_sha256"]:
                raise ValueError(f"frozen validation panel hash mismatch for {rel}")
            members[rel] = (ph, entry["manifest_relpath"], mh)
        return {
            "panel": panel,
            "digest": digest,
            "payload_rels": panel_rels,
            "members": members,
        }





def _validate_snapshot(
    snap_dir: Path,
    *,
    pin_row: Optional[Dict[str, Any]],
    stream_state: Dict[str, Any],
    panel_digest: Optional[str],
) -> Dict[str, Any]:
    if not snap_dir.is_dir():
        raise FileNotFoundError(f"pinned snapshot directory missing: {snap_dir}")
    meta_file = snap_dir / "build_meta.json"
    if not meta_file.is_file():
        raise FileNotFoundError(f"snapshot metadata missing: {meta_file}")
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"malformed snapshot build_meta: {meta_file}")
    for key in ("generation", "shard_index_file", "recordings_file", "splits_file"):
        if key not in meta:
            raise ValueError(f"snapshot build_meta missing {key!r}")
    generation = int(meta["generation"])
    pin_id = stream_state.get("snapshot_pin_id")
    if pin_row is not None and int(pin_row["generation"]) != generation:
        raise ValueError("snapshot pin generation differs from build_meta")
    if stream_state.get("snapshot_generation") is not None and int(
        stream_state["snapshot_generation"]
    ) != generation:
        raise ValueError("checkpoint snapshot_generation differs from snapshot build_meta")
    if pin_id and str(pin_id) != "checkpoint" and stream_state.get("snapshot_sha256"):
        if _canonical_json_sha256(meta) != str(stream_state["snapshot_sha256"]):
            raise ValueError("snapshot build_meta SHA-256 mismatch with checkpoint state")
    if panel_digest is not None:
        if meta.get("validation_panel_sha256") != panel_digest:
            raise ValueError("snapshot validation_panel_sha256 differs from frozen panel")
    elif meta.get("validation_panel_sha256"):
        raise ValueError("snapshot requires a frozen validation panel missing from cache")
    for key in ("shard_index", "recordings", "splits"):
        fname = str(meta.get(key + "_file"))
        _safe_relpath(fname)
        path = snap_dir / fname
        if not path.is_file():
            raise FileNotFoundError(f"snapshot {key} file missing: {path}")
        expected = meta.get(key + "_sha256")
        if not expected:
            raise ValueError(f"snapshot build_meta missing {key}_sha256")
        if _sha256_file(path) != str(expected):
            raise ValueError(f"snapshot {key} SHA-256 mismatch: {path}")

    index_name = str(meta["shard_index_file"])
    fmt = "parquet" if index_name.endswith(".parquet") else "jsonl"
    rows = _read_table(snap_dir / index_name, fmt)
    members: Dict[str, str] = {}
    for row in rows:
        for rel_key, hash_key in (
            ("shard_relpath", "payload_sha256"),
            ("manifest_relpath", "manifest_sha256"),
        ):
            if rel_key not in row or hash_key not in row:
                raise ValueError(f"snapshot shard_index row missing {rel_key}/{hash_key}")
            rel = str(row[rel_key])
            expected = str(row[hash_key])
            _safe_relpath(rel)
            if rel in members and members[rel] != expected:
                raise ValueError(f"conflicting snapshot member hashes for {rel}")
            members[rel] = expected
    if pin_row is not None:
        pin_rels = set(json.loads(pin_row.get("shard_relpaths_json") or "[]"))
        index_rels = {str(row["shard_relpath"]) for row in rows}
        if pin_rels != index_rels:
            raise ValueError("snapshot pin shard membership differs from snapshot index")
    return {
        "meta": meta,
        "rows": rows,
        "members": members,
        "generation": generation,
        "pin_id": pin_id,
    }


def _complete_generations(db_path: Path) -> List[int]:
    conn = _open_ro(db_path)
    try:
        resident = {
            str(row[0])
            for row in conn.execute("SELECT shard_relpath FROM shards WHERE state='resident'")
        }
        complete: List[int] = []
        for generation, shards_json in conn.execute(
            "SELECT generation, shards_json FROM metadata WHERE generation >= 0 ORDER BY generation"
        ):
            expected = json.loads(shards_json) if shards_json else []
            if not expected or all(str(rel) in resident for rel in expected):
                complete.append(int(generation))
        return complete
    finally:
        conn.close()


def _clean_archived_db(
    db_path: Path, *, pin_id: str, checkpoint_generation: int,
    store_files: Set[str], future_generations: List[int],
) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("DELETE FROM snapshot_pins WHERE pin_id != ?", (pin_id,))
        conn.execute("DELETE FROM publication_journal")
        for rel, mrel in conn.execute("SELECT shard_relpath, manifest_relpath FROM shards").fetchall():
            state = "resident" if rel in store_files and mrel in store_files else "evicted"
            conn.execute("UPDATE shards SET state=? WHERE shard_relpath=?", (state, rel))
        for (generation,) in conn.execute(
            "SELECT generation FROM metadata WHERE generation > ?", (checkpoint_generation,)
        ).fetchall():
            if generation not in future_generations:
                conn.execute("DELETE FROM metadata WHERE generation=?", (generation,))
        conn.execute(
            "INSERT OR REPLACE INTO cache_meta(key, value) VALUES ('current_generation', ?)",
            (str(checkpoint_generation),),
        )
        conn.commit()
        conn.execute("PRAGMA journal_mode=DELETE")
        check = conn.execute("PRAGMA integrity_check").fetchone()
        if not check or check[0] != "ok":
            raise RuntimeError(f"archived SQLite integrity_check failed: {check}")
    finally:
        conn.close()


def _view_candidates(cache_dir: Path, pin_src: Optional[Path]) -> List[Path]:
    candidates: List[Path] = []
    seen: Set[str] = set()

    def add(path: Optional[Path]) -> None:
        if path is None:
            return
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            return
        if resolved.is_dir() and str(resolved) not in seen:
            seen.add(str(resolved))
            candidates.append(resolved)

    if pin_src is not None:
        add(pin_src)
    add(cache_dir / "view")
    for path in sorted(cache_dir.glob("view_gen*"), reverse=True):
        add(path)
    snapshots = cache_dir / "snapshots"
    if snapshots.is_dir():
        for path in sorted(snapshots.iterdir(), reverse=True):
            add(path)
    return candidates


def _materialize_store_file(
    rel: str,
    expected: str,
    *,
    cache_dir: Path,
    candidates: Sequence[Path],
    stage: Path,
    file_hashes: Dict[str, str],
) -> str:
    _safe_relpath(rel)
    key = f"cache/store/{rel}"
    dst = stage / "cache" / "store" / rel
    if dst.exists():
        actual = file_hashes.get(key)
        if actual != expected:
            raise ValueError(f"conflicting archived hashes for store file {rel}")
        return expected
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    store_src = cache_dir / "store" / rel
    if store_src.is_file():
        try:
            digest = _copy_file_sha256(store_src, tmp, expected=expected)
            os.replace(tmp, dst)
            file_hashes[key] = digest
            return digest
        finally:
            tmp.unlink(missing_ok=True)
    mismatches: List[str] = []
    for candidate in candidates:
        src = candidate / rel
        if not src.is_file():
            continue
        try:
            digest = _copy_file_sha256(src, tmp)
        except OSError:
            tmp.unlink(missing_ok=True)
            continue
        if digest == expected:
            os.replace(tmp, dst)
            file_hashes[key] = digest
            return digest
        mismatches.append(f"{src}={digest}")
        tmp.unlink(missing_ok=True)
    detail = f"; mismatched candidates: {mismatches}" if mismatches else ""
    raise FileNotFoundError(
        f"referenced store file {rel} missing from source cache (expected sha256 {expected}){detail}"
    )


def _copy_snapshot_metadata(
    snap_src: Path,
    snap_dst: Path,
    member_rels: Set[str],
    *,
    pin_id: str,
    file_hashes: Dict[str, str],
) -> List[str]:
    metadata_files: List[str] = []
    meta = json.loads((snap_src / "build_meta.json").read_text())
    for rel in ["build_meta.json", *(str(meta[key + "_file"]) for key in ("shard_index", "recordings", "splits"))]:
        _safe_relpath(rel)
        if rel in member_rels:
            raise ValueError(f"snapshot metadata collides with store member: {rel}")
        digest = _copy_file_sha256(snap_src / rel, snap_dst / rel)
        file_hashes[f"cache/snapshots/{pin_id}/{rel}"] = digest
        metadata_files.append(rel)
    return metadata_files


def _copy_checkpoint_tracked(
    ckpt: Path,
    ckpt_dst: Path,
    file_hashes: Dict[str, str],
) -> None:
    manifest = json.loads((ckpt / "manifest.json").read_text(encoding="utf-8"))
    manifest_digest = None
    for item in sorted(ckpt.rglob("*")):
        if item.is_dir():
            continue
        rel = item.relative_to(ckpt).as_posix()
        expected = manifest.get(rel)
        digest = _copy_file_sha256(item, ckpt_dst / rel, expected=expected)
        file_hashes[f"checkpoint/{rel}"] = digest
        if rel == "manifest.json":
            manifest_digest = digest
    committed = (ckpt_dst / "COMMITTED").read_text(encoding="utf-8")
    if manifest_digest is None or committed != manifest_digest:
        raise ValueError("copied checkpoint COMMITTED does not match manifest.json")


def _write_manifest_and_sums(
    stage: Path,
    manifest: Dict[str, Any],
    file_hashes: Dict[str, str],
) -> None:
    manifest_path = stage / "archive_manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
    file_hashes["archive_manifest.json"] = _sha256_file(manifest_path)
    actual = {
        p.relative_to(stage).as_posix()
        for p in stage.rglob("*")
        if p.is_file() and p.relative_to(stage).as_posix() != "SHA256SUMS"
    }
    if actual != set(file_hashes):
        raise RuntimeError(
            f"untracked archive files: {sorted(actual - set(file_hashes))}; "
            f"missing tracked files: {sorted(set(file_hashes) - actual)}"
        )
    lines = [f"{digest}  {rel}" for rel, digest in sorted(file_hashes.items())]
    (stage / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _safe_relpath(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError(f"unsafe archive relpath: {value!r}")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError(f"unsafe archive relpath: {value!r}")
    return value


def _safe_component(value: str) -> str:
    _safe_relpath(value)
    if "/" in value:
        raise ValueError(f"unsafe archive component: {value!r}")
    return value


def _pin_row(db_path: Path, pin_id: str) -> Dict[str, Any]:
    conn = _open_ro(db_path)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM snapshot_pins WHERE pin_id=?", (pin_id,)).fetchone()
        if row is None:
            raise ValueError(f"snapshot pin missing from cache DB: {pin_id}")
        return dict(row)
    finally:
        conn.close()


def restore_archive(archive_dir: Path, dest_dir: Path, *, link_store: bool = False) -> Dict[str, Path]:
    """Restore to a new root; only immutable store files may link the bundle.

    Default copies are independent of the archive. ``link_store=True`` is for
    temporary read-only data verification, never a writable training restore.
    Mutable checkpoint/DB files always receive separate inodes.
    """
    archive_dir = Path(archive_dir).resolve(strict=True)
    manifest = json.loads((archive_dir / "archive_manifest.json").read_text())
    if manifest.get("format_version") != ARCHIVE_FORMAT_VERSION:
        raise ValueError("unsupported L2 archive format")
    dest_dir = Path(dest_dir).resolve()
    if dest_dir == archive_dir or archive_dir in dest_dir.parents:
        raise ValueError("restore destination must be outside the archive")
    dest_dir.mkdir(parents=True, exist_ok=False)
    cache = dest_dir / "cache"
    output = dest_dir / "output"
    cache.mkdir()
    output.mkdir()
    pin_id = _safe_component(manifest["snapshot_pin_id"])
    name = _safe_component(manifest["checkpoint_name"])
    checkpoint = output / "checkpoints" / name
    for item in (archive_dir / "checkpoint").rglob("*"):
        if item.is_file():
            _copy_file_sha256(item, checkpoint / item.relative_to(archive_dir / "checkpoint"))
    validate_checkpoint(checkpoint)
    (output / "latest_checkpoint").symlink_to(Path("checkpoints") / name)
    for rel in manifest["store_files"]:
        _safe_relpath(rel)
        src, dst = archive_dir / "cache/store" / rel, cache / "store" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if link_store:
            os.link(src, dst)
        else:
            _copy_file_sha256(src, dst)
    snapshot = cache / "snapshots" / pin_id
    for rel in manifest["snapshot_metadata_files"]:
        _safe_relpath(rel)
        _copy_file_sha256(archive_dir / "cache/snapshots" / pin_id / rel, snapshot / rel)
    for rel in manifest["snapshot_members"]:
        _safe_relpath(rel)
        dst = snapshot / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(cache / "store" / rel, dst)
    _copy_file_sha256(archive_dir / "cache/cache_state.db", cache / "cache_state.db")
    conn = sqlite3.connect(str(cache / "cache_state.db"))
    try:
        conn.execute("UPDATE snapshot_pins SET snapshot_dir=?, reason=? WHERE pin_id=?",
                     (str(snapshot), f"checkpoint:{checkpoint.parent}", pin_id))
        conn.commit()
    finally:
        conn.close()
    (cache / "view").symlink_to(Path("snapshots") / pin_id)
    for item in (archive_dir / "cache").iterdir():
        if item.is_file() and item.name != "cache_state.db":
            _copy_file_sha256(item, cache / item.name)
    for name in ("stream_ledger.jsonl", "milestone_state.json", "paused_for_data.json"):
        src = archive_dir / name
        if src.is_file():
            _copy_file_sha256(src, output / name)
    if (archive_dir / "configs").is_dir():
        shutil.copytree(archive_dir / "configs", dest_dir / "configs")
    return {"cache_dir": cache, "output_dir": output, "checkpoint_dir": checkpoint,
            "snapshot_dir": snapshot}


def _verify_relocated(archive_dir: Path, manifest: Dict[str, Any]) -> Dict[str, Any]:
    import gc
    import yaml
    from accelerate import Accelerator
    from neobert.eeg.checkpoint import resolve
    from neobert.eeg.pipeline import EEGDataConfig
    from neobert.eeg.shards import ShardedEEGDataset
    from neobert.eeg.streaming import StreamConsumer

    with tempfile.TemporaryDirectory(prefix="l2-relocated-", dir=archive_dir.parent) as tmp:
        restored = restore_archive(archive_dir, Path(tmp) / "restored", link_store=True)
        selected = resolve(restored["output_dir"], Accelerator(cpu=True))
        if selected != restored["checkpoint_dir"]:
            raise ValueError("checkpoint.resolve selected the wrong restored checkpoint")
        state = json.loads((selected / "trainer_state.json").read_text())
        stream = state["stream_state"]
        raw_data = {}
        for cfg in sorted((archive_dir / "configs").glob("*.yaml")):
            payload = yaml.safe_load(cfg.read_text())
            if isinstance(payload, dict) and "data" in payload:
                raw_data = dict(payload["data"])
                break
        panel = _load_validation_panel(archive_dir / "cache/cache_state.db")["panel"]
        growing = {"campaign": panel["campaign"], "validation_datasets": panel["dataset_ids"]}
        for cfg in sorted((archive_dir / "configs").glob("*.yaml")):
            payload = yaml.safe_load(cfg.read_text())
            if isinstance(payload, dict) and "stream" in payload:
                growing = payload["stream"].get("growing", growing)
                break
        raw_data.update(corpus_dir=str(restored["snapshot_dir"]), num_workers=0,
                        pin_memory=False, verify_manifest=False)
        data_cfg = EEGDataConfig.from_mapping(raw_data)
        cache = ShardCache(restored["cache_dir"], quota_bytes=max(
            1 << 30, 2 * int(manifest["store_bytes"])))
        consumer = val = None
        try:
            consumer = StreamConsumer(cache, data_cfg, restored["output_dir"] / "stream_ledger.jsonl",
                                      seed=int(stream.get("seed", 0)),
                                      growing=growing if stream.get("growing") else None,
                                      recovery={"pin_checkpoint_generation": True, "exact_resume": True})
            pin = consumer.resume_view(stream, state["step"])
            if pin != restored["snapshot_dir"]:
                raise ValueError("resume_view did not resolve the relocated pin")
            consumer.load_state_dict(stream, global_step=state["step"])
            if (consumer.generation, consumer.cycle, consumer.step_offset) != (
                int(stream["generation"]), int(stream.get("cycle", 0)), int(stream.get("step_offset", 0))
            ):
                raise ValueError("relocated stream coordinates differ from checkpoint")
            train_windows = len(consumer.dataset)
            if train_windows == 0:
                raise ValueError("restored train dataset is empty")
            consumer.dataset[0]
            val = ShardedEEGDataset(pin, split="val", patch_samples=data_cfg.patch_samples,
                                   patch_stride=data_cfg.patch_stride, verify=False)
            val_windows = len(val)
            if val_windows == 0:
                raise ValueError("restored validation dataset is empty")
            val[0]
            if val.meta.get("validation_panel_sha256") != panel["validation_panel_sha256"] or sorted(
                int(val.row(i)["window_uid"]) for i in range(val_windows)
            ) != panel["window_ids"]:
                raise ValueError("restored validation membership differs from frozen panel")
            advanced = None
            future = manifest["archived_future_generations"]
            if future:
                decision = consumer._poll_cycle(0.0)
                if decision.get("action") != "advance" or decision.get("generation") != future[0]:
                    raise ValueError(f"restored generation advance failed: {decision}")
                if not consumer.apply_cycle_decision(decision, state["step"]):
                    raise ValueError("restored consumer did not rebuild its loader")
                consumer.dataset[0]
                advanced = consumer.generation
                advanced_val = ShardedEEGDataset(consumer.dataset.root_dir, split="val",
                                                 patch_samples=data_cfg.patch_samples,
                                                 patch_stride=data_cfg.patch_stride, verify=False)
                if len(advanced_val) != val_windows or advanced_val.meta.get("validation_panel_sha256") != panel["validation_panel_sha256"]:
                    raise ValueError("advanced view changed frozen validation membership")
                advanced_val[0]
                advanced_val = None
            return {"checkpoint_resolved": True, "resume_view_relocated": True,
                    "stream_coordinates_restored": True, "train_windows": train_windows,
                    "validation_windows": val_windows, "advanced_to_generation": advanced,
                    "verification_scope": "single-process checkpoint/data restore; not 4-GPU numerical replay"}
        finally:
            consumer = val = None
            gc.collect()
            cache.close()


def verify_archive(archive_dir: Path, *, verify_restore: bool = False) -> Dict[str, Any]:
    archive_dir = Path(archive_dir).resolve(strict=True)
    manifest = json.loads((archive_dir / "archive_manifest.json").read_text())
    if manifest.get("format_version") != ARCHIVE_FORMAT_VERSION:
        raise ValueError("unsupported L2 archive format")
    sums = {}
    for line in (archive_dir / "SHA256SUMS").read_text().splitlines():
        expected, sep, rel = line.partition("  ")
        if not sep or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise ValueError("malformed archive SHA256SUMS")
        _safe_relpath(rel)
        if rel in sums:
            raise ValueError(f"duplicate SHA256SUMS entry: {rel}")
        sums[rel] = expected
    actual = set()
    for item in archive_dir.rglob("*"):
        if item.is_symlink():
            raise ValueError(f"symlink in serialized archive: {item}")
        if item.is_file() and item != archive_dir / "SHA256SUMS":
            actual.add(item.relative_to(archive_dir).as_posix())
    if actual != set(sums):
        raise ValueError("archive file set differs from SHA256SUMS")
    for rel, expected in sums.items():
        if _sha256_file(archive_dir / rel) != expected:
            raise ValueError(f"SHA-256 mismatch: {rel}")
    validate_checkpoint(archive_dir / "checkpoint")
    state = json.loads((archive_dir / "checkpoint/trainer_state.json").read_text())
    stream = state["stream_state"]
    pin_id = _safe_component(manifest["snapshot_pin_id"])
    db_path = archive_dir / "cache/cache_state.db"
    pin_row = _pin_row(db_path, pin_id)
    if pin_id != stream.get("snapshot_pin_id") or pin_row["checkpoint_step"] != state["step"]:
        raise ValueError("checkpoint snapshot pin identity/step mismatch")
    panel = _load_validation_panel(db_path)
    snapshot = _validate_snapshot(archive_dir / "cache/snapshots" / pin_id,
                                  pin_row=pin_row, stream_state=stream, panel_digest=panel["digest"])
    if snapshot["members"] != manifest["snapshot_members"]:
        raise ValueError("archive snapshot member set differs from snapshot index")
    snapshot_prefix = f"cache/snapshots/{pin_id}/"
    if {rel[len(snapshot_prefix):] for rel in actual if rel.startswith(snapshot_prefix)} != set(
        manifest["snapshot_metadata_files"]
    ) or set(manifest["snapshot_metadata_files"]) & set(snapshot["members"]):
        raise ValueError("serialized snapshot contains duplicate payload or unexpected metadata")
    store_files = set(manifest["store_files"])
    if {rel[len("cache/store/"):] for rel in actual if rel.startswith("cache/store/")} != store_files:
        raise ValueError("archive store file set mismatch")
    expected_members = dict(snapshot["members"])
    for rel, (ph, mrel, mh) in panel["members"].items():
        expected_members.update({rel: ph, mrel: mh})
    for rel, expected in expected_members.items():
        if sums.get(f"cache/store/{rel}") != expected:
            raise ValueError(f"snapshot/validation closure missing or damaged: {rel}")
    conn = _open_ro(db_path)
    try:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("archived SQLite integrity failed")
        if conn.execute("SELECT COUNT(*) FROM snapshot_pins").fetchone()[0] != 1:
            raise ValueError("unarchived snapshot pins remain in DB")
        current = conn.execute("SELECT value FROM cache_meta WHERE key='current_generation'").fetchone()
        if not current or int(current[0]) != int(stream["generation"]):
            raise ValueError("archived cache pointer differs from checkpoint")
        resident_files = set()
        for rel, mrel, ph, mh in conn.execute(
            "SELECT shard_relpath,manifest_relpath,payload_sha256,manifest_sha256 FROM shards WHERE state='resident'"
        ):
            for name, digest in ((rel, ph), (mrel, mh)):
                if sums.get(f"cache/store/{name}") != digest:
                    raise ValueError(f"resident DB row lacks archived store bytes: {name}")
                resident_files.add(name)
        if resident_files != store_files:
            raise ValueError("archived store has members missing from resident DB rows")
    finally:
        conn.close()
    future = [g for g in _complete_generations(db_path) if g > int(stream["generation"])]
    if future != manifest["archived_future_generations"]:
        raise ValueError("archived future generation closure mismatch")
    report = {"ok": True, "files_verified": len(sums), "pin_id": pin_id, "step": state["step"],
              "format_version": ARCHIVE_FORMAT_VERSION, "single_copy_store": True,
              "validation_panel_sha256": panel["digest"], "archived_future_generations": future}
    if verify_restore:
        report.update(_verify_relocated(archive_dir, manifest))
    return report


def build_archive(
    *, output_dir: Path, cache_dir: Path, archive_parent: Path, label: str,
    checkpoint_dir: Optional[Path] = None, configs: Optional[List[Path]] = None,
    launch_cmd: Optional[str] = None, max_future_generations: int = 1,
) -> Path:
    """Archive pinned recovery closure, not the entire growing producer cache."""
    _safe_component(label)
    if max_future_generations < 0:
        raise ValueError("max_future_generations must be >= 0")
    output_dir, cache_dir = Path(output_dir).resolve(), Path(cache_dir).resolve()
    archive_parent = Path(archive_parent).resolve()
    archive_parent.mkdir(parents=True, exist_ok=True)
    ckpt = (Path(checkpoint_dir) if checkpoint_dir is not None else output_dir / "latest_checkpoint").resolve(strict=True)
    validate_checkpoint(ckpt)
    state = json.loads((ckpt / "trainer_state.json").read_text())
    stream = state.get("stream_state") or {}
    pin_id = _safe_component(stream.get("snapshot_pin_id"))
    generation = int(stream["generation"])
    final_dir = archive_parent / label
    if final_dir.exists():
        raise FileExistsError(f"archive destination already exists: {final_dir}")
    stage = Path(tempfile.mkdtemp(dir=archive_parent, prefix=f".tmp-{label}-"))
    file_hashes: Dict[str, str] = {}
    try:
        _copy_checkpoint_tracked(ckpt, stage / "checkpoint", file_hashes)
        cache_dst = stage / "cache"
        dst_db = cache_dst / "cache_state.db"
        _backup_sqlite(cache_dir / "cache_state.db", dst_db)
        panel = _load_validation_panel(dst_db)
        pin_row = _pin_row(dst_db, pin_id)
        if pin_row["checkpoint_step"] != state["step"]:
            raise ValueError("checkpoint step differs from snapshot pin")
        snap_src = Path(pin_row["snapshot_dir"])
        with ViewLease(snap_src):
            snapshot = _validate_snapshot(snap_src, pin_row=pin_row, stream_state=stream,
                                          panel_digest=panel["digest"])
            if snapshot["generation"] != generation:
                raise ValueError("checkpoint generation differs from snapshot")
            members = dict(snapshot["members"])
            for rel, (ph, mrel, mh) in panel["members"].items():
                for name, digest in ((rel, ph), (mrel, mh)):
                    if name in members and members[name] != digest:
                        raise ValueError(f"conflicting validation hash: {name}")
                    members[name] = digest
            future = [g for g in _complete_generations(dst_db) if g > generation][:max_future_generations]
            conn = _open_ro(dst_db)
            try:
                source_current = conn.execute("SELECT value FROM cache_meta WHERE key='current_generation'").fetchone()
                for g in future:
                    metadata = conn.execute("SELECT shards_json FROM metadata WHERE generation=?", (g,)).fetchone()
                    if metadata is None:
                        raise ValueError(f"future generation metadata missing: {g}")
                    rels = json.loads(metadata[0] or "[]")
                    for rel in rels:
                        row = conn.execute("SELECT payload_sha256,manifest_relpath,manifest_sha256 FROM shards WHERE shard_relpath=?", (rel,)).fetchone()
                        if row is None:
                            raise ValueError(f"future generation shard missing from cache DB: {rel}")
                        _safe_relpath(rel)
                        _safe_relpath(row[1])
                        for name, digest in ((rel, row[0]), (row[1], row[2])):
                            if name in members and members[name] != digest:
                                raise ValueError(f"conflicting future generation hash: {name}")
                            members[name] = digest
            finally:
                conn.close()
            metadata_files = _copy_snapshot_metadata(
                snap_src, cache_dst / "snapshots" / pin_id, set(snapshot["members"]),
                pin_id=pin_id, file_hashes=file_hashes)
            candidates = _view_candidates(cache_dir, snap_src)
            for rel, expected in sorted(members.items()):
                _materialize_store_file(rel, expected, cache_dir=cache_dir, candidates=candidates,
                                        stage=stage, file_hashes=file_hashes)
        _clean_archived_db(dst_db, pin_id=pin_id, checkpoint_generation=generation,
                           store_files=set(members), future_generations=future)
        file_hashes["cache/cache_state.db"] = _sha256_file(dst_db)
        for name in ("producer_status.json", "producer_state.json", "catalog_ledger.jsonl", "growing_quarantine.jsonl"):
            p = cache_dir / name
            if p.is_file():
                file_hashes[f"cache/{name}"] = _copy_file_sha256(p, cache_dst / name)
        for name in ("stream_ledger.jsonl", "milestone_state.json", "paused_for_data.json"):
            p = output_dir / name
            if p.is_file():
                file_hashes[name] = _copy_file_sha256(p, stage / name)
        for cfg in configs or []:
            p = Path(cfg)
            if not p.is_file():
                raise FileNotFoundError(f"missing archive config: {p}")
            key = f"configs/{p.name}"
            if key in file_hashes:
                raise ValueError(f"duplicate archive config basename: {p.name}")
            file_hashes[key] = _copy_file_sha256(p, stage / key)
        git_commit = _git_commit()
        text_files = {
            "launch_cmd.txt": (launch_cmd or "") + "\n",
            "git_commit.txt": git_commit + "\n",
            "RELOCATE_README.md": (
                "# L2 Recovery Relocation\n\n"
                "Use `restore_archive(bundle, new_root)` from `scripts/archive_l2_checkpoint.py`.\n"
                "The serialized snapshot has metadata only; restore reconstructs members by hardlinking\n"
                "the copied canonical store and rebases the snapshot pin DB path. Do not copy cache/ alone.\n"
                "Restore with matching world size, accumulation, training/stream configs and trainer.resume=true.\n"
                "`--verify-restore` proves single-process checkpoint/data resume and available generation advance,\n"
                "not four-GPU model/optimizer numerical replay. Only bounded complete future generations\n"
                "are included; retain upstream access for further production.\n"
            ),
        }
        for rel, text in text_files.items():
            (stage / rel).write_text(text)
            file_hashes[rel] = _sha256_file(stage / rel)
        manifest = {
            "format_version": ARCHIVE_FORMAT_VERSION, "label": label, "checkpoint_name": ckpt.name,
            "step": int(state["step"]), "contract": state.get("contract"),
            "config_fingerprint": state.get("config_fingerprint"), "snapshot_pin_id": pin_id,
            "snapshot_generation": generation, "snapshot_sha256": stream.get("snapshot_sha256"),
            "snapshot_members": snapshot["members"], "snapshot_metadata_files": metadata_files,
            "validation_panel_sha256": panel["digest"], "archived_future_generations": future,
            "source_current_generation": int(source_current[0]) if source_current else None,
            "original_cache_dir": str(cache_dir), "original_output_dir": str(output_dir),
            "store_files": sorted(members),
            "store_bytes": sum((cache_dst / "store" / rel).stat().st_size for rel in members),
            "git_commit": git_commit,
            "created_utc8": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() + 8 * 3600)) + "+08:00",
        }
        _write_manifest_and_sums(stage, manifest, file_hashes)
        os.rename(stage, final_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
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
        "committed_utc8": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() + 8 * 3600)) + "+08:00",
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
    parser.add_argument("--max-future-generations", type=int, default=1)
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
        max_future_generations=args.max_future_generations,
    )
    print(f"[l2] archived to {bundle}", flush=True)
    if args.verify_restore:
        report = verify_archive(bundle, verify_restore=True)
        print(f"[l2] verify ok: {json.dumps(report)}", flush=True)
    else:
        verify_archive(bundle)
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

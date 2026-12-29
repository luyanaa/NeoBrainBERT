#!/usr/bin/env python3
"""ZuCo 1.0 continuation streaming ingest for the 86 files missing from the legacy import.

The legacy 2026-12-23 pipeline ingested 187 of 273 OSF Raw EEG.mat files; the
other 86 failed transform because their legacy downloads were truncated. This
driver keeps those 187 legacy shards/recordings, seeds a stream_publish state
from the existing corpus, and appends the missing 86 files via the normal
per-file streaming path:

  download one OSF .mat (exact size + Waterbutler SHA-256/MD5 check)
  -> EEGLAB read -> EGI-128/GSN-HydroCel-128 average-ref + spline 61ch 10-10
  -> FIF -> iter_mne_records (600s chunks, unique per-file session id)
  -> ingest_records -> ShardWriter (256MB shards, generation=0, monotonic ids)
  -> batch upload shards+manifests -> remote SHA/size verify -> delete local
     .bin + verified raw .mat -> commit state + canonical metadata
  -> final exact remote verification + metadata upload.

Existing legacy recordings had duplicate session ids (all files of a subject
used ``ses-01-chunkNNNN``). Since the legacy mapping between report sources,
recording ids, and sorted staging files is exact (verified against manifest
window counts), the seed normalizes those legacy session ids and report
outcomes to unique per-file ids in metadata only; old shards/manifests remain
untouched.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

sys.path.insert(0, "/home/debian/data/eeg_work")
sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
import batch as B

import mne
from neobert.eeg.sources import iter_mne_records
from neobert.eeg.ingest import ingest_records, _is_infra_error
from neobert.eeg.shards import IdAllocator, ShardWriter
from neobert.eeg.benchmark import expand_heldout
from stream_ingest import PROTOCOL, CONSTRAINTS
import stream_publish as SP
from egi_to_1010 import egi_to_1010

RESERVE_BYTES = 8 * 1024**3
MAX_SHARD_BYTES = 256 * 1024**2
CHUNK_SECONDS = 600.0
WB = "https://files.de-1.osf.io/v1/resources/q3zws/providers/osfstorage"
DEFAULT_RAW_MANIFEST = SP.LOGS / "zuco1_raw_eeg_files.json"
DEFAULT_LEGACY_LOG = SP.LOGS / "zuco1_pipeline.log"
SUBJECT_RE = r"(?P<subject>[A-Z]{3})"

mne.set_log_level("ERROR")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _state_config() -> dict:
    return {
        "target_sfreq": float(PROTOCOL.target_sfreq),
        "window_seconds": float(PROTOCOL.window_seconds),
        "window_samples": int(PROTOCOL.window_samples),
        "max_abs_uv": float(PROTOCOL.max_abs_uv),
        "max_shard_bytes": int(MAX_SHARD_BYTES),
        "chunk_seconds": float(CHUNK_SECONDS),
        "heldout_datasets": sorted(expand_heldout(B.HELDOUT)),
        "heldout_subject_ids": [],
        "governance_fingerprint": None,
    }


def _load_raw_sources(manifest_path: Path) -> tuple[dict[str, dict], list[str]]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("raw manifest must be a JSON list of {path,size,id}")
    sources: dict[str, dict] = {}
    for entry in payload:
        rel = str(entry["path"])
        if not rel.endswith(".mat") or "/Raw data/" not in rel:
            continue
        if rel in sources:
            raise ValueError(f"duplicate source path in manifest: {rel}")
        size = int(entry["size"])
        file_id = str(entry["id"])
        if size <= 0 or not file_id:
            raise ValueError(f"bad manifest entry for {rel}: size={size} id={file_id!r}")
        sources[rel] = {
            "size": size,
            "id": file_id,
            "fdt_rel": "",
            "fdt_size": 0,
        }
    if not sources:
        raise RuntimeError(f"no Raw EEG.mat entries in {manifest_path}")
    return sources, sorted(sources)


def _failed_basenames(log_path: Path) -> set[str]:
    path = Path(log_path)
    if not path.is_file():
        raise FileNotFoundError(f"legacy transform log not found: {path}")
    failed: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.search(r"FAIL ([^:]+_EEG\.mat):", line)
        if match:
            failed.add(match.group(1))
    return failed


def _staging_rel(rel: str) -> str:
    parts = rel.split("/")
    if "Raw data" in parts:
        parts = [p for p in parts if p != "Raw data"]
    out = "/".join(parts)
    return out[:-4] + ".fif" if out.endswith(".mat") else out


def _manifest_window_counts(shard_rows: list[dict], corpus_root: Path) -> dict[int, int]:
    import pyarrow.parquet as pq

    counts: dict[int, int] = {}
    for row in shard_rows:
        mrel = str(row["manifest_relpath"])
        p = Path(corpus_root) / mrel
        if not p.is_file():
            raise RuntimeError(f"legacy manifest missing locally: {p}")
        if p.stat().st_size != int(row["manifest_size"]) or SP.sha256_file(p) != str(row["manifest_sha256"]).lower():
            raise RuntimeError(f"legacy manifest checksum mismatch: {p}")
        col = pq.read_table(p, columns=["recording_id"]).column("recording_id").to_pylist()
        for rid in col:
            counts[int(rid)] = counts.get(int(rid), 0) + 1
    return counts


def _normalize_legacy_metadata(
    *, ds: str, corpus_root: Path, raw_sources: dict[str, dict],
    raw_order: list[str], failed_names: set[str], report: dict,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    import pyarrow.parquet as pq

    corpus_root = Path(corpus_root)
    old_shards = SP.read_table(corpus_root / "shard_index.parquet")
    old_recs = SP.read_table(corpus_root / "recordings.parquet")
    if not old_shards or not old_recs:
        raise RuntimeError("legacy corpus has no shard/recording rows")
    raw_base_to_rel = {Path(rel).name: rel for rel in raw_order}
    unknown_failed = failed_names - set(raw_base_to_rel)
    if unknown_failed:
        raise RuntimeError(f"failed names not in raw manifest: {sorted(unknown_failed)[:5]}")
    # Rebuild legacy source list from the manifest passed via raw_sources.
    legacy_rels = [rel for rel in raw_order if Path(rel).name not in failed_names]
    legacy_rels.sort(key=_staging_rel)
    old_sources = report.get("sources", [])
    if len(legacy_rels) != len(old_sources):
        raise RuntimeError(
            f"legacy source count mismatch: files={len(legacy_rels)} report={len(old_sources)}"
        )

    win_by_rec = _manifest_window_counts(old_shards, corpus_root)
    if len(win_by_rec) != len(old_recs):
        raise RuntimeError(
            f"legacy recording count mismatch: manifests={len(win_by_rec)} rows={len(old_recs)}"
        )
    rec_by_id = {int(r["recording_id"]): r for r in old_recs}
    if sorted(rec_by_id) != list(range(len(old_recs))):
        raise RuntimeError("legacy recording ids are not contiguous from zero")

    rec_rows: list[dict] = []
    seq = 0
    norm_sources: list[dict] = []
    for rel, src in zip(legacy_rels, old_sources):
        subject = Path(rel).parent.name
        stem = Path(rel).stem
        outcomes = src.get("outcomes", {})
        if int(src.get("seen", 0)) != len(outcomes):
            raise RuntimeError(f"legacy report seen/outcomes mismatch for {rel}")
        new_outcomes: dict[str, dict] = {}
        for old_key in sorted(outcomes):
            outcome = copy.deepcopy(outcomes[old_key])
            chunk = old_key.rsplit("-chunk", 1)[-1] if "-chunk" in old_key else "0000"
            new_sid = f"{stem}-chunk{chunk}"
            new_key = f"{ds}|{subject}|{new_sid}"
            new_outcomes[new_key] = outcome
            if outcome.get("status") == "SUCCESS":
                if seq >= len(old_recs):
                    raise RuntimeError("legacy successful outcomes exceed recording rows")
                rid = seq
                rec = copy.deepcopy(rec_by_id[rid])
                if str(rec["subject_id"]) != subject:
                    raise RuntimeError(
                        f"legacy recording subject mismatch at {rid}: {rec['subject_id']} != {subject}"
                    )
                if int(win_by_rec[rid]) != int(outcome.get("windows", 0)):
                    raise RuntimeError(
                        f"legacy window count mismatch at rec {rid}: "
                        f"manifest={win_by_rec[rid]} report={outcome.get('windows')}"
                    )
                rec["session_id"] = new_sid
                rec_rows.append(rec)
                seq += 1
        entry = copy.deepcopy(src)
        entry["source_file"] = rel
        entry["outcomes"] = new_outcomes
        norm_sources.append(entry)
    if seq != len(old_recs):
        raise RuntimeError(f"legacy successful outcomes={seq} != recordings={len(old_recs)}")
    if len(set((r["subject_id"], r["session_id"]) for r in rec_rows)) != len(rec_rows):
        raise RuntimeError("normalized legacy session ids are not unique per subject")
    if sum(v for v in win_by_rec.values()) != sum(int(r["n_rows"]) for r in old_shards):
        raise RuntimeError("legacy manifest window total does not match shard index")

    from neobert.eeg.ingest import subject_is_val
    subject_pairs = {}
    for rec in rec_rows:
        canon = str(rec["canonical_subject_id"])
        idx = int(rec["subject_index"])
        if canon in subject_pairs and subject_pairs[canon] != idx:
            raise RuntimeError(f"inconsistent subject index for {canon}")
        subject_pairs[canon] = idx
        expected_split = 1 if subject_is_val(canon, 0.05) else 0
        if int(rec["split"]) != expected_split:
            raise RuntimeError(
                f"legacy split mismatch for {canon}: {rec['split']} != {expected_split}"
            )
    if len(set(subject_pairs.values())) != len(subject_pairs):
        raise RuntimeError("legacy subject indices are not unique")

    wu_max = -1
    for p in sorted(Path(corpus_root).glob("manifests/**/*.parquet")):
        vals = pq.read_table(p, columns=["window_uid"]).column("window_uid").to_pylist()
        if vals:
            wu_max = max(wu_max, max(int(v) for v in vals))
    if wu_max + 1 != sum(int(r["n_rows"]) for r in old_shards):
        raise RuntimeError("legacy window_uid range is not contiguous from zero")

    next_shards: dict[str, int] = {}
    for row in old_shards:
        relp = str(row["shard_relpath"])
        m = re.search(r"B(\d+)_(\d+)\.bin$", relp)
        if not m:
            raise RuntimeError(f"unrecognized shard relpath: {relp}")
        if int(m.group(1)) != int(row["channel_bucket"]):
            raise RuntimeError(f"shard bucket mismatch in {relp}")
        key = f"{int(row['split'])}:{int(row['channel_bucket'])}"
        next_shards[key] = max(next_shards.get(key, 0), int(m.group(2)) + 1)

    rec_rows.sort(key=lambda r: int(r["recording_id"]))
    meta = {
        "legacy_files": len(legacy_rels),
        "legacy_recordings": len(rec_rows),
        "legacy_windows": int(sum(int(r["n_rows"]) for r in old_shards)),
        "legacy_bytes": int(sum(int(raw_sources[r]["size"]) for r in legacy_rels)),
        "normalized_session_ids": True,
    }
    return old_shards, rec_rows, norm_sources, meta


def _seed_state_from_legacy(
    *, ds: str, state: SP.StreamState, corpus_root: Path,
    raw_sources: dict[str, dict], raw_order: list[str],
    failed_names: set[str], legacy_log: Path,
) -> None:
    corpus_root = Path(corpus_root)
    report = json.loads((corpus_root / "ingest_report.json").read_text(encoding="utf-8"))
    old_shards, rec_rows, norm_sources, meta = _normalize_legacy_metadata(
        ds=ds, corpus_root=corpus_root, raw_sources=raw_sources,
        raw_order=raw_order, failed_names=failed_names, report=report,
    )
    identities = {
        "dataset": {ds: 0},
        "subject": {
            str(rec["canonical_subject_id"]): int(rec["subject_index"])
            for rec in sorted(rec_rows, key=lambda r: int(r["recording_id"]))
        },
    }
    legacy_rels = [rel for rel in raw_order if Path(rel).name not in failed_names]
    completed = {
        rel: {
            "size": int(raw_sources[rel]["size"]),
            "legacy": True,
            "records": 0,
            "windows": 0,
            "at": SP.now_iso(),
        }
        for rel in legacy_rels
    }
    import pyarrow.parquet as pq
    wu_max = -1
    for p in sorted(corpus_root.glob("manifests/**/*.parquet")):
        vals = pq.read_table(p, columns=["window_uid"]).column("window_uid").to_pylist()
        if vals:
            wu_max = max(wu_max, max(int(v) for v in vals))
    next_shards: dict[str, int] = {}
    for row in old_shards:
        relp = str(row["shard_relpath"])
        m = re.search(r"B(\d+)_(\d+)\.bin$", relp)
        key = f"{int(row['split'])}:{int(row['channel_bucket'])}"
        next_shards[key] = max(next_shards.get(key, 0), int(m.group(2)) + 1)

    state.data["completed"] = completed
    state.data["failed_files"] = {}
    state.data["report_sources"] = norm_sources
    state.data["report_errors"] = []
    state.data["shard_rows"] = old_shards
    state.data["recording_rows"] = rec_rows
    state.data["identities"] = identities
    state.data["next_recording_id"] = len(rec_rows)
    state.data["next_window_uid"] = wu_max + 1
    state.data["next_shard_indices"] = next_shards
    state.data["batch_count"] = 0
    state.data["status"] = "in_progress"
    state.data["stats"] = {
        "bytes_fetched": int(meta["legacy_bytes"]),
        "total_bads": 0,
        "files_processed": int(meta["legacy_files"]),
    }
    state.data["legacy_import"] = {
        **meta,
        "failed_files_previous_run": sorted(failed_names),
        "legacy_log": str(legacy_log),
        "seeded_at": SP.now_iso(),
    }
    state.save()
    log(
        f"{ds}: seeded legacy state: files={meta['legacy_files']} "
        f"recordings={meta['legacy_recordings']} windows={meta['legacy_windows']} "
        f"next_recording={state.data['next_recording_id']} "
        f"next_window={state.data['next_window_uid']} "
        f"next_shards={next_shards}"
    )


def _safe_raw_path(root: Path, rel: str) -> Path:
    root = Path(root).resolve()
    path = (root / rel).resolve()
    if path != root and root not in path.parents:
        raise RuntimeError(f"raw path escapes mirror root: {rel}")
    return path


def _parse_waterbutler_hashes(header_path: Path) -> dict:
    meta = None
    text = Path(header_path).read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if line.lower().startswith("x-waterbutler-metadata:"):
            val = line.split(":", 1)[1].strip()
            try:
                meta = json.loads(val)
            except Exception:
                continue
    if not isinstance(meta, dict):
        return {}
    attrs = meta.get("attributes", {})
    extra = attrs.get("extra", {}) if isinstance(attrs, dict) else {}
    hashes = extra.get("hashes", {}) if isinstance(extra, dict) else {}
    return {k: str(v).lower() for k, v in hashes.items() if v}


def _download_one(rel: str, info: dict, mirror_root: Path) -> tuple[Path, str]:
    path = _safe_raw_path(mirror_root, rel)
    expected = int(info["size"])
    if path.is_file() and path.stat().st_size == expected:
        return path, "existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + f".part.{os.getpid()}")
    hdr = path.with_name(path.name + f".headers.{os.getpid()}")
    for p in (part, hdr):
        if p.exists():
            p.unlink()
    if SP.free_bytes() < RESERVE_BYTES + expected:
        raise RuntimeError(
            f"disk guard before download {rel}: free {SP.free_bytes()/1e9:.1f}GB"
        )
    url = f"{WB}/{info['id']}"
    cmd = [
        "curl", "-gsL", "--fail", "--connect-timeout", "30", "-m", "900",
        "--retry", "4", "--retry-delay", "3", "-D", str(hdr),
        "-o", str(part), url,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        for p in (part, hdr):
            if p.exists():
                p.unlink()
        raise RuntimeError(f"curl rc={r.returncode}: {(r.stderr or '')[-300:]}")
    actual = part.stat().st_size if part.is_file() else -1
    if actual != expected:
        for p in (part, hdr):
            if p.exists():
                p.unlink()
        raise RuntimeError(f"size mismatch after download: {actual} != {expected}")
    hashes = _parse_waterbutler_hashes(hdr) if hdr.exists() else {}
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    with part.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            sha.update(chunk)
            md5.update(chunk)
    got_sha = sha.hexdigest()
    got_md5 = md5.hexdigest()
    if hashes.get("sha256") and hashes["sha256"] != got_sha:
        for p in (part, hdr):
            if p.exists():
                p.unlink()
        raise RuntimeError(
            f"sha256 mismatch for {rel}: {got_sha} != {hashes['sha256']}"
        )
    if hashes.get("md5") and hashes["md5"] != got_md5:
        for p in (part, hdr):
            if p.exists():
                p.unlink()
        raise RuntimeError(f"md5 mismatch for {rel}: {got_md5} != {hashes['md5']}")
    os.replace(part, path)
    if hdr.exists():
        hdr.unlink()
    return path, got_sha


def _prepare_fif(mat_path: Path, work_dir: Path, key: str) -> tuple[Path, dict]:
    work_dir.mkdir(parents=True, exist_ok=True)
    link = work_dir / f"{key}.link.set"
    if link.exists() or link.is_symlink():
        link.unlink()
    out = work_dir / f"{key}.fif"
    os.symlink(str(mat_path.resolve()), str(link))
    raw = None
    raw10 = None
    try:
        raw = mne.io.read_raw_eeglab(str(link), preload=True, verbose="ERROR")
        raw10 = egi_to_1010(raw)
        if len(raw10.ch_names) != 61:
            raise ValueError(f"expected 61ch 10-10 after EGI transform, got {len(raw10.ch_names)}")
        sfreq = float(raw10.info["sfreq"])
        duration = float(raw10.n_times / sfreq)
        raw10.save(str(out), overwrite=True, verbose="ERROR")
        meta = {
            "sfreq": sfreq,
            "duration_seconds": duration,
            "n_channels": len(raw10.ch_names),
        }
        return out, meta
    finally:
        for obj in (raw10, raw):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        if link.exists() or link.is_symlink():
            link.unlink()
        if out.exists() and not out.is_file():
            pass


def _delete_committed_raw(state: SP.StreamState, mirror_root: Path, keys, log_fn) -> None:
    completed = state.data.get("completed", {})
    deleted = 0
    freed = 0
    for rel in keys:
        if rel not in completed:
            continue
        path = _safe_raw_path(mirror_root, rel)
        if not path.exists():
            continue
        expected = int(state.data["sources"][rel].get("size") or 0)
        actual = path.stat().st_size
        if actual != expected:
            log_fn(f"WARN refusing to delete {rel}: size {actual} != {expected}")
            continue
        path.unlink()
        deleted += 1
        freed += expected
    if deleted:
        log_fn(f"deleted {deleted} verified raw .mat file(s), freed {freed/1e9:.2f}GB")


def _prune_empty_dirs(root: Path) -> None:
    root = Path(root)
    if not root.exists():
        return
    for p in sorted(root.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        if p.is_dir():
            try:
                p.rmdir()
            except OSError:
                pass
    try:
        root.rmdir()
    except OSError:
        pass


def _select_batch(state: SP.StreamState, remaining_max: int, target_bytes: int,
                  max_files: int) -> list[str]:
    keys: list[str] = []
    total = 0
    for rel in state.unaccounted_order():
        if remaining_max is not None and len(keys) >= remaining_max:
            break
        if len(keys) >= max_files:
            break
        size = int(state.data["sources"][rel].get("size") or 0)
        if keys and total + size > target_bytes:
            break
        keys.append(rel)
        total += size
    return keys


def _legacy_remote_expected(corpus_root: Path) -> dict[str, tuple[int, str]]:
    corpus_root = Path(corpus_root)
    rows = SP.read_table(corpus_root / "shard_index.parquet")
    expected = SP.expected_files_from_rows(rows)
    for name in SP.META_FILES:
        p = corpus_root / name
        if p.exists():
            expected[name] = (p.stat().st_size, SP.sha256_file(p))
    return expected


def process_batch(*, ds: str, state: SP.StreamState, file_keys: list[str],
                  batch_id: int, staging_root: Path, corpus_root: Path,
                  mirror_root: Path, remote: SP.RemoteStore,
                  delete_raw: bool) -> None:
    batch_dir = staging_root / f"batch_{batch_id:04d}"
    work_dir = staging_root / f"work_{batch_id:04d}"
    for d in (batch_dir, work_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    state.begin_batch(batch_id, file_keys)
    alloc = IdAllocator(int(state.data["next_recording_id"]),
                        int(state.data["next_window_uid"]))
    alloc.identities = copy.deepcopy(state.data["identities"])
    start_indices = {}
    for key, idx in state.data.get("next_shard_indices", {}).items():
        split_s, bucket_s = str(key).split(":")
        start_indices[(int(split_s), int(bucket_s))] = int(idx)
    spec = {
        "name": ds, "dataset_id": ds, "kind": "mne",
        "subject_regex": SUBJECT_RE, "split": "by_subject",
        "reference_type": "unknown", "units": "uV", "coords": "montage",
        "chunk_seconds": float(CHUNK_SECONDS), "exclude_channels": [],
    }
    corpus = {
        "val_fraction": 0.05, "val_subjects": [], "continue_on_error": True,
        "root_dir": str(corpus_root),
    }
    completed: dict[str, dict] = {}
    failed_files: dict[str, dict] = {}
    report_sources: list[dict] = []
    report_errors: list[dict] = []
    stats = {"bytes_fetched": 0, "total_bads": 0, "files_processed": 0}
    finalized_failed = False
    try:
        with ShardWriter(
            root_dir=batch_dir, config=PROTOCOL, max_shard_bytes=MAX_SHARD_BYTES,
            manifest_format="parquet",
            heldout_datasets=expand_heldout(B.HELDOUT),
            heldout_subject_ids=frozenset(), skip_heldout=True,
            generation=0, shard_index_start=start_indices,
            id_allocator=alloc,
        ) as writer:
            for rel in file_keys:
                info = state.data["sources"][rel]
                size = int(info.get("size") or 0)
                subject = Path(rel).parent.name
                if not re.fullmatch(r"[A-Z]{3}", subject):
                    msg = f"bad_subject_path: {subject!r} for {rel}"
                    log(f"FAIL {rel}: {msg}")
                    failed_files[rel] = {"error": msg, "at": SP.now_iso()}
                    report_errors.append({"source": rel, "source_file": rel, "error": msg})
                    continue
                raw_path = _safe_raw_path(mirror_root, rel)
                try:
                    raw_path, source_hash = _download_one(rel, info, mirror_root)
                except Exception as exc:
                    msg = f"download_failed: {type(exc).__name__}: {exc}"[:500]
                    log(f"FAIL {rel}: {msg}")
                    failed_files[rel] = {"error": msg, "at": SP.now_iso()}
                    report_errors.append({"source": rel, "source_file": rel, "error": msg})
                    continue
                if raw_path.stat().st_size != size:
                    msg = f"raw size mismatch: {raw_path.stat().st_size} != {size}"
                    failed_files[rel] = {"error": msg, "at": SP.now_iso()}
                    report_errors.append({"source": rel, "source_file": rel, "error": msg})
                    continue
                stats["bytes_fetched"] += size
                if SP.free_bytes() < RESERVE_BYTES + 256 * 1024**2:
                    raise RuntimeError(
                        f"disk guard before prep {rel}: free {SP.free_bytes()/1e9:.1f}GB"
                    )
                key = hashlib.md5(rel.encode("utf-8")).hexdigest()[:12] + "_" + Path(rel).stem
                fif_path = None
                try:
                    fif_path, prep_meta = _prepare_fif(raw_path, work_dir, key)
                    rec_before, uid_before = alloc.snapshot()
                    file_report = {"sources": [], "errors": []}
                    records = iter_mne_records(
                        [str(fif_path)], dataset_id=ds,
                        subject_id=subject,
                        session_id=Path(rel).stem,
                        subject_regex=None,
                        reference_type="unknown",
                        units="uV",
                        coords=True,
                        chunk_seconds=CHUNK_SECONDS,
                    )
                    ingest_records(
                        records, writer, source_name=ds, spec=spec, corpus=corpus,
                        constraints=CONSTRAINTS, report=file_report,
                    )
                    rec_after, uid_after = alloc.snapshot()
                    for src in file_report.get("sources", []):
                        src["source_file"] = rel
                        report_sources.append(src)
                    report_errors.extend(file_report.get("errors", []))
                    completed[rel] = {
                        "size": size,
                        "sha256": source_hash,
                        "records": int(rec_after - rec_before),
                        "windows": int(uid_after - uid_before),
                        "duration_seconds": float(prep_meta.get("duration_seconds", 0.0)),
                        "sfreq": float(prep_meta.get("sfreq", 0.0)),
                        "at": SP.now_iso(),
                    }
                    stats["files_processed"] += 1
                    log(
                        f"{rel}: rec={rec_after-rec_before} win={uid_after-uid_before} "
                        f"dur={prep_meta.get('duration_seconds', 0.0):.1f}s "
                        f"errs={len(file_report.get('errors', []))}"
                    )
                except Exception as exc:
                    if _is_infra_error(exc):
                        raise
                    msg = f"prep_failed: {type(exc).__name__}: {exc}"[:500]
                    log(f"FAIL {rel}: {msg}")
                    failed_files[rel] = {"error": msg, "at": SP.now_iso()}
                    report_errors.append({"source": rel, "source_file": rel, "error": msg})
                finally:
                    if fif_path is not None and fif_path.exists():
                        try:
                            fif_path.unlink()
                        except OSError:
                            pass
            writer.finalize()
            shard_rows = writer.shard_index_rows
            recording_rows = writer.recordings_rows
            next_indices = {
                f"{s}:{b}": int(i) for (s, b), i in writer.next_shard_indices.items()
            }
        next_rec, next_win = alloc.snapshot()
        finalized = {
            "shard_rows": shard_rows,
            "recording_rows": recording_rows,
            "completed": completed,
            "failed_files": failed_files,
            "report_sources": report_sources,
            "report_errors": report_errors,
            "stats": stats,
            "next_recording_id": int(next_rec),
            "next_window_uid": int(next_win),
            "next_shard_indices": next_indices,
            "identities": copy.deepcopy(alloc.identities),
        }
        state.set_finalized(finalized)
        finalized_failed = False
    except BaseException:
        finalized_failed = True
        raise
    finally:
        if finalized_failed:
            shutil.rmtree(batch_dir, ignore_errors=True)
            shutil.rmtree(work_dir, ignore_errors=True)
            pending = state.data.get("pending_batch")
            if pending and pending.get("phase") == "processing":
                state.data["pending_batch"] = None
                state.save()
    SP.resolve_pending_batch(state, remote, corpus_root, staging_root, log)
    shutil.rmtree(work_dir, ignore_errors=True)
    if delete_raw:
        _delete_committed_raw(state, mirror_root, file_keys, log)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", nargs="?", default="zuco1")
    ap.add_argument("--max-files", type=int, default=0,
                    help="process at most N new source files in this invocation (0 = all)")
    ap.add_argument("--batch-files", type=int, default=16)
    ap.add_argument("--batch-target-bytes", type=int, default=1024 * 1024**2)
    ap.add_argument("--corpus-root", default=None)
    ap.add_argument("--staging-root", default=None)
    ap.add_argument("--state-path", default=None)
    ap.add_argument("--mirror-root", default=str(B.MIRRORS / "zuco1"))
    ap.add_argument("--raw-manifest", default=str(DEFAULT_RAW_MANIFEST))
    ap.add_argument("--legacy-log", default=str(DEFAULT_LEGACY_LOG))
    ap.add_argument("--upload-backend", choices=("modelscope", "local"), default="modelscope")
    ap.add_argument("--local-remote", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--delete-raw", action="store_true")
    ap.add_argument("--register-done", dest="register_done", action="store_true", default=None)
    ap.add_argument("--no-register-done", dest="register_done", action="store_false")
    args = ap.parse_args()

    ds = args.ds
    if ds != "zuco1":
        raise ValueError("this continuation driver is specific to dataset zuco1")
    t0 = time.time()
    corpus_root = Path(args.corpus_root).resolve() if args.corpus_root else (B.CORPUS / ds).resolve()
    staging_root = Path(args.staging_root).resolve() if args.staging_root else (B.WORK / "stream_staging" / ds).resolve()
    state_path = Path(args.state_path).resolve() if args.state_path else (SP.STATE_DIR / f"{ds}.json").resolve()
    mirror_root = Path(args.mirror_root).resolve()
    local_remote = Path(args.local_remote).resolve() if args.local_remote else None
    raw_manifest = Path(args.raw_manifest).resolve()
    legacy_log = Path(args.legacy_log).resolve()
    if args.upload_backend == "modelscope" and local_remote:
        raise ValueError("--local-remote only valid with --upload-backend local")

    sources, order = _load_raw_sources(raw_manifest)
    failed_names = _failed_basenames(legacy_log)
    log(f"{ds}: raw manifest {len(order)} files, "
        f"legacy-failed names {len(failed_names)}")

    lock_path = state_path.with_suffix(state_path.suffix + ".lock")
    global_lock = None
    with SP.FileLock(lock_path):
        if args.upload_backend == "modelscope":
            SP.check_no_other_uploader(log)
            global_lock = SP.FileLock(SP.LOGS / "stream_upload.lock")
            global_lock.__enter__()
        try:
            remote = SP.RemoteStore(
                backend=args.upload_backend, local_root=local_remote,
                workers=args.workers, log_fn=log,
            )
            had_state = state_path.exists()
            legacy_corpus = (corpus_root / "ingest_report.json").is_file() and (corpus_root / "shard_index.parquet").is_file()
            preflight = None
            if not had_state and legacy_corpus:
                expected_old = _legacy_remote_expected(corpus_root)
                preflight = remote.verify_expected(ds, expected_old, exact=True)
                if not preflight["ok"]:
                    raise RuntimeError(f"legacy remote preflight failed for {ds}: {preflight}")
                log(
                    f"{ds}: legacy remote preflight exact OK: "
                    f"{preflight['checked_files']} files / {preflight['checked_bytes']} bytes"
                )
            state = SP.StreamState.load_or_create(
                state_path, ds, sources=sources, source_order=order,
                config=_state_config(),
            )
            if not had_state and legacy_corpus:
                _seed_state_from_legacy(
                    ds=ds, state=state, corpus_root=corpus_root,
                    raw_sources=sources, raw_order=order,
                    failed_names=failed_names, legacy_log=legacy_log,
                )
                if preflight is not None:
                    state.data.setdefault("legacy_import", {})["remote_preflight"] = {
                        k: preflight[k] for k in (
                            "ok", "exact", "checked_files", "expected_files",
                            "checked_bytes", "remote_total_blobs",
                        )
                    }
                    state.save()
            if args.retry_failed:
                n = state.retry_failed()
                if n:
                    log(f"{ds}: retrying {n} failed source file(s)")
            SP.resolve_pending_batch(state, remote, corpus_root, staging_root, log)
            for stale in staging_root.glob("work_*"):
                shutil.rmtree(stale, ignore_errors=True)
            if args.delete_raw:
                _delete_committed_raw(
                    state, mirror_root,
                    list(state.data.get("completed", {}).keys()), log,
                )
            if state.data.get("shard_rows") or state.data.get("recording_rows"):
                state.write_canonical(corpus_root)

            processed_now = 0
            while state.unaccounted_order():
                remaining = None
                if args.max_files and args.max_files > 0:
                    remaining = args.max_files - processed_now
                    if remaining <= 0:
                        break
                keys = _select_batch(
                    state, remaining, args.batch_target_bytes, args.batch_files
                )
                if not keys:
                    break
                batch_id = int(state.data.get("batch_count", 0)) + 1
                log(
                    f"{ds}: batch {batch_id}: {len(keys)} source files, "
                    f"{sum(int(state.data['sources'][r]['size']) for r in keys)/1e6:.1f} MB raw"
                )
                process_batch(
                    ds=ds, state=state, file_keys=keys, batch_id=batch_id,
                    staging_root=staging_root, corpus_root=corpus_root,
                    mirror_root=mirror_root, remote=remote,
                    delete_raw=args.delete_raw,
                )
                processed_now += len(keys)
                log(
                    f"{ds}: progress accounted="
                    f"{len(state.data['completed'])+len(state.data['failed_files'])}/"
                    f"{len(state.data['source_order'])} "
                    f"completed={len(state.data['completed'])} "
                    f"failed={len(state.data['failed_files'])} "
                    f"free={SP.free_bytes()/1e9:.1f}GB"
                )

            if not state.all_accounted():
                log(
                    f"{ds}: PAUSED with {len(state.unaccounted_order())} source files "
                    f"remaining (processed_now={processed_now})"
                )
                return 0

            is_prod = (
                state_path == (SP.STATE_DIR / f"{ds}.json").resolve()
                and corpus_root == (B.CORPUS / ds).resolve()
                and staging_root == (B.WORK / "stream_staging" / ds).resolve()
            )
            register = args.register_done
            if register is None:
                register = bool(is_prod and args.upload_backend == "modelscope")
            result = SP.finalize_stream(
                state, remote, corpus_root, staging_root, log,
                register_upload_done=bool(register),
            )
            counts = result.get("counts", {})
            remote_bytes = int((result.get("verified") or {}).get("checked_bytes", 0))
            log(
                f"{ds}: FINAL {result.get('status')} ok={result.get('ok')} "
                f"rec={counts.get('recordings', 0)} win={counts.get('windows', 0)} "
                f"shards={counts.get('shards', 0)} errors={result.get('n_errors', 0)} "
                f"failed_files={len(result.get('failed_files', {}))} "
                f"remote_corpus={remote_bytes/1e9:.2f}GB "
                f"raw_read={state.data['stats'].get('bytes_fetched', 0)/1e9:.1f}GB"
            )
            if is_prod:
                entry = {
                    "ds": ds, "status": "ok" if result.get("ok") else "fail_stream",
                    "streaming": True,
                    "recordings": result.get("recordings", 0),
                    "windows": result.get("windows", 0),
                    "shards": result.get("shards", 0),
                    "by_split": result.get("by_split", {}),
                    "by_bucket": result.get("by_bucket", {}),
                    "n_errors": result.get("n_errors", 0),
                    "verified_windows": counts.get("windows", 0),
                    "raw_gb": state.data["stats"].get("bytes_fetched", 0) / 1e9,
                    "corpus_gb": remote_bytes / 1e9,
                    "bundles": len(state.data["completed"]),
                    "minutes": (time.time() - t0) / 60,
                    "preprocess": "ZuCo EEGLAB .mat 128ch EGI -> GSN-HydroCel-128 "
                                  "-> CAR -> spline 61ch 10-10; legacy 187 + streamed 86",
                    "reference_type": "unknown",
                    "mirror_deleted": bool(args.delete_raw),
                    "sample_errors": [
                        str(e.get("error", ""))[:200]
                        for e in state.data.get("report_errors", [])[:5]
                    ],
                }
                B.record_result(entry)
            if args.delete_raw:
                _prune_empty_dirs(mirror_root)
            return 0 if result.get("ok") else 1
        finally:
            if global_lock is not None:
                global_lock.__exit__(None, None, None)


if __name__ == "__main__":
    sys.exit(main())

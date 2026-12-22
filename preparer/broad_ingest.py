#!/usr/bin/env python3
"""Generic broad ingest for the 'many datasets' push.

Pipeline per file (streaming, fetch->prep->ingest->delete, disk peak = one file):
  acquire (multi_acquire indexers: zenodo/figshare/dataverse/...) 
  -> download -> MNE read -> rename_rules (regex) + alias_map + exclude aux
  -> save temp FIF -> neobert iter_mne_records + ingest_records -> delete raw+FIF

Channel-name policy (user-approved 2026-12-22): mechanical normalization to standard
10-20 (strip wrappers, old aliases T3->T7 etc.) is AUTO; genuinely ambiguous mappings
(numbering schemes, unit-scale doubts) are escalated to the user, never guessed.

Coords: EDF/BDF carry no montage -> after rename the canonical names resolve via
neobert strict name table at shard write (same proven path as BrainVision ingest).

Usage:
  python broad_ingest.py helsinki_neonatal [--max-files N]
  python broad_ingest.py --list
"""
import os
import re
import sys
import json
import shutil
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/home/debian/data/eeg_work")
import batch as B
import multi_acquire as MA

# raise indexer HTTP timeout (zenodo/figshare can be slow)
_orig_http = MA.http_get_json
MA.http_get_json = lambda url, timeout=90: _orig_http(url, timeout=max(timeout, 90))

import mne
import numpy as np
import warnings
import logging
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

from neobert.eeg.sources import iter_mne_records
from neobert.eeg.ingest import ingest_records
from neobert.eeg.shards import ShardWriter, verify_shard_corpus
from neobert.eeg.benchmark import expand_heldout
from stream_ingest import PROTOCOL, CONSTRAINTS

WORK = Path("/home/debian/data/eeg_work")

READERS = {
    ".edf": mne.io.read_raw_edf,
    ".bdf": mne.io.read_raw_bdf,
    ".gdf": mne.io.read_raw_gdf,
    ".set": mne.io.read_raw_eeglab,
    ".fif": mne.io.read_raw_fif,
}

# name -> config. rename_rules = list of (regex, replacement) applied in order.
CONFIGS = {
    "helsinki_neonatal": {
        "source": "zenodo", "id": "2547147", "suffix": ".edf", "reader": ".edf",
        "rename_rules": [(r"^EEG\s+", ""), (r"-Ref$", "")],
        "alias_map": {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"},
        "exclude": ["Resp Effort"],          # ECG EKG auto-dropped by neobert aux regex
        "exclude_patterns": [r"^ECG", r"^EKG", r"^Resp", r"EOG"],
        "units": "uV", "reference_type": "unknown",
        "subject_regex": r"(?P<subject>eeg\d+)",
    },
}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def acquire_index(cfg):
    src, rid = cfg["source"], cfg["id"]
    if src == "zenodo":
        return MA.zenodo_index(rid)
    if src == "figshare":
        return MA.figshare_index(rid)
    if src == "dataverse":
        return MA.dataverse_index(rid)
    raise ValueError(f"unknown source {src}")


def download(url, dest, retries=4):
    """Download with retry on transient errors (504/503/500/timeout/connection)."""
    import time as _time
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "eeg-batch/1.0"})
            with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as fh:
                shutil.copyfileobj(r, fh, 1024 * 1024)
            return
        except Exception as e:
            last = e
            log(f"  download attempt {attempt+1}/{retries} failed: {type(e).__name__} {str(e)[:80]}; retrying")
            _time.sleep(5 * (attempt + 1))  # backoff
    raise last


def prep_file(src_path, fif_path, cfg):
    """Read raw, apply rename rules + alias map + exclude aux, save FIF. Returns n_ch kept."""
    reader = READERS[cfg["reader"]]
    raw = reader(str(src_path), preload=True, verbose="ERROR")
    mapping = {}
    for ch in raw.ch_names:
        new = ch
        for pat, rep in cfg.get("rename_rules", []):
            new = re.sub(pat, rep, new)
        new = cfg.get("alias_map", {}).get(new, new)
        if new != ch:
            mapping[ch] = new
    if mapping:
        raw.rename_channels(mapping)
    excl = set(c for c in cfg.get("exclude", []) if c in raw.ch_names)
    for pat in cfg.get("exclude_patterns", []):
        for ch in raw.ch_names:
            if re.search(pat, ch, re.IGNORECASE):
                excl.add(ch)
    excl = [c for c in excl if c in raw.ch_names]
    if excl:
        raw.drop_channels(excl)
    raw.save(str(fif_path), overwrite=True, verbose="ERROR")
    n = len(raw.ch_names)
    del raw
    return n, sorted(excl)


def ingest_dataset(cfg, max_files=None):
    name = cfg["name"]
    root = B.CORPUS / name
    staging = WORK / "stream_staging" / name
    if root.exists():
        shutil.rmtree(root)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    files = acquire_index(cfg)
    suffix = cfg["suffix"]
    files = [f for f in files if str(f.get("relpath", "")).lower().endswith(suffix)]
    files.sort(key=lambda f: float(f.get("size") or 0))
    total = len(files)
    if max_files:
        files = files[:max_files]
    log(f"{name}: {total} '{suffix}' files indexed, ingesting {len(files)}")

    spec = {"name": name, "dataset_id": name, "kind": "mne",
            "subject_regex": cfg["subject_regex"], "split": "by_subject",
            "reference_type": cfg.get("reference_type", "unknown"),
            "units": cfg.get("units", "uV"), "coords": "montage",
            "chunk_seconds": 600.0, "exclude_channels": []}
    corpus = {"val_fraction": 0.05, "val_subjects": [], "continue_on_error": True,
              "root_dir": str(root)}
    writer = ShardWriter(root_dir=root, config=PROTOCOL, max_shard_bytes=2 * 1024**3,
                         manifest_format="parquet",
                         heldout_datasets=expand_heldout(B.HELDOUT),
                         heldout_subject_ids=frozenset(), skip_heldout=True)
    report = {"root_dir": str(root), "status": "ok", "sources": [], "errors": [],
              "counts": {}, "heldout_datasets": sorted(expand_heldout(B.HELDOUT))}
    stats = {"files": 0, "bytes": 0}
    t0 = time.time()
    fatal = None
    try:
        for f in files:
            if B.free_bytes() < B.DISK_RESERVE_BYTES:
                raise RuntimeError(f"disk guard: free {B.free_bytes()/1e9:.1f}GB")
            src_path = staging / Path(str(f["relpath"])).name
            fif_path = staging / (src_path.stem + ".fif")
            download(f["url"], src_path)
            stats["bytes"] += float(f.get("size") or src_path.stat().st_size)
            nch, excl = prep_file(src_path, fif_path, cfg)
            src_path.unlink(missing_ok=True)          # 删原始
            records = iter_mne_records([fif_path], dataset_id=name,
                                       subject_regex=cfg["subject_regex"],
                                       reference_type=cfg.get("reference_type", "unknown"),
                                       units=cfg.get("units", "uV"), coords=True,
                                       chunk_seconds=600.0)
            ingest_records(records, writer, source_name=name, spec=spec,
                           corpus=corpus, constraints=CONSTRAINTS, report=report)
            fif_path.unlink(missing_ok=True)          # 删FIF
            stats["files"] += 1
            if stats["files"] % 10 == 0 or stats["files"] == len(files):
                log(f"{name}: {stats['files']}/{len(files)} files, "
                    f"{stats['bytes']/1e9:.2f}GB fetched, free {B.free_bytes()/1e9:.1f}GB, "
                    f"{(time.time()-t0)/60:.1f}min (last n_ch={nch} excl={excl})")
    except Exception as e:
        fatal = e
        log(f"{name}: FATAL {type(e).__name__}: {str(e)[:200]}")
        report["status"] = "partial"
        report["errors"].append({"source": name, "error": f"{type(e).__name__}: {e}"})
    finally:
        try:
            meta = writer.finalize()
        except Exception as e:
            log(f"{name}: finalize failed: {str(e)[:150]}")
            meta = {"counts": {}}
        shutil.rmtree(staging, ignore_errors=True)

    verified = None
    if not fatal:
        try:
            verified = verify_shard_corpus(root)
        except Exception as e:
            log(f"{name}: verify failed: {str(e)[:150]}")
    counts = meta.get("counts", {})
    errors = report.get("errors", [])
    vcounts = (verified or {}).get("counts", {}) if isinstance(verified, dict) else {}
    ok = (not fatal and counts.get("recordings", 0) > 0 and counts.get("windows", 0) > 0
          and len(errors) == 0 and vcounts.get("windows") == counts.get("windows"))
    report["counts"] = counts
    report["verified"] = verified
    report["meta"] = meta
    (root / "ingest_report.json").write_text(json.dumps(report, indent=2, default=str))
    entry = {"ds": name, "status": "ok" if ok else "fail_broad", "broad": True,
             "recordings": counts.get("recordings", 0), "windows": counts.get("windows", 0),
             "shards": counts.get("shards", 0), "n_errors": len(errors),
             "verified_windows": vcounts.get("windows", 0),
             "raw_gb": stats["bytes"] / 1e9, "corpus_gb": B.corpus_bytes(name) / 1e9,
             "files": stats["files"], "minutes": (time.time() - t0) / 60,
             "mirror_deleted": True,
             "sample_errors": [str(e.get("error", ""))[:200] for e in errors[:5]]}
    B.record_result(entry)
    log(f"{name}: {'OK' if ok else 'FAIL'} rec={entry['recordings']} win={entry['windows']} "
        f"corpus={entry['corpus_gb']:.2f}GB fetched={entry['raw_gb']:.2f}GB errors={len(errors)}")
    return 0 if ok else 1


def main():
    args = sys.argv[1:]
    if "--list" in args:
        for n in CONFIGS:
            print(n)
        return 0
    max_files = None
    if "--max-files" in args:
        max_files = int(args[args.index("--max-files") + 1])
    names = [a for a in args if not a.startswith("--") and a != str(max_files)]
    if not names:
        log("usage: broad_ingest.py <name> [--max-files N] | --list")
        return 2
    rc = 0
    for n in names:
        if n not in CONFIGS:
            log(f"unknown dataset {n}; known: {list(CONFIGS)}")
            rc = 2
            continue
        cfg = dict(CONFIGS[n]); cfg["name"] = n
        rc |= ingest_dataset(cfg, max_files=max_files)
    return rc


if __name__ == "__main__":
    sys.exit(main())

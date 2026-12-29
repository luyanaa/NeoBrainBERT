#!/usr/bin/env python3
"""Lee2024 Home-Appliance-Control-Dataset -> NeoBrainBERT corpus.

Stages:
  1. clone/verify GitHub repo into mirrors/lee2024/repo (depth 1, ~4.2GB)
  2. scan selected .mat headers with whosmat, write logs/lee2024_selection.json
  3. load only eligible (>=15s) recordings and ingest via SourceRecord/ingest_records

Selection follows the dataset configs used by MOABB lee2024.py:
  TV  : 50 individual training blocks + 30 test blocks per subject
        (skip sub21_Training.mat combined duplicate; sub12/sub13 have no training)
  DL/EL/AC : combined *_Training.mat + 30 test blocks where combined exists
        (skip individual training duplicates and cal_sig/param/dummy)
  BS  : 30 test blocks (no training released)
Values: TV signals are float-valued microvolts (x1.0); DL/EL/BS/AC are integer
0.1uV ADC counts (x0.1). Integer detection is done per eligible file.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
REPO_DIR = WORK / "mirrors/lee2024/repo"
REPO_URL = "https://github.com/jml226/Home-Appliance-Control-Dataset.git"
DS = "lee2024"
STAGING_LOG = WORK / "logs/lee2024_selection.json"

sys.path.insert(0, str(WORK))
sys.path.insert(0, "/home/debian/data/NeoBrainBERT")

import batch as B
from neobert.eeg.sources import SourceRecord
from neobert.eeg.ingest import ingest_records
from neobert.eeg.shards import ShardWriter, verify_shard_corpus
from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.benchmark import expand_heldout

PROTOCOL = PreprocessConfig(
    target_sfreq=256.0, bandpass=(0.5, 45.0), highpass_before_resample=0.5,
    notch_freqs=(50.0, 60.0), notch_q=30.0, filter_order=4,
    window_seconds=15.0, window_stride_seconds=15.0, max_abs_uv=500.0,
    min_std_uv=0.1, max_constant_frac=0.20, min_valid_channel_frac=0.50,
    min_valid_channels=8, allow_sparse=False,
)
CONSTRAINTS = {"min_channels": 19, "max_channels": 256,
               "min_sfreq": 200.0, "min_record_seconds": 15.0}
SFREQ = 500.0

CH_31 = ("Fp1", "Fpz", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FT9", "FC5",
         "FC1", "FC2", "FC6", "FT10", "T7", "C3", "Cz", "C4", "T8", "CP5",
         "CP1", "CP2", "CP6", "P7", "P3", "Pz", "P4", "P8", "O1", "Oz", "O2")
CH_25 = ("Fp1", "Fpz", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1",
         "FC2", "FC6", "C3", "Cz", "C4", "CP5", "CP1", "CP2", "CP6", "P3",
         "Pz", "P4", "O1", "Oz", "O2")

EXPS = [
    ("TV", "TV", 31, CH_31),
    ("Doorlock", "DL", 31, CH_31),
    ("ElectricLight", "EL", 31, CH_31),
    ("BluetoothSpeaker", "BS", 31, CH_31),
    ("AirConditioner", "AC", 25, CH_25),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ensure_repo():
    if REPO_DIR.exists() and (REPO_DIR / ".git").is_dir():
        missing = [d for d, _, _, _ in EXPS if not (REPO_DIR / d).is_dir()]
        if not missing and (REPO_DIR / "README.md").is_file():
            log(f"repo already present: {REPO_DIR}")
            return
        raise RuntimeError(f"repo dir exists but incomplete/missing {missing}: {REPO_DIR}")
    REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
    if REPO_DIR.exists():
        raise RuntimeError(f"non-git path exists: {REPO_DIR}")
    cmd = ["git", "clone", "--depth", "1", "--single-branch", REPO_URL, str(REPO_DIR)]
    log("cloning: " + " ".join(cmd))
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        raise RuntimeError(f"git clone failed rc={rc}")
    missing = [d for d, _, _, _ in EXPS if not (REPO_DIR / d).is_dir()]
    if missing:
        raise RuntimeError(f"clone missing dirs: {missing}")
    log(f"clone complete: {REPO_DIR}")


def _whosmat_signal(path):
    from scipy.io import whosmat
    try:
        info = whosmat(str(path))
    except Exception as e:
        return None, None, f"whosmat {type(e).__name__}: {e}"
    names = {n: (shape, cls) for n, shape, cls in info}
    for fld in ("sig_vec", "sig"):
        if fld in names:
            shape, cls = names[fld]
            if len(shape) == 2:
                return fld, (tuple(shape), cls), None
    return None, None, f"no sig_vec/sig 2-D field in {list(names)}"


def select_files(repo_root):
    selected = []
    skipped = []
    for top, code, n_ch, _ in EXPS:
        exp_dir = repo_root / top
        for sub_dir in sorted(exp_dir.glob("Dat_sub*")):
            if not sub_dir.is_dir():
                continue
            m = re.fullmatch(r"Dat_sub(\d+)", sub_dir.name)
            if not m:
                continue
            subject_id = f"{code}-sub{m.group(1)}"
            files = sorted(sub_dir.glob("*.mat"))
            combined = []
            individual_train = []
            testing = []
            other = []
            for p in files:
                low = p.name.lower()
                if "dummy" in low or low.startswith("cal_sig") or low.startswith("param"):
                    skipped.append({"path": str(p.relative_to(repo_root)),
                                    "reason": "aux/dummy/param"})
                    continue
                if re.search(r"_training\.mat$", low):
                    combined.append(p)
                elif re.search(r"_training\d+\.mat$", low):
                    individual_train.append(p)
                elif re.search(r"_testing\d+\.mat$", low):
                    testing.append(p)
                else:
                    other.append(p)
            for p in other:
                skipped.append({"path": str(p.relative_to(repo_root)),
                                "reason": "unrecognized .mat name"})

            chosen_train = []
            kind_by_path = {}
            if code == "TV":
                chosen_train = individual_train
                for p in combined:
                    skipped.append({"path": str(p.relative_to(repo_root)),
                                    "reason": "TV combined training duplicate"})
            elif code in ("DL", "EL", "AC"):
                if combined:
                    chosen_train = combined
                    for p in individual_train:
                        skipped.append({"path": str(p.relative_to(repo_root)),
                                        "reason": "individual training duplicate of combined"})
                else:
                    chosen_train = individual_train
            else:
                for p in individual_train + combined:
                    skipped.append({"path": str(p.relative_to(repo_root)),
                                    "reason": "unexpected training file"})

            for p in chosen_train:
                kind_by_path[p] = "combined_train" if re.search(r"_training\.mat$", p.name.lower()) else "train"
            for p in testing:
                kind_by_path[p] = "test"

            for p in sorted(kind_by_path, key=lambda x: x.name):
                rel = p.relative_to(repo_root)
                stem = rel.with_suffix("").as_posix().replace("/", "-")
                selected.append({
                    "path": str(rel),
                    "experiment": code,
                    "subject_id": subject_id,
                    "session_id": f"ses-{stem}",
                    "kind": kind_by_path[p],
                    "n_channels": n_ch,
                    "source_key": str(p.resolve()),
                })
    return selected, skipped


def scan_selection(repo_root):
    selected, skipped = select_files(repo_root)
    log(f"selected {len(selected)} candidate .mat files; skipped {len(skipped)} aux/duplicate")
    entries = []
    rejected = []
    by_kind = {}
    for i, ent in enumerate(selected, 1):
        p = repo_root / ent["path"]
        fld, shape_cls, err = _whosmat_signal(p)
        if err:
            rejected.append({**ent, "reason": err})
            continue
        shape, cls = shape_cls
        n_ch = ent["n_channels"]
        if shape[0] == n_ch and shape[1] > 0:
            n_samples = shape[1]
        elif shape[1] == n_ch and shape[0] > 0:
            n_samples = shape[0]
        else:
            rejected.append({**ent, "reason": f"shape {shape} incompatible with {n_ch}ch"})
            continue
        dur = n_samples / SFREQ
        eligible = dur + 1e-9 >= CONSTRAINTS["min_record_seconds"]
        e = {**ent, "field": fld, "shape": list(shape), "mat_class": cls,
             "n_samples": n_samples, "duration_s": round(dur, 3),
             "eligible": eligible}
        if not eligible:
            e["reason"] = "record_too_short"
            rejected.append(e)
        else:
            entries.append(e)
            by_kind[ent["kind"]] = by_kind.get(ent["kind"], 0) + 1
        if i % 500 == 0:
            log(f"  scanned {i}/{len(selected)} (eligible {len(entries)})")
    summary = {
        "dataset_id": DS,
        "sfreq": SFREQ,
        "min_record_seconds": CONSTRAINTS["min_record_seconds"],
        "selected_candidates": len(selected),
        "eligible": len(entries),
        "ineligible_or_rejected": len(rejected),
        "eligible_by_kind": by_kind,
        "skipped": skipped,
        "rejected": rejected,
        "eligible_entries": entries,
    }
    STAGING_LOG.parent.mkdir(parents=True, exist_ok=True)
    tmp = STAGING_LOG.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, STAGING_LOG)
    log(f"selection scanned: eligible {len(entries)}, rejected/short {len(rejected)}; by_kind={by_kind}")
    return summary


def load_signal(path, entry):
    import numpy as np
    from scipy.io import loadmat
    d = loadmat(str(path), variable_names=[entry["field"]], squeeze_me=True)
    if entry["field"] not in d:
        raise ValueError(f"field {entry['field']} missing after loadmat")
    arr = np.asarray(d[entry["field"]])
    n_ch = entry["n_channels"]
    if arr.ndim != 2:
        raise ValueError(f"signal ndim={arr.ndim}, expected 2")
    if arr.shape[0] != n_ch:
        if arr.shape[1] == n_ch:
            arr = arr.T
        else:
            raise ValueError(f"shape {arr.shape} incompatible with {n_ch} channels")
    if arr.shape[0] != n_ch:
        raise ValueError(f"channel axis mismatch {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite samples")
    is_integer = bool(np.all(arr == np.rint(arr)))
    scale = 0.1 if is_integer else 1.0
    sig_uv = np.ascontiguousarray(arr.astype(np.float32, copy=False) * np.float32(scale),
                                  dtype=np.float32)
    return sig_uv, scale, is_integer


def build_record_generator(entries, repo_root, stats):
    for ent in entries:
        if B.free_bytes() < B.DISK_RESERVE_BYTES:
            raise RuntimeError(f"disk guard free {B.free_bytes()/1e9:.1f}GB")
        p = repo_root / ent["path"]
        sig_uv, scale, is_integer = load_signal(p, ent)
        exp = ent["experiment"]
        expected_int = exp != "TV"
        if is_integer != expected_int:
            stats["unexpected_scale"].append({
                "path": ent["path"], "is_integer": is_integer, "scale": scale,
                "expected_integer": expected_int,
            })
        key = f"{ent['subject_id']}:{'int' if is_integer else 'float'}"
        stats["by_exp_scale"][key] = stats["by_exp_scale"].get(key, 0) + 1
        stats["files_loaded"] += 1
        stats["samples_total"] += int(sig_uv.shape[1])
        ch_names = dict((code, names) for _, code, _, names in EXPS)[exp]
        if exp == "AC":
            ch_names = CH_25
        else:
            ch_names = CH_31
        yield SourceRecord(
            signal=sig_uv,
            channel_names=ch_names,
            sfreq=SFREQ,
            dataset_id=DS,
            subject_id=ent["subject_id"],
            session_id=ent["session_id"],
            reference_type="unknown",
            coords=None,
            source_key=ent["source_key"],
        )


def run_ingest(summary):
    root = B.CORPUS / DS
    if root.exists():
        shutil.rmtree(root)
    entries = summary["eligible_entries"]
    if not entries:
        raise RuntimeError("no eligible Lee2024 recordings")
    corpus = {"val_fraction": 0.05, "val_subjects": [], "continue_on_error": True,
              "root_dir": str(root)}
    spec = {"name": DS, "dataset_id": DS, "kind": "source", "split": "by_subject",
            "reference_type": "unknown", "units": "uV", "coords": "montage"}
    writer = ShardWriter(root_dir=root, config=PROTOCOL, max_shard_bytes=256 * 1024**2,
                         manifest_format="parquet", heldout_datasets=expand_heldout(B.HELDOUT),
                         heldout_subject_ids=frozenset(), skip_heldout=True)
    report = {"root_dir": str(root), "status": "ok", "sources": [], "errors": [],
              "counts": {}, "selection": {
                  "selected_candidates": summary["selected_candidates"],
                  "eligible": summary["eligible"],
                  "ineligible_or_rejected": summary["ineligible_or_rejected"],
                  "eligible_by_kind": summary["eligible_by_kind"],
                  "skipped_aux_or_duplicate": len(summary["skipped"]),
                  "note": "only >=15s eligible recordings were passed to ingest_records; shorter blocks are protocol-excluded",
              }}
    stats = {"by_exp_scale": {}, "unexpected_scale": [], "files_loaded": 0, "samples_total": 0}
    t0 = time.time()
    fatal = None
    try:
        gen = build_record_generator(entries, REPO_DIR, stats)
        ingest_records(gen, writer, source_name=DS, spec=spec, corpus=corpus,
                       constraints=CONSTRAINTS, report=report)
    except Exception as e:
        fatal = e
        log(f"FATAL {type(e).__name__}: {str(e)[:300]}")
        report["status"] = "partial"
        report["errors"].append({"source": DS, "error": f"{type(e).__name__}: {e}"})
    finally:
        try:
            meta = writer.finalize()
        except Exception as e:
            log(f"finalize failed {e}")
            meta = {"counts": {}}
    verified = None
    if not fatal:
        try:
            verified = verify_shard_corpus(root)
        except Exception as e:
            log(f"verify failed {e}")
    counts = meta.get("counts", {})
    errors = report.get("errors", [])
    vcounts = (verified or {}).get("counts", {}) if isinstance(verified, dict) else {}
    ok = (not fatal and counts.get("recordings", 0) > 0 and counts.get("windows", 0) > 0
          and len(errors) == 0 and vcounts.get("windows") == counts.get("windows"))
    report["counts"] = counts
    report["verified"] = verified
    report["meta"] = meta
    report["scale_summary"] = stats
    report["status"] = "ok" if ok else ("partial" if fatal else "fail")
    (root / "ingest_report.json").write_text(json.dumps(report, indent=2, default=str))
    entry = {"ds": DS, "status": "ok" if ok else "fail",
             "recordings": counts.get("recordings", 0),
             "windows": counts.get("windows", 0), "shards": counts.get("shards", 0),
             "by_split": counts.get("by_split", {}), "by_bucket": counts.get("by_bucket", {}),
             "n_errors": len(errors), "verified_windows": vcounts.get("windows", 0),
             "corpus_gb": B.corpus_bytes(DS) / 1e9,
             "minutes": (time.time() - t0) / 60,
             "sample_errors": [str(e.get("error", ""))[:160] for e in errors[:5]]}
    B.record_result(entry)
    log(f"DONE {'OK' if ok else 'FAIL'} rec={entry['recordings']} win={entry['windows']} "
        f"shards={entry['shards']} corpus={entry['corpus_gb']:.2f}GB errors={len(errors)} "
        f"files_loaded={stats['files_loaded']}")
    return 0 if ok else 1


def main():
    args = sys.argv[1:]
    ensure_repo()
    if "--scan-only" in args:
        scan_selection(REPO_DIR)
        return 0
    if STAGING_LOG.exists() and "--rescan" not in args:
        summary = json.loads(STAGING_LOG.read_text())
        log(f"using existing selection manifest: eligible={summary.get('eligible')}")
    else:
        summary = scan_selection(REPO_DIR)
    if "--select-only" in args:
        return 0
    return run_ingest(summary)


if __name__ == "__main__":
    sys.exit(main())

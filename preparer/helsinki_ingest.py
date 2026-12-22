#!/usr/bin/env python3
"""Helsinki neonatal EEG (Zenodo 2547147) ingest from local downloaded EDFs.

79 newborns, one .edf each (eegN.edf -> subject eegN, no leakage). 21ch = 19 EEG
('EEG X-Ref' names, coords_from_names normalizes them + T3-T6 aliases) + ECG EKG
+ Resp Effort (excluded). 256Hz. 19ch sits exactly at the >=19 gate (borderline).
Canary on eeg18.edf passed: 7 rec / 243 win / 0 err.
"""
import json, shutil, sys, time
from pathlib import Path
sys.path.insert(0, "/home/debian/data/eeg_work")
import batch as B
from neobert.eeg.sources import iter_mne_records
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
SUBJECT_REGEX = r"(?P<subject>eeg\d+)"
DS = "helsinki"
SRC = B.WORK / "stream_staging/helsinki"
EXCLUDE = ["ECG EKG", "ECG EKG-REF", "Resp Effort", "Resp Effort-REF"]

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def main():
    root = B.CORPUS / DS
    if root.exists():
        shutil.rmtree(root)
    edfs = sorted(SRC.glob("*.edf"))
    log(f"found {len(edfs)} edf in {SRC}")
    if not edfs:
        log("no edf files yet; abort"); sys.exit(2)
    corpus = {"val_fraction": 0.05, "val_subjects": [], "continue_on_error": True, "root_dir": str(root)}
    spec = {"name": DS, "dataset_id": DS, "kind": "mne", "subject_regex": SUBJECT_REGEX,
            "split": "by_subject", "reference_type": "unknown", "units": "uV",
            "coords": "montage", "chunk_seconds": 600.0, "exclude_channels": EXCLUDE}
    writer = ShardWriter(root_dir=root, config=PROTOCOL, max_shard_bytes=2 * 1024**3,
                         manifest_format="parquet", heldout_datasets=expand_heldout(B.HELDOUT),
                         heldout_subject_ids=frozenset(), skip_heldout=True)
    report = {"root_dir": str(root), "status": "ok", "sources": [], "errors": [], "counts": {}}
    t0 = time.time(); n = 0; fatal = None
    try:
        for f in edfs:
            if B.free_bytes() < B.DISK_RESERVE_BYTES:
                raise RuntimeError(f"disk guard free {B.free_bytes()/1e9:.1f}GB")
            records = iter_mne_records([str(f)], dataset_id=DS, subject_regex=SUBJECT_REGEX,
                                       reference_type="unknown", units="uV", coords=True,
                                       chunk_seconds=600.0, exclude_channels=EXCLUDE)
            ingest_records(records, writer, source_name=DS, spec=spec, corpus=corpus,
                           constraints=CONSTRAINTS, report=report)
            n += 1
            if n % 10 == 0:
                log(f"{n}/{len(edfs)} rec, free {B.free_bytes()/1e9:.1f}GB, {(time.time()-t0)/60:.1f}min")
    except Exception as e:
        fatal = e
        log(f"FATAL {type(e).__name__}: {str(e)[:200]}")
        report["status"] = "partial"
        report["errors"].append({"source": DS, "error": f"{type(e).__name__}: {e}"})
    finally:
        try:
            meta = writer.finalize()
        except Exception as e:
            log(f"finalize failed {e}"); meta = {"counts": {}}
    verified = None
    if not fatal:
        try:
            verified = verify_shard_corpus(root)
        except Exception as e:
            log(f"verify failed {e}")
    counts = meta.get("counts", {}); errors = report.get("errors", [])
    vcounts = (verified or {}).get("counts", {}) if isinstance(verified, dict) else {}
    ok = (not fatal and counts.get("recordings", 0) > 0 and counts.get("windows", 0) > 0
          and len(errors) == 0 and vcounts.get("windows") == counts.get("windows"))
    report["counts"] = counts; report["verified"] = verified; report["meta"] = meta
    (root / "ingest_report.json").write_text(json.dumps(report, indent=2, default=str))
    entry = {"ds": DS, "status": "ok" if ok else "fail", "recordings": counts.get("recordings", 0),
             "windows": counts.get("windows", 0), "shards": counts.get("shards", 0),
             "by_split": counts.get("by_split", {}), "by_bucket": counts.get("by_bucket", {}),
             "n_errors": len(errors), "verified_windows": vcounts.get("windows", 0),
             "corpus_gb": B.corpus_bytes(DS) / 1e9, "minutes": (time.time() - t0) / 60,
             "sample_errors": [str(e.get("error", ""))[:160] for e in errors[:5]]}
    B.record_result(entry)
    log(f"DONE {'OK' if ok else 'FAIL'} rec={entry['recordings']} win={entry['windows']} "
        f"corpus={entry['corpus_gb']:.2f}GB errors={len(errors)}")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()

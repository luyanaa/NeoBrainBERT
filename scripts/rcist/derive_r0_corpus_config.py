"""Build a static-corpus ingest YAML for R0 from whatever mirror files
the PhysioNet fetcher has landed.  Subject-level val split; EEGMMIDB
probe-heldout subjects excluded through heldout_subject_ids (belt-and-braces
on top of the acquire-time whitelist).
"""
import sys
import yaml
from pathlib import Path

PROBE_HELDOUT = [1, 3, 5, 19, 26, 28, 29, 34, 38, 39, 47, 51, 56, 57, 62,
                 80, 82, 84, 86, 104, 109]

def enumerate_files(root, pattern="**/*.edf"):
    base = Path(root)
    return sorted(str(p) for p in base.glob(pattern) if p.is_file())

def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "data/rcist/static"
    # The R0 static corpus is built from the parallel fetcher's mirror —
    # NEVER from the streaming producer's raw/ directory, which is the
    # starvation test's deliberately-slow acquisition path.
    mirror = sys.argv[3] if len(sys.argv) > 3 else "data/rcist/mirror"
    eegmat = enumerate_files(f"{mirror}/eegmat")
    eegmmidb = enumerate_files(f"{mirror}/eegmmidb")
    sources = []
    if eegmat:
        sources.append({
            "name": "eegmat", "dataset_id": "eegmat", "kind": "mne",
            "subject_regex": r"^(?P<subject>Subject[0-9]+)_",
            "reference_type": "unknown",
            "paths": eegmat, "split": "by_subject",
        })
    if eegmmidb:
        sources.append({
            "name": "eegmmidb", "dataset_id": "eegmmidb", "kind": "mne",
            "subject_regex": r"^(?P<subject>S[0-9]+)R",
            "reference_type": "unknown",
            "paths": eegmmidb, "split": "by_subject",
        })
    cfg = {
        "corpus": {
            "root_dir": root,
            "manifest_format": "parquet",
            "max_shard_bytes": 128 * 1024**2,
            "val_fraction": 0.10,
            "val_subjects": [],
            "heldout_datasets": [],
            "heldout_subject_ids": [f"S{s:03d}" for s in PROBE_HELDOUT],
            "skip_heldout": True,
            "continue_on_error": True,
            "verify": True,
            "constraints": {
                "min_channels": 19, "min_sfreq": 160.0, "min_record_seconds": 15.0,
            },
            "preprocess": {
                "target_sfreq": 256.0,
                "window_seconds": 15.0,
                "window_stride_seconds": 15.0,
            },
        },
        "sources": sources,
    }
    out = sys.argv[2] if len(sys.argv) > 2 else "conf/eeg_rcist_r0_corpus.yaml"
    yaml.safe_dump(cfg, open(out, "w"), sort_keys=False)
    print(f"written {out}: eegmat={len(eegmat)} files, eegmmidb={len(eegmmidb)} files")

if __name__ == "__main__":
    main()

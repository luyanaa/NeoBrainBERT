#!/usr/bin/env python3
"""BIDS / non-NEMAR raw -> NeoBrainBERT corpus ingest driver.

For datasets whose coords resolve via standard 10-20 names (coords_mode=names,
the pipeline canonical frame -> consistent with rest of corpus) OR via a BIDS
electrodes.tsv montage (coords_mode=montage).

Reuses proven blocks: _read_mne_raw / _record_from_mne_raw / ingest_records /
ShardWriter(256MB) / verify_shard_corpus.

Usage:
  python bids_ingest.py --ds liu2024 --src mirrors/liu2024/extracted --ext .edf \
      --exclude CPz,HEOL,HEOR --coords names --max-files 2   # canary
"""
import json, re, shutil, sys, time, argparse
from pathlib import Path
sys.path.insert(0, "/home/debian/data/eeg_work")
import batch as B
from neobert.eeg.sources import _read_mne_raw, _record_from_mne_raw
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


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_electrodes_tsv(path):
    """Parse BIDS electrodes.tsv -> {name: (x,y,z)}."""
    import csv
    pos = {}
    with open(path) as f:
        rdr = csv.DictReader(f, delimiter="\t")
        for row in rdr:
            nm = row.get("name", "").strip()
            try:
                pos[nm] = (float(row["X"]), float(row["Y"]), float(row["Z"]))
            except Exception:
                continue
    return pos


def build_records(files, DS, exclude, subject_regex, coords_mode, electrodes_pos,
                  units, frame_xform):
    """Yield SourceRecord per file. coords_mode: 'names' (canonical) or 'montage'."""
    import mne
    import numpy as np
    for f in files:
        path = Path(f)
        raw = _read_mne_raw(path)
        # drop empty/whitespace-named channels (invalid, unresolvable)
        empty = [c for c in raw.ch_names if not str(c).strip()]
        if empty:
            raw.drop_channels(empty)
        # subject id from path
        subj = None
        m = re.search(subject_regex, str(path))
        if m:
            subj = m.group("subject") if "subject" in (m.groupdict() or {}) else m.group(0)
        if coords_mode == "montage" and electrodes_pos:
            ch_pos = {}
            for nm in raw.ch_names:
                if nm in electrodes_pos:
                    x, y, z = electrodes_pos[nm]
                    if frame_xform == "mne2canonical":  # (x=front,y=left,z=up)->(x=right,y=front,z=up)
                        x, y, z = -y, x, z
                    ch_pos[nm] = (x, y, z)
            if ch_pos:
                mont = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
                raw.set_montage(mont, on_missing="ignore", verbose="ERROR")
        yield _record_from_mne_raw(
            raw, path, dataset_id=DS, subject_id=subj, reference_type="unknown",
            mne_units=units, exclude_channels=exclude, coords=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--src", required=True, help="dir containing extracted raw files")
    ap.add_argument("--ext", required=True)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--coords", default="names", choices=["names", "montage"])
    ap.add_argument("--electrodes", default="", help="electrodes.tsv for montage mode")
    ap.add_argument("--frame-xform", default="", choices=["", "mne2canonical"])
    ap.add_argument("--units", default="uV")
    ap.add_argument("--subject-regex", default=r"(?P<subject>sub-[A-Za-z0-9]+)")
    ap.add_argument("--max-files", type=int, default=0)
    args = ap.parse_args()

    DS = args.ds
    ext = args.ext if args.ext.startswith(".") else "." + args.ext
    exclude = [c for c in args.exclude.split(",") if c != ""]  # keep non-empty; empty-name ch dropped separately
    src = Path(args.src)
    root = B.CORPUS / DS
    electrodes_pos = load_electrodes_tsv(args.electrodes) if args.electrodes else None

    files = sorted([p for p in src.rglob(f"*{ext}") if "derivatives" not in str(p)])
    if args.max_files:
        files = files[: args.max_files]
    log(f"{DS}: found {len(files)} {ext} files under {src}")
    if not files:
        log("NO FILES -> fail"); sys.exit(1)

    if root.exists():
        shutil.rmtree(root)
    corpus = {"val_fraction": 0.05, "val_subjects": [], "continue_on_error": True, "root_dir": str(root)}
    spec = {"name": DS, "dataset_id": DS, "kind": "mne", "subject_regex": args.subject_regex,
            "split": "by_subject", "reference_type": "unknown", "units": args.units,
            "coords": args.coords, "exclude_channels": exclude}
    writer = ShardWriter(root_dir=root, config=PROTOCOL, max_shard_bytes=256 * 1024**2,
                         manifest_format="parquet", heldout_datasets=expand_heldout(B.HELDOUT),
                         heldout_subject_ids=frozenset(), skip_heldout=True)
    report = {"root_dir": str(root), "status": "ok", "sources": [], "errors": [], "counts": {}}
    t0 = time.time(); fatal = None; n = 0
    try:
        records = build_records(files, DS, exclude, args.subject_regex, args.coords,
                                electrodes_pos, args.units, args.frame_xform)
        # wrap with progress + disk guard
        def guarded():
            nonlocal n
            for rec in records:
                if B.free_bytes() < B.DISK_RESERVE_BYTES:
                    raise RuntimeError(f"disk guard free {B.free_bytes()/1e9:.1f}GB")
                n += 1
                if n % 20 == 0:
                    log(f"{n}/{len(files)} rec, free {B.free_bytes()/1e9:.1f}GB, {(time.time()-t0)/60:.1f}min")
                yield rec
        ingest_records(guarded(), writer, source_name=DS, spec=spec, corpus=corpus,
                       constraints=CONSTRAINTS, report=report)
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

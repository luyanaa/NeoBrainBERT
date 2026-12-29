#!/usr/bin/env python3
"""Local-file ingest driver: same pipeline core as moabb_ingest.py but reads
raw files already on disk (no download). Built for OpenMIIR (.fif via torrent)
and reusable for any local raw collection.

  python local_ingest.py --ds openmiir --src-dir mirrors/openmiir/OpenMIIR/data \
      --ext .fif --subject-regex '(?P<subject>P[0-9]+)' --exclude STI014

Identical PROTOCOL / CONSTRAINTS / ShardWriter / verify / report format as
moabb_ingest.py so downstream upload+cleanup works unchanged.
"""
import json, re, shutil, sys, time, argparse
from pathlib import Path

import batch as B
from neobert.eeg.sources import iter_mne_records
from neobert.eeg.ingest import ingest_records
from neobert.eeg.shards import ShardWriter, verify_shard_corpus
from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.benchmark import expand_heldout
from neobert.eeg.data import coords_from_names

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


def probe_file(f0, ext, allow_file_montage=False):
    """Read first raw file with MNE; return (nch, sfreq, ch_names, unresolved).

    With allow_file_montage=True, a file carrying a valid montage (finite
    positions for every channel, e.g. BIDS electrodes.tsv-derived) passes the
    coords gate via its file montage instead of name resolution — the gate
    explicitly accepts BIDS electrodes.tsv as a strict coords source.
    """
    import mne
    mne.set_log_level("ERROR")
    try:
        if ext == ".vhdr":
            raw = mne.io.read_raw_brainvision(str(f0), preload=False, verbose=False)
        elif ext == ".edf":
            raw = mne.io.read_raw_edf(str(f0), preload=False, verbose=False)
        elif ext == ".bdf":
            raw = mne.io.read_raw_bdf(str(f0), preload=False, verbose=False)
        elif ext == ".gdf":
            raw = mne.io.read_raw_gdf(str(f0), preload=False, verbose=False)
        elif ext == ".cnt":
            raw = mne.io.read_raw_cnt(str(f0), preload=False, verbose=False)
        elif ext == ".set":
            raw = mne.io.read_raw_eeglab(str(f0), preload=False, verbose=False)
        elif ext == ".fif":
            raw = mne.io.read_raw_fif(str(f0), preload=False, verbose=False)
        else:
            return None
        ch = list(raw.ch_names)
        sf = float(raw.info["sfreq"])
        if allow_file_montage:
            import numpy as np
            mont = raw.get_montage()
            if mont is not None:
                pos = mont.get_positions().get("ch_pos", {})
                missing = [nm for nm in ch if nm not in pos
                           or not np.isfinite(np.asarray(pos[nm], dtype=float)).all()
                           or float(np.linalg.norm(pos[nm])) == 0.0]
                if not missing:
                    log(f"  coords gate: PASS via file montage ({len(ch)}ch measured positions)")
                    return len(ch), sf, ch, []
                log(f"  file montage incomplete ({len(missing)} ch missing positions), falling back to name resolution")
        unresolved = []
        for nm in ch:
            try:
                coords_from_names([nm], strict=True, normalize=False)
            except Exception:
                unresolved.append(nm)
        return len(ch), sf, ch, unresolved
    except Exception as e:
        log(f"probe read failed {f0.name}: {type(e).__name__} {str(e)[:120]}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--src-dir", required=True, help="directory containing raw files (searched recursively)")
    ap.add_argument("--ext", required=True, help="raw file extension e.g. .fif .edf .bdf")
    ap.add_argument("--subject-regex", default=r"(?P<subject>sub-[A-Za-z0-9]+)")
    ap.add_argument("--exclude", default="", help="comma-separated channels to exclude")
    ap.add_argument("--units", default="uV")
    ap.add_argument("--max-files", type=int, default=0, help="canary: cap number of files")
    ap.add_argument("--allow-file-montage", action="store_true",
                    help="coords gate accepts file-carried montage (BIDS electrodes.tsv-derived)")
    ap.add_argument("--template-coords", action="store_true",
                    help="resolve coords strictly from standard channel names, ignoring file-carried montage")
    ap.add_argument("--session-from-stem", action="store_true",
                    help="derive a unique per-file session id from the path relative to src-dir")
    args = ap.parse_args()

    DS = args.ds
    ext = args.ext if args.ext.startswith(".") else "." + args.ext
    exclude = [c for c in args.exclude.split(",") if c]
    root = B.CORPUS / DS
    src_dir = Path(args.src_dir)

    files = sorted([p for p in src_dir.rglob(f"*{ext}")
                    if "derivatives" not in str(p) and "sourcedata" not in str(p)])
    if args.max_files:
        files = files[: args.max_files]
    log(f"found {len(files)} raw {ext} files under {src_dir}")
    if not files:
        log("NO FILES -> fail"); sys.exit(1)

    # probe first file: channel names + coords gate (same auto-exclude policy as moabb_ingest)
    pr = probe_file(files[0], ext, allow_file_montage=args.allow_file_montage and not args.template_coords)
    if pr:
        nch, sf, ch, unresolved = pr
        log(f"PROBE {files[0].name}: nch={nch} sfreq={sf}")
        log(f"  ch_names={ch}")
        log(f"  unresolved(coords gate)={unresolved}")
        if unresolved:
            threshold = max(4, int(0.25 * nch))
            # BUGFIX 2026-12-23: names already declared via --exclude must not
            # count toward the escalate threshold (Lee2021Mobile_ERP aborted with
            # exit=2 despite passing all 18 unresolvable names in --exclude).
            unresolved = [u for u in unresolved if u not in exclude]
            if len(unresolved) <= threshold:
                exclude = sorted(set(exclude) | set(unresolved))
                log(f"  AUTO-EXCLUDE {len(unresolved)} unresolved non-template/aux channel(s) (threshold {threshold}): {unresolved}")
                log(f"  -> effective exclude_channels={exclude}")
            else:
                log(f"  ESCALATE: {len(unresolved)}/{nch} channels unresolvable (>{threshold}) - abort for user review: {unresolved}")
                sys.exit(2)
    else:
        log("PROBE failed (will rely on ingest errors)")

    if root.exists():
        shutil.rmtree(root)

    corpus = {"val_fraction": 0.05, "val_subjects": [], "continue_on_error": True, "root_dir": str(root)}
    spec = {"name": DS, "dataset_id": DS, "kind": "mne", "subject_regex": args.subject_regex,
            "split": "by_subject", "reference_type": "unknown", "units": args.units,
            "coords": "montage", "chunk_seconds": 600.0, "exclude_channels": exclude}
    writer = ShardWriter(root_dir=root, config=PROTOCOL, max_shard_bytes=256 * 1024**2,
                         manifest_format="parquet", heldout_datasets=expand_heldout(B.HELDOUT),
                         heldout_subject_ids=frozenset(), skip_heldout=True)
    report = {"root_dir": str(root), "status": "ok", "sources": [], "errors": [], "counts": {}}
    t0 = time.time(); n = 0; fatal = None
    try:
        for f in files:
            if B.free_bytes() < B.DISK_RESERVE_BYTES:
                raise RuntimeError(f"disk guard free {B.free_bytes()/1e9:.1f}GB")
            file_session = (f.relative_to(src_dir).with_suffix("").as_posix().replace("/", "-")
                            if args.session_from_stem else None)
            records = iter_mne_records([str(f)], dataset_id=DS, subject_regex=args.subject_regex,
                                       session_id=file_session,
                                       reference_type="unknown", units=args.units, coords=not args.template_coords,
                                       chunk_seconds=600.0, exclude_channels=exclude)
            ingest_records(records, writer, source_name=DS, spec=spec, corpus=corpus,
                           constraints=CONSTRAINTS, report=report)
            n += 1
            log(f"{n}/{len(files)} rec, free {B.free_bytes()/1e9:.1f}GB, {(time.time()-t0)/60:.1f}min")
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

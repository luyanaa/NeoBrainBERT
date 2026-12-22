#!/usr/bin/env python3
"""Generalized NEMAR BIDS -> NeoBrainBERT corpus ingest driver for MOABB candidates.

Reuses the proven kaya_ingest.py path: iter_mne_records -> ingest_records -> ShardWriter.
Parameterized by dataset so one driver serves all continuous-raw MOABB candidates.

Usage:
  python moabb_ingest.py --ds speier2017 --nemar nm000259 --ext .vhdr \
      [--exclude CB1,CB2] [--units uV] [--max-files N] [--no-download]

Formats: .vhdr (BrainVision, fixes sidecar refs), .edf/.bdf/.gdf/.cnt/.set/.fif (single-file).
Subject regex default extracts BIDS sub-XXX from path.
"""
import json, re, shutil, sys, time, zipfile, argparse, urllib.request
from pathlib import Path
sys.path.insert(0, "/home/debian/data/eeg_work")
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
SUBJECT_REGEX = r"(?P<subject>sub-[A-Za-z0-9]+)"
UA = {"User-Agent": "moabb-ingest/1.0 (research)"}

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def nemar_latest(ds):
    req = urllib.request.Request(f"https://data.nemar.org/{ds}/", headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())["latest"]

def download(url, dest, retries=3):
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(retries):
        try:
            log(f"downloading {url} -> {dest.name} ...")
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f, 1024 * 1024)
            log(f"downloaded {dest.stat().st_size/1e9:.2f}GB")
            return dest
        except Exception as e:
            log(f"  attempt {i+1} failed: {type(e).__name__} {str(e)[:80]}")
            time.sleep(3)
    raise RuntimeError(f"download failed {url}")

def fix_vhdr_refs(vh: Path):
    txt = vh.read_text(encoding="utf-8", errors="replace")
    d = vh.parent
    eegs = [p.name for p in d.glob("*.eeg")]
    vmrks = [p.name for p in d.glob("*.vmrk")]
    changed = False
    m = re.search(r"^DataFile\s*=\s*(\S+)", txt, re.M)
    if m and eegs and m.group(1) not in eegs:
        txt = re.sub(r"^DataFile\s*=\s*\S+", f"DataFile={eegs[0]}", txt, flags=re.M); changed = True
    m = re.search(r"^MarkerFile\s*=\s*(\S+)", txt, re.M)
    if m and vmrks and m.group(1) not in vmrks:
        txt = re.sub(r"^MarkerFile\s*=\s*\S+", f"MarkerFile={vmrks[0]}", txt, flags=re.M); changed = True
    if changed:
        vh.write_text(txt, encoding="utf-8")
    return changed

def probe_file(f0, ext):
    """Read first raw file with MNE; return (nch, sfreq, ch_names, unresolved)."""
    import mne
    mne.set_log_level("ERROR")
    try:
        if ext == ".vhdr":
            fix_vhdr_refs(f0)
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
    ap.add_argument("--nemar", required=True)
    ap.add_argument("--ext", required=True, help="raw file extension e.g. .vhdr .bdf .cnt .set")
    ap.add_argument("--exclude", default="", help="comma-separated channels to exclude")
    ap.add_argument("--units", default="uV")
    ap.add_argument("--max-files", type=int, default=0, help="canary: cap number of files")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    DS = args.ds
    ext = args.ext if args.ext.startswith(".") else "." + args.ext
    exclude = [c for c in args.exclude.split(",") if c]
    root = B.CORPUS / DS
    mirror_dir = B.WORK / "mirrors" / DS
    EXTRACT = B.WORK / "stream_staging" / DS / "extracted"

    # download
    if not args.no_download:
        ver = nemar_latest(args.nemar)
        zip_path = mirror_dir / f"{args.nemar}_{ver}.zip"
        if not zip_path.exists():
            download(f"https://data.nemar.org/{args.nemar}/{ver}.zip", zip_path)
    else:
        zips = sorted(mirror_dir.glob("*.zip"))
        zip_path = zips[0]
    log(f"zip = {zip_path}")

    if root.exists():
        shutil.rmtree(root)
    if EXTRACT.exists():
        shutil.rmtree(EXTRACT)
    EXTRACT.mkdir(parents=True)
    log("extracting ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(EXTRACT)

    files = sorted([p for p in EXTRACT.rglob(f"*{ext}") if "derivatives" not in str(p)])
    if args.max_files:
        files = files[: args.max_files]
    log(f"found {len(files)} raw {ext} files")
    if not files:
        log("NO FILES -> fail"); sys.exit(1)

    # probe first file: channel names + coords gate
    pr = probe_file(files[0], ext)
    if pr:
        nch, sf, ch, unresolved = pr
        log(f"PROBE {files[0].name}: nch={nch} sfreq={sf}")
        log(f"  ch_names={ch}")
        log(f"  unresolved(coords gate)={unresolved}")
        # auto-add unresolved to exclude if user didn't specify
        if unresolved and not exclude:
            log(f"  NOTE: unresolved channels present; will be rejected by coords gate unless excluded: {unresolved}")
    else:
        log("PROBE failed (will rely on ingest errors)")

    corpus = {"val_fraction": 0.05, "val_subjects": [], "continue_on_error": True, "root_dir": str(root)}
    spec = {"name": DS, "dataset_id": DS, "kind": "mne", "subject_regex": SUBJECT_REGEX,
            "split": "by_subject", "reference_type": "unknown", "units": args.units,
            "coords": "montage", "chunk_seconds": 600.0, "exclude_channels": exclude}
    writer = ShardWriter(root_dir=root, config=PROTOCOL, max_shard_bytes=2 * 1024**3,
                         manifest_format="parquet", heldout_datasets=expand_heldout(B.HELDOUT),
                         heldout_subject_ids=frozenset(), skip_heldout=True)
    report = {"root_dir": str(root), "status": "ok", "sources": [], "errors": [], "counts": {}}
    t0 = time.time(); n = 0; fatal = None
    try:
        for f in files:
            if B.free_bytes() < B.DISK_RESERVE_BYTES:
                raise RuntimeError(f"disk guard free {B.free_bytes()/1e9:.1f}GB")
            if ext == ".vhdr":
                fix_vhdr_refs(f)
            records = iter_mne_records([str(f)], dataset_id=DS, subject_regex=SUBJECT_REGEX,
                                       reference_type="unknown", units=args.units, coords=True,
                                       chunk_seconds=600.0, exclude_channels=exclude)
            ingest_records(records, writer, source_name=DS, spec=spec, corpus=corpus,
                           constraints=CONSTRAINTS, report=report)
            n += 1
            if n % 20 == 0:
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
    if ok:
        shutil.rmtree(EXTRACT, ignore_errors=True)
        try:
            zip_path.unlink()
        except Exception:
            pass
        log("cleaned extracted + zip")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()

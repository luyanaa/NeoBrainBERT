#!/usr/bin/env python3
"""ChineseEEG-2 multi-zip streaming ingest with provided CapTrak coordinate injection.

For each subject zip (scidb http_zip): enumerate BrainVision members via remote_zip,
read the session-matched electrodes.tsv -> MNE montage (match by channel NAME),
per run: download .vhdr/.eeg/.vmrk member -> read raw -> set_montage -> save FIF ->
iter_mne_records(coords=True) -> ingest_records -> shared ShardWriter. Delete run
files after each run (streaming, disk-safe). Coords are the dataset's OWN measured
CapTrak positions (not fabricated).

Usage:
  python chineseeeg2_ingest.py [--max-runs N] [--zips sub-01,sub-02] [--out corpus/chineseeeg2]
"""
import argparse, csv, json, shutil, sys, time
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
sys.path.insert(0, str(WORK))
sys.path.insert(0, "/home/debian/data/NeoBrainBERT")

import batch as B
from zip_cd import compute_http_zip_config
from neobert.eeg.remote_zip import zip_index, download_member
from neobert.eeg.sources import iter_mne_records
from neobert.eeg.ingest import ingest_records
from neobert.eeg.shards import ShardWriter, verify_shard_corpus
from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.benchmark import expand_heldout
import mne, mne.channels as mc
import warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)

PROTOCOL = PreprocessConfig(
    target_sfreq=256.0, bandpass=(0.5, 45.0), highpass_before_resample=0.5,
    notch_freqs=(50.0, 60.0), notch_q=30.0, filter_order=4,
    window_seconds=15.0, window_stride_seconds=15.0, max_abs_uv=500.0,
    min_std_uv=0.1, max_constant_frac=0.20, min_valid_channel_frac=0.50,
    min_valid_channels=8, allow_sparse=False,
)
CONSTRAINTS = {"min_channels": 19, "max_channels": 256,
               "min_sfreq": 200.0, "min_record_seconds": 15.0}
SUBJECT_REGEX = r"(sub-[A-Za-z0-9]+)"
STAGING = WORK / "stream_staging" / "chineseeeg2"

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def load_links():
    links = [l.strip() for l in (WORK / "chineseeeg2_links.txt").read_text().splitlines() if l.strip()]
    out = []
    for u in links:
        import re
        fid = re.search(r"fileId=([0-9a-f]+)", u).group(1)
        out.append((fid, u))
    return out

def head_size(url):
    import urllib.request, re
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=40) as r:
        cr = r.headers.get("Content-Range", "")
        cd = r.headers.get("Content-Disposition", "")
        size = int(re.search(r"/(\d+)", cr).group(1))
        fn = re.search(r"filename=([^;]+)", cd).group(1)
        return size, fn

def parse_electrodes(path):
    ch_pos = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            name = (row.get("name") or "").strip()
            try:
                ch_pos[name] = (float(row["x"]), float(row["y"]), float(row["z"]))
            except Exception:
                pass
    return ch_pos

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-runs", type=int, default=None)
    ap.add_argument("--zips", type=str, default=None, help="comma list of sub-XX to include")
    ap.add_argument("--out", type=str, default=str(B.CORPUS / "chineseeeg2"))
    args = ap.parse_args()

    root = Path(args.out)
    if root.exists():
        shutil.rmtree(root)
    if STAGING.exists():
        shutil.rmtree(STAGING)
    STAGING.mkdir(parents=True)

    links = load_links()
    # resolve filename + size for each link
    zips = []
    for fid, u in links:
        size, fn = head_size(u)
        subj = fn.replace(".zip", "")
        zips.append({"fid": fid, "url": u, "size": size, "subj": subj})
        log(f"zip {subj}: {size/1e9:.2f}GB")
    if args.zips:
        keep = set(args.zips.split(","))
        zips = [z for z in zips if z["subj"] in keep]
    log(f"{len(zips)} zips selected")

    corpus = {"val_fraction": 0.05, "val_subjects": [], "continue_on_error": True, "root_dir": str(root)}
    writer = ShardWriter(root_dir=root, config=PROTOCOL, max_shard_bytes=2 * 1024**3,
                         manifest_format="parquet", heldout_datasets=expand_heldout(B.HELDOUT),
                         heldout_subject_ids=frozenset(), skip_heldout=True)
    report = {"root_dir": str(root), "status": "ok", "sources": [], "errors": [], "counts": {}}
    stats = {"runs": 0, "bytes": 0}
    t0 = time.time()
    fatal = None
    try:
        for z in zips:
            subj = z["subj"]
            log(f"=== {subj} ({z['size']/1e9:.2f}GB) ===")
            cfg = compute_http_zip_config(z["url"], z["size"])
            acq = dict(cfg); acq["timeout"] = 90
            entries = zip_index(acq)
            # group members by run stem (…_eeg.vhdr)
            runs = {}
            elec_by_session = {}
            for e in entries:
                rp = e["relpath"]
                if rp.endswith("electrodes.tsv"):
                    ses = rp.split("/")[1]
                    elec_by_session[ses] = e
                elif rp.endswith("_eeg.vhdr"):
                    stem = rp[:-len("_eeg.vhdr")]
                    runs.setdefault(stem, {})["vhdr"] = e
                elif rp.endswith("_eeg.eeg"):
                    stem = rp[:-len("_eeg.eeg")]
                    runs.setdefault(stem, {})["eeg"] = e
                elif rp.endswith("_eeg.vmrk"):
                    stem = rp[:-len("_eeg.vmrk")]
                    runs.setdefault(stem, {})["vmrk"] = e
            log(f"{subj}: {len(runs)} runs, {len(elec_by_session)} electrode files")
            # cache montages per session
            montages = {}
            for stem in sorted(runs):
                if args.max_runs and stats["runs"] >= args.max_runs:
                    break
                parts = runs[stem]
                if not all(k in parts for k in ("vhdr", "eeg", "vmrk")):
                    log(f"  skip incomplete run {stem}"); continue
                ses = stem.split("/")[1]
                if ses not in montages:
                    ee = elec_by_session.get(ses)
                    if ee is None:
                        log(f"  no electrodes.tsv for {ses}; skip"); continue
                    edest = STAGING / f"elec_{subj}_{ses}.tsv"
                    if not edest.exists():
                        download_member(ee, edest, timeout=60)
                    montages[ses] = mc.make_dig_montage(ch_pos=parse_electrodes(edest), coord_frame="head")
                montage = montages[ses]
                run_dir = STAGING / subj / Path(stem).name
                run_dir.mkdir(parents=True, exist_ok=True)
                try:
                    for k in ("vhdr", "eeg", "vmrk"):
                        e = parts[k]
                        dest = run_dir / Path(e["relpath"]).name
                        if not (dest.exists() and dest.stat().st_size == e["size"]):
                            download_member(e, dest, timeout=180)
                        stats["bytes"] += e["size"]
                    vhdr = run_dir / Path(parts["vhdr"]["relpath"]).name
                    raw = mne.io.read_raw_brainvision(str(vhdr), preload=False, verbose="ERROR")
                    raw.set_montage(montage, match_case=False, on_missing="ignore")
                    fif = run_dir / (Path(stem).name + ".fif")
                    raw.save(str(fif), overwrite=True, verbose="ERROR")
                    del raw
                    spec = {"name": "chineseeeg2", "dataset_id": "chineseeeg2", "kind": "mne",
                            "subject_regex": SUBJECT_REGEX, "split": "by_subject",
                            "reference_type": "unknown", "units": "uV", "coords": "montage",
                            "chunk_seconds": 600.0, "exclude_channels": []}
                    records = iter_mne_records([str(fif)], dataset_id="chineseeeg2",
                                               subject_regex=SUBJECT_REGEX, reference_type="unknown",
                                               units="uV", coords=True, chunk_seconds=600.0,
                                               exclude_channels=[])
                    ingest_records(records, writer, source_name="chineseeeg2", spec=spec,
                                   corpus=corpus, constraints=CONSTRAINTS, report=report)
                    stats["runs"] += 1
                    if stats["runs"] % 10 == 0:
                        log(f"  {stats['runs']} runs, {stats['bytes']/1e9:.1f}GB, free {B.free_bytes()/1e9:.1f}GB, {(time.time()-t0)/60:.1f}min")
                except Exception as e:
                    report["errors"].append({"run": stem, "error": f"{type(e).__name__}: {str(e)[:160]}"})
                    log(f"  RUN ERR {Path(stem).name}: {type(e).__name__} {str(e)[:120]}")
                finally:
                    shutil.rmtree(run_dir, ignore_errors=True)
                if args.max_runs and stats["runs"] >= args.max_runs:
                    break
            if args.max_runs and stats["runs"] >= args.max_runs:
                break
    except Exception as e:
        fatal = e
        log(f"FATAL {type(e).__name__}: {str(e)[:200]}")
        report["status"] = "partial"
    finally:
        try:
            meta = writer.finalize()
        except Exception as e:
            log(f"finalize failed: {e}"); meta = {"counts": {}}
        shutil.rmtree(STAGING, ignore_errors=True)

    verified = None
    if not fatal:
        try:
            verified = verify_shard_corpus(root)
        except Exception as e:
            log(f"verify failed: {e}")
    counts = meta.get("counts", {})
    errors = report.get("errors", [])
    vcounts = (verified or {}).get("counts", {}) if isinstance(verified, dict) else {}
    ok = (not fatal and counts.get("recordings", 0) > 0 and counts.get("windows", 0) > 0
          and len(errors) == 0 and vcounts.get("windows") == counts.get("windows"))
    report["counts"] = counts; report["verified"] = verified; report["meta"] = meta
    (root / "ingest_report.json").write_text(json.dumps(report, indent=2, default=str))
    entry = {"ds": root.name, "status": "ok" if ok else "fail_stream", "streaming": True,
             "recordings": counts.get("recordings", 0), "windows": counts.get("windows", 0),
             "shards": counts.get("shards", 0), "n_errors": len(errors),
             "verified_windows": vcounts.get("windows", 0),
             "raw_gb": stats["bytes"] / 1e9, "corpus_gb": B.corpus_bytes(root.name) / 1e9,
             "runs": stats["runs"], "minutes": (time.time() - t0) / 60,
             "sample_errors": [str(e.get("error", ""))[:160] for e in errors[:5]]}
    B.record_result(entry)
    log(f"DONE {'OK' if ok else 'FAIL'} runs={stats['runs']} rec={entry['recordings']} win={entry['windows']} "
        f"corpus={entry['corpus_gb']:.2f}GB errors={len(errors)}")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()

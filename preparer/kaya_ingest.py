#!/usr/bin/env python3
"""Kaya (NEMAR nm001695) ingest from local extracted BrainVision BIDS.

21ch@200Hz continuous BrainVision; coords_from_names(strict) resolves ALL 21
(incl A1/A2 earlobe refs + T3/T4/T5/T6 old aliases) -> no coord injection needed.
Reuses proven iter_mne_records -> ingest_records -> ShardWriter path.
Defensively rewrites vhdr DataFile/MarkerFile if they reference non-local names
(LEMON-style quirk) before MNE reads the triplet.
"""
import json, re, shutil, sys, time, zipfile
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
SUBJECT_REGEX = r"(?P<subject>sub-[A-Za-z0-9]+)"
DS = "kaya"
ZIP = B.WORK / "mirrors/kaya/nm001695_v1.0.2.zip"
EXTRACT = B.WORK / "stream_staging/kaya/extracted"

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def fix_vhdr_refs(vh: Path):
    """Ensure DataFile/MarkerFile point to files actually present in vh's dir."""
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

def main():
    root = B.CORPUS / DS
    if root.exists():
        shutil.rmtree(root)
    if EXTRACT.exists():
        shutil.rmtree(EXTRACT)
    EXTRACT.mkdir(parents=True)
    log("extracting zip ...")
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(EXTRACT)
    vhdrs = sorted([p for p in EXTRACT.rglob("*.vhdr") if "derivatives" not in str(p)])
    log(f"found {len(vhdrs)} raw vhdr")
    # probe first vhdr
    if vhdrs:
        v0 = vhdrs[0]
        fix_vhdr_refs(v0)
        txt = v0.read_text(encoding="utf-8", errors="replace")
        nc = re.search(r"NumberOfChannels\s*=\s*(\d+)", txt)
        si = re.search(r"SamplingInterval\s*=\s*(\d+)", txt)
        names = re.findall(r"Ch\d+\s*=\s*([^,]+),", txt)
        log(f"PROBE {v0.name}: nch={nc.group(1) if nc else '?'} "
            f"sfreq={round(1e6/int(si.group(1)),1) if si else '?'} names={names}")
    corpus = {"val_fraction": 0.05, "val_subjects": [], "continue_on_error": True, "root_dir": str(root)}
    spec = {"name": DS, "dataset_id": DS, "kind": "mne", "subject_regex": SUBJECT_REGEX,
            "split": "by_subject", "reference_type": "unknown", "units": "uV",
            "coords": "montage", "chunk_seconds": 600.0, "exclude_channels": []}
    writer = ShardWriter(root_dir=root, config=PROTOCOL, max_shard_bytes=2 * 1024**3,
                         manifest_format="parquet", heldout_datasets=expand_heldout(B.HELDOUT),
                         heldout_subject_ids=frozenset(), skip_heldout=True)
    report = {"root_dir": str(root), "status": "ok", "sources": [], "errors": [], "counts": {}}
    t0 = time.time(); n = 0; fatal = None
    try:
        for vh in vhdrs:
            if B.free_bytes() < B.DISK_RESERVE_BYTES:
                raise RuntimeError(f"disk guard free {B.free_bytes()/1e9:.1f}GB")
            fix_vhdr_refs(vh)
            records = iter_mne_records([str(vh)], dataset_id=DS, subject_regex=SUBJECT_REGEX,
                                       reference_type="unknown", units="uV", coords=True,
                                       chunk_seconds=600.0, exclude_channels=[])
            ingest_records(records, writer, source_name=DS, spec=spec, corpus=corpus,
                           constraints=CONSTRAINTS, report=report)
            n += 1
            if n % 20 == 0:
                log(f"{n}/{len(vhdrs)} rec, free {B.free_bytes()/1e9:.1f}GB, {(time.time()-t0)/60:.1f}min")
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
            ZIP.unlink()
        except Exception:
            pass
        log("cleaned extracted + zip")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()

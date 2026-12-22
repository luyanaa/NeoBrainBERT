#!/usr/bin/env python3
"""LEMON raw BrainVision streaming ingest from fcp-indi S3 (fetch->process->delete per subject).

LEMON EEG lives on fcp-indi (not OpenNeuro): ds000221 is fMRI-only. The raw resting-state
BrainVision triplets are under EEG_Raw_BIDS_ID/sub-XXXXXX/RSEEG/. The preprocessed .set
files are 100 Hz (below the 200 Hz min_sfreq gate) so only the raw .eeg path is eligible.

Verified by probe (sub-032301):
  62 ch = 61 standard 10-10 names (ALL resolve via coords_from_names strict=True)
  + VEOG. SamplingInterval=400us -> 2500 Hz (>=200 eligible). Resolution 0.1 uV, unit uV.
  VEOG is NOT caught by neobert's _AUXILIARY_CHANNEL regex (anchored ^eog), so it is
  excluded explicitly here. BrainVision carries no montage -> _mne_montage_coords returns
  None -> strict name resolution at shard write (same path as ds004621, proven).

LEMON quirk: each .vhdr internally references a DIFFERENT subject's DataFile/MarkerFile
(e.g. sub-032301.vhdr says DataFile=sub-010002.eeg). We rewrite those two header lines to
the actual downloaded local filenames before MNE reads the triplet.

Disk footprint: ONE subject triplet (~315 MB .eeg + tiny .vhdr/.vmrk) at a time plus
corpus growth. Raw deleted immediately after each subject is ingested.

Usage: python lemon_stream.py [max_subjects]
"""
import json
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/home/debian/data/eeg_work")
import batch as B
import boto3
from botocore import UNSIGNED
from botocore.config import Config

from neobert.eeg.sources import iter_mne_records
from neobert.eeg.ingest import ingest_records
from neobert.eeg.shards import ShardWriter, verify_shard_corpus
from neobert.eeg.benchmark import expand_heldout
from stream_ingest import PROTOCOL, CONSTRAINTS, SUBJECT_REGEX

BUCKET = "fcp-indi"
PREFIX = "data/Projects/INDI/MPI-LEMON/EEG_MPILMBB_LEMON/EEG_Raw_BIDS_ID/"
DS = "lemon"
EXCLUDE = ["VEOG"]  # only non-10-10 channel in the raw montage


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def list_subjects(client):
    """Return [(subject, vhdr_key, eeg_key, vmrk_key, eeg_size)] sorted by subject."""
    by_sub = {}
    token = None
    while True:
        kw = dict(Bucket=BUCKET, Prefix=PREFIX, MaxKeys=1000)
        if token:
            kw["ContinuationToken"] = token
        r = client.list_objects_v2(**kw)
        for o in r.get("Contents", []):
            k = o["Key"]
            rel = k[len(PREFIX):]
            parts = rel.split("/")
            if len(parts) < 3 or not parts[0].startswith("sub-"):
                continue
            sub = parts[0]
            fn = parts[-1]
            ext = fn.rsplit(".", 1)[-1].lower()
            if ext not in ("vhdr", "eeg", "vmrk"):
                continue
            slot = by_sub.setdefault(sub, {})
            slot[ext] = (k, o["Size"])
        if not r.get("IsTruncated"):
            break
        token = r.get("NextContinuationToken")
    out = []
    for sub in sorted(by_sub):
        slot = by_sub[sub]
        if "vhdr" in slot and "eeg" in slot and "vmrk" in slot:
            out.append((sub, slot["vhdr"][0], slot["eeg"][0], slot["vmrk"][0], slot["eeg"][1]))
        else:
            log(f"lemon: skip {sub} incomplete triplet keys={sorted(slot)}")
    return out


def download(key, dest):
    url = f"https://s3.amazonaws.com/{BUCKET}/{key}"
    req = urllib.request.Request(url, headers={"User-Agent": "eeg-batch/1.0"})
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as fh:
        shutil.copyfileobj(r, fh, 1024 * 1024)


def fix_vhdr(vhdr_path, eeg_name, vmrk_name):
    txt = vhdr_path.read_text(errors="replace")
    txt = re.sub(r"(?m)^DataFile=.*$", f"DataFile={eeg_name}", txt)
    txt = re.sub(r"(?m)^MarkerFile=.*$", f"MarkerFile={vmrk_name}", txt)
    vhdr_path.write_text(txt)


def main():
    max_subj = int(sys.argv[1]) if len(sys.argv) > 1 else None
    root = B.CORPUS / DS
    staging = B.WORK / "stream_staging" / DS
    if root.exists():
        shutil.rmtree(root)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    client = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    subjects = list_subjects(client)
    total = len(subjects)
    if max_subj:
        subjects = subjects[:max_subj]
    log(f"lemon: {total} complete triplets censused, streaming {len(subjects)}")

    spec = {"name": DS, "dataset_id": DS, "kind": "mne",
            "subject_regex": SUBJECT_REGEX, "split": "by_subject",
            "reference_type": "unknown", "units": "uV", "coords": "montage",
            "chunk_seconds": 600.0, "exclude_channels": list(EXCLUDE)}
    corpus = {"val_fraction": 0.05, "val_subjects": [], "continue_on_error": True,
              "root_dir": str(root)}

    writer = ShardWriter(
        root_dir=root, config=PROTOCOL, max_shard_bytes=2 * 1024**3,
        manifest_format="parquet",
        heldout_datasets=expand_heldout(B.HELDOUT),
        heldout_subject_ids=frozenset(), skip_heldout=True)
    report = {"root_dir": str(root), "status": "ok", "sources": [], "errors": [],
              "counts": {}, "heldout_datasets": sorted(expand_heldout(B.HELDOUT))}
    stats = {"bundles": 0, "bytes_fetched": 0}
    t0 = time.time()
    fatal = None
    try:
        for sub, vhdr_k, eeg_k, vmrk_k, eeg_size in subjects:
            if B.free_bytes() < B.DISK_RESERVE_BYTES:
                raise RuntimeError(f"disk guard: free {B.free_bytes()/1e9:.1f}GB")
            sub_dir = staging / sub
            sub_dir.mkdir(parents=True, exist_ok=True)
            vhdr_p = sub_dir / Path(vhdr_k).name
            eeg_p = sub_dir / Path(eeg_k).name
            vmrk_p = sub_dir / Path(vmrk_k).name
            download(vhdr_k, vhdr_p)
            download(vmrk_k, vmrk_p)
            download(eeg_k, eeg_p)
            stats["bytes_fetched"] += eeg_size + vhdr_p.stat().st_size + vmrk_p.stat().st_size
            fix_vhdr(vhdr_p, eeg_p.name, vmrk_p.name)
            records = iter_mne_records(
                [vhdr_p], dataset_id=DS, subject_regex=SUBJECT_REGEX,
                reference_type="unknown", units="uV", coords=True,
                chunk_seconds=600.0, exclude_channels=EXCLUDE)
            ingest_records(records, writer, source_name=DS, spec=spec,
                           corpus=corpus, constraints=CONSTRAINTS, report=report)
            shutil.rmtree(sub_dir, ignore_errors=True)  # 边删：处理完立即删原始文件
            stats["bundles"] += 1
            if stats["bundles"] % 20 == 0 or stats["bundles"] == len(subjects):
                el = time.time() - t0
                log(f"lemon: {stats['bundles']}/{len(subjects)} subj, "
                    f"{stats['bytes_fetched']/1e9:.1f}GB fetched, "
                    f"free {B.free_bytes()/1e9:.1f}GB, {el/60:.1f}min")
    except Exception as e:
        fatal = e
        log(f"lemon: FATAL {type(e).__name__}: {str(e)[:200]}")
        report["status"] = "partial"
        report["errors"].append({"source": DS, "error": f"{type(e).__name__}: {e}"})
    finally:
        try:
            meta = writer.finalize()
        except Exception as e:
            log(f"lemon: finalize failed: {str(e)[:150]}")
            meta = {"counts": {}}
        shutil.rmtree(staging, ignore_errors=True)

    verified = None
    if not fatal:
        try:
            verified = verify_shard_corpus(root)
        except Exception as e:
            log(f"lemon: verify failed: {str(e)[:150]}")
    counts = meta.get("counts", {})
    errors = report.get("errors", [])
    vcounts = (verified or {}).get("counts", {}) if isinstance(verified, dict) else {}
    ok = (not fatal and counts.get("recordings", 0) > 0 and counts.get("windows", 0) > 0
          and len(errors) == 0 and vcounts.get("windows") == counts.get("windows"))
    report["counts"] = counts
    report["verified"] = verified
    report["meta"] = meta
    (root / "ingest_report.json").write_text(json.dumps(report, indent=2, default=str))

    entry = {"ds": DS, "status": "ok" if ok else "fail_stream", "streaming": True,
             "recordings": counts.get("recordings", 0), "windows": counts.get("windows", 0),
             "shards": counts.get("shards", 0), "by_split": counts.get("by_split", {}),
             "by_bucket": counts.get("by_bucket", {}), "n_errors": len(errors),
             "verified_windows": vcounts.get("windows", 0),
             "raw_gb": stats["bytes_fetched"] / 1e9,
             "corpus_gb": B.corpus_bytes(DS) / 1e9,
             "bundles": stats["bundles"], "minutes": (time.time() - t0) / 60,
             "excluded_channels": list(EXCLUDE),
             "mirror_deleted": True,
             "sample_errors": [str(e.get("error", ""))[:200] for e in errors[:5]]}
    B.record_result(entry)
    log(f"lemon: {'OK' if ok else 'FAIL'} rec={entry['recordings']} win={entry['windows']} "
        f"corpus={entry['corpus_gb']:.2f}GB fetched={entry['raw_gb']:.1f}GB "
        f"peak-raw<=one-subject errors={len(errors)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

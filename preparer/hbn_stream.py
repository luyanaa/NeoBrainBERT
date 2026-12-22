#!/usr/bin/env python3
"""HBN (Healthy Brain Network) streaming ingest — EGI 128ch -> 61ch 10-10 via
HydroCel GSN montage + average reference + spherical-spline interpolation.

User-prescribed method (2026-12-21): the HBN .set files use EGI E1..E128 (+Cz)
numbering, which resolves 0% in neobert's 10-10 coordinate table. Instead of a
hand mapping, we mount the standard MNE GSN-HydroCel-129 montage (whose channel
names E1..E128+Cz exactly match HBN), CAR, then spherical-spline interpolate onto
a 61-channel standard_1020 subset. Validated on ds005510 probe
(sub-NDARCR594JN0_task-DiaryOfAWimpyKid_eeg.set): 129/129 coords assigned,
interpolate_to -> 61ch names==target, all resolve via coords_from_names strict.

Pipeline per file (streaming, fetch->prep->ingest->delete):
  download .set (+ .fdt sidecar if present) from OpenNeuro S3
  -> read_raw_eeglab -> set_montage(GSN-HydroCel-129/128)
  -> bad-ch detection (median+6*MAD or std<5uV) -> interpolate_bads
  -> set_eeg_reference('average')   (spline is reference-sensitive)
  -> interpolate_to(61ch 10-10 target, method='spline', origin='auto')
  -> save temp FIF -> iter_mne_records(reference_type='average', coords=True)
  -> ingest_records -> delete raw + FIF

Reference_type 'average': data CAR'd on 129ch before interpolation; Layer-2
apply_reference('average') re-references to the final 61ch mean (standard
treatment for 'average'-declared sources; same as ds003626).

Usage: python hbn_stream.py <ds> [max_files]     e.g. python hbn_stream.py ds005510 2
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

import mne
import numpy as np
import warnings
import logging
warnings.filterwarnings('ignore')
logging.disable(logging.CRITICAL)

from neobert.eeg.sources import iter_mne_records
from neobert.eeg.ingest import ingest_records
from neobert.eeg.shards import ShardWriter, verify_shard_corpus
from neobert.eeg.benchmark import expand_heldout
from stream_ingest import PROTOCOL, CONSTRAINTS, SUBJECT_REGEX

BUCKET = "openneuro.org"
TARGET_CHS = ['Fp1', 'Fpz', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8',
              'F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6', 'F8',
              'FT7', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'FT8',
              'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8',
              'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'TP8',
              'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8',
              'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2']

_GSN = {}
_TM = None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_gsn(n_ch):
    name = "GSN-HydroCel-129" if n_ch == 129 else "GSN-HydroCel-128"
    if name not in _GSN:
        _GSN[name] = mne.channels.make_standard_montage(name)
    return _GSN[name]


def get_target_montage():
    global _TM
    if _TM is None:
        std = mne.channels.make_standard_montage('standard_1020')
        p = std.get_positions()
        _TM = mne.channels.make_dig_montage(
            ch_pos={c: p['ch_pos'][c] for c in TARGET_CHS},
            nasion=p['nasion'], lpa=p['lpa'], rpa=p['rpa'],
            coord_frame=p['coord_frame'])
    return _TM


def list_set_files(client, ds):
    """Return [(rel_key, size)] for top-level .set files (skip derivatives/sourcedata)."""
    out = []
    token = None
    while True:
        kw = dict(Bucket=BUCKET, Prefix=f"{ds}/", MaxKeys=1000)
        if token:
            kw["ContinuationToken"] = token
        r = client.list_objects_v2(**kw)
        for o in r.get("Contents", []):
            k = o["Key"]
            rel = k[len(ds) + 1:]
            low = rel.lower()
            if any(t in low.split("/") for t in ("derivatives", "sourcedata")):
                continue
            if low.endswith(".set"):
                out.append((rel, o["Size"]))
        if not r.get("IsTruncated"):
            break
        token = r.get("NextContinuationToken")
    out.sort(key=lambda x: x[1])
    return out


def download(ds, rel, dest):
    url = f"https://s3.amazonaws.com/{BUCKET}/{ds}/{rel}"
    req = urllib.request.Request(url, headers={"User-Agent": "eeg-batch/1.0"})
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as fh:
        shutil.copyfileobj(r, fh, 1024 * 1024)


def prep_to_fif(set_path, fif_path):
    """EGI .set -> 61ch 10-10 FIF via HydroCel montage + CAR + spline interpolation."""
    raw = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose='ERROR')
    raw.set_montage(get_gsn(len(raw.ch_names)), match_case=False,
                    on_missing='warn', verbose='ERROR')
    d = raw.get_data(units='uV')
    stds = d.std(axis=1)
    del d
    med = float(np.median(stds))
    mad = float(np.median(np.abs(stds - med)))
    thresh = med + 6 * mad
    bads = [raw.ch_names[j] for j in range(len(stds))
            if stds[j] > thresh or stds[j] < 5.0]
    raw.info['bads'] = bads
    if bads:
        raw.interpolate_bads(reset_bads=True, verbose='ERROR')
    raw.set_eeg_reference('average', projection=False, verbose='ERROR')
    raw61 = raw.interpolate_to(get_target_montage(), origin='auto', method='spline')
    raw61.save(str(fif_path), overwrite=True, verbose='ERROR')
    n_bads = len(bads)
    del raw, raw61, stds
    return n_bads


def main():
    ds = sys.argv[1]
    max_files = int(sys.argv[2]) if len(sys.argv) > 2 else None
    root = B.CORPUS / ds
    staging = B.WORK / "stream_staging" / ds
    if root.exists():
        shutil.rmtree(root)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    client = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    files = list_set_files(client, ds)
    total = len(files)
    if max_files:
        files = files[:max_files]
    log(f"{ds}: {total} .set files censused, streaming {len(files)}")

    spec = {"name": ds, "dataset_id": ds, "kind": "mne",
            "subject_regex": SUBJECT_REGEX, "split": "by_subject",
            "reference_type": "average", "units": "uV", "coords": "montage",
            "chunk_seconds": 600.0, "exclude_channels": []}
    corpus = {"val_fraction": 0.05, "val_subjects": [], "continue_on_error": True,
              "root_dir": str(root)}

    writer = ShardWriter(
        root_dir=root, config=PROTOCOL, max_shard_bytes=2 * 1024**3,
        manifest_format="parquet",
        heldout_datasets=expand_heldout(B.HELDOUT),
        heldout_subject_ids=frozenset(), skip_heldout=True)
    report = {"root_dir": str(root), "status": "ok", "sources": [], "errors": [],
              "counts": {}, "heldout_datasets": sorted(expand_heldout(B.HELDOUT))}
    stats = {"bundles": 0, "bytes_fetched": 0, "total_bads": 0}
    t0 = time.time()
    fatal = None
    try:
        for rel, size in files:
            if B.free_bytes() < B.DISK_RESERVE_BYTES:
                raise RuntimeError(f"disk guard: free {B.free_bytes()/1e9:.1f}GB")
            stem = Path(rel).with_suffix("")
            set_p = staging / Path(rel).name
            fdt_rel = str(stem) + ".fdt"
            fdt_p = staging / Path(fdt_rel).name
            fif_p = staging / (Path(rel).stem + ".fif")
            download(ds, rel, set_p)
            stats["bytes_fetched"] += size
            # optional .fdt sidecar (some .set reference external data)
            try:
                head = client.head_object(Bucket=BUCKET, Key=f"{ds}/{fdt_rel}")
                download(ds, fdt_rel, fdt_p)
                stats["bytes_fetched"] += head["ContentLength"]
            except Exception:
                pass
            n_bads = prep_to_fif(set_p, fif_p)
            stats["total_bads"] += n_bads
            # remove raw set/fdt now that FIF staging exists
            set_p.unlink(missing_ok=True)
            fdt_p.unlink(missing_ok=True)
            records = iter_mne_records(
                [fif_p], dataset_id=ds, subject_regex=SUBJECT_REGEX,
                reference_type="average", units="uV", coords=True,
                chunk_seconds=600.0)
            ingest_records(records, writer, source_name=ds, spec=spec,
                           corpus=corpus, constraints=CONSTRAINTS, report=report)
            fif_p.unlink(missing_ok=True)  # 边删：处理完立即删
            stats["bundles"] += 1
            if stats["bundles"] % 20 == 0 or stats["bundles"] == len(files):
                el = time.time() - t0
                log(f"{ds}: {stats['bundles']}/{len(files)} files, "
                    f"{stats['bytes_fetched']/1e9:.1f}GB fetched, bads={stats['total_bads']}, "
                    f"free {B.free_bytes()/1e9:.1f}GB, {el/60:.1f}min")
    except Exception as e:
        fatal = e
        log(f"{ds}: FATAL {type(e).__name__}: {str(e)[:200]}")
        report["status"] = "partial"
        report["errors"].append({"source": ds, "error": f"{type(e).__name__}: {e}"})
    finally:
        try:
            meta = writer.finalize()
        except Exception as e:
            log(f"{ds}: finalize failed: {str(e)[:150]}")
            meta = {"counts": {}}
        shutil.rmtree(staging, ignore_errors=True)

    verified = None
    if not fatal:
        try:
            verified = verify_shard_corpus(root)
        except Exception as e:
            log(f"{ds}: verify failed: {str(e)[:150]}")
    counts = meta.get("counts", {})
    errors = report.get("errors", [])
    vcounts = (verified or {}).get("counts", {}) if isinstance(verified, dict) else {}
    ok = (not fatal and counts.get("recordings", 0) > 0 and counts.get("windows", 0) > 0
          and len(errors) == 0 and vcounts.get("windows") == counts.get("windows"))
    report["counts"] = counts
    report["verified"] = verified
    report["meta"] = meta
    (root / "ingest_report.json").write_text(json.dumps(report, indent=2, default=str))

    entry = {"ds": ds, "status": "ok" if ok else "fail_stream", "streaming": True,
             "recordings": counts.get("recordings", 0), "windows": counts.get("windows", 0),
             "shards": counts.get("shards", 0), "by_split": counts.get("by_split", {}),
             "by_bucket": counts.get("by_bucket", {}), "n_errors": len(errors),
             "verified_windows": vcounts.get("windows", 0),
             "raw_gb": stats["bytes_fetched"] / 1e9,
             "corpus_gb": B.corpus_bytes(ds) / 1e9,
             "bundles": stats["bundles"], "minutes": (time.time() - t0) / 60,
             "preprocess": "EGI 129ch -> GSN-HydroCel-129 montage -> bad-ch interpolate "
                           "-> CAR -> spherical-spline to 61ch 10-10 (user-prescribed 2026-12-21)",
             "reference_type": "average",
             "mirror_deleted": True,
             "sample_errors": [str(e.get("error", ""))[:200] for e in errors[:5]]}
    B.record_result(entry)
    log(f"{ds}: {'OK' if ok else 'FAIL'} rec={entry['recordings']} win={entry['windows']} "
        f"corpus={entry['corpus_gb']:.2f}GB fetched={entry['raw_gb']:.1f}GB "
        f"peak-raw<=one-file errors={len(errors)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

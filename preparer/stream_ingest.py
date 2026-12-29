#!/usr/bin/env python3
"""Streaming ingest for 50GB+ datasets: fetch -> process -> delete per recording.

Reuses NeoBrainBERT project primitives end-to-end so the output corpus is
byte-format identical to the mirror-path corpora:
  enumerate_recordings (acquire.py)  — S3 index + bundle grouping (primary+sidecars)
  acquire_recording (acquire.py)     — verified download (size/etag/md5) into bundle dir
  iter_mne_records (sources.py)      — same MNE source adapter as mirror path
  ingest_records (ingest.py)         — constraint gates, held-out, subject-level split
  ShardWriter (shards.py)            — same Layer-2 shard format (int16, B0-B3, 15s@256Hz)
  verify_shard_corpus (shards.py)    — structural verification

Disk footprint: ONE recording bundle at a time (typically 5-100 MB) plus corpus
growth — a 150 GB dataset never holds more than ~one recording of raw on disk.

Usage:
  python stream_ingest.py ds005385 .edf .edf [--max-files N] [--exclude NAME ...]
  python stream_ingest.py ds003825 .set .set .fdt   # sidecars listed after read suffix
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/debian/data/eeg_work")
import batch as B

from neobert.eeg.acquire import enumerate_recordings, acquire_recording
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

# Non-EEG / trigger channels that name-based picking keeps but the strict coords
# gate rejects. The auto-probe misses these because MNE types them non-EEG (stim/eog)
# so the probe's type-based pick drops them before the coords check, while the real
# ingest's name-based pick (exclude list given) keeps them. Always exclude explicitly.
ALWAYS_EXCLUDE = ["Trigger", "EKG", "EMG", "ECG", "VEO", "HEO", "EOG", "STI", "STI014"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def probe_unknown_electrodes(ds, read_suffix, sidecar_suffixes, sample=3):
    """Download the smallest few primary files; return sorted unknown electrode names.

    Cheap pre-flight so the streaming pass does not reject every record on
    strict coordinate resolution (the TDBrain failure mode).
    """
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    client = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    primaries = []
    for page in client.get_paginator("list_objects_v2").paginate(
            Bucket="openneuro.org", Prefix=f"{ds}/"):
        for o in page.get("Contents", []):
            k = o["Key"]
            rel = k[len(ds) + 1:]
            low = rel.lower()
            if any(t in low.split("/") for t in ("derivatives", "sourcedata")):
                continue
            if low.endswith(read_suffix) and not low.endswith((".vmrk", ".eeg", ".fdt")):
                primaries.append((o["Size"], rel))
    primaries.sort()
    probe_dir = B.WORK / "stream_staging" / f"{ds}_probe"
    if probe_dir.exists():
        shutil.rmtree(probe_dir)
    probe_dir.mkdir(parents=True)
    unknown = set()
    tested = 0
    for size, rel in primaries[:sample]:
        dest = probe_dir / Path(rel).name
        url = f"https://s3.amazonaws.com/openneuro.org/{ds}/{rel}"
        log(f"probe: fetching {rel} ({size/1e6:.1f}MB)")
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "eeg-batch/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:
            shutil.copyfileobj(r, fh, 1024 * 1024)
        # sidecars next to the primary (same stem)
        stem = str(Path(rel).with_suffix(""))
        for sfx in sidecar_suffixes:
            srel = stem + sfx
            try:
                head = client.head_object(Bucket="openneuro.org", Key=f"{ds}/{srel}")
            except Exception:
                continue
            sdest = probe_dir / Path(srel).name
            if sdest.exists():
                continue
            log(f"probe: fetching sidecar {srel} ({head['ContentLength']/1e6:.1f}MB)")
            req = urllib.request.Request(f"https://s3.amazonaws.com/openneuro.org/{ds}/{srel}",
                                         headers={"User-Agent": "eeg-batch/1.0"})
            with urllib.request.urlopen(req, timeout=300) as r, open(sdest, "wb") as fh:
                shutil.copyfileobj(r, fh, 1024 * 1024)
        try:
            recs = list(iter_mne_records([dest], dataset_id=ds,
                        subject_regex=SUBJECT_REGEX, reference_type="unknown",
                        units="uV", coords=True, chunk_seconds=600.0))
            for rec in recs:
                try:
                    coords_from_names(rec.channel_names, strict=True, normalize=False)
                except ValueError as e:
                    import re
                    m = re.search(r"unknown electrode names: ([^;]+);", str(e))
                    if m:
                        unknown.update(n.strip() for n in m.group(1).split(","))
            tested += 1
        except Exception as e:
            log(f"probe: {Path(rel).name} failed: {str(e)[:120]}")
    shutil.rmtree(probe_dir, ignore_errors=True)
    log(f"probe: tested {tested} files, unknown electrodes: {sorted(unknown)}")
    return sorted(unknown)


def stream_dataset(ds, read_suffix, sidecar_suffixes, exclude_channels=(),
                   max_files=None, extra_exclude=()):
    root = B.CORPUS / ds
    staging = B.WORK / "stream_staging" / ds
    if root.exists():
        shutil.rmtree(root)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    mirror_suffixes = [read_suffix] + list(sidecar_suffixes)
    spec = {
        "name": ds, "dataset_id": ds, "kind": "mne",
        "subject_regex": SUBJECT_REGEX, "split": "by_subject",
        "reference_type": "unknown", "units": "uV", "coords": "montage",
        "chunk_seconds": 600.0,
        "exclude_channels": list(exclude_channels) + list(extra_exclude),
        "acquire": {"kind": "openneuro", "dataset_id": ds, "mode": "streaming",
                    "mirror_dir": str(staging), "suffixes": mirror_suffixes},
    }
    if max_files:
        spec["acquire"]["max_files"] = max_files
    corpus = {"val_fraction": 0.05, "val_subjects": [], "continue_on_error": True,
              "root_dir": str(root)}

    # pre-flight probe for unknown electrodes (skip if exclusions given)
    if not exclude_channels and not extra_exclude:
        unknown = probe_unknown_electrodes(ds, read_suffix, sidecar_suffixes)
        if unknown:
            log(f"{ds}: pre-excluding probed unknown electrodes: {unknown}")
            spec["exclude_channels"] = unknown
    # always merge non-EEG/trigger channels (see ALWAYS_EXCLUDE comment)
    spec["exclude_channels"] = sorted(set(spec["exclude_channels"]) | set(ALWAYS_EXCLUDE))
    log(f"{ds}: effective exclude_channels ({len(spec['exclude_channels'])}): {spec['exclude_channels']}")

    writer = ShardWriter(
        root_dir=root, config=PROTOCOL, max_shard_bytes=256 * 1024**2,  # 256MB shards: more files -> upload parallelizes (compat proven)
        manifest_format="parquet",
        heldout_datasets=expand_heldout(B.HELDOUT),
        heldout_subject_ids=frozenset(), skip_heldout=True,
    )
    report = {"root_dir": str(root), "status": "ok", "sources": [], "errors": [],
              "counts": {}, "heldout_datasets": sorted(expand_heldout(B.HELDOUT))}
    stats = {"bundles": 0, "bytes_fetched": 0}
    t0 = time.time()
    fatal = None
    try:
        for bundle in enumerate_recordings(spec):
            if B.free_bytes() < B.DISK_RESERVE_BYTES:
                raise RuntimeError(f"disk guard: free {B.free_bytes()/1e9:.1f}GB")
            with acquire_recording(bundle):
                stats["bytes_fetched"] += sum(int(e.get("size") or 0) for e in bundle.entries)
                records = iter_mne_records(
                    [bundle.primary], dataset_id=ds, subject_regex=SUBJECT_REGEX,
                    reference_type="unknown", units="uV", coords=True,
                    chunk_seconds=600.0,
                    exclude_channels=spec["exclude_channels"])
                ingest_records(records, writer, source_name=ds, spec=spec,
                               corpus=corpus, constraints=CONSTRAINTS, report=report)
            shutil.rmtree(bundle.root, ignore_errors=True)  # 边删：处理完立即删原始文件
            stats["bundles"] += 1
            if stats["bundles"] % 100 == 0:
                el = time.time() - t0
                log(f"{ds}: {stats['bundles']} rec, {stats['bytes_fetched']/1e9:.1f}GB fetched, "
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
             "excluded_channels": spec["exclude_channels"],
             "mirror_deleted": True, "sample_errors": [str(e.get("error", ""))[:200] for e in errors[:5]]}
    B.record_result(entry)
    log(f"{ds}: {'OK' if ok else 'FAIL'} rec={entry['recordings']} win={entry['windows']} "
        f"corpus={entry['corpus_gb']:.2f}GB fetched={entry['raw_gb']:.1f}GB "
        f"peak-raw<=one-bundle errors={len(errors)}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("read_suffix")
    ap.add_argument("sidecars", nargs="*", default=[])
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--exclude", nargs="*", default=[])
    args = ap.parse_args()
    ok = stream_dataset(args.ds, args.read_suffix, args.sidecars,
                        extra_exclude=args.exclude, max_files=args.max_files)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

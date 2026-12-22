#!/usr/bin/env python3
"""Batch driver: mirror OpenNeuro datasets -> NeoBrainBERT Layer-2 ingest -> verify -> delete raw.

Protocol: conf/eeg_sources.yaml (256 Hz, 15 s non-overlapping windows, 0.5-45 Hz
bandpass, 50/60 Hz notch, int16 channel-bucketed shards, subject-level split,
held-out exclusion, >=19ch / >=200 Hz gates).

Disk safety: one dataset at a time; raw mirror deleted ONLY after ingest report
status==ok AND windows>0 AND zero record errors AND verify_shard_corpus passes.
Unknown non-10-20 electrode names (e.g. Pg1/Pg2 nasopharyngeal leads) are
adaptively added to exclude_channels (the project's own drop-don't-fabricate
policy for non-canonical leads) and logged for transparency; max 3 retries.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

WORK = Path("/home/debian/data/eeg_work")
MIRRORS = WORK / "mirrors"
CORPUS = WORK / "corpus"
CONFIGS = WORK / "configs"
LOGS = WORK / "logs"
RESULTS = WORK / "batch_results.jsonl"
REPO = "/home/debian/data/NeoBrainBERT"
VENV_PY = str(WORK / "venv" / "bin" / "python")

DISK_RESERVE_BYTES = 8 * 1024**3  # keep >=8GB free at all times
MAX_COORD_RETRIES = 3

# ds -> (read_suffix, mirror_suffixes, exclude_dir_tokens)
# Round 2 MIRROR mode: small datasets only (<= ~30GB). 50GB+ datasets go through
# stream_ingest.py (fetch-process-delete per recording) per user request.
# Round 3a MIRROR mode: OpenNeuro direct-download candidates (S3-verified sizes).
# PURSUE family = 6 accessions (wordpr/visualoddball/auditoryoddball/faceperception/
# visualsearch/flanker), 1733 self-contained .set files, 72.6GB total.
DATASETS = [
    ("ds003061", ".set",  [".set"],                ["derivatives", "sourcedata"]),  # SPIS 2.42GB
    ("ds007056", ".set",  [".set"],                ["derivatives", "sourcedata"]),  # PURSUE visualoddball 8.41GB
    ("ds007052", ".set",  [".set"],                ["derivatives", "sourcedata"]),  # PURSUE wordpr 9.63GB
    ("ds007096", ".set",  [".set"],                ["derivatives", "sourcedata"]),  # PURSUE faceperception 12.50GB
    ("ds007137", ".set",  [".set"],                ["derivatives", "sourcedata"]),  # PURSUE visualsearch 13.14GB
    ("ds007069", ".set",  [".set"],                ["derivatives", "sourcedata"]),  # PURSUE auditoryoddball 13.33GB
    ("ds007139", ".set",  [".set"],                ["derivatives", "sourcedata"]),  # PURSUE flanker 15.59GB
    ("ds003626", ".bdf",  [".bdf"],                ["derivatives", "sourcedata"]),  # Inner Speech 19.62GB
    ("ds004718", ".set",  [".set", ".fdt"],        ["derivatives", "sourcedata"]),  # LePetitPrince EEG-only 20.95GB
    # --- ordered broad queue (size-ascending) additions ---
    ("ds008115", ".edf",  [".edf"],                ["derivatives", "sourcedata"]),  # ValidPain2 0.14GB, 180 edf
    ("ds008896", ".set",  [".set"],                ["derivatives", "sourcedata"]),  # CLN3/Batten 0.39GB, 95 set
]

# 50GB+ datasets -> streaming (stream_ingest.py), NOT mirror mode:
#   ds003825 (59.4GB), ds005385 (79.5GB), ds004621 (83.1GB),
#   ds005280 (147.7GB), ds007221 (154.2GB), ds000221 LEMON (419GB total)

HELDOUT = ["bnci2014_001", "bcic_2a", "tuab", "tuev", "faced", "seed",
           "isruc_sleep", "sleep_edf", "chb_mit", "siena"]

CONFIG_TEMPLATE = """corpus:
  root_dir: {corpus_root}
  manifest_format: parquet
  max_shard_bytes: 2147483648
  val_fraction: 0.05
  val_subjects: []
  heldout_datasets: {heldout}
  heldout_subject_ids: []
  skip_heldout: true
  continue_on_error: true
  verify: true
  constraints:
    min_channels: 19
    max_channels: 256
    min_sfreq: 200.0
    min_record_seconds: 15.0
  preprocess:
    target_sfreq: 256.0
    bandpass: [0.5, 45.0]
    highpass_before_resample: 0.5
    notch_freqs: [50.0, 60.0]
    notch_q: 30.0
    filter_order: 4
    window_seconds: 15.0
    window_stride_seconds: 15.0
    max_abs_uv: 500.0
    min_std_uv: 0.1
    max_constant_frac: 0.20
    min_valid_channel_frac: 0.50
    min_valid_channels: 8
    allow_sparse: false
sources:
  - name: {ds}
    kind: mne
    dataset_id: {ds}
    paths:
      - {mirror_dir}
    suffixes: [{read_suffix}]
    subject_regex: "(?P<subject>sub-[A-Za-z0-9]+)"
    split: by_subject
    reference_type: unknown
    units: uV
    coords: montage
    chunk_seconds: 600.0{exclude_block}
"""

UNKNOWN_RE = re.compile(r"unknown electrode names: ([^;]+);")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_bytes():
    return shutil.disk_usage(WORK).free


def s3_client():
    return boto3.client("s3", config=Config(signature_version=UNSIGNED,
                                            retries={"max_attempts": 5}))


def list_dataset_files(client, ds, mirror_suffixes, exclude_tokens):
    # quarantined (upstream-corrupt) relpaths are never re-downloaded
    quarantine = set()
    qfile = WORK / "mirrors_quarantine" / ds / "QUARANTINE.txt"
    if qfile.exists():
        quarantine = {l.strip() for l in qfile.read_text().splitlines() if l.strip()}
    out = []
    for page in client.get_paginator("list_objects_v2").paginate(
            Bucket="openneuro.org", Prefix=f"{ds}/"):
        for o in page.get("Contents", []):
            key = o["Key"]
            rel = key[len(ds) + 1:]
            if rel in quarantine:
                continue
            low = rel.lower()
            if any(tok in low.split("/") for tok in exclude_tokens):
                continue
            if not any(low.endswith(s) for s in mirror_suffixes):
                continue
            out.append((key, o["Size"]))
    return out


def mirror_dataset(client, ds, files):
    mirror = MIRRORS / ds
    mirror.mkdir(parents=True, exist_ok=True)
    total = sum(s for _, s in files)
    done = 0
    fetched = 0
    for key, size in files:
        rel = key[len(ds) + 1:]
        dest = mirror / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == size:
            done += size
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(4):
            try:
                with open(tmp, "wb") as fh:
                    resp = client.get_object(Bucket="openneuro.org", Key=key)
                    shutil.copyfileobj(resp["Body"], fh, 1024 * 1024)
                if tmp.stat().st_size != size:
                    raise IOError(f"size mismatch {tmp.stat().st_size} != {size}")
                tmp.replace(dest)
                break
            except Exception as e:
                log(f"  retry {attempt+1} {rel}: {e}")
                time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError(f"failed to fetch {key}")
        done += size
        fetched += size
        if fetched % (500 * 1024**2) < size:
            log(f"  mirror {ds}: {done/1e9:.2f}/{total/1e9:.2f} GB")
    return mirror, total


def write_config(ds, read_suffix, mirror, exclude_channels):
    CONFIGS.mkdir(exist_ok=True)
    cfg = CONFIGS / f"{ds}.yaml"
    exclude_block = ""
    if exclude_channels:
        exclude_block = "\n    exclude_channels: [" + ", ".join(exclude_channels) + "]"
    cfg.write_text(CONFIG_TEMPLATE.format(
        corpus_root=str(CORPUS / ds),
        heldout="[" + ", ".join(HELDOUT) + "]",
        ds=ds,
        mirror_dir=str(mirror),
        read_suffix=read_suffix,
        exclude_block=exclude_block,
    ))
    return cfg


def run_ingest(ds, cfg):
    LOGS.mkdir(exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO
    env["TMPDIR"] = str(WORK / "tmp")
    log_path = LOGS / f"{ds}.log"
    with open(log_path, "w") as lf:
        proc = subprocess.run(
            [VENV_PY, "-m", "neobert.eeg.ingest", "--config", str(cfg),
             "--root", str(CORPUS / ds)],
            env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=str(WORK))
    return proc.returncode, log_path


def check_report(ds):
    report_path = CORPUS / ds / "ingest_report.json"
    if not report_path.exists():
        return None
    return json.loads(report_path.read_text())


def unknown_names_from_report(report):
    names = set()
    for err in report.get("errors", []):
        m = UNKNOWN_RE.search(str(err.get("error", "")))
        if m:
            for n in m.group(1).split(","):
                names.add(n.strip())
    return sorted(names)


def corpus_bytes(ds):
    root = CORPUS / ds
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) if root.exists() else 0


def record_result(entry):
    with open(RESULTS, "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def evaluate_report(report, rc):
    """Strict success: ok status, >0 windows/recordings, zero record errors, verified."""
    if report is None:
        return False, "no_report", {}
    counts = report.get("counts", {})
    verified = report.get("verified") or {}
    vcounts = verified.get("counts", {}) if isinstance(verified, dict) else {}
    errors = report.get("errors", [])
    info = {
        "status": report.get("status"),
        "recordings": counts.get("recordings", 0),
        "windows": counts.get("windows", 0),
        "shards": counts.get("shards", 0),
        "by_split": counts.get("by_split", {}),
        "by_bucket": counts.get("by_bucket", {}),
        "n_errors": len(errors),
        "verified_windows": vcounts.get("windows", 0),
    }
    ok = (rc == 0 and report.get("status") == "ok"
          and info["recordings"] > 0 and info["windows"] > 0
          and len(errors) == 0
          and info["verified_windows"] == info["windows"])
    return ok, ("ok" if ok else "rejected"), info


# Static per-dataset channel exclusions (probed 2026-12-21): channels that are
# non-EEG by type (misc/gsr/resp) or mistyped (Temp) break the scalar `units: uV`
# handling / strict coords resolution. Dropped, never fabricated.
STATIC_EXCLUDE = {
    "ds003061": ["Temp", "EXG1", "EXG2", "EXG3", "EXG4", "EXG5", "EXG6", "EXG7",
                 "EXG8", "GSR1", "GSR2", "Erg1", "Erg2", "Resp", "Plet"],
}


def process_dataset(client, ds, read_suffix, mirror_suffixes, exclude_tokens):
    log(f"=== {ds} start (free {free_bytes()/1e9:.1f} GB) ===")
    files = list_dataset_files(client, ds, mirror_suffixes, exclude_tokens)
    total = sum(s for _, s in files)
    log(f"{ds}: {len(files)} files, {total/1e9:.2f} GB to mirror")
    if free_bytes() < total + DISK_RESERVE_BYTES:
        log(f"{ds}: SKIP - insufficient disk (need {total/1e9:.1f} GB + reserve)")
        record_result({"ds": ds, "status": "skipped_disk", "raw_gb": total / 1e9})
        return False
    mirror, _ = mirror_dataset(client, ds, files)
    exclude_channels = list(STATIC_EXCLUDE.get(ds, []))
    for round_no in range(MAX_COORD_RETRIES + 1):
        if CORPUS.joinpath(ds).exists():
            shutil.rmtree(CORPUS / ds)  # clean retry: never append to a stale corpus
        cfg = write_config(ds, read_suffix, mirror, exclude_channels)
        log(f"{ds}: ingest round {round_no} (exclude={exclude_channels}, free {free_bytes()/1e9:.1f} GB)")
        rc, log_path = run_ingest(ds, cfg)
        report = check_report(ds)
        ok, verdict, info = evaluate_report(report, rc)
        if ok:
            entry = {**info, "ds": ds, "status": "ok", "rc": rc, "raw_gb": total / 1e9,
                     "corpus_gb": corpus_bytes(ds) / 1e9, "files": len(files),
                     "excluded_channels": exclude_channels}
            shutil.rmtree(mirror)
            entry["mirror_deleted"] = True
            record_result(entry)
            log(f"{ds}: OK windows={info['windows']} recordings={info['recordings']} "
                f"corpus={entry['corpus_gb']:.2f}GB -> mirror deleted (free {free_bytes()/1e9:.1f} GB)")
            return True
        # not ok: maybe adaptive coord exclusion can fix it
        unknown = unknown_names_from_report(report) if report else []
        new_names = [n for n in unknown if n not in exclude_channels]
        if new_names and round_no < MAX_COORD_RETRIES:
            exclude_channels.extend(new_names)
            log(f"{ds}: excluding non-canonical leads {new_names}, retrying")
            continue
        entry = {**info, "ds": ds, "status": f"fail_{verdict}", "rc": rc, "raw_gb": total / 1e9,
                 "files": len(files), "excluded_channels": exclude_channels,
                 "log": str(log_path), "mirror_deleted": False}
        if report:
            entry["sample_errors"] = [str(e.get("error", ""))[:200]
                                      for e in report.get("errors", [])[:5]]
        record_result(entry)
        log(f"{ds}: FAIL {verdict} info={info} - mirror kept at {mirror}, batch stops")
        return False
    return False


def main():
    only = [a for a in sys.argv[1:] if not a.startswith("--")] or None
    cont = "--continue" in sys.argv or os.environ.get("BATCH_CONTINUE") == "1"
    force = "--force" in sys.argv
    client = s3_client()
    failures = []
    done_ok = {}
    if RESULTS.exists() and not force:
        for line in RESULTS.read_text().splitlines():
            try:
                e = json.loads(line)
                done_ok[e.get("ds")] = e  # latest entry wins (older attempts may be stale)
            except Exception:
                pass
    for ds, read_suffix, mirror_suffixes, exclude in DATASETS:
        if only and ds not in only:
            continue
        prev = done_ok.get(ds) or {}
        if prev.get("status") == "ok" and (prev.get("windows") or 0) > 0 and CORPUS.joinpath(ds).exists():
            log(f"=== {ds} already ok (windows={prev.get('windows')}); skip (use --force to redo) ===")
            continue
        ok = process_dataset(client, ds, read_suffix, mirror_suffixes, exclude)
        if not ok:
            failures.append(ds)
            log(f"=== batch: {ds} failed; {'continuing' if cont else 'stopping'} ===")
            if not cont:
                sys.exit(1)
    log(f"=== batch done (failures={failures}, free {free_bytes()/1e9:.1f} GB) ===")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()

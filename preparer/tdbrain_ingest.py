#!/usr/bin/env python3
"""TDBrain ingest runner: waits for extraction + batch CPU, then runs the
NeoBrainBERT Layer-2 protocol on the extracted BIDS .bdf files.

- reference_type=linked_ears (dataset_description.json: linked mastoids A1A2)
- suffixes .bdf, subject_regex sub-<8 digits>, chunk 900s (project conf)
- same strict success criteria + adaptive unknown-electrode exclusion as batch.py
- on verified success: delete extracted raw (per user standing instruction)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/debian/data/eeg_work")
import batch as B

WORK = Path("/home/debian/data/eeg_work")
TDB = WORK / "tdbrain"
EXTRACTED = TDB / "extracted" / "TDBRAIN_Dataset_V3_1"
DS = "tdbrain"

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
  - name: tdbrain
    kind: mne
    dataset_id: tdbrain
    paths:
      - {src_dir}
    suffixes: [.bdf]
    subject_regex: "(?P<subject>sub-[A-Za-z0-9]+)"
    split: by_subject
    reference_type: linked_ears
    units: uV
    coords: montage
    chunk_seconds: 900.0{exclude_block}
"""


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def batch_running():
    r = subprocess.run(["pgrep", "-f", "batch.py"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def extraction_done():
    state = TDB / "STATE"
    return state.exists() and "✅" in state.read_text()


def write_config(exclude_channels):
    exclude_block = ""
    if exclude_channels:
        exclude_block = "\n    exclude_channels: [" + ", ".join(exclude_channels) + "]"
    cfg = B.CONFIGS / "tdbrain.yaml"
    cfg.write_text(CONFIG_TEMPLATE.format(
        corpus_root=str(B.CORPUS / DS),
        heldout="[" + ", ".join(B.HELDOUT) + "]",
        src_dir=str(EXTRACTED),
        exclude_block=exclude_block,
    ))
    return cfg


def main():
    # gate 1: extraction verified
    while not extraction_done():
        log("waiting for extraction...")
        time.sleep(60)
    log("extraction verified")
    # gate 2: batch CPU free
    while batch_running():
        log("waiting for batch.py to finish...")
        time.sleep(60)
    log("batch finished, starting TDBrain ingest")

    n_bdf = len(list(EXTRACTED.rglob("*.bdf")))
    log(f"found {n_bdf} .bdf files")
    # TDBrain BDFs carry 6 peripheral leads (EOG/ECG/EMG: VPVA VNVB HPHL HNHR Erbs Mass)
    # with no canonical 10-20 coordinates -> strict coords resolution rejects every
    # record. Pre-exclude them (project policy: drop non-canonical leads, never
    # fabricate coordinates). Status must also be excluded: setting exclude_channels
    # skips the pick_types branch that would otherwise drop the stim-typed Status
    # channel automatically. 26 standard 10-10 channels remain (>=19 gate OK).
    exclude_channels = ["VPVA", "VNVB", "HPHL", "HNHR", "Erbs", "Mass", "Status"]
    for round_no in range(B.MAX_COORD_RETRIES + 1):
        if (B.CORPUS / DS).exists():
            import shutil; shutil.rmtree(B.CORPUS / DS)
        cfg = write_config(exclude_channels)
        log(f"ingest round {round_no} (exclude={exclude_channels})")
        rc, log_path = B.run_ingest(DS, cfg)
        report = B.check_report(DS)
        ok, verdict, info = B.evaluate_report(report, rc)
        if ok:
            entry = {"ds": DS, "status": "ok", "rc": rc, "files": n_bdf,
                     "corpus_gb": B.corpus_bytes(DS) / 1e9,
                     "excluded_channels": exclude_channels, **info}
            B.record_result(entry)
            log(f"OK windows={info['windows']} recordings={info['recordings']} "
                f"corpus={entry['corpus_gb']:.2f}GB")
            # standing instruction: delete raw after verified success
            import shutil
            shutil.rmtree(TDB / "extracted")
            (TDB / "STATE").write_text(
                f"✅ ingest 完成并校验：{info['recordings']} 记录 / {info['windows']} 窗 / "
                f"语料 {entry['corpus_gb']:.2f}GB；原始解压文件已按指令删除。")
            log("extracted raw deleted per standing instruction")
            return 0
        unknown = B.unknown_names_from_report(report) if report else []
        new_names = [n for n in unknown if n not in exclude_channels]
        if new_names and round_no < B.MAX_COORD_RETRIES:
            exclude_channels.extend(new_names)
            log(f"excluding non-canonical leads {new_names}, retrying")
            continue
        entry = {"ds": DS, "status": f"fail_{verdict}", "rc": rc, "files": n_bdf,
                 "excluded_channels": exclude_channels, "log": str(log_path), **info}
        if report:
            entry["sample_errors"] = [str(e.get("error", ""))[:200]
                                      for e in report.get("errors", [])[:5]]
        B.record_result(entry)
        (TDB / "STATE").write_text(f"❌ ingest 失败：{verdict} {info}；原始文件保留。")
        log(f"FAIL {verdict} {info}")
        return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())

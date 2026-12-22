#!/usr/bin/env python3
"""Meditation (BIDS EEG meditation, Zenodo 2536267) ingest driver.

The 64 EEG channels use BioSemi ABC names (A1-A32/B1-B32). Verified 2026-12-21:
the ABC->10-10 dictionary below matches MNE's official biosemi64 montage
channel order EXACTLY (biosemi64.ch_names == dictionary values in order), and
all 64 target names resolve in neobert's coordinate table (T7/P7/T8/P8 via
T3/T5/T4/T6 aliases). All 40 BDFs have identical post-exclusion channel order,
so an explicit positional coords array is safe. The array is built with
coords_from_names(strict=True, normalize=False) - the exact function the shard
writer uses for every other dataset - so meditation's shard coordinates are
bit-identical to what a channel-rename approach would produce.

NOTE on allow_non_eeg: true — neobert's _pick_mne_channels unconditionally
auto-drops names matching its auxiliary regex, which includes "A1"/"A2" (meant
for 10-20 mastoid references). In BioSemi ABC naming A1/A2 are SCALP electrodes
(Fp1/AF7 positions per the verified map), so the auto-drop would silently lose
2 frontal channels and break the positional coords shape check. The true
auxiliaries (EXG/GSR/Erg/Resp/Plet/Temp/Status) are removed via the explicit
exclude_channels list, so allow_non_eeg only bypasses the name-regex drop.

Usage: python meditation_ingest.py [--test]   (--test: 2 files into corpus/meditation_test)
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/home/debian/data/eeg_work")
import batch as B

WORK = Path("/home/debian/data/eeg_work")
SRC = WORK / "mirrors/meditation/extracted/bidsexport"

BIOSEMI64_TO_1010 = {
    "A1": "Fp1", "A2": "AF7", "A3": "AF3", "A4": "F1", "A5": "F3", "A6": "F5", "A7": "F7", "A8": "FT7",
    "A9": "FC5", "A10": "FC3", "A11": "FC1", "A12": "C1", "A13": "C3", "A14": "C5", "A15": "T7", "A16": "TP7",
    "A17": "CP5", "A18": "CP3", "A19": "CP1", "A20": "P1", "A21": "P3", "A22": "P5", "A23": "P7", "A24": "P9",
    "A25": "PO7", "A26": "PO3", "A27": "O1", "A28": "Iz", "A29": "Oz", "A30": "POz", "A31": "Pz", "A32": "CPz",
    "B1": "Fpz", "B2": "Fp2", "B3": "AF8", "B4": "AF4", "B5": "AFz", "B6": "Fz", "B7": "F2", "B8": "F4",
    "B9": "F6", "B10": "F8", "B11": "FT8", "B12": "FC6", "B13": "FC4", "B14": "FC2", "B15": "FCz", "B16": "Cz",
    "B17": "C2", "B18": "C4", "B19": "C6", "B20": "T8", "B21": "TP8", "B22": "CP6", "B23": "CP4", "B24": "CP2",
    "B25": "P2", "B26": "P4", "B27": "P6", "B28": "P8", "B29": "P10", "B30": "PO8", "B31": "PO4", "B32": "O2",
}
NON_EEG = ["EXG1", "EXG2", "EXG3", "EXG4", "EXG5", "EXG6", "EXG7", "EXG8",
           "GSR1", "GSR2", "Erg1", "Erg2", "Resp", "Plet", "Temp", "Status"]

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
  - name: meditation
    kind: mne
    dataset_id: meditation
    paths:
      - {src_dir}
    suffixes: [.bdf]
    subject_regex: "(?P<subject>sub-[A-Za-z0-9]+)"
    split: by_subject
    reference_type: unknown
    units: uV
    coords: {coords_yaml}
    chunk_seconds: 600.0
    exclude_channels: {exclude_yaml}
    allow_non_eeg: true{max_files_block}
"""


def log(msg):
    import time
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_coords():
    """64x4 float32 array in post-exclusion BDF channel order (A1..A32,B1..B32)."""
    sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
    from neobert.eeg.data import coords_from_names
    chan = json.loads((WORK / "meditation_channels.json").read_text())["channels"]
    assert len(chan) == 64 and all(c in BIOSEMI64_TO_1010 for c in chan)
    mapped = [BIOSEMI64_TO_1010[c] for c in chan]
    t = coords_from_names(mapped, strict=True, normalize=False)
    arr = t.numpy()
    assert arr.shape == (64, 4)
    return arr, chan, mapped


def write_config(root, coords_arr, max_files=None):
    coords_yaml = json.dumps([[round(float(v), 8) for v in row] for row in coords_arr])
    max_files_block = f"\n    max_files: {max_files}" if max_files else ""
    cfg = B.CONFIGS / ("meditation_test.yaml" if max_files else "meditation.yaml")
    cfg.write_text(CONFIG_TEMPLATE.format(
        corpus_root=str(root),
        heldout="[" + ", ".join(B.HELDOUT) + "]",
        src_dir=str(SRC),
        coords_yaml=coords_yaml,
        exclude_yaml=json.dumps(NON_EEG),
        max_files_block=max_files_block))
    return cfg


def main():
    test = "--test" in sys.argv
    coords_arr, chan, mapped = build_coords()
    log(f"coords built: shape={coords_arr.shape} first={chan[0]}->{mapped[0]} last={chan[-1]}->{mapped[-1]}")

    if test:
        root = B.CORPUS / "meditation_test"
        if root.exists():
            shutil.rmtree(root)
        cfg = write_config(root, coords_arr, max_files=2)
        rc, log_path = B.run_ingest("meditation_test", cfg)
        report = B.check_report("meditation_test")
        ok, verdict, info = B.evaluate_report(report, rc)
        log(f"TEST rc={rc} ok={ok} verdict={verdict} info={info}")
        if report:
            errs = report.get("errors", [])
            log(f"TEST errors={len(errs)} sample={[str(e.get('error',''))[:150] for e in errs[:3]]}")
        return 0 if ok else 1

    root = B.CORPUS / "meditation"
    if root.exists():
        shutil.rmtree(root)
    cfg = write_config(root, coords_arr)
    rc, log_path = B.run_ingest("meditation", cfg)
    report = B.check_report("meditation")
    ok, verdict, info = B.evaluate_report(report, rc)
    if ok:
        entry = {"ds": "meditation", "status": "ok", "rc": rc, "multiplatform": True,
                 "raw_gb": 10.2, "corpus_gb": B.corpus_bytes("meditation") / 1e9,
                 "excluded_channels": NON_EEG,
                 "coords_note": "explicit positional coords from verified BioSemi64->10-10 map "
                                "(matches MNE biosemi64 order); built via coords_from_names strict",
                 **info}
        # standing instruction: delete raw after verified success (zip + extracted)
        shutil.rmtree(WORK / "mirrors/meditation", ignore_errors=True)
        entry["mirror_deleted"] = True
        B.record_result(entry)
        log(f"meditation: OK rec={info['recordings']} win={info['windows']} "
            f"corpus={entry['corpus_gb']:.2f}GB -> raw deleted")
        return 0
    entry = {"ds": "meditation", "status": f"fail_{verdict}", "rc": rc,
             "log": str(log_path), "mirror_deleted": False, **info}
    if report:
        entry["sample_errors"] = [str(e.get("error", ""))[:200] for e in report.get("errors", [])[:5]]
    B.record_result(entry)
    log(f"meditation: FAIL {verdict} {info} - raw kept")
    return 1


if __name__ == "__main__":
    sys.exit(main())

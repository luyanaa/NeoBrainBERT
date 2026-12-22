#!/usr/bin/env python3
"""Multi-platform ingest runner: waits for each acquisition's probe file,
builds a Layer-1 config, runs the same strict ingest as the mirror path,
verifies, and deletes raw files per the standing instruction.

Queue order follows acquisition order. Fail-closed: stops on first failure.
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/debian/data/eeg_work")
import batch as B

WORK = Path("/home/debian/data/eeg_work")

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
  - name: {name}
    kind: mne
    dataset_id: {name}
    paths:
      - {src_dir}
    suffixes: [{suffix}]
    subject_regex: "{subject_regex}"
    split: by_subject
    reference_type: unknown
    units: {units}
    coords: montage
    chunk_seconds: 600.0{exclude_block}
"""

# name -> (src_dir relative to mirrors/, suffix, subject_regex, exclusions)
# Filled as acquisition probes complete; None = waiting for probe interpretation.
CONFIGS = {
    "chang2025": ("chang2025/extracted", ".set", r"(?P<subject>S[0-9]+)", []),
    # weibo: DEFERRED Phase C - 10x .mat (Channel*Time*Trial), 8s trials @200Hz
    # < 15s protocol window; needs trial-concatenation decision + custom converter.
    # Raw deleted 2026-12-21; re-download: multi_acquire dataverse doi:10.7910/DVN/27306
    # meditation: DEFERRED pending user decision (2026-12-21). 40 BDF / 24 subj /
    # 256Hz extracted OK (7z; upstream zip has 32-bit overflow in CD offsets so
    # python zipfile fails - use 7z). BUT all 64 EEG channels use Biosemi ABC
    # names (A1-A32/B1-B32); neobert coords table is 10-20/10-10 only (89 entries)
    # and strict coords rejects them; A1/A2 collide with 10-20 earlobes.
    # Options: (a) coords:none, (b) add MNE biosemi64 template mapping (repo change),
    # (c) skip. Raw kept at mirrors/meditation/ (zip 4.5GB + extracted 5.7GB).
    "meditation": None,
    "ofner_upperlimb": ("ofner_upperlimb/extracted", ".gdf", r"(?P<subject>subject[0-9]+)", ["CCP1h", "CCP2h", "CCP3h", "CCP4h", "CCP5h", "CCP6h", "CPP1h", "CPP2h", "CPP3h", "CPP4h", "CPP5h", "CPP6h", "Elbow", "FCC1h", "FCC2h", "FCC3h", "FCC4h", "FCC5h", "FCC6h", "FFC1h", "FFC2h", "FFC3h", "FFC4h", "FFC5h", "FFC6h", "FTT7h", "FTT8h", "GripPressure", "PPO1h", "PPO2h", "ProSupination", "ShoulderAdductio", "ShoulderFlexionE", "ShoulderRotation", "TTP7h", "TTP8h", "Wrist", "armeodummy-0", "armeodummy-1", "armeodummy-10", "armeodummy-11", "armeodummy-12", "armeodummy-2", "armeodummy-3", "armeodummy-4", "armeodummy-5", "armeodummy-6", "armeodummy-7", "armeodummy-8", "armeodummy-9", "eeg-0", "eeg-1", "eeg-10", "eeg-11", "eeg-12", "eeg-13", "eeg-14", "eeg-15", "eeg-16", "eeg-17", "eeg-18", "eeg-19", "eeg-2", "eeg-20", "eeg-21", "eeg-22", "eeg-23", "eeg-24", "eeg-25", "eeg-26", "eeg-27", "eeg-28", "eeg-29", "eeg-3", "eeg-30", "eeg-31", "eeg-32", "eeg-33", "eeg-34", "eeg-35", "eeg-36", "eeg-37", "eeg-38", "eeg-39", "eeg-4", "eeg-40", "eeg-41", "eeg-42", "eeg-43", "eeg-44", "eeg-45", "eeg-46", "eeg-47", "eeg-48", "eeg-49", "eeg-5", "eeg-50", "eeg-51", "eeg-52", "eeg-53", "eeg-54", "eeg-55", "eeg-56", "eeg-57", "eeg-58", "eeg-59", "eeg-6", "eeg-60", "eeg-7", "eeg-8", "eeg-9", "elbowPosX", "elbowPosY", "elbowPosZ", "eog-l", "eog-m", "eog-r", "gesture", "handPosX", "handPosY", "handPosZ", "index_far", "index_middle", "index_near", "litte_far", "litte_near", "middle_far", "middle_near", "middle_ring", "pitch", "ring_far", "ring_little", "ring_near", "roll", "thumb_far", "thumb_index", "thumb_near", "thumb_palm", "wrist_bend"]),  # 139 non-resolvable: 30 extended-10-05 "h" names, 3 EOG, 106 kinematic/gesture
    "nmt": ("nmt/extracted", ".edf", r"(?P<subject>sub-[A-Za-z0-9]+)", []),  # 2417 clinical EDF, 21ch@200Hz; A1/A2 ear refs auto-dropped -> 19 scalp ch
}
ORDER = ["chang2025", "meditation", "ofner_upperlimb", "nmt"]

# Per-dataset units override. ofner GDFs (g.tec via Simulink gdf_saver, GDF 2.10)
# store float physical values in uV but leave the physical-dimension header field
# empty, so MNE assumes volts and get_data(units='uV') would inflate x1e6.
# Verified 2026-12-21: stored std ~40-220 uV, peak ~880 uV = textbook raw EEG in uV.
# Numeric units=1e-6 makes mne get_data(x1e6) cancel _coerce_signal(x1e-6) -> net x1.
UNITS = {"ofner_upperlimb": 1e-6,
         # NMT: user-approved x1000 on 2026-12-21 (EDF headers declare uV but
         # physical ranges are per-channel observed min/max ~±2; 16-bit resolution
         # analysis and amplitude plausibility indicate mV-valued data mislabeled
         # uV. Numeric 1000 = net x1000 vs declared values. See EXECUTION_STATUS.md.
         "nmt": 1000.0}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_config(name, src_dir, suffix, subject_regex, exclusions, units='uV'):
    exclude_block = ""
    if exclusions:
        exclude_block = "\n    exclude_channels: [" + ", ".join(exclusions) + "]"
    # YAML parses '1e-06' as a string (invalid float syntax); write numerics as
    # decimals so unit_scale_from_name receives a real float.
    units_yaml = (f"{units:.12f}".rstrip("0").rstrip(".") if isinstance(units, float)
                  else units)
    cfg = B.CONFIGS / f"{name}.yaml"
    cfg.write_text(CONFIG_TEMPLATE.format(
        corpus_root=str(B.CORPUS / name),
        heldout="[" + ", ".join(B.HELDOUT) + "]",
        name=name, src_dir=str(WORK / "mirrors" / src_dir),
        suffix=suffix, subject_regex=subject_regex, exclude_block=exclude_block,
        units=units_yaml))
    return cfg


def ingest_one(name, src_dir, suffix, subject_regex, exclusions, units='uV'):
    log(f"{name}: ingest start (src={src_dir}, suffix={suffix}, excl={exclusions})")
    if (B.CORPUS / name).exists():
        shutil.rmtree(B.CORPUS / name)
    cfg = write_config(name, src_dir, suffix, subject_regex, exclusions, units)
    rc, log_path = B.run_ingest(name, cfg)
    report = B.check_report(name)
    ok, verdict, info = B.evaluate_report(report, rc)
    if ok:
        raw_gb = sum(p.stat().st_size for p in (WORK / "mirrors" / src_dir).rglob("*") if p.is_file()) / 1e9
        entry = {"ds": name, "status": "ok", "rc": rc, "multiplatform": True,
                 "raw_gb": raw_gb, "corpus_gb": B.corpus_bytes(name) / 1e9,
                 "excluded_channels": exclusions, **info}
        # standing instruction: delete raw after verified success
        shutil.rmtree(WORK / "mirrors" / src_dir, ignore_errors=True)
        probe = WORK / f"{name}_probe.json"
        if probe.exists():
            probe.unlink()
        entry["mirror_deleted"] = True
        B.record_result(entry)
        log(f"{name}: OK rec={info['recordings']} win={info['windows']} "
            f"corpus={entry['corpus_gb']:.2f}GB -> raw deleted")
        return True
    entry = {"ds": name, "status": f"fail_{verdict}", "rc": rc, "multiplatform": True,
             "excluded_channels": exclusions, "log": str(log_path),
             "mirror_deleted": False, **info}
    if report:
        entry["sample_errors"] = [str(e.get("error", ""))[:200] for e in report.get("errors", [])[:5]]
    B.record_result(entry)
    log(f"{name}: FAIL {verdict} {info} - raw kept")
    return False


def main():
    only = set(sys.argv[1:])
    for name in ORDER:
        if only and name not in only:
            continue
        probe = WORK / f"{name}_probe.json"
        while not probe.exists():
            log(f"{name}: waiting for acquisition probe...")
            time.sleep(60)
        cfg = CONFIGS.get(name)
        if cfg is None:
            log(f"{name}: probe complete but ingest config not yet determined - skipping (manual review)")
            continue
        src_dir, suffix, regex, exclusions = cfg
        # adaptive: if probe recorded unknown electrodes, add them
        try:
            probe_data = json.loads(probe.read_text())
            log(f"{name}: probe readable={json.dumps(probe_data.get('readable'))[:200]}")
        except Exception:
            pass
        ok = ingest_one(name, src_dir, suffix, regex, exclusions, UNITS.get(name, 'uV'))
        if not ok:
            log(f"multi_ingest: stopped at {name} (fail-closed)")
            return 1
    log("multi_ingest: queue done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

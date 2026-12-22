#!/usr/bin/env python3
"""ds003626 (Inner Speech) ingest driver — runs AFTER ds003626_prep.py.
Input: mirrors/ds003626_interp/*.fif (19ch 10-20, spherical-spline interpolated
from BioSemi-128, average-referenced — see ds003626_prep.py docstring).
Config notes:
- reference_type 'average': data was CAR'd on 128ch before interpolation; the
  Layer-2 apply_reference('average') re-references to the final 19ch mean,
  which is the standard treatment for 'average'-declared sources and keeps the
  metadata accurate. (User-prescribed method, 2026-12-22.)
- coords 'montage': the 19 target names (Fp1..O2) all resolve in neobert's
  coordinate table (T7/T8/P7/P8 via T3/T4/T5/T6 aliases) — strict resolution.
- units 'uV': FIF round-trip is standard (MNE stores volts, get_data(uV) x1e6).
On strict-verified success: deletes mirrors/ds003626 (19GB original BDF) and
mirrors/ds003626_interp (staging) per the standing raw-deletion instruction.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/home/debian/data/eeg_work")
import batch as B

WORK = Path("/home/debian/data/eeg_work")
SRC = WORK / "mirrors/ds003626_interp"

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
  - name: ds003626
    kind: mne
    dataset_id: ds003626
    paths:
      - {src_dir}
    suffixes: [.fif]
    subject_regex: "(?P<subject>sub-[A-Za-z0-9]+)"
    split: by_subject
    reference_type: average
    units: uV
    coords: montage
    chunk_seconds: 600.0
"""


def log(msg):
    import time
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    n_fif = len(list(SRC.rglob('*.fif')))
    log(f'{n_fif} FIF files in {SRC}')
    if n_fif == 0:
        log('no FIF files — run ds003626_prep.py first')
        return 1
    root = B.CORPUS / 'ds003626'
    if root.exists():
        shutil.rmtree(root)
    cfg = B.CONFIGS / 'ds003626.yaml'
    cfg.write_text(CONFIG_TEMPLATE.format(
        corpus_root=str(root),
        heldout="[" + ", ".join(B.HELDOUT) + "]",
        src_dir=str(SRC)))
    rc, log_path = B.run_ingest('ds003626', cfg)
    report = B.check_report('ds003626')
    ok, verdict, info = B.evaluate_report(report, rc)
    if ok:
        entry = {'ds': 'ds003626', 'status': 'ok', 'rc': rc,
                 'corpus_gb': B.corpus_bytes('ds003626') / 1e9,
                 'preprocess': 'BioSemi128 -> 19ch 10-20 spherical-spline interpolation '
                               '(MNE Raw.interpolate_to method=spline), bad-ch interpolate, CAR; '
                               'user-prescribed method 2026-12-22',
                 'reference_type': 'average', **info}
        shutil.rmtree(WORK / 'mirrors/ds003626', ignore_errors=True)
        shutil.rmtree(SRC, ignore_errors=True)
        entry['mirror_deleted'] = True
        B.record_result(entry)
        log(f"ds003626: OK rec={info['recordings']} win={info['windows']} "
            f"corpus={entry['corpus_gb']:.2f}GB -> original+staging deleted")
        return 0
    entry = {'ds': 'ds003626', 'status': f'fail_{verdict}', 'rc': rc,
             'log': str(log_path), 'mirror_deleted': False, **info}
    if report:
        entry['sample_errors'] = [str(e.get('error', ''))[:200]
                                  for e in report.get('errors', [])[:5]]
        for s in report.get('sources', []):
            entry['skipped'] = s.get('skipped')
    B.record_result(entry)
    log(f'ds003626: FAIL {verdict} {info} - raw kept')
    return 1


if __name__ == '__main__':
    sys.exit(main())

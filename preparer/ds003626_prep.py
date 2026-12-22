#!/usr/bin/env python3
"""ds003626 (Inner Speech / Nieto 2022) preprocessing: BioSemi-128 -> 19ch 10-20
via spherical-spline spatial interpolation, per user-prescribed method (2026-12-22):
  1. drop Status + EXG1-8 (aux) -> 128 ABC channels
  2. set_montage(biosemi128) (native ABC coordinates)
  3. bad-channel detection: per-channel std robust outlier (median + 6*MAD) or
     flat (std < 5 uV); interpolate_bads (spherical spline from good channels)
  4. set_eeg_reference('average') — spline interpolation is reference-sensitive
  5. interpolate_to(19ch standard_1020 subset DigMontage, method='spline',
     origin='auto') — MNE >= 1.12 Raw.interpolate_to
  6. save FIF staging for standard Layer-2 ingest
Usage: python ds003626_prep.py [--limit N]
"""
import gc
import glob
import json
import os
import sys
import time
from pathlib import Path

import mne
import numpy as np
import warnings
import logging

warnings.filterwarnings('ignore')
logging.disable(logging.CRITICAL)

WORK = Path('/home/debian/data/eeg_work')
SRC = WORK / 'mirrors/ds003626'
DST = WORK / 'mirrors/ds003626_interp'

TARGET_CHS = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T7', 'C3', 'Cz',
              'C4', 'T8', 'P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'O2']
AUX = ['Status'] + [f'EXG{i}' for i in range(1, 9)]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_target_montage():
    std = mne.channels.make_standard_montage('standard_1020')
    pos = std.get_positions()
    return mne.channels.make_dig_montage(
        ch_pos={c: pos['ch_pos'][c] for c in TARGET_CHS},
        nasion=pos['nasion'], lpa=pos['lpa'], rpa=pos['rpa'],
        coord_frame=pos['coord_frame'])


def main():
    limit = None
    if '--limit' in sys.argv:
        limit = int(sys.argv[sys.argv.index('--limit') + 1])
    files = sorted(glob.glob(str(SRC / '**' / '*.bdf'), recursive=True))
    if limit:
        files = files[:limit]
    log(f'{len(files)} BDF files to process -> {DST}')
    tm = build_target_montage()
    manifest = []
    for i, f in enumerate(files):
        rel = Path(f).relative_to(SRC)
        out = DST / rel.with_suffix('.fif')
        if out.exists():
            log(f'[{i+1}/{len(files)}] skip existing {rel}')
            continue
        t0 = time.time()
        raw = mne.io.read_raw_bdf(f, preload=True, verbose='ERROR')
        raw.drop_channels([c for c in AUX if c in raw.ch_names])
        assert len(raw.ch_names) == 128, f'{f}: expected 128 ch, got {len(raw.ch_names)}'
        raw.set_montage(mne.channels.make_standard_montage('biosemi128'), on_missing='raise')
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
        raw19 = raw.interpolate_to(tm, origin='auto', method='spline')
        out.parent.mkdir(parents=True, exist_ok=True)
        raw19.save(str(out), overwrite=True, verbose='ERROR')
        d19 = raw19.get_data(units='uV')
        stats = {'file': str(rel), 'n_bads': len(bads), 'bads': bads,
                 'std_min': round(float(d19.std(axis=1).min()), 1),
                 'std_max': round(float(d19.std(axis=1).max()), 1),
                 'max_abs': round(float(np.abs(d19).max()), 1),
                 'dur_s': round(raw19.n_times / raw19.info['sfreq'], 1)}
        manifest.append(stats)
        log(f'[{i+1}/{len(files)}] {rel}: bads={len(bads)} std={stats["std_min"]}-{stats["std_max"]}uV '
            f'max={stats["max_abs"]} dur={stats["dur_s"]}s ({time.time()-t0:.0f}s)')
        del raw, raw19, d19, stds
        gc.collect()
    (WORK / 'ds003626_prep_manifest.json').write_text(json.dumps(manifest, indent=1))
    log(f'done: {len(manifest)} files processed')


if __name__ == '__main__':
    main()

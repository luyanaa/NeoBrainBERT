#!/usr/bin/env python3
"""Diagnose why FOODEEG ds007012 yields 0 windows: test coords gate vs QC gate on one file."""
import sys, urllib.request, numpy as np
sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
from pathlib import Path
import mne, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)

from neobert.eeg.data import coords_from_names
from neobert.eeg.preprocess import preprocess_and_qc, PreprocessConfig

PROTOCOL = PreprocessConfig(
    target_sfreq=256.0, bandpass=(0.5, 45.0), highpass_before_resample=0.5,
    notch_freqs=(50.0, 60.0), notch_q=30.0, filter_order=4,
    window_seconds=15.0, window_stride_seconds=15.0, max_abs_uv=500.0,
    min_std_uv=0.1, max_constant_frac=0.20, min_valid_channel_frac=0.50,
    min_valid_channels=8, allow_sparse=False,
)

URL = "https://s3.amazonaws.com/openneuro.org/ds007012/sub-105/ses-2/eeg/sub-105_ses-2_task-categorisation_eeg.bdf"
DEST = Path("/home/debian/data/eeg_work/tmp/diag_food.bdf")
DEST.parent.mkdir(parents=True, exist_ok=True)

if not DEST.exists() or DEST.stat().st_size < 1000000:
    print("downloading", URL, flush=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(DEST, "wb") as f:
        shutil_len = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk); shutil_len += len(chunk)
    print("downloaded", DEST.stat().st_size, flush=True)

raw = mne.io.read_raw_bdf(str(DEST), preload=True, verbose="ERROR")
ch_names = raw.ch_names
sfreq = raw.info["sfreq"]
print(f"n_channels={len(ch_names)} sfreq={sfreq} duration={raw.times[-1]:.1f}s")
print("ch_names:", ch_names)

# signal stats in raw units (MNE returns volts for bdf)
data = raw.get_data()  # (n_ch, n_times) in volts
data_uv = data * 1e6
print(f"raw signal (uV): min={data_uv.min():.1f} max={data_uv.max():.1f} mean_abs={np.abs(data_uv).mean():.1f}")
print(f"per-ch std (uV) first 8: {np.std(data_uv, axis=1)[:8].round(2)}")

# GATE 1: coords
print("\n=== GATE 1: coords_from_names(strict=True) ===")
try:
    c = coords_from_names(ch_names, strict=True, normalize=False)
    print("coords OK, shape:", None if c is None else c.shape)
except Exception as e:
    print("COORDS GATE FAIL:", type(e).__name__, str(e)[:300])

# exclude EXG like the pipeline does
exg = [ch for ch in ch_names if ch.startswith(("EXG", "GSR", "Erg", "Resp", "Plet", "Temp", "Status"))]
print("non-eeg to exclude:", exg)
eeg_idx = [i for i, ch in enumerate(ch_names) if ch not in exg]
eeg_names = [ch_names[i] for i in eeg_idx]
print(f"after exclusion: {len(eeg_names)} ch:", eeg_names[:70])

print("\n=== GATE 1b: coords on excluded set ===")
try:
    c = coords_from_names(eeg_names, strict=True, normalize=False)
    print("coords OK on excluded set, shape:", None if c is None else c.shape)
except Exception as e:
    print("COORDS GATE FAIL (excluded set):", type(e).__name__, str(e)[:300])

# GATE 2: QC on the excluded EEG-only signal
print("\n=== GATE 2: preprocess_and_qc ===")
sig = data_uv[eeg_idx]  # (n_eeg, n_times) in uV
try:
    qc = preprocess_and_qc(signal=sig, sfreq=sfreq, reference_type="average", config=PROTOCOL)
    wp = qc.window_pass
    print(f"window_pass: {int(np.nonzero(wp)[0].size)}/{wp.size} windows pass")
    print(f"qc signal_uv shape: {qc.signal_uv.shape} sfreq={qc.sfreq}")
    print(f"post-filter signal (uV): min={qc.signal_uv.min():.1f} max={qc.signal_uv.max():.1f}")
    print(f"channel_median (first 8): {qc.channel_median[:8].round(2)}")
    print(f"channel_iqr (first 8): {qc.channel_iqr[:8].round(2)}")
    print(f"channel_log_rms (first 8): {qc.channel_log_rms[:8].round(3)}")
    # how many channels valid
    print(f"window_starts count: {len(qc.window_starts)}")
except Exception as e:
    import traceback; traceback.print_exc()
    print("QC ERROR:", type(e).__name__, str(e)[:300])

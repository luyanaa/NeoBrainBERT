"""Offline EEG signal preprocessing, referencing, and window-level QC (Layer 2).

Upgrades the lightweight torch-only prototype in :mod:`neobert.eeg.data` for
multi-source, TB-scale scalp EEG pretraining:

- Zero-phase 4th-order Butterworth SOS filtering (``sosfiltfilt``) and IIR
  line-noise notching (no brick-wall FFT ringing).
- Anti-aliased rational polyphase resampling (``scipy.signal.resample_poly``)
  to ``target_sfreq = 256.0`` Hz.
- Explicit reference handling: Common Average Reference (CAR) is applied only
  to monopolar recordings after bad-channel exclusion and is **never** applied
  to bipolar montages.
- Per-(window, channel) quality control producing compact bitmasks so bad
  channels are masked natively via ``valid=False`` rather than spatially
  interpolated.
- Precomputed per-channel robust statistics (median, IQR, log-RMS) over
  QC-passing windows only, allowing flexible online normalization without
  rewriting shards.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import signal as sp_signal
import torch

__all__ = [
    "REFERENCE_TYPES",
    "REFERENCE_TO_ID",
    "ID_TO_REFERENCE",
    "DEFAULT_HELD_OUT_DATASETS",
    "CHANNEL_BUCKET_BOUNDS",
    "CHANNEL_BUCKET_PAD_TARGETS",
    "channel_bucket_id",
    "DEVICES",
    "DEVICE_TO_ID",
    "ID_TO_DEVICE",
    "PreprocessConfig",
    "WindowQCResult",
    "ContinuousPreprocResult",
    "sos_highpass",
    "resample_poly_signal",
    "sos_bandpass_notch",
    "apply_reference",
    "preprocess_and_qc",
    "preprocess_continuous_recording",
    "slice_continuous_epoch",
    "preprocess_native_recording",
    "slice_native_epoch",
    "pack_valid_mask",
    "unpack_valid_mask",
]

REFERENCE_TYPES: Tuple[str, ...] = (
    "average",
    "bipolar",
    "linked_ears",
    "unknown",
)
REFERENCE_TO_ID: Dict[str, int] = {
    name: idx for idx, name in enumerate(REFERENCE_TYPES)
}
ID_TO_REFERENCE: Dict[int, str] = {
    idx: name for idx, name in enumerate(REFERENCE_TYPES)
}

# Recording device, stored per recording so a later per-device input adapter can
# condition on it without re-ingesting the corpus.  Scalp EEG is the default and
# the only device the current preprocessing geometry supports; the other entries
# exist so a corpus built from iEEG/ECoG or MEG carries the label from day one.
DEVICES: Tuple[str, ...] = ("eeg", "meg", "ieeg", "fnirs", "fmri")
DEVICE_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(DEVICES)}
ID_TO_DEVICE: Dict[int, str] = {idx: name for idx, name in enumerate(DEVICES)}

# Frozen held-out evaluation suite (EEG-Datasets.md Section F.1 + Alignment v2:
# LaBraM, EEGPT, and NeuroAtlas benchmark corpora).
# Recordings from these datasets must never enter the pretraining split.
# Note: ``eegmmidb`` is tracked in ``benchmark.PROTOCOL_EVAL_DATASETS`` rather
# than here so legacy ablation scripts can still run self-contained shard tests.
DEFAULT_HELD_OUT_DATASETS = frozenset(
    {
        "bnci2014_001",
        "bcic_2a",
        "bnci2014_004",
        "bcic_2b",
        "tuab",
        "tuev",
        "tusz",
        "faced",
        "seed",
        "seed_v",
        "mobi",
        "kaggle_ern",
        "bci_ner",
        "physiop300",
        "isruc_sleep",
        "sleep_edf",
        "hmc",
        "chb_mit",
        "siena",
        "caueeg",
    }
)

# Channel-count buckets B0..B3 (EEG-Datasets.md Section F.4).
CHANNEL_BUCKET_BOUNDS: Tuple[Tuple[int, int], ...] = (
    (1, 24),
    (25, 36),
    (37, 64),
    (65, 128),
)
CHANNEL_BUCKET_PAD_TARGETS: Tuple[int, ...] = (24, 36, 64, 128)


def channel_bucket_id(n_channels: int) -> int:
    """Map native channel count to bucket index ``0..3`` (``B0..B3``)."""
    n = int(n_channels)
    if n < 1:
        raise ValueError("n_channels must be >= 1")
    if n <= 24:
        return 0
    if n <= 36:
        return 1
    if n <= 64:
        return 2
    return 3


@dataclass
class PreprocessConfig:
    """Configuration for offline Layer 2 signal preprocessing and QC."""

    target_sfreq: float = 256.0
    bandpass: Optional[Tuple[float, float]] = (0.5, 45.0)
    highpass_before_resample: float = 0.5
    notch_freqs: Tuple[float, ...] = (50.0, 60.0)
    notch_q: float = 30.0
    filter_order: int = 4
    window_seconds: float = 5.0
    window_stride_seconds: Optional[float] = None
    max_abs_uv: float = 500.0
    min_std_uv: float = 0.1
    max_constant_frac: float = 0.20
    min_valid_channel_frac: float = 0.50
    min_valid_channels: int = 8
    allow_sparse: bool = False
    unit_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.target_sfreq <= 0:
            raise ValueError("target_sfreq must be positive")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if self.window_stride_seconds is None:
            self.window_stride_seconds = self.window_seconds
        if self.window_stride_seconds <= 0:
            raise ValueError("window_stride_seconds must be positive")
        if self.max_abs_uv <= 0:
            raise ValueError("max_abs_uv must be positive")
        if self.min_std_uv < 0:
            raise ValueError("min_std_uv must be >= 0")
        if not 0.0 <= self.max_constant_frac <= 1.0:
            raise ValueError("max_constant_frac must be in [0, 1]")
        if not 0.0 < self.min_valid_channel_frac <= 1.0:
            raise ValueError("min_valid_channel_frac must be in (0, 1]")
        if self.min_valid_channels < 1:
            raise ValueError("min_valid_channels must be >= 1")
        if self.filter_order < 1:
            raise ValueError("filter_order must be >= 1")
        if self.unit_scale <= 0:
            raise ValueError("unit_scale must be positive")

    @property
    def window_samples(self) -> int:
        return int(round(self.window_seconds * self.target_sfreq))

    @property
    def window_stride_samples(self) -> int:
        stride_sec = (
            self.window_seconds
            if self.window_stride_seconds is None
            else self.window_stride_seconds
        )
        return int(round(stride_sec * self.target_sfreq))


@dataclass
class WindowQCResult:
    """Output of :func:`preprocess_and_qc` ready for shard serialization."""

    signal_uv: np.ndarray
    window_starts: np.ndarray
    channel_window_valid: np.ndarray
    window_pass: np.ndarray
    channel_median: np.ndarray
    channel_iqr: np.ndarray
    channel_log_rms: np.ndarray
    sfreq: float
    reference_type: str


def _to_numpy_2d(signal: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    if isinstance(signal, torch.Tensor):
        arr = signal.detach().cpu().numpy()
    else:
        arr = np.asarray(signal)
    if arr.ndim != 2:
        raise ValueError(f"signal must be 2D (channels, time), got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _safe_sosfiltfilt(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    n_samples = x.shape[-1]
    if n_samples < 4:
        return x
    default_pad = 3 * (2 * len(sos) + 1)
    padlen = min(default_pad, n_samples - 1)
    return sp_signal.sosfiltfilt(sos, x, axis=-1, padlen=padlen)


def sos_highpass(
    signal: Union[np.ndarray, torch.Tensor],
    sfreq: float,
    cutoff: float = 0.5,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth SOS high-pass filter along the time axis."""
    x = _to_numpy_2d(signal)
    nyquist = 0.5 * float(sfreq)
    if cutoff <= 0.0 or cutoff >= nyquist or x.shape[-1] < 4:
        return x.astype(np.float32, copy=False)
    sos = sp_signal.butter(
        int(order), cutoff / nyquist, btype="highpass", output="sos"
    )
    return _safe_sosfiltfilt(sos, x).astype(np.float32, copy=False)


def resample_poly_signal(
    signal: Union[np.ndarray, torch.Tensor],
    sfreq: float,
    target_sfreq: float = 256.0,
    max_denominator: int = 1000,
) -> np.ndarray:
    """Anti-aliased rational polyphase resampling along the time axis."""
    x = _to_numpy_2d(signal)
    sfreq = float(sfreq)
    target_sfreq = float(target_sfreq)
    if math.isclose(sfreq, target_sfreq, rel_tol=1e-6, abs_tol=1e-6):
        return x.astype(np.float32, copy=False)
    ratio = Fraction(target_sfreq / sfreq).limit_denominator(max_denominator)
    y = sp_signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=-1)
    return np.ascontiguousarray(y, dtype=np.float32)


def sos_bandpass_notch(
    signal: Union[np.ndarray, torch.Tensor],
    sfreq: float,
    bandpass: Optional[Tuple[float, float]] = (0.5, 45.0),
    notch_freqs: Sequence[float] = (50.0, 60.0),
    order: int = 4,
    notch_q: float = 30.0,
) -> np.ndarray:
    """Zero-phase Butterworth SOS band-pass plus IIR notch filter."""
    x = _to_numpy_2d(signal)
    sfreq = float(sfreq)
    nyquist = 0.5 * sfreq
    n_samples = x.shape[-1]
    if n_samples < 4:
        return x.astype(np.float32, copy=False)

    if bandpass is not None:
        low, high = float(bandpass[0]), float(bandpass[1])
        high = min(high, 0.98 * nyquist)
        if low > 0.0 and high < nyquist and low < high:
            sos = sp_signal.butter(
                int(order),
                [low / nyquist, high / nyquist],
                btype="bandpass",
                output="sos",
            )
            x = _safe_sosfiltfilt(sos, x)
        elif low > 0.0 and low < nyquist:
            sos = sp_signal.butter(
                int(order), low / nyquist, btype="highpass", output="sos"
            )
            x = _safe_sosfiltfilt(sos, x)
        elif 0.0 < high < nyquist:
            sos = sp_signal.butter(
                int(order), high / nyquist, btype="lowpass", output="sos"
            )
            x = _safe_sosfiltfilt(sos, x)

    for freq in notch_freqs:
        freq = float(freq)
        if 0.0 < freq < 0.98 * nyquist:
            b, a = sp_signal.iirnotch(freq / nyquist, float(notch_q))
            padlen = min(3 * max(len(a), len(b)), n_samples - 1)
            x = sp_signal.filtfilt(b, a, x, axis=-1, padlen=padlen)

    return np.ascontiguousarray(x, dtype=np.float32)


def apply_reference(
    signal: Union[np.ndarray, torch.Tensor],
    reference_type: str = "average",
    channel_valid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply re-referencing while strictly protecting bipolar montages.

    - ``"average"``: subtracts the mean across valid monopolar channels.
    - ``"bipolar"``: **never** applies CAR; returns signal unchanged.
    - ``"linked_ears"`` / ``"unknown"``: preserves existing reference.
    """
    if reference_type not in REFERENCE_TO_ID:
        raise ValueError(
            f"reference_type must be one of {REFERENCE_TYPES}, got {reference_type!r}"
        )
    x = _to_numpy_2d(signal)
    if reference_type != "average" or x.shape[0] <= 1:
        return x.astype(np.float32, copy=False)

    if channel_valid is not None:
        valid = np.asarray(channel_valid, dtype=bool)
        if valid.shape != (x.shape[0],):
            raise ValueError("channel_valid must have shape (channels,)")
        if valid.any():
            out = x.astype(np.float32, copy=True)
            mean = out[valid].mean(axis=0, keepdims=True)
            out[valid] -= mean
            return np.ascontiguousarray(out, dtype=np.float32)
    mean = x.mean(axis=0, keepdims=True)
    return np.ascontiguousarray(x - mean, dtype=np.float32)


def pack_valid_mask(mask: np.ndarray) -> bytes:
    """Pack a 1D boolean channel mask into compact little-endian bytes."""
    arr = np.asarray(mask, dtype=bool).reshape(-1)
    packed = np.packbits(arr.astype(np.uint8), bitorder="little")
    return packed.tobytes()


def unpack_valid_mask(data: bytes, n_channels: int) -> np.ndarray:
    """Unpack a compact channel bitmask back into a ``(n_channels,)`` bool array."""
    if n_channels < 0:
        raise ValueError("n_channels must be >= 0")
    if n_channels == 0:
        return np.zeros(0, dtype=bool)
    raw = np.frombuffer(data, dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder="little")
    if bits.shape[0] < n_channels:
        raise ValueError(
            f"bitmask has only {bits.shape[0]} bits, expected at least {n_channels}"
        )
    return bits[:n_channels].astype(bool, copy=True)


def preprocess_and_qc(
    signal: Union[np.ndarray, torch.Tensor],
    sfreq: float,
    reference_type: str = "average",
    config: Optional[PreprocessConfig] = None,
) -> WindowQCResult:
    """Run full Layer 2 offline preprocessing and window-level QC on one record.

    Order of operations:
    1. Convert units to microvolts (``unit_scale``) and record non-finite spans.
    2. High-pass at native ``sfreq`` (if resampling) to remove DC drift before
       polyphase downsampling.
    3. Anti-aliased ``resample_poly`` to ``config.target_sfreq`` (256 Hz).
    4. Zero-phase SOS band-pass + IIR notch at ``target_sfreq``.
    5. Exclude globally dead channels before CAR (skipping CAR for bipolar).
    6. Slice into windows and compute per-(window, channel) QC masks.
    7. Compute robust channel statistics (median, IQR, log-RMS) strictly over
       QC-passing windows and clip to ``[-max_abs_uv, max_abs_uv]``.
    """
    cfg = config or PreprocessConfig()
    if reference_type not in REFERENCE_TO_ID:
        raise ValueError(
            f"reference_type must be one of {REFERENCE_TYPES}, got {reference_type!r}"
        )
    sfreq = float(sfreq)
    if sfreq <= 0:
        raise ValueError("sfreq must be positive")

    raw = _to_numpy_2d(signal) * float(cfg.unit_scale)
    n_channels, orig_len = raw.shape
    nonfinite_orig = ~np.isfinite(raw)
    if nonfinite_orig.any():
        raw = np.where(nonfinite_orig, 0.0, raw)
    raw_unfiltered = raw

    # 1. Pre-resample high-pass + anti-aliased polyphase resampling.
    need_resample = not math.isclose(
        sfreq, cfg.target_sfreq, rel_tol=1e-6, abs_tol=1e-6
    )
    if need_resample:
        if cfg.highpass_before_resample > 0.0:
            raw = sos_highpass(
                raw,
                sfreq=sfreq,
                cutoff=cfg.highpass_before_resample,
                order=cfg.filter_order,
            )
        proc = resample_poly_signal(raw, sfreq=sfreq, target_sfreq=cfg.target_sfreq)
    else:
        proc = raw.astype(np.float32, copy=False)

    # 2. Zero-phase band-pass + notch at target_sfreq.
    proc = sos_bandpass_notch(
        proc,
        sfreq=cfg.target_sfreq,
        bandpass=cfg.bandpass,
        notch_freqs=cfg.notch_freqs,
        order=cfg.filter_order,
        notch_q=cfg.notch_q,
    )

    # 3. Identify globally dead channels before CAR so flatlines never pollute CAR.
    # Keep pre-CAR filtered signal so common-mode saturation bursts are still caught.
    pre_ref = proc
    ch_std = proc.std(axis=-1)
    ch_good_for_ref = (ch_std >= cfg.min_std_uv) & np.isfinite(ch_std)
    proc = apply_reference(
        proc, reference_type=reference_type, channel_valid=ch_good_for_ref
    )

    # 4. Windowing + per-(window, channel) QC.
    n_samples = proc.shape[-1]
    win_len = cfg.window_samples
    stride = cfg.window_stride_samples
    if n_samples < win_len:
        empty_starts = np.zeros(0, dtype=np.int64)
        empty_mask = np.zeros((0, n_channels), dtype=bool)
        empty_pass = np.zeros(0, dtype=bool)
        med = np.median(proc, axis=-1).astype(np.float32) if n_samples > 0 else np.zeros(n_channels, dtype=np.float32)
        iqr = np.ones(n_channels, dtype=np.float32)
        log_rms = np.log(np.sqrt(np.mean(proc**2, axis=-1) + 1e-12) + 1e-6).astype(np.float32) if n_samples > 0 else np.zeros(n_channels, dtype=np.float32)
        return WindowQCResult(
            signal_uv=np.clip(proc, -cfg.max_abs_uv, cfg.max_abs_uv).astype(np.float32),
            window_starts=empty_starts,
            channel_window_valid=empty_mask,
            window_pass=empty_pass,
            channel_median=med,
            channel_iqr=iqr,
            channel_log_rms=log_rms,
            sfreq=cfg.target_sfreq,
            reference_type=reference_type,
        )

    starts = np.arange(0, n_samples - win_len + 1, stride, dtype=np.int64)
    n_win = starts.shape[0]
    ch_win_valid = np.ones((n_win, n_channels), dtype=bool)
    scale_ratio = orig_len / float(n_samples)

    for w_idx, start in enumerate(starts):
        seg = proc[:, start : start + win_len]
        pre_seg = pre_ref[:, start : start + win_len]
        o_start = max(0, int(math.floor(start * scale_ratio)))
        o_end = min(orig_len, int(math.ceil((start + win_len) * scale_ratio)))
        raw_seg = raw_unfiltered[:, o_start:o_end]

        seg_finite = np.isfinite(seg).all(axis=-1)
        if nonfinite_orig.any():
            orig_ok = ~nonfinite_orig[:, o_start:o_end].any(axis=-1)
            seg_finite = seg_finite & orig_ok

        # Check flatline/stuck-ADC on raw unfiltered signal as well, because
        # a large downstream spike rings backwards through zero-phase sosfiltfilt.
        seg_std = np.minimum(seg.std(axis=-1), pre_seg.std(axis=-1))
        const_frac = np.maximum(
            (np.abs(np.diff(seg, axis=-1)) < 1e-6).mean(axis=-1),
            (np.abs(np.diff(pre_seg, axis=-1)) < 1e-6).mean(axis=-1),
        )
        if raw_seg.shape[-1] >= 2:
            seg_std = np.minimum(seg_std, raw_seg.std(axis=-1))
            raw_const = (np.abs(np.diff(raw_seg, axis=-1)) < 1e-6).mean(axis=-1)
            const_frac = np.maximum(const_frac, raw_const)
        seg_max = np.maximum(np.abs(seg).max(axis=-1), np.abs(pre_seg).max(axis=-1))

        ch_win_valid[w_idx] = (
            seg_finite
            & (seg_std >= cfg.min_std_uv)
            & (const_frac <= cfg.max_constant_frac)
            & (seg_max <= cfg.max_abs_uv)
        )

    min_ch = (
        min(cfg.min_valid_channels, n_channels)
        if cfg.allow_sparse
        else cfg.min_valid_channels
    )
    min_required = max(min_ch, int(math.ceil(cfg.min_valid_channel_frac * n_channels)))
    window_pass = ch_win_valid.sum(axis=-1) >= min_required

    # 5. Robust statistics strictly over QC-passing (window, channel) samples.
    channel_median = np.zeros(n_channels, dtype=np.float32)
    channel_iqr = np.ones(n_channels, dtype=np.float32)
    channel_log_rms = np.zeros(n_channels, dtype=np.float32)

    passing_indices = np.nonzero(window_pass)[0]
    for c in range(n_channels):
        good_wins = [w for w in passing_indices if ch_win_valid[w, c]]
        if good_wins:
            samples = np.concatenate(
                [proc[c, starts[w] : starts[w] + win_len] for w in good_wins],
                axis=0,
            )
        else:
            samples = proc[c]
        if samples.size > 1_000_000:
            step = max(1, samples.size // 1_000_000)
            samples = samples[::step]
        q25, med, q75 = np.percentile(samples, [25.0, 50.0, 75.0])
        channel_median[c] = float(med)
        channel_iqr[c] = float(max(q75 - q25, 1e-3))
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        channel_log_rms[c] = float(math.log(rms + 1e-6))

    clipped = np.clip(proc, -cfg.max_abs_uv, cfg.max_abs_uv).astype(
        np.float32, copy=False
    )
    return WindowQCResult(
        signal_uv=clipped,
        window_starts=starts,
        channel_window_valid=ch_win_valid,
        window_pass=window_pass,
        channel_median=channel_median,
        channel_iqr=channel_iqr,
        channel_log_rms=channel_log_rms,
        sfreq=cfg.target_sfreq,
        reference_type=reference_type,
    )


@dataclass
class ContinuousPreprocResult:
    """Output of :func:`preprocess_continuous_recording` for Alignment v2.1."""

    signal_uv_256: np.ndarray
    pre_ref_uv_256: np.ndarray
    channel_median: np.ndarray
    channel_iqr: np.ndarray
    channel_log_rms: np.ndarray
    sfreq: float
    native_sfreq: float
    reference_type: str


def _max_true_run_len(mask_1d: np.ndarray) -> int:
    if not np.any(mask_1d):
        return 0
    padded = np.empty(mask_1d.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = mask_1d.astype(np.int8, copy=False)
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]
    return int((ends - starts).max()) if starts.size else 0


def preprocess_continuous_recording(
    signal: Union[np.ndarray, torch.Tensor],
    sfreq: float,
    reference_type: str = "average",
    *,
    target_sfreq: float = 256.0,
    bandpass: Optional[Tuple[float, float]] = (0.5, 45.0),
    notch_freqs: Sequence[float] = (50.0, 60.0),
    filter_order: int = 4,
    notch_q: float = 30.0,
    max_abs_uv: float = 500.0,
    min_std_uv: float = 0.1,
    unit_scale: float = 1.0,
) -> ContinuousPreprocResult:
    """Single-pass recording-level filtering, resampling, referencing, and stats.

    Avoids duplicating the high-pass stage before and after polyphase resampling
    (keeping a single zero-phase 4th-order Butterworth high-pass) and avoids
    short-epoch filter edge transients.  CAR is skipped for non-average
    references (e.g. ``"bipolar"``).
    """
    if reference_type not in REFERENCE_TO_ID:
        raise ValueError(
            f"reference_type must be one of {REFERENCE_TYPES}, got {reference_type!r}"
        )
    native_sfreq = float(sfreq)
    tgt_sfreq = float(target_sfreq)
    if native_sfreq <= 0 or tgt_sfreq <= 0:
        raise ValueError("sfreq and target_sfreq must be positive")

    raw = _to_numpy_2d(signal) * float(unit_scale)
    n_channels = raw.shape[0]
    nonfinite = ~np.isfinite(raw)
    if nonfinite.any():
        raw = np.where(nonfinite, 0.0, raw)

    need_resample = not math.isclose(native_sfreq, tgt_sfreq, rel_tol=1e-6, abs_tol=1e-6)
    if need_resample:
        if bandpass is not None and float(bandpass[0]) > 0.0:
            raw = sos_highpass(
                raw,
                sfreq=native_sfreq,
                cutoff=float(bandpass[0]),
                order=int(filter_order),
            )
        proc = resample_poly_signal(raw, sfreq=native_sfreq, target_sfreq=tgt_sfreq)
        bp_post: Optional[Tuple[float, float]] = (
            (0.0, float(bandpass[1]))
            if (bandpass is not None and float(bandpass[1]) > 0.0)
            else None
        )
        proc = sos_bandpass_notch(
            proc,
            sfreq=tgt_sfreq,
            bandpass=bp_post,
            notch_freqs=notch_freqs,
            order=int(filter_order),
            notch_q=float(notch_q),
        )
    else:
        proc = sos_bandpass_notch(
            raw,
            sfreq=tgt_sfreq,
            bandpass=bandpass,
            notch_freqs=notch_freqs,
            order=int(filter_order),
            notch_q=float(notch_q),
        )

    pre_ref = np.ascontiguousarray(proc, dtype=np.float32)
    ch_std = pre_ref.std(axis=-1)
    ch_good_for_ref = (ch_std >= float(min_std_uv)) & np.isfinite(ch_std)
    proc = apply_reference(
        pre_ref, reference_type=reference_type, channel_valid=ch_good_for_ref
    )

    channel_median = np.zeros(n_channels, dtype=np.float32)
    channel_iqr = np.ones(n_channels, dtype=np.float32)
    channel_log_rms = np.zeros(n_channels, dtype=np.float32)
    lim = float(max_abs_uv)

    for c in range(n_channels):
        xc = proc[c]
        fin = np.isfinite(xc)
        good = fin & (np.abs(xc) <= lim)
        samples = xc[good]
        if samples.size < 128:
            samples = xc[fin]
        if samples.size == 0:
            continue
        if samples.size > 1_000_000:
            step = max(1, samples.size // 1_000_000)
            samples = samples[::step]
        q25, med, q75 = np.percentile(samples, [25.0, 50.0, 75.0])
        channel_median[c] = float(med)
        channel_iqr[c] = float(max(q75 - q25, 1e-3))
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        channel_log_rms[c] = float(math.log(rms + 1e-6))

    return ContinuousPreprocResult(
        signal_uv_256=np.ascontiguousarray(proc, dtype=np.float32),
        pre_ref_uv_256=pre_ref,
        channel_median=channel_median,
        channel_iqr=channel_iqr,
        channel_log_rms=channel_log_rms,
        sfreq=tgt_sfreq,
        native_sfreq=native_sfreq,
        reference_type=reference_type,
    )


def slice_continuous_epoch(
    rec_preproc: ContinuousPreprocResult,
    raw_uv_native: np.ndarray,
    start_native: int,
    len_native: int,
    *,
    drop_initial_sec: float = 0.0,
    clamp: float = 10.0,
    max_abs_uv: float = 500.0,
    min_std_uv: float = 0.1,
    flatline_run_sec: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice one normalized epoch + 1 uV-safe QC mask + epoch log-RMS summary."""
    raw = np.asarray(raw_uv_native, dtype=np.float32)
    n_channels, native_total = raw.shape
    native_fs = rec_preproc.native_sfreq
    tgt_fs = rec_preproc.sfreq
    drop_s = max(0.0, float(drop_initial_sec))
    dur_s = float(len_native) / native_fs - drop_s
    if dur_s <= 0.0:
        raise ValueError(f"drop_initial_sec={drop_s} leaves non-positive epoch duration")

    out_len = int(round(dur_s * tgt_fs))
    st_256 = max(0, int(round((float(start_native) / native_fs + drop_s) * tgt_fs)))
    en_256 = st_256 + out_len
    sig_total_256 = rec_preproc.signal_uv_256.shape[1]

    seg = rec_preproc.signal_uv_256[:, st_256 : min(en_256, sig_total_256)]
    pre_seg = rec_preproc.pre_ref_uv_256[:, st_256 : min(en_256, sig_total_256)]
    if seg.shape[1] < out_len:
        pad = out_len - seg.shape[1]
        seg = np.pad(seg, ((0, 0), (0, pad)), mode="constant")
        pre_seg = np.pad(pre_seg, ((0, 0), (0, pad)), mode="constant")

    raw_st = max(0, int(round(float(start_native) + drop_s * native_fs)))
    raw_en = min(native_total, int(start_native) + int(len_native))
    raw_seg = raw[:, raw_st:raw_en]

    lim = float(max_abs_uv)
    seg_clip = np.clip(seg, -lim, lim)
    normed = np.clip(
        (seg_clip - rec_preproc.channel_median[:, None]) / rec_preproc.channel_iqr[:, None],
        -float(clamp),
        float(clamp),
    ).astype(np.float32)

    seg_finite = np.isfinite(seg).all(axis=-1) & np.isfinite(pre_seg).all(axis=-1)
    if raw_seg.shape[1] > 0:
        seg_finite = seg_finite & np.isfinite(raw_seg).all(axis=-1)

    seg_std = np.minimum(seg.std(axis=-1), pre_seg.std(axis=-1))
    if raw_seg.shape[1] >= 2:
        seg_std = np.minimum(seg_std, raw_seg.std(axis=-1))
    seg_max = np.maximum(np.abs(seg).max(axis=-1), np.abs(pre_seg).max(axis=-1))

    # Avoid false drops on 1 uV integer-quantized EEG: flag raw stuck-ADC only
    # when an unbroken flatline spans >= flatline_run_sec.
    flat_thresh_n = max(2, int(round(float(flatline_run_sec) * native_fs)))
    raw_flat = np.zeros(n_channels, dtype=bool)
    if raw_seg.shape[1] >= flat_thresh_n:
        for c in range(n_channels):
            diffs = np.abs(np.diff(raw_seg[c])) < 1e-6
            if _max_true_run_len(diffs) >= (flat_thresh_n - 1):
                raw_flat[c] = True

    filt_const = np.zeros(n_channels, dtype=bool)
    if seg.shape[1] >= 2:
        filt_const = (
            np.maximum(
                (np.abs(np.diff(seg, axis=-1)) < 1e-6).mean(axis=-1),
                (np.abs(np.diff(pre_seg, axis=-1)) < 1e-6).mean(axis=-1),
            )
            > 0.20
        )

    ch_valid = (
        seg_finite
        & (seg_std >= float(min_std_uv))
        & (seg_max <= lim)
        & (~raw_flat)
        & (~filt_const)
    )
    if not ch_valid.any():
        ch_valid = seg_finite
        if not ch_valid.any():
            ch_valid = np.ones(n_channels, dtype=bool)

    # Epoch-level log-RMS computed on the filtered uV epoch so sleep slow-wave
    # amplitude and ictal bursts remain discriminative within a recording.
    ep_rms = np.sqrt(np.mean(seg.astype(np.float64) ** 2, axis=-1) + 1e-12)
    ep_log_rms = np.log(ep_rms + 1e-6).astype(np.float32)
    sel_rms = ep_log_rms[ch_valid]
    rms_feat = np.array([float(np.mean(sel_rms)), float(np.std(sel_rms))], dtype=np.float32)
    return normed, ch_valid.astype(bool), rms_feat


def preprocess_native_recording(
    signal: Union[np.ndarray, torch.Tensor],
    sfreq: float,
    reference_type: str = "average",
    *,
    target_sfreq: float = 256.0,
    bandpass: Optional[Tuple[float, float]] = (0.5, 45.0),
    highpass_before_resample: Optional[float] = None,
    notch_freqs: Sequence[float] = (50.0, 60.0),
    window_seconds: float = 15.0,
    max_abs_uv: float = 500.0,
    min_std_uv: float = 0.1,
    max_constant_frac: float = 0.20,
    allow_sparse: bool = False,
    unit_scale: float = 1.0,
) -> WindowQCResult:
    """P2 Native: directly delegates to pretraining's ``preprocess_and_qc``.

    Matches ``conf/eeg_pretraining_29m_musa.yaml`` / ``training_config.yaml``
    (``target_sfreq=256.0``, ``window_seconds=15.0``, ``window_stride_seconds=15.0``)
    without reimplementing any filtering, referencing, or QC logic.
    """
    if highpass_before_resample is None:
        hp = float(bandpass[0]) if (bandpass is not None and float(bandpass[0]) > 0.0) else 0.0
    else:
        hp = float(highpass_before_resample)
    cfg = PreprocessConfig(
        target_sfreq=float(target_sfreq),
        bandpass=bandpass,
        highpass_before_resample=hp,
        notch_freqs=tuple(float(f) for f in notch_freqs),
        window_seconds=float(window_seconds),
        window_stride_seconds=float(window_seconds),
        max_abs_uv=float(max_abs_uv),
        min_std_uv=float(min_std_uv),
        max_constant_frac=float(max_constant_frac),
        min_valid_channel_frac=0.01 if allow_sparse else 0.50,
        min_valid_channels=1 if allow_sparse else 8,
        allow_sparse=bool(allow_sparse),
        unit_scale=float(unit_scale),
    )
    return preprocess_and_qc(
        signal=signal,
        sfreq=float(sfreq),
        reference_type=reference_type,
        config=cfg,
    )


def slice_native_epoch(
    qc: WindowQCResult,
    native_sfreq: float,
    start_native: int,
    len_native: int,
    *,
    drop_initial_sec: float = 0.0,
    clamp: float = 10.0,
    int16_roundtrip: bool = False,
    max_abs_uv: float = 500.0,
    qc_window_seconds: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice one half-open epoch from a ``preprocess_native_recording`` result.

    Applies the exact normalization and invalid-channel zeroing formula from
    ``neobert/eeg/shards.py`` (``EEGShardDataset.__getitem__``).  When
    ``int16_roundtrip=True``, also mirrors ``ShardWriter`` int16 quantization
    so synthetic comparisons against ``EEGShardDataset`` match bitwise (``0.0``).
    """
    n_channels, sig_total = qc.signal_uv.shape
    nat_fs = float(native_sfreq)
    tgt_fs = float(qc.sfreq)
    drop_s = max(0.0, float(drop_initial_sec))
    dur_s = float(len_native) / nat_fs - drop_s
    if dur_s <= 0.0:
        raise ValueError(f"drop_initial_sec={drop_s} leaves non-positive epoch duration")

    out_len = int(round(dur_s * tgt_fs))
    st_256 = max(0, int(round((float(start_native) / nat_fs + drop_s) * tgt_fs)))
    en_256 = st_256 + out_len

    seg = qc.signal_uv[:, st_256 : min(en_256, sig_total)]
    if seg.shape[1] < out_len:
        seg = np.pad(seg, ((0, 0), (0, out_len - seg.shape[1])), mode="constant")
    else:
        seg = np.ascontiguousarray(seg, dtype=np.float32)

    if int16_roundtrip:
        inv_scale = 32767.0 / float(max_abs_uv)
        scale_uv_per_lsb = float(max_abs_uv) / 32767.0
        quant = np.clip(np.rint(seg * inv_scale), -32767, 32767).astype(np.int16, copy=False)
        seg = (quant.astype(np.float32) * scale_uv_per_lsb).astype(np.float32, copy=False)

    # Intersect pretraining 15 s QC channel masks across windows overlapping [st_256, en_256).
    qc_win_len = int(round(float(qc_window_seconds) * tgt_fs))
    overlap_ws = [
        w
        for w, ws in enumerate(qc.window_starts.tolist())
        if int(ws) < en_256 and (int(ws) + qc_win_len) > st_256
    ]
    if overlap_ws:
        ch_valid = np.all(qc.channel_window_valid[overlap_ws], axis=0).astype(bool)
    else:
        ch_valid = np.isfinite(seg).all(axis=-1) & (seg.std(axis=-1) >= 0.1)
    if not ch_valid.any():
        ch_valid = np.isfinite(seg).all(axis=-1)
        if not ch_valid.any():
            ch_valid = np.ones(n_channels, dtype=bool)

    # Epoch-level log-RMS before robust normalization (preserves slow-wave & ictal amplitude).
    ep_rms = np.sqrt(np.mean(seg.astype(np.float64) ** 2, axis=-1) + 1e-12)
    ep_log_rms = np.log(ep_rms + 1e-6).astype(np.float32)
    sel_rms = ep_log_rms[ch_valid]
    rms_feat = np.array([float(np.mean(sel_rms)), float(np.std(sel_rms))], dtype=np.float32)

    # Exact shards.py:1483-1498 normalization and invalid-channel zeroing.
    seg_norm = (seg - qc.channel_median[:, None]) / qc.channel_iqr[:, None]
    if clamp is not None:
        seg_norm = np.clip(seg_norm, -float(clamp), float(clamp))
    seg_norm = np.where(ch_valid[:, None], seg_norm, 0.0).astype(np.float32, copy=False)
    return seg_norm, ch_valid.astype(bool), rms_feat

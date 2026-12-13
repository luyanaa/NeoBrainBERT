"""Benchmark block compression ratios and decode cost for EEG shards.

Answers the question the streaming plan left open: how much do zstd / zlib /
delta-encoding actually save on *real* EEG distributions (not synthetic
noise), at what CPU cost, as a function of block size.  Run:

    .venv/bin/python scripts/benchmark_shard_compression.py INPUT.edf [...]

Each input is ingested through the exact production path (PreprocessConfig +
ShardWriter) once per codec configuration into a temp corpus; ratios are
measured on sealed shard bytes.  The random-read cost simulates sampler-style
shuffled window access through ShardedEEGDataset.

Data-provenance caveat: whatever files you pass define the measurement.  The
streaming plan calls for separate numbers on TUH (clinical 19ch), HBN
(high-density 128ch) and NMT — do not generalise a single-file result across
distributions.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neobert.eeg.shards import ShardWriter, ShardedEEGDataset  # noqa: E402
from neobert.eeg.preprocess import PreprocessConfig  # noqa: E402
from neobert.eeg.shardcodec import codecs_available  # noqa: E402


def load_records(path: Path):
    """Load one EDF/BDF/VHDR file as (signal_uv float64, channel_names, sfreq)."""
    import mne

    suffix = path.suffix.lower()
    if suffix in (".edf", ".bdf"):
        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    elif suffix == ".vhdr":
        raw = mne.io.read_raw_brainvision(path, preload=True, verbose="ERROR")
    else:
        raise ValueError(f"unsupported format {suffix} for {path}")
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    if len(picks) == 0:
        picks = np.arange(len(raw.ch_names))
    data = raw.get_data(picks=picks) * 1e6  # volts -> microvolts
    names = [raw.ch_names[p] for p in picks]
    return data.astype(np.float64), names, float(raw.info["sfreq"])


def build_and_measure(signal, names, sfreq, compression, delta, block_bytes, level, tmpdir):
    cfg = PreprocessConfig()
    root = Path(tmpdir) / f"c-{compression}-{int(delta)}-{block_bytes}-{level}"
    writer = ShardWriter(
        root,
        config=cfg,
        compression=compression,
        delta_encode=delta,
        block_target_bytes=block_bytes,
        compression_level=level,
    )
    n_windows = writer.add_record(
        signal, names, sfreq,
        dataset_id="bench", subject_id="sub01", split="train",
        # Compression is invariant to electrode geometry; bipolar montages
        # (CHB-MIT double-banana) have no template coords, so pass zeros.
        coords=np.zeros((signal.shape[0], 3), dtype=np.float32),
    )
    writer.finalize()
    shard_files = sorted((root / "shards").rglob("*.bin"))
    payload = sum(f.stat().st_size for f in shard_files)

    # Random-read cost: shuffled window order, like the batch sampler draws.
    ds = ShardedEEGDataset(root, split="train", verify=True)
    order = np.random.default_rng(0).permutation(len(ds))
    t0 = time.perf_counter()
    for i in order:
        ds[int(i)]
    read_s = time.perf_counter() - t0
    return {
        "codec": compression,
        "delta": bool(delta),
        "block_kib": block_bytes // 1024,
        "level": level,
        "windows": int(n_windows),
        "payload_bytes": int(payload),
        "read_ms_per_window": 1000.0 * read_s / max(len(ds), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="EDF/BDF/VHDR files")
    parser.add_argument("--block-kib", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--quick", action="store_true", help="only zstd-3+delta at 256KiB")
    args = parser.parse_args()

    if not codecs_available()["zstd"]:
        print("WARNING: zstandard not installed; zstd rows will be skipped", file=sys.stderr)

    rows = []
    for path in args.inputs:
        signal, names, sfreq = load_records(path)
        hours = signal.shape[1] / sfreq / 3600.0
        print(f"{path.name}: {signal.shape[0]}ch @ {sfreq}Hz, {hours:.2f}h", file=sys.stderr)

        with tempfile.TemporaryDirectory() as td:
            baseline = build_and_measure(signal, names, sfreq, "none", False, 256 * 1024, 0, td)
            baseline["file"] = path.name
            rows.append(baseline)

            configs = []
            for blk in args.block_kib:
                if codecs_available()["zstd"]:
                    configs.append(("zstd", True, blk * 1024, 3))
                    configs.append(("zstd", False, blk * 1024, 3))
                configs.append(("zlib", True, blk * 1024, 6))
            if codecs_available()["zstd"] and not args.quick:
                configs.append(("zstd", True, 256 * 1024, 9))
            if args.quick:
                configs = [c for c in configs if c[0] == "zstd" and c[1] and c[2] == 256 * 1024]

            for codec, delta, blk, level in configs:
                try:
                    row = build_and_measure(signal, names, sfreq, codec, delta, blk, level, td)
                except Exception as error:  # pragma: no cover - report and continue
                    print(f"  {codec}/delta={delta}/blk={blk//1024}KiB failed: {error}", file=sys.stderr)
                    continue
                row["file"] = path.name
                rows.append(row)

    for row in rows:
        row["ratio"] = round(
            next(r["payload_bytes"] for r in rows
                 if r["file"] == row["file"] and r["codec"] == "none")
            / max(row["payload_bytes"], 1), 3
        )

    print(json.dumps(rows, indent=2))
    print()
    print(f"{'file':<28} {'codec':<6} {'delta':<6} {'blkKiB':>6} {'lvl':>3} {'ratio':>6} {'ms/win':>8}")
    for row in rows:
        print(
            f"{row['file']:<28} {row['codec']:<6} {str(row['delta']):<6} "
            f"{row['block_kib']:>6} {row['level']:>3} {row['ratio']:>6} "
            f"{row['read_ms_per_window']:>8.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

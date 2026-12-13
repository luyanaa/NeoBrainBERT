"""Tests for step 5a: block-compressed shards and stratified time sampling.

Covers bitwise roundtrip of compressed corpora against raw corpora, block-
boundary rotation, the verifier's compressed path, LRU block cache eviction,
corruption detection, and the producer's per-subject stratified budget.
"""

from __future__ import annotations

import numpy as np
import json
import pickle
import pytest
import torch

from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.producer import Producer, stratified_window_indices
from neobert.eeg.shardcodec import (
    CODEC_ZLIB,
    CODEC_ZSTD,
    compress_block,
    decompress_block,
    delta_decode,
    delta_encode,
    shuffle_bytes,
    unshuffle_bytes,
)
from neobert.eeg.shards import ShardWriter, ShardedEEGDataset, verify_shard_corpus

CH19 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
    "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2",
]

CFG = PreprocessConfig(window_seconds=5.0, target_sfreq=100.0)


def _signal(seed: int, duration_sec: float = 30.0, n_channels: int = 19):
    rng = np.random.default_rng(seed)
    t = np.arange(int(100 * duration_sec)) / 100.0
    return np.stack(
        [
            30 * np.sin(2 * np.pi * 10 * t + seed) + 8 * rng.standard_normal(len(t))
            for _ in range(n_channels)
        ]
    ).astype(np.float64)


def _build(root, compression, delta, seed=0, nsubj=3, duration_sec=30.0, **writer_kw):
    writer = ShardWriter(
        root,
        config=CFG,
        compression=compression,
        delta_encode=delta,
        manifest_format="jsonl",
        **writer_kw,
    )
    for s in range(nsubj):
        writer.add_record(
            _signal(seed + s, duration_sec),
            CH19, 100.0,
            dataset_id="synth", subject_id=f"sub{s:02d}", split="train",
        )
    return writer.finalize()


def test_delta_codec_roundtrip_exact():
    rng = np.random.default_rng(0)
    x = rng.integers(-2000, 2000, size=(19, 500), dtype=np.int16)
    assert np.array_equal(x, delta_decode(delta_encode(np.ascontiguousarray(x))))
    # extremes must survive two's-complement wraparound
    edge = np.array([[-32768, 32767, -32768, 0, 32767]], dtype=np.int16)
    assert np.array_equal(edge, delta_decode(delta_encode(np.ascontiguousarray(edge))))


def test_block_codec_roundtrip_exact():
    rng = np.random.default_rng(0)
    raw = rng.integers(-3000, 3000, size=10_000, dtype=np.int16).tobytes()
    for codec in (CODEC_ZSTD, CODEC_ZLIB):
        blob = compress_block(raw, codec)
        assert decompress_block(blob, codec, len(raw)) == raw


def test_shuffle_codec_roundtrip_exact():
    rng = np.random.default_rng(1)
    raw = rng.integers(-3000, 3000, size=10_000, dtype=np.int16).tobytes()
    assert unshuffle_bytes(shuffle_bytes(raw)) == raw
    # Odd sizes must fail closed, never silently truncate.
    with pytest.raises(ValueError, match="whole number"):
        shuffle_bytes(raw + b"\x00")
    for codec in (CODEC_ZSTD, CODEC_ZLIB):
        blob = compress_block(raw, codec, shuffle=True)
        assert decompress_block(blob, codec, len(raw), shuffle=True) == raw
        # Shuffle order matters: unshuffled decode of a shuffled block is garbage.
        assert decompress_block(blob, codec, len(raw), shuffle=False) != raw


def test_shuffle_improves_ratio_on_slow_drift():
    """The shuffle transform must EARN its flag: on drift-dominated EEG-like
    int16 (small deltas, big sign-byte redundancy) shuffle+delta compresses
    strictly smaller than delta alone.  Synthetic white noise is allowed to
    be indifferent — the transform exists for real signal structure."""
    fs, seconds, channels = 256, 60, 19
    t = np.arange(fs * seconds) / fs
    rng = np.random.default_rng(2)
    signal = np.zeros((channels, fs * seconds), dtype=np.float64)
    for ch in range(channels):
        drift = np.cumsum(rng.standard_normal(fs * seconds)) * 0.02
        signal[ch] = (
            40 * np.sin(2 * np.pi * 10 * t + ch)   # alpha-ish
            + 12 * np.sin(2 * np.pi * 3 * t)       # slow
            + drift * 30
            + rng.standard_normal(fs * seconds) * 0.5  # drift-dominated: shuffle's target
        )
    x = np.clip(np.rint(signal), -32767, 32767).astype(np.int16)
    delta = delta_encode(np.ascontiguousarray(x))
    raw = delta.tobytes()

    plain = len(compress_block(raw, CODEC_ZSTD))
    shuffled = len(compress_block(raw, CODEC_ZSTD, shuffle=True))
    # Measured on this structure: ratio ~0.944.  The gain is modest (a few
    # percent) — shuffle is off by default; this test pins that it is real
    # and in the right direction, not that it is dramatic.
    assert shuffled < plain * 0.96, (
        f"shuffle must beat plain compression on drift EEG: {shuffled} vs {plain}"
    )
    # And the composed pipeline inverts exactly.
    blob = compress_block(raw, CODEC_ZSTD, shuffle=True)
    back = decompress_block(blob, CODEC_ZSTD, len(raw), shuffle=True)
    assert back == raw
    arr = delta_decode(np.frombuffer(back, dtype=np.int16).reshape(channels, -1))
    assert np.array_equal(arr, x)


def test_shuffle_compressed_corpus_bitwise(tmp_path):
    """shuffle_encode=True corpora read back bit-identical to raw corpora."""
    comp = tmp_path / "comp"
    raw = tmp_path / "raw"
    writer_c = ShardWriter(
        comp, config=CFG, compression="zstd", delta_encode=True,
        shuffle_encode=True, manifest_format="jsonl",
    )
    writer_r = ShardWriter(raw, config=CFG, compression="none", manifest_format="jsonl")
    for s in range(3):
        sig = _signal(7 + s, 30.0)
        writer_c.add_record(sig, CH19, 100.0, dataset_id="synth",
                            subject_id=f"sub{s:02d}", split="train")
        writer_r.add_record(sig, CH19, 100.0, dataset_id="synth",
                            subject_id=f"sub{s:02d}", split="train")
    writer_c.finalize()
    writer_r.finalize()
    meta = verify_shard_corpus(comp)
    assert meta["counts"]["windows"] > 0
    # The footer records the shuffle flag.
    shard_bin = next((comp / "shards" / "train").rglob("B0_*.bin"))
    import neobert.eeg.shardcodec as sc
    assert sc.read_compressed_header(shard_bin)["shuffle"] is True
    ds_c = ShardedEEGDataset(comp, split="train", verify=True)
    ds_r = ShardedEEGDataset(raw, split="train", verify=True)
    assert len(ds_c) == len(ds_r) and len(ds_c) > 0
    for i in range(len(ds_c)):
        assert torch.equal(ds_c[i]["patches"], ds_r[i]["patches"]), f"window {i} differs"


def test_compressed_roundtrip_bitwise(tmp_path):
    """Every patch tensor must be bit-identical between compressed and raw
    corpora of the same input — compression is a storage detail, not a data
    transformation."""
    comp = tmp_path / "comp"
    raw = tmp_path / "raw"
    _build(comp, "zstd", True)
    _build(raw, "none", False)
    meta = verify_shard_corpus(comp)
    assert meta["counts"]["windows"] > 0
    ds_c = ShardedEEGDataset(comp, split="train", verify=True)
    ds_r = ShardedEEGDataset(raw, split="train", verify=True)
    assert len(ds_c) == len(ds_r) and len(ds_c) > 0
    for i in range(len(ds_c)):
        assert torch.equal(ds_c[i]["patches"], ds_r[i]["patches"]), f"window {i} differs"
        assert torch.equal(ds_c[i]["coords"], ds_r[i]["coords"])


def test_rotation_at_block_boundaries_bitwise(tmp_path):
    """Rotation may only happen at block boundaries; force several shards with
    a small cap and confirm the windows survive intact."""
    comp = tmp_path / "comp"
    raw = tmp_path / "raw"
    kw = dict(max_shard_bytes=600_000, block_target_bytes=64 * 1024)
    meta_c = _build(comp, "zstd", True, seed=1, nsubj=8, duration_sec=60.0, **kw)
    _build(raw, "none", False, seed=1, nsubj=8, duration_sec=60.0, max_shard_bytes=600_000)
    assert meta_c["counts"]["shards"] >= 2, "rotation did not trigger"
    ds_c = ShardedEEGDataset(comp, split="train", verify=True)
    ds_r = ShardedEEGDataset(raw, split="train", verify=True)
    assert len(ds_c) == len(ds_r)
    uids_c = sorted(ds_c.row(i)["window_uid"] for i in range(len(ds_c)))
    uids_r = sorted(ds_r.row(i)["window_uid"] for i in range(len(ds_r)))
    assert uids_c == uids_r
    for i in range(len(ds_c)):
        assert torch.equal(ds_c[i]["patches"], ds_r[i]["patches"])


def test_block_cache_byte_bound(tmp_path):
    """block_cache_bytes caps RSS regardless of block size; hits don't
    double-count; eviction never corrupts."""
    comp = tmp_path / "comp"
    raw = tmp_path / "raw"
    kw = dict(max_shard_bytes=600_000, block_target_bytes=64 * 1024)
    _build(comp, "zstd", True, seed=1, nsubj=8, duration_sec=60.0, **kw)
    _build(raw, "none", False, seed=1, nsubj=8, duration_sec=60.0, max_shard_bytes=600_000)
    cap = 200_000  # ~3 blocks of 64 KiB target — forces byte-driven eviction
    ds_c = ShardedEEGDataset(
        comp, split="train", verify=True,
        block_cache_capacity=10_000,  # count bound must NOT be the limiter here
        block_cache_bytes=cap,
    )
    ds_r = ShardedEEGDataset(raw, split="train", verify=True)

    order = np.random.default_rng(3).permutation(len(ds_c))
    max_seen = 0
    for i in order:
        assert torch.equal(ds_c[int(i)]["patches"], ds_r[int(i)]["patches"])
        max_seen = max(max_seen, ds_c._blocks_bytes)
        assert ds_c._blocks_bytes <= cap, f"byte bound violated: {ds_c._blocks_bytes}"
    assert max_seen > cap // 2, "cache never filled — test is vacuous"

    # Re-reading the same window (hits) must not grow the accounting.
    i0 = int(order[0])
    ds_c[i0]
    before = ds_c._blocks_bytes
    for _ in range(5):
        ds_c[i0]
    assert ds_c._blocks_bytes == before, "hit double-counted bytes"

    # Pickle roundtrip resets byte accounting with the cache.
    ds2 = pickle.loads(pickle.dumps(ds_c))
    assert ds2._blocks_bytes == 0 and len(ds2._blocks) == 0
    assert ds2.block_cache_bytes == cap


def test_block_lru_eviction_still_correct(tmp_path):
    """A capacity-1 block cache must thrash but never corrupt."""
    comp = tmp_path / "comp"
    raw = tmp_path / "raw"
    kw = dict(max_shard_bytes=600_000, block_target_bytes=64 * 1024)
    _build(comp, "zstd", True, seed=1, nsubj=8, duration_sec=60.0, **kw)
    _build(raw, "none", False, seed=1, nsubj=8, duration_sec=60.0, max_shard_bytes=600_000)
    ds_c = ShardedEEGDataset(comp, split="train", verify=True, block_cache_capacity=1)
    ds_r = ShardedEEGDataset(raw, split="train", verify=True)
    # a shuffled order maximises misses; correctness must not depend on hits
    order = np.random.default_rng(0).permutation(len(ds_c))
    for i in order:
        assert torch.equal(ds_c[int(i)]["patches"], ds_r[int(i)]["patches"])


def test_corrupt_block_detected(tmp_path):
    comp = tmp_path / "comp"
    _build(comp, "zstd", True)
    shard = next((comp / "shards").rglob("*.bin"))
    blob = bytearray(shard.read_bytes())
    blob[100] ^= 0xFF  # flip a byte inside the first compressed block
    shard.write_bytes(bytes(blob))
    ds = ShardedEEGDataset(comp, split="train", verify=False)
    with pytest.raises(Exception):
        ds[0]


def test_small_corpus_finalize(tmp_path):
    """A corpus smaller than one block never opens a shard handle during the
    write loop; finalize must still seal it (regression for seal-keys bug)."""
    comp = tmp_path / "comp"
    _build(comp, "zstd", True, nsubj=1, duration_sec=10.0)
    ds = ShardedEEGDataset(comp, split="train", verify=True)
    assert len(ds) > 0


# ---------------------------------------------------------------------------
# stratified time sampling


def test_stratified_indices_cover_full_timeline():
    n, budget = 1000, 100
    idx = stratified_window_indices(n, budget, seed=42)
    assert idx.size <= budget
    # coverage: every 1/10th of the timeline must contribute picks — taking
    # the first-budget windows (the naive truncation) cannot do this.
    for decile in range(10):
        lo, hi = decile * n // 10, (decile + 1) * n // 10
        assert np.any((idx >= lo) & (idx < hi)), f"decile {decile} empty"
    assert idx[0] < n // budget  # starts near the head
    assert idx[-1] >= n - n // budget - 1  # reaches the tail


def test_stratified_indices_deterministic_and_budgeted():
    a = stratified_window_indices(500, 50, seed=7)
    b = stratified_window_indices(500, 50, seed=7)
    assert np.array_equal(a, b)
    assert a.size <= 50
    # different seeds move positions but keep coverage
    c = stratified_window_indices(500, 50, seed=8)
    assert c.size <= 50
    # budget >= n takes everything, exactly
    full = stratified_window_indices(30, 50, seed=1)
    assert np.array_equal(full, np.arange(30))

def _budget_producer_config(tmp_path, budget_hours, **extra):
    stream = {
        "cache_dir": str(tmp_path / "cache"),
        "staging_dir": str(tmp_path / "staging"),
        "quota_bytes": 512 * 1024**2,
        "generation_target_hours": 100.0,  # never reached: source exhausts first
        "val_target_hours": 100.0,
        "val_fraction": 0.1,
        "max_prefetch_ahead": 100,
        "backpressure_poll_seconds": 0.02,
        "manifest_format": "jsonl",
        "subject_budget_hours": budget_hours,
        "preprocess": {"window_seconds": 5.0, "target_sfreq": 100.0},
    }
    stream.update(extra)
    return {
        "sources": [
            {
                "name": "syn",
                "kind": "synthetic",
                "n_subjects": 10,
                "duration_sec": 600.0,
                "sessions_per_subject": 1,
                "seed": 7,
                "dataset_id": "synthetic",
            }
        ],
        "stream": stream,
    }



def _advance_view(tmp_path):
    """Advance the cache through every registered generation and return the
    final view path — the way the streaming consumer materialises the corpus.
    """
    from neobert.eeg.cache import ShardCache

    cache = ShardCache(
        tmp_path / "cache", quota_bytes=512 * 1024**2
    )
    gens = [
        row[0]
        for row in cache.db.execute(
            "SELECT generation FROM metadata WHERE generation >= 0 ORDER BY generation"
        ).fetchall()
    ]
    assert gens, "producer registered no generations"
    cache.advance_generation(gens[0])
    for gen in gens[1:]:
        cache.advance_generation(gen)
    cache.close()
    view = tmp_path / "cache" / "view"
    assert view.is_dir()
    return view


def test_producer_subject_budget_stratified(tmp_path):
    """With a 1-minute budget (= 12 windows of 5s) per subject, each subject
    must contribute at most 12 windows, and the picks must be spread across
    the 10-minute recording — first-N truncation would write 12 consecutive
    windows, detectable as uniform byte_offset strides."""
    config = _budget_producer_config(tmp_path, 1 / 60)  # 1 min = 12 windows
    with Producer(config) as producer:
        producer.run()

    view = _advance_view(tmp_path)
    ds = ShardedEEGDataset(view, split="train", verify=False)
    assert len(ds) > 0

    per_subject: dict[str, int] = {}
    per_recording: dict[int, list[int]] = {}
    for i in range(len(ds)):
        row = ds.row(i)
        canon = row.get("canonical_subject_id") or f"{row['dataset_id']}::{row['subject_index']}"
        per_subject[canon] = per_subject.get(canon, 0) + 1
        per_recording.setdefault(int(row["recording_id"]), []).append(int(row["window_index"]))

    budget_windows = 12
    assert per_subject, "no windows landed"
    over = {s: n for s, n in per_subject.items() if n > budget_windows}
    assert not over, f"subjects over budget: {over}"

    # Stratification discriminative test: the 10-minute recording holds 120
    # window slots; head-truncation would fill indices 0..11 contiguously.
    # Time-stratified picks must instead span most of the timeline and skip.
    n_spread = 0
    for rec_id, indices in per_recording.items():
        indices = sorted(indices)
        span = indices[-1] - indices[0]
        contiguous = len(indices) == span + 1
        if span > 60 and not contiguous:
            n_spread += 1
    assert n_spread >= max(1, len(per_recording) // 2), (
        f"only {n_spread}/{len(per_recording)} recordings are time-spread; "
        "sampling looks like head-truncation"
    )


def test_producer_per_dataset_budget_override(tmp_path):
    """A per-dataset cap must override the (absent) default: unbudgeted
    default + budgeted dataset means exactly the per-dataset cap applies."""
    config = _budget_producer_config(
        tmp_path, 0.0,  # default unlimited
        subject_budget_hours_by_dataset={"synthetic": 1 / 60},
    )
    # subject_budget_hours=0 means unlimited default, but the by-dataset map
    # still installs the selector.
    with Producer(config) as producer:
        assert producer.subject_budget_windows is None
        assert producer.subject_budget_windows_by_dataset.get("synthetic") == 12
        producer.run()
    from neobert.eeg.cache import ShardCache

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    used = cache.usage_totals()
    cache.close()
    assert used, "per-dataset budget never engaged"
    assert all(0 < v <= 12 for v in used.values())


def test_producer_budget_usage_persisted(tmp_path):
    config = _budget_producer_config(tmp_path, 1 / 60)
    with Producer(config) as producer:
        producer.run()
    # P0-1: usage now persists in the cache database (committed + pending),
    # not the JSON counters — the SQLite ledger is what survives crashes
    # atomically with generation metadata.
    from neobert.eeg.cache import ShardCache

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    used = cache.usage_totals()
    cache.close()
    assert used, "subject budget usage not persisted"
    assert all(0 < v <= 12 for v in used.values())


def test_producer_compression_end_to_end(tmp_path):
    """Streaming production with compression on must yield a readable,
    verifiable corpus."""
    config = _budget_producer_config(tmp_path, 1 / 60, compression="zstd", compression_delta=True)
    with Producer(config) as producer:
        producer.run()
    view = _advance_view(tmp_path)
    meta = verify_shard_corpus(view)
    assert meta["counts"]["windows"] > 0
    ds = ShardedEEGDataset(view, split="train", verify=False)
    sample = ds[0]
    assert sample["patches"].ndim == 3

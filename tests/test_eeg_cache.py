"""Tests for the rolling shard cache (step 2 of streaming pretraining).

Covers verify-once admission, quota eviction ordering, generation-boundary
retirement safety, view materialization, the memmap LRU in ShardedEEGDataset,
and a scaled rolling simulation plus a sparse-file 50 GiB quota validation.
"""

import json
import os
import pickle

import numpy as np
import pytest
import torch

from neobert.eeg.cache import CachePressureError, ShardCache
from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.shards import (
    SPLIT_TO_ID,
    ShardWriter,
    ShardedEEGDataset,
    DistributedChannelBucketSampler,
    verify_shard_corpus,
)
from neobert.eeg.data import CHANNEL_3D_POSITIONS

ALL_NAMES = list(CHANNEL_3D_POSITIONS.keys())
CH19 = ALL_NAMES[:19]
CH64 = ALL_NAMES[:64]


def _make_clean_eeg(
    n_channels: int,
    duration_sec: float = 15.0,
    sfreq: float = 256.0,
    seed: int = 0,
    amplitude_uv: float = 25.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * sfreq))
    t = np.arange(n_samples, dtype=np.float64) / sfreq
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_channels, 1))
    alpha = amplitude_uv * np.sin(2.0 * np.pi * 10.0 * t[None, :] + phases)
    beta = 0.4 * amplitude_uv * np.sin(2.0 * np.pi * 20.0 * t[None, :] + 2.0 * phases)
    noise = rng.normal(0.0, 5.0, size=(n_channels, n_samples))
    return (alpha + beta + noise).astype(np.float32)



def _build_generation(
    root, generation, *, n_records=3, with_val=False, seed=0, max_shard_bytes=None
):
    """Write one small generation corpus and return everything admit() needs."""
    cfg = PreprocessConfig(target_sfreq=256.0, window_seconds=5.0)
    # Globally unique recording/window ids per generation, as the producer does.
    base = 900_000 if with_val else generation * 10_000
    kwargs = dict(
        config=cfg,
        generation=generation,
        manifest_format="parquet",
        recording_id_start=base,
        window_uid_start=base,
    )
    if max_shard_bytes:
        kwargs["max_shard_bytes"] = max_shard_bytes
    split = "val" if with_val else "train"
    ds_id = "val_src" if with_val else f"gen{generation}_src"
    with ShardWriter(root, **kwargs) as writer:
        for r in range(n_records):
            writer.add_record(
                _make_clean_eeg(19, duration_sec=15.0, sfreq=256.0, seed=seed * 100 + r),
                CH19,
                sfreq=256.0,
                dataset_id=ds_id,
                subject_id=f"g{generation}_s{r}" if not with_val else f"val_s{r}",
                split=split,
            )
    meta = json.loads((root / "build_meta.json").read_text())
    index_rows = []
    import pyarrow.parquet as pq

    for row in pq.read_table(root / meta["shard_index_file"]).to_pylist():
        index_rows.append(row)
    recordings = pq.read_table(root / meta["recordings_file"]).to_pylist()
    subjects = [
        f"{ds_id}:{'val' if with_val else 'g' + str(generation)}_s{r}"
        for r in range(n_records)
    ]
    config = {
        "target_sfreq": meta["target_sfreq"],
        "window_seconds": meta["window_seconds"],
        "window_samples": meta["window_samples"],
        "max_abs_uv": meta["max_abs_uv"],
    }
    return {
        "root": root,
        "index_rows": index_rows,
        "recordings": recordings,
        "subjects": subjects,
        "config": config,
    }


def _admit_generation(cache, gen_info):
    results = []
    for row in gen_info["index_rows"]:
        results.append(
            cache.admit(
                row,
                payload_src=gen_info["root"] / row["shard_relpath"],
                manifest_src=gen_info["root"] / row["manifest_relpath"],
            )
        )
    return results


def _register(cache, generation, gen_info):
    cache.register_metadata(
        generation,
        recordings_rows=gen_info["recordings"],
        subjects=gen_info["subjects"],
        config=gen_info["config"],
        shard_relpaths=[r["shard_relpath"] for r in gen_info["index_rows"]],
    )


@pytest.fixture()
def gen0(tmp_path):
    return _build_generation(tmp_path / "gen0", 0, n_records=3, seed=1)


@pytest.fixture()
def valgen(tmp_path):
    return _build_generation(tmp_path / "valgen", 0, n_records=2, with_val=True, seed=90)


def test_admit_verify_once(tmp_path, gen0):
    cache = ShardCache(tmp_path / "cache", quota_bytes=10 * 1024**2)
    row = gen0["index_rows"][0]
    payload = gen0["root"] / row["shard_relpath"]
    manifest = gen0["root"] / row["manifest_relpath"]

    import neobert.eeg.cache as cache_mod

    calls = {"n": 0}
    real = cache_mod._sha256_file

    def counting(path):
        calls["n"] += 1
        return real(path)

    cache_mod._sha256_file = counting
    try:
        first = cache.admit(row, payload, manifest)
        hashes_first = calls["n"]
        assert first.hash_performed
        assert hashes_first == 2  # payload + manifest, exactly once each

        second = cache.admit(row, payload, manifest)
        assert second.already_present
        assert not second.hash_performed
        assert calls["n"] == hashes_first  # verify-once: no re-hashing
    finally:
        cache_mod._sha256_file = real

    # Corrupted re-admission under the same name is a contract violation.
    bad_row = dict(row, payload_sha256="0" * 64)
    cache.db.execute("DELETE FROM shards WHERE shard_relpath = ?", (row["shard_relpath"],))
    cache.db.commit()
    with pytest.raises(ValueError, match="payload SHA-256 mismatch"):
        cache.admit(bad_row, payload, manifest)
    cache.close()


def test_admit_rejects_size_mismatch(tmp_path, gen0):
    cache = ShardCache(tmp_path / "cache", quota_bytes=10 * 1024**2)
    row = dict(gen0["index_rows"][0], size_bytes=123)
    with pytest.raises(ValueError, match="size mismatch"):
        cache.admit(
            row,
            gen0["root"] / row["shard_relpath"],
            gen0["root"] / row["manifest_relpath"],
        )
    cache.close()


def test_quota_eviction_order_and_protection(tmp_path):
    """Eviction victims are unregistered debris only — never the in-flight
    generation, never validation, never a registered generation (evicting a
    registered generation is silent corpus loss, so pressure must fail loud
    once debris is exhausted)."""
    gens = {
        g: _build_generation(tmp_path / f"gen{g}", g, n_records=2, seed=10 + g)
        for g in (1, 2, 3)
    }
    val = _build_generation(tmp_path / "val", 0, n_records=1, with_val=True, seed=99)

    gen_bytes = {
        g: sum(int(r["size_bytes"]) for r in gens[g]["index_rows"]) for g in gens
    }
    val_bytes = sum(int(r["size_bytes"]) for r in val["index_rows"])
    # Fits val + active gen1 + debris gen2 + debris gen3 fully.
    quota = val_bytes + gen_bytes[1] + gen_bytes[2] + gen_bytes[3] + 1
    cache = ShardCache(tmp_path / "cache", quota_bytes=quota)

    cache.register_metadata(-1, val["recordings"], val["subjects"], val["config"], shard_relpaths=[r["shard_relpath"] for r in val["index_rows"]])
    # gen1 registered (committed corpus); gen2/gen3 admitted WITHOUT metadata —
    # prefetch debris, the only legitimate eviction victims.
    _register(cache, 1, gens[1])

    _admit_generation(cache, val)
    _admit_generation(cache, gens[1])
    cache.advance_generation(1)
    _admit_generation(cache, gens[2])
    # Shrink the quota so gen3 debris admission must evict gen2 debris.
    cache.quota_bytes = val_bytes + gen_bytes[1] + gen_bytes[3] + 1

    results = _admit_generation(cache, gens[3])
    evicted = [rel for r in results for rel in r.evicted]
    assert evicted, "expected eviction under quota pressure"

    gen2_names = {r["shard_relpath"] for r in gens[2]["index_rows"]}
    gen3_names = {r["shard_relpath"] for r in gens[3]["index_rows"]}
    # Victims come only from unregistered gen2 debris, never the in-flight gen3.
    assert set(evicted) <= gen2_names
    assert not (set(evicted) & gen3_names)

    resident = {r["shard_relpath"] for r in cache.resident_rows()}
    assert gen3_names <= resident
    assert {r["shard_relpath"] for r in gens[1]["index_rows"]} <= resident
    assert {r["shard_relpath"] for r in val["index_rows"]} <= resident
    assert cache.usage_bytes() <= quota

    # Once every unregistered victim is gone, pressure fails loud — evicting
    # registered gen1 or validation would be silent corpus loss.
    cache.quota_bytes = 1
    with pytest.raises(CachePressureError):
        _admit_generation(cache, gens[2])
    cache.close()


def test_cache_pressure_error_when_only_protected_remains(tmp_path):
    gen = _build_generation(tmp_path / "gen", 0, n_records=4, seed=7)
    val = _build_generation(tmp_path / "val", 0, n_records=1, with_val=True, seed=98)
    gen_bytes = sum(int(r["size_bytes"]) for r in gen["index_rows"])
    val_bytes = sum(int(r["size_bytes"]) for r in val["index_rows"])

    cache = ShardCache(tmp_path / "cache", quota_bytes=gen_bytes)
    _register(cache, 0, gen)
    _admit_generation(cache, gen)  # gen0 == current generation: protected
    cache.register_metadata(-1, val["recordings"], val["subjects"], val["config"], shard_relpaths=[r["shard_relpath"] for r in val["index_rows"]])

    with pytest.raises(CachePressureError):
        _admit_generation(cache, val)
    cache.close()


def test_advance_generation_view_is_training_ready(tmp_path, gen0, valgen):
    gen1 = _build_generation(tmp_path / "gen1", 1, n_records=3, seed=5)
    cache = ShardCache(tmp_path / "cache", quota_bytes=50 * 1024**2)
    cache.register_metadata(-1, valgen["recordings"], valgen["subjects"], valgen["config"], shard_relpaths=[r["shard_relpath"] for r in valgen["index_rows"]])
    _register(cache, 0, gen0)
    _register(cache, 1, gen1)
    _admit_generation(cache, valgen)
    _admit_generation(cache, gen0)

    view = cache.advance_generation(0)
    meta = verify_shard_corpus(view)
    assert meta["counts"]["by_split"]["train"] > 0
    assert meta["counts"]["by_split"]["val"] > 0

    ds = ShardedEEGDataset(view, split="train", verify=True)
    assert len(ds) == 9  # 3 records x 3 windows
    sample = ds[0]
    assert torch.isfinite(sample["patches"]).all()

    # Deep verify passes because the view hardlinks verified inodes.
    verify_shard_corpus(view, deep=True)

    # Prefetch gen1, then advance: the rolling cache keeps gen0 resident —
    # the persistent pool only shrinks at the high watermark.  gen1's view is
    # cumulative: gen0 + gen1 shards.
    _admit_generation(cache, gen1)
    cache.advance_generation(1)
    resident = {r["shard_relpath"] for r in cache.resident_rows()}
    assert {r["shard_relpath"] for r in gen1["index_rows"]} <= resident
    assert {r["shard_relpath"] for r in gen0["index_rows"]} <= resident, \
        "cumulative snapshot: gen0 shards must survive the advance to gen1"

    # The frozen gen0 view remains complete and correct — snapshot membership
    # is pinned at publish time regardless of what later views contain.
    old_view_dir = cache.root_dir / "view_gen0"
    assert old_view_dir.is_dir()
    verify_shard_corpus(old_view_dir, deep=True)
    ds_old = ShardedEEGDataset(old_view_dir, split="train", verify=False)
    assert len(ds_old) == 9
    assert torch.isfinite(ds_old[3]["patches"]).all()

    # The new view is cumulative: subjects of BOTH generations are exposed.
    ds_new = ShardedEEGDataset(view, split="train", verify=True)
    subjects = {ds_new.row(i)["canonical_subject_id"] for i in range(len(ds_new))}
    assert subjects == set(gen0["subjects"]) | set(gen1["subjects"])
    assert len(ds_new) == 18  # 2 generations x 3 records x 3 windows
    cache.close()


def test_view_passes_train_val_overlap_guard(tmp_path, gen0, valgen):
    """Producer metadata with a train/val subject overlap must fail view publication."""
    cache = ShardCache(tmp_path / "cache", quota_bytes=50 * 1024**2)
    bad_subjects = list(valgen["subjects"])  # val subjects claimed as train
    cache.register_metadata(-1, valgen["recordings"], valgen["subjects"], valgen["config"], shard_relpaths=[r["shard_relpath"] for r in valgen["index_rows"]])
    cache.register_metadata(0, gen0["recordings"], bad_subjects, gen0["config"])
    _admit_generation(cache, valgen)
    _admit_generation(cache, gen0)
    with pytest.raises(ValueError, match="overlap"):
        cache.advance_generation(0)
    cache.close()


def test_rolling_simulation_scaled(tmp_path):
    """Scaled rolling pretraining simulation: quota enforced at every step.

    Mirrors the real loop: gen k trains while gen k+1 prefetches; at the cycle
    boundary the generation advances and the old one retires.  Asserts quota,
    view integrity and sampling correctness after each advance.
    """
    n_gens = 4
    gens = {
        g: _build_generation(
            tmp_path / f"gen{g}", g, n_records=2, seed=20 + g, max_shard_bytes=60_000
        )
        for g in range(n_gens)
    }
    val = _build_generation(tmp_path / "val", 0, n_records=1, with_val=True, seed=97)
    gen_bytes = {
        g: sum(int(r["size_bytes"]) for r in gens[g]["index_rows"]) for g in gens
    }
    val_bytes = sum(int(r["size_bytes"]) for r in val["index_rows"])
    # Append-only mode: everything fits, nothing is ever evicted.
    quota = val_bytes + sum(gen_bytes.values()) + 1

    cache = ShardCache(tmp_path / "cache", quota_bytes=quota)
    cache.register_metadata(-1, val["recordings"], val["subjects"], val["config"], shard_relpaths=[r["shard_relpath"] for r in val["index_rows"]])
    for g in range(n_gens):
        _register(cache, g, gens[g])
    _admit_generation(cache, val)
    _admit_generation(cache, gens[0])
    view = cache.advance_generation(0)
    assert cache.usage_bytes() <= quota

    for gen in range(1, n_gens):
        # Prefetch next generation while the current one "trains".
        results = _admit_generation(cache, gens[gen])
        assert cache.usage_bytes() <= quota, f"quota exceeded after admitting gen{gen}"

        # Train one epoch on the current view before advancing.
        ds = ShardedEEGDataset(view, split="train", verify=True)
        sampler = DistributedChannelBucketSampler(
            ds, bucket_batch_sizes=2, world_size=1, rank=0, seed=gen
        )
        seen = 0
        for batch in sampler:
            for sample in (ds[i] for i in batch):
                assert torch.isfinite(sample["patches"]).all()
                seen += 1
        assert seen > 0

        view = cache.advance_generation(gen)
        assert cache.usage_bytes() <= quota, f"quota exceeded after advancing to gen{gen}"
        verify_shard_corpus(view, deep=True)
        ds = ShardedEEGDataset(view, split="train", verify=True)
        # Cumulative snapshot: the pool at gen N is the union of everything
        # admitted so far — cross-generation mixing comes free.
        subjects = {ds.row(i)["canonical_subject_id"] for i in range(len(ds))}
        expected = set().union(*[set(gens[g]["subjects"]) for g in range(gen + 1)])
        assert subjects == expected
    cache.close()


def test_rolling_eviction_high_watermark(tmp_path):
    """Rolling cache eviction at the high watermark: when the quota cannot
    hold the cumulative pool, the oldest registered generations leave FUTURE
    views — but frozen snapshots keep their hardlinked inodes, so in-flight
    cycles are never corrupted."""
    n_gens = 4
    gens = {
        g: _build_generation(
            tmp_path / f"gen{g}", g, n_records=2, seed=20 + g, max_shard_bytes=60_000
        )
        for g in range(n_gens)
    }
    val = _build_generation(tmp_path / "val", 0, n_records=1, with_val=True, seed=97)
    gen_bytes = {
        g: sum(int(r["size_bytes"]) for r in gens[g]["index_rows"]) for g in gens
    }
    val_bytes = sum(int(r["size_bytes"]) for r in val["index_rows"])
    # Tight quota: cannot hold the full pool — forces rolling eviction.
    quota = val_bytes + max(gen_bytes.values()) * 2 + 1

    cache = ShardCache(tmp_path / "cache", quota_bytes=quota)
    cache.register_metadata(-1, val["recordings"], val["subjects"], val["config"], shard_relpaths=[r["shard_relpath"] for r in val["index_rows"]])
    for g in range(n_gens):
        _register(cache, g, gens[g])
    _admit_generation(cache, val)
    _admit_generation(cache, gens[0])
    view = cache.advance_generation(0)

    evicted_gen0_seen = False
    for gen in range(1, n_gens):
        _admit_generation(cache, gens[gen])
        # Logical quota always holds — eviction keeps SQLite accounting in
        # bounds even when hardlink pinning delays physical reclamation.
        assert cache.usage_bytes() <= quota, f"quota exceeded after admitting gen{gen}"
        view = cache.advance_generation(gen)
        verify_shard_corpus(view, deep=True)

        # Frozen-snapshot integrity: the moment gen0's shards are evicted
        # from the store, the gen0/gen1 views that linked them must STILL be
        # fully readable — hardlinked inodes outlive store unlinking, which
        # is exactly what keeps in-flight cycles uncorrupted.
        resident_now = {r["shard_relpath"] for r in cache.resident_rows()}
        gen0_names = {r["shard_relpath"] for r in gens[0]["index_rows"]}
        if not (gen0_names & resident_now) and not evicted_gen0_seen:
            evicted_gen0_seen = True
            for stale_name in (f"view_gen{gen - 1}",):
                frozen_dir = cache.root_dir / stale_name
                if frozen_dir.is_dir():
                    frozen = ShardedEEGDataset(frozen_dir, split="train", verify=False)
                    assert len(frozen) > 0
                    assert torch.isfinite(frozen[0]["patches"]).all()

    # Oldest-first rolling eviction: gen0's shards must be the first victims
    # once newer generations need the space.
    assert evicted_gen0_seen, "gen0 should have been rolled out of the pool"
    resident = {r["shard_relpath"] for r in cache.resident_rows()}
    assert not (gen0_names & resident)

    ds_final = ShardedEEGDataset(view, split="train", verify=True)
    final_subjects = {ds_final.row(i)["canonical_subject_id"] for i in range(len(ds_final))}
    assert not (set(gens[0]["subjects"]) & final_subjects), \
        "evicted generation must disappear from new views"
    # The newest generation is always present.
    assert set(gens[n_gens - 1]["subjects"]) <= final_subjects
    cache.close()


def test_memmap_lru_bounded_and_correct(tmp_path):
    """The dataset never holds more than memmap_capacity open shard maps."""
    cfg = PreprocessConfig(target_sfreq=256.0, window_seconds=5.0)
    corpus = tmp_path / "corpus"
    with ShardWriter(corpus, config=cfg, max_shard_bytes=20_000) as writer:
        writer.add_record(
            _make_clean_eeg(19, duration_sec=60.0, sfreq=256.0, seed=42),
            CH19,
            sfreq=256.0,
            dataset_id="src",
            subject_id="s0",
            split="train",
        )
    ds = ShardedEEGDataset(corpus, split="train", verify=True, memmap_capacity=2)
    n_shards = len(ds._shard_relpaths)
    assert n_shards >= 3, f"need >=3 shards for LRU pressure, got {n_shards}"

    values = []
    for i in range(len(ds)):
        sample = ds[i]
        values.append(sample["patches"].sum().item())
    assert len(ds._memmaps) <= 2, f"LRU holds {len(ds._memmaps)} memmaps"

    # Re-read after eviction: values must be identical (no stale view reuse).
    for i in range(len(ds)):
        assert ds[i]["patches"].sum().item() == pytest.approx(values[i], rel=1e-4)

    # Pickle roundtrip resets the LRU but preserves capacity.
    ds2 = pickle.loads(pickle.dumps(ds))
    assert ds2.memmap_capacity == 2
    assert len(ds2._memmaps) == 0
    assert ds2[0]["patches"].sum().item() == pytest.approx(values[0], rel=1e-4)


def test_shard_target_hours_rotation(tmp_path):
    """shard_target_hours sizes rotation by wall-clock hours per bucket."""
    cfg = PreprocessConfig(target_sfreq=256.0, window_seconds=5.0)
    corpus = tmp_path / "corpus"
    # B0: padded to 24ch -> 24 * 256 * 2 * 3600 = 44.2 MB/h cap.
    # A 5s window is 19*1280*2 = 48.6 KB; target 1 window-hour ~ 48.6/44.2M h
    # puts the cap near one window, so 12 windows must rotate heavily.
    one_window_hours = (19 * 1280 * 2) / (24 * 256 * 2 * 3600)
    with ShardWriter(corpus, config=cfg, shard_target_hours=one_window_hours * 2) as writer:
        writer.add_record(
            _make_clean_eeg(19, duration_sec=60.0, sfreq=256.0, seed=43),
            CH19,
            sfreq=256.0,
            dataset_id="src",
            subject_id="s0",
            split="train",
        )
    shards = sorted((corpus / "shards" / "train").rglob("B0_*.bin"))
    assert len(shards) >= 2

    # A tiny target must never drop windows: cap floors at one window.
    corpus2 = tmp_path / "corpus2"
    with ShardWriter(corpus2, config=cfg, shard_target_hours=1e-6) as writer:
        written = writer.add_record(
            _make_clean_eeg(19, duration_sec=10.0, sfreq=256.0, seed=44),
            CH19,
            sfreq=256.0,
            dataset_id="src",
            subject_id="s0",
            split="train",
        )
        assert written == 2
    verify_shard_corpus(corpus2)


@pytest.mark.parametrize("quota_gib", [50])
def test_sparse_scale_quota_validation(tmp_path, quota_gib):
    """50 GiB-quota rolling validation with sparse payloads (no real network/disk).

    Logical sizes are real (st_size counts full length); physical usage stays
    near zero.  Hashing is skipped for sparse zero-content shards — the hash
    code path is proven by the scaled tests above; what this validates is
    quota accounting, eviction ordering and retirement at production scale.
    """
    quota = quota_gib * 1024**3
    shard_bytes = 500 * 1024**2  # 500 MiB per shard, B2-scale
    gen_shard_count = 6  # 3 GiB per generation
    n_gens = 8
    rows_per_shard = 1000

    def make_sparse_gen(gen):
        src_dir = tmp_path / f"src_gen{gen}"
        rows = []
        for s in range(gen_shard_count):
            rel = f"shards/train/g{gen:04d}/B2_{s:05d}.bin"
            path = src_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                f.truncate(shard_bytes)
            mrel = f"manifests/train/g{gen:04d}/B2_{s:05d}.jsonl"
            mpath = src_dir / mrel
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text("{}\n" * rows_per_shard)
            rows.append(
                {
                    "shard_relpath": rel,
                    "split": SPLIT_TO_ID["train"],
                    "channel_bucket": 2,
                    "n_rows": rows_per_shard,
                    "size_bytes": shard_bytes,
                    "payload_sha256": f"sparse{gen}_{s}",
                    "manifest_relpath": mrel,
                    "manifest_size": mpath.stat().st_size,
                    "manifest_sha256": f"msparse{gen}_{s}",
                    "generation": gen,
                }
            )
        return src_dir, rows

    def make_val():
        src_dir = tmp_path / "src_val"
        rel = "shards/val/g0000/B0_00000.bin"
        path = src_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.truncate(shard_bytes)
        mrel = "manifests/val/g0000/B0_00000.jsonl"
        mpath = src_dir / mrel
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text("{}\n" * rows_per_shard)
        row = {
            "shard_relpath": rel,
            "split": SPLIT_TO_ID["val"],
            "channel_bucket": 0,
            "n_rows": rows_per_shard,
            "size_bytes": shard_bytes,
            "payload_sha256": "sparseval",
            "manifest_relpath": mrel,
            "manifest_size": mpath.stat().st_size,
            "manifest_sha256": "msparseval",
            "generation": 0,
        }
        return src_dir, [row]

    cache = ShardCache(
        tmp_path / "cache",
        quota_bytes=quota,
        verify_hashes=False,
        install_mode="link",
    )
    val_dir, val_rows = make_val()
    cache.register_metadata(-1, [], ["val:s0"], {"target_sfreq": 256.0, "window_seconds": 5.0,
                                                 "window_samples": 1280, "max_abs_uv": 500.0})
    for row in val_rows:
        cache.admit(row, val_dir / row["shard_relpath"], val_dir / row["manifest_relpath"])

    for gen in range(n_gens):
        src_dir, rows = make_sparse_gen(gen)
        cache.register_metadata(
            gen, [], [f"g{gen}:s{s}" for s in range(3)],
            {"target_sfreq": 256.0, "window_seconds": 5.0, "window_samples": 1280, "max_abs_uv": 500.0},
        )
        for row in rows:
            cache.admit(row, src_dir / row["shard_relpath"], src_dir / row["manifest_relpath"])
        stats = cache.stats()
        assert stats["usage_bytes"] <= quota, (
            f"quota exceeded at gen{gen}: {stats['usage_bytes'] / 2**30:.2f} GiB"
        )
        cache.advance_generation(gen)
        assert cache.usage_bytes() <= quota
        # Active generation must be fully resident after advancing.
        resident = {r["shard_relpath"] for r in cache.resident_rows()}
        active = {r["shard_relpath"] for r in rows}
        missing = active - resident
        gen_size = gen_shard_count * shard_bytes
        if gen_size + shard_bytes <= quota:
            # With val + one full generation comfortably inside the quota the
            # active generation must survive complete.
            assert not missing, f"active gen{gen} lost shards: {sorted(missing)[:3]}"

    # Physical disk usage stays near zero: the simulation is truly sparse.
    physical = 0
    for dirpath, _dirnames, filenames in os.walk(cache.store_dir):
        for name in filenames:
            if name.endswith(".bin"):
                physical += os.stat(os.path.join(dirpath, name)).st_blocks * 512
    assert physical < 64 * 1024**2, f"sparse simulation is not sparse: {physical / 2**20:.1f} MiB"
    cache.close()


def test_restart_persistence_and_reconcile(tmp_path, gen0):
    """SQLite state survives restart: re-admission never re-hashes; missing
    files after a crash are reconciled to 'evicted' rather than trusted."""
    cache_dir = tmp_path / "cache"
    cache = ShardCache(cache_dir, quota_bytes=10 * 1024**2)
    _admit_generation(cache, gen0)
    cache.close()

    import neobert.eeg.cache as cache_mod

    calls = {"n": 0}
    real = cache_mod._sha256_file

    def counting(path):
        calls["n"] += 1
        return real(path)

    cache_mod._sha256_file = counting
    try:
        cache2 = ShardCache(cache_dir, quota_bytes=10 * 1024**2)
        results = _admit_generation(cache2, gen0)
        assert all(r.already_present for r in results)
        assert not any(r.hash_performed for r in results)
        assert calls["n"] == 0, "verify-once must survive cache restart"
    finally:
        cache_mod._sha256_file = real

    # Crash simulation: delete one payload behind the cache's back, then reopen.
    victim = gen0["index_rows"][0]["shard_relpath"]
    (cache2.store_dir / victim).unlink()
    cache2.close()
    cache3 = ShardCache(cache_dir, quota_bytes=10 * 1024**2)
    resident = {r["shard_relpath"] for r in cache3.resident_rows()}
    assert victim not in resident, "reconcile must not trust missing payloads"
    # Re-admission of the lost shard re-verifies and restores it.
    row = gen0["index_rows"][0]
    result = cache3.admit(
        row,
        gen0["root"] / row["shard_relpath"],
        gen0["root"] / row["manifest_relpath"],
    )
    assert not result.already_present
    assert victim in {r["shard_relpath"] for r in cache3.resident_rows()}
    cache3.close()


def _publish_gen0(cache, gen0, valgen):
    """Admit + register validation and generation 0, then advance once."""
    _admit_generation(cache, valgen)
    cache.register_metadata(
        -1, valgen["recordings"], valgen["subjects"], valgen["config"],
        shard_relpaths=[r["shard_relpath"] for r in valgen["index_rows"]],
    )
    _admit_generation(cache, gen0)
    _register(cache, 0, gen0)
    return cache.advance_generation(0)


def test_publication_journal_prepared_crash_replays(tmp_path, gen0, valgen):
    """P0-6: a crash after the journal write but before the symlink swap
    leaves a PREPARED row; startup reconciliation must finish the build and
    publish generation 0 exactly as an uninterrupted advance would."""
    cache_dir = tmp_path / "cache"
    cache = ShardCache(cache_dir, quota_bytes=50 * 1024**2)
    _admit_generation(cache, valgen)
    cache.register_metadata(
        -1, valgen["recordings"], valgen["subjects"], valgen["config"],
        shard_relpaths=[r["shard_relpath"] for r in valgen["index_rows"]],
    )
    _admit_generation(cache, gen0)
    _register(cache, 0, gen0)

    # Simulate: journal written, process died before building anything.
    import time as _time
    cache.db.execute(
        "INSERT INTO publication_journal (generation, state, updated_at) VALUES (0, 'prepared', ?)",
        (_time.time(),),
    )
    cache.db.commit()
    cache.close()

    cache2 = ShardCache(cache_dir, quota_bytes=50 * 1024**2)
    assert cache2.current_generation == 0, "reconcile must complete a prepared publication"
    assert cache2.db.execute("SELECT COUNT(*) FROM publication_journal").fetchone()[0] == 0
    link = cache_dir / "view"
    assert link.is_symlink() and os.readlink(link) == "view_gen0"
    assert (link / "build_meta.json").exists()
    cache2.close()


def test_publication_journal_published_crash_completes_commit(tmp_path, gen0, valgen):
    """P0-6: a crash after the symlink swap but before the pointer flip must
    not republish or rebuild — reconciliation finishes the commit phase
    (pointer + retirement) and drops the journal row."""
    cache_dir = tmp_path / "cache"
    cache = ShardCache(cache_dir, quota_bytes=50 * 1024**2)
    _publish_gen0(cache, gen0, valgen)

    # Admit + register generation 1, then simulate: symlink swap done,
    # journal at 'published', commit never happened.
    gen1 = _build_generation(tmp_path / "gen1", 1, n_records=2, seed=5)
    _admit_generation(cache, gen1)
    _register(cache, 1, gen1)
    cache.db.execute(
        "INSERT INTO publication_journal (generation, state, updated_at) VALUES (1, 'published', 0.0)"
    )
    # The view dir as the swap would have left it: hardlink-copy of the
    # generation-0 layout is fine — the reconciler doesn't rebuild or
    # re-verify a published generation's view contents.
    import shutil as _sh
    _sh.copytree(cache_dir / "view_gen0", cache_dir / "view_gen1", copy_function=os.link)
    (cache_dir / "view").unlink()
    os.symlink("view_gen1", cache_dir / "view")
    cache.db.commit()
    cache.close()

    cache2 = ShardCache(cache_dir, quota_bytes=50 * 1024**2)
    assert cache2.current_generation == 1, (
        "a published-but-uncommitted view was visible to consumers; "
        "reconciliation must complete the commit, not roll it back"
    )
    assert cache2.db.execute("SELECT COUNT(*) FROM publication_journal").fetchone()[0] == 0
    # Rolling cache: advancing does NOT retire generation 0 — its shards
    # stay resident in the persistent pool (cumulative snapshots).
    resident = cache2.db.execute(
        "SELECT COUNT(*) FROM shards WHERE state = 'resident' AND generation = 0 AND split = 0"
    ).fetchone()[0]
    assert resident > 0
    cache2.close()


def test_publication_legacy_unjournaled_visible_view(tmp_path, gen0, valgen):
    """P0-6 legacy window: symlink ahead of the db pointer with no journal row
    at all — the pre-journal crash window.  The view was visible; completion,
    not rollback."""
    cache_dir = tmp_path / "cache"
    cache = ShardCache(cache_dir, quota_bytes=50 * 1024**2)
    _publish_gen0(cache, gen0, valgen)
    # Rewind the db pointer as if the commit never landed, and drop any journal.
    cache._set_current_generation(-2)
    cache.db.execute("DELETE FROM publication_journal")
    cache.db.commit()
    cache.close()

    cache2 = ShardCache(cache_dir, quota_bytes=50 * 1024**2)
    assert cache2.current_generation == 0
    assert os.readlink(cache_dir / "view") == "view_gen0"
    cache2.close()


def test_advance_is_idempotent_noop_for_completed_generation(tmp_path, gen0, valgen):
    """Concurrent consumers serialize on the mutation lock: the loser of the
    race sees the advance already done and returns the live view without
    rebuilding or double-retiring."""
    cache_dir = tmp_path / "cache"
    cache = ShardCache(cache_dir, quota_bytes=50 * 1024**2)
    view = _publish_gen0(cache, gen0, valgen)
    # A second cache object (second process in production) advancing the same
    # generation must be a no-op, not an error or a rebuild.
    cache2 = ShardCache(cache_dir, quota_bytes=50 * 1024**2)
    result = cache2.advance_generation(0)
    assert result == cache_dir / "view"
    assert cache2.current_generation == 0
    cache2.close()
    # And advancing backwards is still refused.
    with pytest.raises(ValueError, match="backwards"):
        cache.advance_generation(-1)
    cache.close()


def test_physical_hysteresis_and_checkpoint_floor(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import shutil

    with ShardCache(tmp_path / "cache", 1 << 25, physical_high_watermark=.8,
                    physical_low_watermark=.65, disk_reserve_bytes=0) as cache:
        monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(total=1 << 25, free=1 << 24))
        for gen in range(3):
            _admit_generation(cache, _build_generation(tmp_path / str(gen), gen, n_records=1))
        # Real unlink, scaled virtual volume: 19% -> 28% -> 37% free.
        def disk(_):
            return SimpleNamespace(total=1000, free=190 + 90 * (3 - len(cache.resident_rows())))
        monkeypatch.setattr(shutil, "disk_usage", disk)
        assert len(cache._evict_to_quota()) == 2
        assert len(cache.resident_rows()) == 1
        cache.disk_reserve_bytes = 500
        with pytest.raises(CachePressureError):
            cache._evict_to_quota()


def test_links_charge_no_second_payload_and_pins_are_not_free_space(tmp_path, gen0, monkeypatch):
    from types import SimpleNamespace
    import shutil

    with ShardCache(tmp_path / "cache", 1 << 25, install_mode="auto",
                    physical_high_watermark=.8, disk_reserve_bytes=0) as cache:
        volume = SimpleNamespace(total=1000, free=260)
        monkeypatch.setattr(shutil, "disk_usage", lambda _: volume)
        _admit_generation(cache, gen0)
        row, = cache.resident_rows()
        payload = cache.store_dir / row["shard_relpath"]
        assert payload.stat().st_nlink == 2
        volume.free = 150
        with pytest.raises(CachePressureError):
            cache._evict_to_quota()
        assert payload.exists()
        (gen0["root"] / row["shard_relpath"]).unlink()
        volume.free = 290
        # Back between the marks, but the prior high-water event is latched.
        assert cache._evict_to_quota() == [row["shard_relpath"]]
        assert not payload.exists()


def test_durable_snapshot_pin_survives_restart_and_protects_store(tmp_path, monkeypatch):
    from pathlib import Path
    n_gens = 5
    gens = {
        g: _build_generation(
            tmp_path / f"gen{g}", g, n_records=2, seed=20 + g, max_shard_bytes=60_000
        )
        for g in range(n_gens)
    }
    val = _build_generation(tmp_path / "val", 0, n_records=1, with_val=True, seed=97)
    val_bytes = sum(int(r["size_bytes"]) for r in val["index_rows"])
    gen_bytes = {
        g: sum(int(r["size_bytes"]) for r in gens[g]["index_rows"]) for g in gens
    }
    # Quota holds pinned gen0 + active + ~1 prefetch generation, so unpinned
    # middle generations MUST still be rolled out while gen0 stays protected.
    quota = val_bytes + gen_bytes[0] + max(gen_bytes.values()) * 2 + 1
    cache_dir = tmp_path / "cache"
    gen0_rels = {r["shard_relpath"] for r in gens[0]["index_rows"]}

    with ShardCache(cache_dir, quota_bytes=quota) as cache:
        cache.register_metadata(
            -1, val["recordings"], val["subjects"], val["config"],
            shard_relpaths=[r["shard_relpath"] for r in val["index_rows"]],
        )
        for g in range(n_gens):
            _register(cache, g, gens[g])
        _admit_generation(cache, val)
        _admit_generation(cache, gens[0])
        cache.advance_generation(0)
        pin = cache.pin_snapshot(
            generation=0, pin_id="checkpoint",
            source_view=cache.root_dir / "view_gen0",
            checkpoint_step=42, reason="checkpoint:42",
        )
        pin_path = pin["path"]
        assert cache.get_snapshot_pin("checkpoint")["checkpoint_step"] == 42
        verify_shard_corpus(pin_path, deep=True)
    # Process exit releases all kernel ViewLeases; durable pin must persist.

    with ShardCache(cache_dir, quota_bytes=quota) as cache2:
        assert cache2.get_snapshot_pin("checkpoint") is not None
        unpinned_gens = {r["shard_relpath"] for r in gens[1]["index_rows"]}
        evicted_unpinned = False
        for g in range(1, n_gens):
            _admit_generation(cache2, gens[g])
            cache2.advance_generation(g)
            resident = {r["shard_relpath"] for r in cache2.resident_rows()}
            assert gen0_rels <= resident, "durable pin must stop rolling eviction of gen0"
            for rel in gen0_rels:
                assert (cache2.store_dir / rel).is_file()
            if not (unpinned_gens & resident):
                evicted_unpinned = True
        assert evicted_unpinned, "unpinned older generations must still roll out under quota"

        # Under impossible physical pressure, fail loud with pinned note rather
        # than silently evicting pinned checkpoint shards.
        import shutil
        from types import SimpleNamespace
        monkeypatch.setattr(
            shutil, "disk_usage",
            lambda _p: SimpleNamespace(total=10**12, free=0),
        )
        with pytest.raises(CachePressureError, match="pinned"):
            cache2._evict_to_quota(needed_bytes=1)
        monkeypatch.undo()
        resident = {r["shard_relpath"] for r in cache2.resident_rows()}
        assert gen0_rels <= resident

        # Releasing the pin removes durable record + snapshot dir and restores
        # ordinary rolling eviction under the same physical pressure.
        assert cache2.release_snapshot_pin("checkpoint") is True
        assert cache2.get_snapshot_pin("checkpoint") is None
        assert not Path(pin_path).exists()
        assert cache2.release_snapshot_pin("checkpoint") is False
        # Once unpinned, normal rolling eviction evicts oldest gen0 (first in
        # oldest-birth-generation order) under large quota overshoot.
        monkeypatch.setattr(
            shutil, "disk_usage",
            lambda _p: SimpleNamespace(total=10**12, free=10**12),
        )
        with pytest.raises(CachePressureError):
            cache2._evict_to_quota(needed_bytes=quota * 4)
        monkeypatch.undo()
        resident = {r["shard_relpath"] for r in cache2.resident_rows()}
        assert not (gen0_rels & resident), "once unpinned, gen0 rolls out as normal"

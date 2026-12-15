"""R2 Remote Shard Ingestion Protocol acceptance tests."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataclasses import asdict

from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.ingest_remote import (
    IngestionError, run_publisher, scan_incoming, validate_drop,
)
from neobert.eeg.shards import PreprocessConfig, ShardWriter, _sha256_file
from test_eeg_shards import _make_clean_eeg, CH19

PREPROCESS_FP = "testfp"
GOV_FP = "govfp"


def make_drop(incoming: Path, number: int, payload_note: str = "x", *,
              license="cc-by-4.0", ready=True, checksums_valid=True) -> Path:
    """Build a conformant drop: real shard writer output repackaged."""
    gen_dir = incoming / f"generation-{number:06d}"
    shards_dir = gen_dir / "shards"
    shards_dir.mkdir(parents=True)

    scratch = gen_dir / "_build"
    cfg = PreprocessConfig(target_sfreq=256.0, window_seconds=5.0)
    with ShardWriter(scratch, config=cfg, manifest_format="jsonl") as writer:
        writer.add_record(
            _make_clean_eeg(19, duration_sec=20.0, sfreq=256.0, seed=number),
            CH19, sfreq=256.0, dataset_id="eegmmidb",
            subject_id=f"S{number:03d}", split="train",
        )

    checksums = {}
    # move payloads + manifests into the drop layout
    rows = []
    for line in (scratch / "shard_index.jsonl").read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    for row in rows:
        for key in ("shard_relpath", "manifest_relpath"):
            src = scratch / row[key]
            dst = shards_dir / Path(row[key]).name
            dst.write_bytes(src.read_bytes())
            rel = f"shards/{dst.name}"
            checksums[rel] = hashlib.sha256(dst.read_bytes()).hexdigest()
    import io
    index_lines = io.StringIO()
    for row in rows:
        row = dict(row)
        row["shard_relpath"] = f"shards/{Path(row['shard_relpath']).name}"
        row["manifest_relpath"] = f"shards/{Path(row['manifest_relpath']).name}"
        index_lines.write(json.dumps(row) + "\n")
    (gen_dir / "manifest.jsonl").write_text(index_lines.getvalue())
    checksums["manifest.jsonl"] = hashlib.sha256(
        index_lines.getvalue().encode()).hexdigest()

    provenance = {
        "schema_version": 1,
        "builder": {"name": "test-worker", "version": "0.1"},
        "license": license,
        "sources": ["eegmmidb"],
        "preprocess_fingerprint": PREPROCESS_FP,
        "governance_fingerprint": GOV_FP,
        "recordings": [
            {"recording_id": 0, "canonical_subject_id": f"S{number:03d}",
             "dataset_id": "eegmmidb", "split": 0, "license": license,
             "source_key": f"test-builder:eegmmidb/rec{number:03d}.edf"}
        ],
    }
    (gen_dir / "provenance.json").write_text(json.dumps(provenance))
    checksums["provenance.json"] = hashlib.sha256(
        json.dumps(provenance).encode()).hexdigest() if False else checksums.get("provenance.json", "")
    # checksum file covers payload/manifest/index; provenance optional
    if not checksums_valid:
        checksums["shards/" + next(iter(rows))["shard_relpath"].split("/")[-1]] = "0" * 64
    (gen_dir / "SHA256SUMS").write_text(
        "".join(f"{d}  {n}\n" for n, d in checksums.items() if d))
    if ready:
        (gen_dir / "READY").write_text("")
    return gen_dir


def stream_cfg(tmp_path):
    # No physical watermarks in the test config: they gate on the host's real
    # free-disk fraction (98% full dev machines fail loudly, correctly).
    return {
        "quota_bytes": 1 << 30,
        "preprocess": {"target_sfreq": 256.0, "window_seconds": 5.0,
                       "window_stride_seconds": 5.0},
        "governance_fingerprint": GOV_FP,
    }


def test_scan_skips_unready(tmp_path):
    incoming = tmp_path / "incoming"
    ready_dir = make_drop(incoming, 0)
    unready = make_drop(incoming, 1, ready=False)
    found = scan_incoming(incoming)
    assert [p.name for p in found] == ["generation-000000"]


def test_validate_rejects_bad_checksum(tmp_path):
    incoming = tmp_path / "incoming"
    bad = make_drop(incoming, 0, checksums_valid=False)
    with pytest.raises(IngestionError, match="checksum mismatch"):
        validate_drop(bad, allowed_licenses={"cc-by-4.0"},
                      preprocess_fp=PREPROCESS_FP, governance_fp=GOV_FP)


def test_validate_rejects_license_not_in_allowlist(tmp_path):
    incoming = tmp_path / "incoming"
    drop = make_drop(incoming, 0, license="proprietary")
    with pytest.raises(IngestionError, match="license"):
        validate_drop(drop, allowed_licenses={"cc-by-4.0"},
                      preprocess_fp=PREPROCESS_FP, governance_fp=GOV_FP)


def test_validate_rejects_fingerprint_mismatch(tmp_path):
    incoming = tmp_path / "incoming"
    drop = make_drop(incoming, 0)
    with pytest.raises(IngestionError, match="preprocess fingerprint"):
        validate_drop(drop, allowed_licenses={"cc-by-4.0"},
                      preprocess_fp="other", governance_fp=GOV_FP)


def test_publisher_end_to_end_and_quarantine(tmp_path):
    incoming = tmp_path / "zone" / "incoming"
    good = make_drop(incoming, 0)
    bad = make_drop(incoming, 1, checksums_valid=False)
    cache_dir = tmp_path / "cache"

    # preprocess fingerprint must match what the publisher derives: the
    # NORMALIZED PreprocessConfig asdict, not the raw YAML mapping
    from neobert.eeg.cache import preprocess_fingerprint
    cfg = stream_cfg(tmp_path)
    fp = preprocess_fingerprint(asdict(PreprocessConfig(**cfg["preprocess"])))
    # patch provenance to the derived fp
    for d in (good, bad):
        prov = json.loads((d / "provenance.json").read_text())
        prov["preprocess_fingerprint"] = fp
        (d / "provenance.json").write_text(json.dumps(prov))

    # A fresh cache has no validation sentinel; the deployment contract for
    # R2 is bootstrap validation first (import_shards or producer validation),
    # then incremental publication.  Bootstrap it here.
    from neobert.eeg.cache import ShardCache
    cache = ShardCache(str(cache_dir), quota_bytes=cfg["quota_bytes"])
    cache.register_metadata(
        -1,
        recordings_rows=[{"recording_id": -1, "canonical_subject_id": "val_s",
                          "dataset_id": "eegmmidb", "split": 1, "license": "cc-by-4.0"}],
        subjects=["val_s"],
        config=asdict(PreprocessConfig(**cfg["preprocess"])),
    )
    cache.close()

    published = run_publisher(incoming, cache_dir, cfg, once=True)
    names = [n for n, _ in published]
    assert "generation-000000" in names
    assert not (incoming / "generation-000000").exists(), "consumed drop must be renamed"
    assert (tmp_path / "zone" / "quarantine" / "generation-000001" / "REJECT_REASON").exists()


def _bootstrap_val(cache_dir, cfg):
    from neobert.eeg.cache import ShardCache
    cache = ShardCache(str(cache_dir), quota_bytes=cfg["quota_bytes"])
    cache.register_metadata(
        -1,
        recordings_rows=[{"recording_id": -1, "canonical_subject_id": "val_s",
                          "dataset_id": "eegmmidb", "split": 1, "license": "cc-by-4.0"}],
        subjects=["val_s"],
        config=asdict(PreprocessConfig(**cfg["preprocess"])),
    )
    cache.close()


def _patch_fp(drop, cfg):
    import json
    fp = __import__("neobert.eeg.cache", fromlist=["preprocess_fingerprint"]).preprocess_fingerprint(
        asdict(PreprocessConfig(**cfg["preprocess"])))
    prov = json.loads((drop / "provenance.json").read_text())
    prov["preprocess_fingerprint"] = fp
    (drop / "provenance.json").write_text(json.dumps(prov))
    return drop


def test_redelivery_is_idempotent(tmp_path):
    """Re-uploading the same drop (same source_keys) after publication must not
    allocate new ids or fail: the publisher's reservations are deduped."""
    incoming = tmp_path / "zone" / "incoming"
    drop = make_drop(incoming, 0)
    cache_dir = tmp_path / "cache"
    cfg = stream_cfg(tmp_path)
    _patch_fp(drop, cfg)
    _bootstrap_val(cache_dir, cfg)

    first = run_publisher(incoming, cache_dir, cfg, once=True)
    assert len(first) == 1
    gen1 = first[0][1]

    # redeliver the SAME recording under a new drop number: same seed/content,
    # same source_key — the retry-after-ambiguous-ack case
    import json as _json
    drop2 = make_drop(incoming, 0)  # same seed/number => same source_key+content
    # move it aside: make_drop refuses nothing, but the dir name collides
    moved = incoming.parent / "tmp_redeliv"
    drop2.rename(moved)
    (incoming / "generation-000000").mkdir(parents=True, exist_ok=True)
    for item in moved.iterdir():
        item.rename(incoming / "generation-000000" / item.name)
    moved.rmdir()
    _patch_fp(incoming / "generation-000000", cfg)
    # capture cache recording cursor before redelivery
    from neobert.eeg.cache import ShardCache
    cache = ShardCache(str(cache_dir), quota_bytes=cfg["quota_bytes"])
    before = cache.db.execute("SELECT rec, win FROM id_cursor").fetchone()
    cache.close()

    second = run_publisher(incoming, cache_dir, cfg, once=True)
    assert second == [], "exact redelivery is an idempotent no-op"
    # the duplicate drop is consumed anyway (no infinite rescan loop)
    assert not (incoming / "generation-000000").exists()

    cache = ShardCache(str(cache_dir), quota_bytes=cfg["quota_bytes"])
    after = cache.db.execute("SELECT rec, win FROM id_cursor").fetchone()
    # generation-0 generation-1 lineage check: no NEW recording/window ids
    # were allocated for the identical redelivery — reserve() deduped by
    # source_key returned the original reservation
    assert tuple(after) == tuple(before), (
        f"redelivery allocated fresh ids: cursor {before} -> {after}"
    )
    cache.close()


def test_out_of_order_arrival(tmp_path):
    """Drop numbers arriving out of order publish in scan order with monotonic
    cache generations — drop number is only an ordering hint."""
    incoming = tmp_path / "zone" / "incoming"
    cache_dir = tmp_path / "cache"
    cfg = stream_cfg(tmp_path)
    _bootstrap_val(cache_dir, cfg)
    # generation-000003 uploaded before generation-000002
    d3 = _patch_fp(make_drop(incoming, 3), cfg)
    d2 = _patch_fp(make_drop(incoming, 2), cfg)
    published = run_publisher(incoming, cache_dir, cfg, once=True)
    names = [n for n, _ in published]
    assert names == ["generation-000002", "generation-000003"]
    gens = [g for _, g in published]
    assert gens == sorted(gens) and len(set(gens)) == 2


def test_partial_upload_never_touched(tmp_path):
    """A drop without READY is invisible even when its checksums are complete."""
    incoming = tmp_path / "zone" / "incoming"
    make_drop(incoming, 0, ready=False)
    cache_dir = tmp_path / "cache"
    cfg = stream_cfg(tmp_path)
    _bootstrap_val(cache_dir, cfg)
    published = run_publisher(incoming, cache_dir, cfg, once=True)
    assert published == []
    assert (incoming / "generation-000000").exists(), "untouched for resume"
    assert not (tmp_path / "zone" / "quarantine").exists()

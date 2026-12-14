"""Bootstrap a fresh cache from a trusted, mounted layer2_v2 snapshot.

    python -m neobert.eeg.import_shards --config campaign.yaml --source /mnt/snapshot \
        --meta-sha256 <publisher-supplied-sha256-of-build_meta.json>

The import is a single finite generation, not a second concurrent producer.
Payloads (including block-compressed ones) are copied without transcoding.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

from .producer import Producer
from .cache import preprocess_fingerprint
from .shards import IdAllocator
from .shards import _read_table, _sha256_file, verify_shard_corpus


def _member(root: Path, name: str) -> Path:
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts or not (root / rel).resolve().is_relative_to(root):
        raise ValueError(f"invalid external shard path: {name!r}")
    return root / rel


def import_snapshot(source: Path, stream: dict, meta_sha256: str) -> Path:
    source = source.resolve(strict=True)
    target = Path(os.path.expandvars(stream["cache_dir"])).expanduser().absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"import requires a new cache: {target}")
    header = _member(source, "build_meta.json")
    if _sha256_file(header) != meta_sha256:
        raise ValueError("external snapshot metadata SHA-256 mismatch")
    meta = json.loads(header.read_text())
    fmt = meta["manifest_format"]
    for key in ("shard_index", "recordings", "splits"):
        if _sha256_file(_member(source, meta[key + "_file"])) != meta[key + "_sha256"]:
            raise ValueError(f"external {key} SHA-256 mismatch")
    index = _read_table(source / meta["shard_index_file"], fmt)
    paths = set()
    for row in index:
        for key in ("shard_relpath", "manifest_relpath"):
            path = _member(source, row[key])
            if path in paths:
                raise ValueError(f"duplicate external path: {path}")
            paths.add(path)
    verify_shard_corpus(source, deep=True)
    if not any(row["split"] == 0 for row in index):
        raise ValueError("snapshot has no training shards")
    if sum(row["size_bytes"] + row["manifest_size"] for row in index) > stream["quota_bytes"]:
        raise ValueError("external snapshot exceeds cache quota")
    recordings = _read_table(source / meta["recordings_file"], fmt)
    by_id = {rec["recording_id"]: rec for rec in recordings}
    if len(by_id) != len(recordings):
        raise ValueError("duplicate external recording id")
    # Use actual corpus datasets, not a caller-supplied source list that could
    # omit a TUH dependency. Apply the same patient guard as live acquisition.
    sources = [{"dataset_id": name} for name in sorted({r["dataset_id"] for r in recordings})]
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".import-") as tmp:
        stage = Path(tmp) / "cache"
        config = dict(stream, cache_dir=str(stage), staging_dir=str(Path(tmp) / "staging"), install_mode="copy")
        with Producer({"stream": config, "sources": sources}) as producer:
            cache = producer.cache
            policy = producer.policy
            splits = json.loads((source / meta["splits_file"]).read_text())
            if splits.get("governance_fingerprint") != policy.fingerprint():
                raise ValueError("external snapshot governance mismatch")
            if meta.get("preprocess_fingerprint") != preprocess_fingerprint(asdict(producer.preprocess)):
                raise ValueError("external snapshot preprocessing mismatch")
            registry = IdAllocator(db=cache.db, recording_id=max(by_id) + 1,
                                   window_uid=int(meta["counts"]["windows"]))
            with cache.db:
                for rec in recordings:
                    for kind, field in (("dataset", "dataset_id"), ("subject", "canonical_subject_id")):
                        uid, idx = rec[field], rec[kind + "_index"]
                        if not 0 <= idx <= max(1, len(recordings)) * 16:
                            raise ValueError("external identity index outside bounded range")
                        if registry.identities[kind].setdefault(uid, idx) != idx:
                            raise ValueError("inconsistent external identity index")
                for kind, ids in registry.identities.items():
                    cache.db.executemany("INSERT INTO identities VALUES (?,?,?)",
                                         [(kind, uid, idx) for uid, idx in ids.items()])
            for rec in recordings:
                record = SimpleNamespace(**rec)
                if policy.is_heldout(record) or policy.is_val(record) != bool(rec["split"]):
                    raise ValueError("external recording violates campaign split or heldout policy")
            counts = Counter()
            # Compact bitmap (not a Python set per window). Reject sparse or
            # colliding exports rather than accepting unbounded histogram IDs.
            windows = int(meta["counts"]["windows"])
            seen = bytearray(windows)
            for row in index:
                split = row["split"]
                if split not in (0, 1):
                    raise ValueError("unexpected external split")
                manifest = source / row["manifest_relpath"]
                cache.admit(dict(row, generation=0), source / row["shard_relpath"], manifest)
                for win in _read_table(cache.store_dir / row["manifest_relpath"], fmt):
                    uid = win["window_uid"]
                    if not 0 <= uid < windows or seen[uid]:
                        raise ValueError("external window IDs must be dense and unique")
                    seen[uid] = 1
                    rec = by_id[win["recording_id"]]
                    if rec["split"] != split or any(rec[k] != win[k] for k in (
                        "dataset_id", "canonical_subject_id", "subject_index", "dataset_index", "n_channels"
                    )):
                        raise ValueError("manifest and recording identity disagree")
                    subject = rec["canonical_subject_id"]
                    counts[subject] += 1
                    cap = producer.subject_budget_windows_by_dataset.get(
                        rec["dataset_id"], producer.subject_budget_windows
                    )
                    if cap and counts[subject] > cap:
                        raise ValueError("external snapshot exceeds subject budget")
            for split, generation in ((1, -1), (0, 0)):
                recs = [rec for rec in recordings if rec["split"] == split]
                subjects = {rec["canonical_subject_id"] for rec in recs}
                tag = "val" if split else "train:0"
                for subject in subjects:
                    if counts[subject]:
                        cache.charge_subject_usage(tag, subject, counts[subject])
                cache.register_metadata(
                    generation, recs, sorted(subjects), meta,
                    shard_relpaths=[r["shard_relpath"] for r in index if r["split"] == split],
                    record_keys=[f"external:{meta_sha256}:{r['recording_id']}" for r in recs],
                    usage_writer_tag=tag,
                )
            cache.advance_generation(0)
            state = producer._load_state()
            state.update(next_recording_id=max(by_id) + 1, next_window_uid=windows,
                         val_done=True, next_generation=1, finished=True,
                         heartbeat_at=time.time(), imported_snapshot=meta_sha256)
            producer._save_state(state)
        stage.rename(target)
    return target / "view"


if __name__ == "__main__":
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--meta-sha256", required=True)
    args = parser.parse_args()
    print(import_snapshot(args.source, yaml.safe_load(args.config.read_text())["stream"], args.meta_sha256))

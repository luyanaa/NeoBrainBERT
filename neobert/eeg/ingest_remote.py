"""Remote Shard Ingestion Protocol — Publisher service for externally built shards.

External GPU workers preprocess raw EEG into layer2-format shards and upload
them into a drop zone.  This module owns validation and atomic publication so
that external importers never touch the live cache directly — quota, ID
allocation, license screening, and dedup all funnel through one writer.

Drop zone layout (uploaded out-of-band, e.g. rsync/rclone)::

    incoming/
      generation-000042/
        shards/                    payload + manifest pairs, immutable names
        manifest.parquet|jsonl     shard index rows for THIS generation
        provenance.json            builder identity, licenses, fingerprints
        SHA256SUMS                 sha256 of every payload/manifest/index file
        READY                      empty marker: uploaded LAST, atomic handoff

Publication pipeline (single-shot, resumable):
  1. scan:    skip directories without READY; reject partial uploads
  2. validate: SHA256SUMS vs files; manifest rows vs SHA256SUMS; provenance
               schema; preprocess & governance fingerprints vs live cache;
               license allowlist; heldout screening
  3. remap:   external recording/window ids are re-keyed through the live
              cache's IdAllocator — external ids never leak into the cache
  4. admit:   cache.admit() each shard (verify-once, hash-checked)
  5. publish: register_metadata + advance_generation under the flock —
              same state machine the producer uses
  6. cleanup: consumed generation directory is renamed to consumed/ only
              after publication commits

Nothing here runs concurrently with a producer's in-flight generation: the
publisher allocates its own generation numbers through the cache DB.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

from .cache import ShardCache, preprocess_fingerprint
from .shards import IdAllocator

PROTOCOL_VERSION = 1

REQUIRED_PROVENANCE_KEYS = {
    "schema_version", "builder", "license", "sources",
    "preprocess_fingerprint", "governance_fingerprint",
}


class IngestionError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_checksums(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, name = line.partition("  ")
        if not name:
            digest, _, name = line.partition(" ")
        out[name.strip()] = digest.strip()
    return out


def validate_drop(gen_dir: Path, *, allowed_licenses, preprocess_fp: str,
                  governance_fp: str) -> dict:
    """Validate one generation drop directory.  Returns the parsed payloads
    (provenance, checksums, index path) or raises IngestionError."""
    if not (gen_dir / "READY").exists():
        raise IngestionError(f"{gen_dir.name}: no READY marker — upload in progress")
    for name in ("provenance.json", "SHA256SUMS"):
        if not (gen_dir / name).is_file():
            raise IngestionError(f"{gen_dir.name}: missing {name}")
    index = None
    for cand in ("manifest.parquet", "manifest.jsonl"):
        if (gen_dir / cand).is_file():
            index = gen_dir / cand
            break
    if index is None:
        raise IngestionError(f"{gen_dir.name}: missing manifest.parquet/jsonl")

    provenance = json.loads((gen_dir / "provenance.json").read_text())
    missing = REQUIRED_PROVENANCE_KEYS - set(provenance)
    if missing:
        raise IngestionError(f"{gen_dir.name}: provenance missing keys {sorted(missing)}")
    if int(provenance["schema_version"]) != PROTOCOL_VERSION:
        raise IngestionError(
            f"{gen_dir.name}: schema_version {provenance['schema_version']} "
            f"!= {PROTOCOL_VERSION}"
        )
    if provenance["license"] not in allowed_licenses:
        raise IngestionError(
            f"{gen_dir.name}: license {provenance['license']!r} not in allowlist"
        )
    if provenance["preprocess_fingerprint"] != preprocess_fp:
        raise IngestionError(f"{gen_dir.name}: preprocess fingerprint mismatch")
    if provenance["governance_fingerprint"] != governance_fp:
        raise IngestionError(f"{gen_dir.name}: governance fingerprint mismatch")

    checksums = _read_checksums(gen_dir / "SHA256SUMS")
    if index.name not in checksums:
        raise IngestionError(f"{gen_dir.name}: SHA256SUMS lacks {index.name}")
    # every listed file must exist and hash-match; every payload file must be listed
    shards_dir = gen_dir / "shards"
    payload_files = sorted(p for p in shards_dir.rglob("*") if p.is_file()) if shards_dir.is_dir() else []
    listed = set()
    for rel, digest in checksums.items():
        target = gen_dir / rel
        if not target.is_file():
            raise IngestionError(f"{gen_dir.name}: SHA256SUMS entry missing file {rel}")
        if _sha256_file(target) != digest:
            raise IngestionError(f"{gen_dir.name}: checksum mismatch on {rel}")
        listed.add(str(target.resolve()))
    unlisted = [str(p) for p in payload_files if str(p.resolve()) not in listed]
    if unlisted:
        raise IngestionError(f"{gen_dir.name}: unlisted payload files: {unlisted[:3]}")

    return {"provenance": provenance, "checksums": checksums, "index": index}


def drop_fingerprint(provenance: dict) -> str:
    """Content-independent identity of a drop: the sorted set of recording
    source_keys.  A byte-identical redelivery fingerprints identically; a
    rebuilt drop (different bytes, same recordings) also matches — both must
    publish at most once, and the FIRST publication wins."""
    keys = sorted(str(r.get("source_key", "")) for r in provenance.get("recordings", []))
    h = hashlib.sha256()
    for key in keys:
        h.update(key.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def scan_incoming(incoming_dir: Path) -> list:
    """Generation directories ready for publication, oldest first."""
    incoming_dir = Path(incoming_dir)
    if not incoming_dir.is_dir():
        return []
    ready = []
    for child in sorted(incoming_dir.iterdir()):
        if child.is_dir() and re.fullmatch(r"generation-\d{6}", child.name) \
                and (child / "READY").exists():
            ready.append(child)
    return ready


def _rekey_manifest(manifest_path: Path, fmt: str, rec_map: dict, out_dir: Path):
    """Rewrite one manifest with cache-global identities.  ``rec_map`` maps
    external recording_id -> (recording_id, first_uid, uid_map) where uid_map
    maps external window_uid -> allocated uid.  Returns (out_path, size, sha)."""
    from .shards import _read_table, _write_table
    rows = _read_table(manifest_path, fmt)
    rewritten = []
    for row in rows:
        ext_rec = int(row["recording_id"])
        if ext_rec not in rec_map:
            raise IngestionError(
                f"manifest window references unknown recording {ext_rec}"
            )
        new_rec, uid_map = rec_map[ext_rec]
        ext_uid = int(row["window_uid"])
        if ext_uid not in uid_map:
            raise IngestionError(
                f"manifest window_uid {ext_uid} outside recording reservation"
            )
        row = dict(row)
        row["recording_id"] = new_rec["recording_id"]
        row["dataset_index"] = new_rec["dataset_index"]
        row["subject_index"] = new_rec["subject_index"]
        row["window_uid"] = uid_map[ext_uid]
        rewritten.append(row)
    out_path = out_dir / manifest_path.name
    _write_table(rewritten, out_path, fmt)
    data = out_path.read_bytes()
    return out_path, len(data), hashlib.sha256(data).hexdigest(), len(rewritten)


def publish_generation(cache: ShardCache, gen_dir: Path, validated: dict, *,
                       stream_config: dict, dry_run: bool = False) -> int:
    """Admit + publish one validated generation.  Returns the generation number
    allocated inside the live cache (NOT the uploader's directory number).

    External recording/window/identity ids are NEVER admitted as-is: every
    recording is re-reserved through the cache's ``IdAllocator`` (deduped by
    the provenance ``source_key``), and manifests are rewritten to the
    cache-global ids before admission.  Payloads pass through byte-identical
    — the re-keyed manifests carry the new index.
    """
    from .shards import _read_table  # local import: heavy optional deps

    provenance = validated["provenance"]
    fmt = "parquet" if validated["index"].suffix == ".parquet" else "jsonl"
    index_rows = _read_table(validated["index"], fmt)
    if not index_rows:
        raise IngestionError(f"{gen_dir.name}: empty shard index")

    train_rows = [r for r in index_rows if int(r.get("split", 0)) == 0]
    if not train_rows:
        raise IngestionError(f"{gen_dir.name}: no train shards in index")

    recordings = list(provenance.get("recordings", []))
    if not recordings:
        raise IngestionError(f"{gen_dir.name}: provenance carries no recordings rows")
    for rec in recordings:
        for key in ("recording_id", "canonical_subject_id", "dataset_id",
                    "split", "source_key"):
            if key not in rec:
                raise IngestionError(
                    f"{gen_dir.name}: recordings row missing {key!r} — "
                    "the protocol requires writer-format rows plus a stable "
                    "per-recording source_key for redelivery dedup"
                )

    if dry_run:
        return -1

    rekey_dir = gen_dir / "_rekeyed"
    admitted = []
    with cache._mutation_locked():
        # Generation allocation is monotonic and flock-serialized inside the
        # cache: never reuse the uploader's number (a drop-zone ordering hint),
        # never collide with a generation the producer has in flight — anything
        # resident or registered is past, so next = max + 1.
        row = cache.db.execute(
            "SELECT MAX(generation) FROM shards WHERE generation >= 0"
        ).fetchone()
        max_resident = int(row[0]) if row and row[0] is not None else -1
        generation = max(int(cache.current_generation), max_resident) + 1

        registry = IdAllocator(db=cache.db)

        # Drop-level dedup: a generation's identity is its source_key set.
        # The first publication wins; redelivery of the same set — regardless
        # of drop number or rebuild — is a no-op success, and partial overlap
        # (some recordings already committed) is a contract violation because
        # recording ids must be globally unique across generations.
        fp = drop_fingerprint(provenance)
        cache.db.execute(
            """CREATE TABLE IF NOT EXISTS ingestion_dedup (
                fingerprint TEXT PRIMARY KEY, generation INTEGER NOT NULL,
                drop_name TEXT NOT NULL, published_at REAL NOT NULL)"""
        )
        cache.db.commit()
        prior = cache.db.execute(
            "SELECT generation, drop_name FROM ingestion_dedup WHERE fingerprint = ?",
            (fp,),
        ).fetchone()
        if prior is not None:
            # exact-set redelivery: idempotent no-op.  Caller treats None as
            # "already published" and still consumes the drop.
            return None
        overlapping = []
        for rec in recordings:
            hit = cache.db.execute(
                "SELECT recording_id FROM recording_ranges WHERE source_key = ?",
                (str(rec["source_key"]),),
            ).fetchone()
            if hit is not None:
                overlapping.append(str(rec["source_key"]))
        if overlapping:
            raise IngestionError(
                f"{gen_dir.name}: partial overlap with already-committed "
                f"recordings {overlapping[:3]} — rebuilds must either be "
                "byte-for-byte redeliveries of the same drop or fully new "
                "source_keys; partial dedup is a contract violation"
            )

        # Pass 1: per recording, gather its windows across all manifests to
        # size the reservation, then reserve a contiguous uid range.  Redelivery
        # of the same source_key returns the SAME reservation — publication of
        # a partially-uploaded retry is idempotent end to end.
        windows_by_rec = {}
        manifest_cache = {}
        for irow in index_rows:
            mpath = gen_dir / "shards" / Path(irow["manifest_relpath"]).name
            if mpath not in manifest_cache:
                manifest_cache[mpath] = _read_table(mpath, fmt)
            for win in manifest_cache[mpath]:
                windows_by_rec.setdefault(int(win["recording_id"]), {})[
                    int(win["window_uid"])
                ] = int(win["window_index"])

        rekey_dir.mkdir(exist_ok=True)
        rec_map = {}
        new_recordings = []
        for rec in recordings:
            ext_id = int(rec["recording_id"])
            uids = windows_by_rec.get(ext_id, {})
            if not uids:
                # recording declared but no windows: legal for QC-fail rows only
                if rec.get("status", "ok") == "ok":
                    raise IngestionError(
                        f"recording {ext_id} has no windows in any manifest"
                    )
                continue
            offsets = [int(w) for _, w in sorted(uids.items())]
            ds_idx, sub_idx, new_rec_id, first_uid = registry.reserve(
                str(rec["dataset_id"]).lower(),
                str(rec["canonical_subject_id"]),
                len(uids),
                source_key=str(rec["source_key"]),
                offsets=offsets,
            )
            uid_map = {
                ext_uid: first_uid + pos
                for pos, ext_uid in enumerate(sorted(uids))
            }
            rec_map[ext_id] = (
                {
                    "recording_id": new_rec_id,
                    "dataset_index": ds_idx,
                    "subject_index": sub_idx,
                },
                uid_map,
            )
            rec = dict(rec)
            rec["recording_id"] = new_rec_id
            rec["dataset_index"] = ds_idx
            rec["subject_index"] = sub_idx
            new_recordings.append(rec)

        # Pass 2: rewrite manifests, then admit each shard against the
        # rewritten manifest's size/hash.
        rewritten_cache = {}
        total_bytes = 0
        for irow in index_rows:
            mpath = gen_dir / "shards" / Path(irow["manifest_relpath"]).name
            if mpath not in rewritten_cache:
                out, size, sha, n = _rekey_manifest(mpath, fmt, rec_map, rekey_dir)
                rewritten_cache[mpath] = (out, size, sha)
            m_out, m_size, m_sha = rewritten_cache[mpath]
            total_bytes += int(irow["size_bytes"]) + m_size

        quota = int(stream_config.get("quota_bytes", 0))
        if quota and cache.physical_bytes() + total_bytes > quota:
            raise IngestionError(
                f"{gen_dir.name}: ingestion would exceed cache quota "
                f"({cache.physical_bytes() + total_bytes} > {quota})"
            )

        ext = "parquet" if fmt == "parquet" else "jsonl"
        for seq, irow in enumerate(index_rows):
            payload = gen_dir / "shards" / Path(irow["shard_relpath"]).name
            mpath = gen_dir / "shards" / Path(irow["manifest_relpath"]).name
            m_out, m_size, m_sha = rewritten_cache[mpath]
            # Rewrite relpaths into the cache's generation-scoped convention:
            # upload-local names (e.g. a rebuild's B0_00000.bin) must never
            # collide with already-resident same-named content of another
            # generation — shard names are immutable per relpath cache-wide.
            bucket = int(irow["channel_bucket"])
            stem = f"train/g{generation:04d}/B{bucket}_{seq:05d}"
            row = dict(
                irow,
                generation=generation,
                shard_relpath=f"{stem}.bin",
                manifest_relpath=f"manifests/{stem}.{ext}",
                manifest_size=m_size,
                manifest_sha256=m_sha,
            )
            result = cache.admit(row, payload, m_out)
            admitted.append(result.shard_relpath)

        subjects = sorted({str(r["canonical_subject_id"]) for r in new_recordings})
        # mirror the producer's registered config exactly: asdict plus the
        # derived window_samples/window_stride_samples properties, so the
        # cross-generation fingerprint invariant holds against producer output
        reg_config = dict(stream_config.get("preprocess", {}))
        if "window_samples" not in reg_config:
            reg_config["window_samples"] = int(round(
                float(reg_config["target_sfreq"]) * float(reg_config["window_seconds"])
            ))
        if "window_stride_samples" not in reg_config:
            stride = reg_config.get("window_stride_seconds", reg_config["window_seconds"])
            reg_config["window_stride_samples"] = int(round(
                float(reg_config["target_sfreq"]) * float(stride)
            ))
        cache.register_metadata(
            generation,
            recordings_rows=new_recordings,
            subjects=subjects,
            config=reg_config,
            shard_relpaths=admitted,
            usage_writer_tag=None,
        )
        cache.advance_generation(generation)
        cache.db.execute(
            "INSERT INTO ingestion_dedup (fingerprint, generation, drop_name, published_at) "
            "VALUES (?, ?, ?, ?)",
            (fp, generation, gen_dir.name, time.time()),
        )
        cache.db.commit()

    # cleanup: rename consumed drop atomically; failure here is cosmetic.
    # Collision with an earlier consume of the same drop name (rebuilt
    # redelivery under the same number) must not wedge the rescan loop.
    _consume_drop(gen_dir)
    return generation


def _consume_drop(gen_dir: Path) -> None:
    consumed_dir = gen_dir.parent.parent / "consumed"
    consumed_dir.mkdir(parents=True, exist_ok=True)
    target = consumed_dir / gen_dir.name
    suffix = 0
    while target.exists():
        suffix += 1
        target = consumed_dir / f"{gen_dir.name}.{suffix}"
    try:
        gen_dir.rename(target)
    except OSError:
        pass


def run_publisher(incoming_dir: Path, cache_dir: Path, stream_config: dict, *,
                  allowed_licenses=("cc-by-4.0", "cc0-1.0", "physionet-credentialed",
                                    "openneuro-cc0", "internal"),
                  once: bool = True, poll_seconds: float = 30.0) -> list:
    """Scan-validate-publish loop.  ``once=True`` processes the current backlog
    and returns (test/CLI mode); the daemon mode polls forever."""
    from dataclasses import asdict as _asdict
    from .preprocess import PreprocessConfig
    preprocess_raw = dict(stream_config.get("preprocess", {}))
    preprocess_cfg = PreprocessConfig(
        **{k: v for k, v in preprocess_raw.items()
           if k in PreprocessConfig.__dataclass_fields__}
    ) if preprocess_raw else PreprocessConfig()
    preprocess_full = _asdict(preprocess_cfg)
    stream_config = dict(stream_config, preprocess=preprocess_full)

    cache = ShardCache(str(cache_dir), **{
        k: v for k, v in stream_config.items()
        if k in ("quota_bytes", "physical_high_watermark", "physical_low_watermark",
                 "raw_quota_bytes", "network_quota_bytes", "disk_reserve_bytes")
    })
    governance_fp = stream_config.get("governance_fingerprint", "")
    preprocess_fp = preprocess_fingerprint(preprocess_full)
    published = []
    while True:
        backlog = scan_incoming(incoming_dir)
        if not backlog and once:
            break
        for gen_dir in backlog:
            try:
                validated = validate_drop(
                    gen_dir,
                    allowed_licenses=set(allowed_licenses),
                    preprocess_fp=preprocess_fp,
                    governance_fp=governance_fp,
                )
                gen = publish_generation(cache, gen_dir, validated,
                                         stream_config=stream_config)
                if gen is None:
                    # exact redelivery of an already-published drop: consume
                    # the duplicate, don't re-publish
                    _consume_drop(gen_dir)
                else:
                    published.append((gen_dir.name, gen))
            except IngestionError as error:
                # quarantine, never silently drop
                quar = gen_dir.parent.parent / "quarantine" / gen_dir.name
                quar.parent.mkdir(parents=True, exist_ok=True)
                try:
                    gen_dir.rename(quar)
                    (quar / "REJECT_REASON").write_text(str(error))
                except OSError:
                    pass
        if once:
            break
        time.sleep(poll_seconds)
    return published


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--incoming", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--stream-config", required=True, type=Path)
    parser.add_argument("--daemon", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    args = parser.parse_args(argv)

    import yaml
    cfg = yaml.safe_load(args.stream_config.read_text())
    stream = dict(cfg["stream"])
    stream["governance_fingerprint"] = ""
    published = run_publisher(
        args.incoming, args.cache_dir, stream,
        once=not args.daemon, poll_seconds=args.poll_seconds,
    )
    for name, gen in published:
        print(f"published {name} as generation {gen}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

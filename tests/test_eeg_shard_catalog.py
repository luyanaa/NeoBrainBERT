from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest

from neobert.eeg.cache import CachePressureError, InfraError, ShardCache, preprocess_fingerprint
from neobert.eeg.governance import CorpusGovernancePolicy
from neobert.eeg.growing import GrowingProducer
from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.producer import Producer
from neobert.eeg.shard_catalog import (
    CatalogError,
    RetryableCatalogError,
    ShardCatalog,
    audit_mirror,
    main as catalog_main,
    seal_mirror,
)
from neobert.eeg.stream_config import resolve_growing_config
from neobert.eeg.shards import ShardWriter
from .test_eeg_shards import CH19, _make_clean_eeg


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _preprocess() -> PreprocessConfig:
    return PreprocessConfig(
        target_sfreq=256.0, window_seconds=5.0, window_stride_seconds=5.0
    )


def _policy(**kwargs) -> CorpusGovernancePolicy:
    return CorpusGovernancePolicy(
        heldout_datasets=kwargs.get("heldout_datasets"),
        heldout_subject_ids=kwargs.get("heldout_subject_ids", ()),
        skip_heldout=kwargs.get("skip_heldout", True),
        val_fraction=kwargs.get("val_fraction", 0.05),
        subject_alias_groups=kwargs.get("subject_alias_groups"),
    )


def _write_dataset(
    mirror: Path,
    dataset: str,
    *,
    train_subjects=("p_tr",),
    val_subjects=("p_va",),
    manifest_format: str = "jsonl",
    preprocess_fp: str | None = "auto",
    governance_fp: str | None = "auto",
    val_fraction: float = 0.05,
    extra_meta: dict | None = None,
    max_shard_bytes: int = 10**7,
):
    policy = _policy(val_fraction=val_fraction)
    if preprocess_fp == "auto":
        preprocess_fp = preprocess_fingerprint(_preprocess().__dict__)
    if governance_fp == "auto":
        governance_fp = policy.fingerprint()
    root = mirror / "corpus" / dataset
    root.mkdir(parents=True, exist_ok=True)
    cfg = _preprocess()
    writer = ShardWriter(
        root,
        config=cfg,
        max_shard_bytes=max_shard_bytes,
        manifest_format=manifest_format,
        generation=0,
        heldout_datasets=policy.datasets,
        heldout_subject_ids=policy.subjects,
        skip_heldout=True,
        governance_fingerprint=governance_fp,
    )
    seed = 1
    for subject in train_subjects:
        sig = _make_clean_eeg(19, duration_sec=10.0, sfreq=256.0, seed=seed)
        writer.add_record(
            sig, CH19, sfreq=256.0, dataset_id=dataset,
            subject_id=subject, split="train",
        )
        seed += 1
    for subject in val_subjects:
        sig = _make_clean_eeg(19, duration_sec=10.0, sfreq=256.0, seed=seed)
        writer.add_record(
            sig, CH19, sfreq=256.0, dataset_id=dataset,
            subject_id=subject, split="val",
        )
        seed += 1
    extra = dict(extra_meta or {})
    if preprocess_fp is not None:
        extra["preprocess_fingerprint"] = preprocess_fp
    writer.finalize(extra=extra)
    return root


def _growing_config(mirror: Path, cache: Path, staging: Path, **growing) -> dict:
    stream = {
        "mode": "growing",
        "cache_dir": str(cache),
        "staging_dir": str(staging),
        "quota_bytes": 256 * 1024**2,
        "disk_reserve_bytes": 1,
        "max_shard_bytes": 10**7,
        "generation_target_hours": 1.0,
        "val_target_hours": 1.0,
        "max_prefetch_ahead": 4,
        "backpressure_poll_seconds": 0.01,
        "validation_first": True,
        "val_fraction": 0.05,
        "skip_heldout": True,
        "continue_on_error": False,
        "manifest_format": "jsonl",
        "preprocess": {
            "target_sfreq": 256.0,
            "window_seconds": 5.0,
            "window_stride_seconds": 5.0,
        },
        "constraints": {},
        "growing": {
            "campaign": "test-campaign",
            "validation_datasets": [],
            "history_generations": 1,
            "validation_max_bytes": 64 * 1024**2,
            **growing,
        },
    }
    return {
        "stream": stream,
        "sources": [
            {
                "kind": "modelscope_shards",
                "repo_id": "luyanaa/Data",
                "name": "mirror",
                "mirror_dir": str(mirror),
                "discovery": {"mode": "follow", "branch": "master", "poll_seconds": 1},
                "download": {"resume": True, "retries": 0},
            }
        ],
    }


def test_local_poll_mixed_splits_pending_metadata_and_fetch(tmp_path):
    mirror = tmp_path / "mirror"
    root = _write_dataset(mirror, "nmt")
    # A partial dataset must be excluded as pending.
    partial = mirror / "corpus" / "ds004621"
    partial.mkdir(parents=True)
    (partial / "build_meta.json").write_text("{}", encoding="utf-8")
    (partial / "ingest_report.json").write_text(
        json.dumps({"status": "partial", "errors": ["download interrupted"]}),
        encoding="utf-8",
    )
    # Corrupt one metadata hash in another dataset; must be pending, not listed.
    broken = _write_dataset(mirror, "broken")
    (broken / "recordings.jsonl").write_text("{}\n", encoding="utf-8")

    catalog = ShardCatalog({"kind": "modelscope_shards", "mirror_dir": str(mirror)}, tmp_path / "c")
    result = catalog.poll()
    batches = result["batches"]
    assert {b["dataset"] for b in batches} == {"nmt"}
    assert {b["split"] for b in batches} == {"train", "val"}
    assert len({b["batch_id"] for b in batches}) == 1  # split distinguishes them
    assert len(result["pending"]) == 2
    assert result["revision"]
    assert result["sequence"] == catalog.poll()["sequence"]
    for desc in batches:
        assert desc["meta_sha256"] == _sha(root / "build_meta.json")
        assert desc["meta_size"] == (root / "build_meta.json").stat().st_size
        assert desc["files"]["build_meta.json"]["sha256"] == desc["meta_sha256"]
        assert desc["shard_count"] > 0 and desc["total_bytes"] > 0

    loaded = catalog.metadata(batches[0])
    assert set(loaded) == {"meta", "splits", "index", "recordings"}
    assert loaded["meta"]["version"] == "layer2_v2"
    assert len(loaded["index"]) > 0 and len(loaded["recordings"]) > 0
    assert loaded["splits"]["governance_fingerprint"]

    row = loaded["index"][0]
    shard_src = root / row["shard_relpath"]
    dest = tmp_path / "staged" / "payload.bin"
    out = catalog.fetch(batches[0], row["shard_relpath"], dest, row["size_bytes"], row["payload_sha256"])
    assert out == dest and dest.read_bytes() == shard_src.read_bytes()
    assert not dest.with_name(dest.name + ".part").exists()
    with pytest.raises(CatalogError, match="sha256"):
        catalog.fetch(batches[0], row["shard_relpath"], tmp_path / "bad.bin", row["size_bytes"], "0" * 64)


def test_metadata_corruption_after_poll_is_detected(tmp_path):
    mirror = tmp_path / "mirror"
    root = _write_dataset(mirror, "nmt")
    catalog = ShardCatalog({"mirror_dir": str(mirror)}, tmp_path / "c")
    desc = catalog.poll()["batches"][0]
    (root / "splits.json").write_text(
        json.dumps({"train_subjects": [], "val_subjects": [], "governance_fingerprint": "x"}),
        encoding="utf-8",
    )
    with pytest.raises(CatalogError, match="sha256 mismatch"):
        catalog.metadata(desc)


def test_seal_and_audit_cli_atomic(tmp_path, capsys):
    mirror = tmp_path / "mirror"
    _write_dataset(mirror, "nmt")
    assert catalog_main(["audit", "--mirror", str(mirror)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["counts"]["batches"] == 2
    assert summary["sealed"] is False

    assert catalog_main([
        "seal", "--mirror", str(mirror), "--campaign", "eeg-pretrain-v1"
    ]) == 0
    sealed_path = mirror / "catalog" / "SEALED.json"
    sealed = json.loads(sealed_path.read_text())
    assert sealed["sealed"] is True and sealed["campaign"] == "eeg-pretrain-v1"
    assert sealed["sequence"] == summary["sequence"]
    assert sealed["revision"] == summary["revision"]
    assert sealed["descriptors"] == summary["batches"]
    assert not sealed_path.with_name(sealed_path.name + ".tmp").exists()

    catalog = ShardCatalog({"mirror_dir": str(mirror)}, mirror)
    polled = catalog.poll()
    assert polled["sealed"] is True
    assert polled["sequence"] == sealed["sequence"]
    assert polled["revision"] == sealed["revision"]

    # Refuse to seal while a pending dataset exists.
    pending = mirror / "corpus" / "broken"
    pending.mkdir(parents=True)
    (pending / "build_meta.json").write_text("{}", encoding="utf-8")
    with pytest.raises(CatalogError, match="pending"):
        seal_mirror(mirror, "x")


class _FakeResponse:
    def __init__(self, data: bytes, status: int = 200):
        self._data = data
        self._pos = 0
        self.status = status

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            out = self._data[self._pos:]
            self._pos = len(self._data)
            return out
        out = self._data[self._pos:self._pos + n]
        self._pos += len(out)
        return out

    def getcode(self):
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_remote_modelscope_pagination_pin_resolve_and_range_fetch(tmp_path, monkeypatch):
    mirror = tmp_path / "local_source"
    root = _write_dataset(mirror, "nmt", manifest_format="jsonl")
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(mirror).as_posix()
        files.append({
            "Path": rel, "Type": "blob",
            "Size": path.stat().st_size, "Sha256": _sha(path),
        })
        if rel.endswith("ingest_report.json"):
            continue
        # Ensure the fake response length matches served bytes.
    # No ingest_report is present in ShardWriter output; the full list is valid.
    pages = {1: files[:3], 2: files[3:]}
    assert len(files) >= 4
    calls = []

    def fake_urlopen(req, timeout=60):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        calls.append(url)
        parsed = urllib.parse.urlparse(url)
        if parsed.path == "/api/v1/datasets/luyanaa/Data":
            return _FakeResponse(json.dumps({
                "Code": 200,
                "Data": {"Id": 42, "LatestCommitter": {"ShortId": "short-only", "Id": "id-only"}},
            }).encode())
        if parsed.path == "/api/v1/datasets/42/repo/tree":
            q = urllib.parse.parse_qs(parsed.query)
            assert q["Root"] == ["corpus/nmt"] and q["Recursive"] == ["true"]
            page = int(q["PageNumber"][0])
            if page == 1:
                assert q["Revision"] == ["master"]  # first page resolves branch HEAD
            else:
                assert q["Revision"] == ["rev-full-sha"]  # pinned from repo committer commit
            # File Revision is the commit where each file last changed and must
            # not be mistaken for the repository HEAD.
            page_files = [dict(f, Revision="stale-file-rev") for f in pages.get(page, [])]
            return _FakeResponse(json.dumps({
                "Code": 200,
                "Data": {
                    "Files": page_files, "Total": len(files),
                    "LatestCommitter": {"Id": "rev-full-sha"},
                },
            }).encode())
        prefix = "/datasets/luyanaa/Data/resolve/rev-full-sha/"
        if parsed.path == "/datasets/luyanaa/Data/resolve/rev-full-sha/catalog/SEALED.json":
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        if parsed.path.startswith(prefix):
            rel = urllib.parse.unquote(parsed.path[len(prefix):])
            data = (mirror / rel).read_bytes()
            headers = getattr(req, "headers", {}) or {}
            range_hdr = headers.get("Range") or headers.get("range")
            if range_hdr and range_hdr.startswith("bytes=") and data:
                start = int(range_hdr.split("=", 1)[1].split("-", 1)[0])
                return _FakeResponse(data[start:], status=206)
            return _FakeResponse(data)
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    catalog = ShardCatalog({
        "kind": "modelscope_shards",
        "repo_id": "luyanaa/Data",
        "include_datasets": ["nmt"],
        "discovery": {"mode": "follow", "branch": "master"},
        "download": {"resume": True, "retries": 0},
    }, tmp_path / "cache")
    result = catalog.poll()
    assert result["revision"] == "rev-full-sha"
    assert {b["split"] for b in result["batches"]} == {"train", "val"}
    assert result["pending"] == []
    assert any("PageNumber=2" in u for u in calls)
    loaded = catalog.metadata(result["batches"][0])
    row = loaded["index"][0]

    # Range resume: pre-create half of the .part and serve 206 for the rest.
    dest = tmp_path / "remote" / "payload.bin"
    dest.parent.mkdir(parents=True)
    payload = (root / row["shard_relpath"]).read_bytes()
    split = len(payload) // 2
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(payload[:split])
    out = catalog.fetch(result["batches"][0], row["shard_relpath"], dest, len(payload), row["payload_sha256"])
    assert out == dest and dest.read_bytes() == payload
    assert any("resolve/rev-full-sha/" in u for u in calls)


def test_growing_producer_mixed_splits_and_replay(tmp_path):
    mirror = tmp_path / "mirror"
    # NMT is a validation dataset but has both train and val rows.
    _write_dataset(mirror, "nmt", train_subjects=("nmt_tr1", "nmt_tr2"), val_subjects=("nmt_va1",))
    # Non-validation dataset also mixed: val descriptor must be ignored.
    _write_dataset(mirror, "other", train_subjects=("other_tr",), val_subjects=("other_va",))

    cache, staging = tmp_path / "cache", tmp_path / "staging"
    cfg = _growing_config(
        mirror, cache, staging,
        validation_datasets=["nmt"],
    )
    with GrowingProducer(cfg) as prod:
        status = prod.poll_once(force=True)
        assert status["state"] in ("idle", "waiting")
        assert status["quarantined"] == []
        admitted = status["admitted"]
        splits = {(a["dataset"], a["split"]) for a in admitted}
        assert ("nmt", "train") in splits and ("nmt", "val") in splits
        assert ("other", "train") in splits and ("other", "val") not in splits

        # Mixed dataset: both generated; NMT fixed val once and train not lost.
        db = prod.cache.db
        val_meta = db.execute(
            "SELECT recordings_json, config_json FROM metadata WHERE generation = -1"
        ).fetchone()
        val_recs = json.loads(val_meta[0])
        val_ds = {r["dataset_id"] for r in val_recs}
        assert val_ds == {"nmt"}
        assert {r["canonical_subject_id"] for r in val_recs} == {"nmt:nmt_va1"}
        train_gens = db.execute(
            "SELECT generation, recordings_json, config_json FROM metadata "
            "WHERE generation >= 0 ORDER BY generation"
        ).fetchall()
        assert len(train_gens) >= 2
        nmt_train_recs = []
        for _gen, recs_json, config_json in train_gens:
            recs = json.loads(recs_json)
            cfg_json = json.loads(config_json)
            assert cfg_json["campaign"] == "test-campaign"
            assert cfg_json["catalog_hash"]
            assert cfg_json["catalog_sequence"]
            assert cfg_json["sequence"] == cfg_json["catalog_sequence"]
            if any(r["dataset_id"] == "nmt" for r in recs):
                nmt_train_recs.extend(recs)
        assert {r["canonical_subject_id"] for r in nmt_train_recs} >= {"nmt:nmt_tr1", "nmt:nmt_tr2"}
        # Global IDs distinct across validation + train.
        all_ids = []
        for (recs_json,) in db.execute("SELECT recordings_json FROM metadata").fetchall():
            all_ids.extend(int(r["recording_id"]) for r in json.loads(recs_json))
        assert len(all_ids) == len(set(all_ids))

        # Ledger exists and replay on a fresh cache reproduces the plans.
        ledger = cache / "catalog_ledger.jsonl"
        assert ledger.is_file()
        replay_dir = tmp_path / "replay"
        replay_dir.mkdir()
        os.link(ledger, replay_dir / "catalog_ledger.jsonl")

    fresh_cache, fresh_staging = tmp_path / "fresh_cache", tmp_path / "fresh_staging"
    replay_cfg = _growing_config(
        mirror, fresh_cache, fresh_staging,
        validation_datasets=["nmt"],
        replay_dir=str(replay_dir),
    )
    with GrowingProducer(replay_cfg) as prod:
        status = prod.poll_once(force=True)
        assert status["finished"] is True
        assert status["state"] == "finished"
        db = prod.cache.db
        gens = [r[0] for r in db.execute("SELECT generation FROM metadata").fetchall()]
        assert -1 in gens and max(gens) >= 1
        # No view advance was performed by the producer.
        assert prod.cache.current_generation == -2


def test_legacy_requires_explicit_approval(tmp_path):
    mirror = tmp_path / "mirror"
    _write_dataset(
        mirror, "lemon", preprocess_fp=None, governance_fp=None,
    )
    cache, staging = tmp_path / "cache", tmp_path / "staging"
    cfg = _growing_config(mirror, cache, staging, validation_datasets=["lemon"])
    with GrowingProducer(cfg) as prod:
        status = prod.poll_once(force=True)
        assert status["state"] in ("idle", "waiting")
        assert status["admitted"] == []
        assert len(status["quarantined"]) == 2
        assert (prod.cache_dir / "growing_quarantine.jsonl").is_file()

    approved_cache, approved_staging = tmp_path / "approved_cache", tmp_path / "approved_staging"
    approved = _growing_config(
        mirror, approved_cache, approved_staging, validation_datasets=["lemon"],
        approvals=[{
            "protocol": "legacy-review", "audit_ref": "audit-1", "datasets": ["lemon"],
            "allow_missing_preprocess_fingerprint": True,
            "allow_missing_governance_fingerprint": True,
        }],
    )
    with GrowingProducer(approved) as prod:
        status = prod.poll_once(force=True)
        assert status["quarantined"] == []
        splits = {(a["dataset"], a["split"]) for a in status["admitted"]}
        assert ("lemon", "train") in splits and ("lemon", "val") in splits


def test_validation_panel_multiple_datasets_merged_and_prioritized(tmp_path):
    mirror = tmp_path / "mirror"
    # Alphabetically earlier non-validation dataset; its train descriptors must
    # NOT be admitted ahead of configured validation descriptors.
    _write_dataset(mirror, "aaa_other", train_subjects=("aaa_tr",), val_subjects=("aaa_va",))
    _write_dataset(mirror, "nmt", train_subjects=("nmt_tr1", "nmt_tr2"), val_subjects=("nmt_va1",))
    _write_dataset(mirror, "ds002778", train_subjects=("ds_tr",), val_subjects=("ds_va1", "ds_va2"))

    cache, staging = tmp_path / "cache", tmp_path / "staging"
    cfg = _growing_config(
        mirror, cache, staging,
        validation_datasets=["nmt", "ds002778"],
    )
    with GrowingProducer(cfg) as prod:
        status = prod.poll_once(force=True)
        assert status["quarantined"] == []
        admitted_order = [(a["dataset"], a["split"]) for a in status["admitted"]]
        # Both configured val descriptors are admitted first.
        assert admitted_order[:2] == [("ds002778", "val"), ("nmt", "val")]
        splits = set(admitted_order)
        assert ("ds002778", "train") in splits and ("nmt", "train") in splits
        assert ("aaa_other", "val") not in splits

        db = prod.cache.db
        val_row = db.execute(
            "SELECT recordings_json, subjects_json, shards_json FROM metadata "
            "WHERE generation = -1"
        ).fetchone()
        assert val_row is not None
        val_recordings = json.loads(val_row[0])
        val_subjects = json.loads(val_row[1])
        val_shards = json.loads(val_row[2])
        assert {r["dataset_id"] for r in val_recordings} == {"nmt", "ds002778"}
        assert set(val_subjects) == {"nmt:nmt_va1", "ds002778:ds_va1", "ds002778:ds_va2"}
        assert len(val_shards) >= 2
        # Names from both validation datasets must be present in train gens too.
        train_datasets = set()
        for (recs_json,) in db.execute(
            "SELECT recordings_json FROM metadata WHERE generation >= 0"
        ).fetchall():
            train_datasets.update(r["dataset_id"] for r in json.loads(recs_json))
        assert {"nmt", "ds002778", "aaa_other"} <= train_datasets

        view = prod.cache.try_advance()
        assert view is not None
        meta = json.loads((view / "build_meta.json").read_text())
        splits_json = json.loads((view / "splits.json").read_text())
        val_windows = sum(
            int(r["n_rows"]) for r in prod.cache.resident_rows()
            if int(r["split"]) == 1
        )
        assert meta["counts"]["windows"] > val_windows > 0
        assert set(splits_json["val_subjects"]) == {
            "nmt:nmt_va1", "ds002778:ds_va1", "ds002778:ds_va2"
        }
        all_view_recordings = [
            r for r in val_recordings
        ] + [
            r for (recs_json,) in db.execute(
                "SELECT recordings_json FROM metadata WHERE generation >= 0"
            ).fetchall() for r in json.loads(recs_json)
        ]
        assert {r["dataset_id"] for r in all_view_recordings} >= {"nmt", "ds002778"}
        assert meta["counts"]["by_split"]["val"] == val_windows


def test_max_prefetch_ahead_does_not_block_validation_at_startup(tmp_path):
    mirror = tmp_path / "mirror"
    _write_dataset(mirror, "aaa_other", train_subjects=("aaa_tr",), val_subjects=("aaa_va",))
    _write_dataset(mirror, "nmt", train_subjects=("nmt_tr",), val_subjects=("nmt_va",))
    cache, staging = tmp_path / "cache", tmp_path / "staging"
    cfg = _growing_config(
        mirror, cache, staging,
        validation_datasets=["nmt"],
    )
    cfg["stream"]["max_prefetch_ahead"] = 1
    with GrowingProducer(cfg) as prod:
        # force=False: validation is admitted first despite the startup
        # sentinel and prefetch gating; gen 0 fits, gen 1 blocks.
        status = prod.poll_once(force=False)
        admitted = [(a["dataset"], a["split"]) for a in status["admitted"]]
        assert admitted[0] == ("nmt", "val")
        # Validation is prioritized, then training in deterministic order; the
        # first train generation is admitted (prefetch gate from sentinel -1).
        assert any(split == "train" for _ds, split in admitted)
        # Two train generations would exceed ahead=1 from sentinel -1; the
        # remaining train batch is blocked, not a deadlock of validation.
        assert status["blocked"] is True
        assert status["state"] == "backpressure"
        db = prod.cache.db
        val_subjects = json.loads(db.execute(
            "SELECT subjects_json FROM metadata WHERE generation = -1"
        ).fetchone()[0])
        assert val_subjects == ["nmt:nmt_va"]
        assert db.execute(
            "SELECT 1 FROM growing_batches WHERE dataset='nmt' AND split='val' AND status='admitted'"
        ).fetchone() is not None
        # Another poll is idempotent for validation (no duplicate admission).
        status2 = prod.poll_once(force=False)
        assert ("nmt", "val") not in {
            (a["dataset"], a["split"]) for a in status2["admitted"]
        }


def test_remote_sealed_marker_and_revision_drift(tmp_path, monkeypatch):
    mirror = tmp_path / "local_source"
    _write_dataset(mirror, "nmt", manifest_format="jsonl")
    files = []
    for path in sorted((mirror / "corpus" / "nmt").rglob("*")):
        if path.is_file():
            rel = path.relative_to(mirror).as_posix()
            files.append({"Path": rel, "Type": "blob", "Size": path.stat().st_size})
    revision = "a" * 40

    def make_fake(seal_payload, drift=False):
        def fake_urlopen(req, timeout=60):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            parsed = urllib.parse.urlparse(url)
            if parsed.path == "/api/v1/datasets/luyanaa/Data":
                return _FakeResponse(json.dumps({
                    "Data": {"Id": 42, "LatestCommitter": {"ShortId": "abc", "Id": revision}},
                }).encode())
            if parsed.path == "/api/v1/datasets/42/repo/tree":
                q = urllib.parse.parse_qs(parsed.query)
                page = int(q["PageNumber"][0])
                if page == 1:
                    rev = revision
                    data = {
                        "Files": [dict(f, Revision=rev) for f in files[:2]],
                        "Total": len(files),
                        "LatestCommitter": {"Id": rev, "ShortId": rev[:8]},
                    }
                else:
                    rev = ("b" * 40) if drift else revision
                    data = {
                        "Files": [dict(f, Revision=rev) for f in files[2:]],
                        "Total": len(files),
                        "LatestCommitter": {"Id": rev, "ShortId": rev[:8]},
                    }
                return _FakeResponse(json.dumps({"Data": data}).encode())
            prefix = f"/datasets/luyanaa/Data/resolve/{revision}/"
            if parsed.path == f"/datasets/luyanaa/Data/resolve/{revision}/catalog/SEALED.json":
                if seal_payload is None:
                    raise urllib.error.HTTPError(url, 404, "not found", {}, None)
                return _FakeResponse(json.dumps(seal_payload).encode())
            if parsed.path.startswith(prefix):
                rel = urllib.parse.unquote(parsed.path[len(prefix):])
                return _FakeResponse((mirror / rel).read_bytes())
            raise AssertionError(f"unexpected URL {url}")
        return fake_urlopen

    monkeypatch.setattr(urllib.request, "urlopen", make_fake({"sealed": True, "sequence": "seq-1", "revision": revision}))
    catalog = ShardCatalog({
        "kind": "modelscope_shards", "repo_id": "luyanaa/Data",
        "download": {"retries": 0},
    }, tmp_path / "cache")
    result = catalog.poll()
    assert result["revision"] == revision
    assert result["sealed"] is True
    assert result["sequence"] == "seq-1"

    monkeypatch.setattr(urllib.request, "urlopen", make_fake(None, drift=True))
    catalog2 = ShardCatalog({
        "kind": "modelscope_shards", "repo_id": "luyanaa/Data",
        "download": {"retries": 0},
    }, tmp_path / "cache2")
    with pytest.raises(CatalogError, match="HEAD moved"):
        catalog2.poll()


# ---------------------------------------------------------------------------
# P0 hardening: config consistency, HTTP/tree/SEALED integrity, retry, atomicity


_MISSING = object()


def test_stream_growing_config_consistent_across_entries(tmp_path):
    from neobert.eeg.streaming import StreamConsumer

    counter = {"i": 0}

    def make_stream(**overrides):
        counter["i"] += 1
        i = counter["i"]
        stream = dict(_growing_config(tmp_path / "m", tmp_path / f"c{i}", tmp_path / f"s{i}")["stream"])
        stream["cache_dir"] = str(tmp_path / f"cache_{i}")
        stream["staging_dir"] = str(tmp_path / f"staging_{i}")
        for k, v in overrides.items():
            if v is _MISSING:
                stream.pop(k, None)
            else:
                stream[k] = v
        return stream

    enabled_cases = [
        {"mode": "growing", "growing": {}},
        {"mode": "growing", "growing": True},
        {"mode": "growing", "growing": _MISSING},
        {"growing": {"pause_after_idle_seconds": 5}, "mode": ""},
    ]
    for i, case in enumerate(enabled_cases):
        stream = make_stream(**case)
        resolved = resolve_growing_config(stream)
        assert isinstance(resolved, dict), case
        cfg = {"stream": stream, "sources": [{"kind": "synthetic", "dataset_id": "s0"}]}
        prod = Producer(cfg)
        try:
            assert isinstance(prod, GrowingProducer), case
            assert prod.acquisition.growing is True, case
            consumer = StreamConsumer(
                prod.cache, {"corpus_dir": str(tmp_path / f"corpus_{i}")},
                tmp_path / f"ledger_{i}.jsonl", growing=resolved,
            )
            assert consumer.growing is True, case
        finally:
            prod.close()

    disabled_cases = [
        {"growing": False, "mode": ""},
        {"growing": False, "mode": "streaming"},
        {"growing": None, "mode": "streaming"},
        {"growing": _MISSING, "mode": "streaming"},
    ]
    for i, case in enumerate(disabled_cases):
        stream = make_stream(**case)
        assert resolve_growing_config(stream) is None, case
        cfg = {"stream": stream, "sources": [{"kind": "synthetic", "dataset_id": "s0"}]}
        prod = Producer(cfg)
        try:
            assert type(prod) is Producer, case
            assert prod.acquisition.growing is False, case
            consumer = StreamConsumer(
                prod.cache, {"corpus_dir": str(tmp_path / f"corpus_dis_{i}")},
                tmp_path / f"ledger_dis_{i}.jsonl", growing=None,
            )
            assert consumer.growing is False, case
        finally:
            prod.close()

    for bad in (
        {"mode": "growing", "growing": False},
        {"mode": "streaming", "growing": {}},
        {"mode": "streaming", "growing": True},
        {"growing": "yes"},
    ):
        stream = make_stream(**bad)
        with pytest.raises(ValueError):
            resolve_growing_config(stream)
        with pytest.raises(ValueError):
            Producer({"stream": stream, "sources": [{"kind": "synthetic"}]})


def _make_remote_fake(mirror: Path, revision: str, extra_seal=None, hooks=None):
    files = []
    for p in sorted((mirror / "corpus").rglob("*")):
        if p.is_file():
            rel = p.relative_to(mirror).as_posix()
            files.append({"Path": rel, "Type": "blob", "Size": p.stat().st_size, "Sha256": _sha(p)})
    calls = []

    def fake_urlopen(req, timeout=60):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        parsed = urllib.parse.urlparse(url)
        calls.append(url)
        if hooks is not None:
            override = hooks(url, parsed, req)
            if override is not None:
                return override
        if parsed.path == "/api/v1/datasets/luyanaa/Data":
            return _FakeResponse(json.dumps({
                "Code": 200, "Success": True,
                "Data": {"Id": 42, "LatestCommitter": {"Id": revision, "ShortId": revision[:8]}},
            }).encode())
        if parsed.path == "/api/v1/datasets/42/repo/tree":
            q = urllib.parse.parse_qs(parsed.query)
            root = q["Root"][0]
            page = int(q["PageNumber"][0])
            subset = [
                f for f in files
                if f["Path"] == root or f["Path"].startswith(root.rstrip("/") + "/")
            ]
            chunk = subset[(page - 1) * 100: page * 100]
            return _FakeResponse(json.dumps({
                "Code": 200, "Success": True,
                "Data": {
                    "Files": chunk, "Total": len(subset),
                    "LatestCommitter": {"Id": revision, "ShortId": revision[:8]},
                },
            }).encode())
        prefix = f"/datasets/luyanaa/Data/resolve/{revision}/"
        if parsed.path.startswith(prefix):
            rel = urllib.parse.unquote(parsed.path[len(prefix):])
            if rel in ("catalog/SEALED.json", "corpus/SEALED.json"):
                if extra_seal is None:
                    raise urllib.error.HTTPError(url, 404, "not found", {}, None)
                return _FakeResponse(json.dumps(extra_seal).encode())
            fp = mirror / rel
            if not fp.is_file():
                raise urllib.error.HTTPError(url, 404, "not found", {}, None)
            data = fp.read_bytes()
            headers = req.headers or {}
            range_hdr = headers.get("Range") or headers.get("range")
            if range_hdr and range_hdr.startswith("bytes="):
                start = int(range_hdr.split("=", 1)[1].split("-", 1)[0])
                return _FakeResponse(data[start:], status=206)
            return _FakeResponse(data)
        if "/resolve/" in parsed.path:
            raise urllib.error.HTTPError(url, 404, "not found at unpinned revision", {}, None)
        raise AssertionError(f"unexpected URL {url}")

    return fake_urlopen, calls


def test_remote_http_business_codes_and_data_null_rejected(tmp_path, monkeypatch):
    mirror = tmp_path / "m"
    _write_dataset(mirror, "nmt")
    rev = "c" * 40

    # 1) HTTP 200 with business failure Code=429 is retried, never parsed as tree data.
    attempts = {"n": 0}

    def rate_limit_hook(url, parsed, req):
        if parsed.path == "/api/v1/datasets/42/repo/tree":
            attempts["n"] += 1
            return _FakeResponse(json.dumps({
                "Code": 429, "Success": False, "Message": "Too many requests", "Data": None,
            }).encode())
        return None

    fake, _ = _make_remote_fake(mirror, rev, hooks=rate_limit_hook)
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    cat = ShardCatalog({
        "repo_id": "luyanaa/Data", "include_datasets": ["nmt"],
        "download": {"retries": 2, "backoff_base_seconds": 0},
    }, tmp_path / "c1")
    with pytest.raises(RetryableCatalogError):
        cat.poll()
    assert attempts["n"] == 3  # 1 initial + 2 retries

    # 2) Data: null even with a SEALED.json present must never become sealed empty EOF.
    fake2, _ = _make_remote_fake(
        mirror, rev,
        extra_seal={"sealed": True, "sequence": "s1", "revision": rev},
        hooks=lambda url, parsed, req: (
            _FakeResponse(json.dumps({"Code": 200, "Success": True, "Data": None}).encode())
            if parsed.path == "/api/v1/datasets/42/repo/tree" else None
        ),
    )
    monkeypatch.setattr(urllib.request, "urlopen", fake2)
    cat2 = ShardCatalog({
        "repo_id": "luyanaa/Data", "include_datasets": ["nmt"],
        "download": {"retries": 0},
    }, tmp_path / "c2")
    with pytest.raises(RetryableCatalogError):
        cat2.poll()

    # Producer must convert that into retry_wait (not failed, not finished).
    monkeypatch.setattr(urllib.request, "urlopen", fake2)
    stream_cfg = _growing_config(mirror, tmp_path / "pc", tmp_path / "ps")["stream"]
    stream_cfg["growing"]["retry_initial_seconds"] = 0.01
    src = {
        "kind": "modelscope_shards", "repo_id": "luyanaa/Data",
        "include_datasets": ["nmt"],
        "discovery": {"mode": "follow", "branch": "master"},
        "download": {"retries": 0},
    }
    with GrowingProducer({"stream": stream_cfg, "sources": [src]}) as prod:
        status = prod.poll_once(force=True)
        assert status["state"] == "retry_wait"
        assert status["finished"] is False
        saved = json.loads((prod.cache_dir / "producer_status.json").read_text())
        assert saved["sealed"] is False and saved["finished"] is False and "error" not in saved

    # 3) Non-retryable business code (400) fails fast without inner retry storm.
    calls = {"n": 0}

    def bad_req_hook(url, parsed, req):
        if parsed.path == "/api/v1/datasets/42/repo/tree":
            calls["n"] += 1
            return _FakeResponse(json.dumps({
                "Code": 40001, "Success": False, "Message": "invalid repository", "Data": None,
            }).encode())
        return None

    fake3, _ = _make_remote_fake(mirror, rev, hooks=bad_req_hook)
    monkeypatch.setattr(urllib.request, "urlopen", fake3)
    cat3 = ShardCatalog({
        "repo_id": "luyanaa/Data",
        "download": {"retries": 5, "backoff_base_seconds": 0},
    }, tmp_path / "c3")
    with pytest.raises(CatalogError):
        cat3.poll()
    assert calls["n"] == 1


def test_sealed_http_failure_does_not_silently_continue(tmp_path, monkeypatch):
    mirror = tmp_path / "m"
    _write_dataset(mirror, "nmt")
    rev = "d" * 40

    def seal_503(url, parsed, req):
        if parsed.path.endswith("/resolve/" + rev + "/catalog/SEALED.json"):
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None)
        return None

    fake, _ = _make_remote_fake(mirror, rev, hooks=seal_503)
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    cat = ShardCatalog({
        "repo_id": "luyanaa/Data", "download": {"retries": 0},
    }, tmp_path / "c")
    with pytest.raises(RetryableCatalogError):
        cat.poll()


def test_explicit_branch_and_sealed_revision_pin_git_commit(tmp_path, monkeypatch):
    mirror = tmp_path / "m"
    root = _write_dataset(mirror, "nmt")
    rev = "e" * 40
    local_meta_hash = "f" * 64  # what seal_mirror writes into SEALED.json (not a git commit)

    fake, _ = _make_remote_fake(
        mirror, rev,
        extra_seal={"sealed": True, "sequence": "seq-seal", "revision": local_meta_hash},
    )
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    cat = ShardCatalog({
        "repo_id": "luyanaa/Data",
        "revision": "master",  # mutable branch explicitly configured
        "include_datasets": ["nmt"],
        "download": {"retries": 0},
    }, tmp_path / "c")
    result = cat.poll()
    assert result["sealed"] is True
    assert result["sequence"] == "seq-seal"
    assert result["revision"] == rev
    assert result["seal_revision"] == local_meta_hash
    for desc in result["batches"]:
        assert desc["revision"] == rev

    # Force metadata fetch over HTTP (bypass poll's in-memory cache).
    cat._remote_meta_cache.clear()
    loaded = cat.metadata(result["batches"][0])
    assert loaded["index"]
    row = loaded["index"][0]
    dest = tmp_path / "payload.bin"
    cat.fetch(result["batches"][0], row["shard_relpath"], dest, row["size_bytes"], row["payload_sha256"])
    assert dest.read_bytes() == (root / row["shard_relpath"]).read_bytes()


def test_growing_shard_503_retry_wait_then_admitted_without_quarantine(tmp_path, monkeypatch):
    mirror = tmp_path / "m"
    _write_dataset(mirror, "nmt", train_subjects=("t1",), val_subjects=("v1",))
    rev = "a" * 40
    fail_shard = {"on": True}

    def shard_503(url, parsed, req):
        if not parsed.path.startswith(f"/datasets/luyanaa/Data/resolve/{rev}/"):
            return None
        rel = urllib.parse.unquote(parsed.path.split(f"/resolve/{rev}/", 1)[1])
        if fail_shard["on"] and rel.endswith(".bin"):
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None)
        return None

    fake, _ = _make_remote_fake(mirror, rev, hooks=shard_503)
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    cfg = _growing_config(mirror, tmp_path / "cache", tmp_path / "staging", retry_initial_seconds=0.03)
    src = dict(cfg["sources"][0])
    src.pop("mirror_dir", None)
    src["include_datasets"] = ["nmt"]
    src["download"] = {"resume": True, "retries": 0, "backoff_base_seconds": 0}

    with GrowingProducer({"stream": cfg["stream"], "sources": [src]}) as prod:
        s1 = prod.poll_once(force=True)
        assert s1["finished"] is False
        assert s1["state"] == "retry_wait"
        assert s1["quarantined"] == []
        statuses = [
            r[0] for r in prod.cache.db.execute(
                "SELECT status FROM growing_batches WHERE status != 'skipped'"
            ).fetchall()
        ]
        assert statuses and set(statuses) == {"retry_wait"}
        assert s1["admitted"] == []
        assert not prod.quarantine_path.exists()
        assert "error" not in json.loads((prod.cache_dir / "producer_status.json").read_text())
        assert "error" not in json.loads(prod.state_path.read_text())
        # Staging preserved for resume (manifests/payloads kept).
        staged_files = [p for p in prod.staging_dir.rglob("*") if p.is_file()]
        assert staged_files

        time.sleep(0.05)
        fail_shard["on"] = False
        s2 = prod.poll_once(force=True)
        assert len(s2["admitted"]) == 1
        assert s2["quarantined"] == []
        rows = prod.cache.db.execute(
            "SELECT status, next_retry_at FROM growing_batches WHERE status != 'skipped'"
        ).fetchall()
        assert rows and all(r[0] == "admitted" and r[1] is None for r in rows)
        assert not prod.quarantine_path.exists()
        assert "error" not in json.loads(prod.state_path.read_text())
        assert "last_error" not in json.loads(prod.state_path.read_text())


def test_growing_poll_network_errors_backoff_and_run_daemon_survives(tmp_path, monkeypatch):
    mirror = tmp_path / "m"
    _write_dataset(mirror, "nmt", train_subjects=("t1",), val_subjects=("v1",))
    seal_mirror(mirror, "c")
    cfg = _growing_config(
        mirror, tmp_path / "cache", tmp_path / "staging",
        retry_initial_seconds=0.02, poll_seconds=0.02,
    )
    cfg["stream"]["poll_seconds"] = 0.02
    errors = []
    real_poll = ShardCatalog.poll
    calls = {"n": 0}

    def flaky_poll(self):
        if self.local:
            calls["n"] += 1
            if calls["n"] <= 2:
                raise RetryableCatalogError("simulated HTTP 429 / connection reset")
        return real_poll(self)

    monkeypatch.setattr(ShardCatalog, "poll", flaky_poll)
    state_paths = {}

    def target():
        prod = GrowingProducer(cfg)
        state_paths["state"] = prod.state_path
        state_paths["status"] = prod.cache_dir / "producer_status.json"
        try:
            prod.run()
        except BaseException as exc:  # pragma: no cover - failure diagnostics
            errors.append(exc)
        finally:
            prod.close()

    t = threading.Thread(target=target)
    t.start()
    t.join(timeout=15.0)
    assert not t.is_alive(), "producer daemon died or hung on transient poll errors"
    assert not errors, errors
    assert calls["n"] >= 3
    saved_state = json.loads(state_paths["state"].read_text())
    saved_status = json.loads(state_paths["status"].read_text())
    assert saved_state["finished"] is True
    assert "error" not in saved_state and "last_error" not in saved_state
    assert saved_status["state"] == "finished" and saved_status["finished"] is True
    assert "error" not in saved_status


@pytest.mark.parametrize(
    "pressure_exc",
    [
        CachePressureError("simulated quota exhausted"),
        OSError(errno.ENOSPC, "No space left on device"),
    ],
    ids=["cache_pressure", "enospc"],
)
def test_growing_backpressure_keeps_staging_and_recovers(tmp_path, monkeypatch, pressure_exc):
    mirror = tmp_path / "m"
    _write_dataset(mirror, "nmt", train_subjects=("t1",), val_subjects=("v1",))
    cfg = _growing_config(
        mirror, tmp_path / "cache", tmp_path / "staging",
        retry_initial_seconds=0.02, backpressure_poll_seconds=0.02,
    )
    cfg["stream"]["backpressure_poll_seconds"] = 0.02
    real_admit = ShardCache.admit
    calls = {"n": 0}

    def flaky_admit(self, row, payload_src, manifest_src):
        calls["n"] += 1
        if calls["n"] == 1:
            raise pressure_exc
        return real_admit(self, row, payload_src, manifest_src)

    monkeypatch.setattr(ShardCache, "admit", flaky_admit)
    with GrowingProducer(cfg) as prod:
        s1 = prod.poll_once(force=True)
        assert s1["finished"] is False
        assert s1["state"] == "backpressure"
        assert s1["quarantined"] == []
        rows = prod.cache.db.execute(
            "SELECT status, retry_kind FROM growing_batches"
        ).fetchall()
        assert rows and all(r[0] == "retry_wait" and r[1] == "pressure" for r in rows)
        assert not prod.quarantine_path.exists()
        stage_files_before = [p for p in prod.staging_dir.rglob("*") if p.is_file()]
        assert stage_files_before  # staging kept on pressure

        time.sleep(0.04)
        s2 = prod.poll_once(force=True)
        assert len(s2["admitted"]) == 1
        assert prod.cache.db.execute(
            "SELECT COUNT(*) FROM growing_batches WHERE status = 'admitted'"
        ).fetchone()[0] == 1
        # Staging cleaned only after success.
        stage_files_after = [p for p in prod.staging_dir.rglob("*") if p.is_file()]
        assert stage_files_after == []


def test_growing_admission_atomic_rollback_and_restart_reconcile(tmp_path, monkeypatch):
    mirror = tmp_path / "m"
    _write_dataset(mirror, "ds1", train_subjects=("t1",), val_subjects=("v1",))
    cache_dir, staging = tmp_path / "cache", tmp_path / "staging"
    cfg = _growing_config(
        mirror, cache_dir, staging, retry_initial_seconds=0.01,
    )

    # 1) Fault after register_metadata but before growing_batches insert inside
    #    the outer transaction: both must roll back; retry lands cleanly once.
    prod = GrowingProducer(cfg)
    real_reg = prod.cache.register_metadata
    injected = {"once": True}

    def crashing_reg(*args, **kwargs):
        result = real_reg(*args, **kwargs)
        gen = args[0] if args else kwargs.get("generation")
        if injected["once"] and int(gen) >= 0:
            injected["once"] = False
            raise RuntimeError("simulated power loss inside admission transaction")
        return result

    monkeypatch.setattr(prod.cache, "register_metadata", crashing_reg)
    s1 = prod.poll_once(force=True)
    assert s1["finished"] is False
    assert prod.cache.db.execute(
        "SELECT COUNT(*) FROM metadata WHERE generation >= 0"
    ).fetchone()[0] == 0  # metadata rolled back with ledger row!
    assert prod.cache.db.execute(
        "SELECT COUNT(*) FROM growing_batches WHERE status = 'admitted'"
    ).fetchone()[0] == 0
    assert prod.cache.db.execute(
        "SELECT status FROM growing_batches"
    ).fetchone()[0] == "retry_wait"
    monkeypatch.setattr(prod.cache, "register_metadata", real_reg)
    time.sleep(0.03)
    s2 = prod.poll_once(force=True)
    assert len(s2["admitted"]) == 1
    assert s2["admitted"][0]["generation"] == 0
    assert prod.cache.db.execute(
        "SELECT generation FROM growing_batches WHERE status = 'admitted'"
    ).fetchone()[0] == 0
    prod.close()

    # 2) Simulate historical pre-fix crash: metadata committed for gen>=0 while
    #    growing_batches row was deleted before crash.  Reopen must backfill and
    #    never re-admit the same recording_ids into another generation.
    db = __import__("sqlite3").connect(str(cache_dir / "cache_state.db"))
    meta_gens_before = [
        r[0] for r in db.execute("SELECT generation FROM metadata WHERE generation >= 0 ORDER BY 1")
    ]
    db.execute("DELETE FROM growing_batches WHERE status = 'admitted'")
    db.commit()
    db.close()

    prod2 = GrowingProducer(cfg)
    try:
        backfilled = prod2.cache.db.execute(
            "SELECT COUNT(*) FROM growing_batches WHERE status = 'admitted'"
        ).fetchone()[0]
        assert backfilled == len(meta_gens_before)
        s3 = prod2.poll_once(force=True)
        assert s3["admitted"] == []  # nothing re-admitted
        all_rec_ids = []
        for (recs_json,) in prod2.cache.db.execute(
            "SELECT recordings_json FROM metadata WHERE generation >= -1"
        ).fetchall():
            all_rec_ids.extend(int(r["recording_id"]) for r in json.loads(recs_json))
        assert len(all_rec_ids) == len(set(all_rec_ids))

        # 3) generation >= 0 metadata is immutable: overwrite refused.
        row = prod2.cache.db.execute(
            "SELECT recordings_json, subjects_json, config_json, shards_json FROM metadata "
            "WHERE generation >= 0 LIMIT 1"
        ).fetchone()
        with pytest.raises(InfraError, match="already registered"):
            prod2.cache.register_metadata(
                0, json.loads(row[0]), json.loads(row[1]), json.loads(row[2]),
                shard_relpaths=json.loads(row[3]) if row[3] else None,
            )
    finally:
        prod2.close()

    # Closing producer stops publisher thread promptly.
    assert prod2._publisher_thread is not None and not prod2._publisher_thread.is_alive()


def test_growing_heartbeats_continue_during_slow_blocking_download(tmp_path, monkeypatch):
    mirror = tmp_path / "m"
    _write_dataset(mirror, "nmt", train_subjects=("t1",), val_subjects=("v1",))
    cfg = _growing_config(mirror, tmp_path / "cache", tmp_path / "staging")
    cfg["stream"]["heartbeat_interval_seconds"] = 0.05
    real_fetch = ShardCatalog.fetch
    observed = {}

    def slow_fetch(self, batch, relpath, dest, size, sha256):
        if str(relpath).endswith(".bin") and not observed:
            initial = json.loads((Path(cfg["stream"]["cache_dir"]) / "producer_status.json").read_text())
            observed["initial_hb"] = initial["heartbeat_at"]
            observed["instance"] = initial.get("producer_instance_id")
            time.sleep(0.35)  # main thread blocked well past several intervals
            during = json.loads((Path(cfg["stream"]["cache_dir"]) / "producer_status.json").read_text())
            observed["during_hb"] = during["heartbeat_at"]
            observed["during_seq"] = during["status_sequence"]
            observed["initial_seq"] = initial["status_sequence"]
        return real_fetch(self, batch, relpath, dest, size, sha256)

    monkeypatch.setattr(ShardCatalog, "fetch", slow_fetch)
    with GrowingProducer(cfg) as prod:
        prod.poll_once(force=True)
        assert observed["during_hb"] > observed["initial_hb"] + 0.1
        assert observed["during_seq"] > observed["initial_seq"]
        assert observed["instance"]  # instance id present


# ---------------------------------------------------------------------------
# Stage 1/2: sub-batch splitting, fixed validation panel, durable pin (cache
# tests live in test_eeg_cache.py; consumer tests in test_eeg_growing_consumer.py)


def test_sub_batch_split_prefetch_gate_idempotency_and_replay(tmp_path):
    mirror = tmp_path / "mirror"
    subjects = tuple(f"tr{i:02d}" for i in range(12))
    _write_dataset(
        mirror, "bigds", train_subjects=subjects, val_subjects=("va1",),
        max_shard_bytes=60_000,
    )
    cache, staging = tmp_path / "cache", tmp_path / "staging"
    cfg = _growing_config(
        mirror, cache, staging,
        validation_datasets=["bigds"],
        generation_target_windows=4,
    )
    cfg["stream"]["max_prefetch_ahead"] = 2

    with GrowingProducer(cfg) as prod:
        cat = ShardCatalog(cfg["sources"][0], cache)
        descs = cat.poll()["batches"]
        train_desc = next(d for d in descs if d["split"] == "train")
        orig_batch_id = train_desc["batch_id"]
        index_train = [r for r in cat.metadata(train_desc)["index"] if int(r["split"]) == 0]
        expected_chunks = prod._plan_sub_batches(index_train)
        assert len(expected_chunks) >= 4, "test corpus must yield >=4 logical sub-batches"

        # force=False: ahead=2 from sentinel -1 admits logical gens 0 and 1 only.
        s1 = prod.poll_once(force=False)
        assert s1["quarantined"] == []
        assert s1["blocked"] is True and s1["state"] == "backpressure"
        assert [(a["dataset"], a["split"]) for a in s1["admitted"] if a["split"] == "val"] == [("bigds", "val")]
        t1 = [a for a in s1["admitted"] if a["split"] == "train"]
        assert [a["generation"] for a in t1] == [0, 1]
        assert all(a["batch_id"].startswith(f"{orig_batch_id}@") for a in t1)

        db = prod.cache.db
        # Source batch identity is preserved while each sub-batch owns one gen.
        cfgs = [
            json.loads(r[0]) for r in db.execute(
                "SELECT config_json FROM metadata WHERE generation >= 0 ORDER BY generation"
            ).fetchall()
        ]
        assert len(cfgs) == 2
        assert all(c["source_batch_id"] == orig_batch_id for c in cfgs)
        sub_shard_lists = [json.loads(r[0]) for r in db.execute(
            "SELECT shards_json FROM metadata WHERE generation >= 0 ORDER BY generation"
        ).fetchall()]
        all_admitted_rels = [rel for sub in sub_shard_lists for rel in sub]
        assert len(all_admitted_rels) == len(set(all_admitted_rels))
        assert len(all_admitted_rels) < len(index_train)  # remaining chunks not yet admitted

        # Restart producer: deterministic plan, no duplicate admission, still gated.
        next_gen_after_restart = int(prod._state["next_generation"])
        assert next_gen_after_restart == 2

    with GrowingProducer(cfg) as prod2:
        db = prod2.cache.db
        s2 = prod2.poll_once(force=False)
        assert s2["blocked"] is True
        assert [a for a in s2["admitted"] if a["split"] == "train"] == []

        # Consumer advances to gen 0: prefetch window opens for logical gen 2.
        prod2.cache.advance_generation(0)
        s3 = prod2.poll_once(force=False)
        t3 = [a for a in s3["admitted"] if a["split"] == "train"]
        assert [a["generation"] for a in t3] == [2]

        # Remaining chunks drain cleanly once force=True (or consumer catches up).
        s4 = prod2.poll_once(force=True)
        assert s4["blocked"] is False
        # Every source train shard is covered by exactly one sub-batch's
        # shard_relpaths, and each sub-batch owns exactly one cache generation.
        sub_relpaths = []
        sub_gens = []
        for plan_raw, gen in db.execute(
            "SELECT plan_json, generation FROM growing_batches "
            "WHERE status = 'admitted' AND split = 'train' ORDER BY generation"
        ).fetchall():
            plan = json.loads(plan_raw)
            sub_relpaths.append(list(plan["batch"]["shard_relpaths"]))
            sub_gens.append(int(gen))
        assert sub_gens == list(range(len(sub_gens)))
        flat = [rel for sub in sub_relpaths for rel in sub]
        assert len(flat) == len(set(flat))
        assert sorted(flat) == sorted(str(r["shard_relpath"]) for r in index_train)
        cache_train_rels = [
            r[0] for r in db.execute(
                "SELECT shard_relpath FROM shards WHERE state = 'resident' AND split = 0"
            ).fetchall()
        ]
        assert len(cache_train_rels) == len(index_train)

    # Ledger replay on a fresh cache reproduces identical sub-batch generations,
    # recording/window identities and shard relpaths.
    ledger = cache / "catalog_ledger.jsonl"
    replay_dir = tmp_path / "replay"
    replay_dir.mkdir()
    os.link(ledger, replay_dir / "catalog_ledger.jsonl")

    def snapshot_tables(cache_dir):
        with ShardCache(cache_dir, quota_bytes=256 * 1024**2) as sc:
            rows = sc.db.execute(
                "SELECT generation, recordings_json, subjects_json, shards_json "
                "FROM metadata ORDER BY generation"
            ).fetchall()
            shard_rows = sc.db.execute(
                "SELECT shard_relpath, manifest_relpath, generation, split FROM shards "
                "WHERE state = 'resident' ORDER BY shard_relpath"
            ).fetchall()
        return rows, shard_rows

    expected_meta, expected_shards = snapshot_tables(cache)
    fresh_cache, fresh_staging = tmp_path / "fresh_cache", tmp_path / "fresh_staging"
    replay_cfg = _growing_config(
        mirror, fresh_cache, fresh_staging,
        validation_datasets=["bigds"], replay_dir=str(replay_dir),
        generation_target_windows=4,
    )
    replay_cfg["stream"]["max_prefetch_ahead"] = 2
    with GrowingProducer(replay_cfg) as rprod:
        rs = rprod.poll_once(force=True)
        assert rs["finished"] is True and rs["state"] == "finished"
    got_meta, got_shards = snapshot_tables(fresh_cache)
    assert got_meta == expected_meta
    assert got_shards == expected_shards


def test_sub_batch_indivisible_shard_exceeding_quota_fails_explicitly(tmp_path):
    mirror = tmp_path / "mirror"
    _write_dataset(mirror, "huge", train_subjects=("s1", "s2"), max_shard_bytes=60_000)
    cache, staging = tmp_path / "cache", tmp_path / "staging"
    cfg = _growing_config(mirror, cache, staging)
    with GrowingProducer(cfg) as prod:
        quota = int(prod.cache.quota_bytes)
        prod.cache.quota_bytes = 1024  # smaller than one indivisible shard
        try:
            status = prod.poll_once(force=True)
        finally:
            prod.cache.quota_bytes = quota
        assert status["quarantined"], status
        assert any("quota_bytes" in str(q.get("reason")) for q in status["quarantined"])
        # Terminal quarantine, not retry_wait backpressure loop.
        retry_rows = prod.cache.db.execute(
            "SELECT COUNT(*) FROM growing_batches WHERE status = 'retry_wait'"
        ).fetchone()[0]
        assert retry_rows == 0


def test_fixed_validation_panel_persisted_and_enforced(tmp_path):
    mirror = tmp_path / "mirror"
    _write_dataset(mirror, "ds_a", train_subjects=("a_tr",), val_subjects=("a_va",))
    _write_dataset(mirror, "ds_b", train_subjects=("b_tr",), val_subjects=("b_va1", "b_va2"))
    _write_dataset(mirror, "ds_c", train_subjects=("c_tr",), val_subjects=("c_va",))
    cache, staging = tmp_path / "cache", tmp_path / "staging"
    cfg = _growing_config(
        mirror, cache, staging, validation_datasets=["ds_a", "ds_b"],
    )

    with GrowingProducer(cfg) as prod:
        s1 = prod.poll_once(force=False)
        assert s1["quarantined"] == []
        row = prod.cache.db.execute(
            "SELECT recordings_json, subjects_json, shards_json FROM metadata WHERE generation = -1"
        ).fetchone()
        expected_val = (json.loads(row[0]), json.loads(row[1]), json.loads(row[2]))
        assert set(expected_val[1]) == {"ds_a:a_va", "ds_b:b_va1", "ds_b:b_va2"}
        meta_row = prod.cache.db.execute(
            "SELECT value FROM cache_meta WHERE key = 'validation_panel'"
        ).fetchone()
        assert meta_row is not None
        panel = json.loads(meta_row[0])
        assert set(panel["datasets"]) == {"ds_a", "ds_b"}
        assert sorted(panel["shard_relpaths"]) == sorted(expected_val[2])
        prod.cache.advance_generation(0)

    # Restart: panel is restored from SQLite and blocks additional val descriptors
    # for already-fixed datasets without growing metadata or allocating IDs.
    with GrowingProducer(cfg) as prod2:
        assert set(prod2._val_panel["datasets"]) == {"ds_a", "ds_b"}
        cat = ShardCatalog(cfg["sources"][0], cache)
        batches = cat.poll()["batches"]
        val_desc = next(d for d in batches if d["dataset"] == "ds_b" and d["split"] == "val")
        res = prod2._process_batch("mirror", dict(val_desc, batch_id="ds_b-extra-val"))
        assert res["status"] == "skipped"
        row_after = prod2.cache.db.execute(
            "SELECT recordings_json, subjects_json, shards_json FROM metadata WHERE generation = -1"
        ).fetchone()
        assert (json.loads(row_after[0]), json.loads(row_after[1]), json.loads(row_after[2])) == expected_val

        # View val membership is frozen to metadata[-1].shards_json even if a
        # stray split=1 shard is resident in the store outside the panel.
        ds_c_val = next(d for d in batches if d["dataset"] == "ds_c" and d["split"] == "val")
        stray_row = next(
            r for r in cat.metadata(ds_c_val)["index"] if int(r["split"]) == 1
        )
        stray_rel = f"stray/{stray_row['shard_relpath']}"
        admit_row = dict(
            stray_row, generation=-1, shard_relpath=stray_rel,
            manifest_relpath=f"stray/{stray_row['manifest_relpath']}",
        )
        # Fetch stray shard via catalog to a staging dir, then admit with new relpaths.
        stage = tmp_path / "stray_stage"
        prod2._fetch_file(cat, ds_c_val, stray_row["shard_relpath"], stage, None, None)
        src_payload = stage / stray_row["shard_relpath"]
        src_manifest = prod2._fetch_file(
            cat, ds_c_val, stray_row["manifest_relpath"], stage, None, None
        )
        prod2.cache.admit(admit_row, src_payload, src_manifest)
        assert any(r["shard_relpath"] == stray_rel for r in prod2.cache.resident_rows())

        prod2.cache.advance_generation(1)
        view = prod2.cache.root_dir / "view"
        idx_file = next(view.glob("shard_index.*"))
        view_index = (
            [json.loads(line) for line in idx_file.read_text().splitlines() if line.strip()]
        )
        view_val_rels = {r["shard_relpath"] for r in view_index if int(r["split"]) == 1}
        assert view_val_rels == set(expected_val[2])
        assert stray_rel not in view_val_rels


def test_fixed_validation_panel_cumulative_byte_cap(tmp_path):
    mirror = tmp_path / "mirror"
    _write_dataset(mirror, "ds_a", train_subjects=("a_tr",), val_subjects=("a_va",))
    _write_dataset(mirror, "ds_b", train_subjects=("b_tr",), val_subjects=("b_va1",))
    cat = ShardCatalog({"kind": "modelscope_shards", "mirror_dir": str(mirror)}, tmp_path / "cat_c")
    batches = cat.poll()["batches"]

    def val_bytes(ds):
        desc = next(d for d in batches if d["dataset"] == ds and d["split"] == "val")
        rows = [r for r in cat.metadata(desc)["index"] if int(r["split"]) == 1]
        return sum(int(r["size_bytes"]) + int(r["manifest_size"]) for r in rows)

    ba, bb = val_bytes("ds_a"), val_bytes("ds_b")
    cap = max(ba, bb) + 1000
    assert ba < cap and bb < cap and ba + bb > cap

    cache, staging = tmp_path / "cache", tmp_path / "staging"
    cfg = _growing_config(
        mirror, cache, staging, validation_datasets=["ds_a", "ds_b"],
        validation_max_bytes=cap,
    )
    with GrowingProducer(cfg) as prod:
        s1 = prod.poll_once(force=False)
        assert [(a["dataset"], a["split"]) for a in s1["admitted"] if a["split"] == "val"] == [("ds_a", "val")]
        assert len(s1["quarantined"]) == 1
        assert "exceeds validation_max_bytes" in s1["quarantined"][0]["reason"]
        panel = json.loads(prod.cache.db.execute(
            "SELECT value FROM cache_meta WHERE key = 'validation_panel'"
        ).fetchone()[0])
        assert list(panel["datasets"]) == ["ds_a"]


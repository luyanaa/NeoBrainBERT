from __future__ import annotations

import errno
import hashlib
import io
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
from neobert.eeg.producer import Producer, ProducerError
from neobert.eeg.shard_catalog import (
    CatalogError,
    RedirectSecurityError,
    RetryableCatalogError,
    SafeRedirectHandler,
    ShardCatalog,
    audit_mirror,
    main as catalog_main,
    plan_manifest_last_phases,
    resolve_modelscope_token,
    seal_mirror,
    upload_manifest_last,
)
from neobert.eeg.stream_config import resolve_growing_config, resolve_token_buffer_config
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
    with pytest.raises(RuntimeError, match="simulated power loss"):
        prod.poll_once(force=True)
    assert prod.cache.db.execute(
        "SELECT COUNT(*) FROM metadata WHERE generation >= 0"
    ).fetchone()[0] == 0  # metadata rolled back with ledger row!
    assert prod.cache.db.execute(
        "SELECT COUNT(*) FROM growing_batches WHERE status = 'admitted'"
    ).fetchone()[0] == 0
    assert not prod.cache.db.execute(
        "SELECT 1 FROM growing_batches WHERE status='retry_wait'"
    ).fetchone()
    monkeypatch.setattr(prod.cache, "register_metadata", real_reg)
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
        assert not rs["finished"] and rs["blocked"]
        assert [b["generation"] for b in rs["admitted"] if b["split"] == "train"] == [0, 1]
        for _ in sub_gens:
            if rs["finished"]:
                break
            assert rprod.cache.try_advance() is not None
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


# ---------------------------------------------------------------------------
# ModelScope auth token and safe redirect opener


class _ScriptedResp(io.BytesIO):
    def __init__(self, url: str, code: int, body: bytes = b"", headers=None) -> None:
        super().__init__(body)
        self.url = url
        self.code = int(code)
        self.status = int(code)
        self.msg = f"HTTP {code}"
        self._headers = dict(headers or {})

    def getcode(self) -> int:
        return self.code

    def info(self):
        return self._headers

    def close(self) -> None:
        super().close()


class _ScriptedTransport(urllib.request.BaseHandler):
    handler_order = 100

    def __init__(self, script: dict) -> None:
        self.script = script
        self.seen: list = []

    def _open(self, req):
        hdrs = {k.lower(): v for k, v in req.header_items()}
        self.seen.append((req.full_url, hdrs))
        entry = self.script.get(req.full_url)
        if entry is None:
            raise AssertionError(f"unexpected network request in offline test: {req.full_url}")
        code, body, rheaders = entry
        return _ScriptedResp(req.full_url, code, body, rheaders)

    def http_open(self, req):
        return self._open(req)

    def https_open(self, req):
        return self._open(req)


def _scripted_opener(script: dict, **handler_kwargs):
    opener = urllib.request.OpenerDirector()
    transport = _ScriptedTransport(script)
    opener.add_handler(urllib.request.ProxyHandler({}))
    opener.add_handler(SafeRedirectHandler(**handler_kwargs))
    opener.add_handler(transport)
    opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
    opener.add_handler(urllib.request.HTTPErrorProcessor())
    return opener, transport


def test_modelscope_token_resolution_and_trusted_header_rules(monkeypatch, tmp_path):
    monkeypatch.delenv("MODELSCOPE_API_TOKEN", raising=False)
    monkeypatch.delenv("MS_TOKEN", raising=False)
    monkeypatch.setenv("MS_TOKEN", "env-ms")
    assert resolve_modelscope_token({}) == "env-ms"
    monkeypatch.setenv("MODELSCOPE_API_TOKEN", "env-ms-api")
    assert resolve_modelscope_token({}) == "env-ms-api"
    monkeypatch.setenv("CUSTOM_TOKEN_VAR", "custom-val")
    assert resolve_modelscope_token({"token_env": "CUSTOM_TOKEN_VAR"}) == "custom-val"
    assert resolve_modelscope_token({"auth": {"token": "auth-tok"}}) == "auth-tok"
    assert resolve_modelscope_token({"token": "top-tok", "auth": {"token": "auth-tok"}}) == "top-tok"

    cat = ShardCatalog(
        {
            "kind": "modelscope_shards",
            "repo_id": "luyanaa/Data",
            "token": "secret-token",
        },
        tmp_path / "cache",
    )
    for good_url in (
        "https://modelscope.cn/api/v1/datasets/luyanaa/Data",
        "https://www.modelscope.cn/datasets/luyanaa/Data/resolve/master/a.bin",
    ):
        req = cat._build_request(good_url, {"Range": "bytes=0-10"})
        assert req.get_header("Authorization") == "Bearer secret-token"
        assert req.get_header("User-agent")

    for bad_url in (
        "http://modelscope.cn/datasets/luyanaa/Data/resolve/master/a.bin",  # cleartext
        "https://evilmodelscope.cn/x",
        "https://modelscope.cn.evil.com/x",
        "https://cdn.aliyuncs.com/lfs-object",  # CDN not trusted for token
        "https://untrusted-api.example.com/api",
    ):
        req = cat._build_request(bad_url)
        assert req.get_header("Authorization") is None, bad_url

    with pytest.raises(RedirectSecurityError):
        cat._build_request("file:///etc/passwd")

    # Env token must not be automatically attached to a custom untrusted api_base.
    monkeypatch.setenv("MODELSCOPE_API_TOKEN", "env-secret")
    cat2 = ShardCatalog(
        {
            "kind": "modelscope_shards",
            "repo_id": "org/Data",
            "api_base": "https://untrusted-api.example.com",
        },
        tmp_path / "cache2",
    )
    req2 = cat2._build_request("https://untrusted-api.example.com/api/v1/datasets/org/Data")
    assert req2.get_header("Authorization") is None
    # Unless explicitly trusted via public config:
    cat3 = ShardCatalog(
        {
            "kind": "modelscope_shards",
            "repo_id": "org/Data",
            "api_base": "https://untrusted-api.example.com",
            "trusted_domains": ["untrusted-api.example.com"],
        },
        tmp_path / "cache3",
    )
    req3 = cat3._build_request("https://untrusted-api.example.com/api/v1/datasets/org/Data")
    assert req3.get_header("Authorization") == "Bearer env-secret"


def test_safe_redirect_handler_cross_origin_and_scheme_rules():
    script = {
        "https://modelscope.cn/a": (302, b"", {"Location": "https://modelscope.cn/b"}),
        "https://modelscope.cn/b": (200, b"same-origin-ok", {}),
        "https://modelscope.cn/x": (302, b"", {"Location": "https://cdn.third-party.net/blob"}),
        "https://cdn.third-party.net/blob": (200, b"cdn-bytes", {}),
        "https://modelscope.cn/lookalike": (302, b"", {"Location": "https://modelscope.cn.evil.com/steal"}),
        "https://modelscope.cn.evil.com/steal": (200, b"no", {}),
        "https://modelscope.cn/downgrade": (302, b"", {"Location": "http://modelscope.cn/plain"}),
        "http://modelscope.cn/plain": (200, b"plain", {}),
        "https://modelscope.cn/file": (302, b"", {"Location": "file:///etc/passwd"}),
        "https://modelscope.cn/loop0": (302, b"", {"Location": "https://modelscope.cn/loop1"}),
        "https://modelscope.cn/loop1": (302, b"", {"Location": "https://modelscope.cn/loop2"}),
        "https://modelscope.cn/loop2": (302, b"", {"Location": "https://modelscope.cn/loop3"}),
        "https://modelscope.cn/loop3": (302, b"", {"Location": "https://modelscope.cn/loop4"}),
        "https://modelscope.cn/loop4": (200, b"too-far", {}),
    }
    opener, tr = _scripted_opener(script, max_redirects=3)

    # Same origin: Authorization, User-Agent and Range preserved.
    req = urllib.request.Request(
        "https://modelscope.cn/a",
        headers={"Authorization": "Bearer tok", "User-Agent": "test-agent", "Range": "bytes=1-5"},
    )
    with opener.open(req, timeout=5) as resp:
        assert resp.read() == b"same-origin-ok"
    assert tr.seen[1][0] == "https://modelscope.cn/b"
    assert tr.seen[1][1]["authorization"] == "Bearer tok"
    assert tr.seen[1][1]["user-agent"] == "test-agent"
    assert tr.seen[1][1]["range"] == "bytes=1-5"

    # Cross-origin CDN: Authorization/Cookie stripped, normal headers kept.
    tr.seen.clear()
    req = urllib.request.Request(
        "https://modelscope.cn/x",
        headers={
            "Authorization": "Bearer tok",
            "Cookie": "session=secret",
            "User-Agent": "test-agent",
            "Range": "bytes=10-",
        },
    )
    with opener.open(req, timeout=5) as resp:
        assert resp.read() == b"cdn-bytes"
    assert tr.seen[1][0] == "https://cdn.third-party.net/blob"
    assert "authorization" not in tr.seen[1][1]
    assert "cookie" not in tr.seen[1][1]
    assert tr.seen[1][1]["user-agent"] == "test-agent"
    assert tr.seen[1][1]["range"] == "bytes=10-"

    # Lookalike domain is cross-origin: token stripped.
    tr.seen.clear()
    req = urllib.request.Request("https://modelscope.cn/lookalike", headers={"Authorization": "Bearer tok"})
    opener.open(req, timeout=5).close()
    assert "authorization" not in tr.seen[1][1]

    # HTTPS -> HTTP downgrade refused before any http request is made.
    tr.seen.clear()
    req = urllib.request.Request("https://modelscope.cn/downgrade", headers={"Authorization": "Bearer tok"})
    with pytest.raises(RedirectSecurityError):
        opener.open(req, timeout=5)
    assert len(tr.seen) == 1

    # file:// scheme refused.
    tr.seen.clear()
    with pytest.raises(RedirectSecurityError):
        opener.open(urllib.request.Request("https://modelscope.cn/file"), timeout=5)
    assert len(tr.seen) == 1

    # Hop limit: max_redirects=3 follows at most 3 hops (4 requests) then fails.
    tr.seen.clear()
    with pytest.raises(RedirectSecurityError):
        opener.open(urllib.request.Request("https://modelscope.cn/loop0"), timeout=5)
    assert [u for u, _ in tr.seen] == [
        "https://modelscope.cn/loop0",
        "https://modelscope.cn/loop1",
        "https://modelscope.cn/loop2",
        "https://modelscope.cn/loop3",
    ]

    # Explicit opt-in insecure redirect still never forwards credentials.
    opener2, tr2 = _scripted_opener(script, max_redirects=3, allow_insecure_redirect=True)
    req2 = urllib.request.Request("https://modelscope.cn/downgrade", headers={"Authorization": "Bearer tok"})
    with opener2.open(req2, timeout=5) as resp:
        assert resp.read() == b"plain"
    assert tr2.seen[1][0] == "http://modelscope.cn/plain"
    assert "authorization" not in tr2.seen[1][1]


def test_catalog_fetch_and_json_use_auth_and_non_retryable_security_errors(monkeypatch, tmp_path):
    data = b"shard-payload-bytes"
    sha = hashlib.sha256(data).hexdigest()
    url = "https://modelscope.cn/datasets/luyanaa/Data/resolve/master/corpus/ds/shards/a.bin"
    script = {
        url: (302, b"", {"Location": "https://cdn.external-cdn.example.net/lfs-123"}),
        "https://cdn.external-cdn.example.net/lfs-123": (200, data, {}),
    }
    cat = ShardCatalog(
        {
            "kind": "modelscope_shards",
            "repo_id": "luyanaa/Data",
            "token": "bearer-xyz",
            "download": {"retries": 5, "backoff_base_seconds": 0.001, "max_redirects": 5},
        },
        tmp_path / "cache",
    )
    opener, tr = _scripted_opener(script, max_redirects=5)
    monkeypatch.setattr(cat, "_opener", opener)
    desc = {"dataset": "ds", "revision": "master"}
    dest = tmp_path / "dest" / "shards" / "a.bin"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out = cat._fetch_remote(desc, "shards/a.bin", dest, len(data), sha)
    assert out.read_bytes() == data
    assert tr.seen[0][1]["authorization"] == "Bearer bearer-xyz"
    assert "authorization" not in tr.seen[1][1]

    # Downgrade redirect must raise RedirectSecurityError without inner retries.
    bad_script = {
        url: (302, b"", {"Location": "http://modelscope.cn/plain.bin"}),
        "http://modelscope.cn/plain.bin": (200, data, {}),
    }
    opener2, tr2 = _scripted_opener(bad_script, max_redirects=5)
    cat2 = ShardCatalog(
        {
            "kind": "modelscope_shards",
            "repo_id": "luyanaa/Data",
            "token": "bearer-xyz",
            "download": {"retries": 5, "backoff_base_seconds": 0.001},
        },
        tmp_path / "cache2",
    )
    monkeypatch.setattr(cat2, "_opener", opener2)
    with pytest.raises(RedirectSecurityError):
        cat2._fetch_remote(desc, "shards/a.bin", tmp_path / "d2" / "a.bin", len(data), sha)
    assert len(tr2.seen) == 1


_FAKE_REVISION = "0123456789abcdef0123456789abcdef01234567"


def _make_fake_remote_urllib(monkeypatch, rel_to_bytes: dict, sizes: dict | None = None, auth_log: list | None = None):
    sizes = sizes or {k: len(v) for k, v in rel_to_bytes.items()}
    dataset_id = "42"
    revision = _FAKE_REVISION

    def fake_urlopen(req, timeout=None):
        u = req.full_url if hasattr(req, "full_url") else str(req)
        if auth_log is not None:
            auth_log.append((u, req.get_header("Authorization")))
        parsed = urllib.parse.urlparse(u)
        if parsed.path == "/api/v1/datasets/luyanaa/Data":
            return _ScriptedResp(u, 200, json.dumps({
                "Code": 200,
                "Data": {"Id": dataset_id, "Revision": revision, "Sha256": revision, "LatestCommitter": {"Id": revision}},
            }).encode(), {"Content-Type": "application/json"})
        if parsed.path == f"/api/v1/datasets/{dataset_id}/repo/tree":
            q = urllib.parse.parse_qs(parsed.query)
            root_filter = q.get("Root", ["corpus"])[0]
            entries = []
            for k, sz in sorted(sizes.items()):
                if root_filter and not (k == root_filter or k.startswith(root_filter.rstrip("/") + "/")):
                    continue
                entries.append({"Path": k, "Type": "blob", "Size": sz, "Revision": _FAKE_REVISION})
            body = json.dumps({
                "Code": 200,
                "Data": {"Files": entries, "Total": len(entries), "LatestCommitter": {"Id": revision}},
            }).encode()
            return _ScriptedResp(u, 200, body, {"Content-Type": "application/json"})
        marker = f"/datasets/luyanaa/Data/resolve/{revision}/"
        if marker in parsed.path:
            rel = urllib.parse.unquote(parsed.path.split(marker, 1)[1])
            if rel not in rel_to_bytes:
                raise urllib.error.HTTPError(u, 404, "not found", {}, None)
            raw = rel_to_bytes[rel]
            hdrs = req.headers if hasattr(req, "headers") else {}
            rng = hdrs.get("Range") or hdrs.get("range")
            if rng:
                start = int(str(rng).split("=", 1)[1].split("-", 1)[0])
                return _ScriptedResp(u, 206, raw[start:], {})
            return _ScriptedResp(u, 200, raw, {})
        raise AssertionError(f"unexpected url {u}")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)


def test_shard_catalog_end_to_end_token_headers(monkeypatch, tmp_path):
    mirror = tmp_path / "mirror"
    root = _write_dataset(mirror, "ds_auth")
    meta = json.loads((root / "build_meta.json").read_text(encoding="utf-8"))
    index_rows = [
        json.loads(line)
        for line in (root / meta["shard_index_file"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rel_to_bytes = {
        p.relative_to(mirror).as_posix(): p.read_bytes()
        for p in root.rglob("*") if p.is_file()
    }

    auth_log: list = []
    _make_fake_remote_urllib(monkeypatch, rel_to_bytes, auth_log=auth_log)
    cat = ShardCatalog(
        {"kind": "modelscope_shards", "repo_id": "luyanaa/Data", "token": "tok-e2e"},
        tmp_path / "cat_cache",
    )
    result = cat.poll()
    assert result["batches"]
    assert auth_log and all(a == "Bearer tok-e2e" for _u, a in auth_log)
    desc = next(b for b in result["batches"] if b["split"] == "train")
    meta_payload = cat.metadata(desc)
    assert meta_payload["index"]
    auth_log.clear()
    fetched = cat.fetch(
        desc, index_rows[0]["shard_relpath"], tmp_path / "fetched.bin",
        index_rows[0]["size_bytes"], index_rows[0]["payload_sha256"],
    )
    assert fetched.is_file()
    assert auth_log and all(a == "Bearer tok-e2e" for _u, a in auth_log)


# ---------------------------------------------------------------------------
# Manifest-last protocol


class _FakeUploadApi:
    """Offline ModelScope stand-in committing each upload_folder atomically."""

    def __init__(self, drop_file_for_verify: str | None = None, stop_after_phase: str | None = None):
        self.remote: dict[str, int] = {}
        self.calls: list[dict] = []
        self.before_manifest_remote: dict[str, int] | None = None
        self.drop_file_for_verify = drop_file_for_verify
        self.stop_after_phase = stop_after_phase

    def upload_folder(self, **kwargs):
        import fnmatch as _fnmatch

        folder = Path(kwargs["folder_path"])
        prefix = (kwargs.get("path_in_repo") or "").strip("/")
        allow = kwargs.get("allow_patterns")
        ignore = kwargs.get("ignore_patterns") or []
        chosen: list[str] = []
        for p in sorted(folder.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(folder).as_posix()
            if any(part.startswith(".") for part in Path(rel).parts):
                continue
            if allow is not None and not any(_fnmatch.fnmatch(rel, a) for a in allow):
                continue
            if any(_fnmatch.fnmatch(rel, ig) for ig in ignore):
                continue
            chosen.append(rel)
        if "manifest" in kwargs.get("commit_message", "") and self.before_manifest_remote is None:
            self.before_manifest_remote = dict(self.remote)
        phase_name = kwargs.get("commit_message", "").rsplit("[", 1)[-1].rstrip("]")
        for rel in chosen:
            key = f"{prefix}/{rel}" if prefix else rel
            if rel == self.drop_file_for_verify and phase_name != "manifest":
                continue  # simulate silently missing upload for verification test
            self.remote[key] = (folder / rel).stat().st_size
        self.calls.append({"phase": phase_name, "files": sorted(chosen)})
        if self.stop_after_phase == phase_name:
            raise RuntimeError(f"simulated pause after {phase_name}")
        return {"phase": phase_name}

    def get_dataset_files(self, repo_id, **kwargs):
        root_path = str(kwargs.get("root_path") or "").strip("/")
        prefix = (root_path + "/") if root_path else ""
        out = []
        for k, sz in self.remote.items():
            if not prefix or k.startswith(prefix):
                out.append({"Path": k, "Type": "blob", "Size": sz})
        return out


def _serve_remote_from_local(monkeypatch, api: _FakeUploadApi, local_dataset_root: Path, revision="rev-ml-1"):
    mirror_root = local_dataset_root.parent.parent
    rel_to_bytes = {}
    for key in api.remote:
        # Path in repo is corpus/<ds>/...; map to local mirror file.
        fp = mirror_root / key
        if fp.is_file():
            rel_to_bytes[key] = fp.read_bytes()
    _make_fake_remote_urllib(monkeypatch, rel_to_bytes, sizes=dict(api.remote))


def test_manifest_last_plan_upload_and_remote_phase_visibility(monkeypatch, tmp_path):
    root = _write_dataset(
        tmp_path / "src_mirror", "ds_ml",
        train_subjects=("t0", "t1"), val_subjects=("v0",),
    )
    (root / "ingest_report.json").write_text(
        json.dumps({"status": "ok", "errors": []}), encoding="utf-8"
    )
    phases = plan_manifest_last_phases(root)
    assert [p["phase"] for p in phases] == ["payload", "metadata", "manifest"]
    assert phases[2]["files"] == ["build_meta.json"]
    assert "build_meta.json" not in phases[0]["files"]
    assert "ingest_report.json" not in phases[0]["files"]
    assert set(phases[1]["files"]) >= {
        "shard_index.jsonl", "recordings.jsonl", "splits.json", "ingest_report.json"
    }
    all_local = {
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
    }
    assert set().union(*(set(p["files"]) for p in phases)) == all_local
    assert set(phases[0]["files"]) & set(phases[1]["files"]) == set()
    assert any(f.endswith(".bin") for f in phases[0]["files"])

    # Pause after payload phase: remote has shards but no build_meta.json.
    api1 = _FakeUploadApi(stop_after_phase="payload")
    with pytest.raises(RuntimeError, match="simulated pause after payload"):
        upload_manifest_last(api1, root, "corpus/ds_ml", repo_id="luyanaa/Data")
    assert all(k != "corpus/ds_ml/build_meta.json" for k in api1.remote)
    _serve_remote_from_local(monkeypatch, api1, root)
    cat = ShardCatalog({"kind": "modelscope_shards", "repo_id": "luyanaa/Data"}, tmp_path / "c1")
    r1 = cat.poll()
    assert r1["batches"] == []
    assert r1["pending"] and all(p["status"] == "pending" and p["retryable"] for p in r1["pending"])

    # Pause after metadata phase: still no build_meta.json -> still pending.
    api2 = _FakeUploadApi(stop_after_phase="metadata")
    with pytest.raises(RuntimeError, match="simulated pause after metadata"):
        upload_manifest_last(api2, root, "corpus/ds_ml", repo_id="luyanaa/Data")
    assert "corpus/ds_ml/shard_index.jsonl" in api2.remote
    assert "corpus/ds_ml/build_meta.json" not in api2.remote
    _serve_remote_from_local(monkeypatch, api2, root)
    cat2 = ShardCatalog({"kind": "modelscope_shards", "repo_id": "luyanaa/Data"}, tmp_path / "c2")
    r2 = cat2.poll()
    assert r2["batches"] == []
    assert r2["pending"] and all(p["status"] == "pending" for p in r2["pending"])

    # Full manifest-last upload: build_meta.json lands strictly after verified phases.
    api3 = _FakeUploadApi()
    summary = upload_manifest_last(api3, root, "corpus/ds_ml", repo_id="luyanaa/Data")
    assert summary["manifest_committed"] and summary["protocol"] == "manifest-last"
    assert [p["phase"] for p in summary["phases"]] == ["payload", "metadata", "manifest"]
    assert api3.calls[-1]["files"] == ["build_meta.json"]
    assert api3.before_manifest_remote is not None
    assert "corpus/ds_ml/build_meta.json" not in api3.before_manifest_remote

    # Pre-manifest remote snapshot must contain all non-manifest files already.
    prefix = "corpus/ds_ml/"
    expected_pre = {prefix + f for p in phases[:2] for f in p["files"]}
    assert expected_pre <= set(api3.before_manifest_remote.keys())
    for rel in expected_pre:
        assert api3.before_manifest_remote[rel] == (root / rel[len(prefix):]).stat().st_size

    _serve_remote_from_local(monkeypatch, api3, root)
    cat3 = ShardCatalog({"kind": "modelscope_shards", "repo_id": "luyanaa/Data"}, tmp_path / "c3")
    r3 = cat3.poll()
    assert r3["batches"] and not r3["pending"]


def test_manifest_last_abort_and_pending_classification(monkeypatch, tmp_path):
    # Partial ingest_report refuses before any upload.
    partial_root = _write_dataset(tmp_path / "p_mirror", "ds_partial")
    (partial_root / "ingest_report.json").write_text(
        json.dumps({"status": "partial", "errors": ["boom"]}), encoding="utf-8"
    )
    api_p = _FakeUploadApi()
    with pytest.raises(CatalogError, match="ingest_report"):
        upload_manifest_last(api_p, partial_root, "corpus/ds_partial", repo_id="luyanaa/Data")
    assert api_p.calls == []

    # Verification failure before manifest must abort without publishing build_meta.json.
    ok_root = _write_dataset(tmp_path / "ok_mirror", "ds_verify")
    api_fail = _FakeUploadApi(drop_file_for_verify="build_meta.json")
    # Drop a shard payload from simulated remote listing by dropping everything matching phase 1? Use a real shard rel:
    meta = json.loads((ok_root / "build_meta.json").read_text(encoding="utf-8"))
    idx0 = json.loads((ok_root / meta["shard_index_file"]).read_text(encoding="utf-8").splitlines()[0])
    api_fail = _FakeUploadApi(drop_file_for_verify=idx0["shard_relpath"])
    with pytest.raises(CatalogError, match="manifest-last abort"):
        upload_manifest_last(api_fail, ok_root, "corpus/ds_verify", repo_id="luyanaa/Data")
    assert all(c["phase"] != "manifest" for c in api_fail.calls)
    assert "corpus/ds_verify/build_meta.json" not in api_fail.remote

    # Legacy uploader that published build_meta.json early with missing shard file -> pending (retryable), never admitted.
    api_legacy = _FakeUploadApi()
    upload_manifest_last(api_legacy, ok_root, "corpus/ds_verify", repo_id="luyanaa/Data")
    del api_legacy.remote[f"corpus/ds_verify/{idx0['shard_relpath']}"]
    _serve_remote_from_local(monkeypatch, api_legacy, ok_root, revision="rev-legacy")
    cat = ShardCatalog({"kind": "modelscope_shards", "repo_id": "luyanaa/Data"}, tmp_path / "c_leg")
    res = cat.poll()
    assert res["batches"] == []
    assert any(p["status"] == "pending" and p["retryable"] for p in res["pending"])

    # Local mirror directory with files but no build_meta.json yet -> pending, not silently invisible.
    mirror = tmp_path / "local_mirror"
    in_progress = mirror / "corpus" / "ds_local_up"
    (in_progress / "shards").mkdir(parents=True)
    (in_progress / "shards" / "shard_00000.bin").write_bytes(b"partial")
    (in_progress / "manifests").mkdir()
    (in_progress / "manifests" / "manifest_00000.jsonl").write_text("{}\n", encoding="utf-8")
    lcat = ShardCatalog({"kind": "modelscope_shards", "mirror_dir": str(mirror)}, tmp_path / "lcache")
    lr = lcat.poll()
    assert lr["batches"] == []
    assert len(lr["pending"]) == 1 and lr["pending"][0]["status"] == "pending"


# ---------------------------------------------------------------------------
# download.workers concurrent download pipeline


def test_download_workers_concurrent_pipeline_matches_serial(tmp_path, monkeypatch):
    mirror = tmp_path / "mirror"
    _write_dataset(
        mirror, "ds_conc",
        train_subjects=("s0", "s1", "s2", "s3"), val_subjects=("v0",),
        max_shard_bytes=64,  # many small shards -> many concurrent transfers
    )
    real_fetch = ShardCatalog.fetch
    lock = threading.Lock()
    active = {"cur": 0, "max": 0, "bin_calls": 0}

    def tracked_fetch(self, desc, relpath, dest, size=None, sha256=None):
        is_bin = str(relpath).endswith(".bin")
        if is_bin:
            with lock:
                active["cur"] += 1
                active["max"] = max(active["max"], active["cur"])
                active["bin_calls"] += 1
            time.sleep(0.025)
        try:
            return real_fetch(self, desc, relpath, dest, size, sha256)
        finally:
            if is_bin:
                with lock:
                    active["cur"] -= 1

    monkeypatch.setattr(ShardCatalog, "fetch", tracked_fetch)

    snapshots = {}
    for workers in (1, 4):
        active.update(cur=0, max=0, bin_calls=0)
        cfg = _growing_config(
            mirror, tmp_path / f"cache_{workers}", tmp_path / f"staging_{workers}",
            validation_datasets=["ds_conc"],
        )
        cfg["sources"][0]["download"]["workers"] = workers
        with GrowingProducer(cfg) as prod:
            st = prod.poll_once(force=True)
            assert st["quarantined"] == [], st
            assert len(st["admitted"]) >= 2  # val + train
            rows = prod.cache.db.execute(
                "SELECT generation, split, shard_relpath, manifest_sha256, size_bytes "
                "FROM shards ORDER BY rowid"
            ).fetchall()
            meta = prod.cache.db.execute(
                "SELECT generation, shards_json, config_json FROM metadata ORDER BY generation"
            ).fetchall()
            snapshots[workers] = (rows, meta, active["max"], active["bin_calls"])

    assert snapshots[1][2] == 1
    assert 1 < snapshots[4][2] <= 4
    assert snapshots[4][3] == snapshots[1][3]  # all shards fetched once
    assert snapshots[4][0] == snapshots[1][0]  # identical shard admission order & hashes
    assert snapshots[4][1] == snapshots[1][1]  # identical metadata membership

    bad_cfg = _growing_config(mirror, tmp_path / "bad_c", tmp_path / "bad_s")
    bad_cfg["sources"][0]["download"]["workers"] = 0
    with pytest.raises(ValueError, match="download.workers"):
        GrowingProducer(bad_cfg)


def test_download_workers_transient_failure_keeps_staging_and_recovers(tmp_path, monkeypatch):
    mirror = tmp_path / "mirror"
    root = _write_dataset(
        mirror, "ds_flaky", train_subjects=("s0", "s1", "s2"), val_subjects=(),
        max_shard_bytes=64,
    )
    meta = json.loads((root / "build_meta.json").read_text(encoding="utf-8"))
    first_rel = json.loads(
        (root / meta["shard_index_file"]).read_text(encoding="utf-8").splitlines()[0]
    )["shard_relpath"]

    real_fetch = ShardCatalog.fetch
    failing = {"enabled": True}
    lock = threading.Lock()
    parallel_hits = {"active": 0, "max": 0}

    def flaky_fetch(self, desc, relpath, dest, size=None, sha256=None):
        if str(relpath).endswith(".bin"):
            with lock:
                parallel_hits["active"] += 1
                parallel_hits["max"] = max(parallel_hits["max"], parallel_hits["active"])
            try:
                time.sleep(0.015)
                if failing["enabled"] and relpath == first_rel:
                    raise ConnectionResetError("simulated connection reset by peer")
                return real_fetch(self, desc, relpath, dest, size, sha256)
            finally:
                with lock:
                    parallel_hits["active"] -= 1
        return real_fetch(self, desc, relpath, dest, size, sha256)

    monkeypatch.setattr(ShardCatalog, "fetch", flaky_fetch)
    staging = tmp_path / "staging"
    cfg = _growing_config(mirror, tmp_path / "cache", staging, retry_initial_seconds=0.01, retry_max_seconds=0.01)
    cfg["sources"][0]["download"]["workers"] = 3
    with GrowingProducer(cfg) as prod:
        s1 = prod.poll_once(force=True)
        assert s1["quarantined"] == []
        assert not s1["admitted"]
        statuses = [r[0] for r in prod.cache.db.execute("SELECT status FROM growing_batches").fetchall()]
        assert "retry_wait" in statuses
        # Staging is retained on retry_wait so already downloaded shards resume.
        staged_bins = list(staging.rglob("*.bin"))
        assert staged_bins and len(staged_bins) < 6  # others succeeded, failed one not committed

        failing["enabled"] = False
        time.sleep(0.05)  # allow retry_wait next_retry_at backoff to elapse
        s2 = prod.poll_once(force=True)
        assert s2["quarantined"] == []
        assert len(s2["admitted"]) == 1
        assert s2["admitted"][0]["split"] == "train"


# ---------------------------------------------------------------------------
# Token watermark prefetch and default config merge


@pytest.mark.parametrize("low_t", [0, 500])
def test_token_watermark_hysteresis_respects_caps_and_exempts_val(tmp_path, low_t):
    mirror = tmp_path / "mirror"
    _write_dataset(
        mirror, "ds_wm", train_subjects=("s0", "s1", "s2", "s3", "s4", "s5"),
        val_subjects=("v0",), max_shard_bytes=64,
    )
    # 12 train windows / 4 windows per generation -> 4 logical train generations.
    # Explicit tokens_per_window=190 -> each train generation is exactly 760 tokens.
    high_t = 700
    cfg = _growing_config(
        mirror, tmp_path / "cache", tmp_path / "staging",
        generation_target_windows=4,
        validation_datasets=["ds_wm"],
    )
    cfg["stream"]["max_prefetch_ahead"] = 10
    cfg["stream"]["buffer"] = {
        "unit": "valid_tokens",
        "low_watermark_tokens": low_t,
        "high_watermark_tokens": high_t,
        "tokens_per_window": 190,
        "reference_tokens_per_second": 1000,
    }
    with GrowingProducer(cfg) as prod:
        s1 = prod.poll_once(force=False)
        assert s1["quarantined"] == []
        assert s1["buffer_paused"] is True
        # Validation admitted, only generation 0 (760 >= 700 high watermark) admitted.
        train_gens = [
            r[0] for r in prod.cache.db.execute(
                "SELECT generation FROM metadata WHERE generation >= 0"
            ).fetchall()
        ]
        assert train_gens == [0]
        val_cfg = json.loads(prod.cache.db.execute(
            "SELECT config_json FROM metadata WHERE generation = -1"
        ).fetchone()[0])
        assert val_cfg
        assert prod._metrics["ready_buffer_tokens"] == 760
        assert prod._metrics["buffer_paused_high_watermark"] == 1
        assert prod._metrics["buffer_remaining_seconds"] == pytest.approx(760 / 1000.0)

        # Hysteresis: ready=760 >= low=500 so producer stays paused.
        s2 = prod.poll_once(force=False)
        assert s2["buffer_paused"] is True and s2["admitted"] == []
        assert prod.cache.db.execute(
            "SELECT COUNT(*) FROM metadata WHERE generation >= 0"
        ).fetchone()[0] == 1

        # Even at low=0 the fully drained buffer must resume.
        prod.cache.advance_generation(0)
        s3 = prod.poll_once(force=False)
        assert s3["quarantined"] == []
        train_gens2 = [
            r[0] for r in prod.cache.db.execute(
                "SELECT generation FROM metadata WHERE generation >= 0 ORDER BY generation"
            ).fetchall()
        ]
        assert train_gens2 == [0, 1]  # resumed, admitted gen 1, then paused again at high watermark

        # Token watermark never overrides max_prefetch_ahead.
        prod.max_prefetch_ahead = 0
        prod.cache.advance_generation(1)  # gen 1 is now current -> gen 2 - current = 1 > 0
        s4 = prod.poll_once(force=False)
        assert s4["quarantined"] == []
        assert prod.cache.db.execute(
            "SELECT COUNT(*) FROM metadata WHERE generation >= 2"
        ).fetchone()[0] == 0

    # max_prefetch_ahead applies even with token watermark disabled.
    assert resolve_token_buffer_config({})["enabled"] is False


def test_token_watermark_low_priority_ledger_and_replay(tmp_path):
    mirror = tmp_path / "mirror"
    # ds_big sorts before ds_small alphabetically under default catalog order.
    _write_dataset(
        mirror, "ds_big", train_subjects=("b0", "b1", "b2", "b3"),
        val_subjects=("vb",), max_shard_bytes=64,
    )
    _write_dataset(
        mirror, "ds_small", train_subjects=("t0",), val_subjects=("vs",),
        max_shard_bytes=64,
    )

    def run_order(cache_dir: Path, staging_dir: Path, replay_dir: Path | None = None):
        growing = dict(
            generation_target_windows=4,
            split_large_batches=True,
            sub_batch_max_shards=8,
        )
        cfg = _growing_config(mirror, cache_dir, staging_dir, **growing)
        cfg["stream"]["max_prefetch_ahead"] = 20
        cfg["stream"]["buffer"] = {
            "unit": "valid_tokens",
            "low_watermark_tokens": 10_000_000,
            "high_watermark_tokens": 50_000_000,
            "tokens_per_window": 190,
        }
        if replay_dir is not None:
            cfg["stream"]["growing"]["replay_dir"] = str(replay_dir)
            cfg["stream"]["growing"]["replay"] = True
        with GrowingProducer(cfg) as prod:
            prod.poll_once(force=True)
            return [
                json.loads(r[0])["dataset"]
                for r in prod.cache.db.execute(
                    "SELECT config_json FROM metadata WHERE generation >= 0 ORDER BY generation"
                ).fetchall()
            ]

    live_order = run_order(tmp_path / "c_live", tmp_path / "s_live")
    assert live_order and live_order[0] == "ds_small"  # smaller fast-to-complete batch promoted first

    ledger_path = tmp_path / "c_live" / "catalog_ledger.jsonl"
    events = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prio = [e for e in events if e.get("event") == "prefetch_priority"]
    assert prio and prio[0]["reason"] == "token_low_watermark"
    assert prio[0]["low_watermark_tokens"] == 10_000_000
    plans = [e for e in events if e.get("event") == "batch_plan" and e.get("split") == "train"]
    assert [p["generation"] for p in plans] == list(range(len(plans)))
    assert all("token_buffer" in p for p in plans)

    # Replay ledger on a fresh cache reproduces the exact admitted dataset sequence.
    replay_dir = tmp_path / "replay"
    replay_dir.mkdir()
    (replay_dir / "catalog_ledger.jsonl").write_bytes(ledger_path.read_bytes())
    replay_order = run_order(tmp_path / "c_replay", tmp_path / "s_replay", replay_dir=replay_dir)
    assert replay_order == live_order


def test_default_modelscope_yaml_merges_verified_config_and_public_options(tmp_path):
    import yaml

    cfg_path = Path(__file__).resolve().parents[1] / "conf" / "eeg_stream_modelscope.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    stream = cfg["stream"]
    assert stream["starvation"] == {
        "policy": "bounded_replay", "max_replay_cycles": 1,
        "after_limit": "wait", "poll_seconds": 30,
    }
    assert stream["recovery"] == {"pin_checkpoint_generation": True, "exact_resume": True}
    src_dl = cfg["sources"][0]["download"]
    assert src_dl["workers"] == 4
    buf = resolve_token_buffer_config(stream)
    assert buf["enabled"] is True and 0 < buf["low_watermark_tokens"] < buf["high_watermark_tokens"]
    # gating validation via StreamConsumer/Producer config parsing is exercised
    # by GrowingProducer construction on this default YAML (with cache dirs patched).
    with GrowingProducer({
        **cfg,
        "stream": {
            **stream,
            "cache_dir": str(tmp_path / "cache"),
            "staging_dir": str(tmp_path / "staging"),
        },
    }) as prod:
        assert prod.token_buffer_cfg["enabled"] is True
        assert prod.max_prefetch_ahead == stream["max_prefetch_ahead"]
        assert list(prod._source_download_workers.values()) == [4]


def test_token_watermark_channel_weighting_and_consumer_rate_feedback(tmp_path):
    mirror = tmp_path / "mirror"
    _write_dataset(mirror, "ds_rate", train_subjects=("s0", "s1"), val_subjects=(), max_shard_bytes=64)
    cache_dir = tmp_path / "cache"
    cfg = _growing_config(mirror, cache_dir, tmp_path / "staging")
    # Configure patch geometry (patch=256 samples -> 5 time tokens per channel on 1280 samples)
    # and reference rate; no tokens_per_window override so channel count matters.
    cfg["data"] = {"patch_samples": 256, "patch_stride": 256}
    cfg["stream"]["buffer"] = {
        "unit": "valid_tokens",
        "low_watermark_tokens": 1000,
        "high_watermark_tokens": 100000,
        "reference_tokens_per_second": 20000,
    }
    with GrowingProducer(cfg) as prod:
        assert prod._time_tokens_per_window() == 5
        w19 = prod._batch_rows_valid_tokens({"m": [{"valid_mask_hex": "ffff07"}]})
        w128 = prod._batch_rows_valid_tokens({"m": [{"valid_mask_hex": "ff" * 16}]})
        assert (w128, w19) == (640, 95)  # 128-channel windows cost proportionally more tokens

        # Publish consumer_status.json with an explicit consumption rate.
        (cache_dir / "consumer_status.json").write_text(json.dumps({
            "schema_version": 1, "updated_at": time.time(), "generation": 0,
            "global_step": 10, "valid_tokens_consumed": 50000,
            "global_valid_tokens_per_sec": 45000.0, "state": "training",
        }), encoding="utf-8")
        _block, snap = prod._token_watermark_decision(is_val=True)
        assert prod._metrics["consumed_valid_tokens_per_second"] == 45000.0

        st = prod.poll_once(force=True)
        assert st["quarantined"] == [] and st["admitted"]
        # Ready unpublished tokens come from metadata.config_json["valid_tokens"].
        assert prod._metrics["ready_buffer_tokens"] > 0
        assert prod._metrics["admitted_valid_tokens"] > 0



@pytest.mark.parametrize("failure_generation", [-1, 0])
def test_sql_commit_survives_torn_ledger_and_recovers_train_and_validation(tmp_path, monkeypatch, failure_generation):
    mirror, cache = tmp_path / "mirror", tmp_path / "cache"
    _write_dataset(mirror, "nmt")
    cfg = _growing_config(mirror, cache, tmp_path / "stage", validation_datasets=["nmt"])
    ledger = cache / "catalog_ledger.jsonl"
    with GrowingProducer(cfg) as prod:
        original_append = prod._append_ledger
        def disk_full(plan):
            if plan["generation"] != failure_generation:
                return original_append(plan)
            assert prod._db_status(plan["batch_key"]) == "admitted"
            assert prod._state["next_generation"] == plan["generation"] + 1
            ledger.write_text('{"event":')
            raise OSError(errno.ENOSPC, "full")

        monkeypatch.setattr(prod, "_append_ledger", disk_full)
        status = prod.poll_once()
        assert status["ledger_export_pending"]
        db = prod.cache.db
        assert db.execute("SELECT generation,status FROM growing_batches ORDER BY generation").fetchall() == [
            (-1, "admitted"), (0, "admitted"),
        ]
        assert prod._state["next_generation"] == 1
        assert prod.cache.try_advance() is not None
        monkeypatch.setattr(prod.cache, "register_metadata", lambda *a, **kw: pytest.fail("re-admission"))
        assert prod.poll_once()["admitted"] == []
        plans = [json.loads(line) for line in ledger.read_text().splitlines()]
        assert [p["generation"] for p in plans] == [-1, 0]
        plan = plans[-1]
        with pytest.raises(InfraError, match="overwrite admitted"):
            prod._record_batch(plan["batch_key"], "mirror", plan["batch"], "nmt", plan["batch_id"],
                               "retry_wait", "late error", "train", None)
        with db:
            db.execute("DELETE FROM growing_batches WHERE split='val'")
        ledger.unlink()
    with GrowingProducer(cfg) as restarted:
        assert restarted.poll_once()["admitted"] == []
        recovered = [json.loads(line) for line in ledger.read_text().splitlines()]
        assert [(p["generation"], p["status"]) for p in recovered] == [
            (-1, "admitted"), (0, "admitted"),
        ]
        assert restarted.cache.current_generation == 0


def test_campaign_validation_waits_freezes_and_rejects_changed_hash(tmp_path):
    from neobert.eeg.streaming import StreamConsumer, StreamStateError
    from .test_eeg_growing_consumer import _data_cfg

    mirror, cache = tmp_path / "mirror", tmp_path / "cache"
    cfg = _growing_config(mirror, cache, tmp_path / "stage", validation_datasets=["ds_a", "ds_b"])
    _write_dataset(mirror, "ds_a")
    with GrowingProducer(cfg) as prod:
        assert not prod.poll_once()["validation_fixed"]
        assert prod.cache.try_advance() is None
        with pytest.raises(ValueError, match="validation"):
            prod.cache.advance_generation(0)
        _write_dataset(mirror, "ds_b", train_subjects=("t2",), val_subjects=("v2",))
        assert prod.poll_once()["validation_fixed"]
        sc = StreamConsumer(prod.cache, _data_cfg(cache), tmp_path / "events",
                            growing=cfg["stream"]["growing"])
        sc.open()
        state = sc.state_dict()
        panel = json.loads(prod.cache.db.execute(
            "SELECT value FROM cache_meta WHERE key='validation_panel'"
        ).fetchone()[0])
        assert panel["dataset_ids"] == ["ds_a", "ds_b"]
        assert set(panel["subjects"]) == {"ds_a:p_va", "ds_b:v2"}
        assert len(set(panel["window_ids"])) == 4
        assert set(panel["shard_hashes"]) == set(panel["shard_relpaths"])
        assert state["validation_panel_sha256"] == panel["validation_panel_sha256"]
        with pytest.raises(StreamStateError, match="validation panel"):
            sc.load_state_dict(dict(state, validation_panel_sha256="0" * 64))
        panel["subjects"].pop()
        with prod.cache.db:
            prod.cache.db.execute("UPDATE cache_meta SET value=? WHERE key='validation_panel'",
                                  (json.dumps(panel),))
        with pytest.raises(InfraError, match="validation panel"):
            sc.load_state_dict(state)


@pytest.mark.parametrize("failure", ["transient", "quarantine"])
def test_replay_does_not_pass_failed_predecessor(tmp_path, monkeypatch, failure):
    mirror = tmp_path / "mirror"
    for ds in ("ds_a", "ds_b", "ds_c"):
        _write_dataset(mirror, ds, val_subjects=())
    original = tmp_path / "live"
    with GrowingProducer(_growing_config(mirror, original, tmp_path / "stage")) as live:
        assert len(live.poll_once()["admitted"]) == 3
    cfg = _growing_config(mirror, tmp_path / "replay", tmp_path / "stage2", replay_dir=str(original))
    with GrowingProducer(cfg) as replay:
        catalog = replay._catalog_for("mirror")
        metadata = catalog.metadata
        def fail_second(batch):
            if batch["dataset"] == "ds_b":
                if failure == "transient":
                    raise TimeoutError("network timeout")
                return {}
            return metadata(batch)

        monkeypatch.setattr(catalog, "metadata", fail_second)
        if failure == "quarantine":
            with pytest.raises(ProducerError, match="expected admitted"):
                replay.poll_once()
            with pytest.raises(ProducerError, match="diverged"):
                replay.poll_once()
        else:
            assert replay.poll_once()["state"] == "retry_wait"
            monkeypatch.setattr(catalog, "metadata", metadata)
            assert replay.poll_once()["admitted"] == []
        assert replay.cache.db.execute("SELECT generation FROM metadata").fetchall() == [(0,)]
        if failure == "transient":
            with replay.cache.db:
                replay.cache.db.execute("UPDATE growing_batches SET next_retry_at=0")
            assert [item["generation"] for item in replay.poll_once()["admitted"]] == [1, 2]


@pytest.mark.parametrize("failure", [401, 403, 429, 502, 503, 504, "redirect", "sha", "full"])
def test_growing_transport_error_policy(tmp_path, monkeypatch, failure):
    mirror = tmp_path / "m"
    _write_dataset(mirror, "nmt", val_subjects=())
    attempts = []

    def bad_payload(url, parsed, request):
        if not parsed.path.endswith(".bin"):
            return None
        attempts.append(url)
        if failure == "redirect":
            raise RedirectSecurityError("insecure redirect")
        if failure == "full":
            raise OSError(errno.ENOSPC, "disk full")
        if failure == "sha":
            payload = next((mirror / "corpus" / "nmt").rglob("*.bin")).read_bytes()
            return _FakeResponse(bytes(len(payload)))
        raise urllib.error.HTTPError(url, failure, "test", {}, None)

    fake, _ = _make_remote_fake(mirror, "a" * 40, hooks=bad_payload)
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    cfg = _growing_config(mirror, tmp_path / "cache", tmp_path / "stage")
    src = cfg["sources"][0]
    src.pop("mirror_dir")
    src.update(include_datasets=["nmt"], download={"retries": 1, "backoff_base_seconds": 0})
    with GrowingProducer(cfg) as prod:
        if failure in (401, 403, "redirect"):
            with pytest.raises(CatalogError, match="authentication|redirect"):
                prod.poll_once()
            assert json.loads(prod.status_path.read_text())["state"] == "failed"
            assert len(attempts) == 1
        else:
            status = prod.poll_once()
            if failure == "full":
                assert status["state"] == "backpressure" and len(attempts) == 1
            elif failure == "sha":
                assert "sha256 mismatch" in status["quarantined"][0]["reason"]
                assert len(attempts) == 2 and not prod.poll_once()["admitted"]
                assert len(attempts) == 2
            else:
                assert status["state"] == "retry_wait" and len(attempts) == 2
        assert not prod.cache.generation_is_complete(0)


def _serving_bytes_for(mirror: Path, root: Path):
    return {
        p.relative_to(mirror).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
    }


def _meta_counts(root: Path) -> dict:
    meta = json.loads((root / "build_meta.json").read_text(encoding="utf-8"))
    return dict(meta.get("counts") or {})


def test_remote_poll_admits_verified_consistent_partial_report(monkeypatch, tmp_path):
    """A fail_stream/errors report is admissible when verify counts match the
    sealed build_meta counts exactly: record-level rejects never enter shards,
    so a verified-consistent partial corpus is sound training data."""
    mirror = tmp_path / "mirror"
    root = _write_dataset(mirror, "ds_part")
    counts = _meta_counts(root)
    assert counts.get("windows", 0) > 0 and counts.get("recordings", 0) > 0
    report = {
        "status": "fail_stream",
        "errors": [{"source": "ds_part", "error": "prep_failed: all bad"}],
        "counts": counts,
        "verified": {"counts": counts},
    }
    (root / "ingest_report.json").write_text(json.dumps(report), encoding="utf-8")
    _make_fake_remote_urllib(monkeypatch, _serving_bytes_for(mirror, root))
    cat = ShardCatalog({"kind": "modelscope_shards", "repo_id": "luyanaa/Data"}, tmp_path / "c")
    result = cat.poll()
    assert {b["dataset"] for b in result["batches"]} == {"ds_part"}
    assert not [p for p in result["pending"] if p.get("dataset") == "ds_part"]


def test_remote_poll_admits_interrupted_report_with_zero_errors(monkeypatch, tmp_path):
    """interrupted=True with zero record errors but exact verify counts is the
    same shape: the stream was cut short, what landed is proven consistent."""
    mirror = tmp_path / "mirror"
    root = _write_dataset(mirror, "ds_intr")
    counts = _meta_counts(root)
    report = {
        "status": "ok",
        "partial": True,
        "interrupted": True,
        "errors": [],
        "counts": counts,
        "verified": {"counts": counts},
    }
    (root / "ingest_report.json").write_text(json.dumps(report), encoding="utf-8")
    _make_fake_remote_urllib(monkeypatch, _serving_bytes_for(mirror, root))
    cat = ShardCatalog({"kind": "modelscope_shards", "repo_id": "luyanaa/Data"}, tmp_path / "c")
    result = cat.poll()
    assert {b["dataset"] for b in result["batches"]} == {"ds_intr"}


def test_remote_poll_still_rejects_partial_report_without_consistent_verify(monkeypatch, tmp_path):
    """Mismatched or missing verification evidence must keep the strict
    rejection: a partial stream whose shards do not provably match metadata is
    not admissible."""
    mirror = tmp_path / "mirror"
    root = _write_dataset(mirror, "ds_badpart")
    counts = _meta_counts(root)
    off_by_one = dict(counts)
    off_by_one["windows"] = int(counts.get("windows", 0)) - 1
    cases = {
        "mismatch": {
            "status": "fail_stream", "errors": [{"error": "boom"}],
            "counts": counts, "verified": {"counts": off_by_one},
        },
        "no_verify": {
            "status": "partial", "errors": ["download interrupted"],
            "counts": counts,
        },
        "zero_windows": {
            "status": "fail_stream", "errors": [{"error": "boom"}],
            "counts": {"windows": 0, "recordings": 0},
            "verified": {"counts": {"windows": 0, "recordings": 0}},
        },
    }
    for name, report in cases.items():
        # reuse same mirror; rewrite report per case below
        (root / "ingest_report.json").write_text(json.dumps(report), encoding="utf-8")
        _make_fake_remote_urllib(monkeypatch, _serving_bytes_for(mirror, root))
        cat = ShardCatalog(
            {"kind": "modelscope_shards", "repo_id": "luyanaa/Data"},
            tmp_path / f"c_{name}",
        )
        result = cat.poll()
        assert not result["batches"], f"case {name} unexpectedly admitted"
        pending = [p for p in result["pending"] if p.get("dataset") == "ds_badpart"]
        assert pending, f"case {name} must surface as pending"

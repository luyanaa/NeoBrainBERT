from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

import pytest

from neobert.eeg.cache import preprocess_fingerprint
from neobert.eeg.governance import CorpusGovernancePolicy
from neobert.eeg.growing import GrowingProducer
from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.shard_catalog import (
    CatalogError,
    ShardCatalog,
    audit_mirror,
    main as catalog_main,
    seal_mirror,
)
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
        max_shard_bytes=10**7,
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

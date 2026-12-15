"""Acquisition adapter tests: mirror sync integrity, resume, corruption
recovery, index parsing — all against a local HTTP server, no network."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from neobert.eeg.acquire import (
    AcquisitionError,
    acquire_source_files,
    download_file,
    openneuro_index,
    physionet_index,
    sync_mirror,
    zenodo_index,
)
from neobert.eeg.ingest import _iter_source

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


class _FilesHandler(BaseHTTPRequestHandler):
    """Serves a directory tree over HTTP with Range support."""

    root: Path = Path(".")
    routes: dict = {}  # exact-path -> (status, bytes) overrides

    def log_message(self, *args):  # silence
        pass

    def _payload(self, url_path: str):
        if url_path in self.routes:
            return self.routes[url_path]
        rel = url_path.lstrip("/")
        target = (self.root / rel).resolve()
        if not str(target).startswith(str(self.root.resolve())) or not target.is_file():
            return 404, b""
        return 200, target.read_bytes()

    def do_HEAD(self):
        status, body = self._payload(self.path.split("?")[0])
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()

    def do_GET(self):
        status, body = self._payload(self.path.split("?")[0])
        if status == 404:
            self.send_response(404)
            self.end_headers()
            return
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start = int(rng[len("bytes="):].split("-")[0])
            if start >= len(body):
                self.send_response(416)
                self.end_headers()
                return
            body = body[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{start + len(body) - 1}/{start + len(body)}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def http_server(tmp_path):
    serve_root = tmp_path / "remote"
    serve_root.mkdir()
    _FilesHandler.root = serve_root
    _FilesHandler.routes = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FilesHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", serve_root
    server.shutdown()
    thread.join(timeout=5)


def _physionet_layout(root: Path, files: dict) -> None:
    """Write a minimal PhysioNet project: RECORDS + SHA256SUMS + payloads."""
    proj = root / "proj" / "1.0"
    proj.mkdir(parents=True, exist_ok=True)
    records = []
    sums = []
    for rel, payload in files.items():
        target = proj / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        records.append(rel)
        sums.append(f"{hashlib.sha256(payload).hexdigest()}  {rel}")
    (proj / "RECORDS").write_text("\n".join(records) + "\n")
    (proj / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")


def test_physionet_sync_and_rerun_noop(http_server, tmp_path):
    base, remote = http_server
    payloads = {f"sub-{i:02d}/eeg.edf": bytes(range(256)) * (40 + i) for i in range(3)}
    _physionet_layout(remote, payloads)

    entries = physionet_index("proj/1.0", base_url=base)
    assert len(entries) == 3
    assert all(e["sha256"] for e in entries)

    mirror = tmp_path / "mirror"
    result = sync_mirror(entries, mirror)
    assert result["files"] == 3 and result["fetched"] == 3
    assert result["download_bytes"] == sum(len(p) for p in payloads.values())
    for rel, payload in payloads.items():
        assert (mirror / rel).read_bytes() == payload

    # Re-run is a byte-for-byte no-op: checksums match, nothing is refetched.
    result2 = sync_mirror(entries, mirror)
    assert result2["fetched"] == 0
    assert result2["download_bytes"] == 0
    # Campaign total accumulates across runs, not per-run only.
    assert result2["download_bytes_total"] == result["download_bytes_total"]


def test_corrupted_mirror_file_is_refetched(http_server, tmp_path):
    base, remote = http_server
    payload = b"x" * 4096
    _physionet_layout(remote, {"a.edf": payload})
    entries = physionet_index("proj/1.0", base_url=base)
    mirror = tmp_path / "mirror"
    sync_mirror(entries, mirror)

    (mirror / "a.edf").write_bytes(b"corrupted!")
    result = sync_mirror(entries, mirror)
    assert result["fetched"] == 1
    assert (mirror / "a.edf").read_bytes() == payload


def test_download_resume_from_partial(http_server, tmp_path):
    base, remote = http_server
    payload = bytes(np.random.randint(0, 255, 100_000, dtype=np.uint8).tobytes())
    (remote / "big.bin").write_bytes(payload)
    url = f"{base}/big.bin"
    dest = tmp_path / "big.bin"
    dest.write_bytes(payload[:30_000])  # partial pre-state

    result = download_file(url, dest, expected_size=len(payload),
                           sha256=hashlib.sha256(payload).hexdigest())
    assert result["resumed"] is True
    # Only the tail was transferred.
    assert result["bytes_downloaded"] == len(payload) - 30_000
    assert dest.read_bytes() == payload


def test_integrity_failure_raises_after_refetch(http_server, tmp_path):
    base, remote = http_server
    payload = b"real" * 1000
    (remote / "f.bin").write_bytes(payload)
    dest = tmp_path / "f.bin"
    with pytest.raises(AcquisitionError, match="integrity"):
        download_file(url=f"{base}/f.bin", dest=dest, expected_size=len(payload),
                      sha256="0" * 64)  # impossible checksum


def test_permanent_404_raises_fast(http_server, tmp_path):
    base, _ = http_server
    with pytest.raises(AcquisitionError, match="HTTP 404"):
        download_file(f"{base}/missing.bin", tmp_path / "x.bin")


def test_path_traversal_guard(http_server, tmp_path):
    entries = [{"relpath": "../escape.bin", "url": f"{http_server[0]}/x", "size": 1}]
    with pytest.raises(AcquisitionError, match="escapes mirror"):
        sync_mirror(entries, tmp_path / "mirror")


def test_zenodo_index_parsing(http_server, tmp_path):
    base, remote = http_server
    payload = {
        "files": [
            {"key": "sub-01.edf", "size": 123, "checksum": "md5:abc123",
             "links": {"self": f"{base}/dl/sub-01.edf"}},
            {"key": "readme.txt", "size": 10, "checksum": "md5:zzz",
             "links": {"self": f"{base}/dl/readme.txt"}},
        ]
    }
    _FilesHandler.routes["/api/records/999"] = (200, json.dumps(payload).encode())
    entries = zenodo_index("999", suffixes=[".edf"], api_url=f"{base}/api")
    assert len(entries) == 1
    assert entries[0]["relpath"] == "sub-01.edf"
    assert entries[0]["md5"] == "abc123"
    assert entries[0]["size"] == 123


def test_openneuro_index_pagination_and_etags(monkeypatch):
    """S3 listing: multipart ETags lose checksum verification, simple ones keep it."""
    pages = [
        {"IsTruncated": True, "NextContinuationToken": "t2", "Contents": [
            {"Key": "ds004504/sub-01/eeg/a.edf", "Size": 100, "ETag": '"abc"'},
        ]},
        {"IsTruncated": False, "Contents": [
            {"Key": "ds004504/sub-02/eeg/b.edf", "Size": 200, "ETag": '"def-3"'},  # multipart
            {"Key": "ds004504/sub-02/eeg/", "Size": 0, "ETag": '"x"'},  # folder marker skipped
        ]},
    ]
    calls = []

    class FakeS3:
        def list_objects_v2(self, **kwargs):
            calls.append(kwargs)
            return pages[len(calls) - 1]

    import boto3
    monkeypatch.setattr(boto3, "client", lambda *a, **k: FakeS3())

    entries = openneuro_index("ds004504", suffixes=[".edf"])
    assert len(entries) == 2
    assert entries[0]["relpath"] == "sub-01/eeg/a.edf"
    assert entries[0]["md5"] == "abc"
    assert entries[1]["md5"] is None  # multipart ETag cannot verify
    assert entries[1]["etag"] == '"def-3"'
    assert len(calls) == 2 and calls[1]["ContinuationToken"] == "t2"
    assert calls[0]["Prefix"] == "ds004504/"
    # No credentials were configured anywhere — unsigned access only.


def test_end_to_end_acquire_then_iterate(http_server, tmp_path):
    """A spec with an acquire section mirrors first, then the mne pipeline
    reads the mirrored files — acquisition is invisible downstream."""
    import mne

    base, remote = http_server
    rng = np.random.RandomState(0)
    for i in range(2):
        data = rng.randn(4, 2000) * 1e-5
        info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 200.0, "eeg")
        raw = mne.io.RawArray(data, info)
        target = remote / "proj" / "1.0" / f"sub-{i:02d}_eeg.fif"
        target.parent.mkdir(parents=True, exist_ok=True)
        raw.save(str(target), overwrite=True)
    payloads = {
        f"sub-{i:02d}_eeg.fif": (remote / "proj" / "1.0" / f"sub-{i:02d}_eeg.fif").read_bytes()
        for i in range(2)
    }
    _physionet_layout(remote, payloads)

    spec = {
        "name": "test_acq",
        "kind": "mne",
        "dataset_id": "test_acq",
        "subject_regex": "^(?P<subject>sub-\\d+)",
        "acquire": {
            "kind": "physionet",
            "project_path": "proj/1.0",
            "base_url": base,
            "mirror_dir": str(tmp_path / "mirror"),
            "suffixes": [".fif"],
        },
    }
    records = list(_iter_source(spec))
    assert len(records) == 2
    subjects = {r.subject_id for r in records}
    assert subjects == {"sub-00", "sub-01"}
    # Mirrored bytes are the served bytes.
    state = json.loads((tmp_path / "mirror" / "acquire_state.json").read_text())
    assert state["download_bytes_total"] == sum(len(p) for p in payloads.values())

    # Second run: acquisition is a no-op, iteration identical.
    records2 = list(_iter_source(spec))
    assert len(records2) == 2
    state2 = json.loads((tmp_path / "mirror" / "acquire_state.json").read_text())
    assert state2["download_bytes_total"] == state["download_bytes_total"]


def test_acquire_requires_mirror_dir():
    with pytest.raises(AcquisitionError, match="mirror_dir"):
        acquire_source_files({"name": "x", "acquire": {"kind": "physionet", "project_path": "p"}})


def test_unknown_acquire_kind():
    with pytest.raises(AcquisitionError, match="unknown acquire.kind"):
        acquire_source_files({
            "name": "x",
            "acquire": {"kind": "carrier_pigeon", "mirror_dir": "/tmp/x"},
        })


def test_unknown_size_interrupted_and_bad_range(tmp_path, http_server, monkeypatch):
    from neobert.eeg import acquire
    import io

    base, remote = http_server
    (remote / "a.edf").write_bytes(b"whole object")
    dest = tmp_path / "a.edf"
    dest.write_bytes(b"wh")
    download_file(base + "/a.edf", dest)
    assert dest.read_bytes() == b"whole object"
    dest.unlink()
    part = tmp_path / "a.edf.part"
    part.write_bytes(b"whole")
    (tmp_path / "a.edf.part.etag").write_text('"v1"')
    def fake(req, timeout):
        assert req.get_header("If-range") == '"v1"'
        response = io.BytesIO(b" object")
        response.status = 206
        response.headers = {"Content-Range": "bytes 4-10/11", "ETag": '"v1"'}
        return response
    monkeypatch.setattr(acquire, "_urlopen", fake)
    with pytest.raises(AcquisitionError, match="Content-Range"):
        download_file(base + "/a.edf", dest)
    assert not dest.exists() and part.read_bytes() == b"whole"


def test_bundle_sidecars_before_file_limit(http_server, tmp_path):
    from neobert.eeg.acquire import enumerate_recordings, acquire_recording

    base, remote = http_server
    names = ["a.vhdr", "a.vmrk", "a.eeg", "b.set", "b.fdt", "c.set"]
    _physionet_layout(remote, {n: n.encode() for n in names})
    spec = {"name": "test", "acquire": {"kind": "physionet", "project_path": "proj/1.0",
            "mode": "streaming", "mirror_dir": str(tmp_path / "raw"), "base_url": base,
            "max_files": 2, "suffixes": [".vhdr", ".set"]}}
    bundles = list(enumerate_recordings(spec))
    assert [b.subject_id for b in bundles] == ["a", "b"]
    assert not (tmp_path / "raw").exists()
    for b, expected in zip(bundles, [names[:3], names[3:5]]):
        with acquire_recording(b) as primary:
            assert sorted(f.name for f in primary.parent.iterdir()) == sorted(expected)
    spec["acquire"].update(subjects=["c"], max_files=1)
    standalone, = enumerate_recordings(spec)
    assert standalone.subject_id == "c" and len(standalone.entries) == 1


def test_recording_ledger_admission_release_and_network_failure(tmp_path, http_server):
    import mne
    from .test_eeg_streaming import _producer_config
    from neobert.eeg.producer import Producer
    from neobert.eeg.governance import stable_val_assignment

    base, remote = http_server
    subject = next(str(i) for i in range(100) if not stable_val_assignment(f"pilot:{i}", 0.1))
    data = np.random.default_rng(7).normal(0, 1e-5, (8, 3000))
    info = mne.create_info(["Fp1", "Fp2", "C3", "C4", "O1", "O2", "F3", "F4"], 256, "eeg")
    path = tmp_path / "sample_raw.fif"
    mne.io.RawArray(data, info).save(path)
    _physionet_layout(remote, {f"{subject}_raw.fif": path.read_bytes(), "999_raw.fif": b"bad"})
    cfg = _producer_config(tmp_path)
    cfg["stream"].update(heldout_subject_ids=["pilot:999"], network_quota_bytes=1, continue_on_error=True)
    cfg["stream"]["constraints"] = {"min_channels": 8}
    # Policy admission precedes download; 999 is in the index but held out.
    cfg["sources"] = [{"name": "pilot", "subject_regex": r"^(\d+)_", "acquire": {
        "kind": "physionet", "base_url": base, "project_path": "proj/1.0", "mode": "streaming",
        "suffixes": [".fif"], "mirror_dir": str(tmp_path / "raw")}}]
    with Producer(cfg) as producer, pytest.raises(AcquisitionError, match="quota"):
        producer.run()
    state = tmp_path / "cache" / "producer_state.json"
    assert not json.loads(state.read_text())["finished"]
    cfg["stream"]["network_quota_bytes"] = path.stat().st_size
    with Producer(cfg) as producer:
        assert producer.run() == 1
        assert producer.cache.db.execute("SELECT received,released FROM acquisitions").fetchall() == [(path.stat().st_size, 1)]
        assert not list((tmp_path / "raw").rglob("*.fif"))
    with Producer(cfg) as producer:
        assert producer.run() == 0
        assert json.loads(state.read_text())["finished"]
    cfg["sources"][0]["acquire"]["project_path"] = "missing"
    with Producer(cfg) as producer, pytest.raises(AcquisitionError, match="404"):
        producer.run()
    assert not json.loads(state.read_text())["finished"]


def test_prefetched_bundle_survives_later_skip(tmp_path, http_server):
    """A bundle fetched for the next slot must not be dropped when the
    following record is already committed: dropping it leaks raw quota."""
    import mne
    from neobert.eeg.acquire import enumerate_recordings
    from neobert.eeg.cache import ShardCache
    from neobert.eeg.producer import Producer
    from neobert.eeg.governance import stable_val_assignment

    base, remote = http_server
    data = np.random.default_rng(3).normal(0, 1e-5, (8, 2048))
    info = mne.create_info(["Fp1", "Fp2", "C3", "C4", "O1", "O2", "F3", "F4"], 256, "eeg")
    raw = tmp_path / "raw.fif"
    mne.io.RawArray(data, info).save(raw)
    _physionet_layout(remote, {"0001_raw.fif": raw.read_bytes(), "0002_raw.fif": raw.read_bytes()})
    spec = {"name": "pilot", "subject_regex": r"^(\d+)_",
            "dataset_id": "pilot", "acquire": {
                "kind": "physionet", "base_url": base, "project_path": "proj/1.0",
                "mode": "streaming", "suffixes": [".fif"],
                "mirror_dir": str(tmp_path / "raw")}}
    bundles = list(enumerate_recordings(spec))
    assert [b.subject_id for b in bundles] == ["0001", "0002"]
    cfg = {"sources": [spec], "stream": {
        "cache_dir": str(tmp_path / "cache"), "staging_dir": str(tmp_path / "staging"),
        "quota_bytes": 64 * 1024**2, "val_fraction": 0.1, "max_prefetch_ahead": 2,
        "backpressure_poll_seconds": 0.01, "manifest_format": "jsonl",
        "constraints": {"min_channels": 8}, "heldout_subject_ids": [],
    }}
    # Skip the second bundle exactly as a restart would: its key is committed.
    with ShardCache(tmp_path / "cache", quota_bytes=cfg["stream"]["quota_bytes"]) as cache:
        cache.db.execute("INSERT INTO committed_recordings VALUES (?,?,?,?,?)",
                         (bundles[1].source_key, 0, 0.0, "SUCCESS", None))
        cache.db.commit()
    with Producer(cfg) as producer:
        assert producer.run() >= 1
        committed = producer.cache.committed_recording_keys()
        assert bundles[0].source_key in committed
        # The ingested bundle's raw files (and partials) were released; the
        # skipped one was never downloaded at all.
        assert not [p for p in (tmp_path / "raw").rglob("*") if p.is_file()]


def _remote_fif_config(tmp_path, http_server, *, training=3, validation=0):
    import mne
    from neobert.eeg.governance import stable_val_assignment
    from .test_eeg_streaming import _producer_config

    base, remote = http_server
    names = ["Fp1", "Fp2", "C3", "C4", "O1", "O2", "F3", "F4"]
    data = np.random.default_rng(17).normal(0, 1e-5, (len(names), 256 * 24))
    path = tmp_path / "sample_raw.fif"
    mne.io.RawArray(data, mne.create_info(names, 256, "eeg"), verbose=False).save(path, verbose=False)
    ids = []
    for val, count in ((True, validation), (False, training)):
        candidates = [str(i) for i in range(200) if stable_val_assignment(f"pilot:{i}", 0.1) == val]
        ids.extend(candidates[:count])
    payload = path.read_bytes()
    _physionet_layout(remote, {f"{i}_raw.fif": payload for i in ids})
    cfg = _producer_config(tmp_path, gen_hours=10, val_hours=10, ahead=5)
    cfg["stream"].update(raw_quota_bytes=len(payload), constraints={"min_channels": 8},
                         preprocess={"window_seconds": 4.0, "window_stride_seconds": 4.0})
    cfg["sources"] = [{"name": "pilot", "subject_regex": r"^(\d+)_", "acquire": {
        "kind": "physionet", "base_url": base, "project_path": "proj/1.0",
        "mode": "streaming", "suffixes": [".fif"], "mirror_dir": str(tmp_path / "raw")}}]
    return cfg, len(payload)


@pytest.mark.parametrize("slots,high,expected", [(1, 1, 3), (2, 1, 3), (2, 2, 2)])
def test_pressure_seals_before_prefetch(tmp_path, http_server, slots, high, expected):
    from neobert.eeg.producer import Producer

    cfg, size = _remote_fif_config(tmp_path, http_server)
    cfg["stream"].update(raw_quota_bytes=slots * size, raw_high_watermark=high * size)
    with Producer(cfg) as producer:
        assert producer.run() == expected
        assert producer.cache.db.execute(
            "SELECT sum(received),sum(released) FROM acquisitions"
        ).fetchone() == (3 * size, 3)
        assert len(producer.cache.committed_recording_keys()) == 3
    assert not list((tmp_path / "raw").rglob("*.fif"))


def test_qc_only_pressure_and_oversize(tmp_path, http_server):
    from neobert.eeg.producer import Producer

    cfg, size = _remote_fif_config(tmp_path, http_server, validation=2)
    cfg["stream"].update(raw_quota_bytes=size - 1, constraints={"min_channels": 64})
    with Producer(cfg) as producer, pytest.raises(AcquisitionError, match="raw_quota"):
        producer.run()
    assert not (tmp_path / "raw").exists()
    cfg["stream"]["raw_quota_bytes"] = size
    with Producer(cfg) as producer:
        assert producer.run() == 0
        assert producer.cache.db.execute("SELECT sum(released) FROM acquisitions").fetchone() == (5,)
        assert len(producer.cache.committed_recording_keys()) == 5


def test_chunk_commit_restart_uses_same_raw_and_ordinal(tmp_path, http_server, monkeypatch):
    from neobert.eeg.producer import Producer
    from neobert.eeg.acquire import enumerate_recordings

    cfg, size = _remote_fif_config(tmp_path, http_server, training=1)
    spec = cfg["sources"][0]
    spec["chunk_seconds"] = 8
    cfg["stream"].update(generation_target_hours=1 / 900, network_quota_bytes=size)
    bundle, = enumerate_recordings(spec)
    keys = [f"{bundle.source_key}|{i:08d}" for i in range(3)]
    with Producer(cfg) as producer:
        ingest = producer._ingest_one

        def crash(record, *args, **kwargs):
            if record.source_key == keys[1]:
                assert producer.cache.committed_recording_keys() == {keys[0]}
                assert bundle.primary.stat().st_size == size
                raise ValueError("writer crashed")
            return ingest(record, *args, **kwargs)

        monkeypatch.setattr(producer, "_ingest_one", crash)
        with pytest.raises(ValueError, match="writer crashed"):
            producer.run()
    spec["chunk_seconds"] = 12
    with Producer(cfg) as producer, pytest.raises(AcquisitionError, match="recipe"):
        producer.run()
    spec["chunk_seconds"] = 8
    with Producer(cfg) as producer:
        assert producer.run() == 2
        assert producer.cache.committed_recording_keys() == set(keys)
        assert producer.cache.db.execute("SELECT chunks,received,released FROM acquisitions").fetchone() == (3, size, 1)
        assert producer.cache.db.execute("SELECT count(*) FROM recording_ranges").fetchone() == (3,)
    assert not bundle.primary.exists()
    with Producer(cfg) as producer:
        assert producer.run() == 0


def test_validation_completes_bundle_before_commit(tmp_path, http_server):
    from neobert.eeg.producer import Producer

    cfg, size = _remote_fif_config(tmp_path, http_server, training=1, validation=2)
    cfg["sources"][0]["chunk_seconds"] = 8
    cfg["stream"].update(val_target_hours=1 / 900)
    with Producer(cfg) as producer:
        assert producer.run() == 1
        assert producer.cache.db.execute("SELECT chunks,received,released FROM acquisitions").fetchall() == [
            (3, size, 1), (3, size, 1)]
        assert len(producer.cache.committed_recording_keys()) == 6


def test_revision_pins_every_member_and_release(tmp_path, http_server):
    from neobert.eeg.acquire import enumerate_recordings
    from neobert.eeg.producer import Producer
    from .test_eeg_streaming import _producer_config

    base, remote = http_server
    spec = {"name": "test", "acquire": {"kind": "physionet", "project_path": "proj/1.0",
            "mode": "streaming", "mirror_dir": str(tmp_path / "raw"), "base_url": base}}
    files = {"a.vhdr": b"header", "a.vmrk": b"marker", "a.eeg": b"signal"}
    _physionet_layout(remote, files)
    original, = enumerate_recordings(spec)
    cfg = _producer_config(tmp_path)
    cfg["sources"] = [spec]
    with Producer(cfg) as producer:
        producer.acquisition.pin_index(spec, [original])
    for name in files:
        _physionet_layout(remote, {**files, name: b"change"})
        changed, = enumerate_recordings(spec)
        assert changed.logical_uid == original.logical_uid and changed.revision != original.revision
        with Producer(cfg) as producer, pytest.raises(AcquisitionError, match="revision changed"):
            producer.run()
    _physionet_layout(remote, files)
    spec["acquire"]["release"] = "2"
    revised, = enumerate_recordings(spec)
    assert revised.logical_uid == original.logical_uid and revised.source_key != original.source_key
    spec["acquire"]["checksums_file"] = None
    with pytest.raises(AcquisitionError, match="checksum"):
        list(enumerate_recordings(spec))


def test_multipart_etag_must_match_index(tmp_path, monkeypatch):
    import io
    from neobert.eeg import acquire

    def response(request, timeout):
        assert request.get_header("If-match") == '"old-2"'
        body = io.BytesIO(b"new")
        body.status = 200
        body.headers = {"Content-Length": "3", "ETag": '"new-2"'}
        return body

    monkeypatch.setattr(acquire, "_urlopen", response)
    dest = tmp_path / "record.edf"
    dest.write_bytes(b"old")
    with pytest.raises(AcquisitionError, match="ETag"):
        download_file("https://example.invalid/record.edf", dest, expected_size=3, expected_etag='"old-2"')
    assert not dest.exists()


def test_resume_part_is_not_charged_twice(tmp_path, http_server):
    from neobert.eeg.acquire import enumerate_recordings
    from neobert.eeg.producer import Producer

    cfg, size = _remote_fif_config(tmp_path, http_server, training=1)
    bundle, = enumerate_recordings(cfg["sources"][0])
    cfg["stream"]["network_quota_bytes"] = 0
    with Producer(cfg) as producer, pytest.raises(AcquisitionError, match="network quota"):
        producer.run()
    partial = bundle.primary.with_name(bundle.primary.name + ".part")
    partial.write_bytes((tmp_path / "sample_raw.fif").read_bytes()[:size // 2])
    cfg["stream"]["network_quota_bytes"] = size - partial.stat().st_size
    with Producer(cfg) as producer:
        with producer.cache.db:
            producer.cache.db.execute("UPDATE acquisitions SET size=?", (partial.stat().st_size,))
        assert producer.run() == 1
        assert producer.cache.db.execute("SELECT released,received FROM acquisitions").fetchone() == (
            1, size - size // 2)
    assert not partial.exists() and not bundle.primary.exists()


def test_committed_bundle_cannot_hide_same_url_update(tmp_path, http_server):
    from neobert.eeg.producer import Producer
    from neobert.eeg.acquire import enumerate_recordings

    cfg, size = _remote_fif_config(tmp_path, http_server, training=1)
    spec = cfg["sources"][0]
    bundle, = enumerate_recordings(spec)
    with Producer(cfg) as producer:
        assert producer.run() == 1
    _physionet_layout(http_server[1], {bundle.primary.name: bytes(size)})
    with Producer(cfg) as producer:
        with pytest.raises(AcquisitionError, match="revision changed"):
            producer.run()
        assert producer.cache.committed_recording_keys() == {bundle.source_key}
        assert producer.cache.db.execute("SELECT sum(received) FROM acquisitions").fetchone() == (size,)
        assert not json.loads(producer.state_path.read_text())["finished"]


def test_raw_pressure_can_finish_validation_before_next_download(tmp_path, http_server):
    from neobert.eeg.producer import Producer

    cfg, size = _remote_fif_config(tmp_path, http_server, training=1, validation=2)
    cfg["stream"]["network_quota_bytes"] = 2 * size
    with Producer(cfg) as producer:
        assert producer.run() == 1
        assert producer.cache.db.execute(
            "SELECT generation,count(*) FROM committed_recordings GROUP BY generation ORDER BY generation"
        ).fetchall() == [(-1, 1), (0, 1)]
        assert producer.cache.db.execute("SELECT sum(released) FROM acquisitions").fetchone() == (2,)


class _DripHandler(BaseHTTPRequestHandler):
    """Trickle-stall fixture: dribbles the body at a fixed slow rate — every
    recv lands well inside the socket timeout, so no per-recv timeout ever
    fires, exactly like the degraded cross-Pacific link observed on physionet.
    Parameters class-scoped so tests can subclass-adjust."""

    tick_seconds = 0.3
    tick_bytes = 256
    total_bytes = 409600  # 19+ minutes at 213B/s — never completes in tests

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(self.total_bytes))
        self.end_headers()
        sent = 0
        try:
            while sent < self.total_bytes:
                n = min(self.tick_bytes, self.total_bytes - sent)
                self.wfile.write(b"\x00" * n)
                self.wfile.flush()
                sent += n
                time.sleep(self.tick_seconds)
        except (BrokenPipeError, ConnectionResetError):
            pass


class _BurstHandler(_DripHandler):
    """Uniformly slow but alive: ~42KiB/s aggregate (12800B every 0.3s)."""

    tick_bytes = 12800
    total_bytes = 102400  # ~2.4s total


def _serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


@pytest.fixture()
def drip_server():
    server = _serve(_DripHandler)
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture()
def burst_server():
    server = _serve(_BurstHandler)
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_trickle_stall_is_bounded(drip_server, tmp_path, monkeypatch):
    """A download whose bytes dribble just fast enough to reset the socket
    timeout must still abort within the stall-rate bound — otherwise one
    degraded connection parks acquisition forever (observed: 25 minutes of
    zero forward progress on a live physionet connection)."""
    from neobert.eeg import acquire

    # http.client._safe_read(amt) blocks until amt bytes arrive; shrinking
    # the wire chunk to the dribble scale makes the floor check reachable
    # within seconds instead of one stalled 16KiB fill.
    monkeypatch.setattr(acquire, "_CHUNK", 512)
    dest = tmp_path / "drip.edf"
    start = time.monotonic()
    with pytest.raises(AcquisitionError):
        download_file(
            drip_server + "/drip",
            dest,
            expected_size=_DripHandler.total_bytes,
            timeout=10.0,
            stall_timeout=30.0,
            rate_warmup=2.0,
            rate_floor=1024.0,
        )
    elapsed = time.monotonic() - start
    # ~213B/s against a 1KiB/s floor with 512B chunks: the first check fires
    # one chunk after the 2s warmup; 4 attempts + backoff(0+1+2+4=7s) bounds
    # the whole call.  Unguarded, a single attempt would run for 19+ minutes.
    assert elapsed < 4 * 5.0 + 7.0 + 3.0, f"stall unbounded: {elapsed:.1f}s"
    assert not dest.exists(), "partial transfer must never finalize"


def test_healthy_slow_download_above_floor_not_aborted(burst_server, tmp_path):
    """A uniformly slow but alive transfer must NOT be aborted: the guards
    exist to catch dead transfers, not slow ones."""
    dest = tmp_path / "slow.edf"
    result = download_file(
        burst_server + "/drip",
        dest,
        expected_size=_BurstHandler.total_bytes,
        timeout=10.0,
        stall_timeout=60.0,
        rate_warmup=2.0,
        rate_floor=1024.0,
    )
    assert dest.read_bytes() == b"\x00" * _BurstHandler.total_bytes
    assert result["size"] == _BurstHandler.total_bytes


def test_network_unavailable_defers_bundle_and_eof_fails_loudly(tmp_path, http_server, monkeypatch):
    """A transfer that dies after every retry is connectivity-class: the
    producer defers the bundle (no commit, no release) and keeps ingesting
    other bundles.  Deferral never becomes silent data loss because the
    unreleased-acquisition invariant still fails loudly at stream end."""
    import urllib.request

    import mne

    import neobert.eeg.acquire as acquire
    from neobert.eeg.acquire import NetworkUnavailable
    from neobert.eeg.producer import Producer

    base, remote = http_server
    data = np.random.default_rng(3).normal(0, 1e-5, (8, 2048))
    info = mne.create_info(["Fp1", "Fp2", "C3", "C4", "O1", "O2", "F3", "F4"], 256, "eeg")
    raw = tmp_path / "raw.fif"
    mne.io.RawArray(data, info).save(raw)
    _physionet_layout(remote, {"0001_raw.fif": raw.read_bytes(), "0002_raw.fif": raw.read_bytes()})
    spec = {"name": "pilot", "subject_regex": r"^(\d+)_", "dataset_id": "pilot",
            "acquire": {"kind": "physionet", "base_url": base, "project_path": "proj/1.0",
                        "mode": "streaming", "suffixes": [".fif"],
                        "mirror_dir": str(tmp_path / "raw")}}
    cfg = {"sources": [spec], "stream": {
        "cache_dir": str(tmp_path / "cache"), "staging_dir": str(tmp_path / "staging"),
        "quota_bytes": 64 * 1024**2, "val_fraction": 0.1, "max_prefetch_ahead": 2,
        "backpressure_poll_seconds": 0.01, "manifest_format": "jsonl",
        "constraints": {"min_channels": 8}, "heldout_subject_ids": [],
        "generation_target_hours": 1e-6,
    }}

    real_urlopen = acquire._urlopen
    def flaky(req, timeout):
        if "0001_raw" in getattr(req, "full_url", ""):
            raise ConnectionResetError("simulated partition")
        return real_urlopen(req, timeout)
    monkeypatch.setattr(acquire, "_urlopen", flaky)
    monkeypatch.setattr(acquire.time, "sleep", lambda s: None)
    monkeypatch.setattr(acquire, "MAX_RETRIES", 2)

    # Sanity: download_file surfaces the connectivity class after retries.
    with pytest.raises(NetworkUnavailable, match="after 2 attempts"):
        acquire.download_file(f"{base}/proj/1.0/0001_raw.fif", tmp_path / "probe.fif")

    producer = Producer(cfg)
    try:
        with pytest.raises(AcquisitionError, match="uncommitted raw bundles"):
            producer.run()
        committed = producer.cache.db.execute(
            "SELECT status, COUNT(*) FROM committed_recordings GROUP BY status"
        ).fetchall()
        acquisitions = producer.cache.db.execute(
            "SELECT uid, released FROM acquisitions"
        ).fetchall()
    finally:
        producer.close()
    # The healthy bundle was still ingested as SUCCESS; the dead one is neither
    # committed nor released — stream end reports it loudly instead of dying
    # mid-pass, and retrying defers across passes without duplicating keys.
    assert dict(committed).get("SUCCESS", 0) == 1, committed
    unreleased = [uid for uid, rel in acquisitions if not rel]
    assert len(unreleased) == 1, acquisitions


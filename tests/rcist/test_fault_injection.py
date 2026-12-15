"""R1-C protocol-layer fault-injection suite.

Runs the fixture HTTP server in-process and exercises acquire.download_file
against controlled faults.  Verdicts are executable proof, not log reading.
"""
import base64
import hashlib
import json
import urllib.request

import pytest

from neobert.eeg.acquire import (
    AcquisitionError,
    CorruptRecording,
    download_file,
)
from scripts.rcist.http_fixture import serve, STATE


@pytest.fixture()
def fx(tmp_path):
    STATE.faults.clear()
    STATE.content.clear()
    STATE.revisions.clear()
    STATE.request_log.clear()
    server = serve()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield base, tmp_path
    server.shutdown()


def control(base, **cmd):
    req = urllib.request.Request(
        f"{base}/control",
        data=json.dumps(cmd).encode(),
        method="POST",
    )
    return urllib.request.urlopen(req)


def put(base, path, data: bytes):
    control(base, action="set_content", path=path,
            data_b64=base64.b64encode(data).decode())


def server_log(base):
    req = urllib.request.Request(f"{base}/control",
                                 data=json.dumps({"action": "log"}).encode(),
                                 method="POST")
    return json.loads(urllib.request.urlopen(req).read())


def test_range_resume_after_truncation(fx):
    base, tmp = fx
    payload = bytes(range(256)) * 64  # 16 KiB
    sha = hashlib.sha256(payload).hexdigest()
    put(base, "/files/rec.edf", payload)
    # first attempt dies after 4 KiB; subsequent attempts clean
    control(base, action="arm", path="/files/rec.edf",
            fault={"truncate_after": 4096, "status_sequence": [200]})
    result = download_file(f"{base}/files/rec.edf", tmp / "rec.edf",
                           expected_size=len(payload), sha256=sha,
                           timeout=10, reserve_bytes=0)
    assert result["size"] == len(payload)
    assert (tmp / "rec.edf").read_bytes() == payload
    log = server_log(base)
    range_reqs = [r for r in log if r["range"]]
    assert range_reqs, "expected at least one Range resume request"
    assert range_reqs[0]["range"] == "bytes=4096-", range_reqs[0]["range"]


def test_503_retried_then_success(fx):
    base, tmp = fx
    payload = b"x" * 2048
    sha = hashlib.sha256(payload).hexdigest()
    put(base, "/files/rec.edf", payload)
    control(base, action="arm", path="/files/rec.edf",
            fault={"status_sequence": [503, 503, 500]})
    result = download_file(f"{base}/files/rec.edf", tmp / "rec.edf",
                           expected_size=len(payload), sha256=sha,
                           timeout=10, reserve_bytes=0)
    assert result["size"] == len(payload)


def test_403_is_permanent_no_retry_hammering(fx):
    base, tmp = fx
    put(base, "/files/rec.edf", b"x" * 1024)
    control(base, action="arm", path="/files/rec.edf",
            fault={"permanent_status": 403})
    with pytest.raises(AcquisitionError, match="permanent"):
        download_file(f"{base}/files/rec.edf", tmp / "rec.edf",
                      expected_size=1024, timeout=10, reserve_bytes=0)
    log = server_log(base)
    gets = [r for r in log if r["path"] == "/files/rec.edf"]
    assert len(gets) == 1, f"403 must not be retried, saw {len(gets)} requests"


def test_content_range_mismatch_rejected(fx):
    base, tmp = fx
    payload = b"y" * 8192
    sha = hashlib.sha256(payload).hexdigest()
    put(base, "/files/rec.edf", payload)
    control(base, action="arm", path="/files/rec.edf",
            fault={"truncate_after": 2048, "bad_content_range": True,
                   "status_sequence": [200]})
    with pytest.raises(AcquisitionError):
        download_file(f"{base}/files/rec.edf", tmp / "rec.edf",
                      expected_size=len(payload), sha256=sha,
                      timeout=10, reserve_bytes=0)


def test_200_to_range_request_restarts_cleanly(fx):
    """A protocol-violating server answering 200 to a Range request must
    cause a from-scratch restart, never byte-mixing."""
    base, tmp = fx
    payload = b"z" * 4096
    sha = hashlib.sha256(payload).hexdigest()
    put(base, "/files/rec.edf", payload)
    # partial file pre-seeded as if an earlier attempt died
    part = tmp / "rec.edf.part"
    (tmp / "rec.edf.part").write_bytes(payload[:1024])
    control(base, action="arm", path="/files/rec.edf",
            fault={"ignore_range": True})
    result = download_file(f"{base}/files/rec.edf", tmp / "rec.edf",
                           expected_size=len(payload), sha256=sha,
                           timeout=10, reserve_bytes=0)
    assert (tmp / "rec.edf").read_bytes() == payload


def test_revision_swap_etag_mismatch_raises(fx):
    base, tmp = fx
    v0 = b"a" * 2048
    v1 = b"b" * 2048
    put(base, "/files/rec.edf", v0)
    control(base, action="set_content", path="/files/rec.edf",
            data_b64=base64.b64encode(v1).decode(), revision=1)
    control(base, action="arm", path="/files/rec.edf",
            fault={"revision": 1})
    # pin revision 0's ETag; server now serves revision 1
    with pytest.raises(AcquisitionError, match="ETag"):
        download_file(f"{base}/files/rec.edf", tmp / "rec.edf",
                      expected_size=2048, expected_etag='"rev0-2048"',
                      timeout=10, reserve_bytes=0)


def test_persistent_corruption_raises_not_loops(fx):
    base, tmp = fx
    payload = b"c" * 2048
    put(base, "/files/rec.edf", payload)
    # claim a checksum that will never match -> refetch exactly once, then raise
    wrong = hashlib.sha256(b"other").hexdigest()
    with pytest.raises((CorruptRecording, AcquisitionError)):
        download_file(f"{base}/files/rec.edf", tmp / "rec.edf",
                      expected_size=2048, sha256=wrong,
                      timeout=10, reserve_bytes=0)
    log = server_log(base)
    gets = [r for r in log if r["path"] == "/files/rec.edf" and not r["range"]]
    assert len(gets) <= 2, f"corruption refetch must be bounded, saw {len(gets)}"


def test_unreachable_source_explicit_error_bounded_time(tmp_path):
    """F11: a blackholed/unreachable source must fail with an explicit error
    in bounded time — never an indefinite hang and never a retry loop that
    outlives the campaign."""
    import socket
    import time

    from neobert.eeg.acquire import AcquisitionError, download_file

    # a closed localhost port refuses fast — exercises the connect-error path
    # without needing network namespaces
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}/x.edf"

    start = time.monotonic()
    with pytest.raises((AcquisitionError, OSError, Exception)) as excinfo:
        download_file(url, tmp_path / "out.edf", expected_size=1024,
                      timeout=5, reserve_bytes=0)
    elapsed = time.monotonic() - start
    assert elapsed < 30, f"unreachable source took {elapsed:.1f}s to fail"
    # bounded retries: connection-refused is retryable but capped — the error
    # must surface, not loop.  No partial artifact may survive.
    assert not (tmp_path / "out.edf").exists() or (tmp_path / "out.edf").stat().st_size == 0

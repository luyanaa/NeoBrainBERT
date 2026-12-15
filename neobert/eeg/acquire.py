"""Dataset acquisition adapters: download remote EEG corpora into a local
mirror before ingestion.

Design
------
Acquisition is **acquire-then-delegate**: an adapter's only job is to make
the remote files exist under ``mirror_dir`` exactly once, with integrity
verification; the spec then feeds the mirrored paths into the ordinary
``kind`` adapters (``mne``/``braindecode``/…) unchanged.  This keeps every
byte of format parsing in one place and makes acquisition crashes harmless —
a partially downloaded file is resumed or refetched, never parsed.

The mirror is a durable cache of raw inputs: re-runs are byte-for-byte
no-ops when the source has not changed (size + checksum verification per
file, recorded in ``acquire_state.json`` next to the mirror).  Files whose
checksum or size drifts are refetched — a silently mutated mirror is worse
than no mirror.

Adapters
--------
- ``physionet``: project files layout — fetches ``RECORDS`` (or an explicit
  file list) plus optional ``SHA256SUMS.txt`` checksums from the static
  files endpoint, e.g. I-CARE, CHB-MIT, Sleep-EDF.
- ``zenodo``: REST record API — every file of a record, MD5-verified (the
  API's native checksum), e.g. several MOABB-hosted datasets.
- ``openneuro``: public S3 bucket — whole-dataset or prefix sync of BIDS
  layouts, no credentials (``--no-sign-request`` semantics), e.g. HBN,
  LEMON, ds004504.

The acquisition report (``acquire_state.json``) carries
``download_bytes_total`` — the counter the exposure ledger defers to this
phase.
"""

from __future__ import annotations

import http.client
import re
from dataclasses import dataclass, replace
from contextlib import contextmanager
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

_CHUNK = 1 << 20
DEFAULT_TIMEOUT = 60.0
MAX_RETRIES = 4


from .cache import InfraError


class AcquisitionError(InfraError):
    """A remote artifact could not be fetched or verified."""


class CorruptRecording(AcquisitionError):
    """A remote artifact could not be fetched or verified.

    Infrastructure-class: never swallow as data quality — a half-mirror
    must kill the producer, not silently shrink the corpus.
    """

class NetworkUnavailable(AcquisitionError):
    """The transfer itself died after every retry — connectivity-class.

    Distinct from corruption or quota failures: a partitioned or degraded
    link can heal minutes later, so the producer defers the bundle to a
    later pass instead of dying. If the stream ends before the bundle is
    recovered, the unreleased-acquisition invariant still fails loudly —
    deferral never becomes silent data loss.
    """


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _urlopen(req: urllib.request.Request, timeout: float):
    """Open a URL with bounded retries on transient transport errors.

    4xx responses are permanent — retrying them just hammers the host.
    """
    last: Optional[Exception] = None
    for attempt in range(MAX_RETRIES):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as error:
            if 400 <= error.code < 500 and error.code != 429:
                raise AcquisitionError(
                    f"HTTP {error.code} for {req.full_url} (permanent)"
                ) from error
            last = error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            last = error
        time.sleep(min(2.0 ** attempt, 15.0))
    raise AcquisitionError(f"failed to fetch {req.full_url}: {last}") from last


def _disk_free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    return shutil.disk_usage(probe).free


def download_file(
    url: str,
    dest: Path,
    *,
    expected_size: Optional[int] = None,
    sha256: Optional[str] = None,
    md5: Optional[str] = None,
    expected_etag: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
    reserve_bytes: int = 256 * 1024 * 1024,
    progress=None,
    reserve=None,
    max_size=None,
    stall_timeout: float = 60.0,
    rate_warmup: float = 300.0,
    rate_floor: float = 1024.0,
) -> Dict[str, Any]:
    """Download ``url`` to ``dest`` with resume and integrity verification.

    Idempotent: a complete verified file is a zero-byte no-op.  A partial
    file resumes at its current length (HTTP Range); a file whose final
    checksum fails is deleted and refetched exactly once — persistent
    corruption raises instead of looping forever.
    Returns ``{"bytes_downloaded", "resumed", "size", "skipped"}`` — the
    caller aggregates download accounting.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def _verify_existing(path: Path) -> bool:
        if not path.exists():
            return False
        if expected_size is not None and path.stat().st_size != expected_size:
            return False
        if sha256 and _sha256_file(path) != sha256.lower():
            return False
        if md5 and _md5_file(path) != md5.lower():
            return False
        return bool(sha256 or md5 or expected_size is not None)

    part = dest.with_name(dest.name + ".part")
    validator = part.with_name(part.name + ".etag")
    if any(p.is_symlink() for p in (dest, part, validator)):
        raise AcquisitionError("symlink in download target")
    # An opaque S3 multipart ETag is a version, not a local content hash.
    if (not expected_etag or sha256 or md5) and _verify_existing(dest):
        return dict(size=dest.stat().st_size, bytes_downloaded=0, resumed=False, skipped=True)
    # Recover pre-.part mirrors only if the assembled object has a trusted hash.
    if dest.exists():
        if expected_size and dest.stat().st_size < expected_size and (md5 or sha256) and not part.exists():
            os.replace(dest, part)
        else:
            dest.unlink()
    downloaded = 0
    # Trickle-stall bounds: the default stall timeout is ~30x the wire time
    # of one chunk at dialup speed; the rate floor sits far below physionet's
    # worst healthy link so only a truly dead transfer trips it.
    stall_timeout = max(float(stall_timeout), 2.0 * timeout)
    loop_start = time.monotonic()
    for attempt in range(MAX_RETRIES):
        etag = validator.read_text() if validator.exists() else None
        if expected_etag and etag != expected_etag:
            etag = None
        offset = part.stat().st_size if part.exists() else 0
        if not (etag or md5 or sha256) or (expected_size is not None and offset >= expected_size):
            offset = 0
        headers = {"Accept-Encoding": "identity"}
        if expected_etag:
            headers["If-Match"] = expected_etag
        if offset:
            headers["Range"] = f"bytes={offset}-"
            if etag:
                headers["If-Range"] = etag
        try:
            with _urlopen(urllib.request.Request(url, headers=headers), timeout) as response:
                length = response.headers.get("Content-Length")
                length = int(length) if length is not None else None
                tag = response.headers.get("ETag", "")
                if expected_etag and tag != expected_etag:
                    raise AcquisitionError("HTTP ETag disagrees with pinned recording revision")
                if response.status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not offset or not match:
                        raise AcquisitionError("invalid HTTP Content-Range")
                    start, end, total = map(int, match.groups())
                    if (start != offset or end < start or end + 1 != total
                            or length not in (None, total - start) or (etag and tag and etag != tag)):
                        raise AcquisitionError("inconsistent Content-Range or ETag")
                    length = total - start
                elif response.status == 200:
                    offset = 0
                else:
                    raise AcquisitionError(f"unexpected HTTP status {response.status}")
                if length is None and expected_size is None and not (sha256 or md5 or response.chunked):
                    raise AcquisitionError("unframed response has no verifiable size")
                if length is not None:
                    if length < 0 or expected_size not in (None, offset + length):
                        raise AcquisitionError("HTTP size disagrees with index")
                    if max_size is not None and offset + length > max_size:
                        raise AcquisitionError("raw quota exceeded")
                    if length > _disk_free_bytes(dest.parent) - reserve_bytes:
                        raise AcquisitionError("insufficient disk for download")
                    if reserve:
                        reserve(length)
                # Truncate before writing a new validator so old bytes can never
                # be attributed to a new release on restart.
                with part.open("ab" if offset else "wb") as handle:
                    if not offset:
                        validator.unlink(missing_ok=True)
                    if tag and not tag.startswith("W/"):
                        validator.write_text(tag)
                    while True:
                        if length is None and reserve:
                            reserve(_CHUNK)
                        # Trickle-stall guard: ``response.read(N)`` loops
                        # internally on socket.recv, and every dribbled byte
                        # resets the per-recv timeout — a degraded connection
                        # can hang one file forever without ever tripping the
                        # socket timeout.  Two bounds: no single read call may
                        # exceed stall_timeout, and after rate_warmup seconds
                        # the running average must stay above rate_floor
                        # (resumed large files still get the full warmup
                        # because measured bytes start at zero each attempt).
                        read_start = time.monotonic()
                        block = response.read(_CHUNK)
                        read_elapsed = time.monotonic() - read_start
                        if not block:
                            break
                        downloaded += len(block)
                        if read_elapsed > stall_timeout:
                            raise ConnectionError(
                                f"stalled HTTP read: {read_elapsed:.1f}s for {len(block)} bytes"
                            )
                        measured_elapsed = time.monotonic() - loop_start
                        if measured_elapsed > rate_warmup and downloaded / measured_elapsed < rate_floor:
                            raise ConnectionError(
                                f"HTTP throughput {downloaded / measured_elapsed / 1024:.1f} KiB/s "
                                f"below floor after {measured_elapsed:.0f}s"
                            )
                        if progress:
                            progress(len(block))
                        if max_size is not None and handle.tell() + len(block) > max_size:
                            raise AcquisitionError("raw quota exceeded")
                        if length is None and _disk_free_bytes(dest.parent) < reserve_bytes + len(block):
                            raise AcquisitionError("insufficient disk for download")
                        handle.write(block)
                    if length is not None and handle.tell() != offset + length:
                        raise http.client.IncompleteRead(b"")
                    handle.flush()
                    os.fsync(handle.fileno())
        except (http.client.IncompleteRead, TimeoutError, ConnectionError) as error:
            if attempt + 1 == MAX_RETRIES:
                raise NetworkUnavailable(f"interrupted HTTP transfer after {MAX_RETRIES} attempts: {url}") from error
            time.sleep(2 ** attempt)
            continue
        if (expected_size is not None or sha256 or md5) and not _verify_existing(part):
            part.unlink()
            if attempt:
                raise CorruptRecording(f"integrity check failed for {url} after refetch")
            continue
        size = part.stat().st_size
        os.replace(part, dest)
        validator.unlink(missing_ok=True)
        return dict(size=size, bytes_downloaded=downloaded, resumed=bool(offset), skipped=False)
    raise AcquisitionError("download retries exhausted")


# ----------------------------------------------------------------------
# index backends: url + size + checksum per file


def physionet_index(
    project_path: str,
    *,
    records_file: str = "RECORDS",
    checksums_file: Optional[str] = "SHA256SUMS.txt",
    suffixes: Optional[Sequence[str]] = None,
    base_url: str = "https://physionet.org/files",
    timeout: float = DEFAULT_TIMEOUT,
) -> List[Dict[str, Any]]:
    """File list of a PhysioNet project directory.

    ``project_path`` is the path under the static files endpoint, e.g.
    ``"i-care/2.0/training"`` — or its parent when ``records_file`` already
    carries the subpath.  Entries: ``{relpath, url, size, sha256}``; size
    is None (PhysioNet publishes none in RECORDS) unless the server reports
    it at download time.
    """
    root = f"{base_url}/{project_path.strip('/')}"
    rec_url = f"{root}/{records_file}"
    req = urllib.request.Request(rec_url)
    with _urlopen(req, timeout) as response:
        listing = response.read().decode("utf-8", "replace")
    relpaths = [line.strip() for line in listing.splitlines() if line.strip() and not line.startswith("#")]

    checksums: Dict[str, str] = {}
    if checksums_file:
        sum_url = f"{root}/{checksums_file}"
        try:
            req = urllib.request.Request(sum_url)
            with _urlopen(req, timeout) as response:
                for line in response.read().decode("utf-8", "replace").splitlines():
                    parts = line.split()
                    if len(parts) == 2:
                        # formats: "<sha256>  <path>" possibly with a "*" marker
                        checksums[parts[1].lstrip("*")] = parts[0].lower()
        except AcquisitionError:
            log.info("no checksum file at %s; sizes-only verification", sum_url)

    entries = []
    suffixes = tuple(suffixes) if suffixes else None
    for rel in relpaths:
        if suffixes and not rel.lower().endswith(suffixes):
            continue
        entries.append({
            "relpath": rel,
            "url": f"{root}/{urllib.parse.quote(rel)}",
            "size": None,
            "sha256": checksums.get(rel),
        })
    if not entries:
        raise AcquisitionError(f"physionet index at {rec_url} matched no files")
    return entries


def zenodo_index(
    record_id: str,
    *,
    suffixes: Optional[Sequence[str]] = None,
    api_url: str = "https://zenodo.org/api",
    timeout: float = DEFAULT_TIMEOUT,
) -> List[Dict[str, Any]]:
    """File list of a Zenodo record, MD5-verified (the API's native checksum)."""
    url = f"{api_url}/records/{record_id}"
    req = urllib.request.Request(url)
    with _urlopen(req, timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    entries = []
    suffixes = tuple(suffixes) if suffixes else None
    for file_info in payload.get("files", []):
        key = file_info["key"]
        if suffixes and not key.lower().endswith(suffixes):
            continue
        checksum = file_info.get("checksum", "")
        md5 = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
        entries.append({
            "relpath": key,
            "url": file_info["links"]["self"],
            "size": int(file_info.get("size", 0)) or None,
            "md5": md5,
        })
    if not entries:
        raise AcquisitionError(f"zenodo record {record_id} matched no files")
    return entries


def openneuro_index(
    dataset_id: str,
    *,
    prefix: str = "",
    suffixes: Optional[Sequence[str]] = None,
    bucket: str = "openneuro.org",
    timeout: float = DEFAULT_TIMEOUT,
) -> List[Dict[str, Any]]:
    """File list of an OpenNeuro dataset via unsigned S3 listing.

    S3 ETags are MD5 for simple uploads (most OpenNeuro objects) — used as
    the verification checksum; multipart ETags (``-N`` suffix) cannot be
    verified that way and fall back to size-only.
    """
    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
    except ImportError as error:  # pragma: no cover - dependency guard
        raise AcquisitionError("openneuro acquisition requires boto3") from error

    client = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    entries = []
    suffixes = tuple(suffixes) if suffixes else None
    token = None
    while True:
        kwargs = {"Bucket": bucket, "Prefix": f"{dataset_id}/{prefix}".rstrip("/") + "/" if prefix else f"{dataset_id}/"}
        if token:
            kwargs["ContinuationToken"] = token
        try:
            page = client.list_objects_v2(**kwargs)
        except Exception as error:
            raise AcquisitionError(f"S3 listing failed for {dataset_id}: {error}") from error
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            rel = key[len(dataset_id) + 1:]
            if suffixes and not rel.lower().endswith(suffixes):
                continue
            etag = obj.get("ETag", "").strip('"')
            md5 = etag if etag and "-" not in etag else None
            entries.append({
                "relpath": rel,
                "url": f"https://s3.amazonaws.com/{bucket}/{urllib.parse.quote(key)}",
                "size": int(obj["Size"]),
                "md5": md5,
                "etag": f'"{etag}"' if etag else None,
            })
        if not page.get("IsTruncated"):
            break
        token = page.get("NextContinuationToken")
    if not entries:
        raise AcquisitionError(f"openneuro dataset {dataset_id} prefix {prefix!r} matched no files")
    return entries


# ----------------------------------------------------------------------
# mirror sync


def sync_mirror(
    entries: Sequence[Mapping[str, Any]],
    mirror_dir: Path,
    *,
    state_name: str = "acquire_state.json",
    timeout: float = DEFAULT_TIMEOUT,
    reserve_bytes: int = 256 * 1024 * 1024,
    max_files: Optional[int] = None,
) -> Dict[str, Any]:
    """Fetch every index entry into ``mirror_dir`` exactly once.

    The state file records per-file size+checksum evidence plus campaign
    totals (``download_bytes_total`` — the exposure-ledger counter deferred
    to acquisition).  It is rewritten atomically after every file, so a
    crash mid-campaign resumes precisely at the unfinished download.
    """
    mirror_dir = Path(mirror_dir)
    mirror_dir.mkdir(parents=True, exist_ok=True)
    state_path = mirror_dir / state_name
    state: Dict[str, Any] = {"files": {}, "download_bytes_total": 0, "version": 1}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            log.warning("corrupt %s; restarting acquisition bookkeeping", state_path)

    def _save() -> None:
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, state_path)

    selected = list(entries)[:max_files] if max_files else list(entries)
    total_bytes = 0
    fetched = 0
    for entry in selected:
        rel = str(entry["relpath"])
        # Path traversal guard: a hostile index must never write outside
        # the mirror.
        dest = (mirror_dir / rel).resolve()
        if not str(dest).startswith(str(mirror_dir.resolve()) + os.sep):
            raise AcquisitionError(f"index entry escapes mirror: {rel!r}")
        # Backfill the expected size from prior acquisition state when the
        # index carries none (e.g. PhysioNet RECORDS): a re-run then detects
        # truncation instead of trusting mere existence.
        prior = state["files"].get(rel) or {}
        expected_size = entry.get("size") or prior.get("size")
        result = download_file(
            str(entry["url"]),
            dest,
            expected_size=expected_size,
            sha256=entry.get("sha256"),
            md5=entry.get("md5"),
            timeout=timeout,
            reserve_bytes=reserve_bytes,
        )
        total_bytes += result["bytes_downloaded"]
        fetched += 0 if result["skipped"] else 1
        state["files"][rel] = {
            "size": result["size"],
            "sha256": entry.get("sha256"),
            "md5": entry.get("md5"),
            "fetched_at": time.time(),
        }
        state["download_bytes_total"] = int(state.get("download_bytes_total", 0)) + result["bytes_downloaded"]
        _save()
    return {
        "mirror_dir": str(mirror_dir),
        "files": len(selected),
        "fetched": fetched,
        "download_bytes": total_bytes,
        "download_bytes_total": int(state["download_bytes_total"]),
    }


# ----------------------------------------------------------------------
# spec-facing entry point


def _index(spec, *, reserve=None):
    def _get(key: str, default: Any = None) -> Any:
        if isinstance(spec, Mapping):
            return spec.get(key, default)
        return getattr(spec, key, default)

    acq = dict(_get("acquire") or {})
    kind = str(acq.get("kind", "")).strip().lower()
    if not kind:
        raise AcquisitionError(f"source {_get('name', '?')!r} has no acquire.kind")
    mirror = acq.get("mirror_dir")
    if not mirror:
        raise AcquisitionError("acquire.mirror_dir is required")
    timeout = float(acq.get("timeout", DEFAULT_TIMEOUT))
    suffixes = acq.get("suffixes")
    if acq.get("mode") == "streaming" and suffixes:
        suffixes = list(suffixes) + [".vmrk", ".eeg", ".fdt"]

    if kind == "physionet":
        entries = physionet_index(
            str(acq["project_path"]),
            records_file=str(acq.get("records_file", "RECORDS")),
            checksums_file=acq.get("checksums_file", "SHA256SUMS.txt"),
            suffixes=suffixes,
            base_url=str(acq.get("base_url", "https://physionet.org/files")),
            timeout=timeout,
        )
    elif kind == "zenodo":
        entries = zenodo_index(
            str(acq["record_id"]),
            suffixes=suffixes,
            api_url=str(acq.get("api_url", "https://zenodo.org/api")),
            timeout=timeout,
        )
    elif kind == "openneuro":
        entries = openneuro_index(
            str(acq["dataset_id"]),
            prefix=str(acq.get("prefix", "")),
            suffixes=suffixes,
            bucket=str(acq.get("bucket", "openneuro.org")),
            timeout=timeout,
        )
    elif kind == "http_zip":
        from .remote_zip import zip_index
        if reserve:
            reserve(int(acq["directory_bytes"]))
        entries = zip_index(acq)
    else:
        raise AcquisitionError(f"unknown acquire.kind {kind!r}")
    return entries


def acquire_source_files(spec: Any) -> List[Path]:
    """Offline mirror adapter; producers use enumerate_recordings instead."""
    entries = _index(spec)
    if any("zip_member" in e for e in entries):
        raise AcquisitionError("http_zip requires recording streaming, not a mirror")
    acq = spec["acquire"] if isinstance(spec, Mapping) else spec.acquire
    mirror = acq["mirror_dir"]
    timeout = float(acq.get("timeout", DEFAULT_TIMEOUT))

    result = sync_mirror(
        entries,
        Path(str(mirror)),
        timeout=timeout,
        reserve_bytes=int(acq.get("reserve_bytes", 256 * 1024 * 1024)),
        max_files=acq.get("max_files"),
    )
    log.info(
        "acquired %s: %d files (%d fetched this run, %.1f GiB downloaded total)",
        acq["kind"],
        result["files"],
        result["fetched"],
        result["download_bytes_total"] / 1024**3,
    )
    return sorted(
        (Path(result["mirror_dir"]) / str(e["relpath"]))
        for e in (list(entries)[: acq.get("max_files")] if acq.get("max_files") else entries)
    )


@dataclass(frozen=True)
class RecordingBundle:
    dataset_id: str
    subject_id: str
    source_key: str
    root: Path
    entries: tuple
    settings: dict
    logical_uid: str
    revision: str
    chunked: bool

    @property
    def primary(self):
        return self.root / Path(self.entries[0]["relpath"]).name

    @property
    def projected_bytes(self):
        """Uncompressed footprint the raw staging cap must admit."""
        return sum(int(entry.get("size") or 0) for entry in self.entries)

    def with_sizes(self):
        """Resolve unknown lengths only for admitted recordings on capped disks."""
        if all(e.get("size") is not None for e in self.entries):
            return self
        entries = []
        for entry in self.entries:
            if entry.get("size") is None:
                request = urllib.request.Request(
                    entry["url"], method="HEAD", headers={"Accept-Encoding": "identity"}
                )
                with _urlopen(request, float(self.settings.get("timeout", DEFAULT_TIMEOUT))) as response:
                    length = response.headers.get("Content-Length", "")
                    if not length.isdigit():
                        raise AcquisitionError(f"raw quota requires a known size: {entry['relpath']}")
                    entry = dict(entry, size=int(length))
            entries.append(entry)
        return replace(self, entries=tuple(entries))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _source_release(acq):
    return {k: acq[k] for k in ("kind", "release", "project_path", "record_id",
                                "dataset_id", "directory_sha256") if k in acq}


def _bundle_revision(entries, release):
    members = []
    for entry in entries:
        versions = {k: entry[k] for k in ("sha256", "md5", "etag") if entry.get(k)}
        if "zip_member" in entry:
            versions["crc32"] = entry["crc32"]
        if not versions:
            raise AcquisitionError(f"no publisher checksum or strong ETag for {entry['relpath']}")
        members.append((entry["relpath"], entry.get("size"), versions))
    return _digest([release, sorted(members)])


def enumerate_recordings(spec, *, reserve=None):
    """Index only. Keep primary and same-stem sidecars together before applying limits."""
    from .sources import _subject_from_path
    acq = dict(spec["acquire"])
    dataset = str(spec.get("dataset_id") or spec["name"]).lower()
    release = _source_release(acq)
    chunk = spec.get("chunk_seconds")
    if chunk is not None and not 0 <= float(spec.get("chunk_overlap_seconds", 0)) < float(chunk):
        raise AcquisitionError("require 0 <= chunk_overlap_seconds < chunk_seconds")
    entries = _index(spec, reserve=reserve)
    remote = {}
    for entry in entries:
        rel = entry["relpath"]
        if Path(rel).is_absolute() or ".." in Path(rel).parts or "\\" in rel or rel.lower() in remote:
            raise AcquisitionError(f"unsafe or duplicate recording path: {rel}")
        remote[rel.lower()] = entry
    allowed = tuple(acq.get("suffixes") or (".edf", ".bdf", ".vhdr", ".set", ".fif"))
    primaries = [k for k in remote if k.endswith(allowed) and not k.endswith((".vmrk", ".eeg", ".fdt"))]
    if not primaries:
        raise AcquisitionError(f"no matching recording for {dataset}")
    seed = str(acq.get("selection_seed", ""))
    if seed:
        primaries.sort(key=lambda k: hashlib.sha256((seed + k).encode()).digest())
    selected = 0
    subjects = acq.get("subjects")
    if subjects is not None:
        subjects = set(map(str, subjects))
    for rel in primaries:
        if acq.get("max_files") is not None and selected >= acq["max_files"]:
            break
        primary = remote[rel]
        subject = _subject_from_path(Path(primary["relpath"]), spec.get("subject_regex"), spec.get("subject_id"))
        if subjects is not None and subject not in subjects:
            continue
        members = [primary]
        for suffix in {".vhdr": [".vmrk", ".eeg"], ".set": [".fdt"]}.get(Path(rel).suffix, ()):
            companion = remote.get(str(Path(rel).with_suffix(suffix)))
            if companion:
                members.append(companion)
            elif suffix != ".fdt":
                raise AcquisitionError(f"missing {suffix} sidecar for {rel}")
        logical = _digest([dataset, primary["relpath"]])
        revision = _bundle_revision(members, release)
        uid = f"{logical}:{revision}"
        root = Path(acq["mirror_dir"]).expanduser().resolve() / ".bundles" / uid
        if root.is_symlink() or root.parent.is_symlink():
            raise AcquisitionError("symlink in managed bundle path")
        selected += 1
        yield RecordingBundle(dataset, subject, "remote:" + uid, root, tuple(members), acq,
                              "remote:" + logical, revision, chunk is not None)
    if not selected:
        raise AcquisitionError(f"no recordings selected for {dataset}")


@contextmanager
def acquire_recording(bundle, *, reserve=None, progress=None, reserve_bytes=0, max_size=None):
    """Only the producer can release managed files, after SQLite commits the recording."""
    from .remote_zip import download_member
    for e in bundle.entries:
        dst = bundle.root / Path(e["relpath"]).name
        if dst.is_symlink() or dst.with_name(dst.name + ".part").is_symlink():
            raise AcquisitionError("unsafe bundle destination")
        common = dict(timeout=float(bundle.settings.get("timeout", DEFAULT_TIMEOUT)),
                      reserve_bytes=reserve_bytes, progress=progress, reserve=reserve)
        if "zip_member" in e:
            if max_size is not None and e["size"] > max_size:
                raise AcquisitionError("raw quota exceeded")
            result = download_member(e, dst, **common)
        else:
            result = download_file(e["url"], dst, expected_size=e.get("size"),
                                   expected_etag=e.get("etag"),
                                   sha256=e.get("sha256"), md5=e.get("md5"), max_size=max_size, **common)
        if max_size is not None:
            max_size -= result["size"]
    yield bundle.primary

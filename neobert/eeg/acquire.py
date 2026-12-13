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


class AcquisitionError(RuntimeError):
    """A remote artifact could not be fetched or verified.

    Infrastructure-class: never swallow as data quality — a half-mirror
    must kill the producer, not silently shrink the corpus.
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
    timeout: float = DEFAULT_TIMEOUT,
    reserve_bytes: int = 256 * 1024 * 1024,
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
        # Every available check passed.  Verification strength depends on
        # what the index offers: checksum > size > existence (callers should
        # backfill size from prior acquisition state when the index has none,
        # so a truncated unknown-size download is still detected on re-run).
        return True

    for corruption_retry in range(2):
        if _verify_existing(dest):
            return {
                "bytes_downloaded": 0,
                "resumed": False,
                "size": dest.stat().st_size,
                "skipped": True,
            }
        if dest.exists() and expected_size is not None and dest.stat().st_size > expected_size:
            # Longer than the artifact can possibly be: never resume garbage.
            dest.unlink()

        already = dest.stat().st_size if dest.exists() else 0
        if expected_size is not None and already == expected_size:
            # Size is right but the checksum failed: refetch from zero —
            # a partial-tail resume cannot fix a corrupt middle.
            dest.unlink()
            already = 0

        headers = {}
        if already:
            headers["Range"] = f"bytes={already}-"
        req = urllib.request.Request(url, headers=headers)
        downloaded = 0
        free = _disk_free_bytes(dest.parent)
        if expected_size is not None and expected_size - already > free - reserve_bytes:
            raise AcquisitionError(
                f"insufficient disk for {url}: need {expected_size - already}, "
                f"have {free - reserve_bytes} above reserve"
            )
        with _urlopen(req, timeout) as response:
            # A 200 to a Range request means the server ignored the range —
            # restart from zero rather than append a second copy.
            status = getattr(response, "status", 200)
            mode = "ab" if (already and status == 206) else "wb"
            if already and status != 206:
                already = 0
            with open(dest, mode) as handle:
                while True:
                    block = response.read(_CHUNK)
                    if not block:
                        break
                    handle.write(block)
                    downloaded += len(block)
        total = already + downloaded

        ok = expected_size is None or total == expected_size
        checksum_ok = True
        if ok and sha256:
            checksum_ok = _sha256_file(dest) == sha256.lower()
        if ok and checksum_ok and md5:
            checksum_ok = _md5_file(dest) == md5.lower()
        if ok and checksum_ok:
            return {
                "bytes_downloaded": downloaded,
                "resumed": bool(already),
                "size": total,
                "skipped": False,
            }
        # Verification failed: a partial download resumes next pass; a
        # corrupt full download is deleted so the retry starts clean.
        if expected_size is not None and total == expected_size and not checksum_ok:
            dest.unlink(missing_ok=True)
        if corruption_retry == 1:
            raise AcquisitionError(
                f"integrity check failed for {url} after refetch "
                f"(size {total}, expected {expected_size})"
            )
    raise AcquisitionError(f"unreachable download state for {url}")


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
                "url": f"https://{bucket}.s3.amazonaws.com/{urllib.parse.quote(key)}",
                "size": int(obj["Size"]),
                "md5": md5,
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


def acquire_source_files(spec: Any) -> List[Path]:
    """Run the acquisition step for one source spec; return mirrored paths.

    Spec keys (acquisition section):
      acquire.kind: physionet | zenodo | openneuro
      acquire.mirror_dir: local mirror root (required)
      physionet: acquire.project_path, acquire.records_file, acquire.base_url
      zenodo:    acquire.record_id
      openneuro: acquire.dataset_id, acquire.prefix, acquire.bucket
      common:    acquire.suffixes, acquire.max_files, acquire.timeout
    """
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
    else:
        raise AcquisitionError(f"unknown acquire.kind {kind!r}")

    result = sync_mirror(
        entries,
        Path(str(mirror)),
        timeout=timeout,
        reserve_bytes=int(acq.get("reserve_bytes", 256 * 1024 * 1024)),
        max_files=acq.get("max_files"),
    )
    log.info(
        "acquired %s: %d files (%d fetched this run, %.1f GiB downloaded total)",
        _get("name", kind),
        result["files"],
        result["fetched"],
        result["download_bytes_total"] / 1024**3,
    )
    return sorted(
        (Path(result["mirror_dir"]) / str(e["relpath"]))
        for e in (list(entries)[: acq.get("max_files")] if acq.get("max_files") else entries)
    )

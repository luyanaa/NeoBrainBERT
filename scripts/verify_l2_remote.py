#!/usr/bin/env python3
"""Remotely verify an uploaded L2 archive and optionally prune old local L2 bundles.

Verification is manifest-last and fail-closed:

1. Pin the current ModelScope revision (``get_valid_revision_detail`` / branch
   detail ``Sha``).  If no immutable revision can be obtained, list the tree
   before and after all downloads and fail if the fingerprint drifted.
2. Compare the remote file tree under ``--path-in-repo`` with the local
   ``SHA256SUMS`` and verify ``ARCHIVE_COMMITTED.json``,
   ``SHA256SUMS``, ``archive_manifest.json`` and selected representative files
   (checkpoint marker/state, snapshot build_meta, validation/train manifests).
   The SQLite cache is compared against the remote list Sha256 when the API
   provides it, otherwise it is downloaded and hashed.
3. Write a proof receipt outside the immutable archive to
   ``<retention-parent>/.verified/<label>.json``.
4. With ``--keep-local1`` and ``--prune``, delete only older local directories
   whose ``archive_manifest.json`` exists and whose verification receipt matches
   their current ``SHA256SUMS``.  Unverified directories, test directories,
   symlinks and the current candidate are never deleted.  The default is dry-run.

ModelScope credentials are read only from ``MODELSCOPE_API_TOKEN`` or
``MS_TOKEN``; the token is never written or printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_REPO_ID = "luyanaa/NeoBrainBERT"
DEFAULT_REMOTE_REF = "master"
MARKER_NAME = "ARCHIVE_COMMITTED.json"
SUMS_NAME = "SHA256SUMS"
MANIFEST_NAME = "archive_manifest.json"
RECEIPTS_DIRNAME = ".verified"
DB_RELPATH = "cache/cache_state.db"
CHECKPOINT_COMMITTED = "checkpoint/COMMITTED"
CHECKPOINT_STATE = "checkpoint/trainer_state.json"

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX_REV_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_LABEL_TOKEN_RE = re.compile(r"_(\d+)M$")

Downloader = Callable[[str, str, Optional[str], Path], Path]


class L2VerifyError(RuntimeError):
    """Remote verification or local retention failed closed."""


class RemoteDriftError(L2VerifyError):
    """Remote tree changed while verifying without an immutable revision."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now_utc8() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() + 8 * 3600)) + "+08:00"


def _safe_label(value: Any) -> str:
    if not isinstance(value, str) or not _SAFE_LABEL_RE.fullmatch(value):
        raise L2VerifyError(f"unsafe archive label: {value!r}")
    return value


def _safe_relpath(value: Any, *, what: str = "path") -> str:
    if not isinstance(value, str) or not value:
        raise L2VerifyError(f"unsafe {what}: {value!r}")
    if "\x00" in value or "\\" in value or value.startswith("/") or value.endswith("/"):
        raise L2VerifyError(f"unsafe {what}: {value!r}")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise L2VerifyError(f"unsafe {what}: {value!r}")
    return value


def _safe_component(value: Any, *, what: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in (".", "..")
        or "/" in value
        or "\\" in value
        or "\x00" in value
    ):
        raise L2VerifyError(f"unsafe {what}: {value!r}")
    return value


def _parse_sha256sums_bytes(data: bytes) -> Dict[str, str]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise L2VerifyError("SHA256SUMS is not valid UTF-8") from exc
    sums: Dict[str, str] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line:
            continue
        digest, sep, rel = line.partition("  ")
        if not sep or not _HEX64_RE.fullmatch(digest):
            raise L2VerifyError(f"invalid SHA256SUMS line {lineno}")
        rel = _safe_relpath(rel, what="SHA256SUMS path")
        if rel in (SUMS_NAME, MARKER_NAME):
            raise L2VerifyError(f"unexpected SHA256SUMS entry: {rel}")
        if rel in sums:
            raise L2VerifyError(f"duplicate SHA256SUMS entry: {rel}")
        sums[rel] = digest
    if not sums:
        raise L2VerifyError("SHA256SUMS is empty")
    return sums


def _parse_json_bytes(data: bytes, what: str) -> Any:
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise L2VerifyError(f"invalid JSON in {what}") from exc


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _manifest_step_token(manifest: Mapping[str, Any], label: str) -> Tuple[Optional[int], Optional[int]]:
    step = _as_int(manifest.get("step"))
    token: Optional[int] = None
    for key in (
        "token",
        "tokens",
        "valid_tokens",
        "total_tokens",
        "fresh_valid_tokens",
        "seen_tokens",
        "tokens_seen",
    ):
        if key in manifest:
            token = _as_int(manifest.get(key))
            if token is not None:
                break
    if step is None and token is None:
        match = _LABEL_TOKEN_RE.search(label)
        if match:
            token = int(match.group(1)) * 1_000_000
    return step, token


def _resolve_token() -> Optional[str]:
    return (
        os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
        or os.environ.get("MS_TOKEN", "").strip()
        or None
    )


def _make_default_api() -> Tuple[Any, Optional[str]]:
    token = _resolve_token()
    try:
        from modelscope.hub.api import HubApi  # local import: keep CLI startup light
    except Exception as exc:  # pragma: no cover - depends on host install
        raise L2VerifyError("ModelScope SDK is not installed") from exc
    try:
        api = HubApi()
        if token:
            login = getattr(api, "login", None)
            if callable(login):
                login(token)
    except Exception as exc:  # pragma: no cover - auth failure
        raise L2VerifyError(f"ModelScope authentication failed: {type(exc).__name__}") from exc
    return api, token


def _make_default_downloader(token: Optional[str]) -> Downloader:
    def download(repo_id: str, file_path: str, revision: Optional[str], dest_dir: Path) -> Path:
        try:
            from modelscope.hub.file_download import model_file_download
        except Exception as exc:  # pragma: no cover - depends on host install
            raise L2VerifyError("ModelScope SDK is not installed") from exc
        dest_dir.mkdir(parents=True, exist_ok=True)
        kwargs: Dict[str, Any] = {"local_dir": str(dest_dir)}
        if token:
            kwargs["token"] = token
        try:
            result = model_file_download(
                model_id=repo_id,
                file_path=file_path,
                revision=revision,
                **kwargs,
            )
        except Exception as exc:
            raise L2VerifyError(
                f"remote download failed for {file_path}: {type(exc).__name__}"
            ) from exc
        return Path(result)

    return download


def _immutable_revision(value: Any) -> Optional[str]:
    if isinstance(value, str) and _HEX_REV_RE.fullmatch(value.strip()):
        return value.strip()
    return None


def _extract_revision_from_payload(payload: Any) -> Optional[str]:
    holders: List[Mapping[str, Any]] = []
    if isinstance(payload, Mapping):
        holders.append(payload)
        for key in ("Data", "data"):
            nested = payload.get(key)
            if isinstance(nested, Mapping):
                holders.append(nested)
    for holder in holders:
        for key in ("Sha", "sha", "CommitId", "commit_id"):
            rev = _immutable_revision(holder.get(key))
            if rev:
                return rev
        for key in ("Revision", "revision"):
            rev = _immutable_revision(holder.get(key))
            if rev:
                return rev
    return None


def _resolve_pinned_revision(api: Any, repo_id: str) -> Optional[str]:
    detail_fn = getattr(api, "get_valid_revision_detail", None)
    if callable(detail_fn):
        try:
            payload = detail_fn(repo_id)
        except TypeError:
            try:
                payload = detail_fn(model_id=repo_id)
            except Exception:
                payload = None
        except Exception:
            payload = None
        rev = _extract_revision_from_payload(payload)
        if rev:
            return rev

    branch_fn = getattr(api, "get_model_branches_and_tags_details", None)
    if callable(branch_fn):
        try:
            result = branch_fn(repo_id)
        except Exception:
            result = None
        branches = result[0] if isinstance(result, tuple) and result else None
        if isinstance(branches, list):
            ordered = sorted(
                (b for b in branches if isinstance(b, Mapping)),
                key=lambda b: 0 if str(b.get("Revision") or b.get("revision")) == DEFAULT_REMOTE_REF else 1,
            )
            for branch in ordered:
                rev = _extract_revision_from_payload(branch)
                if rev:
                    return rev
    return None


def _entry_path(entry: Mapping[str, Any]) -> Optional[str]:
    for key in ("Path", "path", "Name", "name"):
        value = entry.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _entry_size(entry: Mapping[str, Any]) -> Optional[int]:
    for key in ("Size", "size"):
        if key in entry and entry[key] is not None:
            value = _as_int(entry[key])
            if value is None or value < 0:
                raise L2VerifyError(f"invalid remote size for {_entry_path(entry)!r}")
            return value
    return None


def _entry_sha256(entry: Mapping[str, Any]) -> Optional[str]:
    for key in ("Sha256", "sha256", "sha256sum"):
        value = entry.get(key)
        if isinstance(value, str) and _HEX64_RE.fullmatch(value.strip().lower()):
            return value.strip().lower()
    return None


def _raw_list_files(api: Any, repo_id: str, prefix: str, revision: Optional[str]) -> List[Mapping[str, Any]]:
    fn = getattr(api, "get_model_files", None)
    if not callable(fn):
        raise L2VerifyError("ModelScope API does not expose get_model_files")
    try:
        try:
            raw = fn(model_id=repo_id, revision=revision, root=prefix, recursive=True)
        except TypeError:
            raw = fn(model_id=repo_id, revision=revision, recursive=True)
    except Exception as exc:
        raise L2VerifyError(
            f"failed to list remote files: {type(exc).__name__}"
        ) from exc
    if not isinstance(raw, list):
        raise L2VerifyError("remote file listing is not a list")
    return [entry for entry in raw if isinstance(entry, Mapping)]


def _normalize_listing(
    entries: List[Mapping[str, Any]],
    prefix: str,
) -> Dict[str, Dict[str, Any]]:
    paths: List[Tuple[str, Mapping[str, Any]]] = []
    for entry in entries:
        path = _entry_path(entry)
        if path:
            paths.append((path.lstrip("/"), entry))
    prefix_present = any(p == prefix or p.startswith(prefix + "/") for p, _ in paths)
    listing: Dict[str, Dict[str, Any]] = {}
    for path, entry in paths:
        kind = str(entry.get("Type") or entry.get("type") or "").lower()
        if kind in ("tree", "dir", "directory", "folder"):
            continue
        if prefix and path == prefix:
            continue
        if prefix and path.startswith(prefix + "/"):
            rel = path[len(prefix) + 1 :]
        elif prefix and not prefix_present:
            rel = path
        else:
            # Listing outside the requested prefix is not part of this archive.
            continue
        rel = _safe_relpath(rel, what="remote path")
        if rel in listing:
            raise L2VerifyError(f"duplicate remote file path: {rel}")
        listing[rel] = {"size": _entry_size(entry), "sha256": _entry_sha256(entry)}
    return listing


def _filter_directory_placeholders(
    listing: Dict[str, Dict[str, Any]],
    expected: set,
) -> Dict[str, Dict[str, Any]]:
    expected_prefixes = set()
    for rel in expected:
        parts = rel.split("/")
        for idx in range(1, len(parts)):
            expected_prefixes.add("/".join(parts[:idx]))
    result: Dict[str, Dict[str, Any]] = {}
    for rel, meta in listing.items():
        if rel in expected:
            result[rel] = meta
            continue
        if rel in expected_prefixes and meta.get("size") in (0, None):
            continue  # ModelScope tree entry for a directory
        result[rel] = meta
    return result


def _fingerprint_tree(listing: Mapping[str, Mapping[str, Any]]) -> str:
    canonical = [
        [rel, meta.get("size"), meta.get("sha256")]
        for rel, meta in sorted(listing.items())
    ]
    return _sha256_bytes(json.dumps(canonical, separators=(",", ":")).encode("utf-8"))


def _list_remote_tree(
    api: Any,
    repo_id: str,
    prefix: str,
    revision: Optional[str],
    expected: set,
) -> Dict[str, Dict[str, Any]]:
    raw = _raw_list_files(api, repo_id, prefix, revision)
    listing = _normalize_listing(raw, prefix)
    return _filter_directory_placeholders(listing, expected)


def _check_remote_tree(
    remote_map: Mapping[str, Mapping[str, Any]],
    expected: set,
    local_sums: Mapping[str, str],
    local_sums_digest: str,
    archive_dir: Path,
) -> None:
    remote_paths = set(remote_map)
    missing = sorted(expected - remote_paths)
    extra = sorted(remote_paths - expected)
    if missing:
        raise L2VerifyError(f"remote archive is missing files: {missing[:5]}")
    if extra:
        raise L2VerifyError(f"remote archive has unexpected files: {extra[:5]}")
    for rel in sorted(expected):
        meta = remote_map[rel]
        size = meta.get("size")
        if size is not None:
            if rel == MARKER_NAME:
                local_size = None
            else:
                local_path = archive_dir / rel
                if not local_path.is_file():
                    raise L2VerifyError(f"missing local archived file: {rel}")
                local_size = local_path.stat().st_size
            if local_size is not None and int(size) != local_size:
                raise L2VerifyError(
                    f"remote size mismatch for {rel}: {size} != {local_size}"
                )
        listed_sha = meta.get("sha256")
        if listed_sha:
            if rel in local_sums:
                expected_sha = local_sums[rel]
            elif rel == SUMS_NAME:
                expected_sha = local_sums_digest
            else:
                expected_sha = None
            if expected_sha and listed_sha.lower() != expected_sha:
                raise L2VerifyError(f"remote listing Sha256 mismatch for {rel}")


def _download_into(
    downloader: Downloader,
    repo_id: str,
    prefix: str,
    rel: str,
    revision: Optional[str],
    staging_dir: Path,
) -> Path:
    rel = _safe_relpath(rel, what="download path")
    remote_path = f"{prefix}/{rel}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = downloader(repo_id, remote_path, revision, staging_dir)
    except L2VerifyError:
        raise
    except Exception as exc:
        raise L2VerifyError(
            f"remote download failed for {rel}: {type(exc).__name__}"
        ) from exc
    path = Path(result)
    if not path.is_file():
        raise L2VerifyError(f"downloader returned missing file for {rel}")
    staging_real = os.path.realpath(staging_dir)
    path_real = os.path.realpath(path)
    try:
        inside = os.path.commonpath([staging_real, path_real]) == staging_real
    except ValueError:
        inside = False
    if not inside:
        raise L2VerifyError(f"downloader returned a path outside staging dir for {rel}")
    return path


def _local_file_digest(archive_dir: Path, rel: str, expected: str) -> Tuple[str, int]:
    path = archive_dir / rel
    if not path.is_file() or path.is_symlink():
        raise L2VerifyError(f"local archived file missing or symlink: {rel}")
    digest = _sha256_file(path)
    if digest != expected:
        raise L2VerifyError(f"local archived file does not match SHA256SUMS: {rel}")
    return digest, path.stat().st_size


def _load_local_archive(archive_dir: Path) -> Dict[str, Any]:
    if not archive_dir.exists() or not archive_dir.is_dir() or archive_dir.is_symlink():
        raise L2VerifyError(f"archive-dir must be a real directory: {archive_dir}")
    label = _safe_label(archive_dir.name)
    sums_path = archive_dir / SUMS_NAME
    manifest_path = archive_dir / MANIFEST_NAME
    for path in (sums_path, manifest_path):
        if not path.is_file() or path.is_symlink():
            raise L2VerifyError(f"missing or symlinked local archive file: {path.name}")
    sums_bytes = sums_path.read_bytes()
    sums_digest = _sha256_bytes(sums_bytes)
    sums = _parse_sha256sums_bytes(sums_bytes)
    manifest_bytes = manifest_path.read_bytes()
    manifest_digest = _sha256_bytes(manifest_bytes)
    if MANIFEST_NAME not in sums:
        raise L2VerifyError("SHA256SUMS does not cover archive_manifest.json")
    if sums[MANIFEST_NAME] != manifest_digest:
        raise L2VerifyError("local archive_manifest.json does not match SHA256SUMS")
    manifest = _parse_json_bytes(manifest_bytes, MANIFEST_NAME)
    if not isinstance(manifest, Mapping):
        raise L2VerifyError("archive_manifest.json must be an object")
    if "label" in manifest and str(manifest.get("label")) != label:
        raise L2VerifyError("archive_manifest label does not match archive directory name")
    _validate_manifest(manifest)
    for rel in sums:
        if not (archive_dir / rel).is_file():
            raise L2VerifyError(f"missing local archived file: {rel}")
    return {
        "label": label,
        "sums": sums,
        "sums_digest": sums_digest,
        "manifest": manifest,
        "manifest_digest": manifest_digest,
    }


def _validate_manifest(manifest: Mapping[str, Any]) -> None:
    if "snapshot_pin_id" in manifest and manifest.get("snapshot_pin_id") is not None:
        _safe_component(str(manifest.get("snapshot_pin_id")), what="snapshot_pin_id")
    store_files = manifest.get("store_files", [])
    if store_files is None:
        store_files = []
    if not isinstance(store_files, list):
        raise L2VerifyError("archive_manifest store_files must be a list")
    for rel in store_files:
        _safe_relpath(rel, what="store_files path")


def _select_store_manifest_relpaths(store_files: List[str]) -> List[str]:
    candidates: List[str] = []
    for rel in store_files:
        safe = _safe_relpath(rel, what="store_files path")
        base = safe.rsplit("/", 1)[-1].lower()
        if base.endswith((".man", ".manifest", ".json", ".jsonl")) or "manifest" in base:
            candidates.append(safe)
    candidates = sorted(set(candidates))
    picks: List[str] = []
    val = next((rel for rel in candidates if "val" in rel.lower()), None)
    train = next((rel for rel in candidates if "train" in rel.lower()), None)
    for rel in (val, train):
        if rel and rel not in picks:
            picks.append(rel)
    for rel in candidates:
        if len(picks) >= 2:
            break
        if rel not in picks:
            picks.append(rel)
    return picks[:2]


def _verify_and_spotcheck(
    *,
    archive_dir: Path,
    staging: Path,
    repo_id: str,
    prefix: str,
    download_revision: Optional[str],
    remote_map: Mapping[str, Mapping[str, Any]],
    local_sums: Mapping[str, str],
    local_sums_digest: str,
    local_manifest: Mapping[str, Any],
    downloader: Downloader,
) -> Dict[str, Any]:
    marker_path = _download_into(
        downloader, repo_id, prefix, MARKER_NAME, download_revision, staging
    )
    marker_bytes = marker_path.read_bytes()
    marker_digest = _sha256_bytes(marker_bytes)
    marker_list_sha = remote_map[MARKER_NAME].get("sha256")
    if marker_list_sha and marker_list_sha.lower() != marker_digest:
        raise L2VerifyError("remote ARCHIVE_COMMITTED.json listing Sha256 mismatch")
    marker = _parse_json_bytes(marker_bytes, MARKER_NAME)
    if not isinstance(marker, Mapping):
        raise L2VerifyError("ARCHIVE_COMMITTED.json must be an object")
    marker_sums_sha = marker.get("sha256sums_sha256")
    if not isinstance(marker_sums_sha, str) or not _HEX64_RE.fullmatch(marker_sums_sha.lower()):
        raise L2VerifyError("ARCHIVE_COMMITTED.json has invalid sha256sums_sha256")
    marker_sums_sha = marker_sums_sha.lower()
    if marker_sums_sha != local_sums_digest:
        raise L2VerifyError("marker sha256sums_sha256 does not match local SHA256SUMS")
    if "archive" in marker and str(marker["archive"]) != archive_dir.name:
        raise L2VerifyError("ARCHIVE_COMMITTED.json archive does not match local archive label")

    sums_path = _download_into(
        downloader, repo_id, prefix, SUMS_NAME, download_revision, staging
    )
    remote_sums_bytes = sums_path.read_bytes()
    remote_sums_digest = _sha256_bytes(remote_sums_bytes)
    if remote_sums_digest != local_sums_digest:
        raise L2VerifyError("downloaded SHA256SUMS does not match local SHA256SUMS")
    if remote_sums_digest != marker_sums_sha:
        raise L2VerifyError("marker sha256sums_sha256 does not match downloaded SHA256SUMS")
    remote_sums = _parse_sha256sums_bytes(remote_sums_bytes)
    if remote_sums != local_sums:
        raise L2VerifyError("downloaded SHA256SUMS entries differ from local SHA256SUMS")

    manifest_path = _download_into(
        downloader, repo_id, prefix, MANIFEST_NAME, download_revision, staging
    )
    manifest_bytes = manifest_path.read_bytes()
    manifest_digest = _sha256_bytes(manifest_bytes)
    if manifest_digest != local_sums[MANIFEST_NAME]:
        raise L2VerifyError("downloaded archive_manifest.json does not match SHA256SUMS")
    manifest = _parse_json_bytes(manifest_bytes, MANIFEST_NAME)
    if not isinstance(manifest, Mapping) or dict(manifest) != dict(local_manifest):
        raise L2VerifyError("downloaded archive_manifest.json differs from local manifest")

    required_small: List[str] = [CHECKPOINT_COMMITTED, CHECKPOINT_STATE]
    pin_id = manifest.get("snapshot_pin_id")
    if pin_id is not None:
        pin_id = _safe_component(str(pin_id), what="snapshot_pin_id")
        required_small.append(f"cache/snapshots/{pin_id}/build_meta.json")
    store_files = manifest.get("store_files") or []
    for rel in store_files:
        safe = _safe_relpath(rel, what="store_files path")
        if f"cache/store/{safe}" not in local_sums:
            raise L2VerifyError(
                f"archive manifest store file missing from SHA256SUMS: cache/store/{safe}"
            )
    selected_manifests = _select_store_manifest_relpaths(store_files)
    required_small.extend(
        f"cache/store/{rel}" for rel in selected_manifests if f"cache/store/{rel}" not in required_small
    )

    spotchecked: List[Dict[str, Any]] = []
    for rel in dict.fromkeys(required_small):
        _safe_relpath(rel, what="representative file")
        if rel not in local_sums:
            raise L2VerifyError(f"representative file not covered by SHA256SUMS: {rel}")
        if rel not in remote_map:
            raise L2VerifyError(f"representative file missing remotely: {rel}")
        expected = local_sums[rel]
        _local_file_digest(archive_dir, rel, expected)
        path = _download_into(
            downloader, repo_id, prefix, rel, download_revision, staging / "spotcheck"
        )
        got = _sha256_file(path)
        if got != expected:
            raise L2VerifyError(f"remote file SHA-256 mismatch: {rel}")
        spotchecked.append(
            {
                "path": rel,
                "sha256": got,
                "size": path.stat().st_size,
                "verified_via": "download",
            }
        )

    if DB_RELPATH not in local_sums:
        raise L2VerifyError("cache/cache_state.db is not covered by SHA256SUMS")
    if DB_RELPATH not in remote_map:
        raise L2VerifyError("cache/cache_state.db missing remotely")
    db_expected = local_sums[DB_RELPATH]
    db_digest, db_size = _local_file_digest(archive_dir, DB_RELPATH, db_expected)
    db_list_sha = remote_map[DB_RELPATH].get("sha256")
    if db_list_sha:
        if db_list_sha.lower() != db_digest:
            raise L2VerifyError("remote listing Sha256 mismatch for cache/cache_state.db")
        spotchecked.append(
            {
                "path": DB_RELPATH,
                "sha256": db_digest,
                "size": db_size,
                "verified_via": "remote_list_sha256",
            }
        )
    else:
        path = _download_into(
            downloader, repo_id, prefix, DB_RELPATH, download_revision, staging / "spotcheck"
        )
        got = _sha256_file(path)
        if got != db_expected:
            raise L2VerifyError(f"remote file SHA-256 mismatch: {DB_RELPATH}")
        spotchecked.append(
            {
                "path": DB_RELPATH,
                "sha256": got,
                "size": path.stat().st_size,
                "verified_via": "download",
            }
        )

    return {
        "marker": marker,
        "marker_sha256": marker_digest,
        "spotchecked": spotchecked,
    }


def _write_receipt(receipts_dir: Path, label: str, proof: Mapping[str, Any]) -> Path:
    if receipts_dir.is_symlink():
        raise L2VerifyError(f"refusing to write through symlinked receipt dir: {receipts_dir}")
    receipts_dir.mkdir(parents=True, exist_ok=True)
    if not receipts_dir.is_dir():
        raise L2VerifyError(f"receipt dir is not a directory: {receipts_dir}")
    receipt_path = receipts_dir / f"{label}.json"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{label}.", suffix=".tmp", dir=str(receipts_dir)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(proof), handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, receipt_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return receipt_path


def _read_receipt(receipt_path: Path) -> Optional[Dict[str, Any]]:
    if receipt_path.is_symlink() or not receipt_path.is_file():
        return None
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _verified_candidate_info(
    archive_path: Path,
    receipts_dir: Path,
    name: str,
) -> Optional[Dict[str, Any]]:
    if archive_path.is_symlink() or not archive_path.is_dir():
        return None
    manifest_path = archive_path / MANIFEST_NAME
    sums_path = archive_path / SUMS_NAME
    if (
        manifest_path.is_symlink()
        or not manifest_path.is_file()
        or sums_path.is_symlink()
        or not sums_path.is_file()
    ):
        return None
    receipt = _read_receipt(receipts_dir / f"{name}.json")
    if receipt is None:
        return None
    try:
        sums_bytes = sums_path.read_bytes()
        sums_digest = _sha256_bytes(sums_bytes)
        sums = _parse_sha256sums_bytes(sums_bytes)
        manifest_bytes = manifest_path.read_bytes()
        manifest_digest = _sha256_bytes(manifest_bytes)
        if sums.get(MANIFEST_NAME) != manifest_digest:
            return None
        if receipt.get("sha256sums_sha256") != sums_digest:
            return None
        receipt_manifest = receipt.get("archive_manifest_sha256")
        if receipt_manifest is not None and receipt_manifest != manifest_digest:
            return None
        if "label" in receipt and str(receipt.get("label")) != name:
            return None
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if not isinstance(manifest, dict):
            return None
        manifest_label = manifest.get("label")
        if manifest_label is not None and str(manifest_label) != name:
            return None
        step, token = _manifest_step_token(manifest, name)
    except Exception:
        return None
    return {
        "name": name,
        "path": archive_path,
        "receipt": receipt,
        "sums_sha256": sums_digest,
        "manifest_sha256": manifest_digest,
        "step": step,
        "token": token,
    }


def plan_local_retention(
    retention_parent: Path,
    *,
    current_archive: Path,
    keep: int = 1,
) -> Dict[str, Any]:
    """Plan which local L2 directories are safe to prune.

    Only real directories with a valid ``archive_manifest.json``, a matching
    ``SHA256SUMS`` and a matching receipt under ``.verified`` are candidates.
    The newest verified bundle by ``archive_manifest.step`` / token is kept,
    together with the current candidate.  Nothing is deleted here.
    """
    retention_parent = Path(retention_parent)
    if retention_parent.is_symlink() or not retention_parent.is_dir():
        raise L2VerifyError(f"retention-parent must be a real directory: {retention_parent}")
    receipts_dir = retention_parent / RECEIPTS_DIRNAME
    verified: List[Dict[str, Any]] = []
    retained_unverified: List[str] = []
    skipped_symlinks: List[str] = []
    skipped_test: List[str] = []
    current_abs = os.path.abspath(current_archive)
    try:
        current_real = os.path.realpath(current_archive)
    except OSError:
        current_real = current_abs
    with os.scandir(retention_parent) as scan:
        entries = sorted(list(scan), key=lambda e: e.name)
    for entry in entries:
        name = entry.name
        if name == RECEIPTS_DIRNAME or name.startswith("."):
            continue
        path = retention_parent / name
        try:
            if entry.is_symlink():
                skipped_symlinks.append(name)
                continue
            if not entry.is_dir(follow_symlinks=False):
                continue
        except OSError:
            retained_unverified.append(name)
            continue
        if "test" in name.lower():
            skipped_test.append(name)
            continue
        info = _verified_candidate_info(path, receipts_dir, name)
        if info is None:
            retained_unverified.append(name)
            continue
        verified.append(info)

    verified.sort(
        key=lambda item: (
            item["step"] if item["step"] is not None else -1,
            item["token"] if item["token"] is not None else -1,
            item["name"],
        ),
        reverse=True,
    )
    keep_names = {
        item["name"]
        for item in verified[: max(1, int(keep))]
    }
    for item in verified:
        item_abs = os.path.abspath(item["path"])
        try:
            item_real = os.path.realpath(item["path"])
        except OSError:
            item_real = item_abs
        if item_abs == current_abs or item_real == current_real or item["name"] == current_archive.name:
            keep_names.add(item["name"])
    to_delete = [item for item in verified if item["name"] not in keep_names]
    keep_items = [item for item in verified if item["name"] in keep_names]
    return {
        "keep": [item["name"] for item in keep_items],
        "delete": [item["name"] for item in to_delete],
        "delete_info": {item["name"]: item["sums_sha256"] for item in to_delete},
        "retained_unverified": retained_unverified,
        "skipped_symlinks": skipped_symlinks,
        "skipped_test_dirs": skipped_test,
    }


def prune_verified_archives(
    retention_parent: Path,
    plan: Mapping[str, Any],
) -> List[str]:
    """Delete only the verified directories selected by ``plan_local_retention``."""
    retention_parent = Path(retention_parent)
    receipts_dir = retention_parent / RECEIPTS_DIRNAME
    deleted: List[str] = []
    for name in list(plan.get("delete", [])):
        name = _safe_component(name, what="retention directory name")
        target = retention_parent / name
        if target.is_symlink() or not target.is_dir():
            continue
        info = _verified_candidate_info(target, receipts_dir, name)
        if info is None:
            continue
        expected_sums = plan.get("delete_info", {}).get(name)
        if expected_sums is not None and info["sums_sha256"] != expected_sums:
            continue
        shutil.rmtree(target)
        deleted.append(name)
    return deleted


def verify_l2_remote(
    archive_dir: Path,
    *,
    repo_id: str = DEFAULT_REPO_ID,
    path_in_repo: str,
    retention_parent: Optional[Path] = None,
    keep_local1: bool = False,
    prune: bool = False,
    api: Any = None,
    downloader: Optional[Downloader] = None,
) -> Dict[str, Any]:
    """Verify an uploaded L2 bundle remotely and enforce local keep-latest-one.

    ``prune`` defaults to False (dry-run).  Passing ``prune=True`` requires
    ``keep_local1=True`` and ``retention_parent``; deletion happens only after
    all remote checks pass and the proof receipt is written.
    """
    archive_dir = Path(archive_dir)
    if prune and not keep_local1:
        raise L2VerifyError("--prune requires explicit --keep-local1")
    retention_root = (
        Path(retention_parent) if retention_parent is not None else archive_dir.parent
    )
    if retention_root.is_symlink() or not retention_root.is_dir():
        raise L2VerifyError(
            f"retention-parent must be a real directory: {retention_root}"
        )
    prefix = _safe_relpath(str(path_in_repo).strip("/"), what="path-in-repo")

    local = _load_local_archive(archive_dir)
    local_sums: Dict[str, str] = local["sums"]
    local_sums_digest: str = local["sums_digest"]
    local_manifest: Mapping[str, Any] = local["manifest"]
    expected_remote = set(local_sums) | {SUMS_NAME, MARKER_NAME}

    token: Optional[str] = None
    if api is None:
        api, token = _make_default_api()
    if downloader is None:
        if token is None:
            token = _resolve_token()
        downloader = _make_default_downloader(token)

    pinned_revision = _resolve_pinned_revision(api, repo_id)
    download_revision = pinned_revision or DEFAULT_REMOTE_REF

    remote_map = _list_remote_tree(
        api, repo_id, prefix, download_revision, expected_remote
    )
    _check_remote_tree(
        remote_map, expected_remote, local_sums, local_sums_digest, archive_dir
    )
    fingerprint_before = _fingerprint_tree(remote_map)

    with tempfile.TemporaryDirectory(prefix="l2-remote-verify-") as tmp:
        staging = Path(tmp)
        core = _verify_and_spotcheck(
            archive_dir=archive_dir,
            staging=staging,
            repo_id=repo_id,
            prefix=prefix,
            download_revision=download_revision,
            remote_map=remote_map,
            local_sums=local_sums,
            local_sums_digest=local_sums_digest,
            local_manifest=local_manifest,
            downloader=downloader,
        )

    if pinned_revision is None:
        second_map = _list_remote_tree(
            api, repo_id, prefix, DEFAULT_REMOTE_REF, expected_remote
        )
        second_fp = _fingerprint_tree(second_map)
        if second_fp != fingerprint_before or second_map != remote_map:
            raise RemoteDriftError(
                "remote tree changed during verification without an immutable revision; retry"
            )
        fingerprint_after = second_fp
    else:
        fingerprint_after = fingerprint_before

    step, token_count = _manifest_step_token(local_manifest, local["label"])
    proof: Dict[str, Any] = {
        "version": 1,
        "label": local["label"],
        "verified_utc8": _now_utc8(),
        "repo_id": repo_id,
        "path_in_repo": prefix,
        "remote_revision": pinned_revision,
        "remote_ref": None if pinned_revision else DEFAULT_REMOTE_REF,
        "revision_pinned": pinned_revision is not None,
        "tree_fingerprint_before": fingerprint_before,
        "tree_fingerprint_after": fingerprint_after,
        "sha256sums_sha256": local_sums_digest,
        "archive_manifest_sha256": local["manifest_digest"],
        "marker_sha256": core["marker_sha256"],
        "manifest_step": step,
        "manifest_token": token_count,
        "spotchecked_files": core["spotchecked"],
    }

    receipt_path = _write_receipt(
        retention_root / RECEIPTS_DIRNAME,
        local["label"],
        proof,
    )

    retention: Optional[Dict[str, Any]] = None
    if keep_local1:
        plan = plan_local_retention(
            retention_root,
            current_archive=archive_dir,
            keep=1,
        )
        deleted: List[str] = []
        if prune:
            deleted = prune_verified_archives(retention_root, plan)
        retention = {
            "dry_run": not prune,
            "keep": plan["keep"],
            "delete": plan["delete"],
            "deleted": deleted,
            "retained_unverified": plan["retained_unverified"],
            "skipped_symlinks": plan["skipped_symlinks"],
            "skipped_test_dirs": plan["skipped_test_dirs"],
        }

    return {
        "ok": True,
        "proof": proof,
        "receipt_path": str(receipt_path) if receipt_path is not None else None,
        "retention": retention,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--path-in-repo", required=True)
    parser.add_argument("--retention-parent", type=Path, default=None)
    parser.add_argument("--keep-local1", action="store_true")
    parser.add_argument("--prune", action="store_true")
    args = parser.parse_args(argv)
    if args.prune and not args.keep_local1:
        parser.error("--prune requires explicit --keep-local1")
    try:
        result = verify_l2_remote(
            args.archive_dir,
            repo_id=args.repo_id,
            path_in_repo=args.path_in_repo,
            retention_parent=args.retention_parent,
            keep_local1=args.keep_local1,
            prune=args.prune,
        )
    except L2VerifyError as exc:
        print(f"[verify_l2_remote] ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

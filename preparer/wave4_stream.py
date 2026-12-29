#!/usr/bin/env python3
"""Streaming per-source driver for wave4 A/B datasets.

Same ingest/upload/verify/delete protocol as wave3, plus:
- remote HTTP ZIP members downloaded through pinned central-directory indexes;
- lease-aware disk guard shared across parallel worker processes;
- per-dataset state lock full run, global upload lock only around upload/verify.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

sys.path.insert(0, "/home/debian/data/eeg_work")
sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
import batch as B

from neobert.eeg.ingest import ingest_records, _is_infra_error
from neobert.eeg.shards import IdAllocator, ShardWriter
from neobert.eeg.benchmark import expand_heldout
from neobert.eeg import remote_zip
from stream_ingest import PROTOCOL, CONSTRAINTS
import stream_publish as SP
import wave4_readers as WR

RESERVE_BYTES = 8 * 1024**3
MAX_SHARD_BYTES = 256 * 1024**2
CHUNK_SECONDS = 600.0
DEFAULT_BATCH_FILES = 8
DEFAULT_BATCH_BYTES = 2048 * 1024**2
DOWNLOAD_CHUNKS = 32
_ZIP_CACHE: dict[tuple, dict[str, dict]] = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _state_config() -> dict:
    return {
        "target_sfreq": float(PROTOCOL.target_sfreq),
        "window_seconds": float(PROTOCOL.window_seconds),
        "window_samples": int(PROTOCOL.window_samples),
        "max_abs_uv": float(PROTOCOL.max_abs_uv),
        "max_shard_bytes": int(MAX_SHARD_BYTES),
        "chunk_seconds": float(CHUNK_SECONDS),
        "heldout_datasets": sorted(expand_heldout(B.HELDOUT)),
        "heldout_subject_ids": [],
        "governance_fingerprint": None,
    }


def _safe_raw_path(root: Path, rel: str) -> Path:
    root = Path(root).resolve()
    path = (root / rel).resolve()
    if path != root and root not in path.parents:
        raise RuntimeError(f"raw path escapes mirror root: {rel}")
    return path


def _resolve_assets(assets: dict) -> dict:
    out = {}
    for key, value in (assets or {}).items():
        if isinstance(value, str) and value and not key.endswith(("_md5", "_size")):
            p = Path(value)
            if not p.is_absolute():
                p = SP.WORK / p
            out[key] = str(p)
        else:
            out[key] = value
    return out


def _validate_zip_config(zid: str, cfg: dict) -> dict:
    if not isinstance(cfg, dict):
        raise ValueError(f"zip config {zid!r} is not an object")
    out = dict(cfg)
    if out.get("kind") != "http_zip":
        raise ValueError(f"zip config {zid!r} kind must be http_zip")
    for key in ("url", "archive_size", "directory_bytes", "directory_sha256"):
        if key not in out:
            raise ValueError(f"zip config {zid!r} missing {key}")
    if not str(out["url"]).startswith(("http://", "https://")):
        raise ValueError(f"zip config {zid!r} bad url")
    if int(out["archive_size"]) <= 0 or int(out["directory_bytes"]) <= 0:
        raise ValueError(f"zip config {zid!r} bad sizes")
    out["archive_size"] = int(out["archive_size"])
    out["directory_bytes"] = int(out["directory_bytes"])
    out["directory_sha256"] = str(out["directory_sha256"]).lower()
    out["suffixes"] = list(out.get("suffixes") or [])
    return out


def _load_wave4_manifest(path: Path, ds: str):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"manifest {path} is not a JSON object")
    if str(payload.get("dataset") or "") != ds:
        raise ValueError(f"manifest dataset {payload.get('dataset')!r} != requested {ds!r}")
    sources = payload.get("sources")
    order = payload.get("order")
    if not isinstance(sources, dict) or not isinstance(order, list):
        raise ValueError(f"manifest {path} missing sources/order")
    if set(sources) != set(order) or len(order) != len(set(order)):
        raise ValueError(f"manifest {path} sources/order mismatch")
    zids = payload.get("zips") or {}
    if not isinstance(zids, dict):
        raise ValueError(f"manifest {path} zips must be an object")
    zips = {str(zid): _validate_zip_config(str(zid), cfg) for zid, cfg in zids.items()}
    normalized: dict[str, dict] = {}
    total = 0
    for rel in order:
        info = sources[rel]
        if not isinstance(info, dict):
            raise ValueError(f"bad source entry for {rel!r}")
        size = int(info.get("size") or 0)
        if size <= 0:
            raise ValueError(f"source {rel!r} has non-positive size")
        files = info.get("files")
        if not files:
            files = [{"rel": rel, "size": size, "url": info.get("url", "")}]
        if not isinstance(files, list):
            raise ValueError(f"source {rel!r} files must be a list")
        norm_files = []
        fsum = 0
        for f in files:
            if not isinstance(f, dict) or not f.get("rel") or not f.get("size"):
                raise ValueError(f"bad file entry in source {rel!r}: {f!r}")
            frel = str(f["rel"])
            fsize = int(f["size"])
            if fsize <= 0:
                raise ValueError(f"source {rel!r} file {frel!r} non-positive size")
            _safe_raw_path(Path("/tmp/wave4_path_check"), frel)
            entry = dict(f)
            entry["rel"] = frel
            entry["size"] = fsize
            entry["url"] = str(f.get("url") or "")
            if entry.get("md5"):
                entry["md5"] = str(entry["md5"]).lower()
            if entry.get("sha256"):
                entry["sha256"] = str(entry["sha256"]).lower()
            if entry.get("zip_id"):
                zid = str(entry["zip_id"])
                if zid not in zips:
                    raise ValueError(f"source {rel!r} file {frel!r} unknown zip_id {zid!r}")
                if not entry.get("zip_member"):
                    raise ValueError(f"source {rel!r} file {frel!r} missing zip_member")
            else:
                if not entry["url"]:
                    raise ValueError(f"source {rel!r} file {frel!r} missing url")
            norm_files.append(entry)
            fsum += fsize
        if fsum != size:
            raise ValueError(f"source {rel!r} file sizes sum {fsum} != source size {size}")
        norm = dict(info)
        norm["size"] = size
        norm["fdt_rel"] = str(info.get("fdt_rel") or "")
        norm["fdt_size"] = int(info.get("fdt_size") or 0)
        norm["files"] = norm_files
        normalized[rel] = norm
        total += size
    return normalized, list(order), _resolve_assets(payload.get("assets") or {}), payload, zips


def _parse_waterbutler_hashes(header_path: Path) -> dict[str, str]:
    found: dict[str, str] = {}

    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                key = str(k).strip().lower()
                if key in ("sha256", "md5") and isinstance(v, (str, bytes)) and v:
                    text = v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
                    found[key] = text.strip().lower()
                elif isinstance(v, (dict, list)):
                    walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    if not header_path.is_file():
        return found
    text = header_path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if line.lower().startswith("x-waterbutler-metadata:"):
            val = line.split(":", 1)[1].strip()
            try:
                walk(json.loads(val))
            except Exception:
                continue
    return found


def _hash_file(path: Path) -> tuple[str, str, int]:
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    crc = 0
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            sha.update(chunk)
            md5.update(chunk)
            crc = zlib.crc32(chunk, crc)
    return sha.hexdigest(), md5.hexdigest(), int(crc & 0xFFFFFFFF)


class DiskLease:
    def __init__(self, ds: str) -> None:
        self.ds = ds
        self.pid = os.getpid()
        self.path = SP.LOGS / "wave4_disk_leases.json"
        self.lock_path = SP.LOGS / "wave4_disk_leases.lock"
        self.held = 0

    def _locked(self):
        class _L:
            def __enter__(_s):
                SP.LOGS.mkdir(parents=True, exist_ok=True)
                _s.fh = open(self.lock_path, "a+")
                fcntl.flock(_s.fh.fileno(), fcntl.LOCK_EX)
                return _s
            def __exit__(_s, et, ev, tb):
                try:
                    fcntl.flock(_s.fh.fileno(), fcntl.LOCK_UN)
                finally:
                    _s.fh.close()
        return _L()

    def _load(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    def _prune(self, reg: dict) -> dict:
        out = {}
        for pid_s, v in reg.items():
            try:
                pid = int(pid_s)
            except ValueError:
                continue
            alive = True
            if pid != self.pid:
                try:
                    os.kill(pid, 0)
                except OSError:
                    alive = False
            if alive and isinstance(v, dict):
                out[str(pid)] = v
        return out

    def _others(self, reg: dict) -> int:
        return sum(int(v.get("bytes") or 0) for p, v in reg.items() if int(p) != self.pid)

    def acquire(self, extra: int) -> None:
        extra = int(max(0, extra))
        while True:
            with self._locked():
                reg = self._prune(self._load())
                other = self._others(reg)
                free = SP.free_bytes()
                need = RESERVE_BYTES + extra + other
                if free >= need:
                    reg[str(self.pid)] = {"bytes": extra, "ds": self.ds, "at": time.time()}
                    SP.atomic_write_json(self.path, reg)
                    self.held = extra
                    return
            log(f"{self.ds}: disk lease wait free={free/1e9:.1f}GB need={need/1e9:.1f}GB")
            time.sleep(5)
            with self._locked():
                reg = self._prune(self._load())
                if self.pid not in (int(p) for p in reg):
                    pass

    def check(self, extra: int, context: str) -> None:
        extra = int(max(0, extra))
        with self._locked():
            reg = self._prune(self._load())
            other = self._others(reg)
            free = SP.free_bytes()
            need = RESERVE_BYTES + extra + other
            if free < need:
                raise WR.DiskGuardError(
                    f"disk guard {context}: free {free/1e9:.2f}GB < "
                    f"reserve+extra+leases {need/1e9:.2f}GB"
                )

    def release(self) -> None:
        with self._locked():
            reg = self._prune(self._load())
            if reg.pop(str(self.pid), None) is not None:
                SP.atomic_write_json(self.path, reg)
            self.held = 0


class UploadGate:
    def __init__(self, log_fn=log) -> None:
        self.log_fn = log_fn
        self.fh = None

    def __enter__(self):
        self.path = SP.LOGS / "stream_upload.lock"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a+")
        waited = 0.0
        while True:
            try:
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if waited == 0.0:
                    self.log_fn("waiting for global upload lock ...")
                time.sleep(1.0)
                waited += 1.0
        self.fh.seek(0)
        self.fh.truncate()
        self.fh.write(f"{os.getpid()}\n")
        self.fh.flush()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.fh is not None:
            try:
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
            finally:
                self.fh.close()
                self.fh = None


def _parallel_range_download(url: str, expected: int, part: Path, hdr: Path,
                             rel: str, chunks: int, log_fn) -> bool:
    if chunks <= 1 or expected < 4 * 1024**2:
        return False
    probe = [
        "curl", "-gsL", "--fail", "--connect-timeout", "30", "--max-time", "20",
        "--max-filesize", "1", "-r", "0-0", "-D", str(hdr), "-o", "/dev/null", url,
    ]
    r = subprocess.run(probe, capture_output=True, text=True)
    if r.returncode != 0:
        log_fn(f"range probe unsupported/failed for {rel}: rc={r.returncode}")
        return False
    status_lines = [
        line.strip() for line in hdr.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.startswith("HTTP/")
    ]
    if not status_lines or re.search(r"\s206(?:\s|$)", status_lines[-1]) is None:
        log_fn(f"range probe non-206 for {rel}: {status_lines[-1:] or 'no status'}")
        return False
    chunk_size = (expected + chunks - 1) // chunks
    ranges = []
    start = 0
    idx = 0
    while start < expected:
        end = min(expected, start + chunk_size) - 1
        ranges.append((idx, start, end))
        idx += 1
        start = end + 1
    tmpdir = part.with_name(part.name + ".chunks")
    shutil.rmtree(tmpdir, ignore_errors=True)
    tmpdir.mkdir(parents=True, exist_ok=True)
    try:
        def fetch(i: int, lo: int, hi: int):
            need = hi - lo + 1
            cp = tmpdir / f"chunk_{i:04d}"
            attempts = 4
            last_rc = -1
            last_err = ""
            for attempt in range(1, attempts + 1):
                if cp.exists():
                    cp.unlink()
                cmd = [
                    "curl", "-gsL", "--fail", "--connect-timeout", "30",
                    "--speed-time", "300", "--speed-limit", "1024",
                    "--max-filesize", str(need), "-r", f"{lo}-{hi}",
                    "-o", str(cp), url,
                ]
                rr = subprocess.run(cmd, capture_output=True, text=True)
                last_rc = int(rr.returncode)
                last_err = (rr.stderr or "").strip()
                if (last_rc == 0 and cp.is_file()
                        and cp.stat().st_size == need):
                    return i, need
                if attempt < attempts:
                    time.sleep(min(3 * attempt, 10))
            raise RuntimeError(
                f"range chunk {i} {lo}-{hi} failed rc={last_rc}: {last_err[-200:]}"
            )

        with ThreadPoolExecutor(max_workers=min(chunks, len(ranges))) as ex:
            done = list(ex.map(lambda a: fetch(*a), ranges))
        if sum(n for _, n in done) != expected:
            raise RuntimeError(f"range chunk bytes {sum(n for _, n in done)} != {expected}")
        with part.open("wb") as out:
            for i, _, _ in ranges:
                cp = tmpdir / f"chunk_{i:04d}"
                with cp.open("rb") as fh:
                    shutil.copyfileobj(fh, out, length=1 << 20)
        if part.stat().st_size != expected:
            raise RuntimeError(
                f"parallel size mismatch for {rel}: {part.stat().st_size} != {expected}"
            )
        log_fn(f"parallel download {rel}: {len(ranges)} ranges / {expected/1e6:.1f}MB")
        return True
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _zip_entries(zid: str, zcfg: dict) -> dict[str, dict]:
    key = (
        zid, str(zcfg["url"]), int(zcfg["archive_size"]),
        int(zcfg["directory_bytes"]), str(zcfg["directory_sha256"]),
        tuple(zcfg.get("suffixes") or []), str(zcfg.get("member_pattern") or ".*"),
    )
    cached = _ZIP_CACHE.get(key)
    if cached is not None:
        return cached
    acq = dict(zcfg)
    acq["suffixes"] = list(zcfg.get("suffixes") or [])
    acq["timeout"] = float(zcfg.get("index_timeout", 90))
    entries = remote_zip.zip_index(acq)
    mapping = {str(e["relpath"]): e for e in entries}
    if not mapping:
        raise RuntimeError(f"zip {zid} index empty")
    _ZIP_CACHE[key] = mapping
    return mapping



def _parallel_zip_member_download(entry: dict, zent: dict, dest: Path,
                                   log_fn) -> None:
    """Download compressed ZIP member range in parallel chunks and inflate locally."""
    archive, info, end = zent["zip_member"]
    url = str(entry.get("url") or zent.get("url") or "")
    start = int(info.header_offset)
    stop = int(end)
    length = stop - start
    comp_size = int(info.compress_size)
    out_size = int(info.file_size)
    if not url or length <= 0 or comp_size <= 0:
        raise RuntimeError("invalid zip member range")
    chunks = min(int(DOWNLOAD_CHUNKS), max(1, length // (4 * 1024**2)))
    if chunks < 2:
        raise RuntimeError("range too small for parallel zip member")
    range_path = dest.with_name(dest.name + ".ziprange")
    chunks_dir = dest.with_name(dest.name + ".ziprange.chunks")
    part = dest.with_name(dest.name + ".part")
    for pth in (range_path, part):
        pth.unlink(missing_ok=True)
    shutil.rmtree(chunks_dir, ignore_errors=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    try:
        chunk_size = (length + chunks - 1) // chunks
        ranges = []
        lo = start
        i = 0
        while lo < stop:
            hi = min(stop, lo + chunk_size) - 1
            ranges.append((i, lo, hi))
            i += 1
            lo = hi + 1

        def fetch(i: int, lo: int, hi: int):
            need = hi - lo + 1
            cp = chunks_dir / f"chunk_{i:04d}"
            last_err = ""
            for attempt in range(4):
                if cp.exists():
                    cp.unlink()
                cmd = [
                    "curl", "-gsL", "--fail", "--connect-timeout", "30",
                    "--speed-time", "300", "--speed-limit", "1024",
                    "--max-filesize", str(need), "-r", f"{lo}-{hi}",
                    "-o", str(cp), url,
                ]
                rr = subprocess.run(cmd, capture_output=True, text=True)
                last_err = (rr.stderr or "").strip()
                if rr.returncode == 0 and cp.is_file() and cp.stat().st_size == need:
                    return i, need
                if attempt < 3:
                    time.sleep(min(3 * (attempt + 1), 10))
            raise RuntimeError(
                f"zip range chunk {i} {lo}-{hi} failed rc={rr.returncode}: {last_err[-200:]}"
            )

        with ThreadPoolExecutor(max_workers=len(ranges)) as ex:
            done = list(ex.map(lambda a: fetch(*a), ranges))
        if sum(n for _, n in done) != length:
            raise RuntimeError(f"zip range bytes {sum(n for _, n in done)} != {length}")
        with range_path.open("wb") as out:
            for idx, _, _ in ranges:
                cp = chunks_dir / f"chunk_{idx:04d}"
                with cp.open("rb") as fh:
                    shutil.copyfileobj(fh, out, length=1 << 20)
                cp.unlink(missing_ok=True)
        if range_path.stat().st_size != length:
            raise RuntimeError("zip range assembly size mismatch")
        with range_path.open("rb") as fh:
            lh = fh.read(30)
            if len(lh) < 30 or lh[:4] != b"PK\x03\x04":
                raise RuntimeError("zip local header signature missing")
            fname_len, extra_len = struct.unpack("<HH", lh[26:30])
            data_off = 30 + int(fname_len) + int(extra_len)
            if data_off + comp_size > length:
                raise RuntimeError(
                    f"zip local header data interval {data_off}+{comp_size} > {length}"
                )
            if int(entry.get("crc32", -1)) not in (-1, int(info.CRC)):
                raise RuntimeError("zip manifest/central crc mismatch")
            ct = int(info.compress_type)
            if ct not in (0, 8):
                raise RuntimeError(f"unsupported zip compression type {ct}")
            rem = comp_size
            crc = 0
            total = 0
            decomp = zlib.decompressobj(-15) if ct == 8 else None
            with part.open("wb") as out:
                fh.seek(data_off)
                while rem > 0:
                    block = fh.read(min(1 << 20, rem))
                    if not block:
                        raise RuntimeError("truncated zip compressed stream")
                    rem -= len(block)
                    if decomp is not None:
                        data = decomp.decompress(block)
                    else:
                        data = block
                    if data:
                        out.write(data)
                        crc = zlib.crc32(data, crc)
                        total += len(data)
                if decomp is not None:
                    tail = decomp.flush()
                    if tail:
                        out.write(tail)
                        crc = zlib.crc32(tail, crc)
                        total += len(tail)
                    if not decomp.eof:
                        raise RuntimeError("truncated ZIP deflate member")
                out.flush()
                os.fsync(out.fileno())
            if total != out_size or total != int(entry["size"]):
                raise RuntimeError(
                    f"zip member inflated size {total} != expected {out_size}/{entry['size']}"
                )
            if int(crc & 0xFFFFFFFF) != int(info.CRC):
                raise RuntimeError(
                    f"zip member inflate crc {crc & 0xFFFFFFFF} != {int(info.CRC)}"
                )
        os.replace(part, dest)
        log_fn(
            f"parallel zip member {entry.get('rel')}: {len(ranges)} ranges / "
            f"compressed {length/1e6:.1f}MB -> {out_size/1e6:.1f}MB"
        )
    finally:
        shutil.rmtree(chunks_dir, ignore_errors=True)
        for pth in (range_path, part):
            try:
                pth.unlink(missing_ok=True)
            except OSError:
                pass

def _download_zip_member(entry: dict, zips: dict, mirror_root: Path, log_fn) -> tuple[Path, str]:
    rel = str(entry["rel"])
    expected = int(entry["size"])
    zid = str(entry["zip_id"])
    zip_member = str(entry["zip_member"])
    zcfg = zips[zid]
    path = _safe_raw_path(mirror_root, rel)
    manifest_md5 = str(entry.get("md5") or "").lower()
    manifest_sha = str(entry.get("sha256") or "").lower()
    if path.is_file() and path.stat().st_size == expected:
        sha, md5, crc = _hash_file(path)
        if entry.get("crc32") is not None and crc != int(entry["crc32"]):
            path.unlink()
        elif manifest_md5 and md5 != manifest_md5:
            raise RuntimeError(f"existing zip member md5 mismatch for {rel}")
        elif manifest_sha and sha != manifest_sha:
            raise RuntimeError(f"existing zip member sha mismatch for {rel}")
        else:
            return path, sha
    if path.is_file():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    WR.ensure_disk(expected + 256 * 1024**2, f"before zip member {rel}")
    entries = _zip_entries(zid, zcfg)
    zent = entries.get(zip_member)
    if zent is None:
        raise RuntimeError(f"zip member {zip_member!r} not found in {zid}")
    if int(zent["size"]) != expected:
        raise RuntimeError(
            f"zip member size {zent['size']} != manifest {expected} for {rel}"
        )
    use_parallel = False
    if DOWNLOAD_CHUNKS > 1:
        archive, info, end = zent["zip_member"]
        if int(info.compress_size) >= 4 * 1024**2:
            try:
                _parallel_zip_member_download(entry, zent, path, log_fn)
                use_parallel = True
            except Exception as exc:
                log_fn(
                    f"parallel zip member failed for {rel}: "
                    f"{type(exc).__name__}: {exc}; falling back"
                )
                for p in (path, path.with_name(path.name + ".part"),
                          path.with_name(path.name + ".ziprange")):
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
    if not use_parallel:
        try:
            remote_zip.download_member(
                zent, path, timeout=float(zcfg.get("member_timeout", 120)),
                reserve_bytes=RESERVE_BYTES,
            )
        except BaseException:
            for p in (path, path.with_name(path.name + ".part")):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
            raise
    actual = path.stat().st_size if path.is_file() else -1
    if actual != expected:
        raise RuntimeError(f"zip member size mismatch for {rel}: {actual} != {expected}")
    sha, md5, crc = _hash_file(path)
    if entry.get("crc32") is not None and crc != int(entry["crc32"]):
        raise RuntimeError(
            f"zip member crc mismatch for {rel}: {crc} != {entry['crc32']}"
        )
    if manifest_md5 and md5 != manifest_md5:
        raise RuntimeError(f"md5 mismatch for {rel}: {md5} != {manifest_md5}")
    if manifest_sha and sha != manifest_sha:
        raise RuntimeError(f"sha256 mismatch for {rel}: {sha} != {manifest_sha}")
    return path, sha


def _download_file(entry: dict, mirror_root: Path, log_fn, zips: dict) -> tuple[Path, str]:
    if entry.get("zip_id"):
        return _download_zip_member(entry, zips, mirror_root, log_fn)
    rel = str(entry["rel"])
    expected = int(entry["size"])
    path = _safe_raw_path(mirror_root, rel)
    manifest_md5 = str(entry.get("md5") or "").lower()
    manifest_sha = str(entry.get("sha256") or "").lower()
    if path.is_file() and path.stat().st_size == expected:
        sha, md5, _ = _hash_file(path)
        if manifest_md5 and md5 != manifest_md5:
            raise RuntimeError(
                f"existing file md5 mismatch for {rel}: {md5} != {manifest_md5}"
            )
        if manifest_sha and sha != manifest_sha:
            raise RuntimeError(
                f"existing file sha256 mismatch for {rel}: {sha} != {manifest_sha}"
            )
        return path, sha
    if path.is_file() and path.stat().st_size != expected:
        log_fn(f"WARN removing size-mismatched existing raw {rel}: "
               f"{path.stat().st_size} != {expected}")
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + f".part.{os.getpid()}")
    hdr = path.with_name(path.name + f".headers.{os.getpid()}")
    for p in (part, hdr):
        if p.exists():
            p.unlink()
    WR.ensure_disk(expected + 256 * 1024**2, f"before download {rel}")
    url = str(entry.get("url") or "")
    if not url:
        raise RuntimeError(f"missing download URL for {rel}")
    last_rc = -1
    last_err = ""
    attempts = 6
    try:
        used_parallel = False
        if DOWNLOAD_CHUNKS > 1:
            try:
                used_parallel = _parallel_range_download(
                    url, expected, part, hdr, rel, DOWNLOAD_CHUNKS, log_fn
                )
            except Exception as exc:
                log_fn(
                    f"parallel download failed for {rel}: "
                    f"{type(exc).__name__}: {exc}; falling back to sequential"
                )
                if part.exists():
                    try:
                        part.unlink()
                    except OSError:
                        pass
        if used_parallel:
            last_rc = 0
        else:
            for attempt in range(1, attempts + 1):
                if part.is_file() and part.stat().st_size == expected:
                    last_rc = 0
                    break
                if part.is_file() and part.stat().st_size > expected:
                    part.unlink()
                if hdr.exists():
                    hdr.unlink()
                cmd = [
                    "curl", "-gsL", "--fail", "--connect-timeout", "30",
                    "--speed-time", "300", "--speed-limit", "1024",
                    "-D", str(hdr), "-o", str(part),
                ]
                if part.is_file() and part.stat().st_size > 0:
                    cmd.extend(["-C", "-"])
                cmd.append(url)
                r = subprocess.run(cmd, capture_output=True, text=True)
                last_rc = int(r.returncode)
                last_err = (r.stderr or "").strip()
                if last_rc == 0:
                    break
                low = last_err.lower()
                if ("does not support byte ranges" in low
                        or "cannot resume" in low or last_rc == 33):
                    if part.exists():
                        part.unlink()
                if attempt < attempts:
                    log_fn(f"download retry {attempt}/{attempts} for {rel}: "
                           f"rc={last_rc} err={last_err[-200:]}")
                    time.sleep(min(5 * attempt, 30))
        if last_rc != 0:
            raise RuntimeError(
                f"curl failed after {attempts} attempts rc={last_rc}: {last_err[-300:]}"
            )
        actual = part.stat().st_size if part.is_file() else -1
        if actual != expected:
            raise RuntimeError(
                f"size mismatch after download for {rel}: {actual} != {expected}"
            )
        hashes = _parse_waterbutler_hashes(hdr)
        sha, md5, _ = _hash_file(part)
        if manifest_md5 and md5 != manifest_md5:
            raise RuntimeError(
                f"md5 mismatch for {rel}: {md5} != {manifest_md5}"
            )
        if manifest_sha and sha != manifest_sha:
            raise RuntimeError(
                f"sha256 mismatch for {rel}: {sha} != {manifest_sha}"
            )
        if hashes.get("sha256") and hashes["sha256"] != sha:
            raise RuntimeError(
                f"sha256 mismatch for {rel}: {sha} != {hashes['sha256']}"
            )
        if hashes.get("md5") and hashes["md5"] != md5:
            raise RuntimeError(
                f"md5 mismatch for {rel}: {md5} != {hashes['md5']}"
            )
        os.replace(part, path)
        if hdr.exists():
            hdr.unlink()
        return path, sha
    except BaseException:
        for p in (part, hdr):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        raise


def _delete_committed_raw(state: SP.StreamState, mirror_root: Path, keys, log_fn) -> None:
    completed = state.data.get("completed", {})
    deleted = 0
    freed = 0
    for rel in keys:
        if rel not in completed:
            continue
        info = state.data["sources"][rel]
        files = info.get("files") or [{"rel": rel, "size": info.get("size", 0)}]
        for f in files:
            frel = str(f.get("rel", rel))
            fsize = int(f.get("size", 0))
            path = _safe_raw_path(mirror_root, frel)
            if not path.exists():
                continue
            actual = path.stat().st_size
            if actual != fsize:
                log_fn(f"WARN refusing to delete {frel}: size {actual} != {fsize}")
                continue
            path.unlink()
            deleted += 1
            freed += fsize
    if deleted:
        log_fn(f"deleted {deleted} verified raw file(s), freed {freed/1e9:.2f}GB")


def _prune_empty_subdirs(root: Path) -> None:
    root = Path(root)
    if not root.exists():
        return
    for p in sorted(root.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        if p.is_dir():
            try:
                p.rmdir()
            except OSError:
                pass


def _cleanup_stale_parts(root: Path, log_fn) -> None:
    root = Path(root)
    if not root.exists():
        return
    deleted = 0
    freed = 0
    pat = re.compile(r"\.(?:part|headers)(?:\.\d+)?$")
    dir_pat = re.compile(r"\.(?:part|headers)(?:\.\d+)?\.chunks$")
    for p in list(root.rglob("*")):
        if p.is_dir() and dir_pat.search(p.name):
            try:
                freed += sum(x.stat().st_size for x in p.rglob("*") if x.is_file())
                shutil.rmtree(p, ignore_errors=True)
                deleted += 1
            except OSError:
                pass
    for p in root.rglob("*"):
        if p.is_file() and pat.search(p.name):
            try:
                sz = p.stat().st_size
                p.unlink()
                deleted += 1
                freed += sz
            except OSError:
                pass
    if deleted:
        log_fn(f"removed {deleted} stale partial download file(s), freed {freed/1e6:.1f}MB")


def _select_batch(state: SP.StreamState, remaining_max: int | None,
                  target_bytes: int, max_files: int) -> list[str]:
    keys: list[str] = []
    total = 0
    for rel in state.unaccounted_order():
        if remaining_max is not None and len(keys) >= remaining_max:
            break
        if len(keys) >= max_files:
            break
        bsize = int(state.data["sources"][rel].get("size") or 0)
        if keys and total + bsize > target_bytes:
            break
        keys.append(rel)
        total += bsize
    return keys


def _meta_subset(meta: dict) -> dict:
    keys = (
        "subject_id", "canonical_subject_id", "reference_type", "session_id",
        "n_bads", "bad_channels", "bad_threshold_uv", "median_channel_std_uv",
        "channel_std_mad_uv", "n_source_channels", "dropped_channels",
        "segments", "entries", "edf_entry", "positions_fit", "mnt_fit", "sfp_fit",
        "bdf_layout", "bdf_unknown_unit_as_uv",
        "corrupt_channels", "corrupt_sample_counts", "corrupt_scan",
        "policy_excluded",
    )
    out = {}
    for k in keys:
        if k in meta:
            v = meta[k]
            if isinstance(v, (str, int, float, bool, list, dict)) or v is None:
                out[k] = v
    return out


def process_batch(*, ds: str, state: SP.StreamState, file_keys: list[str],
                  batch_id: int, staging_root: Path, corpus_root: Path,
                  mirror_root: Path, remote: SP.RemoteStore,
                  assets: dict, zips: dict, delete_raw: bool,
                  lease: DiskLease) -> None:
    batch_dir = staging_root / f"batch_{batch_id:04d}"
    work_dir = staging_root / f"work_{batch_id:04d}"
    for d in (batch_dir, work_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    state.begin_batch(batch_id, file_keys)
    alloc = IdAllocator(int(state.data["next_recording_id"]),
                        int(state.data["next_window_uid"]))
    alloc.identities = copy.deepcopy(state.data["identities"])
    start_indices = {}
    for key, idx in state.data.get("next_shard_indices", {}).items():
        split_s, bucket_s = str(key).split(":")
        start_indices[(int(split_s), int(bucket_s))] = int(idx)
    ref_type = WR.DATASET_REFERENCE.get(ds, "unknown")
    spec = {
        "name": ds, "dataset_id": ds, "kind": "wave4",
        "subject_regex": r"(?P<subject>.+)", "split": "by_subject",
        "reference_type": ref_type, "units": "uV", "coords": "montage",
        "chunk_seconds": float(CHUNK_SECONDS), "exclude_channels": [],
    }
    corpus = {
        "val_fraction": 0.05, "val_subjects": [], "continue_on_error": True,
        "root_dir": str(corpus_root),
    }
    completed: dict[str, dict] = {}
    failed_files: dict[str, dict] = {}
    report_sources: list[dict] = []
    report_errors: list[dict] = []
    stats = {"bytes_fetched": 0, "total_bads": 0, "files_processed": 0}
    finalized_failed = False
    try:
        with ShardWriter(
            root_dir=batch_dir, config=PROTOCOL, max_shard_bytes=MAX_SHARD_BYTES,
            manifest_format="parquet",
            heldout_datasets=expand_heldout(B.HELDOUT),
            heldout_subject_ids=frozenset(), skip_heldout=True,
            generation=0, shard_index_start=start_indices,
            id_allocator=alloc,
        ) as writer:
            for rel in file_keys:
                info = state.data["sources"][rel]
                size = int(info.get("size") or 0)
                paths: dict[str, Path] = {}
                file_meta: list[dict] = []
                try:
                    for f in info.get("files") or []:
                        p, sha = _download_file(f, mirror_root, log, zips)
                        paths[str(f["rel"])] = p
                        file_meta.append({
                            "rel": str(f["rel"]),
                            "size": int(f["size"]),
                            "sha256": sha,
                            "md5": str(f.get("md5") or ""),
                        })
                    if sum(x["size"] for x in file_meta) != size:
                        raise RuntimeError(
                            f"downloaded source bytes {sum(x['size'] for x in file_meta)} "
                            f"!= expected {size}"
                        )
                except WR.DiskGuardError:
                    raise
                except Exception as exc:
                    if _is_infra_error(exc):
                        raise
                    msg = f"download_failed: {type(exc).__name__}: {exc}"[:500]
                    log(f"FAIL {rel}: {msg}")
                    failed_files[rel] = {"error": msg, "at": SP.now_iso()}
                    report_errors.append({"source": rel, "source_file": rel, "error": msg})
                    continue
                stats["bytes_fetched"] += size
                if SP.free_bytes() < RESERVE_BYTES + 256 * 1024**2:
                    raise WR.DiskGuardError(
                        f"disk guard before prep {rel}: free "
                        f"{SP.free_bytes()/1e9:.1f}GB"
                    )
                rec_before, uid_before = alloc.snapshot()
                records = None
                try:
                    records, meta = WR.prepare_source(
                        ds, rel, info, paths, work_dir, assets,
                        chunk_seconds=CHUNK_SECONDS,
                    )
                    file_report = {"sources": [], "errors": []}
                    ingest_records(
                        records, writer, source_name=ds, spec=spec, corpus=corpus,
                        constraints=CONSTRAINTS, report=file_report,
                    )
                    rec_errors = list(file_report.get("errors", []))
                    if rec_errors:
                        sample = rec_errors[0].get("error", "")
                        raise RuntimeError(
                            f"record ingest errors={len(rec_errors)} sample={sample}"
                        )
                    rec_after, uid_after = alloc.snapshot()
                    policy = meta.get("policy_excluded")
                    if policy:
                        if rec_after != rec_before or uid_after != uid_before:
                            raise RuntimeError(
                                f"policy-excluded source wrote data: {rel}"
                            )
                        reason = str(policy.get("reason") or "").strip()
                        if not reason:
                            raise RuntimeError(f"policy_excluded missing reason: {rel}")
                        sources_rep = file_report.get("sources") or []
                        if len(sources_rep) != 1:
                            raise RuntimeError(
                                f"unexpected policy-excluded report sources="
                                f"{len(sources_rep)} for {rel}"
                            )
                        src_rep = sources_rep[0]
                        if (src_rep.get("seen") or src_rep.get("written_records")
                                or src_rep.get("written_windows") or src_rep.get("errors")):
                            raise RuntimeError(
                                f"policy-excluded source was not empty: {rel}"
                            )
                        src_rep["seen"] = 1
                        skipped = src_rep.setdefault("skipped", {})
                        skipped[reason] = int(skipped.get(reason, 0)) + 1
                        outcome_key = (
                            f"{ds}|{meta.get('subject_id', '')}|"
                            f"{meta.get('session_id', '')}-chunk0000"
                        )
                        src_rep["outcomes"][outcome_key] = {
                            "status": "POLICY_EXCLUDED",
                            "reason": reason,
                            "windows": 0,
                            "detail": str(policy.get("detail") or ""),
                            "duration_seconds": float(policy.get("duration_seconds") or 0.0),
                            "min_seconds": float(policy.get("min_seconds") or 0.0),
                        }
                        src_rep["policy_excluded"] = policy
                    for src in file_report.get("sources", []):
                        src["source_file"] = rel
                        report_sources.append(src)
                    report_errors.extend(rec_errors)
                    done_meta = {
                        "size": size,
                        "files": file_meta,
                        "records": int(rec_after - rec_before),
                        "windows": int(uid_after - uid_before),
                        "duration_seconds": float(meta.get("duration_seconds", 0.0)),
                        "sfreq": float(meta.get("sfreq", 0.0)),
                        "reference_type": str(meta.get("reference_type", ref_type)),
                        "n_source_channels": int(meta.get("n_source_channels", 0)),
                        "n_bads": int(meta.get("n_bads", 0)),
                        "bad_channels": meta.get("bad_channels", []),
                        "bad_threshold_uv": float(meta.get("bad_threshold_uv", 0.0)),
                        "median_channel_std_uv": float(meta.get("median_channel_std_uv", 0.0)),
                        "at": SP.now_iso(),
                    }
                    for k, v in _meta_subset(meta).items():
                        if k not in done_meta:
                            done_meta[k] = v
                    completed[rel] = done_meta
                    stats["total_bads"] += int(meta.get("n_bads", 0))
                    stats["files_processed"] += 1
                    log(
                        f"{rel}: rec={rec_after-rec_before} "
                        f"win={uid_after-uid_before} "
                        f"dur={float(meta.get('duration_seconds', 0.0)):.1f}s "
                        f"src_ch={meta.get('n_source_channels', 0)} "
                        f"bad={meta.get('n_bads', 0)} "
                        f"ref={meta.get('reference_type', ref_type)}"
                    )
                except WR.DiskGuardError:
                    raise
                except Exception as exc:
                    if _is_infra_error(exc):
                        raise
                    rec_now, uid_now = alloc.snapshot()
                    if rec_now != rec_before or uid_now != uid_before:
                        raise RuntimeError(
                            f"partial write for {rel} before failure "
                            f"({type(exc).__name__}: {exc})"
                        ) from exc
                    msg = f"prep_failed: {type(exc).__name__}: {exc}"[:500]
                    log(f"FAIL {rel}: {msg}")
                    failed_files[rel] = {"error": msg, "at": SP.now_iso()}
                    report_errors.append({"source": rel, "source_file": rel, "error": msg})
                finally:
                    if records is not None:
                        try:
                            records.close()
                        except Exception:
                            pass
            writer.finalize()
            shard_rows = writer.shard_index_rows
            recording_rows = writer.recordings_rows
            next_indices = {
                f"{s}:{b}": int(i)
                for (s, b), i in writer.next_shard_indices.items()
            }
        next_rec, next_win = alloc.snapshot()
        finalized = {
            "shard_rows": shard_rows,
            "recording_rows": recording_rows,
            "completed": completed,
            "failed_files": failed_files,
            "report_sources": report_sources,
            "report_errors": report_errors,
            "stats": stats,
            "next_recording_id": int(next_rec),
            "next_window_uid": int(next_win),
            "next_shard_indices": next_indices,
            "identities": copy.deepcopy(alloc.identities),
        }
        state.set_finalized(finalized)
        finalized_failed = False
    except BaseException:
        finalized_failed = True
        raise
    finally:
        if finalized_failed:
            shutil.rmtree(batch_dir, ignore_errors=True)
            shutil.rmtree(work_dir, ignore_errors=True)
            pending = state.data.get("pending_batch")
            if pending and pending.get("phase") == "processing":
                state.data["pending_batch"] = None
                state.save()
    with UploadGate(log):
        SP.resolve_pending_batch(state, remote, corpus_root, staging_root, log)
    shutil.rmtree(work_dir, ignore_errors=True)
    if delete_raw:
        _delete_committed_raw(state, mirror_root, file_keys, log)


def main() -> int:
    global DOWNLOAD_CHUNKS
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--max-files", type=int, default=0,
                    help="process at most N new source entries in this invocation (0 = all)")
    ap.add_argument("--max-batches", type=int, default=0,
                    help="process at most N batches in this invocation (0 = all)")
    ap.add_argument("--batch-files", type=int, default=DEFAULT_BATCH_FILES)
    ap.add_argument("--batch-target-bytes", type=int, default=DEFAULT_BATCH_BYTES)
    ap.add_argument("--corpus-root", default=None)
    ap.add_argument("--staging-root", default=None)
    ap.add_argument("--state-path", default=None)
    ap.add_argument("--mirror-root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--upload-backend", choices=("modelscope", "local"), default="modelscope")
    ap.add_argument("--local-remote", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--download-chunks", type=int, default=1)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--delete-raw", action="store_true")
    ap.add_argument("--register-done", dest="register_done", action="store_true", default=None)
    ap.add_argument("--no-register-done", dest="register_done", action="store_false")
    args = ap.parse_args()

    DOWNLOAD_CHUNKS = max(1, int(args.download_chunks))
    ds = args.ds
    if ds not in WR._READERS:
        raise ValueError(f"unsupported wave4 dataset {ds!r}; choices={sorted(WR._READERS)}")
    t0 = time.time()
    prod_corpus = (B.CORPUS / ds).resolve()
    prod_staging = (B.WORK / "stream_staging" / ds).resolve()
    prod_state = (SP.STATE_DIR / f"{ds}.json").resolve()
    corpus_root = Path(args.corpus_root).resolve() if args.corpus_root else prod_corpus
    staging_root = Path(args.staging_root).resolve() if args.staging_root else prod_staging
    state_path = Path(args.state_path).resolve() if args.state_path else prod_state
    mirror_root = (Path(args.mirror_root).resolve() if args.mirror_root
                   else (B.MIRRORS / ds).resolve())
    manifest_path = (Path(args.manifest).resolve() if args.manifest
                     else (SP.LOGS / f"wave4_{ds}_sources.json").resolve())
    local_remote = Path(args.local_remote).resolve() if args.local_remote else None
    if args.upload_backend == "modelscope" and local_remote:
        raise ValueError("--local-remote only valid with --upload-backend local")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing wave4 manifest: {manifest_path}")
    sources, order, assets, manifest_payload, zips = _load_wave4_manifest(manifest_path, ds)
    log(
        f"{ds}: manifest {len(order)} sources, "
        f"{sum(int(v['size']) for v in sources.values())/1e9:.3f}GB raw "
        f"from {manifest_path}"
    )
    if not state_path.exists() and corpus_root.exists():
        existing = [p for p in corpus_root.rglob("*")
                    if p.is_file() and not p.name.startswith(".")]
        if existing:
            raise RuntimeError(
                f"refusing to start: corpus root {corpus_root} already exists without state; "
                "never delete/overwrite an existing corpus"
            )
    mirror_root.mkdir(parents=True, exist_ok=True)
    lock_path = state_path.with_suffix(state_path.suffix + ".lock")
    lease = DiskLease(ds)
    WR.set_disk_hook(lease.check)
    with SP.FileLock(lock_path):
        if args.upload_backend == "modelscope":
            SP.check_no_other_uploader(log)
        try:
            _cleanup_stale_parts(mirror_root, log)
            state = SP.StreamState.load_or_create(
                state_path, ds, sources=sources, source_order=order,
                config=_state_config(),
            )
            if args.retry_failed:
                n = state.retry_failed()
                if n:
                    log(f"{ds}: retrying {n} failed source(s)")
            remote = SP.RemoteStore(
                backend=args.upload_backend, local_root=local_remote,
                workers=args.workers, log_fn=log,
            )
            with UploadGate(log):
                SP.resolve_pending_batch(state, remote, corpus_root, staging_root, log)
            for stale in staging_root.glob("work_*"):
                shutil.rmtree(stale, ignore_errors=True)
            if args.delete_raw:
                _delete_committed_raw(
                    state, mirror_root,
                    list(state.data.get("completed", {}).keys()), log,
                )
            if state.data.get("shard_rows") or state.data.get("recording_rows"):
                state.write_canonical(corpus_root)

            processed_now = 0
            batches_now = 0
            while state.unaccounted_order():
                if args.max_batches and args.max_batches > 0 and batches_now >= args.max_batches:
                    break
                remaining = None
                if args.max_files and args.max_files > 0:
                    remaining = args.max_files - processed_now
                    if remaining is not None and remaining <= 0:
                        break
                keys = _select_batch(
                    state, remaining, args.batch_target_bytes, args.batch_files
                )
                if not keys:
                    break
                batch_id = int(state.data.get("batch_count", 0)) + 1
                raw_batch = sum(int(state.data["sources"][r]["size"]) for r in keys)
                margin = max(2 * 1024**3, min(6 * 1024**3, raw_batch // 2 + 1024**3))
                lease.acquire(raw_batch + margin)
                try:
                    log(
                        f"{ds}: batch {batch_id}: {len(keys)} source(s), "
                        f"{raw_batch/1e6:.1f} MB raw"
                    )
                    process_batch(
                        ds=ds, state=state, file_keys=keys, batch_id=batch_id,
                        staging_root=staging_root, corpus_root=corpus_root,
                        mirror_root=mirror_root, remote=remote,
                        assets=assets, zips=zips, delete_raw=args.delete_raw,
                        lease=lease,
                    )
                finally:
                    lease.release()
                processed_now += len(keys)
                batches_now += 1
                log(
                    f"{ds}: progress accounted="
                    f"{len(state.data['completed'])+len(state.data['failed_files'])}/"
                    f"{len(state.data['source_order'])} "
                    f"completed={len(state.data['completed'])} "
                    f"failed={len(state.data['failed_files'])} "
                    f"free={SP.free_bytes()/1e9:.1f}GB"
                )

            if not state.all_accounted():
                log(
                    f"{ds}: PAUSED with {len(state.unaccounted_order())} source(s) "
                    f"remaining (processed_now={processed_now}, batches={batches_now})"
                )
                return 0

            is_prod = (
                state_path == prod_state and corpus_root == prod_corpus
                and staging_root == prod_staging
            )
            register = args.register_done
            if register is None:
                register = bool(is_prod and args.upload_backend == "modelscope")
            with UploadGate(log):
                result = SP.finalize_stream(
                    state, remote, corpus_root, staging_root, log,
                    register_upload_done=bool(register),
                )
            counts = result.get("counts", {})
            remote_bytes = int((result.get("verified") or {}).get("checked_bytes", 0))
            log(
                f"{ds}: FINAL {result.get('status')} ok={result.get('ok')} "
                f"rec={counts.get('recordings', 0)} win={counts.get('windows', 0)} "
                f"shards={counts.get('shards', 0)} errors={result.get('n_errors', 0)} "
                f"failed_files={len(result.get('failed_files', {}))} "
                f"remote_corpus={remote_bytes/1e9:.2f}GB "
                f"local_meta={_dir_bytes(corpus_root)/1e6:.2f}MB "
                f"raw_read={state.data['stats'].get('bytes_fetched', 0)/1e9:.1f}GB"
            )
            if is_prod:
                entry = {
                    "ds": ds, "status": "ok" if result.get("ok") else "fail_stream",
                    "streaming": True,
                    "recordings": result.get("recordings", 0),
                    "windows": result.get("windows", 0),
                    "shards": result.get("shards", 0),
                    "by_split": result.get("by_split", {}),
                    "by_bucket": result.get("by_bucket", {}),
                    "n_errors": result.get("n_errors", 0),
                    "verified_windows": counts.get("windows", 0),
                    "raw_gb": state.data["stats"].get("bytes_fetched", 0) / 1e9,
                    "corpus_gb": remote_bytes / 1e9,
                    "bundles": len(state.data["completed"]),
                    "minutes": (time.time() - t0) / 60,
                    "preprocess": manifest_payload.get("processing", ""),
                    "reference_type": ref_type_name(ds),
                    "mirror_deleted": bool(args.delete_raw),
                    "sample_errors": [
                        str(e.get("error", ""))[:200]
                        for e in state.data.get("report_errors", [])[:5]
                    ],
                }
                if result.get("accepted_partial"):
                    entry["accepted_partial"] = result["accepted_partial"]
                B.record_result(entry)
            if args.delete_raw:
                _prune_empty_subdirs(mirror_root)
            return 0 if result.get("ok") else 1
        finally:
            lease.release()
            WR.set_disk_hook(None)


def ref_type_name(ds: str) -> str:
    return WR.DATASET_REFERENCE.get(ds, "unknown")


def _dir_bytes(root: Path) -> int:
    if not Path(root).exists():
        return 0
    return sum(p.stat().st_size for p in Path(root).rglob("*") if p.is_file())


if __name__ == "__main__":
    sys.exit(main())

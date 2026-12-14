"""HTTP ZIP64 bundles: read a pinned central directory, then only admitted members.

The directory is metadata. Payloads never materialise as a complete archive;
ZipFile checks the local header and CRC while streaming into a private .part.
"""
from __future__ import annotations

import hashlib
import http.client
import io
import os
import re
import time
import urllib.request
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path

from .acquire import AcquisitionError, CorruptRecording, _disk_free_bytes, _urlopen


@contextmanager
def _range(url, size, start, end, timeout):
    if not 0 <= start < end <= size:
        raise AcquisitionError("invalid ZIP byte interval")
    req = urllib.request.Request(url, headers={
        "Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity",
    })
    with _urlopen(req, timeout) as response:
        expected = f"bytes {start}-{end - 1}/{size}"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise AcquisitionError(f"ZIP server did not return Content-Range {expected}")
        yield response


class _Archive(io.RawIOBase):
    """Seekable directory plus one sequential member stream per source iterator."""

    def __init__(self, size, directory):
        self.size = size
        self.directory = directory
        self.offset = size - len(directory)
        self.position = 0
        self.response = None

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        position = (0, self.position, self.size)[whence] + offset
        if not 0 <= position <= self.size:
            raise OSError("invalid ZIP seek")
        self.position = position
        return position

    def read(self, n=-1):
        if self.position >= self.offset:
            start = self.position - self.offset
            data = self.directory[start:start + n if n >= 0 else None]
        else:
            if self.response is None or not 0 <= self.position - self.cursor <= 65535 or n < 0:
                raise AcquisitionError("ZIP read outside pinned directory or selected member")
            # ZipFile may seek over a local header's 16-bit extra field
            # (timestamps, Zip64 sizes). Consume it on the HTTP stream too.
            skip = self.position - self.cursor
            if skip:
                extra = self.response.read(skip)
                self.cursor += len(extra)
                if self.progress:
                    self.progress(len(extra))
                if len(extra) != skip:
                    raise http.client.IncompleteRead(extra, skip - len(extra))
            data = self.response.read(n)
            if self.progress and data:
                self.progress(len(data))
            self.cursor += len(data)
            if len(data) != n:
                raise http.client.IncompleteRead(data, n - len(data))
        self.position += len(data)
        return data


def zip_index(acq):
    url = str(acq["url"])
    size, length = int(acq["archive_size"]), int(acq["directory_bytes"])
    if not 0 < length <= min(size, 64 << 20):
        raise AcquisitionError("ZIP directory outside 64 MiB metadata bound")
    with _range(url, size, size - length, size, float(acq.get("timeout", 60))) as response:
        directory = response.read(length)
    if hashlib.sha256(directory).hexdigest() != acq["directory_sha256"]:
        raise AcquisitionError("ZIP directory SHA-256 mismatch; verify release before retrying")
    source = _Archive(size, directory)
    archive = zipfile.ZipFile(source)
    infos = sorted(archive.infolist(), key=lambda info: info.header_offset)
    allowed = re.compile(acq.get("member_pattern", ".*"))
    suffixes = tuple(str(s).lower() for s in acq.get("suffixes", ()))
    entries = []
    names = set()
    for i, info in enumerate(infos):
        key = info.filename
        if info.is_dir() or not allowed.fullmatch(key) or (suffixes and not key.lower().endswith(suffixes)):
            continue
        if key in names or key.startswith("/") or "\\" in key or ".." in key.split("/"):
            raise AcquisitionError(f"unsafe or duplicate ZIP path: {key!r}")
        names.add(key)
        end = infos[i + 1].header_offset if i + 1 < len(infos) else source.offset
        if info.flag_bits & 1 or not 0 < info.compress_size < end - info.header_offset:
            raise AcquisitionError(f"invalid or encrypted ZIP member: {key!r}")
        entries.append({
            "relpath": key, "url": url, "size": info.file_size, "archive_size": size,
            "zip_member": (archive, info, end), "crc32": info.CRC,
        })
    if not entries:
        raise AcquisitionError("ZIP index matched no recordings")
    return entries


def download_member(entry, dest, *, timeout=60, reserve_bytes=0, progress=None, reserve=None):
    archive, info, end = entry["zip_member"]
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # ZIP members restart at their local header. A stale partial or failed
    # CRC must not occupy a second bundle's worth of space during the retry.
    part = dest.with_name(dest.name + ".part")
    part.unlink(missing_ok=True)
    if dest.is_file() and dest.stat().st_size == info.file_size:
        crc = 0
        with dest.open("rb") as file:
            while block := file.read(1 << 20):
                crc = zlib.crc32(block, crc)
        if crc == info.CRC:
            return dict(size=info.file_size, bytes_downloaded=0, skipped=True, resumed=False)
    dest.unlink(missing_ok=True)
    if _disk_free_bytes(dest.parent) < info.file_size + reserve_bytes:
        raise AcquisitionError("insufficient space for uncompressed recording")
    source = archive.fp
    received = 0
    for attempt in range(3):
        source.cursor = info.header_offset
        source.progress = progress
        try:
            if reserve:
                reserve(end - info.header_offset)
            with _range(entry["url"], source.size, info.header_offset, end, timeout) as response:
                source.response = response
                with archive.open(info) as member, part.open("wb") as target:
                    while chunk := member.read(1 << 20):
                        target.write(chunk)
                    if target.tell() != info.file_size:
                        raise AcquisitionError("unexpected ZIP member length")
                    target.flush()
                    os.fsync(target.fileno())
            os.replace(part, dest)
            break
        except (http.client.IncompleteRead, ConnectionError, TimeoutError) as exc:
            if attempt == 2:
                raise AcquisitionError("ZIP member transfer interrupted") from exc
            time.sleep(2 ** attempt)
        except (zipfile.BadZipFile, zlib.error) as exc:
            if attempt == 2:
                raise CorruptRecording(f"invalid ZIP member: {info.filename}") from exc
        finally:
            received += source.cursor - info.header_offset
            source.response = source.progress = None
            part.unlink(missing_ok=True)
    return dict(size=info.file_size, bytes_downloaded=received, skipped=False, resumed=False)

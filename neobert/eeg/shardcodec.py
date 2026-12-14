"""Block-compressed shard payload codec (streaming step 5).

Layout of a compressed ``.bin`` shard — self-describing, random-accessible:

```
[compressed block 0][compressed block 1]...[compressed block N-1]
[block index: N x 32-byte entries]
[footer: 32 bytes]
```

footer (little-endian, ``<8sHBBQQQQ``):

- magic ``b"NBSHDC1\\0"`` (8 bytes)
- version ``u16`` = 1
- codec ``u8`` (1 = zstd, 2 = zlib)
- delta flag ``u8`` (1 = delta-of-time encoded before compression)
- n_blocks, n_windows, index_offset, index_length ``u64``

index entry (little-endian, ``<QQQQ``): block offset, compressed length,
raw (decompressed) length, window count.

Design rules (from the streaming plan): blocks hold a small, fixed number of
*whole* windows and decompress independently, so random access never requires
inflating an entire shard; the payload is never a monolithic gzip stream,
which would destroy the random-read machinery.  Delta encoding (differences
over time within each channel, two's-complement int16 wraparound) is a
lossless, exactly invertible transform that substantially improves ratio on
slow EEG drift — it is a per-shard flag, measured by the benchmark harness in
``scripts/benchmark_shard_compression.py``.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

try:
    import zstandard as _zstd

    _HAS_ZSTD = True
except ImportError:  # pragma: no cover - optional dependency
    _zstd = None
    _HAS_ZSTD = False

MAGIC = b"NBSHDC1\x00"
VERSION = 2
# Footer flags (v2): the former boolean delta byte becomes a bitfield so new
# lossless transforms compose without another layout change.
FLAG_DELTA = 1
FLAG_SHUFFLE = 2
FOOTER_STRUCT = struct.Struct("<8sHBBQQQQ")
INDEX_STRUCT = struct.Struct("<QQQQ")
FOOTER_SIZE = FOOTER_STRUCT.size
INDEX_ENTRY_SIZE = INDEX_STRUCT.size

CODEC_ZSTD = 1
CODEC_ZLIB = 2
CODEC_NAMES = {CODEC_ZSTD: "zstd", CODEC_ZLIB: "zlib"}
CODEC_IDS = {v: k for k, v in CODEC_NAMES.items()}

DEFAULT_ZSTD_LEVEL = 3


def codecs_available() -> dict:
    return {"zstd": _HAS_ZSTD, "zlib": True}


def resolve_codec(codec: str) -> int:
    codec = str(codec).lower()
    if codec not in CODEC_IDS:
        raise ValueError(f"codec must be one of {sorted(CODEC_IDS)}, got {codec!r}")
    if codec == "zstd" and not _HAS_ZSTD:
        raise ImportError(
            "zstandard is not installed; use codec='zlib' or `pip install zstandard`"
        )
    return CODEC_IDS[codec]


def delta_encode(raw_i16: np.ndarray) -> np.ndarray:
    """Lossless int16 time-delta encoding, exact under wraparound arithmetic."""
    raw_i16 = np.ascontiguousarray(raw_i16, dtype=np.int16)
    out = np.empty_like(raw_i16)
    out[:, 0] = raw_i16[:, 0]
    if raw_i16.shape[1] > 1:
        # np.diff on int16 wraps in two's complement, which is exactly what
        # cumsum inversion relies on.
        out[:, 1:] = np.diff(raw_i16, axis=1)
    return out


def delta_decode(encoded: np.ndarray) -> np.ndarray:
    return np.cumsum(encoded.astype(np.int16), axis=1, dtype=np.int16)


def shuffle_bytes(raw: bytes, element_size: int = 2) -> bytes:
    """Blosc-style byte shuffle: transpose byte positions across elements.

    For int16 payloads every low byte lands in the first half of the block
    and every high byte in the second — compressors see long runs of the
    sign byte (EEG amplitudes rarely exercise the full int16 range) instead
    of interleaved noise.  Exactly invertible; O(n) with two copies, applied
    per block, so the copies stay block-sized.
    """
    if len(raw) % element_size:
        raise ValueError(
            f"block of {len(raw)} bytes is not a whole number of {element_size}-byte elements"
        )
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, element_size)
    return arr.T.copy().tobytes()


def unshuffle_bytes(blob: bytes, element_size: int = 2) -> bytes:
    """Exact inverse of :func:`shuffle_bytes`."""
    if len(blob) % element_size:
        raise ValueError(
            f"block of {len(blob)} bytes is not a whole number of {element_size}-byte elements"
        )
    arr = np.frombuffer(blob, dtype=np.uint8).reshape(element_size, -1)
    return arr.T.copy().tobytes()


def compress_block(raw: bytes, codec_id: int, level: int = DEFAULT_ZSTD_LEVEL,
                   shuffle: bool = False) -> bytes:
    # Transform order matters: delta is applied per window upstream; the
    # shuffle then groups the (mostly small-magnitude) delta bytes.  Inverse
    # order on decode.
    if shuffle:
        raw = shuffle_bytes(raw)
    if codec_id == CODEC_ZSTD:
        # write_checksum embeds a frame-level xxhash64 so silent bit rot in
        # the block payload is caught at decompress time, not downstream as
        # corrupted EEG.  (zlib already checksummed by format.)
        return _zstd.ZstdCompressor(level=level, write_checksum=True).compress(raw)
    if codec_id == CODEC_ZLIB:
        return zlib.compress(raw, 6)
    raise ValueError(f"unknown codec id {codec_id}")


def decompress_block(blob: bytes, codec_id: int, raw_len: int, shuffle: bool = False) -> bytes:
    if codec_id == CODEC_ZSTD:
        raw = _zstd.ZstdDecompressor().decompress(blob, max_output_size=raw_len)
    elif codec_id == CODEC_ZLIB:
        raw = zlib.decompress(blob)
    else:
        raise ValueError(f"unknown codec id {codec_id}")
    return unshuffle_bytes(raw) if shuffle else raw


def pack_footer(codec_id: int, delta: bool, n_blocks: int, n_windows: int,
                index_offset: int, index_length: int, shuffle: bool = False) -> bytes:
    flags = (FLAG_DELTA if delta else 0) | (FLAG_SHUFFLE if shuffle else 0)
    return FOOTER_STRUCT.pack(
        MAGIC, VERSION, codec_id, flags,
        n_blocks, n_windows, index_offset, index_length,
    )


def unpack_footer(buf: bytes) -> dict:
    magic, version, codec_id, flags, n_blocks, n_windows, index_offset, index_length = (
        FOOTER_STRUCT.unpack(buf)
    )
    if magic != MAGIC:
        raise ValueError("not a compressed shard footer")
    if version not in (1, VERSION) or codec_id not in CODEC_NAMES:
        raise ValueError(f"unsupported shard version or codec: {version}/{codec_id}")
    if flags & ~(FLAG_DELTA if version == 1 else FLAG_DELTA | FLAG_SHUFFLE):
        raise ValueError("unsupported compressed shard flags")
    # v1 files predate the bitfield: their byte was a plain delta boolean,
    # which coincides exactly with FLAG_DELTA — so both versions decode the
    # same way and v1 stays readable without a migration.
    return {
        "version": version,
        "codec_id": codec_id,
        "codec": CODEC_NAMES.get(codec_id, f"unknown:{codec_id}"),
        "delta": bool(flags & FLAG_DELTA),
        "shuffle": bool(flags & FLAG_SHUFFLE) if version >= 2 else False,
        "n_blocks": n_blocks,
        "n_windows": n_windows,
        "index_offset": index_offset,
        "index_length": index_length,
    }


def pack_index(entries: list) -> bytes:
    # entries: iterable of (offset, compressed_len, raw_len, n_windows)
    return b"".join(INDEX_STRUCT.pack(*entry) for entry in entries)


def unpack_index(buf: bytes) -> list:
    if len(buf) % INDEX_ENTRY_SIZE:
        raise ValueError("corrupt block index length")
    return [
        INDEX_STRUCT.unpack(buf[i : i + INDEX_ENTRY_SIZE])
        for i in range(0, len(buf), INDEX_ENTRY_SIZE)
    ]


def read_compressed_header(path) -> dict:
    """Parse footer + block index of a compressed shard.  Raises ValueError
    if the file is not a compressed shard (caller treats it as raw)."""
    with open(path, "rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        if size < FOOTER_SIZE:
            raise ValueError("file too small for a compressed shard footer")
        handle.seek(size - FOOTER_SIZE)
        footer = unpack_footer(handle.read(FOOTER_SIZE))
        if (not footer["n_blocks"]
                or footer["index_length"] != footer["n_blocks"] * INDEX_ENTRY_SIZE
                or footer["index_offset"] + footer["index_length"] != size - FOOTER_SIZE):
            raise ValueError("corrupt compressed shard index bounds")
        handle.seek(footer["index_offset"])
        entries = unpack_index(handle.read(footer["index_length"]))
    offset = windows = 0
    for start, compressed, raw, count in entries:
        if start != offset or not compressed or not count or raw % 2 or raw < 2 * count:
            raise ValueError("corrupt compressed block dimensions or offset")
        offset += compressed
        windows += count
    if offset != footer["index_offset"] or windows != footer["n_windows"]:
        raise ValueError("compressed block index disagrees with footer")
    footer["entries"] = entries
    return footer


def probe_compressed(path) -> bool:
    """True if the payload file carries a compressed-shard footer."""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            if size < FOOTER_SIZE:
                return False
            handle.seek(size - FOOTER_SIZE)
            return handle.read(8) == MAGIC
    except OSError:
        return False

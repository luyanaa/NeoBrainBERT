#!/usr/bin/env python3
"""Compute neobert http_zip config (directory_bytes + directory_sha256) for a remote
ZIP64 archive via HTTP Range reads, then validate by calling remote_zip.zip_index."""
import urllib.request, hashlib, struct, sys

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36",
      "Accept-Encoding": "identity"}

def _range(url, start, end, timeout=60):
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end-1}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()

def compute_http_zip_config(url, archive_size, timeout=60):
    tail_len = min(archive_size, 1 << 20)  # last 1MiB is plenty for CD+EOCD
    base = archive_size - tail_len
    tail = _range(url, base, archive_size, timeout)

    def find(sig):
        return tail.rfind(sig)

    p_eocd = find(b"PK\x05\x06")
    if p_eocd < 0:
        raise RuntimeError("EOCD not found")
    cd_size = struct.unpack("<I", tail[p_eocd+12:p_eocd+16])[0]
    cd_offset = struct.unpack("<I", tail[p_eocd+16:p_eocd+20])[0]

    # ZIP64? locator PK\x06\x07 just before EOCD
    p_loc = find(b"PK\x06\x07")
    if p_loc >= 0 and (cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF):
        zip64_eocd_off = struct.unpack("<Q", tail[p_loc+8:p_loc+16])[0]
        p64 = zip64_eocd_off - base
        if 0 <= p64 < len(tail) and tail[p64:p64+4] == b"PK\x06\x06":
            cd_size = struct.unpack("<Q", tail[p64+40:p64+48])[0]
            cd_offset = struct.unpack("<Q", tail[p64+48:p64+56])[0]

    directory_bytes = archive_size - cd_offset
    directory = _range(url, cd_offset, archive_size, timeout)
    directory_sha256 = hashlib.sha256(directory).hexdigest()
    return {
        "kind": "http_zip", "url": url, "archive_size": archive_size,
        "directory_bytes": directory_bytes, "directory_sha256": directory_sha256,
        "cd_offset": cd_offset, "cd_size": cd_size,
    }

if __name__ == "__main__":
    url = sys.argv[1]; size = int(sys.argv[2])
    cfg = compute_http_zip_config(url, size)
    print("config:", {k: v for k, v in cfg.items() if k != "url"})
    # validate with neobert remote_zip.zip_index
    sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
    from neobert.eeg.remote_zip import zip_index
    acq = dict(cfg)
    acq["suffixes"] = [".vhdr", ".eeg", ".vmrk"]
    acq["timeout"] = 60
    try:
        entries = zip_index(acq)
        print("zip_index OK:", len(entries), "BrainVision members")
        for e in entries[:6]:
            print("   ", e["relpath"], e["size"])
    except Exception as e:
        print("zip_index ERROR:", type(e).__name__, str(e)[:300])

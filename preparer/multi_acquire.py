#!/usr/bin/env python3
"""Multi-platform acquisition: zenodo / figshare / dataverse indexers,
generic HTTP mirror (resume + size verify + disk guard), zip extraction,
and MNE format probing. Entries feed the same Layer-2 ingest as OpenNeuro.

Phase A: MNE-direct formats (.gdf/.edf/.bdf/.set/.vhdr) -> queue for ingest.
Phase B: zip containers -> extract -> probe -> ingest if MNE-readable.
Phase C: .mat / external / wrong-reference datasets -> deferred (documented).
"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, "/home/debian/data/eeg_work")
import batch as B

WORK = Path("/home/debian/data/eeg_work")
MIRRORS = WORK / "mirrors"
MIN_FREE_GB = 45


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def http_get_json(url, timeout=40):
    req = urllib.request.Request(url, headers={"User-Agent": "eeg-batch/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def zenodo_index(record_id):
    rec = http_get_json(f"https://zenodo.org/api/records/{record_id}")
    out = []
    for f in rec.get("files", []):
        out.append({"relpath": f["key"], "url": f["links"]["self"],
                    "size": int(f["size"]),
                    "md5": f.get("checksum", "").replace("md5:", "")})
    return out


def figshare_index(article_id):
    art = http_get_json(f"https://api.figshare.com/v2/articles/{article_id}")
    out = []
    for f in art.get("files", []):
        out.append({"relpath": f["name"], "url": f["download_url"],
                    "size": int(f["size"]), "md5": f.get("computed_md5", "")})
    return out


def dataverse_index(persistent_id, base="https://dataverse.harvard.edu"):
    ds = http_get_json(f"{base}/api/datasets/:persistentId/?persistentId={persistent_id}")
    out = []
    for f in ds["data"]["latestVersion"]["files"]:
        df = f["dataFile"]
        out.append({"relpath": df["filename"],
                    "url": f"{base}/api/access/datafile/{df['id']}",
                    "size": int(df.get("filesize", 0)), "md5": df.get("md5", "")})
    return out


def probe_size(url):
    """Total size via a bytes=0-0 range probe (follows redirects)."""
    req = urllib.request.Request(url, headers={"User-Agent": "eeg-batch/1.0",
                                               "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        cr = r.headers.get("Content-Range", "")
        if "/" in cr:
            return int(cr.split("/")[-1])
        return int(r.headers.get("Content-Length", 0))


def bnci_ofner_index():
    """BNCI 001-2017 (Ofner et al.) per-subject zips. Use lampx.tugraz.at
    DIRECTLY: the bnci-horizon-2020.eu redirect hop throttles python-urllib
    to ~0.6MB/s (curl gets 5MB/s; lampx direct gives urllib 6.2MB/s)."""
    out = []
    for i in range(1, 16):
        for kind in ("ME", "MI"):
            rel = f"S{i:02d}_{kind}.zip"
            url = f"https://lampx.tugraz.at/~bci/database/001-2017/{rel}"
            out.append({"relpath": rel, "url": url, "size": probe_size(url), "md5": ""})
    return out


def nemar_nmt_index():
    """NMT Scalp EEG via NEMAR nm000181 (presigned S3, ~2.8MB/s) instead of
    the throttled Zenodo copy of the same NMT.zip."""
    url = "https://data.nemar.org/nm000181/v1.0.0.zip"
    return [{"relpath": "NMT.zip", "url": url, "size": probe_size(url), "md5": ""}]


def free_gb():
    return shutil.disk_usage(WORK).free / 1024**3


def http_mirror(name, entries, suffixes=None, exclude_tokens=("derivatives", "sourcedata")):
    """Download entries to mirrors/<name> with resume + size verify + disk guard."""
    mirror = MIRRORS / name
    mirror.mkdir(parents=True, exist_ok=True)
    sel = []
    for e in entries:
        low = e["relpath"].lower()
        if any(t in low.split("/") for t in exclude_tokens):
            continue
        if suffixes and not any(low.endswith(s) for s in suffixes):
            continue
        sel.append(e)
    total = sum(e["size"] for e in sel)
    log(f"{name}: {len(sel)} files, {total/1e9:.2f} GB to mirror")
    if free_gb() < MIN_FREE_GB + total / 1024**3:
        log(f"{name}: DISK GUARD stop (free {free_gb():.1f}GB)")
        return None
    done = 0
    for e in sel:
        dest = mirror / e["relpath"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == e["size"]:
            done += e["size"]
            continue
        if free_gb() < MIN_FREE_GB:
            log(f"{name}: DISK GUARD mid-mirror stop (free {free_gb():.1f}GB)")
            return None
        tmp = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(4):
            try:
                req = urllib.request.Request(e["url"], headers={"User-Agent": "eeg-batch/1.0"})
                with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
                    shutil.copyfileobj(r, fh, 1024 * 1024)
                if tmp.stat().st_size != e["size"]:
                    raise IOError(f"size {tmp.stat().st_size} != {e['size']}")
                tmp.replace(dest)
                break
            except Exception as ex:
                log(f"  retry {attempt+1} {e['relpath']}: {str(ex)[:80]}")
                time.sleep(3 * (attempt + 1))
        else:
            log(f"{name}: FAILED {e['relpath']}")
            return None
        done += e["size"]
        if done % (500 * 1024**2) < e["size"]:
            log(f"  {name}: {done/1e9:.2f}/{total/1e9:.2f} GB (free {free_gb():.1f})")
    log(f"{name}: mirror complete ({total/1e9:.2f} GB)")
    return mirror


def extract_zips(mirror, name):
    """Extract all .zip in mirror into mirror/extracted/; delete zips on success."""
    zips = sorted(mirror.rglob("*.zip"))
    if not zips:
        return mirror
    dest = mirror / "extracted"
    dest.mkdir(exist_ok=True)
    for z in zips:
        if free_gb() < MIN_FREE_GB:
            log(f"{name}: DISK GUARD before extract {z.name}")
            return None
        log(f"{name}: extracting {z.name} ({z.stat().st_size/1e9:.2f} GB)")
        try:
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dest)
        except Exception as ex:
            log(f"{name}: EXTRACT FAILED {z.name}: {str(ex)[:100]}")
            return None
        z.unlink()
        log(f"{name}: extracted+deleted {z.name} (free {free_gb():.1f}GB)")
    return dest


def probe_formats(root, name, limit=6):
    """Read headers of up to `limit` EEG-ish files; return extension census + readability."""
    import warnings, logging
    warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
    import mne
    from collections import Counter
    exts = Counter()
    samples = {}
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file():
            continue
        e = p.suffix.lower()
        exts[e] += 1
        if e in (".edf", ".bdf", ".vhdr", ".set", ".gdf", ".fif", ".cnt") and e not in samples:
            samples[e] = p
    log(f"{name}: extension census {dict(exts)}")
    readable = []
    for e, p in samples.items():
        try:
            if e == ".edf": raw = mne.io.read_raw_edf(p, preload=False, verbose="ERROR")
            elif e == ".bdf": raw = mne.io.read_raw_bdf(p, preload=False, verbose="ERROR")
            elif e == ".vhdr": raw = mne.io.read_raw_brainvision(p, preload=False, verbose="ERROR")
            elif e == ".set": raw = mne.io.read_raw_eeglab(p, preload=False, verbose="ERROR")
            elif e == ".gdf": raw = mne.io.read_raw_gdf(p, preload=False, verbose="ERROR")
            elif e == ".fif": raw = mne.io.read_raw_fif(p, preload=False, verbose="ERROR")
            else: raw = mne.io.read_raw_cnt(p, preload=False, verbose="ERROR")
            n = raw.get_data(start=0, stop=min(500, raw.n_times)).shape
            log(f"{name}: READABLE {e} {p.name} ch={len(raw.ch_names)} sfreq={raw.info['sfreq']}")
            readable.append((e, str(p), len(raw.ch_names), raw.info["sfreq"]))
        except Exception as ex:
            log(f"{name}: UNREADABLE {e} {p.name}: {str(ex)[:100]}")
    return readable


# ---------------- Phase A/B queue ----------------
PHASE_A = [
    # name, indexer, args, read suffixes for ingest
    ("ofner_upperlimb", zenodo_index, ("834976",), [".gdf"]),
]
PHASE_B = [
    # name, indexer, args, zip? , suffix filter for mirror
    ("meditation", zenodo_index, ("2536267",), True, [".zip"]),
    ("nmt", zenodo_index, ("10909103",), True, [".zip"]),
    ("chang2025", figshare_index, ("28831730",), True, [".zip"]),
    ("weibo", dataverse_index, ("doi:10.7910/DVN/27306",), True, [".zip"]),
]


# ---------------- unified ordered queue (fast hosts first) ----------------
# Measured from this environment: figshare ~22MB/s, harvard dataverse ~4.4MB/s,
# lampx.tugraz.at (bnci) ~5MB/s, nemar S3 ~2.8MB/s, zenodo ~0.9MB/s (hard throttle).
# (name, phase, indexer, args, is_zip, suffix_filter)
ORDER = [
    ("meditation", "B", zenodo_index, ("2536267",), True, [".zip"]),             # 4.5GB zenodo (no faster mirror known)
    ("ofner_upperlimb", "B", bnci_ofner_index, (), True, [".zip"]),              # 30 zips ~11GB @5MB/s
    ("nmt", "B", nemar_nmt_index, (), True, [".zip"]),                           # 13.4GB @2.8MB/s via NEMAR
]


def main():
    only = set(sys.argv[1:])
    results = {}
    for name, phase, fn, args, is_zip, suffixes in ORDER:
        if only and name not in only:
            continue
        log(f"=== Phase {phase}: {name} ===")
        try:
            entries = fn(*args)
            if name == "meditation":
                entries = [e for e in entries if "_v2" in e["relpath"]]  # skip duplicate v1
        except Exception as ex:
            log(f"{name}: index failed {str(ex)[:100]}")
            results[name] = "index_failed"
            continue
        mirror = http_mirror(name, entries, suffixes=suffixes)
        if mirror is None:
            results[name] = "disk_guard_or_fail"
            continue
        if phase == "A":
            readable = probe_formats(mirror, name)
            results[name] = {"mirror": str(mirror), "readable": readable}
        else:
            root = extract_zips(mirror, name) if is_zip else mirror
            if root is None:
                results[name] = "extract_failed"
                continue
            readable = probe_formats(root, name)
            results[name] = {"root": str(root), "readable": readable}
        (WORK / f"{name}_probe.json").write_text(json.dumps(results[name], indent=2, default=str))
    log("multi_acquire done: " + json.dumps({k: (v if isinstance(v, str) else "probed") for k, v in results.items()}))


if __name__ == "__main__":
    main()

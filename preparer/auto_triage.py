#!/usr/bin/env python3
"""Auto triage for the ordered broad queue.

For each candidate dataset: locate EEG files via its source handler, probe the
smallest one, and classify per ingest_policy (continuous raw only; >=19ch;
>=200Hz; canonical 10-20 names). EDF/BDF are probed by Range-reading the header
(NO full download -> disk-safe even for huge datasets). Small files are fully
downloaded and read with MNE (detects epoched .set via the read_raw error).

Writes triage_results.jsonl and updates ordered_queue.json statuses.
Never ingests here; classification only. Usage:
  python auto_triage.py [row ...]      (default: all queued/zip_based rows)
"""
import json, os, re, sys, struct, shutil, subprocess, tempfile, urllib.request
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
QUEUE = WORK / "ordered_queue.json"
RESULTS = WORK / "triage_results.jsonl"
STAGE = WORK / "stream_staging" / "auto_triage"
PROBE_CAP = 200 * 1024**2          # full-download cap for MNE probe
HEADER_READ = 160 * 1024           # range-read bytes for EDF/BDF header
UA = {"User-Agent": "Mozilla/5.0 (auto-triage)"}

sys.path.insert(0, str(WORK))

def log(m):
    print(m, flush=True)

# ---------- generic HTTP ----------
def http_get(url, timeout=60, header=None):
    req = urllib.request.Request(url, headers={**UA, **(header or {})})
    return urllib.request.urlopen(req, timeout=timeout)

def range_read(url, nbytes, timeout=60):
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes=0-{nbytes-1}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(nbytes)

def download(url, dest, timeout=120):
    with http_get(url, timeout=timeout) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    return dest

# ---------- EDF/BDF header probe (no full download) ----------
def _a(b):
    return b.decode("latin-1").strip()

def edf_header_probe(url):
    """Range-read EDF/BDF header. Returns dict or None."""
    try:
        buf = range_read(url, HEADER_READ)
        if len(buf) < 256:
            return None
        header_bytes = int(_a(buf[184:192]) or 0)
        n_records = int(_a(buf[236:244]) or 0)
        rec_dur = float(_a(buf[244:252]) or 0)
        ns = int(_a(buf[252:256]) or 0)
        if ns <= 0 or header_bytes <= 0 or header_bytes > len(buf):
            return None
        off = 256
        labels = [_a(buf[off + i*16: off + (i+1)*16]) for i in range(ns)]; off += ns*16
        off += ns*80  # transducer
        phys_dim = [_a(buf[off + i*8: off + (i+1)*8]) for i in range(ns)]; off += ns*8
        off += ns*8*4  # phys min/max, dig min/max
        off += ns*80  # prefiltering
        samples = [int(_a(buf[off + i*8: off + (i+1)*8]) or 0) for i in range(ns)]; off += ns*8
        sfreq = (samples[0] / rec_dur) if rec_dur > 0 and samples[0] > 0 else None
        dur = (n_records * rec_dur) if n_records > 0 and rec_dur > 0 else None
        return {"format": "edf/bdf", "n_ch": ns, "sfreq": sfreq, "dur_s": dur,
                "ch_names": labels, "phys_dim": phys_dim[:4], "continuous": True}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:100]}"}

# ---------- MNE full probe (small files; detects epoched) ----------
def mne_probe(path):
    import mne, numpy as np, warnings, logging
    warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
    suffix = Path(path).suffix.lower()
    readers = {".edf": mne.io.read_raw_edf, ".bdf": mne.io.read_raw_bdf,
               ".set": mne.io.read_raw_eeglab, ".fif": mne.io.read_raw_fif,
               ".gdf": mne.io.read_raw_gdf, ".vhdr": mne.io.read_raw_brainvision}
    fn = readers.get(suffix)
    if fn is None:
        return {"error": f"no reader for {suffix}"}
    try:
        raw = fn(str(path), preload=False, verbose="ERROR")
    except Exception as e:
        msg = str(e)
        if "trials" in msg and "read_epochs" in msg:
            return {"format": suffix, "epoched": True, "error": msg[:160]}
        return {"format": suffix, "error": f"{type(e).__name__}: {msg[:160]}"}
    ch = raw.ch_names
    sfreq = float(raw.info["sfreq"])
    dur = raw.n_times / sfreq
    return {"format": suffix, "epoched": False, "continuous": True, "n_ch": len(ch),
            "sfreq": sfreq, "dur_s": round(dur, 1), "ch_names": ch[:12]}

# ---------- canonical 10-20 set ----------
def canon_set():
    try:
        import mne
        m = mne.channels.make_standard_montage("standard_1020")
        return {c.upper() for c in m.ch_names}
    except Exception:
        return set()

CANON = None
def n_canon(names):
    global CANON
    if CANON is None:
        CANON = canon_set()
    return sum(1 for c in names if c.strip().upper() in CANON)

# ---------- source handlers: return list of {url,size,name} ----------
def s3_files(bucket, prefix, suffixes):
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    c = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    out = []
    for page in c.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for o in page.get("Contents", []):
            k = o["Key"]
            if any(k.lower().endswith(s) for s in suffixes) and not any(
                    t in k for t in ("derivatives", "sourcedata")):
                out.append({"url": f"s3://{bucket}/{k}", "size": o["Size"], "name": k,
                            "_s3": (bucket, k)})
    return out

def s3_range_read(fileinfo, nbytes):
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    bucket, key = fileinfo["_s3"]
    c = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    r = c.get_object(Bucket=bucket, Key=key, Range=f"bytes=0-{nbytes-1}")
    return r["Body"].read(nbytes)

def s3_download(fileinfo, dest):
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    bucket, key = fileinfo["_s3"]
    c = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    c.download_file(bucket, key, str(dest))
    return dest

def http_listing_files(base, suffixes):
    with http_get(base) as r:
        html = r.read().decode("utf-8", "ignore")
    out = []
    for m in re.finditer(r'href="([^"]+)"', html):
        h = m.group(1)
        if h.startswith("?") or h.startswith("../") or h.endswith("/"):
            continue
        if any(h.lower().endswith(s) for s in suffixes):
            url = base + h if not h.startswith("http") else h
            out.append({"url": url, "size": None, "name": h})
    return out

def ma_files(source, rid, suffixes):
    import multi_acquire as MA
    if source == "zenodo":
        files = MA.zenodo_index(rid)
    elif source in ("figshare", "figshare_c"):
        files = MA.figshare_index(rid)
    elif source == "dataverse":
        files = MA.dataverse_index(rid)
    else:
        return []
    out = []
    for f in files:
        rp = str(f.get("relpath", ""))
        if any(rp.lower().endswith(s) for s in suffixes):
            out.append({"url": f.get("url"), "size": f.get("size"), "name": rp})
    return out

# ---------- classification ----------
def classify(probe):
    """Return (status, reason) per ingest_policy."""
    if not probe or probe.get("error") and not probe.get("n_ch"):
        if probe and probe.get("epoched"):
            return "ineligible", "epoched (skip per policy)"
        return "probe_failed", (probe or {}).get("error", "no probe")[:120]
    if probe.get("epoched"):
        return "ineligible", "epoched (skip per policy)"
    nch = probe.get("n_ch") or 0
    sf = probe.get("sfreq") or 0
    names = probe.get("ch_names") or []
    if nch < 19:
        return "ineligible", f"only {nch}ch (<19 gate)"
    if sf and sf < 200:
        return "ineligible", f"sfreq {sf:.1f} (<200 gate)"
    nc = n_canon(names)
    if names and nc == 0:
        return "needs_decision", f"0/{len(names)} canonical names: {names[:6]}"
    return "ingestable", f"{nch}ch @ {sf:.0f}Hz, {nc}/{len(names)} canon, dur={probe.get('dur_s')}s"

# ---------- dataset specs (from datasets.json exact url/kind/id) ----------
EEG_SUF = (".edf", ".bdf", ".gdf", ".set", ".fif", ".vhdr")
SPECS = {
    5:   {"name": "MIPDB", "handler": "s3", "bucket": "fcp-indi",
          "prefix": "data/Projects/EEG_Eyetracking_CMI_data/", "suffixes": EEG_SUF},
    88:  {"name": "ChineseEEG-2", "handler": "direct_zip",
          "url": "https://data.nemar.org/nm001331/v1.0.2.zip"},
    31:  {"name": "High-Gamma", "handler": "github",
          "repo": "https://github.com/robintibor/high-gamma-dataset"},
    90:  {"name": "Kara-One", "handler": "http_page",
          "url": "http://www.cs.toronto.edu/~complingweb/data/karaOne/karaOne.html"},
    36:  {"name": "Kaya", "handler": "ma", "source": "figshare_c", "id": "3917698",
          "suffixes": (".mat", ".edf", ".set", ".zip")},
    77:  {"name": "TxState", "handler": "ma", "source": "dataverse", "id": "doi:10.18738/T8/ANS9Q1",
          "suffixes": (".bdf", ".edf", ".set", ".zip")},
    41:  {"name": "Stieger", "handler": "ma", "source": "figshare", "id": "13123148",
          "suffixes": EEG_SUF + (".zip", ".mat")},
    20:  {"name": "AHPHY", "handler": "osf", "id": "R26FH", "suffixes": EEG_SUF + (".zip",)},
    93:  {"name": "THINGS-EEG2", "handler": "osf", "id": "3jk45", "suffixes": EEG_SUF + (".zip",)},
    26:  {"name": "BCI IV-1", "handler": "bnci", "id": "002-2014"},
    43:  {"name": "BNCI2020", "handler": "bnci", "id": "001-2020"},
    101: {"name": "NMED", "handler": "http_listing",
          "url": "https://stacks.stanford.edu/file/druid:jn859kj8079/", "suffixes": EEG_SUF + (".zip", ".tar.gz")},
}

def get_files(spec):
    h = spec["handler"]
    if h == "s3":
        return s3_files(spec["bucket"], spec["prefix"], spec["suffixes"])
    if h == "http_listing":
        return http_listing_files(spec["url"], spec["suffixes"])
    if h == "ma":
        return ma_files(spec["source"], spec["id"], spec["suffixes"])
    return []

def probe_candidate(spec, f):
    """Probe one file. Range-read for large edf/bdf; full MNE for small."""
    name = f["name"]; size = f.get("size") or 0
    url = f["url"]
    is_s3 = "_s3" in f
    low = name.lower()
    # large EDF/BDF/GDF -> range header probe
    if (size > PROBE_CAP or size == 0) and low.endswith((".edf", ".bdf")):
        try:
            if is_s3:
                buf = s3_range_read(f, HEADER_READ)
                return _parse_edf_buf(buf)
            return edf_header_probe(url)
        except Exception as e:
            return {"error": f"range probe {type(e).__name__}: {str(e)[:80]}"}
    # small enough -> full download + MNE
    if size and size > PROBE_CAP:
        return {"error": f"too large to probe ({size/1e6:.0f}MB, non-edf)", "n_ch": None}
    STAGE.mkdir(parents=True, exist_ok=True)
    dest = STAGE / Path(name).name
    try:
        if is_s3:
            s3_download(f, dest)
        else:
            download(url, dest)
        return mne_probe(dest)
    except Exception as e:
        return {"error": f"download/probe {type(e).__name__}: {str(e)[:100]}"}
    finally:
        try:
            dest.unlink()
        except Exception:
            pass

def _parse_edf_buf(buf):
    try:
        header_bytes = int(_a(buf[184:192]) or 0); n_records = int(_a(buf[236:244]) or 0)
        rec_dur = float(_a(buf[244:252]) or 0); ns = int(_a(buf[252:256]) or 0)
        off = 256
        labels = [_a(buf[off+i*16:off+(i+1)*16]) for i in range(ns)]; off += ns*16
        off += ns*80; off += ns*8; off += ns*8*4; off += ns*80
        samples = [int(_a(buf[off+i*8:off+(i+1)*8]) or 0) for i in range(ns)]
        sfreq = samples[0]/rec_dur if rec_dur > 0 and samples[0] > 0 else None
        return {"format": "edf/bdf", "continuous": True, "n_ch": ns, "sfreq": sfreq,
                "dur_s": (n_records*rec_dur if n_records > 0 else None), "ch_names": labels}
    except Exception as e:
        return {"error": f"parse {type(e).__name__}: {str(e)[:80]}"}

def triage_row(row):
    spec = SPECS.get(row)
    q = json.load(open(QUEUE))
    entry = next((e for e in q if e["row"] == row), None)
    name = spec["name"] if spec else (entry or {}).get("name", f"row{row}")
    log(f"\n=== row{row} {name} ===")
    if not spec:
        log("  no spec/handler yet"); return {"row": row, "name": name, "status": "no_spec"}
    h = spec["handler"]
    if h in ("direct_zip", "github", "http_page", "osf", "bnci"):
        log(f"  handler '{h}' not auto-probed in this pass (needs custom logic)")
        return {"row": row, "name": name, "status": "manual_probe_needed", "handler": h}
    try:
        files = get_files(spec)
    except Exception as e:
        log(f"  index failed: {type(e).__name__}: {str(e)[:120]}")
        return {"row": row, "name": name, "status": "index_failed", "error": str(e)[:120]}
    log(f"  {len(files)} EEG files indexed")
    if not files:
        return {"row": row, "name": name, "status": "no_eeg_files"}
    # pick smallest with a size, else first
    sized = [f for f in files if f.get("size")]
    pick = min(sized, key=lambda f: f["size"]) if sized else files[0]
    log(f"  probing: {pick['name']} ({(pick.get('size') or 0)/1e6:.1f}MB)")
    probe = probe_candidate(spec, pick)
    status, reason = classify(probe)
    log(f"  -> {status}: {reason}")
    log("  probe: " + json.dumps(probe, default=str)[:400])
    rec = {"row": row, "name": name, "status": status, "reason": reason,
           "probe": {k: probe.get(k) for k in ("format", "n_ch", "sfreq", "dur_s", "epoched", "continuous")},
           "ch_names": (probe.get("ch_names") or [])[:12], "file": pick["name"]}
    with open(RESULTS, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    # update queue
    if entry is not None:
        entry["status"] = status; entry["flag"] = reason
        json.dump(q, open(QUEUE, "w"), indent=1, ensure_ascii=False)
    return rec

def main():
    rows = [int(a) for a in sys.argv[1:]] or [
        e["row"] for e in json.load(open(QUEUE))
        if e["status"] in ("queued", "zip_based")]
    for r in rows:
        try:
            triage_row(r)
        except Exception as e:
            log(f"row{r} ERROR {type(e).__name__}: {str(e)[:150]}")

if __name__ == "__main__":
    main()

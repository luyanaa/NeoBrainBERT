#!/usr/bin/env python3
"""Robust probe for user-provided NEW sources: SADT(figshare), Kaya(NEMAR), ChineseEEG-2(scidb)."""
import json, sys, urllib.request, urllib.error, shutil
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
STAGE = WORK / "stream_staging" / "new_sources"
STAGE.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}

def log(m): print(m, flush=True)

def get_json(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))

def get_text(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "ignore"), r.status, r.headers.get("Content-Type","")

def download(url, dest, timeout=180):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    return dest

def probe_mat(path):
    """Inspect a .mat file: v7.3(HDF5) vs classic; find EEG-like arrays."""
    out = {"file": str(path), "size_mb": round(path.stat().st_size/1e6,1)}
    # detect HDF5 (v7.3)
    with open(path, "rb") as f:
        head = f.read(8)
    out["is_hdf5"] = head.startswith(b"\x89HDF")
    try:
        if out["is_hdf5"]:
            import h5py, numpy as np
            with h5py.File(path, "r") as h:
                keys = list(h.keys())
                out["format"] = "v7.3/HDF5"; out["keys"] = keys[:20]
                shapes = {}
                def walk(name, obj):
                    if isinstance(obj, h5py.Dataset) and len(obj.shape) >= 2:
                        shapes[name] = list(obj.shape)
                h.visititems(walk)
                out["dataset_shapes"] = dict(list(shapes.items())[:20])
        else:
            import scipy.io as sio, numpy as np
            m = sio.loadmat(str(path), struct_as_record=False, squeeze_me=True)
            keys = [k for k in m.keys() if not k.startswith("__")]
            out["format"] = "classic"; out["keys"] = keys[:20]
            shapes = {}
            for k in keys:
                v = m[k]
                if isinstance(v, np.ndarray) and v.ndim >= 2:
                    shapes[k] = list(v.shape)
                elif hasattr(v, "dtype") and getattr(v, "dtype", None) is not None and hasattr(v, "shape"):
                    try: shapes[k] = list(v.shape)
                    except Exception: pass
            out["array_shapes"] = dict(list(shapes.items())[:20])
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out

# ---------------- SADT figshare 14273687 ----------------
def probe_sadt():
    log("\n=== SADT figshare 14273687 ===")
    try:
        art = get_json("https://api.figshare.com/v2/articles/14273687")
        log("title: " + str(art.get("title"))[:120])
        files = art.get("files", [])
        for f in files:
            log(f"  file: {f.get('name')}  {f.get('size',0)/1e6:.1f}MB  id={f.get('id')}")
        # download the largest/primary data file
        if not files:
            log("  no files"); return
        f0 = max(files, key=lambda x: x.get("size", 0))
        url = f0.get("download_url") or f"https://figshare.com/ndownloader/files/{f0['id']}"
        dest = STAGE / f"sadt_{f0['name']}"
        if not dest.exists():
            log(f"  downloading {f0['name']} ({f0.get('size',0)/1e6:.0f}MB) ...")
            download(url, dest)
        log(f"  downloaded {dest.stat().st_size/1e6:.1f}MB")
        if dest.suffix.lower() == ".mat":
            res = probe_mat(dest)
            log("  MAT probe: " + json.dumps(res, default=str)[:900])
        else:
            log("  non-mat file: " + dest.suffix)
    except Exception as e:
        log(f"  SADT error: {type(e).__name__}: {str(e)[:200]}")

# ---------------- Kaya NEMAR nm001695 ----------------
def probe_kaya():
    log("\n=== Kaya NEMAR nm001695 ===")
    for url in ["https://data.nemar.org/nm001695/",
                "https://nemar.org/api/datasets/nm001695",
                "https://nemar.org/api/dataset/nm001695"]:
        try:
            txt, status, ctype = get_text(url, timeout=40)
            log(f"  {url} -> {status} ({ctype}) len={len(txt)}")
            # show hrefs / json keys
            import re
            hrefs = re.findall(r'href="([^"]+)"', txt)
            if hrefs:
                log("    hrefs: " + str(hrefs[:20]))
            elif txt.strip().startswith("{") or txt.strip().startswith("["):
                log("    json: " + txt[:400])
            else:
                log("    body head: " + txt[:200].replace("\n"," "))
        except Exception as e:
            log(f"  {url} -> {type(e).__name__}: {str(e)[:120]}")

# ---------------- ChineseEEG-2 scidb ----------------
def probe_chineseeg2():
    log("\n=== ChineseEEG-2 scidb.cn ===")
    url = "https://www.scidb.cn/en/detail?dataSetId=cf79be5a415c488b9ebbee97e77a2f16"
    try:
        txt, status, ctype = get_text(url, timeout=40)
        log(f"  detail page -> {status} ({ctype}) len={len(txt)}")
        import re
        # look for download links / file lists / login hints
        for pat in [r'href="([^"]*download[^"]*)"', r'"(https?://[^"]*\.zip[^"]*)"', r'dataSetId[^,]{0,80}']:
            m = re.findall(pat, txt)
            if m:
                log(f"    pattern {pat[:30]}... -> {m[:5]}")
        low = txt.lower()
        log("    has 'login':", "login" in low, "| has 'download':", "download" in low, "| has '.zip':", ".zip" in low)
    except Exception as e:
        log(f"  scidb error: {type(e).__name__}: {str(e)[:200]}")

if __name__ == "__main__":
    which = sys.argv[1:] or ["sadt", "kaya", "chineseeg2"]
    if "sadt" in which: probe_sadt()
    if "kaya" in which: probe_kaya()
    if "chineseeg2" in which: probe_chineseeg2()

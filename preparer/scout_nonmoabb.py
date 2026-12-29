#!/usr/bin/env python3
"""Non-MOABB viability prober: probe BEFORE download to avoid ValidPain2-style waste.
For each non_moabb_queue entry, determine: format ext, real raw size, sfreq, nch, continuous-vs-epoched,
coords resolvability. Sources: nemar (manifest, reliable), openneuro (API), direct URL (Range header).
Read-only; Range-reads headers only (<=64KB), no full downloads."""
import json, os, re, sys, urllib.request, collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/home/debian/data/eeg_work")
WORK = "/home/debian/data/eeg_work"
UA = {"User-Agent": "moabb-ingest/1.0 (research)"}
RAW_EXTS = [".bdf", ".edf", ".vhdr", ".set", ".gdf", ".fif", ".cnt"]

def _norm(s): return re.sub(r"[^a-z0-9]", "", s.lower())
def fetch_json(url, timeout=40):
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read().decode())
def is_raw(f, ext):
    pl = f["path"].lower(); pt = pl.split("/")
    return ("derivatives" not in pt and "sourcedata" not in pt and pl.endswith(ext))
def detect_ext(man):
    cnt = {}
    for f in man:
        p = f["path"].lower(); parts = p.split("/")
        if "derivatives" in parts or "sourcedata" in parts: continue
        for e in RAW_EXTS:
            if p.endswith(e): cnt[e] = cnt.get(e, 0) + 1; break
    return max(cnt, key=cnt.get) if cnt else None

def header_probe(url):
    """Range-read <=64KB. Returns dict with nch, sfreq, labels, continuous guess. EDF/BDF parsed; else partial."""
    out = {}
    try:
        req = urllib.request.Request(url, headers=dict(UA, Range="bytes=0-65535"))
        with urllib.request.urlopen(req, timeout=45) as r:
            data = r.read(65536)
        if len(data) < 256: return {"probe": "too-short"}
        # EDF/BDF fixed header
        try:
            ns = int(data[252:256].decode("ascii", errors="ignore").strip() or 0)
        except Exception:
            ns = 0
        if 0 < ns <= 512:
            out["nch"] = ns
            labels = [data[256+i*16:256+(i+1)*16].decode("ascii", errors="ignore").strip() for i in range(ns)]
            out["labels"] = labels[:12]
            # sfreq: need duration_of_record (offset 244,8) and samples_per_record (field-major near end of header)
            try:
                dur = float(data[244:252].decode("ascii", errors="ignore").strip())
                header_bytes = int(data[184:192].decode("ascii", errors="ignore").strip())
                off = 256 + ns*16 + ns*80 + ns*8*5 + ns*80  # labels+transducer+physdim+physmin+physmax+digmin+digmax+prefilter
                spr = int(data[off:off+8].decode("ascii", errors="ignore").strip())
                if dur > 0 and spr > 0:
                    out["sfreq"] = round(spr / dur, 2)
            except Exception:
                pass
            out["format"] = "edf/bdf"
        else:
            out["format"] = "non-edf (set/vhdr/fif/...)"
        out["probe"] = "ok"
    except Exception as e:
        out["probe"] = f"{type(e).__name__} {str(e)[:50]}"
    return out

def coords_ok(labels):
    try:
        from neobert.eeg.data import coords_from_names
    except Exception:
        return None
    un = []
    for nm in labels:
        try: coords_from_names([nm], strict=True, normalize=False)
        except Exception: un.append(nm)
    return f"{len(labels)-len(un)}/{len(labels)}", un[:6]

def probe_nemar(nid):
    out = {"source": "nemar"}
    try:
        man = fetch_json(f"https://data.nemar.org/{nid}/latest/manifest.json")
    except Exception as e:
        out["error"] = f"manifest {type(e).__name__}"; return out
    out["package_gb"] = round(sum(f.get("size", 0) for f in man) / 1e9, 2)
    ext = detect_ext(man); out["ext"] = ext
    if ext:
        raw = [f for f in man if is_raw(f, ext)]
        out["raw_gb"] = round(sum(f.get("size", 0) for f in raw) / 1e9, 2)
        out["raw_files"] = len(raw)
        if raw:
            big = max(raw, key=lambda f: f.get("size", 0))
            hp = header_probe(big.get("bytes_url", ""))
            out.update(hp)
            if hp.get("labels"):
                co = coords_ok(hp["labels"])
                if co: out["coords"], out["unresolved"] = co
    return out

def probe_openneuro(ds):
    out = {"source": "openneuro"}
    # OpenNeuro files via the dataset's public file tree (S3 HTTPS). Try the files API then s3 listing.
    for url in [f"https://openneuro.org/crn/datasets/{ds}/files",
                f"https://openneuro.org/datasets/{ds}/files"]:
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30)
            txt = r.read().decode("utf-8", "replace")
            files = re.findall(r'"path"\s*:\s*"([^"]+\.(?:edf|bdf|set|vhdr|fif|gz))"', txt)
            if files:
                out["n_files"] = len(files); out["sample_files"] = files[:3]
                out["ext_guess"] = collections.Counter(f.rsplit(".",1)[-1] for f in files).most_common(1)[0][0]
                out["probe"] = "ok-files-listed"
                return out
        except Exception:
            continue
    out["probe"] = "need-manual (openneuro file list API not resolved)"
    return out

def probe_entry(x):
    name = x["name"]; src = (x.get("source") or "").lower(); rid = x.get("id") or ""
    out = {"name": name, "id": rid, "gb_est": x.get("gb")}
    if "nemar" in src or (rid.startswith("nm")):
        nid = rid if rid.startswith("nm") else (src.split()[-1] if "nm" in src else None)
        if nid and nid.startswith("nm"):
            out.update(probe_nemar(nid)); return out
    if "openneuro" in src or rid.startswith("ds"):
        ds = rid if rid.startswith("ds") else None
        if ds:
            out.update(probe_openneuro(ds)); return out
    out["probe"] = f"need-direct-URL (source={src})"
    return out

def main():
    q = json.load(open(f"{WORK}/non_moabb_queue.json"))
    print(f"probing {len(q)} non-MOABB candidates (parallel)...", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for r in ex.map(probe_entry, q):
            results.append(r); print(f"  done {r['name']}: {r.get('probe','?')}", flush=True)
    json.dump(results, open(f"{WORK}/logs/scout_nonmoabb.json", "w"), indent=2, default=str)
    print("\n=== NON-MOABB PROBE RESULTS ===")
    print(f"{'name':<20}{'ext':<6}{'rawGB':>7}{'pkgGB':>7}{'sfreq':>8}{'nch':>5}{'coords':>9}  probe/note")
    for r in results:
        print(f"{r['name']:<20}{str(r.get('ext','')):<6}{str(r.get('raw_gb','')):>7}{str(r.get('package_gb','')):>7}"
              f"{str(r.get('sfreq','')):>8}{str(r.get('nch','')):>5}{str(r.get('coords','')):>9}  {r.get('probe','')} {r.get('error','')}")
    print("saved -> logs/scout_nonmoabb.json")

if __name__ == "__main__":
    main()

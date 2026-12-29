#!/usr/bin/env python3
"""Parallel scout of remaining small MOABB-NEMAR datasets.
For each: fetch manifest (parallel) -> real raw ext/size/package (excl sourcedata+derivatives),
cross-ref local probe distribution class, and HTTP-Range header-probe one raw file for
channel count + channel names -> coords resolvability / >=19ch gate preview.
Read-only; does not download full files or write corpus."""
import json, os, re, sys, urllib.request, collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/home/debian/data/eeg_work")
WORK = "/home/debian/data/eeg_work"
UA = {"User-Agent": "moabb-ingest/1.0 (research)"}
RAW_EXTS = [".bdf", ".edf", ".vhdr", ".set", ".gdf", ".fif", ".cnt"]

def _ds(name):
    return re.sub(r"[^a-z0-9_]", "_", name.lower()).strip("_")

def fetch_json(url, timeout=40):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def is_raw(f, ext):
    pl = f["path"].lower(); pt = pl.split("/")
    return ("derivatives" not in pt and "sourcedata" not in pt and pl.endswith(ext))

def detect_ext(man):
    cnt = {}
    for f in man:
        p = f["path"].lower(); parts = p.split("/")
        if "derivatives" in parts or "sourcedata" in parts:
            continue
        for e in RAW_EXTS:
            if p.endswith(e):
                cnt[e] = cnt.get(e, 0) + 1; break
    return max(cnt, key=cnt.get) if cnt else None

def header_probe(url):
    """HTTP Range read first 64KB; parse EDF/BDF header -> (nch, labels). Fallback None."""
    try:
        req = urllib.request.Request(url, headers=dict(UA, Range="bytes=0-65535"))
        with urllib.request.urlopen(req, timeout=40) as r:
            data = r.read(65536)
        if len(data) < 256:
            return None
        ns = int(data[252:256].decode("ascii", errors="ignore").strip() or 0)
        if ns <= 0 or ns > 512:
            return None
        labels = []
        for i in range(ns):
            lab = data[256 + i*16: 256 + (i+1)*16].decode("ascii", errors="ignore").strip()
            labels.append(lab)
        return ns, labels
    except Exception:
        return None

def coords_ok(labels):
    """Return (n_resolvable, n_total, unresolved_sample) using neobert coords_from_names."""
    try:
        from neobert.eeg.data import coords_from_names
    except Exception:
        return None
    unres = []
    for nm in labels:
        try:
            coords_from_names([nm], strict=True, normalize=False)
        except Exception:
            unres.append(nm)
    return len(labels) - len(unres), len(labels), unres[:6]

def scout_one(item):
    name, nid = item["name"], item["nemar"]
    ds = _ds(name)
    out = {"name": name, "nemar": nid, "ds": ds, "est_gb": item.get("size_gb")}
    try:
        man = fetch_json(f"https://data.nemar.org/{nid}/latest/manifest.json")
    except Exception as e:
        out["error"] = f"manifest: {type(e).__name__} {str(e)[:50]}"; return out
    out["n_files_total"] = len(man)
    out["package_gb"] = round(sum(f.get("size", 0) for f in man) / 1e9, 2)
    ext = detect_ext(man)
    out["ext"] = ext
    if ext:
        raw = [f for f in man if is_raw(f, ext)]
        out["raw_files"] = len(raw)
        out["raw_gb"] = round(sum(f.get("size", 0) for f in raw) / 1e9, 2)
        # header probe on the largest raw file (most representative)
        if raw:
            big = max(raw, key=lambda f: f.get("size", 0))
            hp = header_probe(big.get("bytes_url", ""))
            if hp:
                ns, labels = hp
                out["nch"] = ns
                co = coords_ok(labels)
                if co:
                    out["coords_resolvable"] = f"{co[0]}/{co[1]}"
                    out["unresolved_sample"] = co[2]
                out["ch_sample"] = labels[:8]
            else:
                out["nch"] = "probe-failed"
    return out

def main():
    q = json.load(open(f"{WORK}/moabb_nemar_queue.json"))
    done = set(json.load(open(f"{WORK}/logs/ms_upload_state.json")).get("done", []))
    # local probe distribution class
    probe = {}
    try:
        for e in json.load(open(f"{WORK}/logs/moabb_probe.json")):
            probe[e.get("name", "")] = e.get("class")
    except Exception:
        pass
    # remaining = nemar-matched, not done, not ingested, not in-flight (kumar2024)
    inflight = {"kumar2024"}
    items, seen_nid = [], {}
    for x in q:
        if not x.get("nemar"):
            continue
        ds = _ds(x["name"])
        if ds in done or ds in inflight:
            continue
        if os.path.exists(f"{WORK}/corpus/{ds}/ingest_report.json"):
            continue
        nid = x["nemar"]
        if nid in seen_nid:
            seen_nid[nid]["dup_names"].append(x["name"]); continue
        entry = dict(x); entry["dup_names"] = []
        seen_nid[nid] = entry; items.append(entry)
    print(f"scouting {len(items)} unique NEMAR datasets (parallel)...", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(scout_one, items):
            results.append(r)
            print(f"  done {r['name']}", flush=True)
    # attach probe class + duplicates, sort by real raw size
    for r in results:
        r["probe_class"] = probe.get(r["name"]) or probe.get(r["name"].replace("_", ""))
        nid = r["nemar"]
        if nid in seen_nid and seen_nid[nid]["dup_names"]:
            r["dups"] = seen_nid[nid]["dup_names"]
    def key(r):
        return (r.get("raw_gb") if r.get("raw_gb") is not None else 9e9)
    results.sort(key=key)
    json.dump(results, open(f"{WORK}/logs/scout_moabb_parallel.json", "w"), indent=2, default=str)
    # printable table
    print("\n=== SCOUT RESULTS (sorted by real raw size) ===")
    hdr = f"{'dataset':<22}{'nemar':<10}{'ext':<6}{'rawGB':>7}{'pkgGB':>7}{'rawN':>6}{'nch':>5}{'coords':>9}  class/dups"
    print(hdr); print("-" * len(hdr))
    for r in results:
        if "error" in r:
            print(f"{r['name']:<22}{r['nemar']:<10}{'?':<6}{'?':>7}{'?':>7}{'?':>6}{'?':>5}{'?':>9}  ERROR {r['error']}")
            continue
        dups = (" DUP:" + ",".join(r["dups"])) if r.get("dups") else ""
        print(f"{r['name']:<22}{r['nemar']:<10}{str(r.get('ext')):<6}"
              f"{r.get('raw_gb', '?'):>7}{r.get('package_gb', '?'):>7}{r.get('raw_files', '?'):>6}"
              f"{str(r.get('nch', '?')):>5}{str(r.get('coords_resolvable', '?')):>9}  "
              f"{r.get('probe_class') or ''}{dups}")
    print(f"\nsaved -> logs/scout_moabb_parallel.json")

if __name__ == "__main__":
    main()

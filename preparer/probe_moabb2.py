#!/usr/bin/env python3
"""Focused re-probe for MOABB candidates that failed/emptied in pass 1 due to
parser bugs (NEMAR manifest, OpenNeuro S3, OSF recursion, zenodo timeouts).
For BIDS sources, also fetch one subject's channels.tsv + _eeg.json to read
n_channels and SamplingFrequency for gate pre-filtering (>=19ch, >=200Hz)."""
import json, sys, time, urllib.request, collections
import boto3, botocore

UA = {"User-Agent": "moabb-probe/1.0 (research)"}

def fetch_json(url, timeout=25):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))

def fetch_text(url, timeout=25):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")

_s3 = None
def s3():
    global _s3
    if _s3 is None:
        _s3 = boto3.client("s3", config=botocore.config.Config(signature_version=botocore.UNSIGNED))
    return _s3

RAW = (".edf", ".bdf", ".gdf", ".vhdr", ".eeg", ".fif", ".cnt", ".set", ".fdt", ".mat", ".zip", ".gz")

def ext_of(p):
    n = p.lower()
    for e in (".vhdr", ".vmrk", ".edf", ".bdf", ".gdf", ".fif", ".cnt", ".set", ".fdt", ".mat", ".eeg", ".zip", ".gz", ".tsv", ".json"):
        if n.endswith(e):
            return e
    return "other"

def classify_paths(paths):
    c = collections.Counter(ext_of(p) for p in paths)
    nraw = sum(c[e] for e in (".edf", ".bdf", ".gdf", ".vhdr", ".eeg", ".fif", ".cnt"))
    nset = c.get(".set", 0) + c.get(".fdt", 0)
    nmat = c.get(".mat", 0)
    nzip = c.get(".zip", 0) + c.get(".gz", 0)
    if nraw >= max(nset, nmat, nzip) and nraw > 0:
        cls = "continuous_raw"
    elif nset >= max(nraw, nmat, nzip) and nset > 0:
        cls = "eeglab_set"
    elif nmat >= max(nraw, nset, nzip) and nmat > 0:
        cls = "mat_trial"
    elif nzip > 0:
        cls = "zip_container"
    else:
        cls = "other"
    return cls, dict(c)

# ---------- NEMAR ----------
def probe_nemar(ds):
    meta = fetch_json(f"https://data.nemar.org/{ds}/")
    latest = meta.get("latest")
    man = fetch_json(f"https://data.nemar.org/{ds}/{latest}/manifest.json")
    paths = [f["path"] for f in man]
    total = sum(int(f.get("size", 0) or 0) for f in man)
    cls, counter = classify_paths(paths)
    # gate pre-filter: find one channels.tsv and one *_eeg.json
    nch = sfreq = None
    ch_path = next((p for p in paths if p.endswith("_channels.tsv")), None)
    ej_path = next((p for p in paths if p.endswith("_eeg.json")), None)
    try:
        if ch_path:
            txt = fetch_text(f"https://data.nemar.org/{ds}/{latest}/{ch_path}")
            lines = [l for l in txt.strip().split("\n") if l.strip()]
            nch = len(lines) - 1  # minus header
        if ej_path:
            ej = fetch_json(f"https://data.nemar.org/{ds}/{latest}/{ej_path}")
            sfreq = ej.get("SamplingFrequency")
    except Exception as e:
        pass
    return {"class": cls, "nfiles": len(paths), "gb": round(total/1e9, 2),
            "exts": counter, "nch": nch, "sfreq": sfreq, "latest": latest}

# ---------- OpenNeuro (S3 anonymous) ----------
def probe_openneuro(ds):
    c = s3()
    keys, total = [], 0
    for page in c.get_paginator("list_objects_v2").paginate(Bucket="openneuro.org", Prefix=f"{ds}/"):
        for o in page.get("Contents", []):
            keys.append(o["Key"]); total += o["Size"]
    paths = [k[len(ds)+1:] for k in keys]
    cls, counter = classify_paths(paths)
    nch = sfreq = None
    ch_key = next((k for k in keys if k.endswith("_channels.tsv")), None)
    ej_key = next((k for k in keys if k.endswith("_eeg.json")), None)
    try:
        if ch_key:
            txt = fetch_text(f"https://s3.amazonaws.com/openneuro.org/{ch_key}")
            lines = [l for l in txt.strip().split("\n") if l.strip()]
            nch = len(lines) - 1
        if ej_key:
            ej = fetch_json(f"https://s3.amazonaws.com/openneuro.org/{ej_key}")
            sfreq = ej.get("SamplingFrequency")
    except Exception:
        pass
    return {"class": cls, "nfiles": len(keys), "gb": round(total/1e9, 2),
            "exts": counter, "nch": nch, "sfreq": sfreq}

# ---------- OSF (recurse one level into folders) ----------
def probe_osf(nid):
    names, total = [], 0
    def list_url(url):
        nonlocal total
        d = fetch_json(url)
        for f in d.get("data", []):
            attrs = f.get("attributes", {})
            kind = attrs.get("kind")
            nm = attrs.get("name") or f.get("id", "")
            if kind == "folder":
                fo = f.get("relationships", {}).get("files", {}).get("links", {}).get("related", {}).get("href")
                if fo:
                    try:
                        list_url(fo + "?page[size]=100")
                    except Exception:
                        pass
            else:
                names.append(nm); total += int(attrs.get("size", 0) or 0)
    d = fetch_json(f"https://api.osf.io/v2/nodes/{nid}/files/")
    for prov in d.get("data", []):
        pu = prov.get("relationships", {}).get("files", {}).get("links", {}).get("related", {}).get("href")
        if pu:
            try:
                list_url(pu + "?page[size]=100")
            except Exception:
                pass
    cls, counter = classify_paths(names)
    return {"class": cls, "nfiles": len(names), "gb": round(total/1e9, 2), "exts": counter}

# ---------- zenodo retry ----------
def probe_zenodo(rid):
    d = fetch_json(f"https://zenodo.org/api/records/{rid}")
    files = d.get("files", [])
    names = [f["key"] for f in files]
    total = sum(f.get("size", 0) for f in files)
    cls, counter = classify_paths(names)
    return {"class": cls, "nfiles": len(names), "gb": round(total/1e9, 2), "exts": counter}

CANDS = [
    ("Ma2020", 153, "nemar", "nm000167"),
    ("Forenzo2023", 155, "nemar", "nm000209"),
    ("AguileraRodriguez2025", 176, "nemar", "nm000174"),
    ("EPFLP300", 189, "nemar", "nm000231"),
    ("Kojima2024B", 194, "nemar", "nm000207"),
    ("Speier2017", 197, "nemar", "nm000259"),
    ("BNCI2016_002", 200, "nemar", "nm000243"),
    ("Kaneshiro2015", 205, "nemar", "nm000263"),
    ("Liu2020BETA", 206, "nemar", "nm000129"),
    ("Thielen2021", 220, "nemar", "nm000214"),
    ("MartinezCagigal2023", 221, "nemar", "nm000239"),
    ("Thielen2015", 222, "nemar", "nm000196"),
    ("TrianaGuzman2024", 158, "openneuro", "ds005342"),
    ("Chailloux2020", 198, "openneuro", "ds003190"),
    ("ds000117", 234, "openneuro", "ds000117"),
    ("HAD-MEEG", 242, "openneuro", "ds007353"),
    ("Dreyer2023", 150, "osf", "8tdk5"),
    ("Lee2021Mobile_ERP", 187, "osf", "r7s9b"),
    ("BCIComp2020WalkingERP", 202, "osf", "pq7vb"),
    ("Jeong2020", 154, "zenodo", "19021436"),
    ("Kumar2024", 171, "zenodo", "10694880"),
    ("GuttmannFlury2025_SSVEP", 213, "zenodo", "18971758"),
]

FETCH = {"nemar": probe_nemar, "openneuro": probe_openneuro, "osf": probe_osf, "zenodo": probe_zenodo}

def gate_ok(r):
    nch, sf = r.get("nch"), r.get("sfreq")
    if nch is None or sf is None:
        return "?"
    return "PASS" if (nch >= 19 and sf >= 200) else f"FAIL(ch={nch},sf={sf})"

def main():
    out = []
    for name, row, src, rid in CANDS:
        try:
            r = FETCH[src](rid)
            g = gate_ok(r)
            print(f"{name:24s} row{row:<4} {src:9s} {r['class']:16s} {r['gb']:7.2f}GB nch={r.get('nch')} sf={r.get('sfreq')} gate={g:18s} {dict(sorted(r['exts'].items(), key=lambda x:-x[1])[:3])}")
            r.update({"name": name, "row": row, "source": src, "id": rid, "gate": g})
            out.append(r)
        except Exception as e:
            print(f"{name:24s} row{row:<4} {src:9s} ERROR {type(e).__name__}: {str(e)[:70]}")
            out.append({"name": name, "row": row, "source": src, "id": rid, "class": "error", "error": str(e)[:150]})
        time.sleep(0.3)
    with open("logs/moabb_probe2.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nsaved logs/moabb_probe2.json ({len(out)})")

if __name__ == "__main__":
    main()

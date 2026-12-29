#!/usr/bin/env python3
"""For each continuous-raw MOABB candidate (NEMAR BIDS), fetch one subject's
channels.tsv (channel names) + _eeg.json (sfreq/units) + identify raw file ext,
then test whether channel names resolve via coords_from_names(strict) — the
coords gate that makes-or-breaks ingest."""
import json, sys, time, urllib.request
sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
from neobert.eeg.data import coords_from_names

UA = {"User-Agent": "moabb-probe/1.0 (research)"}

def fetch_json(url, timeout=25):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))

def fetch_text(url, timeout=25):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")

CANDS = [
    ("Speier2017", "nm000259"),
    ("AguileraRodriguez2025", "nm000174"),
    ("EPFLP300", "nm000231"),
    ("Liu2020BETA", "nm000129"),
    ("Thielen2015", "nm000196"),
    ("BNCI2016_002", "nm000243"),
    ("Kojima2024B", "nm000207"),
    ("Ma2020", "nm000167"),
]

RAWEXT = (".edf", ".bdf", ".gdf", ".vhdr", ".eeg", ".cnt", ".set", ".fif", ".mat")

def probe(name, ds):
    meta = fetch_json(f"https://data.nemar.org/{ds}/")
    latest = meta.get("latest")
    man = fetch_json(f"https://data.nemar.org/{ds}/{latest}/manifest.json")
    paths = [f["path"] for f in man]
    # raw data files (exclude derivatives)
    raw = [p for p in paths if p.lower().endswith(RAWEXT) and "derivatives" not in p]
    exts = {}
    for p in raw:
        e = p.lower()[p.lower().rfind("."):]
        exts[e] = exts.get(e, 0) + 1
    ch_path = next((p for p in paths if p.endswith("_channels.tsv") and "derivatives" not in p), None)
    ej_path = next((p for p in paths if p.endswith("_eeg.json") and "derivatives" not in p), None)
    names, sfreq, units = [], None, None
    if ch_path:
        txt = fetch_text(f"https://data.nemar.org/{ds}/{latest}/{ch_path}")
        lines = [l for l in txt.strip().split("\n") if l.strip()]
        hdr = lines[0].split("\t")
        ni = hdr.index("name") if "name" in hdr else 0
        # optional unit column
        ui = hdr.index("units") if "units" in hdr else None
        units_col = []
        for l in lines[1:]:
            cols = l.split("\t")
            names.append(cols[ni])
            if ui is not None and len(cols) > ui:
                units_col.append(cols[ui])
        if units_col:
            units = sorted(set(units_col))
    if ej_path:
        try:
            ej = fetch_json(f"https://data.nemar.org/{ds}/{latest}/{ej_path}")
            sfreq = ej.get("SamplingFrequency")
            if units is None:
                units = ej.get("Units") or ej.get("units")
        except Exception:
            pass
    # coords gate test
    resolve_ok, resolve_fail = [], []
    for nm in names:
        try:
            coords_from_names([nm], strict=True, normalize=False)
            resolve_ok.append(nm)
        except Exception:
            resolve_fail.append(nm)
    return {"name": name, "ds": ds, "latest": latest, "raw_exts": exts,
            "nch": len(names), "sfreq": sfreq, "units": units,
            "names_sample": names[:25], "resolve_ok": len(resolve_ok),
            "resolve_fail": resolve_fail}

def main():
    out = []
    for name, ds in CANDS:
        try:
            r = probe(name, ds)
            gate = "COORDS-OK" if not r["resolve_fail"] else f"COORDS-FAIL({len(r['resolve_fail'])} unresolved)"
            print(f"\n=== {name} ({ds}) ===")
            print(f"  raw_exts={r['raw_exts']}  nch={r['nch']} sfreq={r['sfreq']} units={r['units']}")
            print(f"  coords: ok={r['resolve_ok']} fail={len(r['resolve_fail'])} -> {gate}")
            print(f"  names[{len(r['names_sample'])}]: {r['names_sample']}")
            if r["resolve_fail"]:
                print(f"  UNRESOLVED: {r['resolve_fail'][:20]}")
            out.append(r)
        except Exception as e:
            print(f"\n=== {name} ({ds}) ERROR {type(e).__name__}: {str(e)[:100]}")
            out.append({"name": name, "ds": ds, "error": str(e)[:150]})
        time.sleep(0.3)
    with open("logs/moabb_probe3.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nsaved logs/moabb_probe3.json")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""MOABB block metadata probe: fetch each source's file listing (NO big downloads)
and classify the dominant distribution format.

Format classes:
  continuous_raw : .edf/.bdf/.gdf/.vhdr/.eeg/.fif/.cnt  (candidate for ingest)
  eeglab_set     : .set (continuous OR epoched - needs peek)
  mat_trial      : .mat (usually trial/epoched arrays -> skip per policy)
  zip_container  : .zip (contents unknown without peek; NEMAR zips are BIDS continuous)
  other          : csv/txt/json/pdf/png etc.
"""
import json, sys, time, urllib.request, urllib.error, collections

UA = {"User-Agent": "moabb-probe/1.0 (research)"}

def fetch_json(url, timeout=20):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))

def ext_of(name):
    n = name.lower()
    for e in (".vhdr", ".vmrk", ".eeg", ".edf", ".bdf", ".gdf", ".fif", ".cnt",
              ".set", ".fdt", ".mat", ".zip", ".csv", ".txt", ".json", ".pdf",
              ".png", ".jpg", ".gz", ".tar", ".rar", ".7z", ".dat", ".bdf"):
        if n.endswith(e):
            return e
    return "other"

RAW = {".edf", ".bdf", ".gdf", ".vhdr", ".eeg", ".fif", ".cnt"}
SET = {".set", ".fdt"}
MAT = {".mat"}
ZIP = {".zip", ".gz", ".tar", ".rar", ".7z"}

def classify(exts):
    c = collections.Counter(exts)
    nraw = sum(c[e] for e in RAW)
    nset = sum(c[e] for e in SET)
    nmat = sum(c[e] for e in MAT)
    nzip = sum(c[e] for e in ZIP)
    total = sum(c.values())
    if total == 0:
        return "empty", dict(c)
    # dominant class
    if nraw >= max(nset, nmat, nzip) and nraw > 0:
        cls = "continuous_raw"
    elif nmat >= max(nraw, nset, nzip) and nmat > 0:
        cls = "mat_trial"
    elif nzip >= max(nraw, nset, nmat) and nzip > 0:
        cls = "zip_container"
    elif nset > 0:
        cls = "eeglab_set"
    else:
        cls = "other"
    return cls, dict(c)

# ---- source fetchers: return list of file names ----
def list_zenodo(rid):
    d = fetch_json(f"https://zenodo.org/api/records/{rid}")
    return [f["key"] for f in d.get("files", [])], sum(f.get("size", 0) for f in d.get("files", []))

def list_figshare(aid):
    d = fetch_json(f"https://api.figshare.com/v2/articles/{aid}")
    files = d.get("files", [])
    return [f["name"] for f in files], sum(f.get("size", 0) for f in files)

def list_nemar(ds):
    d = fetch_json(f"https://data.nemar.org/{ds}/")
    # nemar returns a dict; find file entries
    names, total = [], 0
    def walk(o):
        nonlocal total
        if isinstance(o, dict):
            if "name" in o and ("size" in o or "url" in o):
                names.append(o["name"]); total += int(o.get("size", 0) or 0)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(d)
    return names, total

def list_openneuro(ds):
    # openneuro S3 anonymous listing via the dataset's file tree API
    d = fetch_json(f"https://openneuro.org/crn/datasets/{ds}/file-tree")
    names, total = [], 0
    def walk(o):
        nonlocal total
        if isinstance(o, dict):
            if "name" in o and "size" in o:
                names.append(o["name"]); total += int(o.get("size", 0) or 0)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(d)
    return names, total

def list_osf(nid):
    names, total = [], 0
    url = f"https://api.osf.io/v2/nodes/{nid}/files/"
    d = fetch_json(url)
    for prov in d.get("data", []):
        prov_url = prov.get("relationships", {}).get("files", {}).get("links", {}).get("related", {}).get("href")
        if not prov_url:
            continue
        try:
            fd = fetch_json(prov_url + "?page[size]=100")
            for f in fd.get("data", []):
                attrs = f.get("attributes", {})
                nm = attrs.get("name") or f.get("id", "")
                names.append(nm)
                total += int(attrs.get("size", 0) or 0)
        except Exception:
            pass
    return names, total

FETCH = {"zenodo": list_zenodo, "figshare": list_figshare, "nemar": list_nemar,
         "openneuro": list_openneuro, "osf": list_osf}

# ---- candidate list: (name, row, source, id) ----
CANDS = [
    ("Dreyer2023", 150, "osf", "8tdk5"),
    ("Yang2025", 151, "figshare", "22671172"),
    ("Ma2020", 153, "nemar", "nm000167"),
    ("Jeong2020", 154, "zenodo", "19021436"),
    ("Forenzo2023", 155, "figshare", "23677098"),
    ("TrianaGuzman2024", 158, "openneuro", "ds005342"),
    ("GrosseWentrup2009", 163, "zenodo", "1217449"),
    ("Liu2024", 170, "figshare", "21679035"),
    ("Kumar2024", 171, "zenodo", "10694880"),
    ("Yi2025", 172, "figshare", "24123303"),
    ("Liu2025", 173, "zenodo", "18987384"),
    ("GuttmannFlury2025_MI", 174, "zenodo", "18970793"),
    ("HefmiIch2025", 175, "figshare", "28955456"),
    ("AguileraRodriguez2025", 176, "nemar", "nm000174"),
    ("Tavakolan2017", 180, "zenodo", "18967205"),
    ("GuttmannFlury2025_P300", 186, "zenodo", "18978288"),
    ("Lee2021Mobile_ERP", 187, "osf", "r7s9b"),
    ("Zheng2020", 188, "figshare", "12824771"),
    ("EPFLP300", 189, "nemar", "nm000231"),
    ("Cattan2019_VR", 191, "zenodo", "2617085"),
    ("Kojima2024B", 194, "nemar", "nm000207"),
    ("Huebner2017", 195, "zenodo", "192684"),
    ("Simoes2020", 196, "zenodo", "19005186"),
    ("Speier2017", 197, "nemar", "nm000259"),
    ("Chailloux2020", 198, "openneuro", "ds003190"),
    ("RomaniBF2025ERP", 199, "zenodo", "17225966"),
    ("BNCI2016_002", 200, "nemar", "nm000243"),
    ("BCIComp2020WalkingERP", 202, "osf", "pq7vb"),
    ("Zhang2025", 204, "figshare", "27201003"),
    ("Kaneshiro2015", 205, "nemar", "nm000263"),
    ("Liu2020BETA", 206, "nemar", "nm000129"),
    ("Liu2022EldBETA", 207, "figshare", "18032669"),
    ("Kim2025BetaRange", 209, "figshare", "28806815"),
    ("Dong2023", 210, "zenodo", "18847318"),
    ("Han2024Fatigue", 212, "zenodo", "10507229"),
    ("GuttmannFlury2025_SSVEP", 213, "zenodo", "18971758"),
    ("Nakanishi2015", 216, "zenodo", "580485"),
    ("Chen2017SingleFlicker", 217, "zenodo", "580485"),
    ("Kalunga2016", 218, "zenodo", "2392979"),
    ("Wang2021Combined", 219, "zenodo", "18873228"),
    ("Thielen2021", 220, "nemar", "nm000214"),
    ("MartinezCagigal2023", 221, "nemar", "nm000239"),
    ("Thielen2015", 222, "nemar", "nm000196"),
    ("CastillosCVEP", 223, "zenodo", "8255618"),
    ("Nguyen2017", 226, "zenodo", "19502794"),
    ("Hinss2021", 229, "zenodo", "5055046"),
    ("Rodrigues2017", 230, "zenodo", "2348892"),
    ("Pressel2016", 227, "zenodo", "19502780"),
    ("ds000117", 234, "openneuro", "ds000117"),
    ("HAD-MEEG", 242, "openneuro", "ds007353"),
]

def main():
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    results = []
    for name, row, src, rid in CANDS:
        if only and name not in only:
            continue
        fn = FETCH.get(src)
        if not fn:
            print(f"{name:26s} row{row:<4} {src:10s} NO-FETCHER")
            continue
        try:
            names, total = fn(rid)
            exts = [ext_of(n) for n in names]
            cls, counter = classify(exts)
            gb = total / 1e9
            print(f"{name:26s} row{row:<4} {src:10s} {cls:16s} files={len(names):<4} {gb:6.2f}GB  {dict(sorted(counter.items(), key=lambda x:-x[1])[:4])}")
            results.append({"name": name, "row": row, "source": src, "id": rid,
                            "class": cls, "nfiles": len(names), "gb": round(gb, 2),
                            "exts": counter})
        except Exception as e:
            print(f"{name:26s} row{row:<4} {src:10s} ERROR {type(e).__name__}: {str(e)[:60]}")
            results.append({"name": name, "row": row, "source": src, "id": rid, "class": "error", "error": str(e)[:120]})
        time.sleep(0.3)  # be gentle
    with open("logs/moabb_probe.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nsaved logs/moabb_probe.json ({len(results)} entries)")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Comprehensive zip-container probe. Concurrent metadata fetch + curl range tail probe.
Classifies: continuous_raw / mat_trial / eeglab_set / nested_zip / other."""
import json, os, subprocess, sys, tempfile, zipfile
from concurrent.futures import ThreadPoolExecutor

UA = "zipgroup-probe/1.0 (research)"
TAIL = 8 * 1024 * 1024
OUT = "logs/zipgroup_probe.json"

CANDS = [
    ("Tavakolan2017", "zenodo", 18967205),
    ("Simoes2020", "zenodo", 19005186),
    ("Wang2021Combined", "zenodo", 18873228),
    ("CastillosCVEP", "zenodo", 8255618),
    ("Nguyen2017", "zenodo", 19502794),
    ("Hinss2021", "zenodo", 5055046),
    ("Pressel2016", "zenodo", 19502780),
    ("RomaniBF2025ERP", "zenodo", 17225966),
    ("Huebner2017", "zenodo", 192684),
    ("Liu2025", "zenodo", 18987384),
    ("GuttmannFlury2025_MI", "zenodo", 18970793),
    ("GuttmannFlury2025_P300", "zenodo", 18978288),
    ("Han2024Fatigue", "zenodo", 10507229),
    ("Yang2025", "figshare", 22671172),
    ("Liu2024", "figshare", 21679035),
    ("Zheng2020", "figshare", 12824771),
    ("Liu2022EldBETA", "figshare", 18032669),
    ("Forenzo2023", "figshare", 23677098),
]


def sh(args, t=60):
    r = subprocess.run(args, capture_output=True, text=True, timeout=t)
    return r.stdout, r.stderr


def zenodo_files(rid):
    out, _ = sh(["curl", "-s", "-A", UA, "--max-time", "40",
                 f"https://zenodo.org/api/records/{rid}"])
    d = json.loads(out)
    return [(f["key"], f["size"], f["links"]["self"]) for f in d.get("files", [])]


def figshare_files(rid):
    out, _ = sh(["curl", "-s", "-A", UA, "--max-time", "40",
                 f"https://api.figshare.com/v2/articles/{rid}"])
    d = json.loads(out)
    return [(f["name"], f["size"], f["download_url"]) for f in d.get("files", [])]


def get_size(url):
    out, _ = sh(["curl", "-s", "-A", UA, "--max-time", "60", "-r", "0-0",
                 "-o", "/dev/null", "-D", "-", url])
    for line in out.splitlines():
        if line.lower().startswith("content-range:"):
            return int(line.split("/")[-1].strip())
    return None


def probe_zip(url, tail=TAIL):
    tmpdir = tempfile.mkdtemp(prefix="zprobe_")
    try:
        size = get_size(url)
        if not size:
            return None, "no-size"
        tp = os.path.join(tmpdir, "tail.bin")
        code, _ = sh(["curl", "-s", "-A", UA, "--max-time", "120", "-r", f"-{tail}",
                      "-o", tp, "-w", "%{http_code}", url], t=140)
        ntail = os.path.getsize(tp) if os.path.exists(tp) else 0
        if code.strip() not in ("200", "206") or ntail == 0:
            return None, f"tail-fail:{code.strip()}:{ntail}"
        sparse = os.path.join(tmpdir, "s.zip")
        with open(sparse, "wb") as f:
            f.truncate(size)
            f.seek(size - ntail)
            f.write(open(tp, "rb").read())
        try:
            with zipfile.ZipFile(sparse) as z:
                return z.namelist(), None
        except zipfile.BadZipFile as e:
            return None, f"badzip:{e}"
    except Exception as e:
        return None, f"exc:{e}"
    finally:
        subprocess.run(["rm", "-rf", tmpdir])


def classify(names):
    exts = {}
    for n in names:
        e = os.path.splitext(n)[1].lower()
        exts[e] = exts.get(e, 0) + 1
    raw = sum(v for k, v in exts.items() if k in (".edf", ".bdf", ".gdf", ".fif", ".vhdr", ".eeg", ".cnt"))
    mat = exts.get(".mat", 0)
    sett = exts.get(".set", 0)
    zipp = exts.get(".zip", 0)
    if zipp > 0 and raw == 0 and mat == 0 and sett == 0:
        kind = "nested_zip"
    elif raw > 0 and mat == 0 and sett == 0:
        kind = "continuous_raw"
    elif mat > 0 and raw == 0 and sett == 0:
        kind = "mat_trial"
    elif sett > 0 and raw == 0:
        kind = "eeglab_set"
    elif raw > 0:
        kind = "mixed_raw"
    else:
        kind = "other"
    return kind, exts


def probe_one(cand):
    ds, source, rid = cand
    try:
        files = zenodo_files(rid) if source == "zenodo" else figshare_files(rid)
    except Exception as e:
        return ds, {"error": f"meta:{e}"}
    if not files:
        return ds, {"error": "no-files"}
    # pick representative: largest .zip, else largest file
    zips = [f for f in files if f[0].lower().endswith(".zip")]
    rep = max(zips, key=lambda f: f[1]) if zips else max(files, key=lambda f: f[1])
    name, size, url = rep
    # figshare download_url may need /ndownloader suffix handling; use as-is
    names, err = probe_zip(url)
    rec = {"rep_file": name, "rep_size": size, "rep_url": url,
           "total_files": len(files), "total_bytes": sum(f[1] for f in files)}
    if err:
        rec["error"] = err
        # still record file list names for manual inspection
        rec["file_names"] = [f[0] for f in files[:20]]
        return ds, rec
    kind, exts = classify(names)
    rec.update({"kind": kind, "exts": exts, "inner_files": len(names),
                "sample": names[:10]})
    return ds, rec


if __name__ == "__main__":
    os.makedirs("logs", exist_ok=True)
    old = {}
    if os.path.exists(OUT):
        try:
            old = json.load(open(OUT))
            if not isinstance(old, dict):
                old = {}
        except Exception:
            old = {}
    only = sys.argv[1] if len(sys.argv) > 1 else None
    cands = [c for c in CANDS if (not only or c[0] == only)]
    results = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for ds, rec in ex.map(probe_one, cands):
            results[ds] = rec
            kind = rec.get("kind", rec.get("error", "?"))
            print(f"{ds:28s} -> {kind}  {rec.get('exts', rec.get('file_names',''))}", flush=True)
    old.update(results)
    json.dump(old, open(OUT, "w"), indent=1)
    print("SAVED", OUT, flush=True)

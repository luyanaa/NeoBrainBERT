#!/usr/bin/env python3
"""Re-probe unresolved zip candidates. Handles figshare redirect (resolve final signed URL
then range-fetch) and zenodo meta retry (sequential)."""
import json, os, subprocess, sys, tempfile, zipfile

UA = "zipgroup-probe/1.0 (research)"
TAIL = 8 * 1024 * 1024
OUT = "logs/zipgroup_probe.json"


def sh(args, t=90):
    r = subprocess.run(args, capture_output=True, text=True, timeout=t)
    return r.stdout, r.stderr


def resolve(url):
    """Follow redirects, return final effective URL (fresh signed URL for figshare)."""
    out, _ = sh(["curl", "-s", "-o", "/dev/null", "-w", "%{url_effective}", "-L",
                 "--max-time", "40", "-r", "0-0", "-A", UA, url], t=50)
    return out.strip()


def get_size(url):
    final = resolve(url)
    out, _ = sh(["curl", "-s", "-A", UA, "--max-time", "40", "-r", "0-0",
                 "-o", "/dev/null", "-D", "-", final], t=50)
    for line in out.splitlines():
        if line.lower().startswith("content-range:"):
            return int(line.split("/")[-1].strip()), final
    # maybe 200 (no range support) -> content-length
    for line in out.splitlines():
        if line.lower().startswith("content-length:"):
            return int(line.split(":")[-1].strip()), final
    return None, final


def probe_zip(url, tail=TAIL):
    tmpdir = tempfile.mkdtemp(prefix="zprobe_")
    try:
        size, final = get_size(url)
        if not size:
            return None, "no-size"
        # re-resolve for fresh signature, then fetch tail
        final2 = resolve(url)
        tp = os.path.join(tmpdir, "tail.bin")
        code, _ = sh(["curl", "-s", "-A", UA, "--max-time", "120", "-r", f"-{tail}",
                      "-o", tp, "-w", "%{http_code}", final2], t=140)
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
    mat = exts.get(".mat", 0); sett = exts.get(".set", 0); zipp = exts.get(".zip", 0)
    if zipp > 0 and raw == 0 and mat == 0 and sett == 0: kind = "nested_zip"
    elif raw > 0 and mat == 0 and sett == 0: kind = "continuous_raw"
    elif mat > 0 and raw == 0 and sett == 0: kind = "mat_trial"
    elif sett > 0 and raw == 0: kind = "eeglab_set"
    elif raw > 0: kind = "mixed_raw"
    else: kind = "other"
    return kind, exts


def zenodo_files(rid):
    out, _ = sh(["curl", "-s", "-A", UA, "--max-time", "40",
                 f"https://zenodo.org/api/records/{rid}"], t=50)
    d = json.loads(out)
    return [(f["key"], f["size"], f["links"]["self"]) for f in d.get("files", [])]


def figshare_files(rid):
    out, _ = sh(["curl", "-s", "-A", UA, "--max-time", "40",
                 f"https://api.figshare.com/v2/articles/{rid}"], t=50)
    d = json.loads(out)
    return [(f["name"], f["size"], f["download_url"]) for f in d.get("files", [])]


# (ds, source, id, specific_filename_or_None)
TARGETS = [
    ("Simoes2020", "zenodo", 19005186, None),
    ("Wang2021Combined", "zenodo", 18873228, None),
    ("Nguyen2017", "zenodo", 19502794, None),
    ("Liu2025", "zenodo", 18987384, None),
    ("Yang2025", "figshare", 22671172, None),
    ("Liu2024", "figshare", 21679035, "edffile.zip"),
    ("Zheng2020", "figshare", 12824771, None),
    ("Forenzo2023", "figshare", 23677098, None),
]

if __name__ == "__main__":
    os.makedirs("logs", exist_ok=True)
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if not isinstance(old, dict):
        old = {}
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for ds, source, rid, spec in TARGETS:
        if only and ds != only:
            continue
        print(f"=== {ds} ===", flush=True)
        try:
            files = zenodo_files(rid) if source == "zenodo" else figshare_files(rid)
        except Exception as e:
            print(f"  meta ERR: {e}", flush=True)
            old[ds] = {"error": f"meta:{e}"}
            continue
        if not files:
            print("  no files", flush=True); continue
        if spec:
            rep = [f for f in files if f[0] == spec][0]
        else:
            zips = [f for f in files if f[0].lower().endswith(".zip")]
            rep = max(zips, key=lambda f: f[1]) if zips else max(files, key=lambda f: f[1])
        name, size, url = rep
        print(f"  probing {name} ({size})", flush=True)
        names, err = probe_zip(url)
        rec = {"rep_file": name, "rep_size": size, "total_files": len(files),
               "total_bytes": sum(f[1] for f in files),
               "file_names": [f[0] for f in files[:25]]}
        if err:
            print(f"  ERROR: {err}", flush=True)
            rec["error"] = err
        else:
            kind, exts = classify(names)
            print(f"  kind={kind} exts={exts} sample={names[:6]}", flush=True)
            rec.update({"kind": kind, "exts": exts, "inner_files": len(names), "sample": names[:10]})
        old[ds] = rec
        json.dump(old, open(OUT, "w"), indent=1)
    print("SAVED", OUT, flush=True)

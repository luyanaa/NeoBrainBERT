#!/usr/bin/env python3
"""Read-only probe of GIANT_CANDIDATES.md B and H tiers.

No downloads of full datasets, no queue edits, no process wakeups.
B: source census / metadata / minimal Range header reads to verify readiness.
H: read-only local state verification (SIGSTOP, partial, author hold).
Results -> logs/giant_bh_probe.json, logs/giant_bh_probe.log.
"""
import json, re, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
LOG = WORK / "logs" / "giant_bh_probe.log"
OUT = WORK / "logs" / "giant_bh_probe.json"
UA = {"User-Agent": "eeg-corpus-preparer/1.0"}
RAW_EXT = (".edf", ".bdf", ".vhdr", ".eeg", ".set", ".fdt", ".fif", ".cnt", ".gdf", ".mat", ".raw")


def log(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def get_json(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get_text(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "ignore")


def summarize_files(files):
    """files: list of {name, size, url}; returns compact census."""
    import collections
    by_ext = collections.Counter()
    bytes_ext = collections.Counter()
    raws = []
    for f in files:
        nm = str(f.get("name", "")).lower()
        ext = "." + nm.rsplit(".", 1)[-1] if "." in nm else ""
        sz = int(f.get("size") or 0)
        by_ext[ext] += 1
        bytes_ext[ext] += sz
        if ext in RAW_EXT and not any(t in nm for t in ("derivatives", "sourcedata", "results")):
            raws.append((sz, f.get("name"), f.get("url")))
    raws.sort()
    return {
        "n_files": len(files),
        "total_gb": round(sum(int(f.get("size") or 0) for f in files) / 1e9, 2),
        "top_extensions": by_ext.most_common(8),
        "raw_gb": round(sum(b for e, b in bytes_ext.items() if e in RAW_EXT) / 1e9, 2),
        "smallest_raw": [{"name": n, "size": s, "url": u} for s, n, u in raws[:3]],
    }


def openneuro_s3(ds):
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    c = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    files = []
    for page in c.get_paginator("list_objects_v2").paginate(Bucket="openneuro.org", Prefix=ds + "/"):
        for o in page.get("Contents", []):
            k = o["Key"]
            files.append({"name": k, "size": o["Size"],
                          "url": f"https://s3.amazonaws.com/openneuro.org/{k}"})
    return summarize_files(files)


def osf_tree(node, max_depth=3):
    files = []
    def walk(url, depth):
        if depth > max_depth:
            return
        data = get_json(url, timeout=30)
        for item in data.get("data", []):
            a = item["attributes"]
            if a.get("kind") == "folder":
                walk(item["links"]["self"], depth + 1)
            elif a.get("kind") == "file":
                files.append({"name": a.get("name", ""), "size": a.get("size") or 0,
                              "url": item["links"]["self"]})
    walk(f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/", 0)
    return summarize_files(files)


def figshare(article):
    return summarize_files(get_json(f"https://api.figshare.com/v2/articles/{article}").get("files", []))


def zenodo(rec):
    return summarize_files(get_json(f"https://zenodo.org/api/records/{rec}").get("files", []))


def nemar(nid):
    d = get_json(f"https://data.nemar.org/{nid}/")
    latest = d.get("latest")
    man = get_json(f"https://data.nemar.org/{nid}/{latest}/manifest.json") if latest else {}
    entries = man.get("files") or man.get("entries") or []
    if isinstance(entries, dict):
        entries = [{"name": k, **v} for k, v in entries.items()]
    files = [{"name": e.get("name") or e.get("key") or e.get("path", ""),
              "size": e.get("size") or 0, "url": e.get("url") or ""} for e in entries]
    return {"latest": latest, **summarize_files(files)}


def purl(druid):
    d = get_json(f"https://purl.stanford.edu/{druid}.json")
    files = []
    for fs in d["structural"]["contains"]:
        for f in fs.get("structural", {}).get("contains", []):
            files.append({"name": f["filename"], "size": f["size"],
                          "url": f"https://stacks.stanford.edu/file/druid:{druid}/{f['filename']}"})
    return {"title": (d.get("description", {}).get("title") or [{}])[0].get("value"), **summarize_files(files)}


def edf_header(url):
    sys.path.insert(0, str(WORK))
    import auto_triage as AT
    return AT.edf_header_probe(url)


def probe_b():
    results = {}
    tasks = [
        ("zhou2020_nemar", lambda: nemar("nm000237")),
        ("zhou2020_zenodo", lambda: zenodo("18988317")),
        ("openbmi_gigadb", lambda: get_json("https://gigadb.org/dataset/100542") and
         {"note": "GigaDB metadata OK (raw files on Wasabi S3; see verification-report.md)"}),
        ("cross_env", lambda: openneuro_s3("ds007221")),
        ("ahphy", lambda: osf_tree("R26FH")),
        ("chineseeeg", lambda: openneuro_s3("ds004952")),
        ("things2", lambda: osf_tree("3jk45")),
        ("nmed_purl", lambda: purl("jn859kj8079")),
        ("nmed_osf", lambda: osf_tree("g23fh")),
        ("stieger", lambda: figshare("13123148")),
        ("gao2026", lambda: figshare("30227503")),
        ("yang2025", lambda: figshare("22671172")),
        ("jeong2020", lambda: zenodo("19021436")),
        ("rewardpos", lambda: openneuro_s3("ds008730")),
        ("behaviomed", lambda: {ds: openneuro_s3(ds) for ds in
                                ("ds005286", "ds005289", "ds005291", "ds005292", "ds005293")}),
        ("liu2022", lambda: figshare("18032669")),
        ("guttmann_p300", lambda: zenodo("18978288")),
        ("guttmann_ssvep", lambda: zenodo("18971758")),
        ("zuco2", lambda: osf_tree("2urht")),
        ("bnci2020_001", lambda: {"note": "bnci-horizon-2020 001-2020; evidence in MAT_CANDIDATES.md:21"}),
        ("mipdb_census", lambda: {"note": "reuse logs/census_big3.log: 14504 files / 855.5GB"}),
    ]
    for name, fn in tasks:
        t0 = time.time()
        try:
            r = fn()
            results[name] = {"ok": True, "elapsed_s": round(time.time() - t0, 1), "data": r}
            log(f"B {name}: OK ({time.time()-t0:.1f}s) {json.dumps(r, default=str)[:240]}")
        except Exception as e:
            results[name] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            log(f"B {name}: ERROR {type(e).__name__}: {str(e)[:160]}")
    return results


def probe_h():
    out = {}
    ps = subprocess.run(["ps", "-o", "pid,stat,cmd", "-p", "2186001"], capture_output=True, text=True)
    out["nencki_ds004621"] = {"pid_state": ps.stdout.strip().splitlines()[-1] if ps.stdout.strip() else "gone",
                              "untouched": True,
                              "local_bin_gb": round(sum(f.stat().st_size for f in
                                  (WORK / "corpus/ds004621/shards").rglob("*.bin")) / 1e9, 2)}
    rep = WORK / "corpus/ds004718/ingest_report.json"
    d = json.loads(rep.read_text()) if rep.exists() else {}
    out["lpp_ds004718"] = {"status": d.get("status"), "counts": d.get("counts"),
                           "n_errors": len(d.get("errors", [])), "untouched": True}
    out["iowa_ds008768"] = {"author_hold": "2026-10-02 (EEG-Datasets.md:105,700)", "untouched": True}
    for k, v in out.items():
        log(f"H {k}: {json.dumps(v, default=str)[:240]}")
    return out


def main():
    log("START read-only B+H probe (no downloads, no queue changes)")
    res = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "read_only": True,
           "free_gb": round(shutil.disk_usage(WORK).free / 1e9, 1),
           "B": probe_b(), "H": probe_h()}
    OUT.write_text(json.dumps(res, indent=1, default=str))
    ok = sum(1 for v in res["B"].values() if v["ok"])
    log(f"DONE B={ok}/{len(res['B'])} ok, H={len(res['H'])} checked -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

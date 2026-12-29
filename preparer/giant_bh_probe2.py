#!/usr/bin/env python3
"""Second-pass read-only probes for B tier: NEMAR manifest Wasabi S3, BrainVision .vhdr headers."""
import json, re, sys, time, urllib.request
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
OUT = WORK / "logs" / "giant_bh_probe2.json"
LOG = WORK / "logs" / "giant_bh_probe2.log"
UA = {"User-Agent": "eeg-corpus-preparer/1.0"}
sys.path.insert(0, str(WORK))
import auto_triage as AT


def log(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def get_json(url, timeout=30):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return json.load(r)


def vhdr_probe(url):
    buf = AT.range_read(url, 8192, timeout=30).decode("latin-1", "ignore")
    def val(key):
        m = re.search(rf"^{key}\s*=\s*(\S+)", buf, re.M | re.I)
        return m.group(1) if m else None
    nch = val("NumberOfChannels")
    si = val("SamplingInterval")
    return {"n_ch": int(nch) if nch and nch.isdigit() else nch,
            "sfreq": round(1e6 / float(si), 2) if si else None,
            "data_file": val("DataFile"), "data_format": val("DataFormat"),
            "n_channel_infos": len(re.findall(r"^Ch\d+\s*=", buf, re.M | re.I))}


def main():
    res = {}
    # 1. Zhou2020 NEMAR manifest + BDF header
    try:
        d = get_json("https://data.nemar.org/nm000237/")
        ver = d["latest"]
        man = get_json(f"https://data.nemar.org/nm000237/{ver}/manifest.json")
        files = man if isinstance(man, list) else man.get("files", [])
        raws = sorted([f for f in files if str(f.get("path", "")).lower().endswith((".bdf", ".edf"))
                       and "sourcedata" not in str(f.get("path", "")).lower()],
                      key=lambda f: int(f.get("size") or 0))
        info = {"latest": ver, "n_files": len(files), "n_raw": len(raws),
                "raw_gb": round(sum(int(f.get("size") or 0) for f in raws) / 1e9, 2)}
        if raws:
            info["smallest_raw"] = {"path": raws[0]["path"], "size": raws[0]["size"]}
            url = raws[0].get("url") or raws[0].get("bytes_url")
            if url:
                info["header"] = AT.edf_header_probe(url)
        res["zhou2020_nemar"] = info
        log(f"zhou2020_nemar: {json.dumps(info, default=str)[:400]}")
    except Exception as e:
        res["zhou2020_nemar"] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
        log(f"zhou2020_nemar ERROR {e}")

    # 2. OpenBMI Wasabi S3
    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
        c = boto3.client("s3", endpoint_url="https://s3.ap-northeast-1.wasabisys.com",
                         config=Config(signature_version=UNSIGNED))
        prefix = "live/pub/10.5524/100001_101000/100542/"
        objs = []
        for page in c.get_paginator("list_objects_v2").paginate(Bucket="gigadb-datasets", Prefix=prefix):
            objs.extend(page.get("Contents", []))
        exts = {}
        for o in objs:
            e = "." + o["Key"].rsplit(".", 1)[-1] if "." in o["Key"] else ""
            exts[e] = exts.get(e, 0) + 1
        res["openbmi_wasabi"] = {"n_files": len(objs), "total_gb": round(sum(o["Size"] for o in objs) / 1e9, 2),
                                 "exts": exts, "sample_keys": [o["Key"] for o in objs[:5]]}
        log(f"openbmi_wasabi: {json.dumps(res['openbmi_wasabi'], default=str)[:400]}")
    except Exception as e:
        res["openbmi_wasabi"] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
        log(f"openbmi_wasabi ERROR {e}")

    # 3. .vhdr header probes on OpenNeuro B candidates (from first-pass results)
    p1 = json.loads((WORK / "logs/giant_bh_probe.json").read_text())["B"]
    vhdr_targets = {}
    for key in ("cross_env", "chineseeeg", "rewardpos", "behaviomed"):
        data = p1.get(key, {}).get("data", {})
        if key == "behaviomed":
            for ds, v in data.items():
                for cand in v.get("smallest_raw", []):
                    if cand["name"].endswith(".vhdr"):
                        vhdr_targets[f"behaviomed_{ds}"] = cand["url"]
                        break
        else:
            for cand in data.get("smallest_raw", []):
                if cand["name"].endswith(".vhdr"):
                    vhdr_targets[key] = cand["url"]
                    break
    for name, url in vhdr_targets.items():
        try:
            info = vhdr_probe(url)
            res[f"vhdr_{name}"] = {"url": url, **info}
            log(f"vhdr_{name}: {info}")
        except Exception as e:
            res[f"vhdr_{name}"] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
            log(f"vhdr_{name} ERROR {e}")

    # 4. OSF API status recheck
    try:
        get_json("https://api.osf.io/v2/nodes/3jk45/", timeout=15)
        res["osf_api"] = {"status": "OK"}
    except Exception as e:
        res["osf_api"] = {"status": "UPSTREAM_ERROR", "error": f"{type(e).__name__}: {str(e)[:120]}"}
        log(f"osf_api: {res['osf_api']}")

    OUT.write_text(json.dumps(res, indent=1, default=str))
    log(f"DONE -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Probe multi-platform candidate datasets: file lists, sizes, formats."""
import json
import urllib.request

def get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "eeg-batch/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def show(tag, files, limit=8):
    total = sum(f.get("size", 0) for f in files)
    print(f"== {tag}: {len(files)} files, {total/1e9:.2f} GB")
    for f in files[:limit]:
        print(f"   {f.get('size',0)/1e6:10.1f}MB  {f['name']}")
    if len(files) > limit:
        print(f"   ... ({len(files)-limit} more)")

# --- Zenodo candidates ---
for rid, tag in [("2536267", "zenodo:Meditation"), ("834976", "zenodo:UpperLimbs/Ofner"),
                 ("10909103", "zenodo:NMT"), ("14866307", "zenodo:ERP-Core-manifest"),
                 ("192686", "zenodo:bi2014b"), ("192687", "zenodo:bi2015a"),
                 ("594576", "zenodo:bi2015b")]:
    try:
        rec = get(f"https://zenodo.org/api/records/{rid}")
        files = [{"name": f["key"], "size": f["size"]} for f in rec.get("files", [])]
        show(tag, files)
    except Exception as e:
        print(f"== zenodo:{rid} ERR {str(e)[:80]}")

# --- Figshare candidates ---
for aid, tag in [("28831730", "figshare:Chang2025"), ("28740260", "figshare:Zuo2025")]:
    try:
        art = get(f"https://api.figshare.com/v2/articles/{aid}")
        files = [{"name": f["name"], "size": f["size"]} for f in art.get("files", [])]
        show(tag, files)
    except Exception as e:
        print(f"== figshare:{aid} ERR {str(e)[:80]}")

# --- Harvard Dataverse: Weibo ---
try:
    ds = get("https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/27306")
    files = []
    for f in ds["data"]["latestVersion"]["files"]:
        df = f["dataFile"]
        files.append({"name": df["filename"], "size": df.get("filesize", 0),
                      "id": df["id"]})
    show("dataverse:Weibo", files)
except Exception as e:
    print(f"== dataverse:Weibo ERR {str(e)[:80]}")

# --- GitHub: OpenMIIR repo tree ---
try:
    tree = get("https://api.github.com/repos/sstober/openmiir/git/trees/master?recursive=1")
    files = [{"name": t["path"], "size": t.get("size", 0)}
             for t in tree.get("tree", []) if t["type"] == "blob"]
    show("github:OpenMIIR", files, limit=12)
except Exception as e:
    print(f"== github:OpenMIIR ERR {str(e)[:80]}")

# --- OSF: ZuCo ---
try:
    files = []
    url = "https://api.osf.io/v2/nodes/q3zws/files/"
    while url:
        data = get(url)
        for f in data.get("data", []):
            if f["attributes"].get("kind") == "file":
                files.append({"name": f["attributes"]["name"],
                              "size": f["attributes"].get("size", 0)})
        url = data.get("links", {}).get("next")
    show("osf:ZuCo(TopLevel)", files, limit=10)
except Exception as e:
    print(f"== osf:ZuCo ERR {str(e)[:80]}")

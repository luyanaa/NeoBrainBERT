#!/usr/bin/env python3
"""Probe zip-container MOABB candidates WITHOUT full download:
range-read only the zip Central Directory (end of file) to list internal
filenames, then classify content as continuous_raw / eeglab / mat_trial / other.

Usage: python probe_zipgroup.py [--only name1,name2] [--workers-list]
"""
import json, sys, time, urllib.request, urllib.error, zipfile, io, collections

UA = {"User-Agent": "zipgroup-probe/1.0 (research)"}

def fetch_json(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))

class RangeReader:
    """Lazy HTTP-range reader (plain file-like) so zipfile reads only the central directory."""
    def __init__(self, url):
        self.url = url; self.pos = 0; self._size_cache = None; self.range_ok = True
    def _fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, r.read(), r.headers.get("Content-Range", ""), r.headers
    def _get_size(self):
        if self._size_cache is None:
            status, data, cr, h = self._fetch(0, 0)
            if status == 206 and "/" in cr:
                self._size_cache = int(cr.split("/")[-1])
            else:
                self.range_ok = False
                self._size_cache = int(h.get("Content-Length") or len(data))
        return self._size_cache
    def size(self):
        return self._get_size()
    def close(self): pass
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        if whence == 0: self.pos = off
        elif whence == 1: self.pos += off
        else: self.pos = self.size() + off
        return self.pos
    def read(self, n=-1):
        sz = self.size()
        if n is None or n < 0: n = sz - self.pos
        if self.pos >= sz or n == 0: return b""
        end = min(self.pos + n, sz) - 1
        status, data, cr, h = self._fetch(self.pos, end)
        if status == 200 and (end - self.pos + 1) < sz:
            self.range_ok = False  # server sent whole file; can't range
        self.pos += len(data)
        return data

RAW = (".edf", ".bdf", ".gdf", ".vhdr", ".eeg", ".cnt", ".fif")
EEGLAB = (".set", ".fdt")
MAT = (".mat",)

def classify_names(names):
    c = collections.Counter()
    for n in names:
        nl = n.lower()
        if nl.endswith(RAW): c["continuous_raw"] += 1
        elif nl.endswith(EEGLAB): c["eeglab"] += 1
        elif nl.endswith(MAT): c["mat"] += 1
        elif nl.endswith((".csv", ".txt", ".json", ".tsv", ".pdf", ".png", ".md")): c["meta"] += 1
        else: c["other"] += 1
    # dominant content class (ignore meta)
    content = {k: v for k, v in c.items() if k != "meta"}
    if not content:
        cls = "meta_only"
    else:
        cls = max(content, key=content.get)
    return cls, dict(c)

def zenodo_zips(rid):
    d = fetch_json(f"https://zenodo.org/api/records/{rid}")
    out = []
    for f in d.get("files", []):
        key = f.get("key", "")
        if key.lower().endswith((".zip", ".gz", ".tar")):
            url = f.get("links", {}).get("self") or f"https://zenodo.org/api/records/{rid}/files/{key}/content"
            out.append((key, url, int(f.get("size", 0))))
    return out

def figshare_zips(aid):
    d = fetch_json(f"https://api.figshare.com/v2/articles/{aid}")
    out = []
    for f in d.get("files", []):
        nm = f.get("name", "")
        if nm.lower().endswith((".zip", ".gz", ".tar")):
            out.append((nm, f.get("download_url"), int(f.get("size", 0))))
    return out

CANDS = [
    ("Tavakolan2017", "zenodo", "18967205"),
    ("Simoes2020", "zenodo", "19005186"),
    ("Wang2021Combined", "zenodo", "18873228"),
    ("CastillosCVEP", "zenodo", "8255618"),
    ("Nguyen2017", "zenodo", "19502794"),
    ("Hinss2021", "zenodo", "5055046"),
    ("Pressel2016", "zenodo", "19502780"),
    ("RomaniBF2025ERP", "zenodo", "17225966"),
    ("Huebner2017", "zenodo", "192684"),
    ("Liu2025", "zenodo", "18987384"),
    ("GuttmannFlury2025_MI", "zenodo", "18970793"),
    ("GuttmannFlury2025_P300", "zenodo", "18978288"),
    ("Han2024Fatigue", "zenodo", "10507229"),
    ("Yang2025", "figshare", "22671172"),
    ("Liu2024", "figshare", "21679035"),
    ("Zheng2020", "figshare", "12824771"),
    ("Liu2022EldBETA", "figshare", "18032669"),
    ("Forenzo2023", "figshare", "23677098"),
]

def main():
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    results = []
    for name, src, rid in CANDS:
        if only and name not in only:
            continue
        try:
            zips = zenodo_zips(rid) if src == "zenodo" else figshare_zips(rid)
            if not zips:
                print(f"{name:24s} {src:8s} NO-ZIP"); continue
            # probe up to 2 zips (smallest) to classify
            zips.sort(key=lambda x: x[2])
            all_names = []
            used = 0
            for key, url, sz in zips[:2]:
                try:
                    rr = RangeReader(url)
                    with zipfile.ZipFile(rr) as z:
                        all_names.extend(z.namelist())
                    used += 1
                    if not rr.range_ok:
                        print(f"  {name}: server no-range on {key}")
                except Exception as e:
                    print(f"  {name}: zip read err on {key}: {type(e).__name__} {str(e)[:60]}")
            cls, counter = classify_names(all_names)
            total_gb = sum(z[2] for z in zips) / 1e9
            print(f"{name:24s} {src:8s} zips={len(zips):3d} {total_gb:6.2f}GB probed={used} -> {cls:16s} {dict(sorted(counter.items(), key=lambda x:-x[1])[:4])}")
            results.append({"name": name, "source": src, "id": rid, "class": cls,
                            "n_zips": len(zips), "gb": round(total_gb, 2), "internal": counter})
        except Exception as e:
            print(f"{name:24s} {src:8s} ERROR {type(e).__name__}: {str(e)[:70]}")
            results.append({"name": name, "source": src, "id": rid, "class": "error", "error": str(e)[:120]})
        time.sleep(0.3)
    with open("logs/zipgroup_probe.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nsaved logs/zipgroup_probe.json ({len(results)})")

if __name__ == "__main__":
    main()

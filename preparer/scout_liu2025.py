#!/usr/bin/env python3
"""Scout Liu2025 (NEMAR nm000270): assess YIELD through the pipeline.
Downloads a small sample (one BrainVision set + electrodes.tsv), probes coords gate,
signal quality, format readability. Decides add vs drop."""
import json, os, re, collections, urllib.request, shutil, sys

MAN = "/tmp/nm270.json"
if not os.path.exists(MAN):
    urllib.request.urlretrieve("https://data.nemar.org/nm000270/latest/manifest.json", MAN)
m = json.load(open(MAN))
print(f"nfiles={len(m)} total={sum(f['size'] for f in m)/1e9:.1f}GB")

for ext in [".vhdr", ".eeg", ".vmrk", ".bdf", ".edf"]:
    fs = [f for f in m if f["path"].lower().endswith(ext)]
    if fs:
        print(f"  {ext}: n={len(fs)} size={sum(f['size'] for f in fs)/1e9:.2f}GB sample={fs[0]['path']}")

els = [f for f in m if "electrode" in f["path"].lower() or "coordsystem" in f["path"].lower()]
print(f"electrodes/coordsystem files: {len(els)}")
for f in els[:3]:
    print("   ", f["path"], f["size"])

vh = [f for f in m if f["path"].lower().endswith(".vhdr")]
subs = collections.Counter(); ses = collections.Counter()
for f in vh:
    p = f["path"]
    mm = re.search(r"sub-([A-Za-z0-9]+)", p); subs[mm.group(1) if mm else "?"] += 1
    ss = re.search(r"ses-([A-Za-z0-9]+)", p); ses[ss.group(1) if ss else "?"] += 1
print(f"vhdr subjects={len(subs)} sessions={dict(ses)}")
if vh:
    print(f"vhdr size MB range: {min(f['size'] for f in vh)/1e6:.1f} - {max(f['size'] for f in vh)/1e6:.1f}")

# pick smallest vhdr and its sidecars + electrodes for that subject
vh.sort(key=lambda f: f["size"])
sample = vh[0]
sp = sample["path"]
subj = re.search(r"sub-([A-Za-z0-9]+)", sp).group(1)
ses_m = re.search(r"ses-([A-Za-z0-9]+)", sp)
ses = ses_m.group(1) if ses_m else None
print(f"\nSAMPLE: {sp} ({sample['size']/1e6:.1f}MB) sub-{subj} ses-{ses}")

# gather the set: vhdr + eeg + vmrk (same stem) + electrodes.tsv/coordsystem for that sub/ses
stem = sp[:-len(".vhdr")]
tout = "tmp/liu2025_scout"
os.makedirs(tout, exist_ok=True)
def fetch(path):
    dest = os.path.join(tout, os.path.basename(path))
    if os.path.exists(dest):
        return dest
    url = next((f["bytes_url"] for f in m if f["path"] == path), None)
    if not url:
        return None
    req = urllib.request.Request(url, headers={"User-Agent": "moabb-ingest/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as fh:
            shutil.copyfileobj(r, fh, 1024 * 1024)
        return dest
    except Exception as e:
        print("  fetch fail", path, str(e)[:80])
        return None

files_to_get = [sp, stem + ".eeg", stem + ".vmrk"]
# electrodes/coordsystem for this subject (any session)
for f in els:
    if f"sub-{subj}" in f["path"]:
        files_to_get.append(f["path"])
for p in files_to_get:
    r = fetch(p)
    print("  got" if r else "  MISS", p, os.path.getsize(r) if r else "")
print("SCOUT_DOWNLOAD_DONE", tout)

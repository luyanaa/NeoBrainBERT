#!/usr/bin/env python3
"""GrosseWentrup2009 (MPI MI) via NEMAR nm000145 — measured-coords ingest driver.

Source: NEMAR nm000145 (BIDS conversion of Zenodo 1217449, CC-BY-4.0).
Per subject: sub-XX/ses-0/eeg/*_eeg.bdf (128ch@500Hz continuous) +
*_space-CapTrak_electrodes.tsv (128 measured 3D positions, Zebris ultrasound,
units=m, RAS axes) + *_coordsystem.json.

Coords strategy (documented decision 2026-12-23):
- Channel names are plain numbers '1'..'128' -> name resolution impossible.
- The measured positions are the strict-coords source (gate explicitly accepts
  BIDS electrodes.tsv). Axes already match the corpus convention (RAS:
  x right, y anterior, z superior), but the CapTrak origin sits ~7cm BELOW
  the head centre (all electrodes have z>0.02; sphere-fit centre z=+0.071).
- To keep cross-dataset frame consistency, each subject's measured positions
  are mapped onto the corpus reference sphere by a pure similarity transform
  (uniform scale + translation, NO rotation/reflection):
      p' = (p - c_fit) * (R_corpus / R_fit) + c_corpus
  where (c_fit, R_fit) is the least-squares sphere fit of that subject's
  electrodes and (c_corpus, R_corpus) is the sphere of the frozen
  CHANNEL_3D_POSITIONS table expressed in output metres. Individual geometry
  (deviations from sphericity) is preserved; raw .bdf + electrodes.tsv mirrors
  are kept for re-derivation.

Stages: download -> transform (.bdf+montage -> .fif) -> local_ingest
--allow-file-montage. Canary mode limits to sub-1.
"""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

WORK = Path("/home/debian/data/eeg_work")
MIRROR = WORK / "mirrors/grossewentrup2009_nemar"
STAGING = WORK / "stream_staging/grossewentrup2009"
NEMAR = "nm000145"
DS = "grossewentrup2009"

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def fetch_manifest():
    import urllib.request
    with urllib.request.urlopen(f"https://data.nemar.org/{NEMAR}/latest/manifest.json", timeout=40) as r:
        m = json.loads(r.read().decode())
    return m if isinstance(m, list) else m.get("files", [])

def corpus_reference_sphere():
    """Sphere of the frozen CHANNEL_3D_POSITIONS table in output metres."""
    sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
    import neobert.eeg.data as D
    P = np.array(list(D.CHANNEL_3D_POSITIONS.values()), dtype=float)
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c_tab = sol[:3]
    R_tab = float(np.sqrt(sol[3] + (c_tab ** 2).sum()))
    s = D.HEAD_RADIUS_M / D._TEMPLATE_RADIUS
    return c_tab * s, R_tab * s

def fit_sphere(P):
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]
    R = float(np.sqrt(sol[3] + (c ** 2).sum()))
    resid = np.linalg.norm(P - c, axis=1) - R
    return c, R, float(np.abs(resid).mean()), float(np.abs(resid).max())

def read_electrodes(tsv_path):
    lines = tsv_path.read_text(encoding="utf-8-sig").splitlines()
    rows = [l.split("\t") for l in lines[1:] if l.strip()]
    names = [r[0] for r in rows]
    xyz = np.array([[float(r[1]), float(r[2]), float(r[3])] for r in rows])
    return names, xyz

def stage_download(files, canary=False):
    MIRROR.mkdir(parents=True, exist_ok=True)
    by_sub = {}
    for f in files:
        p = f["path"]
        if "/eeg/" not in p:
            continue
        sub = p.split("/")[0]
        if canary and sub != "sub-1":
            continue
        if p.endswith("_electrodes.tsv") or p.endswith("_coordsystem.json") or p.endswith(".bdf"):
            by_sub.setdefault(sub, []).append(f)
    for sub, fl in sorted(by_sub.items()):
        d = MIRROR / sub / "ses-0" / "eeg"
        d.mkdir(parents=True, exist_ok=True)
        for f in fl:
            dest = d / Path(f["path"]).name
            if dest.exists() and f.get("size") and dest.stat().st_size == f["size"]:
                continue
            url = f.get("bytes_url") or f"https://data.nemar.org/{NEMAR}/latest/{f['path']}"
            log(f"  dl {sub}/{dest.name} ({(f.get('size') or 0)/1e6:.0f}MB)")
            r = subprocess.run(["curl", "-gsL", "-m", "1800", "-C", "-", url, "-o", str(dest)])
            if r.returncode != 0:
                log(f"    FAIL rc={r.returncode}")
    log("download done")
    return sorted(by_sub.keys())

TRANSFORM_CODE = '''
import mne, numpy as np, sys, json
sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
mne.set_log_level("ERROR")
from pathlib import Path

elec_tsv, bdf, out_fif, c_corpus_json, R_corpus = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4]), float(sys.argv[5])
c_corpus = np.array(c_corpus_json)

# read electrodes
lines = Path(elec_tsv).read_text(encoding="utf-8-sig").splitlines()
rows = [l.split("\\t") for l in lines[1:] if l.strip()]
names = [r[0] for r in rows]
xyz = np.array([[float(r[1]), float(r[2]), float(r[3])] for r in rows])

# fit sphere on measured positions
P = xyz
A = np.c_[2*P, np.ones(len(P))]; b = (P**2).sum(1)
sol, *_ = np.linalg.lstsq(A, b, rcond=None)
c_fit = sol[:3]; R_fit = float(np.sqrt(sol[3] + (c_fit**2).sum()))
resid = np.linalg.norm(P - c_fit, axis=1) - R_fit
scale = R_corpus / R_fit
xyz_t = (xyz - c_fit) * scale + c_corpus
print(f"[xform] R_fit={R_fit:.4f} c_fit={np.round(c_fit,4)} scale={scale:.4f} resid mean={np.abs(resid).mean()*1000:.1f}mm max={np.abs(resid).max()*1000:.1f}mm")

mont = mne.channels.make_dig_montage(ch_pos={n: tuple(p) for n, p in zip(names, xyz_t)}, coord_frame="head")
raw = mne.io.read_raw_bdf(bdf, preload=True, verbose="ERROR")
print(f"[raw] {len(raw.ch_names)}ch @ {raw.info['sfreq']}Hz dur={raw.n_times/raw.info['sfreq']:.1f}s")
extra = [c for c in raw.ch_names if c not in names]
if extra:
    print(f"[raw] dropping channels not in electrodes.tsv: {extra}")
    raw = raw.drop_channels(extra)
raw.set_montage(mont, match_case=False, on_missing="raise")
raw.save(out_fif, overwrite=True, verbose="ERROR")
print(f"[save] {out_fif}")
'''

def stage_transform(subjects, c_corpus, R_corpus):
    STAGING.mkdir(parents=True, exist_ok=True)
    for sub in subjects:
        d = MIRROR / sub / "ses-0" / "eeg"
        tsv = next(d.glob("*_electrodes.tsv"), None)
        bdf = next(d.glob("*_eeg.bdf"), None)
        if not tsv or not bdf:
            log(f"{sub}: missing tsv/bdf, skip"); continue
        out = STAGING / f"{sub}_ses-0_eeg.fif"
        if out.exists():
            continue
        log(f"{sub}: transform {bdf.name}")
        r = subprocess.run([str(WORK / "venv/bin/python"), "-c", TRANSFORM_CODE,
                            str(tsv), str(bdf), str(out),
                            json.dumps(list(c_corpus)), str(R_corpus)],
                           cwd=WORK, capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": "/home/debian/data/NeoBrainBERT",
                                "TMPDIR": str(WORK / "tmp")})
        for line in (r.stdout + r.stderr).splitlines():
            if line.strip():
                log(f"    {line}")
        if r.returncode != 0:
            log(f"    TRANSFORM FAILED rc={r.returncode}")
    log("transform done")

def stage_ingest(canary=False):
    cmd = [str(WORK / "venv/bin/python"), "-u", str(WORK / "local_ingest.py"),
           "--ds", DS + ("_canary" if canary else ""),
           "--src-dir", str(STAGING), "--ext", ".fif",
           "--subject-regex", r"(?P<subject>sub-[0-9]+)",
           "--units", "uV", "--allow-file-montage"]
    if canary:
        cmd += ["--max-files", "1"]
    log("running: " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=WORK,
                       env={**os.environ, "PYTHONPATH": "/home/debian/data/NeoBrainBERT",
                            "TMPDIR": str(WORK / "tmp")})
    log(f"ingest exit={r.returncode}")
    return r.returncode

if __name__ == "__main__":
    canary = "--canary" in sys.argv
    files = fetch_manifest()
    c_corpus, R_corpus = corpus_reference_sphere()
    log(f"corpus reference sphere: c={np.round(c_corpus,5)} R={R_corpus:.5f}")
    subjects = stage_download(files, canary=canary)
    log(f"subjects: {subjects}")
    stage_transform(subjects, c_corpus, R_corpus)
    if "--download-only" not in sys.argv and "--transform-only" not in sys.argv:
        rc = stage_ingest(canary=canary)
        sys.exit(rc)
    log("DRIVER DONE")

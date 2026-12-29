#!/usr/bin/env python3
"""Dual-line launcher. Waits for the current queue (Chisco/GuttmannFlury/Liu2025) to drain,
then runs LINE 1 = MOABB small datasets via NEMAR, sequential, small-first, auto-detect format.
Each dataset uses the proven moabb_ingest.py (coords probe + auto-exclude + disk guard + verify).
LINE 2 (non-MOABB small) queue is saved separately for parallel launch."""
import json, os, re, subprocess, sys, time, urllib.request

WORK = "/home/debian/data/eeg_work"
PY = f"{WORK}/venv/bin/python"
ENV = dict(os.environ, PYTHONPATH="/home/debian/data/NeoBrainBERT", TMPDIR=f"{WORK}/tmp")

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

CURRENT = ["ds005170", "guttmann_mi", "liu2025"]  # current queue datasets

def active_py_procs():
    """Only real python processes running ingest/download scripts (not bash wrappers)."""
    r = subprocess.run(["ps", "-eo", "comm,cmd"], capture_output=True, text=True).stdout
    pats = ["stream_ingest.py", "bids_ingest.py", "dl_gutm.py", "dl_liu2025.py", "moabb_ingest.py", "dl_wang2021.py", "ms_upload_corpus.py"]
    out = []
    for line in r.splitlines():
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        comm, cmd = parts[0], parts[1]
        if "python" not in comm:
            continue
        for p in pats:
            if p in cmd:
                out.append(p); break
    return out

def wait_current_queue_drain():
    log("waiting for current queue (Chisco/GuttmannFlury/Liu2025) to drain...")
    while True:
        reports_done = all(os.path.exists(f"{WORK}/corpus/{d}/ingest_report.json") for d in CURRENT)
        active = active_py_procs()
        if reports_done and not active:
            log("current queue drained (all ingest_reports present, no active python)")
            return
        time.sleep(60)

def nemar_manifest(nid):
    url = f"https://data.nemar.org/{nid}/latest/manifest.json"
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=40) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            log(f"  manifest fetch retry {nid}: {str(e)[:60]}")
            time.sleep(3)
    return None

RAW_EXTS = [".bdf", ".edf", ".vhdr", ".set", ".gdf", ".fif"]
def detect_ext(man):
    """Dominant raw EEG extension, excluding derivatives/sourcedata."""
    cnt = {}
    for f in man:
        p = f["path"].lower()
        parts = p.split("/")
        if "derivatives" in parts or "sourcedata" in parts:
            continue
        for e in RAW_EXTS:
            if p.endswith(e):
                cnt[e] = cnt.get(e, 0) + 1
                break
    if not cnt:
        return None
    return max(cnt, key=cnt.get)

def done_set():
    return set(json.load(open(f"{WORK}/logs/ms_upload_state.json"))["done"])

def run_line1(max_n=None, only=None):
    q = json.load(open(f"{WORK}/moabb_nemar_queue.json"))
    q = [x for x in q if x.get("nemar")]  # only NEMAR-matched
    if only:
        q = [x for x in q if only.lower() in x["name"].lower()]
    def _ds(name):
        return re.sub(r"[^a-z0-9_]", "_", name.lower()).strip("_")
    done = done_set()
    # drop already-done / already-ingested BEFORE slicing, so --max N means N NEW datasets
    q = [x for x in q if _ds(x["name"]) not in done
         and not os.path.exists(f"{WORK}/corpus/{_ds(x['name'])}/ingest_report.json")]
    q.sort(key=lambda x: x["size_gb"])
    if max_n:
        q = q[:max_n]
    log(f"LINE1 MOABB-NEMAR: {len(q)} new datasets, small-first")
    for item in q:
        name, nid = item["name"], item["nemar"]
        ds = _ds(name)
        man = nemar_manifest(nid)
        if not man:
            log(f"SKIP {ds} ({nid}) no manifest"); continue
        ext = detect_ext(man)
        if not ext:
            log(f"SKIP {ds} ({nid}) no raw ext detected"); continue
        log(f"=== LINE1 {ds} ({nid}) ext={ext} ~{item['size_gb']}GB ===")
        r = subprocess.run([PY, "-u", f"{WORK}/moabb_ingest.py", "--ds", ds, "--nemar", nid,
                            "--ext", ext], cwd=WORK, env=ENV,
                           stdout=open(f"{WORK}/logs/moabbline_{ds}.log", "w"), stderr=subprocess.STDOUT)
        log(f"    {ds} exit={r.returncode}")
        # brief pause to let disk/upload settle
        time.sleep(5)
    log("LINE1 done")

if __name__ == "__main__":
    max_n = None
    only = None
    if "--max" in sys.argv:
        max_n = int(sys.argv[sys.argv.index("--max") + 1])
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    if "--now" not in sys.argv:
        wait_current_queue_drain()
    run_line1(max_n, only)

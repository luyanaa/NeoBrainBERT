"""F09 static adaptation: SIGKILL trainer, restart, verify resume at checkpoint offset.
Uses checkpoint chain (structured truth) not stdout."""
import json, os, re, signal, subprocess, sys, time, glob

ROOT = "/root/NeoBERT"
TRAIN_DIR = f"{ROOT}/logs/rcist/STATIC/train"
LOG = f"{ROOT}/logs/rcist/static_trainer2.log"

def ckpt_steps():
    out = []
    for d in glob.glob(f"{TRAIN_DIR}/checkpoints/checkpoint_*"):
        m = re.search(r"checkpoint_0*(\d+)_", d)
        if m: out.append(int(m.group(1)))
    return sorted(out)

def latest_ckpt():
    try:
        return open(f"{TRAIN_DIR}/latest_checkpoint").read().strip()
    except FileNotFoundError:
        return None

def trainer_pids():
    pids = []
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            cmd = open(f"/proc/{p}/cmdline").read()
            if "train_musa" in cmd or "accelerate" in cmd:
                pids.append(int(p))
        except Exception: pass
    return pids

before = ckpt_steps()
last_ckpt = max(before) if before else 0
print(f"[f09] pre-kill checkpoints: {before[-3:]}, last={last_ckpt}", flush=True)

pids = trainer_pids()
for pid in set(pids):
    try: os.kill(pid, signal.SIGKILL)
    except ProcessLookupError: pass
print(f"[f09] SIGKILL {len(set(pids))} pids at chain tip {last_ckpt}", flush=True)
time.sleep(4)

# restart identical command
env = dict(os.environ, MUSA_VISIBLE_DEVICES="0,1", OMP_NUM_THREADS="4")
cmd = ["accelerate", "launch", "--config_file", "conf/accelerate_eeg_musa.yaml",
       "scripts/train_musa.py", "--config", "conf/eeg_pretraining.yaml",
       "--max-steps", "1500",
       "--set", "data.corpus_dir=data/rcist/static",
       "--set", "trainer.save_steps=20",
       "--set", "trainer.eval_interval=0",
       "--set", "trainer.log_interval=1",
       "--set", "trainer.log_with=tensorboard",
       "--set", "trainer.resume=true",
       "--set", "trainer.output_dir=logs/rcist/STATIC/train"]
logf = open(LOG, "a")
subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT)
print("[f09] trainer relaunched; waiting for chain advance past resume point", flush=True)

# resume must start at exactly last_ckpt; new checkpoints appear at last_ckpt + 20k
deadline = time.time() + 1200
first_new = None
while time.time() < deadline:
    now = ckpt_steps()
    new = [s for s in now if s > last_ckpt]
    if new:
        first_new = min(new)
        break
    time.sleep(15)

if first_new is None:
    print(f"ARM F09: FAIL no chain advance within 20min after relaunch (last={last_ckpt})")
    sys.exit(0)
# perfect resume: first new checkpoint == last_ckpt + 20 (no replay, no skip beyond one interval)
ok = first_new in (last_ckpt + 20,)
print(f"ARM F09: {'PASS' if ok else 'FAIL'} pre_kill_tip={last_ckpt} first_new_ckpt={first_new} expected={last_ckpt+20} chain_before={before[-2:]}")

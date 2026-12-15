"""F10 static adaptation: SIGSTOP rank-1 30s, expect frozen collective + synchronized recovery.
Evidence: step count (from tensorboard or trainer_state) frozen during stop, resumes after CONT."""
import json, os, re, signal, sys, time

ROOT = "/root/NeoBERT"
SKEW = 30

def rank_pids():
    pids = []
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            cmd = open(f"/proc/{p}/cmdline").read()
            if "train_musa.py" in cmd:
                pids.append(int(p))
        except Exception: pass
    return sorted(set(pids))

def state_step():
    try:
        s = json.load(open(f"{ROOT}/logs/rcist/STATIC/train/trainer_state.json"))
        return (s.get("epoch"), s.get("epoch_step"))
    except Exception:
        return (None, None)

def read_ckpt_tip():
    import glob
    out = []
    for d in glob.glob(f"{ROOT}/logs/rcist/STATIC/train/checkpoints/checkpoint_*"):
        m = re.search(r"checkpoint_0*(\d+)_", d)
        if m: out.append(int(m.group(1)))
    return max(out) if out else -1

# use trainer_state mtime freshness as the progress signal: the trainer writes
# state on every checkpoint, but within-epoch progress shows in exposure_state.npz mtime.
def progress_marker():
    try:
        return os.path.getmtime(f"{ROOT}/logs/rcist/STATIC/train/exposure_state.npz")
    except FileNotFoundError:
        return 0.0

ranks = rank_pids()
if len(ranks) < 2:
    print(f"ARM F10: FAIL need 2 ranks, found {len(ranks)}: {ranks}")
    sys.exit(0)
victim = ranks[-1]
print(f"[f10] ranks {ranks}, stopping victim {victim} for {SKEW}s", flush=True)

# baseline: checkpoint tip moves ~20 steps per interval; measure epoch_step drift instead.
e0, s0 = state_step()
os.kill(victim, signal.SIGSTOP)
time.sleep(2)
m_start = progress_marker()
time.sleep(SKEW - 4)
m_end = progress_marker()
e1, s1 = state_step()
frozen_during = (e0, s0) == (e1, s1)
os.kill(victim, signal.SIGCONT)
print(f"[f10] during-stop state ({e0},{s0}) -> ({e1},{s1}) frozen={frozen_during}; SIGCONT sent", flush=True)

# recovery: trainer_state or checkpoints must advance within 6 minutes
deadline = time.time() + 360
recovered = False
while time.time() < deadline:
    time.sleep(10)
    e2, s2 = state_step()
    if (e2, s2) != (e1, s1):
        recovered = True
        print(f"[f10] recovery observed: state -> ({e2},{s2})", flush=True)
        break

ok = frozen_during and recovered
print(f"ARM F10: {'PASS' if ok else 'FAIL'} frozen_during_stop={frozen_during} recovered_after_cont={recovered} skew_secs={SKEW} victim={victim}")

"""F10 exact: SIGSTOP the rank-1 trainer process (not a dataloader worker).
Rank processes are the accelerate launcher's direct children; workers are their children."""
import json, os, re, signal, sys, time

ROOT = "/root/NeoBERT"
SKEW = 30

def ppid_of(pid):
    try:
        stat = open(f"/proc/{pid}/stat").read().split()
        return int(stat[3])
    except Exception:
        return -1

def cmdline(pid):
    try:
        return open(f"/proc/{pid}/cmdline").read().replace("\0", " ")
    except Exception:
        return ""

# rank processes: cmdline has train_musa.py AND parent is the accelerate launcher (or another python trainer spawner)
cands = []
for p in os.listdir("/proc"):
    if not p.isdigit(): continue
    pid = int(p)
    c = cmdline(pid)
    if "train_musa.py" not in c: continue
    pp = ppid_of(pid)
    pc = cmdline(pp) if pp > 0 else ""
    # direct child of accelerate launcher => rank process
    is_rank = "accelerate" in pc
    cands.append((pid, is_rank, pp))

ranks = sorted(pid for pid, is_rank, _ in cands if is_rank)
print(f"[f10x] candidates={cands}", flush=True)
if len(ranks) != 2:
    print(f"ARM F10-EXACT: FAIL need exactly 2 rank pids, got {ranks}")
    sys.exit(0)
victim = ranks[-1]

def state_step():
    try:
        s = json.load(open(f"{ROOT}/logs/rcist/STATIC/train/trainer_state.json"))
        return (s.get("epoch"), s.get("epoch_step"))
    except Exception:
        return (None, None)

e0, s0 = state_step()
os.kill(victim, signal.SIGSTOP)
print(f"[f10x] SIGSTOP rank1 pid={victim} for {SKEW}s at state ({e0},{s0})", flush=True)
time.sleep(SKEW)
e1, s1 = state_step()
frozen = (e0, s0) == (e1, s1)
os.kill(victim, signal.SIGCONT)
print(f"[f10x] state during stop: ({e0},{s0}) -> ({e1},{s1}) frozen={frozen}; SIGCONT", flush=True)

deadline = time.time() + 360
recovered = False
while time.time() < deadline:
    time.sleep(10)
    e2, s2 = state_step()
    if (e2, s2) != (e1, s1):
        recovered = True
        break

ok = frozen and recovered
print(f"ARM F10-EXACT: {'PASS' if ok else 'FAIL'} victim_rank_pid={victim} frozen={frozen} recovered={recovered} skew={SKEW}s state_recovered=({e2},{s2})")

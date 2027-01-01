#!/usr/bin/env python3
"""Sequential Option B launcher: NeoBrainBERT-29M v0.2 Safe -> Guard (seed 42, 5e-4, 11k steps).

Verifies Safe COMPLETED + published l2_FINAL before launching Guard, triggers
throttled private backup (L1 + pinned L2) for each arm in detached screens,
verifies bit-exact Step-0 init identity between Safe and Guard, and writes
a side-by-side 3-budget summary JSON.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _spawn_backup_screen(variant: str, seed: int, arch_dir: Path, pinned_l2_dir: Path, proof_path: Path) -> str:
    screen_name = f"backup_29m_v0_2_{variant}_s{seed}"
    prefix = f"v0.2/{variant}_s{seed}"
    log_path = arch_dir.parent / f"backup_29m_v0_2_{variant}_s{seed}.log"
    cmd = (
        f"cd {REPO_ROOT} && nice -n 19 ionice -c 3 python3 -u scripts/v0_2_29m/backup_29m_v0_2_private.py "
        f"--arch-dir {arch_dir} --pinned-l2-dir {pinned_l2_dir} --prefix {prefix} "
        f"--proof-path {proof_path} --cleanup-stage 2>&1 | tee {log_path}"
    )
    subprocess.check_call(["screen", "-dmS", screen_name, "bash", "-lc", cmd])
    print(f"[dual_seq] spawned detached backup screen {screen_name} -> {prefix}", flush=True)
    return screen_name


def _run_variant(variant: str, *, lr: float, max_steps: int, warmup_steps: int, save_steps: int, seed: int) -> Dict[str, Any]:
    logs_root = Path(f"/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/{variant}")
    arch_dir = Path(f"/root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_{variant}")
    cmd = [
        sys.executable, "-u", "scripts/v0_2_29m/run_29m_v0_2_main.py",
        "--variant", variant,
        "--lr", str(lr),
        "--max-steps", str(max_steps),
        "--warmup-steps", str(warmup_steps),
        "--save-steps", str(save_steps),
        "--seed", str(seed),
        "--logs-root", str(logs_root),
        "--arch-dir", str(arch_dir),
    ]
    print(f"[dual_seq] === launching {variant} (seed={seed}, lr={lr}, steps={max_steps}, warmup={warmup_steps}) ===", flush=True)
    rc = subprocess.call(cmd, cwd=str(REPO_ROOT))
    status_path = logs_root / "run_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {"terminal_state": "MISSING"}
    if rc != 0 or status.get("terminal_state") != "COMPLETED" or not status.get("published_l2_final"):
        raise RuntimeError(f"{variant} did not reach verified COMPLETED state: rc={rc}, status={status}")
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--max-steps", type=int, default=11000)
    parser.add_argument("--warmup-steps", type=int, default=990)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    safe_status = _run_variant(
        "safe", lr=args.lr, max_steps=args.max_steps,
        warmup_steps=args.warmup_steps, save_steps=args.save_steps, seed=args.seed,
    )
    safe_arch = Path("/root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_safe")
    safe_l2 = Path("/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/safe/pinned_l2")
    safe_proof = Path("/root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_safe_backup_proof.json")
    safe_backup_screen = _spawn_backup_screen("safe", args.seed, safe_arch, safe_l2, safe_proof)

    guard_status = _run_variant(
        "guard", lr=args.lr, max_steps=args.max_steps,
        warmup_steps=args.warmup_steps, save_steps=args.save_steps, seed=args.seed,
    )
    guard_arch = Path("/root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_guard")
    guard_l2 = Path("/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/guard/pinned_l2")
    guard_proof = Path("/root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_guard_backup_proof.json")
    guard_backup_screen = _spawn_backup_screen("guard", args.seed, guard_arch, guard_l2, guard_proof)

    s0_safe = safe_arch / "T29V2_000000M" / "student.safetensors"
    s0_guard = guard_arch / "T29V2_000000M" / "student.safetensors"
    step0_sha_safe = _sha256_file(s0_safe) if s0_safe.is_file() else None
    step0_sha_guard = _sha256_file(s0_guard) if s0_guard.is_file() else None

    summary = {
        "schema": "neobrainbert-29m-v0-2-dual-summary/1",
        "started_utc": started_utc,
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": args.seed,
        "lr": args.lr,
        "max_steps": args.max_steps,
        "warmup_steps": args.warmup_steps,
        "save_steps": args.save_steps,
        "step0_init_sha256_safe": step0_sha_safe,
        "step0_init_sha256_guard": step0_sha_guard,
        "step0_init_identical": (step0_sha_safe is not None and step0_sha_safe == step0_sha_guard),
        "safe": {"status": safe_status, "backup_screen": safe_backup_screen, "proof_path": str(safe_proof)},
        "guard": {"status": guard_status, "backup_screen": guard_backup_screen, "proof_path": str(guard_proof)},
    }
    out = Path("/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/dual_run_summary.json")
    _write_json_atomic(out, summary)
    print(f"[dual_seq] BOTH ARMS COMPLETED. step0_identical={summary['step0_init_identical']}. summary={out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

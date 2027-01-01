#!/usr/bin/env python3
"""Throttled, read-only L1 milestone puller for NeoBrainBERT-29M v0.2.

Pulls verified immutable L1 bundles from remote ``seeta-neobert`` into local
gitignored ``checkpoints/NeoBrainBERT-29M-v0.2/<variant>/``.

Safety guarantees:
  - Read-only against the remote host (never modifies or deletes remote files).
  - Uses ``rsync -az --bwlimit=<kbps>`` into a temporary directory, validates
    ``SHA256SUMS`` via ``checkpoint_utils.read_l1_metrics(..., verify=True)``,
    and atomically moves into place with ``os.replace``.
  - Skips any local bundle that already passes full ``SHA256SUMS`` verification.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v0_2_29m.checkpoint_utils import read_l1_metrics

DEFAULT_MILESTONES = "0M,500M,1000M,1500M,2000M,FINAL"
DEFAULT_HOST = "seeta-neobert"
DEFAULT_REMOTE_ARCH_ROOT = "/root/autodl-tmp/NeoBERT_archive"
DEFAULT_LOCAL_ROOT = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.2"
_SHORT_M_RE = re.compile(r"^(\d+)M$", re.IGNORECASE)


def resolve_milestone_names(requested: Sequence[str], available_remote: Sequence[str]) -> List[str]:
    """Resolve user milestone tokens (``0M``, ``500M``, ``FINAL``, exact dir) against remote names."""
    avail = sorted({str(x).strip().rstrip("/") for x in available_remote if str(x).strip()})
    avail_set = set(avail)
    resolved: List[str] = []
    seen = set()

    for raw in requested:
        tok = str(raw).strip().rstrip("/")
        if not tok:
            continue
        if tok.upper() == "FINAL":
            finals = [name for name in avail if name.endswith("_FINAL")]
            if len(finals) == 0:
                raise FileNotFoundError(f"Requested FINAL milestone, but no *_FINAL bundle found in {avail}")
            if len(finals) > 1:
                raise ValueError(f"Ambiguous FINAL milestones found remotely: {finals}")
            name = finals[0]
        elif (m := _SHORT_M_RE.match(tok)) is not None:
            num = int(m.group(1))
            cand = f"T29V2_{num:06d}M"
            if cand not in avail_set:
                raise FileNotFoundError(f"Requested milestone {tok!r} (resolved {cand!r}) not found remotely; available={avail}")
            name = cand
        else:
            if tok not in avail_set:
                raise FileNotFoundError(f"Requested exact milestone {tok!r} not found remotely; available={avail}")
            name = tok
        if name not in seen:
            seen.add(name)
            resolved.append(name)
    return resolved


def verify_local_bundle(bundle_dir: Path) -> Dict[str, object]:
    """Validate a local L1 bundle's ``SHA256SUMS`` and ``metrics.json``."""
    return read_l1_metrics(bundle_dir, verify=True)


def list_remote_bundles(host: str, remote_variant_dir: str) -> List[str]:
    """List ``T29V2_*`` bundle directories under ``remote_variant_dir`` on ``host``."""
    cmd = [
        "ssh",
        "-o", "ConnectTimeout=10",
        host,
        f"ls -1 {remote_variant_dir} 2>/dev/null || true",
    ]
    out = subprocess.check_output(cmd, text=True)
    return sorted(line.strip() for line in out.splitlines() if line.strip().startswith("T29V2_"))


def pull_one_bundle(
    *,
    host: str,
    remote_variant_dir: str,
    bundle_name: str,
    local_variant_dir: Path,
    bwlimit_kbps: int,
    dry_run: bool,
) -> str:
    final_dir = local_variant_dir / bundle_name
    if final_dir.is_dir():
        try:
            info = verify_local_bundle(final_dir)
            print(
                f"[skip] {bundle_name}: already verified locally "
                f"(step={info['step']}, valid_tokens={info['valid_tokens']})",
                flush=True,
            )
            return "skipped_verified"
        except Exception as exc:
            print(f"[warn] {bundle_name}: existing local copy failed verification ({exc}); re-pulling", flush=True)

    remote_src = f"{host}:{remote_variant_dir}/{bundle_name}/"
    tmp_dir = local_variant_dir / f".tmp_{bundle_name}"
    cmd = [
        "rsync",
        "-az",
        "--partial",
        f"--bwlimit={int(bwlimit_kbps)}",
        remote_src,
        f"{tmp_dir}/",
    ]
    if dry_run:
        print(f"[dry-run] would run: {' '.join(cmd)} && verify && replace -> {final_dir}", flush=True)
        return "dry_run"

    local_variant_dir.mkdir(parents=True, exist_ok=True)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[pull] {remote_src} -> {final_dir} (bwlimit={bwlimit_kbps} KB/s)", flush=True)
    try:
        subprocess.check_call(cmd)
        info = verify_local_bundle(tmp_dir)
        if final_dir.exists():
            backup_bad = local_variant_dir / f".corrupt_{bundle_name}"
            if backup_bad.exists():
                shutil.rmtree(backup_bad)
            os.replace(final_dir, backup_bad)
            os.replace(tmp_dir, final_dir)
            shutil.rmtree(backup_bad, ignore_errors=True)
        else:
            os.replace(tmp_dir, final_dir)
        print(
            f"[ok] {bundle_name}: SHA256SUMS verified "
            f"(step={info['step']}, valid_tokens={info['valid_tokens']}, fresh={info['fresh_valid_tokens']})",
            flush=True,
        )
        return "pulled_verified"
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["safe", "guard", "unscaled"], required=True)
    parser.add_argument("--milestones", type=str, default=DEFAULT_MILESTONES)
    parser.add_argument("--host", type=str, default=DEFAULT_HOST)
    parser.add_argument("--remote-arch-root", type=str, default=DEFAULT_REMOTE_ARCH_ROOT)
    parser.add_argument("--local-root", type=Path, default=DEFAULT_LOCAL_ROOT)
    parser.add_argument("--bwlimit-kbps", type=int, default=25000)
    parser.add_argument("--list-remote", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    remote_variant_dir = f"{args.remote_arch_root.rstrip('/')}/l1_29m_v0_2_{args.variant}"
    available = list_remote_bundles(args.host, remote_variant_dir)
    if args.list_remote:
        print(f"Remote bundles in {args.host}:{remote_variant_dir} ({len(available)}):")
        for name in available:
            print(f"  {name}")
        return 0

    if not available:
        raise RuntimeError(f"No T29V2_* bundles found in {args.host}:{remote_variant_dir}")

    requested = [tok.strip() for tok in args.milestones.split(",") if tok.strip()]
    targets = resolve_milestone_names(requested, available)
    local_variant_dir = args.local_root / args.variant

    counts: Dict[str, int] = {}
    for name in targets:
        status = pull_one_bundle(
            host=args.host,
            remote_variant_dir=remote_variant_dir,
            bundle_name=name,
            local_variant_dir=local_variant_dir,
            bwlimit_kbps=args.bwlimit_kbps,
            dry_run=args.dry_run,
        )
        counts[status] = counts.get(status, 0) + 1

    print(f"[summary] variant={args.variant} targets={targets} counts={counts}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

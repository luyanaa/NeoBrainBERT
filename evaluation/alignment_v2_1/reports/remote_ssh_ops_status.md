# Remote Ops Inspection Status (`seeta-neobert`, 2026-12-30)

Read-only 6-point inspection completed at `2026-12-30 19:50:58 UTC+8` (`20:50 JST`) after SSH proxy connectivity recovered (`SSH_OK`, `OpenSSH_8.9p1`). No remote training processes were started, restarted, or terminated.

## 1. Screen Sessions & Training Processes
- Active screen: `716549.ablation_fadvise` (`fadvise_evict.py` running at 60s interval on `/root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499/cache/store`).
- **Stage 1B training screen (`887948.stage1b_lr_scout`) has already exited cleanly.** Zero active training/GPU processes.
- Note (harmless orphans, not touched): 6 idle `Dec26` `/tmp/pytest-of-root/.../fake_worker.py` CPU-only test processes remain from earlier unit testing.

## 2. Stage 1B LR Scout (20/20 Completed — `all_arms_have_locked_lr: true`)
- Directory: `/root/autodl-tmp/NeoBERT_logs/ablation_5m_v1/stage1b_lr_scout/`
- Finished: `2026-12-30T09:45:27Z` (`17:45:27 UTC+8`), `steps_requested = 504`, `warmup = 25`, `skip = 0` on all 20 runs.
- Files verified: `locked_lrs.json` (1.8 KB), `summary.json` (57 KB), `runner.log` (7.1 KB), **20/20 `run_result.json`**, **20/20 `fixed_jepa_val.json`**, **60/60 `.safetensors`**.

| Arm | Locked LR | Pass | `val_L1` (J1–J4) | `eff_rank` | `ch_var` | `ot_cos` | Peak VRAM (MiB) | Wall (s) | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A0_TS` | **`0.00015`** | 4/4 | 0.318129 | 64.58 | 0.8392 | 0.8819 | 7,866–7,875 | 762–784 | **Lower LR boundary** |
| `A1_CONV` | **`0.001`** | 4/4 | 0.313631 | 78.08 | 0.8087 | 0.7989 | 7,488–7,493 | 664–682 | **Upper LR boundary** (`0.356→0.354→0.352→0.314`) |
| `B1_FULL` | **`0.00015`** | 4/4 | 0.326151 | 61.82 | 0.6673 | 0.8901 | 37,460–37,479 | 958–1,013 | **Lower LR boundary** |
| `B2_PAR` | **`0.00015`** | 4/4 | 0.322864 | 64.48 | 0.8393 | 0.8848 | 7,647–7,671 | 858–866 | **Lower LR boundary** |
| `C1_LUNA` | **`0.00015`** | 4/4 | 0.377752 | 71.26 | 0.6442 | 0.8383 | 6,226–6,241 | 566–599 | **Lower LR boundary** |

> **Flag for Stage 2 Planning**: 4/5 arms (`A0_TS`, `B1_FULL`, `B2_PAR`, `C1_LUNA`) selected the **lower** boundary (`1.5e-4`), while `A1_CONV` dropped sharply at the **upper** boundary (`1e-3`). Confirm whether to keep preregistered locked LRs as-is or expand scout boundaries before committing Stage 2 (5 arms × 3 seeds × 1B).

## 3. J1–J4 Evaluation Completeness
- All 20/20 `fixed_jepa_val.json` files exist with `eval = 173–222 s` and `gate = True` for every run (`4/4` pass on every arm).

## 4. GPU, Memory, Disk & Load
- **4× MTT S4000 (49,152 MiB each)**: ALL 4 idle (`0% GPU`, `0 MiB / 49,152 MiB`, `49–57 °C`, `No running processes found`).
- **Disk**: `/root/autodl-tmp`: `592G / 1000G (60% used, 409G free)`; overlay `/`: `1.3G / 30G (5%)`.
- **Host load**: `up 62 days, load average: 9.33, 9.45, 8.78` (`iostat` not installed).

## 5. Stage 2 Auto-Start Check
- `crontab` not installed; `/etc/cron.d/` contains only `e2scrub_all`. No Stage 2 screen or background launcher is active.

## 6. Backup Status (29M Final, Milestones, 5M Outputs)
- 29M v0.1 archive intact at `/root/autodl-tmp/nb29_close_v01_38837/` (`payload/`, `local_only/`, `readback/`, `proof/` with `readback.json`, `model_verify_readback.json`, `history_readback.json`, `recovery_build.json`).
- `/root/autodl-tmp/NeoBERT_archive/`: `final_38837`, `l1_29m` (17 historical L1 dirs), `l1_5m` (16 dirs), `l2_29m`.
- Stage 1B 5M LR scout outputs (`stage1b_lr_scout/`) currently reside on `/root/autodl-tmp/NeoBERT_logs/ablation_5m_v1/stage1b_lr_scout/` — **not yet backed up off-site**.

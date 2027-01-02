# ConvNeXt-5M Architecture Scout — Preparation Report (`HOLD — Await User GO`)

> **Status**: **PREPARED & PRE-STAGED — HOLD (zero remote GPU runs started, zero remote `git pull`).**
> **Trigger**: Wait for user confirmation after `v0.2-Unscaled` completes (`step 8,070` Cycle `0→1` boundary passed cleanly; zero alerts).
> **Decision Rule**: Run ConvNeXt-5M (`A2_CNX` + optional `A3_CNXH`) first; promote to **ConvNeXt-29M** only if 5M passes the Go/No-Go gate below.

---

## 1. Completed Stage 2 & Stage 2.5 Baselines (`seed 42`, `g2499`, `1B` Valid Tokens)

> Note: Stage 2.5 resolved the Stage 2 LR confound — at matched `LR=1.0e-3`, `A0_TS` outperforms `A1_CONV` in both `val_L1` and `global_repr_eff_rank`, while `A1_CONV` is ~15% faster in throughput.

| Profile | Source | `LR` | Steps | `val_L1` | `global_repr_eff_rank` | `repr_eff_rank` | Steady `tok/s` | Peak VRAM (MiB) | Wall | Skips / Health |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A0_TS` | `stage2_main` | `1.5e-4` | 5,045 | 0.26076 | 88.33 | 84.28 | 36,675 | 7,980 | 6,994 s | `0 / True` |
| **`A0_TS`** | **`stage2_5_lr_cross`** | **`1.0e-3`** | **5,045** | **0.20816** | **153.55** | **147.16** | **39,547** | **7,964** | **6,493 s** | **`0 / True`** |
| `A1_CONV` | `stage2_5_lr_cross` | `1.5e-4` | 5,045 | 0.27583 | 91.21 | 87.23 | 46,354 | 7,670 | 5,544 s | `0 / True` |
| **`A1_CONV`** | **`stage2_main`** | **`1.0e-3`** | **5,045** | **0.22442** | **147.23** | **137.66** | **45,515** | **7,690** | **5,664 s** | **`0 / True`** |

*(3-seed Stage 2 means for reference: `A0_TS @ 1.5e-4`: `0.26076 / 0.27545 / 0.26081`; `A1_CONV @ 1.0e-3`: `0.22442 / 0.23672 / 0.21027`.)*

---

## 2. Matched ConvNeXt-5M Step-0 Bundles (`CN5_A0_TS_S42_000000M` Reference)

Config: [convnext_5m_scout.yaml](file:///Users/yanlu/Documents/NeoBERT/conf/v0_3_5m/convnext_5m_scout.yaml) | Generator: [prepare_scout_5m.py](file:///Users/yanlu/Documents/NeoBERT/scripts/v0_3_5m/prepare_scout_5m.py) | Launcher: [run_5m_convnext_scout.py](file:///Users/yanlu/Documents/NeoBERT/scripts/v0_3_5m/run_5m_convnext_scout.py)

Pinned reference `dataset_manifest.json`: `74644140c380...` (bit-exact match with 29M `Safe 0M` frozen `g2499`).
Pinned reference `student.safetensors`: `a7df34cffcd1...` | `predictor.safetensors`: `1d8d7a980b15...`.

| Profile | Layout | Params | Δ vs `A0_TS` | Shared / New | `student` SHA-12 | `SHA256SUMS`-12 | `enc[0]` zero / mean / reach | Pred `3 / 7 / 12` reach | `bn[-1]` (1st / last / in) |
|---|---|---:|---:|---|---|---|---|---|---|
| `A0_TS` *(ref)* | `tstststststs` | `5,376,962` | `+0.000%` | `5,376,962 / 0` | `a7df34cffcd1` | *(ref)* | `0.00% / 17.117 / 100.00%` | `100.0% / 100.0% / 100.0%` | `1.0000 / 1.0000 / 1.0000` |
| `A2_CNX_lr1e-3` | `xsxsxsxsxsxs` | `5,390,786` | `+0.257%` | `2,716,994 / 2,673,792` | **`e2cd9fdfcfee`** | `2ac470444652` | **`15.98% / 1.962 / 84.02%`** | `84.02% / 84.02% / 84.02%` | `1.0000 / 1.0000 / 1.0000` |
| `A2_CNX_lr5e-4` | `xsxsxsxsxsxs` | `5,390,786` | `+0.257%` | `2,716,994 / 2,673,792` | **`e2cd9fdfcfee`** | `137ded3381b0` | `15.98% / 1.962 / 84.02%` | `84.02% / 84.02% / 84.02%` | `1.0000 / 1.0000 / 1.0000` |
| `A2_CNX_lr1p5e-4` | `xsxsxsxsxsxs` | `5,390,786` | `+0.257%` | `2,716,994 / 2,673,792` | **`e2cd9fdfcfee`** | `f4072f747ffb` | `15.98% / 1.962 / 84.02%` | `84.02% / 84.02% / 84.02%` | `1.0000 / 1.0000 / 1.0000` |
| `A3_CNXH_lr1e-3` | `xsxstsxsxsts` | `5,386,178` | `+0.171%` | `3,603,650 / 1,782,528` | `05d6c14a92a6` | `c22352837994` | `15.98% / 1.962 / 84.02%` | `84.02% /` **`100.0% / 100.0%`** | `1.0000 / 1.0000 / 1.0000` |

### Step-0 Watch Items
1. **Bit-exact Step-0 pairing**: All three `A2_CNX` LR profiles share identical `student.safetensors` (`e2cd9fdfcfee`) and `predictor.safetensors` (`1d8d7a980b15`), isolating LR cleanly.
2. **Initial `x`-block relative update norms**: `A0_TS` (`t/s`) decays `0.0039 → 0.0013` (`1/sqrt(2*depth)`), whereas `A2_CNX` `x` slots sit at `0.0099–0.0102` (~`2.5–9×` larger than `t` slots because `x` uses `layer_scale_init=0.1` alone). Run the 100M LR scout (`1e-3` vs `5e-4`) before locking `main_1b` LR if stability is in question.
3. **Optimizer groups**: 5M uses exact 2-group AdamW (`0: encoder_decay`, `wd=0.05`; `1: no_decay`, `wd=0.0`, including all `.gamma`, norms, and biases).
4. **Context reachability**: Pure local `A2_CNX` leaves `15.98%` of targets with zero visible 1-hop neighbors (`84.02%` at depths `3/7/12`); `A3_CNXH` restores **`100.0%`** reachability at depths `7` and `12`.

---

## 3. Go/No-Go Gate (`ConvNeXt-5M` → `ConvNeXt-29M`)

1. **Engineering**: `skipped_steps == 0`, `health_gate_passed == true`, steady throughput `>= 39.5k tok/s` (`A0_TS`), peak VRAM `<= 8,192 MiB`.
2. **Representation (`1B`, `seed 42`, matched `LR=1e-3`)**: `mean_j1_j4_smooth_l1 < 0.2244` (beats `A1_CONV`) and `<= 0.2132` (within `+0.005` of or better than `A0_TS 0.2082`), `global_repr_eff_rank >= 140.0`, `W6` stem `PR_full` no worse than `A0_TS`.
3. **Downstream offline sanity**: `BNCI B3/B0/B6`, `EEGMMIDB P2/P3`, `Sleep-EDF-20` non-inferior or positive vs `A0_TS` / `A1_CONV` before committing ~8.75 h to `ConvNeXt-29M`.

---

## 4. Exact Post-`Unscaled` Execution Commands (`HOLD — Do Not Run Until User Approves`)

1. **After `v0.2-Unscaled` reaches `COMPLETED` and exits cleanly**, update the remote repo (`git pull origin main`) so `neobert/eeg/scout_*.py`, `conf/v0_3_5m/`, and `scripts/v0_3_5m/` are present.
2. **Gate 0 — Single-GPU MUSA `bf16` op bench & 4-GPU ZeRO-2 preflight**:
   ```bash
   MUSA_VISIBLE_DEVICES=0 python -B scripts/v0_3_29m/bench_musa.py --device musa
   MUSA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --config_file conf/accelerate_eeg_musa_4gpu_auto.yaml \
     scripts/v0_3_29m/bench_musa.py \
     --config /root/autodl-tmp/NeoBERT_archive/v0_3_convnext_5m/A2_CNX_lr1e-3/matched_random/training_config.yaml
   ```
3. **Stage A — Isolated 100M LR Scout (`~11 min` per LR, `505` steps, `25` warmup)**:
   ```bash
   python3 -m scripts.v0_3_5m.run_5m_convnext_scout --profile A2_CNX_lr1e-3 --stage lr_scout \
     --bundle-dir /root/autodl-tmp/NeoBERT_archive/v0_3_convnext_5m/A2_CNX_lr1e-3/matched_random
   python3 -m scripts.v0_3_5m.run_5m_convnext_scout --profile A2_CNX_lr5e-4 --stage lr_scout \
     --bundle-dir /root/autodl-tmp/NeoBERT_archive/v0_3_convnext_5m/A2_CNX_lr5e-4/matched_random
   ```
4. **Stage B — Full 1B Matched Run (`~1.6–1.8 h` each, `5,045` steps, auto `eval_fixed_jepa.py`)**:
   ```bash
   python3 -m scripts.v0_3_5m.run_5m_convnext_scout --profile A2_CNX_lr1e-3 --stage main_1b \
     --bundle-dir /root/autodl-tmp/NeoBERT_archive/v0_3_convnext_5m/A2_CNX_lr1e-3/matched_random
   # Optional reachability follow-up if A2_CNX shows gap on unreachable targets:
   python3 -m scripts.v0_3_5m.run_5m_convnext_scout --profile A3_CNXH_lr1e-3 --stage main_1b \
     --bundle-dir /root/autodl-tmp/NeoBERT_archive/v0_3_convnext_5m/A3_CNXH_lr1e-3/matched_random
   ```
   *(Pre-staged remote location: `/root/autodl-tmp/NeoBERT_archive/v0_3_convnext_5m/` — verified via `sha256sum -c SHA256SUMS`.)*

# BNCI2014_001 Few-Shot Calibration Curve: Traditional BCI Baselines & Efficiency Metrics (`A / B / C`)

- Exact protocol parity with `Part 4` of `eval_bnci_eog_and_fewshot.py` (test strictly `Self E`, same budgets and RNG seeds).
- Traditional baselines computed on CPU (zero extra packages): `CSP + weighted shrinkage LDA`, `Riemannian Log-Euclidean TS + LR` (Arsigny 2006 / Barachant 2013), `Riemannian Log-Euclidean MDM`.
- AIRM Karcher parity check (`other8_full` & `selfT_max`, `sd=0`) verifies agreement between Log-Euclidean and iterative Affine-Invariant Riemannian geometry.
- Note: neural `Part 4` entries come from `bnci_eog_and_fewshot.json` (`B3_mi_8_30` populated automatically once `task-1464` finishes).

## Track: `B3_mi_8_30`

### `4cls` (neural `Part 4` present: `True`, strongest trad: `csp_lda`)

#### Metric A: Learning Curve & Savings vs `Random`

| Model | `other8` (0sh) | `bal_4sh` | `bal_16sh` | `bal_32sh` | `selfT_max` | `AUC [0..4]` | `AUC [4..32]` | `AUC [0..32]` | `R vs Rnd bal_32` | `R vs Rnd selfT_max` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `csp_lda` | 47.26% | 51.74% | 61.02% | 63.21% | 67.18% | 49.50% | 58.39% | 53.23% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |
| `riem_ts_lr` | 45.56% | 50.02% | 55.53% | 56.84% | 65.71% | 47.79% | 53.90% | 50.35% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |
| `riem_mdm` | 41.20% | 50.04% | 53.43% | 53.63% | 60.61% | 45.62% | 52.37% | 48.44% | 100.0% (`N=0.0`) | 99.5% (`N=1.2`) |
| `random_3seed` | 34.90% | 36.70% | 38.65% | 39.87% | 43.71% | 35.80% | 38.17% | 36.80% | 0.0% (`N=128.0`) | not_reached |
| `c5` | 41.63% | 42.15% | 45.14% | 47.96% | 45.40% | 41.89% | 44.53% | 43.00% | 100.0% (`N=0.0`) | 85.8% (`N=36.3`) |
| `final_student` | 42.71% | 43.00% | 45.74% | 47.58% | 44.00% | 42.85% | 45.06% | 43.78% | 100.0% (`N=0.0`) | 90.4% (`N=24.6`) |
| `final_ema` | 43.09% | 43.08% | 45.89% | 47.58% | 44.00% | 43.09% | 45.16% | 43.96% | 100.0% (`N=0.0`) | 91.0% (`N=23.1`) |

#### Metric B: Self-Calibration Trials `N(τ)` to Reach Common BA Targets (Few-Shot / Pure `selfT`)

| Model | `≥45%` | `≥50%` | `≥55%` | `≥60%` |
|---|---:|---:|---:|---:|
| `csp_lda` | 0 / ≤32 | 4.6 / ≤32 | 25.4 / 43.4 | 54.5 / 73.9 |
| `riem_ts_lr` | 0 / ≤32 | 15.8 / ≤32 | 56.1 / 42.8 | NR / 94.3 |
| `riem_mdm` | 2.4 / ≤32 | 15.8 / ≤32 | NR / 43.7 | NR / 217.2 |
| `random_3seed` | NR / NR | NR / NR | NR / NR | NR / NR |
| `c5` | 60.6 / 240.9 | NR / NR | NR / NR | NR / NR |
| `final_student` | 46.4 / NR | NR / NR | NR / NR | NR / NR |
| `final_ema` | 43.9 / NR | NR / NR | NR / NR | NR / NR |

#### Metric C: Relative to Strongest Traditional Baseline (`csp_lda`)

| Model | `AUC[4..32] Δ` (ratio) | `AUC[0..32] Δ` (ratio) | `Δ@0sh` | `Δ@4sh` | `Δ@16sh` | `Δ@32sh` | `Δ@selfT_max` |
|---|---|---|---:|---:|---:|---:|---:|
| `csp_lda` | +0.00 pp (1.000×) | +0.00 pp (1.000×) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| `riem_ts_lr` | -4.48 pp (0.923×) | -2.87 pp (0.946×) | -1.70 | -1.72 | -5.49 | -6.37 | -1.47 |
| `riem_mdm` | -6.02 pp (0.897×) | -4.78 pp (0.910×) | -6.06 | -1.71 | -7.59 | -9.58 | -6.57 |
| `random_3seed` | -20.21 pp (0.654×) | -16.43 pp (0.691×) | -12.36 | -15.04 | -22.37 | -23.34 | -23.47 |
| `c5` | -13.86 pp (0.763×) | -10.23 pp (0.808×) | -5.63 | -9.59 | -15.88 | -15.25 | -21.77 |
| `final_student` | -13.33 pp (0.772×) | -9.44 pp (0.823×) | -4.55 | -8.74 | -15.28 | -15.63 | -23.18 |
| `final_ema` | -13.23 pp (0.773×) | -9.27 pp (0.826×) | -4.17 | -8.67 | -15.13 | -15.62 | -23.17 |

### `2cls` (neural `Part 4` present: `True`, strongest trad: `csp_lda`)

#### Metric A: Learning Curve & Savings vs `Random`

| Model | `other8` (0sh) | `bal_4sh` | `bal_16sh` | `bal_32sh` | `selfT_max` | `AUC [0..4]` | `AUC [4..32]` | `AUC [0..32]` | `R vs Rnd bal_32` | `R vs Rnd selfT_max` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `csp_lda` | 74.46% | 71.56% | 76.62% | 77.82% | 78.07% | 73.01% | 75.06% | 74.00% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |
| `riem_ts_lr` | 70.22% | 72.21% | 74.00% | 74.58% | 77.72% | 71.21% | 73.33% | 72.22% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |
| `riem_mdm` | 63.12% | 69.17% | 72.61% | 73.13% | 74.92% | 66.14% | 71.71% | 68.79% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |
| `random_3seed` | 51.80% | 53.09% | 54.90% | 54.31% | 56.87% | 52.45% | 54.27% | 53.32% | 72.6% (`N=17.5`) | not_reached |
| `c5` | 62.27% | 63.52% | 65.26% | 66.53% | 63.06% | 62.89% | 64.84% | 63.83% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |
| `final_student` | 66.51% | 66.57% | 67.38% | 68.29% | 60.34% | 66.54% | 67.05% | 66.79% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |
| `final_ema` | 67.44% | 66.42% | 67.04% | 67.98% | 60.22% | 66.93% | 67.00% | 66.97% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |

#### Metric B: Self-Calibration Trials `N(τ)` to Reach Common BA Targets (Few-Shot / Pure `selfT`)

| Model | `≥62%` | `≥65%` | `≥70%` | `≥75%` |
|---|---:|---:|---:|---:|
| `csp_lda` | 0 / ≤32 | 0 / ≤32 | 0 / ≤32 | 19.1 / 49.3 |
| `riem_ts_lr` | 0 / ≤32 | 0 / ≤32 | 0 / ≤32 | NR / 68.5 |
| `riem_mdm` | 0 / ≤32 | 1.0 / ≤32 | 10.5 / ≤32 | NR / NR |
| `random_3seed` | NR / NR | NR / NR | NR / NR | NR / NR |
| `c5` | 0 / 100.1 | 26.8 / NR | NR / NR | NR / NR |
| `final_student` | 0 / NR | 0 / NR | NR / NR | NR / NR |
| `final_ema` | 0 / NR | 0 / NR | NR / NR | NR / NR |

#### Metric C: Relative to Strongest Traditional Baseline (`csp_lda`)

| Model | `AUC[4..32] Δ` (ratio) | `AUC[0..32] Δ` (ratio) | `Δ@0sh` | `Δ@4sh` | `Δ@16sh` | `Δ@32sh` | `Δ@selfT_max` |
|---|---|---|---:|---:|---:|---:|---:|
| `csp_lda` | +0.00 pp (1.000×) | +0.00 pp (1.000×) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| `riem_ts_lr` | -1.73 pp (0.977×) | -1.78 pp (0.976×) | -4.24 | +0.65 | -2.62 | -3.24 | -0.35 |
| `riem_mdm` | -3.36 pp (0.955×) | -5.21 pp (0.930×) | -11.34 | -2.39 | -4.01 | -4.69 | -3.15 |
| `random_3seed` | -20.79 pp (0.723×) | -20.69 pp (0.720×) | -22.66 | -18.47 | -21.72 | -23.52 | -21.20 |
| `c5` | -10.22 pp (0.864×) | -10.18 pp (0.862×) | -12.19 | -8.04 | -11.36 | -11.30 | -15.02 |
| `final_student` | -8.01 pp (0.893×) | -7.21 pp (0.903×) | -7.95 | -4.98 | -9.24 | -9.54 | -17.73 |
| `final_ema` | -8.06 pp (0.893×) | -7.04 pp (0.905×) | -7.02 | -5.14 | -9.58 | -9.85 | -17.85 |

## Track: `B0_native`

### `4cls` (neural `Part 4` present: `True`, strongest trad: `csp_lda`)

#### Metric A: Learning Curve & Savings vs `Random`

| Model | `other8` (0sh) | `bal_4sh` | `bal_16sh` | `bal_32sh` | `selfT_max` | `AUC [0..4]` | `AUC [4..32]` | `AUC [0..32]` | `R vs Rnd bal_32` | `R vs Rnd selfT_max` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `csp_lda` | 42.52% | 44.31% | 53.46% | 55.13% | 58.52% | 43.41% | 50.68% | 46.46% | 100.0% (`N=0.0`) | 93.5% (`N=16.7`) |
| `riem_ts_lr` | 37.65% | 45.73% | 50.99% | 53.19% | 59.59% | 41.69% | 49.75% | 45.06% | 99.2% (`N=1.0`) | 95.9% (`N=10.4`) |
| `riem_mdm` | 38.50% | 43.12% | 46.77% | 46.98% | 53.86% | 40.81% | 45.50% | 42.78% | 99.2% (`N=1.1`) | 88.1% (`N=30.6`) |
| `random_3seed` | 35.28% | 36.72% | 38.27% | 39.68% | 44.58% | 36.00% | 37.79% | 36.75% | 0.0% (`N=128.0`) | not_reached |
| `c5` | 44.06% | 44.25% | 46.38% | 48.41% | 43.61% | 44.16% | 45.89% | 44.88% | 100.0% (`N=0.0`) | 91.3% (`N=22.2`) |
| `final_student` | 41.44% | 41.87% | 45.25% | 46.95% | 42.79% | 41.65% | 44.49% | 42.84% | 100.0% (`N=0.0`) | 81.9% (`N=46.4`) |
| `final_ema` | 41.47% | 42.11% | 45.53% | 47.01% | 42.92% | 41.79% | 44.57% | 42.96% | 100.0% (`N=0.0`) | 82.2% (`N=45.5`) |

#### Metric B: Self-Calibration Trials `N(τ)` to Reach Common BA Targets (Few-Shot / Pure `selfT`)

| Model | `≥45%` | `≥50%` | `≥55%` | `≥60%` |
|---|---:|---:|---:|---:|
| `csp_lda` | 17.8 / 35.0 | 38.0 / 66.9 | 121.3 / 147.1 | NR / NR |
| `riem_ts_lr` | 12.2 / ≤32 | 46.9 / 56.9 | NR / 119.0 | NR / NR |
| `riem_mdm` | 35.6 / ≤32 | NR / 68.9 | NR / NR | NR / NR |
| `random_3seed` | NR / NR | NR / NR | NR / NR | NR / NR |
| `c5` | 32.7 / NR | NR / NR | NR / NR | NR / NR |
| `final_student` | 56.8 / NR | NR / NR | NR / NR | NR / NR |
| `final_ema` | 52.9 / NR | NR / NR | NR / NR | NR / NR |

#### Metric C: Relative to Strongest Traditional Baseline (`csp_lda`)

| Model | `AUC[4..32] Δ` (ratio) | `AUC[0..32] Δ` (ratio) | `Δ@0sh` | `Δ@4sh` | `Δ@16sh` | `Δ@32sh` | `Δ@selfT_max` |
|---|---|---|---:|---:|---:|---:|---:|
| `csp_lda` | +0.00 pp (1.000×) | +0.00 pp (1.000×) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| `riem_ts_lr` | -0.93 pp (0.982×) | -1.40 pp (0.970×) | -4.86 | +1.42 | -2.47 | -1.94 | +1.07 |
| `riem_mdm` | -5.18 pp (0.898×) | -3.68 pp (0.921×) | -4.01 | -1.18 | -6.69 | -8.15 | -4.66 |
| `random_3seed` | -12.89 pp (0.746×) | -9.71 pp (0.791×) | -7.24 | -7.58 | -15.19 | -15.46 | -13.94 |
| `c5` | -4.79 pp (0.905×) | -1.58 pp (0.966×) | +1.54 | -0.05 | -7.08 | -6.72 | -14.91 |
| `final_student` | -6.19 pp (0.878×) | -3.62 pp (0.922×) | -1.08 | -2.44 | -8.21 | -8.18 | -15.73 |
| `final_ema` | -6.11 pp (0.879×) | -3.50 pp (0.925×) | -1.04 | -2.19 | -7.92 | -8.13 | -15.59 |

### `2cls` (neural `Part 4` present: `True`, strongest trad: `csp_lda`)

#### Metric A: Learning Curve & Savings vs `Random`

| Model | `other8` (0sh) | `bal_4sh` | `bal_16sh` | `bal_32sh` | `selfT_max` | `AUC [0..4]` | `AUC [4..32]` | `AUC [0..32]` | `R vs Rnd bal_32` | `R vs Rnd selfT_max` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `csp_lda` | 60.42% | 64.57% | 68.56% | 69.58% | 73.58% | 62.49% | 67.65% | 64.95% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |
| `riem_ts_lr` | 64.20% | 65.17% | 68.35% | 69.17% | 73.44% | 64.68% | 67.44% | 66.00% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |
| `riem_mdm` | 58.80% | 61.03% | 66.13% | 66.28% | 70.86% | 59.92% | 64.52% | 62.12% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |
| `random_3seed` | 54.68% | 53.58% | 54.95% | 55.01% | 56.27% | 54.13% | 54.62% | 54.37% | 0.0% (`N=64.0`) | not_reached |
| `c5` | 64.43% | 65.05% | 65.06% | 65.79% | 57.82% | 64.74% | 65.05% | 64.89% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |
| `final_student` | 61.57% | 60.35% | 62.13% | 62.95% | 57.78% | 60.96% | 61.85% | 61.39% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |
| `final_ema` | 61.73% | 60.48% | 62.61% | 63.40% | 58.02% | 61.10% | 62.20% | 61.63% | 100.0% (`N=0.0`) | 100.0% (`N=0.0`) |

#### Metric B: Self-Calibration Trials `N(τ)` to Reach Common BA Targets (Few-Shot / Pure `selfT`)

| Model | `≥62%` | `≥65%` | `≥70%` | `≥75%` |
|---|---:|---:|---:|---:|
| `csp_lda` | 1.3 / ≤32 | 8.9 / ≤32 | NR / 50.3 | NR / NR |
| `riem_ts_lr` | 0 / ≤32 | 5.1 / ≤32 | NR / 56.4 | NR / NR |
| `riem_mdm` | 10.3 / ≤32 | 23.0 / ≤32 | NR / 102.5 | NR / NR |
| `random_3seed` | NR / NR | NR / NR | NR / NR | NR / NR |
| `c5` | 0 / NR | 6.6 / NR | NR / NR | NR / NR |
| `final_student` | 25.2 / NR | NR / NR | NR / NR | NR / NR |
| `final_ema` | 14.3 / NR | NR / NR | NR / NR | NR / NR |

#### Metric C: Relative to Strongest Traditional Baseline (`csp_lda`)

| Model | `AUC[4..32] Δ` (ratio) | `AUC[0..32] Δ` (ratio) | `Δ@0sh` | `Δ@4sh` | `Δ@16sh` | `Δ@32sh` | `Δ@selfT_max` |
|---|---|---|---:|---:|---:|---:|---:|
| `csp_lda` | +0.00 pp (1.000×) | +0.00 pp (1.000×) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| `riem_ts_lr` | -0.22 pp (0.997×) | +1.05 pp (1.016×) | +3.78 | +0.60 | -0.22 | -0.42 | -0.14 |
| `riem_mdm` | -3.13 pp (0.954×) | -2.84 pp (0.956×) | -1.62 | -3.53 | -2.44 | -3.30 | -2.72 |
| `random_3seed` | -13.03 pp (0.807×) | -10.58 pp (0.837×) | -5.74 | -10.99 | -13.61 | -14.58 | -17.31 |
| `c5` | -2.61 pp (0.961×) | -0.07 pp (0.999×) | +4.01 | +0.48 | -3.50 | -3.80 | -15.76 |
| `final_student` | -5.81 pp (0.914×) | -3.56 pp (0.945×) | +1.16 | -4.21 | -6.44 | -6.64 | -15.80 |
| `final_ema` | -5.45 pp (0.919×) | -3.32 pp (0.949×) | +1.31 | -4.09 | -5.96 | -6.19 | -15.56 |

## AIRM Karcher vs Log-Euclidean Parity Check

| Track | Task | Split | Log-Euclidean BA | AIRM Karcher BA | `AIRM - LE` (pp) |
|---|---|---|---:|---:|---:|
| `B3_mi_8_30` | `4cls` | `other8_full` | 45.56% | 43.17% | -2.39 |
| `B3_mi_8_30` | `4cls` | `selfT_256_sd0` | 66.44% | 65.55% | -0.89 |
| `B3_mi_8_30` | `2cls` | `other8_full` | 70.22% | 70.76% | +0.54 |
| `B3_mi_8_30` | `2cls` | `selfT_128_sd0` | 78.78% | 78.94% | +0.15 |
| `B0_native` | `4cls` | `other8_full` | 37.65% | 39.43% | +1.77 |
| `B0_native` | `4cls` | `selfT_256_sd0` | 59.18% | 58.95% | -0.23 |
| `B0_native` | `2cls` | `other8_full` | 64.20% | 60.26% | -3.94 |
| `B0_native` | `2cls` | `selfT_128_sd0` | 73.77% | 75.93% | +2.16 |


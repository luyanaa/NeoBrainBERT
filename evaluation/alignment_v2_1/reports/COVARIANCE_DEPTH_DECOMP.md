# D0–D7 Depth-Wise Covariance Preservation & Random-Feature Decomposition

> **Mechanism Test**: Tests whether random high-dimensional projections preserve raw EEG channel covariance via Johnson–Lindenstrauss (`H = XW => E[HH^T] ∝ XX^T`) and tracks how covariance similarity and `R0/R5b/R6` evolve across depth before vs after pretraining.
> **D6 Caveat**: `D6_no_residual` is STRICTLY a **mechanism intervention** (skip connections ablated, scalar `LayerScale` omitted, per-trial scalar RMS normalization over valid tokens after each subblock to prevent `0.02^L` underflow into `RMSNorm` `norm_eps` / `GRAM_EPS` without altering inter-channel variance ratios; `token_rms` logged). Never rank `D6` fairly against intact architectures.
> **Similarity triple**: `frob_cos / offdiag_cos / logm_cos` (per-trial mean over all BNCI trials; `trnorm_frob_cos` equals `frob_cos` up to FP precision because positive scalar trace normalization cancels inside cosine).
> **Statistical note**: `D` latent dims are NOT `D` independent statistical observations; `T·D` is a normalization constant.

## Track: `B3_mi_8_30` (`mode=29m`)

### `D0` Raw Baselines

| Depth | `4cls` LOSO `R5b` / `R6` | `4cls` `T→E` `R5b` / `R6` | `2cls` LOSO `R5b` / `R6` | `2cls` `T→E` `R5b` / `R6` | `eff_rank` |
|---|---:|---:|---:|---:|---:|
| `D0a_raw_oas` | 44.52% / 46.60% | 66.51% / 67.05% | 68.87% / 73.53% | 79.24% / 78.70% | 4.74 |
| `D0b_raw_patch_raw` | 43.81% / 47.16% | 66.47% / 67.67% | 68.75% / 73.42% | 78.01% / 78.55% | 5.51 |
| `D0b_raw_patch_tcent` | 44.54% / 46.45% | 65.78% / 65.82% | 69.95% / 73.92% | 77.62% / 77.01% | 5.49 |
- `sim(D0b_raw, D0a_oas)` = `1.000 / 1.000 / 0.992`; `sim(D0b_tcent, D0a_oas)` = `0.997 / 0.997 / 0.991`

### `D1` Pure Isotropic Random Linear Projection (`H=XW`, `D=448`, 3 seeds)

- `G_raw vs D0b_patch_raw`: `0.999 / 0.999 / 1.000` | `G_tcent vs D0b_patch_tcent`: `0.999 / 0.999 / 1.000` | `G_tcent vs D0a_oas`: `0.996 / 0.996 / 0.991`
- `4cls` LOSO: `R0=25.66%`, `R5b=44.46%`, `R6=46.51%` | `2cls` LOSO: `R0=49.91%`, `R5b=69.62%`, `R6=73.92%`

### `D2–D5` & `D7` Covariance Similarity to Raw (`G_tcent vs D0b_tcent` & `G_raw vs D0a_oas`)

| Depth | Random(3) `tcent vs D0b_tc` | C5 `tcent vs D0b_tc` | Final `tcent vs D0b_tc` | EMA `tcent vs D0b_tc` | Random(3) `eff_rank` | Final `eff_rank` |
|---|---|---|---|---|---:|---:|
| `D2a_stem_pre_norm` | 0.985 / 0.986 / 0.963 | 0.585 / 0.489 / 0.889 | 0.519 / 0.407 / 0.886 | 0.520 / 0.409 / 0.886 | 8.13 | 8.36 |
| `D2b_stem_post_norm` | 0.979 / 0.982 / 0.965 | 0.842 / 0.813 / 0.890 | 0.822 / 0.787 / 0.884 | 0.821 / 0.787 / 0.884 | 8.53 | 8.87 |
| `D3_block_1` | 0.979 / 0.982 / 0.965 | 0.832 / 0.805 / 0.892 | 0.788 / 0.749 / 0.885 | 0.788 / 0.749 / 0.885 | 8.53 | 8.40 |
| `D4_block_mid` | 0.979 / 0.982 / 0.965 | 0.158 / 0.036 / 0.858 | 0.097 / -0.021 / 0.844 | 0.096 / -0.021 / 0.845 | 8.53 | 3.58 |
| `D5a_block_last_pre` | 0.979 / 0.982 / 0.965 | 0.486 / 0.321 / 0.720 | 0.378 / 0.189 / 0.543 | 0.379 / 0.189 / 0.573 | 8.53 | 13.02 |
| `D5b_block_last_post` | 0.979 / 0.982 / 0.965 | 0.489 / 0.324 / 0.824 | 0.379 / 0.191 / 0.832 | 0.380 / 0.191 / 0.832 | 8.53 | 13.05 |

### `PatchStem` Branch Decomposition (`proj` / `conv_proj` / `spec_proj`)

| Branch | Model | `mean_rms` | RMS share | `G_raw vs D0b_patch_raw` (`frob / off / logm`) | `eff_rank_raw` |
|---|---|---:|---:|---|---:|
| `proj` | `Random(3)` | 0.4221 | 31.0% | 0.999 / 0.999 / 0.974 | 5.74 |
| `proj` | `C5` | 0.1084 | 4.9% | 0.867 / 0.844 / 0.899 | 5.77 |
| `proj` | `Final` | 0.1353 | 4.0% | 0.822 / 0.788 / 0.899 | 5.78 |
| `proj` | `EMA` | 0.1354 | 4.0% | 0.823 / 0.789 / 0.899 | 5.78 |
| `conv_proj` | `Random(3)` | 0.3685 | 27.0% | 0.032 / -0.076 / 0.781 | 1.84 |
| `conv_proj` | `C5` | 1.1552 | 51.8% | 0.020 / -0.080 / 0.676 | 1.44 |
| `conv_proj` | `Final` | 1.8792 | 55.0% | 0.020 / -0.080 / 0.544 | 1.43 |
| `conv_proj` | `EMA` | 1.8760 | 55.0% | 0.020 / -0.080 / 0.545 | 1.43 |
| `spec_proj` | `Random(3)` | 0.5720 | 42.0% | 0.029 / -0.077 / 0.757 | 2.08 |
| `spec_proj` | `C5` | 0.9669 | 43.3% | 0.020 / -0.080 / 0.696 | 1.44 |
| `spec_proj` | `Final` | 1.4023 | 41.0% | 0.019 / -0.080 / 0.633 | 1.44 |
| `spec_proj` | `EMA` | 1.4009 | 41.1% | 0.019 / -0.080 / 0.634 | 1.44 |

### `D6` Random No-Residual **Mechanism Intervention** (NOT Fair Architectural Ranking)

| Intervention Tap | `tcent vs D0b_tc` (`frob / off / logm`) | `eff_rank_tc` | `mean_rms` (`min_rms`) | `4cls` LOSO `R5b` / `R6` | `2cls` LOSO `R5b` / `R6` |
|---|---|---:|---:|---:|---:|
| `D6_b1` *(intervention)* | 0.809 / 0.804 / 0.909 | 14.03 | 0.9993 (0.7825) | 40.15% / 39.33% | 66.36% / 67.21% |
| `D6_bmid` *(intervention)* | 0.019 / -0.080 / 0.801 | 1.43 | 1.0000 (0.9406) | 32.39% / 32.93% | 52.82% / 51.17% |
| `D6_blast` *(intervention)* | 0.024 / -0.080 / 0.810 | 1.84 | 1.0000 (0.9845) | 27.60% / 27.67% | 49.83% / 49.54% |

### Depth-Wise Decoding & Backbone × Readout Interaction (`I_R = Δ_R − Δ_R0`, 9-Fold LOSO)

#### `4cls` LOSO

| Depth | Readout | Random(3) | C5 (`Δ`) | Final (`Δ`) | EMA (`Δ`) | `I_R(Final)` [CI95, p, W/T/L] |
|---|---|---:|---:|---:|---:|---|
| `D2a_stem_pre_norm` | `R0_valid_mean` | 35.45% | 35.51% (+0.06) | 35.47% (+0.03) | 35.42% (-0.03) | — (ref) |
| `D2a_stem_pre_norm` | `R5b_log_gram_tcent` | 44.72% | 39.74% (-4.98) | 39.27% (-5.45) | 39.16% (-5.56) | -5.47 [-8.60, -2.52], p=0.0117, 1/0/8 |
| `D2a_stem_pre_norm` | `R6_latent_csp_lda` | 46.71% | 35.53% (-11.18) | 35.96% (-10.75) | 35.98% (-10.73) | -10.78 [-15.88, -6.14], p=0.0039, 0/0/9 |
| `D2b_stem_post_norm` | `R0_valid_mean` | 35.24% | 35.80% (+0.56) | 35.63% (+0.39) | 35.73% (+0.48) | — (ref) |
| `D2b_stem_post_norm` | `R5b_log_gram_tcent` | 42.79% | 40.34% (-2.45) | 41.32% (-1.47) | 41.24% (-1.54) | -1.85 [-3.69, -0.09], p=0.1211, 4/0/5 |
| `D2b_stem_post_norm` | `R6_latent_csp_lda` | 43.65% | 37.77% (-5.88) | 37.62% (-6.03) | 37.60% (-6.05) | -6.42 [-9.67, -3.04], p=0.0117, 1/0/8 |
| `D3_block_1` | `R0_valid_mean` | 35.47% | 35.63% (+0.15) | 34.78% (-0.69) | 34.99% (-0.48) | — (ref) |
| `D3_block_1` | `R5b_log_gram_tcent` | 42.77% | 37.83% (-4.94) | 38.21% (-4.56) | 38.02% (-4.75) | -3.86 [-6.12, -1.72], p=0.0156, 1/1/7 |
| `D3_block_1` | `R6_latent_csp_lda` | 43.63% | 34.80% (-8.83) | 34.16% (-9.47) | 34.32% (-9.32) | -8.78 [-13.07, -4.82], p=0.0039, 0/0/9 |
| `D4_block_mid` | `R0_valid_mean` | 35.28% | 41.20% (+5.93) | 42.30% (+7.03) | 41.90% (+6.62) | — (ref) |
| `D4_block_mid` | `R5b_log_gram_tcent` | 42.84% | 37.79% (-5.05) | 38.79% (-4.04) | 39.39% (-3.45) | -11.07 [-17.16, -4.79], p=0.0156, 1/0/8 |
| `D4_block_mid` | `R6_latent_csp_lda` | 43.64% | 36.75% (-6.89) | 34.28% (-9.36) | 34.72% (-8.92) | -16.39 [-23.65, -9.28], p=0.0039, 0/0/9 |
| `D5a_block_last_pre` | `R0_valid_mean` | 35.34% | 34.82% (-0.52) | 38.73% (+3.40) | 37.89% (+2.55) | — (ref) |
| `D5a_block_last_pre` | `R5b_log_gram_tcent` | 42.84% | 28.28% (-14.56) | 29.69% (-13.15) | 30.13% (-12.71) | -16.54 [-24.74, -8.03], p=0.0117, 1/0/8 |
| `D5a_block_last_pre` | `R6_latent_csp_lda` | 43.63% | 28.82% (-14.81) | 27.97% (-15.66) | 28.67% (-14.96) | -19.05 [-27.71, -11.01], p=0.0039, 0/0/9 |
| `D5b_block_last_post` | `R0_valid_mean` | 35.40% | 35.11% (-0.30) | 38.95% (+3.54) | 38.12% (+2.71) | — (ref) |
| `D5b_block_last_post` | `R5b_log_gram_tcent` | 42.92% | 29.26% (-13.66) | 29.76% (-13.16) | 29.92% (-13.00) | -16.70 [-24.83, -8.38], p=0.0078, 1/0/8 |
| `D5b_block_last_post` | `R6_latent_csp_lda` | 43.61% | 28.82% (-14.79) | 28.12% (-15.48) | 28.34% (-15.27) | -19.03 [-27.41, -11.17], p=0.0039, 0/0/9 |

#### `2cls` LOSO

| Depth | Readout | Random(3) | C5 (`Δ`) | Final (`Δ`) | EMA (`Δ`) | `I_R(Final)` [CI95, p, W/T/L] |
|---|---|---:|---:|---:|---:|---|
| `D2a_stem_pre_norm` | `R0_valid_mean` | 52.03% | 52.24% (+0.21) | 52.01% (-0.03) | 51.93% (-0.10) | — (ref) |
| `D2a_stem_pre_norm` | `R5b_log_gram_tcent` | 68.33% | 61.77% (-6.56) | 61.65% (-6.67) | 61.69% (-6.64) | -6.65 [-11.27, -2.28], p=0.0234, 2/0/7 |
| `D2a_stem_pre_norm` | `R6_latent_csp_lda` | 71.10% | 61.15% (-9.95) | 61.46% (-9.65) | 61.50% (-9.61) | -9.62 [-13.86, -5.58], p=0.0078, 1/0/8 |
| `D2b_stem_post_norm` | `R0_valid_mean` | 51.86% | 51.81% (-0.05) | 53.36% (+1.49) | 53.20% (+1.34) | — (ref) |
| `D2b_stem_post_norm` | `R5b_log_gram_tcent` | 66.99% | 62.23% (-4.76) | 63.08% (-3.91) | 63.27% (-3.72) | -5.40 [-8.02, -2.65], p=0.0117, 1/0/8 |
| `D2b_stem_post_norm` | `R6_latent_csp_lda` | 68.65% | 63.08% (-5.57) | 63.54% (-5.11) | 63.50% (-5.14) | -6.60 [-9.04, -4.28], p=0.0039, 0/0/9 |
| `D3_block_1` | `R0_valid_mean` | 52.04% | 50.81% (-1.23) | 51.23% (-0.81) | 51.00% (-1.04) | — (ref) |
| `D3_block_1` | `R5b_log_gram_tcent` | 67.00% | 60.80% (-6.20) | 59.49% (-7.51) | 59.30% (-7.70) | -6.70 [-10.29, -3.50], p=0.0039, 0/0/9 |
| `D3_block_1` | `R6_latent_csp_lda` | 68.63% | 60.88% (-7.75) | 59.57% (-9.07) | 59.34% (-9.30) | -8.26 [-12.32, -4.75], p=0.0039, 0/0/9 |
| `D4_block_mid` | `R0_valid_mean` | 52.15% | 64.31% (+12.17) | 63.66% (+11.51) | 65.05% (+12.90) | — (ref) |
| `D4_block_mid` | `R5b_log_gram_tcent` | 66.94% | 61.46% (-5.48) | 59.10% (-7.83) | 59.45% (-7.48) | -19.34 [-30.05, -9.71], p=0.0039, 0/0/9 |
| `D4_block_mid` | `R6_latent_csp_lda` | 68.67% | 61.50% (-7.18) | 57.37% (-11.30) | 57.79% (-10.88) | -22.81 [-36.33, -11.01], p=0.0039, 0/0/9 |
| `D5a_block_last_pre` | `R0_valid_mean` | 52.13% | 60.80% (+8.67) | 61.88% (+9.75) | 60.57% (+8.44) | — (ref) |
| `D5a_block_last_pre` | `R5b_log_gram_tcent` | 66.95% | 54.17% (-12.78) | 52.70% (-14.25) | 52.08% (-14.87) | -24.00 [-35.93, -12.82], p=0.0039, 0/0/9 |
| `D5a_block_last_pre` | `R6_latent_csp_lda` | 68.65% | 54.44% (-14.21) | 52.35% (-16.29) | 53.16% (-15.48) | -26.04 [-37.26, -15.56], p=0.0039, 0/0/9 |
| `D5b_block_last_post` | `R0_valid_mean` | 52.01% | 61.23% (+9.22) | 61.46% (+9.45) | 60.61% (+8.60) | — (ref) |
| `D5b_block_last_post` | `R5b_log_gram_tcent` | 67.00% | 53.90% (-13.10) | 52.47% (-14.53) | 52.43% (-14.57) | -23.98 [-36.47, -12.23], p=0.0039, 0/0/9 |
| `D5b_block_last_post` | `R6_latent_csp_lda` | 68.67% | 53.55% (-15.12) | 53.05% (-15.63) | 53.78% (-14.89) | -25.08 [-36.56, -14.42], p=0.0039, 0/0/9 |


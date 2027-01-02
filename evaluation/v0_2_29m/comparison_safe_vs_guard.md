# NeoBrainBERT-29M v0.2 Milestone Comparison Report

> **Governance & Provenance Banner**
> - `overlap_status = unresolved` (see `evaluation/v0_2_29m/OVERLAP_AUDIT_29M_V0_2.md`; **never** claim `OOD-Unseen`).
> - **Development benchmarks**: `BNCI2014_001`, `EEGMMIDB` (used repeatedly in design diagnostics).
> - **Confirmation benchmark**: `Sleep-EDF-20` (`confirmation`).
> - **Confirmation pilots**: 3-patient `CHB-MIT` (`chb01,02,03`) and 3-patient `Siena` (`PN00,05,09`) are tagged `confirmation_pilot`; remaining patients are reserved for true independent confirmation.
> - **Strict separation**: Native (`gamma=1.0`) tables NEVER mix with post-hoc counterfactual `W_gamma < 1.0` interventions.

## 0. Three-Budget Accounting

```json
{
  "guard_run_status.json": {
    "budgets": {
      "global_effective_target_token_draws": 840387762,
      "global_valid_token_draws": 2184061200,
      "gpu_hours": 34.97,
      "peak_temp_c": 64.0,
      "peak_vram_max_mib": 15093,
      "wall_seconds": 31472.99
    },
    "exit_code": 0,
    "l1_final_step": 11000,
    "l1_final_valid_tokens": 2184061200,
    "l2_committed_sha256": "3d76a202b6a3ab64c1125cb5ef733a393a8274931ef4a14b4d89fdbc7ffd0604",
    "l2_step": 11000,
    "l2_valid_tokens": 2184061200,
    "max_steps": 11000,
    "published_data_exhausted": null,
    "published_l2_final": true,
    "reasons": [],
    "recorded_utc": "2027-01-01T21:18:39.764910+00:00",
    "schema": "neobrainbert-29m-v0-2-run-status/2",
    "terminal_state": "COMPLETED"
  },
  "safe_run_status.json": {
    "budgets": {
      "global_effective_target_token_draws": 912163316,
      "global_valid_token_draws": 2184061200,
      "gpu_hours": 34.869,
      "peak_temp_c": 64.0,
      "peak_vram_max_mib": 15231,
      "wall_seconds": 31382.08
    },
    "exit_code": 0,
    "l1_final_step": 11000,
    "l1_final_valid_tokens": 2184061200,
    "l2_committed_sha256": "3e96579c3be6dde2e7a11b60945ffc95090f72776e87499b6c3e71d053fcf2c3",
    "l2_step": 11000,
    "l2_valid_tokens": 2184061200,
    "max_steps": 11000,
    "published_data_exhausted": null,
    "published_l2_final": true,
    "reasons": [],
    "recorded_utc": "2027-01-01T12:32:56.048229+00:00",
    "schema": "neobrainbert-29m-v0-2-run-status/2",
    "terminal_state": "COMPLETED"
  }
}
```

## 1. Spectral Evolution (`W1`) & Key-Depth Gram Similarity (`D2a / D2b / D4 / D5b`)

| Variant | Milestone | Comp | `PR` | `erank` | `top1%` | `dc%` | `edge%` | B3 `D2a/D2b/D4/D5b` | B0 `D2a/D2b/D4/D5b` |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `guard` | `1000M` | `student` | 69.03 | 97.2 | 5.9 | 1.53 | 33.2 | 0.950/0.975/0.409/0.490 | 0.962/0.973/0.237/0.374 |
| `guard` | `1000M` | `teacher_ema` | 70.76 | 98.1 | 5.6 | 1.48 | 32.9 | 0.956/0.976/0.476/0.520 | 0.965/0.974/0.261/0.386 |
| `guard` | `FINAL` | `student` | 61.71 | 93.2 | 6.8 | 1.80 | 34.5 | 0.908/0.970/0.272/0.462 | 0.943/0.966/0.188/0.424 |
| `guard` | `FINAL` | `teacher_ema` | 62.96 | 94.0 | 6.6 | 1.76 | 34.3 | 0.920/0.971/0.285/0.482 | 0.949/0.967/0.195/0.420 |
| `safe` | `0M` | `student` | 98.88 | 110.5 | 1.8 | 0.81 | 24.8 | 0.984/0.983/0.983/0.983 | 0.988/0.984/0.984/0.984 |
| `safe` | `500M` | `student` | 82.08 | 102.9 | 4.2 | 1.07 | 31.1 | 0.978/0.983/0.884/0.836 | 0.977/0.979/0.560/0.516 |
| `safe` | `500M` | `teacher_ema` | 84.34 | 103.9 | 4.0 | 1.05 | 30.6 | 0.981/0.983/0.921/0.909 | 0.979/0.980/0.643/0.630 |
| `safe` | `1000M` | `student` | 70.15 | 97.5 | 5.6 | 1.50 | 33.2 | 0.950/0.976/0.459/0.449 | 0.962/0.973/0.226/0.352 |
| `safe` | `1000M` | `teacher_ema` | 71.71 | 98.3 | 5.4 | 1.44 | 33.0 | 0.956/0.977/0.486/0.461 | 0.965/0.974/0.239/0.349 |
| `safe` | `FINAL` | `student` | 62.77 | 93.5 | 6.5 | 1.77 | 34.6 | 0.903/0.969/0.243/0.482 | 0.942/0.965/0.163/0.412 |
| `safe` | `FINAL` | `teacher_ema` | 64.11 | 94.4 | 6.3 | 1.74 | 34.3 | 0.917/0.970/0.277/0.498 | 0.948/0.967/0.176/0.409 |
| `v0_1_hist` | `T29_000500M` | `student` | 71.89 | 98.2 | 5.1 | 1.76 | 33.9 | 0.983/0.980/0.974/0.974 | 0.981/0.979/0.931/0.911 |
| `v0_1_hist` | `T29_001000M` | `student` | 26.12 | 65.5 | 12.5 | 1.59 | 47.2 | 0.928/0.956/0.710/0.671 | 0.953/0.963/0.394/0.436 |

## 2. Development Benchmarks (`BNCI2014_001`, `EEGMMIDB`) — Native Only

| Dataset | Endpoint | Variant | Milestone | Comp | BA% | Rnd3% | `Δ vs Rnd3` | `Δ vs Step0` |
|---|---|---|---|---|---:|---:|---|---|
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `guard` | `1000M` | `student` | 59.14 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `guard` | `FINAL` | `student` | 65.97 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `guard` | `FINAL` | `teacher_ema` | 64.54 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `safe` | `0M` | `student` | 50.96 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `safe` | `500M` | `student` | 51.35 | — | — | +0.39 pp (p=0.9375) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `safe` | `500M` | `teacher_ema` | 51.58 | — | — | +0.62 pp (p=0.5000) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `safe` | `1000M` | `student` | 60.88 | — | — | +9.92 pp (p=0.0078) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `safe` | `1000M` | `teacher_ema` | 58.91 | — | — | +7.95 pp (p=0.0156) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `safe` | `FINAL` | `student` | 62.85 | — | — | +11.88 pp (p=0.0039) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `safe` | `FINAL` | `teacher_ema` | 64.00 | — | — | +13.04 pp (p=0.0039) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `v0_1` | `T29_000500M` | `student` | 52.58 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `v0_1` | `T29_001000M` | `student` | 51.66 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `guard` | `1000M` | `student` | 59.61 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `guard` | `FINAL` | `student` | 64.54 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `guard` | `FINAL` | `teacher_ema` | 64.27 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `safe` | `0M` | `student` | 51.00 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `safe` | `500M` | `student` | 52.20 | — | — | +1.20 pp (p=0.4219) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `safe` | `500M` | `teacher_ema` | 50.62 | — | — | -0.39 pp (p=0.8125) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `safe` | `1000M` | `student` | 63.77 | — | — | +12.77 pp (p=0.0039) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `safe` | `1000M` | `teacher_ema` | 62.73 | — | — | +11.73 pp (p=0.0039) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `safe` | `FINAL` | `student` | 65.35 | — | — | +14.35 pp (p=0.0039) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `safe` | `FINAL` | `teacher_ema` | 66.28 | — | — | +15.28 pp (p=0.0039) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `v0_1` | `T29_000500M` | `student` | 50.31 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `v0_1` | `T29_001000M` | `student` | 51.35 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `guard` | `1000M` | `student` | 68.79 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `guard` | `FINAL` | `student` | 67.94 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `guard` | `FINAL` | `teacher_ema` | 68.17 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `safe` | `0M` | `student` | 67.01 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `safe` | `500M` | `student` | 69.29 | — | — | +2.28 pp (p=0.0312) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `safe` | `500M` | `teacher_ema` | 69.41 | — | — | +2.39 pp (p=0.0469) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `safe` | `1000M` | `student` | 67.98 | — | — | +0.96 pp (p=0.2266) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `safe` | `1000M` | `teacher_ema` | 68.44 | — | — | +1.43 pp (p=0.1016) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `safe` | `FINAL` | `student` | 67.44 | — | — | +0.42 pp (p=0.7422) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `safe` | `FINAL` | `teacher_ema` | 68.25 | — | — | +1.23 pp (p=0.1797) |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `v0_1` | `T29_000500M` | `student` | 69.21 | — | — | — |
| `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `v0_1` | `T29_001000M` | `student` | 68.48 | — | — | — |
| `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `guard` | `1000M` | `student` | 58.76 | — | — | — |
| `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `guard` | `FINAL` | `student` | 57.72 | — | — | — |
| `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `guard` | `FINAL` | `teacher_ema` | 56.98 | — | — | — |
| `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `safe` | `0M` | `student` | 52.85 | — | — | — |
| `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `safe` | `500M` | `student` | 54.40 | — | — | +1.54 pp (p=0.3203) |
| `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `safe` | `500M` | `teacher_ema` | 54.98 | — | — | +2.12 pp (p=0.3242) |
| `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `safe` | `1000M` | `student` | 59.18 | — | — | +6.33 pp (p=0.0156) |
| `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `safe` | `1000M` | `teacher_ema` | 58.33 | — | — | +5.48 pp (p=0.0117) |
| `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `safe` | `FINAL` | `student` | 60.26 | — | — | +7.41 pp (p=0.0117) |
| `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `safe` | `FINAL` | `teacher_ema` | 61.77 | — | — | +8.91 pp (p=0.0117) |
| `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `guard` | `1000M` | `student` | 59.61 | — | — | — |
| `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `guard` | `FINAL` | `student` | 60.73 | — | — | — |
| `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `guard` | `FINAL` | `teacher_ema` | 60.61 | — | — | — |
| `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `safe` | `0M` | `student` | 52.97 | — | — | — |
| `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `safe` | `500M` | `student` | 53.74 | — | — | +0.77 pp (p=0.4922) |
| `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `safe` | `500M` | `teacher_ema` | 52.85 | — | — | -0.12 pp (p=0.9375) |
| `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `safe` | `1000M` | `student` | 61.03 | — | — | +8.06 pp (p=0.0117) |
| `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `safe` | `1000M` | `teacher_ema` | 59.99 | — | — | +7.02 pp (p=0.0117) |
| `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `safe` | `FINAL` | `student` | 65.05 | — | — | +12.08 pp (p=0.0039) |
| `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `safe` | `FINAL` | `teacher_ema` | 66.01 | — | — | +13.04 pp (p=0.0039) |
| `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `guard` | `1000M` | `student` | 58.95 | — | — | — |
| `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `guard` | `FINAL` | `student` | 58.14 | — | — | — |
| `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `guard` | `FINAL` | `teacher_ema` | 58.53 | — | — | — |
| `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `safe` | `0M` | `student` | 59.45 | — | — | — |
| `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `safe` | `500M` | `student` | 61.30 | — | — | +1.85 pp (p=0.3047) |
| `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `safe` | `500M` | `teacher_ema` | 62.46 | — | — | +3.01 pp (p=0.1016) |
| `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `safe` | `1000M` | `student` | 58.10 | — | — | -1.35 pp (p=0.3086) |
| `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `safe` | `1000M` | `teacher_ema` | 59.22 | — | — | -0.23 pp (p=0.8945) |
| `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `safe` | `FINAL` | `student` | 57.29 | — | — | -2.16 pp (p=0.2969) |
| `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `safe` | `FINAL` | `teacher_ema` | 56.37 | — | — | -3.09 pp (p=0.1445) |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `guard` | `1000M` | `student` | 58.37 | — | — | — |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `guard` | `FINAL` | `student` | 56.91 | — | — | — |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `guard` | `FINAL` | `teacher_ema` | 59.41 | — | — | — |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `safe` | `0M` | `student` | 52.89 | — | — | — |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `safe` | `500M` | `student` | 53.05 | — | — | +0.15 pp (p=0.8750) |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `safe` | `500M` | `teacher_ema` | 53.78 | — | — | +0.89 pp (p=0.5312) |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `safe` | `1000M` | `student` | 57.14 | — | — | +4.24 pp (p=0.0156) |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `safe` | `1000M` | `teacher_ema` | 56.29 | — | — | +3.40 pp (p=0.1367) |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `safe` | `FINAL` | `student` | 58.02 | — | — | +5.13 pp (p=0.0391) |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `safe` | `FINAL` | `teacher_ema` | 57.37 | — | — | +4.48 pp (p=0.0703) |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `guard` | `1000M` | `student` | 59.07 | — | — | — |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `guard` | `FINAL` | `student` | 60.61 | — | — | — |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `guard` | `FINAL` | `teacher_ema` | 58.64 | — | — | — |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `safe` | `0M` | `student` | 52.70 | — | — | — |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `safe` | `500M` | `student` | 52.89 | — | — | +0.19 pp (p=0.8438) |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `safe` | `500M` | `teacher_ema` | 53.74 | — | — | +1.04 pp (p=0.2930) |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `safe` | `1000M` | `student` | 59.92 | — | — | +7.21 pp (p=0.0078) |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `safe` | `1000M` | `teacher_ema` | 57.64 | — | — | +4.94 pp (p=0.0312) |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `safe` | `FINAL` | `student` | 61.84 | — | — | +9.14 pp (p=0.0039) |
| `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `safe` | `FINAL` | `teacher_ema` | 62.73 | — | — | +10.03 pp (p=0.0039) |
| `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `guard` | `1000M` | `student` | 55.65 | — | — | — |
| `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `guard` | `FINAL` | `student` | 56.50 | — | — | — |
| `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `guard` | `FINAL` | `teacher_ema` | 54.34 | — | — | — |
| `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `safe` | `0M` | `student` | 48.27 | — | — | — |
| `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `safe` | `500M` | `student` | 52.29 | — | — | +4.02 pp (p=0.0107) |
| `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `safe` | `500M` | `teacher_ema` | 48.49 | — | — | +0.21 pp (p=0.9017) |
| `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `safe` | `1000M` | `student` | 57.86 | — | — | +9.58 pp (p=0.0000) |
| `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `safe` | `1000M` | `teacher_ema` | 56.97 | — | — | +8.70 pp (p=0.0006) |
| `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `safe` | `FINAL` | `student` | 54.18 | — | — | +5.90 pp (p=0.0030) |
| `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `safe` | `FINAL` | `teacher_ema` | 54.44 | — | — | +6.17 pp (p=0.0015) |
| `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `guard` | `1000M` | `student` | 70.08 | — | — | — |
| `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `guard` | `FINAL` | `student` | 62.87 | — | — | — |
| `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `guard` | `FINAL` | `teacher_ema` | 66.14 | — | — | — |
| `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `safe` | `0M` | `student` | 60.29 | — | — | — |
| `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `safe` | `500M` | `student` | 70.43 | — | — | +10.14 pp (p=0.0002) |
| `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `safe` | `500M` | `teacher_ema` | 69.17 | — | — | +8.88 pp (p=0.0007) |
| `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `safe` | `1000M` | `student` | 71.34 | — | — | +11.04 pp (p=0.0000) |
| `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `safe` | `1000M` | `teacher_ema` | 69.88 | — | — | +9.58 pp (p=0.0001) |
| `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `safe` | `FINAL` | `student` | 67.10 | — | — | +6.81 pp (p=0.0012) |
| `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `safe` | `FINAL` | `teacher_ema` | 69.12 | — | — | +8.83 pp (p=0.0001) |
| `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `guard` | `1000M` | `student` | 47.04 | — | — | — |
| `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `guard` | `FINAL` | `student` | 51.89 | — | — | — |
| `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `guard` | `FINAL` | `teacher_ema` | 52.59 | — | — | — |
| `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `safe` | `0M` | `student` | 51.83 | — | — | — |
| `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `safe` | `500M` | `student` | 53.32 | — | — | +1.49 pp (p=0.4988) |
| `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `safe` | `500M` | `teacher_ema` | 52.32 | — | — | +0.49 pp (p=0.8174) |
| `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `safe` | `1000M` | `student` | 52.33 | — | — | +0.50 pp (p=0.7811) |
| `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `safe` | `1000M` | `teacher_ema` | 53.73 | — | — | +1.90 pp (p=0.4121) |
| `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `safe` | `FINAL` | `student` | 51.98 | — | — | +0.16 pp (p=0.9362) |
| `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `safe` | `FINAL` | `teacher_ema` | 53.61 | — | — | +1.78 pp (p=0.4382) |
| `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `guard` | `1000M` | `student` | 50.85 | — | — | — |
| `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `guard` | `FINAL` | `student` | 52.59 | — | — | — |
| `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `guard` | `FINAL` | `teacher_ema` | 51.90 | — | — | — |
| `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `safe` | `0M` | `student` | 52.01 | — | — | — |
| `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `safe` | `500M` | `student` | 54.54 | — | — | +2.53 pp (p=0.3162) |
| `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `safe` | `500M` | `teacher_ema` | 52.89 | — | — | +0.88 pp (p=0.5924) |
| `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `safe` | `1000M` | `student` | 50.71 | — | — | -1.29 pp (p=0.5381) |
| `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `safe` | `1000M` | `teacher_ema` | 53.19 | — | — | +1.19 pp (p=0.5502) |
| `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `safe` | `FINAL` | `student` | 53.87 | — | — | +1.87 pp (p=0.4214) |
| `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `safe` | `FINAL` | `teacher_ema` | 54.79 | — | — | +2.78 pp (p=0.1683) |

## 3. Confirmation (`Sleep-EDF-20`) & Confirmation Pilots (3-pat `CHB-MIT`, `Siena`) — Native Only

| Dataset | Endpoint | Variant | Milestone | Comp | BA% | Rnd3% | `Δ vs Rnd3` | `Δ vs Step0` |
|---|---|---|---|---|---:|---:|---|---|
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `guard` | `1000M` | `student` | 69.24 | — | — | — |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `guard` | `FINAL` | `student` | 68.94 | — | — | — |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `guard` | `FINAL` | `teacher_ema` | 68.51 | — | — | — |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `safe` | `0M` | `student` | 70.82 | — | — | — |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `safe` | `500M` | `student` | 71.65 | — | — | +0.83 pp (p=0.3595) |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `safe` | `500M` | `teacher_ema` | 71.54 | — | — | +0.72 pp (p=0.4963) |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `safe` | `1000M` | `student` | 69.41 | — | — | -1.41 pp (p=0.3277) |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `safe` | `1000M` | `teacher_ema` | 69.57 | — | — | -1.25 pp (p=0.3610) |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `safe` | `FINAL` | `student` | 67.95 | — | — | -2.87 pp (p=0.0413) |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `safe` | `FINAL` | `teacher_ema` | 68.01 | — | — | -2.81 pp (p=0.0426) |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `v0_1` | `T29_001000M` | `student` | 71.29 | — | — | — |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `v0_1` | `T29_001000M` | `teacher_ema` | 70.86 | — | — | — |
| `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `guard` | `1000M` | `student` | 69.27 | — | — | — |
| `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `guard` | `FINAL` | `student` | 68.93 | — | — | — |
| `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `guard` | `FINAL` | `teacher_ema` | 69.20 | — | — | — |
| `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `safe` | `0M` | `student` | 70.65 | — | — | — |
| `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `safe` | `500M` | `student` | 71.67 | — | — | +1.01 pp (p=0.2964) |
| `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `safe` | `500M` | `teacher_ema` | 71.88 | — | — | +1.23 pp (p=0.2342) |
| `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `safe` | `1000M` | `student` | 69.77 | — | — | -0.89 pp (p=0.5169) |
| `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `safe` | `1000M` | `teacher_ema` | 70.43 | — | — | -0.23 pp (p=0.8447) |
| `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `safe` | `FINAL` | `student` | 68.68 | — | — | -1.97 pp (p=0.1662) |
| `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `safe` | `FINAL` | `teacher_ema` | 68.52 | — | — | -2.14 pp (p=0.1375) |
| `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `v0_1` | `T29_001000M` | `student` | 71.48 | — | — | — |
| `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `v0_1` | `T29_001000M` | `teacher_ema` | 71.58 | — | — | — |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `guard` | `1000M` | `student` | 70.11 | — | — | — |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `guard` | `FINAL` | `student` | 69.54 | — | — | — |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `guard` | `FINAL` | `teacher_ema` | 69.25 | — | — | — |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `safe` | `0M` | `student` | 70.96 | — | — | — |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `safe` | `500M` | `student` | 72.24 | — | — | +1.28 pp (p=0.1821) |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `safe` | `500M` | `teacher_ema` | 72.35 | — | — | +1.39 pp (p=0.2058) |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `safe` | `1000M` | `student` | 69.85 | — | — | -1.11 pp (p=0.4558) |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `safe` | `1000M` | `teacher_ema` | 70.56 | — | — | -0.40 pp (p=0.7709) |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `safe` | `FINAL` | `student` | 69.01 | — | — | -1.95 pp (p=0.1248) |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `safe` | `FINAL` | `teacher_ema` | 69.09 | — | — | -1.86 pp (p=0.1539) |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `v0_1` | `T29_001000M` | `student` | 71.49 | — | — | — |
| `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `v0_1` | `T29_001000M` | `teacher_ema` | 71.67 | — | — | — |
| `chb_mit` | `valid_mean_mid_last/rms_0` | `safe` | `0M` | `student` | 79.36 | 77.08 | +2.28 pp (p=0.5000) | — |
| `chb_mit` | `valid_mean_mid_last/rms_0` | `safe` | `500M` | `student` | 71.57 | 77.08 | -5.51 pp (p=0.5000) | -7.79 pp (p=0.5000) |
| `chb_mit` | `valid_mean_mid_last/rms_0` | `safe` | `500M` | `teacher_ema` | 67.50 | 77.08 | -9.58 pp (p=0.2500) | -11.86 pp (p=0.5000) |
| `siena` | `valid_mean_mid_last/rms_0` | `safe` | `0M` | `student` | 79.40 | 79.65 | -0.25 pp (p=1.0000) | — |
| `siena` | `valid_mean_mid_last/rms_0` | `safe` | `500M` | `student` | 77.37 | 79.65 | -2.28 pp (p=0.5000) | -2.04 pp (p=1.0000) |
| `siena` | `valid_mean_mid_last/rms_0` | `safe` | `500M` | `teacher_ema` | 78.48 | 79.65 | -1.17 pp (p=0.5000) | -0.93 pp (p=1.0000) |

## 4. Matched-Milestone `Guard − Safe` (Native Only)

| Role | Milestone | Comp | Dataset | Endpoint | Guard% | Safe% | `Guard − Safe` |
|---|---|---|---|---|---:|---:|---|
| `development` | `1000M` | `student` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | 59.14 | 60.88 | -1.74 pp (p=0.1484) |
| `development` | `1000M` | `student` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | 59.61 | 63.77 | -4.17 pp (p=0.0391) |
| `development` | `1000M` | `student` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | 68.79 | 67.98 | +0.81 pp (p=0.0820) |
| `development` | `1000M` | `student` | `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | 58.76 | 59.18 | -0.42 pp (p=0.9844) |
| `development` | `1000M` | `student` | `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | 55.65 | 57.86 | -2.21 pp (p=0.1690) |
| `development` | `1000M` | `student` | `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | 70.08 | 71.34 | -1.26 pp (p=0.2751) |
| `confirmation` | `1000M` | `student` | `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | 69.24 | 69.41 | -0.16 pp (p=0.8174) |
| `development` | `FINAL` | `student` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | 65.97 | 62.85 | +3.13 pp (p=0.1211) |
| `development` | `FINAL` | `student` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | 64.54 | 65.35 | -0.81 pp (p=0.5117) |
| `development` | `FINAL` | `student` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | 67.94 | 67.44 | +0.50 pp (p=0.4688) |
| `development` | `FINAL` | `student` | `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | 57.72 | 60.26 | -2.55 pp (p=0.3516) |
| `development` | `FINAL` | `student` | `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | 56.50 | 54.18 | +2.32 pp (p=0.2090) |
| `development` | `FINAL` | `student` | `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | 62.87 | 67.10 | -4.23 pp (p=0.0082) |
| `confirmation` | `FINAL` | `student` | `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | 68.94 | 67.95 | +0.99 pp (p=0.1110) |
| `development` | `FINAL` | `teacher_ema` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | 64.54 | 64.00 | +0.54 pp (p=0.7578) |
| `development` | `FINAL` | `teacher_ema` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | 64.27 | 66.28 | -2.01 pp (p=0.1250) |
| `development` | `FINAL` | `teacher_ema` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | 68.17 | 68.25 | -0.08 pp (p=0.9375) |
| `development` | `FINAL` | `teacher_ema` | `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | 56.98 | 61.77 | -4.78 pp (p=0.0352) |
| `development` | `FINAL` | `teacher_ema` | `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | 54.34 | 54.44 | -0.10 pp (p=0.9422) |
| `development` | `FINAL` | `teacher_ema` | `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | 66.14 | 69.12 | -2.99 pp (p=0.0290) |
| `confirmation` | `FINAL` | `teacher_ema` | `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | 68.51 | 68.01 | +0.51 pp (p=0.3577) |

## 5. Post-Hoc Spectral Interventions (`gamma < 1.0`) — Counterfactual Only

> Strictly tagged `posthoc_counterfactual_intervention=True`. NEVER rank fairly as native architectures.

| Role | Regime | Dataset | Endpoint | Variant | Milestone | Comp | PostHoc% | Native% | `Δ (PostHoc − Native)` |
|---|---|---|---|---|---|---|---:|---:|---|
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `guard` | `1000M` | `student` | 57.68 | 59.14 | -1.47 pp (p=0.2969) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `guard` | `FINAL` | `student` | 64.35 | 65.97 | -1.62 pp (p=0.1211) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `safe` | `500M` | `student` | 51.70 | 51.35 | +0.35 pp (p=0.7031) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R0/loso` | `safe` | `1000M` | `student` | 61.61 | 60.88 | +0.73 pp (p=0.5625) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `guard` | `1000M` | `student` | 59.22 | 59.61 | -0.39 pp (p=0.7227) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `guard` | `FINAL` | `student` | 65.74 | 64.54 | +1.20 pp (p=0.3555) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `safe` | `500M` | `student` | 51.62 | 52.20 | -0.58 pp (p=0.6719) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R2/loso` | `safe` | `1000M` | `student` | 62.27 | 63.77 | -1.50 pp (p=0.2461) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `guard` | `1000M` | `student` | 68.98 | 68.79 | +0.19 pp (p=0.8750) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `guard` | `FINAL` | `student` | 68.52 | 67.94 | +0.58 pp (p=0.3359) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `safe` | `500M` | `student` | 69.68 | 69.29 | +0.39 pp (p=0.3359) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B3_mi_8_30/mid/2cls/R6/loso` | `safe` | `1000M` | `student` | 68.44 | 67.98 | +0.46 pp (p=0.3906) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `guard` | `1000M` | `student` | 60.80 | 58.76 | +2.04 pp (p=0.2227) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `guard` | `FINAL` | `student` | 62.38 | 57.72 | +4.67 pp (p=0.0195) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `safe` | `500M` | `student` | 53.97 | 54.40 | -0.42 pp (p=0.6289) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B0_native/mid/2cls/R0/loso` | `safe` | `1000M` | `student` | 60.73 | 59.18 | +1.54 pp (p=0.1719) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `guard` | `1000M` | `student` | 59.41 | 59.61 | -0.19 pp (p=0.8789) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `guard` | `FINAL` | `student` | 60.65 | 60.73 | -0.08 pp (p=0.9648) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `safe` | `500M` | `student` | 52.24 | 53.74 | -1.50 pp (p=0.1172) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B0_native/mid/2cls/R2/loso` | `safe` | `1000M` | `student` | 60.84 | 61.03 | -0.19 pp (p=0.8750) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `guard` | `1000M` | `student` | 56.21 | 58.95 | -2.74 pp (p=0.1484) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `guard` | `FINAL` | `student` | 56.25 | 58.14 | -1.89 pp (p=0.2969) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `safe` | `500M` | `student` | 56.94 | 61.30 | -4.36 pp (p=0.0625) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B0_native/mid/2cls/R6/loso` | `safe` | `1000M` | `student` | 54.71 | 58.10 | -3.40 pp (p=0.1289) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `guard` | `1000M` | `student` | 57.72 | 58.37 | -0.66 pp (p=0.4062) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `guard` | `FINAL` | `student` | 61.11 | 56.91 | +4.21 pp (p=0.0586) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `safe` | `500M` | `student` | 53.28 | 53.05 | +0.23 pp (p=0.8164) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R0/loso` | `safe` | `1000M` | `student` | 57.41 | 57.14 | +0.27 pp (p=0.8945) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `guard` | `1000M` | `student` | 57.29 | 59.07 | -1.77 pp (p=0.2734) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `guard` | `FINAL` | `student` | 59.65 | 60.61 | -0.96 pp (p=0.3438) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `safe` | `500M` | `student` | 52.62 | 52.89 | -0.27 pp (p=0.8203) |
| `development` | `posthoc_gamma_000` | `bnci2014_001` | `B6_eog_regressed_native/mid/2cls/R2/loso` | `safe` | `1000M` | `student` | 57.45 | 59.92 | -2.47 pp (p=0.1289) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `guard` | `1000M` | `student` | 53.27 | 55.65 | -2.38 pp (p=0.1808) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `guard` | `FINAL` | `student` | 55.48 | 56.50 | -1.02 pp (p=0.6599) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `safe` | `500M` | `student` | 51.16 | 52.29 | -1.13 pp (p=0.5186) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P2_native/valid_mean_last/inner_cv` | `safe` | `1000M` | `student` | 53.21 | 57.86 | -4.65 pp (p=0.0075) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `guard` | `1000M` | `student` | 68.56 | 70.08 | -1.52 pp (p=0.2284) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `guard` | `FINAL` | `student` | 64.19 | 62.87 | +1.32 pp (p=0.3792) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `safe` | `500M` | `student` | 71.77 | 70.43 | +1.34 pp (p=0.3283) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P2_native/lateralized_mid/inner_cv` | `safe` | `1000M` | `student` | 69.87 | 71.34 | -1.47 pp (p=0.1854) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `guard` | `1000M` | `student` | 51.73 | 47.04 | +4.68 pp (p=0.0003) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `guard` | `FINAL` | `student` | 51.04 | 51.89 | -0.86 pp (p=0.5631) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `safe` | `500M` | `student` | 52.47 | 53.32 | -0.86 pp (p=0.5875) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P3_clean_4_40/valid_mean_mid/inner_cv` | `safe` | `1000M` | `student` | 52.51 | 52.33 | +0.19 pp (p=0.9282) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `guard` | `1000M` | `student` | 50.75 | 50.85 | -0.10 pp (p=0.9431) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `guard` | `FINAL` | `student` | 53.91 | 52.59 | +1.32 pp (p=0.4093) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `safe` | `500M` | `student` | 52.83 | 54.54 | -1.71 pp (p=0.3512) |
| `development` | `posthoc_gamma_000` | `eegmmidb` | `P3_clean_4_40/valid_mean_last/inner_cv` | `safe` | `1000M` | `student` | 52.59 | 50.71 | +1.88 pp (p=0.2285) |
| `confirmation` | `posthoc_gamma_000` | `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `guard` | `1000M` | `student` | 70.20 | 69.24 | +0.96 pp (p=0.1687) |
| `confirmation` | `posthoc_gamma_000` | `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `guard` | `FINAL` | `student` | 69.99 | 68.94 | +1.05 pp (p=0.1505) |
| `confirmation` | `posthoc_gamma_000` | `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_0` | `safe` | `500M` | `student` | 71.77 | 71.65 | +0.12 pp (p=0.8241) |
| `confirmation` | `posthoc_gamma_000` | `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `guard` | `1000M` | `student` | 70.70 | 69.27 | +1.43 pp (p=0.0063) |
| `confirmation` | `posthoc_gamma_000` | `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `guard` | `FINAL` | `student` | 69.90 | 68.93 | +0.97 pp (p=0.0984) |
| `confirmation` | `posthoc_gamma_000` | `sleep_edf` | `native/valid_mean_mid_last/rms_0` | `safe` | `500M` | `student` | 71.63 | 71.67 | -0.04 pp (p=0.9406) |
| `confirmation` | `posthoc_gamma_000` | `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `guard` | `1000M` | `student` | 70.44 | 70.11 | +0.33 pp (p=0.5916) |
| `confirmation` | `posthoc_gamma_000` | `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `guard` | `FINAL` | `student` | 70.41 | 69.54 | +0.88 pp (p=0.2462) |
| `confirmation` | `posthoc_gamma_000` | `sleep_edf` | `chunk_15s/valid_mean_mid_last/rms_1` | `safe` | `500M` | `student` | 72.43 | 72.24 | +0.19 pp (p=0.6322) |
| `confirmation_pilot` | `posthoc_gamma_000` | `chb_mit` | `valid_mean_mid_last/rms_0` | `safe` | `500M` | `student` | 67.11 | 71.57 | -4.46 pp (p=1.0000) |
| `confirmation_pilot` | `posthoc_gamma_000` | `siena` | `valid_mean_mid_last/rms_0` | `safe` | `500M` | `student` | 83.76 | 77.37 | +6.39 pp (p=0.5000) |

# NeoBrainBERT-29M v0.2 Hardened Pilot Report (4× MTT S4000)

| Pilot | Config | Steps | Warmup | LR | Wall (s) | `s/step` | Global `tok/step` | L2 (MiB) | Peak VRAM (MiB) | Max `gn` | Skips | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `P1_v01_reg` | `v0.1 regression (scales=1.0, orig mask)` | 100 | 20 | 0.0003 | 371.1 | 3.71 | 200,000 | 633.2 | None | 0.171 | 0 | `ok` |
| `P1b_lr5e4_unscaled` | `LR-matched control (5e-4, scales=1.0, orig mask)` | 200 | 40 | 0.0005 | 649.4 | 3.25 | 198,076 | 633.2 | None | 0.173 | 0 | `ok` |
| `P2_peak_lr` | `branch LR (5e-4, 0.25/1.0/0.5, orig mask)` | 200 | 40 | 0.0005 | 651.9 | 3.26 | 198,076 | 633.2 | None | 0.173 | 0 | `ok` |
| `P3_guard_mix` | `branch LR + 70/20/10 guard mask` | 200 | 40 | 0.0005 | 692.2 | 3.46 | 198,076 | 633.2 | None | 0.173 | 0 | `ok` |
| `P4_resume_equiv` | `50 cont vs 25->stop->strict resume->50 (safe)` | 50 | 10 | 0.0005 | 1716.2 | 24.73 | 198,310 | — | None | 0.145 | 0 | `ok` |

## Throughput-Calibrated Main Run Budgets (includes 8% overhead)

| Target Tokens | `max_steps` | Recommended `warmup_steps` (9%) | Pure Time (h) | +8% Overhead (h) |
|---:|---:|---:|---:|---:|
| `2.0B` | 10,000 | 900 | 10.3 | 11.1 |
| `2.2B` | 11,000 | 990 | 11.3 | 12.2 |
| `2.4B` | 12,000 | 1,080 | 12.4 | 13.4 |
| `2.6B` | 13,000 | 1,170 | 13.4 | 14.5 |

## L2 Checkpoint Disk Budget (keep-all `max_checkpoints=32`)

- Single L2 size: **0.62 GB** (633.2 MiB)
- 32× L2 projected: **19.79 GB**
- Free disk at audit: **395.99 GB**

## Branch LR & FP32 Relative Update Norm `U_g(t)` — `P1b_lr5e4_unscaled`

| Step | `lr/enc` | `lr/lin` | `lr/spec` | `U/enc` | `U/lin` | `U/conv` | `U/spec` | `U/nd` | RMS `(lin/conv/spec)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 5.00e-08 | — | — | 0.00e+00 | — | — | — | 0.00e+00 | `0.238/0.242/0.162` |
| 20 | 2.38e-04 | — | — | 0.00e+00 | — | — | — | 0.00e+00 | `0.286/0.276/0.165` |
| 40 | 4.88e-04 | — | — | 0.00e+00 | — | — | — | 0.00e+00 | `0.316/0.223/0.155` |
| 100 | 3.65e-04 | — | — | 0.00e+00 | — | — | — | 0.00e+00 | `0.316/0.256/0.166` |
| 200 | 5.00e-05 | — | — | 0.00e+00 | — | — | — | 0.00e+00 | `0.279/0.239/0.179` |

## Branch LR & FP32 Relative Update Norm `U_g(t)` — `P2_peak_lr`

| Step | `lr/enc` | `lr/lin` | `lr/spec` | `U/enc` | `U/lin` | `U/conv` | `U/spec` | `U/nd` | RMS `(lin/conv/spec)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 5.00e-08 | 1.25e-08 | 2.50e-08 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | `0.238/0.242/0.162` |
| 20 | 2.38e-04 | 5.94e-05 | 1.19e-04 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | `0.268/0.277/0.162` |
| 40 | 4.88e-04 | 1.22e-04 | 2.44e-04 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | `0.250/0.222/0.154` |
| 100 | 3.65e-04 | 9.13e-05 | 1.83e-04 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | `0.272/0.236/0.156` |
| 200 | 5.00e-05 | 1.25e-05 | 2.50e-05 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | `0.242/0.220/0.163` |

## Mask Effective Supervision (`P2` vs `P3` last snapshot)

| Pilot | Sample `(o/g/l)` | Target `(o/g/l)` | Eff tgt tok/step | Guard fallback | Min ctx dist | `jepa (o/g/l)` |
|---|---|---|---:|---:|---:|---|
| `P2_peak_lr` | `1.00/0.00/0.00` | `1.00/0.00/0.00` | 11,439 | 0.000 | `—` | `0.000/0.000/0.000` |
| `P3_guard_mix` | `0.69/0.19/0.12` | `0.76/0.14/0.10` | 9,820 | 0.000 | `2.0/2.00` | `0.239/0.232/0.264` |

## P4 Interrupt/Resume Exact Equivalence Check

```json
{
  "ok": true,
  "checks": {
    "rc_all_zero": true,
    "phase_a_step_exact": true,
    "final_step_exact": true,
    "valid_tokens_exact_match": true,
    "fresh_tokens_exact_match": true,
    "skips_zero": true,
    "step_26_data_and_rng_exact": true,
    "all_group_lrs_match": true,
    "ema_momentum_match": true,
    "params_within_tol": true
  },
  "phase_a_saved": {
    "step": 25,
    "valid_tokens": 4986000
  },
  "step_50_tokens": {
    "cont_l2_valid": 9915480,
    "res_l2_valid": 9915480,
    "cont_l1_valid": 9915480,
    "res_l1_valid": 9915480,
    "cont_l1_fresh": 9906420,
    "res_l1_fresh": 9906420
  },
  "step_26_detail": {
    "epoch_match": true,
    "epoch_step_match": true,
    "window_uids_sha_match": true,
    "mask_rng_sha_match": true,
    "cont_first_uids": [
      1296604,
      685747,
      255936,
      180956,
      390881,
      1304364,
      1293746,
      405689
    ],
    "res_first_uids": [
      1296604,
      685747,
      255936,
      180956,
      390881,
      1304364,
      1293746,
      405689
    ]
  },
  "lr_checks": {
    "25": {
      "ok": true,
      "cont": {
        "encoder_decay": 0.00037714786244139796,
        "head_decay": 0.00037714786244139796,
        "no_decay": 0.00037714786244139796,
        "stem_conv_decay": 0.00037714786244139796,
        "stem_linear_decay": 9.428696561034949e-05,
        "stem_spectral_decay": 0.00018857393122069898
      },
      "res": {
        "encoder_decay": 0.00037714786244139796,
        "head_decay": 0.00037714786244139796,
        "no_decay": 0.00037714786244139796,
        "stem_conv_decay": 0.00037714786244139796,
        "stem_linear_decay": 9.428696561034949e-05,
        "stem_spectral_decay": 0.00018857393122069898
      }
    },
    "26": {
      "ok": true,
      "cont": {
        "encoder_decay": 0.0003611037722821452,
        "head_decay": 0.0003611037722821452,
        "no_decay": 0.0003611037722821452,
        "stem_conv_decay": 0.0003611037722821452,
        "stem_linear_decay": 9.02759430705363e-05,
        "stem_spectral_decay": 0.0001805518861410726
      },
      "res": {
        "encoder_decay": 0.0003611037722821452,
        "head_decay": 0.0003611037722821452,
        "no_decay": 0.0003611037722821452,
        "stem_conv_decay": 0.0003611037722821452,
        "stem_linear_decay": 9.02759430705363e-05,
        "stem_spectral_decay": 0.0001805518861410726
      }
    },
    "50": {
      "ok": true,
      "cont": {
        "encoder_decay": 5.069359991004621e-05,
        "head_decay": 5.069359991004621e-05,
        "no_decay": 5.069359991004621e-05,
        "stem_conv_decay": 5.069359991004621e-05,
        "stem_linear_decay": 1.2673399977511553e-05,
        "stem_spectral_decay": 2.5346799955023105e-05
      },
      "res": {
        "encoder_decay": 5.069359991004621e-05,
        "head_decay": 5.069359991004621e-05,
        "no_decay": 5.069359991004621e-05,
        "stem_conv_decay": 5.069359991004621e-05,
        "stem_linear_decay": 1.2673399977511553e-05,
        "stem_spectral_decay": 2.5346799955023105e-05
      }
    }
  },
  "ema_checks": {
    "25": {
      "ok": true,
      "cont": 0.99795,
      "res": 0.99795
    },
    "26": {
      "ok": true,
      "cont": 0.9980724415130822,
      "res": 0.9980724415130822
    },
    "50": {
      "ok": true,
      "cont": 0.9999,
      "res": 0.9999
    }
  },
  "param_diffs": {
    "student.safetensors": {
      "max_abs": 0.0,
      "rel_l2": 0.0,
      "ok": true
    },
    "teacher_ema.safetensors": {
      "max_abs": 0.0,
      "rel_l2": 0.0,
      "ok": true
    },
    "predictor.safetensors": {
      "max_abs": 0.0,
      "rel_l2": 0.0,
      "ok": true
    }
  }
}
```

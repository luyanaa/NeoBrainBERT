# `S0–S8` SVD Functional Subspace Causal Intervention

> **Governance Banner**: All `S1–S8` conditions are **post-hoc counterfactual interventions** (`posthoc_counterfactual_intervention=True`). `rms_matched` uses ONLY unlabeled BNCI calibration runs (`trials.size==0`). `overlap_status = unresolved`.
> **Strong-edge criterion**: a secondary edge direction is labelled strong when its edge energy share >= 0.75; otherwise S4 is explicitly the residual most edge-like two SVs, not a function-matched second pair.

> **v0.1 reference secondary edge pair**: SV[3, 4] (edge shares [0.937947304516085, 0.9350093799082628]).

## Model: `safe_1B_stu`

| Spec | Scale | Seed | `frob_ratio` | `rms_sf` | `Removed W%` | `Removed act%` | `JEPA` | `B3 R0/R2/R6` (mid 2c) | `B0 R0/R2` (mid 2c) | `B6 R0/R2` (mid 2c) | `P2 vm_l / lat_m` | `P3 vm_m / vm_l` |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| `S0_orig` | `raw` | — | 1.000 | 1.000 | 0.00 | 0.00 | 0.25443 | 60.88/63.77/67.98 | — | — | 57.86 / 71.34 | 52.33 / 50.71 |
| `S1_rm_sv12` | `raw` | — | 0.945 | 1.000 | 10.72 | 6.32 | 0.26665 | 63.16/61.81/63.58 | — | — | 54.31 / 70.02 | 53.49 / 53.52 |
| `S1_rm_sv12` | `rms_matched` | — | 0.976 | 1.033 | 10.72 | 6.32 | 0.26666 | 63.54/61.42/63.77 | — | — | 55.03 / 70.09 | 52.96 / 53.30 |
| `S2_atten50_sv12` | `raw` | — | 0.959 | 1.000 | 8.04 | 4.74 | 0.26282 | 64.47/61.77/66.86 | — | — | 53.67 / 69.07 | 52.60 / 53.29 |
| `S2_atten50_sv12` | `rms_matched` | — | 0.982 | 1.025 | 8.04 | 4.74 | 0.26283 | 64.08/61.84/66.82 | — | — | 54.37 / 68.85 | 52.92 / 52.86 |
| `S3_rm_slow` | `raw` | — | 0.991 | 1.000 | 1.82 | 18.18 | 0.24747 | 60.61/59.76/63.73 | — | — | 52.80 / 68.08 | 50.53 / 52.75 |
| `S3_rm_slow` | `rms_matched` | — | 1.095 | 1.106 | 1.82 | 18.18 | 0.24804 | 58.99/59.53/64.43 | — | — | 53.95 / 67.32 | 52.64 / 51.20 |
| `S4_rm_edge2` | `raw` | — | 0.983 | 1.000 | 3.47 | 6.11 | 0.25362 | 60.76/63.00/66.63 | — | — | 56.37 / 69.28 | 51.84 / 52.30 |
| `S4_rm_edge2` | `rms_matched` | — | 1.014 | 1.032 | 3.47 | 6.11 | 0.25399 | 61.07/62.89/66.82 | — | — | 56.86 / 69.53 | 52.01 / 51.67 |
| `S5_cap_top5` | `raw` | — | 0.960 | 1.000 | 7.87 | 6.74 | 0.26131 | 63.97/62.92/67.17 | — | — | 53.94 / 70.74 | 53.39 / 52.88 |
| `S5_cap_top5` | `rms_matched` | — | 0.994 | 1.036 | 7.87 | 6.74 | 0.26135 | 64.08/62.73/66.98 | — | — | 53.64 / 70.86 | 52.51 / 53.22 |
| `S7_rm_ideal_endpoints` | `raw` | — | 0.952 | 1.000 | 9.31 | 5.29 | 0.26923 | 61.38/62.15/65.93 | — | — | 53.02 / 68.72 | 53.94 / 52.35 |
| `S7_rm_ideal_endpoints` | `rms_matched` | — | 0.979 | 1.028 | 9.31 | 5.29 | 0.26957 | 61.84/61.69/66.20 | — | — | 53.74 / 67.64 | 53.74 / 52.87 |
| `S6_rand_energy_matched` | `raw` | 42 | 0.945 | 1.000 | 10.72 | 6.33 | 0.24812 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 43 | 0.945 | 1.000 | 10.72 | 4.37 | 0.24864 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 44 | 0.945 | 1.000 | 10.72 | 7.12 | 0.24670 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 45 | 0.945 | 1.000 | 10.72 | 11.50 | 0.25009 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 46 | 0.945 | 1.000 | 10.72 | 8.44 | 0.24627 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 47 | 0.945 | 1.000 | 10.72 | 8.11 | 0.24634 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 48 | 0.945 | 1.000 | 10.72 | 7.26 | 0.24884 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 49 | 0.945 | 1.000 | 10.72 | 9.64 | 0.24755 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 50 | 0.945 | 1.000 | 10.72 | 7.57 | 0.24949 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 51 | 0.945 | 1.000 | 10.72 | 4.68 | 0.24753 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 42 | 0.976 | 1.033 | 10.72 | 6.33 | 0.24845 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 43 | 0.966 | 1.023 | 10.72 | 4.37 | 0.24887 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 44 | 0.980 | 1.038 | 10.72 | 7.12 | 0.24719 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 45 | 1.004 | 1.063 | 10.72 | 11.50 | 0.25062 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 46 | 0.987 | 1.045 | 10.72 | 8.44 | 0.24689 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 47 | 0.986 | 1.043 | 10.72 | 8.11 | 0.24699 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 48 | 0.981 | 1.038 | 10.72 | 7.26 | 0.24906 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 49 | 0.994 | 1.052 | 10.72 | 9.64 | 0.24786 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 50 | 0.983 | 1.040 | 10.72 | 7.57 | 0.24983 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 51 | 0.968 | 1.024 | 10.72 | 4.68 | 0.24792 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 42 | 0.991 | 1.000 | 1.82 | 2.09 | 0.25365 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 43 | 0.991 | 1.000 | 1.82 | 0.59 | 0.25325 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 44 | 0.991 | 1.000 | 1.82 | 3.11 | 0.24900 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 45 | 0.991 | 1.000 | 1.82 | 2.36 | 0.25409 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 46 | 0.991 | 1.000 | 1.82 | -0.02 | 0.25180 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 47 | 0.991 | 1.000 | 1.82 | 0.73 | 0.25208 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 48 | 0.991 | 1.000 | 1.82 | 1.25 | 0.25331 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 49 | 0.991 | 1.000 | 1.82 | 3.81 | 0.25240 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 50 | 0.991 | 1.000 | 1.82 | 0.97 | 0.25294 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 51 | 0.991 | 1.000 | 1.82 | 0.89 | 0.25289 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 42 | 1.001 | 1.011 | 1.82 | 2.09 | 0.25375 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 43 | 0.994 | 1.003 | 1.82 | 0.59 | 0.25328 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 44 | 1.007 | 1.016 | 1.82 | 3.11 | 0.24915 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 45 | 1.003 | 1.012 | 1.82 | 2.36 | 0.25421 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 46 | 0.991 | 1.000 | 1.82 | -0.02 | 0.25180 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 47 | 0.994 | 1.004 | 1.82 | 0.73 | 0.25212 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 48 | 0.997 | 1.006 | 1.82 | 1.25 | 0.25337 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 49 | 1.010 | 1.020 | 1.82 | 3.81 | 0.25257 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 50 | 0.996 | 1.005 | 1.82 | 0.97 | 0.25300 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 51 | 0.995 | 1.004 | 1.82 | 0.89 | 0.25294 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 42 | 0.983 | 1.000 | 3.47 | 1.90 | 0.25079 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 43 | 0.983 | 1.000 | 3.47 | 0.78 | 0.25068 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 44 | 0.983 | 1.000 | 3.47 | 3.18 | 0.24880 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 45 | 0.983 | 1.000 | 3.47 | 3.16 | 0.25081 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 46 | 0.983 | 1.000 | 3.47 | 3.20 | 0.25071 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 47 | 0.983 | 1.000 | 3.47 | 1.30 | 0.24899 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 48 | 0.983 | 1.000 | 3.47 | 2.06 | 0.25136 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 49 | 0.983 | 1.000 | 3.47 | 4.45 | 0.24900 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 50 | 0.983 | 1.000 | 3.47 | 0.99 | 0.25173 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 51 | 0.983 | 1.000 | 3.47 | 1.93 | 0.25242 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 42 | 0.992 | 1.010 | 3.47 | 1.90 | 0.25086 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 43 | 0.986 | 1.004 | 3.47 | 0.78 | 0.25071 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 44 | 0.999 | 1.016 | 3.47 | 3.18 | 0.24896 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 45 | 0.998 | 1.016 | 3.47 | 3.16 | 0.25092 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 46 | 0.999 | 1.016 | 3.47 | 3.20 | 0.25090 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 47 | 0.989 | 1.007 | 3.47 | 1.30 | 0.24906 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 48 | 0.993 | 1.010 | 3.47 | 2.06 | 0.25144 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 49 | 1.005 | 1.023 | 3.47 | 4.45 | 0.24920 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 50 | 0.987 | 1.005 | 3.47 | 0.99 | 0.25178 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 51 | 0.992 | 1.010 | 3.47 | 1.93 | 0.25253 | — | — | — | — | — |
| `S8_eq_gamma0` | `raw` | — | 1.000 | 1.000 | 0.00 | -29.27 | 0.26440 | 61.61/62.27/68.44 | — | — | 53.21 / 69.87 | 52.51 / 52.59 |
| `S8_eq_gamma0` | `rms_matched` | — | 0.880 | 0.880 | 0.00 | -29.27 | 0.26422 | 62.69/62.23/67.32 | — | — | 53.61 / 69.85 | 52.25 / 51.50 |

### S4 secondary-edge pair diagnostics

| Condition | Selector label | Selected SVs (1-idx) | Edge shares | Strong pair | Overlap w/ v0.1 (mean cos² / max angle) | Removed W% | Removed act% (raw) |
|---|---|---|---|---|---:|---:|---:|
| `S4_rm_edge2__raw` | `residual_most_edge_like_two_svs` | [4, 5] | [0.567, 0.41] | False | 0.468 / 55.7° | 3.47% | 6.11% |
| `S4_rm_edge2__rms_matched` | `residual_most_edge_like_two_svs` | [4, 5] | [0.567, 0.41] | False | 0.468 / 55.7° | 3.47% | 6.11% |

### S6 random energy-matched controls

| Condition | Spec | Seed | Matched target | Target SVs (1-idx) | Target energy | Actual energy | Prefix col dim | Effective removed dim | Last beta | Removed act% (raw) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `S6_rand_energy_matched__raw__s42` | `S6_rand_energy_matched` | 42 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 14 | 14 | 0.6447 | 6.33% |
| `S6_rand_energy_matched__raw__s43` | `S6_rand_energy_matched` | 43 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 14 | 14 | 0.6472 | 4.37% |
| `S6_rand_energy_matched__raw__s44` | `S6_rand_energy_matched` | 44 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 14 | 14 | 0.3319 | 7.12% |
| `S6_rand_energy_matched__raw__s45` | `S6_rand_energy_matched` | 45 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 15 | 15 | 0.0267 | 11.50% |
| `S6_rand_energy_matched__raw__s46` | `S6_rand_energy_matched` | 46 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 15 | 15 | 0.0742 | 8.44% |
| `S6_rand_energy_matched__raw__s47` | `S6_rand_energy_matched` | 47 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 13 | 13 | 0.7958 | 8.11% |
| `S6_rand_energy_matched__raw__s48` | `S6_rand_energy_matched` | 48 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 15 | 15 | 0.2648 | 7.26% |
| `S6_rand_energy_matched__raw__s49` | `S6_rand_energy_matched` | 49 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 13 | 13 | 0.7395 | 9.64% |
| `S6_rand_energy_matched__raw__s50` | `S6_rand_energy_matched` | 50 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 15 | 15 | 0.0596 | 7.57% |
| `S6_rand_energy_matched__raw__s51` | `S6_rand_energy_matched` | 51 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 14 | 14 | 0.3299 | 4.68% |
| `S6_rand_energy_matched__rms_matched__s42` | `S6_rand_energy_matched` | 42 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 14 | 14 | 0.6447 | 6.33% |
| `S6_rand_energy_matched__rms_matched__s43` | `S6_rand_energy_matched` | 43 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 14 | 14 | 0.6472 | 4.37% |
| `S6_rand_energy_matched__rms_matched__s44` | `S6_rand_energy_matched` | 44 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 14 | 14 | 0.3319 | 7.12% |
| `S6_rand_energy_matched__rms_matched__s45` | `S6_rand_energy_matched` | 45 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 15 | 15 | 0.0267 | 11.50% |
| `S6_rand_energy_matched__rms_matched__s46` | `S6_rand_energy_matched` | 46 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 15 | 15 | 0.0742 | 8.44% |
| `S6_rand_energy_matched__rms_matched__s47` | `S6_rand_energy_matched` | 47 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 13 | 13 | 0.7958 | 8.11% |
| `S6_rand_energy_matched__rms_matched__s48` | `S6_rand_energy_matched` | 48 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 15 | 15 | 0.2648 | 7.26% |
| `S6_rand_energy_matched__rms_matched__s49` | `S6_rand_energy_matched` | 49 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 13 | 13 | 0.7395 | 9.64% |
| `S6_rand_energy_matched__rms_matched__s50` | `S6_rand_energy_matched` | 50 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 15 | 15 | 0.0596 | 7.57% |
| `S6_rand_energy_matched__rms_matched__s51` | `S6_rand_energy_matched` | 51 | S1_SV1_SV2 | None | 2.3858 | 2.3858 | 14 | 14 | 0.3299 | 4.68% |
| `S6_rand_energy_matched_s3__raw__s42` | `S6_rand_energy_matched_s3` | 42 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.2534 | 2.09% |
| `S6_rand_energy_matched_s3__raw__s43` | `S6_rand_energy_matched_s3` | 43 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.3268 | 0.59% |
| `S6_rand_energy_matched_s3__raw__s44` | `S6_rand_energy_matched_s3` | 44 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.0669 | 3.11% |
| `S6_rand_energy_matched_s3__raw__s45` | `S6_rand_energy_matched_s3` | 45 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.2340 | 2.36% |
| `S6_rand_energy_matched_s3__raw__s46` | `S6_rand_energy_matched_s3` | 46 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.0969 | -0.02% |
| `S6_rand_energy_matched_s3__raw__s47` | `S6_rand_energy_matched_s3` | 47 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.0816 | 0.73% |
| `S6_rand_energy_matched_s3__raw__s48` | `S6_rand_energy_matched_s3` | 48 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.4348 | 1.25% |
| `S6_rand_energy_matched_s3__raw__s49` | `S6_rand_energy_matched_s3` | 49 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.2706 | 3.81% |
| `S6_rand_energy_matched_s3__raw__s50` | `S6_rand_energy_matched_s3` | 50 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.3374 | 0.97% |
| `S6_rand_energy_matched_s3__raw__s51` | `S6_rand_energy_matched_s3` | 51 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.1631 | 0.89% |
| `S6_rand_energy_matched_s3__rms_matched__s42` | `S6_rand_energy_matched_s3` | 42 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.2534 | 2.09% |
| `S6_rand_energy_matched_s3__rms_matched__s43` | `S6_rand_energy_matched_s3` | 43 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.3268 | 0.59% |
| `S6_rand_energy_matched_s3__rms_matched__s44` | `S6_rand_energy_matched_s3` | 44 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.0669 | 3.11% |
| `S6_rand_energy_matched_s3__rms_matched__s45` | `S6_rand_energy_matched_s3` | 45 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.2340 | 2.36% |
| `S6_rand_energy_matched_s3__rms_matched__s46` | `S6_rand_energy_matched_s3` | 46 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.0969 | -0.02% |
| `S6_rand_energy_matched_s3__rms_matched__s47` | `S6_rand_energy_matched_s3` | 47 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.0816 | 0.73% |
| `S6_rand_energy_matched_s3__rms_matched__s48` | `S6_rand_energy_matched_s3` | 48 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.4348 | 1.25% |
| `S6_rand_energy_matched_s3__rms_matched__s49` | `S6_rand_energy_matched_s3` | 49 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.2706 | 3.81% |
| `S6_rand_energy_matched_s3__rms_matched__s50` | `S6_rand_energy_matched_s3` | 50 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.3374 | 0.97% |
| `S6_rand_energy_matched_s3__rms_matched__s51` | `S6_rand_energy_matched_s3` | 51 | S3_rm_slow | [3] | 0.4060 | 0.4060 | 3 | 3 | 0.1631 | 0.89% |
| `S6_rand_energy_matched_s4__raw__s42` | `S6_rand_energy_matched_s4` | 42 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.2682 | 1.90% |
| `S6_rand_energy_matched_s4__raw__s43` | `S6_rand_energy_matched_s4` | 43 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.4052 | 0.78% |
| `S6_rand_energy_matched_s4__raw__s44` | `S6_rand_energy_matched_s4` | 44 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.1765 | 3.18% |
| `S6_rand_energy_matched_s4__raw__s45` | `S6_rand_energy_matched_s4` | 45 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.2232 | 3.16% |
| `S6_rand_energy_matched_s4__raw__s46` | `S6_rand_energy_matched_s4` | 46 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.1910 | 3.20% |
| `S6_rand_energy_matched_s4__raw__s47` | `S6_rand_energy_matched_s4` | 47 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.0072 | 1.30% |
| `S6_rand_energy_matched_s4__raw__s48` | `S6_rand_energy_matched_s4` | 48 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.4897 | 2.06% |
| `S6_rand_energy_matched_s4__raw__s49` | `S6_rand_energy_matched_s4` | 49 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.1805 | 4.45% |
| `S6_rand_energy_matched_s4__raw__s50` | `S6_rand_energy_matched_s4` | 50 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.3518 | 0.99% |
| `S6_rand_energy_matched_s4__raw__s51` | `S6_rand_energy_matched_s4` | 51 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.2761 | 1.93% |
| `S6_rand_energy_matched_s4__rms_matched__s42` | `S6_rand_energy_matched_s4` | 42 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.2682 | 1.90% |
| `S6_rand_energy_matched_s4__rms_matched__s43` | `S6_rand_energy_matched_s4` | 43 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.4052 | 0.78% |
| `S6_rand_energy_matched_s4__rms_matched__s44` | `S6_rand_energy_matched_s4` | 44 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.1765 | 3.18% |
| `S6_rand_energy_matched_s4__rms_matched__s45` | `S6_rand_energy_matched_s4` | 45 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.2232 | 3.16% |
| `S6_rand_energy_matched_s4__rms_matched__s46` | `S6_rand_energy_matched_s4` | 46 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.1910 | 3.20% |
| `S6_rand_energy_matched_s4__rms_matched__s47` | `S6_rand_energy_matched_s4` | 47 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.0072 | 1.30% |
| `S6_rand_energy_matched_s4__rms_matched__s48` | `S6_rand_energy_matched_s4` | 48 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.4897 | 2.06% |
| `S6_rand_energy_matched_s4__rms_matched__s49` | `S6_rand_energy_matched_s4` | 49 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.1805 | 4.45% |
| `S6_rand_energy_matched_s4__rms_matched__s50` | `S6_rand_energy_matched_s4` | 50 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.3518 | 0.99% |
| `S6_rand_energy_matched_s4__rms_matched__s51` | `S6_rand_energy_matched_s4` | 51 | S4_rm_edge2 | [4, 5] | 0.7712 | 0.7712 | 5 | 5 | 0.2761 | 1.93% |

## Model: `v01_1B`

| Spec | Scale | Seed | `frob_ratio` | `rms_sf` | `Removed W%` | `Removed act%` | `JEPA` | `B3 R0/R2/R6` (mid 2c) | `B0 R0/R2` (mid 2c) | `B6 R0/R2` (mid 2c) | `P2 vm_l / lat_m` | `P3 vm_m / vm_l` |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| `S0_orig` | `raw` | — | 1.000 | 1.000 | 0.00 | 0.00 | 0.28645 | 51.66/51.35/68.48 | — | — | 49.16 / 70.47 | 51.94 / 52.71 |
| `S1_rm_sv12` | `raw` | — | 0.866 | 1.000 | 25.00 | 8.98 | 0.30903 | 52.74/52.93/68.17 | — | — | 52.22 / 67.68 | 47.97 / 52.90 |
| `S1_rm_sv12` | `rms_matched` | — | 0.908 | 1.048 | 25.00 | 8.98 | 0.31025 | 52.74/52.55/67.94 | — | — | 51.66 / 67.70 | 47.97 / 52.12 |
| `S2_atten50_sv12` | `raw` | — | 0.901 | 1.000 | 18.75 | 6.74 | 0.29479 | 52.24/51.31/67.90 | — | — | 51.79 / 68.87 | 52.73 / 53.26 |
| `S2_atten50_sv12` | `rms_matched` | — | 0.933 | 1.035 | 18.75 | 6.74 | 0.29523 | 52.70/51.47/68.02 | — | — | 52.35 / 68.89 | 51.82 / 53.28 |
| `S3_rm_slow` | `raw` | — | 0.991 | 1.000 | 1.79 | 30.55 | 0.27414 | 52.12/52.39/68.29 | — | — | 49.97 / 67.28 | 52.53 / 54.98 |
| `S3_rm_slow` | `rms_matched` | — | 1.189 | 1.200 | 1.79 | 30.55 | 0.27531 | 52.62/51.12/68.75 | — | — | 51.10 / 66.74 | 51.02 / 55.24 |
| `S4_rm_edge2` | `raw` | — | 0.971 | 1.000 | 5.74 | 5.01 | 0.29094 | 52.24/52.01/67.86 | — | — | 49.90 / 68.75 | 48.94 / 49.99 |
| `S4_rm_edge2` | `rms_matched` | — | 0.996 | 1.026 | 5.74 | 5.01 | 0.29156 | 52.12/52.51/67.98 | — | — | 50.44 / 70.91 | 50.25 / 50.16 |
| `S5_cap_top5` | `raw` | — | 0.862 | 1.000 | 25.74 | 17.98 | 0.29666 | 52.62/51.00/67.94 | — | — | 52.81 / 70.87 | 50.32 / 51.36 |
| `S5_cap_top5` | `rms_matched` | — | 0.952 | 1.104 | 25.74 | 17.98 | 0.29783 | 52.20/51.62/68.56 | — | — | 51.90 / 69.61 | 52.75 / 52.32 |
| `S7_rm_ideal_endpoints` | `raw` | — | 0.892 | 1.000 | 20.40 | 8.05 | 0.32203 | 52.39/53.01/67.86 | — | — | 51.77 / 67.89 | 49.97 / 53.58 |
| `S7_rm_ideal_endpoints` | `rms_matched` | — | 0.930 | 1.043 | 20.40 | 8.05 | 0.32378 | 52.12/52.93/67.98 | — | — | 51.47 / 66.46 | 49.69 / 54.06 |
| `S6_rand_energy_matched` | `raw` | 42 | 0.866 | 1.000 | 25.00 | 23.81 | 0.28843 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 43 | 0.866 | 1.000 | 25.00 | 13.34 | 0.29161 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 44 | 0.866 | 1.000 | 25.00 | 20.95 | 0.28804 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 45 | 0.866 | 1.000 | 25.00 | 18.09 | 0.29129 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 46 | 0.866 | 1.000 | 25.00 | 17.70 | 0.29033 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 47 | 0.866 | 1.000 | 25.00 | 18.91 | 0.29010 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 48 | 0.866 | 1.000 | 25.00 | 20.25 | 0.29012 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 49 | 0.866 | 1.000 | 25.00 | 18.00 | 0.29140 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 50 | 0.866 | 1.000 | 25.00 | 16.81 | 0.29193 | — | — | — | — | — |
| `S6_rand_energy_matched` | `raw` | 51 | 0.866 | 1.000 | 25.00 | 15.74 | 0.29319 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 42 | 0.992 | 1.146 | 25.00 | 23.81 | 0.29178 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 43 | 0.930 | 1.074 | 25.00 | 13.34 | 0.29403 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 44 | 0.974 | 1.125 | 25.00 | 20.95 | 0.29062 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 45 | 0.957 | 1.105 | 25.00 | 18.09 | 0.29476 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 46 | 0.955 | 1.102 | 25.00 | 17.70 | 0.29338 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 47 | 0.962 | 1.111 | 25.00 | 18.91 | 0.29289 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 48 | 0.970 | 1.120 | 25.00 | 20.25 | 0.29317 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 49 | 0.956 | 1.104 | 25.00 | 18.00 | 0.29410 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 50 | 0.949 | 1.096 | 25.00 | 16.81 | 0.29435 | — | — | — | — | — |
| `S6_rand_energy_matched` | `rms_matched` | 51 | 0.943 | 1.089 | 25.00 | 15.74 | 0.29558 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 42 | 0.991 | 1.000 | 1.79 | 2.38 | 0.28684 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 43 | 0.991 | 1.000 | 1.79 | 0.36 | 0.28700 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 44 | 0.991 | 1.000 | 1.79 | 2.72 | 0.28661 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 45 | 0.991 | 1.000 | 1.79 | 2.29 | 0.28585 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 46 | 0.991 | 1.000 | 1.79 | -0.05 | 0.28697 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 47 | 0.991 | 1.000 | 1.79 | 1.03 | 0.28886 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 48 | 0.991 | 1.000 | 1.79 | 1.49 | 0.28758 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 49 | 0.991 | 1.000 | 1.79 | 3.23 | 0.28751 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 50 | 0.991 | 1.000 | 1.79 | 0.41 | 0.28617 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `raw` | 51 | 0.991 | 1.000 | 1.79 | 0.43 | 0.28739 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 42 | 1.003 | 1.012 | 1.79 | 2.38 | 0.28705 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 43 | 0.993 | 1.002 | 1.79 | 0.36 | 0.28703 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 44 | 1.005 | 1.014 | 1.79 | 2.72 | 0.28687 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 45 | 1.003 | 1.012 | 1.79 | 2.29 | 0.28604 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 46 | 0.991 | 1.000 | 1.79 | -0.05 | 0.28697 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 47 | 0.996 | 1.005 | 1.79 | 1.03 | 0.28897 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 48 | 0.998 | 1.008 | 1.79 | 1.49 | 0.28772 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 49 | 1.007 | 1.017 | 1.79 | 3.23 | 0.28784 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 50 | 0.993 | 1.002 | 1.79 | 0.41 | 0.28621 | — | — | — | — | — |
| `S6_rand_energy_matched_s3` | `rms_matched` | 51 | 0.993 | 1.002 | 1.79 | 0.43 | 0.28743 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 42 | 0.971 | 1.000 | 5.74 | 2.74 | 0.28883 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 43 | 0.971 | 1.000 | 5.74 | 1.18 | 0.28826 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 44 | 0.971 | 1.000 | 5.74 | 3.87 | 0.28751 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 45 | 0.971 | 1.000 | 5.74 | 8.99 | 0.28659 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 46 | 0.971 | 1.000 | 5.74 | 2.38 | 0.28843 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 47 | 0.971 | 1.000 | 5.74 | 3.55 | 0.28864 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 48 | 0.971 | 1.000 | 5.74 | 6.29 | 0.28829 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 49 | 0.971 | 1.000 | 5.74 | 6.51 | 0.28687 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 50 | 0.971 | 1.000 | 5.74 | 2.48 | 0.28787 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `raw` | 51 | 0.971 | 1.000 | 5.74 | 0.63 | 0.28723 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 42 | 0.984 | 1.014 | 5.74 | 2.74 | 0.28912 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 43 | 0.977 | 1.006 | 5.74 | 1.18 | 0.28839 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 44 | 0.990 | 1.020 | 5.74 | 3.87 | 0.28795 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 45 | 1.018 | 1.048 | 5.74 | 8.99 | 0.28749 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 46 | 0.983 | 1.012 | 5.74 | 2.38 | 0.28874 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 47 | 0.989 | 1.018 | 5.74 | 3.55 | 0.28902 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 48 | 1.003 | 1.033 | 5.74 | 6.29 | 0.28887 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 49 | 1.004 | 1.034 | 5.74 | 6.51 | 0.28747 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 50 | 0.983 | 1.013 | 5.74 | 2.48 | 0.28813 | — | — | — | — | — |
| `S6_rand_energy_matched_s4` | `rms_matched` | 51 | 0.974 | 1.003 | 5.74 | 0.63 | 0.28730 | — | — | — | — | — |
| `S8_eq_gamma0` | `raw` | — | 1.000 | 1.000 | 0.00 | -33.53 | 0.29517 | 51.66/50.08/69.91 | — | — | 52.03 / 68.95 | 51.00 / 51.31 |
| `S8_eq_gamma0` | `rms_matched` | — | 0.865 | 0.865 | 0.00 | -33.53 | 0.29459 | 51.31/50.04/69.56 | — | — | 52.68 / 68.92 | 50.01 / 51.12 |

### S4 secondary-edge pair diagnostics

| Condition | Selector label | Selected SVs (1-idx) | Edge shares | Strong pair | Overlap w/ v0.1 (mean cos² / max angle) | Removed W% | Removed act% (raw) |
|---|---|---|---|---|---:|---:|---:|
| `S4_rm_edge2__raw` | `strong_secondary_edge_pair` | [3, 4] | [0.938, 0.935] | True | 1.000 / 0.0° | 5.74% | 5.01% |
| `S4_rm_edge2__rms_matched` | `strong_secondary_edge_pair` | [3, 4] | [0.938, 0.935] | True | 1.000 / 0.0° | 5.74% | 5.01% |

### S6 random energy-matched controls

| Condition | Spec | Seed | Matched target | Target SVs (1-idx) | Target energy | Actual energy | Prefix col dim | Effective removed dim | Last beta | Removed act% (raw) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `S6_rand_energy_matched__raw__s42` | `S6_rand_energy_matched` | 42 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 34 | 34 | 0.2872 | 23.81% |
| `S6_rand_energy_matched__raw__s43` | `S6_rand_energy_matched` | 43 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 32 | 32 | 0.2243 | 13.34% |
| `S6_rand_energy_matched__raw__s44` | `S6_rand_energy_matched` | 44 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 34 | 34 | 0.2204 | 20.95% |
| `S6_rand_energy_matched__raw__s45` | `S6_rand_energy_matched` | 45 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 33 | 33 | 0.0778 | 18.09% |
| `S6_rand_energy_matched__raw__s46` | `S6_rand_energy_matched` | 46 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 34 | 34 | 0.0393 | 17.70% |
| `S6_rand_energy_matched__raw__s47` | `S6_rand_energy_matched` | 47 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 29 | 29 | 0.3685 | 18.91% |
| `S6_rand_energy_matched__raw__s48` | `S6_rand_energy_matched` | 48 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 32 | 32 | 0.5856 | 20.25% |
| `S6_rand_energy_matched__raw__s49` | `S6_rand_energy_matched` | 49 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 30 | 30 | 0.0126 | 18.00% |
| `S6_rand_energy_matched__raw__s50` | `S6_rand_energy_matched` | 50 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 32 | 32 | 0.2929 | 16.81% |
| `S6_rand_energy_matched__raw__s51` | `S6_rand_energy_matched` | 51 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 31 | 31 | 0.0166 | 15.74% |
| `S6_rand_energy_matched__rms_matched__s42` | `S6_rand_energy_matched` | 42 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 34 | 34 | 0.2872 | 23.81% |
| `S6_rand_energy_matched__rms_matched__s43` | `S6_rand_energy_matched` | 43 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 32 | 32 | 0.2243 | 13.34% |
| `S6_rand_energy_matched__rms_matched__s44` | `S6_rand_energy_matched` | 44 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 34 | 34 | 0.2204 | 20.95% |
| `S6_rand_energy_matched__rms_matched__s45` | `S6_rand_energy_matched` | 45 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 33 | 33 | 0.0778 | 18.09% |
| `S6_rand_energy_matched__rms_matched__s46` | `S6_rand_energy_matched` | 46 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 34 | 34 | 0.0393 | 17.70% |
| `S6_rand_energy_matched__rms_matched__s47` | `S6_rand_energy_matched` | 47 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 29 | 29 | 0.3685 | 18.91% |
| `S6_rand_energy_matched__rms_matched__s48` | `S6_rand_energy_matched` | 48 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 32 | 32 | 0.5856 | 20.25% |
| `S6_rand_energy_matched__rms_matched__s49` | `S6_rand_energy_matched` | 49 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 30 | 30 | 0.0126 | 18.00% |
| `S6_rand_energy_matched__rms_matched__s50` | `S6_rand_energy_matched` | 50 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 32 | 32 | 0.2929 | 16.81% |
| `S6_rand_energy_matched__rms_matched__s51` | `S6_rand_energy_matched` | 51 | S1_SV1_SV2 | None | 6.2236 | 6.2236 | 31 | 31 | 0.0166 | 15.74% |
| `S6_rand_energy_matched_s3__raw__s42` | `S6_rand_energy_matched_s3` | 42 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.3534 | 2.38% |
| `S6_rand_energy_matched_s3__raw__s43` | `S6_rand_energy_matched_s3` | 43 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.2905 | 0.36% |
| `S6_rand_energy_matched_s3__raw__s44` | `S6_rand_energy_matched_s3` | 44 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 2 | 2 | 0.6191 | 2.72% |
| `S6_rand_energy_matched_s3__raw__s45` | `S6_rand_energy_matched_s3` | 45 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.2687 | 2.29% |
| `S6_rand_energy_matched_s3__raw__s46` | `S6_rand_energy_matched_s3` | 46 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.0994 | -0.05% |
| `S6_rand_energy_matched_s3__raw__s47` | `S6_rand_energy_matched_s3` | 47 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 2 | 2 | 0.4803 | 1.03% |
| `S6_rand_energy_matched_s3__raw__s48` | `S6_rand_energy_matched_s3` | 48 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.3415 | 1.49% |
| `S6_rand_energy_matched_s3__raw__s49` | `S6_rand_energy_matched_s3` | 49 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.2084 | 3.23% |
| `S6_rand_energy_matched_s3__raw__s50` | `S6_rand_energy_matched_s3` | 50 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.4814 | 0.41% |
| `S6_rand_energy_matched_s3__raw__s51` | `S6_rand_energy_matched_s3` | 51 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.1040 | 0.43% |
| `S6_rand_energy_matched_s3__rms_matched__s42` | `S6_rand_energy_matched_s3` | 42 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.3534 | 2.38% |
| `S6_rand_energy_matched_s3__rms_matched__s43` | `S6_rand_energy_matched_s3` | 43 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.2905 | 0.36% |
| `S6_rand_energy_matched_s3__rms_matched__s44` | `S6_rand_energy_matched_s3` | 44 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 2 | 2 | 0.6191 | 2.72% |
| `S6_rand_energy_matched_s3__rms_matched__s45` | `S6_rand_energy_matched_s3` | 45 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.2687 | 2.29% |
| `S6_rand_energy_matched_s3__rms_matched__s46` | `S6_rand_energy_matched_s3` | 46 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.0994 | -0.05% |
| `S6_rand_energy_matched_s3__rms_matched__s47` | `S6_rand_energy_matched_s3` | 47 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 2 | 2 | 0.4803 | 1.03% |
| `S6_rand_energy_matched_s3__rms_matched__s48` | `S6_rand_energy_matched_s3` | 48 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.3415 | 1.49% |
| `S6_rand_energy_matched_s3__rms_matched__s49` | `S6_rand_energy_matched_s3` | 49 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.2084 | 3.23% |
| `S6_rand_energy_matched_s3__rms_matched__s50` | `S6_rand_energy_matched_s3` | 50 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.4814 | 0.41% |
| `S6_rand_energy_matched_s3__rms_matched__s51` | `S6_rand_energy_matched_s3` | 51 | S3_rm_slow | [5] | 0.4453 | 0.4453 | 3 | 3 | 0.1040 | 0.43% |
| `S6_rand_energy_matched_s4__raw__s42` | `S6_rand_energy_matched_s4` | 42 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.5474 | 2.74% |
| `S6_rand_energy_matched_s4__raw__s43` | `S6_rand_energy_matched_s4` | 43 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.4906 | 1.18% |
| `S6_rand_energy_matched_s4__raw__s44` | `S6_rand_energy_matched_s4` | 44 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.0950 | 3.87% |
| `S6_rand_energy_matched_s4__raw__s45` | `S6_rand_energy_matched_s4` | 45 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.1987 | 8.99% |
| `S6_rand_energy_matched_s4__raw__s46` | `S6_rand_energy_matched_s4` | 46 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.1903 | 2.38% |
| `S6_rand_energy_matched_s4__raw__s47` | `S6_rand_energy_matched_s4` | 47 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 6 | 6 | 0.7483 | 3.55% |
| `S6_rand_energy_matched_s4__raw__s48` | `S6_rand_energy_matched_s4` | 48 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.7194 | 6.29% |
| `S6_rand_energy_matched_s4__raw__s49` | `S6_rand_energy_matched_s4` | 49 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.0298 | 6.51% |
| `S6_rand_energy_matched_s4__raw__s50` | `S6_rand_energy_matched_s4` | 50 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 9 | 9 | 0.0772 | 2.48% |
| `S6_rand_energy_matched_s4__raw__s51` | `S6_rand_energy_matched_s4` | 51 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.2327 | 0.63% |
| `S6_rand_energy_matched_s4__rms_matched__s42` | `S6_rand_energy_matched_s4` | 42 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.5474 | 2.74% |
| `S6_rand_energy_matched_s4__rms_matched__s43` | `S6_rand_energy_matched_s4` | 43 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.4906 | 1.18% |
| `S6_rand_energy_matched_s4__rms_matched__s44` | `S6_rand_energy_matched_s4` | 44 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.0950 | 3.87% |
| `S6_rand_energy_matched_s4__rms_matched__s45` | `S6_rand_energy_matched_s4` | 45 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.1987 | 8.99% |
| `S6_rand_energy_matched_s4__rms_matched__s46` | `S6_rand_energy_matched_s4` | 46 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.1903 | 2.38% |
| `S6_rand_energy_matched_s4__rms_matched__s47` | `S6_rand_energy_matched_s4` | 47 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 6 | 6 | 0.7483 | 3.55% |
| `S6_rand_energy_matched_s4__rms_matched__s48` | `S6_rand_energy_matched_s4` | 48 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.7194 | 6.29% |
| `S6_rand_energy_matched_s4__rms_matched__s49` | `S6_rand_energy_matched_s4` | 49 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.0298 | 6.51% |
| `S6_rand_energy_matched_s4__rms_matched__s50` | `S6_rand_energy_matched_s4` | 50 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 9 | 9 | 0.0772 | 2.48% |
| `S6_rand_energy_matched_s4__rms_matched__s51` | `S6_rand_energy_matched_s4` | 51 | S4_rm_edge2 | [3, 4] | 1.4281 | 1.4281 | 8 | 8 | 0.2327 | 0.63% |

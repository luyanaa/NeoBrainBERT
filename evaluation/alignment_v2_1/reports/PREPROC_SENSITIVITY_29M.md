# 29M Preprocessing Sensitivity & $\Delta_{\mathrm{pretrain}}(P)$ Report (EEGMMIDB `legacy_21_dev`, 940 Shared Trials)

## 1. $\Delta_{\mathrm{pretrain}}(P)$ Across 7 Protocols (`C5`, `Final`, `EMA` vs 3-Seed `Random`, Inner-CV `C`)

| Protocol | Readout | `C5` | `Final` | `EMA` | `Rnd(3)` | `Δ_C5` (pp) | `Δ_Final` (pp, p / Holm) | `Δ_EMA` (pp) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `P2_native` | `valid_mean_mid` | 55.36% | 54.09% | 53.65% | 50.00% | +5.36 | +4.09 (p=0.0096 / H=0.0289) | +3.65 |
| `P2_native` | `valid_mean_last` | 54.09% | 59.37% | 56.85% | 49.35% | +4.73 | +10.02 (p=0.0001 / H=0.0004) | +7.50 |
| `P2_native` | `lateralized_mid` | 65.30% | 58.88% | 59.50% | 60.76% | +4.54 | -1.88 (p=0.4541 / H=0.9082) | -1.26 |
| `P0_fft640_poly` | `valid_mean_mid` | 56.99% | 62.22% | 62.94% | 51.60% | +5.39 | +10.62 (p=0.0000 / H=0.0001) | +11.34 |
| `P0_fft640_poly` | `valid_mean_last` | 57.12% | 60.28% | 56.95% | 51.59% | +5.53 | +8.69 (p=0.0009 / H=0.0026) | +5.36 |
| `P0_fft640_poly` | `lateralized_mid` | 69.25% | 66.35% | 66.07% | 58.26% | +10.99 | +8.08 (p=0.0059 / H=0.0117) | +7.81 |
| `P1_align_v2_epoch_sos` | `valid_mean_mid` | 50.63% | 49.12% | 49.07% | 49.38% | +1.25 | -0.26 (p=0.8934 / H=1.0000) | -0.31 |
| `P1_align_v2_epoch_sos` | `valid_mean_last` | 50.41% | 50.65% | 53.29% | 48.86% | +1.55 | +1.79 (p=0.4171 / H=1.0000) | +4.43 |
| `P1_align_v2_epoch_sos` | `lateralized_mid` | 59.67% | 53.14% | 54.76% | 55.35% | +4.32 | -2.21 (p=0.3113 / H=1.0000) | -0.59 |
| `P3_clean_4_40` | `valid_mean_mid` | 50.63% | 52.19% | 51.89% | 50.79% | -0.16 | +1.40 (p=0.4068 / H=1.0000) | +1.10 |
| `P3_clean_4_40` | `valid_mean_last` | 53.71% | 52.27% | 51.69% | 50.87% | +2.84 | +1.41 (p=0.3859 / H=1.0000) | +0.83 |
| `P3_clean_4_40` | `lateralized_mid` | 54.11% | 52.53% | 52.04% | 54.04% | +0.08 | -1.51 (p=0.4854 / H=1.0000) | -2.00 |
| `P4_mi_8_30` | `valid_mean_mid` | 53.54% | 52.60% | 53.25% | 50.43% | +3.10 | +2.16 (p=0.3057 / H=0.6114) | +2.82 |
| `P4_mi_8_30` | `valid_mean_last` | 54.55% | 49.13% | 49.57% | 51.02% | +3.53 | -1.89 (p=0.3573 / H=0.6114) | -1.45 |
| `P4_mi_8_30` | `lateralized_mid` | 56.45% | 56.41% | 55.40% | 60.15% | -3.70 | -3.74 (p=0.1228 / H=0.4913) | -4.75 |
| `P5_slow_05_4` | `valid_mean_mid` | 58.71% | 54.53% | 54.92% | 49.52% | +9.19 | +5.01 (p=0.0041 / H=0.0123) | +5.40 |
| `P5_slow_05_4` | `valid_mean_last` | 61.08% | 60.81% | 63.83% | 49.99% | +11.09 | +10.82 (p=0.0000 / H=0.0000) | +13.84 |
| `P5_slow_05_4` | `lateralized_mid` | 67.45% | 61.71% | 63.57% | 65.52% | +1.93 | -3.81 (p=0.1294 / H=0.2588) | -1.95 |
| `P0_legacy_fft641` | `valid_mean_mid` | 55.66% | 53.55% | 54.41% | 50.11% | +5.55 | +3.44 (p=0.0857 / H=0.3428) | +4.31 |
| `P0_legacy_fft641` | `valid_mean_last` | 56.75% | 53.60% | 53.66% | 50.84% | +5.91 | +2.76 (p=0.1406 / H=0.4217) | +2.82 |
| `P0_legacy_fft641` | `lateralized_mid` | 58.99% | 59.12% | 58.62% | 56.50% | +2.49 | +2.62 (p=0.3305 / H=0.6611) | +2.12 |

## 2. Unified Layer-Wise Representation Drift (`P0 vs P1`, `P2 vs P1`, `P2 vs P3`) Across All 6 Models

_Note: `P2_native__vs__P3_clean_4_40` compares the overlapping trailing `384` tokens (`[1.0s, 4.0s)`) for `Tok CKA`/`Tok Cos` because `P3_clean_4_40` drops the initial `1.0s` (`128` tokens)._

| Pair | Model | Pool CKA `stem` | Pool CKA `mid` | Pool CKA `last` | Tok CKA `stem` | Tok CKA `b5` | Tok CKA `last` | Tok Cos `last` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `P0_legacy_fft641__vs__P1_align_v2_epoch_sos` | `random_42` | 0.948 | 0.948 | 0.949 | 0.976 | 0.976 | 0.976 | 0.934 |
| `P0_legacy_fft641__vs__P1_align_v2_epoch_sos` | `random_43` | 0.945 | 0.946 | 0.946 | 0.976 | 0.976 | 0.976 | 0.930 |
| `P0_legacy_fft641__vs__P1_align_v2_epoch_sos` | `random_44` | 0.949 | 0.949 | 0.949 | 0.975 | 0.974 | 0.974 | 0.933 |
| `P0_legacy_fft641__vs__P1_align_v2_epoch_sos` | `c5` | 0.952 | 0.357 | 0.281 | 0.833 | 0.631 | 0.848 | 0.200 |
| `P0_legacy_fft641__vs__P1_align_v2_epoch_sos` | `final_student` | 0.946 | 0.384 | 0.387 | 0.825 | 0.611 | 0.732 | 0.330 |
| `P0_legacy_fft641__vs__P1_align_v2_epoch_sos` | `final_ema` | 0.946 | 0.396 | 0.389 | 0.825 | 0.615 | 0.734 | 0.333 |
| `P2_native__vs__P1_align_v2_epoch_sos` | `random_42` | 0.837 | 0.837 | 0.837 | 0.949 | 0.949 | 0.948 | 0.949 |
| `P2_native__vs__P1_align_v2_epoch_sos` | `random_43` | 0.856 | 0.856 | 0.856 | 0.951 | 0.951 | 0.950 | 0.946 |
| `P2_native__vs__P1_align_v2_epoch_sos` | `random_44` | 0.849 | 0.848 | 0.848 | 0.951 | 0.951 | 0.951 | 0.949 |
| `P2_native__vs__P1_align_v2_epoch_sos` | `c5` | 0.864 | 0.228 | 0.273 | 0.814 | 0.494 | 0.799 | 0.384 |
| `P2_native__vs__P1_align_v2_epoch_sos` | `final_student` | 0.846 | 0.194 | 0.263 | 0.808 | 0.478 | 0.728 | 0.523 |
| `P2_native__vs__P1_align_v2_epoch_sos` | `final_ema` | 0.846 | 0.198 | 0.268 | 0.808 | 0.481 | 0.727 | 0.529 |
| `P2_native__vs__P3_clean_4_40` | `random_42` | 0.741 | 0.742 | 0.743 | 0.922 | 0.922 | 0.921 | 0.824 |
| `P2_native__vs__P3_clean_4_40` | `random_43` | 0.765 | 0.767 | 0.767 | 0.928 | 0.928 | 0.928 | 0.817 |
| `P2_native__vs__P3_clean_4_40` | `random_44` | 0.760 | 0.760 | 0.761 | 0.928 | 0.928 | 0.928 | 0.829 |
| `P2_native__vs__P3_clean_4_40` | `c5` | 0.775 | 0.419 | 0.596 | 0.576 | 0.581 | 0.835 | 0.498 |
| `P2_native__vs__P3_clean_4_40` | `final_student` | 0.755 | 0.244 | 0.383 | 0.558 | 0.376 | 0.627 | 0.546 |
| `P2_native__vs__P3_clean_4_40` | `final_ema` | 0.755 | 0.256 | 0.390 | 0.558 | 0.386 | 0.637 | 0.549 |

## 3. Held-Out Orthogonal Procrustes Alignment (`C5` `V1_coords` vs `V2_coords`)

`{'valid_mean_mid': {'cos_before': 0.8125560008286403, 'cos_after_procrustes': 0.8896338190476907, 'rel_l2_before': 0.6218684479337039, 'rel_l2_after_procrustes': 0.4777875495864419}, 'valid_mean_last': {'cos_before': 0.47087059063046927, 'cos_after_procrustes': 0.6285841589849475, 'rel_l2_before': 1.0431331924895466, 'rel_l2_after_procrustes': 0.8741036618224465}}`

> **解释边界（区分几何相似度、正交性与下游任务性能）**：上述三类指标必须分开报告，不得合并为“坐标不敏感”：
> - **线性几何相似度（Linear CKA）**：高（`0.957`），表征间成对内积结构大体保留。
> - **正交对齐残差（Held-out Orthogonal Procrustes）**：存在明显非正交形变（`vm_mid`: `cos 0.813 → 0.890`, `rel_L2 0.622 → 0.478`；`vm_last`: `cos 0.471 → 0.629`, `rel_L2 1.043 → 0.874`），修正此前仅凭高 CKA 推断近似正交旋转的说法。
> - **下游分类稳定性（BA）**：`swap_coords_only` 仅引起小幅变化（`vm_last`: `56.75% → 56.01%`, **`−0.74 pp`**）。

## 4. Controlled 64→19ch Montage Robustness Under `P2 Native` (42 Balanced Trials, Both CAR Orders)

| Model | `CAR64→drop19` Last Pool Cos / CKA | `CAR64→drop19` Last Ch Cos | `drop19→CAR19` Last Pool Cos / CKA | `drop19→CAR19` Last Ch Cos |
|---|---|---|---|---|
| `c5` | 0.539 / 0.729 | 0.231 | 0.536 / 0.728 | 0.229 |
| `final_student` | 0.658 / 0.696 | 0.378 | 0.664 / 0.701 | 0.381 |
| `final_ema` | 0.665 / 0.698 | 0.378 | 0.669 / 0.700 | 0.380 |
| `random_42` | 0.999 / 0.987 | 1.000 | 0.999 / 0.973 | 0.989 |
| `random_43` | 0.999 / 0.988 | 1.000 | 0.999 / 0.972 | 0.988 |
| `random_44` | 0.999 / 0.987 | 1.000 | 0.999 / 0.972 | 0.989 |

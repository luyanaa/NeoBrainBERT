# Stage 3 Numerical Consistency Audit & 2×2 Crossover (`protocol_v1` vs `alignment_v2`)

- **Created**: `2026-12-30T07:54:22Z` | CPU align `175.52s` | MPS crossover `1381.56s`
- **C5 Weights SHA-256**: V1=`68201c3eefa50b68fae7d5c38867342dba5d1a9f6426b8a0439fc086d457e832` | Match=`1` | Config diff=`{}`
- **Trial Alignment**: `940/940` exact matches | Unmatched V2=`[{'v2_index': 344, 'subject': 'S034', 'run': 8, 'native_start_sample': 19040, 'label': 1, 'v2_end_sample_exclusive': 19680, 'v1_inclusive_tmax_end_exclusive': 19681, 'recording_len_samples': 19680}, {'v2_index': 359, 'subject': 'S034', 'run': 12, 'native_start_sample': 19040, 'label': 1, 'v2_end_sample_exclusive': 19680, 'v1_inclusive_tmax_end_exclusive': 19681, 'recording_len_samples': 19680}]`
- **Channel Order Exact Match**: `1` (64 ch) | Taps V1=`{'mid': 5, 'last': 12}` vs V2=`{'mid': 5, 'last': 12}` | `states[12]==norm(states[11])`: `1`
- **CPU FP32 `v1in_v1ep` vs `v1in_v2ep`**: `trunk_max_abs=0.000e+00`, `vm_pool_max_abs=0.000e+00`
- **Feature Cache**: No disk feature cache exists in alignment_v2; scripts/run_alignment_v2_29m.py calls in-memory _precompute_windows per (dataset, confound_filter) scope.

## 1. Coordinates & Patch Boundary Audit

- **Mean XYZ shift (V2−V1, m)**: `[0.0, -0.001403, 0.027335]` | `max_abs=0.057534` m | `mean_euclid=0.029135` m
- **Head radius (m)**: V1=`0.090000` vs V2=`0.088999` | **Pairwise vec diff**: `rms=0.022223`, `max=0.058721` m
- **Time axis `coords[...,3]` `max_abs`**: `0.000e+00`
- **Patch boundary diff**: earlier `t=0..6` `rel_L2=0.4122` (`cos=0.9187`) vs last `t=7` `rel_L2=0.7341` (`cos=0.7148`)

## 2. QC `channel_window_valid` Mask Audit (940 × 64 = 60,160 trial-channels)

- **Invalid `(trial, ch)` (`allow_sparse=True`)**: **1284 / 60160** (2.13%), affecting **238 / 940** trials (`window_fail=0`, `fallback=0`).
- **Valid tokens/trial (/512)**: `min=312`, `p10=472.0`, `median=512.0`, `mean=501.1`, `max=512`.
- **`allow_sparse=False` vs `True`**: `{'n_invalid_true': 1284, 'n_invalid_false': 1284, 'window_fail_true': 0, 'window_fail_false': 0}`
- **Cause counts**: `{'ONLY_max_gt_500': 1002, 'ONLY_raw_const_gt_0.20': 281, 'post_car_max_gt_500': 261, 'post_car_only_max_gt_500': 4, 'pre_ref_max_gt_500': 999, 'pre_ref_only_max_gt_500': 742, 'raw_const_gt_0.20': 282}`
- **Raw `const_frac` max/trial (p50/p95/max)**: `[0.0548, 0.2394, 0.482]`

| Motor Ch | Drops | Drop Rate | `raw_const` | `max>500` |
|---|---:|---:|---:|---:|
| `C3` | 0 | 0.00% | 0 | 0 |
| `C4` | 35 | 3.72% | 1 | 34 |
| `Cz` | 0 | 0.00% | 0 | 0 |
| `FC3` | 4 | 0.43% | 0 | 4 |
| `FC4` | 5 | 0.53% | 0 | 5 |
| `CP3` | 0 | 0.00% | 0 | 0 |
| `CP4` | 3 | 0.32% | 3 | 0 |

**Top-10 dropped channels**: `Fp1`=129 (13.7%), `Fp2`=108 (11.5%), `AF7`=105 (11.2%), `Fpz`=105 (11.2%), `AF8`=101 (10.7%), `AF4`=72 (7.7%), `AF3`=59 (6.3%), `F6`=49 (5.2%), `T10`=42 (4.5%), `AFz`=38 (4.0%)

## 3. Real-Weight 29M C5 Montage Conditions A/B/C/D (4 Trials, 64→19ch, CPU FP32)

`{'n_trials': 4, 'n_kept_channels': 19, 'A_drop_channels': {'pooled_emb_cos_vs_full64': 0.5859224796295166}, 'B_zero_channels': {'pooled_emb_cos_vs_full64': 0.5295351147651672}, 'C_pad_zero_invalid': {'pooled_emb_cos_vs_full64': 0.5859224796295166, 'max_abs_vs_drop_common': 7.687509059906006e-05, 'max_abs_vs_drop_pooled': 1.430511474609375e-06}, 'D_pad_noise_invalid': {'pooled_emb_cos_vs_full64': 0.5859224796295166, 'max_abs_vs_drop_common': 7.687509059906006e-05, 'max_abs_vs_drop_pooled': 1.430511474609375e-06}}`

## 4. 2×2 Crossover & Single-Factor Input Swaps (940 Shared Trials, Parity-Verified MPS FP32)

| Cell | `vm_mid` (A) | `vm_last` (A) | `lat_mid` (A) | `lat_last` (A) | `vm_last` (B, C=1) | `vm_last` (C, p0_1) |
|---|---:|---:|---:|---:|---:|---:|
| `v1in_v1ep` | 55.66% | 56.75% | 59.11% | 55.81% | 54.39% | 57.59% |
| `v1in_v2ep` | 55.66% | 56.75% | 58.48% | 55.81% | 54.39% | 57.59% |
| `v2in_v1ep` | 50.72% | 50.41% | 60.35% | 52.93% | 50.34% | 54.01% |
| `v2in_v2ep` | 50.72% | 50.41% | 59.81% | 53.03% | 50.34% | 54.01% |
| `swap_patches_only` | 50.55% | 50.35% | 59.57% | 48.11% | 47.81% | 51.85% |
| `swap_coords_only` | 56.28% | 56.01% | 57.35% | 56.57% | 53.18% | 53.82% |
| `swap_valid_only` | 55.76% | 55.27% | 60.35% | 54.15% | 54.94% | 55.30% |
| `v2_all_valid` | 49.44% | 52.32% | 58.82% | 51.98% | 48.75% | 51.61% |

- **Frozen `protocol_v1` features vs `(v1in_v1ep)`**: `{'valid_mean_mid': {'max_abs': 0.0, 'relative_l2': 0.0, 'cosine_global': 1.0}, 'valid_mean_last': {'max_abs': 0.0, 'relative_l2': 0.0, 'cosine_global': 1.0}, 'lateralized_mid': {'max_abs': 0.0, 'relative_l2': 0.0, 'cosine_global': 1.0}, 'lateralized_last': {'max_abs': 0.0, 'relative_l2': 0.0, 'cosine_global': 0.9999999403953552}}`
- **Row bridge `940 → 942` (Proto A)**: `{'valid_mean_mid': 52.53, 'valid_mean_last': 49.51, 'lateralized_mid': 59.91, 'lateralized_last': 53.72}`

## 5. Conditional Signal-Preprocessing Sub-Ablation

| Variant | `vm_mid` (A) | `vm_last` (A) | `lat_mid` (A) | `vm_last` (B) | `vm_last` (C) |
|---|---:|---:|---:|---:|---:|
| `prep_a_len640` | 58.67% | 59.03% | 66.92% | 57.89% | 61.34% |
| `prep_b_sos_poly_allvalid` | 50.32% | 50.35% | 59.23% | 47.82% | 50.76% |
| `prep_c_fft_poly` | 58.77% | 60.13% | 68.99% | 58.94% | 62.23% |
| `prep_d_v2_noclip_allcar` | 49.84% | 49.44% | 59.48% | 47.60% | 51.74% |
| `prep_e_v1_no_car` | 50.72% | 52.14% | 58.81% | 49.86% | 51.43% |

## 6. 11-Breakpoint Traces (CPU FP32 42-Trial Subset + Full-940 Pooled & Logits)

### `enc_pool_equivalence_v1in_v1ep_vs_v2ep`

| Breakpoint | `max_abs` | `rel_L2` | `cos_global` | `cos_mean` | `CKA` / `r²` | `subj_var_A` | `subj_var_B` | `ratio` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_raw_epoch` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| `2_normalized_epoch_42` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 3.282e-01 | 3.282e-01 | 1.0000 |
| `2_normalized_epoch_940` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 2.311e-02 | 2.311e-02 | 1.0000 |
| `3_channel_xyz_64x3` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| `3_coords_full_42` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | — | — | — | — |
| `4_patch_valid_mask_42` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | — | — | — | — |
| `4_patch_valid_mask_940` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | — | — | — | — |
| `5_stem_output` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 7.650e-03 | 7.650e-03 | 1.0000 |
| `6_block_0` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 5.034e-03 | 5.034e-03 | 1.0000 |
| `7_block_5` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 5.158e-02 | 5.158e-02 | 1.0000 |
| `8_block_11` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.704e+00 | 1.704e+00 | 1.0000 |
| `9_final_norm` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 7.609e-01 | 7.609e-01 | 1.0000 |
| `10_valid_mean_mid_42` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.409e-02 | 1.409e-02 | 1.0000 |
| `10_valid_mean_last_42` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 8.758e-02 | 8.758e-02 | 1.0000 |
| `10_valid_mean_mid_940` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 5.863e-03 | 5.863e-03 | 1.0000 |
| `10_valid_mean_last_940` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 2.447e-02 | 2.447e-02 | 1.0000 |
| `11_logits_proto_b_mid` | 0.000e+00 | 0.0000 | 1.0000 | — | 1.0000 | — | — | — |
| `11_logits_proto_b_last` | 0.000e+00 | 0.0000 | 1.0000 | — | 1.0000 | — | — | — |
| `11_logits_proto_a_mid` | 0.000e+00 | 0.0000 | 1.0000 | — | 1.0000 | — | — | — |
| `11_logits_proto_a_last` | 0.000e+00 | 0.0000 | 1.0000 | — | 1.0000 | — | — | — |

### `end_to_end_v1_vs_v2`

| Breakpoint | `max_abs` | `rel_L2` | `cos_global` | `cos_mean` | `CKA` / `r²` | `subj_var_A` | `subj_var_B` | `ratio` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_raw_epoch` | 0.000e+00 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 2.567e+03 | 2.567e+03 | 1.0000 |
| `2_normalized_epoch_42` | 8.504e+00 | 0.4712 | 0.8923 | 0.8909 | 0.9630 | 3.282e-01 | 3.492e-01 | 1.0639 |
| `2_normalized_epoch_940` | 1.466e+01 | 0.4692 | 0.8928 | 0.8900 | 0.8683 | 2.311e-02 | 2.403e-02 | 1.0396 |
| `3_channel_xyz_64x3` | 5.753e-02 | 0.3471 | 0.9387 | 0.9476 | 0.9870 | — | — | — |
| `3_coords_full_42` | 5.753e-02 | 0.0275 | 0.9996 | 0.9996 | — | — | — | — |
| `4_patch_valid_mask_42` | 1.000e+00 | 0.1189 | 0.9929 | 0.9926 | — | — | — | — |
| `4_patch_valid_mask_940` | 1.000e+00 | 0.1461 | 0.9893 | 0.9888 | — | — | — | — |
| `5_stem_output` | 2.830e+00 | 0.1201 | 0.9928 | 0.9928 | 0.8335 | 7.650e-03 | 8.016e-03 | 1.0478 |
| `6_block_0` | 1.899e+00 | 0.3386 | 0.9427 | 0.9448 | 0.7935 | 5.034e-03 | 5.789e-03 | 1.1500 |
| `7_block_5` | 3.122e+00 | 0.9199 | 0.5918 | 0.5921 | 0.6307 | 5.158e-02 | 6.456e-02 | 1.2516 |
| `8_block_11` | 1.672e+01 | 1.2733 | 0.1950 | 0.1951 | 0.8432 | 1.704e+00 | 1.712e+00 | 1.0046 |
| `9_final_norm` | 1.116e+01 | 1.2642 | 0.2004 | 0.2004 | 0.8477 | 7.609e-01 | 7.529e-01 | 0.9895 |
| `10_valid_mean_mid_42` | 1.205e+00 | 0.7859 | 0.7268 | 0.7293 | 0.5239 | 1.409e-02 | 2.026e-02 | 1.4376 |
| `10_valid_mean_last_42` | 3.857e+00 | 0.8805 | 0.6136 | 0.6170 | 0.5447 | 8.758e-02 | 9.855e-02 | 1.1253 |
| `10_valid_mean_mid_940` | 1.360e+00 | 0.7585 | 0.7333 | 0.7368 | 0.3566 | 5.863e-03 | 6.007e-03 | 1.0247 |
| `10_valid_mean_last_940` | 5.480e+00 | 0.8548 | 0.6254 | 0.6271 | 0.2807 | 2.447e-02 | 2.114e-02 | 0.8639 |
| `11_logits_proto_b_mid` | 1.134e+01 | 1.1789 | 0.1988 | — | 0.0363 | — | — | — |
| `11_logits_proto_b_last` | 2.513e+01 | 1.3973 | 0.0288 | — | 0.0009 | — | — | — |
| `11_logits_proto_a_mid` | 1.595e+01 | 1.4904 | 0.1068 | — | 0.0085 | — | — | — |
| `11_logits_proto_a_last` | 1.615e+01 | 1.3236 | 0.0510 | — | 0.0026 | — | — | — |

## 7. Single-Factor Propagation (`rel_L2 / cos / CKA` vs `v1in_v1ep`)

| Factor | `stem_output` | `block_0` | `block_5` | `block_11` | `final_norm` | `vm_mid_940` | `vm_last_940` |
|---|---|---|---|---|---|---|---|
| `swap_patches_only` | 0.109 / 0.994 / 0.845 | 0.303 / 0.954 / 0.863 | 0.678 / 0.778 / 0.626 | 1.062 / 0.438 / 0.842 | 1.056 / 0.442 / 0.844 | 0.521 / 0.866 / 0.453 | 0.617 / 0.813 / 0.378 |
| `swap_coords_only` | 0.000 / 1.000 / 1.000 | 0.000 / 1.000 / 1.000 | 0.680 / 0.767 / 0.936 | 1.204 / 0.286 / 0.955 | 1.192 / 0.289 / 0.957 | 0.545 / 0.859 / 0.808 | 0.720 / 0.728 / 0.669 |
| `swap_valid_only` | 0.051 / 0.999 / 0.973 | 0.155 / 0.988 / 0.892 | 0.248 / 0.969 / 0.931 | 0.351 / 0.938 / 0.988 | 0.350 / 0.939 / 0.987 | 0.235 / 0.973 / 0.902 | 0.288 / 0.959 / 0.895 |

## 8. MPS vs CPU FP32 Parity Gate (8-Trial Subset)

### `mps_dense_v2in_vs_cpu_fp32`

| Breakpoint | `max_abs` | `rel_L2` | `cos_global` |
|---|---:|---:|---:|
| `stem_output` | 2.384e-06 | 1.273e-07 | 1.000000 |
| `block_0` | 3.338e-06 | 5.634e-07 | 1.000000 |
| `block_5` | 3.099e-06 | 6.927e-07 | 1.000000 |
| `block_11` | 8.881e-05 | 2.542e-06 | 1.000000 |
| `final_norm` | 6.455e-05 | 2.564e-06 | 1.000000 |
| `valid_mean_mid` | 3.576e-07 | 2.227e-07 | 1.000000 |
| `valid_mean_last` | 2.861e-06 | 4.069e-07 | 1.000000 |

### `mps_dense_v1in_vs_cpu_fp32`

| Breakpoint | `max_abs` | `rel_L2` | `cos_global` |
|---|---:|---:|---:|
| `stem_output` | 2.861e-06 | 1.274e-07 | 1.000000 |
| `block_0` | 3.815e-06 | 5.592e-07 | 1.000000 |
| `block_5` | 3.099e-06 | 7.217e-07 | 1.000000 |
| `block_11` | 1.273e-04 | 2.768e-06 | 1.000000 |
| `final_norm` | 8.154e-05 | 2.794e-06 | 1.000000 |
| `valid_mean_mid` | 3.651e-07 | 2.784e-07 | 1.000000 |
| `valid_mean_last` | 1.669e-06 | 5.081e-07 | 1.000000 |

### `mps_sparse_v2in_vs_cpu_fp32`

| Breakpoint | `max_abs` | `rel_L2` | `cos_global` |
|---|---:|---:|---:|
| `stem_output` | 2.384e-06 | 1.273e-07 | 1.000000 |
| `block_0` | 3.338e-06 | 5.634e-07 | 1.000000 |
| `block_5` | 3.099e-06 | 6.927e-07 | 1.000000 |
| `block_11` | 8.881e-05 | 2.542e-06 | 1.000000 |
| `final_norm` | 6.455e-05 | 2.564e-06 | 1.000000 |
| `valid_mean_mid` | 3.576e-07 | 2.227e-07 | 1.000000 |
| `valid_mean_last` | 2.861e-06 | 4.069e-07 | 1.000000 |


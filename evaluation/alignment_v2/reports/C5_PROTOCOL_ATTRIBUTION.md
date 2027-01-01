# C5 Old-vs-New Protocol Attribution (`protocol_v1` vs `alignment_v2`)

- **Row count diff**: `protocol_v1 = 940` vs `alignment_v2 = 942` (per-run diffs: `[{'subject': 'S034', 'run': 8, 'n_v1': 14, 'n_v2': 15, 'delta': 1}, {'subject': 'S034', 'run': 12, 'n_v1': 14, 'n_v2': 15, 'delta': 1}]`).
- **Hemisphere rule diff**: `{'hemi_xcoord_counts': [27, 27, 10], 'hemi_name_counts': [27, 27, 10], 'hemi_partition_identical': True}`.
- **Device / Scope**: CPU-only (`torch.set_num_threads(2)`), strictly read-only on `evaluation/protocol_v1/` and `checkpoints/`.

## C5 Subject-Macro BA Waterfall (%)

| Readout / Tap | `p0_1` Reported | S0 Repro (C=1, 3-seed) | S1 Inner-CV C (same split) | S2a New Split (`val=0`, CV-C) | S2b New Split (`val=0.15`, CV-C) | S2c New Split (`val=0.15`, C=1) | S3 v2 Feats (name hemi) | S3 v2 Feats (x-coord hemi) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `valid_mean_mid` | 55.24 | 55.21 | 56.33 | 56.08 | 55.66 | 53.88 | 52.43 | — |
| `valid_mean_last` | 56.40 | 56.40 | 55.20 | 55.05 | 56.75 | 54.39 | 49.51 | — |
| `lateralized_mid` | 62.97 | 62.97 | 61.95 | 60.17 | 59.11 | 60.33 | 60.24 | 60.24 |
| `lateralized_last` | 54.59 | 54.56 | 54.88 | 55.10 | 55.81 | 53.06 | 53.72 | 53.72 |

## Matched 3-Seed Random-Init Waterfall (`protocol_v1` Features, %)

| Readout / Tap | `p0_1` Reported | S0 Repro | S1 Inner-CV C | S2a New Split (`val=0`) | S2b New Split (`val=0.15`) | S2c (`val=0.15`, C=1) |
|---|---:|---:|---:|---:|---:|---:|
| `valid_mean_mid` | 50.19 | 50.20 | 47.76 | 51.21 | 51.14 | 50.40 |
| `valid_mean_last` | 50.29 | 50.28 | 48.34 | 50.66 | 51.35 | 50.32 |
| `lateralized_mid` | 57.28 | 57.26 | 56.76 | 56.68 | 56.59 | 54.95 |
| `lateralized_last` | 57.18 | 57.20 | 56.83 | 56.69 | 55.84 | 55.17 |

## Stage-by-Stage ΔBA Decomposition for C5 (pp)

- `valid_mean_mid`: reg_CV=+1.12 pp, fold_assign=-0.25 pp, val_frac_0.15=-0.42 pp, preproc_942_hemi=-3.23 pp
- `valid_mean_last`: reg_CV=-1.20 pp, fold_assign=-0.15 pp, val_frac_0.15=+1.70 pp, preproc_942_hemi=-7.23 pp
- `lateralized_mid`: reg_CV=-1.02 pp, fold_assign=-1.78 pp, val_frac_0.15=-1.06 pp, preproc_942_hemi=+1.13 pp
- `lateralized_last`: reg_CV=+0.32 pp, fold_assign=+0.22 pp, val_frac_0.15=+0.70 pp, preproc_942_hemi=-2.09 pp

## Root-Cause Verification (`preprocess_and_qc` vs Legacy `preprocess_record`)

Verified directly against `neobert/eeg/shards.py:701,722` (the actual 29M pretraining pipeline):
- **`alignment_v2` matches pretraining**: uses `preprocess_and_qc` (pre-resample high-pass + anti-aliased `resample_poly` + zero-phase Butterworth SOS bandpass/notch + CAR + robust median/IQR) and `coords_from_names(..., normalize=False)` (`mean radius = 0.0890 m`, fixed global template origin).
- **`protocol_v1` used legacy helpers**: `scripts/run_eegmmidb_ablation.py:_epoch_tokens` called `preprocess_record` (brick-wall FFT filter + linear interpolation + CAR) and `canonicalize_coords(standard_1005, normalize=True)` (per-montage mean-centering, shifting electrode `z` by `−3.94 cm`; `coords max_abs = 0.0575 m`).
- **Token-level divergence (window 0)**: `tok_v1` vs `tok_v2` correlation = `0.9156` (`mean_abs = 0.2398`, `max_abs = 2.0033`), explaining the `−7.23 pp` shift in `valid_mean_last` (`56.75% → 49.51%`) while confirming `alignment_v2` is **free of preprocessing mismatch** relative to pretraining.
- **Hemisphere rule ruled out**: `hemi_partition_identical = True` (`[27, 27, 10]`, both give `60.24%` on `lateralized_mid` and `53.72%` on `lateralized_last`).


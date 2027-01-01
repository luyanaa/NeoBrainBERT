# Offline Mechanism Diagnostics Report (P1)

- **Windows**: `16` real EEGMMIDB windows (`64` ch × `8` patches @ 256 Hz).
- **Device**: CPU-only (`torch.set_num_threads(2)`, zero interference with training or MPS runs).

## 1. Spatial Frequency Response (Final Depth, k-NN Graph Laplacian)

| Arm | DC Gain | Low Gain | Mid Gain | High Gain | High/Low Ratio |
|---|---:|---:|---:|---:|---:|
| `A0_TS_400step` | 5.6308 | 5.6195 | 5.6563 | 5.5828 | **0.9935** |
| `A0_TS_400step_matched_random` | 4.7786 | 4.7741 | 4.7838 | 4.7626 | **0.9976** |
| `C1_LUNA_400step` | 2.5889 | 1.8827 | 1.3008 | 1.2442 | **0.6609** |
| `C1_LUNA_400step_matched_random` | 3.4588 | 2.4507 | 1.6552 | 1.5236 | **0.6217** |

## 2. Full C×C Spatial Mixing Matrix Summary

| Arm | Diag Mean | Off-Diag Mean | Self/Other | Ipsi/Contra | C3→C4 / C4→C3 | Geodesic Spearman r | $r_{\text{eff}}$ (mm) | $r_{\text{eff,off}}$ (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_TS_400step` | 3.6322 | 0.0171 | **212.59×** | 1.27× | 0.0162 / 0.0284 | -0.345 | 27.5 | 120.5 |
| `A0_TS_400step_matched_random` | 3.0370 | 0.0020 | **1541.00×** | 1.03× | 0.0019 / 0.0020 | 0.015 | 5.1 | 130.8 |
| `C1_LUNA_400step` | 0.4038 | 0.0760 | **5.32×** | 7.98× | 0.0093 / 0.0058 | -0.875 | 62.7 | 68.0 |
| `C1_LUNA_400step_matched_random` | 0.5053 | 0.0643 | **7.86×** | 12.08× | 0.0019 / 0.0010 | -0.857 | 48.3 | 54.4 |

## 3. Montage Robustness (`drop_channels` vs `zero_channels`, Pooled Cosine / Linear CKA)

| Arm | Setting | Drop Cos | Drop CKA | Drop Common Cos | Zero Cos | Zero CKA | Zero Common Cos |
|---|---|---:|---:|---:|---:|---:|---:|
| `A0_TS_400step` | `downsample_32` | 0.9896 | 0.9915 | 0.9979 | 0.3012 | 0.9856 | 0.9956 |
| `A0_TS_400step` | `downsample_19` | 0.9746 | 0.9878 | 0.9960 | 0.1677 | 0.9582 | 0.9922 |
| `A0_TS_400step` | `downsample_8` | 0.9146 | 0.9289 | 0.9834 | 0.1068 | 0.4549 | 0.9815 |
| `A0_TS_400step` | `random_drop_10pct` | 0.9974 | 0.9989 | 0.9998 | 0.9157 | 0.9989 | 0.9997 |
| `A0_TS_400step` | `random_drop_25pct` | 0.9846 | 0.9967 | 0.9993 | 0.6120 | 0.9959 | 0.9989 |
| `A0_TS_400step` | `random_drop_50pct` | 0.9759 | 0.9934 | 0.9978 | 0.2988 | 0.9873 | 0.9961 |
| `A0_TS_400step` | `regional_drop_left` | 0.9167 | 0.9719 | 0.9959 | 0.3640 | 0.9684 | 0.9954 |
| `A0_TS_400step` | `regional_drop_right` | 0.9219 | 0.9703 | 0.9959 | 0.3706 | 0.9480 | 0.9949 |
| `A0_TS_400step` | `regional_drop_central` | 0.9429 | 0.9734 | 0.9957 | 0.4598 | 0.9724 | 0.9960 |
| `A0_TS_400step_matched_random` | `downsample_32` | 0.9997 | 0.9907 | 1.0000 | 0.6501 | 0.9879 | 0.9999 |
| `A0_TS_400step_matched_random` | `downsample_19` | 0.9992 | 0.9834 | 1.0000 | 0.3873 | 0.9784 | 0.9998 |
| `A0_TS_400step_matched_random` | `downsample_8` | 0.9951 | 0.9049 | 1.0000 | 0.2075 | 0.8844 | 0.9997 |
| `A0_TS_400step_matched_random` | `random_drop_10pct` | 0.9999 | 0.9984 | 1.0000 | 0.9911 | 0.9985 | 1.0000 |
| `A0_TS_400step_matched_random` | `random_drop_25pct` | 0.9994 | 0.9933 | 1.0000 | 0.9195 | 0.9932 | 1.0000 |
| `A0_TS_400step_matched_random` | `random_drop_50pct` | 0.9992 | 0.9915 | 1.0000 | 0.6496 | 0.9914 | 0.9999 |
| `A0_TS_400step_matched_random` | `regional_drop_left` | 0.9971 | 0.9620 | 1.0000 | 0.7468 | 0.9622 | 0.9999 |
| `A0_TS_400step_matched_random` | `regional_drop_right` | 0.9971 | 0.9705 | 1.0000 | 0.7504 | 0.9698 | 0.9999 |
| `A0_TS_400step_matched_random` | `regional_drop_central` | 0.9978 | 0.9674 | 1.0000 | 0.8403 | 0.9483 | 0.9999 |
| `C1_LUNA_400step` | `downsample_32` | 0.9856 | 0.9926 | 0.9631 | 0.3579 | 0.9771 | 0.6516 |
| `C1_LUNA_400step` | `downsample_19` | 0.9457 | 0.9809 | 0.9240 | 0.2077 | 0.9593 | 0.4378 |
| `C1_LUNA_400step` | `downsample_8` | 0.7781 | 0.9319 | 0.8213 | 0.1151 | 0.7493 | 0.2759 |
| `C1_LUNA_400step` | `random_drop_10pct` | 0.9966 | 0.9989 | 0.9954 | 0.9063 | 0.9964 | 0.9620 |
| `C1_LUNA_400step` | `random_drop_25pct` | 0.9770 | 0.9964 | 0.9860 | 0.6337 | 0.9931 | 0.8807 |
| `C1_LUNA_400step` | `random_drop_50pct` | 0.9643 | 0.9921 | 0.9596 | 0.3501 | 0.9837 | 0.6605 |
| `C1_LUNA_400step` | `regional_drop_left` | 0.8379 | 0.9732 | 0.9834 | 0.3902 | 0.9681 | 0.8981 |
| `C1_LUNA_400step` | `regional_drop_right` | 0.8474 | 0.9641 | 0.9804 | 0.4040 | 0.9577 | 0.9010 |
| `C1_LUNA_400step` | `regional_drop_central` | 0.8838 | 0.9674 | 0.9445 | 0.4211 | 0.9636 | 0.8409 |
| `C1_LUNA_400step_matched_random` | `downsample_32` | 0.9995 | 0.9882 | 0.9889 | 0.6088 | 0.9767 | 0.6490 |
| `C1_LUNA_400step_matched_random` | `downsample_19` | 0.9988 | 0.9815 | 0.9769 | 0.3648 | 0.9625 | 0.4177 |
| `C1_LUNA_400step_matched_random` | `downsample_8` | 0.9927 | 0.8331 | 0.9513 | 0.1548 | 0.8229 | 0.2663 |
| `C1_LUNA_400step_matched_random` | `random_drop_10pct` | 0.9999 | 0.9978 | 0.9988 | 0.9834 | 0.9970 | 0.9759 |
| `C1_LUNA_400step_matched_random` | `random_drop_25pct` | 0.9993 | 0.9898 | 0.9966 | 0.9020 | 0.9905 | 0.9115 |
| `C1_LUNA_400step_matched_random` | `random_drop_50pct` | 0.9989 | 0.9868 | 0.9898 | 0.6178 | 0.9789 | 0.6828 |
| `C1_LUNA_400step_matched_random` | `regional_drop_left` | 0.9940 | 0.9435 | 0.9959 | 0.7330 | 0.9450 | 0.9312 |
| `C1_LUNA_400step_matched_random` | `regional_drop_right` | 0.9942 | 0.9409 | 0.9960 | 0.7357 | 0.9371 | 0.9355 |
| `C1_LUNA_400step_matched_random` | `regional_drop_central` | 0.9970 | 0.9656 | 0.9882 | 0.8143 | 0.9553 | 0.9016 |

### 3D Coordinate Jitter Robustness (Pooled Cos / Common Ch Cos)

| Arm | 2 mm | 5 mm | 10 mm |
|---|---|---|---|
| `A0_TS_400step` | 1.0000 / 1.0000 | 1.0000 / 0.9998 | 0.9999 / 0.9992 |
| `A0_TS_400step_matched_random` | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| `C1_LUNA_400step` | 0.9999 / 0.9985 | 0.9994 / 0.9907 | 0.9974 / 0.9664 |
| `C1_LUNA_400step_matched_random` | 1.0000 / 0.9996 | 1.0000 / 0.9976 | 1.0000 / 0.9911 |

## 4. LUNA Latent Query Utilization, Gradient Norm & LOO Ablation

| Arm | Eff Q (/16) | Norm Entropy | Frame Rank | Query Cos | ρ(usage, grad) | ρ(usage, LOO) | ρ(grad, LOO) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C1_LUNA_400step` | 12.75 | 0.918 | 9.75 | 0.5259 | 0.959 | 0.765 | 0.844 |
| `C1_LUNA_400step_matched_random` | 12.17 | 0.901 | 10.55 | 0.6497 | 0.997 | 0.915 | 0.921 |

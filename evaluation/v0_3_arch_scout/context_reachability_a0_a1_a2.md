# Context-Grouped JEPA & Empirical Reachability Diagnostic

> Generated: `2027-01-02T12:31:58.626359+00:00` | Device: `musa:0` | Batches: `345`

## 1. `M_train_span345` — Static Reachability Breakdown (Macro & Per-Depth)

| Arm | Layout | Depth | All L1 | Reach% | Reach L1 | Reach cos | Reach VarRatio | Unreach% | Unreach L1 | Unreach cos | Unreach VarRatio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_TS` | `tstststststs` | `3` | 0.0632 | 100.0% | 0.0632 | 0.934 | 0.415 | 0.0% | — | — | — |
| `A0_TS` | `tstststststs` | `7` | 0.0810 | 100.0% | 0.0810 | 0.914 | 0.594 | 0.0% | — | — | — |
| `A0_TS` | `tstststststs` | `12` | 0.2519 | 100.0% | 0.2519 | 0.672 | 0.365 | 0.0% | — | — | — |
| `A1_CONV` | `cscscscscscs` | `3` | 0.0932 | 87.0% | 0.0705 | 0.926 | 0.643 | 13.0% | 0.2452 | 0.682 | 0.000 |
| `A1_CONV` | `cscscscscscs` | `7` | 0.0973 | 87.0% | 0.0682 | 0.928 | 0.741 | 13.0% | 0.2926 | 0.590 | 0.000 |
| `A1_CONV` | `cscscscscscs` | `12` | 0.2451 | 87.0% | 0.2223 | 0.717 | 0.470 | 13.0% | 0.3983 | 0.253 | 0.000 |
| `A2_CNX` | `xsxsxsxsxsxs` | `3` | 0.0491 | 87.0% | 0.0368 | 0.962 | 0.626 | 13.0% | 0.1316 | 0.852 | 0.000 |
| `A2_CNX` | `xsxsxsxsxsxs` | `7` | 0.0885 | 87.0% | 0.0659 | 0.929 | 0.700 | 13.0% | 0.2401 | 0.691 | 0.000 |
| `A2_CNX` | `xsxsxsxsxsxs` | `12` | 0.2527 | 87.0% | 0.2316 | 0.696 | 0.438 | 13.0% | 0.3944 | 0.270 | 0.000 |

## 2. Temporal Distance to Nearest Visible Context Token (`M_train_span345`, Depth `12`)

| Arm | `dist=1` (frac / L1 / cos) | `dist=2` (frac / L1 / cos) | `dist>=3` (frac / L1 / cos) | `dist=inf` (frac / L1 / cos) |
|---|---|---|---|---|
| `A0_TS` | 37.8% / 0.2363 / 0.700 | 33.3% / 0.2540 / 0.668 | 28.9% / 0.2698 / 0.639 | 0.0% / — / — |
| `A1_CONV` | 37.8% / 0.2154 / 0.728 | 33.3% / 0.2226 / 0.718 | 28.9% / 0.3099 / 0.495 | 0.0% / — / — |
| `A2_CNX` | 37.8% / 0.2278 / 0.702 | 33.3% / 0.2310 / 0.698 | 28.9% / 0.3104 / 0.496 | 0.0% / — / — |

## 3. Panel / Mask Geometry Summary (Macro Smooth L1 across Depths)

| Arm | `J1` | `J2` | `J3` | `J4` | `M_train_span345` |
|---|---:|---:|---:|---:|---:|
| `A0_TS` | 0.1314 | 0.1481 | 0.4260 | 0.1271 | 0.1320 |
| `A1_CONV` | 0.1309 | 0.1564 | 0.4930 | 0.1174 | 0.1452 |
| `A2_CNX` | 0.1346 | 0.1643 | 0.4248 | 0.1010 | 0.1301 |

## 4. Empirical Reachability Verification (`M_train_span345`, `fp32`)

> Note: `Unreach max |grad|` is the exact autograd zero-leakage check; `fp32` forward perturbation may show tiny SIMD/Conv1d non-associativity noise (`~1e-6..1e-3`).

| Arm | Depth | Reach pert mean | Reach `>1e-6` | Unreach pert max | Unreach `>1e-6` | Unreach max `|grad|` on vis keys |
|---|---:|---:|---:|---:|---:|---:|
| `A0_TS` | `3` | 2.27745 | 1.000 | — | — | — |
| `A0_TS` | `7` | 4.83313 | 1.000 | — | — | — |
| `A0_TS` | `12` | 40.41694 | 1.000 | — | — | — |
| `A1_CONV` | `3` | 3.13910 | 1.000 | 0.00000000 | 0.000 | 0.00000000 |
| `A1_CONV` | `7` | 5.61263 | 1.000 | 0.00000000 | 0.000 | 0.00000000 |
| `A1_CONV` | `12` | 51.69352 | 1.000 | 0.00000000 | 0.000 | 0.00000000 |
| `A2_CNX` | `3` | 4.67084 | 1.000 | 0.00000000 | 0.000 | 0.00000000 |
| `A2_CNX` | `7` | 10.05262 | 1.000 | 0.00000000 | 0.000 | 0.00000000 |
| `A2_CNX` | `12` | 50.33061 | 1.000 | 0.00000000 | 0.000 | 0.00000000 |

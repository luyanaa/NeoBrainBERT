# Frozen Corpus Capacity Audit (`gen-2499` for NeoBrainBERT-29M v0.2)

**Gate Status**: `PASS` (reachable steps = **13,750** vs required >= **12,101** = 110% × 11,000)

## 1. Corpus Inventory (Read-Only)

- View: `/root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499/cache/view_gen0` (generation `0`)
- Train windows: **1,389,450**
- Recordings: **64,844** | Canonical subjects: **11,480** | Datasets: **116**
- Unique window valid tokens (raw, no dropout): **2,245,818,270**
- Unique window valid tokens (epoch 0 post-10% dropout): **2,021,164,290**
- Shard generations present: `{'0': 1389450}`

## 2. Step-by-Step Distributed Simulation (`world_size=4`, `grad_accum=2`)

- Global valid tokens / optimizer step: mean **198,469**, p50 **208,020**
- First repeated UID (first replay) step: **29**
- First window hitting `max_window_exposure=4` step: **1072**
- EOF / exhausted triggered: **False** (step `None`)
- Max reachable steps in audit horizon (`13,750`): **13,750**

### Horizon Snapshots

| Step | Cum. Valid Tokens | Fresh Valid Tokens | Fresh / Total | Mean Exp | p95 Exp | Max Exp |
|---:|---:|---:|---:|---:|---:|---:|
| 11,000 | 2,184,061,200 | 1,531,475,460 | 0.701 | 1.43 | 3 | 4 |
| 12,000 | 2,381,981,760 | 1,578,501,510 | 0.663 | 1.51 | 3 | 4 |
| 12,101 | 2,401,836,270 | 1,582,572,330 | 0.659 | 1.52 | 3 | 4 |
| 13,000 | 2,580,238,680 | 1,616,299,710 | 0.626 | 1.60 | 3 | 4 |
| 13,750 | 2,728,953,720 | 1,638,480,060 | 0.600 | 1.67 | 3 | 4 |

### Per-Cycle Summary

| Cycle | Opt Steps | Global BS drop_last loss (win) | Valid Tokens | Fresh Tokens Added |
|---:|---:|---:|---:|---:|
| 0 | 8,070 | 90 | 1,602,036,360 | 1,342,222,350 |
| 1 | 5,680 | 122 | 1,126,917,360 | 296,257,710 |

### Per-Bucket Stats (over simulated steps)

| Bucket | Steps | Valid Token Share | Mean Padding Ratio |
|---:|---:|---:|---:|
| B0 | 1,281 | 0.0290 | 0.2682 |
| B1 | 3,018 | 0.0840 | 0.1757 |
| B2 | 22,340 | 0.8543 | 0.1507 |
| B3 | 861 | 0.0327 | 0.1635 |

### Top 15 & Bottom 5 Datasets (by sampled valid-token share)

| Dataset | Sampled Valid Tokens | Share |
|---|---:|---:|
| `ds_115` | 98,098,080 | 0.0359 |
| `ds_114` | 97,803,660 | 0.0358 |
| `ds_113` | 95,584,230 | 0.0350 |
| `ds_94` | 85,547,340 | 0.0313 |
| `ds_106` | 84,055,230 | 0.0308 |
| `ds_82` | 79,731,780 | 0.0292 |
| `ds_112` | 77,361,090 | 0.0283 |
| `ds_105` | 74,482,140 | 0.0273 |
| `ds_111` | 72,020,640 | 0.0264 |
| `ds_96` | 63,808,440 | 0.0234 |
| `ds_104` | 62,787,570 | 0.0230 |
| `ds_100` | 62,115,000 | 0.0228 |
| `ds_102` | 60,183,870 | 0.0221 |
| `ds_110` | 55,634,100 | 0.0204 |
| `ds_109` | 51,714,540 | 0.0190 |
| … | … | … |
| `ds_6` | 1,968,690 | 0.0007 |
| `ds_0` | 1,734,120 | 0.0006 |
| `ds_5` | 1,655,910 | 0.0006 |
| `ds_4` | 1,333,500 | 0.0005 |
| `ds_3` | 707,400 | 0.0003 |

## 3. Cache Hygiene

- Snapshot pins count: **60**
- `producer_status`: `{'finished': True, 'generation': 0, 'heartbeat_at': 1798599273.3512979, 'last_progress_at': 1798599273.3512979, 'metrics': {}, 'state': 'finished'}`
- `consumer_status`: `None`
- `db_meta`: `{'current_generation': '0'}`

# NeoBrainBERT-29M-v0.1 语料与曝光对账（CORPUS_RECONCILIATION）

**5.17B 不是实测语料供给。** 当时把包含重放的训练吞吐除以新窗口数，反推每窗 token 数，再据此论证平均曝光约为一次，推理是循环的。按当时 2,567 个分片的有效通道位图重算，训练加验证只有 **1.641B**。最终 **2.006B** 则是后续扩容后、排除验证、采样并做通道丢弃后，训练端记入的 UID 首曝计数。两者的差额不是 3.16B 数据丢失。

本项只读：用隔离的 DB+WAL 副本查询，原 DB、WAL、SHM 的 SHA-256、大小和 mtime 前后一致；副本 `PRAGMA integrity_check=ok`。只核对载荷存在性与元数据，不读信号内容。下文通道丢弃指 `data.augment.channel_dropout: 0.1`，不是 JEPA mask。调度和实测 mask 见 `FINAL_TRAINING_REPORT.md`。

## 0. 复原 12 月 27 日的分母

`stream_ledger.jsonl` 将 26,307 步的暂停定位在 generation 1,716；按 `balance_generations.csv` 重聚合 −1（固定验证）及 0–1,716，分片数、窗口数和载荷字节与当时的 2,567 / 1,059,823 / 426.39 GB 三项吻合。当时每窗均值为 **1,548.36**，不是 4,874。

| 数据截面 | 数据集 | 分片 | 窗口 | 通道丢弃前 token | 载荷 bytes | manifest bytes |
|---|---:|---:|---:|---:|---:|---:|
| 当时含验证 | 106 | 2,567 | 1,059,823 | 1,640,987,010 | 426,387,648,000 | 25,553,579 |
| 当时仅训练 | 106 | 2,564 | 1,057,076 | 1,638,856,230 | 425,781,096,960 | 25,494,308 |
| 后增 1,717–2,499 | 10 | 2,231 | 332,374 | 606,962,040 | 158,920,166,400 | 14,956,524 |

用有符号修正逐项对齐，精确到 token：

| 调整 | 变化 | 余额 |
|---|---:|---:|
| 旧吞吐外推 | — | 5,165,577,302 |
| 换为当时真实位图 | −3,524,590,292 | 1,640,987,010 |
| 排除固定验证 | −2,130,780 | 1,638,856,230 |
| 补后增训练窗口 | +606,962,040 | 2,245,818,270 |
| 排除未见训练窗口 | −11,631,930 | 2,234,186,340 |
| 通道丢弃与计数边界合计 | −228,162,120 | 2,006,024,220 |

净差 **3,159,553,082**，算术残差 0。最后一项是两种口径之差，不能把它全归入通道丢弃。可复核计算见 `historical_bridge.json`。

## 1. 核心对账结论

| 项 | 数值 | 依据 |
|---|---:|---|
| 12/27 历史估算窗口 | 1,059,823 | archive history `01a2a804-6805`，2026-12-27T08:56:01Z–08:57:17Z：resident shards 2,567 / 426.39 GB / rows 1,059,823 |
| 历史假设 tokens/window | 4,874 | 同 session：617 windows/gen、3.01M tokens/gen，“implied if exposure=1” |
| 历史估算乘积 | **5,165,577,302（5.17B）** | `1,059,823 × 4,874`；当时与 consumed 5.16B 比较得出 `exposure≈1` 的结论 |
| **最终 train 窗口** | **1,389,450** | DB `shards` + 4,798 份 manifest 元数据 |
| **最终 val 窗口（固定面板）** | **2,747** | DB `shards`；全部未被 train exposure 直方图观测 |
| **最终总窗口** | **1,392,197** | manifest 逐窗 UID 扫描 |
| **最终 train 观测 UID / 未见 UID** | **1,384,200 / 5,250** | `exposure_state.npz:window_counts`（另有 val 2,747 未见，总未见 7,997） |
| **最终 pre-dropout 准入有效 tokens（manifest bit mask ×30）** | train **2,245,818,270**；val **2,130,780**；合计 2,247,949,050 | 4,798 份 manifest 精确 bit_count；与 producer `admitted_valid_tokens` 2,245,818,270 一致 |
| **最终 UID-fresh tokens（官方 scalar）** | **2,006,024,220** | checkpoint `trainer_state.json:fresh_tokens_total` |
| **最终实际消耗 valid tokens（post channel-dropout）** | **7,750,486,350** | `exposure_state.npz:valid_tokens` |
| **repeat tokens** | **5,744,462,130** | `7,750,486,350 − 2,006,024,220` |
| **effective exposure** | **3.864× token 加权 / 3.868× draw 加权** | token：7,750,486,350 / 2,006,024,220；draw：5,354,688 / 1,384,200；cap=4 |
| **最终终止原因** | **`paused_for_data` 数据饥饿暂停，不是 max_steps / token 预算耗尽** | step **38,837** < 配置 55,000；generation 2,499；`stream_state="starved"` |

对账要点：

1. **历史截面与终点不同**：历史 1,059,823 是当时 resident rows，含验证窗口；后续新增 332,374 个训练窗口。
2. **4,874 tokens/window 不成立**：实际 pre-dropout 平均 **1,616.34** valid tokens/window（53.88 channels × 30 patches；15 s×256 Hz=3840 samples，128/128 切 30 个时间 token），post-dropout 观测首曝光折算 **1,449.23** tokens/window。历史 4,874 是由吞吐/代际数在“exposure=1”假设下反推的循环估算，约高估 3.0×（pre）至 3.36×（post-dropout fresh）。
3. **exposure≈1 不成立**：最终 draw 曝光 5,354,688 次覆盖 1,384,200 个观测 UID，token 加权 repeat 后有效曝光 **3.864×**；1,283,244 个 UID 达到 cap=4。历史 5.17B 恰好≈当时 5.16B consumed 只是吞吐反推的巧合，不能当作唯一语料供给；最终 UID-fresh 仅 **2.006B**，而总 consumed 已到 **7.750B**，两者分别比历史 5.17B 低 61.2%、高 50.0%。
4. 最终 **catalog 声明等于最终 admitted**：116 个源数据集，119 个唯一已准入描述符（116 train + 3 val），声明 4,798 shards / 1,392,197 windows；admission 将 train 拆成 2,500 个 generation 子批（+3 个 val 批），共 2,503 admitted batches。producer 当前 `state=idle, finished=false, sealed=false, pending=0, catalog_pending=0`，全量已知分片已入 cache，但没有 generation 2,500。

## 2. 阶段表（catalog → admitted → observed）

| 阶段 | 数据集 | 描述符/分片 | 窗口 | 观测/未见（train） | pre-dropout tokens | post-dropout fresh/消耗 | 字节（payload / manifest / 声明） |
|---|---:|---:|---:|---:|---:|---:|---:|
| catalog 唯一已准入描述符 | 116 | 119 / 4,798 | 1,392,197 | — | — | — | — / — / 585,348,319,116 |
| admitted train | 116 | 116 / 4,795 | 1,389,450 | 1,384,200 / 5,250 | 2,245,818,270 | 2,006,024,220 / 7,750,486,350 | 584,701,263,360 / 40,450,832 / 584,741,708,707 |
| admitted val（固定面板） | 3 | 3 / 3 | 2,747 | 0 / 2,747（val） | 2,130,780 | 0 / 0 | 606,551,040 / 59,271 / 606,610,409 |
| observed train（最终曝光直方图） | 116 | — | 1,384,200 | 1,384,200 / 5,250（全量口径） | 观测窗口 2,234,186,340 | 2,006,024,220 / 7,750,486,350 | — |

- 记录/身份：64,844 个不同 `recording_id`，116 数据集；训练注册表内有 11,480 个 canonical subject 索引（train 11,381 + val 99）。原始局部名去重后仅 7,580 个，计数相差 3,900，不等于有 3,900 对跨数据集别名，也不证明 11,480 个自然人彼此独立。
- catalog ledger：2,589 行 = 2,588 `batch_plan` + 1 `prefetch_priority`；`batch_plan` 中 2,503 admitted（2,500 train + 3 val）+ 85 skipped（全部为非验证数据集的 val 描述符：`val descriptor ignored for non-validation dataset`）。producer_status 的 `skipped=82`、DB/ledger `85` 有 3 条差异，已原样记录，以 DB/ledger 为准。`catalog_ready=268,073` 是每次 poll 累加 `len(batches)` 的累计值，不是唯一窗口数；最终 `ready=204` 是末次 poll 的 ready list，`pending=0`，DB 中都是终态描述符。
- 为什么 val 3 个：固定面板数据集 `ds002778` / `lemon` / `nmt`；对应 val 窗口 25 / 630 / 2,092，pre-dropout 23,970 / 1,150,290 / 956,520 tokens。train 侧同一批数据集的其余受试者仍可进入 train（故数据集中可同时有 train 与 val 分片），但 val UID 的 `window_counts` 全为 0。

## 3. 观测/未见、UID fresh、repeat 与通道 dropout

### 3.1 窗口曝光直方图（`exposure_state.npz:window_counts`，UID 0..1,392,196）

| 曝光次数 | 0（未见） | 1 | 2 | 3 | 4 | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| 窗口数 | 7,997（train 5,250 + val 2,747） | 25,161 | 30,834 | 44,961 | 1,283,244 | 1,392,197 |
| 观测内占比 | — | 1.82% | 2.23% | 3.25% | 92.71% | 1,384,200 观测 |

- train 抽样 5,354,688 次；其中首次曝光（每个观测 UID 至少 1 次）覆盖 1,384,200 UID；重复 draw 数 3,970,488。`max_window_exposure=4`，没有超 cap。
- `plan_window_counts`（cycle 起点基线）为 1,384,096 个观测 UID / 5,354,112 draws，比最终直方图少 104 UID / 576 draws；差额来自基线之后最后一个 cycle 的采样，最终直方图仍无超 cap。
- 5,250 个未见 train 窗口高度集中：`ds005511` 4,043、`chineseeeg2` 1,160，其余 5 个数据集共 47；139 个 generation 含未见窗口，generation 2400 之后贡献 4,002 个未见，最后 generation 2,499（`ds005511`，284 窗口）观测 256 / 未见 28、draws 389。未见窗口的 pre-dropout 供给为 11,631,930 tokens（占全部 train manifest tokens 的 0.52%）。

### 3.2 两种 “fresh/new” 口径不可混用

- **UID-fresh（发布口径）**：`trainer_state.json:fresh_tokens_total = 2,006,024,220`，代码 `_first_exposure_tokens()` 按 UID 去重首曝光 tokens。本报告对账的 fresh 一律用此值。
- **generation-new（exposure 字段）**：`new_tokens = 2,226,257,400`，`new_samples = 1,503,242`，定义为 draw 时“窗口 birth generation == 当前 active generation”，包含同代重复 draw，不能当作唯一窗口首曝光；它比 UID-fresh 官方 scalar 高 220,233,180（`new_token_fraction=0.2872409936` 来自该口径）。
- **独立重建参考**：已见 UID 在丢弃前是 2,234,186,340 tokens，按全局保留比例折算约 2,010,788,069；比 checkpoint 多 4,763,849（约 0.24%）。这只是比例推算，不是精确漏计数。部署版 `trainer.py:672–681,903,946–970,1074–1079,1584–1615` 在日志点、抢占或部分正常终止路径结转计数；数据饥饿暂停不走正常结束的补结转。38,820 步 TensorBoard 记录 2,006,024,192，恰为最终整数转 FP32 后的值，但最后一个 cycle 仍新增了 104 个已见 UID。故终点直方图和首曝标量的时间覆盖不完全相同；多卡同一窗口的去重也不保留按真实时间排序的逐次通道掩码。无法用汇总账本精确补完每窗首抽。本文重复量为总量减官方首曝计数，非逐次分类回放。

### 3.3 输入通道 dropout 与 pre/post 计数

- manifest `valid_mask_hex` 精确 bit_count × 30 得到 **pre-input-channel-dropout** 有效 tokens：train 2,245,818,270；val 2,130,780；全量 2,247,949,050。4,798 份 manifest / 1,392,197 行全部读取，0 重复 UID、0 越界 UID、0 shard n_rows/bucket 不一致；2,500 个 train generation 的 metadata `valid_tokens` 与 manifest 求和全部一致（0 mismatch）。
- 用同一批观测 UID 的 manifest tokens 乘以曝光次数，pre-dropout 期望消耗为 8,611,564,290；实际 post-dropout 消耗 7,750,486,350，比例 **0.900009**，与配置 `data.augment.channel_dropout: 0.1`（保留至少 1 个有效通道的规则）一致。所有实际消耗/fresh 数值均为通道 dropout 后的 trainer 有效 token，不等同于 pre-dropout manifest 供给，也不等同于 mask ratio 统计。

## 4. Bucket、来源、generation 与 UID/源唯一性

### 4.1 通道 bucket（`balance_buckets.csv`；val 行全为未见）

| 通道 bucket | train 窗口 | train 观测/未见 | train draws | train 平均曝光（观测） | train pre-dropout tokens | train payload bytes | val 窗口（观测=0） |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 104,749 | 104,748 / 1 | 412,032 | 3.934 | 55,109,730 | 15,426,554,880 | 2,092 |
| 1 | 180,064 | 180,036 / 28 | 702,912 | 3.904 | 157,144,110 | 40,392,176,640 | 25 |
| 2 | 1,086,063 | 1,082,003 / 4,060 | 4,182,976 | 3.866 | 1,965,129,000 | 511,253,491,200 | 630 |
| 3 | 18,574 | 17,413 / 1,161 | 56,768 | 3.260 | 68,435,430 | 17,629,040,640 | 0 |

- 来源/数据集完整表见 `balance_datasets.csv`（116 train + 3 val 行，含 recordings/shards/buckets/generation 范围/窗口/曝光直方图/pre-dropout/实际 consumed tokens/payload/manifest，无 subject ID）；逐 generation 表见 `balance_generations.csv`（2,501 行：generation −1 val 包含 3 个数据集 / 2,747 窗口 / 3 shards；train generation 0..2,499，4,795 shards）。最大来源 `ds005511` 56,056 窗口 / 403 shards / 26.26 GB payload（generation 2,357..2,499），其次 `ds005508` 55,413 窗口、`jeong2020` 54,792、`ds005293` 53,537、`ds005509` 53,495。
- **唯一性的边界**：UID 0..1,392,196 连续且无重复；录制注册表有 64,844 个不同的录制键，配置窗长和步长均为 15 秒。仅证明注册表和分配 UID 层面的唯一性，未验证跨发布别名、重编码录制或实际信号重复。`unique_subjects_seen=11,381`、`max_subject_exposure=20,972`；固定验证的 99 个索引未进入训练曝光。

## 5. 字节类别（逻辑大小；未打开原始 payload）

| 类别 | 字节 | 说明 |
|---|---:|---|
| 准入 payload（`shards.size_bytes` 合计） | **585,307,814,400** | train 584,701,263,360 + val 606,551,040；producer `bytes_admitted` 同值 |
| 分片 manifest 元数据（`manifest_size` 合计） | **40,510,103** | train 40,450,832 + val 59,271 |
| view 顶层元数据（4 文件） | **151,733,078** | recordings.parquet 150,122,936；shard_index 911,887；splits 301,288；build_meta 396,967 |
| view 树合计 | **585,500,057,581** | 9,600 文件；payload+manifest+顶层元数据精确相等；9,599 文件 nlink>1 |
| store/corpus 树 | **585,348,324,503** | 9,596 文件（payload+manifest），全部 nlink>1，与 view/snapshots 硬链接共用 inode，非额外物理副本 |
| catalog 声明 `batch.total_bytes`（119 描述符） | **585,348,319,116** | train 584,741,708,707 + val 606,610,409；与本地 payload+manifest 差 −5,387 字节（不同口径，分别报告） |
| producer `bytes_downloaded` | **16,163,555,737** | **仅当前 producer 进程自 `started_at=2026-12-29T10:14:40Z` 起计数**（构造函数重置且不持久化），不能当全量下载/语料字节 |

注：estimates/derived 不混用；payload 仅做路径存在性检查（4,798 份全部存在），未读取或复制任何原始信号内容；manifest 是元数据（窗口 UID、valid mask bitmask、dataset/bucket 等），仅用于精确 bit_count。

## 6. 终止原因与 pause 记录对账

- 全程 `stream_ledger.jsonl`：`paused_for_data = 9`、`resume = 11`、`replay = 10`、`advance = 2,508`、`checkpoint = 73`。9 次 pause steps：`15778, 19872, 20563, 23370, 24377, 25226, 26307, 27829, 38837`；前 8 次之后均有 resume，**最后一次 pause 后 resume 数 = 0**（完整记录见 `balance_pause_records.json`）。
- 最后 pause：**step 38,837 / generation 2,499 / cycle 1 / 2026-12-29T14:56:02Z**，`waited_seconds=1800.012`，原因 **`growing stream idle for 1800.0s with no complete generation beyond 2499`**；紧接 checkpoint event 于 14:56:05Z（step 38,837，step_offset 9），最终 checkpoint `checkpoint_00038837_k4secrot`；最后一次 replay 于 step 38,832 / 14:25:50Z（generation 2,499，replay_count 1，配置 `max_replay_cycles: 1`，之后 `after_limit: wait`）。
- `paused_for_data.json = {"state":"paused_for_data","generation":2499,"step":38837}`；`trainer_state.stream_state` 为 `starved`、`paused_for_data=true`、`replay_count=1`；`step=38837 < max_steps=55000`，`total_skipped_steps=0`，无 exposure stop reason；supervisor_stdout 最后 pause 行之后为 4 行 `[done] EEG pretraining finished`（4 rank；整段日志 total 8 行含前一次暂停）。producer 末态 `state=idle, finished=false, sealed=false, pending=0, catalog_pending=0`（另有 status `ready=204` 为末次 poll 列表长度；累计 `catalog_ready=268,073` 非唯一窗口计数），`last_progress_at=2026-12-29T11:34:09Z`（最后 generation 2,499 分片准入），心跳至 `2026-12-30T00:25:28Z`，无 generation 2,500 完成。
- 结论：**训练终止于 clean pause-for-data checkpoint，原因是 growing stream 在 generation 2,499 后 1,800 s 无新完整 generation（follow 模式 catalog 未 sealed，最终已知分片已全部准入）；不是 max_steps 完成、不是 token 预算耗尽、不是异常崩溃。** archive 中 12/27 08:57 UTC 的 5.17B 估算处于 step 26,307 的暂停等待窗口（2026-12-26T23:45:32Z 暂停，2026-12-27T12:48:36Z 才 resume），属于运行中供给测算，不是最终计数。

## 7. 产物与证据

本地 `checkpoints/NeoBrainBERT-29M-v0.1/local_only/balance/`：

- `checkpoints/NeoBrainBERT-29M-v0.1/local_only/balance/balance_reconciliation.json` — 全量结构化对账（summary、prior vs final、manifest bitcount 校验、generation、terminal、bytes、identity）。
- `checkpoints/NeoBrainBERT-29M-v0.1/local_only/balance/balance_stages.csv` — catalog/admitted/observed 阶段表。
- `checkpoints/NeoBrainBERT-29M-v0.1/local_only/balance/balance_buckets.csv` — bucket×split 表。
- `checkpoints/NeoBrainBERT-29M-v0.1/local_only/balance/balance_datasets.csv` — 116 train + 3 val 数据集表（无 subject ID）。
- `checkpoints/NeoBrainBERT-29M-v0.1/local_only/balance/balance_generations.csv` — generation −1..2,499 表。
- `checkpoints/NeoBrainBERT-29M-v0.1/local_only/balance/balance_pause_records.json` — 9 次 pause/11 次 resume/最后 checkpoint/replay 事件。
- `checkpoints/NeoBrainBERT-29M-v0.1/local_only/balance/balance_readonly_proof.json` — 隔离 DB+WAL 复制 SHA-256、原文件 before/after、integrity check。

- `historical_bridge.json` — 旧时点分母和净差核算；计算脚本位于归档内 `work/balance_reconcile.py` 和 `work/bridge.py`。

原库只读证明见 `balance_readonly_proof.json` 的 `originals_unchanged`、`copy_hashes_match_originals_at_copy`、`integrity_check_on_copy` 和 `live_sqlite_opened_in_place` 字段。

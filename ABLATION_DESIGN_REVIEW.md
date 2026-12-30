# 消融实验设计评审与决策建议
**评审日期**：2026-12-27 · **归档日期**：2026-12-30 · **状态**：`ARCHIVED_UNEXECUTED`（NeoBrainBERT-29M v0.1）
**范围**：时空拓扑 [f]×12 / 并行 Criss-Cross [p]×12 / Hydra 瘦身 三臂消融方案

| 历史项 | 保留的实验定义 | 状态 |
|---|---|---|
| D1 | 独立算力或分时调度的取舍 | `ARCHIVED_UNEXECUTED` |
| D2 | F0、Conv-T、Joint、Parallel、LUNA；Hydra 候补 | `ARCHIVED_UNEXECUTED` |
| D3 | 卷积替代的参数匹配与披露口径 | `ARCHIVED_UNEXECUTED` |
| D4 | 每臂每种子 1B 有效 token 的可行性 | `ARCHIVED_UNEXECUTED` |
| Stage 0 | 冻结语料、划分、功效与实验预注册 | `ARCHIVED_UNEXECUTED` |
| Stage 1 | 算力预检与等预算学习率筛选 | `ARCHIVED_UNEXECUTED` |
| Stage 2 | 五臂三种子训练、随机初始化对照与锁定评估 | `ARCHIVED_UNEXECUTED` |

以下为历史评审，不代表实测结果、当前排期或执行授权。原始提案、评审与配置保存在收官包 `local_only/ablations/`。后续实验需要另立版本。

---

## 一、核实结论：你的方案哪些经得起推敲

我逐条验证了关键声明，**核心事实基本成立**：

| 声明 | 核实结果 |
|---|---|
| `kind='f'` 已有 4D `axes=(0,1,2,3)` AxisRoPE | ✅ 属实（`block.py:511`），展平 `(B,T*C,H)` 全局注意力 |
| f/t/s 参数逐位相同 | ✅ 属实。三者都是 `qkv(3H²)+wo(H²)+qk-norm(2×head_dim)`；**AxisRoPE 无可学习参数**（纯函数式 rotary），故 axes 数量不改变参数量。`[f]×12` 精确等于 `[t,s]×6` |
| 5M num_heads=4（偶数，可均分 2+2）；29M num_heads=7（奇数） | ✅ 属实（5M yaml `num_attention_heads: 4`，29M 为 `7`）。并行 Criss-Cross 在 29M 需 heads=8 |
| `kind='o'`（oscillatory SSM）+ `conv_kernel` depthwise conv 已存在 | ⚠️ **部分偏差**：`conv_kernel` 是 depthwise（`groups=hidden_size`，k=7 时每层仅 `7H` 参数），**不是**你说的"取 M=381 精确等参"那种全连接核。参数对齐账目需重算（见下） |
| `exposure_max_valid_tokens` 达标即停 | ✅ 属实（`trainer.py:742`），且确实不联动 cosine decay_steps |
| `freeze_training_cache.py` 存在 | ✅ 属实 |
| LUNA `LUNAEGNeoBERT` 已存在 | ✅ 属实 |

**结论**：你的方案在代码事实上是扎实的，可以执行。真正的问题不在"能不能做"，而在**三个你没充分定价的资源与统计学地雷**。

---

## 二、三个会污染结论或打乱排期的地雷（你没充分定价）

### 地雷 1：排期假设不成立——pause 窗口装不下这个实验

你的原话"走正式调度器在 29M 暂停间隙窗口内跑"。我实测了当前的 pause 节奏：

- 当前 `paused_step=26307 / generation 1716`，`waiting_data`
- **producer 已缓冲 generation 1717**（bytes 41.7G 持续增长，upstream 并未真正断流，只是 stalled slow）
- generation 间隔实测约 **30–40 分钟**（gen 1625→1626 约 40min，1626→1716 是小 generation 更快）
- 单个 ablation run（1B tokens，~9k steps，10k tok/s）需 **1.5–2.5 小时独占 4 卡**

**算术不成立**：pause 窗口（30–40min，且不确定）远小于单 run 需求（90–150min）。29M 一旦 `running_primary` 会独占全部 4 卡 30–60 分钟，期间 ablation 无卡可用。即使排队进调度器，也是**断续的 30 分钟碎片**，15 个 run × 90min = 22.5 独占小时，在 6 天内根本排不进去，且会持续与 29M 抢卡。

> **这意味着"蹭 pause 窗口"路径实际不可行。** 你只剩两条路：(a) 另开独立租用实例，或 (b) 接受 ablation 与 29M **分时独占**——但这违反"不破坏 29M 流程"的硬约束。**这是必须先裁决的第一决策点。**

### 地雷 2：iso-token 公平性被 tok/s 差异侵蚀，你需要的是"性能-墙钟"帕累托而非单点

你已正确指出 `[f]×12` 的注意力开销是 `TC/(T+C)≈20.4×`。但由此推出的方法论结论不彻底：

- iso-valid-token 公平性在**数据效率**维度成立（每臂见同样多 token）
- 但 `[f]×12` 跑完 1B token 的墙钟是 `[t,s]` 的数倍——**它不是"更差的架构"，而是"更贵的架构"**
- 若只报告 iso-token 准确率，`[f]×12` 即使打平或略胜，也会因为成本被误读为"不值得"

**建议修正**：主终点仍是 iso-token BA（回答"数据效率"），但必须**并列帕累托前沿**（BA vs 累计 GPU·hour），把结论框定为"在 X 倍算力成本下，联合拓扑是否带来超阈值的净增益"。否则审稿人会用 efficiency 反驳你。

### 地雷 3：参数对齐账目在 conv 臂和 LUNA 臂不成立，需重新核算

- **conv 臂**：现有是 depthwise conv（`groups=hidden`），k=7 时每层参数仅 `7H≈1344`，12 层约 `+16k`，相对 5.38M 是 `+0.3%`——**不是精确等参**。你说的"取 M=381 精确等参"暗示一个全连接/非 depthwise 变体，那需要**新代码**（当前只有 depthwise）。要么接受 depthwise 的 +0.3% 如实披露，要么写新 conv 层——两者择一，不能既用 depthwise 又声称精确等参。
- **LUNA 臂**：`+6.34%` 参数你已如实披露，但更隐蔽的是它**训练的 FLOPs 也更高**（13-tap channel_decoder），所以 LUNA 在 iso-token 比较里天然吃亏——它不是"参数更多的同等架构"，而是"参数和算力都更多的架构"。这需要和地雷 2 一样进帕累托框架，否则 LUNA 的对比先天不公平。

---

## 三、方法论上我同意且不应改动的部分

这些是方案里做对了、必须保留的：

1. **种子纪律**：划分/采样跨种子锁死，seed 只驱动初始化+掩码。✅ 关键正确。
2. **matched random-init 对照**：识别"随机卷积先验"假象。✅ 这是最容易被审稿人攻击的点，你做对了。
3. **完整 cosine 跑完**（decay_steps=max_steps），不靠 exposure 提前硬停。✅ 正确，否则各臂停在不同 LR/EMA 状态。
4. **canonical subject 为分析单位 + 10000 bootstrap + Holm k=4**。✅ 统计严谨。
5. **不抄 ACPE**：CBraMod 的通道下标卷积破坏跨 montage 几何先验。✅ 判断正确，保留 xyz/t AxisRoPE。
6. **三套数据角色分离 + locked-test 只碰一次**。✅ 防泄漏标准做法。
7. **source/alias 重叠审计闭合前，只写"迁移"不写"OOD-Unseen"**。✅ 诚实标注。

---

## 四、方法论上我建议修正的三处

1. **功效现实**：17 名 locked-test 被试在 Holm k=4 下，MDE 大概率 2–3pp。你已意识到，但我建议更激进——**Stage 0 先用历史逐被试 OOF 方差做一次正式功效模拟，若 MDE>2.5pp 就果断加第二个迁移任务分担功效**，不要赌 MI 一个任务。
2. **降级规则**：你已写"所有臂等比例降 B_target"，我补充一个约束——**降预算后必须重算 max_steps 并重跑 LR 短跑确认 LR 仍落在网格内**，因为 B 变了最优 LR 可能漂移。
3. **Hydra 降级为纯候补**：`autocast(enabled=False)` 的 fp32 段吞吐在 bf16 主干上是**未测量风险**，且 Hydra 的 mixer 预算"削回 4H²"需要改 gate 结构（新代码+新混杂）。我建议第一批**只做 A/B/C 三族 5 臂**，Hydra 完全不进 Stage 1，等主族结果出来再决定——避免为它浪费 Stage 1 微基准时间。

---

## 五、待你裁决的决策点（按优先级）

| # | 决策点 | 我的建议 | 影响 |
|---|---|---|---|
| **D1** | **算力路径**：蹭 pause（不可行，见地雷1）/ 另开实例 / 与29M分时 | **另开独立租用实例**。6天期限+22.5独占小时，蹭 pause 数学上不成立；分时会拖慢 29M（违反硬约束） | 决定整个实验能否在期限内完成 |
| **D2** | **臂清单**：5臂（A/B/C三族）是否含 Hydra | **剔除 Hydra**，第一批只跑 `[t,s]`、`[conv_t,s]`、`[f]×12`、`[p]×12`、LUNA 共5臂 | 减少 Stage1 风险 |
| **D3** | **conv 臂参数口径**：depthwise +0.3% 披露 vs 写全连接新层 | **depthwise 如实披露 +0.3%**，不为其写新代码 | 避免新代码混杂 |
| **D4** | **预算 B**：1B tokens 是否在 6 天+独立实例下可行 | 独立实例 4 卡约 22.5 独占小时跑 15 run，**可行**；若蹭 pause 则必须砍到 3 臂或降 B 至 500M | 与 D1 耦合 |

---

## 六、一句话收敛

你的方案**方法论扎实、可执行**，真正的拦路虎不是统计或代码，而是**排期算术**：蹭 29M pause 窗口在数学上装不下 22.5 独占小时，**必须先裁决算力路径（D1）**——我的明确建议是另开独立实例，把 29M 的 4 卡完全留给正式训练。其余只需按第四节三处修正收紧，即可进 Stage 0。

---
*本次归档不裁决 D1–D4，不启动 Stage 0–2。*

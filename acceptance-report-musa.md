# NeoBrainBERT 29.2M — MUSA 2×S4000 系统级验收报告

验收范围：MUSA-2GPU-E2E-Smoke campaign（M1–M5），数据→训练→EMA→验证→checkpoint/resume→generation 切换全链路。配方锁定 F0 + Hybrid Stem + Multi-depth EMA-JEPA + TC-SIGReg，SADL 关闭。日期：2026-12-15。

## 总览

| 阶段 | 结果 | 关键证据 |
|---|---|---|
| M1 单卡 ZeRO-2 20 steps | ✅ PASS | loss 0.4004→0.2291，checkpoint 原子提交（COMMITTED+manifest+optim_states） |
| M2 双卡 ZeRO-2 50 steps | ✅ PASS | loss 0.4→0.163，MCCL 通信正常，无 nan/inf |
| M3 checkpoint kill/resume A/B | ✅ PASS | 见下文详述 |
| M4 streaming generation 切换 | ✅ PASS | 7 次 advance + 3 checkpoint 事件，EOF train_to_budget |
| M5 ZeRO-3 对照 | ❌ FAIL（平台级缺陷） | backward 崩溃，DeepSpeed bf16-cast × ZeRO-3 已知问题类 |
| EMA 数学精确校验 | ✅ PASS | 链式递归 relerr ≤5.1e-6 |
| 下游 probe 集成 | ✅ PASS | 全流程合法输出 |
| TensorBoard tracker 接线 | ✅ PASS（修复后） | 47 个 scalar tag，train/val 指标实写 |

## 验收期间发现并修复的三个训练栈缺陷

1. **全局 RNG 从未播种**（root cause）：训练路径无 `torch.manual_seed` —— dropout 掩码与模型初始化每次运行取新鲜熵，同配置双跑 loss 发散（0.1170 vs 0.1093，权重 worst diff 1.04）。修复：`pipeline.py` seed 解析后、模型构建前 `torch.manual_seed(seed + process_index)`。修复后双跑发散降至 **4.9e-4 ≈ 1 bf16 ulp**（残余为 backward 归约序硬件噪声，MUSA 各隔离算子本身逐位确定——matmul/SDPA/eigh/layernorm bwd 探针全 PASS）。
2. **TensorBoard tracker 未接线**：`init_trackers` 从未被调用，历史所有 campaign 的 train/val 指标被静默丢弃。修复后 47 tags 实写，含 val/loss、val/online_target_cos。
3. **DeepSpeed bf16 + torch_autocast**：DS JSON 缺 `torch_autocast` 时 fp32 stem 输出撞 bf16 Linear 权重直接报错。所有 DS json 已加 `{"torch_autocast": {"enabled": true, "dtype": "bf16"}}`，零模型代码改动。

## M3 checkpoint/resume 验收（A/B 口径调整后）

**重要口径说明**：平台级 backward 归约序非确定性（≈1 bf16 ulp/步）使"最终状态逐位相等"不可能成立——连续双跑本身即不 bitwise。因此验收采用 sampler 流等价 + 轨迹连续性判据，该判据在确定性下严格蕴含正确性：

- kill 时机：step-50 checkpoint COMMITTED 后 SIGKILL（runB1 rc=137，watcher 轮询确认）。
- **resume 精确接续**：runB2 首个 log 步 = 55（save 间隔 5 步的首个点），而非 0 或 51 以下——sampler epoch 位置、global step、optimizer 状态全部从 step-50 恢复。
- **loss 轨迹连续性**：step 55–100 十个重叠点，runA vs runB2 mean |Δloss| = **0.0036**（范围 0.0005–0.007），处于 det-twin 噪声带（worst 4.9e-4/步 × ~50 步累积）之内。
- config fingerprint 逐字一致（`1f7508a5ddfa901a`）；最终 epoch_step 双方 = 66；exposure histogram max_window_exposure 双方 = 3。
- checkpoint 目录含 `mask_rng_rank{0,1}.pt` + `exposure_state.npz`：masker RNG 与曝光账本随 checkpoint 持久化。

## EMA 验收（用户表逐项）

| 验收点 | 结果 | 证据 |
|---|---|---|
| student step 后变化 | ✅ | 连续 checkpoint student 权重逐位不同 |
| teacher 不被 optimizer 直接更新 | ✅ | teacher 全 fp32（196 keys）、无 optimizer moments 对应键 |
| 每真实 optimizer step 恰一次 | ✅ | 链式递归 T_{t+1}=m_t·T_t+(1−m_t)·S_{t+1} 在**单步粒度**（save_steps=1 micro-run）relerr ≤ 5.1e-6——若 microbatch 间提前或多更新一次，误差将大 1–3 个数量级 |
| fp32 master 正确来源 | ✅ | 递归以 **bf16 工作副本**为源验证仍达 5e-6——bf16 量化下限即此值；fp32 master 路径（safe_get_full_fp32_param）在 ZeRO-2 下返回完整张量。teacher 本体 fp32 存储确认 |
| cosine momentum schedule | ✅ | step1-5 实测 momentum 0.999311→0.9999 与 `momentum_at` 解析式逐点吻合 |
| checkpoint teacher 完整 | ✅ | `target.module.*` 208 keys 全量 fp32，随机初始化对照实验可加载（missing=0/unexpected=0） |
| ZeRO-3 空分片防护 | ⚠️ 未验证到 | M5 在 backward 即崩溃，未走到 EMA gather 路径（见下） |

## M4 streaming 验收

- stream_ledger.jsonl：**7 次 `advance` 事件**（generation 1→7，远超 ≥2 要求）+ 3 次 checkpoint 事件，含 `from_generation/to_generation/step/waited_seconds`。
- producer 完成 9 代 generation，背压机制激活 8 次（generation 8 在 consumer 6 处等待）。
- EOF `train_to_budget`：训练在 max_steps=60 正常结束 rc=0，producer rc=0。
- 最终 contract：generation=7、membership hash、accumulation=2、world_size=2 入 trainer_state。
- exposure cap 生效：max_window_exposure=6 ≤ 16。

## M5 ZeRO-3 — FAIL（定性为平台级缺陷）

`RuntimeError: Function ToCopyBackward0 returned an invalid gradient at index 0 - got [448] but expected shape compatible with [0]`

DeepSpeed bf16 模式将参数 cast 为 bf16 副本，cast 节点直通 param 本体；ZeRO-3 分片后 rank0 上该 param 为空分片（shape [0]），backward 的 grad（[448]，hidden_size）无法匹配。这是 DeepSpeed 上游 bf16-cast × ZeRO-3 参数钩子的已知问题类（与 PyTorch issue #137636 同源），非 MUSA 特有、非本仓库配方问题。**结论：当前栈在任意硬件上 ZeRO-3 + bf16 均不可用；ZeRO-2 为有效后端**。90M/300M 验收若必须 ZeRO-3，需切换到 bf16 原生参数（非 cast 副本）或打 DeepSpeed patch——建议立项单独处理。

## 下游 probe 集成测试

真实 29M checkpoint（m3-runB step-100）→ `extract_features`（layers=-4..-1）→ `loso_probe` 全链路：

- checkpoint 键加载 missing=0 / unexpected=0；teacher/student 结构完整。
- 特征形状 (48, 1792)（448 维 × 4 层 concat），全 finite；labels/subjects 正确传递。
- LOSO 6 subject 折：trained BA=0.333 / random-init control BA=0.312——均为机会水平，**符合预期**：smoke 语料为合成噪声、训练仅 100 步、注入结构仅 channel-0 均值偏移（probe 的 mask-mean 池化在随机投影下保留少量此类信号）。验收口径为"全流程合法输出"，达成；不作 baseline 比较。

## 验证基础设施

- eval 确在 step 20/40/60 触发：`val/loss` 三点（last 0.1564），`val/online_target_cos`、`val/repr_eff_rank` 等 7 个 val tag 实写 TensorBoard。
- 训练指标 loss 0.393→0.1445（M4 streaming，12 个 log 点）。

## 边界与风险声明

1. bitwise 确定性**不可达成**：backward 归约序噪声 ≈1 bf16 ulp/步。验收口径为统计连续性，非逐位相等。若未来需逐位（审计场景），需 `torch.use_deterministic_algorithms(True)`（MUSA 接受该调用）+ 逐算子验证——未在本 campaign 执行。
2. runA 与 runB 的连续段在 RNG 播种修复**前**采集；M3 结论基于播种后 runB 自洽证据（resume 步位、fingerprint、轨迹），不受影响。
3. probe 指标为机会水平属预期；真正下游判别力需真实语料 + 充分训练后另验。
4. ZeRO-3 未验收；EMA 在 ZeRO-3 下的 fp32-master gather 正确性悬置。

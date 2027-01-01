# NeoBrainBERT-29M v0.2 方案 B 监测与运维接手文档

> 适用对象：接管远程 `seeta-neobert` 上 **Option B（`v0.2-Safe` → `v0.2-Guard`, seed 42, `peak_lr=5e-4`, `11,000` steps）** 实时监测、里程碑核验、交接恢复与私有备份校验的 Agent。  
> 文档快照时间：**`2027-01-01 12:06:53 UTC+8`（`04:06:53 UTC`）** | 仓库 HEAD：`2a158c2`（`main`）

---

## 1. 任务目标、职责边界与硬性禁令

### 1.1 职责分工

| 角色 | 负责范围 |
|---|---|
| **监测 Agent（接手方）** | 跟踪 `v0.2-Safe` → `v0.2-Guard` 训练健康与进度；核验各里程碑（L1/L2/评估/预算）；重点审计 **Step `8,070` Cycle 0→1 切换**；核验 Safe→Guard 自动切换、Step-0 初始化 SHA-256 一致性与双臂私有备份证明；处理工程故障（优雅停机 / strict resume）；在 `500M / 1B / 1.5B / 2B / FINAL` 就绪时向用户与分析 Agent 汇报。 |
| **分析 Agent（原对话）** | 开展离线机制诊断（`W1/W2/W3` 权重与激活频谱、`D2a/D2b/D4/D5b` Gram 深度分解、下游冻结探针与 `native` vs `W_gamma` 分离分析）与科学结论综合；已取消本地定时轮询，不与监测 Agent 冲突。 |

### 1.2 硬性禁令（STRICT）

1. **禁止修改任何冻结文件/目录**：
   - `neobert/eeg/{model,block,stem,shards,checkpoint,streaming,milestones,pipeline}.py`
   - `neobert/scheduler/scheduler.py`
   - `conf/ablation_5m/*`
   - `checkpoints/NeoBrainBERT-29M-v0.1/`
   - `evaluation/protocol_v1/`
   - `evaluation/alignment_v2/reports/`
2. **禁止触碰旧私有仓库或任何公开仓库**：禁止写入/修改 `luyanaa/NeoBrainBERT-29M-v0-1-private`。`v0.2` 私有备份唯一目标为 **`luyanaa/NeoBrainBERT-29M-v0-2-private`**（`visibility=1`）。
3. **禁止泄露凭证与宿主机路径**：禁止打印、日志化或提交 ModelScope token；确保备份产物与报告中 `/root/` 路径泄露数为 `0`。
4. **禁止触碰无关 screen**：远程存在 `716549.ablation_fadvise`，严禁 kill 或干扰。
5. **禁止未经用户明确批准自动启动新实验**：不要启动已预备的 `unscaled`（`conf/v0_2_29m/pretrain_29m_v0_2_unscaled.yaml`）或 `seed=43`；决策权在用户。
6. **禁止因科学趋势中断训练**：`stem_pr` 下降、`stem_dc_share` 上升、`Guard loss > Safe loss`、中层 Gram 下降或开发集暂时回落均属研究观测对象，**只记录告警、绝不中止**（详见第 5 节）。
7. **禁止使用 `resume_ignore_fingerprint=true`**：所有恢复操作必须走 `strict_resume=true`。
8. **禁止提交无关本地大文件**：本地若同步 git，不要提交 `evaluation/v0_2_29m/frozen_corpus_capacity_audit.json`（21 MB）与 `uv.lock`。

---

## 2. 远程环境、租期、配方与路径总表

### 2.1 主机与运行进程

- **SSH 别名**：`ssh seeta-neobert`（`4 × MTT S4000 48 GiB`）
- **租期截止**：**`2027-01-05 19:30:41 UTC+8`**（接手快照时剩余约 **`103.4 小时`**）
- **远程代码目录**：`/root/NeoBERT_ablation_5m`
- **Git 远端 / 基线**：`origin = https://github.com/luyanaa/NeoBrainBERT.git`，分支 `main`，启动提交 `2a158c2`
- **在跑主 screen**：`37196.train_29m_v0_2_dual`（启动时间 `2027-01-01 11:48:43 UTC+8` / `03:48:43 UTC`）
  - 启动命令：`scripts/v0_2_29m/run_29m_v0_2_dual_seq.py --lr 0.0005 --max-steps 11000 --warmup-steps 990 --save-steps 500 --seed 42`
- **并行无关 screen（勿动）**：`716549.ablation_fadvise`
- **冻结训练语料**：`/root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499/corpus`
  - `116` 数据集、`4,798` shards、`1,389,450` windows、`view_gen0`、`cap=4`、无流式下载依赖
  - 容量审计结论：**PASS**（可达 `13,750 >= 12,101` 步，`eof_triggered=False`；均值约 `198,469` valid tok/step；11k 步累计约 `2.184B` valid / `1.531B` fresh = `70.1%`，**Cycle 0 结束于 step `8,070`**）

### 2.2 三臂配方对照（仅 Safe 与 Guard 在运行）

共享参数（`Safe` / `Guard` / 预备 `Unscaled` 一致）：
- Backbone：29.2M `[t, s] × 6` TS Transformer（`hidden_size=448`, `num_hidden_layers=12`, `num_attention_heads=7`, `intermediate_size=1792`, `patch_len=128`, `stem_type=hybrid`, `qk_norm=true`, `layer_scale_init=0.1`, `use_spd=false`, `bf16`）
- 优化与调度：`peak_lr=5e-4`、`betas=[0.9, 0.95]`、`weight_decay=0.05`、`grad_accum=2`、`grad_clip=1.0`、`warmup_steps=990`（注意：YAML 默认 `1000`，由启动 CLI 覆盖为 `990`，即 `11,000` 的 `9.0%`）、`decay_steps=11000`、`max_steps=11000`、`final_ratio=0.1`
- 检查点与诊断：`save_steps=500`、`max_checkpoints=32`（硬性要求 `>= ceil(max_steps/save_steps)+4 = 26`，防止滚动 GC 释放 `exact_resume` snapshot pin）、`eval_interval=500`、`eval_max_batches=50`、`log_interval=20`、`update_norm_interval=100`、`strict_resume=true`、`step_telemetry=true`、`seed=42`、`data_seed=42`、`augment_seed=42`
- L1 阈值（`trigger_on: [total]`，前缀 `T29V2`）：`0, 10M, 30M, 50M, 100M, 200M, ..., 2200M, 2400M, 2600M` 及 `FINAL`

| 变体 | 状态 | `stem_linear_lr_scale` | `stem_conv_lr_scale` | `stem_spectral_lr_scale` | Masking |
|---|---|---|---|---|---|
| **`safe`** | **运行中（第 1 臂）** | `0.25` | `1.0` | `0.5` | 原始 span（`guard_span_prob=0.0`, `long_span_prob=0.0`） |
| **`guard`** | **队列中（Safe 完成后自动启动）** | `0.25` | `1.0` | `0.5` | `70/20/10` 混合（`guard_span_prob=0.20`, `long_span_prob=0.10`, `long_span_choices=[6,7,8]`, `guard_gap_width=1`） |
| `unscaled` | 仅预备（**勿启动**） | `1.0` | `1.0` | `1.0` | 原始 span（`conf/v0_2_29m/pretrain_29m_v0_2_unscaled.yaml`） |

### 2.3 远程关键路径表（`<variant>` ∈ `{safe, guard}`）

| 用途 | 路径 / 名称 |
|---|---|
| 双臂顺序调度日志 | `/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/dual_runner.log` |
| 双臂汇总 JSON（两臂均完成后写入） | `/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/dual_run_summary.json` |
| 单臂训练日志 | `/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/<variant>/train.log` |
| 单臂运行目录（L2 / `latest_checkpoint` / `step_telemetry.jsonl` / `stop_requested.json`） | `/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/<variant>/run/` |
| GPU 监控（每 60s） | `/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/<variant>/gpu_monitor.jsonl` |
| 工程告警（只告警不中止） | `/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/<variant>/alerts.jsonl` |
| 终端状态与三预算汇总 | `/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/<variant>/run_status.json` |
| Pinned L2（`1000M / 1500M / 2000M / FINAL` + manifest） | `/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/<variant>/pinned_l2/` |
| L1 里程碑归档（`T29V2_000000M` .. `T29V2_*_FINAL`） | `/root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_<variant>/` |
| 后台备份 screen | `backup_29m_v0_2_<variant>_s42` |
| 后台备份日志 | `/root/autodl-tmp/NeoBERT_archive/backup_29m_v0_2_<variant>_s42.log` |
| 备份验证证明 JSON | `/root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_<variant>_backup_proof.json` |
| ModelScope 私有仓库前缀 | `luyanaa/NeoBrainBERT-29M-v0-2-private` → `v0.2/<variant>_s42` |

> 存储参考：单个 L2 约 `633.2 MiB`（`0.62 GB`），`max_checkpoints=32` 单臂上限约 `19.79 GB`；双臂 L1+L2 合计约 `42 GB`，当前 `/root/autodl-tmp` 可用约 **`389 GB`**。

---

## 3. 接手基线快照与里程碑 ETA

### 3.1 接手时刻实测基线（`2027-01-01 12:06:53 UTC+8` / `04:06:53 UTC`）

- **当前臂 / 进度**：`v0.2-Safe` **`step 340 / 11000`**（`3.1%`，`epoch=0`，`epoch_step=679`）
- **速度与墙钟**：`wall_seconds_total=998.70s`（平均 **`~2.94 s/step`**），`gpu_hours_total=1.1097`
- **三预算实测**：
  - `valid_tokens` = **`63,590,670`**（`fresh_valid_tokens = 63,086,520`，fresh 占比 `99.21%`）
  - `global_effective_target_tokens_total` = **`26,583,329`**（interval 均值 `83,829.9` 全局/步；`rank0_step=21,806`；`rank0_last_microbatch=10,699`）
  - `gpu_hours_total` = **`1.1097`**
- **训练指标**：
  - `train.log`（20-step 均值）：`loss=0.2629`, `jepa=0.2624`, `vicreg=0.0000`, `sigreg=0.0091`, `eff_rank=133.0`, `std_min=0.599`, `gn=0.130`, `skip=0`, `tok/s=16,874`
  - `step_telemetry.jsonl`（step 340 当步）：`loss=0.2538`, `jepa_loss=0.2534`, `sigreg_loss=0.0088`
- **六组 LR（精确符合 `0.25 / 1.0 / 0.5`）**：
  - `encoder_decay / head_decay / no_decay / stem_conv_decay` = `1.71245e-4`
  - `stem_linear_decay` = `4.281125e-5`（`0.25×`）
  - `stem_spectral_decay` = `8.56225e-5`（`0.5×`）
- **PatchStem 分支 RMS**：`stem_linear_rms=0.2408`, `stem_conv_rms=0.2127`, `stem_spectral_rms=0.1612`
- **硬件与告警（`elapsed_s=1080.5`）**：
  - GPU 0–3 显存：`14,881 / 15,185 / 15,184 / 14,811 MiB`
  - GPU 0–3 利用率：`92% / 92% / 92% / 92%`
  - GPU 0–3 温度：`54 / 57 / 62 / 53 °C`
  - 磁盘可用：`388.47 GB`（`df -h`: `389G`）
  - `alerts.jsonl`：不存在（**`0` 告警**）
- **已导出 L1**：`T29V2_000000M`, `T29V2_000010M`, `T29V2_000030M`, `T29V2_000050M`
- **`pinned_l2/`**：空（首个固定阈值 `1000M` 约在 step `5,040`）

> 备注：warmup 阶段（`step < 990`）`loss` 从 `0.2289`（step 160）微升至 `0.2629`（step 340）属 LR 上升与 EMA momentum 攀升期的正常动态，不要误判异常。

### 3.2 预计里程碑 ETA（按 `3.0–3.5 s/step`、均值 `~198.5k` valid tok/step 估算）

| 臂 | 里程碑 | 约 Step | 关键核验点 | 预计时间（`UTC+8`） |
|---|---|---|---|---|
| **Safe** | 首个 Eval + L2 / `100M` | `500` / `~504` | 确认 `val/` 面板、`l2` `COMMITTED`、`T29V2_000100M`、无 skip | `2027-01-01 12:15–12:20` |
| **Safe** | `200M`（warmup 结束附近） | `990` / `~1,008` | 确认 6 组 LR 在 step 990 触达峰值 `5e-4 / 2.5e-4 / 1.25e-4` 并进入 cosine 衰减 | `2027-01-01 12:40–12:50` |
| **Safe** | **`500M`（离线诊断 #1）** | `~2,520` | 检查 `T29V2_000500M` 导出与 `stem_pr/dc/edge`；通知分析 Agent | `2027-01-01 13:55–14:20` |
| **Safe** | **`1B`（Pinned L2 #1 + 诊断 #2）** | `~5,040` | 确认 `pinned_l2/l2_1000M_step_*` + `pinned_l2_manifest.json`；通知分析 Agent | `2027-01-01 16:05–17:00` |
| **Safe** | **`1.5B`（Pinned L2 #2 + 诊断 #3）** | `~7,560` | 确认 `pinned_l2/l2_1500M_step_*`；通知分析 Agent | `2027-01-01 18:10–19:30` |
| **Safe** | **Cycle 0→1 边界审计** | **`8,070`** | **重点**：核验 `epoch` 翻转为 `1`、`fresh/valid` 趋势连续、数据加载无断流/报错 | `2027-01-01 18:35–20:00` |
| **Safe** | **`2B`（Pinned L2 #3 + 诊断 #4）** | `~10,080` | 确认 `pinned_l2/l2_2000M_step_*`；通知分析 Agent | `2027-01-01 20:15–21:45` |
| **Safe** | **`FINAL`（诊断 #5 + 自动切换）** | `11,000` | `run_status.json`=`COMPLETED`、`published_l2_final=true`、自动起 `backup_29m_v0_2_safe_s42` 与 **Guard** | `2027-01-01 21:00–22:45` |
| **Guard** | 启动 → `FINAL`（同上里程碑） | `0 → 11,000` | 额外核验 Guard 专属指标（见第 4 节）及 `step0_init_identical=true` | `2027-01-02 08:00–11:00` |

> Guard 完成后仍留有约 `79–82 小时` 租期缓冲，足够备份回读、离线分析与后续用户拍板的实验。

---

## 4. 指标来源映射与只读巡检命令

### 4.1 指标所在文件（切勿读错 Schema）

| 文件 | 关键字段与口径 |
|---|---|
| `train.log` | 每 20 步：`loss`, `jepa`, `sigreg`, `eff_rank`, `std_min`, `gn`, `skip`, `tok/s`；每 500 步：`val/` 验证面板与 L2 保存；导出时打印 `[milestone] exported T29V2_*`。 |
| `run/step_telemetry.jsonl` | 每 20 步、关键调度步及每 100 步：三预算（`valid_tokens`, `fresh_valid_tokens`, `global_effective_target_tokens_total`, `global_effective_target_tokens_per_step_interval`, `wall_seconds_total`, `gpu_hours_total`）、`lr_by_group`、`eff_wd_by_group`、`update_rel_norm_by_group`（每 100 步 FP32 `U_g(t)`）、`branch_rms`（`stem_{linear,conv,spectral}_rms`）、`jepa_loss_{orig,guard,long}`、`mask_metrics`（明确区分 **`rank0_last_microbatch_effective_target_tokens`** / **`rank0_step_effective_target_tokens`** / **`global_step_effective_target_tokens_interval_mean`**，以及 Guard 专属 `mode_sample_frac`, `mode_target_frac`, `guard_fallback_rate`, `guard_has_rows`, `guard_min_context_dist_{min,mean}`）。 |
| L1 `metrics.json`（及 TensorBoard） | **顶层** `valid_tokens`, `fresh_valid_tokens`, `step`；**`last_diagnostics`** 含 `stem_pr`, `stem_e_iso`, `stem_top1_energy`, `stem_dc_share`, `stem_mu_share`, `stem_beta_share`, `stem_edge_share`, `repr_eff_rank`, `repr_std_min`, `stem_{linear,conv,spectral}_rms`。（注：`stem_pr/dc/edge` **不在** `step_telemetry.jsonl` 中！） |
| L2 `trainer_state.json` | **严禁手工读顶层 `valid_tokens`！** 实际路径为 `exposure["valid_tokens"]`。统一用 `scripts/v0_2_29m/checkpoint_utils.py:read_l2_trainer_state(..., verify=True)` 读取。另含 `fresh_tokens_total`, `total_skipped_steps`, `effective_target_tokens_total`, `wall_seconds_total`, `stream_state`。 |
| `gpu_monitor.jsonl` / `alerts.jsonl` | 每 60s 记录 GPU 0–3 显存（MiB）、利用率（%）、温度（°C）及 `/root/autodl-tmp` 剩余 GB；告警只记录、不中止。 |

### 4.2 命令 1：一键健康与进度巡检（只读）

将 `<VARIANT>` 替换为 `safe` 或 `guard`：

```bash
ssh seeta-neobert 'VARIANT=safe; BASE=/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2; ARCH=/root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_${VARIANT}; \
echo "=== UTC ==="; date -u "+%Y-%m-%dT%H:%M:%SZ"; \
echo "=== SCREENS ==="; screen -ls; \
echo "=== DUAL RUNNER ==="; tail -n 10 ${BASE}/dual_runner.log 2>/dev/null || true; \
echo "=== TRAIN LOG ==="; tail -n 15 ${BASE}/${VARIANT}/train.log 2>/dev/null || true; \
echo "=== TELEMETRY (latest) ==="; python3 -c "import json,pathlib; p=pathlib.Path(\"${BASE}/${VARIANT}/run/step_telemetry.jsonl\"); \
lines=p.read_text().splitlines() if p.is_file() else []; \
r=json.loads(lines[-1]) if lines else {}; \
print(json.dumps({k:r.get(k) for k in [\"step\",\"epoch\",\"epoch_step\",\"valid_tokens\",\"fresh_valid_tokens\",\"global_effective_target_tokens_total\",\"global_effective_target_tokens_per_step_interval\",\"gpu_hours_total\",\"loss\",\"jepa_loss\",\"jepa_loss_orig\",\"jepa_loss_guard\",\"jepa_loss_long\",\"sigreg_loss\",\"lr_by_group\",\"branch_rms\",\"mask_metrics\"]}, indent=2))" 2>/dev/null || true; \
echo "=== GPU MONITOR ==="; tail -n 2 ${BASE}/${VARIANT}/gpu_monitor.jsonl 2>/dev/null || true; \
echo "=== ALERTS ==="; wc -l ${BASE}/${VARIANT}/alerts.jsonl 2>/dev/null || echo "0 alerts (no file)"; tail -n 10 ${BASE}/${VARIANT}/alerts.jsonl 2>/dev/null || true; \
echo "=== DISK ==="; df -h /root/autodl-tmp; \
echo "=== L1 BUNDLES ==="; ls -1 ${ARCH} 2>/dev/null | wc -l; ls -1 ${ARCH} 2>/dev/null | tail -n 8; \
echo "=== PINNED L2 ==="; ls -la ${BASE}/${VARIANT}/pinned_l2/ 2>/dev/null || true'
```

### 4.3 命令 2：深度核验 L2 `COMMITTED`、L1 `SHA256SUMS`、`stem_pr/dc/edge`、`U_g(t)` 与 `val/`

```bash
ssh seeta-neobert 'VARIANT=safe; cd /root/NeoBERT_ablation_5m && python3 -c "
import json, pathlib
from scripts.v0_2_29m.checkpoint_utils import read_l2_trainer_state, read_l1_metrics
v = \"${VARIANT}\"
base = pathlib.Path(f\"/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/{v}\")
arch = pathlib.Path(f\"/root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_{v}\")
latest = base / \"run/latest_checkpoint\"
if latest.exists():
    l2 = read_l2_trainer_state(latest.resolve(), verify=True)
    print(\"L2_VERIFIED:\", {k: l2[k] for k in [\"step\",\"valid_tokens\",\"fresh_tokens_total\",\"effective_target_tokens_total\",\"wall_seconds_total\",\"total_skipped_steps\",\"snapshot_pin_id\"]})
bundles = sorted(p for p in arch.glob(\"T29V2_*\") if p.is_dir())
if bundles:
    l1 = read_l1_metrics(bundles[-1], verify=True)
    d = l1[\"last_diagnostics\"]
    print(\"L1_VERIFIED:\", l1[\"milestone_label\"], \"step=\", l1[\"step\"], \"vt=\", l1[\"valid_tokens\"], \"fresh=\", l1[\"fresh_valid_tokens\"])
    print(\"L1_DIAG:\", {k: round(float(d[k]), 5) for k in [\"stem_pr\",\"stem_top1_energy\",\"stem_dc_share\",\"stem_edge_share\",\"repr_eff_rank\",\"repr_std_min\",\"stem_linear_rms\",\"stem_conv_rms\",\"stem_spectral_rms\"] if k in d})
tel = base / \"run/step_telemetry.jsonl\"
if tel.is_file():
    upds = [json.loads(x) for x in tel.read_text().splitlines() if x.strip()]
    upds = [r for r in upds if r.get(\"update_rel_norm_by_group\")]
    if upds:
        u = upds[-1]
        print(\"LAST_U_G step=\", u[\"step\"], u[\"update_rel_norm_by_group\"])
" && grep -E "\[eval\]|val/" /root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/${VARIANT}/train.log 2>/dev/null | tail -n 10 || true'
```

### 4.4 命令 3：Step `8,070` Cycle 0→1 边界审计

```bash
ssh seeta-neobert 'VARIANT=safe; python3 -c "
import json, pathlib
p = pathlib.Path(\"/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/${VARIANT}/run/step_telemetry.jsonl\")
rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
for r in rows:
    if 8000 <= r[\"step\"] <= 8200:
        vt = max(r[\"valid_tokens\"], 1)
        print(f\"step={r[\"step\"]} epoch={r[\"epoch\"]} epoch_step={r[\"epoch_step\"]} vt={r[\"valid_tokens\"]} fresh={r[\"fresh_valid_tokens\"]} fresh_ratio={r[\"fresh_valid_tokens\"]/vt:.4f} eff_tgt_int={r[\"global_effective_target_tokens_per_step_interval\"]:.1f} loss={r[\"loss\"]:.4f}\")
"'
```

Guard 运行期间额外确认 `mask_metrics` 接近 Pilot P3 预期：`mode_sample_frac ≈ [0.70, 0.20, 0.10]`、`guard_fallback_rate ≈ 0.0`（可接受小波动）、`guard_min_context_dist_min >= 2.0`、`jepa_loss_{orig,guard,long}` 均为有限正数。

---

## 5. 告警 vs 中止判据与关键运维注意

### 5.1 启动器内置工程阈值（仅写 `alerts.jsonl`，绝不自动杀进程）

- `STARTUP_GRACE_SECONDS = 1800`（30 分钟启动/恢复宽限期）
- `LOW_UTIL_ALERT_SECONDS = 600`（宽限期后连续 10 分钟最高 GPU 利用率 `< 5%`）
- `TEMP_ALERT_C = 85.0`（最高 GPU 温度 `>= 85°C`）
- `DISK_FREE_ALERT_GB = 40.0`（`/root/autodl-tmp` 可用 `< 40 GB`）
- `telemetry_nonfinite_loss`（遥测 `loss` 为 `NaN/Inf/None`）
- `l2_skipped_steps`（最新 L2 `total_skipped_steps` 增长）

### 5.2 ⚠️ 关键注意：Resume 期间 12–18 分钟 0% GPU 是正常现象

执行 `--resume` 时，`checkpoint.contract(verify=True)` 会在全部 4 个 rank 上对 `4,798` 个 shards（约 `180 GB`）执行 `verify_shard_corpus(..., deep=True)` 深度 SHA-256 校验。此阶段约耗时 **`12–18 分钟`**，表现为 **CPU ~100%、GPU 0%** 且 `train.log` 暂不输出新 step。**宽限 30 分钟内切勿误判为卡死并强杀进程！**

### 5.3 处置矩阵

| 类别 | 具体信号 | 处置 |
|---|---|---|
| **工程介入 / 升级** | 连续 `NaN/Inf` loss 或单区间重复 `skip > 0`（如 `>= 5` 次） | 保留现场日志与最新 L2，通知用户；必要时停机排查 |
| **工程介入 / 升级** | 持续 `temp >= 85°C`，或 30 分钟宽限期外 GPU `0%` 持续 `> 10 分钟` 且无 CPU 深度校验进程 | 检查 `mthreads-gmi`、进程状态、`ps aux`；确认挂死后汇报用户决定是否优雅重启 |
| **工程介入 / 升级** | 磁盘可用 `< 40 GB` | 检查 `/root/autodl-tmp` 大文件（**禁止**删在跑 L2/L1 或语料），通知用户清理历史暂存 |
| **工程介入 / 升级** | `guard_fallback_rate > 0.05` 持续或 `global_effective_target_tokens_per_step_interval == 0` | 监督塌缩风险，立即汇报用户 |
| **工程介入 / 升级** | L2 `COMMITTED` 校验失败、`DATA_EXHAUSTED`、或进程意外退出（`terminal_state == "FAILED"`） | 收集 `run_status.json` + `train.log` 末尾 100 行，按第 6 节流程处理 |
| **科学现象（勿中止）** | `stem_pr` 下降、`stem_dc_share` 上升、`stem_edge_share` 漂移 | **禁止中止**，记录数值并转交分析 Agent |
| **科学现象（勿中止）** | `Guard` 的 `jepa_loss` 高于 `Safe` | **预期现象**（guard 遮挡更难），禁止中止 |
| **科学现象（勿中止）** | 中层 Gram 相似度下降、下游开发集临时波动、warmup 期 loss 微升 | **禁止中止**，留待离线诊断分析 |

---

## 6. Safe → Guard 交接、优雅停机恢复与备份验证手册

### 6.1 自动交接流程（正常情况无需人工干预）

`scripts/v0_2_29m/run_29m_v0_2_dual_seq.py` 按严格顺序执行：
1. 运行 `safe` → 退出后校验 `safe/run_status.json`：`terminal_state == "COMPLETED"` 且 `published_l2_final == true`（否则直接抛 `RuntimeError`，不会启动 `guard`）。
2. 自动拉起后台限速备份 screen：`backup_29m_v0_2_safe_s42`（`nice -n 19 ionice -c 3`）上传 `l1_29m_v0_2_safe` + `safe/pinned_l2` → `luyanaa/NeoBrainBERT-29M-v0-2-private/v0.2/safe_s42`，并在完成后清理暂存。
3. 启动 `guard`（独立日志/L1/pinned_l2 目录，相同 `seed=42` 与数据顺序）。
4. `guard` 完成后同样校验 `COMPLETED` + `published_l2_final == true`，拉起 `backup_29m_v0_2_guard_s42` → `v0.2/guard_s42`。
5. 计算两臂 `T29V2_000000M/student.safetensors` SHA-256 并写入 `/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/dual_run_summary.json`（确认 **`step0_init_identical == true`**）。

### 6.2 手动优雅停机与 strict resume

若遇工程故障需人工停机（**不要直接 `kill -9`**，除非进程已无响应）：

```bash
# 1. 发送优雅停机请求（当前 step 完成后落盘 committed L2 并写 preempted.json）
ssh seeta-neobert 'touch /root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/<VARIANT>/run/stop_requested.json'

# 2. 等待 run_status.json 出现 terminal_state == "PREEMPTED" 且 screen 退出后，再做 strict resume
# （切勿传入 resume_ignore_fingerprint=true！）
ssh seeta-neobert 'screen -dmS resume_29m_v0_2_<VARIANT> bash -lc "cd /root/NeoBERT_ablation_5m && python3 -u scripts/v0_2_29m/run_29m_v0_2_main.py --variant <VARIANT> --lr 0.0005 --max-steps 11000 --warmup-steps 990 --save-steps 500 --seed 42 --logs-root /root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/<VARIANT> --arch-dir /root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_<VARIANT> --resume 2>&1 | tee -a /root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/resume_<VARIANT>.log"'
```

> 若在 `safe` 阶段中断了 `dual_seq`，则手动 resume `safe` 到达 `COMPLETED` + `published_l2_final == true` 后，需要手动触发 `safe` 备份并启动 `guard`：
> ```bash
> # safe 备份（独立后台）
> ssh seeta-neobert 'screen -dmS backup_29m_v0_2_safe_s42 bash -lc "cd /root/NeoBERT_ablation_5m && nice -n 19 ionice -c 3 python3 -u scripts/v0_2_29m/backup_29m_v0_2_private.py --arch-dir /root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_safe --pinned-l2-dir /root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/safe/pinned_l2 --prefix v0.2/safe_s42 --proof-path /root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_safe_backup_proof.json --cleanup-stage 2>&1 | tee /root/autodl-tmp/NeoBERT_archive/backup_29m_v0_2_safe_s42.log"'
> # 启动 guard（不含 --resume；仅当 guard 目录为空且 safe 已 COMPLETED）
> ssh seeta-neobert 'screen -dmS train_29m_v0_2_guard bash -lc "cd /root/NeoBERT_ablation_5m && python3 -u scripts/v0_2_29m/run_29m_v0_2_main.py --variant guard --lr 0.0005 --max-steps 11000 --warmup-steps 990 --save-steps 500 --seed 42 --logs-root /root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/guard --arch-dir /root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_guard 2>&1 | tee -a /root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/guard_runner.log"'
> ```
> 若 `guard` 已启动并完成，请同样对 `guard` 执行 `backup_29m_v0_2_private.py --prefix v0.2/guard_s42`。

### 6.3 备份证明与双臂完工验收清单

对每份 `/root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_{safe,guard}_backup_proof.json` 逐项核验：
- [ ] `repo_id == "luyanaa/NeoBrainBERT-29M-v0-2-private"`
- [ ] `previous_29m_v0_1_private_repo_untouched == true`
- [ ] `privacy_before_upload.visibility_value == 1` 且 `privacy_after_upload.visibility_value == 1`
- [ ] `anonymous_http.metadata` 与 `anonymous_http.tree` 均 ∈ `{401, 403, 404}`
- [ ] `stage_summary.root_path_leaks == 0`
- [ ] `stage_summary.pinned_l2.n_pinned_l2 == 4`（含 `l2_1000M_*`, `l2_1500M_*`, `l2_2000M_*`, `l2_FINAL`）
- [ ] `readback_verification.mismatches == 0`
- [ ] `readback_verification.parity.student` 与 `teacher_ema` 均为 `strict_load == true` 且 `forward_max_abs == 0.0`

对 `/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/dual_run_summary.json` 核验：
- [ ] `step0_init_identical == true`（`step0_init_sha256_safe == step0_init_sha256_guard`）
- [ ] 两臂 `status.terminal_state == "COMPLETED"` 且 `status.published_l2_final == true`
- [ ] 完整记录三预算对比表：`global_valid_token_draws`、`global_effective_target_token_draws`、`gpu_hours`

---

## 7. 推荐巡检节奏与汇报模板

### 7.1 巡检节点

1. **`~100M`（step `500–520`）**：首个 Eval + L2 + `T29V2_000100M` 验收
2. **`~200M`（step `1,000–1,050`）**：warmup 结束与峰值 LR 验收
3. **此后约每 `2 小时`**：覆盖 `500M`、`1B`、`1.5B`、**step `8,070` Cycle 0→1 边界**、`2B`、`FINAL`
4. **交接节点**：`Safe → Guard` 自动切换后立即检查一次；每份备份 screen 完成后核验 proof JSON

### 7.2 标准汇报模板（供回传用户 / 分析 Agent）

```markdown
- 时间（UTC+8）：... | 租期剩余：... h
- 当前臂 / 进度：<safe|guard> step X / 11000 (Y%) | ETA：...
- 三预算：valid_tokens=... (fresh=...%) | global_eff_tgt_total=... (interval_mean=.../step) | gpu_hours=...
- 损失与健康：loss=... jepa=... sigreg=... eff_rank=... std_min=... gn=... skip=... val/jepa=...
- 分支与 LR：lin_lr/conv_lr/spec_lr=... | rms(lin/conv/spec)=... | last U_g step=...
- 最新 L1 诊断（若新导出）：T29V2_XXXM | stem_pr=... top1=... dc=... edge=...
- Guard 专属（仅 guard）：mode_sample_frac=... fallback=... min_ctx_dist_min=... jepa(o/g/l)=...
- 硬件与告警：VRAM=... MiB | util=...% | temp=...°C | disk_free=... GB | alerts=...
- Pinned L2 / 备份状态：...
- 需分析 Agent 跟进的已就绪里程碑：[500M / 1B / 1.5B / 2B / FINAL]
```

> **禁止在未获用户批准前擅自启动 `unscaled` 或 `seed=43`；遇到第 5.3 节“工程介入”条件或两臂备份完成后，立即通知用户。**

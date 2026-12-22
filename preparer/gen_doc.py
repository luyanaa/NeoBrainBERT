#!/usr/bin/env python3
"""Generate EXECUTION_STATUS.md from datasets.json + batch_results.jsonl.

Re-run after every milestone:  python3 gen_doc.py
Static sections (pipeline description, cautions) are embedded here; status
tables are regenerated from live state each time.
"""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
DOC = WORK / "EXECUTION_STATUS.md"

# --- registration-gated rows from the user's table (not in datasets.json) ---
EXTRA_ROWS = [
    {"row": 3, "name": "TDBrain", "status": "register", "size_gb": 54.81,
     "url": "https://brainclinics.com/resources/tdbrain-dataset", "kind": "web", "id": "tdbrain",
     "note": "需 ORCID 登录+DUA；1274人/33ch/500Hz"},
    {"row": 6, "name": "Cuban Human Brain Mapping", "status": "register", "size_gb": 27,
     "url": "https://www.synapse.org/#!Synapse:syn22324937", "kind": "synapse", "id": "syn22324937",
     "note": "Synapse 免费账号；282人/64-120ch/200Hz"},
    {"row": 7, "name": "Latin American Brain Health", "status": "register", "size_gb": 30,
     "url": "https://www.synapse.org/#!Synapse:syn51549340", "kind": "synapse", "id": "syn51549340",
     "note": "Synapse 免费账号；BrainLat CC BY 4.0；780人全队列"},
    {"row": 17, "name": "HarMNqEEG", "status": "register", "size_gb": 0,
     "url": "https://www.synapse.org/#!Synapse:syn26712979", "kind": "synapse", "id": "syn26712979",
     "note": "仅跨谱张量+元数据，无原始波形 → 不适合预训练"},
    {"row": 33, "name": "WAY-EEG-GAL", "status": "register", "size_gb": 1.12,
     "url": "https://kaggle.com/datasets/ugocupcic/way-eeg-gal", "kind": "kaggle", "id": "way-eeg-gal",
     "note": "Kaggle 需账号；与 Grasp-and-Lift 为同一数据集"},
    {"row": 62, "name": "FACED", "status": "register", "size_gb": 31.4,
     "url": "https://www.synapse.org/#!Synapse:syn50614194", "kind": "synapse", "id": "syn50614194",
     "note": "🔒 Frozen held-out 评测集，禁入预训练"},
    {"row": 66, "name": "BCI-NER Challenge", "status": "register", "size_gb": 2,
     "url": "https://www.kaggle.com/competitions/inria-bci-challenge", "kind": "kaggle", "id": "bci-ner",
     "note": "Kaggle 竞赛规则；26人/56ch/512Hz"},
]

BATCH_ORDER = ["ds009198", "ds007020", "ds006036", "ds002721", "ds007526",
               "ds003751", "ds004504", "ds008875", "ds006465", "ds003774",
               "tdbrain",
               # round 2
               "ds002778", "ds003490", "ds007358", "ds008809", "ds003825",
               "ds005385", "ds004621", "ds005280", "ds007221"]

VERIFY_NOTES = {
    "openneuro": "✅ S3 匿名直下 200（path-style）",
    "zenodo": "✅ Zenodo API 200",
    "figshare": "✅ Figshare API 200",
    "figshare_collection": "✅ Figshare Collection API 200",
    "osf": "✅ OSF API 200",
    "physionet": "✅ PhysioNet RECORDS 200",
    "nemar": "✅ HTTP 206 可直下",
    "github": "✅ GitHub API 200",
    "wasabi": "✅ Wasabi S3 206（OpenBMI 需 session1/s1/ 前缀）",
    "dataverse": "✅ Dataverse API 206",
    "s3": "✅ fcp-indi S3 list 200",
    "bnci": "✅ 页面 200",
    "web": "✅ 页面 200",
    "synapse": "🟡 需免费账号",
    "kaggle": "🟡 需账号/同意规则",
}

GOVERNANCE = {
    "ds008768": "⛔ 作者暂停令（2026-10-02），勿用",
    "ds003061": "📦 已原样备份（本批不重复处理）",
    "ds002778": "📦 已原样备份",
    "ds008896": "✅ 已压缩入库（1383窗）",
    "ds008115": "✅ 已压缩入库（2029窗）",
    "auditory-eeg": "📦 已原样备份",
    "uci121": "📦 已原样备份",
    "nm000111": "🔒 Held-out 评测集（ISRUC），禁入预训练",
    "sleep-edfx": "🔒 Held-out 评测集，禁入预训练",
    "chbmit": "🔒 Held-out 评测集，禁入预训练",
    "siena-scalp-eeg": "🔒 Held-out 评测集，禁入预训练",
    "001-2014": "🔒 Held-out（BNCI2014_001），禁入预训练",
    "bidsleep-dataset": "⛔ 无 EEG 波形，排除",
    "esl-epfl/szcore": "⚠️ 基准框架而非数据集",
    "syn26712979": "⛔ 无原始波形",
    "syn50614194": "🔒 Held-out 评测集",
    "eegmmidb": "⚠️ 160Hz < 200Hz 门槛（Stage-2）",
    "ds006923": "⚠️ 128Hz < 200Hz 门槛",
    "ds007358": "⚠️ 128/256Hz 混合，部分低于门槛",
    "15900394": "⚠️ 8-12ch < 19ch（Stage-2）",
    "2547147": "⚠️ 19ch 临界（Stage-2）",
    "834976": "⚠️ 与 Upper Limb MI 为同一 Zenodo 记录（去重）",
    "ANS9Q1": "❌ 本环境 CloudFront 403",
    "jn859kj8079": "⚠️ 直接文件链 404，需从 PURL 页刮链",
}


def load_results():
    results = {}
    f = WORK / "batch_results.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                e = json.loads(line)
                results[e["ds"]] = e
            except Exception:
                pass
    return results


def ds_processing_state(ds_id, results):
    """Map an OpenNeuro ds id to its batch state."""
    if ds_id in results:
        e = results[ds_id]
        if e.get("status") == "ok":
            return (f"✅ 完成：{e.get('recordings')} 记录 / {e.get('windows')} 窗 / "
                    f"语料 {e.get('corpus_gb', 0):.2f}GB；原文件已删除")
        return f"❌ 失败：{e.get('status')}（镜像保留待查）"
    mirror = WORK / "mirrors" / ds_id
    stage = WORK / "mirrors_pre" / ds_id
    if mirror.exists():
        return "🔄 下载/处理中"
    if stage.exists():
        return "⏳ 预取中（流水线）"
    if ds_id in BATCH_ORDER:
        idx = BATCH_ORDER.index(ds_id)
        done = sum(1 for d in BATCH_ORDER[:idx] if d in results and results[d].get("status") == "ok")
        return f"⏳ 等待中（批次第 {idx+1} 位）" if done < idx else "🔄 即将处理"
    return "⏸ 未排入本批"


def fmt_size(gb):
    if gb is None:
        return "-"
    return f"{gb:,.1f} GB" if gb < 1000 else f"{gb/1000:,.2f} TB"


def tdbrain_state():
    f = WORK / "tdbrain" / "STATE"
    return f.read_text().strip() if f.exists() else ""


def build_list_table(datasets, results):
    rows = []
    for d in sorted(datasets, key=lambda x: x["row"]):
        ds_id = d["id"]
        verify = ("🟡 需注册" if d.get("status") == "register"
                  else VERIFY_NOTES.get(d["kind"], "?"))
        gov = GOVERNANCE.get(ds_id, "")
        if d["kind"] == "openneuro":
            proc = ds_processing_state(ds_id, results)
        elif ds_id == "tdbrain" and tdbrain_state():
            proc = tdbrain_state()
        elif d["status"] == "register":
            proc = "⏸ 需注册（本批不处理）"
        else:
            proc = "⏸ 未排入本批"
        note = d.get("note", "")
        rows.append(
            f"| {d['row']} | {d['name']} | {verify} | {fmt_size(d.get('size_gb'))} | "
            f"{gov} | {proc} | {note} |")
    return "\n".join(rows)


def build_batch_summary(results):
    lines = []
    total_windows = 0
    total_corpus = 0.0
    for ds in BATCH_ORDER:
        e = results.get(ds)
        if e and e.get("status") == "ok":
            total_windows += e.get("windows", 0)
            total_corpus += e.get("corpus_gb", 0)
            lines.append(
                f"| {ds} | ✅ | {e.get('recordings')} | {e.get('windows'):,} | "
                f"{e.get('raw_gb', 0):.2f} | {e.get('corpus_gb', 0):.2f} | "
                f"{', '.join(e.get('excluded_channels', [])) or '-'} | 已删除 |")
        elif e:
            lines.append(f"| {ds} | ❌ {e.get('status')} | - | - | {e.get('raw_gb', 0):.2f} | - | - | 保留 |")
        else:
            state = ds_processing_state(ds, results)
            lines.append(f"| {ds} | {state} | - | - | - | - | - | - |")
    lines.append(f"| **合计** | | | **{total_windows:,}** | | **{total_corpus:.2f}** | | |")
    return "\n".join(lines)


def disk_state():
    try:
        out = subprocess.check_output(["df", "-h", "/"], text=True).splitlines()[-1]
        free = out.split()[3]
        mem = subprocess.check_output(["free", "-h"], text=True).splitlines()[1]
        return f"根磁盘可用 {free}；{mem.split()[0]} 内存：已用 {mem.split()[2]} / 可用 {mem.split()[6]}"
    except Exception:
        return "未知"


STATIC_PIPELINE = """## 3. 代码 Pipeline 描述

### 3.1 压缩协议（NeoBrainBERT Layer-2，来源：`conf/eeg_sources.yaml` + `neobert/eeg/`）

| 环节 | 参数 |
|---|---|
| 带通滤波 | 零相位 4 阶 Butterworth SOS，0.5–45 Hz |
| 工频陷波 | 50 / 60 Hz，Q=30 |
| 重采样 | 多相抗混叠 resample_poly → **256 Hz** |
| 参考 | 仅单极导联做 CAR；双极导联不做；`reference_type` 显式记录 |
| 切窗 | **15 s 不重叠窗**（3840 采样/窗 @256Hz） |
| 窗级 QC | max\\|x\\|≤500 µV；std≥0.1 µV；常值比例≤0.20；有效通道比例≥0.50；有效通道数≥8 |
| 存储 | int16 分片（500 µV/32767 缩放），zstd 块压缩；通道数分桶 **B0≤24 / B1 25–36 / B2 37–64 / B3 65–128** |
| 划分 | 受试者级 train/val（val_fraction=0.05，稳定哈希），零受试者泄漏断言 |
| 门槛 | 原生 **≥19ch、≥200 Hz**、记录 ≥15 s；禁止 <19ch 插值到 19ch |
| 治理 | held-out 清单（bnci2014_001、tuab、tuev、faced、seed、isruc_sleep、sleep_edf、chb_mit、siena 等）自动排除 |

运行入口：`python -m neobert.eeg.ingest --config <Layer-1 YAML> --root <corpus_dir>`
输出：`shards/{train,val}/g0000/B*_NNNNN.bin` + `manifests/*.parquet` + `recordings.parquet` + `shard_index.parquet` + `splits.json` + `ingest_report.json`

### 3.2 本批次驱动器（`/home/debian/data/eeg_work/`）

- **`batch.py`** — 主批处理：S3 列举 → 镜像下载（断点续传、size 校验）→ 生成 Layer-1 YAML → 调用项目 ingest 子进程 → 严格校验 → 成功才删除原始镜像。遇失败立即停止整批，保留镜像待查。
- **`prefetch.py`** — 流水线预取：在 ingest（CPU 密集）进行时并行下载后续数据集镜像到 `mirrors_pre/`，完成后原子 rename 提升到 `mirrors/`；批处理的续传逻辑自动跳过已存在文件。磁盘护栏：可用 <45GB 或暂存 >60GB 时停止预取。
- **`stream_ingest.py` / `stream_queue.py`** — **50GB+ 大数据集流式模式**（用户要求）：复用项目原语 `enumerate_recordings`+`acquire_recording`（acquire.py，带 size/etag/md5 校验）+ `iter_mne_records` + `ingest_records` + `ShardWriter` + `verify_shard_corpus`，按**记录粒度**「抓取→处理→删除」：每次只下载一个 recording bundle（主文件+侧车，通常 5–100MB）， ingest 后立即删除原始文件。峰值原始占用≈单个 bundle，150GB 数据集也不会撑满磁盘。输出语料与镜像路径**字节格式一致**（同一 ShardWriter/协议配置）。前置 probe 采样最小文件发现未知电极名并预排除。`stream_queue.py` 等镜像批处理腾出 CPU 后依次流式处理队列，失败即停。
- **严格成功判定**：`rc==0 && status=="ok" && recordings>0 && windows>0 && errors==0 && verify_shard_corpus 的 windows 与报告一致`。（首版判定过宽，曾把 0 窗的空语料判为成功——已修复。）
- **自适应电极排除**：遇到 `unknown electrode names`（非 10-20 标准导联，如鼻咽电极 Pg1/Pg2）时，按项目自身"丢弃非标准导联、不伪造坐标"的策略加入 `exclude_channels` 重试（最多 3 轮），所有排除操作记录在 `batch_results.jsonl`。
- **去重规则**：镜像时排除 `derivatives/` 与 `sourcedata/` 目录（ds006465/ds004504/ds006036 存在字节级或近似重复版本；ds003774 的 sourcedata 为连续原始文件，与 12 个 run 切段内容重叠）。

### 3.3 环境

- venv：`/home/debian/data/eeg_work/venv`（torch 2.16 / mne 1.13 / scipy / pyarrow / boto3 / zstandard，aarch64）
- `PYTHONPATH=/home/debian/data/NeoBrainBERT`；`TMPDIR=/home/debian/data/eeg_work/tmp`
- ⚠️ **`/tmp` 是仅 5.9GB 的 tmpfs 且被其他租户占用 — 任何下载/安装都必须指向根磁盘目录**，否则必炸。
"""

STATIC_CAUTIONS = """## 4. 注意事项与已知问题

1. **磁盘**：根盘 196GB，其他租户共享。驱动器保留 ≥8GB 底线，预取器保留 ≥45GB；每个数据集"下载→压缩→校验→删原文件"串行闭环，峰值占用 = 单个镜像 + 增量语料。
2. **内存**：12GB RAM + 4GB swap，2 核。ingest 用 `chunk_seconds=600` 限制单块内存（128ch@1kHz 约 0.6GB/块 float64）；实测单进程峰值 <2GB。
3. **元数据勘误**（以实测为准，用户表部分条目不准确）：
   - ds009198（COVID-19）：实测 **19ch 标准 10-20**（表记 64ch），B0 桶；排除非标准导联 `Pg1`、`Pg2`、`25+`。
   - ds003751（DENS）：实测 **132ch@250Hz**（表记 128ch@512Hz），EGI E1–E129 共 129ch 入库；**上游 31/40 受试者 .fdt 截断损坏**（已隔离，仅 9 人入库）。
   - ds003774（MUSIN-G）总计 24.6GB（表记 10.1GB），含 sourcedata 连续文件；本批只取 BIDS run 切段。
   - ds006465（3M-CPSEED）：EDF 仅 ~4GB，其余为 .mat 导数文件（不采）。
   - TDBrain：zip 15.5GB、解压后 **19.56GB / 9215 文件**（表记 54.81GB）；BIDS **.bdf** 格式（项目 conf 假设 .vhdr）；EEGReference=linked mastoids → `reference_type: linked_ears`；2940 个 .bdf。
   - **通道数勘误**（以 recordings.parquet 实测为准）：ds006036 实为 19ch（表记 64ch）、ds004504 实为 19ch、ds003774 (MUSIN-G) 实为 EGI 129ch（表记 64ch）、ds007526 实为 60ch（表记 65ch）、ds009198 实为 19ch。均≥19ch 门槛（19 为边界值，合规）。
4. **治理红线**：ds008768 作者暂停令勿用；ISRUC/Sleep-EDF/CHB-MIT/Siena/BCI IV-2a/FACED/SEED 为 frozen held-out，绝不进入预训练语料；HarMNqEEG、BIDSleep 无原始 EEG 波形。
5. **本环境网络限制**：OpenNeuro S3 需 path-style（`s3.amazonaws.com/openneuro.org/<ds>/`），virtual-hosted 风格被墙；TDL Dataverse（TxState）CloudFront 403；Stanford NMED 直接文件链 404（需刮 PURL 页）。
6. **失败即停**：任何数据集校验失败都会停止整批并保留镜像，需人工介入后再继续（可传数据集 id 给 `batch.py` 单独重跑）。
7. **协议陷阱（经 TDBrain/ds006465 实战确认）**：源配置一旦设置 `exclude_channels`，`_pick_mne_channels` 将**跳过** `pick_types` 分支——后者本会按通道类型自动剔除 stim/EOG/ECG 通道。因此 stim 类型的 `Status` 通道必须显式加入 `exclude_channels`，否则残留并导致 writer 严格坐标解析拒绝整条记录（症状：读完全部文件但 0 窗写入）。非标准外周导联（如 TDBrain 的 VPVA/VNVB/HPHL/HNHR/Erbs/Mass）同样须显式排除。
"""

CHANGELOG_HEAD = """## 5. 更新日志

"""


def load_changelog():
    f = WORK / "changelog.jsonl"
    entries = []
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                entries.append(json.loads(line))
            except Exception:
                pass
    return entries


def running_processes():
    try:
        out = subprocess.check_output(["pgrep", "-af", "python|bash"],
                                      text=True).splitlines()
    except Exception:
        return "未知"
    names = []
    for line in out:
        if "pgrep" in line or "bash -c" in line or "gen_doc" in line:
            continue
        for key, label in [("batch.py", "batch.py"), ("prefetch.py", "prefetch.py"),
                           ("tdbrain_ingest.py", "tdbrain_ingest.py"),
                           ("watch_doc.py", "watch_doc.py"),
                           ("neobert.eeg.ingest", "neobert.eeg.ingest")]:
            if key in line and label not in names:
                names.append(label)
    return "、".join(f"`{n}`" for n in names) or "无"


def main():
    datasets = json.loads((WORK / "datasets.json").read_text())
    all_rows = datasets + EXTRA_ROWS
    results = load_results()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    done = [d for d in BATCH_ORDER if results.get(d, {}).get("status") == "ok"]
    total_windows = sum(results[d].get("windows", 0) for d in done)
    total_corpus = sum(results[d].get("corpus_gb", 0) for d in done)
    changelog = load_changelog()
    changelog_text = "\n".join(f"- {e['time']}：{e['text']}" for e in changelog) or "- （暂无）"

    doc = f"""# EEG 数据集下载与协议压缩 — 执行文档

> 生成时间：{now}（每个里程碑自动重生成；数据源：`datasets.json` + `batch_results.jsonl`）
> 重新生成：`python3 /home/debian/data/eeg_work/gen_doc.py`

## 1. 总览

- **范围**：第1批 10 个 OpenNeuro + TDBrain（已完成）；第2批 OpenNeuro 队列 + 多平台适配器（进行中）。串行"下载→协议压缩→校验→删除原文件"。
- **已完成**：{len(done)}/{len(BATCH_ORDER)} 个（{', '.join(done) if done else '无'}）
- **累计产出**：{total_windows:,} 窗，语料合计 {total_corpus:.2f} GB
- **当前资源**：{disk_state()}
- **运行中进程**：{running_processes()}
- **并行任务 — TDBrain**（用户提供直链+解压密码）：{tdbrain_state() or '未启动'}

### 本批处理明细

| 数据集 | 状态 | 记录数 | 窗数 | 原始 GB | 语料 GB | 排除导联 | 原文件 |
|---|---|---|---|---|---|---|---|
{build_batch_summary(results)}

## 2. 完整数据集清单与状态

图例：✅ 直下可驗 / 🟡 需注册 / ⛔ 治理排除 / 🔒 held-out 评测集 / 📦 已备份 / 🔄 处理中 / ⏳ 等待或预取

| 行 | 数据集 | 直链实测 | 大小 | 治理 | 下载/处理/清理状态 | 备注 |
|---|---|---|---|---|---|---|
{build_list_table(all_rows, results)}

{STATIC_PIPELINE}
{STATIC_CAUTIONS}
## 5. 更新日志

{changelog_text}"""
    DOC.write_text(doc)
    print(f"written {DOC} ({len(doc)} bytes)")


if __name__ == "__main__":
    main()

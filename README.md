<div align="center">

# LocalStudyAgent

**面向课程资料的本地优先智能体——基于小模型与云端协同的学习任务助手**

[![Version](https://img.shields.io/badge/version-v1.0-2563eb.svg)](https://github.com/Sj295/local-study-agent/releases)
[![Python](https://img.shields.io/badge/python-3.12-3776ab.svg)](pyproject.toml)
[![Package Manager](https://img.shields.io/badge/uv-frozen_lock-7c3aed.svg)](uv.lock)
[![Offline First](https://img.shields.io/badge/mode-offline--first-059669.svg)](configs/default.yaml)
[![Tests](https://img.shields.io/badge/pytest-71%2F71_passing-16a34a.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/code_license-MIT-f59e0b.svg)](pyproject.toml)

*2026 年秋季《大模型原理与技术》方向 08（自由选题）完整可复现课程项目*

[最终报告（Markdown）](reports/PR6_FINAL_REPORT.md) · [最终报告（PDF）](reports/SZ2616090-沈杰-08-Other-LocalStudyAgent.pdf) · [系统架构](docs/ARCHITECTURE.md) · [数据与许可](docs/DATA_AND_LICENSES.md) · [复现指南](docs/REPRODUCIBILITY.md)

</div>

---

## 项目简介与核心研究问题

**LocalStudyAgent** 面向单用户中文课程资料学习场景（Apple M1 Pro 16 GiB 笔记本电脑），构建了一套**离线优先、可追溯、受限工具、预算不可绕过**的本地/云端混合学习任务智能体系统。系统围绕单一核心研究问题展开六阶段真实迭代与严格对照实验：

> **核心研究问题**：在相同课程资料（30 份开源 PDF/MD/TXT）、相同任务与工具边界下，**受预算约束的云端升级机制能否提高本地小模型 Agent 的真实任务成功率？提高质量需要付出多少 API 调用、费用与等待时间？**

### 核心亮点（`v1.0` 最终版）

- **离线优先与完全可复现**：默认 `cloud_model.enabled=false`，无需任何 API 密钥即可完成安装、6 份跨格式样例导入、本地问答/多步 Agent、Markdown 安全导出、PR5 原始日志一键重算、配置哈希验签及全部 **71/71 离线自动化测试**（已通过零 `.env` 隔离干净虚拟环境全流程验证）。
- **显式有界状态机 + 五类白名单受限工具**：固定执行流（`received → planning → validating_plan → executing_tools → checking_evidence → generating → validating_result → checking_support → repairing → escalating → exporting → completed/insufficient_evidence/failed/cancelled`），硬上限 `max_steps=8`、`max_retries=1`、`max_model_calls=12`，原始课程资料只读绝不修改，安全导出严格锁定在 `runs/exports/`。
- **引用支持性校验器 `check_support` + 路由 v1 / v2**：使用本地 `qwen3:8b` 对关键“断言—引用分块”对执行结构化 NLI 核验，驱动路由 v2 新增 `v2_T4_support_unsupported` 与 `v2_T5_low_retrieval_confidence` 语义触发器（支持配置一键切换 `v1` / `v2`）。
- **不可绕过双层预算账本**：在构造 HTTP 客户端前即执行单任务 + 实验总预算预留，预算为 `¥0.00` 或关闭开关时 0 次外网请求；调用前预留最坏费用、响应后按实结算、超时按保守费用入账；云端仅接收当前步骤最多 6 个必要分块，严禁上传全库或泄露密钥。
- **零漂移冻结实验与 300 份输出人工盲评**：所有正式实验锁死 PR4 冻结配置哈希与 PR2 冻结 60 题测试集 SHA-256，全部 13 组原始日志、300 份匿名盲评明细（852 条断言）与 4 张高清图表均公开可离线重算。

---

## 核心实验结果（60 题冻结测试集 · 300 份输出人工盲评）

在统一本地主模型 `qwen3:8b`（Q4_K_M，固定 digest `500a1f06...`）、云端单一快照 `deepseek-v4.1-flash-1017`（价格表日期 `2026-12-08`）与 `BAAI/bge-small-zh-v1.5` 上，严格按 PR4 冻结配置一次性跑完 5 组主实验、3 项消融与 20 题第 2 遍重复稳定性测试（全部 13 组运行累计云端费用仅 **`¥1.607514`**）：

| 核心指标（60 题冻结测试集） | A：普通 RAG | B：纯本地 Agent | C-v1：路由 v1 | **C-v2：路由 v2（主方案）** | D：云端参照 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 检索 `DocRecall_all` | 0.7485 | 0.9515 | 0.9515 | **0.9515** | 0.9576 |
| 程序严格约束通过率 | 56.7% (34/60) | 95.0% (57/60) | 95.0% (57/60) | **95.0% (57/60)** | 96.7% (58/60) |
| **人工盲评端到端成功率** | **16.7% (10/60)** | **45.0% (27/60)** | **45.0% (27/60)** | **55.0% (33/60)** | **63.3% (38/60)** |
| 程序引用有效率 | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% |
| **人工盲评引用支持率** | **47.4% (74/156)** | **58.5% (96/164)** | **58.5% (96/164)** | **76.6% (128/167)** | **95.0% (191/201)** |
| 云端升级率 / 总云端调用 | 0.0% / 0 | 0.0% / 0 | 0.0% / 0 | **25.0% (15/60) / 16** | 100.0% / 174 |
| 端到端中位 / P95 耗时 | 15.87 / 22.28 s | 70.36 / 93.75 s | 67.50 / 90.24 s | **80.05 / 161.32 s** | 7.41 / 9.54 s |
| **总 API 费用 / 均摊每题** | ¥0.00 / ¥0.00 | ¥0.00 / ¥0.00 | ¥0.00 / ¥0.00 | **¥0.1585 / ¥0.0026** | ¥0.9642 / ¥0.0161 |

> **关键实证结论**：
> 1. **多步受限 Agent（B）较单轮普通 RAG（A）端到端人工成功率近 3 倍提升**（`16.7% → 45.0%`，`+28.3 pp`）；消融一证明去除有界修复/重试会导致严格通过率骤降 `-15.0 pp`（5 例瞬时故障恢复 `5/5 → 0/5`）。
> 2. **表层结构路由 v1（C-v1）在冻结测试集触发 0 次（`0.0 pp` 提升），语义校验路由 v2（C-v2）净增 `+10.0 pp` 端到端成功率与 `+18.1 pp` 人工引用支持率（零退化）**：C-v2 仅消耗 D 组 **`16.4%` 的 API 费用**（节省 `83.6%` 费用与 `90.8%` 云端调用），取得 D 组 **`86.8%` 的人工端到端成功率**；代价是新增 171 次本地 `check_support` 调用，中位耗时 `+12.54 s`、P95 尾延迟 `+71.08 s`。
> 3. **诚实保留负结果根因**：即使纯云端 D 组也仅达 `63.3%` 端到端成功，盲评揭示高文档级召回（`95%+`）掩盖了纯向量检索在中英混合长章节中的**块级/小节级漏召回**；同时 672 条测试集校准表明本地 8B `check_support` 虽仅 `2.0%` 误报，但对隐蔽公式/常识扩写的召回率为 `35.4%`，证实自动校验不能替代人工引用核验。

<p align="center">
  <img src="reports/charts/pr5_main_success_and_citation.png" alt="60 题冻结测试集主实验成功率与引用支持率对比" width="88%" />
</p>
<p align="center">
  <img src="reports/charts/pr5_cost_latency_pareto.png" alt="端到端延迟与云端 API 总费用权衡" width="48%" />
  <img src="reports/charts/pr5_ablations_and_triggers.png" alt="三项消融实验与云端升级触发分布" width="48%" />
</p>

---

## 端到端交互 Demo 实机展示（Streamlit `v1.0`）

系统提供三页面本地透明工作台（**资料库 / 任务工作台 / 实验与调用记录**），默认完全本地离线运行，不展示或依赖模型私有推理链（`think=false`）。以下为 `v1.0` 全流程实机演示截图（1440×900）：

| 1. 多格式资料导入与 PDF 分页定位 | 2. 跨讲义本地 Agent 步骤与 `check_support` 校验 |
| :---: | :---: |
| <img src="reports/screenshots/pr6_demo_01_library.png" alt="资料库页面与 PDF 第1页分块定位" width="100%" /> | <img src="reports/screenshots/pr6_demo_02_crossdoc_steps.png" alt="跨讲义本地 Agent 步骤与支持性校验" width="100%" /> |
| *支持 PDF/MD/TXT 导入、SHA-256 去重、开源许可登记与逐页/段落定位* | *完全本地（¥0.00）7 步完成 3 份注意力讲义比较，`check_support` 3/3 通过* |

| 3. 结构化成果、安全导出与原文溯源 | 4. 混合路由 v2（`v2_T4`）实机云端升级与再校验 |
| :---: | :---: |
| <img src="reports/screenshots/pr6_demo_03_result_export_citations.png" alt="执行结果、Markdown 导出下载与原文引用证据" width="100%" /> | <img src="reports/screenshots/pr6_demo_04_hybrid_v2_escalation.png" alt="路由 v2 T4 语义升级至云端并经再校验完成" width="100%" /> |
| *一键下载 `runs/exports/task_*.md`，可展开逐条对照分块原文与相似度* | *触发 `v2_T4` 后仅上传 6 个必要分块（3,829 字），`¥0.006210` 完成再校验* |

| 5. 单任务预算 `¥0.00` 零网络硬拦截 | 6. 实验与调用记录（SQLite 持久化与费用账本） |
| :---: | :---: |
| <img src="reports/screenshots/pr6_demo_05_budget_zero_guard.png" alt="单任务预算 0.00 元零网络硬拦截" width="100%" /> | <img src="reports/screenshots/pr6_demo_06_logs_and_ledger.png" alt="实验与调用记录、会话预算账本与步骤轨迹" width="100%" /> |
| *预算置 `¥0.00` 时在网络层前直接阻断（0 片段上传、0 云端调用、¥0.00）* | *SQLite 持久记录任务轨迹、本地/云端调用数、Token、升级触发与费用账本* |

---

## 系统架构与单向依赖

```mermaid
flowchart TD
    UI["Streamlit 三页面界面 (app.py) / CLI (scripts/*.py)"] --> AGENT
    subgraph AGENT["控制、编排与路由层 (agent/)"]
        SM["LocalStudyAgent 显式状态机<br/>(local / hybrid / cloud)"]
        RT["RouterV1 / RouterV2<br/>(T1-T3 + T4/T5)"]
        SC["SupportChecker<br/>(check_support 本地 NLI)"]
        RAG["PlainRAGPipeline<br/>(普通 RAG 基线 A)"]
    end
    AGENT --> TOOLS["受限工具层 (tools/)<br/>白名单 5 工具 · 参数校验 · 安全导出 · 故障注入"]
    AGENT --> MODELS["模型适配层 (models/)<br/>OllamaAdapter (本地) · CloudOpenAIAdapter (百炼)"]
    AGENT --> RET["本地检索层 (retrieval/)<br/>BGEEmbedder · NumPy VectorIndex · Retriever"]
    MODELS --> BUDGET["不可绕过预算账本 (budget.py)<br/>单任务预留结算 · 实验总账本 · 超时保守入账"]
    RET --> STORE["持久化层 (storage/)<br/>SQLiteStore (documents / chunks / tasks / steps / events)"]
    INGEST["独立导入管道 (ingest/)<br/>PDF/MD/TXT 解析 · 扫描/乱码拒收 · 分词防截断"] --> RET
    INGEST --> STORE
    FREEZE["配置与数据集冻结验签 (freeze.py)<br/>env 无关静态哈希 · Prompt/测试集 SHA-256 锁定"] -.-> AGENT
```

详细模块接口与状态机流转图见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 快速开始与核心命令契约

### 1. 离线快速安装与运行（零 API 密钥，已通过隔离干净虚拟环境验证）

前置条件：macOS / Linux，Python `3.12`，[`uv`](https://docs.astral.sh/uv/)，以及本地 Ollama（固定量化模型 `qwen3:8b` Q4_K_M）。

```bash
# 1. 克隆仓库并按锁文件安装全部 78 个依赖包
git clone https://github.com/Sj295/local-study-agent.git
cd local-study-agent
uv sync --frozen

# 2. 启动本地 Ollama 服务（国内拉取 bge-small-zh-v1.5 可提前设置 HF_ENDPOINT=https://hf-mirror.com 与 HF_HUB_DISABLE_XET=1）
./scripts/start_local_model.sh

# 3. 环境、固定模型 digest 与冻结实验配置哈希自检（默认完全离线）
uv run python scripts/doctor.py
uv run python scripts/freeze_config.py --verify

# 4. 导入 6 份公开开放许可样例资料（PDF + Markdown + TXT，支持 SHA-256 去重）
uv run python scripts/ingest.py --input data/sample

# 5. 命令行运行纯本地多步 Agent（默认 --agent-mode local；可加 --check-support 或 --mode rag）
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"

# 6. 运行离线演示（故障恢复、路由 v1/v2 升级与 ¥0.00 预算硬拦截）
uv run python scripts/demo_pr2.py
uv run python scripts/demo_pr3.py --mock
uv run python scripts/demo_pr4.py --mock

# 7. 完全离线由 PR5 公开原始日志一键重算全部汇总指标与 4 张中文图表（零模型调用、零密钥）
uv run python scripts/eval_pr5.py --recompute --charts

# 8. 运行全部 71 项离线自动化测试
uv run pytest

# 9. 启动本地三页面 Streamlit 界面（默认完全本地模式）
uv run streamlit run app.py
```

### 2. 可选：启用云端协同与实机实验复现

复制 `.env.example` 为 `.env`（已被 `.gitignore` 忽略，**切勿提交真实密钥**）并填入阿里云百炼 `CLOUD_API_KEY`：

```bash
# 单次极小连通性探针（约 ¥0.000084）
uv run python scripts/doctor.py --check-cloud

# 命令行体验 hybrid 路由 v2 与 cloud 模式
uv run python scripts/ask.py --agent-mode hybrid --router-version v2 --query "根据注意力机制讲义编写 2 道练习题（含题干、答案、解析与来源）。"
uv run python scripts/demo_pr4.py

# 复现开发集评估（Group B / 故障恢复 / A-B-C-D / PR4 校验器与路由 v2 对比）
uv run python scripts/eval.py --config configs/eval.yaml --group b
uv run python scripts/eval.py --config configs/eval.yaml --group fault
uv run python scripts/eval.py --config configs/eval.yaml --group abcd-compare
uv run python scripts/eval.py --config configs/eval.yaml --group pr4-compare-only

# 从头复现 PR5 60 题冻结测试集主实验、三项消融与 20 题重复稳定性测试（支持断点续跑，总费用约 ¥1.61）
uv run python scripts/eval_pr5.py --run main-all
uv run python scripts/eval_pr5.py --run ablations-all
uv run python scripts/eval_pr5.py --run repeats-all
uv run python scripts/eval_pr5.py --posthoc-support
```

---

## 六阶段完整演进里程碑（`v0.1` → `v1.0`）

| 阶段 | 版本 Tag | 交付核心内容与关键里程碑 | 阶段文档 |
| :---: | :---: | --- | --- |
| **PR1** | [`v0.1`](https://github.com/Sj295/local-study-agent/tree/v0.1) | 工程骨架、`uv.lock`、30 份开源语料与乱码/扫描件 PDF 防护、20 题 4B/8B 基线、30 题开发集普通 RAG（A）基线（17 单测） | [PR1 阶段报告](reports/PR1_STAGE_REPORT.md) |
| **PR2** | [`v0.2`](https://github.com/Sj295/local-study-agent/tree/v0.2) | 显式状态机、4 类白名单受限工具、有界修复与故障重试（5/5）、安全导出、可取消 UI、A/B 开发集对比（29/30 vs 24/30）、**冻结 60 题测试集与 SHA-256**（43 单测） | [PR2 阶段报告](reports/PR2_STAGE_REPORT.md) |
| **PR3** | [`v0.3`](https://github.com/Sj295/local-study-agent/tree/v0.3) | 单一云端兼容 API（`deepseek-v4.1-flash-1017`，价格表 `2026-12-08`）、不可绕过预算账本、路由 v1（T1–T3）、三模式编排、5 例升级验证与 12 题 A/B/C/D 对比（57 单测） | [PR3 阶段报告](reports/PR3_STAGE_REPORT.md) |
| **PR4** | [`v0.4`](https://github.com/Sj295/local-study-agent/tree/v0.4) | 开发集全量错误审计（放弃 BM25、修 `dev_23` 意图）、`check_support`（100 条人工标注 F1 0.7353 / 0% 误报）、路由 v2（T4/T5）、两轮 30 题对比与**冻结 PR5 实验配置**（67 单测） | [PR4 阶段报告](reports/PR4_STAGE_REPORT.md) |
| **PR5** | [`v0.5`](https://github.com/Sj295/local-study-agent/tree/v0.5) | 零漂移 60 题冻结主实验（A/B/C-v1/C-v2/D）、三项消融、20 题重复测试、300 份输出人工盲评（852 断言）、672 条校验器分布外校准、6 例失败分析与 4 张图表（70 单测） | [PR5 阶段报告](reports/PR5_STAGE_REPORT.md) |
| **PR6** | [`v1.0`](https://github.com/Sj295/local-study-agent/tree/v1.0) | 功能冻结、全新隔离虚拟环境无密钥复现验证（修复无 `.env` 环境下冻结验签误报缺陷）、6 张宽屏端到端 UI Demo 截图、完整最终报告（MD + PDF）与课程最终提交（**71 单测**） | [最终报告（MD）](reports/PR6_FINAL_REPORT.md) · [PDF](reports/SZ2616090-沈杰-08-Other-LocalStudyAgent.pdf) |

---

## 项目目录与文档导航

```text
local-study-agent/
├── app.py                    # Streamlit 三页面本地透明界面（v1.0）
├── configs/                  # default / fast_4b / eval / eval_pr5 / frozen_pr5.yaml / frozen_experiment_manifest.json
├── src/local_study_agent/
│   ├── budget.py             # 不可绕过预算账本（单任务 + 实验总账本）
│   ├── freeze.py             # 静态配置、Prompt 与数据集防漂移哈希冻结/验签（环境无关）
│   ├── ingest/               # PDF/MD/TXT 解析、扫描件/乱码检测、分词防截断分块与去重
│   ├── retrieval/            # BGE 嵌入（支持卸载）、NumPy 余弦索引与检索器
│   ├── models/               # 本地 Ollama 与阿里云百炼 OpenAI 兼容适配器
│   ├── agent/                # 普通 RAG、check_support、路由 v1/v2 与显式状态机
│   ├── tools/                # 五类受限工具白名单、参数校验、故障注入与安全导出
│   ├── storage/              # SQLite 文档/分块/任务/步骤/事件持久化
│   └── evaluation/           # 20 题探测、PR1–PR4 开发集评测、PR5 60 题主实验/消融/盲评/图表
├── data/
│   ├── sample/               # 6 份跨格式公开样例（PDF/MD/TXT，克隆即用）
│   ├── corpus/               # 30 份开放许可中文大模型课程语料
│   └── manifests/            # 来源仓库、固定 commit、许可协议与 SHA-256 清单
├── benchmarks/               # 20 题探测、30 题开发集、100 条支持性标注、60 题冻结测试集（SHA-256 锁定）
├── scripts/                  # doctor / ingest / ask / demo_pr2..4 / freeze_config / eval / eval_pr5
├── tests/                    # 71 项 pytest 离线自动化测试（零密钥、零外网）
├── reports/                  # 最终报告（MD + PDF）、阶段报告（PR1–PR5）、PR5 全量原始日志、4 张图表、Demo 截图与复现验证记录
└── docs/                     # 架构说明、数据与许可、完整复现指南
```

### 重点文档索引

- **最终交付报告**：[最终实验报告（Markdown）](reports/PR6_FINAL_REPORT.md) ｜ [最终实验报告（排版 PDF）](reports/SZ2616090-沈杰-08-Other-LocalStudyAgent.pdf)
- **工程与复现文档**：[系统架构与路由说明](docs/ARCHITECTURE.md) ｜ [语料数据与许可声明](docs/DATA_AND_LICENSES.md) ｜ [完整复现指南与资源开销](docs/REPRODUCIBILITY.md) ｜ [PR6 干净环境复现日志](reports/pr6_clean_repro_verification.json)
- **可核查人工评估记录**：[PR4 100 条支持性人工标注审阅表](reports/PR4_SUPPORT_ANNOTATION_REVIEW.md) ｜ [PR5 300 份输出盲评明细表](reports/PR5_BLIND_GRADING_REVIEW.md) ｜ [PR5 全量汇总 JSON](reports/pr5/pr5_full_summary.json)

---

## 团队成员与许可协议

- **小组成员**：`SZ2616090 沈杰`（提交人）、`SZ2616089 韩越`、`SZ2616153 刘明浩`（三位成员整体贡献基本一致，详细分工见 [最终报告第 12 节](reports/PR6_FINAL_REPORT.md#12-贡献说明)）。
- **代码许可**：本项目全部源代码采用 [MIT License](pyproject.toml) 开源。
- **语料许可与致谢**：公开课程语料严格限定于明确开放许可的开源中文大模型教程与教材（`datawhalechina/happy-llm`、`datawhalechina/all-in-rag`、`datawhalechina/hello-agents`、`ZiwayZhao/LLM-Fundamentals-zh`，均采用 CC BY-NC-SA 4.0）及项目自编学习导引（CC BY 4.0），完整溯源与 SHA-256 见 [data/manifests/LICENSES_AND_ATTRIBUTION.md](data/manifests/LICENSES_AND_ATTRIBUTION.md)。

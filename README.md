# LocalStudyAgent

面向课程资料的本地优先学习助手（Local-First Study Materials Assistant）——基于本地小模型、可追溯检索增强生成（RAG）、受限工具调用与预算约束云端协同的课程研究项目。

> **当前版本：`v0.2`（PR2 阶段）**
> 在 PR1（`v0.1`）普通 RAG 对照组 A 的基础上，PR2 完成**纯本地多步学习任务 Agent（对照组 B）**、四类受限工具、显式状态机与有界错误修复、安全 Markdown 导出、界面实时进度与任务取消、A/B 开发集对比，以及**60 题冻结测试集（SHA-256 锁定）**。预算约束云端协同路由（对照组 C/D）将在 PR3 实现，当前云端开关默认关闭（云端调用 0 次）。

## 核心特性（v0.2）

- **离线优先与固定权重**：本地通过 Ollama 运行固定 digest 量化模型（主模型 `qwen3:8b` Q4_K_M，快速基线 `qwen3:4b` Q4_K_M）与本地 `BAAI/bge-small-zh-v1.5` 嵌入，无需任何 API 密钥即可运行导入、多步 Agent、导出、UI 与全部 43 项 `pytest` 单元测试。
- **多格式可追溯资料库**：支持文本型 PDF（逐页记录页码）、Markdown（保留标题层级与段落位置）、TXT 导入；内置 SHA-256 去重、空文档校验、扫描件/乱码 PDF 明确拒收、嵌入分词器防静默截断检查；原始资料只读访问绝不被修改。
- **显式状态机与受限工具（对照组 B）**：按 `received → planning → validating_plan → executing_tools → checking_evidence → generating → validating_result → repairing → exporting → completed/insufficient_evidence/failed/cancelled` 顺序推进；仅允许白名单四类工具（`search_documents`、`read_chunks`、`validate_result`、`export_markdown`），单任务硬上限 8 步、单步最多修复/重试 1 次、总模型调用上限 12 次。
- **多类结构化学习任务与安全导出**：支持事实问答、跨文档比较、复习提纲、练习题生成（题干/答案/解析/来源）、带天数约束复习计划与资料不足拒答；成果安全导出至 `runs/exports/`，严格拦截 `..` / 绝对路径越界。
- **可取消本地界面**：Streamlit 三页面界面支持在对照组 B（多步 Agent）与对照组 A（普通 RAG）间切换，展示状态机轨迹、工具执行步骤、故障恢复演练开关、Markdown 下载按钮与后台线程实时取消（点击“取消当前任务”立即停止后续模型与工具调用）。

## 快速开始

### 1. 环境准备（Python 3.12 + uv）

```bash
uv sync --frozen
```

若下载 `BAAI/bge-small-zh-v1.5` 需要国内镜像，可在运行前设置：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
```

### 2. 启动本地 Ollama 服务

```bash
./scripts/start_local_model.sh
```

### 3. 核心命令契约（完全离线）

```bash
# 环境与模型 digest 自检
uv run python scripts/doctor.py

# 导入公开开放许可的多格式样例资料（6 份：PDF + Markdown + TXT）
uv run python scripts/ingest.py --input data/sample

# 命令行执行任务（默认对照组 B 多步 Agent + Markdown 导出；可加 --mode rag 切换对照组 A）
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"

# 一键演示 3 类多步任务（跨文档比较/复习提纲/3道练习题）+ 1 例可重复故障重试恢复
uv run python scripts/demo_pr2.py

# 启动三页面本地界面（资料库 / 任务工作台 / 实验与调用记录）
uv run streamlit run app.py
```

### 4. 运行测试与离线评测

```bash
# 运行全部 43 项离线单元测试（含参数校验、路径越界、故障恢复、取消与冻结集 SHA-256 校验）
uv run pytest

# 复现 5 例工具故障注入与边界恢复专项验证
uv run python scripts/eval.py --config configs/eval.yaml --group fault

# 复现 30 题开发集对照组 B 评估并生成 A/B 对比汇总
uv run python scripts/eval.py --config configs/eval.yaml --group b

# 复现 PR1 检索扫参 + 对照组 A（普通 RAG）评估
uv run python scripts/eval.py --config configs/eval.yaml --group a
```

## 项目目录

```text
local-study-agent/
  app.py                    # Streamlit 三页面本地界面（支持实时步骤、导出下载与任务取消）
  configs/                  # 可切换配置文件（default / fast_4b / eval）
  src/local_study_agent/
    ingest/                 # PDF/MD/TXT 解析、扫描件/乱码检测、分块与去重导入
    retrieval/              # BGE 嵌入、NumPy 余弦索引与检索器
    models/                 # 统一模型适配器接口与本地 Ollama 实现
    agent/                  # 对照组 A（rag.py）与对照组 B 显式状态机（state_machine.py）
    tools/                  # 受限工具白名单、参数校验、故障注入与安全导出（executor.py）
    storage/                # SQLite 文档/分块/任务/步骤/事件持久化
    evaluation/             # 20 题探测、开发集 Group A/B 评测、A/B 对比与故障恢复验证
  data/
    sample/                 # 6 份跨格式公开样例（PDF/MD/TXT）
    corpus/                 # 30 份开放许可中文大模型课程语料
    manifests/              # 来源、许可、commit 与 SHA-256 清单
  benchmarks/               # 20 题模型探测、30 题开发集、60 题冻结测试集（SHA-256 锁定）与规范
  scripts/                  # doctor / ingest / ask / demo_pr2 / probe_20 / eval / fetch_corpus
  tests/                    # 43 项 pytest 离线自动化测试
  reports/                  # 阶段报告、A/B 对比与故障验证日志、UI 演示截图
  docs/                     # 架构与状态机说明、数据许可说明与复现指南
```

## 文档导航

- [系统架构、状态机与受限工具说明](docs/ARCHITECTURE.md)
- [语料来源、许可与测试集规范](docs/DATA_AND_LICENSES.md)
- [测试集规范与冻结哈希](benchmarks/TEST_SPEC.md)
- [完整复现指南与硬件资源记录](docs/REPRODUCIBILITY.md)
- [PR1 阶段报告](reports/PR1_STAGE_REPORT.md)
- [PR2 阶段报告](reports/PR2_STAGE_REPORT.md)

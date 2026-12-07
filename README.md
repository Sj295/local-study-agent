# LocalStudyAgent

面向课程资料的本地优先学习助手（Local-First Study Materials Assistant）——基于本地小模型、可追溯检索增强生成（RAG）与预算约束云端协同的课程研究项目。

> **当前版本：`v0.1`（PR1 阶段）**
> 本阶段交付工程骨架、本地模型基线（20 题探测与 Qwen3-4B/8B 对照）、多格式课程资料库（PDF / Markdown / TXT）、本地 BGE 向量检索与**对照组 A（普通单次 RAG）**。多步工具调用 Agent（对照组 B）与预算约束云端协同（对照组 C/D）将分别在 PR2 与 PR3 实现。

## 核心特性（v0.1）

- **离线优先**：所有本地推理通过 Ollama 运行固定 digest 的量化模型（主模型 `qwen3:8b` Q4_K_M，快速基线 `qwen3:4b` Q4_K_M），嵌入使用本地 `BAAI/bge-small-zh-v1.5`，无需任何 API 密钥即可运行全部核心流程。
- **多格式可追溯资料库**：支持文本型 PDF（逐页记录页码）、Markdown（保留标题层级与段落位置）、TXT 导入；内置 SHA-256 去重、空文档校验、**扫描件 PDF 明确拒收**，以及基于嵌入分词器的 token 长度防静默截断检查。
- **持久化索引与日志**：文档元数据、分块与运行事件持久化在 SQLite（`runs/library.db`），向量索引持久化为 NumPy 文件（`runs/index/`），程序重启后可直接复用。
- **对照组 A（普通 RAG）**：单次检索 + Pydantic 结构化生成，输出带稳定 `chunk_id` 的可定位原文引用，自动检测无效引用与长度截断，并在证据不足时显式拒答。
- **可切换配置**：通过 YAML 配置（`configs/default.yaml`、`configs/fast_4b.yaml`）切换模型与检索参数，日志与配置导出永不泄露密钥。

## 快速开始

### 1. 环境准备（Python 3.12 + uv）

```bash
uv sync --frozen
```

若下载 `BAAI/bge-small-zh-v1.5` 需要国内镜像，可在运行前设置：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### 2. 启动本地 Ollama 服务

确保本机已按 [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) 准备好 `qwen3:8b`（或 `qwen3:4b`）权重后启动服务：

```bash
./scripts/start_local_model.sh
```

### 3. 环境自检、样例导入与运行

```bash
# 检查 Python、硬件、Ollama 连通性与模型 digest
uv run python scripts/doctor.py

# 导入公开开放许可的多格式样例资料（6 份：PDF + Markdown + TXT）
uv run python scripts/ingest.py --input data/sample

# 命令行单次带来源问答（对照组 A：普通 RAG）
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"

# 启动三页面本地界面（资料库 / 任务工作台 / 实验与调用记录）
uv run streamlit run app.py
```

### 4. 运行测试与离线评测

```bash
# 运行全部单元测试（无需网络和 API 密钥）
uv run pytest

# 运行 20 题本地模型基线探测
uv run python scripts/probe_20.py --model qwen3:8b
uv run python scripts/probe_20.py --model qwen3:4b

# 运行开发集检索参数对照与对照组 A（30 题）评估
uv run python scripts/eval.py --config configs/eval.yaml
```

## 语料与开源许可

本仓库的课程语料来源于明确开放许可的权威开源教材与教程（固定上游 commit 并记录 SHA-256 哈希，详见 [data/manifests/LICENSES_AND_ATTRIBUTION.md](data/manifests/LICENSES_AND_ATTRIBUTION.md) 与 [data/manifests/corpus_manifest.json](data/manifests/corpus_manifest.json)）：

- `datawhalechina/happy-llm`（CC BY-NC-SA 4.0）
- `datawhalechina/all-in-rag`（CC BY-NC-SA 4.0）
- `datawhalechina/hello-agents`（CC BY-NC-SA 4.0）
- `ZiwayZhao/LLM-Fundamentals-zh`（CC BY-NC-SA 4.0，第 4、6、11、13 章文本型 PDF）
- `data/sample/course_study_guide_llm_core.txt`（项目自编纯文本导引，CC BY 4.0）

如需重新从上游固定 commit 拉取并核验全部 30 份正式语料：

```bash
uv run python scripts/fetch_corpus.py
```

## 项目目录

```text
local-study-agent/
  app.py                    # Streamlit 三页面本地界面
  configs/                  # 可切换配置文件（default / fast_4b / eval）
  src/local_study_agent/
    ingest/                 # PDF/MD/TXT 解析、扫描件检测、分块与去重导入
    retrieval/              # BGE 嵌入、NumPy 余弦索引与检索器
    models/                 # 统一模型适配器接口与本地 Ollama 实现
    agent/                  # 对照组 A（普通 RAG）；PR2 起加入状态机 Agent
    tools/                  # 受限工具白名单与 schema 定义
    storage/                # SQLite 文档/分块/任务/事件持久化
    evaluation/             # 20 题探测与开发集 RAG 评测框架
  data/
    sample/                 # 6 份跨格式公开样例（PDF/MD/TXT）
    corpus/                 # 29 份开放许可中文大模型课程语料
    manifests/              # 来源、许可、commit 与 SHA-256 清单
  benchmarks/               # 10 题 4B/8B 对照、20 题模型探测、30 题开发集与测试集规范
  scripts/                  # doctor / ingest / ask / probe_20 / eval / fetch_corpus
  tests/                    # pytest 自动化测试
  reports/                  # 本地模型测试、探测结果、开发集评测与阶段报告
  docs/                     # 架构说明、数据许可说明与复现指南
```

## 文档导航

- [系统架构与接口说明](docs/ARCHITECTURE.md)
- [语料来源、许可与测试集规范](docs/DATA_AND_LICENSES.md)
- [完整复现指南与硬件资源记录](docs/REPRODUCIBILITY.md)
- [PR1 阶段报告](reports/PR1_STAGE_REPORT.md)

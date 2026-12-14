# LocalStudyAgent

面向课程资料的本地优先学习助手（Local-First Study Materials Assistant）——基于本地小模型、可追溯检索增强生成（RAG）、受限工具调用与预算约束云端协同的课程研究项目。

> **当前版本：`v0.3`（PR3 阶段）**
> 在 PR1 普通 RAG（对照组 A）与 PR2 纯本地多步 Agent（对照组 B）基础上，PR3 接入单一 OpenAI 兼容云端模型适配器（阿里云百炼 `deepseek-v4.1-flash-1017`，固定价格表日期 `2026-12-08`）、不可绕过预算账本与路由 v1（T1/T2/T3 升级 + 云端输出再校验），完整支持 `local` / `hybrid` / `cloud` 三种 Agent 模式（对照组 B/C/D）。**默认配置保持完全离线（`cloud_model.enabled=false`），无需任何 API 密钥即可运行导入、本地任务、导出、UI 与全部 57 项单元测试。**

## 核心特性（v0.3）

- **离线优先与固定权重**：本地通过 Ollama 运行固定 digest 量化模型（主模型 `qwen3:8b` Q4_K_M，快速基线 `qwen3:4b` Q4_K_M）与本地 `BAAI/bge-small-zh-v1.5` 嵌入；云端默认关闭，仅在用户显式启用 `hybrid` / `cloud` 且预算允许时调用单一固定模型 `deepseek-v4.1-flash-1017`（`enable_thinking=false`）。
- **多格式可追溯资料库**：支持文本型 PDF（逐页记录页码）、Markdown（保留标题层级与段落位置）、TXT 导入；内置 SHA-256 去重、空文档校验、扫描件/乱码 PDF 明确拒收、嵌入分词器防静默截断检查；原始资料只读访问绝不被修改。
- **显式状态机与受限工具**：按 `received → planning → validating_plan → executing_tools → checking_evidence → generating → validating_result → repairing → escalating → exporting → completed/insufficient_evidence/failed/cancelled` 推进；仅允许白名单四类工具（`search_documents`、`read_chunks`、`validate_result`、`export_markdown`），单任务硬上限 8 步、单步最多修复/重试 1 次、总模型调用上限 12 次。
- **不可绕过预算账本与路由 v1（PR3）**：
  - 预算为 `¥0.00` 或云端开关关闭时，在网络层之前即拦截（0 次 HTTP 请求）；默认单任务最多 `2` 次云端调用（含重试）、单任务预算 `¥0.50`、实验总账本 `¥50.00`；调用前预留最坏费用、响应后结算实际用量、超时按保守预留费用入账且不盲目重试。
  - 路由 v1 仅针对本地修复后仍失败的可观察事件触发升级：`v1_T1_structured_output_invalid`（结构化输出非法）、`v1_T2_tool_call_or_arg_failed`（计划/工具非法）、`v1_T3_validation_failed`（引用/题量/天数校验不通过）。仅上传当前步骤必要片段（最多 6 块），绝不上传完整资料库；云端输出同样接受 `validate_result` 校验；资料不足与工具运行期故障绝不升级。
- **透明可控本地界面**：Streamlit 三页面界面默认 `完全本地（local）`，切换至 `hybrid` / `cloud` 时显式展示待上传资料范围、预算余额、升级触发原因、实际上传分块 ID、实时取消按钮、Markdown 下载及 SQLite 持久化费用账本。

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

### 3. 核心命令契约（完全离线，无需 API 密钥）

```bash
# 环境、模型 digest 与云端配置自检（默认离线不发云端请求）
uv run python scripts/doctor.py

# 导入公开开放许可的多格式样例资料（6 份：PDF + Markdown + TXT）
uv run python scripts/ingest.py --input data/sample

# 命令行执行任务（默认 --agent-mode local 纯本地对照组 B；可加 --mode rag 切换对照组 A）
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"

# PR2 四场景本地多步演示 + 故障重试恢复
uv run python scripts/demo_pr2.py

# PR3 离线模拟演练（零密钥验证本地独立完成、T3 升级、¥0.00 拦截与超时保守入账）
uv run python scripts/demo_pr3.py --mock

# 启动三页面本地界面（默认完全本地；侧边栏可显式切换 hybrid / cloud）
uv run streamlit run app.py

# 运行全部 57 项离线单元测试（含预算、路由 v1、模拟超时/500、冻结测试集 SHA-256 锁定）
uv run pytest
```

### 4. 可选：启用云端协同与复现 PR3 实机对比

复制 `.env.example` 为 `.env`（已被 `.gitignore` 忽略，切勿提交真实密钥）并填入 `CLOUD_API_KEY`（阿里云百炼 API Key）：

```bash
# 云端连通性探针（单次极小请求验证模型与计费）
uv run python scripts/doctor.py --check-cloud

# 命令行运行 hybrid（对照组 C）或 cloud（对照组 D）模式
uv run python scripts/ask.py --agent-mode hybrid --query "根据注意力机制讲义编写 2 道练习题"
uv run python scripts/ask.py --agent-mode cloud --query "缩放点积注意力为什么要除以根号 d_k？"

# 运行真实 API 版 PR3 四场景演示
uv run python scripts/demo_pr3.py

# 复现 5 例真实“本地 + 云端”路由 v1 升级与零预算拦截验证
uv run python scripts/eval.py --config configs/eval.yaml --group escalation

# 复现 12 题分层开发集 Group C / Group D 实测并生成 A/B/C/D 同题对比报告
uv run python scripts/eval.py --config configs/eval.yaml --group cd

# 复现 PR1/PR2 离线评估（Group A / Group B / 5 例工具故障恢复）
uv run python scripts/eval.py --config configs/eval.yaml --group fault
uv run python scripts/eval.py --config configs/eval.yaml --group b
```

## 项目目录

```text
local-study-agent/
  app.py                    # Streamlit 三页面本地界面（local/hybrid/cloud、上传范围提示、取消与费用日志）
  configs/                  # 可切换配置文件（default / fast_4b / eval）
  src/local_study_agent/
    budget.py               # 不可绕过预算账本（BudgetLedger / ExperimentBudgetLedger）
    ingest/                 # PDF/MD/TXT 解析、扫描件/乱码检测、分块与去重导入
    retrieval/              # BGE 嵌入、NumPy 余弦索引与检索器
    models/                 # 统一模型适配器、本地 Ollama 与阿里云百炼 OpenAI 兼容适配器（cloud.py）
    agent/                  # 普通 RAG（rag.py）、路由 v1（router.py）与三模式显式状态机（state_machine.py）
    tools/                  # 受限工具白名单、参数校验、故障注入与安全导出（executor.py）
    storage/                # SQLite 文档/分块/任务/步骤/事件持久化
    evaluation/             # 20 题探测、Group A/B/C/D 评测、A/B/C/D 对比、故障恢复与升级验证
  data/
    sample/                 # 6 份跨格式公开样例（PDF/MD/TXT）
    corpus/                 # 30 份开放许可中文大模型课程语料
    manifests/              # 来源、许可、commit 与 SHA-256 清单
  benchmarks/               # 20 题探测、30 题开发集、60 题冻结测试集（SHA-256 锁定）与规范
  scripts/                  # doctor / ingest / ask / demo_pr2 / demo_pr3 / probe_20 / eval / fetch_corpus
  tests/                    # 57 项 pytest 离线自动化测试
  reports/                  # 阶段报告（PR1–PR3）、A/B/C/D 对比与升级验证日志、UI 实机截图
  docs/                     # 架构与路由说明、数据许可说明与复现指南
```

## 文档导航

- [系统架构、状态机与路由 v1 说明](docs/ARCHITECTURE.md)
- [语料来源、许可与测试集规范](docs/DATA_AND_LICENSES.md)
- [测试集规范与冻结哈希](benchmarks/TEST_SPEC.md)
- [完整复现指南与资源开销说明](docs/REPRODUCIBILITY.md)
- [PR1 阶段报告](reports/PR1_STAGE_REPORT.md)
- [PR2 阶段报告](reports/PR2_STAGE_REPORT.md)
- [PR3 阶段报告](reports/PR3_STAGE_REPORT.md)

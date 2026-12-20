# LocalStudyAgent

面向课程资料的本地优先学习助手（Local-First Study Materials Assistant）——基于本地小模型、可追溯检索增强生成（RAG）、受限工具调用、引用支持性校验与预算约束云端协同的课程研究项目。

> **当前版本：`v0.5`（PR5 阶段）**
> 在 PR1–PR4 已交付的普通 RAG（A）、纯本地多步 Agent（B）、不可绕过预算账本 + 路由 v1（C-v1 / D）、本地引用支持性校验器 `check_support` + 路由 v2（C-v2）及冻结实验配置基础上，PR5 严格使用 PR4 冻结配置（SHA-256 `292b182f...`，全程零调参、零改 Prompt）在 60 题冻结测试集（SHA-256 `9b7ce738...`）上完成了 **A/B/C-v1/C-v2/D 五组主实验、三项消融（去修复 60 题 / 预算 0-1-2 20 题 / 路由 v1 vs v2 60 题）、20 题第 2 遍重复稳定性测试、300 份输出严格人工盲评与 6 例代表性失败案例分析**（全部 13 组实机实验累计云端调用 262 次、总费用仅 `¥1.607514`）。主方案 **C-v2** 相对纯本地 B / 路由 v1 将人工盲评端到端成功率提升 `+10.0 pp`（`45.0% → 55.0%`）、人工引用支持率提升 `+18.1 pp`（`58.5% → 76.6%`），以云端参照 D 仅 `16.4%` 的 API 费用（`¥0.1585` vs `¥0.9642`）获得其 `86.8%` 的端到端成功率。**默认配置保持完全离线（`cloud_model.enabled=false`），无需任何 API 密钥即可运行核心离线流程、PR5 原始日志重算与图表生成、配置哈希验签及全部 70 项离线单元测试。**

## 核心特性（v0.5）

- **离线优先与固定权重**：本地通过 Ollama 运行固定 digest 量化模型（主模型 `qwen3:8b` Q4_K_M，快速基线 `qwen3:4b` Q4_K_M）与本地 `BAAI/bge-small-zh-v1.5` 嵌入；云端默认关闭，仅在用户显式启用 `hybrid` / `cloud` 且预算允许时调用单一固定模型 `deepseek-v4.1-flash-1017`（`enable_thinking=false`）。
- **多格式可追溯资料库**：支持文本型 PDF（逐页记录页码）、Markdown（保留标题层级与段落位置）、TXT 导入；内置 SHA-256 去重、空文档校验、扫描件/乱码 PDF 明确拒收、嵌入分词器防静默截断检查；原始资料只读访问绝不被修改。
- **显式状态机与五类受限工具**：按 `received → planning → validating_plan → executing_tools → checking_evidence → generating → validating_result → checking_support → repairing → escalating → exporting → completed/insufficient_evidence/failed/cancelled` 推进；白名单五类受限工具（`search_documents`、`read_chunks`、`validate_result`、`check_support`、`export_markdown`），单任务硬上限 8 步、单步最多修复/重试 1 次、总模型调用上限 12 次。
- **引用支持性校验器 `check_support`（PR4）**：
  - 使用本地 `qwen3:8b` 对关键“断言—引用分块”对进行结构化 NLI 判定（`supported` / `unsupported` / `uncertain` + 简短理由），经 100 条开发集人工标注对比选定 `single` 模式（每任务最多 3 条断言，Unsupported Precision `0.8333` / Recall `0.6579` / F1 `0.7353`，`supported` 样本误报率 `0.0%`）。
  - 检出 `unsupported` 时优先执行一次本地有界改写/修复并复检，仍不支持时交由路由 v2 决策；自动校验仅作辅助过滤，严格区分于人工引用支持率。
- **不可绕过预算账本与路由 v1 / v2（PR3–PR4）**：
  - 预算为 `¥0.00` 或云端开关关闭时，在网络层之前即拦截（0 次 HTTP 请求）；默认单任务最多 `2` 次云端调用（含重试）、单任务预算 `¥0.50`、实验总账本 `¥50.00`；调用前预留最坏费用、响应后结算实际用量、超时按保守预留费用入账。
  - **路由 v1**：`v1_T1_structured_output_invalid`、`v1_T2_tool_call_or_arg_failed`、`v1_T3_validation_failed`。
  - **路由 v2（PR4）**：在 v1 基础上新增 `v2_T4_support_unsupported`（引用支持性校验修复后仍不支持）与 `v2_T5_low_retrieval_confidence`（确认非拒答的综合任务 `top1 < 0.65` 且改写检索后仍低）；通过 `cloud_model.router_version` 在 `v1`/`v2` 间一键切换，日志明确记录触发编号；预算硬约束对全部触发器一致生效；资料不足与工具运行期故障绝不升级。
- **冻结 PR5 实验配置与防漂移校验（PR4）**：`configs/frozen_pr5.yaml` 与 `configs/frozen_experiment_manifest.json` 锁定模型 digest、全部 Prompt 模板、检索/校验/路由阈值与 60 题冻结测试集 SHA-256，由 `scripts/freeze_config.py --verify` 与 `pytest` 自动验签。
- **透明可控本地界面**：Streamlit 三页面界面默认 `完全本地（local）`，支持在 `hybrid` 模式热切换路由 `v1` / `v2`、在 `local` 模式按需勾选 `check_support`，展示上传范围提示、预算余额、支持性校验明细表、实时取消按钮、Markdown 下载及 SQLite 持久化费用日志。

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
# 环境、模型 digest、check_support 与冻结 PR5 配置自检（默认离线不发云端请求）
uv run python scripts/doctor.py

# 校验 PR5 冻结实验配置、Prompt 与 60 题测试集哈希
uv run python scripts/freeze_config.py --verify

# 导入公开开放许可的多格式样例资料（6 份：PDF + Markdown + TXT）
uv run python scripts/ingest.py --input data/sample

# 命令行执行任务（默认 --agent-mode local 纯本地对照组 B；可加 --check-support 或 --mode rag）
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"

# PR2 / PR3 / PR4 离线演示（零密钥验证故障恢复、路由 v1/v2 升级与 ¥0.00 预算拦截）
uv run python scripts/demo_pr2.py
uv run python scripts/demo_pr3.py --mock
uv run python scripts/demo_pr4.py --mock

# 启动三页面本地界面（默认完全本地；侧边栏可显式切换 hybrid v1/v2 与 cloud）
uv run streamlit run app.py

# 离线由 PR5 公开原始日志确定性重算全部主实验/消融/重复性汇总表与 4 张中文图表（零模型调用、零密钥）
uv run python scripts/eval_pr5.py --recompute --charts

# 运行全部 70 项离线单元测试（含 PR5 冻结评测/盲评无泄露、check_support、路由 v2、预算账本与哈希锁）
uv run pytest
```

### 4. 可选：启用云端协同与复现 PR3 / PR4 实机评测

复制 `.env.example` 为 `.env`（已被 `.gitignore` 忽略，切勿提交真实密钥）并填入 `CLOUD_API_KEY`（阿里云百炼 API Key）：

```bash
# 云端连通性探针（单次极小请求验证模型与计费）
uv run python scripts/doctor.py --check-cloud

# 命令行运行 hybrid（路由 v1 或 v2）与 cloud 模式
uv run python scripts/ask.py --agent-mode hybrid --router-version v2 --query "根据注意力机制讲义编写 2 道练习题（含题干、答案、解析与来源）。"
uv run python scripts/ask.py --agent-mode cloud --query "缩放点积注意力为什么要除以根号 d_k？"

# 运行真实 API 版 PR4 四场景演示
uv run python scripts/demo_pr4.py

# 复现 PR4 100 条开发集“断言—引用”对 check_support 评测（纯本地 Ollama，¥0.00）
uv run python scripts/eval.py --config configs/eval.yaml --group support-eval

# 复现 PR4 5 例真实“本地 + 云端”路由 v2（T4/T5/零预算/拒答隔离/v1切换）验证
uv run python scripts/eval.py --config configs/eval.yaml --group router-v2-verify

# 复现 PR4 30 题开发集 B / C-v1 / C-v2 全量对比（或仅重算对比表 --group pr4-compare-only）
uv run python scripts/eval.py --config configs/eval.yaml --group pr4-all
uv run python scripts/eval.py --config configs/eval.yaml --group pr4-compare-only

# 复现 PR5 60 题冻结测试集主实验、三项消融、20 题重复测试与事后支持性校准（支持逐题断点续跑）
uv run python scripts/eval_pr5.py --run main-all
uv run python scripts/eval_pr5.py --run ablations-all
uv run python scripts/eval_pr5.py --run repeats-all
uv run python scripts/eval_pr5.py --posthoc-support

# 复现 PR1–PR3 离线/云端评估（Group A / B / 故障恢复 / 路由 v1 升级 / A-B-C-D 对比）
uv run python scripts/eval.py --config configs/eval.yaml --group b
uv run python scripts/eval.py --config configs/eval.yaml --group fault
uv run python scripts/eval.py --config configs/eval.yaml --group abcd-compare
```

## 项目目录

```text
local-study-agent/
  app.py                    # Streamlit 三页面本地界面（local/hybrid v1-v2/cloud、check_support 展示与费用日志）
  configs/                  # default / fast_4b / eval / eval_pr5 / frozen_pr5.yaml / frozen_experiment_manifest.json
  src/local_study_agent/
    budget.py               # 不可绕过预算账本（BudgetLedger / ExperimentBudgetLedger）
    freeze.py               # PR5 正式实验配置、Prompt 与数据集哈希冻结/验签模块
    ingest/                 # PDF/MD/TXT 解析、扫描件/乱码检测、分块与去重导入
    retrieval/              # BGE 嵌入、NumPy 余弦索引与检索器
    models/                 # 统一模型适配器、本地 Ollama 与阿里云百炼 OpenAI 兼容适配器（cloud.py）
    agent/                  # 普通 RAG、check_support（support_checker.py）、路由 v1/v2（router.py）与状态机
    tools/                  # 五类受限工具白名单、参数校验、故障注入与安全导出（executor.py）
    storage/                # SQLite 文档/分块/任务/步骤/事件持久化
    evaluation/             # 20 题探测、PR1–PR4 开发集评测、PR5 60 题冻结主实验/消融/盲评/图表生成
  data/
    sample/                 # 6 份跨格式公开样例（PDF/MD/TXT）
    corpus/                 # 30 份开放许可中文大模型课程语料
    manifests/              # 来源、许可、commit 与 SHA-256 清单
  benchmarks/               # 20 题探测、30 题开发集、100 条支持性人工标注集、60 题冻结测试集（SHA-256 锁定）
  scripts/                  # doctor / ingest / ask / demo_pr2..4 / freeze_config / probe_20 / eval / eval_pr5 / fetch_corpus
  tests/                    # 70 项 pytest 离线自动化测试
  reports/                  # 阶段报告（PR1–PR5）、PR5 全量原始日志（pr5/）、4 张结果图表（charts/）、300 份盲评审阅表与 UI 截图
  docs/                     # 架构与路由说明、数据许可说明与复现指南
```

## 文档导航

- [系统架构、状态机、check_support 与路由 v1/v2 说明](docs/ARCHITECTURE.md)
- [语料来源、许可与测试集规范](docs/DATA_AND_LICENSES.md)
- [测试集规范与冻结哈希](benchmarks/TEST_SPEC.md)
- [完整复现指南、冻结配置哈希与资源开销说明](docs/REPRODUCIBILITY.md)
- [PR1 阶段报告](reports/PR1_STAGE_REPORT.md)
- [PR2 阶段报告](reports/PR2_STAGE_REPORT.md)
- [PR3 阶段报告](reports/PR3_STAGE_REPORT.md)
- [PR4 阶段报告](reports/PR4_STAGE_REPORT.md)
- [PR4 100 条“断言—引用”人工核验审阅表](reports/PR4_SUPPORT_ANNOTATION_REVIEW.md)
- [PR5 阶段报告（60 题冻结主实验、三项消融、盲评与失败分析）](reports/PR5_STAGE_REPORT.md)
- [PR5 300 份输出人工盲评明细与复核表](reports/PR5_BLIND_GRADING_REVIEW.md)

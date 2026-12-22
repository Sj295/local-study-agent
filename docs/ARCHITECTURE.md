# 系统架构、状态机、受限工具与路由 v1/v2 说明（v1.0 / PR6 定稿）

本文档说明 LocalStudyAgent `v1.0` 的模块边界、单向依赖、显式状态机流转、五类受限工具白名单、`check_support` 引用支持性校验器、不可绕过预算账本、路由 v1/v2 升级策略，以及环境无关的配置冻结验签机制。

## 1. 六阶段功能演进与当前状态（`v1.0` 已功能冻结）

- **PR1（`v0.1`，已完成）**：工程骨架、本地模型基线（`qwen3:8b` / `qwen3:4b`）、PDF/MD/TXT 多格式资料库（含扫描件与乱码 PDF 防护）、本地 BGE 向量检索、SQLite + NumPy 持久化与**对照组 A（普通 RAG）**。
- **PR2（`v0.2`，已完成）**：实现**纯本地多步学习任务 Agent（对照组 B）**、四类受限工具、有界修复与瞬时故障重试、安全 Markdown 导出、可取消 Streamlit 界面与 60 题冻结测试集（SHA-256 锁定）。
- **PR3（`v0.3`，已完成）**：接入单一云端兼容 API 适配器（阿里云百炼 `deepseek-v4.1-flash-1017`，价格表日期 `2026-12-08`）、不可绕过双层预算账本与**路由 v1（T1/T2/T3）**，统一支持 `local`（对照组 B，默认离线）、`hybrid`（对照组 C）与 `cloud`（对照组 D）。
- **PR4（`v0.4`，已完成）**：完成 30 题开发集全量错误审计与 `dev_23` 意图优先级修复；新增白名单工具 `check_support`（本地结构化 NLI + 100 条真实人工标注评测）；实现**路由 v2**（新增 `v2_T4_support_unsupported` 与 `v2_T5_low_retrieval_confidence`，配置一键切换 `v1`/`v2`）；冻结 PR5 正式实验配置与哈希清单。
- **PR5（`v0.5`，已完成）**：零漂移执行 60 题冻结测试集 5 组主实验（A/B/C-v1/C-v2/D）、三项消融（去修复 60 题 / 预算 `0-1-2` 20 题 / 路由 v1 vs v2 60 题）、20 题第 2 遍重复稳定性测试、300 份输出去标识化人工盲评（852 条断言）、672 条测试集校验器分布外校准与 6 例全维度失败分析。
- **PR6（`v1.0`，最终定稿）**：严格功能冻结；在全新隔离目录与虚拟环境中完成无密钥全流程复现验证，发现并修复 `freeze.py` 在无 `.env` 环境下将运行期 `api_key_configured` 混入冻结哈希的复现阻断问题（通过 `config.load_static_config()` 实现环境无关验签，零改动冻结配置与核心逻辑，离线单测增至 71/71）；完成 6 张端到端 UI Demo 截图、最终报告（MD + PDF）与课程最终提交。

## 2. 架构分层与单向依赖

```text
Streamlit UI (app.py) / CLI Scripts (scripts/ask.py, demo_pr2..4.py, eval.py, eval_pr5.py, doctor.py, freeze_config.py)
                                    │
                                    ▼
                     agent/ (控制、编排、校验与路由层)
                      ├─ LocalStudyAgent (agent/state_machine.py)   <-- local(B) / hybrid(C-v1, C-v2) / cloud(D)
                      ├─ RouterV1 / RouterV2 (agent/router.py)      <-- PR3 T1-T3 + PR4 T4/T5（配置可切换）
                      ├─ SupportChecker (agent/support_checker.py)  <-- PR4 check_support（本地结构化 NLI）
                      └─ PlainRAGPipeline (agent/rag.py)            <-- PR1 普通 RAG 对照组 A
                        │                    │                     │
                        ▼                    ▼                     ▼
                tools/ (受限工具层)    models/ (模型适配层)    retrieval/ (本地检索层)
                 ├─ registry.py         ├─ base.py              ├─ BGEEmbedder (bge-small-zh-v1.5)
                 └─ executor.py         ├─ ollama.py (本地)     ├─ VectorIndex (NumPy 余弦检索)
                    ├─ search_documents └─ cloud.py (百炼兼容)  └─ Retriever
                    ├─ read_chunks             │                       │
                    ├─ validate_result         ▼                       ▼
                    ├─ check_support     budget.py (核心策略)   storage/ (SQLiteStore)
                    ├─ export_markdown   ├─ BudgetLedger        ├─ documents / chunks
                    └─ FaultInjector     └─ ExperimentBudgetLedger  └─ tasks / steps / run_events
  freeze.py (环境无关静态配置/Prompt/数据集冻结验签) ──► config.load_static_config() & agent/ & tools/
  ingest/ (独立导入管道: PDF/MD/TXT 解析、扫描件/乱码检测、分词器防截断分块) ──► retrieval/ & storage/
  evaluation/ (20 题探测、开发集评测、PR5 冻结主实验/消融/盲评/图表生成) ──► agent/ & storage/ & freeze.py
```

严格保持单向依赖：`retrieval/` 绝不反向导入 `ingest/`；`models/` 绝不反向导入 `agent/`（预算核心置于无上层依赖的 `budget.py`）；`tools/` 通过 `Retriever` 与注入的 `support_evaluator` 回调只读访问知识库，绝不修改原始课程文件。

## 3. 显式状态机、`check_support` 与路由 v1/v2（`LocalStudyAgent`）

```text
received (接收任务)
  │
  ▼
planning (结构化规划 AgentPlan：constrained_plan 优先于附属“自测题”字样，输出 1-3 个检索词与白名单计划)
  │  └─ JSON(T1) 或工具白名单(T2) 校验失败 ──► repairing (本地修复 1 次) ──► [hybrid: Router T1/T2 → escalating]
  ▼
executing_tools (本地顺序执行最多 3 轮 search_documents；瞬时故障有界重试 1 次；耗尽直接 failed，绝不升级云端)
  ▼
checking_evidence (工具结果驱动决策 EvidenceDecisionPayload)
  ├─ 相似度 < 0.35 或与主题完全无关 ──► insufficient_evidence (诚实拒答，绝不触发 T5 或云端升级)
  ├─ 遗漏子主题且尚有检索额度 ──► executing_tools (补充 search_documents)
  └─ 确认可答后 [仅 Router v2 + 综合任务且 top1 < 0.65]：
       └─ 本地查询改写 (QueryRewritePayload) + 补充检索 1 次
            ├─ 改写后 top1 >= 0.65 ──► 继续本地生成 (0 云端调用)
            └─ 改写后仍 < 0.65 ──► 标记 low_retrieval_triggered ──► [hybrid: Router v2 T5 评估预算]
  ▼
executing_tools (read_chunks 读取均衡完整分块，最多 8 块；云端升级最多发送前 6 块)
  ▼
generating (按任务类型选用专用 Schema 生成；若 v2 T5 已触发且预算允许则直接云端综合生成，拒绝则优雅回退本地)
  │  └─ JSON 解析失败 ──► repairing (本地 1 次) ──► [hybrid: Router T1 → escalating]
  ▼
validating_result (调用 validate_result 校验截断、引用存在性、题量/天数/来源数；保留有效正文+部分缺失补充说明)
  ├─ 未通过 ──► repairing (本地修复 1 次) ──► validating_result ──► [hybrid: Router T3 → escalating → 再校验]
  └─ 通过 ──► [若开启 check_support / Router v2]
                ▼
             checking_support (调用 check_support 逐条核验最多 3 条关键断言，single 模式本地 qwen3:8b)
                ├─ 全部 supported / uncertain ──► exporting ──► completed
                └─ 检出 unsupported ──► repairing (可选定向改写检索 + 本地支持性修复 1 次) ──► checking_support
                     ├─ 复检通过 ──► exporting ──► completed (0 云端调用)
                     └─ 仍不支持 ──► [hybrid Router v2: v2_T4_support_unsupported + BudgetLedger]
                          ├─ 允许升级 ──► escalating (≤6 块) ──► validate_result ──► checking_support ──► exporting
                          └─ 预算/开关拒绝 ──► 保留已过结构校验的本地结果与 support_check.passed=False ──► exporting
```

## 4. `check_support` 与路由 v1 / v2 触发器对照

| 触发编号 | 所属版本 | 触发条件 | 本地前置动作 | 预算/安全边界 |
| --- | :---: | --- | --- | --- |
| `v1_T1_structured_output_invalid` | v1 & v2 | 规划/生成结构化 JSON 解析失败 | 本地修复 1 次 | 遵循 `BudgetLedger` |
| `v1_T2_tool_call_or_arg_failed` | v1 & v2 | 规划含非白名单工具或非法参数 | 本地修复 1 次 | 规划升级 0 分块上传 |
| `v1_T3_validation_failed` | v1 & v2 | 引用 ID 不存在、题量/天数/来源不足或截断 | 本地修复 1 次并复检 | 云端输出必再过 `validate_result` |
| `v2_T4_support_unsupported` | **仅 v2** | `check_support` 判定存在 `unsupported` 断言 | 可选改写检索 + 本地修复 1 次并复检 | 仅上传 ≤6 块；云端输出再过 `validate_result` 与 `check_support`；零预算拦截后不发请求 |
| `v2_T5_low_retrieval_confidence` | **仅 v2** | 非拒答综合任务 `top1 < 0.65` | 本地改写查询并补检 1 次，仍 `< 0.65` | 严格位于 `checking_evidence` 确认非拒答之后；语料外拒答题绝不触发；预算拒绝时平滑回退本地生成 |

## 5. 不可破坏工程不变量（`v1.0` 全量验证通过）

1. **离线可运行与零密钥验签**：无任何 API 密钥与 `.env` 文件即可运行安装、导入、本地 RAG/Agent、`check_support`、Markdown 导出、UI、PR5 原始日志重算、配置验签与全部 **71 项 `pytest` 测试**；`cloud_model.enabled` 默认 `false`。
2. **有界执行防死循环**：默认 `max_steps=8`、`max_retries_per_step=1`、`max_model_calls=12`、`max_cloud_calls=2`（`hybrid`）；在云端再校验阶段为 `export_markdown` 预留 1 步额度；任意状态边界响应用户取消信号并立即停止后续调用。
3. **预算不可绕过与密钥零泄露**：`CloudOpenAIAdapter._post_chat()` 在构造 `httpx.Client` 前强制预留双层账本（单任务 + 实验总账本），预算为 `¥0.00` 或云端关闭时 0 次网络请求；超时按保守费用入账且不盲目重试；所有异常、日志与 `safe_dict()` 严禁输出密钥。
4. **实验配置与冻结集双锁定**：`configs/frozen_pr5.yaml` + `configs/frozen_experiment_manifest.json` 联合锁定模型 digest、全部 7 组 Prompt 模板、检索/校验/路由阈值与 60 题冻结测试集 SHA-256；PR6 修复后通过 `load_static_config()` 彻底隔离 `.env` 与环境变量干扰，纳入 `tests/test_benchmarks.py` 永久守卫。
5. **原始资料只读与安全导出**：`export_markdown` 经 `resolve_safe_export_path()` 严格限定写入 `runs/exports/`，拦截路径越界与空字节，绝不修改原始语料文件（已在 PR6 隔离环境复现中验证 6 份样例文件前后 SHA-256 100% 一致）。

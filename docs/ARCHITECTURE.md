# 系统架构、状态机、受限工具与路由 v1 说明（v0.3 / PR3）

本文档说明 LocalStudyAgent 在 PR3（`v0.3`）阶段的模块边界、单向依赖、显式状态机流转、受限工具白名单、不可绕过预算账本与路由 v1 升级策略，以及后续阶段（PR4–PR6）的演进接口。

## 1. 阶段边界声明

- **PR1（`v0.1`，已完成）**：工程骨架、本地模型基线（`qwen3:8b` / `qwen3:4b`）、PDF/MD/TXT 多格式资料库、本地 BGE 向量检索、持久化存储与**对照组 A（普通 RAG）**。
- **PR2（`v0.2`，已完成）**：实现**纯本地多步学习任务 Agent（对照组 B）**、四类受限工具、有界修复与故障重试、安全 Markdown 导出、可取消界面与 60 题冻结测试集（SHA-256 锁定）。
- **PR3（`v0.3`，当前）**：接入单一云端兼容 API 适配器（阿里云百炼 `deepseek-v4.1-flash-1017`，价格表日期 `2026-12-08`）、不可绕过预算账本与**路由 v1（T1/T2/T3）**，统一支持 `local`（对照组 B，默认离线）、`hybrid`（对照组 C）与 `cloud`（对照组 D）三种 Agent 模式。
- **PR4–PR6（计划）**：开发集错误分类、`check_support` 引用支持性校验器与路由 v2、冻结实验配置、60 题冻结测试集主实验与三项消融、人工盲评与最终复现交付。

## 2. 架构分层与单向依赖

```text
Streamlit UI (app.py) / CLI Scripts (scripts/ask.py, demo_pr2.py, demo_pr3.py, eval.py, doctor.py)
                                    │
                                    ▼
                     agent/ (控制、编排与路由层)
                      ├─ LocalStudyAgent (agent/state_machine.py)   <-- local(B) / hybrid(C) / cloud(D)
                      ├─ RouterV1 (agent/router.py)                 <-- PR3: 可观察事件路由 T1/T2/T3
                      └─ PlainRAGPipeline (agent/rag.py)            <-- PR1: 普通 RAG 对照组 A
                        │                    │                     │
                        ▼                    ▼                     ▼
                tools/ (受限工具层)    models/ (模型适配层)    retrieval/ (本地检索层)
                 ├─ registry.py         ├─ base.py              ├─ BGEEmbedder (bge-small-zh-v1.5)
                 └─ executor.py         ├─ ollama.py (本地)     ├─ VectorIndex (NumPy 余弦检索)
                    ├─ search_documents └─ cloud.py (百炼兼容)  └─ Retriever
                    ├─ read_chunks             │                       │
                    ├─ validate_result         ▼                       ▼
                    ├─ export_markdown   budget.py (核心策略)   storage/ (SQLiteStore)
                    └─ FaultInjector     ├─ BudgetLedger        ├─ documents / chunks
                                         └─ ExperimentBudgetLedger  └─ tasks / steps / run_events
  ingest/ (独立导入管道: PDF/MD/TXT 解析、扫描件/乱码检测、分词器防截断分块) ──► retrieval/ & storage/
```

严格保持单向依赖：`retrieval/` 不反向导入 `ingest/`；`models/` 不反向导入 `agent/`（预算核心置于无上层依赖的 `budget.py`）；`tools/` 通过 `Retriever` 只读访问知识库，绝不修改原始课程文件。

## 3. 显式状态机与路由 v1（`LocalStudyAgent`）

```text
received (接收任务)
  │
  ▼
planning (结构化规划 AgentPlan：识别任务类型、拆分 1-3 个子查询、输出 3-5 步白名单计划)
  │  └─ 若 JSON 解析(T1)或工具白名单(T2)校验失败 ──► repairing (本地修复 1 次)
  │       └─ hybrid 模式下仍失败 ──► RouterV1 评估 T1/T2 + BudgetLedger
  │            ├─ 允许升级 ──► escalating (云端规划，0 分块上传) ──► validating_plan
  │            └─ 预算/开关拒绝 ──► failed (0 云端调用)
  ▼
executing_tools (本地顺序执行 search_documents；瞬时故障有界重试 1 次；耗尽直接 failed，绝不升级云端)
  ▼
checking_evidence (工具结果驱动决策 EvidenceDecisionPayload)
  ├─ 相似度低于阈值或与主题无关 ──► insufficient_evidence (诚实拒答，绝不升级云端)
  ├─ 遗漏子主题且尚有检索额度 ──► executing_tools (补充 search_documents)
  └─ 证据覆盖充分 ──► executing_tools (read_chunks 读取均衡完整分块)
                        │
                        ▼
                     generating (按任务类型选用专用 Pydantic Schema 生成)
                        │  └─ JSON 解析失败 ──► repairing (本地 1 次) ──► [hybrid: RouterV1 T1 → escalating]
                        ▼
                     validating_result (调用 validate_result 校验截断、引用、题量/天数/来源数)
                        ├─ 未通过 ──► repairing (本地修复 1 次) ──► validating_result
                        │    └─ hybrid 模式下仍未通过 ──► RouterV1 T3 + BudgetLedger
                        │         ├─ 允许 ──► escalating (仅上传本步 ≤6 个必要片段) ──► validating_result (云端输出再校验!)
                        │         └─ 拒绝/云端失败 ──► failed (明确原因与保守记账)
                        └─ 通过 ──► exporting (安全写入 runs/exports/) ──► completed
```

## 4. 不可绕过预算账本设计（`budget.py` + `models/cloud.py`）

- **强制门控位置**：`CloudOpenAIAdapter._post_chat()` 在构造 `httpx.Client` 前强制调用 `BudgetLedger.reserve()`；离线模式或 `max_cost_cny=0` / `max_cloud_calls=0` 均在发包前抛出 `BudgetDenialError`。
- **双层原子预留与结算**：同时校验单任务上限（默认 `2` 次、`¥0.50`）与实验总上限（默认 `¥50.00`）；调用前按估算输入与 `max_tokens` 预留最坏费用，响应后按实际 `usage` 结算；超时按预留最坏费用记为 `timeout_conservative` 并保留调用计数，避免重试雪崩。
- **最小上传边界**：每次云端调用记录精确 `uploaded_chunk_ids`、`uploaded_doc_ids` 与 `uploaded_chars` 到 `RunEvent.metadata` 与 `AgentResponse`，规划升级上传 0 个分块，生成升级最多上传 `max_context_chunks_to_cloud`（默认 6）个本步检索分块。

## 5. 不可破坏的工程不变量（PR1 + PR2 + PR3）

1. **离线可运行**：无任何 API 密钥即可运行安装、导入、本地 RAG/Agent、Markdown 导出、UI 与全部 57 项 `pytest` 测试；`cloud_model.enabled` 默认 `false`。
2. **有界执行防死循环**：默认 `max_steps=8`、`max_retries_per_step=1`、`max_model_calls=12`、`max_cloud_calls=2`（`hybrid`），任意状态边界均响应用户实时取消。
3. **预算不可绕过与密钥零泄露**：预算为 0 或云端关闭时 0 次网络请求；所有异常消息、日志与 `AppConfig.safe_dict()` 严禁出现明文 API 密钥。
4. **故障、拒答与升级严格分离**：资料不足不靠云端补造；工具运行期故障重试耗尽返回 `failed`，不误报 `insufficient_evidence` 也不升级云端；云端输出同样接受 `validate_result` 校验。
5. **SQLite 持久化完整性**：任务状态更新使用 `INSERT ... ON CONFLICT(task_id) DO UPDATE`，保留完整步骤与事件账本。

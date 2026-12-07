# 系统架构、状态机与受限工具说明（v0.2 / PR2）

本文档说明 LocalStudyAgent 在 PR2（`v0.2`）阶段的模块边界、显式状态机流转、受限工具白名单与安全不变量，以及后续阶段（PR3–PR6）的演进接口。

## 1. 阶段边界声明

- **PR1（`v0.1`，已完成）**：工程骨架、本地模型基线（`qwen3:8b` / `qwen3:4b`）、PDF/MD/TXT 多格式资料库、本地 BGE 向量检索、持久化存储与**对照组 A（单次检索 + 结构化生成的普通 RAG）**。
- **PR2（`v0.2`，当前）**：实现**纯本地多步学习任务 Agent（对照组 B）**，包括任务规划 Schema、显式状态机、四类受限工具执行、工具结果驱动的下一步决策、有界错误修复与故障重试、安全 Markdown 导出、界面实时进度与任务取消，以及 60 题冻结测试集（SHA-256 锁定）。**本阶段云端升级开关保持关闭（云端调用 0 次），不声称已实现云端协同路由。**
- **PR3–PR4（计划）**：接入单一云端兼容 API 适配器、预算账本、路由 v1（对照组 C/D）以及 `check_support` 引用支持性校验与路由 v2。

## 2. 架构分层与单向依赖

```text
Streamlit UI (app.py) / CLI Scripts (scripts/ask.py, demo_pr2.py, eval.py)
                      │
                      ▼
       agent/ (控制与编排层)
        ├─ LocalStudyAgent (agent/state_machine.py)   <-- PR2: 对照组 B 纯本地多步 Agent
        └─ PlainRAGPipeline (agent/rag.py)            <-- PR1: 对照组 A 单次普通 RAG
          │                    │                     │
          ▼                    ▼                     ▼
  tools/ (受限工具层)    models/ (模型适配层)    retrieval/ (本地检索层)
   ├─ registry.py         ├─ base.py              ├─ BGEEmbedder (bge-small-zh-v1.5)
   └─ executor.py         └─ ollama.py            ├─ VectorIndex (NumPy 余弦检索)
      ├─ search_documents    (JSON Schema +        └─ Retriever
      ├─ read_chunks          digest + length 截断)        │
      ├─ validate_result                                   ▼
      ├─ export_markdown                       storage/ (SQLiteStore)
      └─ FaultInjector (固定规则故障注入)        ├─ documents / chunks
                                                └─ tasks / steps / run_events
  ingest/ (独立导入管道: PDF/MD/TXT 解析、扫描件/乱码检测、分词器防截断分块) ──► retrieval/ & storage/
```

保持单向依赖：`retrieval/` 不反向导入 `ingest/`，`tools/` 通过 `Retriever` 只读访问知识库，绝不修改原始课程文件。

## 3. 显式状态机（`LocalStudyAgent`）

任务严格按显式有限状态机推进，每次状态转移均检查用户取消信号（`cancel_check`）与资源硬上限：

```text
received (接收任务)
  │
  ▼
planning (结构化规划 AgentPlan：识别任务类型、拆分 1-3 个子查询、输出 3-6 步计划)
  │  └─ 若 JSON 解析或计划校验失败 ──► repairing (最多修复 1 次) ──► failed
  ▼
validating_plan (校验所有计划步骤均在 TOOL_ALLOWLIST 内且步数 ≤ max_steps)
  │
  ▼
executing_tools (顺序执行 search_documents 子查询；限定多文档比较自动补全未覆盖文档)
  │  └─ 若触发可重试瞬时故障 ──► repairing (单步最多重试 1 次) ──► 若仍失败则显式 failed（绝不误报资料不足）
  ▼
checking_evidence (工具结果驱动的下一步决策 EvidenceDecisionPayload)
  ├─ 相似度低于阈值或判定与主题无关 ──► insufficient_evidence (拒答，可选导出)
  ├─ 判定遗漏子主题且尚有检索额度 ──► executing_tools (补充 search_documents)
  └─ 证据覆盖充分 ──► executing_tools (调用 read_chunks 读取均衡选取的完整分块)
                        │
                        ▼
                     generating (按任务类型选用专用 Pydantic Schema 生成结构化成果并渲染 Markdown)
                        │
                        ▼
                     validating_result (调用 validate_result 校验截断、引用存在性、题量/天数/来源数)
                        ├─ 校验未通过且未用尽修复次数 ──► repairing (带具体错误清单修复 1 次) ──► validating_result
                        ├─ 修复后仍不通过 ──► failed (保留部分成果与失败原因)
                        └─ 校验通过 ──► exporting (调用 export_markdown 安全写入 runs/exports/) ──► completed
```

任意状态边界若 `cancel_check()` 返回 `True`，状态机立即抛出内部取消信号，停止全部后续模型与工具调用，记录 `cancelled` 事件并持久化 `status="cancelled"`。

## 4. 四类受限工具与安全约束（`src/local_study_agent/tools/`）

白名单 `TOOL_ALLOWLIST` 严格限定为以下四类工具，任何白名单之外的工具调用立即拦截拒绝：

| 工具名 | 核心参数（Pydantic 严格校验） | 功能与安全边界 |
| --- | --- | --- |
| `search_documents` | `query`（1–500 字非空）、`doc_ids`（可选）、`top_k`（1–10 整数，拒绝布尔/字符串） | 向量余弦检索；支持 `FaultInjector` 按固定规则注入 `transient_timeout` / `permanent_error` |
| `read_chunks` | `chunk_ids`（1–16 个非空字符串） | 只读 SQLite 获取完整分块原文与位置；全部 ID 不存在时返回明确失败 |
| `validate_result` | `answer`、`cited_chunk_ids`、`available_chunk_ids`、`task_type`、`expected_count`、`expected_days`、`min_sources`、`truncated`、`structured_output` | 校验截断、引用可解析性、最少来源文档数、练习题题量与必填字段（题干/答案/解析）、计划天数与自测任务，输出结构化 `ValidationReport` |
| `export_markdown` | `task_id`、`content`、`filename`（可选） | 仅允许写入 `runs/exports/`；`resolve_safe_export_path` 严格拦截 `..`、绝对路径、`~`、目录分隔符与空字节，绝不覆盖原始资料 |

## 5. 不可破坏的工程不变量（PR1 + PR2）

1. **离线可运行**：无任何 API 密钥即可运行导入、单次 RAG、多步 Agent、Markdown 导出、UI 与全部 43 项 `pytest` 测试；`cloud_calls` 恒为 0。
2. **有界执行防死循环**：默认 `max_steps=8`、`max_retries_per_step=1`、`max_model_calls=12`（规划、修复、证据审查、生成全部计入硬上限）。
3. **故障与拒答严格分离**：工具瞬时故障重试耗尽或遇永久故障必须返回 `status="failed"`，严禁误分类为 `insufficient_evidence`。
4. **UI 可取消与不展示私有推理链**：Streamlit 工作台使用后台线程 + `threading.Event` 实现真实取消；界面仅展示状态名称、工具名、简短执行摘要与来源证据（`think=false`）。
5. **SQLite 持久化完整性**：任务状态更新使用 `INSERT ... ON CONFLICT(task_id) DO UPDATE`，避免 `INSERT OR REPLACE` 触发外键 `ON DELETE CASCADE` 误删步骤记录。

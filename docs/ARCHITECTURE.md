# 系统架构与接口说明（v0.1 / PR1）

本文档说明 LocalStudyAgent 在 PR1（v0.1）阶段的模块边界、核心数据结构、离线执行流程及后续阶段（PR2–PR6）的演进接口。

## 1. 阶段边界声明

- **PR1（当前）**：完成工程骨架、本地模型基线、PDF/MD/TXT 多格式资料库、本地 BGE 向量检索、持久化存储与**对照组 A（单次检索 + 结构化生成的普通 RAG）**。**本阶段不声称已实现多步 Agent。**
- **PR2（计划）**：在现有 `tools/` 与 `models/` 适配层基础上，实现显式状态机、受限工具调用、有界错误修复与 Markdown 导出（对照组 B）。
- **PR3–PR4（计划）**：加入预算约束云端协同路由 v1/v2 与引用支持性校验 `check_support`（对照组 C/D）。

## 2. 架构分层

```text
Streamlit UI (app.py) / CLI Scripts (scripts/*.py)
                     │
                     ▼
        PlainRAGPipeline (agent/rag.py)      <-- PR1: Group A 单次 RAG
          │                       │
          ▼                       ▼
  Retriever (retrieval/)    OllamaAdapter (models/ollama.py)
   ├─ BGEEmbedder             ├─ /api/chat (JSON Schema + tools)
   └─ VectorIndex (NumPy)     └─ digest 核验 + length 截断检测
          │
          ▼
  IngestionPipeline (ingest/) ──► SQLiteStore (storage/sqlite_store.py)
   ├─ PDF/MD/TXT Parsers           ├─ documents (SHA-256 去重)
   ├─ 扫描件 PDF 显式拒绝            ├─ chunks (页码/章节/段落定位)
   └─ 分词器 token 长度防截断分块     └─ tasks / steps / run_events
```

## 3. 核心数据结构（`src/local_study_agent/schemas.py`）

- `Document`：`doc_id`、`title`、`file_hash`（SHA-256）、`source`、`license`、`file_format`、`page_count`、`char_count`、`chunk_count`。
- `Chunk`：`chunk_id`（稳定编号 `<doc_id>__c0000`）、`doc_id`、`location`（如 `第3页` 或 `第二章 > 2.1 注意力机制 (段落4)`）、`page_number`、`section`、`paragraph_index`、`text`、`token_count`。
- `Task` / `Step`：为 PR2 显式状态机预置的任务目标、资料范围、预算限制与工具步骤结构。
- `Evidence`：由可验证的 `chunk_id` 反查得到的原文片段、来源位置与相似度分数。
- `RunEvent`：记录每次导入、检索、规划、工具选择或生成调用的耗时、token 数、结束原因（`done_reason`）、错误与费用（本地推理 API 费用记为 `0.0`，同时保留延迟与内存观测）。

## 4. 关键工程约束

1. **防静默失败**：空文件抛出 `EmptyDocumentError`；平均每页可提取非空白字符过少的 PDF 抛出 `ScannedPDFError` 并明确提示不支持 OCR。
2. **防静默截断**：分块阶段使用嵌入模型分词器计算 `token_count`，确保每个分块均满足 `token_count <= max_chunk_tokens`（默认 480 ≤ 512）；模型生成阶段检查 `done_reason == "length"` 并标记 `truncated=True`。
3. **内存串行管理**：批量嵌入完成后可主动卸载 `BGEEmbedder`，评测与探测脚本在本地模型批次结束后发送 `keep_alive=0` 卸载 Ollama 驻留权重，避免 16GB 统一内存下多模型同时常驻。
4. **配置切换与密钥隔离**：通过 `configs/default.yaml` 与 `configs/fast_4b.yaml` 切换模型与参数；`AppConfig.safe_dict()` 永不输出环境变量中的 API 密钥原文。

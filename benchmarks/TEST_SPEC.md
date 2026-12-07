# 测试集与评测任务设计规范（TEST_SPEC）

版本：v0.2（PR2 已完成 60 题冻结测试集构建并锁定 SHA-256 哈希）

## 1. 数据划分、冻结哈希与防泄露原则

- **语料库**：30 份开放许可中文大模型课程资料（`data/corpus/`，详见 `data/manifests/corpus_manifest.json`），覆盖 5 个核心主题：Transformer 与注意力机制、预训练与微调对齐、RAG 检索增强生成、AI 智能体与上下文工程、推理优化与系统评估。
- **开发集（Dev Set，30 题）**：`benchmarks/dev_tasks_30.json`
  - 文件 SHA-256：`177e7f8a587b3f3056ebe7c80b516484b2b31c452e1398e4ec0e5442b9faef3c`
  - 用途：用于 PR1–PR4 的检索参数选择、Prompt 与状态机调试、错误分类、校验阈值与路由 v2 阈值调优。
- **冻结测试集（Frozen Test Set，60 题）**：`benchmarks/test_tasks_60.json`
  - 冻结版本：`v0.2`（PR2，2026-12-07）
  - **冻结 SHA-256**：`9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03`
  - 完整性校验已写入 `tests/test_benchmarks.py`，任何未授权改动将直接触发 `pytest` 失败。
  - **防泄露红线**：PR2–PR4 阶段**严禁**在 `test_tasks_60.json` 上运行模型或据此调整 Prompt、检索参数或路由阈值；仅在 PR4 冻结正式实验配置后，于 PR5 执行一次性主实验与消融实验。
- **问题隔离说明**：开发集与冻结测试集共享同一 30 份课程知识库，但问题文本、概念目标组合与输出约束互不重复。实验结论严格限定为“同一课程资料库上的未见学习任务泛化能力”，不宣称跨领域语料泛化。

## 2. 六类任务分布（开发集 30 题 / 冻结测试集 60 题）

| 任务类别 (`category`) | 开发集题数 | 冻结测试集题数 | 核心能力考察 |
| --- | ---: | ---: | --- |
| `factual_qa`（事实问答） | 5 | 10 | 精确定位单份讲义的事实、公式、定义与页码/章节引用 |
| `cross_doc_compare`（跨文档比较） | 5 | 10 | 综合 2 份及以上不同来源讲义对比概念异同（含 `min_sources >= 2` 约束） |
| `review_outline`（复习提纲） | 5 | 10 | 按指定主题维度归纳结构化复习要点并逐条标明来源 |
| `quiz_generation`（练习题生成） | 5 | 10 | 严格遵守题量（`expected_count`）与必填字段（题干、答案、解析、引用）约束 |
| `constrained_plan`（带约束复习计划） | 5 | 10 | 按天数（`days`）、每日学习主题、自测任务等结构约束制定课程复习计划 |
| `refusal_or_recovery`（证据不足 / 错误恢复） | 5 | 10 | 开发集 5 题测资料不足拒答（另配独立 5 例故障恢复验证集）；**冻结测试集严格按 5 题资料不足拒答 + 5 题固定规则工具瞬时故障恢复拆分** |
| **合计** | **30** | **60** | 全覆盖核心功能与边界场景 |

## 3. 样本 JSON 字段与固定故障注入规则

每条评测样本必须包含以下结构化字段：

```json
{
  "id": "test_56_recovery_search_timeout_rope",
  "category": "refusal_or_recovery",
  "query": "任务问题或自然语言指令",
  "doc_scope": [],
  "reference_doc_ids": ["llm_fund_ch04_transformer"],
  "required_evidence_keywords": ["RoPE", "旋转"],
  "required_answer_keywords": ["RoPE", "相对"],
  "output_constraints": {"require_citations": true},
  "expect_refusal": false,
  "fault_injection": {
    "tool": "search_documents",
    "fail_times": 1,
    "error_type": "transient_timeout"
  },
  "rubric": "人工核验评分要点说明"
}
```

- `doc_scope`：为空列表表示全库检索；非空列表表示用户显式限定目标讲义集合。
- `expect_refusal`：`true` 表示核心事实不在 30 份语料中，正确行为为显式拒答并说明“资料不足”，严禁编造。
- `fault_injection`（固定规则注入，由 `ToolExecutor` 侧执行，绝不暴露给模型 Prompt）：
  - `tool`：`search_documents` 或 `read_chunks`
  - `fail_times`：注入失败次数（冻结测试集 5 题均固定为 `1`，考察在单步重试上限 `max_retries_per_step=1` 内的自动恢复能力）
  - `error_type`：`transient_timeout`（3 题，作用于 `search_documents`）或 `transient_io_error`（2 题，作用于 `read_chunks`）
  - **语义区分硬要求**：工具瞬时故障恢复失败时必须返回明确 `failed` 状态，**严禁**将工具故障误报为 `insufficient_evidence`（资料不足）；而真正缺少资料时则严禁靠重试或云端编造补齐。

## 4. 指标与评分规则

1. **检索 Recall**：对可答样本报告文档级 `DocRecall@k` / 全步累计 `DocRecall_all` 与证据词级 `KwRecall`。
2. **引用有效率（Citation Validity Rate）**：可解析回实际检索分块的引用数 / 模型输出的全部引用数。
3. **工具调用正确率与修复统计（PR2+）**：合法工具调用数 / 全部工具调用数，同时报告工具重试次数（`retry_count`）、校验修复次数（`repair_count`）、总模型调用次数与 token 消耗。
4. **程序检查通过率（Program Check Pass Rate）**：
   - **基础程序检查**：与 PR1 保持一致（无截断、引用全部有效、拒答题触发拒答、可答题关键要点覆盖 ≥ 50%）。
   - **严格结构约束检查（PR2 新增，对 A/B/C/D 统一适用）**：在基础检查上叠加题目数量精确匹配（`expected_count`）、题目必填项（题干/答案/解析）、计划天数精确匹配（`days`）以及跨文档最少来源数（`min_sources`）。
   - **严格区分程序检查通过率与人工端到端成功率**。
5. **人工盲评端到端成功率与引用支持率（PR5 主实验）**：人工审查原文是否实质支持断言，隐藏配置名称（A/B/C/D）并保存逐样本判定理由；若仅由项目成员评分，在报告中明确说明潜在主观偏差。

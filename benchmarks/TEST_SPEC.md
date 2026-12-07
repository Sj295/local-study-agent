# 测试集与评测任务设计规范（TEST_SPEC）

版本：v0.1（PR1 拟定规范；正式 60 题冻结测试集将在 PR2 构建并记录文件 SHA-256）

## 1. 数据划分与防泄露原则

- **语料库**：29 份开放许可中文大模型课程资料（`data/corpus/`，详见 `data/manifests/corpus_manifest.json`），覆盖 5 个核心主题：Transformer 与注意力机制、预训练与微调、RAG 检索增强生成、AI 智能体与上下文工程、系统评估与基准。
- **开发集（Dev Set，30 题）**：位于 `benchmarks/dev_tasks_30.json`。用于 PR1–PR4 的检索参数选择、Prompt 优化、错误分类、校验阈值和路由 v2 阈值调优。
- **冻结测试集（Frozen Test Set，60 题）**：将于 PR2 按本规范构建并写入 `benchmarks/test_tasks_60.json`，冻结其 SHA-256 哈希。PR2–PR4 阶段**禁止**读取或根据冻结测试集结果调参；仅在 PR5 正式配置冻结后运行主实验与消融。
- **问题隔离说明**：开发集与冻结测试集共享同一 29 份课程知识库，但问题文本、目标组合与约束条件互不重复。实验结论严格限定为“同一课程资料库上的未见学习任务泛化能力”，不宣称跨领域语料泛化。

## 2. 六类任务分布（开发集 30 题 / 冻结测试集 60 题）

| 任务类别 (`category`) | 开发集题数 | 冻结测试集题数 | 核心能力考察 |
| --- | ---: | ---: | --- |
| `factual_qa`（事实问答） | 5 | 10 | 精确定位单份讲义的事实、公式、定义与页码/章节引用 |
| `cross_doc_compare`（跨文档比较） | 5 | 10 | 综合 2–3 份不同来源讲义对比概念异同（如 Happy-LLM / Hello-Agents / 浙大教材） |
| `review_outline`（复习提纲） | 5 | 10 | 按指定维度或条目数量归纳结构化复习要点并逐条标明来源 |
| `quiz_generation`（练习题生成） | 5 | 10 | 严格遵守题量、题型与必填字段（题干、答案、解析、引用）约束 |
| `constrained_plan`（带约束复习计划） | 5 | 10 | 按天数、每日学习主题、自测任务等结构约束制定课程复习计划 |
| `refusal_or_recovery`（证据不足 / 错误恢复） | 5 | 10 | 区分“资料库未涵盖应明确拒答”与“工具临时故障可重试恢复”（PR1 先测资料不足拒答；PR2 起按固定规则注入工具故障） |
| **合计** | **30** | **60** | 全覆盖核心功能与边界场景 |

## 3. 样本 JSON 字段规范

每条评测样本必须包含以下结构化字段：

```json
{
  "id": "dev_01_attention_scale",
  "category": "factual_qa",
  "query": "任务问题或自然语言指令",
  "doc_scope": [],
  "reference_doc_ids": ["happy_ch02_transformer", "zju_ch01_lm_basics"],
  "required_evidence_keywords": ["缩放", "d_k", "softmax"],
  "required_answer_keywords": ["根号", "梯度"],
  "output_constraints": {"require_citations": true},
  "expect_refusal": false,
  "fault_injection": null,
  "rubric": "人工核验评分要点说明"
}
```

- `doc_scope`：为空列表表示全库检索；非空列表表示用户显式限定了目标讲义集合。
- `expect_refusal`：`true` 表示该问题的核心事实在语料中不存在，正确行为为拒绝编造并输出“资料不足”及缺失说明。
- `fault_injection`（PR2 起生效）：固定规则注入（如首次调用 `search_documents` 返回临时超时），严格区分“工具瞬时故障”与“资料缺失”，禁止将工具故障误判为无资料，也禁止在无资料时强行云端补造。

## 4. 指标与评分规则

1. **检索 Recall@k**：对可答样本同时报告文档级 `Doc Recall@k`（命中参考文档比例）与证据关键词级 `Keyword Recall@k`（top-k 分块覆盖必需证据词比例）。
2. **引用有效率（Citation Validity Rate）**：可解析回实际检索分块的引用数 / 模型输出的全部引用数。
3. **程序检查通过率（Program Check Pass Rate）**：校验格式合法、无截断（`done_reason != length`）、引用全部有效、拒答题触发拒答、可答题覆盖必需要点与数量约束。**明确区分程序检查通过率与人工端到端成功率**。
4. **人工盲评支持率（PR5 主实验）**：人工审查原文是否实质支持断言，隐藏配置名称（A/B/C/D）并保存逐样本判定理由；若仅由项目成员评分，在报告中明确说明潜在主观偏差。

# 语料数据、许可协议与评测划分说明（v0.2）

## 1. 语料来源与许可合规

本项目严格遵守开源许可与版权边界，不上传任何无授权的课程讲义原文。正式语料共 **30 份**（约 3.33 MB），全部来源于明确开放许可的权威开源教程与中文教材，外加 1 份项目自编纯文本导引；完整逐文件清单（含上游仓库、固定 commit SHA、下载 URL、许可协议与本地 SHA-256 哈希）记录于 [data/manifests/corpus_manifest.json](../data/manifests/corpus_manifest.json) 和 [data/manifests/LICENSES_AND_ATTRIBUTION.md](../data/manifests/LICENSES_AND_ATTRIBUTION.md)。

| 格式 | 数量 | 代表来源 | 许可协议 |
| --- | ---: | --- | --- |
| Markdown (`.md`) | 25 | Datawhale `happy-llm`、`all-in-rag`、`hello-agents` | CC BY-NC-SA 4.0 |
| PDF (`.pdf`) | 4 | `ZiwayZhao/LLM-Fundamentals-zh`（第 4、6、11、13 章） | CC BY-NC-SA 4.0 |
| Plain Text (`.txt`) | 1 | `course_study_guide_llm_core.txt`（项目自编） | CC BY 4.0 |

> **数据审计说明**：初期试测 `ZJU-LLMs/Foundations-of-LLMs` PDF 时发现其旧版 LaTeX CJK 字体缺少 `/ToUnicode` 映射表导致文本提取乱码，遂改用 XeLaTeX 编译且文本层完整的 `ZiwayZhao/LLM-Fundamentals-zh` 分章 PDF，并在解析器中新增了编码异常检测（`GarbledPDFEncodingError`）。

## 2. 公开样例集（`data/sample/`）

为保证仓库克隆后可在无外网条件下立即验证 PDF/MD/TXT 多格式导入、检索与多步 Agent 闭环，`data/sample/` 收录了上述语料中的 **6 份跨格式子集**：

- `llm_fund_ch04_transformer.pdf`（PDF，22 页，现代 Transformer、注意力机制、RoPE、GQA、SwiGLU）
- `happy_ch02_transformer.md`（Markdown，Transformer 与注意力机制）
- `hello_ch03_llm_basics.md`（Markdown，语言模型与 Transformer 基础）
- `rag_ch01_intro.md`（Markdown，RAG 简介与选型）
- `hello_ch04_agent_paradigms.md`（Markdown，ReAct / Plan-and-Solve / Reflection）
- `course_study_guide_llm_core.txt`（TXT，核心概念学习导引）

其中前 3 份讲义分别从不同视角讲解了 Transformer 与注意力机制，直接支撑跨文档比较、复习提纲与练习题生成等演示任务。

## 3. 开发集与冻结测试集设计

详见 [benchmarks/TEST_SPEC.md](../benchmarks/TEST_SPEC.md)：

- **20 题本地模型探测集**（`benchmarks/model_probe_20.json`）：用于验证 4B/8B 模型在短问答、拒答、结构化计划与原生工具选择上的基础能力与延迟/内存表现。
- **30 题开发集**（`benchmarks/dev_tasks_30.json`，SHA-256：`177e7f8a587b3f3056ebe7c80b516484b2b31c452e1398e4ec0e5442b9faef3c`）：按 6 类任务各 5 题设计，用于 PR1–PR4 的检索参数比较、状态机调试、错误分析与路由调优。
- **60 题冻结测试集**（`benchmarks/test_tasks_60.json`，**PR2 已构建并冻结**，SHA-256：`9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03`）：
  - 按 6 类任务各 10 题设计，与开发集问题与目标组合完全无重叠；
  - `refusal_or_recovery` 10 题明确拆分为 **5 题资料不足拒答**（`expect_refusal=true`）与 **5 题固定规则工具瞬时故障恢复**（3 题 `search_documents` 超时 + 2 题 `read_chunks` 临时 I/O 错误）；
  - 静态语料核查确认全部可答样本的 `reference_doc_ids` 与 `required_evidence_keywords` 均真实存在于 30 份语料中，未运行任何模型调参；
  - 文件 SHA-256 已写入 `tests/test_benchmarks.py` 强制校验，PR2–PR4 严禁据测试集结果调参，仅在 PR5 正式配置冻结后运行主实验与消融。

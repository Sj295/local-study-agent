# 语料数据、许可协议与评测基准说明（v1.0 / PR6 定稿）

## 1. 语料来源与许可合规

本项目严格遵守开源许可与版权边界，不上传任何无授权的课程讲义原文。正式语料共 **30 份**（约 3.33 MB，按冻结参数 `c450_o60` 共切分为 **2,548 个分块**），全部来源于明确开放许可的权威开源教程与中文教材，外加 1 份项目自编纯文本导引；完整逐文件清单（含上游仓库、固定 commit SHA、下载 URL、许可协议与本地 SHA-256 哈希）记录于 [data/manifests/corpus_manifest.json](../data/manifests/corpus_manifest.json) 和 [data/manifests/LICENSES_AND_ATTRIBUTION.md](../data/manifests/LICENSES_AND_ATTRIBUTION.md)。

| 格式 | 数量 | 上游仓库与固定 Commit | 许可协议 | 覆盖主题 |
| --- | ---: | --- | --- | --- |
| Markdown (`.md`) | 7 | `datawhalechina/happy-llm` (`1e0b3a1e6f89`) | CC BY-NC-SA 4.0 | NLP 基础、Transformer、PLM、LLM、训练、应用、GRPO |
| Markdown (`.md`) | 11 | `datawhalechina/all-in-rag` (`df20779771ce`) | CC BY-NC-SA 4.0 | RAG 流程、分块、嵌入、向量库、索引、混合检索、评估、Agentic RAG |
| Markdown (`.md`) | 7 | `datawhalechina/hello-agents` (`c52b39dc875c`) | CC BY-NC-SA 4.0 | Agent 基础、LLM 基础、ReAct/Plan-and-Solve/Reflection、记忆、上下文、MCP/A2A |
| PDF (`.pdf`) | 4 | `ZiwayZhao/LLM-Fundamentals-zh` (`77b65c7a9d24`) | CC BY-NC-SA 4.0 | 第 4 章现代 Transformer、第 6 章推理优化、第 11 章后训练对齐、第 13 章评估 |
| Plain Text (`.txt`) | 1 | `course_study_guide_llm_core.txt`（项目自编） | CC BY 4.0 | 注意力机制、RAG、PEFT 与 Agent 核心要点 |

> **数据审计与防护说明**：PR1 试测 `ZJU-LLMs/Foundations-of-LLMs` PDF 时发现其旧版 LaTeX CJK 字体缺少 `/ToUnicode` CMap 映射表导致文本提取乱码，遂改用 XeLaTeX 编译且文本层完整的 `ZiwayZhao/LLM-Fundamentals-zh` 分章 PDF，并在解析器中新增 `GarbledPDFEncodingError`（乱码字符比例 >20% 拦截）与 `ScannedPDFError`（扫描件拦截），杜绝静默入库脏数据。

## 2. 公开离线样例集（`data/sample/`）

为保证仓库克隆后可在无外网、无密钥条件下立即验证 PDF/MD/TXT 多格式导入、去重、检索与多步 Agent 闭环，`data/sample/` 收录了上述语料中的 **6 份跨格式子集**（按 `c450_o60` 共 464 个分块，SHA-256 锁定于 [data/manifests/sample_manifest.json](../data/manifests/sample_manifest.json)）：

- `llm_fund_ch04_transformer.pdf`（PDF，22 页，现代 Transformer、注意力机制、RoPE、GQA、SwiGLU）
- `happy_ch02_transformer.md`（Markdown，Transformer 与注意力机制）
- `hello_ch03_llm_basics.md`（Markdown，语言模型与 Transformer 基础）
- `hello_ch04_agent_paradigms.md`（Markdown，ReAct / Plan-and-Solve / Reflection）
- `rag_ch01_intro.md`（Markdown，RAG 简介与选型）
- `course_study_guide_llm_core.txt`（TXT，核心概念学习导引）

其中前 3 份讲义分别从不同视角讲解 Transformer 与注意力机制，直接支撑跨文档比较、复习提纲、练习题生成及 PR6 Demo 演示。PR6 隔离环境复现已验证全流程运行前后 6 份样例文件 SHA-256 **100% 保持不变**（原始资料只读不变量成立）。

## 3. 评测基准体系与冻结隔离纪律

完整规范见 [benchmarks/TEST_SPEC.md](../benchmarks/TEST_SPEC.md)：

| 基准集 | 文件路径 | 规模 | SHA-256 | 用途与隔离边界 |
| --- | --- | ---: | --- | --- |
| 本地模型探测集 | `benchmarks/model_probe_20.json` | 20 题 | — | PR1 4B/8B 短问答、结构化计划与原生工具选择探测 |
| 开发集（Dev） | `benchmarks/dev_tasks_30.json` | 30 题（6 类 × 5） | `177e7f8a587b3f30...` | PR1–PR4 分块/top-k、错误审计、`dev_23` 修复与路由阈值调优 |
| 支持性人工标注集 | `benchmarks/support_eval_dev_100.json` | 100 条断言—引用对 | `78efb43fb80382b6...` | PR4 `check_support` `single` vs `batch` 选型评测（零合成造假，配套 [审阅表](../reports/PR4_SUPPORT_ANNOTATION_REVIEW.md)） |
| **冻结测试集（Test）** | `benchmarks/test_tasks_60.json` | **60 题（6 类 × 10）** | `9b7ce7385eb8ca51...` | **PR2 冻结、PR2–PR4 零触碰、PR5 零漂移一次性主实验与消融使用** |
| PR5 人工盲评包 | `reports/pr5/blind_eval_pack.json` | 300 份输出 / 852 条断言 | 固定种子 `20261216` | 剥离全部组别/模型/费用字段，配套 [300 条解盲复核表](../reports/PR5_BLIND_GRADING_REVIEW.md) |

- **泛化边界声明**：开发集（30 题）与冻结测试集（60 题）共享同一 30 份中文大模型课程知识库，但 90 个任务的问题文本、约束与目标组合完全零重叠；实验严格衡量“同一课程知识库上的未见学习任务泛化能力”，不声称跨学科或开放域泛化。
- **固定规则故障注入**：测试集 `refusal_or_recovery` 的 10 题明确拆分为 **5 题资料不足拒答**（`expect_refusal=true`）与 **5 题固定规则工具瞬时故障恢复**（3 题 `search_documents` 首次超时 + 2 题 `read_chunks` 首次临时 I/O 错），严格检验系统区分“瞬时故障可重试恢复”与“资料缺失诚实拒答”的能力。

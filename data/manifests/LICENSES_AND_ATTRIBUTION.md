# 语料来源、许可协议与署名说明

本项目使用的中文课程语料全部来自公开开源、许可明确的权威教程与中文开源教材，以及一份项目自编纯文本导引，仅用于非商业课程学习与科研评测。所有上游文件均固定到具体 Git commit 并记录了 SHA-256 哈希（详见 [corpus_manifest.json](corpus_manifest.json) 与 [sample_manifest.json](sample_manifest.json)）。

## 1. 上游来源与许可清单

| 来源项目 | 固定 Commit | 纳入文档数 | 文件格式 | 许可协议 | 分发与使用说明 |
| --- | --- | ---: | --- | --- | --- |
| [datawhalechina/happy-llm](https://github.com/datawhalechina/happy-llm) | `1e0b3a1e6f89` | 7 | Markdown | CC BY-NC-SA 4.0 | 保留署名、非商业使用、相同方式共享 |
| [datawhalechina/all-in-rag](https://github.com/datawhalechina/all-in-rag) | `df20779771ce` | 11 | Markdown | CC BY-NC-SA 4.0 | 保留署名、非商业使用、相同方式共享 |
| [datawhalechina/hello-agents](https://github.com/datawhalechina/hello-agents) | `c52b39dc875c` | 7 | Markdown | CC BY-NC-SA 4.0 | 保留署名、非商业使用、相同方式共享 |
| [ZiwayZhao/LLM-Fundamentals-zh](https://github.com/ZiwayZhao/LLM-Fundamentals-zh) | `77b65c7a9d24` | 4 | PDF（分章节选） | CC BY-NC-SA 4.0 | XeLaTeX 编译的高质量中英双语教材（参考 Stanford CS336），按 CC BY-NC-SA 4.0 切分第 4、6、11、13 章并保留署名 |
| 本项目自编学习导引（`course_study_guide_llm_core.txt`） | local | 1 | TXT | CC BY 4.0 | 用于覆盖纯文本导入格式与快速验证 |

## 2. 数据审计记录（PDF 字体编码排查）

在语料筛选阶段，我们最初评估了 `ZJU-LLMs/Foundations-of-LLMs`（CC BY-NC-ND 4.0）的分章 PDF，但使用 `pypdf` 逐页抽样审计发现其正文使用了缺少 `/ToUnicode` CMap 映射表的旧版 CJK Type1 CID 字体，直接提取会出现大面积乱码字符（异常 Unicode 区块占比超过 70%）。

据此本项目采取两项工程措施：
1. 在 `src/local_study_agent/ingest/parsers.py` 中新增 `GarbledPDFEncodingError` 检测器，导入时自动拦截缺少有效 Unicode 映射的 PDF，避免静默污染向量索引；
2. 正式语料改用 XeLaTeX 编译、Unicode 文本层完整的 `ZiwayZhao/LLM-Fundamentals-zh`（CC BY-NC-SA 4.0）第 4、6、11、13 章作为 PDF 课程讲义。

## 3. 主题覆盖（共 30 份文档）

1. **Transformer 与注意力机制**（含 `happy_ch02_transformer.md`、`hello_ch03_llm_basics.md`、`llm_fund_ch04_transformer.pdf` 等，支持三份不同来源讲义跨文档对比）
2. **预训练、微调与后训练对齐**（含 `happy_ch03_plm.md`、`happy_ch06_training_practice.md`、`happy_ch08_llm_rl.md`、`llm_fund_ch11_alignment.pdf`）
3. **推理与部署优化**（含 `llm_fund_ch06_inference.pdf`：KV Cache、PagedAttention、投机解码）
4. **RAG 检索增强生成全栈**（含 `rag_ch01`–`rag_ch07` 共 11 篇及 `happy_ch07_llm_applications.md`）
5. **AI 智能体与系统评估**（含 `hello_ch01`/`ch04`/`ch08`/`ch09`/`ch10`/`ch12` 与 `llm_fund_ch13_evaluation.pdf`）

## 4. 样例集与复现说明

- `data/sample/` 包含 6 份跨格式样例（1 份 PDF + 4 份 Markdown + 1 份自编 TXT），支持克隆后直接离线运行 `uv run python scripts/ingest.py --input data/sample`。
- `data/corpus/` 包含全部 30 份正式语料，可通过 `uv run python scripts/fetch_corpus.py` 按固定 commit 重新拉取、切分并核验 SHA-256。

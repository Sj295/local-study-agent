# 面向课程资料的本地优先智能体——基于小模型与云端协同的学习任务助手

- **提交人**：SZ2616090 沈杰
- **小组成员**：SZ2616090 沈杰、SZ2616089 韩越、SZ2616153 刘明浩
- **提交方向**：08-Other（自由选题 · 关键词 `LocalStudyAgent`）
- **报告性质**：**阶段报告（PR 4/6 · 阶段 4：错误分析驱动的语义校验、路由 v2 与正式配置冻结）**
- **日期**：2026-12-14
- **独立代码仓库**：[https://github.com/Sj295/local-study-agent](https://github.com/Sj295/local-study-agent)
- **累计版本记录**：PR1 [`v0.1`](https://github.com/Sj295/local-study-agent/tree/v0.1)（`9d622ec`）→ PR2 [`v0.2`](https://github.com/Sj295/local-study-agent/tree/v0.2)（`e9d3f9a`）→ PR3 [`v0.3`](https://github.com/Sj295/local-study-agent/tree/v0.3)（`cca878d`）→ PR4 `v0.4`（本次交付）

> **阶段边界声明**：本阶段（PR4 / `v0.4`）完全基于 30 题开发集（`benchmarks/dev_tasks_30.json`）完成“系统性错误审计 → 定向修复与语义校验 → 路由 v2 对比迭代 → 正式配置冻结”闭环。**默认配置保持完全离线（`cloud_model.enabled=false`，无 API 密钥即可运行全部核心离线功能、配置哈希验签与 67 项单元测试）**。文中严格区分“自动 `check_support` 支持性判定”与“人工引用支持率”，严格区分“程序严格约束通过率”与 PR5“人工盲评端到端成功率”。PR2 冻结的 60 题测试集（`benchmarks/test_tasks_60.json`，SHA-256 `9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03`）在本阶段**零读取、零调参、零运行**；PR5 主实验与消融及 PR6 最终复现均明确标为“计划”。

---

## 1. 摘要

本项目研究单用户中文课程资料场景下“本地小模型 + 可追溯 RAG + 受限工具与有界修复 + 预算约束云端协同”的质量—费用—延迟权衡。核心研究问题为：在相同资料、任务与工具条件下，受预算约束的云端升级机制能否提升本地小模型 Agent 的任务成功率，以及为此需要付出多少 API 调用、费用与等待时间。

- **阶段 1（PR1 / `v0.1`，已完成）**：完成 Python 3.12 + `uv.lock` 工程骨架、30 份开放许可中文大模型课程语料（含扫描件与 `/ToUnicode` 乱码 PDF 防护）、20 题本地模型探测（选定 `qwen3:8b` Q4_K_M 为主模型、`qwen3:4b` 为快速基线）、分块/top-k 对照及对照组 A（普通 RAG）30 题开发集基线。
- **阶段 2（PR2 / `v0.2`，已完成）**：完成显式状态机与受限工具集（对照组 B）、专用结构化输出 Schema 与安全 Markdown 导出、可取消 Streamlit 界面、30 题开发集 A/B 对比（严格约束通过率 `29/30` vs `24/30`）、5 例故障恢复验证（`5/5`）及 60 题冻结测试集（SHA-256 锁定）。
- **阶段 3（PR3 / `v0.3`，已完成）**：接入阿里云百炼单一兼容 API（`deepseek-v4.1-flash-1017`，价格表日期 `2026-12-08`），实现不可绕过预算账本与路由 v1（T1/T2/T3）、`local`/`hybrid`/`cloud` 三模式统一编排、5 例实机升级验证（`5/5`）与 12 题 A/B/C/D 对比（并诚实暴露路由 v1 漏检结构合法但语义/意图偏离样本的局限）。
- **阶段 4（PR4 / `v0.4`，本次交付）**：
  1. **开发集全量错误审计与定向改进决策**：逐句核验 PR1–PR3 全部 223 条真实“断言—引用”对与 `c450_o60` 原文（日志：`reports/pr4_dev_error_analysis.json`），证明对照组 B（30 题）虽有 `100%` 引用有效率与 `93.3%` 累计文档召回，但 **13/30 题（占 B 组全部审计问题实例的 72.2%）存在“引用 ID 有效但原文不支持断言”的语义缺陷**，外加 `dev_23` 规划意图分类错误。依据数据证据决定**不引入可选 BM25 混合检索**，集中修复 `dev_23` 意图优先级并构建引用支持性校验与路由 v2。
  2. **引用支持性校验器 `check_support` 与 100 条人工标注评测**：新增白名单受限工具 `check_support(claim, chunk_ids)`，由本地 `qwen3:8b` 进行结构化 NLI 判定（`supported` / `unsupported` / `uncertain`）。构建 100 条完全源自开发集真实输出的“断言—引用”人工核验集（`benchmarks/support_eval_dev_100.json`，SHA-256 `78efb43fb803...`，审阅表 `reports/PR4_SUPPORT_ANNOTATION_REVIEW.md`），对比 `single` 与 `batch` 模式后选定 **`single` 模式**：以 `unsupported` 为正类达到 **Precision `0.8333`、Recall `0.6579`、F1 `0.7353`**，三分类准确率 `0.7500`，对 50 条真实 `supported` 样本实现 **`0.0%` 零误报（0/50）**，单条中位延迟 `4.99 s`（显著优于 `batch` 模式的 F1 `0.5846` 与 `6.0%` 误报率）。
  3. **路由 v2、5 例实机验证与 30 题开发集 B / C-v1 / C-v2 两轮迭代对比**：
     - 在路由 v1（T1–T3）基础上新增 `v2_T4_support_unsupported`（支持性校验修复后仍不支持）与 `v2_T5_low_retrieval_confidence`（确认非拒答的综合任务 `top1 < 0.65` 且改写检索后仍低），支持通过配置 `router_version` 一键在 `v1`/`v2` 间切换，预算硬约束对新触发器完全生效；5 例实机专项验证达到 **5/5 通过**（总费用 `¥0.020502`）。
     - **完整保留开发集两轮迭代记录**：第一轮 C-v2（`reports/eval_dev_pr4_group_c_v2_iter1.json`）虽将事后不支持断言降至 `0/51`，但诚实暴露出“8 步上限截断第 3 条检索词”与“部分子细节缺失误丢弃完整结构化正文”两项工程缺陷，导致严格通过率一度降至 `26/30 (86.7%)`。针对性修复后执行第二轮 30 题全量复测（`reports/eval_dev_pr4_v1_v2_comparison.json`）：Group B（PR4）、C-v1 与 C-v2 严格约束通过率均达 **`29/30 (96.7%)`**（`dev_23` 已修复通过，累计文档召回均对齐为 `0.9133`，导出 `30/30`）；C-v2 自然触发 **5/30（16.7%）云端升级**（精准命中 B/C-v1 全部 3 例事后不支持题 `dev_15`/`dev_16`/`dev_23` 的 `v2_T4` 升级，以及 2 例低置信综合题 `dev_20`/`dev_24` 的 `v2_T5` 升级），将 24 题完成输出的事后 `check_support` 判定通过率由 B/C-v1 的 **`55/58 (94.83%)`（干净任务率 `87.5%`）提升至 `58/58 (100.0%)`（干净任务率 `100.0%`）**，总云端费用仅 **`¥0.056466`**（均摊 `¥0.001882`/题）；同时如实量化额外本地代价——增加 **+71 次本地调用**（其中 `check_support` 70 次，均值 `14.39 s`/题），中位端到端延迟由 `66.44 s` 升至 **`76.98 s`（+10.54 s / +15.9%）**，P95 延迟由 `85.34 s` 升至 `141.57 s`。
  4. **正式冻结 PR5 实验配置与防漂移哈希**：生成 `configs/frozen_pr5.yaml` 与 `configs/frozen_experiment_manifest.json`（总配置哈希 `292b182f19715a4a5d267e645f4633170043a81ce8963c5345ffff4309f42049`、Prompt 模板包哈希 `e5c4c79de1c0b2578ea5d7dee0fbea77ddffa9aa049b694bdc9649314ef36900`），通过 `scripts/freeze_config.py --verify` 与 **67/67 离线单元测试**自动守卫，为 PR5 60 题冻结主实验做好无漂移基线。

---

## 2. 课程要求对应与四阶段累计进度

| 课程要求 / 分值 | PR1–PR3（`v0.1`–`v0.3`）已交付 | PR4（`v0.4`）本次新增交付 |
| --- | --- | --- |
| 过程性迭代（30 分） | 工程骨架、乱码防护、SQLite 级联修复、预算账本解耦与 12 题 A/B/C/D 对比 | 30 题全量错误审计、修复 `dev_23` 意图优先级、保留并修复 C-v2 第一轮 `26/30 → 29/30` 两项真实工程缺陷（含两轮完整日志） |
| 完整性与复现性（20 分） | `uv.lock`、6 份离线样例、57 项单测、`demo_pr2/pr3` | 扩充至 **67 项离线单测**、新增 `demo_pr4.py`（支持 `--mock` 与实机）、`freeze_config.py` 冻结配置与 Prompt 哈希防漂移验签 |
| 技术深度与创新（30 分） | 本地模型基线、普通 RAG（A）、多步 Agent（B）、预算账本与路由 v1（C/D）、60 题冻结集 | 五类白名单工具新增 `check_support`（100 条人工标注评测 `single` vs `batch`）、路由 v2（T4/T5 + 配置切换 `v1`/`v2`）、30 题 B/C-v1/C-v2 同题量化代价分析 |
| 报告质量（15 分） | 阶段 1–3 报告与诚实局限分析 | 阶段 4 累计报告：可重算错误分类表、BM25 取舍依据、校验器 3×3 混淆矩阵与误判分析、路由 v2 两轮对比与延迟/调用开销拆分、PR5 冻结配置哈希表 |
| Demo 与展示（5 分） | Streamlit 三页面基础界面、PR2/PR3 共 8 张实机截图 | Streamlit 升级支持路由 `v1`/`v2` 热切换、`check_support` 逐条核验明细表、T4 演练开关与 PR5 冻结配置校验标识 |

---

## 3. 开发集系统性错误分类与改进决策

在 PR4 首步，我们重新索引 30 份语料（`c450_o60`，共 2,548 个分块），逐条提取 PR1–PR3 开发集原始日志中的全部 223 条真实“断言—引用”对（A 组 69 条、B 组 115 条、D 组 39 条），对照对应分块原文进行逐字语义核验，并结合程序约束与文档召回结果汇总可重算错误分类表（原始明细：`reports/pr4_dev_error_analysis.json`）：

| 评测组（样本量） | 程序严格失败题数 | 含任意审计问题题数 | `unsupported_citation`（引用不支持断言） | `retrieval_miss`（参考文档未全召回） | `format_or_count_error`（格式/数量错） | `plan_or_intent_error`（计划/意图错） | `false_refusal`（误拒答） | `tool_arg_or_call_error` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A：普通 RAG（30 题）** | 6 | 16（21 例） | 7 题（23.3% / 占 33.3%） | 8 题（26.7% / 占 38.1%） | 6 题（20.0% / 占 28.6%） | 0 | 0 | 0 |
| **B：纯本地 Agent PR2（30 题）** | 1 | 15（18 例） | **13 题（43.3% / 占 72.2%）** | 4 题（13.3% / 占 22.2%） | 0 | **1 题（3.3% / 占 5.6%）** | 0 | 0 |
| **C-v1：混合路由 v1 PR3（12 题）** | 1 | 6（7 例） | **5 题（41.7% / 占 71.4%）** | 1 题（8.3% / 占 14.3%） | 0 | 1 题（8.3% / 占 14.3%） | 0 | 0 |
| **D：云端参照 PR3（12 题）** | 1 | 5（5 例） | **0 题（0.0%）** | 3 题（25.0% / 占 60.0%） | 0 | 1 题（8.3% / 占 20.0%） | 1 题（8.3% / 占 20.0%） | 0 |

### 3.1 关键诊断结论与两项数据驱动决策

1. **主要失败根因在“语义支持性”而非“表层结构”**：多步 Agent（B 组）已完全消除 A 组的格式/数量错误（`6 → 0`），并将检索漏召回减半（`8 → 4`，累计 `DocRecall = 0.9333`、`KwRecall = 0.9667`），且工具调用错误率为 `0%`。但在 B 组剩余 18 例审计问题中，**高达 72.2%（13/30 题）是“引用 ID 合法存在，但原文并未实质支持该断言”**——典型子类包括：
   - **参数化无据扩写（`parametric_padding`）**：如 `dev_11` 仅引用概览句 `c0001` 却凭记忆补写 RoPE/RMSNorm/SwiGLU 机制，`dev_13` 补写原文不存在的“智能家居控制助手”；
   - **错引弱相关/残句/函数签名分块（`wrong_chunk_cited`）**：如 `dev_16` 第 1 题仅引用 7 行 PyTorch 函数签名 `llm_fund_ch04_transformer__c0024` 却解释 softmax 梯度消失原因，`dev_15` 引用单句小结 `c0039` 展开刷榜与交叉验证；
   - **事实反转或公式畸变（`factual_or_formula_error`）**：如 `dev_03` 将 KV Cache 错写为“显著降低显存占用”，`dev_20` 将 PDF 抽取的 ELO 分式畸变为 `EA = 11 + 10*(RB-RA)/400`；
   - **跨文档错误归因（`cross_doc_misattribution`）**：如 `dev_06` 将 Hello-Agents 的多头专家比喻归因于 Happy-LLM 掩码分块 `c0018`。
   - 相比之下，云端参照 D 在 12 题、39 条核验断言中实现 **0 例 `unsupported_citation`**，直接验证了“当本地小模型出现持续不支持断言时升级云端”的理论可行性。
2. **可选 BM25 混合检索的取舍决策（不引入）**：遵循实现方案“仅当错误分析显示检索漏召回是主要失败原因时才加入 BM25 混合检索”的准则，B 组 30 题累计文档召回已达 `93.3%`（25 道可答题中 21 题全召回）、关键词召回达 `96.7%`，4 例部分漏召回样本（`dev_08`/`21`/`22`/`25`）全部通过严格结构检查且仅 1 例叠加语义不支持。因此 PR4 **不引入 BM25 混合检索**，避免无益复杂度干扰消融对照。
3. **修复 `dev_23` 意图优先级错误**：修改 `infer_task_requirements()`，当任务明确含“计划/学习计划/复习计划”及天数约束（`days` 或 `N 天`）时优先判定为 `constrained_plan`，不再被句中附属短语“自测题方向”劫持为 `quiz_generation`。全量 30 题开发集意图回归测试（`tests/test_pr4_support_and_router_v2.py`）达到 **30/30 精确匹配**。

---

## 4. `check_support` 引用支持性校验器设计与 100 条人工标注评测

### 4.1 工具设计与提取机制

在 `tools/registry.py`（五类受限工具白名单）与 `agent/support_checker.py` 中新增 **`check_support(claim, chunk_ids)`**：
- **本地结构化 NLI 判定**：复用本地固定主模型 `qwen3:8b`（零新增模型下载、完全离线可运行），使用严格禁用外部常识脑补的系统 Prompt（`SUPPORT_CHECK_SYSTEM_PROMPT`），通过 Ollama JSON Schema 约束输出 `SupportJudgePayload(verdict ∈ {supported, unsupported, uncertain}, reason, evidence_quote)`。
- **确定性关键断言提取（`extract_key_claims`）**：按任务结构确定性抽取最多 `max_claims_per_task=3` 条关键“断言—引用分块”对（复习提纲按章节轮询抽取以覆盖各小节，跨文档比较按维度抽取，练习题按题抽取，学习计划按天抽取，单段问答按含引用句抽取），并计入任务步数与模型调用总上限，防止无限循环。

### 4.2 100 条开发集真实“断言—引用”人工核验集

从上述 223 条真实输出断言中抽取 **100 条自然发生的“断言—引用”对**（**零人工造假扰动**，覆盖全部 25 道可答开发题与 5 类可答任务，来源分布：A 组 31 条、B 组 63 条、D 组 6 条），经逐字比对 `c450_o60` 原文标注为：`supported = 50`、`unsupported = 38`（含 `parametric_padding` 16、`wrong_chunk_cited` 15、`factual_or_formula_error` 6、`cross_doc_misattribution` 1）、`uncertain = 12`。完整 100 行标注文件与人工审阅表见：
- 数据集：[benchmarks/support_eval_dev_100.json](../benchmarks/support_eval_dev_100.json)（SHA-256 `78efb43fb80382b6c84083e9313b047abfb7f337974123f95e64d5e59ef40b1f`）
- 逐条审阅表：[reports/PR4_SUPPORT_ANNOTATION_REVIEW.md](PR4_SUPPORT_ANNOTATION_REVIEW.md)

### 4.3 `single` 与 `batch` 模式实机对比及选型

在本地 `qwen3:8b` 上同条件运行两种调用模式（原始日志：`reports/pr4_support_checker_eval.json`、`reports/pr4_support_checker_eval_batch.json`）：

| 评测指标（100 条人工标注，正类=`unsupported`） | **`single` 模式（1 调用/条，选定）** | `batch` 模式（最多 3 条/调用） | 选型结论 |
| --- | ---: | ---: | --- |
| 模型调用次数 / 累计 Token（P / C） | 100 / 83,919 / 6,004 | 34 / 53,255 / 4,094 | `batch` 省调用但注意精度退化 |
| 单条中位耗时 / P95 耗时 | 4,990.6 ms / 7,533.2 ms | 4,147.2 ms / 5,187.2 ms | `single` 单条慢约 0.84 s |
| **`unsupported` Precision / Recall / F1** | **0.8333 / 0.6579 / 0.7353** | 0.7037 / 0.5000 / 0.5846 | **`single` F1 高出 +15.1 pp** |
| 非支持合并二分类（`unsup+unc`）P / R / F1 | **1.0000 / 0.6000 / 0.7500** | 0.8889 / 0.4800 / 0.6234 | `single` 对真实不支持/存疑精确率 100% |
| 三分类精确准确率（Exact 3-class Acc） | **0.7500** | 0.6600 | `single` 领先 +9.0 pp |
| **`supported` 样本误报率（False Alarm）** | **0.0000 (0/50)** | 0.0600 (3/50) | **`single` 零误伤正确断言，防止无效升级** |

**`single` 模式 3×3 混淆矩阵与按错误子类召回率**：

| 人工标注 \ 模型判定（`single`） | `supported` | `unsupported` | `uncertain` | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 人工 `supported` | **50** | **0** | 0 | 50 |
| 人工 `unsupported` | 13（FN） | **25（TP）** | 0 | 38 |
| 人工 `uncertain`（部分支持） | 7 | 5（FP） | 0 | 12 |
| **合计** | 70 | 30 | 0 | 100 |

- **按不支持子类召回**：`cross_doc_misattribution` **1/1（100.0%）**、`wrong_chunk_cited` **11/15（73.3%）**、`factual_or_formula_error` **4/6（66.7%）**、`parametric_padding` **9/16（56.25%）**。
- **典型误判与明确边界声明**：
  - **5 例 FP 全部来自人工 `uncertain` 样本（`sup_dev_040/041/042/046/050`）**，对 50 条明确 `supported` 样本误报率为 `0%`；这意味着触发路由 v2 T4 时几乎不会把完全忠实的回答误送云端。
  - **13 例 FN（漏检）揭示本地 8B 自校验天花板**：`qwen3:8b`（`think=false`）倾向做清晰二分类（从未输出 `uncertain`），在面对“主干被原文支持但夹带合理常识扩写”的 `parametric_padding`（如 `sup_dev_006` 智能家居例子、`sup_dev_015` RoPE 旋转解释）或局部事实反转（`sup_dev_010` KV Cache 降复杂度与“降显存”并列）时容易被自身预训练先验迷惑而漏判为 `supported`。
  - **核心声明**：由于存在 `34.2%` 的漏检率，**`check_support` 仅作为在线过滤与路由触发器，绝不替代 PR5 人工盲评的真实引用支持率**。

---

## 5. 路由 v2 设计、实机验证与 30 题开发集 B / C-v1 / C-v2 完整对比

### 5.1 路由 v2 触发器与开发集低置信阈值标定

路由 v2（`src/local_study_agent/agent/router.py`：`RouterV2` 继承 `RouterV1`，通过 `cloud_model.router_version: "v1" | "v2"` 切换）在 v1 的 T1–T3 基础上新增两类触发器：
- **`v2_T4_support_unsupported`**：`check_support` 判定存在 `unsupported` 断言 → 先执行本地有界恢复（可选定向改写检索 + 1 次本地支持性修复 + 复检 `check_support`）→ 若复检仍不支持且预算允许，仅上传当前步骤最多 6 个片段至云端重生成，云端输出**必须再过 `validate_result` 与 `check_support`**。
- **`v2_T5_low_retrieval_confidence`**：严格在 `checking_evidence` **确认非 `insufficient_evidence` 之后**触发，且仅作用于需多片段综合推理的任务类型（`cross_doc_compare` / `review_outline` / `quiz_generation` / `constrained_plan`）。按开发集 PR2 B 组分布标定阈值：5 道拒答题的 `top1_score` 全部位于 `[0.5126, 0.5474]`，而 25 道可答题位于 `[0.6081, 0.7666]`（P20 为 `0.6482`），据此固定 **`low_retrieval_score_threshold = 0.65`**。低于阈值时先在本地执行 1 次查询改写并补检，仅当改写后仍 `< 0.65` 且预算允许时触发 T5 升级；预算拒绝时平滑回退本地生成。

### 5.2 5 例真实“本地 + 云端”路由 v2 专项验证（5/5 通过）

运行 `uv run python scripts/eval.py --config configs/eval.yaml --group router-v2-verify`（日志：`reports/pr4_router_v2_verification.json`，总云端调用 2 次，总费用 `¥0.020502`）：

| 用例编号 | 验证目标 | 路由 | 实际状态 / 来源 | 本地(含校验) / 云端 | 触发编号 / 费用 | 耗时 | 判定 |
| --- | --- | :---: | --- | ---: | --- | ---: | :---: |
| `v2_01_t4_unsupported_to_cloud` | 本地支持性修复后仍不支持 → T4 升级云端并通过再校验 | `v2` | `completed` / `cloud_escalated` | 10 (6) / 1 | `v2_T4` / `¥0.006954` | 103.88 s | **通过** |
| `v2_02_t5_low_retrieval_to_cloud` | 综合计划改写检索后仍低置信 → T5 升级云端并通过再校验 | `v2` | `completed` / `cloud_escalated` | 5 (2) / 1 | `v2_T5` / `¥0.013548` | 70.38 s | **通过** |
| `v2_03_zero_budget_blocks_v2_t4` | T4 触发但预算 `¥0.00` → 零网络拦截，保留 `support_check.passed=False` | `v2` | `completed` / `local_only` | 7 (3) / **0** | `v2_T4 (denied: zero_budget)` / `¥0.00` | 50.02 s | **通过** |
| `v2_04_refusal_never_escalates_on_v2` | 语料外拒答题（`top1≈0.52 < 0.65`）在 v2 下诚实拒答，绝不触发 T5 | `v2` | `insufficient_evidence` / `local_only` | 2 (0) / **0** | 无 / `¥0.00` | 30.83 s | **通过** |
| `v2_05_v1_config_switch_ignores_t4` | 同题切换 `router_version="v1"` → 禁用支持性校验，不触发 T4 | `v1` | `completed` / `local_only` | 3 (0) / **0** | 无 / `¥0.00` | 59.21 s | **通过** |

### 5.3 30 题开发集 B / C-v1 / C-v2 全量对比与两轮迭代记录

在全部 30 题开发集（`benchmarks/dev_tasks_30.json`）上同条件运行 PR4 Group B、Group C-v1 与 Group C-v2（原始日志：`reports/eval_dev_pr4_group_b.json`、`reports/eval_dev_pr4_group_c_v1.json`、`reports/eval_dev_pr4_group_c_v2_iter1.json`、`reports/eval_dev_pr4_group_c_v2.json`、`reports/eval_dev_pr4_v1_v2_comparison.json`），并对三组最终输出施加完全一致的事后 `check_support` 审计以量化语义支持变化：

| 指标（30 题开发集严格同题） | Group B（PR4 纯本地） | Group C-v1（路由 v1） | C-v2 第一轮（修复前，留档） | **C-v2 第二轮（修复后，已冻结）** |
| --- | ---: | ---: | ---: | ---: |
| 累计文档召回（`DocRecall_all`） | 0.9133 | 0.9133 | 0.8800 | **0.9133** |
| 引用有效率（有效 / 总引用） | 100.0% (107/107) | 100.0% (107/107) | 100.0% (105/105) | **100.0% (107/107)** |
| 拒答准确率（5 道语料外题） | 100.0% (5/5) | 100.0% (5/5) | 100.0% (5/5) | **100.0% (5/5)** |
| 工具调用正确率 / 成功导出数 | 100% (168/168) / 30 | 100% (168/168) / 30 | 100% (178/178) / 29 | **100% (195/195) / 30** |
| **严格结构约束通过率** | **29/30 (96.7%)** | **29/30 (96.7%)** | 26/30 (86.7%) | **29/30 (96.7%)** |
| **事后 `check_support` 通过率（自动估计）** | 55/58 (94.83%) | 55/58 (94.83%) | 51/51 (100.0%) | **58/58 (100.0%)** |
| **事后零不支持断言任务率（完成题）** | 21/24 (87.5%) | 21/24 (87.5%) | 21/21 (100.0%) | **24/24 (100.0%)** |
| 本地独立完成率 / 云端升级率 | 96.7% / 0.0% | 96.7% / 0.0% | 83.3% / 13.3% (4 题) | **80.0% / 16.7% (5 题)** |
| 触发器分布 | 无 | 无 | 3×`v2_T4` + 1×`v2_T5` | **3×`v2_T4` + 2×`v2_T5`** |
| **云端调用总数 / 总费用 / 均摊每题** | 0 / ¥0.00 / ¥0.00 | 0 / ¥0.00 / ¥0.00 | 4 / ¥0.040640 / ¥0.001355 | **5 / ¥0.056466 / ¥0.001882** |
| **本地总调用（非校验 + `check_support`）** | 84 (84 + 0) | 84 (84 + 0) | 169 (93 + 76) | **155 (85 + 70)** |
| **新增本地调用代价（对比 C-v1）** | — | 基准 | +85 次（+2.83/题） | **+71 次（+2.37/题，其中校验 70 次）** |
| **`check_support` 专属耗时（均值/题）** | 0.00 s | 0.00 s | 15.33 s（总 460.0 s） | **14.39 s（总 431.8 s）** |
| **端到端中位耗时 / 均值 / P95** | 69.13 / 65.17 / 88.09 s | 66.44 / 63.15 / 85.34 s | 86.82 / 85.00 / 139.72 s | **76.98 / 79.61 / 141.57 s** |
| **新增延迟代价（中位 / 均值，对比 C-v1）** | — | 基准 | +20.38 s / +21.85 s | **+10.54 s (+15.9%) / +16.46 s** |

#### 5.3.1 完整开发集迭代复盘（为什么保留第一轮负结果并定向修复）

1. **第一轮 C-v2 暴露的两项真实工程缺陷（`26/30`）**：
   - **步骤上限挤压检索**：初版为在 `max_steps=8` 内给 `check_support` 预留步数，将 C-v2 初始检索查询强行由 3 条截断为 2 条，致使 3 主题任务（`dev_06` 漏 GQA、`dev_08` 漏 RRF、`dev_13` 漏 Reflection）的 `DocRecall_all` 降至 `0.8800`，且 `dev_06` 在云端再校验耗尽第 8 步而未能导出。
   - **部分子细节缺失误转全盘拒答**：在 `dev_06`/`08`/`11`/`13` 中，云端或本地模型实际上已输出含 3–6 个有效维度/章节与 4–6 条有效引用的完整结构化正文，仅因个别子细节未在 6 个上传分块中出现而勾选了 `insufficient_evidence=True`，`render_payload_to_markdown()` 直接丢弃整段正文并替换为拒答句，引发 4 例 `false_refusal`。
2. **两项定向修复与第二轮效果（`26/30 → 29/30`）**：
   - (a) 取消 C-v2 对初始检索词的截断（使 B / C-v1 / C-v2 执行完全一致的 3 轮初始检索），并在云端 `validate_result` 环节为 `export_markdown` 预留 1 步（满步时改走确定性无步校验 `validate_agent_output`，不绕过校验且确保 8 步内稳定导出）；
   - (b) 在 `render_payload_to_markdown()` 中区分“无有效内容/引用的真正拒答”与“已有充分引用主干但附个别子细节缺失（保留正文并附 `资料覆盖补充说明`）”，并在 T4/T5 云端反馈中明确该原则（零改动真正拒答逻辑，5/5 语料外拒答保持 100%）。
3. **第二轮 5 例自然云端升级逐题审计（全部精准命中真实痛点）**：

| 触发题目 | 触发器 | 本地问题 / 触发原因 | 云端结果与代价 | 实测收益 |
| --- | --- | --- | --- | --- |
| `dev_15_outline_llm_eval_challenges` | `v2_T4` | 本地引用 `c0039` 却列举该分块未提及的数据污染与计算公平性（B/C-v1 事后审计 3 例不支持之一） | `completed`，1 调用，`¥0.012162`，`157.0 s` | 云端改引匹配分块 `c0031`/`c0041` 并通过 `check_support` |
| `dev_16_quiz_attention` | `v2_T4` | 本地引用 7 行函数签名 `c0024` 编造 softmax 梯度消失解析（B/C-v1 3 例不支持之一） | `completed`，1 调用，`¥0.009120`，`122.7 s` | 云端严格依据 `c0024` 文档字符串出张量形状题并通过 `check_support` |
| `dev_23_plan_2day_agent` | `v2_T4` | 本地第 1 天要点引用 `c0122` 却含该分块未提及内容（B/C-v1 3 例不支持之一） | `completed`，1 调用，`¥0.012552`，`183.9 s` | 云端重整 2 天计划要点并全部通过 `check_support` |
| `dev_20_quiz_eval_metrics` | `v2_T5` | 综合出题任务 `top1=0.6255 < 0.65`（B 组曾出现 ELO 公式畸变风险） | `completed`，1 调用，`¥0.008886`，**`54.8 s`** | 云端生成忠实困惑度/pass@k 习题且耗时较本地（`76.9 s`）**反降 `22.1 s`** |
| `dev_24_plan_2day_posttrain` | `v2_T5` | 综合复习计划 `top1=0.6097 < 0.65` | `completed`，1 调用，`¥0.013746`，**`65.4 s`** | 云端高质量整合 RLHF/DPO/GRPO 两日计划并过 `check_support` |

4. **诚实保留的现存局限**：
   - **`dev_11` 在三组均误拒答（`29/30`）**：将 `check_support` 加入五类工具白名单后，`qwen3:8b` 在 `dev_11` 的第 3 条计划检索词微调为 `"GQA 大模型架构"`（`top1=0.617`），在 `checking_evidence` 阶段即主动拒答；按“拒答不升级”边界，路由 v2 不会干预前置拒答。这也直接印证了在 PR4 冻结完整 Prompt 与工具列表的必要性。
   - **尾延迟显著上升**：虽然 T5 升级缩短了 `dev_20`/`dev_24` 耗时，但 T4 升级需要经历“初检 + 本地修复 + 复检 + 云端生成 + 云端后检”，使 P95 端到端延迟由 `85.34 s` 升至 **`141.57 s`**（最高 `dev_23` 达 `183.9 s`）。
   - **自动校验不能等同人工支持率**：`58/58 (100.0%)` 为本地 8B 校验器自身估计；受限于其 65.79% 的不支持召回率，对隐蔽的参数化补写仍存在漏检风险，最终真实引用支持率须在 PR5 60 题冻结测试集的人工盲评中检验。

### 5.4 实机演示脚本与界面更新

- **PR4 四场景演示脚本（`scripts/demo_pr4.py`）**：支持 `--mock` 离线零密钥复现与实机本地+云端运行（覆盖 `dev_23` 意图修复、T4 不支持升级、T5 低置信升级及 `¥0.00` 零预算阻断 T4），实机运行记录保存于 `reports/demo_pr4_transcript.json`（4/4 场景全部通过并导出 Markdown，累计 3 次云端调用、总费用 `¥0.028216`：场景 1 正确识别为 `constrained_plan` 并完成 `v2_T5` 升级 `¥0.009640`，场景 2 复现 `v2_T4` 升级并过云端再校验 `¥0.008734`，场景 3 复现 `v2_T5` 综合计划升级 `¥0.009842`，场景 4 预算 `¥0.00` 拦截 `v2_T4` 实现 `0` 次云端请求与 `¥0.000000` 费用）。
- **Streamlit 本地界面（`app.py`）**：升级至 `v0.4`，在保持默认 `local` 完全离线的前提下，新增 `hybrid` 模式下的路由 `v1` / `v2` 热切换、`local` 模式可选 `check_support` 开关、`check_support` 逐条核验明细表、T4 升级演练开关及侧边栏 PR5 冻结配置哈希校验标识。

---

## 6. PR5 正式实验配置冻结与防漂移哈希清单

按照 PR4 验收要求，现正式冻结用于 PR5 60 题主实验（A/B/C-v1/C-v2/D）与三项消融（去修复 / 云端预算 0-1-2 / 路由 v1 vs v2）的全部模型 digest、Prompt 模板、检索/校验/路由参数与基准集哈希：

- **冻结配置文件**：[configs/frozen_pr5.yaml](../configs/frozen_pr5.yaml)
- **冻结哈希清单**：[configs/frozen_experiment_manifest.json](../configs/frozen_experiment_manifest.json)
- **验签脚本与单测**：`uv run python scripts/freeze_config.py --verify` 与 `tests/test_benchmarks.py`（已纳入 `uv run pytest` **67/67 通过**）

| 冻结项 | 固定值 / 路径 | SHA-256 / 校验标识 |
| --- | --- | --- |
| **PR5 冻结配置总哈希** | `v0.4-pr5-frozen`（配置 + Prompt + 工具列表 + 数据集） | `292b182f19715a4a5d267e645f4633170043a81ce8963c5345ffff4309f42049` |
| **Prompt 模板包哈希** | 7 组 Agent + `check_support` 模板 | `e5c4c79de1c0b2578ea5d7dee0fbea77ddffa9aa049b694bdc9649314ef36900` |
| 本地主模型 / 快速基线 | `qwen3:8b` / `qwen3:4b`（`num_ctx=4096, T=0.0, seed=42, think=false`） | `500a1f067a9f...` / `359d7dd4bcda...` |
| 云端协同模型与价格表 | 阿里云百炼 `deepseek-v4.1-flash-1017`（`enable_thinking=false`） | 价格表 `2026-12-08`（¥2.00/M 输入，¥8.00/M 输出） |
| 检索与分块参数 | `BAAI/bge-small-zh-v1.5`、`c450_o60`、`top_k=5`、`min_score=0.35`、`bm25=false` | `corpus_manifest.json`: `89df951b8010c5e3...` |
| `check_support` 与路由 v2 | `mode="single"`, `max_claims=3`, `low_retrieval_score_threshold=0.65` | `max_steps=8, max_retries=1, max_cloud_calls=2, ¥0.50/题, ¥50.00/实验` |
| **60 题冻结测试集** | `benchmarks/test_tasks_60.json`（PR2 冻结，PR4 零触碰） | `9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03` |
| 100 条支持性人工标注集 | `benchmarks/support_eval_dev_100.json` | `78efb43fb80382b6c84083e9313b047abfb7f337974123f95e64d5e59ef40b1f` |

---

## 7. 复现命令与后续阶段计划

完整复现说明见 [docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md)：

```bash
# 离线核心复现（无需任何 API 密钥）
uv sync --frozen
./scripts/start_local_model.sh
uv run python scripts/doctor.py
uv run python scripts/freeze_config.py --verify
uv run python scripts/ingest.py --input data/sample
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"
uv run python scripts/demo_pr4.py --mock
uv run pytest

# 本地 100 条校验器评测（纯离线 Ollama，¥0.00）
uv run python scripts/eval.py --config configs/eval.yaml --group support-eval

# 启用 .env 后复现 PR4 路由 v2 实机验证、演示与 30 题开发集 B/C-v1/C-v2 对比
uv run python scripts/demo_pr4.py
uv run python scripts/eval.py --config configs/eval.yaml --group router-v2-verify
uv run python scripts/eval.py --config configs/eval.yaml --group pr4-all
uv run python scripts/eval.py --config configs/eval.yaml --group pr4-compare-only
uv run streamlit run app.py
```

### 后续阶段计划（计划）

- **PR5（`v0.5`，计划）**：严格使用本次冻结的 `configs/frozen_pr5.yaml`（SHA-256 `292b182f1971...`）在 PR2 已冻结的 60 题测试集（SHA-256 `9b7ce7385eb8...`）上执行 A/B/C-v1/C-v2/D 主实验与三项消融（去修复 / 云端预算 0-1-2 / 路由 v1 vs v2），开展人工盲评以获取真实端到端成功率与人工引用支持率，并深入分析至少 5 个代表性失败案例。
- **PR6（`v1.0`，计划）**：功能冻结、在全新虚拟环境中按 README 完成端到端复现验证、录制 3–5 分钟完整 Demo 视频、定稿最终课程报告并提交最终课程 PR。

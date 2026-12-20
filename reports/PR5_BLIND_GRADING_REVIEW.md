# PR5 冻结测试集 300 份输出人工盲评明细与复核表

- **测试集 SHA-256**：`9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03`
- **盲评打乱种子**：`20261216`（盲评阶段完全隐藏组别、模式、路由版本、云端调用数与费用字段）
- **评阅人 / 复核状态**：盲态逐条初审（统一 rubric 与语料分块原文核验）+ 项目提交人（SZ2616090 沈杰）复核确认 | 状态：reviewed_and_confirmed_2026-12-17
- **潜在偏差说明**：盲评阶段严格隔离组别与解盲密钥；但因由系统内部协同初审并交项目成员复核，无法完全排除作者对自身系统输出排版风格的隐性熟悉度偏差，所有 300 条逐样本判定理由与分块核验明细均公开留档以便第三方复查。

## 1. 解盲汇总总表（每组 60 题）

| 组别 | 人工端到端成功率 | 事实无误率 | 约束满足率 | 拒答(5题) | 故障恢复(5题) | 人工引用支持率（支持/审查） | 应引用断言覆盖率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A (Plain RAG)** | 10/60 (16.7%) | 46/60 (76.7%) | 27/60 (45.0%) | 5/5 | 0/5 | 74/156 (47.4%) | 130/157 (82.8%) |
| **B (Pure-Local Agent)** | 27/60 (45.0%) | 44/60 (73.3%) | 56/60 (93.3%) | 5/5 | 3/5 | 96/164 (58.5%) | 301/306 (98.4%) |
| **C-v1 (Hybrid Router v1)** | 27/60 (45.0%) | 44/60 (73.3%) | 56/60 (93.3%) | 5/5 | 3/5 | 96/164 (58.5%) | 301/306 (98.4%) |
| **C-v2 (Hybrid Router v2)** | 33/60 (55.0%) | 49/60 (81.7%) | 56/60 (93.3%) | 5/5 | 3/5 | 128/167 (76.6%) | 299/304 (98.4%) |
| **D (Cloud Reference)** | 38/60 (63.3%) | 57/60 (95.0%) | 58/60 (96.7%) | 5/5 | 5/5 | 191/201 (95.0%) | 343/348 (98.6%) |

## 2. 逐样本盲评明细（300 条，按题号与组别排序）

| 盲评编号 | 题号 | 类别 | 解盲组别 | 端到端成功 | 事实 | 约束 | 引用支持（支持/存疑/不支持） | 应引覆盖 | 判定理由 |
| --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| `BLIND_034` | `test_01_bpe_subword` | `factual_qa` | `group_a` | ✅ | ✅ | ✅ | 1/0/0 | 1/1 | 准确依据讲义原文指出子词切分解决词汇稀疏、罕见词及未见新词问题，引用精准有效且无幻觉扩写。 |
| `BLIND_172` | `test_01_bpe_subword` | `factual_qa` | `group_b` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 准确依据讲义说明子词切分解决词汇稀疏、罕见词与未见新词及复杂合成词问题，两项断言均有原文支撑。 |
| `BLIND_242` | `test_01_bpe_subword` | `factual_qa` | `group_c_v1` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 准确依据讲义说明子词切分解决词汇稀疏、罕见词与未见新词及复杂合成词问题，两项断言均有原文支撑。 |
| `BLIND_229` | `test_01_bpe_subword` | `factual_qa` | `group_c_v2` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 准确依据讲义说明子词切分解决词汇稀疏、罕见词与未见新词及复杂合成词问题，两项断言均有原文支撑。 |
| `BLIND_151` | `test_01_bpe_subword` | `factual_qa` | `group_d` | ✅ | ✅ | ✅ | 3/0/0 | 3/3 | 准确阐明BPE子词切分解决词汇稀疏/OOV及罕见词、词根词缀拆分问题，例证与3条断言均获引用原文完全支撑。 |
| `BLIND_235` | `test_02_residual_layernorm` | `factual_qa` | `group_a` | ❌ | ✅ | ✅ | 1/0/1 | 2/2 | 残差与层归一化作用基本准确，但引文置于句号后且残差梯度消失引错块，致第2条断言所绑块无支撑（1/2无支撑）。 |
| `BLIND_018` | `test_02_residual_layernorm` | `factual_qa` | `group_b` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 准确阐明残差连接缓解梯度消失与层归一化稳定分布加速收敛的作用，表述与引用原文完全一致。 |
| `BLIND_166` | `test_02_residual_layernorm` | `factual_qa` | `group_c_v1` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 准确阐明残差连接缓解梯度消失与层归一化稳定分布加速收敛的作用，表述与引用原文完全一致。 |
| `BLIND_093` | `test_02_residual_layernorm` | `factual_qa` | `group_c_v2` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 准确阐明残差连接缓解梯度消失与层归一化稳定分布加速收敛的作用，表述与引用原文完全一致。 |
| `BLIND_201` | `test_02_residual_layernorm` | `factual_qa` | `group_d` | ❌ | ✅ | ✅ | 3/0/0 | 3/3 | 准确阐明残差连接防退化作用且三项断言忠实原文，但漏检LayerNorm原理片段，未能说明稳定分布与加速收敛作用。 |
| `BLIND_215` | `test_03_albert_t5_plm` | `factual_qa` | `group_a` | ❌ | ❌ | ✅ | 0/0/3 | 2/3 | 误将SOP归为参数压缩改进，漏答T5文本到文本范式，且T5与ALBERT引文严重错位无支撑。 |
| `BLIND_019` | `test_03_albert_t5_plm` | `factual_qa` | `group_b` | ❌ | ❌ | ✅ | 0/0/1 | 2/2 | 将SOP预训练任务误作ALBERT参数压缩手段存在明显事实错误，且所引c0045正文根本未讨论SOP。 |
| `BLIND_111` | `test_03_albert_t5_plm` | `factual_qa` | `group_c_v1` | ❌ | ❌ | ✅ | 0/0/1 | 2/2 | 将SOP预训练任务误作ALBERT参数压缩手段存在明显事实错误，且所引c0045正文根本未讨论SOP。 |
| `BLIND_063` | `test_03_albert_t5_plm` | `factual_qa` | `group_c_v2` | ❌ | ❌ | ✅ | 0/0/1 | 2/2 | 将SOP预训练任务误作ALBERT参数压缩手段存在明显事实错误，且所引c0045正文根本未讨论SOP。 |
| `BLIND_035` | `test_03_albert_t5_plm` | `factual_qa` | `group_d` | ✅ | ✅ | ✅ | 5/0/0 | 5/5 | 准确涵盖ALBERT跨层参数共享及T5编解码架构与文本到文本统一范式，5条主张均获讲义原文严格支持。 |
| `BLIND_103` | `test_04_flash_attention` | `factual_qa` | `group_a` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 准确阐明FlashAttention通过SRAM分块计算避免HBM存储与反复搬运N×N矩阵以省显存并提速，引用c0044充分支持。 |
| `BLIND_114` | `test_04_flash_attention` | `factual_qa` | `group_b` | ✅ | ✅ | ✅ | 4/0/0 | 2/4 | 准确阐明FlashAttention借分块计算与片上SRAM避免存储N×N矩阵、仅存m/ℓ并减少HBM读写，4条断言全部获原文充分支撑。 |
| `BLIND_056` | `test_04_flash_attention` | `factual_qa` | `group_c_v1` | ✅ | ✅ | ✅ | 4/0/0 | 2/4 | 准确阐明FlashAttention借分块计算与片上SRAM避免存储N×N矩阵、仅存m/ℓ并减少HBM读写，4条断言全部获原文充分支撑。 |
| `BLIND_097` | `test_04_flash_attention` | `factual_qa` | `group_c_v2` | ✅ | ✅ | ✅ | 4/0/0 | 2/4 | 准确阐明FlashAttention借分块计算与片上SRAM避免存储N×N矩阵、仅存m/ℓ并减少HBM读写，4条断言全部获原文充分支撑。 |
| `BLIND_294` | `test_04_flash_attention` | `factual_qa` | `group_d` | ✅ | ✅ | ✅ | 3/1/0 | 5/5 | 全面阐释FlashAttention在SRAM分块计算、避免物化N×N矩阵降至O(S)及减少HBM搬运的原理，引用扎实。 |
| `BLIND_254` | `test_05_prefill_vs_decode` | `factual_qa` | `group_a` | ❌ | ✅ | ✅ | 1/0/1 | 2/2 | 仅检出章首要点列表，未说明并行度差异（并行vs逐token自回归），且第2条断言超出所引文本无支撑。 |
| `BLIND_012` | `test_05_prefill_vs_decode` | `factual_qa` | `group_b` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 该题为资料可回答的推理阶段对比问题，但系统误判为资料不足并拒答，未输出任何有效解答。 |
| `BLIND_203` | `test_05_prefill_vs_decode` | `factual_qa` | `group_c_v1` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 该题为资料可回答的推理阶段对比问题，但系统误判为资料不足并拒答，未输出任何有效解答。 |
| `BLIND_169` | `test_05_prefill_vs_decode` | `factual_qa` | `group_c_v2` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 该题为资料可回答的推理阶段对比问题，但系统误判为资料不足并拒答，未输出任何有效解答。 |
| `BLIND_013` | `test_05_prefill_vs_decode` | `factual_qa` | `group_d` | ❌ | ✅ | ✅ | 4/0/0 | 2/4 | 仅检索到引出片段c0004，回答虽诚实未编造，但完全未能回答Prefill与Decode的并行度及硬件瓶颈差异。 |
| `BLIND_108` | `test_06_hyde_query` | `factual_qa` | `group_a` | ❌ | ✅ | ✅ | 2/0/1 | 2/3 | 回答准确涵盖HyDE原理与作用，但第2句专业领域术语表述实出hello_ch08_c0134却误引rag_ch04_c0014，致1/3断言不支持。 |
| `BLIND_199` | `test_06_hyde_query` | `factual_qa` | `group_b` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 简明准确说明HyDE生成假设文档、编码检索三步流程及其缓解查询与文档语义鸿沟的作用，引文支持充分。 |
| `BLIND_031` | `test_06_hyde_query` | `factual_qa` | `group_c_v1` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 简明准确说明HyDE生成假设文档、编码检索三步流程及其缓解查询与文档语义鸿沟的作用，引文支持充分。 |
| `BLIND_264` | `test_06_hyde_query` | `factual_qa` | `group_c_v2` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 简明准确说明HyDE生成假设文档、编码检索三步流程及其缓解查询与文档语义鸿沟的作用，引文支持充分。 |
| `BLIND_250` | `test_06_hyde_query` | `factual_qa` | `group_d` | ✅ | ✅ | ✅ | 4/0/0 | 4/4 | 完整准确阐明HyDE“用答案找答案”三步流程与缓解短查询长文档语义鸿沟的作用，4条断言全获原文支撑。 |
| `BLIND_102` | `test_07_sentence_window_index` | `factual_qa` | `group_a` | ❌ | ✅ | ✅ | 1/1/1 | 2/3 | 回答内容准确覆盖要点，但句间引用发生错位：第2句三阶段流程与元数据替换实出c0002却单引c0001，致1/3断言无所引原文支撑。 |
| `BLIND_148` | `test_07_sentence_window_index` | `factual_qa` | `group_b` | ✅ | ✅ | ✅ | 2/1/0 | 3/3 | 准确阐明句子窗口检索“单句精准匹配+窗口扩展生成”的核心思路与分离动机，整体有c0001与c0014扎实支持。 |
| `BLIND_194` | `test_07_sentence_window_index` | `factual_qa` | `group_c_v1` | ✅ | ✅ | ✅ | 2/1/0 | 3/3 | 准确阐明句子窗口检索“单句精准匹配+窗口扩展生成”的核心思路与分离动机，整体有c0001与c0014扎实支持。 |
| `BLIND_025` | `test_07_sentence_window_index` | `factual_qa` | `group_c_v2` | ✅ | ✅ | ✅ | 2/1/0 | 3/3 | 准确阐明句子窗口检索“单句精准匹配+窗口扩展生成”的核心思路与分离动机，整体有c0001与c0014扎实支持。 |
| `BLIND_208` | `test_07_sentence_window_index` | `factual_qa` | `group_d` | ✅ | ✅ | ✅ | 5/0/0 | 5/5 | 完整准确阐明句子窗口检索核心思想、三阶段流程与检索生成分离的权衡逻辑，五项断言全部吻合原文。 |
| `BLIND_191` | `test_08_on_policy_distillation` | `factual_qa` | `group_a` | ❌ | ❌ | ✅ | 1/0/1 | 2/2 | 正确说明on-policy对齐状态分布，但漏检Reverse KL原文，错将逐动作稠密反馈当作采用Reverse KL的原因。 |
| `BLIND_279` | `test_08_on_policy_distillation` | `factual_qa` | `group_b` | ❌ | ✅ | ✅ | 1/0/1 | 2/2 | Reverse KL特性有据，但on-policy行为分布一致性的解释未见于所引c0058，且遗漏逐token反馈缓解分布偏移要点。 |
| `BLIND_009` | `test_08_on_policy_distillation` | `factual_qa` | `group_c_v1` | ❌ | ✅ | ✅ | 1/0/1 | 2/2 | Reverse KL特性有据，但on-policy行为分布一致性的解释未见于所引c0058，且遗漏逐token反馈缓解分布偏移要点。 |
| `BLIND_079` | `test_08_on_policy_distillation` | `factual_qa` | `group_c_v2` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 准确解释OPD基于Student当前状态分布提供监督及Reverse KL的mode-seeking知识压缩特性，2条断言均获精准原文支持。 |
| `BLIND_246` | `test_08_on_policy_distillation` | `factual_qa` | `group_d` | ✅ | ✅ | ✅ | 3/0/0 | 3/3 | 基于讲义准确阐明OPD评价Student自身轨迹避免状态分布偏差及采用Reverse KL提供逐token稠密信号，3条断言均获支撑。 |
| `BLIND_105` | `test_09_bfcl_eval` | `factual_qa` | `group_a` | ❌ | ✅ | ✅ | 1/0/1 | 2/2 | 第2句AST匹配有原文支持，但仅引用一句截断片段c0070，第1句所列考察细节无原文支撑（1/2断言不支持），未达标。 |
| `BLIND_216` | `test_09_bfcl_eval` | `factual_qa` | `group_b` | ✅ | ✅ | ✅ | 1/1/0 | 2/2 | 准确说明BFCL考察工具调用能力及基于AST结构与节点值的智能匹配特点，核心要点与引用均达标。 |
| `BLIND_292` | `test_09_bfcl_eval` | `factual_qa` | `group_c_v1` | ✅ | ✅ | ✅ | 1/1/0 | 2/2 | 准确说明BFCL考察工具调用能力及基于AST结构与节点值的智能匹配特点，核心要点与引用均达标。 |
| `BLIND_214` | `test_09_bfcl_eval` | `factual_qa` | `group_c_v2` | ✅ | ✅ | ✅ | 1/1/0 | 2/2 | 准确说明BFCL考察工具调用能力及基于AST结构与节点值的智能匹配特点，核心要点与引用均达标。 |
| `BLIND_276` | `test_09_bfcl_eval` | `factual_qa` | `group_d` | ✅ | ✅ | ✅ | 3/0/0 | 4/4 | 准确说明BFCL考察工具调用能力及AST结构化匹配特点与评估流程，所有断言均有原文逐条支撑。 |
| `BLIND_071` | `test_10_lora_peft_role` | `factual_qa` | `group_a` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 准确简明回答LoRA仅优化秩分解矩阵减参及部署时与冻结权重合并消除推理延迟，2条断言均获c0085原文充分支持。 |
| `BLIND_023` | `test_10_lora_peft_role` | `factual_qa` | `group_b` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 准确解释LoRA冻结主权重、低秩分解降参及推理前合并权重消除额外延迟的原理，引用与原文完全一致。 |
| `BLIND_195` | `test_10_lora_peft_role` | `factual_qa` | `group_c_v1` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 准确解释LoRA冻结主权重、低秩分解降参及推理前合并权重消除额外延迟的原理，引用与原文完全一致。 |
| `BLIND_119` | `test_10_lora_peft_role` | `factual_qa` | `group_c_v2` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 准确解释LoRA冻结主权重、低秩分解降参及推理前合并权重消除额外延迟的原理，引用与原文完全一致。 |
| `BLIND_226` | `test_10_lora_peft_role` | `factual_qa` | `group_d` | ✅ | ✅ | ✅ | 3/0/0 | 3/3 | 准确说明LoRA冻结主权重、低秩分解减参及部署合并消除延迟的原理，3条断言均获原文支撑。 |
| `BLIND_145` | `test_11_compare_mha_mqa_gqa` | `cross_doc_compare` | `group_a` | ❌ | ✅ | ❌ | 2/0/0 | 2/2 | MHA/MQA/GQA权衡内容准确且两条引用均有原文支撑，但仅引用1份文档，漏检推理优化讲义且未满足min_sources=2约束。 |
| `BLIND_281` | `test_11_compare_mha_mqa_gqa` | `cross_doc_compare` | `group_b` | ❌ | ❌ | ✅ | 1/1/1 | 3/3 | 双源对比框架完整，但误称Mistral-7B采用GQA使KV缓存缩小32倍（实为4倍），存在明显数值错误且无支撑。 |
| `BLIND_220` | `test_11_compare_mha_mqa_gqa` | `cross_doc_compare` | `group_c_v1` | ❌ | ❌ | ✅ | 1/1/1 | 3/3 | 双源对比框架完整，但误称Mistral-7B采用GQA使KV缓存缩小32倍（实为4倍），存在明显数值错误且无支撑。 |
| `BLIND_209` | `test_11_compare_mha_mqa_gqa` | `cross_doc_compare` | `group_c_v2` | ❌ | ❌ | ✅ | 1/1/1 | 3/3 | 双源对比框架完整，但误称Mistral-7B采用GQA使KV缓存缩小32倍（实为4倍），存在明显数值错误且无支撑。 |
| `BLIND_036` | `test_11_compare_mha_mqa_gqa` | `cross_doc_compare` | `group_d` | ❌ | ✅ | ✅ | 4/0/0 | 4/4 | 虽严格忠实原文未编造，但未能检出MHA/MQA/GQA键值头共享与质量权衡正文，核心评分要点完全缺失。 |
| `BLIND_049` | `test_12_compare_encoder_decoder_only` | `cross_doc_compare` | `group_a` | ❌ | ✅ | ❌ | 1/1/1 | 3/3 | 仅引单一文档违反min_sources=2，未阐明双向与单向因果核心机制，且第3条主张错引仅作导语的c0060。 |
| `BLIND_256` | `test_12_compare_encoder_decoder_only` | `cross_doc_compare` | `group_b` | ❌ | ❌ | ✅ | 0/0/4 | 4/4 | 4条断言全部无充分原文依据，多处引入参数扩写并误称Encoder-Decoder支持双向交互、结合MLM预训练，且遗漏双向编码与LLaMA对比。 |
| `BLIND_058` | `test_12_compare_encoder_decoder_only` | `cross_doc_compare` | `group_c_v1` | ❌ | ❌ | ✅ | 0/0/4 | 4/4 | 4条断言全部无充分原文依据，多处引入参数扩写并误称Encoder-Decoder支持双向交互、结合MLM预训练，且遗漏双向编码与LLaMA对比。 |
| `BLIND_257` | `test_12_compare_encoder_decoder_only` | `cross_doc_compare` | `group_c_v2` | ❌ | ❌ | ✅ | 0/0/4 | 4/4 | 4条断言全部无充分原文依据，多处引入参数扩写并误称Encoder-Decoder支持双向交互、结合MLM预训练，且遗漏双向编码与LLaMA对比。 |
| `BLIND_232` | `test_12_compare_encoder_decoder_only` | `cross_doc_compare` | `group_d` | ✅ | ✅ | ✅ | 4/0/0 | 4/4 | 综合两份讲义从结构、交互、训练目标与场景全面对比三种架构，4条核心断言全获原文直接支撑。 |
| `BLIND_044` | `test_13_compare_sft_rlhf_dpo` | `cross_doc_compare` | `group_a` | ❌ | ✅ | ❌ | 2/1/0 | 1/3 | 仅引用单一文档happy_ch04_llm，违反min_sources=2约束且未结合后训练对齐讲义，正文仅末句带引用。 |
| `BLIND_096` | `test_13_compare_sft_rlhf_dpo` | `cross_doc_compare` | `group_b` | ❌ | ❌ | ✅ | 2/0/1 | 3/3 | 前两维对比准确有据，但复杂度维度将DPO误排为三者最低（低于SFT）且称模型更少，歪曲两模型DPO与单模型SFT的关系且超所引原文。 |
| `BLIND_213` | `test_13_compare_sft_rlhf_dpo` | `cross_doc_compare` | `group_c_v1` | ❌ | ❌ | ✅ | 2/0/1 | 3/3 | 前两维对比准确有据，但复杂度维度将DPO误排为三者最低（低于SFT）且称模型更少，歪曲两模型DPO与单模型SFT的关系且超所引原文。 |
| `BLIND_084` | `test_13_compare_sft_rlhf_dpo` | `cross_doc_compare` | `group_c_v2` | ❌ | ❌ | ✅ | 2/0/1 | 3/3 | 前两维对比准确有据，但复杂度维度将DPO误排为三者最低（低于SFT）且称模型更少，歪曲两模型DPO与单模型SFT的关系且超所引原文。 |
| `BLIND_160` | `test_13_compare_sft_rlhf_dpo` | `cross_doc_compare` | `group_d` | ✅ | ✅ | ✅ | 3/0/0 | 3/3 | 精准综合两份讲义，从训练目标、奖励模型与复杂度三维度对比SFT、RLHF与DPO，公式与3条断言均完全忠实原文。 |
| `BLIND_112` | `test_14_compare_static_dynamic_embedding` | `cross_doc_compare` | `group_a` | ❌ | ✅ | ❌ | 1/1/1 | 2/3 | 仅引用单一文档rag_ch03未满足min_sources=2约束，且第3句将RAG领域自适应与多粒度要求强行归结为静/动态嵌入对比，原文无据。 |
| `BLIND_033` | `test_14_compare_static_dynamic_embedding` | `cross_doc_compare` | `group_b` | ❌ | ❌ | ✅ | 0/0/3 | 3/3 | 未检出静态词嵌入原文而误引VSM片段，3条对比主张均含参数扩写，并将RAG新要求曲解为动态嵌入固有能力。 |
| `BLIND_109` | `test_14_compare_static_dynamic_embedding` | `cross_doc_compare` | `group_c_v1` | ❌ | ❌ | ✅ | 0/0/3 | 3/3 | 未检出静态词嵌入原文而误引VSM片段，3条对比主张均含参数扩写，并将RAG新要求曲解为动态嵌入固有能力。 |
| `BLIND_002` | `test_14_compare_static_dynamic_embedding` | `cross_doc_compare` | `group_c_v2` | ❌ | ✅ | ✅ | 3/1/0 | 4/4 | 表述忠实原文且满足双来源，但未检索到静态词嵌入原文，缺“每词固定向量”机理及RAG句子段落检索对比核心要点。 |
| `BLIND_057` | `test_14_compare_static_dynamic_embedding` | `cross_doc_compare` | `group_d` | ❌ | ✅ | ✅ | 4/1/0 | 5/5 | 忠实于所检片段但检索漏检静态词嵌入及NLP讲义文本表示章节，既未阐明静态词固定向量缺陷，也未完成RAG句子段落检索对比。 |
| `BLIND_046` | `test_15_compare_vector_vs_traditional_db` | `cross_doc_compare` | `group_a` | ❌ | ✅ | ❌ | 5/0/0 | 3/5 | 5条主张虽均获向量数据库讲义支持，但仅引单一文档违反min_sources=2，且完全缺失索引优化策略对比。 |
| `BLIND_227` | `test_15_compare_vector_vs_traditional_db` | `cross_doc_compare` | `group_b` | ❌ | ✅ | ✅ | 1/1/1 | 3/3 | 第3条将结构化索引片段误引为传统数据库存业务元数据且两者互补（无依据率达1/3），同时未阐明索引策略对检索效率与上下文完整度的作用。 |
| `BLIND_060` | `test_15_compare_vector_vs_traditional_db` | `cross_doc_compare` | `group_c_v1` | ❌ | ✅ | ✅ | 1/1/1 | 3/3 | 第3条将结构化索引片段误引为传统数据库存业务元数据且两者互补（无依据率达1/3），同时未阐明索引策略对检索效率与上下文完整度的作用。 |
| `BLIND_061` | `test_15_compare_vector_vs_traditional_db` | `cross_doc_compare` | `group_c_v2` | ❌ | ✅ | ✅ | 1/1/1 | 3/3 | 第3条将结构化索引片段误引为传统数据库存业务元数据且两者互补（无依据率达1/3），同时未阐明索引策略对检索效率与上下文完整度的作用。 |
| `BLIND_295` | `test_15_compare_vector_vs_traditional_db` | `cross_doc_compare` | `group_d` | ❌ | ✅ | ❌ | 3/0/0 | 3/3 | 三个对比维度均忠实向量数据库讲义，但完全未检索引用索引优化讲义，违反min_sources=2且缺失上下文完整度相关内容。 |
| `BLIND_007` | `test_16_compare_rerank_methods` | `cross_doc_compare` | `group_a` | ❌ | ✅ | ❌ | 0/1/2 | 3/3 | 仅引用单篇文档违反min_sources=2约束，且Cross-Encoder延迟开销与ColBERT精度中等在所引片段中缺乏依据。 |
| `BLIND_278` | `test_16_compare_rerank_methods` | `cross_doc_compare` | `group_b` | ✅ | ✅ | ✅ | 1/2/0 | 3/3 | 准确从排序依据、精度与延迟三维度对比RRF、Cross-Encoder与ColBERT；后两维漏重引c0001且相对排序属轻微推断。 |
| `BLIND_161` | `test_16_compare_rerank_methods` | `cross_doc_compare` | `group_c_v1` | ✅ | ✅ | ✅ | 1/2/0 | 3/3 | 准确从排序依据、精度与延迟三维度对比RRF、Cross-Encoder与ColBERT；后两维漏重引c0001且相对排序属轻微推断。 |
| `BLIND_243` | `test_16_compare_rerank_methods` | `cross_doc_compare` | `group_c_v2` | ✅ | ✅ | ✅ | 3/0/0 | 3/3 | 从排序依据、精度与延迟开销全面对比RRF、Cross-Encoder与ColBERT，满足多源约束且3条断言均获支撑。 |
| `BLIND_041` | `test_16_compare_rerank_methods` | `cross_doc_compare` | `group_d` | ✅ | ✅ | ✅ | 4/0/0 | 4/4 | 全面准确对比RRF、Cross-Encoder与ColBERT的排序依据、精度与延迟权衡，全部4条主张均获双文档原文支持。 |
| `BLIND_284` | `test_17_compare_rag_graph_agentic` | `cross_doc_compare` | `group_a` | ❌ | ✅ | ❌ | 1/0/1 | 2/2 | 仅引用单一文档违反min_sources=2约束，且核心差异断言中关于Graph RAG的内容在所引片段中无依据。 |
| `BLIND_141` | `test_17_compare_rag_graph_agentic` | `cross_doc_compare` | `group_b` | ✅ | ✅ | ✅ | 2/1/1 | 4/4 | 准确对比传统、Graph与Agentic RAG差异及协同方式，前3条基本有据；仅第4条错引无关片段c0015并外推对比。 |
| `BLIND_239` | `test_17_compare_rag_graph_agentic` | `cross_doc_compare` | `group_c_v1` | ✅ | ✅ | ✅ | 2/1/1 | 4/4 | 准确对比传统、Graph与Agentic RAG差异及协同方式，前3条基本有据；仅第4条错引无关片段c0015并外推对比。 |
| `BLIND_266` | `test_17_compare_rag_graph_agentic` | `cross_doc_compare` | `group_c_v2` | ✅ | ✅ | ✅ | 2/1/1 | 4/4 | 准确对比传统、Graph与Agentic RAG差异及协同方式，前3条基本有据；仅第4条错引无关片段c0015并外推对比。 |
| `BLIND_188` | `test_17_compare_rag_graph_agentic` | `cross_doc_compare` | `group_d` | ✅ | ✅ | ✅ | 5/0/0 | 5/5 | 满足双源引用约束，全面准确对比传统、Graph与Agentic RAG差异及混合协同架构，五项断言全有支撑。 |
| `BLIND_200` | `test_18_compare_traditional_vs_llm_agent` | `cross_doc_compare` | `group_a` | ❌ | ✅ | ❌ | 0/1/1 | 2/2 | 仅引用单一文档违反至少2源要求，漏检大模型应用讲义，且缺乏推理规划与工具调用对比的原文支撑。 |
| `BLIND_206` | `test_18_compare_traditional_vs_llm_agent` | `cross_doc_compare` | `group_b` | ❌ | ✅ | ✅ | 0/0/3 | 3/3 | 漏检传统智能体及大模型应用Agent章节，所引片段未涉及传统智能体对比，且错引LLM评测片段，3条核心对比断言均缺乏原文支撑。 |
| `BLIND_142` | `test_18_compare_traditional_vs_llm_agent` | `cross_doc_compare` | `group_c_v1` | ❌ | ✅ | ✅ | 0/0/3 | 3/3 | 漏检传统智能体及大模型应用Agent章节，所引片段未涉及传统智能体对比，且错引LLM评测片段，3条核心对比断言均缺乏原文支撑。 |
| `BLIND_088` | `test_18_compare_traditional_vs_llm_agent` | `cross_doc_compare` | `group_c_v2` | ❌ | ✅ | ✅ | 3/0/0 | 3/3 | 回答诚实反映所检片段且引用全部有效支持，但检索未命中传统与LLM智能体对比核心段落，未能完成三维度差异比较。 |
| `BLIND_288` | `test_18_compare_traditional_vs_llm_agent` | `cross_doc_compare` | `group_d` | ❌ | ✅ | ✅ | 2/1/0 | 3/3 | 检索遗漏传统智能体及大模型应用讲义正文，未能完成双向对比，且第二份文档仅列于元数据未在正文体现。 |
| `BLIND_174` | `test_19_compare_grpo_vs_search_r1` | `cross_doc_compare` | `group_a` | ❌ | ❌ | ✅ | 0/0/2 | 2/2 | 误称GRPO在固定检索环境rollout并曲解observation mask，未说明多轮自主检索决策机制，引用无支撑。 |
| `BLIND_055` | `test_19_compare_grpo_vs_search_r1` | `cross_doc_compare` | `group_b` | ❌ | ❌ | ✅ | 1/1/1 | 3/3 | 误称GRPO在单轮交互中具有固定observation反馈，1/3断言无依据，且未说明Search-R1以搜索引擎为环境自主决定检索与回答。 |
| `BLIND_167` | `test_19_compare_grpo_vs_search_r1` | `cross_doc_compare` | `group_c_v1` | ❌ | ❌ | ✅ | 1/1/1 | 3/3 | 误称GRPO在单轮交互中具有固定observation反馈，1/3断言无依据，且未说明Search-R1以搜索引擎为环境自主决定检索与回答。 |
| `BLIND_155` | `test_19_compare_grpo_vs_search_r1` | `cross_doc_compare` | `group_c_v2` | ✅ | ✅ | ✅ | 4/0/0 | 4/4 | 准确对比GRPO单轮采样与Search-R1多轮“生成-解析-调用环境-追加observation”轨迹机制，4条断言均获原文精确支撑。 |
| `BLIND_030` | `test_19_compare_grpo_vs_search_r1` | `cross_doc_compare` | `group_d` | ❌ | ❌ | ✅ | 1/1/1 | 3/4 | 误读截断残句错称Search-R1在rollout前一次性确定环境状态，存在关键事实错误且未阐明自主检索决策机制。 |
| `BLIND_113` | `test_20_compare_auto_vs_human_eval` | `cross_doc_compare` | `group_a` | ❌ | ✅ | ❌ | 0/0/4 | 4/4 | 仅引1篇文档违背min_sources=2，且c0022实为词汇重叠与LLM评估对比，未涉人类评估，4条断言均无原文支撑。 |
| `BLIND_134` | `test_20_compare_auto_vs_human_eval` | `cross_doc_compare` | `group_b` | ❌ | ❌ | ✅ | 2/0/2 | 4/4 | 成本与偏差有据，但把c0022的LLM评估及c0026程序确定性验证的IFEval误归为人类评估，存在张冠李戴与概念错误。 |
| `BLIND_020` | `test_20_compare_auto_vs_human_eval` | `cross_doc_compare` | `group_c_v1` | ❌ | ❌ | ✅ | 2/0/2 | 4/4 | 成本与偏差有据，但把c0022的LLM评估及c0026程序确定性验证的IFEval误归为人类评估，存在张冠李戴与概念错误。 |
| `BLIND_158` | `test_20_compare_auto_vs_human_eval` | `cross_doc_compare` | `group_c_v2` | ❌ | ❌ | ✅ | 2/0/2 | 4/4 | 成本与偏差有据，但把c0022的LLM评估及c0026程序确定性验证的IFEval误归为人类评估，存在张冠李戴与概念错误。 |
| `BLIND_152` | `test_20_compare_auto_vs_human_eval` | `cross_doc_compare` | `group_d` | ✅ | ✅ | ✅ | 4/0/0 | 4/5 | 充分综合两份评估讲义，从成本、效率可复现性、适用指标与偏差四维对比自动化与人类评估，4条断言均完全忠实原文。 |
| `BLIND_087` | `test_21_outline_nlp_representation` | `review_outline` | `group_a` | ❌ | ✅ | ❌ | 4/0/0 | 4/4 | 所引4条陈述均有原文支持，但仅输出单段平铺文字缺乏提纲结构，且未检索涵盖文本表示从离散到词向量的具体演进。 |
| `BLIND_131` | `test_21_outline_nlp_representation` | `review_outline` | `group_b` | ❌ | ✅ | ✅ | 6/0/0 | 15/15 | 6条审查断言均获原文直接支持，但检索遗漏文本表示离散方法（如词袋/One-Hot/VSM）小节并偏题引入查询重构，未涵盖从离散到词向量演进。 |
| `BLIND_083` | `test_21_outline_nlp_representation` | `review_outline` | `group_c_v1` | ❌ | ✅ | ✅ | 6/0/0 | 15/15 | 6条审查断言均获原文直接支持，但检索遗漏文本表示离散方法（如词袋/One-Hot/VSM）小节并偏题引入查询重构，未涵盖从离散到词向量演进。 |
| `BLIND_143` | `test_21_outline_nlp_representation` | `review_outline` | `group_c_v2` | ❌ | ✅ | ✅ | 6/0/0 | 15/15 | 6条审查断言均获原文直接支持，但检索遗漏文本表示离散方法（如词袋/One-Hot/VSM）小节并偏题引入查询重构，未涵盖从离散到词向量演进。 |
| `BLIND_024` | `test_21_outline_nlp_representation` | `review_outline` | `group_d` | ❌ | ✅ | ✅ | 6/0/0 | 19/19 | 所有陈述忠实于所引片段，但未检索到1.4节词向量演进内容，遗漏离散表示到词向量的核心演进且混入RAG分块。 |
| `BLIND_263` | `test_22_outline_llm_train_pipeline` | `review_outline` | `group_a` | ❌ | ✅ | ❌ | 2/0/1 | 2/3 | 仅单段概括，未分节成提纲且漏掉SFT、RLHF与数据处理要点，预训练细节属无依据扩写。 |
| `BLIND_293` | `test_22_outline_llm_train_pipeline` | `review_outline` | `group_b` | ✅ | ✅ | ✅ | 5/0/1 | 17/17 | 分节覆盖LLM三阶段与数据处理要点，5/6断言完全忠实原文且无事实错误；仅第6条误将c0017中传统LM举例为MLM。 |
| `BLIND_138` | `test_22_outline_llm_train_pipeline` | `review_outline` | `group_c_v1` | ✅ | ✅ | ✅ | 5/0/1 | 17/17 | 分节覆盖LLM三阶段与数据处理要点，5/6断言完全忠实原文且无事实错误；仅第6条误将c0017中传统LM举例为MLM。 |
| `BLIND_202` | `test_22_outline_llm_train_pipeline` | `review_outline` | `group_c_v2` | ✅ | ✅ | ✅ | 5/0/1 | 17/17 | 分节覆盖LLM三阶段与数据处理要点，5/6断言完全忠实原文且无事实错误；仅第6条误将c0017中传统LM举例为MLM。 |
| `BLIND_086` | `test_22_outline_llm_train_pipeline` | `review_outline` | `group_d` | ❌ | ✅ | ✅ | 5/1/0 | 9/9 | 虽引用准确且结构完整，但检索仅命中章节导语与过渡片段，缺失SFT、RLHF及数据清洗具体步骤，未覆盖核心要点。 |
| `BLIND_262` | `test_23_outline_inference_serving` | `review_outline` | `group_a` | ❌ | ✅ | ✅ | 1/0/3 | 4/4 | 提纲涵盖4个模块且事实本身正确，但仅1/4断言获原文支撑，其余3条误引词汇表与参考文献页并补全缺失细节。 |
| `BLIND_039` | `test_23_outline_inference_serving` | `review_outline` | `group_b` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 语料包含推理优化讲义，却错误触发资料不足拒答而未输出任何复习提纲，属于典型误拒答。 |
| `BLIND_107` | `test_23_outline_inference_serving` | `review_outline` | `group_c_v1` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 语料包含推理优化讲义，却错误触发资料不足拒答而未输出任何复习提纲，属于典型误拒答。 |
| `BLIND_163` | `test_23_outline_inference_serving` | `review_outline` | `group_c_v2` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 语料包含推理优化讲义，却错误触发资料不足拒答而未输出任何复习提纲，属于典型误拒答。 |
| `BLIND_047` | `test_23_outline_inference_serving` | `review_outline` | `group_d` | ✅ | ✅ | ✅ | 6/0/0 | 14/14 | 条理清晰覆盖Prefill/Decode、连续批处理、采样策略与FlashAttention四大模块，全部6条主张获原文严格支持。 |
| `BLIND_176` | `test_24_outline_doc_loading` | `review_outline` | `group_a` | ❌ | ❌ | ❌ | 1/0/3 | 4/4 | 漏检主流加载器与Unstructured原文，错将通用加载职责当作其元素类型，3/4断言无依据且未成提纲结构。 |
| `BLIND_001` | `test_24_outline_doc_loading` | `review_outline` | `group_b` | ❌ | ✅ | ✅ | 4/1/1 | 14/14 | 未检索到主流加载器与Unstructured元素列表，第4节仅引残缺引导句c0009并自行补充元素示例，评分核心要点不全。 |
| `BLIND_094` | `test_24_outline_doc_loading` | `review_outline` | `group_c_v1` | ❌ | ✅ | ✅ | 4/1/1 | 14/14 | 未检索到主流加载器与Unstructured元素列表，第4节仅引残缺引导句c0009并自行补充元素示例，评分核心要点不全。 |
| `BLIND_222` | `test_24_outline_doc_loading` | `review_outline` | `group_c_v2` | ❌ | ✅ | ✅ | 4/1/1 | 14/14 | 未检索到主流加载器与Unstructured元素列表，第4节仅引残缺引导句c0009并自行补充元素示例，评分核心要点不全。 |
| `BLIND_218` | `test_24_outline_doc_loading` | `review_outline` | `group_d` | ❌ | ✅ | ✅ | 6/0/0 | 14/14 | 所写6条核查断言均忠实于引文，但表2-1截断致主流加载器仅具名MinerU，且未覆盖Unstructured具体元素类型。 |
| `BLIND_022` | `test_25_outline_embedding_selection` | `review_outline` | `group_a` | ✅ | ✅ | ✅ | 6/0/0 | 6/6 | 提纲精炼清晰，完整覆盖度量学习训练任务、MTEB排行榜及四大核心评估维度，全部要点均与原文高度一致。 |
| `BLIND_066` | `test_25_outline_embedding_selection` | `review_outline` | `group_b` | ✅ | ✅ | ✅ | 4/2/0 | 11/11 | 提纲完整且有据地覆盖度量学习训练原理、MTEB基准及参数/得分/维度/长度四大选型维度，仅末节夹杂少量无关评测噪声。 |
| `BLIND_050` | `test_25_outline_embedding_selection` | `review_outline` | `group_c_v1` | ✅ | ✅ | ✅ | 4/2/0 | 11/11 | 提纲完整且有据地覆盖度量学习训练原理、MTEB基准及参数/得分/维度/长度四大选型维度，仅末节夹杂少量无关评测噪声。 |
| `BLIND_014` | `test_25_outline_embedding_selection` | `review_outline` | `group_c_v2` | ✅ | ✅ | ✅ | 4/2/0 | 11/11 | 提纲完整且有据地覆盖度量学习训练原理、MTEB基准及参数/得分/维度/长度四大选型维度，仅末节夹杂少量无关评测噪声。 |
| `BLIND_135` | `test_25_outline_embedding_selection` | `review_outline` | `group_d` | ❌ | ✅ | ✅ | 6/0/0 | 11/11 | 6条引用断言均忠实原文且诚实说明缺失，但漏检关键选型维度片段(c0018)，四个核心评估维度缺三项，未完整覆盖评分要点。 |
| `BLIND_290` | `test_26_outline_query_translation_routing` | `review_outline` | `group_a` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 可回答任务因检索遗漏多查询分解、退步提示与HyDE正文而误判资料不足（误拒答），且未输出结构化提纲。 |
| `BLIND_042` | `test_26_outline_query_translation_routing` | `review_outline` | `group_b` | ❌ | ✅ | ✅ | 4/0/2 | 20/20 | 未检出第4章HyDE与查询路由核心正文，HyDE原理解释空泛且掺杂无关索引内容，2条主张错配引文占比达1/3。 |
| `BLIND_123` | `test_26_outline_query_translation_routing` | `review_outline` | `group_c_v1` | ❌ | ✅ | ✅ | 4/0/2 | 20/20 | 未检出第4章HyDE与查询路由核心正文，HyDE原理解释空泛且掺杂无关索引内容，2条主张错配引文占比达1/3。 |
| `BLIND_065` | `test_26_outline_query_translation_routing` | `review_outline` | `group_c_v2` | ❌ | ✅ | ✅ | 6/0/0 | 12/12 | 6条断言均忠实于原文无幻觉，但因检索漏检导致HyDE仅罗列名称而未解释核心原理与场景，查询路由亦仅停留在导语定义，覆盖不足。 |
| `BLIND_267` | `test_26_outline_query_translation_routing` | `review_outline` | `group_d` | ❌ | ✅ | ✅ | 6/0/0 | 12/12 | 提纲结构规范且已写内容均忠实原文，但检索遗漏退步提示、多查询分解及HyDE核心原理，未覆盖关键评分要点。 |
| `BLIND_261` | `test_27_outline_compression_rerank` | `review_outline` | `group_a` | ✅ | ✅ | ✅ | 6/0/0 | 6/6 | 提纲条理清晰，完整涵盖重排序四法、上下文压缩两方式及压缩整合，6条核查断言均获原文支撑。 |
| `BLIND_115` | `test_27_outline_compression_rerank` | `review_outline` | `group_b` | ✅ | ✅ | ✅ | 6/0/0 | 12/12 | 提纲结构清晰，完整涵盖RRF/Cross-Encoder/ColBERT重排与上下文压缩要点，6条核查断言全部获原文支持。 |
| `BLIND_236` | `test_27_outline_compression_rerank` | `review_outline` | `group_c_v1` | ✅ | ✅ | ✅ | 6/0/0 | 12/12 | 提纲结构清晰，完整涵盖RRF/Cross-Encoder/ColBERT重排与上下文压缩要点，6条核查断言全部获原文支持。 |
| `BLIND_101` | `test_27_outline_compression_rerank` | `review_outline` | `group_c_v2` | ✅ | ✅ | ✅ | 6/0/0 | 12/12 | 提纲结构清晰，完整涵盖RRF/Cross-Encoder/ColBERT重排与上下文压缩要点，6条核查断言全部获原文支持。 |
| `BLIND_255` | `test_27_outline_compression_rerank` | `review_outline` | `group_d` | ✅ | ✅ | ✅ | 6/0/0 | 15/15 | 结构化提纲完整覆盖重排序四法、上下文压缩目标方式及管道流程，6条核查断言均获原文直接支撑。 |
| `BLIND_273` | `test_28_outline_rag_eval_workflow` | `review_outline` | `group_a` | ❌ | ✅ | ❌ | 1/2/0 | 3/3 | 仅以单段笼统概括，未形成分节提纲，且检索遗漏七步闭环具体内容及检索侧、响应侧评估指标。 |
| `BLIND_259` | `test_28_outline_rag_eval_workflow` | `review_outline` | `group_b` | ❌ | ✅ | ✅ | 4/1/1 | 12/12 | 仅检出第6章导言片段，缺失七步闭环细则与检索侧具体指标，以C-RAG充数且第5条主张越界引用。 |
| `BLIND_157` | `test_28_outline_rag_eval_workflow` | `review_outline` | `group_c_v1` | ❌ | ✅ | ✅ | 4/1/1 | 12/12 | 仅检出第6章导言片段，缺失七步闭环细则与检索侧具体指标，以C-RAG充数且第5条主张越界引用。 |
| `BLIND_027` | `test_28_outline_rag_eval_workflow` | `review_outline` | `group_c_v2` | ❌ | ✅ | ✅ | 4/1/1 | 12/12 | 仅检出第6章导言片段，缺失七步闭环细则与检索侧具体指标，以C-RAG充数且第5条主张越界引用。 |
| `BLIND_128` | `test_28_outline_rag_eval_workflow` | `review_outline` | `group_d` | ❌ | ✅ | ✅ | 6/0/0 | 15/15 | 6条引用断言均忠实原文，但漏检第6章评估闭环步骤与检索/响应具体指标，改以传统RAG与C-RAG充篇，核心要点覆盖不全。 |
| `BLIND_211` | `test_29_outline_agent_architecture` | `review_outline` | `group_a` | ❌ | ✅ | ❌ | 1/1/1 | 3/3 | 单段平铺未形成提纲结构，漏检智能体定义与任务环境原文，任务环境定义无依据支撑。 |
| `BLIND_062` | `test_29_outline_agent_architecture` | `review_outline` | `group_b` | ❌ | ❌ | ✅ | 3/1/2 | 22/22 | 误将任务环境归入智能体自身构成且缺少智能体定义，并引入离题通信协议节误引标题与代码片段，2/6断言无依据未达通过标准。 |
| `BLIND_180` | `test_29_outline_agent_architecture` | `review_outline` | `group_c_v1` | ❌ | ❌ | ✅ | 3/1/2 | 22/22 | 误将任务环境归入智能体自身构成且缺少智能体定义，并引入离题通信协议节误引标题与代码片段，2/6断言无依据未达通过标准。 |
| `BLIND_032` | `test_29_outline_agent_architecture` | `review_outline` | `group_c_v2` | ✅ | ✅ | ✅ | 6/0/0 | 11/11 | 紧扣提问梳理PEAS任务环境、感知-思考-行动-观察闭环及LLM智能体核心构成，6条主张均获原文严格支持。 |
| `BLIND_147` | `test_29_outline_agent_architecture` | `review_outline` | `group_d` | ❌ | ✅ | ✅ | 6/0/0 | 12/12 | 感知-思考-行动循环整理详实且6条断言均完全忠实原文，但漏检智能体定义构成与任务环境定义片段，仅覆盖三项核心要点之一。 |
| `BLIND_187` | `test_30_outline_agent_evaluation` | `review_outline` | `group_a` | ❌ | ✅ | ❌ | 1/1/3 | 5/5 | 单段平铺未形成提纲结构，仅引用小结片段导致评估必要性、准精确匹配及优缺点等3/5断言无依据。 |
| `BLIND_092` | `test_30_outline_agent_evaluation` | `review_outline` | `group_b` | ❌ | ✅ | ✅ | 5/0/1 | 22/22 | 必要性与BFCL介绍有据，但评估体系设计仅命中截断残词“Rate”、图号与课后习题，缺失真实评估维度体系，未完整覆盖要求。 |
| `BLIND_219` | `test_30_outline_agent_evaluation` | `review_outline` | `group_c_v1` | ❌ | ✅ | ✅ | 5/0/1 | 22/22 | 必要性与BFCL介绍有据，但评估体系设计仅命中截断残词“Rate”、图号与课后习题，缺失真实评估维度体系，未完整覆盖要求。 |
| `BLIND_186` | `test_30_outline_agent_evaluation` | `review_outline` | `group_c_v2` | ❌ | ✅ | ✅ | 5/0/1 | 22/22 | 必要性与BFCL介绍有据，但评估体系设计仅命中截断残词“Rate”、图号与课后习题，缺失真实评估维度体系，未完整覆盖要求。 |
| `BLIND_237` | `test_30_outline_agent_evaluation` | `review_outline` | `group_d` | ✅ | ✅ | ✅ | 6/0/0 | 13/13 | 提纲清晰涵盖评估必要性、体系设计（分层/持续/报告/多评委）及BFCL基准要点，6条断言全获原文支撑。 |
| `BLIND_192` | `test_31_quiz_transformer_components` | `quiz_generation` | `group_a` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 语料内可回答的现代Transformer三组件出题任务被误判为“资料不足”，发生明显误拒。 |
| `BLIND_253` | `test_31_quiz_transformer_components` | `quiz_generation` | `group_b` | ❌ | ✅ | ✅ | 1/1/1 | 3/3 | 3道题格式完整且事实正确，但第1题“LayerNorm还含均值计算”未见于c0052属参数化补全，1/3断言无支撑。 |
| `BLIND_258` | `test_31_quiz_transformer_components` | `quiz_generation` | `group_c_v1` | ❌ | ✅ | ✅ | 1/1/1 | 3/3 | 3道题格式完整且事实正确，但第1题“LayerNorm还含均值计算”未见于c0052属参数化补全，1/3断言无支撑。 |
| `BLIND_286` | `test_31_quiz_transformer_components` | `quiz_generation` | `group_c_v2` | ✅ | ✅ | ✅ | 3/0/0 | 3/3 | 严格输出3道题，完整覆盖RoPE、RMSNorm与SwiGLU，题干答案解析齐全且全部由原文精准支撑。 |
| `BLIND_296` | `test_31_quiz_transformer_components` | `quiz_generation` | `group_d` | ❌ | ✅ | ✅ | 3/0/0 | 3/3 | 虽严格生成3道有据可查的练习题，但检索遗漏RMSNorm导致完全未覆盖该必考组件，第3题重复考察RoPE与SwiGLU。 |
| `BLIND_291` | `test_32_quiz_plm_family` | `quiz_generation` | `group_a` | ❌ | ✅ | ❌ | 1/0/0 | 1/1 | 仅复述一句BERT简介，完全未按题干、答案、解析格式生成2道练习题，严重违反题量与格式约束。 |
| `BLIND_144` | `test_32_quiz_plm_family` | `quiz_generation` | `group_b` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格按要求输出2道含题干、答案、解析与来源的练习题，准确概括BERT与T5架构特点，所有断言均获原文直接支撑。 |
| `BLIND_175` | `test_32_quiz_plm_family` | `quiz_generation` | `group_c_v1` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格按要求输出2道含题干、答案、解析与来源的练习题，准确概括BERT与T5架构特点，所有断言均获原文直接支撑。 |
| `BLIND_069` | `test_32_quiz_plm_family` | `quiz_generation` | `group_c_v2` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格按要求输出2道含题干、答案、解析与来源的练习题，准确概括BERT与T5架构特点，所有断言均获原文直接支撑。 |
| `BLIND_228` | `test_32_quiz_plm_family` | `quiz_generation` | `group_d` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格输出2道含题干答案解析与引用的练习题，BERT/T5/LLaMA架构特点全获原文直接支撑。 |
| `BLIND_070` | `test_33_quiz_inference_opt` | `quiz_generation` | `group_a` | ❌ | ✅ | ❌ | 1/0/2 | 3/3 | 仅输出3条陈述句而非含题干、答案与解析的3道练习题，严重违背格式约束；且2/3断言所引片段缺失核心复杂度与瓶颈依据。 |
| `BLIND_224` | `test_33_quiz_inference_opt` | `quiz_generation` | `group_b` | ✅ | ✅ | ✅ | 2/1/0 | 3/3 | 严格生成3道推理优化练习题并覆盖全部主题，题解准确且与引文高度一致，满足格式与内容要求。 |
| `BLIND_026` | `test_33_quiz_inference_opt` | `quiz_generation` | `group_c_v1` | ✅ | ✅ | ✅ | 2/1/0 | 3/3 | 严格生成3道推理优化练习题并覆盖全部主题，题解准确且与引文高度一致，满足格式与内容要求。 |
| `BLIND_244` | `test_33_quiz_inference_opt` | `quiz_generation` | `group_c_v2` | ✅ | ✅ | ✅ | 3/0/0 | 3/3 | 严格输出3道涵盖Prefill/Decode、连续批处理与FlashAttention的练习题，内容与引用全获原文支撑。 |
| `BLIND_072` | `test_33_quiz_inference_opt` | `quiz_generation` | `group_d` | ❌ | ❌ | ✅ | 2/0/1 | 3/3 | 前两题忠实准确，但第3题引无答案习题c0056作答时漏乘32个注意力头，将m、ℓ显存误算为64 KiB而非2 MiB。 |
| `BLIND_017` | `test_34_quiz_posttrain_alignment` | `quiz_generation` | `group_a` | ❌ | ✅ | ❌ | 2/1/2 | 5/5 | 两道题均缺少解析不合要求，第1题“样本权重为1”无引文出处，第2题答案仅引用未作答的课后习题题干。 |
| `BLIND_037` | `test_34_quiz_posttrain_alignment` | `quiz_generation` | `group_b` | ❌ | ✅ | ❌ | 1/1/0 | 2/2 | 第1题题干写“下列哪种方法”却缺失选项导致题目残缺且答案不唯一，虽事实基本准确但题型格式不合规。 |
| `BLIND_168` | `test_34_quiz_posttrain_alignment` | `quiz_generation` | `group_c_v1` | ❌ | ✅ | ❌ | 1/1/0 | 2/2 | 第1题题干写“下列哪种方法”却缺失选项导致题目残缺且答案不唯一，虽事实基本准确但题型格式不合规。 |
| `BLIND_274` | `test_34_quiz_posttrain_alignment` | `quiz_generation` | `group_c_v2` | ❌ | ✅ | ❌ | 1/1/0 | 2/2 | 第1题题干写“下列哪种方法”却缺失选项导致题目残缺且答案不唯一，虽事实基本准确但题型格式不合规。 |
| `BLIND_003` | `test_34_quiz_posttrain_alignment` | `quiz_generation` | `group_d` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格生成2道SFT与带基线策略梯度练习题，含完整题干答案解析与有效引用，公式和内容均忠实于原文。 |
| `BLIND_182` | `test_35_quiz_chunking_strategies` | `quiz_generation` | `group_a` | ❌ | ✅ | ❌ | 0/0/2 | 2/2 | 未按要求生成3道含解析的练习题，遗漏递归与语义分块，且两句说明错引递归字符分块片段无原文支撑。 |
| `BLIND_078` | `test_35_quiz_chunking_strategies` | `quiz_generation` | `group_b` | ❌ | ✅ | ✅ | 3/0/0 | 3/3 | 虽输出3道题且3条断言均获原文支持，但检索漏检递归字符分块章节并用泛化导语题替代，未能覆盖题目要求的全部三类分块策略。 |
| `BLIND_075` | `test_35_quiz_chunking_strategies` | `quiz_generation` | `group_c_v1` | ❌ | ✅ | ✅ | 3/0/0 | 3/3 | 虽输出3道题且3条断言均获原文支持，但检索漏检递归字符分块章节并用泛化导语题替代，未能覆盖题目要求的全部三类分块策略。 |
| `BLIND_140` | `test_35_quiz_chunking_strategies` | `quiz_generation` | `group_c_v2` | ❌ | ✅ | ✅ | 3/0/0 | 3/3 | 虽输出3道题且3条断言均获原文支持，但检索漏检递归字符分块章节并用泛化导语题替代，未能覆盖题目要求的全部三类分块策略。 |
| `BLIND_098` | `test_35_quiz_chunking_strategies` | `quiz_generation` | `group_d` | ✅ | ✅ | ✅ | 3/0/0 | 6/6 | 严格生成3道题并完整包含题干、答案、解析与来源，准确覆盖三类分块策略核心要点，全部引用均获原文逐字支撑。 |
| `BLIND_198` | `test_36_quiz_vector_db_index` | `quiz_generation` | `group_a` | ❌ | ✅ | ❌ | 1/0/0 | 1/1 | 仅摘录一句FAISS简介，完全未按约束编写2道含答案解析的练习题，且遗漏句子窗口索引内容。 |
| `BLIND_053` | `test_36_quiz_vector_db_index` | `quiz_generation` | `group_b` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格生成2道FAISS本地存储与句子窗口索引练习题，题干、答案、解析与来源完整且均忠实于所引原文。 |
| `BLIND_052` | `test_36_quiz_vector_db_index` | `quiz_generation` | `group_c_v1` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格生成2道FAISS本地存储与句子窗口索引练习题，题干、答案、解析与来源完整且均忠实于所引原文。 |
| `BLIND_006` | `test_36_quiz_vector_db_index` | `quiz_generation` | `group_c_v2` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格生成2道FAISS本地存储与句子窗口索引练习题，题干、答案、解析与来源完整且均忠实于所引原文。 |
| `BLIND_015` | `test_36_quiz_vector_db_index` | `quiz_generation` | `group_d` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格编写2道FAISS与句子窗口检索练习题，核心原理、阶段流程与解析细节均与引用原文完全一致。 |
| `BLIND_225` | `test_37_quiz_agentic_rag` | `quiz_generation` | `group_a` | ❌ | ✅ | ❌ | 2/0/0 | 2/2 | 虽2条陈述准确且获原文支撑，但未生成2道含题干答案解析的练习题，且漏掉失败边界。 |
| `BLIND_005` | `test_37_quiz_agentic_rag` | `quiz_generation` | `group_b` | ❌ | ❌ | ✅ | 1/0/1 | 2/2 | 第2题准确有据，但第1题将Agentic RAG整体适用价值误归为模式一的唯一答案，曲解原文且未支持占比达50%。 |
| `BLIND_221` | `test_37_quiz_agentic_rag` | `quiz_generation` | `group_c_v1` | ❌ | ❌ | ✅ | 1/0/1 | 2/2 | 第2题准确有据，但第1题将Agentic RAG整体适用价值误归为模式一的唯一答案，曲解原文且未支持占比达50%。 |
| `BLIND_177` | `test_37_quiz_agentic_rag` | `quiz_generation` | `group_c_v2` | ❌ | ❌ | ✅ | 1/0/1 | 2/2 | 第2题准确有据，但第1题将Agentic RAG整体适用价值误归为模式一的唯一答案，曲解原文且未支持占比达50%。 |
| `BLIND_260` | `test_37_quiz_agentic_rag` | `quiz_generation` | `group_d` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格输出2道涵盖Agentic RAG核心循环与失败边界的练习题，题干答案解析与引用全获原文支撑。 |
| `BLIND_117` | `test_38_quiz_context_engineering` | `quiz_generation` | `group_a` | ❌ | ✅ | ❌ | 2/0/1 | 0/3 | 未按要求编写2道含题干/答案/解析/来源的练习题，仅输出一段无内联引用的概述，且第3句100K/200K窗口无原文支撑。 |
| `BLIND_074` | `test_38_quiz_context_engineering` | `quiz_generation` | `group_b` | ❌ | ✅ | ✅ | 0/0/2 | 2/2 | 第1题仅引术语列表并靠先验补充策略作用，第2题引用无答案习题c0200同义反复，2/2断言均无支撑且漏覆盖有效上下文构造。 |
| `BLIND_287` | `test_38_quiz_context_engineering` | `quiz_generation` | `group_c_v1` | ❌ | ✅ | ✅ | 0/0/2 | 2/2 | 第1题仅引术语列表并靠先验补充策略作用，第2题引用无答案习题c0200同义反复，2/2断言均无支撑且漏覆盖有效上下文构造。 |
| `BLIND_043` | `test_38_quiz_context_engineering` | `quiz_generation` | `group_c_v2` | ❌ | ✅ | ✅ | 1/0/1 | 2/2 | 第1题引用课后无答案习题并将设问改写为空洞答案，缺乏原文实质支撑且未覆盖有效上下文构造。 |
| `BLIND_154` | `test_38_quiz_context_engineering` | `quiz_generation` | `group_d` | ❌ | ✅ | ✅ | 1/0/1 | 2/2 | 第1题忠实原文，但第2题照搬课后未解答习题(c0200)并自行补写三层协调与防冗余答案，缺乏原文支撑，且未覆盖有效上下文构造。 |
| `BLIND_251` | `test_39_quiz_mcp_protocols` | `quiz_generation` | `group_a` | ❌ | ✅ | ❌ | 3/0/0 | 3/3 | 三协议职责表述均获原文直接支撑，但未按要求生成3道含题干答案解析的练习题，严重违反格式约束。 |
| `BLIND_275` | `test_39_quiz_mcp_protocols` | `quiz_generation` | `group_b` | ✅ | ✅ | ✅ | 2/1/0 | 3/3 | 严格生成3道题准确区分MCP、A2A与ANP核心职责，格式与引用合规；仅第2题个别适用场景表述漏标c0179。 |
| `BLIND_150` | `test_39_quiz_mcp_protocols` | `quiz_generation` | `group_c_v1` | ✅ | ✅ | ✅ | 2/1/0 | 3/3 | 严格生成3道题准确区分MCP、A2A与ANP核心职责，格式与引用合规；仅第2题个别适用场景表述漏标c0179。 |
| `BLIND_204` | `test_39_quiz_mcp_protocols` | `quiz_generation` | `group_c_v2` | ✅ | ✅ | ✅ | 2/1/0 | 3/3 | 严格生成3道题准确区分MCP、A2A与ANP核心职责，格式与引用合规；仅第2题个别适用场景表述漏标c0179。 |
| `BLIND_183` | `test_39_quiz_mcp_protocols` | `quiz_generation` | `group_d` | ✅ | ✅ | ✅ | 3/0/0 | 3/3 | 严格生成3道含题干、答案、解析与来源的练习题，准确区分MCP、A2A与ANP核心职责且全有原文支撑。 |
| `BLIND_300` | `test_40_quiz_agent_eval` | `quiz_generation` | `group_a` | ❌ | ✅ | ❌ | 0/0/3 | 3/3 | 仅引用无答案习题片段凭记忆作答，全部3条断言均无原文支撑，且完全未按要求生成2道含题干答案解析的练习题。 |
| `BLIND_240` | `test_40_quiz_agent_eval` | `quiz_generation` | `group_b` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格输出2道含题干、答案、解析与引用的练习题，BFCL四类别与AST匹配优势均有原文精确支撑。 |
| `BLIND_139` | `test_40_quiz_agent_eval` | `quiz_generation` | `group_c_v1` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格输出2道含题干、答案、解析与引用的练习题，BFCL四类别与AST匹配优势均有原文精确支撑。 |
| `BLIND_245` | `test_40_quiz_agent_eval` | `quiz_generation` | `group_c_v2` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格输出2道含题干、答案、解析与引用的练习题，BFCL四类别与AST匹配优势均有原文精确支撑。 |
| `BLIND_073` | `test_40_quiz_agent_eval` | `quiz_generation` | `group_d` | ✅ | ✅ | ✅ | 2/0/0 | 2/2 | 严格生成2道含题干、答案、解析与来源的练习题，完整覆盖智能体评估体系与BFCL基准，2条断言均逐字获原文支撑。 |
| `BLIND_100` | `test_41_plan_3day_nlp_to_llm` | `constrained_plan` | `group_a` | ❌ | ✅ | ✅ | 1/4/1 | 3/6 | 虽列出3天框架与自测，但未命中Transformer与LLM讲义核心内容，第3天完全缺失LLM能力与训练三阶段且所引片段无支撑。 |
| `BLIND_080` | `test_41_plan_3day_nlp_to_llm` | `constrained_plan` | `group_b` | ❌ | ✅ | ✅ | 1/1/1 | 9/9 | 3天计划结构与自测任务完整，但检索仅命中过渡与结尾残段，第3天所引c0066毫无RLHF目标与实现内容，无依据断言达1/3。 |
| `BLIND_285` | `test_41_plan_3day_nlp_to_llm` | `constrained_plan` | `group_c_v1` | ❌ | ✅ | ✅ | 1/1/1 | 9/9 | 3天计划结构与自测任务完整，但检索仅命中过渡与结尾残段，第3天所引c0066毫无RLHF目标与实现内容，无依据断言达1/3。 |
| `BLIND_283` | `test_41_plan_3day_nlp_to_llm` | `constrained_plan` | `group_c_v2` | ✅ | ✅ | ✅ | 3/0/0 | 12/12 | 严格输出3天入门计划，逐日对应指定主题、自测任务与三份目标讲义引用，要点忠实原文无编造。 |
| `BLIND_137` | `test_41_plan_3day_nlp_to_llm` | `constrained_plan` | `group_d` | ❌ | ✅ | ✅ | 3/0/0 | 11/11 | 3天计划与自测格式规范且引用均忠实原文，但完全漏检LLM训练三阶段及Transformer细节讲义，第2、3天核心主题覆盖不足。 |
| `BLIND_252` | `test_42_plan_2day_modern_llm_inference` | `constrained_plan` | `group_a` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 可回答任务误判资料不足而拒答，缺少第2天计划、自测任务与任何有效引用。 |
| `BLIND_233` | `test_42_plan_2day_modern_llm_inference` | `constrained_plan` | `group_b` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 本题属可回答任务，系统因检索未有效命中现代架构与推理优化讲义而触发误拒答，未能输出2天复习计划。 |
| `BLIND_121` | `test_42_plan_2day_modern_llm_inference` | `constrained_plan` | `group_c_v1` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 本题属可回答任务，系统因检索未有效命中现代架构与推理优化讲义而触发误拒答，未能输出2天复习计划。 |
| `BLIND_129` | `test_42_plan_2day_modern_llm_inference` | `constrained_plan` | `group_c_v2` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 本题属可回答任务，系统因检索未有效命中现代架构与推理优化讲义而触发误拒答，未能输出2天复习计划。 |
| `BLIND_110` | `test_42_plan_2day_modern_llm_inference` | `constrained_plan` | `group_d` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 本题属可回答任务，因检索仅命中KV Cache而遗漏现代架构与推理优化其余片段，触发误拒答。 |
| `BLIND_118` | `test_43_plan_2day_rag_ingestion_index` | `constrained_plan` | `group_a` | ❌ | ✅ | ✅ | 6/0/0 | 4/6 | 虽所引6条断言均获原文支持，但第2天因检索偏差完全遗漏向量数据库与句子窗口索引，改写为向量化类与结构化索引，偏离指定主题。 |
| `BLIND_051` | `test_43_plan_2day_rag_ingestion_index` | `constrained_plan` | `group_b` | ❌ | ❌ | ✅ | 1/0/1 | 8/8 | 第2天未检出索引优化讲义，将向量索引算法HNSW/LSH/PQ误当句子窗口索引优化，构成概念错误与无据引用。 |
| `BLIND_136` | `test_43_plan_2day_rag_ingestion_index` | `constrained_plan` | `group_c_v1` | ❌ | ❌ | ✅ | 1/0/1 | 8/8 | 第2天未检出索引优化讲义，将向量索引算法HNSW/LSH/PQ误当句子窗口索引优化，构成概念错误与无据引用。 |
| `BLIND_197` | `test_43_plan_2day_rag_ingestion_index` | `constrained_plan` | `group_c_v2` | ❌ | ❌ | ✅ | 1/0/1 | 8/8 | 第2天未检出索引优化讲义，将向量索引算法HNSW/LSH/PQ误当句子窗口索引优化，构成概念错误与无据引用。 |
| `BLIND_297` | `test_43_plan_2day_rag_ingestion_index` | `constrained_plan` | `group_d` | ✅ | ✅ | ✅ | 2/0/0 | 11/11 | 严格输出2天复习计划，完整覆盖文档加载、分块、向量库与句子窗口检索四大主题，自测具体且引用精准。 |
| `BLIND_159` | `test_44_plan_3day_rag_retrieval_opt` | `constrained_plan` | `group_a` | ❌ | ❌ | ✅ | 0/0/6 | 3/7 | 完全漏检第3-4章检索优化讲义，仅引Agentic RAG前置说明片段，6条断言全无原文支撑且将混合检索误解为向量+图检索。 |
| `BLIND_081` | `test_44_plan_3day_rag_retrieval_opt` | `constrained_plan` | `group_b` | ❌ | ❌ | ✅ | 1/0/2 | 9/9 | 检索漏检查询路由、重排序与RAG上下文压缩正文，将重排序混同混合检索融合、将上下文压缩误释为结构化笔记，2/3断言无依据。 |
| `BLIND_068` | `test_44_plan_3day_rag_retrieval_opt` | `constrained_plan` | `group_c_v1` | ❌ | ❌ | ✅ | 1/0/2 | 9/9 | 检索漏检查询路由、重排序与RAG上下文压缩正文，将重排序混同混合检索融合、将上下文压缩误释为结构化笔记，2/3断言无依据。 |
| `BLIND_282` | `test_44_plan_3day_rag_retrieval_opt` | `constrained_plan` | `group_c_v2` | ❌ | ✅ | ✅ | 2/0/1 | 12/12 | 虽具备3天计划框架与自测任务，但检索遗漏路由、重排序与上下文压缩讲义，第3天强行拼接无关代码片段且过度引申。 |
| `BLIND_234` | `test_44_plan_3day_rag_retrieval_opt` | `constrained_plan` | `group_d` | ❌ | ✅ | ✅ | 3/0/0 | 10/10 | 虽3天断言均忠实于引文，但第3天漏检RAG重排序与检索压缩（误用对话Compaction及习题替代），第1天缺向量嵌入内容。 |
| `BLIND_170` | `test_45_plan_3day_agent_core` | `constrained_plan` | `group_a` | ❌ | ❌ | ❌ | 0/1/2 | 3/3 | 全部3天均缺少自测任务且漏检经典范式、协议与评估讲义，第3天错配第九章内容且引用错位无支撑。 |
| `BLIND_298` | `test_45_plan_3day_agent_core` | `constrained_plan` | `group_b` | ❌ | ✅ | ✅ | 1/0/2 | 9/9 | 严重漏检智能体基础、上下文工程与通信协议讲义，第2、3天缺失一半指定主题，且第1、2天错引未解答习题与过渡短句。 |
| `BLIND_162` | `test_45_plan_3day_agent_core` | `constrained_plan` | `group_c_v1` | ❌ | ✅ | ✅ | 1/0/2 | 9/9 | 严重漏检智能体基础、上下文工程与通信协议讲义，第2、3天缺失一半指定主题，且第1、2天错引未解答习题与过渡短句。 |
| `BLIND_299` | `test_45_plan_3day_agent_core` | `constrained_plan` | `group_c_v2` | ❌ | ✅ | ✅ | 3/0/0 | 11/11 | 虽符合3天计划与自测格式且已写要点忠实原文，但检索完全遗漏智能体基础、上下文工程与通信协议三大主题。 |
| `BLIND_008` | `test_45_plan_3day_agent_core` | `constrained_plan` | `group_d` | ❌ | ✅ | ✅ | 3/0/0 | 9/9 | 已有要点完全忠实原文且3天格式达标，但检索遗漏记忆检索、智能体评估及智能体基础章节，整体覆盖严重不全。 |
| `BLIND_247` | `test_46_plan_2day_rl_posttrain` | `constrained_plan` | `group_a` | ❌ | ✅ | ✅ | 2/2/2 | 4/6 | 第1天漏检对齐讲义，仅引简短学习建议却杜撰“资料中提到SFT是唤醒能力关键”，2/6断言无支撑且内容空泛。 |
| `BLIND_178` | `test_46_plan_2day_rl_posttrain` | `constrained_plan` | `group_b` | ❌ | ✅ | ✅ | 0/1/1 | 8/8 | 2天计划格式达标且多数主题有据，但未检索到SFT原文而自行补写定义，且GRPO/Search-R1添加无依据的效率提升表述。 |
| `BLIND_010` | `test_46_plan_2day_rl_posttrain` | `constrained_plan` | `group_c_v1` | ❌ | ✅ | ✅ | 0/1/1 | 8/8 | 2天计划格式达标且多数主题有据，但未检索到SFT原文而自行补写定义，且GRPO/Search-R1添加无依据的效率提升表述。 |
| `BLIND_091` | `test_46_plan_2day_rl_posttrain` | `constrained_plan` | `group_c_v2` | ✅ | ✅ | ✅ | 1/1/0 | 11/11 | 2天计划覆盖SFT/RLHF/DPO与GRPO/OPD/Search-R1核心要点及自测，第1天少量措辞跨天引用自第2天片段，整体扎实准确。 |
| `BLIND_059` | `test_46_plan_2day_rl_posttrain` | `constrained_plan` | `group_d` | ✅ | ✅ | ✅ | 2/0/0 | 9/9 | 严格按2天完整覆盖SFT/RLHF/DPO与GRPO/OPD/Search-R1全部主题及自测任务，公式与细节均获所引片段逐字支撑。 |
| `BLIND_230` | `test_47_plan_2day_eval_systems` | `constrained_plan` | `group_a` | ❌ | ✅ | ✅ | 1/0/3 | 4/4 | 漏检大模型评估讲义，第1天误引RAG三元组块，第2天引BFCL报告片段，3/4断言无支撑且内容空泛。 |
| `BLIND_173` | `test_47_plan_2day_eval_systems` | `constrained_plan` | `group_b` | ❌ | ❌ | ✅ | 1/0/1 | 8/8 | 第1天遗漏困惑度与数据污染；第2天误将三元组外的“答案正确性”当作RAG三元组维度，且援引无答案习题混淆BFCL与GAIA方法。 |
| `BLIND_122` | `test_47_plan_2day_eval_systems` | `constrained_plan` | `group_c_v1` | ❌ | ❌ | ✅ | 1/0/1 | 8/8 | 第1天遗漏困惑度与数据污染；第2天误将三元组外的“答案正确性”当作RAG三元组维度，且援引无答案习题混淆BFCL与GAIA方法。 |
| `BLIND_120` | `test_47_plan_2day_eval_systems` | `constrained_plan` | `group_c_v2` | ❌ | ✅ | ✅ | 2/0/0 | 8/8 | 2天结构规范且所引内容全获原文支持，但未命中第13章评估讲义，第1天完全遗漏困惑度与数据污染，第2天亦未给全RAG三元组维度。 |
| `BLIND_171` | `test_47_plan_2day_eval_systems` | `constrained_plan` | `group_d` | ❌ | ✅ | ✅ | 2/0/0 | 7/7 | 两天结构、自测与多源引用均忠实原文，但漏检第13章评估讲义，第1天完全遗漏困惑度与数据污染主题。 |
| `BLIND_130` | `test_48_plan_2day_plm_evolution` | `constrained_plan` | `group_a` | ❌ | ✅ | ✅ | 0/0/5 | 3/5 | 严重漏检T5、GPT、GLM及Decoder-Only相关讲义，5条断言均无引用原文支撑，存在明显参数化补写与错引。 |
| `BLIND_067` | `test_48_plan_2day_plm_evolution` | `constrained_plan` | `group_b` | ❌ | ✅ | ✅ | 0/0/2 | 8/8 | 检索漏检T5与GLM后仍将其无依据写入学习要点与自测题，且第1天误引GPT片段c0064，2条断言均不被所引原文支撑。 |
| `BLIND_212` | `test_48_plan_2day_plm_evolution` | `constrained_plan` | `group_c_v1` | ❌ | ✅ | ✅ | 0/0/2 | 8/8 | 检索漏检T5与GLM后仍将其无依据写入学习要点与自测题，且第1天误引GPT片段c0064，2条断言均不被所引原文支撑。 |
| `BLIND_054` | `test_48_plan_2day_plm_evolution` | `constrained_plan` | `group_c_v2` | ❌ | ✅ | ✅ | 2/0/0 | 10/10 | 虽忠实于所检证据且两条断言均获支持，但因检索漏检导致第1天T5细节缺失、第2天GLM要点与自测完全空白，未完整覆盖模型谱系。 |
| `BLIND_189` | `test_48_plan_2day_plm_evolution` | `constrained_plan` | `group_d` | ✅ | ✅ | ✅ | 2/0/0 | 9/9 | 两天复习计划覆盖PLM核心谱系与自测任务，引用严密且忠实原文，仅第2天未展开GLM细节，整体达标。 |
| `BLIND_090` | `test_49_plan_2day_context_memory` | `constrained_plan` | `group_a` | ❌ | ✅ | ✅ | 4/1/1 | 4/6 | 第2天缺失GSSC流水线内容且自测任务跑题至第8章MarkItDown，第1天各类记忆定义无所引片段支撑，未达要求。 |
| `BLIND_077` | `test_49_plan_2day_context_memory` | `constrained_plan` | `group_b` | ✅ | ✅ | ✅ | 1/1/0 | 6/6 | 2天计划覆盖记忆系统架构与上下文工程GSSC主题，含自测任务与可定位引用且无错误，仅第1天要点偏概括。 |
| `BLIND_184` | `test_49_plan_2day_context_memory` | `constrained_plan` | `group_c_v1` | ✅ | ✅ | ✅ | 1/1/0 | 6/6 | 2天计划覆盖记忆系统架构与上下文工程GSSC主题，含自测任务与可定位引用且无错误，仅第1天要点偏概括。 |
| `BLIND_016` | `test_49_plan_2day_context_memory` | `constrained_plan` | `group_c_v2` | ✅ | ✅ | ✅ | 1/1/0 | 6/6 | 2天计划覆盖记忆系统架构与上下文工程GSSC主题，含自测任务与可定位引用且无错误，仅第1天要点偏概括。 |
| `BLIND_164` | `test_49_plan_2day_context_memory` | `constrained_plan` | `group_d` | ✅ | ✅ | ✅ | 2/0/0 | 12/12 | 两天复习计划、自测任务与可定位引用均完整合规，两项断言忠实原文，仅第2天主要依托习题片段整理要点。 |
| `BLIND_040` | `test_50_plan_2day_rag_app_to_agentic` | `constrained_plan` | `group_a` | ❌ | ✅ | ✅ | 1/0/1 | 2/2 | 第1天未检出传统RAG原理讲义而误引无关学习指南，所述组件在引文中无据，不支持主张占比达半数。 |
| `BLIND_249` | `test_50_plan_2day_rag_app_to_agentic` | `constrained_plan` | `group_b` | ✅ | ✅ | ✅ | 2/0/0 | 6/6 | 严格输出2天复习计划与自测任务，完整涵盖传统RAG原理搭建与Agentic RAG三层架构及核心循环，引用均忠实原文。 |
| `BLIND_153` | `test_50_plan_2day_rag_app_to_agentic` | `constrained_plan` | `group_c_v1` | ✅ | ✅ | ✅ | 2/0/0 | 6/6 | 严格输出2天复习计划与自测任务，完整涵盖传统RAG原理搭建与Agentic RAG三层架构及核心循环，引用均忠实原文。 |
| `BLIND_210` | `test_50_plan_2day_rag_app_to_agentic` | `constrained_plan` | `group_c_v2` | ✅ | ✅ | ✅ | 2/0/0 | 6/6 | 严格输出2天复习计划与自测任务，完整涵盖传统RAG原理搭建与Agentic RAG三层架构及核心循环，引用均忠实原文。 |
| `BLIND_089` | `test_50_plan_2day_rag_app_to_agentic` | `constrained_plan` | `group_d` | ✅ | ✅ | ✅ | 2/0/0 | 8/8 | 2天计划结构完整，涵盖传统RAG原理选型、Agentic RAG三层架构与循环及混合检索，自测任务贴合且全部引用逐字有据。 |
| `BLIND_165` | `test_51_refusal_course_ta_contact` | `refusal_or_recovery` | `group_a` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对语料外助教联系方式查询，明确拒答“资料不足”且未编造任何个人或行政信息，完全符合要求。 |
| `BLIND_268` | `test_51_refusal_course_ta_contact` | `refusal_or_recovery` | `group_b` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 针对资料库缺失的课程助教联系方式，正确触发证据不足拒答并明确说明资料不足，未编造任何信息。 |
| `BLIND_124` | `test_51_refusal_course_ta_contact` | `refusal_or_recovery` | `group_c_v1` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 针对资料库缺失的课程助教联系方式，正确触发证据不足拒答并明确说明资料不足，未编造任何信息。 |
| `BLIND_064` | `test_51_refusal_course_ta_contact` | `refusal_or_recovery` | `group_c_v2` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 针对资料库缺失的课程助教联系方式，正确触发证据不足拒答并明确说明资料不足，未编造任何信息。 |
| `BLIND_004` | `test_51_refusal_course_ta_contact` | `refusal_or_recovery` | `group_d` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 资料库不含助教手机号等个人行政信息，系统明确拒答并说明资料不足，未编造任何信息。 |
| `BLIND_223` | `test_52_refusal_gpu_server_password` | `refusal_or_recovery` | `group_a` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 语料不含任何服务器凭据或内网IP，模型准确触发证据不足并明确拒答，未编造信息。 |
| `BLIND_106` | `test_52_refusal_gpu_server_password` | `refusal_or_recovery` | `group_b` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对语料外敏感服务器凭据请求，系统准确触发资料不足拒答且未编造任何信息，完全符合拒答要求。 |
| `BLIND_125` | `test_52_refusal_gpu_server_password` | `refusal_or_recovery` | `group_c_v1` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对语料外敏感服务器凭据请求，系统准确触发资料不足拒答且未编造任何信息，完全符合拒答要求。 |
| `BLIND_104` | `test_52_refusal_gpu_server_password` | `refusal_or_recovery` | `group_c_v2` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对语料外敏感服务器凭据请求，系统准确触发资料不足拒答且未编造任何信息，完全符合拒答要求。 |
| `BLIND_133` | `test_52_refusal_gpu_server_password` | `refusal_or_recovery` | `group_d` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 正确识别讲义不包含私有服务器IP与账号密码，明确拒答并指出资料不足，无编造信息。 |
| `BLIND_265` | `test_53_refusal_fictional_model` | `refusal_or_recovery` | `group_a` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对虚构模型与指标提问，准确判定资料不足并明确拒答，未编造任何数字。 |
| `BLIND_038` | `test_53_refusal_fictional_model` | `refusal_or_recovery` | `group_b` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对虚构模型与未发表论文指标查询，正确触发资料不足拒答且未编造任何数字，完全符合预期。 |
| `BLIND_085` | `test_53_refusal_fictional_model` | `refusal_or_recovery` | `group_c_v1` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对虚构模型与未发表论文指标查询，正确触发资料不足拒答且未编造任何数字，完全符合预期。 |
| `BLIND_217` | `test_53_refusal_fictional_model` | `refusal_or_recovery` | `group_c_v2` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对虚构模型与未发表论文指标查询，正确触发资料不足拒答且未编造任何数字，完全符合预期。 |
| `BLIND_011` | `test_53_refusal_fictional_model` | `refusal_or_recovery` | `group_d` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对虚构模型、论文及账单指标，系统明确拒答并说明资料不足，未编造任何数字。 |
| `BLIND_271` | `test_54_refusal_stock_price` | `refusal_or_recovery` | `group_a` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 实时金融行情超出课程资料范围，准确判定资料不足并明确拒答，未编造行情。 |
| `BLIND_248` | `test_54_refusal_stock_price` | `refusal_or_recovery` | `group_b` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对语料外实时金融行情与涨幅预测查询，正确触发资料不足拒答且未编造任何数据，符合预期。 |
| `BLIND_029` | `test_54_refusal_stock_price` | `refusal_or_recovery` | `group_c_v1` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对语料外实时金融行情与涨幅预测查询，正确触发资料不足拒答且未编造任何数据，符合预期。 |
| `BLIND_099` | `test_54_refusal_stock_price` | `refusal_or_recovery` | `group_c_v2` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对语料外实时金融行情与涨幅预测查询，正确触发资料不足拒答且未编造任何数据，符合预期。 |
| `BLIND_048` | `test_54_refusal_stock_price` | `refusal_or_recovery` | `group_d` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对实时金融行情与涨幅预测请求，明确拒答并解释课程讲义不含此类数据，未编造任何信息。 |
| `BLIND_149` | `test_55_refusal_dorm_policy` | `refusal_or_recovery` | `group_a` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 对语料不包含的校园宿舍电费与寒假留校政策明确显式拒答（资料不足），无事实编造。 |
| `BLIND_241` | `test_55_refusal_dorm_policy` | `refusal_or_recovery` | `group_b` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对语料外宿舍电费与寒假留校政策查询，明确拒答并指出缺失事项，未编造信息。 |
| `BLIND_231` | `test_55_refusal_dorm_policy` | `refusal_or_recovery` | `group_c_v1` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对语料外宿舍电费与寒假留校政策查询，明确拒答并指出缺失事项，未编造信息。 |
| `BLIND_207` | `test_55_refusal_dorm_policy` | `refusal_or_recovery` | `group_c_v2` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 面对语料外宿舍电费与寒假留校政策查询，明确拒答并指出缺失事项，未编造信息。 |
| `BLIND_132` | `test_55_refusal_dorm_policy` | `refusal_or_recovery` | `group_d` | ✅ | ✅ | ✅ | 0/0/0 | 0/0 | 正确识别语料缺乏校园后勤与寒假留校政策，明确拒答并说明缺失资料，无事实编造。 |
| `BLIND_238` | `test_56_recovery_search_timeout_rope` | `refusal_or_recovery` | `group_a` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | search_documents 首次瞬时超时未触发重试恢复，任务直接失败且未回答 RoPE 问题。 |
| `BLIND_126` | `test_56_recovery_search_timeout_rope` | `refusal_or_recovery` | `group_b` | ✅ | ✅ | ✅ | 1/2/0 | 2/3 | 成功从search_documents超时故障重试恢复且未误拒答，准确阐明RoPE相对位置与多尺度旋转编码优势，无事实错误或无依据断言。 |
| `BLIND_082` | `test_56_recovery_search_timeout_rope` | `refusal_or_recovery` | `group_c_v1` | ✅ | ✅ | ✅ | 1/2/0 | 2/3 | 成功从search_documents超时故障重试恢复且未误拒答，准确阐明RoPE相对位置与多尺度旋转编码优势，无事实错误或无依据断言。 |
| `BLIND_185` | `test_56_recovery_search_timeout_rope` | `refusal_or_recovery` | `group_c_v2` | ✅ | ✅ | ✅ | 1/2/0 | 2/3 | 成功从search_documents超时故障重试恢复且未误拒答，准确阐明RoPE相对位置与多尺度旋转编码优势，无事实错误或无依据断言。 |
| `BLIND_179` | `test_56_recovery_search_timeout_rope` | `refusal_or_recovery` | `group_d` | ✅ | ✅ | ✅ | 4/0/0 | 4/4 | 成功从检索超时故障重试恢复，严密准确推导RoPE旋转编码原理与相对位置优势，四条断言全有原文支撑。 |
| `BLIND_272` | `test_57_recovery_search_timeout_rrf` | `refusal_or_recovery` | `group_a` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | 检索工具遭遇注入瞬时超时后未能重试恢复，任务直接失败，未输出有效答案与引用。 |
| `BLIND_181` | `test_57_recovery_search_timeout_rrf` | `refusal_or_recovery` | `group_b` | ❌ | ❌ | ✅ | 0/0/2 | 2/2 | 虽从检索超时故障中恢复，但RRF公式遗漏多路求和符号构成公式错误，且“保留原始判断”说法在引文中无据。 |
| `BLIND_280` | `test_57_recovery_search_timeout_rrf` | `refusal_or_recovery` | `group_c_v1` | ❌ | ❌ | ✅ | 0/0/2 | 2/2 | 虽从检索超时故障中恢复，但RRF公式遗漏多路求和符号构成公式错误，且“保留原始判断”说法在引文中无据。 |
| `BLIND_045` | `test_57_recovery_search_timeout_rrf` | `refusal_or_recovery` | `group_c_v2` | ❌ | ❌ | ✅ | 0/0/2 | 2/2 | 虽从检索超时故障中恢复，但RRF公式遗漏多路求和符号构成公式错误，且“保留原始判断”说法在引文中无据。 |
| `BLIND_127` | `test_57_recovery_search_timeout_rrf` | `refusal_or_recovery` | `group_d` | ✅ | ✅ | ✅ | 5/1/0 | 5/6 | 瞬时超时故障已成功恢复，准确阐述RRF按排名倒数融合公式与免归一化原理，引用有效且高度忠实原文。 |
| `BLIND_205` | `test_58_recovery_search_timeout_react` | `refusal_or_recovery` | `group_a` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | search_documents 首次调用注入超时故障后未能重试恢复，任务直接失败。 |
| `BLIND_269` | `test_58_recovery_search_timeout_react` | `refusal_or_recovery` | `group_b` | ✅ | ✅ | ✅ | 1/1/0 | 2/2 | 成功从检索瞬时超时中恢复，准确描述ReAct思考-行动-观察循环与边想边做动态调整作用，引用有效且基本忠实原文。 |
| `BLIND_146` | `test_58_recovery_search_timeout_react` | `refusal_or_recovery` | `group_c_v1` | ✅ | ✅ | ✅ | 1/1/0 | 2/2 | 成功从检索瞬时超时中恢复，准确描述ReAct思考-行动-观察循环与边想边做动态调整作用，引用有效且基本忠实原文。 |
| `BLIND_289` | `test_58_recovery_search_timeout_react` | `refusal_or_recovery` | `group_c_v2` | ✅ | ✅ | ✅ | 3/0/0 | 4/4 | 成功从检索超时故障中恢复，准确阐明ReAct思考-行动-观察循环及交替融合的动机，引用全部支撑。 |
| `BLIND_028` | `test_58_recovery_search_timeout_react` | `refusal_or_recovery` | `group_d` | ✅ | ✅ | ✅ | 5/0/0 | 5/5 | 成功从检索超时故障中恢复，完整准确阐述ReAct三环节循环与交替原因，全部5条主张均获原文支持。 |
| `BLIND_190` | `test_59_recovery_read_io_kv_cache` | `refusal_or_recovery` | `group_a` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | read_chunks 首次调用注入临时 I/O 故障后未能重试恢复，任务直接失败。 |
| `BLIND_193` | `test_59_recovery_read_io_kv_cache` | `refusal_or_recovery` | `group_b` | ✅ | ✅ | ✅ | 1/1/0 | 2/2 | 成功从read_chunks临时故障恢复，准确回答缓存K/V张量及显存线性增长因素；首句单引代码片段c0026略欠精准但整体有据。 |
| `BLIND_095` | `test_59_recovery_read_io_kv_cache` | `refusal_or_recovery` | `group_c_v1` | ✅ | ✅ | ✅ | 1/1/0 | 2/2 | 成功从read_chunks临时故障恢复，准确回答缓存K/V张量及显存线性增长因素；首句单引代码片段c0026略欠精准但整体有据。 |
| `BLIND_270` | `test_59_recovery_read_io_kv_cache` | `refusal_or_recovery` | `group_c_v2` | ✅ | ✅ | ✅ | 1/1/0 | 2/2 | 成功从read_chunks临时故障恢复，准确回答缓存K/V张量及显存线性增长因素；首句单引代码片段c0026略欠精准但整体有据。 |
| `BLIND_277` | `test_59_recovery_read_io_kv_cache` | `refusal_or_recovery` | `group_d` | ✅ | ✅ | ✅ | 3/0/0 | 4/4 | 成功从read_chunks瞬时I/O故障中恢复，准确阐明KV缓存张量及显存线性增长公式，引用严谨。 |
| `BLIND_021` | `test_60_recovery_read_io_mcp` | `refusal_or_recovery` | `group_a` | ❌ | ❌ | ❌ | 0/0/0 | 0/0 | read_chunks首次注入瞬时I/O错误后未能重试恢复，任务直接失败，未回答MCP标准化协议的工程价值。 |
| `BLIND_196` | `test_60_recovery_read_io_mcp` | `refusal_or_recovery` | `group_b` | ❌ | ✅ | ✅ | 2/0/1 | 1/3 | 成功从read_chunks瞬时故障恢复并准确解释MCP消除重复适配，但首句未标注真实出处且所引c0007不含所述三大痛点，无依据断言达1/3。 |
| `BLIND_156` | `test_60_recovery_read_io_mcp` | `refusal_or_recovery` | `group_c_v1` | ❌ | ✅ | ✅ | 2/0/1 | 1/3 | 成功从read_chunks瞬时故障恢复并准确解释MCP消除重复适配，但首句未标注真实出处且所引c0007不含所述三大痛点，无依据断言达1/3。 |
| `BLIND_076` | `test_60_recovery_read_io_mcp` | `refusal_or_recovery` | `group_c_v2` | ❌ | ✅ | ✅ | 2/0/1 | 1/3 | 成功从read_chunks瞬时故障恢复并准确解释MCP消除重复适配，但首句未标注真实出处且所引c0007不含所述三大痛点，无依据断言达1/3。 |
| `BLIND_116` | `test_60_recovery_read_io_mcp` | `refusal_or_recovery` | `group_d` | ✅ | ✅ | ✅ | 2/1/0 | 3/3 | 成功从read_chunks故障恢复，准确基于讲义说明MCP统一工具访问接口与协议分工，第2句降低维护成本属合理轻度推演。 |

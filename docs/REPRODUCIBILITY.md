# 完整复现指南、验证记录与资源开销说明（v1.0 / PR6 定稿）

本文档提供在全新干净环境中复现 LocalStudyAgent `v1.0` 全部离线与云端协同流程（依赖安装、环境自检、冻结配置验签、样例导入与去重、本地多步 Agent 与导出、PR1–PR4 开发集评测、PR5 60 题冻结实验与离线重算、Streamlit 界面）的精确步骤，并如实记录 PR6 隔离干净环境复现验证结果与资源开销账本。

---

## 1. 硬件与软件基线

- **实测硬件**：Apple MacBook Pro（M1 Pro 8 核 CPU，16 GiB 统一内存），macOS 26.2（arm64）。
- **Python 与依赖管理**：Python 3.12（实测 `3.12.14`）、`uv`（实测 `0.12.18`），全部 78 个依赖精确锁定于根目录 `uv.lock`。
- **本地推理运行时**：Ollama `0.40.16`（Metal GPU 加速），监听 `http://127.0.0.1:11435`，禁用 Ollama 云端（`OLLAMA_NO_CLOUD=1`）。
- **本地嵌入模型**：`BAAI/bge-small-zh-v1.5`（512 维，最大上下文 512 tokens，批处理完成后立即卸载以控制 16 GiB 内存峰值）。

---

## 2. 固定模型版本、冻结配置与哈希清单

本项目**绝不依赖浮动 `latest` 标签**，所有模型权重、云端快照、Prompt 模板、检索/校验/路由阈值与基准集均已于 PR4（`v0.4`）冻结并在 PR5/PR6 全程保持零漂移：

| 项目 | 固定标识 / 参数 | 冻结哈希 / 价格表日期 | 资源 / 费用参考 |
| --- | --- | --- | --- |
| 本地主模型 | Ollama `qwen3:8b` Q4_K_M（`num_ctx=4096`、`think=false`） | digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` | 驻留约 4.73 GiB，生成约 23 tok/s，无 API 费用 |
| 本地快速基线 | Ollama `qwen3:4b` Q4_K_M（`num_ctx=4096`、`think=false`） | digest `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7` | 驻留约 2.96 GiB，生成约 41–42 tok/s，无 API 费用 |
| 云端协同模型 | 阿里云百炼 `deepseek-v4.1-flash-1017`（`enable_thinking=false`） | 价格表日期 `2026-12-08` | 忙时保守标准价：输入 ¥2.00/M、输出 ¥8.00/M（闲时 5 折） |
| 检索与分块 | `BAAI/bge-small-zh-v1.5`、`c450_o60`、`top_k=5`、`min_score=0.35` | 不引入 BM25（PR4 开发集错误分析决策） | 30 份语料 2,548 块；6 份样例 464 块 |
| 校验与路由 v2 | `check_support` `single` 模式（≤3 条/题）、低置信阈值 `0.65` | `v1`/`v2` 配置一键切换 | 单条校验中位约 `4.99 s` |
| PR5 冻结配置总哈希 | `configs/frozen_pr5.yaml` + `configs/frozen_experiment_manifest.json` | `292b182f19715a4a5d267e645f4633170043a81ce8963c5345ffff4309f42049` | `scripts/freeze_config.py --verify` 静态验签（env 无关） |
| Prompt 模板包哈希 | 7 组 Agent + `check_support` 系统/用户模板 | `e5c4c79de1c0b2578ea5d7dee0fbea77ddffa9aa049b694bdc9649314ef36900` | 纳入 `pytest` 永久锁定 |
| 60 题冻结测试集 | `benchmarks/test_tasks_60.json`（PR2 冻结） | `9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03` | 仅 PR5 正式主实验与消融使用 |
| 100 条支持性标注集 | `benchmarks/support_eval_dev_100.json` | `78efb43fb80382b6c84083e9313b047abfb7f337974123f95e64d5e59ef40b1f` | 配套人工审阅表 `reports/PR4_SUPPORT_ANNOTATION_REVIEW.md` |

统一推理参数：`temperature=0.0`、`seed=42`，16 GiB 内存下坚持单模型串行执行。安全硬上限：`max_steps=8`、`max_retries_per_step=1`、`max_model_calls=12`、`max_requests_per_task=2`（`hybrid`）、单任务预算 `¥0.50`、实验总预算 `¥50.00`、`cloud_model.enabled=false`（离线优先）。

---

## 3. 离线核心流程复现（无需任何 API 密钥）

```bash
# 1. 克隆并同步锁定依赖
uv sync --frozen

# 2. 启动本地 Ollama 服务（首次拉取 bge-small-zh-v1.5 建议开启国内镜像并禁用 xet）
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
./scripts/start_local_model.sh

# 3. 环境、模型 digest 与冻结配置哈希自检（默认离线，零外网请求）
uv run python scripts/doctor.py
uv run python scripts/freeze_config.py --verify

# 4. 导入公开多格式样例资料（6 份：PDF / MD / TXT；重复执行自动按 SHA-256 跳过）
uv run python scripts/ingest.py --input data/sample
uv run python scripts/ingest.py --input data/sample

# 5. 命令行执行纯本地任务（默认对照组 B；可加 --check-support 或 --mode rag）
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"
uv run python scripts/ask.py --mode rag --query "缩放点积注意力为什么要除以根号 d_k？"

# 6. 运行离线演示（多步任务、瞬时故障恢复、路由 v1/v2 升级与 ¥0.00 预算硬拦截）
uv run python scripts/demo_pr2.py
uv run python scripts/demo_pr3.py --mock
uv run python scripts/demo_pr4.py --mock

# 7. 离线由 PR5 公开原始 JSON 日志重算全部 60 题主实验/三项消融/重复性指标与 4 张图表（零模型调用）
uv run python scripts/eval_pr5.py --recompute --charts

# 8. 运行全部 71 项离线自动化测试
uv run pytest

# 9. 启动本地 Streamlit 三页面界面（默认完全本地模式）
uv run streamlit run app.py
```

---

## 4. PR6 隔离干净虚拟环境独立复现验证记录（2026-12-20）

为履行 PR6 复现验收要求，我们在本机创建了完全隔离的临时目录（仅导出 Git 跟踪文件，**无 `.env`、无 `CLOUD_API_KEY`、无既有 `.venv`、无既有 `runs/`、使用全新 BGE 缓存目录**），严格按 README 从零执行全部 12 项离线复现步骤，验证完成后彻底删除临时目录（完整原始记录见 [`reports/pr6_clean_repro_verification.json`](../reports/pr6_clean_repro_verification.json)）。**说明：本次为本机全新干净虚拟环境验证，未进行跨机他人复现。**

### 4.1 复现过程暴露并修复的真实阻断缺陷

- **暴露问题**：首次在无 `.env` 的隔离干净环境中执行 `scripts/freeze_config.py --verify` 与 `pytest` 时，验签意外失败（`live=3de8d636... != recorded=292b182f...`），导致 3 项冻结清单相关单元测试失败。
- **根因定位**：`src/local_study_agent/freeze.py` 中的 `_portable_default_config_dict()` 调用了 `load_config()` 与 `safe_dict()`，把运行期密钥存在状态 `cloud_model.api_key_configured`（有 `.env` 时为 `True`，干净无密钥环境为 `False`）及潜在 shell 环境变量混入了冻结哈希计算。
- **最小化修复（保持功能冻结与实验零漂移）**：新增 `config.load_static_config()` 严格从磁盘读取受控 `configs/default.yaml`（忽略 `.env` 与 shell 环境变量），在 `freeze.py` 中移除 `api_key_configured` 后计算环境无关 `portable_config_sha256`（同时严格兼容 PR4/PR5 已记录的冻结清单，未修改任何冻结配置文件、Prompt、检索或路由逻辑），并在 `tests/test_benchmarks.py` 新增有无密钥与环境变量干扰回归测试（离线单测由 70 项增至 **71 项**）。

### 4.2 修复后隔离干净环境 12 项全通过实测表

| 步骤 | 命令（无 `.env` / 零密钥） | 退出码 | 实测耗时 | 核验结果 |
| --- | --- | :---: | ---: | --- |
| 1 | `uv sync --frozen` | `0` | `0.76 s` | 全新 `.venv` 成功安装全部 78 个锁定包 |
| 2 | `scripts/freeze_config.py --verify` | `0` | `2.79 s` | `Frozen PR5 Config Verification: OK`（环境无关验签通过） |
| 3 | `scripts/demo_pr3.py --mock` | `0` | `2.97 s` | 路由 v1 T1/T3 升级、¥0.00 拦截与超时保守入账全通过 |
| 4 | `scripts/demo_pr4.py --mock` | `0` | `0.88 s` | 路由 v2 T4/T5 升级、低置信改写与 ¥0.00 拦截全通过 |
| 5 | `scripts/eval_pr5.py --recompute --charts` | `0` | `2.58 s` | 零模型调用重算全套 PR5 汇总（262 云端调用 / ¥1.607514）与 4 张图表 |
| 6 | `pytest -q` | `0` | `12.72 s` | **71/71 离线自动化测试全部通过** |
| 7 | `scripts/doctor.py` | `0` | `0.33 s` | `Ollama reachable=True`、`digest_match=True`、`key_configured=False` |
| 8 | `scripts/ingest.py --input data/sample`（首导） | `0` | `111.43 s` | 全新拉取 `bge-small-zh-v1.5` 并导入 6 份 PDF/MD/TXT（464 分块） |
| 9 | `scripts/ingest.py --input data/sample`（去重） | `0` | `0.26 s` | SHA-256 去重全部命中：新增 0 份、跳过重复 6 份 |
| 10 | `scripts/ask.py --query "缩放点积注意力..."` | `0` | `59.39 s` | 纯本地对照组 B 6 步完成、有效引用 1/1、导出 `2274` 字节 Markdown |
| 11 | `scripts/ask.py --mode rag --query "..."` | `0` | `26.13 s` | 纯本地对照组 A 单次 RAG 完成、有效引用 1/1 |
| 12 | `scripts/demo_pr2.py` | `0` | `275.82 s` | 4 类多步本地任务与 `search_documents` 超时故障重试恢复 4/4 完成 |

- **不变式与收尾审计**：干净 SQLite 数据库共记录 6 份文档、464 个分块、6 个任务、69 条事件，累计云端 API 费用 **`¥0.000000`**，在 `runs/exports/` 生成 11 份有效 Markdown 成果；`data/sample/` 全部 6 份原始文件运行前后 SHA-256 **100% 一致**；验证完成后隔离临时目录已彻底删除。

---

## 5. 可选：云端协同与历史评测全量复现

如需运行真实云端连通性探针、混合路由实机演示或从头重跑 PR3–PR5 实验，请在根目录创建 `.env`（已被 `.gitignore` 忽略，**严禁提交 Git**）：

```env
OLLAMA_HOST=http://127.0.0.1:11435
CLOUD_API_ENABLED=false
CLOUD_API_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
CLOUD_MODEL_ID=deepseek-v4.1-flash-1017
CLOUD_API_KEY=你的阿里云百炼APIKey
```

```bash
# 1. 云端连通性探针（实测约 ¥0.000084）
uv run python scripts/doctor.py --check-cloud

# 2. 命令行体验 hybrid 路由 v2 与真实 API 版 PR4 四场景演示
uv run python scripts/ask.py --agent-mode hybrid --router-version v2 --query "根据注意力机制讲义编写 2 道练习题（含题干、答案、解析与来源）。"
uv run python scripts/demo_pr4.py

# 3. PR1–PR4 开发集与专项验证复现
uv run python scripts/eval.py --config configs/eval.yaml --group b
uv run python scripts/eval.py --config configs/eval.yaml --group fault
uv run python scripts/eval.py --config configs/eval.yaml --group abcd-compare
uv run python scripts/eval.py --config configs/eval.yaml --group support-eval      # 纯本地 100 条支持性评测，¥0.00
uv run python scripts/eval.py --config configs/eval.yaml --group router-v2-verify  # 5 例路由 v2 实机验证，约 ¥0.021
uv run python scripts/eval.py --config configs/eval.yaml --group pr4-compare-only  # 离线重算 PR4 三组对比

# 4. PR5 60 题冻结测试集全量实机复现（支持逐题断点续跑，累计云端费用约 ¥1.61）
uv run python scripts/eval_pr5.py --run main-all          # A/B/C-v1/C-v2/D 各 60 题（约 4 小时）
uv run python scripts/eval_pr5.py --run ablations-all     # 消融一 60 题 + 消融二 cap=0/1 各 20 题（约 2 小时）
uv run python scripts/eval_pr5.py --run repeats-all       # 预固定 20 题第 2 遍重复稳定性测试（约 1.4 小时）
uv run python scripts/eval_pr5.py --posthoc-support       # 五组统一事后 check_support 校准（纯本地，¥0.00）
uv run python scripts/eval_pr5.py --recompute --charts    # 离线重算全部指标与 4 张中文图表
```

---

## 6. 全项目累计资源与 API 费用账本

| 阶段 | 本地算力与运行内容（Apple M1 Pro 16 GiB，无 API 费用） | 云端 API 调用 | 实测云端费用 |
| --- | --- | ---: | ---: |
| PR1 (`v0.1`) | 4B/8B 20 题探测、分块/top-k 对比、30 题开发集 Group A | 0 次 | ¥0.000000 |
| PR2 (`v0.2`) | 30 题开发集 Group B（两轮）、5 例故障恢复、PR2 演示 | 0 次 | ¥0.000000 |
| PR3 (`v0.3`) | 云端探针、5 例升级验证、12 题开发集 C/D 对比与 UI 演练 | 约 40 次 | 约 ¥0.217 |
| PR4 (`v0.4`) | 100 条 `single`/`batch` 校验器评测、5 例路由 v2 验证、30 题两轮 C-v2 对比 | 约 18 次 | 约 ¥0.12 |
| **PR5 (`v0.5`)** | 60 题主实验（5 组）+ 三项消融 + 20 题重复测试 + 事后支持性校准（共 13 组，约 8 小时本地串行推理） | **262 次** | **¥1.607514** |
| **PR6 (`v1.0`)** | 隔离干净虚拟环境 12 项离线验证（¥0.00）+ Streamlit 实机 Demo 截图（1 次 `v2_T4` 升级） | 1 次 | ¥0.006210 |
| **全项目累计** | 本地 Ollama `qwen3:8b`/`4b` + CPU `bge-small-zh-v1.5` | **约 321 次** | **约 ¥1.95（远低于 ¥50.00 上限）** |

---

## 7. 常见问题排查（FAQ）

1. **开启系统 HTTP 代理后访问本地 Ollama `127.0.0.1:11435` 报 `400 Bad Request`**：`OllamaAdapter` 已对本地回环地址强制设置 `trust_env=False`，无需手动关闭系统代理。
2. **首次拉取 `BAAI/bge-small-zh-v1.5` 缓慢或卡住**：设置 `export HF_ENDPOINT=https://hf-mirror.com` 与 `export HF_HUB_DISABLE_XET=1`；若已有缓存目录可通过 `LSA_HF_CACHE=/path/to/hf_cache` 直接复用。
3. **16 GiB 内存下同时运行嵌入与 8B 模型出现内存紧张**：系统默认单模型串行执行，批量嵌入后调用 `embedder.unload()`，评测批次结束后向 Ollama 发送 `keep_alive=0` 卸载权重；若仍有压力可切换 `configs/fast_4b.yaml`（`qwen3:4b` 驻留约 2.96 GiB）。
4. **预算设为 `¥0.00` 或未配置 `CLOUD_API_KEY` 时提示拒绝云端调用**：`BudgetDenialError` 与 `CloudModelError(config_error)` 均为预期保护机制，确保零未授权外网请求与零密钥泄露。
5. **导出文件名包含 `..` 或绝对路径被拒**：`export_markdown` 仅允许写入 `runs/exports/`，`PathTraversalError` 为预期安全拦截。
6. **导入 PDF 报 `ScannedPDFError` 或 `GarbledPDFEncodingError`**：第一版明确不支持无文本层的扫描件 OCR 及缺少 `/ToUnicode` 映射的旧版乱码 PDF，需使用文本层完整的 PDF/MD/TXT 讲义。

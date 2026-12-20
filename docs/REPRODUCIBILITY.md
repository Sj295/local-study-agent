# 复现指南与资源开销说明（PR5 / v0.5）

本文档提供在干净环境中复现 LocalStudyAgent `v0.5` 全部离线与云端协同流程（环境自检、冻结配置哈希验签、样例导入、PR1–PR4 开发集评测、**PR5 60 题冻结测试集主实验 / 三项消融 / 20 题重复测试 / 盲评解盲与离线图表重算**及 Streamlit 界面）的精确步骤。

## 1. 硬件与软件基线

- **实测硬件**：Apple MacBook Pro（M1 Pro 8 核 CPU，16 GiB 统一内存），macOS 26.2（arm64）。
- **Python 与依赖管理**：Python 3.12（实测 `3.12.14`）、`uv`（实测 `0.12.18`），全部依赖锁定在根目录 `uv.lock`。
- **本地推理运行时**：Ollama `0.40.16`（Metal GPU 加速），监听 `http://127.0.0.1:11435`，默认关闭 Ollama 云端（`OLLAMA_NO_CLOUD=1`）。
- **本地嵌入模型**：`BAAI/bge-small-zh-v1.5`（512 维，最大上下文 512 tokens，批量计算后卸载）。

## 2. 固定模型版本、冻结配置与哈希清单（PR5 正式配置）

本项目**不依赖浮动 `latest` 标签**，所有模型权重、云端快照、Prompt 模板、检索/校验/路由参数与基准集均已于 PR4（`v0.4`）冻结并记录在 `configs/frozen_pr5.yaml` 与 `configs/frozen_experiment_manifest.json`：

| 项目 | 固定标识 / 参数 | 冻结哈希 / 价格表日期 | 资源 / 费用参考 |
| --- | --- | --- | --- |
| 本地主模型 | Ollama `qwen3:8b` Q4_K_M（`num_ctx=4096`、`think=false`） | digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` | 驻留约 4.73 GiB，无 API 费用 |
| 本地快速基线 | Ollama `qwen3:4b` Q4_K_M（`num_ctx=4096`、`think=false`） | digest `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7` | 驻留约 2.96 GiB，无 API 费用 |
| 云端协同模型 | 阿里云百炼 `deepseek-v4.1-flash-1017`（`enable_thinking=false`） | 价格表日期 `2026-12-08` | 忙时保守标准价：输入 ¥2.00/M、输出 ¥8.00/M（闲时 5 折） |
| 检索与分块 | `BAAI/bge-small-zh-v1.5`、`c450_o60`、`top_k=5`、`min_score=0.35` | 不引入 BM25（开发集错误分析决策） | 30 份语料共 2,548 块，CPU 嵌入后即卸载 |
| 校验与路由 v2 | `check_support` `single` 模式（最多 3 条/题）、低置信阈值 `0.65` | `v1`/`v2` 可通过配置热切换 | 单条校验中位约 `4.99 s` |
| PR5 冻结配置总哈希 | `configs/frozen_pr5.yaml` + `configs/default.yaml` + Prompt + 数据集 | `292b182f19715a4a5d267e645f4633170043a81ce8963c5345ffff4309f42049` | `scripts/freeze_config.py --verify` 一键验签 |
| Prompt 模板包哈希 | 7 组 Agent + `check_support` 系统/用户模板 | `e5c4c79de1c0b2578ea5d7dee0fbea77ddffa9aa049b694bdc9649314ef36900` | 纳入 `pytest` 锁定 |
| 60 题冻结测试集 | `benchmarks/test_tasks_60.json`（PR2 冻结，PR4 零触碰） | `9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03` | 仅 PR5 正式主实验与消融使用 |
| 100 条支持性标注集 | `benchmarks/support_eval_dev_100.json`（PR4 开发集真实抽样） | `78efb43fb80382b6c84083e9313b047abfb7f337974123f95e64d5e59ef40b1f` | 配套人工审阅表 `reports/PR4_SUPPORT_ANNOTATION_REVIEW.md` |

统一推理参数：`temperature=0.0`、`seed=42`，16 GiB 内存下坚持单模型串行执行。安全硬上限：`max_steps=8`、`max_retries_per_step=1`、`max_model_calls=12`、`max_requests_per_task=2`（`hybrid`）、单任务预算 `¥0.50`、实验总预算 `¥50.00`、`cloud_model.enabled=false`（离线优先）。

## 3. 离线核心流程复现（无需任何 API 密钥）

```bash
# 1. 同步锁定依赖
uv sync --frozen

# 2. 启动本地 Ollama 服务（首次下载 bge 嵌入可设 HF_ENDPOINT=https://hf-mirror.com 与 HF_HUB_DISABLE_XET=1）
./scripts/start_local_model.sh

# 3. 环境、模型 digest 与冻结 PR5 配置自检（默认离线不发外网请求）
uv run python scripts/doctor.py
uv run python scripts/freeze_config.py --verify

# 4. 导入公开多格式样例资料（6 份：PDF / MD / TXT）
uv run python scripts/ingest.py --input data/sample

# 5. 命令行执行本地任务（默认对照组 B；可加 --check-support 开启本地引用支持性校验，或 --mode rag 切换对照组 A）
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"
uv run python scripts/ask.py --check-support --query "缩放点积注意力为什么要除以根号 d_k？"

# 6. 运行 PR2 / PR3 / PR4 离线演示（零 API 密钥）
uv run python scripts/demo_pr2.py
uv run python scripts/demo_pr3.py --mock
uv run python scripts/demo_pr4.py --mock

# 7. 运行 100 条“断言—引用”对 check_support 校验器评测（纯本地 Ollama，¥0.00，约 8.5 分钟）
uv run python scripts/eval.py --config configs/eval.yaml --group support-eval

# 8. 离线由 PR5 公开原始 JSON 日志重算 60 题主实验/三项消融/20 题重复性汇总与 4 张中文图表（零模型调用）
uv run python scripts/eval_pr5.py --recompute --charts

# 9. 运行全部 70 项离线自动化测试
uv run pytest

# 10. 启动本地 Streamlit 界面（默认完全本地模式）
uv run streamlit run app.py
```

## 4. 云端协同与 PR3 / PR4 实机对比复现

如需运行真实云端冒烟、路由 v2 验证与 30 题开发集 B/C-v1/C-v2 对比，请在项目根目录创建 `.env`（已被 `.gitignore` 忽略，**严禁提交到 Git**）：

```env
OLLAMA_HOST=http://127.0.0.1:11435
CLOUD_API_ENABLED=false
CLOUD_API_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
CLOUD_MODEL_ID=deepseek-v4.1-flash-1017
CLOUD_API_KEY=你的阿里云百炼APIKey
```

随后按需运行以下命令：

```bash
# 1. 单次极小云端连通性探针（实测约 ¥0.000084）
uv run python scripts/doctor.py --check-cloud

# 2. 命令行运行 hybrid 路由 v2（含 check_support）与 cloud 模式
uv run python scripts/ask.py --agent-mode hybrid --router-version v2 --query "根据注意力机制讲义编写 2 道练习题（含题干、答案、解析与来源）。"
uv run python scripts/ask.py --agent-mode hybrid --router-version v2 --inject-local-fault unsupported_claim --query "根据注意力机制讲义编写 2 道练习题（含题干、答案、解析与来源）。"

# 3. 真实 API 版 PR4 四场景演示（写入 reports/demo_pr4_transcript.json）
uv run python scripts/demo_pr4.py

# 4. PR4 5 例真实“本地 + 云端”路由 v2（T4/T5/零预算/拒答隔离/v1切换）验证（总费用约 ¥0.021）
uv run python scripts/eval.py --config configs/eval.yaml --group router-v2-verify

# 5. PR4 30 题开发集 B / C-v1 / C-v2 全量对比（或分项 --group pr4-b / pr4-cv1 / pr4-cv2）
uv run python scripts/eval.py --config configs/eval.yaml --group pr4-all

# 6. 仅基于已保存 JSON 日志确定性重算 PR4 三组对比表与 PR3 四组对比表
uv run python scripts/eval.py --config configs/eval.yaml --group pr4-compare-only
uv run python scripts/eval.py --config configs/eval.yaml --group abcd-compare

# 7. PR5 60 题冻结测试集全量实机复现（严格校验 PR4 冻结哈希，支持逐题断点续跑，累计云端费用约 ¥1.61）
uv run python scripts/eval_pr5.py --run main-all          # A/B/C-v1/C-v2/D 各 60 题（约 4 小时）
uv run python scripts/eval_pr5.py --run ablations-all     # 消融一 60 题 + 消融二 cap=0/1 各 20 题（约 2 小时）
uv run python scripts/eval_pr5.py --run repeats-all       # 预固定 20 题第 2 遍重复稳定性测试（约 1.4 小时）
uv run python scripts/eval_pr5.py --posthoc-support       # 五组统一事后 check_support 校准（纯本地，¥0.00）
uv run python scripts/eval_pr5.py --recompute --charts    # 离线重算全部指标与 4 张中文图表
```

## 5. 常见问题排查

1. **本机开启 HTTP 代理导致连接 `127.0.0.1:11435` 报 `400 Bad Request`**：`OllamaAdapter` 已对回环地址自动禁用环境变量代理（`trust_env=False`）。
2. **`hf-mirror.com` 下载 `bge-small-zh-v1.5` 卡住**：设置 `HF_HUB_DISABLE_XET=1`。
3. **预算设为 `¥0.00` 或未配置密钥时提示拒绝升级**：`BudgetDenialError` 与 `CloudModelError(config_error)` 为预期保护行为，确保不会发起未授权请求或泄露密钥。
4. **`freeze_config.py --verify` 报错**：说明 `configs/default.yaml`、`configs/frozen_pr5.yaml`、Prompt 模板或冻结基准集被修改；若属于有计划的版本变更，需记录原因并用 `scripts/freeze_config.py --write` 重新锁定后重跑完整受影响配置。
5. **导出文件包含 `..` 或绝对路径被拒**：`export_markdown` 仅允许写入 `runs/exports/`，`PathTraversalError` 为预期安全拦截。

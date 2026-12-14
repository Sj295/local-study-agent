# 复现指南与资源开销说明（PR3 / v0.3）

本文档提供在干净环境中复现 LocalStudyAgent `v0.3` 全部离线与云端协同流程（环境自检、样例导入、对照组 A/B/C/D、故障恢复验证、路由 v1 升级验证、12 题分层开发集对比与 Streamlit 界面）的精确步骤。

## 1. 硬件与软件基线

- **实测硬件**：Apple MacBook Pro（M1 Pro 8 核 CPU，16 GiB 统一内存），macOS 26.2（arm64）。
- **Python 与依赖管理**：Python 3.12（实测 `3.12.14`）、`uv`（实测 `0.12.18`），全部依赖锁定在根目录 `uv.lock`。
- **本地推理运行时**：Ollama `0.40.16`（Metal GPU 加速），监听 `http://127.0.0.1:11435`，默认关闭 Ollama 云端（`OLLAMA_NO_CLOUD=1`）。
- **本地嵌入模型**：`BAAI/bge-small-zh-v1.5`（512 维，最大上下文 512 tokens，批量计算后卸载）。

## 2. 固定模型版本、Digest 与云端价格表

本项目**不依赖浮动 `latest` 标签**，本地权重与云端快照均严格固定：

| 角色 | 服务与标识 | 规格 / 接口 | 固定校验 / 价格表日期 | 资源 / 费用参考 |
| --- | --- | --- | --- | --- |
| 本地主模型 | Ollama `qwen3:8b` | Q4_K_M，`num_ctx=4096`、`think=false` | digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` | 驻留约 4.73 GiB，无 API 费用 |
| 本地快速基线 | Ollama `qwen3:4b` | Q4_K_M，`num_ctx=4096`、`think=false` | digest `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7` | 驻留约 2.96 GiB，无 API 费用 |
| 云端协同模型 | 阿里云百炼 `deepseek-v4.1-flash-1017` | OpenAI 兼容 `/chat/completions`，`enable_thinking=false`、`json_object` | 价格表日期 `2026-12-08` | 忙时保守标准价：输入 ¥2.00/M、输出 ¥8.00/M（闲时 5 折） |

统一推理参数：`temperature=0.0`、`seed=42`，16 GiB 内存下坚持单模型串行执行。安全硬上限：`max_steps=8`、`max_retries_per_step=1`、`max_model_calls=12`、`max_requests_per_task=2`（`hybrid`）、单任务预算 `¥0.50`、实验总预算 `¥50.00`、`cloud_model.enabled=false`（离线优先）。

## 3. 离线核心流程复现（无需任何 API 密钥）

```bash
# 1. 同步锁定依赖
uv sync --frozen

# 2. 启动本地 Ollama 服务（首次下载 bge 嵌入可设 HF_ENDPOINT=https://hf-mirror.com 与 HF_HUB_DISABLE_XET=1）
./scripts/start_local_model.sh

# 3. 环境、模型 digest 与云端配置自检（默认离线不发外网请求）
uv run python scripts/doctor.py

# 4. 导入公开多格式样例资料（6 份：PDF / MD / TXT）
uv run python scripts/ingest.py --input data/sample

# 5. 命令行执行本地任务（默认对照组 B；可加 --mode rag 切换对照组 A）
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"
uv run python scripts/ask.py --mode rag --query "缩放点积注意力为什么要除以根号 d_k？"

# 6. 运行 PR2 本地演示与 PR3 离线模拟演示（均零密钥）
uv run python scripts/demo_pr2.py
uv run python scripts/demo_pr3.py --mock

# 7. 运行全部 57 项离线自动化测试（约 1.5 秒）
uv run pytest

# 8. 启动本地 Streamlit 界面（默认完全本地模式）
uv run streamlit run app.py
```

## 4. 云端协同与 PR3 实机对比复现

如需运行真实云端冒烟与 Group C/D 实测，请在项目根目录创建 `.env`（已被 `.gitignore` 忽略，**严禁提交到 Git**）：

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

# 2. 命令行运行 hybrid（对照组 C）与 cloud（对照组 D）模式
uv run python scripts/ask.py --agent-mode hybrid --query "根据注意力机制讲义编写 2 道练习题（含题干、答案、解析与来源）。"
uv run python scripts/ask.py --agent-mode hybrid --inject-local-fault invalid_citation --query "根据注意力机制讲义编写 2 道练习题（含题干、答案、解析与来源）。"
uv run python scripts/ask.py --agent-mode cloud --query "缩放点积注意力为什么要除以根号 d_k？"

# 3. 真实 API 版 PR3 四场景演示（写入 reports/demo_pr3_transcript.json）
uv run python scripts/demo_pr3.py

# 4. 5 例真实“本地 + 云端”路由 v1 升级与零预算拦截验证（实测总费用约 ¥0.015）
uv run python scripts/eval.py --config configs/eval.yaml --group escalation

# 5. 12 题分层开发集 Group C / Group D 实测并自动生成 A/B/C/D 同题对比（实测总费用约 ¥0.20）
uv run python scripts/eval.py --config configs/eval.yaml --group cd

# 6. 仅基于已保存 JSON 日志重算 A/B/C/D 对比表
uv run python scripts/eval.py --config configs/eval.yaml --group abcd-compare
```

## 5. 常见问题排查

1. **本机开启 HTTP 代理导致连接 `127.0.0.1:11435` 报 `400 Bad Request`**：`OllamaAdapter` 已对回环地址自动禁用环境变量代理（`trust_env=False`）。
2. **`hf-mirror.com` 下载 `bge-small-zh-v1.5` 卡住**：设置 `HF_HUB_DISABLE_XET=1`。
3. **预算设为 `¥0.00` 或未配置密钥时提示拒绝升级**：`BudgetDenialError` 与 `CloudModelError(config_error)` 为预期保护行为，确保不会发起未授权请求或泄露密钥。
4. **导出文件包含 `..` 或绝对路径被拒**：`export_markdown` 仅允许写入 `runs/exports/`，`PathTraversalError` 为预期安全拦截。

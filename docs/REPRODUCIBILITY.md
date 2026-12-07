# 复现指南与资源开销说明（PR2 / v0.2）

本文档提供在干净环境中复现 LocalStudyAgent `v0.2` 全部离线流程（环境自检、样例导入、普通 RAG 对照组 A、纯本地多步 Agent 对照组 B、故障恢复验证、30 题开发集 A/B 对比与 Streamlit 界面）的精确步骤。

## 1. 硬件与软件基线

- **实测硬件**：Apple MacBook Pro（M1 Pro 8 核 CPU，16 GiB 统一内存），macOS 26.2（arm64）。
- **Python 与依赖管理**：Python 3.12（实测 `3.12.14`）、`uv`（实测 `0.12.18`），全部依赖锁定在根目录 `uv.lock`。
- **本地推理运行时**：Ollama `0.40.16`（Metal GPU 加速），本地监听 `http://127.0.0.1:11435`，默认关闭云端（`OLLAMA_NO_CLOUD=1`）。
- **本地嵌入模型**：`BAAI/bge-small-zh-v1.5`（512 维，最大上下文 512 tokens，支持批量计算后卸载）。

## 2. 固定模型版本与 Digest

本项目**不依赖浮动 `latest` 标签**，所有实验与配置绑定具体 digest：

| 角色 | Ollama 标签 | 量化规格 | 固定 Digest | 模型驻留内存（Ollama `/api/ps`） |
| --- | --- | --- | --- | ---: |
| 主模型 | `qwen3:8b` | Q4_K_M | `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` | 约 4.73 GiB |
| 快速基线 | `qwen3:4b` | Q4_K_M | `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7` | 约 2.96 GiB |

统一推理参数：`num_ctx=4096`、`temperature=0.0`、`seed=42`、`think=false`，单模型串行执行。Agent 安全硬上限：`max_steps=8`、`max_retries_per_step=1`、`max_model_calls=12`、`cloud_model.enabled=false`。

## 3. 全新环境安装与运行步骤

### 步骤 1：同步锁定依赖

```bash
uv sync --frozen
```

### 步骤 2：启动本地 Ollama 服务

```bash
./scripts/start_local_model.sh
```

若首次运行需拉取 `BAAI/bge-small-zh-v1.5`，国内网络建议预先设置：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
```

### 步骤 3：核心命令契约（全部无需任何 API 密钥）

```bash
# 1. 环境、Agent 上限与模型 digest 诊断
uv run python scripts/doctor.py

# 2. 导入公开多格式样例资料（6 份：PDF / MD / TXT）
uv run python scripts/ingest.py --input data/sample

# 3. 命令行单次任务执行（默认运行 Group B 多步 Agent 并导出至 runs/exports/；加 --mode rag 可切换 Group A）
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"
uv run python scripts/ask.py --mode rag --query "缩放点积注意力为什么要除以根号 d_k？"
uv run python scripts/ask.py --query "解释 RAG 基本流程" --inject-transient-fault

# 4. 一键运行 PR2 四场景演示（跨文档比较、复习提纲、3 道练习题、瞬时故障重试恢复）
uv run python scripts/demo_pr2.py

# 5. 启动三页面本地界面（支持多步步骤展示、故障恢复演练、Markdown 下载与实时取消）
uv run streamlit run app.py

# 6. 运行全部离线单元测试（43 项，含 60 题冻结测试集 SHA-256 锁定检查，约 1.2 秒）
uv run pytest
```

### 步骤 4：复现评测实验（PR1 + PR2）

```bash
# PR1：20 题本地模型探测（8B 与 4B）
uv run python scripts/probe_20.py --model qwen3:8b
uv run python scripts/probe_20.py --model qwen3:4b

# PR1：30 题开发集检索对照与对照组 A（普通 RAG）评估
uv run python scripts/eval.py --config configs/eval.yaml --group a

# PR2：5 例可重复工具故障注入与边界恢复专项验证
uv run python scripts/eval.py --config configs/eval.yaml --group fault

# PR2：30 题开发集对照组 B（纯本地 Agent）评估并自动生成 A/B 对比 JSON
uv run python scripts/eval.py --config configs/eval.yaml --group b

# 仅基于已保存日志重算 A/B 严格约束对比表
uv run python scripts/eval.py --config configs/eval.yaml --group compare-only
```

## 4. 常见问题排查

1. **本机开启 HTTP 代理导致连接 `127.0.0.1:11435` 报 `400 Bad Request`**：`OllamaAdapter` 已对回环地址自动禁用环境变量代理（`trust_env=False`）。
2. **`hf-mirror.com` 下载 `bge-small-zh-v1.5` 卡住**：设置 `HF_HUB_DISABLE_XET=1`。
3. **扫描件或乱码 PDF 导入报错**：`ScannedPDFError` / `GarbledPDFEncodingError` 为预期保护行为，第一版不包含 OCR。
4. **导出文件包含 `..` 或绝对路径被拒**：`export_markdown` 仅允许写入 `runs/exports/`，`PathTraversalError` 为预期安全拦截。

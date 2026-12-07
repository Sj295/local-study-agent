# 复现指南与资源开销说明（PR1 / v0.1）

本文档提供在干净环境中复现 LocalStudyAgent v0.1 全部离线流程（环境检查、资料库构建、单元测试、20 题本地模型探测、开发集检索对照与对照组 A 评估）的精确步骤。

## 1. 硬件与软件基线

- **实测硬件**：Apple MacBook Pro（M1 Pro 8 核 CPU，16 GiB 统一内存），macOS 26.2（arm64）。
- **Python 与依赖管理**：Python 3.12（实测 `3.12.14`）、`uv`（实测 `0.12.18`），全部依赖版本锁定在根目录 `uv.lock`。
- **本地推理运行时**：Ollama `0.40.16`（Metal GPU 加速），本地监听 `http://127.0.0.1:11435`，默认关闭云端（`OLLAMA_NO_CLOUD=1`）。
- **本地嵌入模型**：`BAAI/bge-small-zh-v1.5`（512 维，最大上下文 512 tokens，批量嵌入后支持主动卸载）。

## 2. 固定模型版本与 Digest

本项目**不依赖浮动 `latest` 标签**，所有实验与配置绑定具体 digest：

| 角色 | Ollama 标签 | 量化规格 | 固定 Digest | 模型驻留内存（Ollama `/api/ps`） |
| --- | --- | --- | --- | ---: |
| 主模型 | `qwen3:8b` | Q4_K_M | `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` | 约 4.73 GiB |
| 快速基线 | `qwen3:4b` | Q4_K_M | `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7` | 约 2.96 GiB |

推理统一参数：`num_ctx=4096`、`temperature=0.0`、`seed=42`、`think=false`，单模型串行执行，禁止同时常驻多个 LLM。

## 3. 全新环境安装与运行步骤

### 步骤 1：同步锁定依赖

```bash
uv sync --frozen
```

### 步骤 2：准备本地模型与嵌入模型

1. 启动本地 Ollama 服务（若使用系统全局 Ollama，可通过 `.env` 设置 `OLLAMA_HOST=http://127.0.0.1:11434`）：
   ```bash
   ./scripts/start_local_model.sh
   ```
   若本地尚未拉取权重，请执行 `ollama pull qwen3:8b` 与 `ollama pull qwen3:4b` 并核对 digest。
2. 首次运行嵌入模型将自动下载 `BAAI/bge-small-zh-v1.5`（约 95.8 MB）；在国内网络或代理环境下建议设置：
   ```bash
   export HF_ENDPOINT=https://hf-mirror.com
   export HF_HUB_DISABLE_XET=1
   ```

### 步骤 3：核心命令契约

```bash
# 1. 环境与模型 digest 诊断
uv run python scripts/doctor.py

# 2. 导入公开多格式样例资料（6 份：PDF / MD / TXT）
uv run python scripts/ingest.py --input data/sample

# 3. 命令行单次带来源问答（无需任何 API 密钥）
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"

# 4. 启动本地三页面界面
uv run streamlit run app.py

# 5. 运行离线单元测试
uv run pytest

# 6. 复现 20 题本地模型探测（8B 与 4B）
uv run python scripts/probe_20.py --model qwen3:8b
uv run python scripts/probe_20.py --model qwen3:4b

# 7. 复现 30 题开发集检索对照与对照组 A 评估
uv run python scripts/eval.py --config configs/eval.yaml
```

## 4. 常见问题排查

1. **本机开启 HTTP 代理导致连接 `127.0.0.1:11435` 报 `400 Bad Request`**：`OllamaAdapter` 已对回环地址自动禁用环境变量代理（`trust_env=False`）；使用外部 `curl` 调试时请加 `--noproxy '*'`。
2. **`hf-mirror.com` 下载 `bge-small-zh-v1.5` 卡在 `reconstructing file`**：这是因为新版 `huggingface-hub` 默认启用了 `hf-xet`，设置 `HF_HUB_DISABLE_XET=1` 即可恢复高速下载。
3. **导入扫描件 PDF 或无 `/ToUnicode` 映射的旧版 LaTeX PDF 报错**：这是预期保护行为（`ScannedPDFError` / `GarbledPDFEncodingError`），PR1 暂不包含 OCR，请转换为文本型 PDF 或 Markdown/TXT 后导入。

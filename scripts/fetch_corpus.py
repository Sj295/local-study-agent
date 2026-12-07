"""Download and verify open-licensed Chinese LLM course materials.

All upstream files are pinned to specific Git commits and distributed under
open Creative Commons licenses (CC BY-NC-SA 4.0 / CC BY-NC-ND 4.0) for
non-commercial academic and educational use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import urllib.parse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from pypdf import PdfReader, PdfWriter


@dataclass(frozen=True)
class SourceDoc:
    doc_key: str
    filename: str
    title: str
    topic: str
    format: str
    source_repo: str
    commit_sha: str
    remote_path: str
    license: str
    license_url: str
    attribution: str
    in_sample: bool = False


UPSTREAM_DOCS: list[SourceDoc] = [
    # --- datawhalechina/happy-llm (CC BY-NC-SA 4.0) ---
    SourceDoc(
        doc_key="happy_ch01_nlp_basics",
        filename="happy_ch01_nlp_basics.md",
        title="Happy-LLM 第一章 NLP基础概念",
        topic="NLP与语言模型基础",
        format="md",
        source_repo="datawhalechina/happy-llm",
        commit_sha="1e0b3a1e6f8936b8ba4bbd0673e8e2227d196c96",
        remote_path="docs/chapter1/第一章 NLP基础概念.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Happy-LLM 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="happy_ch02_transformer",
        filename="happy_ch02_transformer.md",
        title="Happy-LLM 第二章 Transformer架构",
        topic="Transformer与注意力机制",
        format="md",
        source_repo="datawhalechina/happy-llm",
        commit_sha="1e0b3a1e6f8936b8ba4bbd0673e8e2227d196c96",
        remote_path="docs/chapter2/第二章 Transformer架构.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Happy-LLM 开源教程贡献者",
        in_sample=True,
    ),
    SourceDoc(
        doc_key="happy_ch03_plm",
        filename="happy_ch03_plm.md",
        title="Happy-LLM 第三章 预训练语言模型",
        topic="预训练与微调",
        format="md",
        source_repo="datawhalechina/happy-llm",
        commit_sha="1e0b3a1e6f8936b8ba4bbd0673e8e2227d196c96",
        remote_path="docs/chapter3/第三章 预训练语言模型.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Happy-LLM 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="happy_ch04_llm",
        filename="happy_ch04_llm.md",
        title="Happy-LLM 第四章 大语言模型",
        topic="Transformer与注意力机制",
        format="md",
        source_repo="datawhalechina/happy-llm",
        commit_sha="1e0b3a1e6f8936b8ba4bbd0673e8e2227d196c96",
        remote_path="docs/chapter4/第四章 大语言模型.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Happy-LLM 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="happy_ch06_training_practice",
        filename="happy_ch06_training_practice.md",
        title="Happy-LLM 第六章 大模型训练流程实践",
        topic="预训练与微调",
        format="md",
        source_repo="datawhalechina/happy-llm",
        commit_sha="1e0b3a1e6f8936b8ba4bbd0673e8e2227d196c96",
        remote_path="docs/chapter6/第六章 大模型训练流程实践.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Happy-LLM 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="happy_ch07_llm_applications",
        filename="happy_ch07_llm_applications.md",
        title="Happy-LLM 第七章 大模型应用（RAG与Agent）",
        topic="RAG与Agent应用",
        format="md",
        source_repo="datawhalechina/happy-llm",
        commit_sha="1e0b3a1e6f8936b8ba4bbd0673e8e2227d196c96",
        remote_path="docs/chapter7/第七章 大模型应用.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Happy-LLM 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="happy_ch08_llm_rl",
        filename="happy_ch08_llm_rl.md",
        title="Happy-LLM 第八章 大模型强化学习",
        topic="预训练与微调",
        format="md",
        source_repo="datawhalechina/happy-llm",
        commit_sha="1e0b3a1e6f8936b8ba4bbd0673e8e2227d196c96",
        remote_path="docs/chapter8/第八章 大模型强化学习.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Happy-LLM 开源教程贡献者",
    ),
    # --- datawhalechina/all-in-rag (CC BY-NC-SA 4.0) ---
    SourceDoc(
        doc_key="rag_ch01_intro",
        filename="rag_ch01_intro.md",
        title="All-in-RAG 第一章 RAG简介",
        topic="RAG检索增强生成",
        format="md",
        source_repo="datawhalechina/all-in-rag",
        commit_sha="df20779771cedf72f74f2c2d83a8a706fe23a605",
        remote_path="docs/chapter1/01_RAG_intro.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale All-in-RAG 开源教程贡献者",
        in_sample=True,
    ),
    SourceDoc(
        doc_key="rag_ch02_data_load",
        filename="rag_ch02_data_load.md",
        title="All-in-RAG 第二章 数据加载",
        topic="RAG检索增强生成",
        format="md",
        source_repo="datawhalechina/all-in-rag",
        commit_sha="df20779771cedf72f74f2c2d83a8a706fe23a605",
        remote_path="docs/chapter2/04_data_load.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale All-in-RAG 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="rag_ch02_text_chunking",
        filename="rag_ch02_text_chunking.md",
        title="All-in-RAG 第二章 文本分块",
        topic="RAG检索增强生成",
        format="md",
        source_repo="datawhalechina/all-in-rag",
        commit_sha="df20779771cedf72f74f2c2d83a8a706fe23a605",
        remote_path="docs/chapter2/05_text_chunking.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale All-in-RAG 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="rag_ch03_vector_embedding",
        filename="rag_ch03_vector_embedding.md",
        title="All-in-RAG 第三章 向量嵌入",
        topic="RAG检索增强生成",
        format="md",
        source_repo="datawhalechina/all-in-rag",
        commit_sha="df20779771cedf72f74f2c2d83a8a706fe23a605",
        remote_path="docs/chapter3/06_vector_embedding.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale All-in-RAG 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="rag_ch03_vector_db",
        filename="rag_ch03_vector_db.md",
        title="All-in-RAG 第三章 向量数据库",
        topic="RAG检索增强生成",
        format="md",
        source_repo="datawhalechina/all-in-rag",
        commit_sha="df20779771cedf72f74f2c2d83a8a706fe23a605",
        remote_path="docs/chapter3/08_vector_db.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale All-in-RAG 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="rag_ch03_index_optimization",
        filename="rag_ch03_index_optimization.md",
        title="All-in-RAG 第三章 索引优化",
        topic="RAG检索增强生成",
        format="md",
        source_repo="datawhalechina/all-in-rag",
        commit_sha="df20779771cedf72f74f2c2d83a8a706fe23a605",
        remote_path="docs/chapter3/10_index_optimization.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale All-in-RAG 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="rag_ch04_hybrid_search",
        filename="rag_ch04_hybrid_search.md",
        title="All-in-RAG 第四章 混合检索",
        topic="RAG检索增强生成",
        format="md",
        source_repo="datawhalechina/all-in-rag",
        commit_sha="df20779771cedf72f74f2c2d83a8a706fe23a605",
        remote_path="docs/chapter4/11_hybrid_search.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale All-in-RAG 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="rag_ch04_query_rewriting",
        filename="rag_ch04_query_rewriting.md",
        title="All-in-RAG 第四章 查询重构与分发",
        topic="RAG检索增强生成",
        format="md",
        source_repo="datawhalechina/all-in-rag",
        commit_sha="df20779771cedf72f74f2c2d83a8a706fe23a605",
        remote_path="docs/chapter4/14_query_rewriting.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale All-in-RAG 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="rag_ch04_advanced_retrieval",
        filename="rag_ch04_advanced_retrieval.md",
        title="All-in-RAG 第四章 检索进阶技术",
        topic="RAG检索增强生成",
        format="md",
        source_repo="datawhalechina/all-in-rag",
        commit_sha="df20779771cedf72f74f2c2d83a8a706fe23a605",
        remote_path="docs/chapter4/15_advanced_retrieval_techniques.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale All-in-RAG 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="rag_ch06_evaluation",
        filename="rag_ch06_evaluation.md",
        title="All-in-RAG 第六章 RAG系统评估",
        topic="评估与基准",
        format="md",
        source_repo="datawhalechina/all-in-rag",
        commit_sha="df20779771cedf72f74f2c2d83a8a706fe23a605",
        remote_path="docs/chapter6/18_system_evaluation.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale All-in-RAG 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="rag_ch07_agentic_rag",
        filename="rag_ch07_agentic_rag.md",
        title="All-in-RAG 第七章 Agentic RAG",
        topic="RAG检索增强生成",
        format="md",
        source_repo="datawhalechina/all-in-rag",
        commit_sha="df20779771cedf72f74f2c2d83a8a706fe23a605",
        remote_path="docs/chapter7/21_agentic_rag.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale All-in-RAG 开源教程贡献者",
    ),
    # --- datawhalechina/hello-agents (CC BY-NC-SA 4.0) ---
    SourceDoc(
        doc_key="hello_ch01_intro_agents",
        filename="hello_ch01_intro_agents.md",
        title="Hello-Agents 第一章 初识智能体",
        topic="AI智能体",
        format="md",
        source_repo="datawhalechina/hello-agents",
        commit_sha="c52b39dc875ca67b973dfbb3ffa8b9b675654e77",
        remote_path="docs/chapter1/第一章 初识智能体.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Hello-Agents 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="hello_ch03_llm_basics",
        filename="hello_ch03_llm_basics.md",
        title="Hello-Agents 第三章 大语言模型基础",
        topic="Transformer与注意力机制",
        format="md",
        source_repo="datawhalechina/hello-agents",
        commit_sha="c52b39dc875ca67b973dfbb3ffa8b9b675654e77",
        remote_path="docs/chapter3/第三章 大语言模型基础.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Hello-Agents 开源教程贡献者",
        in_sample=True,
    ),
    SourceDoc(
        doc_key="hello_ch04_agent_paradigms",
        filename="hello_ch04_agent_paradigms.md",
        title="Hello-Agents 第四章 智能体经典范式构建",
        topic="AI智能体",
        format="md",
        source_repo="datawhalechina/hello-agents",
        commit_sha="c52b39dc875ca67b973dfbb3ffa8b9b675654e77",
        remote_path="docs/chapter4/第四章 智能体经典范式构建.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Hello-Agents 开源教程贡献者",
        in_sample=True,
    ),
    SourceDoc(
        doc_key="hello_ch08_memory_retrieval",
        filename="hello_ch08_memory_retrieval.md",
        title="Hello-Agents 第八章 记忆与检索",
        topic="AI智能体",
        format="md",
        source_repo="datawhalechina/hello-agents",
        commit_sha="c52b39dc875ca67b973dfbb3ffa8b9b675654e77",
        remote_path="docs/chapter8/第八章 记忆与检索.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Hello-Agents 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="hello_ch09_context_engineering",
        filename="hello_ch09_context_engineering.md",
        title="Hello-Agents 第九章 上下文工程",
        topic="AI智能体",
        format="md",
        source_repo="datawhalechina/hello-agents",
        commit_sha="c52b39dc875ca67b973dfbb3ffa8b9b675654e77",
        remote_path="docs/chapter9/第九章 上下文工程.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Hello-Agents 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="hello_ch10_protocols",
        filename="hello_ch10_protocols.md",
        title="Hello-Agents 第十章 智能体通信协议",
        topic="AI智能体",
        format="md",
        source_repo="datawhalechina/hello-agents",
        commit_sha="c52b39dc875ca67b973dfbb3ffa8b9b675654e77",
        remote_path="docs/chapter10/第十章 智能体通信协议.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Hello-Agents 开源教程贡献者",
    ),
    SourceDoc(
        doc_key="hello_ch12_agent_evaluation",
        filename="hello_ch12_agent_evaluation.md",
        title="Hello-Agents 第十二章 智能体性能评估",
        topic="评估与基准",
        format="md",
        source_repo="datawhalechina/hello-agents",
        commit_sha="c52b39dc875ca67b973dfbb3ffa8b9b675654e77",
        remote_path="docs/chapter12/第十二章 智能体性能评估.md",
        license="CC-BY-NC-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        attribution="Datawhale Hello-Agents 开源教程贡献者",
    ),
]


@dataclass(frozen=True)
class PDFChapterSlice:
    doc_key: str
    filename: str
    title: str
    topic: str
    start_page: int  # 1-indexed inclusive
    end_page: int  # 1-indexed inclusive
    in_sample: bool = False


LLM_FUNDAMENTALS_REPO = "ZiwayZhao/LLM-Fundamentals-zh"
LLM_FUNDAMENTALS_COMMIT = "77b65c7a9d24bec6e10b4ff4170665243608976a"
LLM_FUNDAMENTALS_PATH = "textbook.pdf"
LLM_FUNDAMENTALS_LICENSE = "CC-BY-NC-SA-4.0"
LLM_FUNDAMENTALS_LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
LLM_FUNDAMENTALS_ATTRIBUTION = "ZiwayZhao《大语言模型基础（LLM Fundamentals）》（参考 Stanford CS336 与 Alisa's Book of LLMs），按 CC BY-NC-SA 4.0 分章节选"

PDF_CHAPTER_SLICES: list[PDFChapterSlice] = [
    PDFChapterSlice(
        doc_key="llm_fund_ch04_transformer",
        filename="llm_fund_ch04_transformer.pdf",
        title="《大语言模型基础》第4章 现代 Transformer 架构（PDF）",
        topic="Transformer与注意力机制",
        start_page=65,
        end_page=86,
        in_sample=True,
    ),
    PDFChapterSlice(
        doc_key="llm_fund_ch06_inference",
        filename="llm_fund_ch06_inference.pdf",
        title="《大语言模型基础》第6章 推理优化（KV Cache与投机解码，PDF）",
        topic="推理与部署优化",
        start_page=100,
        end_page=119,
    ),
    PDFChapterSlice(
        doc_key="llm_fund_ch11_alignment",
        filename="llm_fund_ch11_alignment.pdf",
        title="《大语言模型基础》第11章 后训练对齐（RLHF与DPO，PDF）",
        topic="预训练与微调",
        start_page=184,
        end_page=204,
    ),
    PDFChapterSlice(
        doc_key="llm_fund_ch13_evaluation",
        filename="llm_fund_ch13_evaluation.pdf",
        title="《大语言模型基础》第13章 大模型评估（困惑度、基准与污染，PDF）",
        topic="评估与基准",
        start_page=222,
        end_page=237,
    ),
]


def build_raw_url(doc: SourceDoc) -> str:
    encoded_path = urllib.parse.quote(doc.remote_path, safe="/")
    return f"https://raw.githubusercontent.com/{doc.source_repo}/{doc.commit_sha}/{encoded_path}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    cmd = [
        "curl",
        "-fLsS",
        "--retry",
        "3",
        "--connect-timeout",
        "20",
        "--max-time",
        "300",
        url,
        "-o",
        str(tmp),
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(dest)


def write_local_txt_guide(corpus_dir: Path, sample_dir: Path) -> dict:
    filename = "course_study_guide_llm_core.txt"
    content = """《大模型原理与技术》核心概念学习导引（纯文本课程笔记）
许可协议：CC-BY-4.0（项目自编课程学习导引）

一、注意力机制与 Transformer 核心要点
1. 自注意力（Self-Attention）通过查询向量 Q、键向量 K 与值向量 V 的点积计算序列内任意两位置的相关权重，并除以根号 d_k 进行缩放以缓解 softmax 梯度消失问题。
2. 多头注意力（Multi-Head Attention）将输入映射到多个子空间并行计算注意力，最后拼接并做线性投影，从而在不同表示子空间捕获句法、语义和长距离依赖特征。
3. 位置编码（Positional Encoding）为无循环结构的 Transformer 注入序列顺序信息；现代大语言模型常采用旋转位置编码（RoPE）以提升外推与长上下文建模能力。

二、检索增强生成（RAG）工程要点
1. RAG 的基本流程为：文档加载与清洗 -> 文本分块 -> 向量化与索引构建 -> 查询检索 -> 证据注入提示词并生成带引用回答。
2. 文本分块需要在上下文完整度与检索粒度之间权衡：分块过大易引入噪声且超出嵌入模型窗口，分块过小会割裂语义；通常采用结构边界优先配合适度重叠窗口。
3. RAG 评估应同时关注检索阶段（如 Recall@k、MRR）与生成阶段（如忠实度、答案相关性、引用有效率与人工支持率），避免“引用编号存在但原文不支持结论”的假合规现象。

三、参数高效微调（PEFT）与 RAG 的分工
1. RAG 适合动态更新外部事实知识与提供可追溯原文引用，无需修改模型权重；但在多跳推理或特定输出风格控制上仍受限于基座模型能力。
2. 参数高效微调（如 LoRA、Adapter、Prefix-Tuning）通过冻结主干参数并训练少量附加或低秩参数，高效调整模型行为与领域风格，但不适合高频变动的实时事实存储。
3. 在课程资料助手场景中，优先使用 RAG 保障证据可溯源，并结合结构化输出约束与工具调用状态机提升小模型执行稳定性。

四、大语言模型智能体（Agent）核心范式
1. 经典智能体范式包括 ReAct（推理与行动交替）、Plan-and-Solve（先规划后分步执行）以及 Reflection（执行后自省并修正）。
2. 智能体系统需要明确的工具白名单、参数校验、有界重试机制与记忆/上下文管理策略，防止小模型陷入无限循环或幻觉式调用。
"""
    corpus_path = corpus_dir / filename
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_path.write_text(content, encoding="utf-8")

    sample_path = sample_dir / filename
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(corpus_path, sample_path)

    return {
        "doc_key": "course_study_guide_llm_core",
        "filename": filename,
        "title": "课程自编导引：注意力机制、RAG、PEFT与Agent要点（TXT）",
        "topic": "综合导引",
        "format": "txt",
        "source_repo": "Sj295/local-study-agent",
        "commit_sha": "local",
        "remote_path": f"data/sample/{filename}",
        "source_url": f"data/sample/{filename}",
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "LocalStudyAgent 项目自编学习导引",
        "in_sample": True,
        "local_path": f"data/corpus/{filename}",
        "sample_path": f"data/sample/{filename}",
        "size_bytes": corpus_path.stat().st_size,
        "sha256": sha256_file(corpus_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download open-licensed Chinese LLM course corpus.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    parser.add_argument("--sample-only", action="store_true", help="Only fetch sample documents.")
    args = parser.parse_args()

    corpus_dir = args.root / "data" / "corpus"
    sample_dir = args.root / "data" / "sample"
    manifests_dir = args.root / "data" / "manifests"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    corpus_entries: list[dict] = []
    sample_entries: list[dict] = []

    docs = [d for d in UPSTREAM_DOCS if d.in_sample] if args.sample_only else UPSTREAM_DOCS
    for idx, doc in enumerate(docs, start=1):
        url = build_raw_url(doc)
        dest = corpus_dir / doc.filename
        if args.force or not dest.exists() or dest.stat().st_size == 0:
            print(f"[{idx}/{len(docs)}] Downloading {doc.filename} from {doc.source_repo}...", flush=True)
            download_file(url, dest)
        else:
            print(f"[{idx}/{len(docs)}] Cached {doc.filename}", flush=True)

        entry = {
            **asdict(doc),
            "source_url": url,
            "local_path": f"data/corpus/{doc.filename}",
            "sample_path": f"data/sample/{doc.filename}" if doc.in_sample else None,
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }
        corpus_entries.append(entry)
        if doc.in_sample:
            sample_dest = sample_dir / doc.filename
            shutil.copy2(dest, sample_dest)
            sample_entries.append(entry)

    # Extract clean XeLaTeX Unicode PDF chapters from ZiwayZhao/LLM-Fundamentals-zh (CC BY-NC-SA 4.0)
    full_pdf_url = (
        f"https://raw.githubusercontent.com/{LLM_FUNDAMENTALS_REPO}/"
        f"{LLM_FUNDAMENTALS_COMMIT}/{LLM_FUNDAMENTALS_PATH}"
    )
    cached_textbook = Path("/tmp/ziway_textbook.pdf")
    slices = [s for s in PDF_CHAPTER_SLICES if s.in_sample] if args.sample_only else PDF_CHAPTER_SLICES
    need_pdf_split = args.force or any(not (corpus_dir / s.filename).exists() for s in slices)
    if need_pdf_split:
        if not cached_textbook.exists() or cached_textbook.stat().st_size == 0:
            print(f"[PDF] Downloading {LLM_FUNDAMENTALS_REPO}/{LLM_FUNDAMENTALS_PATH}...", flush=True)
            download_file(full_pdf_url, cached_textbook)
        reader = PdfReader(str(cached_textbook))
        for s in slices:
            dest = corpus_dir / s.filename
            writer = PdfWriter()
            for page_idx in range(s.start_page - 1, s.end_page):
                writer.add_page(reader.pages[page_idx])
            writer.add_metadata({"/Title": s.title, "/Subject": f"{LLM_FUNDAMENTALS_LICENSE} excerpt"})
            with dest.open("wb") as out_f:
                writer.write(out_f)
            print(f"[PDF] Extracted {s.filename} (pages {s.start_page}-{s.end_page})", flush=True)

    for s in slices:
        dest = corpus_dir / s.filename
        entry = {
            "doc_key": s.doc_key,
            "filename": s.filename,
            "title": s.title,
            "topic": s.topic,
            "format": "pdf",
            "source_repo": LLM_FUNDAMENTALS_REPO,
            "commit_sha": LLM_FUNDAMENTALS_COMMIT,
            "remote_path": f"{LLM_FUNDAMENTALS_PATH}#pages={s.start_page}-{s.end_page}",
            "source_url": full_pdf_url,
            "license": LLM_FUNDAMENTALS_LICENSE,
            "license_url": LLM_FUNDAMENTALS_LICENSE_URL,
            "attribution": LLM_FUNDAMENTALS_ATTRIBUTION,
            "in_sample": s.in_sample,
            "local_path": f"data/corpus/{s.filename}",
            "sample_path": f"data/sample/{s.filename}" if s.in_sample else None,
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }
        corpus_entries.append(entry)
        if s.in_sample:
            shutil.copy2(dest, sample_dir / s.filename)
            sample_entries.append(entry)

    txt_entry = write_local_txt_guide(corpus_dir, sample_dir)
    corpus_entries.append(txt_entry)
    sample_entries.append(txt_entry)

    now = datetime.now(timezone.utc).isoformat()
    corpus_manifest = {
        "schema_version": "1.0",
        "generated_at": now,
        "description": "Open-licensed Chinese LLM course corpus (Datawhale Happy-LLM, All-in-RAG, Hello-Agents, ZiwayZhao LLM-Fundamentals-zh PDF chapters, and project CC-BY-4.0 TXT guide).",
        "total_documents": len(corpus_entries),
        "total_bytes": sum(item["size_bytes"] for item in corpus_entries),
        "documents": corpus_entries,
    }
    sample_manifest = {
        "schema_version": "1.0",
        "generated_at": now,
        "description": "Multi-format open-licensed sample corpus (PDF + Markdown + TXT) for quickstart and offline verification.",
        "total_documents": len(sample_entries),
        "total_bytes": sum(item["size_bytes"] for item in sample_entries),
        "documents": sample_entries,
    }

    (manifests_dir / "corpus_manifest.json").write_text(
        json.dumps(corpus_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (manifests_dir / "sample_manifest.json").write_text(
        json.dumps(sample_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Done: {len(corpus_entries)} corpus docs ({corpus_manifest['total_bytes']/1024/1024:.2f} MB), "
        f"{len(sample_entries)} sample docs ({sample_manifest['total_bytes']/1024/1024:.2f} MB)."
    )


if __name__ == "__main__":
    main()

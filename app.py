"""Streamlit UI for LocalStudyAgent (PR1 / v0.1: Library, Group A Plain RAG Workbench, Run Logs)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st

from local_study_agent.agent.rag import PlainRAGPipeline
from local_study_agent.config import AppConfig, load_config
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.embedder import create_embedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.storage.sqlite_store import SQLiteStore

PROJECT_ROOT = Path(__file__).resolve().parent


@st.cache_resource(show_spinner="正在加载本地嵌入模型...")
def get_cached_embedder(backend: str, model_name: str, device: str, max_tokens: int, query_instruction: str):
    from local_study_agent.config import EmbeddingConfig

    ecfg = EmbeddingConfig(
        backend=backend,
        model_name=model_name,
        device=device,
        max_tokens=max_tokens,
        query_instruction=query_instruction,
        unload_after_embed=False,
    )
    return create_embedder(ecfg)


def build_services(cfg: AppConfig):
    store = SQLiteStore(cfg.resolve_path(cfg.paths.db_path))
    embedder = get_cached_embedder(
        cfg.embedding.backend,
        cfg.embedding.model_name,
        cfg.embedding.device,
        cfg.embedding.max_tokens,
        cfg.embedding.query_instruction,
    )
    index = VectorIndex(cfg.resolve_path(cfg.paths.index_dir), model_id=embedder.model_id)
    retriever = Retriever(cfg, store, index, embedder)
    model = OllamaAdapter(cfg.local_model)
    rag = PlainRAGPipeline(cfg, store, retriever, model)
    return store, embedder, index, retriever, model, rag


def render_library_page(cfg: AppConfig, store: SQLiteStore, index: VectorIndex, embedder) -> None:
    st.header("资料库（PDF / Markdown / TXT）")
    st.caption("支持文本型 PDF、Markdown、TXT 导入，自动按 SHA-256 去重并保留页码或章节段落位置；扫描件 PDF 将明确拒绝，不静默失败。")

    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded_files = st.file_uploader(
            "上传本地课程讲义",
            type=["pdf", "md", "markdown", "txt"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("导入所选文件", type="primary"):
            pipeline = IngestionPipeline(cfg, store, index, embedder)
            with tempfile.TemporaryDirectory(prefix="lsa_upload_") as tmp_dir:
                for uf in uploaded_files:
                    tmp_path = Path(tmp_dir) / uf.name
                    tmp_path.write_bytes(uf.getvalue())
                    res = pipeline.ingest_file(tmp_path)
                    if res.status == "imported":
                        st.success(f"已导入：{res.title}（{res.chunk_count} 个分块，ID={res.doc_id}）")
                    elif res.status == "skipped_duplicate":
                        st.info(f"重复文件已跳过：{uf.name}（已存在 ID={res.doc_id}）")
                    else:
                        st.error(f"导入失败（{uf.name}）：{res.error}")
            st.rerun()

    with col2:
        st.subheader("快捷操作")
        if st.button("导入公开样例资料（data/sample）"):
            sample_dir = cfg.resolve_path(cfg.paths.sample_dir)
            pipeline = IngestionPipeline(cfg, store, index, embedder)
            results = pipeline.ingest_path(sample_dir)
            imp = sum(1 for r in results if r.status == "imported")
            dup = sum(1 for r in results if r.status == "skipped_duplicate")
            err = [r for r in results if r.status == "error"]
            st.success(f"样例导入完成：新增 {imp} 份，跳过重复 {dup} 份，失败 {len(err)} 份。")
            for e in err:
                st.error(f"{Path(e.path).name}: {e.error}")
            st.rerun()

    docs = store.list_documents()
    st.subheader(f"已入库资料（共 {len(docs)} 份文档 / {store.count_chunks()} 个分块 / {len(index)} 条索引向量）")
    if not docs:
        st.info("当前资料库为空。请点击右侧“导入公开样例资料”或上传 PDF/MD/TXT 讲义。")
        return

    rows = [
        {
            "文档 ID": d.doc_id,
            "标题": d.title,
            "格式": d.file_format.upper(),
            "分块数": d.chunk_count,
            "字符数": d.char_count,
            "来源": d.source,
            "许可": d.license,
            "SHA-256 前缀": d.file_hash[:12],
        }
        for d in docs
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)

    selected_doc = st.selectbox(
        "抽查文档分块与位置定位",
        options=[d.doc_id for d in docs],
        format_func=lambda did: next((f"{d.title} ({d.doc_id})" for d in docs if d.doc_id == did), did),
    )
    if selected_doc:
        chunks = store.list_chunks(doc_ids=[selected_doc])
        st.caption(f"显示前 10 个分块（共 {len(chunks)} 个）：")
        for c in chunks[:10]:
            with st.expander(f"{c.chunk_id} | {c.location} | {c.char_count} 字 / {c.token_count} tokens"):
                st.text(c.text)


def render_workbench_page(cfg: AppConfig, store: SQLiteStore, rag: PlainRAGPipeline) -> None:
    st.header("任务工作台（PR1：普通 RAG 对照组 A）")
    st.info(
        "当前处于 **PR1（v0.1）阶段**：仅运行单次检索 + 结构化生成的普通 RAG（对照组 A），"
        "用于验证检索、引用定位与拒答机制；多步工具调用 Agent 将在 PR2 实现。"
    )

    docs = store.list_documents()
    if not docs:
        st.warning("资料库为空，请先前往“资料库”页面导入样例或课程讲义。")
        return

    doc_options = {d.doc_id: f"{d.title} ({d.file_format.upper()})" for d in docs}
    selected_doc_ids = st.multiselect(
        "限定检索资料范围（留空则检索全部文档）",
        options=list(doc_options.keys()),
        format_func=lambda k: doc_options[k],
    )
    top_k = st.slider("检索 top-k", min_value=1, max_value=10, value=cfg.retrieval.top_k)

    presets = [
        "缩放点积注意力为什么要除以根号 d_k？多头注意力的作用是什么？",
        "比较不同讲义中 RAG 的基本流程以及文本分块需要权衡哪些因素？",
        "ReAct、Plan-and-Solve 和 Reflection 三种智能体经典范式各有什么核心特点？",
        "课程资料中是否记录了 2026 年本校期末考试的机房座位表？",
    ]
    preset_choice = st.selectbox("示例问题（可选）", options=["自定义输入"] + presets)
    default_q = "" if preset_choice == "自定义输入" else preset_choice
    query = st.text_area("输入课程资料问题", value=default_q, height=90)

    if st.button("运行本地 RAG 问答", type="primary") and query.strip():
        with st.spinner(f"正在检索并调用本地模型 {cfg.local_model.model_name} 生成带来源回答..."):
            resp = rag.answer(
                query.strip(),
                doc_ids=selected_doc_ids or None,
                top_k=top_k,
            )

        status_col, lat_col, mode_col = st.columns(3)
        status_col.metric("状态", "资料不足/拒答" if resp.insufficient_evidence else "已完成")
        lat_col.metric("总耗时", f"{resp.latency_ms:.0f} ms")
        mode_col.metric("推理方式", f"完全本地 ({resp.model_id})")

        if resp.truncated:
            st.warning("检测到模型输出达到长度上限（truncated），回答可能不完整。")
        if resp.invalid_citations:
            st.error(f"检测到无法解析的引用 ID：{resp.invalid_citations}")

        st.subheader("回答结果")
        if resp.insufficient_evidence:
            st.warning(resp.answer)
            if resp.missing_info:
                st.caption(f"缺失说明：{resp.missing_info}")
        else:
            st.markdown(resp.answer)

        st.subheader(f"引用证据（{len(resp.evidence)} 条已引用 / {len(resp.retrieved_chunks)} 条已检索）")
        if resp.evidence:
            for ev in resp.evidence:
                with st.expander(f"[{ev.chunk_id}] {ev.doc_title} · {ev.location}（相似度 {ev.score:.3f}）", expanded=True):
                    st.write(ev.quote)
        else:
            st.caption("本次回答未产生有效引用。")

        with st.expander("查看全部 Top-k 检索候选片段"):
            for rc in resp.retrieved_chunks:
                st.markdown(f"**{rc.chunk.chunk_id}** | {rc.chunk.doc_title} | {rc.chunk.location} | score=`{rc.score:.3f}`")
                st.text(rc.chunk.text[:500])


def render_logs_page(cfg: AppConfig, store: SQLiteStore) -> None:
    st.header("实验与调用记录")
    events = store.list_events(limit=100)
    col1, col2, col3 = st.columns(3)
    col1.metric("本地调用/事件记录", len(events))
    col2.metric("云端 API 调用次数", 0)
    col3.metric("累计云端费用", "¥0.00")

    if events:
        st.subheader("最近运行事件（SQLite 持久化）")
        st.dataframe(
            [
                {
                    "时间": e.timestamp[:19],
                    "阶段": e.stage,
                    "模型": e.model_id,
                    "工具": e.tool_name,
                    "耗时(ms)": round(e.latency_ms, 1),
                    "输入Token": e.prompt_tokens,
                    "输出Token": e.completion_tokens,
                    "结束原因": e.done_reason or "",
                    "错误": e.error or "",
                }
                for e in events
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("暂无运行事件。完成一次文档导入或问答后将自动记录。")

    st.subheader("已保存的 PR1 离线基线报告")
    reports_dir = PROJECT_ROOT / "reports"
    for fname in ("probe_20_qwen3_8b.json", "probe_20_qwen3_4b.json", "eval_dev_group_a.json"):
        fpath = reports_dir / fname
        if fpath.exists():
            data = json.loads(fpath.read_text(encoding="utf-8"))
            with st.expander(f"报告文件：{fname}"):
                st.json(data.get("summary") or data.get("group_a_summary") or data)


def main() -> None:
    st.set_page_config(page_title="LocalStudyAgent (PR1 / v0.1)", layout="wide")

    with st.sidebar:
        st.title("LocalStudyAgent")
        st.caption("面向课程资料的本地优先学习助手 · v0.1")

        profile = st.selectbox(
            "运行配置（支持热切换）",
            options=["configs/default.yaml", "configs/fast_4b.yaml"],
            format_func=lambda p: "默认主模型 (Qwen3-8B)" if "default" in p else "快速基线 (Qwen3-4B)",
        )
        cfg = load_config(profile, project_root=PROJECT_ROOT)

        st.markdown("**协同模式**：`完全本地（离线优先）`")
        st.caption("云端升级开关：默认关闭（PR3 启用预算约束路由）")

        page = st.radio("页面导航", ["资料库", "任务工作台", "实验与调用记录"])

        try:
            health = OllamaAdapter(cfg.local_model).health_check()
            if health["model_installed"]:
                st.success(f"Ollama 已连接 · {cfg.local_model.model_name}")
            else:
                st.warning(f"Ollama 已连接，但未找到模型 {cfg.local_model.model_name}")
        except Exception:
            st.error("本地 Ollama 未启动（请运行 ./scripts/start_local_model.sh）")

    store, embedder, index, _retriever, _model, rag = build_services(cfg)

    if page == "资料库":
        render_library_page(cfg, store, index, embedder)
    elif page == "任务工作台":
        render_workbench_page(cfg, store, rag)
    else:
        render_logs_page(cfg, store)


if __name__ == "__main__":
    main()

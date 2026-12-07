"""Streamlit UI for LocalStudyAgent (PR2 / v0.2: Library, Group B Local Agent Workbench with Cancel & Export, Logs)."""

from __future__ import annotations

import json
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import streamlit as st

from local_study_agent.agent.rag import PlainRAGPipeline
from local_study_agent.agent.state_machine import LocalStudyAgent
from local_study_agent.config import AppConfig, load_config
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.embedder import create_embedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.schemas import AgentResponse, AgentState, Step
from local_study_agent.storage.sqlite_store import SQLiteStore

PROJECT_ROOT = Path(__file__).resolve().parent

STATE_LABELS: dict[str, str] = {
    "received": "已接收任务",
    "planning": "生成计划",
    "validating_plan": "校验计划",
    "executing_tools": "执行工具",
    "checking_evidence": "检查证据",
    "generating": "生成结构化结果",
    "validating_result": "校验结果",
    "repairing": "有界修复/重试",
    "exporting": "导出 Markdown",
    "completed": "已完成",
    "insufficient_evidence": "资料不足/拒答",
    "failed": "执行失败",
    "cancelled": "已取消",
}


@dataclass
class AgentJobState:
    """Thread-safe container for background Agent execution and live cancellation."""

    query: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    current_state: AgentState = "received"
    live_steps: list[Step] = field(default_factory=list)
    done: bool = False
    response: AgentResponse | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.monotonic)
    thread: threading.Thread | None = None

    def on_progress(self, state: AgentState, steps: list[Step]) -> None:
        with self.lock:
            self.current_state = state
            self.live_steps = list(steps)

    def snapshot(self) -> tuple[AgentState, list[Step], bool, AgentResponse | None, str | None, float]:
        with self.lock:
            return (
                self.current_state,
                list(self.live_steps),
                self.done,
                self.response,
                self.error,
                time.monotonic() - self.started_at,
            )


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
    agent = LocalStudyAgent(cfg, store, retriever, model)
    return store, embedder, index, retriever, model, rag, agent


def render_library_page(cfg: AppConfig, store: SQLiteStore, index: VectorIndex, embedder) -> None:
    st.header("资料库（PDF / Markdown / TXT）")
    st.caption(
        "支持文本型 PDF、Markdown、TXT 导入，自动按 SHA-256 去重并保留页码或章节段落位置；"
        "扫描件与异常编码 PDF 将明确拒绝。所有原始资料只读访问，绝不会被修改。"
    )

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


def _render_agent_response(resp: AgentResponse) -> None:
    status_label = STATE_LABELS.get(resp.status, resp.status)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("任务状态", status_label)
    m2.metric("总耗时", f"{resp.latency_ms / 1000.0:.2f} s")
    m3.metric(
        "本地调用 / 工具执行",
        f"{resp.model_calls} 次 / {resp.tool_calls_valid}/{resp.tool_calls}",
    )
    m4.metric("云端调用 / 费用", f"{resp.cloud_calls} 次 / ¥{resp.cost_cny:.2f}")

    trace_display = " → ".join(STATE_LABELS.get(s, s) for s in resp.state_trace)
    st.caption(
        f"**任务 ID**：`{resp.task_id}` · **类型**：`{resp.task_type}` · "
        f"**重试 / 修复**：`{resp.retry_count}` / `{resp.repair_count}`"
    )
    st.caption(f"**状态机轨迹**：{trace_display}")

    if resp.truncated:
        st.warning("检测到模型输出达到长度上限（truncated）。")
    if resp.failure_reason:
        if resp.status == "cancelled":
            st.warning(f"任务已取消：{resp.failure_reason}")
        else:
            st.error(f"失败原因：{resp.failure_reason}")

    # Execution steps summary (tool name + status + concise summary; no private CoT)
    st.subheader(f"工具执行步骤（共 {len(resp.steps)} 步，上限 8 步）")
    if resp.steps:
        st.dataframe(
            [
                {
                    "步骤": s.step_index,
                    "工具": s.tool_name,
                    "状态": s.status,
                    "执行摘要": s.result_summary or "",
                    "错误": s.error or "",
                }
                for s in resp.steps
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("尚未产生工具执行步骤。")

    # Validation summary
    if resp.validation is not None:
        v = resp.validation
        if v.passed:
            st.success(
                f"程序校验通过：有效引用 {len(v.valid_citations)} 条"
                f"（覆盖 {len(v.cited_doc_ids)} 份文档），无效引用 {len(v.invalid_citations)} 条。"
            )
        else:
            st.error(f"程序校验未通过：{'; '.join(v.issues)}")

    # Main result
    st.subheader("执行结果")
    if resp.status == "insufficient_evidence":
        st.warning(resp.answer)
        if resp.missing_info:
            st.caption(f"缺失说明：{resp.missing_info}")
    elif resp.status in {"failed", "cancelled"}:
        st.warning(resp.answer)
    else:
        st.markdown(resp.answer)

    # Exported Markdown artifact + download button
    if resp.export_artifact is not None:
        exp_path = Path(resp.export_artifact.path)
        st.subheader("导出成果文件")
        col_a, col_b = st.columns([3, 1])
        col_a.info(
            f"已安全导出至专用目录：`runs/exports/{resp.export_artifact.filename}`"
            f"（{resp.export_artifact.size_bytes} 字节）"
        )
        if exp_path.exists():
            col_b.download_button(
                label="下载 Markdown 成果",
                data=exp_path.read_bytes(),
                file_name=resp.export_artifact.filename,
                mime="text/markdown",
                key=f"dl_{resp.task_id}",
            )

    # Evidence quotes
    st.subheader(f"可定位引用证据（{len(resp.evidence)} 条已引用 / {len(resp.retrieved_chunks)} 条已检索）")
    if resp.evidence:
        for ev in resp.evidence:
            with st.expander(
                f"[{ev.chunk_id}] {ev.doc_title} · {ev.location}（相似度 {ev.score:.3f}）",
                expanded=True,
            ):
                st.write(ev.quote)
    else:
        st.caption("本次任务未引用分块证据。")


def render_agent_workbench(cfg: AppConfig, store: SQLiteStore, agent: LocalStudyAgent) -> None:
    st.header("任务工作台（PR2：纯本地多步 Agent · 对照组 B）")
    st.info(
        "当前运行 **纯本地状态机 Agent（对照组 B）**：支持任务规划、受限工具调用"
        "（`search_documents` / `read_chunks` / `validate_result` / `export_markdown`）、"
        "有界修复重试、安全导出与随时取消；全程完全离线（云端调用 0 次）。"
    )

    docs = store.list_documents()
    if not docs:
        st.warning("资料库为空，请先前往“资料库”页面导入样例或课程讲义。")
        return

    doc_options = {d.doc_id: f"{d.title} ({d.file_format.upper()})" for d in docs}
    selected_doc_ids = st.multiselect(
        "限定资料范围（留空则检索全部已导入文档）",
        options=list(doc_options.keys()),
        format_func=lambda k: doc_options[k],
    )

    c1, c2 = st.columns(2)
    enable_export = c1.checkbox("完成后自动导出 Markdown 至 runs/exports/", value=True)
    inject_fault = c2.checkbox(
        "演练故障恢复（注入 search_documents 首次瞬时超时）",
        value=False,
        help="用于复现 PR2 错误恢复：首次检索触发 transient_timeout，Agent 自动重试 1 次后恢复完成。",
    )

    presets = [
        "比较已导入讲义对 Transformer 注意力机制（自注意力、掩码自注意力与多头注意力）的解释重点，标明来源。",
        "根据课程讲义整理智能体三种经典范式（ReAct、Plan-and-Solve、Reflection）的复习提纲并标注来源。",
        "根据注意力机制讲义编写 3 道概念练习题，每题给出题干、正确答案、简短解析并标注引用。",
        "依据 Transformer 与 RAG 讲义制定一份 2 天复习计划，每天包含学习主题与自测任务，并标明来源。",
        "请根据已导入课程资料查出 2026 年秋季学期本课程期末考试的教室号与座次表。",
    ]
    preset_choice = st.selectbox("示例多步任务（可选）", options=["自定义输入"] + presets)
    default_q = "" if preset_choice == "自定义输入" else preset_choice
    query = st.text_area("输入学习任务目标", value=default_q, height=96)

    job: AgentJobState | None = st.session_state.get("agent_job")
    is_running = bool(job is not None and not job.done)

    btn_col1, btn_col2 = st.columns([1, 1])
    start_clicked = btn_col1.button(
        "运行本地 Agent 任务",
        type="primary",
        disabled=is_running or not query.strip(),
    )
    cancel_clicked = btn_col2.button(
        "取消当前任务",
        type="secondary",
        disabled=not is_running,
    )

    if cancel_clicked and job is not None:
        job.cancel_event.set()
        st.warning("已发送取消信号，将在当前步骤边界立即停止所有后续模型与工具调用...")

    if start_clicked and query.strip():
        new_job = AgentJobState(query=query.strip())
        fault_spec = (
            {"tool": "search_documents", "fail_times": 1, "error_type": "transient_timeout"}
            if inject_fault
            else None
        )
        run_docs = list(selected_doc_ids) if selected_doc_ids else None

        def _worker() -> None:
            try:
                resp = agent.run(
                    new_job.query,
                    doc_ids=run_docs,
                    export=enable_export,
                    fault_injection=fault_spec,
                    persist_task=True,
                    cancel_check=new_job.cancel_event.is_set,
                    on_progress=new_job.on_progress,
                )
                with new_job.lock:
                    new_job.response = resp
                    new_job.current_state = resp.final_state
                    new_job.live_steps = list(resp.steps)
                    new_job.done = True
            except Exception as exc:
                with new_job.lock:
                    new_job.error = str(exc)
                    new_job.done = True

        worker_thread = threading.Thread(target=_worker, daemon=True)
        new_job.thread = worker_thread
        st.session_state["agent_job"] = new_job
        worker_thread.start()
        st.rerun()

    job = st.session_state.get("agent_job")
    if job is not None:
        cur_state, live_steps, done, resp, err, elapsed = job.snapshot()
        if not done:
            st.info(
                f"正在执行任务：**{STATE_LABELS.get(cur_state, cur_state)}**（已耗时 {elapsed:.1f} s）"
                + (" · 正在响应取消请求..." if job.cancel_event.is_set() else "")
            )
            if live_steps:
                st.dataframe(
                    [
                        {
                            "步骤": s.step_index,
                            "工具": s.tool_name,
                            "状态": s.status,
                            "执行摘要": s.result_summary or s.error or "执行中...",
                        }
                        for s in live_steps
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            time.sleep(0.6)
            st.rerun()
        elif err:
            st.error(f"后台任务异常：{err}")
        elif resp is not None:
            _render_agent_response(resp)


def render_rag_workbench(cfg: AppConfig, store: SQLiteStore, rag: PlainRAGPipeline) -> None:
    st.header("任务工作台（PR1 基线：普通 RAG · 对照组 A）")
    st.caption("单次检索 + 结构化生成基线，保留用于与 PR2 多步 Agent（对照组 B）对比。")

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
    query = st.text_area("输入课程资料问题", value="", height=90)

    if st.button("运行普通 RAG 问答", type="primary") and query.strip():
        with st.spinner(f"正在检索并调用本地模型 {cfg.local_model.model_name}..."):
            resp = rag.answer(query.strip(), doc_ids=selected_doc_ids or None, top_k=top_k)
        c1, c2, c3 = st.columns(3)
        c1.metric("状态", "资料不足/拒答" if resp.insufficient_evidence else "已完成")
        c2.metric("总耗时", f"{resp.latency_ms:.0f} ms")
        c3.metric("推理方式", f"完全本地 ({resp.model_id})")
        st.markdown(resp.answer)
        if resp.evidence:
            for ev in resp.evidence:
                with st.expander(f"[{ev.chunk_id}] {ev.doc_title} · {ev.location}（相似度 {ev.score:.3f}）"):
                    st.write(ev.quote)


def render_logs_page(cfg: AppConfig, store: SQLiteStore) -> None:
    st.header("实验与调用记录")
    tasks = store.list_tasks(limit=30)
    events = store.list_events(limit=150)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("已记录任务数", len(tasks))
    col2.metric("本地调用/事件记录", len(events))
    col3.metric("云端 API 调用次数", 0)
    col4.metric("累计云端费用", "¥0.00")

    if tasks:
        st.subheader("最近任务与执行轨迹（SQLite 持久化）")
        for t in tasks[:10]:
            t_steps = store.list_steps(t.task_id)
            with st.expander(
                f"[{STATE_LABELS.get(t.status, t.status)}] {t.task_id} · {t.goal[:60]}（{len(t_steps)} 步）"
            ):
                if t_steps:
                    st.dataframe(
                        [
                            {
                                "步骤": s.step_index,
                                "工具": s.tool_name,
                                "状态": s.status,
                                "摘要": s.result_summary or "",
                                "错误": s.error or "",
                            }
                            for s in t_steps
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.caption("该任务为单次 RAG 或无工具步骤。")

    export_dir = cfg.resolve_path(cfg.paths.export_dir)
    if export_dir.exists():
        md_files = sorted(export_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
        if md_files:
            st.subheader(f"已导出的 Markdown 成果（`{cfg.paths.export_dir}`，共 {len(md_files)} 份）")
            for f in md_files[:10]:
                c_name, c_dl = st.columns([4, 1])
                c_name.markdown(f"- `{f.name}`（{f.stat().st_size} 字节）")
                c_dl.download_button(
                    "下载",
                    data=f.read_bytes(),
                    file_name=f.name,
                    mime="text/markdown",
                    key=f"log_dl_{f.name}",
                )

    if events:
        st.subheader("最近运行事件（SQLite 持久化）")
        st.dataframe(
            [
                {
                    "时间": e.timestamp[:19],
                    "任务 ID": e.task_id,
                    "阶段": e.stage,
                    "模型": e.model_id,
                    "工具": e.tool_name,
                    "耗时(ms)": round(e.latency_ms, 1),
                    "输入Token": e.prompt_tokens,
                    "输出Token": e.completion_tokens,
                    "结束原因": e.done_reason or "",
                    "错误": e.error or "",
                }
                for e in events[:80]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("已保存的离线评测报告（PR1 / PR2）")
    reports_dir = PROJECT_ROOT / "reports"
    for fname in (
        "eval_dev_ab_comparison.json",
        "eval_dev_group_b.json",
        "fault_recovery_verification.json",
        "eval_dev_group_a.json",
        "probe_20_qwen3_8b.json",
    ):
        fpath = reports_dir / fname
        if fpath.exists():
            data = json.loads(fpath.read_text(encoding="utf-8"))
            with st.expander(f"报告文件：{fname}"):
                summary_obj = (
                    data.get("group_b_summary")
                    or data.get("group_a_summary")
                    or data.get("summary")
                    or {k: v for k, v in data.items() if k not in {"per_task_diff", "group_a_results", "group_b_results"}}
                )
                st.json(summary_obj)


def main() -> None:
    st.set_page_config(page_title="LocalStudyAgent (PR2 / v0.2)", layout="wide")

    with st.sidebar:
        st.title("LocalStudyAgent")
        st.caption("面向课程资料的本地优先学习助手 · v0.2")

        profile = st.selectbox(
            "运行配置（支持热切换）",
            options=["configs/default.yaml", "configs/fast_4b.yaml"],
            format_func=lambda p: "默认主模型 (Qwen3-8B)" if "default" in p else "快速基线 (Qwen3-4B)",
        )
        cfg = load_config(profile, project_root=PROJECT_ROOT)

        engine_mode = st.radio(
            "执行引擎",
            options=["agent_b", "rag_a"],
            format_func=lambda m: "纯本地 Agent（对照组 B · PR2）" if m == "agent_b" else "普通 RAG（对照组 A · PR1）",
        )

        st.markdown("**协同模式**：`完全本地（离线优先）`")
        st.caption(
            f"安全限制：最多 {cfg.agent.max_steps} 步 · 单步最多修复 {cfg.agent.max_retries_per_step} 次 · "
            f"模型调用上限 {cfg.agent.max_model_calls} 次"
        )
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

    store, embedder, index, _retriever, _model, rag, agent = build_services(cfg)

    if page == "资料库":
        render_library_page(cfg, store, index, embedder)
    elif page == "任务工作台":
        if engine_mode == "agent_b":
            render_agent_workbench(cfg, store, agent)
        else:
            render_rag_workbench(cfg, store, rag)
    else:
        render_logs_page(cfg, store)


if __name__ == "__main__":
    main()

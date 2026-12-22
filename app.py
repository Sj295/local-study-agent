"""Streamlit UI for LocalStudyAgent (PR6 / v1.0: Library, Local/Hybrid/Cloud Workbench with check_support & Router v1/v2, Logs)."""

from __future__ import annotations

import json
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import streamlit as st

from local_study_agent.agent.budget import ExperimentBudgetLedger
from local_study_agent.agent.rag import PlainRAGPipeline
from local_study_agent.agent.state_machine import LocalStudyAgent
from local_study_agent.config import AppConfig, load_config, resolve_cloud_api_key
from local_study_agent.freeze import verify_frozen_manifest
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.models.cloud import CloudOpenAIAdapter
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.embedder import create_embedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.schemas import (
    AgentExecutionMode,
    AgentResponse,
    AgentState,
    Step,
    TaskBudget,
)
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
    "checking_support": "引用支持性校验 (check_support)",
    "repairing": "本地有界修复/重试",
    "escalating": "路由云端升级 (v1/v2)",
    "exporting": "导出 Markdown",
    "completed": "已完成",
    "insufficient_evidence": "资料不足/拒答",
    "failed": "执行失败",
    "cancelled": "已取消",
}

COMPLETION_SOURCE_LABELS: dict[str, str] = {
    "local_only": "本地独立完成（0 云端调用）",
    "cloud_escalated": "云端升级完成",
    "cloud_only": "纯云端参照完成",
    "none": "未完成",
}


@dataclass
class AgentJobState:
    """Thread-safe container for background Agent execution and live cancellation."""

    query: str
    execution_mode: AgentExecutionMode = "local"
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


@st.cache_resource
def get_session_experiment_ledger(max_experiment_budget_cny: float) -> ExperimentBudgetLedger:
    return ExperimentBudgetLedger(max_cost_cny=max_experiment_budget_cny)


def build_services(
    cfg: AppConfig,
    *,
    enable_cloud_for_run: bool = False,
    router_version: str = "v1",
    enable_support_check: bool = False,
):
    run_cfg = cfg.model_copy(deep=True)
    run_cfg.cloud_model.enabled = bool(enable_cloud_for_run)
    run_cfg.cloud_model.router_version = router_version
    run_cfg.support_check.enabled = bool(enable_support_check or router_version == "v2")

    store = SQLiteStore(run_cfg.resolve_path(run_cfg.paths.db_path))
    embedder = get_cached_embedder(
        run_cfg.embedding.backend,
        run_cfg.embedding.model_name,
        run_cfg.embedding.device,
        run_cfg.embedding.max_tokens,
        run_cfg.embedding.query_instruction,
    )
    index = VectorIndex(run_cfg.resolve_path(run_cfg.paths.index_dir), model_id=embedder.model_id)
    retriever = Retriever(run_cfg, store, index, embedder)
    local_model = OllamaAdapter(run_cfg.local_model)
    cloud_model = CloudOpenAIAdapter(run_cfg.cloud_model)
    exp_ledger = get_session_experiment_ledger(run_cfg.cloud_model.max_experiment_budget_cny)
    rag = PlainRAGPipeline(run_cfg, store, retriever, local_model)
    agent = LocalStudyAgent(
        run_cfg,
        store,
        retriever,
        local_model,
        cloud_model=cloud_model,
        experiment_ledger=exp_ledger,
    )
    return store, embedder, index, retriever, local_model, cloud_model, rag, agent, exp_ledger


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
    src_label = COMPLETION_SOURCE_LABELS.get(resp.completion_source, resp.completion_source)
    cost_label = "费用未知" if resp.cost_unknown else f"¥{resp.cost_cny:.6f}"

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("任务状态", status_label)
    m2.metric("完成来源", "本地独立" if resp.completion_source == "local_only" else (
        "云端升级" if resp.completion_source == "cloud_escalated" else (
            "纯云端" if resp.completion_source == "cloud_only" else "未完成"
        )
    ))
    m3.metric("总耗时", f"{resp.latency_ms / 1000.0:.2f} s")
    m4.metric("本地 / 云端模型调用", f"{resp.local_model_calls} / {resp.cloud_calls}")
    m5.metric("云端费用", cost_label)

    trace_display = " → ".join(STATE_LABELS.get(s, s) for s in resp.state_trace)
    st.caption(
        f"**任务 ID**：`{resp.task_id}` · **模式**：`{resp.execution_mode}` · **路由**：`{resp.router_version}` · "
        f"**结果来源**：{src_label} · **工具调用**：`{resp.tool_calls_valid}/{resp.tool_calls}` · "
        f"**重试/修复**：`{resp.retry_count}/{resp.repair_count}` · **价格表日期**：`{resp.price_date}`"
    )
    st.caption(f"**状态机轨迹**：{trace_display}")

    if resp.truncated:
        st.warning("检测到模型输出达到长度上限（truncated）。")
    if resp.failure_reason:
        if resp.status == "cancelled":
            st.warning(f"任务已取消：{resp.failure_reason}")
        else:
            st.error(f"失败原因：{resp.failure_reason}")

    # PR3 Escalation & Uploaded Scope Details
    if resp.escalations or resp.cloud_calls > 0:
        st.subheader("云端协同、升级原因与实际上传范围")
        if resp.escalations:
            st.dataframe(
                [
                    {
                        "触发编号": e.trigger_code,
                        "阶段": e.stage,
                        "是否升级": "是" if e.escalated else f"否（{e.denied_reason}）",
                        "结果": "成功" if e.succeeded else (e.error or "未通过/未执行"),
                        "云端模型": e.cloud_model_id or "-",
                        "上传片段数": len(e.uploaded_chunk_ids),
                        "上传字符数": e.uploaded_chars,
                        "费用(元)": f"¥{e.cost_cny:.6f}" if not e.cost_unknown else "未知",
                        "原因说明": e.reason,
                    }
                    for e in resp.escalations
                ],
                use_container_width=True,
                hide_index=True,
            )
        if resp.cloud_uploaded_chunks:
            st.info(
                f"本次云端调用仅发送了 **{len(resp.cloud_uploaded_chunks)}** 个必要检索片段"
                f"（累计 prompt 约 {resp.cloud_uploaded_chars} 字符，未上传完整资料库）："
                + ", ".join(f"`{cid}`" for cid in resp.cloud_uploaded_chunks)
            )
        elif resp.cloud_calls > 0:
            st.info(
                f"本次云端调用仅发送了任务规划/目录元数据（约 {resp.cloud_uploaded_chars} 字符），未上传任何分块正文。"
            )
        else:
            st.caption("本次任务未向云端发送任何网络请求（0 片段上传，费用 ¥0.00）。")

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

    # PR4 Citation-Support Verification (check_support) summary
    if resp.support_check is not None:
        sc = resp.support_check
        st.subheader(
            f"引用支持性校验（check_support · 共检 {sc.checked_claims} 条 · "
            f"本地调用 {resp.support_check_calls} 次 · 耗时 {resp.support_check_latency_ms / 1000.0:.2f} s）"
        )
        if sc.passed:
            st.success(
                f"支持性校验通过：支持 {sc.supported_count} / 不确定 {sc.uncertain_count} / 不支持 {sc.unsupported_count}。"
                "（注：自动校验仅作辅助过滤，不替代人工引用支持率评估。）"
            )
        else:
            st.warning(
                f"支持性校验检出 {sc.unsupported_count} 条不支持断言（支持 {sc.supported_count} / 不确定 {sc.uncertain_count}）。"
                "（注：自动校验仅作辅助过滤，不替代人工引用支持率评估。）"
            )
        if sc.items:
            st.dataframe(
                [
                    {
                        "判定": item.verdict,
                        "引用分块": ", ".join(item.chunk_ids),
                        "断言摘要": item.claim[:120],
                        "判定理由": item.reason,
                        "原文摘录": item.evidence_quote[:80] if item.evidence_quote else "",
                        "耗时(ms)": round(item.latency_ms, 1),
                    }
                    for item in sc.items
                ],
                use_container_width=True,
                hide_index=True,
            )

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


def render_agent_workbench(
    cfg: AppConfig,
    store: SQLiteStore,
    agent: LocalStudyAgent,
    *,
    execution_mode: AgentExecutionMode,
    router_version: str,
    max_cloud_calls: int,
    max_task_budget_cny: float,
    exp_ledger: ExperimentBudgetLedger,
) -> None:
    mode_headers = {
        "local": "任务工作台（完全本地 · 对照组 B）",
        "hybrid": f"任务工作台（允许云端辅助 · 路由 {router_version} · 对照组 C）",
        "cloud": "任务工作台（纯云端参照 · 对照组 D）",
    }
    st.header(mode_headers[execution_mode])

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

    # Explicit privacy & upload-scope disclosure banner
    if execution_mode == "local":
        st.info(
            "**当前为完全本地模式（默认离线）**：仅调用本地 Ollama 与本地向量索引，"
            "云端预算硬锁定为 0 次 / ¥0.00，绝不向外部发起任何网络请求。"
        )
    else:
        scope_text = (
            "、".join(doc_options[d] for d in selected_doc_ids)
            if selected_doc_ids
            else f"全部已入库 {len(docs)} 份文档（仅发送检索命中的必要片段）"
        )
        key_ok = bool(resolve_cloud_api_key())
        exp_sum = exp_ledger.summary()
        st.warning(
            f"**云端协同数据边界提示（`{execution_mode}` 模式 · 模型 `{cfg.cloud_model.model_id}`）**：\n"
            f"- **将上传的必要资料范围**：仅在触发升级（`hybrid`）或当前推理步骤（`cloud`）时，发送本步检索选中的最多 **{cfg.cloud_model.max_context_chunks_to_cloud} 个分块片段**，绝不上传完整资料库。当前检索文档范围：{scope_text}。\n"
            f"- **预算与调用硬约束**：单任务最多 **{max_cloud_calls} 次**云端调用、费用上限 **¥{max_task_budget_cny:.2f}**；"
            f"本次会话实验账本已用 **¥{exp_sum['spent_cny']:.4f} / ¥{exp_sum['max_experiment_budget_cny']:.2f}**"
            f"（价格表日期 `{cfg.cloud_model.pricing.price_date}`，输入 ¥{cfg.cloud_model.pricing.input_per_1m_cny}/M、输出 ¥{cfg.cloud_model.pricing.output_per_1m_cny}/M）。\n"
            + (
                "- **API 密钥状态**：已检测到环境变量密钥（日志与界面绝不输出明文密钥）。"
                if key_ok
                else "- **API 密钥状态**：未检测到 `CLOUD_API_KEY` / `DASHSCOPE_API_KEY`，若触发云端调用将明确报错且不产生泄露。"
            )
        )

    c1, c2, c3, c4 = st.columns(4)
    enable_export = c1.checkbox("自动导出 Markdown", value=True)
    inject_fault = c2.checkbox(
        "演练工具故障恢复",
        value=False,
        help="注入 search_documents 首次 transient_timeout，验证有界重试 1 次恢复。",
    )
    inject_local_t3 = c3.checkbox(
        "演练路由 T3（虚假引用）",
        value=False,
        disabled=(execution_mode != "hybrid"),
        help="仅 hybrid 模式可用：模拟本地生成及修复输出虚假引用，复现“本地失败→T3升级→云端校验→完成”。",
    )
    inject_local_t4 = c4.checkbox(
        "演练路由 v2 T4（引用不支持）",
        value=False,
        disabled=(execution_mode != "hybrid" or router_version != "v2"),
        help="仅 hybrid + Router v2 可用：模拟本地 check_support 连续检出 unsupported，复现 T4 语义升级与云端再校验。",
    )

    presets = [
        "根据注意力机制讲义编写 2 道概念练习题，每题给出题干、正确答案、简短解析并标注引用。",
        "比较已导入讲义对 Transformer 注意力机制（自注意力、掩码自注意力与多头注意力）的解释重点，标明来源。",
        "根据课程讲义整理智能体三种经典范式（ReAct、Plan-and-Solve、Reflection）的复习提纲并标注来源。",
        "依据 Transformer 与 RAG 讲义制定一份 2 天复习计划，每天包含学习主题与自测任务，并标明来源。",
        "请根据已导入课程资料查出 2026 年秋季学期本课程期末考试的教室号与座次表。",
    ]
    preset_choice = st.selectbox("示例多步任务（可选）", options=["自定义输入"] + presets)
    default_q = "" if preset_choice == "自定义输入" else preset_choice
    query = st.text_area("输入学习任务目标", value=default_q, height=96)

    job: AgentJobState | None = st.session_state.get("agent_job")
    is_running = bool(job is not None and not job.done)

    btn_col1, btn_col2 = st.columns([1, 1])
    run_label = {
        "local": "运行本地 Agent 任务（对照组 B）",
        "hybrid": f"运行混合协同任务（对照组 C · 路由 {router_version}）",
        "cloud": "运行云端参照任务（对照组 D）",
    }[execution_mode]
    start_clicked = btn_col1.button(
        run_label,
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
        new_job = AgentJobState(query=query.strip(), execution_mode=execution_mode)
        fault_spec = (
            {"tool": "search_documents", "fail_times": 1, "error_type": "transient_timeout"}
            if inject_fault
            else None
        )
        if inject_local_t4 and execution_mode == "hybrid" and router_version == "v2":
            local_fault_spec = {"stage": "checking_support", "fail_times": 6, "error_type": "unsupported_claim"}
        elif inject_local_t3 and execution_mode == "hybrid":
            local_fault_spec = {"stage": "generating", "fail_times": 2, "error_type": "invalid_citation"}
        else:
            local_fault_spec = None
        run_docs = list(selected_doc_ids) if selected_doc_ids else None
        task_budget = TaskBudget(
            max_steps=cfg.agent.max_steps,
            max_retries_per_step=cfg.agent.max_retries_per_step,
            max_model_calls=cfg.agent.max_model_calls,
            max_cloud_calls=0 if execution_mode == "local" else int(max_cloud_calls),
            max_cost_cny=0.0 if execution_mode == "local" else float(max_task_budget_cny),
        )

        def _worker() -> None:
            try:
                resp = agent.run(
                    new_job.query,
                    doc_ids=run_docs,
                    execution_mode=execution_mode,
                    budget=task_budget,
                    export=enable_export,
                    fault_injection=fault_spec,
                    local_fault_injection=local_fault_spec,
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
                f"正在执行任务（`{job.execution_mode}`）：**{STATE_LABELS.get(cur_state, cur_state)}**（已耗时 {elapsed:.1f} s）"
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
    st.caption("单次检索 + 结构化生成基线，保留用于与多步 Agent（对照组 B/C/D）对比。")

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


def render_logs_page(cfg: AppConfig, store: SQLiteStore, exp_ledger: ExperimentBudgetLedger) -> None:
    st.header("实验与调用记录")
    tasks = store.list_tasks(limit=30)
    events = store.list_events(limit=200)

    cloud_events = [e for e in events if e.metadata.get("is_cloud", False) and not e.stage.endswith("budget_denied")]
    total_cloud_cost = sum(e.cost_cny for e in cloud_events)
    escalation_events = [e for e in events if e.stage in {"router_v1_escalate", "router_v2_escalate"}]

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("已记录任务数", len(tasks))
    col2.metric("运行事件总数", len(events))
    col3.metric("云端 API 调用次数", len(cloud_events))
    col4.metric("路由升级次数 (v1/v2)", len(escalation_events))
    col5.metric("累计记录云端费用", f"¥{total_cloud_cost:.6f}")

    exp_sum = exp_ledger.summary()
    st.caption(
        f"当前会话实验总预算账本：已用 ¥{exp_sum['spent_cny']:.6f} / 上限 ¥{exp_sum['max_experiment_budget_cny']:.2f}"
        f"（已发调用 {exp_sum['calls_used']} 次，价格表日期 `{cfg.cloud_model.pricing.price_date}`）"
    )

    if tasks:
        st.subheader("最近任务与执行轨迹（SQLite 持久化）")
        for t in tasks[:10]:
            t_steps = store.list_steps(t.task_id)
            t_evts = store.list_events(limit=50, task_id=t.task_id)
            t_cloud = [e for e in t_evts if e.metadata.get("is_cloud", False) and not e.stage.endswith("budget_denied")]
            t_cost = sum(e.cost_cny for e in t_cloud)
            src_tag = f"云端 {len(t_cloud)} 次 / ¥{t_cost:.5f}" if t_cloud else "纯本地完成 (0 云端)"
            with st.expander(
                f"[{STATE_LABELS.get(t.status, t.status)}] {t.task_id} · {t.goal[:55]}（{len(t_steps)} 步 · {src_tag}）"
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
        st.subheader("最近运行事件（含升级原因、Token 与费用账本）")
        st.dataframe(
            [
                {
                    "时间": e.timestamp[:19],
                    "任务 ID": e.task_id,
                    "阶段": e.stage,
                    "模型": e.model_id,
                    "云端": "是" if e.metadata.get("is_cloud", False) else "否",
                    "工具": e.tool_name,
                    "升级原因": e.escalation_reason or "",
                    "耗时(ms)": round(e.latency_ms, 1),
                    "输入Token": e.prompt_tokens,
                    "输出Token": e.completion_tokens,
                    "费用(元)": round(e.cost_cny, 6),
                    "结束原因": e.done_reason or "",
                    "错误": e.error or "",
                }
                for e in events[:100]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("已保存的离线与云端评测报告（PR1 – PR5）")
    reports_dir = PROJECT_ROOT / "reports"
    for fname in (
        "pr5/pr5_full_summary.json",
        "eval_dev_pr4_v1_v2_comparison.json",
        "pr4_router_v2_verification.json",
        "pr4_support_checker_eval.json",
        "pr4_dev_error_analysis.json",
        "eval_dev_abcd_comparison.json",
        "pr3_escalation_verification.json",
        "eval_dev_group_c.json",
        "eval_dev_group_d.json",
        "eval_dev_ab_comparison.json",
        "eval_dev_group_b.json",
        "fault_recovery_verification.json",
        "eval_dev_group_a.json",
    ):
        fpath = reports_dir / fname
        if fpath.exists():
            data = json.loads(fpath.read_text(encoding="utf-8"))
            with st.expander(f"报告文件：{fname}"):
                summary_obj = (
                    data.get("metrics")
                    or data.get("group_c_summary")
                    or data.get("group_d_summary")
                    or data.get("group_b_summary")
                    or data.get("group_a_summary")
                    or data.get("summary")
                    or {
                        k: v
                        for k, v in data.items()
                        if k
                        not in {
                            "per_task",
                            "per_task_diff",
                            "predictions",
                            "results",
                            "group_a_results",
                            "group_b_results",
                            "group_c_results",
                            "group_d_results",
                        }
                    }
                )
                st.json(summary_obj)


def main() -> None:
    st.set_page_config(page_title="LocalStudyAgent (v1.0)", layout="wide")

    with st.sidebar:
        st.title("LocalStudyAgent")
        st.caption("面向课程资料的本地优先学习助手 · v1.0 (PR6)")

        profile = st.selectbox(
            "本地模型配置（支持热切换）",
            options=["configs/default.yaml", "configs/fast_4b.yaml"],
            format_func=lambda p: "默认主模型 (Qwen3-8B)" if "default" in p else "快速基线 (Qwen3-4B)",
        )
        cfg = load_config(profile, project_root=PROJECT_ROOT)

        engine_mode = st.radio(
            "执行引擎",
            options=["agent", "rag_a"],
            format_func=lambda m: "多步 Agent 状态机（B / C / D）" if m == "agent" else "普通 RAG 基线（对照组 A）",
        )

        # Explicit collaboration mode switcher — ALWAYS defaults to "local" (offline-first!)
        execution_mode: AgentExecutionMode = "local"
        router_version = "v1"
        enable_support_check = False
        max_cloud_calls = 0
        max_task_budget_cny = 0.0
        if engine_mode == "agent":
            execution_mode = st.radio(
                "协同模式（默认完全本地）",
                options=["local", "hybrid", "cloud"],
                index=0,
                format_func=lambda m: {
                    "local": "完全本地（local · 对照组 B · 默认）",
                    "hybrid": "允许云端辅助（hybrid · 对照组 C）",
                    "cloud": "纯云端参照（cloud · 对照组 D）",
                }[m],
            )
            if execution_mode == "local":
                enable_support_check = st.checkbox(
                    "开启本地引用支持性校验 (check_support)",
                    value=False,
                    help="使用本地 qwen3:8b 逐条核验关键断言是否被引用分块实质支持（会增加本地调用与耗时）。",
                )
            elif execution_mode == "hybrid":
                router_version = st.radio(
                    "混合路由版本",
                    options=["v1", "v2"],
                    index=1,
                    format_func=lambda rv: (
                        "路由 v1（结构/工具/校验 T1–T3）"
                        if rv == "v1"
                        else "路由 v2（+ check_support T4 & 低置信检索 T5）"
                    ),
                )
                enable_support_check = router_version == "v2"
                max_cloud_calls = st.slider(
                    "单任务云端调用上限（含重试）",
                    min_value=0,
                    max_value=4,
                    value=cfg.cloud_model.max_requests_per_task,
                )
                max_task_budget_cny = st.number_input(
                    "单任务云端预算上限（元）",
                    min_value=0.0,
                    max_value=5.0,
                    value=float(cfg.cloud_model.max_budget_cny),
                    step=0.1,
                    format="%.2f",
                )
            elif execution_mode == "cloud":
                max_cloud_calls = st.slider(
                    "单任务云端调用上限",
                    min_value=0,
                    max_value=12,
                    value=cfg.cloud_model.max_cloud_mode_requests_per_task,
                )
                max_task_budget_cny = st.number_input(
                    "单任务云端预算上限（元）",
                    min_value=0.0,
                    max_value=5.0,
                    value=float(cfg.cloud_model.max_budget_cny),
                    step=0.1,
                    format="%.2f",
                )

        st.caption(
            f"状态机上限：最多 {cfg.agent.max_steps} 步 · 单步修复 {cfg.agent.max_retries_per_step} 次 · "
            f"模型总调用 {cfg.agent.max_model_calls} 次 · check_support={cfg.support_check.mode}/{cfg.support_check.max_claims_per_task}条"
        )
        st.caption(
            f"云端模型：`{cfg.cloud_model.model_id}` · 价格表 `{cfg.cloud_model.pricing.price_date}` · "
            f"低置信阈值 `{cfg.router_v2.low_retrieval_score_threshold}` · "
            f"密钥：{'已配置' if resolve_cloud_api_key() else '未配置'}"
        )
        try:
            f_ok, _f_mis, f_live = verify_frozen_manifest(PROJECT_ROOT)
            st.caption(
                f"PR5 冻结配置：{'✅ 已校验' if f_ok else '⚠️ 已变更'} (`{f_live['frozen_config_sha256'][:12]}…`)"
            )
        except Exception:
            pass

        page = st.radio("页面导航", ["资料库", "任务工作台", "实验与调用记录"])

        try:
            health = OllamaAdapter(cfg.local_model).health_check()
            if health["model_installed"]:
                st.success(f"Ollama 已连接 · {cfg.local_model.model_name}")
            else:
                st.warning(f"Ollama 已连接，但未找到模型 {cfg.local_model.model_name}")
        except Exception:
            st.error("本地 Ollama 未启动（请运行 ./scripts/start_local_model.sh）")

    enable_cloud_for_run = execution_mode in {"hybrid", "cloud"} and max_cloud_calls > 0 and max_task_budget_cny > 0.0
    store, embedder, index, _retriever, _local_m, _cloud_m, rag, agent, exp_ledger = build_services(
        cfg,
        enable_cloud_for_run=enable_cloud_for_run,
        router_version=router_version,
        enable_support_check=enable_support_check,
    )

    if page == "资料库":
        render_library_page(cfg, store, index, embedder)
    elif page == "任务工作台":
        if engine_mode == "agent":
            render_agent_workbench(
                cfg,
                store,
                agent,
                execution_mode=execution_mode,
                router_version=router_version,
                max_cloud_calls=max_cloud_calls,
                max_task_budget_cny=max_task_budget_cny,
                exp_ledger=exp_ledger,
            )
        else:
            render_rag_workbench(cfg, store, rag)
    else:
        render_logs_page(cfg, store, exp_ledger)


if __name__ == "__main__":
    main()

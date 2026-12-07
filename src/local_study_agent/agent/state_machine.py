"""Group B: Pure-local multi-step Agent with explicit state machine, bounded repair, and cancellation."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Sequence, TypeVar

from pydantic import BaseModel

from local_study_agent.config import AppConfig
from local_study_agent.models.base import ModelAdapter
from local_study_agent.models.ollama import ModelOutputValidationError
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.schemas import (
    AgentPlan,
    AgentResponse,
    AgentState,
    CrossDocComparePayload,
    Evidence,
    EvidenceDecisionPayload,
    ExportArtifact,
    GroundedAnswerPayload,
    QuizGenerationPayload,
    RetrievedChunk,
    ReviewOutlinePayload,
    RunEvent,
    Step,
    StudyPlanPayload,
    Task,
    TaskBudget,
    TaskCategory,
    ToolExecutionResult,
    ValidationReport,
)
from local_study_agent.storage.sqlite_store import SQLiteStore
from local_study_agent.tools.executor import (
    FaultInjector,
    ToolExecutor,
    build_export_markdown,
    clean_citation_id,
)
from local_study_agent.tools.registry import TOOL_ALLOWLIST

TModel = TypeVar("TModel", bound=BaseModel)

_CN_NUM_MAP = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}

_QUIZ_COUNT_RE = re.compile(r"(\d+|[一二两三四五六七八九十])\s*(?:道|个)\s*(?:[^\n，。；]{0,20})?(?:练习题|习题|试题|题目|自测题|思考题|选择题|简答题)")
_DAY_COUNT_RE = re.compile(r"(\d+|[一二两三四五六七八九十])\s*天")


class _TaskCancelledError(Exception):
    """Internal control-flow signal raised immediately when cancel_check() returns True."""


class _BudgetExhaustedError(Exception):
    """Internal control-flow signal raised when max_steps or max_model_calls is reached."""


def _parse_int_token(tok: str) -> int | None:
    if tok.isdigit():
        return int(tok)
    return _CN_NUM_MAP.get(tok)


def infer_task_requirements(
    query: str,
    explicit: dict[str, Any] | None = None,
    doc_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Infer task type and structural constraints from query text merged with explicit requirements."""
    req = dict(explicit or {})
    q = query.strip()

    # Detect count and day hints from natural language
    quiz_match = _QUIZ_COUNT_RE.search(q)
    day_match = _DAY_COUNT_RE.search(q)

    inferred_type: TaskCategory = "factual_qa"
    if any(k in q for k in ("练习题", "习题", "出题", "测试题", "自测题", "思考题")) or (
        "题干" in q and "解析" in q
    ):
        inferred_type = "quiz_generation"
    elif any(k in q for k in ("复习计划", "学习计划", "计划")) and (
        day_match is not None or "每天" in q or "第1天" in q or "每日" in q
    ):
        inferred_type = "constrained_plan"
    elif any(k in q for k in ("比较", "对比", "异同", "区别", "差异")):
        inferred_type = "cross_doc_compare"
    elif any(k in q for k in ("提纲", "大纲", "知识点梳理", "复习要点")):
        inferred_type = "review_outline"

    # Explicit overrides take priority
    task_type = req.get("task_type") or inferred_type
    if task_type not in {
        "factual_qa",
        "cross_doc_compare",
        "review_outline",
        "quiz_generation",
        "constrained_plan",
        "general_study",
    }:
        task_type = inferred_type

    expected_count = req.get("expected_count")
    if expected_count is None and task_type == "quiz_generation" and quiz_match:
        expected_count = _parse_int_token(quiz_match.group(1))

    expected_days = req.get("days") if req.get("days") is not None else req.get("expected_days")
    if expected_days is None and task_type == "constrained_plan" and day_match:
        expected_days = _parse_int_token(day_match.group(1))

    min_sources = int(req.get("min_sources") or 1)
    if task_type == "cross_doc_compare" and doc_ids and len(doc_ids) >= 2 and min_sources < 2:
        min_sources = 2

    require_citations = bool(req.get("require_citations", True))
    return {
        "task_type": task_type,
        "expected_count": int(expected_count) if expected_count is not None else None,
        "expected_days": int(expected_days) if expected_days is not None else None,
        "min_sources": min_sources,
        "require_citations": require_citations,
    }


def render_payload_to_markdown(
    task_type: TaskCategory,
    payload: BaseModel,
) -> tuple[str, list[str], bool, str]:
    """Convert any structured payload into clean Chinese Markdown and collect raw citations."""
    if isinstance(payload, GroundedAnswerPayload):
        return (
            payload.answer.strip(),
            list(payload.cited_chunk_ids),
            bool(payload.insufficient_evidence),
            payload.missing_info.strip(),
        )

    if isinstance(payload, QuizGenerationPayload):
        if payload.insufficient_evidence:
            msg = payload.missing_info.strip() or "当前资料不足以按要求生成练习题。"
            return (f"资料不足，无法基于当前课程资料可靠完成出题任务。{msg}", list(payload.cited_chunk_ids), True, msg)
        lines = [f"### {payload.title}", ""]
        all_cites = list(payload.cited_chunk_ids)
        for idx, item in enumerate(payload.items, start=1):
            cites = [clean_citation_id(c) for c in item.cited_chunk_ids if clean_citation_id(c)]
            all_cites.extend(cites)
            cite_str = " ".join(f"[{c}]" for c in cites) if cites else "无"
            lines.extend(
                [
                    f"#### 第 {idx} 题",
                    f"- **题干**：{item.question.strip()}",
                    f"- **答案**：{item.answer.strip()}",
                    f"- **解析**：{item.explanation.strip()}",
                    f"- **参考来源**：{cite_str}",
                    "",
                ]
            )
        return "\n".join(lines).strip(), all_cites, False, ""

    if isinstance(payload, StudyPlanPayload):
        if payload.insufficient_evidence:
            msg = payload.missing_info.strip() or "当前资料不足以制定指定主题的复习计划。"
            return (f"资料不足，无法基于当前课程资料可靠制定复习计划。{msg}", list(payload.cited_chunk_ids), True, msg)
        lines = [f"### {payload.title}", ""]
        all_cites = list(payload.cited_chunk_ids)
        for idx, day_item in enumerate(payload.days, start=1):
            day_num = day_item.day or idx
            cites = [clean_citation_id(c) for c in day_item.cited_chunk_ids if clean_citation_id(c)]
            all_cites.extend(cites)
            cite_str = " ".join(f"[{c}]" for c in cites) if cites else "无"
            lines.append(f"#### 第{day_num}天：{day_item.topic.strip()}")
            if day_item.study_points:
                lines.append("- **学习要点**：")
                for pt in day_item.study_points:
                    lines.append(f"  - {pt.strip()}")
            if day_item.self_check_tasks:
                lines.append("- **自测任务**：")
                for st_item in day_item.self_check_tasks:
                    lines.append(f"  - {st_item.strip()}")
            lines.append(f"- **参考来源**：{cite_str}")
            lines.append("")
        return "\n".join(lines).strip(), all_cites, False, ""

    if isinstance(payload, CrossDocComparePayload):
        if payload.insufficient_evidence:
            msg = payload.missing_info.strip() or "当前资料不足以进行跨文档比较。"
            return (f"资料不足，无法基于当前课程资料可靠完成对比。{msg}", list(payload.cited_chunk_ids), True, msg)
        lines = [f"### {payload.title}", "", payload.summary.strip(), ""]
        all_cites = list(payload.cited_chunk_ids)
        for idx, dim in enumerate(payload.dimensions, start=1):
            cites = [clean_citation_id(c) for c in dim.cited_chunk_ids if clean_citation_id(c)]
            all_cites.extend(cites)
            cite_str = " ".join(f"[{c}]" for c in cites) if cites else ""
            lines.append(f"#### {idx}. {dim.dimension.strip()}")
            lines.append(f"{dim.comparison.strip()} {cite_str}".strip())
            lines.append("")
        return "\n".join(lines).strip(), all_cites, False, ""

    if isinstance(payload, ReviewOutlinePayload):
        if payload.insufficient_evidence:
            msg = payload.missing_info.strip() or "当前资料不足以整理复习提纲。"
            return (f"资料不足，无法基于当前课程资料可靠整理提纲。{msg}", list(payload.cited_chunk_ids), True, msg)
        lines = [f"### {payload.title}", ""]
        all_cites = list(payload.cited_chunk_ids)
        for idx, sec in enumerate(payload.sections, start=1):
            cites = [clean_citation_id(c) for c in sec.cited_chunk_ids if clean_citation_id(c)]
            all_cites.extend(cites)
            cite_str = " ".join(f"[{c}]" for c in cites) if cites else ""
            lines.append(f"#### {idx}. {sec.heading.strip()}")
            for pt in sec.key_points:
                lines.append(f"- {pt.strip()}")
            if cite_str:
                lines.append(f"- **参考来源**：{cite_str}")
            lines.append("")
        return "\n".join(lines).strip(), all_cites, False, ""

    raise ValueError(f"Unsupported payload type for rendering: {type(payload)}")


def _select_balanced_chunks(
    pool: dict[str, RetrievedChunk],
    *,
    max_chunks: int,
    preferred_chunk_ids: list[str] | None = None,
    query_order_top_ids: list[str] | None = None,
    prefer_multi_doc: bool = False,
) -> list[RetrievedChunk]:
    """Select up to max_chunks from evidence pool, balancing across sub-queries and documents."""
    if not pool:
        return []

    ranked = sorted(pool.values(), key=lambda rc: rc.score, reverse=True)
    selected: list[RetrievedChunk] = []
    seen: set[str] = set()

    def _add(cid: str) -> None:
        if len(selected) >= max_chunks or cid in seen or cid not in pool:
            return
        seen.add(cid)
        selected.append(pool[cid])

    # 1. Preferred chunks explicitly requested via read_more
    for cid in preferred_chunk_ids or []:
        _add(cid)

    # 2. Top hit from each sub-query so multi-topic plans don't lose subtopics
    for cid in query_order_top_ids or []:
        _add(cid)

    # 3. For cross-doc or multi-topic tasks, ensure distinct documents get represented first
    if prefer_multi_doc:
        seen_docs = {rc.chunk.doc_id for rc in selected}
        for rc in ranked:
            if len(selected) >= max_chunks:
                break
            if rc.chunk.doc_id not in seen_docs:
                _add(rc.chunk.chunk_id)
                seen_docs.add(rc.chunk.doc_id)

    # 4. Fill remaining slots by overall cosine similarity score
    for rc in ranked:
        if len(selected) >= max_chunks:
            break
        _add(rc.chunk.chunk_id)

    return selected


class LocalStudyAgent:
    """Explicit state-machine pure-local Agent (Group B) with bounded retries & cancellation."""

    def __init__(
        self,
        config: AppConfig,
        store: SQLiteStore,
        retriever: Retriever,
        model: ModelAdapter,
        *,
        tool_executor: ToolExecutor | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.retriever = retriever
        self.model = model
        self.tool_executor = tool_executor or ToolExecutor(
            retriever=retriever,
            export_dir=config.resolve_path(config.paths.export_dir),
        )

    def run(
        self,
        query: str,
        *,
        doc_ids: Sequence[str] | None = None,
        output_requirements: dict[str, Any] | None = None,
        budget: TaskBudget | None = None,
        export: bool | None = None,
        export_filename: str | None = None,
        fault_injection: dict[str, Any] | list[dict[str, Any]] | None = None,
        persist_task: bool = True,
        cancel_check: Callable[[], bool] | None = None,
        on_progress: Callable[[AgentState, list[Step]], None] | None = None,
    ) -> AgentResponse:
        t0 = time.monotonic()

        task_budget = budget or TaskBudget(
            max_steps=self.config.agent.max_steps,
            max_retries_per_step=self.config.agent.max_retries_per_step,
            max_model_calls=self.config.agent.max_model_calls,
            max_cloud_calls=0,
            max_cost_cny=0.0,
        )
        should_export = self.config.agent.export_by_default if export is None else bool(export)
        scoped_doc_ids = list(doc_ids or [])
        reqs = infer_task_requirements(query, explicit=output_requirements, doc_ids=scoped_doc_ids)

        task = Task(
            goal=query,
            doc_ids=scoped_doc_ids,
            output_requirements=reqs,
            status="pending",
            budget=task_budget,
        )

        executor = (
            ToolExecutor(
                retriever=self.retriever,
                export_dir=self.tool_executor.export_dir,
                fault_injector=FaultInjector.from_spec(fault_injection),
            )
            if fault_injection is not None
            else self.tool_executor
        )

        state_trace: list[AgentState] = []
        steps: list[Step] = []
        run_events: list[RunEvent] = []
        plan: AgentPlan | None = None
        evidence_pool: dict[str, RetrievedChunk] = {}
        query_top_ids: list[str] = []
        read_full_chunks: dict[str, str] = {}

        answer_text = ""
        structured_dict: dict[str, Any] | None = None
        validation: ValidationReport | None = None
        export_artifact: ExportArtifact | None = None
        insufficient_evidence = False
        missing_info = ""
        truncated = False
        failure_reason: str | None = None

        counters = {
            "model_calls": 0,
            "tool_calls": 0,
            "tool_calls_valid": 0,
            "retry_count": 0,
            "repair_count": 0,
        }

        def transition(new_state: AgentState) -> None:
            state_trace.append(new_state)
            if on_progress is not None:
                try:
                    on_progress(new_state, list(steps))
                except Exception:
                    pass

        def check_cancelled() -> None:
            if cancel_check is not None and cancel_check():
                raise _TaskCancelledError("用户取消了任务执行")

        def record_event(ev: RunEvent) -> None:
            run_events.append(ev)
            if persist_task:
                self.store.log_event(ev)

        def call_model(
            prompt: str,
            *,
            schema_model: type[TModel],
            system_prompt: str,
            stage: str,
            num_predict: int | None = None,
        ) -> tuple[TModel, RunEvent]:
            check_cancelled()
            if counters["model_calls"] >= task_budget.max_model_calls:
                raise _BudgetExhaustedError(
                    f"达到最大模型调用次数上限（max_model_calls={task_budget.max_model_calls}）"
                )
            counters["model_calls"] += 1
            try:
                parsed, ev = self.model.generate_result(
                    prompt,
                    schema_model=schema_model,
                    system_prompt=system_prompt,
                    task_id=task.task_id,
                    stage=stage,
                    num_predict=num_predict,
                )
                record_event(ev)
                return parsed, ev
            except ModelOutputValidationError as exc:
                if exc.event is not None:
                    record_event(exc.event)
                else:
                    record_event(
                        RunEvent(
                            task_id=task.task_id,
                            stage=f"{stage}_error",
                            model_id=self.model.model_id,
                            error=str(exc),
                        )
                    )
                raise
            except Exception as exc:
                record_event(
                    RunEvent(
                        task_id=task.task_id,
                        stage=f"{stage}_error",
                        model_id=self.model.model_id,
                        error=str(exc),
                    )
                )
                raise

        def execute_tool_step(
            tool_name: str,
            arguments: dict[str, Any],
            *,
            depends_on: list[str] | None = None,
            allow_retry: bool = True,
        ) -> tuple[ToolExecutionResult, Step]:
            check_cancelled()
            if len(steps) >= task_budget.max_steps:
                raise _BudgetExhaustedError(
                    f"达到最大执行步骤上限（max_steps={task_budget.max_steps}）"
                )

            step_index = len(steps) + 1
            # Store compact safe args in Step record (avoid storing massive markdown strings in DB)
            logged_args = {
                k: (f"<{len(v)} chars>" if isinstance(v, str) and len(v) > 200 else v)
                for k, v in arguments.items()
                if k not in {"available_chunk_ids", "chunk_doc_map", "structured_output"}
            }
            step = Step(
                task_id=task.task_id,
                step_index=step_index,
                tool_name=tool_name,
                arguments=logged_args,
                depends_on=list(depends_on or []),
                status="running",
            )
            steps.append(step)
            if persist_task:
                self.store.save_step(step)

            counters["tool_calls"] += 1
            res = executor.execute(
                tool_name,
                arguments,
                task_id=task.task_id,
                log_retrieval_event=persist_task,
            )
            is_arg_or_allowlist_err = (not res.ok) and bool(
                res.error and ("白名单" in res.error or "参数校验失败" in res.error or "必须为 JSON 对象" in res.error)
            )
            if not is_arg_or_allowlist_err:
                counters["tool_calls_valid"] += 1

            record_event(
                RunEvent(
                    task_id=task.task_id,
                    stage=f"tool_{tool_name}",
                    model_id="",
                    tool_name=tool_name,
                    latency_ms=res.latency_ms,
                    error=res.error,
                    metadata={"ok": res.ok, "retryable": res.retryable, "step_index": step_index},
                )
            )

            # Bounded retry on retryable runtime tool failure
            retries_done = 0
            while (
                (not res.ok)
                and res.retryable
                and allow_retry
                and self.config.agent.enable_repair
                and retries_done < task_budget.max_retries_per_step
            ):
                check_cancelled()
                transition("repairing")
                retries_done += 1
                counters["retry_count"] += 1
                counters["tool_calls"] += 1
                retry_res = executor.execute(
                    tool_name,
                    arguments,
                    task_id=task.task_id,
                    log_retrieval_event=persist_task,
                )
                counters["tool_calls_valid"] += 1
                record_event(
                    RunEvent(
                        task_id=task.task_id,
                        stage=f"tool_{tool_name}_retry",
                        model_id="",
                        tool_name=tool_name,
                        latency_ms=retry_res.latency_ms,
                        error=retry_res.error,
                        metadata={
                            "ok": retry_res.ok,
                            "retry_attempt": retries_done,
                            "step_index": step_index,
                            "previous_error": res.error,
                        },
                    )
                )
                res = retry_res
                if res.ok:
                    res.summary = f"[瞬时故障重试 {retries_done} 次后恢复] {res.summary}"
                    transition("executing_tools")

            step.status = "succeeded" if res.ok else "failed"
            step.result_summary = res.summary
            step.error = res.error
            if persist_task:
                self.store.save_step(step)
            if on_progress is not None:
                try:
                    on_progress(state_trace[-1], list(steps))
                except Exception:
                    pass
            return res, step

        def build_evidence_list(valid_ids: list[str]) -> list[Evidence]:
            ev_list: list[Evidence] = []
            for cid in valid_ids:
                rc = evidence_pool.get(cid)
                if rc is not None:
                    full_text = read_full_chunks.get(cid, rc.chunk.text)
                    ev_list.append(
                        Evidence(
                            chunk_id=rc.chunk.chunk_id,
                            doc_id=rc.chunk.doc_id,
                            doc_title=rc.chunk.doc_title,
                            location=rc.chunk.location,
                            quote=full_text,
                            score=rc.score,
                        )
                    )
            return ev_list

        def finalize(status: str, final_state: AgentState) -> AgentResponse:
            if not state_trace or state_trace[-1] != final_state:
                transition(final_state)
            task.status = status  # type: ignore[assignment]
            if persist_task:
                self.store.save_task(task)
            valid_cites = validation.valid_citations if validation else []
            invalid_cites = validation.invalid_citations if validation else []
            ev_list = build_evidence_list(valid_cites)
            ranked_retrieved = sorted(evidence_pool.values(), key=lambda rc: rc.score, reverse=True)
            return AgentResponse(
                task_id=task.task_id,
                query=query,
                task_type=reqs["task_type"],
                status=status,  # type: ignore[arg-type]
                final_state=final_state,
                state_trace=state_trace,
                plan=plan,
                steps=steps,
                answer=answer_text,
                structured_output=structured_dict,
                cited_chunk_ids=valid_cites,
                invalid_citations=invalid_cites,
                insufficient_evidence=insufficient_evidence,
                missing_info=missing_info,
                evidence=ev_list,
                retrieved_chunks=ranked_retrieved,
                validation=validation,
                export_artifact=export_artifact,
                truncated=truncated,
                model_id=self.model.model_id,
                model_calls=counters["model_calls"],
                tool_calls=counters["tool_calls"],
                tool_calls_valid=counters["tool_calls_valid"],
                retry_count=counters["retry_count"],
                repair_count=counters["repair_count"],
                cloud_calls=0,
                cost_cny=0.0,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                failure_reason=failure_reason,
                run_events=run_events,
            )

        # === State Machine Execution ===
        try:
            transition("received")
            task.status = "running"
            if persist_task:
                self.store.save_task(task)
            check_cancelled()

            # 1. PLANNING & PLAN VALIDATION
            transition("planning")
            plan = self._create_and_validate_plan(
                query=query,
                reqs=reqs,
                scoped_doc_ids=scoped_doc_ids,
                task_budget=task_budget,
                call_model=call_model,
                transition=transition,
                counters=counters,
            )
            # Reconcile planner fields with inferred/explicit constraints (explicit wins)
            if not output_requirements or "task_type" not in output_requirements:
                if reqs["task_type"] == "factual_qa" and plan.task_type != "general_study":
                    reqs["task_type"] = plan.task_type
            if reqs["expected_count"] is None and plan.expected_count is not None:
                reqs["expected_count"] = plan.expected_count
            if reqs["expected_days"] is None and plan.expected_days is not None:
                reqs["expected_days"] = plan.expected_days
            if plan.min_sources > reqs["min_sources"]:
                reqs["min_sources"] = plan.min_sources

            task.status = "planned"
            task.output_requirements = reqs
            if persist_task:
                self.store.save_task(task)

            # 2. TOOL EXECUTION: INITIAL SEARCHES
            transition("executing_tools")
            queries_to_run = self._normalize_search_queries(query, plan.search_queries)
            max_rounds = self.config.agent.max_search_rounds
            executed_queries: list[str] = []
            search_rounds = 0

            for sub_q in queries_to_run[:max_rounds]:
                if search_rounds >= max_rounds:
                    break
                res, _step = execute_tool_step(
                    "search_documents",
                    {
                        "query": sub_q,
                        "doc_ids": scoped_doc_ids or None,
                        "top_k": self.config.agent.default_top_k,
                    },
                )
                search_rounds += 1
                executed_queries.append(sub_q)
                if not res.ok:
                    # Tool failed even after bounded retry -> explicit failure, NEVER insufficient_evidence!
                    failure_reason = res.error or "search_documents 工具执行失败"
                    answer_text = f"任务执行失败：{failure_reason}"
                    return finalize("failed", "failed")

                hits: list[RetrievedChunk] = res.data.get("retrieved_chunks", [])
                for rc in hits[:2]:
                    query_top_ids.append(rc.chunk.chunk_id)
                for rc in hits:
                    prev = evidence_pool.get(rc.chunk.chunk_id)
                    if prev is None or rc.score > prev.score:
                        evidence_pool[rc.chunk.chunk_id] = rc

            # Ensure scoped multi-doc comparisons cover remaining scoped docs if initial search missed them
            if (
                len(scoped_doc_ids) >= 2
                and reqs["min_sources"] >= 2
                and search_rounds < max_rounds
                and len(steps) < task_budget.max_steps - 2
            ):
                covered_docs = {rc.chunk.doc_id for rc in evidence_pool.values()}
                uncovered = [d for d in scoped_doc_ids if d not in covered_docs]
                if uncovered:
                    res, _step = execute_tool_step(
                        "search_documents",
                        {
                            "query": queries_to_run[0],
                            "doc_ids": uncovered,
                            "top_k": min(4, self.config.agent.default_top_k),
                        },
                    )
                    search_rounds += 1
                    if not res.ok:
                        failure_reason = res.error or "补充限定文档检索失败"
                        answer_text = f"任务执行失败：{failure_reason}"
                        return finalize("failed", "failed")
                    hits = res.data.get("retrieved_chunks", [])
                    if hits:
                        query_top_ids.append(hits[0].chunk.chunk_id)
                    for rc in hits:
                        prev = evidence_pool.get(rc.chunk.chunk_id)
                        if prev is None or rc.score > prev.score:
                            evidence_pool[rc.chunk.chunk_id] = rc

            # 3. EVIDENCE INSPECTION & TOOL-DRIVEN NEXT-STEP DECISION
            transition("checking_evidence")
            ranked_now = sorted(evidence_pool.values(), key=lambda rc: rc.score, reverse=True)
            if not ranked_now or ranked_now[0].score < self.config.retrieval.min_score_threshold:
                insufficient_evidence = True
                missing_info = (
                    "知识库中尚未导入课程资料。"
                    if not ranked_now
                    else f"最高检索相似度为 {ranked_now[0].score:.3f}，低于阈值 {self.config.retrieval.min_score_threshold:.2f}，未找到足够相关的课程片段。"
                )
                answer_text = f"资料不足，无法基于当前课程资料可靠完成该任务。{missing_info}"
                return finalize("insufficient_evidence", "insufficient_evidence")

            preferred_read_ids: list[str] = []
            # Model inspects balanced retrieved previews (preserving top hits from every sub-query)
            preview_chunks = _select_balanced_chunks(
                evidence_pool,
                max_chunks=self.config.agent.max_context_chunks,
                query_order_top_ids=query_top_ids,
                prefer_multi_doc=True,
            )
            if counters["model_calls"] < task_budget.max_model_calls - 1:
                ev_decision = self._decide_next_after_evidence(
                    query=query,
                    reqs=reqs,
                    ranked_chunks=preview_chunks,
                    executed_queries=executed_queries,
                    can_search_more=(search_rounds < max_rounds and len(steps) < task_budget.max_steps - 3),
                    call_model=call_model,
                )
                if ev_decision is not None:
                    if ev_decision.decision == "insufficient_evidence":
                        insufficient_evidence = True
                        missing_info = ev_decision.missing_info.strip() or ev_decision.reason
                        answer_text = f"资料不足，无法基于当前课程资料可靠完成该任务。{missing_info}"
                        validation = ValidationReport(passed=True, issues=[])
                        if should_export and len(steps) < task_budget.max_steps:
                            export_artifact, export_err = self._run_export(
                                execute_tool_step=execute_tool_step,
                                transition=transition,
                                task_id=task.task_id,
                                query=query,
                                task_type=reqs["task_type"],
                                status="insufficient_evidence",
                                answer=answer_text,
                                evidence=[],
                                steps=steps,
                                latency_ms=(time.monotonic() - t0) * 1000.0,
                                model_calls=counters["model_calls"],
                                export_filename=export_filename,
                            )
                            if export_err:
                                failure_reason = export_err
                                return finalize("failed", "failed")
                        return finalize("insufficient_evidence", "insufficient_evidence")

                    if (
                        ev_decision.decision == "search_more"
                        and ev_decision.next_query.strip()
                        and ev_decision.next_query.strip() not in executed_queries
                        and search_rounds < max_rounds
                        and len(steps) < task_budget.max_steps - 3
                    ):
                        transition("executing_tools")
                        res, _step = execute_tool_step(
                            "search_documents",
                            {
                                "query": ev_decision.next_query.strip(),
                                "doc_ids": scoped_doc_ids or None,
                                "top_k": self.config.agent.default_top_k,
                            },
                        )
                        search_rounds += 1
                        if not res.ok:
                            failure_reason = res.error or "补充检索工具失败"
                            answer_text = f"任务执行失败：{failure_reason}"
                            return finalize("failed", "failed")
                        extra_hits: list[RetrievedChunk] = res.data.get("retrieved_chunks", [])
                        if extra_hits:
                            query_top_ids.append(extra_hits[0].chunk.chunk_id)
                        for rc in extra_hits:
                            prev = evidence_pool.get(rc.chunk.chunk_id)
                            if prev is None or rc.score > prev.score:
                                evidence_pool[rc.chunk.chunk_id] = rc
                        transition("checking_evidence")

                    elif ev_decision.decision == "read_more" and ev_decision.chunk_ids_to_read:
                        preferred_read_ids = [
                            clean_citation_id(c)
                            for c in ev_decision.chunk_ids_to_read
                            if clean_citation_id(c) in evidence_pool
                        ]

            # 4. READ FULL CHUNKS VIA RESTRICTED TOOL
            selected_chunks = _select_balanced_chunks(
                evidence_pool,
                max_chunks=self.config.agent.max_context_chunks,
                preferred_chunk_ids=preferred_read_ids,
                query_order_top_ids=query_top_ids,
                prefer_multi_doc=(
                    reqs["task_type"] in {"cross_doc_compare", "constrained_plan", "review_outline"}
                    or reqs["min_sources"] > 1
                ),
            )
            transition("executing_tools")
            read_ids = [rc.chunk.chunk_id for rc in selected_chunks]
            read_res, _step = execute_tool_step("read_chunks", {"chunk_ids": read_ids})
            if not read_res.ok:
                failure_reason = read_res.error or "read_chunks 读取失败"
                answer_text = f"任务执行失败：{failure_reason}"
                return finalize("failed", "failed")
            for ch in read_res.data.get("chunks", []):
                read_full_chunks[ch.chunk_id] = ch.text

            available_chunk_ids = [rc.chunk.chunk_id for rc in selected_chunks]
            chunk_doc_map = {rc.chunk.chunk_id: rc.chunk.doc_id for rc in selected_chunks}

            # 5. STRUCTURED GENERATION + VALIDATION + BOUNDED REPAIR
            transition("generating")
            payload_obj, gen_event, gen_err = self._generate_with_schema(
                query=query,
                reqs=reqs,
                selected_chunks=selected_chunks,
                read_full_chunks=read_full_chunks,
                feedback=None,
                call_model=call_model,
            )

            # Handle structured parse error on generation with bounded repair
            if payload_obj is None:
                if (
                    self.config.agent.enable_repair
                    and counters["repair_count"] < task_budget.max_retries_per_step
                ):
                    transition("repairing")
                    counters["repair_count"] += 1
                    payload_obj, gen_event, gen_err = self._generate_with_schema(
                        query=query,
                        reqs=reqs,
                        selected_chunks=selected_chunks,
                        read_full_chunks=read_full_chunks,
                        feedback=f"上次生成未能解析为合法 JSON：{gen_err}。请缩短每条文本并严格按 JSON Schema 输出。",
                        call_model=call_model,
                    )
                if payload_obj is None:
                    failure_reason = f"结构化生成失败（修复后仍失败）：{gen_err}"
                    answer_text = f"任务执行失败：{failure_reason}"
                    return finalize("failed", "failed")

            truncated = bool(gen_event and gen_event.done_reason == "length")
            answer_text, raw_cites, insufficient_evidence, missing_info = render_payload_to_markdown(
                reqs["task_type"], payload_obj
            )
            structured_dict = payload_obj.model_dump()

            # Validate generated output via restricted validate_result tool
            transition("validating_result")
            validation = self._run_validation(
                execute_tool_step=execute_tool_step,
                answer_text=answer_text,
                raw_cites=raw_cites,
                available_chunk_ids=available_chunk_ids,
                chunk_doc_map=chunk_doc_map,
                insufficient_evidence=insufficient_evidence,
                truncated=truncated,
                reqs=reqs,
                structured_dict=structured_dict,
            )

            # Bounded repair loop (at most max_retries_per_step, default 1)
            while (
                (not validation.passed)
                and self.config.agent.enable_repair
                and counters["repair_count"] < task_budget.max_retries_per_step
                and counters["model_calls"] < task_budget.max_model_calls
                and len(steps) < task_budget.max_steps
            ):
                check_cancelled()
                transition("repairing")
                counters["repair_count"] += 1
                feedback = (
                    "你上一次生成的结果未通过程序校验，请仅针对以下问题进行修复并重新输出完整合法 JSON：\n- "
                    + "\n- ".join(validation.issues)
                    + f"\n请确保所有引用 ID 严格取自可用列表：{available_chunk_ids}"
                )
                repaired_obj, repaired_ev, repair_err = self._generate_with_schema(
                    query=query,
                    reqs=reqs,
                    selected_chunks=selected_chunks,
                    read_full_chunks=read_full_chunks,
                    feedback=feedback,
                    call_model=call_model,
                )
                if repaired_obj is None:
                    failure_reason = f"校验修复生成失败：{repair_err}"
                    return finalize("failed", "failed")

                truncated = bool(repaired_ev and repaired_ev.done_reason == "length")
                answer_text, raw_cites, insufficient_evidence, missing_info = render_payload_to_markdown(
                    reqs["task_type"], repaired_obj
                )
                structured_dict = repaired_obj.model_dump()
                transition("validating_result")
                validation = self._run_validation(
                    execute_tool_step=execute_tool_step,
                    answer_text=answer_text,
                    raw_cites=raw_cites,
                    available_chunk_ids=available_chunk_ids,
                    chunk_doc_map=chunk_doc_map,
                    insufficient_evidence=insufficient_evidence,
                    truncated=truncated,
                    reqs=reqs,
                    structured_dict=structured_dict,
                )

            if not validation.passed:
                failure_reason = "结果未通过校验（有界修复后仍存在问题）：" + "；".join(validation.issues)
                return finalize("failed", "failed")

            final_status = "insufficient_evidence" if insufficient_evidence else "completed"
            final_state: AgentState = "insufficient_evidence" if insufficient_evidence else "completed"

            # 6. SAFE MARKDOWN EXPORT
            if should_export:
                ev_list = build_evidence_list(validation.valid_citations)
                export_artifact, export_err = self._run_export(
                    execute_tool_step=execute_tool_step,
                    transition=transition,
                    task_id=task.task_id,
                    query=query,
                    task_type=reqs["task_type"],
                    status=final_status,
                    answer=answer_text,
                    evidence=ev_list,
                    steps=steps,
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    model_calls=counters["model_calls"],
                    export_filename=export_filename,
                )
                if export_err:
                    failure_reason = export_err
                    return finalize("failed", "failed")

            return finalize(final_status, final_state)

        except _TaskCancelledError as exc:
            failure_reason = str(exc)
            record_event(
                RunEvent(
                    task_id=task.task_id,
                    stage="cancelled",
                    model_id=self.model.model_id,
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    error=failure_reason,
                )
            )
            if not answer_text:
                answer_text = "任务已由用户取消，后续模型与工具调用已立即停止。"
            return finalize("cancelled", "cancelled")

        except _BudgetExhaustedError as exc:
            failure_reason = str(exc)
            record_event(
                RunEvent(
                    task_id=task.task_id,
                    stage="budget_exhausted",
                    model_id=self.model.model_id,
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    error=failure_reason,
                )
            )
            if not answer_text:
                answer_text = f"任务因预算/步骤限制提前终止：{failure_reason}"
            return finalize("failed", "failed")

        except Exception as exc:
            failure_reason = f"未预期异常：{exc}"
            record_event(
                RunEvent(
                    task_id=task.task_id,
                    stage="agent_error",
                    model_id=self.model.model_id,
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    error=failure_reason,
                )
            )
            if not answer_text:
                answer_text = f"任务执行失败：{failure_reason}"
            return finalize("failed", "failed")

    def _create_and_validate_plan(
        self,
        *,
        query: str,
        reqs: dict[str, Any],
        scoped_doc_ids: list[str],
        task_budget: TaskBudget,
        call_model: Callable[..., tuple[Any, RunEvent]],
        transition: Callable[[AgentState], None],
        counters: dict[str, int],
    ) -> AgentPlan:
        docs = self.store.list_documents()
        if scoped_doc_ids:
            docs = [d for d in docs if d.doc_id in set(scoped_doc_ids)]
        doc_catalog = "\n".join(f"- {d.doc_id}: {d.title}" for d in docs[:30]) or "(资料库为空)"

        sys_prompt = (
            "你是课程资料学习助手的任务规划器。请严格输出紧凑的 JSON 计划。"
            "只能使用允许工具列表中的工具名，steps 控制在 3-5 步，每步 action 不超过 18 字；"
            "search_queries 给出 1-3 个简短精准检索词（多主题或跨天任务拆分为 2-3 个），不要输出多余解释。"
        )
        base_prompt = (
            f"用户任务：{query}\n"
            f"允许工具：{list(TOOL_ALLOWLIST)}\n"
            f"步骤上限：{min(task_budget.max_steps, 6)}\n"
            f"初步识别约束：task_type={reqs['task_type']}, expected_count={reqs['expected_count']}, "
            f"expected_days={reqs['expected_days']}, min_sources={reqs['min_sources']}\n"
            f"可选资料列表：\n{doc_catalog}\n\n"
            "请输出紧凑 AgentPlan JSON：\n"
            "- 单一事实问题给出 1 个聚焦检索词；跨文档比较、多天复习计划或包含多个概念的任务给出 2-3 个子主题检索词。\n"
            "- steps 仅列 3-4 个核心步骤（search_documents -> read_chunks -> validate_result -> export_markdown），"
            "每步 tool_name 严格取自允许工具列表，action 保持简短。"
        )

        last_err = ""
        attempts = 0
        max_attempts = 1 + (task_budget.max_retries_per_step if self.config.agent.enable_repair else 0)

        while attempts < max_attempts:
            attempts += 1
            prompt = base_prompt
            if last_err:
                transition("repairing")
                counters["repair_count"] += 1
                prompt = f"{base_prompt}\n\n上次计划未通过校验，请修复以下错误：\n{last_err}"
            try:
                plan, _ev = call_model(
                    prompt,
                    schema_model=AgentPlan,
                    system_prompt=sys_prompt,
                    stage="agent_plan" if attempts == 1 else "agent_plan_repair",
                    num_predict=768,
                )
            except (_TaskCancelledError, _BudgetExhaustedError):
                raise
            except Exception as exc:
                last_err = f"计划 JSON 解析失败：{exc}"
                continue

            transition("validating_plan")
            issues = self._validate_plan(plan, max_steps=task_budget.max_steps)
            if not issues:
                return plan
            last_err = "；".join(issues)

        raise RuntimeError(f"计划生成与校验失败（已达重试上限）：{last_err}")

    @staticmethod
    def _validate_plan(plan: AgentPlan, *, max_steps: int) -> list[str]:
        issues: list[str] = []
        if len(plan.steps) > max_steps:
            issues.append(f"计划步骤数 {len(plan.steps)} 超过上限 {max_steps}")
        for s in plan.steps:
            if s.tool_name not in TOOL_ALLOWLIST:
                issues.append(f"步骤 {s.step_index} 包含非白名单工具：{s.tool_name}")
        if not any(q.strip() for q in plan.search_queries):
            issues.append("search_queries 不能为空")
        return issues

    @staticmethod
    def _normalize_search_queries(original_query: str, planned_queries: list[str]) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for q in planned_queries:
            cleaned = q.strip()
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                result.append(cleaned)
        if not result:
            result.append(original_query.strip())
        return result

    def _decide_next_after_evidence(
        self,
        *,
        query: str,
        reqs: dict[str, Any],
        ranked_chunks: list[RetrievedChunk],
        executed_queries: list[str],
        can_search_more: bool,
        call_model: Callable[..., tuple[Any, RunEvent]],
    ) -> EvidenceDecisionPayload | None:
        previews: list[str] = []
        for idx, rc in enumerate(ranked_chunks, start=1):
            c = rc.chunk
            snippet = c.text.replace("\n", " ").strip()[:200]
            previews.append(
                f"[{idx}] chunk_id={c.chunk_id} | 文档={c.doc_title} | 位置={c.location} | 相似度={rc.score:.3f}\n"
                f"    摘要：{snippet}"
            )
        sys_prompt = (
            "你是课程资料学习助手的证据审查器。请根据已检索片段摘要判断下一步动作，严格输出 JSON。"
            "规则：\n"
            "1. 只有当全部检索片段与用户问题的核心主题完全无关，或问题询问课程资料不可能包含的外部/私有/虚构信息（如具体教室座次、薪资、天气、虚构论文数据、奖学金名额）时，才输出 insufficient_evidence。\n"
            "2. 复习计划、练习题、复习提纲与跨文档比较属于基于讲义知识点自主归纳组织的任务：只要片段包含对应技术主题的知识内容（即使原文没有现成日程表或题目），必须输出 generate，切勿误判为 insufficient_evidence。\n"
            "3. 若资料主题相关但明显遗漏了用户要求的某一关键概念、某一份讲义或某一天的复习主题，且允许补充检索，输出 search_more 并给出精准的 next_query。\n"
            "4. 若已有片段已覆盖回答所需主题知识，直接输出 generate。"
        )
        prompt = (
            f"用户任务：{query}\n"
            f"任务类型：{reqs['task_type']} | 最少来源数：{reqs['min_sources']}\n"
            f"已执行检索：{executed_queries}\n"
            f"是否允许补充检索（search_more）：{can_search_more}\n\n"
            f"当前检索到的候选片段：\n" + "\n".join(previews) + "\n\n"
            "请输出 EvidenceDecisionPayload JSON。"
        )
        try:
            decision, _ev = call_model(
                prompt,
                schema_model=EvidenceDecisionPayload,
                system_prompt=sys_prompt,
                stage="agent_check_evidence",
                num_predict=384,
            )
            return decision
        except (_TaskCancelledError, _BudgetExhaustedError):
            raise
        except Exception:
            # If the auxiliary decision call fails to parse, fall back gracefully to generation
            return None

    def _generate_with_schema(
        self,
        *,
        query: str,
        reqs: dict[str, Any],
        selected_chunks: list[RetrievedChunk],
        read_full_chunks: dict[str, str],
        feedback: str | None,
        call_model: Callable[..., tuple[Any, RunEvent]],
    ) -> tuple[BaseModel | None, RunEvent | None, str | None]:
        task_type: TaskCategory = reqs["task_type"]
        schema_map: dict[TaskCategory, type[BaseModel]] = {
            "factual_qa": GroundedAnswerPayload,
            "general_study": GroundedAnswerPayload,
            "cross_doc_compare": CrossDocComparePayload,
            "review_outline": ReviewOutlinePayload,
            "quiz_generation": QuizGenerationPayload,
            "constrained_plan": StudyPlanPayload,
        }
        schema_model = schema_map.get(task_type, GroundedAnswerPayload)

        # Keep total prompt well within num_ctx=4096
        max_total_chars = 3400
        per_chunk_limit = min(
            self.config.agent.max_chunk_chars_in_prompt,
            max(280, max_total_chars // max(len(selected_chunks), 1)),
        )
        valid_ids: list[str] = []
        evidence_blocks: list[str] = []
        for idx, rc in enumerate(selected_chunks, start=1):
            c = rc.chunk
            valid_ids.append(c.chunk_id)
            text = read_full_chunks.get(c.chunk_id, c.text)[:per_chunk_limit]
            evidence_blocks.append(
                f"[证据{idx}] chunk_id={c.chunk_id} | doc_id={c.doc_id} | 文档={c.doc_title} | 位置={c.location} | 相似度={rc.score:.3f}\n"
                f"{text}"
            )

        constraint_lines = [
            f"- 仅依据上方提供的证据片段作答，严禁编造资料中未提及的事实、公式或数据。",
            f"- 所有 cited_chunk_ids 只能从可用 chunk_id 列表中精确选取（不要加方括号）：{valid_ids}",
            "- 若证据不足以回答用户问题，必须将 insufficient_evidence 设为 true，并填写 missing_info。",
        ]
        if task_type == "quiz_generation":
            cnt = reqs.get("expected_count")
            if cnt:
                constraint_lines.append(f"- 必须严格生成恰好 {cnt} 道练习题（items 数组长度必须等于 {cnt}）。")
            constraint_lines.append("- 每道题必须包含清晰题干（question）、准确答案（answer）、简明解析（explanation）及该题依据的 cited_chunk_ids。")
        elif task_type == "constrained_plan":
            days = reqs.get("expected_days")
            if days:
                constraint_lines.append(f"- 必须严格生成恰好 {days} 天计划（days 数组长度必须等于 {days}，day 从 1 到 {days}）。")
            constraint_lines.append("- 每天必须包含学习主题（topic）、学习要点（study_points）、自测任务（self_check_tasks）及 cited_chunk_ids。")
        elif task_type == "cross_doc_compare":
            constraint_lines.append("- 需给出总体总结（summary）和多个结构化对比维度（dimensions），每个维度附 cited_chunk_ids。")
            if reqs.get("min_sources", 1) > 1:
                constraint_lines.append(f"- 请综合引用至少 {reqs['min_sources']} 份不同 doc_id 的讲义证据。")
        elif task_type == "review_outline":
            constraint_lines.append("- 需给出清晰的分章节复习提纲（sections），每节含要点列表（key_points）与 cited_chunk_ids。")
        else:
            constraint_lines.append("- 在 answer 中给出简洁准确的中文回答，并在关键结论后标注 [chunk_id]。")

        prompt = (
            f"用户任务：{query}\n\n"
            f"可用 chunk_id 列表：{valid_ids}\n\n"
            f"已读取的课程资料证据：\n" + "\n\n".join(evidence_blocks) + "\n\n"
            "输出要求：\n" + "\n".join(constraint_lines)
        )
        if feedback:
            prompt = f"{prompt}\n\n【修复反馈】\n{feedback}"

        sys_prompt = (
            "你是严谨的中文课程资料学习智能体。请完全基于已读取证据生成结构化中文成果，"
            "严格遵守 JSON Schema 与所有数量、来源引用约束，表述精炼以防长度截断，不输出任何思考过程。"
        )
        try:
            parsed, ev = call_model(
                prompt,
                schema_model=schema_model,
                system_prompt=sys_prompt,
                stage="agent_repair" if feedback else "agent_generate",
                num_predict=self.config.agent.generation_num_predict,
            )
            return parsed, ev, None
        except (_TaskCancelledError, _BudgetExhaustedError):
            raise
        except Exception as exc:
            return None, None, str(exc)

    @staticmethod
    def _run_validation(
        *,
        execute_tool_step: Callable[..., tuple[ToolExecutionResult, Step]],
        answer_text: str,
        raw_cites: list[str],
        available_chunk_ids: list[str],
        chunk_doc_map: dict[str, str],
        insufficient_evidence: bool,
        truncated: bool,
        reqs: dict[str, Any],
        structured_dict: dict[str, Any] | None,
    ) -> ValidationReport:
        res, _step = execute_tool_step(
            "validate_result",
            {
                "answer": answer_text,
                "cited_chunk_ids": raw_cites,
                "available_chunk_ids": available_chunk_ids,
                "chunk_doc_map": chunk_doc_map,
                "insufficient_evidence": insufficient_evidence,
                "truncated": truncated,
                "task_type": reqs["task_type"],
                "require_citations": reqs["require_citations"],
                "expected_count": reqs["expected_count"],
                "expected_days": reqs["expected_days"],
                "min_sources": reqs["min_sources"],
                "structured_output": structured_dict,
            },
            allow_retry=False,
        )
        if res.ok and "report" in res.data:
            return res.data["report"]
        return ValidationReport(passed=False, issues=[res.error or "validate_result 工具调用失败"])

    def _run_export(
        self,
        *,
        execute_tool_step: Callable[..., tuple[ToolExecutionResult, Step]],
        transition: Callable[[AgentState], None],
        task_id: str,
        query: str,
        task_type: str,
        status: str,
        answer: str,
        evidence: list[Evidence],
        steps: list[Step],
        latency_ms: float,
        model_calls: int,
        export_filename: str | None,
    ) -> tuple[ExportArtifact | None, str | None]:
        transition("exporting")
        md_content = build_export_markdown(
            task_id=task_id,
            query=query,
            task_type=task_type,
            status=status,
            model_id=self.model.model_id,
            answer=answer,
            evidence=evidence,
            steps=steps,
            latency_ms=latency_ms,
            model_calls=model_calls,
            cloud_calls=0,
            cost_cny=0.0,
        )
        args: dict[str, Any] = {"task_id": task_id, "content": md_content}
        if export_filename is not None:
            args["filename"] = export_filename
        res, _step = execute_tool_step("export_markdown", args, allow_retry=False)
        if res.ok and "artifact" in res.data:
            return res.data["artifact"], None
        return None, res.error or "Markdown 导出失败"

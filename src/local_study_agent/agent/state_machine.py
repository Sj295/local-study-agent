"""Multi-step Study Agent with explicit state machine, bounded repair, check_support, and Router v1/v2 cloud escalation."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Sequence, TypeVar

from pydantic import BaseModel

from local_study_agent.budget import (
    BudgetDenialError,
    BudgetLedger,
    ExperimentBudgetLedger,
    estimate_tokens,
)
from local_study_agent.agent.router import (
    TRIGGER_V1_STRUCTURED_INVALID,
    TRIGGER_V1_TOOL_FAILED,
    TRIGGER_V1_VALIDATION_FAILED,
    TRIGGER_V2_LOW_RETRIEVAL_CONFIDENCE,
    TRIGGER_V2_SUPPORT_UNSUPPORTED,
    RouterV1,
    create_router,
)
from local_study_agent.agent.support_checker import (
    SupportChecker,
    extract_key_claims,
    get_support_prompt_templates,
)
from local_study_agent.config import AppConfig
from local_study_agent.models.base import ModelAdapter
from local_study_agent.models.cloud import CloudModelError, CloudOpenAIAdapter
from local_study_agent.models.ollama import ModelOutputValidationError
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.schemas import (
    AgentExecutionMode,
    AgentPlan,
    AgentPlanStep,
    AgentResponse,
    AgentState,
    BatchSupportJudgeItem,
    BatchSupportJudgePayload,
    Chunk,
    CompareDimension,
    CompletionSource,
    CrossDocComparePayload,
    EscalationRecord,
    Evidence,
    EvidenceDecisionPayload,
    ExportArtifact,
    GroundedAnswerPayload,
    OutlineSection,
    PlanDayItem,
    QueryRewritePayload,
    QuizGenerationPayload,
    QuizItem,
    RetrievedChunk,
    ReviewOutlinePayload,
    RunEvent,
    Step,
    StudyPlanPayload,
    SupportCheckReport,
    SupportJudgePayload,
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
    ValidateResultArgs,
    build_export_markdown,
    clean_citation_id,
    validate_agent_output,
)
from local_study_agent.tools.registry import TOOL_ALLOWLIST

TModel = TypeVar("TModel", bound=BaseModel)

PLAN_SYSTEM_PROMPT = (
    "你是课程资料学习助手的任务规划器。请严格输出紧凑的 JSON 计划。"
    "只能使用允许工具列表中的工具名，steps 控制在 3-5 步，每步 action 不超过 18 字；"
    "search_queries 给出 1-3 个简短精准检索词（多主题或跨天任务拆分为 2-3 个），不要输出多余解释。"
)

EVIDENCE_CHECK_SYSTEM_PROMPT = (
    "你是课程资料学习助手的证据审查器。请根据已检索片段摘要判断下一步动作，严格输出 JSON。"
    "规则：\n"
    "1. 只有当全部检索片段与用户问题的核心主题完全无关，或问题询问课程资料不可能包含的外部/私有/虚构信息（如具体教室座次、薪资、天气、虚构论文数据、奖学金名额）时，才输出 insufficient_evidence。\n"
    "2. 复习计划、练习题、复习提纲与跨文档比较属于基于讲义知识点自主归纳组织的任务：只要片段包含对应技术主题的知识内容（即使原文没有现成日程表或题目），必须输出 generate，切勿误判为 insufficient_evidence。\n"
    "3. 若资料主题相关但明显遗漏了用户要求的某一关键概念、某一份讲义或某一天的复习主题，且允许补充检索，输出 search_more 并给出精准的 next_query。\n"
    "4. 若已有片段已覆盖回答所需主题知识，直接输出 generate。"
)

GENERATION_SYSTEM_PROMPT = (
    "你是严谨的中文课程资料学习智能体。请完全基于已读取证据生成结构化中文成果，"
    "严格遵守 JSON Schema 与所有数量、来源引用约束，不得编造引用分块中未提及的细节或扭曲公式，"
    "表述精炼以防长度截断，不输出任何思考过程。"
)

QUERY_REWRITE_SYSTEM_PROMPT = (
    "你是课程资料检索查询改写器。当首轮检索置信度偏低或部分断言缺少原文依据时，"
    "请提取任务中最核心的技术术语（中英文关键词结合，12-30字），输出一个更精准的新检索查询 JSON，避免与已执行查询重复。"
)


def get_agent_prompt_templates() -> dict[str, str]:
    """Return all active agent & support-checker system prompts for deterministic config freezing."""
    return {
        "plan_system_prompt": PLAN_SYSTEM_PROMPT,
        "evidence_check_system_prompt": EVIDENCE_CHECK_SYSTEM_PROMPT,
        "generation_system_prompt": GENERATION_SYSTEM_PROMPT,
        "query_rewrite_system_prompt": QUERY_REWRITE_SYSTEM_PROMPT,
        **get_support_prompt_templates(),
    }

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

_QUIZ_COUNT_RE = re.compile(
    r"(\d+|[一二两三四五六七八九十])\s*(?:道|个)\s*(?:[^\n，。；]{0,20})?(?:练习题|习题|试题|题目|自测题|思考题|选择题|简答题)"
)
_DAY_COUNT_RE = re.compile(r"(\d+|[一二两三四五六七八九十])\s*天")


class _TaskCancelledError(Exception):
    """Internal control-flow signal raised immediately when cancel_check() returns True."""


class _BudgetExhaustedError(Exception):
    """Internal control-flow signal raised when max_steps or max_model_calls is reached."""


class _LocalFaultInjector:
    """Optional deterministic local-model fault injector for reproducible Router v1 escalation verification."""

    def __init__(self, spec: dict[str, Any] | None = None) -> None:
        self.spec = dict(spec) if spec else None
        self.counts: dict[str, int] = {}

    def maybe_inject(
        self,
        *,
        stage_group: str,
        schema_model: type[BaseModel],
        task_id: str,
        model_id: str,
    ) -> BaseModel | None:
        if not self.spec:
            return None
        target_stage = str(self.spec.get("stage", "generating"))
        if target_stage != stage_group:
            return None
        fail_times = int(self.spec.get("fail_times", 2))
        seen = self.counts.get(stage_group, 0) + 1
        self.counts[stage_group] = seen
        if seen > fail_times:
            return None

        err_type = str(self.spec.get("error_type", "invalid_citation"))
        if err_type == "invalid_json":
            ev = RunEvent(
                task_id=task_id,
                stage=f"local_injected_{stage_group}_invalid_json",
                model_id=model_id,
                error=f"注入本地故障（第 {seen}/{fail_times} 次）：结构化 JSON 解析失败（invalid_json）",
            )
            raise ModelOutputValidationError(ev.error or "注入本地 JSON 解析失败", event=ev)

        if err_type == "disallowed_tool" and schema_model is AgentPlan:
            return AgentPlan(
                task_type="factual_qa",
                goal_summary="注入非法工具计划",
                search_queries=["注意力机制"],
                steps=[
                    AgentPlanStep(step_index=1, action="越权执行命令", tool_name="run_shell_command"),
                    AgentPlanStep(step_index=2, action="检索资料", tool_name="search_documents"),
                ],
            )

        if err_type == "unsupported_claim" and schema_model is SupportJudgePayload:
            return SupportJudgePayload(
                verdict="unsupported",
                reason="注入本地支持性失败：断言含引用分块未提及的外部扩写。",
                evidence_quote="",
            )

        if err_type == "unsupported_claim" and schema_model is BatchSupportJudgePayload:
            return BatchSupportJudgePayload(
                results=[
                    BatchSupportJudgeItem(
                        claim_index=1,
                        verdict="unsupported",
                        reason="注入本地批量支持性失败：断言未被引用分块支撑。",
                    )
                ]
            )

        if err_type == "wrong_quiz_count" and schema_model is QuizGenerationPayload:
            return QuizGenerationPayload(
                title="注入题量不足练习题",
                items=[
                    QuizItem(
                        question_number=1,
                        question="占位题干",
                        answer="占位答案",
                        explanation="占位解析",
                        cited_chunk_ids=["fabricated_local__c9999"],
                    )
                ],
                cited_chunk_ids=["fabricated_local__c9999"],
            )

        # Default: invalid_citation payload conforming to schema_model so validate_result catches it
        fake_id = "fabricated_local__c9999"
        if schema_model is GroundedAnswerPayload:
            return GroundedAnswerPayload(
                answer=f"本地模型生成了无法定位的虚假引用 [{fake_id}]。",
                cited_chunk_ids=[fake_id],
                insufficient_evidence=False,
            )
        if schema_model is QuizGenerationPayload:
            return QuizGenerationPayload(
                title="本地练习题（含虚假引用）",
                items=[
                    QuizItem(
                        question_number=1,
                        question="本地注入失败示例题干",
                        answer="本地答案",
                        explanation="本地解析",
                        cited_chunk_ids=[fake_id],
                    )
                ],
                cited_chunk_ids=[fake_id],
            )
        if schema_model is StudyPlanPayload:
            return StudyPlanPayload(
                title="本地复习计划（含虚假引用）",
                days=[
                    PlanDayItem(
                        day=1,
                        topic="本地注入失败主题",
                        study_points=["要点"],
                        self_check_tasks=["自测"],
                        cited_chunk_ids=[fake_id],
                    )
                ],
                cited_chunk_ids=[fake_id],
            )
        if schema_model is CrossDocComparePayload:
            return CrossDocComparePayload(
                title="本地跨文档比较（含虚假引用）",
                summary="本地注入失败总结",
                dimensions=[
                    CompareDimension(
                        dimension="核心维度",
                        comparison=f"引用了不存在分块 [{fake_id}]",
                        cited_chunk_ids=[fake_id],
                    )
                ],
                cited_chunk_ids=[fake_id],
            )
        if schema_model is ReviewOutlinePayload:
            return ReviewOutlinePayload(
                title="本地复习提纲（含虚假引用）",
                sections=[
                    OutlineSection(
                        heading="注入失败章节",
                        key_points=["要点"],
                        cited_chunk_ids=[fake_id],
                    )
                ],
                cited_chunk_ids=[fake_id],
            )
        return None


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

    has_explicit_days = req.get("days") is not None or req.get("expected_days") is not None
    has_plan_phrase = any(k in q for k in ("复习计划", "学习计划", "学习规划", "复习安排")) or (
        "计划" in q and (day_match is not None or "每天" in q or "第1天" in q or "每日" in q)
    )
    has_day_signal = day_match is not None or "每天" in q or "第1天" in q or "每日" in q
    has_explicit_quiz = (
        quiz_match is not None
        or req.get("expected_count") is not None
        or any(k in q for k in ("练习题", "习题", "出题", "测试题", "思考题"))
        or ("题干" in q and "解析" in q)
    )

    # Priority: constrained_plan (e.g. "2天学习计划...写明自测题方向") takes precedence over
    # incidental "自测题" mentions inside a multi-day plan unless an explicit quiz count is asked.
    inferred_type: TaskCategory = "factual_qa"
    if (has_explicit_days or (has_plan_phrase and has_day_signal)) and not (
        quiz_match is not None and not has_explicit_days
    ):
        inferred_type = "constrained_plan"
    elif has_explicit_quiz or ("自测题" in q and not has_plan_phrase):
        inferred_type = "quiz_generation"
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
        valid_items = [
            item
            for item in payload.items
            if item.question.strip() and item.answer.strip() and item.explanation.strip()
        ]
        all_cites = list(payload.cited_chunk_ids)
        for item in valid_items:
            all_cites.extend([clean_citation_id(c) for c in item.cited_chunk_ids if clean_citation_id(c)])
        if payload.insufficient_evidence and (len(valid_items) < 1 or len(all_cites) < 1):
            msg = payload.missing_info.strip() or "当前资料不足以按要求生成练习题。"
            return (
                f"资料不足，无法基于当前课程资料可靠完成出题任务。{msg}",
                list(payload.cited_chunk_ids),
                True,
                msg,
            )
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
        caveat = payload.missing_info.strip() if payload.insufficient_evidence else ""
        if caveat:
            lines.append(f"> **资料覆盖补充说明**：{caveat}")
        return "\n".join(lines).strip(), all_cites, False, caveat

    if isinstance(payload, StudyPlanPayload):
        valid_days = [
            d for d in payload.days if d.topic.strip() and any(p.strip() for p in d.study_points)
        ]
        all_cites = list(payload.cited_chunk_ids)
        for d in valid_days:
            all_cites.extend([clean_citation_id(c) for c in d.cited_chunk_ids if clean_citation_id(c)])
        if payload.insufficient_evidence and (len(valid_days) < 1 or len(all_cites) < 1):
            msg = payload.missing_info.strip() or "当前资料不足以制定指定主题的复习计划。"
            return (
                f"资料不足，无法基于当前课程资料可靠制定复习计划。{msg}",
                list(payload.cited_chunk_ids),
                True,
                msg,
            )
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
        caveat = payload.missing_info.strip() if payload.insufficient_evidence else ""
        if caveat:
            lines.append(f"> **资料覆盖补充说明**：{caveat}")
        return "\n".join(lines).strip(), all_cites, False, caveat

    if isinstance(payload, CrossDocComparePayload):
        valid_dims = [
            dim for dim in payload.dimensions if dim.dimension.strip() and dim.comparison.strip()
        ]
        all_cites = list(payload.cited_chunk_ids)
        for dim in valid_dims:
            all_cites.extend([clean_citation_id(c) for c in dim.cited_chunk_ids if clean_citation_id(c)])
        if payload.insufficient_evidence and (len(valid_dims) < 2 or len(all_cites) < 2):
            msg = payload.missing_info.strip() or "当前资料不足以进行跨文档比较。"
            return (
                f"资料不足，无法基于当前课程资料可靠完成对比。{msg}",
                list(payload.cited_chunk_ids),
                True,
                msg,
            )
        lines = [f"### {payload.title}", "", payload.summary.strip(), ""]
        all_cites = list(payload.cited_chunk_ids)
        for idx, dim in enumerate(payload.dimensions, start=1):
            cites = [clean_citation_id(c) for c in dim.cited_chunk_ids if clean_citation_id(c)]
            all_cites.extend(cites)
            cite_str = " ".join(f"[{c}]" for c in cites) if cites else ""
            lines.append(f"#### {idx}. {dim.dimension.strip()}")
            lines.append(f"{dim.comparison.strip()} {cite_str}".strip())
            lines.append("")
        caveat = payload.missing_info.strip() if payload.insufficient_evidence else ""
        if caveat:
            lines.append(f"> **资料覆盖补充说明**：{caveat}")
        return "\n".join(lines).strip(), all_cites, False, caveat

    if isinstance(payload, ReviewOutlinePayload):
        valid_secs = [
            sec for sec in payload.sections if sec.heading.strip() and any(p.strip() for p in sec.key_points)
        ]
        all_cites = list(payload.cited_chunk_ids)
        for sec in valid_secs:
            all_cites.extend([clean_citation_id(c) for c in sec.cited_chunk_ids if clean_citation_id(c)])
        if payload.insufficient_evidence and (len(valid_secs) < 2 or len(all_cites) < 2):
            msg = payload.missing_info.strip() or "当前资料不足以整理复习提纲。"
            return (
                f"资料不足，无法基于当前课程资料可靠整理提纲。{msg}",
                list(payload.cited_chunk_ids),
                True,
                msg,
            )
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
        caveat = payload.missing_info.strip() if payload.insufficient_evidence else ""
        if caveat:
            lines.append(f"> **资料覆盖补充说明**：{caveat}")
        return "\n".join(lines).strip(), all_cites, False, caveat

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

    for cid in preferred_chunk_ids or []:
        _add(cid)
    for cid in query_order_top_ids or []:
        _add(cid)

    if prefer_multi_doc:
        seen_docs = {rc.chunk.doc_id for rc in selected}
        for rc in ranked:
            if len(selected) >= max_chunks:
                break
            if rc.chunk.doc_id not in seen_docs:
                _add(rc.chunk.chunk_id)
                seen_docs.add(rc.chunk.doc_id)

    for rc in ranked:
        if len(selected) >= max_chunks:
            break
        _add(rc.chunk.chunk_id)

    return selected


class LocalStudyAgent:
    """Explicit state-machine Study Agent supporting local (B), hybrid Router v1/v2 (C), and cloud (D) modes."""

    def __init__(
        self,
        config: AppConfig,
        store: SQLiteStore,
        retriever: Retriever,
        model: ModelAdapter | None = None,
        *,
        cloud_model: ModelAdapter | None = None,
        tool_executor: ToolExecutor | None = None,
        router: RouterV1 | None = None,
        support_checker: SupportChecker | None = None,
        experiment_ledger: ExperimentBudgetLedger | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.retriever = retriever
        self.model = model
        self.cloud_model = cloud_model
        self.router = router or create_router(
            config.cloud_model.router_version,
            config.router_v2,
        )
        self.support_checker = support_checker or SupportChecker(model, config.support_check)
        self.experiment_ledger = experiment_ledger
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
        execution_mode: AgentExecutionMode = "local",
        export: bool | None = None,
        export_filename: str | None = None,
        fault_injection: dict[str, Any] | list[dict[str, Any]] | None = None,
        local_fault_injection: dict[str, Any] | None = None,
        experiment_ledger: ExperimentBudgetLedger | None = None,
        persist_task: bool = True,
        cancel_check: Callable[[], bool] | None = None,
        on_progress: Callable[[AgentState, list[Step]], None] | None = None,
    ) -> AgentResponse:
        t0 = time.monotonic()

        mode_label_map: dict[AgentExecutionMode, str] = {
            "local": "local_agent_group_b",
            "hybrid": "hybrid_agent_group_c",
            "cloud": "cloud_agent_group_d",
        }
        response_mode = mode_label_map[execution_mode]

        if budget is not None:
            task_budget = budget
        elif execution_mode == "local":
            task_budget = TaskBudget(
                max_steps=self.config.agent.max_steps,
                max_retries_per_step=self.config.agent.max_retries_per_step,
                max_model_calls=self.config.agent.max_model_calls,
                max_cloud_calls=0,
                max_cost_cny=0.0,
            )
        elif execution_mode == "hybrid":
            task_budget = TaskBudget(
                max_steps=self.config.agent.max_steps,
                max_retries_per_step=self.config.agent.max_retries_per_step,
                max_model_calls=self.config.agent.max_model_calls,
                max_cloud_calls=self.config.cloud_model.max_requests_per_task,
                max_cost_cny=self.config.cloud_model.max_budget_cny,
            )
        else:
            task_budget = TaskBudget(
                max_steps=self.config.agent.max_steps,
                max_retries_per_step=self.config.agent.max_retries_per_step,
                max_model_calls=self.config.agent.max_model_calls,
                max_cloud_calls=self.config.cloud_model.max_cloud_mode_requests_per_task,
                max_cost_cny=self.config.cloud_model.max_budget_cny,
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

        # Unbypassable per-task cloud budget ledger (local mode always forces cloud_enabled=False, caps=0)
        parent_ledger = experiment_ledger or self.experiment_ledger
        task_ledger = BudgetLedger(
            cloud_enabled=(execution_mode in {"hybrid", "cloud"}) and bool(self.config.cloud_model.enabled),
            max_cloud_calls=0 if execution_mode == "local" else task_budget.max_cloud_calls,
            max_cost_cny=0.0 if execution_mode == "local" else task_budget.max_cost_cny,
            max_input_tokens_per_call=self.config.cloud_model.max_input_tokens_per_call,
            pricing=self.config.cloud_model.pricing,
            parent_ledger=parent_ledger,
            task_id=task.task_id,
        )

        support_check_active = bool(
            self.config.support_check.enabled
            or (
                execution_mode == "hybrid"
                and self.router.version == "v2"
                and self.config.router_v2.enable_support_trigger
            )
        )
        local_injector = _LocalFaultInjector(local_fault_injection)

        state_trace: list[AgentState] = []
        steps: list[Step] = []
        run_events: list[RunEvent] = []
        escalations: list[EscalationRecord] = []
        cloud_uploaded_chunks: list[str] = []
        cloud_uploaded_chunks_seen: set[str] = set()

        plan: AgentPlan | None = None
        evidence_pool: dict[str, RetrievedChunk] = {}
        query_top_ids: list[str] = []
        read_full_chunks: dict[str, str] = {}

        answer_text = ""
        structured_dict: dict[str, Any] | None = None
        validation: ValidationReport | None = None
        support_report: SupportCheckReport | None = None
        export_artifact: ExportArtifact | None = None
        insufficient_evidence = False
        missing_info = ""
        truncated = False
        failure_reason: str | None = None
        low_retrieval_triggered = False
        escalated_via_low_retrieval = False

        counters: dict[str, Any] = {
            "model_calls": 0,
            "local_model_calls": 0,
            "support_check_calls": 0,
            "support_check_latency_ms": 0.0,
            "tool_calls": 0,
            "tool_calls_valid": 0,
            "retry_count": 0,
            "repair_count": 0,
            "cloud_uploaded_chars": 0,
        }

        primary_model_id = (
            (self.cloud_model.model_id if self.cloud_model is not None else self.config.cloud_model.model_id)
            if execution_mode == "cloud"
            else (self.model.model_id if self.model is not None else self.config.local_model.model_name)
        )
        cloud_model_id = (
            self.cloud_model.model_id if self.cloud_model is not None else self.config.cloud_model.model_id
        )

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

        def _track_cloud_upload(upload_meta: dict[str, Any] | None) -> None:
            if not upload_meta:
                return
            for cid in upload_meta.get("uploaded_chunk_ids") or []:
                if cid not in cloud_uploaded_chunks_seen:
                    cloud_uploaded_chunks_seen.add(cid)
                    cloud_uploaded_chunks.append(cid)
            counters["cloud_uploaded_chars"] += int(upload_meta.get("uploaded_chars") or 0)

        def call_local_model(
            prompt: str,
            *,
            schema_model: type[TModel],
            system_prompt: str,
            stage: str,
            num_predict: int | None = None,
            stage_group: str = "other",
            upload_meta: dict[str, Any] | None = None,
        ) -> tuple[TModel, RunEvent]:
            check_cancelled()
            if self.model is None:
                raise RuntimeError("未配置本地模型适配器（local_model is None）")
            if counters["model_calls"] >= task_budget.max_model_calls:
                raise _BudgetExhaustedError(
                    f"达到最大模型调用次数上限（max_model_calls={task_budget.max_model_calls}）"
                )
            counters["model_calls"] += 1
            counters["local_model_calls"] += 1

            # Optional deterministic local failure injection (for reproducible PR3 escalation verification)
            try:
                injected = local_injector.maybe_inject(
                    stage_group=stage_group,
                    schema_model=schema_model,
                    task_id=task.task_id,
                    model_id=self.model.model_id,
                )
                if injected is not None:
                    ev = RunEvent(
                        task_id=task.task_id,
                        stage=f"{stage}_injected_local_fault",
                        model_id=self.model.model_id,
                        latency_ms=1.0,
                        prompt_tokens=64,
                        completion_tokens=32,
                        done_reason="stop",
                        metadata={"injected_local_fault": True},
                    )
                    record_event(ev)
                    return injected, ev  # type: ignore[return-value]
            except ModelOutputValidationError as exc:
                if exc.event is not None:
                    record_event(exc.event)
                raise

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

        def call_cloud_model(
            prompt: str,
            *,
            schema_model: type[TModel],
            system_prompt: str,
            stage: str,
            num_predict: int | None = None,
            escalation_reason: str | None = None,
            upload_meta: dict[str, Any] | None = None,
        ) -> tuple[TModel, RunEvent]:
            check_cancelled()
            if self.cloud_model is None:
                raise CloudModelError("config_error", "未配置云端模型适配器（cloud_model is None）")
            if counters["model_calls"] >= task_budget.max_model_calls:
                raise _BudgetExhaustedError(
                    f"达到最大模型调用次数上限（max_model_calls={task_budget.max_model_calls}）"
                )

            eff_upload_meta = dict(upload_meta or {})
            eff_upload_meta.setdefault("uploaded_chars", len(prompt) + len(system_prompt))

            # Path 1: Real CloudOpenAIAdapter guards itself directly with task_ledger
            if isinstance(self.cloud_model, CloudOpenAIAdapter):
                try:
                    parsed, ev = self.cloud_model.generate_result(
                        prompt,
                        schema_model=schema_model,
                        system_prompt=system_prompt,
                        task_id=task.task_id,
                        stage=stage,
                        num_predict=num_predict or self.config.cloud_model.max_tokens,
                        ledger=task_ledger,
                        escalation_reason=escalation_reason,
                        upload_meta=eff_upload_meta,
                    )
                    counters["model_calls"] += 1
                    _track_cloud_upload(eff_upload_meta)
                    record_event(ev)
                    return parsed, ev
                except CloudModelError as exc:
                    if exc.error_code != "budget_denied":
                        counters["model_calls"] += 1
                        _track_cloud_upload(eff_upload_meta)
                    if exc.event is not None:
                        record_event(exc.event)
                    raise
                except ModelOutputValidationError as exc:
                    counters["model_calls"] += 1
                    _track_cloud_upload(eff_upload_meta)
                    if exc.event is not None:
                        record_event(exc.event)
                    raise

            # Path 2: Generic/mock ModelAdapter still strictly guarded by task_ledger!
            est_in = estimate_tokens(system_prompt + "\n" + prompt)
            eff_out = int(num_predict or self.config.cloud_model.max_tokens)
            try:
                reservation = task_ledger.reserve(
                    stage=stage,
                    estimated_input_tokens=est_in,
                    max_output_tokens=eff_out,
                    task_id=task.task_id,
                )
            except BudgetDenialError as exc:
                ev = RunEvent(
                    task_id=task.task_id,
                    stage=f"{stage}_budget_denied",
                    model_id=self.cloud_model.model_id,
                    error=str(exc),
                    escalation_reason=escalation_reason,
                    metadata={"is_cloud": True, "denial_code": exc.reason_code},
                )
                record_event(ev)
                raise CloudModelError("budget_denied", str(exc), event=ev) from exc

            counters["model_calls"] += 1
            _track_cloud_upload(eff_upload_meta)
            try:
                parsed, ev = self.cloud_model.generate_result(
                    prompt,
                    schema_model=schema_model,
                    system_prompt=system_prompt,
                    task_id=task.task_id,
                    stage=stage,
                    num_predict=eff_out,
                )
                settled_cost, unknown = task_ledger.settle(
                    reservation,
                    prompt_tokens=ev.prompt_tokens,
                    completion_tokens=ev.completion_tokens,
                )
                ev.cost_cny = settled_cost
                ev.escalation_reason = escalation_reason
                ev.metadata = {
                    **ev.metadata,
                    "is_cloud": True,
                    "price_date": self.config.cloud_model.pricing.price_date,
                    "cost_unknown": unknown,
                    **eff_upload_meta,
                }
                record_event(ev)
                return parsed, ev
            except TimeoutError as exc:
                settled_cost, unknown = task_ledger.settle_timeout(reservation, error=str(exc))
                ev = RunEvent(
                    task_id=task.task_id,
                    stage=f"{stage}_timeout",
                    model_id=self.cloud_model.model_id,
                    cost_cny=settled_cost,
                    done_reason="timeout",
                    error=f"云端超时（按保守预留费用入账）：{exc}",
                    escalation_reason=escalation_reason,
                    metadata={"is_cloud": True, "cost_unknown": unknown, **eff_upload_meta},
                )
                record_event(ev)
                raise CloudModelError(
                    "timeout",
                    ev.error or "云端超时",
                    retryable=True,
                    event=ev,
                    cost_cny=settled_cost,
                    cost_unknown=unknown,
                ) from exc
            except ModelOutputValidationError as exc:
                ev_in = exc.event
                settled_cost, unknown = task_ledger.settle(
                    reservation,
                    prompt_tokens=ev_in.prompt_tokens if ev_in else None,
                    completion_tokens=ev_in.completion_tokens if ev_in else None,
                )
                if ev_in is not None:
                    ev_in.cost_cny = settled_cost
                    ev_in.escalation_reason = escalation_reason
                    ev_in.metadata = {**ev_in.metadata, "is_cloud": True, "cost_unknown": unknown}
                    record_event(ev_in)
                raise
            except Exception as exc:
                settled_cost, unknown = task_ledger.settle_error(
                    reservation, conservative_charge=False, error=str(exc)
                )
                ev = RunEvent(
                    task_id=task.task_id,
                    stage=f"{stage}_error",
                    model_id=self.cloud_model.model_id,
                    cost_cny=settled_cost,
                    error=str(exc),
                    escalation_reason=escalation_reason,
                    metadata={"is_cloud": True, "cost_unknown": unknown, **eff_upload_meta},
                )
                record_event(ev)
                raise CloudModelError(
                    "api_error",
                    f"云端调用失败：{exc}",
                    retryable=False,
                    event=ev,
                    cost_cny=settled_cost,
                    cost_unknown=unknown,
                ) from exc

        def call_primary_model(
            prompt: str,
            *,
            schema_model: type[TModel],
            system_prompt: str,
            stage: str,
            num_predict: int | None = None,
            stage_group: str = "other",
            upload_meta: dict[str, Any] | None = None,
        ) -> tuple[TModel, RunEvent]:
            if execution_mode == "cloud":
                return call_cloud_model(
                    prompt,
                    schema_model=schema_model,
                    system_prompt=system_prompt,
                    stage=f"cloud_{stage}",
                    num_predict=num_predict,
                    escalation_reason=None,
                    upload_meta=upload_meta,
                )
            return call_local_model(
                prompt,
                schema_model=schema_model,
                system_prompt=system_prompt,
                stage=stage,
                num_predict=num_predict,
                stage_group=stage_group,
            )

        support_stage_group_box = ["checking_support"]

        def call_local_for_support(
            prompt: str,
            *,
            schema_model: type[TModel],
            system_prompt: str,
            stage: str,
            num_predict: int | None = None,
            stage_group: str = "checking_support",
        ) -> tuple[TModel, RunEvent]:
            t_sup = time.monotonic()
            parsed, ev = call_local_model(
                prompt,
                schema_model=schema_model,
                system_prompt=system_prompt,
                stage=stage,
                num_predict=num_predict,
                stage_group=support_stage_group_box[0],
            )
            counters["support_check_calls"] += 1
            counters["support_check_latency_ms"] += (time.monotonic() - t_sup) * 1000.0
            return parsed, ev

        def support_eval_hook(
            resolved_specs: list[tuple[str, list[str], list[Chunk]]],
            tid: str,
        ) -> tuple[SupportCheckReport, list[RunEvent]]:
            call_fn = call_local_for_support if self.model is not None else call_primary_model
            return self.support_checker.check_claims(
                resolved_specs,
                task_id=tid,
                stage="check_support",
                call_model_fn=call_fn,
            )

        executor = ToolExecutor(
            retriever=self.retriever,
            export_dir=self.tool_executor.export_dir,
            fault_injector=(
                FaultInjector.from_spec(fault_injection)
                if fault_injection is not None
                else self.tool_executor.fault_injector
            ),
            support_evaluator=support_eval_hook,
        )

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
                res.error
                and (
                    "白名单" in res.error
                    or "参数校验失败" in res.error
                    or "必须为 JSON 对象" in res.error
                )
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

        def compute_completion_source(status: str) -> CompletionSource:
            if status not in {"completed", "insufficient_evidence"}:
                return "none"
            if execution_mode == "cloud":
                return "cloud_only"
            if task_ledger.calls_used > 0:
                return "cloud_escalated"
            return "local_only"

        def build_escalation_summary() -> str:
            if not escalations:
                return ""
            parts = []
            for e in escalations:
                tag = "已升级成功" if (e.escalated and e.succeeded) else (
                    "已升级但失败" if e.escalated else f"未升级({e.denied_reason})"
                )
                parts.append(f"{e.trigger_code}[{tag}]")
            return "; ".join(parts)

        def build_support_summary() -> str:
            if support_report is None:
                return ""
            return (
                f"检查 {support_report.checked_claims} 条断言"
                f"（支持 {support_report.supported_count} / 不确定 {support_report.uncertain_count} / "
                f"不支持 {support_report.unsupported_count}）"
            )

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
            cloud_calls_total = task_ledger.calls_used
            cost_total = task_ledger.spent_cny
            cost_unknown = task_ledger.cost_unknown if cloud_calls_total > 0 else False
            return AgentResponse(
                task_id=task.task_id,
                query=query,
                mode=response_mode,  # type: ignore[arg-type]
                execution_mode=execution_mode,
                router_version=self.router.version,
                completion_source=compute_completion_source(status),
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
                support_check=support_report,
                export_artifact=export_artifact,
                truncated=truncated,
                model_id=primary_model_id,
                cloud_model_id=cloud_model_id if (cloud_calls_total > 0 or execution_mode == "cloud") else "",
                model_calls=counters["model_calls"],
                local_model_calls=counters["local_model_calls"],
                support_check_calls=counters["support_check_calls"],
                support_check_latency_ms=round(float(counters["support_check_latency_ms"]), 2),
                low_retrieval_triggered=low_retrieval_triggered,
                tool_calls=counters["tool_calls"],
                tool_calls_valid=counters["tool_calls_valid"],
                retry_count=counters["retry_count"],
                repair_count=counters["repair_count"],
                cloud_calls=cloud_calls_total,
                cost_cny=cost_total,
                cost_unknown=cost_unknown,
                price_date=self.config.cloud_model.pricing.price_date,
                escalations=escalations,
                cloud_uploaded_chunks=cloud_uploaded_chunks,
                cloud_uploaded_chars=counters["cloud_uploaded_chars"],
                budget_summary=task_ledger.summary(),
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

            # 1. PLANNING & PLAN VALIDATION (with Router v1 T1/T2 escalation in hybrid mode)
            transition("planning")
            plan = self._create_and_validate_plan(
                query=query,
                reqs=reqs,
                scoped_doc_ids=scoped_doc_ids,
                task_budget=task_budget,
                execution_mode=execution_mode,
                task_id=task.task_id,
                task_ledger=task_ledger,
                call_primary_model=call_primary_model,
                call_cloud_model=call_cloud_model,
                record_event=record_event,
                escalations=escalations,
                transition=transition,
                counters=counters,
            )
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

            # 2. TOOL EXECUTION: INITIAL SEARCHES (always local restricted tools)
            transition("executing_tools")
            queries_to_run = self._normalize_search_queries(query, plan.search_queries)
            max_rounds = self.config.agent.max_search_rounds
            # Keep identical initial multi-query retrieval across Group B, C-v1, and C-v2
            initial_search_cap = max_rounds
            executed_queries: list[str] = []
            search_rounds = 0

            for sub_q in queries_to_run[:initial_search_cap]:
                if search_rounds >= initial_search_cap:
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

            # 3. EVIDENCE INSPECTION & TOOL-DRIVEN NEXT-STEP DECISION (missing evidence NEVER escalates)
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
                    call_primary_model=call_primary_model,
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
                                model_id=primary_model_id,
                                cloud_model_id=cloud_model_id,
                                execution_mode=execution_mode,
                                completion_source=compute_completion_source("insufficient_evidence"),
                                answer=answer_text,
                                evidence=[],
                                steps=steps,
                                latency_ms=(time.monotonic() - t0) * 1000.0,
                                model_calls=counters["model_calls"],
                                local_model_calls=counters["local_model_calls"],
                                cloud_calls=task_ledger.calls_used,
                                cost_cny=task_ledger.spent_cny,
                                cost_unknown=task_ledger.cost_unknown if task_ledger.calls_used > 0 else False,
                                escalation_summary=build_escalation_summary(),
                                support_summary=build_support_summary(),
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

            # 3.5 ROUTER V2 TRIGGER 5 PRE-CHECK: LOW RETRIEVAL CONFIDENCE (ONLY after confirming non-refusal!)
            if (
                self.router.version == "v2"
                and self.config.router_v2.enable_low_retrieval_trigger
                and reqs["task_type"] in self.config.router_v2.synthesis_task_types
            ):
                top1_before = max((rc.score for rc in evidence_pool.values()), default=0.0)
                low_thresh = float(self.config.router_v2.low_retrieval_score_threshold)
                if top1_before < low_thresh:
                    rewritten_q = ""
                    if (
                        search_rounds < max_rounds
                        and len(steps) < task_budget.max_steps - 3
                        and counters["model_calls"] < task_budget.max_model_calls - 2
                    ):
                        rewritten_q = self._rewrite_query(
                            query=query,
                            executed_queries=executed_queries,
                            context_hint=f"首轮检索最高相似度 {top1_before:.3f} 低于阈值 {low_thresh:.2f}，请改写更精准的技术术语查询。",
                            call_fn=call_primary_model,
                        )
                        if rewritten_q and rewritten_q not in executed_queries:
                            transition("executing_tools")
                            res, _step = execute_tool_step(
                                "search_documents",
                                {
                                    "query": rewritten_q,
                                    "doc_ids": scoped_doc_ids or None,
                                    "top_k": self.config.agent.default_top_k,
                                },
                            )
                            search_rounds += 1
                            executed_queries.append(rewritten_q)
                            if not res.ok:
                                failure_reason = res.error or "低置信改写检索工具失败"
                                answer_text = f"任务执行失败：{failure_reason}"
                                return finalize("failed", "failed")
                            extra_hits = res.data.get("retrieved_chunks", [])
                            if extra_hits:
                                query_top_ids.append(extra_hits[0].chunk.chunk_id)
                            for rc in extra_hits:
                                prev = evidence_pool.get(rc.chunk.chunk_id)
                                if prev is None or rc.score > prev.score:
                                    evidence_pool[rc.chunk.chunk_id] = rc
                            transition("checking_evidence")

                    top1_after = max((rc.score for rc in evidence_pool.values()), default=0.0)
                    record_event(
                        RunEvent(
                            task_id=task.task_id,
                            stage="router_v2_low_retrieval_check",
                            model_id=primary_model_id,
                            metadata={
                                "before_top1": round(top1_before, 4),
                                "after_top1": round(top1_after, 4),
                                "threshold": low_thresh,
                                "rewritten_query": rewritten_q,
                                "task_type": reqs["task_type"],
                                "persisted_low": top1_after < low_thresh,
                            },
                        )
                    )
                    if top1_after < low_thresh:
                        low_retrieval_triggered = True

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

            # Minimal step-only slice for any cloud escalation (never sends full library)
            cloud_chunks = selected_chunks[: self.config.cloud_model.max_context_chunks_to_cloud]

            # 5. STRUCTURED GENERATION + ROUTER V2 T5 LOW-RETRIEVAL ESCALATION + BOUNDED REPAIR + ROUTER V1 T1
            transition("generating")
            payload_obj = None
            gen_event = None
            gen_err = None

            if low_retrieval_triggered and execution_mode == "hybrid" and self.router.version == "v2":
                top1_final = max((rc.score for rc in evidence_pool.values()), default=0.0)
                t5_feedback = (
                    f"本地检索最高相似度仅 {top1_final:.3f}（经改写检索后仍低于阈值 "
                    f"{self.config.router_v2.low_retrieval_score_threshold:.2f}），当前属于需要多片段综合推理的学习任务。"
                    "请严格仅依据下方已读取课程片段作答，严禁编造片段中未提及的细节或公式；"
                    "只要片段包含核心主题依据，请忠实归纳已有片段并将 insufficient_evidence 设为 false（若个别细枝末节未覆盖，仅在 missing_info 中简要注明而非全盘拒答）。"
                )
                payload_obj, gen_event, t5_err = self._escalate_generation_to_cloud(
                    trigger_code=TRIGGER_V2_LOW_RETRIEVAL_CONFIDENCE,
                    stage="checking_evidence",
                    detail=(
                        f"改写检索后最高相似度仍为 {top1_final:.3f} < "
                        f"{self.config.router_v2.low_retrieval_score_threshold:.2f}（综合任务 {reqs['task_type']}）"
                    ),
                    feedback=t5_feedback,
                    query=query,
                    reqs=reqs,
                    cloud_chunks=cloud_chunks,
                    read_full_chunks=read_full_chunks,
                    task_id=task.task_id,
                    task_ledger=task_ledger,
                    call_cloud_model=call_cloud_model,
                    record_event=record_event,
                    escalations=escalations,
                    transition=transition,
                )
                if payload_obj is not None:
                    escalated_via_low_retrieval = True
                elif escalations and escalations[-1].escalated:
                    # Cloud API actually attempted and failed -> explicit failure (consistent with PR3)
                    failure_reason = t5_err or "低置信检索触发云端升级后调用失败"
                    answer_text = f"任务执行失败：{failure_reason}"
                    return finalize("failed", "failed")
                else:
                    # Budget or switch denied T5 -> gracefully fall back to local generation
                    transition("generating")

            if payload_obj is None:
                payload_obj, gen_event, gen_err = self._generate_with_schema(
                    query=query,
                    reqs=reqs,
                    selected_chunks=cloud_chunks if execution_mode == "cloud" else selected_chunks,
                    read_full_chunks=read_full_chunks,
                    feedback=None,
                    call_fn=call_primary_model,
                    use_cloud=(execution_mode == "cloud"),
                )

            if payload_obj is None:
                # Primary bounded repair first
                if (
                    self.config.agent.enable_repair
                    and counters["repair_count"] < task_budget.max_retries_per_step
                    and counters["model_calls"] < task_budget.max_model_calls
                ):
                    transition("repairing")
                    counters["repair_count"] += 1
                    payload_obj, gen_event, gen_err = self._generate_with_schema(
                        query=query,
                        reqs=reqs,
                        selected_chunks=cloud_chunks if execution_mode == "cloud" else selected_chunks,
                        read_full_chunks=read_full_chunks,
                        feedback=f"上次生成未能解析为合法 JSON：{gen_err}。请缩短每条文本并严格按 JSON Schema 输出。",
                        call_fn=call_primary_model,
                        use_cloud=(execution_mode == "cloud"),
                    )

                # Router v1 Trigger 1 (v1_T1_structured_output_invalid) in hybrid mode
                if payload_obj is None and execution_mode == "hybrid":
                    payload_obj, gen_event, esc_err = self._escalate_generation_to_cloud(
                        trigger_code=TRIGGER_V1_STRUCTURED_INVALID,
                        stage="generating",
                        detail=f"本地结构化生成及修复后仍失败：{gen_err}",
                        feedback=(
                            f"本地小模型在结构化输出与一次修复后均未产生合法 JSON（错误：{gen_err}）。"
                            "请严格依据下方课程片段输出完整、精炼、符合 JSON Schema 的中文结果。"
                        ),
                        query=query,
                        reqs=reqs,
                        cloud_chunks=cloud_chunks,
                        read_full_chunks=read_full_chunks,
                        task_id=task.task_id,
                        task_ledger=task_ledger,
                        call_cloud_model=call_cloud_model,
                        record_event=record_event,
                        escalations=escalations,
                        transition=transition,
                    )
                    if payload_obj is None:
                        failure_reason = esc_err or f"结构化生成失败（修复与升级均失败）：{gen_err}"
                        answer_text = f"任务执行失败：{failure_reason}"
                        return finalize("failed", "failed")

                if payload_obj is None:
                    failure_reason = f"结构化生成失败（修复后仍失败）：{gen_err}"
                    answer_text = f"任务执行失败：{failure_reason}"
                    return finalize("failed", "failed")

            truncated = bool(gen_event and gen_event.done_reason == "length")
            answer_text, raw_cites, insufficient_evidence, missing_info = render_payload_to_markdown(
                reqs["task_type"], payload_obj
            )
            structured_dict = payload_obj.model_dump()

            # 6. VALIDATION + BOUNDED PRIMARY REPAIR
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
                    selected_chunks=cloud_chunks if execution_mode == "cloud" else selected_chunks,
                    read_full_chunks=read_full_chunks,
                    feedback=feedback,
                    call_fn=call_primary_model,
                    use_cloud=(execution_mode == "cloud"),
                )
                if repaired_obj is None:
                    if execution_mode == "hybrid":
                        # Local repair produced invalid JSON -> fall through to Router v1 escalation below!
                        validation = ValidationReport(
                            passed=False,
                            valid_citations=validation.valid_citations,
                            invalid_citations=validation.invalid_citations,
                            cited_doc_ids=validation.cited_doc_ids,
                            issues=list(validation.issues) + [f"本地修复 JSON 解析失败：{repair_err}"],
                        )
                        break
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

            # 7. ROUTER V1 TRIGGER 3 (v1_T3_validation_failed) IN HYBRID MODE
            if (not validation.passed) and execution_mode == "hybrid":
                cloud_valid_ids = [rc.chunk.chunk_id for rc in cloud_chunks]
                val_feedback = (
                    "本地模型生成与本地修复后的结果仍未通过程序校验，请仅依据下方已读取的课程片段重新生成完整合法 JSON，并逐项修复以下问题：\n- "
                    + "\n- ".join(validation.issues)
                    + f"\n所有 cited_chunk_ids 必须严格取自可用列表：{cloud_valid_ids}"
                )
                cloud_obj, cloud_ev, esc_err = self._escalate_generation_to_cloud(
                    trigger_code=TRIGGER_V1_VALIDATION_FAILED,
                    stage="validating_result",
                    detail="；".join(validation.issues),
                    feedback=val_feedback,
                    query=query,
                    reqs=reqs,
                    cloud_chunks=cloud_chunks,
                    read_full_chunks=read_full_chunks,
                    task_id=task.task_id,
                    task_ledger=task_ledger,
                    call_cloud_model=call_cloud_model,
                    record_event=record_event,
                    escalations=escalations,
                    transition=transition,
                )
                if cloud_obj is None:
                    failure_reason = esc_err or (
                        "结果未通过校验（本地修复后云端升级失败）：" + "；".join(validation.issues)
                    )
                    return finalize("failed", "failed")

                truncated = bool(cloud_ev and cloud_ev.done_reason == "length")
                answer_text, raw_cites, insufficient_evidence, missing_info = render_payload_to_markdown(
                    reqs["task_type"], cloud_obj
                )
                structured_dict = cloud_obj.model_dump()

                # Cloud output MUST also pass validate_result!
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
                if escalations:
                    escalations[-1].succeeded = bool(validation.passed)
                    if not validation.passed:
                        escalations[-1].error = "云端输出未通过 validate_result：" + "；".join(validation.issues)

                # If cloud output failed validation and budget still allows 1 bounded cloud retry (e.g. 2/2)
                if (
                    (not validation.passed)
                    and counters["model_calls"] < task_budget.max_model_calls
                    and len(steps) < task_budget.max_steps
                ):
                    retry_feedback = (
                        "你上一次云端输出仍未通过程序校验，请严格修复以下问题并输出完整合法 JSON：\n- "
                        + "\n- ".join(validation.issues)
                        + f"\n所有 cited_chunk_ids 必须严格取自：{cloud_valid_ids}"
                    )
                    cloud_obj2, cloud_ev2, esc_err2 = self._escalate_generation_to_cloud(
                        trigger_code=TRIGGER_V1_VALIDATION_FAILED,
                        stage="validating_result_cloud_retry",
                        detail="云端首次输出校验未通过：" + "；".join(validation.issues),
                        feedback=retry_feedback,
                        query=query,
                        reqs=reqs,
                        cloud_chunks=cloud_chunks,
                        read_full_chunks=read_full_chunks,
                        task_id=task.task_id,
                        task_ledger=task_ledger,
                        call_cloud_model=call_cloud_model,
                        record_event=record_event,
                        escalations=escalations,
                        transition=transition,
                    )
                    if cloud_obj2 is not None:
                        truncated = bool(cloud_ev2 and cloud_ev2.done_reason == "length")
                        answer_text, raw_cites, insufficient_evidence, missing_info = render_payload_to_markdown(
                            reqs["task_type"], cloud_obj2
                        )
                        structured_dict = cloud_obj2.model_dump()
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
                        if escalations:
                            escalations[-1].succeeded = bool(validation.passed)
                            if not validation.passed:
                                escalations[-1].error = "云端二次修复仍未通过校验：" + "；".join(
                                    validation.issues
                                )
                    elif esc_err2 and not validation.passed:
                        failure_reason = f"{esc_err2}（校验问题：{'；'.join(validation.issues)}）"
                        return finalize("failed", "failed")

            if not validation.passed:
                failure_reason = "结果未通过校验（有界修复后仍存在问题）：" + "；".join(validation.issues)
                return finalize("failed", "failed")

            # 7.5 PR4 CITATION-SUPPORT CHECK (check_support) + BOUNDED RECOVERY + ROUTER V2 T4 ESCALATION
            if (
                support_check_active
                and (not insufficient_evidence)
                and len(validation.valid_citations) > 0
                and len(steps) < task_budget.max_steps
                and counters["model_calls"] < task_budget.max_model_calls
            ):
                def _run_support_step(
                    ans_txt: str,
                    so_dict: dict[str, Any] | None,
                    valid_cids: list[str],
                    *,
                    max_claims_cap: int | None = None,
                    post_cloud: bool = False,
                ) -> SupportCheckReport | None:
                    # Leave at least 1 model call of headroom for repair/cloud escalation when possible
                    if self.config.support_check.mode == "single":
                        rem_calls = max(1, task_budget.max_model_calls - counters["model_calls"] - 1)
                        eff_cap = min(
                            max_claims_cap or self.config.support_check.max_claims_per_task,
                            rem_calls,
                        )
                    else:
                        eff_cap = max_claims_cap or self.config.support_check.max_claims_per_task
                    claim_specs = extract_key_claims(
                        task_type=reqs["task_type"],
                        answer=ans_txt,
                        structured_output=so_dict,
                        valid_citations=valid_cids,
                        max_claims=eff_cap,
                    )
                    if not claim_specs:
                        return SupportCheckReport(passed=True, checked_claims=0)
                    transition("checking_support")
                    prev_sg = support_stage_group_box[0]
                    support_stage_group_box[0] = "checking_support_cloud" if post_cloud else "checking_support"
                    try:
                        res, _st = execute_tool_step(
                            "check_support",
                            {"claims": claim_specs},
                            allow_retry=False,
                        )
                    finally:
                        support_stage_group_box[0] = prev_sg
                    if res.ok and "report" in res.data:
                        return res.data["report"]
                    return None

                support_report = _run_support_step(answer_text, structured_dict, validation.valid_citations)

                # Bounded local support recovery (1 attempt) if unsupported claims detected
                if (
                    support_report is not None
                    and (not support_report.passed)
                    and execution_mode != "cloud"
                    and (not escalated_via_low_retrieval)
                    and self.config.agent.enable_repair
                    and counters["model_calls"] < task_budget.max_model_calls - 1
                ):
                    check_cancelled()
                    transition("repairing")
                    counters["repair_count"] += 1

                    # Optional targeted local search rewrite if we have generous step headroom
                    if (
                        len(steps) <= task_budget.max_steps - 4
                        and search_rounds < max_rounds
                        and counters["model_calls"] < task_budget.max_model_calls - 2
                    ):
                        unsup_hint = "；".join(support_report.unsupported_reasons[:2])
                        sup_query = self._rewrite_query(
                            query=query,
                            executed_queries=executed_queries,
                            context_hint=f"以下断言未被当前引用原文支持，请改写检索词以补查原文依据：{unsup_hint}",
                            call_fn=call_local_model,
                        )
                        if sup_query and sup_query not in executed_queries:
                            transition("executing_tools")
                            s_res, _st = execute_tool_step(
                                "search_documents",
                                {
                                    "query": sup_query,
                                    "doc_ids": scoped_doc_ids or None,
                                    "top_k": self.config.agent.default_top_k,
                                },
                            )
                            search_rounds += 1
                            executed_queries.append(sup_query)
                            if s_res.ok:
                                new_hits = s_res.data.get("retrieved_chunks", [])
                                added_ids: list[str] = []
                                for rc in new_hits:
                                    prev = evidence_pool.get(rc.chunk.chunk_id)
                                    if prev is None or rc.score > prev.score:
                                        evidence_pool[rc.chunk.chunk_id] = rc
                                    if rc.chunk.chunk_id not in read_full_chunks:
                                        read_full_chunks[rc.chunk.chunk_id] = rc.chunk.text
                                        added_ids.append(rc.chunk.chunk_id)
                                if added_ids:
                                    query_top_ids = added_ids[:2] + query_top_ids
                                    selected_chunks = _select_balanced_chunks(
                                        evidence_pool,
                                        max_chunks=self.config.agent.max_context_chunks,
                                        preferred_chunk_ids=added_ids[:2],
                                        query_order_top_ids=query_top_ids,
                                        prefer_multi_doc=(
                                            reqs["task_type"]
                                            in {"cross_doc_compare", "constrained_plan", "review_outline"}
                                            or reqs["min_sources"] > 1
                                        ),
                                    )
                                    available_chunk_ids = [rc.chunk.chunk_id for rc in selected_chunks]
                                    chunk_doc_map = {
                                        rc.chunk.chunk_id: rc.chunk.doc_id for rc in selected_chunks
                                    }
                                    cloud_chunks = selected_chunks[
                                        : self.config.cloud_model.max_context_chunks_to_cloud
                                    ]
                            transition("repairing")

                    sup_feedback = (
                        "引用支持性校验（check_support）发现以下断言未被对应引用原文实质支持：\n- "
                        + "\n- ".join(support_report.unsupported_reasons)
                        + "\n请严格删去原文未提及的扩写、修正任何与原文不符的事实或公式，并确保每条结论只引用真正包含该事实的 chunk_id，"
                        + f"可用 chunk_id 列表：{available_chunk_ids}。"
                    )
                    rep_obj, rep_ev, _rep_err = self._generate_with_schema(
                        query=query,
                        reqs=reqs,
                        selected_chunks=selected_chunks,
                        read_full_chunks=read_full_chunks,
                        feedback=sup_feedback,
                        call_fn=call_local_model,
                        use_cloud=False,
                    )
                    if rep_obj is not None:
                        rep_trunc = bool(rep_ev and rep_ev.done_reason == "length")
                        rep_ans, rep_cites, rep_insuff, rep_miss = render_payload_to_markdown(
                            reqs["task_type"], rep_obj
                        )
                        rep_struct = rep_obj.model_dump()
                        # Check programmatic validity deterministically before spending a check_support step
                        rep_val = validate_agent_output(
                            ValidateResultArgs(
                                answer=rep_ans,
                                cited_chunk_ids=rep_cites,
                                available_chunk_ids=available_chunk_ids,
                                chunk_doc_map=chunk_doc_map,
                                insufficient_evidence=rep_insuff,
                                truncated=rep_trunc,
                                task_type=reqs["task_type"],
                                require_citations=reqs["require_citations"],
                                expected_count=reqs["expected_count"],
                                expected_days=reqs["expected_days"],
                                min_sources=reqs["min_sources"],
                                structured_output=rep_struct,
                            )
                        )
                        if rep_val.passed:
                            answer_text = rep_ans
                            structured_dict = rep_struct
                            validation = rep_val
                            insufficient_evidence = rep_insuff
                            missing_info = rep_miss
                            truncated = rep_trunc
                            if (
                                (not rep_insuff)
                                and len(rep_val.valid_citations) > 0
                                and len(steps) < task_budget.max_steps - 1
                                and counters["model_calls"] < task_budget.max_model_calls - 1
                            ):
                                re_sup = _run_support_step(
                                    answer_text, structured_dict, validation.valid_citations
                                )
                                if re_sup is not None:
                                    support_report = re_sup

                # Router v2 Trigger 4 (v2_T4_support_unsupported) in hybrid mode
                if (
                    support_report is not None
                    and (not support_report.passed)
                    and execution_mode == "hybrid"
                    and self.router.version == "v2"
                    and not insufficient_evidence
                ):
                    cloud_valid_ids = [rc.chunk.chunk_id for rc in cloud_chunks]
                    t4_feedback = (
                        "本地模型及其修复后的结果经引用支持性校验（check_support）仍存在未被引用原文实质支持的断言：\n- "
                        + "\n- ".join(support_report.unsupported_reasons)
                        + "\n请严格只依据下方已读取课程片段重新生成完整合法 JSON：严禁借助外部记忆补写片段未提及的内容、"
                        + "严禁错误归因文档或扭曲原文公式；只要片段包含核心主题依据，请忠实基于已有片段完成作答并将 insufficient_evidence 设为 false"
                        + "（个别未提及的子细节可在 missing_info 中简要注明，无需全盘拒答），且所有 cited_chunk_ids 必须严格取自："
                        + f"{cloud_valid_ids}"
                    )
                    cloud_obj, cloud_ev, t4_err = self._escalate_generation_to_cloud(
                        trigger_code=TRIGGER_V2_SUPPORT_UNSUPPORTED,
                        stage="checking_support",
                        detail="；".join(support_report.unsupported_reasons[:3]),
                        feedback=t4_feedback,
                        query=query,
                        reqs=reqs,
                        cloud_chunks=cloud_chunks,
                        read_full_chunks=read_full_chunks,
                        task_id=task.task_id,
                        task_ledger=task_ledger,
                        call_cloud_model=call_cloud_model,
                        record_event=record_event,
                        escalations=escalations,
                        transition=transition,
                    )
                    if cloud_obj is not None:
                        c_trunc = bool(cloud_ev and cloud_ev.done_reason == "length")
                        c_ans, c_cites, c_insuff, c_miss = render_payload_to_markdown(
                            reqs["task_type"], cloud_obj
                        )
                        c_struct = cloud_obj.model_dump()
                        # Cloud output MUST ALWAYS be validated; reserve 1 step for export_markdown within max_steps
                        reserve_export = 1 if should_export else 0
                        transition("validating_result")
                        if len(steps) < task_budget.max_steps - reserve_export:
                            c_val = self._run_validation(
                                execute_tool_step=execute_tool_step,
                                answer_text=c_ans,
                                raw_cites=c_cites,
                                available_chunk_ids=available_chunk_ids,
                                chunk_doc_map=chunk_doc_map,
                                insufficient_evidence=c_insuff,
                                truncated=c_trunc,
                                reqs=reqs,
                                structured_dict=c_struct,
                            )
                        else:
                            c_val = validate_agent_output(
                                ValidateResultArgs(
                                    answer=c_ans,
                                    cited_chunk_ids=c_cites,
                                    available_chunk_ids=available_chunk_ids,
                                    chunk_doc_map=chunk_doc_map,
                                    insufficient_evidence=c_insuff,
                                    truncated=c_trunc,
                                    task_type=reqs["task_type"],
                                    require_citations=reqs["require_citations"],
                                    expected_count=reqs["expected_count"],
                                    expected_days=reqs["expected_days"],
                                    min_sources=reqs["min_sources"],
                                    structured_output=c_struct,
                                )
                            )
                        if escalations:
                            escalations[-1].succeeded = bool(c_val.passed)
                            if not c_val.passed:
                                escalations[-1].error = "云端输出未通过 validate_result：" + "；".join(
                                    c_val.issues
                                )
                        if c_val.passed:
                            answer_text = c_ans
                            structured_dict = c_struct
                            validation = c_val
                            insufficient_evidence = c_insuff
                            missing_info = c_miss
                            truncated = c_trunc
                            # Re-verify support on cloud output (explicit tool step if headroom allows, else direct checker so support_report never stays stale)
                            if (
                                (not c_insuff)
                                and len(c_val.valid_citations) > 0
                                and counters["model_calls"] < task_budget.max_model_calls
                            ):
                                if len(steps) < task_budget.max_steps - reserve_export:
                                    c_sup = _run_support_step(
                                        answer_text,
                                        structured_dict,
                                        validation.valid_citations,
                                        post_cloud=True,
                                    )
                                else:
                                    rem_calls = max(1, task_budget.max_model_calls - counters["model_calls"])
                                    eff_cap = (
                                        min(self.config.support_check.max_claims_per_task, rem_calls)
                                        if self.config.support_check.mode == "single"
                                        else self.config.support_check.max_claims_per_task
                                    )
                                    c_specs_raw = extract_key_claims(
                                        task_type=reqs["task_type"],
                                        answer=answer_text,
                                        structured_output=structured_dict,
                                        valid_citations=validation.valid_citations,
                                        max_claims=eff_cap,
                                    )
                                    if c_specs_raw:
                                        transition("checking_support")
                                        all_c = list({cid for sp in c_specs_raw for cid in sp["chunk_ids"]})
                                        ch_by_id = {c.chunk_id: c for c in self.retriever.read_chunks(all_c)}
                                        resolved_c = [
                                            (
                                                sp["claim"],
                                                list(sp["chunk_ids"]),
                                                [ch_by_id[cid] for cid in sp["chunk_ids"] if cid in ch_by_id],
                                            )
                                            for sp in c_specs_raw
                                        ]
                                        prev_sg = support_stage_group_box[0]
                                        support_stage_group_box[0] = "checking_support_cloud"
                                        try:
                                            c_sup, _evs = support_eval_hook(resolved_c, task.task_id)
                                        finally:
                                            support_stage_group_box[0] = prev_sg
                                    else:
                                        c_sup = SupportCheckReport(passed=True, checked_claims=0)
                                if c_sup is not None:
                                    support_report = c_sup
                                    if escalations:
                                        escalations[-1].succeeded = bool(c_val.passed and c_sup.passed)
                        else:
                            failure_reason = (
                                "云端升级输出未通过校验：" + "；".join(c_val.issues)
                            )
                            return finalize("failed", "failed")
                    elif escalations and escalations[-1].escalated:
                        # Cloud call was actually attempted and failed (timeout/API/parse error)
                        failure_reason = t4_err or "引用不支持触发云端升级后调用失败"
                        return finalize("failed", "failed")
                    # Else: denied by budget/switch -> keep validated local answer transparently with support_report.passed=False

            final_status = "insufficient_evidence" if insufficient_evidence else "completed"
            final_state: AgentState = "insufficient_evidence" if insufficient_evidence else "completed"

            # 8. SAFE MARKDOWN EXPORT
            if should_export and len(steps) < task_budget.max_steps:
                ev_list = build_evidence_list(validation.valid_citations)
                export_artifact, export_err = self._run_export(
                    execute_tool_step=execute_tool_step,
                    transition=transition,
                    task_id=task.task_id,
                    query=query,
                    task_type=reqs["task_type"],
                    status=final_status,
                    model_id=primary_model_id,
                    cloud_model_id=cloud_model_id,
                    execution_mode=execution_mode,
                    completion_source=compute_completion_source(final_status),
                    answer=answer_text,
                    evidence=ev_list,
                    steps=steps,
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    model_calls=counters["model_calls"],
                    local_model_calls=counters["local_model_calls"],
                    cloud_calls=task_ledger.calls_used,
                    cost_cny=task_ledger.spent_cny,
                    cost_unknown=task_ledger.cost_unknown if task_ledger.calls_used > 0 else False,
                    escalation_summary=build_escalation_summary(),
                    support_summary=build_support_summary(),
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
                    model_id=primary_model_id,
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
                    model_id=primary_model_id,
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    error=failure_reason,
                )
            )
            if not answer_text:
                answer_text = f"任务因预算/步骤限制提前终止：{failure_reason}"
            return finalize("failed", "failed")

        except CloudModelError as exc:
            failure_reason = str(exc)
            if not answer_text:
                answer_text = f"云端模型调用失败，任务已明确终止：{failure_reason}"
            return finalize("failed", "failed")

        except Exception as exc:
            failure_reason = f"未预期异常：{exc}"
            record_event(
                RunEvent(
                    task_id=task.task_id,
                    stage="agent_error",
                    model_id=primary_model_id,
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
        execution_mode: AgentExecutionMode,
        task_id: str,
        task_ledger: BudgetLedger,
        call_primary_model: Callable[..., tuple[Any, RunEvent]],
        call_cloud_model: Callable[..., tuple[Any, RunEvent]],
        record_event: Callable[[RunEvent], None],
        escalations: list[EscalationRecord],
        transition: Callable[[AgentState], None],
        counters: dict[str, int],
    ) -> AgentPlan:
        docs = self.store.list_documents()
        if scoped_doc_ids:
            docs = [d for d in docs if d.doc_id in set(scoped_doc_ids)]
        doc_catalog = "\n".join(f"- {d.doc_id}: {d.title}" for d in docs[:30]) or "(资料库为空)"

        sys_prompt = PLAN_SYSTEM_PROMPT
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
        last_trigger = TRIGGER_V1_STRUCTURED_INVALID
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
                plan, _ev = call_primary_model(
                    prompt,
                    schema_model=AgentPlan,
                    system_prompt=sys_prompt,
                    stage="agent_plan" if attempts == 1 else "agent_plan_repair",
                    num_predict=768,
                    stage_group="planning",
                    upload_meta={"uploaded_chunk_ids": [], "uploaded_doc_ids": [], "uploaded_chars": len(prompt)},
                )
            except (_TaskCancelledError, _BudgetExhaustedError, CloudModelError):
                raise
            except Exception as exc:
                last_err = f"计划 JSON 解析失败：{exc}"
                last_trigger = TRIGGER_V1_STRUCTURED_INVALID
                continue

            transition("validating_plan")
            issues = self._validate_plan(plan, max_steps=task_budget.max_steps)
            if not issues:
                return plan
            last_err = "；".join(issues)
            last_trigger = TRIGGER_V1_TOOL_FAILED

        # Router v1 T1/T2 escalation for planning failure in hybrid mode
        if execution_mode == "hybrid":
            esc_prompt = f"{base_prompt}\n\n本地规划与修复失败原因：\n{last_err}\n请严格输出合法 AgentPlan JSON。"
            est_in = estimate_tokens(sys_prompt + "\n" + esc_prompt)
            decision = self.router.decide_escalation(
                mode=execution_mode,
                trigger_code=last_trigger,
                stage="planning",
                detail=last_err,
                cloud_adapter_available=self.cloud_model is not None,
                ledger=task_ledger,
                estimated_input_tokens=est_in,
                max_output_tokens=768,
            )
            esc_rec = EscalationRecord(
                trigger_code=last_trigger,
                stage="planning",
                reason=decision.reason,
                escalated=decision.should_escalate,
                denied_reason=decision.denied_reason,
                cloud_model_id=self.cloud_model.model_id if self.cloud_model else "",
                uploaded_chunk_ids=[],
                uploaded_doc_ids=[],
                uploaded_chars=len(esc_prompt) if decision.should_escalate else 0,
            )
            escalations.append(esc_rec)

            if not decision.should_escalate:
                record_event(
                    RunEvent(
                        task_id=task_id,
                        stage=f"router_{self.router.version}_denied",
                        model_id="",
                        escalation_reason=last_trigger,
                        error=decision.reason,
                        metadata={"stage": "planning", "denied_reason": decision.denied_reason},
                    )
                )
                raise RuntimeError(
                    f"计划生成与校验失败（已达本地重试上限，且未升级云端：{decision.denied_reason}）：{last_err}"
                )

            transition("escalating")
            record_event(
                RunEvent(
                    task_id=task_id,
                    stage=f"router_{self.router.version}_escalate",
                    model_id=self.cloud_model.model_id if self.cloud_model else "",
                    escalation_reason=last_trigger,
                    metadata={"stage": "planning", "reason": decision.reason, "uploaded_chunk_ids": []},
                )
            )
            try:
                cloud_plan, cloud_ev = call_cloud_model(
                    esc_prompt,
                    schema_model=AgentPlan,
                    system_prompt=sys_prompt,
                    stage="agent_plan_cloud_escalate",
                    num_predict=768,
                    escalation_reason=last_trigger,
                    upload_meta={
                        "uploaded_chunk_ids": [],
                        "uploaded_doc_ids": [],
                        "uploaded_chars": len(esc_prompt) + len(sys_prompt),
                    },
                )
                esc_rec.cost_cny = cloud_ev.cost_cny
                esc_rec.cost_unknown = bool(cloud_ev.metadata.get("cost_unknown", False))
            except CloudModelError as exc:
                esc_rec.cost_cny = exc.cost_cny
                esc_rec.cost_unknown = exc.cost_unknown
                esc_rec.error = str(exc)
                raise
            except Exception as exc:
                esc_rec.error = str(exc)
                raise RuntimeError(f"云端升级规划失败：{exc}") from exc

            transition("validating_plan")
            issues = self._validate_plan(cloud_plan, max_steps=task_budget.max_steps)
            if not issues:
                esc_rec.succeeded = True
                return cloud_plan
            esc_rec.error = "云端计划未通过校验：" + "；".join(issues)
            raise RuntimeError(f"云端升级后计划仍未通过校验：{'；'.join(issues)}")

        raise RuntimeError(f"计划生成与校验失败（已达重试上限）：{last_err}")

    def _escalate_generation_to_cloud(
        self,
        *,
        trigger_code: str,
        stage: str,
        detail: str,
        feedback: str,
        query: str,
        reqs: dict[str, Any],
        cloud_chunks: list[RetrievedChunk],
        read_full_chunks: dict[str, str],
        task_id: str,
        task_ledger: BudgetLedger,
        call_cloud_model: Callable[..., tuple[Any, RunEvent]],
        record_event: Callable[[RunEvent], None],
        escalations: list[EscalationRecord],
        transition: Callable[[AgentState], None],
    ) -> tuple[BaseModel | None, RunEvent | None, str | None]:
        schema_model, sys_prompt, prompt, upload_meta = self._build_generation_prompt(
            query=query,
            reqs=reqs,
            selected_chunks=cloud_chunks,
            read_full_chunks=read_full_chunks,
            feedback=feedback,
        )
        est_in = estimate_tokens(sys_prompt + "\n" + prompt)
        max_out = int(self.config.cloud_model.max_tokens)

        decision = self.router.decide_escalation(
            mode="hybrid",
            trigger_code=trigger_code,
            stage=stage,
            detail=detail,
            cloud_adapter_available=self.cloud_model is not None,
            ledger=task_ledger,
            estimated_input_tokens=est_in,
            max_output_tokens=max_out,
        )
        esc_rec = EscalationRecord(
            trigger_code=trigger_code,
            stage=stage,
            reason=decision.reason,
            escalated=decision.should_escalate,
            denied_reason=decision.denied_reason,
            cloud_model_id=self.cloud_model.model_id if self.cloud_model else "",
            uploaded_chunk_ids=upload_meta["uploaded_chunk_ids"] if decision.should_escalate else [],
            uploaded_doc_ids=upload_meta["uploaded_doc_ids"] if decision.should_escalate else [],
            uploaded_chars=upload_meta["uploaded_chars"] if decision.should_escalate else 0,
        )
        escalations.append(esc_rec)

        if not decision.should_escalate:
            record_event(
                RunEvent(
                    task_id=task_id,
                    stage=f"router_{self.router.version}_denied",
                    model_id="",
                    escalation_reason=trigger_code,
                    error=decision.reason,
                    metadata={"stage": stage, "denied_reason": decision.denied_reason},
                )
            )
            return None, None, f"本地修复后仍失败且未升级云端（{decision.denied_reason}）：{decision.reason}"

        transition("escalating")
        record_event(
            RunEvent(
                task_id=task_id,
                stage=f"router_{self.router.version}_escalate",
                model_id=self.cloud_model.model_id if self.cloud_model else "",
                escalation_reason=trigger_code,
                metadata={
                    "stage": stage,
                    "reason": decision.reason,
                    **upload_meta,
                },
            )
        )

        try:
            parsed, ev = call_cloud_model(
                prompt,
                schema_model=schema_model,
                system_prompt=sys_prompt,
                stage=f"agent_cloud_escalate_{stage}",
                num_predict=max_out,
                escalation_reason=trigger_code,
                upload_meta=upload_meta,
            )
            esc_rec.cost_cny = ev.cost_cny
            esc_rec.cost_unknown = bool(ev.metadata.get("cost_unknown", False))
            esc_rec.succeeded = True
            return parsed, ev, None
        except (_TaskCancelledError, _BudgetExhaustedError):
            raise
        except CloudModelError as exc:
            esc_rec.cost_cny = exc.cost_cny
            esc_rec.cost_unknown = exc.cost_unknown
            esc_rec.error = str(exc)
            return None, exc.event, f"云端升级调用失败（{exc.error_code}）：{exc}"
        except ModelOutputValidationError as exc:
            if exc.event is not None:
                esc_rec.cost_cny = exc.event.cost_cny
                esc_rec.cost_unknown = bool(exc.event.metadata.get("cost_unknown", False))
            esc_rec.error = str(exc)
            return None, exc.event, f"云端升级输出结构化解析失败：{exc}"
        except Exception as exc:
            esc_rec.error = str(exc)
            return None, None, f"云端升级异常：{exc}"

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
        call_primary_model: Callable[..., tuple[Any, RunEvent]],
    ) -> EvidenceDecisionPayload | None:
        previews: list[str] = []
        chunk_ids: list[str] = []
        doc_ids: set[str] = set()
        for idx, rc in enumerate(ranked_chunks, start=1):
            c = rc.chunk
            chunk_ids.append(c.chunk_id)
            doc_ids.add(c.doc_id)
            snippet = c.text.replace("\n", " ").strip()[:200]
            previews.append(
                f"[{idx}] chunk_id={c.chunk_id} | 文档={c.doc_title} | 位置={c.location} | 相似度={rc.score:.3f}\n"
                f"    摘要：{snippet}"
            )
        sys_prompt = EVIDENCE_CHECK_SYSTEM_PROMPT
        prompt = (
            f"用户任务：{query}\n"
            f"任务类型：{reqs['task_type']} | 最少来源数：{reqs['min_sources']}\n"
            f"已执行检索：{executed_queries}\n"
            f"是否允许补充检索（search_more）：{can_search_more}\n\n"
            f"当前检索到的候选片段：\n" + "\n".join(previews) + "\n\n"
            "请输出 EvidenceDecisionPayload JSON。"
        )
        try:
            decision, _ev = call_primary_model(
                prompt,
                schema_model=EvidenceDecisionPayload,
                system_prompt=sys_prompt,
                stage="agent_check_evidence",
                num_predict=384,
                stage_group="checking_evidence",
                upload_meta={
                    "uploaded_chunk_ids": chunk_ids,
                    "uploaded_doc_ids": sorted(doc_ids),
                    "uploaded_chars": len(prompt) + len(sys_prompt),
                },
            )
            return decision
        except (_TaskCancelledError, _BudgetExhaustedError, CloudModelError):
            raise
        except Exception:
            return None

    def _build_generation_prompt(
        self,
        *,
        query: str,
        reqs: dict[str, Any],
        selected_chunks: list[RetrievedChunk],
        read_full_chunks: dict[str, str],
        feedback: str | None,
    ) -> tuple[type[BaseModel], str, str, dict[str, Any]]:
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

        max_total_chars = 3400
        per_chunk_limit = min(
            self.config.agent.max_chunk_chars_in_prompt,
            max(280, max_total_chars // max(len(selected_chunks), 1)),
        )
        valid_ids: list[str] = []
        doc_ids: set[str] = set()
        evidence_blocks: list[str] = []
        for idx, rc in enumerate(selected_chunks, start=1):
            c = rc.chunk
            valid_ids.append(c.chunk_id)
            doc_ids.add(c.doc_id)
            text = read_full_chunks.get(c.chunk_id, c.text)[:per_chunk_limit]
            evidence_blocks.append(
                f"[证据{idx}] chunk_id={c.chunk_id} | doc_id={c.doc_id} | 文档={c.doc_title} | 位置={c.location} | 相似度={rc.score:.3f}\n"
                f"{text}"
            )

        constraint_lines = [
            "- 仅依据上方提供的证据片段作答，严禁编造资料中未提及的事实、公式或数据。",
            f"- 所有 cited_chunk_ids 只能从可用 chunk_id 列表中精确选取（不要加方括号）：{valid_ids}",
            "- 若证据不足以回答用户问题，必须将 insufficient_evidence 设为 true，并填写 missing_info。",
        ]
        if task_type == "quiz_generation":
            cnt = reqs.get("expected_count")
            if cnt:
                constraint_lines.append(
                    f"- 必须严格生成恰好 {cnt} 道练习题（items 数组长度必须等于 {cnt}）。"
                )
            constraint_lines.append(
                "- 每道题必须包含清晰题干（question）、准确答案（answer）、简明解析（explanation）及该题依据的 cited_chunk_ids。"
            )
        elif task_type == "constrained_plan":
            days = reqs.get("expected_days")
            if days:
                constraint_lines.append(
                    f"- 必须严格生成恰好 {days} 天计划（days 数组长度必须等于 {days}，day 从 1 到 {days}）。"
                )
            constraint_lines.append(
                "- 每天必须包含学习主题（topic）、学习要点（study_points）、自测任务（self_check_tasks）及 cited_chunk_ids。"
            )
        elif task_type == "cross_doc_compare":
            constraint_lines.append(
                "- 需给出总体总结（summary）和多个结构化对比维度（dimensions），每个维度附 cited_chunk_ids。"
            )
            if reqs.get("min_sources", 1) > 1:
                constraint_lines.append(
                    f"- 请综合引用至少 {reqs['min_sources']} 份不同 doc_id 的讲义证据。"
                )
        elif task_type == "review_outline":
            constraint_lines.append(
                "- 需给出清晰的分章节复习提纲（sections），每节含要点列表（key_points）与 cited_chunk_ids。"
            )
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

        sys_prompt = GENERATION_SYSTEM_PROMPT
        upload_meta = {
            "uploaded_chunk_ids": list(valid_ids),
            "uploaded_doc_ids": sorted(doc_ids),
            "uploaded_chars": len(prompt) + len(sys_prompt),
        }
        return schema_model, sys_prompt, prompt, upload_meta

    def _generate_with_schema(
        self,
        *,
        query: str,
        reqs: dict[str, Any],
        selected_chunks: list[RetrievedChunk],
        read_full_chunks: dict[str, str],
        feedback: str | None,
        call_fn: Callable[..., tuple[Any, RunEvent]],
        use_cloud: bool = False,
    ) -> tuple[BaseModel | None, RunEvent | None, str | None]:
        schema_model, sys_prompt, prompt, upload_meta = self._build_generation_prompt(
            query=query,
            reqs=reqs,
            selected_chunks=selected_chunks,
            read_full_chunks=read_full_chunks,
            feedback=feedback,
        )
        try:
            parsed, ev = call_fn(
                prompt,
                schema_model=schema_model,
                system_prompt=sys_prompt,
                stage="agent_repair" if feedback else "agent_generate",
                num_predict=(
                    self.config.cloud_model.max_tokens
                    if use_cloud
                    else self.config.agent.generation_num_predict
                ),
                stage_group="generating",
                upload_meta=upload_meta,
            )
            return parsed, ev, None
        except (_TaskCancelledError, _BudgetExhaustedError, CloudModelError):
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

    def _rewrite_query(
        self,
        *,
        query: str,
        executed_queries: list[str],
        context_hint: str,
        call_fn: Callable[..., tuple[Any, RunEvent]],
    ) -> str:
        prompt = (
            f"原始用户任务：{query}\n"
            f"已执行过的检索词：{executed_queries}\n"
            f"改写原因：{context_hint}\n"
            "请输出一个与已执行检索词不同的、更精准的中文/中英混合检索查询 QueryRewritePayload JSON。"
        )
        try:
            rewritten, _ev = call_fn(
                prompt,
                schema_model=QueryRewritePayload,
                system_prompt=QUERY_REWRITE_SYSTEM_PROMPT,
                stage="agent_query_rewrite",
                num_predict=160,
                stage_group="query_rewrite",
            )
            return rewritten.rewritten_query.strip()
        except (_TaskCancelledError, _BudgetExhaustedError, CloudModelError):
            raise
        except Exception:
            return ""

    def _run_export(
        self,
        *,
        execute_tool_step: Callable[..., tuple[ToolExecutionResult, Step]],
        transition: Callable[[AgentState], None],
        task_id: str,
        query: str,
        task_type: str,
        status: str,
        model_id: str,
        cloud_model_id: str,
        execution_mode: str,
        completion_source: str,
        answer: str,
        evidence: list[Evidence],
        steps: list[Step],
        latency_ms: float,
        model_calls: int,
        local_model_calls: int,
        cloud_calls: int,
        cost_cny: float,
        cost_unknown: bool,
        escalation_summary: str,
        support_summary: str = "",
        export_filename: str | None = None,
    ) -> tuple[ExportArtifact | None, str | None]:
        transition("exporting")
        md_content = build_export_markdown(
            task_id=task_id,
            query=query,
            task_type=task_type,
            status=status,
            model_id=model_id,
            cloud_model_id=cloud_model_id,
            execution_mode=execution_mode,
            completion_source=completion_source,
            answer=answer,
            evidence=evidence,
            steps=steps,
            latency_ms=latency_ms,
            model_calls=model_calls,
            local_model_calls=local_model_calls,
            cloud_calls=cloud_calls,
            cost_cny=cost_cny,
            cost_unknown=cost_unknown,
            price_date=self.config.cloud_model.pricing.price_date,
            router_version=self.router.version,
            escalation_summary=escalation_summary,
            support_summary=support_summary,
        )
        args: dict[str, Any] = {"task_id": task_id, "content": md_content}
        if export_filename is not None:
            args["filename"] = export_filename
        res, _step = execute_tool_step("export_markdown", args, allow_retry=False)
        if res.ok and "artifact" in res.data:
            return res.data["artifact"], None
        return None, res.error or "Markdown 导出失败"

"""Core Pydantic data models for documents, chunks, tasks, steps, evidence, and events."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


class Document(BaseModel):
    doc_id: str
    title: str
    file_hash: str
    source: str
    license: str = "unspecified"
    file_format: Literal["pdf", "md", "txt"]
    source_path: str
    imported_at: str = Field(default_factory=utc_now_iso)
    page_count: int | None = None
    char_count: int = 0
    chunk_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    chunk_index: int = Field(ge=0)
    location: str
    page_number: int | None = None
    section: str = ""
    paragraph_index: int = Field(default=0, ge=0)
    text: str
    char_count: int = Field(ge=0)
    token_count: int | None = None
    text_hash: str


class TaskBudget(BaseModel):
    max_steps: int = Field(default=8, ge=1)
    max_retries_per_step: int = Field(default=1, ge=0)
    max_model_calls: int = Field(default=12, ge=1)
    max_cloud_calls: int = Field(default=0, ge=0)
    max_cost_cny: float = Field(default=0.0, ge=0.0)


TaskStatus = Literal[
    "pending",
    "planned",
    "running",
    "completed",
    "insufficient_evidence",
    "failed",
    "cancelled",
]


class Task(BaseModel):
    task_id: str = Field(default_factory=lambda: new_id("task"))
    goal: str = Field(min_length=1)
    doc_ids: list[str] = Field(default_factory=list)
    output_requirements: dict[str, Any] = Field(default_factory=dict)
    status: TaskStatus = "pending"
    budget: TaskBudget = Field(default_factory=TaskBudget)
    created_at: str = Field(default_factory=utc_now_iso)


StepStatus = Literal["pending", "running", "succeeded", "failed", "skipped"]


class Step(BaseModel):
    step_id: str = Field(default_factory=lambda: new_id("step"))
    task_id: str
    step_index: int = Field(ge=0)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    status: StepStatus = "pending"
    result_summary: str = ""
    error: str | None = None


class Evidence(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    location: str
    quote: str
    score: float
    linked_claim: str = ""


class RunEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: new_id("evt"))
    timestamp: str = Field(default_factory=utc_now_iso)
    task_id: str = ""
    stage: str
    model_id: str = ""
    tool_name: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_cny: float = 0.0
    done_reason: str | None = None
    error: str | None = None
    escalation_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PlanStepSpec(BaseModel):
    step_index: int = Field(ge=1)
    action: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    arguments_hint: str = ""


class StructuredPlan(BaseModel):
    goal_summary: str = Field(min_length=1)
    steps: list[PlanStepSpec] = Field(min_length=1, max_length=8)


class ToolSelection(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_content: str = ""
    done_reason: str | None = None


class GroundedAnswerPayload(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "required": ["answer", "cited_chunk_ids", "insufficient_evidence", "missing_info"]
        }
    )

    answer: str = Field(min_length=1, description="基于资料生成的中文回答")
    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        description="实际支持回答的 chunk_id 列表，必须从可用 chunk_id 列表中选取",
    )
    insufficient_evidence: bool = Field(default=False, description="当资料不足以支持回答时为 true")
    missing_info: str = Field(default="", description="当资料不足时说明缺失的信息，否则为空字符串")


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float


class RAGResponse(BaseModel):
    task_id: str
    query: str
    mode: Literal["plain_rag_group_a"] = "plain_rag_group_a"
    answer: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False
    missing_info: str = ""
    evidence: list[Evidence] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    truncated: bool = False
    model_id: str = ""
    latency_ms: float = 0.0
    run_events: list[RunEvent] = Field(default_factory=list)


# --- PR2 Multi-step Agent Schemas (Group B) ---

TaskCategory = Literal[
    "factual_qa",
    "cross_doc_compare",
    "review_outline",
    "quiz_generation",
    "constrained_plan",
    "general_study",
]

AgentState = Literal[
    "received",
    "planning",
    "validating_plan",
    "executing_tools",
    "checking_evidence",
    "generating",
    "validating_result",
    "checking_support",
    "repairing",
    "escalating",
    "exporting",
    "completed",
    "insufficient_evidence",
    "failed",
    "cancelled",
]

SupportVerdict = Literal["supported", "unsupported", "uncertain"]

AgentExecutionMode = Literal["local", "hybrid", "cloud"]

CompletionSource = Literal["local_only", "cloud_escalated", "cloud_only", "none"]


class AgentPlanStep(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "required": ["step_index", "tool_name", "action"]
        }
    )

    step_index: int = Field(ge=1)
    tool_name: str = Field(min_length=1)
    action: str = Field(min_length=1, description="简短步骤描述（不超过20字）")


class AgentPlan(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "required": [
                "task_type",
                "goal_summary",
                "search_queries",
                "expected_count",
                "expected_days",
                "min_sources",
                "steps",
            ]
        }
    )

    task_type: TaskCategory = "general_study"
    goal_summary: str = Field(min_length=1, description="一句话概括任务目标")
    search_queries: list[str] = Field(min_length=1, max_length=3)
    expected_count: int | None = Field(default=None, ge=1, le=20)
    expected_days: int | None = Field(default=None, ge=1, le=14)
    min_sources: int = Field(default=1, ge=1, le=5)
    steps: list[AgentPlanStep] = Field(min_length=1, max_length=6)


class EvidenceDecisionPayload(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "required": ["decision", "reason", "next_query", "chunk_ids_to_read", "missing_info"]
        }
    )

    decision: Literal["generate", "search_more", "read_more", "insufficient_evidence"]
    reason: str = Field(min_length=1)
    next_query: str = Field(default="", description="当 decision 为 search_more 时的补充检索查询")
    chunk_ids_to_read: list[str] = Field(
        default_factory=list,
        description="当 decision 为 read_more 时需要读取全文的 chunk_id 列表",
    )
    missing_info: str = Field(default="", description="当 decision 为 insufficient_evidence 时说明缺失的资料内容")


class QuizItem(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "required": ["question_number", "question", "answer", "explanation", "cited_chunk_ids"]
        }
    )

    question_number: int = Field(ge=1)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    cited_chunk_ids: list[str] = Field(default_factory=list)


class QuizGenerationPayload(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "required": ["title", "items", "cited_chunk_ids", "insufficient_evidence", "missing_info"]
        }
    )

    title: str = Field(min_length=1)
    items: list[QuizItem] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False
    missing_info: str = ""


class PlanDayItem(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "required": ["day", "topic", "study_points", "self_check_tasks", "cited_chunk_ids"]
        }
    )

    day: int = Field(ge=1)
    topic: str = Field(min_length=1)
    study_points: list[str] = Field(default_factory=list)
    self_check_tasks: list[str] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)


class StudyPlanPayload(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "required": ["title", "days", "cited_chunk_ids", "insufficient_evidence", "missing_info"]
        }
    )

    title: str = Field(min_length=1)
    days: list[PlanDayItem] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False
    missing_info: str = ""


class CompareDimension(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "required": ["dimension", "comparison", "cited_chunk_ids"]
        }
    )

    dimension: str = Field(min_length=1)
    comparison: str = Field(min_length=1)
    cited_chunk_ids: list[str] = Field(default_factory=list)


class CrossDocComparePayload(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "required": ["title", "summary", "dimensions", "cited_chunk_ids", "insufficient_evidence", "missing_info"]
        }
    )

    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    dimensions: list[CompareDimension] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False
    missing_info: str = ""


class OutlineSection(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "required": ["heading", "key_points", "cited_chunk_ids"]
        }
    )

    heading: str = Field(min_length=1)
    key_points: list[str] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)


class ReviewOutlinePayload(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "required": ["title", "sections", "cited_chunk_ids", "insufficient_evidence", "missing_info"]
        }
    )

    title: str = Field(min_length=1)
    sections: list[OutlineSection] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False
    missing_info: str = ""


class ToolExecutionResult(BaseModel):
    ok: bool
    tool_name: str
    data: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    error: str | None = None
    retryable: bool = False
    latency_ms: float = 0.0


class ValidationReport(BaseModel):
    passed: bool
    valid_citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    cited_doc_ids: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    item_count: int | None = None
    day_count: int | None = None


class ExportArtifact(BaseModel):
    path: str
    filename: str
    size_bytes: int = Field(ge=0)


class SupportJudgePayload(BaseModel):
    """Structured local-model verdict for one (claim, cited chunks) pair."""

    model_config = ConfigDict(
        json_schema_extra={"required": ["verdict", "reason", "evidence_quote"]}
    )

    verdict: SupportVerdict
    reason: str = Field(min_length=1, description="不超过40字的简短中文判定理由")
    evidence_quote: str = Field(default="", description="若支持则摘录原文关键短句，否则为空字符串")


class BatchSupportJudgeItem(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"required": ["claim_index", "verdict", "reason"]}
    )

    claim_index: int = Field(ge=1)
    verdict: SupportVerdict
    reason: str = Field(min_length=1)


class BatchSupportJudgePayload(BaseModel):
    model_config = ConfigDict(json_schema_extra={"required": ["results"]})

    results: list[BatchSupportJudgeItem] = Field(min_length=1)


class QueryRewritePayload(BaseModel):
    """Compact query rewrite output for low-confidence or support-recovery re-search."""

    model_config = ConfigDict(json_schema_extra={"required": ["rewritten_query", "reason"]})

    rewritten_query: str = Field(min_length=1, description="改写后的精简中文或中英混合检索查询")
    reason: str = Field(min_length=1, description="改写理由")


class ClaimSupportResult(BaseModel):
    claim: str
    chunk_ids: list[str] = Field(default_factory=list)
    verdict: SupportVerdict
    reason: str = ""
    evidence_quote: str = ""
    latency_ms: float = 0.0
    model_id: str = ""


class SupportCheckReport(BaseModel):
    passed: bool
    checked_claims: int = 0
    supported_count: int = 0
    unsupported_count: int = 0
    uncertain_count: int = 0
    items: list[ClaimSupportResult] = Field(default_factory=list)
    unsupported_reasons: list[str] = Field(default_factory=list)
    model_calls: int = 0
    latency_ms: float = 0.0


class EscalationRecord(BaseModel):
    """Audit record for every Router v1/v2 escalation decision (attempted, succeeded, or denied)."""

    trigger_code: str
    stage: str
    reason: str
    escalated: bool = False
    denied_reason: str | None = None
    cloud_model_id: str = ""
    uploaded_chunk_ids: list[str] = Field(default_factory=list)
    uploaded_doc_ids: list[str] = Field(default_factory=list)
    uploaded_chars: int = 0
    cost_cny: float = 0.0
    cost_unknown: bool = False
    succeeded: bool = False
    error: str | None = None


class AgentResponse(BaseModel):
    task_id: str
    query: str
    mode: Literal[
        "local_agent_group_b",
        "hybrid_agent_group_c",
        "cloud_agent_group_d",
    ] = "local_agent_group_b"
    execution_mode: AgentExecutionMode = "local"
    router_version: str = "v1"
    completion_source: CompletionSource = "none"
    task_type: TaskCategory = "general_study"
    status: TaskStatus
    final_state: AgentState
    state_trace: list[AgentState] = Field(default_factory=list)
    plan: AgentPlan | None = None
    steps: list[Step] = Field(default_factory=list)
    answer: str = ""
    structured_output: dict[str, Any] | None = None
    cited_chunk_ids: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False
    missing_info: str = ""
    evidence: list[Evidence] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    validation: ValidationReport | None = None
    support_check: SupportCheckReport | None = None
    export_artifact: ExportArtifact | None = None
    truncated: bool = False
    model_id: str = ""
    cloud_model_id: str = ""
    model_calls: int = 0
    local_model_calls: int = 0
    support_check_calls: int = 0
    support_check_latency_ms: float = 0.0
    low_retrieval_triggered: bool = False
    tool_calls: int = 0
    tool_calls_valid: int = 0
    retry_count: int = 0
    repair_count: int = 0
    cloud_calls: int = 0
    cost_cny: float = 0.0
    cost_unknown: bool = False
    price_date: str = ""
    escalations: list[EscalationRecord] = Field(default_factory=list)
    cloud_uploaded_chunks: list[str] = Field(default_factory=list)
    cloud_uploaded_chars: int = 0
    budget_summary: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
    failure_reason: str | None = None
    run_events: list[RunEvent] = Field(default_factory=list)

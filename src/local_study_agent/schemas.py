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

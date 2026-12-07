"""Offline unit tests for PR2 LocalStudyAgent state machine, bounded repair, fault recovery, limits, and cancellation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, TypeVar

from pydantic import BaseModel

from local_study_agent.agent.state_machine import LocalStudyAgent, infer_task_requirements
from local_study_agent.config import load_config
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.models.base import ModelAdapter
from local_study_agent.retrieval.embedder import HashEmbedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.schemas import (
    AgentPlan,
    AgentPlanStep,
    CompareDimension,
    CrossDocComparePayload,
    EvidenceDecisionPayload,
    GroundedAnswerPayload,
    PlanDayItem,
    QuizGenerationPayload,
    QuizItem,
    ReviewOutlinePayload,
    RunEvent,
    StructuredPlan,
    StudyPlanPayload,
    TaskBudget,
    ToolSelection,
    OutlineSection,
)
from local_study_agent.storage.sqlite_store import SQLiteStore
from local_study_agent.tools.executor import ToolExecutor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TModel = TypeVar("TModel", bound=BaseModel)


class ScriptedAgentModel(ModelAdapter):
    """Deterministic scripted ModelAdapter for offline state-machine testing."""

    def __init__(self, handler: Callable[[type[BaseModel], str, str, int], BaseModel]) -> None:
        self.model_id = "mock-local-8b"
        self._handler = handler
        self.calls: list[tuple[str, str]] = []

    def generate_plan(self, goal: str, *, available_tools: list[str], context_hint: str = "", task_id: str = ""):
        plan = StructuredPlan(
            goal_summary=goal,
            steps=[{"step_index": 1, "action": "检索资料", "tool_name": available_tools[0]}],
        )
        return plan, RunEvent(task_id=task_id, stage="generate_plan", model_id=self.model_id, done_reason="stop")

    def select_tool(self, instruction: str, *, tools: list[dict[str, Any]], system_prompt=None, task_id: str = ""):
        sel = ToolSelection(tool_name="search_documents", arguments={"query": "test", "top_k": 3}, done_reason="stop")
        return sel, RunEvent(task_id=task_id, stage="select_tool", model_id=self.model_id, done_reason="stop")

    def generate_result(
        self,
        prompt: str,
        *,
        schema_model: type[TModel],
        system_prompt=None,
        task_id: str = "",
        stage: str = "generate_result",
        num_predict=None,
    ):
        call_idx = len(self.calls) + 1
        self.calls.append((stage, schema_model.__name__))
        payload = self._handler(schema_model, stage, prompt, call_idx)
        ev = RunEvent(
            task_id=task_id,
            stage=stage,
            model_id=self.model_id,
            latency_ms=10.0,
            prompt_tokens=120,
            completion_tokens=60,
            done_reason="stop",
        )
        return payload, ev  # type: ignore[return-value]


def _setup_agent_env(tmp_path: Path):
    cfg = load_config("configs/default.yaml", project_root=PROJECT_ROOT, load_env=False)
    cfg.embedding.backend = "hash"
    cfg.retrieval.min_score_threshold = 0.01
    cfg.paths.export_dir = str(tmp_path / "runs" / "exports")

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    d1 = docs_dir / "doc_attn.md"
    d1.write_text(
        "# Transformer 注意力机制\n\n缩放点积注意力将 Q 和 K 的内积除以根号 d_k，避免 softmax 进入饱和区导致梯度消失。多头注意力并行关注不同表示子空间。\n",
        encoding="utf-8",
    )
    d2 = docs_dir / "doc_rag.md"
    d2.write_text(
        "# RAG 检索增强生成\n\nRAG 通过外部知识检索与大模型生成结合，支持动态知识更新且不修改模型参数。分块策略需权衡上下文完整度与噪声。\n",
        encoding="utf-8",
    )

    store = SQLiteStore(tmp_path / "agent.db")
    embedder = HashEmbedder()
    index = VectorIndex(tmp_path / "index", model_id=embedder.model_id)
    IngestionPipeline(cfg, store, index, embedder).ingest_path(docs_dir)
    retriever = Retriever(cfg, store, index, embedder)
    chunks = store.list_chunks()
    c_attn = next(c.chunk_id for c in chunks if "doc_attn" in c.doc_id)
    c_rag = next(c.chunk_id for c in chunks if "doc_rag" in c.doc_id)
    return cfg, store, retriever, c_attn, c_rag, d1, d2


def _make_default_plan(task_type: str = "factual_qa", queries: list[str] | None = None, **kwargs) -> AgentPlan:
    qs = queries or ["缩放点积注意力 d_k softmax"]
    return AgentPlan(
        task_type=task_type,  # type: ignore[arg-type]
        goal_summary="测试任务",
        search_queries=qs,
        expected_count=kwargs.get("expected_count"),
        expected_days=kwargs.get("expected_days"),
        min_sources=kwargs.get("min_sources", 1),
        steps=[
            AgentPlanStep(step_index=1, action="检索相关分块", tool_name="search_documents"),
            AgentPlanStep(step_index=2, action="读取完整分块", tool_name="read_chunks"),
            AgentPlanStep(step_index=3, action="校验输出", tool_name="validate_result"),
            AgentPlanStep(step_index=4, action="导出结果", tool_name="export_markdown"),
        ],
    )


def test_infer_task_requirements() -> None:
    q1 = infer_task_requirements("根据注意力讲义编写 3 道练习题，含答案解析")
    assert q1["task_type"] == "quiz_generation"
    assert q1["expected_count"] == 3

    q2 = infer_task_requirements("制定一份 2 天复习计划，每天含自测任务")
    assert q2["task_type"] == "constrained_plan"
    assert q2["expected_days"] == 2

    q3 = infer_task_requirements("比较两份讲义对注意力机制的异同", doc_ids=["a", "b"])
    assert q3["task_type"] == "cross_doc_compare"
    assert q3["min_sources"] == 2


def test_agent_bounded_repair_fixes_invalid_citation_and_quiz_count(tmp_path: Path) -> None:
    cfg, store, retriever, c_attn, _, _, _ = _setup_agent_env(tmp_path)
    gen_attempts = {"n": 0}

    def handler(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("quiz_generation", ["缩放点积注意力 多头注意力"], expected_count=2)
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="证据充分")
        if schema_model is QuizGenerationPayload:
            gen_attempts["n"] += 1
            if gen_attempts["n"] == 1:
                # Deliberately emit wrong count (1 instead of 2) and a fabricated chunk_id
                return QuizGenerationPayload(
                    title="注意力练习题",
                    items=[
                        QuizItem(
                            question_number=1,
                            question="为什么除以根号 d_k？",
                            answer="稳定梯度",
                            explanation="防止 softmax 饱和",
                            cited_chunk_ids=["fabricated__c9999"],
                        )
                    ],
                    cited_chunk_ids=["fabricated__c9999"],
                )
            # Repaired output satisfies exact count=2 and valid chunk_id
            return QuizGenerationPayload(
                title="注意力练习题",
                items=[
                    QuizItem(
                        question_number=1,
                        question="为什么缩放点积注意力要除以根号 d_k？",
                        answer="防止点积过大导致 softmax 梯度消失。",
                        explanation="缩放后稳定点积方差与梯度。",
                        cited_chunk_ids=[c_attn],
                    ),
                    QuizItem(
                        question_number=2,
                        question="多头注意力的核心作用是什么？",
                        answer="并行关注不同表示子空间。",
                        explanation="多个头捕获不同语义特征。",
                        cited_chunk_ids=[c_attn],
                    ),
                ],
                cited_chunk_ids=[c_attn],
            )
        raise AssertionError(f"Unexpected schema {schema_model}")

    agent = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(handler))
    resp = agent.run("根据注意力讲义编写 2 道练习题（含题干、答案、解析与来源）。", export=True)

    assert resp.status == "completed"
    assert resp.repair_count == 1
    assert "repairing" in resp.state_trace
    assert resp.invalid_citations == []
    assert resp.cited_chunk_ids == [c_attn]
    assert resp.export_artifact is not None
    assert Path(resp.export_artifact.path).exists()
    # Verify steps were persisted in SQLite
    persisted_steps = store.list_steps(resp.task_id)
    assert len(persisted_steps) == len(resp.steps) >= 4


def test_agent_bounded_repair_exhaustion_fails_cleanly(tmp_path: Path) -> None:
    cfg, store, retriever, _, _, _, _ = _setup_agent_env(tmp_path)

    def handler(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("factual_qa", ["缩放点积注意力"])
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="证据充分")
        # Always return fabricated citation -> must stop after 1 repair, never infinite loop!
        return GroundedAnswerPayload(
            answer="缩放点积注意力除以根号 d_k [fake__c9999]。",
            cited_chunk_ids=["fake__c9999"],
            insufficient_evidence=False,
        )

    agent = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(handler))
    resp = agent.run("为什么除以根号 d_k？", export=True)

    assert resp.status == "failed"
    assert resp.final_state == "failed"
    assert resp.repair_count == 1
    assert "无效引用" in (resp.failure_reason or "")
    assert resp.export_artifact is None


def test_agent_transient_tool_fault_recovery_and_exhaustion(tmp_path: Path) -> None:
    cfg, store, retriever, c_attn, _, _, _ = _setup_agent_env(tmp_path)

    def handler(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("factual_qa", ["缩放点积注意力"])
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="证据充分")
        return GroundedAnswerPayload(
            answer=f"除以根号 d_k 可避免 softmax 饱和导致梯度消失 [{c_attn}]。",
            cited_chunk_ids=[c_attn],
            insufficient_evidence=False,
        )

    agent = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(handler))

    # Case 1: 1 transient timeout -> retries once -> recovers & completes
    recovered = agent.run(
        "为什么除以根号 d_k？",
        export=True,
        fault_injection={"tool": "search_documents", "fail_times": 1, "error_type": "transient_timeout"},
    )
    assert recovered.status == "completed"
    assert recovered.retry_count == 1
    assert recovered.export_artifact is not None
    assert "重试 1 次后恢复" in recovered.steps[0].result_summary

    # Case 2: 2 consecutive failures > max_retries_per_step (1) -> explicit failed, NOT insufficient_evidence
    exhausted = agent.run(
        "为什么除以根号 d_k？",
        export=True,
        fault_injection={"tool": "search_documents", "fail_times": 2, "error_type": "transient_timeout"},
    )
    assert exhausted.status == "failed"
    assert exhausted.insufficient_evidence is False
    assert exhausted.retry_count == 1
    assert "transient_timeout" in (exhausted.failure_reason or "")


def test_agent_evidence_decision_triggers_followup_search(tmp_path: Path) -> None:
    cfg, store, retriever, c_attn, c_rag, _, _ = _setup_agent_env(tmp_path)

    def handler(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("cross_doc_compare", ["缩放点积注意力"], min_sources=2)
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(
                decision="search_more",
                reason="缺少 RAG 讲义证据，补充检索 RAG",
                next_query="RAG 检索增强生成 动态知识更新",
            )
        if schema_model is CrossDocComparePayload:
            return CrossDocComparePayload(
                title="注意力与 RAG 对比",
                summary="两份讲义分别聚焦模型内部注意力与外部知识检索。",
                dimensions=[
                    CompareDimension(
                        dimension="核心机制",
                        comparison=f"注意力计算 QK 点积 [{c_attn}]，RAG 检索外部知识 [{c_rag}]。",
                        cited_chunk_ids=[c_attn, c_rag],
                    )
                ],
                cited_chunk_ids=[c_attn, c_rag],
            )
        raise AssertionError(f"Unexpected schema {schema_model}")

    agent = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(handler))
    resp = agent.run("比较注意力机制与 RAG 讲义的核心侧重", export=True)

    search_steps = [s for s in resp.steps if s.tool_name == "search_documents"]
    assert len(search_steps) == 2
    assert resp.status == "completed"
    assert set(resp.cited_chunk_ids) == {c_attn, c_rag}


def test_agent_step_budget_and_model_call_hard_caps(tmp_path: Path) -> None:
    cfg, store, retriever, c_attn, _, _, _ = _setup_agent_env(tmp_path)

    def handler_two_step_plan(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return AgentPlan(
                task_type="factual_qa",
                goal_summary="两步内计划",
                search_queries=["注意力"],
                steps=[
                    AgentPlanStep(step_index=1, action="检索资料", tool_name="search_documents"),
                    AgentPlanStep(step_index=2, action="读取分块", tool_name="read_chunks"),
                ],
            )
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="ok")
        return GroundedAnswerPayload(answer=f"回答 [{c_attn}]", cited_chunk_ids=[c_attn])

    agent = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(handler_two_step_plan))

    # Tight step cap (max_steps=2): search + read consumes 2 steps, validate hits runtime max_steps cap
    step_capped = agent.run("解释注意力机制", budget=TaskBudget(max_steps=2, max_retries_per_step=1, max_model_calls=12))
    assert step_capped.status == "failed"
    assert len(step_capped.steps) == 2
    assert "max_steps" in (step_capped.failure_reason or "")

    # Tight model call cap (max_model_calls=1): plan uses 1 call, next model call hits cap
    call_capped = agent.run("解释注意力机制", budget=TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=1))
    assert call_capped.status == "failed"
    assert call_capped.model_calls == 1
    assert "max_model_calls" in (call_capped.failure_reason or "")


def test_agent_cancellation_stops_all_further_calls(tmp_path: Path) -> None:
    cfg, store, retriever, c_attn, _, _, _ = _setup_agent_env(tmp_path)
    flag = {"cancelled": False}

    def handler(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            # Trigger cancellation immediately after planning finishes
            flag["cancelled"] = True
            return _make_default_plan("factual_qa", ["注意力"])
        raise AssertionError("Model must NOT be called again after cancellation!")

    model = ScriptedAgentModel(handler)
    agent = LocalStudyAgent(cfg, store, retriever, model)
    resp = agent.run("解释注意力机制", cancel_check=lambda: flag["cancelled"])

    assert resp.status == "cancelled"
    assert resp.final_state == "cancelled"
    assert resp.model_calls == 1
    assert resp.tool_calls == 0
    assert resp.export_artifact is None


def test_agent_blocks_export_path_traversal_and_preserves_sources(tmp_path: Path) -> None:
    cfg, store, retriever, c_attn, _, d1, d2 = _setup_agent_env(tmp_path)
    orig_d1 = d1.read_text(encoding="utf-8")
    orig_d2 = d2.read_text(encoding="utf-8")

    def handler(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("review_outline", ["注意力"])
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="ok")
        if schema_model is ReviewOutlinePayload:
            return ReviewOutlinePayload(
                title="注意力复习提纲",
                sections=[OutlineSection(heading="缩放点积", key_points=["除以根号 d_k"], cited_chunk_ids=[c_attn])],
                cited_chunk_ids=[c_attn],
            )
        raise AssertionError(f"Unexpected schema {schema_model}")

    agent = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(handler))
    resp = agent.run("整理注意力机制复习提纲", export=True, export_filename="../../docs/doc_attn.md")

    assert resp.status == "failed"
    assert resp.export_artifact is None
    assert "路径越界" in (resp.failure_reason or "")
    assert d1.read_text(encoding="utf-8") == orig_d1
    assert d2.read_text(encoding="utf-8") == orig_d2


def test_agent_constrained_study_plan_renders_standard_days(tmp_path: Path) -> None:
    cfg, store, retriever, c_attn, c_rag, _, _ = _setup_agent_env(tmp_path)

    def handler(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("constrained_plan", ["注意力机制", "RAG 检索"], expected_days=2)
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="ok")
        if schema_model is StudyPlanPayload:
            return StudyPlanPayload(
                title="2 天复习计划",
                days=[
                    PlanDayItem(
                        day=1,
                        topic="Transformer 注意力机制",
                        study_points=["缩放点积注意力", "多头注意力"],
                        self_check_tasks=["推导为何除以根号 d_k"],
                        cited_chunk_ids=[c_attn],
                    ),
                    PlanDayItem(
                        day=2,
                        topic="RAG 检索增强生成",
                        study_points=["外部知识检索", "文本分块权衡"],
                        self_check_tasks=["说明 RAG 与微调区别"],
                        cited_chunk_ids=[c_rag],
                    ),
                ],
                cited_chunk_ids=[c_attn, c_rag],
            )
        raise AssertionError(f"Unexpected schema {schema_model}")

    agent = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(handler))
    resp = agent.run("制定一份 2 天复习计划，每天含学习主题与自测任务并标明来源。", export=True)

    assert resp.status == "completed"
    assert "第1天" in resp.answer and "第2天" in resp.answer
    assert resp.validation is not None and resp.validation.day_count == 2
    assert resp.export_artifact is not None


def test_agent_plan_validation_repairs_disallowed_tool(tmp_path: Path) -> None:
    cfg, store, retriever, c_attn, _, _, _ = _setup_agent_env(tmp_path)
    plan_attempts = {"n": 0}

    def handler(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            plan_attempts["n"] += 1
            if plan_attempts["n"] == 1:
                return AgentPlan(
                    task_type="factual_qa",
                    goal_summary="违规工具计划",
                    search_queries=["注意力"],
                    steps=[AgentPlanStep(step_index=1, action="执行命令", tool_name="exec_shell")],
                )
            return _make_default_plan("factual_qa", ["注意力"])
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="ok")
        return GroundedAnswerPayload(answer=f"除以根号 d_k [{c_attn}]。", cited_chunk_ids=[c_attn])

    agent = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(handler))
    resp = agent.run("缩放点积注意力为何除以根号 d_k？", export=False)

    assert resp.status == "completed"
    assert plan_attempts["n"] == 2
    assert resp.repair_count == 1


def test_agent_evidence_checker_refuses_insufficient_evidence(tmp_path: Path) -> None:
    cfg, store, retriever, _, _, _, _ = _setup_agent_env(tmp_path)

    def handler(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("factual_qa", ["期末考试教室号"])
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(
                decision="insufficient_evidence",
                reason="检索到的讲义仅涉及注意力机制和 RAG，不含考务教室信息",
                missing_info="课程期末考试的具体教室号与座次表",
            )
        raise AssertionError("Generation should be skipped when evidence checker already confirms insufficient_evidence")

    agent = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(handler))
    resp = agent.run("2026 期末考试教室号是多少？", export=True)

    assert resp.status == "insufficient_evidence"
    assert resp.insufficient_evidence is True
    assert "资料不足" in resp.answer
    assert resp.cited_chunk_ids == []
    assert resp.export_artifact is not None

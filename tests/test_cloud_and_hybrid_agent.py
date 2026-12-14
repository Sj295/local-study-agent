"""Offline integration tests for PR3 local/hybrid/cloud Agent modes, Router v1 T1/T2/T3 escalation, and budget gates."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_study_agent.agent.router import (
    TRIGGER_V1_STRUCTURED_INVALID,
    TRIGGER_V1_TOOL_FAILED,
    TRIGGER_V1_VALIDATION_FAILED,
)
from local_study_agent.agent.state_machine import LocalStudyAgent
from local_study_agent.budget import ExperimentBudgetLedger
from local_study_agent.config import load_config
from local_study_agent.evaluation.agent_eval import build_abcd_comparison
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.models.cloud import CloudOpenAIAdapter
from local_study_agent.models.ollama import ModelOutputValidationError
from local_study_agent.retrieval.embedder import HashEmbedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.models.base import ModelAdapter
from local_study_agent.schemas import (
    AgentPlan,
    AgentPlanStep,
    EvidenceDecisionPayload,
    GroundedAnswerPayload,
    QuizGenerationPayload,
    QuizItem,
    RunEvent,
    StructuredPlan,
    TaskBudget,
    ToolSelection,
)
from local_study_agent.storage.sqlite_store import SQLiteStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ScriptedAgentModel(ModelAdapter):
    def __init__(self, handler) -> None:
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
        self, prompt: str, *, schema_model, system_prompt=None, task_id: str = "", stage: str = "gen", num_predict=None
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
        return payload, ev


def _make_default_plan(task_type: str = "factual_qa", queries: list[str] | None = None, **kwargs) -> AgentPlan:
    return AgentPlan(
        task_type=task_type,  # type: ignore[arg-type]
        goal_summary="测试任务",
        search_queries=queries or ["缩放点积注意力"],
        expected_count=kwargs.get("expected_count"),
        expected_days=kwargs.get("expected_days"),
        min_sources=kwargs.get("min_sources", 1),
        steps=[
            AgentPlanStep(step_index=1, action="检索资料", tool_name="search_documents"),
            AgentPlanStep(step_index=2, action="读取分块", tool_name="read_chunks"),
            AgentPlanStep(step_index=3, action="校验输出", tool_name="validate_result"),
            AgentPlanStep(step_index=4, action="导出结果", tool_name="export_markdown"),
        ],
    )


def _setup_pr3_env(tmp_path: Path):
    cfg = load_config("configs/default.yaml", project_root=PROJECT_ROOT, load_env=False)
    cfg.embedding.backend = "hash"
    cfg.retrieval.min_score_threshold = 0.01
    cfg.paths.export_dir = str(tmp_path / "runs" / "exports")
    cfg.cloud_model.enabled = True
    cfg.cloud_model.max_requests_per_task = 2
    cfg.cloud_model.max_budget_cny = 0.50
    cfg.cloud_model.max_context_chunks_to_cloud = 3

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, 5):
        (docs_dir / f"doc_extra_{i}.md").write_text(
            f"# 课程补充讲义 {i}\n\n"
            + (f"这是第 {i} 份关于大模型推理与训练的详细讲义内容，包含多段知识点与公式推导。" * 25),
            encoding="utf-8",
        )
    (docs_dir / "doc_attn.md").write_text(
        "# Transformer 注意力机制\n\n缩放点积注意力将 Q 和 K 的内积除以根号 d_k，避免 softmax 进入饱和区导致梯度消失。多头注意力并行关注不同表示子空间。\n",
        encoding="utf-8",
    )

    store = SQLiteStore(tmp_path / "agent_pr3.db")
    embedder = HashEmbedder()
    index = VectorIndex(tmp_path / "index", model_id=embedder.model_id)
    IngestionPipeline(cfg, store, index, embedder).ingest_path(docs_dir)
    retriever = Retriever(cfg, store, index, embedder)
    chunks = store.list_chunks()
    c_attn = next(c.chunk_id for c in chunks if "doc_attn" in c.doc_id)
    return cfg, store, retriever, chunks, c_attn


def _first_available_cid(prompt: str, fallback: str) -> str:
    m = re.search(r"可用 chunk_id 列表：\[([^\]]+)\]", prompt)
    if m:
        return m.group(1).split(",")[0].strip().strip("'\"")
    return fallback


def _make_cloud_mock(
    c_attn: str,
    *,
    mode: str = "ok",
    calls_counter: dict[str, int] | None = None,
) -> httpx.MockTransport:
    counter = calls_counter if calls_counter is not None else {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        counter["n"] += 1
        if mode == "timeout":
            raise httpx.ReadTimeout("simulated cloud timeout", request=request)
        if mode == "http_500":
            return httpx.Response(500, text="simulated server error")

        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        cid = _first_available_cid(user_msg, c_attn)

        if "AgentPlan" in user_msg:
            obj: dict[str, Any] = {
                "task_type": "quiz_generation" if "练习题" in user_msg else "factual_qa",
                "goal_summary": "云端生成计划",
                "search_queries": ["缩放点积注意力 根号 d_k"],
                "expected_count": 2 if "2 道" in user_msg else None,
                "expected_days": None,
                "min_sources": 1,
                "steps": [
                    {"step_index": 1, "tool_name": "search_documents", "action": "检索讲义"},
                    {"step_index": 2, "tool_name": "read_chunks", "action": "读取完整分块"},
                    {"step_index": 3, "tool_name": "validate_result", "action": "校验结果"},
                    {"step_index": 4, "tool_name": "export_markdown", "action": "导出成果"},
                ],
            }
        elif "EvidenceDecisionPayload" in user_msg:
            obj = {
                "decision": "generate",
                "reason": "已检索到足够证据",
                "next_query": "",
                "chunk_ids_to_read": [],
                "missing_info": "",
            }
        elif mode == "bad_cite_once" and counter["n"] == 1:
            obj = {
                "answer": "云端首次也输出了无效引用 [cloud_fake__c9999]。",
                "cited_chunk_ids": ["cloud_fake__c9999"],
                "insufficient_evidence": False,
                "missing_info": "",
            }
        elif mode == "always_bad_cite":
            obj = {
                "answer": "云端持续输出无效引用 [cloud_fake__c9999]。",
                "cited_chunk_ids": ["cloud_fake__c9999"],
                "insufficient_evidence": False,
                "missing_info": "",
            }
        elif "练习题" in user_msg:
            obj = {
                "title": "注意力练习题（云端生成）",
                "items": [
                    {
                        "question_number": 1,
                        "question": "缩放点积注意力为何除以根号 d_k？",
                        "answer": "防止 softmax 饱和导致梯度消失。",
                        "explanation": "控制内积方差。",
                        "cited_chunk_ids": [cid],
                    },
                    {
                        "question_number": 2,
                        "question": "多头注意力的作用是什么？",
                        "answer": "并行关注不同表示子空间。",
                        "explanation": "多投影空间拼接提升表达力。",
                        "cited_chunk_ids": [cid],
                    },
                ],
                "cited_chunk_ids": [cid],
                "insufficient_evidence": False,
                "missing_info": "",
            }
        else:
            obj = {
                "answer": f"云端回答：缩放点积注意力除以根号 d_k 以避免 softmax 饱和 [{cid}]。",
                "cited_chunk_ids": [cid],
                "insufficient_evidence": False,
                "missing_info": "",
            }
        return httpx.Response(
            200,
            json={
                "model": "deepseek-v4.1-flash-1017",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 800, "completion_tokens": 200, "total_tokens": 1000},
            },
        )

    return httpx.MockTransport(handler)


def test_hybrid_local_independent_completion_makes_zero_cloud_calls(tmp_path: Path) -> None:
    cfg, store, retriever, _, c_attn = _setup_pr3_env(tmp_path)
    http_hits = {"n": 0}
    cloud = CloudOpenAIAdapter(cfg.cloud_model, api_key="sk-fake", transport=_make_cloud_mock(c_attn, calls_counter=http_hits))

    def local_handler(schema_model, stage, prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("factual_qa", ["缩放点积注意力"])
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="ok")
        cid = _first_available_cid(prompt, c_attn)
        return GroundedAnswerPayload(answer=f"本地回答 [{cid}]", cited_chunk_ids=[cid])

    agent = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(local_handler), cloud_model=cloud)
    resp = agent.run("缩放点积注意力为什么要除以根号 d_k？", execution_mode="hybrid", export=True)

    assert resp.status == "completed"
    assert resp.completion_source == "local_only"
    assert resp.cloud_calls == 0
    assert resp.cost_cny == 0.0
    assert http_hits["n"] == 0
    assert resp.cloud_uploaded_chunks == []


def test_hybrid_t3_validation_failure_escalates_validates_and_completes_with_minimal_scope(tmp_path: Path) -> None:
    cfg, store, retriever, all_chunks, c_attn = _setup_pr3_env(tmp_path)
    assert len(all_chunks) > cfg.cloud_model.max_context_chunks_to_cloud
    http_hits = {"n": 0}
    cloud = CloudOpenAIAdapter(cfg.cloud_model, api_key="sk-fake", transport=_make_cloud_mock(c_attn, calls_counter=http_hits))

    def local_always_bad_quiz(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("quiz_generation", ["缩放点积注意力"], expected_count=2)
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="ok")
        # Both initial & local repair return invalid citation + wrong count (1 != 2)
        return QuizGenerationPayload(
            title="本地错题",
            items=[
                QuizItem(
                    question_number=1,
                    question="q1",
                    answer="a1",
                    explanation="e1",
                    cited_chunk_ids=["fake_local__c999"],
                )
            ],
            cited_chunk_ids=["fake_local__c999"],
        )

    agent = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(local_always_bad_quiz), cloud_model=cloud)
    resp = agent.run("根据注意力讲义编写 2 道练习题（含答案解析与来源）。", execution_mode="hybrid", export=True)

    assert resp.status == "completed"
    assert resp.completion_source == "cloud_escalated"
    assert "escalating" in resp.state_trace
    assert resp.cloud_calls == 1
    assert http_hits["n"] == 1
    assert resp.cost_cny > 0.0
    assert resp.invalid_citations == []
    assert len(resp.escalations) == 1
    assert resp.escalations[0].trigger_code == TRIGGER_V1_VALIDATION_FAILED
    assert resp.escalations[0].succeeded is True
    # Minimal context guarantee: only up to max_context_chunks_to_cloud (3) chunks uploaded, NOT entire library!
    assert 1 <= len(resp.cloud_uploaded_chunks) <= cfg.cloud_model.max_context_chunks_to_cloud
    assert len(resp.cloud_uploaded_chunks) < len(all_chunks)
    assert resp.export_artifact is not None
    exported_text = Path(resp.export_artifact.path).read_text(encoding="utf-8")
    assert "云端升级完成" in exported_text
    assert "deepseek-v4.1-flash-1017" in exported_text


def test_hybrid_t1_structured_invalid_and_t2_disallowed_tool_escalations(tmp_path: Path) -> None:
    cfg, store, retriever, _, c_attn = _setup_pr3_env(tmp_path)
    cloud = CloudOpenAIAdapter(cfg.cloud_model, api_key="sk-fake", transport=_make_cloud_mock(c_attn))

    # T1: local structured output parse fails twice -> cloud escalates -> validates -> completes
    def local_t1_handler(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("factual_qa", ["缩放点积注意力"])
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="ok")
        raise ModelOutputValidationError("本地 JSON 解析失败")

    agent_t1 = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(local_t1_handler), cloud_model=cloud)
    resp_t1 = agent_t1.run("为什么除以根号 d_k？", execution_mode="hybrid", export=True)
    assert resp_t1.status == "completed"
    assert resp_t1.completion_source == "cloud_escalated"
    assert resp_t1.cloud_calls == 1
    assert resp_t1.escalations[0].trigger_code == TRIGGER_V1_STRUCTURED_INVALID

    # T2: local plan outputs disallowed tool twice -> cloud escalates plan -> local completes rest
    def local_t2_handler(schema_model, stage, prompt, _idx):
        if schema_model is AgentPlan:
            return AgentPlan(
                task_type="factual_qa",
                goal_summary="越权计划",
                search_queries=["缩放点积注意力"],
                steps=[AgentPlanStep(step_index=1, action="越权命令", tool_name="exec_shell")],
            )
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="ok")
        cid = _first_available_cid(prompt, c_attn)
        return GroundedAnswerPayload(answer=f"本地依据云端计划完成回答 [{cid}]。", cited_chunk_ids=[cid])

    agent_t2 = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(local_t2_handler), cloud_model=cloud)
    resp_t2 = agent_t2.run("为什么除以根号 d_k？", execution_mode="hybrid", export=True)
    assert resp_t2.status == "completed"
    assert resp_t2.completion_source == "cloud_escalated"
    assert resp_t2.cloud_calls == 1
    assert resp_t2.escalations[0].trigger_code == TRIGGER_V1_TOOL_FAILED
    assert resp_t2.cloud_uploaded_chunks == []  # Plan escalation uploads zero chunk bodies!


def test_hybrid_cloud_output_also_validated_and_bounded_to_max_2_calls(tmp_path: Path) -> None:
    cfg, store, retriever, _, c_attn = _setup_pr3_env(tmp_path)

    def local_bad(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("factual_qa", ["缩放点积注意力"])
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="ok")
        return GroundedAnswerPayload(answer="本地虚假引用 [bad__c1]", cited_chunk_ids=["bad__c1"])

    # Case A: Cloud fails validation on 1st call, fixes on 2nd call -> completes at cloud_calls=2
    hits_a = {"n": 0}
    cloud_fix_on_2nd = CloudOpenAIAdapter(
        cfg.cloud_model, api_key="sk-fake", transport=_make_cloud_mock(c_attn, mode="bad_cite_once", calls_counter=hits_a)
    )
    agent_a = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(local_bad), cloud_model=cloud_fix_on_2nd)
    resp_a = agent_a.run("为什么除以根号 d_k？", execution_mode="hybrid")
    assert resp_a.status == "completed"
    assert resp_a.cloud_calls == 2
    assert hits_a["n"] == 2

    # Case B: Cloud ALWAYS returns invalid citation -> stops at max_cloud_calls=2, explicit failed!
    hits_b = {"n": 0}
    cloud_always_bad = CloudOpenAIAdapter(
        cfg.cloud_model,
        api_key="sk-fake",
        transport=_make_cloud_mock(c_attn, mode="always_bad_cite", calls_counter=hits_b),
    )
    agent_b = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(local_bad), cloud_model=cloud_always_bad)
    resp_b = agent_b.run("为什么除以根号 d_k？", execution_mode="hybrid")
    assert resp_b.status == "failed"
    assert resp_b.cloud_calls == 2
    assert hits_b["n"] == 2


def test_hybrid_zero_budget_disabled_timeout_http_error_and_non_escalation_guards(tmp_path: Path) -> None:
    cfg, store, retriever, _, c_attn = _setup_pr3_env(tmp_path)

    def local_bad(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("factual_qa", ["缩放点积注意力"])
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="ok")
        return GroundedAnswerPayload(answer="虚假引用 [bad__c1]", cited_chunk_ids=["bad__c1"])

    # 1. Zero budget -> 0 HTTP calls
    hits_zero = {"n": 0}
    cloud_ok = CloudOpenAIAdapter(cfg.cloud_model, api_key="sk-fake", transport=_make_cloud_mock(c_attn, calls_counter=hits_zero))
    agent = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(local_bad), cloud_model=cloud_ok)
    resp_zero = agent.run(
        "为什么除以根号 d_k？",
        execution_mode="hybrid",
        budget=TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.0),
    )
    assert resp_zero.status == "failed"
    assert resp_zero.cloud_calls == 0
    assert hits_zero["n"] == 0
    assert resp_zero.escalations[0].denied_reason == "zero_budget"

    # 2. Cloud disabled in config -> 0 HTTP calls
    cfg_off = cfg.model_copy(deep=True)
    cfg_off.cloud_model.enabled = False
    agent_off = LocalStudyAgent(cfg_off, store, retriever, ScriptedAgentModel(local_bad), cloud_model=cloud_ok)
    resp_off = agent_off.run("为什么除以根号 d_k？", execution_mode="hybrid")
    assert resp_off.status == "failed"
    assert resp_off.cloud_calls == 0
    assert hits_zero["n"] == 0
    assert resp_off.escalations[0].denied_reason == "cloud_disabled"

    # 3. Cloud timeout -> conservative cost charged, 1 call only, explicit failed
    hits_to = {"n": 0}
    cloud_to = CloudOpenAIAdapter(cfg.cloud_model, api_key="sk-fake", transport=_make_cloud_mock(c_attn, mode="timeout", calls_counter=hits_to))
    agent_to = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(local_bad), cloud_model=cloud_to)
    resp_to = agent_to.run("为什么除以根号 d_k？", execution_mode="hybrid")
    assert resp_to.status == "failed"
    assert resp_to.cloud_calls == 1
    assert hits_to["n"] == 1
    assert resp_to.cost_cny > 0.0
    assert "timeout" in (resp_to.failure_reason or "")

    # 4. Cloud HTTP 500 -> explicit failed, 1 call consumed
    hits_500 = {"n": 0}
    cloud_500 = CloudOpenAIAdapter(cfg.cloud_model, api_key="sk-fake", transport=_make_cloud_mock(c_attn, mode="http_500", calls_counter=hits_500))
    agent_500 = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(local_bad), cloud_model=cloud_500)
    resp_500 = agent_500.run("为什么除以根号 d_k？", execution_mode="hybrid")
    assert resp_500.status == "failed"
    assert resp_500.cloud_calls == 1
    assert hits_500["n"] == 1

    # 5. Insufficient evidence MUST NOT escalate to cloud
    hits_ins = {"n": 0}
    cloud_ins = CloudOpenAIAdapter(cfg.cloud_model, api_key="sk-fake", transport=_make_cloud_mock(c_attn, calls_counter=hits_ins))

    def local_refuse(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("factual_qa", ["教室号 座次表"])
        return EvidenceDecisionPayload(decision="insufficient_evidence", reason="资料未提及考试教室", missing_info="缺少考场信息")

    agent_ins = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(local_refuse), cloud_model=cloud_ins)
    resp_ins = agent_ins.run("查出本课程期末考试教室号", execution_mode="hybrid")
    assert resp_ins.status == "insufficient_evidence"
    assert resp_ins.completion_source == "local_only"
    assert resp_ins.cloud_calls == 0
    assert hits_ins["n"] == 0

    # 6. Exhausted runtime tool fault MUST NOT escalate to cloud to fabricate data
    resp_fault = agent_ins.run(
        "为什么除以根号 d_k？",
        execution_mode="hybrid",
        fault_injection={"tool": "search_documents", "fail_times": 2, "error_type": "transient_timeout"},
    )
    assert resp_fault.status == "failed"
    assert resp_fault.cloud_calls == 0
    assert hits_ins["n"] == 0


def test_cloud_mode_group_d_and_local_mode_isolation(tmp_path: Path) -> None:
    cfg, store, retriever, _, c_attn = _setup_pr3_env(tmp_path)
    http_hits = {"n": 0}
    exp_ledger = ExperimentBudgetLedger(max_cost_cny=50.0, pricing=cfg.cloud_model.pricing)
    cloud = CloudOpenAIAdapter(cfg.cloud_model, api_key="sk-fake", transport=_make_cloud_mock(c_attn, calls_counter=http_hits))

    # Group D (cloud mode): runs entire state machine on cloud adapter + local restricted tools
    agent_d = LocalStudyAgent(cfg, store, retriever, model=None, cloud_model=cloud, experiment_ledger=exp_ledger)
    resp_d = agent_d.run("根据注意力讲义编写 2 道练习题（含答案解析与来源）。", execution_mode="cloud", export=True)
    assert resp_d.status == "completed"
    assert resp_d.mode == "cloud_agent_group_d"
    assert resp_d.completion_source == "cloud_only"
    assert resp_d.local_model_calls == 0
    assert resp_d.cloud_calls == http_hits["n"] == 3  # plan + check_evidence + generate
    assert resp_d.cost_cny > 0.0
    assert exp_ledger.spent_cny == pytest.approx(resp_d.cost_cny, abs=1e-6)
    assert resp_d.export_artifact is not None

    # Local mode NEVER calls cloud even when cloud_model.enabled=True and local fails!
    hits_before = http_hits["n"]

    def local_fail(schema_model, stage, _prompt, _idx):
        if schema_model is AgentPlan:
            return _make_default_plan("factual_qa", ["缩放点积注意力"])
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="ok")
        return GroundedAnswerPayload(answer="fake [bad__c1]", cited_chunk_ids=["bad__c1"])

    agent_b = LocalStudyAgent(cfg, store, retriever, ScriptedAgentModel(local_fail), cloud_model=cloud)
    resp_b = agent_b.run("为什么除以根号 d_k？", execution_mode="local")
    assert resp_b.status == "failed"
    assert resp_b.cloud_calls == 0
    assert http_hits["n"] == hits_before


def test_build_abcd_comparison_recomputes_subset_cleanly(tmp_path: Path) -> None:
    bench_path = tmp_path / "bench.json"
    bench_path.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "id": "t1",
                        "category": "factual_qa",
                        "query": "q1",
                        "expect_refusal": False,
                        "output_constraints": {"require_citations": True},
                        "required_answer_keywords": ["注意力"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    ga = tmp_path / "a.json"
    gb = tmp_path / "b.json"
    gc = tmp_path / "c.json"
    gd = tmp_path / "d.json"
    ga.write_text(
        json.dumps(
            {
                "group_a_summary": {"model": "qwen3:8b"},
                "group_a_results": [
                    {
                        "id": "t1",
                        "answer": "注意力 [c1]",
                        "cited_chunk_ids": ["c1"],
                        "invalid_citations": [],
                        "insufficient_evidence": False,
                        "truncated": False,
                        "doc_recall_at_k": 1.0,
                        "program_check_passed": True,
                        "prompt_tokens": 500,
                        "completion_tokens": 100,
                        "latency_ms": 1000.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    agent_rec = {
        "id": "t1",
        "expect_refusal": False,
        "doc_recall_all": 1.0,
        "cited_chunk_ids": ["c1"],
        "invalid_citations": [],
        "program_check_passed": True,
        "strict_check_passed": True,
        "strict_check_issues": [],
        "tool_calls": 4,
        "tool_calls_valid": 4,
        "exported": True,
        "model_calls": 3,
        "local_model_calls": 3,
        "cloud_calls": 0,
        "repair_count": 0,
        "prompt_tokens_local": 1200,
        "completion_tokens_local": 300,
        "prompt_tokens_cloud": 0,
        "completion_tokens_cloud": 0,
        "cost_cny": 0.0,
        "completion_source": "local_only",
        "latency_ms": 3000.0,
    }
    gb.write_text(json.dumps({"group_b_summary": {"model": "qwen3:8b"}, "group_b_results": [agent_rec]}), encoding="utf-8")
    gc.write_text(
        json.dumps(
            {
                "group_c_summary": {"local_model": "qwen3:8b", "cloud_model": "deepseek-v4.1-flash-1017", "price_date": "2026-12-08"},
                "group_c_results": [agent_rec],
            }
        ),
        encoding="utf-8",
    )
    d_rec = {
        **agent_rec,
        "local_model_calls": 0,
        "cloud_calls": 3,
        "prompt_tokens_local": 0,
        "completion_tokens_local": 0,
        "prompt_tokens_cloud": 1200,
        "completion_tokens_cloud": 300,
        "cost_cny": 0.0048,
        "completion_source": "cloud_only",
        "latency_ms": 1800.0,
    }
    gd.write_text(
        json.dumps(
            {
                "group_d_summary": {"cloud_model": "deepseek-v4.1-flash-1017", "price_date": "2026-12-08"},
                "group_d_results": [d_rec],
            }
        ),
        encoding="utf-8",
    )

    out = tmp_path / "abcd.json"
    comp = build_abcd_comparison(
        bench_path=bench_path,
        group_a_path=ga,
        group_b_path=gb,
        group_c_path=gc,
        group_d_path=gd,
        output_path=out,
        task_ids=["t1"],
    )
    assert comp["compared_tasks"] == 1
    assert comp["group_c"]["local_independent_completion_rate"] == 1.0
    assert comp["group_d"]["cost_cny_total"] == pytest.approx(0.0048, abs=1e-6)
    assert out.exists()

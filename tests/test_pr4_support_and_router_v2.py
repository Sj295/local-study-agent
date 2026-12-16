"""Offline unit tests for PR4: dev_23 intent priority, check_support tool/metrics, and Router v2 (T4/T5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from local_study_agent.agent.router import (
    TRIGGER_V1_VALIDATION_FAILED,
    TRIGGER_V2_LOW_RETRIEVAL_CONFIDENCE,
    TRIGGER_V2_SUPPORT_UNSUPPORTED,
    RouterV1,
    RouterV2,
    create_router,
)
from local_study_agent.agent.state_machine import (
    LocalStudyAgent,
    infer_task_requirements,
    render_payload_to_markdown,
)
from local_study_agent.agent.support_checker import (
    SupportChecker,
    compute_support_checker_metrics,
    extract_key_claims,
)
from local_study_agent.budget import BudgetLedger
from local_study_agent.config import AppConfig, RouterV2Config, SupportCheckConfig
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.models.base import ModelAdapter
from local_study_agent.retrieval.embedder import HashEmbedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.schemas import (
    AgentPlan,
    AgentPlanStep,
    BatchSupportJudgeItem,
    BatchSupportJudgePayload,
    Chunk,
    CompareDimension,
    CrossDocComparePayload,
    EvidenceDecisionPayload,
    GroundedAnswerPayload,
    OutlineSection,
    PlanDayItem,
    QueryRewritePayload,
    ReviewOutlinePayload,
    RunEvent,
    StudyPlanPayload,
    SupportJudgePayload,
    TaskBudget,
)
from local_study_agent.storage.sqlite_store import SQLiteStore
from local_study_agent.tools.executor import ToolExecutor
from local_study_agent.tools.registry import TOOL_ALLOWLIST

TModel = TypeVar("TModel", bound=BaseModel)


class _ScriptedAdapter(ModelAdapter):
    def __init__(self, model_id: str, handler) -> None:
        self.model_id = model_id
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def health_check(self) -> dict[str, Any]:
        return {"reachable": True, "model_installed": True}

    def generate_plan(self, goal: str, *, available_tools: list[str], context_hint: str = "", task_id: str = ""):
        raise NotImplementedError

    def select_tool(self, instruction: str, *, tools: list[dict[str, Any]], system_prompt: str | None = None, task_id: str = ""):
        raise NotImplementedError

    def generate_result(
        self,
        prompt: str,
        *,
        schema_model: type[TModel],
        system_prompt: str | None = None,
        task_id: str = "",
        stage: str = "generate_result",
        num_predict: int | None = None,
    ) -> tuple[TModel, RunEvent]:
        self.calls.append({"stage": stage, "schema": schema_model.__name__, "prompt": prompt})
        parsed = self.handler(schema_model, stage, prompt, len(self.calls))
        ev = RunEvent(
            task_id=task_id,
            stage=stage,
            model_id=self.model_id,
            latency_ms=5.0,
            prompt_tokens=180,
            completion_tokens=60,
            done_reason="stop",
        )
        return parsed, ev


def _build_env(tmp_path: Path) -> tuple[AppConfig, SQLiteStore, Retriever, str]:
    doc_file = tmp_path / "transformer_notes.md"
    doc_file.write_text(
        "# Transformer 注意力机制与架构\n\n"
        "缩放点积注意力将 Q 与 K 的转置点积后除以根号 d_k，避免输入过大进入 softmax 饱和区导致梯度消失。\n\n"
        "多头注意力将输入映射到多个子空间并行计算注意力，最后拼接并做线性投影。\n",
        encoding="utf-8",
    )
    cfg = AppConfig(project_root=str(tmp_path))
    cfg.embedding.backend = "hash"
    cfg.retrieval.min_score_threshold = 0.05
    cfg.paths.db_path = str(tmp_path / "lib.db")
    cfg.paths.index_dir = str(tmp_path / "idx")
    cfg.paths.export_dir = str(tmp_path / "exports")

    store = SQLiteStore(Path(cfg.paths.db_path))
    embedder = HashEmbedder()
    index = VectorIndex(Path(cfg.paths.index_dir), model_id=embedder.model_id)
    IngestionPipeline(cfg, store, index, embedder).ingest_file(doc_file)
    retriever = Retriever(cfg, store, index, embedder)
    cid = store.list_chunks()[0].chunk_id
    return cfg, store, retriever, cid


def test_dev23_intent_priority_and_all_dev30_categories() -> None:
    # Exact dev_23 query that failed in PR2/PR3 due to incidental "自测题方向"
    q_dev23 = (
        "根据智能体系列讲义制定一份 2 天学习计划：第1天学习智能体基础与经典范式，"
        "第2天学习记忆检索与通信协议，每天写明复习目标和自测题方向并标明来源。"
    )
    req_plain = infer_task_requirements(q_dev23)
    assert req_plain["task_type"] == "constrained_plan"
    assert req_plain["expected_days"] == 2

    req_explicit = infer_task_requirements(q_dev23, explicit={"require_citations": True, "days": 2})
    assert req_explicit["task_type"] == "constrained_plan"
    assert req_explicit["expected_days"] == 2

    # Quiz tasks still route cleanly to quiz_generation
    q_quiz = "根据注意力机制相关讲义编写 3 道概念练习题，每题给出题干、正确答案和简短解析。"
    req_quiz = infer_task_requirements(q_quiz)
    assert req_quiz["task_type"] == "quiz_generation"
    assert req_quiz["expected_count"] == 3

    # Standalone "自测题" without plan still maps to quiz_generation
    q_self = "请根据 RAG 讲义出 2 道自测题并附答案与解析。"
    req_self = infer_task_requirements(q_self)
    assert req_self["task_type"] == "quiz_generation"
    assert req_self["expected_count"] == 2

    # Verify all 25 non-refusal tasks in benchmarks/dev_tasks_30.json classify to exact benchmark category
    dev_path = Path(__file__).resolve().parent.parent / "benchmarks" / "dev_tasks_30.json"
    tasks = json.loads(dev_path.read_text(encoding="utf-8"))["tasks"]
    for t in tasks:
        if t["category"] == "refusal_or_recovery":
            continue
        inferred = infer_task_requirements(
            t["query"], explicit=t.get("output_constraints"), doc_ids=t.get("doc_scope")
        )
        assert inferred["task_type"] == t["category"], (
            f"{t['id']} expected {t['category']} but got {inferred['task_type']}"
        )


def test_support_eval_dev_100_dataset_integrity() -> None:
    bench_path = Path(__file__).resolve().parent.parent / "benchmarks" / "support_eval_dev_100.json"
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    items = data["items"]
    assert len(items) == 100
    assert len({it["pair_id"] for it in items}) == 100
    labels = {it["gold_label"] for it in items}
    assert labels == {"supported", "unsupported", "uncertain"}
    for it in items:
        assert it["claim"].strip()
        assert len(it["chunk_ids"]) >= 1
        assert len(it["chunks"]) == len(it["chunk_ids"])
        assert it["annotation_rationale"].strip()
        # Ensure zero test_tasks_60 leakage
        assert it["task_id"].startswith("dev_")


def test_check_support_tool_and_metrics(tmp_path: Path) -> None:
    assert "check_support" in TOOL_ALLOWLIST
    cfg, store, retriever, cid = _build_env(tmp_path)

    def judge_handler(schema_model, stage, prompt, call_n):
        if "无依据编造" in prompt:
            return SupportJudgePayload(verdict="unsupported", reason="原文未提及编造内容", evidence_quote="")
        return SupportJudgePayload(verdict="supported", reason="原文明确支撑缩放除以根号 d_k", evidence_quote="除以根号 d_k")

    checker = SupportChecker(_ScriptedAdapter("mock-8b", judge_handler), SupportCheckConfig(mode="single"))
    executor = ToolExecutor(
        retriever=retriever,
        export_dir=tmp_path / "exports",
        support_evaluator=lambda specs, tid: checker.check_claims(specs, task_id=tid),
    )

    # Bad args rejected cleanly
    bad = executor.execute("check_support", {"claim": "test"})
    assert not bad.ok and "参数校验失败" in (bad.error or "")

    # Single supported claim
    ok_res = executor.execute("check_support", {"claim": "缩放点积注意力除以根号 d_k", "chunk_ids": [cid]})
    assert ok_res.ok
    rep = ok_res.data["report"]
    assert rep.passed and rep.supported_count == 1 and rep.unsupported_count == 0

    # Unsupported claim
    bad_claim = executor.execute("check_support", {"claim": "无依据编造的结论", "chunk_ids": [cid]})
    assert bad_claim.ok
    rep2 = bad_claim.data["report"]
    assert (not rep2.passed) and rep2.unsupported_count == 1

    # Missing chunk ID -> immediate unsupported without calling model
    miss_res = executor.execute("check_support", {"claim": "任意断言", "chunk_ids": ["nonexistent__c9999"]})
    assert miss_res.ok
    assert (not miss_res.data["report"].passed) and miss_res.data["report"].model_calls == 0

    # Metrics computation check
    m = compute_support_checker_metrics(
        ["supported", "unsupported", "unsupported", "uncertain"],
        ["supported", "unsupported", "supported", "unsupported"],
        positive_class="unsupported",
    )
    assert m["tp"] == 1 and m["fp"] == 1 and m["fn"] == 1 and m["tn"] == 1
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5


def test_router_v1_vs_v2_gating_and_budget() -> None:
    r1 = create_router("v1")
    r2 = create_router("v2", RouterV2Config(low_retrieval_score_threshold=0.65))
    assert isinstance(r1, RouterV1) and r1.version == "v1"
    assert isinstance(r2, RouterV2) and r2.version == "v2"

    ledger_ok = BudgetLedger(cloud_enabled=True, max_cloud_calls=2, max_cost_cny=0.50)
    ledger_zero = BudgetLedger(cloud_enabled=True, max_cloud_calls=2, max_cost_cny=0.0)

    # v1 rejects v2 triggers
    d_v1 = r1.decide_escalation(
        mode="hybrid",
        trigger_code=TRIGGER_V2_SUPPORT_UNSUPPORTED,
        stage="checking_support",
        detail="unsupported",
        cloud_adapter_available=True,
        ledger=ledger_ok,
        estimated_input_tokens=400,
        max_output_tokens=500,
    )
    assert not d_v1.should_escalate and d_v1.denied_reason == "unsupported_trigger_for_v1"

    # v2 approves T4 & T5 when budget allows
    for trig in (TRIGGER_V1_VALIDATION_FAILED, TRIGGER_V2_SUPPORT_UNSUPPORTED, TRIGGER_V2_LOW_RETRIEVAL_CONFIDENCE):
        d = r2.decide_escalation(
            mode="hybrid",
            trigger_code=trig,
            stage="test",
            detail="detail",
            cloud_adapter_available=True,
            ledger=ledger_ok,
            estimated_input_tokens=400,
            max_output_tokens=500,
        )
        assert d.should_escalate and d.router_version == "v2"

    # Zero budget blocks v2 triggers identically
    for trig in (TRIGGER_V2_SUPPORT_UNSUPPORTED, TRIGGER_V2_LOW_RETRIEVAL_CONFIDENCE):
        d0 = r2.decide_escalation(
            mode="hybrid",
            trigger_code=trig,
            stage="test",
            detail="detail",
            cloud_adapter_available=True,
            ledger=ledger_zero,
            estimated_input_tokens=400,
            max_output_tokens=500,
        )
        assert not d0.should_escalate and d0.denied_reason == "zero_budget"


def test_state_machine_router_v2_t4_support_escalation_and_zero_budget(tmp_path: Path) -> None:
    cfg, store, retriever, cid = _build_env(tmp_path)
    cfg.cloud_model.enabled = True
    cfg.cloud_model.router_version = "v2"
    cfg.support_check.enabled = True
    cfg.support_check.max_claims_per_task = 2
    cfg.router_v2.low_retrieval_score_threshold = 0.0  # isolate T4

    def local_handler(schema_model, stage, prompt, call_n):
        if schema_model is AgentPlan:
            return AgentPlan(
                task_type="factual_qa",
                goal_summary="回答缩放点积注意力问题",
                search_queries=["缩放点积注意力"],
                steps=[AgentPlanStep(step_index=1, tool_name="search_documents", action="检索资料")],
            )
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="证据充分")
        if schema_model is QueryRewritePayload:
            return QueryRewritePayload(rewritten_query="注意力 缩放 d_k", reason="补充查询")
        if schema_model is GroundedAnswerPayload:
            return GroundedAnswerPayload(
                answer=f"本地模型无依据扩写了未提及的硬件参数 [{cid}]。",
                cited_chunk_ids=[cid],
            )
        if schema_model is SupportJudgePayload:
            if "无依据扩写" in prompt:
                return SupportJudgePayload(verdict="unsupported", reason="原文未提及硬件参数", evidence_quote="")
            return SupportJudgePayload(verdict="supported", reason="原文明确支撑", evidence_quote="除以根号 d_k")
        raise AssertionError(f"Unexpected schema {schema_model}")

    def cloud_handler(schema_model, stage, prompt, call_n):
        return GroundedAnswerPayload(
            answer=f"缩放点积注意力除以根号 d_k 以避免进入 softmax 饱和区导致梯度消失 [{cid}]。",
            cited_chunk_ids=[cid],
        )

    local_mock = _ScriptedAdapter("mock-qwen3-8b", local_handler)
    cloud_mock = _ScriptedAdapter("mock-deepseek", cloud_handler)
    agent = LocalStudyAgent(cfg, store, retriever, local_mock, cloud_model=cloud_mock)

    # Case 1: Budget allows -> T4 escalates to cloud, cloud validates & passes check_support
    resp = agent.run(
        "缩放点积注意力为什么要除以根号 d_k？",
        execution_mode="hybrid",
        budget=TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
        persist_task=False,
    )
    assert resp.status == "completed"
    assert resp.router_version == "v2"
    assert resp.completion_source == "cloud_escalated"
    assert resp.cloud_calls == 1
    assert resp.repair_count == 1
    assert any(c["stage"] == "agent_repair" for c in local_mock.calls)
    assert resp.support_check_calls >= 2
    assert any(e.trigger_code == TRIGGER_V2_SUPPORT_UNSUPPORTED and e.escalated and e.succeeded for e in resp.escalations)
    assert resp.support_check is not None and resp.support_check.passed
    assert len(resp.steps) <= 8

    # Case 2: Budget = ¥0.00 -> T4 denied with zero cloud calls!
    cloud_mock.calls.clear()
    resp_zero = agent.run(
        "缩放点积注意力为什么要除以根号 d_k？",
        execution_mode="hybrid",
        budget=TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.0),
        persist_task=False,
    )
    assert resp_zero.cloud_calls == 0
    assert len(cloud_mock.calls) == 0
    assert resp_zero.completion_source == "local_only"
    assert any(
        e.trigger_code == TRIGGER_V2_SUPPORT_UNSUPPORTED and (not e.escalated) and e.denied_reason == "zero_budget"
        for e in resp_zero.escalations
    )
    assert resp_zero.support_check is not None and (not resp_zero.support_check.passed)


def test_state_machine_router_v2_t5_low_retrieval_and_refusal_isolation(tmp_path: Path) -> None:
    cfg, store, retriever, cid = _build_env(tmp_path)
    cfg.cloud_model.enabled = True
    cfg.cloud_model.router_version = "v2"
    cfg.support_check.enabled = True
    cfg.router_v2.low_retrieval_score_threshold = 0.99  # Force low-confidence persistence after rewrite

    def local_handler(schema_model, stage, prompt, call_n):
        if schema_model is AgentPlan:
            return AgentPlan(
                task_type="constrained_plan",
                goal_summary="制定2天复习计划",
                search_queries=["Transformer 注意力"],
                expected_days=2,
                steps=[AgentPlanStep(step_index=1, tool_name="search_documents", action="检索资料")],
            )
        if schema_model is EvidenceDecisionPayload:
            if "教室号" in prompt:
                return EvidenceDecisionPayload(
                    decision="insufficient_evidence",
                    reason="资料不包含考务教室信息",
                    missing_info="无考务教室记录",
                )
            return EvidenceDecisionPayload(decision="generate", reason="主题相关可综合制定计划")
        if schema_model is QueryRewritePayload:
            return QueryRewritePayload(rewritten_query="多头注意力 缩放点积", reason="低置信改写")
        if schema_model is SupportJudgePayload:
            return SupportJudgePayload(verdict="supported", reason="支持", evidence_quote="注意力")
        raise AssertionError(f"Unexpected local schema {schema_model}")

    def cloud_handler(schema_model, stage, prompt, call_n):
        return StudyPlanPayload(
            title="2天 Transformer 复习计划",
            days=[
                PlanDayItem(day=1, topic="缩放点积注意力", study_points=["除以根号 d_k"], self_check_tasks=["推导"], cited_chunk_ids=[cid]),
                PlanDayItem(day=2, topic="多头注意力", study_points=["多子空间并行"], self_check_tasks=["画图"], cited_chunk_ids=[cid]),
            ],
            cited_chunk_ids=[cid],
        )

    local_mock = _ScriptedAdapter("mock-qwen3-8b", local_handler)
    cloud_mock = _ScriptedAdapter("mock-deepseek", cloud_handler)
    agent = LocalStudyAgent(cfg, store, retriever, local_mock, cloud_model=cloud_mock)

    # 1. Synthesis task with persistent low retrieval -> triggers v2_T5 and escalates to cloud
    resp_t5 = agent.run(
        "依据 Transformer 讲义制定 2 天学习计划并每天给出自测题方向。",
        execution_mode="hybrid",
        budget=TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
        persist_task=False,
    )
    assert resp_t5.status == "completed"
    assert resp_t5.low_retrieval_triggered is True
    assert resp_t5.completion_source == "cloud_escalated"
    assert resp_t5.cloud_calls == 1
    assert any(e.trigger_code == TRIGGER_V2_LOW_RETRIEVAL_CONFIDENCE and e.escalated for e in resp_t5.escalations)

    # 2. Out-of-corpus refusal task MUST NEVER trigger v2_T5 even when top1 < threshold!
    cloud_mock.calls.clear()
    resp_ref = agent.run(
        "查出 2026 年期末考试的教室号与座次表。",
        execution_mode="hybrid",
        budget=TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
        persist_task=False,
    )
    assert resp_ref.status == "insufficient_evidence"
    assert resp_ref.cloud_calls == 0
    assert len(cloud_mock.calls) == 0
    assert len(resp_ref.escalations) == 0


def test_extract_key_claims_round_robin_and_batch_checker() -> None:
    so = {
        "sections": [
            {"heading": "S1", "key_points": ["P1a", "P1b"], "cited_chunk_ids": ["d1__c0001"]},
            {"heading": "S2", "key_points": ["P2a", "P2b"], "cited_chunk_ids": ["d1__c0002"]},
            {"heading": "S3", "key_points": ["P3a"], "cited_chunk_ids": ["d1__c0003"]},
        ]
    }
    claims = extract_key_claims(
        task_type="review_outline",
        answer="",
        structured_output=so,
        valid_citations=["d1__c0001", "d1__c0002", "d1__c0003"],
        max_claims=3,
    )
    assert len(claims) == 3
    assert claims[0]["claim"].startswith("S1：P1a")
    assert claims[1]["claim"].startswith("S2：P2a")
    assert claims[2]["claim"].startswith("S3：P3a")

    def batch_handler(schema_model, stage, prompt, call_n):
        assert schema_model is BatchSupportJudgePayload
        return BatchSupportJudgePayload(
            results=[
                BatchSupportJudgeItem(claim_index=1, verdict="supported", reason="原文支持"),
                BatchSupportJudgeItem(claim_index=2, verdict="unsupported", reason="原文未提及"),
            ]
        )

    checker = SupportChecker(_ScriptedAdapter("mock-8b", batch_handler), SupportCheckConfig(mode="batch"))
    ch = Chunk(
        chunk_id="d1__c0001",
        doc_id="d1",
        doc_title="Doc1",
        chunk_index=0,
        location="P1",
        text="示例原文",
        char_count=4,
        text_hash="h",
    )
    rep, evs = checker.check_claims(
        [("断言1", ["d1__c0001"], [ch]), ("断言2", ["d1__c0001"], [ch])],
        task_id="t_batch",
    )
    assert rep.model_calls == 1 and len(evs) == 1
    assert rep.supported_count == 1 and rep.unsupported_count == 1 and (not rep.passed)


def test_render_payload_preserves_grounded_body_on_partial_missing_and_keeps_true_refusal() -> None:
    # 1. Partial missing_info alongside substantive grounded dimensions -> keep body + caveat
    partial_compare = CrossDocComparePayload(
        title="注意力机制比较",
        summary="对比不同讲义对注意力机制的讲解重点。",
        dimensions=[
            CompareDimension(
                dimension="自注意力",
                comparison="讲义 A 介绍 Q/K/V 点积权重计算。",
                cited_chunk_ids=["doc_a__c0001"],
            ),
            CompareDimension(
                dimension="掩码注意力",
                comparison="讲义 B 介绍因果掩码阻止关注未来位置。",
                cited_chunk_ids=["doc_b__c0002"],
            ),
        ],
        cited_chunk_ids=["doc_a__c0001", "doc_b__c0002"],
        insufficient_evidence=True,
        missing_info="所给片段未包含 GQA 分组细节。",
    )
    md, cites, insuff, miss = render_payload_to_markdown("cross_doc_compare", partial_compare)
    assert insuff is False
    assert "自注意力" in md and "掩码注意力" in md
    assert "资料覆盖补充说明" in md and "GQA" in md
    assert "doc_a__c0001" in cites and "doc_b__c0002" in cites
    assert "GQA" in miss

    # 2. True refusal with empty sections -> stays insufficient_evidence=True
    true_refusal = ReviewOutlinePayload(
        title="资料不足",
        sections=[],
        cited_chunk_ids=[],
        insufficient_evidence=True,
        missing_info="语料中未提及该主题。",
    )
    md_ref, cites_ref, insuff_ref, _ = render_payload_to_markdown("review_outline", true_refusal)
    assert insuff_ref is True
    assert "资料不足" in md_ref
    assert cites_ref == []


def test_router_v2_runs_three_initial_queries_and_reserves_export_within_8_steps(tmp_path: Path) -> None:
    cfg, store, retriever, cid = _build_env(tmp_path)
    cfg.cloud_model.enabled = True
    cfg.cloud_model.router_version = "v2"
    cfg.support_check.enabled = True
    cfg.router_v2.low_retrieval_score_threshold = 0.01  # keep T5 inactive so we test 3-query + T4 path

    def local_handler(schema_model, stage, prompt, call_n):
        if schema_model is AgentPlan:
            return AgentPlan(
                task_type="factual_qa",
                goal_summary="三查询检索测试",
                search_queries=["查询一 缩放点积", "查询二 softmax", "查询三 梯度消失"],
                steps=[
                    AgentPlanStep(step_index=1, action="检索", tool_name="search_documents"),
                    AgentPlanStep(step_index=2, action="读取", tool_name="read_chunks"),
                    AgentPlanStep(step_index=3, action="校验", tool_name="validate_result"),
                ],
            )
        if schema_model is EvidenceDecisionPayload:
            return EvidenceDecisionPayload(decision="generate", reason="证据充分")
        if schema_model is GroundedAnswerPayload:
            return GroundedAnswerPayload(answer="本地断言夹带未提及内容", cited_chunk_ids=[cid])
        if schema_model is SupportJudgePayload:
            if "云端忠实" in prompt:
                return SupportJudgePayload(verdict="supported", reason="原文支持", evidence_quote="除以根号 d_k")
            return SupportJudgePayload(verdict="unsupported", reason="本地断言含外部扩写")
        raise AssertionError(f"Unexpected schema {schema_model}")

    def cloud_handler(schema_model, stage, prompt, call_n):
        assert schema_model is GroundedAnswerPayload
        return GroundedAnswerPayload(answer="云端忠实结论：除以根号 d_k 防止梯度消失。", cited_chunk_ids=[cid])

    agent = LocalStudyAgent(
        cfg,
        store,
        retriever,
        _ScriptedAdapter("mock-qwen3:8b", local_handler),
        cloud_model=_ScriptedAdapter("mock-cloud", cloud_handler),
    )
    resp = agent.run(
        "解释缩放点积注意力机制",
        execution_mode="hybrid",
        budget=TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.5),
        export=True,
        persist_task=False,
    )
    search_steps = [s for s in resp.steps if s.tool_name == "search_documents"]
    assert len(search_steps) == 3, f"Expected all 3 planned queries to run, got {len(search_steps)}"
    assert len(resp.steps) <= 8
    assert resp.status == "completed"
    assert resp.completion_source == "cloud_escalated"
    assert resp.export_artifact is not None
    assert resp.support_check is not None and resp.support_check.passed is True

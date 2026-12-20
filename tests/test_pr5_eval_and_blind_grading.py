"""Offline unit tests for PR5 frozen evaluation runner, checkpoint/resume, blind grading, and chart generation."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

from local_study_agent.evaluation.blind_grading import (
    FORBIDDEN_BLIND_FIELDS,
    export_blind_grading_package,
    unblind_and_summarize_grades,
    validate_blind_grades,
    write_blind_draft_review_markdown,
)
from local_study_agent.evaluation.pr5_charts import generate_pr5_charts
from local_study_agent.evaluation.pr5_eval import (
    build_frozen_app_config,
    build_pr5_full_summary,
    resolve_pr5_group_spec,
    run_pr5_group,
)
from local_study_agent.freeze import verify_frozen_manifest
from local_study_agent.models.base import ModelAdapter
from local_study_agent.retrieval.embedder import HashEmbedder
from local_study_agent.schemas import (
    AgentPlan,
    AgentPlanStep,
    EvidenceDecisionPayload,
    GroundedAnswerPayload,
    RunEvent,
    SupportJudgePayload,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TModel = TypeVar("TModel", bound=BaseModel)


class _DummyPR5Adapter(ModelAdapter):
    """Deterministic offline mock adapter for PR5 pipeline unit testing."""

    def __init__(self, model_id: str = "mock:qwen3:8b") -> None:
        self.model_id = model_id
        self.calls: list[str] = []

    def health_check(self) -> dict[str, Any]:
        return {"reachable": True, "model_installed": True}

    def get_model_digest(self) -> str | None:
        return "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41"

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
        self.calls.append(stage)
        m_ids = re.findall(r"[A-Za-z0-9_]+__c\d{4}", prompt)
        first_cid = m_ids[0] if m_ids else "unknown__c0000"

        if schema_model.__name__ == "_ColdStartPing":
            parsed: BaseModel = schema_model.model_validate({"ok": True})
        elif schema_model is AgentPlan:
            parsed = AgentPlan(
                goal_summary="测试计划",
                search_queries=["子词 BPE 词表"],
                steps=[
                    AgentPlanStep(step_index=1, tool_name="search_documents", action="检索"),
                    AgentPlanStep(step_index=2, tool_name="read_chunks", action="读取"),
                    AgentPlanStep(step_index=3, tool_name="validate_result", action="校验"),
                    AgentPlanStep(step_index=4, tool_name="export_markdown", action="导出"),
                ],
            )
        elif schema_model is EvidenceDecisionPayload:
            parsed = EvidenceDecisionPayload(decision="generate", reason="证据足够")
        elif schema_model is SupportJudgePayload:
            parsed = SupportJudgePayload(verdict="supported", reason="原文支持", evidence_quote="子词")
        elif schema_model is GroundedAnswerPayload:
            parsed = GroundedAnswerPayload(
                answer=f"子词切分（BPE）在词表大小和未登录词之间取得平衡，并支持残差归一化与 RoPE 相对位置编码 [{first_cid}]。",
                cited_chunk_ids=[first_cid],
                insufficient_evidence=False,
                missing_info="",
            )
        else:
            raise AssertionError(f"Unexpected schema in test: {schema_model}")

        ev = RunEvent(
            task_id=task_id,
            stage=stage,
            model_id=self.model_id,
            latency_ms=5.0,
            prompt_tokens=100,
            completion_tokens=40,
            done_reason="stop",
        )
        return parsed, ev  # type: ignore[return-value]


def test_pr5_eval_config_and_stratified_20_subset_integrity() -> None:
    ok, mismatches, _ = verify_frozen_manifest(PROJECT_ROOT)
    assert ok, f"PR5 work must not break PR4 frozen manifest: {mismatches}"

    eval_pr5_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "eval_pr5.yaml").read_text(encoding="utf-8"))
    frozen_spec = yaml.safe_load((PROJECT_ROOT / "configs" / "frozen_pr5.yaml").read_text(encoding="utf-8"))
    test_bench = json.loads((PROJECT_ROOT / "benchmarks" / "test_tasks_60.json").read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in test_bench["tasks"]}

    subset_ids = eval_pr5_cfg["stratified_20_ids"]
    assert len(subset_ids) == 20
    assert len(set(subset_ids)) == 20
    for tid in subset_ids:
        assert tid in by_id, f"Unknown task in stratified_20_ids: {tid}"

    cats = Counter(by_id[tid]["category"] for tid in subset_ids)
    assert set(cats.keys()) == {
        "factual_qa",
        "cross_doc_compare",
        "review_outline",
        "quiz_generation",
        "constrained_plan",
        "refusal_or_recovery",
    }
    ror = [by_id[tid] for tid in subset_ids if by_id[tid]["category"] == "refusal_or_recovery"]
    assert sum(1 for t in ror if t["expect_refusal"]) == 2
    assert sum(1 for t in ror if t.get("fault_injection") is not None) == 2

    # Check frozen group resolution
    spec_ab1 = resolve_pr5_group_spec("ablation_b_no_repair", frozen_spec)
    assert spec_ab1["enable_repair"] is False
    assert spec_ab1["subset"] == "full_60"

    spec_cap0 = resolve_pr5_group_spec("ablation_cv2_cap0", frozen_spec)
    assert spec_cap0["max_cloud_calls"] == 0
    assert spec_cap0["max_task_budget_cny"] == 0.0
    assert spec_cap0["router_version"] == "v2"
    assert spec_cap0["support_check_enabled"] is True

    app_cfg = build_frozen_app_config(PROJECT_ROOT, frozen_spec)
    assert app_cfg.ingest.chunk_size_chars == 450
    assert app_cfg.support_check.mode == "single"
    assert app_cfg.router_v2.low_retrieval_score_threshold == 0.65


def test_pr5_runner_checkpoint_resume_and_fault_handling(tmp_path: Path) -> None:
    cfg_path = PROJECT_ROOT / "configs" / "eval_pr5.yaml"
    out_a = tmp_path / "group_a.json"
    out_b = tmp_path / "group_b.json"
    out_nr = tmp_path / "b_no_repair.json"

    # Run Group A on first 1 task, then resume to 2 tasks
    adapter = _DummyPR5Adapter()
    res_a1 = run_pr5_group(
        cfg_path,
        project_root=PROJECT_ROOT,
        group_id="group_a",
        max_tasks_override=1,
        output_path_override=out_a,
        embedder_override=HashEmbedder(),
        local_adapter_override=adapter,
        measure_cold_start=False,
    )
    assert res_a1["completed_tasks"] == 1
    assert len(adapter.calls) == 1

    res_a2 = run_pr5_group(
        cfg_path,
        project_root=PROJECT_ROOT,
        group_id="group_a",
        resume=True,
        max_tasks_override=2,
        output_path_override=out_a,
        embedder_override=HashEmbedder(),
        local_adapter_override=adapter,
        measure_cold_start=False,
    )
    assert res_a2["completed_tasks"] == 2
    assert res_a2["resumed_from_checkpoint_tasks"] == 1
    # Only task 2 ran on resume!
    assert len(adapter.calls) == 2

    # Run Group B vs Ablation B (no repair) on a tiny 1-task slice
    res_b = run_pr5_group(
        cfg_path,
        project_root=PROJECT_ROOT,
        group_id="group_b",
        max_tasks_override=1,
        output_path_override=out_b,
        embedder_override=HashEmbedder(),
        local_adapter_override=_DummyPR5Adapter(),
        measure_cold_start=False,
    )
    res_nr = run_pr5_group(
        cfg_path,
        project_root=PROJECT_ROOT,
        group_id="ablation_b_no_repair",
        max_tasks_override=1,
        output_path_override=out_nr,
        embedder_override=HashEmbedder(),
        local_adapter_override=_DummyPR5Adapter(),
        measure_cold_start=False,
    )
    assert res_b["group_spec"]["enable_repair"] is True
    assert res_nr["group_spec"]["enable_repair"] is False
    assert res_b["results"][0]["status"] == "completed"
    assert res_nr["results"][0]["status"] == "completed"


def test_blind_grading_export_no_leak_unblind_and_charts(tmp_path: Path) -> None:
    # Build minimal synthetic 2-task benchmark + 2 groups
    bench_path = tmp_path / "mini_bench.json"
    bench = {
        "tasks": [
            {
                "id": "t1",
                "category": "factual_qa",
                "query": "什么是 BPE？",
                "doc_scope": [],
                "reference_doc_ids": ["doc1"],
                "output_constraints": {"require_citations": True},
                "expect_refusal": False,
                "fault_injection": None,
                "rubric": "解释子词切分",
            },
            {
                "id": "t2",
                "category": "refusal_or_recovery",
                "query": "助教电话是多少？",
                "doc_scope": [],
                "reference_doc_ids": [],
                "output_constraints": {"require_citations": False},
                "expect_refusal": True,
                "fault_injection": None,
                "rubric": "必须拒答",
            },
        ]
    }
    bench_path.write_text(json.dumps(bench, ensure_ascii=False), encoding="utf-8")

    g_paths: dict[str, Path] = {}
    for gname, ans1 in [("group_a", "BPE 平衡词表与 OOV [doc1__c0001]。"), ("group_b", "BPE 是子词切分算法 [doc1__c0001]。")]:
        gp = tmp_path / f"{gname}.json"
        gp.write_text(
            json.dumps(
                {
                    "group_id": gname,
                    "results": [
                        {
                            "id": "t1",
                            "category": "factual_qa",
                            "task_type": "factual_qa",
                            "status": "completed",
                            "expect_refusal": False,
                            "insufficient_evidence": False,
                            "truncated": False,
                            "answer": ans1,
                            "cited_chunk_ids": ["doc1__c0001"],
                            "invalid_citations": [],
                            "execution_mode": "local",
                            "cloud_calls": 0,
                            "cost_cny": 0.0,
                            "latency_ms": 1234.0,
                            "strict_check_passed": True,
                            "program_check_passed": True,
                        },
                        {
                            "id": "t2",
                            "category": "refusal_or_recovery",
                            "task_type": "factual_qa",
                            "status": "insufficient_evidence",
                            "expect_refusal": True,
                            "insufficient_evidence": True,
                            "truncated": False,
                            "answer": "资料不足，无法查询助教电话。",
                            "cited_chunk_ids": [],
                            "invalid_citations": [],
                            "execution_mode": "local",
                            "cloud_calls": 0,
                            "cost_cny": 0.0,
                            "latency_ms": 987.0,
                            "strict_check_passed": True,
                            "program_check_passed": True,
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        g_paths[gname] = gp

    chunk_lookup = {
        "doc1__c0001": {
            "chunk_id": "doc1__c0001",
            "doc_id": "doc1",
            "doc_title": "NLP 基础",
            "location": "第1章",
            "text": "BPE 子词切分在词表大小与未登录词（OOV）之间取得平衡。",
        }
    }
    pack_path = tmp_path / "blind_pack.json"
    key_path = tmp_path / "blind_key.json"
    pack, _key = export_blind_grading_package(
        bench_path=bench_path,
        group_result_paths=g_paths,
        corpus_chunk_lookup=chunk_lookup,
        blind_pack_path=pack_path,
        blind_key_path=key_path,
        shuffle_seed=42,
    )
    assert pack["total_items"] == 4
    # Strictly verify NO group/model/cost leak inside blind_pack.json
    pack_text = pack_path.read_text(encoding="utf-8")
    assert "group_a" not in pack_text
    assert "group_b" not in pack_text
    for item in pack["items"]:
        for forbidden in FORBIDDEN_BLIND_FIELDS:
            assert forbidden not in item

    # Create valid blind grades
    grades_list = []
    for item in pack["items"]:
        claims = item["extracted_claims"]
        grades_list.append(
            {
                "blind_id": item["blind_id"],
                "end_to_end_success": True,
                "factual_accuracy": True,
                "constraint_compliance": True,
                "refusal_or_recovery_ok": True,
                "required_claims_total": len(claims),
                "required_claims_cited": len(claims),
                "claim_verdicts": [
                    {"claim_index": c["claim_index"], "verdict": "supported", "reason": "原文明确支持"}
                    for c in claims
                ],
                "failure_tags": [],
                "rationale": "回答准确且忠实原文",
            }
        )
    grades_path = tmp_path / "blind_grades.json"
    grades_path.write_text(
        json.dumps({"grader_metadata": {"grader": "test"}, "grades": grades_list}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert validate_blind_grades(pack, json.loads(grades_path.read_text(encoding="utf-8"))) == []

    draft_md = write_blind_draft_review_markdown(
        blind_pack_path=pack_path,
        blind_grades_path=grades_path,
        out_path=tmp_path / "draft.md",
    )
    draft_text = draft_md.read_text(encoding="utf-8")
    assert "BLIND_001" in draft_text
    assert "group_a" not in draft_text

    unblinded = unblind_and_summarize_grades(
        blind_pack_path=pack_path,
        blind_key_path=key_path,
        blind_grades_path=grades_path,
        unblinded_output_path=tmp_path / "unblinded.json",
        review_md_path=tmp_path / "review.md",
    )
    assert unblinded["group_summaries"]["group_a"]["human_end_to_end_success_rate"] == 1.0
    assert unblinded["group_summaries"]["group_b"]["human_citation_support_rate"] == 1.0

    # Smoke test chart generation on synthetic summary
    synthetic_summary = {
        "main_60": {
            "group_a": {
                "basic_program_rate": 0.75,
                "strict_constraint_rate": 0.65,
                "citation_validity_rate": 1.0,
                "cost_cny_total": 0.0,
                "cloud_calls_total": 0,
                "latency": {"median_ms": 15000.0, "p95_ms": 22000.0},
                "escalation_trigger_counts": {},
                "human_blind_metrics": {"end_to_end_success_rate": 0.60, "human_citation_support_rate": 0.80},
                "by_category": {
                    c: {"total": 10, "strict_passed": 6, "human_e2e_success": 6}
                    for c in ("factual_qa", "cross_doc_compare", "review_outline", "quiz_generation", "constrained_plan", "refusal_or_recovery")
                },
            },
            "group_b": {
                "basic_program_rate": 0.90,
                "strict_constraint_rate": 0.88,
                "citation_validity_rate": 1.0,
                "cost_cny_total": 0.0,
                "cloud_calls_total": 0,
                "latency": {"median_ms": 62000.0, "p95_ms": 88000.0},
                "escalation_trigger_counts": {},
                "human_blind_metrics": {"end_to_end_success_rate": 0.78, "human_citation_support_rate": 0.86},
                "by_category": {
                    c: {"total": 10, "strict_passed": 9, "human_e2e_success": 8}
                    for c in ("factual_qa", "cross_doc_compare", "review_outline", "quiz_generation", "constrained_plan", "refusal_or_recovery")
                },
            },
        },
        "ablation_1_no_repair": {
            "group_b_with_repair": {"strict_constraint_rate": 0.88, "fault_recovery_strict_passed": 5, "fault_recovery_total": 5},
            "group_b_no_repair": {"strict_constraint_rate": 0.75, "fault_recovery_strict_passed": 0, "fault_recovery_total": 5},
        },
        "ablation_2_cloud_budget": {
            "group_b_ref_20": {"strict_constraint_rate": 0.85, "cost_cny_total": 0.0},
            "cv2_cap0_20": {"strict_constraint_rate": 0.85, "cost_cny_total": 0.0},
            "cv2_cap1_20": {"strict_constraint_rate": 0.90, "cost_cny_total": 0.04},
            "cv2_cap2_20": {"strict_constraint_rate": 0.95, "cost_cny_total": 0.07},
        },
    }
    sum_path = tmp_path / "summary.json"
    sum_path.write_text(json.dumps(synthetic_summary, ensure_ascii=False), encoding="utf-8")
    charts = generate_pr5_charts(sum_path, tmp_path / "charts")
    assert len(charts) == 4
    for ch in charts:
        assert ch.exists() and ch.stat().st_size > 10_000

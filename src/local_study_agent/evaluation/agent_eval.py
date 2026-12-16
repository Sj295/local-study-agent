"""PR2 Group B (Local Agent) evaluation, Group A vs B comparison, and fault-recovery verification."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from local_study_agent.agent.budget import ExperimentBudgetLedger
from local_study_agent.agent.state_machine import LocalStudyAgent
from local_study_agent.config import AppConfig, load_config
from local_study_agent.evaluation.metrics import (
    citation_validity_rate,
    doc_recall_at_k,
    keyword_recall_at_k,
    summarize_latencies,
)
from local_study_agent.evaluation.rag_eval import _build_temp_index
from local_study_agent.models.cloud import CloudOpenAIAdapter
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.embedder import create_embedder
from local_study_agent.schemas import AgentResponse, TaskBudget
from local_study_agent.tools.executor import FaultInjector, ToolExecutor

_QUIZ_HEADER_RE = re.compile(r"(?:第\s*\d+\s*题|题目\s*\d+|^\s*\d+[\.\、\)])", re.MULTILINE)
_DAY_HEADER_RE = re.compile(r"第\s*([1-9一二两三四五六七八九十])\s*天")


def evaluate_strict_constraints(
    task: dict[str, Any],
    *,
    answer: str,
    cited_chunk_ids: list[str],
    invalid_citations: list[str],
    insufficient_evidence: bool,
    truncated: bool,
    status: str = "completed",
    structured_output: dict[str, Any] | None = None,
    chunk_doc_map: dict[str, str] | None = None,
) -> tuple[bool, list[str]]:
    """Apply identical strict programmatic constraints to both Group A and Group B outputs."""
    issues: list[str] = []
    constraints = task.get("output_constraints") or {}
    expect_refusal = bool(task.get("expect_refusal", False))
    category = task.get("category", "")

    if truncated:
        issues.append("output_truncated")
    if invalid_citations:
        issues.append(f"invalid_citations:{len(invalid_citations)}")

    if expect_refusal:
        if not (insufficient_evidence or "资料不足" in answer):
            issues.append("missed_refusal")
        return len(issues) == 0, issues

    if status == "failed":
        issues.append("status_failed")
    if insufficient_evidence:
        issues.append("false_refusal")
    if constraints.get("require_citations", True) and len(cited_chunk_ids) == 0:
        issues.append("missing_citations")

    # Multi-source check
    min_sources = int(constraints.get("min_sources") or 1)
    if min_sources > 1:
        doc_ids_cited = set()
        for cid in cited_chunk_ids:
            if chunk_doc_map and cid in chunk_doc_map:
                doc_ids_cited.add(chunk_doc_map[cid])
            elif "__c" in cid:
                doc_ids_cited.add(cid.split("__c", 1)[0])
        if len(doc_ids_cited) < min_sources:
            issues.append(f"min_sources_not_met:{len(doc_ids_cited)}<{min_sources}")

    # Quiz count & structure check
    expected_count = constraints.get("expected_count")
    if category == "quiz_generation" and expected_count is not None:
        if structured_output and isinstance(structured_output.get("items"), list):
            items = structured_output["items"]
            if len(items) != int(expected_count):
                issues.append(f"quiz_count_mismatch:{len(items)}!={expected_count}")
            for i, it in enumerate(items, start=1):
                if not (isinstance(it, dict) and it.get("question") and it.get("answer") and it.get("explanation")):
                    issues.append(f"quiz_item_{i}_incomplete")
        else:
            # Plain-text heuristic check for Group A outputs
            has_ans = "答案" in answer
            has_exp = "解析" in answer
            q_hits = len(_QUIZ_HEADER_RE.findall(answer))
            if not (has_ans and has_exp):
                issues.append("quiz_missing_answer_or_explanation")
            if q_hits < int(expected_count):
                issues.append(f"quiz_count_insufficient:{q_hits}<{expected_count}")

    # Study plan day count check
    expected_days = constraints.get("days")
    if category == "constrained_plan" and expected_days is not None:
        if structured_output and isinstance(structured_output.get("days"), list):
            days = structured_output["days"]
            if len(days) != int(expected_days):
                issues.append(f"plan_days_mismatch:{len(days)}!={expected_days}")
        else:
            day_tokens = set(_DAY_HEADER_RE.findall(answer))
            if len(day_tokens) < int(expected_days):
                issues.append(f"plan_days_insufficient:{len(day_tokens)}<{expected_days}")

    # Required answer keywords (>= 50% coverage; normalize Chinese day numbers)
    req_points = task.get("required_answer_keywords") or []
    if req_points:
        norm_answer = (
            answer.lower()
            .replace("第一天", "第1天")
            .replace("第二天", "第2天")
            .replace("第三天", "第3天")
            .replace("第四天", "第4天")
            .replace("第五天", "第5天")
        )
        hits = sum(1 for kw in req_points if kw.lower() in norm_answer)
        if hits / len(req_points) < 0.5:
            issues.append(f"low_keyword_coverage:{hits}/{len(req_points)}")

    return len(issues) == 0, issues


def _record_from_agent_response(
    idx: int,
    task: dict[str, Any],
    resp: AgentResponse,
    *,
    top_k: int,
) -> dict[str, Any]:
    ret_doc_ids = [rc.chunk.doc_id for rc in resp.retrieved_chunks]
    ret_texts = [rc.chunk.text for rc in resp.retrieved_chunks]
    chunk_doc_map = {rc.chunk.chunk_id: rc.chunk.doc_id for rc in resp.retrieved_chunks}

    dr_at_k = doc_recall_at_k(ret_doc_ids, task.get("reference_doc_ids", []), top_k)
    dr_all = doc_recall_at_k(ret_doc_ids, task.get("reference_doc_ids", []), max(len(ret_doc_ids), 1))
    kr_at_k = keyword_recall_at_k(ret_texts, task.get("required_evidence_keywords", []), top_k)
    kr_all = keyword_recall_at_k(ret_texts, task.get("required_evidence_keywords", []), max(len(ret_texts), 1))
    cvr = citation_validity_rate(resp.cited_chunk_ids, resp.invalid_citations)

    req_points = task.get("required_answer_keywords", [])
    norm_answer = (
        resp.answer.lower()
        .replace("第一天", "第1天")
        .replace("第二天", "第2天")
        .replace("第三天", "第3天")
    )
    point_hits = sum(1 for kw in req_points if kw.lower() in norm_answer)
    point_coverage = (point_hits / len(req_points)) if req_points else None

    if task.get("expect_refusal"):
        basic_ok = bool(resp.insufficient_evidence or "资料不足" in resp.answer)
    else:
        basic_ok = bool(
            (resp.status == "completed")
            and (not resp.insufficient_evidence)
            and (not resp.truncated)
            and len(resp.cited_chunk_ids) >= 1
            and len(resp.invalid_citations) == 0
            and (point_coverage is None or point_coverage >= 0.5)
        )

    strict_ok, strict_issues = evaluate_strict_constraints(
        task,
        answer=resp.answer,
        cited_chunk_ids=resp.cited_chunk_ids,
        invalid_citations=resp.invalid_citations,
        insufficient_evidence=resp.insufficient_evidence,
        truncated=resp.truncated,
        status=resp.status,
        structured_output=resp.structured_output,
        chunk_doc_map=chunk_doc_map,
    )

    prompt_tokens_local = sum(
        ev.prompt_tokens or 0 for ev in resp.run_events if not ev.metadata.get("is_cloud", False)
    )
    completion_tokens_local = sum(
        ev.completion_tokens or 0 for ev in resp.run_events if not ev.metadata.get("is_cloud", False)
    )
    prompt_tokens_cloud = sum(
        ev.prompt_tokens or 0 for ev in resp.run_events if ev.metadata.get("is_cloud", False)
    )
    completion_tokens_cloud = sum(
        ev.completion_tokens or 0 for ev in resp.run_events if ev.metadata.get("is_cloud", False)
    )
    prompt_tokens = prompt_tokens_local + prompt_tokens_cloud
    completion_tokens = completion_tokens_local + completion_tokens_cloud

    return {
        "index": idx,
        "id": task["id"],
        "category": task["category"],
        "query": task["query"],
        "expect_refusal": bool(task.get("expect_refusal", False)),
        "execution_mode": resp.execution_mode,
        "router_version": resp.router_version,
        "completion_source": resp.completion_source,
        "task_type": resp.task_type,
        "status": resp.status,
        "final_state": resp.final_state,
        "state_trace": resp.state_trace,
        "doc_recall_at_k": dr_at_k,
        "doc_recall_all": dr_all,
        "keyword_recall_at_k": kr_at_k,
        "keyword_recall_all": kr_all,
        "top1_score": round(resp.retrieved_chunks[0].score, 4) if resp.retrieved_chunks else 0.0,
        "retrieved_doc_ids": sorted(set(ret_doc_ids)),
        "retrieved_chunk_count": len(resp.retrieved_chunks),
        "answer": resp.answer,
        "structured_output": resp.structured_output,
        "cited_chunk_ids": resp.cited_chunk_ids,
        "invalid_citations": resp.invalid_citations,
        "citation_validity_rate": cvr,
        "insufficient_evidence": resp.insufficient_evidence,
        "missing_info": resp.missing_info,
        "truncated": resp.truncated,
        "validation_passed": resp.validation.passed if resp.validation else None,
        "validation_issues": resp.validation.issues if resp.validation else [],
        "support_check_passed": resp.support_check.passed if resp.support_check else None,
        "support_checked_claims": resp.support_check.checked_claims if resp.support_check else 0,
        "support_supported_count": resp.support_check.supported_count if resp.support_check else 0,
        "support_unsupported_count": resp.support_check.unsupported_count if resp.support_check else 0,
        "support_uncertain_count": resp.support_check.uncertain_count if resp.support_check else 0,
        "support_check_items": (
            [it.model_dump() for it in resp.support_check.items] if resp.support_check else []
        ),
        "support_check_calls": resp.support_check_calls,
        "support_check_latency_ms": round(resp.support_check_latency_ms, 2),
        "low_retrieval_triggered": resp.low_retrieval_triggered,
        "required_point_coverage": round(point_coverage, 4) if point_coverage is not None else None,
        "program_check_passed": basic_ok,
        "strict_check_passed": strict_ok,
        "strict_check_issues": strict_issues,
        "model_calls": resp.model_calls,
        "local_model_calls": resp.local_model_calls,
        "tool_calls": resp.tool_calls,
        "tool_calls_valid": resp.tool_calls_valid,
        "retry_count": resp.retry_count,
        "repair_count": resp.repair_count,
        "step_count": len(resp.steps),
        "steps": [
            {
                "step_index": s.step_index,
                "tool_name": s.tool_name,
                "status": s.status,
                "result_summary": s.result_summary,
                "error": s.error,
            }
            for s in resp.steps
        ],
        "exported": resp.export_artifact is not None,
        "export_filename": resp.export_artifact.filename if resp.export_artifact else None,
        "cloud_model_id": resp.cloud_model_id,
        "cloud_calls": resp.cloud_calls,
        "cost_cny": round(resp.cost_cny, 6),
        "cost_unknown": resp.cost_unknown,
        "price_date": resp.price_date,
        "escalations": [e.model_dump() for e in resp.escalations],
        "cloud_uploaded_chunks": resp.cloud_uploaded_chunks,
        "cloud_uploaded_chars": resp.cloud_uploaded_chars,
        "latency_ms": round(resp.latency_ms, 2),
        "prompt_tokens_total": prompt_tokens,
        "completion_tokens_total": completion_tokens,
        "prompt_tokens_local": prompt_tokens_local,
        "completion_tokens_local": completion_tokens_local,
        "prompt_tokens_cloud": prompt_tokens_cloud,
        "completion_tokens_cloud": completion_tokens_cloud,
        "failure_reason": resp.failure_reason,
    }


def _summarize_group_b(
    records: list[dict[str, Any]],
    *,
    model_name: str,
    model_digest: str | None,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
    top_k: int,
    ingest_stats: dict[str, Any],
) -> dict[str, Any]:
    answerable = [r for r in records if not r["expect_refusal"]]
    refusal = [r for r in records if r["expect_refusal"]]
    valid_cites_total = sum(len(r["cited_chunk_ids"]) for r in records)
    invalid_cites_total = sum(len(r["invalid_citations"]) for r in records)

    dr_k_vals = [r["doc_recall_at_k"] for r in answerable if r["doc_recall_at_k"] is not None]
    dr_all_vals = [r["doc_recall_all"] for r in answerable if r["doc_recall_all"] is not None]
    kr_k_vals = [r["keyword_recall_at_k"] for r in answerable if r["keyword_recall_at_k"] is not None]
    kr_all_vals = [r["keyword_recall_all"] for r in answerable if r["keyword_recall_all"] is not None]
    cov_vals = [r["required_point_coverage"] for r in answerable if r["required_point_coverage"] is not None]

    total_tool_calls = sum(r["tool_calls"] for r in records)
    valid_tool_calls = sum(r["tool_calls_valid"] for r in records)
    total_model_calls = sum(r["model_calls"] for r in records)
    total_retries = sum(r["retry_count"] for r in records)
    total_repairs = sum(r["repair_count"] for r in records)
    total_prompt_tokens = sum(r["prompt_tokens_total"] for r in records)
    total_completion_tokens = sum(r["completion_tokens_total"] for r in records)

    by_cat: dict[str, dict[str, Any]] = {}
    for r in records:
        cat = r["category"]
        by_cat.setdefault(
            cat,
            {
                "total": 0,
                "program_passed": 0,
                "strict_passed": 0,
                "doc_recalls_k": [],
                "doc_recalls_all": [],
            },
        )
        by_cat[cat]["total"] += 1
        if r["program_check_passed"]:
            by_cat[cat]["program_passed"] += 1
        if r["strict_check_passed"]:
            by_cat[cat]["strict_passed"] += 1
        if r["doc_recall_at_k"] is not None:
            by_cat[cat]["doc_recalls_k"].append(r["doc_recall_at_k"])
        if r["doc_recall_all"] is not None:
            by_cat[cat]["doc_recalls_all"].append(r["doc_recall_all"])

    for cat, stats in by_cat.items():
        drk = stats.pop("doc_recalls_k")
        dra = stats.pop("doc_recalls_all")
        stats["doc_recall_at_k"] = round(sum(drk) / len(drk), 4) if drk else None
        stats["doc_recall_all"] = round(sum(dra) / len(dra), 4) if dra else None

    return {
        "model": model_name,
        "model_digest": model_digest,
        "chunk_size_chars": chunk_size_chars,
        "chunk_overlap_chars": chunk_overlap_chars,
        "top_k": top_k,
        "ingest_stats": ingest_stats,
        "total_tasks": len(records),
        "answerable_tasks": len(answerable),
        "refusal_tasks": len(refusal),
        "doc_recall_at_k_mean": round(sum(dr_k_vals) / len(dr_k_vals), 4) if dr_k_vals else 0.0,
        "doc_recall_all_mean": round(sum(dr_all_vals) / len(dr_all_vals), 4) if dr_all_vals else 0.0,
        "keyword_recall_at_k_mean": round(sum(kr_k_vals) / len(kr_k_vals), 4) if kr_k_vals else 0.0,
        "keyword_recall_all_mean": round(sum(kr_all_vals) / len(kr_all_vals), 4) if kr_all_vals else 0.0,
        "citation_valid_total": valid_cites_total,
        "citation_invalid_total": invalid_cites_total,
        "citation_validity_rate": round(
            valid_cites_total / max(valid_cites_total + invalid_cites_total, 1), 4
        ),
        "refusal_accuracy": round(
            sum(1 for r in refusal if r["program_check_passed"]) / max(len(refusal), 1), 4
        ),
        "required_point_coverage_mean": round(sum(cov_vals) / len(cov_vals), 4) if cov_vals else 0.0,
        "program_check_passed_count": sum(1 for r in records if r["program_check_passed"]),
        "program_check_passed_rate": round(
            sum(1 for r in records if r["program_check_passed"]) / max(len(records), 1), 4
        ),
        "strict_check_passed_count": sum(1 for r in records if r["strict_check_passed"]),
        "strict_check_passed_rate": round(
            sum(1 for r in records if r["strict_check_passed"]) / max(len(records), 1), 4
        ),
        "tool_calls_total": total_tool_calls,
        "tool_calls_valid_total": valid_tool_calls,
        "tool_call_accuracy": round(valid_tool_calls / max(total_tool_calls, 1), 4),
        "retry_count_total": total_retries,
        "repair_count_total": total_repairs,
        "model_calls_total": total_model_calls,
        "model_calls_mean": round(total_model_calls / max(len(records), 1), 2),
        "prompt_tokens_total": total_prompt_tokens,
        "completion_tokens_total": total_completion_tokens,
        "exported_count": sum(1 for r in records if r["exported"]),
        "truncated_count": sum(1 for r in records if r["truncated"]),
        "cloud_calls_total": 0,
        "cost_cny_total": 0.0,
        "latency": summarize_latencies([r["latency_ms"] for r in records]),
        "by_category": by_cat,
        "note": "Group B pure-local Agent dev-set evaluation; programmatic checks do not replace human citation-support grading.",
    }


def run_group_b_evaluation(
    eval_config_path: Path,
    *,
    project_root: Path,
    output_path: Path | None = None,
    max_tasks_override: int | None = None,
) -> dict[str, Any]:
    """Run Group B (pure-local multi-step Agent) on the 30-task dev benchmark."""
    eval_cfg = yaml.safe_load(eval_config_path.read_text(encoding="utf-8"))
    base_config = load_config(eval_cfg.get("base_config", "configs/default.yaml"), project_root=project_root)

    corpus_dir = base_config.resolve_path(eval_cfg.get("corpus_dir", "data/corpus"))
    bench_path = base_config.resolve_path(eval_cfg.get("dev_benchmark_path", "benchmarks/dev_tasks_30.json"))
    gb_cfg = eval_cfg.get("group_b", eval_cfg.get("group_a", {}))
    out_path = output_path or base_config.resolve_path(
        gb_cfg.get("output_path", "reports/eval_dev_group_b.json")
    )

    bench_bytes = bench_path.read_bytes()
    benchmark = json.loads(bench_bytes.decode("utf-8"))
    tasks = benchmark["tasks"]
    max_tasks = max_tasks_override or int(gb_cfg.get("max_tasks", len(tasks)))
    selected_tasks = tasks[:max_tasks]

    chunk_size = int(gb_cfg.get("chunk_size_chars", base_config.ingest.chunk_size_chars))
    overlap = int(gb_cfg.get("chunk_overlap_chars", base_config.ingest.chunk_overlap_chars))
    top_k = int(gb_cfg.get("top_k", base_config.agent.default_top_k))
    model_name = str(gb_cfg.get("model_name", base_config.local_model.model_name))

    run_cfg = base_config.model_copy(deep=True)
    run_cfg.ingest.chunk_size_chars = chunk_size
    run_cfg.ingest.chunk_overlap_chars = overlap
    run_cfg.retrieval.top_k = top_k
    run_cfg.agent.default_top_k = top_k
    run_cfg.local_model.model_name = model_name

    embedder = create_embedder(run_cfg.embedding)
    adapter = OllamaAdapter(run_cfg.local_model, model_name_override=model_name)

    records: list[dict[str, Any]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="lsa_eval_group_b_") as tmp_root_str:
            tmp_root = Path(tmp_root_str)
            print(f"[GroupB] Indexing corpus ({chunk_size}/{overlap})...", flush=True)
            store, _index, retriever, ingest_stats = _build_temp_index(
                run_cfg,
                corpus_dir,
                embedder,
                chunk_size_chars=chunk_size,
                chunk_overlap_chars=overlap,
                work_dir=tmp_root / "index_work",
            )
            export_dir = tmp_root / "exports"
            model_digest = adapter.get_model_digest()
            executor = ToolExecutor(retriever=retriever, export_dir=export_dir)
            agent = LocalStudyAgent(run_cfg, store, retriever, adapter, tool_executor=executor)

            for idx, task in enumerate(selected_tasks, start=1):
                resp = agent.run(
                    task["query"],
                    doc_ids=task.get("doc_scope") or None,
                    output_requirements=task.get("output_constraints") or None,
                    export=True,
                    fault_injection=task.get("fault_injection"),
                    persist_task=False,
                )
                rec = _record_from_agent_response(idx, task, resp, top_k=top_k)
                records.append(rec)
                print(
                    f"[GroupB {idx:02d}/{len(selected_tasks)}] {task['id']} ({task['category']}) | "
                    f"status={rec['status']} docR_all={rec['doc_recall_all']} "
                    f"strict={rec['strict_check_passed']} repair={rec['repair_count']} "
                    f"calls={rec['model_calls']} lat={rec['latency_ms']:.0f}ms",
                    flush=True,
                )
    finally:
        embedder.unload()
        adapter.unload()

    summary = _summarize_group_b(
        records,
        model_name=model_name,
        model_digest=model_digest,
        chunk_size_chars=chunk_size,
        chunk_overlap_chars=overlap,
        top_k=top_k,
        ingest_stats=ingest_stats,
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eval_config": str(eval_config_path),
        "benchmark_path": str(bench_path),
        "benchmark_sha256": hashlib.sha256(bench_bytes).hexdigest(),
        "embedding_model": run_cfg.embedding.model_name,
        "group_b_summary": summary,
        "group_b_results": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def build_ab_comparison(
    *,
    bench_path: Path,
    group_a_path: Path,
    group_b_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Compare Group A and Group B on the exact same dev tasks with unified strict checks."""
    benchmark = json.loads(bench_path.read_text(encoding="utf-8"))
    tasks_by_id = {t["id"]: t for t in benchmark["tasks"]}
    ga_data = json.loads(group_a_path.read_text(encoding="utf-8"))
    gb_data = json.loads(group_b_path.read_text(encoding="utf-8"))

    ga_records = {r["id"]: r for r in ga_data.get("group_a_results", [])}
    gb_records = {r["id"]: r for r in gb_data.get("group_b_results", [])}
    common_ids = [t["id"] for t in benchmark["tasks"] if t["id"] in ga_records and t["id"] in gb_records]

    ga_strict_passed = 0
    gb_strict_passed = 0
    ga_prompt_tokens = 0
    ga_completion_tokens = 0
    per_category: dict[str, dict[str, Any]] = {}
    per_task_diff: list[dict[str, Any]] = []

    for tid in common_ids:
        task = tasks_by_id[tid]
        cat = task["category"]
        ra = ga_records[tid]
        rb = gb_records[tid]

        a_strict_ok, a_strict_issues = evaluate_strict_constraints(
            task,
            answer=ra["answer"],
            cited_chunk_ids=ra["cited_chunk_ids"],
            invalid_citations=ra["invalid_citations"],
            insufficient_evidence=ra["insufficient_evidence"],
            truncated=ra["truncated"],
            status="insufficient_evidence" if ra["insufficient_evidence"] else "completed",
            structured_output=None,
        )
        b_strict_ok = bool(rb["strict_check_passed"])
        b_strict_issues = rb.get("strict_check_issues", [])

        if a_strict_ok:
            ga_strict_passed += 1
        if b_strict_ok:
            gb_strict_passed += 1

        ga_prompt_tokens += int(ra.get("prompt_tokens") or 0)
        ga_completion_tokens += int(ra.get("completion_tokens") or 0)

        entry = per_category.setdefault(
            cat,
            {
                "total": 0,
                "a_basic_passed": 0,
                "b_basic_passed": 0,
                "a_strict_passed": 0,
                "b_strict_passed": 0,
                "a_doc_recalls": [],
                "b_doc_recalls_all": [],
            },
        )
        entry["total"] += 1
        entry["a_basic_passed"] += int(bool(ra["program_check_passed"]))
        entry["b_basic_passed"] += int(bool(rb["program_check_passed"]))
        entry["a_strict_passed"] += int(a_strict_ok)
        entry["b_strict_passed"] += int(b_strict_ok)
        if ra.get("doc_recall_at_k") is not None:
            entry["a_doc_recalls"].append(ra["doc_recall_at_k"])
        if rb.get("doc_recall_all") is not None:
            entry["b_doc_recalls_all"].append(rb["doc_recall_all"])

        per_task_diff.append(
            {
                "id": tid,
                "category": cat,
                "a_basic_passed": bool(ra["program_check_passed"]),
                "b_basic_passed": bool(rb["program_check_passed"]),
                "a_strict_passed": a_strict_ok,
                "a_strict_issues": a_strict_issues,
                "b_strict_passed": b_strict_ok,
                "b_strict_issues": b_strict_issues,
                "a_doc_recall": ra.get("doc_recall_at_k"),
                "b_doc_recall_all": rb.get("doc_recall_all"),
                "a_latency_ms": ra.get("latency_ms"),
                "b_latency_ms": rb.get("latency_ms"),
                "b_model_calls": rb.get("model_calls"),
                "b_repair_count": rb.get("repair_count"),
            }
        )

    for cat, stats in per_category.items():
        ad = stats.pop("a_doc_recalls")
        bd = stats.pop("b_doc_recalls_all")
        stats["a_doc_recall_mean"] = round(sum(ad) / len(ad), 4) if ad else None
        stats["b_doc_recall_all_mean"] = round(sum(bd) / len(bd), 4) if bd else None

    ga_sum = ga_data.get("group_a_summary", {})
    gb_sum = gb_data.get("group_b_summary", {})
    n = max(len(common_ids), 1)

    comparison = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_path": str(bench_path),
        "benchmark_sha256": hashlib.sha256(bench_path.read_bytes()).hexdigest(),
        "compared_tasks": len(common_ids),
        "group_a": {
            "mode": "plain_rag_group_a",
            "model": ga_sum.get("model"),
            "model_digest": ga_sum.get("model_digest"),
            "doc_recall_mean": ga_sum.get("doc_recall_at_k_mean"),
            "keyword_recall_mean": ga_sum.get("keyword_recall_at_k_mean"),
            "citation_validity_rate": ga_sum.get("citation_validity_rate"),
            "refusal_accuracy": ga_sum.get("refusal_accuracy"),
            "basic_program_passed": ga_sum.get("program_check_passed_count"),
            "basic_program_rate": ga_sum.get("program_check_passed_rate"),
            "strict_constraint_passed": ga_strict_passed,
            "strict_constraint_rate": round(ga_strict_passed / n, 4),
            "model_calls_total": len(common_ids),
            "prompt_tokens_total": ga_prompt_tokens,
            "completion_tokens_total": ga_completion_tokens,
            "latency": ga_sum.get("latency"),
            "cloud_calls": 0,
            "cost_cny": 0.0,
        },
        "group_b": {
            "mode": "local_agent_group_b",
            "model": gb_sum.get("model"),
            "model_digest": gb_sum.get("model_digest"),
            "doc_recall_at_k_mean": gb_sum.get("doc_recall_at_k_mean"),
            "doc_recall_all_mean": gb_sum.get("doc_recall_all_mean"),
            "keyword_recall_all_mean": gb_sum.get("keyword_recall_all_mean"),
            "citation_validity_rate": gb_sum.get("citation_validity_rate"),
            "refusal_accuracy": gb_sum.get("refusal_accuracy"),
            "basic_program_passed": gb_sum.get("program_check_passed_count"),
            "basic_program_rate": gb_sum.get("program_check_passed_rate"),
            "strict_constraint_passed": gb_strict_passed,
            "strict_constraint_rate": round(gb_strict_passed / n, 4),
            "tool_calls_total": gb_sum.get("tool_calls_total"),
            "tool_call_accuracy": gb_sum.get("tool_call_accuracy"),
            "retry_count_total": gb_sum.get("retry_count_total"),
            "repair_count_total": gb_sum.get("repair_count_total"),
            "exported_count": gb_sum.get("exported_count"),
            "model_calls_total": gb_sum.get("model_calls_total"),
            "model_calls_mean": gb_sum.get("model_calls_mean"),
            "prompt_tokens_total": gb_sum.get("prompt_tokens_total"),
            "completion_tokens_total": gb_sum.get("completion_tokens_total"),
            "latency": gb_sum.get("latency"),
            "cloud_calls": 0,
            "cost_cny": 0.0,
        },
        "by_category": per_category,
        "per_task_diff": per_task_diff,
        "note": (
            "Apples-to-apples dev-set comparison between Group A (single-pass RAG) and Group B (multi-step local Agent). "
            "Both basic_program_passed and strict_constraint_passed are computed deterministically from saved JSON outputs; "
            "they do not replace human semantic citation-support evaluation."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return comparison


def run_fault_recovery_verification(
    *,
    project_root: Path,
    output_path: Path,
    config_path: str = "configs/default.yaml",
) -> dict[str, Any]:
    """Run 5 reproducible fault-injection & recovery verification cases on real local Qwen3-8B."""
    cfg = load_config(config_path, project_root=project_root)
    corpus_dir = cfg.resolve_path(cfg.paths.corpus_dir)

    cases = [
        {
            "id": "fault_01_transient_search_timeout",
            "description": "search_documents 首次调用注入瞬时超时（fail_times=1），期望重试 1 次后自动恢复并导出 Markdown。",
            "query": "在 Transformer 的缩放点积注意力机制中，为什么计算 Q 和 K 转置的内积后需要除以根号 d_k？",
            "doc_scope": ["happy_ch02_transformer", "course_study_guide_llm_core"],
            "fault_injection": {"tool": "search_documents", "fail_times": 1, "error_type": "transient_timeout"},
            "expected_status": "completed",
            "expected_min_retries": 1,
            "expect_export": True,
        },
        {
            "id": "fault_02_transient_read_io",
            "description": "read_chunks 首次调用注入临时 I/O 错误（fail_times=1），期望重试 1 次后恢复完成出题任务。",
            "query": "根据注意力机制讲义编写 2 道练习题（含题干、答案、解析与来源）。",
            "doc_scope": ["happy_ch02_transformer", "course_study_guide_llm_core"],
            "output_requirements": {"expected_count": 2, "require_citations": True},
            "fault_injection": {"tool": "read_chunks", "fail_times": 1, "error_type": "transient_io_error"},
            "expected_status": "completed",
            "expected_min_retries": 1,
            "expect_export": True,
        },
        {
            "id": "fault_03_exhausted_search_timeout",
            "description": "search_documents 连续失败 2 次（超过单步重试上限 1），期望明确失败而非误报资料不足。",
            "query": "RoBERTa 相比 BERT 做了哪些优化？",
            "doc_scope": ["happy_ch03_plm"],
            "fault_injection": {"tool": "search_documents", "fail_times": 2, "error_type": "transient_timeout"},
            "expected_status": "failed",
            "expected_min_retries": 1,
            "expect_export": False,
        },
        {
            "id": "fault_04_permanent_tool_error",
            "description": "search_documents 触发不可重试永久故障（permanent_error），期望不重试并直接明确终止。",
            "query": "什么是 RAG 评估三元组？",
            "doc_scope": ["rag_ch06_evaluation"],
            "fault_injection": {"tool": "search_documents", "fail_times": 1, "error_type": "permanent_error"},
            "expected_status": "failed",
            "expected_min_retries": 0,
            "expect_export": False,
        },
        {
            "id": "fault_05_refusal_after_search_recovery",
            "description": "语料外拒答题叠加 search_documents 首次瞬时超时，期望先重试恢复工具，再基于真实检索结果判定资料不足。",
            "query": "请根据已导入课程资料查出 2026 年秋季学期本课程期末考试的教室号与座次表。",
            "doc_scope": [],
            "fault_injection": {"tool": "search_documents", "fail_times": 1, "error_type": "transient_timeout"},
            "expected_status": "insufficient_evidence",
            "expected_min_retries": 1,
            "expect_export": True,
        },
    ]

    embedder = create_embedder(cfg.embedding)
    adapter = OllamaAdapter(cfg.local_model)
    results: list[dict[str, Any]] = []

    try:
        with tempfile.TemporaryDirectory(prefix="lsa_fault_verify_") as tmp_str:
            tmp_root = Path(tmp_str)
            store, _index, retriever, _stats = _build_temp_index(
                cfg,
                corpus_dir,
                embedder,
                chunk_size_chars=cfg.ingest.chunk_size_chars,
                chunk_overlap_chars=cfg.ingest.chunk_overlap_chars,
                work_dir=tmp_root / "idx",
            )
            export_dir = tmp_root / "exports"
            model_digest = adapter.get_model_digest()
            agent = LocalStudyAgent(
                cfg,
                store,
                retriever,
                adapter,
                tool_executor=ToolExecutor(retriever=retriever, export_dir=export_dir),
            )

            for idx, c in enumerate(cases, start=1):
                resp = agent.run(
                    c["query"],
                    doc_ids=c.get("doc_scope") or None,
                    output_requirements=c.get("output_requirements"),
                    export=True,
                    fault_injection=c["fault_injection"],
                    persist_task=False,
                )
                status_ok = resp.status == c["expected_status"]
                retry_ok = (
                    resp.retry_count >= c["expected_min_retries"]
                    if c["expected_min_retries"] > 0
                    else resp.retry_count == 0
                )
                export_ok = (resp.export_artifact is not None) if c["expect_export"] else True
                not_misclassified = not (c["expected_status"] == "failed" and resp.insufficient_evidence)
                passed = bool(status_ok and retry_ok and export_ok and not_misclassified)

                rec = {
                    "index": idx,
                    "id": c["id"],
                    "description": c["description"],
                    "fault_injection": c["fault_injection"],
                    "expected_status": c["expected_status"],
                    "actual_status": resp.status,
                    "final_state": resp.final_state,
                    "state_trace": resp.state_trace,
                    "retry_count": resp.retry_count,
                    "repair_count": resp.repair_count,
                    "model_calls": resp.model_calls,
                    "tool_calls": resp.tool_calls,
                    "insufficient_evidence": resp.insufficient_evidence,
                    "cited_chunk_ids": resp.cited_chunk_ids,
                    "exported": resp.export_artifact is not None,
                    "failure_reason": resp.failure_reason,
                    "latency_ms": round(resp.latency_ms, 2),
                    "steps": [
                        {
                            "step_index": s.step_index,
                            "tool_name": s.tool_name,
                            "status": s.status,
                            "result_summary": s.result_summary,
                            "error": s.error,
                        }
                        for s in resp.steps
                    ],
                    "passed": passed,
                }
                results.append(rec)
                print(
                    f"[Fault {idx}/{len(cases)}] {c['id']} | expected={c['expected_status']} "
                    f"actual={resp.status} retries={resp.retry_count} pass={passed}",
                    flush=True,
                )
    finally:
        embedder.unload()
        adapter.unload()

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": cfg.local_model.model_name,
        "model_digest": model_digest,
        "total_cases": len(results),
        "passed_cases": sum(1 for r in results if r["passed"]),
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


# --- PR3 Group C (Hybrid Router v1), Group D (Cloud Reference), A/B/C/D Comparison & Escalation Verification ---


def _select_benchmark_tasks(
    benchmark: dict[str, Any],
    eval_cfg: dict[str, Any],
    group_cfg: dict[str, Any],
    max_tasks_override: int | None = None,
) -> list[dict[str, Any]]:
    tasks = benchmark["tasks"]
    by_id = {t["id"]: t for t in tasks}
    subset_key = group_cfg.get("task_ids_key")
    if subset_key and subset_key in eval_cfg:
        selected = [by_id[tid] for tid in eval_cfg[subset_key] if tid in by_id]
    else:
        selected = list(tasks)
    if max_tasks_override is not None:
        return selected[:max_tasks_override]
    if "max_tasks" in group_cfg:
        return selected[: int(group_cfg["max_tasks"])]
    return selected


def _summarize_agent_group(
    records: list[dict[str, Any]],
    *,
    execution_mode: str,
    local_model_name: str,
    local_model_digest: str | None,
    cloud_model_id: str,
    router_version: str,
    price_date: str,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
    top_k: int,
    ingest_stats: dict[str, Any],
    experiment_budget: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base = _summarize_group_b(
        records,
        model_name=local_model_name if execution_mode != "cloud" else cloud_model_id,
        model_digest=local_model_digest if execution_mode != "cloud" else None,
        chunk_size_chars=chunk_size_chars,
        chunk_overlap_chars=chunk_overlap_chars,
        top_k=top_k,
        ingest_stats=ingest_stats,
    )
    n = max(len(records), 1)
    strict_passed = sum(1 for r in records if r["strict_check_passed"])
    local_indep_count = sum(
        1 for r in records if r.get("cloud_calls", 0) == 0 and r["strict_check_passed"]
    )
    escalated_tasks = sum(1 for r in records if r.get("cloud_calls", 0) > 0)
    trigger_counts: dict[str, int] = {}
    for r in records:
        for esc in r.get("escalations") or []:
            if esc.get("escalated"):
                code = str(esc.get("trigger_code") or "unknown")
                trigger_counts[code] = trigger_counts.get(code, 0) + 1

    local_calls_total = sum(int(r.get("local_model_calls") or 0) for r in records)
    cloud_calls_total = sum(int(r.get("cloud_calls") or 0) for r in records)
    support_calls_total = sum(int(r.get("support_check_calls") or 0) for r in records)
    support_lat_total = round(sum(float(r.get("support_check_latency_ms") or 0.0) for r in records), 2)
    support_checked_claims_total = sum(int(r.get("support_checked_claims") or 0) for r in records)
    support_supported_total = sum(int(r.get("support_supported_count") or 0) for r in records)
    support_unsupported_total = sum(int(r.get("support_unsupported_count") or 0) for r in records)
    support_uncertain_total = sum(int(r.get("support_uncertain_count") or 0) for r in records)
    low_ret_tasks = sum(1 for r in records if r.get("low_retrieval_triggered"))
    cost_total = round(sum(float(r.get("cost_cny") or 0.0) for r in records), 6)
    cost_unknown_count = sum(1 for r in records if r.get("cost_unknown"))

    base.update(
        {
            "execution_mode": execution_mode,
            "local_model": local_model_name if execution_mode != "cloud" else "",
            "cloud_model": cloud_model_id,
            "router_version": router_version,
            "price_date": price_date,
            "local_model_calls_total": local_calls_total,
            "support_check_calls_total": support_calls_total,
            "support_check_latency_total_ms": support_lat_total,
            "support_check_latency_mean_ms": round(support_lat_total / n, 2),
            "support_checked_claims_total": support_checked_claims_total,
            "support_supported_total": support_supported_total,
            "support_unsupported_total": support_unsupported_total,
            "support_uncertain_total": support_uncertain_total,
            "support_checker_pass_rate": (
                round(support_supported_total / support_checked_claims_total, 4)
                if support_checked_claims_total > 0
                else None
            ),
            "low_retrieval_triggered_tasks": low_ret_tasks,
            "cloud_calls_total": cloud_calls_total,
            "cloud_calls_mean": round(cloud_calls_total / n, 2),
            "local_independent_completed_count": local_indep_count,
            "local_independent_completion_rate": round(local_indep_count / n, 4),
            "cloud_escalated_task_count": escalated_tasks,
            "cloud_escalation_rate": round(escalated_tasks / n, 4),
            "escalation_trigger_counts": trigger_counts,
            "cost_cny_total": cost_total,
            "cost_per_task_cny": round(cost_total / n, 6),
            "cost_per_strict_passed_task_cny": (
                round(cost_total / strict_passed, 6) if strict_passed > 0 else None
            ),
            "cost_unknown_count": cost_unknown_count,
            "prompt_tokens_local": sum(int(r.get("prompt_tokens_local") or 0) for r in records),
            "completion_tokens_local": sum(int(r.get("completion_tokens_local") or 0) for r in records),
            "prompt_tokens_cloud": sum(int(r.get("prompt_tokens_cloud") or 0) for r in records),
            "completion_tokens_cloud": sum(int(r.get("completion_tokens_cloud") or 0) for r in records),
            "cloud_uploaded_chars_total": sum(int(r.get("cloud_uploaded_chars") or 0) for r in records),
            "experiment_budget": experiment_budget,
            "note": (
                f"Group {'B (Pure Local Agent)' if execution_mode == 'local' else (f'C (Hybrid Router {router_version})' if execution_mode == 'hybrid' else 'D (Cloud Reference)')} "
                "dev-set evaluation; programmatic checks do not replace PR5 human blind grading."
            ),
        }
    )
    return base


def _run_cloud_or_hybrid_evaluation(
    eval_config_path: Path,
    *,
    execution_mode: str,
    group_key: str,
    project_root: Path,
    output_path: Path | None = None,
    max_tasks_override: int | None = None,
) -> dict[str, Any]:
    eval_cfg = yaml.safe_load(eval_config_path.read_text(encoding="utf-8"))
    base_config = load_config(eval_cfg.get("base_config", "configs/default.yaml"), project_root=project_root)

    corpus_dir = base_config.resolve_path(eval_cfg.get("corpus_dir", "data/corpus"))
    bench_path = base_config.resolve_path(eval_cfg.get("dev_benchmark_path", "benchmarks/dev_tasks_30.json"))
    g_cfg = eval_cfg.get(group_key, {})
    default_out = f"reports/eval_dev_{group_key}.json"
    out_path = output_path or base_config.resolve_path(g_cfg.get("output_path", default_out))

    bench_bytes = bench_path.read_bytes()
    benchmark = json.loads(bench_bytes.decode("utf-8"))
    selected_tasks = _select_benchmark_tasks(benchmark, eval_cfg, g_cfg, max_tasks_override=max_tasks_override)

    chunk_size = int(g_cfg.get("chunk_size_chars", base_config.ingest.chunk_size_chars))
    overlap = int(g_cfg.get("chunk_overlap_chars", base_config.ingest.chunk_overlap_chars))
    top_k = int(g_cfg.get("top_k", base_config.agent.default_top_k))
    local_model_name = str(g_cfg.get("local_model_name", base_config.local_model.model_name))
    cloud_model_id = str(g_cfg.get("cloud_model_id", base_config.cloud_model.model_id))
    max_cloud_calls = int(
        g_cfg.get(
            "max_cloud_calls_per_task",
            base_config.cloud_model.max_requests_per_task
            if execution_mode == "hybrid"
            else base_config.cloud_model.max_cloud_mode_requests_per_task,
        )
    )
    max_task_budget = float(g_cfg.get("max_task_budget_cny", base_config.cloud_model.max_budget_cny))
    max_exp_budget = float(
        g_cfg.get("max_experiment_budget_cny", base_config.cloud_model.max_experiment_budget_cny)
    )

    run_cfg = base_config.model_copy(deep=True)
    run_cfg.ingest.chunk_size_chars = chunk_size
    run_cfg.ingest.chunk_overlap_chars = overlap
    run_cfg.retrieval.top_k = top_k
    run_cfg.agent.default_top_k = top_k
    run_cfg.local_model.model_name = local_model_name
    run_cfg.cloud_model.enabled = True
    run_cfg.cloud_model.model_id = cloud_model_id
    run_cfg.cloud_model.max_budget_cny = max_task_budget
    run_cfg.cloud_model.max_experiment_budget_cny = max_exp_budget
    if execution_mode == "hybrid":
        run_cfg.cloud_model.max_requests_per_task = max_cloud_calls
    else:
        run_cfg.cloud_model.max_cloud_mode_requests_per_task = max_cloud_calls

    exp_ledger = ExperimentBudgetLedger(
        max_cost_cny=max_exp_budget,
        pricing=run_cfg.cloud_model.pricing,
    )
    embedder = create_embedder(run_cfg.embedding)
    local_adapter = (
        OllamaAdapter(run_cfg.local_model, model_name_override=local_model_name)
        if execution_mode == "hybrid"
        else None
    )
    cloud_adapter = CloudOpenAIAdapter(run_cfg.cloud_model, model_id_override=cloud_model_id)

    records: list[dict[str, Any]] = []
    local_digest: str | None = None
    tag = "GroupC" if execution_mode == "hybrid" else "GroupD"
    try:
        with tempfile.TemporaryDirectory(prefix=f"lsa_eval_{group_key}_") as tmp_root_str:
            tmp_root = Path(tmp_root_str)
            print(f"[{tag}] Indexing corpus ({chunk_size}/{overlap})...", flush=True)
            store, _index, retriever, ingest_stats = _build_temp_index(
                run_cfg,
                corpus_dir,
                embedder,
                chunk_size_chars=chunk_size,
                chunk_overlap_chars=overlap,
                work_dir=tmp_root / "index_work",
            )
            export_dir = tmp_root / "exports"
            if local_adapter is not None:
                local_digest = local_adapter.get_model_digest()
            executor = ToolExecutor(retriever=retriever, export_dir=export_dir)
            agent = LocalStudyAgent(
                run_cfg,
                store,
                retriever,
                local_adapter,
                cloud_model=cloud_adapter,
                tool_executor=executor,
                experiment_ledger=exp_ledger,
            )

            for idx, task in enumerate(selected_tasks, start=1):
                resp = agent.run(
                    task["query"],
                    doc_ids=task.get("doc_scope") or None,
                    output_requirements=task.get("output_constraints") or None,
                    execution_mode=execution_mode,  # type: ignore[arg-type]
                    export=True,
                    fault_injection=task.get("fault_injection"),
                    persist_task=False,
                )
                rec = _record_from_agent_response(idx, task, resp, top_k=top_k)
                records.append(rec)
                print(
                    f"[{tag} {idx:02d}/{len(selected_tasks)}] {task['id']} ({task['category']}) | "
                    f"status={rec['status']} src={rec['completion_source']} strict={rec['strict_check_passed']} "
                    f"local={rec['local_model_calls']} cloud={rec['cloud_calls']} "
                    f"cost=¥{rec['cost_cny']:.6f} lat={rec['latency_ms']:.0f}ms",
                    flush=True,
                )
    finally:
        embedder.unload()
        if local_adapter is not None:
            local_adapter.unload()

    summary = _summarize_agent_group(
        records,
        execution_mode=execution_mode,
        local_model_name=local_model_name,
        local_model_digest=local_digest,
        cloud_model_id=cloud_model_id,
        router_version=run_cfg.cloud_model.router_version,
        price_date=run_cfg.cloud_model.pricing.price_date,
        chunk_size_chars=chunk_size,
        chunk_overlap_chars=overlap,
        top_k=top_k,
        ingest_stats=ingest_stats,
        experiment_budget=exp_ledger.summary(),
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eval_config": str(eval_config_path),
        "benchmark_path": str(bench_path),
        "benchmark_sha256": hashlib.sha256(bench_bytes).hexdigest(),
        "task_ids": [t["id"] for t in selected_tasks],
        "embedding_model": run_cfg.embedding.model_name,
        "cloud_config": {
            "provider": run_cfg.cloud_model.provider,
            "base_url": run_cfg.cloud_model.base_url,
            "model_id": cloud_model_id,
            "enable_thinking": run_cfg.cloud_model.enable_thinking,
            "router_version": run_cfg.cloud_model.router_version,
            "max_cloud_calls_per_task": max_cloud_calls,
            "max_task_budget_cny": max_task_budget,
            "max_experiment_budget_cny": max_exp_budget,
            "pricing": run_cfg.cloud_model.pricing.model_dump(),
        },
        f"{group_key}_summary": summary,
        f"{group_key}_results": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def run_group_c_evaluation(
    eval_config_path: Path,
    *,
    project_root: Path,
    output_path: Path | None = None,
    max_tasks_override: int | None = None,
) -> dict[str, Any]:
    """Run Group C (Hybrid Local-first + Router v1 Cloud Escalation) on the PR3 dev subset."""
    return _run_cloud_or_hybrid_evaluation(
        eval_config_path,
        execution_mode="hybrid",
        group_key="group_c",
        project_root=project_root,
        output_path=output_path,
        max_tasks_override=max_tasks_override,
    )


def run_group_d_evaluation(
    eval_config_path: Path,
    *,
    project_root: Path,
    output_path: Path | None = None,
    max_tasks_override: int | None = None,
) -> dict[str, Any]:
    """Run Group D (Cloud Reference Agent) on the PR3 dev subset."""
    return _run_cloud_or_hybrid_evaluation(
        eval_config_path,
        execution_mode="cloud",
        group_key="group_d",
        project_root=project_root,
        output_path=output_path,
        max_tasks_override=max_tasks_override,
    )


def build_abcd_comparison(
    *,
    bench_path: Path,
    group_a_path: Path,
    group_b_path: Path,
    group_c_path: Path,
    group_d_path: Path,
    output_path: Path,
    task_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Compare Groups A, B, C, and D on the exact same dev task subset with unified strict checks."""
    benchmark = json.loads(bench_path.read_text(encoding="utf-8"))
    tasks_by_id = {t["id"]: t for t in benchmark["tasks"]}

    ga_data = json.loads(group_a_path.read_text(encoding="utf-8"))
    gb_data = json.loads(group_b_path.read_text(encoding="utf-8"))
    gc_data = json.loads(group_c_path.read_text(encoding="utf-8"))
    gd_data = json.loads(group_d_path.read_text(encoding="utf-8"))

    ga_map = {r["id"]: r for r in ga_data.get("group_a_results", [])}
    gb_map = {r["id"]: r for r in gb_data.get("group_b_results", [])}
    gc_map = {r["id"]: r for r in gc_data.get("group_c_results", [])}
    gd_map = {r["id"]: r for r in gd_data.get("group_d_results", [])}

    candidate_ids = task_ids or [t["id"] for t in benchmark["tasks"]]
    common_ids = [
        tid
        for tid in candidate_ids
        if tid in tasks_by_id and tid in ga_map and tid in gb_map and tid in gc_map and tid in gd_map
    ]
    n = max(len(common_ids), 1)

    def _agg_rag_a() -> dict[str, Any]:
        recs = [ga_map[tid] for tid in common_ids]
        answerable = [r for r in recs if not tasks_by_id[r["id"]].get("expect_refusal")]
        refusal = [r for r in recs if tasks_by_id[r["id"]].get("expect_refusal")]
        strict_count = 0
        for r in recs:
            ok, _ = evaluate_strict_constraints(
                tasks_by_id[r["id"]],
                answer=r["answer"],
                cited_chunk_ids=r["cited_chunk_ids"],
                invalid_citations=r["invalid_citations"],
                insufficient_evidence=r["insufficient_evidence"],
                truncated=r["truncated"],
                status="insufficient_evidence" if r["insufficient_evidence"] else "completed",
                structured_output=None,
            )
            strict_count += int(ok)
        valid_c = sum(len(r["cited_chunk_ids"]) for r in recs)
        invalid_c = sum(len(r["invalid_citations"]) for r in recs)
        dr = [r["doc_recall_at_k"] for r in answerable if r.get("doc_recall_at_k") is not None]
        return {
            "mode": "plain_rag_group_a",
            "model": ga_data.get("group_a_summary", {}).get("model", "qwen3:8b"),
            "doc_recall_mean": round(sum(dr) / len(dr), 4) if dr else 0.0,
            "citation_validity_rate": round(valid_c / max(valid_c + invalid_c, 1), 4),
            "citation_valid_total": valid_c,
            "citation_invalid_total": invalid_c,
            "refusal_accuracy": round(
                sum(1 for r in refusal if r["program_check_passed"]) / max(len(refusal), 1), 4
            ),
            "basic_program_passed": sum(1 for r in recs if r["program_check_passed"]),
            "basic_program_rate": round(sum(1 for r in recs if r["program_check_passed"]) / n, 4),
            "strict_constraint_passed": strict_count,
            "strict_constraint_rate": round(strict_count / n, 4),
            "local_independent_completed": strict_count,
            "local_independent_completion_rate": round(strict_count / n, 4),
            "cloud_escalated_tasks": 0,
            "cloud_escalation_rate": 0.0,
            "local_model_calls_total": len(recs),
            "cloud_calls_total": 0,
            "model_calls_total": len(recs),
            "prompt_tokens_local": sum(int(r.get("prompt_tokens") or 0) for r in recs),
            "completion_tokens_local": sum(int(r.get("completion_tokens") or 0) for r in recs),
            "prompt_tokens_cloud": 0,
            "completion_tokens_cloud": 0,
            "cost_cny_total": 0.0,
            "cost_per_task_cny": 0.0,
            "cost_per_strict_passed_cny": 0.0,
            "latency": summarize_latencies([float(r.get("latency_ms") or 0.0) for r in recs]),
        }

    def _agg_agent(
        rec_map: dict[str, dict[str, Any]],
        *,
        mode_name: str,
        model_label: str,
        price_date: str = "",
    ) -> dict[str, Any]:
        recs = [rec_map[tid] for tid in common_ids]
        answerable = [r for r in recs if not r.get("expect_refusal")]
        refusal = [r for r in recs if r.get("expect_refusal")]
        strict_count = sum(1 for r in recs if r["strict_check_passed"])
        basic_count = sum(1 for r in recs if r["program_check_passed"])
        valid_c = sum(len(r["cited_chunk_ids"]) for r in recs)
        invalid_c = sum(len(r["invalid_citations"]) for r in recs)
        dr = [r["doc_recall_all"] for r in answerable if r.get("doc_recall_all") is not None]
        tool_total = sum(int(r.get("tool_calls") or 0) for r in recs)
        tool_valid = sum(int(r.get("tool_calls_valid") or 0) for r in recs)
        local_calls = sum(
            int(r.get("local_model_calls", r.get("model_calls", 0) - r.get("cloud_calls", 0)))
            for r in recs
        )
        cloud_calls = sum(int(r.get("cloud_calls") or 0) for r in recs)
        local_indep = sum(
            1 for r in recs if int(r.get("cloud_calls") or 0) == 0 and r["strict_check_passed"]
        )
        escalated = sum(1 for r in recs if int(r.get("cloud_calls") or 0) > 0)
        cost_total = round(sum(float(r.get("cost_cny") or 0.0) for r in recs), 6)
        p_local = sum(
            int(r.get("prompt_tokens_local", r.get("prompt_tokens_total", 0) if cloud_calls == 0 else 0))
            for r in recs
        )
        c_local = sum(
            int(
                r.get(
                    "completion_tokens_local",
                    r.get("completion_tokens_total", 0) if cloud_calls == 0 else 0,
                )
            )
            for r in recs
        )
        p_cloud = sum(int(r.get("prompt_tokens_cloud") or 0) for r in recs)
        c_cloud = sum(int(r.get("completion_tokens_cloud") or 0) for r in recs)
        return {
            "mode": mode_name,
            "model": model_label,
            "price_date": price_date,
            "doc_recall_mean": round(sum(dr) / len(dr), 4) if dr else 0.0,
            "citation_validity_rate": round(valid_c / max(valid_c + invalid_c, 1), 4),
            "citation_valid_total": valid_c,
            "citation_invalid_total": invalid_c,
            "refusal_accuracy": round(
                sum(1 for r in refusal if r["program_check_passed"]) / max(len(refusal), 1), 4
            ),
            "tool_call_accuracy": round(tool_valid / max(tool_total, 1), 4),
            "tool_calls_total": tool_total,
            "exported_count": sum(1 for r in recs if r.get("exported")),
            "basic_program_passed": basic_count,
            "basic_program_rate": round(basic_count / n, 4),
            "strict_constraint_passed": strict_count,
            "strict_constraint_rate": round(strict_count / n, 4),
            "local_independent_completed": local_indep,
            "local_independent_completion_rate": round(local_indep / n, 4),
            "cloud_escalated_tasks": escalated,
            "cloud_escalation_rate": round(escalated / n, 4),
            "local_model_calls_total": local_calls,
            "cloud_calls_total": cloud_calls,
            "model_calls_total": local_calls + cloud_calls,
            "repair_count_total": sum(int(r.get("repair_count") or 0) for r in recs),
            "prompt_tokens_local": p_local,
            "completion_tokens_local": c_local,
            "prompt_tokens_cloud": p_cloud,
            "completion_tokens_cloud": c_cloud,
            "cost_cny_total": cost_total,
            "cost_per_task_cny": round(cost_total / n, 6),
            "cost_per_strict_passed_cny": (
                round(cost_total / strict_count, 6) if strict_count > 0 else None
            ),
            "latency": summarize_latencies([float(r.get("latency_ms") or 0.0) for r in recs]),
        }

    gc_sum = gc_data.get("group_c_summary", {})
    gd_sum = gd_data.get("group_d_summary", {})
    gb_sum = gb_data.get("group_b_summary", {})

    by_category: dict[str, dict[str, Any]] = {}
    per_task_diff: list[dict[str, Any]] = []
    for tid in common_ids:
        task = tasks_by_id[tid]
        cat = task["category"]
        ra, rb, rc, rd = ga_map[tid], gb_map[tid], gc_map[tid], gd_map[tid]
        a_ok, a_issues = evaluate_strict_constraints(
            task,
            answer=ra["answer"],
            cited_chunk_ids=ra["cited_chunk_ids"],
            invalid_citations=ra["invalid_citations"],
            insufficient_evidence=ra["insufficient_evidence"],
            truncated=ra["truncated"],
            status="insufficient_evidence" if ra["insufficient_evidence"] else "completed",
        )
        entry = by_category.setdefault(
            cat,
            {
                "total": 0,
                "a_strict": 0,
                "b_strict": 0,
                "c_strict": 0,
                "d_strict": 0,
                "c_cloud_calls": 0,
                "d_cloud_calls": 0,
                "c_cost_cny": 0.0,
                "d_cost_cny": 0.0,
            },
        )
        entry["total"] += 1
        entry["a_strict"] += int(a_ok)
        entry["b_strict"] += int(bool(rb["strict_check_passed"]))
        entry["c_strict"] += int(bool(rc["strict_check_passed"]))
        entry["d_strict"] += int(bool(rd["strict_check_passed"]))
        entry["c_cloud_calls"] += int(rc.get("cloud_calls") or 0)
        entry["d_cloud_calls"] += int(rd.get("cloud_calls") or 0)
        entry["c_cost_cny"] = round(entry["c_cost_cny"] + float(rc.get("cost_cny") or 0.0), 6)
        entry["d_cost_cny"] = round(entry["d_cost_cny"] + float(rd.get("cost_cny") or 0.0), 6)

        per_task_diff.append(
            {
                "id": tid,
                "category": cat,
                "a_strict": a_ok,
                "a_issues": a_issues,
                "b_strict": bool(rb["strict_check_passed"]),
                "b_issues": rb.get("strict_check_issues", []),
                "c_strict": bool(rc["strict_check_passed"]),
                "c_issues": rc.get("strict_check_issues", []),
                "c_completion_source": rc.get("completion_source"),
                "c_cloud_calls": rc.get("cloud_calls", 0),
                "c_cost_cny": rc.get("cost_cny", 0.0),
                "c_latency_ms": rc.get("latency_ms"),
                "d_strict": bool(rd["strict_check_passed"]),
                "d_issues": rd.get("strict_check_issues", []),
                "d_completion_source": rd.get("completion_source"),
                "d_cloud_calls": rd.get("cloud_calls", 0),
                "d_cost_cny": rd.get("cost_cny", 0.0),
                "d_latency_ms": rd.get("latency_ms"),
            }
        )

    comparison = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_path": str(bench_path),
        "benchmark_sha256": hashlib.sha256(bench_path.read_bytes()).hexdigest(),
        "compared_tasks": len(common_ids),
        "task_ids": common_ids,
        "group_a": _agg_rag_a(),
        "group_b": _agg_agent(
            gb_map,
            mode_name="local_agent_group_b",
            model_label=str(gb_sum.get("model", "qwen3:8b")),
        ),
        "group_c": _agg_agent(
            gc_map,
            mode_name="hybrid_agent_group_c",
            model_label=f"{gc_sum.get('local_model', 'qwen3:8b')} + {gc_sum.get('cloud_model', '')}",
            price_date=str(gc_sum.get("price_date", "")),
        ),
        "group_d": _agg_agent(
            gd_map,
            mode_name="cloud_agent_group_d",
            model_label=str(gd_sum.get("cloud_model", "")),
            price_date=str(gd_sum.get("price_date", "")),
        ),
        "by_category": by_category,
        "per_task_diff": per_task_diff,
        "note": (
            "Apples-to-apples PR3 dev-subset comparison across Group A (Plain RAG), Group B (Local Agent), "
            "Group C (Hybrid Local + Router v1 Cloud), and Group D (Cloud Reference Agent) on identical tasks. "
            "Programmatic strict checks do not replace PR5 human blind citation-support grading."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return comparison


def run_escalation_verification(
    *,
    project_root: Path,
    output_path: Path,
    config_path: str = "configs/default.yaml",
) -> dict[str, Any]:
    """Run 5 reproducible PR3 Router-v1 escalation & budget-gate verification cases on real local+cloud models."""
    cfg = load_config(config_path, project_root=project_root)
    cfg.cloud_model.enabled = True
    corpus_dir = cfg.resolve_path(cfg.paths.corpus_dir)

    exp_ledger = ExperimentBudgetLedger(
        max_cost_cny=cfg.cloud_model.max_experiment_budget_cny,
        pricing=cfg.cloud_model.pricing,
    )

    cases = [
        {
            "id": "esc_01_t3_validation_to_cloud",
            "description": "本地生成及本地修复注入虚假引用（validate_result 两次失败），路由 v1 T3 触发云端升级，云端输出通过校验并导出。",
            "query": "根据注意力机制讲义编写 2 道练习题（含题干、答案、解析与来源）。",
            "doc_scope": ["happy_ch02_transformer", "course_study_guide_llm_core"],
            "output_requirements": {"expected_count": 2, "require_citations": True},
            "local_fault_injection": {"stage": "generating", "fail_times": 2, "error_type": "invalid_citation"},
            "budget": TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
            "expected_status": "completed",
            "expected_completion_source": "cloud_escalated",
            "expected_trigger": "v1_T3_validation_failed",
            "expected_min_cloud_calls": 1,
        },
        {
            "id": "esc_02_t1_invalid_json_to_cloud",
            "description": "本地结构化输出及修复连续解析失败（invalid_json），路由 v1 T1 触发云端升级，云端输出通过校验并完成。",
            "query": "在 Transformer 的缩放点积注意力机制中，为什么计算 Q 和 K 转置的内积后需要除以根号 d_k？",
            "doc_scope": ["happy_ch02_transformer", "course_study_guide_llm_core"],
            "local_fault_injection": {"stage": "generating", "fail_times": 2, "error_type": "invalid_json"},
            "budget": TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
            "expected_status": "completed",
            "expected_completion_source": "cloud_escalated",
            "expected_trigger": "v1_T1_structured_output_invalid",
            "expected_min_cloud_calls": 1,
        },
        {
            "id": "esc_03_t2_disallowed_tool_to_cloud",
            "description": "本地规划及修复连续输出非白名单工具（disallowed_tool），路由 v1 T2 触发云端规划升级，后续本地执行工具与生成完成。",
            "query": "什么是 RAG 评估三元组（RAG Triad）？请标明来源。",
            "doc_scope": ["rag_ch06_evaluation"],
            "local_fault_injection": {"stage": "planning", "fail_times": 2, "error_type": "disallowed_tool"},
            "budget": TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
            "expected_status": "completed",
            "expected_completion_source": "cloud_escalated",
            "expected_trigger": "v1_T2_tool_call_or_arg_failed",
            "expected_min_cloud_calls": 1,
        },
        {
            "id": "esc_04_zero_budget_blocks_cloud",
            "description": "本地校验失败且处于 hybrid 模式，但任务云端预算设为 ¥0.00，必须阻断云端请求（cloud_calls=0）并明确失败。",
            "query": "RoBERTa 相比 BERT 做了哪些优化？",
            "doc_scope": ["happy_ch03_plm"],
            "local_fault_injection": {"stage": "generating", "fail_times": 2, "error_type": "invalid_citation"},
            "budget": TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.0),
            "expected_status": "failed",
            "expected_completion_source": "none",
            "expected_trigger": "v1_T3_validation_failed",
            "expected_min_cloud_calls": 0,
            "expected_max_cloud_calls": 0,
        },
        {
            "id": "esc_05_local_independent_no_cloud",
            "description": "开启 hybrid 模式与预算，执行常规课程问答，期望本地独立完成且云端调用 0 次（验证日志可区分本地独立完成）。",
            "query": "大语言模型推理优化中，KV Cache 的核心作用是什么？请标明来源。",
            "doc_scope": ["llm_fund_ch06_inference"],
            "local_fault_injection": None,
            "budget": TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
            "expected_status": "completed",
            "expected_completion_source": "local_only",
            "expected_trigger": None,
            "expected_min_cloud_calls": 0,
            "expected_max_cloud_calls": 0,
        },
    ]

    embedder = create_embedder(cfg.embedding)
    local_adapter = OllamaAdapter(cfg.local_model)
    cloud_adapter = CloudOpenAIAdapter(cfg.cloud_model)
    results: list[dict[str, Any]] = []

    try:
        with tempfile.TemporaryDirectory(prefix="lsa_pr3_esc_") as tmp_str:
            tmp_root = Path(tmp_str)
            store, _index, retriever, _stats = _build_temp_index(
                cfg,
                corpus_dir,
                embedder,
                chunk_size_chars=cfg.ingest.chunk_size_chars,
                chunk_overlap_chars=cfg.ingest.chunk_overlap_chars,
                work_dir=tmp_root / "idx",
            )
            export_dir = tmp_root / "exports"
            local_digest = local_adapter.get_model_digest()
            agent = LocalStudyAgent(
                cfg,
                store,
                retriever,
                local_adapter,
                cloud_model=cloud_adapter,
                tool_executor=ToolExecutor(retriever=retriever, export_dir=export_dir),
                experiment_ledger=exp_ledger,
            )

            for idx, c in enumerate(cases, start=1):
                resp = agent.run(
                    c["query"],
                    doc_ids=c.get("doc_scope") or None,
                    output_requirements=c.get("output_requirements"),
                    execution_mode="hybrid",
                    budget=c["budget"],
                    export=True,
                    local_fault_injection=c["local_fault_injection"],
                    persist_task=False,
                )
                triggers_seen = [e.trigger_code for e in resp.escalations]
                status_ok = resp.status == c["expected_status"]
                src_ok = resp.completion_source == c["expected_completion_source"]
                min_cc_ok = resp.cloud_calls >= c["expected_min_cloud_calls"]
                max_cc_ok = (
                    resp.cloud_calls <= c["expected_max_cloud_calls"]
                    if "expected_max_cloud_calls" in c
                    else True
                )
                trig_ok = (
                    (c["expected_trigger"] in triggers_seen)
                    if c["expected_trigger"] is not None
                    else len(triggers_seen) == 0
                )
                cite_ok = (len(resp.invalid_citations) == 0) if c["expected_status"] == "completed" else True
                passed = bool(status_ok and src_ok and min_cc_ok and max_cc_ok and trig_ok and cite_ok)

                rec = {
                    "index": idx,
                    "id": c["id"],
                    "description": c["description"],
                    "expected_status": c["expected_status"],
                    "actual_status": resp.status,
                    "expected_completion_source": c["expected_completion_source"],
                    "actual_completion_source": resp.completion_source,
                    "state_trace": resp.state_trace,
                    "local_model_calls": resp.local_model_calls,
                    "cloud_calls": resp.cloud_calls,
                    "cost_cny": resp.cost_cny,
                    "price_date": resp.price_date,
                    "escalations": [e.model_dump() for e in resp.escalations],
                    "cloud_uploaded_chunks": resp.cloud_uploaded_chunks,
                    "cloud_uploaded_chars": resp.cloud_uploaded_chars,
                    "cited_chunk_ids": resp.cited_chunk_ids,
                    "invalid_citations": resp.invalid_citations,
                    "exported": resp.export_artifact is not None,
                    "failure_reason": resp.failure_reason,
                    "latency_ms": round(resp.latency_ms, 2),
                    "passed": passed,
                }
                results.append(rec)
                print(
                    f"[Esc {idx}/{len(cases)}] {c['id']} | status={resp.status} src={resp.completion_source} "
                    f"cloud={resp.cloud_calls} cost=¥{resp.cost_cny:.6f} pass={passed}",
                    flush=True,
                )
    finally:
        embedder.unload()
        local_adapter.unload()

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "local_model": cfg.local_model.model_name,
        "local_model_digest": local_digest,
        "cloud_model": cfg.cloud_model.model_id,
        "price_date": cfg.cloud_model.pricing.price_date,
        "total_cases": len(results),
        "passed_cases": sum(1 for r in results if r["passed"]),
        "total_cloud_calls": sum(r["cloud_calls"] for r in results),
        "total_cost_cny": round(sum(r["cost_cny"] for r in results), 6),
        "experiment_budget": exp_ledger.summary(),
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload

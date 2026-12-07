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

from local_study_agent.agent.state_machine import LocalStudyAgent
from local_study_agent.config import AppConfig, load_config
from local_study_agent.evaluation.metrics import (
    citation_validity_rate,
    doc_recall_at_k,
    keyword_recall_at_k,
    summarize_latencies,
)
from local_study_agent.evaluation.rag_eval import _build_temp_index
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.embedder import create_embedder
from local_study_agent.schemas import AgentResponse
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

    prompt_tokens = sum(ev.prompt_tokens or 0 for ev in resp.run_events)
    completion_tokens = sum(ev.completion_tokens or 0 for ev in resp.run_events)

    return {
        "index": idx,
        "id": task["id"],
        "category": task["category"],
        "query": task["query"],
        "expect_refusal": bool(task.get("expect_refusal", False)),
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
        "required_point_coverage": round(point_coverage, 4) if point_coverage is not None else None,
        "program_check_passed": basic_ok,
        "strict_check_passed": strict_ok,
        "strict_check_issues": strict_issues,
        "model_calls": resp.model_calls,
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
        "cloud_calls": resp.cloud_calls,
        "cost_cny": resp.cost_cny,
        "latency_ms": round(resp.latency_ms, 2),
        "prompt_tokens_total": prompt_tokens,
        "completion_tokens_total": completion_tokens,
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

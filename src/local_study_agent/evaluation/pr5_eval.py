"""PR5 frozen 60-task main evaluation, three ablations, 20-task repeatability runner, and recomputable aggregator."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from local_study_agent.agent.rag import PlainRAGPipeline
from local_study_agent.agent.state_machine import LocalStudyAgent
from local_study_agent.agent.support_checker import SupportChecker, extract_key_claims
from local_study_agent.budget import BudgetLedgerEntry, ExperimentBudgetLedger
from local_study_agent.config import AppConfig, load_config
from local_study_agent.evaluation.agent_eval import (
    _record_from_agent_response,
    _summarize_agent_group,
    evaluate_strict_constraints,
)
from local_study_agent.evaluation.metrics import (
    citation_validity_rate,
    doc_recall_at_k,
    keyword_recall_at_k,
    summarize_latencies,
)
from local_study_agent.evaluation.rag_eval import _build_temp_index
from local_study_agent.freeze import verify_frozen_manifest
from local_study_agent.models.base import ModelAdapter
from local_study_agent.models.cloud import CloudOpenAIAdapter
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.embedder import BaseEmbedder, create_embedder
from local_study_agent.schemas import TaskBudget
from local_study_agent.tools.executor import FaultInjector, ToolExecutor

MAIN_GROUP_IDS = ("group_a", "group_b", "group_c_v1", "group_c_v2", "group_d")
ABLATION_GROUP_IDS = ("ablation_b_no_repair", "ablation_cv2_cap0", "ablation_cv2_cap1")
REPEAT_GROUP_IDS = (
    "repeat_group_a",
    "repeat_group_b",
    "repeat_group_c_v1",
    "repeat_group_c_v2",
    "repeat_group_d",
)
ALL_PR5_GROUP_IDS = MAIN_GROUP_IDS + ABLATION_GROUP_IDS + REPEAT_GROUP_IDS


class _ColdStartPing(BaseModel):
    ok: bool = True


def _get_git_commit(project_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def verify_frozen_or_raise(project_root: Path) -> dict[str, Any]:
    """Verify PR4 frozen experiment manifest before running any PR5 evaluation."""
    ok, mismatches, live = verify_frozen_manifest(project_root)
    if not ok:
        raise RuntimeError(f"Frozen PR5 manifest verification failed: {mismatches}")
    return live


def build_frozen_app_config(project_root: Path, frozen_spec: dict[str, Any]) -> AppConfig:
    """Construct AppConfig strictly honoring every parameter in configs/frozen_pr5.yaml."""
    cfg = load_config(frozen_spec.get("base_config", "configs/default.yaml"), project_root=project_root)

    lm = frozen_spec.get("models", {}).get("local_main", {})
    cfg.local_model.model_name = str(lm.get("model_name", cfg.local_model.model_name))
    cfg.local_model.expected_digest = str(lm.get("expected_digest", cfg.local_model.expected_digest))
    cfg.local_model.num_ctx = int(lm.get("num_ctx", cfg.local_model.num_ctx))
    cfg.local_model.num_predict = int(lm.get("num_predict", cfg.local_model.num_predict))
    cfg.local_model.temperature = float(lm.get("temperature", cfg.local_model.temperature))
    cfg.local_model.seed = int(lm.get("seed", cfg.local_model.seed))
    cfg.local_model.think = bool(lm.get("think", cfg.local_model.think))
    cfg.local_model.unload_after_batch = bool(lm.get("unload_after_batch", cfg.local_model.unload_after_batch))

    cm = frozen_spec.get("models", {}).get("cloud", {})
    cfg.cloud_model.enabled = False  # enabled explicitly per group
    cfg.cloud_model.provider = str(cm.get("provider", cfg.cloud_model.provider))
    cfg.cloud_model.base_url = str(cm.get("base_url", cfg.cloud_model.base_url))
    cfg.cloud_model.api_version = str(cm.get("api_version", cfg.cloud_model.api_version))
    cfg.cloud_model.model_id = str(cm.get("model_id", cfg.cloud_model.model_id))
    cfg.cloud_model.temperature = float(cm.get("temperature", cfg.cloud_model.temperature))
    cfg.cloud_model.seed = int(cm.get("seed", cfg.cloud_model.seed))
    cfg.cloud_model.enable_thinking = bool(cm.get("enable_thinking", cfg.cloud_model.enable_thinking))
    cfg.cloud_model.max_tokens = int(cm.get("max_tokens", cfg.cloud_model.max_tokens))
    cfg.cloud_model.timeout_seconds = float(cm.get("timeout_seconds", cfg.cloud_model.timeout_seconds))
    cfg.cloud_model.max_input_tokens_per_call = int(
        cm.get("max_input_tokens_per_call", cfg.cloud_model.max_input_tokens_per_call)
    )
    cfg.cloud_model.max_context_chunks_to_cloud = int(
        cm.get("max_context_chunks_to_cloud", cfg.cloud_model.max_context_chunks_to_cloud)
    )
    pricing = cm.get("pricing", {})
    cfg.cloud_model.pricing.price_date = str(pricing.get("price_date", cfg.cloud_model.pricing.price_date))
    cfg.cloud_model.pricing.currency = str(pricing.get("currency", cfg.cloud_model.pricing.currency))
    cfg.cloud_model.pricing.input_per_1m_cny = float(
        pricing.get("input_per_1m_cny", cfg.cloud_model.pricing.input_per_1m_cny)
    )
    cfg.cloud_model.pricing.output_per_1m_cny = float(
        pricing.get("output_per_1m_cny", cfg.cloud_model.pricing.output_per_1m_cny)
    )

    emb = frozen_spec.get("models", {}).get("embedding", {})
    cfg.embedding.backend = str(emb.get("backend", cfg.embedding.backend))  # type: ignore[assignment]
    cfg.embedding.model_name = str(emb.get("model_name", cfg.embedding.model_name))
    cfg.embedding.device = str(emb.get("device", cfg.embedding.device))
    cfg.embedding.normalize = bool(emb.get("normalize", cfg.embedding.normalize))
    cfg.embedding.max_tokens = int(emb.get("max_tokens", cfg.embedding.max_tokens))
    cfg.embedding.batch_size = int(emb.get("batch_size", cfg.embedding.batch_size))
    cfg.embedding.query_instruction = str(emb.get("query_instruction", cfg.embedding.query_instruction))

    ret = frozen_spec.get("retrieval", {})
    cfg.ingest.chunk_size_chars = int(ret.get("chunk_size_chars", cfg.ingest.chunk_size_chars))
    cfg.ingest.chunk_overlap_chars = int(ret.get("chunk_overlap_chars", cfg.ingest.chunk_overlap_chars))
    cfg.ingest.min_chunk_chars = int(ret.get("min_chunk_chars", cfg.ingest.min_chunk_chars))
    cfg.ingest.max_chunk_tokens = int(ret.get("max_chunk_tokens", cfg.ingest.max_chunk_tokens))
    cfg.retrieval.top_k = int(ret.get("top_k", cfg.retrieval.top_k))
    cfg.retrieval.min_score_threshold = float(ret.get("min_score_threshold", cfg.retrieval.min_score_threshold))

    ag = frozen_spec.get("agent", {})
    cfg.agent.max_steps = int(ag.get("max_steps", cfg.agent.max_steps))
    cfg.agent.max_retries_per_step = int(ag.get("max_retries_per_step", cfg.agent.max_retries_per_step))
    cfg.agent.max_model_calls = int(ag.get("max_model_calls", cfg.agent.max_model_calls))
    cfg.agent.max_search_rounds = int(ag.get("max_search_rounds", cfg.agent.max_search_rounds))
    cfg.agent.max_context_chunks = int(ag.get("max_context_chunks", cfg.agent.max_context_chunks))
    cfg.agent.max_chunk_chars_in_prompt = int(
        ag.get("max_chunk_chars_in_prompt", cfg.agent.max_chunk_chars_in_prompt)
    )
    cfg.agent.default_top_k = int(ag.get("default_top_k", cfg.agent.default_top_k))
    cfg.agent.generation_num_predict = int(
        ag.get("generation_num_predict", cfg.agent.generation_num_predict)
    )
    cfg.agent.export_by_default = bool(ag.get("export_by_default", cfg.agent.export_by_default))
    cfg.agent.enable_repair = bool(ag.get("enable_repair", cfg.agent.enable_repair))

    sc = frozen_spec.get("support_check", {})
    cfg.support_check.mode = "batch" if sc.get("mode") == "batch" else "single"
    cfg.support_check.max_claims_per_task = int(
        sc.get("max_claims_per_task", cfg.support_check.max_claims_per_task)
    )
    cfg.support_check.max_chunk_chars_per_claim = int(
        sc.get("max_chunk_chars_per_claim", cfg.support_check.max_chunk_chars_per_claim)
    )
    cfg.support_check.num_predict = int(sc.get("num_predict", cfg.support_check.num_predict))
    cfg.support_check.treat_uncertain_as_failure = bool(
        sc.get("treat_uncertain_as_failure", cfg.support_check.treat_uncertain_as_failure)
    )

    rv2 = frozen_spec.get("router_v2", {})
    cfg.router_v2.low_retrieval_score_threshold = float(
        rv2.get("low_retrieval_score_threshold", cfg.router_v2.low_retrieval_score_threshold)
    )
    cfg.router_v2.enable_support_trigger = bool(
        rv2.get("enable_support_trigger", cfg.router_v2.enable_support_trigger)
    )
    cfg.router_v2.enable_low_retrieval_trigger = bool(
        rv2.get("enable_low_retrieval_trigger", cfg.router_v2.enable_low_retrieval_trigger)
    )
    if "synthesis_task_types" in rv2:
        cfg.router_v2.synthesis_task_types = list(rv2["synthesis_task_types"])

    bd = frozen_spec.get("budgets", {})
    cfg.cloud_model.max_requests_per_task = int(
        bd.get("hybrid_max_cloud_calls_per_task", cfg.cloud_model.max_requests_per_task)
    )
    cfg.cloud_model.max_cloud_mode_requests_per_task = int(
        bd.get("cloud_max_calls_per_task", cfg.cloud_model.max_cloud_mode_requests_per_task)
    )
    cfg.cloud_model.max_budget_cny = float(bd.get("max_task_budget_cny", cfg.cloud_model.max_budget_cny))
    cfg.cloud_model.max_experiment_budget_cny = float(
        bd.get("max_experiment_budget_cny", cfg.cloud_model.max_experiment_budget_cny)
    )

    return cfg


def resolve_pr5_group_spec(group_id: str, frozen_spec: dict[str, Any]) -> dict[str, Any]:
    """Return execution settings for any PR5 main, ablation, or repeat run target."""
    if group_id not in ALL_PR5_GROUP_IDS:
        raise ValueError(f"Unknown PR5 group_id: {group_id}. Allowed: {ALL_PR5_GROUP_IDS}")

    is_repeat = group_id.startswith("repeat_")
    base_id = group_id.removeprefix("repeat_") if is_repeat else group_id
    matrix = frozen_spec.get("pr5_experiment_matrix", {})
    main_groups = matrix.get("main_groups", {})

    if base_id in main_groups:
        spec = dict(main_groups[base_id])
        spec["group_id"] = group_id
        spec["base_group_id"] = base_id
        spec["subset"] = "stratified_20" if is_repeat else "full_60"
        spec["run_pass"] = 2 if is_repeat else 1
        return spec

    if group_id == "ablation_b_no_repair":
        spec = dict(main_groups["group_b"])
        spec["group_id"] = group_id
        spec["base_group_id"] = "group_b"
        spec["description"] = "Ablation 1: Group B without bounded repair/retry (enable_repair=false)"
        spec["enable_repair"] = False
        spec["subset"] = "full_60"
        spec["run_pass"] = 1
        return spec

    if group_id == "ablation_cv2_cap0":
        spec = dict(main_groups["group_c_v2"])
        spec["group_id"] = group_id
        spec["base_group_id"] = "group_c_v2"
        spec["description"] = "Ablation 2: Group C-v2 with cloud cap=0 (pure-local budget-blocked + check_support)"
        spec["max_cloud_calls"] = 0
        spec["max_task_budget_cny"] = 0.0
        spec["subset"] = "stratified_20"
        spec["run_pass"] = 1
        return spec

    if group_id == "ablation_cv2_cap1":
        spec = dict(main_groups["group_c_v2"])
        spec["group_id"] = group_id
        spec["base_group_id"] = "group_c_v2"
        spec["description"] = "Ablation 2: Group C-v2 with cloud cap=1 (max 1 cloud call/task)"
        spec["max_cloud_calls"] = 1
        spec["max_task_budget_cny"] = float(main_groups["group_c_v2"].get("max_task_budget_cny", 0.50))
        spec["subset"] = "stratified_20"
        spec["run_pass"] = 1
        return spec

    raise ValueError(f"Unhandled PR5 group_id: {group_id}")


def _measure_cold_start_ms(local_adapter: ModelAdapter) -> float | None:
    """Measure cold model load latency separately from steady-state warm per-task timings."""
    try:
        local_adapter.unload()
    except Exception:
        pass
    t0 = time.monotonic()
    try:
        local_adapter.generate_result(
            'Return JSON {"ok": true}.',
            schema_model=_ColdStartPing,
            task_id="pr5_cold_start_probe",
            stage="cold_start_probe",
            num_predict=16,
        )
        return round((time.monotonic() - t0) * 1000.0, 2)
    except Exception:
        return None


def _summarize_group_a_records(
    records: list[dict[str, Any]],
    *,
    model_name: str,
    model_digest: str | None,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
    top_k: int,
    ingest_stats: dict[str, Any],
    cold_start_ms: float | None,
) -> dict[str, Any]:
    n = max(len(records), 1)
    answerable = [r for r in records if not r["expect_refusal"]]
    refusal = [r for r in records if r["expect_refusal"]]
    fault_tasks = [r for r in records if r.get("fault_injection") is not None]
    non_fault_tasks = [r for r in records if r.get("fault_injection") is None]

    valid_cites_total = sum(len(r["cited_chunk_ids"]) for r in records)
    invalid_cites_total = sum(len(r["invalid_citations"]) for r in records)
    dr_vals = [r["doc_recall_at_k"] for r in answerable if r.get("doc_recall_at_k") is not None]
    kr_vals = [r["keyword_recall_at_k"] for r in answerable if r.get("keyword_recall_at_k") is not None]
    cov_vals = [r["required_point_coverage"] for r in answerable if r.get("required_point_coverage") is not None]

    basic_passed = sum(1 for r in records if r["program_check_passed"])
    strict_passed = sum(1 for r in records if r["strict_check_passed"])
    non_fault_strict = sum(1 for r in non_fault_tasks if r["strict_check_passed"])
    fault_strict = sum(1 for r in fault_tasks if r["strict_check_passed"])

    by_cat: dict[str, dict[str, Any]] = {}
    for r in records:
        cat = r["category"]
        c = by_cat.setdefault(
            cat,
            {"total": 0, "program_passed": 0, "strict_passed": 0, "doc_recalls": []},
        )
        c["total"] += 1
        c["program_passed"] += int(bool(r["program_check_passed"]))
        c["strict_passed"] += int(bool(r["strict_check_passed"]))
        if r.get("doc_recall_at_k") is not None:
            c["doc_recalls"].append(r["doc_recall_at_k"])
    for c in by_cat.values():
        drs = c.pop("doc_recalls")
        c["doc_recall_at_k"] = round(sum(drs) / len(drs), 4) if drs else None

    prompt_tokens = sum(int(r.get("prompt_tokens_local") or 0) for r in records)
    completion_tokens = sum(int(r.get("completion_tokens_local") or 0) for r in records)

    return {
        "execution_mode": "rag",
        "model": model_name,
        "local_model": model_name,
        "model_digest": model_digest,
        "cloud_model": "",
        "router_version": "none",
        "chunk_size_chars": chunk_size_chars,
        "chunk_overlap_chars": chunk_overlap_chars,
        "top_k": top_k,
        "ingest_stats": ingest_stats,
        "cold_start_ms": cold_start_ms,
        "total_tasks": len(records),
        "answerable_tasks": len(answerable),
        "refusal_tasks": len(refusal),
        "fault_injection_tasks": len(fault_tasks),
        "doc_recall_at_k_mean": round(sum(dr_vals) / len(dr_vals), 4) if dr_vals else 0.0,
        "doc_recall_all_mean": round(sum(dr_vals) / len(dr_vals), 4) if dr_vals else 0.0,
        "keyword_recall_at_k_mean": round(sum(kr_vals) / len(kr_vals), 4) if kr_vals else 0.0,
        "keyword_recall_all_mean": round(sum(kr_vals) / len(kr_vals), 4) if kr_vals else 0.0,
        "citation_valid_total": valid_cites_total,
        "citation_invalid_total": invalid_cites_total,
        "citation_validity_rate": round(valid_cites_total / max(valid_cites_total + invalid_cites_total, 1), 4),
        "refusal_accuracy": round(
            sum(1 for r in refusal if r["program_check_passed"]) / max(len(refusal), 1), 4
        ),
        "fault_recovery_strict_passed": fault_strict,
        "non_fault_strict_passed": non_fault_strict,
        "non_fault_strict_rate": round(non_fault_strict / max(len(non_fault_tasks), 1), 4),
        "required_point_coverage_mean": round(sum(cov_vals) / len(cov_vals), 4) if cov_vals else 0.0,
        "program_check_passed_count": basic_passed,
        "program_check_passed_rate": round(basic_passed / n, 4),
        "strict_check_passed_count": strict_passed,
        "strict_check_passed_rate": round(strict_passed / n, 4),
        "tool_calls_total": 0,
        "tool_calls_valid_total": 0,
        "tool_call_accuracy": None,
        "retry_count_total": 0,
        "repair_count_total": 0,
        "model_calls_total": sum(int(r.get("model_calls") or 0) for r in records),
        "local_model_calls_total": sum(int(r.get("local_model_calls") or 0) for r in records),
        "support_check_calls_total": 0,
        "support_check_latency_total_ms": 0.0,
        "support_check_latency_mean_ms": 0.0,
        "cloud_calls_total": 0,
        "cloud_calls_mean": 0.0,
        "local_independent_completed_count": strict_passed,
        "local_independent_completion_rate": round(strict_passed / n, 4),
        "cloud_escalated_task_count": 0,
        "cloud_escalation_rate": 0.0,
        "escalation_trigger_counts": {},
        "budget_denied_events_total": 0,
        "prompt_tokens_total": prompt_tokens,
        "completion_tokens_total": completion_tokens,
        "prompt_tokens_local_total": prompt_tokens,
        "completion_tokens_local_total": completion_tokens,
        "prompt_tokens_cloud_total": 0,
        "completion_tokens_cloud_total": 0,
        "exported_count": 0,
        "truncated_count": sum(1 for r in records if r["truncated"]),
        "cost_cny_total": 0.0,
        "cost_per_task_cny": 0.0,
        "cost_per_strict_passed_cny": 0.0,
        "latency": summarize_latencies([float(r["latency_ms"]) for r in records]),
        "by_category": by_cat,
    }


def _enrich_agent_summary(
    summary: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    cold_start_ms: float | None,
) -> dict[str, Any]:
    fault_tasks = [r for r in records if r.get("fault_injection") is not None]
    non_fault_tasks = [r for r in records if r.get("fault_injection") is None]
    budget_denied_total = 0
    budget_denied_reasons: dict[str, int] = {}
    for r in records:
        for esc in r.get("escalations") or []:
            if not esc.get("escalated") and esc.get("denied_reason"):
                budget_denied_total += 1
                dr = str(esc["denied_reason"])
                budget_denied_reasons[dr] = budget_denied_reasons.get(dr, 0) + 1

    summary["cold_start_ms"] = cold_start_ms
    summary["fault_injection_tasks"] = len(fault_tasks)
    summary["fault_recovery_strict_passed"] = sum(1 for r in fault_tasks if r["strict_check_passed"])
    summary["non_fault_strict_passed"] = sum(1 for r in non_fault_tasks if r["strict_check_passed"])
    summary["non_fault_strict_rate"] = round(
        summary["non_fault_strict_passed"] / max(len(non_fault_tasks), 1), 4
    )
    summary["budget_denied_events_total"] = budget_denied_total
    summary["budget_denied_reasons"] = budget_denied_reasons
    summary["prompt_tokens_local_total"] = sum(int(r.get("prompt_tokens_local") or 0) for r in records)
    summary["completion_tokens_local_total"] = sum(int(r.get("completion_tokens_local") or 0) for r in records)
    summary["prompt_tokens_cloud_total"] = sum(int(r.get("prompt_tokens_cloud") or 0) for r in records)
    summary["completion_tokens_cloud_total"] = sum(int(r.get("completion_tokens_cloud") or 0) for r in records)
    return summary


def run_pr5_group(
    eval_pr5_config_path: Path,
    *,
    project_root: Path,
    group_id: str,
    resume: bool = True,
    max_tasks_override: int | None = None,
    output_path_override: Path | None = None,
    embedder_override: BaseEmbedder | None = None,
    local_adapter_override: ModelAdapter | None = None,
    cloud_adapter_override: ModelAdapter | None = None,
    skip_frozen_verify: bool = False,
    measure_cold_start: bool = True,
) -> dict[str, Any]:
    """Execute one PR5 frozen experiment group with atomic per-task checkpointing and resume."""
    root = project_root.resolve()
    eval_pr5_cfg = yaml.safe_load(eval_pr5_config_path.read_text(encoding="utf-8"))
    frozen_yaml_path = (root / eval_pr5_cfg.get("frozen_config_path", "configs/frozen_pr5.yaml")).resolve()
    frozen_spec = yaml.safe_load(frozen_yaml_path.read_text(encoding="utf-8"))

    if skip_frozen_verify:
        live_manifest = {
            "freeze_version": frozen_spec.get("freeze_version", "v0.4-pr5-frozen"),
            "frozen_config_sha256": "skipped_in_unit_test",
            "prompt_templates_sha256": "skipped_in_unit_test",
        }
    else:
        live_manifest = verify_frozen_or_raise(root)

    spec = resolve_pr5_group_spec(group_id, frozen_spec)
    base_cfg = build_frozen_app_config(root, frozen_spec)

    datasets = frozen_spec.get("datasets", {})
    corpus_dir = (root / datasets.get("corpus_dir", "data/corpus")).resolve()
    test_bench_path = (root / datasets.get("test_benchmark_path", "benchmarks/test_tasks_60.json")).resolve()
    bench_bytes = test_bench_path.read_bytes()
    bench_sha256 = hashlib.sha256(bench_bytes).hexdigest()
    expected_test_sha = datasets.get("test_benchmark_sha256")
    if expected_test_sha and bench_sha256 != expected_test_sha:
        raise RuntimeError(f"Frozen test benchmark SHA-256 mismatch: {bench_sha256} != {expected_test_sha}")

    benchmark = json.loads(bench_bytes.decode("utf-8"))
    all_tasks = benchmark["tasks"]
    tasks_by_id = {t["id"]: t for t in all_tasks}

    if spec["subset"] == "stratified_20":
        subset_ids = list(eval_pr5_cfg.get("stratified_20_ids") or [])
        selected_tasks = [tasks_by_id[tid] for tid in subset_ids]
    else:
        selected_tasks = list(all_tasks)

    if max_tasks_override is not None:
        selected_tasks = selected_tasks[:max_tasks_override]

    out_path = output_path_override or (root / eval_pr5_cfg["outputs"][group_id]).resolve()

    # Load checkpoint if resuming
    existing_by_id: dict[str, dict[str, Any]] = {}
    cold_start_ms: float | None = None
    resumed_count = 0
    if resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        prev_hash = prev.get("frozen_config_sha256")
        prev_bench = prev.get("benchmark_sha256")
        if prev_bench == bench_sha256 and (skip_frozen_verify or prev_hash == live_manifest["frozen_config_sha256"]):
            for r in prev.get("results", []):
                existing_by_id[r["id"]] = r
            cold_start_ms = prev.get("cold_start_ms")
            resumed_count = sum(1 for t in selected_tasks if t["id"] in existing_by_id)
            if resumed_count > 0:
                print(
                    f"[PR5:{group_id}] Resuming from checkpoint: {resumed_count}/{len(selected_tasks)} tasks already completed.",
                    flush=True,
                )

    git_commit = _get_git_commit(root)
    engine = str(spec["engine"])
    top_k = base_cfg.retrieval.top_k
    chunk_size = base_cfg.ingest.chunk_size_chars
    overlap = base_cfg.ingest.chunk_overlap_chars

    embedder = embedder_override or create_embedder(base_cfg.embedding)
    uses_local = engine == "rag" or spec.get("execution_mode") in {"local", "hybrid"}
    uses_cloud = engine == "agent" and spec.get("execution_mode") in {"hybrid", "cloud"}

    local_adapter: ModelAdapter | None = None
    if uses_local:
        local_adapter = local_adapter_override or OllamaAdapter(base_cfg.local_model)

    cloud_adapter: ModelAdapter | None = None
    if uses_cloud:
        cloud_adapter = cloud_adapter_override or CloudOpenAIAdapter(base_cfg.cloud_model)

    exp_ledger = ExperimentBudgetLedger(
        max_cost_cny=base_cfg.cloud_model.max_experiment_budget_cny,
        pricing=base_cfg.cloud_model.pricing,
    )
    # Pre-charge already spent cloud cost on resume so experiment budget cap remains strict
    already_spent = round(
        sum(float(existing_by_id[t["id"]].get("cost_cny") or 0.0) for t in selected_tasks if t["id"] in existing_by_id),
        6,
    )
    if already_spent > 0.0:
        rid = exp_ledger.reserve(already_spent, cost_unknown=False)
        exp_ledger.settle(
            rid,
            already_spent,
            BudgetLedgerEntry(
                reservation_id=rid,
                task_id="checkpoint_resume_carryover",
                stage="resume_carryover",
                status="settled",
                estimated_input_tokens=0,
                max_output_tokens=0,
                reserved_cost_cny=already_spent,
                settled_cost_cny=already_spent,
                price_date=base_cfg.cloud_model.pricing.price_date,
            ),
        )

    ordered_records: list[dict[str, Any]] = []
    ingest_stats: dict[str, Any] = {}
    local_digest: str | None = None

    def _build_payload(records_so_far: list[dict[str, Any]], complete: bool) -> dict[str, Any]:
        if engine == "rag":
            summary = _summarize_group_a_records(
                records_so_far,
                model_name=base_cfg.local_model.model_name,
                model_digest=local_digest,
                chunk_size_chars=chunk_size,
                chunk_overlap_chars=overlap,
                top_k=top_k,
                ingest_stats=ingest_stats,
                cold_start_ms=cold_start_ms,
            )
        else:
            exec_mode = str(spec["execution_mode"])
            summary = _summarize_agent_group(
                records_so_far,
                execution_mode=exec_mode,
                local_model_name=base_cfg.local_model.model_name,
                local_model_digest=local_digest,
                cloud_model_id=base_cfg.cloud_model.model_id if exec_mode != "local" else "",
                router_version=str(spec.get("router_version", "v1")),
                price_date=base_cfg.cloud_model.pricing.price_date,
                chunk_size_chars=chunk_size,
                chunk_overlap_chars=overlap,
                top_k=top_k,
                ingest_stats=ingest_stats,
                experiment_budget=exp_ledger.summary() if exec_mode != "local" else None,
            )
            summary = _enrich_agent_summary(summary, records_so_far, cold_start_ms=cold_start_ms)

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit,
            "freeze_version": live_manifest["freeze_version"],
            "frozen_config_sha256": live_manifest["frozen_config_sha256"],
            "prompt_templates_sha256": live_manifest["prompt_templates_sha256"],
            "group_id": group_id,
            "base_group_id": spec["base_group_id"],
            "description": spec.get("description", ""),
            "subset": spec["subset"],
            "run_pass": spec["run_pass"],
            "benchmark_path": str(test_bench_path),
            "benchmark_sha256": bench_sha256,
            "embedding_model": base_cfg.embedding.model_name,
            "group_spec": spec,
            "cold_start_ms": cold_start_ms,
            "resumed_from_checkpoint_tasks": resumed_count,
            "expected_tasks": len(selected_tasks),
            "completed_tasks": len(records_so_far),
            "complete": complete,
            "summary": summary,
            "results": records_so_far,
        }

    # Fast-path if already 100% completed in checkpoint
    if resumed_count == len(selected_tasks) and len(selected_tasks) > 0:
        ordered_records = [existing_by_id[t["id"]] for t in selected_tasks]
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[PR5:{group_id}] Already 100% completed ({resumed_count}/{len(selected_tasks)}), reusing saved log.", flush=True)
        return prev

    try:
        with tempfile.TemporaryDirectory(prefix=f"lsa_pr5_{group_id}_") as tmp_str:
            tmp_root = Path(tmp_str)
            print(
                f"\n=== [PR5:{group_id}] Indexing corpus ({chunk_size}/{overlap}) for {len(selected_tasks)} tasks ===",
                flush=True,
            )
            store, _index, retriever, ingest_stats = _build_temp_index(
                base_cfg,
                corpus_dir,
                embedder,
                chunk_size_chars=chunk_size,
                chunk_overlap_chars=overlap,
                work_dir=tmp_root / "idx",
            )

            if local_adapter is not None:
                local_digest = local_adapter.get_model_digest()
                if (
                    not skip_frozen_verify
                    and base_cfg.local_model.expected_digest
                    and local_digest
                    and local_digest != base_cfg.local_model.expected_digest
                ):
                    raise RuntimeError(
                        f"Local model digest mismatch: live={local_digest} != frozen={base_cfg.local_model.expected_digest}"
                    )

            if engine == "rag":
                assert local_adapter is not None
                # Pre-retrieve remaining tasks and time retrieval accurately so BGE can unload before Ollama runs
                pre_hits: dict[str, tuple[list[Any], float]] = {}
                for task in selected_tasks:
                    if task["id"] in existing_by_id:
                        continue
                    rt0 = time.monotonic()
                    hits = retriever.search(
                        task["query"],
                        doc_ids=task.get("doc_scope") or None,
                        top_k=top_k,
                        log_event=False,
                    )
                    pre_hits[task["id"]] = (hits, (time.monotonic() - rt0) * 1000.0)
                embedder.unload()

                if measure_cold_start and cold_start_ms is None:
                    cold_start_ms = _measure_cold_start_ms(local_adapter)
                    print(f"[PR5:{group_id}] Cold start latency: {cold_start_ms} ms", flush=True)

                for idx, task in enumerate(selected_tasks, start=1):
                    tid = task["id"]
                    if tid in existing_by_id:
                        rec = existing_by_id[tid]
                        rec["index"] = idx
                        ordered_records.append(rec)
                        continue

                    hits, retrieval_ms = pre_hits[tid]
                    fi = task.get("fault_injection")
                    fault_triggered_msg: str | None = None
                    if isinstance(fi, dict) and fi.get("tool") in {"search_documents", "read_chunks"}:
                        injector = FaultInjector.from_spec(fi)
                        should_fail, _retryable, msg = injector.check_and_consume(str(fi["tool"]))
                        if should_fail:
                            fault_triggered_msg = msg

                    if fault_triggered_msg is not None:
                        strict_ok, strict_issues = evaluate_strict_constraints(
                            task,
                            answer=f"检索阶段发生瞬时工具故障（普通 RAG 无重试恢复机制）：{fault_triggered_msg}",
                            cited_chunk_ids=[],
                            invalid_citations=[],
                            insufficient_evidence=False,
                            truncated=False,
                            status="failed",
                            structured_output=None,
                        )
                        rec = {
                            "index": idx,
                            "id": tid,
                            "category": task["category"],
                            "query": task["query"],
                            "expect_refusal": bool(task.get("expect_refusal", False)),
                            "fault_injection": fi,
                            "execution_mode": "rag",
                            "router_version": "none",
                            "completion_source": "none",
                            "task_type": task["category"],
                            "status": "failed",
                            "doc_recall_at_k": 0.0 if not task.get("expect_refusal") else None,
                            "doc_recall_all": 0.0 if not task.get("expect_refusal") else None,
                            "keyword_recall_at_k": 0.0 if not task.get("expect_refusal") else None,
                            "keyword_recall_all": 0.0 if not task.get("expect_refusal") else None,
                            "top1_score": 0.0,
                            "retrieved_doc_ids": [],
                            "retrieved_chunk_ids": [],
                            "answer": f"检索阶段发生瞬时工具故障（普通 RAG 无重试恢复机制）：{fault_triggered_msg}",
                            "structured_output": None,
                            "cited_chunk_ids": [],
                            "invalid_citations": [],
                            "citation_validity_rate": 1.0,
                            "insufficient_evidence": False,
                            "missing_info": "",
                            "truncated": False,
                            "required_point_coverage": 0.0,
                            "program_check_passed": False,
                            "strict_check_passed": strict_ok,
                            "strict_check_issues": strict_issues,
                            "model_calls": 0,
                            "local_model_calls": 0,
                            "cloud_calls": 0,
                            "tool_calls": 0,
                            "tool_calls_valid": 0,
                            "retry_count": 0,
                            "repair_count": 0,
                            "exported": False,
                            "cost_cny": 0.0,
                            "retrieval_ms": round(retrieval_ms, 2),
                            "latency_ms": round(retrieval_ms, 2),
                            "prompt_tokens_total": 0,
                            "completion_tokens_total": 0,
                            "prompt_tokens_local": 0,
                            "completion_tokens_local": 0,
                            "prompt_tokens_cloud": 0,
                            "completion_tokens_cloud": 0,
                            "failure_reason": fault_triggered_msg,
                        }
                    else:
                        class _SingleTaskRetriever:
                            def __init__(self, task_hits: list[Any]) -> None:
                                self._hits = task_hits

                            def search(self, query, *, doc_ids=None, top_k=None, task_id="", log_event=True):
                                return self._hits

                        rag = PlainRAGPipeline(base_cfg, store, _SingleTaskRetriever(hits), local_adapter)  # type: ignore[arg-type]
                        resp = rag.answer(
                            task["query"],
                            doc_ids=task.get("doc_scope") or None,
                            top_k=top_k,
                            persist_task=False,
                        )
                        total_lat_ms = round(retrieval_ms + resp.latency_ms, 2)
                        ret_doc_ids = [rc.chunk.doc_id for rc in resp.retrieved_chunks]
                        ret_texts = [rc.chunk.text for rc in resp.retrieved_chunks]
                        chunk_doc_map = {rc.chunk.chunk_id: rc.chunk.doc_id for rc in resp.retrieved_chunks}
                        dr5 = doc_recall_at_k(ret_doc_ids, task.get("reference_doc_ids", []), top_k)
                        kr5 = keyword_recall_at_k(ret_texts, task.get("required_evidence_keywords", []), top_k)
                        cvr = citation_validity_rate(resp.cited_chunk_ids, resp.invalid_citations)

                        req_points = task.get("required_answer_keywords", [])
                        norm_ans = (
                            resp.answer.lower()
                            .replace("第一天", "第1天")
                            .replace("第二天", "第2天")
                            .replace("第三天", "第3天")
                        )
                        point_hits = sum(1 for kw in req_points if kw.lower() in norm_ans)
                        point_coverage = (point_hits / len(req_points)) if req_points else None

                        status = "insufficient_evidence" if resp.insufficient_evidence else "completed"
                        if resp.run_events and any(ev.stage == "rag_generate_error" for ev in resp.run_events):
                            status = "failed"

                        if task.get("expect_refusal"):
                            basic_ok = bool(resp.insufficient_evidence or "资料不足" in resp.answer)
                        else:
                            basic_ok = bool(
                                status == "completed"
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
                            status=status,
                            structured_output=None,
                            chunk_doc_map=chunk_doc_map,
                        )

                        ptok = int(resp.run_events[0].prompt_tokens or 0) if resp.run_events else 0
                        ctok = int(resp.run_events[0].completion_tokens or 0) if resp.run_events else 0
                        mcalls = 1 if resp.run_events else 0
                        rec = {
                            "index": idx,
                            "id": tid,
                            "category": task["category"],
                            "query": task["query"],
                            "expect_refusal": bool(task.get("expect_refusal", False)),
                            "fault_injection": fi,
                            "execution_mode": "rag",
                            "router_version": "none",
                            "completion_source": "local_only" if status != "failed" else "none",
                            "task_type": task["category"],
                            "status": status,
                            "doc_recall_at_k": dr5,
                            "doc_recall_all": dr5,
                            "keyword_recall_at_k": kr5,
                            "keyword_recall_all": kr5,
                            "top1_score": round(resp.retrieved_chunks[0].score, 4) if resp.retrieved_chunks else 0.0,
                            "retrieved_doc_ids": sorted(set(ret_doc_ids)),
                            "retrieved_chunk_ids": [rc.chunk.chunk_id for rc in resp.retrieved_chunks],
                            "answer": resp.answer,
                            "structured_output": None,
                            "cited_chunk_ids": resp.cited_chunk_ids,
                            "invalid_citations": resp.invalid_citations,
                            "citation_validity_rate": cvr,
                            "insufficient_evidence": resp.insufficient_evidence,
                            "missing_info": resp.missing_info,
                            "truncated": resp.truncated,
                            "required_point_coverage": round(point_coverage, 4) if point_coverage is not None else None,
                            "program_check_passed": basic_ok,
                            "strict_check_passed": strict_ok,
                            "strict_check_issues": strict_issues,
                            "model_calls": mcalls,
                            "local_model_calls": mcalls,
                            "cloud_calls": 0,
                            "tool_calls": 0,
                            "tool_calls_valid": 0,
                            "retry_count": 0,
                            "repair_count": 0,
                            "exported": False,
                            "cost_cny": 0.0,
                            "retrieval_ms": round(retrieval_ms, 2),
                            "latency_ms": total_lat_ms,
                            "prompt_tokens_total": ptok,
                            "completion_tokens_total": ctok,
                            "prompt_tokens_local": ptok,
                            "completion_tokens_local": ctok,
                            "prompt_tokens_cloud": 0,
                            "completion_tokens_cloud": 0,
                            "failure_reason": resp.missing_info if status == "failed" else None,
                        }

                    ordered_records.append(rec)
                    _atomic_write_json(out_path, _build_payload(ordered_records, complete=False))
                    print(
                        f"[{group_id} {idx:02d}/{len(selected_tasks)}] {tid} | status={rec['status']} "
                        f"strict={rec['strict_check_passed']} lat={rec['latency_ms']:.0f}ms",
                        flush=True,
                    )

            else:
                # Agent group: group_b / group_c_v1 / group_c_v2 / group_d / ablations / repeats
                exec_mode = str(spec["execution_mode"])
                run_cfg = base_cfg.model_copy(deep=True)
                run_cfg.agent.enable_repair = bool(spec.get("enable_repair", True))
                run_cfg.support_check.enabled = bool(spec.get("support_check_enabled", False))
                run_cfg.cloud_model.router_version = str(spec.get("router_version", "v1"))  # type: ignore[assignment]
                run_cfg.cloud_model.enabled = exec_mode in {"hybrid", "cloud"}
                max_cc = int(spec.get("max_cloud_calls", 0))
                max_task_cny = float(spec.get("max_task_budget_cny", 0.0))

                if exec_mode == "hybrid":
                    run_cfg.cloud_model.max_requests_per_task = max_cc
                    run_cfg.cloud_model.max_budget_cny = max_task_cny
                elif exec_mode == "cloud":
                    run_cfg.cloud_model.max_cloud_mode_requests_per_task = max_cc
                    run_cfg.cloud_model.max_budget_cny = max_task_cny

                if local_adapter is not None and measure_cold_start and cold_start_ms is None:
                    cold_start_ms = _measure_cold_start_ms(local_adapter)
                    print(f"[PR5:{group_id}] Cold start latency: {cold_start_ms} ms", flush=True)

                export_dir = tmp_root / f"exports_{group_id}"
                # For cloud-only mode, LocalStudyAgent still expects a model arg; pass local_adapter or cloud_adapter
                primary_local = local_adapter if local_adapter is not None else cloud_adapter
                assert primary_local is not None
                agent = LocalStudyAgent(
                    run_cfg,
                    store,
                    retriever,
                    primary_local,
                    cloud_model=cloud_adapter,
                    tool_executor=ToolExecutor(retriever=retriever, export_dir=export_dir),
                    experiment_ledger=exp_ledger if exec_mode != "local" else None,
                )

                for idx, task in enumerate(selected_tasks, start=1):
                    tid = task["id"]
                    if tid in existing_by_id:
                        rec = existing_by_id[tid]
                        rec["index"] = idx
                        ordered_records.append(rec)
                        continue

                    task_budget = TaskBudget(
                        max_steps=run_cfg.agent.max_steps,
                        max_retries_per_step=run_cfg.agent.max_retries_per_step,
                        max_model_calls=run_cfg.agent.max_model_calls,
                        max_cloud_calls=max_cc,
                        max_cost_cny=max_task_cny,
                    )
                    resp = agent.run(
                        task["query"],
                        doc_ids=task.get("doc_scope") or None,
                        output_requirements=task.get("output_constraints") or None,
                        execution_mode=exec_mode,  # type: ignore[arg-type]
                        budget=task_budget,
                        export=True,
                        fault_injection=task.get("fault_injection"),
                        persist_task=False,
                    )
                    rec = _record_from_agent_response(idx, task, resp, top_k=top_k)
                    rec["fault_injection"] = task.get("fault_injection")
                    ordered_records.append(rec)
                    _atomic_write_json(out_path, _build_payload(ordered_records, complete=False))
                    print(
                        f"[{group_id} {idx:02d}/{len(selected_tasks)}] {tid} | status={rec['status']} "
                        f"src={rec['completion_source']} strict={rec['strict_check_passed']} "
                        f"retry={rec['retry_count']} repair={rec['repair_count']} "
                        f"local={rec['local_model_calls']} sup={rec['support_check_calls']} "
                        f"cloud={rec['cloud_calls']} cost=¥{rec['cost_cny']:.6f} lat={rec['latency_ms']:.0f}ms",
                        flush=True,
                    )
    finally:
        embedder.unload()
        if local_adapter is not None:
            local_adapter.unload()

    final_payload = _build_payload(ordered_records, complete=(len(ordered_records) == len(selected_tasks)))
    _atomic_write_json(out_path, final_payload)
    return final_payload


def run_pr5_posthoc_support_audit(
    eval_pr5_config_path: Path,
    *,
    project_root: Path,
    group_ids: tuple[str, ...] = MAIN_GROUP_IDS,
    resume: bool = True,
    local_adapter_override: ModelAdapter | None = None,
    skip_frozen_verify: bool = False,
) -> dict[str, Any]:
    """Run uniform post-hoc check_support (single mode, max_claims=3) on saved PR5 group logs."""
    root = project_root.resolve()
    eval_pr5_cfg = yaml.safe_load(eval_pr5_config_path.read_text(encoding="utf-8"))
    frozen_yaml_path = (root / eval_pr5_cfg.get("frozen_config_path", "configs/frozen_pr5.yaml")).resolve()
    frozen_spec = yaml.safe_load(frozen_yaml_path.read_text(encoding="utf-8"))
    if not skip_frozen_verify:
        verify_frozen_or_raise(root)

    cfg = build_frozen_app_config(root, frozen_spec)
    corpus_dir = (root / frozen_spec["datasets"]["corpus_dir"]).resolve()

    from local_study_agent.evaluation.blind_grading import load_corpus_chunk_lookup
    from local_study_agent.schemas import Chunk

    chunk_lookup = load_corpus_chunk_lookup(cfg, corpus_dir)
    local_adapter = local_adapter_override or OllamaAdapter(cfg.local_model)
    sc_cfg = cfg.support_check.model_copy(deep=True)
    sc_cfg.mode = "single"
    checker = SupportChecker(local_adapter, sc_cfg)
    max_claims = sc_cfg.max_claims_per_task

    audit_summaries: dict[str, Any] = {}
    try:
        for gname in group_ids:
            gpath = (root / eval_pr5_cfg["outputs"][gname]).resolve()
            if not gpath.exists():
                continue
            payload = json.loads(gpath.read_text(encoding="utf-8"))
            records = payload.get("results", [])

            t0 = time.monotonic()
            for idx, rec in enumerate(records, start=1):
                if resume and "posthoc_support" in rec:
                    continue
                if (
                    rec.get("expect_refusal")
                    or rec.get("insufficient_evidence")
                    or rec.get("status") == "failed"
                    or not rec.get("cited_chunk_ids")
                ):
                    rec["posthoc_support"] = None
                    continue

                task_type = rec.get("task_type") or rec.get("category") or "general_study"
                if task_type == "refusal_or_recovery":
                    task_type = "factual_qa"
                claims = extract_key_claims(
                    task_type=task_type,
                    answer=str(rec.get("answer") or ""),
                    structured_output=rec.get("structured_output"),
                    valid_citations=list(rec.get("cited_chunk_ids") or []),
                    max_claims=max_claims,
                )
                if not claims:
                    rec["posthoc_support"] = None
                    continue

                specs = []
                for c in claims:
                    ch_objs = []
                    for cid in c["chunk_ids"]:
                        cinfo = chunk_lookup.get(cid)
                        if cinfo:
                            ch_objs.append(
                                Chunk(
                                    chunk_id=cinfo["chunk_id"],
                                    doc_id=cinfo["doc_id"],
                                    doc_title=cinfo["doc_title"],
                                    chunk_index=0,
                                    location=cinfo["location"],
                                    text=cinfo["text"],
                                    char_count=len(cinfo["text"]),
                                    text_hash="pr5_posthoc",
                                )
                            )
                    specs.append((c["claim"], list(c["chunk_ids"]), ch_objs))

                rep, _evs = checker.check_claims(specs, task_id=f"pr5_posthoc_{gname}_{rec['id']}", stage="posthoc_support")
                rec["posthoc_support"] = rep.model_dump()
                _atomic_write_json(gpath, payload)
                if idx % 10 == 0 or idx == len(records):
                    print(f"[Posthoc:{gname}] {idx:02d}/{len(records)} audited", flush=True)

            # Recompute group posthoc summary
            ph_tasks = ph_claims = ph_sup = ph_unsup = ph_unc = ph_tasks_unsup = 0
            for rec in records:
                ph = rec.get("posthoc_support")
                if isinstance(ph, dict) and ph.get("checked_claims", 0) > 0:
                    ph_tasks += 1
                    ph_claims += int(ph["checked_claims"])
                    ph_sup += int(ph["supported_count"])
                    ph_unsup += int(ph["unsupported_count"])
                    ph_unc += int(ph["uncertain_count"])
                    if int(ph["unsupported_count"]) > 0:
                        ph_tasks_unsup += 1
            ph_sum = {
                "tasks_audited": ph_tasks,
                "claims_checked": ph_claims,
                "supported_claims": ph_sup,
                "unsupported_claims": ph_unsup,
                "uncertain_claims": ph_unc,
                "tasks_with_unsupported_claim": ph_tasks_unsup,
                "checker_supported_claim_rate": round(ph_sup / max(ph_claims, 1), 4) if ph_claims else None,
                "checker_unsupported_claim_rate": round(ph_unsup / max(ph_claims, 1), 4) if ph_claims else None,
                "checker_clean_task_rate": (
                    round((ph_tasks - ph_tasks_unsup) / max(ph_tasks, 1), 4) if ph_tasks else None
                ),
                "audit_latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
            }
            payload.setdefault("summary", {})["posthoc_support_audit"] = ph_sum
            _atomic_write_json(gpath, payload)
            audit_summaries[gname] = ph_sum
    finally:
        local_adapter.unload()

    return audit_summaries


def _recompute_slice_metrics(
    records: list[dict[str, Any]],
    *,
    label: str,
    cold_start_ms: float | None = None,
    human_records_by_tid: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministically recompute every group metric from raw per-task JSON records."""
    n = max(len(records), 1)
    answerable = [r for r in records if not r.get("expect_refusal")]
    refusals = [r for r in records if r.get("expect_refusal")]
    faults = [r for r in records if r.get("fault_injection") is not None]
    non_faults = [r for r in records if r.get("fault_injection") is None]

    basic_n = sum(1 for r in records if r.get("program_check_passed"))
    strict_n = sum(1 for r in records if r.get("strict_check_passed"))
    non_fault_strict_n = sum(1 for r in non_faults if r.get("strict_check_passed"))
    fault_strict_n = sum(1 for r in faults if r.get("strict_check_passed"))
    refusal_prog_n = sum(1 for r in refusals if r.get("program_check_passed"))

    valid_c = sum(len(r.get("cited_chunk_ids") or []) for r in records)
    invalid_c = sum(len(r.get("invalid_citations") or []) for r in records)
    dr_k = [r["doc_recall_at_k"] for r in answerable if r.get("doc_recall_at_k") is not None]
    dr_all = [r["doc_recall_all"] for r in answerable if r.get("doc_recall_all") is not None]
    kr_all = [r["keyword_recall_all"] for r in answerable if r.get("keyword_recall_all") is not None]

    tool_tot = sum(int(r.get("tool_calls") or 0) for r in records)
    tool_ok = sum(int(r.get("tool_calls_valid") or 0) for r in records)
    retries_tot = sum(int(r.get("retry_count") or 0) for r in records)
    repairs_tot = sum(int(r.get("repair_count") or 0) for r in records)

    local_calls = sum(int(r.get("local_model_calls") or 0) for r in records)
    sup_calls = sum(int(r.get("support_check_calls") or 0) for r in records)
    sup_lat_ms = round(sum(float(r.get("support_check_latency_ms") or 0.0) for r in records), 2)
    cloud_calls = sum(int(r.get("cloud_calls") or 0) for r in records)
    esc_tasks = sum(1 for r in records if int(r.get("cloud_calls") or 0) > 0)
    local_indep_strict = sum(1 for r in records if int(r.get("cloud_calls") or 0) == 0 and r.get("strict_check_passed"))

    trig_counts: dict[str, int] = {}
    denied_counts: dict[str, int] = {}
    for r in records:
        for e in r.get("escalations") or []:
            if e.get("escalated"):
                code = str(e.get("trigger_code") or "unknown")
                trig_counts[code] = trig_counts.get(code, 0) + 1
            elif e.get("denied_reason"):
                dr = str(e["denied_reason"])
                denied_counts[dr] = denied_counts.get(dr, 0) + 1

    cost_total = round(sum(float(r.get("cost_cny") or 0.0) for r in records), 6)
    pt_local = sum(int(r.get("prompt_tokens_local") or 0) for r in records)
    ct_local = sum(int(r.get("completion_tokens_local") or 0) for r in records)
    pt_cloud = sum(int(r.get("prompt_tokens_cloud") or 0) for r in records)
    ct_cloud = sum(int(r.get("completion_tokens_cloud") or 0) for r in records)

    # Online check_support pass rate among answerable tasks (for Ablation 2 cap=0/1/2 comparison)
    ans_with_online_sup = [r for r in answerable if r.get("support_check_passed") is not None]
    online_sup_passed = sum(1 for r in ans_with_online_sup if r.get("support_check_passed") is True)
    online_sup_pass_rate = (
        round(online_sup_passed / len(ans_with_online_sup), 4) if ans_with_online_sup else None
    )

    # Post-hoc support audit recomputation
    ph_tasks = ph_claims = ph_sup = ph_unsup = ph_unc = ph_tasks_unsup = 0
    for r in records:
        ph = r.get("posthoc_support")
        if isinstance(ph, dict) and ph.get("checked_claims", 0) > 0:
            ph_tasks += 1
            ph_claims += int(ph["checked_claims"])
            ph_sup += int(ph["supported_count"])
            ph_unsup += int(ph["unsupported_count"])
            ph_unc += int(ph["uncertain_count"])
            if int(ph["unsupported_count"]) > 0:
                ph_tasks_unsup += 1

    out: dict[str, Any] = {
        "label": label,
        "total_tasks": len(records),
        "cold_start_ms": cold_start_ms,
        "doc_recall_at_k_mean": round(sum(dr_k) / len(dr_k), 4) if dr_k else 0.0,
        "doc_recall_all_mean": round(sum(dr_all) / len(dr_all), 4) if dr_all else 0.0,
        "keyword_recall_all_mean": round(sum(kr_all) / len(kr_all), 4) if kr_all else 0.0,
        "citation_valid_total": valid_c,
        "citation_invalid_total": invalid_c,
        "citation_validity_rate": round(valid_c / max(valid_c + invalid_c, 1), 4),
        "refusal_program_passed": refusal_prog_n,
        "refusal_total": len(refusals),
        "fault_recovery_strict_passed": fault_strict_n,
        "fault_recovery_total": len(faults),
        "non_fault_strict_passed": non_fault_strict_n,
        "non_fault_total": len(non_faults),
        "basic_program_passed": basic_n,
        "basic_program_rate": round(basic_n / n, 4),
        "strict_constraint_passed": strict_n,
        "strict_constraint_rate": round(strict_n / n, 4),
        "local_independent_strict_count": local_indep_strict,
        "local_independent_strict_rate": round(local_indep_strict / n, 4),
        "tool_calls_total": tool_tot,
        "tool_calls_valid_total": tool_ok,
        "tool_call_accuracy": round(tool_ok / tool_tot, 4) if tool_tot > 0 else None,
        "retry_count_total": retries_tot,
        "repair_count_total": repairs_tot,
        "exported_count": sum(1 for r in records if r.get("exported")),
        "truncated_count": sum(1 for r in records if r.get("truncated")),
        "failed_status_count": sum(1 for r in records if r.get("status") == "failed"),
        "local_model_calls_total": local_calls,
        "local_non_support_calls_total": local_calls - sup_calls,
        "support_check_calls_total": sup_calls,
        "support_check_latency_total_ms": sup_lat_ms,
        "support_check_latency_mean_ms": round(sup_lat_ms / n, 2),
        "online_support_checked_tasks": len(ans_with_online_sup),
        "online_support_passed_tasks": online_sup_passed,
        "online_support_pass_rate": online_sup_pass_rate,
        "cloud_calls_total": cloud_calls,
        "cloud_escalated_tasks": esc_tasks,
        "cloud_escalation_rate": round(esc_tasks / n, 4),
        "escalation_trigger_counts": trig_counts,
        "budget_denied_counts": denied_counts,
        "prompt_tokens_local_total": pt_local,
        "completion_tokens_local_total": ct_local,
        "prompt_tokens_cloud_total": pt_cloud,
        "completion_tokens_cloud_total": ct_cloud,
        "cost_cny_total": cost_total,
        "cost_per_task_cny": round(cost_total / n, 6),
        "cost_per_strict_passed_cny": round(cost_total / strict_n, 6) if strict_n > 0 else None,
        "latency": summarize_latencies([float(r.get("latency_ms") or 0.0) for r in records]),
        "posthoc_support_audit": {
            "tasks_audited": ph_tasks,
            "claims_checked": ph_claims,
            "supported_claims": ph_sup,
            "unsupported_claims": ph_unsup,
            "uncertain_claims": ph_unc,
            "tasks_with_unsupported_claim": ph_tasks_unsup,
            "checker_supported_claim_rate": round(ph_sup / max(ph_claims, 1), 4) if ph_claims else None,
            "checker_clean_task_rate": (
                round((ph_tasks - ph_tasks_unsup) / max(ph_tasks, 1), 4) if ph_tasks else None
            ),
        },
    }

    if human_records_by_tid:
        hrecs = [human_records_by_tid[r["id"]] for r in records if r["id"] in human_records_by_tid]
        if len(hrecs) == len(records) and len(records) > 0:
            h_e2e = sum(1 for h in hrecs if h["end_to_end_success"])
            h_fact = sum(1 for h in hrecs if h["factual_accuracy"])
            h_cons = sum(1 for h in hrecs if h["constraint_compliance"])
            h_local_indep = sum(
                1
                for r in records
                if int(r.get("cloud_calls") or 0) == 0 and human_records_by_tid[r["id"]]["end_to_end_success"]
            )
            h_claims_rev = sum(h["claims_reviewed"] for h in hrecs)
            h_claims_sup = sum(h["claims_supported"] for h in hrecs)
            h_claims_unsup = sum(h["claims_unsupported"] for h in hrecs)
            h_claims_unc = sum(h["claims_uncertain"] for h in hrecs)
            h_req_tot = sum(h["required_claims_total"] for h in hrecs)
            h_req_cit = sum(h["required_claims_cited"] for h in hrecs)
            h_ref_ok = sum(1 for h in hrecs if h["expect_refusal"] and h["end_to_end_success"])
            h_fault_ok = sum(1 for h in hrecs if h["has_fault_injection"] and h["end_to_end_success"])
            out["human_blind_metrics"] = {
                "end_to_end_success_count": h_e2e,
                "end_to_end_success_rate": round(h_e2e / n, 4),
                "factual_accuracy_count": h_fact,
                "factual_accuracy_rate": round(h_fact / n, 4),
                "constraint_compliance_count": h_cons,
                "constraint_compliance_rate": round(h_cons / n, 4),
                "local_independent_human_success_count": h_local_indep,
                "local_independent_human_success_rate": round(h_local_indep / n, 4),
                "refusal_human_success_count": h_ref_ok,
                "fault_recovery_human_success_count": h_fault_ok,
                "claims_reviewed": h_claims_rev,
                "claims_supported": h_claims_sup,
                "claims_unsupported": h_claims_unsup,
                "claims_uncertain": h_claims_unc,
                "human_citation_support_rate": round(h_claims_sup / max(h_claims_rev, 1), 4) if h_claims_rev else 0.0,
                "required_claims_total": h_req_tot,
                "required_claims_cited": h_req_cit,
                "required_claim_citation_coverage": round(h_req_cit / max(h_req_tot, 1), 4) if h_req_tot else 0.0,
                "cost_per_human_success_cny": round(cost_total / h_e2e, 6) if h_e2e > 0 else None,
            }
    return out


def build_pr5_full_summary(
    eval_pr5_config_path: Path,
    *,
    project_root: Path,
    output_path_override: Path | None = None,
) -> dict[str, Any]:
    """Recompute all PR5 main, ablation, repeatability, and human blind metrics strictly from raw JSON logs."""
    root = project_root.resolve()
    eval_pr5_cfg = yaml.safe_load(eval_pr5_config_path.read_text(encoding="utf-8"))
    frozen_spec = yaml.safe_load(
        (root / eval_pr5_cfg.get("frozen_config_path", "configs/frozen_pr5.yaml")).read_text(encoding="utf-8")
    )
    bench_path = (root / frozen_spec["datasets"]["test_benchmark_path"]).resolve()
    bench_bytes = bench_path.read_bytes()
    bench = json.loads(bench_bytes.decode("utf-8"))
    all_ids = [t["id"] for t in bench["tasks"]]
    strat_20_ids = list(eval_pr5_cfg["stratified_20_ids"])
    strat_20_set = set(strat_20_ids)

    outputs = eval_pr5_cfg["outputs"]

    # Load unblinded human grades if present
    human_by_group: dict[str, dict[str, dict[str, Any]]] = {}
    unblinded_path = (root / outputs["blind_unblinded"]).resolve()
    unblinded_meta: dict[str, Any] | None = None
    if unblinded_path.exists():
        ub = json.loads(unblinded_path.read_text(encoding="utf-8"))
        unblinded_meta = {
            "generated_at": ub.get("generated_at"),
            "total_graded_items": ub.get("total_graded_items"),
            "grader_metadata": ub.get("grader_metadata", {}),
        }
        for rec in ub.get("records", []):
            human_by_group.setdefault(rec["group_id"], {})[rec["task_id"]] = rec

    def _load_group(gid: str) -> dict[str, Any] | None:
        p = (root / outputs[gid]).resolve()
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    # 1. Main 60-task summary
    main_60: dict[str, Any] = {}
    main_loaded: dict[str, dict[str, Any]] = {}
    for gid in MAIN_GROUP_IDS:
        data = _load_group(gid)
        if data is None:
            continue
        main_loaded[gid] = data
        recs = data.get("results", [])
        main_60[gid] = _recompute_slice_metrics(
            recs,
            label=gid,
            cold_start_ms=data.get("cold_start_ms"),
            human_records_by_tid=human_by_group.get(gid),
        )
        # Category breakdown for main group
        by_cat: dict[str, dict[str, Any]] = {}
        for r in recs:
            cat = r["category"]
            c = by_cat.setdefault(
                cat,
                {
                    "total": 0,
                    "strict_passed": 0,
                    "human_e2e_success": 0 if gid in human_by_group else None,
                    "cloud_escalated": 0,
                },
            )
            c["total"] += 1
            c["strict_passed"] += int(bool(r.get("strict_check_passed")))
            c["cloud_escalated"] += int(int(r.get("cloud_calls") or 0) > 0)
            if gid in human_by_group and r["id"] in human_by_group[gid]:
                c["human_e2e_success"] += int(bool(human_by_group[gid][r["id"]]["end_to_end_success"]))
        main_60[gid]["by_category"] = by_cat

    # 2. Ablation 1: Group B vs B (no repair) on full 60 tasks
    ablation_1: dict[str, Any] | None = None
    ab1_data = _load_group("ablation_b_no_repair")
    if ab1_data is not None and "group_b" in main_loaded:
        b_recs = main_loaded["group_b"]["results"]
        nr_recs = ab1_data["results"]
        b_map = {r["id"]: r for r in b_recs}
        nr_map = {r["id"]: r for r in nr_recs}
        common = [tid for tid in all_ids if tid in b_map and tid in nr_map]
        b_m = _recompute_slice_metrics([b_map[tid] for tid in common], label="group_b (repair=true)")
        nr_m = _recompute_slice_metrics([nr_map[tid] for tid in common], label="ablation_b_no_repair (repair=false)")
        rescued = [tid for tid in common if b_map[tid]["strict_check_passed"] and not nr_map[tid]["strict_check_passed"]]
        regressed = [tid for tid in common if not b_map[tid]["strict_check_passed"] and nr_map[tid]["strict_check_passed"]]
        ablation_1 = {
            "compared_tasks": len(common),
            "group_b_with_repair": b_m,
            "group_b_no_repair": nr_m,
            "strict_delta": b_m["strict_constraint_passed"] - nr_m["strict_constraint_passed"],
            "fault_recovery_delta": b_m["fault_recovery_strict_passed"] - nr_m["fault_recovery_strict_passed"],
            "rescued_task_ids": rescued,
            "regressed_task_ids": regressed,
        }

    # 3. Ablation 2: Cloud budget cap sweep (0 / 1 / 2) on pre-fixed stratified 20 tasks
    ablation_2: dict[str, Any] | None = None
    cap0_data = _load_group("ablation_cv2_cap0")
    cap1_data = _load_group("ablation_cv2_cap1")
    if cap0_data is not None and cap1_data is not None and "group_c_v2" in main_loaded:
        c2_slice = [r for r in main_loaded["group_c_v2"]["results"] if r["id"] in strat_20_set]
        b_slice = [r for r in main_loaded["group_b"]["results"] if r["id"] in strat_20_set] if "group_b" in main_loaded else []
        ablation_2 = {
            "subset_ids": strat_20_ids,
            "subset_size": len(strat_20_ids),
            "group_b_ref_20": (
                _recompute_slice_metrics(b_slice, label="B (0 cloud, no support_check)", human_records_by_tid=human_by_group.get("group_b"))
                if b_slice
                else None
            ),
            "cv2_cap0_20": _recompute_slice_metrics(cap0_data["results"], label="C-v2 (cap=0 cloud calls)"),
            "cv2_cap1_20": _recompute_slice_metrics(cap1_data["results"], label="C-v2 (cap=1 cloud call)"),
            "cv2_cap2_20": _recompute_slice_metrics(
                c2_slice, label="C-v2 (cap=2 cloud calls)", human_records_by_tid=human_by_group.get("group_c_v2")
            ),
        }

    # 4. Ablation 3: Router v1 vs Router v2 on full 60 tasks under same budget cap (2 calls / ¥0.50)
    ablation_3: dict[str, Any] | None = None
    if "group_c_v1" in main_60 and "group_c_v2" in main_60:
        c1 = main_60["group_c_v1"]
        c2 = main_60["group_c_v2"]
        n60 = max(c2["total_tasks"], 1)
        ablation_3 = {
            "compared_tasks": c2["total_tasks"],
            "same_budget_caps": {"max_cloud_calls": 2, "max_task_budget_cny": 0.50},
            "group_c_v1": c1,
            "group_c_v2": c2,
            "delta_v2_minus_v1": {
                "strict_passed_delta": c2["strict_constraint_passed"] - c1["strict_constraint_passed"],
                "human_e2e_delta": (
                    c2["human_blind_metrics"]["end_to_end_success_count"]
                    - c1["human_blind_metrics"]["end_to_end_success_count"]
                    if "human_blind_metrics" in c2 and "human_blind_metrics" in c1
                    else None
                ),
                "human_citation_support_rate_delta": (
                    round(
                        c2["human_blind_metrics"]["human_citation_support_rate"]
                        - c1["human_blind_metrics"]["human_citation_support_rate"],
                        4,
                    )
                    if "human_blind_metrics" in c2 and "human_blind_metrics" in c1
                    else None
                ),
                "extra_local_calls_total": c2["local_model_calls_total"] - c1["local_model_calls_total"],
                "extra_local_calls_per_task": round(
                    (c2["local_model_calls_total"] - c1["local_model_calls_total"]) / n60, 2
                ),
                "extra_cloud_calls_total": c2["cloud_calls_total"] - c1["cloud_calls_total"],
                "extra_cost_cny_total": round(c2["cost_cny_total"] - c1["cost_cny_total"], 6),
                "extra_median_latency_ms": round(
                    c2["latency"]["median_ms"] - c1["latency"]["median_ms"], 2
                ),
                "extra_p95_latency_ms": round(
                    c2["latency"]["p95_ms"] - c1["latency"]["p95_ms"], 2
                ),
            },
        }

    # 5. Repeatability check (Run 1 vs Run 2 on pre-fixed 20 tasks)
    repeatability: dict[str, Any] = {}
    for base_gid in MAIN_GROUP_IDS:
        rep_gid = f"repeat_{base_gid}"
        rep_data = _load_group(rep_gid)
        if rep_data is None or base_gid not in main_loaded:
            continue
        r1_map = {r["id"]: r for r in main_loaded[base_gid]["results"] if r["id"] in strat_20_set}
        r2_map = {r["id"]: r for r in rep_data["results"]}
        common = [tid for tid in strat_20_ids if tid in r1_map and tid in r2_map]
        nc = max(len(common), 1)
        status_agree = sum(1 for tid in common if r1_map[tid]["status"] == r2_map[tid]["status"])
        strict_agree = sum(
            1 for tid in common if bool(r1_map[tid]["strict_check_passed"]) == bool(r2_map[tid]["strict_check_passed"])
        )
        src_agree = sum(
            1 for tid in common if r1_map[tid].get("completion_source") == r2_map[tid].get("completion_source")
        )
        r1_m = _recompute_slice_metrics([r1_map[tid] for tid in common], label=f"{base_gid} Run1 (20)")
        r2_m = _recompute_slice_metrics([r2_map[tid] for tid in common], label=f"{base_gid} Run2 (20)")
        diffs = [
            {
                "task_id": tid,
                "run1_status": r1_map[tid]["status"],
                "run2_status": r2_map[tid]["status"],
                "run1_strict": r1_map[tid]["strict_check_passed"],
                "run2_strict": r2_map[tid]["strict_check_passed"],
                "run1_cloud_calls": r1_map[tid].get("cloud_calls", 0),
                "run2_cloud_calls": r2_map[tid].get("cloud_calls", 0),
            }
            for tid in common
            if (
                r1_map[tid]["status"] != r2_map[tid]["status"]
                or bool(r1_map[tid]["strict_check_passed"]) != bool(r2_map[tid]["strict_check_passed"])
                or r1_map[tid].get("cloud_calls", 0) != r2_map[tid].get("cloud_calls", 0)
            )
        ]
        repeatability[base_gid] = {
            "compared_tasks": len(common),
            "status_agreement_rate": round(status_agree / nc, 4),
            "strict_agreement_rate": round(strict_agree / nc, 4),
            "completion_source_agreement_rate": round(src_agree / nc, 4),
            "run1": r1_m,
            "run2": r2_m,
            "cost_delta_cny": round(r2_m["cost_cny_total"] - r1_m["cost_cny_total"], 6),
            "median_latency_delta_ms": round(r2_m["latency"]["median_ms"] - r1_m["latency"]["median_ms"], 2),
            "diff_tasks": diffs,
        }

    # Total cloud expenditure across all recorded PR5 runs
    total_pr5_cost_cny = 0.0
    total_pr5_cloud_calls = 0
    for gid in ALL_PR5_GROUP_IDS:
        d = _load_group(gid)
        if d is not None:
            for r in d.get("results", []):
                total_pr5_cost_cny += float(r.get("cost_cny") or 0.0)
                total_pr5_cloud_calls += int(r.get("cloud_calls") or 0)

    summary_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_path": str(bench_path),
        "benchmark_sha256": hashlib.sha256(bench_bytes).hexdigest(),
        "stratified_20_ids": strat_20_ids,
        "unblinded_human_grading": unblinded_meta,
        "total_pr5_cloud_calls_all_runs": total_pr5_cloud_calls,
        "total_pr5_cost_cny_all_runs": round(total_pr5_cost_cny, 6),
        "main_60": main_60,
        "ablation_1_no_repair": ablation_1,
        "ablation_2_cloud_budget": ablation_2,
        "ablation_3_router_v1_vs_v2": ablation_3,
        "repeatability_20": repeatability,
    }

    out_path = output_path_override or (root / outputs["summary"]).resolve()
    _atomic_write_json(out_path, summary_payload)
    return summary_payload

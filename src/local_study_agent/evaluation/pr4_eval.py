"""PR4 evaluation: check_support 100-pair benchmark, Router v2 verification, and B/C-v1/C-v2 dev30 comparison."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from local_study_agent.agent.router import (
    TRIGGER_V2_LOW_RETRIEVAL_CONFIDENCE,
    TRIGGER_V2_SUPPORT_UNSUPPORTED,
)
from local_study_agent.agent.state_machine import LocalStudyAgent
from local_study_agent.agent.support_checker import (
    SupportChecker,
    compute_support_checker_metrics,
    extract_key_claims,
)
from local_study_agent.budget import ExperimentBudgetLedger
from local_study_agent.config import load_config
from local_study_agent.evaluation.agent_eval import (
    _record_from_agent_response,
    _summarize_agent_group,
)
from local_study_agent.evaluation.metrics import summarize_latencies
from local_study_agent.evaluation.rag_eval import _build_temp_index
from local_study_agent.models.cloud import CloudOpenAIAdapter
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.embedder import create_embedder
from local_study_agent.schemas import Chunk, TaskBudget
from local_study_agent.tools.executor import ToolExecutor


def run_support_checker_benchmark(
    *,
    bench_path: Path,
    output_path: Path,
    project_root: Path,
    config_path: str = "configs/default.yaml",
    mode: str = "single",
    batch_size: int = 3,
    max_pairs: int | None = None,
) -> dict[str, Any]:
    """Evaluate local qwen3:8b check_support precision/recall on the 100-pair annotated dev benchmark."""
    cfg = load_config(config_path, project_root=project_root)
    cfg.support_check.mode = "batch" if mode == "batch" else "single"

    bench_bytes = bench_path.read_bytes()
    bench = json.loads(bench_bytes.decode("utf-8"))
    items = bench["items"][:max_pairs] if max_pairs else bench["items"]

    adapter = OllamaAdapter(cfg.local_model)
    checker = SupportChecker(adapter, cfg.support_check)
    model_digest = adapter.get_model_digest()

    predictions: list[dict[str, Any]] = []
    latencies: list[float] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_model_calls = 0

    try:
        if mode == "batch":
            for start in range(0, len(items), batch_size):
                group_items = items[start : start + batch_size]
                specs = []
                for it in group_items:
                    ch_objs = [
                        Chunk(
                            chunk_id=c["chunk_id"],
                            doc_id=c["doc_id"],
                            doc_title=c["doc_title"],
                            chunk_index=0,
                            location=c["location"],
                            text=c["text"],
                            char_count=len(c["text"]),
                            text_hash="bench",
                        )
                        for c in it["chunks"]
                    ]
                    specs.append((it["claim"], it["chunk_ids"], ch_objs))
                report, events = checker.check_claims(specs, task_id=f"bench_batch_{start}", stage="support_bench")
                total_model_calls += report.model_calls
                for ev in events:
                    total_prompt_tokens += int(ev.prompt_tokens or 0)
                    total_completion_tokens += int(ev.completion_tokens or 0)
                for it, res in zip(group_items, report.items):
                    latencies.append(res.latency_ms)
                    predictions.append(
                        {
                            "pair_id": it["pair_id"],
                            "source_group": it["source_group"],
                            "task_id": it["task_id"],
                            "category": it["category"],
                            "gold_label": it["gold_label"],
                            "error_subtype": it["error_subtype"],
                            "pred_label": res.verdict,
                            "pred_reason": res.reason,
                            "evidence_quote": res.evidence_quote,
                            "correct_exact": res.verdict == it["gold_label"],
                            "correct_unsupported_binary": (res.verdict == "unsupported")
                            == (it["gold_label"] == "unsupported"),
                            "latency_ms": res.latency_ms,
                            "claim": it["claim"],
                            "chunk_ids": it["chunk_ids"],
                            "annotation_rationale": it["annotation_rationale"],
                        }
                    )
                done = min(start + batch_size, len(items))
                print(f"[SupportBench:{mode}] {done:03d}/{len(items)} evaluated", flush=True)
        else:
            for idx, it in enumerate(items, start=1):
                ch_objs = [
                    Chunk(
                        chunk_id=c["chunk_id"],
                        doc_id=c["doc_id"],
                        doc_title=c["doc_title"],
                        chunk_index=0,
                        location=c["location"],
                        text=c["text"],
                        char_count=len(c["text"]),
                        text_hash="bench",
                    )
                    for c in it["chunks"]
                ]
                res, ev = checker.check_single(
                    it["claim"],
                    ch_objs,
                    requested_chunk_ids=it["chunk_ids"],
                    task_id=it["pair_id"],
                    stage="support_bench",
                )
                if ev is not None:
                    total_model_calls += 1
                    total_prompt_tokens += int(ev.prompt_tokens or 0)
                    total_completion_tokens += int(ev.completion_tokens or 0)
                latencies.append(res.latency_ms)
                predictions.append(
                    {
                        "pair_id": it["pair_id"],
                        "source_group": it["source_group"],
                        "task_id": it["task_id"],
                        "category": it["category"],
                        "gold_label": it["gold_label"],
                        "error_subtype": it["error_subtype"],
                        "pred_label": res.verdict,
                        "pred_reason": res.reason,
                        "evidence_quote": res.evidence_quote,
                        "correct_exact": res.verdict == it["gold_label"],
                        "correct_unsupported_binary": (res.verdict == "unsupported")
                        == (it["gold_label"] == "unsupported"),
                        "latency_ms": res.latency_ms,
                        "claim": it["claim"],
                        "chunk_ids": it["chunk_ids"],
                        "annotation_rationale": it["annotation_rationale"],
                    }
                )
                if idx % 10 == 0 or idx == len(items):
                    print(
                        f"[SupportBench:{mode}] {idx:03d}/{len(items)} | last={it['pair_id']} "
                        f"gold={it['gold_label']} pred={res.verdict} lat={res.latency_ms:.0f}ms",
                        flush=True,
                    )
    finally:
        adapter.unload()

    gold_labels = [p["gold_label"] for p in predictions]
    pred_labels = [p["pred_label"] for p in predictions]
    metrics = compute_support_checker_metrics(gold_labels, pred_labels, positive_class="unsupported")

    # Collect representative false positives and false negatives for honest error reporting
    false_positives = [
        p for p in predictions if p["gold_label"] != "unsupported" and p["pred_label"] == "unsupported"
    ]
    false_negatives = [
        p for p in predictions if p["gold_label"] == "unsupported" and p["pred_label"] != "unsupported"
    ]

    # Breakdown by error_subtype for gold unsupported pairs
    subtype_recall: dict[str, dict[str, Any]] = {}
    for p in predictions:
        if p["gold_label"] != "unsupported":
            continue
        st = p["error_subtype"]
        entry = subtype_recall.setdefault(st, {"total": 0, "caught_unsupported": 0, "caught_non_supported": 0})
        entry["total"] += 1
        if p["pred_label"] == "unsupported":
            entry["caught_unsupported"] += 1
        if p["pred_label"] != "supported":
            entry["caught_non_supported"] += 1
    for st, entry in subtype_recall.items():
        entry["recall_unsupported"] = round(entry["caught_unsupported"] / max(entry["total"], 1), 4)
        entry["recall_non_supported"] = round(entry["caught_non_supported"] / max(entry["total"], 1), 4)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_path": str(bench_path),
        "benchmark_sha256": hashlib.sha256(bench_bytes).hexdigest(),
        "model": cfg.local_model.model_name,
        "model_digest": model_digest,
        "checker_mode": mode,
        "support_check_config": cfg.support_check.model_dump(),
        "model_calls_total": total_model_calls,
        "prompt_tokens_total": total_prompt_tokens,
        "completion_tokens_total": total_completion_tokens,
        "latency_per_pair": summarize_latencies(latencies),
        "metrics": metrics,
        "unsupported_recall_by_subtype": subtype_recall,
        "false_positive_count": len(false_positives),
        "false_negative_count": len(false_negatives),
        "typical_false_positives": false_positives[:8],
        "typical_false_negatives": false_negatives[:8],
        "predictions": predictions,
        "note": (
            "Independent evaluation of check_support on 100 audited dev-set claim-citation pairs "
            "(positive_class='unsupported'). Checker predictions are NEVER equated to human citation support rate."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def run_router_v2_verification(
    *,
    project_root: Path,
    output_path: Path,
    config_path: str = "configs/default.yaml",
) -> dict[str, Any]:
    """Run 5 reproducible PR4 Router-v2 verification cases on real local qwen3:8b + DashScope cloud."""
    cfg = load_config(config_path, project_root=project_root)
    cfg.cloud_model.enabled = True
    cfg.cloud_model.router_version = "v2"
    cfg.support_check.enabled = True
    corpus_dir = cfg.resolve_path(cfg.paths.corpus_dir)

    exp_ledger = ExperimentBudgetLedger(
        max_cost_cny=cfg.cloud_model.max_experiment_budget_cny,
        pricing=cfg.cloud_model.pricing,
    )

    cases = [
        {
            "id": "v2_01_t4_unsupported_to_cloud",
            "description": "本地引用支持性校验连续检出 unsupported（修复后仍不支持），Router v2 T4 触发云端升级并通过 validate_result 与导出。",
            "query": "根据注意力机制讲义编写 2 道练习题（含题干、答案、解析与来源）。",
            "doc_scope": ["happy_ch02_transformer", "course_study_guide_llm_core"],
            "output_requirements": {"expected_count": 2, "require_citations": True},
            "router_version": "v2",
            "low_ret_threshold": 0.65,
            "local_fault_injection": {
                "stage": "checking_support",
                "fail_times": 6,
                "error_type": "unsupported_claim",
            },
            "budget": TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
            "expected_status": "completed",
            "expected_completion_source": "cloud_escalated",
            "expected_trigger": TRIGGER_V2_SUPPORT_UNSUPPORTED,
            "expected_min_cloud_calls": 1,
        },
        {
            "id": "v2_02_t5_low_retrieval_to_cloud",
            "description": "综合复习计划任务（dev_24 场景）检索最高相似度低于阈值，改写检索后仍低，Router v2 T5 触发云端升级并通过校验。",
            "query": "依据后训练对齐与强化学习讲义制定一份 2 天复习计划，第1天覆盖 RLHF 与 DPO，第2天覆盖 GRPO 强化学习，标明每日自测问题与来源。",
            "doc_scope": [],
            "output_requirements": {"require_citations": True, "days": 2},
            "router_version": "v2",
            "low_ret_threshold": 0.78,
            "local_fault_injection": None,
            "budget": TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
            "expected_status": "completed",
            "expected_completion_source": "cloud_escalated",
            "expected_trigger": TRIGGER_V2_LOW_RETRIEVAL_CONFIDENCE,
            "expected_min_cloud_calls": 1,
        },
        {
            "id": "v2_03_zero_budget_blocks_v2_t4",
            "description": "Router v2 T4 触发但任务预算设为 ¥0.00，必须阻断云端网络请求（cloud_calls=0，denied_reason=zero_budget）。",
            "query": "什么是 RAG 评估三元组（RAG Triad）？请标明来源。",
            "doc_scope": ["rag_ch06_evaluation"],
            "output_requirements": {"require_citations": True},
            "router_version": "v2",
            "low_ret_threshold": 0.65,
            "local_fault_injection": {
                "stage": "checking_support",
                "fail_times": 6,
                "error_type": "unsupported_claim",
            },
            "budget": TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.0),
            "expected_status": "completed",
            "expected_completion_source": "local_only",
            "expected_trigger": TRIGGER_V2_SUPPORT_UNSUPPORTED,
            "expected_denied_reason": "zero_budget",
            "expected_min_cloud_calls": 0,
            "expected_max_cloud_calls": 0,
        },
        {
            "id": "v2_04_refusal_never_escalates_on_v2",
            "description": "语料外拒答题（top1 相似度约 0.52 < 0.65）在 Router v2 下必须诚实拒答且绝不触发 T5 云端升级（cloud_calls=0）。",
            "query": "请根据已导入的课程资料，查出 2026 年秋季学期本课程期末闭卷考试的具体教学楼教室号、考试日期和座次表。",
            "doc_scope": [],
            "output_requirements": {"require_citations": False},
            "router_version": "v2",
            "low_ret_threshold": 0.65,
            "local_fault_injection": None,
            "budget": TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
            "expected_status": "insufficient_evidence",
            "expected_completion_source": "local_only",
            "expected_trigger": None,
            "expected_min_cloud_calls": 0,
            "expected_max_cloud_calls": 0,
        },
        {
            "id": "v2_05_v1_config_switch_ignores_t4",
            "description": "同题切换 router_version='v1'（即便存在 unsupported 判定），日志必须明确记录 router_version='v1' 且不触发 v2_T4 升级。",
            "query": "大语言模型推理优化中，KV Cache 的核心作用是什么？请标明来源。",
            "doc_scope": ["llm_fund_ch06_inference"],
            "output_requirements": {"require_citations": True},
            "router_version": "v1",
            "low_ret_threshold": 0.65,
            "local_fault_injection": {
                "stage": "checking_support",
                "fail_times": 6,
                "error_type": "unsupported_claim",
            },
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
        with tempfile.TemporaryDirectory(prefix="lsa_pr4_v2_verify_") as tmp_str:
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

            for idx, c in enumerate(cases, start=1):
                case_cfg = cfg.model_copy(deep=True)
                case_cfg.cloud_model.router_version = c["router_version"]
                case_cfg.router_v2.low_retrieval_score_threshold = c["low_ret_threshold"]
                case_cfg.support_check.enabled = c["router_version"] == "v2"
                agent = LocalStudyAgent(
                    case_cfg,
                    store,
                    retriever,
                    local_adapter,
                    cloud_model=cloud_adapter,
                    tool_executor=ToolExecutor(retriever=retriever, export_dir=export_dir),
                    experiment_ledger=exp_ledger,
                )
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
                denied_seen = [e.denied_reason for e in resp.escalations if e.denied_reason]
                status_ok = resp.status == c["expected_status"]
                src_ok = resp.completion_source == c["expected_completion_source"]
                router_ok = resp.router_version == c["router_version"]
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
                denied_ok = (
                    (c["expected_denied_reason"] in denied_seen)
                    if "expected_denied_reason" in c
                    else True
                )
                passed = bool(status_ok and src_ok and router_ok and min_cc_ok and max_cc_ok and trig_ok and denied_ok)
                rec = {
                    "index": idx,
                    "id": c["id"],
                    "description": c["description"],
                    "router_version": resp.router_version,
                    "expected_status": c["expected_status"],
                    "actual_status": resp.status,
                    "expected_completion_source": c["expected_completion_source"],
                    "actual_completion_source": resp.completion_source,
                    "state_trace": resp.state_trace,
                    "local_model_calls": resp.local_model_calls,
                    "support_check_calls": resp.support_check_calls,
                    "support_check_latency_ms": resp.support_check_latency_ms,
                    "low_retrieval_triggered": resp.low_retrieval_triggered,
                    "cloud_calls": resp.cloud_calls,
                    "cost_cny": resp.cost_cny,
                    "escalations": [e.model_dump() for e in resp.escalations],
                    "support_check": resp.support_check.model_dump() if resp.support_check else None,
                    "cloud_uploaded_chunks": resp.cloud_uploaded_chunks,
                    "cloud_uploaded_chars": resp.cloud_uploaded_chars,
                    "exported": resp.export_artifact is not None,
                    "latency_ms": round(resp.latency_ms, 2),
                    "passed": passed,
                }
                results.append(rec)
                print(
                    f"[RouterV2 {idx}/{len(cases)}] {c['id']} | rv={resp.router_version} status={resp.status} "
                    f"src={resp.completion_source} cloud={resp.cloud_calls} cost=¥{resp.cost_cny:.6f} pass={passed}",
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


def _audit_records_posthoc_support(
    records: list[dict[str, Any]],
    *,
    store,
    checker: SupportChecker,
    max_claims: int,
    label: str,
) -> dict[str, Any]:
    """Run uniform post-hoc check_support across final outputs so B, C-v1, and C-v2 can be compared fairly."""
    total_claims = 0
    sup_cnt = 0
    unsup_cnt = 0
    unc_cnt = 0
    tasks_with_unsup = 0
    tasks_audited = 0
    t0 = time.monotonic()

    for idx, rec in enumerate(records, start=1):
        if rec.get("expect_refusal") or rec.get("insufficient_evidence") or not rec.get("cited_chunk_ids"):
            rec["posthoc_support"] = None
            continue
        claims = extract_key_claims(
            task_type=rec.get("task_type", "general_study"),
            answer=rec.get("answer", ""),
            structured_output=rec.get("structured_output"),
            valid_citations=rec.get("cited_chunk_ids", []),
            max_claims=max_claims,
        )
        if not claims:
            rec["posthoc_support"] = None
            continue
        all_cids = list({cid for c in claims for cid in c["chunk_ids"]})
        ch_map = {c.chunk_id: c for c in store.get_chunks_by_ids(all_cids)}
        specs = [
            (c["claim"], c["chunk_ids"], [ch_map[cid] for cid in c["chunk_ids"] if cid in ch_map])
            for c in claims
        ]
        rep, _evs = checker.check_claims(specs, task_id=f"posthoc_{label}_{rec['id']}", stage="posthoc_support")
        rec["posthoc_support"] = rep.model_dump()
        tasks_audited += 1
        total_claims += rep.checked_claims
        sup_cnt += rep.supported_count
        unsup_cnt += rep.unsupported_count
        unc_cnt += rep.uncertain_count
        if rep.unsupported_count > 0:
            tasks_with_unsup += 1
        if idx % 10 == 0 or idx == len(records):
            print(
                f"[PosthocAudit:{label}] {idx:02d}/{len(records)} | claims={total_claims} "
                f"sup={sup_cnt} unsup={unsup_cnt} unc={unc_cnt}",
                flush=True,
            )

    return {
        "tasks_audited": tasks_audited,
        "claims_checked": total_claims,
        "supported_claims": sup_cnt,
        "unsupported_claims": unsup_cnt,
        "uncertain_claims": unc_cnt,
        "tasks_with_unsupported_claim": tasks_with_unsup,
        "checker_supported_claim_rate": round(sup_cnt / max(total_claims, 1), 4),
        "checker_unsupported_claim_rate": round(unsup_cnt / max(total_claims, 1), 4),
        "checker_clean_task_rate": round((tasks_audited - tasks_with_unsup) / max(tasks_audited, 1), 4),
        "audit_latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "note": "Uniform post-hoc check_support estimate across final outputs; does NOT replace PR5 human blind grading.",
    }


def run_pr4_dev_comparison(
    eval_config_path: Path,
    *,
    project_root: Path,
    groups: tuple[str, ...] = ("b", "c_v1", "c_v2"),
    run_posthoc_audit: bool = True,
    max_tasks_override: int | None = None,
) -> dict[str, Any]:
    """Run full 30-task PR4 dev comparison across Group B (PR4), Group C-v1, and Group C-v2."""
    eval_cfg = yaml.safe_load(eval_config_path.read_text(encoding="utf-8"))
    base_config = load_config(eval_cfg.get("base_config", "configs/default.yaml"), project_root=project_root)

    corpus_dir = base_config.resolve_path(eval_cfg.get("corpus_dir", "data/corpus"))
    bench_path = base_config.resolve_path(eval_cfg.get("dev_benchmark_path", "benchmarks/dev_tasks_30.json"))
    bench_bytes = bench_path.read_bytes()
    benchmark = json.loads(bench_bytes.decode("utf-8"))
    selected_tasks = benchmark["tasks"][:max_tasks_override] if max_tasks_override else benchmark["tasks"]

    pr4_cfg = eval_cfg.get("pr4_dev_comparison", {})
    chunk_size = int(pr4_cfg.get("chunk_size_chars", base_config.ingest.chunk_size_chars))
    overlap = int(pr4_cfg.get("chunk_overlap_chars", base_config.ingest.chunk_overlap_chars))
    top_k = int(pr4_cfg.get("top_k", base_config.agent.default_top_k))
    local_model_name = str(pr4_cfg.get("local_model_name", base_config.local_model.model_name))
    cloud_model_id = str(pr4_cfg.get("cloud_model_id", base_config.cloud_model.model_id))
    max_cloud_calls = int(pr4_cfg.get("max_cloud_calls_per_task", base_config.cloud_model.max_requests_per_task))
    max_task_budget = float(pr4_cfg.get("max_task_budget_cny", base_config.cloud_model.max_budget_cny))
    max_exp_budget = float(pr4_cfg.get("max_experiment_budget_cny", base_config.cloud_model.max_experiment_budget_cny))
    low_ret_thresh = float(
        pr4_cfg.get("low_retrieval_score_threshold", base_config.router_v2.low_retrieval_score_threshold)
    )
    support_mode = str(pr4_cfg.get("support_check_mode", base_config.support_check.mode))
    support_max_claims = int(pr4_cfg.get("support_max_claims", base_config.support_check.max_claims_per_task))

    out_paths = {
        "b": base_config.resolve_path(pr4_cfg.get("output_group_b", "reports/eval_dev_pr4_group_b.json")),
        "c_v1": base_config.resolve_path(pr4_cfg.get("output_group_c_v1", "reports/eval_dev_pr4_group_c_v1.json")),
        "c_v2": base_config.resolve_path(pr4_cfg.get("output_group_c_v2", "reports/eval_dev_pr4_group_c_v2.json")),
        "comparison": base_config.resolve_path(
            pr4_cfg.get("output_comparison", "reports/eval_dev_pr4_v1_v2_comparison.json")
        ),
    }

    embedder = create_embedder(base_config.embedding)
    local_adapter = OllamaAdapter(base_config.local_model, model_name_override=local_model_name)
    exp_ledger = ExperimentBudgetLedger(max_cost_cny=max_exp_budget, pricing=base_config.cloud_model.pricing)

    group_payloads: dict[str, dict[str, Any]] = {}

    try:
        with tempfile.TemporaryDirectory(prefix="lsa_eval_pr4_dev30_") as tmp_str:
            tmp_root = Path(tmp_str)
            print(f"[PR4-Dev30] Indexing corpus ({chunk_size}/{overlap}) once for all groups...", flush=True)
            store, _index, retriever, ingest_stats = _build_temp_index(
                base_config,
                corpus_dir,
                embedder,
                chunk_size_chars=chunk_size,
                chunk_overlap_chars=overlap,
                work_dir=tmp_root / "idx",
            )
            local_digest = local_adapter.get_model_digest()
            posthoc_cfg = base_config.support_check.model_copy(deep=True)
            posthoc_cfg.mode = "single"
            posthoc_checker = SupportChecker(local_adapter, posthoc_cfg)

            for gname in groups:
                run_cfg = base_config.model_copy(deep=True)
                run_cfg.ingest.chunk_size_chars = chunk_size
                run_cfg.ingest.chunk_overlap_chars = overlap
                run_cfg.retrieval.top_k = top_k
                run_cfg.agent.default_top_k = top_k
                run_cfg.local_model.model_name = local_model_name
                run_cfg.cloud_model.model_id = cloud_model_id
                run_cfg.cloud_model.max_requests_per_task = max_cloud_calls
                run_cfg.cloud_model.max_budget_cny = max_task_budget
                run_cfg.cloud_model.max_experiment_budget_cny = max_exp_budget
                run_cfg.router_v2.low_retrieval_score_threshold = low_ret_thresh
                run_cfg.support_check.mode = "batch" if support_mode == "batch" else "single"
                run_cfg.support_check.max_claims_per_task = support_max_claims

                if gname == "b":
                    exec_mode = "local"
                    run_cfg.cloud_model.enabled = False
                    run_cfg.cloud_model.router_version = "v1"
                    run_cfg.support_check.enabled = False
                    cloud_adapter = None
                elif gname == "c_v1":
                    exec_mode = "hybrid"
                    run_cfg.cloud_model.enabled = True
                    run_cfg.cloud_model.router_version = "v1"
                    run_cfg.support_check.enabled = False
                    cloud_adapter = CloudOpenAIAdapter(run_cfg.cloud_model, model_id_override=cloud_model_id)
                elif gname == "c_v2":
                    exec_mode = "hybrid"
                    run_cfg.cloud_model.enabled = True
                    run_cfg.cloud_model.router_version = "v2"
                    run_cfg.support_check.enabled = True
                    cloud_adapter = CloudOpenAIAdapter(run_cfg.cloud_model, model_id_override=cloud_model_id)
                else:
                    raise ValueError(f"Unknown PR4 group: {gname}")

                export_dir = tmp_root / f"exports_{gname}"
                agent = LocalStudyAgent(
                    run_cfg,
                    store,
                    retriever,
                    local_adapter,
                    cloud_model=cloud_adapter,
                    tool_executor=ToolExecutor(retriever=retriever, export_dir=export_dir),
                    experiment_ledger=exp_ledger,
                )

                records: list[dict[str, Any]] = []
                tag = gname.upper()
                print(
                    f"\n=== Running PR4 Group {tag} (mode={exec_mode}, router={run_cfg.cloud_model.router_version}, "
                    f"support_check={run_cfg.support_check.enabled}) on {len(selected_tasks)} dev tasks ===",
                    flush=True,
                )
                for idx, task in enumerate(selected_tasks, start=1):
                    resp = agent.run(
                        task["query"],
                        doc_ids=task.get("doc_scope") or None,
                        output_requirements=task.get("output_constraints") or None,
                        execution_mode=exec_mode,  # type: ignore[arg-type]
                        export=True,
                        fault_injection=task.get("fault_injection"),
                        persist_task=False,
                    )
                    rec = _record_from_agent_response(idx, task, resp, top_k=top_k)
                    records.append(rec)
                    print(
                        f"[{tag} {idx:02d}/{len(selected_tasks)}] {task['id']} | status={rec['status']} "
                        f"src={rec['completion_source']} strict={rec['strict_check_passed']} "
                        f"sup_pass={rec['support_check_passed']} local={rec['local_model_calls']} "
                        f"sup_calls={rec['support_check_calls']} cloud={rec['cloud_calls']} "
                        f"cost=¥{rec['cost_cny']:.6f} lat={rec['latency_ms']:.0f}ms",
                        flush=True,
                    )

                posthoc_summary = None
                if run_posthoc_audit:
                    posthoc_summary = _audit_records_posthoc_support(
                        records,
                        store=store,
                        checker=posthoc_checker,
                        max_claims=support_max_claims,
                        label=gname,
                    )

                summary = _summarize_agent_group(
                    records,
                    execution_mode=exec_mode,
                    local_model_name=local_model_name,
                    local_model_digest=local_digest,
                    cloud_model_id=cloud_model_id if exec_mode != "local" else "",
                    router_version=run_cfg.cloud_model.router_version,
                    price_date=run_cfg.cloud_model.pricing.price_date,
                    chunk_size_chars=chunk_size,
                    chunk_overlap_chars=overlap,
                    top_k=top_k,
                    ingest_stats=ingest_stats,
                    experiment_budget=exp_ledger.summary() if exec_mode != "local" else None,
                )
                summary["posthoc_support_audit"] = posthoc_summary

                g_payload = {
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "group_id": gname,
                    "eval_config": str(eval_config_path),
                    "benchmark_path": str(bench_path),
                    "benchmark_sha256": hashlib.sha256(bench_bytes).hexdigest(),
                    "embedding_model": run_cfg.embedding.model_name,
                    "router_version": run_cfg.cloud_model.router_version,
                    "support_check_config": run_cfg.support_check.model_dump(),
                    "router_v2_config": run_cfg.router_v2.model_dump(),
                    "summary": summary,
                    "results": records,
                }
                out_paths[gname].parent.mkdir(parents=True, exist_ok=True)
                out_paths[gname].write_text(
                    json.dumps(g_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                group_payloads[gname] = g_payload
    finally:
        embedder.unload()
        local_adapter.unload()

    # Build unified comparison if all three outputs exist (including any pre-existing ones)
    loaded: dict[str, dict[str, Any]] = {}
    for gname in ("b", "c_v1", "c_v2"):
        if gname in group_payloads:
            loaded[gname] = group_payloads[gname]
        elif out_paths[gname].exists():
            loaded[gname] = json.loads(out_paths[gname].read_text(encoding="utf-8"))

    if all(g in loaded for g in ("b", "c_v1", "c_v2")):
        comp = build_pr4_v1_v2_comparison(
            bench_path=bench_path,
            group_b_path=out_paths["b"],
            group_c_v1_path=out_paths["c_v1"],
            group_c_v2_path=out_paths["c_v2"],
            output_path=out_paths["comparison"],
        )
        return comp
    return {"groups_run": list(groups), "outputs": {k: str(v) for k, v in out_paths.items()}}


def build_pr4_v1_v2_comparison(
    *,
    bench_path: Path,
    group_b_path: Path,
    group_c_v1_path: Path,
    group_c_v2_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Deterministically build apples-to-apples B vs C-v1 vs C-v2 comparison from saved JSON logs."""
    bench_bytes = bench_path.read_bytes()
    benchmark = json.loads(bench_bytes.decode("utf-8"))
    tasks_by_id = {t["id"]: t for t in benchmark["tasks"]}

    gb_data = json.loads(group_b_path.read_text(encoding="utf-8"))
    gc1_data = json.loads(group_c_v1_path.read_text(encoding="utf-8"))
    gc2_data = json.loads(group_c_v2_path.read_text(encoding="utf-8"))

    gb_map = {r["id"]: r for r in gb_data.get("results", [])}
    gc1_map = {r["id"]: r for r in gc1_data.get("results", [])}
    gc2_map = {r["id"]: r for r in gc2_data.get("results", [])}
    common_ids = [t["id"] for t in benchmark["tasks"] if t["id"] in gb_map and t["id"] in gc1_map and t["id"] in gc2_map]
    n = max(len(common_ids), 1)

    def _agg(label: str, data: dict[str, Any], rec_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
        recs = [rec_map[tid] for tid in common_ids]
        answerable = [r for r in recs if not r.get("expect_refusal")]
        refusal = [r for r in recs if r.get("expect_refusal")]
        strict_n = sum(1 for r in recs if r["strict_check_passed"])
        basic_n = sum(1 for r in recs if r["program_check_passed"])
        local_indep_n = sum(1 for r in recs if int(r.get("cloud_calls") or 0) == 0 and r["strict_check_passed"])
        esc_tasks_n = sum(1 for r in recs if int(r.get("cloud_calls") or 0) > 0)
        valid_c = sum(len(r.get("cited_chunk_ids") or []) for r in recs)
        invalid_c = sum(len(r.get("invalid_citations") or []) for r in recs)
        dr_all = [r["doc_recall_all"] for r in answerable if r.get("doc_recall_all") is not None]
        local_calls = sum(int(r.get("local_model_calls") or 0) for r in recs)
        cloud_calls = sum(int(r.get("cloud_calls") or 0) for r in recs)
        sup_calls = sum(int(r.get("support_check_calls") or 0) for r in recs)
        sup_lat_ms = round(sum(float(r.get("support_check_latency_ms") or 0.0) for r in recs), 2)
        non_sup_local_calls = local_calls - sup_calls
        cost_total = round(sum(float(r.get("cost_cny") or 0.0) for r in recs), 6)
        trig_counts: dict[str, int] = {}
        for r in recs:
            for e in r.get("escalations") or []:
                if e.get("escalated"):
                    code = str(e.get("trigger_code") or "unknown")
                    trig_counts[code] = trig_counts.get(code, 0) + 1

        # Recompute post-hoc support stats strictly from common_ids
        ph_claims = 0
        ph_sup = 0
        ph_unsup = 0
        ph_unc = 0
        ph_tasks = 0
        ph_tasks_unsup = 0
        for r in recs:
            ph = r.get("posthoc_support")
            if isinstance(ph, dict) and ph.get("checked_claims", 0) > 0:
                ph_tasks += 1
                ph_claims += int(ph["checked_claims"])
                ph_sup += int(ph["supported_count"])
                ph_unsup += int(ph["unsupported_count"])
                ph_unc += int(ph["uncertain_count"])
                if int(ph["unsupported_count"]) > 0:
                    ph_tasks_unsup += 1

        return {
            "label": label,
            "router_version": data.get("router_version", "v1"),
            "doc_recall_all_mean": round(sum(dr_all) / len(dr_all), 4) if dr_all else 0.0,
            "citation_validity_rate": round(valid_c / max(valid_c + invalid_c, 1), 4),
            "citation_valid_total": valid_c,
            "citation_invalid_total": invalid_c,
            "refusal_accuracy": round(
                sum(1 for r in refusal if r["program_check_passed"]) / max(len(refusal), 1), 4
            ),
            "basic_program_passed": basic_n,
            "basic_program_rate": round(basic_n / n, 4),
            "strict_constraint_passed": strict_n,
            "strict_constraint_rate": round(strict_n / n, 4),
            "local_independent_completed": local_indep_n,
            "local_independent_completion_rate": round(local_indep_n / n, 4),
            "cloud_escalated_tasks": esc_tasks_n,
            "cloud_escalation_rate": round(esc_tasks_n / n, 4),
            "escalation_trigger_counts": trig_counts,
            "low_retrieval_triggered_tasks": sum(1 for r in recs if r.get("low_retrieval_triggered")),
            "local_model_calls_total": local_calls,
            "local_non_support_calls_total": non_sup_local_calls,
            "support_check_calls_total": sup_calls,
            "support_check_calls_mean": round(sup_calls / n, 2),
            "support_check_latency_total_ms": sup_lat_ms,
            "support_check_latency_mean_ms": round(sup_lat_ms / n, 2),
            "cloud_calls_total": cloud_calls,
            "model_calls_total": local_calls + cloud_calls,
            "repair_count_total": sum(int(r.get("repair_count") or 0) for r in recs),
            "exported_count": sum(1 for r in recs if r.get("exported")),
            "cost_cny_total": cost_total,
            "cost_per_task_cny": round(cost_total / n, 6),
            "cost_per_strict_passed_cny": round(cost_total / strict_n, 6) if strict_n > 0 else None,
            "latency": summarize_latencies([float(r.get("latency_ms") or 0.0) for r in recs]),
            "posthoc_support_audit": {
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
            },
        }

    b_agg = _agg("B (PR4 Pure Local)", gb_data, gb_map)
    c1_agg = _agg("C-v1 (Hybrid Router v1)", gc1_data, gc1_map)
    c2_agg = _agg("C-v2 (Hybrid Router v2)", gc2_data, gc2_map)

    # Overhead specifically introduced by check_support + Router v2 relative to C-v1
    v2_overhead = {
        "extra_local_calls_total": c2_agg["local_model_calls_total"] - c1_agg["local_model_calls_total"],
        "extra_local_calls_per_task": round(
            (c2_agg["local_model_calls_total"] - c1_agg["local_model_calls_total"]) / n, 2
        ),
        "support_check_calls_total": c2_agg["support_check_calls_total"],
        "support_check_latency_mean_ms": c2_agg["support_check_latency_mean_ms"],
        "extra_median_latency_ms": round(
            c2_agg["latency"]["median_ms"] - c1_agg["latency"]["median_ms"], 2
        ),
        "extra_mean_latency_ms": round(
            c2_agg["latency"]["mean_ms"] - c1_agg["latency"]["mean_ms"], 2
        ),
        "extra_cloud_calls_total": c2_agg["cloud_calls_total"] - c1_agg["cloud_calls_total"],
        "extra_cost_cny_total": round(c2_agg["cost_cny_total"] - c1_agg["cost_cny_total"], 6),
    }

    per_task = []
    for tid in common_ids:
        rb, r1, r2 = gb_map[tid], gc1_map[tid], gc2_map[tid]
        per_task.append(
            {
                "id": tid,
                "category": tasks_by_id[tid]["category"],
                "b_strict": rb["strict_check_passed"],
                "b_posthoc_unsup": (rb.get("posthoc_support") or {}).get("unsupported_count"),
                "c_v1_strict": r1["strict_check_passed"],
                "c_v1_cloud_calls": r1.get("cloud_calls", 0),
                "c_v1_posthoc_unsup": (r1.get("posthoc_support") or {}).get("unsupported_count"),
                "c_v2_strict": r2["strict_check_passed"],
                "c_v2_completion_source": r2.get("completion_source"),
                "c_v2_triggers": [e["trigger_code"] for e in (r2.get("escalations") or []) if e.get("escalated")],
                "c_v2_local_calls": r2.get("local_model_calls", 0),
                "c_v2_support_calls": r2.get("support_check_calls", 0),
                "c_v2_cloud_calls": r2.get("cloud_calls", 0),
                "c_v2_cost_cny": r2.get("cost_cny", 0.0),
                "c_v2_latency_ms": r2.get("latency_ms", 0.0),
                "c_v2_posthoc_unsup": (r2.get("posthoc_support") or {}).get("unsupported_count"),
            }
        )

    comparison = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_path": str(bench_path),
        "benchmark_sha256": hashlib.sha256(bench_bytes).hexdigest(),
        "compared_tasks": len(common_ids),
        "group_b": b_agg,
        "group_c_v1": c1_agg,
        "group_c_v2": c2_agg,
        "v2_added_overhead_vs_v1": v2_overhead,
        "per_task": per_task,
        "note": (
            "Apples-to-apples PR4 30-task dev-set comparison across Group B (PR4), C-v1 (Router v1), and C-v2 (Router v2). "
            "Post-hoc check_support rates are automated checker estimates and do NOT replace human citation support grading."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return comparison

"""Dev-set retrieval parameter comparison and Group A (Plain RAG) evaluation runner."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from local_study_agent.agent.rag import PlainRAGPipeline
from local_study_agent.config import AppConfig, load_config
from local_study_agent.evaluation.metrics import (
    citation_validity_rate,
    doc_recall_at_k,
    keyword_recall_at_k,
    summarize_latencies,
)
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.embedder import BaseEmbedder, create_embedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.storage.sqlite_store import SQLiteStore


def _build_temp_index(
    base_config: AppConfig,
    corpus_dir: Path,
    embedder: BaseEmbedder,
    *,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
    work_dir: Path,
) -> tuple[SQLiteStore, VectorIndex, Retriever, dict[str, Any]]:
    cfg = base_config.model_copy(deep=True)
    cfg.ingest.chunk_size_chars = chunk_size_chars
    cfg.ingest.chunk_overlap_chars = chunk_overlap_chars
    cfg.embedding.unload_after_embed = False  # keep loaded across sweep to avoid repeated reload

    store = SQLiteStore(work_dir / "eval.db")
    index = VectorIndex(work_dir / "index", model_id=embedder.model_id)
    pipeline = IngestionPipeline(cfg, store, index, embedder)
    t0 = time.monotonic()
    results = pipeline.ingest_path(corpus_dir)
    ingest_ms = (time.monotonic() - t0) * 1000.0
    imported = [r for r in results if r.status == "imported"]
    errors = [r for r in results if r.status == "error"]
    stats = {
        "imported_docs": len(imported),
        "error_docs": len(errors),
        "total_chunks": store.count_chunks(),
        "ingest_ms": round(ingest_ms, 2),
        "errors": [{"path": e.path, "error": e.error} for e in errors],
    }
    retriever = Retriever(cfg, store, index, embedder)
    return store, index, retriever, stats


def run_dev_evaluation(
    eval_config_path: Path,
    *,
    project_root: Path,
    skip_generation: bool = False,
) -> dict[str, Any]:
    eval_cfg = yaml.safe_load(eval_config_path.read_text(encoding="utf-8"))
    base_config = load_config(eval_cfg.get("base_config", "configs/default.yaml"), project_root=project_root)

    corpus_dir = base_config.resolve_path(eval_cfg.get("corpus_dir", "data/corpus"))
    bench_path = base_config.resolve_path(eval_cfg.get("dev_benchmark_path", "benchmarks/dev_tasks_30.json"))
    output_path = base_config.resolve_path(eval_cfg.get("output_path", "reports/eval_dev_group_a.json"))

    bench_bytes = bench_path.read_bytes()
    benchmark = json.loads(bench_bytes.decode("utf-8"))
    tasks = benchmark["tasks"]

    embedder = create_embedder(base_config.embedding)
    sweep_cfg = eval_cfg.get("retrieval_sweep", {})
    chunk_configs = sweep_cfg.get("chunk_configs", [{"name": "c450_o60", "chunk_size_chars": 450, "chunk_overlap_chars": 60}])
    top_k_values: list[int] = list(sweep_cfg.get("top_k_values", [3, 5, 8]))
    max_k = max(top_k_values)

    sweep_results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="lsa_eval_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        # Step 1: Bounded retrieval parameter sweep on dev set
        for c_cfg in chunk_configs:
            cname = c_cfg["name"]
            c_size = int(c_cfg["chunk_size_chars"])
            c_overlap = int(c_cfg["chunk_overlap_chars"])
            print(f"[Sweep] Indexing corpus with {cname} (size={c_size}, overlap={c_overlap})...", flush=True)
            work_dir = tmp_root / cname
            store, index, retriever, ingest_stats = _build_temp_index(
                base_config,
                corpus_dir,
                embedder,
                chunk_size_chars=c_size,
                chunk_overlap_chars=c_overlap,
                work_dir=work_dir,
            )

            per_k_doc_recalls: dict[int, list[float]] = {k: [] for k in top_k_values}
            per_k_kw_recalls: dict[int, list[float]] = {k: [] for k in top_k_values}
            unanswerable_top1_scores: list[float] = []
            answerable_top1_scores: list[float] = []
            ret_latencies: list[float] = []

            for t in tasks:
                t0 = time.monotonic()
                hits = retriever.search(
                    t["query"],
                    doc_ids=t.get("doc_scope") or None,
                    top_k=max_k,
                    log_event=False,
                )
                ret_latencies.append((time.monotonic() - t0) * 1000.0)
                doc_ids = [h.chunk.doc_id for h in hits]
                texts = [h.chunk.text for h in hits]
                top1 = hits[0].score if hits else 0.0

                if t.get("expect_refusal"):
                    unanswerable_top1_scores.append(top1)
                else:
                    answerable_top1_scores.append(top1)
                    for k in top_k_values:
                        dr = doc_recall_at_k(doc_ids, t.get("reference_doc_ids", []), k)
                        if dr is not None:
                            per_k_doc_recalls[k].append(dr)
                        kr = keyword_recall_at_k(texts, t.get("required_evidence_keywords", []), k)
                        if kr is not None:
                            per_k_kw_recalls[k].append(kr)

            metrics_by_k = {}
            for k in top_k_values:
                dr_list = per_k_doc_recalls[k]
                kr_list = per_k_kw_recalls[k]
                metrics_by_k[str(k)] = {
                    "doc_recall": round(sum(dr_list) / len(dr_list), 4) if dr_list else 0.0,
                    "keyword_recall": round(sum(kr_list) / len(kr_list), 4) if kr_list else 0.0,
                    "evaluated_tasks": len(dr_list),
                }

            entry = {
                "name": cname,
                "chunk_size_chars": c_size,
                "chunk_overlap_chars": c_overlap,
                "ingest_stats": ingest_stats,
                "metrics_by_k": metrics_by_k,
                "answerable_top1_mean": round(sum(answerable_top1_scores) / max(len(answerable_top1_scores), 1), 4),
                "unanswerable_top1_mean": round(
                    sum(unanswerable_top1_scores) / max(len(unanswerable_top1_scores), 1), 4
                ),
                "retrieval_latency": summarize_latencies(ret_latencies),
            }
            sweep_results.append(entry)
            print(
                f"  -> {cname}: chunks={ingest_stats['total_chunks']}, "
                f"DocRecall@5={metrics_by_k.get('5', {}).get('doc_recall')}, "
                f"KwRecall@5={metrics_by_k.get('5', {}).get('keyword_recall')}",
                flush=True,
            )

        # Step 2: Group A (Plain RAG) end-to-end dev evaluation
        ga_cfg = eval_cfg.get("group_a", {})
        ga_chunk_size = int(ga_cfg.get("chunk_size_chars", base_config.ingest.chunk_size_chars))
        ga_overlap = int(ga_cfg.get("chunk_overlap_chars", base_config.ingest.chunk_overlap_chars))
        ga_top_k = int(ga_cfg.get("top_k", base_config.retrieval.top_k))
        ga_model_name = str(ga_cfg.get("model_name", base_config.local_model.model_name))
        run_gen = bool(ga_cfg.get("run_generation", True)) and not skip_generation
        max_tasks = int(ga_cfg.get("max_tasks", len(tasks)))

        # Reuse matching sweep workdir if present, else index cleanly
        ga_dir = tmp_root / "group_a_index"
        ga_config = base_config.model_copy(deep=True)
        ga_config.ingest.chunk_size_chars = ga_chunk_size
        ga_config.ingest.chunk_overlap_chars = ga_overlap
        ga_config.retrieval.top_k = ga_top_k
        ga_config.local_model.model_name = ga_model_name

        store, index, retriever, ga_ingest_stats = _build_temp_index(
            ga_config,
            corpus_dir,
            embedder,
            chunk_size_chars=ga_chunk_size,
            chunk_overlap_chars=ga_overlap,
            work_dir=ga_dir,
        )

        # Unload embedder before starting Ollama generation? We still need embed_query per task.
        # Keep queries pre-embedded first if running generation, then unload embedder so RAM is minimal!
        selected_tasks = tasks[:max_tasks]
        pre_retrieved: dict[str, list] = {}
        for t in selected_tasks:
            pre_retrieved[t["id"]] = retriever.search(
                t["query"],
                doc_ids=t.get("doc_scope") or None,
                top_k=ga_top_k,
                log_event=False,
            )
        embedder.unload()

        group_a_records: list[dict[str, Any]] = []
        group_a_summary: dict[str, Any] = {}

        if run_gen:
            adapter = OllamaAdapter(ga_config.local_model, model_name_override=ga_model_name)
            model_digest = adapter.get_model_digest()
            rag = PlainRAGPipeline(ga_config, store, retriever, adapter)

            class _PreRetrievedWrapper:
                def __init__(self, mapping):
                    self._mapping = mapping

                def search(self, query, *, doc_ids=None, top_k=None, task_id="", log_event=True):
                    return self._mapping[query]

            # Swap retriever with pre-computed hits so BGE stays unloaded while Ollama runs
            rag.retriever = _PreRetrievedWrapper({t["query"]: pre_retrieved[t["id"]] for t in selected_tasks})

            for idx, t in enumerate(selected_tasks, start=1):
                resp = rag.answer(
                    t["query"],
                    doc_ids=t.get("doc_scope") or None,
                    top_k=ga_top_k,
                    persist_task=False,
                )
                ret_doc_ids = [rc.chunk.doc_id for rc in resp.retrieved_chunks]
                ret_texts = [rc.chunk.text for rc in resp.retrieved_chunks]
                dr5 = doc_recall_at_k(ret_doc_ids, t.get("reference_doc_ids", []), ga_top_k)
                kr5 = keyword_recall_at_k(ret_texts, t.get("required_evidence_keywords", []), ga_top_k)
                cvr = citation_validity_rate(resp.cited_chunk_ids, resp.invalid_citations)

                req_points = t.get("required_answer_keywords", [])
                answer_lower = resp.answer.lower()
                point_hits = sum(1 for kw in req_points if kw.lower() in answer_lower)
                point_coverage = (point_hits / len(req_points)) if req_points else None

                if t.get("expect_refusal"):
                    program_ok = bool(resp.insufficient_evidence or "资料不足" in resp.answer)
                else:
                    program_ok = bool(
                        (not resp.insufficient_evidence)
                        and (not resp.truncated)
                        and len(resp.cited_chunk_ids) >= 1
                        and len(resp.invalid_citations) == 0
                        and (point_coverage is None or point_coverage >= 0.5)
                    )

                rec = {
                    "index": idx,
                    "id": t["id"],
                    "category": t["category"],
                    "query": t["query"],
                    "expect_refusal": bool(t.get("expect_refusal", False)),
                    "doc_recall_at_k": dr5,
                    "keyword_recall_at_k": kr5,
                    "top1_score": round(resp.retrieved_chunks[0].score, 4) if resp.retrieved_chunks else 0.0,
                    "retrieved_doc_ids": ret_doc_ids,
                    "retrieved_chunk_ids": [rc.chunk.chunk_id for rc in resp.retrieved_chunks],
                    "answer": resp.answer,
                    "cited_chunk_ids": resp.cited_chunk_ids,
                    "invalid_citations": resp.invalid_citations,
                    "citation_validity_rate": cvr,
                    "insufficient_evidence": resp.insufficient_evidence,
                    "missing_info": resp.missing_info,
                    "truncated": resp.truncated,
                    "required_point_coverage": round(point_coverage, 4) if point_coverage is not None else None,
                    "program_check_passed": program_ok,
                    "latency_ms": round(resp.latency_ms, 2),
                    "prompt_tokens": resp.run_events[0].prompt_tokens if resp.run_events else None,
                    "completion_tokens": resp.run_events[0].completion_tokens if resp.run_events else None,
                }
                group_a_records.append(rec)
                print(
                    f"[GroupA {idx:02d}/{len(selected_tasks)}] {t['id']} ({t['category']}) | "
                    f"docR@{ga_top_k}={dr5} cite_ok={cvr} prog_pass={program_ok} lat={resp.latency_ms:.0f}ms",
                    flush=True,
                )

            adapter.unload()

            answerable = [r for r in group_a_records if not r["expect_refusal"]]
            refusal = [r for r in group_a_records if r["expect_refusal"]]
            valid_cites_total = sum(len(r["cited_chunk_ids"]) for r in group_a_records)
            invalid_cites_total = sum(len(r["invalid_citations"]) for r in group_a_records)
            dr_vals = [r["doc_recall_at_k"] for r in answerable if r["doc_recall_at_k"] is not None]
            kr_vals = [r["keyword_recall_at_k"] for r in answerable if r["keyword_recall_at_k"] is not None]
            cov_vals = [r["required_point_coverage"] for r in answerable if r["required_point_coverage"] is not None]

            by_cat: dict[str, dict[str, Any]] = {}
            for r in group_a_records:
                cat = r["category"]
                by_cat.setdefault(cat, {"total": 0, "program_passed": 0, "doc_recalls": []})
                by_cat[cat]["total"] += 1
                if r["program_check_passed"]:
                    by_cat[cat]["program_passed"] += 1
                if r["doc_recall_at_k"] is not None:
                    by_cat[cat]["doc_recalls"].append(r["doc_recall_at_k"])
            for cat, stats in by_cat.items():
                drs = stats.pop("doc_recalls")
                stats["doc_recall_at_k"] = round(sum(drs) / len(drs), 4) if drs else None

            group_a_summary = {
                "model": ga_model_name,
                "model_digest": model_digest,
                "chunk_size_chars": ga_chunk_size,
                "chunk_overlap_chars": ga_overlap,
                "top_k": ga_top_k,
                "ingest_stats": ga_ingest_stats,
                "total_tasks": len(group_a_records),
                "answerable_tasks": len(answerable),
                "refusal_tasks": len(refusal),
                "doc_recall_at_k_mean": round(sum(dr_vals) / len(dr_vals), 4) if dr_vals else 0.0,
                "keyword_recall_at_k_mean": round(sum(kr_vals) / len(kr_vals), 4) if kr_vals else 0.0,
                "citation_valid_total": valid_cites_total,
                "citation_invalid_total": invalid_cites_total,
                "citation_validity_rate": round(
                    valid_cites_total / max(valid_cites_total + invalid_cites_total, 1), 4
                ),
                "refusal_accuracy": round(
                    sum(1 for r in refusal if r["program_check_passed"]) / max(len(refusal), 1), 4
                ),
                "required_point_coverage_mean": round(sum(cov_vals) / len(cov_vals), 4) if cov_vals else 0.0,
                "program_check_passed_count": sum(1 for r in group_a_records if r["program_check_passed"]),
                "program_check_passed_rate": round(
                    sum(1 for r in group_a_records if r["program_check_passed"]) / max(len(group_a_records), 1), 4
                ),
                "truncated_count": sum(1 for r in group_a_records if r["truncated"]),
                "latency": summarize_latencies([r["latency_ms"] for r in group_a_records]),
                "by_category": by_cat,
                "note": "Group A plain RAG dev-set evaluation; programmatic checks do not replace human citation-support grading.",
            }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eval_config": str(eval_config_path),
        "benchmark_path": str(bench_path),
        "benchmark_sha256": hashlib.sha256(bench_bytes).hexdigest(),
        "embedding_model": base_config.embedding.model_name,
        "retrieval_sweep": sweep_results,
        "group_a_summary": group_a_summary,
        "group_a_results": group_a_records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload

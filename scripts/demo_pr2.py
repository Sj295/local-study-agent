"""One-click reproducible CLI demo for PR2 (3 multi-step tasks + 1 repeatable fault-recovery case)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from local_study_agent.agent.state_machine import LocalStudyAgent
from local_study_agent.config import load_config
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.embedder import create_embedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.storage.sqlite_store import SQLiteStore


DEMO_TASKS = [
    {
        "label": "演示 1：跨文档比较（3 份讲义对比注意力机制）",
        "query": "比较已导入讲义对 Transformer 注意力机制（自注意力、掩码自注意力与多头注意力）的解释重点，标明来源。",
        "doc_ids": ["happy_ch02_transformer", "hello_ch03_llm_basics", "llm_fund_ch04_transformer"],
        "output_requirements": {"min_sources": 2, "require_citations": True},
        "fault_injection": None,
    },
    {
        "label": "演示 2：复习提纲（智能体三种经典范式）",
        "query": "根据课程讲义整理智能体三种经典范式（ReAct、Plan-and-Solve、Reflection）的复习提纲并标注来源。",
        "doc_ids": None,
        "output_requirements": {"require_citations": True},
        "fault_injection": None,
    },
    {
        "label": "演示 3：练习题生成（3 道含题干/答案/解析与来源）",
        "query": "根据注意力机制讲义编写 3 道概念练习题，每题包含题干、正确答案、简短解析并标注引用。",
        "doc_ids": None,
        "output_requirements": {"expected_count": 3, "require_citations": True},
        "fault_injection": None,
    },
    {
        "label": "演示 4：可重复错误恢复（search_documents 首次瞬时超时自动重试恢复）",
        "query": "根据已导入讲义，说明 RAG 的基本流程与适用场景，并标明参考来源。",
        "doc_ids": None,
        "output_requirements": {"require_citations": True},
        "fault_injection": {"tool": "search_documents", "fail_times": 1, "error_type": "transient_timeout"},
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PR2 multi-step local Agent demonstration suite.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--save-json", type=Path, default=None, help="Optional path to save demo transcript JSON.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(args.config, project_root=project_root)

    store = SQLiteStore(cfg.resolve_path(cfg.paths.db_path))
    embedder = create_embedder(cfg.embedding)
    index = VectorIndex(cfg.resolve_path(cfg.paths.index_dir), model_id=embedder.model_id)

    # Ensure sample docs are ingested so the demo works out of the box
    if not store.list_documents():
        print("[Demo] Library is empty; ingesting data/sample first...", flush=True)
        IngestionPipeline(cfg, store, index, embedder).ingest_path(cfg.resolve_path(cfg.paths.sample_dir))

    retriever = Retriever(cfg, store, index, embedder)
    model = OllamaAdapter(cfg.local_model)
    agent = LocalStudyAgent(cfg, store, retriever, model)

    records = []
    try:
        for item in DEMO_TASKS:
            print(f"\n{'=' * 72}\n{item['label']}\n{'=' * 72}", flush=True)
            resp = agent.run(
                item["query"],
                doc_ids=item["doc_ids"],
                output_requirements=item["output_requirements"],
                export=True,
                fault_injection=item["fault_injection"],
            )
            print(f"Task ID : {resp.task_id} | Status: {resp.status} | Type: {resp.task_type}")
            print(f"States  : {' -> '.join(resp.state_trace)}")
            print(
                f"Metrics : latency={resp.latency_ms:.0f}ms | model_calls={resp.model_calls} | "
                f"tools={resp.tool_calls_valid}/{resp.tool_calls} | retries={resp.retry_count} | "
                f"repairs={resp.repair_count} | citations={len(resp.cited_chunk_ids)} | invalid={len(resp.invalid_citations)}"
            )
            for s in resp.steps:
                print(f"  Step {s.step_index} [{s.tool_name}] ({s.status}): {s.result_summary or s.error}")
            if resp.export_artifact:
                print(f"Export  : {resp.export_artifact.path} ({resp.export_artifact.size_bytes} bytes)")
            print(f"Preview : {resp.answer[:320].replace(chr(10), ' ')}...")
            records.append(
                {
                    "label": item["label"],
                    "task_id": resp.task_id,
                    "task_type": resp.task_type,
                    "status": resp.status,
                    "state_trace": resp.state_trace,
                    "model_calls": resp.model_calls,
                    "tool_calls": resp.tool_calls,
                    "tool_calls_valid": resp.tool_calls_valid,
                    "retry_count": resp.retry_count,
                    "repair_count": resp.repair_count,
                    "cited_chunk_ids": resp.cited_chunk_ids,
                    "invalid_citations": resp.invalid_citations,
                    "export_filename": resp.export_artifact.filename if resp.export_artifact else None,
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
                }
            )
    finally:
        embedder.unload()
        model.unload()

    if args.save_json:
        out = args.save_json if args.save_json.is_absolute() else (project_root / args.save_json).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved demo transcript to {out}")


if __name__ == "__main__":
    main()

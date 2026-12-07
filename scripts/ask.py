"""CLI: run local query via Group B multi-step Agent (default in PR2) or Group A Plain RAG."""

from __future__ import annotations

import argparse
from pathlib import Path

from local_study_agent.agent.rag import PlainRAGPipeline
from local_study_agent.agent.state_machine import LocalStudyAgent
from local_study_agent.config import load_config
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.embedder import create_embedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.storage.sqlite_store import SQLiteStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local study task via Group B Agent or Group A RAG.")
    parser.add_argument("--query", type=str, required=True, help="Task or question in Chinese or mixed Chinese/English.")
    parser.add_argument("--mode", choices=["agent", "rag"], default="agent", help="Execution mode: agent (Group B) or rag (Group A).")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--model", type=str, default=None, help="Override local model name (e.g., qwen3:4b).")
    parser.add_argument("--doc-id", action="append", default=None, help="Restrict retrieval to specific doc_id(s).")
    parser.add_argument("--top-k", type=int, default=None, help="Override top_k.")
    parser.add_argument("--no-export", action="store_true", help="Disable Markdown file export in agent mode.")
    parser.add_argument(
        "--inject-transient-fault",
        action="store_true",
        help="Inject a 1-time transient_timeout on search_documents to verify bounded retry recovery.",
    )
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(args.config, project_root=project_root)
    if args.top_k is not None:
        cfg.retrieval.top_k = args.top_k
        cfg.agent.default_top_k = args.top_k

    store = SQLiteStore(cfg.resolve_path(cfg.paths.db_path))
    embedder = create_embedder(cfg.embedding)
    index = VectorIndex(cfg.resolve_path(cfg.paths.index_dir), model_id=embedder.model_id)
    retriever = Retriever(cfg, store, index, embedder)
    model = OllamaAdapter(cfg.local_model, model_name_override=args.model)

    try:
        if args.mode == "rag":
            rag = PlainRAGPipeline(cfg, store, retriever, model)
            response = rag.answer(args.query, doc_ids=args.doc_id, top_k=args.top_k)
            if args.json:
                print(response.model_dump_json(indent=2))
                return
            print(f"=== Group A Plain RAG ({response.model_id}) ===")
            print(f"Task ID : {response.task_id}")
            print(f"Latency : {response.latency_ms:.0f} ms | Insufficient={response.insufficient_evidence} | Truncated={response.truncated}")
            print("\n--- 回答 ---")
            print(response.answer)
            if response.evidence:
                print("\n--- 可定位引用证据 ---")
                for i, ev in enumerate(response.evidence, start=1):
                    snippet = ev.quote.replace("\n", " ")[:220]
                    print(f"[{i}] {ev.chunk_id} | {ev.doc_title} | {ev.location} | score={ev.score:.3f}")
                    print(f"    原文片段：{snippet}...")
            return

        agent = LocalStudyAgent(cfg, store, retriever, model)
        fault = (
            {"tool": "search_documents", "fail_times": 1, "error_type": "transient_timeout"}
            if args.inject_transient_fault
            else None
        )
        resp = agent.run(
            args.query,
            doc_ids=args.doc_id,
            export=not args.no_export,
            fault_injection=fault,
        )
    finally:
        if cfg.embedding.unload_after_embed:
            embedder.unload()

    if args.json:
        print(resp.model_dump_json(indent=2))
        return

    print(f"=== Group B Local Agent ({resp.model_id}) ===")
    print(f"Task ID : {resp.task_id} | Type: {resp.task_type} | Status: {resp.status}")
    print(
        f"Latency : {resp.latency_ms:.0f} ms | ModelCalls={resp.model_calls} | "
        f"ToolCalls={resp.tool_calls_valid}/{resp.tool_calls} | Retries={resp.retry_count} | Repairs={resp.repair_count} | "
        f"CloudCalls={resp.cloud_calls} | Cost=¥{resp.cost_cny:.2f}"
    )
    print(f"States  : {' -> '.join(resp.state_trace)}")
    print("\n--- 执行步骤 ---")
    for s in resp.steps:
        detail = s.result_summary or s.error or ""
        print(f"  [{s.step_index}] {s.tool_name} ({s.status}): {detail}")
    print("\n--- 执行结果 ---")
    print(resp.answer)
    if resp.evidence:
        print("\n--- 可定位引用证据 ---")
        for i, ev in enumerate(resp.evidence, start=1):
            snippet = ev.quote.replace("\n", " ")[:180]
            print(f"[{i}] {ev.chunk_id} | {ev.doc_title} | {ev.location} | score={ev.score:.3f}")
            print(f"    原文片段：{snippet}...")
    if resp.export_artifact:
        print(f"\n--- 已导出 Markdown ---\n{resp.export_artifact.path} ({resp.export_artifact.size_bytes} bytes)")
    if resp.failure_reason:
        print(f"\n[失败原因] {resp.failure_reason}")


if __name__ == "__main__":
    main()

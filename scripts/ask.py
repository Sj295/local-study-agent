"""CLI: single-request local model & Group A Plain RAG query with traceable citations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from local_study_agent.agent.rag import PlainRAGPipeline
from local_study_agent.config import load_config
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.embedder import create_embedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.storage.sqlite_store import SQLiteStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a single question via Group A Plain RAG.")
    parser.add_argument("--query", type=str, required=True, help="Question in Chinese or mixed Chinese/English.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--model", type=str, default=None, help="Override local model name (e.g., qwen3:4b).")
    parser.add_argument("--doc-id", action="append", default=None, help="Restrict retrieval to specific doc_id(s).")
    parser.add_argument("--top-k", type=int, default=None, help="Override top_k.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(args.config, project_root=project_root)

    store = SQLiteStore(cfg.resolve_path(cfg.paths.db_path))
    embedder = create_embedder(cfg.embedding)
    index = VectorIndex(cfg.resolve_path(cfg.paths.index_dir), model_id=embedder.model_id)
    retriever = Retriever(cfg, store, index, embedder)
    model = OllamaAdapter(cfg.local_model, model_name_override=args.model)
    rag = PlainRAGPipeline(cfg, store, retriever, model)

    try:
        response = rag.answer(args.query, doc_ids=args.doc_id, top_k=args.top_k)
    finally:
        if cfg.embedding.unload_after_embed:
            embedder.unload()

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
    elif response.missing_info:
        print(f"\n--- 缺失信息说明 ---\n{response.missing_info}")
    if response.invalid_citations:
        print(f"\n[警告] 检测到无效引用 ID：{response.invalid_citations}")


if __name__ == "__main__":
    main()

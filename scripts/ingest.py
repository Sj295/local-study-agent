"""CLI: ingest PDF/MD/TXT course documents into SQLite and persistent NumPy vector index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from local_study_agent.config import load_config
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.retrieval.embedder import create_embedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.storage.sqlite_store import SQLiteStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDF/MD/TXT study materials.")
    parser.add_argument("--input", type=Path, required=True, help="File or directory to ingest.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--reset", action="store_true", help="Clear existing database and index before ingesting.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(args.config, project_root=project_root)

    db_path = cfg.resolve_path(cfg.paths.db_path)
    idx_dir = cfg.resolve_path(cfg.paths.index_dir)

    if args.reset:
        if db_path.exists():
            db_path.unlink()
        VectorIndex(idx_dir).clear()

    store = SQLiteStore(db_path)
    embedder = create_embedder(cfg.embedding)
    index = VectorIndex(idx_dir, model_id=embedder.model_id)
    pipeline = IngestionPipeline(cfg, store, index, embedder)

    input_path = args.input if args.input.is_absolute() else (project_root / args.input).resolve()
    results = pipeline.ingest_path(input_path)

    summary = {
        "input": str(input_path),
        "imported": sum(1 for r in results if r.status == "imported"),
        "skipped_duplicate": sum(1 for r in results if r.status == "skipped_duplicate"),
        "errors": sum(1 for r in results if r.status == "error"),
        "total_documents_in_store": len(store.list_documents()),
        "total_chunks_in_store": store.count_chunks(),
        "total_vectors_in_index": len(index),
        "details": [r.__dict__ for r in results],
    }

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    for r in results:
        if r.status == "imported":
            print(f"[IMPORTED] {r.doc_id} ({r.chunk_count} chunks) - {r.title}")
        elif r.status == "skipped_duplicate":
            print(f"[SKIPPED ] {r.doc_id} (duplicate hash) - {r.title}")
        else:
            print(f"[ERROR   ] {Path(r.path).name}: {r.error}")

    print(
        f"\nLibrary totals: {summary['total_documents_in_store']} docs, "
        f"{summary['total_chunks_in_store']} chunks, {summary['total_vectors_in_index']} vectors."
    )


if __name__ == "__main__":
    main()

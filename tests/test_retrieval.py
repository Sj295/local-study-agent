"""Tests for persistent NumPy vector index across restarts, scoping, and citation resolution."""

from __future__ import annotations

from pathlib import Path

from local_study_agent.config import load_config
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.retrieval.embedder import HashEmbedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.storage.sqlite_store import SQLiteStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_index_persists_and_reuses_across_restart(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml", project_root=PROJECT_ROOT, load_env=False)
    cfg.embedding.backend = "hash"
    db_path = tmp_path / "library.db"
    index_dir = tmp_path / "index"

    doc1 = tmp_path / "attention.md"
    doc1.write_text(
        "# 注意力机制\n\n缩放点积注意力计算 Q 与 K 转置的点积并除以根号 d_k，再通过 softmax 归一化权重。\n",
        encoding="utf-8",
    )
    doc2 = tmp_path / "rag.md"
    doc2.write_text(
        "# 检索增强生成\n\nRAG 将外部文档切分并向量化，检索最相关片段后注入提示词，提高事实可溯源性。\n",
        encoding="utf-8",
    )

    embedder = HashEmbedder()
    store1 = SQLiteStore(db_path)
    index1 = VectorIndex(index_dir, model_id=embedder.model_id)
    pipeline = IngestionPipeline(cfg, store1, index1, embedder)
    res1 = pipeline.ingest_file(doc1)
    res2 = pipeline.ingest_file(doc2)
    assert res1.status == "imported" and res2.status == "imported"
    saved_count = len(index1)
    assert saved_count >= 2

    # Simulate clean restart: brand new Store, VectorIndex, and Retriever instances
    store2 = SQLiteStore(db_path)
    index2 = VectorIndex(index_dir, model_id=embedder.model_id)
    assert len(index2) == saved_count

    retriever = Retriever(cfg, store2, index2, embedder)
    hits = retriever.search("缩放点积注意力 softmax 除以根号 d_k", top_k=2, log_event=False)
    assert len(hits) == 2
    assert hits[0].chunk.doc_id == res1.doc_id

    # Verify doc_ids scope filter restricts retrieval to doc2 only
    scoped = retriever.search("缩放点积注意力", doc_ids=[res2.doc_id], top_k=5, log_event=False)
    assert len(scoped) >= 1
    assert all(h.chunk.doc_id == res2.doc_id for h in scoped)

    # Verify read_chunks resolves stable citation IDs back to exact text
    chunk_id = hits[0].chunk.chunk_id
    resolved = retriever.read_chunks([chunk_id])
    assert len(resolved) == 1
    assert resolved[0].chunk_id == chunk_id
    assert "缩放点积注意力" in resolved[0].text

"""Retriever combining SQLiteStore, VectorIndex, and BaseEmbedder."""

from __future__ import annotations

import time
from typing import Sequence

from local_study_agent.config import AppConfig
from local_study_agent.retrieval.embedder import BaseEmbedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.schemas import Chunk, RetrievedChunk, RunEvent
from local_study_agent.storage.sqlite_store import SQLiteStore


class Retriever:
    """Cosine-similarity top-k chunk retriever with optional document scope filtering."""

    def __init__(
        self,
        config: AppConfig,
        store: SQLiteStore,
        index: VectorIndex,
        embedder: BaseEmbedder,
    ) -> None:
        self.config = config
        self.store = store
        self.index = index
        self.embedder = embedder

    def search(
        self,
        query: str,
        *,
        doc_ids: Sequence[str] | None = None,
        top_k: int | None = None,
        task_id: str = "",
        log_event: bool = True,
    ) -> list[RetrievedChunk]:
        t0 = time.monotonic()
        k = top_k or self.config.retrieval.top_k
        allowed_chunk_ids: set[str] | None = None
        if doc_ids:
            scoped_chunks = self.store.list_chunks(doc_ids=doc_ids)
            allowed_chunk_ids = {c.chunk_id for c in scoped_chunks}

        q_vec = self.embedder.embed_query(query)
        hits = self.index.search(q_vec, top_k=k, allowed_chunk_ids=allowed_chunk_ids)
        chunk_map = {c.chunk_id: c for c in self.store.get_chunks_by_ids([cid for cid, _ in hits])}

        results: list[RetrievedChunk] = []
        for cid, score in hits:
            chunk = chunk_map.get(cid)
            if chunk is not None:
                results.append(RetrievedChunk(chunk=chunk, score=score))

        if log_event:
            self.store.log_event(
                RunEvent(
                    task_id=task_id,
                    stage="retrieve",
                    model_id=self.embedder.model_id,
                    tool_name="search_documents",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    metadata={
                        "query": query[:120],
                        "top_k": k,
                        "hits": len(results),
                        "top_score": round(results[0].score, 4) if results else 0.0,
                        "doc_filter_count": len(doc_ids) if doc_ids else 0,
                    },
                )
            )
        return results

    def read_chunks(self, chunk_ids: list[str]) -> list[Chunk]:
        return self.store.get_chunks_by_ids(chunk_ids)

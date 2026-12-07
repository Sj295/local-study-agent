"""Baseline Group A: single-pass plain RAG (retrieve -> grounded generation -> citation validation).

Note: This is intentionally a single-shot RAG baseline for PR1, NOT the multi-step
tool-executing Agent planned for PR2.
"""

from __future__ import annotations

import time
from typing import Sequence

from local_study_agent.config import AppConfig
from local_study_agent.models.base import ModelAdapter
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.schemas import (
    Evidence,
    GroundedAnswerPayload,
    RAGResponse,
    RetrievedChunk,
    RunEvent,
    Task,
)
from local_study_agent.storage.sqlite_store import SQLiteStore


def _build_rag_prompt(
    query: str,
    retrieved: list[RetrievedChunk],
    *,
    max_chunk_chars: int,
) -> str:
    evidence_blocks: list[str] = []
    valid_ids: list[str] = []
    for idx, item in enumerate(retrieved, start=1):
        c = item.chunk
        valid_ids.append(c.chunk_id)
        snippet = c.text[:max_chunk_chars]
        evidence_blocks.append(
            f"[证据{idx}] chunk_id={c.chunk_id} | 文档={c.doc_title} | 位置={c.location} | 相似度={item.score:.3f}\n"
            f"{snippet}"
        )
    joined_evidence = "\n\n".join(evidence_blocks)
    return (
        f"问题：{query}\n\n"
        f"可用 chunk_id 列表：{valid_ids}\n\n"
        f"检索到的课程资料片段：\n{joined_evidence}\n\n"
        "请严格按照以下规则输出 JSON：\n"
        "1. 仅使用上述证据片段作答，严禁编造资料未提及的事实、数字或公式。\n"
        "2. 在 answer 中给出清晰、简洁的中文回答，并在关键结论后用 [chunk_id] 标注对应来源。\n"
        "3. cited_chunk_ids 只能从上方“可用 chunk_id 列表”中选取实际支持回答的编号。\n"
        "4. 若上述证据不足以回答问题（或与问题核心主题无关），必须将 insufficient_evidence 设为 true，"
        "在 answer 中明确写明“资料不足”，并在 missing_info 中说明缺失的信息，同时不要强行编造结论。"
    )


class PlainRAGPipeline:
    """Group A baseline: single-retrieval, single-generation RAG with traceable citations."""

    def __init__(
        self,
        config: AppConfig,
        store: SQLiteStore,
        retriever: Retriever,
        model: ModelAdapter,
    ) -> None:
        self.config = config
        self.store = store
        self.retriever = retriever
        self.model = model

    def answer(
        self,
        query: str,
        *,
        doc_ids: Sequence[str] | None = None,
        top_k: int | None = None,
        persist_task: bool = True,
    ) -> RAGResponse:
        t0 = time.monotonic()
        task = Task(goal=query, doc_ids=list(doc_ids or []), status="running")
        if persist_task:
            self.store.save_task(task)

        k = top_k or self.config.retrieval.top_k
        retrieved = self.retriever.search(
            query,
            doc_ids=doc_ids,
            top_k=k,
            task_id=task.task_id,
            log_event=persist_task,
        )
        selected = retrieved[: self.config.rag.max_context_chunks]

        # Pre-generation insufficient-evidence guard
        if not selected or selected[0].score < self.config.retrieval.min_score_threshold:
            missing = (
                "知识库中尚未导入任何课程资料。"
                if not selected
                else f"最高检索相似度仅 {selected[0].score:.3f}，低于阈值 {self.config.retrieval.min_score_threshold:.2f}，未检索到足够相关的课程片段。"
            )
            task.status = "insufficient_evidence"
            if persist_task:
                self.store.save_task(task)
            return RAGResponse(
                task_id=task.task_id,
                query=query,
                answer=f"资料不足，无法基于当前课程资料可靠回答该问题。{missing}",
                cited_chunk_ids=[],
                invalid_citations=[],
                insufficient_evidence=True,
                missing_info=missing,
                evidence=[],
                retrieved_chunks=selected,
                truncated=False,
                model_id=self.model.model_id,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                run_events=[],
            )

        prompt = _build_rag_prompt(
            query,
            selected,
            max_chunk_chars=self.config.rag.max_chunk_chars_in_prompt,
        )
        run_events: list[RunEvent] = []
        try:
            payload, gen_event = self.model.generate_result(
                prompt,
                schema_model=GroundedAnswerPayload,
                task_id=task.task_id,
                stage="rag_generate",
            )
            run_events.append(gen_event)
            if persist_task:
                self.store.log_event(gen_event)
        except Exception as exc:
            err_event = RunEvent(
                task_id=task.task_id,
                stage="rag_generate_error",
                model_id=self.model.model_id,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                error=str(exc),
            )
            run_events.append(err_event)
            if persist_task:
                self.store.log_event(err_event)
                task.status = "failed"
                self.store.save_task(task)
            return RAGResponse(
                task_id=task.task_id,
                query=query,
                answer=f"生成阶段失败：{exc}",
                cited_chunk_ids=[],
                invalid_citations=[],
                insufficient_evidence=True,
                missing_info=str(exc),
                evidence=[],
                retrieved_chunks=selected,
                truncated=False,
                model_id=self.model.model_id,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                run_events=run_events,
            )

        retrieved_by_id = {item.chunk.chunk_id: item for item in selected}
        valid_ids: list[str] = []
        invalid_ids: list[str] = []
        seen: set[str] = set()
        for cid in payload.cited_chunk_ids:
            clean_cid = cid.strip().strip("[]")
            if not clean_cid or clean_cid in seen:
                continue
            seen.add(clean_cid)
            if clean_cid in retrieved_by_id:
                valid_ids.append(clean_cid)
            else:
                invalid_ids.append(clean_cid)

        evidence: list[Evidence] = []
        for cid in valid_ids:
            rc = retrieved_by_id[cid]
            evidence.append(
                Evidence(
                    chunk_id=rc.chunk.chunk_id,
                    doc_id=rc.chunk.doc_id,
                    doc_title=rc.chunk.doc_title,
                    location=rc.chunk.location,
                    quote=rc.chunk.text,
                    score=rc.score,
                )
            )

        truncated = gen_event.done_reason == "length"
        insufficient = payload.insufficient_evidence or (
            self.config.rag.require_citations and not valid_ids and "资料不足" in payload.answer
        )
        task.status = "insufficient_evidence" if insufficient else "completed"
        if persist_task:
            self.store.save_task(task)

        return RAGResponse(
            task_id=task.task_id,
            query=query,
            answer=payload.answer,
            cited_chunk_ids=valid_ids,
            invalid_citations=invalid_ids,
            insufficient_evidence=insufficient,
            missing_info=payload.missing_info,
            evidence=evidence,
            retrieved_chunks=selected,
            truncated=truncated,
            model_id=self.model.model_id,
            latency_ms=(time.monotonic() - t0) * 1000.0,
            run_events=run_events,
        )

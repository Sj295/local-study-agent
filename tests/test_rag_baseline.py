"""Tests for Group A Plain RAG pipeline: citations, invalid-ID detection, refusal, truncation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from local_study_agent.agent.rag import PlainRAGPipeline
from local_study_agent.config import load_config
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.models.base import ModelAdapter
from local_study_agent.retrieval.embedder import HashEmbedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.schemas import (
    GroundedAnswerPayload,
    RunEvent,
    StructuredPlan,
    ToolSelection,
)
from local_study_agent.storage.sqlite_store import SQLiteStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TModel = TypeVar("TModel", bound=BaseModel)


class MockModelAdapter(ModelAdapter):
    def __init__(self, payload_factory, *, done_reason: str = "stop") -> None:
        self.model_id = "mock-local-8b"
        self._payload_factory = payload_factory
        self._done_reason = done_reason

    def generate_plan(self, goal: str, *, available_tools: list[str], context_hint: str = "", task_id: str = ""):
        plan = StructuredPlan(
            goal_summary=goal,
            steps=[{"step_index": 1, "action": "检索资料", "tool_name": available_tools[0]}],
        )
        return plan, RunEvent(task_id=task_id, stage="generate_plan", model_id=self.model_id, done_reason="stop")

    def select_tool(self, instruction: str, *, tools: list[dict[str, Any]], system_prompt=None, task_id: str = ""):
        sel = ToolSelection(tool_name="search_documents", arguments={"query": "test", "top_k": 3}, done_reason="stop")
        return sel, RunEvent(task_id=task_id, stage="select_tool", model_id=self.model_id, done_reason="stop")

    def generate_result(
        self,
        prompt: str,
        *,
        schema_model: type[TModel],
        system_prompt=None,
        task_id: str = "",
        stage: str = "generate_result",
        num_predict=None,
    ):
        payload = self._payload_factory(prompt)
        ev = RunEvent(
            task_id=task_id,
            stage=stage,
            model_id=self.model_id,
            latency_ms=15.0,
            prompt_tokens=100,
            completion_tokens=40,
            done_reason=self._done_reason,
        )
        return payload, ev


def _setup_rag_env(tmp_path: Path):
    cfg = load_config("configs/default.yaml", project_root=PROJECT_ROOT, load_env=False)
    cfg.embedding.backend = "hash"
    cfg.retrieval.min_score_threshold = 0.05

    doc = tmp_path / "lora.md"
    doc.write_text(
        "# 参数高效微调\n\nLoRA 冻结原始预训练权重，通过旁路低秩矩阵 A 和 B 更新增量参数，推理时可合并以消除额外延迟。\n",
        encoding="utf-8",
    )
    store = SQLiteStore(tmp_path / "rag.db")
    embedder = HashEmbedder()
    index = VectorIndex(tmp_path / "index", model_id=embedder.model_id)
    IngestionPipeline(cfg, store, index, embedder).ingest_file(doc)
    retriever = Retriever(cfg, store, index, embedder)
    first_chunk_id = store.list_chunks()[0].chunk_id
    return cfg, store, retriever, first_chunk_id


def test_rag_valid_and_invalid_citation_detection(tmp_path: Path) -> None:
    cfg, store, retriever, cid = _setup_rag_env(tmp_path)

    adapter = MockModelAdapter(
        lambda _prompt: GroundedAnswerPayload(
            answer=f"LoRA 通过低秩矩阵更新增量参数 [{cid}]。",
            cited_chunk_ids=[cid, "fabricated_chunk__c9999"],
            insufficient_evidence=False,
        )
    )
    rag = PlainRAGPipeline(cfg, store, retriever, adapter)
    resp = rag.answer("LoRA 低秩矩阵如何冻结权重并更新增量参数？")

    assert resp.insufficient_evidence is False
    assert resp.cited_chunk_ids == [cid]
    assert resp.invalid_citations == ["fabricated_chunk__c9999"]
    assert len(resp.evidence) == 1
    assert resp.evidence[0].chunk_id == cid
    assert "LoRA" in resp.evidence[0].quote
    assert resp.truncated is False


def test_rag_low_score_triggers_insufficient_evidence(tmp_path: Path) -> None:
    cfg, store, retriever, _ = _setup_rag_env(tmp_path)
    cfg.retrieval.min_score_threshold = 0.999  # Force threshold trigger

    called = {"flag": False}

    def _should_not_run(_prompt):
        called["flag"] = True
        return GroundedAnswerPayload(answer="unexpected", cited_chunk_ids=[])

    rag = PlainRAGPipeline(cfg, store, retriever, MockModelAdapter(_should_not_run))
    resp = rag.answer("与资料完全无关的问题")

    assert called["flag"] is False
    assert resp.insufficient_evidence is True
    assert "资料不足" in resp.answer
    assert resp.evidence == []


def test_rag_detects_length_truncation(tmp_path: Path) -> None:
    cfg, store, retriever, cid = _setup_rag_env(tmp_path)
    adapter = MockModelAdapter(
        lambda _prompt: GroundedAnswerPayload(
            answer="部分截断回答...",
            cited_chunk_ids=[cid],
            insufficient_evidence=False,
        ),
        done_reason="length",
    )
    rag = PlainRAGPipeline(cfg, store, retriever, adapter)
    resp = rag.answer("LoRA 原理")
    assert resp.truncated is True

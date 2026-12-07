"""Offline unit tests for restricted tools, strict arg validation, path traversal guard, and fault injection."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_study_agent.config import load_config
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.retrieval.embedder import HashEmbedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.storage.sqlite_store import SQLiteStore
from local_study_agent.tools.executor import (
    FaultInjector,
    PathTraversalError,
    ToolExecutor,
    resolve_safe_export_path,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _build_tool_env(tmp_path: Path, fault_spec=None):
    cfg = load_config("configs/default.yaml", project_root=PROJECT_ROOT, load_env=False)
    cfg.embedding.backend = "hash"

    doc1 = tmp_path / "source_docs" / "attention.md"
    doc1.parent.mkdir(parents=True, exist_ok=True)
    doc1_content = "# 注意力机制\n\n缩放点积注意力将 Q 和 K 的点积除以根号 d_k 以稳定 softmax 梯度。多头注意力并行捕获不同子空间特征。\n"
    doc1.write_text(doc1_content, encoding="utf-8")

    store = SQLiteStore(tmp_path / "tools.db")
    embedder = HashEmbedder()
    index = VectorIndex(tmp_path / "index", model_id=embedder.model_id)
    IngestionPipeline(cfg, store, index, embedder).ingest_file(doc1)
    retriever = Retriever(cfg, store, index, embedder)
    export_dir = tmp_path / "runs" / "exports"
    executor = ToolExecutor(
        retriever=retriever,
        export_dir=export_dir,
        fault_injector=FaultInjector.from_spec(fault_spec),
    )
    chunks = store.list_chunks()
    return executor, export_dir, doc1, doc1_content, chunks


def test_disallowed_tool_rejected(tmp_path: Path) -> None:
    executor, *_ = _build_tool_env(tmp_path)
    res = executor.execute("run_shell_command", {"cmd": "rm -rf /"})
    assert res.ok is False
    assert "白名单" in (res.error or "")


def test_search_documents_invalid_arguments_rejected(tmp_path: Path) -> None:
    executor, *_ = _build_tool_env(tmp_path)

    for bad_args in (
        {"query": "   ", "top_k": 5},
        {"query": "注意力", "top_k": 0},
        {"query": "注意力", "top_k": 25},
        {"query": "注意力", "top_k": True},
        {"query": "注意力", "top_k": "5"},
        {"query": "注意力", "top_k": 3, "unexpected": 1},
    ):
        res = executor.execute("search_documents", bad_args)
        assert res.ok is False, f"Expected failure for {bad_args}"
        assert "参数校验失败" in (res.error or "")


def test_read_chunks_valid_and_missing_ids(tmp_path: Path) -> None:
    executor, _, _, _, chunks = _build_tool_env(tmp_path)
    real_id = chunks[0].chunk_id

    ok_res = executor.execute("read_chunks", {"chunk_ids": [real_id, "missing__c9999"]})
    assert ok_res.ok is True
    assert ok_res.data["found_chunk_ids"] == [real_id]
    assert ok_res.data["missing_chunk_ids"] == ["missing__c9999"]

    all_missing = executor.execute("read_chunks", {"chunk_ids": ["nonexistent__c0001"]})
    assert all_missing.ok is False
    assert "未找到" in (all_missing.error or "")

    empty_arg = executor.execute("read_chunks", {"chunk_ids": []})
    assert empty_arg.ok is False


@pytest.mark.parametrize(
    "bad_filename",
    [
        "../escape.md",
        "../../data/sample/attention.md",
        "/tmp/absolute_escape.md",
        "~/home_escape.md",
        "nested/sub.md",
        "win\\path.md",
        "evil\x00.md",
        "",
    ],
)
def test_export_markdown_blocks_path_traversal(tmp_path: Path, bad_filename: str) -> None:
    executor, export_dir, doc1, orig_content, _ = _build_tool_env(tmp_path)

    with pytest.raises(PathTraversalError):
        resolve_safe_export_path(export_dir, task_id="task_01", filename=bad_filename)

    res = executor.execute(
        "export_markdown",
        {"task_id": "task_01", "content": "# Malicious", "filename": bad_filename},
    )
    assert res.ok is False
    # Original source file must remain untouched
    assert doc1.read_text(encoding="utf-8") == orig_content
    assert not (tmp_path / "runs" / "escape.md").exists()


def test_export_markdown_safe_write(tmp_path: Path) -> None:
    executor, export_dir, doc1, orig_content, _ = _build_tool_env(tmp_path)
    res = executor.execute(
        "export_markdown",
        {"task_id": "task_safe123", "content": "# 学习成果\n\n带引用内容。\n"},
    )
    assert res.ok is True
    artifact = res.data["artifact"]
    written = Path(artifact.path)
    assert written.exists()
    assert written.resolve().is_relative_to(export_dir.resolve())
    assert "带引用内容" in written.read_text(encoding="utf-8")
    assert doc1.read_text(encoding="utf-8") == orig_content


def test_validate_result_catches_invalid_citation_and_count_mismatch(tmp_path: Path) -> None:
    executor, _, _, _, chunks = _build_tool_env(tmp_path)
    real_id = chunks[0].chunk_id
    doc_id = chunks[0].doc_id

    res = executor.execute(
        "validate_result",
        {
            "answer": "第 1 题...",
            "cited_chunk_ids": [real_id, "fake__c9999"],
            "available_chunk_ids": [real_id],
            "chunk_doc_map": {real_id: doc_id},
            "task_type": "quiz_generation",
            "expected_count": 3,
            "structured_output": {
                "title": "练习题",
                "items": [
                    {
                        "question_number": 1,
                        "question": "为什么要除以根号 d_k？",
                        "answer": "稳定 softmax 梯度",
                        "explanation": "防止点积方差过大",
                        "cited_chunk_ids": [real_id],
                    }
                ],
            },
        },
    )
    assert res.ok is True
    report = res.data["report"]
    assert report.passed is False
    assert report.invalid_citations == ["fake__c9999"]
    assert any("题目数量不符" in issue for issue in report.issues)
    assert any("无效引用" in issue for issue in report.issues)


def test_fault_injector_transient_recovers_on_retry(tmp_path: Path) -> None:
    executor, *_ = _build_tool_env(
        tmp_path,
        fault_spec={"tool": "search_documents", "fail_times": 1, "error_type": "transient_timeout"},
    )
    first = executor.execute("search_documents", {"query": "缩放点积注意力", "top_k": 3})
    assert first.ok is False
    assert first.retryable is True
    assert "transient_timeout" in (first.error or "")

    second = executor.execute("search_documents", {"query": "缩放点积注意力", "top_k": 3})
    assert second.ok is True
    assert len(second.data["hits"]) >= 1

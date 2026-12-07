"""Tests for PDF/MD/TXT ingestion: deduplication, PDF pages, scanned PDFs, empty docs, token guards."""

from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfWriter

from local_study_agent.config import load_config
from local_study_agent.ingest.chunker import chunk_document
from local_study_agent.ingest.parsers import (
    EmptyDocumentError,
    GarbledPDFEncodingError,
    ParsedDocument,
    ParsedSegment,
    ScannedPDFError,
    _garbled_script_ratio,
    parse_document,
)
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.retrieval.embedder import HashEmbedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.storage.sqlite_store import SQLiteStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_offline_pipeline(tmp_path: Path):
    cfg = load_config("configs/default.yaml", project_root=PROJECT_ROOT, load_env=False)
    cfg.embedding.backend = "hash"
    cfg.paths.db_path = str(tmp_path / "lib.db")
    cfg.paths.index_dir = str(tmp_path / "index")
    store = SQLiteStore(tmp_path / "lib.db")
    embedder = HashEmbedder()
    index = VectorIndex(tmp_path / "index", model_id=embedder.model_id)
    pipeline = IngestionPipeline(cfg, store, index, embedder)
    return cfg, store, index, pipeline


def test_duplicate_import_is_skipped(tmp_path: Path) -> None:
    _, store, index, pipeline = _make_offline_pipeline(tmp_path)
    md_file = tmp_path / "note_a.md"
    md_file.write_text("# 注意力机制\n\n缩放点积注意力通过除以根号 d_k 稳定 softmax 梯度。\n", encoding="utf-8")

    first = pipeline.ingest_file(md_file)
    assert first.status == "imported"
    assert first.chunk_count >= 1
    initial_chunks = store.count_chunks()
    initial_vecs = len(index)

    # Same path re-import
    second = pipeline.ingest_file(md_file)
    assert second.status == "skipped_duplicate"
    assert second.doc_id == first.doc_id

    # Byte-identical copy under different filename
    copy_file = tmp_path / "note_a_copy.md"
    copy_file.write_bytes(md_file.read_bytes())
    third = pipeline.ingest_file(copy_file)
    assert third.status == "skipped_duplicate"
    assert third.doc_id == first.doc_id

    assert len(store.list_documents()) == 1
    assert store.count_chunks() == initial_chunks
    assert len(index) == initial_vecs


def test_empty_documents_raise_clear_error(tmp_path: Path) -> None:
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n\n\t ", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        parse_document(empty_txt)

    empty_md = tmp_path / "empty.md"
    empty_md.write_text("", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        parse_document(empty_md)

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(EmptyDocumentError):
        parse_document(empty_pdf)


def test_scanned_pdf_is_explicitly_rejected(tmp_path: Path) -> None:
    scanned_pdf = tmp_path / "scanned_no_text.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.add_blank_page(width=595, height=842)
    with scanned_pdf.open("wb") as f:
        writer.write(f)

    with pytest.raises(ScannedPDFError, match="扫描件"):
        parse_document(scanned_pdf)

    # Pipeline should record error cleanly instead of silently succeeding
    _, store, _, pipeline = _make_offline_pipeline(tmp_path)
    res = pipeline.ingest_file(scanned_pdf)
    assert res.status == "error"
    assert "扫描件" in (res.error or "")
    assert len(store.list_documents()) == 0


def test_real_pdf_page_number_localization() -> None:
    sample_pdf = PROJECT_ROOT / "data" / "sample" / "llm_fund_ch04_transformer.pdf"
    assert sample_pdf.exists(), "Sample PDF should exist in data/sample/"
    parsed = parse_document(sample_pdf)

    assert parsed.file_format == "pdf"
    assert parsed.page_count is not None and parsed.page_count == 22
    assert parsed.char_count > 10000
    assert "Transformer" in parsed.segments[0].text
    assert all(seg.page_number is not None and seg.page_number >= 1 for seg in parsed.segments)

    chunks = chunk_document(parsed, doc_id="llm_fund_ch04_transformer", max_chunk_tokens=480)
    assert len(chunks) > 20
    assert all(c.page_number is not None and f"第{c.page_number}页" in c.location for c in chunks)


def test_garbled_pdf_encoding_detector() -> None:
    clean_zh = "缩放点积注意力机制通过除以根号 d_k 防止 softmax 饱和。"
    garbled = "࡟෬ᄹ఼ളӮᄝݚਈ࿞਀ඔऌބଆ྘ҕඔ֥චᇗቔႨ༯նე࿽ଆ྘ᅚൕ"
    assert _garbled_script_ratio(clean_zh) == 0.0
    assert _garbled_script_ratio(garbled) > 0.80
    assert issubclass(GarbledPDFEncodingError, Exception)


def test_long_text_respects_token_limit_without_silent_truncation() -> None:
    # Construct a long continuous passage (> 2000 chars) and verify strict token bound
    sentence = "自注意力机制通过查询向量与键向量的缩放点积来动态分配不同词元之间的语义权重。"
    long_text = "".join(f"[句{i}]{sentence}" for i in range(60))

    parsed = ParsedDocument(
        title="长文本测试",
        file_format="txt",
        segments=[ParsedSegment(text=long_text, section="测试章节", paragraph_index=1)],
        char_count=len(long_text),
    )

    # Use strict 1-char-per-token counter to test token guard deterministically
    chunks = chunk_document(
        parsed,
        doc_id="long_doc",
        chunk_size_chars=400,
        chunk_overlap_chars=50,
        max_chunk_tokens=200,
        token_counter=lambda s: len(s),
    )
    assert len(chunks) >= 10
    assert all(c.token_count is not None and c.token_count <= 200 for c in chunks)
    # Verify earliest and latest sentences are preserved (no silent tail drop)
    joined = "\n".join(c.text for c in chunks)
    assert "[句0]" in joined
    assert "[句59]" in joined


def test_markdown_heading_and_paragraph_location(tmp_path: Path) -> None:
    md_path = tmp_path / "transformer.md"
    md_path.write_text(
        "# Transformer 讲义\n\n## 自注意力\n\n第一段解释 QKV 计算。\n\n## 多头注意力\n\n第二段解释多子空间拼接。\n",
        encoding="utf-8",
    )
    parsed = parse_document(md_path)
    chunks = chunk_document(parsed, doc_id="tf_doc")
    locations = [c.location for c in chunks]
    assert any("自注意力" in loc for loc in locations)
    assert any("多头注意力" in loc for loc in locations)

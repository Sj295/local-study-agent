"""End-to-end document ingestion pipeline with SHA-256 deduplication and manifest metadata."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from local_study_agent.config import AppConfig
from local_study_agent.ingest.chunker import chunk_document
from local_study_agent.ingest.parsers import IngestError, parse_document
from local_study_agent.retrieval.embedder import BaseEmbedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.schemas import Document, RunEvent
from local_study_agent.storage.sqlite_store import SQLiteStore

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt"}


@dataclass
class IngestFileResult:
    path: str
    status: str  # "imported", "skipped_duplicate", "error"
    doc_id: str | None = None
    title: str = ""
    chunk_count: int = 0
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _slugify(stem: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff]+", "_", stem).strip("_").lower()
    return (slug[:40] or "doc")


def load_manifest_lookup(project_root: Path) -> dict[str, dict[str, Any]]:
    """Load optional metadata from data/manifests/*.json keyed by sha256 and filename."""
    lookup: dict[str, dict[str, Any]] = {}
    manifests_dir = project_root / "data" / "manifests"
    if not manifests_dir.exists():
        return lookup
    for manifest_file in sorted(manifests_dir.glob("*.json")):
        try:
            payload = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        for entry in payload.get("documents", []):
            if sha := entry.get("sha256"):
                lookup[sha] = entry
            if fname := entry.get("filename"):
                lookup.setdefault(fname, entry)
    return lookup


def collect_input_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.exists():
        raise FileNotFoundError(f"输入路径不存在：{input_path}")
    files = [
        p
        for p in sorted(input_path.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith(".")
    ]
    return files


class IngestionPipeline:
    """Ingests PDF/MD/TXT documents into SQLiteStore and persistent NumPy VectorIndex."""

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
        self._manifest_lookup = load_manifest_lookup(Path(config.project_root))

    def ingest_file(
        self,
        path: Path,
        *,
        source: str | None = None,
        license_name: str | None = None,
        title_override: str | None = None,
    ) -> IngestFileResult:
        t0 = time.monotonic()
        path = path.resolve()
        if not path.exists():
            return IngestFileResult(path=str(path), status="error", error=f"文件不存在：{path}")

        file_hash = sha256_file(path)
        existing = self.store.get_document_by_hash(file_hash)
        if existing is not None:
            return IngestFileResult(
                path=str(path),
                status="skipped_duplicate",
                doc_id=existing.doc_id,
                title=existing.title,
                chunk_count=existing.chunk_count,
                warnings=[f"文件哈希重复，已跳过：{existing.doc_id}"],
            )

        manifest_meta = self._manifest_lookup.get(file_hash) or self._manifest_lookup.get(path.name) or {}

        try:
            parsed = parse_document(
                path,
                min_pdf_chars_per_page=self.config.ingest.min_pdf_chars_per_page,
                min_chunk_chars=self.config.ingest.min_chunk_chars,
            )
        except IngestError as exc:
            self.store.log_event(
                RunEvent(
                    stage="ingest_error",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    error=str(exc),
                    metadata={"path": str(path)},
                )
            )
            return IngestFileResult(path=str(path), status="error", error=str(exc))

        doc_id = manifest_meta.get("doc_key") or f"{_slugify(path.stem)}_{file_hash[:8]}"
        if self.store.get_document(doc_id) is not None:
            doc_id = f"{doc_id}_{file_hash[:8]}"

        doc_title = title_override or manifest_meta.get("title") or parsed.title
        doc_source = source or manifest_meta.get("source_repo") or "local_upload"
        doc_license = license_name or manifest_meta.get("license") or "local_user_provided"

        chunks = chunk_document(
            parsed,
            doc_id=doc_id,
            doc_title=doc_title,
            chunk_size_chars=self.config.ingest.chunk_size_chars,
            chunk_overlap_chars=self.config.ingest.chunk_overlap_chars,
            min_chunk_chars=self.config.ingest.min_chunk_chars,
            max_chunk_tokens=self.config.ingest.max_chunk_tokens,
            token_counter=self.embedder.count_tokens,
        )

        if not chunks:
            err = f"文档分块后为空：{path.name}"
            return IngestFileResult(path=str(path), status="error", error=err)

        vectors = self.embedder.embed_documents([c.text for c in chunks])
        doc = Document(
            doc_id=doc_id,
            title=doc_title,
            file_hash=file_hash,
            source=doc_source,
            license=doc_license,
            file_format=parsed.file_format,
            source_path=str(path),
            page_count=parsed.page_count,
            char_count=parsed.char_count,
            chunk_count=len(chunks),
            metadata={
                "topic": manifest_meta.get("topic", ""),
                "source_url": manifest_meta.get("source_url", ""),
                "attribution": manifest_meta.get("attribution", ""),
                "warnings": parsed.warnings,
            },
        )
        self.store.save_document_and_chunks(doc, chunks)
        self.index.add([c.chunk_id for c in chunks], vectors)
        self.index.save()

        self.store.log_event(
            RunEvent(
                stage="ingest",
                model_id=self.embedder.model_id,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                metadata={
                    "doc_id": doc_id,
                    "filename": path.name,
                    "chunk_count": len(chunks),
                    "file_format": parsed.file_format,
                },
            )
        )
        return IngestFileResult(
            path=str(path),
            status="imported",
            doc_id=doc_id,
            title=doc_title,
            chunk_count=len(chunks),
            warnings=parsed.warnings,
        )

    def ingest_path(self, input_path: Path) -> list[IngestFileResult]:
        files = collect_input_files(input_path)
        results: list[IngestFileResult] = []
        try:
            for file_path in files:
                results.append(self.ingest_file(file_path))
        finally:
            if self.config.embedding.unload_after_embed:
                self.embedder.unload()
        return results

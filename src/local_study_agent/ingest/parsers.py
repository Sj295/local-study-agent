"""Document parsers for text-based PDF, Markdown, and plain text files."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.ERROR)


class IngestError(Exception):
    """Base error raised when a document cannot be parsed."""


class UnsupportedFormatError(IngestError):
    """Raised for unsupported file extensions."""


class EmptyDocumentError(IngestError):
    """Raised when a document contains no usable text."""


class ScannedPDFError(IngestError):
    """Raised when a PDF appears to be scanned/image-only with no extractable text."""


class GarbledPDFEncodingError(IngestError):
    """Raised when a PDF lacks proper ToUnicode CMap tables and extracts garbled scripts."""


@dataclass
class ParsedSegment:
    """An atomic structural unit (PDF page or Markdown/TXT paragraph) with location metadata."""

    text: str
    section: str = ""
    page_number: int | None = None
    paragraph_index: int = 0

    @property
    def location(self) -> str:
        if self.page_number is not None:
            if self.section:
                return f"第{self.page_number}页 · {self.section}"
            return f"第{self.page_number}页"
        if self.section:
            return f"{self.section} (段落{self.paragraph_index})"
        return f"段落{self.paragraph_index}"


@dataclass
class ParsedDocument:
    title: str
    file_format: Literal["pdf", "md", "txt"]
    segments: list[ParsedSegment] = field(default_factory=list)
    page_count: int | None = None
    char_count: int = 0
    warnings: list[str] = field(default_factory=list)


_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


def clean_text(text: str) -> str:
    """Normalize whitespace and strip non-text markdown/HTML image noise."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = _MD_IMAGE_RE.sub("", text)
    text = _HTML_IMG_RE.sub("", text)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()
    return cleaned


def _garbled_script_ratio(text: str) -> float:
    """Detect missing ToUnicode CMap gibberish (e.g. legacy CJK Type1 fonts mapped to exotic blocks)."""
    non_ws = re.sub(r"\s+", "", text)
    if not non_ws:
        return 0.0
    suspicious = 0
    for ch in non_ws:
        cp = ord(ch)
        if (0x0590 <= cp <= 0x1CFF) or (0xE000 <= cp <= 0xF8FF) or cp == 0xFFFD:
            suspicious += 1
    return suspicious / len(non_ws)


def parse_pdf(path: Path, *, min_chars_per_page: int = 25, min_total_chars: int = 40) -> ParsedDocument:
    """Parse a text-based PDF page-by-page; reject scanned/image-only PDFs explicitly."""
    if path.stat().st_size == 0:
        raise EmptyDocumentError(f"空文件，无法导入：{path.name}")

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise IngestError(f"PDF 解析失败（{path.name}）：{exc}") from exc

    page_count = len(reader.pages)
    if page_count == 0:
        raise EmptyDocumentError(f"PDF 不包含任何页面：{path.name}")

    segments: list[ParsedSegment] = []
    warnings: list[str] = []
    total_non_ws = 0
    low_text_pages = 0

    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            warnings.append(f"第{idx}页文本提取失败：{exc}")
            raw_text = ""

        cleaned = clean_text(raw_text)
        non_ws_len = len(re.sub(r"\s+", "", cleaned))
        total_non_ws += non_ws_len
        if non_ws_len < min_chars_per_page:
            low_text_pages += 1
        if cleaned:
            segments.append(
                ParsedSegment(
                    text=cleaned,
                    section="",
                    page_number=idx,
                    paragraph_index=idx,
                )
            )

    avg_chars_per_page = total_non_ws / max(page_count, 1)
    if total_non_ws < min_total_chars or avg_chars_per_page < min_chars_per_page:
        raise ScannedPDFError(
            f"检测到疑似扫描件或无文本层 PDF（{path.name}，共 {page_count} 页，"
            f"平均每页仅提取 {avg_chars_per_page:.1f} 个非空白字符）。"
            "当前版本（PR1）不支持扫描件 OCR，请转换为文本型 PDF/Markdown/TXT 后导入。"
        )

    combined_text = "\n".join(s.text for s in segments)
    garbled_ratio = _garbled_script_ratio(combined_text)
    if garbled_ratio > 0.20:
        raise GarbledPDFEncodingError(
            f"检测到 PDF 字体编码映射异常（{path.name}，异常字符占比 {garbled_ratio:.1%}），"
            "常见于缺少 ToUnicode CMap 的旧版 CJK LaTeX PDF。请更换为支持 Unicode 文本提取的 PDF/Markdown/TXT。"
        )

    if low_text_pages > 0:
        warnings.append(f"有 {low_text_pages}/{page_count} 页文本较少（可能包含纯图表或封面页）。")

    meta_title = ""
    if reader.metadata and getattr(reader.metadata, "title", None):
        meta_title = str(reader.metadata.title).strip()
    title = meta_title if meta_title and len(meta_title) >= 2 else path.stem

    return ParsedDocument(
        title=title,
        file_format="pdf",
        segments=segments,
        page_count=page_count,
        char_count=sum(len(s.text) for s in segments),
        warnings=warnings,
    )


def parse_markdown(path: Path) -> ParsedDocument:
    """Parse a Markdown file preserving heading hierarchy and paragraph indices."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        raise EmptyDocumentError(f"空 Markdown 文档，无法导入：{path.name}")

    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    heading_stack: list[tuple[int, str]] = []
    doc_title = path.stem
    segments: list[ParsedSegment] = []
    buffer: list[str] = []
    in_code_block = False
    para_idx = 0

    def flush_buffer() -> None:
        nonlocal para_idx
        if not buffer:
            return
        text = clean_text("\n".join(buffer))
        buffer.clear()
        if not text:
            return
        para_idx += 1
        section = " > ".join(h for _, h in heading_stack)
        segments.append(
            ParsedSegment(
                text=text,
                section=section,
                page_number=None,
                paragraph_index=para_idx,
            )
        )

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            buffer.append(line)
            continue

        if not in_code_block:
            match = _HEADING_RE.match(stripped)
            if match:
                flush_buffer()
                level = len(match.group(1))
                heading_text = clean_text(match.group(2))
                if heading_text:
                    if level == 1 and doc_title == path.stem:
                        doc_title = heading_text
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, heading_text))
                continue

            if not stripped:
                flush_buffer()
                continue

        buffer.append(line)

    flush_buffer()

    if not segments:
        raise EmptyDocumentError(f"Markdown 文档清理后无有效文本：{path.name}")

    return ParsedDocument(
        title=doc_title,
        file_format="md",
        segments=segments,
        page_count=None,
        char_count=sum(len(s.text) for s in segments),
    )


def parse_txt(path: Path) -> ParsedDocument:
    """Parse a plain-text file split by blank lines, tracking section headers if present."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        raise EmptyDocumentError(f"空文本文档，无法导入：{path.name}")

    blocks = re.split(r"\n\s*\n+", raw.replace("\r\n", "\n").replace("\r", "\n"))
    segments: list[ParsedSegment] = []
    current_section = ""
    doc_title = path.stem
    para_idx = 0

    section_re = re.compile(r"^(第[一二三四五六七八九十0-9]+[章节讲部分]|[一二三四五六七八九十]+、|Chapter\s+\d+)")

    for i, block in enumerate(blocks):
        cleaned = clean_text(block)
        if not cleaned:
            continue
        first_line = cleaned.split("\n", 1)[0].strip()
        if i == 0 and len(first_line) <= 60:
            doc_title = first_line
        if section_re.match(first_line) and len(first_line) <= 60:
            current_section = first_line
        para_idx += 1
        segments.append(
            ParsedSegment(
                text=cleaned,
                section=current_section,
                page_number=None,
                paragraph_index=para_idx,
            )
        )

    if not segments:
        raise EmptyDocumentError(f"文本文档清理后无有效内容：{path.name}")

    return ParsedDocument(
        title=doc_title,
        file_format="txt",
        segments=segments,
        page_count=None,
        char_count=sum(len(s.text) for s in segments),
    )


def parse_document(
    path: Path,
    *,
    min_pdf_chars_per_page: int = 25,
    min_chunk_chars: int = 40,
) -> ParsedDocument:
    """Dispatch parser by file suffix."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(
            path,
            min_chars_per_page=min_pdf_chars_per_page,
            min_total_chars=min_chunk_chars,
        )
    if suffix in {".md", ".markdown"}:
        return parse_markdown(path)
    if suffix == ".txt":
        return parse_txt(path)
    raise UnsupportedFormatError(f"不支持的文件格式：{path.suffix}（仅支持 PDF/MD/TXT）")

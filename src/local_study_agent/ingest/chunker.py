"""Structure-aware text chunker with embedding tokenizer length guard."""

from __future__ import annotations

import hashlib
import re
from typing import Callable

from local_study_agent.ingest.parsers import ParsedDocument, ParsedSegment
from local_study_agent.schemas import Chunk

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n])")


def default_token_counter(text: str) -> int:
    """Conservative heuristic token count when no HuggingFace tokenizer is supplied."""
    # Chinese characters are typically ~1 token each; ASCII words ~1 token per 3-4 chars.
    cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_chars = len(text) - cjk_chars
    return cjk_chars + max(1, (other_chars + 2) // 3)


def _split_oversized_text(
    text: str,
    *,
    max_chars: int,
    overlap_chars: int,
    max_tokens: int,
    token_counter: Callable[[str], int],
) -> list[str]:
    """Split a long text piece along sentence boundaries so neither char nor token limit is exceeded."""
    text = text.strip()
    if not text:
        return []

    if len(text) <= max_chars and token_counter(text) <= max_tokens:
        return [text]

    sentences = [s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        # Hard split fallback if a single continuous span has no punctuation
        parts: list[str] = []
        step = max(1, min(max_chars, max_tokens) - overlap_chars)
        window = max(1, min(max_chars, max_tokens))
        start = 0
        while start < len(text):
            piece = text[start : start + window].strip()
            # Shrink further if tokenizer still exceeds max_tokens
            while len(piece) > 16 and token_counter(piece) > max_tokens:
                piece = piece[: max(16, int(len(piece) * 0.8))].strip()
            if piece:
                parts.append(piece)
            if start + len(piece) >= len(text):
                break
            advance = max(1, len(piece) - overlap_chars)
            start += advance
        return parts

    pieces: list[str] = []
    cur = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        candidate = f"{cur}\n{sent}".strip() if cur else sent
        if len(candidate) <= max_chars and token_counter(candidate) <= max_tokens:
            cur = candidate
        else:
            if cur:
                pieces.append(cur)
                tail = cur[-overlap_chars:].strip() if overlap_chars > 0 else ""
            else:
                tail = ""

            if len(sent) > max_chars or token_counter(sent) > max_tokens:
                sub_parts = _split_oversized_text(
                    sent,
                    max_chars=max_chars,
                    overlap_chars=overlap_chars,
                    max_tokens=max_tokens,
                    token_counter=token_counter,
                )
                if sub_parts:
                    pieces.extend(sub_parts[:-1])
                    cur = sub_parts[-1]
                else:
                    cur = ""
            else:
                seeded = f"{tail}\n{sent}".strip() if tail else sent
                if len(seeded) <= max_chars and token_counter(seeded) <= max_tokens:
                    cur = seeded
                else:
                    cur = sent
    if cur:
        pieces.append(cur)

    # Final safety verification: guarantee EVERY returned piece respects max_tokens
    verified: list[str] = []
    for p in pieces:
        if token_counter(p) <= max_tokens:
            verified.append(p)
        else:
            mid = len(p) // 2
            left = p[:mid].strip()
            right = p[max(0, mid - overlap_chars) :].strip()
            for side in (left, right):
                if side:
                    verified.extend(
                        _split_oversized_text(
                            side,
                            max_chars=max(64, max_chars // 2),
                            overlap_chars=min(overlap_chars, 30),
                            max_tokens=max_tokens,
                            token_counter=token_counter,
                        )
                    )
    return verified


def chunk_document(
    parsed: ParsedDocument,
    *,
    doc_id: str,
    doc_title: str | None = None,
    chunk_size_chars: int = 420,
    chunk_overlap_chars: int = 60,
    min_chunk_chars: int = 40,
    max_chunk_tokens: int = 480,
    token_counter: Callable[[str], int] | None = None,
) -> list[Chunk]:
    """Chunk parsed document segments preserving page/section boundaries and token limits."""
    counter = token_counter or default_token_counter
    title = doc_title or parsed.title

    raw_chunks: list[tuple[ParsedSegment, str]] = []
    acc_text = ""
    acc_anchor: ParsedSegment | None = None

    def flush_acc() -> None:
        nonlocal acc_text, acc_anchor
        if acc_anchor is not None and acc_text.strip():
            raw_chunks.append((acc_anchor, acc_text.strip()))
        acc_text = ""
        acc_anchor = None

    for seg in parsed.segments:
        seg_text = seg.text.strip()
        if not seg_text:
            continue

        # Break across page boundaries or heading/section boundaries so location stays accurate
        boundary_changed = (
            acc_anchor is not None
            and (acc_anchor.page_number != seg.page_number or acc_anchor.section != seg.section)
        )
        if boundary_changed:
            flush_acc()

        # If a single segment exceeds char or token budget, split it directly
        if len(seg_text) > chunk_size_chars or counter(seg_text) > max_chunk_tokens:
            flush_acc()
            parts = _split_oversized_text(
                seg_text,
                max_chars=chunk_size_chars,
                overlap_chars=chunk_overlap_chars,
                max_tokens=max_chunk_tokens,
                token_counter=counter,
            )
            for part in parts:
                raw_chunks.append((seg, part))
            continue

        candidate = f"{acc_text}\n\n{seg_text}".strip() if acc_text else seg_text
        if len(candidate) <= chunk_size_chars and counter(candidate) <= max_chunk_tokens:
            if acc_anchor is None:
                acc_anchor = seg
            acc_text = candidate
        else:
            prev_tail = acc_text[-chunk_overlap_chars:].strip() if (acc_text and chunk_overlap_chars > 0) else ""
            flush_acc()
            seeded = f"{prev_tail}\n\n{seg_text}".strip() if prev_tail else seg_text
            if len(seeded) <= chunk_size_chars and counter(seeded) <= max_chunk_tokens:
                acc_anchor = seg
                acc_text = seeded
            else:
                acc_anchor = seg
                acc_text = seg_text

    flush_acc()

    # Merge tiny trailing chunks within the same page/section if possible
    merged_chunks: list[tuple[ParsedSegment, str]] = []
    for seg, text in raw_chunks:
        if (
            merged_chunks
            and len(text) < min_chunk_chars
            and merged_chunks[-1][0].page_number == seg.page_number
            and merged_chunks[-1][0].section == seg.section
        ):
            prev_seg, prev_text = merged_chunks[-1]
            combined = f"{prev_text}\n\n{text}".strip()
            if counter(combined) <= max_chunk_tokens:
                merged_chunks[-1] = (prev_seg, combined)
                continue
        merged_chunks.append((seg, text))

    chunks: list[Chunk] = []
    for idx, (seg, text) in enumerate(merged_chunks):
        tok_count = counter(text)
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}__c{idx:04d}",
                doc_id=doc_id,
                doc_title=title,
                chunk_index=idx,
                location=seg.location,
                page_number=seg.page_number,
                section=seg.section,
                paragraph_index=seg.paragraph_index,
                text=text,
                char_count=len(text),
                token_count=tok_count,
                text_hash=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
            )
        )
    return chunks

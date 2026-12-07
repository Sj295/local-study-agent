"""Evaluation metric helpers for retrieval and Group A Plain RAG."""

from __future__ import annotations

import statistics
from typing import Sequence


def doc_recall_at_k(retrieved_doc_ids: Sequence[str], reference_doc_ids: Sequence[str], k: int) -> float | None:
    """Compute document-level Recall@k for tasks with non-empty reference_doc_ids."""
    refs = [d for d in reference_doc_ids if d]
    if not refs:
        return None
    top_docs = set(retrieved_doc_ids[:k])
    hits = sum(1 for d in refs if d in top_docs)
    return hits / len(refs)


def keyword_recall_at_k(retrieved_texts: Sequence[str], reference_keywords: Sequence[str], k: int) -> float | None:
    """Compute fraction of required evidence keywords present in top-k retrieved chunks."""
    kws = [kw.strip().lower() for kw in reference_keywords if kw.strip()]
    if not kws:
        return None
    joined = "\n".join(retrieved_texts[:k]).lower()
    hits = sum(1 for kw in kws if kw in joined)
    return hits / len(kws)


def citation_validity_rate(valid_citations: Sequence[str], invalid_citations: Sequence[str]) -> float | None:
    """Fraction of emitted citations that resolve to real retrieved chunks."""
    total = len(valid_citations) + len(invalid_citations)
    if total == 0:
        return None
    return len(valid_citations) / total


def percentile(values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile (0..100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def summarize_latencies(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "median_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    return {
        "count": len(values),
        "median_ms": round(float(statistics.median(values)), 2),
        "p95_ms": round(percentile(values, 95.0), 2),
        "mean_ms": round(float(statistics.mean(values)), 2),
    }

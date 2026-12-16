"""Citation-support checker (PR4 check_support) powered by local structured NLI judgment."""

from __future__ import annotations

import re
import time
from collections import Counter
from typing import Any, Callable, Sequence

from local_study_agent.config import SupportCheckConfig
from local_study_agent.models.base import ModelAdapter
from local_study_agent.schemas import (
    BatchSupportJudgePayload,
    Chunk,
    ClaimSupportResult,
    RunEvent,
    SupportCheckReport,
    SupportJudgePayload,
    SupportVerdict,
)

SUPPORT_CHECK_SYSTEM_PROMPT = (
    "你是严谨的学术引用支持性核验器（Citation Entailment Judge）。"
    "请仅依据下方提供的引用分块原文，判断给定“断言”是否被原文实质支持，严格输出 JSON，不要借助你的外部常识补全原文中缺失的内容。\n"
    "判定标准：\n"
    "1. supported：断言中的核心事实、定义、机制、公式与文档归因，都能在引用原文中找到明确依据或直接同义转述，无无据扩写、无归因错误、无事实矛盾。\n"
    "2. unsupported：只要出现以下任一情况即判为 unsupported：\n"
    "   (a) 断言包含原文完全未提及的关键概念、对比结论、适用场景或具体案例；\n"
    "   (b) 断言与原文事实/方向/公式相矛盾（例如将增加显存说成降低显存、公式丢失除号/指数变成错误算式）；\n"
    "   (c) 断言将某一讲义的内容错误归因于另一不相关的引用分块；\n"
    "   (d) 引用原文仅为标题、残句、函数签名或未给出答案的思考题，无法支撑断言所给出的解释或结论。\n"
    "3. uncertain：断言主干在原文中有明确部分依据，但夹带少量轻微概括或仅能从原文间接推断，尚不足以完全确认也不构成明显矛盾或无中生有。\n"
    "要求：reason 不超过 35 字，简明指出依据或缺失点；若 supported，evidence_quote 摘录原文一句关键短语，否则留空。"
)

SUPPORT_CHECK_USER_TEMPLATE = (
    "待核验断言：\n{claim}\n\n"
    "断言引用的分块原文：\n{evidence_text}\n\n"
    "请严格只基于上述原文输出 SupportJudgePayload JSON（verdict 只能为 supported / unsupported / uncertain）。"
)

BATCH_SUPPORT_CHECK_SYSTEM_PROMPT = (
    "你是严谨的学术引用支持性批量核验器（Citation Entailment Judge）。"
    "对每一条“断言及其引用原文”，严格只基于提供的原文判定 supported / unsupported / uncertain，绝不用外部记忆脑补。\n"
    "- supported：断言全部核心事实、公式与归因均被对应引用原文直接支撑；\n"
    "- unsupported：原文未提及关键概念/案例/对比结论、与原文事实/公式矛盾、归因错位，或原文仅为残句/函数签名/未解答习题；\n"
    "- uncertain：主干有部分依据但含轻微推断或原文表述不够直接。\n"
    "严格按 claim_index 顺序输出 BatchSupportJudgePayload JSON，每条 reason 不超过 30 字。"
)

_INLINE_CITE_RE = re.compile(r"\[(?:chunk_id[=:]\s*)?([a-zA-Z0-9_]+__c\d+)\]")
_STRIP_CITE_RE = re.compile(r"\[(?:chunk_id[=:]\s*)?[a-zA-Z0-9_]+__c\d+\]")


def _clean_cid(raw: str) -> str:
    return raw.strip().strip("[]").strip()


def get_support_prompt_templates() -> dict[str, str]:
    """Return exact prompt templates for deterministic PR4/PR5 config freezing."""
    return {
        "support_check_system_prompt": SUPPORT_CHECK_SYSTEM_PROMPT,
        "support_check_user_template": SUPPORT_CHECK_USER_TEMPLATE,
        "batch_support_check_system_prompt": BATCH_SUPPORT_CHECK_SYSTEM_PROMPT,
    }


def extract_key_claims(
    *,
    task_type: str,
    answer: str,
    structured_output: dict[str, Any] | None,
    valid_citations: Sequence[str],
    max_claims: int = 3,
) -> list[dict[str, Any]]:
    """Deterministically extract up to max_claims key (claim, chunk_ids) pairs for check_support."""
    valid_set = set(valid_citations)
    fallback_cids = list(valid_citations)[:4]
    candidates: list[dict[str, Any]] = []
    so = structured_output or {}

    if isinstance(so.get("items"), list) and so["items"]:
        for item in so["items"]:
            if not isinstance(item, dict):
                continue
            cids = [_clean_cid(str(c)) for c in (item.get("cited_chunk_ids") or [])]
            cids = [c for c in cids if c in valid_set] or fallback_cids
            q = str(item.get("question", "")).strip()
            a = str(item.get("answer", "")).strip()
            e = str(item.get("explanation", "")).strip()
            claim = f"问题：{q} 答案：{a} 解析：{e}".strip()
            if claim and cids:
                candidates.append({"claim": claim, "chunk_ids": cids})

    elif isinstance(so.get("days"), list) and so["days"]:
        for idx, day in enumerate(so["days"], start=1):
            if not isinstance(day, dict):
                continue
            cids = [_clean_cid(str(c)) for c in (day.get("cited_chunk_ids") or [])]
            cids = [c for c in cids if c in valid_set] or fallback_cids
            pts = "；".join(str(p).strip() for p in (day.get("study_points") or []) if str(p).strip())
            topic = str(day.get("topic", "")).strip()
            claim = f"第{day.get('day', idx)}天（{topic}）：{pts}".strip()
            if claim and cids:
                candidates.append({"claim": claim, "chunk_ids": cids})

    elif isinstance(so.get("dimensions"), list) and so["dimensions"]:
        for dim in so["dimensions"]:
            if not isinstance(dim, dict):
                continue
            cids = [_clean_cid(str(c)) for c in (dim.get("cited_chunk_ids") or [])]
            cids = [c for c in cids if c in valid_set] or fallback_cids
            name = str(dim.get("dimension", "")).strip()
            comp = str(dim.get("comparison", "")).strip()
            claim = f"{name}：{comp}".strip()
            if claim and cids:
                candidates.append({"claim": claim, "chunk_ids": cids})

    elif isinstance(so.get("sections"), list) and so["sections"]:
        # Round-robin across sections so every outline section is represented within max_claims
        sec_queues: list[list[dict[str, Any]]] = []
        for sec in so["sections"]:
            if not isinstance(sec, dict):
                continue
            cids = [_clean_cid(str(c)) for c in (sec.get("cited_chunk_ids") or [])]
            cids = [c for c in cids if c in valid_set] or fallback_cids
            heading = str(sec.get("heading", "")).strip()
            pts = [str(p).strip() for p in (sec.get("key_points") or []) if str(p).strip()]
            q_items = [
                {"claim": f"{heading}：{pt}", "chunk_ids": cids}
                for pt in pts
                if cids
            ]
            if q_items:
                sec_queues.append(q_items)
        while sec_queues and len(candidates) < max_claims:
            next_queues: list[list[dict[str, Any]]] = []
            for q_items in sec_queues:
                if len(candidates) >= max_claims:
                    break
                candidates.append(q_items.pop(0))
                if q_items:
                    next_queues.append(q_items)
            sec_queues = next_queues

    if not candidates and answer.strip() and fallback_cids:
        sents = [s.strip() for s in re.split(r"(?<=[。！？\n])", answer.strip()) if s.strip()]
        for s in sents:
            inline = [m for m in _INLINE_CITE_RE.findall(s) if m in valid_set]
            clean_s = _STRIP_CITE_RE.sub("", s).strip(" -*•\t")
            if len(clean_s) < 14:
                continue
            candidates.append({"claim": clean_s, "chunk_ids": inline or fallback_cids})
            if len(candidates) >= max_claims:
                break
        if not candidates:
            clean_all = _STRIP_CITE_RE.sub("", answer.strip()).strip()
            if clean_all:
                candidates.append({"claim": clean_all[:500], "chunk_ids": fallback_cids})

    return candidates[:max_claims]


class SupportChecker:
    """Local-model citation-support verifier implementing check_support(claim, chunk_ids)."""

    def __init__(
        self,
        model: ModelAdapter | None,
        config: SupportCheckConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or SupportCheckConfig()

    def _format_evidence(self, chunks: Sequence[Chunk]) -> str:
        limit = self.config.max_chunk_chars_per_claim
        blocks: list[str] = []
        for idx, ch in enumerate(chunks, start=1):
            snippet = ch.text.strip()[:limit]
            blocks.append(
                f"[原文{idx}] chunk_id={ch.chunk_id} | 文档={ch.doc_title} | 位置={ch.location}\n{snippet}"
            )
        return "\n\n".join(blocks)

    def check_single(
        self,
        claim: str,
        chunks: Sequence[Chunk],
        *,
        requested_chunk_ids: Sequence[str] | None = None,
        task_id: str = "",
        stage: str = "check_support",
        call_model_fn: Callable[..., tuple[Any, RunEvent]] | None = None,
    ) -> tuple[ClaimSupportResult, RunEvent | None]:
        """Judge whether a single claim is supported by the provided verbatim chunks."""
        t0 = time.monotonic()
        cids = list(requested_chunk_ids) if requested_chunk_ids is not None else [c.chunk_id for c in chunks]

        if not chunks:
            return (
                ClaimSupportResult(
                    claim=claim,
                    chunk_ids=cids,
                    verdict="unsupported",
                    reason="引用的分块原文不存在或为空，无法支撑该断言。",
                    evidence_quote="",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    model_id="",
                ),
                None,
            )

        if call_model_fn is None and self.model is None:
            raise RuntimeError("未配置用于 check_support 的模型适配器")

        prompt = SUPPORT_CHECK_USER_TEMPLATE.format(
            claim=claim.strip(),
            evidence_text=self._format_evidence(chunks),
        )
        try:
            if call_model_fn is not None:
                parsed, ev = call_model_fn(
                    prompt,
                    schema_model=SupportJudgePayload,
                    system_prompt=SUPPORT_CHECK_SYSTEM_PROMPT,
                    stage=stage,
                    num_predict=self.config.num_predict,
                    stage_group="checking_support",
                )
            else:
                assert self.model is not None
                parsed, ev = self.model.generate_result(
                    prompt,
                    schema_model=SupportJudgePayload,
                    system_prompt=SUPPORT_CHECK_SYSTEM_PROMPT,
                    task_id=task_id,
                    stage=stage,
                    num_predict=self.config.num_predict,
                )
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return (
                ClaimSupportResult(
                    claim=claim,
                    chunk_ids=cids,
                    verdict=parsed.verdict,
                    reason=parsed.reason.strip(),
                    evidence_quote=parsed.evidence_quote.strip()[:160],
                    latency_ms=round(elapsed_ms, 2),
                    model_id=ev.model_id,
                ),
                ev,
            )
        except Exception as exc:
            # Propagate control-flow exceptions if caller passed a state-machine wrapper
            if exc.__class__.__name__ in {"_TaskCancelledError", "_BudgetExhaustedError"}:
                raise
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return (
                ClaimSupportResult(
                    claim=claim,
                    chunk_ids=cids,
                    verdict="uncertain",
                    reason=f"支持性校验解析异常，保守记为 uncertain：{str(exc)[:80]}",
                    evidence_quote="",
                    latency_ms=round(elapsed_ms, 2),
                    model_id=self.model.model_id if self.model else "",
                ),
                None,
            )

    def check_claims(
        self,
        claim_specs: Sequence[tuple[str, Sequence[str], Sequence[Chunk]]],
        *,
        task_id: str = "",
        stage: str = "check_support",
        call_model_fn: Callable[..., tuple[Any, RunEvent]] | None = None,
    ) -> tuple[SupportCheckReport, list[RunEvent]]:
        """Verify 1..N (claim, chunk_ids, chunks) specs in configured single or batch mode."""
        t0 = time.monotonic()
        events: list[RunEvent] = []
        results: list[ClaimSupportResult] = []
        calls_made = 0

        if not claim_specs:
            return SupportCheckReport(passed=True, checked_claims=0), events

        if self.config.mode == "batch" and len(claim_specs) > 1:
            # Filter missing-chunk claims locally before batching
            valid_indices: list[int] = []
            pre_results: dict[int, ClaimSupportResult] = {}
            blocks: list[str] = []
            for idx, (claim, req_cids, chunks) in enumerate(claim_specs, start=1):
                if not chunks:
                    pre_results[idx] = ClaimSupportResult(
                        claim=claim,
                        chunk_ids=list(req_cids),
                        verdict="unsupported",
                        reason="引用分块不存在或为空，无法支撑该断言。",
                    )
                else:
                    valid_indices.append(idx)
                    ev_txt = self._format_evidence(chunks)
                    blocks.append(f"=== 断言 {idx} ===\n断言：{claim.strip()}\n引用原文：\n{ev_txt}")

            if valid_indices:
                prompt = (
                    f"共 {len(valid_indices)} 条断言需要核验，请逐条判断并按 claim_index 返回 JSON：\n\n"
                    + "\n\n".join(blocks)
                )
                try:
                    t_call = time.monotonic()
                    if call_model_fn is not None:
                        parsed, ev = call_model_fn(
                            prompt,
                            schema_model=BatchSupportJudgePayload,
                            system_prompt=BATCH_SUPPORT_CHECK_SYSTEM_PROMPT,
                            stage=f"{stage}_batch",
                            num_predict=max(self.config.num_predict, 128 * len(valid_indices)),
                            stage_group="checking_support",
                        )
                    else:
                        assert self.model is not None
                        parsed, ev = self.model.generate_result(
                            prompt,
                            schema_model=BatchSupportJudgePayload,
                            system_prompt=BATCH_SUPPORT_CHECK_SYSTEM_PROMPT,
                            task_id=task_id,
                            stage=f"{stage}_batch",
                            num_predict=max(self.config.num_predict, 128 * len(valid_indices)),
                        )
                    calls_made += 1
                    events.append(ev)
                    per_lat = round((time.monotonic() - t_call) * 1000.0 / max(len(valid_indices), 1), 2)
                    by_idx = {it.claim_index: it for it in parsed.results}
                    for i_pos, orig_idx in enumerate(valid_indices, start=1):
                        claim, req_cids, _chunks = claim_specs[orig_idx - 1]
                        matched = by_idx.get(orig_idx) or by_idx.get(i_pos)
                        if matched is not None:
                            pre_results[orig_idx] = ClaimSupportResult(
                                claim=claim,
                                chunk_ids=list(req_cids),
                                verdict=matched.verdict,
                                reason=matched.reason.strip(),
                                latency_ms=per_lat,
                                model_id=ev.model_id,
                            )
                        else:
                            pre_results[orig_idx] = ClaimSupportResult(
                                claim=claim,
                                chunk_ids=list(req_cids),
                                verdict="uncertain",
                                reason="批量校验未返回该条索引，保守记为 uncertain。",
                                latency_ms=per_lat,
                                model_id=ev.model_id,
                            )
                except Exception as exc:
                    if exc.__class__.__name__ in {"_TaskCancelledError", "_BudgetExhaustedError"}:
                        raise
                    for orig_idx in valid_indices:
                        claim, req_cids, _chunks = claim_specs[orig_idx - 1]
                        pre_results[orig_idx] = ClaimSupportResult(
                            claim=claim,
                            chunk_ids=list(req_cids),
                            verdict="uncertain",
                            reason=f"批量校验解析异常：{str(exc)[:70]}",
                        )
            results = [pre_results[i] for i in range(1, len(claim_specs) + 1)]
        else:
            for idx, (claim, req_cids, chunks) in enumerate(claim_specs, start=1):
                item_res, ev = self.check_single(
                    claim,
                    chunks,
                    requested_chunk_ids=req_cids,
                    task_id=task_id,
                    stage=f"{stage}_{idx}",
                    call_model_fn=call_model_fn,
                )
                results.append(item_res)
                if ev is not None:
                    events.append(ev)
                    calls_made += 1

        sup_n = sum(1 for r in results if r.verdict == "supported")
        unsup_n = sum(1 for r in results if r.verdict == "unsupported")
        unc_n = sum(1 for r in results if r.verdict == "uncertain")
        failed_items = [
            r
            for r in results
            if r.verdict == "unsupported"
            or (self.config.treat_uncertain_as_failure and r.verdict == "uncertain")
        ]
        unsup_reasons = [
            f"断言“{r.claim[:48]}”[{r.verdict}]：{r.reason}（引用 {r.chunk_ids}）"
            for r in failed_items
        ]
        report = SupportCheckReport(
            passed=len(failed_items) == 0,
            checked_claims=len(results),
            supported_count=sup_n,
            unsupported_count=unsup_n,
            uncertain_count=unc_n,
            items=results,
            unsupported_reasons=unsup_reasons,
            model_calls=calls_made,
            latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
        )
        return report, events


def compute_support_checker_metrics(
    gold_labels: Sequence[SupportVerdict],
    pred_labels: Sequence[SupportVerdict],
    *,
    positive_class: SupportVerdict = "unsupported",
) -> dict[str, Any]:
    """Compute precision/recall/F1 (with 'unsupported' as positive class) and 3x3 confusion matrix."""
    if len(gold_labels) != len(pred_labels):
        raise ValueError("gold_labels 和 pred_labels 长度不一致")
    n = len(gold_labels)
    labels = ("supported", "unsupported", "uncertain")
    cm: dict[str, dict[str, int]] = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(gold_labels, pred_labels):
        cm[g][p] += 1

    tp = sum(1 for g, p in zip(gold_labels, pred_labels) if g == positive_class and p == positive_class)
    fp = sum(1 for g, p in zip(gold_labels, pred_labels) if g != positive_class and p == positive_class)
    fn = sum(1 for g, p in zip(gold_labels, pred_labels) if g == positive_class and p != positive_class)
    tn = sum(1 for g, p in zip(gold_labels, pred_labels) if g != positive_class and p != positive_class)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    exact_acc = sum(1 for g, p in zip(gold_labels, pred_labels) if g == p) / max(n, 1)

    # Secondary diagnostic: non-supported (unsupported + uncertain) detection
    ns_tp = sum(1 for g, p in zip(gold_labels, pred_labels) if g != "supported" and p != "supported")
    ns_fp = sum(1 for g, p in zip(gold_labels, pred_labels) if g == "supported" and p != "supported")
    ns_fn = sum(1 for g, p in zip(gold_labels, pred_labels) if g != "supported" and p == "supported")
    ns_prec = ns_tp / (ns_tp + ns_fp) if (ns_tp + ns_fp) > 0 else 0.0
    ns_rec = ns_tp / (ns_tp + ns_fn) if (ns_tp + ns_fn) > 0 else 0.0
    ns_f1 = (2 * ns_prec * ns_rec / (ns_prec + ns_rec)) if (ns_prec + ns_rec) > 0 else 0.0

    # Strict false positive rate on truly supported pairs predicted as unsupported
    gold_sup = sum(1 for g in gold_labels if g == "supported")
    sup_flagged_unsup = cm["supported"]["unsupported"]

    return {
        "total_pairs": n,
        "positive_class": positive_class,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "exact_3class_accuracy": round(exact_acc, 4),
        "supported_false_alarm_rate": round(sup_flagged_unsup / max(gold_sup, 1), 4),
        "non_supported_binary": {
            "tp": ns_tp,
            "fp": ns_fp,
            "fn": ns_fn,
            "precision": round(ns_prec, 4),
            "recall": round(ns_rec, 4),
            "f1": round(ns_f1, 4),
        },
        "gold_counts": dict(Counter(gold_labels)),
        "pred_counts": dict(Counter(pred_labels)),
        "confusion_matrix": cm,
    }
